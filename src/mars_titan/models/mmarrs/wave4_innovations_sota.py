"""Wave-4 Geometry-Driven SOTA Innovations (`MARS-TITAN`).

Three standalone, 100% disjoint, zero-host-sync (`audit_zero_host_syncs == 0`),
0-runtime-`torch.tensor()`, master-precision FP32/FP64-under-BF16, and
`torch.compile(mode="default", dynamic=True)` clean modules directly triggered by live
GB10 `DeepLearningGeometryProbe` measurements (`#286`, `#288`, `#293` across `US 2013`,
`CN 2013`, `US 2015`), hardened against `#296` adversarial audit (`P0-1`, `P0-2`, `P1-1`, `P1-2`):

1. **`ManifoldHyperConnectionLoop` & `log_sinkhorn_doubly_stochastic`**
   *(DeepSeek `mHC`, `arXiv:2512.24880`, adapted to financial contractive loops;
   triggered by live `mean_adjacent_cka = 0.9957–0.9999` across F2/F3/F4 & all 3 regimes)*:
   - Maintains `n_streams = 4` parallel residual streams `X [..., S, D]` with:
     - `H_res = log_sinkhorn_doubly_stochastic(capped_logits_res, iters=20)` projected onto
       the exact Birkhoff polytope in FP32/FP64 master precision (`row_sum == 1`, `col_sum == 1`,
       `||H_res||_2 <= 1.0`, closed under arbitrary composition `K`, smooth soft-cap
       `sinkhorn_logit_cap = 1.75` preserving `<1e-5` convergence even under `N(0, 5.0)`
       trained-scale logits; `N=0` empty-batch and `NaN`-safe).
     - `H_pre = softmax(logits_pre)` extracting a convex single-stream input `[..., D]` for
       the tied loop block `F_k`.
     - Contractive bounded `H_post = alpha_post * sigmoid(logits_post)` (`alpha_post <= 0.90`)
       injecting `F_k`'s innovation back into specialized streams without `tanh` squashing.
     - Deterministic zero-mean orthogonal per-stream phase/bias `expand` and convex learned
       `collapse` readout (`collapse(expand(h)) == h` at init), named cleanly so `muP` and
       `SF-Muon` never misroute mHC routing/phase/bias parameters into Muon NS-5.
   - **Matched controls (`#194`/`#195`)**: `identity_res_control` (`H_res = I_S`) and
     `unconstrained_control` (raw `H_res` without Sinkhorn projection).

2. **`ScheduleFreeMuonOptimizer` (`SF-Muon`) & `PeriodicASAMController`**
   *(Triggered by live Hessian `lam1 = 11k–48k`, `SAM = 1.4–6.5` in `#286` and `#288` showing
   `ScheduleFree` wins IC while `MuonHybrid` nearly doubles `SR1x/2x`)*:
   - `ScheduleFreeMuonOptimizer`: unifies verified `ScheduleFreeAdamW` (Polyak-Ruppert `x_t`
     eval / `y_t` train + `warmup_steps` + `train()`/`eval()` exact parity) on
     1D/norms/biases/routers/embeddings/heads WITH batched `bmm` Newton-Schulz-5 (`NS-5`,
     reusing `zeropower_via_newtonschulz5` from `autotuner_sota.py`) + Polyak averaging (`x_t`)
     + optional Cautious Weight Decay (`(g * y) >= 0`) on 2D & 3D hidden matrices
     (`HighSNRMoELayer w1/w2 [E, D, d_ff]`, attention/tool projections). Stores per-parameter
     `step` (0-D `int64`) and `weight_sum` (0-D `float64`) as device tensors with native 0-sync,
     0-clone `found_inf` gating, and respects `apply_mup_init_and_param_groups` + `router_lr_scale`.
   - `PeriodicASAMController(optimizer, *, rho=0.05, period_k=4, eta=1e-2)`: exact Kwon et al.
     (ICML 2021, Eq. 7) scale-invariant Adaptive SAM:
       `eps = rho * (|w| + eta)^2 * g / ||(|w| + eta) * g||_2`
     firing strictly on `t % period_k == 0` (`+25%` compute at `k=4`, 0 host-syncs via
     `_foreach_*`, 0 optimizer-state cloning with native `found_inf` optimizers), preserving
     `opt.train()`/`eval()` state and guaranteeing bit-exact rollback of weights, tensor states,
     `step`, and `weight_sum` on NaN/Inf gradients.

3. **`NonlinearHolographicReadoutAdapter`**
   *(Triggered by live Information Bottleneck `#286`: F2 `IB_rbf_IC = +0.058..+0.078` is
   `3–4x` higher than `IB_lin_IC = +0.020`)*:
   - Lightweight near-identity gated residual `h_out = h + gamma * SwiGLU(RMSNorm(h))`
     (`gamma_init = 1e-2`, or exact `0.0` option, `<1.5%` params, NaN-safe, 0 host-syncs)
     with matched `identity_control: bool = False`.

Numerical Stability Risk & Cost Summary (`write-numerically-stable-kernel`):
  - **Sinkhorn `exp` overflow/underflow & NaN**: eliminated by pre-masking non-finite logits
    via `torch.where`, shift-by-max, and unrolled log-domain `torch.logsumexp` normalizations
    in master FP32/FP64 inside `_autocast_disabled` (`<0.06 ms` for `[N, 4, 4]` on `sm_120`).
  - **NS-5 & ASAM norm overflow/underflow under BF16**: global norms, `|w| + eta`, cautious
    sign masks, and Polyak `(x, z, step, weight_sum)` states run strictly in FP32/FP64 master
    precision.
  - **NaN backward leak (`0 * NaN = NaN`)**: pre-mask sanitization via `torch.where` before
    every norm/linear/optimizer step prevents corrupted rows or NaN gradients from tainting
    finite parameters or optimizer state.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import inspect
import math
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.models.mmarrs.autotuner_sota import (
    _partition_model_parameters,
    clear_ns5_workspace_cache,
    zeropower_via_newtonschulz5,
)
from mars_titan.models.mmarrs.dl_training_sota import (
    LayerScale,
    RMSNormSOTA,
    SwiGLUFFN,
    apply_mup_init_and_param_groups,
    cautious_weight_decay_mask,
)

__all__ = [
    "ManifoldHyperConnectionLoop",
    "NonlinearHolographicReadoutAdapter",
    "PeriodicASAMController",
    "ScheduleFreeMuonOptimizer",
    "compute_wsd_cooldown_start_step",
    "compute_wsd_lr_multiplier",
    "log_sinkhorn_doubly_stochastic",
    "step_optimizer_zero_sync_guarded",
    "validate_bema_cpu_offload_device_policy",
]


# ---------------------------------------------------------------------------
# Internal Numerical Precision & Context Utilities (0 Host-Syncs)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote BF16/FP16 to FP32 master precision while preserving FP64 references."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


# ---------------------------------------------------------------------------
# 1. ManifoldHyperConnectionLoop (mHC — DeepSeek arXiv:2512.24880)
# ---------------------------------------------------------------------------


def log_sinkhorn_doubly_stochastic(
    raw_logits: torch.Tensor,
    *,
    iters: int = 10,
) -> torch.Tensor:
    """Project `[..., S, S]` logits onto the Birkhoff polytope via log-domain Sinkhorn-Knopp.

    Executes `iters` unrolled log-domain row/column `logsumexp` normalizations strictly in
    master FP32/FP64 precision inside `_autocast_disabled`, guaranteeing:
      - Pre-masked NaN/Inf sanitization (`torch.where(isfinite, x, 0.0)` -> zero NaN leak),
      - Empty-batch (`numel() == 0`) safety,
      - Zero `exp` overflow/underflow even on adversarial `±500` logits,
      - Doubly stochastic rows & columns (`sum_j H_ij == 1`, `sum_i H_ij == 1`),
      - Exact spectral norm bound `||H_res||_2 <= 1.0`, closed under matrix composition,
      - Zero host-syncs and full `torch.compile(mode="default", dynamic=True)` compatibility.
    """
    if raw_logits.ndim < 2 or raw_logits.shape[-2] != raw_logits.shape[-1]:
        raise ValueError(
            f"raw_logits must be square [..., S, S]; got shape {tuple(raw_logits.shape)}"
        )
    if iters < 1:
        raise ValueError(f"iters must be >= 1; got {iters}")
    if raw_logits.numel() == 0:
        return torch.empty_like(raw_logits)

    orig_dtype = raw_logits.dtype
    calc_dt = _calc_dtype(orig_dtype)
    with _autocast_disabled(raw_logits.device):
        log_p = raw_logits.to(dtype=calc_dt)
        # Pre-isolate any NaN/Inf logits before shift & logsumexp (zero NaN propagation/grad leak)
        log_p = torch.where(torch.isfinite(log_p), log_p, torch.zeros_like(log_p))
        # Initial global max-shift (invariant under Sinkhorn; centers extreme ±1e4 logits)
        log_p = log_p - log_p.amax(dim=(-2, -1), keepdim=True)
        for _ in range(iters):
            log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
            log_p = log_p - torch.logsumexp(log_p, dim=-2, keepdim=True)
        h_res = torch.exp(log_p)
    return h_res.to(dtype=orig_dtype)


class _StreamExpandAffine(nn.Module):
    """Deterministic orthogonal stream phase & bias container (norm/bias no-decay, non-Muon)."""

    def __init__(self, phase_init: torch.Tensor, bias_init: torch.Tensor) -> None:
        super().__init__()
        self.phase = nn.Parameter(phase_init)
        self.bias = nn.Parameter(bias_init)


class ManifoldHyperConnectionLoop(nn.Module):
    """Manifold-Constrained Hyper-Connections (`mHC`, `arXiv:2512.24880`) for contractive loops.

    Replaces stagnant 1-stream `tanh` Banach loops (`mean_adjacent_cka > 0.995`) with
    `n_streams` parallel residual streams `X [..., S, D]` governed by:
      `X^{(k+1)} = H_res @ X^{(k)} + H_post^T * F_k(H_pre @ X^{(k)})`
    where:
      - `H_res` lies on the Birkhoff polytope (`log_sinkhorn_doubly_stochastic`, `||H_res||_2 <= 1`)
      - `H_pre = softmax(logits_pre)` extracts a convex single-stream input for `F_k`
      - `H_post = alpha_post * sigmoid(logits_post)` (`alpha_post <= 0.90`) injects `F_k`'s
        residual into specialized streams without `tanh` squashing.

    Matched experimental controls (`#194`/`#195`):
      - `identity_res_control=True`: fixes `H_res = I_S` (isolates Sinkhorn stream mixing from
        `S`-stream width).
      - `unconstrained_control=True`: disables Sinkhorn projection (raw `H_res`, demonstrating
        spectral explosion prevented by Birkhoff projection).
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        n_streams: int = 4,
        sinkhorn_iters: int = 20,
        sinkhorn_logit_cap: float | None = 1.75,
        alpha_post: float = 0.85,
        expand_phase_scale: float = 0.05,
        dynamic_routing: bool = True,
        dynamic_scale_init: float = 0.05,
        identity_res_control: bool = False,
        unconstrained_control: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1; got {hidden_dim}")
        if n_streams < 2:
            raise ValueError(f"n_streams must be >= 2; got {n_streams}")
        if sinkhorn_iters < 1:
            raise ValueError(f"sinkhorn_iters must be >= 1; got {sinkhorn_iters}")
        if sinkhorn_logit_cap is not None and sinkhorn_logit_cap <= 0.0:
            raise ValueError(f"sinkhorn_logit_cap must be > 0 or None; got {sinkhorn_logit_cap}")
        if not (0.0 < alpha_post <= 0.90):
            raise ValueError(
                f"alpha_post must be in (0.0, 0.90] for contractive injection; got {alpha_post}"
            )
        if expand_phase_scale < 0.0:
            raise ValueError(f"expand_phase_scale must be >= 0; got {expand_phase_scale}")
        if identity_res_control and unconstrained_control:
            raise ValueError(
                "identity_res_control and unconstrained_control are mutually exclusive"
            )

        self.hidden_dim = int(hidden_dim)
        self.n_streams = int(n_streams)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_logit_cap = (
            float(sinkhorn_logit_cap) if sinkhorn_logit_cap is not None else None
        )
        self.alpha_post = float(alpha_post)
        self.expand_phase_scale = float(expand_phase_scale)
        self.dynamic_routing = bool(dynamic_routing)
        self.identity_res_control = bool(identity_res_control)
        self.unconstrained_control = bool(unconstrained_control)
        self.eps = float(eps)

        eye_s = torch.eye(self.n_streams, dtype=torch.float32)
        self.register_buffer("_eye_streams", eye_s)

        # Deterministic zero-mean orthogonal per-stream phase & bias init inside `expand_norm`
        # so both muP and SF-Muon keep phase/bias strictly in `norm_or_bias_no_decay` (non-Muon,
        # 0 WD), while `mean_s(expand(h)) == h` at step 0 with zero global RNG side effects.
        s_idx = torch.arange(self.n_streams, dtype=torch.float64).unsqueeze(1)
        d_idx = torch.arange(self.hidden_dim, dtype=torch.float64).unsqueeze(0)
        angles = math.pi * (s_idx + 1.0) * (d_idx + 0.5) / float(self.hidden_dim)
        raw_basis = torch.cos(angles) + 0.5 * torch.sin(2.0 * angles)
        raw_basis = raw_basis - raw_basis.mean(dim=0, keepdim=True)
        basis_rms = (raw_basis.pow(2).mean() + 1e-12).sqrt()
        phase_init = (self.expand_phase_scale * (raw_basis / basis_rms)).to(dtype=torch.float32)
        self.expand_norm = _StreamExpandAffine(phase_init, (0.1 * phase_init).clone())

        # Static routing logits named with `router_` so both muP & SF-Muon classify all mHC
        # routing parameters cleanly into router groups (never NS-5 orthogonalized!).
        init_res = 1.5 * eye_s + 0.4 * torch.roll(eye_s, shifts=1, dims=1)
        self.router_H_res = nn.Parameter(init_res)
        self.router_H_pre = nn.Parameter(
            torch.linspace(0.6, -0.6, self.n_streams, dtype=torch.float32)
        )
        self.router_H_post = nn.Parameter(
            torch.linspace(0.8, -0.8, self.n_streams, dtype=torch.float32)
        )
        # Convex readout logits initialized uniformly -> exact 1/S average at step 0
        self.router_readout = nn.Parameter(torch.zeros(self.n_streams, dtype=torch.float32))

        if self.dynamic_routing:
            self.router_norm: RMSNormSOTA | None = RMSNormSOTA(self.hidden_dim, eps=self.eps)
            self.router_proj: nn.Linear | None = nn.Linear(
                self.hidden_dim, self.n_streams + 2, bias=False
            )
            nn.init.normal_(self.router_proj.weight, std=0.02 / math.sqrt(float(self.hidden_dim)))
            self.router_dyn_scale: nn.Parameter | None = nn.Parameter(
                torch.full((3,), float(dynamic_scale_init), dtype=torch.float32)
            )
        else:
            self.router_norm = None
            self.router_proj = None
            self.router_dyn_scale = None

    @property
    def raw_H_res(self) -> nn.Parameter:
        """Alias for static Sinkhorn residual routing logits `router_H_res`."""
        return self.router_H_res

    @property
    def raw_H_pre(self) -> nn.Parameter:
        """Alias for static pre-extraction routing logits `router_H_pre`."""
        return self.router_H_pre

    @property
    def raw_H_post(self) -> nn.Parameter:
        """Alias for static post-injection routing logits `router_H_post`."""
        return self.router_H_post

    @property
    def raw_readout(self) -> nn.Parameter:
        """Alias for convex readout logits `router_readout`."""
        return self.router_readout

    @property
    def expand_phase(self) -> nn.Parameter:
        """Alias for orthogonal per-stream expansion phase `expand_norm.phase`."""
        return self.expand_norm.phase

    @property
    def expand_bias(self) -> nn.Parameter:
        """Alias for orthogonal per-stream expansion bias `expand_norm.bias`."""
        return self.expand_norm.bias

    def expand(self, h: torch.Tensor) -> torch.Tensor:
        """Expand `[..., D]` into `[..., S, D]` with deterministic orthogonal per-stream phase."""
        if h.shape[-1] != self.hidden_dim:
            raise ValueError(f"Expected last dim {self.hidden_dim}; got {h.shape[-1]}")
        orig_dtype = h.dtype
        device = h.device
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(device):
            h_raw = h.to(dtype=calc_dt)
            elem_fin = torch.isfinite(h_raw)
            row_fin = elem_fin.all(dim=-1, keepdim=True)
            h_safe = torch.where(elem_fin, h_raw, torch.zeros_like(h_raw))
            phase = self.expand_norm.phase.to(device=device, dtype=calc_dt)
            bias = self.expand_norm.bias.to(device=device, dtype=calc_dt)
            x_c = h_safe.unsqueeze(-2) * (1.0 + phase) + bias
            x_c = torch.where(row_fin.unsqueeze(-1), x_c, torch.zeros_like(x_c))
        return x_c.to(dtype=orig_dtype)

    def collapse(self, x: torch.Tensor) -> torch.Tensor:
        """Collapse `[..., S, D]` back to `[..., D]` via learned convex softmax readout."""
        if x.ndim < 2 or x.shape[-2] != self.n_streams or x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected x shape [..., {self.n_streams}, {self.hidden_dim}]; got {tuple(x.shape)}"
            )
        orig_dtype = x.dtype
        device = x.device
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(device):
            x_raw = x.to(dtype=calc_dt)
            x_c = torch.where(torch.isfinite(x_raw), x_raw, torch.zeros_like(x_raw))
            w_out = torch.softmax(self.router_readout.to(device=device, dtype=calc_dt), dim=-1)
            h_c = torch.einsum("s,...sd->...d", w_out, x_c)
        return h_c.to(dtype=orig_dtype)

    def compute_routing(
        self,
        x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute `(H_res, H_pre, H_post)` in master precision FP32/FP64 (0 host-syncs)."""
        if x is not None:
            device = x.device
            calc_dt = _calc_dtype(x.dtype)
        else:
            device = self.router_H_res.device
            calc_dt = _calc_dtype(self.router_H_res.dtype)

        with _autocast_disabled(device):
            logits_res = self.router_H_res.to(device=device, dtype=calc_dt)
            logits_pre = self.router_H_pre.to(device=device, dtype=calc_dt)
            logits_post = self.router_H_post.to(device=device, dtype=calc_dt)

            if (
                self.dynamic_routing
                and x is not None
                and self.router_norm is not None
                and self.router_proj is not None
                and self.router_dyn_scale is not None
            ):
                x_raw = x.to(dtype=calc_dt)
                x_safe = torch.where(torch.isfinite(x_raw), x_raw, torch.zeros_like(x_raw))
                x_n = self.router_norm(x_safe)
                w_proj = self.router_proj.weight.to(device=device, dtype=calc_dt)
                r = F.linear(x_n, w_proj, None)  # [..., S, S + 2]
                ds = self.router_dyn_scale.to(device=device, dtype=calc_dt)
                logits_res = logits_res + ds[0] * r[..., : self.n_streams]
                logits_pre = logits_pre + ds[1] * r[..., self.n_streams]
                logits_post = logits_post + ds[2] * r[..., self.n_streams + 1]

            if self.identity_res_control:
                h_res = self._eye_streams.to(device=device, dtype=calc_dt)
            elif self.unconstrained_control:
                h_res = logits_res
            else:
                if self.sinkhorn_logit_cap is not None:
                    cap = self.sinkhorn_logit_cap
                    logits_for_sk = cap * torch.tanh(logits_res / cap)
                else:
                    logits_for_sk = logits_res
                h_res = log_sinkhorn_doubly_stochastic(logits_for_sk, iters=self.sinkhorn_iters)

            h_pre = torch.softmax(logits_pre, dim=-1)
            h_post = self.alpha_post * torch.sigmoid(logits_post)

        return h_res, h_pre, h_post

    def step(
        self,
        x: torch.Tensor,
        block_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Execute one mHC residual step on `x [..., S, D]` with tied transform `block_fn`."""
        orig_dtype = x.dtype
        device = x.device
        calc_dt = _calc_dtype(orig_dtype)

        with _autocast_disabled(device):
            x_raw = x.to(dtype=calc_dt)
            x_c = torch.where(torch.isfinite(x_raw), x_raw, torch.zeros_like(x_raw))

        h_res, h_pre, h_post = self.compute_routing(x_c)

        with _autocast_disabled(device):
            if h_pre.ndim == 1:
                u_c = torch.einsum("s,...sd->...d", h_pre, x_c)
            else:
                u_c = torch.einsum("...s,...sd->...d", h_pre, x_c)
        u_in = u_c.to(dtype=orig_dtype)

        delta = block_fn(u_in)

        with _autocast_disabled(device):
            delta_raw = delta.to(device=device, dtype=calc_dt)
            delta_c = torch.where(torch.isfinite(delta_raw), delta_raw, torch.zeros_like(delta_raw))
            if h_res.ndim == 2:
                x_res = torch.einsum("ij,...jd->...id", h_res, x_c)
            else:
                x_res = torch.einsum("...ij,...jd->...id", h_res, x_c)

            if h_post.ndim == 1:
                inj = h_post.view(*([1] * (x_c.ndim - 2)), self.n_streams, 1) * delta_c.unsqueeze(
                    -2
                )
            else:
                inj = h_post.unsqueeze(-1) * delta_c.unsqueeze(-2)

            x_next = x_res + inj

            with torch.no_grad():
                zero_s = torch.zeros((), device=device, dtype=calc_dt)
                if h_res.numel() > 0:
                    row_err = (h_res.detach().sum(dim=-1) - 1.0).abs().amax()
                    col_err = (h_res.detach().sum(dim=-2) - 1.0).abs().amax()
                else:
                    row_err = zero_s
                    col_err = zero_s
                if h_pre.numel() > 0:
                    h_pre_det = h_pre.detach()
                    pre_ent = -(h_pre_det * torch.log(h_pre_det.clamp_min(1e-8))).sum(dim=-1).mean()
                else:
                    pre_ent = zero_s
                post_mean = h_post.detach().mean() if h_post.numel() > 0 else zero_s

        diag = dict(
            h_res_row_err=row_err.to(dtype=orig_dtype),
            h_res_col_err=col_err.to(dtype=orig_dtype),
            h_pre_entropy=pre_ent.to(dtype=orig_dtype),
            h_post_mean=post_mean.to(dtype=orig_dtype),
        )
        return x_next.to(dtype=orig_dtype), diag

    def forward(
        self,
        h0: torch.Tensor,
        block_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        n_steps: int = 3,
        return_trajectory: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Expand `h0`, run `n_steps` mHC steps with `block_fn`, and collapse to `[..., D]`."""
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1; got {n_steps}")
        x = self.expand(h0)
        trajectory: list[torch.Tensor] | None = [self.collapse(x)] if return_trajectory else None
        last_diag: dict[str, Any] = {}
        for _ in range(n_steps):
            x, step_diag = self.step(x, block_fn)
            last_diag = step_diag
            if trajectory is not None:
                trajectory.append(self.collapse(x))
        h_out = self.collapse(x)
        if trajectory is not None:
            last_diag["trajectory"] = trajectory
        return h_out, last_diag


# ---------------------------------------------------------------------------
# 2. ScheduleFreeMuonOptimizer (SF-Muon) + WSD (`1-sqrt`) + Tail BEMA + ASAM
# ---------------------------------------------------------------------------

_VALID_WSD_DECAY_SHAPES: tuple[str, ...] = ("1-sqrt", "linear", "cosine")
_WSD_LR_DROP_REL_TOL: float = 1e-6
_DEFAULT_STEP_CHUNK_MAX_ELEMS: int = 4_194_304
_DEFAULT_NS_BATCH_MAX_BYTES: int = 268_435_456  # 256 MiB decoupled NS-5 shape-bucket budget


def validate_bema_cpu_offload_device_policy(
    device: torch.device,
    *,
    bema_cpu_offload: bool,
    device_properties: Any | None = None,
) -> bool:
    """Validate `bema_cpu_offload` fail-closed against unified-memory GPU topologies.

    - Rejects non-`bool` values fail-closed (`ValueError`).
    - When `bema_cpu_offload=False`, returns `False` with zero CUDA queries.
    - When `bema_cpu_offload=True` on CPU (without explicit `device_properties`), returns `True`
      so deterministic CPU test suites verify bit-exact parity without initializing CUDA.
    - When `bema_cpu_offload=True` on CUDA (or with explicit `device_properties`), queries
      `detect_unified_memory_gpu_profile`; if `is_unified_memory=True` (e.g., `DGX GB10 sm_121`),
      raises `ValueError` fail-closed because unified LPDDR5X yields `0 B` savings and host
      allocations bypass `torch.cuda.set_per_process_memory_fraction`.
    """
    if not isinstance(bema_cpu_offload, bool):
        raise ValueError(f"bema_cpu_offload must be a strict bool; got {bema_cpu_offload!r}")
    if not bema_cpu_offload:
        return False
    if device.type == "cpu" and device_properties is None:
        return True

    from mars_titan.ops.blackwell_fp32_profile import detect_unified_memory_gpu_profile

    props = (
        device_properties
        if device_properties is not None
        else torch.cuda.get_device_properties(device)
    )
    gpu_name = str(getattr(props, "name", ""))
    cc_major = int(getattr(props, "major", 0))
    cc_minor = int(getattr(props, "minor", 0))
    gpu_total_bytes = max(int(getattr(props, "total_memory", 1)), 1)
    is_integrated = bool(
        getattr(props, "is_integrated", False) or bool(getattr(props, "integrated", 0))
    )
    is_unified = detect_unified_memory_gpu_profile(
        gpu_name=gpu_name,
        cc_major=cc_major,
        cc_minor=cc_minor,
        gpu_total_bytes=gpu_total_bytes,
        host_total_bytes=gpu_total_bytes,
        is_integrated=is_integrated,
    )
    if is_unified:
        raise ValueError(
            "bema_cpu_offload is forbidden on unified-memory GPUs "
            f"(detected {gpu_name!r}, sm_{cc_major}{cc_minor}, is_integrated={is_integrated}): "
            "CPU and GPU share physical unified RAM (0 B saved) and host BEMA allocations "
            "bypass torch.cuda.set_per_process_memory_fraction."
        )
    return True


def _validate_real_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite real float; got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {val!r}")
    return fv


def _validate_bema_hyperparams(
    bema_kappa: Any,
    bema_eta: Any,
    bema_lag_scale: Any,
    bema_rho: Any = 1.0,
) -> tuple[float, float, float, float]:
    if (
        isinstance(bema_kappa, bool)
        or not isinstance(bema_kappa, (int, float))
        or not math.isfinite(float(bema_kappa))
        or not (0.0 < float(bema_kappa) <= 1.0)
    ):
        raise ValueError(f"bema_kappa must be a finite float in (0.0, 1.0]; got {bema_kappa!r}")
    if (
        isinstance(bema_eta, bool)
        or not isinstance(bema_eta, (int, float))
        or not math.isfinite(float(bema_eta))
        or not (0.0 < float(bema_eta) <= 1.0)
    ):
        raise ValueError(f"bema_eta must be a finite float in (0.0, 1.0]; got {bema_eta!r}")
    if (
        isinstance(bema_lag_scale, bool)
        or not isinstance(bema_lag_scale, (int, float))
        or not math.isfinite(float(bema_lag_scale))
        or float(bema_lag_scale) < 0.0
    ):
        raise ValueError(f"bema_lag_scale must be a finite float >= 0.0; got {bema_lag_scale!r}")
    if (
        isinstance(bema_rho, bool)
        or not isinstance(bema_rho, (int, float))
        or not math.isfinite(float(bema_rho))
        or float(bema_rho) <= 0.0
    ):
        raise ValueError(f"bema_rho must be a finite float > 0.0; got {bema_rho!r}")
    return float(bema_kappa), float(bema_eta), float(bema_lag_scale), float(bema_rho)


def _validate_wsd_schedule_params(
    warmup_frac: float,
    cooldown_frac: float,
    decay_shape: str = "1-sqrt",
    min_lr_ratio: float = 0.05,
) -> tuple[float, float, str, float]:
    if (
        isinstance(warmup_frac, bool)
        or not isinstance(warmup_frac, (int, float))
        or not math.isfinite(float(warmup_frac))
        or not (0.0 <= float(warmup_frac) < 1.0)
    ):
        raise ValueError(f"warmup_frac must be a finite float in [0.0, 1.0); got {warmup_frac!r}")
    if (
        isinstance(cooldown_frac, bool)
        or not isinstance(cooldown_frac, (int, float))
        or not math.isfinite(float(cooldown_frac))
        or not (0.0 <= float(cooldown_frac) <= 1.0)
    ):
        raise ValueError(
            f"cooldown_frac must be a finite float in [0.0, 1.0]; got {cooldown_frac!r}"
        )
    wf = float(warmup_frac)
    cf = float(cooldown_frac)
    if wf + cf > 1.0:
        raise ValueError(f"warmup_frac + cooldown_frac must be <= 1.0; got {wf} + {cf} = {wf + cf}")
    if not isinstance(decay_shape, str) or decay_shape not in _VALID_WSD_DECAY_SHAPES:
        raise ValueError(
            f"decay_shape must be one of {_VALID_WSD_DECAY_SHAPES}; got {decay_shape!r}"
        )
    if (
        isinstance(min_lr_ratio, bool)
        or not isinstance(min_lr_ratio, (int, float))
        or not math.isfinite(float(min_lr_ratio))
        or not (0.0 <= float(min_lr_ratio) <= 1.0)
    ):
        raise ValueError(f"min_lr_ratio must be a finite float in [0.0, 1.0]; got {min_lr_ratio!r}")
    return wf, cf, decay_shape, float(min_lr_ratio)


def _resolve_wsd_phase_counts(
    total_steps: int,
    warmup_frac: float,
    cooldown_frac: float,
) -> tuple[int, int, int]:
    if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
        raise ValueError(f"total_steps must be an int >= 1; got {total_steps!r}")
    c_steps = int(round(cooldown_frac * float(total_steps)))
    if cooldown_frac > 0.0 and c_steps == 0:
        c_steps = 1
    c_steps = min(c_steps, total_steps)
    w_steps = int(round(warmup_frac * float(total_steps)))
    if w_steps + c_steps > total_steps:
        w_steps = max(0, total_steps - c_steps)
    t_cool = total_steps - c_steps
    return w_steps, c_steps, t_cool


def compute_wsd_cooldown_start_step(
    total_steps: int,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
) -> int:
    """Return the exact `0`-indexed step `t_cool` where WSD cooldown begins."""
    wf, cf, _, _ = _validate_wsd_schedule_params(warmup_frac, cooldown_frac)
    _, _, t_cool = _resolve_wsd_phase_counts(total_steps, wf, cf)
    return t_cool


def compute_wsd_lr_multiplier(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.05,
    cooldown_frac: float = 0.20,
    decay_shape: str = "1-sqrt",
    *,
    min_lr_ratio: float = 0.05,
) -> float:
    """Pure deterministic Warmup-Stable-Decay (`WSD`) LR multiplier (`arXiv:2405.18392`).

    For `0`-indexed `step in [0, total_steps - 1]` (`t = step + 1 in [1, total_steps]`):
      - Linear warmup (`1 <= t <= W`): `t / W` in `(0, 1]` (never a wasted `0.0` LR step).
      - Constant stable plateau (`W < t <= t_cool`): exact `1.0`.
      - Cooldown (`t > t_cool`, `u = min(1.0, (t - t_cool) / C)`):
          * `"1-sqrt"`: `min_lr_ratio + (1 - min_lr_ratio) * (1 - sqrt(u))`
          * `"linear"`: `min_lr_ratio + (1 - min_lr_ratio) * (1 - u)`
          * `"cosine"`: `min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(pi * u))`
    """
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError(f"step must be a non-negative int; got {step!r}")
    wf, cf, ds, mr = _validate_wsd_schedule_params(
        warmup_frac, cooldown_frac, decay_shape, min_lr_ratio
    )
    w_steps, c_steps, t_cool = _resolve_wsd_phase_counts(total_steps, wf, cf)
    t = step + 1
    if w_steps > 0 and t <= w_steps:
        return float(t) / float(w_steps)
    if c_steps == 0 or t <= t_cool:
        return 1.0
    u = min(1.0, max(0.0, float(t - t_cool) / float(c_steps)))
    if ds == "1-sqrt":
        shape = 1.0 - math.sqrt(u)
    elif ds == "linear":
        shape = 1.0 - u
    else:
        shape = 0.5 * (1.0 + math.cos(math.pi * u))
    return mr + (1.0 - mr) * shape


def _compute_wsd_lr_mult_vec_f64(
    eff_steps: torch.Tensor,
    *,
    w_steps: int,
    c_steps: int,
    t_cool: int,
    decay_shape: str,
    min_lr_ratio: float,
) -> torch.Tensor:
    """Zero-sync on-device `float64` WSD LR multiplier matching `compute_wsd_lr_multiplier`."""
    if w_steps > 0:
        warm_vec = (eff_steps / float(w_steps)).clamp(min=0.0, max=1.0)
    else:
        warm_vec = torch.ones_like(eff_steps)
    if c_steps == 0:
        return warm_vec
    u = ((eff_steps - float(t_cool)) / float(c_steps)).clamp(min=0.0, max=1.0)
    if decay_shape == "1-sqrt":
        shape = 1.0 - torch.sqrt(u)
    elif decay_shape == "linear":
        shape = 1.0 - u
    else:
        shape = 0.5 * (1.0 + torch.cos(math.pi * u))
    cool_vec = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * shape
    return torch.where(eff_steps > float(t_cool), cool_vec, warm_vec)


def _normalize_sf_muon_param_groups(
    params: nn.Module | Iterable[torch.Tensor] | Iterable[dict[str, Any]],
    *,
    lr: float,
    weight_decay: float,
    router_lr_scale: float | None,
    muon_lr_scale: float,
    auto_classify_tensors: bool,
    modular_duality: bool = False,
) -> list[dict[str, Any]]:
    """Prepare param groups supporting `nn.Module`, `muP` groups, custom dicts, and raw tensors."""
    if isinstance(params, nn.Module):
        eff_router_scale = (1.0 / 3.0) if router_lr_scale is None else float(router_lr_scale)
        return _partition_model_parameters(
            params,
            lr=lr,
            weight_decay=weight_decay,
            router_lr_scale=eff_router_scale,
            enable_muon=True,
            muon_lr_scale=muon_lr_scale,
        )

    param_list = list(params)
    if not param_list:
        raise ValueError("optimizer got an empty parameter list")

    if isinstance(param_list[0], dict):
        groups: list[dict[str, Any]] = []
        for raw_g in param_list:
            if not (isinstance(raw_g, dict)):
                raise RuntimeError("Invariant violation: isinstance(raw_g, dict)")
            g = dict(raw_g)
            pre_mod_dual = bool(raw_g.get("modular_duality", False))
            g_params = list(g["params"])
            g["params"] = g_params
            role = str(g.get("mup_role", g.get("group_role", "")))

            if router_lr_scale is not None and role.startswith("router"):
                base_g_lr = float(g.get("lr", lr))
                g["lr"] = base_g_lr * float(router_lr_scale)

            if "use_muon" not in g:
                # Seamless `apply_mup_init_and_param_groups` compatibility: route `hidden_2d`
                # (2D & 3D MoE/dendritic weights) to NS-5 while preserving exact muP LR!
                if (
                    role == "hidden_2d"
                    and g_params
                    and all(
                        p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2
                        for p in g_params
                    )
                ):
                    g["use_muon"] = True
                    if muon_lr_scale != 1.0 and "lr" in g:
                        g["lr"] = float(g["lr"]) * float(muon_lr_scale)
                else:
                    g["use_muon"] = False
            if bool(g.get("use_muon", False)) and modular_duality:
                g["modular_duality"] = True
                if not pre_mod_dual and not bool(g.get("_mup_width_undone", False)):
                    w_sc = g.get("mup_width_lr_scale", g.get("mup_lr_scale"))
                    if isinstance(w_sc, (int, float)) and float(w_sc) > 0.0 and "lr" in g:
                        # Undo ONLY width `1/m_N` division, preserving Complete(d)P depth & SDE!
                        g["lr"] = float(g["lr"]) / float(w_sc)
                        g["_mup_width_undone"] = True
            groups.append(g)
        return groups

    # Raw iterable of Tensors
    tensors = [p for p in param_list if isinstance(p, torch.Tensor)]
    if not auto_classify_tensors:
        return [dict(params=tensors, lr=lr, weight_decay=weight_decay, use_muon=False)]

    muon_ps: list[torch.Tensor] = []
    adam_ps: list[torch.Tensor] = []
    for p in tensors:
        if p.ndim in (2, 3) and min(int(p.shape[-2]), int(p.shape[-1])) >= 2:
            muon_ps.append(p)
        else:
            adam_ps.append(p)
    groups = []
    if muon_ps:
        groups.append(
            dict(
                params=muon_ps,
                lr=lr * muon_lr_scale,
                weight_decay=weight_decay,
                use_muon=True,
                group_role="muon_hidden",
            )
        )
    if adam_ps:
        groups.append(
            dict(
                params=adam_ps,
                lr=lr,
                weight_decay=weight_decay,
                use_muon=False,
                group_role="adamw_default",
            )
        )
    return groups


class ScheduleFreeMuonOptimizer(torch.optim.Optimizer):
    """Schedule-Free Muon (`SF-Muon`): Polyak-Ruppert `x_t`/`y_t` + batched `bmm` NS-5.

    Unifies:
      - `ScheduleFreeAdamW` (Defazio et al., NeurIPS 2024) on 1D params, biases, norms,
        routers, embeddings, and readout heads (`use_muon=False`), WITH
      - Batched `bmm` Newton-Schulz-5 (`zeropower_via_newtonschulz5` from `autotuner_sota.py`)
        spectral orthogonalization + Schedule-Free Polyak averaging (`x_t` eval / `y_t` train)
        on 2D & 3D hidden weight matrices (`HighSNRMoELayer w1/w2 [E, D, d_ff]`, attention
        projections, tool projections; `use_muon=True`).
      - Optional Cautious Weight Decay (`(g * y) >= 0`, exact 0.0 decay on opposite signs).
      - Native compatibility with `apply_mup_init_and_param_groups` (`use_mup` per-group LR +
        explicit `router_lr_scale` support).
      - 0-D device tensor `step` (`int64`) & `weight_sum` (`float64`) states + native 0-sync,
        0-clone `found_inf` gating for seamless `PeriodicASAMController` NaN/Inf recovery.
      - Strictly 0 host-syncs (`_foreach_*` + `torch.bmm`), BF16 master FP32/FP64 states.
    """

    _supports_tensor_wd_mult: bool = True

    def __init__(
        self,
        params: nn.Module | Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-10,
        weight_decay: float = 1e-4,
        warmup_steps: int = 0,
        weight_lr_power: float = 2.0,
        router_lr_scale: float | None = None,
        muon_lr_scale: float = 1.0,
        muon_momentum: float = 0.0,
        ns_steps: int = 5,
        rms_match_adamw: bool = True,
        modular_duality: bool = False,
        use_bf16_ns: bool = False,
        use_polar_express: bool = False,
        nesterov_muon: bool = False,
        cautious_weight_decay: bool = False,
        allow_auto_train: bool = False,
        auto_classify_tensors: bool = True,
        use_wsd_bema_tail: bool = False,
        bema_kappa: float = 0.5,
        bema_eta: float = 0.5,
        bema_lag_scale: float = 1.0,
        bema_rho: float = 1.0,
        bema_preallocate_for_cudagraph: bool = False,
        bema_cpu_offload: bool = False,
        wsd_total_steps: int | None = None,
        wsd_warmup_frac: float = 0.05,
        wsd_cooldown_frac: float = 0.20,
        wsd_decay_shape: str = "1-sqrt",
        wsd_min_lr_ratio: float = 0.05,
        step_chunk_max_elems: int = _DEFAULT_STEP_CHUNK_MAX_ELEMS,
        ns_batch_max_bytes: int | None = None,
    ) -> None:
        if bool(use_bf16_ns):
            raise ValueError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): use_bf16_ns=True is forbidden; "
                "pure IEEE FP32 Polar-Express/NS-5 is mandatory."
            )
        if not isinstance(use_wsd_bema_tail, bool):
            raise ValueError(f"use_wsd_bema_tail must be a strict bool; got {use_wsd_bema_tail!r}")
        if not isinstance(bema_preallocate_for_cudagraph, bool):
            raise ValueError(
                "bema_preallocate_for_cudagraph must be a strict bool; "
                f"got {bema_preallocate_for_cudagraph!r}"
            )
        if not isinstance(bema_cpu_offload, bool):
            raise ValueError(f"bema_cpu_offload must be a strict bool; got {bema_cpu_offload!r}")
        if (
            isinstance(step_chunk_max_elems, bool)
            or not isinstance(step_chunk_max_elems, int)
            or step_chunk_max_elems < 1
        ):
            raise ValueError(
                f"step_chunk_max_elems must be an int >= 1; got {step_chunk_max_elems!r}"
            )
        ns_batch_v = self._validate_ns_batch_max_bytes(ns_batch_max_bytes)
        bk_v, be_v, bl_v, br_v = _validate_bema_hyperparams(
            bema_kappa, bema_eta, bema_lag_scale, bema_rho
        )
        wf_v, cf_v, ds_v, mr_v = _validate_wsd_schedule_params(
            wsd_warmup_frac, wsd_cooldown_frac, wsd_decay_shape, wsd_min_lr_ratio
        )
        if wsd_total_steps is not None:
            if (
                isinstance(wsd_total_steps, bool)
                or not isinstance(wsd_total_steps, int)
                or wsd_total_steps < 1
            ):
                raise ValueError(
                    f"wsd_total_steps must be None or an int >= 1; got {wsd_total_steps!r}"
                )
            wsd_phases: tuple[int, int, int] | None = _resolve_wsd_phase_counts(
                wsd_total_steps, wf_v, cf_v
            )
        else:
            wsd_phases = None

        self._use_polar_express = bool(use_polar_express)
        self._nesterov_muon = bool(nesterov_muon)
        if (
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or not math.isfinite(float(lr))
            or float(lr) <= 0.0
        ):
            raise ValueError(f"lr must be a finite float > 0; got {lr!r}")
        if (
            not isinstance(betas, tuple)
            or len(betas) != 2
            or not (0.0 <= _validate_real_finite(betas[0], "betas[0]") < 1.0)
            or not (0.0 <= _validate_real_finite(betas[1], "betas[1]") < 1.0)
        ):
            raise ValueError(f"betas must be in [0, 1); got {betas}")
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(float(eps))
            or float(eps) <= 0.0
        ):
            raise ValueError(f"eps must be a finite float > 0; got {eps!r}")
        if (
            isinstance(weight_decay, bool)
            or not isinstance(weight_decay, (int, float))
            or not math.isfinite(float(weight_decay))
            or float(weight_decay) < 0.0
        ):
            raise ValueError(f"weight_decay must be a finite float >= 0; got {weight_decay!r}")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
        if wsd_total_steps is not None and warmup_steps > 0 and wf_v > 0.0:
            raise ValueError(
                f"Cannot combine warmup_steps={warmup_steps} > 0 with "
                f"wsd_total_steps={wsd_total_steps} and wsd_warmup_frac={wf_v} > 0.0; "
                "set warmup_steps=0 or wsd_warmup_frac=0.0."
            )
        _validate_real_finite(weight_lr_power, "weight_lr_power")
        if router_lr_scale is not None:
            rls_f = _validate_real_finite(router_lr_scale, "router_lr_scale")
            if rls_f <= 0.0:
                raise ValueError(f"router_lr_scale must be > 0; got {router_lr_scale}")
        _validate_real_finite(muon_lr_scale, "muon_lr_scale")
        mm_f = _validate_real_finite(muon_momentum, "muon_momentum")
        if not (0.0 <= mm_f < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1); got {muon_momentum}")
        if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1; got {ns_steps}")

        param_groups = _normalize_sf_muon_param_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            router_lr_scale=router_lr_scale,
            muon_lr_scale=muon_lr_scale,
            auto_classify_tensors=auto_classify_tensors,
            modular_duality=bool(modular_duality),
        )

        defaults = dict(
            lr=float(lr),
            betas=(float(betas[0]), float(betas[1])),
            eps=float(eps),
            weight_decay=float(weight_decay),
            warmup_steps=int(warmup_steps),
            weight_lr_power=float(weight_lr_power),
            muon_momentum=float(muon_momentum),
            ns_steps=int(ns_steps),
            rms_match_adamw=bool(rms_match_adamw) and not bool(modular_duality),
            modular_duality=bool(modular_duality),
            use_bf16_ns=bool(use_bf16_ns),
            cautious_weight_decay=bool(cautious_weight_decay),
            step_chunk_max_elems=int(step_chunk_max_elems),
            ns_batch_max_bytes=ns_batch_v,
            bema_cpu_offload=bool(bema_cpu_offload),
            use_muon=False,
            group_role="adamw_default",
            train_mode=True,
        )
        super().__init__(param_groups, defaults)
        self.allow_auto_train = bool(allow_auto_train)
        self.use_wsd_bema_tail: bool = bool(use_wsd_bema_tail)
        self.bema_kappa: float = bk_v
        self.bema_eta: float = be_v
        self.bema_lag_scale: float = bl_v
        self.bema_rho: float = br_v
        self.bema_preallocate_for_cudagraph: bool = bool(bema_preallocate_for_cudagraph)
        self.bema_cpu_offload: bool = bool(bema_cpu_offload)
        self.step_chunk_max_elems: int = int(step_chunk_max_elems)
        self.ns_batch_max_bytes: int | None = ns_batch_v
        self.wsd_total_steps: int | None = wsd_total_steps
        self.wsd_warmup_frac: float = wf_v
        self.wsd_cooldown_frac: float = cf_v
        self.wsd_decay_shape: str = ds_v
        self.wsd_min_lr_ratio: float = mr_v
        self._wsd_phase_counts: tuple[int, int, int] | None = wsd_phases
        self._in_wsd_cooldown: bool = False
        self._bema_active: bool = bool(use_wsd_bema_tail and wsd_phases is not None)
        self._wsd_global_step_by_dev: dict[torch.device, torch.Tensor] = {}
        self._wsd_step_attempts: int = 0
        self._sf_triton_topo_cache: dict[Any, Any] = {}
        self._use_triton_commit: bool = True
        self._validated_offload_devs: set[torch.device] = set()
        self._subbatch_idx_cache: dict[tuple[torch.device, tuple[int, ...]], torch.Tensor] = {}
        self._bema_offload_stream_by_dev: dict[torch.device, Any] = {}
        self._bema_offload_stage_by_key: dict[
            tuple[torch.device, torch.dtype, int], torch.Tensor
        ] = {}
        self._bema_offload_gpu_slice_by_key: dict[
            tuple[torch.device, torch.dtype, int], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self._bema_pin_ring_by_key: dict[
            tuple[torch.device, int], tuple[list[tuple[torch.Tensor, threading.Event]], int]
        ] = {}
        self._bema_sc_pin_ring: tuple[list[tuple[torch.Tensor, threading.Event]], int] | None = None
        self._bema_offload_entered_pids: set[int] = set()
        self._bema_offload_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._bema_offload_pending: list[
            concurrent.futures.Future[
                tuple[torch.Tensor | None, torch.Tensor | None, int, bool, bool]
            ]
        ] = []

        persist_wsd_meta = self.use_wsd_bema_tail or (self.wsd_total_steps is not None)
        group_chunk_vals: list[int] = []
        group_ns_vals: list[int] = []
        group_offload_vals: list[bool] = []
        for group in self.param_groups:
            raw_g_chunk = group.get("step_chunk_max_elems", self.step_chunk_max_elems)
            g_chunk = self._validate_step_chunk_max_elems(raw_g_chunk)
            group["step_chunk_max_elems"] = g_chunk
            group_chunk_vals.append(g_chunk)
            raw_g_ns = group.get("ns_batch_max_bytes", self.ns_batch_max_bytes)
            g_ns = self._validate_ns_batch_max_bytes(raw_g_ns)
            group["ns_batch_max_bytes"] = g_ns
            if g_ns is not None:
                group_ns_vals.append(g_ns)
            raw_g_off = group.get("bema_cpu_offload", self.bema_cpu_offload)
            if not isinstance(raw_g_off, bool):
                raise ValueError(f"bema_cpu_offload must be a strict bool; got {raw_g_off!r}")
            group["bema_cpu_offload"] = raw_g_off
            group_offload_vals.append(raw_g_off)
            if group.get("use_muon", False):
                for p in group["params"]:
                    if p.ndim not in (2, 3):
                        raise ValueError(
                            f"SF-Muon groups require 2D or 3D tensors; got ndim={p.ndim}"
                        )
            if raw_g_off:
                seen_devs: set[torch.device] = set()
                for p in group["params"]:
                    if isinstance(p, torch.Tensor) and p.device not in seen_devs:
                        seen_devs.add(p.device)
                        validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
            if wsd_total_steps is not None and int(group.get("warmup_steps", 0)) > 0 and wf_v > 0.0:
                raise ValueError(
                    "Cannot combine warmup_steps > 0 in param_group with "
                    f"wsd_total_steps={wsd_total_steps} and wsd_warmup_frac={wf_v} > 0.0."
                )
            has_bema_keys = any(
                k in group for k in ("bema_kappa", "bema_eta", "bema_lag_scale", "bema_rho")
            )
            if has_bema_keys or persist_wsd_meta:
                gk, ge, gl, gr = _validate_bema_hyperparams(
                    group.get("bema_kappa", self.bema_kappa),
                    group.get("bema_eta", self.bema_eta),
                    group.get("bema_lag_scale", self.bema_lag_scale),
                    group.get("bema_rho", self.bema_rho),
                )
                if "bema_kappa" in group or persist_wsd_meta:
                    group["bema_kappa"] = gk
                if "bema_eta" in group or persist_wsd_meta:
                    group["bema_eta"] = ge
                if "bema_lag_scale" in group or persist_wsd_meta:
                    group["bema_lag_scale"] = gl
                if "bema_rho" in group or persist_wsd_meta:
                    group["bema_rho"] = gr
            if persist_wsd_meta:
                group["use_wsd_bema_tail"] = self.use_wsd_bema_tail
                group["bema_preallocate_for_cudagraph"] = self.bema_preallocate_for_cudagraph
                group["wsd_total_steps"] = self.wsd_total_steps
                group["wsd_warmup_frac"] = self.wsd_warmup_frac
                group["wsd_cooldown_frac"] = self.wsd_cooldown_frac
                group["wsd_decay_shape"] = self.wsd_decay_shape
                group["wsd_min_lr_ratio"] = self.wsd_min_lr_ratio
                group["in_wsd_cooldown"] = False
                group["bema_active"] = bool(self._bema_active)
                group["_wsd_init_lr"] = float(group["lr"])
                group["_wsd_peak_lr"] = 0.0
                group["_wsd_step_attempts"] = 0

        if group_chunk_vals:
            self.step_chunk_max_elems = min(group_chunk_vals)
        if group_ns_vals:
            self.ns_batch_max_bytes = min(group_ns_vals)
        if len(set(group_offload_vals)) > 1:
            raise ValueError(
                "Mixed bema_cpu_offload flags across param_groups are forbidden; "
                "set bema_cpu_offload uniformly across all groups."
            )
        if group_offload_vals and group_offload_vals[0]:
            self.bema_cpu_offload = True
            for group in self.param_groups:
                group["bema_cpu_offload"] = True
            self._validate_all_param_devices_for_offload()

        if self.use_wsd_bema_tail:
            self._assert_wsd_bema_strict_ieee_1934(check_grads=False)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        """Fail-closed `add_param_group` enforcing offload, chunking, NS batching & `#1934`."""
        if not hasattr(self, "_sf_triton_topo_cache"):
            super().add_param_group(param_group)
            return
        if not isinstance(param_group, dict):
            raise TypeError(f"param_group must be a dict; got {type(param_group).__name__}")
        grp = dict(param_group)
        raw_ps = grp.get("params")
        if isinstance(raw_ps, torch.Tensor):
            ps_list: list[Any] = [raw_ps]
            grp["params"] = ps_list
        elif raw_ps is not None:
            ps_list = list(raw_ps)
            grp["params"] = ps_list
        else:
            ps_list = []

        g_chunk = self._validate_step_chunk_max_elems(
            grp.get("step_chunk_max_elems", self.step_chunk_max_elems)
        )
        g_ns = self._validate_ns_batch_max_bytes(
            grp.get("ns_batch_max_bytes", self.ns_batch_max_bytes)
        )
        raw_g_off = grp.get("bema_cpu_offload", self.bema_cpu_offload)
        if not isinstance(raw_g_off, bool):
            raise ValueError(f"bema_cpu_offload must be a strict bool; got {raw_g_off!r}")
        if self.param_groups and raw_g_off != self.bema_cpu_offload:
            raise ValueError(
                "Mixed bema_cpu_offload flags across param_groups are forbidden "
                f"(optimizer={self.bema_cpu_offload}, new_group={raw_g_off})."
            )
        eff_offload = bool(raw_g_off)

        if grp.get("use_muon", False):
            for p in ps_list:
                if isinstance(p, torch.Tensor) and p.ndim not in (2, 3):
                    raise ValueError(f"SF-Muon groups require 2D or 3D tensors; got ndim={p.ndim}")
        if self.use_wsd_bema_tail or self._in_wsd_cooldown or self._bema_active:
            for p in ps_list:
                if isinstance(p, torch.Tensor) and p.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): WSD+BEMA requires "
                        f"torch.float32 or torch.float64 parameter, got {p.dtype}"
                    )
        if eff_offload:
            seen_devs: set[torch.device] = set()
            for p in ps_list:
                if isinstance(p, torch.Tensor) and p.device not in seen_devs:
                    seen_devs.add(p.device)
                    validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
                    self._validated_offload_devs.add(p.device)

        grp["step_chunk_max_elems"] = g_chunk
        grp["ns_batch_max_bytes"] = g_ns
        grp["bema_cpu_offload"] = eff_offload
        super().add_param_group(grp)
        self.step_chunk_max_elems = min(self.step_chunk_max_elems, g_chunk)
        if g_ns is not None:
            self.ns_batch_max_bytes = (
                g_ns if self.ns_batch_max_bytes is None else min(self.ns_batch_max_bytes, g_ns)
            )
        self._subbatch_idx_cache.clear()
        self._clear_sf_triton_cache()

    @classmethod
    def from_mup(
        cls,
        model: nn.Module,
        *,
        base_width: int = 128,
        width: int = 256,
        base_lr: float = 3e-4,
        weight_decay: float = 1e-2,
        router_lr_scale: float | None = None,
        apply_init: bool = True,
        reinit_weights: bool = False,
        **kwargs: Any,
    ) -> ScheduleFreeMuonOptimizer:
        """Build `ScheduleFreeMuonOptimizer` directly from verified `muP` parameter groups."""
        mup_groups = apply_mup_init_and_param_groups(
            model,
            base_width=base_width,
            width=width,
            base_lr=base_lr,
            weight_decay=weight_decay,
            apply_init=apply_init,
            reinit_weights=reinit_weights,
        )
        return cls(
            mup_groups,
            lr=base_lr,
            weight_decay=weight_decay,
            router_lr_scale=router_lr_scale,
            **kwargs,
        )

    def _assert_wsd_bema_strict_ieee_1934(self, *, check_grads: bool = False) -> None:
        """Enforce `#1934` strict IEEE-754 `FP32`/`FP64` policy on WSD+BEMA execution paths."""
        from mars_titan.ops.blackwell_async_concurrency import (
            assert_strict_ieee_fp32_runtime_policy,
        )

        first_dev: torch.device | None = None
        for group in self.param_groups:
            for p in group["params"]:
                if not isinstance(p, torch.Tensor):
                    continue
                if first_dev is None:
                    first_dev = p.device
                if p.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        f"STRICT_FP32_POLICY_VIOLATION (#1934): WSD+BEMA requires "
                        f"torch.float32 or torch.float64 parameter, got {p.dtype}"
                    )
                if check_grads and p.grad is not None:
                    if p.grad.dtype not in (torch.float32, torch.float64):
                        raise TypeError(
                            f"STRICT_FP32_POLICY_VIOLATION (#1934): WSD+BEMA requires "
                            f"torch.float32 or torch.float64 gradient, got {p.grad.dtype}"
                        )
        assert_strict_ieee_fp32_runtime_policy(device=first_dev)

    def _get_wsd_global_step_tensor(self, device: torch.device) -> torch.Tensor:
        g_t = self._wsd_global_step_by_dev.get(device)
        if g_t is None or g_t.device != device or g_t.dtype != torch.int64:
            g_t = torch.zeros((), device=device, dtype=torch.int64)
            self._wsd_global_step_by_dev[device] = g_t
        return g_t

    def _validate_all_param_devices_for_offload(self) -> None:
        if not self.bema_cpu_offload:
            return
        seen_devs: set[torch.device] = set()
        for group in self.param_groups:
            for p in group["params"]:
                if isinstance(p, torch.Tensor) and p.device not in seen_devs:
                    seen_devs.add(p.device)
                    validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
                    self._validated_offload_devs.add(p.device)

    def _validate_offload_policy_runtime(self) -> None:
        """Fail-closed per-step offload guard catching post-init `.to('cuda')` / flag mutations."""
        if not isinstance(self.bema_cpu_offload, bool):
            raise ValueError(
                f"bema_cpu_offload must be a strict bool; got {self.bema_cpu_offload!r}"
            )
        any_off = self.bema_cpu_offload
        for group in self.param_groups:
            raw_go = group.get("bema_cpu_offload", self.bema_cpu_offload)
            if not isinstance(raw_go, bool):
                raise ValueError(f"bema_cpu_offload must be a strict bool; got {raw_go!r}")
            if raw_go != self.bema_cpu_offload:
                raise ValueError(
                    "Mixed bema_cpu_offload flags across param_groups are forbidden "
                    f"(optimizer={self.bema_cpu_offload}, group={raw_go})."
                )
            any_off = any_off or raw_go
        if not any_off:
            return
        for group in self.param_groups:
            for p in group["params"]:
                if isinstance(p, torch.Tensor) and p.device not in self._validated_offload_devs:
                    validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
                    self._validated_offload_devs.add(p.device)

    def _get_cached_subbatch_idx(self, dev: torch.device, sub_idxs: list[int]) -> torch.Tensor:
        """Zero-sync cached device index vector (pinned non-blocking H2D on first miss)."""
        key = (dev, tuple(sub_idxs))
        idx_t = self._subbatch_idx_cache.get(key)
        if idx_t is not None:
            return idx_t
        if len(self._subbatch_idx_cache) >= 1024:
            self._subbatch_idx_cache.pop(next(iter(self._subbatch_idx_cache)))
        if dev.type == "cuda":
            cpu_t = torch.as_tensor(sub_idxs, dtype=torch.int64)
            pin_t = torch.empty((len(sub_idxs),), dtype=torch.int64, pin_memory=True)
            pin_t.copy_(cpu_t)
            idx_t = torch.empty((len(sub_idxs),), dtype=torch.int64, device=dev)
            idx_t.copy_(pin_t, non_blocking=True)
        else:
            idx_t = torch.as_tensor(sub_idxs, dtype=torch.int64, device=dev)
        self._subbatch_idx_cache[key] = idx_t
        return idx_t

    @staticmethod
    def _rollback_counters_on_reject(
        step_ts: list[torch.Tensor],
        wsum_ts: list[torch.Tensor],
        prev_steps_vec: torch.Tensor,
        prev_wsums_vec: torch.Tensor,
        ok_vec: torch.Tensor,
    ) -> None:
        """Zero-sync atomic restoration of `step` & `weight_sum` when overflow rejects a commit."""
        cur_steps = torch.stack(step_ts)
        cur_wsums = torch.stack(wsum_ts)
        torch._foreach_copy_(
            step_ts, list(torch.where(ok_vec, cur_steps, prev_steps_vec).unbind(0))
        )
        torch._foreach_copy_(
            wsum_ts, list(torch.where(ok_vec, cur_wsums, prev_wsums_vec).unbind(0))
        )

    def _bema_storage_device(self, p_device: torch.device) -> torch.device:
        return torch.device("cpu") if self.bema_cpu_offload else p_device

    def _drain_bema_offload_queue(self) -> None:
        if not self._bema_offload_pending:
            return
        pending = self._bema_offload_pending
        self._bema_offload_pending = []
        for fut in pending:
            b_step_t, ent_t, k_cand_int, commit_cool, commit_ent = fut.result()
            if commit_cool and b_step_t is not None:
                b_step_t.fill_(k_cand_int)
            if commit_ent and ent_t is not None:
                ent_t.fill_(True)

    def _get_bema_offload_stream(self, dev: torch.device) -> Any:
        stream = self._bema_offload_stream_by_dev.get(dev)
        if stream is None:
            stream = torch.cuda.Stream(device=dev)
            self._bema_offload_stream_by_dev[dev] = stream
        return stream

    def _get_bema_offload_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        if self._bema_offload_executor is None:
            self._bema_offload_executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="bema_cpu_offload",
            )
        return self._bema_offload_executor

    def _acquire_bema_pin_slot(
        self, dev: torch.device, dtype: torch.dtype, shape: tuple[int, ...], max_elems: int
    ) -> tuple[torch.Tensor, threading.Event]:
        """Acquire a slot from the fixed 4-slot pinned ring (`<= 4 * max_elems` bytes total)."""
        elem_sz = 4 if dtype == torch.float32 else 8
        n_el = 1
        for d in shape:
            n_el *= int(d)
        slot_bytes = max(int(max_elems) * elem_sz, n_el * elem_sz, 8)
        key = (dev, slot_bytes)
        entry = self._bema_pin_ring_by_key.get(key)
        if entry is None:
            if len(self._bema_pin_ring_by_key) >= 4:
                self._drain_bema_offload_queue()
                self._bema_pin_ring_by_key.clear()
            slots: list[tuple[torch.Tensor, threading.Event]] = []
            for _ in range(4):
                ev = threading.Event()
                ev.set()
                slots.append(
                    (
                        torch.empty(
                            (slot_bytes,), dtype=torch.uint8, pin_memory=(dev.type == "cuda")
                        ),
                        ev,
                    )
                )
            entry = (slots, 0)
        slots_l, idx = entry
        buf_u8, free_ev = slots_l[idx]
        self._bema_pin_ring_by_key[key] = (slots_l, (idx + 1) % len(slots_l))
        free_ev.wait()
        free_ev.clear()
        return buf_u8[: n_el * elem_sz].view(dtype).view(shape), free_ev

    def _acquire_bema_sc_pin_slot(self, dev: torch.device) -> tuple[torch.Tensor, threading.Event]:
        """Acquire a 48-byte `float64[6]` pinned scalar slot from the fixed 4-slot ring."""
        if self._bema_sc_pin_ring is None:
            slots: list[tuple[torch.Tensor, threading.Event]] = []
            for _ in range(4):
                ev = threading.Event()
                ev.set()
                slots.append(
                    (torch.empty((6,), dtype=torch.float64, pin_memory=(dev.type == "cuda")), ev)
                )
            self._bema_sc_pin_ring = (slots, 0)
        slots_l, idx = self._bema_sc_pin_ring
        sc_pin, free_ev = slots_l[idx]
        self._bema_sc_pin_ring = (slots_l, (idx + 1) % len(slots_l))
        free_ev.wait()
        free_ev.clear()
        return sc_pin, free_ev

    def _get_bema_stage_pin(
        self, dev: torch.device, dtype: torch.dtype, n_elems: int
    ) -> torch.Tensor:
        key = (dev, dtype, n_elems)
        buf = self._bema_offload_stage_by_key.get(key)
        if buf is None:
            if len(self._bema_offload_stage_by_key) >= 16:
                self._bema_offload_stage_by_key.clear()
            buf = torch.empty((n_elems,), dtype=dtype, pin_memory=(dev.type == "cuda"))
            self._bema_offload_stage_by_key[key] = buf
        return buf

    def _get_bema_gpu_slice_pair(
        self, dev: torch.device, dtype: torch.dtype, n_elems: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (dev, dtype, n_elems)
        pair = self._bema_offload_gpu_slice_by_key.get(key)
        if pair is None:
            if len(self._bema_offload_gpu_slice_by_key) >= 8:
                self._bema_offload_gpu_slice_by_key.clear()
            pair = (
                torch.empty((n_elems,), device=dev, dtype=dtype),
                torch.empty((n_elems,), device=dev, dtype=dtype),
            )
            self._bema_offload_gpu_slice_by_key[key] = pair
        return pair

    def _copy_tensor_to_host_targets_sliced(
        self,
        src: torch.Tensor,
        targets: tuple[torch.Tensor, ...],
        *,
        max_elems: int,
    ) -> None:
        """Copy `src` into host `targets` in `<= max_elems` slices (0 full-tensor GPU copy)."""
        if int(src.numel()) == 0:
            return
        dev = src.device
        if dev.type == "cpu":
            for dst in targets:
                dst.copy_(src)
            return
        self._drain_bema_offload_queue()
        d2h_stream = self._get_bema_offload_stream(dev)
        compute_ev = torch.cuda.Event()
        compute_ev.record(torch.cuda.current_stream(dev))
        d2h_stream.wait_event(compute_ev)
        for sl in self._iter_tensor_block_slices(tuple(src.shape), max_elems):
            src_sl = src[sl]
            n_el = int(src_sl.numel())
            pin_flat = self._get_bema_stage_pin(dev, src.dtype, n_el)
            pin_view = pin_flat.view(src_sl.shape)
            with torch.cuda.stream(d2h_stream):
                pin_view.copy_(src_sl, non_blocking=True)
                src_sl.record_stream(d2h_stream)
            ev = torch.cuda.Event()
            ev.record(d2h_stream)
            while not ev.query():
                time.sleep(0.00005)
            for dst in targets:
                dst[sl].copy_(pin_view)

    def _enqueue_cuda_bema_offload_slice(
        self,
        *,
        dev: torch.device,
        p_post: torch.Tensor,
        y_prev_host_slices: list[torch.Tensor] | None,
        anc_host: torch.Tensor,
        ema_host: torch.Tensor,
        ok_y_s: torch.Tensor,
        in_cool_s: torch.Tensor,
        safe_ent_s: torch.Tensor,
        beta_dt: torch.Tensor,
        one_m_beta_dt: torch.Tensor,
        max_elems: int,
        b_step_t: torch.Tensor | None = None,
        ent_t: torch.Tensor | None = None,
        k_cand_s: torch.Tensor | None = None,
        param_id: int | None = None,
    ) -> None:
        """Stream `p_post` D2H via fixed 4-slot pinned ring & run 2-pass atomic host BEMA commit."""
        if int(p_post.numel()) == 0:
            return
        d2h_stream = self._get_bema_offload_stream(dev)
        block_slices = self._iter_tensor_block_slices(tuple(p_post.shape), max_elems)

        k_cand_f64 = (
            k_cand_s.to(dtype=torch.float64)
            if k_cand_s is not None
            else torch.zeros((), device=dev, dtype=torch.float64)
        )
        # Stage 6 scalar values in `float64` (48 B pinned D2H) BEFORE recording `compute_ev` so
        # `d2h_stream` waits for BOTH `p_post` AND `sc_dev` to finish on the compute stream!
        sc_dev = torch.stack(
            [
                ok_y_s.to(dtype=torch.float64),
                in_cool_s.to(dtype=torch.float64),
                safe_ent_s.to(dtype=torch.float64),
                beta_dt.to(dtype=torch.float64),
                one_m_beta_dt.to(dtype=torch.float64),
                k_cand_f64,
            ]
        )
        compute_ev = torch.cuda.Event()
        compute_ev.record(torch.cuda.current_stream(dev))
        d2h_stream.wait_event(compute_ev)
        sc_pin, sc_free_ev = self._acquire_bema_sc_pin_slot(dev)
        with torch.cuda.stream(d2h_stream):
            sc_pin.copy_(sc_dev, non_blocking=True)
            sc_dev.record_stream(d2h_stream)
            p_post.record_stream(d2h_stream)
        sc_ev = torch.cuda.Event()
        sc_ev.record(d2h_stream)

        executor = self._get_bema_offload_executor()
        p_post_host_slices: list[torch.Tensor | None] = [None] * len(block_slices)

        # Stream every slice asynchronously through the fixed 4-slot pinned ring (deadlock-free
        # even for >4 slices because each slice's gather task releases its slot immediately!).
        for idx_sl, sl in enumerate(block_slices):
            p_sl = p_post[sl]
            pin_buf, sl_free_ev = self._acquire_bema_pin_slot(
                dev, ema_host.dtype, tuple(p_sl.shape), max_elems
            )
            with torch.cuda.stream(d2h_stream):
                src_sl = p_sl if p_sl.dtype == ema_host.dtype else p_sl.to(dtype=ema_host.dtype)
                pin_buf.copy_(src_sl, non_blocking=True)
                src_sl.record_stream(d2h_stream)
            sl_ev = torch.cuda.Event()
            sl_ev.record(d2h_stream)

            def _gather_slice(
                _idx: int = idx_sl,
                _pin: torch.Tensor = pin_buf,
                _ev: Any = sl_ev,
                _free: threading.Event = sl_free_ev,
                _keep_src: torch.Tensor = src_sl,
            ) -> None:
                try:
                    while not _ev.query():
                        time.sleep(0.00005)
                    p_post_host_slices[_idx] = _pin.clone()
                finally:
                    del _keep_src
                    _free.set()

            executor.submit(_gather_slice)

        def _host_apply_atomic(
            _keep_sc: torch.Tensor = sc_dev,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, int, bool, bool]:
            try:
                while not sc_ev.query():
                    time.sleep(0.00005)
                ok_y_b = bool(sc_pin[0] > 0.5)
                in_cool_b = bool(sc_pin[1] > 0.5)
                ent_b = bool(sc_pin[2] > 0.5)
                beta_h = sc_pin[3].clone().to(dtype=ema_host.dtype)
                one_m_beta_h = sc_pin[4].clone().to(dtype=ema_host.dtype)
                k_cand_int = int(round(float(sc_pin[5])))
            finally:
                del _keep_sc
                sc_free_ev.set()

            ok_cool_b = ok_y_b and in_cool_b
            ok_ent_b = ok_cool_b and ent_b
            if not ok_cool_b:
                p_post_host_slices.clear()
                return (b_step_t, ent_t, k_cand_int, False, False)

            ent_dt_h = (
                torch.ones((), dtype=ema_host.dtype)
                if ent_b
                else torch.zeros((), dtype=ema_host.dtype)
            )
            keep_dt_h = 1.0 - ent_dt_h

            # Pass 1: 2-pass atomic host finiteness check across ALL slices (ZERO partial writes!)
            all_fin = True
            for idx_sl, sl in enumerate(block_slices):
                post_sl = p_post_host_slices[idx_sl]
                if post_sl is None:
                    all_fin = False
                    break
                ema_sl = ema_host[sl]
                yp_sl = (
                    y_prev_host_slices[idx_sl]
                    if (y_prev_host_slices is not None and ent_b)
                    else None
                )
                if yp_sl is not None:
                    ec = ema_sl * keep_dt_h
                    ec.add_(yp_sl * ent_dt_h)
                else:
                    ec = ema_sl.clone()
                ec.mul_(one_m_beta_h)
                ec.add_(post_sl * beta_h)
                if not bool(torch.isfinite(ec).all()):
                    all_fin = False
                    del ec
                    break
                del ec

            if not all_fin:
                p_post_host_slices.clear()
                return (b_step_t, ent_t, k_cand_int, False, False)

            # Pass 2: atomic commit across all slices (only runs when 100% of slices are finite!)
            for idx_sl, sl in enumerate(block_slices):
                post_sl = p_post_host_slices[idx_sl]
                if post_sl is None:
                    continue
                anc_sl = anc_host[sl]
                ema_sl = ema_host[sl]
                yp_sl = (
                    y_prev_host_slices[idx_sl]
                    if (y_prev_host_slices is not None and ent_b)
                    else None
                )
                if yp_sl is not None:
                    if ok_ent_b:
                        anc_sl.copy_(yp_sl)
                    ec = ema_sl * keep_dt_h
                    ec.add_(yp_sl * ent_dt_h)
                else:
                    ec = ema_sl.clone()
                ec.mul_(one_m_beta_h)
                ec.add_(post_sl * beta_h)
                ema_sl.copy_(ec)
                del ec

            p_post_host_slices.clear()
            if param_id is not None:
                self._bema_offload_entered_pids.add(param_id)
            return (b_step_t, ent_t, k_cand_int, True, ok_ent_b)

        fut = executor.submit(_host_apply_atomic)
        self._bema_offload_pending.append(fut)

    def _clear_sf_triton_cache(self) -> None:
        if not self._sf_triton_topo_cache:
            return
        from mars_titan.models.mmarrs.fused_opt_triton_fp32 import _clear_sf_topo_cache

        _clear_sf_topo_cache(self._sf_triton_topo_cache)

    def _ensure_bema_buffers(
        self,
        st: dict[str, Any],
        *,
        p: torch.Tensor,
        y_cur: torch.Tensor,
        entered_init: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bema_dev = self._bema_storage_device(p.device)
        if (
            bema_dev.type == "cpu"
            and p.device.type == "cuda"
            and p.device not in self._validated_offload_devs
        ):
            validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
            self._validated_offload_devs.add(p.device)
        if "bema_anchor" not in st:
            clear_ns5_workspace_cache()
            if bema_dev == y_cur.device:
                st["bema_anchor"] = y_cur.clone()
                st["bema_ema"] = y_cur.clone()
            else:
                anc = torch.empty(y_cur.shape, dtype=y_cur.dtype, device=bema_dev)
                ema = torch.empty(y_cur.shape, dtype=y_cur.dtype, device=bema_dev)
                self._copy_tensor_to_host_targets_sliced(
                    y_cur, (anc, ema), max_elems=self.step_chunk_max_elems
                )
                st["bema_anchor"] = anc
                st["bema_ema"] = ema
            st["bema_step"] = torch.zeros((), device=p.device, dtype=torch.int64)
            st["bema_entered"] = (
                torch.ones((), device=p.device, dtype=torch.bool)
                if entered_init
                else torch.zeros((), device=p.device, dtype=torch.bool)
            )
            if entered_init:
                self._bema_offload_entered_pids.add(id(p))
            else:
                self._bema_offload_entered_pids.discard(id(p))
        else:
            bs = st.get("bema_step")
            if not isinstance(bs, torch.Tensor):
                init_bs = int(bs) if bs is not None else 0
                st["bema_step"] = torch.full((), init_bs, device=p.device, dtype=torch.int64)
            elif bs.device != p.device or bs.dtype != torch.int64:
                st["bema_step"] = bs.to(device=p.device, dtype=torch.int64)
            be = st.get("bema_entered")
            if not isinstance(be, torch.Tensor):
                init_be = bool(be) if be is not None else entered_init
                st["bema_entered"] = (
                    torch.ones((), device=p.device, dtype=torch.bool)
                    if init_be
                    else (st["bema_step"] > 0)
                )
            elif be.device != p.device or be.dtype != torch.bool:
                st["bema_entered"] = be.to(device=p.device, dtype=torch.bool)
        return (
            st["bema_anchor"],
            st["bema_ema"],
            st["bema_step"],
            st["bema_entered"],
        )

    def reset_polyak_for_cooldown(self) -> None:
        """Reset Polyak denominator `weight_sum -> 0.0` & re-center `(x, z)` at cooldown entry.

        Eliminates the `80%` pre-cooldown valley-wall iterate drag (`#3038`) AND Schedule-Free
        dual `z` windup while keeping live iterate `y_t` `0.000e+00` bit-exact continuous.
        """
        with torch.inference_mode(False), torch.no_grad():
            self._assert_wsd_bema_strict_ieee_1934(check_grads=False)
            if any(not group.get("train_mode", True) for group in self.param_groups):
                self.train()
            self._in_wsd_cooldown = True
            for group in self.param_groups:
                use_muon = bool(group.get("use_muon", False))
                muon_mom = float(group.get("muon_momentum", 0.0))
                cur_lr = float(group["lr"])
                init_lr = float(group.get("_wsd_init_lr", group.get("initial_lr", cur_lr)))
                peak_lr = float(group.get("_wsd_peak_lr", cur_lr))
                raw_plr = group.get("polyak_lr")
                plr = float(raw_plr) if raw_plr is not None else 0.0
                group["_wsd_anchor_lr"] = float(max(cur_lr, init_lr, peak_lr, plr))
                group["in_wsd_cooldown"] = True
                for p in group["params"]:
                    if not isinstance(p, torch.Tensor):
                        continue
                    if not p.requires_grad and not self.state.get(p):
                        continue
                    calc_dt = _calc_dtype(p.dtype)
                    y_cur = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                    st = self.state[p]
                    if "z" not in st:
                        st["z"] = y_cur.clone()
                        st["x"] = y_cur.clone()
                        if use_muon:
                            if muon_mom > 0.0:
                                st["momentum_buffer"] = torch.zeros_like(y_cur)
                        else:
                            st["exp_avg_sq"] = torch.zeros_like(y_cur)
                    else:
                        if use_muon and muon_mom > 0.0 and "momentum_buffer" not in st:
                            st["momentum_buffer"] = torch.zeros_like(y_cur)
                        elif (not use_muon) and "exp_avg_sq" not in st:
                            st["exp_avg_sq"] = torch.zeros_like(y_cur)
                        st["x"].copy_(y_cur)
                        st["z"].copy_(y_cur)
                    _, wsum_t = self._ensure_tensor_counters(st, device=p.device)
                    wsum_t.zero_()

    def enter_wsd_cooldown(self) -> None:
        """Reset Polyak `weight_sum -> 0.0` & anchor lag-free Tail `BEMA` (`arXiv:2508.00180`)."""
        with torch.inference_mode(False), torch.no_grad():
            self._drain_bema_offload_queue()
            self._validate_offload_policy_runtime()
            self._validate_all_param_devices_for_offload()
            for group in self.param_groups:
                _validate_bema_hyperparams(
                    group.get("bema_kappa", self.bema_kappa),
                    group.get("bema_eta", self.bema_eta),
                    group.get("bema_lag_scale", self.bema_lag_scale),
                    group.get("bema_rho", self.bema_rho),
                )
            self.reset_polyak_for_cooldown()
            self._in_wsd_cooldown = True
            self._bema_active = True
            for group in self.param_groups:
                gk, ge, gl, gr = _validate_bema_hyperparams(
                    group.get("bema_kappa", self.bema_kappa),
                    group.get("bema_eta", self.bema_eta),
                    group.get("bema_lag_scale", self.bema_lag_scale),
                    group.get("bema_rho", self.bema_rho),
                )
                group["in_wsd_cooldown"] = True
                group["bema_active"] = True
                group["bema_kappa"] = gk
                group["bema_eta"] = ge
                group["bema_lag_scale"] = gl
                group["bema_rho"] = gr
                max_chunk = self._group_chunk_max_elems(group)
                for p in group["params"]:
                    if not isinstance(p, torch.Tensor):
                        continue
                    if not p.requires_grad and not self.state.get(p):
                        continue
                    calc_dt = _calc_dtype(p.dtype)
                    y_cur = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                    st = self.state[p]
                    bema_dev = self._bema_storage_device(p.device)
                    if bema_dev == y_cur.device:
                        st["bema_anchor"] = y_cur.clone()
                        st["bema_ema"] = y_cur.clone()
                    else:
                        anc = torch.empty(y_cur.shape, dtype=y_cur.dtype, device=bema_dev)
                        ema = torch.empty(y_cur.shape, dtype=y_cur.dtype, device=bema_dev)
                        self._copy_tensor_to_host_targets_sliced(
                            y_cur, (anc, ema), max_elems=max_chunk
                        )
                        st["bema_anchor"] = anc
                        st["bema_ema"] = ema
                    st["bema_step"] = torch.zeros((), device=p.device, dtype=torch.int64)
                    st["bema_entered"] = torch.ones((), device=p.device, dtype=torch.bool)
                    self._bema_offload_entered_pids.add(id(p))
                    st.pop("bema_buf", None)
                    st.pop("bema_live_y", None)

    def state_dict(self) -> dict[str, Any]:
        """Drain any in-flight host BEMA offload tasks before serializing optimizer state."""
        self._drain_bema_offload_queue()
        return super().state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state & WSD/BEMA metadata while preserving `float64` `weight_sum`."""
        with torch.inference_mode(False), torch.no_grad():
            self._drain_bema_offload_queue()
            self._clear_sf_triton_cache()
            self._subbatch_idx_cache.clear()
            self._validated_offload_devs.clear()
            self._bema_offload_entered_pids.clear()

            saved_groups = state_dict.get("param_groups", [])
            loaded_offload_flags: list[bool] = []
            loaded_ns_vals: list[int | None] = []
            if isinstance(saved_groups, list):
                for s_grp in saved_groups:
                    if not isinstance(s_grp, dict):
                        continue
                    if "bema_cpu_offload" in s_grp:
                        raw_bo = s_grp["bema_cpu_offload"]
                        if not isinstance(raw_bo, bool):
                            raise ValueError(
                                f"bema_cpu_offload must be a strict bool; got {raw_bo!r}"
                            )
                        loaded_offload_flags.append(raw_bo)
                    if "ns_batch_max_bytes" in s_grp:
                        loaded_ns_vals.append(
                            self._validate_ns_batch_max_bytes(s_grp["ns_batch_max_bytes"])
                        )
                    if "step_chunk_max_elems" in s_grp:
                        self._validate_step_chunk_max_elems(s_grp["step_chunk_max_elems"])

            if len(set(loaded_offload_flags)) > 1:
                raise ValueError(
                    "Mixed bema_cpu_offload flags across param_groups in state_dict are forbidden."
                )
            target_offload = (
                loaded_offload_flags[0] if loaded_offload_flags else self.bema_cpu_offload
            )
            if target_offload:
                seen_devs: set[torch.device] = set()
                for grp in self.param_groups:
                    for p in grp["params"]:
                        if isinstance(p, torch.Tensor) and p.device not in seen_devs:
                            seen_devs.add(p.device)
                            validate_bema_cpu_offload_device_policy(p.device, bema_cpu_offload=True)
                            self._validated_offload_devs.add(p.device)

            raw_wsums_by_pid: dict[Any, float | torch.Tensor] = {}
            offloaded_bema_by_pid: dict[Any, tuple[torch.Tensor | None, torch.Tensor | None]] = {}
            raw_state = state_dict.get("state", {})
            sd_for_super = state_dict
            if isinstance(raw_state, dict):
                stripped_state: dict[Any, Any] | None = {} if target_offload else None
                for pid_key, sv in raw_state.items():
                    if isinstance(sv, dict):
                        if "weight_sum" in sv:
                            ws = sv["weight_sum"]
                            if isinstance(ws, torch.Tensor):
                                raw_wsums_by_pid[pid_key] = (
                                    ws.detach().clone().to(dtype=torch.float64)
                                )
                            elif isinstance(ws, (int, float)):
                                raw_wsums_by_pid[pid_key] = float(ws)
                        if stripped_state is not None:
                            sv_copy = dict(sv)
                            anc_sv = sv_copy.pop("bema_anchor", None)
                            ema_sv = sv_copy.pop("bema_ema", None)
                            if isinstance(anc_sv, torch.Tensor) or isinstance(ema_sv, torch.Tensor):
                                offloaded_bema_by_pid[pid_key] = (
                                    anc_sv if isinstance(anc_sv, torch.Tensor) else None,
                                    ema_sv if isinstance(ema_sv, torch.Tensor) else None,
                                )
                            stripped_state[pid_key] = sv_copy
                    elif stripped_state is not None:
                        stripped_state[pid_key] = sv
                if stripped_state is not None:
                    sd_for_super = dict(state_dict)
                    sd_for_super["state"] = stripped_state

            pid_for_live_param: dict[int, Any] = {}
            if isinstance(saved_groups, list) and len(saved_groups) == len(self.param_groups):
                for s_grp, l_grp in zip(saved_groups, self.param_groups, strict=True):
                    s_pids = s_grp.get("params", []) if isinstance(s_grp, dict) else []
                    l_ps = l_grp.get("params", [])
                    if len(s_pids) == len(l_ps):
                        for pid, lp in zip(s_pids, l_ps, strict=True):
                            if isinstance(lp, torch.Tensor):
                                pid_for_live_param[id(lp)] = pid

            super().load_state_dict(sd_for_super)

            self.bema_cpu_offload = bool(target_offload)
            host_dev = torch.device("cpu")
            self._wsd_global_step_by_dev.clear()
            flat_ps: list[torch.Tensor] = [
                p for grp in self.param_groups for p in grp["params"] if isinstance(p, torch.Tensor)
            ]
            for idx, p in enumerate(flat_ps):
                st = self.state.get(p)
                if not st:
                    continue
                lookup_pid = pid_for_live_param.get(id(p), idx)
                ws_saved: float | torch.Tensor | None = None
                if lookup_pid in raw_wsums_by_pid:
                    ws_saved = raw_wsums_by_pid[lookup_pid]
                elif idx in raw_wsums_by_pid:
                    ws_saved = raw_wsums_by_pid[idx]
                if ws_saved is not None:
                    if isinstance(ws_saved, torch.Tensor):
                        st["weight_sum"] = ws_saved.to(device=p.device, dtype=torch.float64)
                    else:
                        st["weight_sum"] = torch.full(
                            (), float(ws_saved), device=p.device, dtype=torch.float64
                        )
                self._ensure_tensor_counters(st, device=p.device)
                if target_offload:
                    off_pair = offloaded_bema_by_pid.get(lookup_pid, offloaded_bema_by_pid.get(idx))
                    if off_pair is not None:
                        calc_dt = _calc_dtype(p.dtype)
                        anc_s, ema_s = off_pair
                        if anc_s is not None:
                            anc_h = torch.empty(anc_s.shape, dtype=calc_dt, device=host_dev)
                            if anc_s.device.type == "cpu":
                                anc_h.copy_(
                                    anc_s if anc_s.dtype == calc_dt else anc_s.to(dtype=calc_dt)
                                )
                            else:
                                self._copy_tensor_to_host_targets_sliced(
                                    anc_s if anc_s.dtype == calc_dt else anc_s.to(dtype=calc_dt),
                                    (anc_h,),
                                    max_elems=self.step_chunk_max_elems,
                                )
                            st["bema_anchor"] = anc_h
                        if ema_s is not None:
                            ema_h = torch.empty(ema_s.shape, dtype=calc_dt, device=host_dev)
                            if ema_s.device.type == "cpu":
                                ema_h.copy_(
                                    ema_s if ema_s.dtype == calc_dt else ema_s.to(dtype=calc_dt)
                                )
                            else:
                                self._copy_tensor_to_host_targets_sliced(
                                    ema_s if ema_s.dtype == calc_dt else ema_s.to(dtype=calc_dt),
                                    (ema_h,),
                                    max_elems=self.step_chunk_max_elems,
                                )
                            st["bema_ema"] = ema_h
                if "bema_step" in st:
                    bs = st["bema_step"]
                    if isinstance(bs, torch.Tensor):
                        st["bema_step"] = bs.to(device=p.device, dtype=torch.int64)
                    else:
                        st["bema_step"] = torch.full(
                            (), int(bs), device=p.device, dtype=torch.int64
                        )
                if "bema_entered" in st:
                    be = st["bema_entered"]
                    if isinstance(be, torch.Tensor):
                        st["bema_entered"] = be.to(device=p.device, dtype=torch.bool)
                    else:
                        st["bema_entered"] = (
                            torch.ones((), device=p.device, dtype=torch.bool)
                            if bool(be)
                            else torch.zeros((), device=p.device, dtype=torch.bool)
                        )
                elif "bema_anchor" in st and "bema_step" in st:
                    st["bema_entered"] = st["bema_step"] > 0
                if "_wsd_global_step" in st:
                    gs_val = st["_wsd_global_step"]
                    if isinstance(gs_val, torch.Tensor):
                        gs_t = gs_val.to(device=p.device, dtype=torch.int64)
                    else:
                        gs_t = torch.full((), int(gs_val), device=p.device, dtype=torch.int64)
                    shared_gs = self._wsd_global_step_by_dev.get(p.device)
                    if shared_gs is None:
                        self._wsd_global_step_by_dev[p.device] = gs_t
                        st["_wsd_global_step"] = gs_t
                    else:
                        torch.maximum(shared_gs, gs_t, out=shared_gs)
                        st["_wsd_global_step"] = shared_gs

            in_cool = any(bool(g.get("in_wsd_cooldown", False)) for g in self.param_groups)
            bema_grp_on = any(bool(g.get("bema_active", False)) for g in self.param_groups)
            self._in_wsd_cooldown = bool(in_cool)

            g0 = self.param_groups[0] if self.param_groups else {}
            self.use_wsd_bema_tail = bool(g0.get("use_wsd_bema_tail", False)) or bema_grp_on
            if "bema_preallocate_for_cudagraph" in g0:
                self.bema_preallocate_for_cudagraph = bool(g0["bema_preallocate_for_cudagraph"])
            ref_g = next(
                (g for g in self.param_groups if "bema_kappa" in g),
                g0,
            )
            bk, be_p, bl, br = _validate_bema_hyperparams(
                ref_g.get("bema_kappa", self.bema_kappa),
                ref_g.get("bema_eta", self.bema_eta),
                ref_g.get("bema_lag_scale", self.bema_lag_scale),
                ref_g.get("bema_rho", self.bema_rho),
            )
            self.bema_kappa = bk
            self.bema_eta = be_p
            self.bema_lag_scale = bl
            self.bema_rho = br

            raw_tot = g0.get("wsd_total_steps", None)
            if raw_tot is not None:
                wf_l, cf_l, ds_l, mr_l = _validate_wsd_schedule_params(
                    g0.get("wsd_warmup_frac", self.wsd_warmup_frac),
                    g0.get("wsd_cooldown_frac", self.wsd_cooldown_frac),
                    g0.get("wsd_decay_shape", self.wsd_decay_shape),
                    g0.get("wsd_min_lr_ratio", self.wsd_min_lr_ratio),
                )
                self.wsd_total_steps = int(raw_tot)
                self.wsd_warmup_frac = wf_l
                self.wsd_cooldown_frac = cf_l
                self.wsd_decay_shape = ds_l
                self.wsd_min_lr_ratio = mr_l
                self._wsd_phase_counts = _resolve_wsd_phase_counts(self.wsd_total_steps, wf_l, cf_l)
            else:
                self.wsd_total_steps = None
                self._wsd_phase_counts = None

            self._bema_active = bool(
                bema_grp_on or (self.use_wsd_bema_tail and self._wsd_phase_counts is not None)
            )
            self._wsd_step_attempts = max(
                (int(g.get("_wsd_step_attempts", 0)) for g in self.param_groups),
                default=0,
            )

            loaded_chunks: list[int] = []
            loaded_ns_ints: list[int] = []
            has_ns_key = False
            for g in self.param_groups:
                if "step_chunk_max_elems" in g:
                    g_ck = self._validate_step_chunk_max_elems(g["step_chunk_max_elems"])
                    g["step_chunk_max_elems"] = g_ck
                    loaded_chunks.append(g_ck)
                if "ns_batch_max_bytes" in g:
                    has_ns_key = True
                    g_ns = self._validate_ns_batch_max_bytes(g["ns_batch_max_bytes"])
                    g["ns_batch_max_bytes"] = g_ns
                    if g_ns is not None:
                        loaded_ns_ints.append(g_ns)
                g["bema_cpu_offload"] = self.bema_cpu_offload
            if loaded_chunks:
                self.step_chunk_max_elems = min(loaded_chunks)
            if has_ns_key:
                self.ns_batch_max_bytes = min(loaded_ns_ints) if loaded_ns_ints else None
            for g in self.param_groups:
                if "step_chunk_max_elems" not in g:
                    g["step_chunk_max_elems"] = self.step_chunk_max_elems
                if "ns_batch_max_bytes" not in g:
                    g["ns_batch_max_bytes"] = self.ns_batch_max_bytes

    def eval(self) -> None:
        """Switch ALL parameters to BEMA tail iterate (in WSD cooldown) or Polyak `x_t` (0 B/p)."""
        with torch.inference_mode(False), torch.no_grad():
            self._drain_bema_offload_queue()
            if self.use_wsd_bema_tail or self._in_wsd_cooldown or self._bema_active:
                self._assert_wsd_bema_strict_ieee_1934(check_grads=False)
            for group in self.param_groups:
                if not group.get("train_mode", True):
                    continue
                bema_on = (
                    self.use_wsd_bema_tail
                    or bool(group.get("bema_active", False))
                    or self._bema_active
                )
                if bema_on:
                    _gk, eta, lag_scale, rho = _validate_bema_hyperparams(
                        group.get("bema_kappa", self.bema_kappa),
                        group.get("bema_eta", self.bema_eta),
                        group.get("bema_lag_scale", self.bema_lag_scale),
                        group.get("bema_rho", self.bema_rho),
                    )
                else:
                    eta = self.bema_eta
                    lag_scale = self.bema_lag_scale
                    rho = self.bema_rho
                same_ps: list[torch.Tensor] = []
                same_xs: list[torch.Tensor] = []
                buf_elems = 0
                max_chunk = self._group_chunk_max_elems(group)
                for p in group["params"]:
                    if not isinstance(p, torch.Tensor):
                        continue
                    st = self.state.get(p)
                    if not st:
                        continue
                    if bema_on and "bema_ema" in st and "bema_anchor" in st and "x" in st:
                        # MEM-BUG-01 (`0 B/p` eval): NEVER clone full-model `bema_live_y`!
                        # Each disjoint slice `sl` reads `y_cur[sl]` before overwriting `y_cur[sl]`,
                        # and `train()` reconstructs `y_t = (1 - beta1) * z_t + beta1 * x_t`
                        # (with `weight_sum == 0 -> x_t`) to `0.000e+00` bit-exact parity!
                        if same_ps:
                            torch._foreach_copy_(same_ps, same_xs)
                            same_ps.clear()
                            same_xs.clear()
                            buf_elems = 0
                        y_cur = p.detach()
                        ema_t = st["bema_ema"]
                        anc_t = st["bema_anchor"]
                        b_step = st["bema_step"]
                        ent_t = st.get("bema_entered")
                        x_t = st["x"]
                        calc_dt = ema_t.dtype
                        has_ent = isinstance(ent_t, torch.Tensor)
                        offloaded = ema_t.device != p.device
                        block_slices = self._iter_tensor_block_slices(tuple(y_cur.shape), max_chunk)
                        if lag_scale == 0.0:
                            for sl in block_slices:
                                if offloaded:
                                    ema_h = ema_t[sl]
                                    n_el = int(ema_h.numel())
                                    g_ema_flat, _ = self._get_bema_gpu_slice_pair(
                                        p.device, calc_dt, n_el
                                    )
                                    ema_sl = g_ema_flat.view(ema_h.shape)
                                    if p.device.type == "cuda":
                                        pin_e = torch.empty(
                                            ema_h.shape, dtype=calc_dt, pin_memory=True
                                        )
                                        pin_e.copy_(ema_h)
                                        ema_sl.copy_(pin_e, non_blocking=True)
                                    else:
                                        ema_sl.copy_(ema_h, non_blocking=True)
                                else:
                                    ema_sl = ema_t[sl]
                                if has_ent:
                                    tgt_sl = torch.where(ent_t, ema_sl, x_t[sl])
                                else:
                                    tgt_sl = ema_sl
                                y_cur[sl].copy_(
                                    tgt_sl if tgt_sl.dtype == p.dtype else tgt_sl.to(dtype=p.dtype)
                                )
                                if has_ent:
                                    del tgt_sl
                        else:
                            zero_f64 = torch.zeros((), device=p.device, dtype=torch.float64)
                            tau_k = rho + b_step.to(dtype=torch.float64)
                            alpha_f64 = torch.where(
                                b_step > 0, lag_scale * tau_k.pow(-eta), zero_f64
                            )
                            alpha_dt = alpha_f64.to(dtype=calc_dt)
                            for sl in block_slices:
                                y_sl = y_cur[sl]
                                if y_sl.dtype != calc_dt:
                                    y_sl = y_sl.to(dtype=calc_dt)
                                if offloaded:
                                    ema_h = ema_t[sl]
                                    anc_h = anc_t[sl]
                                    n_el = int(ema_h.numel())
                                    g_ema_flat, g_anc_flat = self._get_bema_gpu_slice_pair(
                                        p.device, calc_dt, n_el
                                    )
                                    ema_sl = g_ema_flat.view(ema_h.shape)
                                    anc_sl = g_anc_flat.view(anc_h.shape)
                                    if p.device.type == "cuda":
                                        pin_e = torch.empty(
                                            ema_h.shape, dtype=calc_dt, pin_memory=True
                                        )
                                        pin_e.copy_(ema_h)
                                        ema_sl.copy_(pin_e, non_blocking=True)
                                        pin_a = torch.empty(
                                            anc_h.shape, dtype=calc_dt, pin_memory=True
                                        )
                                        pin_a.copy_(anc_h)
                                        anc_sl.copy_(pin_a, non_blocking=True)
                                    else:
                                        ema_sl.copy_(ema_h, non_blocking=True)
                                        anc_sl.copy_(anc_h, non_blocking=True)
                                else:
                                    ema_sl = ema_t[sl]
                                    anc_sl = anc_t[sl]
                                # P2-4: In-place `diff_sl` reuse halves per-slice eval workspace.
                                diff_sl = y_sl - anc_sl
                                diff_sl.mul_(alpha_dt)
                                diff_sl.add_(ema_sl)
                                torch.where(torch.isfinite(diff_sl), diff_sl, ema_sl, out=diff_sl)
                                if has_ent:
                                    torch.where(ent_t, diff_sl, x_t[sl], out=diff_sl)
                                y_cur[sl].copy_(
                                    diff_sl
                                    if diff_sl.dtype == p.dtype
                                    else diff_sl.to(dtype=p.dtype)
                                )
                                del diff_sl
                        continue
                    if "x" in st:
                        target_t = st["x"]
                    else:
                        continue
                    if target_t.dtype == p.dtype:
                        n_el_p = int(p.numel())
                        if same_ps and buf_elems + n_el_p > max_chunk:
                            torch._foreach_copy_(same_ps, same_xs)
                            same_ps.clear()
                            same_xs.clear()
                            buf_elems = 0
                        same_ps.append(p)
                        same_xs.append(target_t)
                        buf_elems += n_el_p
                    else:
                        p.copy_(target_t.to(dtype=p.dtype))
                if same_ps:
                    torch._foreach_copy_(same_ps, same_xs)
                    same_ps.clear()
                    same_xs.clear()
                group["train_mode"] = False

    def train(self) -> None:
        """Restore live training iterate `y_t = (1 - beta1) * z_t + beta1 * x_t` (`0 B/p`)."""
        with torch.inference_mode(False), torch.no_grad():
            self._drain_bema_offload_queue()
            if self.use_wsd_bema_tail or self._in_wsd_cooldown or self._bema_active:
                self._assert_wsd_bema_strict_ieee_1934(check_grads=False)
            for group in self.param_groups:
                if group.get("train_mode", True):
                    continue
                same_ps_b: list[torch.Tensor] = []
                same_ys_b: list[torch.Tensor] = []
                pop_sts: list[dict[str, Any]] = []
                fallback_ps: list[torch.Tensor] = []
                for p in group["params"]:
                    if not isinstance(p, torch.Tensor):
                        continue
                    st = self.state.get(p)
                    if not st:
                        continue
                    if "bema_live_y" in st:
                        ly = st["bema_live_y"]
                        pop_sts.append(st)
                        if ly.dtype == p.dtype:
                            same_ps_b.append(p)
                            same_ys_b.append(ly)
                        else:
                            p.copy_(ly.to(dtype=p.dtype))
                    else:
                        fallback_ps.append(p)
                if same_ps_b:
                    torch._foreach_copy_(same_ps_b, same_ys_b)
                for st_pop in pop_sts:
                    st_pop.pop("bema_live_y", None)
                if not fallback_ps:
                    group["train_mode"] = True
                    continue
                iter_ps = fallback_ps

                beta1 = float(group["betas"][0])
                buckets: dict[
                    tuple[torch.device, torch.dtype, bool],
                    tuple[
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor],
                        list[torch.Tensor | None],
                    ],
                ] = {}
                for p in iter_ps:
                    st = self.state.get(p)
                    if st is not None and "x" in st and "z" in st:
                        x_t, z_t = st["x"], st["z"]
                        ws_t = st.get("weight_sum")
                        bkey = (p.device, x_t.dtype, p.dtype == x_t.dtype)
                        ps_b, xs_b, zs_b, ws_b = buckets.setdefault(bkey, ([], [], [], []))
                        ps_b.append(p)
                        xs_b.append(x_t)
                        zs_b.append(z_t)
                        ws_b.append(ws_t if isinstance(ws_t, torch.Tensor) else None)
                max_chunk = self._group_chunk_max_elems(group)
                for (_, _, same_dt), (ps_b, xs_b, zs_b, ws_b) in buckets.items():
                    one_m_b1 = 1.0 - beta1
                    for c_start, c_end in self._iter_param_chunks(ps_b, max_chunk):
                        ps_c = ps_b[c_start:c_end]
                        xs_c = xs_b[c_start:c_end]
                        zs_c = zs_b[c_start:c_end]
                        ws_c = ws_b[c_start:c_end]
                        if len(ps_c) == 1 and int(ps_c[0].numel()) > max_chunk:
                            p0 = ps_c[0]
                            p_det = p0.detach()
                            x0 = xs_c[0]
                            z0 = zs_c[0]
                            ws0 = ws_c[0]
                            is_zero_ws = (ws0 == 0.0) if ws0 is not None else None
                            for sl in self._iter_tensor_block_slices(tuple(p_det.shape), max_chunk):
                                y_sl = z0[sl] * one_m_b1
                                y_sl.add_(x0[sl], alpha=beta1)
                                ident_sl = (
                                    (is_zero_ws | (x0[sl] == z0[sl]))
                                    if is_zero_ws is not None
                                    else (x0[sl] == z0[sl])
                                )
                                torch.where(ident_sl, x0[sl], y_sl, out=y_sl)
                                del ident_sl
                                p_det[sl].copy_(y_sl if same_dt else y_sl.to(dtype=p0.dtype))
                                del y_sl
                        else:
                            ys_c = list(torch._foreach_mul(zs_c, one_m_b1))
                            torch._foreach_add_(ys_c, xs_c, alpha=beta1)
                            for y_t, x_t, z_t, ws_t in zip(ys_c, xs_c, zs_c, ws_c, strict=True):
                                ident_t = (
                                    ((ws_t == 0.0) | (x_t == z_t))
                                    if ws_t is not None
                                    else (x_t == z_t)
                                )
                                torch.where(ident_t, x_t, y_t, out=y_t)
                                del ident_t
                            if same_dt:
                                torch._foreach_copy_(ps_c, ys_c)
                            else:
                                for p, y_t in zip(ps_c, ys_c, strict=True):
                                    p.copy_(y_t.to(dtype=p.dtype))
                            del ys_c
                group["train_mode"] = True

    @staticmethod
    def _ensure_tensor_counters(
        st: dict[str, Any],
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        step_v = st.get("step")
        if not isinstance(step_v, torch.Tensor):
            init_s = int(step_v) if step_v is not None else 0
            step_v = torch.full((), init_s, device=device, dtype=torch.int64)
            st["step"] = step_v
        elif step_v.device != device or step_v.dtype != torch.int64:
            step_v = step_v.to(device=device, dtype=torch.int64)
            st["step"] = step_v

        wsum_v = st.get("weight_sum")
        if not isinstance(wsum_v, torch.Tensor):
            init_w = float(wsum_v) if wsum_v is not None else 0.0
            wsum_v = torch.full((), init_w, device=device, dtype=torch.float64)
            st["weight_sum"] = wsum_v
        elif wsum_v.device != device or wsum_v.dtype != torch.float64:
            wsum_v = wsum_v.to(device=device, dtype=torch.float64)
            st["weight_sum"] = wsum_v

        return step_v, wsum_v

    @staticmethod
    def _validate_step_chunk_max_elems(val: Any) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"step_chunk_max_elems must be an int >= 1; got {val!r}")
        return int(val)

    @staticmethod
    def _validate_ns_batch_max_bytes(val: Any) -> int | None:
        if val is None:
            return None
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"ns_batch_max_bytes must be None or an int >= 1; got {val!r}")
        return int(val)

    def _group_chunk_max_elems(self, group: dict[str, Any]) -> int:
        if "step_chunk_max_elems" in group:
            return self._validate_step_chunk_max_elems(group["step_chunk_max_elems"])
        return self.step_chunk_max_elems

    def _group_ns_batch_max_bytes(self, group: dict[str, Any], *, elem_size: int) -> int:
        raw_ns = group.get("ns_batch_max_bytes", self.ns_batch_max_bytes)
        ns_v = self._validate_ns_batch_max_bytes(raw_ns)
        if ns_v is not None:
            return ns_v
        max_chunk = self._group_chunk_max_elems(group)
        if max_chunk >= _DEFAULT_STEP_CHUNK_MAX_ELEMS:
            return _DEFAULT_NS_BATCH_MAX_BYTES
        return max_chunk * int(elem_size)

    @staticmethod
    def _iter_ns_shape_subbatches(
        ps_b: list[torch.Tensor],
        *,
        ns_max_bytes: int,
        elem_size: int,
        avoid_large_strided_bmm: bool = False,
    ) -> list[list[int]]:
        """Group Muon params by `(ndim, rows, cols)` and pack into `<= ns_max_bytes` batches."""
        shape_groups: dict[tuple[int, int, int], list[int]] = {}
        for idx, p in enumerate(ps_b):
            rc = (int(p.ndim), int(p.shape[-2]), int(p.shape[-1]))
            shape_groups.setdefault(rc, []).append(idx)

        small_cap_bytes = min(ns_max_bytes, 16 * 1024 * 1024)
        subbatches: list[list[int]] = []
        for (_ndim_g, rows, cols), idxs in shape_groups.items():
            # On DGX GB10 (`sm_121`, 48 SMs), CUDA 13.0 cuBLAS `sgemmStridedBatched` (`B >= 2`)
            # drops from `256x128` to `128x32` SIMT SGEMM for `min(R, C) >= 768` (`1.6-1.9x` slower
            # per matrix than `B = 1` `cublasSgemm`, whereas `B >= 2` wins `2.1-3.8x` at `D < 768`).
            if avoid_large_strided_bmm and min(rows, cols) >= 768:
                for idx in idxs:
                    subbatches.append([idx])
                continue
            cur: list[int] = []
            cur_bytes = 0
            cur_slices = 0
            for idx in idxs:
                p = ps_b[idx]
                p_bytes = int(p.numel()) * int(elem_size)
                p_slices = 1 if p.ndim == 2 else int(p.shape[0])
                can_pack = (
                    bool(cur)
                    and (cur_bytes + p_bytes <= ns_max_bytes)
                    and ((cur_slices + p_slices <= 4) or (cur_bytes + p_bytes <= small_cap_bytes))
                )
                if cur and not can_pack:
                    subbatches.append(cur)
                    cur = [idx]
                    cur_bytes = p_bytes
                    cur_slices = p_slices
                else:
                    cur.append(idx)
                    cur_bytes += p_bytes
                    cur_slices += p_slices
            if cur:
                subbatches.append(cur)
        return subbatches

    @staticmethod
    def _iter_param_chunks(
        ps_b: list[torch.Tensor],
        max_elems: int,
    ) -> list[tuple[int, int]]:
        """Partition a parameter bucket into contiguous `[start, end)` chunks `<= max_elems`."""
        n = len(ps_b)
        if n == 0:
            return []
        chunks: list[tuple[int, int]] = []
        start = 0
        acc = 0
        for idx, p in enumerate(ps_b):
            n_el = int(p.numel())
            if idx > start and acc + n_el > max_elems:
                chunks.append((start, idx))
                start = idx
                acc = n_el
            else:
                acc += n_el
        chunks.append((start, n))
        return chunks

    @staticmethod
    def _iter_tensor_block_slices(
        shape: tuple[int, ...],
        max_elems: int,
    ) -> list[tuple[int | slice, ...]]:
        """Partition ANY `shape` into disjoint zero-copy view slices of `<= max_elems` elements.

        Works on arbitrary strided / non-contiguous / transposed layouts (`rows > cols` NS-5
        outputs, transposed `.grad`, non-contiguous `Parameter`) with `0` `.contiguous()` copies.
        """
        if not shape:
            return [()]
        total = math.prod(shape)
        if total == 0:
            return []
        if total <= max_elems:
            return [(slice(None),)]

        ndim = len(shape)
        suffix_prods = [1] * (ndim + 1)
        for d in range(ndim - 1, -1, -1):
            suffix_prods[d] = suffix_prods[d + 1] * shape[d]

        split_dim = ndim - 1
        for d in range(ndim):
            if suffix_prods[d + 1] <= max_elems:
                split_dim = d
                break

        inner = suffix_prods[split_dim + 1]
        step = max(1, max_elems // inner)
        dim_sz = shape[split_dim]

        if split_dim == 0:
            return [(slice(s, min(s + step, dim_sz)),) for s in range(0, dim_sz, step)]

        prefixes: list[tuple[int, ...]] = [()]
        for d in range(split_dim):
            prefixes = [(*pref, idx) for pref in prefixes for idx in range(shape[d])]

        out: list[tuple[int | slice, ...]] = []
        for pref in prefixes:
            for s in range(0, dim_sz, step):
                out.append((*pref, slice(s, min(s + step, dim_sz))))
        return out

    def _resolve_group_wsd_peak_and_drop(
        self,
        group: dict[str, Any],
        *,
        lr: float,
        wsd_phases: tuple[int, int, int] | None,
        manual_cool: bool,
    ) -> tuple[float, float, bool]:
        """Resolve group-level WSD peak LR & host LR-drop flag ONCE per bucket before chunking."""
        raw_plr = group.get("polyak_lr")
        init_lr = float(group.get("_wsd_init_lr", lr))
        peak_lr = float(group.get("_wsd_peak_lr", 0.0))
        host_lr_dropped = False
        if self.use_wsd_bema_tail and wsd_phases is None:
            host_lr_dropped = (peak_lr > 0.0 and lr < peak_lr * (1.0 - _WSD_LR_DROP_REL_TOL)) or (
                raw_plr is not None and float(raw_plr) > lr * (1.0 + _WSD_LR_DROP_REL_TOL)
            )
            if not host_lr_dropped and not manual_cool and lr > peak_lr:
                peak_lr = lr
                group["_wsd_peak_lr"] = lr
        return init_lr, peak_lr, host_lr_dropped

    @staticmethod
    def _batch_finiteness_mask(tensors: list[torch.Tensor]) -> torch.Tensor:
        if all(t.numel() > 0 for t in tensors):
            return torch.isfinite(torch.stack(torch._foreach_norm(tensors, ord=math.inf)))
        return torch.stack([torch.isfinite(t).all() for t in tensors])

    @staticmethod
    def _compute_schedule_tensors(
        step_ts: list[torch.Tensor],
        wsum_ts: list[torch.Tensor],
        *,
        lr: float,
        warmup_steps: int,
        r_pow: float,
        device: torch.device,
        found_inf: torch.Tensor | None,
        polyak_lr: float | None = None,
        lr_mult_t: torch.Tensor | None = None,
        wsd_phases: tuple[int, int, int] | None = None,
        wsd_decay_shape: str = "1-sqrt",
        wsd_min_lr_ratio: float = 0.05,
        wsd_global_step: torch.Tensor | None = None,
        gf_vec: torch.Tensor | None = None,
        in_cool_vec: torch.Tensor | None = None,
        enter_vec: torch.Tensor | None = None,
        pinned_cool_lr: float | None = None,
        beta1: float = 0.0,
        use_bema_ema_floor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Vectorized 0-sync Schedule-Free step/weight_sum update with atomic finiteness gate."""
        n_p = len(step_ts)
        valid_b: torch.Tensor | None = (
            (~found_inf).to(device=device, dtype=torch.bool) if found_inf is not None else None
        )
        if gf_vec is not None:
            gate_i64_list = list(gf_vec.to(dtype=torch.int64).unbind(0))
            torch._foreach_add_(step_ts, gate_i64_list)
            gate_f64: torch.Tensor | None = gf_vec.to(dtype=torch.float64)
        elif valid_b is not None:
            gate_i64 = valid_b.to(dtype=torch.int64)
            gate_f64 = valid_b.to(dtype=torch.float64)
            torch._foreach_add_(step_ts, [gate_i64] * n_p)
        else:
            gate_f64 = None
            torch._foreach_add_(step_ts, 1)

        steps_f64 = torch.stack(step_ts).to(dtype=torch.float64)
        eff_steps = steps_f64.clamp_min(1.0)
        if warmup_steps > 0:
            sched_vec = (eff_steps / float(warmup_steps)).clamp(max=1.0)
        else:
            sched_vec = torch.ones_like(eff_steps)

        if enter_vec is not None:
            keep_wsum_ts = list((~enter_vec).to(dtype=torch.float64).unbind(0))
            torch._foreach_mul_(wsum_ts, keep_wsum_ts)

        if wsd_phases is not None:
            w_st, c_st, t_cool = wsd_phases
            if wsd_global_step is not None:
                wsd_eff_f64 = (
                    wsd_global_step.to(dtype=torch.float64).clamp_min(1.0).expand_as(eff_steps)
                )
            else:
                wsd_eff_f64 = eff_steps
            wsd_mult_vec = _compute_wsd_lr_mult_vec_f64(
                wsd_eff_f64,
                w_steps=w_st,
                c_steps=c_st,
                t_cool=t_cool,
                decay_shape=wsd_decay_shape,
                min_lr_ratio=wsd_min_lr_ratio,
            )
            lr_vec = sched_vec * float(lr) * wsd_mult_vec
            if isinstance(lr_mult_t, torch.Tensor):
                lr_vec = lr_vec * lr_mult_t.detach().to(device=device, dtype=torch.float64).reshape(
                    ()
                )
            if in_cool_vec is not None and pinned_cool_lr is not None:
                polyak_mult_vec = torch.where(
                    in_cool_vec, torch.ones_like(wsd_mult_vec), wsd_mult_vec
                )
                polyak_lr_vec = sched_vec * float(pinned_cool_lr) * polyak_mult_vec
            else:
                eff_polyak_lr = (
                    float(max(float(lr), float(polyak_lr))) if polyak_lr is not None else float(lr)
                )
                polyak_lr_vec = sched_vec * eff_polyak_lr * wsd_mult_vec
        else:
            lr_vec = sched_vec * float(lr)
            if isinstance(lr_mult_t, torch.Tensor):
                lr_vec = lr_vec * lr_mult_t.detach().to(device=device, dtype=torch.float64).reshape(
                    ()
                )
            if in_cool_vec is not None and pinned_cool_lr is not None:
                polyak_lr_vec = torch.where(in_cool_vec, sched_vec * float(pinned_cool_lr), lr_vec)
                if polyak_lr is not None:
                    polyak_lr_vec = torch.maximum(polyak_lr_vec, sched_vec * float(polyak_lr))
            else:
                eff_polyak_lr = (
                    float(max(float(lr), float(polyak_lr))) if polyak_lr is not None else float(lr)
                )
                polyak_lr_vec = sched_vec * eff_polyak_lr

        if gate_f64 is not None:
            lr_vec = lr_vec * gate_f64
            polyak_lr_vec = polyak_lr_vec * gate_f64

        weight_vec = torch.where(
            polyak_lr_vec > 0.0, polyak_lr_vec.pow(r_pow), torch.zeros_like(polyak_lr_vec)
        )
        torch._foreach_add_(wsum_ts, list(weight_vec.unbind(0)))
        wsums_f64 = torch.stack(wsum_ts)
        ckp1_vec = torch.where(
            wsums_f64 > 0.0,
            weight_vec / wsums_f64.clamp_min(1e-30),
            torch.zeros_like(wsums_f64),
        )
        # EXP-35EP-BUG-01 (`P1`): Exact stability-ceiling law eliminating the `10x` cooldown-reset
        # `y_t` step-size impulse when `weight_sum -> 0` sets `c_1 = 1.0`. Guarantees
        # `((1 - beta1) + beta1 * c_use) * lr_eff <= (1 - beta1) * pinned_cool_lr` (`<= 1.000x`
        # pre-cooldown steady state!) while preserving `weight_sum == k * pinned_cool_lr^r` and
        # automatically releasing control back to WSD decay once `lr_k <= lr_cap`.
        if in_cool_vec is not None and pinned_cool_lr is not None and beta1 > 0.0:
            one_m_b1 = 1.0 - float(beta1)
            cool_active = in_cool_vec & (ckp1_vec > 0.0)
            c_use = ckp1_vec.clamp_min(one_m_b1) if use_bema_ema_floor else ckp1_vec
            lr_cap = (one_m_b1 * float(pinned_cool_lr)) / (one_m_b1 + float(beta1) * c_use)
            lr_vec = torch.where(cool_active, torch.minimum(lr_vec, lr_cap), lr_vec)
            if use_bema_ema_floor:
                ckp1_vec = torch.where(cool_active, c_use, ckp1_vec)
        return lr_vec, ckp1_vec, eff_steps, valid_b

    def _prepare_bucket_bema_and_schedule(
        self,
        *,
        group: dict[str, Any],
        ps_b: list[torch.Tensor],
        ys_b: list[torch.Tensor],
        step_ts: list[torch.Tensor],
        wsum_ts: list[torch.Tensor],
        raw_gf_vec: torch.Tensor,
        lr: float,
        beta1: float,
        warmup_steps: int,
        r_pow: float,
        dev: torch.device,
        found_inf: torch.Tensor | None,
        bucket_has_existing_bema: bool = False,
        bucket_init_lr: float | None = None,
        bucket_peak_lr: float | None = None,
        bucket_host_lr_dropped: bool | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
        tuple[
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
        ]
        | None,
    ]:
        valid_b = (~found_inf).to(device=dev, dtype=torch.bool) if found_inf is not None else None
        gf_vec = (raw_gf_vec & valid_b) if valid_b is not None else raw_gf_vec

        raw_plr = group.get("polyak_lr")
        anchor_plr = group.get("_wsd_anchor_lr")
        eff_plr: float | None
        if raw_plr is not None and anchor_plr is not None:
            eff_plr = float(max(float(raw_plr), float(anchor_plr)))
        elif raw_plr is not None:
            eff_plr = float(raw_plr)
        elif anchor_plr is not None:
            eff_plr = float(anchor_plr)
        else:
            eff_plr = None

        raw_lr_m = group.get("_wd_lr_mult_t")
        lr_mult_t = raw_lr_m if isinstance(raw_lr_m, torch.Tensor) else None
        wsd_phases = self._wsd_phase_counts
        wsd_gs = self._get_wsd_global_step_tensor(dev) if wsd_phases is not None else None

        bema_on_group = (
            self.use_wsd_bema_tail or bool(group.get("bema_active", False)) or self._bema_active
        )
        manual_cool = bool(group.get("in_wsd_cooldown", False)) or self._in_wsd_cooldown
        if (
            bucket_init_lr is not None
            and bucket_peak_lr is not None
            and bucket_host_lr_dropped is not None
        ):
            init_lr = float(bucket_init_lr)
            peak_lr = float(bucket_peak_lr)
            host_lr_dropped = bool(bucket_host_lr_dropped)
        else:
            init_lr, peak_lr, host_lr_dropped = self._resolve_group_wsd_peak_and_drop(
                group, lr=lr, wsd_phases=wsd_phases, manual_cool=manual_cool
            )

        if wsd_phases is not None:
            _, c_st, t_cool = wsd_phases
            alloc_bema = bema_on_group and (
                c_st > 0
                and (self.bema_preallocate_for_cudagraph or (self._wsd_step_attempts >= t_cool))
            )
        else:
            alloc_bema = bema_on_group and (
                self.bema_preallocate_for_cudagraph
                or manual_cool
                or host_lr_dropped
                or (lr_mult_t is not None)
            )

        has_existing_bema = bema_on_group and (
            bucket_has_existing_bema or any("bema_anchor" in self.state[p] for p in ps_b)
        )
        use_bema_bucket = alloc_bema or has_existing_bema

        in_cool_vec: torch.Tensor | None = None
        enter_vec: torch.Tensor | None = None
        pinned_cool_lr: float | None = None
        bema_state_b: (
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
            ]
            | None
        ) = None

        if use_bema_bucket:
            ancs_b: list[torch.Tensor] = []
            emas_b: list[torch.Tensor] = []
            b_steps_b: list[torch.Tensor] = []
            ents_b: list[torch.Tensor] = []
            for p, y_prev in zip(ps_b, ys_b, strict=True):
                anc_t, ema_t, bs_t, ent_t = self._ensure_bema_buffers(
                    self.state[p], p=p, y_cur=y_prev, entered_init=False
                )
                ancs_b.append(anc_t)
                emas_b.append(ema_t)
                b_steps_b.append(bs_t)
                ents_b.append(ent_t)
            bema_state_b = (ancs_b, emas_b, b_steps_b, ents_b)
            entered_vec = torch.stack(ents_b)
            if wsd_phases is not None and wsd_gs is not None:
                _, c_st, t_cool = wsd_phases
                cool_0d = (
                    (wsd_gs > t_cool) if c_st > 0 else torch.zeros((), device=dev, dtype=torch.bool)
                )
                in_cool_vec = entered_vec | cool_0d
            else:
                cond_0d = (
                    torch.ones((), device=dev, dtype=torch.bool)
                    if (manual_cool or host_lr_dropped)
                    else torch.zeros((), device=dev, dtype=torch.bool)
                )
                if lr_mult_t is not None:
                    lm_f64 = lr_mult_t.detach().to(device=dev, dtype=torch.float64).reshape(())
                    cond_0d = cond_0d | (lm_f64 < (1.0 - _WSD_LR_DROP_REL_TOL))
                in_cool_vec = entered_vec | cond_0d
            enter_vec = (~entered_vec) & in_cool_vec & gf_vec
            plr_f = float(eff_plr) if eff_plr is not None else 0.0
            pinned_cool_lr = float(max(lr, init_lr, peak_lr, plr_f))
        elif manual_cool:
            in_cool_vec = torch.ones((len(ps_b),), device=dev, dtype=torch.bool)
            plr_f = float(eff_plr) if eff_plr is not None else 0.0
            pinned_cool_lr = float(max(lr, init_lr, peak_lr, plr_f))

        lr_vec, ckp1_vec, eff_steps, _ = self._compute_schedule_tensors(
            step_ts,
            wsum_ts,
            lr=lr,
            warmup_steps=warmup_steps,
            r_pow=r_pow,
            device=dev,
            found_inf=found_inf,
            polyak_lr=eff_plr,
            lr_mult_t=lr_mult_t,
            wsd_phases=wsd_phases,
            wsd_decay_shape=self.wsd_decay_shape,
            wsd_min_lr_ratio=self.wsd_min_lr_ratio,
            wsd_global_step=wsd_gs,
            gf_vec=gf_vec,
            in_cool_vec=in_cool_vec,
            enter_vec=enter_vec,
            pinned_cool_lr=pinned_cool_lr,
            beta1=beta1,
            use_bema_ema_floor=use_bema_bucket,
        )
        return (
            lr_vec,
            ckp1_vec,
            eff_steps,
            gf_vec,
            use_bema_bucket,
            in_cool_vec,
            enter_vec,
            bema_state_b,
        )

    def _commit_single_large_param_sliced(
        self,
        *,
        group: dict[str, Any],
        dev: torch.device,
        calc_dt: torch.dtype,
        same_dt: bool,
        beta1: float,
        p: torch.Tensor,
        y_t: torch.Tensor,
        x_t: torch.Tensor,
        z_t: torch.Tensor,
        u_t: torch.Tensor,
        lr_s: torch.Tensor,
        ckp1_s: torch.Tensor,
        gf_s: torch.Tensor,
        use_bema_bucket: bool,
        in_cool_s: torch.Tensor | None,
        enter_s: torch.Tensor | None,
        bema_single: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """2-pass block-slice atomic commit bounding peak temps to `O(step_chunk_max_elems)`."""
        chunk_sz = self._group_chunk_max_elems(group)
        neg_lr_s = (-lr_s).to(dtype=calc_dt)
        ckp1_dt = ckp1_s.to(dtype=calc_dt)
        one_m_ckp1_dt = 1.0 - ckp1_dt
        one_m_b1 = 1.0 - beta1
        u_t.mul_(neg_lr_s)

        p_det = p.detach()
        block_slices = self._iter_tensor_block_slices(tuple(p_det.shape), chunk_sz)

        has_enter = enter_s is not None
        if enter_s is not None:
            y_fin = self._batch_finiteness_mask([y_t])[0]
            safe_ent_s = enter_s & y_fin
            ent_dt_s = safe_ent_s.to(dtype=calc_dt)
            keep_dt_s = 1.0 - ent_dt_s
        else:
            safe_ent_s = None
            ent_dt_s = None
            keep_dt_s = None

        bema_on = (
            use_bema_bucket
            and bema_single is not None
            and in_cool_s is not None
            and enter_s is not None
        )
        if bema_on and bema_single is not None and enter_s is not None:
            anc_t, ema_t, b_step_t, ent_t = bema_single
            kappa, _eta, _lag, rho = _validate_bema_hyperparams(
                group.get("bema_kappa", self.bema_kappa),
                group.get("bema_eta", self.bema_eta),
                group.get("bema_lag_scale", self.bema_lag_scale),
                group.get("bema_rho", self.bema_rho),
            )
            zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
            k_cand = torch.where(enter_s, zero_i64, b_step_t) + 1
            tau_s = rho + k_cand.to(dtype=torch.float64)
            beta_dt = tau_s.pow(-kappa).to(dtype=calc_dt)
            one_m_beta_dt = 1.0 - beta_dt
        else:
            anc_t = ema_t = b_step_t = ent_t = None
            k_cand = beta_dt = one_m_beta_dt = None

        # Pass 1: exact 0-sync finiteness reduction across disjoint strided view slices
        bema_offloaded = bema_on and ema_t is not None and ema_t.device != dev
        fin_z = torch.ones((), device=dev, dtype=torch.bool)
        fin_x = torch.ones((), device=dev, dtype=torch.bool)
        fin_y = torch.ones((), device=dev, dtype=torch.bool)
        fin_yn_p = torch.ones((), device=dev, dtype=torch.bool)
        fin_ema = torch.ones((), device=dev, dtype=torch.bool)

        for sl in block_slices:
            su = u_t[sl]
            zs = z_t[sl]
            xs = x_t[sl]
            if has_enter and ent_dt_s is not None and keep_dt_s is not None:
                ye = y_t[sl] * ent_dt_s
                zc = zs * keep_dt_s
                zc.add_(ye)
                zc.add_(su)
                fin_z = fin_z & torch.isfinite(zc).all()
                xc = xs * keep_dt_s
                xc.add_(ye)
                xc.mul_(one_m_ckp1_dt)
            else:
                ye = None
                zc = zs + su
                fin_z = fin_z & torch.isfinite(zc).all()
                xc = xs * one_m_ckp1_dt
            z_sc = zc * ckp1_dt
            xc.add_(z_sc)
            del z_sc
            fin_x = fin_x & torch.isfinite(xc).all()
            yn = zc * one_m_b1
            del zc
            yn.add_(xc, alpha=beta1)
            del xc
            fin_y = fin_y & torch.isfinite(yn).all()
            if not same_dt:
                yn_p = yn.to(dtype=p.dtype)
                fin_yn_p = fin_yn_p & torch.isfinite(yn_p).all()
                del yn_p
            if (
                bema_on
                and (not bema_offloaded)
                and ema_t is not None
                and keep_dt_s is not None
                and ye is not None
                and one_m_beta_dt is not None
                and beta_dt is not None
            ):
                ec = ema_t[sl] * keep_dt_s
                ec.add_(ye)
                ec.mul_(one_m_beta_dt)
                y_sc = yn * beta_dt
                ec.add_(y_sc)
                del y_sc
                fin_ema = fin_ema & torch.isfinite(ec).all()
                del ec
            del yn
            if ye is not None:
                del ye

        ok_z = gf_s & fin_z
        ok_x = ok_z & fin_x
        ok_y = ok_x & fin_y
        ok_commit = ok_y if same_dt else (ok_y & fin_yn_p)
        if bema_on and in_cool_s is not None and enter_s is not None:
            ok_cool = ok_commit & in_cool_s & fin_ema
            eff_ent = safe_ent_s if safe_ent_s is not None else enter_s
            ok_ent = eff_ent & ok_cool
        else:
            ok_cool = None
            ok_ent = None

        y_prev_host_slices: list[torch.Tensor] | None = None
        if (
            bema_offloaded
            and has_enter
            and dev.type == "cuda"
            and (id(p) not in self._bema_offload_entered_pids)
        ):
            y_prev_host_slices = []
            for sl in block_slices:
                y_prev_sl = torch.empty(y_t[sl].shape, dtype=calc_dt, device=torch.device("cpu"))
                self._copy_tensor_to_host_targets_sliced(
                    y_t[sl], (y_prev_sl,), max_elems=max(int(y_prev_sl.numel()), 1)
                )
                y_prev_host_slices.append(y_prev_sl)

        # Pass 2: atomic block-slice commit (reads original `y_t[sl]` before writing `p_det[sl]`)
        for sl in block_slices:
            su = u_t[sl]
            zs = z_t[sl]
            xs = x_t[sl]
            if has_enter and ent_dt_s is not None and keep_dt_s is not None:
                ys = y_t[sl]
                ye = ys * ent_dt_s
                zc = zs * keep_dt_s
                zc.add_(ye)
                zc.add_(su)
                xc = xs * keep_dt_s
                xc.add_(ye)
                xc.mul_(one_m_ckp1_dt)
            else:
                ys = None
                ye = None
                zc = zs + su
                xc = xs * one_m_ckp1_dt
            z_sc = zc * ckp1_dt
            xc.add_(z_sc)
            del z_sc
            yn = zc * one_m_b1
            torch.where(ok_commit, zc, zs, out=zs)
            del zc
            yn.add_(xc, alpha=beta1)
            torch.where(ok_commit, xc, xs, out=xs)
            del xc

            if (
                bema_on
                and (not bema_offloaded)
                and anc_t is not None
                and ema_t is not None
                and ys is not None
                and ye is not None
                and keep_dt_s is not None
                and one_m_beta_dt is not None
                and beta_dt is not None
                and ok_cool is not None
                and ok_ent is not None
            ):
                anc_sl = anc_t[sl]
                torch.where(ok_ent, ys, anc_sl, out=anc_sl)
                ema_sl = ema_t[sl]
                ec = ema_sl * keep_dt_s
                ec.add_(ye)
                del ye
                ec.mul_(one_m_beta_dt)
                y_sc = yn * beta_dt
                ec.add_(y_sc)
                del y_sc
                torch.where(ok_cool, ec, ema_sl, out=ema_sl)
                del ec
            elif ye is not None:
                del ye

            p_sl = p_det[sl]
            if same_dt:
                torch.where(ok_commit, yn, p_sl, out=p_sl)
            else:
                yn_p = yn.to(dtype=p.dtype)
                torch.where(ok_commit, yn_p, p_sl, out=p_sl)
                del yn_p
            del yn

        if (
            bema_offloaded
            and anc_t is not None
            and ema_t is not None
            and in_cool_s is not None
            and beta_dt is not None
            and one_m_beta_dt is not None
        ):
            eff_ent_s = (
                safe_ent_s
                if safe_ent_s is not None
                else (
                    enter_s
                    if enter_s is not None
                    else torch.zeros((), device=dev, dtype=torch.bool)
                )
            )
            self._enqueue_cuda_bema_offload_slice(
                dev=dev,
                p_post=p_det,
                y_prev_host_slices=y_prev_host_slices,
                anc_host=anc_t,
                ema_host=ema_t,
                ok_y_s=ok_commit,
                in_cool_s=in_cool_s,
                safe_ent_s=eff_ent_s,
                beta_dt=beta_dt,
                one_m_beta_dt=one_m_beta_dt,
                max_elems=chunk_sz,
                b_step_t=b_step_t,
                ent_t=ent_t,
                k_cand_s=k_cand,
                param_id=id(p),
            )
        elif (
            bema_on
            and (not bema_offloaded)
            and b_step_t is not None
            and ent_t is not None
            and k_cand is not None
            and ok_cool is not None
            and ok_ent is not None
        ):
            b_step_t.copy_(torch.where(ok_cool, k_cand, b_step_t))
            ent_t.copy_(ent_t | ok_ent)

        return ok_commit

    def _commit_single_large_adamw_sliced(
        self,
        *,
        group: dict[str, Any],
        dev: torch.device,
        calc_dt: torch.dtype,
        same_dt: bool,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        cautious_wd: bool,
        raw_wd_m: Any,
        p: torch.Tensor,
        g_raw: torch.Tensor,
        x_t: torch.Tensor,
        z_t: torch.Tensor,
        v_t: torch.Tensor,
        lr_s: torch.Tensor,
        ckp1_s: torch.Tensor,
        bc2_s: torch.Tensor,
        gf_s: torch.Tensor,
        use_bema_bucket: bool,
        in_cool_s: torch.Tensor | None,
        enter_s: torch.Tensor | None,
        bema_single: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """Fused 2-pass block-slice SF-AdamW + primal + BEMA commit (`0` full-tensor temps!)."""
        chunk_sz = self._group_chunk_max_elems(group)
        zero_s = torch.zeros((), device=dev, dtype=calc_dt)
        p_det = p.detach()
        block_slices = self._iter_tensor_block_slices(tuple(p_det.shape), chunk_sz)
        one_m_b2 = 1.0 - beta2

        neg_lr_s = (-lr_s).to(dtype=calc_dt)
        ckp1_dt = ckp1_s.to(dtype=calc_dt)
        one_m_ckp1_dt = 1.0 - ckp1_dt
        bc2_dt = bc2_s.to(dtype=calc_dt)
        one_m_b1 = 1.0 - beta1
        wd_eff_t = (
            raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(()) * float(wd)
            if (wd != 0.0 and isinstance(raw_wd_m, torch.Tensor))
            else None
        )

        has_enter = enter_s is not None
        if enter_s is not None:
            y_fin = self._batch_finiteness_mask([p_det])[0]
            safe_ent_s = enter_s & y_fin
            ent_dt_s = safe_ent_s.to(dtype=calc_dt)
            keep_dt_s = 1.0 - ent_dt_s
        else:
            safe_ent_s = None
            ent_dt_s = None
            keep_dt_s = None

        bema_on = (
            use_bema_bucket
            and bema_single is not None
            and in_cool_s is not None
            and enter_s is not None
        )
        if bema_on and bema_single is not None and enter_s is not None:
            anc_t, ema_t, b_step_t, ent_t = bema_single
            kappa, _eta, _lag, rho = _validate_bema_hyperparams(
                group.get("bema_kappa", self.bema_kappa),
                group.get("bema_eta", self.bema_eta),
                group.get("bema_lag_scale", self.bema_lag_scale),
                group.get("bema_rho", self.bema_rho),
            )
            zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
            k_cand = torch.where(enter_s, zero_i64, b_step_t) + 1
            tau_s = rho + k_cand.to(dtype=torch.float64)
            beta_dt = tau_s.pow(-kappa).to(dtype=calc_dt)
            one_m_beta_dt = 1.0 - beta_dt
        else:
            anc_t = ema_t = b_step_t = ent_t = None
            k_cand = beta_dt = one_m_beta_dt = None

        def _compute_v_and_upd_slice(
            sl: tuple[int | slice, ...], ys_c: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            g_sl = g_raw[sl]
            g_c = g_sl if g_sl.dtype == calc_dt else g_sl.to(dtype=calc_dt)
            g_cl = torch.where(gf_s, g_c, zero_s)
            if g_sl.dtype != calc_dt:
                del g_c
            vn = v_t[sl] * beta2
            vn.addcmul_(g_cl, g_cl, value=one_m_b2)
            denom = vn.sqrt()
            denom.div_(bc2_dt)
            denom.add_(eps)
            u_sl = g_cl / denom
            del g_cl, denom
            if wd != 0.0:
                y_w = (
                    ys_c
                    if ys_c is not None
                    else (p_det[sl] if same_dt else p_det[sl].to(dtype=calc_dt))
                )
                if wd_eff_t is not None:
                    if cautious_wd:
                        mask = cautious_weight_decay_mask(u_sl, y_w)
                        mask.mul_(y_w)
                        mask.mul_(wd_eff_t)
                        u_sl.add_(mask)
                        del mask
                    else:
                        dec = y_w * wd_eff_t
                        u_sl.add_(dec)
                        del dec
                elif cautious_wd:
                    mask = cautious_weight_decay_mask(u_sl, y_w)
                    mask.mul_(y_w)
                    u_sl.add_(mask, alpha=wd)
                    del mask
                else:
                    u_sl.add_(y_w, alpha=wd)
            u_sl.mul_(neg_lr_s)
            return vn, u_sl

        # Pass 1: fused atomic finiteness reduction across `(v, z, x, y, ema)` (zero writes!)
        bema_offloaded = bema_on and ema_t is not None and ema_t.device != dev
        fin_v = torch.ones((), device=dev, dtype=torch.bool)
        fin_z = torch.ones((), device=dev, dtype=torch.bool)
        fin_x = torch.ones((), device=dev, dtype=torch.bool)
        fin_y = torch.ones((), device=dev, dtype=torch.bool)
        fin_yn_p = torch.ones((), device=dev, dtype=torch.bool)
        fin_ema = torch.ones((), device=dev, dtype=torch.bool)

        for sl in block_slices:
            ys_c = p_det[sl] if same_dt else p_det[sl].to(dtype=calc_dt)
            vn, su = _compute_v_and_upd_slice(sl, ys_c)
            fin_v = fin_v & torch.isfinite(vn).all()
            del vn
            zs = z_t[sl]
            xs = x_t[sl]
            if has_enter and ent_dt_s is not None and keep_dt_s is not None:
                ye = ys_c * ent_dt_s
                zc = zs * keep_dt_s
                zc.add_(ye)
                zc.add_(su)
                del su
                fin_z = fin_z & torch.isfinite(zc).all()
                xc = xs * keep_dt_s
                xc.add_(ye)
                xc.mul_(one_m_ckp1_dt)
            else:
                ye = None
                zc = zs + su
                del su
                fin_z = fin_z & torch.isfinite(zc).all()
                xc = xs * one_m_ckp1_dt
            if not same_dt:
                del ys_c
            z_sc = zc * ckp1_dt
            xc.add_(z_sc)
            del z_sc
            fin_x = fin_x & torch.isfinite(xc).all()
            yn = zc * one_m_b1
            del zc
            yn.add_(xc, alpha=beta1)
            del xc
            fin_y = fin_y & torch.isfinite(yn).all()
            if not same_dt:
                yn_p = yn.to(dtype=p.dtype)
                fin_yn_p = fin_yn_p & torch.isfinite(yn_p).all()
                del yn_p
            if (
                bema_on
                and (not bema_offloaded)
                and ema_t is not None
                and keep_dt_s is not None
                and ye is not None
                and one_m_beta_dt is not None
                and beta_dt is not None
            ):
                ec = ema_t[sl] * keep_dt_s
                ec.add_(ye)
                ec.mul_(one_m_beta_dt)
                y_sc = yn * beta_dt
                ec.add_(y_sc)
                del y_sc
                fin_ema = fin_ema & torch.isfinite(ec).all()
                del ec
            del yn
            if ye is not None:
                del ye

        ok_v = gf_s & fin_v
        ok_z = ok_v & fin_z
        ok_x = ok_z & fin_x
        ok_y = ok_x & fin_y
        ok_commit = ok_y if same_dt else (ok_y & fin_yn_p)
        if bema_on and in_cool_s is not None and enter_s is not None:
            ok_cool = ok_commit & in_cool_s & fin_ema
            eff_ent = safe_ent_s if safe_ent_s is not None else enter_s
            ok_ent = eff_ent & ok_cool
        else:
            ok_cool = None
            ok_ent = None

        y_prev_host_slices: list[torch.Tensor] | None = None
        if (
            bema_offloaded
            and has_enter
            and dev.type == "cuda"
            and (id(p) not in self._bema_offload_entered_pids)
        ):
            y_prev_host_slices = []
            for sl in block_slices:
                ys_c0 = p_det[sl] if same_dt else p_det[sl].to(dtype=calc_dt)
                y_prev_sl = torch.empty(ys_c0.shape, dtype=calc_dt, device=torch.device("cpu"))
                self._copy_tensor_to_host_targets_sliced(
                    ys_c0, (y_prev_sl,), max_elems=max(int(y_prev_sl.numel()), 1)
                )
                y_prev_host_slices.append(y_prev_sl)

        # Pass 2: atomic block-slice commit of `(v, z, x, p, BEMA)` gated on `ok_commit`
        for sl in block_slices:
            ys_c = p_det[sl] if same_dt else p_det[sl].to(dtype=calc_dt)
            vn, su = _compute_v_and_upd_slice(sl, ys_c)
            v_sl = v_t[sl]
            torch.where(ok_commit, vn, v_sl, out=v_sl)
            del vn
            zs = z_t[sl]
            xs = x_t[sl]
            if has_enter and ent_dt_s is not None and keep_dt_s is not None:
                ye = ys_c * ent_dt_s
                zc = zs * keep_dt_s
                zc.add_(ye)
                zc.add_(su)
                del su
                xc = xs * keep_dt_s
                xc.add_(ye)
                xc.mul_(one_m_ckp1_dt)
            else:
                ye = None
                zc = zs + su
                del su
                xc = xs * one_m_ckp1_dt
            z_sc = zc * ckp1_dt
            xc.add_(z_sc)
            del z_sc
            yn = zc * one_m_b1
            torch.where(ok_commit, zc, zs, out=zs)
            del zc
            yn.add_(xc, alpha=beta1)
            torch.where(ok_commit, xc, xs, out=xs)
            del xc

            if (
                bema_on
                and (not bema_offloaded)
                and anc_t is not None
                and ema_t is not None
                and ye is not None
                and keep_dt_s is not None
                and one_m_beta_dt is not None
                and beta_dt is not None
                and ok_cool is not None
                and ok_ent is not None
            ):
                anc_sl = anc_t[sl]
                torch.where(ok_ent, ys_c, anc_sl, out=anc_sl)
                ema_sl = ema_t[sl]
                ec = ema_sl * keep_dt_s
                ec.add_(ye)
                del ye
                ec.mul_(one_m_beta_dt)
                y_sc = yn * beta_dt
                ec.add_(y_sc)
                del y_sc
                torch.where(ok_cool, ec, ema_sl, out=ema_sl)
                del ec
            elif ye is not None:
                del ye

            if not same_dt:
                del ys_c
            p_sl = p_det[sl]
            if same_dt:
                torch.where(ok_commit, yn, p_sl, out=p_sl)
            else:
                yn_p = yn.to(dtype=p.dtype)
                torch.where(ok_commit, yn_p, p_sl, out=p_sl)
                del yn_p
            del yn

        if (
            bema_offloaded
            and anc_t is not None
            and ema_t is not None
            and in_cool_s is not None
            and beta_dt is not None
            and one_m_beta_dt is not None
        ):
            eff_ent_s = (
                safe_ent_s
                if safe_ent_s is not None
                else (
                    enter_s
                    if enter_s is not None
                    else torch.zeros((), device=dev, dtype=torch.bool)
                )
            )
            self._enqueue_cuda_bema_offload_slice(
                dev=dev,
                p_post=p_det,
                y_prev_host_slices=y_prev_host_slices,
                anc_host=anc_t,
                ema_host=ema_t,
                ok_y_s=ok_commit,
                in_cool_s=in_cool_s,
                safe_ent_s=eff_ent_s,
                beta_dt=beta_dt,
                one_m_beta_dt=one_m_beta_dt,
                max_elems=chunk_sz,
                b_step_t=b_step_t,
                ent_t=ent_t,
                k_cand_s=k_cand,
                param_id=id(p),
            )
        elif (
            bema_on
            and (not bema_offloaded)
            and b_step_t is not None
            and ent_t is not None
            and k_cand is not None
            and ok_cool is not None
            and ok_ent is not None
        ):
            b_step_t.copy_(torch.where(ok_cool, k_cand, b_step_t))
            ent_t.copy_(ent_t | ok_ent)

        return ok_commit

    def _commit_primal_and_bema_bucket(
        self,
        *,
        group: dict[str, Any],
        dev: torch.device,
        calc_dt: torch.dtype,
        same_dt: bool,
        beta1: float,
        ps_b: list[torch.Tensor],
        ys_b: list[torch.Tensor],
        xs_b: list[torch.Tensor],
        zs_b: list[torch.Tensor],
        upds: list[torch.Tensor],
        lr_vec: torch.Tensor,
        ckp1_vec: torch.Tensor,
        gf_vec: torch.Tensor,
        use_bema_bucket: bool,
        in_cool_vec: torch.Tensor | None,
        enter_vec: torch.Tensor | None,
        bema_state_b: tuple[
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
        ]
        | None,
    ) -> torch.Tensor:
        # Overflow-safe Schedule-Free Polyak-Ruppert primal averaging (x_t, z_t, y_t) via
        # memory-bounded micro-chunks + batched `torch._foreach_*` convex combinations
        # (NEVER `lerp_(x, z, 0)` which overflows `z - x` at `x=+2e38, z=-2e38`).
        n_b = len(ps_b)
        max_chunk = self._group_chunk_max_elems(group)
        if n_b > 1 and sum(int(p.numel()) for p in ps_b) > max_chunk:
            ok_parts: list[torch.Tensor] = []
            for c_start, c_end in self._iter_param_chunks(ps_b, max_chunk):
                bema_sub = (
                    (
                        bema_state_b[0][c_start:c_end],
                        bema_state_b[1][c_start:c_end],
                        bema_state_b[2][c_start:c_end],
                        bema_state_b[3][c_start:c_end],
                    )
                    if bema_state_b is not None
                    else None
                )
                ok_parts.append(
                    self._commit_primal_and_bema_bucket(
                        group=group,
                        dev=dev,
                        calc_dt=calc_dt,
                        same_dt=same_dt,
                        beta1=beta1,
                        ps_b=ps_b[c_start:c_end],
                        ys_b=ys_b[c_start:c_end],
                        xs_b=xs_b[c_start:c_end],
                        zs_b=zs_b[c_start:c_end],
                        upds=upds[c_start:c_end],
                        lr_vec=lr_vec[c_start:c_end],
                        ckp1_vec=ckp1_vec[c_start:c_end],
                        gf_vec=gf_vec[c_start:c_end],
                        use_bema_bucket=use_bema_bucket,
                        in_cool_vec=in_cool_vec[c_start:c_end] if in_cool_vec is not None else None,
                        enter_vec=enter_vec[c_start:c_end] if enter_vec is not None else None,
                        bema_state_b=bema_sub,
                    )
                )
            return torch.cat(ok_parts, dim=0)

        if n_b == 1 and int(ps_b[0].numel()) > max_chunk:
            bema_single = (
                (bema_state_b[0][0], bema_state_b[1][0], bema_state_b[2][0], bema_state_b[3][0])
                if bema_state_b is not None
                else None
            )
            ok_single = self._commit_single_large_param_sliced(
                group=group,
                dev=dev,
                calc_dt=calc_dt,
                same_dt=same_dt,
                beta1=beta1,
                p=ps_b[0],
                y_t=ys_b[0],
                x_t=xs_b[0],
                z_t=zs_b[0],
                u_t=upds[0],
                lr_s=lr_vec[0],
                ckp1_s=ckp1_vec[0],
                gf_s=gf_vec[0],
                use_bema_bucket=use_bema_bucket,
                in_cool_s=in_cool_vec[0] if in_cool_vec is not None else None,
                enter_s=enter_vec[0] if enter_vec is not None else None,
                bema_single=bema_single,
            )
            return ok_single.reshape(1)

        neg_lr_ts = list((-lr_vec).to(dtype=calc_dt).unbind(0))
        ckp1_dt = ckp1_vec.to(dtype=calc_dt)
        ckp1_ts = list(ckp1_dt.unbind(0))
        one_m_ckp1_ts = list((1.0 - ckp1_dt).unbind(0))
        torch._foreach_mul_(upds, neg_lr_ts)

        if enter_vec is not None:
            ys_fin = self._batch_finiteness_mask(ys_b)
            safe_ent_vec = enter_vec & ys_fin
            ent_dt = safe_ent_vec.to(dtype=calc_dt)
            ent_dt_ts = list(ent_dt.unbind(0))
            keep_dt_ts = list((1.0 - ent_dt).unbind(0))
            ys_ent: tuple[torch.Tensor, ...] | list[torch.Tensor] = torch._foreach_mul(
                ys_b, ent_dt_ts
            )
            z_cands = list(torch._foreach_mul(zs_b, keep_dt_ts))
            torch._foreach_add_(z_cands, ys_ent)
            torch._foreach_add_(z_cands, upds)
            upds.clear()
        else:
            safe_ent_vec = None
            keep_dt_ts = []
            ys_ent = ()
            torch._foreach_add_(upds, zs_b)
            z_cands = list(upds)
            upds.clear()

        if enter_vec is not None:
            x_cands = list(torch._foreach_mul(xs_b, keep_dt_ts))
            torch._foreach_add_(x_cands, ys_ent)
            torch._foreach_mul_(x_cands, one_m_ckp1_ts)
        else:
            x_cands = list(torch._foreach_mul(xs_b, one_m_ckp1_ts))
        z_scaled = torch._foreach_mul(z_cands, ckp1_ts)
        torch._foreach_add_(x_cands, z_scaled)
        del z_scaled

        y_nexts = list(torch._foreach_mul(z_cands, 1.0 - beta1))
        torch._foreach_add_(y_nexts, x_cands, alpha=beta1)

        fin_3n = self._batch_finiteness_mask(z_cands + x_cands + y_nexts).view(3, n_b)
        ok_z_vec = gf_vec & fin_3n[0]
        ok_x_vec = ok_z_vec & fin_3n[1]
        ok_y_vec = ok_x_vec & fin_3n[2]
        if not same_dt:
            yn_ps: list[torch.Tensor] = [
                y_c.to(dtype=p.dtype) for p, y_c in zip(ps_b, y_nexts, strict=True)
            ]
            ok_y_vec = ok_y_vec & self._batch_finiteness_mask(yn_ps)
        else:
            yn_ps = []

        for z_t, z_c, ok_y in zip(zs_b, z_cands, ok_y_vec.unbind(0), strict=True):
            torch.where(ok_y, z_c, z_t, out=z_t)
        del z_cands
        for x_t, x_c, ok_y in zip(xs_b, x_cands, ok_y_vec.unbind(0), strict=True):
            torch.where(ok_y, x_c, x_t, out=x_t)
        del x_cands

        # Update Tail BEMA EMA & anchor BEFORE mutating `p` in place (`ys_b` aliases `p` storage)
        if (
            use_bema_bucket
            and bema_state_b is not None
            and in_cool_vec is not None
            and enter_vec is not None
        ):
            ancs_b, emas_b, b_steps_b, ents_b = bema_state_b
            bema_offloaded_b = any(e_t.device != dev for e_t in emas_b)
            kappa, _eta, _lag, rho = _validate_bema_hyperparams(
                group.get("bema_kappa", self.bema_kappa),
                group.get("bema_eta", self.bema_eta),
                group.get("bema_lag_scale", self.bema_lag_scale),
                group.get("bema_rho", self.bema_rho),
            )
            b_steps_vec = torch.stack(b_steps_b)
            zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
            b_steps_base = torch.where(enter_vec, zero_i64, b_steps_vec)
            k_cands = b_steps_base + 1
            tau_vec = rho + k_cands.to(dtype=torch.float64)
            beta_vec = tau_vec.pow(-kappa).to(dtype=calc_dt)
            one_m_beta_vec = 1.0 - beta_vec

            if bema_offloaded_b:
                del ys_ent
                eff_ent = safe_ent_vec if safe_ent_vec is not None else enter_vec
                y_prev_hosts: list[list[torch.Tensor] | None] = []
                for p_ref, y_prev in zip(ps_b, ys_b, strict=True):
                    if dev.type == "cuda" and (id(p_ref) not in self._bema_offload_entered_pids):
                        sl_list = self._iter_tensor_block_slices(tuple(y_prev.shape), max_chunk)
                        yp_sl_list: list[torch.Tensor] = []
                        for sl in sl_list:
                            yp_h = torch.empty(
                                y_prev[sl].shape, dtype=calc_dt, device=torch.device("cpu")
                            )
                            self._copy_tensor_to_host_targets_sliced(
                                y_prev[sl], (yp_h,), max_elems=max(int(yp_h.numel()), 1)
                            )
                            yp_sl_list.append(yp_h)
                        y_prev_hosts.append(yp_sl_list)
                    else:
                        y_prev_hosts.append(None)
                if same_dt:
                    for p, y_c, ok_y in zip(ps_b, y_nexts, ok_y_vec.unbind(0), strict=True):
                        torch.where(ok_y, y_c, p, out=p)
                else:
                    for p, yn_p, ok_y in zip(ps_b, yn_ps, ok_y_vec.unbind(0), strict=True):
                        torch.where(ok_y, yn_p, p, out=p)
                del y_nexts, yn_ps
                for (
                    p,
                    anc_t,
                    ema_t,
                    bs_t,
                    en_t,
                    kc_s,
                    yp_h_list,
                    ok_y_s,
                    in_c_s,
                    eff_e_s,
                    b_s,
                    omb_s,
                ) in zip(
                    ps_b,
                    ancs_b,
                    emas_b,
                    b_steps_b,
                    ents_b,
                    k_cands.unbind(0),
                    y_prev_hosts,
                    ok_y_vec.unbind(0),
                    in_cool_vec.unbind(0),
                    eff_ent.unbind(0),
                    beta_vec.unbind(0),
                    one_m_beta_vec.unbind(0),
                    strict=True,
                ):
                    self._enqueue_cuda_bema_offload_slice(
                        dev=dev,
                        p_post=p.detach(),
                        y_prev_host_slices=yp_h_list,
                        anc_host=anc_t,
                        ema_host=ema_t,
                        ok_y_s=ok_y_s,
                        in_cool_s=in_c_s,
                        safe_ent_s=eff_e_s,
                        beta_dt=b_s,
                        one_m_beta_dt=omb_s,
                        max_elems=max_chunk,
                        b_step_t=bs_t,
                        ent_t=en_t,
                        k_cand_s=kc_s,
                        param_id=id(p),
                    )
                return ok_y_vec

            one_m_beta_ts = list(one_m_beta_vec.unbind(0))
            beta_ts = list(beta_vec.unbind(0))

            ema_cands = list(torch._foreach_mul(emas_b, keep_dt_ts))
            torch._foreach_add_(ema_cands, ys_ent)
            del ys_ent
            torch._foreach_mul_(ema_cands, one_m_beta_ts)
            y_beta = torch._foreach_mul(y_nexts, beta_ts)
            torch._foreach_add_(ema_cands, y_beta)
            del y_beta
            fin_ema = self._batch_finiteness_mask(ema_cands)
            ok_cool_vec = ok_y_vec & in_cool_vec & fin_ema
            eff_ent = safe_ent_vec if safe_ent_vec is not None else enter_vec
            ok_ent_vec = eff_ent & ok_cool_vec

            for anc_t, y_prev, ok_e in zip(ancs_b, ys_b, ok_ent_vec.unbind(0), strict=True):
                torch.where(ok_e, y_prev, anc_t, out=anc_t)
            for ema_t, ema_c, ok_c in zip(emas_b, ema_cands, ok_cool_vec.unbind(0), strict=True):
                torch.where(ok_c, ema_c, ema_t, out=ema_t)
            del ema_cands
            new_b_steps = torch.where(ok_cool_vec, k_cands, b_steps_vec)
            torch._foreach_copy_(b_steps_b, list(new_b_steps.unbind(0)))
            new_ents = torch.stack(ents_b) | ok_ent_vec
            torch._foreach_copy_(ents_b, list(new_ents.unbind(0)))
        else:
            del ys_ent

        if same_dt:
            for p, y_c, ok_y in zip(ps_b, y_nexts, ok_y_vec.unbind(0), strict=True):
                torch.where(ok_y, y_c, p, out=p)
        else:
            for p, yn_p, ok_y in zip(ps_b, yn_ps, ok_y_vec.unbind(0), strict=True):
                torch.where(ok_y, yn_p, p, out=p)
        del y_nexts, yn_ps
        return ok_y_vec

    def step(
        self,
        closure: Callable[[], torch.Tensor] | None = None,
        *,
        found_inf: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Execute one zero-host-sync Schedule-Free Muon + SF-AdamW step.

        Optional 0-D boolean device tensor `found_inf` enables 0-sync, 0-clone in-place step
        suppression (leaving `p`, `x`, `z`, `exp_avg_sq`, `momentum_buffer`, `step`, and
        `weight_sum` bit-exact unchanged when `found_inf` is True).
        """
        if any(not group.get("train_mode", True) for group in self.param_groups):
            if self.allow_auto_train:
                self.train()
            else:
                raise RuntimeError(
                    "ScheduleFreeMuonOptimizer.step() invoked in eval() mode: call "
                    "optimizer.train() before computing gradients at y_t."
                )

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        with torch.inference_mode(False), torch.no_grad():
            self._validate_offload_policy_runtime()
            if self.bema_cpu_offload:
                self._drain_bema_offload_queue()
            if self.use_wsd_bema_tail or self._in_wsd_cooldown or self._bema_active:
                self._assert_wsd_bema_strict_ieee_1934(check_grads=True)

            has_any_grad = False
            if self._wsd_phase_counts is not None:
                grads_by_dev: dict[torch.device, list[torch.Tensor]] = {}
                params_by_dev: dict[torch.device, list[torch.Tensor]] = {}
                for grp in self.param_groups:
                    for p in grp["params"]:
                        if isinstance(p, torch.Tensor) and p.grad is not None:
                            has_any_grad = True
                            grads_by_dev.setdefault(p.device, []).append(p.grad)
                            params_by_dev.setdefault(p.device, []).append(p)
                for dev_g, g_list in grads_by_dev.items():
                    any_gf = self._batch_finiteness_mask(g_list).any()
                    if found_inf is not None:
                        acc_b = (~found_inf.to(device=dev_g, dtype=torch.bool)) & any_gf
                    else:
                        acc_b = any_gf
                    gs_t = self._get_wsd_global_step_tensor(dev_g)
                    gs_t.add_(acc_b.to(dtype=torch.int64))
                    for p_dev in params_by_dev[dev_g]:
                        self.state[p_dev]["_wsd_global_step"] = gs_t
            else:
                for grp in self.param_groups:
                    if any(
                        isinstance(p, torch.Tensor) and p.grad is not None for p in grp["params"]
                    ):
                        has_any_grad = True
                        break

            for group in self.param_groups:
                lr = float(group["lr"])
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                wd = float(group["weight_decay"])
                warmup_steps = int(group["warmup_steps"])
                r_pow = float(group["weight_lr_power"])
                use_muon = bool(group.get("use_muon", False))
                cautious_wd = bool(group.get("cautious_weight_decay", False))

                if use_muon:
                    self._step_muon_group(
                        group,
                        lr=lr,
                        beta1=float(beta1),
                        wd=wd,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        cautious_wd=cautious_wd,
                        found_inf=found_inf,
                    )
                else:
                    self._step_adamw_group(
                        group,
                        lr=lr,
                        beta1=float(beta1),
                        beta2=float(beta2),
                        eps=eps,
                        wd=wd,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        cautious_wd=cautious_wd,
                        found_inf=found_inf,
                    )

            if self._bema_offload_pending:
                self._drain_bema_offload_queue()

            if has_any_grad and self._wsd_phase_counts is not None:
                self._wsd_step_attempts += 1
                for grp in self.param_groups:
                    grp["_wsd_step_attempts"] = self._wsd_step_attempts

        return loss

    def _step_muon_group(
        self,
        group: dict[str, Any],
        *,
        lr: float,
        beta1: float,
        wd: float,
        warmup_steps: int,
        r_pow: float,
        cautious_wd: bool,
        found_inf: torch.Tensor | None,
    ) -> None:
        muon_mom = float(group["muon_momentum"])
        ns_steps = int(group["ns_steps"])
        rms_match = bool(group["rms_match_adamw"])
        mod_dual = bool(group.get("modular_duality", False))
        use_bf16_ns = bool(group["use_bf16_ns"])

        buckets: dict[
            tuple[torch.device, torch.dtype, bool],
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
            ],
        ] = {}

        for p in group["params"]:
            if p.grad is None:
                continue
            calc_dt = _calc_dtype(p.dtype)
            st = self.state[p]
            if "z" not in st:
                y_init = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                st["z"] = y_init.clone()
                st["x"] = y_init.clone()
                if muon_mom > 0.0:
                    st["momentum_buffer"] = torch.zeros_like(y_init)
                del y_init
            elif muon_mom > 0.0 and "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(st["x"])
            step_t, wsum_t = self._ensure_tensor_counters(st, device=p.device)

            bkey = (p.device, calc_dt, p.dtype == calc_dt)
            ps_b, step_ts_b, wsum_ts_b = buckets.setdefault(bkey, ([], [], []))
            ps_b.append(p)
            step_ts_b.append(step_t)
            wsum_ts_b.append(wsum_t)

        max_chunk = self._group_chunk_max_elems(group)
        bema_on_group = (
            self.use_wsd_bema_tail or bool(group.get("bema_active", False)) or self._bema_active
        )
        manual_cool = bool(group.get("in_wsd_cooldown", False)) or self._in_wsd_cooldown
        wsd_phases = self._wsd_phase_counts

        for (dev, calc_dt, same_dt), (ps_b, step_ts_b, wsum_ts_b) in buckets.items():
            with _autocast_disabled(dev):
                raw_wd_m = group.get("_wd_wd_mult_t")
                bucket_has_bema = bema_on_group and any(
                    "bema_anchor" in self.state[p] for p in ps_b
                )
                init_lr_b, peak_lr_b, host_lr_dropped_b = self._resolve_group_wsd_peak_and_drop(
                    group, lr=lr, wsd_phases=wsd_phases, manual_cool=manual_cool
                )
                zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                elem_size = 4 if calc_dt == torch.float32 else 8
                ns_max_bytes = self._group_ns_batch_max_bytes(group, elem_size=elem_size)
                is_sm121_auto = (
                    group.get("ns_batch_max_bytes", self.ns_batch_max_bytes) is None
                    and dev.type == "cuda"
                    and torch.cuda.is_available()
                    and torch.cuda.get_device_capability(dev) == (12, 1)
                )

                triton_mod: Any = None
                if self._use_triton_commit and dev.type == "cuda" and calc_dt == torch.float32:
                    from mars_titan.models.mmarrs import fused_opt_triton_fp32 as _fopt

                    if _fopt.HAS_FUSED_OPT_TRITON:
                        triton_mod = _fopt

                # Hoist schedule + BEMA scalar preparation ONCE per `(dev, calc_dt)` bucket
                # (eliminates repeated per-subbatch scalar kernel launches!).
                all_raw_gs: list[torch.Tensor] = []
                for p in ps_b:
                    g_p = p.grad
                    if g_p is None:
                        raise RuntimeError("Unexpected None grad in Muon bucket")
                    all_raw_gs.append(g_p.detach())
                all_raw_gf_vec = self._batch_finiteness_mask(all_raw_gs)
                all_ys_b = [p.detach() if same_dt else p.detach().to(dtype=calc_dt) for p in ps_b]
                all_prev_steps = torch.stack(step_ts_b)
                all_prev_wsums = torch.stack(wsum_ts_b)
                (
                    all_lr_vec,
                    all_ckp1_vec,
                    _all_eff_steps,
                    all_gf_vec,
                    use_bema_bucket,
                    all_in_cool_vec,
                    all_enter_vec,
                    all_bema_state_b,
                ) = self._prepare_bucket_bema_and_schedule(
                    group=group,
                    ps_b=ps_b,
                    ys_b=all_ys_b,
                    step_ts=step_ts_b,
                    wsum_ts=wsum_ts_b,
                    raw_gf_vec=all_raw_gf_vec,
                    lr=lr,
                    beta1=beta1,
                    warmup_steps=warmup_steps,
                    r_pow=r_pow,
                    dev=dev,
                    found_inf=found_inf,
                    bucket_has_existing_bema=bucket_has_bema,
                    bucket_init_lr=init_lr_b,
                    bucket_peak_lr=peak_lr_b,
                    bucket_host_lr_dropped=host_lr_dropped_b,
                )
                all_neg_lr_dt = (-all_lr_vec).to(dtype=calc_dt)
                all_ckp1_dt = all_ckp1_vec.to(dtype=calc_dt)
                all_one_m_ckp1_dt = 1.0 - all_ckp1_dt
                wd_eff_bucket_t = (
                    raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(()) * float(wd)
                    if (wd != 0.0 and isinstance(raw_wd_m, torch.Tensor))
                    else None
                )
                all_beta_vec_t: torch.Tensor | None = None
                all_one_m_beta_vec_t: torch.Tensor | None = None
                all_k_cands_t: torch.Tensor | None = None
                if (
                    use_bema_bucket
                    and all_bema_state_b is not None
                    and all_in_cool_vec is not None
                    and all_enter_vec is not None
                ):
                    kappa_b, _eta_b, _lag_b, rho_b = _validate_bema_hyperparams(
                        group.get("bema_kappa", self.bema_kappa),
                        group.get("bema_eta", self.bema_eta),
                        group.get("bema_lag_scale", self.bema_lag_scale),
                        group.get("bema_rho", self.bema_rho),
                    )
                    b_steps_all_v = torch.stack(all_bema_state_b[2])
                    zero_i64_b = torch.zeros((), device=dev, dtype=torch.int64)
                    all_k_cands_t = torch.where(all_enter_vec, zero_i64_b, b_steps_all_v) + 1
                    all_tau_v = rho_b + all_k_cands_t.to(dtype=torch.float64)
                    all_beta_vec_t = all_tau_v.pow(-kappa_b).to(dtype=calc_dt)
                    all_one_m_beta_vec_t = 1.0 - all_beta_vec_t

                # Hoist in-place non-Nesterov Triton momentum across ALL eligible Muon tensors
                # into ONE 2-kernel pass (`0 B` temp allocs)!
                bucket_mom_done = False
                if (
                    muon_mom > 0.0
                    and (not self._nesterov_muon)
                    and triton_mod is not None
                    and same_dt
                    and all(
                        p.numel() > 0
                        and g.is_contiguous()
                        and g.dtype == torch.float32
                        and self.state[p]["momentum_buffer"].is_contiguous()
                        for p, g in zip(ps_b, all_raw_gs, strict=True)
                    )
                ):
                    all_moms = [self.state[p]["momentum_buffer"] for p in ps_b]
                    all_gf_vec = triton_mod.triton_sf_muon_momentum_fp32(
                        self._sf_triton_topo_cache,
                        dev=dev,
                        gs=all_raw_gs,
                        ms=all_moms,
                        g_ns_out=None,
                        gf_vec=all_gf_vec,
                        muon_momentum=muon_mom,
                        nesterov=False,
                    )
                    bucket_mom_done = True

                for sub_idxs in self._iter_ns_shape_subbatches(
                    ps_b,
                    ns_max_bytes=ns_max_bytes,
                    elem_size=elem_size,
                    avoid_large_strided_bmm=is_sm121_auto,
                ):
                    idx_t = (
                        self._get_cached_subbatch_idx(dev, sub_idxs) if len(sub_idxs) > 1 else None
                    )
                    i_first = sub_idxs[0]
                    ps_c = [ps_b[i] for i in sub_idxs]
                    step_ts_c = [step_ts_b[i] for i in sub_idxs]
                    wsum_ts_c = [wsum_ts_b[i] for i in sub_idxs]
                    prev_steps_c = (
                        all_prev_steps.index_select(0, idx_t)
                        if idx_t is not None
                        else all_prev_steps[i_first : i_first + 1]
                    )
                    prev_wsums_c = (
                        all_prev_wsums.index_select(0, idx_t)
                        if idx_t is not None
                        else all_prev_wsums[i_first : i_first + 1]
                    )
                    ys_c = [all_ys_b[i] for i in sub_idxs]
                    xs_c = [self.state[p]["x"] for p in ps_c]
                    zs_c = [self.state[p]["z"] for p in ps_c]
                    moms_c = (
                        [self.state[p]["momentum_buffer"] for p in ps_c] if muon_mom > 0.0 else None
                    )
                    raw_gs_c = [all_raw_gs[i] for i in sub_idxs]
                    if idx_t is not None:
                        lr_vec = all_lr_vec.index_select(0, idx_t)
                        ckp1_vec = all_ckp1_vec.index_select(0, idx_t)
                        gf_vec = all_gf_vec.index_select(0, idx_t)
                        neg_lr_dt = all_neg_lr_dt.index_select(0, idx_t)
                        ckp1_dt = all_ckp1_dt.index_select(0, idx_t)
                        one_m_ckp1_dt = all_one_m_ckp1_dt.index_select(0, idx_t)
                        in_cool_vec = (
                            all_in_cool_vec.index_select(0, idx_t)
                            if all_in_cool_vec is not None
                            else None
                        )
                        enter_vec = (
                            all_enter_vec.index_select(0, idx_t)
                            if all_enter_vec is not None
                            else None
                        )
                        beta_vec_t = (
                            all_beta_vec_t.index_select(0, idx_t)
                            if all_beta_vec_t is not None
                            else None
                        )
                        one_m_beta_vec_t = (
                            all_one_m_beta_vec_t.index_select(0, idx_t)
                            if all_one_m_beta_vec_t is not None
                            else None
                        )
                        k_cands_t = (
                            all_k_cands_t.index_select(0, idx_t)
                            if all_k_cands_t is not None
                            else None
                        )
                    else:
                        sl_1 = slice(i_first, i_first + 1)
                        lr_vec = all_lr_vec[sl_1]
                        ckp1_vec = all_ckp1_vec[sl_1]
                        gf_vec = all_gf_vec[sl_1]
                        neg_lr_dt = all_neg_lr_dt[sl_1]
                        ckp1_dt = all_ckp1_dt[sl_1]
                        one_m_ckp1_dt = all_one_m_ckp1_dt[sl_1]
                        in_cool_vec = all_in_cool_vec[sl_1] if all_in_cool_vec is not None else None
                        enter_vec = all_enter_vec[sl_1] if all_enter_vec is not None else None
                        beta_vec_t = all_beta_vec_t[sl_1] if all_beta_vec_t is not None else None
                        one_m_beta_vec_t = (
                            all_one_m_beta_vec_t[sl_1] if all_one_m_beta_vec_t is not None else None
                        )
                        k_cands_t = all_k_cands_t[sl_1] if all_k_cands_t is not None else None

                    bema_state_b = (
                        (
                            [all_bema_state_b[0][i] for i in sub_idxs],
                            [all_bema_state_b[1][i] for i in sub_idxs],
                            [all_bema_state_b[2][i] for i in sub_idxs],
                            [all_bema_state_b[3][i] for i in sub_idxs],
                        )
                        if all_bema_state_b is not None
                        else None
                    )

                    can_triton_sub = (
                        triton_mod is not None
                        and same_dt
                        and all(
                            p.numel() > 0
                            and p.is_contiguous()
                            and x_t.is_contiguous()
                            and z_t.is_contiguous()
                            for p, x_t, z_t in zip(ps_c, xs_c, zs_c, strict=True)
                        )
                        and (
                            (not use_bema_bucket)
                            or self.bema_cpu_offload
                            or (
                                bema_state_b is not None
                                and all(
                                    a.is_contiguous()
                                    and e.is_contiguous()
                                    and a.device == dev
                                    and e.device == dev
                                    for a, e in zip(bema_state_b[0], bema_state_b[1], strict=True)
                                )
                            )
                        )
                    )

                    # 1) Momentum update (already hoisted when non-Nesterov Triton!)
                    if bucket_mom_done and moms_c is not None:
                        g_for_ns = moms_c
                        eff_gf_vec = gf_vec
                    elif moms_c is not None:
                        can_triton_mom = can_triton_sub and all(
                            g.is_contiguous() and g.dtype == torch.float32 and m.is_contiguous()
                            for g, m in zip(raw_gs_c, moms_c, strict=True)
                        )
                        if can_triton_mom and triton_mod is not None:
                            g_ns_bufs = (
                                [torch.empty_like(m) for m in moms_c]
                                if self._nesterov_muon
                                else None
                            )
                            eff_gf_vec = triton_mod.triton_sf_muon_momentum_fp32(
                                self._sf_triton_topo_cache,
                                dev=dev,
                                gs=raw_gs_c,
                                ms=moms_c,
                                g_ns_out=g_ns_bufs,
                                gf_vec=gf_vec,
                                muon_momentum=muon_mom,
                                nesterov=self._nesterov_muon,
                            )
                            g_for_ns = g_ns_bufs if g_ns_bufs is not None else moms_c
                        elif len(ps_c) == 1 and int(ps_c[0].numel()) > max_chunk:
                            p0 = ps_c[0]
                            g0 = raw_gs_c[0]
                            gf0 = gf_vec[0]
                            m0 = moms_c[0]
                            block_slices = self._iter_tensor_block_slices(
                                tuple(p0.shape), max_chunk
                            )
                            fin_m = torch.ones((), device=dev, dtype=torch.bool)
                            for sl in block_slices:
                                g_sl = g0[sl]
                                g_dt = g_sl if g_sl.dtype == calc_dt else g_sl.to(dtype=calc_dt)
                                g_cl = torch.where(gf0, g_dt, zero_s)
                                if g_sl.dtype != calc_dt:
                                    del g_dt
                                mn = m0[sl] * muon_mom
                                mn.add_(g_cl, alpha=1.0 - muon_mom)
                                del g_cl
                                fin_m = fin_m & torch.isfinite(mn).all()
                                del mn
                            ok_m = gf0 & fin_m
                            g_ns0 = torch.empty_like(m0) if self._nesterov_muon else m0
                            for sl in block_slices:
                                g_sl = g0[sl]
                                g_dt = g_sl if g_sl.dtype == calc_dt else g_sl.to(dtype=calc_dt)
                                g_cl = torch.where(gf0, g_dt, zero_s)
                                if g_sl.dtype != calc_dt:
                                    del g_dt
                                m_sl = m0[sl]
                                mn = m_sl * muon_mom
                                mn.add_(g_cl, alpha=1.0 - muon_mom)
                                torch.where(ok_m, mn, m_sl, out=m_sl)
                                del mn
                                if self._nesterov_muon:
                                    nes_sl = m_sl * muon_mom
                                    g_cl.mul_(1.0 - muon_mom)
                                    nes_sl.add_(g_cl)
                                    g_ns0[sl].copy_(nes_sl)
                                    del nes_sl
                                del g_cl
                            eff_gf_vec = ok_m.unsqueeze(0)
                            g_for_ns = [g_ns0]
                        else:
                            g_fins = list(gf_vec.unbind(0))
                            gs_c = [
                                torch.where(
                                    gf, g if g.dtype == calc_dt else g.to(dtype=calc_dt), zero_s
                                )
                                for gf, g in zip(g_fins, raw_gs_c, strict=True)
                            ]
                            m_new = list(torch._foreach_mul(moms_c, muon_mom))
                            torch._foreach_add_(m_new, gs_c, alpha=1.0 - muon_mom)
                            ok_m_vec = gf_vec & self._batch_finiteness_mask(m_new)
                            for m_t, mn_t, ok_m in zip(
                                moms_c, m_new, ok_m_vec.unbind(0), strict=True
                            ):
                                torch.where(ok_m, mn_t, m_t, out=m_t)
                            del m_new
                            if self._nesterov_muon:
                                g_for_ns = list(torch._foreach_mul(moms_c, muon_mom))
                                torch._foreach_mul_(gs_c, 1.0 - muon_mom)
                                torch._foreach_add_(g_for_ns, gs_c)
                                del gs_c
                            else:
                                del gs_c
                                g_for_ns = moms_c
                            eff_gf_vec = ok_m_vec
                    else:
                        if can_triton_sub and all(g.dtype == calc_dt for g in raw_gs_c):
                            g_for_ns = raw_gs_c
                        else:
                            g_fins = list(gf_vec.unbind(0))
                            g_for_ns = [
                                torch.where(
                                    gf, g if g.dtype == calc_dt else g.to(dtype=calc_dt), zero_s
                                )
                                for gf, g in zip(g_fins, raw_gs_c, strict=True)
                            ]
                        eff_gf_vec = gf_vec

                    # 2) Shape-bucketed batched Polar-Express / Newton-Schulz-5 (`<= ns_max_bytes`)
                    ndim_g = int(g_for_ns[0].ndim)
                    rows, cols = int(g_for_ns[0].shape[-2]), int(g_for_ns[0].shape[-1])
                    if mod_dual:
                        d_out, d_in = (rows, cols) if ndim_g == 2 else (cols, rows)
                        scale = math.sqrt(float(d_out) / float(d_in))
                    elif rms_match:
                        scale = 0.2 * math.sqrt(float(max(rows, cols)))
                    else:
                        scale = math.sqrt(max(1.0, float(rows) / float(cols)))

                    if len(g_for_ns) == 1 and ndim_g == 2:
                        u_orth = zeropower_via_newtonschulz5(
                            g_for_ns[0],
                            steps=ns_steps,
                            use_bf16=use_bf16_ns,
                            use_polar_express=self._use_polar_express,
                        )
                        u_orth.mul_(scale)
                        upds = [u_orth]
                    elif (
                        is_sm121_auto
                        and len(g_for_ns) == 1
                        and ndim_g == 3
                        and min(rows, cols) >= 768
                    ):
                        # Avoid cuBLAS 13.0 sm_121 `128x32` strided-batched cliff on large 3D MoE.
                        g3 = g_for_ns[0]
                        n_exp = int(g3.shape[0])
                        u_3d = torch.empty(g3.shape, device=dev, dtype=calc_dt)
                        for e_i in range(n_exp):
                            u_e = zeropower_via_newtonschulz5(
                                g3[e_i],
                                steps=ns_steps,
                                use_bf16=use_bf16_ns,
                                use_polar_express=self._use_polar_express,
                            )
                            u_e.mul_(scale)
                            u_3d[e_i].copy_(u_e)
                            del u_e
                        upds = [u_3d]
                    else:
                        slices: list[torch.Tensor] = []
                        counts: list[int] = []
                        for t in g_for_ns:
                            if t.ndim == 2:
                                slices.append(t.unsqueeze(0))
                                counts.append(1)
                            else:
                                slices.append(t)
                                counts.append(int(t.shape[0]))
                        batched_in = slices[0] if len(slices) == 1 else torch.cat(slices, dim=0)
                        batched_out = zeropower_via_newtonschulz5(
                            batched_in,
                            steps=ns_steps,
                            use_bf16=use_bf16_ns,
                            use_polar_express=self._use_polar_express,
                        )
                        del batched_in, slices
                        batched_out.mul_(scale)
                        if ndim_g == 2:
                            upds = list(batched_out.unbind(0))
                        elif len(counts) == 1:
                            upds = [batched_out]
                        else:
                            upds = list(torch.split(batched_out, counts, dim=0))
                        del batched_out

                    if moms_c is None or self._nesterov_muon:
                        if g_for_ns is not moms_c:
                            del g_for_ns
                    else:
                        del g_for_ns

                    # 3) Fused Triton WD + ScheduleFree + BEMA Commit (0 B temp allocs, 0 syncs)
                    can_triton_u = can_triton_sub and all(
                        u.is_contiguous()
                        or (u.ndim in (2, 3) and u.transpose(-2, -1).is_contiguous())
                        for u in upds
                    )
                    if can_triton_u and triton_mod is not None:
                        bema_on_gpu = (
                            use_bema_bucket
                            and (not self.bema_cpu_offload)
                            and bema_state_b is not None
                            and in_cool_vec is not None
                            and enter_vec is not None
                        )
                        bema_offload_cuda = (
                            use_bema_bucket
                            and self.bema_cpu_offload
                            and bema_state_b is not None
                            and in_cool_vec is not None
                            and enter_vec is not None
                        )
                        if (bema_on_gpu or bema_offload_cuda) and bema_state_b is not None:
                            ancs_b, emas_b, b_steps_b, ents_b = bema_state_b
                        else:
                            ancs_b = emas_b = b_steps_b = ents_b = None

                        y_prev_host_map: list[list[torch.Tensor] | None] | None = None
                        if bema_offload_cuda and enter_vec is not None:
                            y_prev_host_map = []
                            for p_ref, y_p in zip(ps_c, ys_c, strict=True):
                                if id(p_ref) not in self._bema_offload_entered_pids:
                                    sls = self._iter_tensor_block_slices(
                                        tuple(y_p.shape), max_chunk
                                    )
                                    yp_l: list[torch.Tensor] = []
                                    for sl in sls:
                                        yp_h = torch.empty(
                                            y_p[sl].shape,
                                            dtype=calc_dt,
                                            device=torch.device("cpu"),
                                        )
                                        self._copy_tensor_to_host_targets_sliced(
                                            y_p[sl], (yp_h,), max_elems=max(int(yp_h.numel()), 1)
                                        )
                                        yp_l.append(yp_h)
                                    y_prev_host_map.append(yp_l)
                                else:
                                    y_prev_host_map.append(None)

                        bad_mask = triton_mod.triton_sf_muon_bema_commit_fp32(
                            self._sf_triton_topo_cache,
                            dev=dev,
                            ps=ys_c,
                            upds=upds,
                            xs=xs_c,
                            zs=zs_c,
                            neg_lr_vec=neg_lr_dt,
                            ckp1_vec=ckp1_dt,
                            one_m_ckp1_vec=one_m_ckp1_dt,
                            gf_vec=eff_gf_vec,
                            beta1=beta1,
                            wd=wd,
                            cautious_wd=cautious_wd,
                            wd_eff_t=wd_eff_bucket_t,
                            in_cool_vec=in_cool_vec,
                            enter_vec=enter_vec,
                            ancs=ancs_b if bema_on_gpu else None,
                            emas=emas_b if bema_on_gpu else None,
                            bsteps=b_steps_b if bema_on_gpu else None,
                            bents=ents_b if bema_on_gpu else None,
                            beta_vec=beta_vec_t if bema_on_gpu else None,
                            one_m_beta_vec=one_m_beta_vec_t if bema_on_gpu else None,
                            k_cands=k_cands_t if bema_on_gpu else None,
                        )
                        ok_mask_m = 15 if enter_vec is not None else 14
                        ok_y_vec = eff_gf_vec & ((bad_mask & ok_mask_m) == 0)
                        self._rollback_counters_on_reject(
                            step_ts_c, wsum_ts_c, prev_steps_c, prev_wsums_c, ok_y_vec
                        )

                        if (
                            bema_offload_cuda
                            and ancs_b is not None
                            and emas_b is not None
                            and b_steps_b is not None
                            and ents_b is not None
                            and in_cool_vec is not None
                            and enter_vec is not None
                            and beta_vec_t is not None
                            and one_m_beta_vec_t is not None
                            and k_cands_t is not None
                        ):
                            safe_ent_vec = enter_vec & ((bad_mask & 1) == 0)
                            for idx_p, (
                                p_ref,
                                y_post,
                                anc_h,
                                ema_h,
                                bs_t,
                                en_t,
                                kc_s,
                                ok_y_s,
                                in_c_s,
                                eff_e_s,
                                b_s,
                                omb_s,
                            ) in enumerate(
                                zip(
                                    ps_c,
                                    ys_c,
                                    ancs_b,
                                    emas_b,
                                    b_steps_b,
                                    ents_b,
                                    k_cands_t.unbind(0),
                                    ok_y_vec.unbind(0),
                                    in_cool_vec.unbind(0),
                                    safe_ent_vec.unbind(0),
                                    beta_vec_t.unbind(0),
                                    one_m_beta_vec_t.unbind(0),
                                    strict=True,
                                )
                            ):
                                self._enqueue_cuda_bema_offload_slice(
                                    dev=dev,
                                    p_post=y_post,
                                    y_prev_host_slices=(
                                        y_prev_host_map[idx_p]
                                        if y_prev_host_map is not None
                                        else None
                                    ),
                                    anc_host=anc_h,
                                    ema_host=ema_h,
                                    ok_y_s=ok_y_s,
                                    in_cool_s=in_c_s,
                                    safe_ent_s=eff_e_s,
                                    beta_dt=b_s,
                                    one_m_beta_dt=omb_s,
                                    max_elems=max_chunk,
                                    b_step_t=bs_t,
                                    ent_t=en_t,
                                    k_cand_s=kc_s,
                                    param_id=id(p_ref),
                                )

                        del upds, ys_c
                        continue

                    # PyTorch exact fallback (CPU, fp64, non-contiguous views, or Triton disabled)
                    if wd != 0.0:
                        wd_eff_t = (
                            raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(()) * float(wd)
                            if isinstance(raw_wd_m, torch.Tensor)
                            else None
                        )
                        for c_start, c_end in self._iter_param_chunks(ps_c, max_chunk):
                            ps_wd = ps_c[c_start:c_end]
                            upds_wd = upds[c_start:c_end]
                            ys_wd = ys_c[c_start:c_end]
                            if len(ps_wd) == 1 and int(ps_wd[0].numel()) > max_chunk:
                                u_w0 = upds_wd[0]
                                y_w0 = ys_wd[0]
                                for sl in self._iter_tensor_block_slices(
                                    tuple(u_w0.shape), max_chunk
                                ):
                                    u_sl = u_w0[sl]
                                    y_sl = y_w0[sl]
                                    if wd_eff_t is not None:
                                        if cautious_wd:
                                            mask = cautious_weight_decay_mask(u_sl, y_sl)
                                            mask.mul_(y_sl)
                                            mask.mul_(wd_eff_t)
                                            u_sl.add_(mask)
                                            del mask
                                        else:
                                            dec = y_sl * wd_eff_t
                                            u_sl.add_(dec)
                                            del dec
                                    elif cautious_wd:
                                        mask = cautious_weight_decay_mask(u_sl, y_sl)
                                        mask.mul_(y_sl)
                                        u_sl.add_(mask, alpha=wd)
                                        del mask
                                    else:
                                        u_sl.add_(y_sl, alpha=wd)
                            elif wd_eff_t is not None:
                                if cautious_wd:
                                    masks = [
                                        cautious_weight_decay_mask(u, y)
                                        for u, y in zip(upds_wd, ys_wd, strict=True)
                                    ]
                                    torch._foreach_mul_(masks, ys_wd)
                                    torch._foreach_mul_(masks, wd_eff_t)
                                    torch._foreach_add_(upds_wd, masks)
                                    del masks
                                else:
                                    decays = torch._foreach_mul(ys_wd, wd_eff_t)
                                    torch._foreach_add_(upds_wd, decays)
                                    del decays
                            elif cautious_wd:
                                masks = [
                                    cautious_weight_decay_mask(u, y)
                                    for u, y in zip(upds_wd, ys_wd, strict=True)
                                ]
                                torch._foreach_mul_(masks, ys_wd)
                                torch._foreach_add_(upds_wd, masks, alpha=wd)
                                del masks
                            else:
                                torch._foreach_add_(upds_wd, ys_wd, alpha=wd)

                    ok_y_sub = self._commit_primal_and_bema_bucket(
                        group=group,
                        dev=dev,
                        calc_dt=calc_dt,
                        same_dt=same_dt,
                        beta1=beta1,
                        ps_b=ps_c,
                        ys_b=ys_c,
                        xs_b=xs_c,
                        zs_b=zs_c,
                        upds=upds,
                        lr_vec=lr_vec,
                        ckp1_vec=ckp1_vec,
                        gf_vec=eff_gf_vec,
                        use_bema_bucket=use_bema_bucket,
                        in_cool_vec=in_cool_vec,
                        enter_vec=enter_vec,
                        bema_state_b=bema_state_b,
                    )
                    self._rollback_counters_on_reject(
                        step_ts_c, wsum_ts_c, prev_steps_c, prev_wsums_c, ok_y_sub
                    )
                    del upds, ys_c

        clear_ns5_workspace_cache()
        group["train_mode"] = True

    def _step_adamw_group(
        self,
        group: dict[str, Any],
        *,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        wd: float,
        warmup_steps: int,
        r_pow: float,
        cautious_wd: bool,
        found_inf: torch.Tensor | None,
    ) -> None:
        sf_buckets: dict[
            tuple[torch.device, torch.dtype, bool],
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
            ],
        ] = {}

        for p in group["params"]:
            if p.grad is None:
                continue
            calc_dt = _calc_dtype(p.dtype)
            st = self.state[p]
            if "z" not in st:
                y_init = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                st["z"] = y_init.clone()
                st["x"] = y_init.clone()
                st["exp_avg_sq"] = torch.zeros_like(y_init)
                del y_init
            step_t, wsum_t = self._ensure_tensor_counters(st, device=p.device)

            bkey = (p.device, calc_dt, p.dtype == calc_dt)
            ps_b, step_ts_b, wsum_ts_b = sf_buckets.setdefault(bkey, ([], [], []))
            ps_b.append(p)
            step_ts_b.append(step_t)
            wsum_ts_b.append(wsum_t)

        log_b2 = math.log(beta2) if beta2 > 0.0 else None
        max_chunk = self._group_chunk_max_elems(group)
        bema_on_group = (
            self.use_wsd_bema_tail or bool(group.get("bema_active", False)) or self._bema_active
        )
        manual_cool = bool(group.get("in_wsd_cooldown", False)) or self._in_wsd_cooldown
        wsd_phases = self._wsd_phase_counts

        for (dev, calc_dt, same_dt), (ps_b, step_ts_b, wsum_ts_b) in sf_buckets.items():
            with _autocast_disabled(dev):
                raw_wd_m = group.get("_wd_wd_mult_t")
                bucket_has_bema = bema_on_group and any(
                    "bema_anchor" in self.state[p] for p in ps_b
                )
                init_lr_b, peak_lr_b, host_lr_dropped_b = self._resolve_group_wsd_peak_and_drop(
                    group, lr=lr, wsd_phases=wsd_phases, manual_cool=manual_cool
                )
                zero_s = torch.zeros((), device=dev, dtype=calc_dt)

                triton_mod: Any = None
                if (
                    self._use_triton_commit
                    and dev.type == "cuda"
                    and calc_dt == torch.float32
                    and same_dt
                ):
                    from mars_titan.models.mmarrs import fused_opt_triton_fp32 as _fopt

                    if _fopt.HAS_FUSED_OPT_TRITON:
                        triton_mod = _fopt

                triton_idxs: list[int] = []
                fallback_idxs: list[int] = []
                if triton_mod is not None:
                    for idx, p in enumerate(ps_b):
                        g_p = p.grad
                        st_p = self.state[p]
                        bema_ok = (
                            (not bema_on_group)
                            or self.bema_cpu_offload
                            or ("bema_anchor" not in st_p)
                            or (
                                st_p["bema_anchor"].is_contiguous()
                                and st_p["bema_ema"].is_contiguous()
                                and st_p["bema_anchor"].device == dev
                                and st_p["bema_ema"].device == dev
                            )
                        )
                        if (
                            g_p is not None
                            and p.numel() > 0
                            and p.is_contiguous()
                            and g_p.dtype == torch.float32
                            and g_p.is_contiguous()
                            and st_p["x"].is_contiguous()
                            and st_p["z"].is_contiguous()
                            and st_p["exp_avg_sq"].is_contiguous()
                            and bema_ok
                        ):
                            triton_idxs.append(idx)
                        else:
                            fallback_idxs.append(idx)
                else:
                    fallback_idxs = list(range(len(ps_b)))

                if triton_idxs and triton_mod is not None:
                    ps_t = [ps_b[i] for i in triton_idxs]
                    step_ts_t = [step_ts_b[i] for i in triton_idxs]
                    wsum_ts_t = [wsum_ts_b[i] for i in triton_idxs]
                    xs_t = [self.state[p]["x"] for p in ps_t]
                    zs_t = [self.state[p]["z"] for p in ps_t]
                    vs_t = [self.state[p]["exp_avg_sq"] for p in ps_t]
                    gs_t = [p.grad.detach() for p in ps_t if p.grad is not None]
                    ys_t = [p.detach() for p in ps_t]
                    raw_gf_vec_t = self._batch_finiteness_mask(gs_t)
                    prev_steps_t = torch.stack(step_ts_t)
                    prev_wsums_t = torch.stack(wsum_ts_t)

                    (
                        lr_vec_t,
                        ckp1_vec_t,
                        eff_steps_t,
                        gf_vec_t,
                        use_bema_t,
                        in_cool_t,
                        enter_t,
                        bema_state_t,
                    ) = self._prepare_bucket_bema_and_schedule(
                        group=group,
                        ps_b=ps_t,
                        ys_b=ys_t,
                        step_ts=step_ts_t,
                        wsum_ts=wsum_ts_t,
                        raw_gf_vec=raw_gf_vec_t,
                        lr=lr,
                        beta1=beta1,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        dev=dev,
                        found_inf=found_inf,
                        bucket_has_existing_bema=bucket_has_bema,
                        bucket_init_lr=init_lr_b,
                        bucket_peak_lr=peak_lr_b,
                        bucket_host_lr_dropped=host_lr_dropped_b,
                    )
                    if log_b2 is not None:
                        b2_pow_t = torch.exp(eff_steps_t * log_b2)
                        bc2_vec_t = torch.sqrt((1.0 - b2_pow_t).clamp_min(1e-30)).to(dtype=calc_dt)
                    else:
                        bc2_vec_t = torch.ones_like(eff_steps_t, dtype=calc_dt)

                    wd_eff_t = (
                        raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(()) * float(wd)
                        if (wd != 0.0 and isinstance(raw_wd_m, torch.Tensor))
                        else None
                    )
                    neg_lr_t = (-lr_vec_t).to(dtype=calc_dt)
                    ckp1_dt_t = ckp1_vec_t.to(dtype=calc_dt)
                    one_m_ckp1_dt_t = 1.0 - ckp1_dt_t

                    bema_on_gpu_a = (
                        use_bema_t
                        and (not self.bema_cpu_offload)
                        and bema_state_t is not None
                        and in_cool_t is not None
                        and enter_t is not None
                    )
                    bema_offload_a = (
                        use_bema_t
                        and self.bema_cpu_offload
                        and bema_state_t is not None
                        and in_cool_t is not None
                        and enter_t is not None
                    )
                    beta_vec_a: torch.Tensor | None = None
                    one_m_beta_vec_a: torch.Tensor | None = None
                    k_cands_a: torch.Tensor | None = None
                    if (bema_on_gpu_a or bema_offload_a) and bema_state_t is not None:
                        ancs_a, emas_a, b_steps_a, ents_a = bema_state_t
                        kappa, _eta, _lag, rho = _validate_bema_hyperparams(
                            group.get("bema_kappa", self.bema_kappa),
                            group.get("bema_eta", self.bema_eta),
                            group.get("bema_lag_scale", self.bema_lag_scale),
                            group.get("bema_rho", self.bema_rho),
                        )
                        b_steps_vec = torch.stack(b_steps_a)
                        zero_i64 = torch.zeros((), device=dev, dtype=torch.int64)
                        b_steps_base = torch.where(
                            enter_t
                            if enter_t is not None
                            else torch.zeros_like(b_steps_vec, dtype=torch.bool),
                            zero_i64,
                            b_steps_vec,
                        )
                        k_cands_a = b_steps_base + 1
                        tau_vec = rho + k_cands_a.to(dtype=torch.float64)
                        beta_vec_a = tau_vec.pow(-kappa).to(dtype=calc_dt)
                        one_m_beta_vec_a = 1.0 - beta_vec_a
                    else:
                        ancs_a = emas_a = b_steps_a = ents_a = None

                    y_prev_host_a: list[list[torch.Tensor] | None] | None = None
                    if bema_offload_a and enter_t is not None:
                        y_prev_host_a = []
                        for p_ref, y_p in zip(ps_t, ys_t, strict=True):
                            if id(p_ref) not in self._bema_offload_entered_pids:
                                sls = self._iter_tensor_block_slices(tuple(y_p.shape), max_chunk)
                                yp_l_a: list[torch.Tensor] = []
                                for sl in sls:
                                    yp_h = torch.empty(
                                        y_p[sl].shape, dtype=calc_dt, device=torch.device("cpu")
                                    )
                                    self._copy_tensor_to_host_targets_sliced(
                                        y_p[sl], (yp_h,), max_elems=max(int(yp_h.numel()), 1)
                                    )
                                    yp_l_a.append(yp_h)
                                y_prev_host_a.append(yp_l_a)
                            else:
                                y_prev_host_a.append(None)

                    bad_mask_a = triton_mod.triton_sf_adamw_bema_commit_fp32(
                        self._sf_triton_topo_cache,
                        dev=dev,
                        ps=ys_t,
                        gs=gs_t,
                        xs=xs_t,
                        zs=zs_t,
                        vs=vs_t,
                        neg_lr_vec=neg_lr_t,
                        ckp1_vec=ckp1_dt_t,
                        one_m_ckp1_vec=one_m_ckp1_dt_t,
                        bc2_vec=bc2_vec_t,
                        gf_vec=gf_vec_t,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        wd=wd,
                        cautious_wd=cautious_wd,
                        wd_eff_t=wd_eff_t,
                        in_cool_vec=in_cool_t,
                        enter_vec=enter_t,
                        ancs=ancs_a if bema_on_gpu_a else None,
                        emas=emas_a if bema_on_gpu_a else None,
                        bsteps=b_steps_a if bema_on_gpu_a else None,
                        bents=ents_a if bema_on_gpu_a else None,
                        beta_vec=beta_vec_a if bema_on_gpu_a else None,
                        one_m_beta_vec=one_m_beta_vec_a if bema_on_gpu_a else None,
                        k_cands=k_cands_a if bema_on_gpu_a else None,
                    )
                    ok_mask_a = 47 if enter_t is not None else 46
                    ok_y_a = gf_vec_t & ((bad_mask_a & ok_mask_a) == 0)
                    self._rollback_counters_on_reject(
                        step_ts_t, wsum_ts_t, prev_steps_t, prev_wsums_t, ok_y_a
                    )
                    if (
                        bema_offload_a
                        and ancs_a is not None
                        and emas_a is not None
                        and b_steps_a is not None
                        and ents_a is not None
                        and in_cool_t is not None
                        and enter_t is not None
                        and beta_vec_a is not None
                        and one_m_beta_vec_a is not None
                        and k_cands_a is not None
                    ):
                        safe_ent_a = enter_t & ((bad_mask_a & 1) == 0)
                        for idx_p, (
                            p_ref,
                            y_post,
                            anc_h,
                            ema_h,
                            bs_t,
                            en_t,
                            kc_s,
                            ok_y_s,
                            in_c_s,
                            eff_e_s,
                            b_s,
                            omb_s,
                        ) in enumerate(
                            zip(
                                ps_t,
                                ys_t,
                                ancs_a,
                                emas_a,
                                b_steps_a,
                                ents_a,
                                k_cands_a.unbind(0),
                                ok_y_a.unbind(0),
                                in_cool_t.unbind(0),
                                safe_ent_a.unbind(0),
                                beta_vec_a.unbind(0),
                                one_m_beta_vec_a.unbind(0),
                                strict=True,
                            )
                        ):
                            self._enqueue_cuda_bema_offload_slice(
                                dev=dev,
                                p_post=y_post,
                                y_prev_host_slices=(
                                    y_prev_host_a[idx_p] if y_prev_host_a is not None else None
                                ),
                                anc_host=anc_h,
                                ema_host=ema_h,
                                ok_y_s=ok_y_s,
                                in_cool_s=in_c_s,
                                safe_ent_s=eff_e_s,
                                beta_dt=b_s,
                                one_m_beta_dt=omb_s,
                                max_elems=max_chunk,
                                b_step_t=bs_t,
                                ent_t=en_t,
                                k_cand_s=kc_s,
                                param_id=id(p_ref),
                            )

                if not fallback_idxs:
                    continue

                ps_fb = [ps_b[i] for i in fallback_idxs]
                step_ts_fb = [step_ts_b[i] for i in fallback_idxs]
                wsum_ts_fb = [wsum_ts_b[i] for i in fallback_idxs]

                for c_start, c_end in self._iter_param_chunks(ps_fb, max_chunk):
                    ps_c = ps_fb[c_start:c_end]
                    step_ts_c = step_ts_fb[c_start:c_end]
                    wsum_ts_c = wsum_ts_fb[c_start:c_end]
                    xs_c = [self.state[p]["x"] for p in ps_c]
                    zs_c = [self.state[p]["z"] for p in ps_c]
                    vs_c = [self.state[p]["exp_avg_sq"] for p in ps_c]
                    raw_gs_c: list[torch.Tensor] = []
                    for p in ps_c:
                        g_p = p.grad
                        if g_p is None:
                            raise RuntimeError("Unexpected None grad in SF-AdamW chunk")
                        raw_gs_c.append(g_p.detach())
                    raw_gf_vec_a = self._batch_finiteness_mask(raw_gs_c)
                    prev_steps_c = torch.stack(step_ts_c)
                    prev_wsums_c = torch.stack(wsum_ts_c)

                    is_giant_single = len(ps_c) == 1 and int(ps_c[0].numel()) > max_chunk

                    ys_c = (
                        [ps_c[0].detach()]
                        if (is_giant_single and same_dt)
                        else [p.detach() if same_dt else p.detach().to(dtype=calc_dt) for p in ps_c]
                    )
                    (
                        lr_vec,
                        ckp1_vec,
                        eff_steps,
                        gf_vec,
                        use_bema_bucket,
                        in_cool_vec,
                        enter_vec,
                        bema_state_b,
                    ) = self._prepare_bucket_bema_and_schedule(
                        group=group,
                        ps_b=ps_c,
                        ys_b=ys_c,
                        step_ts=step_ts_c,
                        wsum_ts=wsum_ts_c,
                        raw_gf_vec=raw_gf_vec_a,
                        lr=lr,
                        beta1=beta1,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        dev=dev,
                        found_inf=found_inf,
                        bucket_has_existing_bema=bucket_has_bema,
                        bucket_init_lr=init_lr_b,
                        bucket_peak_lr=peak_lr_b,
                        bucket_host_lr_dropped=host_lr_dropped_b,
                    )

                    if log_b2 is not None:
                        b2_pow = torch.exp(eff_steps * log_b2)
                        bc2_vec = torch.sqrt((1.0 - b2_pow).clamp_min(1e-30))
                    else:
                        bc2_vec = torch.ones_like(eff_steps)

                    if is_giant_single:
                        bema_single = (
                            (
                                bema_state_b[0][0],
                                bema_state_b[1][0],
                                bema_state_b[2][0],
                                bema_state_b[3][0],
                            )
                            if bema_state_b is not None
                            else None
                        )
                        del ys_c
                        ok_y_single = self._commit_single_large_adamw_sliced(
                            group=group,
                            dev=dev,
                            calc_dt=calc_dt,
                            same_dt=same_dt,
                            beta1=beta1,
                            beta2=beta2,
                            eps=eps,
                            wd=wd,
                            cautious_wd=cautious_wd,
                            raw_wd_m=raw_wd_m,
                            p=ps_c[0],
                            g_raw=raw_gs_c[0],
                            x_t=xs_c[0],
                            z_t=zs_c[0],
                            v_t=vs_c[0],
                            lr_s=lr_vec[0],
                            ckp1_s=ckp1_vec[0],
                            bc2_s=bc2_vec[0],
                            gf_s=gf_vec[0],
                            use_bema_bucket=use_bema_bucket,
                            in_cool_s=in_cool_vec[0] if in_cool_vec is not None else None,
                            enter_s=enter_vec[0] if enter_vec is not None else None,
                            bema_single=bema_single,
                        )
                        self._rollback_counters_on_reject(
                            step_ts_c, wsum_ts_c, prev_steps_c, prev_wsums_c, ok_y_single.reshape(1)
                        )
                        del raw_gs_c
                        continue

                    g_fins = list(gf_vec.unbind(0))
                    gs_c = [
                        torch.where(gf, g if g.dtype == calc_dt else g.to(dtype=calc_dt), zero_s)
                        for gf, g in zip(g_fins, raw_gs_c, strict=True)
                    ]
                    del raw_gs_c

                    v_new = list(torch._foreach_mul(vs_c, beta2))
                    torch._foreach_addcmul_(v_new, gs_c, gs_c, value=1.0 - beta2)
                    ok_v_vec = gf_vec & self._batch_finiteness_mask(v_new)

                    bc2_ts = list(bc2_vec.to(dtype=calc_dt).unbind(0))
                    denoms = torch._foreach_sqrt(v_new)
                    torch._foreach_div_(denoms, bc2_ts)
                    torch._foreach_add_(denoms, eps)
                    upds = list(torch._foreach_div(gs_c, denoms))
                    del gs_c, denoms
                    if wd != 0.0:
                        if isinstance(raw_wd_m, torch.Tensor):
                            wd_eff_t = raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(
                                ()
                            ) * float(wd)
                            if cautious_wd:
                                masks = [
                                    cautious_weight_decay_mask(u, y)
                                    for u, y in zip(upds, ys_c, strict=True)
                                ]
                                torch._foreach_mul_(masks, ys_c)
                                torch._foreach_mul_(masks, wd_eff_t)
                                torch._foreach_add_(upds, masks)
                                del masks
                            else:
                                decays = torch._foreach_mul(ys_c, wd_eff_t)
                                torch._foreach_add_(upds, decays)
                                del decays
                        elif cautious_wd:
                            masks = [
                                cautious_weight_decay_mask(u, y)
                                for u, y in zip(upds, ys_c, strict=True)
                            ]
                            torch._foreach_mul_(masks, ys_c)
                            torch._foreach_add_(upds, masks, alpha=wd)
                            del masks
                        else:
                            torch._foreach_add_(upds, ys_c, alpha=wd)

                    ok_y_c = self._commit_primal_and_bema_bucket(
                        group=group,
                        dev=dev,
                        calc_dt=calc_dt,
                        same_dt=same_dt,
                        beta1=beta1,
                        ps_b=ps_c,
                        ys_b=ys_c,
                        xs_b=xs_c,
                        zs_b=zs_c,
                        upds=upds,
                        lr_vec=lr_vec,
                        ckp1_vec=ckp1_vec,
                        gf_vec=ok_v_vec,
                        use_bema_bucket=use_bema_bucket,
                        in_cool_vec=in_cool_vec,
                        enter_vec=enter_vec,
                        bema_state_b=bema_state_b,
                    )
                    for v_t, vn_t, ok_all in zip(vs_c, v_new, ok_y_c.unbind(0), strict=True):
                        torch.where(ok_all, vn_t, v_t, out=v_t)
                    del v_new
                    self._rollback_counters_on_reject(
                        step_ts_c, wsum_ts_c, prev_steps_c, prev_wsums_c, ok_y_c
                    )
                    del upds, ys_c

        group["train_mode"] = True


class PeriodicASAMController:
    """Zero-host-sync Periodic Scale-Invariant Adaptive SAM (`Kwon et al., ICML 2021 Eq. 7`).

    Triggers exact scale-invariant ASAM ascent strictly on steps `t % period_k == 0`
    (`+25%` compute at `k=4`):
      `T_w = |w| + eta`
      `eps = rho * T_w^2 * g / ||T_w * g||_2`
    invariant under network rescaling `w -> c * w, g -> g / c` (`eps / w` constant at `eta=0`).

    Implemented via vectorized `torch._foreach_*` in master FP32/FP64 precision with:
      - Zero host-syncs (no `.item()`, `.cpu()`, `.tolist()`, `.numpy()`, or data branches),
      - Strict preservation of `ScheduleFree` `opt.train()` / `opt.eval()` state,
      - Native 0-clone `found_inf` handoff for `ScheduleFreeMuonOptimizer` (`0x` extra optimizer
        state VRAM on both ASAM and regular steps, exact rollback of `p, x, z, exp_avg_sq,
        momentum_buffer, step, weight_sum`!), plus fallback rollback for generic PyTorch
        optimizers (with `guard_non_asam_steps=False` default to avoid cloning on regular steps).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        rho: float = 0.05,
        period_k: int = 4,
        eta: float = 1e-2,
        eps: float = 1e-12,
        enabled: bool = True,
        guard_non_asam_steps: bool = False,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"rho must be >= 0; got {rho}")
        if period_k < 1:
            raise ValueError(f"period_k must be >= 1; got {period_k}")
        if eta < 0.0:
            raise ValueError(f"eta must be >= 0; got {eta}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0; got {eps}")

        self.optimizer = optimizer
        self.rho = float(rho)
        self.period_k = int(period_k)
        self.eta = float(eta)
        self.eps = float(eps)
        self.enabled = bool(enabled)
        self.guard_non_asam_steps = bool(guard_non_asam_steps)

        sig = inspect.signature(optimizer.step)
        self._supports_native_found_inf: bool = "found_inf" in sig.parameters

        self.step_count: int = 0
        self.asam_steps: int = 0
        self.regular_steps: int = 0
        self.last_found_inf: torch.Tensor | None = None

        self._in_asam_step: bool = False
        self._saved_params: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        self._first_step_finite: torch.Tensor | None = None

    def _all_params(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if isinstance(p, torch.Tensor):
                    out.append(p)
        return out

    @staticmethod
    def _check_grads_finite(
        grads: list[torch.Tensor],
        device: torch.device,
    ) -> torch.Tensor:
        if not grads:
            return torch.ones((), device=device, dtype=torch.bool)
        by_dev: dict[torch.device, list[torch.Tensor]] = {}
        for g in grads:
            by_dev.setdefault(g.device, []).append(g)
        flags = [
            torch.isfinite(torch.stack(torch._foreach_norm(g_list))).all().to(device=device)
            for g_list in by_dev.values()
        ]
        return torch.stack(flags).all()

    @staticmethod
    def _copy_pairs_foreach(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        buckets: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for dst, src in pairs:
            key = (dst.device, dst.dtype)
            ds, ss = buckets.setdefault(key, ([], []))
            ds.append(dst)
            ss.append(src)
        for ds, ss in buckets.values():
            torch._foreach_copy_(ds, ss)

    @torch.no_grad()
    def _restore_saved_params_on_abort(self) -> None:
        if self._saved_params is not None:
            self._copy_pairs_foreach(self._saved_params)
        self._saved_params = None
        self._first_step_finite = None
        self._in_asam_step = False

    def should_apply_asam(self, step_idx: int | None = None) -> bool:
        """Return `True` iff ASAM ascent triggers on `step_idx` (default `self.step_count`)."""
        idx = self.step_count if step_idx is None else int(step_idx)
        return self.enabled and self.rho > 0.0 and (idx % self.period_k == 0)

    def state_dict(self) -> dict[str, int]:
        """Serialize periodic ASAM schedule counters for exact checkpoint resume."""
        return dict(
            step_count=int(self.step_count),
            asam_steps=int(self.asam_steps),
            regular_steps=int(self.regular_steps),
        )

    @staticmethod
    def validate_state_dict(state: Any) -> dict[str, int]:
        """Read-only structural validation of PeriodicASAMController state_dict."""
        if not isinstance(state, dict):
            raise ValueError(f"Invalid PeriodicASAMController state_dict: {type(state).__name__}")
        parsed: dict[str, int] = {}
        for key in ("step_count", "asam_steps", "regular_steps"):
            raw = state.get(key)
            if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
                raise ValueError(f"Invalid PeriodicASAMController {key}={raw!r}")
            parsed[key] = int(raw)
        return parsed

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Atomically restore periodic ASAM schedule counters."""
        parsed = self.validate_state_dict(state)
        self.step_count = parsed["step_count"]
        self.asam_steps = parsed["asam_steps"]
        self.regular_steps = parsed["regular_steps"]

    @torch.no_grad()
    def first_step(
        self,
        *,
        zero_grad: bool = True,
        found_inf: torch.Tensor | None = None,
    ) -> bool:
        """Apply exact Kwon et al. Eq. 7 ASAM ascent `w -> w + rho * T_w^2 g / ||T_w g||_2`."""
        if not self.should_apply_asam():
            return False

        all_ps = self._all_params()
        if not all_ps:
            return False

        primary_dev = all_ps[0].device
        saved: list[tuple[torch.Tensor, torch.Tensor]] = [(p, p.detach().clone()) for p in all_ps]
        grad_pairs = [(p, p.grad.detach()) for p in all_ps if p.grad is not None]
        grads = [g for _, g in grad_pairs]

        with _autocast_disabled(primary_dev):
            is_finite_1 = self._check_grads_finite(grads, primary_dev)
            if found_inf is not None:
                is_finite_1 = is_finite_1 & (~found_inf.to(device=primary_dev, dtype=torch.bool))
            if grad_pairs:
                # Group by (device, calc_dt) for vectorized `_foreach_*` ASAM perturbation
                buckets: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                for p, g in grad_pairs:
                    calc_dt = _calc_dtype(p.dtype)
                    ps_b, ws_b, gs_b = buckets.setdefault((p.device, calc_dt), ([], [], []))
                    ps_b.append(p)
                    ws_b.append(p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt))
                    gs_b.append(g if g.dtype == calc_dt else g.to(dtype=calc_dt))

                # Store `(ps_b, t_w, t_w_g)` where `t_w = |w| + eta`; multiply in scale-safe order
                # `t_w * (t_w_g * scale)` AFTER dividing by `global_norm` so extreme `p=1e20` NEVER
                # overflows `t_w^2 * g = 1e40 = Inf -> Inf * 0.0 = NaN` on rejection!
                numer_by_bucket: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                sq_parts: list[torch.Tensor] = []
                for (dev, calc_dt), (ps_b, ws_b, gs_b) in buckets.items():
                    with _autocast_disabled(dev):
                        zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                        g_safe = [torch.where(torch.isfinite(g_c), g_c, zero_s) for g_c in gs_b]
                        t_w = list(torch._foreach_abs(ws_b))
                        if self.eta > 0.0:
                            torch._foreach_add_(t_w, self.eta)
                        # Compute `t_w * g` in FP64-safe norms so even `p=1e20, g=1` stays finite
                        t_w_g = [
                            (tw_i.to(dtype=torch.float64) * g_i.to(dtype=torch.float64))
                            for tw_i, g_i in zip(t_w, g_safe, strict=True)
                        ]
                        norms_64 = [torch.linalg.vector_norm(tg) for tg in t_w_g]
                        b_sq = torch.stack(norms_64).pow(2).sum()
                        sq_parts.append(b_sq.to(device=primary_dev, dtype=torch.float64))
                        numer_by_bucket[(dev, calc_dt)] = (ps_b, t_w, t_w_g)

                total_sq = torch.stack(sq_parts).sum()
                global_norm = torch.sqrt(total_sq.clamp_min(0.0))
                scale_ok = is_finite_1 & torch.isfinite(global_norm) & (global_norm > self.eps)
                denom_64 = torch.where(
                    scale_ok,
                    global_norm + self.eps,
                    torch.ones_like(global_norm),
                )
                scale_64 = torch.where(
                    scale_ok,
                    self.rho / denom_64,
                    torch.zeros_like(global_norm),
                )

                for (dev, calc_dt), (ps_b, t_w, t_w_g) in numer_by_bucket.items():
                    with _autocast_disabled(dev):
                        scale_b64 = scale_64.to(device=dev, dtype=torch.float64)
                        ok_b = scale_ok.to(device=dev, dtype=torch.bool)
                        for p, tw_i, tg64 in zip(ps_b, t_w, t_w_g, strict=True):
                            # Scale-safe order: `(t_w_g * scale)` is O(rho) BEFORE multiplying `t_w`
                            pert_c = (tw_i.to(dtype=torch.float64) * (tg64 * scale_b64)).to(
                                dtype=calc_dt
                            )
                            p_c = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)
                            p_cand = (p_c + pert_c).to(dtype=p.dtype)
                            # Explicit `torch.where` selection on rejection (NEVER `0 * Inf = NaN`!)
                            p.copy_(torch.where(ok_b & torch.isfinite(p_cand), p_cand, p))

        self._saved_params = saved
        self._first_step_finite = is_finite_1
        self._in_asam_step = True

        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)
        return True

    @torch.no_grad()
    def second_step(
        self,
        *,
        zero_grad: bool = False,
        found_inf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Restore `w_orig`, guard NaN/Inf gradients (0 syncs), and invoke `optimizer.step()`."""
        all_ps = self._all_params()
        if not all_ps:
            self.step_count += 1
            self.regular_steps += 1
            res = torch.zeros((), dtype=torch.bool)
            self.last_found_inf = res
            return res

        primary_dev = all_ps[0].device
        was_asam = self._in_asam_step

        if was_asam and self._saved_params is not None:
            saved_params = self._saved_params
            self._copy_pairs_foreach(saved_params)
            is_finite_1 = (
                self._first_step_finite
                if self._first_step_finite is not None
                else torch.ones((), device=primary_dev, dtype=torch.bool)
            )
        else:
            saved_params = []
            is_finite_1 = torch.ones((), device=primary_dev, dtype=torch.bool)

        cur_grads = [p.grad.detach() for p in all_ps if p.grad is not None]
        with _autocast_disabled(primary_dev):
            is_finite_2 = self._check_grads_finite(cur_grads, primary_dev)
            all_finite = is_finite_1.to(device=primary_dev) & is_finite_2
            if found_inf is not None:
                all_finite = all_finite & (~found_inf.to(device=primary_dev, dtype=torch.bool))
            eff_found_inf = ~all_finite

        # Fast-path 1: native 0-sync, 0-clone `found_inf` optimizer (e.g. ScheduleFreeMuonOptimizer
        # and CautiousOrthoGradOptimizerWrapper).
        if self._supports_native_found_inf:
            with _autocast_disabled(primary_dev):
                zero_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
                for p in all_ps:
                    if p.grad is not None:
                        af_dev = all_finite.to(device=p.device)
                        g = p.grad
                        zkey = (g.device, g.dtype)
                        zero_s = zero_cache.get(zkey)
                        if zero_s is None:
                            zero_s = torch.zeros((), device=g.device, dtype=g.dtype)
                            zero_cache[zkey] = zero_s
                        g.copy_(torch.where(af_dev & torch.isfinite(g), g, zero_s))
            try:
                step_fn: Any = self.optimizer.step
                step_fn(found_inf=eff_found_inf)
            except Exception:
                self._saved_params = None
                self._first_step_finite = None
                self._in_asam_step = False
                raise
        else:
            # Generic PyTorch optimizer: rollback on ASAM, explicit guard, or external found_inf
            need_rollback = was_asam or self.guard_non_asam_steps or (found_inf is not None)
            if need_rollback and not saved_params:
                saved_params = [(p, p.detach().clone()) for p in all_ps]

            if need_rollback:
                # Promote CUDA Adam/AdamW groups to `capturable=True` with device-resident `step`
                # so rollback stays 100% on-device with ZERO CUDA->CPU host sync!
                if isinstance(self.optimizer, (torch.optim.Adam, torch.optim.AdamW)):
                    for grp in self.optimizer.param_groups:
                        grp_ps = [p for p in grp["params"] if isinstance(p, torch.Tensor)]
                        if (
                            grp_ps
                            and all(p.is_cuda for p in grp_ps)
                            and not grp.get("capturable", False)
                            and not grp.get("fused", False)
                        ):
                            grp["capturable"] = True
                            for p in grp_ps:
                                st_p = self.optimizer.state.get(p)
                                if st_p and isinstance(st_p.get("step"), torch.Tensor):
                                    if st_p["step"].device != p.device:
                                        st_p["step"] = st_p["step"].to(device=p.device)

                saved_state_tensors: list[tuple[torch.Tensor, str, torch.Tensor, torch.Tensor]] = []
                saved_group_tensors: list[tuple[int, str, torch.Tensor, torch.Tensor]] = []
                pre_state_keys: dict[int, set[str]] = {}
                pre_group_keys: dict[int, set[str]] = {}
                with _autocast_disabled(primary_dev):
                    zero_cache_a: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
                    for g_idx, grp in enumerate(self.optimizer.param_groups):
                        g_tkeys: set[str] = set()
                        for gk, gv in grp.items():
                            if gk != "params" and isinstance(gv, torch.Tensor):
                                g_tkeys.add(gk)
                                saved_group_tensors.append((g_idx, gk, gv, gv.detach().clone()))
                        pre_group_keys[g_idx] = g_tkeys
                    for p in all_ps:
                        if p.grad is not None:
                            af_dev = all_finite.to(device=p.device)
                            g = p.grad
                            zkey = (g.device, g.dtype)
                            zero_s = zero_cache_a.get(zkey)
                            if zero_s is None:
                                zero_s = torch.zeros((), device=g.device, dtype=g.dtype)
                                zero_cache_a[zkey] = zero_s
                            g.copy_(torch.where(af_dev & torch.isfinite(g), g, zero_s))
                        st = self.optimizer.state.get(p)
                        if st:
                            pre_state_keys[id(p)] = {
                                k for k, v in st.items() if isinstance(v, torch.Tensor)
                            }
                            for sk, val in st.items():
                                if isinstance(val, torch.Tensor):
                                    saved_state_tensors.append((p, sk, val, val.detach().clone()))
                        else:
                            pre_state_keys[id(p)] = set()
            else:
                saved_state_tensors = []
                saved_group_tensors = []
                pre_state_keys = {}
                pre_group_keys = {}

            try:
                self.optimizer.step()
            except Exception:
                self._saved_params = None
                self._first_step_finite = None
                self._in_asam_step = False
                raise

            if need_rollback:
                with _autocast_disabled(primary_dev):
                    for p, orig in saved_params:
                        af_dev = all_finite.to(device=p.device)
                        p.copy_(torch.where(af_dev, p, orig))
                        st_post = self.optimizer.state.get(p)
                        if st_post:
                            known = pre_state_keys.get(id(p), set())
                            for k, val in st_post.items():
                                if isinstance(val, torch.Tensor) and k not in known:
                                    af_v = all_finite.to(device=val.device)
                                    fallback = (
                                        orig.to(device=val.device, dtype=val.dtype)
                                        if k in ("x", "z")
                                        else torch.zeros_like(val)
                                    )
                                    val.copy_(torch.where(af_v, val, fallback))
                    for p_s, sk, val_old, v_orig in saved_state_tensors:
                        st_cur = self.optimizer.state.get(p_s)
                        cur_sv = st_cur.get(sk) if st_cur is not None else None
                        if isinstance(cur_sv, torch.Tensor):
                            if cur_sv.dtype == v_orig.dtype and cur_sv.shape == v_orig.shape:
                                af_dev = all_finite.to(device=cur_sv.device)
                                cur_sv.copy_(
                                    torch.where(af_dev, cur_sv, v_orig.to(device=cur_sv.device))
                                )
                            elif (
                                st_cur is not None
                                and cur_sv.shape == v_orig.shape
                                and cur_sv.is_complex() == v_orig.is_complex()
                            ):
                                common_dt = torch.promote_types(cur_sv.dtype, v_orig.dtype)
                                st_cur[sk] = torch.where(
                                    all_finite.to(device=val_old.device),
                                    cur_sv.to(device=val_old.device, dtype=common_dt),
                                    v_orig.to(device=val_old.device, dtype=common_dt),
                                )
                            elif st_cur is not None:
                                st_cur[sk] = v_orig.to(device=val_old.device)
                        else:
                            af_dev = all_finite.to(device=val_old.device)
                            val_old.copy_(torch.where(af_dev, val_old, v_orig))
                            if st_cur is not None:
                                st_cur[sk] = val_old
                    for g_idx, gk, gv_old, gv_orig in saved_group_tensors:
                        grp = self.optimizer.param_groups[g_idx]
                        cur_gv = grp.get(gk)
                        if isinstance(cur_gv, torch.Tensor):
                            if cur_gv.dtype == gv_orig.dtype and cur_gv.shape == gv_orig.shape:
                                af_g = all_finite.to(device=cur_gv.device)
                                cur_gv.copy_(
                                    torch.where(af_g, cur_gv, gv_orig.to(device=cur_gv.device))
                                )
                            elif (
                                cur_gv.shape == gv_orig.shape
                                and cur_gv.is_complex() == gv_orig.is_complex()
                            ):
                                common_dt = torch.promote_types(cur_gv.dtype, gv_orig.dtype)
                                grp[gk] = torch.where(
                                    all_finite.to(device=gv_old.device),
                                    cur_gv.to(device=gv_old.device, dtype=common_dt),
                                    gv_orig.to(device=gv_old.device, dtype=common_dt),
                                )
                            else:
                                grp[gk] = gv_orig.to(device=gv_old.device)
                        else:
                            af_g = all_finite.to(device=gv_old.device)
                            gv_old.copy_(torch.where(af_g, gv_old, gv_orig))
                            grp[gk] = gv_old
                    for g_idx, grp in enumerate(self.optimizer.param_groups):
                        known_g = pre_group_keys.get(g_idx, set())
                        for gk, gv in grp.items():
                            if (
                                gk != "params"
                                and isinstance(gv, torch.Tensor)
                                and gk not in known_g
                            ):
                                af_g = all_finite.to(device=gv.device)
                                gv.copy_(torch.where(af_g, gv, torch.zeros_like(gv)))

        self._saved_params = None
        self._first_step_finite = None
        self._in_asam_step = False

        self.step_count += 1
        if was_asam:
            self.asam_steps += 1
        else:
            self.regular_steps += 1
        self.last_found_inf = eff_found_inf

        if zero_grad:
            self.optimizer.zero_grad(set_to_none=True)
        return eff_found_inf

    def step(
        self,
        closure: Callable[[], torch.Tensor | None] | None = None,
    ) -> tuple[torch.Tensor | None, bool]:
        """Run one periodic step: ASAM ascent + `closure()` on `t % k == 0`, else regular step."""
        if self.should_apply_asam():
            if closure is None:
                raise ValueError(
                    "PeriodicASAMController.step() requires a forward+backward `closure` "
                    "on ASAM steps (t % period_k == 0)."
                )
            self.first_step(zero_grad=True)
            try:
                with torch.enable_grad():
                    loss_2 = closure()
            except Exception:
                self._restore_saved_params_on_abort()
                raise
            fi_closure = (
                (~torch.isfinite(loss_2.detach()).all())
                if isinstance(loss_2, torch.Tensor)
                else None
            )
            self.second_step(zero_grad=False, found_inf=fi_closure)
            return loss_2, True

        self.second_step(zero_grad=False)
        return None, False


@torch.no_grad()
def step_optimizer_zero_sync_guarded(
    optimizer: torch.optim.Optimizer,
    *,
    found_inf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-host-sync non-finite guarded optimizer step for BOTH native & generic optimizers.

    - Native `found_inf` optimizers (`ScheduleFreeMuonOptimizer`, `CautiousOrthoGrad*`):
      zero-clone, zero-sync in-place rollback via `optimizer.step(found_inf=eff_found_inf)`.
    - Generic PyTorch optimizers (e.g. `torch.optim.AdamW`): zero-sync `torch.where` rollback of
      parameters and on-device state tensors when any gradient or `found_inf` is non-finite.
    """
    all_ps: list[torch.Tensor] = [
        p for grp in optimizer.param_groups for p in grp["params"] if isinstance(p, torch.Tensor)
    ]
    if not all_ps:
        return (
            found_inf.detach().to(dtype=torch.bool).reshape(())
            if found_inf is not None
            else torch.zeros((), dtype=torch.bool)
        )

    primary_dev = all_ps[0].device
    cur_grads = [p.grad.detach() for p in all_ps if p.grad is not None]
    with _autocast_disabled(primary_dev):
        grads_finite = PeriodicASAMController._check_grads_finite(cur_grads, primary_dev)
        all_finite = grads_finite
        if found_inf is not None:
            all_finite = all_finite & (~found_inf.to(device=primary_dev, dtype=torch.bool))
        eff_found_inf = ~all_finite

    opt_any: Any = optimizer
    supports_native = getattr(optimizer, "_cached_supports_found_inf", None)
    if supports_native is None:
        supports_native = "found_inf" in inspect.signature(optimizer.step).parameters
        with contextlib.suppress(Exception):
            opt_any._cached_supports_found_inf = supports_native

    if supports_native:
        with _autocast_disabled(primary_dev):
            zero_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
            for p in all_ps:
                if p.grad is not None:
                    af_dev = all_finite.to(device=p.device)
                    g = p.grad
                    zkey = (g.device, g.dtype)
                    zero_s = zero_cache.get(zkey)
                    if zero_s is None:
                        zero_s = torch.zeros((), device=g.device, dtype=g.dtype)
                        zero_cache[zkey] = zero_s
                    g.copy_(torch.where(af_dev & torch.isfinite(g), g, zero_s))
        step_fn: Any = optimizer.step
        step_fn(found_inf=eff_found_inf)
        return eff_found_inf

    # Generic optimizer (e.g. AdamW): promote CUDA Adam/AdamW groups to `capturable=True` with
    # device-resident `state["step"]` so rollback is 100% device-local (ZERO CUDA->CPU sync!).
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        for grp in optimizer.param_groups:
            grp_ps = [p for p in grp["params"] if isinstance(p, torch.Tensor)]
            if (
                grp_ps
                and all(p.is_cuda for p in grp_ps)
                and not grp.get("capturable", False)
                and not grp.get("fused", False)
            ):
                grp["capturable"] = True
                for p in grp_ps:
                    st_p = optimizer.state.get(p)
                    if st_p and isinstance(st_p.get("step"), torch.Tensor):
                        if st_p["step"].device != p.device:
                            st_p["step"] = st_p["step"].to(device=p.device)

    saved_params = [(p, p.detach().clone()) for p in all_ps]
    saved_state_tensors: list[tuple[torch.Tensor, str, torch.Tensor, torch.Tensor]] = []
    saved_group_tensors: list[tuple[int, str, torch.Tensor, torch.Tensor]] = []
    pre_state_keys: dict[int, set[str]] = {}
    pre_group_keys: dict[int, set[str]] = {}
    with _autocast_disabled(primary_dev):
        zero_cache_g: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
        for g_idx, grp in enumerate(optimizer.param_groups):
            g_tkeys: set[str] = set()
            for gk, gv in grp.items():
                if gk != "params" and isinstance(gv, torch.Tensor):
                    g_tkeys.add(gk)
                    saved_group_tensors.append((g_idx, gk, gv, gv.detach().clone()))
            pre_group_keys[g_idx] = g_tkeys
        for p in all_ps:
            if p.grad is not None:
                af_dev = all_finite.to(device=p.device)
                g = p.grad
                zkey = (g.device, g.dtype)
                zero_s = zero_cache_g.get(zkey)
                if zero_s is None:
                    zero_s = torch.zeros((), device=g.device, dtype=g.dtype)
                    zero_cache_g[zkey] = zero_s
                g.copy_(torch.where(af_dev & torch.isfinite(g), g, zero_s))
            st = optimizer.state.get(p)
            if st:
                pre_state_keys[id(p)] = {k for k, v in st.items() if isinstance(v, torch.Tensor)}
                for sk, val in st.items():
                    if isinstance(val, torch.Tensor):
                        saved_state_tensors.append((p, sk, val, val.detach().clone()))
            else:
                pre_state_keys[id(p)] = set()

    optimizer.step()

    with _autocast_disabled(primary_dev):
        for p, orig in saved_params:
            af_dev = all_finite.to(device=p.device)
            p.copy_(torch.where(af_dev, p, orig))
            st_post = optimizer.state.get(p)
            if st_post:
                known = pre_state_keys.get(id(p), set())
                for k, val in st_post.items():
                    if isinstance(val, torch.Tensor) and k not in known:
                        af_v = all_finite.to(device=val.device)
                        fallback = (
                            orig.to(device=val.device, dtype=val.dtype)
                            if k in ("x", "z")
                            else torch.zeros_like(val)
                        )
                        val.copy_(torch.where(af_v, val, fallback))
        for p_s, sk, val_old, v_orig in saved_state_tensors:
            st_cur = optimizer.state.get(p_s)
            cur_sv = st_cur.get(sk) if st_cur is not None else None
            if isinstance(cur_sv, torch.Tensor):
                if cur_sv.dtype == v_orig.dtype and cur_sv.shape == v_orig.shape:
                    af_v = all_finite.to(device=cur_sv.device)
                    cur_sv.copy_(torch.where(af_v, cur_sv, v_orig.to(device=cur_sv.device)))
                elif (
                    st_cur is not None
                    and cur_sv.shape == v_orig.shape
                    and cur_sv.is_complex() == v_orig.is_complex()
                ):
                    common_dt = torch.promote_types(cur_sv.dtype, v_orig.dtype)
                    st_cur[sk] = torch.where(
                        all_finite.to(device=val_old.device),
                        cur_sv.to(device=val_old.device, dtype=common_dt),
                        v_orig.to(device=val_old.device, dtype=common_dt),
                    )
                elif st_cur is not None:
                    st_cur[sk] = v_orig.to(device=val_old.device)
            else:
                af_v = all_finite.to(device=val_old.device)
                val_old.copy_(torch.where(af_v, val_old, v_orig))
                if st_cur is not None:
                    st_cur[sk] = val_old
        for g_idx, grp in enumerate(optimizer.param_groups):
            known_g = pre_group_keys.get(g_idx, set())
            for gk, gv in grp.items():
                if gk != "params" and isinstance(gv, torch.Tensor) and gk not in known_g:
                    af_g = all_finite.to(device=gv.device)
                    gv.copy_(torch.where(af_g, gv, torch.zeros_like(gv)))
        for g_idx, gk, gv_old, gv_orig in saved_group_tensors:
            grp = optimizer.param_groups[g_idx]
            cur_gv = grp.get(gk)
            if isinstance(cur_gv, torch.Tensor):
                if cur_gv.dtype == gv_orig.dtype and cur_gv.shape == gv_orig.shape:
                    af_g = all_finite.to(device=cur_gv.device)
                    cur_gv.copy_(torch.where(af_g, cur_gv, gv_orig.to(device=cur_gv.device)))
                elif cur_gv.shape == gv_orig.shape and cur_gv.is_complex() == gv_orig.is_complex():
                    common_dt = torch.promote_types(cur_gv.dtype, gv_orig.dtype)
                    grp[gk] = torch.where(
                        all_finite.to(device=gv_old.device),
                        cur_gv.to(device=gv_old.device, dtype=common_dt),
                        gv_orig.to(device=gv_old.device, dtype=common_dt),
                    )
                else:
                    grp[gk] = gv_orig.to(device=gv_old.device)
            else:
                af_g = all_finite.to(device=gv_old.device)
                gv_old.copy_(torch.where(af_g, gv_old, gv_orig))
                grp[gk] = gv_old

    return eff_found_inf


# ---------------------------------------------------------------------------
# 3. NonlinearHolographicReadoutAdapter (F2 IB_rbf >> IB_lin gap)
# ---------------------------------------------------------------------------


class NonlinearHolographicReadoutAdapter(nn.Module):
    """Near-identity gated `SwiGLU + RMSNorm + LayerScale` readout adapter (`#286` F2 IB gap).

    Computes in master FP32/FP64 precision inside `_autocast_disabled`:
      `h_out = h + LayerScale(SwiGLU(RMSNorm(h)))`
    with `gamma` initialized to `1e-2` (or exact `0.0` option) and a compact Tensor-Core-aligned
    SwiGLU bottleneck (`<1.5%` params), unlocking nonlinearly encoded holographic/hypergraph
    latent signal (`IB_rbf >> IB_lin`) into linear `alpha_head` readout without overfitting.

    Matched control:
      - `identity_control=True`: returns `h` unchanged.
    """

    def __init__(
        self,
        dim: int,
        *,
        hidden_dim: int | None = None,
        bottleneck_ratio: float = 0.5,
        multiple_of: int = 8,
        gamma_init: float = 1e-2,
        dropout: float = 0.0,
        bias: bool = False,
        identity_control: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be >= 1; got {dim}")
        if bottleneck_ratio <= 0.0:
            raise ValueError(f"bottleneck_ratio must be > 0; got {bottleneck_ratio}")
        if multiple_of < 1:
            raise ValueError(f"multiple_of must be >= 1; got {multiple_of}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0; got {eps}")

        self.dim = int(dim)
        self.identity_control = bool(identity_control)
        self.gamma_init = float(gamma_init)

        if hidden_dim is None:
            raw_h = max(1, int(round(float(self.dim) * float(bottleneck_ratio))))
            if multiple_of > 1:
                raw_h = int(multiple_of) * ((raw_h + int(multiple_of) - 1) // int(multiple_of))
            resolved_h = max(1, raw_h)
        else:
            resolved_h = int(hidden_dim)
            if resolved_h < 1:
                raise ValueError(f"hidden_dim must be >= 1; got {resolved_h}")
        self.hidden_dim = resolved_h

        self.norm = RMSNormSOTA(self.dim, eps=float(eps))
        self.ffn = SwiGLUFFN(
            self.dim,
            hidden_dim=self.hidden_dim,
            multiple_of=1,
            bias=bool(bias),
            dropout=float(dropout),
        )
        self.layer_scale = LayerScale(self.dim, gamma_init=self.gamma_init)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Apply near-identity nonlinear readout transform (or exact identity control)."""
        if self.identity_control:
            return h

        orig_dtype = h.dtype
        device = h.device
        calc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(device):
            h_c = h.to(dtype=calc_dt)
            elem_fin = torch.isfinite(h_c)
            row_fin = elem_fin.all(dim=-1, keepdim=True)
            zeros = torch.zeros_like(h_c)

            # Pre-isolate any non-finite inputs BEFORE RMSNorm & SwiGLU (zero 0*NaN grad leak!)
            h_safe = torch.where(elem_fin, h_c, zeros)
            h_norm = self.norm(h_safe)

            wg = self.ffn.w_gate.weight.to(device=device, dtype=calc_dt)
            wu = self.ffn.w_up.weight.to(device=device, dtype=calc_dt)
            wd = self.ffn.w_down.weight.to(device=device, dtype=calc_dt)
            bg = (
                self.ffn.w_gate.bias.to(device=device, dtype=calc_dt)
                if self.ffn.w_gate.bias is not None
                else None
            )
            bu = (
                self.ffn.w_up.bias.to(device=device, dtype=calc_dt)
                if self.ffn.w_up.bias is not None
                else None
            )
            bd = (
                self.ffn.w_down.bias.to(device=device, dtype=calc_dt)
                if self.ffn.w_down.bias is not None
                else None
            )

            gated = F.silu(F.linear(h_norm, wg, bg)) * F.linear(h_norm, wu, bu)
            delta = F.linear(self.ffn.dropout(gated), wd, bd)
            delta = self.layer_scale(delta)
            delta = torch.where(row_fin, delta, zeros)
            out_c = h_safe + delta

        return out_c.to(dtype=orig_dtype)
