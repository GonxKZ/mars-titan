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

import contextlib
import inspect
import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.models.mmarrs.autotuner_sota import (
    _partition_model_parameters,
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
    "log_sinkhorn_doubly_stochastic",
    "step_optimizer_zero_sync_guarded",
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
# 2. ScheduleFreeMuonOptimizer (SF-Muon) + PeriodicASAMController
# ---------------------------------------------------------------------------


def _normalize_sf_muon_param_groups(
    params: nn.Module | Iterable[torch.Tensor] | Iterable[dict[str, Any]],
    *,
    lr: float,
    weight_decay: float,
    router_lr_scale: float | None,
    muon_lr_scale: float,
    auto_classify_tensors: bool,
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
        use_bf16_ns: bool = False,
        use_polar_express: bool = False,
        nesterov_muon: bool = False,
        cautious_weight_decay: bool = False,
        allow_auto_train: bool = False,
        auto_classify_tensors: bool = True,
    ) -> None:
        if bool(use_bf16_ns):
            raise ValueError(
                "STRICT_FP32_POLICY_VIOLATION (#1934): use_bf16_ns=True is forbidden; "
                "pure IEEE FP32 Polar-Express/NS-5 is mandatory."
            )
        self._use_polar_express = bool(use_polar_express)
        self._nesterov_muon = bool(nesterov_muon)
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0; got {lr}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"betas must be in [0, 1); got {betas}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0; got {eps}")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0; got {weight_decay}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0; got {warmup_steps}")
        if router_lr_scale is not None and router_lr_scale <= 0.0:
            raise ValueError(f"router_lr_scale must be > 0; got {router_lr_scale}")
        if not (0.0 <= muon_momentum < 1.0):
            raise ValueError(f"muon_momentum must be in [0, 1); got {muon_momentum}")
        if ns_steps < 1:
            raise ValueError(f"ns_steps must be >= 1; got {ns_steps}")

        param_groups = _normalize_sf_muon_param_groups(
            params,
            lr=lr,
            weight_decay=weight_decay,
            router_lr_scale=router_lr_scale,
            muon_lr_scale=muon_lr_scale,
            auto_classify_tensors=auto_classify_tensors,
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
            rms_match_adamw=bool(rms_match_adamw),
            use_bf16_ns=bool(use_bf16_ns),
            cautious_weight_decay=bool(cautious_weight_decay),
            use_muon=False,
            group_role="adamw_default",
            train_mode=True,
        )
        super().__init__(param_groups, defaults)
        self.allow_auto_train = bool(allow_auto_train)

        for group in self.param_groups:
            if group.get("use_muon", False):
                for p in group["params"]:
                    if p.ndim not in (2, 3):
                        raise ValueError(
                            f"SF-Muon groups require 2D or 3D tensors; got ndim={p.ndim}"
                        )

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

    @torch.no_grad()
    def eval(self) -> None:
        """Switch ALL parameters (Muon & AdamW) to Polyak-Ruppert averaged iterate `x_t`."""
        for group in self.param_groups:
            if not group.get("train_mode", True):
                continue
            same_ps: list[torch.Tensor] = []
            same_xs: list[torch.Tensor] = []
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and "x" in st:
                    x_t = st["x"]
                    if x_t.dtype == p.dtype:
                        same_ps.append(p)
                        same_xs.append(x_t)
                    else:
                        p.copy_(x_t.to(dtype=p.dtype))
            if same_ps:
                torch._foreach_copy_(same_ps, same_xs)
            group["train_mode"] = False

    @torch.no_grad()
    def train(self) -> None:
        """Restore interpolated iterate `y_t = (1 - beta1) * z_t + beta1 * x_t` for training."""
        for group in self.param_groups:
            if group.get("train_mode", True):
                continue
            beta1 = float(group["betas"][0])
            buckets: dict[
                tuple[torch.device, torch.dtype, bool],
                tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
            ] = {}
            for p in group["params"]:
                st = self.state.get(p)
                if st is not None and "x" in st and "z" in st:
                    x_t, z_t = st["x"], st["z"]
                    bkey = (p.device, x_t.dtype, p.dtype == x_t.dtype)
                    ps_b, xs_b, zs_b = buckets.setdefault(bkey, ([], [], []))
                    ps_b.append(p)
                    xs_b.append(x_t)
                    zs_b.append(z_t)
            for (_, _, same_dt), (ps_b, xs_b, zs_b) in buckets.items():
                one_m_b1 = 1.0 - beta1
                ys_b = [one_m_b1 * z_t + beta1 * x_t for z_t, x_t in zip(zs_b, xs_b, strict=True)]
                if same_dt:
                    torch._foreach_copy_(ps_b, ys_b)
                else:
                    for p, y_t in zip(ps_b, ys_b, strict=True):
                        p.copy_(y_t.to(dtype=p.dtype))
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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Vectorized 0-sync Schedule-Free step/weight_sum update with native `found_inf` gate."""
        n_p = len(step_ts)
        if found_inf is not None:
            valid_b: torch.Tensor | None = (~found_inf).to(device=device, dtype=torch.bool)
            gate_i64 = valid_b.to(dtype=torch.int64)
            gate_f64 = valid_b.to(dtype=torch.float64)
            torch._foreach_add_(step_ts, [gate_i64] * n_p)
        else:
            valid_b = None
            gate_f64 = None
            torch._foreach_add_(step_ts, 1)

        steps_f64 = torch.stack(step_ts).to(dtype=torch.float64)
        eff_steps = steps_f64.clamp_min(1.0)
        if warmup_steps > 0:
            sched_vec = (eff_steps / float(warmup_steps)).clamp(max=1.0)
        else:
            sched_vec = torch.ones_like(eff_steps)

        lr_vec = sched_vec * float(lr)
        if isinstance(lr_mult_t, torch.Tensor):
            lr_vec = lr_vec * lr_mult_t.detach().to(device=device, dtype=torch.float64).reshape(())
        # During WSD warmdown (`polyak_lr = base_lr > lr`), keep Polyak averaging weights at
        # `base_lr^r_pow` so decaying LR by 20x does NOT freeze `x_t` by 400x!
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
        return lr_vec, ckp1_vec, eff_steps, valid_b

    @torch.no_grad()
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
        use_bf16_ns = bool(group["use_bf16_ns"])

        buckets: dict[
            tuple[torch.device, torch.dtype, bool],
            tuple[
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor] | None,
            ],
        ] = {}

        for p in group["params"]:
            if p.grad is None:
                continue
            calc_dt = _calc_dtype(p.dtype)
            grad = p.grad.detach()
            if grad.dtype != calc_dt:
                grad = grad.to(dtype=calc_dt)
            y = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)

            st = self.state[p]
            if "z" not in st:
                st["z"] = y.clone()
                st["x"] = y.clone()
                if muon_mom > 0.0:
                    st["momentum_buffer"] = torch.zeros_like(y)
            elif muon_mom > 0.0 and "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(y)
            step_t, wsum_t = self._ensure_tensor_counters(st, device=p.device)

            bkey = (p.device, calc_dt, p.dtype == calc_dt)
            if bkey not in buckets:
                buckets[bkey] = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [] if muon_mom > 0.0 else None,
                )
            ps_b, gs_b, ys_b, xs_b, zs_b, step_ts, wsum_ts, moms_b = buckets[bkey]
            ps_b.append(p)
            gs_b.append(grad)
            ys_b.append(y)
            xs_b.append(st["x"])
            zs_b.append(st["z"])
            step_ts.append(step_t)
            wsum_ts.append(wsum_t)
            if moms_b is not None:
                moms_b.append(st["momentum_buffer"])

        for (dev, calc_dt, same_dt), (
            ps_b,
            gs_b,
            ys_b,
            xs_b,
            zs_b,
            step_ts,
            wsum_ts,
            moms_b,
        ) in buckets.items():
            with _autocast_disabled(dev):
                raw_plr = group.get("polyak_lr")
                raw_lr_m = group.get("_wd_lr_mult_t")
                raw_wd_m = group.get("_wd_wd_mult_t")
                lr_vec, ckp1_vec, _eff_steps, valid_b = self._compute_schedule_tensors(
                    step_ts,
                    wsum_ts,
                    lr=lr,
                    warmup_steps=warmup_steps,
                    r_pow=r_pow,
                    device=dev,
                    found_inf=found_inf,
                    polyak_lr=float(raw_plr) if raw_plr is not None else None,
                    lr_mult_t=raw_lr_m if isinstance(raw_lr_m, torch.Tensor) else None,
                )

                # #2745 P1-2: Zero-sync per-tensor finiteness guard even when `valid_b is None`
                # so a single transient NaN/Inf gradient NEVER poisons `momentum_buffer` or
                # freezes primal weights across subsequent healthy steps!
                zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                g_fins = [
                    (valid_b & torch.isfinite(g).all())
                    if valid_b is not None
                    else torch.isfinite(g).all()
                    for g in gs_b
                ]
                gs_b = [torch.where(gf, g, zero_s) for gf, g in zip(g_fins, gs_b, strict=True)]

                if moms_b is not None:
                    m_new = list(torch._foreach_mul(moms_b, muon_mom))
                    torch._foreach_add_(m_new, gs_b, alpha=1.0 - muon_mom)
                    for m_t, mn_t, gf in zip(moms_b, m_new, g_fins, strict=True):
                        m_t.copy_(torch.where(gf & torch.isfinite(mn_t), mn_t, m_t))
                    if self._nesterov_muon:
                        g_for_ns = [
                            torch.where(gf, muon_mom * m_t + (1.0 - muon_mom) * g_t, zero_s)
                            for gf, m_t, g_t in zip(g_fins, moms_b, gs_b, strict=True)
                        ]
                    else:
                        g_for_ns = [
                            torch.where(gf, m_t, zero_s)
                            for gf, m_t in zip(g_fins, moms_b, strict=True)
                        ]
                else:
                    g_for_ns = gs_b

                # Group by matrix shape (rows, cols) for batched `torch.bmm` NS-5 orthogonalization
                shape_groups: dict[tuple[int, int], list[int]] = {}
                for idx, g_mat in enumerate(g_for_ns):
                    rc = (int(g_mat.shape[-2]), int(g_mat.shape[-1]))
                    shape_groups.setdefault(rc, []).append(idx)

                orth_scaled: list[torch.Tensor | None] = [None] * len(ps_b)
                for (rows, cols), idxs in shape_groups.items():
                    scale = (
                        0.2 * math.sqrt(float(max(rows, cols)))
                        if rms_match
                        else math.sqrt(max(1.0, float(rows) / float(cols)))
                    )
                    if len(idxs) == 1 and g_for_ns[idxs[0]].ndim == 2:
                        i0 = idxs[0]
                        u_orth = zeropower_via_newtonschulz5(
                            g_for_ns[i0],
                            steps=ns_steps,
                            use_bf16=use_bf16_ns,
                            use_polar_express=self._use_polar_express,
                        )
                        orth_scaled[i0] = u_orth * scale
                    else:
                        slices: list[torch.Tensor] = []
                        counts: list[int] = []
                        for idx in idxs:
                            t = g_for_ns[idx]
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
                        split_outs = (
                            [batched_out]
                            if len(counts) == 1
                            else list(torch.split(batched_out, counts, dim=0))
                        )
                        for idx, chunk in zip(idxs, split_outs, strict=True):
                            u_m = chunk.squeeze(0) if g_for_ns[idx].ndim == 2 else chunk
                            orth_scaled[idx] = u_m * scale

                upds = [u for u in orth_scaled if u is not None]
                if wd != 0.0:
                    if isinstance(raw_wd_m, torch.Tensor):
                        wd_eff_t = raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(
                            ()
                        ) * float(wd)
                        if cautious_wd:
                            # P1-3 (Chen et al., arXiv:2510.12402): mask CWD against orthogonalized
                            # Muon update `u_t` (`upds`), NOT raw gradient `g_t` (`gs_b`).
                            masks = [
                                cautious_weight_decay_mask(u, y)
                                for u, y in zip(upds, ys_b, strict=True)
                            ]
                            decays = torch._foreach_mul(torch._foreach_mul(ys_b, masks), wd_eff_t)
                            torch._foreach_add_(upds, decays)
                        else:
                            torch._foreach_add_(upds, torch._foreach_mul(ys_b, wd_eff_t))
                    elif cautious_wd:
                        masks = [
                            cautious_weight_decay_mask(u, y)
                            for u, y in zip(upds, ys_b, strict=True)
                        ]
                        decays = torch._foreach_mul(ys_b, masks)
                        torch._foreach_add_(upds, decays, alpha=wd)
                    else:
                        torch._foreach_add_(upds, ys_b, alpha=wd)

                # Schedule-Free Polyak-Ruppert primal averaging (x_t, z_t, y_t) via overflow-safe
                # convex combinations + `torch.where` (NEVER `lerp_(x, z, 0)` which computes
                # `0 * (z - x) = 0 * (-Inf) = NaN` at `x=+2e38, z=-2e38`!).
                neg_lr_ts = list((-lr_vec).to(dtype=calc_dt).unbind(0))
                ckp1_ts = list(ckp1_vec.to(dtype=calc_dt).unbind(0))
                scaled_upds = torch._foreach_mul(upds, neg_lr_ts)
                for z_t, su_t, gf in zip(zs_b, scaled_upds, g_fins, strict=True):
                    z_cand = z_t + su_t
                    z_t.copy_(torch.where(gf & torch.isfinite(z_cand), z_cand, z_t))
                for x_t, z_t, c_t, gf in zip(xs_b, zs_b, ckp1_ts, g_fins, strict=True):
                    x_cand = (1.0 - c_t) * x_t + c_t * z_t
                    x_t.copy_(torch.where(gf & torch.isfinite(x_cand), x_cand, x_t))
                one_m_b1 = 1.0 - beta1
                y_nexts = [
                    one_m_b1 * z_t + beta1 * x_t for z_t, x_t in zip(zs_b, xs_b, strict=True)
                ]

                if same_dt:
                    for p, y_next, gf in zip(ps_b, y_nexts, g_fins, strict=True):
                        p.copy_(torch.where(gf & torch.isfinite(y_next), y_next, p))
                else:
                    for p, y_next, gf in zip(ps_b, y_nexts, g_fins, strict=True):
                        yn_p = y_next.to(dtype=p.dtype)
                        p.copy_(torch.where(gf & torch.isfinite(yn_p), yn_p, p))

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
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
                list[torch.Tensor],
            ],
        ] = {}

        for p in group["params"]:
            if p.grad is None:
                continue
            calc_dt = _calc_dtype(p.dtype)
            grad = p.grad.detach()
            if grad.dtype != calc_dt:
                grad = grad.to(dtype=calc_dt)
            y = p.detach() if p.dtype == calc_dt else p.detach().to(dtype=calc_dt)

            st = self.state[p]
            if "z" not in st:
                st["z"] = y.clone()
                st["x"] = y.clone()
                st["exp_avg_sq"] = torch.zeros_like(y)
            step_t, wsum_t = self._ensure_tensor_counters(st, device=p.device)

            bkey = (p.device, calc_dt, p.dtype == calc_dt)
            ps_b, gs_b, ys_b, xs_b, zs_b, vs_b, step_ts, wsum_ts = sf_buckets.setdefault(
                bkey, ([], [], [], [], [], [], [], [])
            )
            ps_b.append(p)
            gs_b.append(grad)
            ys_b.append(y)
            xs_b.append(st["x"])
            zs_b.append(st["z"])
            vs_b.append(st["exp_avg_sq"])
            step_ts.append(step_t)
            wsum_ts.append(wsum_t)

        log_b2 = math.log(beta2) if beta2 > 0.0 else None

        for (dev, calc_dt, same_dt), (
            ps_b,
            gs_b,
            ys_b,
            xs_b,
            zs_b,
            vs_b,
            step_ts,
            wsum_ts,
        ) in sf_buckets.items():
            with _autocast_disabled(dev):
                raw_plr = group.get("polyak_lr")
                raw_lr_m = group.get("_wd_lr_mult_t")
                raw_wd_m = group.get("_wd_wd_mult_t")
                lr_vec, ckp1_vec, eff_steps, valid_b = self._compute_schedule_tensors(
                    step_ts,
                    wsum_ts,
                    lr=lr,
                    warmup_steps=warmup_steps,
                    r_pow=r_pow,
                    device=dev,
                    found_inf=found_inf,
                    polyak_lr=float(raw_plr) if raw_plr is not None else None,
                    lr_mult_t=raw_lr_m if isinstance(raw_lr_m, torch.Tensor) else None,
                )

                zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                g_fins = [
                    (valid_b & torch.isfinite(g).all())
                    if valid_b is not None
                    else torch.isfinite(g).all()
                    for g in gs_b
                ]
                gs_b = [torch.where(gf, g, zero_s) for gf, g in zip(g_fins, gs_b, strict=True)]

                if log_b2 is not None:
                    b2_pow = torch.exp(eff_steps * log_b2)
                    bc2_vec = torch.sqrt((1.0 - b2_pow).clamp_min(1e-30))
                else:
                    bc2_vec = torch.ones_like(eff_steps)

                v_new = list(torch._foreach_mul(vs_b, beta2))
                torch._foreach_addcmul_(v_new, gs_b, gs_b, value=1.0 - beta2)
                for v_t, vn_t, gf in zip(vs_b, v_new, g_fins, strict=True):
                    v_t.copy_(torch.where(gf & torch.isfinite(vn_t), vn_t, v_t))

                bc2_ts = list(bc2_vec.to(dtype=calc_dt).unbind(0))
                denoms = torch._foreach_sqrt(vs_b)
                torch._foreach_div_(denoms, bc2_ts)
                torch._foreach_add_(denoms, eps)
                upds = torch._foreach_div(gs_b, denoms)
                if wd != 0.0:
                    if isinstance(raw_wd_m, torch.Tensor):
                        wd_eff_t = raw_wd_m.detach().to(device=dev, dtype=calc_dt).reshape(
                            ()
                        ) * float(wd)
                        if cautious_wd:
                            # P1-3 (Chen et al., arXiv:2510.12402): mask CWD against orthogonalized
                            # Muon update `u_t` (`upds`), NOT raw gradient `g_t` (`gs_b`).
                            masks = [
                                cautious_weight_decay_mask(u, y)
                                for u, y in zip(upds, ys_b, strict=True)
                            ]
                            decays = torch._foreach_mul(torch._foreach_mul(ys_b, masks), wd_eff_t)
                            torch._foreach_add_(upds, decays)
                        else:
                            torch._foreach_add_(upds, torch._foreach_mul(ys_b, wd_eff_t))
                    elif cautious_wd:
                        masks = [
                            cautious_weight_decay_mask(u, y)
                            for u, y in zip(upds, ys_b, strict=True)
                        ]
                        decays = torch._foreach_mul(ys_b, masks)
                        torch._foreach_add_(upds, decays, alpha=wd)
                    else:
                        torch._foreach_add_(upds, ys_b, alpha=wd)

                neg_lr_ts = list((-lr_vec).to(dtype=calc_dt).unbind(0))
                ckp1_ts = list(ckp1_vec.to(dtype=calc_dt).unbind(0))
                scaled_upds = torch._foreach_mul(upds, neg_lr_ts)
                for z_t, su_t, gf in zip(zs_b, scaled_upds, g_fins, strict=True):
                    z_cand = z_t + su_t
                    z_t.copy_(torch.where(gf & torch.isfinite(z_cand), z_cand, z_t))
                for x_t, z_t, c_t, gf in zip(xs_b, zs_b, ckp1_ts, g_fins, strict=True):
                    x_cand = (1.0 - c_t) * x_t + c_t * z_t
                    x_t.copy_(torch.where(gf & torch.isfinite(x_cand), x_cand, x_t))
                one_m_b1 = 1.0 - beta1
                y_nexts = [
                    one_m_b1 * z_t + beta1 * x_t for z_t, x_t in zip(zs_b, xs_b, strict=True)
                ]

                if same_dt:
                    for p, y_next, gf in zip(ps_b, y_nexts, g_fins, strict=True):
                        p.copy_(torch.where(gf & torch.isfinite(y_next), y_next, p))
                else:
                    for p, y_next, gf in zip(ps_b, y_nexts, g_fins, strict=True):
                        yn_p = y_next.to(dtype=p.dtype)
                        p.copy_(torch.where(gf & torch.isfinite(yn_p), yn_p, p))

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
                self.optimizer.step(found_inf=eff_found_inf)  # type: ignore[call-arg]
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

    supports_native = getattr(optimizer, "_cached_supports_found_inf", None)
    if supports_native is None:
        supports_native = "found_inf" in inspect.signature(optimizer.step).parameters
        with contextlib.suppress(Exception):
            optimizer._cached_supports_found_inf = supports_native  # type: ignore[attr-defined]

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
        optimizer.step(found_inf=eff_found_inf)  # type: ignore[call-arg]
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
