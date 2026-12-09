"""Wave-6 Original Frontier Innovations for ALL 4 Families + 3-Memory Causal MARS-TITAN.

Mathematically grounded, strictly causal, zero-sync, strict IEEE `FP32`-native, `O(N)`
uncapped (`N = 6,000+`) innovations designed directly from empirically measured failure modes:

1. **F1 (`t15b_full_v2`) & 3-Memory Causal `MARS-TITAN` (`M5`/`M7`/`M8`) —
   `StudentTSpectralSurpriseGate`:**
   Redescending Student-t M-estimator test-time memory write gate
   `w_t = 1 / (1 + (||e_t|| / (kappa * tau_{<t} + eps))^2 / nu)` with strictly `< t` causal
   Winsorized RMS EMA scale `tau`. Preserves 100% write strength on moderate high-SNR surprises
   while smoothly suppressing `>5 sigma` fat-tail retail shocks (`CN kurtosis=52`, `US=175`).

2. **F2 (`nb_v2_fhrr_lgn_pi`, 0% extra neuro, pure `U(1)/SO(2)` algebra) —
   `CrossSectionalPhaseDemodulator`:**
   Exact `O(N * D)` complex/real-pair market-carrier phase demodulation
   `z_i <- z_i * conj(mean_j(z_hat_j) / (|mean_j(z_hat_j)| + eps))` with Kuramoto coherence
   gating (`gamma` init `0.0` for exact identity at birth with live step-0 gradients). Removes
   common daily market phase drift before readout to cut turnover and seed variance.

3. **F3 (`v14c_tied_xasset_cf`) — `OrthogonalFactorBasisAdapter` + `EpistemicLoopSimplex`:**
   1-step differentiable Newton-Schulz polar orthogonalization (`O(M^2 * D)`) on induced factor
   prototypes (preventing `lCKA > 0.99` collinear landmark collapse) + zero-sync per-asset
   epistemic-confidence simplex over loop iterates `k = 1..K` outputting exact cross-loop
   epistemic disagreement variance.

4. **F4 (`cog_v2_10tools_soft_k3` + `T11-T14`) — `PrecisionWeightedToolConsensus`:**
   Inverse-variance precision-weighted tool fusion
   `sum_m (w_m / sigma_m^2) h_m / sum_m (w_m / sigma_m^2)` with learned conditional per-tool
   log-variance and exact cross-tool epistemic disagreement variance injected into
   `epistemic_logvar` for Stage-2 & Safe-RL selective abstention.

5. **Transversal Reliability (ALL 4 Families + 3-Memory `MARS-TITAN`) —
   `TailMonotonicRankLoss`:**
   Strictly `O(N)` differentiable strict-`FP32` composite loss combining (a) smooth top/bottom
   tail-weighted rank consistency (upweighting extreme quintiles symmetrically), (b) smooth
   `Q1 < Q2 < Q3 < Q4 < Q5` monotonic quintile-ordering hinge via standard-normal anchors,
   (c) causal heteroscedastic log-variance NLL calibrating `epistemic_logvar` on detached
   standardized squared residuals, and (d) optional rank-normalized temporal churn penalty.

Hard Invariants:
  - Strict IEEE `FP32` native (with full `FP64` `gradcheck` exactness via `_calc_dtype`).
  - Zero host-device syncs (`audit_zero_host_syncs == 0`, zero `.item()`/`.nonzero()`/`.cpu()`).
  - Zero runtime `torch.tensor(...)` allocations.
  - Strict `O(N)` full-universe scaling to `N = 6,000+` (zero `O(N^2)` pairwise allocations).
  - Reversible `.detach()` with double-attach guards and `0.00e+00` restored output parity.
"""

from __future__ import annotations

import math
import types
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Shared Utilities (Strict Zero-Sync, Zero `torch.tensor()`, FP32/FP64 Safe)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Accumulate in FP64 when inputs are FP64 (for `gradcheck`), else strict IEEE FP32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _guard_double_attach(model: nn.Module, key: str) -> dict[str, bool]:
    reg: dict[str, bool] | None = getattr(model, "_wave6_attachments", None)
    if reg is None:
        reg = {}
        model._wave6_attachments = reg  # type: ignore[attr-defined]
    if reg.get(key, False):
        raise RuntimeError(
            f"Wave-6 innovation {key!r} is already attached to {type(model).__name__}; "
            "call handle.detach() before re-attaching."
        )
    reg[key] = True
    return reg


@dataclass
class Wave6AttachmentHandle:
    """Reversible handle returned by every Wave-6 `attach_*` helper."""

    family: str
    component: str
    base_params: int
    extra_params: int
    overhead_pct: float
    _detach_fn: Callable[[], None]
    detached: bool = False

    def detach(self) -> None:
        if not self.detached:
            self._detach_fn()
            self.detached = True


class _Wave6RMSNorm(nn.Module):
    """Lightweight strict-FP32/FP64 RMSNorm with zero host syncs."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda and x.dtype == torch.float32:
            from .blackwell_fp32_kernels_v2 import fused_rmsnorm_fp32

            return fused_rmsnorm_fp32(
                x, self.weight.to(device=x.device, dtype=torch.float32), eps=self.eps
            )
        cd = _calc_dtype(x.dtype)
        xc = x.to(dtype=cd)
        rms_inv = torch.rsqrt((xc * xc).mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight.to(device=x.device, dtype=cd)
        return (xc * rms_inv * w).to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# 1. F1 & 3-Mem MARS-TITAN: StudentTSpectralSurpriseGate
# ---------------------------------------------------------------------------


class StudentTSpectralSurpriseGate(nn.Module):
    """Robust redescending Student-t M-estimator gate for test-time memory writes.

    For matured error `e_t` (shape `[N]` or `[N, D]`):
      - Computes per-asset error norm `r_t = |e_t|` (or RMS norm across last dim if 2-D).
      - Uses strictly `< t` causal EMA scale `tau_prev = ema_tau` (never reads step `t`
        statistics when gating step `t`!).
      - Computes smooth Student-t influence weight:
            `u_t = r_t / (kappa * tau_prev + eps)`
            `w_t = 1 / (1 + u_t^2 / nu) in (0, 1]`
        where `nu = 1 + softplus(raw_nu)` and `kappa = 0.25 + softplus(raw_scale)`.
      - After computing `w_t`, updates `ema_tau` causally using a Winsorized cross-sectional
        RMS scale so extreme shocks cannot poison future `tau` either.
    """

    def __init__(
        self,
        *,
        init_nu: float = 4.0,
        init_scale: float = 1.0,
        init_tau: float = 0.02,
        ema_decay: float = 0.95,
        winsor_mult: float = 4.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if init_nu <= 1.0:
            raise ValueError(f"init_nu must be > 1.0; got {init_nu}")
        if init_tau <= 0.0:
            raise ValueError(f"init_tau must be > 0.0; got {init_tau}")
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1); got {ema_decay}")
        self.init_tau = float(init_tau)
        self.ema_decay = float(ema_decay)
        self.winsor_mult = float(winsor_mult)
        self.eps = float(eps)

        # Invert softplus cleanly in Python float math (zero torch.tensor!)
        nu_sp = math.log(math.expm1(max(float(init_nu) - 1.0, 1e-4)))
        sc_sp = math.log(math.expm1(max(float(init_scale) - 0.25, 1e-4)))
        self.raw_nu = nn.Parameter(torch.full((), nu_sp, dtype=torch.float32))
        self.raw_scale = nn.Parameter(torch.full((), sc_sp, dtype=torch.float32))

        self.register_buffer("ema_tau", torch.full((), float(init_tau), dtype=torch.float32))
        self.register_buffer("ema_steps", torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def reset_causal_state(self) -> None:
        self.ema_tau.fill_(self.init_tau)
        self.ema_steps.zero_()

    def forward(
        self,
        error: Tensor,
        *,
        valid_mask: Tensor | None = None,
        update_ema: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute Student-t influence weights `w_t [N]` strictly causally from `< t` scale."""
        orig_dtype = error.dtype
        device = error.device
        cd = _calc_dtype(orig_dtype)
        n_assets = int(error.shape[0])

        if n_assets == 0:
            empty = torch.zeros((0,), device=device, dtype=orig_dtype)
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            return empty, dict(
                gate_mean=z0,
                gate_min=z0,
                outlier_suppression_frac=z0,
                tau_used=self.ema_tau.to(device=device, dtype=orig_dtype),
                nu_eff=(1.0 + F.softplus(self.raw_nu)).to(device=device, dtype=orig_dtype),
            )

        e_c = error.to(dtype=cd)
        if e_c.ndim >= 2:
            fin_elem = torch.isfinite(e_c)
            e_safe = torch.where(fin_elem, e_c, torch.zeros_like(e_c))
            dim_cnt = fin_elem.to(dtype=cd).reshape(n_assets, -1).sum(dim=-1).clamp_min(1.0)
            r_t = torch.sqrt((e_safe * e_safe).reshape(n_assets, -1).sum(dim=-1) / dim_cnt + 1e-12)
            fin = fin_elem.reshape(n_assets, -1).any(dim=-1)
        else:
            fin = torch.isfinite(e_c)
            r_t = torch.where(fin, e_c.abs(), torch.zeros_like(e_c))

        if valid_mask is not None:
            vm = valid_mask.to(device=device).reshape(n_assets)
            if vm.dtype == torch.bool:
                fin = fin & vm
            else:
                fin = fin & torch.isfinite(vm) & (vm > 0)

        r_clean = torch.where(fin, r_t, torch.zeros_like(r_t))

        # Strictly < t causal scale (read BEFORE any post-step EMA update!)
        tau_prev = self.ema_tau.detach().to(device=device, dtype=cd).clamp_min(self.eps)
        nu = (1.0 + F.softplus(self.raw_nu.to(device=device, dtype=cd))).clamp(1.1, 64.0)
        kappa = (0.25 + F.softplus(self.raw_scale.to(device=device, dtype=cd))).clamp(0.25, 16.0)

        denom = kappa * tau_prev + self.eps
        u_t = r_clean / denom
        w_raw = 1.0 / (1.0 + (u_t * u_t) / nu)
        w_t = torch.where(fin, w_raw, torch.zeros_like(w_raw))

        # Strictly post-gating causal EMA scale update (uses Winsorized RMS of step t for t+1)
        if update_ema:
            with torch.no_grad():
                fin_f = fin.to(dtype=cd)
                n_fin = fin_f.sum()
                has_fin = n_fin > 0.0
                r_win = r_clean.clamp_max(self.winsor_mult * tau_prev)
                rms_t = torch.sqrt(
                    (r_win * r_win * fin_f).sum() / n_fin.clamp_min(1.0) + self.eps * self.eps
                ).clamp(self.eps, 10.0)
                new_tau = self.ema_decay * tau_prev + (1.0 - self.ema_decay) * rms_t
                upd_tau = torch.where(has_fin, new_tau, tau_prev).to(
                    device=self.ema_tau.device, dtype=self.ema_tau.dtype
                )
                self.ema_tau.copy_(upd_tau)
                inc = torch.where(
                    has_fin, torch.ones_like(self.ema_steps), torch.zeros_like(self.ema_steps)
                )
                self.ema_steps.add_(inc)

        fin_f = fin.to(dtype=cd)
        n_fin = fin_f.sum().clamp_min(1.0)
        gate_mean = (w_t * fin_f).sum() / n_fin
        gate_min = torch.where(fin, w_t, torch.ones_like(w_t)).min()
        outlier_frac = ((w_t < 0.5).to(dtype=cd) * fin_f).sum() / n_fin
        return w_t.to(dtype=orig_dtype), dict(
            gate_mean=gate_mean.to(dtype=orig_dtype),
            gate_min=gate_min.to(dtype=orig_dtype),
            outlier_suppression_frac=outlier_frac.to(dtype=orig_dtype),
            tau_used=tau_prev.to(dtype=orig_dtype),
            nu_eff=nu.to(dtype=orig_dtype),
        )


def _unbind_w6_method(owner: nn.Module, bound_or_fn: Any) -> tuple[Any, bool]:
    if getattr(bound_or_fn, "__self__", None) is owner:
        return bound_or_fn.__func__, True
    return bound_or_fn, False


def _w6_f2_phase_demod_pre_hook(mod: nn.Module, inputs: tuple[Any, ...]) -> tuple[Any, ...]:
    if not inputs or not isinstance(inputs[0], Tensor):
        return inputs
    refs = getattr(mod, "_wave6_f2_demod_refs", None)
    if not isinstance(refs, list) or len(refs) < 2:
        return inputs
    demod_m, last_diag_box = refs[0], refs[1]
    depth_box = refs[2] if len(refs) >= 3 and isinstance(refs[2], list) else None
    h_in = inputs[0]
    h_demod, diag = demod_m(h_in)
    if depth_box is None or (depth_box and int(depth_box[0]) > 0):
        last_diag_box.clear()
        last_diag_box.append(diag)
    return (h_demod, *inputs[1:])


def attach_student_t_surprise_gate(
    model: nn.Module,
    *,
    init_nu: float = 4.0,
    init_scale: float = 1.0,
    init_tau: float = 0.02,
    ema_decay: float = 0.95,
) -> Wave6AttachmentHandle:
    """Reversibly attach `StudentTSpectralSurpriseGate` to F1 (`neuromod_memory`) or 3MEM."""
    mem_mod = getattr(model, "memory_bank", None)
    family = "mars_titan_3mem"
    if mem_mod is None or not hasattr(mem_mod, "update"):
        mem_mod = getattr(model, "neuromod_memory", None)
        family = "titans_original"
    if mem_mod is None or not hasattr(mem_mod, "update"):
        raise ValueError(
            f"{type(model).__name__} has neither `memory_bank.update` nor `neuromod_memory.update`"
        )
    reg = _guard_double_attach(model, "student_t_surprise_gate")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(model.parameters())
    gate = StudentTSpectralSurpriseGate(
        init_nu=init_nu,
        init_scale=init_scale,
        init_tau=init_tau,
        ema_decay=ema_decay,
    ).to(device=ref_p.device, dtype=ref_p.dtype)
    model.wave6_surprise_gate = gate  # type: ignore[attr-defined]
    mem_mod._wave6_surprise_gate_ref = [gate]  # type: ignore[attr-defined]

    orig_update = mem_mod.update
    orig_reset_memory = getattr(model, "reset_memory", None)
    orig_upd_fn, orig_upd_bound = _unbind_w6_method(mem_mod, orig_update)
    orig_rm_fn, orig_rm_bound = _unbind_w6_method(model, orig_reset_memory)

    def _wrapped_update(self_mem: nn.Module, *args: Any, **kwargs: Any) -> Any:
        m_err = kwargs.get("matured_error")
        t_hint = kwargs.get("target_hint")
        q_w = kwargs.get("quality_weights")
        w_mask = kwargs.get("write_mask")

        err_src: Tensor | None = m_err if isinstance(m_err, Tensor) else None
        if err_src is None and isinstance(t_hint, Tensor):
            err_src = t_hint

        gate_ref = getattr(self_mem, "_wave6_surprise_gate_ref", None)
        gate_m = gate_ref[0] if isinstance(gate_ref, list) and gate_ref else None
        if gate_m is not None and err_src is not None and int(err_src.shape[0]) > 0:
            w_t, gate_diag = gate_m(err_src, valid_mask=w_mask, update_ema=True)
            new_kw = dict(kwargs)
            # Keep `matured_error` unscaled so 3MEM/F1 crisis shock detectors (e_cur / shock_z)
            # are never blinded during 20-sigma market shocks; modulate ONLY write weights & hints!
            if isinstance(t_hint, Tensor):
                w_h = w_t.to(device=t_hint.device, dtype=t_hint.dtype)
                while w_h.ndim < t_hint.ndim:
                    w_h = w_h.unsqueeze(-1)
                new_kw["target_hint"] = t_hint * w_h
            if isinstance(q_w, Tensor):
                w_q = w_t.to(device=q_w.device, dtype=q_w.dtype)
                if q_w.ndim == 2 and w_q.ndim == 1:
                    w_q = w_q.unsqueeze(-1)
                new_kw["quality_weights"] = q_w * w_q
            else:
                new_kw["quality_weights"] = w_t
            out = (
                orig_upd_fn(self_mem, *args, **new_kw)
                if orig_upd_bound
                else orig_upd_fn(*args, **new_kw)
            )
            if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
                out[1]["wave6_surprise_gate_mean"] = gate_diag["gate_mean"]
                out[1]["wave6_surprise_outlier_frac"] = gate_diag["outlier_suppression_frac"]
            return out
        return (
            orig_upd_fn(self_mem, *args, **kwargs)
            if orig_upd_bound
            else orig_upd_fn(*args, **kwargs)
        )

    mem_mod.update = types.MethodType(_wrapped_update, mem_mod)  # type: ignore[method-assign]

    if callable(orig_reset_memory):

        def _wrapped_reset_memory(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
            gate_m = getattr(self_m, "wave6_surprise_gate", None)
            if gate_m is not None:
                gate_m.reset_causal_state()
            return (
                orig_rm_fn(self_m, *args, **kwargs)
                if orig_rm_bound
                else orig_rm_fn(*args, **kwargs)
            )

        model.reset_memory = types.MethodType(_wrapped_reset_memory, model)  # type: ignore[method-assign]

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        mem_mod.update = orig_update  # type: ignore[method-assign]
        if hasattr(mem_mod, "_wave6_surprise_gate_ref"):
            delattr(mem_mod, "_wave6_surprise_gate_ref")
        if callable(orig_reset_memory):
            model.reset_memory = orig_reset_memory  # type: ignore[method-assign]
        if hasattr(model, "wave6_surprise_gate"):
            delattr(model, "wave6_surprise_gate")
        reg["student_t_surprise_gate"] = False

    return Wave6AttachmentHandle(
        family=family,
        component="student_t_surprise_gate",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ---------------------------------------------------------------------------
# 2. F2 (Pure U(1)/SO(2) Algebra): CrossSectionalPhaseDemodulator
# ---------------------------------------------------------------------------


class CrossSectionalPhaseDemodulator(nn.Module):
    """Exact `O(N * D)` complex/real-pair `U(1)/SO(2)` market-carrier phase demodulator.

    Given hidden representations `h [N, D]` interpreted as `P = D // 2` complex pairs
    `z_{i, p} = x_{i, p} + i y_{i, p}`:
      1. Unit-normalizes each asset's phasor `z_hat_{i, p} = z_{i, p} / sqrt(|z_{i, p}|^2 + eps)`
         so high-norm outlier assets cannot dominate the market phase carrier.
      2. Computes the cross-sectional market carrier `c_p = mean_j(z_hat_{j, p})`, its Kuramoto
         coherence magnitude `R_p = |c_p| in [0, 1]`, and unit carrier `u_p = c_p / (R_p + eps)`.
      3. Applies unitary conjugate demodulation `z_demod_{i, p} = z_{i, p} * conj(u_p)` —
         preserving exact per-pair norm `|z_demod| == |z|` while stripping common daily phase
         rotation across assets!
      4. Residual-blends via `h_out = h + g_res * (h_demod - h)` where
         `g_res = tanh(gamma + coherence_scale * R_p)`, with `gamma` and `coherence_scale`
         initialized to `gamma_init` (default `0.0`) so at birth `h_out == h` identically while
         BOTH `gamma` and `coherence_scale` receive live step-0 gradients!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        gamma_init: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if hidden_dim < 2:
            raise ValueError(f"hidden_dim must be >= 2; got {hidden_dim}")
        self.hidden_dim = int(hidden_dim)
        self.n_pairs = self.hidden_dim // 2
        self.has_odd_tail = (self.hidden_dim % 2) == 1
        self.eps = float(eps)

        self.gamma = nn.Parameter(
            torch.full((self.n_pairs,), float(gamma_init), dtype=torch.float32)
        )
        self.coherence_scale = nn.Parameter(torch.zeros((self.n_pairs,), dtype=torch.float32))

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Demodulate common cross-sectional phase carrier strictly in `O(N * D)`."""
        orig_dtype = h.dtype
        device = h.device
        cd = _calc_dtype(orig_dtype)
        n_assets = int(h.shape[0])

        if n_assets == 0:
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            return torch.zeros_like(h), dict(
                phase_coherence_mean=z0,
                demod_gate_mean=z0,
            )

        hc = h.to(dtype=cd)
        fin_row = torch.isfinite(hc).all(dim=-1)
        if valid_mask is not None:
            vm = valid_mask.to(device=device).reshape(n_assets)
            if vm.dtype == torch.bool:
                fin_row = fin_row & vm
            else:
                fin_row = fin_row & torch.isfinite(vm) & (vm > 0)
        h_clean = torch.where(torch.isfinite(hc), hc, torch.zeros_like(hc))

        d_even = 2 * self.n_pairs
        z_pairs = h_clean[:, :d_even].view(n_assets, self.n_pairs, 2)
        re = z_pairs[:, :, 0]  # [N, P]
        im = z_pairs[:, :, 1]  # [N, P]

        # Unit phasor per asset -> outlier-proof cross-sectional market carrier
        mag_inv = torch.rsqrt(re * re + im * im + self.eps)
        re_hat = re * mag_inv
        im_hat = im * mag_inv

        w_row = fin_row.to(dtype=cd).unsqueeze(-1)  # [N, 1]
        n_valid = w_row.sum(dim=0, keepdim=True)  # [1, 1]
        has_pair_xsec = n_valid > 1.0
        inv_n = 1.0 / n_valid.clamp_min(1.0)

        c_re = (re_hat * w_row).sum(dim=0, keepdim=True) * inv_n  # [1, P]
        c_im = (im_hat * w_row).sum(dim=0, keepdim=True) * inv_n  # [1, P]
        r_sq = c_re * c_re + c_im * c_im
        coherence = torch.sqrt(r_sq + self.eps)  # Kuramoto order parameter R_p in (0, 1]
        eps_u = 1e-16 if cd == torch.float64 else 1e-10
        u_denom = torch.sqrt(r_sq + eps_u)
        u_dir_re = c_re / u_denom
        u_dir_im = c_im / u_denom
        # Smooth unitary fallback to identity carrier (1, 0) as R_p -> 0 (0.0% norm shrinkage!)
        r_w = r_sq / (r_sq + eps_u)
        u_raw_re = r_w * u_dir_re + (1.0 - r_w)
        u_raw_im = r_w * u_dir_im
        u_norm_inv = torch.rsqrt(u_raw_re * u_raw_re + u_raw_im * u_raw_im + eps_u)
        u_re = u_raw_re * u_norm_inv  # [1, P], exact unit SO(2) phasor |u_p| == 1 everywhere
        u_im = u_raw_im * u_norm_inv  # [1, P]

        # Exact unitary conjugate SO(2) demodulation: z * conj(u)
        demod_re = re * u_re + im * u_im
        demod_im = im * u_re - re * u_im

        # Safe incremental residual gate: zero at birth when gamma_init=0, live grad on step 0!
        g_pair = torch.tanh(
            self.gamma.to(device=device, dtype=cd).unsqueeze(0)
            + self.coherence_scale.to(device=device, dtype=cd).unsqueeze(0) * coherence
        )  # [1, P]
        g_eff = torch.where(has_pair_xsec, g_pair, torch.zeros_like(g_pair)) * w_row

        out_re = re + g_eff * (demod_re - re)
        out_im = im + g_eff * (demod_im - im)
        out_even = torch.stack((out_re, out_im), dim=-1).reshape(n_assets, d_even)

        if self.has_odd_tail:
            out_full = torch.cat((out_even, h_clean[:, d_even:]), dim=-1)
        else:
            out_full = out_even

        return out_full.to(dtype=orig_dtype), dict(
            phase_coherence_mean=coherence.mean().to(dtype=orig_dtype),
            demod_gate_mean=g_pair.abs().mean().to(dtype=orig_dtype),
        )


def attach_cross_sectional_phase_demodulator_to_f2(
    model: nn.Module,
    *,
    gamma_init: float = 0.0,
) -> Wave6AttachmentHandle:
    """Reversibly attach `CrossSectionalPhaseDemodulator` pre-readout on F2 (`nb_v2_*`)."""
    head = getattr(model, "head", None)
    if head is None or not isinstance(head, nn.Module):
        raise ValueError(f"{type(model).__name__} has no `head` module for phase demodulation")
    reg = _guard_double_attach(model, "f2_phase_demodulator")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(head.parameters())
    hidden_dim = int(getattr(getattr(model, "config", None), "hidden_dim", 0))
    if hidden_dim <= 0:
        hidden_dim = int(getattr(head, "hidden_dim", 128))

    demod = CrossSectionalPhaseDemodulator(hidden_dim=hidden_dim, gamma_init=gamma_init).to(
        device=ref_p.device, dtype=ref_p.dtype
    )
    model.wave6_phase_demod = demod  # type: ignore[attr-defined]
    last_diag: list[dict[str, Tensor]] = []
    depth_box: list[int] = [0]
    model._wave6_f2_last_diag = last_diag  # type: ignore[attr-defined]
    model._wave6_f2_depth_box = depth_box  # type: ignore[attr-defined]
    head._wave6_f2_demod_refs = [demod, last_diag, depth_box]  # type: ignore[attr-defined]

    hook_handle = head.register_forward_pre_hook(_w6_f2_phase_demod_pre_hook)
    orig_forward = model.forward
    orig_forward_session = getattr(model, "forward_session", None)
    orig_fwd_fn, orig_fwd_bound = _unbind_w6_method(model, orig_forward)
    orig_fs_fn, orig_fs_bound = _unbind_w6_method(model, orig_forward_session)

    def _run_w6_f2(
        self_m: nn.Module,
        fn: Any,
        is_bound: bool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        diag_box = self_m._wave6_f2_last_diag  # type: ignore[attr-defined]
        d_box = self_m._wave6_f2_depth_box  # type: ignore[attr-defined]
        prev_d = int(d_box[0])
        is_outer = prev_d == 0
        d_box[0] = prev_d + 1
        if is_outer:
            diag_box.clear()
        try:
            out = fn(self_m, *args, **kwargs) if is_bound else fn(*args, **kwargs)
            if is_outer and isinstance(out, dict) and diag_box:
                out["wave6_phase_coherence"] = diag_box[-1]["phase_coherence_mean"]
                out["wave6_phase_demod_gate"] = diag_box[-1]["demod_gate_mean"]
            return out
        finally:
            d_box[0] = prev_d
            if is_outer:
                diag_box.clear()

    def _wrapped_forward(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return _run_w6_f2(self_m, orig_fwd_fn, orig_fwd_bound, args, kwargs)

    model.forward = types.MethodType(_wrapped_forward, model)  # type: ignore[method-assign]
    if callable(orig_forward_session):

        def _wrapped_forward_session(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
            return _run_w6_f2(self_m, orig_fs_fn, orig_fs_bound, args, kwargs)

        model.forward_session = types.MethodType(  # type: ignore[method-assign]
            _wrapped_forward_session, model
        )

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        hook_handle.remove()
        if hasattr(head, "_wave6_f2_demod_refs"):
            delattr(head, "_wave6_f2_demod_refs")
        model.forward = orig_forward  # type: ignore[method-assign]
        if callable(orig_forward_session):
            model.forward_session = orig_forward_session  # type: ignore[method-assign]
        if hasattr(model, "wave6_phase_demod"):
            delattr(model, "wave6_phase_demod")
        if hasattr(model, "_wave6_f2_last_diag"):
            delattr(model, "_wave6_f2_last_diag")
        if hasattr(model, "_wave6_f2_depth_box"):
            delattr(model, "_wave6_f2_depth_box")
        reg["f2_phase_demodulator"] = False

    return Wave6AttachmentHandle(
        family="holographic_brain",
        component="f2_phase_demodulator",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ---------------------------------------------------------------------------
# 3. F3: OrthogonalFactorBasisAdapter + EpistemicLoopSimplex
# ---------------------------------------------------------------------------


class OrthogonalFactorBasisAdapter(nn.Module):
    """Differentiable Newton-Schulz polar orthogonalization (`O(M^2 * D)`) for factor queries.

    Prevents collinear collapse (`lCKA > 0.99`) of induced cross-asset landmark prototypes
    `Q [M, D]` (`M <= D`, e.g. `16..32`):
      1. Computes provable Schur spectral upper bound `s = sqrt(||Q||_1 * ||Q||_inf + eps)`
         so `X_0 = Q / s` has all singular values strictly inside `(0, 1]`.
      2. Runs `ns_steps` (default `1`) differentiable Newton-Schulz polar updates:
             `X_{k+1} = 0.5 * X_k @ (3 I - X_k^T X_k)` (written via `M x M` Gram `X_k X_k^T`
             so cost is strictly `O(M^2 * D)`, independent of `N`!).
      3. Rescales `X_s` back to original Frobenius norm `||Q||_F` and blends via learnable
         gate `alpha = sigmoid(raw_alpha)`.
      4. Emits a lightweight Gram orthogonality residual `ortho_loss` on the row-normalized basis.
    """

    def __init__(
        self,
        *,
        ns_steps: int = 1,
        alpha_init: float = 0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if ns_steps < 1 or ns_steps > 5:
            raise ValueError(f"ns_steps must be in [1, 5]; got {ns_steps}")
        self.ns_steps = int(ns_steps)
        self.eps = float(eps)
        a_clamped = min(max(float(alpha_init), 1e-3), 1.0 - 1e-3)
        logit_a = math.log(a_clamped / (1.0 - a_clamped))
        self.raw_alpha = nn.Parameter(torch.full((), logit_a, dtype=torch.float32))

    def forward(self, prototypes: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        """Orthogonalize factor prototype matrix `Q [M, D]` in `O(M^2 * D)`."""
        orig_dtype = prototypes.dtype
        device = prototypes.device
        cd = _calc_dtype(orig_dtype)

        if prototypes.ndim != 2 or int(prototypes.shape[0]) < 2:
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            return prototypes, dict(ortho_reg_loss=z0, offdiag_gram_mean=z0, alpha_eff=z0)

        m_rows, d_cols = int(prototypes.shape[0]), int(prototypes.shape[1])
        q_c = prototypes.to(dtype=cd)
        q_c = torch.where(torch.isfinite(q_c), q_c, torch.zeros_like(q_c))

        q_frob = torch.sqrt((q_c * q_c).sum() + self.eps)
        # Schur's exact upper bound on sigma_max(Q): sqrt(||Q||_1 * ||Q||_inf) >= sigma_max(Q)
        norm_1 = q_c.abs().sum(dim=0).max()
        norm_inf = q_c.abs().sum(dim=1).max()
        s_bound = torch.sqrt(norm_1 * norm_inf + self.eps)
        x = q_c / s_bound

        if m_rows <= d_cols:
            eye_m = torch.eye(m_rows, device=device, dtype=cd)
            for _ in range(self.ns_steps):
                gram_mm = x @ x.T  # [M, M]
                x = 0.5 * ((3.0 * eye_m - gram_mm) @ x)
        else:
            eye_d = torch.eye(d_cols, device=device, dtype=cd)
            for _ in range(self.ns_steps):
                gram_dd = x.T @ x  # [D, D]
                x = 0.5 * (x @ (3.0 * eye_d - gram_dd))

        x_frob = torch.sqrt((x * x).sum() + self.eps)
        q_ortho = x * (q_frob / x_frob)

        alpha = torch.sigmoid(self.raw_alpha.to(device=device, dtype=cd))
        q_eff = (1.0 - alpha) * q_c + alpha * q_ortho

        # Off-diagonal row-cosine Gram diagnostic & regularization loss (O(M^2 * D))
        row_inv = torch.rsqrt((q_eff * q_eff).sum(dim=-1, keepdim=True) + self.eps)
        q_unit = q_eff * row_inv
        gram_u = q_unit @ q_unit.T
        eye_m = torch.eye(m_rows, device=device, dtype=cd)
        off_mask = 1.0 - eye_m
        off_denom = max(float(m_rows * (m_rows - 1)), 1.0)
        ortho_reg = ((gram_u - eye_m) * (gram_u - eye_m) * off_mask).sum() / off_denom
        off_abs = (gram_u.abs() * off_mask).sum() / off_denom

        return q_eff.to(dtype=orig_dtype), dict(
            ortho_reg_loss=ortho_reg.to(dtype=orig_dtype),
            offdiag_gram_mean=off_abs.to(dtype=orig_dtype),
            alpha_eff=alpha.to(dtype=orig_dtype),
        )


class EpistemicLoopSimplex(nn.Module):
    """Zero-sync per-asset epistemic-confidence simplex across recursive loop iterates `k=1..K`.

    Low-SNR / high-uncertainty assets weight shallow loop iterates smoothly while high-SNR
    multimodal assets place mass on deeper refinements. Also computes exact cross-loop
    epistemic disagreement variance `Var_pi(alpha_k)` for downstream selective abstention.
    """

    def __init__(
        self,
        *,
        context_dim: int = 8,
        hidden_mlp: int = 16,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.context_dim = int(context_dim)
        self.eps = float(eps)
        # Per-loop scalar features: [|alpha_k|, |delta_alpha_k|, unc_k, depth_frac_k]
        self.loop_scorer = nn.Sequential(
            nn.Linear(4, int(hidden_mlp)),
            nn.SiLU(),
            nn.Linear(int(hidden_mlp), 1),
        )
        self.ctx_depth_proj = nn.Linear(max(1, self.context_dim), 1)
        # Learnable epistemic depth slope: negative init encourages shallower exit on high unc
        self.epist_depth_slope = nn.Parameter(torch.full((), -0.25, dtype=torch.float32))
        self.epist_logvar_scale = nn.Parameter(torch.full((), 0.25, dtype=torch.float32))
        self.blend_raw_gamma = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        step_outputs: list[dict[str, Tensor]],
        *,
        context: Tensor | None = None,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """Combine loop prediction dicts `[dict_0, ..., dict_{K-1}]` via per-asset simplex."""
        if not step_outputs:
            raise ValueError("step_outputs must be non-empty")

        last = step_outputs[-1]
        alpha_last = last["alpha"]
        orig_dtype = alpha_last.dtype
        device = alpha_last.device
        cd = _calc_dtype(orig_dtype)
        n_assets = int(alpha_last.shape[0])
        k_steps = len(step_outputs)

        if n_assets == 0:
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            empty_w = torch.zeros((0, k_steps), device=device, dtype=orig_dtype)
            return dict(last), dict(
                loop_simplex_weights=empty_w,
                loop_expected_depth=torch.zeros((0,), device=device, dtype=orig_dtype),
                loop_simplex_entropy=z0,
                loop_epistemic_var=torch.zeros((0,), device=device, dtype=orig_dtype),
            )

        alphas_l: list[Tensor] = []
        unc_l: list[Tensor] = []
        for s_out in step_outputs:
            a_k = s_out["alpha"].to(device=device, dtype=cd)
            a_k = torch.where(torch.isfinite(a_k), a_k, torch.zeros_like(a_k))
            if a_k.ndim == 1:
                a_k = a_k.unsqueeze(-1)
            alphas_l.append(a_k)

            u_raw = s_out.get("epistemic_logvar")
            if isinstance(u_raw, Tensor):
                u_k = u_raw.to(device=device, dtype=cd)
                u_k = torch.where(torch.isfinite(u_k), u_k, torch.zeros_like(u_k)).clamp(-6.0, 4.0)
                u_s = u_k.mean(dim=-1) if u_k.ndim >= 2 else u_k
            else:
                v_raw = s_out.get("vol_pred")
                if isinstance(v_raw, Tensor):
                    v_k = v_raw.to(device=device, dtype=cd)
                    v_k = torch.where(torch.isfinite(v_k), v_k, torch.full_like(v_k, 0.02))
                    u_s = (
                        torch.log(v_k.clamp_min(1e-4)).mean(dim=-1)
                        if v_k.ndim >= 2
                        else torch.log(v_k.clamp_min(1e-4))
                    )
                else:
                    u_s = torch.zeros((n_assets,), device=device, dtype=cd)
            unc_l.append(u_s)

        alpha_stack = torch.stack(alphas_l, dim=1)  # [N, K, H]
        unc_stack = torch.stack(unc_l, dim=1)  # [N, K]
        depth_vals = torch.linspace(0.0, 1.0, k_steps, device=device, dtype=cd)  # [K]

        # Step-to-step innovation magnitude |alpha_k - alpha_{k-1}|
        if k_steps > 1:
            zeros_0 = torch.zeros((n_assets, 1, alpha_stack.shape[-1]), device=device, dtype=cd)
            delta_a = torch.cat((zeros_0, (alpha_stack[:, 1:] - alpha_stack[:, :-1]).abs()), dim=1)
        else:
            delta_a = torch.zeros_like(alpha_stack)

        a_mag = alpha_stack.abs().mean(dim=-1)  # [N, K]
        d_mag = delta_a.mean(dim=-1)  # [N, K]
        depth_b = depth_vals.unsqueeze(0).expand(n_assets, k_steps)  # [N, K]
        feat_nk4 = torch.stack((a_mag, d_mag, unc_stack, depth_b), dim=-1)  # [N, K, 4]

        # Run scorer in module dtype -> accumulate logits in cd
        w_dt = self.loop_scorer[0].weight.dtype
        logits = self.loop_scorer(feat_nk4.to(dtype=w_dt)).squeeze(-1).to(dtype=cd)  # [N, K]

        # Epistemic depth tilt: high uncertainty shifts mass smoothly toward shallower depth
        slope = self.epist_depth_slope.to(device=device, dtype=cd)
        logits = logits + slope * unc_stack * depth_b

        if context is not None and int(context.shape[0]) == n_assets and int(context.shape[-1]) > 0:
            ctx_c = context.to(device=device, dtype=w_dt)
            ctx_c = torch.where(torch.isfinite(ctx_c), ctx_c, torch.zeros_like(ctx_c))
            if int(ctx_c.shape[-1]) > self.context_dim:
                ctx_c = ctx_c[:, : self.context_dim]
            elif int(ctx_c.shape[-1]) < self.context_dim:
                pad = torch.zeros(
                    (n_assets, self.context_dim - int(ctx_c.shape[-1])),
                    device=device,
                    dtype=w_dt,
                )
                ctx_c = torch.cat((ctx_c, pad), dim=-1)
            ctx_tilt = self.ctx_depth_proj(ctx_c).to(dtype=cd)  # [N, 1]
            logits = logits + ctx_tilt * depth_b
        else:
            # Ensure ctx_depth_proj participates smoothly with zero shift when ctx is None
            z_ctx = torch.zeros((1, self.context_dim), device=device, dtype=w_dt)
            logits = logits + 0.0 * self.ctx_depth_proj(z_ctx).to(dtype=cd)

        log_pi = F.log_softmax(logits, dim=-1)  # [N, K]
        pi = torch.exp(log_pi)  # [N, K]
        ent = -(pi * log_pi).sum(dim=-1).mean()

        alpha_simp = (pi.unsqueeze(-1) * alpha_stack).sum(dim=1)  # [N, H]
        # Exact cross-loop epistemic disagreement variance Var_pi(alpha_k)
        diff_sq = (alpha_stack - alpha_simp.unsqueeze(1)).pow(2)
        loop_var_nh = (pi.unsqueeze(-1) * diff_sq).sum(dim=1)  # [N, H]
        loop_var_n = loop_var_nh.mean(dim=-1)  # [N]

        # Smooth residual blend between final iterate and simplex (live grad on gamma & simplex)
        gamma_eff = torch.sigmoid(self.blend_raw_gamma.to(device=device, dtype=cd))
        alpha_final = (1.0 - gamma_eff) * alpha_stack[:, -1, :] + gamma_eff * alpha_simp
        if alpha_last.ndim == 1:
            alpha_final = alpha_final.squeeze(-1)

        blended = dict(last)
        blended["alpha"] = alpha_final.to(dtype=orig_dtype)
        if "pred_return" in last and isinstance(last["pred_return"], Tensor):
            blended["pred_return"] = alpha_final.to(dtype=last["pred_return"].dtype)

        # Blend quantiles / vol_pred / epistemic_error if present across all steps
        for q_key in ("quantiles", "q_median", "vol_pred", "epistemic_error"):
            if all(
                isinstance(s.get(q_key), Tensor) and s[q_key].shape == last[q_key].shape
                for s in step_outputs
                if q_key in last and isinstance(last.get(q_key), Tensor)
            ) and isinstance(last.get(q_key), Tensor):
                q_st = torch.stack(
                    [s[q_key].to(device=device, dtype=cd) for s in step_outputs], dim=1
                )
                w_sh = pi
                while w_sh.ndim < q_st.ndim:
                    w_sh = w_sh.unsqueeze(-1)
                q_simp = (w_sh * q_st).sum(dim=1)
                q_fin = (1.0 - gamma_eff) * q_st[:, -1] + gamma_eff * q_simp
                blended[q_key] = q_fin.to(dtype=last[q_key].dtype)

        # Enrich epistemic_logvar AND epistemic_error with cross-loop disagreement
        ep_scale = F.softplus(self.epist_logvar_scale.to(device=device, dtype=cd))
        ep_delta = ep_scale * torch.log1p(loop_var_nh / (self.eps + 1e-5))
        if isinstance(last.get("epistemic_logvar"), Tensor):
            ep_base = last["epistemic_logvar"].to(device=device, dtype=cd)
            if ep_base.ndim == 1:
                ep_new = (ep_base + ep_delta.mean(dim=-1)).clamp(-8.0, 4.0)
            else:
                ep_new = (ep_base + ep_delta[:, : ep_base.shape[-1]]).clamp(-8.0, 4.0)
            blended["epistemic_logvar"] = ep_new.to(dtype=last["epistemic_logvar"].dtype)
        else:
            blended["epistemic_logvar"] = (
                (torch.log(loop_var_nh + 1e-3) + ep_delta).clamp(-8.0, 4.0).to(dtype=orig_dtype)
            )
        if isinstance(blended.get("epistemic_error"), Tensor):
            ee_base = blended["epistemic_error"].to(device=device, dtype=cd)
            ee_shift = (
                ep_delta.mean(dim=-1) if ee_base.ndim == 1 else ep_delta[:, : ee_base.shape[-1]]
            )
            ee_new = (ee_base * torch.exp(0.5 * ee_shift.clamp(-4.0, 4.0))).clamp(1e-5, 2.0)
            blended["epistemic_error"] = ee_new.to(dtype=blended["epistemic_error"].dtype)

        k_idx_vec = torch.arange(1, k_steps + 1, device=device, dtype=cd)
        exp_depth = (pi * k_idx_vec.unsqueeze(0)).sum(dim=-1)
        return blended, dict(
            loop_simplex_weights=pi.to(dtype=orig_dtype),
            loop_expected_depth=exp_depth.to(dtype=orig_dtype),
            loop_simplex_entropy=ent.to(dtype=orig_dtype),
            loop_epistemic_var=loop_var_n.to(dtype=orig_dtype),
        )


class _OrthoLandmarksParametrization(nn.Module):
    """Dynamo-clean `torch.nn.utils.parametrize` wrapper for `OrthogonalFactorBasisAdapter`."""

    def __init__(self, adapter: OrthogonalFactorBasisAdapter) -> None:
        super().__init__()
        self.adapter = adapter
        self._last_ortho_loss: Tensor | None = None
        self._capture_ortho_loss: bool = False

    def forward(self, raw_landmarks: Tensor) -> Tensor:
        q_eff, diag = self.adapter(raw_landmarks)
        if self._capture_ortho_loss:
            self._last_ortho_loss = diag["ortho_reg_loss"]
        return q_eff


def attach_orthogonal_basis_and_loop_simplex_to_f3(
    model: nn.Module,
    *,
    ns_steps: int = 1,
    alpha_init: float = 0.5,
) -> Wave6AttachmentHandle:
    """Reversibly attach `OrthogonalFactorBasisAdapter` + `EpistemicLoopSimplex` onto F3."""
    rc = getattr(model, "recursive_core", None)
    xattn = getattr(rc, "cross_asset_attn", None)
    if rc is None or xattn is None or not hasattr(xattn, "landmarks"):
        raise ValueError(
            f"{type(model).__name__} lacks `recursive_core.cross_asset_attn.landmarks` (need F3)"
        )
    reg = _guard_double_attach(model, "f3_ortho_basis_loop_simplex")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = xattn.landmarks
    ctx_dim = int(
        getattr(rc, "context_dim", getattr(getattr(model, "config", None), "context_dim", 8))
    )

    ortho_adapter = OrthogonalFactorBasisAdapter(ns_steps=ns_steps, alpha_init=alpha_init).to(
        device=ref_p.device, dtype=ref_p.dtype
    )
    loop_simplex = EpistemicLoopSimplex(context_dim=ctx_dim).to(
        device=ref_p.device, dtype=ref_p.dtype
    )
    param_wrap = _OrthoLandmarksParametrization(ortho_adapter)
    # Dynamo-clean native PyTorch parametrization (eliminates `_parameters` mutation graph break!)
    torch.nn.utils.parametrize.register_parametrization(xattn, "landmarks", param_wrap)
    model.wave6_f3_ortho_basis = ortho_adapter  # type: ignore[attr-defined]
    model.wave6_f3_loop_simplex = loop_simplex  # type: ignore[attr-defined]
    model._wave6_f3_depth = 0  # type: ignore[attr-defined]

    orig_model_forward = model.forward
    orig_model_fs = getattr(model, "forward_session", None)
    orig_mf_fn, orig_mf_bound = _unbind_w6_method(model, orig_model_forward)
    orig_mfs_fn, orig_mfs_bound = _unbind_w6_method(model, orig_model_fs)

    def _run_w6_f3(
        self_m: nn.Module,
        fn: Any,
        is_bound: bool,
        batch: Mapping[str, Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        prev_d = int(getattr(self_m, "_wave6_f3_depth", 0))
        if prev_d > 0:
            return fn(self_m, batch, *args, **kwargs) if is_bound else fn(batch, *args, **kwargs)
        self_m._wave6_f3_depth = prev_d + 1  # type: ignore[attr-defined]
        xattn_m = self_m.recursive_core.cross_asset_attn  # type: ignore[union-attr]
        p_wrap_m = xattn_m.parametrizations.landmarks[0]  # type: ignore[union-attr]
        ortho_m = self_m.wave6_f3_ortho_basis
        simplex_m = self_m.wave6_f3_loop_simplex
        p_wrap_m._last_ortho_loss = None
        p_wrap_m._capture_ortho_loss = True
        captured_ortho_loss: Tensor | None = None
        try:
            with torch.nn.utils.parametrize.cached():
                out = fn(self_m, batch, *args, **kwargs) if is_bound else fn(batch, *args, **kwargs)
            captured_ortho_loss = p_wrap_m._last_ortho_loss
        finally:
            # Pass-5 [P0-1]: clear `_last_ortho_loss` unconditionally so `copy.deepcopy(model)`
            # never encounters a retained non-leaf tensor on `_OrthoLandmarksParametrization`.
            p_wrap_m._capture_ortho_loss = False
            p_wrap_m._last_ortho_loss = None
            self_m._wave6_f3_depth = prev_d  # type: ignore[attr-defined]

        if isinstance(out, dict):
            if captured_ortho_loss is not None:
                out["wave6_f3_ortho_loss"] = captured_ortho_loss
            else:
                _, o_diag = ortho_m(xattn_m.parametrizations.landmarks.original)  # type: ignore[operator,union-attr]
                out["wave6_f3_ortho_loss"] = o_diag["ortho_reg_loss"]
            loop_outs = out.get("loop_outputs")
            if isinstance(loop_outs, list) and len(loop_outs) >= 1:
                ctx_t = batch.get("high_snr_context", batch.get("context"))
                ctx_arg = ctx_t if isinstance(ctx_t, Tensor) else None
                blended, s_diag = simplex_m(loop_outs, context=ctx_arg)  # type: ignore[operator]
                out["alpha"] = blended["alpha"]
                if "pred_return" in blended:
                    out["pred_return"] = blended["pred_return"]
                for k_b in (
                    "quantiles",
                    "q_median",
                    "vol_pred",
                    "epistemic_logvar",
                    "epistemic_error",
                ):
                    if k_b in blended:
                        out[k_b] = blended[k_b]
                # Propagate blended head outputs into final loop_outputs entry so
                # MMARRSMultiTaskLoss trains all EpistemicLoopSimplex parameters directly!
                last_loop = dict(loop_outs[-1])
                last_loop["alpha"] = blended["alpha"]
                if "pred_return" in blended:
                    last_loop["pred_return"] = blended["pred_return"]
                for k_b in (
                    "quantiles",
                    "q_median",
                    "vol_pred",
                    "epistemic_logvar",
                    "epistemic_error",
                ):
                    if k_b in blended:
                        last_loop[k_b] = blended[k_b]
                out["loop_outputs"] = [*loop_outs[:-1], last_loop]
                out["loop_simplex_weights"] = s_diag["loop_simplex_weights"]
                out["loop_expected_depth"] = s_diag["loop_expected_depth"]
                out["loop_simplex_entropy"] = s_diag["loop_simplex_entropy"]
                out["loop_epistemic_var"] = s_diag["loop_epistemic_var"]
        return out

    def _wrapped_model_forward(
        self_m: nn.Module, batch: Mapping[str, Any], *args: Any, **kwargs: Any
    ) -> Any:
        return _run_w6_f3(self_m, orig_mf_fn, orig_mf_bound, batch, args, kwargs)

    model.forward = types.MethodType(_wrapped_model_forward, model)  # type: ignore[method-assign]
    if callable(orig_model_fs):

        def _wrapped_model_forward_session(
            self_m: nn.Module, batch: Mapping[str, Any], *args: Any, **kwargs: Any
        ) -> Any:
            return _run_w6_f3(self_m, orig_mfs_fn, orig_mfs_bound, batch, args, kwargs)

        model.forward_session = types.MethodType(  # type: ignore[method-assign]
            _wrapped_model_forward_session, model
        )

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        model.forward = orig_model_forward  # type: ignore[method-assign]
        if callable(orig_model_fs):
            model.forward_session = orig_model_fs  # type: ignore[method-assign]
        if torch.nn.utils.parametrize.is_parametrized(xattn, "landmarks"):
            torch.nn.utils.parametrize.remove_parametrizations(
                xattn, "landmarks", leave_parametrized=False
            )
        if hasattr(model, "wave6_f3_ortho_basis"):
            delattr(model, "wave6_f3_ortho_basis")
        if hasattr(model, "wave6_f3_loop_simplex"):
            delattr(model, "wave6_f3_loop_simplex")
        if hasattr(model, "_wave6_f3_depth"):
            delattr(model, "_wave6_f3_depth")
        reg["f3_ortho_basis_loop_simplex"] = False

    return Wave6AttachmentHandle(
        family="mmarrs_titan",
        component="f3_ortho_basis_loop_simplex",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ---------------------------------------------------------------------------
# 4. F4: PrecisionWeightedToolConsensus
# ---------------------------------------------------------------------------


class PrecisionWeightedToolConsensus(nn.Module):
    """Inverse-variance precision-weighted tool consensus + cross-tool epistemic disagreement.

    Given per-tool representations `H [N, M, D]` and router weights `w [N, M]`:
      1. Predicts per-tool conditional log-variance `log_var_{i,m} in [-4, 4]` from
         `RMSNorm(h_{i,m})` + asset context `c_i`, giving precision `tau_{i,m} = exp(-log_var)`.
      2. Forms precision-weighted consensus weights:
             `w_tilde_{i,m} = (w_{i,m} * tau_{i,m}) / (sum_{m'} w_{i,m'} * tau_{i,m'} + eps)`
      3. Computes consensus message `h_bar_i = sum_m w_tilde_{i,m} * h_{i,m}` AND exact
         cross-tool epistemic disagreement variance:
             `v_epist_i = (1 / D) * sum_m w_tilde_{i,m} * ||h_{i,m} - h_bar_i||^2`
      4. Maps `log1p(v_epist_i)` + aleatoric precision floor into an uncheatable
         `epistemic_logvar_delta` ready for Stage-2 & Safe RL selective abstention!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        context_dim: int = 8,
        logvar_bound: float = 4.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.context_dim = max(1, int(context_dim))
        self.logvar_bound = float(logvar_bound)
        self.eps = float(eps)

        self.tool_norm = _Wave6RMSNorm(self.hidden_dim)
        self.var_h_proj = nn.Linear(self.hidden_dim, 1)
        self.var_ctx_proj = nn.Linear(self.context_dim, 1, bias=False)
        nn.init.zeros_(self.var_h_proj.bias)
        self.epist_cal_scale = nn.Parameter(torch.full((), 0.5, dtype=torch.float32))
        self.epist_cal_bias = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.consensus_raw_gamma = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(
        self,
        tool_outputs: Tensor,
        *,
        router_weights: Tensor | None = None,
        context: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Fuse `[N, M, D]` tool outputs via inverse-variance precision weighting."""
        orig_dtype = tool_outputs.dtype
        device = tool_outputs.device
        cd = _calc_dtype(orig_dtype)
        n_assets = int(tool_outputs.shape[0])
        n_tools = int(tool_outputs.shape[1])

        if n_assets == 0 or n_tools == 0:
            z0 = torch.zeros((), device=device, dtype=orig_dtype)
            empty_h = torch.zeros((n_assets, self.hidden_dim), device=device, dtype=orig_dtype)
            empty_w = torch.zeros((n_assets, n_tools), device=device, dtype=orig_dtype)
            empty_v = torch.zeros((n_assets,), device=device, dtype=orig_dtype)
            return empty_h, dict(
                precision_weights=empty_w,
                precision_ratio=torch.ones_like(empty_w),
                tool_logvar=empty_w,
                tool_epistemic_var=empty_v,
                epistemic_logvar_delta=empty_v,
                mean_epistemic_var=z0,
            )

        h_c = torch.where(
            torch.isfinite(tool_outputs), tool_outputs, torch.zeros_like(tool_outputs)
        )
        w_dt = self.var_h_proj.weight.dtype
        h_normed = self.tool_norm(h_c.to(dtype=w_dt))  # [N, M, D]
        raw_lv = self.var_h_proj(h_normed).squeeze(-1).to(dtype=cd)  # [N, M]

        if context is not None and int(context.shape[0]) == n_assets and int(context.shape[-1]) > 0:
            ctx_w = torch.where(torch.isfinite(context), context, torch.zeros_like(context)).to(
                device=device, dtype=w_dt
            )
            if int(ctx_w.shape[-1]) > self.context_dim:
                ctx_w = ctx_w[:, : self.context_dim]
            elif int(ctx_w.shape[-1]) < self.context_dim:
                pad = torch.zeros(
                    (n_assets, self.context_dim - int(ctx_w.shape[-1])),
                    device=device,
                    dtype=w_dt,
                )
                ctx_w = torch.cat((ctx_w, pad), dim=-1)
            raw_lv = raw_lv + self.var_ctx_proj(ctx_w).to(dtype=cd)  # broadcast [N, 1] -> [N, M]
        else:
            z_ctx = torch.zeros((1, self.context_dim), device=device, dtype=w_dt)
            raw_lv = raw_lv + 0.0 * self.var_ctx_proj(z_ctx).to(dtype=cd)

        log_var = self.logvar_bound * torch.tanh(raw_lv / max(self.logvar_bound, 1e-3))
        precision = torch.exp(-log_var)  # [N, M] in [exp(-4), exp(4)]

        if router_weights is not None:
            w_prior = router_weights.to(device=device, dtype=cd)
            w_prior = torch.where(
                torch.isfinite(w_prior), w_prior.clamp_min(0.0), torch.zeros_like(w_prior)
            )
            w_sum = w_prior.sum(dim=-1, keepdim=True)
            unif = torch.full_like(w_prior, 1.0 / float(n_tools))
            w_prior = torch.where(w_sum > self.eps, w_prior / w_sum.clamp_min(self.eps), unif)
        else:
            w_prior = torch.full((n_assets, n_tools), 1.0 / float(n_tools), device=device, dtype=cd)

        prec_num = w_prior * precision  # [N, M]
        prec_den = prec_num.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # [N, 1]
        w_prec = prec_num / prec_den  # [N, M]
        # Algebraic ratio `r = tau / sum(w * tau)` so `sum_m w_m * (r_m * h_m) == h_bar`!
        prec_ratio = precision / prec_den  # [N, M]

        gamma = torch.sigmoid(self.consensus_raw_gamma.to(device=device, dtype=cd))
        eff_ratio = (1.0 - gamma) + gamma * prec_ratio
        w_eff = (1.0 - gamma) * w_prior + gamma * w_prec

        h_cd = h_c.to(dtype=cd)
        h_bar = torch.einsum("nm,nmd->nd", w_eff, h_cd)  # [N, D]

        # Exact cross-tool epistemic disagreement variance: Var_{w_prec}(h_m)
        diff = h_cd - h_bar.unsqueeze(1)  # [N, M, D]
        sq_dist = (diff * diff).mean(dim=-1)  # [N, M]
        v_epist = (w_prec * sq_dist).sum(dim=-1).clamp_min(0.0)  # [N]
        v_aleat = 1.0 / prec_den.squeeze(-1).clamp_min(self.eps)  # [N]

        cal_s = F.softplus(self.epist_cal_scale.to(device=device, dtype=cd))
        cal_b = self.epist_cal_bias.to(device=device, dtype=cd)
        epist_delta = cal_s * torch.log1p(v_epist + 0.1 * v_aleat) + cal_b

        return h_bar.to(dtype=orig_dtype), dict(
            precision_weights=w_prec.to(dtype=orig_dtype),
            precision_ratio=eff_ratio.to(dtype=orig_dtype),
            tool_logvar=log_var.to(dtype=orig_dtype),
            tool_epistemic_var=v_epist.to(dtype=orig_dtype),
            epistemic_logvar_delta=epist_delta.to(dtype=orig_dtype),
            mean_epistemic_var=v_epist.mean().to(dtype=orig_dtype),
        )


def attach_precision_weighted_tool_consensus_to_f4(
    model: nn.Module,
) -> Wave6AttachmentHandle:
    """Reversibly attach `PrecisionWeightedToolConsensus` onto F4 `TitansCognitiveCore`.

    Uses the exact algebraic identity `sum_m w_m * (ratio_m * h_m) == sum_m w_tilde_m * h_m`
    inside `toolbox.forward`, composing orthogonally with `CognitiveToolsV3Expansion` (`T11-T14`),
    `DCA`, and `MultimodalFrontier` with zero edits to `cognitive_core.py`!
    """
    cc = getattr(model, "cognitive_core", None)
    router = getattr(cc, "tool_router", None)
    toolbox = getattr(cc, "toolbox", None)
    if cc is None or router is None or toolbox is None:
        raise ValueError(
            f"{type(model).__name__} has no `cognitive_core.tool_router`/`toolbox` (expected F4)"
        )
    reg = _guard_double_attach(model, "f4_precision_tool_consensus")

    base_params = sum(p.numel() for p in model.parameters())
    ref_p = next(cc.parameters())
    hidden_dim = int(
        getattr(cc, "hidden_dim", getattr(getattr(model, "config", None), "hidden_dim", 128))
    )
    ctx_dim = int(getattr(getattr(model, "config", None), "context_dim", 8))

    consensus = PrecisionWeightedToolConsensus(hidden_dim=hidden_dim, context_dim=ctx_dim).to(
        device=ref_p.device, dtype=ref_p.dtype
    )
    model.wave6_f4_tool_consensus = consensus  # type: ignore[attr-defined]

    orig_router_fwd = router.forward
    orig_toolbox_fwd = toolbox.forward
    orig_model_fwd = model.forward
    orig_model_fs = getattr(model, "forward_session", None)
    orig_rf_fn, orig_rf_bound = _unbind_w6_method(router, orig_router_fwd)
    orig_tf_fn, orig_tf_bound = _unbind_w6_method(toolbox, orig_toolbox_fwd)
    orig_mf_fn, orig_mf_bound = _unbind_w6_method(model, orig_model_fwd)
    orig_mfs_fn, orig_mfs_bound = _unbind_w6_method(model, orig_model_fs)

    w6_f4_ctx: dict[str, Any] = {
        "depth": 0,
        "active_weights": [],
        "step_epist_deltas": [],
        "step_epist_vars": [],
        "step_prec_weights": [],
    }
    model._wave6_f4_ctx = w6_f4_ctx  # type: ignore[attr-defined]
    router._wave6_f4_ctx_ref = [w6_f4_ctx]  # type: ignore[attr-defined]
    toolbox._wave6_f4_refs = [consensus, w6_f4_ctx]  # type: ignore[attr-defined]

    def _wrapped_router_fwd(self_r: nn.Module, *args: Any, **kwargs: Any) -> Any:
        res = orig_rf_fn(self_r, *args, **kwargs) if orig_rf_bound else orig_rf_fn(*args, **kwargs)
        if isinstance(res, tuple) and len(res) >= 1 and isinstance(res[0], Tensor):
            ctx_m = self_r._wave6_f4_ctx_ref[0]  # type: ignore[index]
            ctx_m["active_weights"].clear()
            ctx_m["active_weights"].append(res[0])
        return res

    def _wrapped_toolbox_fwd(self_tb: nn.Module, *args: Any, **kwargs: Any) -> Any:
        res = orig_tf_fn(self_tb, *args, **kwargs) if orig_tf_bound else orig_tf_fn(*args, **kwargs)
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], Tensor):
            tool_outs, aux_d = res
            cons_m, ctx_m = self_tb._wave6_f4_refs  # type: ignore[misc]
            aw = ctx_m["active_weights"]
            w_cur = aw.pop() if aw else None
            aw.clear()
            ctx_cur = kwargs.get("high_snr_context")
            ctx_arg = ctx_cur if isinstance(ctx_cur, Tensor) else None
            _h_bar, c_diag = cons_m(tool_outs, router_weights=w_cur, context=ctx_arg)
            ratio = c_diag["precision_ratio"].to(device=tool_outs.device, dtype=tool_outs.dtype)
            # Scaling tool_outputs by `eff_ratio` makes `einsum("nt,ntd->nd", w, tool_outputs)`
            # compute exact precision-weighted consensus!
            tool_outs_weighted = tool_outs * ratio.unsqueeze(-1)
            if int(ctx_m.get("depth", 0)) > 0:
                ctx_m["step_epist_deltas"].append(c_diag["epistemic_logvar_delta"])
                ctx_m["step_epist_vars"].append(c_diag["tool_epistemic_var"])
                ctx_m["step_prec_weights"].append(c_diag["precision_weights"])
            return tool_outs_weighted, aux_d
        return res

    def _run_w6_f4(
        self_m: nn.Module,
        fn: Any,
        is_bound: bool,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        ctx_m = self_m._wave6_f4_ctx  # type: ignore[attr-defined]
        prev_d = int(ctx_m.get("depth", 0))
        if prev_d > 0:
            return fn(self_m, *args, **kwargs) if is_bound else fn(*args, **kwargs)
        ctx_m["depth"] = prev_d + 1
        ctx_m["active_weights"].clear()
        ctx_m["step_epist_deltas"].clear()
        ctx_m["step_epist_vars"].clear()
        ctx_m["step_prec_weights"].clear()
        cur_deltas: list[Tensor] = []
        cur_vars: list[Tensor] = []
        cur_pw: list[Tensor] = []
        try:
            out = fn(self_m, *args, **kwargs) if is_bound else fn(*args, **kwargs)
            cur_deltas = list(ctx_m["step_epist_deltas"])
            cur_vars = list(ctx_m["step_epist_vars"])
            cur_pw = list(ctx_m["step_prec_weights"])
        finally:
            ctx_m["depth"] = prev_d
            ctx_m["active_weights"].clear()
            ctx_m["step_epist_deltas"].clear()
            ctx_m["step_epist_vars"].clear()
            ctx_m["step_prec_weights"].clear()

        if isinstance(out, dict) and cur_deltas:
            delta_mean = (
                cur_deltas[0]
                if len(cur_deltas) == 1
                else torch.stack(cur_deltas, dim=0).mean(dim=0)
            )
            var_mean = (
                cur_vars[0] if len(cur_vars) == 1 else torch.stack(cur_vars, dim=0).mean(dim=0)
            )
            ep_base = out.get("epistemic_logvar")
            if isinstance(ep_base, Tensor):
                d_b = delta_mean.to(device=ep_base.device, dtype=ep_base.dtype)
                if ep_base.ndim == 2 and d_b.ndim == 1:
                    d_b = d_b.unsqueeze(-1)
                ep_new = (ep_base + d_b).clamp(-8.0, 4.0)
            else:
                ep_new = delta_mean.clamp(-8.0, 4.0)
            out["epistemic_logvar"] = ep_new
            ep_err = out.get("epistemic_error")
            ep_err_new: Tensor | None = None
            if isinstance(ep_err, Tensor):
                d_e = delta_mean.to(device=ep_err.device, dtype=ep_err.dtype)
                if ep_err.ndim == 2 and d_e.ndim == 1:
                    d_e = d_e.unsqueeze(-1)
                ep_err_new = (ep_err * torch.exp(0.5 * d_e.clamp(-4.0, 4.0))).clamp(1e-5, 2.0)
                out["epistemic_error"] = ep_err_new
            loop_outs = out.get("loop_outputs")
            if (
                isinstance(loop_outs, list)
                and len(loop_outs) >= 1
                and isinstance(loop_outs[-1], dict)
            ):
                last_loop = dict(loop_outs[-1])
                last_loop["epistemic_logvar"] = ep_new
                if ep_err_new is not None:
                    last_loop["epistemic_error"] = ep_err_new
                out["loop_outputs"] = [*loop_outs[:-1], last_loop]
            out["tool_epistemic_var"] = var_mean
            out["tool_precision_weights"] = cur_pw[-1]
        return out

    def _wrapped_model_fwd(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
        return _run_w6_f4(self_m, orig_mf_fn, orig_mf_bound, args, kwargs)

    router.forward = types.MethodType(_wrapped_router_fwd, router)  # type: ignore[method-assign]
    toolbox.forward = types.MethodType(_wrapped_toolbox_fwd, toolbox)  # type: ignore[method-assign]
    model.forward = types.MethodType(_wrapped_model_fwd, model)  # type: ignore[method-assign]
    if callable(orig_model_fs):

        def _wrapped_model_fs(self_m: nn.Module, *args: Any, **kwargs: Any) -> Any:
            return _run_w6_f4(self_m, orig_mfs_fn, orig_mfs_bound, args, kwargs)

        model.forward_session = types.MethodType(  # type: ignore[method-assign]
            _wrapped_model_fs, model
        )

    after_params = sum(p.numel() for p in model.parameters())
    extra_params = after_params - base_params

    def _detach() -> None:
        router.forward = orig_router_fwd  # type: ignore[method-assign]
        toolbox.forward = orig_toolbox_fwd  # type: ignore[method-assign]
        model.forward = orig_model_fwd  # type: ignore[method-assign]
        if callable(orig_model_fs):
            model.forward_session = orig_model_fs  # type: ignore[method-assign]
        if hasattr(router, "_wave6_f4_ctx_ref"):
            delattr(router, "_wave6_f4_ctx_ref")
        if hasattr(toolbox, "_wave6_f4_refs"):
            delattr(toolbox, "_wave6_f4_refs")
        if hasattr(model, "_wave6_f4_ctx"):
            delattr(model, "_wave6_f4_ctx")
        if hasattr(model, "wave6_f4_tool_consensus"):
            delattr(model, "wave6_f4_tool_consensus")
        reg["f4_precision_tool_consensus"] = False

    return Wave6AttachmentHandle(
        family="titans_cognitive_core",
        component="f4_precision_tool_consensus",
        base_params=int(base_params),
        extra_params=int(extra_params),
        overhead_pct=100.0 * float(extra_params) / float(max(base_params, 1)),
        _detach_fn=_detach,
    )


# ---------------------------------------------------------------------------
# 5. Transversal Reliability (ALL 4 Families + 3MEM): TailMonotonicRankLoss
# ---------------------------------------------------------------------------


class TailMonotonicRankLoss(nn.Module):
    """Strictly `O(N)` strict-`FP32` composite tail-rank, quintile-monotonicity & NLL loss.

    Combines four zero-sync, `O(N)` differentiable reliability components:
      1. `loss_tail_rank`: Symmetric top/bottom tail-weighted smooth Winsorized rank-correlation
         loss upweighting extreme quintiles (`|z_y| > 0.84`, exact `Phi^{-1}(0.8)` boundary).
      2. `loss_quintile_mono`: Smooth `Q1 < Q2 < Q3 < Q4 < Q5` monotonic ordering hinge using
         soft RBF membership to standard-normal quintile centroids `[-1.28, -0.64, 0, 0.64, 1.28]`.
      3. `loss_epistemic_nll`: Causal Gaussian heteroscedastic NLL calibrating `epistemic_logvar`
         directly on detached standardized squared residuals `(z_p - z_y)^2` so selective
         abstention improves monotonically without distorting alpha ranking!
      4. `loss_churn` (optional): Rank-normalized temporal prediction churn penalty when
         `prev_pred` is provided.
    """

    def __init__(
        self,
        *,
        w_tail_rank: float = 1.0,
        w_quintile_mono: float = 0.25,
        w_epistemic_nll: float = 0.10,
        w_churn: float = 0.0,
        tail_boost: float = 2.0,
        tail_threshold: float = 0.8416,
        tail_temp: float = 0.25,
        quintile_sigma: float = 0.45,
        mono_margin: float = 0.15,
        z_clip: float = 4.0,
        eps: float = 1e-6,
        min_std_gate: float = 0.0,
    ) -> None:
        super().__init__()
        self.w_tail_rank = float(w_tail_rank)
        self.w_quintile_mono = float(w_quintile_mono)
        self.w_epistemic_nll = float(w_epistemic_nll)
        self.w_churn = float(w_churn)
        self.tail_boost = float(tail_boost)
        self.min_std_gate = max(0.0, float(min_std_gate))
        self.tail_threshold = float(tail_threshold)
        self.tail_temp = float(tail_temp)
        self.quintile_sigma = float(quintile_sigma)
        self.mono_margin = float(mono_margin)
        self.z_clip = float(z_clip)
        self.eps = float(eps)

        # Standard-normal quintile centroids (Q1..Q5) built via linspace (zero torch.tensor!)
        # Exact centers: -1.28, -0.64, 0.0, +0.64, +1.28
        self.register_buffer(
            "quintile_anchors", torch.linspace(-1.28, 1.28, 5, dtype=torch.float32)
        )

    def _single_horizon_terms(
        self,
        p: Tensor,
        y: Tensor,
        *,
        epist_lv: Tensor | None,
        valid: Tensor,
        sw: Tensor | None,
        prev_p: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        cd = p.dtype
        v_f = valid.to(dtype=cd)
        if sw is not None:
            s_clean = torch.where(valid & torch.isfinite(sw) & (sw > 0.0), sw, torch.zeros_like(p))
            w_base = s_clean
        else:
            w_base = v_f

        w_sum = w_base.sum()
        has_xsec = (v_f.sum() >= 2.0) & (w_sum > self.eps)
        wn_base = torch.where(has_xsec, w_base / w_sum.clamp_min(self.eps), torch.zeros_like(p))

        # Two-pass centered cross-sectional standardization (zero E[x^2]-E[x]^2 cancellation!)
        p_c = torch.where(valid, p, torch.zeros_like(p))
        y_c = torch.where(valid, y, torch.zeros_like(y))
        mu_p = (wn_base * p_c).sum()
        mu_y = (wn_base * y_c).sum()
        dp = torch.where(valid, p_c - mu_p, torch.zeros_like(p))
        dy = torch.where(valid, y_c - mu_y, torch.zeros_like(y))
        var_p = (wn_base * dp * dp).sum()
        rstd_p = torch.rsqrt(var_p + self.eps)
        rstd_y = torch.rsqrt((wn_base * dy * dy).sum() + self.eps)
        z_p = dp * rstd_p
        z_y = dy * rstd_y

        # Smooth C^inf Winsorization
        c_sq = self.z_clip * self.z_clip
        zp_w = (self.z_clip * z_p) * torch.rsqrt(c_sq + z_p * z_p)
        zy_w = (self.z_clip * z_y) * torch.rsqrt(c_sq + z_y * z_y)

        # (a) Symmetric top/bottom tail-weighted rank consistency (O(N))
        tail_mult = 1.0 + self.tail_boost * torch.sigmoid(
            (z_y.abs() - self.tail_threshold) / max(self.tail_temp, 1e-3)
        )
        w_tail_raw = w_base * tail_mult
        w_tail = torch.where(
            has_xsec, w_tail_raw / w_tail_raw.sum().clamp_min(self.eps), torch.zeros_like(p)
        )
        cov_py = (w_tail * zp_w * zy_w).sum()
        sig_p = torch.sqrt((w_tail * zp_w * zp_w).sum() + self.eps)
        sig_y = torch.sqrt((w_tail * zy_w * zy_w).sum() + self.eps)
        loss_tail = torch.where(has_xsec, 1.0 - cov_py / (sig_p * sig_y), torch.zeros_like(cov_py))
        # FIX-04: Optional detached variance floor gate damping 1/std(alpha) gradient blowup
        if self.min_std_gate > 0.0:
            v_gate = (var_p.detach() / (self.min_std_gate * self.min_std_gate)).clamp(0.0, 1.0)
            loss_tail = loss_tail * v_gate

        # (b) Soft Q1..Q5 monotonic quintile-ordering hinge (strictly O(5*N) = O(N))
        anchors = self.quintile_anchors.to(device=p.device, dtype=cd)  # [5]
        inv_2sig2 = 0.5 / max(self.quintile_sigma * self.quintile_sigma, 1e-4)
        dist_sq = (z_y.unsqueeze(-1) - anchors.unsqueeze(0)).pow(2)  # [N, 5]
        q_mem = F.softmax(-dist_sq * inv_2sig2, dim=-1) * wn_base.unsqueeze(-1)  # [N, 5]
        q_mass = q_mem.sum(dim=0)  # [5]
        q_means = (q_mem * zp_w.unsqueeze(-1)).sum(dim=0) / q_mass.clamp_min(self.eps)  # [5]
        # Pairwise adjacent quintile gaps: q_means[1:] - q_means[:-1] should exceed mono_margin
        gaps = q_means[1:] - q_means[:-1]  # [4]
        pair_active = (q_mass[1:] > 1e-4) & (q_mass[:-1] > 1e-4)
        hinge = F.softplus(self.mono_margin - gaps, beta=4.0).pow(2)
        pa_f = pair_active.to(dtype=cd)
        loss_mono = torch.where(
            has_xsec & (pa_f.sum() > 0.0),
            (hinge * pa_f).sum() / pa_f.sum().clamp_min(1.0),
            torch.zeros_like(loss_tail),
        )

        # (c) Causal log-variance NLL calibration (strictly detached residuals!)
        if epist_lv is not None:
            lv_fin = valid & torch.isfinite(epist_lv)
            lv_c = torch.where(lv_fin, epist_lv, torch.zeros_like(epist_lv)).clamp(-6.0, 4.0)
            resid_sq = (zp_w.detach() - zy_w.detach()).pow(2).clamp(1e-4, 16.0)
            lv_w = torch.where(lv_fin, w_base, torch.zeros_like(w_base))
            lv_ok = has_xsec & (lv_w.sum() > self.eps)
            lv_wn = torch.where(
                lv_ok, lv_w / lv_w.sum().clamp_min(self.eps), torch.zeros_like(lv_w)
            )
            nll_i = 0.5 * (lv_c + resid_sq * torch.exp(-lv_c))
            loss_nll = torch.where(lv_ok, (lv_wn * nll_i).sum(), torch.zeros_like(loss_tail))
        else:
            loss_nll = torch.zeros_like(loss_tail)

        # (d) Optional temporal prediction churn penalty (O(N))
        if prev_p is not None and self.w_churn > 0.0:
            pv_ok = valid & torch.isfinite(prev_p)
            pv_w = torch.where(pv_ok, w_base, torch.zeros_like(w_base))
            has_pv = has_xsec & (pv_w.sum() > self.eps)
            pv_wn = torch.where(
                has_pv, pv_w / pv_w.sum().clamp_min(self.eps), torch.zeros_like(pv_w)
            )
            prev_c = torch.where(pv_ok, prev_p, torch.zeros_like(prev_p))
            mu_prev = (pv_wn * prev_c).sum()
            d_prev = torch.where(pv_ok, prev_c - mu_prev, torch.zeros_like(prev_c))
            z_prev = d_prev * torch.rsqrt((pv_wn * d_prev * d_prev).sum() + self.eps)
            z_prev_w = (self.z_clip * z_prev) * torch.rsqrt(c_sq + z_prev * z_prev)
            loss_ch = torch.where(
                has_pv, (pv_wn * (zp_w - z_prev_w).pow(2)).sum(), torch.zeros_like(loss_tail)
            )
        else:
            loss_ch = torch.zeros_like(loss_tail)

        return loss_tail, loss_mono, loss_nll, loss_ch, q_means, has_xsec.to(dtype=cd)

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        epistemic_logvar: Tensor | None = None,
        valid_mask: Tensor | None = None,
        sample_weight: Tensor | None = None,
        prev_pred: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute `TailMonotonicRankLoss` over `[N]` or `[N, H]` strict-`FP32`/`FP64` tensors."""
        orig_dtype = pred.dtype
        device = pred.device
        cd = _calc_dtype(orig_dtype)
        n_assets = int(pred.shape[0])

        if n_assets == 0:
            z0 = (pred.sum() * 0.0).to(dtype=orig_dtype)
            return dict(
                total=z0,
                loss_tail_rank=z0,
                loss_quintile_mono=z0,
                loss_epistemic_nll=z0,
                loss_churn=z0,
                quintile_pred_means=torch.zeros((5,), device=device, dtype=orig_dtype),
            )

        p2 = pred.to(dtype=cd)
        y2 = target.to(device=device, dtype=cd)
        if p2.ndim == 1:
            p2 = p2.unsqueeze(-1)
        if y2.ndim == 1:
            y2 = y2.unsqueeze(-1)
        h_dim = min(int(p2.shape[1]), int(y2.shape[1]))

        lv2: Tensor | None = None
        if epistemic_logvar is not None:
            lv_t = epistemic_logvar.to(device=device, dtype=cd)
            lv2 = lv_t.unsqueeze(-1).expand(n_assets, h_dim) if lv_t.ndim == 1 else lv_t

        vm2: Tensor | None = None
        if valid_mask is not None:
            vm_t = valid_mask.to(device=device)
            if vm_t.dtype != torch.bool:
                vm_t = torch.isfinite(vm_t) & (vm_t > 0)
            vm2 = vm_t.unsqueeze(-1).expand(n_assets, h_dim) if vm_t.ndim == 1 else vm_t

        sw2: Tensor | None = None
        if sample_weight is not None:
            sw_t = sample_weight.to(device=device, dtype=cd)
            sw2 = sw_t.unsqueeze(-1).expand(n_assets, h_dim) if sw_t.ndim == 1 else sw_t

        pp2: Tensor | None = None
        if prev_pred is not None:
            pp_t = prev_pred.to(device=device, dtype=cd)
            pp2 = pp_t.unsqueeze(-1).expand(n_assets, h_dim) if pp_t.ndim == 1 else pp_t

        lt_list: list[Tensor] = []
        lm_list: list[Tensor] = []
        ln_list: list[Tensor] = []
        lc_list: list[Tensor] = []
        qm_list: list[Tensor] = []
        act_list: list[Tensor] = []

        for h_idx in range(h_dim):
            ph = p2[:, h_idx]
            yh = y2[:, h_idx]
            val_h = torch.isfinite(ph) & torch.isfinite(yh)
            if vm2 is not None:
                val_h = val_h & vm2[:, min(h_idx, int(vm2.shape[1]) - 1)]
            lvh = lv2[:, min(h_idx, int(lv2.shape[1]) - 1)] if lv2 is not None else None
            swh = sw2[:, min(h_idx, int(sw2.shape[1]) - 1)] if sw2 is not None else None
            pph = pp2[:, min(h_idx, int(pp2.shape[1]) - 1)] if pp2 is not None else None

            lt, lm, ln, lc, qm, act = self._single_horizon_terms(
                ph, yh, epist_lv=lvh, valid=val_h, sw=swh, prev_p=pph
            )
            lt_list.append(lt)
            lm_list.append(lm)
            ln_list.append(ln)
            lc_list.append(lc)
            qm_list.append(qm)
            act_list.append(act)

        act_v = torch.stack(act_list)
        denom_h = act_v.sum().clamp_min(1.0)
        l_tail = (torch.stack(lt_list) * act_v).sum() / denom_h
        l_mono = (torch.stack(lm_list) * act_v).sum() / denom_h
        l_nll = (torch.stack(ln_list) * act_v).sum() / denom_h
        l_churn = (torch.stack(lc_list) * act_v).sum() / denom_h
        q_means_out = qm_list[0]

        total = (
            self.w_tail_rank * l_tail
            + self.w_quintile_mono * l_mono
            + self.w_epistemic_nll * l_nll
            + self.w_churn * l_churn
        )
        return dict(
            total=total.to(dtype=orig_dtype),
            loss_tail_rank=l_tail.to(dtype=orig_dtype),
            loss_quintile_mono=l_mono.to(dtype=orig_dtype),
            loss_epistemic_nll=l_nll.to(dtype=orig_dtype),
            loss_churn=l_churn.to(dtype=orig_dtype),
            quintile_pred_means=q_means_out.to(dtype=orig_dtype),
        )


# ---------------------------------------------------------------------------
# Unified Wave-6 Ablation Dispatch Catalog
# ---------------------------------------------------------------------------

WAVE6_INNOVATION_CATALOG: dict[str, dict[str, Any]] = {
    "W6_student_t_surprise": dict(
        target_families=("titans_original", "mars_titan_3mem"),
        description="Student-t redescending M-estimator test-time memory write gate (< t EMA tau)",
    ),
    "W6_f2_phase_demod": dict(
        target_families=("holographic_brain",),
        description="Exact O(N*D) U(1)/SO(2) cross-sectional market-carrier phase demodulator",
    ),
    "W6_f3_ortho_simplex": dict(
        target_families=("mmarrs_titan",),
        description="1-step NS polar factor orthogonalization + per-asset epistemic loop simplex",
    ),
    "W6_f4_precision_consensus": dict(
        target_families=("titans_cognitive_core",),
        description="Inverse-variance precision-weighted tool consensus + epistemic disagreement",
    ),
    "W6_tail_mono_loss": dict(
        target_families=(
            "titans_original",
            "holographic_brain",
            "mmarrs_titan",
            "titans_cognitive_core",
            "mars_titan_3mem",
        ),
        description="O(N) smooth tail-weighted rank + Q1..Q5 monotonicity hinge + epistemic NLL",
    ),
}


def apply_wave6_innovation(
    model: nn.Module,
    innovation_id: str,
    **kwargs: Any,
) -> Wave6AttachmentHandle:
    """Attach any architectural Wave-6 innovation (`W6_*`) cleanly with reversible handle."""
    if innovation_id == "W6_student_t_surprise":
        return attach_student_t_surprise_gate(model, **kwargs)
    if innovation_id == "W6_f2_phase_demod":
        return attach_cross_sectional_phase_demodulator_to_f2(model, **kwargs)
    if innovation_id == "W6_f3_ortho_simplex":
        return attach_orthogonal_basis_and_loop_simplex_to_f3(model, **kwargs)
    if innovation_id == "W6_f4_precision_consensus":
        return attach_precision_weighted_tool_consensus_to_f4(model, **kwargs)
    raise ValueError(
        f"Unknown architectural Wave-6 innovation {innovation_id!r}; "
        f"valid: {sorted(k for k in WAVE6_INNOVATION_CATALOG if k != 'W6_tail_mono_loss')}"
    )


__all__ = [
    "WAVE6_INNOVATION_CATALOG",
    "CrossSectionalPhaseDemodulator",
    "EpistemicLoopSimplex",
    "OrthogonalFactorBasisAdapter",
    "PrecisionWeightedToolConsensus",
    "StudentTSpectralSurpriseGate",
    "TailMonotonicRankLoss",
    "Wave6AttachmentHandle",
    "apply_wave6_innovation",
    "attach_cross_sectional_phase_demodulator_to_f2",
    "attach_orthogonal_basis_and_loop_simplex_to_f3",
    "attach_precision_weighted_tool_consensus_to_f4",
    "attach_student_t_surprise_gate",
]
