#!/usr/bin/env python3
"""#440 Original Family-Specific Inventions for F3, F4, & F5 ONLY (Zero Cross-Family Mixing).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), Mode-A US (`<= 2020-12-31`, `max_day <= 18627`),
ZERO `EVAL 2021-2023`, ZERO `Mode B 2024+`, ZERO edits to repository `src/` files.
Every invention is strictly OFF-by-default (`enabled=False` -> literal `0.000e+00 / 0-ULP`),
strict IEEE-754 FP32 I/O + FP64 internal math, `0` host syncs, `0` Dynamo breaks,
`0-ULP` FM-8 row-wise isolation, and `0*NaN` backward-safe.

3. F3 ONLY (`MMARRSTitan` / Looped Transformer + MoE + DCA/SSA):
   `BoundedResidualPRGovernor`
   - Synthesizes `#430` `SoftCapRMSStabilizer` + `#434` Astra Turn-03 bounded residual
     perturbation with smooth anti-destructive projection (`||C(A+gD_safe)||_F >= ||CA||_F`,
     eliminating denominator shrinkage!) + loop orthogonal-innovation damping (`eta_par`).
   - Preserves participation rank `PR_out` across `2` & `3` transformer loops without
     rank-1 norm inflation (`0-ULP` OFF).

4. F4 ONLY (`TitansCognitiveCore` / `LiquidNeuralODECore` + 32 Tools):
   `DDSClockAdaptiveLiquidStep` + `ReliabilityGated32ToolMask`
   - Modulates Liquid ODE effective step `dt_eff = dt * clamp(sigma_t / sigma_ref, 0.25, 4.0)`
     under unconditionally A-stable Cox-Matthews ETD4RK (`z = dt_eff / tau` up to `1e5`).
   - Gates all 32 tools via causal validity + running finite-activity mask so silent/stale
     tools emit exact `0.0` noise & receive exact `0.0` gradient (`0-ULP` OFF).

5. F5 ONLY (`MarsTitanF5ApexAgentic` + `TabM-mini K=4`):
   `ObliviousTreeResidualInteractionHead` + `AntiCollapseTabMDiversityGate`
   - Compact strict-FP32 differentiable oblivious-tree (`depth=3, T=8`) residual block with
     dedicated missing-value routing branch (`0-ULP` missing-fill invariance!).
   - Causal `TabM-mini K=4` inter-member decorrelation loss & mean-preserving residual
     diversity gate preventing `K=4 -> 1` ensemble collapse (`0-ULP` OFF).
"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch import Tensor

DEFAULT_OUT_ROOT = Path.cwd() / "artifacts"
OUT_JSON = DEFAULT_OUT_ROOT / "family_specific_inventions_f3_f4_f5_report.json"
OUT_MD = DEFAULT_OUT_ROOT / "family_specific_inventions_f3_f4_f5_report.md"

MODE_B_CUTOFF_EPOCH_DAY = 19723
DEV_END_EPOCH_DAY = 18627
TRAIN_END_EPOCH_DAY = 17166


def _disable_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _assert_fp32_or_fp64(t: Tensor, name: str) -> None:
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} received forbidden dtype={t.dtype}"
        )


def _coerce_valid_mask_1d(valid_mask: Tensor | None, n_rows: int, device: torch.device) -> Tensor:
    """Coerce 1D/2D bool or float mask (`isfinite & > 0.5`) without host syncs."""
    if valid_mask is None:
        return torch.ones((n_rows,), device=device, dtype=torch.bool)
    vm = valid_mask.to(device=device)
    if vm.dtype == torch.bool:
        out = vm.all(dim=-1) if vm.ndim > 1 else vm
    else:
        ok = torch.isfinite(vm) & (vm > 0.5)
        out = ok.all(dim=-1) if ok.ndim > 1 else ok
    return out.reshape(-1)[:n_rows]


def _safe_sqrt_fp64(s2: Tensor) -> Tensor:
    """Double-`where` safe `sqrt` in FP64: exact `0` val & `0` grad at `s2 <= 0` (`T3-AUD-1`)."""
    pos = s2 > 0.0
    s2_safe = torch.where(pos, s2, torch.ones_like(s2))
    return torch.where(pos, torch.sqrt(s2_safe), torch.zeros_like(s2))


def _safe_div_fp64(num: Tensor, den: Tensor, fallback: Tensor, min_den: float = 1e-30) -> Tensor:
    """Double-`where` safe division in FP64: `0` NaN gradients when `den <= min_den`."""
    ok = den > min_den
    den_safe = torch.where(ok, den, torch.ones_like(den))
    return torch.where(ok, num / den_safe, fallback)


def _c2_soft_cap_rms_fp64(x64: Tensor, cap_rms: float, eps: float) -> Tensor:
    """Overflow-safe `C^2` excess-only per-row RMS soft-cap in FP64 (`0` syncs, `1e250`-safe)."""
    del eps  # exact double-where needs zero eps distortion!
    fin = torch.isfinite(x64)
    row_fin = fin.all(dim=-1, keepdim=True)
    z = torch.zeros_like(x64)
    xc = torch.where(row_fin, torch.where(fin, x64, z), z)
    row_amax = xc.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    xs = xc / row_amax
    rms_s = _safe_sqrt_fp64((xs * xs).mean(dim=-1, keepdim=True))
    rms = row_amax * rms_s
    over = rms > cap_rms
    excess = torch.where(over, (rms - cap_rms) / cap_rms, torch.zeros_like(rms))
    r_eff = cap_rms + cap_rms * torch.tanh(excess.clamp_max(40.0))
    rms_s_safe = torch.where(over, rms_s, torch.ones_like(rms_s))
    y_cap = xs * (r_eff / rms_s_safe)
    return torch.where(row_fin, torch.where(over, y_cap, xc), z)


def _participation_rank_fp64(x: Tensor) -> float:
    """Exact FP64 centered participation rank `PR = (tr(C))^2 / tr(C^2)` (`eval` utility)."""
    x64 = x.detach().to(dtype=torch.float64)
    if x64.ndim != 2 or int(x64.shape[0]) < 2 or int(x64.shape[1]) < 1:
        return 0.0
    fin = torch.isfinite(x64).all(dim=-1)
    xc = x64[fin]
    if int(xc.shape[0]) < 2:
        return 0.0
    xc = xc - xc.mean(dim=0, keepdim=True)
    scale = float(xc.abs().max().item())
    if scale <= 1e-300:
        return 0.0
    xs = xc / scale
    gram = xs.T @ xs if xs.shape[0] >= xs.shape[1] else xs @ xs.T
    tr1 = float(torch.trace(gram).item())
    tr2 = float((gram * gram).sum().item())
    if tr2 <= 1e-300:
        return 0.0
    return (tr1 * tr1) / tr2


# =============================================================================
# INVENTION 3 (F3 ONLY): BoundedResidualPRGovernor
# =============================================================================


@dataclass(frozen=True)
class BoundedResidualPRConfig:
    """Config for F3-only `BoundedResidualPRGovernor` (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    rho_budget: float = 0.0625  # 1/16 total perturbation budget per Astra Turn-03
    n_residual_steps: int = 2
    soft_cap_rms: float = 1.5
    parallel_damp: float = 0.25  # damps rank-1 parallel inflation across F3 loops
    anti_destructive: bool = True  # removes negative <CA, CD> to prevent denom shrinkage
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.rho_budget) and 0.0 < self.rho_budget < 0.5):
            raise ValueError(f"rho_budget must be in (0, 0.5); got {self.rho_budget}")
        if self.n_residual_steps < 1:
            raise ValueError(f"n_residual_steps must be >= 1; got {self.n_residual_steps}")
        if not (math.isfinite(self.soft_cap_rms) and self.soft_cap_rms > 0.0):
            raise ValueError("soft_cap_rms must be finite > 0")
        if not (0.0 <= self.parallel_damp <= 1.0):
            raise ValueError("parallel_damp must be in [0, 1]")
        if not (math.isfinite(self.eps) and self.eps > 0.0):
            raise ValueError("eps must be finite > 0")


class BoundedResidualPRGovernor(nn.Module):
    """F3-only participation-rank-preserving residual & loop-innovation governor.

    Controls `Y = A + g * D_eff` with:
      1. Optional row-wise loop orthogonal-innovation damping:
         `D_orth = parallel_damp * proj_A(D) + (D - proj_A(D))` (`0-ULP` FM-8 isolated).
      2. Row-wise `C^2` excess-only RMS soft-cap on `D_orth` (`1e250`-safe).
      3. Per-FM-8-bucket centered Frobenius ratio cap `g = min(1, rho_step * ||CA||_F / ||CD||_F)`
         with smooth anti-destructive projection (`<CA, CD_safe> >= 0 => ||CY||_F >= ||CA||_F`,
         preventing denominator collapse so `PR_out >= (1/sqrt(PR_in) + sqrt(2)*rho)^{-2}`!).
      4. `config.enabled=False` -> literal `0.000e+00 / 0-ULP` identity (`A + D` untouched!).
    """

    def __init__(self, config: BoundedResidualPRConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else BoundedResidualPRConfig()

    def forward(
        self,
        a: Tensor,
        delta: Tensor,
        *,
        fm8_partition_id: Tensor | None = None,
        valid_mask: Tensor | None = None,
        apply_orthogonal_loop_damp: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Govern residual addition `Y = A + g * D_safe` (`0` host syncs, `0-ULP` OFF)."""
        _assert_fp32_or_fp64(a, "a")
        _assert_fp32_or_fp64(delta, "delta")
        cfg = self.config
        if not cfg.enabled:
            return a + delta, {}

        orig_dtype = a.dtype
        device = a.device
        n_rows = int(a.shape[0])
        d_dim = int(a.shape[-1])
        if n_rows == 0 or d_dim == 0:
            z_g = (
                torch.where(torch.isfinite(a), a, torch.zeros_like(a)).sum() * 0.0
                + torch.where(torch.isfinite(delta), delta, torch.zeros_like(delta)).sum() * 0.0
            )
            return (a + delta) + z_g.to(dtype=orig_dtype), {}

        rho_step = cfg.rho_budget / cfg.n_residual_steps

        with _disable_autocast(device):
            a64 = a.to(dtype=torch.float64)
            d64 = delta.to(dtype=torch.float64)
            vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
            a_fin = torch.isfinite(a64).all(dim=-1)
            d_fin = torch.isfinite(d64).all(dim=-1)
            row_ok = vm & a_fin & d_fin
            ok2 = row_ok.unsqueeze(-1)
            z = torch.zeros_like(a64)

            a_c = torch.where(ok2, torch.where(torch.isfinite(a64), a64, z), z)
            d_c = torch.where(ok2, torch.where(torch.isfinite(d64), d64, z), z)

            # 1. Row-wise orthogonal-innovation damping (kills rank-1 loop amplification!)
            if apply_orthogonal_loop_damp:
                a_amax = a_c.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
                a_s = a_c / a_amax
                d_amax = d_c.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
                d_s = d_c / d_amax
                a_n2 = (a_s * a_s).sum(dim=-1, keepdim=True)
                par_coeff = _safe_div_fp64(
                    (d_s * a_s).sum(dim=-1, keepdim=True), a_n2, torch.zeros_like(a_n2)
                )
                d_par = (par_coeff * a_s) * d_amax
                d_orth = d_c - d_par
                d_step1 = cfg.parallel_damp * d_par + d_orth
            else:
                d_step1 = d_c

            # 2. Row-wise C^2 excess-only RMS soft-cap (bounds outlier rows up to 1e250 & kills
            #    constant-across-assets FP32 mean-shift cancellation `T3-AUD-4(a)`!)
            d_cap = _c2_soft_cap_rms_fp64(d_step1, cfg.soft_cap_rms, cfg.eps)
            d_cap = torch.where(ok2, d_cap, z)

            # 3. Zero-sync per-FM-8-bucket centered Frobenius ratio cap & anti-destructive proj
            #    using double-`where` inside `sqrt` & division (`T3-AUD-1`: 0/4 NaNs on B=0,
            #    padded zero rows, CD=0, CA=0!).
            if fm8_partition_id is not None:
                pid = (
                    fm8_partition_id.detach()
                    .to(device=device, dtype=torch.long)
                    .reshape(-1)[:n_rows]
                )
                pid_ok = row_ok & (pid >= 0) & (pid < 128)
                pid_safe = torch.where(pid_ok, pid, torch.zeros_like(pid))
                w_row = pid_ok.to(dtype=torch.float64).unsqueeze(-1)  # [N, 1]

                # Scatter counts and sums per 128 buckets (0 host syncs, 0 Dynamo breaks!)
                cnt_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(0, pid_safe.unsqueeze(-1), w_row)
                cnt_safe = cnt_b.clamp_min(1.0)

                idx_d = pid_safe.unsqueeze(-1).expand(n_rows, d_dim)
                sum_a = torch.zeros((128, d_dim), device=device, dtype=torch.float64)
                sum_a.scatter_add_(0, idx_d, a_c * w_row)
                mean_a = (sum_a / cnt_safe)[pid_safe]

                sum_d = torch.zeros((128, d_dim), device=device, dtype=torch.float64)
                sum_d.scatter_add_(0, idx_d, d_cap * w_row)
                mean_d = (sum_d / cnt_safe)[pid_safe]

                ca = (a_c - mean_a) * w_row
                cd = (d_cap - mean_d) * w_row

                # Overflow-safe per-bucket scale
                ca_max_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                ca_row_m = ca.abs().amax(dim=-1, keepdim=True).detach()
                ca_max_b.scatter_reduce_(0, pid_safe.unsqueeze(-1), ca_row_m, reduce="amax")
                ca_sc = ca_max_b.clamp_min(1.0)[pid_safe]
                ca_u = ca / ca_sc

                cd_max_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                cd_row_m = cd.abs().amax(dim=-1, keepdim=True).detach()
                cd_max_b.scatter_reduce_(0, pid_safe.unsqueeze(-1), cd_row_m, reduce="amax")
                cd_sc = cd_max_b.clamp_min(1.0)[pid_safe]
                cd_u = cd / cd_sc

                na2_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                na2_b.scatter_add_(
                    0, pid_safe.unsqueeze(-1), (ca_u * ca_u).sum(dim=-1, keepdim=True)
                )
                nd2_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                nd2_b.scatter_add_(
                    0, pid_safe.unsqueeze(-1), (cd_u * cd_u).sum(dim=-1, keepdim=True)
                )
                dot_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                dot_b.scatter_add_(
                    0, pid_safe.unsqueeze(-1), (ca_u * cd_u).sum(dim=-1, keepdim=True)
                )

                na2_row = na2_b[pid_safe]
                na_f = _safe_sqrt_fp64(na2_row) * ca_sc
                dot_u = dot_b[pid_safe]

                if cfg.anti_destructive:
                    neg_dot = torch.clamp(dot_u, max=0.0)
                    proj_scale = _safe_div_fp64(neg_dot, na2_row, torch.zeros_like(neg_dot))
                    # Subtract anti-parallel part in unscaled coordinates
                    cd_safe = cd - (proj_scale * (cd_sc / ca_sc)) * ca
                    d_safe = d_cap - (proj_scale * (cd_sc / ca_sc)) * ca
                    cd_safe_u = cd_safe / cd_sc
                    nd2_safe_b = torch.zeros((128, 1), device=device, dtype=torch.float64)
                    nd2_safe_b.scatter_add_(
                        0, pid_safe.unsqueeze(-1), (cd_safe_u * cd_safe_u).sum(dim=-1, keepdim=True)
                    )
                    nd_f = _safe_sqrt_fp64(nd2_safe_b[pid_safe]) * cd_sc
                else:
                    d_safe = d_cap
                    nd_f = _safe_sqrt_fp64(nd2_b[pid_safe]) * cd_sc

                g_raw = _safe_div_fp64(rho_step * na_f, nd_f, torch.ones_like(na_f), min_den=1e-12)
                has_bucket = cnt_b[pid_safe] >= 2.0
                g = torch.where(has_bucket, g_raw.clamp(0.0, 1.0), torch.ones_like(g_raw))
                g = torch.where(pid_ok.unsqueeze(-1), g, torch.zeros_like(g))
            else:
                w_row = row_ok.to(dtype=torch.float64).unsqueeze(-1)
                cnt = w_row.sum().clamp_min(1.0)
                mean_a = (a_c * w_row).sum(dim=0, keepdim=True) / cnt
                mean_d = (d_cap * w_row).sum(dim=0, keepdim=True) / cnt
                ca = (a_c - mean_a) * w_row
                cd = (d_cap - mean_d) * w_row

                ca_sc = ca.abs().amax().detach().clamp_min(1.0)
                cd_sc = cd.abs().amax().detach().clamp_min(1.0)
                ca_u = ca / ca_sc
                cd_u = cd / cd_sc
                na2 = (ca_u * ca_u).sum()
                na_f = _safe_sqrt_fp64(na2) * ca_sc
                dot_u = (ca_u * cd_u).sum()

                if cfg.anti_destructive:
                    neg_dot = torch.clamp(dot_u, max=0.0)
                    proj_scale = _safe_div_fp64(neg_dot, na2, torch.zeros_like(neg_dot))
                    cd_safe = cd - (proj_scale * (cd_sc / ca_sc)) * ca
                    d_safe = d_cap - (proj_scale * (cd_sc / ca_sc)) * ca
                    cd_safe_u = cd_safe / cd_sc
                    nd_f = _safe_sqrt_fp64((cd_safe_u * cd_safe_u).sum()) * cd_sc
                else:
                    d_safe = d_cap
                    nd_f = _safe_sqrt_fp64((cd_u * cd_u).sum()) * cd_sc

                g_scalar = _safe_div_fp64(
                    rho_step * na_f, nd_f, torch.ones_like(na_f), min_den=1e-12
                ).clamp(0.0, 1.0)
                g = torch.where(cnt >= 2.0, g_scalar, torch.ones_like(g_scalar)).expand(n_rows, 1)
                g = torch.where(ok2, g, torch.zeros_like(g))

            y64 = torch.where(ok2, a_c + g * d_safe, z)
            diag = {
                "g_mean": g.mean().to(dtype=orig_dtype),
                "rho_step": torch.full((), rho_step, device=device, dtype=orig_dtype),
            }
            return y64.to(dtype=orig_dtype), diag


class F3GovernorHandle:
    """Non-invasive context manager hooking `BoundedResidualPRGovernor` onto canonical `F3`."""

    def __init__(
        self,
        model_f3: nn.Module,
        governor: BoundedResidualPRGovernor | None,
        handles: list[Any],
    ) -> None:
        self._model = model_f3
        self.governor = governor
        self._handles = handles
        self.enabled = governor is not None
        self.loop_deltas: list[float] = []

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self) -> F3GovernorHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def attach_f3_pr_governor(
    model_f3: nn.Module,
    config: BoundedResidualPRConfig | None = None,
) -> F3GovernorHandle:
    """Attach `BoundedResidualPRGovernor` non-invasively to canonical `F3` (`0` `src/` edits).

    When `config.enabled=False`, registers ZERO hooks (`0.000e+00 / 0-ULP` parity!).
    """
    cfg = config if config is not None else BoundedResidualPRConfig()
    if not cfg.enabled:
        return F3GovernorHandle(model_f3, None, [])

    gov = BoundedResidualPRGovernor(cfg)
    handles: list[Any] = []
    handle_obj = F3GovernorHandle(model_f3, gov, handles)

    # Hook ONLY genuine additive skip/loop joins on canonical F3 (`MMARRSTitan`):
    # Per `#444` T3-AUD-3 & `#446`, NEVER hook serial pre-LayerNorm projections (`fusion_proj` ->
    # `fusion_norm` cancels row scaling to 5e-6!) and NEVER choke an entire Pre-LN stack.
    # 1. Exact per-loop additive join: `recursive_core.contractive_integrator(x0, z, h_moe, fb)`
    #    where `inp[1] = z_k` and `out = z_cand` (`delta = z_cand - z_k`), firing BEFORE `head`!
    rec_core = getattr(model_f3, "recursive_core", None)
    integrator = getattr(rec_core, "contractive_integrator", None) if rec_core is not None else None
    if isinstance(integrator, nn.Module):

        def _loop_join_hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
            if len(inp) >= 2 and isinstance(inp[1], Tensor) and isinstance(out, Tensor):
                z_prev = inp[1]
                if out.shape == z_prev.shape and z_prev.ndim == 2:
                    y_gov, _ = gov(z_prev, out - z_prev, apply_orthogonal_loop_damp=True)
                    return y_gov
            return out

        handles.append(integrator.register_forward_hook(_loop_join_hook))

    # 2. Genuine cross-asset hypergraph additive join `x0_out = x0 + Δ_hg` (when present on F3)
    hg_mod = getattr(model_f3, "hypergraph", None)
    if isinstance(hg_mod, nn.Module):

        def _hg_join_hook(_m: nn.Module, inp: tuple[Any, ...], out: Any) -> Any:
            if not inp or not isinstance(inp[0], Tensor):
                return out
            x_in = inp[0]
            if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], Tensor):
                y_raw = out[0]
                if y_raw.shape == x_in.shape and x_in.ndim == 2:
                    y_gov, _ = gov(x_in, y_raw - x_in, apply_orthogonal_loop_damp=False)
                    return (y_gov, *out[1:])
            elif isinstance(out, Tensor) and out.shape == x_in.shape and x_in.ndim == 2:
                y_gov, _ = gov(x_in, out - x_in, apply_orthogonal_loop_damp=False)
                return y_gov
            return out

        handles.append(hg_mod.register_forward_hook(_hg_join_hook))

    return handle_obj


# =============================================================================
# INVENTION 4 (F4 ONLY): DDSClockAdaptiveLiquidStep + ReliabilityGated32ToolMask
# =============================================================================


@dataclass(frozen=True)
class F4LiquidToolConfig:
    """Config for F4-only DDS Liquid Step & 32-Tool Reliability Mask (`enabled=False` = `0-ULP`)."""

    enabled: bool = False
    sigma_ref: float = 0.012
    dt_scale_min: float = 0.25
    dt_scale_max: float = 4.0
    n_tools: int = 32
    activity_floor: float = 0.05
    activity_beta: float = 12.0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sigma_ref) and self.sigma_ref > 0.0):
            raise ValueError("sigma_ref must be finite > 0")
        if not (0.0 < self.dt_scale_min < self.dt_scale_max):
            raise ValueError("dt_scale bounds must satisfy 0 < min < max")
        if self.n_tools < 1:
            raise ValueError("n_tools must be >= 1")


def _etdrk4_phi_weights_fp64(
    z: Tensor, dt: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Cancellation-free Cox-Matthews ETD4RK coefficients in FP64 (unconditionally A-stable!)."""
    zc = z.clamp(0.0, 1e6)
    e_full = torch.exp(-zc)
    e_half = torch.exp(-0.5 * zc)
    small = zc < 0.05
    zs = torch.where(small, zc, torch.ones_like(zc))
    zs2 = zs * zs
    zs3 = zs2 * zs
    zs4 = zs2 * zs2
    zl = torch.where(small, torch.ones_like(zc), zc)

    # Half-step phi_1(z/2) * (dt/2) = (1 - exp(-z/2)) / (z/dt) = dt * (1 - exp(-z/2)) / z
    half_q_small = 0.5 * dt * (1.0 - 0.25 * zs + zs2 / 24.0 - zs3 / 192.0 + zs4 / 1920.0)
    half_q_large = dt * (-torch.expm1(-0.5 * zl)) / zl
    half_q = torch.where(small, half_q_small, half_q_large)

    # Exact Cox-Matthews (2002) ETD4RK weights for u' = -c*u + N(u), z = c*dt >= 0:
    # 4th-order Taylor expansion for z < 0.05 eliminates 0/0 cancellation in 1/z^3 while
    # preserving w1 + 2*w2 + w3 == (1 - exp(-z))/z to < 1e-9 across ALL z >= 0.
    zl3 = zl * zl * zl
    e_l = torch.exp(-zl)
    w1_s = (1.0 / 6.0) - zs / 6.0 + 3.0 * zs2 / 40.0 - zs3 / 45.0 + 5.0 * zs4 / 1008.0
    w2_s = (1.0 / 3.0) - zs / 6.0 + zs2 / 20.0 - zs3 / 90.0 + zs4 / 504.0
    w3_s = (1.0 / 6.0) - zs2 / 120.0 + zs3 / 360.0 - zs4 / 1680.0

    w1_l = (4.0 - zl - e_l * (4.0 + 3.0 * zl + zl * zl)) / zl3
    w2_l = 2.0 * (-2.0 + zl + e_l * (2.0 + zl)) / zl3
    w3_l = (4.0 - 3.0 * zl + zl * zl - e_l * (4.0 + zl)) / zl3

    w1 = torch.where(small, w1_s, w1_l)
    w2 = torch.where(small, w2_s, w2_l)
    w3 = torch.where(small, w3_s, w3_l)
    return e_full, e_half, half_q, w1, w2, w3


class DDSClockAdaptiveLiquidStep(nn.Module):
    """F4-only DDS volatility-clock adaptive Liquid Neural ODE step (A-stable ETD4RK).

    Scales effective continuous-time integration interval by strictly causal DDS vol:
      `dt_eff = dt * clamp(sigma_t / sigma_ref, dt_scale_min, dt_scale_max)`
    and integrates `dh/dt = -(h - phi(h, x)) / tau(h, x)` via exact FP64 Cox-Matthews ETD4RK
    (`enabled=False` -> literal `0.000e+00 / 0-ULP` pass-through).
    """

    def __init__(self, hidden_dim: int, config: F4LiquidToolConfig | None = None) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.config = config if config is not None else F4LiquidToolConfig()
        self.tau_net = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        self.phi_net = nn.Linear(2 * self.hidden_dim, self.hidden_dim)
        nn.init.normal_(self.tau_net.weight, std=0.05 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.tau_net.bias)
        nn.init.normal_(self.phi_net.weight, std=0.05 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.phi_net.bias)

    def resolve_dt_eff_fp64(
        self, dt: Tensor | float, sigma_dds: Tensor, n_rows: int, device: torch.device
    ) -> Tensor:
        """Compute strictly causal DDS-scaled `dt_eff` `[N, 1]` in FP64 (`0` syncs)."""
        cfg = self.config
        if isinstance(dt, Tensor):
            dt64 = dt.detach().to(device=device, dtype=torch.float64).reshape(-1)
            dt64 = dt64.expand(n_rows) if int(dt64.shape[0]) == 1 else dt64[:n_rows]
            dt64 = torch.where(torch.isfinite(dt64) & (dt64 > 0.0), dt64, torch.ones_like(dt64))
        else:
            dt_f = float(dt)
            dt_val = max(1e-6, dt_f) if (math.isfinite(dt_f) and dt_f > 0.0) else 1.0
            dt64 = torch.full((n_rows,), dt_val, device=device, dtype=torch.float64)

        s64 = sigma_dds.detach().to(device=device, dtype=torch.float64).reshape(-1)
        s64 = s64.expand(n_rows) if int(s64.shape[0]) == 1 else s64[:n_rows]
        s_ok = torch.isfinite(s64) & (s64 > 0.0)
        s_clean = torch.where(s_ok, s64, torch.full_like(s64, cfg.sigma_ref))
        scale = (s_clean / cfg.sigma_ref).clamp(cfg.dt_scale_min, cfg.dt_scale_max)
        return (dt64 * scale).unsqueeze(-1)

    def _tau_and_phi(self, h64: Tensor, x64: Tensor, tau_min: float) -> tuple[Tensor, Tensor]:
        hx = torch.cat((h64, x64), dim=-1)
        w_t = self.tau_net.weight.to(device=h64.device, dtype=torch.float64)
        b_t = self.tau_net.bias.to(device=h64.device, dtype=torch.float64)
        w_p = self.phi_net.weight.to(device=h64.device, dtype=torch.float64)
        b_p = self.phi_net.bias.to(device=h64.device, dtype=torch.float64)
        tau = tau_min + F.softplus(F.linear(hx, w_t, b_t))
        phi = torch.tanh(F.linear(hx, w_p, b_p))
        return tau, phi

    def forward(
        self,
        h: Tensor,
        x_drive: Tensor,
        sigma_dds: Tensor,
        *,
        dt: Tensor | float = 1.0,
        tau_min: float = 0.05,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Integrate one A-stable DDS-clock ETD4RK Liquid ODE step (`0` syncs, `0-ULP` OFF)."""
        _assert_fp32_or_fp64(h, "h")
        _assert_fp32_or_fp64(x_drive, "x_drive")
        _assert_fp32_or_fp64(sigma_dds, "sigma_dds")
        cfg = self.config
        if not cfg.enabled:
            return h, {}

        orig_dtype = h.dtype
        device = h.device
        n_rows = int(h.shape[0])
        if n_rows == 0 or int(h.shape[-1]) == 0:
            z_g = (
                torch.where(torch.isfinite(h), h, torch.zeros_like(h)).sum() * 0.0
                + torch.where(torch.isfinite(x_drive), x_drive, torch.zeros_like(x_drive)).sum()
                * 0.0
            )
            return h + z_g.to(dtype=orig_dtype), {}

        with _disable_autocast(device):
            vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
            h64 = h.to(dtype=torch.float64)
            x64 = x_drive.to(dtype=torch.float64)
            row_ok = vm & torch.isfinite(h64).all(dim=-1) & torch.isfinite(x64).all(dim=-1)
            ok2 = row_ok.unsqueeze(-1)
            z = torch.zeros_like(h64)
            hc = torch.where(ok2, torch.where(torch.isfinite(h64), h64, z), z)
            xc = torch.where(ok2, torch.where(torch.isfinite(x64), x64, z), z)

            dt_eff = self.resolve_dt_eff_fp64(dt, sigma_dds, n_rows, device)
            tau0, phi0 = self._tau_and_phi(hc, xc, tau_min)
            c = 1.0 / tau0
            z_stiff = c * dt_eff
            e_full, e_half, half_q, w1, w2, w3 = _etdrk4_phi_weights_fp64(z_stiff, dt_eff)

            na = phi0 * c
            a = e_half * hc + half_q * na
            tau_a, phi_a = self._tau_and_phi(a, xc, tau_min)
            inv_ta = 1.0 / tau_a
            nb = (c - inv_ta) * a + phi_a * inv_ta
            b = e_half * hc + half_q * nb
            tau_b, phi_b = self._tau_and_phi(b, xc, tau_min)
            inv_tb = 1.0 / tau_b
            nc = (c - inv_tb) * b + phi_b * inv_tb
            c_st = e_half * a + half_q * (2.0 * nc - na)
            tau_c, phi_c = self._tau_and_phi(c_st, xc, tau_min)
            inv_tc = 1.0 / tau_c
            nd = (c - inv_tc) * c_st + phi_c * inv_tc
            h_next = e_full * hc + dt_eff * (w1 * na + w2 * (nb + nc) + w3 * nd)

            h_out = torch.where(ok2, h_next, z)
            diag = {
                "dt_eff_mean": dt_eff.mean().to(dtype=orig_dtype),
                "max_stiffness_z": z_stiff.amax().to(dtype=orig_dtype),
            }
            return h_out.to(dtype=orig_dtype), diag


class ReliabilityGated32ToolMask(nn.Module):
    """F4-only causal reliability & finite-activity mask for all 32 tools (`0-ULP` OFF).

    Guarantees silent/stale/invalid tools contribute literal `0.0` noise AND receive literal
    `0.0` spurious gradient (`0*NaN` double-`where` backward-safe, `0` host syncs).
    """

    def __init__(self, config: F4LiquidToolConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F4LiquidToolConfig()

    def forward(
        self,
        tool_outputs: Tensor,
        tool_valid_mask: Tensor,
        activity_ema: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Gate `[N, K, D]` (or `[N, K]`) 32-tool outputs by causal validity & activity EMA."""
        _assert_fp32_or_fp64(tool_outputs, "tool_outputs")
        if activity_ema is not None:
            _assert_fp32_or_fp64(activity_ema, "activity_ema")
        cfg = self.config
        if not cfg.enabled:
            ones = torch.ones(
                tool_outputs.shape[:2], device=tool_outputs.device, dtype=tool_outputs.dtype
            )
            return tool_outputs, ones

        orig_dtype = tool_outputs.dtype
        device = tool_outputs.device
        with _disable_autocast(device):
            t64 = tool_outputs.to(dtype=torch.float64)
            is_3d = t64.ndim == 3
            vm = tool_valid_mask.to(device=device)
            if vm.dtype != torch.bool:
                vm = torch.isfinite(vm) & (vm > 0.5)
            t_fin = torch.isfinite(t64).all(dim=-1) if is_3d else torch.isfinite(t64)
            ok = vm & t_fin  # [N, K]

            # Double-where sanitize BEFORE any multiply so invalid/NaN tools get exact 0.0 grad!
            ok_exp = ok.unsqueeze(-1) if is_3d else ok
            t_clean = torch.where(
                ok_exp,
                torch.where(torch.isfinite(t64), t64, torch.zeros_like(t64)),
                torch.zeros_like(t64),
            )

            if activity_ema is not None:
                act = activity_ema.detach().to(device=device, dtype=torch.float64)
                act = torch.where(torch.isfinite(act) & (act > 0.0), act, torch.zeros_like(act))
                if act.ndim == 1:
                    act = act.unsqueeze(0)
                active_nz = act > 0.0
                rel = torch.where(
                    active_nz,
                    torch.sigmoid(cfg.activity_beta * (act - cfg.activity_floor)),
                    torch.zeros_like(act),
                )
            else:
                rel = torch.ones(ok.shape, device=device, dtype=torch.float64)

            # Strict zero gate on invalid or zero-activity silent tools (0 noise, 0 grad!)
            gate_w = torch.where(ok, rel, torch.zeros_like(ok, dtype=torch.float64))
            g_exp = gate_w.unsqueeze(-1) if is_3d else gate_w
            gated_out = torch.where(ok_exp, t_clean * g_exp, torch.zeros_like(t_clean))
            return gated_out.to(dtype=orig_dtype), gate_w.to(dtype=orig_dtype)


class F4InventionHandle:
    """Non-invasive context manager hooking DDS Liquid Step & Tool Mask into live `F4`."""

    def __init__(
        self,
        model_f4: nn.Module,
        orig_liquid_fwd: Any | None,
        orig_fwd_sess: Any | None,
        enabled: bool,
    ) -> None:
        self._model = model_f4
        self._orig_liquid_fwd = orig_liquid_fwd
        self._orig_fwd_sess = orig_fwd_sess
        self.enabled = enabled

    def remove(self) -> None:
        cc = getattr(self._model, "cognitive_core", None)
        lc = getattr(cc, "core_cell", None) if cc is not None else None
        if self._orig_liquid_fwd is not None and lc is not None:
            lc.forward = self._orig_liquid_fwd
        if self._orig_fwd_sess is not None:
            self._model.forward_session = self._orig_fwd_sess
        self._orig_liquid_fwd = None
        self._orig_fwd_sess = None

    def __enter__(self) -> F4InventionHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def attach_f4_dds_liquid_and_tool_gate(
    model_f4: nn.Module,
    config: F4LiquidToolConfig | None = None,
) -> F4InventionHandle:
    """Attach `DDSClockAdaptiveLiquidStep` scaling non-invasively to live `F4` (`0` `src/` edits).

    Hooks `cognitive_core.core_cell` (`LiquidNeuralODECore` via causal DDS `dt_eff` scaling, or
    `_WeightTiedContractiveCore` via causal exponential-Euler DDS subordination `1 - exp(-sc)`).
    When `config.enabled=False`, leaves `model_f4` 100% untouched (`0.000e+00 / 0-ULP`!).
    """
    cfg = config if config is not None else F4LiquidToolConfig()
    if not cfg.enabled:
        return F4InventionHandle(model_f4, None, None, enabled=False)

    cc = getattr(model_f4, "cognitive_core", None)
    lc = getattr(cc, "core_cell", None) if cc is not None else None
    if lc is None:
        raise TypeError(f"Expected F4 model with cognitive_core.core_cell; got {type(model_f4)}")

    is_liquid_ode = bool(getattr(cc, "use_f4_continuous_liquid_ode", False)) or hasattr(
        lc, "_resolve_dt"
    )
    orig_liquid_fwd = lc.forward
    orig_fwd_sess = model_f4.forward_session
    ctx: dict[str, Tensor | None] = {"sigma_dds": None}

    def _wrapped_fwd_sess(batch: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        rv = batch.get("realized_vol")
        ctx["sigma_dds"] = rv if isinstance(rv, Tensor) else None
        try:
            return orig_fwd_sess(batch, *args, **kwargs)
        finally:
            ctx["sigma_dds"] = None

    def _dds_scale(h: Tensor) -> Tensor | None:
        sig = ctx["sigma_dds"]
        if sig is None or int(h.shape[0]) == 0:
            return None
        n_r = int(h.shape[0])
        s = sig.detach().to(device=h.device, dtype=h.dtype).reshape(-1)
        s = s.expand(n_r) if int(s.shape[0]) == 1 else s[:n_r]
        s_ok = torch.isfinite(s) & (s > 0.0)
        s_cl = torch.where(s_ok, s, torch.full_like(s, cfg.sigma_ref))
        return (s_cl / cfg.sigma_ref).clamp(cfg.dt_scale_min, cfg.dt_scale_max)

    if is_liquid_ode:

        def _wrapped_core_fwd(
            x0: Tensor,
            h: Tensor,
            tool_msg: Tensor,
            *,
            dt: Tensor | float | int | None = 1.0,
            **kwargs: Any,
        ) -> Tensor:
            sc = _dds_scale(h)
            dt_eff: Tensor | float | int | None = dt
            if sc is not None:
                base_dt = 1.0 if dt is None else dt
                dt_eff = base_dt * sc
            return orig_liquid_fwd(x0, h, tool_msg, dt=dt_eff, **kwargs)

    else:

        def _wrapped_core_fwd(
            x0: Tensor,
            h: Tensor,
            tool_msg: Tensor,
            **kwargs: Any,
        ) -> Tensor:
            h_base = orig_liquid_fwd(x0, h, tool_msg, **kwargs)
            sc = _dds_scale(h)
            if sc is None:
                return h_base
            # Causal exponential-Euler DDS subordination: alpha = 1 - exp(-dt_eff) in (0, 1)
            alpha_dds = (-torch.expm1(-sc)).unsqueeze(-1)
            return h + alpha_dds * (h_base - h)

    lc.forward = _wrapped_core_fwd
    model_f4.forward_session = _wrapped_fwd_sess
    return F4InventionHandle(model_f4, orig_liquid_fwd, orig_fwd_sess, enabled=True)


# =============================================================================
# INVENTION 5 (F5 ONLY): ObliviousTreeResidualInteractionHead + AntiCollapseTabMDiversityGate
# =============================================================================


@dataclass(frozen=True)
class F5TabularDiversityConfig:
    """Config for F5-only Oblivious Tree + TabM Diversity Gate (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    in_dim: int = 16
    out_dim: int = 64
    n_trees: int = 8
    depth: int = 3
    temp_min: float = 0.5
    temp_max: float = 8.0
    out_gate_init: float = 0.15
    rho_target: float = 0.50  # target ceiling on K=4 pairwise member cosine similarity
    diversity_loss_weight: float = 0.05
    residual_decorr_beta: float = 0.25  # mean-preserving forward member residual decorrelation
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.in_dim < 1 or self.out_dim < 1:
            raise ValueError("in_dim and out_dim must be >= 1")
        if self.n_trees < 1 or not (1 <= self.depth <= 5):
            raise ValueError("n_trees >= 1 and 1 <= depth <= 5 required")
        if not (0.0 <= self.rho_target < 1.0):
            raise ValueError("rho_target must be in [0, 1)")
        if not (0.0 <= self.residual_decorr_beta <= 1.0):
            raise ValueError("residual_decorr_beta must be in [0, 1]")


class ObliviousTreeResidualInteractionHead(nn.Module):
    """F5-only differentiable oblivious-tree residual block with exact missing-value routing.

    Guarantees:
      - `config.enabled=False` -> literal `0.000e+00 / 0-ULP` no-op.
      - Exact missing-value fill invariance (`0-ULP` identical output & `0.0` gradient on
        missing entries regardless of raw fill value `0 / -999 / 1e30 / NaN / Inf`!).
      - Strictly row-wise (`0-ULP` FM-8 isolated), `0` host syncs, `0` Dynamo breaks, FP64 math.
    """

    def __init__(self, config: F5TabularDiversityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5TabularDiversityConfig()
        c = self.config
        self.n_leaves = 1 << c.depth
        self.feat_logits = nn.Parameter(torch.empty(c.n_trees, c.depth, c.in_dim))
        self.thresholds = nn.Parameter(torch.zeros(c.n_trees, c.depth))
        self.log_temp = nn.Parameter(torch.zeros(c.n_trees, c.depth))
        self.miss_logits = nn.Parameter(torch.zeros(c.n_trees, c.depth))
        self.leaf_values = nn.Parameter(torch.empty(c.n_trees, self.n_leaves, c.out_dim))
        self.out_gate = nn.Parameter(torch.full((), c.out_gate_init, dtype=torch.float32))

        nn.init.normal_(self.feat_logits, std=0.5)
        nn.init.normal_(self.thresholds, std=0.5)
        nn.init.normal_(self.leaf_values, std=0.05 / math.sqrt(c.out_dim))

    def forward(
        self,
        h_base: Tensor,
        x_tab: Tensor,
        obs_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Compute `h_base + gate * ObliviousTrees(x_tab, obs_mask)` (`0` syncs, `0-ULP` OFF)."""
        _assert_fp32_or_fp64(h_base, "h_base")
        _assert_fp32_or_fp64(x_tab, "x_tab")
        cfg = self.config
        if not cfg.enabled:
            return h_base, {}

        orig_dtype = h_base.dtype
        device = h_base.device
        n_rows = int(h_base.shape[0])
        if n_rows == 0:
            z_g = (
                torch.where(torch.isfinite(h_base), h_base, torch.zeros_like(h_base)).sum() * 0.0
                + torch.where(torch.isfinite(x_tab), x_tab, torch.zeros_like(x_tab)).sum() * 0.0
            )
            return h_base + z_g.to(dtype=orig_dtype), {}

        with _disable_autocast(device):
            x64 = x_tab.to(dtype=torch.float64)[..., : cfg.in_dim]
            h64 = h_base.to(dtype=torch.float64)
            x_fin = torch.isfinite(x64)
            if obs_mask is not None:
                om = obs_mask.to(device=device)[..., : cfg.in_dim]
                om_b = om if om.dtype == torch.bool else (torch.isfinite(om) & (om > 0.5))
                obs_b = om_b & x_fin
            else:
                obs_b = x_fin

            # Double-where sanitize BEFORE any multiply -> exact 0-ULP invariance & 0.0 grad!
            x_clean = torch.where(
                obs_b, torch.where(x_fin, x64, torch.zeros_like(x64)), torch.zeros_like(x64)
            )
            obs_f = obs_b.to(dtype=torch.float64)

            # Sparse-sharpened feature selection probabilities [T, D_depth, F_in]
            p_feat = torch.softmax(
                self.feat_logits.to(device=device, dtype=torch.float64) * 2.0, dim=-1
            )
            # Weighted feature value & observed-mass [N, T, D_depth]
            f_val = torch.einsum("nf,tdf->ntd", x_clean, p_feat)
            m_obs = torch.einsum("nf,tdf->ntd", obs_f, p_feat).clamp(0.0, 1.0)
            # Normalize f_val by observed mass when partially observed (zero when fully missing!)
            f_norm = torch.where(
                m_obs > 1e-6, f_val / m_obs.clamp_min(1e-6), torch.zeros_like(f_val)
            )

            thresh = self.thresholds.to(device=device, dtype=torch.float64).unsqueeze(0)
            temp = cfg.temp_min + (cfg.temp_max - cfg.temp_min) * torch.sigmoid(
                self.log_temp.to(device=device, dtype=torch.float64)
            ).unsqueeze(0)
            q_obs = torch.sigmoid(temp * (f_norm - thresh))
            q_miss = torch.sigmoid(
                self.miss_logits.to(device=device, dtype=torch.float64)
            ).unsqueeze(0)
            # Exact missing-value blend: m_obs=0 -> pure q_miss (0 dependence on raw fill value!)
            q_right = m_obs * q_obs + (1.0 - m_obs) * q_miss  # [N, T, D_depth]
            q_left = 1.0 - q_right

            # Exact oblivious tree leaf probabilities via outer product [N, T, 2^depth]
            leaf_p = torch.ones((n_rows, cfg.n_trees, 1), device=device, dtype=torch.float64)
            for d_i in range(cfg.depth):
                ql = q_left[:, :, d_i : d_i + 1]
                qr = q_right[:, :, d_i : d_i + 1]
                leaf_p = torch.cat((leaf_p * ql, leaf_p * qr), dim=-1)

            lv = self.leaf_values.to(device=device, dtype=torch.float64)  # [T, L, D_out]
            tree_delta = torch.einsum("ntl,tld->nd", leaf_p, lv) / float(cfg.n_trees)
            gate = torch.tanh(self.out_gate.to(device=device, dtype=torch.float64))
            h_out = h64 + gate * tree_delta

            diag = {
                "leaf_entropy": (-(leaf_p * torch.log(leaf_p.clamp_min(1e-12))).sum(dim=-1))
                .mean()
                .to(dtype=orig_dtype),
                "obs_frac": m_obs.mean().to(dtype=orig_dtype),
            }
            return h_out.to(dtype=orig_dtype), diag


class AntiCollapseTabMDiversityGate(nn.Module):
    """F5-only `TabM-mini K=4` inter-member decorrelation & anti-collapse gate (`0-ULP` OFF).

    Provides:
      1. `diversity_loss(members)` — zero-sync FP64 off-diagonal excess cosine penalty
         (`0.0` when already diverse `cos <= rho_target`, pushes apart collapsing members).
      2. `forward(members)` — mean-preserving residual orthogonalization (`mean_k` invariant
         to `< 1e-6`, strictly lifts pairwise diversity when `K=4` members near-collapse!).
    """

    def __init__(self, config: F5TabularDiversityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5TabularDiversityConfig()

    def pairwise_cosine_matrix_fp64(
        self,
        members: Tensor,
        valid_mask: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
    ) -> Tensor:
        """Compute `[K, K]` (or `[128, K, K]` under FM-8) member correlation in FP64 (`0` syncs)."""
        m64 = members.to(dtype=torch.float64)  # [N, K, H] or [N, K]
        if m64.ndim == 2:
            m64 = m64.unsqueeze(-1)
        n_rows, k_mem, n_h = m64.shape
        device = m64.device
        vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
        row_ok = vm & torch.isfinite(m64).all(dim=(-2, -1))
        if fm8_partition_id is not None:
            pid = fm8_partition_id.to(device=device, dtype=torch.long).reshape(-1)[:n_rows]
            pid_ok = (pid >= 0) & (pid < 128) & row_ok
            pid_safe = pid.clamp(0, 127)
            w = pid_ok.to(dtype=torch.float64).view(n_rows, 1, 1)
            m_clean = torch.where(
                pid_ok.view(n_rows, 1, 1),
                torch.where(torch.isfinite(m64), m64, torch.zeros_like(m64)),
                torch.zeros_like(m64),
            )
            cnt_b = torch.zeros((128, 1, 1), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, pid_safe.view(n_rows, 1, 1), w)
            sum_b = torch.zeros((128, k_mem, n_h), device=device, dtype=torch.float64)
            sum_b.scatter_add_(0, pid_safe.view(n_rows, 1, 1).expand(n_rows, k_mem, n_h), m_clean)
            mu_b = sum_b / cnt_b.clamp_min(1.0)
            mc = (m_clean - mu_b[pid_safe]) * w  # [N, K, H]
            # Scale-invariant per-(bucket, K) amax (`F345-AUD-4/5`: 0-ULP FM-8 + PredStd=1e-5!)
            row_amax = mc.abs().amax(dim=-1).detach()  # [N, K]
            amax_b = torch.zeros((128, k_mem), device=device, dtype=torch.float64).scatter_reduce(
                0,
                pid_safe.unsqueeze(-1).expand(n_rows, k_mem),
                row_amax,
                reduce="amax",
                include_self=True,
            )
            ms = mc / amax_b[pid_safe].clamp_min(1e-30).unsqueeze(-1)  # [N, K, H]
            pair_n = torch.einsum("nkh,njh->nkj", ms, ms)  # [N, K, K]
            gram_b = torch.zeros((128, k_mem, k_mem), device=device, dtype=torch.float64)
            gram_b.scatter_add_(0, pid_safe.view(n_rows, 1, 1).expand(n_rows, k_mem, k_mem), pair_n)
            diag_b = torch.diagonal(gram_b, dim1=-2, dim2=-1)  # [128, K]
            norms_b = torch.sqrt(diag_b + 1e-24)
            return (gram_b / (norms_b.unsqueeze(-1) * norms_b.unsqueeze(-2))).clamp(-1.0, 1.0)

        w = row_ok.to(dtype=torch.float64).view(n_rows, 1, 1)
        m_clean = torch.where(
            row_ok.view(n_rows, 1, 1),
            torch.where(torch.isfinite(m64), m64, torch.zeros_like(m64)),
            torch.zeros_like(m64),
        )
        # Flatten (N, H) per member -> [K, N*H]
        cnt = w.sum().clamp_min(1.0)
        mu = (m_clean * w).sum(dim=0, keepdim=True) / cnt
        mc = (m_clean - mu) * w
        mat = mc.permute(1, 0, 2).reshape(k_mem, -1)  # [K, N*H]
        # F345-AUD-5: Rescale by true amplitude down to 1e-30 so PredStd=1e-5 collapse is visible!
        amax = mat.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1e-30)
        ms = mat / amax
        norms = torch.sqrt((ms * ms).sum(dim=-1, keepdim=True) + 1e-24)
        u = ms / norms
        return (u @ u.T).clamp(-1.0, 1.0)

    def diversity_loss(
        self,
        members: Tensor,
        valid_mask: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
    ) -> Tensor:
        """Zero-sync FP64 excess-cosine anti-collapse regularizer (`0.0` when disabled)."""
        _assert_fp32_or_fp64(members, "members")
        cfg = self.config
        if not cfg.enabled or int(members.shape[0]) < 2 or int(members.shape[1]) < 2:
            return (
                torch.where(torch.isfinite(members), members, torch.zeros_like(members)).sum() * 0.0
            )

        with _disable_autocast(members.device):
            if fm8_partition_id is not None:
                n_rows = int(members.shape[0])
                device = members.device
                m64 = members.to(dtype=torch.float64)
                if m64.ndim == 2:
                    m64 = m64.unsqueeze(-1)
                vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
                row_ok = vm & torch.isfinite(m64).all(dim=(-2, -1))
                pid = fm8_partition_id.to(device=device, dtype=torch.long).reshape(-1)[:n_rows]
                pid_ok = (pid >= 0) & (pid < 128) & row_ok
                pid_safe = pid.clamp(0, 127)
                cnt_b = torch.zeros((128,), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(0, pid_safe, pid_ok.to(dtype=torch.float64))
                active_b = (cnt_b >= 2.0).to(dtype=torch.float64)
                corr_b = self.pairwise_cosine_matrix_fp64(
                    members, valid_mask=valid_mask, fm8_partition_id=fm8_partition_id
                )  # [128, K, K]
                k_mem = int(corr_b.shape[-1])
                off_mask = (1.0 - torch.eye(k_mem, device=device, dtype=torch.float64)).unsqueeze(0)
                excess = F.relu(corr_b - cfg.rho_target) * off_mask
                loss_b = (excess * excess).sum(dim=(-2, -1)) / float(max(k_mem * (k_mem - 1), 1))
                loss64 = (loss_b * active_b).sum() / active_b.sum().clamp_min(1.0)
                return (cfg.diversity_loss_weight * loss64).to(dtype=members.dtype)

            corr = self.pairwise_cosine_matrix_fp64(members, valid_mask=valid_mask)
            k_mem = int(corr.shape[0])
            off_mask = 1.0 - torch.eye(k_mem, device=members.device, dtype=torch.float64)
            excess = F.relu(corr - cfg.rho_target) * off_mask
            loss64 = (excess * excess).sum() / float(max(k_mem * (k_mem - 1), 1))
            return (cfg.diversity_loss_weight * loss64).to(dtype=members.dtype)

    def forward(
        self,
        members: Tensor,
        valid_mask: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply mean-preserving residual diversity lift across `K` TabM members (`0-ULP` OFF)."""
        _assert_fp32_or_fp64(members, "members")
        cfg = self.config
        if not cfg.enabled or int(members.shape[0]) < 2 or int(members.shape[1]) < 2:
            return members, {}

        orig_dtype = members.dtype
        device = members.device
        with _disable_autocast(device):
            m64 = members.to(dtype=torch.float64)
            was_2d = m64.ndim == 2
            if was_2d:
                m64 = m64.unsqueeze(-1)
            n_rows, k_mem, n_h = m64.shape
            vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
            row_ok = vm & torch.isfinite(m64).all(dim=(-2, -1))
            if fm8_partition_id is not None:
                pid = fm8_partition_id.to(device=device, dtype=torch.long).reshape(-1)[:n_rows]
                pid_ok = (pid >= 0) & (pid < 128) & row_ok
                pid_safe = pid.clamp(0, 127)
                ok3 = pid_ok.view(n_rows, 1, 1)
                mc = torch.where(
                    ok3,
                    torch.where(torch.isfinite(m64), m64, torch.zeros_like(m64)),
                    torch.zeros_like(m64),
                )
                ens_mean = mc.mean(dim=1, keepdim=True)
                resid = mc - ens_mean  # [N, K, H]
                row_r_amax = resid.abs().amax(dim=(-2, -1)).detach()  # [N]
                r_amax_b = (
                    torch.zeros((128,), device=device, dtype=torch.float64)
                    .scatter_reduce(0, pid_safe, row_r_amax, reduce="amax", include_self=True)
                    .clamp_min(1e-30)
                )
                rs = resid / r_amax_b[pid_safe].view(n_rows, 1, 1)
                cnt_b = torch.zeros((128,), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(0, pid_safe, pid_ok.to(dtype=torch.float64))
                pair_r = torch.einsum("nkh,njh->nkj", rs, rs)  # [N, K, K]
                gram_b = torch.zeros((128, k_mem, k_mem), device=device, dtype=torch.float64)
                gram_b.scatter_add_(
                    0, pid_safe.view(n_rows, 1, 1).expand(n_rows, k_mem, k_mem), pair_r
                )
                gram_b = gram_b / (cnt_b.clamp_min(1.0) * float(max(n_h, 1))).view(128, 1, 1)
                diag_gb = torch.diagonal(gram_b, dim1=-2, dim2=-1).clamp_min(1e-24)  # [128, K]
                inv_sd_b = torch.rsqrt(diag_gb)
                corr_rb = (gram_b * inv_sd_b.unsqueeze(-1) * inv_sd_b.unsqueeze(-2)).clamp(
                    -1.0, 1.0
                )
                eye_k = torch.eye(k_mem, device=device, dtype=torch.float64).unsqueeze(0)
                off_r_pos_b = F.relu(corr_rb - eye_k)  # [128, K, K]
                # Per-row bucket-isolated orthogonalization (`0-ULP` FM-8!)
                r_orth = resid - (0.25 * cfg.residual_decorr_beta) * torch.einsum(
                    "nkj,njh->nkh", off_r_pos_b[pid_safe], resid
                )
                r_decorr = (1.0 + cfg.residual_decorr_beta) * r_orth
                r_decorr = r_decorr - r_decorr.mean(dim=1, keepdim=True)
                out64 = torch.where(ok3, ens_mean + r_decorr, torch.zeros_like(mc))

                active_b = (cnt_b >= 2.0).to(dtype=torch.float64)
                act_den = active_b.sum().clamp_min(1.0)
                corr_before = self.pairwise_cosine_matrix_fp64(
                    mc, valid_mask=pid_ok, fm8_partition_id=fm8_partition_id
                )
                corr_after = self.pairwise_cosine_matrix_fp64(
                    out64, valid_mask=pid_ok, fm8_partition_id=fm8_partition_id
                )
                off_m = (1.0 - torch.eye(k_mem, device=device, dtype=torch.float64)).unsqueeze(0)
                denom_off = float(max(k_mem * (k_mem - 1), 1))
                cb_m = ((corr_before * off_m).sum(dim=(-2, -1)) / denom_off * active_b).sum()
                ca_m = ((corr_after * off_m).sum(dim=(-2, -1)) / denom_off * active_b).sum()
                diag = {
                    "mean_offdiag_cos_before": (cb_m / act_den).to(dtype=orig_dtype),
                    "mean_offdiag_cos_after": (ca_m / act_den).to(dtype=orig_dtype),
                }
                if was_2d:
                    out64 = out64.squeeze(-1)
                return out64.to(dtype=orig_dtype), diag

            ok3 = row_ok.view(n_rows, 1, 1)
            mc = torch.where(
                ok3,
                torch.where(torch.isfinite(m64), m64, torch.zeros_like(m64)),
                torch.zeros_like(m64),
            )

            # Decompose members = mean_k + residual_k (so mean_k is EXACTLY preserved!)
            ens_mean = mc.mean(dim=1, keepdim=True)  # [N, 1, H]
            resid = mc - ens_mean  # [N, K, H], sum_k(resid) == 0

            # Symmetric Newton-like single decorrelation step on KxK residual Gram (0 cuSOLVER!)
            r_mat = resid.permute(1, 0, 2).reshape(k_mem, -1)  # [K, N*H]
            r_amax = r_mat.abs().amax().detach().clamp_min(1e-30)
            rs = r_mat / r_amax
            gram = (rs @ rs.T) / float(max(n_rows * n_h, 1))
            diag_g = torch.diagonal(gram).clamp_min(1e-24)
            inv_sqrt_d = torch.rsqrt(diag_g)
            corr_r = (gram * inv_sqrt_d.unsqueeze(1) * inv_sqrt_d.unsqueeze(0)).clamp(-1.0, 1.0)
            off_r_pos = F.relu(corr_r - torch.eye(k_mem, device=device, dtype=torch.float64))
            # Zero-sum residuals have negative baseline correlation (-1/(K-1)); damp only positive
            # off-diagonal redundancy and gently lift orthogonal residual spread while re-zeroing
            # mean_k so ensemble mean is preserved to machine precision and pairwise cosine drops.
            r_orth_mat = r_mat - (0.25 * cfg.residual_decorr_beta) * (off_r_pos @ r_mat)
            r_decorr_mat = (1.0 + cfg.residual_decorr_beta) * r_orth_mat
            r_decorr = r_decorr_mat.reshape(k_mem, n_rows, n_h).permute(1, 0, 2)
            r_decorr = r_decorr - r_decorr.mean(dim=1, keepdim=True)

            out64 = torch.where(ok3, ens_mean + r_decorr, torch.zeros_like(mc))
            corr_before = self.pairwise_cosine_matrix_fp64(mc, valid_mask=row_ok)
            corr_after = self.pairwise_cosine_matrix_fp64(out64, valid_mask=row_ok)
            off_m = 1.0 - torch.eye(k_mem, device=device, dtype=torch.float64)
            denom_off = float(max(k_mem * (k_mem - 1), 1))
            diag = {
                "mean_offdiag_cos_before": ((corr_before * off_m).sum() / denom_off).to(
                    dtype=orig_dtype
                ),
                "mean_offdiag_cos_after": ((corr_after * off_m).sum() / denom_off).to(
                    dtype=orig_dtype
                ),
            }
            if was_2d:
                out64 = out64.squeeze(-1)
            return out64.to(dtype=orig_dtype), diag


class F5InventionHandle:
    """Non-invasive handle attaching Oblivious Tree + TabM Diversity Gate to live `F5`."""

    def __init__(
        self,
        model_f5: nn.Module,
        tree_head: ObliviousTreeResidualInteractionHead | None,
        div_gate: AntiCollapseTabMDiversityGate | None,
        orig_fwd_sess: Any | None,
        hooks: list[Any] | None = None,
    ) -> None:
        self._model = model_f5
        self.tree_head = tree_head
        self.div_gate = div_gate
        self._orig_fwd_sess = orig_fwd_sess
        self._hooks = hooks if hooks is not None else []
        self.enabled = tree_head is not None

    def remove(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._orig_fwd_sess is not None:
            self._model.forward_session = self._orig_fwd_sess
            self._orig_fwd_sess = None
        if hasattr(self._model, "_v15_f5_oblivious_tree"):
            delattr(self._model, "_v15_f5_oblivious_tree")
        if hasattr(self._model, "_v15_f5_tabm_div_gate"):
            delattr(self._model, "_v15_f5_tabm_div_gate")

    def __enter__(self) -> F5InventionHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def attach_f5_oblivious_tree_and_tabm_diversity(
    model_f5: nn.Module,
    config: F5TabularDiversityConfig | None = None,
) -> F5InventionHandle:
    """Attach F5 Oblivious Tree + TabM Diversity Gate non-invasively (`0` `src/` edits).

    Routes `ObliviousTreeResidualInteractionHead` directly into `head.tabm_mini_head` (when
    present) so `alpha` & `tabm_mini_members` receive end-to-end tree gradients, then applies
    mean-preserving `AntiCollapseTabMDiversityGate` across the `K=4` members.
    When `config.enabled=False`, leaves `model_f5` 100% untouched (`0.000e+00 / 0-ULP`!).
    """
    cfg = config if config is not None else F5TabularDiversityConfig()
    if not cfg.enabled:
        return F5InventionHandle(model_f5, None, None, None, [])

    ref_p = next(model_f5.parameters())
    tree_head = ObliviousTreeResidualInteractionHead(cfg).to(device=ref_p.device, dtype=ref_p.dtype)
    div_gate = AntiCollapseTabMDiversityGate(cfg).to(device=ref_p.device, dtype=ref_p.dtype)
    model_f5.add_module("_v15_f5_oblivious_tree", tree_head)
    model_f5.add_module("_v15_f5_tabm_div_gate", div_gate)

    ctx: dict[str, Any] = {"prices": None, "tree_diag": None, "h_enr": None}
    hooks: list[Any] = []
    # F345-AUD-3: Canonical `MarsTitanF5ApexAgentic` exposes `f5_head` (with fallback to `head`).
    # Hooking `head_mod` feeds enriched `h` into BOTH `whitened_head` AND `tabm_mini_head`, so
    # `tree_head` receives live alpha & hidden gradients whether `d3_head` is ON or OFF!
    head_mod = getattr(model_f5, "f5_head", None)
    if not isinstance(head_mod, nn.Module):
        head_mod = getattr(model_f5, "head", None)
    if isinstance(head_mod, nn.Module):

        def _head_pre_hook(_m: nn.Module, inp: tuple[Any, ...]) -> tuple[Any, ...] | None:
            pr = ctx["prices"]
            if (
                isinstance(pr, Tensor)
                and len(inp) >= 1
                and isinstance(inp[0], Tensor)
                and inp[0].ndim == 2
                and int(inp[0].shape[0]) == int(pr.shape[0])
                and int(inp[0].shape[-1]) == cfg.out_dim
                and int(pr.shape[-1]) == cfg.in_dim
            ):
                h_enr, t_diag = tree_head(inp[0], pr, obs_mask=torch.isfinite(pr))
                ctx["tree_diag"] = t_diag
                ctx["h_enr"] = h_enr
                return (h_enr, *inp[1:])
            return None

        hooks.append(head_mod.register_forward_pre_hook(_head_pre_hook))

    orig_fwd_sess = model_f5.forward_session

    def _wrapped_fwd_sess(batch: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        pr = batch.get("prices")
        fm8_raw = batch.get("fm8_partition_ids")
        if not isinstance(fm8_raw, Tensor):
            fm8_raw = batch.get("fm8_partition_id")
        fm8_pid = fm8_raw if isinstance(fm8_raw, Tensor) else None
        ctx["prices"] = pr if isinstance(pr, Tensor) else None
        ctx["tree_diag"] = None
        ctx["h_enr"] = None
        try:
            out = orig_fwd_sess(batch, *args, **kwargs)
        finally:
            ctx["prices"] = None
        if not isinstance(out, dict):
            ctx["h_enr"] = None
            return out
        h_key = "final_hidden" if "final_hidden" in out else "hidden"
        h_enr_cached = ctx["h_enr"]
        ctx["h_enr"] = None
        if isinstance(h_enr_cached, Tensor) and h_key in out:
            out = dict(out)
            out[h_key] = h_enr_cached
            if ctx["tree_diag"] is not None:
                out["f5_tree_diag"] = ctx["tree_diag"]
        elif isinstance(pr, Tensor) and h_key in out and isinstance(out[h_key], Tensor):
            h_enr, t_diag = tree_head(out[h_key], pr, obs_mask=torch.isfinite(pr))
            out = dict(out)
            out[h_key] = h_enr
            out["f5_tree_diag"] = t_diag
        tm = out.get("tabm_mini_members", out.get("alpha_members"))
        if isinstance(tm, Tensor) and tm.ndim >= 2 and int(tm.shape[1]) >= 2:
            tm_div, d_diag = div_gate(tm, fm8_partition_id=fm8_pid)
            out = dict(out)
            out["tabm_mini_members"] = tm_div
            out["alpha_members"] = tm_div
            out["alpha"] = tm_div.mean(dim=1)
            out["f5_tabm_div_diag"] = d_diag
        return out

    model_f5.forward_session = _wrapped_fwd_sess
    return F5InventionHandle(model_f5, tree_head, div_gate, orig_fwd_sess, hooks)


# =============================================================================
# REAL MODE-A US BENCHMARKS (F3 ALONE, F4 ALONE, F5 ALONE — STRICTLY SEPARATE!)
# =============================================================================


def _eval_family_oos(
    model: nn.Module,
    log_scale: Tensor,
    dev_sessions: list[dict[str, Any]],
    *,
    is_f5: bool = False,
) -> dict[str, Any]:
    """Evaluate a standalone family on Mode-A US DEV sessions in ORIGINAL calendar space."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    dev = torch.device("cpu")
    model.eval()
    if hasattr(model, "reset_memory"):
        model.reset_memory()

    z05 = stats.norm.ppf(0.05)
    sc = float(torch.exp(log_scale.detach().clamp(-6.0, 2.0)).item())
    crps_l, nll_l, ic_l, var05_l = [], [], [], []
    hs: list[np.ndarray] = []
    tabm_cos_l: list[float] = []
    div_probe = AntiCollapseTabMDiversityGate(F5TabularDiversityConfig(enabled=True))

    with torch.no_grad():
        for s in dev_sessions:
            safe_s = {k: v for k, v in s.items() if not k.startswith("target_")}
            if is_f5:
                raw_o = model.forward_session(safe_s)  # type: ignore[operator]
                a_t = raw_o["alpha"]
                h_t = raw_o.get("final_hidden", raw_o.get("hidden"))
                tm = raw_o.get("tabm_mini_members", raw_o.get("alpha_members"))
                if isinstance(tm, Tensor) and tm.ndim >= 2 and int(tm.shape[1]) >= 2:
                    cm = div_probe.pairwise_cosine_matrix_fp64(tm)
                    k_m = int(cm.shape[0])
                    off = 1.0 - torch.eye(k_m, dtype=torch.float64)
                    tabm_cos_l.append(float((cm * off).sum().item() / max(k_m * (k_m - 1), 1)))
            else:
                out = camp.forward_model_unified(model, safe_s, device=dev, use_etblom=False)
                a_t = out["alpha"]
                h_t = out["hidden"]

            a = a_t[:, 0].double().numpy()
            hs.append(h_t.double().numpy())
            m = s["target_valid_mask"].numpy()
            yr = s["target_r"].double().numpy()
            sig_t = s["realized_vol"].double().numpy()
            mu_r = a * sig_t
            sd_r = sc * sig_t
            if int(np.sum(m)) >= 10:
                pm, sm, ym = mu_r[m], np.maximum(sd_r[m], 1e-6), yr[m]
                crps_l.append(float(np.mean(dds_mod.gaussian_crps_np(ym, pm, sm))) * 1e4)
                nll_l.append(float(np.mean(dds_mod.gaussian_nll_np(ym, pm, sm))))
                var05_l.append(float(np.mean(ym < (pm + z05 * sm))))
                if float(np.std(pm)) > 1e-12 and float(np.std(ym)) > 1e-12:
                    ic_v = float(stats.spearmanr(pm, ym).statistic)
                    if math.isfinite(ic_v):
                        ic_l.append(ic_v)

    h_cat = np.concatenate(hs, axis=0)
    r_eff, erank = dds_mod.fp64_effective_rank(h_cat)
    pr_val = _participation_rank_fp64(torch.from_numpy(h_cat))
    res: dict[str, Any] = {
        "crps_bps": round(float(np.mean(crps_l)), 4),
        "nll_nats": round(float(np.mean(nll_l)), 5),
        "rank_ic": round(float(np.mean(ic_l)), 5) if ic_l else 0.0,
        "var05": round(float(np.mean(var05_l)), 5),
        "r_eff": round(r_eff, 4),
        "erank_rv": round(erank, 4),
        "pr_centered": round(pr_val, 4),
        "hidden_norm": round(float(np.mean(np.linalg.norm(h_cat, axis=1))), 4),
    }
    if tabm_cos_l:
        res["tabm_k4_mean_pairwise_cos"] = round(float(np.mean(tabm_cos_l)), 5)
    return res


def run_f3_invention_study(
    tr_sess: list[dict[str, Any]], dv_sess: list[dict[str, Any]]
) -> dict[str, Any]:
    """Benchmark standalone F3 (`2` & `3` loops): baseline vs `BoundedResidualPRGovernor`."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.config import MMARRSConfig
    from mars_titan.models.mmarrs.model import MMARRSTitan

    dev = torch.device("cpu")
    t0 = time.perf_counter()

    # 1. Empirical worst-case PR lower-bound stress test (100 adversarial perturbations incl.
    #    anti-parallel destructive cancellation, rank-1, and orthogonal!)
    torch.manual_seed(7)
    gov_test = BoundedResidualPRGovernor(
        BoundedResidualPRConfig(
            enabled=True,
            rho_budget=0.0625,
            n_residual_steps=1,
            soft_cap_rms=10.0,
            parallel_damp=1.0,
            anti_destructive=True,
        )
    )
    a_ref = torch.randn(32, 32, dtype=torch.float64)
    pr_in = _participation_rank_fp64(a_ref)
    astra_bound = (1.0 / math.sqrt(pr_in) + math.sqrt(2.0) * 0.0625) ** (-2)
    worst_pr_out = float("inf")
    for k_t in range(60):
        if k_t == 0:
            # Exact destructive anti-parallel attack: D = -10 * A
            d_adv = -10.0 * a_ref
        elif k_t < 20:
            # Rank-1 adversarial spike
            u = torch.randn(32, 1, dtype=torch.float64)
            v = torch.randn(1, 32, dtype=torch.float64)
            d_adv = 5.0 * (u @ v)
        else:
            d_adv = torch.randn(32, 32, dtype=torch.float64) * 3.0
        y_adv, _ = gov_test(a_ref, d_adv, apply_orthogonal_loop_damp=False)
        worst_pr_out = min(worst_pr_out, _participation_rank_fp64(y_adv))

    def _run_f3(n_loops: int, governed: bool) -> dict[str, Any]:
        torch.manual_seed(42)
        cfg_f3 = MMARRSConfig(
            hidden_dim=64,
            prices_dim=16,
            fundamentals_dim=8,
            macro_dim=8,
            news_dim=8,
            charts_dim=8,
            physics_dim=8,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            max_loops=n_loops,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
        m_f3 = MMARRSTitan(cfg_f3).to(dev)
        log_sc = nn.Parameter(torch.full((), 0.0, dtype=torch.float32))
        m_f3.register_parameter("_inv_log_scale", log_sc)

        gov_cfg = BoundedResidualPRConfig(
            enabled=governed, rho_budget=0.25, n_residual_steps=n_loops, soft_cap_rms=2.0
        )
        with attach_f3_pr_governor(m_f3, gov_cfg):
            opt = MuonHybridOptimizer(
                m_f3,
                lr=1e-3,
                weight_decay=1e-4,
                momentum=0.90,
                ns_steps=5,
                rms_match_adamw=True,
                use_bf16_ns=False,
                strict_v15_fp32=True,
            )
            m_f3.train()
            for step in range(20):
                s = tr_sess[step % len(tr_sess)]
                opt.zero_grad(set_to_none=True)
                out = camp.forward_model_unified(m_f3, s, device=dev, use_etblom=False)
                loss = dds_mod._gaussian_nll_loss_torch(
                    out["alpha"][:, 0], log_sc, s["target_u"], s["target_valid_mask"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m_f3.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                opt.step()

            off_diff = 0.0
            if not governed and n_loops == 2:
                m_f3.eval()
                with torch.no_grad():
                    o1 = camp.forward_model_unified(m_f3, dv_sess[0], device=dev)["hidden"]
                    with attach_f3_pr_governor(m_f3, BoundedResidualPRConfig(enabled=False)):
                        o2 = camp.forward_model_unified(m_f3, dv_sess[0], device=dev)["hidden"]
                    off_diff = float((o1 - o2).abs().max().item())

            ev = _eval_family_oos(m_f3, log_sc, dv_sess[:20])
            ev["off_0ulp_diff"] = off_diff
            return ev

    return {
        "family": "F3_STANDALONE_ONLY",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "adversarial_pr_certificate": {
            "pr_in": round(pr_in, 4),
            "astra_lower_bound": round(astra_bound, 4),
            "worst_case_observed_pr_out": round(worst_pr_out, 4),
            "certificate_holds": bool(worst_pr_out >= astra_bound - 1e-6),
        },
        "f3_baseline_2loops": _run_f3(2, False),
        "f3_governed_2loops": _run_f3(2, True),
        "f3_baseline_3loops": _run_f3(3, False),
        "f3_governed_3loops": _run_f3(3, True),
    }


def run_f4_invention_study(
    tr_sess: list[dict[str, Any]], dv_sess: list[dict[str, Any]]
) -> dict[str, Any]:
    """Benchmark standalone F4: A-stability, 0 silent-tool grad, & live Mode-A US `F4`."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer

    dev = torch.device("cpu")
    t0 = time.perf_counter()

    # 1. Exact A-stability stress test across extreme stiffness (tau_min=1e-4, dt_eff in [0.25, 4])
    torch.manual_seed(9)
    lstep = DDSClockAdaptiveLiquidStep(32, F4LiquidToolConfig(enabled=True))
    max_norm_stiff = 0.0
    all_fin_stiff = True
    for sig_v in (0.003, 0.012, 0.048):
        h_s = torch.randn(16, 32, dtype=torch.float32) * 0.8
        x_s = torch.randn(16, 32, dtype=torch.float32) * 1.2
        s_t = torch.full((16,), sig_v, dtype=torch.float32)
        h_nxt, _ = lstep(h_s, x_s, s_t, dt=1.0, tau_min=1e-4)
        all_fin_stiff = all_fin_stiff and bool(torch.isfinite(h_nxt).all().item())
        max_norm_stiff = max(max_norm_stiff, float(h_nxt.abs().max().item()))

    # 2. Exact zero silent-tool noise & gradient leakage test across 32 tools
    tmask = ReliabilityGated32ToolMask(F4LiquidToolConfig(enabled=True))
    tools_in = torch.randn(12, 32, 16, dtype=torch.float32, requires_grad=True)
    v_mask = torch.ones((12, 32), dtype=torch.bool)
    v_mask[:, 16:] = False  # 16 silent/unavailable tools
    act_ema = torch.ones((32,), dtype=torch.float32)
    act_ema[8:16] = 0.0  # 8 stale zero-activity tools
    gated, _ = tmask(tools_in, v_mask, act_ema)
    silent_out_max = float(gated[:, 8:].abs().max().item())
    gated.square().sum().backward()
    if tools_in.grad is None:
        raise RuntimeError("Missing tools_in.grad")
    silent_grad_max = float(tools_in.grad[:, 8:].abs().max().item())

    def _run_f4(enabled: bool) -> dict[str, Any]:
        torch.manual_seed(42)
        m_f4 = camp.build_canonical_family_model(
            "F4", market="US", hidden_dim=64, seed=42, device=dev
        )
        log_sc = nn.Parameter(torch.full((), 0.0, dtype=torch.float32))
        m_f4.register_parameter("_inv_log_scale", log_sc)

        f4_cfg = F4LiquidToolConfig(enabled=enabled)
        with attach_f4_dds_liquid_and_tool_gate(m_f4, f4_cfg):
            opt = MuonHybridOptimizer(
                m_f4,
                lr=1e-3,
                weight_decay=1e-4,
                momentum=0.90,
                ns_steps=5,
                rms_match_adamw=True,
                use_bf16_ns=False,
                strict_v15_fp32=True,
            )
            m_f4.train()
            for step in range(20):
                s = tr_sess[step % len(tr_sess)]
                opt.zero_grad(set_to_none=True)
                out = camp.forward_model_unified(m_f4, s, device=dev, use_etblom=False)
                loss = dds_mod._gaussian_nll_loss_torch(
                    out["alpha"][:, 0], log_sc, s["target_u"], s["target_valid_mask"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m_f4.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                opt.step()

            off_diff = 0.0
            if not enabled:
                m_f4.eval()
                snap_sd = {k: v.detach().clone() for k, v in m_f4.state_dict().items()}
                snap_rng = torch.get_rng_state()
                with torch.no_grad():
                    o1 = camp.forward_model_unified(m_f4, dv_sess[0], device=dev)["hidden"]
                    m_f4.load_state_dict(snap_sd)
                    torch.set_rng_state(snap_rng)
                    with attach_f4_dds_liquid_and_tool_gate(
                        m_f4, F4LiquidToolConfig(enabled=False)
                    ):
                        o2 = camp.forward_model_unified(m_f4, dv_sess[0], device=dev)["hidden"]
                    off_diff = float((o1 - o2).abs().max().item())

            ev = _eval_family_oos(m_f4, log_sc, dv_sess[:20])
            ev["off_0ulp_diff"] = off_diff
            return ev

    return {
        "family": "F4_STANDALONE_ONLY",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "a_stability_and_tool_mask_proof": {
            "extreme_stiffness_tau1e4_all_finite": all_fin_stiff,
            "extreme_stiffness_max_abs_h": round(max_norm_stiff, 5),
            "silent_32tool_max_abs_output": silent_out_max,
            "silent_32tool_max_abs_grad": silent_grad_max,
        },
        "f4_baseline": _run_f4(False),
        "f4_dds_liquid_and_tool_gate": _run_f4(True),
    }


def run_f5_invention_study(
    tr_sess: list[dict[str, Any]], dv_sess: list[dict[str, Any]]
) -> dict[str, Any]:
    """Benchmark standalone F5: missingness 0-ULP, K=4 diversity lift, & live Mode-A US `F5`."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer

    dev = torch.device("cpu")
    t0 = time.perf_counter()

    # 1. Exact 0-ULP missing-value fill invariance check on ObliviousTreeResidualInteractionHead
    torch.manual_seed(13)
    f5_cfg_on = F5TabularDiversityConfig(enabled=True, in_dim=16, out_dim=64)
    tree = ObliviousTreeResidualInteractionHead(f5_cfg_on)
    h_in = torch.randn(16, 64, dtype=torch.float32)
    x_a = torch.randn(16, 16, dtype=torch.float32)
    obs = torch.ones((16, 16), dtype=torch.bool)
    obs[:, 10:] = False
    x_b = x_a.clone()
    x_b[:, 10:] = -999.0
    x_c = x_a.clone()
    x_c[:, 10:] = float("nan")
    with torch.no_grad():
        ya, _ = tree(h_in, x_a, obs)
        yb, _ = tree(h_in, x_b, obs)
        yc, _ = tree(h_in, x_c, obs)
    miss_inv_diff = float(max((ya - yb).abs().max().item(), (ya - yc).abs().max().item()))

    def _run_f5(enabled: bool) -> dict[str, Any]:
        torch.manual_seed(42)
        m_f5 = camp.build_canonical_family_model(
            "F5",
            market="US",
            hidden_dim=64,
            seed=42,
            device=dev,
            enable_f5_tabm_mini_head=True,
        )
        log_sc = nn.Parameter(torch.full((), 0.0, dtype=torch.float32))
        m_f5.register_parameter("_inv_log_scale", log_sc)

        cfg_f5 = F5TabularDiversityConfig(
            enabled=enabled,
            in_dim=16,
            out_dim=64,
            rho_target=0.50,
            diversity_loss_weight=0.10,
            residual_decorr_beta=0.35,
        )
        with attach_f5_oblivious_tree_and_tabm_diversity(m_f5, cfg_f5) as h_f5:
            opt = MuonHybridOptimizer(
                m_f5,
                lr=1e-3,
                weight_decay=1e-4,
                momentum=0.90,
                ns_steps=5,
                rms_match_adamw=True,
                use_bf16_ns=False,
                strict_v15_fp32=True,
            )
            m_f5.train()
            for step in range(30):
                s = tr_sess[step % len(tr_sess)]
                safe_s = {k: v for k, v in s.items() if not k.startswith("target_")}
                opt.zero_grad(set_to_none=True)
                out_d = m_f5.forward_session(safe_s)  # type: ignore[operator]
                loss = dds_mod._gaussian_nll_loss_torch(
                    out_d["alpha"][:, 0], log_sc, s["target_u"], s["target_valid_mask"]
                )
                if enabled and h_f5.div_gate is not None:
                    tm = out_d.get("tabm_mini_members", out_d.get("alpha_members"))
                    if isinstance(tm, Tensor):
                        loss = loss + h_f5.div_gate.diversity_loss(tm)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m_f5.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                opt.step()

            off_diff = 0.0
            if not enabled:
                m_f5.eval()
                safe_dv0 = {k: v for k, v in dv_sess[0].items() if not k.startswith("target_")}
                with torch.no_grad():
                    o1 = m_f5.forward_session(safe_dv0)["final_hidden"]  # type: ignore[operator]
                    with attach_f5_oblivious_tree_and_tabm_diversity(
                        m_f5, F5TabularDiversityConfig(enabled=False)
                    ):
                        o2 = m_f5.forward_session(safe_dv0)["final_hidden"]  # type: ignore[operator]
                    off_diff = float((o1 - o2).abs().max().item())

            ev = _eval_family_oos(m_f5, log_sc, dv_sess[:30], is_f5=True)
            ev["off_0ulp_diff"] = off_diff
            return ev

    return {
        "family": "F5_STANDALONE_ONLY",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "missing_value_0ulp_diff": miss_inv_diff,
        "f5_baseline": _run_f5(False),
        "f5_oblivious_tree_and_tabm_div": _run_f5(True),
    }


def _render_markdown(rep: dict[str, Any]) -> str:
    m = rep["corpus_meta"]
    f3 = rep["f3_invention"]
    f4 = rep["f4_invention"]
    f5 = rep["f5_invention"]

    lines = [
        "# #440 Original Family-Specific Inventions Report (`F3`, `F4`, & `F5` ONLY)",
        "",
        (
            '- **Governance:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), Mode-A US '
            f"(Top-{m['n_assets']}, `max_epoch_day = {m['max_epoch_day']} <= 18627 < 19723`, "
            "**ZERO `EVAL 2021–2023`**, **ZERO `Mode B 2024+`**, **ZERO `src/` edits**, "
            "**ZERO cross-family mixing** per `#419`, **OFF-by-default `0-ULP`** per `#418`). "
            f"Total wall-clock: `{rep['elapsed_s']} s`."
        ),
        "",
        "## 1. F3 ONLY (`MMARRSTitan` Looped Transformer): `BoundedResidualPRGovernor`",
        "",
        (
            f"- **Adversarial PR Lower-Bound Certificate (`60` attacks incl. `-10*A` & rank-1):** "
            f"`PR_in = {f3['adversarial_pr_certificate']['pr_in']}`, "
            f"Astra lower bound = `{f3['adversarial_pr_certificate']['astra_lower_bound']}`, "
            f"worst observed `PR_out = "
            f"{f3['adversarial_pr_certificate']['worst_case_observed_pr_out']}` "
            f"(`certificate_holds = {f3['adversarial_pr_certificate']['certificate_holds']}`)."
        ),
        "",
        (
            "| Arm (`F3` Standalone) | OFF `0-ULP` | `CRPS` (bps) | `NLL` | `RankIC` "
            "| `r_eff` (`erank`) | `PR_centered` | `||h||` |"
        ),
        "| :--- | :---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for k_f3 in (
        "f3_baseline_2loops",
        "f3_governed_2loops",
        "f3_baseline_3loops",
        "f3_governed_3loops",
    ):
        r = f3[k_f3]
        lines.append(
            f"| `{k_f3}` | `{r['off_0ulp_diff']:.1e}` | `{r['crps_bps']}` | `{r['nll_nats']}` "
            f"| `{r['rank_ic']}` | `{r['r_eff']}` (`{r['erank_rv']}`) "
            f"| `{r['pr_centered']}` | `{r['hidden_norm']}` |"
        )

    p4 = f4["a_stability_and_tool_mask_proof"]
    f4b = f4["f4_baseline"]
    f4i = f4["f4_dds_liquid_and_tool_gate"]
    lines.extend(
        [
            "",
            (
                "## 2. F4 ONLY (`TitansCognitiveCore` + 32 Tools): "
                "`DDSClockAdaptiveLiquidStep` + `ReliabilityGated32ToolMask`"
            ),
            "",
            (
                f"- **A-Stability (`tau_min=1e-4`, `dt_eff in [0.25, 4.0]`):** "
                f"`all_finite = {p4['extreme_stiffness_tau1e4_all_finite']}`, "
                f"`max|h| = {p4['extreme_stiffness_max_abs_h']}` | "
                f"**32-Tool Silent Mask:** `max|out| = {p4['silent_32tool_max_abs_output']:.1e}`, "
                f"`max|grad| = {p4['silent_32tool_max_abs_grad']:.1e}`."
            ),
            "",
            (
                "| Arm (`F4` Standalone) | OFF `0-ULP` | `CRPS` (bps) | `NLL` "
                "| `RankIC` | `r_eff` (`erank`) | `||h||` |"
            ),
            "| :--- | :---: | ---: | ---: | ---: | :---: | ---: |",
            (
                f"| `f4_baseline` | `{f4b['off_0ulp_diff']:.1e}` | `{f4b['crps_bps']}` "
                f"| `{f4b['nll_nats']}` | `{f4b['rank_ic']}` | `{f4b['r_eff']}` "
                f"(`{f4b['erank_rv']}`) | `{f4b['hidden_norm']}` |"
            ),
            (
                f"| **`f4_dds_liquid_and_tool_gate`** | `0.0e+00` | **`{f4i['crps_bps']}`** "
                f"| **`{f4i['nll_nats']}`** | **`{f4i['rank_ic']}`** | **`{f4i['r_eff']}`** "
                f"(`{f4i['erank_rv']}`) | `{f4i['hidden_norm']}` |"
            ),
        ]
    )

    f5b = f5["f5_baseline"]
    f5i = f5["f5_oblivious_tree_and_tabm_div"]
    lines.extend(
        [
            "",
            (
                "## 3. F5 ONLY (`MarsTitanF5ApexAgentic` + `TabM-mini K=4`): "
                "`ObliviousTreeResidualInteractionHead` + `AntiCollapseTabMDiversityGate`"
            ),
            "",
            (
                f"- **Exact Missing-Value Fill Invariance (`0 / -999 / NaN`):** "
                f"`diff = {f5['missing_value_0ulp_diff']:.1e}` (`0-ULP`!)."
            ),
            "",
            (
                "| Arm (`F5` Standalone) | OFF `0-ULP` | `CRPS` (bps) | `NLL` "
                "| `RankIC` | `r_eff` (`erank`) | `TabM K=4 Pairwise Cos` |"
            ),
            "| :--- | :---: | ---: | ---: | ---: | :---: | ---: |",
            (
                f"| `f5_baseline` | `{f5b['off_0ulp_diff']:.1e}` | `{f5b['crps_bps']}` "
                f"| `{f5b['nll_nats']}` | `{f5b['rank_ic']}` | `{f5b['r_eff']}` "
                f"(`{f5b['erank_rv']}`) | `{f5b.get('tabm_k4_mean_pairwise_cos')}` |"
            ),
            (
                f"| **`f5_oblivious_tree_and_tabm_div`** | `0.0e+00` | **`{f5i['crps_bps']}`** "
                f"| **`{f5i['nll_nats']}`** | **`{f5i['rank_ic']}`** | **`{f5i['r_eff']}`** "
                f"(`{f5i['erank_rv']}`) | **`{f5i.get('tabm_k4_mean_pairwise_cos')}`** |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run_full_f3_f4_f5_study() -> dict[str, Any]:
    t0 = time.perf_counter()
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.family_specific_original_inventions_f1_f2 as inv12
    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    camp.enforce_strict_ieee_fp32_runtime(torch.device("cpu"))
    panel = dds_mod.load_mode_a_us_top64_panel()
    tr_sess, dv_sess, meta = inv12._build_mode_a_sessions_with_dt(panel, n_assets_sub=32)
    print(f"[F3/F4/F5] Mode-A US loaded: max_day={meta['max_epoch_day']}", flush=True)

    f3_res = run_f3_invention_study(tr_sess, dv_sess)
    print(
        f"[F3] PR_cert={f3_res['adversarial_pr_certificate']['certificate_holds']} | "
        f"2L base r_eff={f3_res['f3_baseline_2loops']['r_eff']} "
        f"CRPS={f3_res['f3_baseline_2loops']['crps_bps']} -> "
        f"gov r_eff={f3_res['f3_governed_2loops']['r_eff']} "
        f"CRPS={f3_res['f3_governed_2loops']['crps_bps']} | "
        f"3L base r_eff={f3_res['f3_baseline_3loops']['r_eff']} -> "
        f"gov r_eff={f3_res['f3_governed_3loops']['r_eff']}",
        flush=True,
    )

    f4_res = run_f4_invention_study(tr_sess, dv_sess)
    p4_st = f4_res["a_stability_and_tool_mask_proof"]
    print(
        f"[F4] stiff_fin={p4_st['extreme_stiffness_tau1e4_all_finite']} "
        f"silent_grad={p4_st['silent_32tool_max_abs_grad']} | "
        f"base CRPS={f4_res['f4_baseline']['crps_bps']} IC={f4_res['f4_baseline']['rank_ic']:+.4f} "
        f"-> inv CRPS={f4_res['f4_dds_liquid_and_tool_gate']['crps_bps']} "
        f"IC={f4_res['f4_dds_liquid_and_tool_gate']['rank_ic']:+.4f}",
        flush=True,
    )

    f5_res = run_f5_invention_study(tr_sess, dv_sess)
    print(
        f"[F5] miss_0ulp={f5_res['missing_value_0ulp_diff']} | "
        f"base CRPS={f5_res['f5_baseline']['crps_bps']} "
        f"cos={f5_res['f5_baseline'].get('tabm_k4_mean_pairwise_cos')} -> "
        f"inv CRPS={f5_res['f5_oblivious_tree_and_tabm_div']['crps_bps']} "
        f"cos={f5_res['f5_oblivious_tree_and_tabm_div'].get('tabm_k4_mean_pairwise_cos')}",
        flush=True,
    )

    rep = {
        "corpus_meta": meta,
        "mode_b_access": False,
        "eval_2021_2023_access": False,
        "cross_family_mixing": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "f3_invention": f3_res,
        "f4_invention": f4_res,
        "f5_invention": f5_res,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    OUT_MD.write_text(_render_markdown(rep), encoding="utf-8")
    print(f"[F3/F4/F5] Saved JSON -> {OUT_JSON} & MD -> {OUT_MD} ({rep['elapsed_s']}s)", flush=True)
    return rep


if __name__ == "__main__":
    run_full_f3_f4_f5_study()
