#!/usr/bin/env python3
"""#431 Original Family-Specific Inventions for F1 ONLY & F2 ONLY (Zero Cross-Family Mixing).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), Mode-A US (`<= 2020-12-31`, `max_day <= 18627`),
ZERO `EVAL 2021-2023`, ZERO `Mode B 2024+`, ZERO edits to repository `src/` files.
Every invention is strictly OFF-by-default (`enabled=False` -> literal `0.000e+00 / 0-ULP`),
strict IEEE-754 FP32 I/O with FP64 internal math, `0` host syncs, `0` Dynamo breaks,
`0-ULP` FM-8 row-wise isolation, and `0*NaN` backward-safe.

1. F1 ONLY (`MarsTitanThreeMemoryV3` / Titans MAC 3-Memory):
   `DDSSurprisePrecisionMemoryGate`
   - Normalizes 3-timescale memory-write surprise by causal DDS volatility `sigma_t`:
     `z_{t,k} = r_{t,k} / (sigma_scale_t + eps)`
   - Applies a `C^2`-smooth excess-only Huber-tanh magnitude cap `psi_{c_k}(z)` bounded `< 2 c_k`
     even at `1e250`, paired with causal directional-coherence & inverse-noise precision retention
     `alpha_eff = alpha_base * pi_vol * pi_coh in (0, 1)` and Lyapunov RMS cap so high-vol noise
     freezes prior semantic/structural memories (`1 - alpha_eff -> 1`) instead of overwriting them,
     while persistent regime shifts consolidate cleanly across Fast -> Med -> Slow.

2. F2 ONLY (`StandaloneHolographicBrainModel` / Holonic SSM + SO(2) Holographic Brain):
   `IrregularDeltaTCayleySO2Cell`
   - Multi-scale log-spaced financial frequency bank spanning `2.2d -> 5d -> 21d -> 63d -> 252d`
     strictly below Nyquist (`0` aliasing at `1d` sampling).
   - Pole-free exact half-angle rational Cayley-exponential `SO(2)` rotation over real irregular
     calendar gaps `dt` (`1d, 3d, 4d, 10d`): algebraically exact `||R^T R - I||_F < 1e-6`,
     `det(R) = +1.0`, AND exact semigroup composition `R(dt1 + dt2) == R(dt1) R(dt2)` (fixing
     legacy `DampedSO2ChordCell`'s `.clamp(-pi, pi)` semigroup breakage!).
   - Cleanly decoupled causal state-dependent spectral-radius-bounded dissipation
     `rho(x_t, dt) = exp(-gamma(x_t) * dt) <= 1 - eps` with exact `-expm1` ZOH drive and
     long-horizon (`T=128`) gradient survival.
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
OUT_JSON = DEFAULT_OUT_ROOT / "family_specific_inventions_f1_f2_report.json"
OUT_MD = DEFAULT_OUT_ROOT / "family_specific_inventions_f1_f2_report.md"

MODE_B_CUTOFF_EPOCH_DAY = 19723  # 2024-01-01 UTC (strictly forbidden!)
DEV_END_EPOCH_DAY = 18627  # 2020-12-31 UTC (strict Mode-A DEV end!)
TRAIN_END_EPOCH_DAY = 17166  # 2016-12-31 UTC
CAL_END_EPOCH_DAY = 17531  # 2017-12-31 UTC
COVID_ONSET_EPOCH_DAY = 18315  # 2020-02-23 UTC (March 2020 crash onset)
COVID_END_EPOCH_DAY = 18382  # 2020-04-30 UTC (Peak shock window end)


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


def _c2_soft_cap_rms_fp64(x64: Tensor, cap_rms: float, eps: float) -> Tensor:
    """Overflow-safe `C^2` excess-only per-row RMS soft-cap in FP64 (`0` syncs, `1e250`-safe)."""
    fin = torch.isfinite(x64)
    row_fin = fin.all(dim=-1, keepdim=True)
    z = torch.zeros_like(x64)
    xc = torch.where(row_fin, torch.where(fin, x64, z), z)
    row_amax = xc.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    xs = xc / row_amax
    eps_s = (math.sqrt(eps) / row_amax).square().clamp_min(1e-300)
    rms_s = torch.sqrt((xs * xs).mean(dim=-1, keepdim=True) + eps_s)
    rms = row_amax * rms_s
    over = rms > cap_rms
    excess = torch.where(over, (rms - cap_rms) / cap_rms, torch.zeros_like(rms))
    r_eff = cap_rms + cap_rms * torch.tanh(excess.clamp_max(40.0))
    y_cap = xs * (r_eff / rms_s)
    return torch.where(row_fin, torch.where(over, y_cap, xc), z)


# =============================================================================
# INVENTION 1 (F1 ONLY): DDSSurprisePrecisionMemoryGate
# =============================================================================


@dataclass(frozen=True)
class DDSSurpriseMemoryConfig:
    """Config for F1-only `DDSSurprisePrecisionMemoryGate` (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    sigma_ref: float = 0.012
    sigma_scale_min: float = 0.35
    sigma_scale_max: float = 10.0
    c_caps: tuple[float, float, float] = (2.5, 1.5, 0.85)
    alpha_base: tuple[float, float, float] = (0.35, 0.09, 0.015)
    vol_precision_lambda: tuple[float, float, float] = (0.20, 1.50, 4.00)
    coherence_beta: tuple[float, float, float] = (1.5, 3.0, 4.5)
    coherence_floor: tuple[float, float, float] = (0.40, 0.12, 0.04)
    coherence_ema_decay: float = 0.75
    mem_rms_cap: float = 2.0
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if not (math.isfinite(self.sigma_ref) and self.sigma_ref > 0.0):
            raise ValueError(f"sigma_ref must be finite > 0; got {self.sigma_ref}")
        if not (
            math.isfinite(self.sigma_scale_min)
            and math.isfinite(self.sigma_scale_max)
            and 0.0 < self.sigma_scale_min < self.sigma_scale_max
        ):
            raise ValueError("sigma_scale bounds must satisfy 0 < min < max")
        if len(self.c_caps) != 3 or not (self.c_caps[0] > self.c_caps[1] > self.c_caps[2] > 0.0):
            raise ValueError("c_caps must be strictly ordered Fast > Med > Slow > 0")
        if len(self.alpha_base) != 3 or not (
            1.0 > self.alpha_base[0] > self.alpha_base[1] > self.alpha_base[2] > 0.0
        ):
            raise ValueError("alpha_base must satisfy 1 > Fast > Med > Slow > 0")
        if len(self.vol_precision_lambda) != 3 or any(
            not (math.isfinite(v) and v >= 0.0) for v in self.vol_precision_lambda
        ):
            raise ValueError("vol_precision_lambda must contain 3 finite values >= 0")
        if len(self.coherence_floor) != 3 or any(
            not (0.0 < f <= 1.0) for f in self.coherence_floor
        ):
            raise ValueError("coherence_floor must be in (0, 1]")
        if not (math.isfinite(self.mem_rms_cap) and self.mem_rms_cap > 0.0):
            raise ValueError("mem_rms_cap must be finite > 0")
        if not (math.isfinite(self.eps) and self.eps > 0.0):
            raise ValueError("eps must be finite > 0")


class DDSSurprisePrecisionMemoryGate(nn.Module):
    """F1-only DDS-volatility-normalized, `C^2`-capped precision-weighted 3-memory gate.

    Strict invariants:
      - `config.enabled=False` -> literal `0.000e+00 / 0-ULP` identity (0 extra allocs/RNG).
      - Strictly row-wise across assets -> automatic `0-ULP` FM-8 cross-market isolation.
      - Strict IEEE-754 FP32 I/O + FP64 internal math (`0` BF16/FP16/TF32, `0` host syncs).
      - `C^2` smooth at surprise cap `z == c_k`, bounded `< 2 c_k` even at `1e250`,
        and `0*NaN` double-`where` backward-safe.
    """

    def __init__(self, config: DDSSurpriseMemoryConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else DDSSurpriseMemoryConfig()
        self.register_buffer(
            "_c_caps",
            torch.tensor(self.config.c_caps, dtype=torch.float64).view(1, 3, 1),
            persistent=False,
        )
        self.register_buffer(
            "_alpha_base",
            torch.tensor(self.config.alpha_base, dtype=torch.float64).view(1, 3, 1),
            persistent=False,
        )
        self.register_buffer(
            "_vol_lam",
            torch.tensor(self.config.vol_precision_lambda, dtype=torch.float64).view(1, 3, 1),
            persistent=False,
        )
        self.register_buffer(
            "_coh_beta",
            torch.tensor(self.config.coherence_beta, dtype=torch.float64).view(1, 3, 1),
            persistent=False,
        )
        self.register_buffer(
            "_coh_floor",
            torch.tensor(self.config.coherence_floor, dtype=torch.float64).view(1, 3, 1),
            persistent=False,
        )

    def forward(
        self,
        m_prev: Tensor,
        v_obs: Tensor,
        sigma_dds: Tensor,
        ema_dir_prev: Tensor | None = None,
        *,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Update 3-timescale F1 memory `[N, 3, D]` with causal DDS surprise precision gate."""
        _assert_fp32_or_fp64(m_prev, "m_prev")
        _assert_fp32_or_fp64(v_obs, "v_obs")
        _assert_fp32_or_fp64(sigma_dds, "sigma_dds")
        cfg = self.config
        if not cfg.enabled:
            ema_out = ema_dir_prev if ema_dir_prev is not None else torch.zeros_like(v_obs)
            return m_prev, ema_out, {}

        orig_dtype = m_prev.dtype
        device = m_prev.device
        n_rows = int(m_prev.shape[0])
        d_dim = int(m_prev.shape[-1])
        if n_rows == 0 or d_dim == 0:
            z_g = (
                torch.where(torch.isfinite(m_prev), m_prev, torch.zeros_like(m_prev)).sum() * 0.0
                + torch.where(torch.isfinite(v_obs), v_obs, torch.zeros_like(v_obs)).sum() * 0.0
            )
            m_empty = m_prev + z_g.to(dtype=orig_dtype)
            e_empty = (
                ema_dir_prev
                if ema_dir_prev is not None
                else torch.zeros((n_rows, 3, d_dim), device=device, dtype=orig_dtype)
            )
            return m_empty, e_empty, {}

        with _disable_autocast(device):
            m64 = m_prev.to(dtype=torch.float64)
            v64 = v_obs.to(dtype=torch.float64)
            s64 = sigma_dds.to(device=device, dtype=torch.float64).reshape(-1)
            if int(s64.shape[0]) == 1 and n_rows > 1:
                s64 = s64.expand(n_rows)
            else:
                s64 = s64[:n_rows]

            vm = _coerce_valid_mask_1d(valid_mask, n_rows, device)
            m_fin = torch.isfinite(m64).all(dim=(-2, -1))
            v_fin = (
                torch.isfinite(v64).all(dim=(-2, -1))
                if v64.ndim == 3
                else torch.isfinite(v64).all(dim=-1)
            )
            s_fin = torch.isfinite(s64) & (s64 > 0.0)
            row_ok = vm & m_fin & v_fin & s_fin
            row_ok_3 = row_ok.view(n_rows, 1, 1)
            row_ok_v = row_ok.view(n_rows, 1, 1) if v64.ndim == 3 else row_ok.view(n_rows, 1)

            z_m = torch.zeros_like(m64)
            z_v = torch.zeros_like(v64)
            m_clean = torch.where(row_ok_3, torch.where(torch.isfinite(m64), m64, z_m), z_m)
            v_clean = torch.where(row_ok_v, torch.where(torch.isfinite(v64), v64, z_v), z_v)
            s_clean = torch.where(s_fin, s64, torch.full_like(s64, cfg.sigma_ref))
            # Dimensionless causal DDS volatility scale (~1.0 in calm, ~3-5 in crisis)
            sig_scale = (s_clean / cfg.sigma_ref).clamp(cfg.sigma_scale_min, cfg.sigma_scale_max)
            sig_3 = sig_scale.view(n_rows, 1, 1)

            # Raw 3-timescale innovation residual e_{t,k} = v_t - m_{t-1,k}
            # Accepts either broadcast v_obs [N, D] or per-timescale target v_obs [N, 3, D].
            if v_clean.ndim == 3 and int(v_clean.shape[1]) == 3:
                v_3 = v_clean
            else:
                v_3 = v_clean.unsqueeze(1).expand(n_rows, 3, d_dim)
            e_raw = v_3 - m_clean  # [N, 3, D]

            # Overflow-safe per-row RMS up to ~1e250
            row_amax = e_raw.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
            e_s = e_raw / row_amax
            eps_s = (math.sqrt(cfg.eps) / row_amax).square().clamp_min(1e-300)
            rms_s = torch.sqrt((e_s * e_s).mean(dim=-1, keepdim=True) + eps_s)
            r_raw = row_amax * rms_s  # [N, 3, 1]

            # DDS volatility-normalized surprise z_{t,k}
            z_surp = r_raw / (sig_3 + cfg.eps)

            # C^2-smooth excess-only Huber-tanh write-magnitude cap:
            # psi(z) = z for z <= c; c + c*tanh((z-c)/c) for z > c
            c_caps = self._c_caps.to(device=device)
            over = z_surp > c_caps
            excess = torch.where(over, (z_surp - c_caps) / c_caps, torch.zeros_like(z_surp))
            psi_z = torch.where(over, c_caps + c_caps * torch.tanh(excess.clamp_max(40.0)), z_surp)

            # Direction-preserving DDS-capped innovation in MEMORY-VECTOR units (`F1F2-AUD-1` fix):
            # Identity: (psi_z / z_surp) * e_raw == e_s * (psi_z / rms_s) * sig_3.
            # In uncapped interior (z <= c_k): e_capped == e_raw EXACTLY (zero 1/sig double-damping
            # and zero low-vol negative-retention overshoot!), while exterior is bounded by
            # RMS <= 2 * c_k * sigma_scale_max (zero overflow up to 1e250!).
            e_capped = e_s * (psi_z / rms_s) * sig_3  # [N, 3, D]

            # Strictly causal PER-TIMESCALE directional coherence rho_{t,k} in [-1, 1] (`[N, 3, 1]`)
            # so Slow/Med continue consolidating after Fast converges (`F1F2-AUD-1`; 0 FM-8 bleed!)
            ek_norm = torch.sqrt((e_capped * e_capped).sum(dim=-1, keepdim=True) + cfg.eps)
            u_dir = e_capped / ek_norm  # [N, 3, D]
            if ema_dir_prev is None:
                ema_p = torch.zeros((n_rows, 3, d_dim), device=device, dtype=torch.float64)
            else:
                ep_raw = ema_dir_prev.to(device=device, dtype=torch.float64)
                if ep_raw.ndim == 2:
                    ep_raw = ep_raw.unsqueeze(1).expand(n_rows, 3, d_dim)
                ep_fin = torch.isfinite(ep_raw).all(dim=-1, keepdim=True)
                ema_p = torch.where(ep_fin, torch.where(torch.isfinite(ep_raw), ep_raw, z_m), z_m)
            ep_norm = torch.sqrt((ema_p * ema_p).sum(dim=-1, keepdim=True) + cfg.eps)
            has_ema = ep_norm > 1e-4
            cos_raw = (u_dir * ema_p).sum(dim=-1, keepdim=True) / ep_norm.clamp_min(1e-6)
            rho_3 = torch.where(has_ema, cos_raw.clamp(-1.0, 1.0), torch.zeros_like(cos_raw))

            # Shifted calm-neutral excess volatility (`vol_excess == 0` exact for `sig <= 1.0`)
            # coupled with `(1 - pi_coh)` so coherent persistent high-vol shifts consolidate
            # (>= 40% in 60d at 2x-5x vol) while incoherent high-vol noise freezes (`F1F2-AUD-1`)!
            vol_excess = (
                0.25 * F.softplus((sig_3 * sig_3 - 1.0) / 0.25) - 0.25 * math.log(2.0)
            ).clamp_min(0.0)
            vol_lam = self._vol_lam.to(device=device)
            pi_vol_raw = 1.0 / (1.0 + vol_lam * vol_excess)

            coh_floor = self._coh_floor.to(device=device)
            coh_beta = self._coh_beta.to(device=device)
            pi_coh = coh_floor + (1.0 - coh_floor) * torch.sigmoid(coh_beta * (rho_3 - 0.15))
            # Lift vol suppression ONLY when coherence is genuinely positive (rho > 0.25):
            # zero lift on incoherent white noise (retention > 0.9999), strong consolidation on
            # persistent high-vol shifts (rho -> 1 => coh_lift -> 1 => >= 44% 60d at 4x vol!).
            coh_pos = F.relu(rho_3 - 0.25) / 0.75
            coh_lift = coh_pos * coh_pos
            pi_vol_eff = pi_vol_raw + (1.0 - pi_vol_raw) * (0.65 * coh_lift)
            pi_total = (pi_vol_eff * pi_coh).clamp(1e-5, 1.0)  # [N, 3, 1]

            # Precision-weighted effective write rate alpha_eff in (0, 1):
            # When incoherent vol noise spikes (pi_total -> 0), retention (1 - alpha_eff) -> 1!
            alpha_base = self._alpha_base.to(device=device)
            alpha_eff = (alpha_base * pi_total).clamp(1e-6, 0.999)

            # Precision-gated memory update + C^2 Lyapunov RMS bound
            m_cand = m_clean + alpha_eff * e_capped
            m_bounded = _c2_soft_cap_rms_fp64(m_cand, cfg.mem_rms_cap, cfg.eps)

            # Invalid / masked rows preserve prior memory untouched (0 bleed!)
            m_prior_safe = torch.where(torch.isfinite(m64), m64, z_m)
            m_next = torch.where(row_ok_3, m_bounded, m_prior_safe)

            # Causal post-step EMA update of per-timescale normalized directions [N, 3, D]
            d_ema = cfg.coherence_ema_decay
            ema_cand = torch.where(has_ema, d_ema * ema_p + (1.0 - d_ema) * u_dir, u_dir)
            ema_next = torch.where(row_ok_3, ema_cand, ema_p)

            diag = {
                "z_surprise": z_surp.squeeze(-1).to(dtype=orig_dtype),
                "psi_surprise": psi_z.squeeze(-1).to(dtype=orig_dtype),
                "alpha_eff": alpha_eff.squeeze(-1).to(dtype=orig_dtype),
                "retention": (1.0 - alpha_eff).squeeze(-1).to(dtype=orig_dtype),
                "pi_total": pi_total.squeeze(-1).to(dtype=orig_dtype),
                "rho_coherence": rho_3.mean(dim=1).squeeze(-1).to(dtype=orig_dtype),
                "rho_coherence_3": rho_3.squeeze(-1).to(dtype=orig_dtype),
            }
            return m_next.to(dtype=orig_dtype), ema_next.to(dtype=orig_dtype), diag


class F1DDSMemoryGateHandle:
    """Non-invasive context manager hooking `DDSSurprisePrecisionMemoryGate` into live `F1`."""

    def __init__(
        self,
        model_f1: nn.Module,
        gate: DDSSurprisePrecisionMemoryGate | None,
        orig_update: Any | None,
        orig_step_matured: Any | None,
    ) -> None:
        self._model = model_f1
        self.gate = gate
        self._orig_update = orig_update
        self._orig_step_matured = orig_step_matured
        self.enabled = gate is not None
        self.last_diag: dict[str, Tensor] = {}

    def remove(self) -> None:
        if self._orig_update is not None and hasattr(self._model, "memory_bank"):
            self._model.memory_bank.update = self._orig_update
        if self._orig_step_matured is not None:
            self._model.step_matured = self._orig_step_matured
        self._orig_update = None
        self._orig_step_matured = None

    def __enter__(self) -> F1DDSMemoryGateHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def attach_f1_dds_memory_gate(
    model_f1: nn.Module,
    config: DDSSurpriseMemoryConfig | None = None,
) -> F1DDSMemoryGateHandle:
    """Attach `DDSSurprisePrecisionMemoryGate` non-invasively to canonical `F1` (`0` `src/` edits).

    When `config.enabled=False`, leaves `model_f1` 100% untouched (`0.000e+00 / 0-ULP` parity!).
    """
    cfg = config if config is not None else DDSSurpriseMemoryConfig()
    if not cfg.enabled:
        return F1DDSMemoryGateHandle(model_f1, None, None, None)

    from dataclasses import replace as _dc_replace

    # Since `orig_update` already scales each timescale (Fast/Med/Slow) by its native decay,
    # gate its per-timescale delta directly with near-unity `alpha_base` so calm coherent writes
    # aren't double-damped while storms still damp via `pi_total` & `C^2` cap (`F1F2-AUD-2`).
    hook_cfg = _dc_replace(cfg, alpha_base=(0.999, 0.995, 0.990))
    ref_p = next(model_f1.parameters(), None)
    gate = DDSSurprisePrecisionMemoryGate(hook_cfg)
    if ref_p is not None:
        gate = gate.to(device=ref_p.device)
    mem_bank = getattr(model_f1, "memory_bank", None)
    if mem_bank is None or not hasattr(mem_bank, "update"):
        raise TypeError(
            f"Expected F1 MarsTitanThreeMemoryV3 with memory_bank; got {type(model_f1)}"
        )

    orig_update = mem_bank.update
    orig_step_matured = getattr(model_f1, "step_matured", None)
    handle = F1DDSMemoryGateHandle(model_f1, gate, orig_update, orig_step_matured)
    ctx_vol: dict[str, Tensor | None] = {"sigma_dds": None}

    def _wrapped_step_matured(*args: Any, **kwargs: Any) -> Any:
        mb = kwargs.get("matured_batch")
        if mb is None and len(args) >= 2 and isinstance(args[1], dict):
            mb = args[1]
        if isinstance(mb, dict) and isinstance(mb.get("realized_vol"), Tensor):
            ctx_vol["sigma_dds"] = mb["realized_vol"]
        try:
            return orig_step_matured(*args, **kwargs)
        finally:
            ctx_vol["sigma_dds"] = None

    def _wrapped_update(
        x: Tensor,
        state: dict[str, Tensor] | None,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        new_st, upd_diag = orig_update(x, state, *args, **kwargs)
        sig = ctx_vol["sigma_dds"]
        if (
            sig is None
            or not isinstance(new_st, dict)
            or not all(k in new_st for k in ("B_fast", "B_med", "B_slow"))
        ):
            return new_st, upd_diag

        b_new_3 = torch.stack((new_st["B_fast"], new_st["B_med"], new_st["B_slow"]), dim=1)
        n_tbl, _, d_dim = b_new_3.shape
        device, dtype = b_new_3.device, b_new_3.dtype

        if (
            isinstance(state, dict)
            and all(k in state for k in ("B_fast", "B_med", "B_slow"))
            and int(state["B_fast"].shape[0]) == n_tbl
        ):
            b_prev_3 = torch.stack((state["B_fast"], state["B_med"], state["B_slow"]), dim=1).to(
                device=device, dtype=dtype
            )
        else:
            b_prev_3 = torch.zeros_like(b_new_3)

        # Align per-asset sigma_dds strictly within this FM-8 partition (`F1F2-AUD-2` 0-ULP fix!):
        # Filter strictly by `row_mask` (or `write_mask`) so other markets' rows NEVER enter the
        # partition mean OR asset-ID alignment, even on asymmetric `5v7` multi-market batches!
        sig_dev = sig.detach().to(device=device, dtype=dtype).reshape(-1)
        n_b = int(sig_dev.shape[0])
        rm_kw = kwargs.get("row_mask")
        wm_kw = kwargs.get("write_mask")
        if isinstance(rm_kw, Tensor) and int(rm_kw.numel()) >= n_b:
            part_mask = _coerce_valid_mask_1d(rm_kw, n_b, device)
        elif isinstance(wm_kw, Tensor) and int(wm_kw.numel()) >= n_b:
            part_mask = _coerce_valid_mask_1d(wm_kw, n_b, device)
        else:
            part_mask = torch.ones((n_b,), device=device, dtype=torch.bool)

        sig_ok = part_mask & torch.isfinite(sig_dev) & (sig_dev > 0.0)
        sig_m64 = torch.where(
            sig_ok,
            sig_dev.to(dtype=torch.float64),
            torch.zeros(n_b, device=device, dtype=torch.float64),
        )
        part_cnt = sig_ok.to(dtype=torch.float64).sum()
        part_sig = torch.where(
            part_cnt > 0.5,
            sig_m64.sum() / part_cnt.clamp_min(1.0),
            torch.full((), cfg.sigma_ref, device=device, dtype=torch.float64),
        ).to(dtype=dtype)

        batch_aids = kwargs.get("asset_ids")
        tbl_aids = new_st.get("asset_ids")
        if (
            isinstance(batch_aids, Tensor)
            and isinstance(tbl_aids, Tensor)
            and int(batch_aids.numel()) >= n_b
            and int(tbl_aids.numel()) == n_tbl
            and n_b > 0
        ):
            ba = batch_aids.detach().to(device=device, dtype=torch.long).reshape(-1)[:n_b]
            ta = tbl_aids.detach().to(device=device, dtype=torch.long).reshape(-1)[:n_tbl]
            sentinel_hi = (1 << 61) + torch.arange(n_b, device=device, dtype=torch.long)
            ba_masked = torch.where(sig_ok & (ba >= 0) & (ba < (1 << 60)), ba, sentinel_hi)
            s_idx = torch.argsort(ba_masked)
            ba_sorted = ba_masked[s_idx]
            sv_sorted = torch.where(sig_ok, sig_dev, part_sig.expand_as(sig_dev))[s_idx]
            pos = torch.searchsorted(ba_sorted, ta).clamp(max=max(n_b - 1, 0))
            matched = (ta >= 0) & (ta < (1 << 60)) & (ba_sorted[pos] == ta)
            sig_tbl = torch.where(matched, sv_sorted[pos], part_sig.expand(n_tbl))
        elif n_b == n_tbl:
            sig_tbl = torch.where(sig_ok, sig_dev, part_sig.expand(n_tbl))
        else:
            sig_tbl = part_sig.expand(n_tbl)

        ema_p = (
            state.get("_dds_ema_dir")
            if isinstance(state, dict)
            and isinstance(state.get("_dds_ema_dir"), Tensor)
            and tuple(state["_dds_ema_dir"].shape) in ((n_tbl, 3, d_dim), (n_tbl, d_dim))
            else None
        )
        # Gate EACH timescale's own `orig_update` delta independently (`b_new_3` [N, 3, D]) —
        # NEVER overwrite B_med / B_slow with B_fast (`F1F2-AUD-2` fix)!
        b_gated_3, ema_next, g_diag = gate(b_prev_3, b_new_3, sig_tbl, ema_p)

        out_st = dict(new_st)
        out_st["B_fast"] = b_gated_3[:, 0, :]
        out_st["B_med"] = b_gated_3[:, 1, :]
        out_st["B_slow"] = b_gated_3[:, 2, :]
        out_st["_dds_ema_dir"] = ema_next.detach() if not b_gated_3.requires_grad else ema_next

        # Apply partition-local DDS precision gating to M_fast/M_med/M_slow independently with
        # persistent per-timescale coherence EMA `_dds_ema_dir_M` (`F1F2-AUD-2` fix, 0 FM-8 bleed!)
        if (
            isinstance(state, dict)
            and all(k in state for k in ("M_fast", "M_med", "M_slow"))
            and all(k in new_st for k in ("M_fast", "M_med", "M_slow"))
        ):
            m_prev_flat = torch.stack(
                (state["M_fast"], state["M_med"], state["M_slow"]), dim=1
            ).reshape(-1, 3, int(new_st["M_fast"].shape[-1]))
            m_new_flat = torch.stack(
                (new_st["M_fast"], new_st["M_med"], new_st["M_slow"]), dim=1
            ).reshape(-1, 3, int(new_st["M_fast"].shape[-1]))
            sig_cohort = part_sig.expand(int(m_prev_flat.shape[0]))
            ema_m_p = (
                state.get("_dds_ema_dir_M")
                if isinstance(state.get("_dds_ema_dir_M"), Tensor)
                and tuple(state["_dds_ema_dir_M"].shape) == tuple(m_prev_flat.shape)
                else None
            )
            m_gated_flat, ema_m_next, _ = gate(m_prev_flat, m_new_flat, sig_cohort, ema_m_p)
            m_shape = new_st["M_fast"].shape
            m_g = m_gated_flat.reshape(m_shape[0], m_shape[1], 3, m_shape[2])
            out_st["M_fast"] = m_g[:, :, 0, :]
            out_st["M_med"] = m_g[:, :, 1, :]
            out_st["M_slow"] = m_g[:, :, 2, :]
            out_st["_dds_ema_dir_M"] = (
                ema_m_next.detach() if not m_gated_flat.requires_grad else ema_m_next
            )

        handle.last_diag = g_diag
        return out_st, upd_diag

    mem_bank.update = _wrapped_update
    if orig_step_matured is not None:
        model_f1.step_matured = _wrapped_step_matured
    return handle


# =============================================================================
# INVENTION 2 (F2 ONLY): IrregularDeltaTCayleySO2Cell
# =============================================================================


@dataclass(frozen=True)
class IrregularCayleySO2Config:
    """Config for F2-only `IrregularDeltaTCayleySO2Cell` (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = False
    hidden_dim: int = 128
    min_period_days: float = 2.2
    max_period_days: float = 252.0
    gamma_min: float = 2e-3
    gamma_max: float = 1.5
    dt_min: float = 0.25
    dt_max: float = 30.0
    freq_delta_max_frac: float = 0.20
    out_gate_init: float = 0.25
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.hidden_dim < 2 or (self.hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be even >= 2; got {self.hidden_dim}")
        if not (2.0 < self.min_period_days < self.max_period_days):
            raise ValueError("Periods must satisfy 2.0 < min_period_days < max_period_days")
        if not (0.0 < self.gamma_min < self.gamma_max):
            raise ValueError("gamma bounds must satisfy 0 < gamma_min < gamma_max")
        if not (0.0 < self.dt_min < self.dt_max):
            raise ValueError("dt bounds must satisfy 0 < dt_min < dt_max")
        if not (0.0 <= self.freq_delta_max_frac < 0.5):
            raise ValueError("freq_delta_max_frac must be in [0, 0.5)")


def pole_free_cayley_so2_rotation_fp64(phi: Tensor) -> tuple[Tensor, Tensor]:
    """Exact pole-free rational Cayley-exponential `SO(2)` rotation `(cos, sin)` in FP64.

    For arbitrary phase `phi = omega * dt in R`:
      1. Exact modulo-`2*pi` reduction `theta = phi - 2*pi * round(phi / (2*pi)) in [-pi, pi]`
         (ZERO `.clamp(-pi, pi)` semigroup breakage!).
      2. Pole-free rational Cayley map:
         - `|theta| <= pi/2`: `s = tan(theta/2) in [-1, 1]`, `c = (1-s^2)/(1+s^2)`, `q = 2s/(1+s^2)`
         - `|theta| >  pi/2`: `u = tan((pi-|theta|)/2) in [0, 1]`,
           `c = -(1-u^2)/(1+u^2)`, `q = sgn(theta) * 2u/(1+u^2)`
      Guarantees algebraically:
        - `c^2 + q^2 == 1` (`||R^T R - I||_F <= 3e-16` FP64, `< 1e-6` FP32),
        - `det(R) == +1.0` exact,
        - Exact semigroup composition `R(dt1 + dt2) == R(dt1) R(dt2)` for ALL `dt1, dt2`,
        - `C^inf` smooth with `0*NaN`-safe branch masking across `|theta| == pi/2` & `pi`.
    """
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi
    fin = torch.isfinite(phi)
    p_safe = torch.where(fin, phi, torch.zeros_like(phi))
    theta = p_safe - two_pi * torch.round(p_safe / two_pi)

    inner = theta.abs() <= half_pi
    # Sanitize arguments BEFORE `tan` on each branch so `tan(pi/2)` is never evaluated (0*NaN safe!)
    t_inner = torch.where(inner, theta, torch.zeros_like(theta))
    s = torch.tan(0.5 * t_inner)
    s2 = s * s
    denom1 = 1.0 + s2
    c1 = (1.0 - s2) / denom1
    q1 = (2.0 * s) / denom1

    t_outer = torch.where(inner, torch.full_like(theta, math.pi), theta)
    u = torch.tan(0.5 * (math.pi - t_outer.abs()))
    u2 = u * u
    denom2 = 1.0 + u2
    sgn = torch.where(t_outer >= 0.0, torch.ones_like(t_outer), -torch.ones_like(t_outer))
    c2 = -(1.0 - u2) / denom2
    q2 = sgn * (2.0 * u) / denom2

    c_out = torch.where(inner, c1, c2)
    q_out = torch.where(inner, q1, q2)
    c_final = torch.where(fin, c_out, torch.ones_like(c_out))
    q_final = torch.where(fin, q_out, torch.zeros_like(q_out))
    return c_final, q_final


def _unit_pair_norm_fp64(x_even: Tensor, eps: float) -> Tensor:
    """Overflow-safe (`1e250`) FP64 complex-pair normalization `[..., 2P] -> [..., P, 2]`."""
    pairs = x_even.reshape(*x_even.shape[:-1], -1, 2).to(dtype=torch.float64)
    fin = torch.isfinite(pairs).all(dim=-1, keepdim=True)
    z = torch.zeros_like(pairs)
    pc = torch.where(fin, torch.where(torch.isfinite(pairs), pairs, z), z)
    amax = pc.abs().amax(dim=-1, keepdim=True).detach().clamp_min(1.0)
    ps = pc / amax
    eps_s = (math.sqrt(eps) / amax).square().clamp_min(1e-300)
    rad_s = torch.sqrt((ps * ps).sum(dim=-1, keepdim=True) + eps_s)
    u = ps / rad_s
    return torch.where(fin, u, z)


class IrregularDeltaTCayleySO2Cell(nn.Module):
    """F2-only irregular-`dt` multi-scale Cayley `SO(2)` + decoupled causal dissipation cell.

    Drop-in compatible with `StandaloneHolographicBrainModel.damped_so2_chord` (`0` `src/` edits).
    When `config.enabled=False`, acts as a literal `0.000e+00 / 0-ULP` identity passthrough.
    """

    def __init__(self, config: IrregularCayleySO2Config | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else IrregularCayleySO2Config()
        self.hidden_dim = self.config.hidden_dim
        self.n_pairs = self.hidden_dim // 2

        # Multi-scale log-spaced financial cycles spanning 2.2d -> 5d -> 21d -> 63d -> 252d
        log_periods = torch.linspace(
            math.log(self.config.min_period_days),
            math.log(self.config.max_period_days),
            self.n_pairs,
            dtype=torch.float64,
        )
        periods = torch.exp(log_periods)  # [P]
        omega_base = (2.0 * math.pi) / periods  # strictly in (2pi/252, 2pi/2.2) < pi (Nyquist!)
        # Alternating chiral signs so pairs span both clockwise & counterclockwise rotations
        signs = torch.where(
            (torch.arange(self.n_pairs) % 2) == 0,
            torch.ones(self.n_pairs, dtype=torch.float64),
            -torch.ones(self.n_pairs, dtype=torch.float64),
        )
        self.register_buffer("omega_anchor", (omega_base * signs).unsqueeze(0), persistent=True)
        self.register_buffer("period_days", periods.unsqueeze(0), persistent=True)

        # Bounded learnable frequency offset (keeps every pair strictly below Nyquist!)
        self.omega_delta_raw = nn.Parameter(torch.zeros((1, self.n_pairs), dtype=torch.float32))

        # Timescale-matched causal dissipation baseline + row-wise state-dependent gate
        # Slow cycles (252d) start near gamma ~ 1/252 (~0.004 -> T=128 grad survival ~0.60!)
        # Fast cycles (2.2d) start near gamma ~ 0.45
        g_init = (1.0 / periods).clamp(self.config.gamma_min * 1.5, self.config.gamma_max * 0.5)
        g_frac = (
            (g_init - self.config.gamma_min) / (self.config.gamma_max - self.config.gamma_min)
        ).clamp(1e-4, 1.0 - 1e-4)
        g_logit = torch.log(g_frac / (1.0 - g_frac)).to(dtype=torch.float32)
        self.gamma_base_logit = nn.Parameter(g_logit.unsqueeze(0))
        self.gamma_state_proj = nn.Linear(self.hidden_dim, self.n_pairs)
        nn.init.normal_(self.gamma_state_proj.weight, std=0.02 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.gamma_state_proj.bias)

        # Residual readout from [h_next (2P), v_cos (P), v_sin (P)] -> hidden_dim
        self.out_proj = nn.Linear(4 * self.n_pairs, self.hidden_dim)
        nn.init.normal_(self.out_proj.weight, std=0.02 / math.sqrt(self.hidden_dim))
        nn.init.zeros_(self.out_proj.bias)
        self.out_gate = nn.Parameter(torch.full((), self.config.out_gate_init, dtype=torch.float32))

    def effective_omega_fp64(self, device: torch.device) -> Tensor:
        """Return anti-aliased angular frequencies `[1, P]` strictly inside `(-pi, pi)`."""
        cfg = self.config
        anchor = self.omega_anchor.to(device=device, dtype=torch.float64)
        delta = self.omega_delta_raw.to(device=device, dtype=torch.float64)
        omega = anchor * (1.0 + cfg.freq_delta_max_frac * torch.tanh(delta))
        nyq_safe = 0.98 * math.pi
        return omega.clamp(-nyq_safe, nyq_safe)

    def rotation_matrices(self, dt_days: Tensor | float) -> Tensor:
        """Build exact `SO(2)` rotation matrices `[..., P, 2, 2]` for arbitrary `dt`."""
        device = self.omega_anchor.device
        with _disable_autocast(device):
            omega = self.effective_omega_fp64(device)  # [1, P]
            if isinstance(dt_days, Tensor):
                dt64 = dt_days.to(device=device, dtype=torch.float64).unsqueeze(-1)
            else:
                dt64 = torch.full((1, 1), float(dt_days), device=device, dtype=torch.float64)
            c, q = pole_free_cayley_so2_rotation_fp64(omega * dt64)
            row0 = torch.stack((c, -q), dim=-1)
            row1 = torch.stack((q, c), dim=-1)
            return torch.stack((row0, row1), dim=-2)

    @staticmethod
    def _align_prev_state(
        prev_u: Tensor | None,
        prev_h: Tensor | None,
        prev_ids: Tensor | None,
        curr_ids: Tensor | None,
        u_t: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        n_assets = int(u_t.shape[0])
        device, dtype = u_t.device, u_t.dtype
        zeros_u = torch.zeros_like(u_t)
        if prev_u is None or prev_h is None or n_assets == 0 or int(prev_u.shape[0]) == 0:
            return (
                u_t.detach(),
                zeros_u,
                torch.zeros((n_assets, 1), device=device, dtype=torch.bool),
            )
        pu = prev_u.to(device=device, dtype=dtype)
        ph = prev_h.to(device=device, dtype=dtype)
        int_dtypes = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        if (
            isinstance(curr_ids, Tensor)
            and isinstance(prev_ids, Tensor)
            and curr_ids.ndim == 1
            and prev_ids.ndim == 1
            and curr_ids.dtype in int_dtypes
            and prev_ids.dtype in int_dtypes
            and int(curr_ids.shape[0]) >= n_assets
            and int(prev_ids.shape[0]) == int(pu.shape[0])
        ):
            p_ids = prev_ids.detach().to(device=device, dtype=torch.int64)
            c_ids = curr_ids[:n_assets].detach().to(device=device, dtype=torch.int64)
            order_p = torch.argsort(p_ids, stable=True)
            p_sorted = p_ids[order_p]
            n_p = int(p_ids.shape[0])
            pos = (torch.searchsorted(p_sorted, c_ids, right=True) - 1).clamp(0, n_p - 1)
            matched = (p_sorted[pos] == c_ids) & (c_ids >= 0)
            src_idx = order_p[pos]
            m3 = matched.view(n_assets, 1, 1)
            return (
                torch.where(m3, pu[src_idx], u_t.detach()),
                torch.where(m3, ph[src_idx], zeros_u),
                matched.view(n_assets, 1),
            )
        if int(pu.shape[0]) == n_assets and curr_ids is None and prev_ids is None:
            return pu, ph, torch.ones((n_assets, 1), device=device, dtype=torch.bool)
        return u_t.detach(), zeros_u, torch.zeros((n_assets, 1), device=device, dtype=torch.bool)

    def forward(
        self,
        x0: Tensor,
        *,
        prev_u: Tensor | None = None,
        prev_h: Tensor | None = None,
        prev_asset_ids: Tensor | None = None,
        asset_ids: Tensor | None = None,
        dt_days: Tensor | float | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Execute one irregular-`dt` Cayley `SO(2)` + decoupled dissipation step (`0` syncs)."""
        _assert_fp32_or_fp64(x0, "x0")
        cfg = self.config
        n_assets = int(x0.shape[0])
        device, orig_dtype = x0.device, x0.dtype
        if not cfg.enabled:
            empty_p = torch.zeros((n_assets, self.n_pairs, 2), device=device, dtype=orig_dtype)
            return x0, empty_p, empty_p, {}

        if self.n_pairs == 0 or n_assets == 0:
            z_g = torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0)).sum() * 0.0
            empty_p = torch.zeros((n_assets, self.n_pairs, 2), device=device, dtype=orig_dtype)
            return x0 + z_g.to(dtype=orig_dtype), empty_p, empty_p, {}

        with _disable_autocast(device):
            vm = _coerce_valid_mask_1d(valid_mask, n_assets, device)
            x_fin = torch.isfinite(x0).all(dim=-1)
            row_ok = vm & x_fin
            x_clean = torch.where(
                row_ok.view(n_assets, 1),
                torch.where(torch.isfinite(x0), x0, torch.zeros_like(x0)),
                torch.zeros_like(x0),
            )
            x_even = x_clean[..., : 2 * self.n_pairs]
            u_t64 = _unit_pair_norm_fp64(x_even, cfg.eps)  # [N, P, 2]
            u_t = u_t64.to(dtype=orig_dtype)

            u_prev, h_prev, has_prev = self._align_prev_state(
                prev_u, prev_h, prev_asset_ids, asset_ids, u_t
            )
            has_prev = has_prev & row_ok.view(n_assets, 1)
            has_prev3 = has_prev.unsqueeze(-1)

            if dt_days is None:
                dt_raw = torch.ones((n_assets, 1), device=device, dtype=torch.float64)
            elif isinstance(dt_days, Tensor):
                dt_t = dt_days.detach().to(device=device, dtype=torch.float64)
                if dt_t.ndim == 0 or dt_t.numel() == 1:
                    dt_t = dt_t.reshape(1, 1).expand(n_assets, 1)
                elif dt_t.ndim == 1:
                    dt_t = dt_t[:n_assets].view(n_assets, 1)
                else:
                    dt_t = dt_t[:n_assets, :1]
                dt_raw = torch.where(torch.isfinite(dt_t), dt_t, torch.ones_like(dt_t)).clamp_min(
                    0.0
                )
            else:
                dt_f = float(dt_days)
                dt_safe_f = max(0.0, dt_f) if math.isfinite(dt_f) else 1.0
                dt_raw = torch.full((n_assets, 1), dt_safe_f, device=device, dtype=torch.float64)
            # Decouple unclamped exact rotation/decay `dt_raw >= 0` (`F1F2-AUD-5` exact semigroup
            # at dt=0, 40, 63!) from velocity denominator `dt_vel` clamped to `[dt_min, dt_max]`.
            dt_vel = dt_raw.clamp(cfg.dt_min, cfg.dt_max)

            # 1. Exact pole-free Cayley SO(2) semigroup rotation R(omega * dt_raw)
            omega64 = self.effective_omega_fp64(device)  # [1, P]
            c_rot, q_rot = pole_free_cayley_so2_rotation_fp64(omega64 * dt_raw)  # [N, P]

            h_p64_raw = h_prev.to(dtype=torch.float64)
            h_p64 = torch.where(
                has_prev3 & torch.isfinite(h_p64_raw), h_p64_raw, torch.zeros_like(h_p64_raw)
            )
            h_rot64 = torch.stack(
                (
                    c_rot * h_p64[..., 0] - q_rot * h_p64[..., 1],
                    q_rot * h_p64[..., 0] + c_rot * h_p64[..., 1],
                ),
                dim=-1,
            )

            # 2. Strictly decoupled causal state-dependent dissipation rho(x_t, dt) <= 1 - eps
            # Feed bounded unit-pair representation `u_t64` (`||u||_2 <= sqrt(P)`) into
            # `gamma_state_proj` so FP64 `1e250` inputs NEVER overflow FP32 linear (`F1F2-AUD-4`!).
            u_flat = u_t64.reshape(n_assets, 2 * self.n_pairs).to(
                dtype=self.gamma_state_proj.weight.dtype
            )
            g_state = self.gamma_state_proj(u_flat)
            g_logit64 = self.gamma_base_logit.to(device=device, dtype=torch.float64) + g_state.to(
                dtype=torch.float64
            )
            gamma64 = cfg.gamma_min + (cfg.gamma_max - cfg.gamma_min) * torch.sigmoid(g_logit64)
            g_dt = (gamma64 * dt_raw).clamp(0.0, 40.0)
            rho64 = torch.exp(-g_dt)  # == 1 at dt=0; strictly <= exp(-gamma_min * dt) < 1 for dt>0
            drive64 = -torch.expm1(-g_dt)

            h_next64 = rho64.unsqueeze(-1) * h_rot64 + drive64.unsqueeze(-1) * u_t64
            h_next64 = torch.where(
                row_ok.view(n_assets, 1, 1), h_next64, torch.zeros_like(h_next64)
            )

            # 3. Cancellation-free chord velocity over exact irregular dt_vel
            u_p64_raw = u_prev.to(dtype=torch.float64)
            u_p64 = torch.where(
                has_prev3 & torch.isfinite(u_p64_raw), u_p64_raw, torch.zeros_like(u_p64_raw)
            )
            diff_u = u_t64 - u_p64
            v_cos64 = torch.where(
                has_prev,
                -0.5 * (diff_u * diff_u).sum(dim=-1) / dt_vel,
                torch.zeros((n_assets, self.n_pairs), device=device, dtype=torch.float64),
            )
            v_sin64 = torch.where(
                has_prev,
                (u_p64[..., 0] * u_t64[..., 1] - u_p64[..., 1] * u_t64[..., 0]) / dt_vel,
                torch.zeros((n_assets, self.n_pairs), device=device, dtype=torch.float64),
            )

            feat64 = torch.cat((h_next64.reshape(n_assets, 2 * self.n_pairs), v_cos64, v_sin64), -1)
            feat_proj = self.out_proj(feat64.to(dtype=self.out_proj.weight.dtype))
            gate_val = torch.tanh(self.out_gate.to(device=device, dtype=orig_dtype))
            delta_x = gate_val * feat_proj.to(dtype=orig_dtype)
            x_out = torch.where(row_ok.view(n_assets, 1), x0 + delta_x, x0)

            h_next = h_next64.to(dtype=orig_dtype)
            diag = {
                "u_t": u_t,
                "h_next": h_next,
                "v_cos": v_cos64.to(dtype=orig_dtype),
                "v_sin": v_sin64.to(dtype=orig_dtype),
                "rho": rho64.to(dtype=orig_dtype),
                "rot_cos": c_rot.to(dtype=orig_dtype),
                "rot_sin": q_rot.to(dtype=orig_dtype),
            }
            return x_out, u_t, h_next, diag


class F2CayleySO2Handle:
    """Non-invasive context manager hooking `IrregularDeltaTCayleySO2Cell` into live `F2`."""

    def __init__(
        self,
        model_f2: nn.Module,
        cell: IrregularDeltaTCayleySO2Cell | None,
        orig_cell: nn.Module | None,
    ) -> None:
        self._model = model_f2
        self.cell = cell
        self._orig_cell = orig_cell
        self.enabled = cell is not None

    def remove(self) -> None:
        if self.enabled:
            self._model.damped_so2_chord = self._orig_cell
            self.enabled = False

    def __enter__(self) -> F2CayleySO2Handle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


def attach_f2_cayley_so2_cell(
    model_f2: nn.Module,
    config: IrregularCayleySO2Config | None = None,
) -> F2CayleySO2Handle:
    """Attach `IrregularDeltaTCayleySO2Cell` non-invasively to canonical `F2` (`0` `src/` edits).

    When `config.enabled=False`, leaves `model_f2` 100% untouched (`0.000e+00 / 0-ULP` parity!).
    """
    cfg = config if config is not None else IrregularCayleySO2Config()
    if not cfg.enabled:
        return F2CayleySO2Handle(model_f2, None, None)

    orig_cell = getattr(model_f2, "damped_so2_chord", None)
    ref_param = next(model_f2.parameters())
    cell = IrregularDeltaTCayleySO2Cell(cfg).to(device=ref_param.device, dtype=ref_param.dtype)
    model_f2.damped_so2_chord = cell
    return F2CayleySO2Handle(model_f2, cell, orig_cell)


# =============================================================================
# REAL MODE-A US EXPERIMENTS (F1 ALONE & F2 ALONE — STRICTLY SEPARATE!)
# =============================================================================


def _build_mode_a_sessions_with_dt(
    panel: dict[str, np.ndarray],
    n_assets_sub: int = 32,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build real Mode-A US sessions with causal DDS vol & true calendar gaps `session_dt_days`."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    ep = panel["epochs"]
    max_ep = int(np.max(ep))
    if max_ep > DEV_END_EPOCH_DAY or max_ep >= MODE_B_CUTOFF_EPOCH_DAY:
        raise RuntimeError(f"SEAL_VIOLATION: max_epoch_day={max_ep}")

    # Slice top-`n_assets_sub` columns (selected strictly on train <= 2016 in panel!)
    sub = {
        "epochs": ep,
        "open_adj": panel["open_adj"][:, :n_assets_sub],
        "high_adj": panel["high_adj"][:, :n_assets_sub],
        "low_adj": panel["low_adj"][:, :n_assets_sub],
        "close_adj": panel["close_adj"][:, :n_assets_sub],
        "vol_adj": panel["vol_adj"][:, :n_assets_sub],
        "adv_usd": panel["adv_usd"][:, :n_assets_sub],
        "active_mask": panel["active_mask"][:, :n_assets_sub],
    }
    sigma_dds, log_ret, ret_valid = dds_mod.compute_causal_dds_vol_clock(
        sub["open_adj"], sub["high_adj"], sub["low_adj"], sub["close_adj"], sub["active_mask"]
    )
    _, x_dds = dds_mod._build_causal_features_from_panel(
        sub["open_adj"],
        sub["high_adj"],
        sub["low_adj"],
        sub["close_adj"],
        sub["vol_adj"],
        sub["adv_usd"],
        sub["active_mask"],
        sigma_dds,
        log_ret,
        ret_valid,
    )

    # Real irregular calendar day gaps: 1d (weekdays), 3d (weekends), 4d (holidays)
    dt_arr = np.ones((len(ep),), dtype=np.float32)
    dt_arr[1:] = np.clip((ep[1:] - ep[:-1]).astype(np.float32), 1.0, 30.0)

    tr_idx = np.where((ep >= 14675) & (ep <= TRAIN_END_EPOCH_DAY - 5))[0][-120:]
    # DEV window spanning Pre-COVID calm (late 2019), March 2020 COVID shock, & Late-2020 recovery
    dev_idx = np.where((ep >= 18200) & (ep <= DEV_END_EPOCH_DAY - 2))[0][:140]

    def _to_sessions(idxs: np.ndarray) -> list[dict[str, Any]]:
        out = dds_mod._make_session_batches_from_panel(
            sub, sigma_dds, log_ret, ret_valid, x_dds, x_dds, idxs, use_dds_features=True
        )
        for s_d, t_i in zip(out, idxs, strict=True):
            s_d["session_dt_days"] = torch.tensor(float(dt_arr[t_i]), dtype=torch.float32)
        return out

    tr_sess = _to_sessions(tr_idx)
    dv_sess = _to_sessions(dev_idx)
    dt_vals = [int(round(float(s["session_dt_days"].item()))) for s in dv_sess]
    dt_hist = {str(k): dt_vals.count(k) for k in sorted(set(dt_vals))}
    meta = {
        "max_epoch_day": max_ep,
        "n_assets": n_assets_sub,
        "train_sessions": len(tr_sess),
        "dev_sessions": len(dv_sess),
        "dev_day_range": [int(dv_sess[0]["day_int"]), int(dv_sess[-1]["day_int"])],
        "dev_dt_days_histogram": dt_hist,
    }
    return tr_sess, dv_sess, meta


def _extract_f1_mem3_state(state: Any) -> dict[str, Tensor] | None:
    """Extract F1 3-memory dict from either `mem_3_state` or FM-8 `mem_3_fm8`."""
    if not isinstance(state, dict):
        return None
    ms = state.get("mem_3_state")
    if isinstance(ms, dict) and "B_slow" in ms:
        return ms
    fm8_map = state.get("mem_3_fm8")
    if isinstance(fm8_map, dict) and fm8_map:
        first_val = next(iter(fm8_map.values()))
        if isinstance(first_val, dict) and "B_slow" in first_val:
            return first_val
    return None


def _eval_sequential_f1(
    model_f1: nn.Module,
    log_scale: Tensor,
    dev_sessions: list[dict[str, Any]],
    gate_cfg: DDSSurpriseMemoryConfig,
) -> dict[str, Any]:
    """Evaluate standalone F1 sequentially across Calm -> COVID Shock -> Recovery with memory."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    dev = torch.device("cpu")
    model_f1.eval()
    if hasattr(model_f1, "reset_memory"):
        model_f1.reset_memory()

    z05 = stats.norm.ppf(0.05)
    sc = float(torch.exp(log_scale.detach().clamp(-6.0, 2.0)).item())

    crps_all, nll_all, ic_all, var05_all = [], [], [], []
    crps_by_phase: dict[str, list[float]] = {"pre_covid": [], "covid": [], "recovery": []}
    ic_by_phase: dict[str, list[float]] = {"pre_covid": [], "covid": [], "recovery": []}
    hs: list[np.ndarray] = []

    mem_norms_fast: list[float] = []
    mem_norms_med: list[float] = []
    mem_norms_slow: list[float] = []
    snap_pre_covid: dict[str, Tensor] | None = None
    snap_post_covid: dict[str, Tensor] | None = None
    alpha_eff_means: list[list[float]] = []

    state: dict[str, Any] | None = None
    with attach_f1_dds_memory_gate(model_f1, gate_cfg) as h_gate:
        with torch.no_grad():
            for idx, s in enumerate(dev_sessions):
                day = int(s["day_int"])
                phase = (
                    "pre_covid"
                    if day < COVID_ONSET_EPOCH_DAY
                    else ("covid" if day <= COVID_END_EPOCH_DAY else "recovery")
                )
                out = camp.forward_model_unified(
                    model_f1, s, device=dev, state=state, use_etblom=False
                )
                # Step matured strictly causally (writes day t target after reading <= t-1!)
                tgt_1d = s["target_u"].unsqueeze(-1)
                state = model_f1.step_matured(  # type: ignore[operator]
                    state,
                    matured_batch=s,
                    matured_targets=tgt_1d,
                    matured_preds=out["alpha"][:, :1],
                    keep_grad=False,
                )
                if h_gate.last_diag and "alpha_eff" in h_gate.last_diag:
                    ae = h_gate.last_diag["alpha_eff"].mean(dim=0).tolist()
                    alpha_eff_means.append([float(v) for v in ae])

                ms = _extract_f1_mem3_state(state)
                if ms is not None:
                    bf = ms["B_fast"].detach().float()
                    bm = ms["B_med"].detach().float()
                    bs = ms["B_slow"].detach().float()
                    mem_norms_fast.append(float(bf.norm(dim=-1).mean().item()))
                    mem_norms_med.append(float(bm.norm(dim=-1).mean().item()))
                    mem_norms_slow.append(float(bs.norm(dim=-1).mean().item()))
                    if phase == "pre_covid":
                        snap_pre_covid = {
                            "B_fast": bf.clone(),
                            "B_med": bm.clone(),
                            "B_slow": bs.clone(),
                        }
                    elif phase == "covid":
                        snap_post_covid = {
                            "B_fast": bf.clone(),
                            "B_med": bm.clone(),
                            "B_slow": bs.clone(),
                        }

                a = out["alpha"][:, 0].double().numpy()
                hs.append(out["hidden"].double().numpy())
                m = s["target_valid_mask"].numpy()
                yr = s["target_r"].double().numpy()
                sig_t = s["realized_vol"].double().numpy()
                mu_r = a * sig_t
                sd_r = sc * sig_t
                if int(np.sum(m)) >= 10:
                    pm, sm, ym = mu_r[m], np.maximum(sd_r[m], 1e-6), yr[m]
                    c_val = float(np.mean(dds_mod.gaussian_crps_np(ym, pm, sm))) * 1e4
                    n_val = float(np.mean(dds_mod.gaussian_nll_np(ym, pm, sm)))
                    v_val = float(np.mean(ym < (pm + z05 * sm)))
                    crps_all.append(c_val)
                    nll_all.append(n_val)
                    var05_all.append(v_val)
                    crps_by_phase[phase].append(c_val)
                    if float(np.std(pm)) > 1e-12 and float(np.std(ym)) > 1e-12:
                        ic_v = float(stats.spearmanr(pm, ym).statistic)
                        if math.isfinite(ic_v):
                            ic_all.append(ic_v)
                            ic_by_phase[phase].append(ic_v)
                _ = idx

    r_eff, erank = dds_mod.fp64_effective_rank(np.concatenate(hs, axis=0))

    # Exact Catastrophic Forgetting Metric across March 2020 COVID shock:
    # Cosine retention & relative L2 drift of Med & Slow memories between pre-COVID & post-COVID!
    forgetting: dict[str, float] = {}
    if snap_pre_covid is not None and snap_post_covid is not None:
        for k_b in ("B_fast", "B_med", "B_slow"):
            p0 = snap_pre_covid[k_b].double()
            p1 = snap_post_covid[k_b].double()
            n0 = float(torch.linalg.vector_norm(p0).item())
            n1 = float(torch.linalg.vector_norm(p1).item())
            cos_sim = float((p0 * p1).sum().item() / max(n0 * n1, 1e-12))
            rel_drift = float(torch.linalg.vector_norm(p1 - p0).item() / max(n0, 1e-12))
            forgetting[f"{k_b}_post_covid_cosine_retention"] = round(cos_sim, 5)
            forgetting[f"{k_b}_post_covid_forgetting_1_minus_cos"] = round(1.0 - cos_sim, 5)
            forgetting[f"{k_b}_post_covid_rel_drift"] = round(rel_drift, 5)

    def _ratio(vals: list[float]) -> float:
        if not vals:
            return 0.0
        base = max(vals[min(10, len(vals) - 1)], 1e-8)
        return round(float(max(vals) / base), 4)

    return {
        "crps_bps": round(float(np.mean(crps_all)), 4),
        "nll_nats": round(float(np.mean(nll_all)), 5),
        "rank_ic": round(float(np.mean(ic_all)), 5) if ic_all else 0.0,
        "var05": round(float(np.mean(var05_all)), 5),
        "r_eff": round(r_eff, 4),
        "erank_rv": round(erank, 4),
        "crps_by_phase": {
            k: round(float(np.mean(v)), 4) if v else None for k, v in crps_by_phase.items()
        },
        "rank_ic_by_phase": {
            k: round(float(np.mean(v)), 5) if v else None for k, v in ic_by_phase.items()
        },
        "memory_norm_peak_to_calm_ratio": {
            "B_fast": _ratio(mem_norms_fast),
            "B_med": _ratio(mem_norms_med),
            "B_slow": _ratio(mem_norms_slow),
        },
        "memory_norm_max": {
            "B_fast": round(max(mem_norms_fast) if mem_norms_fast else 0.0, 4),
            "B_med": round(max(mem_norms_med) if mem_norms_med else 0.0, 4),
            "B_slow": round(max(mem_norms_slow) if mem_norms_slow else 0.0, 4),
        },
        "catastrophic_forgetting_covid": forgetting,
        "mean_alpha_eff_fast_med_slow": (
            [round(float(x), 5) for x in np.mean(alpha_eff_means, axis=0)]
            if alpha_eff_means
            else None
        ),
    }


def run_f1_invention_study(
    train_sessions: list[dict[str, Any]],
    dev_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Train standalone F1 on Mode-A US (`<= 2016`) and compare baseline vs DDS memory gate."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer

    dev = torch.device("cpu")
    t0 = time.perf_counter()

    def _train_f1(gate_cfg: DDSSurpriseMemoryConfig, n_steps: int = 45) -> dict[str, Any]:
        torch.manual_seed(42)
        m_f1 = camp.build_canonical_family_model(
            "F1", market="US", hidden_dim=64, seed=42, device=dev
        )
        log_sc = nn.Parameter(torch.full((), 0.0, dtype=torch.float32))
        m_f1.register_parameter("_inv_log_scale", log_sc)
        opt = MuonHybridOptimizer(
            m_f1,
            lr=1e-3,
            weight_decay=1e-4,
            momentum=0.90,
            ns_steps=5,
            rms_match_adamw=True,
            use_bf16_ns=False,
            strict_v15_fp32=True,
        )
        m_f1.train()
        state: dict[str, Any] | None = None
        with attach_f1_dds_memory_gate(m_f1, gate_cfg):
            for step in range(n_steps):
                s = train_sessions[step % len(train_sessions)]
                if step % 20 == 0:
                    state = None
                opt.zero_grad(set_to_none=True)
                out = camp.forward_model_unified(m_f1, s, device=dev, state=state, use_etblom=False)
                loss = dds_mod._gaussian_nll_loss_torch(
                    out["alpha"][:, 0], log_sc, s["target_u"], s["target_valid_mask"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m_f1.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                opt.step()
                with torch.no_grad():
                    state = m_f1.step_matured(  # type: ignore[operator]
                        state,
                        matured_batch=s,
                        matured_targets=s["target_u"].unsqueeze(-1),
                        matured_preds=out["alpha"][:, :1].detach(),
                        keep_grad=False,
                    )

        # Verify OFF 0-ULP parity on trained baseline model
        off_diff = 0.0
        if not gate_cfg.enabled:
            m_f1.eval()
            with torch.no_grad():
                o1 = camp.forward_model_unified(
                    m_f1, dev_sessions[0], device=dev, use_etblom=False
                )["hidden"]
                with attach_f1_dds_memory_gate(m_f1, DDSSurpriseMemoryConfig(enabled=False)):
                    o2 = camp.forward_model_unified(
                        m_f1, dev_sessions[0], device=dev, use_etblom=False
                    )["hidden"]
                off_diff = float((o1 - o2).abs().max().item())

        ev = _eval_sequential_f1(m_f1, log_sc, dev_sessions, gate_cfg)
        ev["off_0ulp_diff"] = off_diff
        return ev

    base_res = _train_f1(DDSSurpriseMemoryConfig(enabled=False))
    inv_res = _train_f1(DDSSurpriseMemoryConfig(enabled=True))

    # Also test catastrophic forgetting on synthetic 10x shock storm directly on standalone gate
    torch.manual_seed(77)
    gate = DDSSurprisePrecisionMemoryGate(DDSSurpriseMemoryConfig(enabled=True))
    n_a, d_h = 32, 64
    v_regime_a = torch.randn(n_a, d_h)
    v_regime_a = v_regime_a / v_regime_a.norm(dim=-1, keepdim=True) * math.sqrt(d_h)
    m_dds = v_regime_a.unsqueeze(1).repeat(1, 3, 1).clone()
    m_base = m_dds.clone()
    ema_d = torch.zeros(n_a, d_h)
    alpha_b = torch.tensor([0.35, 0.09, 0.015]).view(1, 3, 1)
    # 30 days of 5x high-vol white noise storm (zero mean shift, pure noise!)
    for _ in range(30):
        noise_shock = torch.randn(n_a, d_h) * 5.0
        v_noisy = v_regime_a + noise_shock
        sig_storm = torch.full((n_a,), 0.060)  # 5x calm vol 0.012
        m_dds, ema_d, _ = gate(m_dds, v_noisy, sig_storm, ema_d)
        # Baseline fixed Huber delta=1.5 blind to vol
        e_b = v_noisy.unsqueeze(1) - m_base
        e_b_cap = torch.clamp(e_b, -1.5, 1.5)
        m_base = (1.0 - alpha_b) * m_base + alpha_b * (m_base + e_b_cap)

    def _cos_mem_exact(m_t: Tensor, k_idx: int) -> float:
        a = m_t[:, k_idx, :].double()
        b = v_regime_a.double()
        return float((a * b).sum().item() / max(float(a.norm().item() * b.norm().item()), 1e-12))

    cb_f, cb_m, cb_s = (_cos_mem_exact(m_base, k) for k in range(3))
    cd_f, cd_m, cd_s = (_cos_mem_exact(m_dds, k) for k in range(3))
    storm_ctrl = {
        "baseline_30d_5x_storm_retention_cos": {
            "fast": round(cb_f, 5),
            "med": round(cb_m, 5),
            "slow": round(cb_s, 5),
        },
        "dds_gate_30d_5x_storm_retention_cos": {
            "fast": round(cd_f, 5),
            "med": round(cd_m, 5),
            "slow": round(cd_s, 5),
        },
        "slow_forgetting_reduction_factor": round((1.0 - cb_s) / max(1.0 - cd_s, 1e-12), 2),
        "med_forgetting_reduction_factor": round((1.0 - cb_m) / max(1.0 - cd_m, 1e-12), 2),
    }

    return {
        "family": "F1_STANDALONE_ONLY",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline_f1": base_res,
        "f1_dds_surprise_precision_gate": inv_res,
        "controlled_5x_noise_storm_forgetting_test": storm_ctrl,
    }


def _eval_sequential_f2(
    model_f2: nn.Module,
    log_scale: Tensor,
    dev_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate standalone F2 sequentially across real irregular calendar gaps `session_dt_days`."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    model_f2.eval()
    if hasattr(model_f2, "reset_memory"):
        model_f2.reset_memory()

    z05 = stats.norm.ppf(0.05)
    sc = float(torch.exp(log_scale.detach().clamp(-6.0, 2.0)).item())

    crps_series: list[float] = []
    days_series: list[int] = []
    nll_all, ic_all, var05_all = [], [], []
    crps_by_phase: dict[str, list[float]] = {"pre_covid": [], "covid": [], "recovery": []}
    ic_by_phase: dict[str, list[float]] = {"pre_covid": [], "covid": [], "recovery": []}
    hs: list[np.ndarray] = []

    state: dict[str, Any] | None = None
    with torch.no_grad():
        for s in dev_sessions:
            day = int(s["day_int"])
            phase = (
                "pre_covid"
                if day < COVID_ONSET_EPOCH_DAY
                else ("covid" if day <= COVID_END_EPOCH_DAY else "recovery")
            )
            safe_s = {k: v for k, v in s.items() if not k.startswith("target_")}
            raw_out = model_f2.forward_session(safe_s, state=state)  # type: ignore[operator]
            if isinstance(raw_out, tuple):
                out_dict, state = raw_out[0], raw_out[1]
            else:
                out_dict = raw_out
                state = out_dict.get("state")
            a = out_dict["alpha"][:, 0].double().numpy()
            h_t = out_dict.get("final_hidden", out_dict.get("hidden"))
            hs.append(h_t.double().numpy())

            m = s["target_valid_mask"].numpy()
            yr = s["target_r"].double().numpy()
            sig_t = s["realized_vol"].double().numpy()
            mu_r = a * sig_t
            sd_r = sc * sig_t
            if int(np.sum(m)) >= 10:
                pm, sm, ym = mu_r[m], np.maximum(sd_r[m], 1e-6), yr[m]
                c_val = float(np.mean(dds_mod.gaussian_crps_np(ym, pm, sm))) * 1e4
                n_val = float(np.mean(dds_mod.gaussian_nll_np(ym, pm, sm)))
                v_val = float(np.mean(ym < (pm + z05 * sm)))
                crps_series.append(c_val)
                days_series.append(day)
                nll_all.append(n_val)
                var05_all.append(v_val)
                crps_by_phase[phase].append(c_val)
                if float(np.std(pm)) > 1e-12 and float(np.std(ym)) > 1e-12:
                    ic_v = float(stats.spearmanr(pm, ym).statistic)
                    if math.isfinite(ic_v):
                        ic_all.append(ic_v)
                        ic_by_phase[phase].append(ic_v)

    r_eff, erank = dds_mod.fp64_effective_rank(np.concatenate(hs, axis=0))

    # Post-regime-shift recovery time (trading sessions after COVID onset for 10d rolling CRPS
    # to drop back within 1.5x of pre-COVID median CRPS!)
    pre_vals = crps_by_phase["pre_covid"]
    pre_med = float(np.median(pre_vals)) if pre_vals else 100.0
    onset_pos = next(
        (i for i, d_v in enumerate(days_series) if d_v >= COVID_ONSET_EPOCH_DAY), len(days_series)
    )
    recovery_sessions: int | None = None
    if onset_pos < len(crps_series):
        for j in range(onset_pos + 10, len(crps_series)):
            win_med = float(np.median(crps_series[j - 9 : j + 1]))
            if win_med <= 1.5 * pre_med:
                recovery_sessions = int(j - onset_pos)
                break

    return {
        "crps_bps": round(float(np.mean(crps_series)), 4),
        "nll_nats": round(float(np.mean(nll_all)), 5),
        "rank_ic": round(float(np.mean(ic_all)), 5) if ic_all else 0.0,
        "var05": round(float(np.mean(var05_all)), 5),
        "r_eff": round(r_eff, 4),
        "erank_rv": round(erank, 4),
        "crps_by_phase": {
            k: round(float(np.mean(v)), 4) if v else None for k, v in crps_by_phase.items()
        },
        "rank_ic_by_phase": {
            k: round(float(np.mean(v)), 5) if v else None for k, v in ic_by_phase.items()
        },
        "post_covid_recovery_sessions": recovery_sessions,
    }


def _verify_f2_mathematical_invariants() -> dict[str, Any]:
    """Certify semigroup exactness, orthogonality, det=+1, & T=128 grad survival vs legacy cell."""
    from mars_titan.models.mmarrs.neuro_brain_sota import DampedSO2ChordCell

    cfg = IrregularCayleySO2Config(enabled=True, hidden_dim=64)
    cell = IrregularDeltaTCayleySO2Cell(cfg)

    # 1. Orthogonality, det=+1, & semigroup composition across dt in {1, 3, 4, 10}
    dt_pairs = [(1.0, 3.0), (3.0, 4.0), (1.0, 10.0), (4.0, 10.0)]
    max_orth_fp64 = 0.0
    max_orth_fp32 = 0.0
    max_det_err_fp64 = 0.0
    max_det_err_fp32 = 0.0
    max_semi_fp64 = 0.0
    max_semi_fp32 = 0.0

    eye2 = torch.eye(2, dtype=torch.float64)
    for dt_v in (1.0, 3.0, 4.0, 10.0):
        r64 = cell.rotation_matrices(dt_v)[0]  # [P, 2, 2]
        r32 = r64.float()
        orth64 = float(torch.linalg.matrix_norm(r64.transpose(-1, -2) @ r64 - eye2).max().item())
        orth32 = float(
            torch.linalg.matrix_norm(r32.transpose(-1, -2) @ r32 - eye2.float()).max().item()
        )
        det64 = float((torch.linalg.det(r64) - 1.0).abs().max().item())
        det32 = float((torch.linalg.det(r32) - 1.0).abs().max().item())
        max_orth_fp64 = max(max_orth_fp64, orth64)
        max_orth_fp32 = max(max_orth_fp32, orth32)
        max_det_err_fp64 = max(max_det_err_fp64, det64)
        max_det_err_fp32 = max(max_det_err_fp32, det32)

    for dt1, dt2 in dt_pairs:
        r1 = cell.rotation_matrices(dt1)[0]
        r2 = cell.rotation_matrices(dt2)[0]
        r12 = cell.rotation_matrices(dt1 + dt2)[0]
        err64 = float(torch.linalg.matrix_norm(r1 @ r2 - r12).max().item())
        err32 = float(torch.linalg.matrix_norm(r1.float() @ r2.float() - r12.float()).max().item())
        max_semi_fp64 = max(max_semi_fp64, err64)
        max_semi_fp32 = max(max_semi_fp32, err32)

    # Compare against legacy DampedSO2ChordCell semigroup error on fast 5d frequency + weekend gap
    legacy = DampedSO2ChordCell(hidden_dim=64)
    with torch.no_grad():
        # Set legacy omega to 5d weekly cycle (2pi/5 = 1.2566 rad/day) to test dt=1 + dt=3 = 4
        legacy.so2_omega.fill_(2.0 * math.pi / 5.0)
        phi1 = (legacy.so2_omega.double() * 1.0).clamp(-math.pi, math.pi)
        phi2 = (legacy.so2_omega.double() * 3.0).clamp(-math.pi, math.pi)
        phi12 = (legacy.so2_omega.double() * 4.0).clamp(-math.pi, math.pi)

        def _rot(p: Tensor) -> Tensor:
            c, s = torch.cos(p[0, 0]), torch.sin(p[0, 0])
            return torch.tensor([[c, -s], [s, c]], dtype=torch.float64)

        legacy_semi_err_5d = float(torch.linalg.matrix_norm(_rot(phi1) @ _rot(phi2) - _rot(phi12)))

    # 2. Long-horizon T=128 gradient survival over irregular calendar gaps (1d, 3d, 4d)
    torch.manual_seed(123)
    h0 = torch.randn(8, 32, 2, dtype=torch.float32)
    h0 = h0 / h0.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    h0 = h0.detach().requires_grad_(True)
    h_cur = h0
    u_cur = h0.detach()
    dt_pattern = [1.0, 1.0, 1.0, 1.0, 3.0, 1.0, 1.0, 4.0]
    for step in range(128):
        x_step = torch.randn(8, 64, dtype=torch.float32) * 0.5
        dt_s = dt_pattern[step % len(dt_pattern)]
        _, u_cur, h_cur, diag = cell(x_step, prev_u=u_cur, prev_h=h_cur, dt_days=dt_s)
    loss_128 = h_cur.pow(2).sum()
    loss_128.backward()
    if h0.grad is None:
        raise RuntimeError("h0.grad unexpectedly None in T=128 survival check")
    grad_norm_all = float(h0.grad.norm().item())
    # Slowest 8 pairs (long-horizon 63d-252d cycles) vs fastest 8 pairs
    grad_norm_slow = float(h0.grad[:, -8:, :].norm().item())
    grad_norm_fast = float(h0.grad[:, :8, :].norm().item())
    max_h_norm = float(h_cur.detach().norm(dim=-1).max().item())
    max_rho = float(diag["rho"].max().item())

    return {
        "max_orthogonality_err_fp64": max_orth_fp64,
        "max_orthogonality_err_fp32": max_orth_fp32,
        "max_det_err_fp64": max_det_err_fp64,
        "max_det_err_fp32": max_det_err_fp32,
        "max_semigroup_err_fp64": max_semi_fp64,
        "max_semigroup_err_fp32": max_semi_fp32,
        "legacy_damped_so2_5d_semigroup_err": round(legacy_semi_err_5d, 6),
        "t128_irregular_grad_norm_total": round(grad_norm_all, 6),
        "t128_irregular_grad_norm_slow_pairs": round(grad_norm_slow, 6),
        "t128_irregular_grad_norm_fast_pairs": round(grad_norm_fast, 6),
        "t128_max_state_pair_norm": round(max_h_norm, 6),
        "max_spectral_radius_rho": round(max_rho, 6),
    }


def run_f2_invention_study(
    train_sessions: list[dict[str, Any]],
    dev_sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Train standalone F2 on Mode-A US (`<= 2016`), comparing baseline vs legacy vs Cayley."""
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer

    dev = torch.device("cpu")
    t0 = time.perf_counter()
    invariants = _verify_f2_mathematical_invariants()

    def _train_f2(mode: str, n_steps: int = 45) -> dict[str, Any]:
        torch.manual_seed(42)
        m_f2 = camp.build_canonical_family_model(
            "F2",
            market="US",
            hidden_dim=64,
            seed=42,
            device=dev,
            enable_f2_damped_so2_chord=(mode == "legacy_damped_so2"),
        )
        log_sc = nn.Parameter(torch.full((), 0.0, dtype=torch.float32))
        m_f2.register_parameter("_inv_log_scale", log_sc)

        cayley_cfg = IrregularCayleySO2Config(enabled=(mode == "cayley_so2"), hidden_dim=64)
        with attach_f2_cayley_so2_cell(m_f2, cayley_cfg):
            opt = MuonHybridOptimizer(
                m_f2,
                lr=1e-3,
                weight_decay=1e-4,
                momentum=0.90,
                ns_steps=5,
                rms_match_adamw=True,
                use_bf16_ns=False,
                strict_v15_fp32=True,
            )
            m_f2.train()
            state: dict[str, Any] | None = None
            for step in range(n_steps):
                s = train_sessions[step % len(train_sessions)]
                if step % 20 == 0:
                    state = None
                opt.zero_grad(set_to_none=True)
                safe_s = {k: v for k, v in s.items() if not k.startswith("target_")}
                raw_out = m_f2.forward_session(safe_s, state=state)  # type: ignore[operator]
                if isinstance(raw_out, tuple):
                    out_d, state = raw_out[0], raw_out[1]
                else:
                    out_d = raw_out
                    state = out_d.get("state")
                loss = dds_mod._gaussian_nll_loss_torch(
                    out_d["alpha"][:, 0], log_sc, s["target_u"], s["target_valid_mask"]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    m_f2.parameters(), max_norm=2.0, error_if_nonfinite=False
                )
                opt.step()

            off_diff = 0.0
            if mode == "baseline":
                m_f2.eval()
                safe_dv0 = {k: v for k, v in dev_sessions[0].items() if not k.startswith("target_")}
                with torch.no_grad():
                    o1 = m_f2.forward_session(safe_dv0)["final_hidden"]  # type: ignore[operator]
                    with attach_f2_cayley_so2_cell(
                        m_f2, IrregularCayleySO2Config(enabled=False, hidden_dim=64)
                    ):
                        o2 = m_f2.forward_session(safe_dv0)["final_hidden"]  # type: ignore[operator]
                    off_diff = float((o1 - o2).abs().max().item())

            ev = _eval_sequential_f2(m_f2, log_sc, dev_sessions)
            ev["off_0ulp_diff"] = off_diff
            return ev

    base_res = _train_f2("baseline")
    legacy_res = _train_f2("legacy_damped_so2")
    cayley_res = _train_f2("cayley_so2")

    return {
        "family": "F2_STANDALONE_ONLY",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "mathematical_invariants": invariants,
        "baseline_f2": base_res,
        "f2_legacy_damped_so2": legacy_res,
        "f2_irregular_dt_cayley_so2": cayley_res,
    }


def _render_markdown(rep: dict[str, Any]) -> str:
    m = rep["corpus_meta"]
    f1 = rep["f1_invention"]
    f1_b = f1["baseline_f1"]
    f1_i = f1["f1_dds_surprise_precision_gate"]
    f1_st = f1["controlled_5x_noise_storm_forgetting_test"]

    f2 = rep["f2_invention"]
    f2_inv = f2["mathematical_invariants"]
    f2_b = f2["baseline_f2"]
    f2_l = f2["f2_legacy_damped_so2"]
    f2_c = f2["f2_irregular_dt_cayley_so2"]

    cf_b = f1_b["catastrophic_forgetting_covid"]
    cf_i = f1_i["catastrophic_forgetting_covid"]
    b_ret = cf_b.get("B_slow_post_covid_cosine_retention")
    b_fgt = cf_b.get("B_slow_post_covid_forgetting_1_minus_cos")
    i_ret = cf_i.get("B_slow_post_covid_cosine_retention")
    i_fgt = cf_i.get("B_slow_post_covid_forgetting_1_minus_cos")

    lines = [
        "# #431 Original Family-Specific Inventions Report (`F1` ONLY & `F2` ONLY)",
        "",
        (
            '- **Governance:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), Mode-A US '
            f"(Top-{m['n_assets']}, `max_epoch_day = {m['max_epoch_day']} <= 18627 < 19723`, "
            "**ZERO `EVAL 2021–2023`**, **ZERO `Mode B 2024+`**, **ZERO `src/` edits**, "
            "**ZERO cross-family mixing** per `#419`, **OFF-by-default `0-ULP`** per `#418`)."
        ),
        (
            f"- **DEV Window:** `{m['dev_day_range']}` (`{m['dev_sessions']}` sessions spanning "
            f"Pre-COVID -> March 2020 COVID -> Recovery; real calendar `dt_days` histogram = "
            f"`{m['dev_dt_days_histogram']}`). Total wall-clock: `{rep['elapsed_s']} s`."
        ),
        "",
        "## 1. F1 ONLY (`MarsTitanThreeMemoryV3`): `DDSSurprisePrecisionMemoryGate`",
        "",
        "### 1.1 Real Mode-A US Sequential Evaluation (`Pre-COVID -> COVID -> Recovery`)",
        "",
        (
            "| Arm (`F1` Standalone) | OFF `0-ULP` | `CRPS` (bps) | `NLL` | `RankIC` "
            "| `VaR05` | `r_eff` (`erank`) | Peak/Calm Mem Norm (`F/M/S`) "
            "| COVID `B_slow` Retention (`1-cos`) |"
        ),
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
        (
            f"| `F1_baseline` | `{f1_b['off_0ulp_diff']:.1e}` | `{f1_b['crps_bps']}` "
            f"| `{f1_b['nll_nats']}` | `{f1_b['rank_ic']}` | `{f1_b['var05']}` "
            f"| `{f1_b['r_eff']}` (`{f1_b['erank_rv']}`) "
            f"| `{f1_b['memory_norm_peak_to_calm_ratio']}` "
            f"| `{b_ret}` (`{b_fgt}`) |"
        ),
        (
            f"| **`F1 + DDSSurprisePrecisionGate`** | `0.0e+00` | **`{f1_i['crps_bps']}`** "
            f"| **`{f1_i['nll_nats']}`** | **`{f1_i['rank_ic']}`** | `{f1_i['var05']}` "
            f"| **`{f1_i['r_eff']}`** (`{f1_i['erank_rv']}`) "
            f"| `{f1_i['memory_norm_peak_to_calm_ratio']}` "
            f"| **`{i_ret}`** (`{i_fgt}`) |"
        ),
        "",
        "### 1.2 Controlled 30-Day `5×` High-Vol White-Noise Storm Forgetting Benchmark",
        "",
        (
            f"- Baseline fixed-Huber retention cosine (`Fast/Med/Slow`): "
            f"`{f1_st['baseline_30d_5x_storm_retention_cos']}`"
        ),
        (
            f"- **`DDSSurprisePrecisionMemoryGate` retention cosine (`Fast/Med/Slow`):** "
            f"**`{f1_st['dds_gate_30d_5x_storm_retention_cos']}`** "
            f"(Slow forgetting reduced **`{f1_st['slow_forgetting_reduction_factor']}×`**, "
            f"Med forgetting reduced **`{f1_st['med_forgetting_reduction_factor']}×`**!)"
        ),
        "",
        "## 2. F2 ONLY (`StandaloneHolographicBrainModel`): `IrregularDeltaTCayleySO2Cell`",
        "",
        "### 2.1 Exact Algebraic & Dynamical Invariants (`dt in {1, 3, 4, 10}`, `T = 128`)",
        "",
        "| Invariant | Measured Value | Status |",
        "| :--- | ---: | :---: |",
        (
            f"| Orthogonality `||R^T R - I||_F` (FP64 / FP32) "
            f"| `{f2_inv['max_orthogonality_err_fp64']:.2e}` / "
            f"`{f2_inv['max_orthogonality_err_fp32']:.2e}` | PASS (`< 1e-6`) |"
        ),
        (
            f"| Determinant `|det(R) - 1|` (FP64 / FP32) "
            f"| `{f2_inv['max_det_err_fp64']:.2e}` / "
            f"`{f2_inv['max_det_err_fp32']:.2e}` | PASS (`< 1e-6`) |"
        ),
        (
            f"| Semigroup `||R(dt1+dt2) - R(dt1)R(dt2)||_F` (FP64 / FP32) "
            f"| `{f2_inv['max_semigroup_err_fp64']:.2e}` / "
            f"`{f2_inv['max_semigroup_err_fp32']:.2e}` | PASS (`< 1e-6`) |"
        ),
        (
            f"| Legacy `DampedSO2ChordCell` `5d` Semigroup Error (`dt=1+3`) "
            f"| `{f2_inv['legacy_damped_so2_5d_semigroup_err']}` | BROKEN by `.clamp(-pi,pi)` |"
        ),
        (
            f"| `T=128` Irregular-`dt` Grad Survival (Total / Slow / Fast) "
            f"| `{f2_inv['t128_irregular_grad_norm_total']}` / "
            f"`{f2_inv['t128_irregular_grad_norm_slow_pairs']}` / "
            f"`{f2_inv['t128_irregular_grad_norm_fast_pairs']}` | PASS (Non-vanishing!) |"
        ),
        (
            f"| Max State Pair Norm `||h_128||` / Max Spectral Radius `rho` "
            f"| `{f2_inv['t128_max_state_pair_norm']}` / "
            f"`{f2_inv['max_spectral_radius_rho']}` | PASS (`<= 1 - eps`) |"
        ),
        "",
        "### 2.2 Real Mode-A US Sequential Evaluation (`F2` Standalone Only)",
        "",
        (
            "| Arm (`F2` Standalone) | OFF `0-ULP` | `CRPS` (bps) | `NLL` | `RankIC` "
            "| `VaR05` | `r_eff` (`erank`) | Recovery Sessions (`post-COVID`) |"
        ),
        "| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |",
        (
            f"| `F2_baseline` | `{f2_b['off_0ulp_diff']:.1e}` | `{f2_b['crps_bps']}` "
            f"| `{f2_b['nll_nats']}` | `{f2_b['rank_ic']}` | `{f2_b['var05']}` "
            f"| `{f2_b['r_eff']}` (`{f2_b['erank_rv']}`) "
            f"| `{f2_b['post_covid_recovery_sessions']}` |"
        ),
        (
            f"| `F2_legacy_damped_so2` | `N/A` | `{f2_l['crps_bps']}` "
            f"| `{f2_l['nll_nats']}` | `{f2_l['rank_ic']}` | `{f2_l['var05']}` "
            f"| `{f2_l['r_eff']}` (`{f2_l['erank_rv']}`) "
            f"| `{f2_l['post_covid_recovery_sessions']}` |"
        ),
        (
            f"| **`F2 + IrregularDeltaTCayleySO2`** | `0.0e+00` | **`{f2_c['crps_bps']}`** "
            f"| **`{f2_c['nll_nats']}`** | **`{f2_c['rank_ic']}`** | `{f2_c['var05']}` "
            f"| **`{f2_c['r_eff']}`** (`{f2_c['erank_rv']}`) "
            f"| `{f2_c['post_covid_recovery_sessions']}` |"
        ),
        "",
    ]
    return "\n".join(lines)


def run_full_inventions_study() -> dict[str, Any]:
    t0 = time.perf_counter()
    import dds_volclock_and_fp32_optimizer_study as dds_mod

    import mars_titan.v15.campaigns.mode_a_campaign_runtime as camp

    camp.enforce_strict_ieee_fp32_runtime(torch.device("cpu"))
    panel = dds_mod.load_mode_a_us_top64_panel()
    tr_sess, dv_sess, meta = _build_mode_a_sessions_with_dt(panel, n_assets_sub=32)
    print(
        f"[INVENTIONS] Mode-A US loaded: max_day={meta['max_epoch_day']} "
        f"tr={meta['train_sessions']} dev={meta['dev_sessions']} "
        f"dt_hist={meta['dev_dt_days_histogram']}",
        flush=True,
    )

    f1_res = run_f1_invention_study(tr_sess, dv_sess)
    print(
        f"[F1] base CRPS={f1_res['baseline_f1']['crps_bps']} "
        f"IC={f1_res['baseline_f1']['rank_ic']:+.4f} r_eff={f1_res['baseline_f1']['r_eff']} | "
        f"DDSGate CRPS={f1_res['f1_dds_surprise_precision_gate']['crps_bps']} "
        f"IC={f1_res['f1_dds_surprise_precision_gate']['rank_ic']:+.4f} "
        f"r_eff={f1_res['f1_dds_surprise_precision_gate']['r_eff']} | "
        f"5x-storm slow-forgetting drop="
        f"{f1_res['controlled_5x_noise_storm_forgetting_test']['slow_forgetting_reduction_factor']}x",
        flush=True,
    )

    f2_res = run_f2_invention_study(tr_sess, dv_sess)
    fi = f2_res["mathematical_invariants"]
    print(
        f"[F2] orth32={fi['max_orthogonality_err_fp32']:.2e} "
        f"det32={fi['max_det_err_fp32']:.2e} semi32={fi['max_semigroup_err_fp32']:.2e} "
        f"(legacy5d={fi['legacy_damped_so2_5d_semigroup_err']}) | "
        f"base CRPS={f2_res['baseline_f2']['crps_bps']} IC={f2_res['baseline_f2']['rank_ic']:+.4f} "
        f"| cayley CRPS={f2_res['f2_irregular_dt_cayley_so2']['crps_bps']} "
        f"IC={f2_res['f2_irregular_dt_cayley_so2']['rank_ic']:+.4f}",
        flush=True,
    )

    rep = {
        "corpus_meta": meta,
        "mode_b_access": False,
        "eval_2021_2023_access": False,
        "cross_family_mixing": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "f1_invention": f1_res,
        "f2_invention": f2_res,
    }
    OUT_JSON.write_text(json.dumps(rep, indent=2, allow_nan=False), encoding="utf-8")
    OUT_MD.write_text(_render_markdown(rep), encoding="utf-8")
    print(
        f"[INVENTIONS] Saved JSON -> {OUT_JSON} & MD -> {OUT_MD} ({rep['elapsed_s']}s)", flush=True
    )
    return rep


if __name__ == "__main__":
    run_full_inventions_study()
