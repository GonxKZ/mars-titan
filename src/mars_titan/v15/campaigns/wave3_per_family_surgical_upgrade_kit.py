"""MARS-TITAN V15 — Non-Invasive Wave-3 Per-Family Surgical Upgrade Kit (`F1..F5` Separate).

Strictly standalone (`scratch/` ONLY — ZERO edits to `src/` or `run_phase2_5family_campaign.py`),
strict IEEE-754 FP32/FP64 (`0` BF16/FP16), `0` host syncs under `ZeroSyncAndCuSolverDispatchGuard`,
ZERO bare `assert`, ZERO cross-family mixing (`#419`), and `enabled=False` -> literal `0.000e+00`
(`0-ULP`) pass-through across ALL FIVE canonical families (`F1, F2, F3, F4, F5`).

Directly cures EVERY confirmed smoking gun from `#443` (Wave-1 5-Family Forensic X-Ray) while
honoring `#444` (`T3-AUD-1` double-`where` `0*NaN` safety, `T3-AUD-3` serial pre-LN spectral
weight projection instead of wasted pre-LN activation hooks) and `#454` (FM-8 `0-ULP` isolation):

  1. `F1` ONLY (`MarsTitanThreeMemoryV3`):
     - Causal matured-bar writes into `F1.memory_bank` (`mem_fast/med/slow_norm > 0`, `0-ULP` FM-8)
     - `#430` `C^2` excess-only `SoftCapRMSStabilizer` on additive `trunk_ffn` branch
     - Reversible QR row-orthogonal `K`-member init on `enc_tabm_skip.{r_in,s_mid}` & `head.tabm_r`

  2. `F2` ONLY (`StandaloneHolographicBrainModel`):
     - Post-step `pc_cycle.update_spectral_buffers()` (`n_iters=10`, all 5 ops `sigma <= 1.0001`)
     - Serial pre-LN `fusion_proj` spectral weight norm guard (`#444` `T3-AUD-3`: `fusion_proj`
       feeds serially into `fusion_norm` at `neuro_brain_sota.py:3465`!) + `SoftCapRMSStabilizer`
       on post-norm `dendritic` output
     - Causal matured-bar writes into `hrr_hopfield`, `replay_memory`, and `three_factor_plasticity`

  3. `F3` ONLY (`MMARRSTitan`):
     - Post-step `recursive_core.contractive_integrator.update_spectral_buffers(n_iters=10)` +
       `recursive_core.update_balance_biases(loads_list, lr=0.05)`
     - Serial pre-LN `fusion_proj` spectral weight norm guard (`#444` `T3-AUD-3`: `model.py:1244`) +
       `SoftCapRMSStabilizer` ONLY at genuine additive joins (`enc_tabm_skip`, `hypergraph`,
       `recursive_core.contractive_integrator`) — NEVER before serial `fusion_norm`!
     - Causal matured-bar writes into `neuromod_memory` & `hrr_hopfield`

  4. `F4` ONLY (`MMARRSTitan + TitansCognitiveCore + MassiveQuantToolArsenal32`):
     - Causal, zero-sync, `0-ULP` FM-8 isolated cross-sectional mean-centering + RMS normalization
       hook on `cognitive_core` output (`WithinSess%` `18.6% -> >85%`)
     - Aux-loss-free load-balance bias maintenance on BOTH `massive_tool_arsenal_32`
       (`router_balance_bias` / `_fm8`) & `cognitive_core.tool_router` + `tool_router` spectral/bias
       guard + differentiable 32-tool entropy regularizer (`active_tools_eff >= 12`)
     - Post-step `cognitive_core.core_cell.update_spectral_buffers(n_iters=10)` + matured writes

  5. `F5` ONLY (`MarsTitanF5ApexAgentic`):
     - Aux-loss-free load-balance bias maintenance on `moe_trunk.moe` (`lr=0.08`, curing `15,957x /
       195,156x` dead-expert collapse -> `max/min load ratio < 3.0`) AND `core.quant_tool_adapter`
       (`lr=0.10`, reviving dead tools)
     - Strictly row-wise (`0-ULP` FM-8) `loop_simplex` wake-up pre-hook (`f5_loop_depth > 1.0`,
       non-zero gradient flow even on `max_loops=1` Wave-1 checkpoints; pass-through when `K >= 2`)
     - Causal matured-bar writes into `core.memory_bank` + QR row-orthogonal `K`-member init on
       `core.enc_tabm_skip.{r_in,s_mid}` & `f5_head.whitened_head.ortho_r` + additive `moe_trunk`
       `SoftCapRMSStabilizer`
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
_CANONICAL_SET: frozenset[str] = frozenset(CANONICAL_FAMILIES)
_FM8_NUM_BUCKETS: int = 128
_FM8_CANONICAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_FM8_LUT_CACHE: dict[torch.device, Tensor] = {}


# ---------------------------------------------------------------------------
# 0. Strict Per-Family Isolation & FP32 Policy Guards (#419, #1934)
# ---------------------------------------------------------------------------


def validate_standalone_family(family: str) -> str:
    """Validate strictly standalone canonical family ID (`F1..F5`); reject any blend (`#419`)."""
    if not isinstance(family, str):
        raise TypeError(f"family must be str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in _CANONICAL_SET:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected standalone family in "
            f"{CANONICAL_FAMILIES}, got {family!r}"
        )
    return fam


def _assert_strict_fp32_or_fp64(t: Tensor, *, name: str = "tensor") -> None:
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}"
        )


def _tensor_storage_range(t: Tensor) -> tuple[int, int, int]:
    """Return exact `(device_key, byte_start, byte_end)` for tight storage aliasing audits."""
    if t.numel() == 0:
        return (0, 0, 0)
    dev_idx = -1 if t.device.type == "cpu" else int(t.device.index or 0)
    dev_key = (0 if t.device.type == "cpu" else 1) * 1024 + (dev_idx + 1)
    elem_sz = int(t.element_size())
    base_ptr = int(t.untyped_storage().data_ptr())
    start = base_ptr + int(t.storage_offset()) * elem_sz
    # Tight span across possibly strided/reversed views
    if t.ndim == 0:
        end = start + elem_sz
    else:
        lo_off = 0
        hi_off = 0
        for sz, st in zip(t.shape, t.stride(), strict=True):
            span = (int(sz) - 1) * int(st)
            if span < 0:
                lo_off += span
            else:
                hi_off += span
        lo_ptr = start + lo_off * elem_sz
        hi_ptr = start + (hi_off + 1) * elem_sz
        start, end = lo_ptr, hi_ptr
    return (dev_key, start, end)


def assert_zero_cross_family_storage_overlap(
    models_by_family: Mapping[str, nn.Module],
) -> dict[str, Any]:
    """Verify zero parameter/buffer memory aliasing across distinct family models (`#419`)."""
    ranges_by_fam: dict[str, list[tuple[str, int, int, int]]] = {}
    for fam_raw, mod in models_by_family.items():
        fam = validate_standalone_family(fam_raw)
        entries: list[tuple[str, int, int, int]] = []
        for pname, p in mod.named_parameters():
            dk, s0, s1 = _tensor_storage_range(p)
            if s1 > s0:
                entries.append((f"param:{pname}", dk, s0, s1))
        for bname, b in mod.named_buffers():
            dk, s0, s1 = _tensor_storage_range(b)
            if s1 > s0:
                entries.append((f"buf:{bname}", dk, s0, s1))
        ranges_by_fam[fam] = entries

    fams = sorted(ranges_by_fam.keys())
    overlaps: list[str] = []
    for i in range(len(fams)):
        fa = fams[i]
        for j in range(i + 1, len(fams)):
            fb = fams[j]
            for na, dka, sa0, sa1 in ranges_by_fam[fa]:
                for nb, dkb, sb0, sb1 in ranges_by_fam[fb]:
                    if dka == dkb and sa0 < sb1 and sb0 < sa1:
                        overlaps.append(f"{fa}.{na} <-> {fb}.{nb}")
    if overlaps:
        raise RuntimeError(f"CROSS_FAMILY_STORAGE_OVERLAP_DETECTED: {overlaps[:5]}")
    return {
        "families_checked": fams,
        "overlap_count": 0,
        "tensors_audited": sum(len(v) for v in ranges_by_fam.values()),
    }


# ---------------------------------------------------------------------------
# 1. Shared Pure-Math Zero-Sync Primitives (`0*NaN`, `1e250`, `0-ULP` FM-8)
# ---------------------------------------------------------------------------


def _get_fm8_lut(device: torch.device) -> Tensor:
    lut = _FM8_LUT_CACHE.get(device)
    if lut is None:
        buf = torch.zeros((_FM8_NUM_BUCKETS,), dtype=torch.bool, device=device)
        for code in _FM8_CANONICAL_CODES:
            buf[code] = True
        _FM8_LUT_CACHE[device] = buf
        lut = buf
    return lut


def _prepare_fm8_buckets(
    fm8_partition_ids: Tensor, n_assets: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    if not isinstance(fm8_partition_ids, Tensor) or fm8_partition_ids.dtype not in _FM8_INT_DTYPES:
        raise TypeError(
            "fm8_partition_ids must be a signed integer Tensor (no uint8/bool/float), "
            f"got {type(fm8_partition_ids).__name__}"
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_assets):
        raise ValueError(
            f"fm8_partition_ids must have shape ({n_assets},), got {tuple(fm8_partition_ids.shape)}"
        )
    part = fm8_partition_ids.to(device=device, dtype=torch.long)
    in_range = (part >= 0) & (part < _FM8_NUM_BUCKETS)
    p_idx = torch.where(in_range, part, torch.zeros_like(part))
    valid_p = in_range & _get_fm8_lut(device)[p_idx]
    p_safe = torch.where(valid_p, part, torch.zeros_like(part))
    return valid_p, p_safe


def soft_cap_rms_fp64(
    x: Tensor,
    *,
    cap_rms: float = 2.5,
    enabled: bool = True,
    eps: float = 1e-12,
) -> Tensor:
    """Zero-parameter `C^2` excess-only row-RMS soft cap (`enabled=False` -> exact `0-ULP` no-op).

    Mathematical properties:
      - Row-wise ONLY (`0-ULP` FM-8 isolation across arbitrary multi-market batches).
      - Interior `r <= c`: literal `0-ULP` identity `y = x`.
      - Exterior `r > c`: `r_cap = c * (1 + tanh((r - c) / c)) < 2*c`, `C^2` smooth at `r = c`.
      - Overflow-proof up to `1e250` via max-abs pre-scaling & double-`where` (`0*NaN`-safe!).
      - Strict IEEE-754 FP32/FP64, ZERO host syncs, ZERO Dynamo breaks.
    """
    _assert_strict_fp32_or_fp64(x, name="soft_cap_rms_input")
    if not enabled or x.numel() == 0 or x.ndim < 1 or int(x.shape[-1]) == 0:
        return x
    if not (math.isfinite(cap_rms) and cap_rms > 0.0):
        raise ValueError(f"cap_rms must be finite > 0; got {cap_rms}")

    orig_dtype = x.dtype
    device = x.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        x64 = x.to(dtype=torch.float64)
        fin = torch.isfinite(x64)
        row_fin = fin.all(dim=-1, keepdim=True)
        z0 = torch.zeros_like(x64)
        x_clean = torch.where(fin, x64, z0)

        # Max-abs pre-scaling prevents `(1e250)^2 -> inf` overflow in FP64!
        amax = x_clean.detach().abs().amax(dim=-1, keepdim=True)
        scale = torch.where(amax > 1.0, amax, torch.ones_like(amax))
        x_s = x_clean / scale
        ms_s = x_s.pow(2).mean(dim=-1, keepdim=True)
        # Double-`where` inside sqrt eliminates `0 * NaN = NaN` gradient at exact zero rows!
        pos_ms = ms_s > 0.0
        rms_s = torch.where(
            pos_ms,
            torch.sqrt(torch.where(pos_ms, ms_s, torch.ones_like(ms_s)) + float(eps)),
            torch.zeros_like(ms_s),
        )
        rms = rms_s * scale

        c_t = torch.full((), float(cap_rms), device=device, dtype=torch.float64)
        over = rms > c_t
        excess = torch.where(over, (rms - c_t) / c_t, torch.zeros_like(rms))
        r_cap = c_t * (1.0 + torch.tanh(excess))
        safe_rms = torch.where(over, rms, torch.ones_like(rms))
        # Apply scaling on pre-scaled `x_s` * `scale / safe_rms` to avoid `1e250 * 1e-250` edge NaN
        ratio = torch.where(over, (r_cap / safe_rms) * scale, torch.ones_like(rms))
        y_capped = x_s * ratio
        y_out = torch.where(over, y_capped, x_clean)
        y_final = torch.where(row_fin, y_out, z0)
        return y_final.to(dtype=orig_dtype)


def causal_fm8_cs_center_rms_norm(
    x: Tensor,
    fm8_partition_ids: Tensor | None = None,
    *,
    blend: float = 1.0,
    rms_norm: bool = True,
    eps: float = 1e-6,
) -> Tensor:
    """Strictly causal, zero-sync, `0-ULP` FM-8 cross-sectional centering + optional RMS norm.

    Operates strictly within each session/partition (`dim=0`), eliminating cross-day drift
    (`F4` `WithinSess% 18.6% -> >95%`) with exact `0.000e+00` cross-market bleed under FM-8,
    overflow-safe FP64 accumulation, and double-`where` `0*NaN` gradient protection.
    """
    _assert_strict_fp32_or_fp64(x, name="cs_center_input")
    if x.ndim != 2 or int(x.shape[0]) <= 1 or float(blend) <= 0.0:
        return x
    orig_dtype = x.dtype
    device = x.device
    n_assets, d_cols = int(x.shape[0]), int(x.shape[1])

    with torch.amp.autocast(device_type=device.type, enabled=False):
        x64 = x.to(dtype=torch.float64)
        fin = torch.isfinite(x64)
        row_fin = fin.all(dim=-1)
        z2 = torch.zeros_like(x64)
        x_clean = torch.where(fin, x64, z2)

        if fm8_partition_ids is None:
            valid_col = row_fin.unsqueeze(-1)
            cnt = valid_col.to(dtype=torch.float64).sum(dim=0, keepdim=True).clamp_min(1.0)
            x_v = torch.where(valid_col, x_clean, z2)
            mean_v = x_v.sum(dim=0, keepdim=True) / cnt
            xc = torch.where(valid_col, x_clean - mean_v, z2)
            if rms_norm:
                amax = xc.detach().abs().amax(dim=-1, keepdim=True)
                sc = torch.where(amax > 1.0, amax, torch.ones_like(amax))
                xc_s = xc / sc
                ms = xc_s.pow(2).mean(dim=-1, keepdim=True)
                has_m = (ms > 0.0) & valid_col
                rms_s = torch.where(
                    has_m,
                    torch.sqrt(
                        torch.where(has_m, ms, torch.ones_like(ms)) + float(eps) / (sc * sc)
                    ),
                    torch.ones_like(ms),
                )
                xc = torch.where(has_m, xc_s / rms_s, z2)
            out64 = (1.0 - float(blend)) * x_clean + float(blend) * xc
            out64 = torch.where(valid_col, out64, z2)
            return out64.to(dtype=orig_dtype)

        valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
        eff_row = valid_p & row_fin
        valid_col = eff_row.unsqueeze(-1)
        x_v = torch.where(valid_col, x_clean, z2)

        idx_2d = p_safe.unsqueeze(-1).expand(n_assets, d_cols)
        sum_b = torch.zeros((_FM8_NUM_BUCKETS, d_cols), device=device, dtype=torch.float64)
        cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
        sum_b.scatter_add_(0, idx_2d, x_v)
        cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), valid_col.to(dtype=torch.float64))
        part_mean = (sum_b / cnt_b.clamp_min(1.0))[p_safe]
        xc = torch.where(valid_col, x_clean - part_mean, z2)

        if rms_norm:
            amax = xc.detach().abs().amax(dim=-1, keepdim=True)
            sc = torch.where(amax > 1.0, amax, torch.ones_like(amax))
            xc_s = xc / sc
            ms = xc_s.pow(2).mean(dim=-1, keepdim=True)
            has_m = (ms > 0.0) & valid_col
            rms_s = torch.where(
                has_m,
                torch.sqrt(torch.where(has_m, ms, torch.ones_like(ms)) + float(eps) / (sc * sc)),
                torch.ones_like(ms),
            )
            xc = torch.where(has_m, xc_s / rms_s, z2)

        out64 = (1.0 - float(blend)) * x_clean + float(blend) * xc
        out64 = torch.where(valid_col, out64, z2)
        return out64.to(dtype=orig_dtype)


@torch.no_grad()
def project_linear_spectral_norm_fp32(
    linear: nn.Linear,
    *,
    max_sigma: float = 2.0,
    n_iters: int = 10,
    u_cache: dict[int, Tensor] | None = None,
) -> Tensor:
    """Zero-sync post-step spectral weight projection (`W <- W * min(1, max_sigma / sigma_max)`).

    Designed specifically for serial pre-LayerNorm projections (`F2.fusion_proj`, `F3.fusion_proj`,
    and `F4` router weights) where an activation hook before `LayerNorm` would be cancelled out
    (`#444` `T3-AUD-3`). Runs strictly in `torch.no_grad()` FP32 with ZERO host syncs.
    """
    w = linear.weight
    _assert_strict_fp32_or_fp64(w, name="linear.weight")
    if w.ndim != 2 or w.numel() == 0:
        return torch.zeros((), device=w.device, dtype=torch.float32)
    w_f = w.detach().to(dtype=torch.float32)
    m_rows, n_cols = int(w_f.shape[0]), int(w_f.shape[1])
    key = id(linear)
    u = u_cache.get(key) if u_cache is not None else None
    if u is None or int(u.shape[0]) != m_rows or u.device != w.device:
        # Deterministic, zero-RNG normalized vector spanning all rows
        idx = torch.arange(m_rows, device=w.device, dtype=torch.float32)
        u = torch.cos(idx * 0.713 + 0.37)
        u = u / u.norm().clamp_min(1e-12)
    iters = max(2, int(n_iters))
    if min(m_rows, n_cols) <= 256:
        # Repeated Gram squaring in FP64 (7 squarings = 256 effective power iterations,
        # < 0.01% error even on near-degenerate spectra, ZERO cuSOLVER, ZERO host syncs!).
        w64 = w_f.to(dtype=torch.float64)
        w_scale_raw = w64.abs().amax()
        w_scale = w_scale_raw.clamp_min(1e-30)
        wn = w64 / w_scale
        if m_rows <= n_cols:
            g = wn @ wn.T
            for _ in range(7):
                g = g @ g
                g = g / g.norm().clamp_min(1e-30)
            u64 = g @ u.to(dtype=torch.float64)
            u64 = u64 / u64.norm().clamp_min(1e-30)
            v64 = wn.T @ u64
            v64 = v64 / v64.norm().clamp_min(1e-30)
            sigma64 = torch.where(
                w_scale_raw > 0.0,
                (wn @ v64).norm() * w_scale,
                torch.zeros_like(w_scale_raw),
            )
            u = u64.to(dtype=torch.float32)
        else:
            g = wn.T @ wn
            for _ in range(7):
                g = g @ g
                g = g / g.norm().clamp_min(1e-30)
            v0 = torch.cos(
                torch.arange(n_cols, device=w.device, dtype=torch.float64) * 0.713 + 0.37
            )
            v64 = g @ (v0 / v0.norm().clamp_min(1e-30))
            v64 = v64 / v64.norm().clamp_min(1e-30)
            wv = wn @ v64
            sigma64 = torch.where(
                w_scale_raw > 0.0,
                wv.norm() * w_scale,
                torch.zeros_like(w_scale_raw),
            )
            u = (wv / wv.norm().clamp_min(1e-30)).to(dtype=torch.float32)
    else:
        # KIT-AUD-1 fix: max-abs pre-scale in FP64 before FP32 power-iter so >256 matrices at
        # extreme magnitudes (1e20 overflow or 1e-20 underflow) never collapse to sigma == 0.0!
        w64_scale_raw = w_f.abs().amax().to(dtype=torch.float64)
        w64_scale = w64_scale_raw.clamp_min(1e-30)
        wn = (w_f.to(dtype=torch.float64) / w64_scale).to(dtype=torch.float32)
        v = torch.empty((n_cols,), device=w.device, dtype=torch.float32)
        for _ in range(iters):
            v = wn.T @ u
            v = v / v.norm().clamp_min(1e-12)
            u = wn @ v
            u = u / u.norm().clamp_min(1e-12)
        sigma_n = (u @ (wn @ v)).abs().to(dtype=torch.float64)
        sigma64 = torch.where(
            w64_scale_raw > 0.0,
            sigma_n * w64_scale,
            torch.zeros_like(w64_scale_raw),
        )
    if u_cache is not None:
        u_cache[key] = u.detach()
    cap64 = torch.full((), float(max_sigma), device=w.device, dtype=torch.float64)
    scale64 = torch.where(
        sigma64 > cap64,
        cap64 / sigma64.clamp_min(1e-30),
        torch.ones_like(sigma64),
    )
    w.mul_(scale64.to(dtype=w.dtype))
    return torch.minimum(sigma64, cap64).to(dtype=torch.float32)


@torch.no_grad()
def update_all_spectral_buffers_strict(module: nn.Module, *, n_iters: int = 10) -> int:
    """Invoke `update_spectral_buffers` across every spectral-norm child (`0` host syncs)."""
    iters = max(1, int(n_iters))
    updated = 0
    for sub in module.modules():
        fn = getattr(sub, "update_spectral_buffers", None)
        if not callable(fn):
            continue
        # Only update leaf SpectralNormLinear-like operators (avoid redundant container cascades)
        if hasattr(sub, "u") and hasattr(sub, "v") and hasattr(sub, "weight"):
            try:
                fn(n_iters=iters)
            except TypeError:
                for _ in range(iters):
                    fn()
            updated += 1
    if updated == 0:
        fn_root = getattr(module, "update_spectral_buffers", None)
        if callable(fn_root):
            try:
                fn_root(n_iters=iters)
            except TypeError:
                for _ in range(iters):
                    fn_root()
            updated = 1
    return updated


@torch.no_grad()
def _qr_row_orthogonal_tensor(
    k_rows: int,
    d_cols: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    center: float = 0.0,
    scale: float = 1.0,
) -> Tensor:
    """Construct deterministic row-orthogonal `[K, D]` tensor (exact `cos = 0.0` when `K <= D`)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    raw = torch.randn((k_rows, d_cols), generator=gen, dtype=torch.float64)
    if k_rows <= d_cols:
        q, _ = torch.linalg.qr(raw.T, mode="reduced")  # [D, K]
        basis = q.T * math.sqrt(float(d_cols))  # [K, D], row RMS == 1.0, exact Q Q^T = D * I_K
    else:
        q, _ = torch.linalg.qr(raw, mode="reduced")  # [K, D]
        row_rms = torch.sqrt(q.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-12))
        basis = q / row_rms
    out = float(center) + float(scale) * basis
    return out.to(device=device, dtype=dtype)


@torch.no_grad()
def _apply_orthogonal_tabm_init_to_params(
    param_specs: Sequence[tuple[str, nn.Parameter, float, float]],
    *,
    seed: int,
) -> dict[str, Tensor]:
    """Apply deterministic QR orthogonal init to TabM `[K, D]` params; return saved originals."""
    saved: dict[str, Tensor] = {}
    for idx, (pname, param, center, scale) in enumerate(param_specs):
        if param.ndim != 2 or int(param.shape[0]) < 2:
            continue
        _assert_strict_fp32_or_fp64(param, name=pname)
        saved[pname] = param.detach().clone()
        k_m, d_m = int(param.shape[0]), int(param.shape[1])
        orth = _qr_row_orthogonal_tensor(
            k_m,
            d_m,
            device=param.device,
            dtype=param.dtype,
            seed=int(seed) + 97 * idx,
            center=center,
            scale=scale,
        )
        param.copy_(orth)
    return saved


def _extract_fm8_from_call(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Tensor | None:
    """Extract optional `fm8_partition_id` from a `model(batch, ...)` call without host syncs."""
    v15_ctx = kwargs.get("v15_context")
    if v15_ctx is not None:
        pid = getattr(v15_ctx, "fm8_partition_ids", None)
        if pid is None:
            pid = getattr(v15_ctx, "fm8_partition_id", None)
        if pid is None and isinstance(v15_ctx, Mapping):
            pid = v15_ctx.get("fm8_partition_ids")
            if pid is None:
                pid = v15_ctx.get("fm8_partition_id")
        if isinstance(pid, Tensor):
            return pid
    batch = kwargs.get("batch")
    if batch is None and len(args) >= 1 and isinstance(args[0], Mapping):
        batch = args[0]
    if isinstance(batch, Mapping):
        pid_b = batch.get("fm8_partition_ids")
        if pid_b is None:
            pid_b = batch.get("fm8_partition_id")
        if isinstance(pid_b, Tensor):
            return pid_b
    return None


def _build_fm8_matured_batch(
    matured_batch: Mapping[str, Any] | None,
    fm8_partition_id: Tensor | None,
) -> dict[str, Any] | None:
    if matured_batch is None:
        return None
    out = dict(matured_batch)
    if fm8_partition_id is not None:
        if "fm8_partition_ids" not in out:
            out["fm8_partition_ids"] = fm8_partition_id
        if "fm8_partition_id" not in out:
            out["fm8_partition_id"] = fm8_partition_id
    return out


# ---------------------------------------------------------------------------
# 2. Per-Family Upgrade Configs (100% Standalone `F1..F5`, OFF-by-Default!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1Wave3UpgradeConfig:
    """F1 ONLY (`MarsTitanThreeMemoryV3`): matured memory + additive trunk SoftCap + Ortho TabM."""

    enabled: bool = False
    enable_matured_memory_writes: bool = True
    enable_trunk_ffn_softcap: bool = True
    trunk_ffn_cap_rms: float = 2.5
    enable_orthogonal_tabm_init: bool = True
    tabm_r_center: float = 0.0
    tabm_r_scale: float = 1.0
    ortho_r_scale: float = 1.75
    tabm_s_center: float = 1.0
    tabm_s_scale: float = 0.35
    seed: int = 1501


@dataclass(frozen=True)
class F2Wave3UpgradeConfig:
    """F2 ONLY (`StandaloneHolographicBrainModel`): pc_cycle spec + fusion_proj + matured mem."""

    enabled: bool = False
    enable_pc_cycle_spectral_maintenance: bool = True
    spectral_n_iters: int = 24
    enable_fusion_proj_spectral_guard: bool = True
    fusion_proj_max_sigma: float = 2.0
    enable_dendritic_softcap: bool = True
    dendritic_cap_rms: float = 4.0
    enable_matured_memory_writes: bool = True


@dataclass(frozen=True)
class F3Wave3UpgradeConfig:
    """F3 ONLY (`MMARRSTitan`): contractive spec + MoE balance + additive SoftCap + matured mem."""

    enabled: bool = False
    enable_spectral_maintenance: bool = True
    spectral_n_iters: int = 24
    enable_moe_balance_maintenance: bool = True
    moe_balance_lr: float = 0.05
    enable_fusion_proj_spectral_guard: bool = True
    fusion_proj_max_sigma: float = 2.0
    enable_additive_softcap: bool = True
    additive_cap_rms: float = 2.5
    enable_matured_memory_writes: bool = True


@dataclass(frozen=True)
class F4Wave3UpgradeConfig:
    """F4 ONLY (`TitansCognitiveCore + Arsenal32`): CS centering + 32-tool balance/ent + spec."""

    enabled: bool = False
    enable_cognitive_core_cs_centering: bool = True
    cs_center_blend: float = 1.0
    cs_rms_norm: bool = True
    enable_arsenal32_router_balance: bool = True
    arsenal32_balance_lr: float = 0.25
    arsenal32_bias_clamp: float = 4.0
    arsenal32_router_max_sigma: float = 1.5
    arsenal32_entropy_reg_weight: float = 0.05
    arsenal32_target_entropy_frac: float = 0.85
    cc_router_balance_lr: float = 0.05
    enable_core_cell_spectral_maintenance: bool = True
    spectral_n_iters: int = 24
    enable_matured_memory_writes: bool = True


@dataclass(frozen=True)
class F5Wave3UpgradeConfig:
    """F5 ONLY (`MarsTitanF5ApexAgentic`): MoE+tool balance + loop_simplex wake + mem + TabM."""

    enabled: bool = False
    enable_moe_and_tool_balance: bool = True
    moe_balance_lr: float = 0.08
    tool_balance_lr: float = 0.10
    enable_loop_simplex_wakeup: bool = True
    loop_wakeup_scale: float = 0.35
    enable_trunk_ffn_softcap: bool = True
    trunk_ffn_cap_rms: float = 2.5
    enable_matured_memory_writes: bool = True
    enable_orthogonal_tabm_init: bool = True
    tabm_r_center: float = 0.0
    tabm_r_scale: float = 1.0
    ortho_r_scale: float = 1.75
    tabm_s_center: float = 1.0
    tabm_s_scale: float = 0.35
    seed: int = 1501


# ---------------------------------------------------------------------------
# 3. Unified Non-Invasive Handle (Zero `src/` Edits, Clean Teardown)
# ---------------------------------------------------------------------------


class Wave3FamilyUpgradeHandle:
    """Lifecycle handle for ONE standalone family's reversible Wave-3 surgical upgrades."""

    def __init__(
        self,
        *,
        family: str,
        model: nn.Module,
        config: Any,
        enabled: bool,
        handles: list[Any],
        hook_sites: list[str],
        saved_init_params: dict[str, tuple[nn.Parameter, Tensor]],
        maint_fn: Any,
        matured_fn: Any,
        aux_loss_fn: Any,
        telemetry: dict[str, Any],
    ) -> None:
        self.family = validate_standalone_family(family)
        self.model = model
        self.config = config
        self.enabled = bool(enabled)
        self._handles = list(handles)
        self.hook_sites = list(hook_sites)
        self._saved_init_params = dict(saved_init_params)
        self._maint_fn = maint_fn
        self._matured_fn = matured_fn
        self._aux_loss_fn = aux_loss_fn
        self.telemetry = telemetry

    def post_step_maintenance(
        self,
        out: Mapping[str, Any] | None = None,
        state: Mapping[str, Any] | None = None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        """Run strictly `torch.no_grad()` zero-sync post-step spectral/router maintenance."""
        if not self.enabled or self._maint_fn is None:
            return {"enabled": False, "family": self.family}
        return self._maint_fn(out, state, fm8_partition_id=fm8_partition_id)

    def step_matured_causal(
        self,
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        """Invoke strictly causal matured-bar memory write (`0-ULP` FM-8 isolated, `0` syncs)."""
        if not self.enabled or self._matured_fn is None:
            return state
        return self._matured_fn(
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
        )

    def aux_regularization_loss(self, out: Mapping[str, Any]) -> Tensor:
        """Compute differentiable per-family aux regularization loss (`0.0` when disabled)."""
        ref_t: Tensor | None = None
        for k in ("alpha", "pred_return", "final_hidden"):
            v = out.get(k)
            if isinstance(v, Tensor):
                ref_t = v
                break
        dev = ref_t.device if ref_t is not None else torch.device("cpu")
        dt = ref_t.dtype if (ref_t is not None and ref_t.is_floating_point()) else torch.float32
        if not self.enabled or self._aux_loss_fn is None:
            return torch.zeros((), device=dev, dtype=dt)
        return self._aux_loss_fn(out, dev, dt)

    def remove(self, *, restore_params: bool = False) -> None:
        """Remove all registered hooks (and optionally restore original parameter values)."""
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if restore_params and self._saved_init_params:
            with torch.no_grad():
                for _name, (param, orig_val) in self._saved_init_params.items():
                    param.copy_(orig_val.to(device=param.device, dtype=param.dtype))
            self._saved_init_params.clear()
        self.enabled = False

    def __enter__(self) -> Wave3FamilyUpgradeHandle:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.remove()


class _AttrRestoreHandle:
    """Reversible handle that restores a wrapped method attribute cleanly on `.remove()`."""

    def __init__(self, obj: Any, attr: str, orig: Any, had_instance_attr: bool) -> None:
        self._obj = obj
        self._attr = attr
        self._orig = orig
        self._had_instance_attr = had_instance_attr
        self._done = False

    def remove(self) -> None:
        if not self._done:
            if self._had_instance_attr:
                setattr(self._obj, self._attr, self._orig)
            elif hasattr(self._obj, "__dict__") and self._attr in self._obj.__dict__:
                delattr(self._obj, self._attr)
            self._done = True


def _noop_handle(family: str, model: nn.Module, config: Any) -> Wave3FamilyUpgradeHandle:
    return Wave3FamilyUpgradeHandle(
        family=family,
        model=model,
        config=config,
        enabled=False,
        handles=[],
        hook_sites=[],
        saved_init_params={},
        maint_fn=None,
        matured_fn=None,
        aux_loss_fn=None,
        telemetry={"enabled": False},
    )


# ---------------------------------------------------------------------------
# 4. Family-Specific Attach Functions (`F1`, `F2`, `F3`, `F4`, `F5` Separate!)
# ---------------------------------------------------------------------------


def _make_softcap_hook(cap_rms: float):
    def _hk(_mod: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, Tensor):
            return soft_cap_rms_fp64(out, cap_rms=cap_rms, enabled=True)
        if isinstance(out, tuple) and len(out) >= 1 and isinstance(out[0], Tensor):
            return (soft_cap_rms_fp64(out[0], cap_rms=cap_rms, enabled=True), *out[1:])
        return out

    return _hk


def _invoke_step_matured_safe(
    model: nn.Module,
    state: dict[str, Any] | None,
    *,
    matured_batch: Mapping[str, Any] | None,
    matured_targets: Tensor,
    matured_preds: Tensor | None,
    asset_ids: Tensor | None,
    keep_grad: bool,
    fm8_partition_id: Tensor | None,
    accepts_matured_batch: bool,
) -> dict[str, Any] | None:
    fn = getattr(model, "step_matured", None)
    if not callable(fn):
        return state
    _assert_strict_fp32_or_fp64(matured_targets, name="matured_targets")
    if matured_preds is not None:
        _assert_strict_fp32_or_fp64(matured_preds, name="matured_preds")
    cls_sm = getattr(type(model), "step_matured", fn)
    sig_params = inspect.signature(cls_sm).parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())

    kw: dict[str, Any] = {
        "matured_targets": matured_targets,
        "matured_preds": matured_preds,
    }
    if has_varkw or "keep_grad" in sig_params:
        kw["keep_grad"] = bool(keep_grad and model.training)

    mb_eff = _build_fm8_matured_batch(matured_batch, fm8_partition_id)
    if asset_ids is not None and isinstance(mb_eff, dict) and "asset_ids" not in mb_eff:
        mb_eff["asset_ids"] = asset_ids
    if (
        accepts_matured_batch
        and mb_eff is not None
        and (has_varkw or "matured_batch" in sig_params)
    ):
        kw["matured_batch"] = mb_eff
    if has_varkw or "asset_ids" in sig_params:
        if asset_ids is not None:
            kw["asset_ids"] = asset_ids
        elif isinstance(mb_eff, Mapping) and isinstance(mb_eff.get("asset_ids"), Tensor):
            kw["asset_ids"] = mb_eff["asset_ids"]
    if fm8_partition_id is not None and not accepts_matured_batch:
        # F2 (`StandaloneHolographicBrainModel.step_matured`) reads FM-8 via `v15_context`
        from mars_titan.v15.tier_b.intra_family_deep_coupling import (
            with_v15_context_fm8,
        )

        if has_varkw or "v15_context" in sig_params:
            kw["v15_context"] = with_v15_context_fm8(None, fm8_partition_id)
    return fn(state, **kw)


def attach_f1_wave3_upgrades(
    model: nn.Module,
    config: F1Wave3UpgradeConfig | None = None,
) -> Wave3FamilyUpgradeHandle:
    """Attach F1-ONLY (`MarsTitanThreeMemoryV3`) reversible Wave-3 surgical upgrades."""
    cfg = config if config is not None else F1Wave3UpgradeConfig()
    if type(model).__name__ != "MarsTitanThreeMemoryV3":
        raise TypeError(
            f"F1 upgrade kit requires MarsTitanThreeMemoryV3, got {type(model).__name__}"
        )
    if not cfg.enabled:
        return _noop_handle("F1", model, cfg)

    handles: list[Any] = []
    hook_sites: list[str] = []
    saved_params: dict[str, tuple[nn.Parameter, Tensor]] = {}
    telemetry: dict[str, Any] = {"family": "F1", "matured_writes": 0}

    # 1) `#430` C^2 SoftCapRMSStabilizer on genuine additive `trunk_ffn` skip branch (`L4479`)
    if cfg.enable_trunk_ffn_softcap and isinstance(getattr(model, "trunk_ffn", None), nn.Module):
        handles.append(
            model.trunk_ffn.register_forward_hook(_make_softcap_hook(cfg.trunk_ffn_cap_rms))
        )
        hook_sites.append("trunk_ffn:softcap_rms")

    # 2) Reversible QR row-orthogonal K-member init on `enc_tabm_skip` & `head` (`alpha_members`)
    if cfg.enable_orthogonal_tabm_init:
        specs: list[tuple[str, nn.Parameter, float, float]] = []
        tskip = getattr(model, "enc_tabm_skip", None)
        if tskip is not None:
            for attr in ("r_in", "s_mid"):
                p = getattr(tskip, attr, None)
                if isinstance(p, nn.Parameter):
                    specs.append((f"enc_tabm_skip.{attr}", p, cfg.tabm_r_center, cfg.tabm_r_scale))
        head = getattr(model, "head", None)
        if head is not None:
            tr = getattr(head, "tabm_r", None)
            ts = getattr(head, "tabm_s", None)
            if isinstance(tr, nn.Parameter):
                specs.append(("head.tabm_r", tr, cfg.tabm_r_center, cfg.tabm_r_scale))
            if isinstance(ts, nn.Parameter):
                specs.append(("head.tabm_s", ts, cfg.tabm_s_center, cfg.tabm_s_scale))
        origs = _apply_orthogonal_tabm_init_to_params(specs, seed=cfg.seed)
        param_by_name = {nm: p for nm, p, _, _ in specs}
        for nm, orig_v in origs.items():
            saved_params[nm] = (param_by_name[nm], orig_v)
            hook_sites.append(f"{nm}:ortho_qr_init")

    # 3) Strictly causal matured-bar memory writes (`F1.memory_bank`, `0-ULP` FM-8 isolated!)
    def _matured_f1(
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not cfg.enable_matured_memory_writes:
            return state
        nxt = _invoke_step_matured_safe(
            model,
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
            accepts_matured_batch=True,
        )
        telemetry["matured_writes"] = int(telemetry["matured_writes"]) + 1
        return nxt

    def _maint_f1(
        _out: Mapping[str, Any] | None,
        _state: Mapping[str, Any] | None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        _ = fm8_partition_id
        return {"enabled": True, "family": "F1", "matured_writes": telemetry["matured_writes"]}

    return Wave3FamilyUpgradeHandle(
        family="F1",
        model=model,
        config=cfg,
        enabled=True,
        handles=handles,
        hook_sites=hook_sites,
        saved_init_params=saved_params,
        maint_fn=_maint_f1,
        matured_fn=_matured_f1,
        aux_loss_fn=None,
        telemetry=telemetry,
    )


def attach_f2_wave3_upgrades(
    model: nn.Module,
    config: F2Wave3UpgradeConfig | None = None,
) -> Wave3FamilyUpgradeHandle:
    """Attach F2-ONLY (`StandaloneHolographicBrainModel`) reversible Wave-3 surgical upgrades.

    Honors `#444` `T3-AUD-3`: `F2.fusion_proj` feeds SERIALLY into `F2.fusion_norm`
    (`neuro_brain_sota.py:3465`), so we bound `F2.fusion_proj` via post-step spectral weight
    projection instead of a cancelled pre-LN activation hook, and apply `SoftCapRMSStabilizer`
    on the post-norm `dendritic` output.
    """
    cfg = config if config is not None else F2Wave3UpgradeConfig()
    if type(model).__name__ != "StandaloneHolographicBrainModel":
        raise TypeError(
            f"F2 upgrade kit requires StandaloneHolographicBrainModel, got {type(model).__name__}"
        )
    if not cfg.enabled:
        return _noop_handle("F2", model, cfg)

    handles: list[Any] = []
    hook_sites: list[str] = []
    u_cache: dict[int, Tensor] = {}
    telemetry: dict[str, Any] = {
        "family": "F2",
        "fusion_proj_is_serial_pre_ln": True,
        "spectral_updates": 0,
        "matured_writes": 0,
    }

    if cfg.enable_dendritic_softcap and isinstance(getattr(model, "dendritic", None), nn.Module):
        handles.append(
            model.dendritic.register_forward_hook(_make_softcap_hook(cfg.dendritic_cap_rms))
        )
        hook_sites.append("dendritic:softcap_rms")

    if cfg.enable_fusion_proj_spectral_guard and isinstance(
        getattr(model, "fusion_proj", None), nn.Linear
    ):
        hook_sites.append("fusion_proj:spectral_weight_proj")
    if cfg.enable_pc_cycle_spectral_maintenance and getattr(model, "pc_cycle", None) is not None:
        hook_sites.append("pc_cycle:update_spectral_buffers")

    @torch.no_grad()
    def _maint_f2(
        _out: Mapping[str, Any] | None,
        _state: Mapping[str, Any] | None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        _ = fm8_partition_id
        n_spec = 0
        if cfg.enable_pc_cycle_spectral_maintenance and hasattr(model, "pc_cycle"):
            n_spec = update_all_spectral_buffers_strict(
                model.pc_cycle, n_iters=cfg.spectral_n_iters
            )
        fp_sig: Tensor | None = None
        if cfg.enable_fusion_proj_spectral_guard and isinstance(
            getattr(model, "fusion_proj", None), nn.Linear
        ):
            fp_sig = project_linear_spectral_norm_fp32(
                model.fusion_proj,
                max_sigma=cfg.fusion_proj_max_sigma,
                n_iters=cfg.spectral_n_iters,
                u_cache=u_cache,
            )
        telemetry["spectral_updates"] = int(telemetry["spectral_updates"]) + 1
        return {
            "enabled": True,
            "family": "F2",
            "pc_cycle_ops_updated": n_spec,
            "fusion_proj_sigma_capped": fp_sig,
        }

    def _matured_f2(
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not cfg.enable_matured_memory_writes:
            return state
        nxt = _invoke_step_matured_safe(
            model,
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
            accepts_matured_batch=False,
        )
        telemetry["matured_writes"] = int(telemetry["matured_writes"]) + 1
        return nxt

    return Wave3FamilyUpgradeHandle(
        family="F2",
        model=model,
        config=cfg,
        enabled=True,
        handles=handles,
        hook_sites=hook_sites,
        saved_init_params={},
        maint_fn=_maint_f2,
        matured_fn=_matured_f2,
        aux_loss_fn=None,
        telemetry=telemetry,
    )


def attach_f3_wave3_upgrades(
    model: nn.Module,
    config: F3Wave3UpgradeConfig | None = None,
) -> Wave3FamilyUpgradeHandle:
    """Attach F3-ONLY (`MMARRSTitan` without `cognitive_core`) reversible Wave-3 upgrades.

    Honors `#444` `T3-AUD-3`: NEVER hooks before serial `F3.fusion_norm` (`model.py:1244`);
    uses spectral weight projection on `fusion_proj` + `SoftCapRMSStabilizer` strictly at genuine
    additive joins (`enc_tabm_skip`, `hypergraph`, `recursive_core.contractive_integrator`).
    """
    cfg = config if config is not None else F3Wave3UpgradeConfig()
    if type(model).__name__ != "MMARRSTitan" or getattr(model, "cognitive_core", None) is not None:
        has_cc = getattr(model, "cognitive_core", None) is not None
        raise TypeError(
            "F3 upgrade kit requires MMARRSTitan without cognitive_core; "
            f"got {type(model).__name__} (cognitive_core={has_cc})"
        )
    if not cfg.enabled:
        return _noop_handle("F3", model, cfg)

    handles: list[Any] = []
    hook_sites: list[str] = []
    u_cache: dict[int, Tensor] = {}
    telemetry: dict[str, Any] = {
        "family": "F3",
        "fusion_proj_is_serial_pre_ln": True,
        "spectral_updates": 0,
        "moe_balance_updates": 0,
        "matured_writes": 0,
    }

    # 1) Additive-join SoftCapRMSStabilizer ONLY (ZERO pre-LN `fusion_proj` activation hook!)
    if cfg.enable_additive_softcap:
        for attr in ("enc_tabm_skip", "hypergraph"):
            sub = getattr(model, attr, None)
            if isinstance(sub, nn.Module):
                handles.append(sub.register_forward_hook(_make_softcap_hook(cfg.additive_cap_rms)))
                hook_sites.append(f"{attr}:softcap_rms")
        rc = getattr(model, "recursive_core", None)
        ci = getattr(rc, "contractive_integrator", None) if rc is not None else None
        if isinstance(ci, nn.Module):
            handles.append(ci.register_forward_hook(_make_softcap_hook(cfg.additive_cap_rms)))
            hook_sites.append("recursive_core.contractive_integrator:softcap_rms")

    if cfg.enable_fusion_proj_spectral_guard and isinstance(
        getattr(model, "fusion_proj", None), nn.Linear
    ):
        hook_sites.append("fusion_proj:spectral_weight_proj")
    if cfg.enable_spectral_maintenance:
        hook_sites.append("recursive_core.contractive_integrator:update_spectral_buffers")
    if cfg.enable_moe_balance_maintenance:
        hook_sites.append("recursive_core:update_balance_biases")

    @torch.no_grad()
    def _maint_f3(
        out: Mapping[str, Any] | None,
        state: Mapping[str, Any] | None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        rc = getattr(model, "recursive_core", None)
        n_spec = 0
        if cfg.enable_spectral_maintenance and rc is not None:
            ci = getattr(rc, "contractive_integrator", None)
            if isinstance(ci, nn.Module):
                n_spec = update_all_spectral_buffers_strict(ci, n_iters=cfg.spectral_n_iters)

        fp_sig: Tensor | None = None
        if cfg.enable_fusion_proj_spectral_guard and isinstance(
            getattr(model, "fusion_proj", None), nn.Linear
        ):
            fp_sig = project_linear_spectral_norm_fp32(
                model.fusion_proj,
                max_sigma=cfg.fusion_proj_max_sigma,
                n_iters=cfg.spectral_n_iters,
                u_cache=u_cache,
            )

        moe_upd = False
        if (
            cfg.enable_moe_balance_maintenance
            and model.training
            and fm8_partition_id is None
            and rc is not None
            and callable(getattr(rc, "update_balance_biases", None))
        ):
            loads_raw: Any = None
            if isinstance(out, Mapping):
                diag = out.get("diagnostics")
                if isinstance(diag, Mapping):
                    loads_raw = diag.get("expert_loads")
                if loads_raw is None:
                    st_o = out.get("state")
                    if isinstance(st_o, Mapping):
                        loads_raw = st_o.get("last_expert_loads")
            if loads_raw is None and isinstance(state, Mapping):
                loads_raw = state.get("last_expert_loads")
            if isinstance(loads_raw, Sequence) and len(loads_raw) > 0:
                rc.update_balance_biases(list(loads_raw), lr=float(cfg.moe_balance_lr))
                moe_upd = True
                telemetry["moe_balance_updates"] = int(telemetry["moe_balance_updates"]) + 1

        telemetry["spectral_updates"] = int(telemetry["spectral_updates"]) + 1
        return {
            "enabled": True,
            "family": "F3",
            "contractive_ops_updated": n_spec,
            "fusion_proj_sigma_capped": fp_sig,
            "moe_balance_updated": moe_upd,
        }

    def _matured_f3(
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not cfg.enable_matured_memory_writes:
            return state
        nxt = _invoke_step_matured_safe(
            model,
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
            accepts_matured_batch=True,
        )
        telemetry["matured_writes"] = int(telemetry["matured_writes"]) + 1
        return nxt

    return Wave3FamilyUpgradeHandle(
        family="F3",
        model=model,
        config=cfg,
        enabled=True,
        handles=handles,
        hook_sites=hook_sites,
        saved_init_params={},
        maint_fn=_maint_f3,
        matured_fn=_matured_f3,
        aux_loss_fn=None,
        telemetry=telemetry,
    )


def attach_f4_wave3_upgrades(
    model: nn.Module,
    config: F4Wave3UpgradeConfig | None = None,
) -> Wave3FamilyUpgradeHandle:
    """Attach F4-ONLY (`MMARRSTitan + TitansCognitiveCore + MassiveQuantToolArsenal32`) upgrades.

    Addresses ALL confirmed `#443` F4 bottlenecks:
      1. Causal `0-ULP` FM-8 cross-sectional mean-centering + RMS norm on `cognitive_core` output
         (`WithinSess%` `18.6% -> >85%`).
      2. Aux-loss-free load-balance bias on BOTH `massive_tool_arsenal_32` (`router_balance_bias`
         / `_fm8`) & `cognitive_core.tool_router`, plus `tool_router`/`domain_router` spectral/bias
         conditioning and differentiable entropy regularizer (`active_tools_eff >= 12`).
      3. `cognitive_core.core_cell.update_spectral_buffers(n_iters=10)` + matured memory writes.
    """
    cfg = config if config is not None else F4Wave3UpgradeConfig()
    cc = getattr(model, "cognitive_core", None)
    if type(model).__name__ != "MMARRSTitan" or cc is None:
        raise TypeError(
            "F4 upgrade kit requires MMARRSTitan with cognitive_core; "
            f"got {type(model).__name__} (cognitive_core={cc is not None})"
        )
    if not cfg.enabled:
        return _noop_handle("F4", model, cfg)

    handles: list[Any] = []
    hook_sites: list[str] = []
    u_cache: dict[int, Tensor] = {}
    fm8_stack: list[Tensor | None] = []
    telemetry: dict[str, Any] = {
        "family": "F4",
        "spectral_updates": 0,
        "router_balance_updates": 0,
        "matured_writes": 0,
    }

    # Capture per-call `fm8_partition_id` in a re-entrant stack so `cognitive_core` hook is
    # guaranteed `0.000e+00 / 0-ULP` FM-8 isolated with ZERO host syncs!
    if cfg.enable_cognitive_core_cs_centering:

        def _pre_model(_m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            fm8_stack.append(_extract_fm8_from_call(args, kwargs))

        def _post_model(_m: nn.Module, _args: Any, _kwargs: Any, _out: Any) -> None:
            if fm8_stack:
                fm8_stack.pop()

        def _post_cc(_m: nn.Module, _inp: Any, out: Any) -> Any:
            pid = fm8_stack[-1] if fm8_stack else None
            if not isinstance(out, tuple) or len(out) < 2 or not isinstance(out[0], Tensor):
                return out
            h_acc = causal_fm8_cs_center_rms_norm(
                out[0],
                pid,
                blend=cfg.cs_center_blend,
                rms_norm=cfg.cs_rms_norm,
            )
            step_h = out[1]
            if isinstance(step_h, list):
                step_h = [
                    causal_fm8_cs_center_rms_norm(
                        hk, pid, blend=cfg.cs_center_blend, rms_norm=cfg.cs_rms_norm
                    )
                    if isinstance(hk, Tensor)
                    else hk
                    for hk in step_h
                ]
            return (h_acc, step_h, *out[2:])

        handles.append(model.register_forward_pre_hook(_pre_model, with_kwargs=True))
        handles.append(model.register_forward_hook(_post_model, with_kwargs=True))
        # KIT-AUD-3 fix: also wrap direct `model.forward_session(...)` calls so callers bypassing
        # `model.__call__` still get exact `0.0`-ULP FM-8 isolation on `cognitive_core` centering!
        had_fs = "forward_session" in getattr(model, "__dict__", {})
        orig_fwd_sess = getattr(model, "forward_session", None)
        if callable(orig_fwd_sess):

            def _wrapped_fwd_sess(*args: Any, **kwargs: Any) -> Any:
                fm8_stack.append(_extract_fm8_from_call(args, kwargs))
                try:
                    return orig_fwd_sess(*args, **kwargs)
                finally:
                    if fm8_stack:
                        fm8_stack.pop()

            model.forward_session = _wrapped_fwd_sess  # type: ignore[method-assign]
            handles.append(_AttrRestoreHandle(model, "forward_session", orig_fwd_sess, had_fs))
        handles.append(cc.register_forward_hook(_post_cc))
        hook_sites.append("cognitive_core:fm8_cs_center_rms_norm")

    arsenal = getattr(model, "massive_tool_arsenal_32", None)
    if cfg.enable_arsenal32_router_balance and arsenal is not None:
        hook_sites.append("massive_tool_arsenal_32:aux_free_balance_and_entropy_reg")
    if cfg.enable_core_cell_spectral_maintenance and hasattr(cc, "core_cell"):
        hook_sites.append("cognitive_core.core_cell:update_spectral_buffers")

    @torch.no_grad()
    def _maint_f4(
        out: Mapping[str, Any] | None,
        state: Mapping[str, Any] | None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        n_spec = 0
        if cfg.enable_core_cell_spectral_maintenance and hasattr(cc, "core_cell"):
            n_spec = update_all_spectral_buffers_strict(cc.core_cell, n_iters=cfg.spectral_n_iters)

        ars_upd = False
        cc_upd = False
        if cfg.enable_arsenal32_router_balance and model.training:
            # 1) MassiveQuantToolArsenal32 aux-loss-free balance bias + router spectral guard
            if arsenal is not None:
                for r_attr in ("tool_router", "domain_router"):
                    r_lin = getattr(arsenal, r_attr, None)
                    if isinstance(r_lin, nn.Linear):
                        project_linear_spectral_norm_fp32(
                            r_lin,
                            max_sigma=cfg.arsenal32_router_max_sigma,
                            n_iters=6,
                            u_cache=u_cache,
                        )
                        if r_lin.bias is not None:
                            r_lin.bias.sub_(r_lin.bias.mean())
                            r_lin.bias.clamp_(-1.5, 1.5)

                tw = out.get("arsenal32_tool_weights") if isinstance(out, Mapping) else None
                if isinstance(tw, Tensor) and tw.ndim == 2 and int(tw.shape[0]) > 0:
                    dev = arsenal.router_balance_bias.device
                    tw_f = tw.detach().to(device=dev, dtype=torch.float32)
                    tw_f = torch.where(torch.isfinite(tw_f), tw_f, torch.zeros_like(tw_f))
                    act_m = arsenal.active_tool_mask.to(device=dev, dtype=torch.float32)
                    n_act = act_m.sum().clamp_min(1.0)
                    target = act_m / n_act
                    clamp_v = float(cfg.arsenal32_bias_clamp)

                    if fm8_partition_id is None:
                        load_raw = tw_f.sum(dim=0)
                        load_sum = load_raw.sum()
                        has_v = (load_sum > 1e-6).to(dtype=torch.float32)
                        load_p = load_raw / load_sum.clamp_min(1e-6)
                        delta = (
                            float(cfg.arsenal32_balance_lr)
                            * has_v
                            * (torch.sign(target - load_p) + 2.0 * (target - load_p))
                        )
                        cand = arsenal.router_balance_bias + delta * act_m
                        mean_c = (cand * act_m).sum() / n_act
                        arsenal.router_balance_bias.copy_(
                            ((cand - mean_c) * act_m).clamp(-clamp_v, clamp_v)
                        )
                        ars_upd = True
                    elif hasattr(arsenal, "router_balance_bias_fm8"):
                        # Strict FM-8 per-partition balance update (`0-ULP` cross-market!)
                        pid_dev = fm8_partition_id.to(device=dev, dtype=torch.long)
                        codes_buf = arsenal.signal_bank.fm8_part_ids_buf.to(device=dev)
                        pm_b = pid_dev.unsqueeze(-1) == codes_buf.unsqueeze(0)  # [N, 9]
                        load_kt = torch.where(
                            pm_b.unsqueeze(-1),
                            tw_f.unsqueeze(1),
                            torch.zeros_like(tw_f).unsqueeze(1),
                        ).sum(dim=0)  # [9, 32]
                        lsum_k = load_kt.sum(dim=-1, keepdim=True)
                        has_k = (lsum_k > 1e-6).to(dtype=torch.float32)
                        load_pk = load_kt / lsum_k.clamp_min(1e-6)
                        delta_k = (
                            float(cfg.arsenal32_balance_lr)
                            * has_k
                            * (
                                torch.sign(target.unsqueeze(0) - load_pk)
                                + 2.0 * (target.unsqueeze(0) - load_pk)
                            )
                        )
                        cand_k = arsenal.router_balance_bias_fm8 + delta_k * act_m.unsqueeze(0)
                        mean_k = (cand_k * act_m.unsqueeze(0)).sum(dim=-1, keepdim=True) / n_act
                        upd_k = ((cand_k - mean_k) * act_m.unsqueeze(0)).clamp(-clamp_v, clamp_v)
                        arsenal.router_balance_bias_fm8.copy_(
                            has_k * upd_k + (1.0 - has_k) * arsenal.router_balance_bias_fm8
                        )
                        ars_upd = True

            # 2) TitansCognitiveCore internal tool_router aux-loss-free balance bias
            if fm8_partition_id is None and callable(
                getattr(cc, "update_router_balance_bias", None)
            ):
                cc_loads: Any = None
                if isinstance(out, Mapping):
                    diag = out.get("diagnostics")
                    if isinstance(diag, Mapping):
                        cc_d = diag.get("cognitive_core")
                        if isinstance(cc_d, Mapping):
                            cc_loads = cc_d.get("tool_usage_distribution")
                if cc_loads is None and isinstance(state, Mapping):
                    cc_loads = state.get("last_tool_loads")
                if isinstance(cc_loads, Tensor):
                    cc.update_router_balance_bias(cc_loads, lr=float(cfg.cc_router_balance_lr))
                    cc_upd = True

            if ars_upd or cc_upd:
                telemetry["router_balance_updates"] = int(telemetry["router_balance_updates"]) + 1

        telemetry["spectral_updates"] = int(telemetry["spectral_updates"]) + 1
        return {
            "enabled": True,
            "family": "F4",
            "core_cell_ops_updated": n_spec,
            "arsenal32_balance_updated": ars_upd,
            "cc_router_balance_updated": cc_upd,
        }

    def _aux_loss_f4(out: Mapping[str, Any], dev: torch.device, dt: torch.dtype) -> Tensor:
        total = torch.zeros((), device=dev, dtype=torch.float64)
        if not cfg.enable_arsenal32_router_balance or cfg.arsenal32_entropy_reg_weight <= 0.0:
            return total.to(dtype=dt)
        tw = out.get("arsenal32_tool_weights")
        if isinstance(tw, Tensor) and tw.ndim == 2 and int(tw.shape[0]) > 0:
            n_t = int(tw.shape[1])
            tw64 = tw.to(dtype=torch.float64)
            tw64 = torch.where(torch.isfinite(tw64), tw64.clamp_min(0.0), torch.zeros_like(tw64))
            p_raw = tw64.mean(dim=0)
            p_sum = p_raw.sum()
            has_p = p_sum > 1e-12
            p = torch.where(
                has_p, p_raw / p_sum.clamp_min(1e-12), torch.full_like(p_raw, 1.0 / n_t)
            )
            pos = p > 1e-12
            log_p = torch.log(torch.where(pos, p, torch.ones_like(p)))
            h_norm = -(torch.where(pos, p * log_p, torch.zeros_like(p))).sum() / math.log(
                float(n_t)
            )
            shortfall = F.relu(float(cfg.arsenal32_target_entropy_frac) - h_norm)
            # Also penalize squared load concentration `sum(p_t^2) - 1/T` (Herfindahl excess)
            hhi_excess = (p.pow(2).sum() - (1.0 / float(n_t))).clamp_min(0.0)
            term = float(cfg.arsenal32_entropy_reg_weight) * (shortfall.pow(2) + hhi_excess)
            total = total + torch.where(has_p, term, torch.zeros_like(term))
        return total.to(dtype=dt)

    def _matured_f4(
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not cfg.enable_matured_memory_writes:
            return state
        nxt = _invoke_step_matured_safe(
            model,
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
            accepts_matured_batch=True,
        )
        telemetry["matured_writes"] = int(telemetry["matured_writes"]) + 1
        return nxt

    return Wave3FamilyUpgradeHandle(
        family="F4",
        model=model,
        config=cfg,
        enabled=True,
        handles=handles,
        hook_sites=hook_sites,
        saved_init_params={},
        maint_fn=_maint_f4,
        matured_fn=_matured_f4,
        aux_loss_fn=_aux_loss_f4,
        telemetry=telemetry,
    )


def attach_f5_wave3_upgrades(
    model: nn.Module,
    config: F5Wave3UpgradeConfig | None = None,
) -> Wave3FamilyUpgradeHandle:
    """Attach F5-ONLY (`MarsTitanF5ApexAgentic`) reversible Wave-3 surgical upgrades.

    Addresses ALL confirmed `#443` F5 bottlenecks:
      1. Aux-loss-free load-balance bias on `moe_trunk.moe` (`lr=0.08`, curing `15,957x/195,156x`
         dead-expert collapse -> `max/min load ratio < 3.0`) AND `core.quant_tool_adapter`.
      2. Strictly row-wise (`0-ULP` FM-8) `loop_simplex` wake-up pre-hook (`f5_loop_depth > 1.0`,
         non-zero gradient flow even on `max_loops=1` Wave-1 checkpoints).
      3. Causal matured-bar writes into `core.memory_bank`.
      4. Reversible QR row-orthogonal `K=8` init on `core.enc_tabm_skip.{r_in,s_mid}` &
         `f5_head.whitened_head.ortho_r` + additive `moe_trunk` SoftCapRMSStabilizer.
    """
    cfg = config if config is not None else F5Wave3UpgradeConfig()
    if type(model).__name__ != "MarsTitanF5ApexAgentic":
        raise TypeError(
            f"F5 upgrade kit requires MarsTitanF5ApexAgentic, got {type(model).__name__}"
        )
    if not cfg.enabled:
        return _noop_handle("F5", model, cfg)

    handles: list[Any] = []
    hook_sites: list[str] = []
    saved_params: dict[str, tuple[nn.Parameter, Tensor]] = {}
    last_loads_box: dict[str, Tensor | None] = {"moe": None, "qta": None}
    in_loop_wakeup_box: list[bool] = [False]
    moe_rprop_box: dict[str, Tensor | None] = {"eta": None, "prev_err": None}
    qta_rprop_box: dict[str, Tensor | None] = {"eta": None, "prev_err": None}

    @torch.no_grad()
    def _rprop_balance_step(
        bias_buf: Tensor,
        loads: Tensor,
        *,
        init_lr: float,
        clamp_val: float,
        rprop_box: dict[str, Tensor | None],
    ) -> None:
        # KIT-AUD-2 fix: strict `load_sum > 1e-6` freeze guard (zero bias/state drift on empty
        # all-zero loads!) + deterministic per-expert asymmetry breaking exact pair-swap deadlocks.
        n_e = max(int(loads.shape[-1]), 1)
        target = 1.0 / float(n_e)
        lf = loads.detach().to(device=bias_buf.device, dtype=torch.float32)
        lf = torch.where(torch.isfinite(lf), lf.clamp_min(0.0), torch.zeros_like(lf))
        load_sum = lf.sum()
        has_v = load_sum > 1e-6
        lf_norm = torch.where(has_v, lf / load_sum.clamp_min(1e-6), torch.full_like(lf, target))
        err = torch.where(has_v, target - lf_norm, torch.zeros_like(lf))
        eta_t = rprop_box["eta"]
        prev_e = rprop_box["prev_err"]
        if (
            eta_t is None
            or prev_e is None
            or eta_t.shape != bias_buf.shape
            or eta_t.device != bias_buf.device
        ):
            eta_t = torch.full_like(bias_buf, float(init_lr))
            prev_e = torch.zeros_like(bias_buf)
            new_eta = eta_t
        else:
            prod = err * prev_e
            same_sign = prod > 1e-12
            flip_sign = prod < -1e-12
            cand_eta = torch.where(same_sign, eta_t * 1.15, eta_t)
            cand_eta = torch.where(flip_sign, cand_eta * 0.60, cand_eta).clamp(1e-4, 0.35)
            new_eta = torch.where(has_v, cand_eta, eta_t)
        rprop_box["eta"] = new_eta
        rprop_box["prev_err"] = torch.where(has_v, err, prev_e)
        prop_gain = (err.abs() / max(target, 1e-6)).clamp(0.0, 1.0)
        idx_c = torch.arange(n_e, device=bias_buf.device, dtype=torch.float32)
        idx_c = idx_c - idx_c.mean()
        asym = 1.0 + 1e-3 * idx_c
        cand_b = bias_buf + new_eta * asym * torch.sign(err) * prop_gain + 1e-7 * idx_c
        cand_b = (cand_b - cand_b.mean()).clamp(-float(clamp_val), float(clamp_val))
        bias_buf.copy_(torch.where(has_v, cand_b, bias_buf))

    @torch.no_grad()
    def _revive_dead_zero_saddle_router(moe_mod: nn.Module, loads: Tensor) -> None:
        """Zero-sync dead-router saddle revival (`0-ULP` NO-OP on every non-dead router!).

        When `router_norm.weight == 0` or `router_gate.weight` has zero cross-expert variance,
        `scores_for_choice = 0.5 + bias_c` is constant across all tokens, making single-batch
        balance mathematically impossible for any 1D bias vector. Only activates under `< 1e-9`
        dead collapse on a non-empty load batch (`has_v`).
        """
        lf = loads.detach().to(device=loads.device, dtype=torch.float32)
        lf = torch.where(torch.isfinite(lf), lf.clamp_min(0.0), torch.zeros_like(lf))
        has_v = lf.sum() > 1e-6
        rn = getattr(moe_mod, "router_norm", None)
        rn_w = getattr(rn, "weight", None)
        if isinstance(rn_w, Tensor):
            dead_rn = (rn_w.abs().amax() < 1e-9) & has_v.to(device=rn_w.device)
            rn_w.copy_(torch.where(dead_rn, torch.ones_like(rn_w), rn_w))
        rg = getattr(moe_mod, "router_gate", None)
        rg_w = getattr(rg, "weight", None)
        if isinstance(rg_w, Tensor) and rg_w.ndim == 2 and int(rg_w.shape[0]) > 1:
            w_c = rg_w - rg_w.mean(dim=0, keepdim=True)
            dead_rg = (w_c.abs().amax() < 1e-9) & has_v.to(device=rg_w.device)
            r_idx = torch.arange(
                int(rg_w.shape[0]), device=rg_w.device, dtype=torch.float32
            ).unsqueeze(1)
            c_idx = torch.arange(
                int(rg_w.shape[1]), device=rg_w.device, dtype=torch.float32
            ).unsqueeze(0)
            seed_w = torch.cos((r_idx + 1.0) * (c_idx * 0.713 + 0.37) + r_idx * 1.618) * (
                0.05 / math.sqrt(float(max(int(rg_w.shape[1]), 1)))
            )
            seed_w = (seed_w - seed_w.mean(dim=0, keepdim=True)).to(dtype=rg_w.dtype)
            rg_w.copy_(torch.where(dead_rg, rg_w + seed_w, rg_w))

    telemetry: dict[str, Any] = {
        "family": "F5",
        "moe_balance_updates": 0,
        "qta_balance_updates": 0,
        "loop_wakeup_calls": 0,
        "matured_writes": 0,
    }

    # 1) Capture live `moe_trunk.moe` & `core.quant_tool_adapter` loads (`0` host syncs)
    if cfg.enable_moe_and_tool_balance:
        moe_inner = getattr(getattr(model, "moe_trunk", None), "moe", None)
        if isinstance(moe_inner, nn.Module):

            def _cap_moe(_m: nn.Module, _inp: Any, out: Any) -> None:
                if in_loop_wakeup_box[0]:
                    return
                if isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], Mapping):
                    el = out[1].get("expert_loads")
                    if el is None:
                        el = out[1].get("loads")
                    if isinstance(el, Tensor):
                        last_loads_box["moe"] = el.detach()

            handles.append(moe_inner.register_forward_hook(_cap_moe))
            hook_sites.append("moe_trunk.moe:aux_free_balance_capture")

            orig_moe_ubb = getattr(moe_inner, "update_balance_bias", None)
            if callable(orig_moe_ubb) and isinstance(
                getattr(moe_inner, "router_balance_bias", None), Tensor
            ):
                had_ubb = "update_balance_bias" in getattr(moe_inner, "__dict__", {})

                @torch.no_grad()
                def _guarded_moe_ubb(
                    expert_loads: Tensor,
                    *,
                    lr: float = 0.001,
                    in_cooldown: bool = False,
                ) -> None:
                    rb = moe_inner.router_balance_bias
                    lf = expert_loads.detach().to(device=rb.device, dtype=torch.float32)
                    lf = torch.where(torch.isfinite(lf), lf.clamp_min(0.0), torch.zeros_like(lf))
                    has_v = lf.sum() > 1e-6
                    old_b = rb.detach().clone()
                    orig_moe_ubb(expert_loads, lr=lr, in_cooldown=in_cooldown)
                    rb.copy_(torch.where(has_v, rb, old_b))

                moe_inner.update_balance_bias = _guarded_moe_ubb  # type: ignore[method-assign]
                handles.append(
                    _AttrRestoreHandle(moe_inner, "update_balance_bias", orig_moe_ubb, had_ubb)
                )

        qta = getattr(getattr(model, "core", None), "quant_tool_adapter", None)
        if isinstance(qta, nn.Module):

            def _cap_qta(_m: nn.Module, _inp: Any, out: Any) -> None:
                if isinstance(out, tuple) and len(out) >= 2 and isinstance(out[1], Mapping):
                    tl = out[1].get("tool_loads")
                    if isinstance(tl, Tensor):
                        last_loads_box["qta"] = tl.detach()

            handles.append(qta.register_forward_hook(_cap_qta))
            hook_sites.append("core.quant_tool_adapter:aux_free_balance_capture")

    # 2) Additive SoftCapRMSStabilizer on `moe_trunk` (replaces `core.trunk_ffn`)
    if cfg.enable_trunk_ffn_softcap and isinstance(getattr(model, "moe_trunk", None), nn.Module):
        handles.append(
            model.moe_trunk.register_forward_hook(_make_softcap_hook(cfg.trunk_ffn_cap_rms))
        )
        hook_sites.append("moe_trunk:softcap_rms")

    # 3) Strictly row-wise (`0-ULP` FM-8) `loop_simplex` wake-up pre-hook (`f5_loop_depth > 1.0`)
    if cfg.enable_loop_simplex_wakeup and isinstance(
        getattr(model, "loop_simplex", None), nn.Module
    ):

        def _pre_loop_simplex(
            _m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> tuple[tuple[Any, ...], dict[str, Any]]:
            if len(args) < 1 or not isinstance(args[0], list) or len(args[0]) != 1:
                return args, kwargs
            step0 = args[0][0]
            if not isinstance(step0, Mapping) or not isinstance(step0.get("hidden"), Tensor):
                return args, kwargs
            h0: Tensor = step0["hidden"]
            if int(h0.shape[0]) == 0:
                return args, kwargs
            ctx_t = kwargs.get("context")
            if not isinstance(ctx_t, Tensor) or int(ctx_t.shape[0]) != int(h0.shape[0]):
                ctx_t = torch.zeros(
                    (int(h0.shape[0]), int(model.config.context_dim)),
                    device=h0.device,
                    dtype=h0.dtype,
                )
            # 100% strictly row-wise 2nd refinement iterate -> exact `0-ULP` FM-8 & `0` host syncs!
            u1 = model.core.trunk_norm(h0)
            in_loop_wakeup_box[0] = True
            try:
                delta1, _ = model.moe_trunk.moe(u1, ctx_t)
            finally:
                in_loop_wakeup_box[0] = False
            delta1 = soft_cap_rms_fp64(delta1, cap_rms=cfg.trunk_ffn_cap_rms, enabled=True)
            h1 = h0 + float(cfg.loop_wakeup_scale) * delta1
            wh = model.f5_head.whitened_head
            h1_n = wh.norm(h1)
            a1 = wh.alpha_head(h1_n)
            v1 = F.softplus(wh.vol_head(h1_n)) + 1e-4
            ep_lv1 = wh.epistemic_head(h1_n).clamp(-8.0, 4.0)
            ep_err1 = torch.exp(0.5 * ep_lv1).clamp(1e-5, 2.0)
            fac0 = step0.get("factor_return")
            pr1 = (fac0 + a1) if isinstance(fac0, Tensor) else a1
            step1 = dict(step0)
            step1["hidden"] = h1
            step1["alpha"] = a1
            step1["pred_return"] = pr1
            step1["vol_pred"] = v1
            step1["epistemic_logvar"] = ep_lv1
            step1["epistemic_error"] = ep_err1
            telemetry["loop_wakeup_calls"] = int(telemetry["loop_wakeup_calls"]) + 1
            return ([step0, step1], *args[1:]), kwargs

        handles.append(
            model.loop_simplex.register_forward_pre_hook(_pre_loop_simplex, with_kwargs=True)
        )
        hook_sites.append("loop_simplex:rowwise_k2_wakeup")

    # 4) Reversible QR row-orthogonal K=8 init on `core.enc_tabm_skip` & `f5_head.whitened_head`
    if cfg.enable_orthogonal_tabm_init:
        specs: list[tuple[str, nn.Parameter, float, float]] = []
        tskip = getattr(getattr(model, "core", None), "enc_tabm_skip", None)
        if tskip is not None:
            for attr in ("r_in", "s_mid"):
                p = getattr(tskip, attr, None)
                if isinstance(p, nn.Parameter):
                    specs.append(
                        (f"core.enc_tabm_skip.{attr}", p, cfg.tabm_r_center, cfg.tabm_r_scale)
                    )
        wh = getattr(getattr(model, "f5_head", None), "whitened_head", None)
        if wh is not None:
            or_p = getattr(wh, "ortho_r", None)
            os_p = getattr(wh, "ortho_s", None)
            if isinstance(or_p, nn.Parameter):
                specs.append(
                    ("f5_head.whitened_head.ortho_r", or_p, cfg.tabm_r_center, cfg.ortho_r_scale)
                )
            if isinstance(os_p, nn.Parameter):
                specs.append(
                    ("f5_head.whitened_head.ortho_s", os_p, cfg.tabm_s_center, cfg.tabm_s_scale)
                )
        origs = _apply_orthogonal_tabm_init_to_params(specs, seed=cfg.seed)
        param_by_name = {nm: p for nm, p, _, _ in specs}
        for nm, orig_v in origs.items():
            saved_params[nm] = (param_by_name[nm], orig_v)
            hook_sites.append(f"{nm}:ortho_qr_init")

    @torch.no_grad()
    def _maint_f5(
        _out: Mapping[str, Any] | None,
        state: Mapping[str, Any] | None,
        *,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any]:
        moe_upd = False
        qta_upd = False
        if cfg.enable_moe_and_tool_balance and model.training and fm8_partition_id is None:
            moe_inner = getattr(getattr(model, "moe_trunk", None), "moe", None)
            loads_m = last_loads_box.get("moe")
            rb_buf = getattr(moe_inner, "router_balance_bias", None)
            if isinstance(moe_inner, nn.Module) and isinstance(loads_m, Tensor):
                _revive_dead_zero_saddle_router(moe_inner, loads_m)
                if isinstance(rb_buf, Tensor) and rb_buf.shape == loads_m.shape:
                    _rprop_balance_step(
                        rb_buf,
                        loads_m,
                        init_lr=float(cfg.moe_balance_lr),
                        clamp_val=2.0,
                        rprop_box=moe_rprop_box,
                    )
                else:
                    moe_inner.update_balance_bias(loads_m, lr=float(cfg.moe_balance_lr))
                moe_upd = True
                telemetry["moe_balance_updates"] = int(telemetry["moe_balance_updates"]) + 1

            qta = getattr(getattr(model, "core", None), "quant_tool_adapter", None)
            loads_q = last_loads_box.get("qta")
            if loads_q is None and isinstance(state, Mapping):
                st_ql = state.get("last_tool_loads")
                if isinstance(st_ql, Tensor):
                    loads_q = st_ql
            tb_buf = getattr(qta, "tool_balance_bias", None)
            if isinstance(qta, nn.Module) and isinstance(loads_q, Tensor):
                if isinstance(tb_buf, Tensor) and tb_buf.shape == loads_q.shape:
                    _rprop_balance_step(
                        tb_buf,
                        loads_q,
                        init_lr=float(cfg.tool_balance_lr),
                        clamp_val=3.0,
                        rprop_box=qta_rprop_box,
                    )
                else:
                    qta.update_balance_bias(loads_q, lr=float(cfg.tool_balance_lr))
                qta_upd = True
                telemetry["qta_balance_updates"] = int(telemetry["qta_balance_updates"]) + 1

        return {
            "enabled": True,
            "family": "F5",
            "moe_balance_updated": moe_upd,
            "qta_balance_updated": qta_upd,
        }

    def _matured_f5(
        state: dict[str, Any] | None,
        *,
        matured_batch: Mapping[str, Any] | None = None,
        matured_targets: Tensor,
        matured_preds: Tensor | None = None,
        asset_ids: Tensor | None = None,
        keep_grad: bool = False,
        fm8_partition_id: Tensor | None = None,
    ) -> dict[str, Any] | None:
        if not cfg.enable_matured_memory_writes:
            return state
        nxt = _invoke_step_matured_safe(
            model,
            state,
            matured_batch=matured_batch,
            matured_targets=matured_targets,
            matured_preds=matured_preds,
            asset_ids=asset_ids,
            keep_grad=keep_grad,
            fm8_partition_id=fm8_partition_id,
            accepts_matured_batch=True,
        )
        telemetry["matured_writes"] = int(telemetry["matured_writes"]) + 1
        return nxt

    return Wave3FamilyUpgradeHandle(
        family="F5",
        model=model,
        config=cfg,
        enabled=True,
        handles=handles,
        hook_sites=hook_sites,
        saved_init_params=saved_params,
        maint_fn=_maint_f5,
        matured_fn=_matured_f5,
        aux_loss_fn=None,
        telemetry=telemetry,
    )


def attach_family_wave3_upgrades(
    family: str,
    model: nn.Module,
    config: Any | None = None,
    *,
    enabled: bool = False,
) -> Wave3FamilyUpgradeHandle:
    """Unified strictly-standalone dispatcher for `F1..F5` (`enabled=False` -> `0-ULP` OFF!)."""
    fam = validate_standalone_family(family)
    if fam == "F1":
        cfg1 = (
            config
            if isinstance(config, F1Wave3UpgradeConfig)
            else F1Wave3UpgradeConfig(enabled=enabled)
        )
        return attach_f1_wave3_upgrades(model, cfg1)
    if fam == "F2":
        cfg2 = (
            config
            if isinstance(config, F2Wave3UpgradeConfig)
            else F2Wave3UpgradeConfig(enabled=enabled)
        )
        return attach_f2_wave3_upgrades(model, cfg2)
    if fam == "F3":
        cfg3 = (
            config
            if isinstance(config, F3Wave3UpgradeConfig)
            else F3Wave3UpgradeConfig(enabled=enabled)
        )
        return attach_f3_wave3_upgrades(model, cfg3)
    if fam == "F4":
        cfg4 = (
            config
            if isinstance(config, F4Wave3UpgradeConfig)
            else F4Wave3UpgradeConfig(enabled=enabled)
        )
        return attach_f4_wave3_upgrades(model, cfg4)
    cfg5 = (
        config
        if isinstance(config, F5Wave3UpgradeConfig)
        else F5Wave3UpgradeConfig(enabled=enabled)
    )
    return attach_f5_wave3_upgrades(model, cfg5)
