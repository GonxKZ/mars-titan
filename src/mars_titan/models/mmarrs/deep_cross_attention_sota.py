"""Google Research DeepCrossAttention (DCA, arXiv:2502.06785v2, ICML 2025) for MARS-TITAN.

Authentic implementation of Generalized Residual Networks (**GRN-v1**, **GRN-v2**, **GRN-v3**)
and 3-way independent **Q/K/V DeepCrossAttention (DCA)** verified directly against Section 3,
Figure 3 (`grn-diagram.png`), Figure 4 (`dca-diagram.png`), and Appendix H of Heddes, Javanmard
et al. (ICML 2025, `https://arxiv.org/html/2502.06785v2`), engineered for Blackwell (`sm_120`
RTX PRO 6000 & `sm_121` DGX GB10) with:

  - **Zero host-syncs** (`audit_zero_host_syncs == 0`, 0 runtime `torch.tensor()` allocations),
  - **Custom Fused Blackwell Triton GPU Kernel** (`triton_dca_depth_mix` registered via
    `torch.library.custom_op` + `register_fake` + `register_autograd` for zero graph breaks under
    `torch.compile(mode="default", dynamic=True)`): fuses NaN/Inf sanitization, RMSNorm, dynamic
    dot-product routing, ReLU + cap gating, and weighted depth summation into ONE coalesced HBM
    pass over `[L, N, D]` (`num_stages=2`, `num_warps=4`, `eviction_policy="evict_first"`, 0 KB
    dynamic SMEM << 100 KB/CTA Blackwell ceiling, deterministic atomic-free tiled backward).
  - **Exact Identity-at-Init (`<1e-6`)**: telescoping delta basis
    `G_t = [h^(0), h^(1)-h^(0), ..., h^(t-1)-h^(t-2)]` with `b_t = 1` and `w_t = 0` inside
    `ReLU(b_t + (1/sqrt(D)) * <w_t, RMSNorm(G_t)>)` (exact Figure 3!), giving:
      1. `g_t(x) == h^(t-1)` identically at step 0 (seamless retrofit onto pretrained models),
      2. **LIVE step-0 gradient** into `w_t` because `b_t + 0 = +1.0 > 0` -> `ReLU'(+1.0) = 1.0`,
      3. Learned negative bias pruning (`b_t < 0` -> `ReLU = 0`, matching Appendix H Fig. 10).
  - **Strict `<0.20%` Parameter Overhead** across ALL 4 independent MARS-TITAN families at both
    `D=128` (`0.131%–0.175%`) and `D=256` (`0.071%–0.091%`), with routing parameters cleanly
    named `*.depth_router.bias` / `*.depth_router.dyn_weight` so `muP` and `ScheduleFreeMuon`
    keep them strictly out of Newton-Schulz-5 with `weight_decay = 0.0`.
  - **Non-Invasive Adapters (`attach_dca_to_model`)** across ALL 4 families (zero edits to
    existing model files), including F3 `DCA + mHC` Sinkhorn composition (`use_mhc=True`).

Numerical Stability Risk & Performance Summary (`write-numerically-stable-kernel`):
  - **BF16 accumulation drift across depth / `D`**: mitigated by promoting loads to FP32 (or
    FP64 when input is FP64) for RMSNorm, dot product, and weighted depth accumulation, casting
    back to BF16/FP16 only at the final coalesced store.
  - **Scale explosion in dynamic dot product `<w, G>`**: eliminated by pre-applying RMSNorm
    (`Figure 3`) + `1/sqrt(D)` width scaling so `score` is strictly invariant to input magnitude
    (even `±1e4` adversarial inputs), plus optional finite upper cap (`max_weight=4.0`, exact
    identity at `+1.0`).
  - **NaN / ±Inf backward leak (`0 * NaN = NaN`)**: IEEE-754 finite pre-masking
    (`(x - x) == 0` in Triton / `torch.where(torch.isfinite(x), x, 0)` in PyTorch) in BOTH
    forward and backward isolates corrupted entries with exact `0.0` gradient propagation.
  - **Roofline & cost**: for `L=4, D=128` BF16, arithmetic intensity is `~6 FLOP/byte << 626`
    (memory-bandwidth bound); single-pass Triton fusion cuts HBM traffic `~4–5x` vs unfused
    eager PyTorch with zero dynamic SMEM overhead.
"""

from __future__ import annotations

import contextlib
import functools
import math
import types
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice as _dca_libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _dca_libdevice = None
    _HAS_TRITON = False

__all__ = [
    "DCA_MODES",
    "DCAAttachmentHandle",
    "DeepCrossAttentionQKVRouter",
    "DepthRoutingMixer",
    "GeneralizedResidualBlock",
    "attach_dca_to_model",
    "states_to_telescoping_deltas",
    "triton_dca_depth_mix",
]

DCAMode = Literal[
    "std_res",
    "grn_v1_static",
    "grn_v2_dim_static",
    "grn_v3_dynamic",
    "dca_attn_qkv",
]

DCA_MODES: tuple[str, ...] = (
    "std_res",
    "grn_v1_static",
    "grn_v2_dim_static",
    "grn_v3_dynamic",
    "dca_attn_qkv",
)

_MAX_TRITON_D: int = 1024
_MAX_TRITON_L: int = 16


# ---------------------------------------------------------------------------
# Internal Precision, Context & Shape Utilities (Zero Host-Syncs)
# ---------------------------------------------------------------------------


def _calc_dtype(dtype: torch.dtype) -> torch.dtype:
    """Promote BF16/FP16 to FP32 master precision while preserving FP64 references."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def states_to_telescoping_deltas(
    states: torch.Tensor | Sequence[torch.Tensor],
) -> torch.Tensor:
    """Convert cumulative states `[h^(0), h^(1), ..., h^(L-1)]` to exact paper delta stack `G_t`.

    Returns `[L, N, D]` where `G[0] = h^(0)` and `G[j] = h^(j) - h^(j-1)` for `j >= 1`,
    guaranteeing `sum_l G[l] == h^(L-1)` identically for exact identity-at-init.
    """
    if isinstance(states, torch.Tensor):
        if states.ndim != 3:
            raise ValueError(f"Expected 3D tensor [L, N, D]; got shape {tuple(states.shape)}")
        if states.shape[0] <= 1:
            return states
        first = states[0:1]
        diffs = states[1:] - states[:-1]
        return torch.cat([first, diffs], dim=0)

    seq = list(states)
    if not seq:
        raise ValueError("states sequence must be non-empty")
    if len(seq) == 1:
        return seq[0].unsqueeze(0)
    parts: list[torch.Tensor] = [seq[0]]
    for idx in range(1, len(seq)):
        parts.append(seq[idx] - seq[idx - 1])
    return torch.stack(parts, dim=0)


# ---------------------------------------------------------------------------
# 1. Fused Blackwell Triton Kernel (`sm_120` / `sm_121`) + `torch.library.custom_op`
# ---------------------------------------------------------------------------

if _HAS_TRITON:  # pragma: no cover

    @triton.jit
    def _dca_sqrt_rn(x, ACC_DTYPE: tl.constexpr):
        if ACC_DTYPE == tl.float64:
            return _dca_libdevice.sqrt(x)
        else:
            return tl.sqrt_rn(x)

    @triton.jit
    def _dca_depth_mix_fwd_kernel(
        g_ptr,
        b_ptr,
        w_ptr,
        out_ptr,
        inv_rms_ptr,
        score_ptr,
        d_model,
        stride_gl,
        stride_gn,
        stride_gd,
        stride_bl,
        stride_bd,
        stride_on,
        stride_od,
        stride_sl,
        stride_sn,
        eps: tl.constexpr,
        max_weight: tl.constexpr,
        L_DEPTH: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DIM_DEP_BIAS: tl.constexpr,
        HAS_DYN: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        HAS_CAP: tl.constexpr,
        SUBTRACT_ONE: tl.constexpr,
        ACC_DTYPE: tl.constexpr,
    ):
        """Single HBM-pass fused GRN-v1/v2/v3 forward over `[L_DEPTH, N, D]` (0 KB SMEM)."""
        pid_n = tl.program_id(0)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_model

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        eps_t = tl.full([], eps, ACC_DTYPE)
        inv_d = one / d_model.to(ACC_DTYPE)
        inv_sqrt_d = one / _dca_sqrt_rn(d_model.to(ACC_DTYPE), ACC_DTYPE)
        cap_t = tl.full([], max_weight, ACC_DTYPE)

        if HAS_DYN:
            w_vec = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(ACC_DTYPE)
            w_fin = (w_vec - w_vec) == zero
            w_vec = tl.where(d_mask & w_fin, w_vec, zero)

        acc = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
        out_dtype = out_ptr.dtype.element_ty

        for lvl in tl.static_range(0, L_DEPTH):
            g_raw = tl.load(
                g_ptr + lvl * stride_gl + pid_n * stride_gn + d_offs * stride_gd,
                mask=d_mask,
                other=0.0,
                eviction_policy="evict_first",
            )
            g_val = g_raw.to(ACC_DTYPE)
            is_fin = (g_val - g_val) == zero
            g_clean = tl.where(d_mask & is_fin, g_val, zero)

            if DIM_DEP_BIAS:
                b_val = tl.load(
                    b_ptr + lvl * stride_bl + d_offs * stride_bd,
                    mask=d_mask,
                    other=0.0,
                ).to(ACC_DTYPE)
                b_fin = (b_val - b_val) == zero
                b_val = tl.where(d_mask & b_fin, b_val, zero)
            else:
                b_s = tl.load(b_ptr + lvl * stride_bl).to(ACC_DTYPE)
                b_val = tl.where((b_s - b_s) == zero, b_s, zero)

            if HAS_DYN:
                mean_sq = tl.sum(g_clean * g_clean, axis=0) * inv_d
                inv_rms = one / _dca_sqrt_rn(mean_sq + eps_t, ACC_DTYPE)
                dot_wg = tl.sum(g_clean * w_vec, axis=0)
                score = dot_wg * (inv_rms * inv_sqrt_d)
                tl.store(inv_rms_ptr + lvl * stride_sl + pid_n * stride_sn, inv_rms)
                tl.store(score_ptr + lvl * stride_sl + pid_n * stride_sn, score)
                pre = b_val + score
            else:
                pre = b_val

            if APPLY_RELU:
                a_val = tl.maximum(pre, zero)
            else:
                a_val = pre
            if HAS_CAP:
                a_val = tl.minimum(a_val, cap_t)

            w_eff = (a_val - one) if SUBTRACT_ONE else a_val
            acc = acc + w_eff * g_clean

        tl.store(
            out_ptr + pid_n * stride_on + d_offs * stride_od,
            acc.to(out_dtype),
            mask=d_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _dca_depth_mix_bwd_kernel(
        g_ptr,
        b_ptr,
        w_ptr,
        inv_rms_ptr,
        score_ptr,
        go_ptr,
        grad_g_ptr,
        part_gb_ptr,
        part_gw_ptr,
        n_assets,
        d_model,
        stride_gl,
        stride_gn,
        stride_gd,
        stride_bl,
        stride_bd,
        stride_gon,
        stride_god,
        stride_sl,
        stride_sn,
        stride_pbc,
        stride_pbl,
        stride_pbd,
        stride_pwc,
        stride_pwl,
        stride_pwd,
        max_weight: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DIM_DEP_BIAS: tl.constexpr,
        HAS_DYN: tl.constexpr,
        APPLY_RELU: tl.constexpr,
        HAS_CAP: tl.constexpr,
        SUBTRACT_ONE: tl.constexpr,
        NEED_G_GRAD: tl.constexpr,
        NEED_B_GRAD: tl.constexpr,
        NEED_W_GRAD: tl.constexpr,
        ACC_DTYPE: tl.constexpr,
    ):
        """Deterministic 2D-grid `(n_chunks, L)` single-pass analytical backward (0 atomics)."""
        pid_c = tl.program_id(0)
        pid_l = tl.program_id(1)
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < d_model

        zero = tl.full([], 0.0, ACC_DTYPE)
        one = tl.full([], 1.0, ACC_DTYPE)
        inv_d = one / d_model.to(ACC_DTYPE)
        inv_sqrt_d = one / _dca_sqrt_rn(d_model.to(ACC_DTYPE), ACC_DTYPE)
        cap_t = tl.full([], max_weight, ACC_DTYPE)
        g_out_dtype = grad_g_ptr.dtype.element_ty

        if DIM_DEP_BIAS:
            b_val = tl.load(
                b_ptr + pid_l * stride_bl + d_offs * stride_bd,
                mask=d_mask,
                other=0.0,
            ).to(ACC_DTYPE)
            b_val = tl.where(d_mask & ((b_val - b_val) == zero), b_val, zero)
        else:
            b_s = tl.load(b_ptr + pid_l * stride_bl).to(ACC_DTYPE)
            b_val = tl.where((b_s - b_s) == zero, b_s, zero)

        if HAS_DYN:
            w_vec = tl.load(w_ptr + d_offs, mask=d_mask, other=0.0).to(ACC_DTYPE)
            w_vec = tl.where(d_mask & ((w_vec - w_vec) == zero), w_vec, zero)

        acc_gb = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)
        acc_gw = tl.zeros([BLOCK_D], dtype=ACC_DTYPE)

        row_base = pid_c * ROWS_PER_CTA
        for r in range(0, ROWS_PER_CTA):
            n_idx = row_base + r
            if n_idx < n_assets:
                g_val = tl.load(
                    g_ptr + pid_l * stride_gl + n_idx * stride_gn + d_offs * stride_gd,
                    mask=d_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
                is_fin = (g_val - g_val) == zero
                g_clean = tl.where(d_mask & is_fin, g_val, zero)

                go_val = tl.load(
                    go_ptr + n_idx * stride_gon + d_offs * stride_god,
                    mask=d_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(ACC_DTYPE)
                go_clean = tl.where(d_mask & ((go_val - go_val) == zero), go_val, zero)

                if HAS_DYN:
                    inv_rms = tl.load(inv_rms_ptr + pid_l * stride_sl + n_idx * stride_sn).to(
                        ACC_DTYPE
                    )
                    score = tl.load(score_ptr + pid_l * stride_sl + n_idx * stride_sn).to(ACC_DTYPE)
                    pre = b_val + score
                else:
                    inv_rms = zero
                    score = zero
                    pre = b_val

                if APPLY_RELU:
                    a_val = tl.maximum(pre, zero)
                    dphi = pre > zero
                else:
                    a_val = pre
                    dphi = d_mask

                if HAS_CAP:
                    a_val = tl.minimum(a_val, cap_t)
                    dphi = dphi & (pre < cap_t)

                w_eff = (a_val - one) if SUBTRACT_ONE else a_val
                dz = tl.where(d_mask & dphi, go_clean * g_clean, zero)
                if NEED_B_GRAD:
                    acc_gb = acc_gb + dz

                if HAS_DYN:
                    ds = tl.sum(dz, axis=0)
                    if NEED_W_GRAD:
                        acc_gw = acc_gw + (ds * inv_rms * inv_sqrt_d) * g_clean
                    if NEED_G_GRAD:
                        s_term = ds * (
                            (inv_rms * inv_sqrt_d) * w_vec
                            - (inv_rms * inv_rms * inv_d * score) * g_clean
                        )
                        dg = tl.where(d_mask & is_fin, go_clean * w_eff + s_term, zero)
                        tl.store(
                            grad_g_ptr + pid_l * stride_gl + n_idx * stride_gn + d_offs * stride_gd,
                            dg.to(g_out_dtype),
                            mask=d_mask,
                            eviction_policy="evict_first",
                        )
                elif NEED_G_GRAD:
                    dg = tl.where(d_mask & is_fin, go_clean * w_eff, zero)
                    tl.store(
                        grad_g_ptr + pid_l * stride_gl + n_idx * stride_gn + d_offs * stride_gd,
                        dg.to(g_out_dtype),
                        mask=d_mask,
                        eviction_policy="evict_first",
                    )

        if NEED_B_GRAD:
            if DIM_DEP_BIAS:
                tl.store(
                    part_gb_ptr + pid_c * stride_pbc + pid_l * stride_pbl + d_offs * stride_pbd,
                    acc_gb,
                    mask=d_mask,
                )
            else:
                gb_scalar = tl.sum(tl.where(d_mask, acc_gb, zero), axis=0)
                tl.store(part_gb_ptr + pid_c * stride_pbc + pid_l * stride_pbl, gb_scalar)

        if HAS_DYN and NEED_W_GRAD:
            tl.store(
                part_gw_ptr + pid_c * stride_pwc + pid_l * stride_pwl + d_offs * stride_pwd,
                acc_gw,
                mask=d_mask,
            )


def _normalize_bias_2d(bias: torch.Tensor, l_depth: int, d_model: int) -> tuple[torch.Tensor, bool]:
    """Normalize `bias` into `[L, D]` or `[L, 1]` and return `(bias_2d, dim_dep_bias)`."""
    if bias.ndim == 1:
        if bias.shape[0] != l_depth:
            raise ValueError(f"1D bias length ({bias.shape[0]}) != stack depth ({l_depth})")
        return bias.unsqueeze(-1), False
    if bias.ndim == 2:
        if bias.shape[0] != l_depth or bias.shape[1] not in (1, d_model):
            raise ValueError(
                f"2D bias shape {tuple(bias.shape)} incompatible with (L={l_depth}, D={d_model})"
            )
        return bias, bias.shape[1] == d_model
    raise ValueError(f"bias must be 1D [L] or 2D [L, D]/[L, 1]; got ndim={bias.ndim}")


@torch.library.custom_op("mars_titan_dca::depth_mix_fwd", mutates_args=())
def _dca_depth_mix_fwd_op(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None,
    eps: float,
    apply_relu: bool,
    max_weight: float,
    use_triton: bool,
    subtract_one: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if stack.ndim != 3:
        raise ValueError(f"stack must have shape [L, N, D]; got {tuple(stack.shape)}")
    l_depth, n_assets, d_model = int(stack.shape[0]), int(stack.shape[1]), int(stack.shape[2])
    device, orig_dtype = stack.device, stack.dtype
    acc_dt = _calc_dtype(orig_dtype)
    b_2d, dim_dep = _normalize_bias_2d(bias, l_depth, d_model)
    has_dyn = dyn_weight is not None
    if has_dyn and (dyn_weight.ndim != 1 or int(dyn_weight.shape[0]) != d_model):
        raise ValueError(f"dyn_weight must have shape ({d_model},); got {tuple(dyn_weight.shape)}")

    if n_assets == 0 or l_depth == 0 or d_model == 0:
        return (
            torch.zeros((n_assets, d_model), device=device, dtype=orig_dtype),
            torch.zeros((l_depth, n_assets), device=device, dtype=acc_dt),
            torch.zeros((l_depth, n_assets), device=device, dtype=acc_dt),
        )

    has_cap = float(max_weight) > 0.0
    can_triton = (
        bool(use_triton)
        and _HAS_TRITON
        and stack.is_cuda
        and d_model <= _MAX_TRITON_D
        and l_depth <= _MAX_TRITON_L
    )
    if can_triton:  # pragma: no cover
        g_c = stack.contiguous()
        b_c = b_2d.to(device=device, dtype=acc_dt).contiguous()
        w_c = (
            dyn_weight.to(device=device, dtype=acc_dt).contiguous()
            if has_dyn and dyn_weight is not None
            else b_c
        )
        out = torch.empty((n_assets, d_model), device=device, dtype=orig_dtype)
        inv_rms_buf = torch.empty((l_depth, n_assets), device=device, dtype=acc_dt)
        score_buf = torch.empty((l_depth, n_assets), device=device, dtype=acc_dt)
        block_d = max(16, _next_pow2(d_model))
        num_warps = 2 if block_d <= 64 else 4
        tl_acc = tl.float64 if acc_dt == torch.float64 else tl.float32
        _dca_depth_mix_fwd_kernel[(n_assets,)](
            g_c,
            b_c,
            w_c,
            out,
            inv_rms_buf,
            score_buf,
            d_model,
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            b_c.stride(0),
            b_c.stride(1) if dim_dep else 0,
            out.stride(0),
            out.stride(1),
            inv_rms_buf.stride(0),
            inv_rms_buf.stride(1),
            eps=float(eps),
            max_weight=float(max_weight) if has_cap else 1.0,
            L_DEPTH=l_depth,
            BLOCK_D=block_d,
            DIM_DEP_BIAS=dim_dep,
            HAS_DYN=has_dyn,
            APPLY_RELU=bool(apply_relu),
            HAS_CAP=has_cap,
            SUBTRACT_ONE=bool(subtract_one),
            ACC_DTYPE=tl_acc,
            num_warps=num_warps,
            num_stages=2,
            enable_reflect_ftz=False,
        )
        return out, inv_rms_buf, score_buf

    with _autocast_disabled(device):
        g_a = stack.to(dtype=acc_dt)
        g_clean = torch.where(torch.isfinite(g_a), g_a, torch.zeros_like(g_a))
        b_raw = b_2d.to(device=device, dtype=acc_dt)
        b_clean = torch.where(torch.isfinite(b_raw), b_raw, torch.zeros_like(b_raw))
        b_exp = b_clean.unsqueeze(1)  # [L, 1, D or 1]

        if has_dyn and dyn_weight is not None:
            w_raw = dyn_weight.to(device=device, dtype=acc_dt)
            w_clean = torch.where(torch.isfinite(w_raw), w_raw, torch.zeros_like(w_raw))
            mean_sq = g_clean.pow(2).mean(dim=-1)  # [L, N]
            inv_rms = torch.rsqrt(mean_sq + float(eps))  # [L, N]
            inv_sqrt_d = 1.0 / math.sqrt(float(d_model))
            dot_wg = (g_clean * w_clean.view(1, 1, d_model)).sum(dim=-1)  # [L, N]
            score = dot_wg * (inv_rms * inv_sqrt_d)  # [L, N]
            pre = b_exp + score.unsqueeze(-1)
        else:
            inv_rms = torch.zeros((l_depth, n_assets), device=device, dtype=acc_dt)
            score = torch.zeros((l_depth, n_assets), device=device, dtype=acc_dt)
            pre = b_exp

        weights = F.relu(pre) if apply_relu else pre
        if has_cap:
            weights = torch.clamp(weights, max=float(max_weight))
        w_eff = (weights - 1.0) if subtract_one else weights
        out_a = (w_eff * g_clean).sum(dim=0)

    return out_a.to(dtype=orig_dtype).contiguous(), inv_rms.contiguous(), score.contiguous()


@_dca_depth_mix_fwd_op.register_fake
def _dca_depth_mix_fwd_fake(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None,
    eps: float,
    apply_relu: bool,
    max_weight: float,
    use_triton: bool,
    subtract_one: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    l_depth, n_assets, d_model = stack.shape
    acc_dt = _calc_dtype(stack.dtype)
    return (
        torch.empty((n_assets, d_model), device=stack.device, dtype=stack.dtype),
        torch.empty((l_depth, n_assets), device=stack.device, dtype=acc_dt),
        torch.empty((l_depth, n_assets), device=stack.device, dtype=acc_dt),
    )


@torch.library.custom_op("mars_titan_dca::depth_mix_bwd", mutates_args=())
def _dca_depth_mix_bwd_op(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None,
    inv_rms: torch.Tensor,
    score: torch.Tensor,
    grad_out: torch.Tensor,
    apply_relu: bool,
    max_weight: float,
    use_triton: bool,
    subtract_one: bool,
    need_g: bool,
    need_b: bool,
    need_w: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    l_depth, n_assets, d_model = int(stack.shape[0]), int(stack.shape[1]), int(stack.shape[2])
    device, orig_dtype = stack.device, stack.dtype
    acc_dt = _calc_dtype(orig_dtype)
    b_orig_shape = tuple(bias.shape)
    b_2d, dim_dep = _normalize_bias_2d(bias, l_depth, d_model)
    has_dyn = dyn_weight is not None
    w_dtype = dyn_weight.dtype if dyn_weight is not None else orig_dtype

    if n_assets == 0 or l_depth == 0 or d_model == 0:
        empty_g = (
            torch.zeros_like(stack)
            if need_g
            else torch.empty((0,), device=device, dtype=orig_dtype)
        )
        empty_b = (
            torch.zeros_like(bias) if need_b else torch.empty((0,), device=device, dtype=bias.dtype)
        )
        empty_w = (
            torch.zeros_like(dyn_weight)
            if (has_dyn and need_w and dyn_weight is not None)
            else torch.empty((0,), device=device, dtype=w_dtype)
        )
        return empty_g, empty_b, empty_w

    has_cap = float(max_weight) > 0.0
    can_triton = (
        bool(use_triton)
        and _HAS_TRITON
        and stack.is_cuda
        and d_model <= _MAX_TRITON_D
        and l_depth <= _MAX_TRITON_L
        and (need_g or need_b or (has_dyn and need_w))
    )
    if can_triton:  # pragma: no cover
        g_c = stack.contiguous()
        b_c = b_2d.to(device=device, dtype=acc_dt).contiguous()
        w_c = (
            dyn_weight.to(device=device, dtype=acc_dt).contiguous()
            if has_dyn and dyn_weight is not None
            else b_c
        )
        inv_c = inv_rms.to(device=device, dtype=acc_dt).contiguous()
        sc_c = score.to(device=device, dtype=acc_dt).contiguous()
        go_c = grad_out.to(device=device, dtype=orig_dtype).contiguous()

        rows_per_cta = 16 if n_assets >= 64 else max(1, min(16, n_assets))
        n_chunks = (n_assets + rows_per_cta - 1) // rows_per_cta
        block_d = max(16, _next_pow2(d_model))
        num_warps = 2 if block_d <= 64 else 4
        tl_acc = tl.float64 if acc_dt == torch.float64 else tl.float32

        grad_g = (
            torch.empty_like(g_c) if need_g else torch.empty((0,), device=device, dtype=orig_dtype)
        )
        part_gb = (
            torch.empty((n_chunks, l_depth, d_model if dim_dep else 1), device=device, dtype=acc_dt)
            if need_b
            else torch.empty((1, 1, 1), device=device, dtype=acc_dt)
        )
        part_gw = (
            torch.empty((n_chunks, l_depth, d_model), device=device, dtype=acc_dt)
            if (has_dyn and need_w)
            else torch.empty((1, 1, 1), device=device, dtype=acc_dt)
        )

        _dca_depth_mix_bwd_kernel[(n_chunks, l_depth)](
            g_c,
            b_c,
            w_c,
            inv_c,
            sc_c,
            go_c,
            grad_g,
            part_gb,
            part_gw,
            n_assets,
            d_model,
            g_c.stride(0),
            g_c.stride(1),
            g_c.stride(2),
            b_c.stride(0),
            b_c.stride(1) if dim_dep else 0,
            go_c.stride(0),
            go_c.stride(1),
            inv_c.stride(0),
            inv_c.stride(1),
            part_gb.stride(0),
            part_gb.stride(1),
            part_gb.stride(2),
            part_gw.stride(0),
            part_gw.stride(1),
            part_gw.stride(2),
            max_weight=float(max_weight) if has_cap else 1.0,
            ROWS_PER_CTA=rows_per_cta,
            BLOCK_D=block_d,
            DIM_DEP_BIAS=dim_dep,
            HAS_DYN=has_dyn,
            APPLY_RELU=bool(apply_relu),
            HAS_CAP=has_cap,
            SUBTRACT_ONE=bool(subtract_one),
            NEED_G_GRAD=bool(need_g),
            NEED_B_GRAD=bool(need_b),
            NEED_W_GRAD=bool(has_dyn and need_w),
            ACC_DTYPE=tl_acc,
            num_warps=num_warps,
            num_stages=2,
            enable_reflect_ftz=False,
        )

        if need_b:
            grad_b = part_gb.sum(dim=0).reshape(b_orig_shape).to(dtype=bias.dtype).contiguous()
        else:
            grad_b = torch.empty((0,), device=device, dtype=bias.dtype)
        if has_dyn and need_w:
            grad_w = part_gw.sum(dim=(0, 1)).to(dtype=w_dtype).contiguous()
        else:
            grad_w = torch.empty((0,), device=device, dtype=w_dtype)
        return grad_g, grad_b, grad_w

    with _autocast_disabled(device):
        g_a = stack.to(dtype=acc_dt)
        is_fin = torch.isfinite(g_a)
        g_clean = torch.where(is_fin, g_a, torch.zeros_like(g_a))
        go_a = grad_out.to(device=device, dtype=acc_dt)
        go_clean = torch.where(torch.isfinite(go_a), go_a, torch.zeros_like(go_a))
        b_raw = b_2d.to(device=device, dtype=acc_dt)
        b_clean = torch.where(torch.isfinite(b_raw), b_raw, torch.zeros_like(b_raw))
        b_exp = b_clean.unsqueeze(1)

        if has_dyn and dyn_weight is not None:
            w_raw = dyn_weight.to(device=device, dtype=acc_dt)
            w_clean = torch.where(torch.isfinite(w_raw), w_raw, torch.zeros_like(w_raw))
            inv_r = inv_rms.to(device=device, dtype=acc_dt)  # [L, N]
            sc = score.to(device=device, dtype=acc_dt)  # [L, N]
            pre = b_exp + sc.unsqueeze(-1)
        else:
            w_clean = None
            inv_r = None
            sc = None
            pre = b_exp

        if apply_relu:
            a_val = F.relu(pre)
            dphi = pre > 0.0
        else:
            a_val = pre
            dphi = torch.ones_like(pre, dtype=torch.bool)
        if has_cap:
            a_val = torch.clamp(a_val, max=float(max_weight))
            dphi = dphi & (pre < float(max_weight))

        w_eff = (a_val - 1.0) if subtract_one else a_val
        dz = torch.where(dphi, go_clean.unsqueeze(0) * g_clean, torch.zeros_like(g_clean))

        if need_b:
            gb_acc = dz.sum(dim=1) if dim_dep else dz.sum(dim=(1, 2), keepdim=False).unsqueeze(-1)
            grad_b = gb_acc.reshape(b_orig_shape).to(dtype=bias.dtype).contiguous()
        else:
            grad_b = torch.empty((0,), device=device, dtype=bias.dtype)

        if has_dyn and w_clean is not None and inv_r is not None and sc is not None:
            ds = dz.sum(dim=-1)  # [L, N]
            inv_sqrt_d = 1.0 / math.sqrt(float(d_model))
            inv_d = 1.0 / float(d_model)
            if need_w:
                scale_w = (ds * inv_r * inv_sqrt_d).unsqueeze(-1)
                grad_w = (scale_w * g_clean).sum(dim=(0, 1)).to(dtype=w_dtype).contiguous()
            else:
                grad_w = torch.empty((0,), device=device, dtype=w_dtype)
            if need_g:
                c1 = (ds * inv_r * inv_sqrt_d).unsqueeze(-1) * w_clean.view(1, 1, d_model)
                c2 = (ds * inv_r * inv_r * inv_d * sc).unsqueeze(-1) * g_clean
                dg = go_clean.unsqueeze(0) * w_eff + (c1 - c2)
                grad_g = (
                    torch.where(is_fin, dg, torch.zeros_like(dg)).to(dtype=orig_dtype).contiguous()
                )
            else:
                grad_g = torch.empty((0,), device=device, dtype=orig_dtype)
        else:
            grad_w = torch.empty((0,), device=device, dtype=w_dtype)
            if need_g:
                dg = go_clean.unsqueeze(0) * w_eff
                grad_g = (
                    torch.where(is_fin, dg, torch.zeros_like(dg)).to(dtype=orig_dtype).contiguous()
                )
            else:
                grad_g = torch.empty((0,), device=device, dtype=orig_dtype)

    return grad_g, grad_b, grad_w


@_dca_depth_mix_bwd_op.register_fake
def _dca_depth_mix_bwd_fake(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None,
    inv_rms: torch.Tensor,
    score: torch.Tensor,
    grad_out: torch.Tensor,
    apply_relu: bool,
    max_weight: float,
    use_triton: bool,
    subtract_one: bool,
    need_g: bool,
    need_b: bool,
    need_w: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = stack.device
    w_dt = dyn_weight.dtype if dyn_weight is not None else stack.dtype
    return (
        torch.empty_like(stack, memory_format=torch.contiguous_format)
        if need_g
        else torch.empty((0,), device=dev, dtype=stack.dtype),
        torch.empty_like(bias, memory_format=torch.contiguous_format)
        if need_b
        else torch.empty((0,), device=dev, dtype=bias.dtype),
        (
            torch.empty_like(dyn_weight, memory_format=torch.contiguous_format)
            if (dyn_weight is not None and need_w)
            else torch.empty((0,), device=dev, dtype=w_dt)
        ),
    )


def _dca_depth_mix_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    stack, bias, dyn_weight, _eps, apply_relu, max_weight, use_triton, subtract_one = inputs
    _out, inv_rms, score = output
    ctx.save_for_backward(stack, bias, dyn_weight, inv_rms, score)
    ctx.apply_relu = bool(apply_relu)
    ctx.max_weight = float(max_weight)
    ctx.use_triton = bool(use_triton)
    ctx.subtract_one = bool(subtract_one)
    ctx.has_dyn = dyn_weight is not None


def _dca_depth_mix_backward(
    ctx: Any,
    grad_out: torch.Tensor | None,
    _grad_inv_rms: torch.Tensor | None,
    _grad_score: torch.Tensor | None,
) -> tuple[
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    None,
    None,
    None,
    None,
    None,
]:
    if grad_out is None:
        return None, None, None, None, None, None, None, None
    stack, bias, dyn_weight, inv_rms, score = ctx.saved_tensors
    need_g, need_b, need_w = ctx.needs_input_grad[:3]
    gg, gb, gw = _dca_depth_mix_bwd_op(
        stack,
        bias,
        dyn_weight,
        inv_rms,
        score,
        grad_out,
        ctx.apply_relu,
        ctx.max_weight,
        ctx.use_triton,
        ctx.subtract_one,
        bool(need_g),
        bool(need_b),
        bool(ctx.has_dyn and need_w),
    )
    return (
        gg if need_g else None,
        gb if need_b else None,
        gw if (ctx.has_dyn and need_w) else None,
        None,
        None,
        None,
        None,
        None,
    )


_dca_depth_mix_fwd_op.register_autograd(
    _dca_depth_mix_backward, setup_context=_dca_depth_mix_setup_ctx
)


def triton_dca_depth_mix(
    stack: torch.Tensor,
    bias: torch.Tensor,
    dyn_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    apply_relu: bool = True,
    max_weight: float | None = 4.0,
    use_triton: bool = True,
    subtract_one: bool = False,
) -> torch.Tensor:
    """Fused Blackwell Triton dynamic depth aggregation (`[L, N, D] -> [N, D]`) with autograd.

    Implements authentic Figure 3 of `arXiv:2502.06785v2`:
      `weights_{l,n,d} = clamp(ReLU(b_{l,d} + <w, RMSNorm(G_{l,n})> / sqrt(D)), max=max_weight)`
      `out_{n,d} = sum_{l=0}^{L-1} weights_{l,n,d} * G_{l,n,d}`
    in a single coalesced HBM pass with FP32/FP64 master accumulation and NaN/Inf isolation.
    When `subtract_one=True`, computes `sum_l (weights_l - 1) * G_l` so state-anchored routing
    `h_{L-1} + sum_l (weights_l - 1) * delta_l` has exact `0.0` FP32/BF16 cancellation at init.
    """
    cap_f = float(max_weight) if (max_weight is not None and float(max_weight) > 0.0) else -1.0
    out, _, _ = _dca_depth_mix_fwd_op(
        stack,
        bias,
        dyn_weight,
        float(eps),
        bool(apply_relu),
        cap_f,
        bool(use_triton),
        bool(subtract_one),
    )
    return out


# ---------------------------------------------------------------------------
# 2. Core Modules: DepthRoutingMixer, GeneralizedResidualBlock, DeepCrossAttentionQKVRouter
# ---------------------------------------------------------------------------


class _DepthRouterParams(nn.Module):
    """Parameter container named `depth_router` so `bias` & `dyn_weight` stay non-Muon & 0-WD."""

    def __init__(
        self,
        bias_shape: tuple[int, ...],
        *,
        dyn_dim: int | None = None,
    ) -> None:
        super().__init__()
        # Exact identity-at-init: b_t = 1 (all ones), w_t = 0 (all zeros) per Sec. 3.1 & Fig. 3!
        self.bias = nn.Parameter(torch.ones(bias_shape, dtype=torch.float32))
        if dyn_dim is not None:
            self.dyn_weight: nn.Parameter | None = nn.Parameter(
                torch.zeros((dyn_dim,), dtype=torch.float32)
            )
        else:
            self.dyn_weight = None


class DepthRoutingMixer(nn.Module):
    """Generalized Residual Network (GRN-v1 / GRN-v2 / GRN-v3) depth router (`arXiv:2502.06785v2`).

    Modes:
      - `"std_res"`: standard residual sum `sum_l G_l` (0 extra parameters).
      - `"grn_v1_static"`: dimension-independent static weights `b_t in R^{L}` (init `1`).
      - `"grn_v2_dim_static"`: dimension-dependent static weights `b_t in R^{L x D}` (init `1`).
      - `"grn_v3_dynamic"`: authentic Figure 3 input-dependent dynamic routing
        `weights = ReLU(b_t + <w_t, RMSNorm(G_t)> / sqrt(D))` with `b_t = 1`, `w_t = 0` at init.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_depth: int,
        *,
        mode: str = "grn_v3_dynamic",
        dim_dependent_bias: bool = True,
        stack_repr: Literal["deltas", "states"] = "deltas",
        apply_relu: bool | None = None,
        max_weight: float | None = 4.0,
        eps: float = 1e-6,
        use_triton: bool = True,
        external_dyn_weight: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1; got {hidden_dim}")
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1; got {max_depth}")
        if mode not in ("std_res", "grn_v1_static", "grn_v2_dim_static", "grn_v3_dynamic"):
            raise ValueError(
                f"Unsupported DepthRoutingMixer mode {mode!r}; expected one of "
                "('std_res', 'grn_v1_static', 'grn_v2_dim_static', 'grn_v3_dynamic')"
            )
        if stack_repr not in ("deltas", "states"):
            raise ValueError(f"stack_repr must be 'deltas' or 'states'; got {stack_repr!r}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0; got {eps}")
        if max_weight is not None and max_weight < 1.0:
            raise ValueError(
                "max_weight must be >= 1.0 (or None) to preserve identity-at-init; "
                f"got {max_weight}"
            )

        self.hidden_dim = int(hidden_dim)
        self.max_depth = int(max_depth)
        self.mode = str(mode)
        self.stack_repr = stack_repr
        self.eps = float(eps)
        self.use_triton = bool(use_triton)
        self.apply_relu = (
            (self.mode == "grn_v3_dynamic") if apply_relu is None else bool(apply_relu)
        )
        self.max_weight = (
            float(max_weight)
            if (max_weight is not None and self.mode == "grn_v3_dynamic")
            else None
        )
        self._external_dyn_ref: list[nn.Parameter] = (
            [external_dyn_weight] if external_dyn_weight is not None else []
        )

        if self.mode == "std_res":
            self.depth_router: _DepthRouterParams | None = None
            self.dim_dependent_bias = False
        elif self.mode == "grn_v1_static":
            self.dim_dependent_bias = False
            self.depth_router = _DepthRouterParams((self.max_depth, 1), dyn_dim=None)
        elif self.mode == "grn_v2_dim_static":
            self.dim_dependent_bias = bool(dim_dependent_bias)
            b_shape = (
                (self.max_depth, self.hidden_dim)
                if self.dim_dependent_bias
                else (self.max_depth, 1)
            )
            self.depth_router = _DepthRouterParams(b_shape, dyn_dim=None)
        else:  # grn_v3_dynamic
            self.dim_dependent_bias = bool(dim_dependent_bias)
            b_shape = (
                (self.max_depth, self.hidden_dim)
                if self.dim_dependent_bias
                else (self.max_depth, 1)
            )
            dyn_d = None if external_dyn_weight is not None else self.hidden_dim
            self.depth_router = _DepthRouterParams(b_shape, dyn_dim=dyn_d)

    @property
    def depth_bias(self) -> torch.Tensor:
        if self.depth_router is None:
            raise AttributeError("std_res mode has no learnable depth_bias")
        return self.depth_router.bias

    @property
    def dyn_weight(self) -> torch.Tensor | None:
        if self._external_dyn_ref:
            return self._external_dyn_ref[0]
        if self.depth_router is None:
            return None
        return self.depth_router.dyn_weight

    def _prepare_stack_and_tip(
        self,
        history: torch.Tensor | Sequence[torch.Tensor],
        *,
        already_deltas: bool = False,
        tip_anchor: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.stack_repr == "states" and not already_deltas:
            if isinstance(history, torch.Tensor):
                if history.ndim != 3:
                    raise ValueError(
                        f"Expected 3D state stack [L, N, D]; got shape {tuple(history.shape)}"
                    )
                tip = history[-1]
            else:
                seq = list(history)
                if not seq:
                    raise ValueError("history sequence must be non-empty")
                tip = seq[-1]
            return states_to_telescoping_deltas(history), tip
        if isinstance(history, torch.Tensor):
            if history.ndim != 3:
                raise ValueError(f"Expected 3D stack [L, N, D]; got shape {tuple(history.shape)}")
            return history, tip_anchor
        seq = list(history)
        if not seq:
            raise ValueError("history sequence must be non-empty")
        return torch.stack(seq, dim=0), tip_anchor

    def _compute_weights_diag(
        self,
        stack: torch.Tensor,
        b_slice: torch.Tensor,
        w_vec: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute explicit `[L, N, D or 1]` routing weights in master precision for diagnostics."""
        l_depth, n_assets, d_model = stack.shape
        device, orig_dtype = stack.device, stack.dtype
        acc_dt = _calc_dtype(orig_dtype)
        with _autocast_disabled(device):
            g_a = stack.to(dtype=acc_dt)
            g_clean = torch.where(torch.isfinite(g_a), g_a, torch.zeros_like(g_a))
            b_c = b_slice.to(device=device, dtype=acc_dt).unsqueeze(1)
            if w_vec is not None:
                w_c = w_vec.to(device=device, dtype=acc_dt)
                inv_r = torch.rsqrt(g_clean.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                score = (g_clean * w_c.view(1, 1, d_model)).sum(dim=-1, keepdim=True) * (
                    inv_r / math.sqrt(float(d_model))
                )
                pre = b_c + score
            else:
                pre = b_c.expand(l_depth, n_assets, b_c.shape[-1])
            w_out = F.relu(pre) if self.apply_relu else pre
            if self.max_weight is not None and self.max_weight > 0.0:
                w_out = torch.clamp(w_out, max=self.max_weight)
        return w_out.to(dtype=orig_dtype)

    def forward(
        self,
        history: torch.Tensor | Sequence[torch.Tensor],
        *,
        return_weights: bool = False,
        already_deltas: bool = False,
        tip_anchor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Mix depth stack `[L, N, D]` (or sequence of `[N, D]`) into `[N, D]`."""
        stack, tip = self._prepare_stack_and_tip(
            history, already_deltas=already_deltas, tip_anchor=tip_anchor
        )
        l_depth, n_assets, d_model = stack.shape
        if d_model != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}; got {d_model}")
        if l_depth > self.max_depth:
            raise ValueError(f"Stack depth {l_depth} exceeds max_depth={self.max_depth}")

        if self.mode == "std_res" or self.depth_router is None:
            orig_dt = stack.dtype
            acc_dt = _calc_dtype(orig_dt)
            with _autocast_disabled(stack.device):
                if tip is not None:
                    t_a = tip.to(dtype=acc_dt)
                    out = torch.where(torch.isfinite(t_a), t_a, torch.zeros_like(t_a)).to(
                        dtype=orig_dt
                    )
                else:
                    g_a = stack.to(dtype=acc_dt)
                    g_clean = torch.where(torch.isfinite(g_a), g_a, torch.zeros_like(g_a))
                    out = g_clean.sum(dim=0).to(dtype=orig_dt)
            if return_weights:
                ones_w = torch.ones((l_depth, n_assets, 1), device=stack.device, dtype=orig_dt)
                return out, ones_w
            return out

        b_slice = self.depth_router.bias[:l_depth]
        w_vec = self.dyn_weight
        if tip is not None:
            # State-anchored perturbation: h_{L-1} + sum_l (w_l - 1) * delta_l
            # Algebraically identical to sum_l w_l * delta_l with exact 0.0 error at init!
            tip_clean = torch.where(torch.isfinite(tip), tip, torch.zeros_like(tip))
            delta_out = triton_dca_depth_mix(
                stack,
                b_slice,
                w_vec,
                eps=self.eps,
                apply_relu=self.apply_relu,
                max_weight=self.max_weight,
                use_triton=self.use_triton,
                subtract_one=True,
            )
            out = tip_clean + delta_out
        else:
            out = triton_dca_depth_mix(
                stack,
                b_slice,
                w_vec,
                eps=self.eps,
                apply_relu=self.apply_relu,
                max_weight=self.max_weight,
                use_triton=self.use_triton,
                subtract_one=False,
            )
        if return_weights:
            w_diag = self._compute_weights_diag(stack, b_slice, w_vec)
            return out, w_diag
        return out


class DeepCrossAttentionQKVRouter(nn.Module):
    """3-way independent Q/K/V DeepCrossAttention router (`arXiv:2502.06785v2` Sec. 3.2 & Fig. 4).

    Instantiates three independent GRN depth mixers (`grn_q`, `grn_k`, `grn_v`) consuming the
    same historical stack `G_t` and emitting distinct `(h_q, h_k, h_v)` for cross-depth attention.
    """

    def __init__(
        self,
        hidden_dim: int,
        max_depth: int,
        *,
        mode: str = "grn_v3_dynamic",
        dim_dependent_bias: bool = True,
        stack_repr: Literal["deltas", "states"] = "deltas",
        max_weight: float | None = 4.0,
        eps: float = 1e-6,
        use_triton: bool = True,
        external_dyn_weights: tuple[nn.Parameter, nn.Parameter, nn.Parameter] | None = None,
    ) -> None:
        super().__init__()
        eff_mode = "grn_v3_dynamic" if mode == "dca_attn_qkv" else mode
        ext_q, ext_k, ext_v = (
            external_dyn_weights if external_dyn_weights is not None else (None, None, None)
        )
        self.grn_q = DepthRoutingMixer(
            hidden_dim,
            max_depth,
            mode=eff_mode,
            dim_dependent_bias=dim_dependent_bias,
            stack_repr=stack_repr,
            max_weight=max_weight,
            eps=eps,
            use_triton=use_triton,
            external_dyn_weight=ext_q,
        )
        self.grn_k = DepthRoutingMixer(
            hidden_dim,
            max_depth,
            mode=eff_mode,
            dim_dependent_bias=dim_dependent_bias,
            stack_repr=stack_repr,
            max_weight=max_weight,
            eps=eps,
            use_triton=use_triton,
            external_dyn_weight=ext_k,
        )
        self.grn_v = DepthRoutingMixer(
            hidden_dim,
            max_depth,
            mode=eff_mode,
            dim_dependent_bias=dim_dependent_bias,
            stack_repr=stack_repr,
            max_weight=max_weight,
            eps=eps,
            use_triton=use_triton,
            external_dyn_weight=ext_v,
        )

    def forward(
        self,
        history: torch.Tensor | Sequence[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route `G_t` into three independent `(h_q, h_k, h_v)` `[N, D]` representations."""
        if self.grn_q.stack_repr == "states":
            tip: torch.Tensor | None = (
                history[-1] if isinstance(history, torch.Tensor) else list(history)[-1]
            )
            stack = states_to_telescoping_deltas(history)
        elif isinstance(history, torch.Tensor):
            tip = None
            stack = history
        else:
            tip = None
            stack = torch.stack(list(history), dim=0)
        h_q = self.grn_q(stack, already_deltas=True, tip_anchor=tip)
        h_k = self.grn_k(stack, already_deltas=True, tip_anchor=tip)
        h_v = self.grn_v(stack, already_deltas=True, tip_anchor=tip)
        if not isinstance(h_q, torch.Tensor):
            raise RuntimeError("Invariant violation: h_q must be a Tensor")
        if not isinstance(h_k, torch.Tensor):
            raise RuntimeError("Invariant violation: h_k must be a Tensor")
        if not isinstance(h_v, torch.Tensor):
            raise RuntimeError("Invariant violation: h_v must be a Tensor")
        return h_q, h_k, h_v


class GeneralizedResidualBlock(nn.Module):
    """Unified Generalized Residual / DCA block supporting all 5 `DCA_MODES`."""

    def __init__(
        self,
        hidden_dim: int,
        max_depth: int,
        *,
        mode: str = "grn_v3_dynamic",
        dim_dependent_bias: bool = True,
        stack_repr: Literal["deltas", "states"] = "deltas",
        max_weight: float | None = 4.0,
        eps: float = 1e-6,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        if mode not in DCA_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {DCA_MODES}")
        self.hidden_dim = int(hidden_dim)
        self.max_depth = int(max_depth)
        self.mode = str(mode)

        if self.mode == "dca_attn_qkv":
            self.mixer: DepthRoutingMixer | None = None
            self.qkv_router: DeepCrossAttentionQKVRouter | None = DeepCrossAttentionQKVRouter(
                hidden_dim,
                max_depth,
                mode="grn_v3_dynamic",
                dim_dependent_bias=dim_dependent_bias,
                stack_repr=stack_repr,
                max_weight=max_weight,
                eps=eps,
                use_triton=use_triton,
            )
        else:
            self.mixer = DepthRoutingMixer(
                hidden_dim,
                max_depth,
                mode=self.mode,
                dim_dependent_bias=dim_dependent_bias,
                stack_repr=stack_repr,
                max_weight=max_weight,
                eps=eps,
                use_triton=use_triton,
            )
            self.qkv_router = None

    def forward(
        self,
        history: torch.Tensor | Sequence[torch.Tensor],
        *,
        return_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if self.qkv_router is not None:
            return self.qkv_router(history)
        if self.mixer is None:
            raise RuntimeError("Invariant violation: self.mixer is None")
        return self.mixer(history, return_weights=return_weights)


def _reduce_regime_vec_1d(
    rv: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fm8_partition_id: torch.Tensor | None = None,
    n_assets: int | None = None,
) -> torch.Tensor:
    """Zero-sync FM-8-aware reduction of 1D `[C]` or 2D `[N, C]` regime context.

    When `fm8_partition_id` (`[N]`) is supplied for a 2D `[N, C]` tensor, computes exact
    128-bucket FP64 per-partition means (`[N, C]`, exact `0.0` at pad rows `-1`) so heterogeneous
    markets NEVER cross-average even when called outside `_install_fm8_session_isolation`.
    Validates `fm8_partition_id` metadata strictly (1D signed integer tensor of matching length)
    with zero host syncs and never silently falls back to unisolated reduction.
    """
    t = rv.to(device=device, dtype=dtype)
    if fm8_partition_id is not None:
        from mars_titan.models.mmarrs.granular_heads import (
            _FM8_NUM_BUCKETS,
            _prepare_fm8_buckets,
        )

        if t.ndim == 2:
            n_rows = int(t.shape[0])
            c_dim = int(t.shape[1])
            if n_assets is not None and n_rows != int(n_assets):
                raise ValueError(
                    f"regime_vec rows ({n_rows}) must match n_assets ({int(n_assets)})"
                )
            _, valid, p_safe = _prepare_fm8_buckets(fm8_partition_id, n_rows, device)
            if n_rows == 0:
                return torch.zeros((0, c_dim), device=device, dtype=dtype)
            single_p = valid.all() & (p_safe == p_safe[:1]).all()
            vp2 = valid.unsqueeze(-1)
            t_clean = torch.where(
                vp2,
                torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros_like(t),
            )
            same_s = (t_clean == t_clean[:1]).all()
            single_1d = torch.where(same_s, t_clean[0], t_clean.mean(dim=0))
            single_2d = single_1d.unsqueeze(0).expand_as(t_clean)
            z64 = torch.zeros((n_rows, c_dim), device=device, dtype=torch.float64)
            t64 = torch.where(
                vp2,
                torch.nan_to_num(t.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0),
                z64,
            )
            v_f = vp2.to(dtype=torch.float64)
            sum_b = torch.zeros((_FM8_NUM_BUCKETS, c_dim), device=device, dtype=torch.float64)
            cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
            sum_b.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_rows, c_dim), t64)
            cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_f)
            mean_b = sum_b / cnt_b.clamp_min(1.0)
            part_2d = torch.where(
                vp2,
                mean_b.index_select(0, p_safe),
                z64,
            ).to(dtype=dtype)
            return torch.where(single_p, single_2d, part_2d)
        if t.ndim == 1:
            exp_n = (
                int(n_assets)
                if n_assets is not None
                else (
                    int(fm8_partition_id.shape[0])
                    if isinstance(fm8_partition_id, torch.Tensor) and fm8_partition_id.ndim == 1
                    else -1
                )
            )
            _prepare_fm8_buckets(fm8_partition_id, exp_n, device)
            return t.reshape(-1)
        raise ValueError(
            "regime_vec must be 1D [C] or 2D [N, C] when fm8_partition_id is given, "
            f"got shape {tuple(rv.shape)}"
        )
    if t.ndim >= 2:
        c_dim = int(t.shape[-1])
        t_flat = t.reshape(-1, c_dim)
        n_rows = int(t_flat.shape[0])
        if n_rows == 0:
            return torch.zeros((c_dim,), device=device, dtype=dtype)
        same = (t_flat == t_flat[:1]).all()
        return torch.where(same, t_flat[0], t_flat.mean(dim=0))
    return t.reshape(-1)


# ---------------------------------------------------------------------------
# 3. 3-Way Q/K/V Cross-Asset Attention Helper for F3 (Standard & DiffAttn!)
# ---------------------------------------------------------------------------


def _run_xasset_attn_qkv(
    attn: nn.Module,
    h_q: torch.Tensor,
    h_k: torch.Tensor,
    h_v: torch.Tensor,
    *,
    factor_mat: torch.Tensor | None = None,
    step_emb: torch.Tensor | None = None,
    regime_vec: torch.Tensor | None = None,
    fm8_partition_id: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Execute F3 Induced/Diff cross-asset attention (honoring activation checkpointing)."""
    cur_landmarks = getattr(attn, "landmarks", None)
    land_arg = cur_landmarks if isinstance(cur_landmarks, torch.Tensor) else None
    if (
        bool(getattr(attn, "_v15_sel_act_ckpt_wrapped", False))
        and attn.training
        and torch.is_grad_enabled()
    ):
        return torch.utils.checkpoint.checkpoint(
            _run_xasset_attn_qkv_impl,
            attn,
            h_q,
            h_k,
            h_v,
            landmarks_override=land_arg,
            factor_mat=factor_mat,
            step_emb=step_emb,
            regime_vec=regime_vec,
            fm8_partition_id=fm8_partition_id,
            use_reentrant=False,
            preserve_rng_state=True,
        )
    return _run_xasset_attn_qkv_impl(
        attn,
        h_q,
        h_k,
        h_v,
        landmarks_override=land_arg,
        factor_mat=factor_mat,
        step_emb=step_emb,
        regime_vec=regime_vec,
        fm8_partition_id=fm8_partition_id,
    )


def _run_xasset_attn_qkv_impl(
    attn: nn.Module,
    h_q: torch.Tensor,
    h_k: torch.Tensor,
    h_v: torch.Tensor,
    *,
    landmarks_override: torch.Tensor | None = None,
    factor_mat: torch.Tensor | None = None,
    step_emb: torch.Tensor | None = None,
    regime_vec: torch.Tensor | None = None,
    fm8_partition_id: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Execute F3 Induced/Diff cross-asset attention with independent 3-way Q/K/V inputs.

    Exact bit-for-bit parity with `attn(h, ...)` when `h_q == h_k == h_v == h`:
      - Phase 0 (factor tokens): `F_mat^T @ h_k_n / N`
      - Phase 1 (Asset -> Landmark Gather): `k1(h_k_n)`, `v1(h_v_n)`
      - Phase 2 (Landmark <-> Landmark Reasoning): unchanged
      - Phase 3 (Landmark -> Asset Broadcast): `q2(h_q_n)`
      - Figure 4 left skip: `out = h_q + out_gate * delta`
    When `fm8_partition_id` is provided, executes pure zero-sync 128-bucket vectorized scatter
    isolation (0 host syncs, CUDA-Graph safe, 0.000e+00 cross-partition & pad `-1` bleed).
    """
    from mars_titan.models.mmarrs.frontier_modules_sota import DiffInducedFactorCrossAttention
    from mars_titan.models.mmarrs.mor_loom_pc import InducedFactorCrossAttention

    eff_v_top: torch.Tensor | None = None
    p_safe_top: torch.Tensor | None = None
    n_b_top: int = 0
    if fm8_partition_id is not None:
        from mars_titan.models.mmarrs.granular_heads import (
            _FM8_NUM_BUCKETS,
            _prepare_fm8_buckets,
        )

        _, eff_v_top, p_safe_top = _prepare_fm8_buckets(
            fm8_partition_id, int(h_q.shape[0]), h_q.device
        )
        n_b_top = _FM8_NUM_BUCKETS

    if isinstance(attn, DiffInducedFactorCrossAttention):
        n_assets = h_q.shape[0]
        device, orig_dtype = h_q.device, h_q.dtype
        calc_dt = _calc_dtype(orig_dtype)
        land_src = attn.landmarks if landmarks_override is None else landmarks_override

        if eff_v_top is not None and p_safe_top is not None:
            if n_assets == 0:
                z0 = torch.zeros((), device=device, dtype=orig_dtype)
                return torch.zeros_like(h_q), dict(
                    landmark_attn_entropy=z0,
                    diff_lambda_mean=z0,
                    diff_lambda_gather=z0,
                    diff_lambda_mix=z0,
                    diff_lambda_broadcast=z0,
                )
            eff_v, p_safe_b = eff_v_top, p_safe_top
            n_b = n_b_top
            r_l = attn.n_landmarks
            n_h = attn.n_heads
            d_h = attn.head_dim
            d_m = attn.hidden_dim
            d_sub = d_h // 2

            hq_cl = torch.where(eff_v.unsqueeze(-1), h_q, torch.zeros_like(h_q))
            hk_cl = torch.where(eff_v.unsqueeze(-1), h_k, torch.zeros_like(h_k))
            hv_cl = torch.where(eff_v.unsqueeze(-1), h_v, torch.zeros_like(h_v))
            hq_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hq_cl), torch.zeros_like(hq_cl))
            hk_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hk_cl), torch.zeros_like(hk_cl))
            hv_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hv_cl), torch.zeros_like(hv_cl))

            cnt_b = torch.zeros((n_b, 1), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, p_safe_b.unsqueeze(-1), eff_v.unsqueeze(-1).to(torch.float64))
            cnt_c = cnt_b.clamp_min(1.0).to(dtype=calc_dt)

            q_land_base = land_src.to(device=device, dtype=orig_dtype)
            if step_emb is not None:
                q_land_base = q_land_base + step_emb.to(device=device, dtype=orig_dtype).unsqueeze(
                    0
                )
            q_land_b = q_land_base.unsqueeze(0).expand(n_b, r_l, d_m)
            if attn.regime_to_land is not None and regime_vec is not None:
                rv = regime_vec.to(device=device, dtype=orig_dtype)
                if rv.ndim == 2 and int(rv.shape[0]) == n_assets:
                    c_dim = int(rv.shape[-1])
                    rv64 = torch.where(
                        eff_v.unsqueeze(-1),
                        rv.to(dtype=torch.float64),
                        torch.zeros((n_assets, c_dim), device=device, dtype=torch.float64),
                    )
                    rsum_b = torch.zeros((n_b, c_dim), device=device, dtype=torch.float64)
                    rsum_b.scatter_add_(0, p_safe_b.unsqueeze(-1).expand(n_assets, c_dim), rv64)
                    reg_b = (rsum_b / cnt_b.clamp_min(1.0)).to(dtype=orig_dtype)
                    q_land_b = q_land_b + attn.regime_to_land(reg_b).unsqueeze(1)
                else:
                    q_land_b = q_land_b + attn.regime_to_land(rv.reshape(-1)).view(1, 1, d_m)

            with _autocast_disabled(device):
                hkn_c = hk_n.to(dtype=calc_dt)
                ql_c = q_land_b.to(dtype=calc_dt)
                if factor_mat is not None and int(factor_mat.shape[-1]) > 0:
                    m_fac = int(factor_mat.shape[-1])
                    fm_c = factor_mat.to(device=device, dtype=calc_dt)
                    fm_clean = torch.where(eff_v.unsqueeze(-1), fm_c, torch.zeros_like(fm_c))
                    outer_md = (fm_clean.unsqueeze(-1) * hkn_c.unsqueeze(-2)).reshape(
                        n_assets, m_fac * d_m
                    )
                    ftok_flat = torch.zeros((n_b, m_fac * d_m), device=device, dtype=calc_dt)
                    ftok_flat.scatter_add_(
                        0, p_safe_b.unsqueeze(-1).expand(n_assets, m_fac * d_m), outer_md
                    )
                    f_tok_b = ftok_flat.view(n_b, m_fac, d_m) / cnt_c.unsqueeze(-1)
                    fk_b = F.linear(f_tok_b, attn.f_k.weight.to(device=device, dtype=calc_dt), None)
                    fv_b = F.linear(f_tok_b, attn.f_v.weight.to(device=device, dtype=calc_dt), None)
                    qf_b = attn.qf_norm(ql_c.view(n_b, r_l, n_h, d_h).transpose(1, 2))
                    kf_b = attn.kf_norm(fk_b.view(n_b, m_fac, n_h, d_h).transpose(1, 2))
                    vf_b = fv_b.view(n_b, m_fac, n_h, d_h).transpose(1, 2)
                    inv_s0 = 1.0 / math.sqrt(float(d_h))
                    s0 = attn.softcap * torch.tanh(
                        (torch.matmul(qf_b, kf_b.transpose(-1, -2)) * inv_s0) / attn.softcap
                    )
                    a0 = torch.softmax(s0, dim=-1)
                    p0_delta = torch.matmul(a0, vf_b).transpose(1, 2).reshape(n_b, r_l, d_m)
                    land_seed_b = (ql_c + p0_delta).to(dtype=orig_dtype)
                else:
                    land_seed_b = q_land_b

                # Phase 1: Bucketed O(N * R * D) Differential Gather (`k1(hk_n)`, `v1(hv_n)`)
                ga = attn.gather_attn
                inv_sc1 = 1.0 / math.sqrt(float(d_sub))
                inv_cap1 = 1.0 / ga.softcap
                q1_b = attn.q1(land_seed_b).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
                k1_i = attn.k1(hk_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
                v1_i = attn.v1(hv_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
                q1a_b, q1b_b = q1_b.chunk(2, dim=-1)
                k1a_i, k1b_i = k1_i.chunk(2, dim=-1)
                q1a_i = ga.q_norm(q1a_b)[p_safe_b]
                k1a_n = ga.k_norm(k1a_i)
                s1_i = ga.softcap * torch.tanh(
                    (q1a_i * k1a_n.unsqueeze(1)).sum(dim=-1) * inv_sc1 * inv_cap1
                )
                s1_flat = s1_i.reshape(n_assets, r_l * n_h)
                p_rh = p_safe_b.unsqueeze(-1).expand(n_assets, r_l * n_h)
                ev_rh = eff_v.unsqueeze(-1)
                neg_inf_rh = torch.full(
                    (n_b, r_l * n_h), float("-inf"), device=device, dtype=calc_dt
                )
                m1_b = neg_inf_rh.scatter_reduce(
                    0,
                    p_rh,
                    torch.where(ev_rh, s1_flat, torch.full_like(s1_flat, float("-inf"))),
                    reduce="amax",
                    include_self=True,
                )
                m1_safe = torch.where(torch.isfinite(m1_b), m1_b, torch.zeros_like(m1_b))[p_safe_b]
                e1_flat = torch.where(ev_rh, torch.exp((s1_flat - m1_safe).clamp(max=80.0)), 0.0)
                z1_b = torch.zeros((n_b, r_l * n_h), device=device, dtype=calc_dt)
                z1_b.scatter_add_(0, p_rh, e1_flat)
                a1_i = torch.where(
                    ev_rh, e1_flat / z1_b[p_safe_b].clamp_min(1e-30), torch.zeros_like(e1_flat)
                ).view(n_assets, r_l, n_h)
                lam1 = ga.effective_lambda(device=device, dtype=calc_dt)
                if ga.zero_lambda_control:
                    ad1_i = a1_i
                else:
                    q1b_i = ga.q_norm(q1b_b)[p_safe_b]
                    k1b_n = ga.k_norm(k1b_i)
                    s2_i = ga.softcap * torch.tanh(
                        (q1b_i * k1b_n.unsqueeze(1)).sum(dim=-1) * inv_sc1 * inv_cap1
                    )
                    s2_flat = s2_i.reshape(n_assets, r_l * n_h)
                    m2_b = neg_inf_rh.scatter_reduce(
                        0,
                        p_rh,
                        torch.where(ev_rh, s2_flat, torch.full_like(s2_flat, float("-inf"))),
                        reduce="amax",
                        include_self=True,
                    )
                    m2_safe = torch.where(torch.isfinite(m2_b), m2_b, torch.zeros_like(m2_b))[
                        p_safe_b
                    ]
                    e2_flat = torch.where(
                        ev_rh, torch.exp((s2_flat - m2_safe).clamp(max=80.0)), 0.0
                    )
                    z2_b = torch.zeros((n_b, r_l * n_h), device=device, dtype=calc_dt)
                    z2_b.scatter_add_(0, p_rh, e2_flat)
                    a2_i = torch.where(
                        ev_rh, e2_flat / z2_b[p_safe_b].clamp_min(1e-30), torch.zeros_like(e2_flat)
                    ).view(n_assets, r_l, n_h)
                    ad1_i = a1_i - lam1.view(1, 1, n_h) * a2_i
                g_contrib = (ad1_i.unsqueeze(-1) * v1_i.unsqueeze(1)).reshape(n_assets, r_l * d_m)
                g_sum_b = torch.zeros((n_b, r_l * d_m), device=device, dtype=calc_dt)
                g_sum_b.scatter_add_(
                    0, p_safe_b.unsqueeze(-1).expand(n_assets, r_l * d_m), g_contrib
                )
                g_out_b = g_sum_b.view(n_b, r_l, n_h, d_h).transpose(1, 2)
                g_msq = g_out_b.pow(2).mean(dim=-1, keepdim=True)
                gn_w1 = ga.group_norm_weight.to(device=device, dtype=calc_dt)
                g_out_b = g_out_b * torch.rsqrt(g_msq + ga.eps) * gn_w1 * (1.0 - ga.lambda_init)
                land_b = land_seed_b + g_out_b.transpose(1, 2).reshape(n_b, r_l, d_m).to(
                    dtype=orig_dtype
                )

                # Phase 2: Batched Landmark <-> Landmark Reasoning (`[B, H, R, R]`)
                land_m_b = attn.norm_m(land_b)
                qm_b = attn.qm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
                km_b = attn.km(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
                vm_b = attn.vm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
                m_out_b, lam2, _ = attn.mix_attn(qm_b, km_b, vm_b, key_mask=None)
                land_tilde_b = land_b + m_out_b.transpose(1, 2).reshape(n_b, r_l, d_m)

                # Phase 3: Per-Asset Broadcast (`q2(hq_n)` from own partition's landmarks)
                ba = attn.broadcast_attn
                inv_sc3 = 1.0 / math.sqrt(float(d_sub))
                inv_cap3 = 1.0 / ba.softcap
                land_b2 = attn.norm_b(land_tilde_b)
                q2_i = attn.q2(hq_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
                k2_b = attn.k2(land_b2).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
                v2_b = attn.v2(land_b2).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
                q2a_i, q2b_i = q2_i.chunk(2, dim=-1)
                k2a_b, k2b_b = k2_b.chunk(2, dim=-1)
                q2a_n = ba.q_norm(q2a_i)
                k2a_i = ba.k_norm(k2a_b)[p_safe_b]
                sb1 = ba.softcap * torch.tanh(
                    (q2a_n.unsqueeze(1) * k2a_i).sum(dim=-1) * inv_sc3 * inv_cap3
                )
                ab1 = torch.softmax(sb1, dim=1)
                lam3 = ba.effective_lambda(device=device, dtype=calc_dt)
                if ba.zero_lambda_control:
                    adb = ab1
                else:
                    q2b_n = ba.q_norm(q2b_i)
                    k2b_i = ba.k_norm(k2b_b)[p_safe_b]
                    sb2 = ba.softcap * torch.tanh(
                        (q2b_n.unsqueeze(1) * k2b_i).sum(dim=-1) * inv_sc3 * inv_cap3
                    )
                    ab2 = torch.softmax(sb2, dim=1)
                    adb = ab1 - lam3.view(1, 1, n_h) * ab2
                v2_i = v2_b[p_safe_b]
                b_out_i = (adb.unsqueeze(-1) * v2_i).sum(dim=1)
                b_msq = b_out_i.pow(2).mean(dim=-1, keepdim=True)
                gn_w3 = ba.group_norm_weight.to(device=device, dtype=calc_dt).view(1, n_h, d_h)
                b_out_i = b_out_i * torch.rsqrt(b_msq + ba.eps) * gn_w3 * (1.0 - ba.lambda_init)
                delta_i = attn.out_proj(b_out_i.reshape(n_assets, d_m).to(dtype=orig_dtype))

            with torch.no_grad():
                with _autocast_disabled(device):
                    ent_r = -(ab1 * torch.log(ab1.clamp_min(1e-8))).sum(dim=1)
                    ev_f = eff_v.to(dtype=calc_dt).unsqueeze(-1)
                    has_any = eff_v.any()
                    ent_val = torch.where(
                        has_any,
                        (ent_r * ev_f).sum() / (ev_f.sum() * float(n_h)).clamp_min(1.0),
                        torch.zeros((), device=device, dtype=calc_dt),
                    )
                    l1_m, l2_m, l3_m = lam1.mean(), lam2.mean(), lam3.mean()
                    la_m = (l1_m + l2_m + l3_m) / 3.0

            gate = attn.out_gate.to(device=device, dtype=orig_dtype)
            out_all = torch.where(
                eff_v.unsqueeze(-1), hq_cl + gate * delta_i, torch.zeros_like(hq_cl)
            )
            return out_all, dict(
                landmark_attn_entropy=ent_val.to(dtype=orig_dtype),
                diff_lambda_mean=la_m.to(dtype=orig_dtype),
                diff_lambda_gather=l1_m.to(dtype=orig_dtype),
                diff_lambda_mix=l2_m.to(dtype=orig_dtype),
                diff_lambda_broadcast=l3_m.to(dtype=orig_dtype),
            )

        hq_n = attn.in_norm(h_q)
        hk_n = attn.in_norm(h_k)
        hv_n = attn.in_norm(h_v)

        q_land = land_src.to(device=device, dtype=orig_dtype)
        if step_emb is not None:
            q_land = q_land + step_emb.to(device=device, dtype=orig_dtype).unsqueeze(0)
        if attn.regime_to_land is not None and regime_vec is not None:
            reg = _reduce_regime_vec_1d(regime_vec, device=device, dtype=orig_dtype)
            q_land = q_land + attn.regime_to_land(reg).unsqueeze(0)

        if factor_mat is not None and factor_mat.shape[-1] > 0:
            with _autocast_disabled(device):
                fm_c = factor_mat.to(device=device, dtype=calc_dt)
                hkn_c = hk_n.to(dtype=calc_dt)
                denom_n = max(float(n_assets), 1.0)
                f_tok_c = (fm_c.T @ hkn_c) / denom_n
                fk_c = F.linear(f_tok_c, attn.f_k.weight.to(device=device, dtype=calc_dt), None)
                fv_c = F.linear(f_tok_c, attn.f_v.weight.to(device=device, dtype=calc_dt), None)
                qf = attn.qf_norm(attn._split_heads(q_land.to(dtype=calc_dt)))
                kf = attn.kf_norm(attn._split_heads(fk_c))
                vf = attn._split_heads(fv_c)
                inv_s0 = 1.0 / math.sqrt(float(attn.head_dim))
                s0 = attn.softcap * torch.tanh(
                    (torch.matmul(qf, kf.transpose(-1, -2)) * inv_s0) / attn.softcap
                )
                a0 = torch.softmax(s0, dim=-1)
                land_seed = q_land + attn._merge_heads(torch.matmul(a0, vf)).to(dtype=orig_dtype)
        else:
            land_seed = q_land

        q1 = attn._split_heads(attn.q1(land_seed))
        k1 = attn._split_heads(attn.k1(hk_n))
        v1 = attn._split_heads(attn.v1(hv_n))
        g_out, lam1, _ = attn.gather_attn(q1, k1, v1, key_mask=None)
        land = land_seed + attn._merge_heads(g_out)

        land_m = attn.norm_m(land)
        qm = attn._split_heads(attn.qm(land_m))
        km = attn._split_heads(attn.km(land_m))
        vm = attn._split_heads(attn.vm(land_m))
        m_out, lam2, _ = attn.mix_attn(qm, km, vm, key_mask=None)
        land_tilde = land + attn._merge_heads(m_out)

        land_b = attn.norm_b(land_tilde)
        q2 = attn._split_heads(attn.q2(hq_n))
        k2 = attn._split_heads(attn.k2(land_b))
        v2 = attn._split_heads(attn.v2(land_b))
        b_out, lam3, a1_bcast = attn.broadcast_attn(q2, k2, v2, key_mask=None)
        delta = attn.out_proj(attn._merge_heads(b_out))

        with torch.no_grad():
            with _autocast_disabled(device):
                ent = -(a1_bcast * torch.log(a1_bcast.clamp_min(1e-8))).sum(dim=-1).mean()
                lam1_m, lam2_m, lam3_m = lam1.mean(), lam2.mean(), lam3.mean()
                lam_all = (lam1_m + lam2_m + lam3_m) / 3.0

        gate = attn.out_gate.to(device=device, dtype=orig_dtype)
        out = h_q + gate * delta
        return out, dict(
            landmark_attn_entropy=ent.to(dtype=orig_dtype),
            diff_lambda_mean=lam_all.to(dtype=orig_dtype),
            diff_lambda_gather=lam1_m.to(dtype=orig_dtype),
            diff_lambda_mix=lam2_m.to(dtype=orig_dtype),
            diff_lambda_broadcast=lam3_m.to(dtype=orig_dtype),
        )

    if isinstance(attn, InducedFactorCrossAttention):
        n_assets = h_q.shape[0]
        device, dtype = h_q.device, h_q.dtype
        land_src_i = attn.landmarks if landmarks_override is None else landmarks_override
        if eff_v_top is not None and p_safe_top is not None:
            if n_assets == 0:
                return torch.zeros_like(h_q), dict(
                    landmark_attn_entropy=torch.zeros((), device=device, dtype=dtype)
                )
            eff_v, p_safe_b = eff_v_top, p_safe_top
            n_b = n_b_top
            r_l = attn.n_landmarks
            n_h = attn.n_heads
            d_h = attn.head_dim
            d_m = attn.hidden_dim
            calc_dt = _calc_dtype(dtype)

            hq_cl = torch.where(eff_v.unsqueeze(-1), h_q, torch.zeros_like(h_q))
            hk_cl = torch.where(eff_v.unsqueeze(-1), h_k, torch.zeros_like(h_k))
            hv_cl = torch.where(eff_v.unsqueeze(-1), h_v, torch.zeros_like(h_v))
            hq_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hq_cl), torch.zeros_like(hq_cl))
            hk_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hk_cl), torch.zeros_like(hk_cl))
            hv_n = torch.where(eff_v.unsqueeze(-1), attn.in_norm(hv_cl), torch.zeros_like(hv_cl))

            cnt_b = torch.zeros((n_b, 1), device=device, dtype=torch.float64)
            cnt_b.scatter_add_(0, p_safe_b.unsqueeze(-1), eff_v.unsqueeze(-1).to(torch.float64))
            cnt_c = cnt_b.clamp_min(1.0).to(dtype=calc_dt)

            q_land_base = land_src_i.to(device=device, dtype=dtype)
            if step_emb is not None:
                q_land_base = q_land_base + step_emb.to(device=device, dtype=dtype).unsqueeze(0)
            q_land_b = q_land_base.unsqueeze(0).expand(n_b, r_l, d_m)
            if attn.regime_to_land is not None and regime_vec is not None:
                rv = regime_vec.to(device=device, dtype=dtype)
                if rv.ndim == 2 and int(rv.shape[0]) == n_assets:
                    c_dim = int(rv.shape[-1])
                    rv64 = torch.where(
                        eff_v.unsqueeze(-1),
                        rv.to(dtype=torch.float64),
                        torch.zeros((n_assets, c_dim), device=device, dtype=torch.float64),
                    )
                    rsum_b = torch.zeros((n_b, c_dim), device=device, dtype=torch.float64)
                    rsum_b.scatter_add_(0, p_safe_b.unsqueeze(-1).expand(n_assets, c_dim), rv64)
                    reg_b = (rsum_b / cnt_b.clamp_min(1.0)).to(dtype=dtype)
                    q_land_b = q_land_b + attn.regime_to_land(reg_b).unsqueeze(1)
                else:
                    q_land_b = q_land_b + attn.regime_to_land(rv.reshape(-1)).view(1, 1, d_m)

            if factor_mat is not None and int(factor_mat.shape[-1]) > 0:
                m_fac = int(factor_mat.shape[-1])
                fm_c = factor_mat.to(device=device, dtype=calc_dt)
                fm_clean = torch.where(eff_v.unsqueeze(-1), fm_c, torch.zeros_like(fm_c))
                outer_md = (fm_clean.unsqueeze(-1) * hk_n.to(dtype=calc_dt).unsqueeze(-2)).reshape(
                    n_assets, m_fac * d_m
                )
                ftok_flat = torch.zeros((n_b, m_fac * d_m), device=device, dtype=calc_dt)
                ftok_flat.scatter_add_(
                    0, p_safe_b.unsqueeze(-1).expand(n_assets, m_fac * d_m), outer_md
                )
                f_tok_b = (ftok_flat.view(n_b, m_fac, d_m) / cnt_c.unsqueeze(-1)).to(dtype=dtype)
                qf_b = attn.qf_norm(q_land_b.view(n_b, r_l, n_h, d_h).transpose(1, 2))
                kf_b = attn.kf_norm(attn.f_k(f_tok_b).view(n_b, m_fac, n_h, d_h).transpose(1, 2))
                vf_b = attn.f_v(f_tok_b).view(n_b, m_fac, n_h, d_h).transpose(1, 2)
                land_seed_b = q_land_b + F.scaled_dot_product_attention(qf_b, kf_b, vf_b).transpose(
                    1, 2
                ).reshape(n_b, r_l, d_m)
            else:
                land_seed_b = q_land_b

            inv_s = 1.0 / math.sqrt(float(d_h))
            q1_b = attn.q1_norm(attn.q1(land_seed_b).view(n_b, r_l, n_h, d_h).transpose(1, 2))
            q1_i = q1_b.transpose(1, 2)[p_safe_b].to(dtype=calc_dt)  # [N, R, H, d_h]
            k1_i = (
                attn.k1_norm(attn.k1(hk_n).view(n_assets, n_h, d_h).unsqueeze(0))
                .squeeze(0)
                .to(dtype=calc_dt)
            )
            v1_i = attn.v1(hv_n).view(n_assets, n_h, d_h).to(dtype=calc_dt)
            s1_flat = ((q1_i * k1_i.unsqueeze(1)).sum(dim=-1) * inv_s).reshape(n_assets, r_l * n_h)
            p_rh = p_safe_b.unsqueeze(-1).expand(n_assets, r_l * n_h)
            ev_rh = eff_v.unsqueeze(-1)
            neg_inf_rh = torch.full((n_b, r_l * n_h), float("-inf"), device=device, dtype=calc_dt)
            m1_b = neg_inf_rh.scatter_reduce(
                0,
                p_rh,
                torch.where(ev_rh, s1_flat, torch.full_like(s1_flat, float("-inf"))),
                reduce="amax",
                include_self=True,
            )
            m1_safe = torch.where(torch.isfinite(m1_b), m1_b, torch.zeros_like(m1_b))[p_safe_b]
            e1_flat = torch.where(ev_rh, torch.exp((s1_flat - m1_safe).clamp(max=80.0)), 0.0)
            z1_b = torch.zeros((n_b, r_l * n_h), device=device, dtype=calc_dt)
            z1_b.scatter_add_(0, p_rh, e1_flat)
            a1_i = torch.where(
                ev_rh, e1_flat / z1_b[p_safe_b].clamp_min(1e-30), torch.zeros_like(e1_flat)
            ).view(n_assets, r_l, n_h)
            g_contrib = (a1_i.unsqueeze(-1) * v1_i.unsqueeze(1)).reshape(n_assets, r_l * d_m)
            g_sum_b = torch.zeros((n_b, r_l * d_m), device=device, dtype=calc_dt)
            g_sum_b.scatter_add_(0, p_safe_b.unsqueeze(-1).expand(n_assets, r_l * d_m), g_contrib)
            land_b = land_seed_b + g_sum_b.view(n_b, r_l, d_m).to(dtype=dtype)

            land_m_b = attn.norm_m(land_b)
            qm_b = attn.qm_norm(attn.qm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2))
            km_b = attn.km_norm(attn.km(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2))
            vm_b = attn.vm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
            land_tilde_b = land_b + F.scaled_dot_product_attention(qm_b, km_b, vm_b).transpose(
                1, 2
            ).reshape(n_b, r_l, d_m)

            land_b2 = attn.norm_b(land_tilde_b)
            q2_i = (
                attn.q2_norm(attn.q2(hq_n).view(n_assets, n_h, d_h).unsqueeze(0))
                .squeeze(0)
                .to(dtype=calc_dt)
            )
            k2_b = attn.k2_norm(attn.k2(land_b2).view(n_b, r_l, n_h, d_h).transpose(1, 2))
            k2_i = k2_b.transpose(1, 2)[p_safe_b].to(dtype=calc_dt)
            v2_i = attn.v2(land_b2).view(n_b, r_l, n_h, d_h)[p_safe_b].to(dtype=calc_dt)
            p_b = torch.softmax((q2_i.unsqueeze(1) * k2_i).sum(dim=-1) * inv_s, dim=1)
            bcast_i = (p_b.unsqueeze(-1) * v2_i).sum(dim=1).reshape(n_assets, d_m).to(dtype=dtype)
            delta_i = attn.out_proj(bcast_i)
            with torch.no_grad():
                ent_r = -(p_b * torch.log(p_b.clamp_min(1e-8))).sum(dim=1)
                ev_f = eff_v.to(dtype=calc_dt).unsqueeze(-1)
                ent_val = torch.where(
                    eff_v.any(),
                    (ent_r * ev_f).sum() / (ev_f.sum() * float(n_h)).clamp_min(1.0),
                    torch.zeros((), device=device, dtype=calc_dt),
                )
            out_all = torch.where(
                eff_v.unsqueeze(-1),
                hq_cl + attn.out_gate.to(device=device, dtype=dtype) * delta_i,
                torch.zeros_like(hq_cl),
            )
            single_p = eff_v.all() & (p_safe_b == p_safe_b[:1]).all()
            fm_s = (
                torch.where(
                    eff_v.unsqueeze(-1),
                    factor_mat,
                    torch.zeros_like(factor_mat),
                )
                if factor_mat is not None
                else None
            )
            rv_s = (
                torch.where(
                    eff_v.unsqueeze(-1),
                    regime_vec,
                    torch.zeros_like(regime_vec),
                )
                if (
                    regime_vec is not None
                    and regime_vec.ndim == 2
                    and int(regime_vec.shape[0]) == n_assets
                )
                else regime_vec
            )
            out_s, diag_s = _run_xasset_attn_qkv_impl(
                attn,
                hq_cl,
                hk_cl,
                hv_cl,
                landmarks_override=landmarks_override,
                factor_mat=fm_s,
                step_emb=step_emb,
                regime_vec=rv_s,
                fm8_partition_id=None,
            )
            return (
                torch.where(single_p, out_s, out_all),
                dict(
                    landmark_attn_entropy=torch.where(
                        single_p, diag_s["landmark_attn_entropy"], ent_val.to(dtype=dtype)
                    )
                ),
            )
        hq_n = attn.in_norm(h_q)
        hk_n = attn.in_norm(h_k)
        hv_n = attn.in_norm(h_v)

        q_land = land_src_i.to(device=device, dtype=dtype)
        if step_emb is not None:
            q_land = q_land + step_emb.to(device=device, dtype=dtype).unsqueeze(0)
        if attn.regime_to_land is not None and regime_vec is not None:
            reg = _reduce_regime_vec_1d(regime_vec, device=device, dtype=dtype)
            q_land = q_land + attn.regime_to_land(reg).unsqueeze(0)

        if factor_mat is not None and factor_mat.shape[-1] > 0:
            f_tok = (factor_mat.to(device=device, dtype=dtype).T @ hk_n) / max(n_assets, 1)
            qf = attn.qf_norm(attn._split_heads(q_land))
            kf = attn.kf_norm(attn._split_heads(attn.f_k(f_tok)))
            vf = attn._split_heads(attn.f_v(f_tok))
            land_seed = q_land + attn._merge_heads(F.scaled_dot_product_attention(qf, kf, vf))
        else:
            land_seed = q_land

        q1 = attn.q1_norm(attn._split_heads(attn.q1(land_seed)))
        k1 = attn.k1_norm(attn._split_heads(attn.k1(hk_n)))
        v1 = attn._split_heads(attn.v1(hv_n))
        land = land_seed + attn._merge_heads(F.scaled_dot_product_attention(q1, k1, v1))

        land_m = attn.norm_m(land)
        qm = attn.qm_norm(attn._split_heads(attn.qm(land_m)))
        km = attn.km_norm(attn._split_heads(attn.km(land_m)))
        vm = attn._split_heads(attn.vm(land_m))
        land_tilde = land + attn._merge_heads(F.scaled_dot_product_attention(qm, km, vm))

        land_b = attn.norm_b(land_tilde)
        q2 = attn.q2_norm(attn._split_heads(attn.q2(hq_n)))
        k2 = attn.k2_norm(attn._split_heads(attn.k2(land_b)))
        v2 = attn._split_heads(attn.v2(land_b))
        bcast = attn._merge_heads(F.scaled_dot_product_attention(q2, k2, v2))
        delta = attn.out_proj(bcast)

        with torch.no_grad():
            inv_s = 1.0 / math.sqrt(float(attn.head_dim))
            logits_b = torch.matmul(q2.float(), k2.float().transpose(-1, -2)) * inv_s
            p_b = torch.softmax(logits_b, dim=-1)
            ent = -(p_b * torch.log(p_b.clamp_min(1e-8))).sum(dim=-1).mean().to(dtype=dtype)

        out = h_q + attn.out_gate.to(device=device, dtype=dtype) * delta
        return out, dict(landmark_attn_entropy=ent)

    if fm8_partition_id is not None:
        raise TypeError(
            f"Unsupported cross-asset attention module {type(attn).__name__} with fm8_partition_id"
        )
    return attn(h_q, factor_mat=factor_mat, step_emb=step_emb, regime_vec=regime_vec)


# ---------------------------------------------------------------------------
# 4. Family-Specific DCA Module Containers (Strict <0.2% Overhead, Clean Naming)
# ---------------------------------------------------------------------------


class _F1BackboneDCAAdapter(nn.Module):
    """F1 (`titans_original`): 4-stage GRN/DCA routing (`enc`, `tabm_skip`, `memory`, `core`)."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        mode: str = "grn_v3_dynamic",
        max_weight: float | None = 4.0,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        eff_mode = "grn_v3_dynamic" if mode == "dca_attn_qkv" else mode
        self.readout_grn = DepthRoutingMixer(
            hidden_dim,
            max_depth=4,
            mode=eff_mode,
            dim_dependent_bias=True,
            stack_repr="states",
            max_weight=max_weight,
            use_triton=use_triton,
        )


class _F2HolographicDCAAdapter(nn.Module):
    """F2 (`holographic_brain`): pure DL residual routing across embed/LGN/FHRR/PC cycles."""

    def __init__(
        self,
        hidden_dim: int,
        max_cycles: int,
        *,
        mode: str = "grn_v3_dynamic",
        max_weight: float | None = 4.0,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        eff_mode = "grn_v3_dynamic" if mode == "dca_attn_qkv" else mode
        # Stages: [raw_embed, lgn_cortical, fhrr_memory, pc_0, ..., pc_{C-1}]
        self.cycle_grn = DepthRoutingMixer(
            hidden_dim,
            max_depth=3 + max(max_cycles - 1, 0),
            mode=eff_mode,
            dim_dependent_bias=False,
            stack_repr="states",
            max_weight=max_weight,
            use_triton=use_triton,
        )
        self.readout_grn = DepthRoutingMixer(
            hidden_dim,
            max_depth=3 + max_cycles,
            mode=eff_mode,
            dim_dependent_bias=True,
            stack_repr="states",
            max_weight=max_weight,
            use_triton=use_triton,
        )


class _SharedDynQKVProj(nn.Module):
    """Weight-tied dynamic query vectors for F3 Q/K/V DCA (named `depth_router` -> non-Muon)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.q_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))
        self.k_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))
        self.v_dyn_weight = nn.Parameter(torch.zeros((hidden_dim,), dtype=torch.float32))


class _F3LoopedDCAAdapter(nn.Module):
    """F3 (`mmarrs_titan`): 3-way Q/K/V DCA across loop depth + Readout GRN + optional mHC."""

    def __init__(
        self,
        hidden_dim: int,
        max_loops: int,
        *,
        mode: str = "dca_attn_qkv",
        use_mhc: bool = False,
        n_streams: int = 4,
        sinkhorn_iters: int = 20,
        alpha_post: float = 0.85,
        max_weight: float | None = 4.0,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.max_loops = int(max_loops)
        self.mode = str(mode)
        self.use_mhc = bool(use_mhc)

        is_qkv_dynamic = self.mode in ("dca_attn_qkv", "grn_v3_dynamic")
        step_mode = "grn_v3_dynamic" if is_qkv_dynamic else self.mode
        readout_mode = "grn_v3_dynamic" if self.mode == "dca_attn_qkv" else self.mode

        # Weight-tied dynamic Q/K/V vectors keep F3 overhead <0.18% even at D=128 on US_2015 D1!
        if is_qkv_dynamic and self.max_loops >= 2:
            self.depth_router_shared: _SharedDynQKVProj | None = _SharedDynQKVProj(hidden_dim)
            ext_qkv: tuple[nn.Parameter, nn.Parameter, nn.Parameter] | None = (
                self.depth_router_shared.q_dyn_weight,
                self.depth_router_shared.k_dyn_weight,
                self.depth_router_shared.v_dyn_weight,
            )
        else:
            self.depth_router_shared = None
            ext_qkv = None

        # Per-loop 3-way Q/K/V routers for k = 1 .. max_loops - 1 (depth = k + 1)
        self.step_qkv_routers = nn.ModuleList(
            [
                DeepCrossAttentionQKVRouter(
                    hidden_dim,
                    max_depth=k + 1,
                    mode=step_mode,
                    dim_dependent_bias=True,
                    stack_repr="states",
                    max_weight=max_weight,
                    use_triton=use_triton,
                    external_dyn_weights=ext_qkv,
                )
                for k in range(1, self.max_loops)
            ]
        )

        self.readout_grn = DepthRoutingMixer(
            hidden_dim,
            max_depth=self.max_loops + 1,
            mode=readout_mode,
            dim_dependent_bias=True,
            stack_repr="states",
            max_weight=max_weight,
            use_triton=use_triton,
        )

        if self.use_mhc:
            from mars_titan.models.mmarrs.wave4_innovations_sota import ManifoldHyperConnectionLoop

            self.mhc: ManifoldHyperConnectionLoop | None = ManifoldHyperConnectionLoop(
                hidden_dim,
                n_streams=n_streams,
                sinkhorn_iters=sinkhorn_iters,
                alpha_post=alpha_post,
                identity_res_control=False,
            )
        else:
            self.mhc = None


class _F4CognitiveDCAAdapter(nn.Module):
    """F4 (`titans_cognitive_core`): inter-step & readout GRN preserving obs_embed + tools."""

    def __init__(
        self,
        hidden_dim: int,
        thinking_steps: int,
        *,
        has_tools: bool = True,
        mode: str = "grn_v3_dynamic",
        max_weight: float | None = 4.0,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        eff_mode = "grn_v3_dynamic" if mode == "dca_attn_qkv" else mode
        self.has_tools = bool(has_tools)
        self.thinking_steps = int(thinking_steps)

        if self.thinking_steps >= 2:
            # Delta stack: [anchor_x, prev_tool_msg, residual] (or 2 slots when no_tools)
            self.inter_step_grn: DepthRoutingMixer | None = DepthRoutingMixer(
                hidden_dim,
                max_depth=3 if self.has_tools else 2,
                mode=eff_mode,
                dim_dependent_bias=True,
                stack_repr="deltas",
                max_weight=max_weight,
                use_triton=use_triton,
            )
        else:
            self.inter_step_grn = None

        # Readout delta stack: [anchor_x, tool_bank_fused, step_deltas..., h_acc_delta]
        readout_depth = self.thinking_steps + (2 if self.has_tools else 1)
        self.readout_grn = DepthRoutingMixer(
            hidden_dim,
            max_depth=readout_depth,
            mode=eff_mode,
            dim_dependent_bias=True,
            stack_repr="deltas",
            max_weight=max_weight,
            use_triton=use_triton,
        )


# ---------------------------------------------------------------------------
# 5. Non-Invasive Family Adapters (`attach_dca_to_model`) — ZERO src/ Edits!
# ---------------------------------------------------------------------------


@dataclass
class DCAAttachmentHandle:
    """Metadata, parameter overhead report, and clean detach handle for attached DCA modules."""

    model: nn.Module
    family: str
    mode: str
    use_mhc: bool
    base_params: int
    added_params: int
    total_params: int
    param_overhead_pct: float
    dca_module: nn.Module
    _detach_fn: Any

    def detach(self) -> None:
        """Restore original model forward methods and remove attached DCA submodules."""
        self._detach_fn()


def _attach_dca_f1(
    model: nn.Module,
    *,
    mode: str,
    max_weight: float | None,
    use_triton: bool,
) -> tuple[nn.Module, Any]:
    from mars_titan.models.mmarrs.blackwell_kernels import fused_cross_sectional_zscore_clip
    from mars_titan.models.mmarrs.model import MMARRSTitan

    if not isinstance(model, MMARRSTitan):
        raise TypeError(f"Expected MMARRSTitan for F1; got {type(model)}")

    d = int(model.config.hidden_dim)
    adapter = _F1BackboneDCAAdapter(d, mode=mode, max_weight=max_weight, use_triton=use_triton)
    ref_p = next(model.parameters())
    adapter = adapter.to(device=ref_p.device, dtype=ref_p.dtype)
    model.dca_adapter = adapter

    orig_forward_session = model.forward_session

    def _f1_dca_forward_session(
        self: MMARRSTitan,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        enable_early_exit: bool | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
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
        v15_fm8_ids: torch.Tensor | None = None
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                with_v15_context_fm8,
            )

            assert_v15_strict_fp32_runtime(batch["prices"], v15_factors, module=self, batch=batch)
            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context, batch)
            if v15_active and v15_fm8_ids is not None:
                v15_context = with_v15_context_fm8(v15_context, v15_fm8_ids)
        elif isinstance(batch.get("fm8_partition_ids"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_ids"]
        elif isinstance(batch.get("fm8_partition_id"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_id"]
        st: dict[str, object] = {} if state is None else dict(state)
        if v15_fm8_ids is not None:
            mod_tokens, mod_mask, prices_in = self._encode_modalities(
                batch, fm8_partition_ids=v15_fm8_ids
            )
        else:
            mod_tokens, mod_mask, prices_in = self._encode_modalities(batch)
        n_assets = mod_tokens.shape[0]
        device, dtype = mod_tokens.device, mod_tokens.dtype
        c = self.config

        phys_raw = batch.get("physics_v4")
        if phys_raw is None:
            phys_zeros = torch.zeros((n_assets, c.physics_dim), device=device, dtype=dtype)
            phys_in = (
                torch.cat([phys_zeros, phys_zeros], dim=-1)
                if c.use_dual_level_rank_input
                else phys_zeros
            )
        else:
            phys_in = self._preprocess_cross_section(
                phys_raw.to(device=device, dtype=dtype), apply_gaussian_rank=True
            )
        phys_emb = self.enc_physics(phys_in)

        ctx = batch.get("high_snr_context")
        if ctx is None:
            ctx = torch.zeros((n_assets, c.context_dim), device=device, dtype=dtype)
        else:
            ctx = ctx.to(device=device, dtype=dtype)
            ctx = torch.where(torch.isfinite(ctx), ctx, torch.zeros_like(ctx))

        regime_vec = batch.get("regime_vec")
        if regime_vec is None:
            regime_vec = ctx.mean(dim=0)
        else:
            regime_vec = regime_vec.to(device=device, dtype=dtype)

        rmt_loadings = batch.get("rmt_loadings")
        exposures = batch.get("exposures")
        ne_signal = batch.get("ne_signal")
        if ne_signal is None and isinstance(st.get("last_ne_signal"), torch.Tensor):
            ne_signal = st["last_ne_signal"]  # type: ignore[assignment]
        asset_ids = batch.get("asset_ids")
        horizon_mask = batch.get("horizon_mask")
        placebo_ctx = batch.get("placebo_high_snr_context")
        if placebo_ctx is None:
            placebo_ctx = batch.get("shuffled_context")

        # Stage 0: multimodal fusion output (`h0_enc`)
        set_fusion_diag: dict[str, torch.Tensor] = {}
        if self.set_modality_fusion is not None:
            core_anchor = self.fusion_norm(
                self.fusion_proj(torch.cat([mod_tokens[:, 0], phys_emb], dim=-1))
            )
            mod_age = batch.get("modality_age")
            aux_age = (
                mod_age[:, 1:5]
                if isinstance(mod_age, torch.Tensor) and mod_age.ndim == 2 and mod_age.shape[1] >= 5
                else None
            )
            x0, set_fusion_diag = self.set_modality_fusion(
                mod_tokens[:, 1:5],
                mod_mask[:, 1:5],
                core_anchor,
                modality_age=aux_age,
            )
        else:
            denom = mod_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            mod_pooled = (mod_tokens * mod_mask.unsqueeze(-1)).sum(dim=1) / denom
            x0 = self.fusion_norm(self.fusion_proj(torch.cat([mod_pooled, phys_emb], dim=-1)))
        h0_enc = x0

        # Stage 1: TabM technical skip + Blackwell z-score clip (`h1_skip`)
        if self.enc_tabm_skip is not None:
            x0 = x0 + self.enc_tabm_skip(torch.cat([prices_in, phys_in], dim=-1))
        if c.use_fused_blackwell_kernels and n_assets >= 2:
            x0 = x0 + 0.05 * fused_cross_sectional_zscore_clip(x0, clip_val=8.0, use_triton=True)
        x0_pre_mem = x0
        h1_skip = x0

        # Stage 2: memory + optional hypergraph / HRR (`h2_mem`)
        hg_diag: dict[str, torch.Tensor] = {}
        if self.hypergraph is not None:
            x0, hg_diag = self.hypergraph(x0, rmt_loadings=rmt_loadings)

        mem_diag: dict[str, torch.Tensor] = {}
        if self.neuromod_memory is not None:
            x0, mem_diag = self.neuromod_memory.read(
                x0,
                st.get("titans_state"),  # type: ignore[arg-type]
                ne_signal=ne_signal,
                asset_ids=asset_ids,
            )

        ood_energy = torch.zeros(n_assets, device=device, dtype=dtype)
        if self.hrr_hopfield is not None:
            reg_key = self.regime_proj(
                _reduce_regime_vec_1d(
                    regime_vec,
                    device=device,
                    dtype=dtype,
                    fm8_partition_id=v15_fm8_ids,
                    n_assets=n_assets,
                )
            )
            hrr_out = self.hrr_hopfield.retrieve(x0, regime_key=reg_key)
            x0 = x0 + hrr_out["retrieved"]
            ood_energy = hrr_out["ood_energy"]
        v15_diag: dict[str, object] | None = None
        if v15_active:
            x0, v15_diag = v15_coupling(x0, context=v15_context)  # type: ignore[operator]
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
            )

            x0 = apply_v15_optional_factor_bridge(
                x0,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=v15_fm8_ids,
                strict_fp32=True,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            x0 = attach_v15_strict_fp32_backward_guard(x0)
        h2_mem = x0

        # Stage 3: backbone core (`PCTRMRecursiveLoop` dense FFN) + DCA pre-TabM-head routing!
        # Route inside the final head call so `self.head` & `self.verifier` run EXACTLY once
        # per step (matching baseline compute & DeepLearningGeometryProbe `loop_steps` count).
        if self.recursive_core is None:
            raise RuntimeError("Invariant violation: self.recursive_core is None")
        dca_mod: _F1BackboneDCAAdapter = self.dca_adapter  # type: ignore[assignment]
        n_loops_rc = int(getattr(self.recursive_core, "max_loops", 1))
        call_count = 0
        routed_final: torch.Tensor | None = None
        if v15_fm8_ids is not None:
            from .model import _FM8BoundHeadProxy

            head_eff_f1: nn.Module = _FM8BoundHeadProxy(self.head, v15_fm8_ids)
        else:
            head_eff_f1 = self.head

        def _f1_routed_head(
            h_in: torch.Tensor, *, exposures: torch.Tensor | None = None
        ) -> dict[str, torch.Tensor]:
            nonlocal call_count, routed_final
            call_count += 1
            if call_count == n_loops_rc:
                h_routed = dca_mod.readout_grn([h0_enc, h1_skip, h2_mem, h_in])
                if not isinstance(h_routed, torch.Tensor):
                    raise RuntimeError("Invariant violation: h_routed must be a Tensor")
                routed_final = h_routed
                return head_eff_f1(h_routed, exposures=exposures)
            return head_eff_f1(h_in, exposures=exposures)

        loop_out = self.recursive_core(
            x0,
            ctx,
            head=_f1_routed_head,  # type: ignore[arg-type]
            verifier=self.verifier,
            exposures=exposures,
            ood_energy=ood_energy,
            horizon_mask=horizon_mask,
            placebo_context=placebo_ctx,
            enable_early_exit=enable_early_exit,
        )
        early_exit_eff = (
            (not self.training) if enable_early_exit is None else bool(enable_early_exit)
        )
        raw_fh = loop_out["final_hidden"]
        if not isinstance(raw_fh, torch.Tensor):
            raise RuntimeError("Invariant violation: raw_fh must be a Tensor")
        final_hidden = (
            routed_final
            if (routed_final is not None and (n_loops_rc == 1 or not early_exit_eff))
            else raw_fh
        )

        pred = loop_out["final_pred"]
        if not isinstance(pred, dict):
            raise RuntimeError("Invariant violation: pred must be a dict")
        step_outputs = list(loop_out["step_outputs"])  # type: ignore[arg-type]
        energy = loop_out["energy"]
        diag: dict[str, object] = dict(loop_out["diagnostics"])  # type: ignore[arg-type]

        if self.polar_alpha_head is not None:
            vol_det: torch.Tensor | None = None
            for v_key in ("realized_vol", "volatility", "hist_vol"):
                v_raw = batch.get(v_key)
                if isinstance(v_raw, torch.Tensor):
                    vol_det = v_raw.detach().to(device=device, dtype=dtype)
                    break

            def _apply_polar(p_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                if "alpha_cal_for_cal" in p_dict:
                    return p_dict
                v_step = vol_det
                if v_step is None:
                    v_cand = p_dict.get("rough_vol") or p_dict.get("vol_pred")
                    v_step = v_cand.detach() if isinstance(v_cand, torch.Tensor) else None
                p_out = self.polar_alpha_head(
                    p_dict["alpha"], vol=v_step, fm8_partition_ids=v15_fm8_ids
                )  # type: ignore[misc]
                p_new = dict(p_dict)
                p_new["alpha_raw"] = p_dict["alpha"]
                p_new["alpha_u"] = p_out["u"]
                p_new["alpha_cal"] = p_out["alpha_cal"]
                p_new["alpha_cal_for_cal"] = p_out["alpha_cal_for_cal"]
                p_new["alpha_cal_for_pplus"] = p_out["alpha_cal_for_pplus"]
                p_new["alpha"] = p_out["alpha_cal"]
                p_new["factor_return"] = torch.zeros_like(p_out["alpha_cal"])
                p_new["pred_return"] = p_out["alpha_cal"]
                return p_new

            step_outputs = [_apply_polar(s_p) for s_p in step_outputs]
            pred = step_outputs[-1]

        diag["holographic"] = {}
        diag["hypergraph"] = hg_diag
        diag["neuromod"] = mem_diag
        diag["ood_energy_mean"] = ood_energy.detach().mean()
        diag["agent_active_rate"] = torch.ones((), device=device, dtype=dtype)
        if set_fusion_diag:
            diag["set_modality_fusion"] = set_fusion_diag
        if v15_diag is not None:
            diag["v15_coupling"] = v15_diag

        st["last_x0"] = x0_pre_mem.detach()
        if self.training and self.neuromod_memory is not None:
            st["last_x0_grad"] = x0_pre_mem
        st["last_regime_vec"] = regime_vec.detach()
        st["last_expert_loads"] = diag.get("expert_loads", [])
        if asset_ids is not None:
            st["last_asset_ids"] = asset_ids.detach()
        st.setdefault("matured_steps", 0)
        st.setdefault("hrr_slots_used", 0)

        out: dict[str, object] = dict(
            pred_return=pred["pred_return"],
            alpha=pred["alpha"],
            factor_return=pred["factor_return"],
            quantiles=pred["quantiles"],
            tb_logits=pred["tb_logits"],
            tb_probs=pred["tb_probs"],
            turning_prob=pred["turning_prob"],
            log_vol=pred["log_vol"],
            vol_pred=pred["vol_pred"],
            epistemic_error=pred["epistemic_error"],
            final_hidden=final_hidden,
            loop_outputs=step_outputs,
            energy=energy,
            diagnostics=diag,
            agent_weights=None,
            state=st,
        )
        if self.polar_alpha_head is not None:
            for p_key in (
                "alpha_raw",
                "alpha_u",
                "alpha_cal",
                "alpha_cal_for_cal",
                "alpha_cal_for_pplus",
            ):
                out[p_key] = pred[p_key]
        return out

    model.forward_session = types.MethodType(_f1_dca_forward_session, model)

    def _detach() -> None:
        model.forward_session = orig_forward_session
        if hasattr(model, "dca_adapter"):
            delattr(model, "dca_adapter")

    return adapter, _detach


def _attach_dca_f2(
    model: nn.Module,
    *,
    mode: str,
    max_weight: float | None,
    use_triton: bool,
) -> tuple[nn.Module, Any]:
    from mars_titan.models.mmarrs.neuro_brain_sota import (
        StandaloneHolographicBrainModel,
        _blend_head_predictions,
        _lgn_dual_transform,
        _run_high_snr_moe_zero_sync,
        _run_holographic_3l_zero_sync,
        _run_hrr_lookup_zero_sync,
        _stable_calc_dtype,
    )

    if not isinstance(model, StandaloneHolographicBrainModel):
        raise TypeError(f"Expected StandaloneHolographicBrainModel for F2; got {type(model)}")

    d = int(model.config.hidden_dim)
    max_cycles = int(model.config.max_cycles)
    adapter = _F2HolographicDCAAdapter(
        d, max_cycles, mode=mode, max_weight=max_weight, use_triton=use_triton
    )
    ref_p = next(model.parameters())
    adapter = adapter.to(device=ref_p.device, dtype=ref_p.dtype)
    model.dca_adapter = adapter

    orig_forward_session = model.forward_session

    def _f2_dca_forward_session(
        self: StandaloneHolographicBrainModel,
        batch: dict[str, torch.Tensor],
        state: dict[str, object] | None = None,
        *,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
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
        v15_fm8_ids: torch.Tensor | None = None
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                extract_v15_fm8_partition_ids,
                with_v15_context_fm8,
            )

            assert_v15_strict_fp32_runtime(batch["prices"], v15_factors, module=self, batch=batch)
            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context, batch)
            if v15_active and v15_fm8_ids is not None:
                v15_context = with_v15_context_fm8(v15_context, v15_fm8_ids)
        elif isinstance(batch.get("fm8_partition_ids"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_ids"]
        elif isinstance(batch.get("fm8_partition_id"), torch.Tensor):
            v15_fm8_ids = batch["fm8_partition_id"]
        st: dict[str, object] = {} if state is None else dict(state)
        if v15_fm8_ids is not None:
            mod_tokens, mod_mask = self._encode_modalities(batch, fm8_partition_ids=v15_fm8_ids)
        else:
            mod_tokens, mod_mask = self._encode_modalities(batch)
        n_assets = mod_tokens.shape[0]
        device, dtype = mod_tokens.device, mod_tokens.dtype
        c = self.config

        phys_raw = batch.get("physics_v4")
        if phys_raw is None:
            phys_raw = torch.zeros((n_assets, c.physics_dim), device=device, dtype=dtype)
        phys_t = phys_raw.to(device=device, dtype=dtype)
        phys_in = (
            _lgn_dual_transform(phys_t, fm8_partition_ids=v15_fm8_ids)
            if c.use_lgn_dual_input
            else phys_t
        )
        phys_emb = self.enc_physics(phys_in)

        ctx = batch.get("high_snr_context")
        if ctx is None:
            ctx = torch.zeros((n_assets, c.context_dim), device=device, dtype=dtype)
        else:
            ctx = torch.nan_to_num(
                ctx.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0
            )

        regime_vec = batch.get("regime_vec")
        if regime_vec is None:
            regime_vec = ctx.mean(dim=0)
        else:
            regime_vec = torch.nan_to_num(
                regime_vec.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0
            )

        rmt_loadings = batch.get("rmt_loadings")
        exposures = batch.get("exposures")
        horizon_mask = batch.get("horizon_mask")
        asset_ids = batch.get("asset_ids")
        modality_age = batch.get("modality_age")

        # Stage 0: raw_embed (post HolographicBrain3L + LGN dual fusion)
        mod_tokens, holo_l2_ent = _run_holographic_3l_zero_sync(
            self.holographic_3l,
            mod_tokens,
            mod_mask,
            regime_vec=regime_vec,
            rmt_loadings=rmt_loadings,
        )
        mod_mask_bool = mod_mask > 0.5
        denom = mod_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mod_pooled = (
            torch.where(mod_mask_bool.unsqueeze(-1), mod_tokens, torch.zeros_like(mod_tokens)).sum(
                dim=1
            )
            / denom
        )
        x0 = self.fusion_norm(self.fusion_proj(torch.cat([mod_pooled, phys_emb], dim=-1)))
        h0_embed = x0

        # Stage 1: LGN / cortical nonlinear processing
        dend_diag: dict[str, torch.Tensor] = {}
        if self.dendritic is not None:
            x0, dend_diag = self.dendritic(x0, ctx)
        lat_diag: dict[str, torch.Tensor] = {}
        if self.lateral_inhibition is not None:
            x0, lat_diag = self.lateral_inhibition(x0, return_diagnostics=not self.training)
        if self.homeostatic_scaling is not None:
            prev_homeo = st.get("homeo_rate_ema")
            prev_homeo_t = prev_homeo if isinstance(prev_homeo, torch.Tensor) else None
            x0, next_homeo_ema = self.homeostatic_scaling(x0, prev_homeo_t)
            st["homeo_rate_ema"] = next_homeo_ema
        h1_cortical = x0

        # Stage 2: FHRR unitary memory + 3-factor plasticity + SWR replay
        ood_energy = torch.zeros(n_assets, device=device, dtype=dtype)
        if self.hrr_hopfield is not None:
            reg_key = self.regime_proj(
                _reduce_regime_vec_1d(
                    regime_vec,
                    device=device,
                    dtype=dtype,
                    fm8_partition_id=v15_fm8_ids,
                    n_assets=n_assets,
                )
            )
            retrieved, ood_energy = _run_hrr_lookup_zero_sync(
                self.hrr_hopfield,
                x0,
                regime_key=reg_key,
                use_unitary_fhrr=c.use_unitary_fhrr,
            )
            x0 = x0 + retrieved
        plast_diag: dict[str, torch.Tensor] = {}
        x_pre_plast = x0
        if self.three_factor_plasticity is not None:
            x0, plast_diag = self.three_factor_plasticity.read(x0, st.get("plasticity_state"))
        replay_diag: dict[str, torch.Tensor] = {}
        if self.replay_memory is not None:
            x0, replay_diag = self.replay_memory(x0)
        v15_diag_f2: dict[str, object] | None = None
        if v15_active:
            x0, v15_diag_f2 = v15_coupling.apply_f2_phase_coupling(x0, context=v15_context)  # type: ignore[union-attr]
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
            )

            x0 = apply_v15_optional_factor_bridge(
                x0,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=v15_fm8_ids,
                preserve_phase_norm=bool(c.use_unitary_fhrr),
                strict_fp32=True,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            x0 = attach_v15_strict_fp32_backward_guard(x0)
        h2_fhrr_mem = x0

        # Active Inference precision Pi
        ai_pi_diag: dict[str, torch.Tensor] = {}
        layer_pi_snap = (
            self.layer_precision.clone() if torch.is_grad_enabled() else self.layer_precision
        )
        if self.active_inference_pi is not None:
            err_var_snap = (
                self.pc_err_var_ema.clone() if torch.is_grad_enabled() else self.pc_err_var_ema
            )
            precision_pi, ai_pi_diag = self.active_inference_pi(
                mod_mask=mod_mask,
                ctx=ctx,
                ood_energy=ood_energy,
                pc_err_var_ema=err_var_snap,
                modality_age=modality_age,
            )
        else:
            precision_pi = layer_pi_snap

        # Stage 3..3+C-1: Active Inference PC cycles with pure DL DCA depth routing!
        dca_mod: _F2HolographicDCAAdapter = self.dca_adapter  # type: ignore[assignment]
        cached_pc = self.pc_cycle.compute_spectral_weights(update_buffers=False)
        if v15_fm8_ids is not None:
            from .model import _FM8BoundHeadProxy

            head_eff_f2: nn.Module = _FM8BoundHeadProxy(self.head, v15_fm8_ids)
        else:
            head_eff_f2 = self.head
        h = x0
        pred_cur = head_eff_f2(x0, exposures=exposures)
        best_energy = self._structural_energy(
            pred_cur,
            exposures=exposures,
            ood_energy=ood_energy,
            horizon_mask=horizon_mask,
            fm8_partition_ids=v15_fm8_ids,
        ).detach()

        placebo_bank: torch.Tensor | None = None
        placebo_filled: torch.Tensor | None = None
        placebo_ptr: torch.Tensor | None = None
        if self.moe_bridges is not None and c.moe_mode == "shuffled_context":
            raw_bank = st.get("placebo_ctx_bank")
            raw_filled = st.get("placebo_ctx_filled")
            raw_ptr = st.get("placebo_ctx_ptr")
            if (
                isinstance(raw_bank, torch.Tensor)
                and isinstance(raw_filled, torch.Tensor)
                and isinstance(raw_ptr, torch.Tensor)
            ):
                placebo_bank, placebo_filled, placebo_ptr = raw_bank, raw_filled, raw_ptr

        cycle_outputs: list[dict[str, torch.Tensor]] = []
        pc_errors: list[torch.Tensor] = []
        pc_sq_err_list: list[torch.Tensor] = []
        monotonic_accepts: list[torch.Tensor] = []
        energy_traj: list[torch.Tensor] = [best_energy.mean()]
        moe_entropies: list[torch.Tensor] = []
        moe_loads: list[torch.Tensor] = []

        calc_dtype = _stable_calc_dtype(dtype)
        pi_inv_det = 1.0 / precision_pi.detach().to(device=device, dtype=calc_dtype).clamp(
            0.25, 1.0
        )
        if pi_inv_det.ndim == 1:
            pi_inv_det = pi_inv_det.unsqueeze(0)

        depth_states: list[torch.Tensor] = [h0_embed, h1_cortical, h2_fhrr_mem]

        for cycle_idx in range(c.max_cycles):
            h_routed_in = dca_mod.cycle_grn(depth_states)
            if not isinstance(h_routed_in, torch.Tensor):
                raise RuntimeError("Invariant violation: h_routed_in must be a Tensor")
            h_in = h_routed_in
            if self.moe_bridges is not None:
                h_in, m_ent, m_loads = _run_high_snr_moe_zero_sync(
                    self.moe_bridges[cycle_idx],
                    h_in,
                    ctx,
                    placebo_ctx_bank=placebo_bank,
                    placebo_ctx_filled=placebo_filled,
                    placebo_ctx_ptr=placebo_ptr,
                )
                moe_entropies.append(m_ent)
                moe_loads.append(m_loads)

            h_cand, pc_err = self.pc_cycle(x0, h_in, precision_pi, cached_weights=cached_pc)
            pc_errors.append(pc_err.norm(dim=-1).mean())
            if self.active_inference_pi is not None:
                raw_err = pc_err.detach().to(dtype=calc_dtype) * pi_inv_det
                pc_sq_err_list.append(raw_err.pow(2).mean(dim=0))

            # Final cycle: full GRN-v3 depth readout before head() (exact init parity)
            if cycle_idx + 1 == c.max_cycles:
                h_cand_eval = dca_mod.readout_grn([*depth_states, h_cand])
                if not isinstance(h_cand_eval, torch.Tensor):
                    raise RuntimeError("Invariant violation: h_cand_eval must be a Tensor")
            else:
                h_cand_eval = h_cand

            pred_cand = head_eff_f2(h_cand_eval, exposures=exposures)
            e_cand = self._structural_energy(
                pred_cand,
                exposures=exposures,
                ood_energy=ood_energy,
                horizon_mask=horizon_mask,
                fm8_partition_ids=v15_fm8_ids,
            )
            worsened = F.relu(e_cand - best_energy)
            accept_k = torch.exp(-c.monotonic_penalty * worsened)
            best_energy = torch.minimum(best_energy, e_cand.detach())

            h_eff = accept_k.unsqueeze(-1) * h_cand_eval + (1.0 - accept_k.unsqueeze(-1)) * h
            pred_eff = _blend_head_predictions(pred_cand, pred_cur, accept_k)
            monotonic_accepts.append(accept_k)
            energy_traj.append(e_cand.mean())
            cycle_outputs.append(pred_eff)
            h = h_eff
            pred_cur = pred_eff
            depth_states.append(h_eff)

        if self.polar_alpha_head is not None:
            vol_det: torch.Tensor | None = None
            for v_key in ("realized_vol", "volatility", "hist_vol"):
                v_raw = batch.get(v_key)
                if isinstance(v_raw, torch.Tensor):
                    vol_det = v_raw.detach().to(device=device, dtype=dtype)
                    break
            polar_cycles: list[dict[str, torch.Tensor]] = []
            for cyc in cycle_outputs:
                v_step = vol_det
                if v_step is None:
                    v_cand = cyc.get("rough_vol") or cyc.get("vol_pred")
                    v_step = v_cand.detach() if isinstance(v_cand, torch.Tensor) else None
                p_out = self.polar_alpha_head(
                    cyc["alpha"], vol=v_step, fm8_partition_ids=v15_fm8_ids
                )
                cyc_new = dict(cyc)
                cyc_new["alpha_raw"] = cyc["alpha"]
                cyc_new["alpha_u"] = p_out["u"]
                cyc_new["alpha_cal"] = p_out["alpha_cal"]
                cyc_new["alpha_cal_for_cal"] = p_out["alpha_cal_for_cal"]
                cyc_new["alpha_cal_for_pplus"] = p_out["alpha_cal_for_pplus"]
                cyc_new["alpha"] = p_out["alpha_cal"]
                cyc_new["factor_return"] = torch.zeros_like(p_out["alpha_cal"])
                cyc_new["pred_return"] = p_out["alpha_cal"]
                polar_cycles.append(cyc_new)
            cycle_outputs = polar_cycles

        final_pred = cycle_outputs[-1]
        if pc_sq_err_list:
            st["last_pc_sq_err"] = torch.stack(pc_sq_err_list, dim=0).mean(dim=0).detach()

        if self.three_factor_plasticity is not None:
            st["plasticity_state"] = self.three_factor_plasticity.record_eligibility(
                x_pre_plast, h, st.get("plasticity_state"), asset_ids=asset_ids
            )
        st["last_x0"] = x0.detach()
        st["last_h"] = h.detach()
        st["last_ctx"] = ctx.detach()
        st["last_regime_vec"] = regime_vec.detach()
        if isinstance(asset_ids, torch.Tensor):
            st["last_asset_ids"] = asset_ids.detach()
        st["last_moe_loads"] = moe_loads
        st.setdefault("hrr_slots_used", torch.zeros((), device=device, dtype=dtype))
        st.setdefault("replay_slots_used", torch.zeros((), device=device, dtype=dtype))

        pi_diag_mean = ai_pi_diag.get(
            "pi_mean", layer_pi_snap.mean().to(device=device, dtype=dtype)
        )
        pi_diag_min = ai_pi_diag.get("pi_min", layer_pi_snap.min().to(device=device, dtype=dtype))
        pi_diag_max = ai_pi_diag.get("pi_max", layer_pi_snap.max().to(device=device, dtype=dtype))
        pi_diag_std = ai_pi_diag.get(
            "pi_std", layer_pi_snap.std(unbiased=False).to(device=device, dtype=dtype)
        )
        diagnostics: dict[str, object] = dict(
            family="holographic_brain",
            ablation=c.ablation,
            max_cycles=c.max_cycles,
            lipschitz_upper_bound=self.pc_cycle.lipschitz_upper_bound(),
            pc_error_norm=torch.stack(pc_errors).mean(),
            monotonic_accept_rate=torch.stack(monotonic_accepts, dim=0).mean(),
            monotonic_accepts_per_step=monotonic_accepts,
            structural_energy_trajectory=torch.stack(energy_traj),
            holo_l2_entropy=holo_l2_ent,
            ood_energy_mean=ood_energy.mean(),
            active_inference_pi_mean=pi_diag_mean,
            active_inference_pi_min=pi_diag_min,
            active_inference_pi_max=pi_diag_max,
            active_inference_pi_std=pi_diag_std,
            dendritic=dend_diag,
            lateral_inhibition=lat_diag,
            plasticity=plast_diag,
            replay=replay_diag,
            moe_router_entropy=(
                torch.stack(moe_entropies).mean()
                if moe_entropies
                else torch.zeros((), device=device, dtype=dtype)
            ),
            moe_expert_loads=moe_loads,
        )
        if v15_diag_f2 is not None:
            diagnostics["v15_coupling"] = v15_diag_f2
        out: dict[str, object] = dict(
            pred_return=final_pred["pred_return"],
            alpha=final_pred["alpha"],
            factor_return=final_pred["factor_return"],
            quantiles=final_pred["quantiles"],
            tb_logits=final_pred["tb_logits"],
            tb_probs=final_pred["tb_probs"],
            turn_logits=final_pred["turn_logits"],
            turning_prob=final_pred["turning_prob"],
            log_vol=final_pred["log_vol"],
            vol_pred=final_pred["vol_pred"],
            epistemic_error=final_pred["epistemic_error"],
            final_hidden=h,
            cycle_outputs=cycle_outputs,
            diagnostics=diagnostics,
            state=st,
        )
        if self.polar_alpha_head is not None:
            for p_key in (
                "alpha_raw",
                "alpha_u",
                "alpha_cal",
                "alpha_cal_for_cal",
                "alpha_cal_for_pplus",
            ):
                out[p_key] = final_pred[p_key]
        return out

    model.forward_session = types.MethodType(_f2_dca_forward_session, model)

    def _detach() -> None:
        model.forward_session = orig_forward_session
        if hasattr(model, "dca_adapter"):
            delattr(model, "dca_adapter")

    return adapter, _detach


def _attach_dca_f3(
    model: nn.Module,
    *,
    mode: str,
    use_mhc: bool,
    n_streams: int,
    sinkhorn_iters: int,
    alpha_post: float,
    max_weight: float | None,
    use_triton: bool,
) -> tuple[nn.Module, Any]:
    from mars_titan.models.mmarrs.mor_loom_pc import (
        CF_TRACE_DIM,
        LoopedCrossAssetTransformer,
        _blend_head_predictions,
        _mask_pred_dict_fm8,
        _prepare_cf_factor_cache_fm8,
        _select_head_predictions,
        _stable_calc_dtype,
        _standardize_factor_concat,
    )

    rc = getattr(model, "recursive_core", None)
    if not isinstance(rc, LoopedCrossAssetTransformer):
        raise TypeError(f"Expected LoopedCrossAssetTransformer on F3; got {type(rc)}")

    adapter = _F3LoopedDCAAdapter(
        rc.hidden_dim,
        rc.max_loops,
        mode=mode,
        use_mhc=use_mhc,
        n_streams=n_streams,
        sinkhorn_iters=sinkhorn_iters,
        alpha_post=alpha_post,
        max_weight=max_weight,
        use_triton=use_triton,
    )
    ref_p = next(rc.parameters())
    adapter = adapter.to(device=ref_p.device, dtype=ref_p.dtype)
    rc.dca_adapter = adapter

    saved_ci_grads: list[bool] = [p.requires_grad for p in rc.contractive_integrator.parameters()]
    if use_mhc:
        for p in rc.contractive_integrator.parameters():
            p.requires_grad_(False)

    orig_rc_forward = rc.forward

    def _f3_dca_forward(
        self: LoopedCrossAssetTransformer,
        x0: torch.Tensor,
        context: torch.Tensor,
        *,
        head: nn.Module,
        verifier: Any,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        conflict: torch.Tensor | None = None,
        w_opt: torch.Tensor | None = None,
        regime_vec: torch.Tensor | None = None,
        placebo_context: torch.Tensor | None = None,
        placebo_mode: bool | None = None,
        enable_early_exit: bool | None = None,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> dict[str, object]:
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
        from .cognitive_core import _check_optional_fp32

        if (v15_active or v15_bridge_active) or not (
            torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu")
        ):
            _check_optional_fp32(
                x0,
                context,
                exposures,
                rmt_loadings,
                ood_energy,
                horizon_mask,
                conflict,
                w_opt,
                regime_vec,
                placebo_context,
                v15_factors,
                v15_factor_mask,
            )
        else:
            for _ct in (
                x0,
                context,
                exposures,
                rmt_loadings,
                ood_energy,
                horizon_mask,
                conflict,
                w_opt,
                regime_vec,
                placebo_context,
                v15_factors,
                v15_factor_mask,
            ):
                if isinstance(_ct, torch.Tensor) and _ct.is_complex():
                    _check_optional_fp32(_ct)

        v15_diag_f3: dict[str, object] | None = None
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
                attach_v15_strict_fp32_backward_guard,
            )

            assert_v15_strict_fp32_runtime(
                x0,
                context,
                exposures,
                rmt_loadings,
                ood_energy,
                horizon_mask,
                conflict,
                w_opt,
                regime_vec,
                placebo_context,
                v15_factors,
                v15_factor_mask,
                module=self,
            )
            if v15_active:
                x0, v15_diag_f3 = v15_coupling(x0, context=v15_context, skip_moe=False)  # type: ignore[operator]
            if v15_bridge_active:
                from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                    apply_v15_optional_factor_bridge,
                )

                x0 = apply_v15_optional_factor_bridge(
                    x0,
                    v15_factor_bridge,
                    v15_factors,
                    factor_mask=v15_factor_mask,
                    fm8_partition_ids=getattr(v15_context, "fm8_partition_id", None),
                    strict_fp32=True,
                )
            x0 = attach_v15_strict_fp32_backward_guard(x0)
        dca_mod: _F3LoopedDCAAdapter = self.dca_adapter  # type: ignore[assignment]
        early_exit = (not self.training) if enable_early_exit is None else bool(enable_early_exit)
        eff_placebo = self.placebo_mode if placebo_mode is None else bool(placebo_mode)
        n_assets = x0.shape[0]
        device, dtype = x0.device, x0.dtype

        fm8_f3 = getattr(v15_context, "fm8_partition_id", None)
        eff_v_f3: torch.Tensor | None = None
        if fm8_f3 is not None:
            from mars_titan.models.mmarrs.granular_heads import _prepare_fm8_buckets

            _, eff_v_f3, _ = _prepare_fm8_buckets(fm8_f3, n_assets, device)
            if isinstance(head, nn.Module):
                from .model import _FM8BoundHeadProxy

                if not isinstance(head, _FM8BoundHeadProxy):
                    head = _FM8BoundHeadProxy(head, fm8_f3)
        ctx = torch.nan_to_num(
            context.to(device=device, dtype=dtype), nan=0.0, posinf=0.0, neginf=0.0
        )
        reg_vec = _reduce_regime_vec_1d(
            regime_vec if regime_vec is not None else ctx,
            device=device,
            dtype=dtype,
            fm8_partition_id=fm8_f3,
            n_assets=n_assets,
        )
        ood_cur = (
            torch.nan_to_num(
                ood_energy.detach().to(device=device, dtype=dtype).reshape(n_assets),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(0.0)
            if ood_energy is not None
            else torch.zeros(n_assets, device=device, dtype=dtype)
        )
        conflict_cur = (
            torch.nan_to_num(
                conflict.detach().to(device=device, dtype=dtype).reshape(n_assets),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp(0.0, 1.0)
            if conflict is not None
            else torch.zeros(n_assets, device=device, dtype=dtype)
        )
        if eff_v_f3 is not None:
            ev2_f3 = eff_v_f3.unsqueeze(-1)
            x0 = torch.where(ev2_f3, x0, torch.zeros_like(x0))
            ctx = torch.where(ev2_f3, ctx, torch.zeros_like(ctx))
            ood_cur = torch.where(eff_v_f3, ood_cur, torch.zeros_like(ood_cur))
            conflict_cur = torch.where(eff_v_f3, conflict_cur, torch.zeros_like(conflict_cur))

        cached_spec_w = (
            None
            if dca_mod.use_mhc
            else self.contractive_integrator.compute_spectral_weights(update_buffers=False)
        )
        hoisted_f_mat = (
            _standardize_factor_concat(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                n_assets=n_assets,
                device=device,
                dtype=dtype,
                fm8_partition_ids=fm8_f3,
            )
            if self.use_cross_asset_attn
            else None
        )
        cf_cache = (
            _prepare_cf_factor_cache_fm8(
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                fm8_partition_ids=fm8_f3,
                n_assets=n_assets,
                ridge=self.cf_sim.ridge,
                device=device,
                dtype=dtype,
            )
            if self.use_counterfactual
            else None
        )
        x0_inj_vec = torch.sigmoid(self.inj_gate.to(device=device, dtype=dtype)) * self.x0_inj(x0)
        if eff_v_f3 is not None:
            x0_inj_vec = torch.where(
                eff_v_f3.unsqueeze(-1), x0_inj_vec, torch.zeros_like(x0_inj_vec)
            )

        x_streams: torch.Tensor | None = None
        if dca_mod.use_mhc and dca_mod.mhc is not None:
            x_streams = dca_mod.mhc.expand(x0)
            z = dca_mod.mhc.collapse(x_streams)
        else:
            z = x0

        h_acc = torch.zeros_like(x0)
        remaining = torch.ones(n_assets, device=device, dtype=dtype)
        expected_steps = torch.zeros(n_assets, device=device, dtype=dtype)
        active_mask = (
            eff_v_f3.clone()
            if eff_v_f3 is not None
            else torch.ones(n_assets, device=device, dtype=torch.bool)
        )
        cum_halt = torch.zeros(n_assets, device=device, dtype=dtype)

        prev_diag4 = torch.zeros((n_assets, 4), device=device, dtype=dtype)
        prev_cf_trace = torch.zeros((n_assets, CF_TRACE_DIM), device=device, dtype=dtype)
        prev_err_fb = torch.zeros((n_assets, 8), device=device, dtype=dtype)

        # Cross-depth loop history [h^(0), h^(1), ..., h^(k-1)] for authentic 3-way Q/K/V DCA!
        loop_history: list[torch.Tensor] = [x0]

        step_outputs: list[dict[str, torch.Tensor]] = []
        energy_traj: list[torch.Tensor] = []
        router_diags: list[dict[str, object]] = []
        router_probs_list: list[torch.Tensor] = []
        landmark_ents: list[torch.Tensor] = []
        diff_lambdas: list[torch.Tensor] = []
        halt_probs_list: list[torch.Tensor] = []
        accept_list: list[torch.Tensor] = []
        mhc_row_errs: list[torch.Tensor] = []
        mhc_col_errs: list[torch.Tensor] = []

        best_risk: torch.Tensor | None = None
        best_pred: dict[str, torch.Tensor] | None = None
        best_energy: dict[str, torch.Tensor] | None = None
        best_z = z
        best_x = x_streams
        best_e_cf = torch.zeros(n_assets, device=device, dtype=dtype)
        best_p_flip = torch.zeros(n_assets, device=device, dtype=dtype)
        best_scen_dd = torch.zeros((n_assets, 5), device=device, dtype=dtype)
        e_cf_k0 = torch.zeros(n_assets, device=device, dtype=dtype)
        risk_k0_det = torch.zeros(n_assets, device=device, dtype=dtype)

        def _eval_step_block(
            u_in: torch.Tensor,
            *,
            k_idx: int,
            fb_v: torch.Tensor,
            fg: torch.Tensor,
            fb: torch.Tensor,
            se: torch.Tensor,
            pd4: torch.Tensor,
            replace_tip: bool,
            subtract_input: bool,
        ) -> torch.Tensor:
            _step_u_norms = getattr(self, "step_u_norms", None)
            eff_u_norm = (
                _step_u_norms[k_idx]
                if (_step_u_norms is not None and k_idx < len(_step_u_norms))
                else self.u_norm
            )

            def _prep(z_t: torch.Tensor) -> torch.Tensor:
                u = eff_u_norm(z_t + x0_inj_vec + fb_v)
                return u * (1.0 + fg.unsqueeze(0)) + fb.unsqueeze(0) + se.unsqueeze(0)

            if k_idx >= 1 and (k_idx - 1) < len(dca_mod.step_qkv_routers):
                qkv_r = dca_mod.step_qkv_routers[k_idx - 1]
                hist_in = [*loop_history[:-1], u_in] if replace_tip else loop_history
                z_q, z_k, z_v = qkv_r(hist_in)
                u_q, u_k, u_v = _prep(z_q), _prep(z_k), _prep(z_v)
            else:
                u_q = _prep(u_in)
                u_k = u_q
                u_v = u_q

            _step_xattns = getattr(self, "step_xasset_attns", None)
            eff_xattn = (
                _step_xattns[k_idx]
                if (_step_xattns is not None and k_idx < len(_step_xattns))
                else self.cross_asset_attn
            )
            if eff_xattn is not None:
                u_attn, attn_diag = _run_xasset_attn_qkv(
                    eff_xattn,
                    u_q,
                    u_k,
                    u_v,
                    factor_mat=hoisted_f_mat,
                    step_emb=se,
                    regime_vec=reg_vec,
                    fm8_partition_id=fm8_f3,
                )
                landmark_ents.append(attn_diag["landmark_attn_entropy"])
                if "diff_lambda_mean" in attn_diag:
                    diff_lambdas.append(attn_diag["diff_lambda_mean"])
            else:
                u_attn = u_q

            if self.use_moe and self.shared_moe is not None:
                ctx_route = torch.cat([ctx, pd4.detach()], dim=-1)
                step_r = self.step_routers[k_idx]
                _moe_kw: dict[str, object] = dict(
                    placebo_context=placebo_context,
                    router_override=step_r.router,
                    ctx_norm_override=step_r.ctx_norm,
                    balance_bias_override=step_r.balance_bias,
                )
                _step_moe_norms = getattr(self, "step_moe_in_norms", None)
                if (
                    _step_moe_norms is not None
                    and k_idx < len(_step_moe_norms)
                    and hasattr(self.shared_moe, "in_norm")
                ):
                    _moe_kw["in_norm_override"] = _step_moe_norms[k_idx]
                _step_moe_gates = getattr(self, "step_moe_mix_gates", None)
                if (
                    _step_moe_gates is not None
                    and k_idx < len(_step_moe_gates)
                    and hasattr(self.shared_moe, "mix_gate")
                ):
                    _moe_kw["mix_gate_override"] = _step_moe_gates[k_idx]
                h_moe, r_diag = self.shared_moe(u_attn, ctx_route, **_moe_kw)
                router_diags.append(r_diag)
                router_probs_list.append(r_diag["router_probs"].detach())  # type: ignore[union-attr]
            else:
                if self.shared_ffn is None:
                    raise RuntimeError("Invariant violation: self.shared_ffn is None")
                h_moe = u_attn + self.shared_ffn(u_attn)
            return (h_moe - u_in) if subtract_input else h_moe

        for k in range(self.max_loops):
            step_e_raw = self.step_embed.weight[k].to(device=device, dtype=dtype)
            step_e = self.step_emb_proj(step_e_raw)
            film_g, film_b = self.step_film(step_e_raw).chunk(2, dim=-1)

            if k == 0:
                fb_vec = torch.zeros_like(z)
            else:
                fb_in = torch.cat([prev_cf_trace, prev_err_fb], dim=-1)
                fb_vec = self.feedback_gate.to(device=device, dtype=dtype) * self.feedback_proj(
                    fb_in
                )

            if dca_mod.use_mhc and dca_mod.mhc is not None and x_streams is not None:
                mhc_fn = functools.partial(
                    _eval_step_block,
                    k_idx=k,
                    fb_v=fb_vec,
                    fg=film_g,
                    fb=film_b,
                    se=step_e,
                    pd4=prev_diag4,
                    replace_tip=True,
                    subtract_input=True,
                )
                x_cand, mhc_diag = dca_mod.mhc.step(x_streams, mhc_fn)
                mhc_row_errs.append(mhc_diag["h_res_row_err"])
                mhc_col_errs.append(mhc_diag["h_res_col_err"])
                z_cand = dca_mod.mhc.collapse(x_cand)
            else:
                h_moe = _eval_step_block(
                    z,
                    k_idx=k,
                    fb_v=fb_vec,
                    fg=film_g,
                    fb=film_b,
                    se=step_e,
                    pd4=prev_diag4,
                    replace_tip=False,
                    subtract_input=False,
                )
                z_cand = self.contractive_integrator(
                    x0, z, h_moe, fb_vec, cached_weights=cached_spec_w
                )
                x_cand = None

            if eff_v_f3 is not None:
                z_cand = torch.where(eff_v_f3.unsqueeze(-1), z_cand, torch.zeros_like(z_cand))
                if x_cand is not None:
                    x_cand = torch.where(
                        eff_v_f3.view(n_assets, 1, 1), x_cand, torch.zeros_like(x_cand)
                    )
            pred_cand = head(z_cand, exposures=exposures)
            if eff_v_f3 is not None:
                pred_cand = _mask_pred_dict_fm8(pred_cand, eff_v_f3, n_assets)
            (
                en_cand,
                e_cf_cand,
                cf_trace_cand,
                p_flip_cand,
                scen_dd_cand,
                _,
                risk_cand,
                diag4_cand,
            ) = self._measure_step(
                pred_cand,
                verifier=verifier,
                cf_sim=self.cf_sim,
                use_counterfactual=self.use_counterfactual,
                eff_placebo=eff_placebo,
                ctx=ctx,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
                ood_cur=ood_cur,
                horizon_mask=horizon_mask,
                conflict_cur=conflict_cur,
                w_opt=w_opt,
                cf_cache=cf_cache,
                fm8_partition_ids=fm8_f3,
            )

            if k == 0:
                e_cf_k0 = e_cf_cand
                risk_k0_det = risk_cand.detach()
                best_risk = risk_k0_det
                worsened = torch.zeros_like(risk_cand)
                accept_k = torch.ones(n_assets, device=device, dtype=dtype)
                x_eff = x_cand
                z_eff = z_cand
                pred_eff = pred_cand
                best_x = x_cand
                best_z = z_cand
                best_pred = pred_cand
                best_energy = en_cand
                best_e_cf = e_cf_cand
                best_p_flip = p_flip_cand
                best_scen_dd = scen_dd_cand
                eff_cf_trace = cf_trace_cand
                eff_diag4 = diag4_cand
                energy_traj.append(best_risk.mean())
            elif early_exit:
                if best_risk is None or best_pred is None or best_energy is None:
                    raise RuntimeError(
                        "Invariant violation: best_risk/best_pred/best_energy must be initialized"
                    )
                worsened = F.relu(risk_cand - best_risk)
                improved = risk_cand.detach() <= best_risk + 1e-6
                accept_bool = active_mask & improved
                accept_k = accept_bool.to(dtype=dtype)
                accept_list.append(accept_k)
                if x_cand is not None and best_x is not None:
                    best_x = torch.where(accept_bool.view(-1, 1, 1), x_cand, best_x)
                best_z = torch.where(accept_bool.unsqueeze(-1), z_cand, best_z)
                best_pred = _select_head_predictions(pred_cand, best_pred, accept_bool)
                per_asset_e = torch.where(
                    accept_bool, en_cand["per_asset"], best_energy["per_asset"]
                )
                any_acc = accept_bool.any()
                best_energy = dict(
                    total=per_asset_e.mean(),
                    per_asset=per_asset_e,
                    e_horizon=torch.where(any_acc, en_cand["e_horizon"], best_energy["e_horizon"]),
                    e_cdf_vol=torch.where(any_acc, en_cand["e_cdf_vol"], best_energy["e_cdf_vol"]),
                    e_cross_section=torch.where(
                        any_acc, en_cand["e_cross_section"], best_energy["e_cross_section"]
                    ),
                    e_ood=torch.where(any_acc, en_cand["e_ood"], best_energy["e_ood"]),
                )
                best_e_cf = torch.where(accept_bool, e_cf_cand, best_e_cf)
                best_p_flip = torch.where(accept_bool, p_flip_cand, best_p_flip)
                best_scen_dd = torch.where(accept_bool.unsqueeze(-1), scen_dd_cand, best_scen_dd)
                best_risk = torch.where(accept_bool, risk_cand.detach(), best_risk)
                x_eff = best_x
                z_eff = best_z
                pred_eff = best_pred
                eff_cf_trace = torch.where(accept_bool.unsqueeze(-1), cf_trace_cand, prev_cf_trace)
                eff_diag4 = torch.where(accept_bool.unsqueeze(-1), diag4_cand, prev_diag4)
                energy_traj.append(best_risk.mean())
            else:
                if best_risk is None or best_pred is None:
                    raise RuntimeError("Invariant violation: best_risk/best_pred must be set")
                worsened = F.relu(risk_cand - best_risk)
                accept_k = torch.exp(-self.monotonic_penalty * worsened)
                accept_list.append(accept_k)
                a1 = accept_k.unsqueeze(-1)
                if x_cand is not None and x_streams is not None and dca_mod.mhc is not None:
                    a2 = accept_k.view(-1, 1, 1)
                    x_eff = a2 * x_cand + (1.0 - a2) * x_streams
                    z_eff = dca_mod.mhc.collapse(x_eff)
                else:
                    x_eff = None
                    z_eff = a1 * z_cand + (1.0 - a1) * z
                pred_eff = _blend_head_predictions(pred_cand, best_pred, accept_k)
                if eff_v_f3 is not None:
                    z_eff = torch.where(eff_v_f3.unsqueeze(-1), z_eff, torch.zeros_like(z_eff))
                    if x_eff is not None:
                        x_eff = torch.where(
                            eff_v_f3.view(n_assets, 1, 1), x_eff, torch.zeros_like(x_eff)
                        )
                    pred_eff = _mask_pred_dict_fm8(pred_eff, eff_v_f3, n_assets)
                best_pred = pred_eff
                best_x = x_eff
                best_z = z_eff
                best_energy = en_cand
                best_e_cf = accept_k * e_cf_cand + (1.0 - accept_k) * best_e_cf
                best_p_flip = accept_k * p_flip_cand + (1.0 - accept_k) * best_p_flip
                best_scen_dd = a1 * scen_dd_cand + (1.0 - a1) * best_scen_dd
                eff_cf_trace = a1 * cf_trace_cand + (1.0 - a1) * prev_cf_trace
                eff_diag4 = a1 * diag4_cand + (1.0 - a1) * prev_diag4
                best_risk = torch.minimum(best_risk, risk_cand.detach())
                energy_traj.append(risk_cand.detach().mean())

            if k + 1 < self.max_loops:
                lambda_k = self.halt_gate(z_eff, ctx, step_e_raw, eff_diag4, risk_cand, worsened)
                p_k = remaining * lambda_k
                remaining = remaining * (1.0 - lambda_k)
            else:
                p_k = remaining
            if eff_v_f3 is not None:
                p_k = torch.where(eff_v_f3, p_k, torch.zeros_like(p_k))
                remaining = torch.where(eff_v_f3, remaining, torch.zeros_like(remaining))

            h_acc = h_acc + p_k.unsqueeze(-1) * z_eff
            expected_steps = expected_steps + float(k + 1) * p_k
            halt_probs_list.append(p_k)
            if early_exit:
                cum_halt = cum_halt + p_k.detach()
                active_mask = active_mask & (cum_halt < 0.95)

            step_outputs.append(pred_eff)
            prev_diag4 = eff_diag4
            prev_cf_trace = eff_cf_trace
            prev_err_fb = self._build_err_feedback(pred_eff, eff_diag4)
            x_streams = x_eff
            z = z_eff
            loop_history.append(z_eff)

        if best_pred is None or best_energy is None:
            raise RuntimeError("Invariant violation: best_pred/best_energy must be set")
        if early_exit or self.max_loops == 1:
            # Apply Readout GRN-v3 unconditionally to 100% of assets on [*history, best_z]
            # (zero silent early-exit asset bypass!). When readout is still exact identity at
            # step-0 (`final_hidden == best_z`), on-device `torch.where` preserves bit-exact
            # `0.00e+00` init parity with `best_pred` with zero host syncs.
            readout_states = [*loop_history[:-1], best_z]
            final_hidden = dca_mod.readout_grn(readout_states)
            if not isinstance(final_hidden, torch.Tensor):
                raise RuntimeError("Invariant violation: final_hidden must be a Tensor")
            if eff_v_f3 is not None:
                final_hidden = torch.where(
                    eff_v_f3.unsqueeze(-1), final_hidden, torch.zeros_like(final_hidden)
                )
            if dca_mod.mode == "std_res" or n_assets == 0:
                final_pred = (
                    _mask_pred_dict_fm8(best_pred, eff_v_f3, n_assets)
                    if eff_v_f3 is not None
                    else best_pred
                )
                final_energy = best_energy
            else:
                pred_routed = head(final_hidden, exposures=exposures)
                if eff_v_f3 is not None:
                    pred_routed = _mask_pred_dict_fm8(pred_routed, eff_v_f3, n_assets)
                ver_kw: dict[str, Any] = dict(
                    exposures=exposures,
                    ood_energy=ood_cur,
                    horizon_mask=horizon_mask,
                )
                if fm8_f3 is not None:
                    ver_kw["fm8_partition_ids"] = fm8_f3
                en_routed = verifier(pred_routed, **ver_kw)
                if eff_v_f3 is not None:
                    ro_changed_row = ((final_hidden - best_z).detach().abs() > 0.0).any(dim=-1)
                    ro_changed_any = (ro_changed_row & eff_v_f3).any()
                    final_pred = {
                        kp: (
                            torch.where(
                                ro_changed_row.view(n_assets, *([1] * (pred_routed[kp].ndim - 1))),
                                pred_routed[kp],
                                best_pred[kp],
                            )
                            if isinstance(pred_routed[kp], torch.Tensor)
                            and pred_routed[kp].ndim >= 1
                            and int(pred_routed[kp].shape[0]) == n_assets
                            else pred_routed[kp]
                        )
                        for kp in pred_routed
                    }
                    final_pred = _mask_pred_dict_fm8(final_pred, eff_v_f3, n_assets)
                    final_energy = {
                        ke: (
                            torch.where(
                                ro_changed_row & eff_v_f3
                                if en_routed[ke].ndim == 1
                                and int(en_routed[ke].shape[0]) == n_assets
                                else ro_changed_any,
                                en_routed[ke],
                                best_energy[ke],
                            )
                            if isinstance(en_routed[ke], torch.Tensor)
                            else en_routed[ke]
                        )
                        for ke in en_routed
                    }
                else:
                    ro_changed = ((final_hidden - best_z).detach().abs() > 0.0).any()
                    final_pred = {
                        kp: (
                            torch.where(ro_changed, pred_routed[kp], best_pred[kp])
                            if isinstance(pred_routed[kp], torch.Tensor)
                            else pred_routed[kp]
                        )
                        for kp in pred_routed
                    }
                    final_energy = {
                        ke: (
                            torch.where(ro_changed, en_routed[ke], best_energy[ke])
                            if isinstance(en_routed[ke], torch.Tensor)
                            else en_routed[ke]
                        )
                        for ke in en_routed
                    }
                step_outputs[-1] = final_pred
        else:
            # Final Readout GRN-v3 over [x0, z_0, ..., z_{K-2}, h_acc] (exact init parity!)
            readout_states = [*loop_history[:-1], h_acc]
            final_hidden = dca_mod.readout_grn(readout_states)
            if not isinstance(final_hidden, torch.Tensor):
                raise RuntimeError("Invariant violation: final_hidden must be a Tensor")
            if eff_v_f3 is not None:
                final_hidden = torch.where(
                    eff_v_f3.unsqueeze(-1), final_hidden, torch.zeros_like(final_hidden)
                )
            final_pred = head(final_hidden, exposures=exposures)
            if eff_v_f3 is not None:
                final_pred = _mask_pred_dict_fm8(final_pred, eff_v_f3, n_assets)
            step_outputs[-1] = final_pred
            ver_kw_tr: dict[str, Any] = dict(
                exposures=exposures,
                ood_energy=ood_cur,
                horizon_mask=horizon_mask,
            )
            if fm8_f3 is not None:
                ver_kw_tr["fm8_partition_ids"] = fm8_f3
            final_energy = verifier(final_pred, **ver_kw_tr)

        halting_dist = torch.stack(halt_probs_list, dim=-1)
        calc_dtype = _stable_calc_dtype(dtype)
        hd_c = halting_dist.to(dtype=calc_dtype)
        p_prior = torch.sigmoid(
            -1.5 * (risk_k0_det.to(dtype=calc_dtype) - self.halt_threshold)
        ).clamp(0.15, 0.80)
        prior_cols: list[torch.Tensor] = []
        rem_p = torch.ones(n_assets, device=device, dtype=calc_dtype)
        for k_idx in range(self.max_loops):
            if k_idx + 1 < self.max_loops:
                pk_p = rem_p * p_prior
                rem_p = rem_p * (1.0 - p_prior)
            else:
                pk_p = rem_p
            prior_cols.append(pk_p.clamp_min(1e-6))
        prior_dist = torch.stack(prior_cols, dim=-1)
        prior_dist = prior_dist / prior_dist.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        kl_per_row = (
            hd_c * (torch.log(hd_c.clamp_min(1e-8)) - torch.log(prior_dist.clamp_min(1e-8)))
        ).sum(dim=-1)
        cf_frag_per_row = F.relu(best_e_cf - e_cf_k0.detach())
        if eff_v_f3 is not None:
            vf_c = eff_v_f3.to(dtype=calc_dtype)
            vf_d = vf_c.sum().clamp_min(1.0)
            ponder_kl_loss = (
                (torch.where(eff_v_f3, kl_per_row, torch.zeros_like(kl_per_row)).sum() / vf_d)
                .clamp_min(0.0)
                .to(dtype=dtype)
            )
            cf_fragility_loss = (
                torch.where(
                    eff_v_f3,
                    cf_frag_per_row.to(dtype=calc_dtype),
                    torch.zeros_like(kl_per_row),
                ).sum()
                / vf_d
            ).to(dtype=dtype)
        else:
            ponder_kl_loss = kl_per_row.mean().clamp_min(0.0).to(dtype=dtype)
            cf_fragility_loss = cf_frag_per_row.mean().to(dtype=dtype)

        z0 = torch.zeros((), device=device, dtype=dtype)
        one0 = torch.ones((), device=device, dtype=dtype)
        if len(router_probs_list) >= 2:
            p0_c = router_probs_list[0].to(dtype=calc_dtype)
            js_terms = []
            for pk_r in router_probs_list[1:]:
                pk_c = pk_r.to(dtype=calc_dtype)
                m_c = (0.5 * (p0_c + pk_c)).clamp_min(1e-8)
                kl0 = (p0_c * (torch.log(p0_c.clamp_min(1e-8)) - torch.log(m_c))).sum(dim=-1)
                kl1 = (pk_c * (torch.log(pk_c.clamp_min(1e-8)) - torch.log(m_c))).sum(dim=-1)
                js_terms.append((0.5 * (kl0 + kl1)).mean())
            loop_step_router_js_div = torch.stack(js_terms).mean().to(dtype=dtype)
        else:
            loop_step_router_js_div = z0

        last_router = router_diags[-1] if router_diags else None
        diagnostics: dict[str, object] = dict(
            loop_k_used_mean=expected_steps.detach().mean().to(dtype=dtype),
            loop_halt_at_k1_pct=halting_dist[:, 0].detach().mean().to(dtype=dtype),
            cf_fragility_k0=e_cf_k0.detach().mean().to(dtype=dtype),
            cf_fragility_final=best_e_cf.detach().mean().to(dtype=dtype),
            cf_sign_flip_rate_final=best_p_flip.detach().mean().to(dtype=dtype),
            cf_worst_dd_final=best_scen_dd.detach().max(dim=-1).values.mean().to(dtype=dtype),
            loop_monotonic_accept_rate=(
                torch.stack(accept_list, dim=0).detach().mean().to(dtype=dtype)
                if accept_list
                else one0
            ),
            loop_step_router_js_div=loop_step_router_js_div,
            landmark_attn_entropy=(
                torch.stack(landmark_ents, dim=0).detach().mean().to(dtype=dtype)
                if landmark_ents
                else z0
            ),
            ponder_kl_loss=ponder_kl_loss,
            cf_fragility_loss=cf_fragility_loss,
            halting_distribution=halting_dist,
            expected_steps_per_asset=expected_steps,
            k_used=expected_steps.detach().mean().to(dtype=dtype),
            energy_trajectory=energy_traj,
            delta_energy_neg_rate=(
                torch.stack(accept_list, dim=0).detach().mean().to(dtype=dtype)
                if accept_list
                else one0
            ),
            max_spectral_norm=(
                one0 if dca_mod.use_mhc else self.contractive_integrator.lipschitz_upper_bound()
            ),
            router_entropy=last_router["router_entropy"] if last_router else z0,
            load_max_min_ratio=last_router["load_max_min_ratio"] if last_router else one0,
            expert_mean_corr=last_router["expert_mean_corr"] if last_router else z0,
            router_entropy_per_asset=(
                last_router["router_entropy_per_asset"]
                if last_router
                else torch.zeros(n_assets, device=device, dtype=dtype)
            ),
            expert_loads=[d["expert_loads"] for d in router_diags] if router_diags else [],
        )
        if diff_lambdas:
            diagnostics["diff_lambda_mean"] = torch.stack(diff_lambdas).mean().to(dtype=dtype)
        if mhc_row_errs:
            diagnostics["mhc_row_err_max"] = torch.stack(mhc_row_errs).max()
            diagnostics["mhc_col_err_max"] = torch.stack(mhc_col_errs).max()

        res_f3: dict[str, object] = dict(
            final_pred=final_pred,
            final_hidden=final_hidden,
            step_outputs=step_outputs,
            energy=final_energy,
            diagnostics=diagnostics,
            ponder_kl_loss=ponder_kl_loss,
            cf_fragility_loss=cf_fragility_loss,
        )
        if v15_diag_f3 is not None:
            res_f3["v15_coupling"] = v15_diag_f3
        return res_f3

    rc.forward = types.MethodType(_f3_dca_forward, rc)

    def _detach() -> None:
        rc.forward = orig_rc_forward
        for p, prev_rg in zip(rc.contractive_integrator.parameters(), saved_ci_grads, strict=True):
            p.requires_grad_(prev_rg)
        if hasattr(rc, "dca_adapter"):
            delattr(rc, "dca_adapter")

    return adapter, _detach


def _attach_dca_f4(
    model: nn.Module,
    *,
    mode: str,
    max_weight: float | None,
    use_triton: bool,
) -> tuple[nn.Module, Any]:
    from mars_titan.models.mmarrs.cognitive_core import (
        CTX_LIQ_PCT,
        CTX_VOL_PCT,
        CTX_WASS,
        TitansCognitiveCore,
        _blend_head_predictions,
        _check_optional_fp32,
        _stable_calc_dtype,
    )

    cog = getattr(model, "cognitive_core", None)
    if not isinstance(cog, TitansCognitiveCore):
        raise TypeError(f"Expected TitansCognitiveCore on F4; got {type(cog)}")

    adapter = _F4CognitiveDCAAdapter(
        cog.hidden_dim,
        cog.thinking_steps,
        has_tools=(cog.tool_mode != "no_tools"),
        mode=mode,
        max_weight=max_weight,
        use_triton=use_triton,
    )
    ref_p = next(cog.parameters())
    adapter = adapter.to(device=ref_p.device, dtype=ref_p.dtype)
    cog.dca_adapter = adapter

    orig_cog_forward = cog.forward

    def _f4_dca_forward(
        self: TitansCognitiveCore,
        x0: torch.Tensor | None,
        high_snr_context: torch.Tensor,
        *,
        mod_tokens: torch.Tensor | None = None,
        modality_mask: torch.Tensor | None = None,
        physics_emb: torch.Tensor | None = None,
        modality_age: torch.Tensor | None = None,
        prev_notes: torch.Tensor | None = None,
        state: dict[str, object] | None = None,
        pruned_context_ratio: torch.Tensor | None = None,
        exposures: torch.Tensor | None = None,
        rmt_loadings: torch.Tensor | None = None,
        hrr_memory: Any = None,
        hypergraph: Any = None,
        head: nn.Module | None = None,
        probe_targets: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        regime_key: torch.Tensor | None = None,
        sector_key: torch.Tensor | None = None,
        ood_energy: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        cf_placebo_mode: bool | None = None,
        enable_early_exit: bool = True,
        v15_coupling: object | None = None,
        v15_context: object | None = None,
        v15_factor_bridge: object | None = None,
        v15_factors: torch.Tensor | None = None,
        v15_factor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, object]]:
        _check_optional_fp32(
            x0,
            high_snr_context,
            mod_tokens,
            modality_mask,
            physics_emb,
            modality_age,
            prev_notes,
            state,
            pruned_context_ratio,
            exposures,
            rmt_loadings,
            probe_targets,
            w_prev,
            regime_key,
            sector_key,
            ood_energy,
            horizon_mask,
            v15_factors,
        )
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
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                assert_v15_strict_fp32_runtime,
            )

            ref_t = mod_tokens if mod_tokens is not None else x0
            assert_v15_strict_fp32_runtime(
                ref_t,
                high_snr_context,
                physics_emb,
                exposures,
                rmt_loadings,
                ood_energy,
                v15_factors,
                module=self,
            )
        dca_mod: _F4CognitiveDCAAdapter = self.dca_adapter  # type: ignore[assignment]
        salience_weights: torch.Tensor | None = None
        state_notes = (
            state.get("cognitive_notes")
            if (state is not None and isinstance(state.get("cognitive_notes"), torch.Tensor))
            else None
        )
        eff_prev_notes = prev_notes if prev_notes is not None else state_notes
        context_notes: torch.Tensor | None = eff_prev_notes

        if mod_tokens is not None:
            if self.context_engineer is None:
                raise ValueError(
                    "use_context_engineer=True es obligatorio al pasar `mod_tokens` directamente"
                )
            if modality_mask is None or physics_emb is None:
                raise ValueError(
                    "`modality_mask` y `physics_emb` son obligatorios junto con `mod_tokens`"
                )
            anchor_x, salience_weights, pruned_ratio, context_notes = self.context_engineer(
                mod_tokens,
                modality_mask,
                physics_emb,
                high_snr_context,
                modality_age=modality_age,
                prev_notes=eff_prev_notes,
            )
        else:
            if x0 is None:
                raise ValueError("Debe suministrarse `x0` o `mod_tokens`")
            anchor_x = x0
            pruned_ratio = (
                pruned_context_ratio.to(device=anchor_x.device, dtype=anchor_x.dtype)
                if pruned_context_ratio is not None
                else torch.zeros((), device=anchor_x.device, dtype=anchor_x.dtype)
            )
            if self.is_v2:
                context_notes = self._init_standalone_scratchpad(
                    eff_prev_notes, device=anchor_x.device, dtype=anchor_x.dtype
                )

        n_assets = anchor_x.shape[0]
        device, dtype = anchor_x.device, anchor_x.dtype
        calc_dtype = _stable_calc_dtype(dtype)
        v15_diag: dict[str, object] | None = None
        v15_fm8_ids: torch.Tensor | None = None
        if v15_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                extract_v15_fm8_partition_ids,
            )

            v15_fm8_ids = extract_v15_fm8_partition_ids(v15_context)
            anchor_x, v15_diag = v15_coupling(anchor_x, context=v15_context)  # type: ignore[operator]
        if v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                apply_v15_optional_factor_bridge,
                extract_v15_fm8_partition_ids,
            )

            anchor_x = apply_v15_optional_factor_bridge(
                anchor_x,
                v15_factor_bridge,
                v15_factors,
                factor_mask=v15_factor_mask,
                fm8_partition_ids=(
                    v15_fm8_ids
                    if v15_fm8_ids is not None
                    else extract_v15_fm8_partition_ids(v15_context)
                ),
                preserve_phase_norm=False,
                strict_fp32=True,
            )
        if v15_active or v15_bridge_active:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                attach_v15_strict_fp32_backward_guard,
            )

            anchor_x = attach_v15_strict_fp32_backward_guard(anchor_x)
        ctx = high_snr_context.to(device=device, dtype=dtype)
        cached_weights = self.core_cell.compute_spectral_weights(update_buffers=False)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.hidden_dim))

        factor_cache = (
            self.toolbox.prepare_factor_cache(
                n_assets=n_assets,
                device=device,
                dtype=dtype,
                exposures=exposures,
                rmt_loadings=rmt_loadings,
            )
            if self.tool_mode != "no_tools"
            else None
        )
        mod_cache = (
            self.toolbox.prepare_modality_cache(
                mod_tokens, modality_mask, modality_age=modality_age
            )
            if (
                self.is_v2
                and self.tool_mode != "no_tools"
                and mod_tokens is not None
                and modality_mask is not None
            )
            else None
        )

        h = anchor_x
        h_acc = torch.zeros_like(anchor_x)
        tool_bank_fused = torch.zeros_like(anchor_x)
        prev_tool_msg = torch.zeros_like(anchor_x)
        remaining = torch.ones(n_assets, device=device, dtype=dtype)
        cum_halt = torch.zeros(n_assets, device=device, dtype=dtype)
        expected_steps = torch.zeros(n_assets, device=device, dtype=dtype)
        best_energy: torch.Tensor | None = None

        pred_cur: dict[str, torch.Tensor] | None = None
        if self.tool_mode != "no_tools":
            pred_cur = (
                head(h, exposures=exposures)
                if head is not None
                else self.toolbox.estimate_hypothesis(h)
            )

        notes_cur: torch.Tensor | None = context_notes
        prev_diag = torch.zeros((n_assets, 8), device=device, dtype=dtype)
        rho_0: torch.Tensor | None = None
        cf_sign_flip_k0 = torch.zeros((), device=device, dtype=dtype)
        p_flip_acc = torch.zeros(n_assets, device=device, dtype=dtype)
        p_flip_cur = torch.zeros(n_assets, device=device, dtype=dtype)

        step_hiddens: list[torch.Tensor] = []
        step_predictions: list[dict[str, torch.Tensor]] = []
        step_tool_weights: list[torch.Tensor] = []
        step_entropies: list[torch.Tensor] = []
        halt_probs_per_step: list[torch.Tensor] = []
        monotonic_accepts: list[torch.Tensor] = []
        decor_steps: list[torch.Tensor] = []
        corr_max_steps: list[torch.Tensor] = []
        corr_mean_steps: list[torch.Tensor] = []
        conflict_steps: list[torch.Tensor] = []
        novelty_steps: list[torch.Tensor] = []
        last_tool_aux: dict[str, torch.Tensor] = {}

        off_eye_t = 1.0 - torch.eye(self.n_tools, device=device, dtype=calc_dtype)
        n_off_t = float(max(self.n_tools * (self.n_tools - 1), 1))

        for step_idx in range(self.thinking_steps):
            # Inter-step DCA routing over [obs_embed, prev_tool_msg, reasoning_residual]
            if step_idx >= 1 and dca_mod.inter_step_grn is not None:
                if dca_mod.has_tools:
                    step_stack = [anchor_x, prev_tool_msg, h - anchor_x - prev_tool_msg]
                else:
                    step_stack = [anchor_x, h - anchor_x]
                h_step_in = dca_mod.inter_step_grn(step_stack, tip_anchor=h)
                if not isinstance(h_step_in, torch.Tensor):
                    raise RuntimeError("Invariant violation: h_step_in must be a Tensor")
            else:
                h_step_in = h

            tool_weights, router_ent = self.tool_router(
                ctx,
                step_idx,
                h_state=h_step_in if self.is_v2 else None,
                prev_diagnostics=prev_diag if self.is_v2 else None,
            )
            step_tool_weights.append(tool_weights)
            step_entropies.append(router_ent)

            if self.tool_mode == "no_tools":
                tool_msg = torch.zeros_like(h_step_in)
                if rho_0 is None:
                    vol_p = (
                        ctx[:, CTX_VOL_PCT].to(dtype=calc_dtype).clamp(0.0, 1.0)
                        if ctx.shape[-1] > CTX_VOL_PCT
                        else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                    )
                    ill_p = (
                        1.0 - ctx[:, CTX_LIQ_PCT].to(dtype=calc_dtype).clamp(0.0, 1.0)
                        if ctx.shape[-1] > CTX_LIQ_PCT
                        else torch.full((n_assets,), 0.5, device=device, dtype=calc_dtype)
                    )
                    wass_p = (
                        torch.sigmoid(ctx[:, CTX_WASS].to(dtype=calc_dtype) - 1.0)
                        if ctx.shape[-1] > CTX_WASS
                        else torch.zeros(n_assets, device=device, dtype=calc_dtype)
                    )
                    ood_p = (
                        torch.log1p(
                            ood_energy.detach().to(device=device, dtype=calc_dtype).clamp_min(0.0)
                        )
                        if ood_energy is not None
                        else torch.zeros(n_assets, device=device, dtype=calc_dtype)
                    )
                    rho_0 = torch.sigmoid(2.0 * (vol_p + ill_p + wass_p + 0.5 * ood_p - 1.5))
                rho_k = rho_0
            else:
                tool_outputs, last_tool_aux = self.toolbox(
                    h_step_in,
                    exposures=exposures,
                    rmt_loadings=rmt_loadings,
                    hrr_memory=hrr_memory,
                    hypergraph=hypergraph,
                    pred_k=pred_cur,
                    w_prev=w_prev,
                    regime_key=regime_key,
                    sector_key=sector_key,
                    ood_energy=ood_energy,
                    factor_cache=factor_cache,
                    horizon_mask=horizon_mask,
                    high_snr_context=ctx,
                    mod_cache=mod_cache,
                    cognitive_notes=notes_cur,
                    cf_placebo_mode=cf_placebo_mode,
                )
                tool_msg = torch.einsum("nt,ntd->nd", tool_weights, tool_outputs)
                if self.is_v2 and "next_cognitive_notes" in last_tool_aux:
                    notes_cur = last_tool_aux["next_cognitive_notes"]

                u_flat = tool_outputs.to(dtype=calc_dtype).transpose(0, 1).reshape(self.n_tools, -1)
                u_norm = F.normalize(u_flat, dim=-1, eps=1e-6)
                gram_u = (u_norm @ u_norm.T).abs()
                gram_off = gram_u * off_eye_t
                corr_max_steps.append(gram_off.max())
                corr_mean_steps.append(gram_off.sum() / n_off_t)
                decor_steps.append(
                    (F.relu(gram_off - self.tool_decor_margin).pow(2) * off_eye_t).sum() / n_off_t
                )

                if self.is_v2:
                    e_cf_k = last_tool_aux["e_cf"]
                    conf_k = last_tool_aux["conflict_score"]
                    p_flip_cur = last_tool_aux["p_flip"]
                    if step_idx == 0:
                        cf_sign_flip_k0 = p_flip_cur.mean()
                    conflict_steps.append(conf_k.mean())
                    novelty_steps.append(last_tool_aux["scratchpad_novelty_mean"])
                    rho_k = self._compute_difficulty_index(
                        e_struct=last_tool_aux["structural_energy"],
                        e_cf=e_cf_k,
                        conflict=conf_k,
                        sigma_epist=last_tool_aux["epistemic_uncertainty"],
                        vol0=last_tool_aux["hypothesis"]["vol_pred"][:, 0],
                        calc_dtype=calc_dtype,
                    )
                    if rho_0 is None:
                        rho_0 = rho_k
                else:
                    rho_k = self._compute_difficulty_index(
                        e_struct=last_tool_aux["structural_energy"],
                        e_cf=torch.zeros(n_assets, device=device, dtype=dtype),
                        conflict=torch.zeros(n_assets, device=device, dtype=dtype),
                        sigma_epist=last_tool_aux["epistemic_uncertainty"],
                        vol0=last_tool_aux["hypothesis"]["vol_pred"][:, 0],
                        calc_dtype=calc_dtype,
                    )
                    if rho_0 is None:
                        rho_0 = rho_k

            h_cand = self.core_cell(anchor_x, h_step_in, tool_msg, cached_weights=cached_weights)
            delta_norm = (h_cand - h_step_in).norm(dim=-1) * inv_sqrt_d

            if self.tool_mode == "no_tools":
                e_cand = delta_norm
                if best_energy is None:
                    best_energy = e_cand.detach()
                    worsened = torch.zeros_like(e_cand)
                    accept_k = torch.ones_like(e_cand)
                else:
                    worsened = F.relu(e_cand - best_energy)
                    accept_k = torch.exp(-self.monotonic_penalty * worsened)
                    best_energy = torch.minimum(best_energy, e_cand.detach())
                if (not self.training) and enable_early_exit and step_idx > 0:
                    frozen = cum_halt > 0.95
                    accept_k = torch.where(frozen, torch.zeros_like(accept_k), accept_k)
                if head is not None:
                    step_predictions.append(head(h_cand, exposures=exposures))
            else:
                if best_energy is None:
                    e_init = last_tool_aux["structural_energy"]
                    if self.is_v2:
                        e_init = e_init + 0.5 * last_tool_aux["e_cf"]
                    best_energy = e_init.detach()
                pred_cand = (
                    head(h_cand, exposures=exposures)
                    if head is not None
                    else self.toolbox.estimate_hypothesis(h_cand)
                )
                _, e_struct_cand = self.toolbox.verify_structure(
                    pred_cand,
                    exposures=exposures,
                    ood_energy=last_tool_aux.get("ood_energy"),
                    factor_cache=factor_cache,
                    horizon_mask=horizon_mask,
                )
                if self.is_v2 and self.toolbox.cf_sim is not None:
                    cf_cand = self.toolbox.cf_sim(
                        pred_cand["alpha"][:, 0],
                        pred_cand["vol_pred"][:, 0],
                        high_snr_context=ctx,
                        exposures=exposures,
                        rmt_loadings=rmt_loadings,
                        w_opt=last_tool_aux.get("portfolio_weights"),
                        quantiles=pred_cand.get("quantiles"),
                        conflict=last_tool_aux.get("conflict_score"),
                        factor_cache=factor_cache,
                        placebo_mode=cf_placebo_mode,
                    )
                    e_cand = e_struct_cand + 0.5 * cf_cand["e_cf"]
                    p_flip_cand = cf_cand["p_flip"]
                else:
                    e_cand = e_struct_cand
                    p_flip_cand = p_flip_cur

                worsened = F.relu(e_cand - best_energy)
                accept_k = torch.exp(-self.monotonic_penalty * worsened)
                best_energy = torch.minimum(best_energy, e_cand.detach())
                if (not self.training) and enable_early_exit and step_idx > 0:
                    frozen = cum_halt > 0.95
                    accept_k = torch.where(frozen, torch.zeros_like(accept_k), accept_k)

                if pred_cur is None:
                    raise RuntimeError("Invariant violation: pred_cur is None")
                pred_eff = _blend_head_predictions(pred_cand, pred_cur, accept_k)
                step_predictions.append(pred_eff)
                pred_cur = pred_eff
                p_flip_eff = accept_k * p_flip_cand + (1.0 - accept_k) * p_flip_cur

                if self.is_v2:
                    vol_ref = pred_eff["vol_pred"][:, 0].detach().clamp_min(1e-4)
                    ep_ratio = (last_tool_aux["epistemic_uncertainty"] / vol_ref).clamp_min(0.0)
                    prev_diag = torch.stack(
                        [
                            torch.log1p(e_struct_cand.clamp_min(0.0)),
                            torch.log1p((e_cand - e_struct_cand).clamp_min(0.0) * 2.0),
                            p_flip_eff.clamp(0.0, 1.0),
                            last_tool_aux["conflict_score"].clamp(0.0, 1.0),
                            last_tool_aux["hyp_contradiction"].clamp(0.0, 1.0),
                            torch.log1p(ep_ratio),
                            torch.log1p(last_tool_aux["outlier_mag"].clamp_min(0.0)),
                            torch.log1p(delta_norm.clamp_min(0.0)),
                        ],
                        dim=-1,
                    )

            h_eff = accept_k.unsqueeze(-1) * h_cand + (1.0 - accept_k.unsqueeze(-1)) * h_step_in
            monotonic_accepts.append(accept_k)

            step_e = self.tool_router.get_step_embedding(step_idx, dtype=dtype)
            lambda_k = self.halt_gate(
                h_eff,
                delta_norm,
                e_cand,
                worsened,
                ctx,
                step_e,
                difficulty=rho_k if self.is_v2 else None,
            )
            if step_idx + 1 < self.thinking_steps:
                p_k = remaining * lambda_k
                remaining = remaining * (1.0 - lambda_k)
            else:
                p_k = remaining
            cum_halt = cum_halt + p_k

            h_acc = h_acc + p_k.unsqueeze(-1) * h_eff
            tool_bank_fused = tool_bank_fused + p_k.unsqueeze(-1) * tool_msg
            prev_tool_msg = tool_msg
            expected_steps = expected_steps + float(step_idx + 1) * p_k
            if self.is_v2 and self.tool_mode != "no_tools":
                p_flip_acc = p_flip_acc + p_k * p_flip_eff
            halt_probs_per_step.append(p_k)
            step_hiddens.append(h_eff)
            h = h_eff

        # Readout DCA over exact telescoping basis:
        # [obs_embed, tool_bank_fused, step_0 - obs - tool, step_1 - step_0, ..., h_acc - prev]
        # Sum of all slots == h_acc identically at init!
        readout_deltas: list[torch.Tensor] = [anchor_x]
        if dca_mod.has_tools:
            readout_deltas.append(tool_bank_fused)
            if self.thinking_steps == 1:
                readout_deltas.append(h_acc - anchor_x - tool_bank_fused)
            else:
                readout_deltas.append(step_hiddens[0] - anchor_x - tool_bank_fused)
                for s_i in range(1, self.thinking_steps - 1):
                    readout_deltas.append(step_hiddens[s_i] - step_hiddens[s_i - 1])
                readout_deltas.append(h_acc - step_hiddens[-2])
        else:
            if self.thinking_steps == 1:
                readout_deltas.append(h_acc - anchor_x)
            else:
                readout_deltas.append(step_hiddens[0] - anchor_x)
                for s_i in range(1, self.thinking_steps - 1):
                    readout_deltas.append(step_hiddens[s_i] - step_hiddens[s_i - 1])
                readout_deltas.append(h_acc - step_hiddens[-2])

        h_acc_routed = dca_mod.readout_grn(readout_deltas, tip_anchor=h_acc)
        if not isinstance(h_acc_routed, torch.Tensor):
            raise RuntimeError("Invariant violation: h_acc_routed must be a Tensor")

        halting_dist = torch.stack(halt_probs_per_step, dim=-1)
        hd_c = halting_dist.to(dtype=calc_dtype)
        if rho_0 is None:
            raise RuntimeError("Invariant violation: rho_0 is None")

        if self.is_v2:
            lam_prior = (0.80 - 0.65 * rho_0.detach()).clamp(0.15, 0.80)
            prior_cols: list[torch.Tensor] = []
            rem_pr = torch.ones(n_assets, device=device, dtype=calc_dtype)
            for sk in range(self.thinking_steps):
                if sk + 1 < self.thinking_steps:
                    pk_pr = rem_pr * lam_prior
                    rem_pr = rem_pr * (1.0 - lam_prior)
                else:
                    pk_pr = rem_pr
                prior_cols.append(pk_pr.clamp_min(1e-6))
            prior_c = torch.stack(prior_cols, dim=-1)
            prior_c = prior_c / prior_c.sum(dim=-1, keepdim=True)
        else:
            prior_c = self.halt_prior.to(device=device, dtype=calc_dtype).unsqueeze(0)

        ponder_kl = (
            (hd_c * (torch.log(hd_c.clamp_min(1e-8)) - torch.log(prior_c.clamp_min(1e-8))))
            .sum(dim=-1)
            .mean()
            .clamp_min(0.0)
            .to(dtype=dtype)
        )
        weighted_ponder_loss = ponder_kl * self.ponder_weight

        if probe_targets is not None and head is None and step_predictions:
            probe_aux_loss = self.compute_probe_aux_loss(step_predictions, probe_targets)
        else:
            probe_aux_loss = torch.zeros((), device=device, dtype=dtype)

        next_state: dict[str, object] = {} if state is None else dict(state)
        if notes_cur is not None:
            next_state["cognitive_notes"] = notes_cur.detach()

        stacked_weights = torch.stack(step_tool_weights, dim=0)
        tool_weights_by_step = stacked_weights.mean(dim=1)
        tool_usage_distribution = stacked_weights.mean(dim=(0, 1))
        tool_entropy_per_asset = torch.stack(step_entropies, dim=0).mean(dim=0)
        tool_entropy = tool_entropy_per_asset.mean()
        monotonic_accept_rate = torch.stack(monotonic_accepts, dim=0).mean()

        if self.tool_mode in ("soft", "sparsemax"):
            p_bar = tool_usage_distribution.to(dtype=calc_dtype)
            h_bar = -(p_bar * torch.log(p_bar.clamp_min(1e-8))).sum()
            ent_floor = F.relu(0.55 * math.log(float(self.n_tools)) - h_bar)
            cv_sq = (p_bar - (1.0 / float(self.n_tools))).pow(2).mean() * float(
                self.n_tools * self.n_tools
            )
            tool_balance_loss = (ent_floor + 0.5 * cv_sq).to(dtype=dtype)
        else:
            tool_balance_loss = torch.zeros((), device=device, dtype=dtype)

        if decor_steps:
            tool_decor_loss = torch.stack(decor_steps).mean().to(dtype=dtype)
            tool_corr_max = torch.stack(corr_max_steps).max().to(dtype=dtype)
            tool_corr_mean = torch.stack(corr_mean_steps).mean().to(dtype=dtype)
        else:
            tool_decor_loss = torch.zeros((), device=device, dtype=dtype)
            tool_corr_max = torch.zeros((), device=device, dtype=dtype)
            tool_corr_mean = torch.zeros((), device=device, dtype=dtype)

        tool_aux_loss = (
            self.tool_balance_weight * tool_balance_loss + self.tool_decor_weight * tool_decor_loss
            if self.tool_mode != "no_tools"
            else torch.zeros((), device=device, dtype=dtype)
        )

        if self.tool_mode == "no_tools":
            tool_load_max_min_ratio = torch.ones((), device=device, dtype=dtype)
            tool_active_count = torch.zeros((), device=device, dtype=dtype)
        else:
            p_bar_det = tool_usage_distribution.detach().to(dtype=calc_dtype)
            tool_load_max_min_ratio = (p_bar_det.max() / p_bar_det.min().clamp_min(1e-6)).to(
                dtype=dtype
            )
            tool_active_count = (
                (stacked_weights > 0.05).to(dtype=calc_dtype).sum(dim=-1).mean().to(dtype=dtype)
            )

        rho_sorted = torch.sort(rho_0.detach()).values
        q25_thr = rho_sorted[(n_assets - 1) // 4]
        q75_thr = rho_sorted[((n_assets - 1) * 3) // 4]
        easy_m = (rho_0.detach() <= q25_thr).to(dtype=calc_dtype)
        hard_m = (rho_0.detach() >= q75_thr).to(dtype=calc_dtype)
        es_c = expected_steps.to(dtype=calc_dtype)
        expected_steps_easy_q25 = ((es_c * easy_m).sum() / easy_m.sum().clamp_min(1.0)).to(
            dtype=dtype
        )
        expected_steps_hard_q75 = ((es_c * hard_m).sum() / hard_m.sum().clamp_min(1.0)).to(
            dtype=dtype
        )
        expected_steps_mean = expected_steps.mean()

        cf_sign_flip_final = (
            p_flip_acc.mean()
            if (self.is_v2 and self.tool_mode != "no_tools")
            else torch.zeros((), device=device, dtype=dtype)
        )
        conflict_mean = (
            torch.stack(conflict_steps).mean().to(dtype=dtype)
            if conflict_steps
            else torch.zeros((), device=device, dtype=dtype)
        )
        scratchpad_novelty_mean = (
            torch.stack(novelty_steps).mean().to(dtype=dtype)
            if novelty_steps
            else torch.zeros((), device=device, dtype=dtype)
        )

        diagnostics: dict[str, object] = dict(
            toolbox_version=self.toolbox_version,
            tool_names=self.tool_names,
            tool_mode=self.tool_mode,
            thinking_steps=self.thinking_steps,
            tool_usage_distribution=tool_usage_distribution,
            tool_weights_mean=tool_usage_distribution,
            tool_weights_by_step=tool_weights_by_step,
            tool_weights_per_step=step_tool_weights,
            tool_load_max_min_ratio=tool_load_max_min_ratio,
            tool_active_count=tool_active_count,
            tool_corr_max=tool_corr_max,
            tool_corr_mean=tool_corr_mean,
            tool_entropy=tool_entropy,
            tool_entropy_per_asset=tool_entropy_per_asset,
            tool_balance_loss=tool_balance_loss,
            tool_decor_loss=tool_decor_loss,
            tool_aux_loss=tool_aux_loss,
            router_temperature=self.tool_router.current_temperature().to(dtype=dtype),
            pruned_context_ratio=pruned_ratio,
            lipschitz_upper_bound=self.core_cell.lipschitz_upper_bound(),
            halting_distribution=halting_dist,
            expected_thinking_steps=expected_steps_mean,
            expected_steps_mean=expected_steps_mean,
            expected_steps_easy_q25=expected_steps_easy_q25,
            expected_steps_hard_q75=expected_steps_hard_q75,
            expected_steps_per_asset=expected_steps,
            difficulty_index=rho_0.to(dtype=dtype),
            cf_sign_flip_k0=cf_sign_flip_k0,
            cf_sign_flip_final=cf_sign_flip_final,
            conflict_mean=conflict_mean,
            scratchpad_novelty_mean=scratchpad_novelty_mean,
            ponder_kl_loss=ponder_kl,
            weighted_ponder_loss=weighted_ponder_loss,
            ponder_weight=self.ponder_weight,
            probe_aux_loss=probe_aux_loss,
            step_predictions=step_predictions,
            monotonic_accept_rate=monotonic_accept_rate,
            monotonic_accepts_per_step=monotonic_accepts,
            salience_weights=salience_weights,
            context_notes=notes_cur,
            state=next_state,
            last_tool_aux=last_tool_aux,
        )
        if v15_diag is not None:
            diagnostics["v15_coupling"] = v15_diag
        return h_acc_routed, step_hiddens, diagnostics

    cog.forward = types.MethodType(_f4_dca_forward, cog)

    def _detach() -> None:
        cog.forward = orig_cog_forward
        if hasattr(cog, "dca_adapter"):
            delattr(cog, "dca_adapter")

    return adapter, _detach


def attach_dca_to_model(
    model: nn.Module,
    family: str,
    *,
    mode: str = "grn_v3_dynamic",
    use_mhc: bool = False,
    n_streams: int = 4,
    sinkhorn_iters: int = 20,
    alpha_post: float = 0.85,
    max_weight: float | None = 4.0,
    use_triton: bool = True,
) -> DCAAttachmentHandle:
    """Non-invasively attach DeepCrossAttention (`arXiv:2502.06785v2`) to any of the 4 families.

    Returns `DCAAttachmentHandle` containing exact parameter overhead statistics and `.detach()`.
    """
    if mode not in DCA_MODES:
        raise ValueError(f"Unknown DCA mode {mode!r}; expected one of {DCA_MODES}")

    fam_norm = str(family).strip().lower()
    fam_aliases = {
        "f1": "titans_original",
        "titans_original": "titans_original",
        "f2": "holographic_brain",
        "holographic_brain": "holographic_brain",
        "f3": "mmarrs_titan",
        "mmarrs_titan": "mmarrs_titan",
        "f4": "titans_cognitive_core",
        "titans_cognitive_core": "titans_cognitive_core",
    }
    if fam_norm not in fam_aliases:
        raise ValueError(
            f"Unknown family {family!r}; expected one of {tuple(sorted(set(fam_aliases.values())))}"
        )
    resolved_fam = fam_aliases[fam_norm]

    if use_mhc and resolved_fam != "mmarrs_titan":
        raise ValueError(
            f"use_mhc=True is supported exclusively for F3 ('mmarrs_titan'), got {resolved_fam!r}"
        )

    already_attached = (
        hasattr(model, "dca_adapter")
        or hasattr(getattr(model, "recursive_core", None), "dca_adapter")
        or hasattr(getattr(model, "cognitive_core", None), "dca_adapter")
    )
    if already_attached:
        raise RuntimeError(
            "DCA adapter is already attached to this model; "
            "call handle.detach() before re-attaching"
        )

    base_params = sum(p.numel() for p in model.parameters())

    if resolved_fam == "titans_original":
        dca_mod, detach_fn = _attach_dca_f1(
            model, mode=mode, max_weight=max_weight, use_triton=use_triton
        )
    elif resolved_fam == "holographic_brain":
        dca_mod, detach_fn = _attach_dca_f2(
            model, mode=mode, max_weight=max_weight, use_triton=use_triton
        )
    elif resolved_fam == "mmarrs_titan":
        dca_mod, detach_fn = _attach_dca_f3(
            model,
            mode=mode,
            use_mhc=use_mhc,
            n_streams=n_streams,
            sinkhorn_iters=sinkhorn_iters,
            alpha_post=alpha_post,
            max_weight=max_weight,
            use_triton=use_triton,
        )
    else:
        dca_mod, detach_fn = _attach_dca_f4(
            model, mode=mode, max_weight=max_weight, use_triton=use_triton
        )

    added_params = sum(p.numel() for p in dca_mod.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    overhead_pct = 100.0 * float(added_params) / float(max(base_params, 1))

    return DCAAttachmentHandle(
        model=model,
        family=resolved_fam,
        mode=mode,
        use_mhc=bool(use_mhc),
        base_params=int(base_params),
        added_params=int(added_params),
        total_params=int(total_params),
        param_overhead_pct=float(overhead_pct),
        dca_module=dca_mod,
        _detach_fn=detach_fn,
    )
