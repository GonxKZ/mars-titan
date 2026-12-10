"""MARS-TITAN V15 — Pure-IEEE Blackwell (sm_120 / sm_121) Hot-Path Triton Kernels.

Eliminates the two largest kernel-launch and FP64-GEMM bottlenecks identified by
live NVIDIA Blackwell (GB10 sm_121 / RTX PRO 6000 sm_120) profiling across F1..F5:

1. ``fused_agc_multi_tensor_fp32``:
   Replaces ~10,000-15,000 per-parameter Python eager CUDA launches per step in
   ``adaptive_gradient_clip_`` with ONE single multi-tensor Triton launch across
   all FP32 parameters/gradients, computing the exact two-pass overflow-safe FP64
   unit L2 norm (handling up to 3.4e38 without squaring overflow, preserving exact
   ±Inf/NaN unscaled guards, respecting Step-0 Single-Zero W_out=0 row exemption,
   and avoiding all temporary FP64 parameter/gradient VRAM allocations).

2. ``fused_cap_psd_cov_fp64``:
   Replaces the 96-iteration Python FP64 polar sign loop (192 cuBLAS/CUTLASS
   ``d884gemm`` calls + ~290 tiny ops = ~480 CUDA launches per call) inside
   ``CausalFisherMetricTransport._cap_psd_cov_matrix`` for small rank ``r <= 32``
   (canonical ``r = 12``) with ONE single register-resident IEEE FP64 Triton launch
   (0 cuSOLVER, 0 LAPACK, 0 host syncs, ``PTX .ftz.f32=0``, ``STACK=0 B``).

Strict IEEE-754 invariants:
- ``enable_reflect_ftz=False`` on every Triton launch.
- Exact ``libdevice.sqrt`` in FP64 (zero ``sqrt.approx`` / zero ``.ftz``).
- Zero BF16/FP16/FP8/TF32; zero host-device synchronizations inside hot paths.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False

# Bounded pointer-table cache keyed by (device_idx, id_tuple, sz_flags_tuple, unit_counts)
_AGC_META_CACHE: dict[tuple[Any, ...], tuple[Tensor, Tensor, Tensor, Tensor, int]] = {}
_AGC_META_CACHE_MAX = 64


if _TRITON_AVAILABLE:

    @triton.jit
    def _triton_agc_multi_tensor_fp32_kernel(
        p_ptrs_ptr,
        g_ptrs_ptr,
        row_lens_ptr,
        row_offsets_ptr,
        sz_flags_ptr,
        clipped_cnt_ptr,
        n_tensors: tl.constexpr,
        total_units,
        clip_factor_f64,
        eps_f64,
        BLOCK_L: tl.constexpr,
    ) -> None:
        """1 CTA per unit row across all FP32 tensors in the bucket (exact FP64 unit L2)."""
        u_id = tl.program_id(0)
        if u_id >= total_units:
            return

        # Binary search tensor index t_idx: row_offsets[t_idx] <= u_id < row_offsets[t_idx+1]
        lo = 0
        hi = n_tensors - 1
        # Fixed unrolled binary search (n_tensors <= 4096 => 12 steps max, zero dynamic branches)
        for _ in range(12):
            mid = (lo + hi + 1) >> 1
            in_bounds = mid < n_tensors
            off_mid = tl.load(row_offsets_ptr + tl.where(in_bounds, mid, 0))
            go_right = in_bounds & (off_mid <= u_id)
            lo = tl.where(go_right, mid, lo)
            hi = tl.where(go_right, hi, mid - 1)
        t_idx = lo

        base_u = tl.load(row_offsets_ptr + t_idx)
        local_row_i64 = tl.cast(u_id - base_u, tl.int64)
        row_len = tl.load(row_lens_ptr + t_idx)
        row_len_i64 = tl.cast(row_len, tl.int64)
        is_sz = tl.load(sz_flags_ptr + t_idx)

        p_base_i64 = tl.load(p_ptrs_ptr + t_idx)
        g_base_i64 = tl.load(g_ptrs_ptr + t_idx)
        p_row_ptr = tl.cast(p_base_i64, tl.pointer_type(tl.float32)) + local_row_i64 * row_len_i64
        g_row_ptr = tl.cast(g_base_i64, tl.pointer_type(tl.float32)) + local_row_i64 * row_len_i64

        # Pass 1: exact max(|w|), max(|g|), and finiteness tracking in FP64
        w_smax = tl.full((), 0.0, dtype=tl.float64)
        g_smax = tl.full((), 0.0, dtype=tl.float64)
        w_bad = tl.full((), 0, dtype=tl.int32)
        g_bad = tl.full((), 0, dtype=tl.int32)

        n_tiles = tl.cdiv(row_len, BLOCK_L)
        for tile in range(0, n_tiles):
            offs = tile * BLOCK_L + tl.arange(0, BLOCK_L)
            m = offs < row_len
            w_val = tl.load(p_row_ptr + offs, mask=m, other=0.0).to(tl.float64)
            g_val = tl.load(g_row_ptr + offs, mask=m, other=0.0).to(tl.float64)
            w_abs = tl.abs(w_val)
            g_abs = tl.abs(g_val)
            # Detect NaN or +/-Inf (x != x or |x| == inf)
            w_inf_nan = m & ((w_val != w_val) | (w_abs == float("inf")))
            g_inf_nan = m & ((g_val != g_val) | (g_abs == float("inf")))
            w_bad = w_bad | tl.sum(w_inf_nan.to(tl.int32), axis=0)
            g_bad = g_bad | tl.sum(g_inf_nan.to(tl.int32), axis=0)
            w_smax = tl.maximum(w_smax, tl.max(tl.where(m & ~w_inf_nan, w_abs, 0.0), axis=0))
            g_smax = tl.maximum(g_smax, tl.max(tl.where(m & ~g_inf_nan, g_abs, 0.0), axis=0))

        w_fin = w_bad == 0
        g_fin = g_bad == 0
        w_pos = w_fin & (w_smax > 0.0)
        g_pos = g_fin & (g_smax > 0.0)
        w_den = tl.where(w_pos, w_smax, 1.0)
        g_den = tl.where(g_pos, g_smax, 1.0)

        # Pass 2: exact overflow-safe scaled sum-of-squares in FP64
        w_ssq = tl.full((), 0.0, dtype=tl.float64)
        g_ssq = tl.full((), 0.0, dtype=tl.float64)
        for tile in range(0, n_tiles):
            offs = tile * BLOCK_L + tl.arange(0, BLOCK_L)
            m = offs < row_len
            w_abs = tl.abs(tl.load(p_row_ptr + offs, mask=m, other=0.0).to(tl.float64))
            g_abs = tl.abs(tl.load(g_row_ptr + offs, mask=m, other=0.0).to(tl.float64))
            ws = tl.where(m & w_pos, w_abs / w_den, 0.0)
            gs = tl.where(m & g_pos, g_abs / g_den, 0.0)
            w_ssq = w_ssq + tl.sum(ws * ws, axis=0)
            g_ssq = g_ssq + tl.sum(gs * gs, axis=0)

        w_norm = tl.where(w_pos, w_smax * libdevice.sqrt(w_ssq), 0.0)
        g_norm = tl.where(g_pos, g_smax * libdevice.sqrt(g_ssq), 0.0)

        w_clamped = tl.maximum(w_norm, eps_f64)
        max_norm = w_clamped * clip_factor_f64
        g_denom = tl.maximum(g_norm, 1e-300)
        ratio = max_norm / g_denom

        ratio_fin = (ratio == ratio) & (tl.abs(ratio) < float("inf"))
        max_fin = (max_norm == max_norm) & (tl.abs(max_norm) < float("inf"))
        base_clip = w_fin & g_fin & max_fin & ratio_fin & (g_norm > max_norm)
        # Exempt waking Single-Zero `W_out=0` rows across Step 0..wake (`w_norm <= eps_f64`)
        # so Step-1 rows (`w_norm ~ 1e-4 < eps`) are NOT crushed to `clip_factor * eps = 1e-5`!
        sz_ok = (is_sz == 0) | (w_norm > eps_f64)
        do_clip = base_clip & sz_ok

        if do_clip:
            scale = tl.minimum(tl.maximum(ratio, 0.0), 1.0)
            tl.atomic_add(clipped_cnt_ptr, 1)
            if scale < 1.0:
                # Pass 3: exact FP64 multiply -> FP32 write-back (prevents 1e-40 * 3e38 underflow!)
                for tile in range(0, n_tiles):
                    offs = tile * BLOCK_L + tl.arange(0, BLOCK_L)
                    m = offs < row_len
                    g_val = tl.load(g_row_ptr + offs, mask=m, other=0.0).to(tl.float64)
                    g_new = (g_val * scale).to(tl.float32)
                    tl.store(g_row_ptr + offs, g_new, mask=m)

    @triton.jit
    def _triton_cap_psd_cov_fp64_kernel(
        s_in_ptr,
        s_out_ptr,
        r_dim,
        max_var_per_dim_f64,
        out_is_fp32: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        """Single-CTA register-resident pure-IEEE FP64 96-iter polar PSD projection.

        Executes the exact same mathematical algorithm as
        ``CausalFisherMetricTransport._cap_psd_cov_matrix`` in 1 CUDA kernel launch
        instead of ~480 launches (192 cuBLAS d884gemm + ~290 tiny ops), with zero
        cuSOLVER, zero host syncs, and pure IEEE FP64 arithmetic.
        """
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < r_dim
        mask_2d = mask_r[:, None] & mask_r[None, :]
        idx_2d = offs_r[:, None] * r_dim + offs_r[None, :]

        raw = tl.load(s_in_ptr + idx_2d, mask=mask_2d, other=0.0).to(tl.float64)
        raw_fin = (raw == raw) & (tl.abs(raw) < float("inf"))
        s_c = tl.where(mask_2d & raw_fin, raw, 0.0)

        s_max = tl.maximum(tl.max(tl.abs(s_c)), 1.0)
        s_u = s_c / s_max
        s_sym_u = 0.5 * (s_u + tl.trans(s_u))

        eye_r = tl.where((offs_r[:, None] == offs_r[None, :]) & mask_2d, 1.0, 0.0).to(tl.float64)
        frob_sq = tl.sum(s_sym_u * s_sym_u)
        frob_raw = libdevice.sqrt(frob_sq)
        has_norm = ((frob_raw == frob_raw) & (frob_raw < float("inf"))) & (frob_raw > 1e-12)
        frob_safe = tl.where(has_norm, frob_raw, 1.0)
        s_unit = s_sym_u / frob_safe

        # 96-iter direct FP64 polar sign iteration in registers (1.5^96 > 2^53)
        x_pol = s_unit
        for _ in range(96):
            x_sq = tl.dot(x_pol, x_pol, input_precision="ieee")
            x_pol = 0.5 * tl.dot(x_pol, 3.0 * eye_r - x_sq, input_precision="ieee")

        x_pol = 0.5 * (x_pol + tl.trans(x_pol))
        abs_s_unit = 0.5 * (
            tl.dot(s_unit, x_pol, input_precision="ieee")
            + tl.dot(x_pol, s_unit, input_precision="ieee")
        )
        abs_s_unit = 0.5 * (abs_s_unit + tl.trans(abs_s_unit))
        s_psd_unit = 0.5 * (s_unit + abs_s_unit)
        s_psd_unit = 0.5 * (s_psd_unit + tl.trans(s_psd_unit))

        diag_mask = (offs_r[:, None] == offs_r[None, :]) & mask_2d
        tr_unit = tl.sum(tl.where(diag_mask, s_psd_unit, 0.0))
        eps_f64 = 2.220446049250313e-16
        tr_gate = 16.0 * tl.cast(r_dim, tl.float64) * eps_f64
        tr_fin = (tr_unit == tr_unit) & (tl.abs(tr_unit) < float("inf"))
        has_pos_eig = has_norm & tr_fin & (tr_unit > tr_gate)

        s_psd_u = tl.where(has_pos_eig & mask_2d, s_psd_unit * frob_safe, 0.0)
        s_psd_u = 0.5 * (s_psd_u + tl.trans(s_psd_u))

        tr_cap = max_var_per_dim_f64 * tl.cast(r_dim, tl.float64)
        tr_u = tl.maximum(tl.sum(tl.where(diag_mask, tl.abs(s_psd_u), 0.0)), 1e-18)
        frob_u = tl.maximum(libdevice.sqrt(tl.sum(s_psd_u * s_psd_u)), 1e-18)
        eff_scale = tl.minimum(s_max, tl.minimum(tr_cap / tr_u, tr_cap / frob_u))
        s_out_f64 = s_psd_u * eff_scale

        if out_is_fp32:
            frob_out = libdevice.sqrt(tl.sum(s_out_f64 * s_out_f64))
            neg_mass = tl.sum(tl.where(diag_mask, abs_s_unit - s_unit, 0.0))
            neg_fin = (neg_mass == neg_mass) & (tl.abs(neg_mass) < float("inf"))
            was_indef = neg_fin & (neg_mass > tr_gate)
            eps_f32 = 1.1920928955078125e-7
            ulp_shift = tl.where(
                has_pos_eig & was_indef & (frob_out > 0.0),
                (2.0 * eps_f32) * frob_out,
                0.0,
            )
            s_out_f64 = s_out_f64 + ulp_shift * eye_r
            tl.store(s_out_ptr + idx_2d, s_out_f64.to(tl.float32), mask=mask_2d)
        else:
            tl.store(s_out_ptr + idx_2d, s_out_f64, mask=mask_2d)

    @triton.jit
    def _triton_gram_max_eig_power_iter_kernel(
        gram_ptr,
        out_ptr,
        k_dim,
        n_iters: tl.constexpr,
        out_is_fp32: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Single-CTA register-resident pure-IEEE power iteration for `lambda_max(B^T B) * 1.02`.

        Replaces ~22 tiny sequential PyTorch CUDA kernel launches per call on small
        `[k, k]` (`k <= 32`) Gram matrices with 1 CTA launch (`PTX .ftz.f32=0`, 0 host syncs).
        """
        offs = tl.arange(0, BLOCK_K)
        mask = offs < k_dim
        mask_2d = mask[:, None] & mask[None, :]
        idx_2d = offs[:, None] * k_dim + offs[None, :]

        g_raw = tl.load(gram_ptr + idx_2d, mask=mask_2d, other=0.0).to(tl.float64)
        # Fail-closed NaN/Inf preservation + scale normalization (prevents 1e200 overflow and
        # prevents PTX `max.f64` from silently swallowing NaN to 0.0!).
        bad_el = mask_2d & ((g_raw != g_raw) | (tl.abs(g_raw) == float("inf")))
        any_bad = tl.sum(bad_el.to(tl.int32)) > 0
        g_clean = tl.where(mask_2d & (~bad_el), g_raw, 0.0)
        g_amax = tl.max(tl.abs(g_clean))
        g_scale = tl.where(g_amax > 1.0, g_amax, 1.0)
        g = g_clean / g_scale

        idx_f = tl.where(mask, tl.cast(offs + 1, tl.float64), 0.0)
        row_abs_sum = tl.sum(tl.where(mask_2d, tl.abs(g), 0.0), axis=1)
        v = tl.where(mask, row_abs_sum + (1e-3 / g_scale) * idx_f, 0.0)
        v_nrm = libdevice.sqrt(tl.sum(v * v))
        v = tl.where(mask, v / tl.maximum(v_nrm, 1e-12), 0.0)

        for _ in range(n_iters):
            gv = tl.sum(g * v[None, :], axis=1)
            gv = tl.where(mask, gv, 0.0)
            nrm = libdevice.sqrt(tl.sum(gv * gv))
            v = tl.where(mask & (nrm > 1e-12), gv / tl.maximum(nrm, 1e-12), v)

        gv_final = tl.where(mask, tl.sum(g * v[None, :], axis=1), 0.0)
        r_raw = tl.sum(v * gv_final) * g_scale
        nan_f64 = tl.full([], float("nan"), tl.float64)
        is_nan_out = any_bad | (r_raw != r_raw)
        rayleigh = tl.where(is_nan_out, nan_f64, tl.maximum(r_raw, 0.0) * 1.02)
        if out_is_fp32:
            tl.store(out_ptr, rayleigh.to(tl.float32))
        else:
            tl.store(out_ptr, rayleigh)

    @triton.jit
    def _triton_coupled_schulz_inv_small_fp64_kernel(
        mat_ptr,
        out_ptr,
        r_dim,
        n_eff: tl.constexpr,
        is_f32_in: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        """1-CTA-per-matrix register-resident pure-IEEE FP64 cubic Schulz SPD inverse (`R <= 16`).

        Replaces `72+` cuBLAS `d884gemm` + `~150` elementwise launches per `_CoupledSchulzInverseFn`
        call on tiny `[B, 4, 4]` / `[B, 8, 8]` / `[B, 16, 16]` matrices with ONE single kernel
        launch (`input_precision="ieee"`, `PTX .ftz.f32=0`, 0 host syncs, `< 1e-13` accuracy).
        """
        b_idx = tl.program_id(0)
        offs_r = tl.arange(0, BLOCK_R)
        mask_r = offs_r < r_dim
        mask_2d = mask_r[:, None] & mask_r[None, :]
        diag_m = (offs_r[:, None] == offs_r[None, :]) & mask_2d

        base = b_idx * (r_dim * r_dim)
        idx_2d = base + offs_r[:, None] * r_dim + offs_r[None, :]
        mat_b = tl.load(mat_ptr + idx_2d, mask=mask_2d, other=0.0).to(tl.float64)

        sc_floor = 1e-30 if is_f32_in else 1e-300
        eig_floor = 1e-12 if is_f32_in else 1e-30
        fr_floor = 1e-24 if is_f32_in else 1e-60

        m_sc = tl.maximum(tl.max(tl.where(mask_2d, tl.abs(mat_b), 0.0)), sc_floor)
        mat_u = tl.where(mask_2d, mat_b / m_sc, 0.0)
        tr = tl.maximum(tl.sum(tl.where(diag_m, mat_u, 0.0)), eig_floor)
        row_l1_max = tl.maximum(tl.max(tl.sum(tl.abs(mat_u), axis=1)), eig_floor)
        frob_ub = libdevice.sqrt(tl.maximum(tl.sum(mat_u * mat_u), fr_floor))
        upper_eig = tl.maximum(tl.minimum(tl.minimum(tr, row_l1_max), frob_ub), eig_floor)

        eye_m = tl.where(diag_m, 1.0, 0.0).to(tl.float64)
        x_k = (1.5 / upper_eig) * eye_m

        for _ in range(n_eff):
            r_k = eye_m - tl.dot(mat_u, x_k, input_precision="ieee")
            r_sq = tl.dot(r_k, r_k, input_precision="ieee")
            x_k = x_k + tl.dot(x_k, r_k + r_sq, input_precision="ieee")

        x_inv = x_k / m_sc
        if is_f32_in:
            tl.store(out_ptr + idx_2d, x_inv.to(tl.float32), mask=mask_2d)
        else:
            tl.store(out_ptr + idx_2d, x_inv, mask=mask_2d)


def can_use_triton_agc(plist: list[Tensor]) -> bool:
    """Return True iff every parameter/grad in ``plist`` can run in the single-launch kernel."""
    if not _TRITON_AVAILABLE or not plist or len(plist) > 4096:
        return False
    dev = plist[0].device
    if dev.type != "cuda":
        return False
    seen_g_ptrs: set[int] = set()
    for p in plist:
        g = p.grad
        if (
            g is None
            or p.dtype != torch.float32
            or g.dtype != torch.float32
            or p.device != dev
            or g.device != dev
            or not p.is_contiguous()
            or not g.is_contiguous()
            or p.numel() == 0
        ):
            return False
        gp = int(g.data_ptr())
        if gp in seen_g_ptrs:
            return False
        seen_g_ptrs.add(gp)
    if torch.cuda.is_current_stream_capturing():
        p_ptrs = tuple(int(p.data_ptr()) for p in plist)
        g_ptrs = tuple(int(p.grad.data_ptr()) for p in plist)  # type: ignore[union-attr]
        shapes = tuple((int(p.shape[0]) if p.ndim >= 2 else 1, int(p.numel())) for p in plist)
        if not any(
            k[0] == dev.index and k[1] == p_ptrs and k[2] == g_ptrs and k[3] == shapes
            for k in _AGC_META_CACHE
        ):
            return False
    return True


def fused_agc_multi_tensor_fp32(
    plist: list[Tensor],
    *,
    clip_factor: float,
    eps: float,
    sz_ids: set[int],
    exempt_single_zero_rows: bool,
) -> tuple[Tensor, int]:
    """Run exact multi-tensor FP32 AGC in ONE single Triton kernel launch (0-ULP vs FP64 ref)."""
    dev = plist[0].device
    n_t = len(plist)
    p_ptrs = tuple(int(p.data_ptr()) for p in plist)
    g_ptrs = tuple(int(p.grad.data_ptr()) for p in plist)  # type: ignore[union-attr]
    shapes = tuple((int(p.shape[0]) if p.ndim >= 2 else 1, int(p.numel())) for p in plist)
    sz_flags = tuple(1 if (exempt_single_zero_rows and (id(p) in sz_ids)) else 0 for p in plist)
    cache_key = (dev.index, p_ptrs, g_ptrs, shapes, sz_flags)

    cached = _AGC_META_CACHE.get(cache_key)
    if cached is None:
        row_lens: list[int] = []
        row_offs: list[int] = []
        acc_u = 0
        for u_cnt, numel in shapes:
            row_offs.append(acc_u)
            row_lens.append(numel // u_cnt)
            acc_u += u_cnt
        total_u = acc_u
        meta_p = torch.tensor(p_ptrs, dtype=torch.int64, device=dev)
        meta_g = torch.tensor(g_ptrs, dtype=torch.int64, device=dev)
        meta_lens = torch.tensor(row_lens, dtype=torch.int32, device=dev)
        meta_offs = torch.tensor(row_offs, dtype=torch.int32, device=dev)
        meta_sz = torch.tensor(sz_flags, dtype=torch.int32, device=dev)
        if len(_AGC_META_CACHE) >= _AGC_META_CACHE_MAX:
            _AGC_META_CACHE.clear()
        cached = (
            torch.stack([meta_p, meta_g], dim=0),
            meta_lens,
            meta_offs,
            meta_sz,
            total_u,
        )
        _AGC_META_CACHE[cache_key] = cached

    ptrs_2d, meta_lens, meta_offs, meta_sz, total_u = cached
    clipped_cnt = torch.zeros((), dtype=torch.int32, device=dev)
    if total_u > 0:
        _triton_agc_multi_tensor_fp32_kernel[(total_u,)](
            ptrs_2d[0],
            ptrs_2d[1],
            meta_lens,
            meta_offs,
            meta_sz,
            clipped_cnt,
            n_tensors=n_t,
            total_units=total_u,
            clip_factor_f64=float(clip_factor),
            eps_f64=float(eps),
            BLOCK_L=256,
            num_warps=4,
            num_stages=2,
            enable_reflect_ftz=False,
        )
    return clipped_cnt.to(dtype=torch.float32), total_u


def fused_cap_psd_cov_fp64(
    s_mat: Tensor,
    *,
    max_var_per_dim: float = 1024.0,
    target_dtype: torch.dtype | None = None,
) -> Tensor | None:
    """Single-CTA register-resident Triton FP64 PSD projection for small CUDA matrices ``r <= 32``.

    Returns ``None`` when Triton is unavailable or the matrix does not match the
    fused envelope (non-CUDA, non-2D square, or ``r > 32``), allowing clean fallback.
    """
    if not _TRITON_AVAILABLE or s_mat.device.type != "cuda" or s_mat.ndim != 2:
        return None
    r_dim = int(s_mat.shape[0])
    if r_dim != int(s_mat.shape[1]) or r_dim < 1 or r_dim > 32:
        return None
    out_dt = s_mat.dtype if target_dtype is None else target_dtype
    if out_dt not in (torch.float32, torch.float64):
        return None

    # tl.dot requires BLOCK >= 16 on Triton; pad cleanly to 16 (r<=16) or 32 (17<=r<=32)
    block_r = 16 if r_dim <= 16 else 32
    s_in = s_mat.contiguous()
    s_out = torch.empty((r_dim, r_dim), dtype=out_dt, device=s_mat.device)
    _triton_cap_psd_cov_fp64_kernel[(1,)](
        s_in,
        s_out,
        r_dim,
        float(max_var_per_dim),
        out_is_fp32=(out_dt == torch.float32),
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    return s_out


def fused_gram_max_eig_power_iter_cuda(
    gram: Tensor,
    *,
    n_iters: int = 5,
) -> Tensor | None:
    """Single-CTA register-resident pure-IEEE Triton power iteration for small CUDA Gram mats."""
    if not _TRITON_AVAILABLE or gram.device.type != "cuda" or gram.ndim != 2:
        return None
    k_dim = int(gram.shape[0])
    if k_dim != int(gram.shape[1]) or k_dim < 1 or k_dim > 32:
        return None
    if gram.dtype not in (torch.float32, torch.float64):
        return None
    if int(n_iters) < 1 or int(n_iters) > 32:
        return None

    block_k = 16 if k_dim <= 16 else 32
    g_in = gram.detach().contiguous()
    out = torch.empty((), dtype=gram.dtype, device=gram.device)
    _triton_gram_max_eig_power_iter_kernel[(1,)](
        g_in,
        out,
        k_dim,
        n_iters=int(n_iters),
        out_is_fp32=(gram.dtype == torch.float32),
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    return out


def fused_coupled_schulz_inverse_small_cuda(
    mat: Tensor,
    *,
    n_iters: int = 12,
) -> Tensor | None:
    """Single-launch pure-IEEE Triton cubic Schulz inverse for `[..., R, R]` (`R <= 16`)."""
    if not _TRITON_AVAILABLE or mat.device.type != "cuda" or mat.ndim < 2:
        return None
    r_dim = int(mat.shape[-1])
    if r_dim != int(mat.shape[-2]) or r_dim < 2 or r_dim > 16:
        return None
    if mat.dtype not in (torch.float32, torch.float64):
        return None
    b_tot = int(mat.numel()) // (r_dim * r_dim)
    if b_tot <= 0 or b_tot > 65535:
        return None

    is_f32 = mat.dtype == torch.float32
    n_eff = max(int(n_iters), 12 if is_f32 else 24)
    if n_eff > 48:
        return None
    m_in = mat.detach().reshape(b_tot, r_dim, r_dim).contiguous()
    m_out = torch.empty_like(m_in)
    _triton_coupled_schulz_inv_small_fp64_kernel[(b_tot,)](
        m_in,
        m_out,
        r_dim,
        n_eff=n_eff,
        is_f32_in=is_f32,
        BLOCK_R=16,
        num_warps=4,
        num_stages=1,
        enable_reflect_ftz=False,
    )
    return m_out.reshape(mat.shape)


__all__ = [
    "can_use_triton_agc",
    "fused_agc_multi_tensor_fp32",
    "fused_cap_psd_cov_fp64",
    "fused_coupled_schulz_inverse_small_cuda",
    "fused_gram_max_eig_power_iter_cuda",
]
