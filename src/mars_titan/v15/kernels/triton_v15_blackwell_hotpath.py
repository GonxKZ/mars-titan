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

from collections.abc import Callable, Iterator, Mapping, Sequence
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
        # Build true FP64 1e-300 from exact 1e6 (prevents Triton narrowing 1e-300 -> fp32 0.0!)
        inv_1e6 = tl.full((), 1.0, dtype=tl.float64) / tl.full((), 1000000.0, dtype=tl.float64)
        e12 = inv_1e6 * inv_1e6
        e30 = (e12 * e12) * inv_1e6
        e60 = e30 * e30
        e300 = (e60 * e60) * (e60 * e60) * e60
        g_denom = tl.maximum(g_norm, e300)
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

        inv_1e6 = tl.full((), 1.0, dtype=tl.float64) / tl.full((), 1000000.0, dtype=tl.float64)
        e12 = inv_1e6 * inv_1e6
        e18 = e12 * inv_1e6
        eye_r = tl.where((offs_r[:, None] == offs_r[None, :]) & mask_2d, 1.0, 0.0).to(tl.float64)
        frob_sq = tl.sum(s_sym_u * s_sym_u)
        frob_raw = libdevice.sqrt(frob_sq)
        has_norm = ((frob_raw == frob_raw) & (frob_raw < float("inf"))) & (frob_raw > e12)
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
        tr_u = tl.maximum(tl.sum(tl.where(diag_mask, tl.abs(s_psd_u), 0.0)), e18)
        frob_u = tl.maximum(libdevice.sqrt(tl.sum(s_psd_u * s_psd_u)), e18)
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

        inv_1e3 = tl.full((), 1.0, dtype=tl.float64) / tl.full((), 1000.0, dtype=tl.float64)
        inv_1e6 = inv_1e3 * inv_1e3
        e12 = inv_1e6 * inv_1e6
        scale_102 = tl.full((), 51.0, dtype=tl.float64) / tl.full((), 50.0, dtype=tl.float64)

        idx_f = tl.where(mask, tl.cast(offs + 1, tl.float64), 0.0)
        row_abs_sum = tl.sum(tl.where(mask_2d, tl.abs(g), 0.0), axis=1)
        v = tl.where(mask, row_abs_sum + (inv_1e3 / g_scale) * idx_f, 0.0)
        v_nrm = libdevice.sqrt(tl.sum(v * v))
        v = tl.where(mask, v / tl.maximum(v_nrm, e12), 0.0)

        for _ in range(n_iters):
            gv = tl.sum(g * v[None, :], axis=1)
            gv = tl.where(mask, gv, 0.0)
            nrm = libdevice.sqrt(tl.sum(gv * gv))
            v = tl.where(mask & (nrm > e12), gv / tl.maximum(nrm, e12), v)

        gv_final = tl.where(mask, tl.sum(g * v[None, :], axis=1), 0.0)
        r_raw = tl.sum(v * gv_final) * g_scale
        nan_f64 = tl.full([], float("nan"), tl.float64)
        is_nan_out = any_bad | (r_raw != r_raw)
        rayleigh = tl.where(is_nan_out, nan_f64, tl.maximum(r_raw, 0.0) * scale_102)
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

        # Build exact FP64 floors from 1e6 (prevents Triton narrowing 1e-300/1e-60 -> fp32 0.0!)
        inv_1e6 = tl.full((), 1.0, dtype=tl.float64) / tl.full((), 1000000.0, dtype=tl.float64)
        e12 = inv_1e6 * inv_1e6
        e24 = e12 * e12
        e30 = e24 * inv_1e6
        e60 = e30 * e30
        e300 = (e60 * e60) * (e60 * e60) * e60
        sc_floor = e30 if is_f32_in else e300
        eig_floor = e12 if is_f32_in else e30
        fr_floor = e24 if is_f32_in else e60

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

    @triton.jit
    def _triton_cs_zscore_kurtosis_fp64_kernel(
        x_ptr,
        mask_ptr,
        z_out_ptr,
        kurt_out_ptr,
        std_out_ptr,
        cnt_out_ptr,
        n_rows,
        n_cols,
        kappa_excess_f64,
        eps_var_f64,
        out_is_fp32: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """1-CTA-per-column pure-IEEE FP64 cross-sectional masked Z-score + STRATA excess kurtosis.

        Replaces ~16 sequential PyTorch CUDA kernel launches (mean, var, rsqrt, zscore, z^4,
        relu kurtosis) with ONE overflow-safe pure-IEEE FP64 pass (`PTX .ftz.f32=0`, 0 host syncs).
        """
        col = tl.program_id(0)
        if col >= n_cols:
            return

        # Pass 1: count valid finite elements and find column amax for overflow-safe prescaling
        cnt = tl.zeros((), dtype=tl.float64)
        amax = tl.zeros((), dtype=tl.float64)
        for row_start in range(0, n_rows, BLOCK_N):
            offs_r = row_start + tl.arange(0, BLOCK_N)
            m_r = offs_r < n_rows
            idx = offs_r * n_cols + col
            x_el = tl.load(x_ptr + idx, mask=m_r, other=0.0).to(tl.float64)
            v_el = tl.load(mask_ptr + idx, mask=m_r, other=0) != 0
            ok = m_r & v_el & (x_el == x_el) & (tl.abs(x_el) < float("inf"))
            cnt += tl.sum(ok.to(tl.float64))
            amax = tl.maximum(amax, tl.max(tl.where(ok, tl.abs(x_el), 0.0)))

        scale = tl.maximum(amax, 1.0)
        inv_scale = 1.0 / scale
        has_two = cnt >= 2.0
        cnt_safe = tl.where(has_two, cnt, 1.0)

        # Pass 2: prescaled mean
        sum_xs = tl.zeros((), dtype=tl.float64)
        for row_start in range(0, n_rows, BLOCK_N):
            offs_r = row_start + tl.arange(0, BLOCK_N)
            m_r = offs_r < n_rows
            idx = offs_r * n_cols + col
            x_el = tl.load(x_ptr + idx, mask=m_r, other=0.0).to(tl.float64)
            v_el = tl.load(mask_ptr + idx, mask=m_r, other=0) != 0
            ok = m_r & v_el & (x_el == x_el) & (tl.abs(x_el) < float("inf"))
            sum_xs += tl.sum(tl.where(ok, x_el * inv_scale, 0.0))
        mean_s = tl.where(has_two, sum_xs / cnt_safe, 0.0)

        # Pass 3: prescaled variance
        sum_sq = tl.zeros((), dtype=tl.float64)
        for row_start in range(0, n_rows, BLOCK_N):
            offs_r = row_start + tl.arange(0, BLOCK_N)
            m_r = offs_r < n_rows
            idx = offs_r * n_cols + col
            x_el = tl.load(x_ptr + idx, mask=m_r, other=0.0).to(tl.float64)
            v_el = tl.load(mask_ptr + idx, mask=m_r, other=0) != 0
            ok = m_r & v_el & (x_el == x_el) & (tl.abs(x_el) < float("inf"))
            d_s = tl.where(ok, x_el * inv_scale - mean_s, 0.0)
            sum_sq += tl.sum(d_s * d_s)

        eps_s = eps_var_f64 * inv_scale * inv_scale
        var_s = tl.where(has_two, sum_sq / cnt_safe, 0.0)
        std_s = libdevice.sqrt(var_s + eps_s)
        inv_std_s = tl.where(has_two & (std_s > 0.0), 1.0 / std_s, 0.0)

        # Pass 4: write z-scores and accumulate 4th moment m4 = mean(z^4)
        sum_z4 = tl.zeros((), dtype=tl.float64)
        for row_start in range(0, n_rows, BLOCK_N):
            offs_r = row_start + tl.arange(0, BLOCK_N)
            m_r = offs_r < n_rows
            idx = offs_r * n_cols + col
            x_el = tl.load(x_ptr + idx, mask=m_r, other=0.0).to(tl.float64)
            v_el = tl.load(mask_ptr + idx, mask=m_r, other=0) != 0
            ok = m_r & v_el & (x_el == x_el) & (tl.abs(x_el) < float("inf"))
            z_el = tl.where(ok & has_two, (x_el * inv_scale - mean_s) * inv_std_s, 0.0)
            z2 = z_el * z_el
            sum_z4 += tl.sum(z2 * z2)
            if out_is_fp32:
                tl.store(z_out_ptr + idx, z_el.to(tl.float32), mask=m_r)
            else:
                tl.store(z_out_ptr + idx, z_el, mask=m_r)

        has_four = cnt >= 4.0
        m4 = tl.where(has_four, sum_z4 / cnt_safe, 0.0)
        kurt_ex = tl.where(has_four, tl.maximum(m4 - kappa_excess_f64, 0.0), 0.0)
        std_full = tl.where(has_two, std_s * scale, 1.0)
        tl.store(kurt_out_ptr + col, kurt_ex)
        tl.store(std_out_ptr + col, std_full)
        tl.store(cnt_out_ptr + col, cnt)

    @triton.jit
    def _triton_km_rmsnorm_transition_fp64_kernel(
        z_prev_ptr,
        z_cand_ptr,
        w_ptr,
        alpha_km_ptr,
        y_out_ptr,
        inv_rms_out_ptr,
        n_rows,
        d_dim,
        eps_f64,
        out_is_fp32: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """1-CTA-per-row pure-IEEE FP64 Krasnoselskii-Mann pass transition + RMSNorm.

        Fuses `m = (1 - alpha) * z_prev + alpha * z_cand`, overflow-safe FP64 RMSNorm,
        and affine scale `w` into ONE register-resident launch (`PTX .ftz.f32=0`, 0 syncs).
        """
        row = tl.program_id(0)
        if row >= n_rows:
            return
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_dim
        base = row * d_dim + offs_d

        alpha_km_f64 = tl.load(alpha_km_ptr).to(tl.float64)
        zp = tl.load(z_prev_ptr + base, mask=mask_d, other=0.0).to(tl.float64)
        zc = tl.load(z_cand_ptr + base, mask=mask_d, other=0.0).to(tl.float64)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float64)

        m = (1.0 - alpha_km_f64) * zp + alpha_km_f64 * zc
        m_clean = tl.where(mask_d, m, 0.0)
        bad_el = mask_d & ((m_clean != m_clean) | (tl.abs(m_clean) == float("inf")))
        any_bad = tl.sum(bad_el.to(tl.int32)) > 0
        m_fin = tl.where(mask_d & (~bad_el), m_clean, 0.0)
        amax = tl.maximum(tl.max(tl.abs(m_fin)), 1.0)
        inv_sc = 1.0 / amax
        m_s = m_fin * inv_sc
        msq = tl.sum(m_s * m_s) / tl.cast(d_dim, tl.float64)
        rms_s = libdevice.sqrt(msq + eps_f64 * inv_sc * inv_sc)
        inv_rms_ok = tl.where(rms_s > 0.0, inv_sc / rms_s, 0.0)
        nan_val = tl.cast(float("nan"), tl.float64)
        inv_rms = tl.where(any_bad, nan_val, inv_rms_ok)
        y = tl.where(any_bad, nan_val, m_fin * inv_rms_ok * w)

        tl.store(inv_rms_out_ptr + row, inv_rms)
        if out_is_fp32:
            tl.store(y_out_ptr + base, y.to(tl.float32), mask=mask_d)
        else:
            tl.store(y_out_ptr + base, y, mask=mask_d)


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


class _FusedCSZScoreKurtosisFn(torch.autograd.Function):
    """Exact pure-IEEE FP64 forward (Triton CUDA / CPU ref) + exact analytical FP64 backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        x: Tensor,
        valid_mask: Tensor,
        kappa_excess: float,
        eps_var: float,
    ) -> tuple[Tensor, Tensor]:
        if x.ndim != 2:
            raise ValueError(f"fused_cs_zscore_and_kurtosis_cuda expects 2D tensor, got {x.ndim}D")
        x_2d = x.contiguous()
        n_rows, n_cols = int(x_2d.shape[0]), int(x_2d.shape[1])
        vm_raw = valid_mask.to(device=x.device, dtype=torch.bool)
        if vm_raw.ndim == 1 and int(vm_raw.shape[0]) == n_rows:
            vm_2d = vm_raw.unsqueeze(-1).expand(n_rows, n_cols).contiguous()
        elif vm_raw.ndim == 2 and vm_raw.shape == (n_rows, 1):
            vm_2d = vm_raw.expand(n_rows, n_cols).contiguous()
        elif vm_raw.shape == x_2d.shape:
            vm_2d = vm_raw.contiguous()
        else:
            raise ValueError(
                f"valid_mask shape {tuple(vm_raw.shape)} incompatible with {tuple(x_2d.shape)}"
            )

        if (
            _TRITON_AVAILABLE
            and x_2d.is_cuda
            and x_2d.dtype in (torch.float32, torch.float64)
            and n_rows > 0
            and n_cols > 0
        ):
            z_out = torch.empty_like(x_2d)
            kurt_col = torch.empty((n_cols,), dtype=torch.float64, device=x_2d.device)
            std_col = torch.empty((n_cols,), dtype=torch.float64, device=x_2d.device)
            cnt_col = torch.empty((n_cols,), dtype=torch.float64, device=x_2d.device)
            block_n = 256 if n_rows <= 256 else (512 if n_rows <= 512 else 1024)
            _triton_cs_zscore_kurtosis_fp64_kernel[(n_cols,)](
                x_2d,
                vm_2d.to(dtype=torch.int8),
                z_out,
                kurt_col,
                std_col,
                cnt_col,
                n_rows,
                n_cols,
                float(kappa_excess),
                float(eps_var),
                out_is_fp32=(x_2d.dtype == torch.float32),
                BLOCK_N=block_n,
                num_warps=4,
                num_stages=1,
                enable_reflect_ftz=False,
            )
            ok_2d = vm_2d & torch.isfinite(x_2d)
        else:
            x64 = x_2d.to(dtype=torch.float64)
            ok_2d = vm_2d & torch.isfinite(x64)
            ok_f = ok_2d.to(dtype=torch.float64)
            cnt_col = ok_f.sum(dim=0)
            has_two = cnt_col >= 2.0
            cnt_safe = cnt_col.clamp_min(1.0)
            x_clean = torch.where(ok_2d, x64, torch.zeros_like(x64))
            amax = x_clean.abs().amax(dim=0)
            scale = amax.clamp_min(1.0)
            x_s = x_clean / scale.unsqueeze(0)
            mean_s = torch.where(
                has_two, (x_s * ok_f).sum(dim=0) / cnt_safe, torch.zeros_like(cnt_col)
            )
            d_s = torch.where(ok_2d, x_s - mean_s.unsqueeze(0), torch.zeros_like(x_s))
            var_s = torch.where(
                has_two, (d_s * d_s).sum(dim=0) / cnt_safe, torch.zeros_like(cnt_col)
            )
            eps_s = float(eps_var) / (scale * scale)
            std_s = torch.sqrt(var_s + eps_s)
            z64 = torch.where(
                ok_2d & has_two.unsqueeze(0),
                d_s / std_s.clamp_min(1e-300).unsqueeze(0),
                torch.zeros_like(x64),
            )
            z_out = z64.to(dtype=x_2d.dtype)
            has_four = cnt_col >= 4.0
            m4 = torch.where(
                has_four, (z64.pow(4) * ok_f).sum(dim=0) / cnt_safe, torch.zeros_like(cnt_col)
            )
            kurt_col = torch.where(
                has_four, (m4 - float(kappa_excess)).clamp_min(0.0), torch.zeros_like(cnt_col)
            )
            std_col = torch.where(has_two, std_s * scale, torch.ones_like(cnt_col))

        valid_cols = (cnt_col >= 4.0).to(dtype=torch.float64)
        kurt_mean = (kurt_col * valid_cols).sum() / valid_cols.sum().clamp_min(1.0)
        kurt_scalar = kurt_mean.to(dtype=x_2d.dtype)
        ctx.save_for_backward(ok_2d, z_out.detach(), std_col, cnt_col, kurt_col)
        return z_out, kurt_scalar

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_z: Tensor | None,
        grad_kurt: Tensor | None,
    ) -> tuple[Tensor | None, None, None, None]:
        ok_2d, z_saved, std_col, cnt_col, kurt_col = ctx.saved_tensors
        z64 = z_saved.to(dtype=torch.float64)
        ok_f = ok_2d.to(dtype=torch.float64)
        has_two = (cnt_col >= 2.0).unsqueeze(0)
        cnt_safe = cnt_col.clamp_min(1.0).unsqueeze(0)

        g_tot = torch.zeros_like(z64)
        if grad_z is not None:
            g_tot = g_tot + torch.where(
                ok_2d, grad_z.to(dtype=torch.float64), torch.zeros_like(z64)
            )
        if grad_kurt is not None:
            valid_cols = (cnt_col >= 4.0).to(dtype=torch.float64)
            n_val_cols = valid_cols.sum().clamp_min(1.0)
            active_k = ((kurt_col > 0.0) & (cnt_col >= 4.0)).to(dtype=torch.float64)
            gk_col = grad_kurt.to(dtype=torch.float64) * (active_k / n_val_cols)
            g_tot = g_tot + ok_f * gk_col.unsqueeze(0) * (4.0 * (z64 * z64 * z64) / cnt_safe)

        g_tot = torch.where(ok_2d & has_two, g_tot, torch.zeros_like(g_tot))
        g_mean = g_tot.sum(dim=0, keepdim=True) / cnt_safe
        gz_mean = (g_tot * z64).sum(dim=0, keepdim=True) / cnt_safe
        has_pos_std = has_two & (std_col > 0.0).unsqueeze(0)
        inv_std = torch.where(
            has_pos_std, 1.0 / std_col.clamp_min(1e-300).unsqueeze(0), torch.zeros_like(cnt_safe)
        )
        dx64 = torch.where(
            ok_2d & has_pos_std, (g_tot - g_mean - z64 * gz_mean) * inv_std, torch.zeros_like(z64)
        )
        return dx64.to(dtype=z_saved.dtype), None, None, None


def fused_cs_zscore_and_kurtosis_cuda(
    x: Tensor,
    valid_mask: Tensor | None = None,
    *,
    kappa_excess: float = 3.0,
    eps_var: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Compute cross-sectional masked Z-scores + excess kurtosis in 1 pure-IEEE FP64 launch."""
    if x.ndim == 1:
        x_in = x.unsqueeze(-1)
        vm = (
            valid_mask.unsqueeze(-1)
            if (valid_mask is not None and valid_mask.ndim == 1)
            else (valid_mask if valid_mask is not None else torch.isfinite(x_in))
        )
        z_out, k_out = _FusedCSZScoreKurtosisFn.apply(x_in, vm, float(kappa_excess), float(eps_var))
        return z_out.squeeze(-1), k_out
    vm2 = valid_mask if valid_mask is not None else torch.isfinite(x)
    return _FusedCSZScoreKurtosisFn.apply(x, vm2, float(kappa_excess), float(eps_var))


class _FusedKMRMSNormTransitionFn(torch.autograd.Function):
    """Exact pure-IEEE FP64 forward (1-CTA Triton CUDA / CPU ref) + exact FP64 backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        z_prev: Tensor,
        z_cand: Tensor,
        weight: Tensor,
        alpha_km: Tensor,
        eps: float,
    ) -> Tensor:
        if z_prev.ndim != 2 or z_cand.shape != z_prev.shape:
            raise ValueError(
                f"fused_km_rmsnorm_transition_cuda requires matching 2D tensors, "
                f"got {tuple(z_prev.shape)} and {tuple(z_cand.shape)}"
            )
        for _name, _ten in (
            ("z_prev", z_prev),
            ("z_cand", z_cand),
            ("weight", weight),
            ("alpha_km", alpha_km),
        ):
            if _ten.dtype not in (torch.float32, torch.float64):
                raise TypeError(
                    f"fused_km_rmsnorm_transition_cuda strictly requires IEEE FP32/FP64 "
                    f"for {_name}, got {_ten.dtype}"
                )
        n_rows, d_dim = int(z_prev.shape[0]), int(z_prev.shape[1])
        if d_dim < 1:
            raise ValueError(f"fused_km_rmsnorm_transition_cuda requires d_dim >= 1, got {d_dim}")
        if float(eps) < 0.0:
            raise ValueError(f"fused_km_rmsnorm_transition_cuda requires eps >= 0.0, got {eps}")
        if weight.ndim != 1 or int(weight.shape[0]) != d_dim:
            raise ValueError(f"weight must have shape ({d_dim},), got {tuple(weight.shape)}")
        zp = z_prev.contiguous()
        zc = z_cand.contiguous()
        w = weight.contiguous()
        a_dev = alpha_km.detach().to(device=zp.device, dtype=torch.float64).reshape(()).contiguous()

        block_d = 1 << (max(16, d_dim) - 1).bit_length()
        if (
            _TRITON_AVAILABLE
            and zp.is_cuda
            and zp.dtype in (torch.float32, torch.float64)
            and n_rows > 0
            and block_d <= 4096
        ):
            y_out = torch.empty_like(zp)
            inv_rms = torch.empty((n_rows,), dtype=torch.float64, device=zp.device)
            _triton_km_rmsnorm_transition_fp64_kernel[(n_rows,)](
                zp,
                zc,
                w,
                a_dev,
                y_out,
                inv_rms,
                n_rows,
                d_dim,
                float(eps),
                out_is_fp32=(zp.dtype == torch.float32),
                BLOCK_D=block_d,
                num_warps=4,
                num_stages=1,
                enable_reflect_ftz=False,
            )
        else:
            zp64 = zp.to(dtype=torch.float64)
            zc64 = zc.to(dtype=torch.float64)
            w64 = w.to(dtype=torch.float64)
            m64 = (1.0 - a_dev) * zp64 + a_dev * zc64
            is_fin = torch.isfinite(m64)
            any_bad = (~is_fin).any(dim=-1, keepdim=True)
            m_fin = torch.where(is_fin, m64, torch.zeros_like(m64))
            amax = m_fin.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            m_s = m_fin / amax
            msq = (m_s * m_s).mean(dim=-1, keepdim=True)
            rms_s = torch.sqrt(msq + float(eps) / (amax * amax))
            inv_rms_ok = torch.where(rms_s > 0.0, 1.0 / (rms_s * amax), torch.zeros_like(rms_s))
            nan_col = torch.full_like(inv_rms_ok, float("nan"))
            inv_rms_2d = torch.where(any_bad, nan_col, inv_rms_ok)
            inv_rms = inv_rms_2d.squeeze(-1)
            y_fin = m_fin * inv_rms_ok * w64.unsqueeze(0)
            y_out = torch.where(any_bad, torch.full_like(y_fin, float("nan")), y_fin).to(
                dtype=zp.dtype
            )

        ctx.save_for_backward(zp, zc, w, alpha_km, inv_rms)
        return y_out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_y: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None, None]:
        zp, zc, w, alpha_km, inv_rms = ctx.saved_tensors
        zp64 = zp.to(dtype=torch.float64)
        zc64 = zc.to(dtype=torch.float64)
        w64 = w.to(dtype=torch.float64)
        a64 = alpha_km.to(device=zp.device, dtype=torch.float64).reshape(())
        gy64 = grad_y.to(dtype=torch.float64)

        m64 = (1.0 - a64) * zp64 + a64 * zc64
        ir = inv_rms.unsqueeze(-1)
        u64 = m64 * ir
        gw64 = gy64 * w64.unsqueeze(0)
        dot_mean = (gw64 * u64).mean(dim=-1, keepdim=True)
        dm64 = ir * (gw64 - u64 * dot_mean)

        dzp = ((1.0 - a64) * dm64).to(dtype=zp.dtype) if ctx.needs_input_grad[0] else None
        dzc = (a64 * dm64).to(dtype=zc.dtype) if ctx.needs_input_grad[1] else None
        dw = (gy64 * u64).sum(dim=0).to(dtype=w.dtype) if ctx.needs_input_grad[2] else None
        da = (
            (dm64 * (zc64 - zp64))
            .sum()
            .reshape_as(alpha_km)
            .to(device=alpha_km.device, dtype=alpha_km.dtype)
            if ctx.needs_input_grad[3]
            else None
        )
        return dzp, dzc, dw, da, None


def fused_km_rmsnorm_transition_cuda(
    z_prev: Tensor,
    z_cand: Tensor,
    weight: Tensor,
    alpha_km: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Fused pure-IEEE FP64 Krasnoselskii-Mann pass transition + RMSNorm (`PTX .ftz.f32=0`)."""
    return _FusedKMRMSNormTransitionFn.apply(z_prev, z_cand, weight, alpha_km, float(eps))


def _transfer_mapping_to_device(
    item: Mapping[str, Any],
    device: torch.device,
    *,
    non_blocking: bool,
    pin_cpu: bool,
    record_on_stream: torch.cuda.Stream | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in item.items():
        if isinstance(v, torch.Tensor):
            if v.device == device:
                out[k] = v
            else:
                src = (
                    v.pin_memory()
                    if (
                        pin_cpu
                        and device.type == "cuda"
                        and v.device.type == "cpu"
                        and not v.is_pinned()
                    )
                    else v
                )
                dst = src.to(device=device, non_blocking=non_blocking)
                if record_on_stream is not None and dst.is_cuda:
                    dst.record_stream(record_on_stream)
                out[k] = dst
        else:
            out[k] = v
    return out


class AsyncDoubleBufferedSessionPrefetcher:
    """Dedicated CUDA copy-stream double-buffered prefetcher overlapping H2D copy with compute.

    Eliminates CPU->GPU stalls on discrete PCIe Blackwell GPUs (`RTX PRO 6000 sm_120`) and
    unified-memory `DGX Spark (GB10 sm_121)` with zero numerical alteration (`0.000e+00` diff).
    """

    def __init__(
        self,
        sessions: Sequence[Mapping[str, Any]],
        device: torch.device,
        *,
        pin_memory: bool = True,
    ) -> None:
        self.sessions = sessions
        self.device = device
        self.pin_memory = bool(pin_memory)
        self.copy_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        )

    def __len__(self) -> int:
        return len(self.sessions)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        n = len(self.sessions)
        if n == 0:
            return
        if self.copy_stream is None:
            for item in self.sessions:
                yield _transfer_mapping_to_device(
                    item, self.device, non_blocking=False, pin_cpu=False
                )
            return

        compute_stream = torch.cuda.current_stream(self.device)
        ready_ev: list[torch.cuda.Event] = [torch.cuda.Event(), torch.cuda.Event()]
        bufs: list[dict[str, Any] | None] = [None, None]

        def _enqueue(slot: int, idx: int) -> None:
            assert self.copy_stream is not None
            with torch.cuda.stream(self.copy_stream):
                bufs[slot] = _transfer_mapping_to_device(
                    self.sessions[idx],
                    self.device,
                    non_blocking=True,
                    pin_cpu=self.pin_memory,
                    record_on_stream=compute_stream,
                )
                ready_ev[slot].record(self.copy_stream)

        _enqueue(0, 0)
        for idx in range(n):
            cur_slot = idx & 1
            nxt_slot = cur_slot ^ 1
            if idx + 1 < n:
                _enqueue(nxt_slot, idx + 1)
            compute_stream.wait_event(ready_ev[cur_slot])
            batch = bufs[cur_slot]
            assert batch is not None
            yield batch
            bufs[cur_slot] = None


class StrictIEEEFP32CUDAGraphRunner:
    """Shape-bucketed CUDA Graph runner enforcing strict IEEE FP32 (`allow_tf32=False`).

    Captures fixed-shape GPU step/inference subgraphs after 3 side-stream warmups to eliminate
    Python launch overhead on Blackwell (`sm_120`/`sm_121`), with automatic eager fallback when
    running on CPU, encountering unsupported dynamic ops, or exceeding `max_buckets`.
    """

    def __init__(
        self,
        *,
        warmup_iters: int = 3,
        max_buckets: int = 8,
        enabled: bool = True,
    ) -> None:
        self.warmup_iters = max(1, int(warmup_iters))
        self.max_buckets = max(1, int(max_buckets))
        self.enabled = bool(enabled)
        self._graphs: dict[
            Any, tuple[torch.cuda.CUDAGraph, tuple[Tensor, ...], Any, Callable[..., Any]]
        ] = {}
        self.captures: int = 0
        self.replays: int = 0
        self.eager_fallbacks: int = 0

    @staticmethod
    def _assert_strict_ieee_fp32_cuda() -> None:
        if torch.backends.cuda.matmul.allow_tf32:
            raise RuntimeError("StrictIEEEFP32CUDAGraphRunner requires allow_tf32=False on matmul")
        if torch.backends.cudnn.allow_tf32:
            raise RuntimeError("StrictIEEEFP32CUDAGraphRunner requires allow_tf32=False on cudnn")

    @staticmethod
    def _clone_tree(obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.clone()
        if isinstance(obj, tuple):
            return tuple(StrictIEEEFP32CUDAGraphRunner._clone_tree(x) for x in obj)
        if isinstance(obj, list):
            return [StrictIEEEFP32CUDAGraphRunner._clone_tree(x) for x in obj]
        if isinstance(obj, dict):
            return {k: StrictIEEEFP32CUDAGraphRunner._clone_tree(v) for k, v in obj.items()}
        return obj

    def run(
        self,
        shape_key: Any,
        inputs: Sequence[Tensor],
        fn: Callable[..., Any],
        *,
        clone_output: bool = True,
    ) -> Any:
        """Execute stateless inference `fn(*inputs)` via CUDA Graph if eligible, else eager."""
        in_tup = tuple(inputs)
        if (
            (not self.enabled)
            or torch.is_grad_enabled()
            or (not torch.cuda.is_available())
            or (not in_tup)
            or any((not t.is_cuda) for t in in_tup)
        ):
            self.eager_fallbacks += 1
            return fn(*in_tup)

        self._assert_strict_ieee_fp32_cuda()
        fn_func = getattr(fn, "__func__", fn)
        fn_self = getattr(fn, "__self__", None)
        full_key = (
            shape_key,
            id(fn_func),
            id(fn_self) if fn_self is not None else 0,
            tuple((tuple(t.shape), t.dtype, t.device) for t in in_tup),
        )
        entry = self._graphs.get(full_key)
        if entry is not None:
            graph, static_in, static_out, _fn_ref = entry
            for dst, src in zip(static_in, in_tup, strict=True):
                dst.copy_(src)
            graph.replay()
            self.replays += 1
            return self._clone_tree(static_out) if clone_output else static_out

        if len(self._graphs) >= self.max_buckets:
            self.eager_fallbacks += 1
            return fn(*in_tup)

        dev = in_tup[0].device
        static_in = tuple(t.detach().clone().contiguous() for t in in_tup)
        try:
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.inference_mode(), torch.cuda.stream(s_cap):
                for _ in range(self.warmup_iters):
                    _ = fn(*static_in)
            torch.cuda.current_stream(dev).wait_stream(s_cap)

            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode(), torch.cuda.graph(graph, stream=s_cap):
                static_out = fn(*static_in)
            graph.replay()
            self._graphs[full_key] = (graph, static_in, static_out, fn)
            self.captures += 1
            return self._clone_tree(static_out) if clone_output else static_out
        except Exception:
            self.eager_fallbacks += 1
            return fn(*in_tup)

    def clear(self) -> None:
        self._graphs.clear()


__all__ = [
    "AsyncDoubleBufferedSessionPrefetcher",
    "StrictIEEEFP32CUDAGraphRunner",
    "can_use_triton_agc",
    "fused_agc_multi_tensor_fp32",
    "fused_cap_psd_cov_fp64",
    "fused_coupled_schulz_inverse_small_cuda",
    "fused_cs_zscore_and_kurtosis_cuda",
    "fused_gram_max_eig_power_iter_cuda",
    "fused_km_rmsnorm_transition_cuda",
]
