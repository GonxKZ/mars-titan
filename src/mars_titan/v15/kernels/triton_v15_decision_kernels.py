"""Pure IEEE-754 FP32 Blackwell Triton Kernels for 20-Atom ``CRPS_mix + FZ0`` & KKT Projection.

Implements Commit 3B Priority #2 (`K-C3-3` & `K-C3-5`) for dual Blackwell targets:
- **Target A (`RTX PRO 6000 Blackwell sm_120`):** 188 SMs, 96 GB GDDR7, 1,597 GB/s,
  120 TFLOPS pure IEEE FP32 (ridge = 75.14 FLOP/B, `max_parallel=2` -> 94 SMs / <= 42 GB).
- **Target B (`NVIDIA GB10 sm_121`):** 48 SMs, 128 GB unified LPDDR5X, 273 GB/s,
  31 TFLOPS pure IEEE FP32 (ridge = 113.55 FLOP/B).

Kernels:
1. ``fused_crps_mix_fz0_loss_fp32``:
   Single-pass fused Triton forward + analytical backward (``torch.autograd.Function``) for
   the exact 20-atom unconditional simple-return mixture ``CRPS_mix`` (matching
   ``unified_horizon_head.crps_mix_loss_fp64``) + optional jointly strictly proper shifted
   Fissler-Ziegel ``FZ0`` ``(VaR_alpha, ES_alpha)`` loss (matching ``certification_v15.fz0_loss``).
   Accumulates internally in ``tl.float64`` inside registers with ZERO ``(R, 20, 20)`` HBM
   allocation and returns strict ``torch.float32`` outputs & gradients.
2. ``fused_box_neutral_kkt_proj_fp32``:
   Batched register-resident ``tl.float64`` safeguarded Newton-bisection active-set KKT
   projection onto ``{lo <= w <= hi, sum(w) = target_sum, sum(|w|) <= gross_cap}`` with
   exact implicit KKT analytical backward matching
   ``sota_decision_models.project_box_neutral_gross_exact``, eliminating global ``torch.sort`` +
   100+ kernel launches per batch.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor

from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUANTILE_LEVELS,
    compute_canonical_quadrature_weights,
)
from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
    BackendMode,
    _assert_bool_mask,
    _assert_ieee_float_oracle_tensor,
    _assert_strict_fp32_tensor,
    _attach_strict_fp32_backward_guard,
    _resolve_backend,
    assert_strict_ieee_fp32_runtime,
)
from mars_titan.v15.tier_b.sota_decision_models import project_box_neutral_gross_exact

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without Triton
    triton = None
    tl = None
    libdevice = None
    _HAS_TRITON = False

NUM_MIXTURE_ATOMS: int = 20
NUM_SURV_QUANTILES: int = 19
_KKT_SINGLE_CTA_MAX_N: int = 4096


# ---------------------------------------------------------------------------
# Triton Kernels: 20-Atom CRPS_mix + FZ0 (Internal FP64 -> Strict FP32 I/O)
# ---------------------------------------------------------------------------

if _HAS_TRITON:
    # Zero-spill Blackwell sm_120/sm_121 configs (<= 4 FP64 elems/thread -> fast JIT + high occ)
    _CRPS_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_R": 8}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_R": 16}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_R": 32}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(
        configs=_CRPS_CONFIGS,
        key=["HAS_MASK", "USE_FZ0"],
    )
    @triton.jit
    def _crps_mix_fz0_fwd_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        mask_ptr,
        omega_ptr,
        out_ptr,
        R,
        CLAMP_VAL,
        FZ0_WEIGHT,
        FZ0_ALPHA,
        FZ0_C0,
        HAS_MASK: tl.constexpr,
        USE_FZ0: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_in_bounds = offs_r < R
        if HAS_MASK:
            r_valid = r_in_bounds & (tl.load(mask_ptr + offs_r, mask=r_in_bounds, other=0) != 0)
        else:
            r_valid = r_in_bounds

        offs_k = tl.arange(0, 32)
        k_is_surv = (offs_k >= 1) & (offs_k < 20)
        k_is_atom = offs_k < 20

        omega_k = tl.load(omega_ptr + (offs_k - 1), mask=k_is_surv, other=0.0).to(tl.float64)
        q_raw = tl.load(
            q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
            mask=r_valid[:, None] & k_is_surv[None, :],
            other=0.0,
        ).to(tl.float64)
        p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
        rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
        y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)

        clamp_f64 = tl.full([], CLAMP_VAL, dtype=tl.float64)
        p_c = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
        q_c = tl.minimum(tl.maximum(q_raw, -clamp_f64), clamp_f64)
        x_surv = libdevice.expm1(q_c)
        x_ruin = rec_raw - 1.0

        atoms = tl.where(
            offs_k[None, :] == 0, x_ruin[:, None], tl.where(k_is_surv[None, :], x_surv, 0.0)
        )
        masses = tl.where(
            offs_k[None, :] == 0,
            p_c[:, None],
            tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0),
        )

        # Term 1: sum_k m_k |x_k - y|
        term1 = tl.sum(masses * tl.abs(atoms - y_raw[:, None]), axis=1)

        # Exact O(20) cumsum fast-path for strictly increasing survivor quantiles (ZERO 20x loop!)
        # with automatic block fallback if any row has clamped/tied or unsorted quantiles.
        m_surv = tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0)
        x_surv_m = tl.where(k_is_surv[None, :], x_surv, 0.0)
        q_prev_ptr = q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 2)
        k_is_surv_gt1 = (offs_k >= 2) & (offs_k < 20)
        q_prev = tl.load(
            q_prev_ptr, mask=r_valid[:, None] & k_is_surv_gt1[None, :], other=-1e30
        ).to(tl.float64)
        q_prev_c = tl.minimum(tl.maximum(q_prev, -clamp_f64), clamp_f64)
        bad_order = r_valid[:, None] & k_is_surv_gt1[None, :] & (q_prev_c >= q_c)
        all_strict_inc = tl.sum(bad_order.to(tl.int32)) == 0

        if all_strict_inc:
            s_m_hi = tl.cumsum(m_surv, axis=1)
            s_m_lo = s_m_hi - m_surv
            s_mx_hi = tl.cumsum(m_surv * x_surv_m, axis=1)
            s_mx_lo = s_mx_hi - m_surv * x_surv_m
            s_mx_tot = tl.sum(m_surv * x_surv_m, axis=1)
            m_surv_tot = 1.0 - p_c

            e_abs_surv = (
                x_surv_m * (s_m_lo + s_m_hi - m_surv_tot[:, None])
                + (s_mx_tot[:, None] - s_mx_lo - s_mx_hi)
                + p_c[:, None] * tl.abs(x_surv_m - x_ruin[:, None])
            )
            e_abs_0 = tl.sum(m_surv * tl.abs(x_ruin[:, None] - x_surv_m), axis=1)
            term2 = 0.5 * (p_c * e_abs_0 + tl.sum(m_surv * e_abs_surv, axis=1))
            if USE_FZ0:
                c_lt_0 = tl.sum(
                    tl.where(k_is_surv[None, :] & (x_surv_m < x_ruin[:, None]), m_surv, 0.0), axis=1
                )
                c_lt_surv = s_m_lo + tl.where(x_ruin[:, None] <= x_surv_m, p_c[:, None], 0.0)
                c_lt = tl.where(
                    offs_k[None, :] == 0,
                    c_lt_0[:, None],
                    tl.where(k_is_surv[None, :], c_lt_surv, 0.0),
                )
            else:
                c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
        else:
            pair_abs_sum = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            for l_idx in range(20):
                sel_l = offs_k[None, :] == l_idx
                x_l = tl.sum(tl.where(sel_l, atoms, 0.0), axis=1)
                m_l = tl.sum(tl.where(sel_l, masses, 0.0), axis=1)
                pair_abs_sum += m_l[:, None] * tl.abs(atoms - x_l[:, None])
                if USE_FZ0:
                    l_before = (x_l[:, None] < atoms) | (
                        (x_l[:, None] == atoms) & (l_idx < offs_k[None, :])
                    )
                    c_lt += tl.where(l_before & k_is_atom[None, :], m_l[:, None], 0.0)
            term2 = 0.5 * tl.sum(masses * pair_abs_sum, axis=1)
        crps = tl.maximum(term1 - term2, 0.0)

        if USE_FZ0:
            alpha_f64 = tl.full([], FZ0_ALPHA, dtype=tl.float64)
            c0_f64 = tl.full([], FZ0_C0, dtype=tl.float64)
            fz0_w_f64 = tl.full([], FZ0_WEIGHT, dtype=tl.float64)

            c_le = c_lt + masses
            cand = k_is_atom[None, :] & ((c_le >= alpha_f64) | (c_le >= 1.0 - 1e-12))
            x_star = tl.min(tl.where(cand, atoms, 1e300), axis=1)
            k_star_i = tl.min(
                tl.where(cand & (atoms == x_star[:, None]), offs_k[None, :], 99), axis=1
            )
            k_star = k_star_i.to(tl.float64)

            is_before = k_is_atom[None, :] & (
                (atoms < x_star[:, None])
                | ((atoms == x_star[:, None]) & (offs_k[None, :].to(tl.float64) < k_star[:, None]))
            )
            var_loss = -x_star
            es_excess = tl.sum(tl.where(is_before, masses * (x_star[:, None] - atoms), 0.0), axis=1)
            es_loss = var_loss + es_excess / alpha_f64

            v_s = tl.maximum(var_loss + c0_f64, 1e-6)
            e_s = tl.maximum(es_loss + c0_f64, v_s)
            l_s = -y_raw + c0_f64
            exceed = l_s >= v_s
            ex_term = tl.where(exceed, (l_s - v_s) / (alpha_f64 * e_s), 0.0)
            fz0_val = tl.maximum(ex_term + (v_s / e_s) + libdevice.log(e_s) - 1.0, 0.0)
            total = crps + fz0_w_f64 * fz0_val
        else:
            total = crps

        out_val = tl.where(r_valid, total, 0.0).to(tl.float32)
        tl.store(out_ptr + offs_r, out_val, mask=r_in_bounds, eviction_policy="evict_first")

    @triton.autotune(
        configs=_CRPS_CONFIGS,
        key=["HAS_MASK", "USE_FZ0"],
    )
    @triton.jit
    def _crps_mix_fz0_bwd_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        mask_ptr,
        omega_ptr,
        grad_out_ptr,
        dq_ptr,
        dp_ptr,
        drec_ptr,
        R,
        CLAMP_VAL,
        FZ0_WEIGHT,
        FZ0_ALPHA,
        FZ0_C0,
        HAS_MASK: tl.constexpr,
        USE_FZ0: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_in_bounds = offs_r < R
        if HAS_MASK:
            r_valid = r_in_bounds & (tl.load(mask_ptr + offs_r, mask=r_in_bounds, other=0) != 0)
        else:
            r_valid = r_in_bounds

        offs_k = tl.arange(0, 32)
        k_is_surv = (offs_k >= 1) & (offs_k < 20)
        k_is_atom = offs_k < 20

        omega_k = tl.load(omega_ptr + (offs_k - 1), mask=k_is_surv, other=0.0).to(tl.float64)
        q_raw = tl.load(
            q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
            mask=r_valid[:, None] & k_is_surv[None, :],
            other=0.0,
        ).to(tl.float64)
        p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
        rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
        y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
        g_row = tl.load(grad_out_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)

        clamp_f64 = tl.full([], CLAMP_VAL, dtype=tl.float64)
        p_c = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
        p_in_range = (p_raw > 0.0) & (p_raw < 1.0)
        q_c = tl.minimum(tl.maximum(q_raw, -clamp_f64), clamp_f64)
        q_in_range = (q_raw > -clamp_f64) & (q_raw < clamp_f64)
        x_surv = libdevice.expm1(q_c)
        x_ruin = rec_raw - 1.0

        atoms = tl.where(
            offs_k[None, :] == 0, x_ruin[:, None], tl.where(k_is_surv[None, :], x_surv, 0.0)
        )
        masses = tl.where(
            offs_k[None, :] == 0,
            p_c[:, None],
            tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0),
        )

        diff_y = atoms - y_raw[:, None]
        abs_y = tl.abs(diff_y)
        sgn_y = tl.where(diff_y > 0.0, 1.0, tl.where(diff_y < 0.0, -1.0, 0.0))

        # Exact O(20) cumsum fast-path for strictly increasing survivor quantiles (ZERO 20x loop!)
        m_surv = tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0)
        x_surv_m = tl.where(k_is_surv[None, :], x_surv, 0.0)
        q_prev_ptr = q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 2)
        k_is_surv_gt1 = (offs_k >= 2) & (offs_k < 20)
        q_prev = tl.load(
            q_prev_ptr, mask=r_valid[:, None] & k_is_surv_gt1[None, :], other=-1e30
        ).to(tl.float64)
        q_prev_c = tl.minimum(tl.maximum(q_prev, -clamp_f64), clamp_f64)
        bad_order = r_valid[:, None] & k_is_surv_gt1[None, :] & (q_prev_c >= q_c)
        all_strict_inc = tl.sum(bad_order.to(tl.int32)) == 0

        if all_strict_inc:
            s_m_hi = tl.cumsum(m_surv, axis=1)
            s_m_lo = s_m_hi - m_surv
            s_mx_hi = tl.cumsum(m_surv * x_surv_m, axis=1)
            s_mx_lo = s_mx_hi - m_surv * x_surv_m
            s_mx_tot = tl.sum(m_surv * x_surv_m, axis=1)
            m_surv_tot = 1.0 - p_c

            sgn_j0 = tl.where(
                x_surv_m > x_ruin[:, None], 1.0, tl.where(x_surv_m < x_ruin[:, None], -1.0, 0.0)
            )
            e_sgn_surv = (s_m_lo + s_m_hi - m_surv_tot[:, None]) + p_c[:, None] * sgn_j0
            e_sgn_0 = tl.sum(m_surv * (-sgn_j0), axis=1)
            e_abs_surv = (
                x_surv_m * (s_m_lo + s_m_hi - m_surv_tot[:, None])
                + (s_mx_tot[:, None] - s_mx_lo - s_mx_hi)
                + p_c[:, None] * tl.abs(x_surv_m - x_ruin[:, None])
            )
            e_abs_0 = tl.sum(m_surv * tl.abs(x_ruin[:, None] - x_surv_m), axis=1)
            e_sgn = tl.where(
                offs_k[None, :] == 0,
                e_sgn_0[:, None],
                tl.where(k_is_surv[None, :], e_sgn_surv, 0.0),
            )
            e_abs = tl.where(
                offs_k[None, :] == 0,
                e_abs_0[:, None],
                tl.where(k_is_surv[None, :], e_abs_surv, 0.0),
            )
            if USE_FZ0:
                c_lt_0 = tl.sum(
                    tl.where(k_is_surv[None, :] & (x_surv_m < x_ruin[:, None]), m_surv, 0.0), axis=1
                )
                c_lt_surv = s_m_lo + tl.where(x_ruin[:, None] <= x_surv_m, p_c[:, None], 0.0)
                c_lt = tl.where(
                    offs_k[None, :] == 0,
                    c_lt_0[:, None],
                    tl.where(k_is_surv[None, :], c_lt_surv, 0.0),
                )
            else:
                c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
        else:
            e_abs = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            e_sgn = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            for l_idx in range(20):
                sel_l = offs_k[None, :] == l_idx
                x_l = tl.sum(tl.where(sel_l, atoms, 0.0), axis=1)
                m_l = tl.sum(tl.where(sel_l, masses, 0.0), axis=1)
                d_kl = atoms - x_l[:, None]
                e_abs += m_l[:, None] * tl.abs(d_kl)
                s_kl = tl.where(d_kl > 0.0, 1.0, tl.where(d_kl < 0.0, -1.0, 0.0))
                e_sgn += m_l[:, None] * s_kl
                if USE_FZ0:
                    l_before = (x_l[:, None] < atoms) | (
                        (x_l[:, None] == atoms) & (l_idx < offs_k[None, :])
                    )
                    c_lt += tl.where(l_before & k_is_atom[None, :], m_l[:, None], 0.0)

        # Exact CRPS_mix derivatives w.r.t. atoms x_k and masses m_k (gating clamp(crps, min=0))
        term1_b = tl.sum(masses * abs_y, axis=1)
        term2_b = 0.5 * tl.sum(masses * e_abs, axis=1)
        crps_pos = (term1_b - term2_b) > 0.0
        d_x = tl.where(k_is_atom[None, :] & crps_pos[:, None], masses * (sgn_y - e_sgn), 0.0)
        d_m = tl.where(k_is_atom[None, :] & crps_pos[:, None], abs_y - e_abs, 0.0)

        if USE_FZ0:
            alpha_f64 = tl.full([], FZ0_ALPHA, dtype=tl.float64)
            c0_f64 = tl.full([], FZ0_C0, dtype=tl.float64)
            fz0_w_f64 = tl.full([], FZ0_WEIGHT, dtype=tl.float64)

            c_le = c_lt + masses
            cand = k_is_atom[None, :] & ((c_le >= alpha_f64) | (c_le >= 1.0 - 1e-12))
            x_star = tl.min(tl.where(cand, atoms, 1e300), axis=1)
            k_star_i = tl.min(
                tl.where(cand & (atoms == x_star[:, None]), offs_k[None, :], 99), axis=1
            )
            is_kstar = k_is_atom[None, :] & (offs_k[None, :] == k_star_i[:, None])
            k_star = k_star_i.to(tl.float64)
            c_lt_star = tl.sum(tl.where(is_kstar, c_lt, 0.0), axis=1)

            is_before = k_is_atom[None, :] & (
                (atoms < x_star[:, None])
                | ((atoms == x_star[:, None]) & (offs_k[None, :].to(tl.float64) < k_star[:, None]))
            )
            var_loss = -x_star
            es_excess = tl.sum(tl.where(is_before, masses * (x_star[:, None] - atoms), 0.0), axis=1)
            es_loss = var_loss + es_excess / alpha_f64

            v_raw = var_loss + c0_f64
            e_raw = es_loss + c0_f64
            v_unclamped = v_raw > 1e-6
            v_s = tl.where(v_unclamped, v_raw, 1e-6)
            e_gt_v = e_raw > v_s
            e_s = tl.where(e_gt_v, e_raw, v_s)
            l_s = -y_raw + c0_f64
            exceed = l_s >= v_s

            # P0-1: Exact subgradient mask for forward tl.maximum(fz0_raw, 0.0)!
            ex_term = tl.where(exceed, (l_s - v_s) / (alpha_f64 * e_s), 0.0)
            fz0_raw = ex_term + (v_s / e_s) + libdevice.log(e_s) - 1.0
            fz0_pos = fz0_raw > 0.0

            ind_over_a = tl.where(exceed, 1.0 / alpha_f64, 0.0)
            num_es = v_s + tl.where(exceed, (l_s - v_s) / alpha_f64, 0.0)
            dfz_dvs = tl.where(fz0_pos, (1.0 - ind_over_a) / e_s, 0.0)
            dfz_des = tl.where(fz0_pos, (1.0 / e_s) - (num_es / (e_s * e_s)), 0.0)

            # Propagate through e_s = max(e_raw, v_s) and v_s = max(v_raw, 1e-6)
            dfz_de_raw = tl.where(e_gt_v, dfz_des, 0.0)
            dfz_dv_s_tot = dfz_dvs + tl.where(e_gt_v, 0.0, dfz_des)
            dfz_dv_raw = tl.where(v_unclamped, dfz_dv_s_tot, 0.0)

            rem_over_a = (alpha_f64 - c_lt_star) / alpha_f64
            d_x_fz0 = tl.where(
                is_before,
                -dfz_de_raw[:, None] * (masses / alpha_f64),
                tl.where(
                    is_kstar,
                    -dfz_dv_raw[:, None] - dfz_de_raw[:, None] * rem_over_a[:, None],
                    0.0,
                ),
            )
            d_m_fz0 = tl.where(
                is_before,
                dfz_de_raw[:, None] * ((x_star[:, None] - atoms) / alpha_f64),
                0.0,
            )
            d_x = d_x + fz0_w_f64 * d_x_fz0
            d_m = d_m + fz0_w_f64 * d_m_fz0

        # Chain rule to (quantiles_log, p_ruin, ruin_recovery_factor)
        dx_dq = tl.where(k_is_surv[None, :] & q_in_range, libdevice.exp(q_c), 0.0)
        dq_val = tl.where(r_valid[:, None], g_row[:, None] * d_x * dx_dq, 0.0).to(tl.float32)

        drec_k0 = tl.sum(tl.where(offs_k[None, :] == 0, d_x, 0.0), axis=1)
        drec_val = tl.where(r_valid, g_row * drec_k0, 0.0).to(tl.float32)

        dm_k0 = tl.sum(tl.where(offs_k[None, :] == 0, d_m, 0.0), axis=1)
        dm_surv_weighted = tl.sum(tl.where(k_is_surv[None, :], omega_k[None, :] * d_m, 0.0), axis=1)
        dp_raw = tl.where(p_in_range, g_row * (dm_k0 - dm_surv_weighted), 0.0)
        dp_val = tl.where(r_valid, dp_raw, 0.0).to(tl.float32)

        tl.store(
            dq_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
            dq_val,
            mask=r_in_bounds[:, None] & k_is_surv[None, :],
            eviction_policy="evict_first",
        )
        tl.store(dp_ptr + offs_r, dp_val, mask=r_in_bounds, eviction_policy="evict_first")
        tl.store(drec_ptr + offs_r, drec_val, mask=r_in_bounds, eviction_policy="evict_first")

    # -----------------------------------------------------------------------
    # Triton Kernels: Batched Register-Resident FP64 Box-Neutral KKT Solver
    # -----------------------------------------------------------------------

    @triton.jit
    def _solve_box_eq_1d_triton(z, lo, hi, free_mask, s_tgt):
        """Exact scale-invariant FP64 safeguarded Newton-bisection 1D box-equality solver (P0-3)."""
        pos_inf = tl.full([], float("inf"), dtype=tl.float64)
        neg_inf = tl.full([], -float("inf"), dtype=tl.float64)
        lo_sum = tl.sum(tl.where(free_mask, lo, 0.0), axis=0)
        hi_sum = tl.sum(tl.where(free_mask, hi, 0.0), axis=0)
        at_lo = s_tgt <= lo_sum
        at_hi = (~at_lo) & (s_tgt >= hi_sum)

        a_bp = z - hi
        b_bp = z - lo
        mu_lo = tl.min(tl.where(free_mask, a_bp, pos_inf), axis=0)
        mu_hi = tl.max(tl.where(free_mask, b_bp, neg_inf), axis=0)
        mu = 0.5 * mu_lo + 0.5 * mu_hi

        # Strictly scale-relative tolerances (ZERO 1.0 floor -> exact at gross_cap=0 & 1e-14!)
        abs_box_sum = tl.sum(tl.where(free_mask, tl.maximum(tl.abs(lo), tl.abs(hi)), 0.0), axis=0)
        z_abs_sum = tl.sum(tl.where(free_mask, tl.abs(z), 0.0), axis=0)
        z_abs_max = tl.max(tl.where(free_mask, tl.abs(z), 0.0), axis=0)

        it = 0
        done = at_lo | at_hi
        while (it < 128) & (~done):
            w_cur = tl.where(free_mask, tl.minimum(tl.maximum(z - mu, lo), hi), 0.0)
            s_cur = tl.sum(w_cur, axis=0)
            err = s_cur - s_tgt
            w_abs_sum = tl.sum(tl.abs(w_cur), axis=0)
            row_s_scale = tl.maximum(
                tl.abs(s_tgt), tl.minimum(abs_box_sum, tl.maximum(w_abs_sum, z_abs_sum))
            )
            tol_s = 1e-14 * row_s_scale
            mu_scale = tl.maximum(tl.maximum(tl.abs(mu_lo), tl.abs(mu_hi)), z_abs_max)
            converged = (tl.abs(err) <= tol_s) | ((mu_hi - mu_lo) <= 4e-16 * mu_scale)
            mu_lo = tl.where((~converged) & (err > 0.0), mu, mu_lo)
            mu_hi = tl.where((~converged) & (err <= 0.0), mu, mu_hi)
            act = free_mask & ((z - mu) > lo) & ((z - mu) < hi)
            n_act = tl.sum(act.to(tl.float64), axis=0)
            has_act = n_act > 0.5
            safe_n = tl.where(has_act, n_act, 1.0)
            mu_mid = 0.5 * mu_lo + 0.5 * mu_hi
            mu_newt = tl.where(has_act, mu + err / safe_n, mu_mid)
            use_newt = has_act & (mu_newt > mu_lo) & (mu_newt < mu_hi)
            mu_next = tl.where(use_newt, mu_newt, mu_mid)
            mu = tl.where(converged, mu, mu_next)
            done = converged
            it += 1

        w_iter = tl.where(free_mask, tl.minimum(tl.maximum(z - mu, lo), hi), 0.0)
        w_out = tl.where(
            at_lo,
            tl.where(free_mask, lo, 0.0),
            tl.where(at_hi, tl.where(free_mask, hi, 0.0), w_iter),
        )
        mu_out = tl.where(at_lo, mu_hi, tl.where(at_hi, mu_lo, mu))
        return w_out, mu_out

    @triton.jit
    def _kkt_box_neutral_fwd_kernel(
        z_ptr,
        lo_ptr,
        hi_ptr,
        tmask_ptr,
        tgt_ptr,
        gcap_ptr,
        w_ptr,
        state_ptr,
        need_lam_ptr,
        stride_zb,
        stride_zn,
        stride_lob,
        stride_lon,
        stride_hib,
        stride_hin,
        stride_tb,
        stride_tn,
        N,
        MARKET_NEUTRAL: tl.constexpr,
        HAS_TMASK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        b_idx = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        in_bounds = offs_n < N

        z = tl.load(z_ptr + b_idx * stride_zb + offs_n * stride_zn, mask=in_bounds, other=0.0).to(
            tl.float64
        )
        lo = tl.load(
            lo_ptr + b_idx * stride_lob + offs_n * stride_lon, mask=in_bounds, other=0.0
        ).to(tl.float64)
        hi_raw = tl.load(
            hi_ptr + b_idx * stride_hib + offs_n * stride_hin, mask=in_bounds, other=0.0
        ).to(tl.float64)
        hi = tl.maximum(hi_raw, lo)

        if HAS_TMASK:
            t_ok = (
                tl.load(tmask_ptr + b_idx * stride_tb + offs_n * stride_tn, mask=in_bounds, other=0)
                != 0
            )
            free_mask = in_bounds & t_ok & (hi > lo)
        else:
            free_mask = in_bounds & (hi > lo)

        tgt = tl.load(tgt_ptr + b_idx).to(tl.float64)
        gcap = tl.maximum(tl.load(gcap_ptr + b_idx).to(tl.float64), 0.0)

        has_free = tl.sum(free_mask.to(tl.int32), axis=0) > 0
        locked_w = tl.where(in_bounds & (~free_mask), lo, 0.0)
        locked_sum = tl.sum(locked_w, axis=0)
        locked_gross = tl.sum(tl.abs(locked_w), axis=0)

        s_free_raw = tgt - locked_sum
        g_free_raw = gcap - locked_gross

        lo_pos = tl.maximum(lo, 0.0)
        hi_pos = tl.maximum(hi, 0.0)
        lo_neg = tl.minimum(lo, 0.0)
        hi_neg = tl.minimum(hi, 0.0)

        free_lo_sum = tl.sum(tl.where(free_mask, lo, 0.0), axis=0)
        free_hi_sum = tl.sum(tl.where(free_mask, hi, 0.0), axis=0)
        free_lo_pos_sum = tl.sum(tl.where(free_mask, lo_pos, 0.0), axis=0)
        free_hi_pos_sum = tl.sum(tl.where(free_mask, hi_pos, 0.0), axis=0)
        free_lo_neg_sum = tl.sum(tl.where(free_mask, lo_neg, 0.0), axis=0)
        free_hi_neg_sum = tl.sum(tl.where(free_mask, hi_neg, 0.0), axis=0)

        min_abs_free = free_lo_pos_sum - free_hi_neg_sum
        g_free = tl.maximum(g_free_raw, min_abs_free)
        if MARKET_NEUTRAL:
            s_lo_eff = tl.maximum(free_lo_sum, 2.0 * free_lo_pos_sum - g_free)
            s_hi_eff = tl.minimum(free_hi_sum, g_free + 2.0 * free_hi_neg_sum)
            s_free = tl.minimum(tl.maximum(s_free_raw, s_lo_eff), s_hi_eff)
        else:
            s_free = tl.minimum(tl.maximum(s_free_raw, free_lo_sum), free_hi_sum)

        # Step 1: lambda == 0 primal solution
        if MARKET_NEUTRAL:
            w_free_0, _ = _solve_box_eq_1d_triton(z, lo, hi, free_mask, s_free)
            w_lam0 = tl.where(free_mask, w_free_0, lo)
            act_lam0 = free_mask & (w_lam0 > lo) & (w_lam0 < hi)
            pin_lo_lam0 = (~free_mask) | (free_mask & (~act_lam0) & (w_lam0 <= lo))
        else:
            w_lam0 = tl.where(free_mask, tl.minimum(tl.maximum(z, lo), hi), lo)
            act_lam0 = free_mask & (z > lo) & (z < hi)
            pin_lo_lam0 = (~free_mask) | (free_mask & (z <= lo))

        g_lam0 = tl.sum(tl.where(free_mask, tl.abs(w_lam0), 0.0), axis=0)
        gross_tol = tl.where(g_free > 0.0, 1e-15 * g_free, 0.0)
        need_lam = has_free & (g_lam0 > (g_free + gross_tol))

        # Step 2: lambda > 0 primal solution (executed only when gross constraint is active)
        if need_lam:
            if MARKET_NEUTRAL:
                p_tgt = tl.minimum(
                    tl.maximum(0.5 * (g_free + s_free), free_lo_pos_sum), free_hi_pos_sum
                )
                n_tgt = tl.minimum(
                    tl.maximum(0.5 * (s_free - g_free), free_lo_neg_sum), free_hi_neg_sum
                )
                w_pos, _ = _solve_box_eq_1d_triton(z, lo_pos, hi_pos, free_mask, p_tgt)
                w_neg, _ = _solve_box_eq_1d_triton(z, lo_neg, hi_neg, free_mask, n_tgt)
                w_star = tl.where(free_mask, w_pos + w_neg, lo)
                act_pos = free_mask & (w_pos > lo_pos) & (w_pos < hi_pos)
                act_neg = free_mask & (w_neg > lo_neg) & (w_neg < hi_neg)
            else:
                z_nonneg = z >= 0.0
                const_pos = z_nonneg & (hi <= 0.0)
                const_neg = (~z_nonneg) & (lo >= 0.0)
                a_abs = tl.where(
                    z_nonneg,
                    tl.where(const_pos, 0.0, z),
                    tl.where(const_neg, 0.0, -z),
                )
                lo_abs = tl.where(
                    z_nonneg,
                    tl.where(const_pos, -hi, lo_pos),
                    tl.where(const_neg, lo, -hi_neg),
                )
                hi_abs = tl.where(
                    z_nonneg,
                    tl.where(const_pos, -hi, hi),
                    tl.where(const_neg, lo, -lo),
                )
                lo_abs_sum = tl.sum(tl.where(free_mask, lo_abs, 0.0), axis=0)
                hi_abs_sum = tl.sum(tl.where(free_mask, hi_abs, 0.0), axis=0)
                g_tgt = tl.minimum(tl.maximum(g_free, lo_abs_sum), hi_abs_sum)
                mag_free, _ = _solve_box_eq_1d_triton(a_abs, lo_abs, hi_abs, free_mask, g_tgt)
                w_free_g = tl.where(
                    z_nonneg,
                    tl.where(const_pos, hi, mag_free),
                    tl.where(const_neg, lo, -mag_free),
                )
                w_star = tl.where(free_mask, w_free_g, lo)
                mag_int = free_mask & (mag_free > lo_abs) & (mag_free < hi_abs)
                act_pos = mag_int & z_nonneg & (~const_pos)
                act_neg = mag_int & (~z_nonneg) & (~const_neg)

            not_act = (~act_pos) & (~act_neg)
            pin_lo_pos = not_act & (
                ((~free_mask) & (lo > 0.0)) | (free_mask & (lo > 0.0) & (w_star <= lo))
            )
            pin_lo_neg = not_act & (
                ((~free_mask) & (lo < 0.0)) | (free_mask & (lo < 0.0) & (w_star <= lo))
            )
            pin_hi_pos = not_act & free_mask & (hi > 0.0) & (w_star >= hi)
            pin_hi_neg = not_act & free_mask & (hi < 0.0) & (w_star >= hi)

            st = tl.zeros([BLOCK_N], dtype=tl.int8)
            st = tl.where(act_pos, 1, st)
            st = tl.where(act_neg, 2, st)
            st = tl.where(pin_lo_pos, 3, st)
            st = tl.where(pin_lo_neg, 4, st)
            st = tl.where(pin_hi_pos, 5, st)
            st = tl.where(pin_hi_neg, 6, st)
            need_lam_i8 = tl.full([], 1, dtype=tl.int8)
        else:
            w_star = w_lam0
            st = tl.where(act_lam0, 1, tl.where(pin_lo_lam0, 2, 3)).to(tl.int8)
            need_lam_i8 = tl.full([], 0, dtype=tl.int8)

        tl.store(w_ptr + b_idx * N + offs_n, w_star.to(tl.float32), mask=in_bounds)
        tl.store(state_ptr + b_idx * N + offs_n, st, mask=in_bounds)
        tl.store(need_lam_ptr + b_idx, need_lam_i8)

    @triton.jit
    def _kkt_box_neutral_bwd_kernel(
        g_ptr,
        state_ptr,
        need_lam_ptr,
        gz_ptr,
        glo_ptr,
        ghi_ptr,
        gtgt_ptr,
        ggcap_ptr,
        N,
        MARKET_NEUTRAL: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        b_idx = tl.program_id(0)
        offs_n = tl.arange(0, BLOCK_N)
        in_bounds = offs_n < N

        g = tl.load(g_ptr + b_idx * N + offs_n, mask=in_bounds, other=0.0).to(tl.float64)
        st = tl.load(state_ptr + b_idx * N + offs_n, mask=in_bounds, other=0)
        need_lam = tl.load(need_lam_ptr + b_idx) != 0

        if need_lam:
            act_pos = in_bounds & (st == 1)
            act_neg = in_bounds & (st == 2)
            pin_lo_pos = in_bounds & (st == 3)
            pin_lo_neg = in_bounds & (st == 4)
            pin_hi_pos = in_bounds & (st == 5)
            pin_hi_neg = in_bounds & (st == 6)

            if MARKET_NEUTRAL:
                cnt_p = tl.sum(act_pos.to(tl.float64), axis=0)
                cnt_n = tl.sum(act_neg.to(tl.float64), axis=0)
                g_bar_p = tl.where(
                    cnt_p > 0.5,
                    tl.sum(tl.where(act_pos, g, 0.0), axis=0) / tl.maximum(cnt_p, 1.0),
                    0.0,
                )
                g_bar_n = tl.where(
                    cnt_n > 0.5,
                    tl.sum(tl.where(act_neg, g, 0.0), axis=0) / tl.maximum(cnt_n, 1.0),
                    0.0,
                )
                gz = tl.where(act_pos, g - g_bar_p, tl.where(act_neg, g - g_bar_n, 0.0))
                glo = tl.where(pin_lo_pos, g - g_bar_p, tl.where(pin_lo_neg, g - g_bar_n, 0.0))
                ghi = tl.where(pin_hi_pos, g - g_bar_p, tl.where(pin_hi_neg, g - g_bar_n, 0.0))
                gtgt = 0.5 * g_bar_p + 0.5 * g_bar_n
                ggcap = 0.5 * g_bar_p - 0.5 * g_bar_n
            else:
                act_any = act_pos | act_neg
                sgn_any = act_pos.to(tl.float64) - act_neg.to(tl.float64)
                cnt_any = tl.sum(act_any.to(tl.float64), axis=0)
                g_bar_s = tl.where(
                    cnt_any > 0.5,
                    tl.sum(tl.where(act_any, g * sgn_any, 0.0), axis=0) / tl.maximum(cnt_any, 1.0),
                    0.0,
                )
                gz = tl.where(act_any, g - sgn_any * g_bar_s, 0.0)
                glo = tl.where(pin_lo_pos, g - g_bar_s, tl.where(pin_lo_neg, g + g_bar_s, 0.0))
                ghi = tl.where(pin_hi_pos, g - g_bar_s, tl.where(pin_hi_neg, g + g_bar_s, 0.0))
                gtgt = tl.full([], 0.0, dtype=tl.float64)
                ggcap = g_bar_s
        else:
            act_0 = in_bounds & (st == 1)
            pin_lo_0 = in_bounds & (st == 2)
            pin_hi_0 = in_bounds & (st == 3)
            if MARKET_NEUTRAL:
                cnt_0 = tl.sum(act_0.to(tl.float64), axis=0)
                g_bar_0 = tl.where(
                    cnt_0 > 0.5,
                    tl.sum(tl.where(act_0, g, 0.0), axis=0) / tl.maximum(cnt_0, 1.0),
                    0.0,
                )
                gz = tl.where(act_0, g - g_bar_0, 0.0)
                glo = tl.where(pin_lo_0, g - g_bar_0, 0.0)
                ghi = tl.where(pin_hi_0, g - g_bar_0, 0.0)
                gtgt = g_bar_0
                ggcap = tl.full([], 0.0, dtype=tl.float64)
            else:
                gz = tl.where(act_0, g, 0.0)
                glo = tl.where(pin_lo_0, g, 0.0)
                ghi = tl.where(pin_hi_0, g, 0.0)
                gtgt = tl.full([], 0.0, dtype=tl.float64)
                ggcap = tl.full([], 0.0, dtype=tl.float64)

        tl.store(gz_ptr + b_idx * N + offs_n, gz.to(tl.float32), mask=in_bounds)
        tl.store(glo_ptr + b_idx * N + offs_n, glo.to(tl.float32), mask=in_bounds)
        tl.store(ghi_ptr + b_idx * N + offs_n, ghi.to(tl.float32), mask=in_bounds)
        tl.store(gtgt_ptr + b_idx, gtgt.to(tl.float32))
        tl.store(ggcap_ptr + b_idx, ggcap.to(tl.float32))


# ---------------------------------------------------------------------------
# Independent FP64 Reference Oracles (Differentiable PyTorch)
# ---------------------------------------------------------------------------


def crps_mix_fz0_fp64_reference(
    quantiles_log: Tensor,
    p_ruin: Tensor,
    ruin_recovery_factor: Tensor,
    target_simple: Tensor,
    *,
    mask_valid: Tensor | None = None,
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
    expm1_log_clamp: float = 10.0,
    fz0_weight: float = 0.0,
    fz0_alpha: float = 0.05,
    fz0_l_min: float = -10.0,
    reduction: Literal["mean", "none"] = "mean",
) -> Tensor:
    """Independent exact IEEE FP64 reference oracle for 20-atom ``CRPS_mix + FZ0``."""
    assert_strict_ieee_fp32_runtime(quantiles_log.device)
    q64 = _assert_ieee_float_oracle_tensor(quantiles_log, "quantiles_log").to(dtype=torch.float64)
    p64_raw = _assert_ieee_float_oracle_tensor(p_ruin, "p_ruin").to(
        device=q64.device, dtype=torch.float64
    )
    rec64 = _assert_ieee_float_oracle_tensor(ruin_recovery_factor, "ruin_recovery_factor").to(
        device=q64.device, dtype=torch.float64
    )
    y64 = _assert_ieee_float_oracle_tensor(target_simple, "target_simple").to(
        device=q64.device, dtype=torch.float64
    )
    prefix = q64.shape[:-1]
    if int(q64.shape[-1]) != NUM_SURV_QUANTILES:
        raise ValueError(f"Expected {NUM_SURV_QUANTILES} quantiles, got shape {tuple(q64.shape)}")
    if p64_raw.shape != prefix or rec64.shape != prefix or y64.shape != prefix:
        raise ValueError(
            "Shape mismatch across quantiles_log, p_ruin, ruin_recovery_factor, target_simple"
        )

    # P1-1: Sanitize q, p, rec, AND y on masked-out rows BEFORE clamp/expm1 so NaN never bleeds!
    if mask_valid is not None:
        m_bool = _assert_bool_mask(mask_valid, tuple(prefix), "mask_valid").to(device=q64.device)
        m_q = m_bool.unsqueeze(-1)
        q_safe = torch.where(m_q, q64, torch.zeros_like(q64))
        p_safe = torch.where(m_bool, p64_raw, torch.zeros_like(p64_raw)).clamp(0.0, 1.0)
        rec_safe = torch.where(m_bool, rec64, torch.zeros_like(rec64))
        y_safe = torch.where(m_bool, y64, torch.zeros_like(y64))
    else:
        m_bool = torch.ones(prefix, device=q64.device, dtype=torch.bool)
        q_safe = q64
        p_safe = p64_raw.clamp(0.0, 1.0)
        rec_safe = rec64
        y_safe = y64

    omega = torch.tensor(
        compute_canonical_quadrature_weights(quantile_levels),
        device=q64.device,
        dtype=torch.float64,
    )
    x_ruin = (rec_safe - 1.0).unsqueeze(-1)
    x_surv = torch.expm1(
        torch.clamp(q_safe, min=-float(expm1_log_clamp), max=float(expm1_log_clamp))
    )
    atoms = torch.cat([x_ruin, x_surv], dim=-1)  # (..., 20)
    masses = torch.cat([p_safe.unsqueeze(-1), (1.0 - p_safe).unsqueeze(-1) * omega], dim=-1)

    term1 = (masses * torch.abs(atoms - y_safe.unsqueeze(-1))).sum(dim=-1)
    pair_dist = torch.abs(atoms.unsqueeze(-1) - atoms.unsqueeze(-2))
    pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)
    term2 = 0.5 * (pair_mass * pair_dist).sum(dim=(-1, -2))
    crps = torch.clamp(term1 - term2, min=0.0)

    if float(fz0_weight) > 0.0:
        alpha = float(fz0_alpha)
        c0 = 1.0 - float(fz0_l_min)
        # Stable ascending sort on atoms to compute exact discrete-atom VaR_alpha and ES_alpha
        order = torch.argsort(atoms.detach(), dim=-1, stable=True)
        a_s = torch.gather(atoms, dim=-1, index=order)
        m_s = torch.gather(masses, dim=-1, index=order)
        c_le = torch.cumsum(m_s, dim=-1)
        cand = (c_le >= alpha) | (c_le >= 1.0 - 1e-12)
        kstar_pos = torch.argmax(cand.to(dtype=torch.int64), dim=-1, keepdim=True)
        idx_pos = torch.arange(NUM_MIXTURE_ATOMS, device=q64.device, dtype=torch.int64)
        is_kstar = idx_pos == kstar_pos
        # Exact indicator selection (differentiable through a_s and m_s!)
        kstar_f = is_kstar.to(dtype=torch.float64)
        x_star = (a_s * kstar_f).sum(dim=-1)  # (...)
        # Atoms strictly before k* in sorted order
        is_before = idx_pos < kstar_pos
        var_loss = -x_star
        es_excess = (
            torch.where(is_before, m_s * (x_star.unsqueeze(-1) - a_s), torch.zeros_like(a_s))
        ).sum(dim=-1)
        es_loss = var_loss + es_excess / alpha

        v_s = torch.clamp(var_loss + c0, min=1e-6)
        e_s = torch.maximum(es_loss + c0, v_s)
        l_s = -y_safe + c0
        exceed = l_s >= v_s
        ex_term = torch.where(exceed, (l_s - v_s) / (alpha * e_s), torch.zeros_like(l_s))
        fz0 = torch.clamp(ex_term + (v_s / e_s) + torch.log(e_s) - 1.0, min=0.0)
        elem = crps + float(fz0_weight) * fz0
    else:
        elem = crps

    elem = torch.where(m_bool, elem, torch.zeros_like(elem))
    if reduction == "none":
        return elem
    mf = m_bool.to(dtype=torch.float64)
    denom = mf.sum()
    if float(denom.item()) == 0.0:
        return (elem * 0.0).sum()
    return (elem * mf).sum() / denom


# ---------------------------------------------------------------------------
# Autograd Functions Wrapping Pure IEEE FP32 Blackwell Triton Kernels
# ---------------------------------------------------------------------------


class _FusedCRPSMixFZ0Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_flat: Tensor,
        p_flat: Tensor,
        rec_flat: Tensor,
        y_flat: Tensor,
        mask_flat: Tensor | None,
        omega_dev: Tensor,
        expm1_log_clamp: float,
        fz0_weight: float,
        fz0_alpha: float,
        fz0_c0: float,
    ) -> Tensor:
        q_c = q_flat.contiguous()
        p_c = p_flat.contiguous()
        rec_c = rec_flat.contiguous()
        y_c = y_flat.contiguous()
        n_rows = int(q_c.shape[0])
        out = torch.empty((n_rows,), device=q_c.device, dtype=torch.float32)

        has_mask = mask_flat is not None
        if has_mask:
            assert mask_flat is not None
            mask_i8 = mask_flat.to(device=q_c.device, dtype=torch.int8).contiguous()
        else:
            mask_i8 = torch.empty((1,), device=q_c.device, dtype=torch.int8)

        use_fz0 = float(fz0_weight) > 0.0

        if n_rows > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_rows, meta["BLOCK_R"]),)

            _crps_mix_fz0_fwd_kernel[_grid](
                q_c,
                p_c,
                rec_c,
                y_c,
                mask_i8,
                omega_dev,
                out,
                R=n_rows,
                CLAMP_VAL=float(expm1_log_clamp),
                FZ0_WEIGHT=float(fz0_weight),
                FZ0_ALPHA=float(fz0_alpha),
                FZ0_C0=float(fz0_c0),
                HAS_MASK=has_mask,
                USE_FZ0=use_fz0,
            )

        ctx.save_for_backward(q_c, p_c, rec_c, y_c, mask_i8, omega_dev)
        ctx.has_mask = has_mask
        ctx.expm1_log_clamp = float(expm1_log_clamp)
        ctx.fz0_weight = float(fz0_weight)
        ctx.fz0_alpha = float(fz0_alpha)
        ctx.fz0_c0 = float(fz0_c0)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        q_c, p_c, rec_c, y_c, mask_i8, omega_dev = ctx.saved_tensors
        g_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        n_rows = int(q_c.shape[0])

        dq = torch.empty_like(q_c)
        dp = torch.empty_like(p_c)
        drec = torch.empty_like(rec_c)

        if n_rows > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_rows, meta["BLOCK_R"]),)

            _crps_mix_fz0_bwd_kernel[_grid](
                q_c,
                p_c,
                rec_c,
                y_c,
                mask_i8,
                omega_dev,
                g_c,
                dq,
                dp,
                drec,
                R=n_rows,
                CLAMP_VAL=ctx.expm1_log_clamp,
                FZ0_WEIGHT=ctx.fz0_weight,
                FZ0_ALPHA=ctx.fz0_alpha,
                FZ0_C0=ctx.fz0_c0,
                HAS_MASK=ctx.has_mask,
                USE_FZ0=(ctx.fz0_weight > 0.0),
            )

        return (
            dq if ctx.needs_input_grad[0] else None,
            dp if ctx.needs_input_grad[1] else None,
            drec if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _FusedBoxNeutralKKTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        z2d: Tensor,
        lo2d: Tensor,
        hi2d: Tensor,
        tgt1d: Tensor,
        gcap1d: Tensor,
        tmask2d: Tensor | None,
        market_neutral: bool,
    ) -> Tensor:
        z_c = z2d.contiguous()
        lo_c = lo2d.contiguous()
        hi_c = hi2d.contiguous()
        tgt_c = tgt1d.contiguous()
        gcap_c = gcap1d.contiguous()
        bsz, n_assets = z_c.shape
        block_n = max(16, int(triton.next_power_of_2(n_assets)))
        num_warps = 4 if block_n <= 512 else (8 if block_n <= 2048 else 16)

        w_out = torch.empty_like(z_c)
        state = torch.empty((bsz, n_assets), device=z_c.device, dtype=torch.int8)
        need_lam = torch.empty((bsz,), device=z_c.device, dtype=torch.int8)

        has_tmask = tmask2d is not None
        if has_tmask:
            assert tmask2d is not None
            tm_i8 = tmask2d.to(device=z_c.device, dtype=torch.int8).contiguous()
            stride_tb, stride_tn = tm_i8.stride(0), tm_i8.stride(1)
        else:
            tm_i8 = torch.empty((1, 1), device=z_c.device, dtype=torch.int8)
            stride_tb, stride_tn = 0, 0

        if bsz > 0 and n_assets > 0:
            _kkt_box_neutral_fwd_kernel[(bsz,)](
                z_c,
                lo_c,
                hi_c,
                tm_i8,
                tgt_c,
                gcap_c,
                w_out,
                state,
                need_lam,
                z_c.stride(0),
                z_c.stride(1),
                lo_c.stride(0),
                lo_c.stride(1),
                hi_c.stride(0),
                hi_c.stride(1),
                stride_tb,
                stride_tn,
                N=n_assets,
                MARKET_NEUTRAL=bool(market_neutral),
                HAS_TMASK=has_tmask,
                BLOCK_N=block_n,
                num_warps=num_warps,
            )

        ctx.save_for_backward(state, need_lam)
        ctx.market_neutral = bool(market_neutral)
        ctx.block_n = block_n
        ctx.num_warps = num_warps
        return w_out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        state, need_lam = ctx.saved_tensors
        g_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        bsz, n_assets = g_c.shape

        gz = torch.empty_like(g_c)
        glo = torch.empty_like(g_c)
        ghi = torch.empty_like(g_c)
        gtgt = torch.empty((bsz,), device=g_c.device, dtype=torch.float32)
        ggcap = torch.empty((bsz,), device=g_c.device, dtype=torch.float32)

        if bsz > 0 and n_assets > 0:
            _kkt_box_neutral_bwd_kernel[(bsz,)](
                g_c,
                state,
                need_lam,
                gz,
                glo,
                ghi,
                gtgt,
                ggcap,
                N=n_assets,
                MARKET_NEUTRAL=ctx.market_neutral,
                BLOCK_N=ctx.block_n,
                num_warps=ctx.num_warps,
            )

        return (
            gz if ctx.needs_input_grad[0] else None,
            glo if ctx.needs_input_grad[1] else None,
            ghi if ctx.needs_input_grad[2] else None,
            gtgt if ctx.needs_input_grad[3] else None,
            ggcap if ctx.needs_input_grad[4] else None,
            None,
            None,
        )


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def fused_crps_mix_fz0_loss_fp32(
    quantiles_log: Tensor,
    p_ruin: Tensor,
    ruin_recovery_factor: Tensor,
    target_simple: Tensor,
    *,
    mask_valid: Tensor | None = None,
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
    expm1_log_clamp: float = 10.0,
    fz0_weight: float = 0.0,
    fz0_alpha: float = 0.05,
    fz0_l_min: float = -10.0,
    reduction: Literal["mean", "none"] = "mean",
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Single-pass fused pure IEEE FP32 20-atom ``CRPS_mix + FZ0`` loss with analytical backward."""
    q = _assert_strict_fp32_tensor(quantiles_log, "quantiles_log")
    p = _assert_strict_fp32_tensor(p_ruin, "p_ruin")
    rec = _assert_strict_fp32_tensor(ruin_recovery_factor, "ruin_recovery_factor")
    y = _assert_strict_fp32_tensor(target_simple, "target_simple")
    assert_strict_ieee_fp32_runtime(q.device)

    if not (q.device == p.device == rec.device == y.device):
        raise ValueError("All tensor arguments must reside on the same device")
    if q.ndim < 1 or int(q.shape[-1]) != NUM_SURV_QUANTILES:
        raise ValueError(f"quantiles_log must end with {NUM_SURV_QUANTILES}, got {tuple(q.shape)}")
    prefix = q.shape[:-1]
    if p.shape != prefix or rec.shape != prefix or y.shape != prefix:
        raise ValueError(
            f"Shape mismatch: quantiles prefix={tuple(prefix)}, p_ruin={tuple(p.shape)}, "
            f"rec={tuple(rec.shape)}, target={tuple(y.shape)}"
        )
    if len(quantile_levels) != NUM_SURV_QUANTILES:
        raise ValueError(
            f"Expected {NUM_SURV_QUANTILES} quantile levels, got {len(quantile_levels)}"
        )
    if (
        isinstance(expm1_log_clamp, bool)
        or not math.isfinite(float(expm1_log_clamp))
        or float(expm1_log_clamp) <= 0.0
    ):
        raise ValueError(f"expm1_log_clamp must be finite > 0, got {expm1_log_clamp!r}")
    if (
        isinstance(fz0_weight, bool)
        or not math.isfinite(float(fz0_weight))
        or float(fz0_weight) < 0.0
    ):
        raise ValueError(f"fz0_weight must be finite >= 0, got {fz0_weight!r}")
    if isinstance(fz0_alpha, bool) or not (0.0 < float(fz0_alpha) < 1.0):
        raise ValueError(f"fz0_alpha must lie in (0, 1), got {fz0_alpha!r}")
    if isinstance(fz0_l_min, bool) or not math.isfinite(float(fz0_l_min)):
        raise ValueError(f"fz0_l_min must be finite, got {fz0_l_min!r}")
    if reduction not in ("mean", "none"):
        raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean' or 'none'")
    if not isinstance(check_finite, bool):
        raise TypeError("check_finite must be strict bool")

    if mask_valid is not None:
        mask_valid = _assert_bool_mask(mask_valid, tuple(prefix), "mask_valid")
        if mask_valid.device != q.device:
            raise ValueError(f"mask_valid device {mask_valid.device} != q device {q.device}")

    if check_finite and y.numel() > 0:
        if mask_valid is not None:
            m_q = mask_valid.unsqueeze(-1)
            ok = (
                bool(torch.where(m_q, torch.isfinite(q), True).all().item())
                and bool(torch.where(mask_valid, torch.isfinite(p), True).all().item())
                and bool(torch.where(mask_valid, torch.isfinite(rec), True).all().item())
                and bool(torch.where(mask_valid, torch.isfinite(y), True).all().item())
            )
        else:
            ok = (
                bool(torch.isfinite(q).all().item())
                and bool(torch.isfinite(p).all().item())
                and bool(torch.isfinite(rec).all().item())
                and bool(torch.isfinite(y).all().item())
            )
        if not ok:
            raise ValueError("NON-FINITE active input passed to fused_crps_mix_fz0_loss_fp32")

    eff_backend = _resolve_backend(backend, q.device)
    if eff_backend == "cpu":
        out64 = crps_mix_fz0_fp64_reference(
            q,
            p,
            rec,
            y,
            mask_valid=mask_valid,
            quantile_levels=quantile_levels,
            expm1_log_clamp=float(expm1_log_clamp),
            fz0_weight=float(fz0_weight),
            fz0_alpha=float(fz0_alpha),
            fz0_l_min=float(fz0_l_min),
            reduction=reduction,
        )
        return _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))

    n_rows = int(y.numel())
    q_flat = q.reshape(n_rows, NUM_SURV_QUANTILES)
    p_flat = p.reshape(n_rows)
    rec_flat = rec.reshape(n_rows)
    y_flat = y.reshape(n_rows)
    mask_flat = mask_valid.reshape(n_rows) if mask_valid is not None else None

    omega_dev = torch.tensor(
        compute_canonical_quadrature_weights(quantile_levels),
        device=q.device,
        dtype=torch.float64,
    )
    elem_flat = _FusedCRPSMixFZ0Fn.apply(
        q_flat,
        p_flat,
        rec_flat,
        y_flat,
        mask_flat,
        omega_dev,
        float(expm1_log_clamp),
        float(fz0_weight),
        float(fz0_alpha),
        1.0 - float(fz0_l_min),
    )
    elem = elem_flat.reshape(prefix)
    if reduction == "none":
        return elem

    if n_rows == 0:
        return _attach_strict_fp32_backward_guard((elem * 0.0).sum())
    if mask_valid is not None:
        denom = mask_valid.to(dtype=torch.float64).sum()
        if float(denom.item()) == 0.0:
            return _attach_strict_fp32_backward_guard((elem * 0.0).sum())
        return (elem.to(dtype=torch.float64).sum() / denom).to(dtype=torch.float32)
    return (elem.to(dtype=torch.float64).sum() / float(n_rows)).to(dtype=torch.float32)


def fused_box_neutral_kkt_proj_fp32(
    z: Tensor,
    lo: Tensor,
    hi: Tensor,
    *,
    market_neutral: bool = True,
    target_sum: Tensor | float = 0.0,
    gross_cap: Tensor | float = 1.0,
    tradable_mask: Tensor | None = None,
    strict_feasibility: bool = True,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Batched pure IEEE FP32 (internal FP64) box-neutral-gross KKT projection + implicit bwd.

    Matches ``sota_decision_models.project_box_neutral_gross_exact`` in both forward primal
    solution and exact active-set implicit KKT cotangent backward.
    """
    z = _assert_strict_fp32_tensor(z, "z")
    lo = _assert_strict_fp32_tensor(lo, "lo")
    hi = _assert_strict_fp32_tensor(hi, "hi")
    assert_strict_ieee_fp32_runtime(z.device)
    if not (z.device == lo.device == hi.device):
        raise ValueError("z, lo, hi must reside on the same device")
    if z.ndim < 1 or not (z.shape == lo.shape == hi.shape):
        raise ValueError(
            f"z, lo, hi must share shape with ndim>=1, got {z.shape}, {lo.shape}, {hi.shape}"
        )

    if (
        not isinstance(market_neutral, bool)
        or not isinstance(strict_feasibility, bool)
        or not isinstance(check_finite, bool)
    ):
        raise TypeError("market_neutral, strict_feasibility, and check_finite must be strict bool")

    orig_shape = z.shape
    n_assets = int(orig_shape[-1])
    bsz = math.prod(int(d) for d in orig_shape[:-1])
    z2d = z.reshape(bsz, n_assets)
    lo2d = lo.reshape(bsz, n_assets)
    hi2d = hi.reshape(bsz, n_assets)
    dev = z.device

    if isinstance(target_sum, Tensor):
        tgt = _assert_strict_fp32_tensor(target_sum, "target_sum")
        if tgt.device != dev:
            raise ValueError(f"target_sum device {tgt.device} != z device {dev}")
        if tgt.ndim == 0:
            tgt1d = tgt.expand(bsz)
        elif tuple(tgt.shape) == tuple(orig_shape[:-1]):
            tgt1d = tgt.reshape(bsz)
        else:
            raise ValueError(
                f"target_sum shape {tuple(tgt.shape)} != expected scalar or "
                f"{tuple(orig_shape[:-1])}"
            )
    else:
        if (
            isinstance(target_sum, bool)
            or not isinstance(target_sum, (int, float))
            or not math.isfinite(float(target_sum))
        ):
            raise ValueError(f"target_sum must be finite float, got {target_sum!r}")
        tgt1d = torch.full((bsz,), float(target_sum), device=dev, dtype=torch.float32)

    if isinstance(gross_cap, Tensor):
        gcap = _assert_strict_fp32_tensor(gross_cap, "gross_cap")
        if gcap.device != dev:
            raise ValueError(f"gross_cap device {gcap.device} != z device {dev}")
        if gcap.ndim == 0:
            gcap1d = gcap.expand(bsz)
        elif tuple(gcap.shape) == tuple(orig_shape[:-1]):
            gcap1d = gcap.reshape(bsz)
        else:
            raise ValueError(
                f"gross_cap shape {tuple(gcap.shape)} != expected scalar or "
                f"{tuple(orig_shape[:-1])}"
            )
    else:
        if (
            isinstance(gross_cap, bool)
            or not isinstance(gross_cap, (int, float))
            or not math.isfinite(float(gross_cap))
        ):
            raise ValueError(f"gross_cap must be finite float, got {gross_cap!r}")
        gcap1d = torch.full((bsz,), float(gross_cap), device=dev, dtype=torch.float32)

    tmask2d: Tensor | None = None
    if tradable_mask is not None:
        tmask_checked = _assert_bool_mask(tradable_mask, tuple(orig_shape), "tradable_mask")
        if tmask_checked.device != dev:
            raise ValueError(f"tradable_mask device {tmask_checked.device} != z device {dev}")
        tmask2d = tmask_checked.reshape(bsz, n_assets)

    eff_backend = _resolve_backend(backend, dev)
    if bsz == 0 or n_assets == 0:
        if check_finite and bsz > 0:
            bad_s = ~(torch.isfinite(tgt1d).all() & torch.isfinite(gcap1d).all())
            if bool(bad_s.item()):
                raise ValueError("NON-FINITE inputs passed to fused_box_neutral_kkt_proj_fp32")
        if strict_feasibility and bsz > 0:
            bad_g = (gcap1d.to(torch.float64) < -1e-12).any()
            bad_t = (
                (tgt1d.to(torch.float64).abs() > 1e-12).any()
                if market_neutral
                else torch.tensor(False, device=dev)
            )
            if bool((bad_g | bad_t).item()):
                raise ValueError("JOINT_CONSTRAINTS_INFEASIBLE on empty asset slice")
        empty_out = z * 0.0 + (lo.sum() + hi.sum() + tgt1d.sum() + gcap1d.sum()) * 0.0
        return _attach_strict_fp32_backward_guard(empty_out)

    # P1-3 + P2-2: Decouple strict_feasibility (1e-12 FP64 tol) from check_finite, AND coalesce
    # all device checks into ONE single host-device sync on the valid fast path (0 syncs if both
    # check_finite=False and strict_feasibility=False)!
    need_triton = eff_backend == "triton" and n_assets <= _KKT_SINGLE_CTA_MAX_N
    if check_finite or (need_triton and strict_feasibility):
        with torch.no_grad():
            false_t = torch.tensor(False, device=dev, dtype=torch.bool)
            nonfin_t = false_t
            if check_finite:
                nonfin_t = ~(
                    torch.isfinite(z2d).all()
                    & torch.isfinite(lo2d).all()
                    & torch.isfinite(hi2d).all()
                    & torch.isfinite(tgt1d).all()
                    & torch.isfinite(gcap1d).all()
                )
            lo_chk = lo2d.to(torch.float64)
            hi_raw_chk = hi2d.to(torch.float64)
            gcap_chk = gcap1d.to(torch.float64)
            tgt_chk = tgt1d.to(torch.float64)
            feas_tol = 1e-12

            bad_box_t = (
                (lo_chk > hi_raw_chk).any()
                if strict_feasibility
                else ((lo_chk > hi_raw_chk + 1e-6).any() if check_finite else false_t)
            )
            bad_gneg_t = (
                (gcap_chk < -feas_tol).any()
                if strict_feasibility
                else ((gcap_chk < -1e-6).any() if check_finite else false_t)
            )
            infeas_gross_t = false_t
            infeas_neut_t = false_t
            if need_triton and strict_feasibility:
                hi_chk = torch.maximum(hi_raw_chk, lo_chk)
                free_m = (tmask2d & (hi_chk > lo_chk)) if tmask2d is not None else (hi_chk > lo_chk)
                has_free_m = free_m.any(dim=-1, keepdim=True)
                z0 = torch.zeros_like(lo_chk)
                lock_w = torch.where(free_m, z0, lo_chk)
                s_rem = tgt_chk.unsqueeze(-1) - lock_w.sum(dim=-1, keepdim=True)
                g_rem = torch.clamp(gcap_chk, min=0.0).unsqueeze(-1) - lock_w.abs().sum(
                    dim=-1, keepdim=True
                )
                lo_pos = torch.clamp(lo_chk, min=0.0)
                hi_neg = torch.clamp(hi_chk, max=0.0)
                fl_s = torch.where(free_m, lo_chk, z0).sum(dim=-1, keepdim=True)
                fh_s = torch.where(free_m, hi_chk, z0).sum(dim=-1, keepdim=True)
                flp_s = torch.where(free_m, lo_pos, z0).sum(dim=-1, keepdim=True)
                fhn_s = torch.where(free_m, hi_neg, z0).sum(dim=-1, keepdim=True)
                min_abs = flp_s - fhn_s
                infeas_gross_t = (g_rem < (min_abs - feas_tol)).any()
                if market_neutral:
                    min_g_for_s = torch.maximum(
                        2.0 * flp_s - s_rem,
                        s_rem - 2.0 * fhn_s,
                    )
                    infeas_neut_t = (
                        (s_rem < (fl_s - feas_tol))
                        | (s_rem > (fh_s + feas_tol))
                        | (g_rem < (min_g_for_s - feas_tol))
                        | ((~has_free_m) & (s_rem.abs() > feas_tol))
                    ).any()

            # Single combined GPU->CPU sync for all 5 validation flags!
            err_mask = torch.stack([nonfin_t, bad_box_t, bad_gneg_t, infeas_gross_t, infeas_neut_t])
            if bool(err_mask.any().item()):
                f_nonfin, f_box, f_gneg, f_gross, f_neut = [bool(v) for v in err_mask.tolist()]
                if f_nonfin:
                    raise ValueError("NON-FINITE inputs passed to fused_box_neutral_kkt_proj_fp32")
                if f_box:
                    raise ValueError("Infeasible box bounds: lo > hi")
                if f_gneg:
                    raise ValueError("gross_cap must be >= 0")
                if f_gross:
                    raise ValueError(
                        "JOINT_CONSTRAINTS_INFEASIBLE: gross_cap cannot satisfy box/locked bounds"
                    )
                raise ValueError(
                    "JOINT_CONSTRAINTS_INFEASIBLE: target_sum infeasible under box + gross_cap"
                )

    if need_triton:
        out2d = _FusedBoxNeutralKKTFn.apply(
            z2d, lo2d, hi2d, tgt1d, gcap1d, tmask2d, bool(market_neutral)
        )
        return out2d.reshape(orig_shape)

    out_ref = project_box_neutral_gross_exact(
        z2d,
        lo2d,
        hi2d,
        market_neutral=bool(market_neutral),
        target_sum=tgt1d,
        gross_cap=gcap1d,
        tradable_mask=tmask2d,
        strict_feasibility=bool(strict_feasibility),
    )
    return _attach_strict_fp32_backward_guard(out_ref.to(dtype=torch.float32).reshape(orig_shape))


__all__ = [
    "NUM_MIXTURE_ATOMS",
    "NUM_SURV_QUANTILES",
    "crps_mix_fz0_fp64_reference",
    "fused_box_neutral_kkt_proj_fp32",
    "fused_crps_mix_fz0_loss_fp32",
]
