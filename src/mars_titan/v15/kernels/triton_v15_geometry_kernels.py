"""Pure IEEE-754 FP32 Blackwell Triton Kernels for Chunk-32 Gated DeltaNet + MIRAS-Yaad & F2 SO(2).

Implements Commit 3B Priority #3 (`K-C3-4` & `F2 SO(2)` manifold retraction) for dual Blackwell
silicon targets (`RTX PRO 6000 sm_120` & `NVIDIA GB10 sm_121`):

1. ``fused_gated_deltanet_yaad_fp32``:
   Chunk-32 (``C=32``) register-resident causal ``Gated DeltaNet`` + smooth ``C^inf`` Huberized
   ``MIRAS-Yaad`` surprise-gated associative fast-weight state recurrence:
       ``k_hat_t = k_t / sqrt(||k_t||_2^2 + eps)``  (FP64 norm)
       ``e_t = alpha_t * (M_{t-1} @ k_hat_t) - v_t``
       ``e_tilde_t = e_t * (delta_t / hypot(||e_t||_2, delta_t))``  (FP64 norm)
       ``M_t = alpha_t * M_{t-1} - beta_t * outer(e_tilde_t, k_hat_t)``
       ``o_t = M_t @ q_t``
   Checkpoints ``M`` only at chunk boundaries (``O(T/C * D^2)`` memory), executes reverse-chunk
   analytical backward in registers/L2 with ZERO atomics and literal ``0.000e+00`` future isolation.

2. ``fused_f2_so2_retract_fp32``:
   Fused ``F2`` pairwise ``(re, im)`` ``SO(2)`` unit-norm retraction (and exact
   ``_ScaleInvariantSphereRetractFn`` tangent-sphere retraction when ``preserve_radius=True``)
   with internal ``tl.float64`` ``hypot`` norm stability -> ``||z_k||_2 == 1.0`` to ``<= 1e-6``
   across extreme scales ``1e-30 .. 1e30``, exact analytical backward, and fail-closed NaN/Inf
   + V15 #1934 strict IEEE FP32 enforcement.
"""

from __future__ import annotations

import math
import struct
from typing import Any

import torch
from torch import Tensor

from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
    BackendMode,
    _assert_ieee_float_oracle_tensor,
    _assert_strict_fp32_tensor,
    _attach_strict_fp32_backward_guard,
    _resolve_backend,
    assert_strict_ieee_fp32_runtime,
)


def _f64_to_i64_bits(val: float) -> int:
    """Pack an IEEE binary64 scalar into its exact signed 64-bit integer bit pattern."""
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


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

DEFAULT_DELTANET_CHUNK_SIZE: int = 32
_TRITON_DELTANET_MAX_DIM: int = 64

_C_GEO = tl.constexpr if _HAS_TRITON else (lambda v: v)
_SO2_MIN_NORM_F32: Any = _C_GEO(2.0**-104)  # Thm 4.7 subnormal guard (#2481)
_SO2_MAX_NORM_F32: Any = _C_GEO(2.0**120)
_GEO_F32_1E_36: Any = _C_GEO(float(struct.unpack("<f", struct.pack("<f", 1e-36))[0]))
_GEO_F32_1E_4: Any = _C_GEO(float(struct.unpack("<f", struct.pack("<f", 1e-4))[0]))
_GEO_F32_1E_2: Any = _C_GEO(float(struct.unpack("<f", struct.pack("<f", 1e-2))[0]))
_GEO_F32_2M40: Any = _C_GEO(float(struct.unpack("<f", struct.pack("<f", 2.0**-40))[0]))


def _select_adaptive_deltanet_chunk(
    device: torch.device,
    requested_chunk: int,
    bh: int,
    seq_len: int,
    d_v: int,
    d_k: int,
) -> int:
    """Keep DeltaNet replay scratch resident in L2 (24 MB on sm_121 vs 128 MB on sm_120)."""
    chunk = max(1, min(int(requested_chunk), max(1, int(seq_len))))
    if device.type != "cuda" or bh <= 0 or d_v <= 0 or d_k <= 0:
        return chunk
    try:
        props = torch.cuda.get_device_properties(device)
        l2_bytes = int(getattr(props, "L2_cache_size", 0) or 0)
        cc = (int(props.major), int(props.minor))
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return chunk
    # Budget ~65% of L2 for replay scratch_c (leaves headroom for Q/K/V/ckpts/vec scratch)
    if l2_bytes <= 0:
        l2_bytes = (24 if cc == (12, 1) else 128) * 1024 * 1024
    budget = int(0.65 * l2_bytes)
    bytes_per_step = bh * d_v * d_k * 4
    if bytes_per_step <= 0:
        return chunk
    if chunk * bytes_per_step <= budget:
        return chunk
    # Shrink by powers of 2 down to 8 (exact same mathematical recurrence, L2-resident!)
    for cand in (16, 8):
        if cand < chunk and cand * bytes_per_step <= budget:
            return cand
    return min(chunk, 8) if max(d_v, d_k) >= 64 and cc == (12, 1) else min(chunk, 16)


# ---------------------------------------------------------------------------
# Triton Kernels: Chunk-32 Gated DeltaNet + MIRAS-Yaad Forward & Backward
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _geo_add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_fma_rn(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _geo_f64_add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_f64_sub_rn(a, b):
        return tl.inline_asm_elementwise(
            "sub.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_f64_mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f64 $0, $1, $2;", "=d,d,d", [a, b], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_f64_sqrt_rn(a):
        return tl.inline_asm_elementwise(
            "sqrt.rn.f64 $0, $1;", "=d,d", [a], dtype=tl.float64, is_pure=True, pack=1
        )

    @triton.jit
    def _geo_f64_hypot_rn(a, b):
        """Strict IEEE-754 binary64 hypot via scaled sqrt.rn.f64 (zero rsqrt.approx.ftz.f64!)."""
        pos_inf64 = tl.full([], float("inf"), dtype=tl.float64)
        aa = tl.abs(a)
        bb = tl.abs(b)
        is_inf = (aa == pos_inf64) | (bb == pos_inf64)
        is_nan = (a != a) | (b != b)
        mx = tl.maximum(aa, bb)
        has = (mx > 0.0) & (~is_inf) & (~is_nan)
        smx = tl.where(has, mx, 1.0)
        ra = tl.where(has, aa / smx, 0.0)
        rb = tl.where(has, bb / smx, 0.0)
        rad = _geo_f64_sqrt_rn(ra * ra + rb * rb)
        res = tl.where(has, mx * rad, 0.0)
        res = tl.where(is_nan, a + b, res)
        return tl.where(is_inf, pos_inf64, res)

    _SO2_FLT_MIN_F64 = tl.constexpr(float.fromhex("0x1.0p-126"))
    _SO2_FLT_MAX_F64 = tl.constexpr(float.fromhex("0x1.fffffep+127"))

    @triton.jit
    def _kahan_det2_f32(a, b, c, d):
        """Exact Kahan 2D determinant ``a*b - c*d`` via guarded PTX .rn.f32 FMA (<= 2 u rel err)."""
        w = _geo_mul_rn(c, d)
        e = _geo_fma_rn(-c, d, w)
        f = _geo_fma_rn(a, b, -w)
        return _geo_add_rn(f, e)

    @triton.jit
    def _dyadic_exp_f32(mx):
        """Return unbiased IEEE binary32 exponent of positive normal ``mx``."""
        safe_mx = tl.maximum(mx, _GEO_F32_1E_36)
        bits = safe_mx.to(tl.int32, bitcast=True)
        return ((bits >> 23) & 0xFF) - 127

    @triton.jit
    def _pow2_f32(exp_i32):
        """Return exact IEEE binary32 ``2**exp_i32`` for ``-126 <= exp_i32 <= 127``."""
        clamped = tl.minimum(tl.maximum(exp_i32, -126), 127)
        return ((127 + clamped) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _cta_global_barrier(tag):
        """CTA-scope global memory fence + warp barrier preventing RAW/WAR across scratch phases."""
        tl.debug_barrier()
        _ = tl.inline_asm_elementwise(
            "fence.acq_rel.cta; mov.b32 $0, $1;",
            "=r,r",
            [tag],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        tl.debug_barrier()

    @triton.jit
    def _gated_deltanet_yaad_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        delta_ptr,
        init_ptr,
        out_ptr,
        final_ptr,
        ckpt_ptr,
        stride_qbh,
        stride_qt,
        stride_qd,
        stride_kbh,
        stride_kt,
        stride_kd,
        stride_vbh,
        stride_vt,
        stride_vd,
        stride_abh,
        stride_at,
        stride_bbh,
        stride_bt,
        stride_dbh,
        stride_dt,
        stride_ibh,
        stride_iv,
        stride_ik,
        stride_obh,
        stride_ot,
        stride_od,
        stride_fbh,
        stride_fv,
        stride_fk,
        stride_cbh,
        stride_cc,
        stride_cv,
        stride_ck,
        T,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        K_EPS_BITS: tl.int64,
        DELTA_SCALAR_BITS: tl.int64,
        HAS_INIT: tl.constexpr,
        NORMALIZE_K: tl.constexpr,
        USE_YAAD: tl.constexpr,
        DELTA_IS_TENSOR: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ) -> None:
        bh = tl.program_id(0)
        offs_dk = tl.arange(0, BLOCK_DK)
        offs_dv = tl.arange(0, BLOCK_DV)
        dk_mask = offs_dk < D_K
        dv_mask = offs_dv < D_V
        mat_mask = dv_mask[:, None] & dk_mask[None, :]

        if HAS_INIT:
            m_mat = tl.load(
                init_ptr
                + bh * stride_ibh
                + offs_dv[:, None] * stride_iv
                + offs_dk[None, :] * stride_ik,
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            m_mat = tl.zeros([BLOCK_DV, BLOCK_DK], dtype=tl.float32)

        k_eps_f64 = tl.full([], K_EPS_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        delta_const_f64 = tl.full([], DELTA_SCALAR_BITS, dtype=tl.int64).to(
            tl.float64, bitcast=True
        )
        n_chunks = (T + CHUNK_SIZE - 1) // CHUNK_SIZE

        for c_idx in range(0, n_chunks):
            # Save chunk boundary checkpoint M_{c * CHUNK_SIZE} (32x memory savings vs full trace)
            tl.store(
                ckpt_ptr
                + bh * stride_cbh
                + c_idx * stride_cc
                + offs_dv[:, None] * stride_cv
                + offs_dk[None, :] * stride_ck,
                m_mat,
                mask=mat_mask,
            )
            t_start = c_idx * CHUNK_SIZE
            t_end = tl.minimum(T, t_start + CHUNK_SIZE)
            for t in range(t_start, t_end):
                q_t = tl.load(
                    q_ptr + bh * stride_qbh + t * stride_qt + offs_dk * stride_qd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                k_t = tl.load(
                    k_ptr + bh * stride_kbh + t * stride_kt + offs_dk * stride_kd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_ptr + bh * stride_vbh + t * stride_vt + offs_dv * stride_vd,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                alpha_t = tl.load(alpha_ptr + bh * stride_abh + t * stride_at).to(tl.float32)
                beta_t = tl.load(beta_ptr + bh * stride_bbh + t * stride_bt).to(tl.float32)

                if NORMALIZE_K:
                    k64 = k_t.to(tl.float64)
                    norm_k = _geo_f64_sqrt_rn(tl.sum(k64 * k64, axis=0) + k_eps_f64)
                    k_hat = tl.where(dk_mask, (k64 / norm_k).to(tl.float32), 0.0)
                else:
                    k_hat = k_t

                m_k = tl.sum(m_mat * k_hat[None, :], axis=1)
                e_t = tl.where(dv_mask, alpha_t * m_k - v_t, 0.0)

                if USE_YAAD:
                    if DELTA_IS_TENSOR:
                        d_t = tl.load(delta_ptr + bh * stride_dbh + t * stride_dt).to(tl.float64)
                    else:
                        d_t = delta_const_f64
                    e64 = e_t.to(tl.float64)
                    r_e = _geo_f64_sqrt_rn(tl.sum(e64 * e64, axis=0))
                    hyp = _geo_f64_hypot_rn(r_e, d_t)
                    has_hyp = (hyp > 0.0) & (d_t > 0.0)
                    safe_hyp = tl.where(has_hyp, hyp, 1.0)
                    scale_y = tl.where(has_hyp, d_t / safe_hyp, 0.0)
                    e_tilde = tl.where(dv_mask, (e64 * scale_y).to(tl.float32), 0.0)
                else:
                    e_tilde = e_t

                m_mat = tl.where(
                    mat_mask,
                    alpha_t * m_mat - (beta_t * e_tilde)[:, None] * k_hat[None, :],
                    0.0,
                )
                o_t = tl.sum(m_mat * q_t[None, :], axis=1)
                tl.store(
                    out_ptr + bh * stride_obh + t * stride_ot + offs_dv * stride_od,
                    o_t,
                    mask=dv_mask,
                    eviction_policy="evict_first",
                )

        tl.store(
            final_ptr
            + bh * stride_fbh
            + offs_dv[:, None] * stride_fv
            + offs_dk[None, :] * stride_fk,
            m_mat,
            mask=mat_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _gated_deltanet_yaad_bwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        delta_ptr,
        ckpt_ptr,
        scratch_ptr,
        skhat_ptr,
        smk_ptr,
        set_ptr,
        setilde_ptr,
        sscal_ptr,
        do_ptr,
        dfinal_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dalpha_ptr,
        dbeta_ptr,
        ddelta_ptr,
        dinit_ptr,
        stride_qbh,
        stride_qt,
        stride_qd,
        stride_kbh,
        stride_kt,
        stride_kd,
        stride_vbh,
        stride_vt,
        stride_vd,
        stride_abh,
        stride_at,
        stride_bbh,
        stride_bt,
        stride_dbh,
        stride_dt,
        stride_cbh,
        stride_cc,
        stride_cv,
        stride_ck,
        stride_sbh,
        stride_ss,
        stride_sv,
        stride_sk,
        stride_kh_bh,
        stride_kh_s,
        stride_mk_bh,
        stride_mk_s,
        stride_sc_bh,
        stride_sc_s,
        stride_dobh,
        stride_dot,
        stride_dod,
        stride_dfbh,
        stride_dfv,
        stride_dfk,
        T,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        K_EPS_BITS: tl.int64,
        DELTA_SCALAR_BITS: tl.int64,
        HAS_DFINAL: tl.constexpr,
        NORMALIZE_K: tl.constexpr,
        USE_YAAD: tl.constexpr,
        DELTA_IS_TENSOR: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ) -> None:
        bh = tl.program_id(0)
        offs_dk = tl.arange(0, BLOCK_DK)
        offs_dv = tl.arange(0, BLOCK_DV)
        dk_mask = offs_dk < D_K
        dv_mask = offs_dv < D_V
        mat_mask = dv_mask[:, None] & dk_mask[None, :]

        if HAS_DFINAL:
            dm_mat = tl.load(
                dfinal_ptr
                + bh * stride_dfbh
                + offs_dv[:, None] * stride_dfv
                + offs_dk[None, :] * stride_dfk,
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dm_mat = tl.zeros([BLOCK_DV, BLOCK_DK], dtype=tl.float32)

        k_eps_f64 = tl.full([], K_EPS_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        delta_const_f64 = tl.full([], DELTA_SCALAR_BITS, dtype=tl.int64).to(
            tl.float64, bitcast=True
        )
        n_chunks = (T + CHUNK_SIZE - 1) // CHUNK_SIZE

        for c_rev in range(0, n_chunks):
            c_idx = n_chunks - 1 - c_rev
            t_start = c_idx * CHUNK_SIZE
            t_end = tl.minimum(T, t_start + CHUNK_SIZE)
            c_len = t_end - t_start

            # Phase 1: Forward replay of chunk c_idx; cache M_prev + per-step vectors in L2!
            m_cur = tl.load(
                ckpt_ptr
                + bh * stride_cbh
                + c_idx * stride_cc
                + offs_dv[:, None] * stride_cv
                + offs_dk[None, :] * stride_ck,
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
            for s in range(0, c_len):
                t = t_start + s
                tl.store(
                    scratch_ptr
                    + bh * stride_sbh
                    + s * stride_ss
                    + offs_dv[:, None] * stride_sv
                    + offs_dk[None, :] * stride_sk,
                    m_cur,
                    mask=mat_mask,
                    eviction_policy="evict_last",
                )
                k_t = tl.load(
                    k_ptr + bh * stride_kbh + t * stride_kt + offs_dk * stride_kd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_ptr + bh * stride_vbh + t * stride_vt + offs_dv * stride_vd,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                alpha_t = tl.load(alpha_ptr + bh * stride_abh + t * stride_at).to(tl.float32)
                beta_t = tl.load(beta_ptr + bh * stride_bbh + t * stride_bt).to(tl.float32)

                sc_base = sscal_ptr + bh * stride_sc_bh + s * stride_sc_s
                if NORMALIZE_K:
                    k64 = k_t.to(tl.float64)
                    norm_k = _geo_f64_sqrt_rn(tl.sum(k64 * k64, axis=0) + k_eps_f64)
                    k_hat = tl.where(dk_mask, (k64 / norm_k).to(tl.float32), 0.0)
                    tl.store(sc_base + 0, norm_k, eviction_policy="evict_last")
                else:
                    k_hat = k_t
                tl.store(
                    skhat_ptr + bh * stride_kh_bh + s * stride_kh_s + offs_dk,
                    k_hat,
                    mask=dk_mask,
                    eviction_policy="evict_last",
                )

                m_k = tl.sum(m_cur * k_hat[None, :], axis=1)
                tl.store(
                    smk_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    m_k,
                    mask=dv_mask,
                    eviction_policy="evict_last",
                )
                e_t = tl.where(dv_mask, alpha_t * m_k - v_t, 0.0)
                if USE_YAAD:
                    if DELTA_IS_TENSOR:
                        d_t = tl.load(delta_ptr + bh * stride_dbh + t * stride_dt).to(tl.float64)
                    else:
                        d_t = delta_const_f64
                    e64 = e_t.to(tl.float64)
                    r_e = _geo_f64_sqrt_rn(tl.sum(e64 * e64, axis=0))
                    hyp = _geo_f64_hypot_rn(r_e, d_t)
                    has_hyp = (hyp > 0.0) & (d_t > 0.0)
                    safe_hyp = tl.where(has_hyp, hyp, 1.0)
                    cos_t = tl.where(has_hyp, d_t / safe_hyp, 0.0)
                    sin_t = tl.where(has_hyp, r_e / safe_hyp, 0.0)
                    e_tilde = tl.where(dv_mask, (e64 * cos_t).to(tl.float32), 0.0)
                    tl.store(
                        set_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                        e_t,
                        mask=dv_mask,
                        eviction_policy="evict_last",
                    )
                    tl.store(
                        setilde_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                        e_tilde,
                        mask=dv_mask,
                        eviction_policy="evict_last",
                    )
                    tl.store(sc_base + 1, r_e, eviction_policy="evict_last")
                    tl.store(sc_base + 2, cos_t, eviction_policy="evict_last")
                    tl.store(sc_base + 3, sin_t, eviction_policy="evict_last")
                else:
                    e_tilde = e_t
                    tl.store(
                        setilde_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                        e_tilde,
                        mask=dv_mask,
                        eviction_policy="evict_last",
                    )
                m_cur = tl.where(
                    mat_mask,
                    alpha_t * m_cur - (beta_t * e_tilde)[:, None] * k_hat[None, :],
                    0.0,
                )

            # CTA global fence + barrier: publish Phase 1 scratch/scalar stores to all warps
            _cta_global_barrier(tl.full([], 0, dtype=tl.int32))

            # Phase 2: Exact reverse analytical cotangent pass reusing cached Phase 1 vectors!
            # Algebraic identity eliminates live `m_t` [DV, DK] matrix (kills 400B D=64 spill!).
            for s_rev in range(0, c_len):
                s = c_len - 1 - s_rev
                t = t_start + s
                m_prev = tl.load(
                    scratch_ptr
                    + bh * stride_sbh
                    + s * stride_ss
                    + offs_dv[:, None] * stride_sv
                    + offs_dk[None, :] * stride_sk,
                    mask=mat_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                q_t = tl.load(
                    q_ptr + bh * stride_qbh + t * stride_qt + offs_dk * stride_qd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                do_t = tl.load(
                    do_ptr + bh * stride_dobh + t * stride_dot + offs_dv * stride_dod,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                alpha_t = tl.load(alpha_ptr + bh * stride_abh + t * stride_at).to(tl.float32)
                beta_t = tl.load(beta_ptr + bh * stride_bbh + t * stride_bt).to(tl.float32)

                sc_base = sscal_ptr + bh * stride_sc_bh + s * stride_sc_s
                k_hat = tl.load(
                    skhat_ptr + bh * stride_kh_bh + s * stride_kh_s + offs_dk,
                    mask=dk_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                m_k = tl.load(
                    smk_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    mask=dv_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                e_tilde = tl.load(
                    setilde_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    mask=dv_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

                # dq_t = M_t^T @ do_t = alpha_t*(M_prev^T @ do_t) - beta_t*(e_tilde . do_t)*k_hat
                # Avoids materializing a 3rd [BLOCK_DV, BLOCK_DK] matrix in registers!
                e_dot_do = tl.sum(e_tilde * do_t, axis=0)
                dq_t = (
                    alpha_t * tl.sum(m_prev * do_t[:, None], axis=0) - (beta_t * e_dot_do) * k_hat
                )
                dm_mat = dm_mat + do_t[:, None] * q_t[None, :]

                # State update M_t = alpha_t * M_{t-1} - beta_t * outer(e_tilde, k_hat)
                u_t = tl.sum(dm_mat * k_hat[None, :], axis=1)  # [BLOCK_DV]
                dbeta_t = -tl.sum(u_t.to(tl.float64) * e_tilde.to(tl.float64), axis=0).to(
                    tl.float32
                )
                de_tilde = tl.where(dv_mask, -beta_t * u_t, 0.0)
                dk_hat_outer = -beta_t * tl.sum(dm_mat * e_tilde[:, None], axis=0)

                # Backprop through C^inf MIRAS-Yaad pseudo-Huber clip (reuses cached r_e, cos, sin!)
                if USE_YAAD:
                    e_t = tl.load(
                        set_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                        mask=dv_mask,
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    r_e = tl.load(sc_base + 1, eviction_policy="evict_first")
                    cos_t = tl.load(sc_base + 2, eviction_policy="evict_first")
                    sin_t = tl.load(sc_base + 3, eviction_policy="evict_first")
                    if DELTA_IS_TENSOR:
                        d_t = tl.load(delta_ptr + bh * stride_dbh + t * stride_dt).to(tl.float64)
                    else:
                        d_t = delta_const_f64
                    e64 = e_t.to(tl.float64)
                    de_t64 = de_tilde.to(tl.float64)
                    has_e = r_e > 0.0
                    safe_re = tl.where(has_e, r_e, 1.0)
                    e_unit = tl.where(dv_mask & has_e, e64 / safe_re, 0.0)
                    dot_eu = tl.sum(de_t64 * e_unit, axis=0)
                    de_par = dot_eu * e_unit
                    de_perp = de_t64 - de_par
                    c3 = cos_t * cos_t * cos_t
                    de_e64 = tl.where(
                        has_e, cos_t * de_perp + c3 * de_par, tl.where(d_t > 0.0, de_t64, 0.0)
                    )
                    de_t = tl.where(dv_mask, de_e64.to(tl.float32), 0.0)
                    if DELTA_IS_TENSOR:
                        s3 = sin_t * sin_t * sin_t
                        ddelta_t = tl.where(has_e, dot_eu * s3, 0.0).to(tl.float32)
                        tl.store(
                            ddelta_ptr + bh * stride_dbh + t * stride_dt,
                            ddelta_t,
                            eviction_policy="evict_first",
                        )
                else:
                    de_t = de_tilde

                # Backprop through e_t = alpha_t * (M_{t-1} @ k_hat) - v_t
                # Exact binary64 dot product (binary32*binary32 is 0-ULP exact in binary64, immune
                # to [1e8, 1.0, -1e8] row-sum cancellation and 1e20*1e20 TwoProd FP32 overflow).
                # 4-way split for D=64 keeps live float64 product tile small to curb register spill.
                dv_t = -de_t
                if BLOCK_DV * BLOCK_DK > 1024:
                    dm_z = tl.where(mat_mask, dm_mat, 0.0)
                    mp_z = tl.where(mat_mask, m_prev, 0.0)
                    dm_e, dm_o = tl.split(tl.reshape(dm_z, [BLOCK_DV, BLOCK_DK // 2, 2]))
                    mp_e, mp_o = tl.split(tl.reshape(mp_z, [BLOCK_DV, BLOCK_DK // 2, 2]))
                    dm_0, dm_1 = tl.split(tl.reshape(dm_e, [BLOCK_DV, BLOCK_DK // 4, 2]))
                    mp_0, mp_1 = tl.split(tl.reshape(mp_e, [BLOCK_DV, BLOCK_DK // 4, 2]))
                    dm_2, dm_3 = tl.split(tl.reshape(dm_o, [BLOCK_DV, BLOCK_DK // 4, 2]))
                    mp_2, mp_3 = tl.split(tl.reshape(mp_o, [BLOCK_DV, BLOCK_DK // 4, 2]))
                    row_acc64 = tl.sum(dm_0.to(tl.float64) * mp_0.to(tl.float64), axis=1)
                    row_acc64 = row_acc64 + tl.sum(
                        dm_1.to(tl.float64) * mp_1.to(tl.float64), axis=1
                    )
                    row_acc64 = row_acc64 + tl.sum(
                        dm_2.to(tl.float64) * mp_2.to(tl.float64), axis=1
                    )
                    row_acc64 = row_acc64 + tl.sum(
                        dm_3.to(tl.float64) * mp_3.to(tl.float64), axis=1
                    )
                else:
                    row_acc64 = tl.sum(
                        tl.where(mat_mask, dm_mat.to(tl.float64) * m_prev.to(tl.float64), 0.0),
                        axis=1,
                    )
                dalpha_m = tl.sum(row_acc64, axis=0)
                dalpha_e = tl.sum(de_t.to(tl.float64) * m_k.to(tl.float64), axis=0)
                dalpha_t = (dalpha_m + dalpha_e).to(tl.float32)

                dk_hat_tot = dk_hat_outer + alpha_t * tl.sum(m_prev * de_t[:, None], axis=0)
                if NORMALIZE_K:
                    norm_k = tl.load(sc_base + 0, eviction_policy="evict_first")
                    k_hat64 = k_hat.to(tl.float64)
                    dk_hat64 = dk_hat_tot.to(tl.float64)
                    proj_k = tl.sum(dk_hat64 * k_hat64, axis=0)
                    dk_t = tl.where(
                        dk_mask, ((dk_hat64 - proj_k * k_hat64) / norm_k).to(tl.float32), 0.0
                    )
                else:
                    dk_t = dk_hat_tot

                dm_mat = tl.where(
                    mat_mask,
                    alpha_t * dm_mat + (alpha_t * de_t)[:, None] * k_hat[None, :],
                    0.0,
                )

                tl.store(
                    dq_ptr + bh * stride_qbh + t * stride_qt + offs_dk * stride_qd,
                    dq_t,
                    mask=dk_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dk_ptr + bh * stride_kbh + t * stride_kt + offs_dk * stride_kd,
                    dk_t,
                    mask=dk_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dv_ptr + bh * stride_vbh + t * stride_vt + offs_dv * stride_vd,
                    dv_t,
                    mask=dv_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dalpha_ptr + bh * stride_abh + t * stride_at,
                    dalpha_t,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dbeta_ptr + bh * stride_bbh + t * stride_bt,
                    dbeta_t,
                    eviction_policy="evict_first",
                )

            # Prevent WAR race before next chunk's Phase 1 reuses CTA-private scratch slots
            _cta_global_barrier(tl.full([], 1, dtype=tl.int32))

        tl.store(
            dinit_ptr
            + bh * stride_dfbh
            + offs_dv[:, None] * stride_dfv
            + offs_dk[None, :] * stride_dfk,
            dm_mat,
            mask=mat_mask,
            eviction_policy="evict_first",
        )

    @triton.jit
    def _gated_deltanet_bwd_2cta_kernel(
        q_ptr,
        khat_ptr,
        v_ptr,
        alpha_ptr,
        beta_ptr,
        ckpt_ptr,
        scratch_ptr,
        smk_ptr,
        setilde_ptr,
        do_ptr,
        dfinal_ptr,
        dq_part_ptr,
        dkhat_part_ptr,
        dv_ptr,
        dalpha_part_ptr,
        dbeta_part_ptr,
        dinit_ptr,
        stride_qbh,
        stride_qt,
        stride_qd,
        stride_kbh,
        stride_kt,
        stride_kd,
        stride_vbh,
        stride_vt,
        stride_vd,
        stride_abh,
        stride_at,
        stride_bbh,
        stride_bt,
        stride_cbh,
        stride_cc,
        stride_cv,
        stride_ck,
        stride_sbh,
        stride_ss,
        stride_sv,
        stride_sk,
        stride_mk_bh,
        stride_mk_s,
        stride_dobh,
        stride_dot,
        stride_dod,
        stride_dfbh,
        stride_dfv,
        stride_dfk,
        stride_qp_tile,
        stride_kp_tile,
        stride_ap_tile,
        T,
        D_K: tl.constexpr,
        D_V: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        HAS_DFINAL: tl.constexpr,
        BLOCK_DK: tl.constexpr,
        BLOCK_DV: tl.constexpr,
    ) -> None:
        """Zero-spill, zero-cross-CTA-barrier 2-CTA BLOCK_DV=32 backward for pure DeltaNet."""
        bh = tl.program_id(0)
        dv_tile = tl.program_id(1)
        offs_dk = tl.arange(0, BLOCK_DK)
        offs_dv = dv_tile * BLOCK_DV + tl.arange(0, BLOCK_DV)
        dk_mask = offs_dk < D_K
        dv_mask = offs_dv < D_V
        mat_mask = dv_mask[:, None] & dk_mask[None, :]

        if HAS_DFINAL:
            dm_mat = tl.load(
                dfinal_ptr
                + bh * stride_dfbh
                + offs_dv[:, None] * stride_dfv
                + offs_dk[None, :] * stride_dfk,
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
        else:
            dm_mat = tl.zeros([BLOCK_DV, BLOCK_DK], dtype=tl.float32)

        n_chunks = (T + CHUNK_SIZE - 1) // CHUNK_SIZE
        for c_rev in range(0, n_chunks):
            c_idx = n_chunks - 1 - c_rev
            t_start = c_idx * CHUNK_SIZE
            c_len = tl.minimum(T, t_start + CHUNK_SIZE) - t_start

            m_cur = tl.load(
                ckpt_ptr
                + bh * stride_cbh
                + c_idx * stride_cc
                + offs_dv[:, None] * stride_cv
                + offs_dk[None, :] * stride_ck,
                mask=mat_mask,
                other=0.0,
            ).to(tl.float32)
            for s in range(0, c_len):
                t = t_start + s
                tl.store(
                    scratch_ptr
                    + bh * stride_sbh
                    + s * stride_ss
                    + offs_dv[:, None] * stride_sv
                    + offs_dk[None, :] * stride_sk,
                    m_cur,
                    mask=mat_mask,
                    eviction_policy="evict_last",
                )
                k_hat = tl.load(
                    khat_ptr + bh * stride_kbh + t * stride_kt + offs_dk * stride_kd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_ptr + bh * stride_vbh + t * stride_vt + offs_dv * stride_vd,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                alpha_t = tl.load(alpha_ptr + bh * stride_abh + t * stride_at).to(tl.float32)
                beta_t = tl.load(beta_ptr + bh * stride_bbh + t * stride_bt).to(tl.float32)
                m_k = tl.sum(m_cur * k_hat[None, :], axis=1)
                tl.store(
                    smk_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    m_k,
                    mask=dv_mask,
                    eviction_policy="evict_last",
                )
                e_t = tl.where(dv_mask, alpha_t * m_k - v_t, 0.0)
                tl.store(
                    setilde_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    e_t,
                    mask=dv_mask,
                    eviction_policy="evict_last",
                )
                m_cur = tl.where(
                    mat_mask,
                    alpha_t * m_cur - (beta_t * e_t)[:, None] * k_hat[None, :],
                    0.0,
                )

            _cta_global_barrier(tl.full([], 0, dtype=tl.int32))

            for s_rev in range(0, c_len):
                s = c_len - 1 - s_rev
                t = t_start + s
                m_prev = tl.load(
                    scratch_ptr
                    + bh * stride_sbh
                    + s * stride_ss
                    + offs_dv[:, None] * stride_sv
                    + offs_dk[None, :] * stride_sk,
                    mask=mat_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                q_t = tl.load(
                    q_ptr + bh * stride_qbh + t * stride_qt + offs_dk * stride_qd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                do_t = tl.load(
                    do_ptr + bh * stride_dobh + t * stride_dot + offs_dv * stride_dod,
                    mask=dv_mask,
                    other=0.0,
                ).to(tl.float32)
                alpha_t = tl.load(alpha_ptr + bh * stride_abh + t * stride_at).to(tl.float32)
                beta_t = tl.load(beta_ptr + bh * stride_bbh + t * stride_bt).to(tl.float32)
                k_hat = tl.load(
                    khat_ptr + bh * stride_kbh + t * stride_kt + offs_dk * stride_kd,
                    mask=dk_mask,
                    other=0.0,
                ).to(tl.float32)
                m_k = tl.load(
                    smk_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    mask=dv_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                e_t = tl.load(
                    setilde_ptr + bh * stride_mk_bh + s * stride_mk_s + offs_dv,
                    mask=dv_mask,
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)

                e_dot_do = tl.sum(e_t * do_t, axis=0)
                dq_p = (
                    alpha_t * tl.sum(m_prev * do_t[:, None], axis=0) - (beta_t * e_dot_do) * k_hat
                )
                dm_mat = dm_mat + do_t[:, None] * q_t[None, :]
                u_t = tl.sum(dm_mat * k_hat[None, :], axis=1)
                dbeta_p = -tl.sum(u_t.to(tl.float64) * e_t.to(tl.float64), axis=0)
                de_t = tl.where(dv_mask, -beta_t * u_t, 0.0)
                dk_hat_p = -beta_t * tl.sum(dm_mat * e_t[:, None], axis=0) + alpha_t * tl.sum(
                    m_prev * de_t[:, None], axis=0
                )
                dv_t = -de_t
                row_acc64 = tl.sum(
                    tl.where(mat_mask, dm_mat.to(tl.float64) * m_prev.to(tl.float64), 0.0),
                    axis=1,
                )
                dalpha_p = tl.sum(row_acc64, axis=0) + tl.sum(
                    de_t.to(tl.float64) * m_k.to(tl.float64), axis=0
                )
                dm_mat = tl.where(
                    mat_mask,
                    alpha_t * dm_mat + (alpha_t * de_t)[:, None] * k_hat[None, :],
                    0.0,
                )

                tl.store(
                    dq_part_ptr
                    + dv_tile * stride_qp_tile
                    + bh * stride_qbh
                    + t * stride_qt
                    + offs_dk * stride_qd,
                    dq_p,
                    mask=dk_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dkhat_part_ptr
                    + dv_tile * stride_kp_tile
                    + bh * stride_kbh
                    + t * stride_kt
                    + offs_dk * stride_kd,
                    dk_hat_p,
                    mask=dk_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dv_ptr + bh * stride_vbh + t * stride_vt + offs_dv * stride_vd,
                    dv_t,
                    mask=dv_mask,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dalpha_part_ptr + dv_tile * stride_ap_tile + bh * stride_abh + t * stride_at,
                    dalpha_p,
                    eviction_policy="evict_first",
                )
                tl.store(
                    dbeta_part_ptr + dv_tile * stride_ap_tile + bh * stride_bbh + t * stride_bt,
                    dbeta_p,
                    eviction_policy="evict_first",
                )

            _cta_global_barrier(tl.full([], 1, dtype=tl.int32))

        tl.store(
            dinit_ptr
            + bh * stride_dfbh
            + offs_dv[:, None] * stride_dfv
            + offs_dk[None, :] * stride_dfk,
            dm_mat,
            mask=mat_mask,
            eviction_policy="evict_first",
        )

    # -----------------------------------------------------------------------
    # Triton Kernels: F2 Pairwise (re, im) SO(2) Unit-Norm / Sphere Retraction
    # (Aligned 2D .v2.f32 LDG.E.64/STG.E.64 + dyadic ldexp FP32 + Kahan det + rare FP64 fallback)
    # -----------------------------------------------------------------------

    _SO2_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_P": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_P": 512}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_P": 512}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_P": 1024}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(
        configs=_SO2_CONFIGS,
        key=["HAS_DELTA", "PRESERVE_RADIUS"],
    )
    @triton.jit
    def _f2_so2_retract_fwd_kernel(
        h_ptr,
        d_ptr,
        out_ptr,
        N_PAIRS,
        HAS_DELTA: tl.constexpr,
        PRESERVE_RADIUS: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask_p = offs_p < (tl.zeros([], dtype=tl.int64) + N_PAIRS)
        offs_2d = offs_p[:, None] * 2 + tl.arange(0, 2)[None, :].to(tl.int64)
        mask_2d = mask_p[:, None]

        # Vectorized .v2.f32 (LDG.E.64) coalesced complex pair load!
        h_r, h_i = tl.split(tl.load(h_ptr + offs_2d, mask=mask_2d, other=0.0).to(tl.float32))
        pos_inf = tl.full([], float("inf"), dtype=tl.float32)
        mx_h = tl.maximum(tl.abs(h_r), tl.abs(h_i))
        has_h = mx_h > 0.0
        h_fin = (h_r == h_r) & (h_i == h_i) & (mx_h < pos_inf)

        # Exact dyadic power-of-2 prescaling (zero rounding! handles h_r=-1e-30 -> (-1.0, 0.0)!)
        e_h = _dyadic_exp_f32(mx_h)
        inv_sh = _pow2_f32(-e_h)
        hs_r = tl.where(has_h, h_r * inv_sh, 0.0)
        hs_i = tl.where(has_h, h_i * inv_sh, 0.0)
        rs_h = tl.sqrt_rn(_geo_fma_rn(hs_r, hs_r, _geo_mul_rn(hs_i, hs_i)))
        safe_rsh = tl.where(has_h & (rs_h > 0.0), rs_h, 1.0)
        inv_rsh = tl.div_rn(1.0, safe_rsh)
        h_ur = tl.where(has_h, hs_r * inv_rsh, 0.0)
        h_ui = tl.where(has_h, hs_i * inv_rsh, 0.0)

        need_f64 = mask_p & (
            (~h_fin) | (has_h & ((mx_h < _SO2_MIN_NORM_F32) | (mx_h > _SO2_MAX_NORM_F32)))
        )

        if HAS_DELTA:
            d_r, d_i = tl.split(tl.load(d_ptr + offs_2d, mask=mask_2d, other=0.0).to(tl.float32))
            mx_d = tl.maximum(tl.abs(d_r), tl.abs(d_i))
            has_d = mx_d > 0.0
            d_fin = (d_r == d_r) & (d_i == d_i) & (mx_d < pos_inf)
            e_d = _dyadic_exp_f32(mx_d)
            inv_sd = _pow2_f32(-e_d)
            ds_r = tl.where(has_d, d_r * inv_sd, 0.0)
            ds_i = tl.where(has_d, d_i * inv_sd, 0.0)

            # Exact Kahan .rn.f32 FMA 2D det on unrounded dyadically-scaled inputs (<= 2 u rel err!)
            det_s = _kahan_det2_f32(ds_i, hs_r, ds_r, hs_i)
            tp_s = tl.where(has_h & has_d, det_s * inv_rsh, 0.0)  # true t_perp = tp_s * 2^e_d

            # Scale both (rs_h * 2^e_h, tp_s * 2^e_d) to common dyadic exponent e_c = max(e_h, e_d)
            e_c = tl.where(has_d, tl.maximum(e_h, e_d), e_h)
            rh_c = rs_h * _pow2_f32(e_h - e_c)
            tp_c = tl.where(has_d, tp_s * _pow2_f32(e_d - e_c), 0.0)
            rc_c = tl.sqrt_rn(_geo_fma_rn(rh_c, rh_c, _geo_mul_rn(tp_c, tp_c)))
            safe_rcc = tl.where(has_h & (rc_c > 0.0), rc_c, 1.0)
            inv_rcc = tl.div_rn(1.0, safe_rcc)
            ratio_h = tl.where(has_h, rh_c * inv_rcc, 0.0)
            ratio_t = tl.where(has_h, tp_c * inv_rcc, 0.0)
            y_ur = _kahan_det2_f32(ratio_h, h_ur, ratio_t, h_ui)
            y_ui = _kahan_det2_f32(ratio_h, h_ui, -ratio_t, h_ur)

            need_f64 = need_f64 | (
                mask_p
                & (
                    (~d_fin)
                    | (has_d & ((mx_d < _SO2_MIN_NORM_F32) | (mx_d > _SO2_MAX_NORM_F32)))
                    | (has_h & has_d & (tl.abs(e_d - e_h) > 100))
                    | (has_h & has_d & (tl.abs(tp_s) < _GEO_F32_1E_4) & (mx_d > 16.0 * mx_h))
                )
            )
        else:
            d_r = tl.zeros([BLOCK_P], dtype=tl.float32)
            d_i = tl.zeros([BLOCK_P], dtype=tl.float32)
            y_ur = h_ur
            y_ui = h_ui

        if PRESERVE_RADIUS:
            sh = _pow2_f32(e_h)
            out_r = tl.where(has_h, (rs_h * y_ur) * sh, 0.0)
            out_i = tl.where(has_h, (rs_h * y_ui) * sh, 0.0)
        else:
            out_r = tl.where(has_h, y_ur, 0.0)
            out_i = tl.where(has_h, y_ui, 0.0)

        # Rare exact FP64 fallback (never executes on clean normal blocks!)
        if tl.sum(need_f64.to(tl.int32), axis=0) > 0:
            nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
            hr64 = h_r.to(tl.float64)
            hi64 = h_i.to(tl.float64)
            rh64 = _geo_f64_hypot_rn(hr64, hi64)
            hh64 = h_fin & (rh64 > 0.0)
            srh64 = tl.where(hh64, rh64, 1.0)
            hur64 = tl.where(hh64, hr64 / srh64, 0.0)
            hui64 = tl.where(hh64, hi64 / srh64, 0.0)
            if HAS_DELTA:
                pair_bad = (~h_fin) | (~d_fin)
                dr64 = d_r.to(tl.float64)
                di64 = d_i.to(tl.float64)
                # Binary32 -> Binary64 products (48 <= 53 bits, exp in [-298, 256]) are 0-ULP exact!
                # Guarded uncontracted .rn.f64 prevents ptxas fma.rn.f64 collinear +/-90 deg flips.
                det64 = _geo_f64_sub_rn(_geo_f64_mul_rn(di64, hr64), _geo_f64_mul_rn(dr64, hi64))
                tp64 = tl.where(hh64 & (~pair_bad), det64 / srh64, 0.0)
                rc64 = _geo_f64_hypot_rn(rh64, tp64)
                src64 = tl.where(rc64 > 0.0, rc64, 1.0)
                rt_h64 = tl.where(hh64, rh64 / src64, 0.0)
                rt_t64 = tl.where(hh64, tp64 / src64, 0.0)
                yur64 = rt_h64 * hur64 - rt_t64 * hui64
                yui64 = rt_h64 * hui64 + rt_t64 * hur64
            else:
                pair_bad = ~h_fin
                yur64 = hur64
                yui64 = hui64
            if PRESERVE_RADIUS:
                fb_r = tl.where(pair_bad, nan_f32, tl.where(hh64, rh64 * yur64, 0.0).to(tl.float32))
                fb_i = tl.where(pair_bad, nan_f32, tl.where(hh64, rh64 * yui64, 0.0).to(tl.float32))
            else:
                fb_r = tl.where(pair_bad, nan_f32, tl.where(hh64, yur64, 0.0).to(tl.float32))
                fb_i = tl.where(pair_bad, nan_f32, tl.where(hh64, yui64, 0.0).to(tl.float32))
            out_r = tl.where(need_f64, fb_r, out_r)
            out_i = tl.where(need_f64, fb_i, out_i)

        tl.store(
            out_ptr + offs_2d, tl.join(out_r, out_i), mask=mask_2d, eviction_policy="evict_first"
        )

    @triton.autotune(
        configs=_SO2_CONFIGS,
        key=["HAS_DELTA", "PRESERVE_RADIUS", "NEED_GD"],
    )
    @triton.jit
    def _f2_so2_retract_bwd_kernel(
        h_ptr,
        d_ptr,
        g_ptr,
        gh_ptr,
        gd_ptr,
        N_PAIRS,
        HAS_DELTA: tl.constexpr,
        PRESERVE_RADIUS: tl.constexpr,
        NEED_GD: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0).to(tl.int64)
        offs_p = pid * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        mask_p = offs_p < (tl.zeros([], dtype=tl.int64) + N_PAIRS)
        offs_2d = offs_p[:, None] * 2 + tl.arange(0, 2)[None, :].to(tl.int64)
        mask_2d = mask_p[:, None]

        # Vectorized .v2.f32 (LDG.E.64) coalesced complex pair loads!
        h_r, h_i = tl.split(tl.load(h_ptr + offs_2d, mask=mask_2d, other=0.0).to(tl.float32))
        g_r, g_i = tl.split(tl.load(g_ptr + offs_2d, mask=mask_2d, other=0.0).to(tl.float32))
        pos_inf = tl.full([], float("inf"), dtype=tl.float32)

        mx_h = tl.maximum(tl.abs(h_r), tl.abs(h_i))
        mx_g = tl.maximum(tl.abs(g_r), tl.abs(g_i))
        has_h = mx_h > 0.0
        has_g = mx_g > 0.0
        hg_fin = (
            (h_r == h_r)
            & (h_i == h_i)
            & (mx_h < pos_inf)
            & (g_r == g_r)
            & (g_i == g_i)
            & (mx_g < pos_inf)
        )

        e_h = _dyadic_exp_f32(mx_h)
        e_g = _dyadic_exp_f32(mx_g)
        inv_sh = _pow2_f32(-e_h)
        inv_sg = _pow2_f32(-e_g)
        hs_r = tl.where(has_h, h_r * inv_sh, 0.0)
        hs_i = tl.where(has_h, h_i * inv_sh, 0.0)
        gs_r = tl.where(has_g, g_r * inv_sg, 0.0)
        gs_i = tl.where(has_g, g_i * inv_sg, 0.0)

        rs_h = tl.sqrt_rn(_geo_fma_rn(hs_r, hs_r, _geo_mul_rn(hs_i, hs_i)))
        safe_rsh = tl.where(has_h & (rs_h > 0.0), rs_h, 1.0)
        inv_rsh = tl.div_rn(1.0, safe_rsh)
        h_ur = tl.where(has_h, hs_r * inv_rsh, 0.0)
        h_ui = tl.where(has_h, hs_i * inv_rsh, 0.0)

        need_f64 = mask_p & (
            (~hg_fin)
            | (has_h & ((mx_h < _SO2_MIN_NORM_F32) | (mx_h > _SO2_MAX_NORM_F32)))
            | (has_g & ((mx_g < _SO2_MIN_NORM_F32) | (mx_g > _SO2_MAX_NORM_F32)))
            | ((not PRESERVE_RADIUS) & has_h & has_g & (tl.abs(e_g - e_h) > 100))
        )

        if HAS_DELTA:
            d_r, d_i = tl.split(tl.load(d_ptr + offs_2d, mask=mask_2d, other=0.0).to(tl.float32))
            mx_d = tl.maximum(tl.abs(d_r), tl.abs(d_i))
            has_d = mx_d > 0.0
            d_fin = (d_r == d_r) & (d_i == d_i) & (mx_d < pos_inf)
            e_d = _dyadic_exp_f32(mx_d)
            inv_sd = _pow2_f32(-e_d)
            ds_r = tl.where(has_d, d_r * inv_sd, 0.0)
            ds_i = tl.where(has_d, d_i * inv_sd, 0.0)

            tp_s = tl.where(has_h & has_d, _kahan_det2_f32(ds_i, hs_r, ds_r, hs_i) * inv_rsh, 0.0)
            qd_s = tl.where(has_h & has_d, _kahan_det2_f32(ds_r, hs_r, -ds_i, hs_i) * inv_rsh, 0.0)
            e_c = tl.where(has_d, tl.maximum(e_h, e_d), e_h)
            rh_c = rs_h * _pow2_f32(e_h - e_c)
            tp_c = tl.where(has_d, tp_s * _pow2_f32(e_d - e_c), 0.0)
            qd_c = tl.where(has_d, qd_s * _pow2_f32(e_d - e_c), 0.0)
            rc2_c = _geo_fma_rn(rh_c, rh_c, _geo_mul_rn(tp_c, tp_c))
            rc_c = tl.sqrt_rn(rc2_c)
            safe_rcc = tl.where(has_h & (rc_c > 0.0), rc_c, 1.0)
            safe_rc2_c = tl.where(has_h & (rc2_c > 0.0), rc2_c, 1.0)
            inv_rcc = tl.div_rn(1.0, safe_rcc)
            inv_rc2_c = tl.div_rn(1.0, safe_rc2_c)
            ratio_h = tl.where(has_h, rh_c * inv_rcc, 0.0)
            ratio_t = tl.where(has_h, tp_c * inv_rcc, 0.0)

            y_ur = _kahan_det2_f32(ratio_h, h_ur, ratio_t, h_ui)
            y_ui = _kahan_det2_f32(ratio_h, h_ui, -ratio_t, h_ur)

            # SO2-01 Exact 2D Polar/Tangential VJP (zero subtractive `pu = u - (u.h)h` cancellation)
            # + Kahan 2-FMA `g_tang` (nearly-radial `g || y` guard).
            g_tang_s = _kahan_det2_f32(gs_i, y_ur, gs_r, y_ui)
            g_rad_s = _kahan_det2_f32(gs_r, y_ur, -gs_i, y_ui)
            num_c = _geo_fma_rn(-rh_c, qd_c, rc2_c)
            scalar_cancel = (
                has_h
                & has_d
                & (tl.abs(num_c) < _GEO_F32_1E_2 * (rc2_c + tl.abs(_geo_mul_rn(rh_c, qd_c))))
            )

            if PRESERVE_RADIUS:
                sg = _pow2_f32(e_g)
                c_d = (g_tang_s * _geo_mul_rn(ratio_h, ratio_h)) * sg
                c_u = _geo_fma_rn(-g_tang_s, _geo_mul_rn(ratio_h, ratio_t), g_rad_s) * sg
                c_t = (g_tang_s * (num_c * inv_rc2_c)) * sg
            else:
                s_g_over_c = _pow2_f32(e_g - e_c)
                s_g_over_h = _pow2_f32(e_g - e_h)
                c_d = (g_tang_s * (ratio_h * inv_rcc)) * s_g_over_c
                c_u = (-g_tang_s * (ratio_t * inv_rcc)) * s_g_over_c
                c_t = (g_tang_s * ((num_c * inv_rc2_c) * inv_rsh)) * s_g_over_h

            gh_nz_r = _kahan_det2_f32(c_u, h_ur, c_t, h_ui)
            gh_nz_i = _kahan_det2_f32(c_u, h_ui, -c_t, h_ur)
            gd_r = tl.where(has_h & has_g, -c_d * h_ui, 0.0)
            gd_i = tl.where(has_h & has_g, c_d * h_ur, 0.0)

            gh_r = tl.where(has_h, tl.where(has_g, gh_nz_r, 0.0), tl.where(has_d, 0.0, g_r))
            gh_i = tl.where(has_h, tl.where(has_g, gh_nz_i, 0.0), tl.where(has_d, 0.0, g_i))

            need_f64 = need_f64 | (
                mask_p
                & (
                    (~d_fin)
                    | (has_d & ((mx_d < _SO2_MIN_NORM_F32) | (mx_d > _SO2_MAX_NORM_F32)))
                    | (has_h & has_d & (tl.abs(e_d - e_h) > 90))
                    | ((not PRESERVE_RADIUS) & has_h & has_g & (tl.abs(e_g - e_c) > 90))
                    | (has_h & has_d & (rc_c < _GEO_F32_2M40))
                    | scalar_cancel
                )
            )
        else:
            d_r = tl.zeros([BLOCK_P], dtype=tl.float32)
            d_i = tl.zeros([BLOCK_P], dtype=tl.float32)
            gd_r = tl.zeros([BLOCK_P], dtype=tl.float32)
            gd_i = tl.zeros([BLOCK_P], dtype=tl.float32)
            if PRESERVE_RADIUS:
                gh_r = g_r
                gh_i = g_i
            else:
                g_tang_s = _kahan_det2_f32(gs_i, h_ur, gs_r, h_ui)
                s_g_over_h = _pow2_f32(e_g - e_h)
                c_t = (g_tang_s * inv_rsh) * s_g_over_h
                gh_r = tl.where(has_h, tl.where(has_g, -c_t * h_ui, 0.0), g_r)
                gh_i = tl.where(has_h, tl.where(has_g, c_t * h_ur, 0.0), g_i)

        if tl.sum(need_f64.to(tl.int32), axis=0) > 0:
            nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
            flt_min64 = tl.full([], _SO2_FLT_MIN_F64, dtype=tl.float64)
            flt_max64 = tl.full([], _SO2_FLT_MAX_F64, dtype=tl.float64)
            hr64 = h_r.to(tl.float64)
            hi64 = h_i.to(tl.float64)
            gr64 = g_r.to(tl.float64)
            gi64 = g_i.to(tl.float64)
            rh64 = _geo_f64_hypot_rn(hr64, hi64)
            hh64 = hg_fin & (rh64 > 0.0)
            sub_h = hh64 & (rh64 < flt_min64)
            srh64 = tl.where(hh64, rh64, 1.0)
            srh64_bwd = tl.where(hh64, tl.maximum(rh64, flt_min64), 1.0)
            hur64 = tl.where(hh64, hr64 / srh64, 0.0)
            hui64 = tl.where(hh64, hi64 / srh64, 0.0)
            if HAS_DELTA:
                pair_bad = (~hg_fin) | (~d_fin)
                dr64 = d_r.to(tl.float64)
                di64 = d_i.to(tl.float64)
                hd64 = d_fin & ((dr64 != 0.0) | (di64 != 0.0))
                # Zero-ULP uncontracted binary64 2D det & dot on binary32-promoted operands.
                det64 = _geo_f64_sub_rn(_geo_f64_mul_rn(di64, hr64), _geo_f64_mul_rn(dr64, hi64))
                dot64 = _geo_f64_add_rn(_geo_f64_mul_rn(dr64, hr64), _geo_f64_mul_rn(di64, hi64))
                tp64 = tl.where(hh64 & (~pair_bad), det64 / srh64, 0.0)
                qd64 = tl.where(hh64 & (~pair_bad), dot64 / srh64, 0.0)
                rc64 = _geo_f64_hypot_rn(rh64, tp64)
                src64 = tl.where(rc64 > 0.0, rc64, 1.0)
                src64_bwd = tl.where(rc64 > 0.0, tl.maximum(rc64, flt_min64), 1.0)
                rt_h64 = tl.where(hh64, rh64 / src64, 0.0)
                rt_t64 = tl.where(hh64, tp64 / src64, 0.0)
                yur64 = rt_h64 * hur64 - rt_t64 * hui64
                yui64 = rt_h64 * hui64 + rt_t64 * hur64
                gtang64 = _geo_f64_sub_rn(
                    _geo_f64_mul_rn(gi64, yur64), _geo_f64_mul_rn(gr64, yui64)
                )
                grad64 = _geo_f64_add_rn(
                    _geo_f64_mul_rn(gr64, yur64), _geo_f64_mul_rn(gi64, yui64)
                )
                rc2_64 = _geo_f64_add_rn(_geo_f64_mul_rn(rh64, rh64), _geo_f64_mul_rn(tp64, tp64))
                num64 = _geo_f64_sub_rn(rc2_64, _geo_f64_mul_rn(rh64, qd64))
                src2_64 = tl.where(rc2_64 > 0.0, rc2_64, 1.0)
                if PRESERVE_RADIUS:
                    cd64 = gtang64 * (rt_h64 * rt_h64)
                    cu64 = grad64 - gtang64 * (rt_h64 * rt_t64)
                    ct64 = gtang64 * (num64 / src2_64)
                else:
                    cd64 = gtang64 * (rt_h64 / src64_bwd)
                    cu64 = -gtang64 * (rt_t64 / src64_bwd)
                    ct64 = gtang64 * ((num64 / src2_64) / srh64_bwd)
                ghnz_r = cu64 * hur64 - ct64 * hui64
                ghnz_i = cu64 * hui64 + ct64 * hur64
                gdr64 = tl.where(hh64, -cd64 * hui64, 0.0)
                gdi64 = tl.where(hh64, cd64 * hur64, 0.0)
                ghnz_r = tl.where(
                    sub_h, tl.minimum(tl.maximum(ghnz_r, -flt_max64), flt_max64), ghnz_r
                )
                ghnz_i = tl.where(
                    sub_h, tl.minimum(tl.maximum(ghnz_i, -flt_max64), flt_max64), ghnz_i
                )
                gdr64 = tl.where(sub_h, tl.minimum(tl.maximum(gdr64, -flt_max64), flt_max64), gdr64)
                gdi64 = tl.where(sub_h, tl.minimum(tl.maximum(gdi64, -flt_max64), flt_max64), gdi64)
                ghr64 = tl.where(hh64, ghnz_r, tl.where(hd64, 0.0, gr64))
                ghi64 = tl.where(hh64, ghnz_i, tl.where(hd64, 0.0, gi64))
                if NEED_GD:
                    gd_r = tl.where(
                        need_f64, tl.where(pair_bad, nan_f32, gdr64.to(tl.float32)), gd_r
                    )
                    gd_i = tl.where(
                        need_f64, tl.where(pair_bad, nan_f32, gdi64.to(tl.float32)), gd_i
                    )
            else:
                pair_bad = ~hg_fin
                gdy64 = gr64 * hur64 + gi64 * hui64
                ur64 = gr64 - gdy64 * hur64
                ui64 = gi64 - gdy64 * hui64
                if PRESERVE_RADIUS:
                    ghr64, ghi64 = gr64, gi64
                else:
                    ghnz_r = ur64 / srh64_bwd
                    ghnz_i = ui64 / srh64_bwd
                    ghnz_r = tl.where(
                        sub_h, tl.minimum(tl.maximum(ghnz_r, -flt_max64), flt_max64), ghnz_r
                    )
                    ghnz_i = tl.where(
                        sub_h, tl.minimum(tl.maximum(ghnz_i, -flt_max64), flt_max64), ghnz_i
                    )
                    ghr64 = tl.where(hh64, ghnz_r, gr64)
                    ghi64 = tl.where(hh64, ghnz_i, gi64)
            gh_r = tl.where(need_f64, tl.where(pair_bad, nan_f32, ghr64.to(tl.float32)), gh_r)
            gh_i = tl.where(need_f64, tl.where(pair_bad, nan_f32, ghi64.to(tl.float32)), gh_i)

        if HAS_DELTA and NEED_GD:
            tl.store(
                gd_ptr + offs_2d, tl.join(gd_r, gd_i), mask=mask_2d, eviction_policy="evict_first"
            )
        tl.store(gh_ptr + offs_2d, tl.join(gh_r, gh_i), mask=mask_2d, eviction_policy="evict_first")


# ---------------------------------------------------------------------------
# Independent FP64 Reference Oracles (Differentiable PyTorch)
# ---------------------------------------------------------------------------


def gated_deltanet_yaad_fp64_reference(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    *,
    initial_state: Tensor | None = None,
    yaad_delta: float | Tensor | None = 1.0,
    normalize_k: bool = True,
    k_eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Independent exact sequential FP64 reference oracle for Gated DeltaNet + MIRAS-Yaad."""
    assert_strict_ieee_fp32_runtime(q.device)
    q64 = _assert_ieee_float_oracle_tensor(q, "q").to(dtype=torch.float64)
    k64 = _assert_ieee_float_oracle_tensor(k, "k").to(dtype=torch.float64)
    v64 = _assert_ieee_float_oracle_tensor(v, "v").to(dtype=torch.float64)
    a64 = _assert_ieee_float_oracle_tensor(alpha, "alpha").to(dtype=torch.float64)
    b64 = _assert_ieee_float_oracle_tensor(beta, "beta").to(dtype=torch.float64)

    bsz, n_h, seq_len, d_k = q64.shape
    d_v = int(v64.shape[-1])
    dev = q64.device

    if initial_state is None:
        m = torch.zeros((bsz, n_h, d_v, d_k), device=dev, dtype=torch.float64)
    else:
        m = _assert_ieee_float_oracle_tensor(initial_state, "initial_state").to(
            device=dev, dtype=torch.float64
        )

    d_tensor: Tensor | None = None
    d_scalar: float | None = None
    if isinstance(yaad_delta, Tensor):
        d_tensor = _assert_ieee_float_oracle_tensor(yaad_delta, "yaad_delta").to(
            device=dev, dtype=torch.float64
        )
    elif yaad_delta is not None:
        d_scalar = float(yaad_delta)

    if seq_len == 0 or bsz == 0 or n_h == 0 or d_k == 0 or d_v == 0:
        zero_link = (
            torch.where(torch.isfinite(q64), q64, 0.0).sum()
            + torch.where(torch.isfinite(k64), k64, 0.0).sum()
            + torch.where(torch.isfinite(v64), v64, 0.0).sum()
            + torch.where(torch.isfinite(a64), a64, 0.0).sum()
            + torch.where(torch.isfinite(b64), b64, 0.0).sum()
        ) * 0.0
        if d_tensor is not None:
            zero_link = zero_link + torch.where(torch.isfinite(d_tensor), d_tensor, 0.0).sum() * 0.0
        if initial_state is not None:
            zero_link = zero_link + torch.where(torch.isfinite(m), m, 0.0).sum() * 0.0
        out_seq = torch.zeros((bsz, n_h, seq_len, d_v), device=dev, dtype=torch.float64) + zero_link
        return out_seq, m + zero_link

    outs: list[Tensor] = []
    for t in range(seq_len):
        q_t = q64[:, :, t, :]  # [B, H, D_k]
        k_t = k64[:, :, t, :]
        v_t = v64[:, :, t, :]  # [B, H, D_v]
        a_t = a64[:, :, t].unsqueeze(-1)  # [B, H, 1]
        b_t = b64[:, :, t].unsqueeze(-1)

        if normalize_k:
            k_hat = k_t / torch.sqrt((k_t * k_t).sum(dim=-1, keepdim=True) + float(k_eps))
        else:
            k_hat = k_t

        m_k = torch.matmul(m, k_hat.unsqueeze(-1)).squeeze(-1)  # [B, H, D_v]
        e_t = a_t * m_k - v_t
        if d_tensor is not None or d_scalar is not None:
            dt = (
                d_tensor[:, :, t].unsqueeze(-1)
                if d_tensor is not None
                else torch.full_like(a_t, d_scalar)
            )
            r_e = torch.linalg.vector_norm(e_t, dim=-1, keepdim=True)
            hyp = torch.hypot(r_e, dt)
            has_hyp = (hyp > 0.0) & (dt > 0.0)
            safe_hyp = torch.where(has_hyp, hyp, torch.ones_like(hyp))
            scale_y = torch.where(has_hyp, dt / safe_hyp, torch.zeros_like(hyp))
            e_tilde = e_t * scale_y
        else:
            e_tilde = e_t

        m = a_t.unsqueeze(-1) * m - (b_t * e_tilde).unsqueeze(-1) * k_hat.unsqueeze(-2)
        o_t = torch.matmul(m, q_t.unsqueeze(-1)).squeeze(-1)
        outs.append(o_t)

    if outs:
        out_seq = torch.stack(outs, dim=2)
    else:
        out_seq = torch.zeros((bsz, n_h, 0, d_v), device=dev, dtype=torch.float64)
    return out_seq, m


def _exact_det2_scaled_fp64(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Exact Veltkamp-Dekker TwoProd difference ``a*b - c*d`` on ``[-1, 1]`` FP64 tensors."""
    split = 134217729.0  # 2**27 + 1 (exact binary64 Veltkamp splitter)
    pa = split * a
    a_hi = pa - (pa - a)
    a_lo = a - a_hi
    pb = split * b
    b_hi = pb - (pb - b)
    b_lo = b - b_hi
    p1 = a * b
    e1 = ((a_hi * b_hi - p1) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo

    pc = split * c
    c_hi = pc - (pc - c)
    c_lo = c - c_hi
    pd = split * d
    d_hi = pd - (pd - d)
    d_lo = d - d_hi
    p2 = c * d
    e2 = ((c_hi * d_hi - p2) + c_hi * d_lo + c_lo * d_hi) + c_lo * d_lo

    s = p1 - p2
    v = s - p1
    t = (p1 - (s - v)) + (-p2 - v)
    return s + (t + (e1 - e2))


def _exact_tperp_qdot_fp64(
    d_r: Tensor, d_i: Tensor, h_r: Tensor, h_i: Tensor, h_fin: Tensor, d_fin: Tensor
) -> tuple[Tensor, Tensor]:
    """Overflow-free exact collinearity-preserving ``t_perp`` and ``q_dot`` in FP64."""
    mx_h = torch.maximum(h_r.abs(), h_i.abs())
    mx_d = torch.maximum(d_r.abs(), d_i.abs())
    ok = h_fin & d_fin & (mx_h > 0.0) & (mx_d > 0.0)
    safe_mh = torch.where(ok, mx_h, 1.0)
    safe_md = torch.where(ok, mx_d, 1.0)
    _, e_h = torch.frexp(safe_mh)
    _, e_d = torch.frexp(safe_md)
    hs_r = torch.where(ok, torch.ldexp(torch.where(ok, h_r, 0.0), -e_h), 0.0)
    hs_i = torch.where(ok, torch.ldexp(torch.where(ok, h_i, 0.0), -e_h), 0.0)
    ds_r = torch.where(ok, torch.ldexp(torch.where(ok, d_r, 0.0), -e_d), 0.0)
    ds_i = torch.where(ok, torch.ldexp(torch.where(ok, d_i, 0.0), -e_d), 0.0)
    rs_h = torch.hypot(hs_r, hs_i)
    safe_rsh = torch.where(ok & (rs_h > 0.0), rs_h, 1.0)
    det_s = _exact_det2_scaled_fp64(ds_i, hs_r, ds_r, hs_i)
    dot_s = _exact_det2_scaled_fp64(ds_r, hs_r, -ds_i, hs_i)
    t_perp = torch.where(ok, torch.ldexp(det_s / safe_rsh, e_d), 0.0)
    q_dot = torch.where(ok, torch.ldexp(dot_s / safe_rsh, e_d), 0.0)
    return t_perp, q_dot


_PY_FLT_MIN_F64: float = float.fromhex("0x1.0p-126")
_PY_FLT_MAX_F64: float = float.fromhex("0x1.fffffep+127")


class _F2SO2RetractFP64Fn(torch.autograd.Function):
    """Exact FP64 analytical fwd+bwd for F2 pairwise SO(2) retraction (zero origin NaNs)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_even64: Tensor,
        d_even64: Tensor | None,
        preserve_radius: bool,
        floor_subnormal_grad: bool = False,
    ) -> Tensor:
        lead = h_even64.shape[:-1]
        d_even = int(h_even64.shape[-1])
        d_pairs = d_even // 2
        with torch.no_grad():
            hp = h_even64.reshape(*lead, d_pairs, 2)
            h_r = hp[..., 0]
            h_i = hp[..., 1]
            h_fin = torch.isfinite(h_r) & torch.isfinite(h_i)
            r_h = torch.hypot(h_r, h_i)
            has_h = h_fin & (r_h > 0.0)
            safe_rh = torch.where(has_h, r_h, torch.ones_like(r_h))
            h_ur = torch.where(has_h, h_r / safe_rh, torch.zeros_like(h_r))
            h_ui = torch.where(has_h, h_i / safe_rh, torch.zeros_like(h_i))

            if d_even64 is not None:
                dp = d_even64.reshape(*lead, d_pairs, 2)
                d_r = dp[..., 0]
                d_i = dp[..., 1]
                d_fin = torch.isfinite(d_r) & torch.isfinite(d_i)
                pair_bad = (~h_fin) | (~d_fin)
                t_perp, _ = _exact_tperp_qdot_fp64(d_r, d_i, h_r, h_i, h_fin, d_fin)
                r_c = torch.hypot(r_h, t_perp)
                safe_rc = torch.where(r_c > 0.0, r_c, torch.ones_like(r_c))
                ratio_h = torch.where(has_h, r_h / safe_rc, torch.zeros_like(r_h))
                ratio_t = torch.where(has_h, t_perp / safe_rc, torch.zeros_like(r_h))
                y_ur = ratio_h * h_ur - ratio_t * h_ui
                y_ui = ratio_h * h_ui + ratio_t * h_ur
            else:
                pair_bad = ~h_fin
                y_ur = h_ur
                y_ui = h_ui

            if preserve_radius:
                out_r = torch.where(has_h, r_h * y_ur, torch.zeros_like(h_r))
                out_i = torch.where(has_h, r_h * y_ui, torch.zeros_like(h_i))
            else:
                out_r = torch.where(has_h, y_ur, torch.zeros_like(h_r))
                out_i = torch.where(has_h, y_ui, torch.zeros_like(h_i))
            out_r = torch.where(pair_bad, float("nan"), out_r)
            out_i = torch.where(pair_bad, float("nan"), out_i)
            out = torch.stack((out_r, out_i), dim=-1).reshape(*lead, d_even)

        ctx.has_delta = d_even64 is not None
        ctx.preserve_radius = bool(preserve_radius)
        ctx.floor_subnormal_grad = bool(floor_subnormal_grad)
        if d_even64 is not None:
            ctx.save_for_backward(h_even64, d_even64)
        else:
            ctx.save_for_backward(h_even64)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        g64 = _assert_ieee_float_oracle_tensor(grad_out, "grad_out").to(dtype=torch.float64)
        if ctx.has_delta:
            h_even64, d_even64 = ctx.saved_tensors
        else:
            (h_even64,) = ctx.saved_tensors
            d_even64 = None

        lead = h_even64.shape[:-1]
        d_even = int(h_even64.shape[-1])
        d_pairs = d_even // 2

        hp = h_even64.reshape(*lead, d_pairs, 2)
        gp = g64.reshape(*lead, d_pairs, 2)
        h_r, h_i = hp[..., 0], hp[..., 1]
        g_r, g_i = gp[..., 0], gp[..., 1]

        h_fin = torch.isfinite(h_r) & torch.isfinite(h_i)
        g_fin = torch.isfinite(g_r) & torch.isfinite(g_i)
        hg_fin = h_fin & g_fin
        r_h = torch.hypot(h_r, h_i)
        has_h = hg_fin & (r_h > 0.0)
        sub_h = has_h & (r_h < _PY_FLT_MIN_F64) if ctx.floor_subnormal_grad else None
        safe_rh = torch.where(has_h, r_h, torch.ones_like(r_h))
        safe_rh_bwd = (
            torch.where(has_h, r_h.clamp(min=_PY_FLT_MIN_F64), torch.ones_like(r_h))
            if ctx.floor_subnormal_grad
            else safe_rh
        )
        h_ur = torch.where(has_h, h_r / safe_rh, torch.zeros_like(h_r))
        h_ui = torch.where(has_h, h_i / safe_rh, torch.zeros_like(h_i))

        grad_d: Tensor | None = None
        if d_even64 is not None:
            dp = d_even64.reshape(*lead, d_pairs, 2)
            d_r, d_i = dp[..., 0], dp[..., 1]
            d_fin = torch.isfinite(d_r) & torch.isfinite(d_i)
            pair_bad = (~hg_fin) | (~d_fin)
            has_d = d_fin & ((d_r != 0.0) | (d_i != 0.0))
            t_perp, q_dot = _exact_tperp_qdot_fp64(d_r, d_i, h_r, h_i, h_fin, d_fin)
            r_c = torch.hypot(r_h, t_perp)
            safe_rc = torch.where(r_c > 0.0, r_c, torch.ones_like(r_c))
            safe_rc_bwd = (
                torch.where(r_c > 0.0, r_c.clamp(min=_PY_FLT_MIN_F64), torch.ones_like(r_c))
                if ctx.floor_subnormal_grad
                else safe_rc
            )
            ratio_h = torch.where(has_h, r_h / safe_rc, torch.zeros_like(r_h))
            ratio_t = torch.where(has_h, t_perp / safe_rc, torch.zeros_like(r_h))
            y_ur = ratio_h * h_ur - ratio_t * h_ui
            y_ui = ratio_h * h_ui + ratio_t * h_ur
            t_ur = -ratio_t * h_ui
            t_ui = ratio_t * h_ur

            g_dot_y = g_r * y_ur + g_i * y_ui
            is_col = t_perp == 0.0
            g_cross_h, _ = _exact_tperp_qdot_fp64(g_r, g_i, h_r, h_i, h_fin, g_fin)
            u_r = torch.where(is_col, -g_cross_h * h_ui, g_r - g_dot_y * y_ur)
            u_i = torch.where(is_col, g_cross_h * h_ur, g_i - g_dot_y * y_ui)
            u_dot_h = torch.where(is_col, 0.0, u_r * h_ur + u_i * h_ui)
            pu_r = torch.where(is_col, u_r, u_r - u_dot_h * h_ur)
            pu_i = torch.where(is_col, u_i, u_i - u_dot_h * h_ui)
            q_over_rc = torch.where(has_h, q_dot / safe_rc, torch.zeros_like(q_dot))

            if ctx.preserve_radius:
                gh_nz_r = g_dot_y * h_ur + ratio_h * u_r - u_dot_h * t_ur - q_over_rc * pu_r
                gh_nz_i = g_dot_y * h_ui + ratio_h * u_i - u_dot_h * t_ui - q_over_rc * pu_i
                gd_r = torch.where(has_h, ratio_h * pu_r, torch.zeros_like(pu_r))
                gd_i = torch.where(has_h, ratio_h * pu_i, torch.zeros_like(pu_i))
            else:
                gh_nz_r = (
                    u_r / safe_rc_bwd
                    - (u_dot_h / safe_rh_bwd) * t_ur
                    - (q_over_rc / safe_rh_bwd) * pu_r
                )
                gh_nz_i = (
                    u_i / safe_rc_bwd
                    - (u_dot_h / safe_rh_bwd) * t_ui
                    - (q_over_rc / safe_rh_bwd) * pu_i
                )
                gd_r = torch.where(has_h, pu_r / safe_rc_bwd, torch.zeros_like(pu_r))
                gd_i = torch.where(has_h, pu_i / safe_rc_bwd, torch.zeros_like(pu_i))
            if sub_h is not None:
                gh_nz_r = torch.where(
                    sub_h, gh_nz_r.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gh_nz_r
                )
                gh_nz_i = torch.where(
                    sub_h, gh_nz_i.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gh_nz_i
                )
                gd_r = torch.where(sub_h, gd_r.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gd_r)
                gd_i = torch.where(sub_h, gd_i.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gd_i)

            gh_r = torch.where(
                pair_bad,
                float("nan"),
                torch.where(has_h, gh_nz_r, torch.where(has_d, torch.zeros_like(g_r), g_r)),
            )
            gh_i = torch.where(
                pair_bad,
                float("nan"),
                torch.where(has_h, gh_nz_i, torch.where(has_d, torch.zeros_like(g_i), g_i)),
            )
            if ctx.needs_input_grad[1]:
                gd_r = torch.where(pair_bad, float("nan"), gd_r)
                gd_i = torch.where(pair_bad, float("nan"), gd_i)
                grad_d = torch.stack((gd_r, gd_i), dim=-1).reshape(*lead, d_even)
        else:
            pair_bad = ~hg_fin
            g_dot_y = g_r * h_ur + g_i * h_ui
            u_r = g_r - g_dot_y * h_ur
            u_i = g_i - g_dot_y * h_ui
            if ctx.preserve_radius:
                gh_r, gh_i = g_r, g_i
            else:
                gh_nz_r = u_r / safe_rh_bwd
                gh_nz_i = u_i / safe_rh_bwd
                if sub_h is not None:
                    gh_nz_r = torch.where(
                        sub_h, gh_nz_r.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gh_nz_r
                    )
                    gh_nz_i = torch.where(
                        sub_h, gh_nz_i.clamp(-_PY_FLT_MAX_F64, _PY_FLT_MAX_F64), gh_nz_i
                    )
                gh_r = torch.where(has_h, gh_nz_r, g_r)
                gh_i = torch.where(has_h, gh_nz_i, g_i)
            gh_r = torch.where(pair_bad, float("nan"), gh_r)
            gh_i = torch.where(pair_bad, float("nan"), gh_i)

        grad_h = (
            torch.stack((gh_r, gh_i), dim=-1).reshape(*lead, d_even)
            if ctx.needs_input_grad[0]
            else None
        )
        return grad_h, grad_d, None, None


def f2_so2_retract_fp64_reference(
    h: Tensor,
    delta: Tensor | None = None,
    *,
    preserve_radius: bool = False,
) -> Tensor:
    """Independent exact FP64 reference oracle for F2 pairwise ``(re, im)`` SO(2) retraction."""
    assert_strict_ieee_fp32_runtime(h.device)
    h64 = _assert_ieee_float_oracle_tensor(h, "h").to(dtype=torch.float64)
    if h64.ndim < 1:
        raise ValueError(f"h must have ndim >= 1, got shape {tuple(h64.shape)}")
    d_dim = int(h64.shape[-1])
    d_pairs = d_dim // 2
    d_even = 2 * d_pairs
    d64: Tensor | None = None
    if delta is not None:
        d64 = _assert_ieee_float_oracle_tensor(delta, "delta").to(
            device=h64.device, dtype=torch.float64
        )
        if d64.shape != h64.shape:
            raise ValueError(f"delta shape {tuple(d64.shape)} != h shape {tuple(h64.shape)}")
    # P1-5: Match frozen pairwise_phase_sphere_retract_fp64 bit-for-bit on odd trailing scalar
    if d_pairs == 0 or h64.numel() == 0:
        return (h64 + d64) if d64 is not None else h64.clone()

    d_even_t = d64[..., :d_even] if d64 is not None else None
    out_even = _F2SO2RetractFP64Fn.apply(h64[..., :d_even], d_even_t, bool(preserve_radius), False)
    if d_even < d_dim:
        tail = (h64[..., d_even:] + d64[..., d_even:]) if d64 is not None else h64[..., d_even:]
        return torch.cat((out_even, tail), dim=-1)
    return out_even


# ---------------------------------------------------------------------------
# Autograd Functions Wrapping Pure IEEE FP32 Blackwell Triton Kernels
# ---------------------------------------------------------------------------


class _FusedGatedDeltaNetYaadFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        alpha: Tensor,
        beta: Tensor,
        initial_state: Tensor | None,
        yaad_delta_tensor: Tensor | None,
        yaad_delta_scalar: float | None,
        chunk_size: int,
        normalize_k: bool,
        k_eps: float,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_h, seq_len, d_k = q.shape
        d_v = int(v.shape[-1])
        bh = bsz * n_h
        dev = q.device

        q_c = q.contiguous().view(bh, seq_len, d_k)
        k_c = k.contiguous().view(bh, seq_len, d_k)
        v_c = v.contiguous().view(bh, seq_len, d_v)
        a_c = alpha.contiguous().view(bh, seq_len)
        b_c = beta.contiguous().view(bh, seq_len)

        has_init = initial_state is not None
        if has_init:
            if initial_state is None:
                raise RuntimeError("Internal error: initial_state is None when has_init is True")
            init_c = initial_state.contiguous().view(bh, d_v, d_k)
        else:
            init_c = torch.empty((1, 1, 1), device=dev, dtype=torch.float32)

        use_yaad = (yaad_delta_tensor is not None) or (yaad_delta_scalar is not None)
        delta_is_tensor = yaad_delta_tensor is not None
        if delta_is_tensor:
            if yaad_delta_tensor is None:
                raise RuntimeError(
                    "Internal error: yaad_delta_tensor is None when delta_is_tensor is True"
                )
            d_c = yaad_delta_tensor.contiguous().view(bh, seq_len)
            stride_dbh, stride_dt = d_c.stride(0), d_c.stride(1)
            d_sc = 1.0
        else:
            d_c = torch.empty((1, 1), device=dev, dtype=torch.float32)
            stride_dbh, stride_dt = 0, 0
            d_sc = float(yaad_delta_scalar) if yaad_delta_scalar is not None else 1.0

        eff_chunk = _select_adaptive_deltanet_chunk(dev, chunk_size, bh, seq_len, d_v, d_k)
        n_chunks = max(1, (seq_len + eff_chunk - 1) // eff_chunk)
        out_c = torch.empty((bh, seq_len, d_v), device=dev, dtype=torch.float32)
        final_c = torch.empty((bh, d_v, d_k), device=dev, dtype=torch.float32)
        ckpt_c = torch.empty((bh, n_chunks, d_v, d_k), device=dev, dtype=torch.float32)

        block_dk = max(16, int(triton.next_power_of_2(d_k)))
        block_dv = max(16, int(triton.next_power_of_2(d_v)))
        num_warps = 4 if (block_dk * block_dv <= 1024) else 8

        if bh > 0 and seq_len > 0 and d_k > 0 and d_v > 0:
            _gated_deltanet_yaad_fwd_kernel[(bh,)](
                q_c,
                k_c,
                v_c,
                a_c,
                b_c,
                d_c,
                init_c,
                out_c,
                final_c,
                ckpt_c,
                q_c.stride(0),
                q_c.stride(1),
                q_c.stride(2),
                k_c.stride(0),
                k_c.stride(1),
                k_c.stride(2),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                a_c.stride(0),
                a_c.stride(1),
                b_c.stride(0),
                b_c.stride(1),
                stride_dbh,
                stride_dt,
                init_c.stride(0) if has_init else 0,
                init_c.stride(1) if has_init else 0,
                init_c.stride(2) if has_init else 0,
                out_c.stride(0),
                out_c.stride(1),
                out_c.stride(2),
                final_c.stride(0),
                final_c.stride(1),
                final_c.stride(2),
                ckpt_c.stride(0),
                ckpt_c.stride(1),
                ckpt_c.stride(2),
                ckpt_c.stride(3),
                T=seq_len,
                D_K=d_k,
                D_V=d_v,
                CHUNK_SIZE=eff_chunk,
                K_EPS_BITS=_f64_to_i64_bits(float(k_eps)),
                DELTA_SCALAR_BITS=_f64_to_i64_bits(d_sc),
                HAS_INIT=has_init,
                NORMALIZE_K=bool(normalize_k),
                USE_YAAD=use_yaad,
                DELTA_IS_TENSOR=delta_is_tensor,
                BLOCK_DK=block_dk,
                BLOCK_DV=block_dv,
                num_warps=num_warps,
                num_stages=2,
                enable_reflect_ftz=False,
            )
        elif bh > 0:
            out_c.zero_()
            ckpt_c.zero_()
            if has_init:
                final_c.copy_(init_c)
            else:
                final_c.zero_()

        ctx.save_for_backward(q_c, k_c, v_c, a_c, b_c, d_c, ckpt_c)
        ctx.shape_info = (bsz, n_h, seq_len, d_k, d_v)
        ctx.chunk_size = eff_chunk
        ctx.normalize_k = bool(normalize_k)
        ctx.k_eps = float(k_eps)
        ctx.use_yaad = use_yaad
        ctx.delta_is_tensor = delta_is_tensor
        ctx.delta_scalar = d_sc
        ctx.has_init = has_init
        ctx.block_dk = block_dk
        ctx.block_dv = block_dv
        ctx.num_warps = num_warps
        return out_c.view(bsz, n_h, seq_len, d_v), final_c.view(bsz, n_h, d_v, d_k)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor, grad_final: Tensor | None) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        q_c, k_c, v_c, a_c, b_c, d_c, ckpt_c = ctx.saved_tensors
        bsz, n_h, seq_len, d_k, d_v = ctx.shape_info
        bh = bsz * n_h
        dev = q_c.device

        do_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous().view(bh, seq_len, d_v)
        has_dfinal = grad_final is not None
        if has_dfinal:
            if grad_final is None:
                raise RuntimeError("Internal error: grad_final is None when has_dfinal is True")
            df_c = (
                _assert_strict_fp32_tensor(grad_final, "grad_final").contiguous().view(bh, d_v, d_k)
            )
        else:
            df_c = torch.zeros((bh, d_v, d_k), device=dev, dtype=torch.float32)

        dq_c = torch.empty_like(q_c)
        dk_c = torch.empty_like(k_c)
        dv_c = torch.empty_like(v_c)
        da_c = torch.empty_like(a_c)
        db_c = torch.empty_like(b_c)
        dd_c = (
            torch.empty_like(d_c)
            if ctx.delta_is_tensor
            else torch.empty((1, 1), device=dev, dtype=torch.float32)
        )
        dinit_c = torch.empty((bh, d_v, d_k), device=dev, dtype=torch.float32)

        if bh > 0 and seq_len > 0 and d_k > 0 and d_v > 0:
            # P2-4: Explicit stride contract verification for shared input/output stride parameters
            if not (
                dq_c.stride() == q_c.stride()
                and dk_c.stride() == k_c.stride()
                and dv_c.stride() == v_c.stride()
                and da_c.stride() == a_c.stride()
                and db_c.stride() == b_c.stride()
                and dinit_c.stride() == df_c.stride()
            ):
                raise RuntimeError(
                    "DeltaNet backward gradient buffers must match contiguous input strides"
                )
            if ctx.delta_is_tensor and dd_c.stride() != d_c.stride():
                raise RuntimeError("dd_c stride mismatch vs d_c")
            c_cap = min(ctx.chunk_size, seq_len)
            scratch_c = torch.empty((bh, c_cap, d_v, d_k), device=dev, dtype=torch.float32)
            smk_c = torch.empty((bh, c_cap, d_v), device=dev, dtype=torch.float32)
            setilde_c = torch.empty((bh, c_cap, d_v), device=dev, dtype=torch.float32)
            if (not ctx.use_yaad) and d_v > 32 and ctx.block_dv == 64 and ctx.block_dk <= 64:
                # 2-CTA BLOCK_DV=32 split (0 cross-CTA barriers => 0 deadlock at >=2048 CTAs!)
                if ctx.normalize_k:
                    k64_all = k_c.to(dtype=torch.float64)
                    norm_k_all = torch.sqrt(
                        (k64_all * k64_all).sum(dim=-1, keepdim=True) + ctx.k_eps
                    )
                    khat_all = (k64_all / norm_k_all).to(dtype=torch.float32).contiguous()
                else:
                    khat_all = k_c
                    norm_k_all = None
                dq_part = torch.empty((2, bh, seq_len, d_k), device=dev, dtype=torch.float32)
                dkhat_part = torch.empty((2, bh, seq_len, d_k), device=dev, dtype=torch.float32)
                da_part = torch.empty((2, bh, seq_len), device=dev, dtype=torch.float64)
                db_part = torch.empty((2, bh, seq_len), device=dev, dtype=torch.float64)
                _gated_deltanet_bwd_2cta_kernel[(bh, 2)](
                    q_c,
                    khat_all,
                    v_c,
                    a_c,
                    b_c,
                    ckpt_c,
                    scratch_c,
                    smk_c,
                    setilde_c,
                    do_c,
                    df_c,
                    dq_part,
                    dkhat_part,
                    dv_c,
                    da_part,
                    db_part,
                    dinit_c,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    khat_all.stride(0),
                    khat_all.stride(1),
                    khat_all.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    a_c.stride(0),
                    a_c.stride(1),
                    b_c.stride(0),
                    b_c.stride(1),
                    ckpt_c.stride(0),
                    ckpt_c.stride(1),
                    ckpt_c.stride(2),
                    ckpt_c.stride(3),
                    scratch_c.stride(0),
                    scratch_c.stride(1),
                    scratch_c.stride(2),
                    scratch_c.stride(3),
                    smk_c.stride(0),
                    smk_c.stride(1),
                    do_c.stride(0),
                    do_c.stride(1),
                    do_c.stride(2),
                    df_c.stride(0),
                    df_c.stride(1),
                    df_c.stride(2),
                    dq_part.stride(0),
                    dkhat_part.stride(0),
                    da_part.stride(0),
                    T=seq_len,
                    D_K=d_k,
                    D_V=d_v,
                    CHUNK_SIZE=ctx.chunk_size,
                    HAS_DFINAL=has_dfinal,
                    BLOCK_DK=ctx.block_dk,
                    BLOCK_DV=32,
                    num_warps=4,
                    num_stages=1,
                    enable_reflect_ftz=False,
                )
                dq_c = dq_part[0] + dq_part[1]
                dk_hat_tot = dkhat_part[0] + dkhat_part[1]
                if ctx.normalize_k and norm_k_all is not None:
                    k_hat64 = khat_all.to(dtype=torch.float64)
                    dk_hat64 = dk_hat_tot.to(dtype=torch.float64)
                    proj_k = (dk_hat64 * k_hat64).sum(dim=-1, keepdim=True)
                    dk_c = ((dk_hat64 - proj_k * k_hat64) / norm_k_all).to(dtype=torch.float32)
                else:
                    dk_c = dk_hat_tot
                da_c = (da_part[0] + da_part[1]).to(dtype=torch.float32)
                db_c = (db_part[0] + db_part[1]).to(dtype=torch.float32)
            else:
                skhat_c = torch.empty((bh, c_cap, d_k), device=dev, dtype=torch.float32)
                set_c = (
                    torch.empty((bh, c_cap, d_v), device=dev, dtype=torch.float32)
                    if ctx.use_yaad
                    else setilde_c
                )
                sscal_c = torch.empty((bh, c_cap, 4), device=dev, dtype=torch.float64)
                _gated_deltanet_yaad_bwd_kernel[(bh,)](
                    q_c,
                    k_c,
                    v_c,
                    a_c,
                    b_c,
                    d_c,
                    ckpt_c,
                    scratch_c,
                    skhat_c,
                    smk_c,
                    set_c,
                    setilde_c,
                    sscal_c,
                    do_c,
                    df_c,
                    dq_c,
                    dk_c,
                    dv_c,
                    da_c,
                    db_c,
                    dd_c,
                    dinit_c,
                    q_c.stride(0),
                    q_c.stride(1),
                    q_c.stride(2),
                    k_c.stride(0),
                    k_c.stride(1),
                    k_c.stride(2),
                    v_c.stride(0),
                    v_c.stride(1),
                    v_c.stride(2),
                    a_c.stride(0),
                    a_c.stride(1),
                    b_c.stride(0),
                    b_c.stride(1),
                    d_c.stride(0) if ctx.delta_is_tensor else 0,
                    d_c.stride(1) if ctx.delta_is_tensor else 0,
                    ckpt_c.stride(0),
                    ckpt_c.stride(1),
                    ckpt_c.stride(2),
                    ckpt_c.stride(3),
                    scratch_c.stride(0),
                    scratch_c.stride(1),
                    scratch_c.stride(2),
                    scratch_c.stride(3),
                    skhat_c.stride(0),
                    skhat_c.stride(1),
                    smk_c.stride(0),
                    smk_c.stride(1),
                    sscal_c.stride(0),
                    sscal_c.stride(1),
                    do_c.stride(0),
                    do_c.stride(1),
                    do_c.stride(2),
                    df_c.stride(0),
                    df_c.stride(1),
                    df_c.stride(2),
                    T=seq_len,
                    D_K=d_k,
                    D_V=d_v,
                    CHUNK_SIZE=ctx.chunk_size,
                    K_EPS_BITS=_f64_to_i64_bits(ctx.k_eps),
                    DELTA_SCALAR_BITS=_f64_to_i64_bits(ctx.delta_scalar),
                    HAS_DFINAL=has_dfinal,
                    NORMALIZE_K=ctx.normalize_k,
                    USE_YAAD=ctx.use_yaad,
                    DELTA_IS_TENSOR=ctx.delta_is_tensor,
                    BLOCK_DK=ctx.block_dk,
                    BLOCK_DV=ctx.block_dv,
                    num_warps=ctx.num_warps,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
        elif bh > 0:
            dq_c.zero_()
            dk_c.zero_()
            dv_c.zero_()
            da_c.zero_()
            db_c.zero_()
            if ctx.delta_is_tensor:
                dd_c.zero_()
            dinit_c.copy_(df_c)

        return (
            dq_c.view(bsz, n_h, seq_len, d_k) if ctx.needs_input_grad[0] else None,
            dk_c.view(bsz, n_h, seq_len, d_k) if ctx.needs_input_grad[1] else None,
            dv_c.view(bsz, n_h, seq_len, d_v) if ctx.needs_input_grad[2] else None,
            da_c.view(bsz, n_h, seq_len) if ctx.needs_input_grad[3] else None,
            db_c.view(bsz, n_h, seq_len) if ctx.needs_input_grad[4] else None,
            dinit_c.view(bsz, n_h, d_v, d_k)
            if (ctx.has_init and ctx.needs_input_grad[5])
            else None,
            dd_c.view(bsz, n_h, seq_len)
            if (ctx.delta_is_tensor and ctx.needs_input_grad[6])
            else None,
            None,
            None,
            None,
            None,
        )


class _FusedF2SO2RetractFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_even: Tensor,
        d_even: Tensor | None,
        preserve_radius: bool,
    ) -> Tensor:
        h_c = h_even.contiguous()
        n_pairs = int(h_c.numel()) // 2
        has_delta = d_even is not None
        if has_delta:
            if d_even is None:
                raise RuntimeError("Internal error: d_even is None when has_delta is True")
            d_c = d_even.contiguous()
        else:
            d_c = torch.empty((1,), device=h_c.device, dtype=torch.float32)

        out = torch.empty_like(h_c)
        if n_pairs > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_pairs, meta["BLOCK_P"]),)

            _f2_so2_retract_fwd_kernel[_grid](
                h_c,
                d_c,
                out,
                N_PAIRS=n_pairs,
                HAS_DELTA=has_delta,
                PRESERVE_RADIUS=bool(preserve_radius),
                enable_reflect_ftz=False,
            )

        ctx.save_for_backward(h_c, d_c)
        ctx.has_delta = has_delta
        ctx.preserve_radius = bool(preserve_radius)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        h_c, d_c = ctx.saved_tensors
        g_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        n_pairs = int(h_c.numel()) // 2

        gh = torch.empty_like(h_c)
        need_gd = bool(ctx.has_delta and ctx.needs_input_grad[1])
        gd = (
            torch.empty_like(h_c)
            if need_gd
            else torch.empty((1,), device=h_c.device, dtype=torch.float32)
        )

        if n_pairs > 0:

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_pairs, meta["BLOCK_P"]),)

            _f2_so2_retract_bwd_kernel[_grid](
                h_c,
                d_c,
                g_c,
                gh,
                gd,
                N_PAIRS=n_pairs,
                HAS_DELTA=ctx.has_delta,
                PRESERVE_RADIUS=ctx.preserve_radius,
                NEED_GD=need_gd,
                enable_reflect_ftz=False,
            )

        return (
            gh if ctx.needs_input_grad[0] else None,
            gd if need_gd else None,
            None,
        )


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def fused_gated_deltanet_yaad_fp32(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    alpha: Tensor,
    beta: Tensor,
    *,
    initial_state: Tensor | None = None,
    yaad_delta: float | Tensor | None = 1.0,
    chunk_size: int = DEFAULT_DELTANET_CHUNK_SIZE,
    normalize_k: bool = True,
    k_eps: float = 1e-6,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> tuple[Tensor, Tensor]:
    """Fused pure IEEE FP32 chunk-32 ``Gated DeltaNet + MIRAS-Yaad`` causal recurrence."""
    q = _assert_strict_fp32_tensor(q, "q")
    k = _assert_strict_fp32_tensor(k, "k")
    v = _assert_strict_fp32_tensor(v, "v")
    alpha = _assert_strict_fp32_tensor(alpha, "alpha")
    beta = _assert_strict_fp32_tensor(beta, "beta")
    assert_strict_ieee_fp32_runtime(q.device)

    dev = q.device
    if not (k.device == dev and v.device == dev and alpha.device == dev and beta.device == dev):
        raise ValueError("q, k, v, alpha, beta must reside on the same device")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or alpha.ndim != 3 or beta.ndim != 3:
        raise ValueError("Expected shapes q/k=[B,H,T,Dk], v=[B,H,T,Dv], alpha/beta=[B,H,T]")
    bsz, n_h, seq_len, d_k = q.shape
    d_v = int(v.shape[-1])
    if k.shape != (bsz, n_h, seq_len, d_k) or v.shape[:3] != (bsz, n_h, seq_len):
        raise ValueError("Shape mismatch among q, k, v")
    if alpha.shape != (bsz, n_h, seq_len) or beta.shape != (bsz, n_h, seq_len):
        raise ValueError("Shape mismatch in alpha or beta")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive int, got {chunk_size!r}")
    if (
        isinstance(k_eps, bool)
        or not isinstance(k_eps, (int, float))
        or not math.isfinite(float(k_eps))
        or float(k_eps) <= 0.0
    ):
        raise ValueError(f"k_eps must be finite > 0, got {k_eps!r}")
    if not isinstance(normalize_k, bool) or not isinstance(check_finite, bool):
        raise TypeError("normalize_k and check_finite must be strict bool")

    if initial_state is not None:
        initial_state = _assert_strict_fp32_tensor(initial_state, "initial_state")
        if initial_state.device != dev or initial_state.shape != (bsz, n_h, d_v, d_k):
            raise ValueError(
                f"initial_state must have shape {(bsz, n_h, d_v, d_k)} on {dev}, "
                f"got {tuple(initial_state.shape)} on {initial_state.device}"
            )

    yaad_t: Tensor | None = None
    yaad_s: float | None = None
    if isinstance(yaad_delta, Tensor):
        yaad_t = _assert_strict_fp32_tensor(yaad_delta, "yaad_delta")
        if yaad_t.device != dev or yaad_t.shape != (bsz, n_h, seq_len):
            raise ValueError(f"yaad_delta tensor must have shape {(bsz, n_h, seq_len)} on {dev}")
    elif yaad_delta is not None:
        if (
            isinstance(yaad_delta, bool)
            or not math.isfinite(float(yaad_delta))
            or float(yaad_delta) <= 0.0
        ):
            raise ValueError(f"yaad_delta must be finite > 0 or None, got {yaad_delta!r}")
        yaad_s = float(yaad_delta)

    # Coalesce finite check + unconditional yaad_delta > 0 check into a single host sync!
    has_yaad_vals = yaad_t is not None and yaad_t.numel() > 0
    if check_finite:
        tensors_to_check = [q, k, v, alpha, beta]
        if initial_state is not None:
            tensors_to_check.append(initial_state)
        if yaad_t is not None:
            tensors_to_check.append(yaad_t)
        non_empty = [ten for ten in tensors_to_check if ten.numel() > 0]
        if non_empty and has_yaad_vals:
            if yaad_t is None:
                raise RuntimeError("Internal error: yaad_t is None when has_yaad_vals is True")
            all_fin_t = torch.stack([torch.isfinite(ten).all() for ten in non_empty]).all()
            bad_pos_t = (yaad_t <= 0.0).any()
            flags = torch.stack([~all_fin_t, bad_pos_t])
            if bool(flags.any().item()):
                f_nf, _f_pos = [bool(x) for x in flags.tolist()]
                if f_nf:
                    raise ValueError("NON-FINITE input passed to fused_gated_deltanet_yaad_fp32")
                raise ValueError("yaad_delta tensor entries must be strictly positive")
        elif non_empty:
            all_fin = torch.stack([torch.isfinite(ten).all() for ten in non_empty]).all()
            if not bool(all_fin.item()):
                raise ValueError("NON-FINITE input passed to fused_gated_deltanet_yaad_fp32")
    elif has_yaad_vals:
        if yaad_t is None:
            raise RuntimeError("Internal error: yaad_t is None when has_yaad_vals is True")
        if bool((yaad_t <= 0.0).any().item()):
            raise ValueError("yaad_delta tensor entries must be strictly positive")

    eff_backend = _resolve_backend(backend, dev)
    if (
        eff_backend == "triton"
        and d_k <= _TRITON_DELTANET_MAX_DIM
        and d_v <= _TRITON_DELTANET_MAX_DIM
    ):
        return _FusedGatedDeltaNetYaadFn.apply(
            q,
            k,
            v,
            alpha,
            beta,
            initial_state,
            yaad_t,
            yaad_s,
            int(chunk_size),
            bool(normalize_k),
            float(k_eps),
        )

    out64, state64 = gated_deltanet_yaad_fp64_reference(
        q,
        k,
        v,
        alpha,
        beta,
        initial_state=initial_state,
        yaad_delta=yaad_delta,
        normalize_k=bool(normalize_k),
        k_eps=float(k_eps),
    )
    return (
        _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32)),
        _attach_strict_fp32_backward_guard(state64.to(dtype=torch.float32)),
    )


def fused_f2_so2_retract_fp32(
    h: Tensor,
    delta: Tensor | None = None,
    *,
    preserve_radius: bool = False,
    backend: BackendMode = "auto",
    check_finite: bool = True,
) -> Tensor:
    """Fused pure IEEE FP32 ``F2`` pairwise ``(re, im)`` ``SO(2)`` unit-norm retraction.

    Uses internal ``tl.float64`` ``hypot`` norms so every non-zero ``(re, im)`` pair satisfies
    ``||z_k||_2 == 1.0`` within ``<= 1e-6`` across extreme scales ``1e-30 .. 1e30`` (or exact
    ``||out_k||_2 == ||h_k||_2`` tangent-sphere retraction when ``preserve_radius=True``).
    Fails closed (``ValueError``) on any NaN or Inf input.
    """
    h = _assert_strict_fp32_tensor(h, "h")
    assert_strict_ieee_fp32_runtime(h.device)
    if not isinstance(preserve_radius, bool) or not isinstance(check_finite, bool):
        raise TypeError("preserve_radius and check_finite must be strict bool")
    if h.ndim < 1:
        raise ValueError(f"h must have ndim >= 1, got shape {tuple(h.shape)}")
    if delta is not None:
        delta = _assert_strict_fp32_tensor(delta, "delta")
        if delta.device != h.device:
            raise ValueError(f"delta device {delta.device} != h device {h.device}")
        if delta.shape != h.shape:
            raise ValueError(f"delta shape {tuple(delta.shape)} != h shape {tuple(h.shape)}")

    if check_finite and h.numel() > 0:
        if delta is not None:
            flags = torch.stack([~torch.isfinite(h).all(), ~torch.isfinite(delta).all()])
            if bool(flags.any().item()):
                f_h, _f_d = [bool(x) for x in flags.tolist()]
                if f_h:
                    raise ValueError("NON-FINITE h passed to fused_f2_so2_retract_fp32")
                raise ValueError("NON-FINITE delta passed to fused_f2_so2_retract_fp32")
        elif not bool(torch.isfinite(h).all().item()):
            raise ValueError("NON-FINITE h passed to fused_f2_so2_retract_fp32")

    d_dim = int(h.shape[-1])
    d_pairs = d_dim // 2
    d_even = 2 * d_pairs
    # P1-5: Match frozen pairwise_phase_sphere_retract_fp64 bit-for-bit on odd trailing scalar
    if d_pairs == 0 or h.numel() == 0:
        res_empty = (h + delta) if delta is not None else h.clone()
        return _attach_strict_fp32_backward_guard(res_empty)

    eff_backend = _resolve_backend(backend, h.device)
    if eff_backend == "triton":
        h_even = h[..., :d_even]
        d_even_t = delta[..., :d_even] if delta is not None else None
        out_even = _FusedF2SO2RetractFn.apply(h_even, d_even_t, bool(preserve_radius))
        if d_even < d_dim:
            tail = (h[..., d_even:] + delta[..., d_even:]) if delta is not None else h[..., d_even:]
            return _attach_strict_fp32_backward_guard(torch.cat((out_even, tail), dim=-1))
        return out_even

    h64 = h.to(dtype=torch.float64)
    d64 = delta.to(dtype=torch.float64) if delta is not None else None
    out_even64 = _F2SO2RetractFP64Fn.apply(
        h64[..., :d_even],
        d64[..., :d_even] if d64 is not None else None,
        bool(preserve_radius),
        True,
    )
    if d_even < d_dim:
        tail64 = (h64[..., d_even:] + d64[..., d_even:]) if d64 is not None else h64[..., d_even:]
        out64 = torch.cat((out_even64, tail64), dim=-1)
    else:
        out64 = out_even64
    return _attach_strict_fp32_backward_guard(out64.to(dtype=torch.float32))


__all__ = [
    "DEFAULT_DELTANET_CHUNK_SIZE",
    "f2_so2_retract_fp64_reference",
    "fused_f2_so2_retract_fp32",
    "fused_gated_deltanet_yaad_fp32",
    "gated_deltanet_yaad_fp64_reference",
]
