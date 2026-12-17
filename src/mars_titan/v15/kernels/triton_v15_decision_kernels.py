"""Pure IEEE-754 FP32 Blackwell Triton Kernels for 20-Atom ``CRPS_mix + FZ0`` & KKT Projection.

Implements Commit 3B / Commit 4 Turbo (`K-C3-3` & `K-C3-5`) for dual Blackwell targets:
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
   Commit 4 uses a **two-kernel hybrid Double-Single (`hi + lo` via non-reassociating PTX
   ``.rn.f32`` inline assembly) + exact ``tl.float64`` cold fallback**:
   - Eliminates `100%` of `1:64` `FP64` ops on DS-safe rows (including sorted rows with tied
     quantiles via the exact `O(20)` tie theorem, sequential deterministic `K=19` loops with
     ZERO non-associative parallel `tl.associative_scan` over `ds_add`, Cody-Waite 3-part
     `ds_expm1`, algebraic cancellation-free `ds_log1p`/`u^2` series for `FZ0` near `e_s=1`,
     `exp(q_c) = expm1(q_c) + 1.0` reuse in backward, and cached quadrature weights).
   - Routes any row failing the exact `#2481` per-row guard predicate (non-finite, unsorted
     `q[k-1] > q[k]`, `max|q| > 8.5`, `|y| > 4096`, `|rec| > 4096`, subnormals, near-kink
     indicators, or `USE_FZ0 & e_s < 1e-4`) to the exact `tl.float64` fallback kernel with
     **zero host `.item()` syncs** (CUDA-Graph safe indirect persistent dispatch).
2. ``fused_box_neutral_kkt_proj_fp32``:
   Batched register-resident **exact ``tl.float64``** safeguarded Newton-bisection active-set
   KKT projection onto ``{lo <= w <= hi, sum(w) = target_sum, sum(|w|) <= gross_cap}``
   (keeping `FP64` `4e-16` bracket precision per `#2481`, never Double-Single!) with a **fused
   5-bit `int32` device-side bitmask validator** inside the forward kernel (replacing 70 eager
   GPU ops + H2D scalar copy while preserving exact exception precedence and zero weakened
   checks), plus a chunked zero-spill kernel for ``N in (1024, 4096]`` and optional
   ``out_err_flag`` for zero-sync CUDA Graph capture.
"""

from __future__ import annotations

import math
import struct
from collections import OrderedDict
from typing import Any, Literal

import torch
from torch import Tensor

from mars_titan.v15.kernels.triton_v15_ssa_kernels import (
    BackendMode,
    _assert_bool_mask,
    _assert_ieee_float_oracle_tensor,
    _assert_strict_fp32_tensor,
    _attach_strict_fp32_backward_guard,
    _resolve_backend,
    assert_strict_ieee_fp32_runtime,
)

# Mirrored directly from ``mars_titan.v15.families.unified_horizon_head`` (verified identical in
# tests) so importing this kernel module never triggers import-time ``cudnn.allow_tf32`` mutation.
CANONICAL_QUANTILE_LEVELS: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)


def compute_canonical_quadrature_weights(
    taus: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
) -> tuple[float, ...]:
    """Compute exact trapezoidal quadrature weights ``omega_j`` summing to ``1.0`` (§17.4 B)."""
    n_q = len(taus)
    if n_q < 2:
        raise ValueError("Quadrature requires at least 2 quantile levels")
    for idx in range(n_q - 1):
        if not (0.0 < taus[idx] < taus[idx + 1] < 1.0):
            raise ValueError(f"Quantile levels must be strictly increasing in (0, 1): {taus}")
    weights: list[float] = [0.5 * (taus[0] + taus[1])]
    for idx in range(1, n_q - 1):
        weights.append(0.5 * (taus[idx + 1] - taus[idx - 1]))
    weights.append(1.0 - 0.5 * (taus[-2] + taus[-1]))
    return tuple(weights)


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
_KKT_DIRECT_MAX_N: int = 1024
_KKT_CHUNK_SIZE: int = 1024

# Bounded LRU per-(canonical_device, quantile_levels) cache for constant quadrature weights:
# (omega_hi_f32[19], omega_lo_f32[19], pref_hi_f32[20], pref_lo_f32[20], omega_f64[19],
#  omega_tot_hi, omega_tot_lo)
_CRPS_OMEGA_CACHE_MAXSIZE: int = 64
_CRPS_OMEGA_CACHE: OrderedDict[
    tuple[tuple[str, int], tuple[float, ...]],
    tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float, float],
] = OrderedDict()

# Tiny per-device cached dummy tensors (canonicalized so ``cuda`` == ``cuda:0``).
_DUMMY_I8_CACHE: dict[tuple[str, int], Tensor] = {}
_DUMMY_I32_CACHE: dict[tuple[str, int], Tensor] = {}
_DUMMY_F32_CACHE: dict[tuple[str, int], Tensor] = {}


def _canon_device_key(device: torch.device) -> tuple[str, int]:
    """Normalize ``torch.device('cuda')`` and ``torch.device('cuda:0')`` to the same key."""
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        return ("cuda", idx)
    return (device.type, -1 if device.index is None else int(device.index))


def _storage_byte_span(ten: Tensor) -> tuple[int, int]:
    """Return absolute virtual byte span ``(lo_ptr, hi_ptr_exclusive)`` for overlap checks."""
    base_ptr = int(ten.untyped_storage().data_ptr())
    if base_ptr == 0 or ten.numel() == 0:
        return 0, 0
    elem_sz = int(ten.element_size())
    min_off = int(ten.storage_offset())
    max_off = min_off
    for dim_sz, dim_st in zip(ten.shape, ten.stride(), strict=True):
        span = (int(dim_sz) - 1) * int(dim_st)
        if span < 0:
            min_off += span
        else:
            max_off += span
    return base_ptr + min_off * elem_sz, base_ptr + (max_off + 1) * elem_sz


def _validate_kkt_out_err_flag(
    out_err_flag: Any,
    dev: torch.device,
    inputs: list[Tensor | None],
) -> Tensor:
    """Validate strict shape ``(1,)``, contiguous ``int32``, non-grad, disjoint-storage flag."""
    if (
        not isinstance(out_err_flag, Tensor)
        or out_err_flag.dtype != torch.int32
        or tuple(out_err_flag.shape) != (1,)
        or not out_err_flag.is_contiguous()
        or out_err_flag.device != dev
        or out_err_flag.requires_grad
    ):
        raise ValueError(
            "out_err_flag must be a contiguous non-grad torch.int32 Tensor of shape (1,) "
            f"on device {dev}"
        )
    f_lo, f_hi = _storage_byte_span(out_err_flag)
    if f_lo < f_hi:
        for inp in inputs:
            if inp is None or inp.device != dev:
                continue
            i_lo, i_hi = _storage_byte_span(inp)
            if i_lo < i_hi and f_lo < i_hi and i_lo < f_hi:
                raise ValueError("out_err_flag must not alias storage of any input tensor")
    return out_err_flag


def _split_f64_to_ds(val: float) -> tuple[float, float]:
    """Split an IEEE binary64 scalar into exact Double-Single ``(hi_f32, lo_f32)`` pair."""
    v = float(val)
    if not math.isfinite(v):
        return v, 0.0
    hi = float(struct.unpack("<f", struct.pack("<f", v))[0])
    if not math.isfinite(hi):
        return hi, 0.0
    lo = float(struct.unpack("<f", struct.pack("<f", v - hi))[0])
    return hi, lo


def _round_f32_to_f64(val: float) -> float:
    """Round Python float to IEEE binary32 and widen back to binary64 (matches Tensor f32->f64)."""
    return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])


def _f64_to_i64_bits(val: float) -> int:
    return int(struct.unpack("<q", struct.pack("<d", float(val)))[0])


def _get_crps_omega_tables(
    device: torch.device, quantile_levels: tuple[float, ...]
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float, float]:
    d_key = _canon_device_key(device)
    q_key = tuple(float(v) for v in quantile_levels)
    key = (d_key, q_key)
    hit = _CRPS_OMEGA_CACHE.get(key)
    if hit is not None and not any(isinstance(t, Tensor) and t.is_inference() for t in hit):
        _CRPS_OMEGA_CACHE.move_to_end(key)
        return hit
    target_dev = torch.device(f"cuda:{d_key[1]}") if d_key[0] == "cuda" else device
    w64_tuple = compute_canonical_quadrature_weights(q_key)
    with torch.inference_mode(False), torch.no_grad():
        w64 = torch.tensor(w64_tuple, device=target_dev, dtype=torch.float64)
        w_hi = w64.to(dtype=torch.float32)
        w_lo = (w64 - w_hi.to(dtype=torch.float64)).to(dtype=torch.float32)
        pref64_list = [0.0]
        acc = 0.0
        for wv in w64_tuple:
            acc += float(wv)
            pref64_list.append(acc)
        pref64 = torch.tensor(pref64_list, device=target_dev, dtype=torch.float64)
        pref_hi = pref64.to(dtype=torch.float32)
        pref_lo = (pref64 - pref_hi.to(dtype=torch.float64)).to(dtype=torch.float32)
    tot_hi, tot_lo = _split_f64_to_ds(acc)
    hit = (w_hi, w_lo, pref_hi, pref_lo, w64, tot_hi, tot_lo)
    while len(_CRPS_OMEGA_CACHE) >= _CRPS_OMEGA_CACHE_MAXSIZE:
        _CRPS_OMEGA_CACHE.popitem(last=False)
    _CRPS_OMEGA_CACHE[key] = hit
    return hit


def _get_dummy_i8(device: torch.device) -> Tensor:
    key = _canon_device_key(device)
    t = _DUMMY_I8_CACHE.get(key)
    if t is not None and not t.is_inference():
        return t
    target_dev = torch.device(f"cuda:{key[1]}") if key[0] == "cuda" else device
    with torch.inference_mode(False), torch.no_grad():
        t = torch.zeros((1,), device=target_dev, dtype=torch.int8)
    _DUMMY_I8_CACHE[key] = t
    return t


def _get_dummy_i32(device: torch.device) -> Tensor:
    key = _canon_device_key(device)
    t = _DUMMY_I32_CACHE.get(key)
    if t is not None and not t.is_inference():
        return t
    target_dev = torch.device(f"cuda:{key[1]}") if key[0] == "cuda" else device
    with torch.inference_mode(False), torch.no_grad():
        t = torch.zeros((1,), device=target_dev, dtype=torch.int32)
    _DUMMY_I32_CACHE[key] = t
    return t


def _get_dummy_f32(device: torch.device) -> Tensor:
    key = _canon_device_key(device)
    t = _DUMMY_F32_CACHE.get(key)
    if t is not None and not t.is_inference():
        return t
    target_dev = torch.device(f"cuda:{key[1]}") if key[0] == "cuda" else device
    with torch.inference_mode(False), torch.no_grad():
        t = torch.zeros((1,), device=target_dev, dtype=torch.float32)
    _DUMMY_F32_CACHE[key] = t
    return t


# ---------------------------------------------------------------------------
# 120-Digit Decimal-Verified Double-Single Constants (IEEE binary32 exact)
# ---------------------------------------------------------------------------
# 3-part Cody-Waite ln(2): LN2_HI & LN2_MID have 12 trailing zero mantissa bits
# so k * LN2_HI and k * LN2_MID are EXACT in FP32 for |k| <= 4096 (total err = 3.06e-24).
_C = tl.constexpr if _HAS_TRITON else (lambda v: v)

# Exact binary64 bit patterns for Triton 3.8 FP64 kernels (bare float literals truncate to f32!).
_DK_F64_BITS_NAN: Any = _C(_f64_to_i64_bits(float("nan")))
_DK_F64_BITS_1E_6: Any = _C(_f64_to_i64_bits(1e-6))
_DK_F64_BITS_1E_12: Any = _C(_f64_to_i64_bits(1e-12))
_DK_F64_BITS_1M1E_12: Any = _C(_f64_to_i64_bits(1.0 - 1e-12))
_DK_F64_BITS_1E_14: Any = _C(_f64_to_i64_bits(1e-14))
_DK_F64_BITS_1E_15: Any = _C(_f64_to_i64_bits(1e-15))
_DK_F64_BITS_4E_16: Any = _C(_f64_to_i64_bits(4e-16))
_DK_F64_BITS_1E300: Any = _C(_f64_to_i64_bits(1e300))

_DS_LN2_HI: Any = _C(0.693115234375)  # 0x3f317000
_DS_LN2_MID: Any = _C(3.193318843841553e-05)  # 0x3805f000
_DS_LN2_LO: Any = _C(1.2996506981721723e-08)
_DS_LN2_LO2: Any = _C(-8.78318373858934e-17)
_DS_INV_LN2: Any = _C(1.4426950216293335)
_DS_SQRT2: Any = _C(1.4142135381698608)

_DS_INV_FACT_2_HI: Any = _C(0.5)
_DS_INV_FACT_3_HI: Any = _C(0.1666666716337204)
_DS_INV_FACT_3_LO: Any = _C(-4.967053879312289e-09)
_DS_INV_FACT_4_HI: Any = _C(0.0416666679084301)
_DS_INV_FACT_4_LO: Any = _C(-1.2417634698280722e-09)
_DS_INV_FACT_5_HI: Any = _C(0.008333333767950535)
_DS_INV_FACT_5_LO: Any = _C(-4.34617203337595e-10)
_DS_INV_FACT_6_HI: Any = _C(0.0013888889225199819)
_DS_INV_FACT_6_LO: Any = _C(-3.3631094437103215e-11)
_DS_INV_FACT_7_HI: Any = _C(0.00019841270113829523)
_DS_INV_FACT_7_LO: Any = _C(-2.725596874933456e-12)
_DS_INV_FACT_8_HI: Any = _C(2.4801587642286904e-05)
_DS_INV_FACT_9_HI: Any = _C(2.7557318844628753e-06)
_DS_INV_FACT_10_HI: Any = _C(2.755731998149713e-07)
_DS_INV_FACT_11_HI: Any = _C(2.5052107943679403e-08)
_DS_INV_FACT_12_HI: Any = _C(2.0876755879584152e-09)
_DS_INV_FACT_13_HI: Any = _C(1.6059044372074283e-10)

_DS_INV_ODD_3_HI: Any = _C(0.3333333432674408)
_DS_INV_ODD_3_LO: Any = _C(-9.934107758624577e-09)
_DS_INV_ODD_5_HI: Any = _C(0.20000000298023224)
_DS_INV_ODD_5_LO: Any = _C(-2.9802322831784522e-09)
_DS_INV_ODD_7_HI: Any = _C(0.1428571492433548)
_DS_INV_ODD_7_LO: Any = _C(-6.38621200366174e-09)
_DS_INV_ODD_9_HI: Any = _C(0.1111111119389534)
_DS_INV_ODD_9_LO: Any = _C(-8.278422947149977e-10)
_DS_INV_ODD_11_HI: Any = _C(0.09090909361839294)
_DS_INV_ODD_11_LO: Any = _C(-2.709302115988521e-09)
_DS_INV_ODD_13_HI: Any = _C(0.07692307978868484)
_DS_INV_ODD_15_HI: Any = _C(0.06666667014360428)
_DS_INV_ODD_17_HI: Any = _C(0.05882352963089943)
_DS_INV_ODD_19_HI: Any = _C(0.05263157933950424)

_DS_PHI_0_HI: Any = _C(0.5)
_DS_PHI_1_HI: Any = _C(-0.6666666865348816)
_DS_PHI_1_LO: Any = _C(1.9868215517249155e-08)
_DS_PHI_2_HI: Any = _C(0.75)
_DS_PHI_3_HI: Any = _C(-0.800000011920929)
_DS_PHI_3_LO: Any = _C(1.1920929132713809e-08)
_DS_PHI_4_HI: Any = _C(0.8333333134651184)
_DS_PHI_4_LO: Any = _C(1.9868215517249155e-08)
_DS_PHI_5_HI: Any = _C(-0.8571428656578064)
_DS_PHI_5_LO: Any = _C(8.514949634275126e-09)
_DS_PHI_6_HI: Any = _C(0.875)
_DS_PHI_7_HI: Any = _C(-0.8888888955116272)
_DS_PHI_8_HI: Any = _C(0.8999999761581421)

_DS_ONE_M_1E12_HI: Any = _C(1.0)
_DS_ONE_M_1E12_LO: Any = _C(-1.0e-12)

# Exact per-row hybrid predicate bounds (#2481 §2.4 + Theorem 4.7 subnormal safety margin)
_DS_MAX_ABS_Q: Any = _C(8.5)
_DS_MAX_ABS_Y_REC: Any = _C(4096.0)
_DS_MIN_POS_P: Any = _C(2.0**-60)  # ~8.6736e-19
_DS_MIN_POS_VAL: Any = _C(2.0**-40)  # ~9.0949e-13 -> e_p + e_x >= -100 > -103 (Thm 4.7!)
_DS_MIN_FZ0_ES: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-4))[0]))
_DS_ONE_M_1E4_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1.0 - 1e-4))[0]))
_DS_LOG_MIN_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-20))[0]))
_DS_LOG_MAX_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e20))[0]))
_DS_SMALL_U_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 0.02))[0]))
_DS_SENTINEL_1E30_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e30))[0]))
_DS_NEG_SENTINEL_1E30_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", -1e30))[0]))
_DS_EPS_V_HI_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-6))[0]))
_DS_EPS_V_LO_F32: Any = _C(
    float(
        struct.unpack(
            "<f",
            struct.pack("<f", 1e-6 - float(struct.unpack("<f", struct.pack("<f", 1e-6))[0])),
        )[0]
    )
)
_DS_NEAR_1E10_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-10))[0]))
_DS_NEAR_1E11_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-11))[0]))
_DS_NEAR_1E13_F32: Any = _C(float(struct.unpack("<f", struct.pack("<f", 1e-13))[0]))


def _raise_kkt_error_bits(bits: int) -> None:
    """Decode fused 5-bit int32 error bitmask in exact legacy exception precedence."""
    if bits & 1:
        raise ValueError("NON-FINITE inputs passed to fused_box_neutral_kkt_proj_fp32")
    if bits & 2:
        raise ValueError("Infeasible box bounds: lo > hi")
    if bits & 4:
        raise ValueError("gross_cap must be >= 0")
    if bits & 8:
        raise ValueError("JOINT_CONSTRAINTS_INFEASIBLE: gross_cap cannot satisfy box/locked bounds")
    raise ValueError("JOINT_CONSTRAINTS_INFEASIBLE: target_sum infeasible under box + gross_cap")


# ---------------------------------------------------------------------------
# Triton Kernels: Pure IEEE-754 PTX .rn.f32 EFT Double-Single Primitives
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _f32_add_rn(a, b):
        return tl.inline_asm_elementwise(
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _f32_sub_rn(a, b):
        return tl.inline_asm_elementwise(
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _f32_mul_rn(a, b):
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _f32_fma_rn(a, b, c):
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _f32_div_rn(a, b):
        return tl.inline_asm_elementwise(
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _f32_rni_i32(a):
        return tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            "=r,f",
            [a],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _two_sum(a, b):
        """Knuth error-free transformation (EFT) guarded by PTX .rn.f32 barriers."""
        s = _f32_add_rn(a, b)
        v = _f32_sub_rn(s, a)
        e = _f32_add_rn(_f32_sub_rn(a, _f32_sub_rn(s, v)), _f32_sub_rn(b, v))
        return s, e

    @triton.jit
    def _quick_two_sum(a, b):
        """FastTwoSum EFT assuming |a| >= |b|, guarded by PTX .rn.f32 barriers."""
        s = _f32_add_rn(a, b)
        e = _f32_sub_rn(b, _f32_sub_rn(s, a))
        return s, e

    @triton.jit
    def _two_prod(a, b):
        """Exact FMA TwoProd EFT (zero contraction leakage across p via mul.rn.f32)."""
        p = _f32_mul_rn(a, b)
        e = _f32_fma_rn(a, b, -p)
        return p, e

    @triton.jit
    def _ds_add(ah, al, bh, bl):
        """Accurate IEEE Double-Single addition (<= 3 u^2, cancellation-safe)."""
        sh, sl = _two_sum(ah, bh)
        th, tl_ = _two_sum(al, bl)
        c = _f32_add_rn(sl, th)
        vh, vl = _quick_two_sum(sh, c)
        w = _f32_add_rn(tl_, vl)
        return _quick_two_sum(vh, w)

    @triton.jit
    def _ds_sub(ah, al, bh, bl):
        return _ds_add(ah, al, -bh, -bl)

    @triton.jit
    def _ds_mul(ah, al, bh, bl):
        """IEEE Double-Single multiplication via exact FMA TwoProd."""
        ph, pl = _two_prod(ah, bh)
        pl = _f32_fma_rn(ah, bl, pl)
        pl = _f32_fma_rn(al, bh, pl)
        return _quick_two_sum(ph, pl)

    @triton.jit
    def _ds_div(ah, al, bh, bl):
        """Full 48-bit Karp-Markstein Double-Single division (2 residual refinements, #2481 FM5)."""
        z0 = tl.zeros_like(ah)
        q1 = _f32_div_rn(ah, bh)
        p1h, p1l = _ds_mul(q1, z0, bh, bl)
        r1h, r1l = _ds_sub(ah, al, p1h, p1l)
        q2 = _f32_div_rn(_f32_add_rn(r1h, r1l), bh)
        qh, ql = _quick_two_sum(q1, q2)
        p2h, p2l = _ds_mul(qh, ql, bh, bl)
        r2h, r2l = _ds_sub(ah, al, p2h, p2l)
        q3 = _f32_div_rn(_f32_add_rn(r2h, r2l), bh)
        return _ds_add(qh, ql, q3, z0)

    @triton.jit
    def _ds_abs(ah, al):
        neg = (ah < 0.0) | ((ah == 0.0) & (al < 0.0))
        return tl.where(neg, -ah, ah), tl.where(neg, -al, al)

    @triton.jit
    def _ds_lt(ah, al, bh, bl):
        return (ah < bh) | ((ah == bh) & (al < bl))

    @triton.jit
    def _ds_le(ah, al, bh, bl):
        return (ah < bh) | ((ah == bh) & (al <= bl))

    @triton.jit
    def _ds_gt(ah, al, bh, bl):
        return (ah > bh) | ((ah == bh) & (al > bl))

    @triton.jit
    def _ds_eq(ah, al, bh, bl):
        return (ah == bh) & (al == bl)

    @triton.jit
    def _ds_expm1_f32(x):
        """48-bit pure .rn.f32 Cody-Waite degree-13 ``expm1(x)`` for ``|x| <= 12``."""
        z0 = tl.zeros_like(x)
        one = z0 + 1.0
        # Clamp safely so rejected lanes (routed to FP64 fallback) never overflow bit-shifts
        xs = tl.minimum(tl.maximum(x, -12.0), 12.0)
        k_i = _f32_rni_i32(_f32_mul_rn(xs, z0 + _DS_INV_LN2))
        k_f = k_i.to(tl.float32)

        # 3-part Cody-Waite range reduction (k*LN2_HI and k*LN2_MID exact in FP32 for |k| <= 4096)
        rh, rl = _two_sum(xs, -_f32_mul_rn(k_f, z0 + _DS_LN2_HI))
        rh, rl = _ds_sub(rh, rl, _f32_mul_rn(k_f, z0 + _DS_LN2_MID), z0)
        kl_h, kl_l = _two_prod(k_f, z0 + _DS_LN2_LO)
        kl_l = _f32_fma_rn(k_f, z0 + _DS_LN2_LO2, kl_l)
        rh, rl = _ds_sub(rh, rl, kl_h, kl_l)

        # Degree-13 Horner tail (n=13..8) in .rn.f32 (|r|^8/8! * 2^-24 < 3.1e-16)
        t = z0 + _DS_INV_FACT_13_HI
        t = _f32_fma_rn(rh, t, z0 + _DS_INV_FACT_12_HI)
        t = _f32_fma_rn(rh, t, z0 + _DS_INV_FACT_11_HI)
        t = _f32_fma_rn(rh, t, z0 + _DS_INV_FACT_10_HI)
        t = _f32_fma_rn(rh, t, z0 + _DS_INV_FACT_9_HI)
        t = _f32_fma_rn(rh, t, z0 + _DS_INV_FACT_8_HI)

        # Head (n=7..1) in Double-Single
        ph, pl = _ds_mul(t, z0, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_7_HI, z0 + _DS_INV_FACT_7_LO)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_6_HI, z0 + _DS_INV_FACT_6_LO)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_5_HI, z0 + _DS_INV_FACT_5_LO)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_4_HI, z0 + _DS_INV_FACT_4_LO)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_3_HI, z0 + _DS_INV_FACT_3_LO)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_FACT_2_HI, z0)
        ph, pl = _ds_mul(ph, pl, rh, rl)
        ph, pl = _ds_add(ph, pl, one, z0)
        ph, pl = _ds_mul(ph, pl, rh, rl)

        # Exact dyadic reconstruction: 2^k * expm1(r) + (2^k - 1) (2^k - 1 exact for |k| <= 23!)
        pow2k = ((127 + k_i) << 23).to(tl.float32, bitcast=True)
        eh = _f32_mul_rn(ph, pow2k)
        el = _f32_mul_rn(pl, pow2k)
        shift = _f32_sub_rn(pow2k, one)
        return _ds_add(eh, el, shift, z0)

    @triton.jit
    def _ds_log1p(uh, ul):
        """48-bit pure .rn.f32 ``log(1 + u)`` for ``|u| <= 0.42`` (zero cancellation near 0)."""
        z0 = tl.zeros_like(uh)
        two = z0 + 2.0
        one = z0 + 1.0
        dh, dl = _ds_add(uh, ul, two, z0)
        th, tl_ = _ds_div(uh, ul, dh, dl)
        t2h, t2l = _ds_mul(th, tl_, th, tl_)

        # Odd series 2 * t * (1 + t^2/3 + t^4/5 + ... + t^18/19)
        s = z0 + _DS_INV_ODD_19_HI
        s = _f32_fma_rn(t2h, s, z0 + _DS_INV_ODD_17_HI)
        s = _f32_fma_rn(t2h, s, z0 + _DS_INV_ODD_15_HI)
        s = _f32_fma_rn(t2h, s, z0 + _DS_INV_ODD_13_HI)

        ph, pl = _ds_mul(s, z0, t2h, t2l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_ODD_11_HI, z0 + _DS_INV_ODD_11_LO)
        ph, pl = _ds_mul(ph, pl, t2h, t2l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_ODD_9_HI, z0 + _DS_INV_ODD_9_LO)
        ph, pl = _ds_mul(ph, pl, t2h, t2l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_ODD_7_HI, z0 + _DS_INV_ODD_7_LO)
        ph, pl = _ds_mul(ph, pl, t2h, t2l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_ODD_5_HI, z0 + _DS_INV_ODD_5_LO)
        ph, pl = _ds_mul(ph, pl, t2h, t2l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_INV_ODD_3_HI, z0 + _DS_INV_ODD_3_LO)
        ph, pl = _ds_mul(ph, pl, t2h, t2l)
        ph, pl = _ds_add(ph, pl, one, z0)
        rh, rl = _ds_mul(ph, pl, th, tl_)
        return _f32_mul_rn(rh, two), _f32_mul_rn(rl, two)

    @triton.jit
    def _ds_log(xh, xl):
        """48-bit pure .rn.f32 ``log(x)`` for positive normal DS ``x``."""
        z0 = tl.zeros_like(xh)
        one = z0 + 1.0
        half = z0 + 0.5
        ok = (xh > _DS_LOG_MIN_F32) & (xh < _DS_LOG_MAX_F32)
        xhs = tl.where(ok, xh, one)
        xls = tl.where(ok, xl, z0)

        bits = xhs.to(tl.int32, bitcast=True)
        e_i = ((bits >> 23) & 0xFF) - 127
        inv_pow2e = ((127 - e_i) << 23).to(tl.float32, bitcast=True)
        mh = _f32_mul_rn(xhs, inv_pow2e)
        ml = _f32_mul_rn(xls, inv_pow2e)

        big = mh > _DS_SQRT2
        mh = tl.where(big, _f32_mul_rn(mh, half), mh)
        ml = tl.where(big, _f32_mul_rn(ml, half), ml)
        e_i = tl.where(big, e_i + 1, e_i)

        wh, wl = _ds_sub(mh, ml, one, z0)
        lh, ll = _ds_log1p(wh, wl)

        e_f = e_i.to(tl.float32)
        lh, ll = _ds_add(lh, ll, _f32_mul_rn(e_f, z0 + _DS_LN2_HI), z0)
        lh, ll = _ds_add(lh, ll, _f32_mul_rn(e_f, z0 + _DS_LN2_MID), z0)
        el_h, el_l = _two_prod(e_f, z0 + _DS_LN2_LO)
        el_l = _f32_fma_rn(e_f, z0 + _DS_LN2_LO2, el_l)
        return _ds_add(lh, ll, el_h, el_l)

    @triton.jit
    def _ds_fz0_core(v_sh, v_sl, e_sh, e_sl):
        """Cancellation-free 48-bit ``(v_s / e_s) + log(e_s) - 1`` (#2481 Witness 4B)."""
        z0 = tl.zeros_like(v_sh)
        one = z0 + 1.0
        # e_s >= v_s > 0 => diff = e_s - v_s >= 0, u = diff / v_s >= 0
        diff_h, diff_l = _ds_sub(e_sh, e_sl, v_sh, v_sl)
        uh, ul = _ds_div(diff_h, diff_l, v_sh, v_sl)
        small_u = uh <= _DS_SMALL_U_F32

        # When u <= 0.02: log(v_s) + phi(u), phi(u) = u^2 * sum (-1)^m (m+1)/(m+2) u^m
        dvh, dvl = _ds_sub(v_sh, v_sl, one, z0)
        near_v1 = tl.abs(dvh) <= 0.25
        lv1_h, lv1_l = _ds_log1p(tl.where(near_v1, dvh, z0), tl.where(near_v1, dvl, z0))
        lv2_h, lv2_l = _ds_log(tl.where(near_v1, one, v_sh), tl.where(near_v1, z0, v_sl))
        log_vh = tl.where(near_v1, lv1_h, lv2_h)
        log_vl = tl.where(near_v1, lv1_l, lv2_l)

        us_h = tl.where(small_u, uh, z0)
        us_l = tl.where(small_u, ul, z0)
        pt = z0 + _DS_PHI_8_HI
        pt = _f32_fma_rn(us_h, pt, z0 + _DS_PHI_7_HI)
        pt = _f32_fma_rn(us_h, pt, z0 + _DS_PHI_6_HI)
        ph, pl = _ds_mul(pt, z0, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_5_HI, z0 + _DS_PHI_5_LO)
        ph, pl = _ds_mul(ph, pl, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_4_HI, z0 + _DS_PHI_4_LO)
        ph, pl = _ds_mul(ph, pl, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_3_HI, z0 + _DS_PHI_3_LO)
        ph, pl = _ds_mul(ph, pl, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_2_HI, z0)
        ph, pl = _ds_mul(ph, pl, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_1_HI, z0 + _DS_PHI_1_LO)
        ph, pl = _ds_mul(ph, pl, us_h, us_l)
        ph, pl = _ds_add(ph, pl, z0 + _DS_PHI_0_HI, z0)
        u2h, u2l = _ds_mul(us_h, us_l, us_h, us_l)
        phi_h, phi_l = _ds_mul(u2h, u2l, ph, pl)
        res_small_h, res_small_l = _ds_add(log_vh, log_vl, phi_h, phi_l)

        # When u > 0.02: log(e_s) - (e_s - v_s) / e_s  (for u <= 0.25 uses log(v_s) + log1p(u))
        mid_u = (~small_u) & (uh <= 0.25)
        lu_h, lu_l = _ds_log1p(tl.where(mid_u, uh, z0), tl.where(mid_u, ul, z0))
        le_mid_h, le_mid_l = _ds_add(log_vh, log_vl, lu_h, lu_l)
        le_big_h, le_big_l = _ds_log(
            tl.where(small_u | mid_u, one, e_sh), tl.where(small_u | mid_u, z0, e_sl)
        )
        le_h = tl.where(mid_u, le_mid_h, le_big_h)
        le_l = tl.where(mid_u, le_mid_l, le_big_l)
        frac_h, frac_l = _ds_div(diff_h, diff_l, e_sh, e_sl)
        res_big_h, res_big_l = _ds_sub(le_h, le_l, frac_h, frac_l)

        return tl.where(small_u, res_small_h, res_big_h), tl.where(small_u, res_small_l, res_big_l)

    # -----------------------------------------------------------------------
    # Fast-Path 1-Thread-Per-Row Double-Single CRPS_mix + FZ0 Kernels
    # (0 FP64 ops, 0 bar.sync, 0 shfl.sync, 0 non-associative parallel scan!)
    # -----------------------------------------------------------------------

    _CRPS_DS_CONFIGS: list[Any] = [
        triton.Config({"BLOCK_R": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_R": 256}, num_warps=8, num_stages=2),
    ]

    @triton.autotune(
        configs=_CRPS_DS_CONFIGS,
        key=["HAS_MASK", "USE_FZ0"],
        reset_to_zero=["fb_cnt_ptr"],
    )
    @triton.jit
    def _crps_mix_fz0_fwd_ds_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        mask_ptr,
        omega_hi_ptr,
        omega_lo_ptr,
        out_ptr,
        out_lo_ptr,
        fb_idx_ptr,
        fb_cnt_ptr,
        R,
        CLAMP_HI,
        CLAMP_LO,
        FZ0_W_HI,
        FZ0_W_LO,
        FZ0_A_HI,
        FZ0_A_LO,
        FZ0_C0_HI,
        FZ0_C0_LO,
        HAS_MASK: tl.constexpr,
        USE_FZ0: tl.constexpr,
        WRITE_LO: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs_r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        r_in_bounds = offs_r < R
        if HAS_MASK:
            r_valid = r_in_bounds & (tl.load(mask_ptr + offs_r, mask=r_in_bounds, other=0) != 0)
        else:
            r_valid = r_in_bounds

        z0 = tl.zeros([BLOCK_R], dtype=tl.float32)
        one = z0 + 1.0
        pos_inf = tl.full([], float("inf"), dtype=tl.float32)
        clamp_hi = z0 + CLAMP_HI
        clamp_exact = CLAMP_LO == 0.0

        p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)
        rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)
        y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)

        # Scalar part of exact per-row #2481 hybrid DS predicate
        scal_fin = (
            (p_raw == p_raw)
            & (tl.abs(p_raw) < pos_inf)
            & (rec_raw == rec_raw)
            & (tl.abs(rec_raw) < pos_inf)
            & (y_raw == y_raw)
            & (tl.abs(y_raw) < pos_inf)
        )
        p_c = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
        omp_h, omp_l = _two_sum(one, -p_c)
        p_ok = ((p_c == 0.0) | (p_c >= _DS_MIN_POS_P)) & ((omp_h == 0.0) | (omp_h >= _DS_MIN_POS_P))
        y_ok = (tl.abs(y_raw) <= _DS_MAX_ABS_Y_REC) & (
            (y_raw == 0.0) | (tl.abs(y_raw) >= _DS_MIN_POS_VAL)
        )
        rec_ok = tl.abs(rec_raw) <= _DS_MAX_ABS_Y_REC
        ds_safe = r_valid & scal_fin & p_ok & y_ok & rec_ok
        if USE_FZ0:
            ds_safe = ds_safe & (
                (tl.abs(FZ0_C0_HI) <= 4096.0)
                & (FZ0_A_HI >= _DS_MIN_FZ0_ES)
                & (FZ0_A_HI <= _DS_ONE_M_1E4_F32)
                & (FZ0_W_HI <= 4096.0)
            )

        base_q = offs_r.to(tl.int64) * 19
        # Shift-invariance recentering around median atom q[9] (#2475 §3.1)
        q_mid_raw = tl.load(q_ptr + base_q + 9, mask=r_valid, other=0.0).to(tl.float32)
        q_mid_c = tl.minimum(tl.maximum(q_mid_raw, -clamp_hi), clamp_hi)
        xref_h, xref_l = _ds_expm1_f32(tl.where(ds_safe, q_mid_c, z0))

        # Ruin atom x_0 = rec - 1.0, exact in DS via TwoSum
        x0_h, x0_l = _two_sum(tl.where(ds_safe, rec_raw, z0), -one)
        x0c_h, x0c_l = _ds_sub(x0_h, x0_l, xref_h, xref_l)
        yc_h, yc_l = _ds_sub(tl.where(ds_safe, y_raw, z0), z0, xref_h, xref_l)

        d0yr_h, d0yr_l = _ds_sub(x0c_h, x0c_l, yc_h, yc_l)
        d0y_h, d0y_l = _ds_abs(d0yr_h, d0yr_l)
        t1_h, t1_l = _ds_mul(tl.where(ds_safe, p_c, z0), z0, d0y_h, d0y_l)
        t2s_h = z0
        t2s_l = z0
        t2r_h = z0
        t2r_l = z0
        sm_h = z0
        sm_l = z0
        smx_h = z0
        smx_l = z0
        q_prev_c = tl.full([BLOCK_R], _DS_NEG_SENTINEL_1E30_F32, dtype=tl.float32)

        # Streaming O(1)-register FZ0 state (exact stable lexicographic merge of atom 0)
        fz0_a_h = z0 + FZ0_A_HI
        fz0_a_l = z0 + FZ0_A_LO
        one_m_eps_h = z0 + _DS_ONE_M_1E12_HI
        one_m_eps_l = z0 + _DS_ONE_M_1E12_LO
        ruin_ins = tl.zeros([BLOCK_R], dtype=tl.int1)
        found_star = tl.zeros([BLOCK_R], dtype=tl.int1)
        cdf_h = z0
        cdf_l = z0
        smxb_h = z0
        smxb_l = z0
        xstar_h = z0
        xstar_l = z0
        xstarc_h = z0
        xstarc_l = z0
        clt_star_h = z0
        clt_star_l = z0
        smx_star_h = z0
        smx_star_l = z0
        p_cs = tl.where(ds_safe, p_c, z0)
        omph_s = tl.where(ds_safe, omp_h, z0)
        ompl_s = tl.where(ds_safe, omp_l, z0)

        # Deterministic sequential loop over k = 0..18 (ZERO non-associative parallel scan!)
        for k in tl.range(0, 19, loop_unroll_factor=1):
            qk_raw = tl.load(q_ptr + base_q + k, mask=r_valid, other=0.0).to(tl.float32)
            qk_fin = (qk_raw == qk_raw) & (tl.abs(qk_raw) < pos_inf)
            qk_ok = (
                qk_fin
                & (tl.abs(qk_raw) <= _DS_MAX_ABS_Q)
                & ((qk_raw == 0.0) | (tl.abs(qk_raw) >= _DS_MIN_POS_VAL))
            )
            if not clamp_exact:
                # For any f64 clamp > 0, |qk_f32| < f32(clamp) guarantees |qk_f32| < clamp strictly.
                qk_ok = qk_ok & (tl.abs(qk_raw) < clamp_hi)
            qk_c = tl.minimum(tl.maximum(qk_raw, -clamp_hi), clamp_hi)
            # #2481 Tied-Quantile O(20) Theorem: strictly `>` falls back, ties (`==`) stay fast!
            if k > 0:
                qk_ok = qk_ok & (q_prev_c <= qk_c)
            q_prev_c = qk_c
            ds_safe = ds_safe & qk_ok

            wk_h = z0 + tl.load(omega_hi_ptr + k).to(tl.float32)
            wk_l = z0 + tl.load(omega_lo_ptr + k).to(tl.float32)
            mk_h, mk_l = _ds_mul(omph_s, ompl_s, wk_h, wk_l)

            xk_h, xk_l = _ds_expm1_f32(tl.where(ds_safe, qk_c, z0))
            xkc_h, xkc_l = _ds_sub(xk_h, xk_l, xref_h, xref_l)

            # Term 1: sum m_k |x_k - y|
            dkyr_h, dkyr_l = _ds_sub(xkc_h, xkc_l, yc_h, yc_l)
            dky_h, dky_l = _ds_abs(dkyr_h, dkyr_l)
            mt1_h, mt1_l = _ds_mul(mk_h, mk_l, dky_h, dky_l)
            t1_h, t1_l = _ds_add(t1_h, t1_l, mt1_h, mt1_l)

            # Term 2 (ruin cross): p_c * sum m_k |x_k - x_0|
            dk0r_h, dk0r_l = _ds_sub(xkc_h, xkc_l, x0c_h, x0c_l)
            dk0_h, dk0_l = _ds_abs(dk0r_h, dk0r_l)
            mt2r_h, mt2r_l = _ds_mul(mk_h, mk_l, dk0_h, dk0_l)
            t2r_h, t2r_l = _ds_add(t2r_h, t2r_l, mt2r_h, mt2r_l)

            # Term 2 (survivor pairs, exact with ties!): sum_{k} m_k * (x_k * S_{m,<k} - S_{mx,<k})
            if k > 0:
                xsm_h, xsm_l = _ds_mul(xkc_h, xkc_l, sm_h, sm_l)
                dif_h, dif_l = _ds_sub(xsm_h, xsm_l, smx_h, smx_l)
                mt2s_h, mt2s_l = _ds_mul(mk_h, mk_l, dif_h, dif_l)
                t2s_h, t2s_l = _ds_add(t2s_h, t2s_l, mt2s_h, mt2s_l)
            sm_h, sm_l = _ds_add(sm_h, sm_l, mk_h, mk_l)
            mxk_h, mxk_l = _ds_mul(mk_h, mk_l, xkc_h, xkc_l)
            smx_h, smx_l = _ds_add(smx_h, smx_l, mxk_h, mxk_l)

            if USE_FZ0:
                # Insert atom 0 before first survivor k with x_0 <= x_k (stable tie-break: 0 < k+1)
                ins_now = (~ruin_ins) & _ds_le(x0_h, x0_l, xk_h, xk_l)
                # Guard ultra-near tie between x_0 and x_k to avoid order flip vs FP64
                dx0k = tl.abs(_f32_sub_rn(x0_h, xk_h))
                near_x0k = (
                    (~ruin_ins) & (dx0k < _DS_NEAR_1E10_F32) & (~_ds_eq(x0_h, x0_l, xk_h, xk_l))
                )
                ds_safe = ds_safe & (~near_x0k)

                c_le0_h, c_le0_l = _ds_add(cdf_h, cdf_l, p_cs, z0)
                da0_h, _da0_l = _ds_sub(c_le0_h, c_le0_l, fz0_a_h, fz0_a_l)
                d10_h, _d10_l = _ds_sub(c_le0_h, c_le0_l, one_m_eps_h, one_m_eps_l)
                near_a0 = (~found_star) & (tl.abs(da0_h) < _DS_NEAR_1E11_F32)
                near_10 = (~found_star) & (tl.abs(d10_h) < _DS_NEAR_1E13_F32)
                ds_safe = ds_safe & (~(ins_now & (near_a0 | near_10)))
                cand0 = (
                    ins_now
                    & (~found_star)
                    & (
                        _ds_le(fz0_a_h, fz0_a_l, c_le0_h, c_le0_l)
                        | _ds_le(one_m_eps_h, one_m_eps_l, c_le0_h, c_le0_l)
                    )
                )
                xstar_h = tl.where(cand0, x0_h, xstar_h)
                xstar_l = tl.where(cand0, x0_l, xstar_l)
                xstarc_h = tl.where(cand0, x0c_h, xstarc_h)
                xstarc_l = tl.where(cand0, x0c_l, xstarc_l)
                clt_star_h = tl.where(cand0, cdf_h, clt_star_h)
                clt_star_l = tl.where(cand0, cdf_l, clt_star_l)
                smx_star_h = tl.where(cand0, smxb_h, smx_star_h)
                smx_star_l = tl.where(cand0, smxb_l, smx_star_l)
                found_star = found_star | cand0
                mx0_h, mx0_l = _ds_mul(p_cs, z0, x0c_h, x0c_l)
                smxb_0_h, smxb_0_l = _ds_add(smxb_h, smxb_l, mx0_h, mx0_l)
                cdf_h = tl.where(ins_now, c_le0_h, cdf_h)
                cdf_l = tl.where(ins_now, c_le0_l, cdf_l)
                smxb_h = tl.where(ins_now, smxb_0_h, smxb_h)
                smxb_l = tl.where(ins_now, smxb_0_l, smxb_l)
                ruin_ins = ruin_ins | ins_now

                # Now process survivor atom k+1
                c_lek_h, c_lek_l = _ds_add(cdf_h, cdf_l, mk_h, mk_l)
                dak_h, _dak_l = _ds_sub(c_lek_h, c_lek_l, fz0_a_h, fz0_a_l)
                d1k_h, _d1k_l = _ds_sub(c_lek_h, c_lek_l, one_m_eps_h, one_m_eps_l)
                near_ak = (~found_star) & (tl.abs(dak_h) < _DS_NEAR_1E11_F32)
                near_1k = (~found_star) & (tl.abs(d1k_h) < _DS_NEAR_1E13_F32)
                ds_safe = ds_safe & (~(near_ak | near_1k))
                candk = (~found_star) & (
                    _ds_le(fz0_a_h, fz0_a_l, c_lek_h, c_lek_l)
                    | _ds_le(one_m_eps_h, one_m_eps_l, c_lek_h, c_lek_l)
                )
                xstar_h = tl.where(candk, xk_h, xstar_h)
                xstar_l = tl.where(candk, xk_l, xstar_l)
                xstarc_h = tl.where(candk, xkc_h, xstarc_h)
                xstarc_l = tl.where(candk, xkc_l, xstarc_l)
                clt_star_h = tl.where(candk, cdf_h, clt_star_h)
                clt_star_l = tl.where(candk, cdf_l, clt_star_l)
                smx_star_h = tl.where(candk, smxb_h, smx_star_h)
                smx_star_l = tl.where(candk, smxb_l, smx_star_l)
                found_star = found_star | candk
                cdf_h, cdf_l = c_lek_h, c_lek_l
                smxb_h, smxb_l = _ds_add(smxb_h, smxb_l, mxk_h, mxk_l)

        pr_h, pr_l = _ds_mul(p_cs, z0, t2r_h, t2r_l)
        t2_h, t2_l = _ds_add(pr_h, pr_l, t2s_h, t2s_l)
        crps_h, crps_l = _ds_sub(t1_h, t1_l, t2_h, t2_l)
        crps_neg = (crps_h < 0.0) | ((crps_h == 0.0) & (crps_l < 0.0))
        crps_h = tl.where(crps_neg, z0, crps_h)
        crps_l = tl.where(crps_neg, z0, crps_l)

        if USE_FZ0:
            # Handle atom 0 if x_0 > x_19 (appended at tail)
            cand_tail = (~ruin_ins) & (~found_star)
            xstar_h = tl.where(cand_tail, x0_h, xstar_h)
            xstar_l = tl.where(cand_tail, x0_l, xstar_l)
            xstarc_h = tl.where(cand_tail, x0c_h, xstarc_h)
            xstarc_l = tl.where(cand_tail, x0c_l, xstarc_l)
            clt_star_h = tl.where(cand_tail, cdf_h, clt_star_h)
            clt_star_l = tl.where(cand_tail, cdf_l, clt_star_l)
            smx_star_h = tl.where(cand_tail, smxb_h, smx_star_h)
            smx_star_l = tl.where(cand_tail, smxb_l, smx_star_l)
            found_star = found_star | cand_tail
            ds_safe = ds_safe & found_star

            ex_prod_h, ex_prod_l = _ds_mul(clt_star_h, clt_star_l, xstarc_h, xstarc_l)
            es_ex_h, es_ex_l = _ds_sub(ex_prod_h, ex_prod_l, smx_star_h, smx_star_l)
            es_ex_neg = (es_ex_h < 0.0) | ((es_ex_h == 0.0) & (es_ex_l < 0.0))
            es_ex_h = tl.where(es_ex_neg, z0, es_ex_h)
            es_ex_l = tl.where(es_ex_neg, z0, es_ex_l)

            var_h, var_l = -xstar_h, -xstar_l
            ex_div_h, ex_div_l = _ds_div(es_ex_h, es_ex_l, fz0_a_h, fz0_a_l)
            es_h, es_l = _ds_add(var_h, var_l, ex_div_h, ex_div_l)

            c0_h = z0 + FZ0_C0_HI
            c0_l = z0 + FZ0_C0_LO
            v_raw_h, v_raw_l = _ds_add(var_h, var_l, c0_h, c0_l)
            e_raw_h, e_raw_l = _ds_add(es_h, es_l, c0_h, c0_l)
            eps_v_h = z0 + _DS_EPS_V_HI_F32
            eps_v_l = z0 + _DS_EPS_V_LO_F32
            v_ok_c = _ds_gt(v_raw_h, v_raw_l, eps_v_h, eps_v_l)
            v_sh = tl.where(v_ok_c, v_raw_h, eps_v_h)
            v_sl = tl.where(v_ok_c, v_raw_l, eps_v_l)
            e_gt_v = _ds_gt(e_raw_h, e_raw_l, v_sh, v_sl)
            e_sh = tl.where(e_gt_v, e_raw_h, v_sh)
            e_sl = tl.where(e_gt_v, e_raw_l, v_sl)

            # Exact #2481 guard: e_s >= 1e-4 (and safe non-zero denominators on bad lanes)
            ds_safe = ds_safe & (e_sh >= _DS_MIN_FZ0_ES) & (v_sh >= _DS_EPS_V_HI_F32)
            v_sh_s = tl.where(ds_safe, v_sh, one)
            v_sl_s = tl.where(ds_safe, v_sl, z0)
            e_sh_s = tl.where(ds_safe, e_sh, one)
            e_sl_s = tl.where(ds_safe, e_sl, z0)

            ls_h, ls_l = _ds_add(-tl.where(ds_safe, y_raw, z0), z0, c0_h, c0_l)
            l_m_v_h, l_m_v_l = _ds_sub(ls_h, ls_l, v_sh_s, v_sl_s)
            near_lv = tl.abs(l_m_v_h) < _DS_NEAR_1E10_F32
            ds_safe = ds_safe & (~near_lv)
            exceed = _ds_le(v_sh_s, v_sl_s, ls_h, ls_l)
            ae_h, ae_l = _ds_mul(fz0_a_h, fz0_a_l, e_sh_s, e_sl_s)
            ext_h, ext_l = _ds_div(l_m_v_h, l_m_v_l, ae_h, ae_l)
            ext_h = tl.where(exceed, ext_h, z0)
            ext_l = tl.where(exceed, ext_l, z0)

            core_h, core_l = _ds_fz0_core(v_sh_s, v_sl_s, e_sh_s, e_sl_s)
            fz_h, fz_l = _ds_add(ext_h, ext_l, core_h, core_l)
            fz_neg = (fz_h < 0.0) | ((fz_h == 0.0) & (fz_l < 0.0))
            fz_h = tl.where(fz_neg, z0, fz_h)
            fz_l = tl.where(fz_neg, z0, fz_l)
            wfz_h, wfz_l = _ds_mul(z0 + FZ0_W_HI, z0 + FZ0_W_LO, fz_h, fz_l)
            tot_h, tot_l = _ds_add(crps_h, crps_l, wfz_h, wfz_l)
        else:
            tot_h, tot_l = crps_h, crps_l

        # Store masked-out rows as 0.0 and DS-safe rows directly; record rare fallback indices!
        need_fb = r_valid & (~ds_safe)
        write_mask = r_in_bounds & (~need_fb)
        out_hi = tl.where(r_valid, _f32_add_rn(tot_h, tot_l), z0)
        tl.store(out_ptr + offs_r, out_hi, mask=write_mask, eviction_policy="evict_first")
        if WRITE_LO:
            # Residual relative to stored out_hi so out_hi.double() + out_lo.double() == tot
            res_h, res_l = _ds_sub(tot_h, tot_l, out_hi, z0)
            out_lo = tl.where(r_valid, _f32_add_rn(res_h, res_l), z0)
            tl.store(out_lo_ptr + offs_r, out_lo, mask=write_mask, eviction_policy="evict_first")

        if tl.sum(need_fb.to(tl.int32), axis=0) > 0:
            fb_i32 = need_fb.to(tl.int32)
            local_off = tl.cumsum(fb_i32, axis=0) - 1
            n_blk = tl.sum(fb_i32, axis=0)
            base_slot = tl.atomic_add(fb_cnt_ptr, n_blk)
            dst_slot = base_slot + local_off
            tl.store(
                fb_idx_ptr + dst_slot,
                offs_r.to(tl.int32),
                mask=need_fb & (dst_slot < R),
            )

    @triton.autotune(
        configs=_CRPS_DS_CONFIGS,
        key=["HAS_MASK", "USE_FZ0"],
        reset_to_zero=["fb_cnt_ptr"],
    )
    @triton.jit
    def _crps_mix_fz0_bwd_ds_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        mask_ptr,
        omega_hi_ptr,
        omega_lo_ptr,
        pref_hi_ptr,
        pref_lo_ptr,
        grad_out_ptr,
        dq_ptr,
        dp_ptr,
        drec_ptr,
        fb_idx_ptr,
        fb_cnt_ptr,
        R,
        CLAMP_HI,
        CLAMP_LO,
        FZ0_W_HI,
        FZ0_W_LO,
        FZ0_A_HI,
        FZ0_A_LO,
        FZ0_C0_HI,
        FZ0_C0_LO,
        OMEGA_TOT_HI,
        OMEGA_TOT_LO,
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

        z0 = tl.zeros([BLOCK_R], dtype=tl.float32)
        one = z0 + 1.0
        pos_inf = tl.full([], float("inf"), dtype=tl.float32)
        clamp_hi = z0 + CLAMP_HI
        clamp_exact = CLAMP_LO == 0.0

        p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)
        rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)
        y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)
        g_row = tl.load(grad_out_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float32)

        scal_fin = (
            (p_raw == p_raw)
            & (tl.abs(p_raw) < pos_inf)
            & (rec_raw == rec_raw)
            & (tl.abs(rec_raw) < pos_inf)
            & (y_raw == y_raw)
            & (tl.abs(y_raw) < pos_inf)
            & (g_row == g_row)
            & (tl.abs(g_row) < pos_inf)
        )
        p_c = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
        p_in_range = (p_raw > 0.0) & (p_raw < 1.0)
        omp_h, omp_l = _two_sum(one, -p_c)
        p_ok = ((p_c == 0.0) | (p_c >= _DS_MIN_POS_P)) & ((omp_h == 0.0) | (omp_h >= _DS_MIN_POS_P))
        y_ok = (tl.abs(y_raw) <= _DS_MAX_ABS_Y_REC) & (
            (y_raw == 0.0) | (tl.abs(y_raw) >= _DS_MIN_POS_VAL)
        )
        rec_ok = tl.abs(rec_raw) <= _DS_MAX_ABS_Y_REC
        g_ok = (tl.abs(g_row) <= 4096.0) & ((g_row == 0.0) | (tl.abs(g_row) >= _DS_MIN_POS_VAL))
        ds_safe = r_valid & scal_fin & p_ok & y_ok & rec_ok & g_ok
        if USE_FZ0:
            ds_safe = ds_safe & (
                (tl.abs(FZ0_C0_HI) <= 4096.0)
                & (FZ0_A_HI >= _DS_MIN_FZ0_ES)
                & (FZ0_A_HI <= _DS_ONE_M_1E4_F32)
                & (FZ0_W_HI <= 4096.0)
            )

        base_q = offs_r.to(tl.int64) * 19
        q_mid_raw = tl.load(q_ptr + base_q + 9, mask=r_valid, other=0.0).to(tl.float32)
        q_mid_c = tl.minimum(tl.maximum(q_mid_raw, -clamp_hi), clamp_hi)
        xref_h, xref_l = _ds_expm1_f32(tl.where(ds_safe, q_mid_c, z0))

        x0_h, x0_l = _two_sum(tl.where(ds_safe, rec_raw, z0), -one)
        x0c_h, x0c_l = _ds_sub(x0_h, x0_l, xref_h, xref_l)
        yc_h, yc_l = _ds_sub(tl.where(ds_safe, y_raw, z0), z0, xref_h, xref_l)

        d0y_h, d0y_l = _ds_sub(x0c_h, x0c_l, yc_h, yc_l)
        abs0y_h, abs0y_l = _ds_abs(d0y_h, d0y_l)
        sgn0y = tl.where(
            _ds_gt(d0y_h, d0y_l, z0, z0), one, tl.where(_ds_lt(d0y_h, d0y_l, z0, z0), -one, z0)
        )

        p_cs = tl.where(ds_safe, p_c, z0)
        omph_s = tl.where(ds_safe, omp_h, z0)
        ompl_s = tl.where(ds_safe, omp_l, z0)
        msurv_tot_h, msurv_tot_l = _ds_mul(omph_s, ompl_s, z0 + OMEGA_TOT_HI, z0 + OMEGA_TOT_LO)

        t1_h, t1_l = _ds_mul(p_cs, z0, abs0y_h, abs0y_l)
        t2s_h = z0
        t2s_l = z0
        e_abs0_h = z0
        e_abs0_l = z0
        e_sgn0_h = z0
        e_sgn0_l = z0
        sm_h = z0
        sm_l = z0
        smx_tot_h = z0
        smx_tot_l = z0
        q_prev_c = tl.full([BLOCK_R], _DS_NEG_SENTINEL_1E30_F32, dtype=tl.float32)
        has_tie = tl.zeros([BLOCK_R], dtype=tl.int1)

        fz0_a_h = z0 + FZ0_A_HI
        fz0_a_l = z0 + FZ0_A_LO
        one_m_eps_h = z0 + _DS_ONE_M_1E12_HI
        one_m_eps_l = z0 + _DS_ONE_M_1E12_LO
        ruin_ins = tl.zeros([BLOCK_R], dtype=tl.int1)
        found_star = tl.zeros([BLOCK_R], dtype=tl.int1)
        cdf_h = z0
        cdf_l = z0
        smxb_h = z0
        smxb_l = z0
        xstar_h = z0
        xstar_l = z0
        xstarc_h = z0
        xstarc_l = z0
        kstar_i = tl.full([BLOCK_R], 99, dtype=tl.int32)
        clt_star_h = z0
        clt_star_l = z0
        smx_star_h = z0
        smx_star_l = z0

        # Pass 1: Sequential O(19) scan for row scalars & exact #2481 guard
        for k in tl.range(0, 19, loop_unroll_factor=1):
            qk_raw = tl.load(q_ptr + base_q + k, mask=r_valid, other=0.0).to(tl.float32)
            qk_fin = (qk_raw == qk_raw) & (tl.abs(qk_raw) < pos_inf)
            qk_ok = (
                qk_fin
                & (tl.abs(qk_raw) <= _DS_MAX_ABS_Q)
                & ((qk_raw == 0.0) | (tl.abs(qk_raw) >= _DS_MIN_POS_VAL))
            )
            if not clamp_exact:
                # For any f64 clamp > 0, |qk_f32| < f32(clamp) guarantees |qk_f32| < clamp strictly.
                qk_ok = qk_ok & (tl.abs(qk_raw) < clamp_hi)
            qk_c = tl.minimum(tl.maximum(qk_raw, -clamp_hi), clamp_hi)
            if k > 0:
                qk_ok = qk_ok & (q_prev_c <= qk_c)
                has_tie = has_tie | (q_prev_c == qk_c)
            q_prev_c = qk_c
            ds_safe = ds_safe & qk_ok

            wk_h = z0 + tl.load(omega_hi_ptr + k).to(tl.float32)
            wk_l = z0 + tl.load(omega_lo_ptr + k).to(tl.float32)
            mk_h, mk_l = _ds_mul(omph_s, ompl_s, wk_h, wk_l)

            xk_h, xk_l = _ds_expm1_f32(tl.where(ds_safe, qk_c, z0))
            xkc_h, xkc_l = _ds_sub(xk_h, xk_l, xref_h, xref_l)

            dky_h, dky_l = _ds_sub(xkc_h, xkc_l, yc_h, yc_l)
            near_ky = (tl.abs(dky_h) < _DS_NEAR_1E11_F32) & (
                ~_ds_eq(xk_h, xk_l, tl.where(ds_safe, y_raw, z0), z0)
            )
            ds_safe = ds_safe & (~near_ky)
            absky_h, absky_l = _ds_abs(dky_h, dky_l)
            mt1_h, mt1_l = _ds_mul(mk_h, mk_l, absky_h, absky_l)
            t1_h, t1_l = _ds_add(t1_h, t1_l, mt1_h, mt1_l)

            dk0_h, dk0_l = _ds_sub(xkc_h, xkc_l, x0c_h, x0c_l)
            near_k0 = (tl.abs(dk0_h) < _DS_NEAR_1E11_F32) & (~_ds_eq(xk_h, xk_l, x0_h, x0_l))
            ds_safe = ds_safe & (~near_k0)
            absk0_h, absk0_l = _ds_abs(dk0_h, dk0_l)
            ea0_h, ea0_l = _ds_mul(mk_h, mk_l, absk0_h, absk0_l)
            e_abs0_h, e_abs0_l = _ds_add(e_abs0_h, e_abs0_l, ea0_h, ea0_l)

            sgn_k0 = tl.where(
                _ds_gt(dk0_h, dk0_l, z0, z0), one, tl.where(_ds_lt(dk0_h, dk0_l, z0, z0), -one, z0)
            )
            e_sgn0_h, e_sgn0_l = _ds_add(
                e_sgn0_h, e_sgn0_l, _f32_mul_rn(-sgn_k0, mk_h), _f32_mul_rn(-sgn_k0, mk_l)
            )

            if k > 0:
                xsm_h, xsm_l = _ds_mul(xkc_h, xkc_l, sm_h, sm_l)
                dif_h, dif_l = _ds_sub(xsm_h, xsm_l, smx_tot_h, smx_tot_l)
                mt2s_h, mt2s_l = _ds_mul(mk_h, mk_l, dif_h, dif_l)
                t2s_h, t2s_l = _ds_add(t2s_h, t2s_l, mt2s_h, mt2s_l)
            sm_h, sm_l = _ds_add(sm_h, sm_l, mk_h, mk_l)
            mxk_h, mxk_l = _ds_mul(mk_h, mk_l, xkc_h, xkc_l)
            smx_tot_h, smx_tot_l = _ds_add(smx_tot_h, smx_tot_l, mxk_h, mxk_l)

            if USE_FZ0:
                ins_now = (~ruin_ins) & _ds_le(x0_h, x0_l, xk_h, xk_l)
                dx0k = tl.abs(_f32_sub_rn(x0_h, xk_h))
                near_x0k = (
                    (~ruin_ins) & (dx0k < _DS_NEAR_1E10_F32) & (~_ds_eq(x0_h, x0_l, xk_h, xk_l))
                )
                ds_safe = ds_safe & (~near_x0k)
                c_le0_h, c_le0_l = _ds_add(cdf_h, cdf_l, p_cs, z0)
                da0_h, _da0_l = _ds_sub(c_le0_h, c_le0_l, fz0_a_h, fz0_a_l)
                d10_h, _d10_l = _ds_sub(c_le0_h, c_le0_l, one_m_eps_h, one_m_eps_l)
                near_a0 = (~found_star) & (tl.abs(da0_h) < _DS_NEAR_1E11_F32)
                near_10 = (~found_star) & (tl.abs(d10_h) < _DS_NEAR_1E13_F32)
                ds_safe = ds_safe & (~(ins_now & (near_a0 | near_10)))
                cand0 = (
                    ins_now
                    & (~found_star)
                    & (
                        _ds_le(fz0_a_h, fz0_a_l, c_le0_h, c_le0_l)
                        | _ds_le(one_m_eps_h, one_m_eps_l, c_le0_h, c_le0_l)
                    )
                )
                xstar_h = tl.where(cand0, x0_h, xstar_h)
                xstar_l = tl.where(cand0, x0_l, xstar_l)
                xstarc_h = tl.where(cand0, x0c_h, xstarc_h)
                xstarc_l = tl.where(cand0, x0c_l, xstarc_l)
                kstar_i = tl.where(cand0, 0, kstar_i)
                clt_star_h = tl.where(cand0, cdf_h, clt_star_h)
                clt_star_l = tl.where(cand0, cdf_l, clt_star_l)
                smx_star_h = tl.where(cand0, smxb_h, smx_star_h)
                smx_star_l = tl.where(cand0, smxb_l, smx_star_l)
                found_star = found_star | cand0
                mx0_h, mx0_l = _ds_mul(p_cs, z0, x0c_h, x0c_l)
                smxb_0_h, smxb_0_l = _ds_add(smxb_h, smxb_l, mx0_h, mx0_l)
                cdf_h = tl.where(ins_now, c_le0_h, cdf_h)
                cdf_l = tl.where(ins_now, c_le0_l, cdf_l)
                smxb_h = tl.where(ins_now, smxb_0_h, smxb_h)
                smxb_l = tl.where(ins_now, smxb_0_l, smxb_l)
                ruin_ins = ruin_ins | ins_now

                c_lek_h, c_lek_l = _ds_add(cdf_h, cdf_l, mk_h, mk_l)
                dak_h, _dak_l = _ds_sub(c_lek_h, c_lek_l, fz0_a_h, fz0_a_l)
                d1k_h, _d1k_l = _ds_sub(c_lek_h, c_lek_l, one_m_eps_h, one_m_eps_l)
                near_ak = (~found_star) & (tl.abs(dak_h) < _DS_NEAR_1E11_F32)
                near_1k = (~found_star) & (tl.abs(d1k_h) < _DS_NEAR_1E13_F32)
                ds_safe = ds_safe & (~(near_ak | near_1k))
                candk = (~found_star) & (
                    _ds_le(fz0_a_h, fz0_a_l, c_lek_h, c_lek_l)
                    | _ds_le(one_m_eps_h, one_m_eps_l, c_lek_h, c_lek_l)
                )
                xstar_h = tl.where(candk, xk_h, xstar_h)
                xstar_l = tl.where(candk, xk_l, xstar_l)
                xstarc_h = tl.where(candk, xkc_h, xstarc_h)
                xstarc_l = tl.where(candk, xkc_l, xstarc_l)
                kstar_i = tl.where(candk, k + 1, kstar_i)
                clt_star_h = tl.where(candk, cdf_h, clt_star_h)
                clt_star_l = tl.where(candk, cdf_l, clt_star_l)
                smx_star_h = tl.where(candk, smxb_h, smx_star_h)
                smx_star_l = tl.where(candk, smxb_l, smx_star_l)
                found_star = found_star | candk
                cdf_h, cdf_l = c_lek_h, c_lek_l
                smxb_h, smxb_l = _ds_add(smxb_h, smxb_l, mxk_h, mxk_l)

        pr_h, pr_l = _ds_mul(p_cs, z0, e_abs0_h, e_abs0_l)
        t2_h, t2_l = _ds_add(pr_h, pr_l, t2s_h, t2s_l)
        crps_raw_h, crps_raw_l = _ds_sub(t1_h, t1_l, t2_h, t2_l)
        near_crps0 = (tl.abs(crps_raw_h) < _DS_NEAR_1E11_F32) & (
            ~_ds_eq(crps_raw_h, crps_raw_l, z0, z0)
        )
        ds_safe = ds_safe & (~near_crps0)
        crps_pos = _ds_gt(crps_raw_h, crps_raw_l, z0, z0)

        # Scalar FZ0 adjoints
        wfz_de_a_h = z0
        wfz_de_a_l = z0
        wfz_kstar_h = z0
        wfz_kstar_l = z0
        if USE_FZ0:
            cand_tail = (~ruin_ins) & (~found_star)
            xstar_h = tl.where(cand_tail, x0_h, xstar_h)
            xstar_l = tl.where(cand_tail, x0_l, xstar_l)
            xstarc_h = tl.where(cand_tail, x0c_h, xstarc_h)
            xstarc_l = tl.where(cand_tail, x0c_l, xstarc_l)
            kstar_i = tl.where(cand_tail, 0, kstar_i)
            clt_star_h = tl.where(cand_tail, cdf_h, clt_star_h)
            clt_star_l = tl.where(cand_tail, cdf_l, clt_star_l)
            smx_star_h = tl.where(cand_tail, smxb_h, smx_star_h)
            smx_star_l = tl.where(cand_tail, smxb_l, smx_star_l)
            found_star = found_star | cand_tail
            ds_safe = ds_safe & found_star

            ex_prod_h, ex_prod_l = _ds_mul(clt_star_h, clt_star_l, xstarc_h, xstarc_l)
            es_ex_h, es_ex_l = _ds_sub(ex_prod_h, ex_prod_l, smx_star_h, smx_star_l)
            es_ex_neg = (es_ex_h < 0.0) | ((es_ex_h == 0.0) & (es_ex_l < 0.0))
            es_ex_h = tl.where(es_ex_neg, z0, es_ex_h)
            es_ex_l = tl.where(es_ex_neg, z0, es_ex_l)

            var_h, var_l = -xstar_h, -xstar_l
            ex_div_h, ex_div_l = _ds_div(es_ex_h, es_ex_l, fz0_a_h, fz0_a_l)
            es_h, es_l = _ds_add(var_h, var_l, ex_div_h, ex_div_l)

            c0_h = z0 + FZ0_C0_HI
            c0_l = z0 + FZ0_C0_LO
            v_raw_h, v_raw_l = _ds_add(var_h, var_l, c0_h, c0_l)
            e_raw_h, e_raw_l = _ds_add(es_h, es_l, c0_h, c0_l)
            eps_v_h = z0 + _DS_EPS_V_HI_F32
            eps_v_l = z0 + _DS_EPS_V_LO_F32
            ds_safe = ds_safe & (tl.abs(_f32_sub_rn(v_raw_h, eps_v_h)) > _DS_NEAR_1E10_F32)
            v_unclamped = _ds_gt(v_raw_h, v_raw_l, eps_v_h, eps_v_l)
            v_sh = tl.where(v_unclamped, v_raw_h, eps_v_h)
            v_sl = tl.where(v_unclamped, v_raw_l, eps_v_l)
            er_mv_h, er_mv_l = _ds_sub(e_raw_h, e_raw_l, v_sh, v_sl)
            ds_safe = ds_safe & (
                (tl.abs(er_mv_h) > _DS_NEAR_1E10_F32) | _ds_eq(e_raw_h, e_raw_l, v_sh, v_sl)
            )
            e_gt_v = _ds_gt(e_raw_h, e_raw_l, v_sh, v_sl)
            e_sh = tl.where(e_gt_v, e_raw_h, v_sh)
            e_sl = tl.where(e_gt_v, e_raw_l, v_sl)

            ds_safe = ds_safe & (e_sh >= _DS_MIN_FZ0_ES) & (v_sh >= _DS_EPS_V_HI_F32)
            v_sh_s = tl.where(ds_safe, v_sh, one)
            v_sl_s = tl.where(ds_safe, v_sl, z0)
            e_sh_s = tl.where(ds_safe, e_sh, one)
            e_sl_s = tl.where(ds_safe, e_sl, z0)

            ls_h, ls_l = _ds_add(-tl.where(ds_safe, y_raw, z0), z0, c0_h, c0_l)
            l_m_v_h, l_m_v_l = _ds_sub(ls_h, ls_l, v_sh_s, v_sl_s)
            ds_safe = ds_safe & (tl.abs(l_m_v_h) > _DS_NEAR_1E10_F32)
            exceed = _ds_le(v_sh_s, v_sl_s, ls_h, ls_l)

            inv_a_h, inv_a_l = _ds_div(one, z0, fz0_a_h, fz0_a_l)
            inv_e_h, inv_e_l = _ds_div(one, z0, e_sh_s, e_sl_s)
            inv_e2_h, inv_e2_l = _ds_mul(inv_e_h, inv_e_l, inv_e_h, inv_e_l)

            lmv_a_h, lmv_a_l = _ds_mul(l_m_v_h, l_m_v_l, inv_a_h, inv_a_l)
            lmv_a_h = tl.where(exceed, lmv_a_h, z0)
            lmv_a_l = tl.where(exceed, lmv_a_l, z0)
            ext_h, ext_l = _ds_mul(lmv_a_h, lmv_a_l, inv_e_h, inv_e_l)
            core_h, core_l = _ds_fz0_core(v_sh_s, v_sl_s, e_sh_s, e_sl_s)
            fz_raw_h, fz_raw_l = _ds_add(ext_h, ext_l, core_h, core_l)
            ds_safe = ds_safe & (
                (tl.abs(fz_raw_h) > _DS_NEAR_1E10_F32) | _ds_eq(fz_raw_h, fz_raw_l, z0, z0)
            )
            fz_pos = _ds_gt(fz_raw_h, fz_raw_l, z0, z0)

            ind_a_h = tl.where(exceed, inv_a_h, z0)
            ind_a_l = tl.where(exceed, inv_a_l, z0)
            oma_h, oma_l = _ds_sub(one, z0, ind_a_h, ind_a_l)
            dfz_dvs_h, dfz_dvs_l = _ds_mul(oma_h, oma_l, inv_e_h, inv_e_l)
            dfz_dvs_h = tl.where(fz_pos, dfz_dvs_h, z0)
            dfz_dvs_l = tl.where(fz_pos, dfz_dvs_l, z0)

            num_es_h, num_es_l = _ds_add(v_sh_s, v_sl_s, lmv_a_h, lmv_a_l)
            # (e_s - num_es) / e_s^2 avoids extra cancellation when e_s ~= num_es!
            en_h, en_l = _ds_sub(e_sh_s, e_sl_s, num_es_h, num_es_l)
            dfz_des_h, dfz_des_l = _ds_mul(en_h, en_l, inv_e2_h, inv_e2_l)
            dfz_des_h = tl.where(fz_pos, dfz_des_h, z0)
            dfz_des_l = tl.where(fz_pos, dfz_des_l, z0)

            dfz_de_h = tl.where(e_gt_v, dfz_des_h, z0)
            dfz_de_l = tl.where(e_gt_v, dfz_des_l, z0)
            dv_add_h, dv_add_l = _ds_add(
                dfz_dvs_h,
                dfz_dvs_l,
                tl.where(e_gt_v, z0, dfz_des_h),
                tl.where(e_gt_v, z0, dfz_des_l),
            )
            dfz_dv_h = tl.where(v_unclamped, dv_add_h, z0)
            dfz_dv_l = tl.where(v_unclamped, dv_add_l, z0)

            rem_h, rem_l = _ds_sub(fz0_a_h, fz0_a_l, clt_star_h, clt_star_l)
            rem_a_h, rem_a_l = _ds_mul(rem_h, rem_l, inv_a_h, inv_a_l)
            fzw_h = z0 + FZ0_W_HI
            fzw_l = z0 + FZ0_W_LO
            wfz_de_h, wfz_de_l = _ds_mul(fzw_h, fzw_l, dfz_de_h, dfz_de_l)
            wfz_de_a_h, wfz_de_a_l = _ds_mul(wfz_de_h, wfz_de_l, inv_a_h, inv_a_l)
            dr_h, dr_l = _ds_mul(dfz_de_h, dfz_de_l, rem_a_h, rem_a_l)
            ks_h, ks_l = _ds_add(-dfz_dv_h, -dfz_dv_l, -dr_h, -dr_l)
            wfz_kstar_h, wfz_kstar_l = _ds_mul(fzw_h, fzw_l, ks_h, ks_l)

        need_fb = r_valid & (~ds_safe)
        write_mask = r_in_bounds & (~need_fb)
        g_s = tl.where(ds_safe, g_row, z0)

        # Atom 0 derivatives (drec and dm_k0)
        sd0_h, sd0_l = _ds_sub(sgn0y, z0, e_sgn0_h, e_sgn0_l)
        dx0_h, dx0_l = _ds_mul(p_cs, z0, sd0_h, sd0_l)
        dx0_h = tl.where(crps_pos, dx0_h, z0)
        dx0_l = tl.where(crps_pos, dx0_l, z0)
        dm0_h, dm0_l = _ds_sub(abs0y_h, abs0y_l, e_abs0_h, e_abs0_l)
        dm0_h = tl.where(crps_pos, dm0_h, z0)
        dm0_l = tl.where(crps_pos, dm0_l, z0)
        if USE_FZ0:
            is_bef0 = _ds_lt(x0_h, x0_l, xstar_h, xstar_l) | (
                _ds_eq(x0_h, x0_l, xstar_h, xstar_l) & (kstar_i > 0)
            )
            is_ks0 = kstar_i == 0
            fzx0_h, fzx0_l = _ds_mul(-wfz_de_a_h, -wfz_de_a_l, p_cs, z0)
            dx0_h, dx0_l = _ds_add(
                dx0_h,
                dx0_l,
                tl.where(is_bef0, fzx0_h, tl.where(is_ks0, wfz_kstar_h, z0)),
                tl.where(is_bef0, fzx0_l, tl.where(is_ks0, wfz_kstar_l, z0)),
            )
            xs0_h, xs0_l = _ds_sub(xstarc_h, xstarc_l, x0c_h, x0c_l)
            fzm0_h, fzm0_l = _ds_mul(wfz_de_a_h, wfz_de_a_l, xs0_h, xs0_l)
            dm0_h, dm0_l = _ds_add(
                dm0_h, dm0_l, tl.where(is_bef0, fzm0_h, z0), tl.where(is_bef0, fzm0_l, z0)
            )

        # Pass 2: Sequential O(19) gradient emission (exact tie-aware e_sgn_surv!)
        block_has_tie = tl.sum((ds_safe & has_tie).to(tl.int32), axis=0) > 0
        run_end = tl.full([BLOCK_R], -1, dtype=tl.int32)
        run_lt_h = z0
        run_lt_l = z0
        run_gt_h = z0
        run_gt_l = z0
        sm_lo_h = z0
        sm_lo_l = z0
        smx_lo_h = z0
        smx_lo_l = z0
        dm_surv_h = z0
        dm_surv_l = z0

        for k in tl.range(0, 19, loop_unroll_factor=1):
            qk_raw = tl.load(q_ptr + base_q + k, mask=ds_safe, other=0.0).to(tl.float32)
            qk_c = tl.minimum(tl.maximum(qk_raw, -clamp_hi), clamp_hi)
            q_in_range = (qk_raw > -clamp_hi) & (qk_raw < clamp_hi)

            wk_h = z0 + tl.load(omega_hi_ptr + k).to(tl.float32)
            wk_l = z0 + tl.load(omega_lo_ptr + k).to(tl.float32)
            mk_h, mk_l = _ds_mul(omph_s, ompl_s, wk_h, wk_l)
            sm_hi_h, sm_hi_l = _ds_add(sm_lo_h, sm_lo_l, mk_h, mk_l)

            xk_h, xk_l = _ds_expm1_f32(tl.where(ds_safe, qk_c, z0))
            xkc_h, xkc_l = _ds_sub(xk_h, xk_l, xref_h, xref_l)
            mxk_h, mxk_l = _ds_mul(mk_h, mk_l, xkc_h, xkc_l)
            smx_hi_h, smx_hi_l = _ds_add(smx_lo_h, smx_lo_l, mxk_h, mxk_l)

            # Tie-aware O(19) exact s_m_lt - s_m_gt (matches abs(0).grad == 0 bit-for-bit!)
            if block_has_tie:
                need_scan = ds_safe & (k > run_end)
                if tl.sum(need_scan.to(tl.int32), axis=0) > 0:
                    r_e = tl.where(need_scan, k, run_end)
                    adv = need_scan & (r_e < 18)
                    while tl.sum(adv.to(tl.int32), axis=0) > 0:
                        qn_raw = tl.load(
                            q_ptr + base_q + (r_e + 1).to(tl.int64),
                            mask=adv,
                            other=_DS_SENTINEL_1E30_F32,
                        ).to(tl.float32)
                        qn_c = tl.minimum(tl.maximum(qn_raw, -clamp_hi), clamp_hi)
                        same = adv & (qn_c == qk_c)
                        r_e = tl.where(same, r_e + 1, r_e)
                        adv = same & (r_e < 18)
                    run_end = tl.where(need_scan, r_e, run_end)
                    run_lt_h = tl.where(need_scan, sm_lo_h, run_lt_h)
                    run_lt_l = tl.where(need_scan, sm_lo_l, run_lt_l)
                    re_idx = tl.where(need_scan, r_e + 1, 0)
                    ph_end = tl.load(pref_hi_ptr + re_idx, mask=need_scan, other=0.0).to(tl.float32)
                    pl_end = tl.load(pref_lo_ptr + re_idx, mask=need_scan, other=0.0).to(tl.float32)
                    rem_w_h, rem_w_l = _ds_sub(z0 + OMEGA_TOT_HI, z0 + OMEGA_TOT_LO, ph_end, pl_end)
                    gt_h, gt_l = _ds_mul(omph_s, ompl_s, rem_w_h, rem_w_l)
                    run_gt_h = tl.where(need_scan, gt_h, run_gt_h)
                    run_gt_l = tl.where(need_scan, gt_l, run_gt_l)
                sgn_diff_h, sgn_diff_l = _ds_sub(run_lt_h, run_lt_l, run_gt_h, run_gt_l)
            else:
                # Strictly increasing: s_m_lo + s_m_hi - m_surv_tot
                s_sum_h, s_sum_l = _ds_add(sm_lo_h, sm_lo_l, sm_hi_h, sm_hi_l)
                sgn_diff_h, sgn_diff_l = _ds_sub(s_sum_h, s_sum_l, msurv_tot_h, msurv_tot_l)

            dk0_h, dk0_l = _ds_sub(xkc_h, xkc_l, x0c_h, x0c_l)
            sgn_k0 = tl.where(
                _ds_gt(dk0_h, dk0_l, z0, z0), one, tl.where(_ds_lt(dk0_h, dk0_l, z0, z0), -one, z0)
            )
            esgn_h, esgn_l = _ds_add(sgn_diff_h, sgn_diff_l, _f32_mul_rn(sgn_k0, p_cs), z0)

            s_sum_e_h, s_sum_e_l = _ds_add(sm_lo_h, sm_lo_l, sm_hi_h, sm_hi_l)
            sc_h, sc_l = _ds_sub(s_sum_e_h, s_sum_e_l, msurv_tot_h, msurv_tot_l)
            e1_h, e1_l = _ds_mul(xkc_h, xkc_l, sc_h, sc_l)
            smx_sum_h, smx_sum_l = _ds_add(smx_lo_h, smx_lo_l, smx_hi_h, smx_hi_l)
            e2_h, e2_l = _ds_sub(smx_tot_h, smx_tot_l, smx_sum_h, smx_sum_l)
            absk0_h, absk0_l = _ds_abs(dk0_h, dk0_l)
            e3_h, e3_l = _ds_mul(p_cs, z0, absk0_h, absk0_l)
            e12_h, e12_l = _ds_add(e1_h, e1_l, e2_h, e2_l)
            eabs_h, eabs_l = _ds_add(e12_h, e12_l, e3_h, e3_l)

            dky_h, dky_l = _ds_sub(xkc_h, xkc_l, yc_h, yc_l)
            absky_h, absky_l = _ds_abs(dky_h, dky_l)
            sgn_ky = tl.where(
                _ds_gt(dky_h, dky_l, z0, z0), one, tl.where(_ds_lt(dky_h, dky_l, z0, z0), -one, z0)
            )
            sdk_h, sdk_l = _ds_sub(sgn_ky, z0, esgn_h, esgn_l)
            dxk_h, dxk_l = _ds_mul(mk_h, mk_l, sdk_h, sdk_l)
            dxk_h = tl.where(crps_pos, dxk_h, z0)
            dxk_l = tl.where(crps_pos, dxk_l, z0)
            dmk_h, dmk_l = _ds_sub(absky_h, absky_l, eabs_h, eabs_l)
            dmk_h = tl.where(crps_pos, dmk_h, z0)
            dmk_l = tl.where(crps_pos, dmk_l, z0)

            if USE_FZ0:
                atom_k = k + 1
                is_befk = _ds_lt(xk_h, xk_l, xstar_h, xstar_l) | (
                    _ds_eq(xk_h, xk_l, xstar_h, xstar_l) & (atom_k < kstar_i)
                )
                is_ksk = kstar_i == atom_k
                fzxk_h, fzxk_l = _ds_mul(-wfz_de_a_h, -wfz_de_a_l, mk_h, mk_l)
                dxk_h, dxk_l = _ds_add(
                    dxk_h,
                    dxk_l,
                    tl.where(is_befk, fzxk_h, tl.where(is_ksk, wfz_kstar_h, z0)),
                    tl.where(is_befk, fzxk_l, tl.where(is_ksk, wfz_kstar_l, z0)),
                )
                xsk_h, xsk_l = _ds_sub(xstarc_h, xstarc_l, xkc_h, xkc_l)
                fzmk_h, fzmk_l = _ds_mul(wfz_de_a_h, wfz_de_a_l, xsk_h, xsk_l)
                dmk_h, dmk_l = _ds_add(
                    dmk_h, dmk_l, tl.where(is_befk, fzmk_h, z0), tl.where(is_befk, fzmk_l, z0)
                )

            # Reuse exp(q_c) == expm1(q_c) + 1.0 (eliminates duplicate exp at legacy L442!)
            exp_h, exp_l = _ds_add(xk_h, xk_l, one, z0)
            dq1_h, dq1_l = _ds_mul(dxk_h, dxk_l, exp_h, exp_l)
            dq2_h, dq2_l = _ds_mul(g_s, z0, dq1_h, dq1_l)
            dq_val = tl.where(ds_safe & q_in_range, _f32_add_rn(dq2_h, dq2_l), z0)
            tl.store(dq_ptr + base_q + k, dq_val, mask=write_mask)

            wdm_h, wdm_l = _ds_mul(wk_h, wk_l, dmk_h, dmk_l)
            dm_surv_h, dm_surv_l = _ds_add(dm_surv_h, dm_surv_l, wdm_h, wdm_l)

            sm_lo_h, sm_lo_l = sm_hi_h, sm_hi_l
            smx_lo_h, smx_lo_l = smx_hi_h, smx_hi_l

        drec_h, drec_l = _ds_mul(g_s, z0, dx0_h, dx0_l)
        drec_val = tl.where(ds_safe, _f32_add_rn(drec_h, drec_l), z0)
        dp_d_h, dp_d_l = _ds_sub(dm0_h, dm0_l, dm_surv_h, dm_surv_l)
        dp_h, dp_l = _ds_mul(g_s, z0, dp_d_h, dp_d_l)
        dp_val = tl.where(ds_safe & p_in_range, _f32_add_rn(dp_h, dp_l), z0)
        tl.store(dp_ptr + offs_r, dp_val, mask=write_mask, eviction_policy="evict_first")
        tl.store(drec_ptr + offs_r, drec_val, mask=write_mask, eviction_policy="evict_first")

        if tl.sum(need_fb.to(tl.int32), axis=0) > 0:
            fb_i32 = need_fb.to(tl.int32)
            local_off = tl.cumsum(fb_i32, axis=0) - 1
            n_blk = tl.sum(fb_i32, axis=0)
            base_slot = tl.atomic_add(fb_cnt_ptr, n_blk)
            dst_slot = base_slot + local_off
            tl.store(
                fb_idx_ptr + dst_slot,
                offs_r.to(tl.int32),
                mask=need_fb & (dst_slot < R),
            )

    _DK_F64_BITS_INF = tl.constexpr(0x7FF0000000000000)
    _DK_F64_BITS_NAN = tl.constexpr(0x7FF8000000000000)
    _DK_SQRT2 = tl.constexpr(0x3FF6A09E667F3BCD)
    _DK_LN2_HI = tl.constexpr(0x3FE62E42FEFA3800)
    _DK_LN2_LO = tl.constexpr(0x3D2EF35793C76730)
    _DK_EXPM1_THRESH = tl.constexpr(0x3FD0000000000000)
    _DK_INV_6 = tl.constexpr(0x3FC5555555555555)
    _DK_INV_24 = tl.constexpr(0x3FA5555555555555)
    _DK_INV_120 = tl.constexpr(0x3F81111111111111)
    _DK_INV_720 = tl.constexpr(0x3F56C16C16C16C17)
    _DK_INV_5040 = tl.constexpr(0x3F2A01A01A01A01A)
    _DK_INV_40320 = tl.constexpr(0x3EFA01A01A01A01A)
    _DK_INV_362880 = tl.constexpr(0x3EC71DE3A556C734)
    _DK_INV_3628800 = tl.constexpr(0x3E927E4FB7789F5C)
    _DK_INV_39916800 = tl.constexpr(0x3E5AE64567F544E4)
    _DK_INV_479001600 = tl.constexpr(0x3E21EED8EFF8D898)

    @triton.jit
    def _dk_f64_bits(bits: tl.constexpr):
        return tl.full([], bits, dtype=tl.int64).to(tl.float64, bitcast=True)

    @triton.jit
    def _dec_expm1_rn_f64(x):
        """Pure-IEEE FP64 expm1(x): deg-12 Taylor on |x|<0.25 + FP64 exp (0 .ftz/.approx)."""
        is_nan = x != x
        small = (~is_nan) & (tl.abs(x) < _dk_f64_bits(_DK_EXPM1_THRESH))
        xs = tl.where(small, x, 0.0)
        poly = _dk_f64_bits(_DK_INV_479001600)
        poly = poly * xs + _dk_f64_bits(_DK_INV_39916800)
        poly = poly * xs + _dk_f64_bits(_DK_INV_3628800)
        poly = poly * xs + _dk_f64_bits(_DK_INV_362880)
        poly = poly * xs + _dk_f64_bits(_DK_INV_40320)
        poly = poly * xs + _dk_f64_bits(_DK_INV_5040)
        poly = poly * xs + _dk_f64_bits(_DK_INV_720)
        poly = poly * xs + _dk_f64_bits(_DK_INV_120)
        poly = poly * xs + _dk_f64_bits(_DK_INV_24)
        poly = poly * xs + _dk_f64_bits(_DK_INV_6)
        poly = poly * xs + 0.5
        poly = poly * xs + 1.0
        t_val = xs * poly
        xl = tl.where(small | is_nan, 0.0, x)
        big_val = libdevice.exp(xl) - 1.0
        return tl.where(is_nan, x, tl.where(small, t_val, big_val))

    @triton.jit
    def _dec_log_rn_f64(x):
        """Pure-IEEE FP64 log(x) via Cody-Waite reduction (0 PTX .ftz, 0 .approx)."""
        inf64 = _dk_f64_bits(_DK_F64_BITS_INF)
        nan64 = _dk_f64_bits(_DK_F64_BITS_NAN)
        is_nan = (x != x) | (x < 0.0)
        is_zero = x == 0.0
        is_inf = x == inf64
        x_safe = tl.where((~is_nan) & (~is_zero) & (~is_inf), x, 1.0)
        bits = x_safe.to(tl.int64, bitcast=True)
        exp_raw = ((bits >> 52) & 0x7FF) - 1023
        mant = ((bits & 0x000FFFFFFFFFFFFF) | 0x3FF0000000000000).to(tl.float64, bitcast=True)
        hi = mant > _dk_f64_bits(_DK_SQRT2)
        m = tl.where(hi, mant * 0.5, mant)
        e = tl.where(hi, exp_raw + 1, exp_raw).to(tl.float64)
        t = (m - 1.0) / (m + 1.0)
        s = t * t
        one = tl.full([], 1.0, dtype=tl.float64)
        p = one / tl.full([], 21.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 19.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 17.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 15.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 13.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 11.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 9.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 7.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 5.0, dtype=tl.float64)
        p = p * s + one / tl.full([], 3.0, dtype=tl.float64)
        p = p * s + one
        log_v = (e * _dk_f64_bits(_DK_LN2_HI)) + ((e * _dk_f64_bits(_DK_LN2_LO)) + 2.0 * t * p)
        return tl.where(is_nan, nan64, tl.where(is_zero, -inf64, tl.where(is_inf, inf64, log_v)))

    # -----------------------------------------------------------------------
    # Cold Exact FP64 Indirect Fallback Kernels (0-sync persistent exit when fb_cnt == 0!)
    # -----------------------------------------------------------------------

    @triton.jit
    def _crps_mix_fz0_fwd_fp64_fallback_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        omega_ptr,
        out_ptr,
        out_lo_ptr,
        fb_idx_ptr,
        fb_cnt_ptr,
        CLAMP_BITS: tl.int64,
        FZ0_W_BITS: tl.int64,
        FZ0_A_BITS: tl.int64,
        FZ0_C0_BITS: tl.int64,
        USE_FZ0: tl.constexpr,
        WRITE_LO: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        n_fb = tl.load(fb_cnt_ptr)
        pid = tl.program_id(0)
        if pid * BLOCK_R >= n_fb:
            return
        n_progs = tl.num_programs(0)
        offs_k = tl.arange(0, 32)
        k_is_surv = (offs_k >= 1) & (offs_k < 20)
        k_is_atom = offs_k < 20
        omega_k = tl.load(omega_ptr + (offs_k - 1), mask=k_is_surv, other=0.0).to(tl.float64)
        clamp_f64 = tl.full([], CLAMP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        alpha_f64 = tl.full([], FZ0_A_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        c0_f64 = tl.full([], FZ0_C0_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        fz0_w_f64 = tl.full([], FZ0_W_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)

        c_1m1e_12 = tl.full([], _DK_F64_BITS_1M1E_12, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e300 = tl.full([], _DK_F64_BITS_1E300, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_6 = tl.full([], _DK_F64_BITS_1E_6, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan64 = tl.full([], _DK_F64_BITS_NAN, dtype=tl.int64).to(tl.float64, bitcast=True)

        base = pid * BLOCK_R
        while base < n_fb:
            slots = base + tl.arange(0, BLOCK_R)
            r_valid = slots < n_fb
            offs_r = tl.load(fb_idx_ptr + slots, mask=r_valid, other=0).to(tl.int64)

            q_raw = tl.load(
                q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
                mask=r_valid[:, None] & k_is_surv[None, :],
                other=0.0,
            ).to(tl.float64)
            p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
            rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
            y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)

            # Propagate NaN in q/p/rec/y and +-Inf in rec (matching PyTorch FP64 oracle; q/p +-Inf
            # clamp cleanly to finite bounds and y=+-Inf yields +Inf with k>=20 padding masked!).
            q_has_nan = tl.sum((k_is_surv[None, :] & (q_raw != q_raw)).to(tl.int32), axis=1) > 0
            row_nan = q_has_nan | (p_raw != p_raw) | ((rec_raw - rec_raw) != 0.0) | (y_raw != y_raw)

            p_c = tl.where(p_raw != p_raw, nan64, tl.minimum(tl.maximum(p_raw, 0.0), 1.0))
            q_c = tl.where(
                q_raw != q_raw, nan64, tl.minimum(tl.maximum(q_raw, -clamp_f64), clamp_f64)
            )
            x_surv = _dec_expm1_rn_f64(q_c)
            x_ruin = rec_raw - 1.0

            atoms = tl.where(
                offs_k[None, :] == 0, x_ruin[:, None], tl.where(k_is_surv[None, :], x_surv, 0.0)
            )
            masses = tl.where(
                offs_k[None, :] == 0,
                p_c[:, None],
                tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0),
            )
            term1 = tl.sum(
                tl.where(k_is_atom[None, :], masses * tl.abs(atoms - y_raw[:, None]), 0.0),
                axis=1,
            )

            pair_abs_sum = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            for l_idx in range(20):
                sel_l = offs_k[None, :] == l_idx
                x_l = tl.sum(tl.where(sel_l, atoms, 0.0), axis=1)
                m_l = tl.sum(tl.where(sel_l, masses, 0.0), axis=1)
                pair_abs_sum += tl.where(
                    k_is_atom[None, :], m_l[:, None] * tl.abs(atoms - x_l[:, None]), 0.0
                )
                if USE_FZ0:
                    l_before = (x_l[:, None] < atoms) | (
                        (x_l[:, None] == atoms) & (l_idx < offs_k[None, :])
                    )
                    c_lt += tl.where(l_before & k_is_atom[None, :], m_l[:, None], 0.0)
            term2 = 0.5 * tl.sum(tl.where(k_is_atom[None, :], masses * pair_abs_sum, 0.0), axis=1)
            crps_raw = term1 - term2
            crps = tl.where(row_nan | (crps_raw != crps_raw), nan64, tl.maximum(crps_raw, 0.0))

            if USE_FZ0:
                c_le = c_lt + masses
                cand = k_is_atom[None, :] & ((c_le >= alpha_f64) | (c_le >= c_1m1e_12))
                x_star = tl.min(tl.where(cand, atoms, c_1e300), axis=1)
                k_star_i = tl.min(
                    tl.where(cand & (atoms == x_star[:, None]), offs_k[None, :], 99), axis=1
                )
                k_star = k_star_i.to(tl.float64)
                is_before = k_is_atom[None, :] & (
                    (atoms < x_star[:, None])
                    | (
                        (atoms == x_star[:, None])
                        & (offs_k[None, :].to(tl.float64) < k_star[:, None])
                    )
                )
                var_loss = -x_star
                es_excess = tl.sum(
                    tl.where(is_before, masses * (x_star[:, None] - atoms), 0.0), axis=1
                )
                es_loss = var_loss + es_excess / alpha_f64
                v_s = tl.maximum(var_loss + c0_f64, c_1e_6)
                e_s = tl.maximum(es_loss + c0_f64, v_s)
                l_s = -y_raw + c0_f64
                exceed = l_s >= v_s
                ex_term = tl.where(exceed, (l_s - v_s) / (alpha_f64 * e_s), 0.0)
                fz0_raw = ex_term + (v_s / e_s) + _dec_log_rn_f64(e_s) - 1.0
                fz0_val = tl.where(row_nan | (fz0_raw != fz0_raw), nan64, tl.maximum(fz0_raw, 0.0))
                total = tl.where(row_nan, nan64, crps + fz0_w_f64 * fz0_val)
            else:
                total = crps

            out_hi = total.to(tl.float32)
            tl.store(out_ptr + offs_r, out_hi, mask=r_valid, eviction_policy="evict_first")
            if WRITE_LO:
                out_lo = tl.where(
                    (total == total) & (tl.abs(total) < 3.4028234663852886e38),
                    (total - out_hi.to(tl.float64)).to(tl.float32),
                    0.0,
                )
                tl.store(out_lo_ptr + offs_r, out_lo, mask=r_valid, eviction_policy="evict_first")
            base += n_progs * BLOCK_R

    @triton.jit
    def _crps_mix_fz0_bwd_fp64_fallback_kernel(
        q_ptr,
        p_ptr,
        rec_ptr,
        y_ptr,
        omega_ptr,
        grad_out_ptr,
        dq_ptr,
        dp_ptr,
        drec_ptr,
        fb_idx_ptr,
        fb_cnt_ptr,
        CLAMP_BITS: tl.int64,
        FZ0_W_BITS: tl.int64,
        FZ0_A_BITS: tl.int64,
        FZ0_C0_BITS: tl.int64,
        USE_FZ0: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ) -> None:
        n_fb = tl.load(fb_cnt_ptr)
        pid = tl.program_id(0)
        if pid * BLOCK_R >= n_fb:
            return
        n_progs = tl.num_programs(0)
        offs_k = tl.arange(0, 32)
        k_is_surv = (offs_k >= 1) & (offs_k < 20)
        k_is_atom = offs_k < 20
        omega_k = tl.load(omega_ptr + (offs_k - 1), mask=k_is_surv, other=0.0).to(tl.float64)
        clamp_f64 = tl.full([], CLAMP_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        alpha_f64 = tl.full([], FZ0_A_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        c0_f64 = tl.full([], FZ0_C0_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        fz0_w_f64 = tl.full([], FZ0_W_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)

        c_1m1e_12 = tl.full([], _DK_F64_BITS_1M1E_12, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e300 = tl.full([], _DK_F64_BITS_1E300, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_6 = tl.full([], _DK_F64_BITS_1E_6, dtype=tl.int64).to(tl.float64, bitcast=True)
        nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)

        base = pid * BLOCK_R
        while base < n_fb:
            slots = base + tl.arange(0, BLOCK_R)
            r_valid = slots < n_fb
            offs_r = tl.load(fb_idx_ptr + slots, mask=r_valid, other=0).to(tl.int64)

            q_raw = tl.load(
                q_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
                mask=r_valid[:, None] & k_is_surv[None, :],
                other=0.0,
            ).to(tl.float64)
            p_raw = tl.load(p_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
            rec_raw = tl.load(rec_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
            y_raw = tl.load(y_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)
            g_row = tl.load(grad_out_ptr + offs_r, mask=r_valid, other=0.0).to(tl.float64)

            q_has_nan = tl.sum((k_is_surv[None, :] & (q_raw != q_raw)).to(tl.int32), axis=1) > 0
            row_nan = (
                q_has_nan
                | (p_raw != p_raw)
                | ((rec_raw - rec_raw) != 0.0)
                | (y_raw != y_raw)
                | (g_row != g_row)
            )

            p_c = tl.minimum(tl.maximum(p_raw, 0.0), 1.0)
            p_in_range = (p_raw > 0.0) & (p_raw < 1.0)
            q_c = tl.minimum(tl.maximum(q_raw, -clamp_f64), clamp_f64)
            q_in_range = (q_raw > -clamp_f64) & (q_raw < clamp_f64)
            x_surv = _dec_expm1_rn_f64(q_c)
            x_ruin = rec_raw - 1.0

            atoms = tl.where(
                offs_k[None, :] == 0, x_ruin[:, None], tl.where(k_is_surv[None, :], x_surv, 0.0)
            )
            masses = tl.where(
                offs_k[None, :] == 0,
                p_c[:, None],
                tl.where(k_is_surv[None, :], (1.0 - p_c[:, None]) * omega_k[None, :], 0.0),
            )

            diff_y = tl.where(k_is_atom[None, :], atoms - y_raw[:, None], 0.0)
            abs_y = tl.abs(diff_y)
            sgn_y = tl.where(diff_y > 0.0, 1.0, tl.where(diff_y < 0.0, -1.0, 0.0))

            e_abs = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            e_sgn = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            c_lt = tl.zeros([BLOCK_R, 32], dtype=tl.float64)
            for l_idx in range(20):
                sel_l = offs_k[None, :] == l_idx
                x_l = tl.sum(tl.where(sel_l, atoms, 0.0), axis=1)
                m_l = tl.sum(tl.where(sel_l, masses, 0.0), axis=1)
                d_kl = tl.where(k_is_atom[None, :], atoms - x_l[:, None], 0.0)
                e_abs += tl.where(k_is_atom[None, :], m_l[:, None] * tl.abs(d_kl), 0.0)
                s_kl = tl.where(d_kl > 0.0, 1.0, tl.where(d_kl < 0.0, -1.0, 0.0))
                e_sgn += tl.where(k_is_atom[None, :], m_l[:, None] * s_kl, 0.0)
                if USE_FZ0:
                    l_before = (x_l[:, None] < atoms) | (
                        (x_l[:, None] == atoms) & (l_idx < offs_k[None, :])
                    )
                    c_lt += tl.where(l_before & k_is_atom[None, :], m_l[:, None], 0.0)

            term1_b = tl.sum(tl.where(k_is_atom[None, :], masses * abs_y, 0.0), axis=1)
            term2_b = 0.5 * tl.sum(tl.where(k_is_atom[None, :], masses * e_abs, 0.0), axis=1)
            crps_pos = (term1_b - term2_b) > 0.0
            d_x = tl.where(k_is_atom[None, :] & crps_pos[:, None], masses * (sgn_y - e_sgn), 0.0)
            d_m = tl.where(k_is_atom[None, :] & crps_pos[:, None], abs_y - e_abs, 0.0)

            if USE_FZ0:
                c_le = c_lt + masses
                cand = k_is_atom[None, :] & ((c_le >= alpha_f64) | (c_le >= c_1m1e_12))
                x_star = tl.min(tl.where(cand, atoms, c_1e300), axis=1)
                k_star_i = tl.min(
                    tl.where(cand & (atoms == x_star[:, None]), offs_k[None, :], 99), axis=1
                )
                is_kstar = k_is_atom[None, :] & (offs_k[None, :] == k_star_i[:, None])
                k_star = k_star_i.to(tl.float64)
                c_lt_star = tl.sum(tl.where(is_kstar, c_lt, 0.0), axis=1)
                is_before = k_is_atom[None, :] & (
                    (atoms < x_star[:, None])
                    | (
                        (atoms == x_star[:, None])
                        & (offs_k[None, :].to(tl.float64) < k_star[:, None])
                    )
                )
                var_loss = -x_star
                es_excess = tl.sum(
                    tl.where(is_before, masses * (x_star[:, None] - atoms), 0.0), axis=1
                )
                es_loss = var_loss + es_excess / alpha_f64

                v_raw = var_loss + c0_f64
                e_raw = es_loss + c0_f64
                v_unclamped = v_raw > c_1e_6
                v_s = tl.where(v_unclamped, v_raw, c_1e_6)
                e_gt_v = e_raw > v_s
                e_s = tl.where(e_gt_v, e_raw, v_s)
                l_s = -y_raw + c0_f64
                exceed = l_s >= v_s

                ex_term = tl.where(exceed, (l_s - v_s) / (alpha_f64 * e_s), 0.0)
                fz0_raw = ex_term + (v_s / e_s) + _dec_log_rn_f64(e_s) - 1.0
                fz0_pos = fz0_raw > 0.0

                ind_over_a = tl.where(exceed, 1.0 / alpha_f64, 0.0)
                num_es = v_s + tl.where(exceed, (l_s - v_s) / alpha_f64, 0.0)
                dfz_dvs = tl.where(fz0_pos, (1.0 - ind_over_a) / e_s, 0.0)
                dfz_des = tl.where(fz0_pos, (1.0 / e_s) - (num_es / (e_s * e_s)), 0.0)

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

            # Reuse exp(q_c) == expm1(q_c) + 1.0; propagate NaN on poisoned active rows.
            dx_dq = tl.where(k_is_surv[None, :] & q_in_range, x_surv + 1.0, 0.0)
            dq_val = tl.where(r_valid[:, None], g_row[:, None] * d_x * dx_dq, 0.0).to(tl.float32)
            dq_val = tl.where(r_valid[:, None] & row_nan[:, None], nan_f32, dq_val)

            drec_k0 = tl.sum(tl.where(offs_k[None, :] == 0, d_x, 0.0), axis=1)
            drec_val = tl.where(r_valid, g_row * drec_k0, 0.0).to(tl.float32)
            drec_val = tl.where(r_valid & row_nan, nan_f32, drec_val)

            dm_k0 = tl.sum(tl.where(offs_k[None, :] == 0, d_m, 0.0), axis=1)
            dm_surv_weighted = tl.sum(
                tl.where(k_is_surv[None, :], omega_k[None, :] * d_m, 0.0), axis=1
            )
            dp_raw = tl.where(p_in_range, g_row * (dm_k0 - dm_surv_weighted), 0.0)
            dp_val = tl.where(r_valid, dp_raw, 0.0).to(tl.float32)
            dp_val = tl.where(r_valid & row_nan, nan_f32, dp_val)

            tl.store(
                dq_ptr + offs_r[:, None] * 19 + (offs_k[None, :] - 1),
                dq_val,
                mask=r_valid[:, None] & k_is_surv[None, :],
                eviction_policy="evict_first",
            )
            tl.store(dp_ptr + offs_r, dp_val, mask=r_valid, eviction_policy="evict_first")
            tl.store(drec_ptr + offs_r, drec_val, mask=r_valid, eviction_policy="evict_first")
            base += n_progs * BLOCK_R

    # -----------------------------------------------------------------------
    # Triton Kernels: Batched Exact FP64 Box-Neutral KKT Solver + 5-Bit Validator
    # (Kept strictly in tl.float64 per #2481: 4e-16 bracket stalls in DS!)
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
            c_1e_14 = tl.full([], _DK_F64_BITS_1E_14, dtype=tl.int64).to(tl.float64, bitcast=True)
            c_4e_16 = tl.full([], _DK_F64_BITS_4E_16, dtype=tl.int64).to(tl.float64, bitcast=True)
            tol_s = c_1e_14 * row_s_scale
            mu_scale = tl.maximum(tl.maximum(tl.abs(mu_lo), tl.abs(mu_hi)), z_abs_max)
            converged = (tl.abs(err) <= tol_s) | ((mu_hi - mu_lo) <= c_4e_16 * mu_scale)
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
        err_flag_ptr,
        stride_zb,
        stride_zn,
        stride_lob,
        stride_lon,
        stride_hib,
        stride_hin,
        stride_tb,
        stride_tn,
        N,
        TGT_SCALAR_BITS: tl.int64,
        GCAP_SCALAR_BITS: tl.int64,
        TGT_IS_SCALAR: tl.constexpr,
        GCAP_IS_SCALAR: tl.constexpr,
        MARKET_NEUTRAL: tl.constexpr,
        HAS_TMASK: tl.constexpr,
        CHECK_FINITE: tl.constexpr,
        STRICT_FEAS: tl.constexpr,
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

        if TGT_IS_SCALAR:
            tgt = tl.full([], TGT_SCALAR_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        else:
            tgt = tl.load(tgt_ptr + b_idx).to(tl.float64)
        if GCAP_IS_SCALAR:
            gcap_raw = tl.full([], GCAP_SCALAR_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        else:
            gcap_raw = tl.load(gcap_ptr + b_idx).to(tl.float64)
        gcap = tl.maximum(gcap_raw, 0.0)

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

        c_1e_12 = tl.full([], _DK_F64_BITS_1E_12, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_6 = tl.full([], _DK_F64_BITS_1E_6, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_15 = tl.full([], _DK_F64_BITS_1E_15, dtype=tl.int64).to(tl.float64, bitcast=True)

        # Fused 5-bit device-side bitmask validator (ZERO extra HBM passes, ZERO atomics on valid!)
        # Also enforces finiteness when STRICT_FEAS=True so NaN bounds cannot bypass ``lo > hi``.
        if CHECK_FINITE or STRICT_FEAS:
            row_err = tl.full([], 0, dtype=tl.int32)
            pos_inf = tl.full([], float("inf"), dtype=tl.float64)
            elem_bad = in_bounds & (
                (z != z)
                | (tl.abs(z) >= pos_inf)
                | (lo != lo)
                | (tl.abs(lo) >= pos_inf)
                | (hi_raw != hi_raw)
                | (tl.abs(hi_raw) >= pos_inf)
            )
            scal_bad = (
                (tgt != tgt)
                | (tl.abs(tgt) >= pos_inf)
                | (gcap_raw != gcap_raw)
                | (tl.abs(gcap_raw) >= pos_inf)
            )
            if (tl.sum(elem_bad.to(tl.int32), axis=0) > 0) | scal_bad:
                row_err = row_err | 1
            if STRICT_FEAS:
                if tl.sum((in_bounds & (lo > hi_raw)).to(tl.int32), axis=0) > 0:
                    row_err = row_err | 2
                if gcap_raw < -c_1e_12:
                    row_err = row_err | 4
                if g_free_raw < (min_abs_free - c_1e_12):
                    row_err = row_err | 8
                if MARKET_NEUTRAL:
                    min_g_for_s = tl.maximum(
                        2.0 * free_lo_pos_sum - s_free_raw, s_free_raw - 2.0 * free_hi_neg_sum
                    )
                    neut_bad = (
                        (s_free_raw < (free_lo_sum - c_1e_12))
                        | (s_free_raw > (free_hi_sum + c_1e_12))
                        | (g_free_raw < (min_g_for_s - c_1e_12))
                        | ((~has_free) & (tl.abs(s_free_raw) > c_1e_12))
                    )
                    if neut_bad:
                        row_err = row_err | 16
            elif CHECK_FINITE:
                if tl.sum((in_bounds & (lo > hi_raw + c_1e_6)).to(tl.int32), axis=0) > 0:
                    row_err = row_err | 2
                if gcap_raw < -c_1e_6:
                    row_err = row_err | 4
            if row_err != 0:
                tl.atomic_or(err_flag_ptr, row_err)
                # Write deterministic sentinel outputs (NEVER leak uninitialized CUDA pool bytes!)
                # state=0 + need_lam=0 guarantees exact 0.0 backward cotangents on faulting rows.
                nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
                w_fill = tl.where((row_err & 1) != 0, nan_f32, 0.0)
                tl.store(
                    w_ptr + b_idx * N + offs_n,
                    tl.zeros([BLOCK_N], dtype=tl.float32) + w_fill,
                    mask=in_bounds,
                )
                tl.store(
                    state_ptr + b_idx * N + offs_n,
                    tl.zeros([BLOCK_N], dtype=tl.int8),
                    mask=in_bounds,
                )
                tl.store(need_lam_ptr + b_idx, tl.full([], 0, dtype=tl.int8))
                return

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
        gross_tol = tl.where(g_free > 0.0, c_1e_15 * g_free, 0.0)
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
    def _solve_box_eq_chunked_mu_triton(
        z_row_ptr,
        lo_row_ptr,
        hi_row_ptr,
        tm_row_ptr,
        N,
        s_tgt,
        MODE: tl.constexpr,  # 0=raw(lo,hi), 1=pos, 2=neg, 3=abs(non-MN gross)
        HAS_TMASK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill L1-resident chunked FP64 Newton-bisection for N in (1024, 4096]."""
        pos_inf = tl.full([], float("inf"), dtype=tl.float64)
        neg_inf = tl.full([], -float("inf"), dtype=tl.float64)
        lo_sum = tl.full([], 0.0, dtype=tl.float64)
        hi_sum = tl.full([], 0.0, dtype=tl.float64)
        mu_lo = pos_inf
        mu_hi = neg_inf
        abs_box_sum = tl.full([], 0.0, dtype=tl.float64)
        z_abs_sum = tl.full([], 0.0, dtype=tl.float64)
        z_abs_max = tl.full([], 0.0, dtype=tl.float64)

        for cs in range(0, N, BLOCK_C):
            offs = cs + tl.arange(0, BLOCK_C)
            ib = offs < N
            z = tl.load(z_row_ptr + offs, mask=ib, other=0.0).to(tl.float64)
            lo = tl.load(lo_row_ptr + offs, mask=ib, other=0.0).to(tl.float64)
            hi = tl.maximum(tl.load(hi_row_ptr + offs, mask=ib, other=0.0).to(tl.float64), lo)
            if HAS_TMASK:
                fm = ib & (tl.load(tm_row_ptr + offs, mask=ib, other=0) != 0) & (hi > lo)
            else:
                fm = ib & (hi > lo)
            if MODE == 1:
                zc, lc, hc = z, tl.maximum(lo, 0.0), tl.maximum(hi, 0.0)
            elif MODE == 2:
                zc, lc, hc = z, tl.minimum(lo, 0.0), tl.minimum(hi, 0.0)
            elif MODE == 3:
                zn = z >= 0.0
                cp = zn & (hi <= 0.0)
                cn = (~zn) & (lo >= 0.0)
                zc = tl.where(zn, tl.where(cp, 0.0, z), tl.where(cn, 0.0, -z))
                lc = tl.where(
                    zn,
                    tl.where(cp, -hi, tl.maximum(lo, 0.0)),
                    tl.where(cn, lo, -tl.minimum(hi, 0.0)),
                )
                hc = tl.where(zn, tl.where(cp, -hi, hi), tl.where(cn, lo, -lo))
            else:
                zc, lc, hc = z, lo, hi
            lo_sum += tl.sum(tl.where(fm, lc, 0.0), axis=0)
            hi_sum += tl.sum(tl.where(fm, hc, 0.0), axis=0)
            mu_lo = tl.minimum(mu_lo, tl.min(tl.where(fm, zc - hc, pos_inf), axis=0))
            mu_hi = tl.maximum(mu_hi, tl.max(tl.where(fm, zc - lc, neg_inf), axis=0))
            abs_box_sum += tl.sum(tl.where(fm, tl.maximum(tl.abs(lc), tl.abs(hc)), 0.0), axis=0)
            z_abs_sum += tl.sum(tl.where(fm, tl.abs(zc), 0.0), axis=0)
            z_abs_max = tl.maximum(z_abs_max, tl.max(tl.where(fm, tl.abs(zc), 0.0), axis=0))

        at_lo = s_tgt <= lo_sum
        at_hi = (~at_lo) & (s_tgt >= hi_sum)
        mu = 0.5 * mu_lo + 0.5 * mu_hi
        it = 0
        done = at_lo | at_hi
        while (it < 128) & (~done):
            s_cur = tl.full([], 0.0, dtype=tl.float64)
            w_abs_sum = tl.full([], 0.0, dtype=tl.float64)
            n_act = tl.full([], 0.0, dtype=tl.float64)
            for cs in range(0, N, BLOCK_C):
                offs = cs + tl.arange(0, BLOCK_C)
                ib = offs < N
                z = tl.load(z_row_ptr + offs, mask=ib, other=0.0).to(tl.float64)
                lo = tl.load(lo_row_ptr + offs, mask=ib, other=0.0).to(tl.float64)
                hi = tl.maximum(tl.load(hi_row_ptr + offs, mask=ib, other=0.0).to(tl.float64), lo)
                if HAS_TMASK:
                    fm = ib & (tl.load(tm_row_ptr + offs, mask=ib, other=0) != 0) & (hi > lo)
                else:
                    fm = ib & (hi > lo)
                if MODE == 1:
                    zc, lc, hc = z, tl.maximum(lo, 0.0), tl.maximum(hi, 0.0)
                elif MODE == 2:
                    zc, lc, hc = z, tl.minimum(lo, 0.0), tl.minimum(hi, 0.0)
                elif MODE == 3:
                    zn = z >= 0.0
                    cp = zn & (hi <= 0.0)
                    cn = (~zn) & (lo >= 0.0)
                    zc = tl.where(zn, tl.where(cp, 0.0, z), tl.where(cn, 0.0, -z))
                    lc = tl.where(
                        zn,
                        tl.where(cp, -hi, tl.maximum(lo, 0.0)),
                        tl.where(cn, lo, -tl.minimum(hi, 0.0)),
                    )
                    hc = tl.where(zn, tl.where(cp, -hi, hi), tl.where(cn, lo, -lo))
                else:
                    zc, lc, hc = z, lo, hi
                sh = zc - mu
                wc = tl.where(fm, tl.minimum(tl.maximum(sh, lc), hc), 0.0)
                s_cur += tl.sum(wc, axis=0)
                w_abs_sum += tl.sum(tl.abs(wc), axis=0)
                n_act += tl.sum((fm & (sh > lc) & (sh < hc)).to(tl.float64), axis=0)
            err = s_cur - s_tgt
            row_s_scale = tl.maximum(
                tl.abs(s_tgt), tl.minimum(abs_box_sum, tl.maximum(w_abs_sum, z_abs_sum))
            )
            c_1e_14 = tl.full([], _DK_F64_BITS_1E_14, dtype=tl.int64).to(tl.float64, bitcast=True)
            c_4e_16 = tl.full([], _DK_F64_BITS_4E_16, dtype=tl.int64).to(tl.float64, bitcast=True)
            tol_s = c_1e_14 * row_s_scale
            mu_scale = tl.maximum(tl.maximum(tl.abs(mu_lo), tl.abs(mu_hi)), z_abs_max)
            converged = (tl.abs(err) <= tol_s) | ((mu_hi - mu_lo) <= c_4e_16 * mu_scale)
            mu_lo = tl.where((~converged) & (err > 0.0), mu, mu_lo)
            mu_hi = tl.where((~converged) & (err <= 0.0), mu, mu_hi)
            has_act = n_act > 0.5
            safe_n = tl.where(has_act, n_act, 1.0)
            mu_mid = 0.5 * mu_lo + 0.5 * mu_hi
            mu_newt = tl.where(has_act, mu + err / safe_n, mu_mid)
            use_newt = has_act & (mu_newt > mu_lo) & (mu_newt < mu_hi)
            mu = tl.where(converged, mu, tl.where(use_newt, mu_newt, mu_mid))
            done = converged
            it += 1

        flag = tl.where(at_lo, 1, tl.where(at_hi, 2, 0))
        return mu, flag, lo_sum, hi_sum

    @triton.jit
    def _kkt_box_neutral_fwd_chunked_kernel(
        z_ptr,
        lo_ptr,
        hi_ptr,
        tmask_ptr,
        tgt_ptr,
        gcap_ptr,
        w_ptr,
        state_ptr,
        need_lam_ptr,
        err_flag_ptr,
        N,
        TGT_SCALAR_BITS: tl.int64,
        GCAP_SCALAR_BITS: tl.int64,
        TGT_IS_SCALAR: tl.constexpr,
        GCAP_IS_SCALAR: tl.constexpr,
        MARKET_NEUTRAL: tl.constexpr,
        HAS_TMASK: tl.constexpr,
        CHECK_FINITE: tl.constexpr,
        STRICT_FEAS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ) -> None:
        """Zero-spill contiguous chunked FP64 KKT forward solver for ``N in (1024, 4096]``."""
        b_idx = tl.program_id(0).to(tl.int64)
        base = b_idx * N
        zr = z_ptr + base
        lr = lo_ptr + base
        hr = hi_ptr + base
        tr = tmask_ptr + (base if HAS_TMASK else 0)

        if TGT_IS_SCALAR:
            tgt = tl.full([], TGT_SCALAR_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        else:
            tgt = tl.load(tgt_ptr + b_idx).to(tl.float64)
        if GCAP_IS_SCALAR:
            gcap_raw = tl.full([], GCAP_SCALAR_BITS, dtype=tl.int64).to(tl.float64, bitcast=True)
        else:
            gcap_raw = tl.load(gcap_ptr + b_idx).to(tl.float64)
        gcap = tl.maximum(gcap_raw, 0.0)

        c_1e_12 = tl.full([], _DK_F64_BITS_1E_12, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_6 = tl.full([], _DK_F64_BITS_1E_6, dtype=tl.int64).to(tl.float64, bitcast=True)
        c_1e_15 = tl.full([], _DK_F64_BITS_1E_15, dtype=tl.int64).to(tl.float64, bitcast=True)
        pos_inf = tl.full([], float("inf"), dtype=tl.float64)
        has_free_i = tl.full([], 0, dtype=tl.int32)
        nonfin_i = tl.full([], 0, dtype=tl.int32)
        bad_box_i = tl.full([], 0, dtype=tl.int32)
        locked_sum = tl.full([], 0.0, dtype=tl.float64)
        locked_gross = tl.full([], 0.0, dtype=tl.float64)
        free_lo_sum = tl.full([], 0.0, dtype=tl.float64)
        free_hi_sum = tl.full([], 0.0, dtype=tl.float64)
        free_lo_pos_sum = tl.full([], 0.0, dtype=tl.float64)
        free_hi_pos_sum = tl.full([], 0.0, dtype=tl.float64)
        free_lo_neg_sum = tl.full([], 0.0, dtype=tl.float64)
        free_hi_neg_sum = tl.full([], 0.0, dtype=tl.float64)

        for cs in range(0, N, BLOCK_C):
            offs = cs + tl.arange(0, BLOCK_C)
            ib = offs < N
            z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
            lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
            hi_raw = tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64)
            hi = tl.maximum(hi_raw, lo)
            if CHECK_FINITE or STRICT_FEAS:
                eb = ib & (
                    (z != z)
                    | (tl.abs(z) >= pos_inf)
                    | (lo != lo)
                    | (tl.abs(lo) >= pos_inf)
                    | (hi_raw != hi_raw)
                    | (tl.abs(hi_raw) >= pos_inf)
                )
                nonfin_i += tl.sum(eb.to(tl.int32), axis=0)
            if STRICT_FEAS:
                bad_box_i += tl.sum((ib & (lo > hi_raw)).to(tl.int32), axis=0)
            elif CHECK_FINITE:
                bad_box_i += tl.sum((ib & (lo > hi_raw + c_1e_6)).to(tl.int32), axis=0)

            if HAS_TMASK:
                fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
            else:
                fm = ib & (hi > lo)
            has_free_i += tl.sum(fm.to(tl.int32), axis=0)
            lw = tl.where(ib & (~fm), lo, 0.0)
            locked_sum += tl.sum(lw, axis=0)
            locked_gross += tl.sum(tl.abs(lw), axis=0)
            free_lo_sum += tl.sum(tl.where(fm, lo, 0.0), axis=0)
            free_hi_sum += tl.sum(tl.where(fm, hi, 0.0), axis=0)
            free_lo_pos_sum += tl.sum(tl.where(fm, tl.maximum(lo, 0.0), 0.0), axis=0)
            free_hi_pos_sum += tl.sum(tl.where(fm, tl.maximum(hi, 0.0), 0.0), axis=0)
            free_lo_neg_sum += tl.sum(tl.where(fm, tl.minimum(lo, 0.0), 0.0), axis=0)
            free_hi_neg_sum += tl.sum(tl.where(fm, tl.minimum(hi, 0.0), 0.0), axis=0)

        has_free = has_free_i > 0
        s_free_raw = tgt - locked_sum
        g_free_raw = gcap - locked_gross
        min_abs_free = free_lo_pos_sum - free_hi_neg_sum

        if CHECK_FINITE or STRICT_FEAS:
            row_err = tl.full([], 0, dtype=tl.int32)
            scal_bad = (
                (tgt != tgt)
                | (tl.abs(tgt) >= pos_inf)
                | (gcap_raw != gcap_raw)
                | (tl.abs(gcap_raw) >= pos_inf)
            )
            if (nonfin_i > 0) | scal_bad:
                row_err = row_err | 1
            if bad_box_i > 0:
                row_err = row_err | 2
            if STRICT_FEAS:
                if gcap_raw < -c_1e_12:
                    row_err = row_err | 4
                if g_free_raw < (min_abs_free - c_1e_12):
                    row_err = row_err | 8
                if MARKET_NEUTRAL:
                    min_g_for_s = tl.maximum(
                        2.0 * free_lo_pos_sum - s_free_raw, s_free_raw - 2.0 * free_hi_neg_sum
                    )
                    if (
                        (s_free_raw < (free_lo_sum - c_1e_12))
                        | (s_free_raw > (free_hi_sum + c_1e_12))
                        | (g_free_raw < (min_g_for_s - c_1e_12))
                        | ((~has_free) & (tl.abs(s_free_raw) > c_1e_12))
                    ):
                        row_err = row_err | 16
            elif CHECK_FINITE:
                if gcap_raw < -c_1e_6:
                    row_err = row_err | 4
            if row_err != 0:
                tl.atomic_or(err_flag_ptr, row_err)
                # Write deterministic sentinel outputs (zero uninitialized CUDA pool bytes!)
                nan_f32 = tl.full([], 0x7FC00000, dtype=tl.int32).to(tl.float32, bitcast=True)
                w_fill = tl.where((row_err & 1) != 0, nan_f32, 0.0)
                w_vec = tl.zeros([BLOCK_C], dtype=tl.float32) + w_fill
                st_vec = tl.zeros([BLOCK_C], dtype=tl.int8)
                for cs in range(0, N, BLOCK_C):
                    offs = cs + tl.arange(0, BLOCK_C)
                    ib = offs < N
                    tl.store(w_ptr + base + offs, w_vec, mask=ib)
                    tl.store(state_ptr + base + offs, st_vec, mask=ib)
                tl.store(need_lam_ptr + b_idx, tl.full([], 0, dtype=tl.int8))
                return

        g_free = tl.maximum(g_free_raw, min_abs_free)
        if MARKET_NEUTRAL:
            s_lo_eff = tl.maximum(free_lo_sum, 2.0 * free_lo_pos_sum - g_free)
            s_hi_eff = tl.minimum(free_hi_sum, g_free + 2.0 * free_hi_neg_sum)
            s_free = tl.minimum(tl.maximum(s_free_raw, s_lo_eff), s_hi_eff)
            mu0, f0, _, _ = _solve_box_eq_chunked_mu_triton(
                zr, lr, hr, tr, N, s_free, 0, HAS_TMASK, BLOCK_C
            )
        else:
            s_free = tl.minimum(tl.maximum(s_free_raw, free_lo_sum), free_hi_sum)
            mu0 = tl.full([], 0.0, dtype=tl.float64)
            f0 = tl.full([], 0, dtype=tl.int32)

        g_lam0 = tl.full([], 0.0, dtype=tl.float64)
        for cs in range(0, N, BLOCK_C):
            offs = cs + tl.arange(0, BLOCK_C)
            ib = offs < N
            z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
            lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
            hi = tl.maximum(tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64), lo)
            if HAS_TMASK:
                fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
            else:
                fm = ib & (hi > lo)
            if MARKET_NEUTRAL:
                w0 = tl.where(
                    f0 == 1, lo, tl.where(f0 == 2, hi, tl.minimum(tl.maximum(z - mu0, lo), hi))
                )
            else:
                w0 = tl.minimum(tl.maximum(z, lo), hi)
            g_lam0 += tl.sum(tl.where(fm, tl.abs(w0), 0.0), axis=0)

        gross_tol = tl.where(g_free > 0.0, c_1e_15 * g_free, 0.0)
        need_lam = has_free & (g_lam0 > (g_free + gross_tol))

        if need_lam:
            if MARKET_NEUTRAL:
                p_tgt = tl.minimum(
                    tl.maximum(0.5 * (g_free + s_free), free_lo_pos_sum), free_hi_pos_sum
                )
                n_tgt = tl.minimum(
                    tl.maximum(0.5 * (s_free - g_free), free_lo_neg_sum), free_hi_neg_sum
                )
                mup, fp, _, _ = _solve_box_eq_chunked_mu_triton(
                    zr, lr, hr, tr, N, p_tgt, 1, HAS_TMASK, BLOCK_C
                )
                mun, fn, _, _ = _solve_box_eq_chunked_mu_triton(
                    zr, lr, hr, tr, N, n_tgt, 2, HAS_TMASK, BLOCK_C
                )
                for cs in range(0, N, BLOCK_C):
                    offs = cs + tl.arange(0, BLOCK_C)
                    ib = offs < N
                    z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
                    lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
                    hi = tl.maximum(tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64), lo)
                    if HAS_TMASK:
                        fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
                    else:
                        fm = ib & (hi > lo)
                    lp, hp = tl.maximum(lo, 0.0), tl.maximum(hi, 0.0)
                    ln, hn = tl.minimum(lo, 0.0), tl.minimum(hi, 0.0)
                    wp = tl.where(
                        fp == 1, lp, tl.where(fp == 2, hp, tl.minimum(tl.maximum(z - mup, lp), hp))
                    )
                    wn = tl.where(
                        fn == 1, ln, tl.where(fn == 2, hn, tl.minimum(tl.maximum(z - mun, ln), hn))
                    )
                    ws = tl.where(fm, wp + wn, lo)
                    ap = fm & (wp > lp) & (wp < hp)
                    an = fm & (wn > ln) & (wn < hn)
                    na = (~ap) & (~an)
                    st = tl.zeros([BLOCK_C], dtype=tl.int8)
                    st = tl.where(ap, 1, st)
                    st = tl.where(an, 2, st)
                    st = tl.where(na & (lo > 0.0) & ((~fm) | (ws <= lo)), 3, st)
                    st = tl.where(na & (lo < 0.0) & ((~fm) | (ws <= lo)), 4, st)
                    st = tl.where(na & fm & (hi > 0.0) & (ws >= hi), 5, st)
                    st = tl.where(na & fm & (hi < 0.0) & (ws >= hi), 6, st)
                    tl.store(w_ptr + base + offs, ws.to(tl.float32), mask=ib)
                    tl.store(state_ptr + base + offs, st, mask=ib)
            else:
                lo_abs_sum = tl.full([], 0.0, dtype=tl.float64)
                hi_abs_sum = tl.full([], 0.0, dtype=tl.float64)
                for cs in range(0, N, BLOCK_C):
                    offs = cs + tl.arange(0, BLOCK_C)
                    ib = offs < N
                    z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
                    lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
                    hi = tl.maximum(tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64), lo)
                    if HAS_TMASK:
                        fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
                    else:
                        fm = ib & (hi > lo)
                    zn = z >= 0.0
                    cp = zn & (hi <= 0.0)
                    cn = (~zn) & (lo >= 0.0)
                    la = tl.where(
                        zn,
                        tl.where(cp, -hi, tl.maximum(lo, 0.0)),
                        tl.where(cn, lo, -tl.minimum(hi, 0.0)),
                    )
                    ha = tl.where(zn, tl.where(cp, -hi, hi), tl.where(cn, lo, -lo))
                    lo_abs_sum += tl.sum(tl.where(fm, la, 0.0), axis=0)
                    hi_abs_sum += tl.sum(tl.where(fm, ha, 0.0), axis=0)
                g_tgt = tl.minimum(tl.maximum(g_free, lo_abs_sum), hi_abs_sum)
                mug, fg, _, _ = _solve_box_eq_chunked_mu_triton(
                    zr, lr, hr, tr, N, g_tgt, 3, HAS_TMASK, BLOCK_C
                )
                for cs in range(0, N, BLOCK_C):
                    offs = cs + tl.arange(0, BLOCK_C)
                    ib = offs < N
                    z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
                    lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
                    hi = tl.maximum(tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64), lo)
                    if HAS_TMASK:
                        fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
                    else:
                        fm = ib & (hi > lo)
                    zn = z >= 0.0
                    cp = zn & (hi <= 0.0)
                    cn = (~zn) & (lo >= 0.0)
                    aa = tl.where(zn, tl.where(cp, 0.0, z), tl.where(cn, 0.0, -z))
                    la = tl.where(
                        zn,
                        tl.where(cp, -hi, tl.maximum(lo, 0.0)),
                        tl.where(cn, lo, -tl.minimum(hi, 0.0)),
                    )
                    ha = tl.where(zn, tl.where(cp, -hi, hi), tl.where(cn, lo, -lo))
                    mf = tl.where(
                        fg == 1, la, tl.where(fg == 2, ha, tl.minimum(tl.maximum(aa - mug, la), ha))
                    )
                    wg = tl.where(zn, tl.where(cp, hi, mf), tl.where(cn, lo, -mf))
                    ws = tl.where(fm, wg, lo)
                    mi = fm & (mf > la) & (mf < ha)
                    ap = mi & zn & (~cp)
                    an = mi & (~zn) & (~cn)
                    na = (~ap) & (~an)
                    st = tl.zeros([BLOCK_C], dtype=tl.int8)
                    st = tl.where(ap, 1, st)
                    st = tl.where(an, 2, st)
                    st = tl.where(na & (lo > 0.0) & ((~fm) | (ws <= lo)), 3, st)
                    st = tl.where(na & (lo < 0.0) & ((~fm) | (ws <= lo)), 4, st)
                    st = tl.where(na & fm & (hi > 0.0) & (ws >= hi), 5, st)
                    st = tl.where(na & fm & (hi < 0.0) & (ws >= hi), 6, st)
                    tl.store(w_ptr + base + offs, ws.to(tl.float32), mask=ib)
                    tl.store(state_ptr + base + offs, st, mask=ib)
            tl.store(need_lam_ptr + b_idx, tl.full([], 1, dtype=tl.int8))
        else:
            for cs in range(0, N, BLOCK_C):
                offs = cs + tl.arange(0, BLOCK_C)
                ib = offs < N
                z = tl.load(zr + offs, mask=ib, other=0.0).to(tl.float64)
                lo = tl.load(lr + offs, mask=ib, other=0.0).to(tl.float64)
                hi = tl.maximum(tl.load(hr + offs, mask=ib, other=0.0).to(tl.float64), lo)
                if HAS_TMASK:
                    fm = ib & (tl.load(tr + offs, mask=ib, other=0) != 0) & (hi > lo)
                else:
                    fm = ib & (hi > lo)
                if MARKET_NEUTRAL:
                    wf = tl.where(
                        f0 == 1, lo, tl.where(f0 == 2, hi, tl.minimum(tl.maximum(z - mu0, lo), hi))
                    )
                    ws = tl.where(fm, wf, lo)
                    a0 = fm & (ws > lo) & (ws < hi)
                    pl0 = (~fm) | (fm & (~a0) & (ws <= lo))
                else:
                    ws = tl.where(fm, tl.minimum(tl.maximum(z, lo), hi), lo)
                    a0 = fm & (z > lo) & (z < hi)
                    pl0 = (~fm) | (fm & (z <= lo))
                st = tl.where(a0, 1, tl.where(pl0, 2, 3)).to(tl.int8)
                tl.store(w_ptr + base + offs, ws.to(tl.float32), mask=ib)
                tl.store(state_ptr + base + offs, st, mask=ib)
            tl.store(need_lam_ptr + b_idx, tl.full([], 0, dtype=tl.int8))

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

    omega = _get_crps_omega_tables(q64.device, quantile_levels)[4]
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
        order = torch.argsort(atoms.detach(), dim=-1, stable=True)
        a_s = torch.gather(atoms, dim=-1, index=order)
        m_s = torch.gather(masses, dim=-1, index=order)
        c_le = torch.cumsum(m_s, dim=-1)
        cand = (c_le >= alpha) | (c_le >= 1.0 - 1e-12)
        kstar_pos = torch.argmax(cand.to(dtype=torch.int64), dim=-1, keepdim=True)
        idx_pos = torch.arange(NUM_MIXTURE_ATOMS, device=q64.device, dtype=torch.int64)
        is_kstar = idx_pos == kstar_pos
        kstar_f = is_kstar.to(dtype=torch.float64)
        x_star = (a_s * kstar_f).sum(dim=-1)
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


def _launch_crps_fwd_hybrid(
    q_c: Tensor,
    p_c: Tensor,
    rec_c: Tensor,
    y_c: Tensor,
    mask_i8: Tensor,
    omega_tables: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, float, float],
    *,
    has_mask: bool,
    expm1_log_clamp: float,
    fz0_weight: float,
    fz0_alpha: float,
    fz0_c0: float,
    write_lo: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run hybrid DS fast-path + zero-sync persistent FP64 fallback, returning (hi, lo, fb_cnt)."""
    n_rows = int(q_c.shape[0])
    dev = q_c.device
    w_hi, w_lo, _ph, _pl, w64, _th, _tl = omega_tables
    out = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    out_lo = (
        torch.empty((n_rows,), device=dev, dtype=torch.float32) if write_lo else _get_dummy_f32(dev)
    )
    fb_cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    if n_rows == 0:
        return out, out_lo, fb_cnt

    fb_idx = torch.empty((n_rows,), device=dev, dtype=torch.int32)
    use_fz0 = float(fz0_weight) > 0.0
    clamp_hi, clamp_lo = _split_f64_to_ds(expm1_log_clamp)
    fzw_hi, fzw_lo = _split_f64_to_ds(fz0_weight)
    fza_hi, fza_lo = _split_f64_to_ds(fz0_alpha)
    fzc_hi, fzc_lo = _split_f64_to_ds(fz0_c0)

    def _grid(meta: dict[str, Any]) -> tuple[int]:
        return (triton.cdiv(n_rows, meta["BLOCK_R"]),)

    _crps_mix_fz0_fwd_ds_kernel[_grid](
        q_c,
        p_c,
        rec_c,
        y_c,
        mask_i8,
        w_hi,
        w_lo,
        out,
        out_lo,
        fb_idx,
        fb_cnt,
        R=n_rows,
        CLAMP_HI=clamp_hi,
        CLAMP_LO=clamp_lo,
        FZ0_W_HI=fzw_hi,
        FZ0_W_LO=fzw_lo,
        FZ0_A_HI=fza_hi,
        FZ0_A_LO=fza_lo,
        FZ0_C0_HI=fzc_hi,
        FZ0_C0_LO=fzc_lo,
        HAS_MASK=has_mask,
        USE_FZ0=use_fz0,
        WRITE_LO=write_lo,
        enable_reflect_ftz=False,
    )
    # Zero-sync CUDA-Graph-safe indirect persistent fallback (~3 us no-op when fb_cnt == 0!)
    fb_grid = (min(triton.cdiv(n_rows, 8), 256),)
    _crps_mix_fz0_fwd_fp64_fallback_kernel[fb_grid](
        q_c,
        p_c,
        rec_c,
        y_c,
        w64,
        out,
        out_lo,
        fb_idx,
        fb_cnt,
        CLAMP_BITS=_f64_to_i64_bits(expm1_log_clamp),
        FZ0_W_BITS=_f64_to_i64_bits(fz0_weight),
        FZ0_A_BITS=_f64_to_i64_bits(fz0_alpha),
        FZ0_C0_BITS=_f64_to_i64_bits(fz0_c0),
        USE_FZ0=use_fz0,
        WRITE_LO=write_lo,
        BLOCK_R=8,
        num_warps=4,
        num_stages=2,
        enable_reflect_ftz=False,
    )
    return out, out_lo, fb_cnt


class _FusedCRPSMixFZ0Fn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_flat: Tensor,
        p_flat: Tensor,
        rec_flat: Tensor,
        y_flat: Tensor,
        mask_flat: Tensor | None,
        quantile_levels: tuple[float, ...],
        expm1_log_clamp: float,
        fz0_weight: float,
        fz0_alpha: float,
        fz0_c0: float,
        return_lo: bool,
    ) -> tuple[Tensor, Tensor]:
        q_c = q_flat.contiguous()
        p_c = p_flat.contiguous()
        rec_c = rec_flat.contiguous()
        y_c = y_flat.contiguous()
        dev = q_c.device

        has_mask = mask_flat is not None
        if has_mask:
            if mask_flat is None:
                raise RuntimeError("Internal error: mask_flat is None when has_mask is True")
            mask_i8 = mask_flat.to(device=dev, dtype=torch.int8).contiguous()
        else:
            mask_i8 = _get_dummy_i8(dev)

        omega_tables = _get_crps_omega_tables(dev, quantile_levels)
        out, out_lo, _fb_cnt = _launch_crps_fwd_hybrid(
            q_c,
            p_c,
            rec_c,
            y_c,
            mask_i8,
            omega_tables,
            has_mask=has_mask,
            expm1_log_clamp=float(expm1_log_clamp),
            fz0_weight=float(fz0_weight),
            fz0_alpha=float(fz0_alpha),
            fz0_c0=float(fz0_c0),
            write_lo=bool(return_lo),
        )
        ctx.mark_non_differentiable(out_lo)
        ctx.save_for_backward(q_c, p_c, rec_c, y_c, mask_i8)
        ctx.quantile_levels = quantile_levels
        ctx.has_mask = has_mask
        ctx.expm1_log_clamp = float(expm1_log_clamp)
        ctx.fz0_weight = float(fz0_weight)
        ctx.fz0_alpha = float(fz0_alpha)
        ctx.fz0_c0 = float(fz0_c0)
        return out, out_lo

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor, _grad_lo: Tensor | None) -> tuple[Any, ...]:
        assert_strict_ieee_fp32_runtime(grad_out.device)
        q_c, p_c, rec_c, y_c, mask_i8 = ctx.saved_tensors
        g_c = _assert_strict_fp32_tensor(grad_out, "grad_out").contiguous()
        n_rows = int(q_c.shape[0])
        dev = q_c.device

        dq = torch.empty_like(q_c)
        dp = torch.empty_like(p_c)
        drec = torch.empty_like(rec_c)

        if n_rows > 0:
            w_hi, w_lo, pref_hi, pref_lo, w64, tot_hi, tot_lo = _get_crps_omega_tables(
                dev, ctx.quantile_levels
            )
            fb_cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
            fb_idx = torch.empty((n_rows,), device=dev, dtype=torch.int32)
            use_fz0 = ctx.fz0_weight > 0.0
            clamp_hi, clamp_lo = _split_f64_to_ds(ctx.expm1_log_clamp)
            fzw_hi, fzw_lo = _split_f64_to_ds(ctx.fz0_weight)
            fza_hi, fza_lo = _split_f64_to_ds(ctx.fz0_alpha)
            fzc_hi, fzc_lo = _split_f64_to_ds(ctx.fz0_c0)

            def _grid(meta: dict[str, Any]) -> tuple[int]:
                return (triton.cdiv(n_rows, meta["BLOCK_R"]),)

            _crps_mix_fz0_bwd_ds_kernel[_grid](
                q_c,
                p_c,
                rec_c,
                y_c,
                mask_i8,
                w_hi,
                w_lo,
                pref_hi,
                pref_lo,
                g_c,
                dq,
                dp,
                drec,
                fb_idx,
                fb_cnt,
                R=n_rows,
                CLAMP_HI=clamp_hi,
                CLAMP_LO=clamp_lo,
                FZ0_W_HI=fzw_hi,
                FZ0_W_LO=fzw_lo,
                FZ0_A_HI=fza_hi,
                FZ0_A_LO=fza_lo,
                FZ0_C0_HI=fzc_hi,
                FZ0_C0_LO=fzc_lo,
                OMEGA_TOT_HI=tot_hi,
                OMEGA_TOT_LO=tot_lo,
                HAS_MASK=ctx.has_mask,
                USE_FZ0=use_fz0,
                enable_reflect_ftz=False,
            )
            fb_grid = (min(triton.cdiv(n_rows, 8), 256),)
            _crps_mix_fz0_bwd_fp64_fallback_kernel[fb_grid](
                q_c,
                p_c,
                rec_c,
                y_c,
                w64,
                g_c,
                dq,
                dp,
                drec,
                fb_idx,
                fb_cnt,
                CLAMP_BITS=_f64_to_i64_bits(ctx.expm1_log_clamp),
                FZ0_W_BITS=_f64_to_i64_bits(ctx.fz0_weight),
                FZ0_A_BITS=_f64_to_i64_bits(ctx.fz0_alpha),
                FZ0_C0_BITS=_f64_to_i64_bits(ctx.fz0_c0),
                USE_FZ0=use_fz0,
                BLOCK_R=8,
                num_warps=4,
                num_stages=2,
                enable_reflect_ftz=False,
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
            None,
        )


class _FusedBoxNeutralKKTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        z2d: Tensor,
        lo2d: Tensor,
        hi2d: Tensor,
        tgt1d: Tensor | None,
        gcap1d: Tensor | None,
        tmask2d: Tensor | None,
        market_neutral: bool,
        tgt_scalar_f64: float,
        gcap_scalar_f64: float,
        check_finite: bool,
        strict_feasibility: bool,
        out_err_flag: Tensor | None,
    ) -> Tensor:
        z_c = z2d.contiguous()
        lo_c = lo2d.contiguous()
        hi_c = hi2d.contiguous()
        dev = z_c.device
        tgt_is_scalar = tgt1d is None
        gcap_is_scalar = gcap1d is None
        tgt_c = _get_dummy_f32(dev) if tgt_is_scalar else tgt1d.contiguous()
        gcap_c = _get_dummy_f32(dev) if gcap_is_scalar else gcap1d.contiguous()
        bsz, n_assets = z_c.shape

        w_out = torch.empty_like(z_c)
        state = torch.empty((bsz, n_assets), device=dev, dtype=torch.int8)
        need_lam = torch.empty((bsz,), device=dev, dtype=torch.int8)

        has_tmask = tmask2d is not None
        if has_tmask:
            if tmask2d is None:
                raise RuntimeError("Internal error: tmask2d is None when has_tmask is True")
            tm_i8 = tmask2d.to(device=dev, dtype=torch.int8).contiguous()
            stride_tb, stride_tn = tm_i8.stride(0), tm_i8.stride(1)
        else:
            tm_i8 = _get_dummy_i8(dev)
            stride_tb, stride_tn = 0, 0

        need_validate = bool(check_finite or strict_feasibility)
        if need_validate:
            err_flag = (
                out_err_flag
                if out_err_flag is not None
                else torch.zeros((1,), device=dev, dtype=torch.int32)
            )
        else:
            err_flag = _get_dummy_i32(dev)

        block_n_bwd = max(16, int(triton.next_power_of_2(n_assets)))
        num_warps_bwd = 4 if block_n_bwd <= 512 else (8 if block_n_bwd <= 2048 else 16)

        if bsz > 0 and n_assets > 0:
            tgt_bits = _f64_to_i64_bits(tgt_scalar_f64)
            gcap_bits = _f64_to_i64_bits(gcap_scalar_f64)
            if n_assets <= _KKT_DIRECT_MAX_N:
                block_n = max(16, int(triton.next_power_of_2(n_assets)))
                num_warps = 4 if block_n <= 512 else 8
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
                    err_flag,
                    z_c.stride(0),
                    z_c.stride(1),
                    lo_c.stride(0),
                    lo_c.stride(1),
                    hi_c.stride(0),
                    hi_c.stride(1),
                    stride_tb,
                    stride_tn,
                    N=n_assets,
                    TGT_SCALAR_BITS=tgt_bits,
                    GCAP_SCALAR_BITS=gcap_bits,
                    TGT_IS_SCALAR=tgt_is_scalar,
                    GCAP_IS_SCALAR=gcap_is_scalar,
                    MARKET_NEUTRAL=bool(market_neutral),
                    HAS_TMASK=has_tmask,
                    CHECK_FINITE=bool(check_finite),
                    STRICT_FEAS=bool(strict_feasibility),
                    BLOCK_N=block_n,
                    num_warps=num_warps,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
            else:
                # Zero-spill L1-resident chunked solver for N in (1024, 4096]
                _kkt_box_neutral_fwd_chunked_kernel[(bsz,)](
                    z_c,
                    lo_c,
                    hi_c,
                    tm_i8,
                    tgt_c,
                    gcap_c,
                    w_out,
                    state,
                    need_lam,
                    err_flag,
                    N=n_assets,
                    TGT_SCALAR_BITS=tgt_bits,
                    GCAP_SCALAR_BITS=gcap_bits,
                    TGT_IS_SCALAR=tgt_is_scalar,
                    GCAP_IS_SCALAR=gcap_is_scalar,
                    MARKET_NEUTRAL=bool(market_neutral),
                    HAS_TMASK=has_tmask,
                    CHECK_FINITE=bool(check_finite),
                    STRICT_FEAS=bool(strict_feasibility),
                    BLOCK_C=_KKT_CHUNK_SIZE,
                    num_warps=8,
                    num_stages=2,
                    enable_reflect_ftz=False,
                )
            if need_validate and out_err_flag is None:
                bits = int(err_flag.item())
                if bits != 0:
                    _raise_kkt_error_bits(bits)

        ctx.save_for_backward(state, need_lam)
        ctx.market_neutral = bool(market_neutral)
        ctx.block_n = block_n_bwd
        ctx.num_warps = num_warps_bwd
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
                num_stages=2,
                enable_reflect_ftz=False,
            )

        return (
            gz if ctx.needs_input_grad[0] else None,
            glo if ctx.needs_input_grad[1] else None,
            ghi if ctx.needs_input_grad[2] else None,
            gtgt if ctx.needs_input_grad[3] else None,
            ggcap if ctx.needs_input_grad[4] else None,
            None,
            None,
            None,
            None,
            None,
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
            all_ok = torch.stack(
                [
                    torch.where(m_q, torch.isfinite(q), True).all(),
                    torch.where(mask_valid, torch.isfinite(p), True).all(),
                    torch.where(mask_valid, torch.isfinite(rec), True).all(),
                    torch.where(mask_valid, torch.isfinite(y), True).all(),
                ]
            ).all()
        else:
            all_ok = torch.stack(
                [
                    torch.isfinite(q).all(),
                    torch.isfinite(p).all(),
                    torch.isfinite(rec).all(),
                    torch.isfinite(y).all(),
                ]
            ).all()
        if not bool(all_ok.item()):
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
    q_levels_key = tuple(float(v) for v in quantile_levels)

    want_mean = reduction == "mean"
    elem_flat, elem_lo_flat = _FusedCRPSMixFZ0Fn.apply(
        q_flat,
        p_flat,
        rec_flat,
        y_flat,
        mask_flat,
        q_levels_key,
        float(expm1_log_clamp),
        float(fz0_weight),
        float(fz0_alpha),
        1.0 - float(fz0_l_min),
        want_mean and n_rows > 0,
    )
    elem = elem_flat.reshape(prefix)
    if not want_mean:
        return elem

    if n_rows == 0:
        return _attach_strict_fp32_backward_guard((elem * 0.0).sum())
    # Exact compensated sum using DS residual out_lo (<= 1e-12 vs FP64 mean, 0 host syncs!)
    tot64 = elem_flat.to(dtype=torch.float64).sum() + elem_lo_flat.to(dtype=torch.float64).sum()
    if mask_valid is not None:
        denom = mask_valid.to(dtype=torch.float64).sum()
        safe_denom = denom.clamp(min=1.0)
        zero_link = (elem_flat * 0.0).sum().to(dtype=torch.float64)
        mean64 = torch.where(denom > 0.0, tot64 / safe_denom, zero_link)
        return _attach_strict_fp32_backward_guard(mean64.to(dtype=torch.float32))
    return (tot64 / float(n_rows)).to(dtype=torch.float32)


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
    out_err_flag: Tensor | None = None,
) -> Tensor:
    """Batched pure IEEE FP32 (internal exact FP64) box-neutral-gross KKT projection + implicit bwd.

    Matches ``sota_decision_models.project_box_neutral_gross_exact`` in both forward primal
    solution and exact active-set implicit KKT cotangent backward. Validation is fused directly
    into the forward Triton kernel via a 5-bit ``int32`` device bitmask (bit 0: non-finite,
    bit 1: ``lo > hi``, bit 2: ``gross_cap < 0``, bit 3: gross infeasible, bit 4: neutrality
    infeasible). Pass a pre-zeroed 1-element ``torch.int32`` CUDA tensor via ``out_err_flag``
    to defer the host check for zero-sync CUDA Graph capture.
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

    if out_err_flag is not None:
        out_err_flag = _validate_kkt_out_err_flag(
            out_err_flag,
            dev,
            [
                z,
                lo,
                hi,
                target_sum if isinstance(target_sum, Tensor) else None,
                gross_cap if isinstance(gross_cap, Tensor) else None,
                tradable_mask if isinstance(tradable_mask, Tensor) else None,
            ],
        )

    tgt1d: Tensor | None = None
    tgt_scalar_f64: float = 0.0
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
        tgt_scalar_f64 = _round_f32_to_f64(float(target_sum))

    gcap1d: Tensor | None = None
    gcap_scalar_f64: float = 1.0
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
        gcap_scalar_f64 = _round_f32_to_f64(float(gross_cap))

    tmask2d: Tensor | None = None
    if tradable_mask is not None:
        tmask_checked = _assert_bool_mask(tradable_mask, tuple(orig_shape), "tradable_mask")
        if tmask_checked.device != dev:
            raise ValueError(f"tradable_mask device {tmask_checked.device} != z device {dev}")
        tmask2d = tmask_checked.reshape(bsz, n_assets)

    eff_backend = _resolve_backend(backend, dev)
    if bsz == 0 or n_assets == 0:
        tgt_e = (
            tgt1d
            if tgt1d is not None
            else torch.full((bsz,), tgt_scalar_f64, device=dev, dtype=torch.float32)
        )
        gcap_e = (
            gcap1d
            if gcap1d is not None
            else torch.full((bsz,), gcap_scalar_f64, device=dev, dtype=torch.float32)
        )
        if bsz > 0 and (check_finite or strict_feasibility):
            with torch.no_grad():
                b_nf = ~(torch.isfinite(tgt_e).all() & torch.isfinite(gcap_e).all())
                g64_e = gcap_e.to(torch.float64)
                t64_e = tgt_e.to(torch.float64)
                b_gneg = (g64_e < -1e-12).any() if strict_feasibility else (g64_e < -1e-6).any()
                b_neut = (
                    (t64_e.abs() > 1e-12).any()
                    if (strict_feasibility and market_neutral)
                    else torch.zeros((), device=dev, dtype=torch.bool)
                )
                mask_bits = (
                    b_nf.to(torch.int32) + b_gneg.to(torch.int32) * 4 + b_neut.to(torch.int32) * 16
                )
            if out_err_flag is not None:
                # Zero host-sync accumulation for CUDA Graph capture!
                out_err_flag.bitwise_or_(mask_bits.reshape(1))
            else:
                bits = int(mask_bits.item())
                if bits & 1:
                    raise ValueError("NON-FINITE inputs passed to fused_box_neutral_kkt_proj_fp32")
                if bits != 0:
                    if strict_feasibility:
                        raise ValueError("JOINT_CONSTRAINTS_INFEASIBLE on empty asset slice")
                    raise ValueError("gross_cap must be >= 0")
        empty_out = z * 0.0 + (lo.sum() + hi.sum() + tgt_e.sum() + gcap_e.sum()) * 0.0
        return _attach_strict_fp32_backward_guard(empty_out)

    need_triton = eff_backend == "triton" and n_assets <= _KKT_SINGLE_CTA_MAX_N
    if need_triton:
        # Fused 5-bit int32 device-side bitmask validator executes inside _kkt_box_neutral_fwd*!
        out2d = _FusedBoxNeutralKKTFn.apply(
            z2d,
            lo2d,
            hi2d,
            tgt1d,
            gcap1d,
            tmask2d,
            bool(market_neutral),
            tgt_scalar_f64,
            gcap_scalar_f64,
            bool(check_finite),
            bool(strict_feasibility),
            out_err_flag,
        )
        return out2d.reshape(orig_shape)

    # Lazy import avoids mutating torch.backends.cudnn.allow_tf32 when importing this kernel module.
    from mars_titan.v15.tier_b.sota_decision_models import (
        _project_box_neutral_gross_nosync,
        project_box_neutral_gross_exact,
    )

    # CPU or N > 4096 fallback path
    tgt_fb = (
        tgt1d
        if tgt1d is not None
        else torch.full((bsz,), tgt_scalar_f64, device=dev, dtype=torch.float32)
    )
    gcap_fb = (
        gcap1d
        if gcap1d is not None
        else torch.full((bsz,), gcap_scalar_f64, device=dev, dtype=torch.float32)
    )
    if out_err_flag is not None:
        # Fully zero-sync 5-bit device-side validation + deterministic sentinel masking
        # (supports CUDA Graph capture identically on N > 4096 and backend='cpu').
        with torch.no_grad():
            lo64_v = lo2d.to(torch.float64)
            hi_raw64_v = hi2d.to(torch.float64)
            hi64_v = torch.maximum(hi_raw64_v, lo64_v)
            tgt64_v = tgt_fb.to(torch.float64).unsqueeze(1)
            gcap_raw64_v = gcap_fb.to(torch.float64).unsqueeze(1)
            gcap64_v = torch.clamp(gcap_raw64_v, min=0.0)
            if check_finite or strict_feasibility:
                row_nf = ~(
                    torch.isfinite(z2d).all(dim=1)
                    & torch.isfinite(lo2d).all(dim=1)
                    & torch.isfinite(hi2d).all(dim=1)
                    & torch.isfinite(tgt_fb)
                    & torch.isfinite(gcap_fb)
                )
                row_box = (
                    (lo64_v > hi_raw64_v).any(dim=1)
                    if strict_feasibility
                    else (lo64_v > hi_raw64_v + 1e-6).any(dim=1)
                )
                row_gneg = (
                    (gcap_raw64_v.squeeze(1) < -1e-12)
                    if strict_feasibility
                    else (gcap_raw64_v.squeeze(1) < -1e-6)
                )
                if strict_feasibility:
                    fm_v = (
                        (tmask2d & (hi64_v > lo64_v)) if tmask2d is not None else (hi64_v > lo64_v)
                    )
                    hf_v = fm_v.any(dim=1, keepdim=True)
                    lw_v = torch.where(fm_v, 0.0, lo64_v)
                    s_free_v = tgt64_v - lw_v.sum(dim=1, keepdim=True)
                    g_free_v = gcap64_v - lw_v.abs().sum(dim=1, keepdim=True)
                    fl_v = torch.where(fm_v, lo64_v, 0.0).sum(dim=1, keepdim=True)
                    fh_v = torch.where(fm_v, hi64_v, 0.0).sum(dim=1, keepdim=True)
                    flp_v = torch.where(fm_v, torch.clamp(lo64_v, min=0.0), 0.0).sum(
                        dim=1, keepdim=True
                    )
                    fhn_v = torch.where(fm_v, torch.clamp(hi64_v, max=0.0), 0.0).sum(
                        dim=1, keepdim=True
                    )
                    min_abs_v = flp_v - fhn_v
                    row_gross = (g_free_v < (min_abs_v - 1e-12)).squeeze(1)
                    if market_neutral:
                        mg_s = torch.maximum(2.0 * flp_v - s_free_v, s_free_v - 2.0 * fhn_v)
                        row_neut = (
                            (s_free_v < (fl_v - 1e-12))
                            | (s_free_v > (fh_v + 1e-12))
                            | (g_free_v < (mg_s - 1e-12))
                            | ((~hf_v) & (s_free_v.abs() > 1e-12))
                        ).squeeze(1)
                    else:
                        row_neut = torch.zeros((bsz,), device=dev, dtype=torch.bool)
                else:
                    row_gross = torch.zeros((bsz,), device=dev, dtype=torch.bool)
                    row_neut = torch.zeros((bsz,), device=dev, dtype=torch.bool)
                agg_bits = (
                    row_nf.any().to(torch.int32)
                    + row_box.any().to(torch.int32) * 2
                    + row_gneg.any().to(torch.int32) * 4
                    + row_gross.any().to(torch.int32) * 8
                    + row_neut.any().to(torch.int32) * 16
                )
                out_err_flag.bitwise_or_(agg_bits.reshape(1))
                bad_row = row_nf | row_box | row_gneg | row_gross | row_neut
            else:
                row_nf = torch.zeros((bsz,), device=dev, dtype=torch.bool)
                bad_row = row_nf
            bad_2d = bad_row.unsqueeze(1)
            nf_2d = row_nf.unsqueeze(1)

        z64 = torch.where(bad_2d, 0.0, z2d.to(torch.float64))
        lo64 = torch.where(bad_2d, -1.0, lo2d.to(torch.float64))
        hi64 = torch.where(
            bad_2d, 1.0, torch.maximum(hi2d.to(torch.float64), lo2d.to(torch.float64))
        )
        tgt64 = torch.where(bad_2d, 0.0, tgt_fb.to(torch.float64).unsqueeze(1))
        gcap64 = torch.where(
            bad_2d, 1.0, torch.clamp(gcap_fb.to(torch.float64).unsqueeze(1), min=0.0)
        )
        tm_safe = torch.where(bad_2d, True, tmask2d) if tmask2d is not None else None
        out_raw = _project_box_neutral_gross_nosync(
            z64,
            lo64,
            hi64,
            market_neutral=bool(market_neutral),
            tgt64=tgt64,
            gcap64=gcap64,
            t_mask=tm_safe,
        ).to(dtype=torch.float32)
        sentinel = torch.where(nf_2d, float("nan"), 0.0).to(dtype=torch.float32)
        out_masked = torch.where(bad_2d, sentinel, out_raw)
        return _attach_strict_fp32_backward_guard(out_masked.reshape(orig_shape))

    if check_finite or strict_feasibility:
        with torch.no_grad():
            nonfin_t = ~(
                torch.isfinite(z2d).all()
                & torch.isfinite(lo2d).all()
                & torch.isfinite(hi2d).all()
                & torch.isfinite(tgt_fb).all()
                & torch.isfinite(gcap_fb).all()
            )
            lo_chk = lo2d.to(torch.float64)
            hi_raw_chk = hi2d.to(torch.float64)
            gcap_chk = gcap_fb.to(torch.float64)
            bad_box_t = (
                (lo_chk > hi_raw_chk).any()
                if strict_feasibility
                else (lo_chk > hi_raw_chk + 1e-6).any()
            )
            bad_gneg_t = (
                (gcap_chk < -1e-12).any() if strict_feasibility else (gcap_chk < -1e-6).any()
            )
            err_mask = torch.stack([nonfin_t, bad_box_t, bad_gneg_t])
            if bool(err_mask.any().item()):
                f_nonfin, f_box, _f_gneg = [bool(v) for v in err_mask.tolist()]
                if f_nonfin:
                    raise ValueError("NON-FINITE inputs passed to fused_box_neutral_kkt_proj_fp32")
                if f_box:
                    raise ValueError("Infeasible box bounds: lo > hi")
                raise ValueError("gross_cap must be >= 0")

    # Pass FP64 views to the exact reference solver (which widens to float64 internally
    # anyway) so CUDA FP32 auto-dispatch inside ``project_box_neutral_gross_exact``
    # cannot re-enter ``fused_box_neutral_kkt_proj_fp32`` on large-N (N > 4096) fallbacks.
    out_ref = project_box_neutral_gross_exact(
        z2d.to(dtype=torch.float64),
        lo2d.to(dtype=torch.float64),
        hi2d.to(dtype=torch.float64),
        market_neutral=bool(market_neutral),
        target_sum=tgt_fb,
        gross_cap=gcap_fb,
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
