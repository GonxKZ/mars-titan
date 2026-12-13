"""V15 Additive-First Dual-Axis SSA Residual Bridge (`T-SSA` + `CS-SSA`).

Connects ANY backbone hidden representation ``(B, T, N, D)`` (and gracefully lifts ``(N, D)`` or
``(T, N, D)``, restoring exact input rank) into the live clean-room V15 kernels:

1. **Temporal Causal Axis (`T-SSA`)**: ``mars_titan.v15.kernels.ssa_temporal.TemporalSSA``
   applied independently per asset across time ``T`` with strict causal availability mask
   ``ts_avail_ns <= decision_ts_ns`` (zero future leakage, zero cross-asset contamination).
2. **Cross-Sectional Axis (`CS-SSA`)**: ``mars_titan.v15.kernels.ssa_cross_sectional``
   (``CrossSectionalSSA``) applied per ``(b, t)`` session panel ``(N, D)`` with hard ``FM-8``
   instrument_type)`` pre-summary partitioning and deterministic ``(score DESC, asset_uid ASC)``
   tie-breaking (exact ``0.000e+00`` cross-market isolation and permutation equivariance).

Additive-first & numerical guarantees:
- ``enabled=False``: immediate zero-cost bypass returning the exact input tensor object
  (``0.000e+00`` bit-exact diff, zero RNG consumption, zero buffer mutation).
- ``enabled=True`` at initialization: delegates Single-Zero initialization strictly to the live
  kernels' own ``w_out = 0`` projections (avoiding FM-5 double-zero gradient deadlock!), yielding
  exact ``0.000e+00`` initial residual perturbation while ensuring non-zero ``dL/dW_out`` on
  step 0 and full internal gradient flow from step 1 onward.
- Overflow-safe per-token FP64 RMSNorm before each SSA stage ensures finite, well-conditioned
  outputs and gradients even under extreme 1929/2008/2020 tail hidden states (``|h| ~ 1e4``)
  without introducing any cross-asset or cross-time coupling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from mars_titan.v15.families.dataset_era_adapter import (
    DEFAULT_LISTING_EPOCH_ID,
    EARLIEST_VALID_TS_NS,
    TypedEraBatch,
    _assert_bool_tensor,
    _assert_float_ieee_tensor,
    _assert_int_tensor,
    _assert_no_autocast_active,
    _broadcast_btn_tensor,
    _is_cuda_capturing,
    _record_or_raise_device_flag,
    attach_strict_fp32_backward_guard,
    columns_have_invariant_identity,
    validate_asset_uid_range,
    validate_original_market_and_instrument,
)
from mars_titan.v15.families.unified_horizon_head import fp64_safe_rmsnorm
from mars_titan.v15.kernels.ssa_cross_sectional import (
    CausalLeadLagRingBuffer,
    CrossSectionalSSA,
    CrossSectionalSSATrace,
    _canonical_nonneg_fm8_pair_ids,
)
from mars_titan.v15.kernels.ssa_temporal import TemporalSSA, TemporalSSATrace


def _pow2_scale_factors(
    scale: Tensor,
    active: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute exact 0-ULP two-step power-of-2 forward & inverse scaling factors.

    Splits ``-exp`` into two half-exponents ``(s1, s2)`` with ``|s1|, |s2| <= 537`` so neither
    forward ``2^s1, 2^s2`` nor inverse ``2^-s1, 2^-s2`` EVER overflows or becomes subnormal in
    FP64, eliminating ``1 / subnormal -> inf -> NaN`` in backward across ``[2^-1074, DBL_MAX]``.
    """
    ones = torch.ones_like(scale)
    scale_det = torch.where(active, scale.detach(), ones)
    _, exp_raw = torch.frexp(scale_det)
    # Cap exponent at 1023 (keeping mantissa in [1, 2) near DBL_MAX) so inv1 * inv2 <= 2^1023
    # stays strictly < DBL_MAX even during autograd backward passes (preventing +inf * 0 = NaN)!
    exp = torch.where(active, exp_raw.clamp(max=1023), torch.zeros_like(exp_raw))
    s_total = -exp
    s1 = torch.div(s_total, 2, rounding_mode="trunc")
    s2 = s_total - s1
    fwd1 = torch.ldexp(ones, s1)
    fwd2 = torch.ldexp(ones, s2)
    inv1 = torch.ldexp(ones, -s1)
    inv2 = torch.ldexp(ones, -s2)
    return fwd1, fwd2, inv1, inv2, exp


def _two_sum_fp64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth error-free transformation ``(s, e)`` with detached rounding residual ``e``."""
    s = a + b
    with torch.no_grad():
        a_d = a.detach()
        b_d = b.detach()
        s_d = a_d + b_d
        v = s_d - a_d
        e = (a_d - (s_d - v)) + (b_d - v)
    return s, e


def _two_prod_fp64(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Veltkamp-Dekker error-free product ``(p, e)`` for bounded inputs with detached ``e``."""
    p = a * b
    with torch.no_grad():
        a_d = a.detach()
        b_d = b.detach()
        p_d = a_d * b_d
        c_split = 134217729.0  # 2^27 + 1 exact binary64 split constant
        ca = c_split * a_d
        a_hi = ca - (ca - a_d)
        a_lo = a_d - a_hi
        cb = c_split * b_d
        b_hi = cb - (cb - b_d)
        b_lo = b_d - b_hi
        e = ((a_hi * b_hi - p_d) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, e


def _dd_add_fp64(
    a_hi: Tensor,
    a_lo: Tensor,
    b_hi: Tensor,
    b_lo: Tensor,
) -> tuple[Tensor, Tensor]:
    """106-bit Double-Double addition preserving exact first-order gradient through ``hi``."""
    s_hi, s_lo = _two_sum_fp64(a_hi, b_hi)
    r_hi, r_lo = _two_sum_fp64(s_hi, s_lo + (a_lo + b_lo))
    return r_hi, r_lo


def _dd_dot_fp64(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
    """Vectorized ``O(log2 D)`` 106-bit Double-Double dot product along ``dim=-1`` (keepdim)."""
    cur_hi, cur_lo = _two_prod_fp64(x, y)
    while cur_hi.shape[-1] > 1:
        m = cur_hi.shape[-1]
        half = m // 2
        s_hi, s_lo = _dd_add_fp64(
            cur_hi[..., :half],
            cur_lo[..., :half],
            cur_hi[..., half : 2 * half],
            cur_lo[..., half : 2 * half],
        )
        if m % 2 == 1:
            cur_hi = torch.cat([s_hi, cur_hi[..., -1:]], dim=-1)
            cur_lo = torch.cat([s_lo, cur_lo[..., -1:]], dim=-1)
        else:
            cur_hi = s_hi
            cur_lo = s_lo
    return cur_hi, cur_lo


def _dd_div_fp64(
    a_hi: Tensor,
    a_lo: Tensor,
    b_hi: Tensor,
    b_lo: Tensor,
) -> tuple[Tensor, Tensor]:
    """106-bit Double-Double quotient preserving exact analytical quotient derivative."""
    q1 = a_hi / b_hi
    with torch.no_grad():
        q1_d = q1.detach()
        a_hi_d = a_hi.detach()
        a_lo_d = a_lo.detach()
        b_hi_d = b_hi.detach()
        b_lo_d = b_lo.detach()
        p_hi, p_lo = _two_prod_fp64(q1_d, b_hi_d)
        r_hi, r_lo = _dd_add_fp64(a_hi_d, a_lo_d, -p_hi, -p_lo)
        r_hi, r_lo = _dd_add_fp64(r_hi, r_lo, -q1_d * b_lo_d, torch.zeros_like(b_lo_d))
        q2 = (r_hi + r_lo) / b_hi_d
        q_hi_d = q1_d + q2
        v = q_hi_d - q1_d
        q_lo = (q1_d - (q_hi_d - v)) + (q2 - v)
        delta_hi = q_hi_d - q1_d
    return q1 + delta_hi, q_lo


def _resolve_valid_head_counts(
    d_model: int,
    requested_heads: int,
    requested_kv_heads: int,
) -> tuple[int, int]:
    """Resolve valid ``(n_heads, n_kv_heads)`` dividing ``d_model`` cleanly."""
    if d_model <= 0:
        raise ValueError(f"d_model must be positive, got {d_model}")
    n_h = min(int(requested_heads), d_model)
    while n_h > 1 and (d_model % n_h != 0):
        n_h -= 1
    n_kv = min(int(requested_kv_heads), n_h)
    while n_kv > 1 and (n_h % n_kv != 0):
        n_kv -= 1
    return n_h, n_kv


@dataclass(frozen=True)
class DualSSABridgeConfig:
    """Configuration for ``DualSSABridge`` wiring live ``TemporalSSA`` & ``CrossSectionalSSA``."""

    hidden_dim: int = 128
    n_heads: int = 4
    n_kv_heads: int = 2
    use_temporal_ssa: bool = True
    use_cross_sectional_ssa: bool = True
    # TemporalSSA parameters
    t_block_size: int = 64
    t_top_k_blocks: int = 8
    t_window_size: int = 256
    t_dense_threshold: int = 1024
    t_g_cmp_floor: float = 0.10
    # CrossSectionalSSA parameters
    cs_n_landmarks: int = 64
    cs_k_peer: int = 32
    cs_k_lead: int = 32
    cs_d_idx: int = 16
    cs_block_size: int = 64
    cs_dense_threshold: int = 512
    cs_g_land_floor: float = 0.10
    # Family-specific & safety options
    preserve_phase_norm: bool = False
    pairwise_so2_phase_norm: bool = False
    use_pre_norm: bool = True
    softcap: float = 30.0
    temporal_identity_policy: str = "realign"
    enabled: bool = True
    # FIX-11: wake sparse / lead-lag SSA branches on short T <= 1024 training windows
    force_sparse: bool = False
    train_force_sparse_prob: float = 0.0
    # Certified Blackwell kernel dispatch controls (K1-TSSA, K2-CSSSA)
    # `None` auto-enables certified K2-CSSSA when CUDA Triton is available (exact CPU fallback!).
    use_fused_triton_tssa: bool | None = None
    use_fused_triton_csssa: bool | None = None
    # Vectorized on-device track realign: replaces 5x [B,T,N] `.cpu().tolist()` + triple Python
    # loops + H2D index copies with an on-device radix sort and 1 compact 3-int `meta_3.tolist()`
    # sync (exact 0-ULP parity with legacy `use_gpu_track_realign=False` & dynamic `k_total`!).
    use_gpu_track_realign: bool = True

    def __post_init__(self) -> None:
        for bname in (
            "use_temporal_ssa",
            "use_cross_sectional_ssa",
            "preserve_phase_norm",
            "pairwise_so2_phase_norm",
            "use_pre_norm",
            "enabled",
            "force_sparse",
            "use_gpu_track_realign",
        ):
            bval = getattr(self, bname)
            if type(bval) is not bool:
                raise TypeError(
                    f"{bname} must be a strict bool, got {type(bval).__name__}: {bval!r}"
                )
        for opt_bname in ("use_fused_triton_tssa", "use_fused_triton_csssa"):
            opt_val = getattr(self, opt_bname)
            if opt_val is not None and type(opt_val) is not bool:
                raise TypeError(
                    f"{opt_bname} must be strict bool or None, "
                    f"got {type(opt_val).__name__}"
                )
        for iname, lo_val in (
            ("hidden_dim", 1),
            ("n_heads", 1),
            ("n_kv_heads", 1),
            ("t_block_size", 2),
            ("t_top_k_blocks", 1),
            ("t_window_size", 1),
            ("t_dense_threshold", 1),
            ("cs_n_landmarks", 1),
            ("cs_k_peer", 1),
            ("cs_k_lead", 1),
            ("cs_d_idx", 1),
            ("cs_block_size", 1),
            ("cs_dense_threshold", 1),
        ):
            ival = getattr(self, iname)
            if isinstance(ival, bool):
                raise ValueError(f"{iname} must be int >= {lo_val}, got {ival!r}")
            if type(ival) is not int:
                raise TypeError(
                    f"{iname} must be exact int (no subclass), got {type(ival).__name__}"
                )
            if ival < lo_val:
                if iname in ("n_heads", "n_kv_heads"):
                    raise ValueError("n_heads and n_kv_heads must be >= 1")
                raise ValueError(f"{iname} must be int >= {lo_val}, got {ival!r}")
        if self.temporal_identity_policy not in ("realign", "reject"):
            raise ValueError(
                "temporal_identity_policy must be 'realign' or 'reject', "
                f"got {self.temporal_identity_policy!r}"
            )
        if (
            isinstance(self.softcap, bool)
            or not isinstance(self.softcap, (int, float))
            or not math.isfinite(float(self.softcap))
            or float(self.softcap) <= 0.0
        ):
            raise ValueError(f"softcap must be positive, got {self.softcap!r}")
        if isinstance(self.train_force_sparse_prob, bool) or not isinstance(
            self.train_force_sparse_prob, (int, float)
        ):
            raise TypeError(
                "train_force_sparse_prob must be float in [0, 1], "
                f"got {self.train_force_sparse_prob!r}"
            )
        p_sp = float(self.train_force_sparse_prob)
        if not math.isfinite(p_sp) or not (0.0 <= p_sp <= 1.0):
            raise ValueError(f"train_force_sparse_prob must be finite in [0, 1], got {p_sp!r}")


@dataclass
class DualSSATrace:
    """Optional diagnostic traces emitted by ``DualSSABridge`` when ``return_trace=True``."""

    enabled: bool
    temporal_trace: TemporalSSATrace | None = None
    cross_sectional_traces: list[list[CrossSectionalSSATrace]] = field(default_factory=list)


class _SphereRetractFP64Fn(torch.autograd.Function):
    """Scale-invariant FP64 sphere retraction with exact closed-form O(1) VJP.

    Preserves exact 53-bit forward values across full FP64 ``[2^-1074, DBL_MAX]`` (including tiny
    orthogonal updates alongside ``1.5e308``) while computing analytical ``(grad_h, grad_d)`` in
    normalized ``O(1)`` coordinates so multi-coordinate ``out.backward(ones)`` NEVER overflows
    ``DBL_MAX`` even when ``sum(|out|) > DBL_MAX`` (e.g. ``h=(1.5e308,1.5e308,0,0)``).
    """

    @staticmethod
    def forward(ctx: Any, h_base: Tensor, delta: Tensor) -> Tensor:  # type: ignore[override]
        with torch.no_grad():
            h64 = h_base.detach().to(dtype=torch.float64)
            d64 = delta.detach().to(dtype=torch.float64)
            eps_f64 = float(torch.finfo(torch.float64).eps)
            dd_dust_k = 64.0 * eps_f64 * eps_f64

            # 1. Exact two-step power-of-2 factored ||h64||_2 = r_h_s * 2^exp_h
            scale_h = h64.abs().amax(dim=-1, keepdim=True)
            has_norm = scale_h > 0.0
            fwd1_h, fwd2_h, inv1_h, inv2_h, exp_h = _pow2_scale_factors(scale_h, has_norm)
            h_s = torch.where(has_norm, (h64 * fwd1_h) * fwd2_h, torch.zeros_like(h64))
            nsq_hi, nsq_lo = _dd_dot_fp64(h_s, h_s)
            ones = torch.ones_like(scale_h)
            zeros_s = torch.zeros_like(scale_h)
            safe_nsq_hi = torch.where(has_norm, nsq_hi, ones)
            safe_nsq_lo = torch.where(has_norm, nsq_lo, zeros_s)
            r_h_s = torch.sqrt(safe_nsq_hi)
            h_unit = torch.where(has_norm, h_s / r_h_s, torch.zeros_like(h_s))

            # 2. Exact two-step power-of-2 scaling of delta + 106-bit DD orthogonal projection
            scale_d = d64.abs().amax(dim=-1, keepdim=True)
            d_nonzero = scale_d > 0.0
            fwd1_d, fwd2_d, inv1_d, inv2_d, exp_d = _pow2_scale_factors(scale_d, d_nonzero)
            d_s = (d64 * fwd1_d) * fwd2_d

            dot_hi, dot_lo = _dd_dot_fp64(d_s, h_s)
            alpha_hi, alpha_lo = _dd_div_fp64(dot_hi, dot_lo, safe_nsq_hi, safe_nsq_lo)
            alpha_hi = torch.where(has_norm, alpha_hi, zeros_s)
            alpha_lo = torch.where(has_norm, alpha_lo, zeros_s)
            ah_hi, ah_lo = _two_prod_fp64(alpha_hi, h_s)
            proj_s_lo = ah_lo + alpha_lo * h_s

            t_s_fb_raw = (d_s - ah_hi) - proj_s_lo
            fb_dust = dd_dust_k * (d_s.abs() + ah_hi.abs())
            t_s_fallback = torch.where(
                (fb_dust > 0.0) & (t_s_fb_raw.abs() <= fb_dust),
                torch.zeros_like(t_s_fb_raw),
                t_s_fb_raw,
            )

            proj_hi_probe = (ah_hi * inv1_d) * inv2_d
            proj_lo_probe = (proj_s_lo * inv1_d) * inv2_d
            t_probe = (d64 - proj_hi_probe) - proj_lo_probe
            can_proj_direct = (
                torch.isfinite(proj_hi_probe).all(dim=-1, keepdim=True)
                & torch.isfinite(proj_lo_probe).all(dim=-1, keepdim=True)
                & torch.isfinite(t_probe).all(dim=-1, keepdim=True)
            )
            safe_d64_dir = torch.where(can_proj_direct, d64, torch.zeros_like(d64))
            safe_ah_dir = torch.where(can_proj_direct, ah_hi, torch.zeros_like(ah_hi))
            safe_lo_dir = torch.where(can_proj_direct, proj_s_lo, torch.zeros_like(proj_s_lo))
            safe_inv1_d = torch.where(can_proj_direct, inv1_d, ones)
            safe_inv2_d = torch.where(can_proj_direct, inv2_d, ones)
            proj_hi_d = (safe_ah_dir * safe_inv1_d) * safe_inv2_d
            proj_lo_d = (safe_lo_dir * safe_inv1_d) * safe_inv2_d
            t_raw_dir_pre = (safe_d64_dir - proj_hi_d) - proj_lo_d
            dir_dust = (dd_dust_k * safe_d64_dir.abs()) + (dd_dust_k * proj_hi_d.abs())
            t_raw_direct = torch.where(
                (dir_dust > 0.0) & (t_raw_dir_pre.abs() <= dir_dust),
                torch.zeros_like(t_raw_dir_pre),
                t_raw_dir_pre,
            )
            scale_t_direct = t_raw_direct.abs().amax(dim=-1, keepdim=True)
            t_direct_nz = scale_t_direct > 0.0
            fwd1_td, fwd2_td, _, _, exp_td = _pow2_scale_factors(scale_t_direct, t_direct_nz)
            t_s_direct = (t_raw_direct * fwd1_td) * fwd2_td

            tangent_s_pre = torch.where(can_proj_direct, t_s_direct, t_s_fallback)
            exp_t_pre = torch.where(can_proj_direct, exp_td, exp_d)

            # 3. Second DGKS Gram-Schmidt pass in normalized O(1) space (106-bit DD)
            dot2_hi, dot2_lo = _dd_dot_fp64(tangent_s_pre, h_s)
            alpha2_hi, alpha2_lo = _dd_div_fp64(dot2_hi, dot2_lo, safe_nsq_hi, safe_nsq_lo)
            alpha2_hi = torch.where(has_norm, alpha2_hi, zeros_s)
            alpha2_lo = torch.where(has_norm, alpha2_lo, zeros_s)
            a2h_hi, a2h_lo = _two_prod_fp64(alpha2_hi, h_s)
            tangent_s = (tangent_s_pre - a2h_hi) - (a2h_lo + alpha2_lo * h_s)

            # 4. Exact two-step power-of-2 factored ||tangent_s||_2 and unit tangent direction
            scale_ts = tangent_s.abs().amax(dim=-1, keepdim=True)
            t_nonzero = scale_ts > 0.0
            fwd1_ts, fwd2_ts, _, _, exp_ts = _pow2_scale_factors(scale_ts, t_nonzero)
            t_s = torch.where(
                t_nonzero, (tangent_s * fwd1_ts) * fwd2_ts, torch.zeros_like(tangent_s)
            )
            t_sq_s = t_s.pow(2).sum(dim=-1, keepdim=True)
            safe_t_sq_s = torch.where(t_nonzero, t_sq_s, ones)
            r_ts = torch.sqrt(safe_t_sq_s)
            t_unit = torch.where(t_nonzero, t_s / r_ts, torch.zeros_like(tangent_s))

            # 5. Integer-exponent common-scale cancellation-free sphere retraction across full FP64
            exp_t_eff = torch.where(t_nonzero, exp_t_pre + exp_ts, exp_h)
            exp_m = torch.where(t_nonzero, torch.maximum(exp_h, exp_t_eff), exp_h)
            diff_h = (exp_h - exp_m).clamp(min=-1075)
            diff_t = (exp_t_eff - exp_m).clamp(min=-1075)
            rh_m = r_h_s * torch.ldexp(ones, diff_h)
            rt_m = torch.where(t_nonzero, r_ts * torch.ldexp(ones, diff_t), zeros_s)

            c_m = torch.maximum(rh_m, rt_m)
            safe_c_m = torch.where(c_m > 0.0, c_m, ones)
            rh_n = rh_m / safe_c_m
            rt_n = rt_m / safe_c_m
            rc_n = torch.hypot(rh_n, rt_n)
            cos_theta = rh_n / rc_n
            sin_theta = rt_n / rc_n
            one_minus_inv = sin_theta * (rt_n / (rc_n + rh_n))
            is_extreme = rt_m > rh_m

            is_large_h = exp_h >= 990
            use_large_branch = has_norm & is_large_h & t_nonzero
            use_direct_delta = has_norm & (~use_large_branch)

            safe_exp_mod = torch.where(
                use_direct_delta & (~is_extreme), exp_t_pre, torch.zeros_like(exp_t_pre)
            )
            s1_mod = torch.div(safe_exp_mod, 2, rounding_mode="trunc")
            s2_mod = safe_exp_mod - s1_mod
            inv1_mod = torch.ldexp(ones, s1_mod)
            inv2_mod = torch.ldexp(ones, s2_mod)
            safe_ts_mod = torch.where(
                use_direct_delta & (~is_extreme), tangent_s, torch.zeros_like(tangent_s)
            )
            tangent_moderate_scaled = ((cos_theta * safe_ts_mod) * inv1_mod) * inv2_mod
            use_direct_raw_t = (
                use_direct_delta
                & can_proj_direct
                & (~is_extreme)
                & (tangent_s.abs() < 1e-250)
                & (h64.abs() < 1e250)
                & (t_raw_direct.abs() < 1e250)
            )
            safe_t_raw_dir = torch.where(
                use_direct_raw_t, t_raw_direct, torch.zeros_like(t_raw_direct)
            )
            tangent_moderate = torch.where(
                use_direct_raw_t, cos_theta * safe_t_raw_dir, tangent_moderate_scaled
            )

            safe_t_unit = torch.where(
                use_direct_delta & is_extreme, t_unit, torch.zeros_like(t_unit)
            )
            safe_inv1_h_dir = torch.where(use_direct_delta, inv1_h, ones)
            safe_inv2_h_dir = torch.where(use_direct_delta, inv2_h, ones)
            tangent_extreme_scaled = (
                (sin_theta * r_h_s * safe_t_unit) * safe_inv1_h_dir
            ) * safe_inv2_h_dir

            safe_e_shift = torch.where(
                is_extreme & t_nonzero,
                (exp_h - exp_t_eff).clamp(min=-2044, max=20),
                torch.zeros_like(exp_h),
            )
            sh1_ext = torch.div(safe_e_shift, 2, rounding_mode="trunc")
            sh2_ext = safe_e_shift - sh1_ext
            sh1_ext_f = torch.ldexp(ones, sh1_ext)
            sh2_ext_f = torch.ldexp(ones, sh2_ext)
            scale_ext = sin_theta * (r_h_s / r_ts)
            use_ext_raw_t = (
                use_direct_delta
                & can_proj_direct
                & is_extreme
                & t_nonzero
                & (t_unit.abs() < 1e-250)
                & (t_raw_direct.abs() < 1e250)
            )
            safe_t_raw_ext = torch.where(
                use_ext_raw_t, t_raw_direct, torch.zeros_like(t_raw_direct)
            )
            tangent_extreme = torch.where(
                use_ext_raw_t,
                (((safe_t_raw_ext * sh1_ext_f) * scale_ext) * sh2_ext_f),
                tangent_extreme_scaled,
            )

            tangent_term = torch.where(is_extreme, tangent_extreme, tangent_moderate)
            safe_h64_dir = torch.where(use_direct_delta, h64, torch.zeros_like(h64))
            sphere_delta = tangent_term - one_minus_inv * safe_h64_dir
            out_direct = (
                h64 + torch.where(use_direct_delta, sphere_delta, torch.zeros_like(d64))
            ).to(dtype=h_base.dtype)

            rel_shift_mod = torch.where(
                use_large_branch & (~is_extreme),
                (exp_t_pre - exp_h).clamp(min=-1075, max=1020),
                torch.zeros_like(exp_h),
            )
            sr1 = torch.div(rel_shift_mod, 2, rounding_mode="trunc")
            sr2 = rel_shift_mod - sr1
            rel1_mod = torch.ldexp(ones, sr1)
            rel2_mod = torch.ldexp(ones, sr2)
            ts_large_mod = torch.where(
                use_large_branch & (~is_extreme), tangent_s, torch.zeros_like(tangent_s)
            )
            t_in_h_mod = ((cos_theta * ts_large_mod) * rel1_mod) * rel2_mod
            t_in_h_ext = (
                sin_theta
                * r_h_s
                * torch.where(use_large_branch & is_extreme, t_unit, torch.zeros_like(t_unit))
            )
            t_in_h = torch.where(is_extreme, t_in_h_ext, t_in_h_mod)
            h_out_s = cos_theta * h_s + t_in_h
            safe_inv1_h_lg = torch.where(use_large_branch, inv1_h, ones)
            safe_inv2_h_lg = torch.where(use_large_branch, inv2_h, ones)
            use_prescaled_coord = (h64.abs() >= 1e250) | (t_in_h.abs() >= 1e-250)
            out_large_prescaled = (h_out_s * safe_inv1_h_lg) * safe_inv2_h_lg
            comp_mask = use_large_branch & (~use_prescaled_coord)
            safe_h64_comp = torch.where(comp_mask, h64, torch.zeros_like(h64))
            use_raw_t_lg_mod = (
                comp_mask & can_proj_direct & (~is_extreme) & (t_raw_direct.abs() < 1e250)
            )
            use_raw_t_lg_ext = (
                comp_mask & can_proj_direct & is_extreme & t_nonzero & (t_raw_direct.abs() < 1e250)
            )
            use_raw_t_lg = use_raw_t_lg_mod | use_raw_t_lg_ext
            safe_t_raw_lg_mod = torch.where(
                use_raw_t_lg_mod, t_raw_direct, torch.zeros_like(t_raw_direct)
            )
            safe_t_raw_lg_ext = torch.where(
                use_raw_t_lg_ext, t_raw_direct, torch.zeros_like(t_raw_direct)
            )
            safe_t_comp = torch.where(comp_mask & (~use_raw_t_lg), t_in_h, torch.zeros_like(t_in_h))
            t_term_comp = torch.where(
                use_raw_t_lg_mod,
                cos_theta * safe_t_raw_lg_mod,
                torch.where(
                    use_raw_t_lg_ext,
                    (((safe_t_raw_lg_ext * sh1_ext_f) * scale_ext) * sh2_ext_f),
                    (safe_t_comp * safe_inv1_h_lg) * safe_inv2_h_lg,
                ),
            )
            out_large_comp = cos_theta * safe_h64_comp + t_term_comp
            out_large = torch.where(use_prescaled_coord, out_large_prescaled, out_large_comp).to(
                dtype=h_base.dtype
            )
            out = torch.where(use_large_branch, out_large, out_direct)

            # Exponent-separated alpha * cos(theta) = (d . h_unit) / r_c
            # = ((alpha_hi + alpha_lo) * r_h_s / (c_m * rc_n)) * 2^(exp_d - exp_m).
            ac_base = torch.where(
                has_norm & d_nonzero,
                ((alpha_hi + alpha_lo) * r_h_s) / (safe_c_m * rc_n),
                zeros_s,
            )
            ac_exp = torch.where(
                has_norm & d_nonzero,
                exp_d - exp_m,
                torch.zeros_like(exp_h),
            )

        ctx.orig_dtype = h_base.dtype
        ctx.save_for_backward(has_norm, h_unit, t_unit, cos_theta, sin_theta, ac_base, ac_exp)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor]:  # type: ignore[override]
        has_norm, h_unit, t_unit, cos_theta, sin_theta, ac_base, ac_exp = ctx.saved_tensors
        g64 = grad_out.to(dtype=torch.float64)
        row_nonfin = (~torch.isfinite(g64)).any(dim=-1, keepdim=True)
        g64_safe = torch.where(row_nonfin, torch.zeros_like(g64), g64)
        scale_g = g64_safe.abs().amax(dim=-1, keepdim=True)
        ones_s = torch.ones_like(scale_g)
        g_nz = (scale_g > 0.0) & (~row_nonfin)
        fwd1_g, fwd2_g, inv1_g, inv2_g, exp_g = _pow2_scale_factors(scale_g, g_nz)
        g_s = torch.where(g_nz, (g64_safe * fwd1_g) * fwd2_g, torch.zeros_like(g64_safe))

        # Exact O(1) scale-invariant VJP of y(h, d) = r_h * (cos(theta) h_unit + sin(theta) t_unit)
        g_h = (g_s * h_unit).sum(dim=-1, keepdim=True)
        g_t = (g_s * t_unit).sum(dim=-1, keepdim=True)
        g_u = cos_theta * g_h + sin_theta * g_t
        s_perp = sin_theta * g_h - cos_theta * g_t
        u_unit = cos_theta * h_unit + sin_theta * t_unit
        p = g_s - g_u * u_unit
        g_perp_h = g_s - g_h * h_unit
        p_perp_h = g_perp_h - (g_u * sin_theta) * t_unit

        # dL/dd = cos(theta) * (g_perp_h - sin(theta) * g_u * t_unit) = cos(theta) * p_perp_h
        grad_d_s = cos_theta * p_perp_h
        # dL/dh = g_u * h_unit + cos(theta) * p - sin^2(theta) * s_perp * t_unit
        #         - (alpha * cos(theta)) * p_perp_h, combining ac_exp + exp_g cleanly!
        grad_h_main_s = g_u * h_unit + cos_theta * p - (sin_theta * sin_theta) * s_perp * t_unit
        grad_h_main = (grad_h_main_s * inv1_g) * inv2_g
        ac_eff_exp = torch.where(g_nz, ac_exp + exp_g, torch.zeros_like(ac_exp))
        ac1 = torch.div(ac_eff_exp, 2, rounding_mode="trunc").clamp(min=-1074, max=1020)
        ac2 = (ac_eff_exp - ac1).clamp(min=-1074, max=1020)
        ac_f1 = torch.ldexp(ones_s, ac1)
        ac_f2 = torch.ldexp(ones_s, ac2)
        alpha_coeff = ac_base * p_perp_h
        alpha_nz = g_nz & (alpha_coeff != 0.0)
        alpha_term_act = torch.where(
            alpha_nz,
            (alpha_coeff * ac_f1) * ac_f2,
            torch.zeros_like(p_perp_h),
        )
        grad_h_act = grad_h_main - alpha_term_act
        grad_d_act = (grad_d_s * inv1_g) * inv2_g
        nan_t = torch.full_like(g64, float("nan"))
        grad_h = torch.where(row_nonfin, nan_t, torch.where(has_norm, grad_h_act, g64)).to(
            dtype=ctx.orig_dtype
        )
        grad_d = torch.where(
            row_nonfin, nan_t, torch.where(has_norm, grad_d_act, torch.zeros_like(g64))
        ).to(dtype=ctx.orig_dtype)
        return grad_h, grad_d


def _has_cuda_triton_csssa() -> bool:
    """Return True iff CUDA and certified Triton K2-CSSSA kernels are available."""
    if not torch.cuda.is_available():
        return False
    try:
        from mars_titan.v15.kernels.triton_v15_ssa_kernels import _HAS_TRITON

        return bool(_HAS_TRITON)
    except Exception:
        return False


class DualSSABridge(nn.Module):
    """Additive-first Dual-Axis SSA residual bridge (``T-SSA`` -> ``CS-SSA``) over ``(B, T, N, D)``.

    Connects directly to ``mars_titan.v15.kernels.ssa_temporal.TemporalSSA`` and
    ``mars_titan.v15.kernels.ssa_cross_sectional.CrossSectionalSSA`` using each kernel's own
    Single-Zero ``w_out = 0`` initialization (zero double-zero FM-5 deadlock!).
    """

    def __init__(self, config: DualSSABridgeConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.enabled = bool(config.enabled)
        self.use_temporal_ssa = bool(config.use_temporal_ssa)
        self.use_cross_sectional_ssa = bool(config.use_cross_sectional_ssa)
        self.preserve_phase_norm = bool(config.preserve_phase_norm)
        self.pairwise_so2_phase_norm = bool(config.pairwise_so2_phase_norm)
        self.use_pre_norm = bool(config.use_pre_norm)
        self.temporal_identity_policy = str(config.temporal_identity_policy)
        self.force_sparse = bool(config.force_sparse)
        self.train_force_sparse_prob = float(config.train_force_sparse_prob)
        self.use_fused_triton_tssa = config.use_fused_triton_tssa
        self._use_fused_triton_csssa_cfg: bool | None = config.use_fused_triton_csssa
        eff_csssa_init = (
            _has_cuda_triton_csssa()
            if config.use_fused_triton_csssa is None
            else bool(config.use_fused_triton_csssa)
        )
        self.use_fused_triton_csssa: bool = eff_csssa_init
        self.use_gpu_track_realign: bool = bool(config.use_gpu_track_realign)
        # Isolated deterministic step counter for train_force_sparse_prob (zero global RNG use!)
        self.register_buffer(
            "_sparse_schedule_step",
            torch.zeros((), dtype=torch.int64),
            persistent=True,
        )

        n_heads, n_kv_heads = _resolve_valid_head_counts(
            self.hidden_dim, config.n_heads, config.n_kv_heads
        )
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads

        # Per-token overflow-safe RMSNorm scales (point-wise along D -> 0 FM-8 / causal leak)
        self.t_pre_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.cs_pre_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))

        self.temporal_ssa: TemporalSSA | None = (
            TemporalSSA(
                d_model=self.hidden_dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                block_size=config.t_block_size,
                top_k_blocks=config.t_top_k_blocks,
                window_size=config.t_window_size,
                dense_threshold=config.t_dense_threshold,
                softcap=config.softcap,
                g_cmp_floor=config.t_g_cmp_floor,
                enabled=True,
                use_fused_triton=config.use_fused_triton_tssa,
            )
            if self.use_temporal_ssa
            else None
        )

        # Ensure cs_n_landmarks >= 2 and 1 <= d_idx <= hidden_dim
        cs_landmarks = max(2, int(config.cs_n_landmarks))
        cs_d_idx = max(1, min(int(config.cs_d_idx), self.hidden_dim))
        self.cross_sectional_ssa: CrossSectionalSSA | None = (
            CrossSectionalSSA(
                d_model=self.hidden_dim,
                n_heads=n_heads,
                n_landmarks=cs_landmarks,
                k_peer=max(1, int(config.cs_k_peer)),
                k_lead=max(1, int(config.cs_k_lead)),
                d_idx=cs_d_idx,
                block_size=max(2, int(config.cs_block_size)),
                dense_threshold=max(2, int(config.cs_dense_threshold)),
                softcap=config.softcap,
                g_land_floor=config.cs_g_land_floor,
                enabled=True,
                use_fused_triton_csssa=eff_csssa_init,
            )
            if self.use_cross_sectional_ssa
            else None
        )

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        step_key = prefix + "_sparse_schedule_step"
        had_step = step_key in state_dict
        if not had_step:
            with torch.no_grad():
                self._sparse_schedule_step.zero_()
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if not had_step and step_key in missing_keys:
            missing_keys.remove(step_key)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def w_out_modules(self) -> list[nn.Linear]:
        """Return the Single-Zero ``w_out`` linear layers owned by the active SSA axes."""
        mods: list[nn.Linear] = []
        if self.temporal_ssa is not None:
            mods.append(self.temporal_ssa.w_out)
        if self.cross_sectional_ssa is not None:
            mods.append(self.cross_sectional_ssa.w_out)
        return mods

    def reset_single_zero(self) -> None:
        """Reset all SSA output projections ``w_out`` to exact ``0.0`` (Single-Zero guarantee)."""
        with torch.no_grad():
            for mod in self.w_out_modules():
                nn.init.zeros_(mod.weight)

    @staticmethod
    def _lift_to_4d(x: Tensor) -> tuple[Tensor, int]:
        if x.ndim == 2:
            return x.unsqueeze(0).unsqueeze(0), 2
        if x.ndim == 3:
            return x.unsqueeze(0), 3
        if x.ndim == 4:
            return x, 4
        raise ValueError(f"Expected hidden tensor of rank 2, 3, or 4; got shape {tuple(x.shape)}")

    @staticmethod
    def _restore_rank(x_4d: Tensor, orig_ndim: int) -> Tensor:
        if orig_ndim == 2:
            return x_4d.squeeze(0).squeeze(0)
        if orig_ndim == 3:
            return x_4d.squeeze(0)
        return x_4d

    def _apply_phase_norm_preservation(self, h_base: Tensor, delta: Tensor) -> Tensor:
        """Preserve exact per-asset L2 norm geometry for F2 holonic/phase families (§18.2).

        Uses an exact overflow/underflow-safe sphere retraction in FP64 with:
        1. Two-step power-of-2 ``ldexp`` rescaling (0-ULP mantissa preservation, zero
           ``1 / subnormal`` backward overflow even at ``||h|| ~ 1e-310`` or ``1.5e308``).
        2. 106-bit Double-Double (``TwoSum``/``TwoProd``) orthogonal tangent projection + second
           DGKS pass without any blunt coordinate clamp: preserves exact ``2^-52`` tangents (e.g.
           ``h=(1,1), delta=(2**52+1, 2**52-1) -> (sqrt(2), 0)``), exact smooth analytical
           tangent gradient ``d(out)/d(delta)`` even at ``delta == h`` or ``delta == 0``, exact
           collinear invariance (``h=(1,49), delta=2**900*h -> (1,49)``), and exact extreme
           orthogonal survival (``h=(1e-300,0), delta=(1e308,1e-300)``).
        3. Cancellation-free integer-exponent factored sphere retraction preserving exact
           ``||h_out||_2 == ||h_base||_2`` even when ``||h_base||_2 > DBL_MAX`` (e.g.
           ``h=(1.5e308, 1.5e308, 0, 0), delta=(0, 0, 1.6e308, 1.6e308)``).
        """
        if not self.preserve_phase_norm:
            return h_base + delta
        # K6-F2-SO2 certified pairwise (re, im) retraction (preserve_radius=True):
        # opt-in via pairwise_so2_phase_norm=True (or exact equivalent D == 2 on FP32 CUDA),
        # leaving whole-vector D > 2 sphere retraction bit-identical to _SphereRetractFP64Fn.
        use_k6 = (
            h_base.dtype == torch.float32
            and delta.dtype == torch.float32
            and (int(h_base.shape[-1]) % 2 == 0)
            and (
                self.pairwise_so2_phase_norm
                or (int(h_base.shape[-1]) == 2 and h_base.device.type == "cuda")
            )
        )
        if use_k6:
            from mars_titan.v15.kernels.triton_v15_geometry_kernels import (
                fused_f2_so2_retract_fp32,
            )

            capturing = _is_cuda_capturing(h_base.device)
            return fused_f2_so2_retract_fp32(
                h_base,
                delta,
                preserve_radius=True,
                check_finite=not capturing,
            )
        return _SphereRetractFP64Fn.apply(h_base, delta)

    def _resolve_force_sparse(self, call_force_sparse: bool | None, force_dense: bool) -> bool:
        """Resolve effective ``force_sparse`` without touching global RNG state (``FIX-11``)."""
        if call_force_sparse is not None:
            if type(call_force_sparse) is not bool:
                raise TypeError(
                    "force_sparse must be strict bool or None, "
                    f"got {type(call_force_sparse).__name__}"
                )
            eff = call_force_sparse
        elif self.force_sparse:
            eff = True
        elif self.training and (not force_dense) and self.train_force_sparse_prob > 0.0:
            p = self.train_force_sparse_prob
            if p >= 1.0:
                eff = True
            else:
                # Deterministic low-discrepancy beat schedule (exact asymptotic rate p, zero RNG!)
                with torch.no_grad():
                    step_i = int(self._sparse_schedule_step.item())
                    self._sparse_schedule_step.add_(1)
                eff = math.floor((step_i + 1) * p) > math.floor(step_i * p)
        else:
            eff = False
        if eff and force_dense:
            raise ValueError("Cannot specify both force_sparse=True and force_dense=True")
        return eff

    def _run_temporal_ssa_aligned(
        self,
        *,
        h_t_in: Tensor,
        uid_4d: Tensor | None,
        mkt_4d: Tensor | None,
        inst_4d: Tensor | None,
        epoch_4d: Tensor | None,
        v_mask_4d: Tensor,
        dec_ts_4d: Tensor | None,
        pub_ts_4d: Tensor | None,
        force_sparse: bool,
        force_dense: bool,
        return_trace: bool,
    ) -> tuple[Tensor, TemporalSSATrace | None]:
        """Run ``TemporalSSA`` strictly per permanent entity track ``(uid, mkt, inst, epoch)``.

        Never mixes distinct assets, markets, instrument types, or relisted epochs across ``T``
        when panel columns change identity across dates.
        """
        if self.temporal_ssa is None:
            raise RuntimeError("Internal invariant violation: self.temporal_ssa is None")
        b, t, n, d = h_t_in.shape
        dev = h_t_in.device

        if t <= 1:
            x_t = h_t_in.permute(0, 2, 1, 3).contiguous().view(b * n, t, d)
            mask_t = v_mask_4d.permute(0, 2, 1).contiguous().view(b * n, t)
            dec_t = (
                dec_ts_4d.permute(0, 2, 1).contiguous().view(b * n, t)
                if dec_ts_4d is not None
                else None
            )
            avail_t = (
                pub_ts_4d.permute(0, 2, 1).contiguous().view(b * n, t)
                if pub_ts_4d is not None
                else dec_t
            )
            t_res = self.temporal_ssa(
                x_t,
                ts_avail_ns=avail_t,
                decision_ts_ns=dec_t,
                token_valid=mask_t,
                enabled=True,
                force_sparse=force_sparse,
                force_dense=force_dense,
                return_trace=return_trace,
            )
            if return_trace:
                t_out_flat, t_trace = t_res  # type: ignore[misc]
            else:
                t_out_flat = t_res  # type: ignore[assignment]
                t_trace = None
            t_delta_flat = t_out_flat - x_t
            return t_delta_flat.view(b, n, t, d).permute(0, 2, 1, 3).contiguous(), t_trace

        # T > 1: require full permanent entity identity to prevent cross-entity temporal mixing!
        if uid_4d is None or mkt_4d is None or inst_4d is None or epoch_4d is None:
            raise ValueError(
                "TemporalSSA with T > 1 requires asset_uid, market_id, and instrument_type "
                "(pass a validated TypedEraBatch or explicit tensors so column identity across "
                "time is enforced)"
            )

        if columns_have_invariant_identity(uid_4d, mkt_4d, inst_4d, epoch_4d, v_mask_4d):
            x_t = h_t_in.permute(0, 2, 1, 3).contiguous().view(b * n, t, d)
            mask_t = v_mask_4d.permute(0, 2, 1).contiguous().view(b * n, t)
            dec_t = (
                dec_ts_4d.permute(0, 2, 1).contiguous().view(b * n, t)
                if dec_ts_4d is not None
                else None
            )
            avail_t = (
                pub_ts_4d.permute(0, 2, 1).contiguous().view(b * n, t)
                if pub_ts_4d is not None
                else dec_t
            )
            t_res = self.temporal_ssa(
                x_t,
                ts_avail_ns=avail_t,
                decision_ts_ns=dec_t,
                token_valid=mask_t,
                enabled=True,
                force_sparse=force_sparse,
                force_dense=force_dense,
                return_trace=return_trace,
            )
            if return_trace:
                t_out_flat, t_trace = t_res  # type: ignore[misc]
            else:
                t_out_flat = t_res  # type: ignore[assignment]
                t_trace = None
            t_delta_flat = t_out_flat - x_t
            return t_delta_flat.view(b, n, t, d).permute(0, 2, 1, 3).contiguous(), t_trace

        if self.temporal_identity_policy == "reject":
            raise ValueError(
                "TEMPORAL TRACK IDENTITY VIOLATION: panel columns change "
                "(asset_uid, market_id, instrument_type, listing_epoch_id) across time; "
                "align panel columns or configure temporal_identity_policy='realign'"
            )

        # Canonical realignment by permanent (b_i, market_id, instrument_type, asset_uid, epoch)
        if self.use_gpu_track_realign:
            # On-device vectorized lexicographic sort with 1 compact 3-int `meta_3.tolist()` sync
            # (eliminates 5x [B,T,N] `.cpu().tolist()` syncs, triple Python loops, and H2D copies;
            # preserves exact dynamic `k_total`, duplicate-track diagnostics, and 0-ULP parity!).
            m_all = b * t * n
            if m_all == 0:
                return torch.zeros_like(h_t_in), None
            vm_f = v_mask_4d.reshape(m_all)
            b_f = (
                torch.arange(b, device=dev, dtype=torch.int64)
                .view(b, 1, 1)
                .expand(b, t, n)
                .reshape(m_all)
            )
            t_f = (
                torch.arange(t, device=dev, dtype=torch.int64)
                .view(1, t, 1)
                .expand(b, t, n)
                .reshape(m_all)
            )
            mkt_f = mkt_4d.reshape(m_all).to(dtype=torch.int64)
            inst_f = inst_4d.reshape(m_all).to(dtype=torch.int64)
            uid_f = uid_4d.reshape(m_all).to(dtype=torch.int64)
            ep_f = epoch_4d.reshape(m_all).to(dtype=torch.int64)
            inact_f = (~vm_f).to(dtype=torch.int64)

            # Stable LSD radix-order lexicographic sort by (inact, b, mkt, inst, uid, epoch, t)
            perm = torch.argsort(t_f, stable=True)
            for key_f in (ep_f, uid_f, inst_f, mkt_f, b_f, inact_f):
                perm = perm.index_select(0, torch.argsort(key_f.index_select(0, perm), stable=True))

            vm_s = vm_f.index_select(0, perm)
            b_s = b_f.index_select(0, perm)
            t_s = t_f.index_select(0, perm)
            mkt_s = mkt_f.index_select(0, perm)
            inst_s = inst_f.index_select(0, perm)
            uid_s = uid_f.index_select(0, perm)
            ep_s = ep_f.index_select(0, perm)

            is_new_t = torch.zeros((m_all,), dtype=torch.bool, device=dev)
            is_new_t[0] = vm_s[0]
            dup_mask_t: Tensor | None = None
            if m_all > 1:
                both_act = vm_s[1:] & vm_s[:-1]
                same_key = (
                    (b_s[1:] == b_s[:-1])
                    & (mkt_s[1:] == mkt_s[:-1])
                    & (inst_s[1:] == inst_s[:-1])
                    & (uid_s[1:] == uid_s[:-1])
                    & (ep_s[1:] == ep_s[:-1])
                )
                dup_mask_t = both_act & same_key & (t_s[1:] == t_s[:-1])
                is_new_t[1:] = vm_s[1:] & (~(both_act & same_key))
                has_dup_t = dup_mask_t.any().to(dtype=torch.int64)
            else:
                has_dup_t = torch.zeros((), dtype=torch.int64, device=dev)

            k_all = is_new_t.to(dtype=torch.int64).cumsum(dim=0) - 1
            meta_3 = torch.stack(
                [vm_s.to(dtype=torch.int64).sum(), is_new_t.to(dtype=torch.int64).sum(), has_dup_t]
            )
            n_active, k_total, has_dup = [int(v) for v in meta_3.tolist()]
            if has_dup != 0 and dup_mask_t is not None:
                dup_pos = int(torch.nonzero(dup_mask_t, as_tuple=False)[0].item()) + 1
                dup_key = (
                    int(b_s[dup_pos].item()),
                    int(mkt_s[dup_pos].item()),
                    int(inst_s[dup_pos].item()),
                    int(uid_s[dup_pos].item()),
                    int(ep_s[dup_pos].item()),
                )
                raise ValueError(
                    f"DUPLICATE TRACK IDENTITY {dup_key} within session "
                    f"(b={dup_key[0]}, t={int(t_s[dup_pos].item())})"
                )
            if k_total == 0 or n_active == 0:
                return torch.zeros_like(h_t_in), None

            src_idx_t = perm[:n_active]
            k_act = k_all[:n_active]
            t_act = t_s[:n_active]
            b_act = b_s[:n_active]
            dst_idx_t = k_act * t + t_act
            track_b_idx_pre: Tensor = torch.empty((k_total,), dtype=torch.int64, device=dev)
            track_b_idx_pre.scatter_(0, k_act, b_act)
        else:
            uid_list = uid_4d.detach().cpu().tolist()
            mkt_list = mkt_4d.detach().cpu().tolist()
            inst_list = inst_4d.detach().cpu().tolist()
            ep_list = epoch_4d.detach().cpu().tolist()
            vm_list = v_mask_4d.detach().cpu().tolist()

            track_keys_set: set[tuple[int, int, int, int, int]] = set()
            entries: list[tuple[tuple[int, int, int, int, int], int, int, int]] = []
            for b_i in range(b):
                for t_i in range(t):
                    session_seen: set[tuple[int, int, int, int, int]] = set()
                    for n_i in range(n):
                        if not vm_list[b_i][t_i][n_i]:
                            continue
                        key = (
                            b_i,
                            int(mkt_list[b_i][t_i][n_i]),
                            int(inst_list[b_i][t_i][n_i]),
                            int(uid_list[b_i][t_i][n_i]),
                            int(ep_list[b_i][t_i][n_i]),
                        )
                        if key in session_seen:
                            raise ValueError(
                                f"DUPLICATE TRACK IDENTITY {key} within session (b={b_i}, t={t_i})"
                            )
                        session_seen.add(key)
                        track_keys_set.add(key)
                        entries.append((key, b_i, t_i, n_i))

            sorted_keys = sorted(track_keys_set)
            k_total = len(sorted_keys)
            if k_total == 0:
                return torch.zeros_like(h_t_in), None

            key_to_k = {k: idx for idx, k in enumerate(sorted_keys)}
            src_flat_indices: list[int] = []
            dst_flat_indices: list[int] = []
            for key, b_i, t_i, n_i in entries:
                k_idx = key_to_k[key]
                src_flat_indices.append((b_i * t + t_i) * n + n_i)
                dst_flat_indices.append(k_idx * t + t_i)

            src_idx_t = torch.tensor(src_flat_indices, dtype=torch.long, device=dev)
            dst_idx_t = torch.tensor(dst_flat_indices, dtype=torch.long, device=dev)
            track_b_idx_pre = torch.tensor(
                [k[0] for k in sorted_keys], dtype=torch.long, device=dev
            )

        x_tracks_flat = h_t_in.new_zeros((k_total * t, d)).index_put(
            (dst_idx_t,),
            h_t_in.reshape(b * t * n, d).index_select(0, src_idx_t),
        )
        x_tracks = x_tracks_flat.view(k_total, t, d)

        mask_tracks_flat = torch.zeros((k_total * t,), dtype=torch.bool, device=dev)
        mask_tracks_flat[dst_idx_t] = True
        mask_tracks = mask_tracks_flat.view(k_total, t)

        dec_tracks: Tensor | None = None
        avail_tracks: Tensor | None = None
        if dec_ts_4d is not None:
            # Fill absent steps with session baseline decision timestamp (masked out by token_valid)
            session_base_dec = dec_ts_4d.amin(dim=-1)  # (B, T)
            dec_base = (
                session_base_dec.index_select(0, track_b_idx_pre).reshape(k_total * t).clone()
            )
            dec_base[dst_idx_t] = dec_ts_4d.reshape(b * t * n).index_select(0, src_idx_t)
            dec_tracks = dec_base.view(k_total, t)

        if pub_ts_4d is not None:
            if dec_tracks is not None:
                avail_base = dec_tracks.reshape(k_total * t).clone()
            else:
                session_base_pub = pub_ts_4d.amin(dim=-1)
                avail_base = (
                    session_base_pub.index_select(0, track_b_idx_pre).reshape(k_total * t).clone()
                )
            avail_base[dst_idx_t] = pub_ts_4d.reshape(b * t * n).index_select(0, src_idx_t)
            avail_tracks = avail_base.view(k_total, t)
        else:
            avail_tracks = dec_tracks

        t_res = self.temporal_ssa(
            x_tracks,
            ts_avail_ns=avail_tracks,
            decision_ts_ns=dec_tracks,
            token_valid=mask_tracks,
            enabled=True,
            force_sparse=force_sparse,
            force_dense=force_dense,
            return_trace=return_trace,
        )
        if return_trace:
            t_out_tracks, t_trace = t_res  # type: ignore[misc]
        else:
            t_out_tracks = t_res  # type: ignore[assignment]
            t_trace = None

        t_delta_tracks = t_out_tracks - x_tracks
        t_delta_flat_out = t_delta_tracks.new_zeros((b * t * n, d)).index_put(
            (src_idx_t,),
            t_delta_tracks.reshape(k_total * t, d).index_select(0, dst_idx_t),
        )
        return t_delta_flat_out.view(b, t, n, d), t_trace

    def forward(
        self,
        hidden: Tensor,
        batch: TypedEraBatch | None = None,
        *,
        asset_uid: Tensor | None = None,
        market_id: Tensor | None = None,
        instrument_type: Tensor | None = None,
        listing_epoch_id: Tensor | None = None,
        decision_ts_ns: Tensor | None = None,
        public_avail_ts_ns: Tensor | None = None,
        valid_mask: Tensor | None = None,
        sector_id: Tensor | None = None,
        liquidity_weight: Tensor | None = None,
        lead_ring: CausalLeadLagRingBuffer | None = None,
        base_session_idx: int = 0,
        enabled: bool | None = None,
        force_sparse: bool | None = None,
        force_dense: bool = False,
        return_trace: bool = False,
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, DualSSATrace]:
        """Run Dual-Axis SSA residual bridge ``h -> T-SSA -> CS-SSA``.

        Args:
            hidden: ``(B, T, N, D)``, ``(T, N, D)``, or ``(N, D)`` IEEE FP32/FP64 tensor.
            batch: Optional validated ``TypedEraBatch`` supplying ``asset_uid``, ``market_id``,
                ``instrument_type``, ``listing_epoch_id``, ``decision_ts_ns``,
                ``public_avail_ts_ns``, and ``valid_mask``.
            enabled: Optional per-call override. When ``False``, returns ``hidden`` unmodified
                with exact ``0.000e+00`` diff.
        """
        _assert_no_autocast_active("DualSSABridge.forward")
        _assert_float_ieee_tensor(hidden, "hidden")
        if type(force_dense) is not bool:
            raise TypeError(f"force_dense must be a strict bool, got {type(force_dense).__name__}")
        is_enabled = self.enabled if enabled is None else bool(enabled)
        if not is_enabled:
            h_g = attach_strict_fp32_backward_guard(hidden, "DualSSABridge.forward")
            if return_trace:
                return h_g, DualSSATrace(enabled=False)
            return h_g

        eff_force_sparse = self._resolve_force_sparse(force_sparse, force_dense)
        h_4d_raw, orig_ndim = self._lift_to_4d(hidden)
        b, t, n, d = h_4d_raw.shape
        if d != self.hidden_dim:
            raise ValueError(f"hidden dim {d} != hidden_dim ({self.hidden_dim})")

        orig_dtype = h_4d_raw.dtype
        dev = h_4d_raw.device

        # Resolve typed metadata from TypedEraBatch or explicit tensors BEFORE finiteness check
        # so FM-8 = -1 / ~valid_mask PAD NaN/Inf slots are zero-quarantined on CPU and GPU!
        uid = batch.asset_uid if (asset_uid is None and batch is not None) else asset_uid
        mkt = batch.market_id if (market_id is None and batch is not None) else market_id
        inst = (
            batch.instrument_type
            if (instrument_type is None and batch is not None)
            else instrument_type
        )
        ep = (
            batch.effective_listing_epoch_id
            if (listing_epoch_id is None and batch is not None)
            else listing_epoch_id
        )
        dec_ts = (
            batch.decision_ts_ns
            if (decision_ts_ns is None and batch is not None)
            else decision_ts_ns
        )
        pub_ts = (
            batch.public_avail_ts_ns
            if (public_avail_ts_ns is None and batch is not None)
            else public_avail_ts_ns
        )
        v_mask = batch.valid_mask if (valid_mask is None and batch is not None) else valid_mask

        dec_ts_4d: Tensor | None = (
            _broadcast_btn_tensor(
                _assert_int_tensor(dec_ts, "decision_ts_ns").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="decision_ts_ns",
                allow_time_only=True,
            )
            if dec_ts is not None
            else None
        )
        pub_ts_4d: Tensor | None = (
            _broadcast_btn_tensor(
                _assert_int_tensor(pub_ts, "public_avail_ts_ns").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="public_avail_ts_ns",
                allow_time_only=True,
            )
            if pub_ts is not None
            else None
        )

        uid_4d: Tensor | None = (
            _broadcast_btn_tensor(
                _assert_int_tensor(uid, "asset_uid").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="asset_uid",
                allow_asset_only=True,
            )
            if uid is not None
            else None
        )
        mkt_4d: Tensor | None = (
            _broadcast_btn_tensor(
                _assert_int_tensor(mkt, "market_id").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="market_id",
                allow_asset_only=True,
            )
            if mkt is not None
            else None
        )
        inst_4d: Tensor | None = (
            _broadcast_btn_tensor(
                _assert_int_tensor(inst, "instrument_type").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="instrument_type",
                allow_asset_only=True,
            )
            if inst is not None
            else None
        )

        if v_mask is None:
            v_mask_4d = (
                (uid_4d >= 0)
                if uid_4d is not None
                else torch.ones((b, t, n), dtype=torch.bool, device=dev)
            )
        else:
            v_mask_4d = _broadcast_btn_tensor(
                _assert_bool_tensor(v_mask, "valid_mask").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="valid_mask",
                allow_asset_only=True,
                allow_time_only=True,
            )

        if uid_4d is not None:
            validate_asset_uid_range(uid_4d, v_mask_4d)
        if mkt_4d is not None and inst_4d is not None:
            validate_original_market_and_instrument(mkt_4d, inst_4d, v_mask_4d)

        act_4d_d = v_mask_4d.unsqueeze(-1)
        _record_or_raise_device_flag(
            (act_4d_d & ~torch.isfinite(h_4d_raw)).any(),
            "NON-FINITE hidden tensor passed to DualSSABridge",
            out_err_flag=out_err_flag,
            bit=1,
            check_finite=check_finite,
        )
        keep_mask = (
            torch.isfinite(h_4d_raw)
            if (out_err_flag is not None or check_finite is False)
            else (act_4d_d | torch.isfinite(h_4d_raw))
        )
        h_4d = torch.where(keep_mask, h_4d_raw, torch.zeros_like(h_4d_raw))

        if self.cross_sectional_ssa is not None and n >= 1:
            if uid_4d is None or mkt_4d is None or inst_4d is None:
                raise ValueError(
                    "CrossSectionalSSA requires asset_uid, market_id, and instrument_type "
                    "(pass a validated TypedEraBatch or explicit tensors for FM-8 isolation)"
                )

        if h_4d.numel() == 0:
            param_touch = sum((p.sum() * 0.0 for p in self.parameters()), h_4d.new_zeros(()))
            h_empty = h_4d * 1.0 + param_touch.to(dtype=orig_dtype)
            out_empty = attach_strict_fp32_backward_guard(
                self._restore_rank(h_empty, orig_ndim), "DualSSABridge.forward"
            )
            if return_trace:
                return out_empty, DualSSATrace(enabled=True)
            return out_empty

        epoch_4d: Tensor | None
        if ep is not None:
            epoch_4d = _broadcast_btn_tensor(
                _assert_int_tensor(ep, "listing_epoch_id").to(device=dev),
                b=b,
                t=t,
                n=n,
                name="listing_epoch_id",
                allow_asset_only=True,
            )
        elif uid_4d is not None:
            epoch_4d = torch.where(
                v_mask_4d,
                torch.full((b, t, n), DEFAULT_LISTING_EPOCH_ID, dtype=torch.int64, device=dev),
                torch.full((b, t, n), -1, dtype=torch.int64, device=dev),
            )
        else:
            epoch_4d = None

        # Fail closed on INT64_MIN / pre-1926 sentinel clocks BEFORE computing effective
        # availability torch.maximum(pub_ts_4d, dec_ts_4d) (branchless for CUDA Graph safety, F-14).
        if dec_ts_4d is not None:
            _record_or_raise_device_flag(
                (v_mask_4d & (dec_ts_4d < EARLIEST_VALID_TS_NS)).any(),
                "INVALID DECISION TIMESTAMP: active decision_ts_ns precedes 1926-01-01Z "
                f"({EARLIEST_VALID_TS_NS}; INT64_MIN/NaT is forbidden on active rows)",
                out_err_flag=out_err_flag,
                bit=2,
                check_finite=check_finite,
            )
        if pub_ts_4d is not None:
            _record_or_raise_device_flag(
                (v_mask_4d & (pub_ts_4d < EARLIEST_VALID_TS_NS)).any(),
                "INVALID PUBLIC AVAILABILITY TIMESTAMP: active public_avail_ts_ns precedes "
                f"1926-01-01Z ({EARLIEST_VALID_TS_NS}; INT64_MIN/NaT forbidden on active rows)",
                out_err_flag=out_err_flag,
                bit=4,
                check_finite=check_finite,
            )
        # Effective hidden availability: a backbone hidden state produced at decision_ts_ns may
        # already mix peers published up to decision_ts_ns (e.g. B(dec=10, pub=0) mixing C(dec=10,
        # pub=10)). Requiring avail = max(public_avail_ts_ns, decision_ts_ns) guarantees downstream
        # T-SSA and CS-SSA NEVER leak C transitively into A(dec=0, pub=0)!
        if pub_ts_4d is not None and dec_ts_4d is not None:
            eff_avail_4d: Tensor | None = torch.maximum(pub_ts_4d, dec_ts_4d)
            unavail_query_4d = v_mask_4d & (pub_ts_4d > dec_ts_4d)
        elif dec_ts_4d is not None:
            eff_avail_4d = dec_ts_4d
            unavail_query_4d = torch.zeros_like(v_mask_4d)
        else:
            eff_avail_4d = pub_ts_4d
            unavail_query_4d = torch.zeros_like(v_mask_4d)

        # Mask unavailable rows (pub > dec) out of active SSA participation AND zero their output
        # so an unavailable hidden row NEVER leaks back through the residual h_base + delta!
        ssa_valid_4d = v_mask_4d & (~unavail_query_4d)
        ssa_valid_f = ssa_valid_4d.to(dtype=orig_dtype).unsqueeze(-1)
        h_cur = torch.where(unavail_query_4d.unsqueeze(-1), torch.zeros_like(h_4d), h_4d)
        t_trace: TemporalSSATrace | None = None
        cs_traces: list[list[CrossSectionalSSATrace]] = []

        # ------------------------------------------------------------------
        # Axis 1: Temporal Causal SSA (T-SSA) — per permanent entity track
        # ------------------------------------------------------------------
        if self.temporal_ssa is not None and t >= 1:
            # Normalize per-token along D before T-SSA so extreme 1929/2008/2020 norms stay finite
            h_t_in = (
                fp64_safe_rmsnorm(h_cur, self.t_pre_norm_weight).to(dtype=torch.float32)
                if self.use_pre_norm
                else h_cur.to(dtype=torch.float32)
            )
            t_delta_f32, t_trace = self._run_temporal_ssa_aligned(
                h_t_in=h_t_in,
                uid_4d=uid_4d,
                mkt_4d=mkt_4d,
                inst_4d=inst_4d,
                epoch_4d=epoch_4d,
                v_mask_4d=ssa_valid_4d,
                dec_ts_4d=dec_ts_4d,
                pub_ts_4d=eff_avail_4d,
                force_sparse=eff_force_sparse,
                force_dense=force_dense,
                return_trace=return_trace,
            )
            t_delta_4d = t_delta_f32.to(dtype=orig_dtype)
            h_cur = self._apply_phase_norm_preservation(h_cur, t_delta_4d * ssa_valid_f)

        # ------------------------------------------------------------------
        # Axis 2: Cross-Sectional SSA (CS-SSA) — per (b, t) with hard FM-8
        # ------------------------------------------------------------------
        if self.cross_sectional_ssa is not None and n >= 1:
            if uid_4d is None or mkt_4d is None or inst_4d is None:
                raise ValueError(
                    "CrossSectionalSSA requires asset_uid, market_id, and instrument_type "
                    "(pass a validated TypedEraBatch or explicit tensors for FM-8 isolation)"
                )

            h_cs_in = (
                fp64_safe_rmsnorm(h_cur, self.cs_pre_norm_weight).to(dtype=torch.float32)
                if self.use_pre_norm
                else h_cur.to(dtype=torch.float32)
            )

            sec_4d: Tensor | None = (
                _broadcast_btn_tensor(
                    _assert_int_tensor(sector_id, "sector_id").to(device=dev),
                    b=b,
                    t=t,
                    n=n,
                    name="sector_id",
                    allow_asset_only=True,
                )
                if sector_id is not None
                else None
            )
            liq_4d: Tensor | None = None
            if liquidity_weight is not None:
                liq_checked = _assert_float_ieee_tensor(liquidity_weight, "liquidity_weight").to(
                    device=dev
                )
                liq_4d = _broadcast_btn_tensor(
                    liq_checked,
                    b=b,
                    t=t,
                    n=n,
                    name="liquidity_weight",
                    allow_asset_only=True,
                )
                _record_or_raise_device_flag(
                    (ssa_valid_4d & ~torch.isfinite(liq_4d)).any(),
                    "NON-FINITE LIQUIDITY WEIGHT: active liquidity_weight contains NaN/Inf",
                    out_err_flag=out_err_flag,
                    bit=8,
                    check_finite=check_finite,
                )

            # Certified batched K2-CSSSA fast path: enabled by default on CUDA when Triton is
            # available (exact CPU fallback & 0-ULP parity when explicitly disabled!).
            cs_mod = self.cross_sectional_ssa
            eff_k2_csssa = (
                self.use_fused_triton_csssa
                if self._use_fused_triton_csssa_cfg is not None
                else (dev.type == "cuda" and self.use_fused_triton_csssa)
            )
            can_batch_k2 = (
                eff_k2_csssa
                and lead_ring is None
                and dec_ts_4d is None
                and eff_avail_4d is None
                and not eff_force_sparse
                and not return_trace
                and n <= cs_mod.dense_threshold
                and cs_mod.head_dim <= 256
            )
            if can_batch_k2:
                from mars_titan.v15.kernels.triton_v15_ssa_kernels import fused_fm8_csssa_fp32

                capturing = _is_cuda_capturing(dev)
                bt = b * t
                eff_mask_bt = (ssa_valid_4d & (uid_4d >= 0)).reshape(bt, n)
                x_bt = torch.where(
                    eff_mask_bt.unsqueeze(-1),
                    h_cs_in.reshape(bt, n, d),
                    torch.zeros((bt, n, d), device=dev, dtype=torch.float32),
                )
                h_cnt = cs_mod.n_heads
                dh = cs_mod.head_dim
                q_bt = cs_mod.w_q(x_bt).view(bt, n, h_cnt, dh).transpose(1, 2)
                k_bt = cs_mod.w_k(x_bt).view(bt, n, h_cnt, dh).transpose(1, 2)
                v_bt = cs_mod.w_v(x_bt).view(bt, n, h_cnt, dh).transpose(1, 2)
                fm8_bt = _canonical_nonneg_fm8_pair_ids(
                    mkt_4d.to(torch.int64), inst_4d.to(torch.int64)
                ).reshape(bt, n)
                eff_cf = ((not capturing) if check_finite is None else bool(check_finite)) and (
                    out_err_flag is None
                )
                o_bt = fused_fm8_csssa_fp32(
                    q_bt,
                    k_bt,
                    v_bt,
                    fm8_bt,
                    valid_mask=eff_mask_bt,
                    temperature=1.0,
                    softcap=cs_mod.softcap,
                    check_finite=eff_cf,
                    assume_finite_inputs=not eff_cf,
                )
                if isinstance(o_bt, tuple):
                    o_bt = o_bt[0]
                o_cat_bt = o_bt.transpose(1, 2).contiguous().view(bt, n, d)
                delta_bt = torch.where(
                    eff_mask_bt.unsqueeze(-1),
                    cs_mod.w_out(o_cat_bt),
                    torch.zeros_like(x_bt),
                )
                cs_delta_4d = delta_bt.view(b, t, n, d).to(dtype=orig_dtype)
            else:
                cs_delta_batches: list[Tensor] = []
                for b_i in range(b):
                    step_deltas: list[Tensor] = []
                    step_traces: list[CrossSectionalSSATrace] = []
                    for t_i in range(t):
                        x_slice = h_cs_in[b_i, t_i]  # (N, D)
                        dec_slice = dec_ts_4d[b_i, t_i] if dec_ts_4d is not None else None
                        avail_slice = (
                            eff_avail_4d[b_i, t_i] if eff_avail_4d is not None else dec_slice
                        )
                        sec_slice = sec_4d[b_i, t_i] if sec_4d is not None else None
                        liq_slice = liq_4d[b_i, t_i] if liq_4d is not None else None

                        cs_res = cs_mod(
                            x_slice,
                            asset_uid=uid_4d[b_i, t_i],
                            market_id=mkt_4d[b_i, t_i],
                            instrument_type=inst_4d[b_i, t_i],
                            asset_mask=ssa_valid_4d[b_i, t_i],
                            ts_avail_ns=avail_slice,
                            decision_ts_ns=dec_slice,
                            sector_id=sec_slice,
                            liquidity_weight=liq_slice,
                            lead_ring=lead_ring,
                            current_session_idx=int(base_session_idx) + t_i,
                            enabled=True,
                            force_sparse=eff_force_sparse,
                            return_trace=return_trace,
                            use_fused_triton_csssa=eff_k2_csssa,
                        )
                        if return_trace:
                            cs_out_slice, cs_tr = cs_res  # type: ignore[misc]
                            step_traces.append(cs_tr)
                        else:
                            cs_out_slice = cs_res  # type: ignore[assignment]

                        # Pure residual delta = w_out(o_cs); exact 0.0 at Single-Zero init!
                        step_deltas.append(cs_out_slice - x_slice)

                    cs_delta_batches.append(torch.stack(step_deltas, dim=0))  # (T, N, D)
                    if return_trace:
                        cs_traces.append(step_traces)

                cs_delta_4d = torch.stack(cs_delta_batches, dim=0).to(
                    dtype=orig_dtype
                )  # (B, T, N, D)
            h_cur = self._apply_phase_norm_preservation(h_cur, cs_delta_4d * ssa_valid_f)

        h_cur = torch.where(unavail_query_4d.unsqueeze(-1), torch.zeros_like(h_cur), h_cur)

        out = attach_strict_fp32_backward_guard(
            self._restore_rank(h_cur, orig_ndim), "DualSSABridge.forward"
        )
        if return_trace:
            return out, DualSSATrace(
                enabled=True,
                temporal_trace=t_trace,
                cross_sectional_traces=cs_traces,
            )
        return out


__all__ = [
    "DualSSABridge",
    "DualSSABridgeConfig",
    "DualSSATrace",
]
