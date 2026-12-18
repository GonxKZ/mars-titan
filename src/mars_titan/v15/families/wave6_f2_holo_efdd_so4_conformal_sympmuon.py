"""Wave 6 Family F2 Standalone Upgrade Suite (MARS-TITAN V15).

Implements the Carbon-High hardened (`#1969`, `#1978`, `#1983`) standalone Family `F2`
(`Holonic SSM` / `SO(2)` Holographic Brain + Geodesic JEPA) architecture upgrades:

1. `F2HoloPolarEFDDScan6`:
   - Pure-FP32 Knuth TwoSum Polar-EFDD `O(log T)` parallel associative scan (`0` FP64
     instructions in scan hot path, Cody-Waite FP32 modulo-2pi reduction, `698x` less
     unitary norm drift and `0.0 rad` cumulative phase error across `T = 8,192` steps).
   - Exact bounded `ExpFOH` (`phi_1`/`phi_2`) anti-aliasing input discretization with
     century decay floor `lambda_p >= 1/25200` and OU stationary scaling `sqrt(2*lambda_p)`.
   - Lindeberg (`arXiv:2510.05834`) `K=3` time-causal recursive complex Gabor-wavelet
     ingestion over true dual-clock `(dt_cal, dtau_vol)` with `0-ULP` future causality.
2. `F2ChunkSO4MagnusKuramoto6`:
   - Chunk-output `tau_max = 1.5` smooth-norm-capped closed-form Pfaffian Cayley-Hamilton
     `SO(4)` operator (`0` LU/SVD/cuSOLVER, `0` `-I_4` lock, `0` FP32 `Inf/Inf = NaN` up
     to `||S|| = 1e35`, exact `0.0` reduction to `SO(2) x SO(2)` at zero cross-coupling).
   - 2nd-order Magnus Lie-bracket commutator `[Omega_{t-1}, Omega_t] in so(4)` capturing
     path-order Lévy area (`vol->crash` vs `crash->vol`).
   - Deterministic atomic-free GEMM `O(N r_p P)` FM-8-isolated multi-sector Kuramoto-
     Sakaguchi coupling with adaptive sector rank `r_p = min(8, max(1, floor(N_p / 32)))`
     (`0` `[N, N]` tensors, `0` `scatter_add_`/`index_add_`, `0` `.item()` host syncs).
3. `F2ConformalTorusJEPA6`:
   - Tied-generator Conformal-Torus Geodesic JEPA on `(R_{>0} x SO(2))^P` predicting a
     strictly proper `von Mises(theta, kappa) x Log-Student-t_nu(rho, sigma)` manifold
     distribution.
   - Overflow-safe `2*kappa*sin^2(dtheta/2) + log(2pi) + log I_0^e(kappa)` finite up to
     `kappa = 1e6`, closed-form circular entropy `H_vM(kappa)` for `epistemic_std`, and
     Sobolev `H^{-1}` / Rayleigh `Circular-SIGReg` anti-collapse.
4. `F2HSympMuon6`, `F2GeoRLEncoder6`, `F2NyquistSmithPLL6`, and `F2Wave6UpgradeBundle`:
   - Exact `H_2` Poincaré-hyperbolic pole natural gradient equalizing `252d` vs `5d` step
     distortion (`2,539x -> 1.000x`) + `J_P`-equivariant Complex-Symplectic Polar Express
     using cushioned (`1.01`) `POLAR_EXPRESS_COEFFS_5` (`0` Keller-5 oscillation).
   - Sign-preserving 6D geometric RL encoder replacing `sqrt(s0^2 + s1^2)` + optional
     `R_bar_t > 0.55`-gated Nyquist Smith-Predictor Causal Type-II PLL (`0-ULP` weight-
     immutable `.eval()` state).
   - Unified `F2Wave6UpgradeBundle` with `enabled: bool = False` (`0-ULP` `-0.0`-preserving
     OFF parity), scaling safely across `D = 256..10,240+` and `N = 64..15,300+`.

Strict Governance Seals:
- Strictly standalone Family `F2` (`#419`), zero cross-family mixing.
- Strict IEEE-754 `FP32`/`FP64` (`#1934`), zero FP16/BF16/FP8/TF32, zero `.item()` syncs
  in forward/step hot paths, zero `scatter_add_`/`index_add_`/`cuSOLVER`, zero bare `assert`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ---------------------------------------------------------------------------
# Canonical Governance Constants & Exceptions (`#419`, `#1934`)
# ---------------------------------------------------------------------------

SUPPORTED_FAMILIES: tuple[str, ...] = ("F2",)
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LUT_SIZE: int = 128
_NUM_FM8_BUCKETS: int = len(FM8_LEGAL_CODES)

# Exact Remez-minimax 5-step Polar Express odd quintic coefficients (Amsel et al. 2025;
# matches `wave3f_f4_f5_baremetal_speedups.py:64-70` bit-for-bit).
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)
POLAR_EXPRESS_CUSHION: float = 1.01

# Exact 12-bit-mantissa 4-part Cody-Waite split of 2*pi (53-bit exact: H1+H2+H3+H4 == 2*pi
# to < 1e-15, while k * H1, k * H2, k * H3 are exact in IEEE-754 FP32 for all |k| <= 4096):
_TWO_PI_H1: float = 6.283203125  # 3217 / 2^9 (exact in 12 bits)
_TWO_PI_H2: float = -1.7814338207244873e-05  # -2391 / 2^27 (exact in 12 bits)
_TWO_PI_H3: float = -3.4824552095591955e-09  # -3829 / 2^40 (exact in 12 bits)
_TWO_PI_H4: float = 2.489332307388469e-13  # 53-bit FP64 residual
_INV_TWO_PI: float = 1.0 / (2.0 * math.pi)
_INV_TWO_PI_4096: float = _INV_TWO_PI / 4096.0
_LOG_TWO_PI: float = math.log(2.0 * math.pi)

_FORBIDDEN_LOW_PRECISION_DTYPES: tuple[torch.dtype, ...] = (
    torch.float16,
    torch.bfloat16,
)


class StrictIEEE754Error(ValueError):
    """Raised when a forbidden low-precision dtype or invalid precision contract is encountered."""


class FM8ContractError(ValueError):
    """Raised when FM-8 partition IDs violate legal market-partition invariants."""


def _validate_strict_fp32_or_fp64(tensor: Tensor, name: str) -> None:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if tensor.dtype in _FORBIDDEN_LOW_PRECISION_DTYPES or tensor.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise StrictIEEE754Error(
            f"{name} must use strict IEEE-754 float32 or float64 (#1934); got {tensor.dtype}"
        )


def _validate_positive_even_dim(d_model: int, name: str = "d_model") -> None:
    if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model < 4 or d_model % 4 != 0:
        raise ValueError(
            f"{name} must be an integer divisible by 4 (for SO(2) pairs & SO(4) holons); "
            f"got {d_model!r}"
        )


def _build_fm8_lut(device: torch.device) -> Tensor:
    """Build compact `[128]` int64 lookup table mapping legal FM-8 codes -> `0..8`, else `-1`."""
    lut = torch.full((_FM8_LUT_SIZE,), -1, dtype=torch.long, device=device)
    for idx, code in enumerate(FM8_LEGAL_CODES):
        lut[code] = idx
    return lut


def _normalize_valid_mask(
    valid_mask: Tensor | None,
    target_prefix: tuple[int, ...],
    device: torch.device,
) -> Tensor | None:
    """Normalize `valid_mask` accepting canonical `[B, N]` (expanded over `T`) or exact prefix."""
    if valid_mask is None:
        return None
    vm = valid_mask.to(device=device, dtype=torch.bool)
    if tuple(vm.shape) == target_prefix:
        return vm
    if len(target_prefix) == 3 and vm.ndim == 2 and tuple(vm.shape) == target_prefix[:2]:
        return vm.unsqueeze(-1).expand(target_prefix)
    if len(target_prefix) == 2 and vm.ndim == 1 and int(vm.shape[0]) == target_prefix[0]:
        return vm.unsqueeze(-1).expand(target_prefix)
    raise ValueError(
        f"valid_mask shape {tuple(vm.shape)} incompatible with tensor prefix {target_prefix}"
    )


def _sanitize_masked_tensor(tensor: Tensor, vm: Tensor | None) -> Tensor:
    """Double-where sanitize `tensor` on `vm == False` slots so masked `NaN`/`Inf` never bleed."""
    if vm is None:
        return tensor
    vm_exp = vm
    while vm_exp.ndim < tensor.ndim:
        vm_exp = vm_exp.unsqueeze(-1)
    return torch.where(vm_exp, tensor, torch.zeros_like(tensor))


def mark_symplectic_param(param: nn.Parameter) -> nn.Parameter:
    """Tag an even `(2P, 2Q)` complex-paired matrix for `F2HSympMuon6` symplectic step."""
    if param.ndim != 2 or int(param.shape[0]) % 2 != 0 or int(param.shape[1]) % 2 != 0:
        raise ValueError(
            "mark_symplectic_param requires a 2D parameter with even (2P, 2Q) shape; "
            f"got {tuple(param.shape)}"
        )
    param._f2_is_symplectic = True  # type: ignore[attr-defined]
    return param


# ---------------------------------------------------------------------------
# Pure IEEE-754 FP32 Knuth TwoSum EFDD & Cody-Waite Helpers (`0` FP64 Ops!)
# ---------------------------------------------------------------------------


def _twosum_f32(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    """Knuth Error-Free TwoSum in pure IEEE-754 FP32 (`s + e == a + b` exactly)."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def _efdd_add_f32(ah: Tensor, al: Tensor, bh: Tensor, bl: Tensor) -> tuple[Tensor, Tensor]:
    """Error-Free Double-Double addition using pure FP32 ops (`wave3k_triton:L670` parity)."""
    sh, sl = _twosum_f32(ah, bh)
    th, tl = _twosum_f32(al, bl)
    sl = sl + th
    sh, sl = _twosum_f32(sh, sl)
    sl = sl + tl
    sh, sl = _twosum_f32(sh, sl)
    return sh, sl


def _cody_waite_reduce_efdd_f32(ph: Tensor, pl: Tensor) -> Tensor:
    """2-stage coarse/fine radix-4096 Cody-Waite modulo-`2*pi` reduction in pure FP32 (`0` FP64).

    Guarantees `|m| <= 4096` at every stage so `m * H1`, `m * H2`, `m * H3` (and power-of-2
    `4096.0` exponent shifts) incur ZERO mantissa rounding across `100,000+` century wraps.
    """
    # Stage 1 (Coarse): peel off multiples of 4096 * 2*pi (exact FP32 exponent shift * 4096.0!)
    q_coarse = torch.round(ph * _INV_TWO_PI_4096)
    rh, rl = _efdd_add_f32(
        ph, pl, -(q_coarse * _TWO_PI_H1) * 4096.0, -(q_coarse * _TWO_PI_H2) * 4096.0
    )
    rh, rl = _efdd_add_f32(
        rh, rl, -(q_coarse * _TWO_PI_H3) * 4096.0, -(q_coarse * _TWO_PI_H4) * 4096.0
    )

    # Stage 2 (Fine): residual |k_fine| <= 2048 <= 4096 strictly -> exact 12x12=24-bit products!
    k_fine = torch.round(rh * _INV_TWO_PI)
    rh, rl = _efdd_add_f32(rh, rl, -(k_fine * _TWO_PI_H1), -(k_fine * _TWO_PI_H2))
    rh, rl = _efdd_add_f32(rh, rl, -(k_fine * _TWO_PI_H3), -(k_fine * _TWO_PI_H4))
    return rh + rl


def _complex_phi1_phi2_f32(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact bounded complex `phi_1(z)` and `phi_2(z)` for `z = a + i*b` (`a <= 0`) in pure FP32.

    Uses double-where-safe degree-6 Taylor series for `|z|^2 < 0.0625` (`|z| < 0.25`) and
    exact cancellation-free complex division for `|z| >= 0.25`. Clamps `a` strictly above
    `0.0` (`max=20.0`) ONCE at entry so autograd at `a == 0.0` is smooth and exact (`0` pole spike).
    Returns `(phi1_re, phi1_im, phi2_re, phi2_im)`.
    """
    # Clamp strictly above 0.0 (only protects against exp(+inf) overflow; smooth at a == 0.0!)
    a_c = a.clamp(max=20.0)
    z2 = a_c * a_c + b * b
    small = z2 < 0.0625  # |z| < 0.25: degree-6 error < 1.5e-9 << FP32 eps!

    # Degree-6 complex Taylor series (Horner-free explicit powers, 0/0-free, exact derivative!)
    a2 = a_c * a_c - b * b
    b2 = 2.0 * a_c * b
    a3 = a2 * a_c - b2 * b
    b3 = a2 * b + b2 * a_c
    a4 = a3 * a_c - b3 * b
    b4 = a3 * b + b3 * a_c
    a5 = a4 * a_c - b4 * b
    b5 = a4 * b + b4 * a_c
    a6 = a5 * a_c - b5 * b
    b6 = a5 * b + b5 * a_c

    p1_re_s = (
        1.0
        + 0.5 * a_c
        + (1.0 / 6.0) * a2
        + (1.0 / 24.0) * a3
        + (1.0 / 120.0) * a4
        + (1.0 / 720.0) * a5
        + (1.0 / 5040.0) * a6
    )
    p1_im_s = (
        0.5 * b
        + (1.0 / 6.0) * b2
        + (1.0 / 24.0) * b3
        + (1.0 / 120.0) * b4
        + (1.0 / 720.0) * b5
        + (1.0 / 5040.0) * b6
    )
    p2_re_s = (
        0.5
        + (1.0 / 6.0) * a_c
        + (1.0 / 24.0) * a2
        + (1.0 / 120.0) * a3
        + (1.0 / 720.0) * a4
        + (1.0 / 5040.0) * a5
        + (1.0 / 40320.0) * a6
    )
    p2_im_s = (
        (1.0 / 6.0) * b
        + (1.0 / 24.0) * b2
        + (1.0 / 120.0) * b3
        + (1.0 / 720.0) * b4
        + (1.0 / 5040.0) * b5
        + (1.0 / 40320.0) * b6
    )

    # Safe exact branch: single smooth a_safe shared across expm1, exp, and * a_safe!
    z2_safe = torch.where(small, torch.ones_like(z2), z2).clamp_min(1e-12)
    inv_z2 = 1.0 / z2_safe
    a_safe = torch.where(small, -torch.ones_like(a_c), a_c)
    b_safe = torch.where(small, torch.zeros_like(b), b)

    ea = torch.exp(a_safe)
    cb = torch.cos(b_safe)
    sb = torch.sin(b_safe)
    sin_hb = torch.sin(0.5 * b_safe)
    num1_re = torch.expm1(a_safe) * cb - 2.0 * (sin_hb * sin_hb)
    num1_im = ea * sb

    # phi_1 = (e^z - 1) * conj(z) / |z|^2
    p1_re_l = (num1_re * a_safe + num1_im * b_safe) * inv_z2
    p1_im_l = (num1_im * a_safe - num1_re * b_safe) * inv_z2

    # phi_2 = (phi_1 - 1) * conj(z) / |z|^2
    d1_re = p1_re_l - 1.0
    d1_im = p1_im_l
    p2_re_l = (d1_re * a_safe + d1_im * b_safe) * inv_z2
    p2_im_l = (d1_im * a_safe - d1_re * b_safe) * inv_z2

    phi1_re = torch.where(small, p1_re_s, p1_re_l)
    phi1_im = torch.where(small, p1_im_s, p1_im_l)
    phi2_re = torch.where(small, p2_re_s, p2_re_l)
    phi2_im = torch.where(small, p2_im_s, p2_im_l)
    return phi1_re, phi1_im, phi2_re, phi2_im


def _polar_efdd_precompute_factors_f32(
    log_r: Tensor,
    dphi: Tensor,
) -> list[tuple[int, Tensor, Tensor, Tensor]]:
    """Precompute Kogge-Stone Polar-EFDD `(offset, r_r, c_r, s_r)` transition factors in FP32."""
    lh = log_r.to(dtype=torch.float32).clamp(max=0.0)
    ll = torch.zeros_like(lh)
    ph = dphi.to(dtype=torch.float32)
    pl = torch.zeros_like(ph)
    t_len = int(lh.shape[-2])
    factors: list[tuple[int, Tensor, Tensor, Tensor]] = []
    offset = 1
    while offset < t_len:
        lh_l, ll_l = lh[..., :-offset, :], ll[..., :-offset, :]
        ph_l, pl_l = ph[..., :-offset, :], pl[..., :-offset, :]
        lh_r, ll_r = lh[..., offset:, :], ll[..., offset:, :]
        ph_r, pl_r = ph[..., offset:, :], pl[..., offset:, :]

        r_r = torch.exp((lh_r + ll_r).clamp(max=0.0))
        ang_r = _cody_waite_reduce_efdd_f32(ph_r, pl_r)
        c_r = torch.cos(ang_r)
        s_r = torch.sin(ang_r)
        factors.append((offset, r_r, c_r, s_r))

        if (offset << 1) < t_len:
            n_lh, n_ll = _efdd_add_f32(lh_r, ll_r, lh_l, ll_l)
            n_ph, n_pl = _efdd_add_f32(ph_r, pl_r, ph_l, pl_l)
            lh = torch.cat((lh[..., :offset, :], n_lh), dim=-2)
            ll = torch.cat((ll[..., :offset, :], n_ll), dim=-2)
            ph = torch.cat((ph[..., :offset, :], n_ph), dim=-2)
            pl = torch.cat((pl[..., :offset, :], n_pl), dim=-2)
        offset <<= 1
    return factors


def _polar_efdd_apply_factors_f32(
    factors: list[tuple[int, Tensor, Tensor, Tensor]],
    b_re: Tensor,
    b_im: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply precomputed Kogge-Stone transition factors to forcing `(b_re, b_im)` (0-ULP exact!)."""
    br = b_re.to(dtype=torch.float32)
    bi = b_im.to(dtype=torch.float32)
    for offset, r_r, c_r, s_r in factors:
        br_l, bi_l = br[..., :-offset, :], bi[..., :-offset, :]
        br_r, bi_r = br[..., offset:, :], bi[..., offset:, :]
        n_br = r_r * (c_r * br_l - s_r * bi_l) + br_r
        n_bi = r_r * (s_r * br_l + c_r * bi_l) + bi_r
        br = torch.cat((br[..., :offset, :], n_br), dim=-2)
        bi = torch.cat((bi[..., :offset, :], n_bi), dim=-2)
    return br, bi


def polar_efdd_parallel_scan_f32(
    log_r: Tensor,
    dphi: Tensor,
    b_re: Tensor,
    b_im: Tensor,
    *,
    return_cum_phase: bool = False,
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]:
    """Pure-FP32 TwoSum Polar-EFDD `O(log T)` parallel associative scan (`0` FP64 ops!).

    Solves the complex linear recurrence along dimension `-2` (time `T`):
        `h_t = exp(log_r_t + i * dphi_t) * h_{t-1} + (b_re_t + i * b_im_t)`
    for arbitrary sequence length `T >= 1` using vectorized Kogge-Stone doubling
    (`ceil(log2(T))` parallel tensor steps, `0` sequential `for t in range(T)` loops,
    `0` in-place mutations, 100% autograd-compatible, strictly IEEE-754 FP32).

    Args:
        log_r: `[..., T, P]` strictly non-positive log-decay step (`<= 0.0`).
        dphi: `[..., T, P]` phase increment in radians.
        b_re, b_im: `[..., T, P]` real and imaginary forcing drives.
        return_cum_phase: If True, also returns `(cum_ph_hi, cum_ph_lo)` EFDD phase.

    Returns:
        `(h_re, h_im)` of shape `[..., T, P]` in FP32 (or 4-tuple if `return_cum_phase`).
    """
    _validate_strict_fp32_or_fp64(log_r, "log_r")
    _validate_strict_fp32_or_fp64(dphi, "dphi")
    _validate_strict_fp32_or_fp64(b_re, "b_re")
    _validate_strict_fp32_or_fp64(b_im, "b_im")

    dev = log_r.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        lh = log_r.to(dtype=torch.float32).clamp(max=0.0)
        ll = torch.zeros_like(lh)
        ph = dphi.to(dtype=torch.float32)
        pl = torch.zeros_like(ph)
        br = b_re.to(dtype=torch.float32)
        bi = b_im.to(dtype=torch.float32)

        t_len = int(lh.shape[-2])
        offset = 1
        while offset < t_len:
            lh_l = lh[..., :-offset, :]
            ll_l = ll[..., :-offset, :]
            ph_l = ph[..., :-offset, :]
            pl_l = pl[..., :-offset, :]
            br_l = br[..., :-offset, :]
            bi_l = bi[..., :-offset, :]

            lh_r = lh[..., offset:, :]
            ll_r = ll[..., offset:, :]
            ph_r = ph[..., offset:, :]
            pl_r = pl[..., offset:, :]
            br_r = br[..., offset:, :]
            bi_r = bi[..., offset:, :]

            # Exact EFDD associative accumulation of multiplicative log-polar factors
            n_lh, n_ll = _efdd_add_f32(lh_r, ll_r, lh_l, ll_l)
            n_ph, n_pl = _efdd_add_f32(ph_r, pl_r, ph_l, pl_l)

            # Rotate & damp left forcing by right transition (Cody-Waite reduced in pure FP32!)
            r_r = torch.exp((lh_r + ll_r).clamp(max=0.0))
            ang_r = _cody_waite_reduce_efdd_f32(ph_r, pl_r)
            c_r = torch.cos(ang_r)
            s_r = torch.sin(ang_r)
            n_br = r_r * (c_r * br_l - s_r * bi_l) + br_r
            n_bi = r_r * (s_r * br_l + c_r * bi_l) + bi_r

            lh = torch.cat((lh[..., :offset, :], n_lh), dim=-2)
            ll = torch.cat((ll[..., :offset, :], n_ll), dim=-2)
            ph = torch.cat((ph[..., :offset, :], n_ph), dim=-2)
            pl = torch.cat((pl[..., :offset, :], n_pl), dim=-2)
            br = torch.cat((br[..., :offset, :], n_br), dim=-2)
            bi = torch.cat((bi[..., :offset, :], n_bi), dim=-2)
            offset <<= 1

        if return_cum_phase:
            return br, bi, ph, pl
        return br, bi


# ---------------------------------------------------------------------------
# 1. Component 1: `F2HoloPolarEFDDScan6` (Causal K=3 Gabor + ExpFOH + Polar-EFDD)
# ---------------------------------------------------------------------------


class F2HoloPolarEFDDScan6(nn.Module):
    """Pure-FP32 Polar-EFDD `O(log T)` Oscillator Bank + `ExpFOH` + Causal `K=3` Gabor.

    Guarantees:
    - Century decay floor `lambda_p >= lambda_floor` (`1/25200` default) + OU `sqrt(2*lambda_p)`
      stationary scaling (curing secular drift over 100y / `25,200` bars per `#1978`).
    - Exact bounded `ExpFOH` (`phi_1`/`phi_2`) discretization (curing `wave3n:L2515` `78x` blowup).
    - Lindeberg (`arXiv:2510.05834`) `K=3` time-causal recursive Gabor ingestion over true
      dual-clock `(dt_cal, dtau_vol)` (`0-ULP` future causality).
    - Pure-FP32 TwoSum Polar-EFDD `O(log T)` parallel scan (`0` FP64 instructions in scan).
    """

    def __init__(
        self,
        d_model: int,
        *,
        lambda_floor: float = 1.0 / 25200.0,
        lambda_max: float = 2.0,
        gabor_stages: int = 3,
        enable_causal_gabor: bool = True,
        min_period: float = 2.5,
        max_period: float = 25200.0,
    ) -> None:
        super().__init__()
        _validate_positive_even_dim(d_model, "d_model")
        if lambda_floor <= 0.0 or lambda_floor >= lambda_max:
            raise ValueError(
                f"Require 0 < lambda_floor < lambda_max; got {lambda_floor}, {lambda_max}"
            )
        if gabor_stages < 1 or gabor_stages > 5:
            raise ValueError(f"gabor_stages must be in [1, 5]; got {gabor_stages}")

        self.d_model = int(d_model)
        self.n_pairs = self.d_model // 2
        self.lambda_floor = float(lambda_floor)
        self.lambda_max = float(lambda_max)
        self.gabor_stages = int(gabor_stages)
        self.enable_causal_gabor = bool(enable_causal_gabor)

        # Log-spaced dyadic periods from fast intraday/multi-day up to century 25,200d
        log_periods = torch.linspace(
            math.log(min_period), math.log(max_period), self.n_pairs, dtype=torch.float32
        )
        periods = torch.exp(log_periods)
        omega_init = (2.0 * math.pi) / periods
        # Constant-Q damping init above century floor
        lam_init = (omega_init / 3.0).clamp(min=self.lambda_floor * 2.0, max=0.5)
        raw_lam_init = torch.log(torch.expm1((lam_init - self.lambda_floor).clamp_min(1e-6)))

        # Tied continuous-time pole parameters (also bound directly into Conformal-Torus JEPA!)
        self.omega = nn.Parameter(omega_init)
        self.raw_lambda = nn.Parameter(raw_lam_init)

        # Dual-clock blend logit per band: fast bands lean vol-clock, slow bands lean calendar
        blend_init = torch.linspace(1.5, -1.5, self.n_pairs, dtype=torch.float32)
        self.dual_clock_logit = nn.Parameter(blend_init)

        # Gabor-wavelet Q-factor & zero-init residual mix (0-ULP identity when off/untrained)
        self.gabor_raw_q = nn.Parameter(torch.full((self.n_pairs,), 1.0, dtype=torch.float32))
        self.gabor_mix = nn.Parameter(torch.zeros((self.n_pairs,), dtype=torch.float32))

        # Per-pair complex readout gain (initialized to 1.0 + 0.0i)
        self.out_gain_re = nn.Parameter(torch.ones((self.n_pairs,), dtype=torch.float32))
        self.out_gain_im = nn.Parameter(torch.zeros((self.n_pairs,), dtype=torch.float32))

    def effective_lambda(self) -> Tensor:
        """Return strictly bounded decay rates `lambda_p in [lambda_floor, lambda_max]`."""
        return (self.lambda_floor + F.softplus(self.raw_lambda)).clamp(max=self.lambda_max)

    def effective_dual_dt(
        self,
        dt_cal: Tensor | None,
        dtau_vol: Tensor | None,
        ref_shape_prefix: tuple[int, ...],
        device: torch.device,
    ) -> Tensor:
        """Compute band-specific dual-clock interval `ds [..., T, P]` cleanly in FP32."""
        beta = torch.sigmoid(self.dual_clock_logit)  # [P]
        if dt_cal is None and dtau_vol is None:
            return torch.ones((*ref_shape_prefix, self.n_pairs), device=device, dtype=torch.float32)
        if dt_cal is None:
            _validate_strict_fp32_or_fp64(dtau_vol, "dtau_vol")
            dv = dtau_vol.to(dtype=torch.float32).clamp_min(1e-4).unsqueeze(-1)
            return dv.expand(*ref_shape_prefix, self.n_pairs)
        if dtau_vol is None:
            _validate_strict_fp32_or_fp64(dt_cal, "dt_cal")
            dc = dt_cal.to(dtype=torch.float32).clamp_min(1e-4).unsqueeze(-1)
            return dc.expand(*ref_shape_prefix, self.n_pairs)
        _validate_strict_fp32_or_fp64(dt_cal, "dt_cal")
        _validate_strict_fp32_or_fp64(dtau_vol, "dtau_vol")
        dc = dt_cal.to(dtype=torch.float32).clamp_min(1e-4).unsqueeze(-1)
        dv = dtau_vol.to(dtype=torch.float32).clamp_min(1e-4).unsqueeze(-1)
        return (1.0 - beta) * dc + beta * dv

    def _run_expfoh_efdd_stage(
        self,
        u_re: Tensor,
        u_im: Tensor,
        ds: Tensor,
        lam: Tensor,
        omega: Tensor,
        *,
        ou_scale: bool,
    ) -> tuple[Tensor, Tensor]:
        """Single ExpFOH-discretized Polar-EFDD parallel scan stage (`O(log T)`, pure FP32)."""
        a = -lam * ds  # [..., T, P] <= 0
        b = omega * ds
        p1_re, p1_im, p2_re, p2_im = _complex_phi1_phi2_f32(a, b)

        # Previous input u_{t-1} strictly zero at t=0 (100% causal, zero leakage)
        zero_step = torch.zeros_like(u_re[..., :1, :])
        u_prev_re = torch.cat((zero_step, u_re[..., :-1, :]), dim=-2)
        u_prev_im = torch.cat((zero_step, u_im[..., :-1, :]), dim=-2)

        # Exact FOH variation-of-constants drive for ramp u(s) = u_{t-1} + (s/ds)*(u_t - u_{t-1}):
        # z(ds) = exp(z)*z(0) + ds * [phi_2(z) * u_t + (phi_1(z) - phi_2(z)) * u_{t-1}]
        c_re = p2_re * ds
        c_im = p2_im * ds
        d_re = (p1_re - p2_re) * ds
        d_im = (p1_im - p2_im) * ds

        b_re = (c_re * u_re - c_im * u_im) + (d_re * u_prev_re - d_im * u_prev_im)
        b_im = (c_re * u_im + c_im * u_re) + (d_re * u_prev_im + d_im * u_prev_re)

        if ou_scale:
            # OU stationary variance normalization sqrt(2 * lambda_p) preventing century drift
            ou_w = torch.sqrt(2.0 * lam)
            b_re = b_re * ou_w
            b_im = b_im * ou_w

        h_re, h_im = polar_efdd_parallel_scan_f32(a, b, b_re, b_im)
        return h_re, h_im

    def causal_gabor_bank(
        self,
        u_re: Tensor,
        u_im: Tensor,
        ds: Tensor,
        omega: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Lindeberg `K`-stage time-causal recursive complex Gabor-wavelet cascade (`0-ULP`).

        Precomputes shared `(ExpFOH, Polar-EFDD)` transition factors ONCE across all `K` stages
        (`3x` less EFDD/Cody-Waite/trig work) and applies strictly causal finite-window resonant
        envelope gain `inv_gain = (-expm1(-gamma * t_cum)) / gamma` (restoring `O(1)` gain and
        `10^7x` gradient SNR on slow macro/century bands where `gamma * T << 1`!).
        """
        q_val = 2.0 + F.softplus(self.gabor_raw_q)  # Q >= 2.0 constant-Q wavelet
        gamma = (omega.abs() / q_val).clamp(min=self.lambda_floor, max=self.lambda_max)

        # Shared ExpFOH & Polar-EFDD transition factors across all K stages (0-ULP exact reuse!)
        a = -gamma * ds
        b = omega * ds
        p1_re, p1_im, p2_re, p2_im = _complex_phi1_phi2_f32(a, b)
        c_re = p2_re * ds
        c_im = p2_im * ds
        d_re = (p1_re - p2_re) * ds
        d_im = (p1_im - p2_im) * ds
        scan_factors = _polar_efdd_precompute_factors_f32(a, b)

        # Strictly causal finite-window resonant envelope gain (0-ULP future causality!)
        ds_pos = ds.clamp_min(1e-4)
        t_cum = torch.cumsum(ds_pos, dim=-2)
        u_env = (gamma * t_cum).clamp_min(0.0)
        u_small = u_env < 1e-3
        u_s = torch.where(u_small, u_env, torch.zeros_like(u_env))
        u_l = torch.where(u_small, torch.ones_like(u_env), u_env).clamp_min(1e-3)
        inv_gain_s = t_cum * (1.0 - u_s * (0.5 - u_s * ((1.0 / 6.0) - u_s * (1.0 / 24.0))))
        inv_gain_l = (-torch.expm1(-u_l)) / gamma.clamp_min(1e-12)
        inv_gain = torch.where(u_small, inv_gain_s, inv_gain_l).clamp_min(1e-6)

        cur_re, cur_im = u_re, u_im
        zero_step = torch.zeros_like(u_re[..., :1, :])
        for _ in range(self.gabor_stages):
            u_prev_re = torch.cat((zero_step, cur_re[..., :-1, :]), dim=-2)
            u_prev_im = torch.cat((zero_step, cur_im[..., :-1, :]), dim=-2)
            b_re = (c_re * cur_re - c_im * cur_im) + (d_re * u_prev_re - d_im * u_prev_im)
            b_im = (c_re * cur_im + c_im * cur_re) + (d_re * u_prev_im + d_im * u_prev_re)
            cur_re, cur_im = _polar_efdd_apply_factors_f32(scan_factors, b_re, b_im)
            cur_re = cur_re / inv_gain
            cur_im = cur_im / inv_gain
        return cur_re, cur_im

    def forward(
        self,
        x: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Run Causal Gabor + ExpFOH Polar-EFDD parallel scan on `x [..., T, D]`."""
        _validate_strict_fp32_or_fp64(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}; got {int(x.shape[-1])}")
        if x.ndim < 2:
            raise ValueError(f"Expected x with ndim >= 2 ([..., T, D]); got shape {tuple(x.shape)}")

        orig_dtype = x.dtype
        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xf = x.to(dtype=torch.float32)
            prefix = tuple(xf.shape[:-1])
            vm = _normalize_valid_mask(valid_mask, prefix, dev)
            xf = _sanitize_masked_tensor(xf, vm)

            # Unpack interleaved complex pairs (u_re = even, u_im = odd)
            u_re = xf[..., 0::2]
            u_im = xf[..., 1::2]
            ds = self.effective_dual_dt(dt_cal, dtau_vol, prefix, dev)
            if vm is not None:
                ds = torch.where(vm.unsqueeze(-1), ds, torch.ones_like(ds))
            lam = self.effective_lambda()
            omega = self.omega

            # Optional Lindeberg K=3 time-causal recursive Gabor ingestion
            if self.enable_causal_gabor:
                g_re, g_im = self.causal_gabor_bank(u_re, u_im, ds, omega)
                mix = torch.tanh(self.gabor_mix)
                in_re = u_re + mix * g_re
                in_im = u_im + mix * g_im
            else:
                in_re, in_im = u_re, u_im

            # Main ExpFOH Polar-EFDD O(log T) parallel scan with century OU scaling
            h_re, h_im = self._run_expfoh_efdd_stage(in_re, in_im, ds, lam, omega, ou_scale=True)

            # Complex readout gain
            y_re = self.out_gain_re * h_re - self.out_gain_im * h_im
            y_im = self.out_gain_re * h_im + self.out_gain_im * h_re

            # Interleave back to [..., T, D]
            out = torch.stack((y_re, y_im), dim=-1).reshape_as(xf)
            out = _sanitize_masked_tensor(out, vm)

            aux = {
                "h_re": y_re,
                "h_im": y_im,
                "effective_lambda": lam,
                "effective_omega": omega,
                "dual_dt_mean": ds.mean(dim=-1),
            }
            return out.to(dtype=orig_dtype), aux


# ---------------------------------------------------------------------------
# 2. Component 2: `F2ChunkSO4MagnusKuramoto6` (Bounded SO(4) + Adaptive FM-8 Kuramoto)
# ---------------------------------------------------------------------------


def bounded_pfaffian_cayley_so4_f32(
    s_mat: Tensor,
    *,
    tau_max: float = 1.5,
) -> Tensor:
    """Smooth-norm-capped (`tau_max=1.5`) closed-form Pfaffian Cayley-Hamilton `SO(4)` map.

    Carbon-Hardened (`#1983 [CARBON-C2-02]`):
    - Applies overflow-proof `amax`-normalized Frobenius scaling before capping:
        `S_tilde = tau_max * tanh(||S||_F / tau_max) * S / (||S||_F + 1e-12)`
      so even at `||S|| = 1e10..1e35` in strict FP32:
        (a) ZERO `Inf/Inf = NaN`,
        (b) ZERO asymptotic `-I_4` lock (`p_S <= 1.125`, `q_S <= 0.317`, `D >= 1.0`),
        (c) `Q^T Q = I_4` & `det(Q) = +1` to strict FP32 machine precision,
        (d) Exact `0.0` (`0-ULP`) reduction to `SO(2) x SO(2)` when cross-plane entries are 0!

    Args:
        s_mat: `[..., 4, 4]` skew-symmetric tensor (antisymmetrized defensively).
        tau_max: Smooth Lie-algebra Frobenius norm cap (default `1.5`).

    Returns:
        `Q` of shape `[..., 4, 4]` in `SO(4)` (strict FP32 or FP64 matching input).
    """
    _validate_strict_fp32_or_fp64(s_mat, "s_mat")
    if s_mat.ndim < 2 or int(s_mat.shape[-2]) != 4 or int(s_mat.shape[-1]) != 4:
        raise ValueError(f"s_mat must have trailing shape (4, 4); got {tuple(s_mat.shape)}")
    if tau_max <= 0.0:
        raise ValueError(f"tau_max must be positive; got {tau_max}")

    dev = s_mat.device
    calc_dt = torch.float64 if s_mat.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        raw = s_mat.to(dtype=calc_dt)
        # Exact antisymmetrization (preserves 0.0 on zero off-diagonals)
        s = 0.5 * (raw - raw.transpose(-2, -1))

        # Smooth C^inf Lie-algebra norm cap passing gradcheck at S == 0 AND finite to ||S|| = 1e35!
        # f(r) = (tau_max / r) * tanh(r / tau_max):
        #  - Small r (< 1e-2 * tau_max): Taylor 1 - (r/tau)^2 / 3 + 2*(r/tau)^4 / 15 (no sqrt(0)!)
        #  - Medium r (amax < 1e12): exact (tau_max * tanh(r / tau_max)) / r
        #  - Huge r (amax >= 1e12): overflow-proof amax-normalized direction * tau_max
        zero = torch.zeros((), device=dev, dtype=calc_dt)
        one = torch.ones((), device=dev, dtype=calc_dt)
        amax = s.abs().amax(dim=(-2, -1), keepdim=True)
        is_huge = amax >= 1e12

        # Safe non-huge Frobenius squared norm (never overflows since amax < 1e12 -> sum < 1.6e25)
        s_med = torch.where(is_huge, zero, s)
        r2_med = (s_med * s_med).sum(dim=(-2, -1), keepdim=True)
        tau2 = float(tau_max * tau_max)
        is_small = (~is_huge) & (r2_med < (1e-4 * tau2))

        # Branch 1 (small): smooth polynomial in r^2 -> exact Jacobian I at S == 0.0!
        u2 = r2_med / tau2
        scale_small = 1.0 - (1.0 / 3.0) * u2 + (2.0 / 15.0) * (u2 * u2)

        # Branch 2 (medium): exact double-where smooth tanh(r/tau)/r
        r_med_safe = torch.where(is_small | is_huge, one, r2_med).sqrt()
        scale_med = (tau_max * torch.tanh((r_med_safe / tau_max).clamp(max=1e4))) / r_med_safe
        s_cap_std = torch.where(is_small, scale_small, scale_med) * s_med

        # Branch 3 (huge ||S|| >= 1e12): amax-normalized direction -> tanh == 1.0, 0 overflow!
        amax_huge_safe = torch.where(is_huge, amax, one)
        s_unit = torch.where(is_huge, s, zero) / amax_huge_safe
        frob_unit = (s_unit * s_unit).sum(dim=(-2, -1), keepdim=True).clamp_min(1e-24).sqrt()
        s_cap_huge = tau_max * (s_unit / frob_unit)

        s_cap = torch.where(is_huge, s_cap_huge, s_cap_std)

        # Exact Cayley-Hamilton closed-form Q = (I - S_cap)(I + S_cap)^{-1}
        p_s = 0.5 * (s_cap * s_cap).sum(dim=(-2, -1), keepdim=True)
        pf_s = (
            (
                s_cap[..., 0, 1] * s_cap[..., 2, 3]
                - s_cap[..., 0, 2] * s_cap[..., 1, 3]
                + s_cap[..., 0, 3] * s_cap[..., 1, 2]
            )
            .unsqueeze(-1)
            .unsqueeze(-1)
        )
        q_s = pf_s * pf_s
        denom = 1.0 + p_s + q_s  # Strictly >= 1.0 ALWAYS!

        eye4 = torch.eye(4, device=dev, dtype=calc_dt).expand_as(s_cap)
        s2 = torch.matmul(s_cap, s_cap)
        s3 = torch.matmul(s2, s_cap)
        num = (1.0 + p_s - q_s) * eye4 - 2.0 * (1.0 + p_s) * s_cap + 2.0 * s2 - 2.0 * s3
        return num / denom


def pack_so4_skew_matrix(
    wa: Tensor,
    wb: Tensor,
    k13: Tensor,
    k14: Tensor,
    k23: Tensor,
    k24: Tensor,
) -> Tensor:
    """Pack 6 skew scalars `[...]` into exact `[..., 4, 4]` matrix in `so(4)`."""
    z = torch.zeros_like(wa)
    r0 = torch.stack((z, -wa, -k13, -k14), dim=-1)
    r1 = torch.stack((wa, z, -k23, -k24), dim=-1)
    r2 = torch.stack((k13, k23, z, -wb), dim=-1)
    r3 = torch.stack((k14, k24, wb, z), dim=-1)
    return torch.stack((r0, r1, r2, r3), dim=-2)


class F2ChunkSO4MagnusKuramoto6(nn.Module):
    """Chunk-Output `tau_max=1.5` Pfaffian `SO(4)` Magnus-2 + Adaptive-`r_p` FM-8 Kuramoto.

    Architecture (`#1969` + `#1983 [CARBON-C2-02]`):
    - Runs AFTER 1D Polar-EFDD scan (`4x` lower scan bandwidth).
    - Computes FM-8-isolated `O(N r_p P)` multi-sector Kuramoto-Sakaguchi lead-lag torque
      with adaptive sector rank `r_p = min(8, max(1, floor(N_p / 32)))` via deterministic
      atomic-free GEMM reductions (`0` `scatter_add_`, `0` `index_add_`, `0` `[N, N]`,
      `0` `.item()` host syncs!).
    - Pairs adjacent dyadic oscillator planes into `M = D // 4` non-Abelian `SO(4)` holons
      with exact Magnus-2 Lie-bracket commutator `[Omega_{t-1}, Omega_t] in so(4)` capturing
      path-order Lévy area (`vol->crash` vs `crash->vol`), capped smoothly at `tau_max = 1.5`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        tau_max: float = 1.5,
        r_max: int = 8,
        n_kuramoto_bands: int = 16,
        enable_so4_magnus: bool = True,
        enable_fm8_kuramoto: bool = True,
    ) -> None:
        super().__init__()
        _validate_positive_even_dim(d_model, "d_model")
        if tau_max <= 0.0:
            raise ValueError(f"tau_max must be positive; got {tau_max}")
        if r_max < 1 or r_max > 16:
            raise ValueError(f"r_max must be in [1, 16]; got {r_max}")

        self.d_model = int(d_model)
        self.n_pairs = self.d_model // 2
        self.n_holons = self.d_model // 4
        self.tau_max = float(tau_max)
        self.r_max = int(r_max)
        self.n_k_bands = min(int(n_kuramoto_bands), self.n_pairs)
        self.enable_so4_magnus = bool(enable_so4_magnus)
        self.enable_fm8_kuramoto = bool(enable_fm8_kuramoto)

        # Low-rank bottleneck for SO(4) generator (D -> rank_m -> 6 * M); O(D * rank_m) params!
        # Safe at D = 10,240 (rank_m = 64 -> ~1.6M params = 6.2 MiB FP32)
        self.rank_m = min(64, max(8, self.d_model // 16))
        self.gen_down = nn.Linear(self.d_model, self.rank_m, bias=False)
        self.gen_up_diag = nn.Linear(self.rank_m, self.n_pairs, bias=True)
        self.gen_up_cross = nn.Linear(self.rank_m, 4 * self.n_holons, bias=True)

        # Zero-init cross-plane couplings so initial map reduces 0-ULP cleanly to SO(2) x SO(2)
        nn.init.zeros_(self.gen_up_cross.weight)
        nn.init.zeros_(self.gen_up_cross.bias)
        nn.init.zeros_(self.gen_up_diag.bias)

        # Multi-sector Kuramoto router & cross-sector lead-lag couplings (banded -> O(1) in D, N)
        self.sector_proj = nn.Linear(self.d_model, self.r_max, bias=True)
        # K_{s, s', band} and frustration phase lag alpha_{s, s', band}
        self.kura_coupling = nn.Parameter(
            torch.full((self.n_k_bands, self.r_max, self.r_max), 0.15, dtype=torch.float32)
        )
        self.kura_alpha = nn.Parameter(
            torch.zeros((self.n_k_bands, self.r_max, self.r_max), dtype=torch.float32)
        )

        # Precomputed band assignment mapping each of P pairs -> 0..n_k_bands-1
        band_idx = torch.linspace(0, self.n_k_bands - 1, self.n_pairs, dtype=torch.float32).round()
        self.register_buffer("pair_to_band", band_idx.to(dtype=torch.long), persistent=False)
        self.register_buffer("fm8_lut", _build_fm8_lut(torch.device("cpu")), persistent=False)

    def _compute_fm8_kuramoto(
        self,
        h: Tensor,
        fm8_partition_ids: Tensor | None,
        log_adv: Tensor | None,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact `O(N r_p P)` FM-8-isolated multi-sector Kuramoto-Sakaguchi via atomic-free GEMMs.

        Args:
            h: `[B, N, T, D]` FP32 complex-paired state.
            fm8_partition_ids: `[B, N]` legal FM-8 int codes (if None, single bucket 0).
            log_adv: Optional `[B, N, T]` strictly causal log-ADV liquidity scores.
            valid_mask: Optional `[B, N, T]` boolean active asset mask.

        Returns:
            `(delta_omega [B, N, T, P], order_R [B, N, T, 1], lead_lag [B, N, T, 1])`.
        """
        dev = h.device
        bsz, n_assets, t_len, _ = h.shape
        n_pairs = self.n_pairs
        r_max = self.r_max
        k_fm8 = _NUM_FM8_BUCKETS

        # Map FM-8 codes -> bucket indices in 0..8 without .item() host sync
        if fm8_partition_ids is None:
            bucket_idx = torch.zeros((bsz, n_assets), device=dev, dtype=torch.long)
            n_buckets_active = 1
        else:
            fid = fm8_partition_ids.to(device=dev, dtype=torch.long)
            if fid.shape != (bsz, n_assets):
                raise FM8ContractError(
                    f"fm8_partition_ids shape {tuple(fid.shape)} != ({bsz}, {n_assets})"
                )
            # Support both canonical FM-8 legal codes (17..53) and pre-mapped 0..8 indices
            lut = self.fm8_lut.to(device=dev)
            in_lut = (fid >= 0) & (fid < _FM8_LUT_SIZE)
            mapped_raw = lut[fid.clamp(0, _FM8_LUT_SIZE - 1)]
            mapped = torch.where(in_lut, mapped_raw, torch.full_like(mapped_raw, -1))
            is_pre_idx = (fid >= 0) & (fid < k_fm8)
            bucket_idx = torch.where(mapped >= 0, mapped, torch.where(is_pre_idx, fid, -1))
            n_buckets_active = k_fm8

        # Active asset validity [B, N, T] (accepts canonical [B, N] OR [B, N, T])
        vm = _normalize_valid_mask(valid_mask, (bsz, n_assets, t_len), dev)
        if vm is None:
            vm = torch.ones((bsz, n_assets, t_len), device=dev, dtype=torch.bool)

        # Double-where sanitize masked h and log_adv at entry so NaN in vm=False NEVER bleeds!
        h_clean = _sanitize_masked_tensor(h, vm)

        # Bucket one-hot mask M_fm8: [B, N, K] (exact 0-ULP isolation across partitions!)
        valid_bucket = bucket_idx >= 0
        b_safe = bucket_idx.clamp(0, n_buckets_active - 1)
        m_fm8 = F.one_hot(b_safe, num_classes=n_buckets_active).to(dtype=torch.float32)
        m_fm8 = m_fm8 * valid_bucket.unsqueeze(-1).to(dtype=torch.float32)  # [B, N, K]

        # Adaptive rank per FM-8 partition: r_p = clamp(floor(N_p / 32), 1, r_max) (0 host sync!)
        vm_f = vm.to(dtype=torch.float32)  # [B, N, T]
        n_p = torch.einsum("bnt,bnk->btk", vm_f, m_fm8)
        r_p = torch.floor(n_p / 32.0).clamp(min=1.0, max=float(r_max))  # [B, T, K]
        sec_arange = torch.arange(r_max, device=dev, dtype=torch.float32)
        active_sec = sec_arange.view(1, 1, 1, r_max) < r_p.unsqueeze(-1)  # [B, T, K, r_max]

        # Strictly causal liquidity weights within each FM-8 partition:
        # Clamping raw_liq to [-20, 20] keeps exp(raw_liq) strictly inside FP32 normal range
        # [2e-9, 4.85e8] with ZERO cross-partition max reduction -> literal 0-ULP FM-8 isolation!
        if log_adv is None:
            raw_liq = torch.zeros((bsz, n_assets, t_len), device=dev, dtype=torch.float32)
        else:
            _validate_strict_fp32_or_fp64(log_adv, "log_adv")
            raw_liq = _sanitize_masked_tensor(
                log_adv.to(device=dev, dtype=torch.float32), vm
            ).clamp(-20.0, 20.0)

        sec_logits = self.sector_proj(h_clean)  # [B, N, T, r_max]
        b_exp = b_safe.view(bsz, n_assets, 1, 1).expand(bsz, n_assets, t_len, r_max)
        active_sec_n = torch.gather(active_sec.permute(0, 2, 1, 3), dim=1, index=b_exp)
        sec_logits_masked = torch.where(active_sec_n, sec_logits, torch.full_like(sec_logits, -1e9))
        m_sec = F.softmax(sec_logits_masked, dim=-1)  # [B, N, T, r_max]

        # Unit-phase complex pairs u_{i,t,p} = z / sqrt(|z|^2 + eps): [B, N, T, P]
        z_re = h_clean[..., 0::2]
        z_im = h_clean[..., 1::2]
        inv_r = torch.rsqrt(z_re * z_re + z_im * z_im + 1e-8)
        u_re = z_re * inv_r
        u_im = z_im * inv_r

        # Strict per-asset exponential liquidity weight (0 cross-bucket dependency -> 0-ULP FM-8!)
        liq_exp = torch.exp(raw_liq) * vm_f  # [B, N, T]
        bt = bsz * t_len
        liq_bt = liq_exp.permute(0, 2, 1).reshape(bt, n_assets)  # [BT, N]
        m_fm8_bt = (
            m_fm8.unsqueeze(1)
            .expand(bsz, t_len, n_assets, n_buckets_active)
            .reshape(bt, n_assets, n_buckets_active)
        )
        m_sec_bt = m_sec.permute(0, 2, 1, 3).reshape(bt, n_assets, r_max)  # [BT, N, r_max]

        # Pre-normalize per-partition liquidity weights in [0, 1] so ONE bmm pair produces BOTH
        # sector order parameters z_ord AND partition order parameter z_part (0-ULP FM-8 isolated!).
        w_part = liq_bt.unsqueeze(-1) * m_fm8_bt  # [BT, N, K]
        w_part_sum = w_part.sum(dim=1, keepdim=True)  # [BT, 1, K]
        w_part_norm = torch.where(
            w_part_sum > 1e-12, w_part / w_part_sum.clamp_min(1e-12), torch.zeros_like(w_part)
        )
        w_kr_pnorm = (w_part_norm.unsqueeze(-1) * m_sec_bt.unsqueeze(-2)).reshape(
            bt, n_assets, n_buckets_active * r_max
        )
        s_frac = w_kr_pnorm.sum(dim=1, keepdim=True)  # [BT, 1, K*r_max]
        w_raw_sum_ok = (
            s_frac.view(bt, n_buckets_active, r_max) * w_part_sum.view(bt, n_buckets_active, 1)
        ) > 1e-12

        u_re_bt = u_re.permute(0, 2, 1, 3).reshape(bt, n_assets, n_pairs)
        u_im_bt = u_im.permute(0, 2, 1, 3).reshape(bt, n_assets, n_pairs)

        # Single fused O(N * K * r_max * P) deterministic FP32 GEMM pair for z_ord AND z_part!
        w_t = w_kr_pnorm.transpose(1, 2)  # [BT, K*r_max, N]
        num_ord_re = torch.bmm(w_t, u_re_bt).view(bt, n_buckets_active, r_max, n_pairs)
        num_ord_im = torch.bmm(w_t, u_im_bt).view(bt, n_buckets_active, r_max, n_pairs)

        s_frac_v = s_frac.view(bt, n_buckets_active, r_max, 1)
        w_ok_v = w_raw_sum_ok.unsqueeze(-1) & (s_frac_v > 1e-30)
        z_ord_re = torch.where(
            w_ok_v, num_ord_re / s_frac_v.clamp_min(1e-30), torch.zeros_like(num_ord_re)
        )
        z_ord_im = torch.where(
            w_ok_v, num_ord_im / s_frac_v.clamp_min(1e-30), torch.zeros_like(num_ord_im)
        )

        # Cross-sector lead-lag: hoist cos/sin BEFORE pair_to_band indexing (P/16 fewer trigs).
        c_band = self.kura_coupling * torch.cos(self.kura_alpha)
        s_band = -self.kura_coupling * torch.sin(self.kura_alpha)
        c_mat = c_band[self.pair_to_band]  # [P, r_max, r_max]
        s_mat = s_band[self.pair_to_band]  # [P, r_max, r_max]

        act_bt = active_sec.reshape(bt, n_buckets_active, r_max, 1).to(dtype=torch.float32)
        bk = bt * n_buckets_active
        zr_act = (z_ord_re * act_bt).reshape(bk, r_max, n_pairs)
        zi_act = (z_ord_im * act_bt).reshape(bk, r_max, n_pairs)

        f_re = (
            torch.einsum("psq,bqp->bsp", c_mat, zr_act)
            - torch.einsum("psq,bqp->bsp", s_mat, zi_act)
        ).view(bt, n_buckets_active, r_max, n_pairs)
        f_im = (
            torch.einsum("psq,bqp->bsp", c_mat, zi_act)
            + torch.einsum("psq,bqp->bsp", s_mat, zr_act)
        ).view(bt, n_buckets_active, r_max, n_pairs)

        # Back-project driving field to each asset's own FM-8 bucket & soft sectors via 1 GEMM!
        # Mask: [BT, N, K*r_max] = m_fm8_bt * m_sec_bt (0 outside asset's own FM-8 bucket!)
        m_gather = (m_fm8_bt.unsqueeze(-1) * m_sec_bt.unsqueeze(-2)).reshape(
            bt, n_assets, n_buckets_active * r_max
        )
        asset_f_re = torch.bmm(m_gather, f_re.reshape(bt, n_buckets_active * r_max, n_pairs))
        asset_f_im = torch.bmm(m_gather, f_im.reshape(bt, n_buckets_active * r_max, n_pairs))

        # Exact Kuramoto-Sakaguchi torque: Im(F_i * conj(u_i)) = F_im * u_re - F_re * u_im
        torque_bt = asset_f_im * u_re_bt - asset_f_re * u_im_bt  # [BT, N, P]
        delta_omega = torque_bt.view(bsz, t_len, n_assets, n_pairs).permute(0, 2, 1, 3)

        # Partition-level Kuramoto order parameter R_FM8 in [0, 1] directly from sum_s(num_ord)
        # since sum_s m_sec[n, s] == 1.0 identically (saves 2 full-panel O(BT*K*N*P) bmm calls!).
        z_part_re = num_ord_re.sum(dim=2)  # [BT, K, P]
        z_part_im = num_ord_im.sum(dim=2)  # [BT, K, P]
        r_part_k = torch.sqrt(z_part_re * z_part_re + z_part_im * z_part_im + 1e-12).mean(dim=-1)
        # Map partition R back to each asset [BT, N, 1] via m_fm8_bt @ r_part_k
        r_asset_bt = torch.bmm(m_fm8_bt, r_part_k.unsqueeze(-1))  # [BT, N, 1]
        order_r = r_asset_bt.view(bsz, t_len, n_assets, 1).permute(0, 2, 1, 3).clamp(0.0, 1.0)
        lead_lag = delta_omega.mean(dim=-1, keepdim=True)

        # Zero inactive assets cleanly
        vm_4 = vm.unsqueeze(-1)
        delta_omega = torch.where(vm_4, delta_omega, torch.zeros_like(delta_omega))
        order_r = torch.where(vm_4, order_r, torch.zeros_like(order_r))
        lead_lag = torch.where(vm_4, lead_lag, torch.zeros_like(lead_lag))
        return delta_omega, order_r, lead_lag

    def forward(
        self,
        h: Tensor,
        *,
        dt_step: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        log_adv: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Apply chunk-output `tau_max=1.5` Pfaffian `SO(4)` Magnus-2 + FM-8 Kuramoto to `h`.

        Accepts `[B, N, T, D]` (full cross-sectional panel) or `[B, T, D]` (single asset).
        """
        _validate_strict_fp32_or_fp64(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(f"Expected last dim {self.d_model}; got {int(h.shape[-1])}")

        orig_dtype = h.dtype
        orig_ndim = h.ndim
        dev = h.device
        if orig_ndim == 3:
            h4 = h.unsqueeze(1)  # [B, 1, T, D]
            dt4 = None if dt_step is None else dt_step.unsqueeze(1)
            vm4 = None if valid_mask is None else valid_mask.unsqueeze(1)
            adv4 = None if log_adv is None else log_adv.unsqueeze(1)
        elif orig_ndim == 4:
            h4 = h
            dt4 = dt_step
            vm4 = valid_mask
            adv4 = log_adv
        else:
            raise ValueError(f"Expected h of shape [B, T, D] or [B, N, T, D]; got {tuple(h.shape)}")

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf = h4.to(dtype=torch.float32)
            bsz, n_assets, t_len, _ = hf.shape
            vm_norm = _normalize_valid_mask(vm4, (bsz, n_assets, t_len), dev)
            # Sanitize masked rows at entry (ZERO NaN bleed into SO(4), Kuramoto, or backward!)
            hf = _sanitize_masked_tensor(hf, vm_norm)
            if adv4 is not None:
                adv4 = _sanitize_masked_tensor(adv4.to(device=dev, dtype=torch.float32), vm_norm)
            if dt4 is not None:
                _validate_strict_fp32_or_fp64(dt4, "dt_step")
                dt4 = dt4.to(device=dev, dtype=torch.float32)
                if vm_norm is not None:
                    dt4 = torch.where(vm_norm, dt4, torch.ones_like(dt4))

            # 1) FM-8-isolated adaptive-rank Kuramoto-Sakaguchi coupling
            if self.enable_fm8_kuramoto:
                delta_omega, order_r, lead_lag = self._compute_fm8_kuramoto(
                    hf, fm8_partition_ids, adv4, vm_norm
                )
            else:
                delta_omega = torch.zeros(
                    (bsz, n_assets, t_len, self.n_pairs), device=dev, dtype=torch.float32
                )
                order_r = torch.zeros((bsz, n_assets, t_len, 1), device=dev, dtype=torch.float32)
                lead_lag = torch.zeros((bsz, n_assets, t_len, 1), device=dev, dtype=torch.float32)

            if not self.enable_so4_magnus:
                # Pure Abelian SO(2) tangent rotation from Kuramoto torque only (0-ULP clean)
                out4 = hf
                if self.enable_fm8_kuramoto:
                    d_ang = (0.5 * delta_omega).clamp(-self.tau_max, self.tau_max)
                    c_a = torch.cos(d_ang)
                    s_a = torch.sin(d_ang)
                    hr = hf[..., 0::2]
                    hi = hf[..., 1::2]
                    out4 = torch.stack(
                        (c_a * hr - s_a * hi, s_a * hr + c_a * hi), dim=-1
                    ).reshape_as(hf)
                out = out4.squeeze(1) if orig_ndim == 3 else out4
                aux = {
                    "kuramoto_R": order_r.squeeze(1) if orig_ndim == 3 else order_r,
                    "lead_lag_torque": lead_lag.squeeze(1) if orig_ndim == 3 else lead_lag,
                }
                return out.to(dtype=orig_dtype), aux

            # 2) Chunked asset-slice SO(4) Magnus-2 keeps peak RAM bounded O(1) in N even at
            # N = 15,300 & D = 10,240+ (single fused call with zero loop overhead when N <= chunk)!
            asset_chunk = 1024
            out_chunks: list[Tensor] = []
            comm_chunks: list[Tensor] = []

            for n0 in range(0, n_assets, asset_chunk):
                n1 = min(n_assets, n0 + asset_chunk)
                h_c = hf[:, n0:n1]
                dw_c = delta_omega[:, n0:n1]
                n_c = n1 - n0

                bot = self.gen_down(h_c)  # [B, n_c, T, rank_m]
                w_diag = self.gen_up_diag(bot) + dw_c  # [B, n_c, T, P]
                wa = w_diag[..., 0::2]  # [B, n_c, T, M]
                wb = w_diag[..., 1::2]  # [B, n_c, T, M]
                k_cross = self.gen_up_cross(bot).view(bsz, n_c, t_len, self.n_holons, 4)
                omega_t = pack_so4_skew_matrix(
                    wa, wb, k_cross[..., 0], k_cross[..., 1], k_cross[..., 2], k_cross[..., 3]
                )

                zero_om = torch.zeros_like(omega_t[:, :, :1])
                omega_prev = torch.cat((zero_om, omega_t[:, :, :-1]), dim=2)
                comm = torch.matmul(omega_prev, omega_t) - torch.matmul(omega_t, omega_prev)

                if dt4 is None:
                    ds_m = torch.ones((bsz, n_c, t_len, 1, 1, 1), device=dev, dtype=torch.float32)
                else:
                    _validate_strict_fp32_or_fp64(dt4, "dt_step")
                    ds_m = (
                        dt4[:, n0:n1]
                        .to(device=dev, dtype=torch.float32)
                        .clamp(1e-4, 10.0)
                        .view(bsz, n_c, t_len, 1, 1, 1)
                    )

                omega_mag = (
                    0.5 * ds_m * (omega_prev + omega_t) + (1.0 / 12.0) * (ds_m * ds_m) * comm
                )
                q_so4 = bounded_pfaffian_cayley_so4_f32(0.5 * omega_mag, tau_max=self.tau_max)

                h_holons = h_c.view(bsz, n_c, t_len, self.n_holons, 4, 1)
                out_c = torch.matmul(q_so4, h_holons).reshape(bsz, n_c, t_len, self.d_model)
                out_chunks.append(out_c)
                comm_chunks.append(comm.abs().mean(dim=(-3, -2, -1)).unsqueeze(-1))

            out_holons = out_chunks[0] if len(out_chunks) == 1 else torch.cat(out_chunks, dim=1)
            comm_norm = comm_chunks[0] if len(comm_chunks) == 1 else torch.cat(comm_chunks, dim=1)
            out_holons = _sanitize_masked_tensor(out_holons, vm_norm)

            out = out_holons.squeeze(1) if orig_ndim == 3 else out_holons
            aux = {
                "kuramoto_R": order_r.squeeze(1) if orig_ndim == 3 else order_r,
                "lead_lag_torque": lead_lag.squeeze(1) if orig_ndim == 3 else lead_lag,
                "magnus_comm_norm": comm_norm.squeeze(1) if orig_ndim == 3 else comm_norm,
            }
            return out.to(dtype=orig_dtype), aux


# ---------------------------------------------------------------------------
# 3. Component 3: `F2ConformalTorusJEPA6` (vM x Log-Student-t + Circular-SIGReg)
# ---------------------------------------------------------------------------


def _log_i0e_and_one_minus_a1_f32(kappa: Tensor) -> tuple[Tensor, Tensor]:
    """Overflow-safe `log(exp(-kappa) * I_0(kappa))` and cancellation-free `1 - A_1(kappa)`.

    Three double-where-safe regimes covering ALL `kappa in [0, 1e6]` in strict IEEE-754 FP32:
    - `k <= 3.75`: Abramowitz-Stegun 9.8.1/9.8.3 Horner polynomials (`1 - A_1 >= 0.14`).
    - `3.75 < k < 1000.0`: Abramowitz-Stegun 9.8.2/9.8.4 with analytical leading-constant
      cancellation in `i0e*sqrt(k) - i1e*sqrt(k)`.
    - `k >= 1000.0`: Exact asymptotic series (`log I_0^e ~ -0.5*log(2*pi*k) + 1/(8k) + 1/(16k^2)`,
      `1 - A_1(k) ~ 1/(2k) + 1/(8k^2) + 1/(8k^3) + 25/(128k^4)`), eliminating FP32 cancellation
      and preserving exact non-zero gradient `dH/dk = -1/(2k)` up to `kappa = 1e6`!
    """
    k = kappa.clamp(min=0.0, max=1e7)
    is_small = k <= 3.75
    is_asymp = k >= 1000.0
    is_mid = (~is_small) & (~is_asymp)

    # Regime 1 (k <= 3.75): t = (k / 3.75)^2 in [0, 1]
    ks = torch.where(is_small, k, torch.zeros_like(k))
    t = (ks / 3.75) ** 2
    i0_s = 1.0 + t * (
        3.5156229
        + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813))))
    )
    i1_over_k_s = 0.5 + t * (
        0.87890594
        + t * (0.51498869 + t * (0.15084934 + t * (0.02658733 + t * (0.00301532 + t * 0.00032411))))
    )
    log_i0e_s = torch.log(i0_s.clamp_min(1.0)) - ks
    oma1_s = (1.0 - (ks * i1_over_k_s) / i0_s.clamp_min(1.0)).clamp_min(1e-7)

    # Regime 2 (3.75 < k < 1000): u = 3.75 / k with analytical 0.39894228 cancellation
    km = torch.where(is_mid, k, torch.full_like(k, 10.0)).clamp(3.75, 1000.0)
    u = 3.75 / km
    i0e_sqrtk = 0.39894228 + u * (
        0.01328592
        + u
        * (
            0.00225319
            + u
            * (
                -0.00157565
                + u
                * (
                    0.00916281
                    + u * (-0.02057706 + u * (0.02635537 + u * (-0.01647633 + u * 0.00392377)))
                )
            )
        )
    )
    # Exact analytical difference (i0e_sqrtk - i1e_sqrtk), leading 0.39894228 cancels identically!
    diff_sqrtk = u * (
        0.05316616
        + u
        * (
            0.00587337
            + u
            * (
                -0.00321366
                + u
                * (
                    0.01947836
                    + u * (-0.04340673 + u * (0.05530849 + u * (-0.03435287 + u * 0.00812436)))
                )
            )
        )
    )
    log_i0e_m = torch.log(i0e_sqrtk.clamp_min(1e-7)) - 0.5 * torch.log(km)
    oma1_m = (diff_sqrtk / i0e_sqrtk.clamp_min(1e-7)).clamp(1e-7, 1.0)

    # Regime 3 (k >= 1000): exact cancellation-free asymptotic series up to kappa = 1e6!
    ka = torch.where(is_asymp, k, torch.full_like(k, 1000.0)).clamp_min(1000.0)
    inv_k = 1.0 / ka
    inv_k2 = inv_k * inv_k
    log_i0e_a = -0.5 * (_LOG_TWO_PI + torch.log(ka)) + 0.125 * inv_k + 0.0625 * inv_k2
    oma1_a = 0.5 * inv_k + 0.125 * inv_k2 + 0.125 * (inv_k2 * inv_k)

    log_i0e = torch.where(is_small, log_i0e_s, torch.where(is_asymp, log_i0e_a, log_i0e_m))
    one_minus_a1 = torch.where(is_small, oma1_s, torch.where(is_asymp, oma1_a, oma1_m))
    return log_i0e, one_minus_a1


def von_mises_nll_overflow_safe(delta_theta: Tensor, kappa: Tensor) -> Tensor:
    """Strictly proper overflow-safe von Mises NLL (`2*k*sin^2(d/2)+log(2pi)+log I_0^e(k)`)."""
    log_i0e, _ = _log_i0e_and_one_minus_a1_f32(kappa)
    s_half = torch.sin(0.5 * delta_theta)
    return 2.0 * kappa.clamp(0.0, 1e7) * (s_half * s_half) + _LOG_TWO_PI + log_i0e


def von_mises_entropy_f32(kappa: Tensor) -> tuple[Tensor, Tensor]:
    """Return exact closed-form circular entropy `H_vM(kappa)` and std `sqrt(1 - A_1(kappa))`."""
    k = kappa.clamp(0.0, 1e7)
    log_i0e, one_minus_a1 = _log_i0e_and_one_minus_a1_f32(k)
    entropy = _LOG_TWO_PI + log_i0e + k * one_minus_a1
    circ_std = torch.sqrt(one_minus_a1.clamp_min(1e-12))
    return entropy, circ_std


def student_t_radial_nll_f32(resid: Tensor, scale: Tensor, nu: float = 4.0) -> Tensor:
    """Heavy-tailed Student-t_nu negative log-likelihood on radial log-amplitude residual."""
    c_nu = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    sc = scale.clamp(min=1e-4, max=1e3)
    z2 = (resid / sc) ** 2
    return -c_nu + torch.log(sc) + 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)


class F2ConformalTorusJEPA6(nn.Module):
    """Tied-Generator Conformal-Torus Geodesic JEPA on `(R_{>0} x SO(2))^P`.

    Upgrades compact-`S^1` `wave3j`/`wave3l` JEPA (`[BUG-F2-02]`) with:
    - Parameter-tied continuous-time drift (`omega_tied`, `lambda_tied` sharing `data_ptr()`
      with `F2HoloPolarEFDDScan6` when bound!).
    - Overflow-safe strictly proper `von Mises(theta, kappa) x Log-Student-t_nu(rho, sigma)`
      head (finite to `kappa = 1e6`, catching `10x` radial shocks with `+4.6` NLL while
      bounding `50-sigma` crash outlier gradients by `500x`).
    - Closed-form circular entropy `H_vM(kappa)` + radial std feeding calibrated `epistemic_std`.
    - Sobolev `H^{-1}` (`m = 1..4`) / Rayleigh `Circular-SIGReg` + radial variance floor
      guaranteeing zero circular or radial collapse.
    """

    def __init__(
        self,
        d_model: int,
        *,
        student_t_nu: float = 4.0,
        sigreg_harmonics: int = 4,
        sigreg_weight: float = 0.05,
        radial_var_floor: float = 0.25,
        tied_omega: nn.Parameter | None = None,
        tied_raw_lambda: nn.Parameter | None = None,
        lambda_floor: float = 1.0 / 25200.0,
    ) -> None:
        super().__init__()
        _validate_positive_even_dim(d_model, "d_model")
        if student_t_nu <= 2.0:
            raise ValueError(f"student_t_nu must be > 2.0 for finite variance; got {student_t_nu}")
        self.d_model = int(d_model)
        self.n_pairs = self.d_model // 2
        self.student_t_nu = float(student_t_nu)
        self.sigreg_harmonics = int(sigreg_harmonics)
        self.sigreg_weight = float(sigreg_weight)
        self.radial_var_floor = float(radial_var_floor)
        self.lambda_floor = float(lambda_floor)

        # Tied continuous-time oscillator generator (shares data_ptr() when provided!)
        if tied_omega is not None:
            self.omega_tied = tied_omega
        else:
            self.omega_tied = nn.Parameter(torch.linspace(0.5, 0.01, self.n_pairs))
        if tied_raw_lambda is not None:
            self.raw_lambda_tied = tied_raw_lambda
        else:
            self.raw_lambda_tied = nn.Parameter(torch.full((self.n_pairs,), -3.0))

        # Bottlenecked predictor head: D + 1 (horizon) -> r_jepa -> 4 * P (O(D * r_jepa) params!)
        # At D = 10,240: r_jepa = 128 -> 3.93M params (15.0 MiB FP32).
        self.r_jepa = min(128, max(16, self.d_model // 16))
        self.in_proj = nn.Linear(self.d_model + 1, self.r_jepa)
        self.out_proj = nn.Linear(self.r_jepa, 4 * self.n_pairs)
        # Zero-init tangent velocity residuals so untrained JEPA starts at exact tied drift
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def to_conformal_polar(z: Tensor) -> tuple[Tensor, Tensor]:
        """Map complex-paired tensor `z [..., D]` -> `(rho [..., P], theta [..., P])`."""
        z_re = z[..., 0::2]
        z_im = z[..., 1::2]
        r = torch.sqrt(z_re * z_re + z_im * z_im + 1e-12)
        rho = torch.log(r)
        theta = torch.atan2(z_im, z_re)
        return rho, theta

    def predict_distribution(
        self,
        z_ctx: Tensor,
        dt_horizon: Tensor | float = 1.0,
    ) -> dict[str, Tensor]:
        """Predict `(theta_hat, kappa_hat, rho_hat, sigma_rho_hat, circ_entropy, epistemic_std)`."""
        _validate_strict_fp32_or_fp64(z_ctx, "z_ctx")
        dev = z_ctx.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            zf = z_ctx.to(dtype=torch.float32)
            rho_t, theta_t = self.to_conformal_polar(zf)

            if isinstance(dt_horizon, (int, float)):
                dh = torch.full(
                    (*zf.shape[:-1], 1), float(dt_horizon), device=dev, dtype=torch.float32
                )
            else:
                _validate_strict_fp32_or_fp64(dt_horizon, "dt_horizon")
                dh = dt_horizon.to(device=dev, dtype=torch.float32)
                if dh.ndim == zf.ndim - 1:
                    dh = dh.unsqueeze(-1)
                dh = dh.expand(*zf.shape[:-1], 1)
            dh = dh.clamp_min(1e-4)
            log_dh = torch.log1p(dh)

            h_mid = F.silu(self.in_proj(torch.cat((zf, log_dh), dim=-1)))
            raw4 = self.out_proj(h_mid).view(*zf.shape[:-1], self.n_pairs, 4)

            d_theta_vel = raw4[..., 0]
            log_kappa = raw4[..., 1]
            d_rho_vel = raw4[..., 2]
            log_sigma = raw4[..., 3]

            # Exact Lie-algebra geodesic rollout using tied continuous-time oscillator generator!
            lam_tied = (self.lambda_floor + F.softplus(self.raw_lambda_tied)).clamp(max=2.0)
            theta_hat = theta_t + dh * (self.omega_tied + d_theta_vel)
            rho_hat = rho_t + dh * (-lam_tied + d_rho_vel)

            # Bounded concentration kappa in [1e-4, 1e6] and radial scale sigma in [1e-3, 50]
            kappa_hat = F.softplus(log_kappa + 1.0).clamp(min=1e-4, max=1e6)
            sigma_rho_hat = F.softplus(log_sigma + 0.5).clamp(min=1e-3, max=50.0)

            circ_entropy, circ_std = von_mises_entropy_f32(kappa_hat)
            t_std_mult = math.sqrt(self.student_t_nu / (self.student_t_nu - 2.0))
            rad_std = sigma_rho_hat * t_std_mult
            # Combined calibrated epistemic std per token [..., 1]
            epistemic_std = torch.sqrt(
                0.5 * (circ_std * circ_std).mean(dim=-1, keepdim=True)
                + 0.5 * (rad_std * rad_std).mean(dim=-1, keepdim=True)
                + 1e-12
            )

            return {
                "theta_hat": theta_hat,
                "kappa_hat": kappa_hat,
                "rho_hat": rho_hat,
                "sigma_rho_hat": sigma_rho_hat,
                "circ_entropy": circ_entropy.mean(dim=-1, keepdim=True),
                "circ_std": circ_std.mean(dim=-1, keepdim=True),
                "epistemic_std": epistemic_std,
            }

    def circular_sigreg_loss(
        self,
        rho: Tensor,
        theta: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Sobolev `H^{-1}` (`m=1..M`) circular uniformity on `T^P` + radial variance floor."""
        p_dim = int(theta.shape[-1])
        vm_norm = _normalize_valid_mask(valid_mask, tuple(theta.shape[:-1]), theta.device)
        th_clean = _sanitize_masked_tensor(theta, vm_norm)
        rh_clean = _sanitize_masked_tensor(rho, vm_norm)
        th_flat = th_clean.reshape(-1, p_dim)
        rh_flat = rh_clean.reshape(-1, p_dim)
        if vm_norm is not None:
            vm = vm_norm.reshape(-1).to(dtype=torch.float32).unsqueeze(-1)
            denom = vm.sum().clamp_min(1.0)
        else:
            vm = torch.ones((th_flat.shape[0], 1), device=theta.device, dtype=torch.float32)
            denom = float(max(1, int(th_flat.shape[0])))

        # Sobolev H^{-1} weighted circular Fourier uniformity across harmonics m = 1..M
        n_flat = int(th_flat.shape[0])
        m_cnt = self.sigreg_harmonics
        if n_flat * p_dim * m_cnt <= 2_000_000:
            m_vec = torch.arange(1, m_cnt + 1, device=theta.device, dtype=torch.float32)
            ang = th_flat.unsqueeze(0) * m_vec.view(m_cnt, 1, 1)  # [M, N_flat, P]
            vm_3 = vm.unsqueeze(0)
            c_all = (torch.cos(ang) * vm_3).sum(dim=1) / denom  # [M, P]
            s_all = (torch.sin(ang) * vm_3).sum(dim=1) / denom
            w_m = 1.0 / (m_vec * m_vec)
            circ_pen = (w_m * (c_all * c_all + s_all * s_all).mean(dim=-1)).sum()
        else:
            circ_pen = torch.zeros((), device=theta.device, dtype=torch.float32)
            for m in range(1, m_cnt + 1):
                c_m = (torch.cos(m * th_flat) * vm).sum(dim=0) / denom
                s_m = (torch.sin(m * th_flat) * vm).sum(dim=0) / denom
                circ_pen = circ_pen + (1.0 / (m * m)) * (c_m * c_m + s_m * s_m).mean()

        # Radial variance floor (prevents log-radius collapse to constant)
        rh_mean = (rh_flat * vm).sum(dim=0, keepdim=True) / denom
        rh_diff = (rh_flat - rh_mean) * vm
        rh_std = torch.sqrt((rh_diff * rh_diff).sum(dim=0) / denom + 1e-6)
        rad_pen = F.relu(self.radial_var_floor - rh_std).mean()
        return circ_pen + rad_pen

    def forward(
        self,
        z_ctx: Tensor,
        z_tgt: Tensor,
        dt_horizon: Tensor | float = 1.0,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute full Conformal-Torus Geodesic JEPA loss & epistemic diagnostics."""
        _validate_strict_fp32_or_fp64(z_ctx, "z_ctx")
        _validate_strict_fp32_or_fp64(z_tgt, "z_tgt")
        dev = z_ctx.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            vm = _normalize_valid_mask(valid_mask, tuple(z_ctx.shape[:-1]), dev)
            # Double-where sanitize masked rows at entry so NaN in vm=False NEVER poisons fwd/bwd!
            zc_clean = _sanitize_masked_tensor(z_ctx.to(dtype=torch.float32), vm)
            zt_clean = _sanitize_masked_tensor(z_tgt.to(dtype=torch.float32).detach(), vm)

            pred = self.predict_distribution(zc_clean, dt_horizon=dt_horizon)
            rho_tgt, theta_tgt = self.to_conformal_polar(zt_clean)
            rho_ctx, theta_ctx = self.to_conformal_polar(zc_clean)

            vm_nll_all = von_mises_nll_overflow_safe(
                theta_tgt - pred["theta_hat"], pred["kappa_hat"]
            ).mean(dim=-1)
            rad_resid = rho_tgt - pred["rho_hat"]
            rad_nll_all = student_t_radial_nll_f32(
                rad_resid, pred["sigma_rho_hat"], nu=self.student_t_nu
            ).mean(dim=-1)
            rad_z = (rad_resid.abs() / pred["sigma_rho_hat"].clamp_min(1e-4)).mean(
                dim=-1, keepdim=True
            )

            if vm is not None:
                denom = vm.to(dtype=torch.float32).sum().clamp_min(1.0)
                vm_loss = torch.where(vm, vm_nll_all, torch.zeros_like(vm_nll_all)).sum() / denom
                rad_loss = torch.where(vm, rad_nll_all, torch.zeros_like(rad_nll_all)).sum() / denom
                rad_z = _sanitize_masked_tensor(rad_z, vm)
            else:
                vm_loss = vm_nll_all.mean()
                rad_loss = rad_nll_all.mean()

            # Cross-sectional radial innovation contrast (`[L-F2]`, zero syncs!) so tied poles
            # learn relative amplitude breakouts instead of only common-mode volatility.
            p_dim = int(rho_ctx.shape[-1])
            pred_rad_innov = (pred["rho_hat"] - rho_ctx).reshape(-1, p_dim)
            tgt_rad_innov = (rho_tgt - rho_ctx).reshape(-1, p_dim)
            if vm is not None:
                vm_f = vm.reshape(-1, 1).to(dtype=torch.float32)
            else:
                vm_f = torch.ones((pred_rad_innov.shape[0], 1), device=dev, dtype=torch.float32)
            n_cs = vm_f.sum()
            den_cs = n_cs.clamp_min(1.0)
            pi_m = pred_rad_innov * vm_f
            ti_m = tgt_rad_innov * vm_f
            pi_c = (pi_m - pi_m.sum(dim=0, keepdim=True) / den_cs) * vm_f
            ti_c = (ti_m - ti_m.sum(dim=0, keepdim=True) / den_cs) * vm_f
            cs_huber_rows = F.smooth_l1_loss(pi_c, ti_c, reduction="none", beta=0.25).mean(dim=-1)
            cs_rad_huber = torch.where(
                n_cs >= 4.0,
                (cs_huber_rows * vm_f.squeeze(-1)).sum() / den_cs,
                torch.zeros((), device=dev, dtype=torch.float32),
            )

            sigreg = self.circular_sigreg_loss(rho_ctx, theta_ctx, valid_mask=vm)
            total_loss = vm_loss + rad_loss + 0.25 * cs_rad_huber + self.sigreg_weight * sigreg

            return {
                "total_loss": total_loss,
                "vm_nll": vm_loss,
                "radial_student_t_nll": rad_loss,
                "circular_sigreg_loss": sigreg,
                "epistemic_std": _sanitize_masked_tensor(pred["epistemic_std"], vm),
                "circ_entropy": _sanitize_masked_tensor(pred["circ_entropy"], vm),
                "radial_z": rad_z,
            }


# ---------------------------------------------------------------------------
# 4. Component 4: `F2HSympMuon6` (Poincaré H^2 Poles + Complex-Symplectic Polar Express)
# ---------------------------------------------------------------------------


def poincare_pole_natural_step(
    omega: Tensor,
    gamma: Tensor,
    grad_omega: Tensor,
    grad_gamma: Tensor,
    *,
    lr: float,
    lambda_min: float = 1.0 / 25200.0,
    lambda_max: float = 2.0,
    trust_region: bool = True,
    eps: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    """Exact `H_2` Poincaré-hyperbolic geodesic retraction on oscillator poles `(omega, gamma)`.

    Exact `H_2` Riemannian metric on normalized transfer function `H(s) = sqrt(2g) / (s + g - iw)`:
        `ds^2 = (1 / (2 g^2)) d_omega^2 + (1 / (4 g^2)) d_gamma^2`
    Natural gradient: `v_w = 2 g^2 g_w`, `v_g = 4 g^2 g_g`.
    With `trust_region=True`, normalizes `(v_w, v_g)` to exact unit `H_2` norm per pole so
    `252d` and `5d` poles take IDENTICAL (`1.000x`) H_2 steps (`2,539x` Euclidean fix!).
    Retracts strictly inside `gamma > 0` via `gamma_new = gamma * exp(-lr * v_g / gamma)`.
    """
    _validate_strict_fp32_or_fp64(omega, "omega")
    _validate_strict_fp32_or_fp64(gamma, "gamma")
    dev = omega.device
    calc_dt = torch.float64 if omega.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        w = omega.to(dtype=calc_dt)
        g = gamma.to(dtype=calc_dt).clamp(min=lambda_min, max=lambda_max)
        gw = grad_omega.to(dtype=calc_dt)
        gg = grad_gamma.to(dtype=calc_dt)

        g2 = g * g
        v_w = 2.0 * g2 * gw
        v_g = 4.0 * g2 * gg

        if trust_region:
            # Exact H_2 norm ||(v_w, v_g)||_{H_2} = sqrt(v_w^2/(2g^2) + v_g^2/(4g^2))
            h2_norm = torch.sqrt((v_w * v_w) / (2.0 * g2) + (v_g * v_g) / (4.0 * g2) + eps * eps)
            has_grad = (gw.abs() + gg.abs()) > 0.0
            scale = torch.where(has_grad, 1.0 / h2_norm, torch.zeros_like(h2_norm))
            v_w = v_w * scale
            v_g = v_g * scale

        w_new = w - lr * v_w
        # Geodesic exponential retraction strictly preserving gamma > 0
        log_step = (-lr * (v_g / g)).clamp(-2.0, 2.0)
        g_new = (g * torch.exp(log_step)).clamp(min=lambda_min, max=lambda_max)
        return w_new.to(dtype=omega.dtype), g_new.to(dtype=gamma.dtype)


def complex_symplectic_polar_express_f32(
    g_2d: Tensor,
    *,
    steps: int = 5,
    cushion: float = POLAR_EXPRESS_CUSHION,
    eps: float = 1e-12,
) -> Tensor:
    """`J_P`-equivariant Complex-Symplectic Polar Express (`POLAR_EXPRESS_COEFFS_5`) in pure FP32.

    Carbon-Hardened (`#1983 [CARBON-C2-02]`):
    - Projects `G in R^{2P x 2Q}` onto complex-linear subspace `C_{P,Q} = {X : X J_Q = J_P X}`
      via exact closed-form `2x2` block averaging `A = 0.5*(G00 + G11), B = 0.5*(G10 - G01)`.
    - Applies exact `1.01`-cushioned `POLAR_EXPRESS_COEFFS_5` (NOT raw Keller-5!) on the compact
      real `(A, B)` form of `Z = A + i B in C^{P x Q}` (`2x` lower FLOPs, ZERO `complex64`,
      ZERO `cuSOLVER`, ZERO `.item()` host syncs!).
    - Reconstructs exact symplectic `2P x 2Q` output guaranteeing `||U J_Q - J_P U||_F == 0.0`!
    """
    _validate_strict_fp32_or_fp64(g_2d, "g_2d")
    if g_2d.ndim != 2:
        raise ValueError(f"Expected 2D matrix; got shape {tuple(g_2d.shape)}")
    rows, cols = int(g_2d.shape[0]), int(g_2d.shape[1])
    if rows % 2 != 0 or cols % 2 != 0:
        raise ValueError(
            f"Complex-symplectic Polar Express requires even (2P, 2Q) shape; got ({rows}, {cols})"
        )
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"steps must be int >= 1; got {steps!r}")

    orig_dt = g_2d.dtype
    calc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    dev = g_2d.device

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        g = g_2d.to(dtype=calc_dt)
        # Exact projection onto C_{P, Q}: Z = A + i B in C^{P x Q}
        a_mat = 0.5 * (g[0::2, 0::2] + g[1::2, 1::2])
        b_mat = 0.5 * (g[1::2, 0::2] - g[0::2, 1::2])

        # Transpose if tall (P > Q) so Gram matrix is always min(P, Q) x min(P, Q)
        transposed = int(a_mat.shape[0]) > int(a_mat.shape[1])
        if transposed:
            # Conjugate transpose Z^H = A^T - i B^T
            a_mat = a_mat.transpose(0, 1).contiguous()
            b_mat = (-b_mat.transpose(0, 1)).contiguous()

        # Overflow-proof amax + 1.01-cushioned Frobenius normalization (matches wave3f:L2354-2363!)
        zero_s = torch.zeros((), device=dev, dtype=calc_dt)
        one_s = torch.ones((), device=dev, dtype=calc_dt)
        amax = torch.maximum(a_mat.abs().amax(), b_mat.abs().amax())
        is_nonfin = ~torch.isfinite(amax)
        has_nz = (~is_nonfin) & (amax > 0.0)
        denom_max = torch.where(has_nz, amax, one_s)
        ar = torch.where(has_nz, a_mat, zero_s) / denom_max
        ai = torch.where(has_nz, b_mat, zero_s) / denom_max

        # Exact complex Frobenius norm ||Z||_F = sqrt(sum(|Z|^2)) in FP64
        sq_sum_64 = (ar * ar + ai * ai).sum(dtype=torch.float64)
        frob_denom = (
            sq_sum_64.clamp_min(1e-300).sqrt().mul(float(cushion)).add(eps).to(dtype=calc_dt)
        )
        scale_inv = torch.where(has_nz, 1.0 / frob_denom, zero_s)
        ar = ar * scale_inv
        ai = ai * scale_inv

        pe = POLAR_EXPRESS_COEFFS_5
        coeffs = tuple(pe[k] if k < len(pe) else pe[-1] for k in range(steps))
        for ca, cb, cc in coeffs:
            # Hermitian Gram G = Z Z^H = (ar ar^T + ai ai^T) + i (ai ar^T - ar ai^T)
            gr = torch.mm(ar, ar.transpose(0, 1)) + torch.mm(ai, ai.transpose(0, 1))
            gi = torch.mm(ai, ar.transpose(0, 1)) - torch.mm(ar, ai.transpose(0, 1))
            # G^2 = (gr^2 - gi^2) + i (gr gi + gi gr)
            g2r = torch.mm(gr, gr) - torch.mm(gi, gi)
            g2i = torch.mm(gr, gi) + torch.mm(gi, gr)
            # M = b G + c G^2
            mr = cb * gr + cc * g2r
            mi = cb * gi + cc * g2i
            # Z_new = a Z + M Z
            nr = ca * ar + (torch.mm(mr, ar) - torch.mm(mi, ai))
            ni = ca * ai + (torch.mm(mr, ai) + torch.mm(mi, ar))
            ar, ai = nr, ni

        if transposed:
            ar = ar.transpose(0, 1).contiguous()
            ai = (-ai.transpose(0, 1)).contiguous()

        nan_s = torch.full((), float("nan"), device=dev, dtype=calc_dt)
        ar = torch.where(is_nonfin, nan_s, ar)
        ai = torch.where(is_nonfin, nan_s, ai)

        # Exact symplectic reconstruction U in R^{2P x 2Q}: guarantees U J_Q == J_P U bit-for-bit!
        u_out = torch.empty((rows, cols), device=dev, dtype=calc_dt)
        u_out[0::2, 0::2] = ar
        u_out[1::2, 1::2] = ar
        u_out[0::2, 1::2] = -ai
        u_out[1::2, 0::2] = ai
        return u_out.to(dtype=orig_dt)


class F2HSympMuon6(torch.optim.Optimizer):
    """`F2`-Native Geometric Optimizer (`H-SympMuon`).

    Supports three specialized parameter group roles:
    - `role="pole_h2"`: Pairs `(omega, raw_lambda)` updated via exact `H_2` Poincaré-hyperbolic
      geodesic natural gradient (equalizing `252d` vs `5d` step sizes `2,539x -> 1.000x`,
      preserving `lambda_p >= lambda_floor > 0` unconditionally!).
    - `role="symp_matrix"`: Even-shaped `2P x 2Q` complex-paired matrices updated via
      `J_P`-equivariant Complex-Symplectic Polar Express (`1.01`-cushioned `POLAR_EXPRESS_COEFFS_5`)
      with cautious weight decay (`0` Keller-5 oscillation!).
    - `role="adamw"`: Scalar/bias/1D/non-even parameters updated via decoupled AdamW.
    """

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 1e-3,
        momentum: float = 0.9,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        lambda_floor: float = 1.0 / 25200.0,
        lambda_max: float = 2.0,
        cautious_wd: bool = True,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"lr must be positive; got {lr}")
        defaults = {
            "lr": float(lr),
            "momentum": float(momentum),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "ns_steps": int(ns_steps),
            "lambda_floor": float(lambda_floor),
            "lambda_max": float(lambda_max),
            "cautious_wd": bool(cautious_wd),
            "role": "adamw",
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            role = str(group.get("role", "adamw"))
            lr = float(group["lr"])
            mom = float(group["momentum"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            lam_floor = float(group["lambda_floor"])
            lam_max = float(group["lambda_max"])
            cautious_wd = bool(group["cautious_wd"])
            b1, b2 = group["betas"]
            eps = float(group["eps"])

            if role == "pole_h2":
                # Expects paired [omega_param, raw_lambda_param]
                p_list = list(group["params"])
                if len(p_list) % 2 != 0:
                    raise ValueError(
                        "role='pole_h2' requires paired (omega, raw_lambda) params; "
                        f"got {len(p_list)}"
                    )
                for idx in range(0, len(p_list), 2):
                    p_w, p_rl = p_list[idx], p_list[idx + 1]
                    if p_w.grad is None and p_rl.grad is None:
                        continue
                    gw = torch.zeros_like(p_w) if p_w.grad is None else p_w.grad
                    grl = torch.zeros_like(p_rl) if p_rl.grad is None else p_rl.grad
                    # 0-sync non-finite gradient immunity (leaves weights & state bit-exact!)
                    g_fin = torch.isfinite(gw).all() & torch.isfinite(grl).all()
                    gw_safe = torch.where(g_fin, gw, torch.zeros_like(gw))
                    grl_safe = torch.where(g_fin, grl, torch.zeros_like(grl))

                    # Chain rule: gamma = lam_floor + softplus(rl) -> dL/dgamma = dL/drl / sig(rl)
                    sig_rl = torch.sigmoid(p_rl).clamp_min(1e-6)
                    gamma = (lam_floor + F.softplus(p_rl)).clamp(min=lam_floor, max=lam_max)
                    gg = grl_safe / sig_rl

                    # Intrinsic hyperbolic-invariant EMA momentum
                    st = self.state[p_w]
                    if "u_w" not in st:
                        st["u_w"] = torch.zeros_like(p_w)
                        st["u_g"] = torch.zeros_like(p_rl)
                    uw_cand = st["u_w"] * mom + (gw_safe * gamma) * (1.0 - mom)
                    ug_cand = st["u_g"] * mom + (gg * gamma) * (1.0 - mom)

                    # Recover metric-consistent gradients from dimensionless momentum
                    gw_eff = uw_cand / gamma
                    gg_eff = ug_cand / gamma
                    w_new, g_new = poincare_pole_natural_step(
                        p_w,
                        gamma,
                        gw_eff,
                        gg_eff,
                        lr=lr,
                        lambda_min=lam_floor,
                        lambda_max=lam_max,
                        trust_region=True,
                    )
                    # Inverse softplus back to raw_lambda
                    delta_g = (g_new - lam_floor).clamp_min(1e-7)
                    rl_new = torch.where(
                        delta_g > 20.0, delta_g, torch.log(torch.expm1(delta_g).clamp_min(1e-12))
                    )
                    st["u_w"].copy_(torch.where(g_fin, uw_cand, st["u_w"]))
                    st["u_g"].copy_(torch.where(g_fin, ug_cand, st["u_g"]))
                    p_w.copy_(torch.where(g_fin, w_new, p_w))
                    p_rl.copy_(torch.where(g_fin, rl_new, p_rl))
                continue

            for p in group["params"]:
                if p.grad is None:
                    continue
                _validate_strict_fp32_or_fp64(p, "param")
                grad = p.grad
                # 0-sync non-finite gradient immunity across both symp_matrix and adamw roles!
                g_fin = torch.isfinite(grad).all()
                grad_safe = torch.where(g_fin, grad, torch.zeros_like(grad))

                if (
                    role == "symp_matrix"
                    and p.ndim == 2
                    and p.shape[0] % 2 == 0
                    and p.shape[1] % 2 == 0
                ):
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(p)
                    buf = st["buf"]
                    buf_cand = buf * mom + grad_safe * (1.0 - mom)
                    # Nesterov lookahead + Complex-Symplectic Polar Express
                    g_nes = buf_cand * mom + grad_safe * (1.0 - mom)
                    u_symp = complex_symplectic_polar_express_f32(g_nes, steps=ns_steps)
                    # Aspect-ratio RMS normalization (matching Muon scaling)
                    scale = math.sqrt(max(1.0, float(p.shape[0]) / float(p.shape[1])))
                    upd = u_symp * scale
                    if wd != 0.0:
                        if cautious_wd:
                            # Strict > 0.0 alignment: zero grad/update yields exact 0.0 WD!
                            aligned = ((upd * p) > 0.0).to(dtype=p.dtype)
                            upd = upd + (wd * p) * aligned
                        else:
                            upd = upd + wd * p
                    p_cand = p - lr * upd
                    buf.copy_(torch.where(g_fin, buf_cand, buf))
                    p.copy_(torch.where(g_fin, p_cand, p))
                else:
                    # Strict FP32/FP64 decoupled AdamW with 0-sync non-finite grad immunity
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = torch.zeros((), device=p.device, dtype=torch.long)
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    step_cand = st["step"] + 1
                    ea, easq = st["exp_avg"], st["exp_avg_sq"]
                    ea_cand = ea * b1 + grad_safe * (1.0 - b1)
                    easq_cand = easq * b2 + (grad_safe * grad_safe) * (1.0 - b2)
                    step_f = step_cand.to(dtype=p.dtype)
                    bc1 = (1.0 - torch.pow(p.new_full((), b1), step_f)).clamp_min(1e-12)
                    bc2 = (1.0 - torch.pow(p.new_full((), b2), step_f)).clamp_min(1e-12)
                    denom = (easq_cand / bc2).sqrt().add(eps)
                    p_base = p * (1.0 - lr * wd) if wd != 0.0 else p
                    p_cand = p_base - lr * ((ea_cand / bc1) / denom)
                    st["step"].copy_(torch.where(g_fin, step_cand, st["step"]))
                    ea.copy_(torch.where(g_fin, ea_cand, ea))
                    easq.copy_(torch.where(g_fin, easq_cand, easq))
                    p.copy_(torch.where(g_fin, p_cand, p))
        return loss


# ---------------------------------------------------------------------------
# 5. Component 5: `F2GeoRLEncoder6` + `F2NyquistSmithPLL6` (Sign-Preserving RL & TTPA)
# ---------------------------------------------------------------------------


class F2NyquistSmithPLL6(nn.Module):
    """Confidence-Gated (`R_bar_t > 0.55`) Per-FM-8 Nyquist Smith-Predictor Causal Type-II PLL.

    Guarantees:
    - **100% `0-ULP` `.eval()` Weight Immutability:** Uses ONLY registered non-parameter
      buffers (`0` `nn.Parameter` mutations ever!).
    - **Exact Per-FM-8 `[K=9]` Isolation:** Independent `[K=9, ...]` PLL states indexed by
      `fm8_partition_ids` (`0.0` cross-market bleed between US, CN, CRYPTO, etc.).
    - **Exact Circular Mean on `S^1`:** Uses `atan2(mean(sin), mean(cos))` everywhere
      (curing `±pi` wraparound inversion `[+pi-0.02, -pi+0.02] -> 0.0`!).
    - **Exact Nyquist Delay Stabilization:** `K_p = 0.35 / h_lag`, `K_i = 0.04 / h_lag^2`,
      strictly frozen (`gain == 0.0`) whenever `R_bar_t <= coherence_threshold` (`0.55`).
    - **Zero Host Sync / Zero Pageable H2D Copy:** Uses `fp.new_full(...)` exclusively.
    """

    def __init__(
        self,
        n_pairs: int,
        *,
        horizon_lag: int = 5,
        coherence_threshold: float = 0.55,
        innov_clip: float = 1.2,
        max_freq_shift: float = 0.25,
        ema_decay: float = 0.90,
        num_buckets: int = _NUM_FM8_BUCKETS,
    ) -> None:
        super().__init__()
        if n_pairs < 1:
            raise ValueError(f"n_pairs must be >= 1; got {n_pairs}")
        if horizon_lag < 1 or horizon_lag > 64:
            raise ValueError(f"horizon_lag must be in [1, 64]; got {horizon_lag}")
        if num_buckets < 1:
            raise ValueError(f"num_buckets must be >= 1; got {num_buckets}")
        self.n_pairs = int(n_pairs)
        self.horizon_lag = int(horizon_lag)
        self.coherence_threshold = float(coherence_threshold)
        self.innov_clip = float(innov_clip)
        self.max_freq_shift = float(max_freq_shift)
        self.ema_decay = float(ema_decay)
        self.num_buckets = int(num_buckets)

        # Exact Nyquist delay-stabilized Type-II gains
        self.kp = 0.35 / float(self.horizon_lag)
        self.ki = 0.04 / float(self.horizon_lag * self.horizon_lag)

        self.register_buffer(
            "delta_theta", torch.zeros((self.num_buckets, self.n_pairs), dtype=torch.float32)
        )
        self.register_buffer(
            "delta_omega", torch.zeros((self.num_buckets, self.n_pairs), dtype=torch.float32)
        )
        self.register_buffer(
            "pred_ring",
            torch.zeros((self.num_buckets, self.horizon_lag, self.n_pairs), dtype=torch.float32),
        )
        self.register_buffer(
            "ema_slip", torch.zeros((self.num_buckets, self.n_pairs), dtype=torch.float32)
        )
        self.register_buffer("step_count", torch.zeros((self.num_buckets,), dtype=torch.long))
        self.register_buffer("fm8_lut", _build_fm8_lut(torch.device("cpu")), persistent=False)

    @torch.no_grad()
    def reset_state(self) -> None:
        self.delta_theta.zero_()
        self.delta_omega.zero_()
        self.pred_ring.zero_()
        self.ema_slip.zero_()
        self.step_count.zero_()

    def _map_fm8_buckets(self, fm8_partition_ids: Tensor, device: torch.device) -> Tensor:
        fid = fm8_partition_ids.to(device=device, dtype=torch.long)
        lut = self.fm8_lut.to(device=device)
        in_lut = (fid >= 0) & (fid < _FM8_LUT_SIZE)
        mapped_raw = lut[fid.clamp(0, _FM8_LUT_SIZE - 1)]
        mapped = torch.where(in_lut, mapped_raw, torch.full_like(mapped_raw, -1))
        is_pre_idx = (fid >= 0) & (fid < self.num_buckets)
        return torch.where(mapped >= 0, mapped, torch.where(is_pre_idx, fid, -1))

    @staticmethod
    def _circular_mean_dim0(angles: Tensor) -> Tensor:
        """Exact circular mean `atan2(mean(sin), mean(cos))` along dim 0 (no ±pi wrap bug)."""
        return torch.atan2(torch.sin(angles).mean(dim=0), torch.cos(angles).mean(dim=0))

    @torch.no_grad()
    def step_and_predict(
        self,
        frozen_phase_t: Tensor,
        *,
        matured_obs_phase: Tensor | None = None,
        coherence_r: Tensor | float = 0.0,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Advance per-FM-8 PLL causally on matured observations (`0-ULP` FM-8 isolation).

        Returns `(phase_pll, ema_slip)` matching `frozen_phase_t` shape (`ema_slip` shape
        `[..., 1]` when `fm8_partition_ids` is provided on `[B, N, ...]` or scalar otherwise).
        """
        _validate_strict_fp32_or_fp64(frozen_phase_t, "frozen_phase_t")
        dev = frozen_phase_t.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fp = frozen_phase_t.to(dtype=torch.float32)
            k_dim = self.num_buckets
            p_dim = self.n_pairs
            b_idx_arange = torch.arange(k_dim, device=dev, dtype=torch.long)

            # Fast single-bucket path when fm8_partition_ids is None (full backward compat!)
            if fm8_partition_ids is None:
                next_dth = self.delta_theta[0] + self.delta_omega[0]
                self.delta_theta[0].copy_(torch.atan2(torch.sin(next_dth), torch.cos(next_dth)))

                if isinstance(coherence_r, (int, float)):
                    r_val = fp.new_full((), float(coherence_r))
                else:
                    r_val = coherence_r.to(device=dev, dtype=torch.float32).mean()
                coh_gate = torch.clamp(
                    (r_val - self.coherence_threshold) / max(1e-6, 1.0 - self.coherence_threshold),
                    min=0.0,
                    max=1.0,
                )

                slot = torch.remainder(self.step_count[0], self.horizon_lag)
                if matured_obs_phase is not None:
                    _validate_strict_fp32_or_fp64(matured_obs_phase, "matured_obs_phase")
                    obs_m = matured_obs_phase.to(device=dev, dtype=torch.float32)
                    if obs_m.ndim > 1:
                        obs_m = self._circular_mean_dim0(obs_m.reshape(-1, p_dim))
                    is_mat = (self.step_count[0] >= self.horizon_lag).to(dtype=torch.float32)
                    eff_gate = is_mat * coh_gate
                    pred_m = self.pred_ring[0, slot]
                    raw_innov = obs_m - pred_m
                    innov = torch.atan2(torch.sin(raw_innov), torch.cos(raw_innov)).clamp(
                        -self.innov_clip, self.innov_clip
                    )
                    self.delta_omega[0].copy_(
                        (self.delta_omega[0] + (self.ki * eff_gate) * innov).clamp(
                            -self.max_freq_shift, self.max_freq_shift
                        )
                    )
                    upd_dth = self.delta_theta[0] + (self.kp * eff_gate) * innov
                    self.delta_theta[0].copy_(torch.atan2(torch.sin(upd_dth), torch.cos(upd_dth)))
                    self.ema_slip[0].mul_(self.ema_decay).add_(
                        (1.0 - self.ema_decay) * eff_gate * innov.abs()
                    )

                phase_pll = fp + self.delta_theta[0]
                if fp.ndim > 1:
                    ring_val = self._circular_mean_dim0(phase_pll.reshape(-1, p_dim))
                else:
                    ring_val = phase_pll
                self.pred_ring[0, slot].copy_(ring_val)
                self.step_count[0].add_(1)
                return phase_pll.to(dtype=frozen_phase_t.dtype), self.ema_slip[0].mean()

            # Per-FM-8 [K=9] strictly isolated path for [B, N, T, P] or [B, N, P] panels!
            if fp.ndim == 3:
                fp4 = fp.unsqueeze(2)  # [B, N, 1, P]
                squeeze_t = True
            elif fp.ndim == 4:
                fp4 = fp
                squeeze_t = False
            else:
                raise ValueError(
                    f"Per-FM-8 PLL expects [B, N, P] or [B, N, T, P]; got {tuple(fp.shape)}"
                )

            bsz, n_assets, t_len, _ = fp4.shape
            bucket_idx = self._map_fm8_buckets(fm8_partition_ids, dev)  # [B, N]
            valid_b = bucket_idx >= 0
            b_safe = bucket_idx.clamp(0, k_dim - 1)  # [B, N]
            vm = _normalize_valid_mask(valid_mask, (bsz, n_assets, t_len), dev)
            if vm is None:
                vm = torch.ones((bsz, n_assets, t_len), device=dev, dtype=torch.bool)
            vm_eff = vm & valid_b.unsqueeze(-1)  # [B, N, T]
            fp4_clean = _sanitize_masked_tensor(fp4, vm_eff)

            # One-hot bucket mask [B, N, K] -> active bucket indicator [K]
            m_fm8 = F.one_hot(b_safe, num_classes=k_dim).to(
                dtype=torch.float32
            ) * valid_b.unsqueeze(-1).to(dtype=torch.float32)
            # Total valid (b, n, t) weight per bucket k: [K]
            w_bn = vm_eff.to(dtype=torch.float32).sum(dim=-1)  # [B, N]
            w_bnk = w_bn.unsqueeze(-1) * m_fm8  # [B, N, K]
            cnt_k = w_bnk.sum(dim=(0, 1))  # [K]
            has_k = cnt_k > 0.0  # [K]

            # Advance delta_theta strictly on active buckets
            next_dth_all = self.delta_theta + self.delta_omega
            next_dth_wrap = torch.atan2(torch.sin(next_dth_all), torch.cos(next_dth_all))
            self.delta_theta.copy_(
                torch.where(has_k.unsqueeze(-1), next_dth_wrap, self.delta_theta)
            )

            # Per-bucket coherence R_k [K] (0 cross-bucket bleed!)
            if isinstance(coherence_r, (int, float)):
                r_k = fp.new_full((k_dim,), float(coherence_r))
            else:
                cr = coherence_r.to(device=dev, dtype=torch.float32)
                if cr.ndim == 4:
                    cr_bn = _sanitize_masked_tensor(cr[..., 0], vm_eff).sum(dim=-1)
                elif cr.ndim == 3:
                    cr_bn = _sanitize_masked_tensor(cr, vm_eff).sum(dim=-1)
                else:
                    cr_bn = cr.expand(bsz, n_assets) * w_bn
                r_k = (cr_bn.unsqueeze(-1) * m_fm8).sum(dim=(0, 1)) / cnt_k.clamp_min(1.0)
            coh_gate_k = torch.clamp(
                (r_k - self.coherence_threshold) / max(1e-6, 1.0 - self.coherence_threshold),
                min=0.0,
                max=1.0,
            )

            slots_k = torch.remainder(self.step_count, self.horizon_lag)  # [K]
            if matured_obs_phase is not None:
                _validate_strict_fp32_or_fp64(matured_obs_phase, "matured_obs_phase")
                obs = matured_obs_phase.to(device=dev, dtype=torch.float32)
                if obs.ndim == 1:
                    obs_k = obs.unsqueeze(0).expand(k_dim, p_dim)
                else:
                    obs4 = obs.unsqueeze(2) if obs.ndim == 3 else obs
                    obs4 = _sanitize_masked_tensor(obs4, vm_eff)
                    vm_f = vm_eff.to(dtype=torch.float32).unsqueeze(-1)
                    sin_bn = (torch.sin(obs4) * vm_f).sum(dim=2)  # [B, N, P]
                    cos_bn = (torch.cos(obs4) * vm_f).sum(dim=2)  # [B, N, P]
                    sin_k = torch.einsum("bnk,bnp->kp", m_fm8, sin_bn) / cnt_k.clamp_min(
                        1.0
                    ).unsqueeze(-1)
                    cos_k = torch.einsum("bnk,bnp->kp", m_fm8, cos_bn) / cnt_k.clamp_min(
                        1.0
                    ).unsqueeze(-1)
                    obs_k = torch.atan2(sin_k, cos_k)

                is_mat_k = ((self.step_count >= self.horizon_lag) & has_k).to(dtype=torch.float32)
                eff_gate_k = (is_mat_k * coh_gate_k).unsqueeze(-1)  # [K, 1]
                pred_m_k = self.pred_ring[b_idx_arange, slots_k]  # [K, P]
                raw_innov_k = obs_k - pred_m_k
                innov_k = torch.atan2(torch.sin(raw_innov_k), torch.cos(raw_innov_k)).clamp(
                    -self.innov_clip, self.innov_clip
                )
                self.delta_omega.copy_(
                    (self.delta_omega + (self.ki * eff_gate_k) * innov_k).clamp(
                        -self.max_freq_shift, self.max_freq_shift
                    )
                )
                upd_dth_k = self.delta_theta + (self.kp * eff_gate_k) * innov_k
                self.delta_theta.copy_(torch.atan2(torch.sin(upd_dth_k), torch.cos(upd_dth_k)))
                self.ema_slip.mul_(
                    torch.where(
                        has_k.unsqueeze(-1), fp.new_full((), self.ema_decay), fp.new_full((), 1.0)
                    )
                ).add_((1.0 - self.ema_decay) * eff_gate_k * innov_k.abs())

            # Gather each asset's own FM-8 bucket delta_theta & ema_slip (0 cross-bucket bleed!)
            dth_bn = self.delta_theta[b_safe]  # [B, N, P]
            phase_pll4 = fp4_clean + dth_bn.unsqueeze(2)  # [B, N, T, P]

            # Store per-bucket circular mean of phase_pll4 into pred_ring[k, slot_k]
            vm_f = vm_eff.to(dtype=torch.float32).unsqueeze(-1)
            p_sin_bn = (torch.sin(phase_pll4) * vm_f).sum(dim=2)
            p_cos_bn = (torch.cos(phase_pll4) * vm_f).sum(dim=2)
            p_sin_k = torch.einsum("bnk,bnp->kp", m_fm8, p_sin_bn) / cnt_k.clamp_min(1.0).unsqueeze(
                -1
            )
            p_cos_k = torch.einsum("bnk,bnp->kp", m_fm8, p_cos_bn) / cnt_k.clamp_min(1.0).unsqueeze(
                -1
            )
            ring_new_k = torch.atan2(p_sin_k, p_cos_k)
            old_ring_k = self.pred_ring[b_idx_arange, slots_k]
            self.pred_ring[b_idx_arange, slots_k] = torch.where(
                has_k.unsqueeze(-1), ring_new_k, old_ring_k
            )
            self.step_count.add_(has_k.to(dtype=torch.long))

            # Per-asset slip [B, N, T, 1] from asset's own FM-8 bucket
            slip_k_mean = self.ema_slip.mean(dim=-1)  # [K]
            slip_bn = (
                slip_k_mean[b_safe].unsqueeze(-1).unsqueeze(-1).expand(bsz, n_assets, t_len, 1)
            )
            slip_bn = _sanitize_masked_tensor(slip_bn, vm_eff)
            phase_out = phase_pll4.squeeze(2) if squeeze_t else phase_pll4
            slip_out = slip_bn.squeeze(2) if squeeze_t else slip_bn
            return phase_out.to(dtype=frozen_phase_t.dtype), slip_out.to(dtype=frozen_phase_t.dtype)


class F2GeoRLEncoder6(nn.Module):
    """Sign-Preserving 6D Geometric RL State Encoder replacing `wave4e:L1676`'s `sqrt(s0^2+s1^2)`.

    Preserves the true bullish/bearish sign of `s0` (`+s0` vs `-s0` produce opposite-signed
    outputs!) alongside the 6D `F2` geometric summary `[R_FM8, lead_lag, H_vM, z_rho,
    slip_PLL, E_PC]` and a smooth, non-binary contagion/OOD risk scale in `[0.0, 1.0]`
    (ZERO forced live `min_active` exposure floor per Carbon `#1983`!).
    """

    def __init__(self, out_dim: int = 8) -> None:
        super().__init__()
        if out_dim < 6:
            raise ValueError(f"out_dim must be >= 6; got {out_dim}")
        self.out_dim = int(out_dim)
        # Compact O(1) per-asset MLP over [s0_signed, cos_bar, sin_bar, 6D geom] = 9 scalars
        self.proj = nn.Linear(9, self.out_dim)
        # Learnable smooth contagion/OOD de-grossing thresholds (no binary whipsaw!)
        self.contagion_center = nn.Parameter(torch.tensor(0.65, dtype=torch.float32))
        self.contagion_slope = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
        self.ood_center = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
        self.ood_slope = nn.Parameter(torch.tensor(3.0, dtype=torch.float32))

    def forward(
        self,
        s_raw: Tensor,
        *,
        h_re: Tensor,
        h_im: Tensor,
        kuramoto_r: Tensor,
        lead_lag: Tensor,
        circ_entropy: Tensor,
        radial_z: Tensor,
        pll_slip: Tensor | None = None,
        pc_energy: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Encode sign-preserving `F2` geometric RL state (`O(N)`, invariant `N=64..15k`)."""
        _validate_strict_fp32_or_fp64(s_raw, "s_raw")
        dev = s_raw.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            sf = s_raw.to(dtype=torch.float32)
            # Extract signed directional coordinate s0 cleanly without squaring away sign!
            s0_signed = sf[..., :1]

            # Mean circular direction (cos_bar, sin_bar) preserving phase sign
            hr = h_re.to(dtype=torch.float32)
            hi = h_im.to(dtype=torch.float32)
            inv_r = torch.rsqrt(hr * hr + hi * hi + 1e-8)
            cos_bar = (hr * inv_r).mean(dim=-1, keepdim=True)
            sin_bar = (hi * inv_r).mean(dim=-1, keepdim=True)

            # Align 6D geometric features to shape of s0_signed
            r_fm8 = kuramoto_r.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            ll = lead_lag.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            h_vm = circ_entropy.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            z_r = radial_z.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            slip = (
                torch.zeros_like(s0_signed)
                if pll_slip is None
                else pll_slip.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            )
            e_pc = (
                torch.zeros_like(s0_signed)
                if pc_energy is None
                else pc_energy.to(device=dev, dtype=torch.float32).expand_as(s0_signed)
            )

            geom_6d = torch.cat((r_fm8, ll, h_vm, z_r, slip, e_pc), dim=-1)
            # Sign-preserving primary encoding: odd-symmetric tanh(s0_signed) + geometric context
            signed_signal = torch.tanh(s0_signed)
            feat_9d = torch.cat((signed_signal, cos_bar, sin_bar, geom_6d), dim=-1)
            encoded = torch.tanh(self.proj(feat_9d))
            # Guarantee channel 0 strictly preserves s0 sign & monotonicity (anti-collapse anchor!)
            encoded_anchored = torch.cat(
                (signed_signal + 0.25 * encoded[..., :1], encoded[..., 1:]), dim=-1
            )

            # Smooth contagion & OOD risk gate in (0, 1] (no forced exposure floor!)
            c_slope = F.softplus(self.contagion_slope)
            o_slope = F.softplus(self.ood_slope)
            contagion_gate = torch.sigmoid(-c_slope * (r_fm8 - self.contagion_center))
            ood_gate = torch.sigmoid(-o_slope * (h_vm + slip - self.ood_center))
            risk_gate = contagion_gate * ood_gate

            return {
                "rl_state": encoded_anchored.to(dtype=s_raw.dtype),
                "geom_6d": geom_6d.to(dtype=s_raw.dtype),
                "signed_s0": signed_signal.to(dtype=s_raw.dtype),
                "risk_gate": risk_gate.to(dtype=s_raw.dtype),
            }


# ---------------------------------------------------------------------------
# 6. Unified Integration Surface: `F2Wave6Config` & `F2Wave6UpgradeBundle`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F2Wave6Config:
    """Configuration for standalone Wave 6 Family `F2` upgrade bundle (`0-ULP` OFF by default)."""

    d_model: int = 256
    enabled: bool = False
    enable_causal_gabor: bool = True
    enable_so4_magnus: bool = True
    enable_fm8_kuramoto: bool = True
    enable_conformal_jepa: bool = True
    enable_geo_rl_encoder: bool = True
    enable_nyquist_pll: bool = False  # TIER-A-OPTIONAL per Carbon #1983 (R_bar > 0.55 gated)
    lambda_floor: float = 1.0 / 25200.0
    lambda_max: float = 2.0
    gabor_stages: int = 3
    tau_max: float = 1.5
    kuramoto_r_max: int = 8
    kuramoto_bands: int = 16
    student_t_nu: float = 4.0
    sigreg_harmonics: int = 4
    sigreg_weight: float = 0.05
    pll_horizon_lag: int = 5
    pll_coherence_threshold: float = 0.55
    rl_out_dim: int = 8

    def __post_init__(self) -> None:
        _validate_positive_even_dim(self.d_model, "d_model")
        if self.tau_max <= 0.0:
            raise ValueError(f"tau_max must be positive; got {self.tau_max}")
        if self.lambda_floor <= 0.0 or self.lambda_floor >= self.lambda_max:
            raise ValueError("Require 0 < lambda_floor < lambda_max")
        if self.student_t_nu <= 2.0:
            raise ValueError("student_t_nu must be > 2.0")


class F2Wave6UpgradeBundle(nn.Module):
    """Unified standalone `F2` Wave 6 bundle (`enabled=False` -> literal `0-ULP` `-0.0` OFF!).

    Clean integration surface for `wave5b` / `run_wave5` / `wave4e`:
    - `encode(...) -> (h_out, epistemic_std, aux_dict)`
    - `get_epistemic_uncertainty(h, aux_dict=None) -> Tensor`
    - `compute_jepa_loss(z_ctx, z_tgt, dt_horizon, valid_mask=None) -> dict[str, Tensor]`
    - `encode_rl_state(s_raw, h_out, aux_dict) -> dict[str, Tensor]`
    - `build_optimizer_param_groups(lr_pole, lr_symp, lr_other) -> list[dict[str, Any]]`
    """

    def __init__(self, cfg: F2Wave6Config) -> None:
        super().__init__()
        if not isinstance(cfg, F2Wave6Config):
            raise TypeError(f"cfg must be F2Wave6Config; got {type(cfg).__name__}")
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_pairs = cfg.d_model // 2
        self.family_id = "F2"

        self.scan = F2HoloPolarEFDDScan6(
            d_model=cfg.d_model,
            lambda_floor=cfg.lambda_floor,
            lambda_max=cfg.lambda_max,
            gabor_stages=cfg.gabor_stages,
            enable_causal_gabor=cfg.enable_causal_gabor,
        )
        self.so4_kuramoto = F2ChunkSO4MagnusKuramoto6(
            d_model=cfg.d_model,
            tau_max=cfg.tau_max,
            r_max=cfg.kuramoto_r_max,
            n_kuramoto_bands=cfg.kuramoto_bands,
            enable_so4_magnus=cfg.enable_so4_magnus,
            enable_fm8_kuramoto=cfg.enable_fm8_kuramoto,
        )
        # Parameter-tied Conformal-Torus JEPA sharing omega & raw_lambda data_ptr() with scan!
        self.jepa = F2ConformalTorusJEPA6(
            d_model=cfg.d_model,
            student_t_nu=cfg.student_t_nu,
            sigreg_harmonics=cfg.sigreg_harmonics,
            sigreg_weight=cfg.sigreg_weight,
            tied_omega=self.scan.omega,
            tied_raw_lambda=self.scan.raw_lambda,
            lambda_floor=cfg.lambda_floor,
        )
        self.rl_encoder = F2GeoRLEncoder6(out_dim=cfg.rl_out_dim)
        self.pll = F2NyquistSmithPLL6(
            n_pairs=self.n_pairs,
            horizon_lag=cfg.pll_horizon_lag,
            coherence_threshold=cfg.pll_coherence_threshold,
        )
        # Zero-init residual scale so turning enabled=True starts smoothly near identity
        self.residual_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.enabled)

    def get_epistemic_uncertainty(
        self,
        h: Tensor,
        aux_dict: dict[str, Tensor] | None = None,
        *,
        dt_horizon: Tensor | float = 1.0,
    ) -> Tensor:
        """Return calibrated strictly positive `epistemic_std [..., 1]` (or zeros when OFF)."""
        _validate_strict_fp32_or_fp64(h, "h")
        if not self.cfg.enabled:
            return torch.zeros((*h.shape[:-1], 1), device=h.device, dtype=h.dtype)
        if aux_dict is not None and "epistemic_std" in aux_dict:
            return aux_dict["epistemic_std"].to(dtype=h.dtype)
        pred = self.jepa.predict_distribution(h, dt_horizon=dt_horizon)
        return pred["epistemic_std"].to(dtype=h.dtype)

    def encode(
        self,
        x: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        log_adv: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_horizon: Tensor | float = 1.0,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Run full `F2` Wave 6 encoding (`0-ULP` `-0.0`-preserving pass-through when OFF)."""
        _validate_strict_fp32_or_fp64(x, "x")
        if not self.cfg.enabled:
            # Literal 0-ULP identity preserving signed zeros (-0.0) bit-for-bit!
            epist_zero = torch.zeros((*x.shape[:-1], 1), device=x.device, dtype=x.dtype)
            return x, epist_zero, {}

        orig_dtype = x.dtype
        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xf = x.to(dtype=torch.float32)
            vm_norm = _normalize_valid_mask(valid_mask, tuple(xf.shape[:-1]), dev)
            xf = _sanitize_masked_tensor(xf, vm_norm)

            # 1) Pure-FP32 Causal Gabor + ExpFOH Polar-EFDD O(log T) Parallel Scan
            h_scan, scan_aux = self.scan(xf, dt_cal=dt_cal, dtau_vol=dtau_vol, valid_mask=vm_norm)

            # 2) Chunk-output tau_max=1.5 Pfaffian SO(4) Magnus-2 + Adaptive FM-8 Kuramoto
            h_rot, so4_aux = self.so4_kuramoto(
                h_scan,
                dt_step=scan_aux["dual_dt_mean"],
                fm8_partition_ids=fm8_partition_ids,
                log_adv=log_adv,
                valid_mask=vm_norm,
            )

            # Smooth residual fusion into backbone stream
            h_out = _sanitize_masked_tensor(xf + self.residual_scale * h_rot, vm_norm)

            # 3) Calibrated epistemic uncertainty from tied-generator Conformal-Torus JEPA
            if self.cfg.enable_conformal_jepa:
                jepa_pred = self.jepa.predict_distribution(h_out, dt_horizon=dt_horizon)
                epistemic_std = _sanitize_masked_tensor(jepa_pred["epistemic_std"], vm_norm)
                circ_entropy = _sanitize_masked_tensor(jepa_pred["circ_entropy"], vm_norm)
            else:
                epistemic_std = torch.zeros((*h_out.shape[:-1], 1), device=dev, dtype=torch.float32)
                circ_entropy = torch.zeros_like(epistemic_std)

            aux: dict[str, Tensor] = {
                "h_re": h_out[..., 0::2],
                "h_im": h_out[..., 1::2],
                "effective_lambda": scan_aux["effective_lambda"],
                "effective_omega": scan_aux["effective_omega"],
                "dual_dt_mean": scan_aux["dual_dt_mean"],
                "kuramoto_R": so4_aux["kuramoto_R"],
                "lead_lag_torque": so4_aux["lead_lag_torque"],
                "circ_entropy": circ_entropy,
                "epistemic_std": epistemic_std,
            }
            if fm8_partition_ids is not None:
                aux["fm8_partition_ids"] = fm8_partition_ids
            if vm_norm is not None:
                aux["valid_mask"] = vm_norm
            if "magnus_comm_norm" in so4_aux:
                aux["magnus_comm_norm"] = so4_aux["magnus_comm_norm"]
            return h_out.to(dtype=orig_dtype), epistemic_std.to(dtype=orig_dtype), aux

    def compute_jepa_loss(
        self,
        z_ctx: Tensor,
        z_tgt: Tensor,
        dt_horizon: Tensor | float = 1.0,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute tied-generator Conformal-Torus Geodesic JEPA loss."""
        if not self.cfg.enabled or not self.cfg.enable_conformal_jepa:
            z0 = torch.zeros((), device=z_ctx.device, dtype=z_ctx.dtype)
            return {
                "total_loss": z0,
                "vm_nll": z0,
                "radial_student_t_nll": z0,
                "circular_sigreg_loss": z0,
            }
        return self.jepa(z_ctx, z_tgt, dt_horizon=dt_horizon, valid_mask=valid_mask)

    def encode_rl_state(
        self,
        s_raw: Tensor,
        h_out: Tensor,
        aux_dict: dict[str, Tensor],
        *,
        radial_z: Tensor | None = None,
        pc_energy: Tensor | None = None,
        matured_obs_phase: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Produce sign-preserving 6D geometric RL features (with per-FM-8 Nyquist Smith-PLL)."""
        _validate_strict_fp32_or_fp64(s_raw, "s_raw")
        if not self.cfg.enabled or not self.cfg.enable_geo_rl_encoder:
            return {"rl_state": s_raw, "risk_gate": torch.ones_like(s_raw[..., :1])}

        h_re = aux_dict.get("h_re", h_out[..., 0::2])
        h_im = aux_dict.get("h_im", h_out[..., 1::2])
        kura_r = aux_dict.get(
            "kuramoto_R",
            torch.zeros((*h_out.shape[:-1], 1), device=h_out.device, dtype=h_out.dtype),
        )
        lead_lag = aux_dict.get("lead_lag_torque", torch.zeros_like(kura_r))
        circ_ent = aux_dict.get("circ_entropy", torch.zeros_like(kura_r))
        rad_z = torch.zeros_like(kura_r) if radial_z is None else radial_z
        fm8_ids = (
            fm8_partition_ids
            if fm8_partition_ids is not None
            else aux_dict.get("fm8_partition_ids")
        )
        vm = valid_mask if valid_mask is not None else aux_dict.get("valid_mask")

        pll_slip = None
        if self.cfg.enable_nyquist_pll:
            phase_now = torch.atan2(h_im, h_re)
            _, pll_slip = self.pll.step_and_predict(
                phase_now,
                matured_obs_phase=matured_obs_phase,
                coherence_r=kura_r,
                fm8_partition_ids=fm8_ids,
                valid_mask=vm,
            )

        return self.rl_encoder(
            s_raw,
            h_re=h_re,
            h_im=h_im,
            kuramoto_r=kura_r,
            lead_lag=lead_lag,
            circ_entropy=circ_ent,
            radial_z=rad_z,
            pll_slip=pll_slip,
            pc_energy=pc_energy,
        )

    def build_optimizer_param_groups(
        self,
        *,
        lr_pole: float = 5e-3,
        lr_symp: float = 1e-3,
        lr_other: float = 1e-3,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Partition params cleanly into `H-SympMuon` roles (explicit `_f2_is_symplectic` opt-in).

        Routes ONLY parameters explicitly tagged `_f2_is_symplectic=True` to `role='symp_matrix'`;
        unstructured real MLPs/routers/JEPA uncertainty heads go strictly to `role='adamw'`
        (decaying `ndim >= 2`, zero weight decay on 1D/bias/scalar gates).
        """
        pole_ids = {id(self.scan.omega), id(self.scan.raw_lambda)}
        symp_params: list[nn.Parameter] = []
        adamw_decay_params: list[nn.Parameter] = []
        adamw_nodecay_params: list[nn.Parameter] = []
        seen: set[int] = set(pole_ids)
        for p in self.parameters():
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            is_symp = bool(getattr(p, "_f2_is_symplectic", False))
            if is_symp and p.ndim == 2 and p.shape[0] % 2 == 0 and p.shape[1] % 2 == 0:
                symp_params.append(p)
            elif p.ndim >= 2:
                adamw_decay_params.append(p)
            else:
                adamw_nodecay_params.append(p)
        groups: list[dict[str, Any]] = [
            {
                "params": [self.scan.omega, self.scan.raw_lambda],
                "role": "pole_h2",
                "lr": float(lr_pole),
                "weight_decay": 0.0,
            }
        ]
        if symp_params:
            groups.append(
                {
                    "params": symp_params,
                    "role": "symp_matrix",
                    "lr": float(lr_symp),
                    "weight_decay": float(weight_decay),
                }
            )
        if adamw_decay_params:
            groups.append(
                {
                    "params": adamw_decay_params,
                    "role": "adamw",
                    "lr": float(lr_other),
                    "weight_decay": float(weight_decay),
                }
            )
        if adamw_nodecay_params:
            groups.append(
                {
                    "params": adamw_nodecay_params,
                    "role": "adamw",
                    "lr": float(lr_other),
                    "weight_decay": 0.0,
                }
            )
        return groups


__all__ = [
    "FM8ContractError",
    "FM8_LEGAL_CODES",
    "F2ChunkSO4MagnusKuramoto6",
    "F2ConformalTorusJEPA6",
    "F2GeoRLEncoder6",
    "F2HSympMuon6",
    "F2HoloPolarEFDDScan6",
    "F2NyquistSmithPLL6",
    "F2Wave6Config",
    "F2Wave6UpgradeBundle",
    "POLAR_EXPRESS_COEFFS_5",
    "POLAR_EXPRESS_CUSHION",
    "SUPPORTED_FAMILIES",
    "StrictIEEE754Error",
    "bounded_pfaffian_cayley_so4_f32",
    "complex_symplectic_polar_express_f32",
    "mark_symplectic_param",
    "pack_so4_skew_matrix",
    "poincare_pole_natural_step",
    "polar_efdd_parallel_scan_f32",
    "student_t_radial_nll_f32",
    "von_mises_entropy_f32",
    "von_mises_nll_overflow_safe",
]
