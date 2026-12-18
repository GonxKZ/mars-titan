"""MARS-TITAN V15 — Wave 6 Standalone Family `F1` Ultra Architecture Bundle (`[W4-F1-R2]`).

100% standalone Family `F1` (`#419` — ZERO cross-family mixing), strict IEEE-754 FP32/FP64
(`#1934` — ZERO 16-bit/8-bit/TF32 formats), `0-ULP` `-0.0`-preserving OFF-toggleable, zero
host-sync scalar reads, zero runtime pageable H2D tensor copies, zero nondeterministic atomic
scatter/index updates, zero cuSOLVER, and explicitly safe from `D = 256` through
`D = 5,128, 8,192, 10,240+` and `N = 64..15,300+`!

Implements the Carbon-High & Neon-XHigh R2-hardened (`#1970`, `#1982`, `#1983`, `#2072`, `#2081`)
end-to-end `F1` breakthroughs:
  1. `F1HopeAtlasIdio3Mem6` (`HOPE-ATLAS-Idio`):
     - `L2-Sys`: Multi-day Atlas Omega-5 sliding window + Redescending Student-t SNR gate
       applied BOTH inside the ring AND post-Polar-Express (`lim_{r->0,inf} ||Delta M||_F = 0`
       on `l2_sys_m` itself!) + monotone non-oscillatory Stationary-OU contractive update
       (`beta_max <= 1.0`, `N_p >= 2` CSOS DoF guard, `||T||_2 < 1`) + batched strict-FP32
       cushioned `POLAR_EXPRESS_COEFFS_5` (`0` cuSOLVER), strictly `FM-8` 9-partition isolated
       with head-wise `[9, H, d_h, d_h]` (`d_h <= 128`, <= 40 MiB even at `D = 10,240+`).
     - `L2-Idio`: Canonical `asset_uid`-keyed Rank-4 private idiosyncratic associative memory
       (`[U_max + 1, 4, 32]`, `~15.4-16.3 MiB` constant in `D`, ZERO `c_i` sign-scrambling),
       FP64 scale-safe projections + canonical `(uid, tie)` sorting & zero-sync segmented
       Hillis-Steele duplicate-UID scan (`0-ULP` cross-FM-8 isolation & `1.7e38` latch-proof!).
     - `L3-Crisis`: Immortal Top-16 Tail-Crisis Sparsemax Modern Hopfield Century Bank (`M = 64`
       FP64 spherical attractors, zero-norm key guard, `1.000` fidelity after `25,000` calm bull
       sessions), fail-closed `cur_day=None` read protection, and `commit_day = t_slot + 21 < cur`
       dual-timestamp sealing.
  2. `F1CausalBiMACBlock6` + `F1Awakened3MemJEPACoupler6` + `F1DelayedMaturationQueue6`:
     - Exact Block-Causal Interleaved MAC mask (`0.000000e+00` future Jacobian bleed) with per-bar
       `valid_mask` key/output isolation (`0.0` masked-bar leak & `0.0` spurious grad),
       sign-preserving spectral-bounded RMS-bilinear memory fusion, token-specific `DiffAttn-V2`
       + `Qwen3 G1` + `Peri-LN` + `QK-RMSNorm` + `softcap(30)` + `_apply`-protected FP64
       Dual-Clock (`log(1+dt_cal)`, `dtau_vol`) CT-RoPE, and awakened 3-memory JEPA coupler with
       double-`where` masked-NaN immunity & `_apply`-protected FP64 Dual-Stream `SIGReg`.
  3. `F1TitansMemRLBeliefEncoder6` (`Titans-MemRL`):
     - Strictly frozen-predictor 5-feature hippocampal belief encoder (active-partition-only
       `surprise_snr`, L2 velocity, L3 proximity & `t_slot + 21 < cur_day` matured outcomes,
       memory entropy) + lightweight 2-layer `GTrXL` (`W = 16`) ready for `Wave 4E`.
  4. `F1Wave6UpgradeBundle`:
     - Clean `wave5b` drop-in surface with zero-allocation/zero-RNG-draw `enabled=False` mode
       (`0-ULP` `-0.0` OFF parity with fail-closed `#1934` & temporal contract validation).
"""

from __future__ import annotations

import hashlib
import math
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Constants, Typed Exceptions & Strict Validation Guards
# ---------------------------------------------------------------------------

FAMILY_CODE: str = "F1"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
N_FM8_PARTITIONS: int = len(FM8_LEGAL_CODES)
_FM8_LUT_SIZE: int = 128

# Exact FP64 Remez-minimax 5-step Polar Express odd quintic coefficients
# (Amsel et al. 2025; bit-identical to `wave3f_f4_f5_baremetal_speedups.py:64-70`).
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)

_ALLOWED_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)
_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)
_L3_OUTCOME_DIM: int = 4  # [dd_21d, cvar_05, vol_ratio_21d, rebound_21d]
_L3_OUTCOME_HORIZON_DAYS: int = 21
_IDIO_A_MAX_NORM: float = 1.0e4


class StandaloneF1ViolationError(ValueError):
    """Raised on any attempt to mix `Wave 6 F1` pieces with another family (`#419`)."""


class StrictFP32ViolationError(TypeError):
    """Raised when low-precision dtypes enter a Wave 6 F1 op (`#1934`)."""


class Wave6F1ContractError(ValueError):
    """Raised when a Wave 6 F1 config, shape, or partition contract is violated."""


class Wave6F1TemporalSealError(ValueError):
    """Raised on any temporal causality breach (`mat_day >= cur_day` or `commit_day >= cur_day`)."""


def validate_f1_standalone(family: Any) -> str:
    """Fail-closed `#419` guard binding all Wave 6 F1 modules exclusively to standalone `F1`."""
    code = str(family).strip().upper()
    if code != FAMILY_CODE:
        raise StandaloneF1ViolationError(
            f"WAVE6_F1_STANDALONE_ONLY (#419): expected family='F1', got {family!r}"
        )
    return code


def validate_strict_fp32_fp64(t: Tensor, name: str) -> Tensor:
    """Reject non-tensor or non-FP32/FP64 floating tensors (`#1934` strict precision seal)."""
    if not isinstance(t, Tensor):
        raise StrictFP32ViolationError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if t.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise StrictFP32ViolationError(
            f"{name}: STRICT_FP32_VIOLATION (#1934) expected float32/float64, got {t.dtype}"
        )
    return t


def _validate_int_tensor(t: Tensor, name: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave6F1ContractError(f"{name}: expected torch.Tensor, got {type(t).__name__}")
    if t.dtype not in _ALLOWED_INT_DTYPES:
        raise Wave6F1ContractError(f"{name}: expected integer tensor, got {t.dtype}")
    return t


def _req_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise Wave6F1ContractError(f"{name}: expected int, got {val!r}")
    if lo is not None and val < lo:
        raise Wave6F1ContractError(f"{name}: must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise Wave6F1ContractError(f"{name}: must be <= {hi}, got {val}")
    return val


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise Wave6F1ContractError(f"{name}: expected float, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise Wave6F1ContractError(f"{name}: must be finite, got {val!r}")
    if lo is not None and fval < lo:
        raise Wave6F1ContractError(f"{name}: must be >= {lo}, got {fval}")
    if hi is not None and fval > hi:
        raise Wave6F1ContractError(f"{name}: must be <= {hi}, got {fval}")
    if strict_lo is not None and fval <= strict_lo:
        raise Wave6F1ContractError(f"{name}: must be > {strict_lo}, got {fval}")
    if strict_hi is not None and fval >= strict_hi:
        raise Wave6F1ContractError(f"{name}: must be < {strict_hi}, got {fval}")
    return fval


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise Wave6F1ContractError(f"{name}: expected bool, got {val!r}")
    return val


def _autocast_off_ctx(device: torch.device):
    """Disable ambient AMP/autocast cleanly on both CUDA and CPU (`#1934`)."""
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False) if dev_type else nullcontext()


def _identity_passthru(x: Tensor) -> Tensor:
    """Bit-exact `0-ULP` identity passthrough preserving IEEE-754 `-0.0` signbits."""
    return x.clone()


def _build_fm8_lut(device: torch.device) -> Tensor:
    """Build 128-entry FM-8 lookup table mapping legal codes -> `0..8` and illegal -> `-1`."""
    lut = torch.full((_FM8_LUT_SIZE,), -1, dtype=torch.int64, device=device)
    for idx, code in enumerate(FM8_LEGAL_CODES):
        lut[code] = idx
    return lut


def _map_fm8_codes_to_pidx(
    fm8_codes: Tensor | None,
    n_rows: int,
    device: torch.device,
    lut: Tensor,
) -> tuple[Tensor, Tensor]:
    """Map raw `fm8_codes [N]` to `(pidx [N] in 0..8, legal_mask [N] bool)` with ZERO syncs."""
    if fm8_codes is None:
        return (
            torch.zeros((n_rows,), dtype=torch.int64, device=device),
            torch.ones((n_rows,), dtype=torch.bool, device=device),
        )
    fc = _validate_int_tensor(fm8_codes, "fm8_codes")
    if fc.ndim == 2 and 1 in fc.shape and int(fc.numel()) == n_rows:
        fc = fc.reshape(n_rows)
    if fc.ndim != 1 or int(fc.shape[0]) != n_rows:
        raise Wave6F1ContractError(
            f"fm8_codes shape mismatch: expected ({n_rows},), got {tuple(fc.shape)}"
        )
    fc64 = fc.to(device=device, dtype=torch.int64)
    in_range = (fc64 >= 0) & (fc64 < _FM8_LUT_SIZE)
    safe_idx = torch.where(in_range, fc64, torch.zeros_like(fc64))
    raw_pidx = lut[safe_idx]
    legal = in_range & (raw_pidx >= 0)
    pidx = torch.where(legal, raw_pidx, torch.zeros_like(raw_pidx))
    return pidx, legal


def _normalize_valid_mask_1d(
    valid_mask: Tensor | None,
    n_rows: int,
    device: torch.device,
) -> Tensor:
    """Normalize canonical 2D `valid_mask` (`None`, `[N]`, `[1, N]`, `[N, 1]`) -> `[N]` bool."""
    if valid_mask is None:
        return torch.ones((n_rows,), dtype=torch.bool, device=device)
    if not isinstance(valid_mask, Tensor):
        raise Wave6F1ContractError("valid_mask must be a torch.Tensor")
    vm = valid_mask
    if vm.ndim == 1 and int(vm.shape[0]) == n_rows:
        vm_1d = vm
    elif vm.ndim == 2 and (tuple(vm.shape) == (1, n_rows) or tuple(vm.shape) == (n_rows, 1)):
        vm_1d = vm.reshape(n_rows)
    else:
        raise Wave6F1ContractError(
            f"valid_mask shape mismatch for N={n_rows}: expected ({n_rows},), "
            f"(1, {n_rows}), or ({n_rows}, 1), got {tuple(vm.shape)}"
        )
    if vm_1d.dtype == torch.bool:
        return vm_1d.to(device=device)
    if vm_1d.dtype in _ALLOWED_FLOAT_DTYPES:
        vm_dev = vm_1d.to(device=device)
        return torch.isfinite(vm_dev) & (vm_dev != 0.0)
    return vm_1d.to(device=device) != 0


def _normalize_valid_mask_2d(
    valid_mask: Tensor | None,
    b_sz: int,
    l_len: int,
    device: torch.device,
) -> Tensor:
    """Normalize canonical 3D-call `valid_mask` (`None`, `[B]`, `[B, 1]`, `[B, L]`) -> `[B, L]`."""
    if valid_mask is None:
        return torch.ones((b_sz, l_len), dtype=torch.bool, device=device)
    if not isinstance(valid_mask, Tensor):
        raise Wave6F1ContractError("valid_mask must be a torch.Tensor")
    vm = valid_mask
    if vm.ndim == 1 and int(vm.shape[0]) == b_sz:
        vm_2d = vm[:, None].expand(b_sz, l_len)
    elif vm.ndim == 2 and tuple(vm.shape) == (b_sz, l_len):
        vm_2d = vm
    elif vm.ndim == 2 and l_len != 1 and tuple(vm.shape) == (b_sz, 1):
        vm_2d = vm.expand(b_sz, l_len)
    else:
        raise Wave6F1ContractError(
            f"valid_mask shape mismatch for (B={b_sz}, L={l_len}): expected ({b_sz},) "
            f"or ({b_sz}, {l_len}), got {tuple(vm.shape)}"
        )
    if vm_2d.dtype == torch.bool:
        return vm_2d.to(device=device).clone()
    if vm_2d.dtype in _ALLOWED_FLOAT_DTYPES:
        vm_dev = vm_2d.to(device=device)
        return (torch.isfinite(vm_dev) & (vm_dev != 0.0)).clone()
    return (vm_2d.to(device=device) != 0).clone()


def _resolve_valid_1d(
    n_rows: int,
    device: torch.device,
    valid_mask: Tensor | None,
    *float_tensors: Tensor,
) -> Tensor:
    """Build 1D finite+valid mask `[N]` with ZERO host syncs."""
    ok = _normalize_valid_mask_1d(valid_mask, n_rows, device)
    for t in float_tensors:
        fin = torch.isfinite(t)
        if fin.ndim > 1:
            fin = fin.flatten(1).all(dim=1)
        ok = ok & fin.to(device=device)
    return ok


def _safe_unit_norm_fp64(
    x64: Tensor, *, dim: int = -1, eps: float = 1e-12
) -> tuple[Tensor, Tensor]:
    """Overflow-proof FP64 unit vector normalization (`1.7e38..1e300` safe!).

    Returns `(x_hat64, has_nonzero_norm_bool)` with ZERO host syncs and ZERO `Inf/Inf = NaN`.
    """
    amax = x64.abs().amax(dim=dim, keepdim=True)
    has_nz = torch.isfinite(amax) & (amax > eps)
    scale = torch.where(has_nz, amax, torch.ones_like(amax))
    x_scaled = torch.where(has_nz, x64 / scale, torch.zeros_like(x64))
    norm_s = torch.sqrt(x_scaled.pow(2).sum(dim=dim, keepdim=True) + 1e-30)
    x_hat = torch.where(has_nz, x_scaled / norm_s, torch.zeros_like(x64))
    return x_hat, has_nz.squeeze(dim)


def _rms_norm_strict(x: Tensor, weight: Tensor | None = None, *, eps: float = 1e-5) -> Tensor:
    """Overflow-safe strict FP32/FP64 RMSNorm with FP64 scalar reduction (safe up to `1.7e38`!)."""
    dt = x.dtype
    if dt == torch.float64:
        amax = x.abs().amax(dim=-1, keepdim=True)
        big = amax > 1.0e18
        scale = torch.where(big, amax, torch.ones_like(amax))
        xs = x / scale
        ms64 = xs.pow(2).mean(dim=-1, keepdim=True)
        eps_scaled = torch.where(
            big, torch.zeros_like(ms64) + 1.0e-30, torch.full_like(ms64, float(eps))
        )
        y = xs * torch.rsqrt(ms64 + eps_scaled)
    else:
        amax = x.abs().amax(dim=-1, keepdim=True)
        big = amax > 1.0e15
        scale = torch.where(big, amax.detach(), torch.ones_like(amax))
        xs = x / scale
        ms64 = (xs * xs).mean(dim=-1, keepdim=True, dtype=torch.float64)
        eps_scaled = torch.where(
            big, torch.full_like(ms64, 1.0e-30), torch.full_like(ms64, float(eps))
        )
        inv_rms = torch.rsqrt(ms64 + eps_scaled).to(dtype=dt)
        y = xs * inv_rms
    if weight is not None:
        y = y * weight.to(dtype=dt)
    return y


def _sparsemax_last_dim(logits: Tensor, valid_slots: Tensor | None = None) -> Tensor:
    """Exact closed-form vectorized Sparsemax (`Martins & Astudillo 2016`) along `dim=-1`."""
    validate_strict_fp32_fp64(logits, "logits")
    orig_dt = logits.dtype
    z = logits.to(dtype=torch.float64)
    m = int(z.shape[-1])
    if m == 0:
        return torch.zeros_like(logits)

    neg_big = torch.full_like(z, -1.0e30)
    if valid_slots is not None:
        vm = valid_slots.to(device=z.device, dtype=torch.bool).expand_as(z) & torch.isfinite(z)
    else:
        vm = torch.isfinite(z)
    has_any = vm.any(dim=-1, keepdim=True)
    z_fin = torch.where(vm, z, torch.zeros_like(z))
    z_masked = torch.where(vm, z_fin, neg_big)
    z_max = torch.where(has_any, z_masked.amax(dim=-1, keepdim=True), torch.zeros_like(z[..., :1]))
    z_shift = torch.where(vm, z_fin - z_max, neg_big)

    z_sorted, sort_idx = torch.sort(z_shift, dim=-1, descending=True)
    vm_sorted = torch.gather(vm, dim=-1, index=sort_idx)
    z_sorted_clean = torch.where(vm_sorted, z_sorted, torch.zeros_like(z_sorted))

    k_range = torch.arange(1, m + 1, device=z.device, dtype=torch.float64)
    k_view = k_range.view(*([1] * (z.ndim - 1)), m)
    cumsum_z = torch.cumsum(z_sorted_clean, dim=-1)
    support = vm_sorted & ((1.0 + k_view * z_sorted_clean) > cumsum_z)
    k_z = support.to(dtype=torch.float64).sum(dim=-1, keepdim=True).clamp_min(1.0)
    k_idx = (k_z.to(dtype=torch.int64) - 1).clamp(0, m - 1)
    cumsum_k = torch.gather(cumsum_z, dim=-1, index=k_idx)
    tau = (cumsum_k - 1.0) / k_z
    p = torch.where(vm, (z_shift - tau).clamp_min(0.0), torch.zeros_like(z_shift))
    p = torch.where(has_any, p, torch.zeros_like(p))
    return p.to(dtype=orig_dt)


def polar_express_batched_strict_fp32(
    g_3d: Tensor,
    *,
    steps: int = 5,
    eps_rel: float = 1e-7,
) -> Tensor:
    """Batched 3D strict-FP32/FP64 cushioned `POLAR_EXPRESS_COEFFS_5` (`0` cuSOLVER, `0` syncs)."""
    validate_strict_fp32_fp64(g_3d, "g_3d")
    if g_3d.ndim != 3:
        raise Wave6F1ContractError(f"g_3d must be 3D [B, R, C], got shape {tuple(g_3d.shape)}")
    n_steps = _req_int(steps, "steps", lo=1, hi=10)
    if int(g_3d.numel()) == 0:
        return g_3d.clone()

    orig_dt = g_3d.dtype
    calc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    dev = g_3d.device
    with _autocast_off_ctx(dev):
        x = g_3d.to(dtype=calc_dt)
        transposed = int(x.shape[-2]) > int(x.shape[-1])
        if transposed:
            x = x.transpose(-2, -1).contiguous()

        zero_s = torch.zeros((), device=dev, dtype=calc_dt)
        one_s = torch.ones((), device=dev, dtype=calc_dt)

        amax = x.abs().amax(dim=(-2, -1), keepdim=True)
        is_fin = torch.isfinite(amax)
        has_nz = is_fin & (amax > 0.0)
        x_cur = torch.where(has_nz, x, zero_s) / torch.where(has_nz, amax, one_s)

        eps_eff = min(float(eps_rel), 1e-12)
        sq_sum_64 = (x_cur * x_cur).sum(dim=(-2, -1), keepdim=True, dtype=torch.float64)
        denom = sq_sum_64.clamp_min(1e-300).sqrt().mul(1.01).add(eps_eff).to(dtype=calc_dt)
        x_cur = x_cur / torch.where(has_nz, denom, one_s)
        x_cur = torch.where(has_nz, x_cur, zero_s)

        pe = POLAR_EXPRESS_COEFFS_5
        coeffs = tuple(pe[k] if k < len(pe) else pe[-1] for k in range(n_steps))
        for a, b, c in coeffs:
            a_mat = torch.bmm(x_cur, x_cur.transpose(-2, -1))
            b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
            x_cur = torch.baddbmm(x_cur, b_mat, x_cur, beta=a, alpha=1.0)

        x_cur = torch.where(has_nz, x_cur, zero_s)
        if transposed:
            x_cur = x_cur.transpose(-2, -1)
        return x_cur if x_cur.dtype == orig_dt else x_cur.to(dtype=orig_dt)


def compute_module_param_sha256(module: nn.Module) -> str:
    """Compute exact deterministic SHA-256 hex digest over all parameter tensors of `module`."""
    h = hashlib.sha256()
    for name, param in sorted(module.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        arr = param.detach().to(device="cpu", dtype=torch.float64).contiguous()
        h.update(str(tuple(arr.shape)).encode("utf-8"))
        h.update(arr.numpy().tobytes())
    return h.hexdigest()


class _StrictFP32Linear(nn.Module):
    """Strict IEEE-754 FP32/FP64 linear layer (`#1934`, autocast disabled)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        init_std: float | None = None,
        zero_init: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        self.in_features = _req_int(in_features, "in_features", lo=1)
        self.out_features = _req_int(out_features, "out_features", lo=1)
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=dtype))
        self.bias = nn.Parameter(torch.zeros((out_features,), dtype=dtype)) if bias else None
        if zero_init:
            nn.init.zeros_(self.weight)
        else:
            std = (1.0 / math.sqrt(float(in_features))) if init_std is None else float(init_std)
            nn.init.normal_(self.weight, mean=0.0, std=std)

    def forward(self, x: Tensor) -> Tensor:
        validate_strict_fp32_fp64(x, "linear_in")
        with _autocast_off_ctx(x.device):
            dt = x.dtype
            w = self.weight.to(dtype=dt)
            b = None if self.bias is None else self.bias.to(dtype=dt)
            return F.linear(x, w, b)

    def forward_fp64(self, x64: Tensor) -> Tensor:
        """Overflow-proof FP64 projection (cures `1.7e38` FP32 overflow & CPU BLAS ULP drift)."""
        with _autocast_off_ctx(x64.device):
            w64 = self.weight.to(dtype=torch.float64)
            b64 = None if self.bias is None else self.bias.to(dtype=torch.float64)
            return F.linear(x64, w64, b64)


# ---------------------------------------------------------------------------
# 1. Component 1: `HOPE-ATLAS-Idio` (`F1HopeAtlasIdio3Mem6`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1HopeAtlasConfig6:
    """Configuration for `F1HopeAtlasIdio3Mem6` (`L2-Sys` + `L2-Idio` + `L3-Crisis`)."""

    d_model: int = 256
    # L2-Sys: head-wise `[9, H, d_h, d_h]` with `d_h <= 128` -> <= 40 MiB even at D=10,240+!
    sys_num_heads: int = 8
    sys_head_dim: int = 64
    omega_window: int = 5
    omega_decay: float = 0.72
    alpha_min: float = 0.01
    alpha_max: float = 0.35
    beta_max: float = 0.95  # Strictly <= 1.0 for monotone non-oscillatory OU decay (#2081 P1-3)!
    theta_max: float = 0.35
    momentum_beta: float = 0.75
    student_t_nu: float = 4.0
    yaad_delta: float = 2.5
    snr_noise_tau: float = 0.35
    snr_shock_delta: float = 4.0
    m_max_frob: float = 12.0
    polar_steps: int = 5
    # L2-Idio: canonical `asset_uid`-keyed rank-4 private memory (`0` `c_i` scrambling!)
    u_max: int = 16384
    idio_rank: int = 4
    idio_subspace_dim: int = 32
    idio_beta: float = 6.0
    idio_decay: float = 0.02
    idio_lr: float = 0.35
    idio_merge_cos: float = 0.80
    # L3-Crisis: Immortal Top-16 Tail-Crisis Sparsemax Modern Hopfield Bank (`M = 64`)
    l3_slots: int = 64
    l3_protected_top_k: int = 16
    l3_beta: float = 8.0
    l3_surprise_threshold: float = 1.50
    l3_merge_cos: float = 0.85
    l3_outcome_horizon_days: int = _L3_OUTCOME_HORIZON_DAYS
    # Global flags
    family: str = FAMILY_CODE
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_f1_standalone(self.family)
        _req_int(self.d_model, "d_model", lo=16)
        _req_int(self.sys_num_heads, "sys_num_heads", lo=1, hi=32)
        _req_int(self.sys_head_dim, "sys_head_dim", lo=8, hi=128)
        _req_int(self.omega_window, "omega_window", lo=1, hi=16)
        _req_float(self.omega_decay, "omega_decay", strict_lo=0.0, strict_hi=1.0)
        _req_float(self.alpha_min, "alpha_min", strict_lo=0.0, strict_hi=0.5)
        _req_float(self.alpha_max, "alpha_max", strict_lo=self.alpha_min, strict_hi=1.0)
        _req_float(self.beta_max, "beta_max", strict_lo=0.0, hi=1.0)
        _req_float(self.theta_max, "theta_max", strict_lo=0.0, hi=2.0)
        _req_float(self.momentum_beta, "momentum_beta", lo=0.0, strict_hi=1.0)
        _req_float(self.student_t_nu, "student_t_nu", strict_lo=1.0, hi=64.0)
        _req_float(self.yaad_delta, "yaad_delta", strict_lo=0.0)
        _req_float(self.snr_noise_tau, "snr_noise_tau", strict_lo=0.0)
        _req_float(self.snr_shock_delta, "snr_shock_delta", strict_lo=0.0)
        _req_float(self.m_max_frob, "m_max_frob", strict_lo=0.0)
        _req_int(self.polar_steps, "polar_steps", lo=1, hi=10)
        _req_int(self.u_max, "u_max", lo=1, hi=262144)
        _req_int(self.idio_rank, "idio_rank", lo=1, hi=16)
        _req_int(self.idio_subspace_dim, "idio_subspace_dim", lo=8, hi=128)
        _req_float(self.idio_beta, "idio_beta", strict_lo=0.0)
        _req_float(self.idio_decay, "idio_decay", lo=0.0, strict_hi=1.0)
        _req_float(self.idio_lr, "idio_lr", strict_lo=0.0, hi=1.0)
        _req_float(self.idio_merge_cos, "idio_merge_cos", lo=0.0, strict_hi=1.0)
        _req_int(self.l3_slots, "l3_slots", lo=4, hi=256)
        _req_int(
            self.l3_protected_top_k,
            "l3_protected_top_k",
            lo=1,
            hi=self.l3_slots - 1,
        )
        _req_float(self.l3_beta, "l3_beta", strict_lo=0.0)
        _req_float(self.l3_surprise_threshold, "l3_surprise_threshold", lo=0.0)
        _req_float(self.l3_merge_cos, "l3_merge_cos", lo=0.0, strict_hi=1.0)
        _req_int(self.l3_outcome_horizon_days, "l3_outcome_horizon_days", lo=1, hi=252)
        _req_bool(self.enabled, "enabled")


@dataclass
class F1HopeAtlasState6:
    """Persistent state container for `F1HopeAtlasIdio3Mem6` (`L2-Sys` + `L2-Idio` + `L3`)."""

    # L2-Sys (`[9, H, d_h, d_h]` — FM-8 9-partition isolated)
    l2_sys_m: Tensor  # [9, H, d_h, d_h] float64
    l2_sys_s: Tensor  # [9, H, d_h, d_h] float32
    l2_sys_last_delta: Tensor  # [9, H, d_h, d_h] float32 (velocity summary for MemRL)
    omega_g_ring: Tensor  # [Omega, 9, H, d_h, d_h] float32
    omega_c_ring: Tensor  # [Omega, 9, H, d_h, d_h] float32
    omega_geff_ring: Tensor  # [Omega, 9, H] float32 (redescending post-PE magnitude gate)
    omega_valid: Tensor  # [Omega, 9] float32
    omega_ptr: Tensor  # [9] int64 (per-partition pointer -> 0-ULP FM-8 isolation!)
    l2_sys_steps: Tensor  # [9] int64
    # L2-Idio (`[U_max + 1, r, d_s]` — last row `U_max` is dummy sentinel for padded rows)
    l2_idio_a: Tensor  # [U_max + 1, r, d_s] float32
    l2_idio_b: Tensor  # [U_max + 1, r, d_s] float32
    l2_idio_energy: Tensor  # [U_max + 1, r] float32
    l2_idio_seen: Tensor  # [U_max + 1] bool
    # L3-Crisis (`M = 64` FP64 spherical attractors + matured outcomes)
    l3_keys: Tensor  # [M, D] float64
    l3_vals: Tensor  # [M, D] float64
    l3_surprise: Tensor  # [M] float64
    l3_counts: Tensor  # [M] float64
    l3_occupied: Tensor  # [M] bool
    l3_outcomes: Tensor  # [M, 4] float64
    l3_commit_day: Tensor  # [M] int64
    # Latest matured surprise SNR telemetry (scalar per-partition for MemRL)
    last_surprise_snr: Tensor  # [9] float32

    def clone(self) -> F1HopeAtlasState6:
        """Create a full reversible snapshot of all memory tensors."""
        return F1HopeAtlasState6(
            l2_sys_m=self.l2_sys_m.clone(),
            l2_sys_s=self.l2_sys_s.clone(),
            l2_sys_last_delta=self.l2_sys_last_delta.clone(),
            omega_g_ring=self.omega_g_ring.clone(),
            omega_c_ring=self.omega_c_ring.clone(),
            omega_geff_ring=self.omega_geff_ring.clone(),
            omega_valid=self.omega_valid.clone(),
            omega_ptr=self.omega_ptr.clone(),
            l2_sys_steps=self.l2_sys_steps.clone(),
            l2_idio_a=self.l2_idio_a.clone(),
            l2_idio_b=self.l2_idio_b.clone(),
            l2_idio_energy=self.l2_idio_energy.clone(),
            l2_idio_seen=self.l2_idio_seen.clone(),
            l3_keys=self.l3_keys.clone(),
            l3_vals=self.l3_vals.clone(),
            l3_surprise=self.l3_surprise.clone(),
            l3_counts=self.l3_counts.clone(),
            l3_occupied=self.l3_occupied.clone(),
            l3_outcomes=self.l3_outcomes.clone(),
            l3_commit_day=self.l3_commit_day.clone(),
            last_surprise_snr=self.last_surprise_snr.clone(),
        )

    def l2_sys_nbytes(self) -> int:
        """Exact persistent byte footprint of `L2-Sys` tensors."""
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (
                self.l2_sys_m,
                self.l2_sys_s,
                self.l2_sys_last_delta,
                self.omega_g_ring,
                self.omega_c_ring,
                self.omega_geff_ring,
                self.omega_valid,
                self.omega_ptr,
                self.l2_sys_steps,
                self.last_surprise_snr,
            )
        )

    def l2_idio_nbytes(self) -> int:
        """Exact persistent byte footprint of `L2-Idio` tensors."""
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (
                self.l2_idio_a,
                self.l2_idio_b,
                self.l2_idio_energy,
                self.l2_idio_seen,
            )
        )

    def l3_crisis_nbytes(self) -> int:
        """Exact persistent byte footprint of `L3-Crisis` tensors."""
        return sum(
            int(t.numel()) * int(t.element_size())
            for t in (
                self.l3_keys,
                self.l3_vals,
                self.l3_surprise,
                self.l3_counts,
                self.l3_occupied,
                self.l3_outcomes,
                self.l3_commit_day,
            )
        )

    def total_nbytes(self) -> int:
        """Exact total persistent byte footprint across `L2-Sys + L2-Idio + L3-Crisis`."""
        return self.l2_sys_nbytes() + self.l2_idio_nbytes() + self.l3_crisis_nbytes()


def _init_hope_atlas_state_from_cfg(
    cfg: F1HopeAtlasConfig6,
    *,
    device: torch.device,
) -> F1HopeAtlasState6:
    """Zero-RNG, zero-parameter allocation of `F1HopeAtlasState6` directly from config."""
    h_cnt = cfg.sys_num_heads
    d_h = cfg.sys_head_dim
    om = cfg.omega_window
    u_tot = cfg.u_max + 1
    m_l3 = cfg.l3_slots
    return F1HopeAtlasState6(
        l2_sys_m=torch.zeros(
            (N_FM8_PARTITIONS, h_cnt, d_h, d_h), dtype=torch.float64, device=device
        ),
        l2_sys_s=torch.zeros(
            (N_FM8_PARTITIONS, h_cnt, d_h, d_h), dtype=torch.float32, device=device
        ),
        l2_sys_last_delta=torch.zeros(
            (N_FM8_PARTITIONS, h_cnt, d_h, d_h), dtype=torch.float32, device=device
        ),
        omega_g_ring=torch.zeros(
            (om, N_FM8_PARTITIONS, h_cnt, d_h, d_h), dtype=torch.float32, device=device
        ),
        omega_c_ring=torch.zeros(
            (om, N_FM8_PARTITIONS, h_cnt, d_h, d_h), dtype=torch.float32, device=device
        ),
        omega_geff_ring=torch.zeros(
            (om, N_FM8_PARTITIONS, h_cnt), dtype=torch.float32, device=device
        ),
        omega_valid=torch.zeros((om, N_FM8_PARTITIONS), dtype=torch.float32, device=device),
        omega_ptr=torch.zeros((N_FM8_PARTITIONS,), dtype=torch.int64, device=device),
        l2_sys_steps=torch.zeros((N_FM8_PARTITIONS,), dtype=torch.int64, device=device),
        l2_idio_a=torch.zeros(
            (u_tot, cfg.idio_rank, cfg.idio_subspace_dim), dtype=torch.float32, device=device
        ),
        l2_idio_b=torch.zeros(
            (u_tot, cfg.idio_rank, cfg.idio_subspace_dim), dtype=torch.float32, device=device
        ),
        l2_idio_energy=torch.zeros((u_tot, cfg.idio_rank), dtype=torch.float32, device=device),
        l2_idio_seen=torch.zeros((u_tot,), dtype=torch.bool, device=device),
        l3_keys=torch.zeros((m_l3, cfg.d_model), dtype=torch.float64, device=device),
        l3_vals=torch.zeros((m_l3, cfg.d_model), dtype=torch.float64, device=device),
        l3_surprise=torch.zeros((m_l3,), dtype=torch.float64, device=device),
        l3_counts=torch.zeros((m_l3,), dtype=torch.float64, device=device),
        l3_occupied=torch.zeros((m_l3,), dtype=torch.bool, device=device),
        l3_outcomes=torch.zeros((m_l3, _L3_OUTCOME_DIM), dtype=torch.float64, device=device),
        l3_commit_day=torch.full((m_l3,), -(10**9), dtype=torch.int64, device=device),
        last_surprise_snr=torch.zeros((N_FM8_PARTITIONS,), dtype=torch.float32, device=device),
    )


class F1HopeAtlasIdio3Mem6(nn.Module):
    """`HOPE-ATLAS-Idio` 3-Timescale Associative Memory for Standalone Family `F1` (`#419`)."""

    family_id: str = FAMILY_CODE

    def __init__(
        self,
        config: F1HopeAtlasConfig6 | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        cfg = F1HopeAtlasConfig6() if config is None else config
        self.config = cfg
        self.d_model = cfg.d_model
        self.sys_num_heads = cfg.sys_num_heads
        self.sys_head_dim = cfg.sys_head_dim
        self.sys_inner_dim = cfg.sys_num_heads * cfg.sys_head_dim
        self.enabled = cfg.enabled

        self.sys_q_proj = _StrictFP32Linear(
            self.d_model, self.sys_inner_dim, bias=False, dtype=dtype
        )
        self.sys_k_proj = _StrictFP32Linear(
            self.d_model, self.sys_inner_dim, bias=False, dtype=dtype
        )
        self.sys_v_proj = _StrictFP32Linear(
            self.d_model, self.sys_inner_dim, bias=False, dtype=dtype
        )
        self.sys_out_proj = _StrictFP32Linear(
            self.sys_inner_dim, self.d_model, bias=False, dtype=dtype
        )
        self.alpha_logit = nn.Parameter(torch.full((self.sys_num_heads,), -1.5, dtype=dtype))
        self.beta_logit = nn.Parameter(torch.full((self.sys_num_heads,), -0.5, dtype=dtype))
        self.theta_logit = nn.Parameter(torch.full((self.sys_num_heads,), -1.0, dtype=dtype))
        self.sys_gamma = nn.Parameter(torch.full((self.d_model,), 0.20, dtype=dtype))

        d_s = cfg.idio_subspace_dim
        self.idio_q_down = _StrictFP32Linear(self.d_model, d_s, bias=False, dtype=dtype)
        self.idio_k_down = _StrictFP32Linear(self.d_model, d_s, bias=False, dtype=dtype)
        self.idio_v_down = _StrictFP32Linear(self.d_model, d_s, bias=False, dtype=dtype)
        self.idio_up = _StrictFP32Linear(d_s, self.d_model, bias=False, dtype=dtype)
        self.idio_gamma = nn.Parameter(torch.full((self.d_model,), 0.20, dtype=dtype))

        self.l3_q_scale = nn.Parameter(torch.ones((self.d_model,), dtype=dtype))
        self.l3_gamma = nn.Parameter(torch.full((self.d_model,), 0.25, dtype=dtype))

        self.register_buffer("_fm8_lut", _build_fm8_lut(torch.device("cpu")), persistent=False)

    def init_state(self, *, device: torch.device | None = None) -> F1HopeAtlasState6:
        """Allocate clean zero-initialized `F1HopeAtlasState6` on `device`."""
        dev = self.alpha_logit.device if device is None else device
        return _init_hope_atlas_state_from_cfg(self.config, device=dev)

    def _validate_state(self, state: F1HopeAtlasState6) -> None:
        if not isinstance(state, F1HopeAtlasState6):
            raise Wave6F1ContractError(f"Expected F1HopeAtlasState6, got {type(state).__name__}")
        exp_sys = (N_FM8_PARTITIONS, self.sys_num_heads, self.sys_head_dim, self.sys_head_dim)
        if tuple(state.l2_sys_m.shape) != exp_sys:
            raise Wave6F1ContractError(
                f"l2_sys_m shape mismatch: expected {exp_sys}, got {tuple(state.l2_sys_m.shape)}"
            )
        exp_geff = (self.config.omega_window, N_FM8_PARTITIONS, self.sys_num_heads)
        if tuple(state.omega_geff_ring.shape) != exp_geff:
            raise Wave6F1ContractError(
                f"omega_geff_ring shape mismatch: expected {exp_geff}, "
                f"got {tuple(state.omega_geff_ring.shape)}"
            )
        exp_idio = (
            self.config.u_max + 1,
            self.config.idio_rank,
            self.config.idio_subspace_dim,
        )
        if tuple(state.l2_idio_a.shape) != exp_idio:
            raise Wave6F1ContractError(
                f"l2_idio_a shape mismatch: expected {exp_idio}, got {tuple(state.l2_idio_a.shape)}"
            )
        exp_l3 = (self.config.l3_slots, self.d_model)
        if tuple(state.l3_keys.shape) != exp_l3:
            raise Wave6F1ContractError(
                f"l3_keys shape mismatch: expected {exp_l3}, got {tuple(state.l3_keys.shape)}"
            )

    def _resolve_asset_uid(
        self,
        asset_uid: Tensor | None,
        n_rows: int,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Map `asset_uid [N]` to `(uid_safe [N] in 0..u_max, uid_valid [N] bool)` (`0` syncs)."""
        u_max = self.config.u_max
        if asset_uid is None:
            if n_rows > u_max:
                raise Wave6F1ContractError(
                    f"Implicit asset_uid requires N={n_rows} <= u_max={u_max}"
                )
            return (
                torch.arange(n_rows, dtype=torch.int64, device=device),
                torch.ones((n_rows,), dtype=torch.bool, device=device),
            )
        au = _validate_int_tensor(asset_uid, "asset_uid")
        if au.ndim == 2 and 1 in au.shape and int(au.numel()) == n_rows:
            au = au.reshape(n_rows)
        if au.ndim != 1 or int(au.shape[0]) != n_rows:
            raise Wave6F1ContractError(
                f"asset_uid shape mismatch: expected ({n_rows},), got {tuple(au.shape)}"
            )
        au64 = au.to(device=device, dtype=torch.int64)
        valid_u = (au64 >= 0) & (au64 < u_max)
        sentinel = torch.full_like(au64, u_max)
        uid_safe = torch.where(valid_u, au64, sentinel)
        return uid_safe, valid_u

    def read(
        self,
        x: Tensor,
        state: F1HopeAtlasState6,
        *,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        cur_day: int | None = None,
    ) -> dict[str, Tensor]:
        """Strictly causal read from `L2-Sys`, `L2-Idio`, and `L3-Crisis` (`0` host syncs).

        Fail-closed on `cur_day=None` (`#2081 [W4F1-CARBON-P0-10]`): `L3-Crisis` slots remain
        strictly masked unless an explicit integer `cur_day` proves `l3_commit_day < cur_day`!
        """
        validate_strict_fp32_fp64(x, "x")
        self._validate_state(state)
        if x.ndim != 2 or int(x.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected x shape [N, {self.d_model}], got {tuple(x.shape)}"
            )
        c_day = None if cur_day is None else _req_int(cur_day, "cur_day")
        n_a = int(x.shape[0])
        dev = x.device
        dt = x.dtype

        # Validate mask/code/uid shapes even when disabled or empty
        lut = self._fm8_lut.to(device=dev)
        pidx, legal_fm8 = _map_fm8_codes_to_pidx(fm8_codes, n_a, dev, lut)
        uid_safe, valid_uid = self._resolve_asset_uid(asset_uid, n_a, dev)
        ok = _resolve_valid_1d(n_a, dev, valid_mask, x) & legal_fm8

        if not self.enabled or n_a == 0:
            zeros_d = torch.zeros_like(x)
            zeros_n = torch.zeros((n_a,), dtype=dt, device=dev)
            return {
                "m_sys": zeros_d,
                "m_idio": zeros_d,
                "r_l3": zeros_d,
                "m_total": zeros_d,
                "l3_weights": torch.zeros((n_a, self.config.l3_slots), dtype=dt, device=dev),
                "l3_outcomes": torch.zeros((n_a, _L3_OUTCOME_DIM), dtype=dt, device=dev),
                "l3_max_sim": zeros_n,
                "l3_entropy": zeros_n,
                "idio_uncertainty": zeros_n,
            }

        with _autocast_off_ctx(dev):
            ok_idio = ok & valid_uid
            x_safe = torch.where(ok[:, None], x, torch.zeros_like(x))
            # Scale-invariant unit direction in FP64 -> immune to `1.7e38` FP32 overflow!
            x64_dir, _ = _safe_unit_norm_fp64(x_safe.to(dtype=torch.float64), dim=-1)

            # --- 1) L2-Sys Read (FP64 projection, FM-8 isolated, `0-ULP` permutation invariant) ---
            q_sys64 = self.sys_q_proj.forward_fp64(x64_dir).view(
                n_a, self.sys_num_heads, self.sys_head_dim
            )
            q_hat64, _ = _safe_unit_norm_fp64(q_sys64, dim=-1)
            l2_sys_all64 = state.l2_sys_m.to(device=dev, dtype=torch.float64)
            pidx_safe = torch.where(ok, pidx, torch.zeros_like(pidx)).clamp(0, N_FM8_PARTITIONS - 1)
            if n_a <= 512:
                m_sel64 = l2_sys_all64[pidx_safe]  # [N, H, K, D] — 9x fewer FLOPs, 0-ULP bit-exact!
                rec_all64 = torch.einsum("nhd,nhkd->nhk", q_hat64, m_sel64)
            else:
                # Cap transient FP64 gather < 135 MiB even at N=15,300, d_h=64 (0-ULP identical!)
                rec_chunks: list[Tensor] = []
                for lo in range(0, n_a, 512):
                    hi = min(lo + 512, n_a)
                    m_sel_c = l2_sys_all64[pidx_safe[lo:hi]]
                    rec_chunks.append(torch.einsum("nhd,nhkd->nhk", q_hat64[lo:hi], m_sel_c))
                rec_all64 = torch.cat(rec_chunks, dim=0)
            m_sys_out64 = torch.where(ok[:, None, None], rec_all64, torch.zeros_like(rec_all64))
            m_sys_flat64 = m_sys_out64.reshape(n_a, self.sys_inner_dim)
            m_sys64 = self.sys_out_proj.forward_fp64(m_sys_flat64) * self.sys_gamma.to(
                dtype=torch.float64
            ).clamp(-1.0, 1.0)
            m_sys = torch.where(ok[:, None], m_sys64.to(dtype=dt), torch.zeros_like(x))

            # --- 2) L2-Idio Read (FP64 canonical projection -> 0-ULP CPU BLAS invariance!) ---
            q_id64 = self.idio_q_down.forward_fp64(x64_dir)
            q_id_hat64, _ = _safe_unit_norm_fp64(q_id64, dim=-1)
            uid_gather = torch.where(
                ok_idio, uid_safe, torch.full_like(uid_safe, self.config.u_max)
            )
            a_i64 = state.l2_idio_a[uid_gather].to(dtype=torch.float64)
            b_i64 = state.l2_idio_b[uid_gather].to(dtype=torch.float64)
            en_i64 = state.l2_idio_energy[uid_gather].to(dtype=torch.float64)
            seen_i = state.l2_idio_seen[uid_gather]

            slot_active = en_i64 > 1e-12
            cos_id64 = torch.einsum("nrd,nd->nr", b_i64, q_id_hat64)
            id_w64 = _sparsemax_last_dim(
                float(self.config.idio_beta) * cos_id64, valid_slots=slot_active
            )
            rec_id_s64 = torch.einsum("nr,nrd->nd", id_w64, a_i64)
            m_idio64 = self.idio_up.forward_fp64(rec_id_s64) * self.idio_gamma.to(
                dtype=torch.float64
            ).clamp(-1.0, 1.0)
            m_idio = torch.where(
                (ok_idio & seen_i)[:, None], m_idio64.to(dtype=dt), torch.zeros_like(x)
            )

            best_id_cos = torch.where(slot_active, cos_id64, torch.zeros_like(en_i64)).amax(dim=-1)
            idio_unc = torch.where(
                ok_idio,
                torch.where(
                    seen_i,
                    (1.0 - best_id_cos).clamp(0.0, 2.0),
                    torch.ones_like(best_id_cos),
                ),
                torch.zeros_like(best_id_cos),
            ).to(dtype=dt)

            # --- 3) L3-Crisis Sparsemax Read (FAIL-CLOSED when `cur_day is None`!) ---
            q_l3_raw64 = x64_dir * self.l3_q_scale.to(dtype=torch.float64)
            q_l3_hat, _ = _safe_unit_norm_fp64(q_l3_raw64, dim=-1)
            if c_day is not None:
                slot_eligible = state.l3_occupied.to(device=dev) & (
                    state.l3_commit_day.to(device=dev) < c_day
                )
            else:
                slot_eligible = torch.zeros_like(state.l3_occupied, device=dev)

            raw_cos = torch.matmul(q_l3_hat, state.l3_keys.to(device=dev).transpose(0, 1))
            l3_logits = float(self.config.l3_beta) * raw_cos
            l3_w64 = _sparsemax_last_dim(l3_logits, valid_slots=slot_eligible[None, :])
            r_l3_raw = torch.matmul(l3_w64, state.l3_vals.to(device=dev))
            r_l3_64 = (r_l3_raw * self.l3_gamma.to(dtype=torch.float64).clamp(-1.0, 1.0)).clamp(
                -1.0e6, 1.0e6
            )
            r_l3 = torch.where(ok[:, None], r_l3_64.to(dtype=dt), torch.zeros_like(x))

            l3_out64 = torch.matmul(l3_w64, state.l3_outcomes.to(device=dev)).clamp(-1.0e6, 1.0e6)
            l3_out = torch.where(
                ok[:, None], l3_out64.to(dtype=dt), torch.zeros_like(l3_out64, dtype=dt)
            )

            masked_cos = torch.where(
                slot_eligible[None, :], raw_cos, torch.full_like(raw_cos, -1.0)
            )
            has_l3 = slot_eligible.any()
            l3_max_sim = torch.where(
                ok & has_l3,
                masked_cos.amax(dim=-1).clamp(-1.0, 1.0).to(dtype=dt),
                torch.zeros((n_a,), dtype=dt, device=dev),
            )
            p_pos = l3_w64.clamp_min(1e-18)
            ent64 = -torch.where(
                l3_w64 > 0.0, l3_w64 * torch.log(p_pos), torch.zeros_like(l3_w64)
            ).sum(dim=-1)
            ent_norm = (ent64 / math.log(float(self.config.l3_slots))).to(dtype=dt)
            l3_entropy = torch.where(ok, ent_norm, torch.zeros_like(ent_norm))

            m_total = torch.where(ok[:, None], m_sys + m_idio + r_l3, torch.zeros_like(x))

            return {
                "m_sys": m_sys,
                "m_idio": m_idio,
                "r_l3": r_l3,
                "m_total": m_total,
                "l3_weights": l3_w64.to(dtype=dt),
                "l3_outcomes": l3_out,
                "l3_max_sim": l3_max_sim,
                "l3_entropy": l3_entropy,
                "idio_uncertainty": idio_unc,
            }

    def step_matured(
        self,
        x_origin: Tensor,
        v_matured: Tensor,
        state: F1HopeAtlasState6,
        *,
        mat_day: int,
        cur_day: int,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        liquidity_weights: Tensor | None = None,
        l3_surprise_score: float | Tensor | None = None,
        l3_matured_outcome: Tensor | None = None,
        l3_origin_day: int | None = None,
        surprise_mult: float = 1.0,
        detach_state: bool = True,
    ) -> tuple[F1HopeAtlasState6, dict[str, Tensor]]:
        """Strictly causal matured update (`mat_day < cur_day`) for `L2-Sys`, `L2-Idio`, `L3`."""
        validate_strict_fp32_fp64(x_origin, "x_origin")
        validate_strict_fp32_fp64(v_matured, "v_matured")
        self._validate_state(state)
        m_day = _req_int(mat_day, "mat_day")
        c_day = _req_int(cur_day, "cur_day")
        if m_day >= c_day:
            raise Wave6F1TemporalSealError(
                f"TEMPORAL_SEAL_BREACH: matured update requires mat_day ({m_day}) "
                f"< cur_day ({c_day})"
            )
        s_mult = _req_float(surprise_mult, "surprise_mult", strict_lo=0.0, hi=4.0)
        det_st = _req_bool(detach_state, "detach_state")

        if x_origin.ndim != 2 or int(x_origin.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"x_origin shape mismatch: expected [N, {self.d_model}], "
                f"got {tuple(x_origin.shape)}"
            )
        if tuple(v_matured.shape) != tuple(x_origin.shape):
            raise Wave6F1ContractError(
                f"v_matured shape {tuple(v_matured.shape)} != x_origin {tuple(x_origin.shape)}"
            )

        cfg = self.config
        if l3_origin_day is not None:
            o_day = _req_int(l3_origin_day, "l3_origin_day")
            commit_day_val = max(m_day, o_day + cfg.l3_outcome_horizon_days)
            if commit_day_val >= c_day:
                raise Wave6F1TemporalSealError(
                    f"L3_OUTCOME_SEAL_BREACH: commit_day ({commit_day_val}) >= cur_day ({c_day})"
                )
        else:
            commit_day_val = m_day

        if l3_matured_outcome is not None:
            validate_strict_fp32_fp64(l3_matured_outcome, "l3_matured_outcome")
            if tuple(l3_matured_outcome.shape) != (_L3_OUTCOME_DIM,):
                raise Wave6F1ContractError(
                    f"l3_matured_outcome must have shape ({_L3_OUTCOME_DIM},)"
                )

        n_a = int(x_origin.shape[0])
        dev = x_origin.device
        lut = self._fm8_lut.to(device=dev)
        pidx_raw, legal_fm8_raw = _map_fm8_codes_to_pidx(fm8_codes, n_a, dev, lut)
        uid_safe_raw, valid_uid_raw = self._resolve_asset_uid(asset_uid, n_a, dev)
        ok_raw = _resolve_valid_1d(n_a, dev, valid_mask, x_origin, v_matured) & legal_fm8_raw

        if liquidity_weights is not None:
            validate_strict_fp32_fp64(liquidity_weights, "liquidity_weights")
            if liquidity_weights.ndim != 1 or int(liquidity_weights.shape[0]) != n_a:
                raise Wave6F1ContractError("liquidity_weights must have shape (N,)")

        if not self.enabled or n_a == 0:
            return state, {
                "max_contraction_norm": torch.zeros((), dtype=torch.float64, device=dev),
                "mean_snr_gate": torch.zeros((), dtype=torch.float64, device=dev),
                "l3_wrote": torch.zeros((), dtype=torch.bool, device=dev),
            }

        with _autocast_off_ctx(dev):
            if liquidity_weights is not None:
                lw64_raw = liquidity_weights.to(device=dev, dtype=torch.float64)
                ok_raw = ok_raw & torch.isfinite(lw64_raw) & (lw64_raw > 0.0)
                w_base_raw = torch.where(ok_raw, lw64_raw, torch.zeros_like(lw64_raw))
            else:
                w_base_raw = ok_raw.to(dtype=torch.float64)

            ok_idio_raw = ok_raw & valid_uid_raw
            x64_raw = torch.where(
                ok_raw[:, None],
                x_origin.to(dtype=torch.float64),
                torch.zeros((n_a, self.d_model), dtype=torch.float64, device=dev),
            )
            v64_unclamped = torch.where(
                ok_raw[:, None],
                v_matured.to(dtype=torch.float64),
                torch.zeros((n_a, self.d_model), dtype=torch.float64, device=dev),
            )
            v_row_amax = v64_unclamped.abs().amax(dim=-1, keepdim=True)
            v64_raw = torch.where(
                v_row_amax > 1.0e80,
                (v64_unclamped / v_row_amax.clamp_min(1.0e80)) * 1.0e80,
                v64_unclamped,
            )

            # --- Canonical `(uid, content_tie)` sort + zero-sync duplicate-UID deduplication ---
            # Guarantees exact `0-ULP` permutation invariance on CPU/GPU BLAS AND prevents CUDA
            # `index_put_` races on duplicate `asset_uid`s without any host sync!
            sentinel_u = torch.full_like(uid_safe_raw, cfg.u_max)
            # Valid rows without a valid uid get ordered after `0..u_max-1` at `u_max`;
            # completely invalid rows get `u_max + 1`.
            sort_uid_key = torch.where(
                ok_idio_raw,
                uid_safe_raw,
                torch.where(ok_raw, sentinel_u, sentinel_u + 1),
            )
            d_idx = torch.arange(1, self.d_model + 1, device=dev, dtype=torch.float64)
            x_tie_dir, _ = _safe_unit_norm_fp64(x64_raw, dim=-1)
            v_tie_dir, _ = _safe_unit_norm_fp64(v64_raw, dim=-1)
            tie_key = (x_tie_dir * (d_idx * 1.0e-3)).sum(dim=-1) + (
                v_tie_dir * (d_idx * 1.314159e-3)
            ).sum(dim=-1)
            perm1 = torch.argsort(tie_key, stable=True)
            perm2 = torch.argsort(sort_uid_key[perm1], stable=True)
            perm = perm1[perm2]

            x64 = x64_raw[perm]
            v64 = v64_raw[perm]
            pidx = pidx_raw[perm]
            ok = ok_raw[perm]
            ok_idio = ok_idio_raw[perm]
            uid_s = torch.where(ok_idio, uid_safe_raw[perm], sentinel_u)
            w_base = w_base_raw[perm]

            # Zero-sync prefix-sum segmented mean across duplicate valid `asset_uid` runs
            idx_n = torch.arange(n_a, device=dev, dtype=torch.int64)
            is_new_grp = torch.ones((n_a,), dtype=torch.bool, device=dev)
            if n_a > 1:
                is_new_grp[1:] = uid_s[1:] != uid_s[:-1]
            leader_idio_ok = ok_idio & is_new_grp
            leader_pos = torch.cummax(
                torch.where(is_new_grp, idx_n, torch.zeros_like(idx_n)), dim=0
            ).values
            next_starts = torch.full((n_a,), n_a, dtype=torch.int64, device=dev)
            if n_a > 1:
                next_starts[:-1] = torch.where(
                    is_new_grp[1:], idx_n[1:], torch.full_like(idx_n[1:], n_a)
                )
            grp_end = torch.cummin(next_starts.flip(0), dim=0).values.flip(0)
            grp_cnt = (grp_end - leader_pos).clamp_min(1).to(dtype=torch.float64)[:, None]

            # Scale-invariant unit directions for keys -> immune to `1.7e38` overflow!
            x64_dir, x_has_norm = _safe_unit_norm_fp64(x64, dim=-1)
            k_sys64 = self.sys_k_proj.forward_fp64(x64_dir).view(
                n_a, self.sys_num_heads, self.sys_head_dim
            )
            v_sys64 = self.sys_v_proj.forward_fp64(v64).view(
                n_a, self.sys_num_heads, self.sys_head_dim
            )

            alpha_h = cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * torch.sigmoid(
                self.alpha_logit.to(device=dev, dtype=torch.float64)
            )
            beta_h = cfg.beta_max * torch.sigmoid(
                self.beta_logit.to(device=dev, dtype=torch.float64)
            )
            theta_h = (
                cfg.theta_max
                * torch.sigmoid(self.theta_logit.to(device=dev, dtype=torch.float64))
                * s_mult
            ).clamp(0.0, cfg.theta_max)

            # --- 1) L2-Sys Update (FM-8 isolated, N_p >= 2 DoF, Post-PE Redescending Gate) ---
            om = cfg.omega_window
            nu_t = float(cfg.student_t_nu)
            y_delta = float(cfg.yaad_delta)
            tau_n = float(cfg.snr_noise_tau)
            shock_d = float(cfg.snr_shock_delta)
            m_max = float(cfg.m_max_frob)
            mom_b = float(cfg.momentum_beta)

            next_g_ring = state.omega_g_ring.clone()
            next_c_ring = state.omega_c_ring.clone()
            next_geff_ring = state.omega_geff_ring.clone()
            next_om_valid = state.omega_valid.clone()
            next_om_ptr = state.omega_ptr.clone()
            next_steps = state.l2_sys_steps.clone()

            om_ages = torch.arange(om, device=dev, dtype=torch.int64)
            slot_ids = torch.arange(om, device=dev, dtype=torch.int64)
            p_ord = torch.arange(N_FM8_PARTITIONS, device=dev, dtype=torch.int64)

            # Vectorized 9-partition FM-8 isolated L2-Sys update (0 Python loop, 0-ULP FM-8 seal!)
            valid_p = ok & (pidx >= 0) & (pidx < N_FM8_PARTITIONS)
            pidx_safe = torch.where(valid_p, pidx, torch.zeros_like(pidx)).clamp(
                0, N_FM8_PARTITIONS - 1
            )
            pm_pn = (pidx[None, :] == p_ord[:, None]) & valid_p[None, :]  # [9, N]
            n_obs_p = pm_pn.to(dtype=torch.int64).sum(dim=1)  # [9]
            w_pn = torch.where(
                pm_pn, w_base[None, :], torch.zeros((1, 1), dtype=torch.float64, device=dev)
            )
            w_sum_p = w_pn.sum(dim=1)  # [9]
            # Require >= 2 valid observations in partition for non-degenerate CSOS centering!
            has_obs_vec = (n_obs_p >= 2) & (w_sum_p > 1e-18)  # [9]
            c_pn = torch.where(
                has_obs_vec[:, None],
                w_pn / w_sum_p.clamp_min(1e-18)[:, None],
                torch.zeros_like(w_pn),
            )  # [9, N]

            k_bar = torch.einsum("pn,nhd->phd", c_pn, k_sys64)  # [9, H, d_h]
            v_bar = torch.einsum("pn,nhd->phd", c_pn, v_sys64)  # [9, H, d_h]
            has_obs_n = valid_p & has_obs_vec[pidx_safe]  # [N]
            k_c = torch.where(has_obs_n[:, None, None], k_sys64 - k_bar[pidx_safe], 0.0)
            v_c = torch.where(has_obs_n[:, None, None], v_sys64 - v_bar[pidx_safe], 0.0)
            k_hat, _ = _safe_unit_norm_fp64(k_c, dim=-1)
            # Hoisted ONCE outside partition work (was 9x redundant full-panel norm!)
            k_single_hat, _ = _safe_unit_norm_fp64(k_sys64, dim=-1)

            m_prev_all = state.l2_sys_m.to(device=dev, dtype=torch.float64)
            if n_a <= 512:
                m_sel_all = m_prev_all[pidx_safe]
                pred_p_raw = torch.einsum("nhd,nhkd->nhk", k_hat, m_sel_all)
                pred_single_raw = torch.einsum("nhd,nhkd->nhk", k_single_hat, m_sel_all)
                pred_p_all = torch.where(has_obs_n[:, None, None], pred_p_raw, 0.0)
                sys_pred_full64 = torch.where(
                    valid_p[:, None, None],
                    torch.where(has_obs_n[:, None, None], pred_p_raw, pred_single_raw),
                    0.0,
                )
            else:
                pred_p_chunks: list[Tensor] = []
                sys_pred_chunks: list[Tensor] = []
                for lo in range(0, n_a, 512):
                    hi = min(lo + 512, n_a)
                    m_sel_c = m_prev_all[pidx_safe[lo:hi]]
                    pp_c = torch.einsum("nhd,nhkd->nhk", k_hat[lo:hi], m_sel_c)
                    ps_c = torch.einsum("nhd,nhkd->nhk", k_single_hat[lo:hi], m_sel_c)
                    ho_c = has_obs_n[lo:hi, None, None]
                    vp_c = valid_p[lo:hi, None, None]
                    pred_p_chunks.append(torch.where(ho_c, pp_c, 0.0))
                    sys_pred_chunks.append(torch.where(vp_c, torch.where(ho_c, pp_c, ps_c), 0.0))
                pred_p_all = torch.cat(pred_p_chunks, dim=0)
                sys_pred_full64 = torch.cat(sys_pred_chunks, dim=0)

            pred_bar = torch.einsum("pn,nhk->phk", c_pn, pred_p_all)  # [9, H, d_h]
            err_all = torch.where(
                has_obs_n[:, None, None], v_c - (pred_p_all - pred_bar[pidx_safe]), 0.0
            )

            # Overflow-safe mean squared error `r2` (`1.7e38` safe; invariant to `d_h`!)
            err_amax = err_all.abs().amax(dim=-1, keepdim=True)
            big_err = err_amax > 1.0e120
            err_scaled = torch.where(big_err, err_all / err_amax.clamp_min(1.0), err_all)
            r2_base = err_scaled.pow(2).mean(dim=-1)
            r2 = torch.where(big_err.squeeze(-1), torch.full_like(r2_base, 1.0e240), r2_base)

            w_student = (nu_t + 1.0) / (nu_t + r2)
            w_yaad = 1.0 / (1.0 + r2 / (y_delta * y_delta))
            w_snr = (r2 / (r2 + tau_n * tau_n)) * (1.0 / (1.0 + r2 / (shock_d * shock_d)))
            # Vanishes at BOTH `r -> 0` (micro-noise) AND `r -> inf` (flash crash)!
            w_redesc = (w_student * w_yaad * w_snr).clamp(0.0, 1.0)
            c_n = torch.where(has_obs_n, w_base / w_sum_p[pidx_safe].clamp_min(1e-18), 0.0)
            omega_n = c_n[:, None] * w_redesc  # [N, H]
            pm_f = pm_pn.to(dtype=torch.float64)  # [9, N]
            geff_cur_all = torch.einsum("pn,nh->ph", pm_f, omega_n).clamp(0.0, 1.0)  # [9, H]

            snr_mean_all = torch.einsum("pn,nh->p", pm_f, c_n[:, None] * w_snr) / float(
                self.sys_num_heads
            )
            next_snr_arr = torch.where(
                has_obs_vec, snr_mean_all.to(dtype=torch.float32), state.last_surprise_snr
            )
            snr_gate_sum = torch.where(
                has_obs_vec, snr_mean_all, torch.zeros_like(snr_mean_all)
            ).sum()
            snr_gate_cnt = has_obs_vec.to(dtype=torch.float64).sum()

            # Guard `v_c * omega_n`: at `1.7e38`, `w_redesc = 1e-240`, so `1.7e38 * 1e-240 = 0`!
            vc_weighted = v_c * omega_n[:, :, None]
            vc_weighted = torch.where(
                torch.isfinite(vc_weighted), vc_weighted, torch.zeros_like(vc_weighted)
            )
            g_cur_all = torch.zeros(
                (N_FM8_PARTITIONS, self.sys_num_heads, self.sys_head_dim, self.sys_head_dim),
                dtype=torch.float64,
                device=dev,
            )
            c_cur_all = torch.zeros_like(g_cur_all)
            for lo in range(0, n_a, 256):
                hi = min(lo + 256, n_a)
                pm_c = pm_f[:, lo:hi]  # [9, c]
                kh_c = k_hat[lo:hi]  # [c, H, d_h]
                ok_k_c = omega_n[lo:hi, :, None] * kh_c  # [c, H, d_h]
                wk_c = pm_c[:, :, None, None] * ok_k_c[None, :, :, :]  # [9, c, H, d_h]
                wvc_c = pm_c[:, :, None, None] * vc_weighted[lo:hi][None, :, :, :]
                g_cur_all = g_cur_all + torch.einsum("pnhd,nhe->phde", wk_c, kh_c)
                c_cur_all = c_cur_all + torch.einsum("pnhk,nhd->phkd", wvc_c, kh_c)

            g_cur32_all = g_cur_all.clamp(-1.0e4, 1.0e4).to(dtype=torch.float32)
            c_cur32_all = c_cur_all.clamp(-1.0e6, 1.0e6).to(dtype=torch.float32)
            geff_cur32_all = geff_cur_all.to(dtype=torch.float32)

            ptr_all = state.omega_ptr  # [9]
            write_mask_all = (
                (slot_ids[:, None] == ptr_all[None, :]) & has_obs_vec[None, :]
            )  # [om, 9]
            w_mask_5d = write_mask_all[:, :, None, None, None]
            next_g_ring = torch.where(w_mask_5d, g_cur32_all[None, ...], next_g_ring)
            next_c_ring = torch.where(w_mask_5d, c_cur32_all[None, ...], next_c_ring)
            next_geff_ring = torch.where(
                write_mask_all[:, :, None], geff_cur32_all[None, ...], next_geff_ring
            )
            next_om_valid = torch.where(
                write_mask_all, torch.ones_like(next_om_valid), next_om_valid
            )
            next_om_ptr = torch.where(has_obs_vec, (ptr_all + 1) % om, ptr_all)
            next_steps = torch.where(has_obs_vec, state.l2_sys_steps + 1, state.l2_sys_steps)

            age_all = (ptr_all[None, :] - om_ages[:, None]) % om  # [om, 9]
            gamma_raw_all = (float(cfg.omega_decay) ** age_all.to(dtype=torch.float64)) * (
                next_om_valid.to(dtype=torch.float64)
            )
            gamma_norm_all = gamma_raw_all / gamma_raw_all.sum(dim=0, keepdim=True).clamp_min(1e-18)
            g_om_all = torch.einsum(
                "wp,wphde->phde", gamma_norm_all, next_g_ring.to(dtype=torch.float64)
            )
            c_om_all = torch.einsum(
                "wp,wphkd->phkd", gamma_norm_all, next_c_ring.to(dtype=torch.float64)
            )
            geff_om_all = torch.einsum(
                "wp,wph->ph", gamma_norm_all, next_geff_ring.to(dtype=torch.float64)
            )
            # Multiply post-PE step by `min(geff_cur, geff_om)` so BOTH cold & warm states
            # satisfy `lim_{r->0,inf} ||Delta M||_F = 0` on `l2_sys_m` itself (`#2072 P0-1`)!
            geff_step_all = torch.minimum(geff_cur_all, geff_om_all)
            grad_assoc = c_om_all - torch.matmul(m_prev_all, g_om_all)
            s_prev_all = state.l2_sys_s.to(device=dev, dtype=torch.float64)
            g_step_4d = geff_step_all[:, :, None, None]  # [9, H, 1, 1] in [0, 1]
            # Gate momentum update by `g_step_4d` so `10,000x` flash crashes don't overwrite `S`
            s_cand = (1.0 - (1.0 - mom_b) * g_step_4d) * s_prev_all + (
                (1.0 - mom_b) * g_step_4d
            ) * grad_assoc
            s_cand32 = s_cand.clamp(-1.0e6, 1.0e6).to(dtype=torch.float32)
            s_3d_fp32 = s_cand32.reshape(
                N_FM8_PARTITIONS * self.sys_num_heads, self.sys_head_dim, self.sys_head_dim
            )
            u_3d_fp32 = polar_express_batched_strict_fp32(s_3d_fp32, steps=cfg.polar_steps)
            u_all64 = u_3d_fp32.to(dtype=torch.float64).reshape(
                N_FM8_PARTITIONS, self.sys_num_heads, self.sys_head_dim, self.sys_head_dim
            )

            # Post-Polar-Express Redescending Magnitude Gate (`[W4F1-P0-1]` exact cure!)
            a_v = alpha_h[None, :, None, None] * g_step_4d
            b_v = beta_h[None, :, None, None] * g_step_4d
            t_v = theta_h[None, :, None, None]
            ou_scale = torch.sqrt(2.0 * alpha_h[None, :, None, None])
            m_decayed = (1.0 - a_v) * (m_prev_all - b_v * torch.matmul(m_prev_all, g_om_all))
            m_cand = m_decayed + (t_v * ou_scale * g_step_4d) * u_all64
            frob = torch.sqrt(m_cand.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-24)
            m_proj = m_cand * (m_max / frob.clamp_min(m_max))

            # Zero-sync finiteness latch guard (`[W4F1-CARBON-P0-9]`)
            m_fin = torch.isfinite(m_proj).all(dim=-1, keepdim=True).all(dim=-2, keepdim=True)
            s_fin = torch.isfinite(s_cand32).all(dim=-1, keepdim=True).all(dim=-2, keepdim=True)
            ho_4d = has_obs_vec[:, None, None, None]
            next_m = torch.where(ho_4d & m_fin, m_proj, m_prev_all)
            next_s = torch.where(ho_4d & s_fin, s_cand32, state.l2_sys_s)
            next_delta = torch.where(
                ho_4d & m_fin,
                (next_m - m_prev_all).to(dtype=torch.float32),
                state.l2_sys_last_delta,
            )
            max_contraction = (1.0 - alpha_h).amax()

            # --- 2) L2-Idio Update (Zero-Sync Segmented Hillis-Steele Scan, 0 Cross-UID Bleed) ---
            sys_read_back64 = self.sys_out_proj.forward_fp64(
                sys_pred_full64.reshape(n_a, self.sys_inner_dim)
            ).detach()
            x_idio_in64 = torch.where(ok_idio[:, None], x64_dir, 0.0)
            v_idio_res_row64 = torch.where(ok_idio[:, None], v64 - sys_read_back64, 0.0)
            k_id_raw64 = torch.where(
                ok_idio[:, None], self.idio_k_down.forward_fp64(x_idio_in64), 0.0
            )
            v_id_raw64 = torch.where(
                ok_idio[:, None], self.idio_v_down.forward_fp64(v_idio_res_row64), 0.0
            )

            kv_acc = torch.cat((k_id_raw64, v_id_raw64), dim=-1)
            hs_step = 1
            while hs_step < n_a:
                same = (
                    (uid_s[hs_step:] == uid_s[:-hs_step]) & ok_idio[hs_step:] & ok_idio[:-hs_step]
                )
                shifted = torch.where(
                    same[:, None], kv_acc[:-hs_step], torch.zeros_like(kv_acc[:-hs_step])
                )
                kv_acc = torch.cat((kv_acc[:hs_step], kv_acc[hs_step:] + shifted), dim=0)
                hs_step <<= 1

            tail_pos = (grp_end - 1).clamp(0, max(n_a - 1, 0))
            kv_dedup64 = kv_acc[tail_pos] / grp_cnt
            d_sub = cfg.idio_subspace_dim
            k_id64 = kv_dedup64[:, :d_sub]
            v_id_s64 = kv_dedup64[:, d_sub:]
            k_id_hat64, _ = _safe_unit_norm_fp64(k_id64, dim=-1)

            uid_write = torch.where(leader_idio_ok, uid_s, sentinel_u)
            a_old64 = state.l2_idio_a[uid_write].to(dtype=torch.float64)
            b_old64 = state.l2_idio_b[uid_write].to(dtype=torch.float64)
            en_old64 = state.l2_idio_energy[uid_write].to(dtype=torch.float64)

            slot_act = en_old64 > 1e-12
            cos_slots = torch.einsum("nrd,nd->nr", b_old64, k_id_hat64)
            id_w = _sparsemax_last_dim(float(cfg.idio_beta) * cos_slots, valid_slots=slot_act)
            pred_id_s = torch.einsum("nr,nrd->nd", id_w, a_old64)
            err_id64 = v_id_s64 - pred_id_s

            # Overflow-safe FP64 redescending Student-t clipping (`1.7e38` -> `0.0`, zero `Inf*0`!)
            err_id_amax = err_id64.abs().amax(dim=-1, keepdim=True)
            big_eid = err_id_amax > 1.0e120
            err_id_sc = torch.where(big_eid, err_id64 / err_id_amax.clamp_min(1.0), err_id64)
            err_id_r2 = err_id_sc.pow(2).sum(dim=-1, keepdim=True)
            err_id_clipped = torch.where(
                big_eid,
                torch.zeros_like(err_id64),
                err_id64 * ((nu_t + 1.0) / (nu_t + err_id_r2)),
            )

            cos_masked = torch.where(slot_act, cos_slots, torch.full_like(cos_slots, -2.0))
            best_cos, best_slot = cos_masked.max(dim=-1)
            min_en_slot = en_old64.argmin(dim=-1)
            use_match = best_cos >= float(cfg.idio_merge_cos)
            target_slot = torch.where(use_match, best_slot, min_en_slot)
            slot_onehot = F.one_hot(target_slot, num_classes=cfg.idio_rank).to(dtype=torch.float64)

            lr_id = float(cfg.idio_lr)
            dec_id = float(cfg.idio_decay)
            a_merge = (1.0 - dec_id) * a_old64 + lr_id * err_id_clipped[:, None, :]
            b_merge_raw = (1.0 - dec_id) * b_old64 + lr_id * k_id_hat64[:, None, :]
            b_merge, _ = _safe_unit_norm_fp64(b_merge_raw, dim=-1)

            v_id_amax = v_id_s64.abs().amax(dim=-1, keepdim=True)
            big_vid = v_id_amax > 1.0e120
            v_id_sc = torch.where(big_vid, v_id_s64 / v_id_amax.clamp_min(1.0), v_id_s64)
            v_id_r2 = v_id_sc.pow(2).sum(dim=-1, keepdim=True)
            v_fresh64 = torch.where(
                big_vid,
                torch.zeros_like(v_id_s64),
                v_id_s64 * ((nu_t + 1.0) / (nu_t + v_id_r2 * 0.05 + 1e-12)).clamp_max(1.0),
            )
            a_new_cand = torch.where(use_match[:, None, None], a_merge, v_fresh64[:, None, :])
            b_new_cand = torch.where(use_match[:, None, None], b_merge, k_id_hat64[:, None, :])

            sel_3d = slot_onehot[:, :, None]
            a_upd64 = torch.where(sel_3d > 0.5, a_new_cand, (1.0 - dec_id) * a_old64)
            # Bound FP32 slot vector norm cleanly below `_IDIO_A_MAX_NORM`
            a_nrm = torch.sqrt(a_upd64.pow(2).sum(dim=-1, keepdim=True) + 1e-24)
            a_upd64 = a_upd64 * (_IDIO_A_MAX_NORM / a_nrm.clamp_min(_IDIO_A_MAX_NORM))
            b_upd64 = torch.where(sel_3d > 0.5, b_new_cand, b_old64)
            en_new_val = torch.sqrt(a_upd64.pow(2).sum(dim=-1) + 1e-24)
            en_upd64 = torch.where(
                slot_onehot > 0.5, en_new_val.clamp_min(1e-3), (1.0 - dec_id) * en_old64
            )

            a_upd32 = a_upd64.to(dtype=torch.float32)
            b_upd32 = b_upd64.to(dtype=torch.float32)
            en_upd32 = en_upd64.clamp_max(_IDIO_A_MAX_NORM).to(dtype=torch.float32)
            idio_fin = (
                torch.isfinite(a_upd32).flatten(1).all(dim=1)
                & torch.isfinite(b_upd32).flatten(1).all(dim=1)
                & torch.isfinite(en_upd32).all(dim=1)
            )
            write_ok = leader_idio_ok & idio_fin

            next_idio_a = state.l2_idio_a.clone()
            next_idio_b = state.l2_idio_b.clone()
            next_idio_en = state.l2_idio_energy.clone()
            next_idio_seen = state.l2_idio_seen.clone()

            a_prev32 = state.l2_idio_a[uid_write]
            b_prev32 = state.l2_idio_b[uid_write]
            en_prev32 = state.l2_idio_energy[uid_write]
            next_idio_a[uid_write] = torch.where(write_ok[:, None, None], a_upd32, a_prev32)
            next_idio_b[uid_write] = torch.where(write_ok[:, None, None], b_upd32, b_prev32)
            next_idio_en[uid_write] = torch.where(write_ok[:, None], en_upd32, en_prev32)
            next_idio_seen[uid_write] = torch.where(
                write_ok, torch.ones_like(write_ok), state.l2_idio_seen[uid_write]
            )
            next_idio_a[cfg.u_max].zero_()
            next_idio_b[cfg.u_max].zero_()
            next_idio_en[cfg.u_max].zero_()
            next_idio_seen[cfg.u_max] = False

            # --- 3) L3-Crisis Immortal Top-16 Bank Update (Zero-Norm Key Guard + Zero H2D Sync) ---
            next_l3_k = state.l3_keys.clone()
            next_l3_v = state.l3_vals.clone()
            next_l3_s = state.l3_surprise.clone()
            next_l3_c = state.l3_counts.clone()
            next_l3_occ = state.l3_occupied.clone()
            next_l3_out = state.l3_outcomes.clone()
            next_l3_day = state.l3_commit_day.clone()

            w_all = w_base / w_base.sum().clamp_min(1e-18)
            any_valid = (w_base.sum() > 1e-18) & (ok & x_has_norm).any()
            q_scale64 = self.l3_q_scale.detach().to(device=dev, dtype=torch.float64)
            k_macro_raw = torch.einsum("n,nd->d", w_all, x64_dir) * q_scale64
            k_macro, k_macro_nz = _safe_unit_norm_fp64(k_macro_raw, dim=-1, eps=1e-6)
            v_macro_raw = torch.einsum("n,nd->d", w_all, v64)
            v_macro_amax = v_macro_raw.abs().amax()
            v_macro = torch.where(
                v_macro_amax > 1.0e6,
                (v_macro_raw / v_macro_amax.clamp_min(1.0e6)) * 1.0e6,
                v_macro_raw,
            )

            if l3_surprise_score is None:
                diff_vk = v_macro - k_macro
                l3_s_val = torch.sqrt(diff_vk.pow(2).sum() + 1e-12)
            elif isinstance(l3_surprise_score, Tensor):
                validate_strict_fp32_fp64(l3_surprise_score, "l3_surprise_score")
                l3_s_val = l3_surprise_score.to(device=dev, dtype=torch.float64).reshape(())
            else:
                s_float = _req_float(l3_surprise_score, "l3_surprise_score", lo=0.0)
                l3_s_val = k_macro.new_full((), s_float)

            if l3_matured_outcome is not None:
                out_vec64 = torch.where(
                    torch.isfinite(l3_matured_outcome),
                    l3_matured_outcome.to(device=dev, dtype=torch.float64),
                    torch.zeros((_L3_OUTCOME_DIM,), dtype=torch.float64, device=dev),
                ).clamp(-1.0e6, 1.0e6)
            else:
                out_vec64 = torch.zeros((_L3_OUTCOME_DIM,), dtype=torch.float64, device=dev)

            # Require non-zero macro key norm (`k_macro_nz`) so dead zero keys NEVER enter Top-16!
            passes_surprise = (
                any_valid
                & k_macro_nz
                & torch.isfinite(v_macro).all()
                & torch.isfinite(l3_s_val)
                & (l3_s_val >= float(cfg.l3_surprise_threshold))
            )

            m_l3 = cfg.l3_slots
            l3_keys_cur = state.l3_keys.to(device=dev)
            l3_occ_cur = state.l3_occupied.to(device=dev)
            l3_surp_cur = state.l3_surprise.to(device=dev)
            cos_l3 = torch.matmul(l3_keys_cur, k_macro)
            cos_l3_occ = torch.where(l3_occ_cur, cos_l3, torch.full_like(cos_l3, -2.0))
            best_l3_cos, best_l3_idx = cos_l3_occ.max(dim=0)
            do_merge = passes_surprise & (best_l3_cos >= float(cfg.l3_merge_cos))

            has_empty = (~l3_occ_cur).any()
            slot_ord = torch.arange(m_l3, device=dev, dtype=torch.int64)
            empty_idx = torch.where(~l3_occ_cur, slot_ord, torch.full_like(slot_ord, m_l3)).argmin()

            k_prot = cfg.l3_protected_top_k
            _, prot_indices = torch.topk(
                torch.where(l3_occ_cur, l3_surp_cur, torch.full_like(l3_surp_cur, -1.0)),
                k=k_prot,
                dim=0,
            )
            prot_mask = torch.zeros((m_l3,), dtype=torch.bool, device=dev).scatter_(
                0, prot_indices, True
            )

            gram_l3 = torch.matmul(l3_keys_cur, l3_keys_cur.transpose(0, 1))
            eye_l3 = torch.eye(m_l3, dtype=torch.bool, device=dev)
            max_off_cos = torch.where(eye_l3, torch.full_like(gram_l3, -2.0), gram_l3).amax(dim=-1)
            surp_norm = l3_surp_cur / l3_surp_cur.amax().clamp_min(1e-6)
            evict_score = max_off_cos - 0.5 * surp_norm
            evict_score = torch.where(prot_mask, torch.full_like(evict_score, -1e9), evict_score)
            evict_idx = evict_score.argmax()

            novel_slot_idx = torch.where(has_empty, empty_idx, evict_idx)
            chosen_slot = torch.where(do_merge, best_l3_idx, novel_slot_idx)
            slot_sel = (slot_ord == chosen_slot) & passes_surprise

            cnt_old = state.l3_counts.to(device=dev)
            zeta_merge = 1.0 / (cnt_old + 1.0)
            k_merged_raw = (1.0 - zeta_merge[:, None]) * l3_keys_cur + zeta_merge[
                :, None
            ] * k_macro[None, :]
            k_merged, k_m_nz = _safe_unit_norm_fp64(k_merged_raw, dim=-1, eps=1e-6)
            k_merged = torch.where(k_m_nz[:, None], k_merged, l3_keys_cur)
            v_merged = (1.0 - zeta_merge[:, None]) * state.l3_vals.to(device=dev) + zeta_merge[
                :, None
            ] * v_macro[None, :]
            out_merged = (1.0 - zeta_merge[:, None]) * state.l3_outcomes.to(
                device=dev
            ) + zeta_merge[:, None] * out_vec64[None, :]
            s_merged = torch.maximum(l3_surp_cur, l3_s_val)
            c_merged = cnt_old + 1.0

            k_cand = torch.where(do_merge, k_merged, k_macro[None, :].expand(m_l3, -1))
            v_cand = torch.where(do_merge, v_merged, v_macro[None, :].expand(m_l3, -1))
            out_cand = torch.where(do_merge, out_merged, out_vec64[None, :].expand(m_l3, -1))
            s_cand_l3 = torch.where(do_merge, s_merged, l3_s_val.expand(m_l3))
            c_cand_l3 = torch.where(do_merge, c_merged, torch.ones_like(cnt_old))
            day_cand = torch.full((m_l3,), commit_day_val, dtype=torch.int64, device=dev)

            next_l3_k = torch.where(slot_sel[:, None], k_cand, next_l3_k)
            next_l3_v = torch.where(slot_sel[:, None], v_cand, next_l3_v)
            next_l3_out = torch.where(slot_sel[:, None], out_cand, next_l3_out)
            next_l3_s = torch.where(slot_sel, s_cand_l3, next_l3_s)
            next_l3_c = torch.where(slot_sel, c_cand_l3, next_l3_c)
            next_l3_occ = torch.where(slot_sel, torch.ones_like(next_l3_occ), next_l3_occ)
            next_l3_day = torch.where(slot_sel, day_cand, next_l3_day)

            def _maybe_det(t: Tensor) -> Tensor:
                return t.detach() if det_st else t

            next_state = F1HopeAtlasState6(
                l2_sys_m=_maybe_det(next_m),
                l2_sys_s=_maybe_det(next_s),
                l2_sys_last_delta=_maybe_det(next_delta),
                omega_g_ring=_maybe_det(next_g_ring),
                omega_c_ring=_maybe_det(next_c_ring),
                omega_geff_ring=_maybe_det(next_geff_ring),
                omega_valid=_maybe_det(next_om_valid),
                omega_ptr=next_om_ptr.detach(),
                l2_sys_steps=next_steps.detach(),
                l2_idio_a=_maybe_det(next_idio_a),
                l2_idio_b=_maybe_det(next_idio_b),
                l2_idio_energy=_maybe_det(next_idio_en),
                l2_idio_seen=next_idio_seen.detach(),
                l3_keys=_maybe_det(next_l3_k),
                l3_vals=_maybe_det(next_l3_v),
                l3_surprise=_maybe_det(next_l3_s),
                l3_counts=_maybe_det(next_l3_c),
                l3_occupied=next_l3_occ.detach(),
                l3_outcomes=_maybe_det(next_l3_out),
                l3_commit_day=next_l3_day.detach(),
                last_surprise_snr=_maybe_det(next_snr_arr),
            )
            stats = {
                "max_contraction_norm": max_contraction.detach(),
                "mean_snr_gate": (snr_gate_sum / snr_gate_cnt.clamp_min(1.0)).detach(),
                "l3_wrote": passes_surprise.detach(),
            }
            return next_state, stats

    def step_l3_crisis_only(
        self,
        k_macro_in: Tensor,
        v_macro_in: Tensor,
        state: F1HopeAtlasState6,
        *,
        mat_day: int,
        cur_day: int,
        surprise_score: float | Tensor,
        matured_outcome: Tensor | None = None,
        origin_day: int | None = None,
    ) -> tuple[F1HopeAtlasState6, Tensor]:
        """Lightweight causal `L3-Crisis` bank step (`mat_day < cur_day`, `0` host syncs)."""
        validate_strict_fp32_fp64(k_macro_in, "k_macro_in")
        validate_strict_fp32_fp64(v_macro_in, "v_macro_in")
        self._validate_state(state)
        m_day = _req_int(mat_day, "mat_day")
        c_day = _req_int(cur_day, "cur_day")
        if m_day >= c_day:
            raise Wave6F1TemporalSealError(
                f"TEMPORAL_SEAL_BREACH: mat_day ({m_day}) >= cur_day ({c_day})"
            )
        if tuple(k_macro_in.shape) != (self.d_model,) or tuple(v_macro_in.shape) != (self.d_model,):
            raise Wave6F1ContractError(f"Expected 1D ({self.d_model},) macro vectors")
        cfg = self.config
        if origin_day is not None:
            o_day = _req_int(origin_day, "origin_day")
            commit_day_val = max(m_day, o_day + cfg.l3_outcome_horizon_days)
            if commit_day_val >= c_day:
                raise Wave6F1TemporalSealError(
                    f"L3_OUTCOME_SEAL_BREACH: commit_day ({commit_day_val}) >= cur_day ({c_day})"
                )
        else:
            commit_day_val = m_day

        if matured_outcome is not None:
            validate_strict_fp32_fp64(matured_outcome, "matured_outcome")
            if tuple(matured_outcome.shape) != (_L3_OUTCOME_DIM,):
                raise Wave6F1ContractError(
                    f"matured_outcome must have shape ({_L3_OUTCOME_DIM},), "
                    f"got {tuple(matured_outcome.shape)}"
                )

        dev = k_macro_in.device
        if not self.enabled:
            return state, torch.zeros((), dtype=torch.bool, device=dev)

        with _autocast_off_ctx(dev):
            if isinstance(surprise_score, Tensor):
                validate_strict_fp32_fp64(surprise_score, "surprise_score")
                l3_s_val = surprise_score.to(device=dev, dtype=torch.float64).reshape(())
            else:
                s_py = _req_float(surprise_score, "surprise_score", lo=0.0)
                if s_py < float(cfg.l3_surprise_threshold):
                    return state, torch.zeros((), dtype=torch.bool, device=dev)
                l3_s_val = state.l3_keys.new_full((), s_py)

            fin_kv = torch.isfinite(k_macro_in).all() & torch.isfinite(v_macro_in).all()
            q_scale64 = self.l3_q_scale.detach().to(device=dev, dtype=torch.float64)
            k_in_dir, k_in_nz = _safe_unit_norm_fp64(
                torch.where(fin_kv, k_macro_in.to(device=dev, dtype=torch.float64), 0.0),
                dim=-1,
                eps=1e-6,
            )
            k_macro, k_nz = _safe_unit_norm_fp64(k_in_dir * q_scale64, dim=-1, eps=1e-6)
            v_macro_raw = torch.where(fin_kv, v_macro_in.to(device=dev, dtype=torch.float64), 0.0)
            v_macro_amax = v_macro_raw.abs().amax()
            v_macro = torch.where(
                v_macro_amax > 1.0e6,
                (v_macro_raw / v_macro_amax.clamp_min(1.0e6)) * 1.0e6,
                v_macro_raw,
            )

            passes = (
                fin_kv
                & k_in_nz
                & k_nz
                & torch.isfinite(l3_s_val)
                & (l3_s_val >= float(cfg.l3_surprise_threshold))
            )

            if matured_outcome is not None:
                out_vec64 = torch.where(
                    torch.isfinite(matured_outcome),
                    matured_outcome.to(device=dev, dtype=torch.float64),
                    torch.zeros((_L3_OUTCOME_DIM,), dtype=torch.float64, device=dev),
                ).clamp(-1.0e6, 1.0e6)
            else:
                out_vec64 = torch.zeros((_L3_OUTCOME_DIM,), dtype=torch.float64, device=dev)

            m_l3 = cfg.l3_slots
            l3_keys_cur = state.l3_keys.to(device=dev)
            l3_occ_cur = state.l3_occupied.to(device=dev)
            l3_surp_cur = state.l3_surprise.to(device=dev)
            cos_l3 = torch.matmul(l3_keys_cur, k_macro)
            cos_l3_occ = torch.where(l3_occ_cur, cos_l3, torch.full_like(cos_l3, -2.0))
            best_l3_cos, best_l3_idx = cos_l3_occ.max(dim=0)
            do_merge = passes & (best_l3_cos >= float(cfg.l3_merge_cos))

            has_empty = (~l3_occ_cur).any()
            slot_ord = torch.arange(m_l3, device=dev, dtype=torch.int64)
            empty_idx = torch.where(~l3_occ_cur, slot_ord, torch.full_like(slot_ord, m_l3)).argmin()

            _, prot_indices = torch.topk(
                torch.where(l3_occ_cur, l3_surp_cur, torch.full_like(l3_surp_cur, -1.0)),
                k=cfg.l3_protected_top_k,
                dim=0,
            )
            prot_mask = torch.zeros((m_l3,), dtype=torch.bool, device=dev).scatter_(
                0, prot_indices, True
            )
            gram_l3 = torch.matmul(l3_keys_cur, l3_keys_cur.transpose(0, 1))
            eye_l3 = torch.eye(m_l3, dtype=torch.bool, device=dev)
            max_off_cos = torch.where(eye_l3, torch.full_like(gram_l3, -2.0), gram_l3).amax(dim=-1)
            surp_norm = l3_surp_cur / l3_surp_cur.amax().clamp_min(1e-6)
            evict_score = max_off_cos - 0.5 * surp_norm
            evict_score = torch.where(prot_mask, torch.full_like(evict_score, -1e9), evict_score)
            evict_idx = evict_score.argmax()

            chosen_slot = torch.where(
                do_merge, best_l3_idx, torch.where(has_empty, empty_idx, evict_idx)
            )
            slot_sel = (slot_ord == chosen_slot) & passes

            cnt_old = state.l3_counts.to(device=dev)
            zeta = 1.0 / (cnt_old + 1.0)
            k_m_raw = (1.0 - zeta[:, None]) * l3_keys_cur + zeta[:, None] * k_macro[None, :]
            k_m, km_nz = _safe_unit_norm_fp64(k_m_raw, dim=-1, eps=1e-6)
            k_m = torch.where(km_nz[:, None], k_m, l3_keys_cur)
            v_m = (1.0 - zeta[:, None]) * state.l3_vals.to(device=dev) + zeta[:, None] * v_macro[
                None, :
            ]
            o_m = (1.0 - zeta[:, None]) * state.l3_outcomes.to(device=dev) + zeta[
                :, None
            ] * out_vec64[None, :]

            next_state = F1HopeAtlasState6(
                l2_sys_m=state.l2_sys_m,
                l2_sys_s=state.l2_sys_s,
                l2_sys_last_delta=state.l2_sys_last_delta,
                omega_g_ring=state.omega_g_ring,
                omega_c_ring=state.omega_c_ring,
                omega_geff_ring=state.omega_geff_ring,
                omega_valid=state.omega_valid,
                omega_ptr=state.omega_ptr,
                l2_sys_steps=state.l2_sys_steps,
                l2_idio_a=state.l2_idio_a,
                l2_idio_b=state.l2_idio_b,
                l2_idio_energy=state.l2_idio_energy,
                l2_idio_seen=state.l2_idio_seen,
                l3_keys=torch.where(
                    slot_sel[:, None],
                    torch.where(do_merge, k_m, k_macro[None, :].expand(m_l3, -1)),
                    l3_keys_cur,
                ),
                l3_vals=torch.where(
                    slot_sel[:, None],
                    torch.where(do_merge, v_m, v_macro[None, :].expand(m_l3, -1)),
                    state.l3_vals.to(device=dev),
                ),
                l3_surprise=torch.where(
                    slot_sel,
                    torch.where(
                        do_merge, torch.maximum(l3_surp_cur, l3_s_val), l3_s_val.expand(m_l3)
                    ),
                    l3_surp_cur,
                ),
                l3_counts=torch.where(
                    slot_sel,
                    torch.where(do_merge, cnt_old + 1.0, torch.ones_like(cnt_old)),
                    cnt_old,
                ),
                l3_occupied=torch.where(slot_sel, torch.ones_like(l3_occ_cur), l3_occ_cur),
                l3_outcomes=torch.where(
                    slot_sel[:, None],
                    torch.where(do_merge, o_m, out_vec64[None, :].expand(m_l3, -1)),
                    state.l3_outcomes.to(device=dev),
                ),
                l3_commit_day=torch.where(
                    slot_sel,
                    torch.full((m_l3,), commit_day_val, dtype=torch.int64, device=dev),
                    state.l3_commit_day.to(device=dev),
                ),
                last_surprise_snr=state.last_surprise_snr,
            )
            return next_state, passes.detach()


# ---------------------------------------------------------------------------
# 2. Component 2: `Causal-BiMAC` + `DiffAttn-V2 / Qwen3-G1` + Dual-Clock CT-RoPE
#                 + Awakened 3-Mem JEPA Coupler + Delayed Maturation Queue
# ---------------------------------------------------------------------------


def build_causal_bimac_mask(
    n_prefix: int,
    seg_len: int,
    *,
    device: torch.device | None = None,
) -> Tensor:
    """Build exact `[T, T]` (`T = n_prefix + 2*seg_len`) bool allowed-attention mask `A_BiMAC`."""
    np_i = _req_int(n_prefix, "n_prefix", lo=0, hi=256)
    sl_i = _req_int(seg_len, "seg_len", lo=1, hi=4096)
    dev = torch.device("cpu") if device is None else device
    t_tot = np_i + 2 * sl_i
    allowed = torch.zeros((t_tot, t_tot), dtype=torch.bool, device=dev)
    if np_i > 0:
        tri_p = torch.tril(torch.ones((np_i, np_i), dtype=torch.bool, device=dev))
        allowed[:np_i, :np_i] = tri_p
        allowed[np_i : np_i + sl_i, :np_i] = True
        allowed[np_i + sl_i :, :np_i] = True
    tri_l = torch.tril(torch.ones((sl_i, sl_i), dtype=torch.bool, device=dev))
    allowed[np_i : np_i + sl_i, np_i : np_i + sl_i] = tri_l
    allowed[np_i + sl_i :, np_i : np_i + sl_i] = tri_l
    allowed[np_i + sl_i :, np_i + sl_i :] = tri_l
    return allowed


def _normalize_clock_2d(
    clk: Tensor | None,
    b_sz: int,
    l_len: int,
    device: torch.device,
    name: str,
    *,
    bar_ok: Tensor | None = None,
) -> Tensor:
    """Validate & double-`where` sanitize 2D clock `[B, L]` (`[B, L, 1]` allowed) in FP64."""
    if clk is None:
        base = torch.ones((b_sz, l_len), dtype=torch.float64, device=device)
        return torch.where(bar_ok, base, torch.zeros_like(base)) if bar_ok is not None else base
    validate_strict_fp32_fp64(clk, name)
    if clk.ndim == 3 and tuple(clk.shape) == (b_sz, l_len, 1):
        c2 = clk.squeeze(-1)
    elif clk.ndim == 2 and tuple(clk.shape) == (b_sz, l_len):
        c2 = clk
    else:
        raise Wave6F1ContractError(
            f"{name} shape mismatch: expected ({b_sz}, {l_len}), got {tuple(clk.shape)}"
        )
    c64 = c2.to(device=device, dtype=torch.float64)
    fin = torch.isfinite(c64) if bar_ok is None else (bar_ok & torch.isfinite(c64))
    clean = torch.where(fin, c64, torch.zeros_like(c64)).clamp_min(0.0)
    return clean


class DualClockCTRoPE6(nn.Module):
    """Dual-Clock (`log(1 + dt_cal)`, `dtau_vol`) Continuous-Time Rotary Embedding (`FP32/FP64`)."""

    def __init__(self, rot_dim: int, *, base: float = 10000.0) -> None:
        super().__init__()
        rd = _req_int(rot_dim, "rot_dim", lo=4)
        if rd % 2 != 0:
            raise Wave6F1ContractError(f"rot_dim must be even for RoPE, got {rd}")
        self.rot_dim = rd
        n_pairs = rd // 2
        self.n_cal_pairs = max(1, n_pairs // 2)
        self.n_vol_pairs = n_pairs - self.n_cal_pairs
        inv_cal = 1.0 / (
            float(base)
            ** (
                torch.arange(0, self.n_cal_pairs, dtype=torch.float64)
                / float(max(1, self.n_cal_pairs))
            )
        )
        inv_vol = 1.0 / (
            float(base)
            ** (
                torch.arange(0, max(1, self.n_vol_pairs), dtype=torch.float64)
                / float(max(1, self.n_vol_pairs))
            )
        )
        self.register_buffer("inv_freq_cal", inv_cal, persistent=False)
        self.register_buffer("inv_freq_vol", inv_vol[: self.n_vol_pairs], persistent=False)

    def _apply(self, fn: Any) -> DualClockCTRoPE6:
        """Preserve bit-exact 53-bit FP64 rotary buffers across `.float()` / `.to(float32)`."""
        orig_cal = self.inv_freq_cal
        orig_vol = self.inv_freq_vol
        super()._apply(fn)
        self.inv_freq_cal = orig_cal.to(device=self.inv_freq_cal.device, dtype=torch.float64)
        self.inv_freq_vol = orig_vol.to(device=self.inv_freq_vol.device, dtype=torch.float64)
        return self

    def compute_cos_sin(
        self,
        b_sz: int,
        l_len: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        bar_ok: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute dual-clock FP64 rotary `(cos_a, sin_a)` once for reuse across Q/K slices."""
        with _autocast_off_ctx(device):
            step_cal = _normalize_clock_2d(dt_cal, b_sz, l_len, device, "dt_cal", bar_ok=bar_ok)
            step_vol = _normalize_clock_2d(dtau_vol, b_sz, l_len, device, "dtau_vol", bar_ok=bar_ok)

            phi_cal = torch.cumsum(torch.log1p(step_cal), dim=-1)
            phi_vol = torch.cumsum(step_vol, dim=-1)

            inv_cal64 = self.inv_freq_cal.to(device=device, dtype=torch.float64)
            ang_cal = phi_cal[:, None, :, None] * inv_cal64[None, None, None, :]
            if self.n_vol_pairs > 0:
                inv_vol64 = self.inv_freq_vol.to(device=device, dtype=torch.float64)
                ang_vol = phi_vol[:, None, :, None] * inv_vol64[None, None, None, :]
                angles = torch.cat((ang_cal, ang_vol), dim=-1)
            else:
                angles = ang_cal

            return torch.cos(angles).to(dtype=dtype), torch.sin(angles).to(dtype=dtype)

    @staticmethod
    def apply_with_cos_sin(x: Tensor, cos_a: Tensor, sin_a: Tensor) -> Tensor:
        """Apply precomputed `(cos_a, sin_a)` rotation to `x: [B, H, L, rot_dim]` (0-ULP exact!)."""
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos_a - x_odd * sin_a
        out_odd = x_even * sin_a + x_odd * cos_a
        return torch.stack((out_even, out_odd), dim=-1).reshape_as(x)

    def apply_rotary(
        self,
        x: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        bar_ok: Tensor | None = None,
    ) -> Tensor:
        """Apply continuous dual-clock RoPE to `x: [B, H, L, rot_dim]`."""
        validate_strict_fp32_fp64(x, "rope_x")
        if x.ndim != 4 or int(x.shape[-1]) != self.rot_dim:
            raise Wave6F1ContractError(f"Expected [B, H, L, {self.rot_dim}], got {tuple(x.shape)}")
        b_sz, _, l_len, _ = x.shape
        cos_a, sin_a = self.compute_cos_sin(
            b_sz, l_len, x.device, x.dtype, dt_cal=dt_cal, dtau_vol=dtau_vol, bar_ok=bar_ok
        )
        return self.apply_with_cos_sin(x, cos_a, sin_a)


@dataclass(frozen=True)
class F1CausalBiMACConfig6:
    """Configuration for `F1CausalBiMACBlock6` (decoupled `attn_head_dim` safe for ANY `D`!)."""

    d_model: int = 256
    attn_heads: int | None = None
    attn_head_dim: int = 64
    n_prefix_tokens: int = 4
    softcap: float = 30.0
    lambda_init: float = 0.25
    gate_bottleneck_dim: int | None = None
    gamma_mem_max: float = 0.50
    residual_scale: float = 1.0
    family: str = FAMILY_CODE
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_f1_standalone(self.family)
        _req_int(self.d_model, "d_model", lo=16)
        _req_int(self.attn_head_dim, "attn_head_dim", lo=8, hi=128)
        if self.attn_head_dim % 4 != 0:
            raise Wave6F1ContractError(
                f"attn_head_dim must be divisible by 4 (DiffAttn-V2 twin heads + RoPE), "
                f"got {self.attn_head_dim}"
            )
        if self.attn_heads is not None:
            _req_int(self.attn_heads, "attn_heads", lo=1, hi=128)
        _req_int(self.n_prefix_tokens, "n_prefix_tokens", lo=1, hi=64)
        _req_float(self.softcap, "softcap", strict_lo=0.0, hi=100.0)
        _req_float(self.lambda_init, "lambda_init", strict_lo=0.0, strict_hi=1.0)
        if self.gate_bottleneck_dim is not None:
            _req_int(self.gate_bottleneck_dim, "gate_bottleneck_dim", lo=8, hi=512)
        _req_float(self.gamma_mem_max, "gamma_mem_max", strict_lo=0.0, hi=1.0)
        _req_float(self.residual_scale, "residual_scale", strict_lo=0.0, hi=2.0)
        _req_bool(self.enabled, "enabled")


class F1CausalBiMACBlock6(nn.Module):
    """Strictly Causal `Causal-BiMAC` + `DiffAttn-V2 / Qwen3-G1` + Dual-Clock CT-RoPE Block."""

    family_id: str = FAMILY_CODE

    def __init__(
        self,
        config: F1CausalBiMACConfig6 | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        cfg = F1CausalBiMACConfig6() if config is None else config
        self.config = cfg
        self.d_model = cfg.d_model
        self.attn_head_dim = cfg.attn_head_dim
        if cfg.attn_heads is None:
            self.attn_heads = max(2, min(16, self.d_model // self.attn_head_dim))
        else:
            self.attn_heads = cfg.attn_heads
        self.inner_dim = self.attn_heads * self.attn_head_dim
        self.half_head_dim = self.attn_head_dim // 2
        self.n_prefix = cfg.n_prefix_tokens
        self.enabled = cfg.enabled

        self.prefix_tokens = nn.Parameter(
            torch.randn((self.n_prefix, self.d_model), dtype=dtype)
            * (1.0 / math.sqrt(float(self.d_model)))
        )
        self.prefix_l3_proj = _StrictFP32Linear(self.d_model, self.d_model, bias=False, dtype=dtype)
        self.prefix_l3_scale = nn.Parameter(torch.full((self.d_model,), 0.25, dtype=dtype))

        self.in_norm_w = nn.Parameter(torch.ones((self.d_model,), dtype=dtype))
        # LayerScale 0.15 init lifts Step-0 backbone SNR 44x while keeping live Step-0 grads.
        self.out_norm_w = nn.Parameter(torch.full((self.d_model,), 0.15, dtype=dtype))

        self.q_proj = _StrictFP32Linear(self.d_model, self.inner_dim, bias=False, dtype=dtype)
        self.k_proj = _StrictFP32Linear(self.d_model, self.inner_dim, bias=False, dtype=dtype)
        self.v_proj = _StrictFP32Linear(self.d_model, self.inner_dim, bias=False, dtype=dtype)
        self.o_proj = _StrictFP32Linear(self.inner_dim, self.d_model, bias=False, dtype=dtype)
        self.q_norm_w = nn.Parameter(torch.ones((self.half_head_dim,), dtype=dtype))
        self.k_norm_w = nn.Parameter(torch.ones((self.half_head_dim,), dtype=dtype))
        self.head_out_norm_w = nn.Parameter(torch.ones((self.attn_head_dim,), dtype=dtype))

        self.diff_lambda_proj = _StrictFP32Linear(
            self.d_model, self.attn_heads, bias=True, dtype=dtype
        )
        self.g1_x_proj = _StrictFP32Linear(self.d_model, self.inner_dim, bias=True, dtype=dtype)
        self.g1_m_proj = _StrictFP32Linear(self.d_model, self.inner_dim, bias=False, dtype=dtype)

        self.ct_rope = DualClockCTRoPE6(self.half_head_dim)

        r_g = (
            min(256, max(32, self.d_model // 4))
            if cfg.gate_bottleneck_dim is None
            else cfg.gate_bottleneck_dim
        )
        self.bilin_g1 = _StrictFP32Linear(2 * self.d_model, r_g, bias=True, dtype=dtype)
        self.bilin_g2 = _StrictFP32Linear(r_g, self.d_model, bias=True, dtype=dtype)
        self.gamma_mem = nn.Parameter(torch.full((self.d_model,), 0.25, dtype=dtype))

    def forward(
        self,
        segment: Tensor,
        retrieved_mem: Tensor,
        *,
        r_l3_prefix: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Forward pass on `segment: [B, L, D]` and `retrieved_mem: [B, L, D]` (`L >= 1`)."""
        validate_strict_fp32_fp64(segment, "segment")
        validate_strict_fp32_fp64(retrieved_mem, "retrieved_mem")
        if segment.ndim != 3 or int(segment.shape[2]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected segment [B, L, {self.d_model}], got {tuple(segment.shape)}"
            )
        if tuple(retrieved_mem.shape) != tuple(segment.shape):
            raise Wave6F1ContractError(
                f"retrieved_mem shape {tuple(retrieved_mem.shape)} "
                f"!= segment {tuple(segment.shape)}"
            )
        b_sz, l_len, _ = segment.shape
        if l_len < 1:
            raise Wave6F1ContractError(f"segment length L must be >= 1, got {l_len}")

        dev = segment.device
        dt = segment.dtype
        vm_bl = _normalize_valid_mask_2d(valid_mask, b_sz, l_len, dev)

        if not self.enabled:
            return _identity_passthru(segment)
        if b_sz == 0:
            return segment.clone()

        with _autocast_off_ctx(dev):
            # Per-bar causal validity (NEVER `.all(dim=(1,2))` so future NaN can't retro-mask past!)
            fin_bl = torch.isfinite(segment).all(dim=-1) & torch.isfinite(retrieved_mem).all(dim=-1)
            bar_ok = vm_bl & fin_bl  # [B, L]
            seg_safe = torch.where(bar_ok[:, :, None], segment, torch.zeros_like(segment))
            mem_safe = torch.where(
                bar_ok[:, :, None], retrieved_mem, torch.zeros_like(retrieved_mem)
            )

            pref = self.prefix_tokens.to(dtype=dt).unsqueeze(0).expand(b_sz, -1, -1)
            if r_l3_prefix is not None:
                validate_strict_fp32_fp64(r_l3_prefix, "r_l3_prefix")
                if r_l3_prefix.ndim == 2 and tuple(r_l3_prefix.shape) == (b_sz, self.d_model):
                    l3_p = r_l3_prefix.unsqueeze(1)
                elif r_l3_prefix.ndim == 3 and int(r_l3_prefix.shape[2]) == self.d_model:
                    l3_p = r_l3_prefix[:, :1, :]
                else:
                    raise Wave6F1ContractError(
                        f"r_l3_prefix must be [B, {self.d_model}] or [B, *, {self.d_model}]"
                    )
                l3_fin = torch.isfinite(l3_p).all(dim=-1, keepdim=True)
                l3_safe = torch.where(l3_fin, l3_p, torch.zeros_like(l3_p))
                l3_cond = _rms_norm_strict(self.prefix_l3_proj(l3_safe), eps=0.1)
                # Zero out L3 prefix shift if `l3_safe` is all-zero (`0.0` bias on masked bar 0!)
                has_l3_p = l3_safe.abs().amax(dim=-1, keepdim=True) > 0.0
                l3_cond = torch.where(has_l3_p, l3_cond, torch.zeros_like(l3_cond))
                pref = pref + self.prefix_l3_scale.to(dtype=dt).clamp(-0.5, 0.5) * l3_cond

            packed = torch.cat((pref, mem_safe, seg_safe), dim=1)
            packed_n = _rms_norm_strict(packed, self.in_norm_w)
            t_tot = self.n_prefix + 2 * l_len

            q_all = (
                self.q_proj(packed_n)
                .view(b_sz, t_tot, self.attn_heads, self.attn_head_dim)
                .transpose(1, 2)
            )
            k_all = (
                self.k_proj(packed_n)
                .view(b_sz, t_tot, self.attn_heads, self.attn_head_dim)
                .transpose(1, 2)
            )
            v_all = (
                self.v_proj(packed_n)
                .view(b_sz, t_tot, self.attn_heads, self.attn_head_dim)
                .transpose(1, 2)
            )

            q1, q2 = q_all.split(self.half_head_dim, dim=-1)
            k1, k2 = k_all.split(self.half_head_dim, dim=-1)
            q1 = _rms_norm_strict(q1, self.q_norm_w)
            q2 = _rms_norm_strict(q2, self.q_norm_w)
            k1 = _rms_norm_strict(k1, self.k_norm_w)
            k2 = _rms_norm_strict(k2, self.k_norm_w)

            np_i = self.n_prefix
            q1_p = q1[:, :, :np_i, :]
            q1_h = q1[:, :, np_i : np_i + l_len, :]
            q1_s = q1[:, :, np_i + l_len :, :]
            q2_p = q2[:, :, :np_i, :]
            q2_h = q2[:, :, np_i : np_i + l_len, :]
            q2_s = q2[:, :, np_i + l_len :, :]
            k1_p = k1[:, :, :np_i, :]
            k1_h = k1[:, :, np_i : np_i + l_len, :]
            k1_s = k1[:, :, np_i + l_len :, :]
            k2_p = k2[:, :, :np_i, :]
            k2_h = k2[:, :, np_i : np_i + l_len, :]
            k2_s = k2[:, :, np_i + l_len :, :]

            cos_r, sin_r = self.ct_rope.compute_cos_sin(
                b_sz, l_len, dev, dt, dt_cal=dt_cal, dtau_vol=dtau_vol, bar_ok=bar_ok
            )
            q1_rot = torch.cat(
                (
                    q1_p,
                    self.ct_rope.apply_with_cos_sin(q1_h, cos_r, sin_r),
                    self.ct_rope.apply_with_cos_sin(q1_s, cos_r, sin_r),
                ),
                dim=2,
            )
            q2_rot = torch.cat(
                (
                    q2_p,
                    self.ct_rope.apply_with_cos_sin(q2_h, cos_r, sin_r),
                    self.ct_rope.apply_with_cos_sin(q2_s, cos_r, sin_r),
                ),
                dim=2,
            )
            k1_rot = torch.cat(
                (
                    k1_p,
                    self.ct_rope.apply_with_cos_sin(k1_h, cos_r, sin_r),
                    self.ct_rope.apply_with_cos_sin(k1_s, cos_r, sin_r),
                ),
                dim=2,
            )
            k2_rot = torch.cat(
                (
                    k2_p,
                    self.ct_rope.apply_with_cos_sin(k2_h, cos_r, sin_r),
                    self.ct_rope.apply_with_cos_sin(k2_s, cos_r, sin_r),
                ),
                dim=2,
            )

            scale = 1.0 / math.sqrt(float(self.half_head_dim))
            cap = float(self.config.softcap)
            logits1 = cap * torch.tanh(
                (torch.matmul(q1_rot, k1_rot.transpose(-2, -1)) * scale) / cap
            )
            logits2 = cap * torch.tanh(
                (torch.matmul(q2_rot, k2_rot.transpose(-2, -1)) * scale) / cap
            )

            # Combine `A_BiMAC` causal mask with per-bar key validity (`P` stays allowed -> 0 NaN!)
            allowed_base = build_causal_bimac_mask(np_i, l_len, device=dev)  # [T, T]
            pref_ok = torch.ones((b_sz, np_i), dtype=torch.bool, device=dev)
            key_ok = torch.cat((pref_ok, bar_ok, bar_ok), dim=1)  # [B, T]
            allowed_4d = allowed_base[None, None, :, :] & key_ok[:, None, None, :]
            forbid = ~allowed_4d
            neg_inf = logits1.new_full((), float("-inf"))
            attn1 = torch.softmax(torch.where(forbid, neg_inf, logits1), dim=-1)
            attn2 = torch.softmax(torch.where(forbid, neg_inf, logits2), dim=-1)

            lam = float(self.config.lambda_init) + 0.5 * torch.sigmoid(
                self.diff_lambda_proj(packed_n).transpose(1, 2).unsqueeze(-1)
            )
            diff_attn = attn1 - lam * attn2
            attn_out = torch.matmul(diff_attn, v_all)
            attn_out = _rms_norm_strict(attn_out, self.head_out_norm_w) * (
                1.0 - float(self.config.lambda_init)
            )

            seg_attn = (
                attn_out[:, :, np_i + l_len :, :]
                .transpose(1, 2)
                .reshape(b_sz, l_len, self.inner_dim)
            )

            seg_n = _rms_norm_strict(seg_safe)
            # Smooth eps=0.1 cures 316x cold-start memory shock while preserving mature signal.
            mem_n = _rms_norm_strict(mem_safe, eps=0.1)
            g1_gate = torch.sigmoid(self.g1_x_proj(seg_n) + self.g1_m_proj(mem_n))
            o_proj_out = self.o_proj(g1_gate * seg_attn)

            # Peri-LN exit norm + residual (`residual_scale = 1.0`, no mHC double-damping!)
            o_stream = seg_safe + float(self.config.residual_scale) * _rms_norm_strict(
                o_proj_out, self.out_norm_w
            )

            o_n = _rms_norm_strict(o_stream)
            bilin_gate = torch.sigmoid(
                self.bilin_g2(F.silu(self.bilin_g1(torch.cat((o_n, mem_n), dim=-1))))
            )
            g_cap = self.gamma_mem.to(dtype=dt).clamp(
                -float(self.config.gamma_mem_max), float(self.config.gamma_mem_max)
            )
            y = o_stream + g_cap * (bilin_gate * mem_n)
            # Zero output on `~bar_ok` so invalid bars emit exact `0.0` & `0.0` spurious grad!
            return torch.where(bar_ok[:, :, None], y, torch.zeros_like(y))


@dataclass
class _MaturedQueueRecord6:
    """Single causal entry stored in `F1DelayedMaturationQueue6`."""

    origin_day: int
    mat_day: int
    x_origin: Tensor
    z_pred: Tensor
    asset_uid: Tensor | None
    fm8_codes: Tensor | None
    valid_mask: Tensor | None


class F1DelayedMaturationQueue6:
    """Strict `mat_day < cur_day` delayed maturation buffer for Phase-1/2/3/live 3-Mem carry."""

    def __init__(self, *, max_len: int = 256) -> None:
        self.max_len = _req_int(max_len, "max_len", lo=1, hi=8192)
        self._buf: deque[_MaturedQueueRecord6] = deque()

    def push(
        self,
        *,
        origin_day: int,
        mat_day: int,
        x_origin: Tensor,
        z_pred: Tensor,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> None:
        """Record an origin snapshot whose target matures strictly at `mat_day > origin_day`."""
        o_day = _req_int(origin_day, "origin_day")
        m_day = _req_int(mat_day, "mat_day")
        if m_day <= o_day:
            raise Wave6F1TemporalSealError(
                f"Queue requires mat_day ({m_day}) > origin_day ({o_day})"
            )
        validate_strict_fp32_fp64(x_origin, "x_origin")
        validate_strict_fp32_fp64(z_pred, "z_pred")
        rec = _MaturedQueueRecord6(
            origin_day=o_day,
            mat_day=m_day,
            x_origin=x_origin.detach().clone(),
            z_pred=z_pred.detach().clone(),
            asset_uid=None if asset_uid is None else asset_uid.detach().clone(),
            fm8_codes=None if fm8_codes is None else fm8_codes.detach().clone(),
            valid_mask=None if valid_mask is None else valid_mask.detach().clone(),
        )
        self._buf.append(rec)
        while len(self._buf) > self.max_len:
            self._buf.popleft()

    def pop_matured(self, *, cur_day: int) -> list[_MaturedQueueRecord6]:
        """Pop and return ONLY entries satisfying strict `mat_day < cur_day`."""
        c_day = _req_int(cur_day, "cur_day")
        matured: list[_MaturedQueueRecord6] = []
        remaining: deque[_MaturedQueueRecord6] = deque()
        while self._buf:
            rec = self._buf.popleft()
            if rec.mat_day < c_day:
                matured.append(rec)
            else:
                remaining.append(rec)
        self._buf = remaining
        return matured

    def __len__(self) -> int:
        return len(self._buf)


def _sanitize_jepa_clock_1d(
    t: Tensor | None,
    n_a: int,
    dev: torch.device,
    dt: torch.dtype,
    ok_mask: Tensor,
    name: str,
    *,
    default_val: float,
    apply_log1p: bool = False,
    clamp_hi: float | None = None,
) -> Tensor:
    """Normalize `[N]`/`[N,1]`/`[1,N]` clock feature & double-`where` sanitize BEFORE ops."""
    if t is None:
        base = torch.full((n_a,), float(default_val), dtype=dt, device=dev)
        return torch.where(ok_mask, base, torch.zeros_like(base))
    validate_strict_fp32_fp64(t, name)
    if t.ndim == 1 and int(t.shape[0]) == n_a:
        t1 = t
    elif t.ndim == 2 and (tuple(t.shape) == (n_a, 1) or tuple(t.shape) == (1, n_a)):
        t1 = t.reshape(n_a)
    else:
        raise Wave6F1ContractError(
            f"{name} shape mismatch: expected ({n_a},) or ({n_a}, 1), got {tuple(t.shape)}"
        )
    td = t1.to(device=dev, dtype=dt)
    fin = ok_mask & torch.isfinite(td)
    clean = torch.where(fin, td, td.new_full((), float(default_val))).clamp_min(0.0)
    if clamp_hi is not None:
        clean = clean.clamp_max(float(clamp_hi))
    if apply_log1p:
        clean = torch.log1p(clean)
    return torch.where(ok_mask, clean, torch.zeros_like(clean))


class F1Awakened3MemJEPACoupler6(nn.Module):
    """Awakened Non-Markovian 3-Memory Multi-Horizon Semigroup JEPA Coupler + Dual-Stream SIGReg."""

    family_id: str = FAMILY_CODE

    def __init__(
        self,
        d_model: int,
        *,
        horizons: tuple[int, ...] = (1, 5, 21, 63),
        bottleneck_dim: int | None = None,
        sigreg_slices: int = 32,
        sigreg_weight: float = 0.15,
        enabled: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        self.d_model = _req_int(d_model, "d_model", lo=16)
        if not horizons or any(
            isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons
        ):
            raise Wave6F1ContractError(
                f"horizons must be non-empty positive ints, got {horizons!r}"
            )
        self.horizons = tuple(horizons)
        self.n_horizons = len(self.horizons)
        self.sigreg_slices = _req_int(sigreg_slices, "sigreg_slices", lo=8, hi=256)
        self.sigreg_weight = _req_float(sigreg_weight, "sigreg_weight", lo=0.0, hi=5.0)
        self.enabled = _req_bool(enabled, "enabled")

        r_b = (
            min(256, max(32, self.d_model // 4))
            if bottleneck_dim is None
            else _req_int(bottleneck_dim, "bottleneck_dim", lo=8, hi=512)
        )
        self.ctx_down = _StrictFP32Linear(self.d_model, r_b, bias=True, dtype=dtype)
        self.sys_down = _StrictFP32Linear(self.d_model, r_b, bias=False, dtype=dtype)
        self.idio_down = _StrictFP32Linear(self.d_model, r_b, bias=False, dtype=dtype)
        self.l3_down = _StrictFP32Linear(self.d_model, r_b, bias=False, dtype=dtype)
        self.clock_proj = _StrictFP32Linear(4, r_b, bias=True, dtype=dtype)
        self.hidden_mlp = _StrictFP32Linear(r_b, r_b, bias=True, dtype=dtype)
        self.out_up = _StrictFP32Linear(r_b, self.d_model, bias=True, dtype=dtype)
        self.entropy_alpha = nn.Parameter(torch.full((), 0.5, dtype=dtype))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(20261216)
        proj = torch.randn((self.d_model, self.sigreg_slices), generator=gen, dtype=torch.float64)
        proj = proj / torch.sqrt(proj.pow(2).sum(dim=0, keepdim=True) + 1e-12)
        self.register_buffer("_sigreg_dirs", proj, persistent=False)
        t_grid = torch.linspace(0.25, 2.5, 6, dtype=torch.float64)
        self.register_buffer("_sigreg_t", t_grid, persistent=False)
        self.register_buffer("_fm8_lut", _build_fm8_lut(torch.device("cpu")), persistent=False)
        h_log_init = torch.as_tensor(
            [math.log1p(float(h_val)) for h_val in self.horizons], dtype=torch.float64
        )
        self.register_buffer("_h_log_buf", h_log_init, persistent=False)

    def _apply(self, fn: Any) -> F1Awakened3MemJEPACoupler6:
        """Preserve bit-exact 53-bit FP64 SIGReg buffers across `.float()` / `.to(float32)`."""
        orig_dirs = self._sigreg_dirs
        orig_t = self._sigreg_t
        orig_h_log = self._h_log_buf
        super()._apply(fn)
        self._sigreg_dirs = orig_dirs.to(device=self._sigreg_dirs.device, dtype=torch.float64)
        self._sigreg_t = orig_t.to(device=self._sigreg_t.device, dtype=torch.float64)
        self._h_log_buf = orig_h_log.to(device=self._h_log_buf.device, dtype=torch.float64)
        return self

    def _sigreg_loss_fp64(self, z: Tensor, valid_mask: Tensor) -> Tensor:
        """Sketched 1D Epps-Pulley isotropic Gaussianity loss (`LeJEPA, arXiv:2511.08544`)."""
        n_ok = valid_mask.to(dtype=torch.float64).sum()
        has_pts = n_ok >= 2.0
        z64 = torch.where(
            valid_mask[:, None] & torch.isfinite(z),
            z.to(dtype=torch.float64),
            torch.zeros_like(z, dtype=torch.float64),
        )
        w = valid_mask.to(dtype=torch.float64) / n_ok.clamp_min(1.0)
        dirs64 = self._sigreg_dirs.to(device=z.device, dtype=torch.float64)
        t_g = self._sigreg_t.to(device=z.device, dtype=torch.float64)
        u = torch.matmul(z64, dirs64)
        ang = u[:, :, None] * t_g[None, None, :]
        re_hat = torch.einsum("n,nkg->kg", w, torch.cos(ang))
        im_hat = torch.einsum("n,nkg->kg", w, torch.sin(ang))
        target_cf = torch.exp(-0.5 * t_g.pow(2))[None, :]
        cf_err = (re_hat - target_cf).pow(2) + im_hat.pow(2)
        loss = cf_err.mean()
        return torch.where(has_pts, loss, torch.zeros_like(loss))

    def predict_horizons(
        self,
        z_ctx: Tensor,
        m_sys: Tensor,
        m_idio: Tensor,
        r_l3: Tensor,
        *,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        era_absent: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Predict `[N, H, D]` future target latents conditioned on ALL 3 memory streams."""
        validate_strict_fp32_fp64(z_ctx, "z_ctx")
        validate_strict_fp32_fp64(m_sys, "m_sys")
        validate_strict_fp32_fp64(m_idio, "m_idio")
        validate_strict_fp32_fp64(r_l3, "r_l3")
        if z_ctx.ndim != 2 or int(z_ctx.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected z_ctx [N, {self.d_model}], got {tuple(z_ctx.shape)}"
            )
        for nm, mt in (("m_sys", m_sys), ("m_idio", m_idio), ("r_l3", r_l3)):
            if tuple(mt.shape) != tuple(z_ctx.shape):
                raise Wave6F1ContractError(f"{nm} shape {tuple(mt.shape)} != {tuple(z_ctx.shape)}")

        n_a = int(z_ctx.shape[0])
        dev = z_ctx.device
        dt = z_ctx.dtype
        ok = _normalize_valid_mask_1d(valid_mask, n_a, dev)

        if not self.enabled or n_a == 0:
            return z_ctx.unsqueeze(1).expand(n_a, self.n_horizons, self.d_model).clone()

        with _autocast_off_ctx(dev):
            row_ok = ok & torch.isfinite(z_ctx).all(dim=-1)
            zc = torch.where(row_ok[:, None], z_ctx, torch.zeros_like(z_ctx))
            ms = torch.where(
                row_ok[:, None] & torch.isfinite(m_sys), m_sys, torch.zeros_like(m_sys)
            )
            mi = torch.where(
                row_ok[:, None] & torch.isfinite(m_idio), m_idio, torch.zeros_like(m_idio)
            )
            rl = torch.where(row_ok[:, None] & torch.isfinite(r_l3), r_l3, torch.zeros_like(r_l3))

            base_h = (
                self.ctx_down(_rms_norm_strict(zc))
                + self.sys_down(_rms_norm_strict(ms, eps=0.1))
                + self.idio_down(_rms_norm_strict(mi, eps=0.1))
                + self.l3_down(_rms_norm_strict(rl, eps=0.1))
            )

            c_dt = _sanitize_jepa_clock_1d(
                dt_cal, n_a, dev, dt, row_ok, "dt_cal", default_val=1.0, apply_log1p=True
            )
            c_dv = _sanitize_jepa_clock_1d(
                dtau_vol, n_a, dev, dt, row_ok, "dtau_vol", default_val=1.0
            )
            c_era = _sanitize_jepa_clock_1d(
                era_absent, n_a, dev, dt, row_ok, "era_absent", default_val=0.0, clamp_hi=1.0
            )

            h_log = self._h_log_buf.to(device=dev, dtype=dt)  # [H]
            n_h = self.n_horizons
            h_feat = torch.where(
                row_ok[:, None],
                h_log[None, :].expand(n_a, n_h),
                torch.zeros((n_a, n_h), dtype=dt, device=dev),
            )
            clk_nh = torch.stack(
                (
                    h_feat,
                    c_dt[:, None].expand(n_a, n_h),
                    c_dv[:, None].expand(n_a, n_h),
                    c_era[:, None].expand(n_a, n_h),
                ),
                dim=-1,
            )  # [N, H, 4]
            fused = F.silu(base_h[:, None, :] + self.clock_proj(clk_nh))
            delta = self.out_up(F.silu(self.hidden_mlp(fused)))
            return torch.where(
                row_ok[:, None, None], zc[:, None, :] + delta, torch.zeros_like(delta)
            )

    def compute_loss(
        self,
        z_ctx: Tensor,
        z_targets: Tensor,
        m_sys: Tensor,
        m_idio: Tensor,
        r_l3: Tensor,
        *,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        l3_entropy: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        era_absent: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute FM-8 Huber JEPA loss + Dual-Stream SIGReg (`z_ctx` + innov) + surprise_mult."""
        validate_strict_fp32_fp64(z_ctx, "z_ctx")
        validate_strict_fp32_fp64(z_targets, "z_targets")
        validate_strict_fp32_fp64(m_sys, "m_sys")
        validate_strict_fp32_fp64(m_idio, "m_idio")
        validate_strict_fp32_fp64(r_l3, "r_l3")
        if z_ctx.ndim != 2 or int(z_ctx.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected z_ctx [N, {self.d_model}], got {tuple(z_ctx.shape)}"
            )
        n_a = int(z_ctx.shape[0])
        dev = z_ctx.device
        if z_targets.ndim != 3 or tuple(z_targets.shape) != (n_a, self.n_horizons, self.d_model):
            raise Wave6F1ContractError(
                f"Expected z_targets [N, {self.n_horizons}, {self.d_model}], "
                f"got {tuple(z_targets.shape)}"
            )
        lut = self._fm8_lut.to(device=dev)
        pidx, legal = _map_fm8_codes_to_pidx(fm8_codes, n_a, dev, lut)
        vm_1d = _normalize_valid_mask_1d(valid_mask, n_a, dev)

        if not self.enabled or n_a == 0:
            zero64 = torch.zeros((), dtype=torch.float64, device=dev)
            return {
                "loss_total": zero64,
                "loss_jepa": zero64,
                "loss_sigreg": zero64,
                "preds": z_ctx.unsqueeze(1).expand(n_a, self.n_horizons, self.d_model).clone(),
                "surprise_mult": torch.ones((), dtype=torch.float64, device=dev),
            }

        with _autocast_off_ctx(dev):
            ok = (
                vm_1d
                & legal
                & torch.isfinite(z_ctx).all(dim=-1)
                & torch.isfinite(z_targets).flatten(1).all(dim=1)
            )
            zc_safe = torch.where(ok[:, None], z_ctx, torch.zeros_like(z_ctx))

            preds = self.predict_horizons(
                zc_safe,
                m_sys,
                m_idio,
                r_l3,
                dt_cal=dt_cal,
                dtau_vol=dtau_vol,
                era_absent=era_absent,
                valid_mask=ok,
            )
            tgt = torch.where(ok[:, None, None], z_targets.detach(), torch.zeros_like(z_targets))
            diff = torch.where(ok[:, None, None], preds - tgt, torch.zeros_like(preds))
            huber = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1.0).to(
                dtype=torch.float64
            )
            n_ok = ok.to(dtype=torch.float64).sum().clamp_min(1.0)
            loss_jepa_pt = huber.mean(dim=(-2, -1)).sum() / n_ok

            # FM-8 cross-sectionally demeaned Huber contrast (zero syncs, 0 cross-FM-8 bleed!)
            p_ord = torch.arange(N_FM8_PARTITIONS, device=dev, dtype=torch.int64)
            valid_p = ok & (pidx >= 0) & (pidx < N_FM8_PARTITIONS)
            pidx_safe = torch.where(valid_p, pidx, torch.zeros_like(pidx)).clamp(
                0, N_FM8_PARTITIONS - 1
            )
            pm_pn = ((pidx[None, :] == p_ord[:, None]) & valid_p[None, :]).to(dtype=torch.float64)
            cnt_p = pm_pn.sum(dim=1)  # [9]
            has_cs_p = cnt_p >= 4.0
            row_has_cs = valid_p & has_cs_p[pidx_safe]
            preds64 = torch.where(
                valid_p[:, None, None],
                preds.to(dtype=torch.float64),
                torch.zeros_like(preds, dtype=torch.float64),
            )
            tgt64 = torch.where(
                valid_p[:, None, None],
                tgt.to(dtype=torch.float64),
                torch.zeros_like(tgt, dtype=torch.float64),
            )
            cnt_p_safe = cnt_p.clamp_min(1.0)[:, None, None]
            preds_bar = torch.einsum("pn,nhd->phd", pm_pn, preds64) / cnt_p_safe
            tgt_bar = torch.einsum("pn,nhd->phd", pm_pn, tgt64) / cnt_p_safe
            diff_cs = torch.where(
                row_has_cs[:, None, None],
                (preds64 - preds_bar[pidx_safe]) - (tgt64 - tgt_bar[pidx_safe]),
                torch.zeros_like(preds64),
            )
            huber_cs = F.smooth_l1_loss(
                diff_cs, torch.zeros_like(diff_cs), reduction="none", beta=1.0
            )
            n_cs = row_has_cs.to(dtype=torch.float64).sum()
            loss_jepa_cs = torch.where(
                n_cs >= 4.0, huber_cs.mean(dim=(-2, -1)).sum() / n_cs.clamp_min(1.0), loss_jepa_pt
            )
            loss_jepa = 0.5 * loss_jepa_pt + 0.5 * loss_jepa_cs

            # Use sanitized `zc_safe` (NEVER raw unmasked `z_ctx`!) so masked NaNs give `0.0` grad!
            innov = torch.where(ok[:, None], preds[:, 0, :] - zc_safe, torch.zeros_like(zc_safe))
            loss_sig = self._sigreg_loss_fp64(zc_safe, ok) + self._sigreg_loss_fp64(innov, ok)
            loss_total = loss_jepa + float(self.sigreg_weight) * loss_sig

            if l3_entropy is not None:
                validate_strict_fp32_fp64(l3_entropy, "l3_entropy")
                ent_r = l3_entropy.reshape(n_a).to(device=dev, dtype=torch.float64)
                ent_clean = torch.where(
                    ok & torch.isfinite(ent_r), ent_r, torch.zeros_like(ent_r)
                ).clamp(0.0, 1.0)
                ent_mean = ent_clean.sum() / n_ok
                s_mult = (
                    1.0 + self.entropy_alpha.to(dtype=torch.float64).clamp(0.0, 1.0) * ent_mean
                ).clamp(0.5, 2.0)
            else:
                s_mult = torch.ones((), dtype=torch.float64, device=dev)

            return {
                "loss_total": loss_total,
                "loss_jepa": loss_jepa,
                "loss_sigreg": loss_sig,
                "preds": preds,
                "surprise_mult": s_mult,
            }


# ---------------------------------------------------------------------------
# 3. Component 3: `Titans-MemRL` (`F1TitansMemRLBeliefEncoder6` + 2-Layer `GTrXL`)
# ---------------------------------------------------------------------------


class _GTrXLGRUGate6(nn.Module):
    """Parisotto et al. (`arXiv:1910.06764`) GRU-style identity-initialized residual gate."""

    def __init__(
        self, dim: int, *, init_bias: float = 2.0, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.w_r = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.u_r = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.w_z = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.u_z = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.b_g = nn.Parameter(torch.full((dim,), float(init_bias), dtype=dtype))
        self.w_g = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.u_g = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.b_g.to(dtype=x.dtype))
        h_hat = torch.tanh(self.w_g(y) + self.u_g(r * x))
        return (1.0 - z) * x + z * h_hat


class _GTrXLLayer6(nn.Module):
    """Single lightweight Pre-LN Causal `GTrXL` layer (`W <= 16`)."""

    def __init__(self, dim: int, num_heads: int = 4, *, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise Wave6F1ContractError(
                f"GTrXL dim {dim} must be divisible by num_heads {num_heads}"
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1_w = nn.Parameter(torch.ones((dim,), dtype=dtype))
        self.norm2_w = nn.Parameter(torch.ones((dim,), dtype=dtype))
        self.qkv = _StrictFP32Linear(dim, 3 * dim, bias=False, dtype=dtype)
        self.o_proj = _StrictFP32Linear(dim, dim, bias=False, dtype=dtype)
        self.gate1 = _GTrXLGRUGate6(dim, dtype=dtype)
        self.ff1 = _StrictFP32Linear(dim, 2 * dim, bias=True, dtype=dtype)
        self.ff2 = _StrictFP32Linear(2 * dim, dim, bias=True, dtype=dtype)
        self.gate2 = _GTrXLGRUGate6(dim, dtype=dtype)

    def forward(self, x: Tensor) -> Tensor:
        b_sz, w_len, _ = x.shape
        dev = x.device
        xn = _rms_norm_strict(x, self.norm1_w)
        qkv = self.qkv(xn).view(b_sz, w_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.head_dim))
        forbid = torch.triu(torch.ones((w_len, w_len), dtype=torch.bool, device=dev), diagonal=1)
        neg_inf = logits.new_full((), float("-inf"))
        attn = torch.softmax(torch.where(forbid[None, None, :, :], neg_inf, logits), dim=-1)
        a_out = torch.matmul(attn, v).transpose(1, 2).reshape(b_sz, w_len, self.dim)
        h = self.gate1(x, F.relu(self.o_proj(a_out)))
        hn = _rms_norm_strict(h, self.norm2_w)
        f_out = self.ff2(F.silu(self.ff1(hn)))
        return self.gate2(h, f_out)


@dataclass(frozen=True)
class F1TitansMemRLConfig6:
    """Configuration for `F1TitansMemRLBeliefEncoder6` (`Wave 4E` drop-in hippocampal encoder)."""

    obs_dim: int = 32
    belief_dim: int = 128
    gtrxl_layers: int = 2
    gtrxl_heads: int = 4
    window_len: int = 16
    family: str = FAMILY_CODE
    enabled: bool = True

    def __post_init__(self) -> None:
        validate_f1_standalone(self.family)
        _req_int(self.obs_dim, "obs_dim", lo=1, hi=1024)
        _req_int(self.belief_dim, "belief_dim", lo=16, hi=512)
        _req_int(self.gtrxl_layers, "gtrxl_layers", lo=1, hi=4)
        _req_int(self.gtrxl_heads, "gtrxl_heads", lo=1, hi=16)
        if self.belief_dim % self.gtrxl_heads != 0:
            raise Wave6F1ContractError("belief_dim must be divisible by gtrxl_heads")
        _req_int(self.window_len, "window_len", lo=1, hi=64)
        _req_bool(self.enabled, "enabled")


MEMRL_HIPPOCAMPAL_FEATURE_DIM: int = 9


class F1TitansMemRLBeliefEncoder6(nn.Module):
    """Strictly Frozen-Predictor 5-Feature Hippocampal Belief Encoder + 2-Layer `GTrXL` (`W=16`)."""

    family_id: str = FAMILY_CODE

    def __init__(
        self,
        config: F1TitansMemRLConfig6 | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        cfg = F1TitansMemRLConfig6() if config is None else config
        self.config = cfg
        self.enabled = cfg.enabled
        in_dim = cfg.obs_dim + MEMRL_HIPPOCAMPAL_FEATURE_DIM
        self.in_proj = _StrictFP32Linear(in_dim, cfg.belief_dim, bias=True, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                _GTrXLLayer6(cfg.belief_dim, cfg.gtrxl_heads, dtype=dtype)
                for _ in range(cfg.gtrxl_layers)
            ]
        )
        self.final_norm_w = nn.Parameter(torch.ones((cfg.belief_dim,), dtype=dtype))
        self.risk_head = _StrictFP32Linear(cfg.belief_dim, 2, bias=True, dtype=dtype)

    @staticmethod
    def extract_frozen_5features(
        state: F1HopeAtlasState6,
        read_out: dict[str, Tensor],
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Build strictly detached `[9]` 5-feature hippocampal summary from frozen `F1` memory.

        Averages `surprise_snr` strictly over active (`state.l2_sys_steps > 0`) partitions (`0`
        `9.00x` single-market dilution per `#2081 [W4F1-CARBON-P1-4]`).
        """
        r_sim = read_out["l3_max_sim"].detach()
        r_out = read_out["l3_outcomes"].detach()
        r_ent = read_out["l3_entropy"].detach()
        r_unc = read_out["idio_uncertainty"].detach()
        dev = r_sim.device
        dt = r_sim.dtype
        n_a = int(r_sim.shape[0])
        with _autocast_off_ctx(dev):
            ok = _resolve_valid_1d(n_a, dev, valid_mask, r_sim, r_out, r_ent, r_unc)
            n_ok = ok.to(dtype=torch.float64).sum().clamp_min(1.0)
            w = ok.to(dtype=torch.float64) / n_ok

            act_p = (state.l2_sys_steps.detach().to(device=dev) > 0).to(dtype=torch.float64)
            act_cnt = act_p.sum()

            delta64 = state.l2_sys_last_delta.detach().to(device=dev, dtype=torch.float64)
            vel_sq_per_p = delta64.pow(2).mean(dim=(-3, -2, -1))
            vel_mean_sq = torch.where(
                act_cnt > 0.0,
                (vel_sq_per_p * act_p).sum() / act_cnt.clamp_min(1.0),
                torch.zeros((), dtype=torch.float64, device=dev),
            )
            l2_vel = torch.sqrt(vel_mean_sq + 1e-12).reshape(1)

            r_sim_clean = torch.where(ok, r_sim.to(dtype=torch.float64), 0.0)
            r_out_clean = torch.where(ok[:, None], r_out.to(dtype=torch.float64), 0.0)
            r_ent_clean = torch.where(ok, r_ent.to(dtype=torch.float64), 0.0)
            r_unc_clean = torch.where(ok, r_unc.to(dtype=torch.float64), 0.0)

            l3_prox = (w * r_sim_clean).sum().reshape(1)
            l3_m_out = torch.einsum("n,nk->k", w, r_out_clean)

            snr_arr64 = state.last_surprise_snr.detach().to(device=dev, dtype=torch.float64)
            snr_clean = torch.where(torch.isfinite(snr_arr64), snr_arr64, 0.0)
            snr_val = torch.where(
                act_cnt > 0.0,
                (snr_clean * act_p).sum() / act_cnt.clamp_min(1.0),
                torch.zeros((), dtype=torch.float64, device=dev),
            ).reshape(1)

            ent_val = (w * r_ent_clean).sum().reshape(1)
            unc_val = (w * r_unc_clean).sum().reshape(1)
            feat = torch.cat((l2_vel, l3_prox, l3_m_out, snr_val, ent_val, unc_val), dim=0)
            feat = torch.where(torch.isfinite(feat), feat, torch.zeros_like(feat))
            return feat.to(dtype=dt)

    def forward(
        self,
        obs_window: Tensor,
        mem_features_window: Tensor,
    ) -> dict[str, Tensor]:
        """Encode `[B, W, obs_dim]` + detached `[B, W, 9]` hippocampal history (`W >= 1`)."""
        validate_strict_fp32_fp64(obs_window, "obs_window")
        validate_strict_fp32_fp64(mem_features_window, "mem_features_window")
        if obs_window.ndim != 3 or int(obs_window.shape[-1]) != self.config.obs_dim:
            raise Wave6F1ContractError(
                f"Expected obs_window [B, W, {self.config.obs_dim}], got {tuple(obs_window.shape)}"
            )
        b_sz, w_len, _ = obs_window.shape
        if w_len < 1:
            raise Wave6F1ContractError(f"obs_window length W must be >= 1, got {w_len}")
        if tuple(mem_features_window.shape) != (b_sz, w_len, MEMRL_HIPPOCAMPAL_FEATURE_DIM):
            raise Wave6F1ContractError(
                f"Expected mem_features_window {(b_sz, w_len, MEMRL_HIPPOCAMPAL_FEATURE_DIM)}, "
                f"got {tuple(mem_features_window.shape)}"
            )
        if w_len > self.config.window_len:
            obs_window = obs_window[:, -self.config.window_len :, :]
            mem_features_window = mem_features_window[:, -self.config.window_len :, :]

        dev = obs_window.device
        dt = obs_window.dtype
        with _autocast_off_ctx(dev):
            obs_safe = torch.where(
                torch.isfinite(obs_window), obs_window, torch.zeros_like(obs_window)
            )
            if not self.enabled:
                s_last = obs_safe[:, -1, :]
                return {
                    "belief": torch.tanh(s_last),
                    "conviction_scale": torch.ones((b_sz,), dtype=dt, device=dev),
                    "deadzone_band": torch.full((b_sz,), 0.05, dtype=dt, device=dev),
                }
            if b_sz == 0:
                return {
                    "belief": torch.empty((0, self.config.belief_dim), dtype=dt, device=dev),
                    "conviction_scale": torch.empty((0,), dtype=dt, device=dev),
                    "deadzone_band": torch.empty((0,), dtype=dt, device=dev),
                }

            mem_det = mem_features_window.detach()
            mem_safe = torch.where(torch.isfinite(mem_det), mem_det, torch.zeros_like(mem_det))
            x_in = torch.cat((obs_safe, mem_safe), dim=-1)
            h = self.in_proj(x_in)
            for layer in self.layers:
                h = layer(h)
            belief = _rms_norm_strict(h[:, -1, :], self.final_norm_w)
            ctrl = self.risk_head(belief)
            conviction = torch.sigmoid(ctrl[:, 0])
            deadzone = 0.02 + 0.23 * torch.sigmoid(ctrl[:, 1])
            return {
                "belief": belief,
                "conviction_scale": conviction,
                "deadzone_band": deadzone,
            }


# ---------------------------------------------------------------------------
# 4. Component 4: `F1Wave6UpgradeBundle` (`wave5b` Clean Integration Surface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F1Wave6BundleConfig:
    """Top-level configuration for `F1Wave6UpgradeBundle` (`enabled=False` default `0-ULP` OFF)."""

    d_model: int = 256
    family: str = FAMILY_CODE
    enabled: bool = False  # Strict `0-ULP` `-0.0` OFF-toggle default (`0` params & `0` RNG draws!)
    sys_num_heads: int = 8
    sys_head_dim: int = 64
    omega_window: int = 5
    u_max: int = 16384
    l3_slots: int = 64
    l3_protected_top_k: int = 16
    attn_heads: int | None = None
    attn_head_dim: int = 64
    n_prefix_tokens: int = 4
    jepa_horizons: tuple[int, ...] = (1, 5, 21, 63)
    sigreg_weight: float = 0.15
    rl_obs_dim: int = 32
    rl_belief_dim: int = 128
    rl_window_len: int = 16

    def __post_init__(self) -> None:
        validate_f1_standalone(self.family)
        _req_int(self.d_model, "d_model", lo=16)
        _req_bool(self.enabled, "enabled")
        if not self.jepa_horizons or any(
            isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in self.jepa_horizons
        ):
            raise Wave6F1ContractError(f"Invalid jepa_horizons: {self.jepa_horizons!r}")


class F1Wave6UpgradeBundle(nn.Module):
    """Unified Standalone Wave 6 F1 Integration Bundle for `wave5b` (`#419`, `#1934`, `0-ULP`).

    When `config.enabled=False`, skips allocating heavy submodules (`0` parameters, `0` buffers,
    `0` global RNG draws per `#2072 [W4F1-P1-1]`), while still enforcing fail-closed `#1934`
    precision & temporal seal validation on all entrypoints!
    """

    family_id: str = FAMILY_CODE

    def __init__(
        self,
        config: F1Wave6BundleConfig | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dtype not in _ALLOWED_FLOAT_DTYPES:
            raise StrictFP32ViolationError(f"dtype must be float32/float64, got {dtype}")
        cfg = F1Wave6BundleConfig() if config is None else config
        self.config = cfg
        self.d_model = cfg.d_model
        self.enabled = cfg.enabled
        self._dtype = dtype

        eff_sys_dh = min(cfg.sys_head_dim, max(16, cfg.d_model // cfg.sys_num_heads))
        self._mem_cfg = F1HopeAtlasConfig6(
            d_model=cfg.d_model,
            sys_num_heads=cfg.sys_num_heads,
            sys_head_dim=eff_sys_dh,
            omega_window=cfg.omega_window,
            u_max=cfg.u_max,
            l3_slots=cfg.l3_slots,
            l3_protected_top_k=cfg.l3_protected_top_k,
            family=cfg.family,
            enabled=True,
        )
        bimac_dh = min(cfg.attn_head_dim, max(8, (cfg.d_model // 4) * 4))
        self._bimac_cfg = F1CausalBiMACConfig6(
            d_model=cfg.d_model,
            attn_heads=cfg.attn_heads,
            attn_head_dim=bimac_dh,
            n_prefix_tokens=cfg.n_prefix_tokens,
            family=cfg.family,
            enabled=True,
        )
        self._rl_cfg = F1TitansMemRLConfig6(
            obs_dim=cfg.rl_obs_dim,
            belief_dim=cfg.rl_belief_dim,
            window_len=cfg.rl_window_len,
            family=cfg.family,
            enabled=True,
        )

        self.memory: F1HopeAtlasIdio3Mem6 | None
        self.bimac: F1CausalBiMACBlock6 | None
        self.jepa_coupler: F1Awakened3MemJEPACoupler6 | None
        self.memrl_encoder: F1TitansMemRLBeliefEncoder6 | None
        self.epist_head: _StrictFP32Linear | None

        if not self.enabled:
            self.memory = None
            self.bimac = None
            self.jepa_coupler = None
            self.memrl_encoder = None
            self.epist_head = None
            return

        self.memory = F1HopeAtlasIdio3Mem6(self._mem_cfg, dtype=dtype)
        self.bimac = F1CausalBiMACBlock6(self._bimac_cfg, dtype=dtype)
        self.jepa_coupler = F1Awakened3MemJEPACoupler6(
            cfg.d_model,
            horizons=cfg.jepa_horizons,
            sigreg_weight=cfg.sigreg_weight,
            enabled=True,
            dtype=dtype,
        )
        self.memrl_encoder = F1TitansMemRLBeliefEncoder6(self._rl_cfg, dtype=dtype)
        self.epist_head = _StrictFP32Linear(4, 1, bias=True, dtype=dtype)
        nn.init.constant_(self.epist_head.weight, 0.25)
        nn.init.constant_(self.epist_head.bias, -1.5)
        self.register_buffer("_fm8_lut", _build_fm8_lut(torch.device("cpu")), persistent=False)

    def _require_submodules_if_enabled(self) -> None:
        if self.enabled and (
            self.memory is None
            or self.bimac is None
            or self.jepa_coupler is None
            or self.memrl_encoder is None
            or self.epist_head is None
        ):
            raise Wave6F1ContractError(
                "F1Wave6UpgradeBundle initialized with enabled=False has 0 allocated parameters; "
                "construct with F1Wave6BundleConfig(enabled=True) to enable active forward."
            )

    def init_memory_state(self, *, device: torch.device | None = None) -> F1HopeAtlasState6:
        """Initialize persistent 3-memory state on `device` (works both ON and OFF)."""
        if self.memory is not None:
            return self.memory.init_state(device=device)
        dev = torch.device("cpu") if device is None else device
        return _init_hope_atlas_state_from_cfg(self._mem_cfg, device=dev)

    def _compute_epistemic_from_read(
        self,
        read_out: dict[str, Tensor],
        state: F1HopeAtlasState6,
        *,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        self._require_submodules_if_enabled()
        if self.epist_head is None:
            raise Wave6F1ContractError("epist_head unavailable")
        r_unc = read_out["idio_uncertainty"]
        r_sim = read_out["l3_max_sim"]
        r_ent = read_out["l3_entropy"]
        n_a = int(r_unc.shape[0])
        dev = r_unc.device
        dt = r_unc.dtype
        lut = self._fm8_lut.to(device=dev)
        pidx, legal = _map_fm8_codes_to_pidx(fm8_codes, n_a, dev, lut)
        ok = _resolve_valid_1d(n_a, dev, valid_mask, r_unc, r_sim, r_ent) & legal
        part_snr = state.last_surprise_snr.to(device=dev, dtype=dt)[pidx]
        raw_feats = torch.stack((r_unc, (1.0 - r_sim).clamp(0.0, 2.0), r_ent, part_snr), dim=-1)
        # Double-`where` BEFORE `self.epist_head` so masked NaN NEVER poisons `epist_head.grad`!
        feats_ok = ok[:, None] & torch.isfinite(raw_feats)
        feats = torch.where(feats_ok, raw_feats, torch.zeros_like(raw_feats))
        ep = F.softplus(self.epist_head(feats).squeeze(-1))
        return torch.where(ok, ep, torch.zeros_like(ep))

    def _expand_3d_aux_inputs(
        self,
        b_sz: int,
        l_len: int,
        device: torch.device,
        asset_uid: Tensor | None,
        fm8_codes: Tensor | None,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor | None, Tensor]:
        """Expand 3D `[B, L, D]` auxiliary metadata cleanly with `0` cross-asset UID mixing!"""
        vm_2d = _normalize_valid_mask_2d(valid_mask, b_sz, l_len, device)
        if asset_uid is None:
            if b_sz > self._mem_cfg.u_max:
                raise Wave6F1ContractError(
                    f"Implicit 3D asset_uid requires B={b_sz} <= u_max={self._mem_cfg.u_max}"
                )
            # Asset `b` keeps its OWN canonical `uid = b` across all `L` bars!
            au_flat = (
                torch.arange(b_sz, dtype=torch.int64, device=device)[:, None]
                .expand(b_sz, l_len)
                .reshape(-1)
            )
        else:
            au = _validate_int_tensor(asset_uid, "asset_uid")
            if au.ndim == 1 and int(au.shape[0]) == b_sz:
                au_flat = (
                    au.to(device=device, dtype=torch.int64)[:, None].expand(b_sz, l_len).reshape(-1)
                )
            elif au.ndim == 2 and tuple(au.shape) == (b_sz, l_len):
                au_flat = au.to(device=device, dtype=torch.int64).reshape(-1)
            elif au.ndim == 2 and l_len != 1 and tuple(au.shape) == (b_sz, 1):
                au_flat = au.to(device=device, dtype=torch.int64).expand(b_sz, l_len).reshape(-1)
            else:
                raise Wave6F1ContractError(
                    f"3D asset_uid shape mismatch: expected ({b_sz},) or ({b_sz}, {l_len}), "
                    f"got {tuple(au.shape)}"
                )

        if fm8_codes is None:
            fm_flat = None
        else:
            fc = _validate_int_tensor(fm8_codes, "fm8_codes")
            if fc.ndim == 1 and int(fc.shape[0]) == b_sz:
                fm_flat = (
                    fc.to(device=device, dtype=torch.int64)[:, None].expand(b_sz, l_len).reshape(-1)
                )
            elif fc.ndim == 2 and tuple(fc.shape) == (b_sz, l_len):
                fm_flat = fc.to(device=device, dtype=torch.int64).reshape(-1)
            elif fc.ndim == 2 and l_len != 1 and tuple(fc.shape) == (b_sz, 1):
                fm_flat = fc.to(device=device, dtype=torch.int64).expand(b_sz, l_len).reshape(-1)
            else:
                raise Wave6F1ContractError(
                    f"3D fm8_codes shape mismatch: expected ({b_sz},) or ({b_sz}, {l_len}), "
                    f"got {tuple(fc.shape)}"
                )
        return au_flat, fm_flat, vm_2d

    def get_epistemic_uncertainty(
        self,
        x: Tensor,
        *,
        state: F1HopeAtlasState6 | None = None,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        cur_day: int | None = None,
    ) -> Tensor:
        """Compute per-asset epistemic uncertainty `[N]` (or `[B, L]`); exact `0.0` when OFF."""
        validate_strict_fp32_fp64(x, "x")
        if cur_day is not None:
            _req_int(cur_day, "cur_day")
        if x.ndim == 2:
            if int(x.shape[1]) != self.d_model:
                raise Wave6F1ContractError(f"Expected x [N, {self.d_model}], got {tuple(x.shape)}")
            n_a = int(x.shape[0])
            _normalize_valid_mask_1d(valid_mask, n_a, x.device)
            if not self.enabled:
                return torch.zeros((n_a,), dtype=x.dtype, device=x.device)
            self._require_submodules_if_enabled()
            assert_mem = self.memory
            if assert_mem is None:
                raise Wave6F1ContractError("memory unavailable")
            st = self.init_memory_state(device=x.device) if state is None else state
            read_out = assert_mem.read(
                x,
                st,
                asset_uid=asset_uid,
                fm8_codes=fm8_codes,
                valid_mask=valid_mask,
                cur_day=cur_day,
            )
            return self._compute_epistemic_from_read(
                read_out, st, fm8_codes=fm8_codes, valid_mask=valid_mask
            )
        if x.ndim == 3:
            if int(x.shape[2]) != self.d_model:
                raise Wave6F1ContractError(
                    f"Expected x [B, L, {self.d_model}], got {tuple(x.shape)}"
                )
            b_sz, l_len, _ = x.shape
            if l_len < 1:
                raise Wave6F1ContractError(f"3D segment length L must be >= 1, got {l_len}")
            au_flat, fm_flat, vm_2d = self._expand_3d_aux_inputs(
                b_sz, l_len, x.device, asset_uid, fm8_codes, valid_mask
            )
            if not self.enabled:
                return torch.zeros((b_sz, l_len), dtype=x.dtype, device=x.device)
            self._require_submodules_if_enabled()
            assert_mem = self.memory
            if assert_mem is None:
                raise Wave6F1ContractError("memory unavailable")
            st = self.init_memory_state(device=x.device) if state is None else state
            x_flat = x.reshape(b_sz * l_len, self.d_model)
            vm_flat = vm_2d.reshape(-1)
            ro = assert_mem.read(
                x_flat,
                st,
                asset_uid=au_flat,
                fm8_codes=fm_flat,
                valid_mask=vm_flat,
                cur_day=cur_day,
            )
            return self._compute_epistemic_from_read(
                ro, st, fm8_codes=fm_flat, valid_mask=vm_flat
            ).reshape(b_sz, l_len)
        raise Wave6F1ContractError(
            f"Expected x to be 2D [N, D] or 3D [B, L, D], got shape {tuple(x.shape)}"
        )

    def encode(
        self,
        x: Tensor,
        *,
        state: F1HopeAtlasState6 | None = None,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        cur_day: int | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Encode `x` (`[N, D]` single-session cross-section OR `[B, L, D]` temporal segment).

        Returns `(h_out, epistemic_std, aux_dict)`.
        When `self.enabled=False`, returns `(x.clone(), zeros, {})` (`0-ULP` `-0.0` parity!).
        """
        validate_strict_fp32_fp64(x, "x")
        if cur_day is not None:
            _req_int(cur_day, "cur_day")
        if x.ndim not in (2, 3) or int(x.shape[-1]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected x [N, {self.d_model}] or [B, L, {self.d_model}], got {tuple(x.shape)}"
            )
        if x.ndim == 2:
            vm_1d = _normalize_valid_mask_1d(valid_mask, int(x.shape[0]), x.device)
        else:
            if int(x.shape[1]) < 1:
                raise Wave6F1ContractError(
                    f"3D segment length L must be >= 1, got {int(x.shape[1])}"
                )
            vm_1d = None
        if dt_cal is not None:
            validate_strict_fp32_fp64(dt_cal, "dt_cal")
        if dtau_vol is not None:
            validate_strict_fp32_fp64(dtau_vol, "dtau_vol")

        if not self.enabled:
            if x.ndim == 3:
                _normalize_valid_mask_2d(valid_mask, int(x.shape[0]), int(x.shape[1]), x.device)
            ep_zero = torch.zeros(x.shape[:-1], dtype=x.dtype, device=x.device)
            return _identity_passthru(x), ep_zero, {}

        self._require_submodules_if_enabled()
        mem_mod = self.memory
        bimac_mod = self.bimac
        if mem_mod is None or bimac_mod is None:
            raise Wave6F1ContractError("submodules unavailable")

        dev = x.device
        st = self.init_memory_state(device=dev) if state is None else state
        with _autocast_off_ctx(dev):
            if x.ndim == 2:
                n_a = int(x.shape[0])
                lut = self._fm8_lut.to(device=dev)
                _, legal_2d = _map_fm8_codes_to_pidx(fm8_codes, n_a, dev, lut)
                row_ok = (
                    (
                        vm_1d
                        if vm_1d is not None
                        else torch.ones((n_a,), dtype=torch.bool, device=dev)
                    )
                    & legal_2d
                    & torch.isfinite(x).all(dim=-1)
                )
                read_out = mem_mod.read(
                    x,
                    st,
                    asset_uid=asset_uid,
                    fm8_codes=fm8_codes,
                    valid_mask=row_ok,
                    cur_day=cur_day,
                )
                c_dt_2d = None if dt_cal is None else dt_cal.reshape(n_a, 1)
                c_dv_2d = None if dtau_vol is None else dtau_vol.reshape(n_a, 1)
                h_seq = bimac_mod(
                    x.unsqueeze(1),
                    read_out["m_total"].unsqueeze(1),
                    r_l3_prefix=read_out["r_l3"],
                    dt_cal=c_dt_2d,
                    dtau_vol=c_dv_2d,
                    valid_mask=row_ok.unsqueeze(1),
                )
                h_out = torch.where(row_ok[:, None], h_seq.squeeze(1), torch.zeros_like(x))
                epist = self._compute_epistemic_from_read(
                    read_out, st, fm8_codes=fm8_codes, valid_mask=row_ok
                )
                rl_feat5 = F1TitansMemRLBeliefEncoder6.extract_frozen_5features(
                    st, read_out, valid_mask=row_ok
                )
                aux = {
                    "m_sys": read_out["m_sys"],
                    "m_idio": read_out["m_idio"],
                    "r_l3": read_out["r_l3"],
                    "m_total": read_out["m_total"],
                    "l3_weights": read_out["l3_weights"],
                    "l3_outcomes": read_out["l3_outcomes"],
                    "l3_max_sim": read_out["l3_max_sim"],
                    "l3_entropy": read_out["l3_entropy"],
                    "idio_uncertainty": read_out["idio_uncertainty"],
                    "memrl_features": rl_feat5,
                }
                return h_out, epist, aux

            # 3D temporal segment `[B, L, D]`
            b_sz, l_len, _ = x.shape
            au_flat, fm_flat, vm_2d = self._expand_3d_aux_inputs(
                b_sz, l_len, dev, asset_uid, fm8_codes, valid_mask
            )
            lut = self._fm8_lut.to(device=dev)
            _, legal_flat = _map_fm8_codes_to_pidx(fm_flat, b_sz * l_len, dev, lut)
            bar_ok = vm_2d & legal_flat.reshape(b_sz, l_len) & torch.isfinite(x).all(dim=-1)
            vm_flat = bar_ok.reshape(-1)

            x_flat = x.reshape(b_sz * l_len, self.d_model)
            read_out = mem_mod.read(
                x_flat,
                st,
                asset_uid=au_flat,
                fm8_codes=fm_flat,
                valid_mask=vm_flat,
                cur_day=cur_day,
            )
            m_tot_3d = read_out["m_total"].reshape(b_sz, l_len, self.d_model)
            r_l3_first = read_out["r_l3"].reshape(b_sz, l_len, self.d_model)[:, 0, :]
            h_out = bimac_mod(
                x,
                m_tot_3d,
                r_l3_prefix=r_l3_first,
                dt_cal=dt_cal,
                dtau_vol=dtau_vol,
                valid_mask=bar_ok,
            )
            h_out = torch.where(bar_ok[:, :, None], h_out, torch.zeros_like(h_out))
            epist = self._compute_epistemic_from_read(
                read_out, st, fm8_codes=fm_flat, valid_mask=vm_flat
            ).reshape(b_sz, l_len)
            aux = {
                "m_sys": read_out["m_sys"].reshape(b_sz, l_len, self.d_model),
                "m_idio": read_out["m_idio"].reshape(b_sz, l_len, self.d_model),
                "r_l3": read_out["r_l3"].reshape(b_sz, l_len, self.d_model),
                "m_total": m_tot_3d,
                "l3_entropy": read_out["l3_entropy"].reshape(b_sz, l_len),
                "idio_uncertainty": read_out["idio_uncertainty"].reshape(b_sz, l_len),
            }
            return h_out, epist, aux

    def step_matured(
        self,
        x_origin: Tensor,
        v_matured: Tensor,
        state: F1HopeAtlasState6,
        *,
        mat_day: int,
        cur_day: int,
        asset_uid: Tensor | None = None,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        liquidity_weights: Tensor | None = None,
        l3_surprise_score: float | Tensor | None = None,
        l3_matured_outcome: Tensor | None = None,
        l3_origin_day: int | None = None,
        surprise_mult: float = 1.0,
        detach_state: bool = True,
    ) -> tuple[F1HopeAtlasState6, dict[str, Tensor]]:
        """Advance 3-memory state strictly from matured `(mat_day < cur_day)` data (`0-ULP` OFF)."""
        # Fail-closed validation BEFORE `if not self.enabled:` (`#2081 [W4F1-CARBON-P0-10]`)!
        validate_strict_fp32_fp64(x_origin, "x_origin")
        validate_strict_fp32_fp64(v_matured, "v_matured")
        if not isinstance(state, F1HopeAtlasState6):
            raise Wave6F1ContractError(f"Expected F1HopeAtlasState6, got {type(state).__name__}")
        m_day = _req_int(mat_day, "mat_day")
        c_day = _req_int(cur_day, "cur_day")
        if m_day >= c_day:
            raise Wave6F1TemporalSealError(
                f"TEMPORAL_SEAL_BREACH: matured update requires mat_day ({m_day}) "
                f"< cur_day ({c_day})"
            )
        if l3_origin_day is not None:
            o_day = _req_int(l3_origin_day, "l3_origin_day")
            commit_day_val = max(m_day, o_day + self._mem_cfg.l3_outcome_horizon_days)
            if commit_day_val >= c_day:
                raise Wave6F1TemporalSealError(
                    f"L3_OUTCOME_SEAL_BREACH: commit_day ({commit_day_val}) >= cur_day ({c_day})"
                )
        if l3_matured_outcome is not None:
            validate_strict_fp32_fp64(l3_matured_outcome, "l3_matured_outcome")
            if tuple(l3_matured_outcome.shape) != (_L3_OUTCOME_DIM,):
                raise Wave6F1ContractError(
                    f"l3_matured_outcome must have shape ({_L3_OUTCOME_DIM},)"
                )
        if liquidity_weights is not None:
            validate_strict_fp32_fp64(liquidity_weights, "liquidity_weights")
        if isinstance(l3_surprise_score, Tensor):
            validate_strict_fp32_fp64(l3_surprise_score, "l3_surprise_score")
        _req_float(surprise_mult, "surprise_mult", strict_lo=0.0, hi=4.0)
        _req_bool(detach_state, "detach_state")
        if x_origin.ndim != 2 or int(x_origin.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"x_origin shape mismatch: expected [N, {self.d_model}], "
                f"got {tuple(x_origin.shape)}"
            )
        if tuple(v_matured.shape) != tuple(x_origin.shape):
            raise Wave6F1ContractError(
                f"v_matured shape {tuple(v_matured.shape)} != x_origin {tuple(x_origin.shape)}"
            )

        if not self.enabled:
            dev = x_origin.device
            return state, {
                "max_contraction_norm": torch.zeros((), dtype=torch.float64, device=dev),
                "mean_snr_gate": torch.zeros((), dtype=torch.float64, device=dev),
                "l3_wrote": torch.zeros((), dtype=torch.bool, device=dev),
            }
        self._require_submodules_if_enabled()
        if self.memory is None:
            raise Wave6F1ContractError("memory unavailable")
        return self.memory.step_matured(
            x_origin,
            v_matured,
            state,
            mat_day=mat_day,
            cur_day=cur_day,
            asset_uid=asset_uid,
            fm8_codes=fm8_codes,
            valid_mask=valid_mask,
            liquidity_weights=liquidity_weights,
            l3_surprise_score=l3_surprise_score,
            l3_matured_outcome=l3_matured_outcome,
            l3_origin_day=l3_origin_day,
            surprise_mult=surprise_mult,
            detach_state=detach_state,
        )

    def compute_jepa_loss(
        self,
        z_ctx: Tensor,
        z_targets: Tensor,
        aux_dict: dict[str, Tensor],
        *,
        fm8_codes: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        era_absent: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute awakened 3-memory JEPA + Dual-Stream SIGReg loss (`0` when OFF)."""
        # Fail-closed validation BEFORE `if not self.enabled:` (`#2081 [W4F1-CARBON-P0-10]`)!
        validate_strict_fp32_fp64(z_ctx, "z_ctx")
        validate_strict_fp32_fp64(z_targets, "z_targets")
        if z_ctx.ndim != 2 or int(z_ctx.shape[1]) != self.d_model:
            raise Wave6F1ContractError(
                f"Expected z_ctx [N, {self.d_model}], got {tuple(z_ctx.shape)}"
            )
        n_a = int(z_ctx.shape[0])
        n_h = len(self.config.jepa_horizons)
        if z_targets.ndim != 3 or tuple(z_targets.shape) != (n_a, n_h, self.d_model):
            raise Wave6F1ContractError(
                f"Expected z_targets [N, {n_h}, {self.d_model}], got {tuple(z_targets.shape)}"
            )
        if dt_cal is not None:
            validate_strict_fp32_fp64(dt_cal, "dt_cal")
        if dtau_vol is not None:
            validate_strict_fp32_fp64(dtau_vol, "dtau_vol")
        if era_absent is not None:
            validate_strict_fp32_fp64(era_absent, "era_absent")
        _normalize_valid_mask_1d(valid_mask, n_a, z_ctx.device)

        if not self.enabled:
            dev = z_ctx.device
            z0 = torch.zeros((), dtype=torch.float64, device=dev)
            return {
                "loss_total": z0,
                "loss_jepa": z0,
                "loss_sigreg": z0,
                "preds": z_ctx.unsqueeze(1).expand(n_a, n_h, self.d_model).clone(),
                "surprise_mult": torch.ones((), dtype=torch.float64, device=dev),
            }
        self._require_submodules_if_enabled()
        if self.jepa_coupler is None:
            raise Wave6F1ContractError("jepa_coupler unavailable")
        return self.jepa_coupler.compute_loss(
            z_ctx,
            z_targets,
            aux_dict["m_sys"],
            aux_dict["m_idio"],
            aux_dict["r_l3"],
            fm8_codes=fm8_codes,
            valid_mask=valid_mask,
            l3_entropy=aux_dict.get("l3_entropy"),
            dt_cal=dt_cal,
            dtau_vol=dtau_vol,
            era_absent=era_absent,
        )

    def encode_rl_belief(
        self,
        obs_window: Tensor,
        mem_features_window: Tensor,
    ) -> dict[str, Tensor]:
        """Encode Phase-4 `Wave 4E` hippocampal belief state (`tanh(s)` fallback when OFF)."""
        validate_strict_fp32_fp64(obs_window, "obs_window")
        validate_strict_fp32_fp64(mem_features_window, "mem_features_window")
        if obs_window.ndim != 3 or int(obs_window.shape[-1]) != self._rl_cfg.obs_dim:
            raise Wave6F1ContractError(
                f"Expected obs_window [B, W, {self._rl_cfg.obs_dim}], got {tuple(obs_window.shape)}"
            )
        b_sz, w_len, _ = obs_window.shape
        if w_len < 1:
            raise Wave6F1ContractError(f"obs_window length W must be >= 1, got {w_len}")
        if tuple(mem_features_window.shape) != (b_sz, w_len, MEMRL_HIPPOCAMPAL_FEATURE_DIM):
            raise Wave6F1ContractError(
                f"Expected mem_features_window {(b_sz, w_len, MEMRL_HIPPOCAMPAL_FEATURE_DIM)}, "
                f"got {tuple(mem_features_window.shape)}"
            )
        if not self.enabled:
            dev = obs_window.device
            dt = obs_window.dtype
            with _autocast_off_ctx(dev):
                obs_safe = torch.where(
                    torch.isfinite(obs_window), obs_window, torch.zeros_like(obs_window)
                )
                return {
                    "belief": torch.tanh(obs_safe[:, -1, :]),
                    "conviction_scale": torch.ones((b_sz,), dtype=dt, device=dev),
                    "deadzone_band": torch.full((b_sz,), 0.05, dtype=dt, device=dev),
                }
        self._require_submodules_if_enabled()
        if self.memrl_encoder is None:
            raise Wave6F1ContractError("memrl_encoder unavailable")
        return self.memrl_encoder(obs_window, mem_features_window)


__all__ = [
    "FAMILY_CODE",
    "FM8_LEGAL_CODES",
    "MEMRL_HIPPOCAMPAL_FEATURE_DIM",
    "N_FM8_PARTITIONS",
    "POLAR_EXPRESS_COEFFS_5",
    "DualClockCTRoPE6",
    "F1Awakened3MemJEPACoupler6",
    "F1CausalBiMACBlock6",
    "F1CausalBiMACConfig6",
    "F1DelayedMaturationQueue6",
    "F1HopeAtlasConfig6",
    "F1HopeAtlasIdio3Mem6",
    "F1HopeAtlasState6",
    "F1TitansMemRLBeliefEncoder6",
    "F1TitansMemRLConfig6",
    "F1Wave6BundleConfig",
    "F1Wave6UpgradeBundle",
    "StandaloneF1ViolationError",
    "StrictFP32ViolationError",
    "Wave6F1ContractError",
    "Wave6F1TemporalSealError",
    "build_causal_bimac_mask",
    "compute_module_param_sha256",
    "polar_express_batched_strict_fp32",
    "validate_f1_standalone",
    "validate_strict_fp32_fp64",
]
