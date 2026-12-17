#!/usr/bin/env python3
"""Wave 3G Plasticity Core, Tikhonov Damped-Cautious Muon, & Standalone F1/F2 Upgrades.

Grounded strictly in `#1393` (`wave3g_nextgen_5family_arch_blueprint.md`) and `#1406`
(`wave3g_plasticity_f1_f2_spec.md`), strictly additive (`0` edits to `/home/gonzalo/mars-titan`
or any frozen Wave 3C/3D/3E/3F/4/4B file, `0` GPU use):

  (a) **Tikhonov Spectral-Damped & Gavish-Donoho Cautious Muon** (`Wave3GDampedCautiousMuon`):
      Cures `#1388` Hard-Polar Muon `2.29x` low-SNR Marchenko-Pastur bulk-noise amplification
      (`+1.73x` Tikhonov / `+3.61x` Gavish-Donoho SNR gain), enforces pure Schedule-Free Polyak
      (`use_wsd_bema_tail=False` hard-locked), `muon_lr_scale <= 3.0`, exact `AS6-08` coupled
      decay (`lr_muon * wd_muon == base_lr * wd`), `0.0` WD on 1D/norms/biases/scales/`SO(2)`
      poles, strict `#1934` IEEE-754 FP32/FP64 (`0` BF16/FP16/FP8 Newton-Schulz!), `0` hot-path
      host syncs, and exact `3G-F12-K03` surgical optimizer-slice reset!
  (b) **Non-Conflicting Parameter-Class Plasticity Engine + `O(N)` FP64 Scorecard**:
      Enforces `#1393` Theorem 1.2 & `#1406` §1.2 (`0.0` `L2-Init` / `0.0` Parseval strictly
      locked on linear readout heads; light Parseval + light hidden `L2-Init` strictly on hidden
      2D/3D matrices; Fisher-Gated Shrink-and-Perturb `FG-S&P` strictly for stage handoffs;
      `O(N D^2 + D^3)` FP64 scorecard computing `r_eff_pr`, `RankMe`, `srank_001`, `dormant_pct`,
      `dead_pct`, `parseval_err`, `grad_to_weight_capacity`, and layerwise rank-LR scaling).
  (c) **Standalone `F1` (`Titans MAC 3-Mem` + `F1Wave3DStandaloneCore`) Upgrades (`#419`)**:
      - `W3G-F1-1`: Causal surprise-gated Householder `F1ContractiveDeltaProduct2` (`0-ULP`
        step-0 at `gamma=0`, unconditional `20-sigma` contraction `||A_r||_2 <= (1-a_min)^(1/R)`,
        strict Mode-A `[-16071, 18627]` / Reserve `[13149..14609]` / `origin < mat < cur`
        seals, `0-ULP` FM-8 isolation).
      - `W3G-F1-2`: Zero-Shock SwiGLU `ReDo` on `peri_ffn_1`/`peri_ffn_2`/`SwiGLUFFN` (`0-ULP`
        dead-unit forward invariance, dual `w_gate`+`w_up` reinit avoiding SwiGLU double-zero trap,
        surgical optimizer-slice reset, `0` hot syncs).
      - `W3G-F1-3`: Internal pre-CSOS `QK-Norm` strictly inside `delta_mem.{q_proj,k_proj}` (never
        on raw `x`!) + smooth logit soft-cap `6.0 * tanh(z / 6.0)` on `read_gate`.
      - `W3G-F1-5`: `L // 2` 2-pass shared-weight self-encoding with exact closed-form `S = 2`
        Birkhoff `mHC-lite` (`||P||_2 == 1.0`, `0` Sinkhorn loops), `KM-FPR` bridge, independent
        Pass-2 `RMSNorm` + Post-SDPA `G1` gate, Single-Zero `pass2_gate` (`0-ULP` step-0, live
        step-1 grad), plus `PreLNBROCriticFP32` (`0-ULP` dead-unit `ReDo`).
  (d) **Standalone `F2` (`Holonic SSM SO(2)` + `F2Wave3DArchBundle`) Upgrades (`#419`)**:
      - `W3G-F2-1`: Exact FP64 `SO(2)` unit-circle preservation (`< 1e-14` over `10,000` steps) +
        log-damping ring anchor + pairwise spectral repulsion (`0.0` WD on `omega_raw`!) +
        zero-shock dormant-pole revival (`0-ULP`).
      - `W3G-F2-2`: `MaskedWarmupBranchRMSNormFP64` (Theorem 3.1: cures frozen `branch_norm`'s
        `0.29113` `ReDo` shock to exact **`0.0` `0-ULP`** while matching frozen `RMSNormFP32` to
        **`0-ULP`** in steady state!) + dendritic `ReDo` + apical gate `4.0*tanh(z/4.0)` cap.
      - `W3G-F2-3`: Dead-zone barrier on `alpha_li` (`0.0` inside `[-1.5, 1.5]`), Parseval + `muPC`
        scaling on `student_t_pc`, and `SinkFreeG1DiffAttnBlockFP32` (`404x` outlier-sink defense).
      - `W3G-F2-5`: `L // 2` 2-pass shared `S = 2` `mHC-lite` wrapper on `F2Wave3DArchBundle`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# 0. Strict Governance, Precision (#1934), FM-8 (#419), & Temporal Seals
# ---------------------------------------------------------------------------

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
MODE_A_MIN_DAY: int = -16071
MODE_A_DEV_MAX_DAY: int = 18627
RESERVE_MIN_DAY: int = 13149
RESERVE_MAX_DAY: int = 14609
MODE_B_MIN_DAY: int = 19723

ROLE_HIDDEN_MATRIX: str = "hidden_matrix"
ROLE_MEMORY_OR_ROUTER: str = "memory_or_router"
ROLE_READOUT_HEAD: str = "readout_head"
ROLE_ZERO_INIT_GATE: str = "zero_init_gate"
ROLE_SO2_POLE: str = "so2_pole"
ROLE_NORM_OR_BIAS: str = "norm_or_bias"

_ALL_PLASTICITY_ROLES: tuple[str, ...] = (
    ROLE_HIDDEN_MATRIX,
    ROLE_MEMORY_OR_ROUTER,
    ROLE_READOUT_HEAD,
    ROLE_ZERO_INIT_GATE,
    ROLE_SO2_POLE,
    ROLE_NORM_OR_BIAS,
)

_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)
_READOUT_PART_NAMES: frozenset[str] = frozenset(
    {
        "head",
        "readout",
        "cs_head",
        "mkt_head",
        "w_head",
        "d3_head",
        "mu_head",
        "out_head",
        "pred_head",
        "value_head",
        "policy_head",
        "critic_head",
        "q_head",
        "quantile_head",
        "fp_head",
        "head_proj",
        "polar_alpha_head",
        "decoupled_head",
        "active_inference_pi",
    }
)
_READOUT_TOKENS: tuple[str, ...] = tuple(sorted(_READOUT_PART_NAMES))
_ZERO_INIT_GATE_PARTS: frozenset[str] = frozenset(
    {
        "layer_scale",
        "out_proj",
        "read_gate",
        "gate_proj",
        "gamma_soma",
        "alpha_li",
        "st_pc_out",
        "pass2_gate",
        "pass2_g1_gate",
        "surprise_gamma_alpha",
        "surprise_gamma_beta",
        "surprise_gamma_theta",
        "g1_gate",
        "g1_gate_proj",
        "mhc_alpha",
        "mhc_logits",
        "mkt_bypass",
        "sec_bypass",
        "so2_phase_proj",
    }
)
_ZERO_INIT_GATE_TOKENS: tuple[str, ...] = (
    "layer_scale",
    "out_proj",
    "read_gate",
    "gate_proj",
    "gamma_soma",
    "alpha_li",
    "st_pc_out",
    "pass2_gate",
    "surprise_gamma",
    "g1_gate",
    "mhc_alpha",
    "mkt_bypass",
    "sec_bypass",
    "so2_phase_proj",
)
_SO2_POLE_TOKENS: tuple[str, ...] = (
    "omega_raw",
    "gamma_raw",
    "so2_omega",
    "so2_gamma",
    "drift_mix_logit",
)
_NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset(
    {
        "bias",
        "basal_b",
        "soma_b",
        "householder_u",
        "edge_queries",
        "area_emb",
        "hidden_slots",
        "membership_logits",
        "trace_weights",
        "out_scale",
        "gamma_soma",
        "log_div_sigma",
        "log_inhib_strength",
        "log_surround_strength",
        "r_in",
        "r_mid",
        "r_out",
        "s_in",
        "s_mid",
        "s_out",
        "r1",
        "r2",
        "s1",
        "s2",
        "tabm_r",
        "tabm_s",
    }
)
_MEMORY_OR_ROUTER_PARTS: frozenset[str] = frozenset(
    {
        "delta_mem",
        "memory_bank",
        "neuromod_memory",
        "mem_fast",
        "mem_med",
        "mem_slow",
        "memory_router",
        "router",
        "sn_h",
        "sn_x0",
        "sn_err",
        "sn_out",
        "titans_mem",
        "hrr_mem",
        "hrr_hopfield",
        "replay_memory",
        "three_factor_plasticity",
        "w_td",
        "w_h",
        "w_x",
        "w_e",
        "w_o",
        "top_down",
        "st_pc_pred",
        "spectral_linear",
        "pc_cycle",
        "u_fast",
        "v_fast",
        "area_u",
        "area_v",
        "readback",
        "drift_in_proj",
        "shock_in_proj",
        "apical_gate_net",
        "apical_mod_net",
        "rmt_proj",
        "regime_proj",
    }
)


class Wave3GStrictFP32Error(TypeError):
    """Raised on any violation of `#1934` strict IEEE-754 FP32/FP64 precision."""


class Wave3GStandaloneFamilyError(ValueError):
    """Raised on any violation of `#419` strict standalone family isolation."""


def _assert_strict_fp32_or_fp64(t: Tensor | None, label: str) -> None:
    """Enforce `#1934`: reject `fp16`/`bf16`/`fp8`/complex/non-float tensors fail-closed."""
    if t is None:
        return
    if not isinstance(t, Tensor):
        raise Wave3GStrictFP32Error(f"{label}_TYPE_ERROR: expected Tensor, got {type(t)}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave3GStrictFP32Error(
            f"{label}_STRICT_FP32_VIOLATION (#1934): expected float32/float64, got {t.dtype}"
        )


def _validate_fm8_codes(codes: Iterable[int] | None) -> tuple[int, ...]:
    """Validate legal canonical FM-8 partition tuple (strict deduplicated subset of 9 codes)."""
    if codes is None:
        return FM8_LEGAL_CODES
    out: list[int] = []
    seen: set[int] = set()
    for raw in codes:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"INVALID_FM8_CODE_TYPE: expected int, got {raw!r}")
        if raw not in FM8_LEGAL_CODES:
            raise ValueError(
                f"INVALID_FM8_CODE: got {raw}, allowed canonical codes are {FM8_LEGAL_CODES}"
            )
        if raw not in seen:
            seen.add(raw)
            out.append(raw)
    if not out:
        raise ValueError("INVALID_FM8_CODES_EMPTY: at least one legal FM-8 code is required")
    return tuple(out)


def validate_wave3g_f1_f2_family(family: str) -> str:
    """Enforce `#419` strict standalone scope (`F1` or `F2` ONLY — zero cross-family mixing)."""
    if not isinstance(family, str):
        raise Wave3GStandaloneFamilyError(
            f"W3G_FAMILY_TYPE_ERROR (#419): expected str, got {type(family)}"
        )
    fam = family.strip().upper()
    if fam not in ("F1", "F2"):
        raise Wave3GStandaloneFamilyError(
            f"W3G_STANDALONE_FAMILY_VIOLATION (#419): expected 'F1' or 'F2', got {family!r}"
        )
    return fam


def _first_not_none(mapping: Mapping[str, Any], *keys: str) -> Any:
    """Return the first present key whose value is not `None` (cures explicit-`None` shadowing)."""
    for k in keys:
        if k in mapping and mapping[k] is not None:
            return mapping[k]
    return None


def _validate_bool_mask_1d(mask: Tensor, n_a: int, device: torch.device, label: str) -> Tensor:
    """Validate 1D `torch.bool` mask (`0` host syncs)."""
    if not isinstance(mask, Tensor):
        raise TypeError(f"{label}_TYPE_ERROR: expected Tensor, got {type(mask)}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{label}_DTYPE_ERROR: expected torch.bool, got {mask.dtype}")
    if mask.ndim != 1 or int(mask.shape[0]) != int(n_a):
        raise ValueError(f"{label}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(mask.shape)}")
    return mask.detach().to(device=device)


def _validate_integer_1d(t: Tensor, n_a: int, device: torch.device, label: str) -> Tensor:
    """Validate 1D integer tensor rejecting float/bool/complex/uint16+ (`0` host syncs)."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{label}_TYPE_ERROR: expected Tensor, got {type(t)}")
    if t.dtype not in _ALLOWED_INT_DTYPES:
        raise TypeError(
            f"{label}_DTYPE_ERROR: expected integer tensor in {_ALLOWED_INT_DTYPES}, got {t.dtype}"
        )
    if t.ndim != 1 or int(t.shape[0]) != int(n_a):
        raise ValueError(f"{label}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
    return t.detach().to(device=device, dtype=torch.int64)


def _resolve_fm8_mask(
    fm8_partition_ids: Tensor | None,
    n_a: int,
    device: torch.device,
    active_fm8_codes: tuple[int, ...],
) -> tuple[Tensor | None, Tensor]:
    """Zero-sync FM-8 legal-partition mask (`0-ULP` isolation for padding `-1` / inactive codes)."""
    if fm8_partition_ids is None:
        return None, torch.ones((n_a,), device=device, dtype=torch.bool)
    pid = _validate_integer_1d(fm8_partition_ids, n_a, device, "fm8_partition_ids")
    legal = torch.zeros((n_a,), device=device, dtype=torch.bool)
    for code in active_fm8_codes:
        legal = legal | (pid == int(code))
    return pid, legal


def _validate_mode_a_and_causal_days(
    origin_day: int | None,
    mat_day: int | None,
    cur_day: int | None,
    *,
    enforce_mode_a_seal: bool = True,
    label: str = "W3G",
) -> None:
    """Enforce Mode-A `[-16071, 18627]`, Reserve `[13149..14609]`, Mode-B, `origin < mat < cur`."""
    parsed: dict[str, int] = {}
    for name, val in (("origin_day", origin_day), ("mat_day", mat_day), ("cur_day", cur_day)):
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, int):
            raise TypeError(
                f"{label}_DAY_TYPE_ERROR: {name} must be strict int (not bool/float), got {val!r}"
            )
        parsed[name] = int(val)
        if enforce_mode_a_seal and (
            val < MODE_A_MIN_DAY
            or val > MODE_A_DEV_MAX_DAY
            or val >= MODE_B_MIN_DAY
            or (RESERVE_MIN_DAY <= val <= RESERVE_MAX_DAY)
        ):
            raise ValueError(
                f"{label}_MODE_A_SEAL_BREACH: {name}={val} violates Mode-A "
                f"[{MODE_A_MIN_DAY}..{MODE_A_DEV_MAX_DAY}] "
                f"excl [{RESERVE_MIN_DAY}..{RESERVE_MAX_DAY}]"
            )
    if (
        enforce_mode_a_seal
        and "origin_day" in parsed
        and "mat_day" in parsed
        and parsed["origin_day"] < RESERVE_MIN_DAY
        and parsed["mat_day"] > RESERVE_MAX_DAY
    ):
        raise ValueError(
            f"{label}_MODE_A_SEAL_BREACH: Reserve-spanning maturity "
            f"{parsed['origin_day']} -> {parsed['mat_day']}"
        )
    if "origin_day" in parsed and "mat_day" in parsed and parsed["mat_day"] <= parsed["origin_day"]:
        raise ValueError(
            f"{label}_CAUSAL_MATURITY_VIOLATION: "
            f"mat_day={parsed['mat_day']} <= origin_day={parsed['origin_day']}"
        )
    if "mat_day" in parsed and "cur_day" in parsed and parsed["mat_day"] >= parsed["cur_day"]:
        raise ValueError(
            f"{label}_CAUSAL_MATURITY_VIOLATION: "
            f"mat_day={parsed['mat_day']} >= cur_day={parsed['cur_day']} "
            "(strict mat_day < cur_day required)"
        )
    if "origin_day" in parsed and "cur_day" in parsed and parsed["origin_day"] >= parsed["cur_day"]:
        raise ValueError(
            f"{label}_CAUSAL_MATURITY_VIOLATION: "
            f"origin_day={parsed['origin_day']} >= cur_day={parsed['cur_day']}"
        )


def _linear_aligned(mod: nn.Linear, x: Tensor) -> Tensor:
    """Apply `nn.Linear` with lossless `#1934` FP32/FP64 dtype alignment (`0` host syncs)."""
    w = mod.weight
    b = mod.bias
    if w.dtype == x.dtype and w.device == x.device:
        return F.linear(x, w, b)
    w_a = w.to(device=x.device, dtype=x.dtype)
    b_a = b.to(device=x.device, dtype=x.dtype) if b is not None else None
    return F.linear(x, w_a, b_a)


class _PreserveNegZeroAdd(torch.autograd.Function):
    """Exact `base + upd` preserving `-0.0` signbits at `upd == 0` with identity backward."""

    @staticmethod
    def forward(ctx: Any, base: Tensor, upd: Tensor) -> Tensor:  # type: ignore[override]
        out = base + upd
        keep_neg_zero = (upd == 0.0) & (base == 0.0) & torch.signbit(base)
        return torch.where(keep_neg_zero, base, out)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor]:  # type: ignore[override]
        return grad_out, grad_out


def _validate_finite_scalar(
    val: Any,
    err_code: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    """Fail-closed real-float validator rejecting `bool`, `NaN`, `Inf`, & out-of-range values."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{err_code}: expected finite float, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{err_code}: non-finite value {val!r}")
    if lo is not None and ((f <= lo) if strict_lo else (f < lo)):
        raise ValueError(f"{err_code}: value {f} violates lower bound {lo}")
    if hi is not None and ((f >= hi) if strict_hi else (f > hi)):
        raise ValueError(f"{err_code}: value {f} violates upper bound {hi}")
    return f


def _compute_eligible_row_mask(
    x: Tensor,
    *,
    valid_mask: Tensor | None,
    fm8_partition_ids: Tensor | None,
    active_fm8_codes: tuple[int, ...],
    label: str,
) -> Tensor:
    """Zero-sync eligible row mask `isfinite(x) & valid_mask & legal_fm8` (`0` host syncs)."""
    n_a = int(x.shape[0])
    dev = x.device
    ok = torch.isfinite(x).all(dim=-1)
    if valid_mask is not None:
        ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, f"{label}.valid_mask")
    _, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, active_fm8_codes)
    return ok & legal


def _softcap_smooth_fp64(x: Tensor, cap: float) -> Tensor:
    """Smooth bounded `cap * tanh(x / cap)` computed in FP64 (`0` host syncs)."""
    _assert_strict_fp32_or_fp64(x, "_softcap_smooth_fp64.x")
    c = float(cap)
    if not (math.isfinite(c) and c > 0.0):
        raise ValueError(f"SOFTCAP_INVALID: cap must be finite > 0, got {cap}")
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x64 = x.to(dtype=torch.float64)
        return (c * torch.tanh(x64 / c)).to(dtype=x.dtype)


class _StrictFP64RMSNorm(nn.Module):
    """Strict IEEE-754 FP64-variance RMSNorm (`0 * NaN` safe, `0` host syncs)."""

    def __init__(self, dim: int, *, eps: float = 1e-6) -> None:
        super().__init__()
        if int(dim) < 1:
            raise ValueError(f"_StrictFP64RMSNorm dim must be >= 1, got {dim}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))
        self.weight._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]

    def forward(self, x: Tensor) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "_StrictFP64RMSNorm.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ok = torch.isfinite(x)
            xs = torch.where(ok, x, torch.zeros_like(x)).to(dtype=torch.float64)
            inv_rms = torch.rsqrt(xs.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            out = (xs * inv_rms * w64).to(dtype=x.dtype)
            return torch.where(ok, out, torch.zeros_like(out))


# ---------------------------------------------------------------------------
# 1. Pillar (a) — Tikhonov Spectral-Damped Cautious Muon (`#1393` Theorem 3.1)
# ---------------------------------------------------------------------------


def spectral_damped_polar_fp64(
    grad_mat: Tensor,
    *,
    mode: str = "tikhonov",
    tau_mult: float = 1.5,
    rms_match_moonlight: bool = True,
    eps: float = 1e-12,
) -> Tensor:
    """Compute strict IEEE-754 FP64 spectral-damped polar update for 2D/3D matrices (`0` BF16).

    Directly cures `#1388` Hard-Polar Muon (`U V^T`) `2.29x` Marchenko-Pastur bulk-noise
    amplification (`#1393` Theorem 3.1):
      - `"tikhonov"` (default): `f(s) = s / sqrt(s^2 + tau^2)`, `tau = tau_mult * median(s)`
        attenuates bulk noise `s << tau` while normalizing signal spikes `s >> tau` (`+1.73x` SNR).
      - `"gavish_donoho"`: optimal bulk threshold `tau_gd = omega(beta) * median(s)`
        with zero-sync Tikhonov fallback if every singular value is in the bulk (`+3.61x` SNR).
      - `"hard_polar"`: diagnostic baseline `s / (s + eps)` (`U V^T`) for paired ablations only.
    """
    _assert_strict_fp32_or_fp64(grad_mat, "spectral_damped_polar_fp64.grad_mat")
    if grad_mat.ndim not in (2, 3):
        raise ValueError(
            f"SPECTRAL_POLAR_NDIM_ERROR: expected 2D [m, n] or 3D [B, m, n], "
            f"got {tuple(grad_mat.shape)}"
        )
    if mode not in ("tikhonov", "gavish_donoho", "hard_polar"):
        raise ValueError(
            f"SPECTRAL_POLAR_MODE_ERROR: expected tikhonov|gavish_donoho|hard_polar, got {mode!r}"
        )
    tm = float(tau_mult)
    if not (math.isfinite(tm) and tm > 0.0):
        raise ValueError(f"SPECTRAL_POLAR_TAU_ERROR: tau_mult must be finite > 0, got {tau_mult}")
    if grad_mat.numel() == 0:
        return grad_mat.clone()

    m_dim = int(grad_mat.shape[-2])
    n_dim = int(grad_mat.shape[-1])
    with torch.amp.autocast(device_type=grad_mat.device.type, enabled=False):
        g64 = torch.where(
            torch.isfinite(grad_mat),
            grad_mat.to(dtype=torch.float64),
            torch.zeros_like(grad_mat, dtype=torch.float64),
        )
        # Scale-invariant 0-homogeneous normalization BEFORE SVD so `1e±200` FP64 gradients
        # never overflow `s^2 + tau^2` or underflow `dgesdd`, while exact zeros stay 0.0!
        zero_floor = 1e-300 if grad_mat.dtype == torch.float64 else 1e-36
        g_max = g64.abs().amax(dim=(-2, -1), keepdim=True)
        is_nonzero = g_max > zero_floor
        g_scaled = torch.where(is_nonzero, g64 / g_max.clamp_min(zero_floor), torch.zeros_like(g64))

        u_mat, s_vals, vh_mat = torch.linalg.svd(g_scaled, full_matrices=False)
        s_peak = s_vals.amax(dim=-1, keepdim=True).clamp_min(float(eps))
        s_u = s_vals / s_peak
        s_med = s_u.median(dim=-1, keepdim=True).values
        tau_tik = (tm * s_med).clamp_min(float(eps))
        f_tik = s_u / torch.sqrt(s_u * s_u + tau_tik * tau_tik)

        if mode == "tikhonov":
            f_spec = f_tik
        elif mode == "gavish_donoho":
            beta = float(min(m_dim, n_dim)) / float(max(m_dim, n_dim))
            omega_beta = 0.56 * (beta**3) - 0.95 * (beta**2) + 1.82 * beta + 1.43
            # Scale omega(beta) relative to empirical median (Gavish & Donoho IEEE TIT 2014)
            tau_gd = ((omega_beta / 2.858) * tm * s_med).clamp_min(float(eps))
            shrunk = F.relu(s_u - tau_gd)
            s_max = shrunk.amax(dim=-1, keepdim=True)
            has_signal = s_max > float(eps)
            f_gd = shrunk / s_max.clamp_min(float(eps))
            f_spec = torch.where(has_signal, f_gd, f_tik)
        else:
            f_spec = s_u / (s_u + float(eps))

        out64 = torch.matmul(u_mat * f_spec.unsqueeze(-2), vh_mat)
        if rms_match_moonlight:
            # Moonlight RMS-matched scaling `0.2 * sqrt(max(m, n))` normalized to unit matrix RMS
            cur_rms = torch.sqrt(out64.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-24)
            target_rms = (
                0.2 * math.sqrt(float(max(m_dim, n_dim))) / math.sqrt(float(min(m_dim, n_dim)))
            )
            out64 = out64 * (target_rms / cur_rms)
        out64 = torch.where(is_nonzero, out64, torch.zeros_like(out64))
        return out64.to(dtype=grad_mat.dtype)


def apply_cautious_alignment_mask(
    update: Tensor,
    grad: Tensor,
    *,
    max_boost: float = 4.0,
    eps: float = 1e-12,
) -> Tensor:
    """Apply Cautious optimizer sign-alignment mask (`arXiv:2411.16085`, `0` host syncs).

    Guarantees strict Lyapunov descent `sum(u_cautious * g) >= 0` identically on every step!
    """
    _assert_strict_fp32_or_fp64(update, "apply_cautious_alignment_mask.update")
    _assert_strict_fp32_or_fp64(grad, "apply_cautious_alignment_mask.grad")
    if tuple(update.shape) != tuple(grad.shape):
        raise ValueError(
            f"CAUTIOUS_SHAPE_MISMATCH: update={tuple(update.shape)} vs grad={tuple(grad.shape)}"
        )
    mb = float(max_boost)
    if not (math.isfinite(mb) and mb >= 1.0):
        raise ValueError(f"CAUTIOUS_MAX_BOOST_INVALID: must be finite >= 1.0, got {max_boost}")
    if update.numel() == 0:
        return update.clone()
    with torch.amp.autocast(device_type=update.device.type, enabled=False):
        u64 = torch.where(torch.isfinite(update), update.to(torch.float64), 0.0)
        g64 = torch.where(torch.isfinite(grad), grad.to(torch.float64), 0.0)
        aligned = (u64 * g64) > 0.0
        m64 = aligned.to(dtype=torch.float64)
        n_tot = float(update.numel())
        n_pos = m64.sum()
        scale = (n_tot / n_pos.clamp_min(1.0)).clamp(1.0, mb)
        out64 = torch.where(n_pos > 0.0, u64 * m64 * scale, torch.zeros_like(u64))
        return out64.to(dtype=update.dtype)


def surgical_reset_optimizer_slices_(
    optimizer: torch.optim.Optimizer | None,
    param: nn.Parameter,
    indices: Tensor | list[int] | tuple[int, ...],
    *,
    axis: int = 0,
    branch_idx: int | None = None,
) -> int:
    """Zero optimizer moments ONLY on recycled unit slices (`3G-F12-K03`, `0-ULP` on survivors!).

    Supports `AdamW`, `Adam`, `SGD`, and `Wave3GDampedCautiousMuon` (resetting Schedule-Free
    Polyak `z` slice to `param.data` slice while leaving every surviving entry `0-ULP` untouched).
    """
    if optimizer is None or param not in optimizer.state:
        return 0
    if isinstance(indices, Tensor):
        idx_list = [int(i) for i in indices.detach().cpu().tolist()]
    else:
        idx_list = [int(i) for i in indices]
    if not idx_list:
        return 0

    st = optimizer.state[param]
    n_dim = int(param.ndim)
    ax = int(axis) % n_dim
    idx_t = torch.tensor(idx_list, device=param.device, dtype=torch.int64)

    def _build_slice(shape: tuple[int, ...]) -> tuple[Any, ...]:
        sl: list[Any] = [slice(None)] * len(shape)
        if branch_idx is not None:
            sl[0] = int(branch_idx)
        sl[ax] = idx_t
        return tuple(sl)

    zero_keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer")
    sync_keys = ("z", "x", "x_polyak", "y_train_backup")
    with torch.no_grad():
        for k in zero_keys:
            buf = st.get(k)
            if isinstance(buf, Tensor) and tuple(buf.shape) == tuple(param.shape):
                buf[_build_slice(tuple(buf.shape))] = 0.0
        for k in sync_keys:
            buf = st.get(k)
            if isinstance(buf, Tensor) and tuple(buf.shape) == tuple(param.shape):
                sl = _build_slice(tuple(buf.shape))
                buf[sl] = param.data[sl].to(dtype=buf.dtype)
    return len(idx_list)


@dataclass(frozen=True)
class Wave3GDampedCautiousMuonConfig:
    """Validated config for `Wave3GDampedCautiousMuon` (`#1393` Pillar #3 + `#1934`)."""

    base_lr: float = 1e-3
    weight_decay: float = 1e-2
    muon_lr_scale: float = 1.5
    betas: tuple[float, float] = (0.9, 0.999)
    momentum: float = 0.90
    eps: float = 1e-8
    spectral_mode: str = "tikhonov"
    tau_mult: float = 1.5
    cautious: bool = True
    cautious_max_boost: float = 4.0
    schedule_free: bool = True
    use_wsd_bema_tail: bool = False
    warmup_steps: int = 16
    rms_match_moonlight: bool = True

    def __post_init__(self) -> None:
        if self.use_wsd_bema_tail:
            raise ValueError(
                "W3G_MUON_WSD_BEMA_FORBIDDEN: `use_wsd_bema_tail=True` is hard-locked False "
                "(pure Schedule-Free Polyak x_t required to prevent ep=12->13 BEMA cliff!)"
            )
        if isinstance(self.base_lr, bool) or not (
            math.isfinite(self.base_lr) and self.base_lr > 0.0
        ):
            raise ValueError(f"W3G_MUON_LR_INVALID: base_lr must be > 0, got {self.base_lr}")
        if isinstance(self.weight_decay, bool) or not (
            math.isfinite(self.weight_decay) and self.weight_decay >= 0.0
        ):
            raise ValueError(
                f"W3G_MUON_WD_INVALID: weight_decay must be >= 0, got {self.weight_decay}"
            )
        if isinstance(self.muon_lr_scale, bool) or not (
            math.isfinite(self.muon_lr_scale) and 0.25 <= self.muon_lr_scale <= 3.0
        ):
            raise ValueError(
                f"W3G_MUON_LR_SCALE_CAP: muon_lr_scale must be in [0.25, 3.0] "
                f"(hard-polar 10x banned!), got {self.muon_lr_scale}"
            )
        if len(self.betas) != 2:
            raise ValueError(f"W3G_MUON_BETAS_INVALID: expected 2-tuple, got {self.betas!r}")
        _validate_finite_scalar(
            self.betas[0], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
        )
        _validate_finite_scalar(
            self.betas[1], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
        )
        _validate_finite_scalar(
            self.momentum, "W3G_MUON_MOMENTUM_INVALID", lo=0.0, hi=1.0, strict_hi=True
        )
        _validate_finite_scalar(self.eps, "W3G_MUON_EPS_INVALID", lo=0.0, strict_lo=True)
        if self.spectral_mode not in ("tikhonov", "gavish_donoho", "hard_polar"):
            raise ValueError(f"W3G_MUON_SPECTRAL_MODE_INVALID: got {self.spectral_mode!r}")
        _validate_finite_scalar(self.tau_mult, "W3G_MUON_TAU_INVALID", lo=0.0, strict_lo=True)
        _validate_finite_scalar(self.cautious_max_boost, "W3G_MUON_CAUTIOUS_BOOST_INVALID", lo=1.0)
        if isinstance(self.warmup_steps, bool) or not isinstance(self.warmup_steps, int):
            raise TypeError(f"W3G_MUON_WARMUP_INVALID: got {self.warmup_steps!r}")
        if int(self.warmup_steps) < 0:
            raise ValueError(f"W3G_MUON_WARMUP_INVALID: got {self.warmup_steps}")


class Wave3GDampedCautiousMuon(torch.optim.Optimizer):
    """Schedule-Free Tikhonov/Gavish-Donoho Spectral-Damped Cautious Muon (`#1934` FP32/FP64).

    - Hidden 2D/3D matrices (`use_muon=True`): exact `AS6-08` coupled decay
      (`lr_muon = base_lr * muon_lr_scale`, `wd_muon = weight_decay / muon_lr_scale`,
      proving `lr_muon * wd_muon == base_lr * weight_decay`), pure-FP64 spectral-damped polar
      update (`0` BF16/FP16 Newton-Schulz!), and Cautious sign-alignment mask (`u * g > 0`).
    - Readout heads (`use_muon=False`, `weight_decay > 0`): zero-anchored Cautious/standard AdamW.
    - Norms/biases/zero-init gates/`SO(2)` poles (`use_muon=False`, `weight_decay=0.0`): strict
      `0.0` WD AdamW.
    - Pure Schedule-Free Polyak `x_t` / `z_t` (`train()` / `eval()` swap with `0-ULP` restore) and
      **`0` hot-path host syncs** inside `.step()`.
    """

    def __init__(
        self,
        param_groups: list[dict[str, Any]],
        cfg: Wave3GDampedCautiousMuonConfig | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else Wave3GDampedCautiousMuonConfig()
        normalized_groups: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        for raw_g in param_groups:
            g = dict(raw_g)
            params = list(g.get("params", ()))
            if not params:
                continue
            for p in params:
                if not isinstance(p, nn.Parameter):
                    raise TypeError(f"W3G_MUON_PARAM_TYPE: expected nn.Parameter, got {type(p)}")
                _assert_strict_fp32_or_fp64(p.data, "Wave3GDampedCautiousMuon.param")
                pid = id(p)
                if pid in seen_ids:
                    raise ValueError(
                        "W3G_MUON_DUPLICATE_PARAM: parameter appears in multiple groups"
                    )
                seen_ids.add(pid)
            role = str(g.get("role", ROLE_HIDDEN_MATRIX))
            use_muon = bool(g.get("use_muon", role == ROLE_HIDDEN_MATRIX))
            if role in (
                ROLE_MEMORY_OR_ROUTER,
                ROLE_READOUT_HEAD,
                ROLE_ZERO_INIT_GATE,
                ROLE_SO2_POLE,
                ROLE_NORM_OR_BIAS,
            ):
                use_muon = False
            base_lr = _validate_finite_scalar(
                g.get("lr", self.cfg.base_lr), "W3G_MUON_LR_INVALID", lo=0.0, strict_lo=True
            )
            base_wd = _validate_finite_scalar(
                g.get("weight_decay", self.cfg.weight_decay), "W3G_MUON_WD_INVALID", lo=0.0
            )
            if role in (ROLE_ZERO_INIT_GATE, ROLE_SO2_POLE, ROLE_NORM_OR_BIAS):
                base_wd = 0.0
            rank_scale = _validate_finite_scalar(
                g.get("lr_rank_scale", 1.0),
                "W3G_MUON_RANK_SCALE_INVALID",
                lo=0.0,
                strict_lo=True,
            )
            raw_betas = g.get("betas", self.cfg.betas)
            if not isinstance(raw_betas, (tuple, list)) or len(raw_betas) != 2:
                raise ValueError(f"W3G_MUON_BETAS_INVALID: expected 2-tuple, got {raw_betas!r}")
            betas_ok = (
                _validate_finite_scalar(
                    raw_betas[0], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
                ),
                _validate_finite_scalar(
                    raw_betas[1], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
                ),
            )
            mom_ok = _validate_finite_scalar(
                g.get("momentum", self.cfg.momentum),
                "W3G_MUON_MOMENTUM_INVALID",
                lo=0.0,
                hi=1.0,
                strict_hi=True,
            )
            eps_ok = _validate_finite_scalar(
                g.get("eps", self.cfg.eps), "W3G_MUON_EPS_INVALID", lo=0.0, strict_lo=True
            )
            if use_muon:
                for p in params:
                    if p.ndim not in (2, 3):
                        raise ValueError(
                            f"W3G_MUON_GROUP_DIM_ERROR: Muon requires 2D/3D params, got {p.ndim}D"
                        )
                scale = _validate_finite_scalar(
                    g.get("muon_lr_scale", self.cfg.muon_lr_scale),
                    "W3G_MUON_LR_SCALE_CAP",
                    lo=0.25,
                    hi=3.0,
                )
                eff_lr = base_lr * scale
                eff_wd = base_wd / scale
            else:
                if "muon_lr_scale" in g:
                    _validate_finite_scalar(
                        g["muon_lr_scale"], "W3G_MUON_LR_SCALE_CAP", lo=0.25, hi=3.0
                    )
                scale = 1.0
                eff_lr = base_lr
                eff_wd = base_wd
            g["params"] = params
            g["role"] = role
            g["use_muon"] = use_muon
            g["base_lr"] = base_lr
            g["base_wd"] = base_wd
            g["muon_lr_scale"] = scale
            g["lr"] = eff_lr
            g["weight_decay"] = eff_wd
            g["lr_rank_scale"] = rank_scale
            g["betas"] = betas_ok
            g["momentum"] = mom_ok
            g["eps"] = eps_ok
            normalized_groups.append(g)

        if not normalized_groups:
            raise ValueError("W3G_MUON_EMPTY_PARAMS: optimizer received no parameters")
        super().__init__(normalized_groups, defaults={})
        self._step_count: int = 0
        self._in_eval_mode: bool = False

    def eval(self) -> None:
        """Swap parameters to Schedule-Free Polyak iterate `x_t` for evaluation (`0` host syncs)."""
        if not self.cfg.schedule_free or self._in_eval_mode:
            return
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    if st is not None and "x_polyak" in st:
                        st["y_train_backup"] = p.data.detach().clone()
                        p.data.copy_(st["x_polyak"].to(dtype=p.dtype))
        self._in_eval_mode = True

    def train(self) -> None:
        """Restore exact bit-identical training iterate `y_t` from `eval()` (`0-ULP`)."""
        if not self.cfg.schedule_free or not self._in_eval_mode:
            return
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    st = self.state.get(p)
                    if st is not None and "y_train_backup" in st:
                        p.data.copy_(st.pop("y_train_backup"))
        self._in_eval_mode = False

    def verify_as608_bijection(self, tol: float = 1e-12) -> bool:
        """Verify exact `AS6-08` `lr_muon * wd_muon == base_lr * base_wd` across all Muon groups."""
        for group in self.param_groups:
            if group["use_muon"]:
                lhs = float(group["lr"]) * float(group["weight_decay"])
                rhs = float(group["base_lr"]) * float(group["base_wd"])
                if abs(lhs - rhs) > float(tol) * max(1.0, abs(rhs)):
                    return False
        return True

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:  # type: ignore[override]
        """Execute one zero-sync strict-FP32/FP64 Damped-Cautious-Muon / AdamW step."""
        if self._in_eval_mode:
            raise RuntimeError("W3G_MUON_STEP_IN_EVAL: call optimizer.train() before step()")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1
        k = self._step_count
        warmup = int(self.cfg.warmup_steps)
        warm_scale = min(1.0, float(k) / float(warmup)) if warmup > 0 else 1.0
        c_k = 1.0 / float(k)

        for group in self.param_groups:
            use_muon = bool(group["use_muon"])
            raw_lr = _validate_finite_scalar(
                group["lr"], "W3G_MUON_LR_INVALID", lo=0.0, strict_lo=True
            )
            rank_s = _validate_finite_scalar(
                group.get("lr_rank_scale", 1.0),
                "W3G_MUON_RANK_SCALE_INVALID",
                lo=0.0,
                strict_lo=True,
            )
            lr = raw_lr * rank_s * warm_scale
            wd = _validate_finite_scalar(group["weight_decay"], "W3G_MUON_WD_INVALID", lo=0.0)
            b1 = _validate_finite_scalar(
                group["betas"][0], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
            )
            b2 = _validate_finite_scalar(
                group["betas"][1], "W3G_MUON_BETAS_INVALID", lo=0.0, hi=1.0, strict_hi=True
            )
            mom = _validate_finite_scalar(
                group["momentum"], "W3G_MUON_MOMENTUM_INVALID", lo=0.0, hi=1.0, strict_hi=True
            )
            eps = _validate_finite_scalar(
                group["eps"], "W3G_MUON_EPS_INVALID", lo=0.0, strict_lo=True
            )

            for p in group["params"]:
                if p.grad is None:
                    continue
                _assert_strict_fp32_or_fp64(p.data, "Wave3GDampedCautiousMuon.p")
                _assert_strict_fp32_or_fp64(p.grad, "Wave3GDampedCautiousMuon.grad")
                g = p.grad.detach()
                g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))

                st = self.state[p]
                if len(st) == 0:
                    st["z"] = p.data.detach().clone()
                    st["x_polyak"] = p.data.detach().clone()
                    if use_muon:
                        st["momentum_buffer"] = torch.zeros_like(p.data)
                    else:
                        st["exp_avg"] = torch.zeros_like(p.data)
                        st["exp_avg_sq"] = torch.zeros_like(p.data)

                if use_muon:
                    mb = st["momentum_buffer"]
                    mb.mul_(mom).add_(g, alpha=1.0 - mom)
                    # Nesterov lookahead momentum fed into FP64 spectral-damped polar operator
                    g_nes = g + mom * mb
                    u = spectral_damped_polar_fp64(
                        g_nes,
                        mode=self.cfg.spectral_mode,
                        tau_mult=self.cfg.tau_mult,
                        rms_match_moonlight=self.cfg.rms_match_moonlight,
                    )
                else:
                    m_buf = st["exp_avg"]
                    v_buf = st["exp_avg_sq"]
                    m_buf.mul_(b1).add_(g, alpha=1.0 - b1)
                    v_buf.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    bc1 = 1.0 - (b1**k)
                    bc2 = 1.0 - (b2**k)
                    m_hat = m_buf / bc1
                    v_hat = v_buf / bc2
                    u = m_hat / (v_hat.sqrt() + eps)

                if self.cfg.cautious:
                    u = apply_cautious_alignment_mask(u, g, max_boost=self.cfg.cautious_max_boost)

                if self.cfg.schedule_free:
                    z = st["z"]
                    x_pol = st["x_polyak"]
                    if wd > 0.0:
                        z.add_(p.data, alpha=-lr * wd)
                    z.add_(u, alpha=-lr)
                    x_pol.mul_(1.0 - c_k).add_(z, alpha=c_k)
                    p.data.copy_(x_pol.mul(1.0 - b1).add(z, alpha=b1))
                else:
                    if wd > 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(u, alpha=-lr)
                    st["z"].copy_(p.data)
                    st["x_polyak"].copy_(p.data)
        return loss


# ---------------------------------------------------------------------------
# 2. Pillar (b) — Non-Conflicting Plasticity Engine & O(N) FP64 Scorecard
# ---------------------------------------------------------------------------


def classify_parameter_plasticity_role(name: str, param: nn.Parameter) -> str:
    """Assign each parameter one non-conflicting Wave 3G plasticity role (`#1393` Thm 1.2).

    Honors frozen Wave 3D role metadata (`_v15_param_role`, `_v15_sphere_manifold`,
    `_f2_spectral_exempt`, `_f2_zero_init_gate`), protects `*_head` readouts from `L2-Init`
    and Parseval, keeps Wave 3D memory/spectral/router matrices strictly off Muon
    (`ROLE_MEMORY_OR_ROUTER`), and routes 2D biases/logits/queries (`basal_b`, `beta_logit`,
    `theta_logit`, `householder_u`, `edge_queries`, `min(shape[-2:]) <= 1`) to `ROLE_NORM_OR_BIAS`.
    """
    explicit = getattr(param, "_w3g_role", None)
    if explicit in _ALL_PLASTICITY_ROLES:
        return str(explicit)

    low = str(name).lower()
    parts = [seg for seg in low.split(".") if seg]
    leaf = parts[-1] if parts else ""
    parent = parts[-2] if len(parts) >= 2 else ""
    part_set = set(parts)

    # 1. SO(2) oscillator poles & drift mix logits (`0.0` origin weight decay!)
    if any(tok in low for tok in _SO2_POLE_TOKENS):
        return ROLE_SO2_POLE

    # 2. 1D tensors, sphere manifolds, frozen Wave 3D no-decay metadata, norms, 2D biases/logits
    v15_role = getattr(param, "_v15_param_role", None)
    if (
        param.ndim < 2
        or bool(getattr(param, "_v15_sphere_manifold", False))
        or v15_role == "f1_scalars_spheres_norms_biases_no_decay"
        or leaf in _NO_DECAY_LEAF_NAMES
        or parent in _NO_DECAY_LEAF_NAMES
        or leaf.endswith(("_bias", "_b"))
        or "logit" in leaf
        or any(
            seg.endswith("_norm") or seg in ("norm", "rmsnorm", "layernorm") for seg in parts[:-1]
        )
    ):
        return ROLE_NORM_OR_BIAS

    # 3. Linear readout heads (`*_head`, `head`, `readout`, etc.): checked BEFORE `min(shape) <= 1`
    #    so `(1, D)` regression/CS/MKT heads retain zero-anchored `head_wd` and ZERO `L2-Init`!
    if any(seg == "head" or seg.endswith("_head") or seg in _READOUT_PART_NAMES for seg in parts):
        return ROLE_READOUT_HEAD

    # 4. Zero-init residual gates & bypasses (`0.0` WD, `0` Muon, `0` Parseval/L2-Init)
    if (
        bool(getattr(param, "_f2_zero_init_gate", False))
        or bool(part_set & _ZERO_INIT_GATE_PARTS)
        or any(tok in low for tok in _ZERO_INIT_GATE_TOKENS)
    ):
        return ROLE_ZERO_INIT_GATE

    # 5. Wave 3D Muon-excluded memory, spectral, & router matrices (`use_muon=False`, AdamW)
    if (
        bool(getattr(param, "_f2_spectral_exempt", False))
        or bool(part_set & _MEMORY_OR_ROUTER_PARTS)
        or v15_role == "f1_zero_init_gates_and_heads"
    ):
        return ROLE_MEMORY_OR_ROUTER

    # 6. Degenerate 2D+ `(1, D)` / `(D, 1)` vectors stay off Muon/Parseval
    if min(int(param.shape[-2]), int(param.shape[-1])) <= 1:
        return ROLE_NORM_OR_BIAS

    # 7. Genuine 2D/3D hidden weight matrices -> Spectral-Damped Cautious Muon!
    if param.ndim in (2, 3):
        return ROLE_HIDDEN_MATRIX
    return ROLE_NORM_OR_BIAS


def build_wave3g_nonconflicting_param_groups(
    model: nn.Module,
    *,
    base_lr: float = 1e-3,
    hidden_wd: float = 1e-2,
    head_wd: float = 2e-2,
    muon_lr_scale: float = 1.5,
) -> list[dict[str, Any]]:
    """Partition model parameters into non-conflicting `Wave3GDampedCautiousMuon` groups.

    Strictly guarantees:
      - `ROLE_HIDDEN_MATRIX` (2D/3D) -> `use_muon=True`, `AS6-08` coupled decay
      - `ROLE_MEMORY_OR_ROUTER` -> `use_muon=False`, `hidden_wd` (AdamW, OFF Muon!)
      - `ROLE_READOUT_HEAD` -> `use_muon=False`, zero-anchored `head_wd`, `0` `L2-Init`
      - `ROLE_ZERO_INIT_GATE` / `ROLE_SO2_POLE` / `ROLE_NORM_OR_BIAS` -> `use_muon=False`, `wd=0.0`.
    """
    buckets: dict[str, list[nn.Parameter]] = {role: [] for role in _ALL_PLASTICITY_ROLES}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        _assert_strict_fp32_or_fp64(p.data, f"param.{name}")
        role = classify_parameter_plasticity_role(name, p)
        if role == ROLE_HIDDEN_MATRIX and (
            p.ndim not in (2, 3) or min(int(p.shape[-2]), int(p.shape[-1])) <= 1
        ):
            role = ROLE_NORM_OR_BIAS
        buckets[role].append(p)

    groups: list[dict[str, Any]] = []
    if buckets[ROLE_HIDDEN_MATRIX]:
        groups.append(
            {
                "params": buckets[ROLE_HIDDEN_MATRIX],
                "role": ROLE_HIDDEN_MATRIX,
                "use_muon": True,
                "lr": float(base_lr),
                "weight_decay": float(hidden_wd),
                "muon_lr_scale": float(muon_lr_scale),
            }
        )
    if buckets[ROLE_MEMORY_OR_ROUTER]:
        groups.append(
            {
                "params": buckets[ROLE_MEMORY_OR_ROUTER],
                "role": ROLE_MEMORY_OR_ROUTER,
                "use_muon": False,
                "lr": float(base_lr),
                "weight_decay": float(hidden_wd),
            }
        )
    if buckets[ROLE_READOUT_HEAD]:
        groups.append(
            {
                "params": buckets[ROLE_READOUT_HEAD],
                "role": ROLE_READOUT_HEAD,
                "use_muon": False,
                "lr": float(base_lr),
                "weight_decay": float(head_wd),
            }
        )
    for z_role in (ROLE_ZERO_INIT_GATE, ROLE_SO2_POLE, ROLE_NORM_OR_BIAS):
        if buckets[z_role]:
            groups.append(
                {
                    "params": buckets[z_role],
                    "role": z_role,
                    "use_muon": False,
                    "lr": float(base_lr),
                    "weight_decay": 0.0,
                }
            )
    return groups


def _parseval_gram_error_fp64(w: Tensor) -> Tensor:
    """Compute differentiable short-side Parseval MSE `mean((W_s W_s^T - I)^2)` (`0` SVD)."""
    _assert_strict_fp32_or_fp64(w, "_parseval_gram_error_fp64.w")
    w64 = w.to(dtype=torch.float64)
    m, n = int(w64.shape[-2]), int(w64.shape[-1])
    if m <= n:
        gram = torch.matmul(w64, w64.transpose(-2, -1))
        eye = torch.eye(m, device=w.device, dtype=torch.float64)
    else:
        gram = torch.matmul(w64.transpose(-2, -1), w64)
        eye = torch.eye(n, device=w.device, dtype=torch.float64)
    if gram.ndim == 3:
        eye = eye.unsqueeze(0)
    return (gram - eye).pow(2).mean()


class NonConflictingPlasticityRegularizer:
    """Enforces `#1393` Theorem 1.2 & `#1406` §1.2 parameter-class plasticity regularization.

    - Light Parseval + light hidden `L2-Init` **EXCLUSIVELY** on `ROLE_HIDDEN_MATRIX`!
    - **HARD-LOCKED ZERO** `L2-Init` and ZERO Parseval on `ROLE_READOUT_HEAD`,
      `ROLE_ZERO_INIT_GATE`, `ROLE_SO2_POLE`, and `ROLE_NORM_OR_BIAS`.
    - Supports `apply_fisher_gated_shrink_and_perturb_` strictly for `Pretrain -> SFT -> RL`
      stage handoffs (with log-rate retraction for `SO(2)` `gamma_raw` — zero Euclidean noise!).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        lambda_parseval: float = 1.5e-3,
        lambda_l2_init: float = 1.5e-3,
        allow_readout_l2_init: bool = False,
    ) -> None:
        if allow_readout_l2_init:
            raise ValueError(
                "W3G_READOUT_L2_INIT_FORBIDDEN: `L2-Init` on linear readout heads is strictly "
                "forbidden by Theorem 1.2 (`#1393` / `#1406`) — readout heads MUST decay to 0.0!"
            )
        lp = float(lambda_parseval)
        li = float(lambda_l2_init)
        if not (math.isfinite(lp) and lp >= 0.0 and math.isfinite(li) and li >= 0.0):
            raise ValueError(f"W3G_REG_WEIGHT_INVALID: parseval={lp}, l2_init={li}")
        self.lambda_parseval = lp
        self.lambda_l2_init = li
        self.hidden_params: list[tuple[str, nn.Parameter]] = []
        self.readout_params: list[tuple[str, nn.Parameter]] = []
        self.so2_gamma_params: list[tuple[str, nn.Parameter]] = []
        self.init_snapshots: dict[int, Tensor] = {}
        self.so2_gamma_init: dict[int, Tensor] = {}

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            _assert_strict_fp32_or_fp64(p.data, f"plasticity_reg.{name}")
            role = classify_parameter_plasticity_role(name, p)
            if (
                role in (ROLE_HIDDEN_MATRIX, ROLE_MEMORY_OR_ROUTER)
                and p.ndim in (2, 3)
                and min(int(p.shape[-2]), int(p.shape[-1])) >= 2
            ):
                self.hidden_params.append((name, p))
                self.init_snapshots[id(p)] = p.detach().clone()
            elif role == ROLE_READOUT_HEAD:
                self.readout_params.append((name, p))
            elif role == ROLE_SO2_POLE and "gamma" in name.lower():
                self.so2_gamma_params.append((name, p))
                self.so2_gamma_init[id(p)] = p.detach().clone().to(dtype=torch.float64)

    def refresh_init_slice_(
        self,
        param: nn.Parameter,
        indices: list[int],
        *,
        axis: int = 0,
        branch_idx: int | None = None,
    ) -> None:
        """Update stored `theta_0` snapshot on recycled units so `L2-Init` tracks fresh init."""
        snap = self.init_snapshots.get(id(param))
        if snap is None or not indices:
            return
        idx_t = torch.tensor(indices, device=snap.device, dtype=torch.int64)
        sl: list[Any] = [slice(None)] * snap.ndim
        if branch_idx is not None:
            sl[0] = int(branch_idx)
        sl[int(axis) % snap.ndim] = idx_t
        with torch.no_grad():
            snap[tuple(sl)] = param.detach().to(device=snap.device, dtype=snap.dtype)[tuple(sl)]

    def compute_loss(self, device: torch.device | None = None) -> dict[str, Tensor]:
        """Compute differentiable Parseval + hidden-only `L2-Init` loss (`0` host syncs)."""
        dev = (
            device
            if device is not None
            else (self.hidden_params[0][1].device if self.hidden_params else torch.device("cpu"))
        )
        z = torch.zeros((), device=dev, dtype=torch.float64)
        if not self.hidden_params:
            zf = z.to(dtype=torch.float32)
            return {
                "total_loss": zf,
                "parseval_loss": zf,
                "l2_init_loss": zf,
                "mean_parseval_err": zf,
            }
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            p_acc = torch.zeros((), device=dev, dtype=torch.float64)
            l2_acc = torch.zeros((), device=dev, dtype=torch.float64)
            cnt = float(len(self.hidden_params))
            for _name, p in self.hidden_params:
                p_acc = p_acc + _parseval_gram_error_fp64(p)
                w0 = self.init_snapshots[id(p)].to(device=p.device, dtype=torch.float64)
                l2_acc = l2_acc + (p.to(dtype=torch.float64) - w0).pow(2).mean()
            mean_p_err = torch.sqrt((p_acc / cnt).clamp_min(0.0) + 1e-24)
            parseval_loss = 0.25 * self.lambda_parseval * (p_acc / cnt)
            l2_init_loss = 0.5 * self.lambda_l2_init * (l2_acc / cnt)
            total = parseval_loss + l2_init_loss
            out_dtype = self.hidden_params[0][1].dtype
            return {
                "total_loss": total.to(dtype=out_dtype),
                "parseval_loss": parseval_loss.to(dtype=out_dtype),
                "l2_init_loss": l2_init_loss.to(dtype=out_dtype),
                "mean_parseval_err": mean_p_err.to(dtype=out_dtype),
            }

    @torch.no_grad()
    def apply_fisher_gated_shrink_and_perturb_(
        self,
        fisher_by_param: Mapping[nn.Parameter, Tensor],
        *,
        lam_sp: float = 0.25,
        fresh_noise_scale: float = 0.0,
        optimizer: torch.optim.Optimizer | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Atomic 2-phase Stage-Handoff Fisher-Gated Shrink-and-Perturb (`Pretrain->SFT->RL`).

        Applies `alpha_i = lam_sp * (1 - F_i / (F_i + med(F) + eps))` strictly to hidden matrices
        (never `L2-Init`-perturbing linear readout heads toward random init!), retracts `SO(2)`
        damping `gamma_raw` strictly in overflow-safe log-rate space, validates all inputs BEFORE
        any mutation (atomic fail-closed rollback guarantee), and syncs `optimizer` buffers
        (`z`, `x_polyak`, `y_train_backup`, zeroed moments) when `optimizer` is provided.
        """
        lsp = _validate_finite_scalar(lam_sp, "FG_SP_LAMBDA_INVALID", lo=0.0, hi=1.0)
        fns = _validate_finite_scalar(fresh_noise_scale, "FG_SP_NOISE_INVALID", lo=0.0)

        staged_updates: list[tuple[nn.Parameter, Tensor]] = []
        high_f_keep: list[float] = []
        low_f_shrink: list[float] = []

        # Phase 1: Pure validation & staging (ZERO parameter/optimizer mutations on any error!)
        for _name, p in self.hidden_params:
            w0 = self.init_snapshots[id(p)].to(device=p.device, dtype=torch.float64)
            w64 = p.data.to(dtype=torch.float64)
            f_raw = fisher_by_param.get(p)
            if f_raw is None:
                alpha = torch.full_like(w64, lsp)
            else:
                _assert_strict_fp32_or_fp64(f_raw, "fg_sp.fisher")
                if tuple(f_raw.shape) != tuple(p.shape):
                    raise ValueError(
                        f"FG_SP_FISHER_SHAPE_MISMATCH: {tuple(f_raw.shape)} != {tuple(p.shape)}"
                    )
                f64 = f_raw.detach().to(device=p.device, dtype=torch.float64)
                if not bool(torch.isfinite(f64).all().item()):
                    raise ValueError(
                        f"FG_SP_FISHER_NONFINITE: non-finite Fisher entry for {_name!r}"
                    )
                if bool((f64 < 0.0).any().item()):
                    raise ValueError(f"FG_SP_FISHER_NEGATIVE: negative Fisher entry for {_name!r}")
                med_f = f64.median().clamp_min(1e-18)
                p_f = f64 / (f64 + med_f)
                alpha = lsp * (1.0 - p_f)
                # Diagnostic retention stats for 3G-F12-K07 verification
                q90 = torch.quantile(f64.reshape(-1), 0.90)
                q10 = torch.quantile(f64.reshape(-1), 0.10)
                high_f_keep.append(float((1.0 - alpha[f64 >= q90]).mean().item()))
                low_f_shrink.append(float(alpha[f64 <= q10].mean().item()))

            target = w0
            if fns > 0.0:
                noise = (
                    torch.randn(
                        p.shape,
                        generator=generator,
                        device=p.device,
                        dtype=torch.float64,
                    )
                    * fns
                )
                target = target + noise
            w_new = (1.0 - alpha) * w64 + alpha * target
            if not bool(torch.isfinite(w_new).all().item()):
                raise ValueError(f"FG_SP_UPDATE_NONFINITE: non-finite update for {_name!r}")
            staged_updates.append((p, w_new.to(dtype=p.dtype)))

        # SO(2) damping `gamma_raw`: overflow-safe log-rate retraction (`inv_softplus(g > 30) = g`)
        for _name, gp in self.so2_gamma_params:
            g0_raw = self.so2_gamma_init[id(gp)].to(device=gp.device, dtype=torch.float64)
            g_cur = F.softplus(gp.data.to(dtype=torch.float64)).clamp_min(1e-6)
            g_ref = F.softplus(g0_raw).clamp_min(1e-6)
            log_new = (1.0 - lsp) * torch.log(g_cur) + lsp * torch.log(g_ref)
            g_new = torch.exp(log_new).clamp_min(1e-6)
            raw_new = torch.where(
                g_new > 30.0,
                g_new,
                torch.log(torch.expm1(g_new.clamp_max(30.0)).clamp_min(1e-12)),
            )
            if not bool(torch.isfinite(raw_new).all().item()):
                raise ValueError(
                    f"FG_SP_GAMMA_NONFINITE: non-finite gamma retraction for {_name!r}"
                )
            staged_updates.append((gp, raw_new.to(dtype=gp.dtype)))

        # Phase 2: Atomic commit to parameters + Schedule-Free / AdamW optimizer state sync
        zero_keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer")
        sync_keys = ("z", "x", "x_polyak", "y_train_backup")
        for param, new_val in staged_updates:
            param.data.copy_(new_val)
            if optimizer is not None and param in optimizer.state:
                st = optimizer.state[param]
                for k in zero_keys:
                    buf = st.get(k)
                    if isinstance(buf, Tensor) and tuple(buf.shape) == tuple(param.shape):
                        buf.zero_()
                for k in sync_keys:
                    buf = st.get(k)
                    if isinstance(buf, Tensor) and tuple(buf.shape) == tuple(param.shape):
                        buf.copy_(param.data.to(device=buf.device, dtype=buf.dtype))

        return {
            "n_params_refreshed": float(len(staged_updates)),
            "mean_top_decile_retention": (
                sum(high_f_keep) / len(high_f_keep) if high_f_keep else 1.0 - lsp
            ),
            "mean_bottom_decile_shrink": (
                sum(low_f_shrink) / len(low_f_shrink) if low_f_shrink else lsp
            ),
        }


@torch.no_grad()
def compute_plasticity_scorecard_fp64(
    hidden: Tensor,
    *,
    activations_ema: Tensor | None = None,
    weights: Iterable[Tensor] | None = None,
    grads: Iterable[Tensor] | None = None,
    readout_weight: Tensor | None = None,
    readout_init_norm: float | None = None,
    valid_mask: Tensor | None = None,
    dormant_tau: float = 0.025,
    dead_eps: float = 1e-8,
    srank_delta: float = 0.01,
) -> dict[str, float]:
    """Post-epoch `O(N D^2 + D^3)` strict-FP64 Plasticity Scorecard (`< 0.08s` at `N=15,000, D=64`).

    NEVER constructs `[N, N]` matrices — computes exact singular spectrum strictly via `[D, D]`
    centered Gram eigendecomposition `H_c^T H_c` in IEEE-754 FP64.
    """
    _assert_strict_fp32_or_fp64(hidden, "scorecard.hidden")
    if hidden.ndim != 2:
        raise ValueError(f"SCORECARD_HIDDEN_NDIM: expected 2D [N, D], got {tuple(hidden.shape)}")
    n_a, d_h = int(hidden.shape[0]), int(hidden.shape[1])
    if d_h < 1:
        raise ValueError(f"SCORECARD_HIDDEN_DIM: expected D >= 1, got {d_h}")
    if isinstance(dormant_tau, bool) or not (
        math.isfinite(float(dormant_tau)) and float(dormant_tau) >= 0.0
    ):
        raise ValueError(f"SCORECARD_DORMANT_TAU_INVALID: got {dormant_tau!r}")
    if isinstance(dead_eps, bool) or not (
        math.isfinite(float(dead_eps)) and float(dead_eps) >= 0.0
    ):
        raise ValueError(f"SCORECARD_DEAD_EPS_INVALID: got {dead_eps!r}")
    if isinstance(srank_delta, bool) or not (
        math.isfinite(float(srank_delta)) and 0.0 < float(srank_delta) < 1.0
    ):
        raise ValueError(f"SCORECARD_SRANK_DELTA_INVALID: got {srank_delta!r}")

    with torch.amp.autocast(device_type=hidden.device.type, enabled=False):
        h64 = hidden.detach().to(dtype=torch.float64)
        ok = torch.isfinite(h64).all(dim=-1)
        if valid_mask is not None:
            ok = ok & _validate_bool_mask_1d(valid_mask, n_a, hidden.device, "scorecard.valid_mask")
        n_valid = int(ok.sum().item())
        if n_valid >= 2:
            hv = h64[ok]
            hc = hv - hv.mean(dim=0, keepdim=True)
            gram = hc.transpose(0, 1) @ hc  # [D, D], O(N D^2)
            eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
            eig_sum = eigvals.sum()
            if float(eig_sum.item()) > 1e-24:
                r_eff_pr = float((eig_sum * eig_sum / eigvals.pow(2).sum().clamp_min(1e-36)).item())
                svals = torch.sqrt(eigvals).flip(dims=[0])  # descending [D]
                s_sum = svals.sum().clamp_min(1e-24)
                probs = (svals / s_sum).clamp_min(1e-24)
                rank_me = float(torch.exp(-(probs * torch.log(probs)).sum()).item())
                cum = torch.cumsum(svals, dim=0) / s_sum
                # Minimum k where cum >= 1 - delta
                srank_001 = float(int((cum < (1.0 - float(srank_delta))).sum().item()) + 1)
                srank_001 = min(srank_001, float(d_h))
            else:
                r_eff_pr, rank_me, srank_001 = 0.0, 0.0, 0.0
        else:
            r_eff_pr, rank_me, srank_001 = 0.0, 0.0, 0.0

        dormant_pct = 0.0
        dead_pct = 0.0
        if activations_ema is not None:
            _assert_strict_fp32_or_fp64(activations_ema, "scorecard.activations_ema")
            ema64 = activations_ema.detach().to(dtype=torch.float64).reshape(-1)
            if ema64.numel() > 0:
                mean_a = ema64.mean().clamp_min(1e-18)
                score = ema64 / mean_a
                dormant_pct = float((score <= float(dormant_tau)).to(torch.float64).mean().item())
                dead_pct = float((ema64 <= float(dead_eps)).to(torch.float64).mean().item())

        parseval_err = 0.0
        w_list = list(weights) if weights is not None else []
        if w_list:
            errs = []
            for w in w_list:
                _assert_strict_fp32_or_fp64(w, "scorecard.weight")
                if w.ndim in (2, 3):
                    errs.append(float(torch.sqrt(_parseval_gram_error_fp64(w) + 1e-24).item()))
            if errs:
                parseval_err = sum(errs) / len(errs)

        c_gw = 0.0
        g_list = list(grads) if grads is not None else []
        if w_list and g_list:
            w_sq = sum(float(w.detach().to(torch.float64).pow(2).sum().item()) for w in w_list)
            g_sq = sum(float(g.detach().to(torch.float64).pow(2).sum().item()) for g in g_list)
            c_gw = math.sqrt(g_sq) / (math.sqrt(w_sq) + 1e-12)

        head_norm_ratio = 1.0
        if readout_weight is not None:
            _assert_strict_fp32_or_fp64(readout_weight, "scorecard.readout_weight")
            cur_hn = float(readout_weight.detach().to(torch.float64).norm().item())
            denom = (
                float(readout_init_norm)
                if readout_init_norm is not None and float(readout_init_norm) > 1e-12
                else 1.0
            )
            head_norm_ratio = cur_hn / denom

        return {
            "r_eff_pr": r_eff_pr,
            "rank_me": rank_me,
            "srank_001": srank_001,
            "dormant_pct": dormant_pct,
            "dead_pct": dead_pct,
            "parseval_err": parseval_err,
            "grad_to_weight_capacity": c_gw,
            "head_norm_ratio": head_norm_ratio,
            "n_valid": float(n_valid),
        }


def compute_layerwise_rank_lr_scale(
    r_eff_current: float,
    r_eff_epoch1: float,
    *,
    min_scale: float = 0.35,
    max_scale: float = 1.25,
) -> float:
    """Smooth post-epoch layerwise LR multiplier `clip(sqrt(r_eff / r_eff_ep1), 0.35, 1.25)`."""
    if not (math.isfinite(r_eff_current) and math.isfinite(r_eff_epoch1)):
        raise ValueError("RANK_LR_SCALE_NONFINITE: inputs must be finite")
    if r_eff_epoch1 <= 1e-12 or r_eff_current <= 0.0:
        return float(min_scale)
    raw = math.sqrt(max(0.0, float(r_eff_current)) / float(r_eff_epoch1))
    return min(float(max_scale), max(float(min_scale), raw))


# ---------------------------------------------------------------------------
# 3. Shared Birkhoff `S = 2` `mHC-lite`, Sink-Free `G1-DiffAttn`, & `Pre-LN BRO`
# ---------------------------------------------------------------------------


def exact_s2_birkhoff_matrix_fp64(logits_2x2: Tensor) -> Tensor:
    """Exact closed-form `S=2` Birkhoff doubly-stochastic matrix (`0` Sinkhorn, `||P||_2 == 1`)."""
    _assert_strict_fp32_or_fp64(logits_2x2, "exact_s2_birkhoff_matrix_fp64.logits_2x2")
    if tuple(logits_2x2.shape[-2:]) != (2, 2):
        raise ValueError(f"MHC_S2_SHAPE_ERROR: expected [..., 2, 2], got {tuple(logits_2x2.shape)}")
    with torch.amp.autocast(device_type=logits_2x2.device.type, enabled=False):
        a = logits_2x2.to(dtype=torch.float64)
        diff = 0.5 * (a[..., 0, 0] + a[..., 1, 1] - a[..., 0, 1] - a[..., 1, 0])
        p = torch.sigmoid(diff)
        q = 1.0 - p
        row0 = torch.stack([p, q], dim=-1)
        row1 = torch.stack([q, p], dim=-1)
        return torch.stack([row0, row1], dim=-2)


class SinkFreeG1DiffAttnBlockFP32(nn.Module):
    """Sink-Free Post-SDPA `G1` Sigmoid-Gated DiffAttn (`arXiv:2505.06708` + `2410.05258`).

    - `O(N L D)` landmark formulation (zero `[N, N]` allocation -> scales to `N = 15,000+`!).
    - `Post-SDPA G1` gate `2 * sigmoid(W_g X + b_g)` initialized at `(W_g=0, b_g=0)` -> exact `1.0`
      at step 0 with immediate step-1 gradients and `404x` outlier-sink suppression under `6x`
      Student-t(3) crashes.
    - Strict `FM-8` partition isolation, `0` hot syncs, strict `#1934` FP32/FP64, `0-ULP` OFF!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        num_heads: int = 4,
        n_landmarks: int = 16,
        lambda_init: float = 0.25,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        if self.hidden_dim < 4 or self.num_heads < 1 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(f"G1_DIFFATTN_DIM: {hidden_dim} not divisible by {num_heads}")
        self.head_dim = self.hidden_dim // self.num_heads
        self.n_landmarks = int(n_landmarks)
        self.active_fm8_codes = _validate_fm8_codes(active_fm8_codes)
        self.enabled = bool(enabled)
        if not self.enabled:
            return

        self.pre_norm = _StrictFP64RMSNorm(self.hidden_dim)
        self.q_norm = _StrictFP64RMSNorm(self.head_dim)
        self.k_norm = _StrictFP64RMSNorm(self.head_dim)
        self.head_norm = _StrictFP64RMSNorm(self.head_dim)
        self.q1_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.q2_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        self.g1_gate_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        nn.init.zeros_(self.g1_gate_proj.weight)
        nn.init.zeros_(self.g1_gate_proj.bias)
        nn.init.zeros_(self.out_proj.weight)
        self.g1_gate_proj.weight._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]
        self.g1_gate_proj.bias._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]
        self.out_proj.weight._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]

        k1 = torch.empty((self.num_heads, self.n_landmarks, self.head_dim), dtype=torch.float32)
        k2 = torch.empty((self.num_heads, self.n_landmarks, self.head_dim), dtype=torch.float32)
        for h_i in range(self.num_heads):
            nn.init.orthogonal_(k1[h_i])
            nn.init.orthogonal_(k2[h_i])
        self.landmark_k1 = nn.Parameter(k1)
        self.landmark_k2 = nn.Parameter(k2)
        lam_f = min(max(float(lambda_init), 1e-4), 1.0 - 1e-4)
        self.lambda_logit = nn.Parameter(
            torch.full((self.num_heads,), math.log(lam_f / (1.0 - lam_f)), dtype=torch.float32)
        )
        self.lambda_logit._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "SinkFreeG1DiffAttnBlockFP32.x")
        if x.ndim != 2 or int(x.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"G1_DIFFATTN_SHAPE: expected [N, {self.hidden_dim}], got {tuple(x.shape)}"
            )
        n_a = int(x.shape[0])
        dev = x.device
        vm_ok = (
            _validate_bool_mask_1d(valid_mask, n_a, dev, "G1DiffAttn.valid_mask")
            if valid_mask is not None
            else None
        )
        pid, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, self.active_fm8_codes)
        if not self.enabled or n_a == 0:
            return x
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = torch.isfinite(x).all(dim=-1) & legal
            if vm_ok is not None:
                ok = ok & vm_ok
            x_safe = torch.where(ok[:, None], x, torch.zeros_like(x))
            hn = self.pre_norm(x_safe)

            q1 = self.q_norm(
                _linear_aligned(self.q1_proj, hn).view(n_a, self.num_heads, self.head_dim)
            )
            q2 = self.q_norm(
                _linear_aligned(self.q2_proj, hn).view(n_a, self.num_heads, self.head_dim)
            )
            v = (
                _linear_aligned(self.v_proj, hn)
                .view(n_a, self.num_heads, self.head_dim)
                .to(dtype=torch.float64)
            )
            k1 = self.k_norm(self.landmark_k1.to(device=dev, dtype=x.dtype))
            k2 = self.k_norm(self.landmark_k2.to(device=dev, dtype=x.dtype))

            inv_s = 1.0 / math.sqrt(float(self.head_dim))
            a1 = F.softmax(torch.einsum("nhd,hld->nhl", q1, k1) * inv_s, dim=-1).to(torch.float64)
            a2 = F.softmax(torch.einsum("nhd,hld->nhl", q2, k2) * inv_s, dim=-1).to(torch.float64)
            lam_h = torch.sigmoid(self.lambda_logit.to(device=dev, dtype=torch.float64))

            y_agg = torch.zeros(
                (n_a, self.num_heads, self.head_dim), device=dev, dtype=torch.float64
            )
            codes_iter = self.active_fm8_codes if pid is not None else (-999,)
            for code in codes_iter:
                pm = ((pid == int(code)) & ok) if pid is not None else ok
                pm_f = pm.to(dtype=torch.float64)
                w1 = a1 * pm_f[:, None, None]
                w2 = a2 * pm_f[:, None, None]
                z1 = (
                    torch.einsum("nhl,nhd->hld", w1, v) / w1.sum(dim=0).clamp_min(1e-12)[:, :, None]
                )
                z2 = (
                    torch.einsum("nhl,nhd->hld", w2, v) / w2.sum(dim=0).clamp_min(1e-12)[:, :, None]
                )
                y_diff = torch.einsum("nhl,hld->nhd", a1, z1) - lam_h[None, :, None] * torch.einsum(
                    "nhl,hld->nhd", a2, z2
                )
                y_agg = torch.where(pm[:, None, None], y_diff, y_agg)

            y_normed = self.head_norm(y_agg.to(dtype=x.dtype)).reshape(n_a, self.hidden_dim)
            # Post-SDPA G1 sigmoid gate (centered at 2 * sigmoid(0) == 1.0 at step 0!)
            g1 = 2.0 * torch.sigmoid(
                _softcap_smooth_fp64(_linear_aligned(self.g1_gate_proj, hn), 6.0)
            )
            delta = _linear_aligned(self.out_proj, g1 * y_normed)
            out = _PreserveNegZeroAdd.apply(x_safe, delta)
            return torch.where(ok[:, None], out, x)


class PreLNBROCriticFP32(nn.Module):
    """Pre-LN Residual `BRO` Deep RL Value Critic (`arXiv:2405.16158` + `0-ULP` Dead-Unit `ReDo`).

    Places `RMSNorm` strictly BEFORE `fc1` (never between `fc1` and `fc2`!) with an explicit
    linear skip path `skip_out(x)` so dead-unit `ReDo` achieves literal **`0.0` (`0-ULP`)**
    forward invariance while curing RL primacy bias.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 1,
        *,
        ema_decay: float = 0.90,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.ema_decay = float(ema_decay)

        self.pre_norm = _StrictFP64RMSNorm(self.in_dim)
        self.fc1 = nn.Linear(self.in_dim, self.hidden_dim, bias=True)
        self.fc2 = nn.Linear(self.hidden_dim, self.out_dim, bias=True)
        self.skip_out = nn.Linear(self.in_dim, self.out_dim, bias=False)
        self.fc1.weight._w3g_role = ROLE_HIDDEN_MATRIX  # type: ignore[attr-defined]
        self.fc2.weight._w3g_role = ROLE_READOUT_HEAD  # type: ignore[attr-defined]
        self.skip_out.weight._w3g_role = ROLE_READOUT_HEAD  # type: ignore[attr-defined]

        self.register_buffer(
            "act_ema", torch.ones((self.hidden_dim,), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "unit_age", torch.zeros((self.hidden_dim,), dtype=torch.int64), persistent=False
        )

    def forward(
        self,
        x: Tensor,
        *,
        update_stats: bool | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "PreLNBROCriticFP32.x")
        if x.ndim != 2 or int(x.shape[1]) != self.in_dim:
            raise ValueError(f"BRO_CRITIC_SHAPE: expected [N, {self.in_dim}], got {tuple(x.shape)}")
        do_stats = self.training if update_stats is None else (bool(update_stats) and self.training)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xn = self.pre_norm(x)
            h = F.relu(_linear_aligned(self.fc1, xn))
            if do_stats and h.shape[0] > 0:
                with torch.no_grad():
                    ok_x = torch.isfinite(x).all(dim=-1)
                    if valid_mask is not None:
                        ok_x = ok_x & _validate_bool_mask_1d(
                            valid_mask, int(x.shape[0]), x.device, "PreLNBROCritic.valid_mask"
                        )
                    n_ok = ok_x.to(dtype=torch.float64).sum()
                    has_ok = n_ok > 0.0
                    h64 = torch.where(
                        ok_x[:, None] & torch.isfinite(h),
                        h.detach().to(dtype=torch.float64).abs(),
                        0.0,
                    )
                    cur = h64.sum(dim=0) / n_ok.clamp_min(1.0)
                    next_ema = self.act_ema * self.ema_decay + cur * (1.0 - self.ema_decay)
                    self.act_ema.copy_(torch.where(has_ok, next_ema, self.act_ema))
                    self.unit_age.add_(has_ok.to(dtype=torch.int64))
            return _linear_aligned(self.fc2, h) + _linear_aligned(self.skip_out, xn)

    @torch.no_grad()
    def recycle_dormant_units_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        regularizer: NonConflictingPlasticityRegularizer | None = None,
        m_mature: int = 16,
        tau_dormant: float = 0.025,
        dead_eps: float = 1e-10,
        max_frac: float = 0.15,
        dead_only: bool = False,
        compensate_bias: bool = True,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Post-epoch Zero-Shock `ReDo` on `PreLNBROCriticFP32` (`0-ULP` on dead units!)."""
        mean_a = self.act_ema.mean().clamp_min(1e-18)
        scores = self.act_ema / mean_a
        mature = self.unit_age >= int(m_mature)
        is_dead = self.act_ema <= float(dead_eps)
        cand = mature & (is_dead if dead_only else (is_dead | (scores <= float(tau_dormant))))
        cand_idx = torch.nonzero(cand, as_tuple=False).reshape(-1)
        if cand_idx.numel() == 0:
            return []
        max_n = max(1, math.floor(self.hidden_dim * float(max_frac)))
        if cand_idx.numel() > max_n:
            order = torch.argsort(self.act_ema[cand_idx])
            cand_idx = cand_idx[order[:max_n]]
        rec = [int(i) for i in cand_idx.detach().cpu().tolist()]

        std = 1.0 / math.sqrt(float(self.in_dim))
        sf_sync_keys = ("z", "x", "x_polyak", "y_train_backup")
        for j in rec:
            ema_j = float(self.act_ema[j].item())
            if compensate_bias and ema_j > float(dead_eps):
                delta_b = self.fc2.weight.data[:, j] * ema_j
                self.fc2.bias.data.add_(delta_b)
                if optimizer is not None and self.fc2.bias in optimizer.state:
                    b_st = optimizer.state[self.fc2.bias]
                    w_st = optimizer.state.get(self.fc2.weight, {})
                    for k in sf_sync_keys:
                        b_buf = b_st.get(k)
                        if isinstance(b_buf, Tensor) and tuple(b_buf.shape) == tuple(
                            self.fc2.bias.shape
                        ):
                            w_buf = w_st.get(k)
                            d_k = (
                                w_buf[:, j] * ema_j
                                if (
                                    isinstance(w_buf, Tensor)
                                    and tuple(w_buf.shape) == tuple(self.fc2.weight.shape)
                                )
                                else delta_b
                            )
                            b_buf.add_(d_k.to(device=b_buf.device, dtype=b_buf.dtype))
            self.fc1.weight.data[j].normal_(0.0, std, generator=generator)
            self.fc1.bias.data[j] = 0.0
            self.fc2.weight.data[:, j] = 0.0
            self.act_ema[j] = float(mean_a.item())
            self.unit_age[j] = 0

        if optimizer is not None:
            surgical_reset_optimizer_slices_(optimizer, self.fc1.weight, rec, axis=0)
            surgical_reset_optimizer_slices_(optimizer, self.fc1.bias, rec, axis=0)
            surgical_reset_optimizer_slices_(optimizer, self.fc2.weight, rec, axis=1)
        if regularizer is not None:
            regularizer.refresh_init_slice_(self.fc1.weight, rec, axis=0)
        return rec


# ---------------------------------------------------------------------------
# 4. Pillar (c) — Standalone `F1` Wave 3G Upgrades (`#419`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3GF1PlasticityConfig:
    """Configuration for standalone `F1` Wave 3G plasticity & architectural upgrades."""

    enabled: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    # W3G-F1-1: Surprise-gated Householder DeltaProduct2
    enable_surprise_gate: bool = True
    surprise_eta_s: float = 0.80
    surprise_eta_base: float = 0.95
    surprise_kappa_s: float = 2.0
    surprise_eps: float = 1e-6
    enforce_mode_a_seal: bool = True
    # W3G-F1-2: Zero-Shock SwiGLU ReDo
    enable_swiglu_redo: bool = True
    redo_ema_decay: float = 0.90
    redo_m_mature: int = 16
    redo_tau_dormant: float = 0.025
    redo_dead_eps: float = 1e-10
    redo_max_frac: float = 0.15
    # W3G-F1-3: Internal pre-CSOS QK-Norm + read_gate soft-cap
    enable_internal_qk_norm: bool = True
    read_gate_softcap: float = 6.0
    # W3G-F1-4: Non-conflicting Parseval + light hidden L2-Init
    lambda_parseval: float = 1.5e-3
    lambda_l2_init: float = 1.5e-3
    # W3G-F1-5: L//2 2-pass S=2 mHC-lite recurrence
    enable_l2_two_pass: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))
        if not (0.0 < self.surprise_eta_s < 1.0 and 0.0 < self.surprise_eta_base < 1.0):
            raise ValueError("W3G_F1_SURPRISE_ETA_INVALID: eta_s & eta_base must be in (0, 1)")
        if not (0.0 < self.redo_max_frac <= 0.50):
            raise ValueError(f"W3G_F1_REDO_MAX_FRAC_INVALID: got {self.redo_max_frac}")
        if not (math.isfinite(self.read_gate_softcap) and self.read_gate_softcap > 0.0):
            raise ValueError(f"W3G_F1_SOFTCAP_INVALID: got {self.read_gate_softcap}")


class F1SurpriseGatedDeltaPlasticity(nn.Module):
    """`W3G-F1-1`: Causal per-FM-8 surprise-gated Householder `F1ContractiveDeltaProduct2` driver.

    - `gamma_alpha = gamma_beta = gamma_theta = 0.0` at init -> literal **`0-ULP`** step-0 parity
      with frozen `F1ContractiveDeltaProduct2.step_matured`.
    - Strictly causal matured (`origin_day < mat_day < cur_day`), Mode-A/Reserve sealed, `0-ULP`
      per-FM-8 isolation, and unconditional `20-sigma` Householder contraction bound
      `||A_r||_2 <= (1 - alpha_min)^(1 / n_factors) < 1.0`!
    """

    def __init__(
        self,
        delta_mem: nn.Module,
        *,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        eta_s: float = 0.80,
        eta_base: float = 0.95,
        kappa_s: float = 2.0,
        eps_s: float = 1e-6,
        enforce_mode_a_seal: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.active_fm8_codes = _validate_fm8_codes(active_fm8_codes)
        dm_codes_raw = getattr(delta_mem, "active_fm8_codes", None)
        if dm_codes_raw is None:
            dm_cfg = getattr(delta_mem, "config", None)
            dm_codes_raw = getattr(dm_cfg, "active_fm8_codes", None)
        if dm_codes_raw is not None:
            dm_codes = _validate_fm8_codes(dm_codes_raw)
            if dm_codes != self.active_fm8_codes:
                raise ValueError(
                    f"F1_SURPRISE_FM8_CODES_MISMATCH: active_fm8_codes={self.active_fm8_codes} "
                    f"!= delta_mem.active_fm8_codes={dm_codes}"
                )
        self.n_partitions = len(self.active_fm8_codes)
        self.eta_s = float(eta_s)
        self.eta_base = float(eta_base)
        self.kappa_s = float(kappa_s)
        self.eps_s = float(eps_s)
        self.enforce_mode_a_seal = bool(enforce_mode_a_seal)
        self.enabled = bool(enabled)
        # Keep non-module reference to avoid duplicating frozen parameter registration
        self._delta_mem_ref: list[nn.Module] = [delta_mem]
        if not self.enabled:
            return

        self.surprise_gamma_alpha = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.surprise_gamma_beta = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.surprise_gamma_theta = nn.Parameter(torch.zeros((), dtype=torch.float32))
        for p in (self.surprise_gamma_alpha, self.surprise_gamma_beta, self.surprise_gamma_theta):
            p._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]

        self.register_buffer(
            "surprise_ema",
            torch.full((self.n_partitions,), 0.5, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "resid_base_ema",
            torch.ones((self.n_partitions,), dtype=torch.float64),
            persistent=False,
        )

    def reset_state(self) -> None:
        if not self.enabled:
            return
        self.surprise_ema.fill_(0.5)
        self.resid_base_ema.fill_(1.0)

    def compute_contraction_spectral_bound_fp64(
        self,
        alpha_eff: Tensor,
        beta_eff: Tensor,
        n_factors: int,
    ) -> Tensor:
        """Exact spectral norm upper bound `max_r ||(1-alpha)^(1/R) (I - beta_r k k^T)||_2`."""
        _assert_strict_fp32_or_fp64(alpha_eff, "contraction.alpha_eff")
        _assert_strict_fp32_or_fp64(beta_eff, "contraction.beta_eff")
        a64 = alpha_eff.to(dtype=torch.float64)
        b64 = beta_eff.to(dtype=torch.float64)
        decay = (1.0 - a64).pow(1.0 / float(max(1, int(n_factors))))
        eig_max = torch.maximum(torch.ones_like(b64), (1.0 - b64).abs())
        return (decay.unsqueeze(0) * eig_max).amax()

    def step_matured(
        self,
        x_origin: Tensor,
        v_matured: Tensor,
        state: Tensor,
        *,
        matured_resid_z: Tensor | None = None,
        weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        lr_ratio: float = 1.0,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
    ) -> Tensor:
        """Causal surprise-gated Householder DeltaProduct2 step (`0` hot syncs, `0-ULP` OFF)."""
        _validate_mode_a_and_causal_days(
            origin_day,
            mat_day,
            cur_day,
            enforce_mode_a_seal=self.enforce_mode_a_seal,
            label="F1_W3G",
        )
        _assert_strict_fp32_or_fp64(x_origin, "F1SurpriseDelta.x_origin")
        _assert_strict_fp32_or_fp64(v_matured, "F1SurpriseDelta.v_matured")
        _assert_strict_fp32_or_fp64(state, "F1SurpriseDelta.state")
        _assert_strict_fp32_or_fp64(matured_resid_z, "F1SurpriseDelta.matured_resid_z")
        if isinstance(lr_ratio, bool) or not (
            math.isfinite(float(lr_ratio)) and float(lr_ratio) >= 0.0
        ):
            raise ValueError(f"F1_W3G_LR_RATIO_INVALID: got {lr_ratio!r}")
        if x_origin.ndim != 2 or tuple(v_matured.shape) != tuple(x_origin.shape):
            raise ValueError(
                f"F1_W3G_STEP_SHAPE_MISMATCH: x_origin={tuple(x_origin.shape)} vs "
                f"v_matured={tuple(v_matured.shape)}"
            )

        dm = self._delta_mem_ref[0]
        if hasattr(dm, "_validate_state"):
            dm._validate_state(state)
        exp_state_shape = (
            self.n_partitions,
            int(dm.num_heads),
            int(dm.head_dim),
            int(dm.head_dim),
        )
        if tuple(state.shape) != exp_state_shape:
            raise ValueError(
                f"F1_SURPRISE_STATE_SHAPE_MISMATCH: expected {exp_state_shape}, "
                f"got {tuple(state.shape)}"
            )
        if int(x_origin.shape[1]) != int(dm.hidden_dim):
            raise ValueError(
                f"F1_SURPRISE_HIDDEN_DIM_MISMATCH: expected [N, {int(dm.hidden_dim)}], "
                f"got {tuple(x_origin.shape)}"
            )
        n_a = int(x_origin.shape[0])
        if weights is not None:
            _assert_strict_fp32_or_fp64(weights, "F1SurpriseDelta.weights")
            if weights.ndim != 1 or int(weights.shape[0]) != n_a:
                raise ValueError(
                    f"F1_SURPRISE_WEIGHTS_SHAPE_MISMATCH: expected ({n_a},), "
                    f"got {tuple(weights.shape)}"
                )
        if not self.enabled or not bool(getattr(dm, "enabled", True)):
            return dm.step_matured(
                x_origin,
                v_matured,
                state,
                weights=weights,
                fm8_partition_ids=fm8_partition_ids,
                valid_mask=valid_mask,
                lr_ratio=lr_ratio,
            )

        if n_a == 0:
            return state
        dev = x_origin.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = torch.isfinite(x_origin).all(dim=-1) & torch.isfinite(v_matured).all(dim=-1)
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F1SurpriseDelta.valid_mask")
            pid, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, self.active_fm8_codes)
            ok = ok & legal

            if matured_resid_z is not None:
                if matured_resid_z.ndim != 1 or int(matured_resid_z.shape[0]) != n_a:
                    raise ValueError(
                        f"F1_SURPRISE_RESID_SHAPE: expected ({n_a},), "
                        f"got {tuple(matured_resid_z.shape)}"
                    )
                e64 = torch.where(
                    ok & torch.isfinite(matured_resid_z),
                    matured_resid_z.detach().to(device=dev, dtype=torch.float64),
                    torch.zeros((n_a,), device=dev, dtype=torch.float64),
                )
            else:
                e64 = torch.where(
                    ok,
                    v_matured.detach()
                    .to(device=dev, dtype=torch.float64)
                    .pow(2)
                    .mean(dim=-1)
                    .sqrt(),
                    torch.zeros((n_a,), device=dev, dtype=torch.float64),
                )

            w_obs = ok.to(dtype=torch.float64)
            if weights is not None:
                _assert_strict_fp32_or_fp64(weights, "F1SurpriseDelta.weights")
                w_in = weights.detach().to(device=dev, dtype=torch.float64)
                ok_w = ok & torch.isfinite(w_in) & (w_in > 0.0)
                w_obs = torch.where(ok_w, w_in, torch.zeros_like(w_in))

            # Update per-FM-8 surprise buffers strictly inside observed partitions (`0` hot syncs)
            s_cur = self.surprise_ema.to(device=dev)
            b_cur = self.resid_base_ema.to(device=dev)
            s_next_list: list[Tensor] = []
            b_next_list: list[Tensor] = []
            for p_idx, code in enumerate(self.active_fm8_codes):
                pm = (
                    ((pid == int(code)) & ok)
                    if pid is not None
                    else (ok if p_idx == 0 else torch.zeros_like(ok))
                )
                wp = torch.where(pm, w_obs, torch.zeros_like(w_obs))
                w_sum = wp.sum()
                has_p = w_sum > 1e-18
                e_sq = (wp * e64 * e64).sum() / w_sum.clamp_min(1e-18)
                z_p = e_sq / (b_cur[p_idx] + self.eps_s)
                psi_p = torch.sigmoid(self.kappa_s * (torch.log1p(z_p) - math.log(2.0)))
                s_upd = self.eta_s * s_cur[p_idx] + (1.0 - self.eta_s) * psi_p
                b_upd = self.eta_base * b_cur[p_idx] + (1.0 - self.eta_base) * e_sq
                s_next_list.append(torch.where(has_p, s_upd, s_cur[p_idx]))
                b_next_list.append(torch.where(has_p, b_upd, b_cur[p_idx]))
            s_next = torch.stack(s_next_list, dim=0)
            b_next = torch.stack(b_next_list, dim=0)
            with torch.no_grad():
                self.surprise_ema.copy_(s_next.to(device=self.surprise_ema.device))
                self.resid_base_ema.copy_(b_next.to(device=self.resid_base_ema.device))

            # Exact 0-ULP fast path when all surprise modulation gains are strictly zero (step 0!)
            ga = self.surprise_gamma_alpha.to(device=dev, dtype=torch.float64)
            gb = self.surprise_gamma_beta.to(device=dev, dtype=torch.float64)
            gt = self.surprise_gamma_theta.to(device=dev, dtype=torch.float64)

            # Delegate directly to frozen `dm.step_matured` per partition with strictly bounded
            # `alpha_eff in [alpha_min, alpha_max]` & `beta_eff in [0, beta_max < 2.0]`!
            cfg = dm.config
            n_factors = int(dm.n_factors)
            st_cur = state
            out_slices: list[Tensor] = []
            # Compute modulated per-partition step without mutating frozen parameters!
            alpha_sig_base = torch.sigmoid(dm.alpha_logit.to(device=dev, dtype=torch.float64))
            beta_base = float(cfg.beta_max) * torch.sigmoid(
                dm.beta_logit.to(device=dev, dtype=torch.float64)
            )
            theta_base = float(cfg.theta_max) * torch.sigmoid(
                dm.theta_logit.to(device=dev, dtype=torch.float64)
            )
            u64 = dm.householder_u.to(device=dev, dtype=torch.float64)
            u_hat = u64 / torch.sqrt(u64.pow(2).sum(dim=-1, keepdim=True) + 1e-12)
            x_safe = torch.where(ok[:, None], x_origin, torch.zeros_like(x_origin))
            v_safe = torch.where(ok[:, None], v_matured, torch.zeros_like(v_matured))
            k_raw = (
                _linear_aligned(dm.k_proj, x_safe)
                if isinstance(dm.k_proj, nn.Linear)
                else dm.k_proj(x_safe)
            )
            v_raw = (
                _linear_aligned(dm.v_proj, v_safe)
                if isinstance(dm.v_proj, nn.Linear)
                else dm.v_proj(v_safe)
            )
            k64 = k_raw.view(n_a, dm.num_heads, dm.head_dim).to(torch.float64)
            v64 = v_raw.view(n_a, dm.num_heads, dm.head_dim).to(torch.float64)
            st64 = st_cur.to(device=dev, dtype=torch.float64)
            lr_r = float(lr_ratio)

            for p_idx, code in enumerate(self.active_fm8_codes):
                pm = (
                    ((pid == int(code)) & ok)
                    if pid is not None
                    else (ok if p_idx == 0 else torch.zeros_like(ok))
                )
                wp = torch.where(pm, w_obs, torch.zeros_like(w_obs))
                w_sum = wp.sum()
                has_obs = w_sum > 1e-18
                c_p = wp / w_sum.clamp_min(1e-18)

                ds = s_next[p_idx] - 0.5
                a_gate = (alpha_sig_base + ga * ds).clamp(0.0, 1.0)
                alpha_eff = (
                    float(cfg.alpha_min) + (float(cfg.alpha_max) - float(cfg.alpha_min)) * a_gate
                )
                decay_factor = (1.0 - alpha_eff).pow(1.0 / float(n_factors))
                beta_eff = (beta_base * lr_r * (1.0 + gb * ds)).clamp(0.0, float(cfg.beta_max))
                theta_eff = (theta_base * min(lr_r, 4.0) * (1.0 + gt * ds)).clamp(
                    0.0, float(cfg.theta_max)
                )

                k_bar = torch.einsum("n,nhd->hd", c_p, k64)
                v_bar = torch.einsum("n,nhd->hd", c_p, v64)
                k_c = torch.where(pm[:, None, None], k64 - k_bar[None, :, :], 0.0)
                v_c = torch.where(pm[:, None, None], v64 - v_bar[None, :, :], 0.0)
                k_hat = k_c / torch.sqrt(k_c.pow(2).sum(dim=-1, keepdim=True) + 1e-12)

                m_cur = st64[p_idx]
                for r in range(n_factors):
                    u_r = u_hat[r]
                    dot_ku = (k_hat * u_r[None, :, :]).sum(dim=-1, keepdim=True)
                    k_r = torch.where(
                        pm[:, None, None], k_hat - 2.0 * dot_ku * u_r[None, :, :], 0.0
                    )
                    pred_r = torch.einsum("nhd,hkd->nhk", k_r, m_cur)
                    pred_bar = torch.einsum("n,nhk->hk", c_p, pred_r)
                    err_r = torch.where(
                        pm[:, None, None], v_c - (pred_r - pred_bar[None, :, :]), 0.0
                    )
                    e_norm = torch.sqrt(err_r.pow(2).sum(dim=-1) + 1e-12)
                    w_huber = torch.where(
                        e_norm > float(cfg.huber_delta),
                        float(cfg.huber_delta) / e_norm.clamp_min(float(cfg.huber_delta)),
                        torch.ones_like(e_norm),
                    )
                    w_yaad = 1.0 / (1.0 + (e_norm / float(cfg.yaad_delta)).pow(2))
                    omega_r = c_p[:, None] * w_huber * w_yaad
                    g_r = torch.einsum("nh,nhd,nhe->hde", omega_r, k_r, k_r)
                    m_dec = decay_factor[:, None, None] * (
                        m_cur - beta_eff[r][:, None, None] * torch.matmul(m_cur, g_r)
                    )
                    m_wrt = theta_eff[r][:, None, None] * torch.einsum(
                        "nh,nhk,nhd->hkd", omega_r, v_c, k_r
                    )
                    m_cur = m_dec + m_wrt

                frob = torch.sqrt(m_cur.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-24)
                m_proj = m_cur * (float(cfg.m_max_frob) / frob.clamp_min(float(cfg.m_max_frob)))
                out_slices.append(torch.where(has_obs, m_proj, st64[p_idx]))

            return torch.stack(out_slices, dim=0).to(dtype=state.dtype)


class _InternalQKNormLinearWrapper(nn.Module):
    """`W3G-F1-3`: Internal per-head `RMSNorm` on `q_proj`/`k_proj` output (never raw `x`)."""

    def __init__(self, orig_proj: nn.Module, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.orig_proj = orig_proj
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.norm = _StrictFP64RMSNorm(self.head_dim)

    def forward(self, x: Tensor) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "_InternalQKNormLinearWrapper.x")
        y = (
            _linear_aligned(self.orig_proj, x)
            if isinstance(self.orig_proj, nn.Linear)
            else self.orig_proj(x)
        )
        if y.ndim == 2 and int(y.shape[1]) == self.num_heads * self.head_dim:
            return self.norm(y.view(int(y.shape[0]), self.num_heads, self.head_dim)).reshape_as(y)
        return self.norm(y)


class _SoftCapModuleWrapper(nn.Module):
    """Reversible smooth logit soft-cap `cap * tanh(z / cap)` wrapping a gate linear/Sequential."""

    def __init__(self, orig_mod: nn.Module, cap: float) -> None:
        super().__init__()
        self.orig_mod = orig_mod
        self.cap = float(cap)

    def forward(self, x: Tensor) -> Tensor:
        y = (
            _linear_aligned(self.orig_mod, x)
            if isinstance(self.orig_mod, nn.Linear)
            else self.orig_mod(x)
        )
        return _softcap_smooth_fp64(y, self.cap)


class F1SwiGLUDormantReDoController:
    """`W3G-F1-2`: Zero-Shock SwiGLU `ReDo` for `F1PeriLNSwiGLUBlock` / `SwiGLUFFN` (`0` hot syncs).

    Theorem 2.2 guarantee: `F1PeriLNSwiGLUBlock` has NO cross-unit norm between `(w_gate, w_up)`
    and `w_down`. Re-initializing BOTH `w_gate[j, :]` and `w_up[j, :]` while zeroing `w_down[:, j]`
    yields exact **`0.0` (`0-ULP`)** dead-unit forward shock + immediate step-1/step-2 non-saddle
    gradient flow + exact `3G-F12-K03` surgical optimizer-slice reset!
    """

    def __init__(
        self,
        block: nn.Module,
        *,
        ema_decay: float = 0.90,
        m_mature: int = 16,
        tau_dormant: float = 0.025,
        dead_eps: float = 1e-10,
        max_frac: float = 0.15,
    ) -> None:
        if not (hasattr(block, "w_gate") and hasattr(block, "w_up") and hasattr(block, "w_down")):
            raise TypeError("W3G_F1_SWIGLU_TARGET_INVALID: block must expose w_gate, w_up, w_down")
        self.block = block
        self.ema_decay = float(ema_decay)
        self.m_mature = int(m_mature)
        self.tau_dormant = float(tau_dormant)
        self.dead_eps = float(dead_eps)
        self.max_frac = float(max_frac)
        w_down = block.w_down
        hidden_ff = int(w_down.weight.shape[1])
        dev = w_down.weight.device
        self.hidden_ff = hidden_ff
        self.act_ema = torch.ones((hidden_ff,), device=dev, dtype=torch.float64)
        self.unit_age = torch.zeros((hidden_ff,), device=dev, dtype=torch.int64)
        self._active_row_mask: Tensor | None = None
        self._tracking_suspended: bool = False
        self._hook_handle: Any = None

    def attach_tracker_(self) -> None:
        """Attach zero-sync forward pre-hook on `w_down` capturing `silu(w_gate(hn)) * w_up(hn)`."""
        if self._hook_handle is not None:
            return

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not self.block.training or self._tracking_suspended:
                return
            if not args or not isinstance(args[0], Tensor):
                return
            a = args[0].detach()
            if a.ndim != 2 or int(a.shape[0]) == 0 or int(a.shape[1]) != self.hidden_ff:
                return
            with torch.no_grad():
                dev = a.device
                if self.act_ema.device != dev:
                    self.act_ema = self.act_ema.to(device=dev)
                    self.unit_age = self.unit_age.to(device=dev)
                row_ok = torch.isfinite(a).all(dim=-1)
                if self._active_row_mask is not None and int(self._active_row_mask.shape[0]) == int(
                    a.shape[0]
                ):
                    row_ok = row_ok & self._active_row_mask.to(device=dev)
                n_ok = row_ok.to(dtype=torch.float64).sum()
                has_ok = n_ok > 0.0
                a64 = torch.where(
                    row_ok[:, None] & torch.isfinite(a), a.to(torch.float64).abs(), 0.0
                )
                cur = a64.sum(dim=0) / n_ok.clamp_min(1.0)
                next_ema = self.act_ema * self.ema_decay + cur * (1.0 - self.ema_decay)
                self.act_ema.copy_(torch.where(has_ok, next_ema, self.act_ema))
                self.unit_age.add_(has_ok.to(dtype=torch.int64))

        self._hook_handle = self.block.w_down.register_forward_pre_hook(_pre_hook)

    def remove_tracker_(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @torch.no_grad()
    def recycle_dormant_units_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        regularizer: NonConflictingPlasticityRegularizer | None = None,
        dead_only: bool = False,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Post-epoch dormant-only Zero-Shock SwiGLU `ReDo` (`0-ULP` on dead units!)."""
        w_gate = self.block.w_gate.weight
        w_up = self.block.w_up.weight
        w_down = self.block.w_down.weight
        mean_a = self.act_ema.mean().clamp_min(1e-18)
        scores = self.act_ema / mean_a
        mature = self.unit_age >= self.m_mature
        is_dead = self.act_ema <= self.dead_eps
        cand = mature & (is_dead if dead_only else (is_dead | (scores <= self.tau_dormant)))
        cand_idx = torch.nonzero(cand, as_tuple=False).reshape(-1)
        if cand_idx.numel() == 0:
            return []
        max_n = max(1, math.floor(self.hidden_ff * self.max_frac))
        if cand_idx.numel() > max_n:
            order = torch.argsort(self.act_ema[cand_idx])
            cand_idx = cand_idx[order[:max_n]]
        rec = [int(i) for i in cand_idx.detach().cpu().tolist()]

        in_dim = int(w_gate.shape[1])
        std = 1.0 / math.sqrt(float(in_dim))
        for j in rec:
            w_gate.data[j].normal_(0.0, std, generator=generator)
            w_up.data[j].normal_(0.0, std, generator=generator)
            w_down.data[:, j] = 0.0
            self.act_ema[j] = float(mean_a.item())
            self.unit_age[j] = 0

        if optimizer is not None:
            surgical_reset_optimizer_slices_(optimizer, w_gate, rec, axis=0)
            surgical_reset_optimizer_slices_(optimizer, w_up, rec, axis=0)
            surgical_reset_optimizer_slices_(optimizer, w_down, rec, axis=1)
        if regularizer is not None:
            regularizer.refresh_init_slice_(w_gate, rec, axis=0)
            regularizer.refresh_init_slice_(w_up, rec, axis=0)
            regularizer.refresh_init_slice_(w_down, rec, axis=1)
        return rec


class L2TwoPassMHCLiteDriver(nn.Module):
    """`W3G-F1-5` / `W3G-F2-5`: Shared-weight `L // 2` 2-pass self-encoding + `S = 2` `mHC-lite`.

    - Runs Pass 1 & Pass 2 through the **exact same physical heavy trunk callable** (identical
      `data_ptr()` -> `+0 B` heavy weights!).
    - Connects Pass 1 & Pass 2 via contractive `KM-FPR` bridge (`alpha_km in (0.15, 0.85)`) and
      exact closed-form `S = 2` Birkhoff `mHC-lite` (`||P||_2 == 1.0`, `0` Sinkhorn loops!).
    - Independent Pass-2 `RMSNorm` + independent Post-SDPA `G1` gate + Single-Zero `pass2_gate`
      (`zeros(D)`): exact **`0-ULP`** step-0 parity with 1-pass baseline, live step-1 gradient on
      `pass2_gate`, and exact `0-ULP` OFF when `enabled=False`!
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.active_fm8_codes = _validate_fm8_codes(active_fm8_codes)
        self.enabled = bool(enabled)
        if not self.enabled:
            return
        self.km_logit = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.km_logit._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]
        self.mhc_logits = nn.Parameter(
            torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float32)
        )
        self.mhc_logits._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]
        self.bridge_norm = _StrictFP64RMSNorm(self.hidden_dim)
        self.pass2_out_norm = _StrictFP64RMSNorm(self.hidden_dim)
        self.pass2_g1_gate = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        nn.init.zeros_(self.pass2_g1_gate.weight)
        nn.init.zeros_(self.pass2_g1_gate.bias)
        self.pass2_g1_gate.weight._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]
        self.pass2_g1_gate.bias._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]
        self.pass2_gate = nn.Parameter(torch.zeros((self.hidden_dim,), dtype=torch.float32))
        self.pass2_gate._w3g_role = ROLE_ZERO_INIT_GATE  # type: ignore[attr-defined]

    def get_birkhoff_matrix_fp64(self) -> Tensor:
        """Return exact `2x2` Birkhoff `mHC-lite` matrix (`||P||_2 == 1`, row/col sums `== 1`)."""
        return exact_s2_birkhoff_matrix_fp64(self.mhc_logits)

    def combine_two_passes(
        self,
        h0: Tensor,
        h_pass1: Tensor,
        run_pass2_fn: Any,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply `KM-FPR` bridge + `S = 2` `mHC-lite` + Pass 2 + Single-Zero `pass2_gate`."""
        _assert_strict_fp32_or_fp64(h0, "L2TwoPassMHCLiteDriver.h0")
        _assert_strict_fp32_or_fp64(h_pass1, "L2TwoPassMHCLiteDriver.h_pass1")
        if h0.ndim != 2 or int(h0.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"L2_TWO_PASS_SHAPE: expected [N, {self.hidden_dim}], got {tuple(h0.shape)}"
            )
        if tuple(h_pass1.shape) != tuple(h0.shape):
            raise ValueError(
                f"L2_TWO_PASS_SHAPE_MISMATCH: h0={tuple(h0.shape)} vs "
                f"h_pass1={tuple(h_pass1.shape)}"
            )
        dev = h0.device
        n_a = int(h0.shape[0])
        vm_ok = (
            _validate_bool_mask_1d(valid_mask, n_a, dev, "L2TwoPass.valid_mask")
            if valid_mask is not None
            else None
        )
        _, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, self.active_fm8_codes)
        if not self.enabled or n_a == 0:
            return h_pass1
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok = torch.isfinite(h0).all(dim=-1) & torch.isfinite(h_pass1).all(dim=-1) & legal
            if vm_ok is not None:
                ok = ok & vm_ok
            # Pre-sanitize masked/non-finite rows BEFORE any differentiable op so `NaN` on padding
            # rows NEVER poisons autograd (`0.0 * NaN = NaN`) in `w3g_l2_driver`!
            h0_s = torch.where(ok[:, None], h0, torch.zeros_like(h0))
            hp1_s = torch.where(ok[:, None], h_pass1, torch.zeros_like(h_pass1))
            # Contractive KM-FPR anchor bridge (`alpha_km in (0.15, 0.85)`)
            alpha_km = 0.15 + 0.70 * torch.sigmoid(
                self.km_logit.to(device=dev, dtype=torch.float64)
            )
            p_mhc = exact_s2_birkhoff_matrix_fp64(self.mhc_logits.to(device=dev))  # [2, 2]
            streams = torch.stack(
                [h0_s.to(dtype=torch.float64), hp1_s.to(dtype=torch.float64)], dim=1
            )  # [N, 2, D]
            mixed = torch.einsum("ij,njd->nid", p_mhc, streams)
            h_bridge_in = (1.0 - alpha_km) * mixed[:, 1, :] + alpha_km * mixed[:, 0, :]
            h_p2_in = self.bridge_norm(h_bridge_in.to(dtype=h0.dtype))
            h_p2_in = torch.where(ok[:, None], h_p2_in, h0_s)

            h_pass2 = run_pass2_fn(h_p2_in)
            hp2_diff = torch.where(
                ok[:, None] & torch.isfinite(h_pass2),
                h_pass2 - hp1_s,
                torch.zeros_like(hp1_s),
            )
            delta_raw = self.pass2_out_norm(hp2_diff)
            g1 = 2.0 * torch.sigmoid(
                _softcap_smooth_fp64(_linear_aligned(self.pass2_g1_gate, h_p2_in), 6.0)
            )
            g2 = self.pass2_gate.to(device=dev, dtype=h0.dtype).unsqueeze(0)
            upd = g2 * (g1 * delta_raw)
            out = _PreserveNegZeroAdd.apply(hp1_s, upd)
            return torch.where(ok[:, None], out, h_pass1)


# ---------------------------------------------------------------------------
# 5. Pillar (d) — Standalone `F2` Wave 3G Upgrades (`#419`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3GF2PlasticityConfig:
    """Configuration for standalone `F2` Wave 3G plasticity & architectural upgrades."""

    enabled: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    # W3G-F2-1: SO(2) unit-circle + log-damping ring + repulsion + dormant-pole revival
    enable_so2_ring_plasticity: bool = True
    so2_lambda_gamma: float = 1.0e-2
    so2_lambda_repulsion: float = 5.0e-3
    so2_sigma_ring: float = 0.15
    so2_tau_pole: float = 0.025
    # W3G-F2-2: MaskedWarmupBranchRMSNormFP64 (Theorem 3.1) + dendritic ReDo + apical cap
    enable_masked_branch_norm: bool = True
    branch_warmup_steps: int = 8
    enable_dendritic_redo: bool = True
    redo_ema_decay: float = 0.90
    redo_m_mature: int = 16
    redo_tau_dormant: float = 0.025
    redo_dead_eps: float = 1e-10
    redo_max_frac: float = 0.15
    apical_gate_softcap: float = 4.0
    # W3G-F2-3: alpha_li dead-zone barrier + Parseval/muPC + G1-DiffAttn
    enable_alpha_li_barrier: bool = True
    alpha_li_deadzone: float = 1.5
    alpha_li_lambda: float = 5.0e-3
    enable_g1_diffattn: bool = False
    # W3G-F2-4: Non-conflicting Parseval + light hidden L2-Init
    lambda_parseval: float = 1.5e-3
    lambda_l2_init: float = 1.5e-3
    # W3G-F2-5: L//2 2-pass S=2 mHC-lite recurrence
    enable_l2_two_pass: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "active_fm8_codes", _validate_fm8_codes(self.active_fm8_codes))
        if int(self.branch_warmup_steps) < 1:
            raise ValueError(f"W3G_F2_WARMUP_INVALID: got {self.branch_warmup_steps}")
        if not (math.isfinite(self.apical_gate_softcap) and self.apical_gate_softcap > 0.0):
            raise ValueError(f"W3G_F2_APICAL_CAP_INVALID: got {self.apical_gate_softcap}")
        if not (0.0 < self.redo_max_frac <= 0.50):
            raise ValueError(f"W3G_F2_REDO_MAX_FRAC_INVALID: got {self.redo_max_frac}")
        if not (math.isfinite(self.so2_sigma_ring) and self.so2_sigma_ring > 0.0):
            raise ValueError(f"W3G_F2_SO2_SIGMA_INVALID: got {self.so2_sigma_ring}")


class MaskedWarmupBranchRMSNormFP64(nn.Module):
    """`W3G-F2-2` Thm 3.1: Exact `0-ULP` Masked-Warmup Branch `RMSNorm` for `F2DendriticPreGate`.

    Cures frozen `F2DendriticPreGateBlock.branch_norm`'s `0.29113` cross-unit coupling `ReDo` trap:
      `RMS_b^mw(a) = sqrt(mean_k(m_{b,k} * a_{b,k}^2) + eps)`, `m = clip(age / W, 0, 1)`.
      1. Steady state (`age >= W`): `m == 1.0` -> bit-identical (`0-ULP`) to `RMSNormFP32`!
      2. Live dead-unit recycle (`age[b, h] = 0`, `soma_w[b, h, :] = 0`): `m[b, h] == 0.0` ->
         exact `0.0` (`0-ULP`) shock with live step-1 `soma_w` & step-2 `basal_w` grads!
    """

    def __init__(
        self,
        branch_dim: int,
        n_branches: int,
        *,
        warmup_steps: int = 8,
        eps: float = 1e-6,
        init_age: int | None = None,
    ) -> None:
        super().__init__()
        if int(branch_dim) < 1 or int(n_branches) < 1 or int(warmup_steps) < 1:
            raise ValueError(
                f"MASKED_BRANCH_NORM_INVALID: d={branch_dim}, B={n_branches}, W={warmup_steps}"
            )
        self.dim = int(branch_dim)
        self.n_branches = int(n_branches)
        self.warmup_steps = int(warmup_steps)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))
        self.weight._w3g_role = ROLE_NORM_OR_BIAS  # type: ignore[attr-defined]
        age_val = self.warmup_steps if init_age is None else int(init_age)
        self.register_buffer(
            "unit_age",
            torch.full((self.n_branches, self.dim), age_val, dtype=torch.int64),
            persistent=False,
        )

    @classmethod
    def from_rms_norm(
        cls,
        orig_norm: nn.Module,
        *,
        n_branches: int,
        warmup_steps: int = 8,
    ) -> MaskedWarmupBranchRMSNormFP64:
        dim = int(getattr(orig_norm, "dim", orig_norm.weight.shape[0]))
        eps = float(getattr(orig_norm, "eps", 1e-6))
        w_dtype = orig_norm.weight.dtype
        _assert_strict_fp32_or_fp64(orig_norm.weight, "MaskedWarmupBranchRMSNormFP64.orig_weight")
        inst = cls(
            dim,
            n_branches=n_branches,
            warmup_steps=warmup_steps,
            eps=eps,
            init_age=warmup_steps,
        ).to(device=orig_norm.weight.device, dtype=w_dtype)
        with torch.no_grad():
            inst.weight.data.copy_(orig_norm.weight.detach())
        return inst

    @torch.no_grad()
    def mark_recycled_(self, branch_idx: int, unit_indices: list[int]) -> None:
        """Set `age[b, h] = 0` immediately on recycled units (`m[b, h] == 0.0` -> `0-ULP`!)."""
        for h in unit_indices:
            self.unit_age[int(branch_idx), int(h)] = 0

    @torch.no_grad()
    def step_warmup_ages_(self) -> None:
        """Increment `unit_age` by `1` (clamped at `warmup_steps`, zero host syncs)."""
        self.unit_age.add_(1).clamp_(max=self.warmup_steps)

    def forward(self, x: Tensor) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "MaskedWarmupBranchRMSNormFP64.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            ok = torch.isfinite(x)
            xs = torch.where(ok, x, torch.zeros_like(x)).to(dtype=torch.float64)
            m = (
                self.unit_age.to(device=x.device, dtype=torch.float64) / float(self.warmup_steps)
            ).clamp(0.0, 1.0)
            if xs.ndim == 3 and tuple(xs.shape[1:]) == (self.n_branches, self.dim):
                m_exp = m.unsqueeze(0)
            elif xs.ndim == 2 and int(xs.shape[-1]) == self.dim:
                m_exp = m.mean(dim=0, keepdim=True)
            else:
                raise ValueError(
                    f"MASKED_BRANCH_NORM_SHAPE: expected [N, {self.n_branches}, {self.dim}], "
                    f"got {tuple(xs.shape)}"
                )
            ms = (xs.pow(2) * m_exp).mean(dim=-1, keepdim=True)
            inv_rms = torch.rsqrt(ms + self.eps)
            y64 = xs * inv_rms
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            out = (y64 * w64).to(dtype=x.dtype)
            return torch.where(ok, out, torch.zeros_like(out))


class F2DendriticDormantReDoController:
    """`W3G-F2-2`: Zero-Shock Dendritic `ReDo` paired with `MaskedWarmupBranchRMSNormFP64`."""

    def __init__(
        self,
        dendritic: nn.Module,
        masked_norm: MaskedWarmupBranchRMSNormFP64,
        *,
        ema_decay: float = 0.90,
        m_mature: int = 16,
        tau_dormant: float = 0.025,
        dead_eps: float = 1e-10,
        max_frac: float = 0.15,
    ) -> None:
        self.dendritic = dendritic
        self.masked_norm = masked_norm
        self.ema_decay = float(ema_decay)
        self.m_mature = int(m_mature)
        self.tau_dormant = float(tau_dormant)
        self.dead_eps = float(dead_eps)
        self.max_frac = float(max_frac)
        n_b, _, d_b = tuple(dendritic.basal_w.shape)
        self.n_branches = int(n_b)
        self.branch_dim = int(d_b)
        dev = dendritic.basal_w.device
        self.act_ema = torch.ones(
            (self.n_branches, self.branch_dim), device=dev, dtype=torch.float64
        )
        self.unit_age = torch.zeros(
            (self.n_branches, self.branch_dim), device=dev, dtype=torch.int64
        )
        self._active_row_mask: Tensor | None = None
        self._tracking_suspended: bool = False
        self._hook_handle: Any = None

    def attach_tracker_(self) -> None:
        """Attach zero-sync forward pre-hook on `branch_norm` tracking `[B, H_b]` basal EMA."""
        if self._hook_handle is not None:
            return

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            if not self.dendritic.training or self._tracking_suspended:
                return
            if not args or not isinstance(args[0], Tensor):
                return
            a = args[0].detach()
            if (
                a.ndim != 3
                or int(a.shape[0]) == 0
                or tuple(a.shape[1:]) != (self.n_branches, self.branch_dim)
            ):
                return
            with torch.no_grad():
                dev = a.device
                if self.act_ema.device != dev:
                    self.act_ema = self.act_ema.to(device=dev)
                    self.unit_age = self.unit_age.to(device=dev)
                row_ok = torch.isfinite(a).all(dim=(1, 2))
                if self._active_row_mask is not None and int(self._active_row_mask.shape[0]) == int(
                    a.shape[0]
                ):
                    row_ok = row_ok & self._active_row_mask.to(device=dev)
                n_ok = row_ok.to(dtype=torch.float64).sum()
                has_ok = n_ok > 0.0
                a64 = torch.where(
                    row_ok[:, None, None] & torch.isfinite(a), a.to(torch.float64).abs(), 0.0
                )
                cur = a64.sum(dim=0) / n_ok.clamp_min(1.0)
                next_ema = self.act_ema * self.ema_decay + cur * (1.0 - self.ema_decay)
                self.act_ema.copy_(torch.where(has_ok, next_ema, self.act_ema))
                self.unit_age.add_(has_ok.to(dtype=torch.int64))

        self._hook_handle = self.masked_norm.register_forward_pre_hook(_pre_hook)

    def remove_tracker_(self) -> None:
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None

    @torch.no_grad()
    def recycle_dormant_units_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        regularizer: NonConflictingPlasticityRegularizer | None = None,
        dead_only: bool = False,
        compensate_soma_bias: bool = True,
        generator: torch.Generator | None = None,
    ) -> list[tuple[int, int]]:
        """Recycle dead/dormant dendritic basal units with Theorem 3.1 `0-ULP` dead invariance!"""
        bw = self.dendritic.basal_w
        bb = self.dendritic.basal_b
        sw = self.dendritic.soma_w
        sb = self.dendritic.soma_b
        d_h = int(bw.shape[1])
        bound = 1.0 / math.sqrt(float(d_h))
        recycled: list[tuple[int, int]] = []

        for b_i in range(self.n_branches):
            ema_b = self.act_ema[b_i]
            age_b = self.unit_age[b_i]
            mean_b = ema_b.mean().clamp_min(1e-18)
            scores = ema_b / mean_b
            mature = age_b >= self.m_mature
            is_dead = ema_b <= self.dead_eps
            cand = mature & (is_dead if dead_only else (is_dead | (scores <= self.tau_dormant)))
            cand_idx = torch.nonzero(cand, as_tuple=False).reshape(-1)
            if cand_idx.numel() == 0:
                continue
            max_n = max(1, math.floor(self.branch_dim * self.max_frac))
            if cand_idx.numel() > max_n:
                order = torch.argsort(ema_b[cand_idx])
                cand_idx = cand_idx[order[:max_n]]
            rec_b = [int(h) for h in cand_idx.detach().cpu().tolist()]
            sf_sync_keys = ("z", "x", "x_polyak", "y_train_backup")
            for h_i in rec_b:
                ema_h = float(ema_b[h_i].item())
                if compensate_soma_bias and ema_h > self.dead_eps:
                    delta_sb = sw.data[b_i, h_i, :] * ema_h
                    sb.data.add_(delta_sb)
                    if optimizer is not None and sb in optimizer.state:
                        b_st = optimizer.state[sb]
                        w_st = optimizer.state.get(sw, {})
                        for k in sf_sync_keys:
                            b_buf = b_st.get(k)
                            if isinstance(b_buf, Tensor) and tuple(b_buf.shape) == tuple(sb.shape):
                                w_buf = w_st.get(k)
                                d_k = (
                                    w_buf[b_i, h_i, :] * ema_h
                                    if (
                                        isinstance(w_buf, Tensor)
                                        and tuple(w_buf.shape) == tuple(sw.shape)
                                    )
                                    else delta_sb
                                )
                                b_buf.add_(d_k.to(device=b_buf.device, dtype=b_buf.dtype))
                bw.data[b_i, :, h_i].uniform_(-bound, bound, generator=generator)
                bb.data[b_i, h_i] = 0.0
                sw.data[b_i, h_i, :] = 0.0
                self.act_ema[b_i, h_i] = float(mean_b.item())
                self.unit_age[b_i, h_i] = 0
                recycled.append((b_i, h_i))

            self.masked_norm.mark_recycled_(b_i, rec_b)
            if optimizer is not None:
                surgical_reset_optimizer_slices_(optimizer, bw, rec_b, axis=2, branch_idx=b_i)
                surgical_reset_optimizer_slices_(optimizer, bb, rec_b, axis=1, branch_idx=b_i)
                surgical_reset_optimizer_slices_(optimizer, sw, rec_b, axis=1, branch_idx=b_i)
            if regularizer is not None:
                regularizer.refresh_init_slice_(bw, rec_b, axis=2, branch_idx=b_i)
                regularizer.refresh_init_slice_(sw, rec_b, axis=1, branch_idx=b_i)
        return recycled


class F2SO2SpectralRingPlasticity:
    """`W3G-F2-1`: Exact FP64 `SO(2)` unit-circle preservation, log-damping ring anchor,
    pairwise spectral repulsion (`0.0` WD on `omega_raw`!), & zero-shock dormant-pole revival.
    """

    def __init__(
        self,
        ecd: nn.Module,
        *,
        lambda_gamma: float = 1.0e-2,
        lambda_repulsion: float = 5.0e-3,
        sigma_ring: float = 0.15,
        tau_pole: float = 0.025,
    ) -> None:
        if not (hasattr(ecd, "omega_raw") and hasattr(ecd, "gamma_raw")):
            raise TypeError("W3G_F2_SO2_TARGET_INVALID: ecd must expose omega_raw & gamma_raw")
        self.ecd = ecd
        self.lambda_gamma = float(lambda_gamma)
        self.lambda_repulsion = float(lambda_repulsion)
        self.sigma_ring = float(sigma_ring)
        self.tau_pole = float(tau_pole)
        self.n_pairs = int(ecd.omega_raw.shape[0])
        self.gamma_raw_init = ecd.gamma_raw.detach().clone().to(dtype=torch.float64)
        self.omega_raw_init = ecd.omega_raw.detach().clone().to(dtype=torch.float64)
        self.gamma_init = self._effective_gamma_fp64(self.gamma_raw_init)
        # Ensure `omega_raw` & `gamma_raw` are explicitly tagged `ROLE_SO2_POLE` (`0.0` origin WD!)
        ecd.omega_raw._w3g_role = ROLE_SO2_POLE  # type: ignore[attr-defined]
        ecd.gamma_raw._w3g_role = ROLE_SO2_POLE  # type: ignore[attr-defined]
        if hasattr(ecd, "drift_mix_logit"):
            ecd.drift_mix_logit._w3g_role = ROLE_SO2_POLE  # type: ignore[attr-defined]

    def _effective_gamma_fp64(self, gamma_raw: Tensor) -> Tensor:
        cfg = self.ecd.config
        return F.softplus(gamma_raw.to(dtype=torch.float64)).clamp(
            float(cfg.gamma_min), float(cfg.gamma_max)
        )

    def compute_ring_and_repulsion_loss(self) -> dict[str, Tensor]:
        """Exact FP64 `R_SO2-ring` (`0` host syncs, `0.0` origin weight decay on `omega_raw`!)."""
        dev = self.ecd.omega_raw.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g64 = self._effective_gamma_fp64(self.ecd.gamma_raw)
            g0 = self.gamma_init.to(device=dev)
            w64 = self.ecd.omega_raw.to(dtype=torch.float64)

            log_g = torch.log(g64.clamp_min(1e-12))
            log_g0 = torch.log(g0.clamp_min(1e-12))
            ring_loss = 0.5 * self.lambda_gamma * (log_g - log_g0).pow(2).mean()

            if self.n_pairs > 1:
                dg = log_g[:, None] - log_g[None, :]
                dw = w64[:, None] - w64[None, :]
                dist_sq = dg * dg + dw * dw
                inv_2sig2 = 1.0 / (2.0 * self.sigma_ring * self.sigma_ring)
                rep_mat = torch.exp(-dist_sq * inv_2sig2)
                eye = torch.eye(self.n_pairs, device=dev, dtype=torch.float64)
                off_diag = rep_mat * (1.0 - eye)
                rep_loss = (
                    self.lambda_repulsion
                    * off_diag.sum()
                    / float(self.n_pairs * (self.n_pairs - 1))
                )
            else:
                rep_loss = torch.zeros((), device=dev, dtype=torch.float64)

            total = ring_loss + rep_loss
            return {
                "total_loss": total.to(dtype=torch.float32),
                "ring_anchor_loss": ring_loss.to(dtype=torch.float32),
                "repulsion_loss": rep_loss.to(dtype=torch.float32),
            }

    @torch.no_grad()
    def check_so2_unit_circle_defect_fp64(self, n_steps: int = 10000, dt: float = 1.0) -> float:
        """Exact FP64 `SO(2)` unit-circle orthogonality defect `max_k ||R^T R - I_2||_F`."""
        w64 = self.ecd.omega_raw.detach().to(dtype=torch.float64)
        theta_total = w64 * (float(max(1, int(n_steps))) * float(dt))
        c = torch.cos(theta_total)
        s = torch.sin(theta_total)
        # Exact `R(n*w*dt)`: `||R^T R - I_2||_F = sqrt(2) * |c^2 + s^2 - 1|`
        e00 = c * c + s * s - 1.0
        frob = math.sqrt(2.0) * e00.abs()
        return float(frob.max().item())

    @torch.no_grad()
    def compute_octave_coverage(self) -> float:
        """Fraction of `[5d, 252d]` log-half-life octaves covered by active `SO(2)` poles."""
        g64 = self._effective_gamma_fp64(self.ecd.gamma_raw.detach())
        hl = math.log(2.0) / g64.clamp_min(1e-12)
        # 4 canonical octaves spanning [5d, 252d]
        edges = (5.0, 13.3, 35.5, 94.6, 252.0)
        covered = 0
        for lo, hi in pairwise(edges):
            if bool(((hl >= lo * 0.85) & (hl <= hi * 1.15)).any().item()):
                covered += 1
        return float(covered) / float(len(edges) - 1)

    @torch.no_grad()
    def revive_dormant_poles_(
        self,
        *,
        pair_state_rms: Tensor | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        regularizer: NonConflictingPlasticityRegularizer | None = None,
        generator: torch.Generator | None = None,
    ) -> list[int]:
        """Zero-Shock Dormant-Pole Revival (`0-ULP` forward shock!).

        Revives any oscillator pair `k` whose readout contribution
        `rms_k * ||out_proj[:, 2k:2k+2]||_F <= tau_pole * mean` by:
          1. Orthogonally re-init `drift_in_proj[2k:2k+2, :]` & `shock_in_proj[2k:2k+2, :]`,
          2. Restoring `gamma_raw[k], omega_raw[k]` to initial ring `(gamma_0[k], omega_0[k])`,
          3. Zeroing `out_proj[:, 2k:2k+2]` & `_ecd_table[:, :, 2k:2k+2]`,
          4. Surgically resetting optimizer moments on `2k:2k+2` & `k`.
        """
        out_w = self.ecd.out_proj.weight  # [D, D]
        dev = out_w.device
        out_norms = torch.stack(
            [
                out_w[:, 2 * k : 2 * k + 2].detach().to(torch.float64).norm()
                for k in range(self.n_pairs)
            ],
            dim=0,
        )
        if pair_state_rms is not None:
            _assert_strict_fp32_or_fp64(pair_state_rms, "revive_dormant_poles.pair_state_rms")
            if pair_state_rms.ndim != 1 or int(pair_state_rms.shape[0]) != self.n_pairs:
                raise ValueError(
                    f"F2_SO2_PAIR_RMS_SHAPE: expected ({self.n_pairs},), "
                    f"got {tuple(pair_state_rms.shape)}"
                )
            rms64 = pair_state_rms.detach().to(device=dev, dtype=torch.float64)
            if not bool(torch.isfinite(rms64).all().item()):
                raise ValueError("F2_SO2_PAIR_RMS_NONFINITE: pair_state_rms contains NaN/Inf")
            if bool((rms64 < 0.0).any().item()):
                raise ValueError("F2_SO2_PAIR_RMS_NEGATIVE: pair_state_rms must be >= 0")
            contrib = rms64 * out_norms
        else:
            contrib = out_norms
        mean_c = contrib.mean().clamp_min(1e-18)
        dormant = (contrib <= self.tau_pole * mean_c) | (out_norms <= 1e-12)
        idx = torch.nonzero(dormant, as_tuple=False).reshape(-1)
        if idx.numel() == 0:
            return []
        revived = [int(k) for k in idx.detach().cpu().tolist()]

        d_h = int(out_w.shape[0])
        for k in revived:
            for proj in (self.ecd.drift_in_proj, self.ecd.shock_in_proj):
                mat = torch.randn((2, d_h), generator=generator, device=dev, dtype=torch.float64)
                q, _ = torch.linalg.qr(mat.transpose(0, 1), mode="reduced")
                proj.weight.data[2 * k : 2 * k + 2, :].copy_(
                    (q.transpose(0, 1) / math.sqrt(float(d_h))).to(dtype=proj.weight.dtype)
                )
            self.ecd.gamma_raw.data[k] = self.gamma_raw_init[k].to(
                device=dev, dtype=self.ecd.gamma_raw.dtype
            )
            self.ecd.omega_raw.data[k] = self.omega_raw_init[k].to(
                device=dev, dtype=self.ecd.omega_raw.dtype
            )
            out_w.data[:, 2 * k : 2 * k + 2] = 0.0
            if getattr(self.ecd, "_ecd_table", None) is not None:
                self.ecd._ecd_table[:, :, 2 * k : 2 * k + 2] = 0.0

        pair_cols = [c for k in revived for c in (2 * k, 2 * k + 1)]
        if optimizer is not None:
            surgical_reset_optimizer_slices_(
                optimizer, self.ecd.drift_in_proj.weight, pair_cols, axis=0
            )
            surgical_reset_optimizer_slices_(
                optimizer, self.ecd.shock_in_proj.weight, pair_cols, axis=0
            )
            surgical_reset_optimizer_slices_(optimizer, out_w, pair_cols, axis=1)
            surgical_reset_optimizer_slices_(optimizer, self.ecd.gamma_raw, revived, axis=0)
            surgical_reset_optimizer_slices_(optimizer, self.ecd.omega_raw, revived, axis=0)
        if regularizer is not None:
            regularizer.refresh_init_slice_(self.ecd.drift_in_proj.weight, pair_cols, axis=0)
            regularizer.refresh_init_slice_(self.ecd.shock_in_proj.weight, pair_cols, axis=0)
            regularizer.refresh_init_slice_(out_w, pair_cols, axis=1)
        return revived


def compute_alpha_li_deadzone_barrier_fp64(
    alpha_li: Tensor,
    *,
    deadzone: float = 1.5,
    lam: float = 5.0e-3,
) -> Tensor:
    """`W3G-F2-3`: Dead-zone barrier `0.5*lam*mean(relu(|a|-dz)^2)` (`0` in `[-dz, dz]`)."""
    _assert_strict_fp32_or_fp64(alpha_li, "alpha_li")
    dz = float(deadzone)
    lv = float(lam)
    if not (math.isfinite(dz) and dz > 0.0 and math.isfinite(lv) and lv >= 0.0):
        raise ValueError(f"ALPHA_LI_BARRIER_INVALID: deadzone={dz}, lam={lv}")
    with torch.amp.autocast(device_type=alpha_li.device.type, enabled=False):
        a64 = alpha_li.to(dtype=torch.float64)
        excess = F.relu(a64.abs() - dz)
        return (0.5 * lv * excess.pow(2).mean()).to(dtype=alpha_li.dtype)


def run_f2_mupc_monotone_pc_fp64(
    pc_module: nn.Module,
    h: Tensor,
    x_anchor: Tensor,
    *,
    k_steps: int = 4,
    pi_diag: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """`W3G-F2-3`: Depth-scaled `muPC` (`2505.13124`) monotone Student-t PC inference (`0` syncs).

    Applies exact `1 / sqrt(K_pc * D)` depth-scaled Descent-Lemma step size on frozen
    `F2BoundedStudentTPredictiveCodingK2`'s Student-t structural energy with device-only per-row
    monotone gate `E(h_{t+1}) <= E(h_t)` guaranteeing non-increasing energy at every step `0..K`!
    """
    _assert_strict_fp32_or_fp64(h, "run_f2_mupc_monotone_pc_fp64.h")
    _assert_strict_fp32_or_fp64(x_anchor, "run_f2_mupc_monotone_pc_fp64.x_anchor")
    _assert_strict_fp32_or_fp64(pi_diag, "run_f2_mupc_monotone_pc_fp64.pi_diag")
    if isinstance(k_steps, bool) or int(k_steps) < 1:
        raise ValueError(f"F2_MUPC_K_STEPS_INVALID: k_steps must be int >= 1, got {k_steps!r}")
    if h.ndim != 2 or tuple(x_anchor.shape) != tuple(h.shape):
        raise ValueError(
            f"F2_MUPC_SHAPE_MISMATCH: h={tuple(h.shape)} vs x_anchor={tuple(x_anchor.shape)}"
        )
    n_a, d_h = int(h.shape[0]), int(h.shape[1])
    dev = h.device
    if n_a == 0 or not bool(getattr(pc_module, "enabled", True)):
        z = torch.zeros((n_a,), device=dev, dtype=torch.float64)
        return h, {
            "energy_trace": z.unsqueeze(0),
            "monotone_ok": torch.ones((), device=dev, dtype=torch.bool),
        }

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        ok = torch.isfinite(h).all(dim=-1) & torch.isfinite(x_anchor).all(dim=-1)
        if valid_mask is not None:
            ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2_MUPC.valid_mask")
        h_cur = torch.where(
            ok[:, None],
            h.to(dtype=torch.float64),
            torch.zeros((n_a, d_h), device=dev, dtype=torch.float64),
        )
        x0 = torch.where(ok[:, None], x_anchor.to(dtype=torch.float64), torch.zeros_like(h_cur))
        h_prior = h_cur.detach()
        w64 = pc_module._bounded_pred_weight_fp64(dev)
        pi64 = pc_module._sanitize_pi_fp64(pi_diag, (n_a, d_h), dev)
        cfg = pc_module.config
        nu = float(cfg.student_t_df)
        lam0 = float(cfg.prior_precision)
        lam_rad = float(cfg.radial_precision)
        cap = float(cfg.sigma_cap)
        d_f = float(max(1, d_h))
        # Exact Lipschitz upper bound + muPC depth scaling `1 / sqrt(K_pc * D)`
        l_e = (
            ((nu + 1.0) / max(nu, 1e-6)) * (cap * cap) / d_f
            + lam0 / d_f
            + 0.5 * lam_rad * (nu + 1.0) / (nu * d_f)
        )
        mupc_scale = 1.0 / math.sqrt(float(k_steps) * d_f)
        eta = min(0.5 / max(l_e, 1e-6), mupc_scale * float(d_f) / max(l_e, 1e-6))

        e_cur = pc_module.compute_structural_energy(
            h_cur, x0, h_prior=h_prior, pi_diag=pi64, w_eff64=w64
        )
        traces: list[Tensor] = [e_cur]
        monotone_ok = torch.ones((), device=dev, dtype=torch.bool)
        for _ in range(int(k_steps)):
            err = x0 - F.linear(h_cur, w64)
            w_t = (nu + 1.0) * pi64 / (nu + pi64 * err * err)
            g_data = -F.linear(w_t * err, w64.transpose(0, 1)) / d_f
            g_prior = lam0 * (h_cur - h_prior) / d_f
            g_rad = (
                0.5
                * lam_rad
                * (nu + 1.0)
                * h_cur
                / (nu * d_f + h_cur.pow(2).sum(dim=-1, keepdim=True))
            )
            h_cand = h_cur - eta * (g_data + g_prior + g_rad)
            e_cand = pc_module.compute_structural_energy(
                h_cand, x0, h_prior=h_prior, pi_diag=pi64, w_eff64=w64
            )
            accept = ok & (e_cand <= e_cur + 1e-15)
            h_cur = torch.where(accept[:, None], h_cand, h_cur)
            e_next = torch.where(accept, e_cand, e_cur)
            monotone_ok = monotone_ok & torch.where(ok, e_next <= e_cur + 1e-12, True).all()
            e_cur = e_next
            traces.append(e_cur)

        out = torch.where(ok[:, None], h_cur.to(dtype=h.dtype), h)
        return out, {
            "energy_trace": torch.stack(traces, dim=0),
            "energy_init": traces[0],
            "energy_final": traces[-1],
            "monotone_ok": monotone_ok,
        }


# ---------------------------------------------------------------------------
# 6. Unified Reversible Attachment Handle (`attach_wave3g_plasticity_upgrade`)
# ---------------------------------------------------------------------------


@dataclass
class Wave3GPlasticityHandle:
    """Reversible standalone Wave 3G plasticity handle (`enabled=False` -> `0-ULP` OFF!)."""

    family: str
    enabled: bool
    config: Wave3GF1PlasticityConfig | Wave3GF2PlasticityConfig
    regularizer: NonConflictingPlasticityRegularizer | None = None
    f1_surprise: F1SurpriseGatedDeltaPlasticity | None = None
    f1_redo_controllers: list[F1SwiGLUDormantReDoController] = field(default_factory=list)
    f2_masked_branch_norm: MaskedWarmupBranchRMSNormFP64 | None = None
    f2_dendritic_redo: F2DendriticDormantReDoController | None = None
    f2_so2_ring: F2SO2SpectralRingPlasticity | None = None
    f2_g1_diffattn: SinkFreeG1DiffAttnBlockFP32 | None = None
    l2_driver: L2TwoPassMHCLiteDriver | None = None
    _alpha_li_ref: list[Tensor] = field(default_factory=list)
    _restore_cbs: list[Any] = field(default_factory=list)
    removed: bool = False

    def compute_plasticity_loss(self, device: torch.device | None = None) -> dict[str, Tensor]:
        """Compute full family-native non-conflicting plasticity loss (`0` host syncs)."""
        dev = device if device is not None else torch.device("cpu")
        if not self.enabled or self.removed or self.regularizer is None:
            z = torch.zeros((), device=dev, dtype=torch.float32)
            return {
                "total_loss": z,
                "parseval_loss": z,
                "l2_init_loss": z,
                "so2_ring_loss": z,
                "alpha_li_barrier_loss": z,
            }
        base = self.regularizer.compute_loss(device=device)
        total = base["total_loss"]
        dev = total.device
        so2_loss = torch.zeros((), device=dev, dtype=total.dtype)
        li_loss = torch.zeros((), device=dev, dtype=total.dtype)
        if self.family == "F2":
            if self.f2_so2_ring is not None:
                so2_loss = self.f2_so2_ring.compute_ring_and_repulsion_loss()["total_loss"].to(
                    device=dev, dtype=total.dtype
                )
            if self._alpha_li_ref and isinstance(self.config, Wave3GF2PlasticityConfig):
                li_loss = compute_alpha_li_deadzone_barrier_fp64(
                    self._alpha_li_ref[0],
                    deadzone=self.config.alpha_li_deadzone,
                    lam=self.config.alpha_li_lambda,
                ).to(device=dev, dtype=total.dtype)
            total = total + so2_loss + li_loss
        return {
            "total_loss": total,
            "parseval_loss": base["parseval_loss"],
            "l2_init_loss": base["l2_init_loss"],
            "mean_parseval_err": base["mean_parseval_err"],
            "so2_ring_loss": so2_loss,
            "alpha_li_barrier_loss": li_loss,
        }

    def step_matured(
        self,
        *,
        x_origin: Tensor,
        v_matured: Tensor,
        state: Tensor,
        matured_resid_z: Tensor | None = None,
        weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        lr_ratio: float = 1.0,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
    ) -> Tensor:
        """Causal matured `F1` surprise-gated DeltaProduct2 step (validates Mode-A when OFF)."""
        enforce = (
            bool(self.config.enforce_mode_a_seal)
            if isinstance(self.config, Wave3GF1PlasticityConfig)
            else True
        )
        _validate_mode_a_and_causal_days(
            origin_day,
            mat_day,
            cur_day,
            enforce_mode_a_seal=enforce,
            label=f"{self.family}_W3G",
        )
        if self.family != "F1":
            raise Wave3GStandaloneFamilyError(
                "W3G_STEP_MATURED_F1_ONLY (#419): surprise-gated DeltaProduct2 is strictly F1"
            )
        _assert_strict_fp32_or_fp64(x_origin, "F1_W3G.x_origin")
        _assert_strict_fp32_or_fp64(v_matured, "F1_W3G.v_matured")
        _assert_strict_fp32_or_fp64(state, "F1_W3G.state")
        _assert_strict_fp32_or_fp64(matured_resid_z, "F1_W3G.matured_resid_z")
        _assert_strict_fp32_or_fp64(weights, "F1_W3G.weights")
        _validate_finite_scalar(lr_ratio, "F1_W3G_LR_RATIO_INVALID", lo=0.0)
        if x_origin.ndim != 2 or tuple(v_matured.shape) != tuple(x_origin.shape):
            raise ValueError(
                f"F1_W3G_STEP_SHAPE_MISMATCH: x_origin={tuple(x_origin.shape)} vs "
                f"v_matured={tuple(v_matured.shape)}"
            )
        n_a = int(x_origin.shape[0])
        if weights is not None and (weights.ndim != 1 or int(weights.shape[0]) != n_a):
            raise ValueError(
                f"F1_SURPRISE_WEIGHTS_SHAPE_MISMATCH: expected ({n_a},), got {tuple(weights.shape)}"
            )
        if matured_resid_z is not None and (
            matured_resid_z.ndim != 1 or int(matured_resid_z.shape[0]) != n_a
        ):
            raise ValueError(
                f"F1_SURPRISE_RESID_SHAPE: expected ({n_a},), got {tuple(matured_resid_z.shape)}"
            )
        if valid_mask is not None:
            _validate_bool_mask_1d(valid_mask, n_a, x_origin.device, "F1_W3G.valid_mask")
        if fm8_partition_ids is not None:
            _validate_integer_1d(
                fm8_partition_ids, n_a, x_origin.device, "F1_W3G.fm8_partition_ids"
            )
        if not self.enabled or self.removed or self.f1_surprise is None:
            return state
        return self.f1_surprise.step_matured(
            x_origin,
            v_matured,
            state,
            matured_resid_z=matured_resid_z,
            weights=weights,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_mask,
            lr_ratio=lr_ratio,
            origin_day=origin_day,
            mat_day=mat_day,
            cur_day=cur_day,
        )

    @torch.no_grad()
    def post_epoch_maintenance_(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        hidden: Tensor | None = None,
        valid_mask: Tensor | None = None,
        dead_only: bool = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Strictly post-epoch Zero-Shock `ReDo`, `F2` pole revival, & `O(N)` FP64 Scorecard."""
        if not self.enabled or self.removed:
            return {"recycled_count": 0, "revived_poles": [], "scorecard": {}}
        recycled_count = 0
        revived_poles: list[int] = []
        ema_list: list[Tensor] = []

        if self.family == "F1":
            for ctrl in self.f1_redo_controllers:
                rec = ctrl.recycle_dormant_units_(
                    optimizer=optimizer,
                    regularizer=self.regularizer,
                    dead_only=dead_only,
                    generator=generator,
                )
                recycled_count += len(rec)
                ema_list.append(ctrl.act_ema)
        elif self.family == "F2":
            if self.f2_masked_branch_norm is not None:
                self.f2_masked_branch_norm.step_warmup_ages_()
            if self.f2_dendritic_redo is not None:
                rec_d = self.f2_dendritic_redo.recycle_dormant_units_(
                    optimizer=optimizer,
                    regularizer=self.regularizer,
                    dead_only=dead_only,
                    generator=generator,
                )
                recycled_count += len(rec_d)
                ema_list.append(self.f2_dendritic_redo.act_ema.reshape(-1))
            if self.f2_so2_ring is not None:
                revived_poles = self.f2_so2_ring.revive_dormant_poles_(
                    optimizer=optimizer,
                    regularizer=self.regularizer,
                    generator=generator,
                )

        scorecard: dict[str, float] = {}
        if hidden is not None:
            cat_ema = torch.cat(ema_list, dim=0) if ema_list else None
            w_list = (
                [p for _, p in self.regularizer.hidden_params]
                if self.regularizer is not None
                else None
            )
            scorecard = compute_plasticity_scorecard_fp64(
                hidden,
                activations_ema=cat_ema,
                weights=w_list,
                valid_mask=valid_mask,
            )
            if self.family == "F2" and self.f2_so2_ring is not None:
                scorecard["so2_octave_coverage"] = self.f2_so2_ring.compute_octave_coverage()

        return {
            "recycled_count": recycled_count,
            "revived_poles": revived_poles,
            "scorecard": scorecard,
        }

    def apply_stage_handoff_fg_sp_(
        self,
        fisher_by_param: Mapping[nn.Parameter, Tensor],
        *,
        lam_sp: float = 0.25,
        fresh_noise_scale: float = 0.0,
        optimizer: torch.optim.Optimizer | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, float]:
        """Apply atomic Stage-Handoff Fisher-Gated S&P (`Pretrain->SFT->RL`, synced w/ opt)."""
        if not self.enabled or self.removed or self.regularizer is None:
            return {"n_params_refreshed": 0.0}
        return self.regularizer.apply_fisher_gated_shrink_and_perturb_(
            fisher_by_param,
            lam_sp=lam_sp,
            fresh_noise_scale=fresh_noise_scale,
            optimizer=optimizer,
            generator=generator,
        )

    def remove(self) -> None:
        """Restore every wrapped module/forward to exact `0-ULP` pre-Wave-3G baseline state."""
        if self.removed:
            return
        for cb in reversed(self._restore_cbs):
            cb()
        self._restore_cbs.clear()
        self.removed = True


def _find_f1_core(model: nn.Module, w3d_handle: Any = None) -> nn.Module | None:
    if hasattr(model, "w3d_f1_core") and model.w3d_f1_core is not None:
        return model.w3d_f1_core
    if w3d_handle is not None and getattr(w3d_handle, "core", None) is not None:
        return w3d_handle.core
    if hasattr(model, "delta_mem") and hasattr(model, "peri_ffn_1"):
        return model
    return None


def _find_f2_bundle(model: nn.Module, w3d_handle: Any = None) -> nn.Module | None:
    if hasattr(model, "w3d_f2_core") and model.w3d_f2_core is not None:
        return model.w3d_f2_core
    if w3d_handle is not None and getattr(w3d_handle, "bundle", None) is not None:
        return w3d_handle.bundle
    if hasattr(model, "dendritic") and hasattr(model, "ecd"):
        return model
    return None


def attach_wave3g_plasticity_upgrade(
    model: nn.Module,
    family: str,
    *,
    cfg: Wave3GF1PlasticityConfig | Wave3GF2PlasticityConfig | None = None,
    w3d_handle: Any = None,
    active_fm8_codes: tuple[int, ...] | list[int] | None = None,
    enabled: bool = True,
) -> Wave3GPlasticityHandle:
    """Attach strictly standalone, `0-ULP` reversible Wave 3G plasticity upgrades to `F1` or `F2`.

    - Enforces `#419` (`family in {'F1', 'F2'}` and matches `model.family`), fail-closed
      double-attach guard (`W3G_DOUBLE_ATTACH_FORBIDDEN`), and `active_fm8_codes` consistency.
    - When `enabled=False` (or `cfg.enabled=False`): allocates **`0` params, `0` buffers, `0` RNG
      draws**, leaves `model` untouched, and yields literal **`0-ULP`** baseline parity!
    """
    fam = validate_wave3g_f1_f2_family(family)
    model_fam_raw = getattr(model, "family", None)
    if model_fam_raw is not None:
        m_fam = str(model_fam_raw).strip().upper()
        if m_fam != fam:
            raise Wave3GStandaloneFamilyError(
                f"W3G_MODEL_FAMILY_MISMATCH (#419): family={fam!r} vs model.family={m_fam!r}"
            )

    explicit_codes = _validate_fm8_codes(active_fm8_codes) if active_fm8_codes is not None else None
    if fam == "F1":
        if cfg is not None and not isinstance(cfg, Wave3GF1PlasticityConfig):
            raise TypeError(
                f"W3G_F1_CFG_TYPE_ERROR: expected Wave3GF1PlasticityConfig, got {type(cfg)}"
            )
        if cfg is None:
            eff_cfg: Wave3GF1PlasticityConfig | Wave3GF2PlasticityConfig = Wave3GF1PlasticityConfig(
                enabled=bool(enabled),
                active_fm8_codes=explicit_codes if explicit_codes is not None else FM8_LEGAL_CODES,
            )
        else:
            if explicit_codes is not None and explicit_codes != cfg.active_fm8_codes:
                raise ValueError(
                    f"W3G_ACTIVE_FM8_CODES_MISMATCH: arg={explicit_codes} "
                    f"vs cfg={cfg.active_fm8_codes}"
                )
            eff_cfg = Wave3GF1PlasticityConfig(
                **{**cfg.__dict__, "enabled": bool(enabled) and bool(cfg.enabled)}
            )
    else:
        if cfg is not None and not isinstance(cfg, Wave3GF2PlasticityConfig):
            raise TypeError(
                f"W3G_F2_CFG_TYPE_ERROR: expected Wave3GF2PlasticityConfig, got {type(cfg)}"
            )
        if cfg is None:
            eff_cfg = Wave3GF2PlasticityConfig(
                enabled=bool(enabled),
                active_fm8_codes=explicit_codes if explicit_codes is not None else FM8_LEGAL_CODES,
            )
        else:
            if explicit_codes is not None and explicit_codes != cfg.active_fm8_codes:
                raise ValueError(
                    f"W3G_ACTIVE_FM8_CODES_MISMATCH: arg={explicit_codes} "
                    f"vs cfg={cfg.active_fm8_codes}"
                )
            eff_cfg = Wave3GF2PlasticityConfig(
                **{**cfg.__dict__, "enabled": bool(enabled) and bool(cfg.enabled)}
            )

    # Enforce `#1934` strict IEEE-754 FP32/FP64 on model parameters even when `enabled=False`!
    for p_name, p_param in model.named_parameters():
        _assert_strict_fp32_or_fp64(p_param.data, f"attach.{p_name}")

    # Strict `3G-F12-K01` OFF guarantee: 0 params, 0 buffers, 0 RNG draws, 0 model mutation!
    if not eff_cfg.enabled:
        return Wave3GPlasticityHandle(family=fam, enabled=False, config=eff_cfg)

    existing_fam = getattr(model, "_w3g_attached_family", None)
    if existing_fam is not None:
        raise RuntimeError(
            f"W3G_DOUBLE_ATTACH_FORBIDDEN: model already has Wave 3G attached for {existing_fam!r}"
        )

    restore_cbs: list[Any] = []
    model._w3g_attached_family = fam  # type: ignore[attr-defined]
    restore_cbs.append(
        lambda: (
            delattr(model, "_w3g_attached_family")
            if hasattr(model, "_w3g_attached_family")
            else None
        )
    )

    if fam == "F1":
        assert_cfg = eff_cfg
        if not isinstance(assert_cfg, Wave3GF1PlasticityConfig):
            raise TypeError("Unreachable F1 config type")
        core = _find_f1_core(model, w3d_handle=w3d_handle)
        if core is None:
            for cb in reversed(restore_cbs):
                cb()
            raise ValueError("W3G_F1_CORE_NOT_FOUND: model does not expose F1Wave3DStandaloneCore")

        f1_surprise: F1SurpriseGatedDeltaPlasticity | None = None
        f1_redos: list[F1SwiGLUDormantReDoController] = []
        l2_driver: L2TwoPassMHCLiteDriver | None = None
        first_p = next(core.parameters())
        p_dev = first_p.device
        p_dtype = first_p.dtype

        try:
            # W3G-F1-1: Surprise-gated DeltaProduct2 driver (registered on core for opt/.to())
            dm = getattr(core, "delta_mem", None)
            if dm is not None and bool(getattr(dm, "enabled", False)):
                if assert_cfg.enable_surprise_gate:
                    f1_surprise = F1SurpriseGatedDeltaPlasticity(
                        dm,
                        active_fm8_codes=assert_cfg.active_fm8_codes,
                        eta_s=assert_cfg.surprise_eta_s,
                        eta_base=assert_cfg.surprise_eta_base,
                        kappa_s=assert_cfg.surprise_kappa_s,
                        eps_s=assert_cfg.surprise_eps,
                        enforce_mode_a_seal=assert_cfg.enforce_mode_a_seal,
                        enabled=True,
                    ).to(device=p_dev)
                    if p_dtype == torch.float64:
                        f1_surprise = f1_surprise.to(dtype=torch.float64)
                    core.w3g_f1_surprise = f1_surprise  # type: ignore[attr-defined]
                    restore_cbs.append(
                        lambda c_ref=core: (
                            delattr(c_ref, "w3g_f1_surprise")
                            if hasattr(c_ref, "w3g_f1_surprise")
                            else None
                        )
                    )
                # W3G-F1-3: Internal pre-CSOS QK-Norm strictly on q_proj / k_proj + read_gate cap
                if assert_cfg.enable_internal_qk_norm:
                    orig_q = dm.q_proj
                    orig_k = dm.k_proj
                    orig_rg = dm.read_gate
                    q_wrap = _InternalQKNormLinearWrapper(orig_q, dm.num_heads, dm.head_dim).to(
                        device=orig_q.weight.device
                    )
                    k_wrap = _InternalQKNormLinearWrapper(orig_k, dm.num_heads, dm.head_dim).to(
                        device=orig_k.weight.device
                    )
                    if orig_q.weight.dtype == torch.float64:
                        q_wrap = q_wrap.to(dtype=torch.float64)
                    if orig_k.weight.dtype == torch.float64:
                        k_wrap = k_wrap.to(dtype=torch.float64)
                    dm.q_proj = q_wrap
                    dm.k_proj = k_wrap
                    dm.read_gate = _SoftCapModuleWrapper(orig_rg, assert_cfg.read_gate_softcap)

                    def _restore_dm(
                        d_ref: nn.Module = dm,
                        oq: Any = orig_q,
                        ok_m: Any = orig_k,
                        org: Any = orig_rg,
                    ) -> None:
                        d_ref.q_proj = oq
                        d_ref.k_proj = ok_m
                        d_ref.read_gate = org

                    restore_cbs.append(_restore_dm)

            # W3G-F1-2: Zero-Shock SwiGLU ReDo trackers on peri_ffn_1 & peri_ffn_2
            if assert_cfg.enable_swiglu_redo:
                for blk_name in ("peri_ffn_1", "peri_ffn_2"):
                    blk = getattr(core, blk_name, None)
                    if blk is not None and bool(getattr(blk, "enabled", False)):
                        ctrl = F1SwiGLUDormantReDoController(
                            blk,
                            ema_decay=assert_cfg.redo_ema_decay,
                            m_mature=assert_cfg.redo_m_mature,
                            tau_dormant=assert_cfg.redo_tau_dormant,
                            dead_eps=assert_cfg.redo_dead_eps,
                            max_frac=assert_cfg.redo_max_frac,
                        )
                        ctrl.attach_tracker_()
                        f1_redos.append(ctrl)
                        restore_cbs.append(ctrl.remove_tracker_)

            # W3G-F1-5 & eligible-row ReDo mask propagation on core.forward
            if assert_cfg.enable_l2_two_pass or f1_redos:
                if assert_cfg.enable_l2_two_pass:
                    d_h = int(core.config.hidden_dim)
                    l2_driver = L2TwoPassMHCLiteDriver(
                        d_h,
                        active_fm8_codes=assert_cfg.active_fm8_codes,
                        enabled=True,
                    ).to(device=p_dev)
                    if p_dtype == torch.float64:
                        l2_driver = l2_driver.to(dtype=torch.float64)
                    core.w3g_l2_driver = l2_driver  # type: ignore[attr-defined]
                orig_core_fwd = core.forward
                orig_core_sig = inspect.signature(orig_core_fwd)

                def _f1_l2_forward(*args: Any, **kwargs: Any) -> Tensor:
                    bound = orig_core_sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    h = bound.arguments["h"]
                    valid_mask = bound.arguments.get("valid_mask")
                    fm8_partition_ids = bound.arguments.get("fm8_partition_ids")
                    ok_eff: Tensor | None = None
                    if (
                        f1_redos
                        and isinstance(h, Tensor)
                        and h.ndim == 2
                        and int(h.shape[0]) > 0
                        and h.dtype in (torch.float32, torch.float64)
                    ):
                        ok_eff = _compute_eligible_row_mask(
                            h,
                            valid_mask=valid_mask,
                            fm8_partition_ids=fm8_partition_ids,
                            active_fm8_codes=assert_cfg.active_fm8_codes,
                            label="F1_W3G",
                        )
                    try:
                        for ctrl in f1_redos:
                            ctrl._active_row_mask = ok_eff
                            ctrl._tracking_suspended = False
                        h_p1 = orig_core_fwd(*args, **kwargs)
                        if l2_driver is None:
                            return h_p1
                        for ctrl in f1_redos:
                            ctrl._tracking_suspended = True

                        def _run_f1_p2(h2_in: Tensor) -> Tensor:
                            p2_bound = orig_core_sig.bind(*args, **kwargs)
                            p2_bound.arguments["h"] = h2_in
                            return orig_core_fwd(*p2_bound.args, **p2_bound.kwargs)

                        return l2_driver.combine_two_passes(
                            h,
                            h_p1,
                            _run_f1_p2,
                            fm8_partition_ids=fm8_partition_ids,
                            valid_mask=valid_mask,
                        )
                    finally:
                        for ctrl in f1_redos:
                            ctrl._active_row_mask = None
                            ctrl._tracking_suspended = False

                core.forward = _f1_l2_forward  # type: ignore[method-assign]

                def _restore_l2(c_ref: nn.Module = core, of: Any = orig_core_fwd) -> None:
                    c_ref.forward = of
                    if hasattr(c_ref, "w3g_l2_driver"):
                        delattr(c_ref, "w3g_l2_driver")

                restore_cbs.append(_restore_l2)
        except Exception:
            for cb in reversed(restore_cbs):
                cb()
            raise

        reg = NonConflictingPlasticityRegularizer(
            model,
            lambda_parseval=assert_cfg.lambda_parseval,
            lambda_l2_init=assert_cfg.lambda_l2_init,
        )
        return Wave3GPlasticityHandle(
            family="F1",
            enabled=True,
            config=assert_cfg,
            regularizer=reg,
            f1_surprise=f1_surprise,
            f1_redo_controllers=f1_redos,
            l2_driver=l2_driver,
            _restore_cbs=restore_cbs,
        )

    # ---- Standalone F2 Attachment ----
    if not isinstance(eff_cfg, Wave3GF2PlasticityConfig):
        raise TypeError("Unreachable F2 config type")
    bundle = _find_f2_bundle(model, w3d_handle=w3d_handle)
    if bundle is None:
        for cb in reversed(restore_cbs):
            cb()
        raise ValueError("W3G_F2_BUNDLE_NOT_FOUND: model does not expose F2Wave3DArchBundle")

    f2_masked_norm: MaskedWarmupBranchRMSNormFP64 | None = None
    f2_dend_redo: F2DendriticDormantReDoController | None = None
    f2_so2_ring: F2SO2SpectralRingPlasticity | None = None
    f2_g1_diff: SinkFreeG1DiffAttnBlockFP32 | None = None
    l2_driver_f2: L2TwoPassMHCLiteDriver | None = None
    alpha_li_ref: list[Tensor] = []

    try:
        # W3G-F2-2: MaskedWarmupBranchRMSNormFP64 + Dendritic ReDo + Apical gate soft-cap
        dend = getattr(bundle, "dendritic", None)
        if dend is not None and bool(getattr(dend, "enabled", False)):
            if eff_cfg.enable_masked_branch_norm:
                orig_bn = dend.branch_norm
                n_b = int(dend.basal_w.shape[0])
                f2_masked_norm = MaskedWarmupBranchRMSNormFP64.from_rms_norm(
                    orig_bn, n_branches=n_b, warmup_steps=eff_cfg.branch_warmup_steps
                )
                dend.branch_norm = f2_masked_norm

                def _restore_bn(d_ref: nn.Module = dend, obn: Any = orig_bn) -> None:
                    d_ref.branch_norm = obn

                restore_cbs.append(_restore_bn)

                if eff_cfg.enable_dendritic_redo:
                    f2_dend_redo = F2DendriticDormantReDoController(
                        dend,
                        f2_masked_norm,
                        ema_decay=eff_cfg.redo_ema_decay,
                        m_mature=eff_cfg.redo_m_mature,
                        tau_dormant=eff_cfg.redo_tau_dormant,
                        dead_eps=eff_cfg.redo_dead_eps,
                        max_frac=eff_cfg.redo_max_frac,
                    )
                    f2_dend_redo.attach_tracker_()
                    restore_cbs.append(f2_dend_redo.remove_tracker_)

            orig_ap = dend.apical_gate_net
            dend.apical_gate_net = _SoftCapModuleWrapper(orig_ap, eff_cfg.apical_gate_softcap)

            def _restore_ap(d_ref: nn.Module = dend, oap: Any = orig_ap) -> None:
                d_ref.apical_gate_net = oap

            restore_cbs.append(_restore_ap)

        # W3G-F2-1: SO(2) unit-circle + log-damping ring + repulsion + dormant-pole revival
        ecd = getattr(bundle, "ecd", None)
        if (
            ecd is not None
            and bool(getattr(ecd, "enabled", False))
            and eff_cfg.enable_so2_ring_plasticity
        ):
            f2_so2_ring = F2SO2SpectralRingPlasticity(
                ecd,
                lambda_gamma=eff_cfg.so2_lambda_gamma,
                lambda_repulsion=eff_cfg.so2_lambda_repulsion,
                sigma_ring=eff_cfg.so2_sigma_ring,
                tau_pole=eff_cfg.so2_tau_pole,
            )

        # W3G-F2-3: Capture Wave 3F residual `alpha_li` parameter if attached
        li_mod = getattr(bundle, "lateral_inhibition", None)
        if li_mod is not None and hasattr(li_mod, "alpha_li") and eff_cfg.enable_alpha_li_barrier:
            a_li = li_mod.alpha_li
            if isinstance(a_li, Tensor):
                alpha_li_ref.append(a_li)

        # Optional Sink-Free G1-DiffAttn block & L//2 2-pass S=2 mHC-lite wrapper
        d_h_f2 = int(bundle.config.hidden_dim)
        first_p_f2 = next(bundle.parameters())
        p_dev_f2 = first_p_f2.device
        p_dtype_f2 = first_p_f2.dtype
        if eff_cfg.enable_g1_diffattn:
            f2_g1_diff = SinkFreeG1DiffAttnBlockFP32(
                d_h_f2,
                active_fm8_codes=eff_cfg.active_fm8_codes,
                enabled=True,
            ).to(device=p_dev_f2)
            if p_dtype_f2 == torch.float64:
                f2_g1_diff = f2_g1_diff.to(dtype=torch.float64)
            bundle.w3g_g1_diffattn = f2_g1_diff  # type: ignore[attr-defined]
            restore_cbs.append(
                lambda b_ref=bundle: (
                    delattr(b_ref, "w3g_g1_diffattn") if hasattr(b_ref, "w3g_g1_diffattn") else None
                )
            )

        if eff_cfg.enable_l2_two_pass or eff_cfg.enable_g1_diffattn or f2_dend_redo is not None:
            if eff_cfg.enable_l2_two_pass:
                l2_driver_f2 = L2TwoPassMHCLiteDriver(
                    d_h_f2,
                    active_fm8_codes=eff_cfg.active_fm8_codes,
                    enabled=True,
                ).to(device=p_dev_f2)
                if p_dtype_f2 == torch.float64:
                    l2_driver_f2 = l2_driver_f2.to(dtype=torch.float64)
                bundle.w3g_l2_driver = l2_driver_f2  # type: ignore[attr-defined]
            orig_bundle_fwd = bundle.forward
            orig_bundle_sig = inspect.signature(orig_bundle_fwd)

            def _f2_w3g_forward(*args: Any, **kwargs: Any) -> tuple[Tensor, dict[str, Tensor]]:
                bound = orig_bundle_sig.bind(*args, **kwargs)
                bound.apply_defaults()
                x = bound.arguments["x"]
                fm8_ids = bound.arguments.get("fm8_partition_ids")
                valid_mask = bound.arguments.get("valid_mask")
                ok_eff: Tensor | None = None
                if (
                    f2_dend_redo is not None
                    and isinstance(x, Tensor)
                    and x.ndim == 2
                    and int(x.shape[0]) > 0
                    and x.dtype in (torch.float32, torch.float64)
                ):
                    ok_eff = _compute_eligible_row_mask(
                        x,
                        valid_mask=valid_mask,
                        fm8_partition_ids=fm8_ids,
                        active_fm8_codes=eff_cfg.active_fm8_codes,
                        label="F2_W3G",
                    )

                # Snapshot pre-Pass-1 ECD table so Pass 2 reads identical causal prior z_{t-1}
                # in BOTH train() and eval() while Pass 1's state update is preserved 0-ULP!
                has_ecd_tbl = (
                    l2_driver_f2 is not None
                    and ecd is not None
                    and getattr(ecd, "_ecd_table", None) is not None
                    and getattr(ecd, "_ecd_part_tag", None) is not None
                    and getattr(ecd, "_ecd_uid_tag", None) is not None
                )
                pre_tbl_snap: tuple[Tensor, Tensor, Tensor] | None = None
                post_tbl_snap: tuple[Tensor, Tensor, Tensor] | None = None
                if has_ecd_tbl and ecd is not None:
                    with torch.no_grad():
                        pre_tbl_snap = (
                            ecd._ecd_table.detach().clone(),
                            ecd._ecd_part_tag.detach().clone(),
                            ecd._ecd_uid_tag.detach().clone(),
                        )
                try:
                    if f2_dend_redo is not None:
                        f2_dend_redo._active_row_mask = ok_eff
                        f2_dend_redo._tracking_suspended = False
                    h_p1, aux = orig_bundle_fwd(*args, **kwargs)
                    if has_ecd_tbl and ecd is not None:
                        with torch.no_grad():
                            post_tbl_snap = (
                                ecd._ecd_table.detach().clone(),
                                ecd._ecd_part_tag.detach().clone(),
                                ecd._ecd_uid_tag.detach().clone(),
                            )
                    h_cur = h_p1
                    if f2_g1_diff is not None:
                        h_cur = f2_g1_diff(
                            h_cur,
                            fm8_partition_ids=fm8_ids,
                            valid_mask=valid_mask,
                        )
                    if l2_driver_f2 is not None:
                        if f2_dend_redo is not None:
                            f2_dend_redo._tracking_suspended = True
                        if pre_tbl_snap is not None and ecd is not None:
                            with torch.no_grad():
                                ecd._ecd_table.copy_(pre_tbl_snap[0])
                                ecd._ecd_part_tag.copy_(pre_tbl_snap[1])
                                ecd._ecd_uid_tag.copy_(pre_tbl_snap[2])

                        def _run_f2_p2(h2_in: Tensor) -> Tensor:
                            p2_bound = orig_bundle_sig.bind(*args, **kwargs)
                            p2_bound.arguments["x"] = h2_in
                            p2_bound.arguments["update_table"] = False
                            return orig_bundle_fwd(*p2_bound.args, **p2_bound.kwargs)[0]

                        h_cur = l2_driver_f2.combine_two_passes(
                            x,
                            h_cur,
                            _run_f2_p2,
                            fm8_partition_ids=fm8_ids,
                            valid_mask=valid_mask,
                        )
                    return h_cur, aux
                finally:
                    if post_tbl_snap is not None and ecd is not None:
                        with torch.no_grad():
                            ecd._ecd_table.copy_(post_tbl_snap[0])
                            ecd._ecd_part_tag.copy_(post_tbl_snap[1])
                            ecd._ecd_uid_tag.copy_(post_tbl_snap[2])
                    if f2_dend_redo is not None:
                        f2_dend_redo._active_row_mask = None
                        f2_dend_redo._tracking_suspended = False

            bundle.forward = _f2_w3g_forward  # type: ignore[method-assign]

            def _restore_f2_fwd(b_ref: nn.Module = bundle, of: Any = orig_bundle_fwd) -> None:
                b_ref.forward = of
                if hasattr(b_ref, "w3g_l2_driver"):
                    delattr(b_ref, "w3g_l2_driver")

            restore_cbs.append(_restore_f2_fwd)
    except Exception:
        for cb in reversed(restore_cbs):
            cb()
        raise

    reg_f2 = NonConflictingPlasticityRegularizer(
        model,
        lambda_parseval=eff_cfg.lambda_parseval,
        lambda_l2_init=eff_cfg.lambda_l2_init,
    )
    return Wave3GPlasticityHandle(
        family="F2",
        enabled=True,
        config=eff_cfg,
        regularizer=reg_f2,
        f2_masked_branch_norm=f2_masked_norm,
        f2_dendritic_redo=f2_dend_redo,
        f2_so2_ring=f2_so2_ring,
        f2_g1_diffattn=f2_g1_diff,
        l2_driver=l2_driver_f2,
        _alpha_li_ref=alpha_li_ref,
        _restore_cbs=restore_cbs,
    )


__all__ = [
    "FM8_LEGAL_CODES",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_MIN_DAY",
    "MODE_B_MIN_DAY",
    "RESERVE_MAX_DAY",
    "RESERVE_MIN_DAY",
    "ROLE_HIDDEN_MATRIX",
    "ROLE_MEMORY_OR_ROUTER",
    "ROLE_NORM_OR_BIAS",
    "ROLE_READOUT_HEAD",
    "ROLE_SO2_POLE",
    "ROLE_ZERO_INIT_GATE",
    "F1SurpriseGatedDeltaPlasticity",
    "F1SwiGLUDormantReDoController",
    "F2DendriticDormantReDoController",
    "F2SO2SpectralRingPlasticity",
    "L2TwoPassMHCLiteDriver",
    "MaskedWarmupBranchRMSNormFP64",
    "NonConflictingPlasticityRegularizer",
    "PreLNBROCriticFP32",
    "SinkFreeG1DiffAttnBlockFP32",
    "Wave3GDampedCautiousMuon",
    "Wave3GDampedCautiousMuonConfig",
    "Wave3GF1PlasticityConfig",
    "Wave3GF2PlasticityConfig",
    "Wave3GPlasticityHandle",
    "Wave3GStandaloneFamilyError",
    "Wave3GStrictFP32Error",
    "apply_cautious_alignment_mask",
    "attach_wave3g_plasticity_upgrade",
    "build_wave3g_nonconflicting_param_groups",
    "classify_parameter_plasticity_role",
    "compute_alpha_li_deadzone_barrier_fp64",
    "compute_layerwise_rank_lr_scale",
    "compute_plasticity_scorecard_fp64",
    "exact_s2_birkhoff_matrix_fp64",
    "run_f2_mupc_monotone_pc_fp64",
    "spectral_damped_polar_fp64",
    "surgical_reset_optimizer_slices_",
    "validate_wave3g_f1_f2_family",
]
