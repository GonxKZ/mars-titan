"""Wave-4 Proprietary Geometry, Proper Loss & Zero-Sync Trace-Breaker Suite (`F1`–`F5`).

Implements the four verified Round-3 / Wave-4 mathematical innovations (`#2902`) and their
unified 5-family residual organ `V15Wave4LossAndTraceSuite`:

1. **`IGDLRHeadPreconditioner` (`IG-DLR-Head`):**
   Two-sided Kronecker Diagonal-Plus-Rank-`r` Centered Gauss-Newton / Fisher preconditioner and
   per-`FM-8` `Single-Zero` natural head adapter via `r`-step recursive rank-1 Sherman-Morrison
   (`gamma_k >= 1.0` unconditionally, `0` `cuSOLVER`, `<= 1e-12` parity vs dense solve).
2. **`SpecLipCompGovernor` (`SpecLip-Comp`):**
   Dynamic log-simplex multi-organ compositional Lipschitz budget `c_m(theta) = L_trunk^{pi_m} - 1`
   (`prod_m (1 + c_m(theta)) == L_trunk`) + stateless `C^inf` `Single-Zero`-exact dyadic
   3-squaring Schatten-16 upper spectral certificate (`sigma_hat(W) > ||W||_2`, `0` `cuSOLVER`) +
   slope-1 radial conic envelope certifying `||J_total||_2 < L_target = L_trunk * L_head`.
3. **`HEDProperLoss` (`HED-ProperLoss`):**
   `Single-Zero` decoupled Student-`t_nu` multi-horizon and `FM-8` systemic factor copula with
   `C^inf` removable-singularity Wallace Student-`t_nu` CDF (`gradcheck=True` at exact `t = 0`) +
   unbiased U-statistic `C^inf` Inverse-Multiquadric `beta`-Energy Score (strictly proper, `0`
   learnable scale-shrinking cheats, `0` padded-row dilution, `FM-8 = 0.000e+00`).
4. **`ZeroSyncTraceBreaker` (`ZeroSync-TraceBreaker`):**
   On-device `CUDAGraph`-safe 64-bit (`int64`/`uint64` two's-complement bit-exact) provenance
   fault-bitmask + `frexp`/`ldexp` dyadic spatial 4th-moment kurtosis stealth-SDC detector +
   counterfactually frozen 1-pass Pebay 4th-moment running kurtosis + atomic `torch.where`
   parameter/moment rollback (`0` host syncs) + structured JSON-serializable host summary exporter
   `decode_fault_bitmask(mask_i64)` (invoked strictly outside hot loops).
5. **`V15Wave4LossAndTraceSuite`:**
   Strict 5-family closure `("F1", "F2", "F3", "F4", "F5")`, opt-in `enabled=False => 0.000e+00`
   (`torch.equal`, `0` RNG drift), `Single-Zero W_out=0`, `#1934` 9-knob PyTorch 2.14 `'ieee'`
   fail-closed runtime + mid-graph `.backward()` guard (`0` import-time knob mutations), `0`
   `complex*`/sub-FP32/`autocast`, `0` `cuSOLVER`, `0` host syncs, non-CPU (`meta`) fail-closed
   fault-mask firewall, and `0` bare `ast.Assert`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUANTILE_LEVELS,
    _crps_step_cdf_oq_fp64,
    compute_canonical_quadrature_weights,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS

__all__ = [
    "BIT_ERATAG_ABSENT_LEAK",
    "BIT_F2_SO2_DRIFT",
    "BIT_GRAD_L2_ZSPIKE",
    "BIT_GRAD_SPATIAL_KURT",
    "BIT_GRAD_TEMPORAL_KURT",
    "BIT_ILLEGAL_ERATAG",
    "BIT_ILLEGAL_FM8",
    "BIT_LIPSCHITZ_BREACH",
    "BIT_LOSS_SPIKE",
    "BIT_NONFINITE_ACT",
    "BIT_NONFINITE_GRAD",
    "BIT_PRECISION_1934",
    "BIT_PROB_BOUNDS",
    "BIT_QUANTILE_CROSSING",
    "BIT_STEP_ROLLED_BACK",
    "BIT_SUBNORMAL_COLLAPSE",
    "CANONICAL_FIVE_FAMILIES",
    "FM8_NUM_BUCKETS",
    "HARD_CONTRACT_TRIGGER_MASK",
    "LEGAL_FM8_PARTITION_IDS",
    "STATISTICAL_TRIGGER_MASK",
    "TRIP_TRIGGER_MASK",
    "HEDProperLoss",
    "IGDLRHeadPreconditioner",
    "SpecLipCompGovernor",
    "V15Wave4Config",
    "V15Wave4LossAndTraceSuite",
    "ZeroSyncTraceBreaker",
    "assert_wave4_canonical_family",
    "assert_wave4_strict_ieee_fp32",
    "decode_fault_bitmask",
    "dlr_sherman_morrison_solve_fp64",
    "dyadic_spatial_kurtosis_fp64",
    "encode_fault_bitmask_word",
    "f2_governed_so2_phase_retract",
    "imq_energy_score_ustat_fp64",
    "pebay_4th_moment_step_fp64",
    "schatten_upper_spectral_certificate_fp64",
    "strict_wave4_device_check",
    "validate_wave4_era_tags_with_fault_mask",
    "validate_wave4_fm8_with_fault_mask",
    "wallace_student_t_cdf_fp64",
]

CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_NUM_BUCKETS: int = 128
_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# 64-bit ZeroSync-TraceBreaker Trigger & Provenance Bit Layout (#2902 §6.2)
BIT_NONFINITE_ACT: int = 1 << 0
BIT_NONFINITE_GRAD: int = 1 << 1
BIT_SUBNORMAL_COLLAPSE: int = 1 << 2
BIT_PRECISION_1934: int = 1 << 3
BIT_ILLEGAL_FM8: int = 1 << 4
BIT_ILLEGAL_ERATAG: int = 1 << 5
BIT_ERATAG_ABSENT_LEAK: int = 1 << 6
BIT_QUANTILE_CROSSING: int = 1 << 7
BIT_PROB_BOUNDS: int = 1 << 8
BIT_F2_SO2_DRIFT: int = 1 << 9
BIT_LIPSCHITZ_BREACH: int = 1 << 10
BIT_GRAD_L2_ZSPIKE: int = 1 << 11
BIT_GRAD_SPATIAL_KURT: int = 1 << 12
BIT_GRAD_TEMPORAL_KURT: int = 1 << 13
BIT_LOSS_SPIKE: int = 1 << 14
BIT_STEP_ROLLED_BACK: int = 1 << 15

TRIP_TRIGGER_MASK: int = 0x7FFF
HARD_CONTRACT_TRIGGER_MASK: int = 0x47FF  # Bits 0..10 and Bit 14 (non-statistical hard faults)
STATISTICAL_TRIGGER_MASK: int = BIT_GRAD_L2_ZSPIKE | BIT_GRAD_SPATIAL_KURT | BIT_GRAD_TEMPORAL_KURT

_TRIGGER_BIT_SPECS: tuple[tuple[int, str], ...] = (
    (BIT_NONFINITE_ACT, "NONFINITE_ACT"),
    (BIT_NONFINITE_GRAD, "NONFINITE_GRAD"),
    (BIT_SUBNORMAL_COLLAPSE, "SUBNORMAL_COLLAPSE"),
    (BIT_PRECISION_1934, "PRECISION_1934"),
    (BIT_ILLEGAL_FM8, "ILLEGAL_FM8"),
    (BIT_ILLEGAL_ERATAG, "ILLEGAL_ERATAG"),
    (BIT_ERATAG_ABSENT_LEAK, "ERATAG_ABSENT_LEAK"),
    (BIT_QUANTILE_CROSSING, "QUANTILE_CROSSING"),
    (BIT_PROB_BOUNDS, "PROB_BOUNDS"),
    (BIT_F2_SO2_DRIFT, "F2_SO2_DRIFT"),
    (BIT_LIPSCHITZ_BREACH, "LIPSCHITZ_BREACH"),
    (BIT_GRAD_L2_ZSPIKE, "GRAD_L2_ZSPIKE"),
    (BIT_GRAD_SPATIAL_KURT, "GRAD_SPATIAL_KURT"),
    (BIT_GRAD_TEMPORAL_KURT, "GRAD_TEMPORAL_KURT"),
    (BIT_LOSS_SPIKE, "LOSS_SPIKE"),
)

_FAMILY_TO_BIT_SHIFT: dict[str, int] = {
    "F1": 16,
    "F2": 17,
    "F3": 18,
    "F4": 19,
    "F5": 20,
}

_QMC_ASSET_BANK_SLOTS: int = 64
_ILLEGAL_FM8_OOB_SENTINEL: int = 127

_WAVE4_FM8_LUT_CACHE: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}
_WAVE4_FM8_COMPACT_LUT_CACHE: dict[torch.device, tuple[Tensor, int]] = {}
_WAVE4_ERA_LUT_CACHE: dict[torch.device, Tensor] = {}

# Exact global Lipschitz constant of ConicGLU (Wave-3 verified: <= 1.09984 * tau)
_CONIC_GLU_UNIT_LIP: float = 1.10
# Exact SO(2) phase retraction Jacobian multiplier: 1 + 2 / (3 * sqrt(3))
_F2_PHASE_LIP_MULT: float = 1.0 + 2.0 / (3.0 * math.sqrt(3.0))


# ---------------------------------------------------------------------------
# Strict Validation, `#1934` IEEE FP32/FP64 Guards & Zero-Sync 128-Bucket Helpers
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise TypeError(f"{name} must be a strict bool, got {type(val).__name__}")
    return val


def _require_pos_int(val: Any, name: str, *, min_value: int = 1) -> int:
    if type(val) is bool or not isinstance(val, int):
        raise TypeError(f"{name} must be a strict int, got {type(val).__name__}")
    if val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val}")
    return val


def _require_pos_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if type(val) is bool or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{name} must be finite and {op} 0, got {val!r}")
    return fv


def assert_wave4_canonical_family(family_id: str) -> str:
    """Validate canonical family ID strictly against `("F1", "F2", "F3", "F4", "F5")`."""
    if not isinstance(family_id, str):
        raise TypeError(f"family_id must be a str, got {type(family_id).__name__}")
    if family_id not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"INVALID_CANONICAL_FAMILY: family_id={family_id!r} not in closed 5-family set "
            f"{CANONICAL_FIVE_FAMILIES} (zero 6th family permitted)"
        )
    return family_id


def _validate_family_and_dim(family_id: str, d_model: Any) -> tuple[str, int]:
    fam = assert_wave4_canonical_family(family_id)
    d_eff = _require_pos_int(d_model, "d_model", min_value=1)
    return fam, d_eff


def _check_wave4_tensor_dtype(t: Tensor, label: str) -> None:
    if t.is_complex():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden complex dtype {t.dtype}"
        )
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden reduced-precision "
            f"dtype {t.dtype}; expected torch.float32 or torch.float64"
        )


def assert_wave4_strict_ieee_fp32(
    *tensors: Tensor | None,
    module: nn.Module | None = None,
) -> None:
    """Enforce `#1934` 9-knob PyTorch 2.14 `'ieee'` runtime policy and strict FP32/FP64 dtypes."""
    dev: torch.device | None = None
    for idx, tensor in enumerate(tensors):
        if tensor is None:
            continue
        if not isinstance(tensor, Tensor):
            raise TypeError(f"input[{idx}] must be a torch.Tensor, got {type(tensor).__name__}")
        _check_wave4_tensor_dtype(tensor, f"input[{idx}]")
        if dev is None:
            dev = tensor.device
    assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=dev)
    if module is not None:
        for pname, param in module.named_parameters():
            _check_wave4_tensor_dtype(param, f"parameter '{pname}'")
        for bname, buf in module.named_buffers():
            _check_wave4_tensor_dtype(buf, f"buffer '{bname}'")


def _assert_floating_input(x: Tensor, name: str = "x") -> None:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    _check_wave4_tensor_dtype(x, name)
    if not x.is_floating_point():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must be float32/float64, got {x.dtype}"
        )


def _get_wave4_fm8_luts(device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    cached = _WAVE4_FM8_LUT_CACHE.get(device)
    if cached is None or device.type == "meta":
        if device.type == "meta":
            shifted_lut = torch.empty((FM8_NUM_BUCKETS + 1,), dtype=torch.long, device=device)
            probe = torch.empty((FM8_NUM_BUCKETS,), dtype=torch.long, device=device)
            legal_bool = torch.empty((FM8_NUM_BUCKETS,), dtype=torch.bool, device=device)
            return shifted_lut, probe, legal_bool
        with torch.inference_mode(False), torch.no_grad():
            idx_sh = torch.arange(FM8_NUM_BUCKETS + 1, dtype=torch.long, device=device)
            idx_lb = torch.arange(FM8_NUM_BUCKETS, dtype=torch.long, device=device)
            shifted_lut = torch.where(
                idx_sh == 0, torch.zeros_like(idx_sh), torch.full_like(idx_sh, 999)
            )
            legal_bool = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.bool, device=device)
            for code in LEGAL_FM8_PARTITION_IDS:
                icode = int(code)
                shifted_lut = torch.where(
                    idx_sh == (icode + 1), torch.full_like(idx_sh, icode), shifted_lut
                )
                legal_bool = legal_bool | (idx_lb == icode)
            probe = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.long, device=device)
        cached = (shifted_lut, probe, legal_bool)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _WAVE4_FM8_LUT_CACHE[device] = cached
    return cached


def _get_wave4_fm8_compact_lut(device: torch.device) -> tuple[Tensor, int]:
    """Map `p_safe in [0, 127]` to compact legal-bucket slots `0..len(LEGAL_FM8)` (`0` syncs)."""
    legal_codes = sorted(int(code) for code in LEGAL_FM8_PARTITION_IDS)
    n_slots = 1 + len(legal_codes)
    if device.type == "meta":
        return torch.empty((FM8_NUM_BUCKETS,), dtype=torch.long, device=device), n_slots
    cached = _WAVE4_FM8_COMPACT_LUT_CACHE.get(device)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            idx_c = torch.arange(FM8_NUM_BUCKETS, dtype=torch.long, device=device)
            lut = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.long, device=device)
            for slot_idx, icode in enumerate(legal_codes, start=1):
                lut = torch.where(idx_c == icode, torch.full_like(idx_c, slot_idx), lut)
        cached = (lut, n_slots)
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            _WAVE4_FM8_COMPACT_LUT_CACHE[device] = cached
    return cached


def strict_wave4_device_check(
    fault_mask: Tensor | None,
    message: str = "WAVE4_DEVICE_FAULT: illegal FM-8 or EraTag detected on device",
) -> None:
    """Fail-closed verifier for an on-device boolean `fault_mask` (`0` host syncs on CPU/meta)."""
    if fault_mask is None:
        return
    if not isinstance(fault_mask, Tensor) or fault_mask.dtype != torch.bool:
        raise TypeError("fault_mask must be a torch.bool Tensor or None")
    if fault_mask.numel() == 0 or fault_mask.device.type == "meta":
        return
    any_fault = fault_mask.any()
    if fault_mask.device.type == "cpu":
        trap = torch.zeros((1,), dtype=torch.long, device=fault_mask.device)
        try:
            _ = torch.index_select(trap, 0, any_fault.to(dtype=torch.long).reshape(1))
        except (IndexError, RuntimeError) as exc:
            raise ValueError(message) from exc
        return
    if bool(any_fault):
        raise ValueError(message)


def _latch_wave4_err_flag_zero_sync(
    fault_mask: Tensor,
    out_err_flag: Tensor | None,
    *,
    bit: int,
) -> None:
    """Latch `bit` into a 1-element `torch.int32` `out_err_flag` with `0` host syncs."""
    if out_err_flag is None:
        return
    if (
        not isinstance(out_err_flag, Tensor)
        or out_err_flag.dtype != torch.int32
        or out_err_flag.numel() != 1
    ):
        raise TypeError("out_err_flag must be a 1-element torch.int32 Tensor")
    flag_val = (
        fault_mask.any().to(device=out_err_flag.device, dtype=torch.int32).reshape_as(out_err_flag)
    )
    out_err_flag.bitwise_or_(flag_val * int(bit))


def _compute_wave4_fm8_non_cpu_masks(
    part: Tensor,
    legal_bool: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure zero-sync device firewall for `FM-8` returning `(valid_p, p_safe, illegal_fm8_mask)`."""
    is_pad = part == -1
    in_range = (part >= 0) & (part < FM8_NUM_BUCKETS)
    p_clamped = torch.where(in_range, part, torch.zeros_like(part))
    is_legal = in_range & torch.index_select(legal_bool, 0, p_clamped)
    illegal_fm8_mask = ~(is_pad | is_legal)
    valid_p = is_legal & ~illegal_fm8_mask
    p_safe = torch.where(valid_p, part, torch.zeros_like(part))
    return valid_p, p_safe, illegal_fm8_mask


def _compute_wave4_era_non_cpu_masks(tags: Tensor) -> tuple[Tensor, Tensor]:
    """Pure zero-sync device firewall for `EraTag` returning `(tags_safe, illegal_era_mask)`."""
    illegal_era_mask = (tags < -1) | (tags > 1)
    tags_safe = torch.where(illegal_era_mask, torch.full_like(tags, -1), tags)
    return tags_safe, illegal_era_mask


def validate_wave4_fm8_with_fault_mask(
    fm8_partition_ids: Tensor,
    n_rows: int,
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-sync 128-bucket `FM-8` validator returning `(valid_p, p_safe, illegal_fm8_mask)`."""
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError(
            "fm8_partition_ids must be a signed integer torch.Tensor, "
            f"got {type(fm8_partition_ids).__name__}"
        )
    if fm8_partition_ids.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            "fm8_partition_ids must have signed integer dtype (int8/int16/int32/int64), "
            f"got {fm8_partition_ids.dtype}"
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_rows):
        raise ValueError(
            f"fm8_partition_ids must be 1D with shape ({n_rows},), "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    if n_rows == 0:
        empty_v = torch.zeros((0,), dtype=torch.bool, device=device)
        empty_p = torch.zeros((0,), dtype=torch.long, device=device)
        empty_f = torch.zeros((0,), dtype=torch.bool, device=device)
        return empty_v, empty_p, empty_f

    part = fm8_partition_ids.to(device=device, dtype=torch.long)
    shifted_lut, probe, legal_bool = _get_wave4_fm8_luts(device)
    if device.type == "cpu":
        try:
            mapped = torch.index_select(shifted_lut, 0, part + 1)
            p_safe = torch.index_select(probe, 0, mapped) + mapped
        except (IndexError, RuntimeError) as exc:
            raise ValueError(
                "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
                f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}"
            ) from exc
        valid_p = part >= 0
        illegal_fm8_mask = torch.zeros((n_rows,), dtype=torch.bool, device=device)
        return valid_p, p_safe, illegal_fm8_mask

    valid_p, p_safe, illegal_fm8_mask = _compute_wave4_fm8_non_cpu_masks(part, legal_bool)
    _latch_wave4_err_flag_zero_sync(illegal_fm8_mask, out_err_flag, bit=1)
    if strict_check:
        strict_wave4_device_check(
            illegal_fm8_mask,
            "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
            f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}",
        )
    return valid_p, p_safe, illegal_fm8_mask


def validate_wave4_era_tags_with_fault_mask(
    era_tags: Tensor,
    expected_shape: tuple[int, ...],
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor]:
    """Zero-sync tri-state `EraTag in {-1, 0, +1}` validator returning `(tags, fault_mask)`."""
    if not isinstance(era_tags, Tensor):
        raise TypeError(
            f"era_tags must be a signed integer torch.Tensor, got {type(era_tags).__name__}"
        )
    if era_tags.dtype not in _SIGNED_INT_DTYPES:
        raise TypeError(
            "era_tags must have signed integer dtype (int8/int16/int32/int64), "
            f"got {era_tags.dtype}"
        )
    if tuple(era_tags.shape) != tuple(expected_shape):
        raise ValueError(f"era_tags must have shape {expected_shape}, got {tuple(era_tags.shape)}")
    tags = era_tags.to(device=device, dtype=torch.long)
    if tags.numel() == 0:
        return tags, torch.zeros_like(tags, dtype=torch.bool)
    if device.type == "cpu":
        lut = _WAVE4_ERA_LUT_CACHE.get(device)
        if lut is None:
            with torch.inference_mode(False), torch.no_grad():
                lut = torch.arange(3, dtype=torch.long, device=device)
            _WAVE4_ERA_LUT_CACHE[device] = lut
        try:
            _ = torch.index_select(lut, 0, tags.reshape(-1) + 1)
        except (IndexError, RuntimeError) as exc:
            raise ValueError(
                "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}"
            ) from exc
        return tags, torch.zeros_like(tags, dtype=torch.bool)

    tags_safe, illegal_era_mask = _compute_wave4_era_non_cpu_masks(tags)
    _latch_wave4_err_flag_zero_sync(illegal_era_mask, out_err_flag, bit=2)
    if strict_check:
        strict_wave4_device_check(
            illegal_era_mask,
            "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}",
        )
    return tags_safe, illegal_era_mask


# ---------------------------------------------------------------------------
# Pure-GEMM Zero-`cuSOLVER` Linear Algebra, `SO(2)` Retraction & Conic Helpers
# ---------------------------------------------------------------------------


def _init_orthogonal_schulz_no_cusolver(
    weight: Tensor,
    *,
    seed: int = 1729,
    n_iters: int = 8,
) -> None:
    """Initialize `weight` semi-orthogonally (`0` `qr`/`svd`/global-RNG, `< 1e-14` at large `D`)."""
    if type(seed) is bool or not isinstance(seed, int):
        raise TypeError(f"seed must be a strict int (not bool), got {type(seed).__name__}")
    _require_pos_int(n_iters, "n_iters", min_value=1)
    if not isinstance(weight, Tensor) or weight.ndim != 2:
        desc = tuple(weight.shape) if isinstance(weight, Tensor) else type(weight).__name__
        raise ValueError(
            f"_init_orthogonal_schulz_no_cusolver requires a 2D Tensor weight, got {desc}"
        )
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(
            f"_init_orthogonal_schulz_no_cusolver requires positive 2D shape, got ({rows}, {cols})"
        )
    if weight.is_meta:
        return
    with torch.no_grad():
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        if max(rows, cols) > 64:
            # Exact 8-reflection Householder product Q = prod_{k=1}^8 (I - 2 u_k u_k^T) D_sign:
            # O(8 * m * n), 0 cuSOLVER, kappa == 1.0 unconditionally (< 1e-14 ortho on ALL seeds!).
            n_big, m_small = (rows, cols) if rows >= cols else (cols, rows)
            signs = (
                torch.randint(0, 2, (m_small,), generator=gen, device="cpu", dtype=torch.int64).to(
                    dtype=torch.float64
                )
                * 2.0
                - 1.0
            )
            ortho = torch.zeros((n_big, m_small), device="cpu", dtype=torch.float64)
            ortho[:m_small, :m_small] = torch.diag(signs)
            for _ in range(8):
                v_raw = torch.randn((n_big, 1), generator=gen, device="cpu", dtype=torch.float64)
                u_vec = v_raw / torch.sqrt((v_raw * v_raw).sum().clamp_min(1e-300))
                ortho = ortho - (2.0 * u_vec) @ (u_vec.transpose(0, 1) @ ortho)
            if rows < cols:
                ortho = ortho.transpose(0, 1)
            weight.copy_(ortho.to(device=weight.device, dtype=weight.dtype))
            return

        raw = torch.randn((rows, cols), generator=gen, device="cpu", dtype=torch.float64)
        transposed = rows > cols
        mat = raw.transpose(0, 1) if transposed else raw
        m_dim = int(mat.shape[0])
        eye = torch.eye(m_dim, device="cpu", dtype=torch.float64)
        gram = mat @ mat.transpose(0, 1) + 1e-12 * eye
        tr = gram.diagonal().sum()
        norm_inf = gram.abs().sum(dim=-1).amax()
        scale_ub = torch.minimum(tr, norm_inf).clamp_min(1e-300)
        eff_iters = max(
            int(n_iters),
            28,
            int(math.ceil(math.log(max(float(m_dim), 2.0) * 1e7) / math.log(2.25))) + 6,
        )
        y_k = gram / scale_ub
        z_k = eye.clone()
        for _ in range(eff_iters):
            t_k = 0.5 * (3.0 * eye - z_k @ y_k)
            y_k = y_k @ t_k
            z_k = t_k @ z_k
        ortho = (z_k * torch.rsqrt(scale_ub)) @ mat
        if transposed:
            ortho = ortho.transpose(0, 1)
        weight.copy_(ortho.to(device=weight.device, dtype=weight.dtype))


def _is_cuda_fp32_fast_gemm(x: Tensor, *weights: Tensor) -> bool:
    """True iff CUDA `#1934` IEEE `FP32` `FFMA` path should execute large GEMMs (64x Blackwell)."""
    if not (x.is_cuda and x.dtype == torch.float32):
        return False
    return all(w.is_cuda and w.dtype == torch.float32 for w in weights)


def _dyadic_scale_fp32_2stage(x32: Tensor, shift: Tensor) -> Tensor:
    """Apply exact 0-ULP `x32 * 2^shift` in pure `FP32` via 2 detached `[-120, 120]` factors."""
    sh_i32 = shift.to(dtype=torch.int32)
    sh1 = sh_i32.clamp(-120, 120)
    sh2 = (sh_i32 - sh1).clamp(-120, 120)
    ones32 = torch.ones_like(sh1, dtype=torch.float32)
    s1 = torch.ldexp(ones32, sh1)
    s2 = torch.ldexp(ones32, sh2)
    return (x32 * s1) * s2


def _fp32_dyadic_shift_1stage(t32: Tensor) -> tuple[Tensor, Tensor]:
    """Return `(s_inv32, sh_i32)` (`sh in [-120, 120]`) bringing `[1.4e-45, 3.4e38]` to normal."""
    t_max = t32.detach().abs().amax()
    need_s = torch.isfinite(t_max) & ((t_max > 1e10) | ((t_max > 0.0) & (t_max < 1e-10)))
    ones32 = torch.ones_like(t_max)
    _, exp_t = torch.frexp(torch.where(need_s, t_max, ones32))
    sh_t = torch.where(need_s, (exp_t - 1).clamp(-120, 120), torch.zeros_like(exp_t))
    s_inv32 = torch.ldexp(ones32, -sh_t)
    return s_inv32, sh_t.to(dtype=torch.int32)


def _apply_fp32_out_scale_with_f64_factor(
    y32: Tensor,
    base_shift: Tensor,
    post_scale_f64: Tensor | None,
) -> Tensor:
    """Compute `y32 * 2^{base_shift} * post_scale_f64` in pure `FP32` (overflow-immune)."""
    if post_scale_f64 is None:
        return _dyadic_scale_fp32_2stage(y32, base_shift)
    p_abs = post_scale_f64.detach().abs()
    p_nz = torch.isfinite(p_abs) & (p_abs > 0.0)
    ones64 = torch.ones_like(p_abs)
    _, ep = torch.frexp(torch.where(p_nz, p_abs, ones64))
    sh_p = torch.where(p_nz, ep - 1, torch.zeros_like(ep))
    p_mant32 = (post_scale_f64.detach() * torch.ldexp(ones64, -sh_p)).to(dtype=torch.float32)
    tot_sh = torch.where(
        p_nz,
        base_shift.to(dtype=torch.int32) + sh_p.to(dtype=torch.int32),
        torch.zeros_like(base_shift, dtype=torch.int32),
    )
    sh1 = tot_sh.clamp(-120, 120)
    sh2 = (tot_sh - sh1).clamp(-120, 120)
    ones32 = torch.ones_like(sh1, dtype=torch.float32)
    # Combine p_mant32 * 2^{sh1} as a 4-byte scalar before the [N, D] sweep!
    s1_comb = p_mant32 * torch.ldexp(ones32, sh1)
    s2 = torch.ldexp(ones32, sh2)
    return (y32 * s1_comb) * s2


class _Wave4ScaledLinearFP32Fn(torch.autograd.Function):
    """Overflow/underflow-safe pure `#1934` IEEE `FP32` linear (`0` `FP64` `[N, D]` tape)."""

    @staticmethod
    def forward(
        ctx: Any,
        x32: Tensor,
        w32: Tensor,
        post_scale_f64: Tensor | None,
    ) -> Tensor:
        if x32.numel() == 0 or w32.numel() == 0:
            out_shape = (*x32.shape[:-1], int(w32.shape[0]))
            ctx.save_for_backward(x32, w32, post_scale_f64)
            ctx.empty = True
            return torch.zeros(out_shape, device=x32.device, dtype=torch.float32)
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=x32.device)
        sx_inv, sh_x = _fp32_dyadic_shift_1stage(x32)
        sw_inv, sh_w = _fp32_dyadic_shift_1stage(w32)
        y32 = F.linear(x32 * sx_inv, w32 * sw_inv)
        out32 = _apply_fp32_out_scale_with_f64_factor(y32, sh_x + sh_w, post_scale_f64)
        ctx.save_for_backward(x32, w32, post_scale_f64, sx_inv, sh_x, sw_inv, sh_w)
        ctx.empty = False
        return out32

    @staticmethod
    def backward(
        ctx: Any, grad_out32: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        if ctx.empty:
            x32, w32, post_scale_f64 = ctx.saved_tensors
            gx = torch.zeros_like(x32) if ctx.needs_input_grad[0] else None
            gw = torch.zeros_like(w32) if ctx.needs_input_grad[1] else None
            gs = (
                torch.zeros_like(post_scale_f64)
                if (post_scale_f64 is not None and ctx.needs_input_grad[2])
                else None
            )
            return gx, gw, gs
        assert_strict_ieee_fp32_runtime_policy(
            require_explicit_ieee=False, device=grad_out32.device
        )
        x32, w32, post_scale_f64, sx_inv, sh_x, sw_inv, sh_w = ctx.saved_tensors
        sg_inv, sh_g = _fp32_dyadic_shift_1stage(grad_out32)
        g_2d = (grad_out32 * sg_inv).reshape(-1, int(grad_out32.shape[-1]))
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_s = post_scale_f64 is not None and bool(ctx.needs_input_grad[2])
        w_s = (w32 * sw_inv) if (need_x or need_s) else None
        gx: Tensor | None = None
        if need_x and w_s is not None:
            gx_s = (g_2d @ w_s).reshape_as(x32)
            gx = _apply_fp32_out_scale_with_f64_factor(gx_s, sh_g + sh_w, post_scale_f64)
        gw: Tensor | None = None
        gs: Tensor | None = None
        if need_w or need_s:
            x_2d_s = (x32 * sx_inv).reshape(-1, int(x32.shape[-1]))
            gw_s = g_2d.transpose(0, 1) @ x_2d_s
            if need_w:
                gw = _apply_fp32_out_scale_with_f64_factor(gw_s, sh_g + sh_x, post_scale_f64)
            if need_s and w_s is not None and post_scale_f64 is not None:
                dot_s = (gw_s * w_s).sum(dtype=torch.float64)
                tot_sh = (sh_g + sh_x + sh_w).to(dtype=torch.int64)
                ones64 = torch.ones_like(dot_s)
                gs = _dyadic_scale_3stage_fp64(dot_s, tot_sh, ones64).reshape_as(post_scale_f64)
        return gx, gw, gs


class _Wave4GovernedLinearFP32Fn(torch.autograd.Function):
    """Low-launch `#1934` IEEE `FP32` governed linear `y = (x @ W^T) * s_gov` (`||W*s||<=L`)."""

    @staticmethod
    def forward(
        ctx: Any,
        x32: Tensor,
        w32: Tensor,
        s_gov_f64: Tensor,
        x_bounded: bool,
    ) -> Tensor:
        if x32.numel() == 0 or w32.numel() == 0:
            out_shape = (*x32.shape[:-1], int(w32.shape[0]))
            ctx.save_for_backward(x32, w32, s_gov_f64)
            ctx.empty = True
            ctx.x_bounded = x_bounded
            return torch.zeros(out_shape, device=x32.device, dtype=torch.float32)
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=x32.device)
        ones32 = torch.ones((), device=w32.device, dtype=torch.float32)
        ones64 = torch.ones((), device=w32.device, dtype=torch.float64)
        # Governed weight W_eff = (W * 2^{-sh_w}) * (s_gov * 2^{sh_w}) ALWAYS has ||W_eff||_2 <= L!
        sw_inv, sh_w = _fp32_dyadic_shift_1stage(w32)
        s_shifted32 = (s_gov_f64.detach() * torch.ldexp(ones64, sh_w.to(dtype=torch.int64))).to(
            dtype=torch.float32
        )
        w_eff32 = (w32 * sw_inv) * s_shifted32
        if x_bounded:
            out32 = F.linear(x32, w_eff32)
            ctx.save_for_backward(x32, w32, s_gov_f64, w_eff32, sw_inv, sh_w)
        else:
            sx_inv, sh_x = _fp32_dyadic_shift_1stage(x32)
            sx = torch.ldexp(ones32, sh_x)
            out32 = F.linear(x32 * sx_inv, w_eff32) * sx
            ctx.save_for_backward(x32, w32, s_gov_f64, w_eff32, sw_inv, sh_w, sx_inv, sh_x)
        ctx.empty = False
        ctx.x_bounded = x_bounded
        return out32

    @staticmethod
    def backward(
        ctx: Any, grad_out32: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
        if ctx.empty:
            x32, w32, s_gov_f64 = ctx.saved_tensors
            gx = torch.zeros_like(x32) if ctx.needs_input_grad[0] else None
            gw = torch.zeros_like(w32) if ctx.needs_input_grad[1] else None
            gs = torch.zeros_like(s_gov_f64) if ctx.needs_input_grad[2] else None
            return gx, gw, gs, None
        assert_strict_ieee_fp32_runtime_policy(
            require_explicit_ieee=False, device=grad_out32.device
        )
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_s = bool(ctx.needs_input_grad[2])
        if ctx.x_bounded:
            x32, w32, s_gov_f64, w_eff32, sw_inv, sh_w = ctx.saved_tensors
            sx_inv = None
            sh_x = None
        else:
            x32, w32, s_gov_f64, w_eff32, sw_inv, sh_w, sx_inv, sh_x = ctx.saved_tensors

        sg_inv, sh_g = _fp32_dyadic_shift_1stage(grad_out32)
        g_2d = (grad_out32 * sg_inv).reshape(-1, int(grad_out32.shape[-1]))
        ones32 = torch.ones((), device=grad_out32.device, dtype=torch.float32)

        gx: Tensor | None = None
        if need_x:
            gx_s = (g_2d @ w_eff32).reshape_as(x32)
            gx = gx_s * torch.ldexp(ones32, sh_g)

        gw: Tensor | None = None
        gs: Tensor | None = None
        if need_w or need_s:
            if ctx.x_bounded or sx_inv is None or sh_x is None:
                x_2d_s = x32.reshape(-1, int(x32.shape[-1]))
                base_gx_sh = sh_g
            else:
                x_2d_s = (x32 * sx_inv).reshape(-1, int(x32.shape[-1]))
                base_gx_sh = sh_g + sh_x
            gw_s = g_2d.transpose(0, 1) @ x_2d_s
            if need_w:
                gw = _apply_fp32_out_scale_with_f64_factor(gw_s, base_gx_sh, s_gov_f64)
            if need_s:
                w_s = w32 * sw_inv
                dot_s = (gw_s * w_s).sum(dtype=torch.float64)
                tot_sh = (base_gx_sh + sh_w).to(dtype=torch.int64)
                ones64 = torch.ones_like(dot_s)
                gs = _dyadic_scale_3stage_fp64(dot_s, tot_sh, ones64).reshape_as(s_gov_f64)
        return gx, gw, gs, None


def _wave4_governed_linear_fp32_out(
    x32: Tensor,
    w32: Tensor,
    s_gov_f64: Tensor,
    *,
    x_bounded: bool = False,
) -> Tensor:
    """Low-launch pure `#1934` IEEE `FP32` governed linear with `||W * s_gov||_2 <= L`."""
    return _Wave4GovernedLinearFP32Fn.apply(x32, w32, s_gov_f64, x_bounded)


def _wave4_scaled_linear_fp32_out(
    x32: Tensor,
    w32: Tensor,
    *,
    post_scale_f64: Tensor | None = None,
) -> Tensor:
    """Pure `#1934` IEEE `FP32` scaled linear with optional `FP64` barrier scalar folded in."""
    return _Wave4ScaledLinearFP32Fn.apply(x32, w32, post_scale_f64)


def _wave4_scaled_linear_fp64_out(
    x: Tensor,
    weight: Tensor,
    *,
    use_cuda_fp32: bool,
) -> Tensor:
    """Overflow/underflow-safe linear: pure `#1934` IEEE `FP32` GEMM on CUDA `fp32`, `FP64` else."""
    if not use_cuda_fp32 or x.numel() == 0 or weight.numel() == 0:
        return F.linear(x.to(dtype=torch.float64), weight.to(dtype=torch.float64))
    assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=x.device)
    x_in32 = x if x.dtype == torch.float32 else x.to(dtype=torch.float32)
    w_in32 = weight if weight.dtype == torch.float32 else weight.to(dtype=torch.float32)
    sx_inv, sh_x = _fp32_dyadic_shift_1stage(x_in32)
    sw_inv, sh_w = _fp32_dyadic_shift_1stage(w_in32)
    y32 = F.linear(x_in32 * sx_inv, w_in32 * sw_inv)
    ones64 = torch.ones((), device=x.device, dtype=torch.float64)
    return y32.to(dtype=torch.float64) * torch.ldexp(ones64, (sh_x + sh_w).to(dtype=torch.int64))


def _inv_spd_schur_recurse_fp64(mat: Tensor) -> Tensor:
    """Exact pure-GEMM block-Schur inverse for batched SPD `[..., R, R]` (`0` `cuSOLVER`)."""
    r_dim = int(mat.shape[-1])
    if r_dim == 1:
        return 1.0 / mat.clamp_min(1e-300)
    if r_dim == 2:
        a = mat[..., 0, 0]
        b = mat[..., 0, 1]
        c = mat[..., 1, 0]
        d = mat[..., 1, 1]
        det = (a * d - b * c).clamp_min(1e-300)
        inv_det = 1.0 / det
        row0 = torch.stack((d * inv_det, -b * inv_det), dim=-1)
        row1 = torch.stack((-c * inv_det, a * inv_det), dim=-1)
        return torch.stack((row0, row1), dim=-2)
    m_mid = r_dim // 2
    a_blk = mat[..., :m_mid, :m_mid]
    b_blk = mat[..., :m_mid, m_mid:]
    c_blk = mat[..., m_mid:, :m_mid]
    d_blk = mat[..., m_mid:, m_mid:]
    a_inv = _inv_spd_schur_recurse_fp64(a_blk)
    e_blk = torch.matmul(a_inv, b_blk)
    s_blk = d_blk - torch.matmul(c_blk, e_blk)
    s_blk = 0.5 * (s_blk + s_blk.transpose(-1, -2))
    s_inv = _inv_spd_schur_recurse_fp64(s_blk)
    f_blk = torch.matmul(e_blk, s_inv)
    top_left = a_inv + torch.matmul(f_blk, e_blk.transpose(-1, -2))
    top = torch.cat((top_left, -f_blk), dim=-1)
    bot = torch.cat((-f_blk.transpose(-1, -2), s_inv), dim=-1)
    return torch.cat((top, bot), dim=-2)


class _InvSPDSchurFP64Fn(torch.autograd.Function):
    """Exact `O(log R)`-depth block-Schur SPD inverse in `FP64` (`0` `cuSOLVER`, 2-matmul bwd)."""

    @staticmethod
    def forward(ctx: Any, mat_spd: Tensor) -> Tensor:
        sym = 0.5 * (mat_spd + mat_spd.transpose(-1, -2))
        scale = (
            sym.diagonal(dim1=-2, dim2=-1)
            .amax(dim=-1, keepdim=True)
            .unsqueeze(-1)
            .clamp_min(1e-300)
        )
        inv_s = _inv_spd_schur_recurse_fp64(sym / scale)
        mat_inv = 0.5 * (inv_s + inv_s.transpose(-1, -2)) / scale
        ctx.save_for_backward(mat_inv)
        return mat_inv

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        (mat_inv,) = ctx.saved_tensors
        g_sym = 0.5 * (grad_out + grad_out.transpose(-1, -2))
        return -torch.matmul(torch.matmul(mat_inv, g_sym), mat_inv)


def _inv_spd_schur_fp64(mat_spd: Tensor) -> Tensor:
    """Compute exact `M^{-1}` for batched SPD `[..., R, R]` (`0` `cuSOLVER`, `FP64 gradcheck`)."""
    return _InvSPDSchurFP64Fn.apply(mat_spd)


def _chol_inv_spd_recurse_fp64(mat: Tensor) -> Tensor:
    """Pure-GEMM block-Cholesky inverse `R = L^{-1}` (`R M R^T = I`, `0` `cuSOLVER`)."""
    r_dim = int(mat.shape[-1])
    if r_dim == 1:
        return torch.rsqrt(mat.clamp_min(1e-300))
    if r_dim == 2:
        a = mat[..., 0, 0].clamp_min(1e-300)
        b = mat[..., 1, 0]
        d = mat[..., 1, 1]
        l00 = torch.sqrt(a)
        inv_l00 = 1.0 / l00
        l10 = b * inv_l00
        l11 = torch.sqrt((d - l10 * l10).clamp_min(1e-300))
        inv_l11 = 1.0 / l11
        z0 = torch.zeros_like(inv_l00)
        row0 = torch.stack((inv_l00, z0), dim=-1)
        row1 = torch.stack((-l10 * inv_l00 * inv_l11, inv_l11), dim=-1)
        return torch.stack((row0, row1), dim=-2)
    m_mid = r_dim // 2
    a_blk = mat[..., :m_mid, :m_mid]
    b_blk = mat[..., :m_mid, m_mid:]
    d_blk = mat[..., m_mid:, m_mid:]
    r11 = _chol_inv_spd_recurse_fp64(a_blk)
    e_blk = torch.matmul(b_blk.transpose(-1, -2), r11.transpose(-1, -2))
    s_blk = d_blk - torch.matmul(e_blk, e_blk.transpose(-1, -2))
    s_blk = 0.5 * (s_blk + s_blk.transpose(-1, -2))
    r22 = _chol_inv_spd_recurse_fp64(s_blk)
    r21 = -torch.matmul(torch.matmul(r22, e_blk), r11)
    z12 = torch.zeros_like(b_blk)
    top = torch.cat((r11, z12), dim=-1)
    bot = torch.cat((r21, r22), dim=-1)
    return torch.cat((top, bot), dim=-2)


class _CholInvSPDFP64Fn(torch.autograd.Function):
    """Exact `O(log R)`-depth block-Cholesky inverse `L^{-1}` (`0` `cuSOLVER`, `FP64 gradcheck`)."""

    @staticmethod
    def forward(ctx: Any, mat_spd: Tensor) -> Tensor:
        sym = 0.5 * (mat_spd + mat_spd.transpose(-1, -2))
        scale = (
            sym.diagonal(dim1=-2, dim2=-1)
            .amax(dim=-1, keepdim=True)
            .unsqueeze(-1)
            .clamp_min(1e-300)
        )
        r_s = _chol_inv_spd_recurse_fp64(sym / scale)
        r_mat = r_s * torch.rsqrt(scale)
        ctx.save_for_backward(r_mat)
        return r_mat

    @staticmethod
    def backward(ctx: Any, grad_r: Tensor) -> Tensor:
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_r.device)
        (r_mat,) = ctx.saved_tensors
        p_mat = torch.matmul(grad_r, r_mat.transpose(-1, -2))
        l_p = torch.tril(p_mat, diagonal=-1) + 0.5 * torch.diag_embed(
            p_mat.diagonal(dim1=-2, dim2=-1)
        )
        s_sym = 0.5 * (l_p + l_p.transpose(-1, -2))
        return -torch.matmul(torch.matmul(r_mat.transpose(-1, -2), s_sym), r_mat)


def _chol_inv_spd_fp64(mat_spd: Tensor) -> Tensor:
    """Compute exact lower-triangular `R = L^{-1}` (`R M R^T = I`, `kappa(R) = sqrt(kappa(M))`)."""
    return _CholInvSPDFP64Fn.apply(mat_spd)


def _coupled_schulz_inv_sqrt_spd_fp64(mat_spd: Tensor, *, n_iters: int = 36) -> Tensor:
    """Compute `A^{-1/2}` for batched SPD `[..., R, R]` via Coupled Schulz (`0` `cuSOLVER`)."""
    r_dim = int(mat_spd.shape[-1])
    if r_dim == 1:
        return torch.rsqrt(mat_spd.clamp_min(1e-300))
    eff_iters = max(
        int(n_iters),
        40,
        int(math.ceil(math.log(float(r_dim) * 1e8) / math.log(2.25))) + 8,
    )
    sym = 0.5 * (mat_spd + mat_spd.transpose(-1, -2))
    eye = torch.eye(r_dim, device=mat_spd.device, dtype=torch.float64)
    # Differentiable trace upper bound tr(A) >= lambda_max(A) > 0: C^inf exact autograd Jacobian!
    tr = sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
    scale_ub = tr.clamp_min(1e-300)
    y_k = sym / scale_ub
    z_k = eye.expand_as(sym).clone()
    three_eye = 3.0 * eye
    for _ in range(eff_iters):
        t_k = 0.5 * (three_eye - z_k @ y_k)
        y_k = y_k @ t_k
        z_k = t_k @ z_k
    z_sym = 0.5 * (z_k + z_k.transpose(-1, -2))
    return z_sym * torch.rsqrt(scale_ub)


def _mgs2_orthonormalize_fp64(mat: Tensor) -> Tensor:
    """Two-pass Modified Gram-Schmidt over `[N, R]` (`0` `cuSOLVER`, avoids `A^T A` squaring)."""
    r_cols = int(mat.shape[1])
    cols: list[Tensor] = [mat[:, j] for j in range(r_cols)]
    for _ in range(2):
        orth_cols: list[Tensor] = []
        for j in range(r_cols):
            vec = cols[j]
            for i in range(j):
                q_i = orth_cols[i]
                vec = vec - q_i * (q_i * vec).sum()
            v_amax = vec.detach().abs().amax().clamp_min(1e-150)
            v_s = vec / v_amax
            v_norm = v_amax * torch.sqrt((v_s * v_s).sum() + 1e-30)
            orth_cols.append(vec / v_norm)
        cols = orth_cols
    return torch.stack(cols, dim=-1)


def _conic_radial_envelope_fp64(u64: Tensor, *, tau: float = 2.0) -> Tensor:
    """Overflow-safe slope-1 radial conic envelope `u / sqrt(1 + ||u||_2^2 / (D * tau^2))`."""
    d_dim = float(int(u64.shape[-1]))
    s_det = u64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    u_scaled = u64 / s_det
    inv_s2 = 1.0 / (s_det * s_det)
    mean_sq = (u_scaled * u_scaled).sum(dim=-1, keepdim=True) / (d_dim * float(tau) * float(tau))
    return u_scaled * torch.rsqrt(inv_s2 + mean_sq)


def _conic_radial_envelope_ieee_fp32(u32: Tensor, *, tau: float = 2.0) -> Tensor:
    """Pure-`FP32` slope-1 radial conic envelope with `FP64` scalar radial norm (`0` copies)."""
    d_dim = float(int(u32.shape[-1]))
    s_det = u32.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    u_scaled = u32 / s_det
    inv_s2 = 1.0 / s_det.to(dtype=torch.float64).square()
    mean_sq = (u_scaled * u_scaled).sum(dim=-1, keepdim=True, dtype=torch.float64) / (
        d_dim * float(tau) * float(tau)
    )
    scale32 = torch.rsqrt(inv_s2 + mean_sq).to(dtype=torch.float32)
    return u_scaled * scale32


def _extract_f2_pair_angles_fp64(delta64: Tensor) -> Tensor:
    """Extract `n_pairs = D // 2` pairwise phase angles cleanly for both even and odd `D >= 1`."""
    d_even = 2 * (int(delta64.shape[-1]) // 2)
    if d_even == 0:
        return delta64[..., :0]
    return (delta64[..., :d_even:2] + delta64[..., 1:d_even:2]) * (1.0 / math.sqrt(2.0))


def f2_governed_so2_phase_retract(
    base: Tensor,
    pair_angles_raw: Tensor,
    *,
    tau_bound: float,
) -> Tensor:
    """Certified Lipschitz pure-real `R^{2P}` (+ odd trailing scalar) `SO(2)` phase retraction.

    Rotates each 2D prefix pair `b_p` by angle `theta_p = a_p / sqrt(||b_p||_2^2 + tau_bound^2)`
    and passes any odd trailing coordinate through identically (`SO(2)^P x {1}`):
    - Preserves exact pairwise & total Euclidean norm `||out||_2 == ||base||_2` (`0` drift).
    - Exact `Single-Zero` step-0 identity when `pair_angles_raw == 0` (or `D == 1`).
    - Scale-factored backward safe down to `base = 1e-200, tau_bound = 1e-200`.
    """
    assert_wave4_strict_ieee_fp32(base, pair_angles_raw)
    tau_f = _require_pos_float(tau_bound, "tau_bound")
    d_dim = int(base.shape[-1])
    if d_dim < 1:
        raise ValueError(f"f2_governed_so2_phase_retract requires last dim >= 1, got {d_dim}")
    n_pairs = d_dim // 2
    if pair_angles_raw.shape != (*base.shape[:-1], n_pairs):
        raise ValueError(
            f"pair_angles_raw expected shape {(*base.shape[:-1], n_pairs)}, "
            f"got {tuple(pair_angles_raw.shape)}"
        )
    orig_dtype = base.dtype
    b64 = base.to(dtype=torch.float64)
    if n_pairs == 0:
        zero_link = pair_angles_raw.to(dtype=torch.float64).sum() * 0.0
        return attach_strict_ieee_fp32_backward_guard((b64 + zero_link).to(dtype=orig_dtype))
    d_even = 2 * n_pairs
    a64 = pair_angles_raw.to(dtype=torch.float64)
    bp = b64[..., :d_even].reshape(*b64.shape[:-1], n_pairs, 2)
    tau_t = torch.full((), tau_f, dtype=torch.float64, device=b64.device)
    s_det = torch.maximum(bp.detach().abs().amax(dim=-1), tau_t).clamp_min(1e-300)
    bp_s = bp / s_det.unsqueeze(-1)
    tau_s = tau_f / s_det
    rad_s = torch.sqrt((bp_s * bp_s).sum(dim=-1) + tau_s * tau_s).clamp_min(1e-300)
    theta = (a64 / s_det) / rad_s
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    y0 = s_det * (cos_t * bp_s[..., 0] - sin_t * bp_s[..., 1])
    y1 = s_det * (sin_t * bp_s[..., 0] + cos_t * bp_s[..., 1])
    even_out = torch.stack((y0, y1), dim=-1).reshape(*b64.shape[:-1], d_even)
    out64 = even_out if d_even == d_dim else torch.cat((even_out, b64[..., d_even:]), dim=-1)
    return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))


# ---------------------------------------------------------------------------
# INNOVATION 1: `IGDLRHeadPreconditioner` (`IG-DLR-Head`)
# ---------------------------------------------------------------------------


def _dlr_sherman_morrison_core_fp64(
    d_diag: Tensor,
    u_low_rank: Tensor,
    x_rhs: Tensor,
    *,
    eps_diag: float = 1e-12,
) -> tuple[Tensor, Tensor]:
    assert_wave4_strict_ieee_fp32(d_diag, u_low_rank, x_rhs)
    _assert_floating_input(d_diag, "d_diag")
    _assert_floating_input(u_low_rank, "u_low_rank")
    _assert_floating_input(x_rhs, "x_rhs")

    if d_diag.ndim < 1:
        raise ValueError(f"d_diag must have ndim >= 1, got {d_diag.ndim}")
    batch_shape = d_diag.shape[:-1]
    n_dim = int(d_diag.shape[-1])
    if u_low_rank.ndim != d_diag.ndim + 1 or u_low_rank.shape[:-1] != d_diag.shape:
        raise ValueError(
            f"u_low_rank must have shape {(*d_diag.shape, 'r')}, got {tuple(u_low_rank.shape)}"
        )
    squeezed_vec = False
    if x_rhs.ndim == d_diag.ndim and x_rhs.shape == d_diag.shape:
        x_work = x_rhs.unsqueeze(-1)
        squeezed_vec = True
    elif x_rhs.ndim == d_diag.ndim + 1 and x_rhs.shape[:-1] == d_diag.shape:
        x_work = x_rhs
    else:
        raise ValueError(
            f"x_rhs must match d_diag prefix {tuple(d_diag.shape)}, got {tuple(x_rhs.shape)}"
        )
    if n_dim == 0:
        raise ValueError("n_dim in dlr_sherman_morrison_solve_fp64 must be >= 1")

    r_dim = int(u_low_rank.shape[-1])
    d64 = d_diag.to(dtype=torch.float64).clamp_min(float(eps_diag))
    u64 = u_low_rank.to(dtype=torch.float64)
    x64 = x_work.to(dtype=torch.float64)

    inv_d = 1.0 / d64
    y_cur = inv_d.unsqueeze(-1) * x64
    v_rem = inv_d.unsqueeze(-1) * u64
    q_init = (u64 * v_rem).sum(dim=-2)
    pivots_list: list[Tensor] = []

    for k in range(r_dim):
        u_k = u64[..., :, k]
        w_k = v_rem[..., :, 0]
        quad_raw = (u_k * w_k).sum(dim=-1, keepdim=True)
        active_col = quad_raw > (1e-13 * q_init[..., k : k + 1])
        quad_k = torch.where(active_col, quad_raw.clamp_min(0.0), torch.zeros_like(quad_raw))
        gamma_k = 1.0 + quad_k
        gate_k = active_col.to(dtype=torch.float64)
        pivots_list.append(gamma_k.squeeze(-1))
        w_scaled = (gate_k / gamma_k) * w_k
        uty = torch.matmul(u_k.unsqueeze(-2), y_cur)
        y_cur = y_cur - w_scaled.unsqueeze(-1) * uty
        if k + 1 < r_dim:
            v_tail = v_rem[..., :, 1:]
            utv = torch.matmul(u_k.unsqueeze(-2), v_tail)
            v_rem = v_tail - w_scaled.unsqueeze(-1) * utv

    if r_dim == 0:
        pivots = torch.empty((*batch_shape, 0), dtype=torch.float64, device=d_diag.device)
    else:
        pivots = torch.stack(pivots_list, dim=-1)
    if squeezed_vec:
        y_cur = y_cur.squeeze(-1)
    return (
        attach_strict_ieee_fp32_backward_guard(y_cur),
        attach_strict_ieee_fp32_backward_guard(pivots),
    )


def dlr_sherman_morrison_solve_fp64(
    d_diag: Tensor,
    u_low_rank: Tensor,
    x_rhs: Tensor,
    *,
    eps_diag: float = 1e-12,
) -> Tensor:
    """Solve `(diag(d_diag) + U U^T) Y = X` via `r`-step Sherman-Morrison (`0` `cuSOLVER`)."""
    y_out, _ = _dlr_sherman_morrison_core_fp64(d_diag, u_low_rank, x_rhs, eps_diag=eps_diag)
    return y_out


class IGDLRHeadPreconditioner(nn.Module):
    """Information-Geometric Kronecker Diagonal-Plus-Low-Rank Fisher Preconditioner & Head Adapter.

    Operates both as:
    1. Two-sided Kronecker `(F_R^{-1} x F_L^{-1})` centered Gauss-Newton / Fisher head gradient
       preconditioner (`precondition_head_gradient`) with smooth Riemannian KL trust region.
    2. In-graph differentiable per-`FM-8` `Single-Zero` natural head adapter (`forward`) using
       128-bucket isolated Nystrom DLR factors and exact `r`-step Sherman-Morrison inversion.
    """

    def __init__(
        self,
        family_id: str = "F1",
        d_model: int = 128,
        *,
        rank: int = 8,
        out_dim: int | None = None,
        damping_r: float = 0.10,
        damping_l: float = 0.10,
        kl_radius: float = 1.0,
        power_iters: int = 3,
        schulz_iters: int = 10,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.family_id, self.d_model = _validate_family_and_dim(family_id, d_model)
        self.rank = min(_require_pos_int(rank, "rank", min_value=1), self.d_model)
        self.out_dim = (
            self.d_model if out_dim is None else _require_pos_int(out_dim, "out_dim", min_value=1)
        )
        self.damping_r = _require_pos_float(damping_r, "damping_r")
        self.damping_l = _require_pos_float(damping_l, "damping_l")
        self.kl_radius = _require_pos_float(kl_radius, "kl_radius")
        self.power_iters = _require_pos_int(power_iters, "power_iters", min_value=1)
        self.schulz_iters = _require_pos_int(schulz_iters, "schulz_iters", min_value=4)
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_pre = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_pre.weight, seed=4101)
        nn.init.zeros_(self.w_out.weight)

        sketch_r = torch.empty((self.d_model, self.rank), dtype=torch.float64)
        _init_orthogonal_schulz_no_cusolver(sketch_r, seed=4102)
        self.register_buffer("sketch_omega_r", sketch_r, persistent=False)

        rank_l = min(self.rank, self.out_dim)
        sketch_l = torch.empty((self.out_dim, rank_l), dtype=torch.float64)
        _init_orthogonal_schulz_no_cusolver(sketch_l, seed=4103)
        self.register_buffer("sketch_omega_l", sketch_l, persistent=False)

        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def sherman_morrison_solve_with_pivots(
        self,
        d_diag: Tensor,
        u_low_rank: Tensor,
        x_rhs: Tensor,
        *,
        eps_diag: float = 1e-12,
    ) -> tuple[Tensor, Tensor]:
        """Return `(Y, pivots)` solving `(diag(d_diag) + U U^T) Y = X` with `pivots >= 1.0`."""
        assert_wave4_strict_ieee_fp32(d_diag, u_low_rank, x_rhs, module=self)
        return _dlr_sherman_morrison_core_fp64(d_diag, u_low_rank, x_rhs, eps_diag=eps_diag)

    def _deterministic_omega(self, n_dim: int, r_eff: int, device: torch.device) -> Tensor:
        if n_dim == self.d_model and r_eff == self.rank:
            return self.sketch_omega_r.to(device=device, dtype=torch.float64)
        if n_dim == self.out_dim and r_eff == int(self.sketch_omega_l.shape[1]):
            return self.sketch_omega_l.to(device=device, dtype=torch.float64)
        idx = torch.arange(n_dim, device=device, dtype=torch.float64).unsqueeze(1)
        ks = torch.arange(1, r_eff + 1, device=device, dtype=torch.float64).unsqueeze(0)
        return torch.cos((2.0 * idx + 1.0) * ks * math.pi / (2.0 * float(n_dim))) * math.sqrt(
            2.0 / float(n_dim)
        )

    def estimate_dlr_factor(
        self,
        z_samples: Tensor,
        *,
        damping: float | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Extract centered `(d_vec, U_low_rank)` approximating `Cov(z_samples) + damping * I`."""
        assert_wave4_strict_ieee_fp32(z_samples, module=self)
        _assert_floating_input(z_samples, "z_samples")
        if z_samples.ndim != 2 or int(z_samples.shape[1]) < 1:
            raise ValueError(f"z_samples must be 2D [B, N], got {tuple(z_samples.shape)}")
        b_rows, n_dim = int(z_samples.shape[0]), int(z_samples.shape[1])
        lam = self.damping_r if damping is None else _require_pos_float(damping, "damping")
        r_eff = min(self.rank, n_dim)

        z64 = z_samples.to(dtype=torch.float64)
        if valid_mask is not None:
            if valid_mask.dtype != torch.bool or tuple(valid_mask.shape) != (b_rows,):
                raise ValueError(
                    f"valid_mask must be bool with shape ({b_rows},), got {tuple(valid_mask.shape)}"
                )
            v_col = valid_mask.to(device=z64.device).unsqueeze(-1)
            z_clean = torch.where(v_col, z64, torch.zeros_like(z64))
            n_eff = v_col.to(dtype=torch.float64).sum().clamp_min(1.0)
            mean_z = z_clean.sum(dim=0, keepdim=True) / n_eff
            z_tilde = torch.where(v_col, z_clean - mean_z, torch.zeros_like(z_clean))
        else:
            n_eff = torch.full((), max(float(b_rows), 1.0), dtype=torch.float64, device=z64.device)
            mean_z = z64.sum(dim=0, keepdim=True) / n_eff
            z_tilde = z64 - mean_z

        z_scale = z_tilde.detach().abs().amax().clamp_min(1e-150)
        z_s = z_tilde / z_scale
        diag_cov_s = (z_s * z_s).sum(dim=0) / n_eff
        omega = self._deterministic_omega(n_dim, r_eff, z64.device)
        eye_r = torch.eye(r_eff, device=z64.device, dtype=torch.float64)

        q_basis = omega
        use_cuda_fp32 = z_samples.is_cuda and z_samples.dtype == torch.float32
        if use_cuda_fp32:
            assert_strict_ieee_fp32_runtime_policy(
                require_explicit_ieee=False, device=z_samples.device
            )
            z_s32 = z_s.to(dtype=torch.float32)
            inv_n_eff32 = (1.0 / n_eff).to(dtype=torch.float32)
            for _ in range(max(self.power_iters, 4)):
                proj32 = z_s32 @ q_basis.to(dtype=torch.float32)
                y_pow = (z_s32.transpose(0, 1) @ proj32).to(dtype=torch.float64) / n_eff + (
                    1e-15 * q_basis
                )
                q_basis = _mgs2_orthonormalize_fp64(y_pow)
            proj_final32 = z_s32 @ q_basis.to(dtype=torch.float32)
            y_sketch_s = (z_s32.transpose(0, 1) @ proj_final32).to(dtype=torch.float64) / n_eff
            core_spd = ((proj_final32.transpose(0, 1) @ proj_final32) * inv_n_eff32).to(
                dtype=torch.float64
            ) + 1e-14 * eye_r
            core_inv_sqrt = _coupled_schulz_inv_sqrt_spd_fp64(core_spd, n_iters=self.schulz_iters)
            u_factor_s = (
                y_sketch_s.to(dtype=torch.float32) @ core_inv_sqrt.to(dtype=torch.float32)
            ).to(dtype=torch.float64)
        else:
            for _ in range(max(self.power_iters, 4)):
                proj = z_s @ q_basis
                y_pow = (z_s.transpose(0, 1) @ proj) / n_eff + 1e-15 * q_basis
                q_basis = _mgs2_orthonormalize_fp64(y_pow)

            proj_final = z_s @ q_basis
            y_sketch_s = (z_s.transpose(0, 1) @ proj_final) / n_eff
            core_spd = (proj_final.transpose(0, 1) @ proj_final) / n_eff + 1e-14 * eye_r
            core_inv_sqrt = _coupled_schulz_inv_sqrt_spd_fp64(core_spd, n_iters=self.schulz_iters)
            u_factor_s = y_sketch_s @ core_inv_sqrt

        # Compute residual diagonal in normalized `z_s` space BEFORE restoring `z_scale_out^2`
        # so extreme FP64 inputs (>= 1.35e154) never overflow `z_scale * z_scale`!
        z_scale_out = z_scale.clamp_max(1e140)
        inv_z_out = 1.0 / z_scale_out
        u_diag_s = (u_factor_s * u_factor_s).sum(dim=-1)
        rem_s_raw = diag_cov_s - u_diag_s
        rem_scale_s = rem_s_raw.detach().abs().amax().clamp_min(1e-30)
        rem_n = rem_s_raw / rem_scale_s
        eps_n = (1e-6 * inv_z_out * inv_z_out) / rem_scale_s
        smooth_pos_s = (
            rem_scale_s * 0.5 * (rem_n + torch.sqrt(rem_n * rem_n + eps_n * eps_n + 1e-30))
        )
        u_factor = u_factor_s * z_scale_out
        d_vec = (smooth_pos_s * z_scale_out) * z_scale_out + float(lam)
        return (
            attach_strict_ieee_fp32_backward_guard(d_vec),
            attach_strict_ieee_fp32_backward_guard(u_factor),
        )

    def precondition_head_gradient(
        self,
        grad_m: Tensor,
        h_batch: Tensor,
        score_batch: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Apply two-sided Kronecker DLR natural preconditioning with smooth KL trust scaling."""
        assert_wave4_strict_ieee_fp32(grad_m, h_batch, score_batch, module=self)
        _assert_floating_input(grad_m, "grad_m")
        _assert_floating_input(h_batch, "h_batch")
        _assert_floating_input(score_batch, "score_batch")
        if grad_m.ndim != 2:
            raise ValueError(f"grad_m must be 2D [M, D], got {tuple(grad_m.shape)}")
        m_dim, d_dim = int(grad_m.shape[0]), int(grad_m.shape[1])
        if h_batch.ndim != 2 or int(h_batch.shape[1]) != d_dim:
            raise ValueError(f"h_batch must be 2D [B, {d_dim}], got {tuple(h_batch.shape)}")
        if score_batch.ndim != 2 or tuple(score_batch.shape) != (int(h_batch.shape[0]), m_dim):
            raise ValueError(
                f"score_batch must have shape ({int(h_batch.shape[0])}, {m_dim}), "
                f"got {tuple(score_batch.shape)}"
            )

        orig_dtype = grad_m.dtype
        g64 = grad_m.to(dtype=torch.float64)
        d_r, u_r = self.estimate_dlr_factor(h_batch, damping=self.damping_r, valid_mask=valid_mask)
        d_l, u_l = self.estimate_dlr_factor(
            score_batch, damping=self.damping_l, valid_mask=valid_mask
        )

        p_right_t = dlr_sherman_morrison_solve_fp64(d_r, u_r, g64.transpose(0, 1))
        p_full = dlr_sherman_morrison_solve_fp64(d_l, u_l, p_right_t.transpose(0, 1))

        fisher_quad = (g64 * p_full).sum().clamp_min(0.0)
        fisher_norm = torch.sqrt(fisher_quad + 1e-24)
        trust_denom = torch.sqrt(1.0 + (fisher_norm / self.kl_radius) ** 2)
        nat_step = p_full / trust_denom
        return attach_strict_ieee_fp32_backward_guard(nat_step.to(dtype=orig_dtype))

    def _whiten_t_chunk_fp64(
        self,
        z_c: Tensor,
        valid_p: Tensor,
        b_idx: Tensor,
        n_bkts: int,
        *,
        use_cuda_fp32: bool = False,
    ) -> Tensor:
        """Compact (`<= 10`) 0-ULP scale-equivariant GEMM Woodbury whitening `[t_c, N, D]`."""
        t_c, n_rows, d_dim = int(z_c.shape[0]), int(z_c.shape[1]), int(z_c.shape[2])
        r_eff = self.rank
        v_row = valid_p.view(n_rows, 1)
        v_mask = valid_p.view(1, n_rows, 1).expand(t_c, n_rows, 1)
        z_act = torch.where(v_mask, z_c, torch.zeros_like(z_c))

        slot_ids = torch.arange(n_bkts, device=z_c.device, dtype=b_idx.dtype).unsqueeze(0)
        b_idx_1 = b_idx.view(1, n_rows, 1).expand(t_c, n_rows, 1)

        if use_cuda_fp32:
            oh_b32 = ((b_idx.unsqueeze(1) == slot_ids) & v_row).to(dtype=torch.float32)
            oh_bt32 = oh_b32.transpose(0, 1)
            row_amax32 = z_act.detach().abs().amax(dim=-1, keepdim=True)
            bkt_amax32 = torch.zeros((t_c, n_bkts, 1), device=z_c.device, dtype=torch.float32)
            bkt_amax32.scatter_reduce_(1, b_idx_1, row_amax32, reduce="amax", include_self=True)
            _m_b, exp_b = torch.frexp(bkt_amax32.clamp_min(1.0))
            shift_b = (exp_b - 4).clamp(0, 120)
            inv_scale_b32 = torch.ldexp(torch.ones_like(bkt_amax32), -shift_b)
            inv_scale_rows32 = torch.gather(inv_scale_b32, 1, b_idx_1)
            inv_scale_b = inv_scale_b32.to(dtype=torch.float64)

            z_act_s32 = z_act * inv_scale_rows32
            cnt_b = (
                oh_bt32.sum(dim=-1, keepdim=True, dtype=torch.float64)
                .unsqueeze(0)
                .expand(t_c, n_bkts, 1)
            )
            cnt_safe = cnt_b.clamp_min(1.0)
            sum_b = torch.matmul(oh_bt32, z_act_s32).to(dtype=torch.float64)
            sq_b = torch.matmul(oh_bt32, (z_act_s32 * z_act_s32).sum(dim=-1, keepdim=True)).to(
                dtype=torch.float64
            )
            mean_sq_b = sq_b / (cnt_safe * float(d_dim))
            mean_b = sum_b / cnt_safe
            mean_rows32 = torch.matmul(oh_b32, mean_b.to(dtype=torch.float32))
            z_tilde_s32 = torch.where(v_mask, z_act_s32 - mean_rows32, torch.zeros_like(z_act_s32))
            diag_b = torch.matmul(oh_bt32, z_tilde_s32 * z_tilde_s32).to(dtype=torch.float64)
            diag_cov_b = diag_b / cnt_safe

            omega32 = self.sketch_omega_r.to(device=z_c.device, dtype=torch.float32)
            proj0_32 = torch.matmul(z_tilde_s32, omega32)
            p_oh32 = (proj0_32.unsqueeze(2) * oh_b32.view(1, n_rows, n_bkts, 1)).reshape(
                t_c, n_rows, n_bkts * r_eff
            )
            y_raw_b = (
                torch.matmul(z_tilde_s32.transpose(1, 2), p_oh32)
                .to(dtype=torch.float64)
                .reshape(t_c, d_dim, n_bkts, r_eff)
                .permute(0, 2, 1, 3)
            )
            y_sketch_b = y_raw_b / cnt_safe.unsqueeze(-1)
            p_out32 = (proj0_32.unsqueeze(-1) * proj0_32.unsqueeze(-2)).reshape(
                t_c, n_rows, r_eff * r_eff
            )
            core_flat_b = torch.matmul(oh_bt32, p_out32).to(dtype=torch.float64)
        else:
            one_hot_b = ((b_idx.unsqueeze(1) == slot_ids) & v_row).to(dtype=torch.float64)
            one_hot_bt = one_hot_b.transpose(0, 1)
            row_amax = z_act.detach().abs().amax(dim=-1, keepdim=True)
            bkt_amax = torch.zeros((t_c, n_bkts, 1), device=z_c.device, dtype=torch.float64)
            bkt_amax.scatter_reduce_(1, b_idx_1, row_amax, reduce="amax", include_self=True)
            _m_b, exp_b = torch.frexp(bkt_amax.clamp_min(1.0))
            shift_b = (exp_b - 4).clamp(0, 1020)
            inv_scale_b = torch.ldexp(torch.ones_like(bkt_amax), -shift_b)
            inv_scale_rows = torch.gather(inv_scale_b, 1, b_idx_1)

            z_act_s = z_act * inv_scale_rows
            cnt_b = one_hot_bt.sum(dim=-1, keepdim=True).unsqueeze(0).expand(t_c, n_bkts, 1)
            cnt_safe = cnt_b.clamp_min(1.0)
            sum_b = torch.matmul(one_hot_bt, z_act_s)
            sq_b = torch.matmul(one_hot_bt, z_act_s.square().sum(dim=-1, keepdim=True))
            mean_sq_b = sq_b / (cnt_safe * float(d_dim))

            mean_b = sum_b / cnt_safe
            mean_rows = torch.matmul(one_hot_b, mean_b)
            z_tilde_s = torch.where(v_mask, z_act_s - mean_rows, torch.zeros_like(z_act_s))

            diag_b = torch.matmul(one_hot_bt, z_tilde_s.square())
            diag_cov_b = diag_b / cnt_safe

            omega = self.sketch_omega_r.to(device=z_c.device, dtype=torch.float64)
            proj0 = torch.matmul(z_tilde_s, omega)
            p_oh = (proj0.unsqueeze(2) * one_hot_b.view(1, n_rows, n_bkts, 1)).reshape(
                t_c, n_rows, n_bkts * r_eff
            )
            y_raw_b = (
                torch.matmul(z_tilde_s.transpose(1, 2), p_oh)
                .reshape(t_c, d_dim, n_bkts, r_eff)
                .permute(0, 2, 1, 3)
            )
            y_sketch_b = y_raw_b / cnt_safe.unsqueeze(-1)
            p_out = (proj0.unsqueeze(-1) * proj0.unsqueeze(-2)).reshape(t_c, n_rows, r_eff * r_eff)
            core_flat_b = torch.matmul(one_hot_bt, p_out)

        # Exact Cholesky-preconditioned Woodbury: U = Y L^{-T} (U U^T == Y K^{-1} Y^T,
        # kappa(L)=sqrt(kappa(K))) & C = I_r + U^T D^{-1} U (lambda_min >= 1.0, never squared!).
        inv_s2_b = inv_scale_b * inv_scale_b
        core_reg_b = 1e-6 * inv_s2_b + 1e-4 * mean_sq_b
        eye_r = torch.eye(r_eff, device=z_c.device, dtype=torch.float64)
        core_b = (core_flat_b / cnt_safe).reshape(t_c, n_bkts, r_eff, r_eff) + core_reg_b.unsqueeze(
            -1
        ) * eye_r
        r_chol_b = _chol_inv_spd_fp64(core_b)
        u_b = torch.matmul(y_sketch_b, r_chol_b.transpose(-1, -2))
        u_diag_b = u_b.square().sum(dim=-1)

        rem_b = diag_cov_b - u_diag_b
        eps_rem_b = 1e-6 * inv_s2_b + 1e-8 * mean_sq_b
        smooth_pos_b = 0.5 * (rem_b + torch.sqrt(rem_b.square() + eps_rem_b * eps_rem_b))
        lam_scaled_b = self.damping_r * inv_s2_b + 1e-4 * mean_sq_b
        d_b = (smooth_pos_b + lam_scaled_b).clamp_min(1e-300)
        inv_d_b = 1.0 / d_b

        v_u_b = inv_d_b.unsqueeze(-1) * u_b
        c_woodbury_b = eye_r + torch.matmul(u_b.transpose(-1, -2), v_u_b)
        c_inv_b = _inv_spd_schur_fp64(c_woodbury_b)
        w_u_b = torch.matmul(v_u_b, c_inv_b)

        u_flat = u_b.permute(0, 2, 1, 3).reshape(t_c, d_dim, n_bkts * r_eff)
        w_flat = w_u_b.permute(0, 1, 3, 2).reshape(t_c, n_bkts * r_eff, d_dim)
        if use_cuda_fp32:
            y0_32 = z_act_s32 * torch.matmul(oh_b32, inv_d_b.to(dtype=torch.float32))
            p_all32 = torch.matmul(y0_32, u_flat.to(dtype=torch.float32)).reshape(
                t_c, n_rows, n_bkts, r_eff
            )
            p_own32 = (p_all32 * oh_b32.view(1, n_rows, n_bkts, 1)).reshape(
                t_c, n_rows, n_bkts * r_eff
            )
            corr32 = torch.matmul(p_own32, w_flat.to(dtype=torch.float32))
            whitened32 = (y0_32 - corr32) * inv_scale_rows32
            return torch.where(v_mask, whitened32, torch.zeros_like(whitened32))

        y0 = z_act_s * torch.matmul(one_hot_b, inv_d_b)
        p_all = torch.matmul(y0, u_flat).reshape(t_c, n_rows, n_bkts, r_eff)
        p_own = (p_all * one_hot_b.view(1, n_rows, n_bkts, 1)).reshape(t_c, n_rows, n_bkts * r_eff)
        corr = torch.matmul(p_own, w_flat)
        whitened = (y0 - corr) * inv_scale_rows
        return torch.where(v_mask, whitened, torch.zeros_like(whitened))

    def _batched_fm8_natural_whiten_fp64(
        self,
        z_tnd: Tensor,
        valid_p: Tensor,
        p_safe: Tensor,
        *,
        use_cuda_fp32: bool = False,
    ) -> Tensor:
        """Whiten `[T, N, D]` across `FM-8` buckets (`0` syncs, `0` bleed, `O(N*D)` saved RAM)."""
        t_slices, n_rows = int(z_tnd.shape[0]), int(z_tnd.shape[1])
        if n_rows == 0 or t_slices == 0:
            return torch.zeros_like(z_tnd)
        compact_lut, n_bkts = _get_wave4_fm8_compact_lut(z_tnd.device)
        b_idx = torch.index_select(compact_lut, 0, p_safe)
        t_tile = 8
        if t_slices <= t_tile:
            return self._whiten_t_chunk_fp64(
                z_tnd, valid_p, b_idx, n_bkts, use_cuda_fp32=use_cuda_fp32
            )
        t_chunks: list[Tensor] = []
        for t0 in range(0, t_slices, t_tile):
            t1 = min(t0 + t_tile, t_slices)
            t_chunks.append(
                self._whiten_t_chunk_fp64(
                    z_tnd[t0:t1], valid_p, b_idx, n_bkts, use_cuda_fp32=use_cuda_fp32
                )
            )
        return torch.cat(t_chunks, dim=0)

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        assert_wave4_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim not in (2, 3) or int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"IGDLRHeadPreconditioner expected 2D [N, {self.d_model}] or "
                f"3D [N, T, {self.d_model}], "
                f"got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        orig_shape = h.shape
        orig_dtype = h.dtype
        n_rows = int(h.shape[0])

        if fm8_partition_ids is not None:
            valid_p, p_safe, illegal_fm8 = validate_wave4_fm8_with_fault_mask(
                fm8_partition_ids, n_rows, h.device, out_err_flag=out_err_flag
            )
        else:
            valid_p = torch.ones((n_rows,), dtype=torch.bool, device=h.device)
            p_safe = torch.zeros((n_rows,), dtype=torch.long, device=h.device)
            illegal_fm8 = None

        valid_era: Tensor | None = None
        illegal_era: Tensor | None = None
        if era_tags is not None:
            tags_safe, illegal_era = validate_wave4_era_tags_with_fault_mask(
                era_tags, tuple(orig_shape), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags_safe >= 0

        self.last_fm8_fault_mask = illegal_fm8.detach() if illegal_fm8 is not None else None
        self.last_era_fault_mask = illegal_era.detach() if illegal_era is not None else None
        combined_fault: Tensor | None = None
        if illegal_fm8 is not None:
            combined_fault = illegal_fm8.view(n_rows, *([1] * (h.ndim - 1))).expand(orig_shape)
        if illegal_era is not None:
            combined_fault = (
                illegal_era if combined_fault is None else (combined_fault | illegal_era)
            )
        self.last_device_fault_mask = (
            combined_fault.detach() if combined_fault is not None else None
        )

        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(h, self.w_pre.weight, self.w_out.weight)
        v_row_view = valid_p.view(n_rows, *([1] * (h.ndim - 1)))
        if use_cuda_fp32:
            h_clean32 = h
            if valid_era is not None:
                h_clean32 = torch.where(valid_era, h_clean32, torch.zeros_like(h_clean32))
            h_clean32 = torch.where(v_row_view, h_clean32, torch.zeros_like(h_clean32))

            z_pre32 = _wave4_scaled_linear_fp32_out(h_clean32, self.w_pre.weight)
            if h.ndim == 2:
                w_tnd32 = self._batched_fm8_natural_whiten_fp64(
                    z_pre32.unsqueeze(0), valid_p, p_safe, use_cuda_fp32=True
                )
                whitened32 = w_tnd32.squeeze(0)
            else:
                w_tnd32 = self._batched_fm8_natural_whiten_fp64(
                    z_pre32.transpose(0, 1), valid_p, p_safe, use_cuda_fp32=True
                )
                whitened32 = w_tnd32.transpose(0, 1)

            trusted32 = _conic_radial_envelope_ieee_fp32(whitened32, tau=1.0)
            raw_out32 = _wave4_scaled_linear_fp32_out(trusted32, self.w_out.weight)
            if self.family_id == "F2":
                pair_angles = _extract_f2_pair_angles_fp64(raw_out32.to(dtype=torch.float64))
                out32 = f2_governed_so2_phase_retract(
                    h_clean32, pair_angles, tau_bound=math.sqrt(float(self.d_model))
                )
            else:
                out32 = h_clean32 + raw_out32

            if valid_era is not None:
                out32 = torch.where(valid_era, out32, torch.zeros_like(out32))
            out32 = torch.where(v_row_view, out32, torch.zeros_like(out32))
            if combined_fault is not None and h.device.type != "cpu":
                out32 = torch.where(
                    combined_fault.any(), torch.full_like(out32, float("nan")), out32
                )
            return attach_strict_ieee_fp32_backward_guard(out32)

        h_clean = h.to(dtype=torch.float64)
        if valid_era is not None:
            h_clean = torch.where(valid_era, h_clean, torch.zeros_like(h_clean))
        h_clean = torch.where(v_row_view, h_clean, torch.zeros_like(h_clean))

        z_pre = _wave4_scaled_linear_fp64_out(h_clean, self.w_pre.weight, use_cuda_fp32=False)
        if h.ndim == 2:
            w_tnd = self._batched_fm8_natural_whiten_fp64(
                z_pre.unsqueeze(0), valid_p, p_safe, use_cuda_fp32=False
            )
            whitened = w_tnd.squeeze(0)
        else:
            w_tnd = self._batched_fm8_natural_whiten_fp64(
                z_pre.transpose(0, 1), valid_p, p_safe, use_cuda_fp32=False
            )
            whitened = w_tnd.transpose(0, 1)

        trusted = _conic_radial_envelope_fp64(whitened, tau=1.0)
        raw_out = _wave4_scaled_linear_fp64_out(trusted, self.w_out.weight, use_cuda_fp32=False)

        if self.family_id == "F2":
            pair_angles = _extract_f2_pair_angles_fp64(raw_out)
            out64 = f2_governed_so2_phase_retract(
                h_clean, pair_angles, tau_bound=math.sqrt(float(self.d_model))
            )
        else:
            out64 = h_clean + raw_out

        if valid_era is not None:
            out64 = torch.where(valid_era, out64, torch.zeros_like(out64))
        out64 = torch.where(v_row_view, out64, torch.zeros_like(out64))
        if combined_fault is not None and h.device.type != "cpu":
            out64 = torch.where(combined_fault.any(), torch.full_like(out64, float("nan")), out64)
        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))


# ---------------------------------------------------------------------------
# INNOVATION 2: `SpecLipCompGovernor` (`SpecLip-Comp`)
# ---------------------------------------------------------------------------


class _SchattenCertBatchFP32Fn(torch.autograd.Function):
    """Vectorized-scalar + fast `256x128` `mm` + `3`-GEMM-bwd Schatten-`2^{K+1}` on CUDA `FP32`.

    Combines:
    - Vectorized `[B]` scalar scaling (`1`-stage `[-120, 120]` covering `[1.4e-45, 3.4e38]`)
    - Fast `256x128` `torch.mm(..., out=...)` (1.85x faster than `bmm` on GB10, 0 `stack` copy!)
    - Exact `3`-GEMM symmetric polynomial backward (`(2*2^K/p) G_{K-1}...G_0 W`)
    """

    @staticmethod
    def forward(
        ctx: Any,
        k_sq: int,
        eps_scale: float,
        *weights: Tensor,
    ) -> Tensor:
        b_cnt = len(weights)
        dev = weights[0].device
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=dev)
        transposed = int(weights[0].shape[0]) > int(weights[0].shape[1])
        w_stack = torch.stack([w.transpose(0, 1) if transposed else w for w in weights], dim=0)
        p_int, q_int = int(w_stack.shape[1]), int(w_stack.shape[2])
        p_dim, q_dim = float(p_int), float(q_int)
        ones_f64 = torch.ones((b_cnt,), device=dev, dtype=torch.float64)
        ones_f32 = torch.ones((b_cnt,), device=dev, dtype=torch.float32)
        zeros_i32 = torch.zeros((b_cnt,), device=dev, dtype=torch.int32)

        w_max = w_stack.abs().amax(dim=(-2, -1)).to(dtype=torch.float64).clamp_min(eps_scale)
        _mant, exp2 = torch.frexp(w_max)
        sh_w = (exp2 - 1).clamp(-120, 120).to(dtype=torch.int32)
        s_dyadic = torch.ldexp(ones_f64, sh_w.to(dtype=torch.int64))
        w_scaled32 = w_stack * torch.ldexp(ones_f32, -sh_w).view(b_cnt, 1, 1)

        g0 = torch.empty((b_cnt, p_int, p_int), device=dev, dtype=torch.float32)
        for i in range(b_cnt):
            torch.mm(w_scaled32[i], w_scaled32[i].transpose(0, 1), out=g0[i])
        g0.mul_(1.0 / p_dim)
        g_cur = g0
        g_list: list[Tensor] = [g_cur]
        e_list: list[Tensor] = [torch.zeros((b_cnt,), device=dev, dtype=torch.float64)]
        log2_acc = torch.zeros((b_cnt,), device=dev, dtype=torch.float64)
        for _ in range(k_sq - 1):
            g_max = g_cur.abs().amax(dim=(-2, -1))
            need_g = torch.isfinite(g_max) & (g_max > 0.0)
            _, eg = torch.frexp(torch.where(need_g, g_max, ones_f32))
            sh_g = torch.where(need_g, (eg - 1).clamp(-120, 120), zeros_i32)
            g_norm = g_cur * torch.ldexp(ones_f32, -sh_g).view(b_cnt, 1, 1)
            g_next = torch.empty((b_cnt, p_int, p_int), device=dev, dtype=torch.float32)
            for i in range(b_cnt):
                torch.mm(g_norm[i], g_norm[i], out=g_next[i])
            g_cur = g_next
            log2_acc = 2.0 * (log2_acc + sh_g.to(dtype=torch.float64))
            g_list.append(g_cur)
            e_list.append(log2_acc)

        f_max = g_cur.abs().amax(dim=(-2, -1))
        need_f = torch.isfinite(f_max) & (f_max > 0.0)
        _, ef = torch.frexp(torch.where(need_f, f_max, ones_f32))
        sh_f = torch.where(need_f, (ef - 1).clamp(-120, 120), zeros_i32)
        g_f32 = g_cur * torch.ldexp(ones_f32, -sh_f).view(b_cnt, 1, 1)
        log2_tot = log2_acc + sh_f.to(dtype=torch.float64)
        t_scaled = (g_f32 * g_f32).sum(dim=(-2, -1), dtype=torch.float64)

        two_pow_k = float(1 << k_sq)
        inv_two_pow_k = 1.0 / two_pow_k
        p_pow = 2.0 * two_pow_k
        inv_p = 0.5 * inv_two_pow_k
        a_root = torch.pow(t_scaled.clamp_min(0.0), inv_p) * torch.exp2(log2_tot * inv_two_pow_k)
        b_root = eps_scale / (math.sqrt(p_dim) * s_dyadic)
        c_root = math.sqrt(1e-8 / p_dim)
        m_ref = torch.maximum(
            a_root,
            torch.maximum(b_root, torch.full_like(a_root, c_root)),
        ).clamp_min(1e-300)
        lp_norm = m_ref * torch.pow(
            torch.pow(a_root / m_ref, p_pow)
            + torch.pow(b_root / m_ref, p_pow)
            + torch.pow(c_root / m_ref, p_pow),
            inv_p,
        )
        fp32_margin = max(1e-4, 8.0 * q_dim * 5.960464477539063e-8)
        unit_cert = math.sqrt((1.0 + fp32_margin) * p_dim) * lp_norm
        sigma_hat = s_dyadic * unit_cert

        ctx.transposed = transposed
        ctx.k_sq = k_sq
        ctx.b_cnt = b_cnt
        ctx.p_dim = p_dim
        ctx.fp32_margin = fp32_margin
        ctx.p_pow = p_pow
        ctx.save_for_backward(w_scaled32, lp_norm, *g_list, *e_list)
        return sigma_hat

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, ...]:
        b_cnt = int(ctx.b_cnt)
        needs = tuple(bool(ctx.needs_input_grad[2 + i]) for i in range(b_cnt))
        if not any(needs):
            return (None, None, *([None] * b_cnt))
        assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=grad_out.device)
        saved = ctx.saved_tensors
        k_sq = int(ctx.k_sq)
        w_scaled32 = saved[0]
        lp_norm = saved[1]
        g_list = saved[2 : 2 + k_sq]
        e_list = saved[2 + k_sq : 2 + 2 * k_sq]

        dev = w_scaled32.device
        ones_f32 = torch.ones((b_cnt,), device=dev, dtype=torch.float32)
        zeros_i32 = torch.zeros((b_cnt,), device=dev, dtype=torch.int32)
        v_cur = w_scaled32
        v_log2 = torch.zeros((b_cnt,), device=dev, dtype=torch.float64)
        for j in range(k_sq):
            v_next = torch.empty_like(v_cur)
            for i in range(b_cnt):
                if needs[i]:
                    torch.mm(g_list[j][i], v_cur[i], out=v_next[i])
                else:
                    v_next[i].zero_()
            v_log2 = v_log2 + e_list[j]
            v_max = v_next.abs().amax(dim=(-2, -1))
            need_v = torch.isfinite(v_max) & (v_max > 0.0)
            _, ev = torch.frexp(torch.where(need_v, v_max, ones_f32))
            sh_v = torch.where(need_v, (ev - 1).clamp(-120, 120), zeros_i32)
            v_next.mul_(torch.ldexp(ones_f32, -sh_v).view(b_cnt, 1, 1))
            v_cur = v_next
            v_log2 = v_log2 + sh_v.to(dtype=torch.float64)

        log2_const = 0.5 * math.log2((1.0 + float(ctx.fp32_margin)) / float(ctx.p_dim))
        log2_coeff = (
            log2_const + (1.0 - float(ctx.p_pow)) * torch.log2(lp_norm.clamp_min(1e-300)) + v_log2
        )
        g64 = grad_out.to(dtype=torch.float64)
        g_abs = g64.abs()
        g_nz = torch.isfinite(g_abs) & (g_abs > 0.0)
        ones_f64 = torch.ones((b_cnt,), device=dev, dtype=torch.float64)
        _, eg_o = torch.frexp(torch.where(g_nz, g_abs, ones_f64))
        sh_go = torch.where(g_nz, eg_o - 1, zeros_i32)
        g_mant = g64 * torch.ldexp(ones_f64, -sh_go.to(dtype=torch.int64))

        int_sh = torch.floor(log2_coeff).to(dtype=torch.int32)
        frac_s = torch.exp2(log2_coeff - int_sh.to(dtype=torch.float64))
        tot_sh = torch.where(g_nz, int_sh + sh_go, zeros_i32)
        sh1 = tot_sh.clamp(-120, 120)
        sh2 = (tot_sh - sh1).clamp(-120, 120)
        s1_comb = (g_mant * frac_s).to(dtype=torch.float32) * torch.ldexp(ones_f32, sh1)
        s2 = torch.ldexp(ones_f32, sh2)
        v_cur.mul_(s1_comb.view(b_cnt, 1, 1)).mul_(s2.view(b_cnt, 1, 1))
        grad_stack = v_cur

        out_grads: list[Tensor | None] = [None, None]
        for i in range(b_cnt):
            if needs[i]:
                gi = grad_stack[i].transpose(0, 1) if ctx.transposed else grad_stack[i]
                out_grads.append(gi)
            else:
                out_grads.append(None)
        return tuple(out_grads)


def _batched_schatten_upper_spectral_certificate_fp64(
    weights: tuple[Tensor, ...],
    *,
    n_squarings: int = 3,
    eps_scale: float = 1e-3,
) -> Tensor:
    """Fast `256x128` `mm` + vectorized `[B]` scalars + `3`-GEMM-bwd Schatten certificates."""
    return _SchattenCertBatchFP32Fn.apply(int(n_squarings), float(eps_scale), *weights)


def schatten_upper_spectral_certificate_fp64(
    weight: Tensor,
    *,
    n_squarings: int = 3,
    eps_scale: float = 1e-3,
) -> Tensor:
    """Stateless `C^inf` `Single-Zero` dyadic Schatten-`2^{K+1}` upper bound `> ||W||_2`."""
    assert_wave4_strict_ieee_fp32(weight)
    _assert_floating_input(weight, "weight")
    if weight.ndim != 2 or min(int(weight.shape[0]), int(weight.shape[1])) < 1:
        raise ValueError(f"weight must be a non-empty 2D matrix, got {tuple(weight.shape)}")
    k_sq = _require_pos_int(n_squarings, "n_squarings", min_value=1)
    eps_s = _require_pos_float(eps_scale, "eps_scale")

    if weight.is_cuda and weight.dtype == torch.float32:
        sigma_hat = _SchattenCertBatchFP32Fn.apply(k_sq, eps_s, weight).squeeze(0)
        return attach_strict_ieee_fp32_backward_guard(sigma_hat)

    w64 = weight.to(dtype=torch.float64)
    if int(w64.shape[0]) > int(w64.shape[1]):
        w64 = w64.transpose(0, 1)
    p_dim = float(int(w64.shape[0]))

    w_max = w64.detach().abs().amax().clamp_min(eps_s)
    _mant, exp2 = torch.frexp(w_max)
    s_dyadic = torch.ldexp(torch.ones_like(w_max), exp2 - 1)

    w_scaled = w64 / s_dyadic
    gram = (w_scaled @ w_scaled.transpose(0, 1)) / p_dim
    for _ in range(k_sq - 1):
        gram = gram @ gram
    # Exact trace(G_{K-1}^2) = ||G_{K-1}||_F^2 >= 0 (saves 1 GEMM & preserves non-negativity)
    trace_gk = (gram * gram).sum()

    two_pow_k = float(1 << k_sq)
    inv_two_pow_k = 1.0 / two_pow_k
    ratio_eps = eps_s / (math.sqrt(p_dim) * s_dyadic)
    reg_abs = torch.pow(ratio_eps, 2.0 * two_pow_k)
    reg_rel = (1e-8 / p_dim) ** two_pow_k
    unit_cert = math.sqrt((1.0 + 1e-9) * p_dim) * torch.pow(
        trace_gk + reg_abs + reg_rel, 0.5 * inv_two_pow_k
    )
    sigma_hat = s_dyadic * unit_cert
    return attach_strict_ieee_fp32_backward_guard(sigma_hat)


class SpecLipCompGovernor(nn.Module):
    """Certified Multi-Organ Compositional Spectral-Lipschitz Governor (`SpecLip-Comp`).

    Allocates learnable log-simplex organ Lipschitz budgets `c_m(theta) = expm1(pi_m * log L_trunk)`
    across `M_org` stacked residual organs (`DualSSABridge`, `IntraFamilyCoupling`, `Wave3Suite`,
    `UnifiedHorizonHead` pre-stage) plus governed linear readout head `L_head`, certifying
    `||J_total||_2 < L_trunk * L_head = L_target` across all inputs and `20 sigma` shocks.
    """

    def __init__(
        self,
        family_id: str = "F1",
        d_model: int = 128,
        *,
        n_organs: int = 4,
        head_dim: int | None = None,
        l_trunk: float = 2.0,
        l_head: float = 1.5,
        conic_tau: float = 2.0,
        n_squarings: int = 3,
        mode: Literal["conic_residual", "conic_swiglu"] = "conic_residual",
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.family_id, self.d_model = _validate_family_and_dim(family_id, d_model)
        self.n_organs = _require_pos_int(n_organs, "n_organs", min_value=1)
        self.head_dim = (
            self.d_model
            if head_dim is None
            else _require_pos_int(head_dim, "head_dim", min_value=1)
        )
        self.l_trunk = _require_pos_float(l_trunk, "l_trunk")
        if self.l_trunk <= 1.0:
            raise ValueError(f"l_trunk must be > 1.0, got {self.l_trunk}")
        self.l_head = _require_pos_float(l_head, "l_head")
        self.l_target = self.l_trunk * self.l_head
        self.conic_tau = _require_pos_float(conic_tau, "conic_tau")
        self.n_squarings = _require_pos_int(n_squarings, "n_squarings", min_value=1)
        if mode not in ("conic_residual", "conic_swiglu"):
            raise ValueError(
                f"Unsupported mode={mode!r}; expected 'conic_residual' or 'conic_swiglu'"
            )
        self.mode = mode
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.organ_logits = nn.Parameter(torch.zeros((self.n_organs,), dtype=torch.float32))
        self.organ_ins = nn.ModuleList(
            [
                nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
                for _ in range(self.n_organs)
            ]
        )
        self.organ_gates = nn.ModuleList(
            [
                nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
                for _ in range(self.n_organs if self.mode == "conic_swiglu" else 0)
            ]
        )
        # First (n_organs - 1) output projections in organ_outs; final organ output is self.w_out!
        self.organ_outs = nn.ModuleList(
            [
                nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
                for _ in range(max(self.n_organs - 1, 0))
            ]
        )
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.head_proj = nn.Linear(self.d_model, self.head_dim, bias=False, dtype=torch.float32)

        for idx, lin_in in enumerate(self.organ_ins):
            _init_orthogonal_schulz_no_cusolver(lin_in.weight, seed=4200 + idx)
        for idx, lin_gate in enumerate(self.organ_gates):
            _init_orthogonal_schulz_no_cusolver(lin_gate.weight, seed=4250 + idx)
        for lin_out in self.organ_outs:
            nn.init.zeros_(lin_out.weight)
        nn.init.zeros_(self.w_out.weight)
        _init_orthogonal_schulz_no_cusolver(self.head_proj.weight, seed=4299)

        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def _get_organ_out_weight(self, organ_idx: int) -> Tensor:
        if organ_idx == self.n_organs - 1:
            return self.w_out.weight
        return self.organ_outs[organ_idx].weight

    def compute_organ_budgets(self) -> tuple[Tensor, Tensor]:
        """Return `(shares_pi, budgets_c)` satisfying `prod_m (1 + c_m) == L_trunk`."""
        assert_wave4_strict_ieee_fp32(module=self)
        logits64 = self.organ_logits.to(dtype=torch.float64)
        log_shares = F.log_softmax(logits64, dim=0)
        shares = torch.exp(log_shares)
        budgets_c = torch.expm1(shares * math.log(self.l_trunk))
        return (
            attach_strict_ieee_fp32_backward_guard(shares),
            attach_strict_ieee_fp32_backward_guard(budgets_c),
        )

    @staticmethod
    def _barrier_scale_fp64(a_val: Tensor, b_val: Tensor) -> Tensor:
        """Division-free smooth barrier scale `b / sqrt(b^2 + a^2)` safe on `[0, 1e300]`."""
        b_pos = b_val.clamp_min(0.0)
        m_scale = torch.maximum(a_val.detach(), b_pos.detach()).clamp_min(1e-300)
        a_s = a_val / m_scale
        b_s = b_pos / m_scale
        return b_s * torch.rsqrt(b_s * b_s + a_s * a_s)

    def _govern_weight_scale_fp64(
        self,
        weight: Tensor,
        *,
        budget: Tensor | float,
        inner_lip: float = 1.0,
    ) -> Tensor:
        """Return smooth `C^inf` Schatten-16 barrier scalar in `FP64` (IEEE `FP32` GEMM on CUDA)."""
        assert_wave4_strict_ieee_fp32(weight)
        cert = schatten_upper_spectral_certificate_fp64(weight, n_squarings=self.n_squarings)
        b_t = (
            budget.to(dtype=torch.float64)
            if isinstance(budget, Tensor)
            else torch.full((), float(budget), dtype=torch.float64, device=weight.device)
        )
        return self._barrier_scale_fp64(cert * float(inner_lip), b_t)

    def govern_weight(
        self,
        weight: Tensor,
        *,
        budget: Tensor | float,
        inner_lip: float = 1.0,
    ) -> Tensor:
        """Apply smooth `C^inf` Schatten-16 barrier ensuring `||W_tilde||_2 < budget / lip`."""
        scale = self._govern_weight_scale_fp64(weight, budget=budget, inner_lip=inner_lip)
        governed = weight.to(dtype=torch.float64) * scale
        return attach_strict_ieee_fp32_backward_guard(governed)

    def _inner_lip_multiplier(self) -> float:
        base_lip = _CONIC_GLU_UNIT_LIP * self.conic_tau if self.mode == "conic_swiglu" else 1.0
        if self.family_id == "F2":
            return base_lip + (_F2_PHASE_LIP_MULT - 1.0)
        return base_lip

    def _conic_glu_inner_fp64(self, g64: Tensor, u64: Tensor) -> Tensor:
        """Globally Lipschitz (`<= 1.09984 * tau`) conic-gated activation safe on `[0, 1e305]`."""
        m_det = torch.maximum(g64.detach().abs(), u64.detach().abs()).clamp_min(1.0)
        inv_m = 1.0 / m_det
        g_s = g64 * inv_m
        u_s = u64 * inv_m
        denom_s = torch.sqrt(inv_m * inv_m + g_s * g_s + u_s * u_s)
        gated = self.conic_tau * m_det * ((g_s * torch.sigmoid(g64)) * u_s) / denom_s
        return _conic_radial_envelope_fp64(gated, tau=self.conic_tau)

    def _conic_glu_inner_ieee_fp32(self, g32: Tensor, u32: Tensor) -> Tensor:
        """Pure-`FP32` Lipschitz (`<= 1.09984 * tau`) conic-gated activation (`0` `FP64` copy)."""
        m_det = torch.maximum(g32.detach().abs(), u32.detach().abs()).clamp_min(1.0)
        inv_m = 1.0 / m_det
        g_s = g32 * inv_m
        u_s = u32 * inv_m
        denom_s = torch.sqrt(inv_m * inv_m + g_s * g_s + u_s * u_s)
        gated_unit = m_det * ((g_s * torch.sigmoid(g32)) * (u_s / denom_s))
        return self.conic_tau * _conic_radial_envelope_ieee_fp32(gated_unit, tau=1.0)

    def certify_lipschitz_upper_bound(self) -> dict[str, Tensor]:
        """Compute zero-sync on-device spectral upper certificates across all organs + head."""
        shares, budgets_c = self.compute_organ_budgets()
        inner_mult = self._inner_lip_multiplier()
        out_weights = tuple(self._get_organ_out_weight(m_idx) for m_idx in range(self.n_organs))
        all_out_cuda_fp32 = all(w.is_cuda and w.dtype == torch.float32 for w in out_weights)
        if all_out_cuda_fp32 and (
            self.head_proj.weight.is_cuda
            and self.head_proj.weight.dtype == torch.float32
            and self.head_dim == self.d_model
        ):
            certs_all = _batched_schatten_upper_spectral_certificate_fp64(
                (*out_weights, self.head_proj.weight), n_squarings=self.n_squarings
            )
            certs_out = certs_all[: self.n_organs]
            cert_head = certs_all[self.n_organs]
        elif all_out_cuda_fp32:
            certs_out = _batched_schatten_upper_spectral_certificate_fp64(
                out_weights, n_squarings=self.n_squarings
            )
            cert_head = schatten_upper_spectral_certificate_fp64(
                self.head_proj.weight, n_squarings=self.n_squarings
            )
        else:
            certs_out = torch.stack(
                [
                    schatten_upper_spectral_certificate_fp64(w_m, n_squarings=self.n_squarings)
                    for w_m in out_weights
                ],
                dim=0,
            )
            cert_head = schatten_upper_spectral_certificate_fp64(
                self.head_proj.weight, n_squarings=self.n_squarings
            )
        a_vec = certs_out * inner_mult
        organ_lips_t = 1.0 + a_vec * self._barrier_scale_fp64(a_vec, budgets_c)
        trunk_lip = torch.prod(organ_lips_t)
        l_head_t = torch.full((), self.l_head, dtype=torch.float64, device=cert_head.device)
        head_lip = cert_head * self._barrier_scale_fp64(cert_head, l_head_t)
        total_lip = trunk_lip * head_lip
        return {
            "organ_shares": shares,
            "organ_budgets_c": budgets_c,
            "certified_organ_lips": organ_lips_t,
            "certified_trunk_lip": trunk_lip,
            "certified_head_lip": head_lip,
            "certified_total_lip": total_lip,
        }

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        assert_wave4_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim < 2 or int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"SpecLipCompGovernor expected [..., {self.d_model}] (ndim >= 2), "
                f"got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        orig_shape = h.shape
        orig_dtype = h.dtype
        n_lead = int(h.shape[0])

        valid_p: Tensor | None = None
        illegal_fm8: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p, _, illegal_fm8 = validate_wave4_fm8_with_fault_mask(
                fm8_partition_ids, n_lead, h.device, out_err_flag=out_err_flag
            )

        valid_era: Tensor | None = None
        illegal_era: Tensor | None = None
        if era_tags is not None:
            tags_safe, illegal_era = validate_wave4_era_tags_with_fault_mask(
                era_tags, tuple(orig_shape), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags_safe >= 0

        self.last_fm8_fault_mask = illegal_fm8.detach() if illegal_fm8 is not None else None
        self.last_era_fault_mask = illegal_era.detach() if illegal_era is not None else None
        combined_fault: Tensor | None = None
        if illegal_fm8 is not None:
            combined_fault = illegal_fm8.view(n_lead, *([1] * (h.ndim - 1))).expand(orig_shape)
        if illegal_era is not None:
            combined_fault = (
                illegal_era if combined_fault is None else (combined_fault | illegal_era)
            )
        self.last_device_fault_mask = (
            combined_fault.detach() if combined_fault is not None else None
        )

        _, budgets_c = self.compute_organ_budgets()
        inner_mult = self._inner_lip_multiplier()
        tau_bound = self.conic_tau * math.sqrt(float(self.d_model))
        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        in_weights = tuple(lin.weight for lin in self.organ_ins)
        out_weights = tuple(self._get_organ_out_weight(m_idx) for m_idx in range(self.n_organs))
        gate_weights = tuple(lin.weight for lin in self.organ_gates)
        all_organ_weights = (*in_weights, *out_weights, *gate_weights)
        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(h, *all_organ_weights)

        if use_cuda_fp32:
            cur32 = h
            if valid_era is not None:
                cur32 = torch.where(valid_era, cur32, torch.zeros_like(cur32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                cur32 = torch.where(v_view, cur32, torch.zeros_like(cur32))

            # Single batched bmm Schatten pass across ALL same-shape [D, D] organ weights!
            all_certs = _batched_schatten_upper_spectral_certificate_fp64(
                all_organ_weights, n_squarings=self.n_squarings
            )
            n_org = self.n_organs
            certs_in = all_certs[:n_org]
            certs_out = all_certs[n_org : 2 * n_org]
            in_budget = inv_sqrt2 if self.mode == "conic_swiglu" else 1.0
            s_ins = self._barrier_scale_fp64(certs_in, torch.full_like(certs_in, in_budget))
            s_outs = self._barrier_scale_fp64(certs_out * inner_mult, budgets_c)
            s_gates: Tensor | None = None
            if self.mode == "conic_swiglu":
                certs_gate = all_certs[2 * n_org :]
                s_gates = self._barrier_scale_fp64(
                    certs_gate, torch.full_like(certs_gate, inv_sqrt2)
                )

            for m_idx in range(n_org):
                if self.mode == "conic_swiglu" and s_gates is not None:
                    u_val32 = _wave4_governed_linear_fp32_out(
                        cur32, in_weights[m_idx], s_ins[m_idx], x_bounded=False
                    )
                    g_val32 = _wave4_governed_linear_fp32_out(
                        cur32, gate_weights[m_idx], s_gates[m_idx], x_bounded=False
                    )
                    psi32 = self._conic_glu_inner_ieee_fp32(g_val32, u_val32)
                else:
                    pre_in32 = _wave4_governed_linear_fp32_out(
                        cur32, in_weights[m_idx], s_ins[m_idx], x_bounded=False
                    )
                    psi32 = _conic_radial_envelope_ieee_fp32(pre_in32, tau=self.conic_tau)

                delta_m32 = _wave4_governed_linear_fp32_out(
                    psi32, out_weights[m_idx], s_outs[m_idx], x_bounded=True
                )
                if self.family_id == "F2":
                    pair_angles = _extract_f2_pair_angles_fp64(delta_m32.to(dtype=torch.float64))
                    cur32 = f2_governed_so2_phase_retract(cur32, pair_angles, tau_bound=tau_bound)
                else:
                    cur32 = cur32 + delta_m32

            if valid_era is not None:
                cur32 = torch.where(valid_era, cur32, torch.zeros_like(cur32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                cur32 = torch.where(v_view, cur32, torch.zeros_like(cur32))
            if combined_fault is not None and h.device.type != "cpu":
                cur32 = torch.where(
                    combined_fault.any(), torch.full_like(cur32, float("nan")), cur32
                )
            return attach_strict_ieee_fp32_backward_guard(cur32)

        cur = h.to(dtype=torch.float64)
        if valid_era is not None:
            cur = torch.where(valid_era, cur, torch.zeros_like(cur))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            cur = torch.where(v_view, cur, torch.zeros_like(cur))

        for m_idx in range(self.n_organs):
            c_m = budgets_c[m_idx]
            if self.mode == "conic_swiglu":
                s_in = self._govern_weight_scale_fp64(
                    self.organ_ins[m_idx].weight, budget=inv_sqrt2
                )
                s_gate = self._govern_weight_scale_fp64(
                    self.organ_gates[m_idx].weight, budget=inv_sqrt2
                )
                u_val = (
                    _wave4_scaled_linear_fp64_out(
                        cur, self.organ_ins[m_idx].weight, use_cuda_fp32=False
                    )
                    * s_in
                )
                g_val = (
                    _wave4_scaled_linear_fp64_out(
                        cur, self.organ_gates[m_idx].weight, use_cuda_fp32=False
                    )
                    * s_gate
                )
                psi = self._conic_glu_inner_fp64(g_val, u_val)
            else:
                s_in = self._govern_weight_scale_fp64(self.organ_ins[m_idx].weight, budget=1.0)
                pre_in = (
                    _wave4_scaled_linear_fp64_out(
                        cur, self.organ_ins[m_idx].weight, use_cuda_fp32=False
                    )
                    * s_in
                )
                psi = _conic_radial_envelope_fp64(pre_in, tau=self.conic_tau)

            w_out_m = self._get_organ_out_weight(m_idx)
            s_out = self._govern_weight_scale_fp64(w_out_m, budget=c_m, inner_lip=inner_mult)
            delta_m = _wave4_scaled_linear_fp64_out(psi, w_out_m, use_cuda_fp32=False) * s_out
            if self.family_id == "F2":
                pair_angles = _extract_f2_pair_angles_fp64(delta_m)
                cur = f2_governed_so2_phase_retract(cur, pair_angles, tau_bound=tau_bound)
            else:
                cur = cur + delta_m

        if valid_era is not None:
            cur = torch.where(valid_era, cur, torch.zeros_like(cur))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            cur = torch.where(v_view, cur, torch.zeros_like(cur))
        if combined_fault is not None and h.device.type != "cpu":
            cur = torch.where(combined_fault.any(), torch.full_like(cur, float("nan")), cur)
        return attach_strict_ieee_fp32_backward_guard(cur.to(dtype=orig_dtype))

    def forward_with_head(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Apply all `M_org` governed trunk organs + governed readout (`Lip < L_target`)."""
        trunk_out = self.forward(
            h,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            out_err_flag=out_err_flag,
        )
        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(trunk_out, self.head_proj.weight)
        s_head = self._govern_weight_scale_fp64(
            self.head_proj.weight, budget=self.l_head, inner_lip=1.0
        )
        if use_cuda_fp32:
            head32 = _wave4_scaled_linear_fp32_out(
                trunk_out, self.head_proj.weight, post_scale_f64=s_head
            )
            return attach_strict_ieee_fp32_backward_guard(head32)
        head64 = (
            _wave4_scaled_linear_fp64_out(trunk_out, self.head_proj.weight, use_cuda_fp32=False)
            * s_head
        )
        return attach_strict_ieee_fp32_backward_guard(head64.to(dtype=h.dtype))


# ---------------------------------------------------------------------------
# INNOVATION 3: `HEDProperLoss` (`HED-ProperLoss`)
# ---------------------------------------------------------------------------


def wallace_student_t_cdf_fp64(t_val: Tensor, df_nu: Tensor | float) -> Tensor:
    """`C^inf` removable-singularity Wallace Student-`t_nu` CDF (`gradcheck=True` at `t=0`)."""
    assert_wave4_strict_ieee_fp32(t_val, df_nu if isinstance(df_nu, Tensor) else None)
    _assert_floating_input(t_val, "t_val")
    t64 = t_val.to(dtype=torch.float64)
    bad_nu: Tensor | None = None
    if isinstance(df_nu, Tensor):
        _assert_floating_input(df_nu, "df_nu")
        nu64 = df_nu.to(device=t64.device, dtype=torch.float64)
        bad_nu = (~torch.isfinite(nu64)) | (nu64 <= 0.0)
        if t64.device.type == "cpu":
            strict_wave4_device_check(
                bad_nu,
                "df_nu Tensor elements must be finite and strictly > 0",
            )
        nu_safe = torch.where(bad_nu, torch.ones_like(nu64), nu64).clamp_min(1e-30)
    else:
        fv = _require_pos_float(df_nu, "df_nu")
        nu_safe = torch.full((), fv, dtype=torch.float64, device=t64.device)

    sqrt_nu = torch.sqrt(nu_safe)
    r_val = t64 / sqrt_nu
    r_abs = r_val.abs()
    small_mask = r_abs <= 3.1622776601683795e-2  # u = r^2 <= 1e-3
    huge_mask = r_abs > 1e50

    r_small = torch.where(small_mask, r_val, torch.zeros_like(r_val))
    u_small = r_small * r_small
    # 7-term alternating Taylor series of log(1 + u) / u around u = 0 (error < 1.3e-22 at u = 1e-3!)
    ratio_taylor = 1.0 + u_small * (
        -0.5
        + u_small
        * (
            (1.0 / 3.0)
            + u_small
            * (-0.25 + u_small * (0.20 + u_small * (-(1.0 / 6.0) + u_small * (1.0 / 7.0))))
        )
    )

    mid_mask = (~small_mask) & (~huge_mask)
    r_mid = torch.where(mid_mask, r_val, torch.ones_like(r_val))
    u_mid = r_mid * r_mid
    ratio_exact = torch.log1p(u_mid) / u_mid
    psi_ratio = torch.where(small_mask, ratio_taylor, ratio_exact).clamp_min(0.0)

    c_wallace = (8.0 * nu_safe + 1.0) / (8.0 * nu_safe + 3.0)
    z_reg = t64 * c_wallace * torch.sqrt(psi_ratio)

    r_huge = torch.where(huge_mask, r_abs, torch.full_like(r_abs, math.e))
    z_huge = torch.sign(t64) * c_wallace * torch.sqrt(2.0 * nu_safe * torch.log(r_huge))
    z_norm = torch.where(huge_mask, z_huge, z_reg)

    cdf = 0.5 * torch.erfc(-z_norm * (1.0 / math.sqrt(2.0)))
    if bad_nu is not None and t64.device.type != "cpu":
        cdf = torch.where(bad_nu, torch.full_like(cdf, float("nan")), cdf)
    return attach_strict_ieee_fp32_backward_guard(cdf)


def imq_energy_score_ustat_fp64(
    particles: Tensor,
    target: Tensor,
    *,
    beta: float = 0.85,
    delta: float = 0.20,
    qmc_stratified: bool = False,
) -> Tensor:
    """Unbiased U-statistic `C^inf` Inverse-Multiquadric `beta`-Energy Score per sample `[...,]`."""
    assert_wave4_strict_ieee_fp32(particles, target)
    _assert_floating_input(particles, "particles")
    _assert_floating_input(target, "target")
    if type(beta) is bool or not isinstance(beta, (int, float)):
        raise TypeError(f"beta must be a real float, got {type(beta).__name__}")
    b_val = float(beta)
    if not math.isfinite(b_val) or not (0.0 < b_val < 2.0):
        raise ValueError(f"beta must lie strictly in (0.0, 2.0), got {beta!r}")
    d_val = _require_pos_float(delta, "delta")
    qmc_flag = _require_strict_bool(qmc_stratified, "qmc_stratified")

    if particles.ndim < 2 or int(particles.shape[-2]) < 2:
        raise ValueError(
            f"particles must have shape [..., M_s >= 2, D], got {tuple(particles.shape)}"
        )
    expected_target_shape = (*particles.shape[:-2], particles.shape[-1])
    if tuple(target.shape) != tuple(expected_target_shape):
        raise ValueError(
            f"target expected shape {expected_target_shape}, got {tuple(target.shape)}"
        )

    xi64 = particles.to(dtype=torch.float64)
    y64 = target.to(dtype=torch.float64)
    m_s = int(xi64.shape[-2])
    delta_sq = d_val * d_val
    delta_beta = d_val**b_val
    half_beta = 0.5 * b_val

    diff_target = xi64 - y64.unsqueeze(-2)
    sq_target = (diff_target * diff_target).sum(dim=-1)
    phi_target = torch.pow(sq_target + delta_sq, half_beta) - delta_beta
    term1 = phi_target.mean(dim=-1)

    diff_pair = xi64.unsqueeze(-2) - xi64.unsqueeze(-3)
    sq_pair = (diff_pair * diff_pair).sum(dim=-1)
    if qmc_flag:
        # Exact concavity + finite-population debiasing for without-replacement QMC draws
        sq_pair = sq_pair * (1.0 - (1.0 - half_beta) / float(m_s))
    phi_pair = torch.pow(sq_pair + delta_sq, half_beta) - delta_beta
    off_diag = 1.0 - torch.eye(m_s, device=xi64.device, dtype=torch.float64)
    term2 = (phi_pair * off_diag).sum(dim=(-1, -2)) / (2.0 * float(m_s) * float(m_s - 1))
    return attach_strict_ieee_fp32_backward_guard(term1 - term2)


def _coprime_qmc_stride(modulus: int, start: int = 7) -> int:
    """Return smallest integer `>= start` coprime to `modulus` (`1` when `modulus <= 1`)."""
    if modulus <= 1:
        return 1
    cand = max(int(start), 1)
    while math.gcd(cand, modulus) != 1:
        cand += 1
    return cand


def _make_stratified_qmc_cols(
    n_particles: int,
    num_cols: int,
    *,
    seed_base: int,
) -> Tensor:
    """Build `[num_cols, M_s]` zero-mean unit-variance Blom-stratified QMC draws.

    Uses Blom's (1958) symmetric normal quantiles `Phi^{-1}((k + 3/8) / (M_s - 1/4))`
    normalized to exact unit sample variance (`mean == 0.0`, `std == 1.0`, full heavy-tail PIT
    coverage, zero prime-wrap dimension limit).
    """
    if type(seed_base) is bool or not isinstance(seed_base, int):
        raise TypeError(
            f"seed_base must be a strict int (not bool), got {type(seed_base).__name__}"
        )
    n_p = _require_pos_int(n_particles, "n_particles", min_value=1)
    n_c = _require_pos_int(num_cols, "num_cols", min_value=1)
    target_dev = torch.get_default_device()
    if target_dev.type == "meta":
        return torch.empty((n_c, n_p), device=target_dev, dtype=torch.float64)
    denom = max(float(n_p) - 0.25, 0.75)
    u_grid = (torch.arange(n_p, device="cpu", dtype=torch.float64) + 0.375) / denom
    z_grid = math.sqrt(2.0) * torch.erfinv(2.0 * u_grid - 1.0)
    z_grid = z_grid / torch.sqrt((z_grid * z_grid).mean().clamp_min(1e-12))
    cols: list[Tensor] = []
    for col_idx in range(num_cols):
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed_base) + 1009 * col_idx)
        perm = torch.randperm(n_particles, generator=gen, device="cpu")
        cols.append(z_grid[perm])
    out_qmc = torch.stack(cols, dim=0)
    return out_qmc if target_dev.type == "cpu" else out_qmc.to(device=target_dev)


def _validate_non_cpu_horizon_scales_zero_sync(
    s64: Tensor,
    out_err_flag: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Zero-sync non-CPU (`meta`/`cuda`) validator latching non-positive/`NaN`/`Inf` scales."""
    bad_s = (~torch.isfinite(s64)) | (s64 <= 0.0)
    _latch_wave4_err_flag_zero_sync(bad_s, out_err_flag, bit=4)
    s_safe = torch.where(bad_s, torch.ones_like(s64), s64)
    return s_safe, bad_s


def _soft_unit_ramp_fp64(z64: Tensor, *, eta: float) -> Tensor:
    """`C^inf` monotone unit ramp `eta * (softplus(z/eta) - softplus((z-1)/eta)) in (0, 1)`."""
    inv_eta = 1.0 / float(eta)
    return float(eta) * (F.softplus(z64 * inv_eta) - F.softplus((z64 - 1.0) * inv_eta))


class HEDProperLoss(nn.Module):
    """Heteroscedastic Student-`t` Copula & IMQ Energy-Distance Strictly Proper Joint Loss.

    Couples the 20-atom (`19` quantiles + ruin atom) marginals across all `H` horizons and within
    each of the `128` `FM-8` market buckets via a `Single-Zero` decoupled Student-`t_nu` factor
    copula and scores them with the strictly proper unbiased U-statistic IMQ `beta`-Energy Score.
    """

    def __init__(
        self,
        d_model: int = 128,
        *,
        n_horizons: int = 10,
        n_particles: int = 32,
        r_mkt: int = 2,
        r_hor: int = 2,
        beta: float = 0.85,
        delta: float = 0.20,
        lambda_hed: float = 0.50,
        quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
        expm1_log_clamp: float = 10.0,
        row_chunk_size: int | None = 512,
        enabled: bool = True,
        init_break_symmetry_std: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=1)
        self.n_horizons = _require_pos_int(n_horizons, "n_horizons", min_value=1)
        self.n_particles = _require_pos_int(n_particles, "n_particles", min_value=4)
        self.r_mkt = _require_pos_int(r_mkt, "r_mkt", min_value=1)
        self.r_hor = _require_pos_int(r_hor, "r_hor", min_value=1)
        if type(beta) is bool or not isinstance(beta, (int, float)):
            raise TypeError(f"beta must be a real float, got {type(beta).__name__}")
        self.beta = float(beta)
        if not math.isfinite(self.beta) or not (0.0 < self.beta < 2.0):
            raise ValueError(f"hed_beta must lie strictly in (0.0, 2.0), got {beta!r}")
        self.delta = _require_pos_float(delta, "delta")
        self.lambda_hed = _require_pos_float(lambda_hed, "lambda_hed", allow_zero=True)
        self.expm1_log_clamp = _require_pos_float(expm1_log_clamp, "expm1_log_clamp")
        self.row_chunk_size: int | None = (
            None
            if row_chunk_size is None
            else _require_pos_int(row_chunk_size, "row_chunk_size", min_value=1)
        )
        self.enabled = _require_strict_bool(enabled, "enabled")
        if len(quantile_levels) < 3:
            raise ValueError(f"quantile_levels must have >= 3 knots, got {len(quantile_levels)}")
        self.quantile_levels = tuple(float(q) for q in quantile_levels)

        copula_out_dim = self.n_horizons * (self.r_mkt + self.r_hor) + 1
        self.copula_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, copula_out_dim, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.copula_in.weight, seed=4301)
        if type(init_break_symmetry_std) is bool or not isinstance(
            init_break_symmetry_std, (int, float)
        ):
            raise TypeError(
                "init_break_symmetry_std must be a finite float >= 0, "
                f"got {init_break_symmetry_std!r}"
            )
        break_std = float(init_break_symmetry_std)
        if not math.isfinite(break_std) or break_std < 0.0:
            raise ValueError(
                "init_break_symmetry_std must be a finite float >= 0, "
                f"got {init_break_symmetry_std!r}"
            )
        self.init_break_symmetry_std = break_std
        if break_std == 0.0:
            nn.init.zeros_(self.w_out.weight)
        else:
            # Wave-5 W5-LEARN-03: deterministic non-zero break escapes the exact b=0 QMC saddle!
            gen_w = torch.Generator(device="cpu").manual_seed(4302)
            with torch.no_grad():
                w_init = (
                    torch.randn(self.w_out.weight.shape, generator=gen_w, dtype=torch.float32)
                    * break_std
                )
                self.w_out.weight.copy_(w_init.to(device=self.w_out.weight.device))

        z_mkt_t = _make_stratified_qmc_cols(
            self.n_particles, self.r_mkt, seed_base=43100
        ).transpose(0, 1)
        z_hor_bank = (
            _make_stratified_qmc_cols(
                self.n_particles, _QMC_ASSET_BANK_SLOTS * self.r_hor, seed_base=44100
            )
            .reshape(_QMC_ASSET_BANK_SLOTS, self.r_hor, self.n_particles)
            .transpose(1, 2)
        )
        z_idio_bank = (
            _make_stratified_qmc_cols(
                self.n_particles, _QMC_ASSET_BANK_SLOTS * self.n_horizons, seed_base=45100
            )
            .reshape(_QMC_ASSET_BANK_SLOTS, self.n_horizons, self.n_particles)
            .transpose(1, 2)
        )
        z_rad_bank = _make_stratified_qmc_cols(
            self.n_particles, _QMC_ASSET_BANK_SLOTS, seed_base=59100
        )

        self.register_buffer("qmc_z_mkt", z_mkt_t.contiguous(), persistent=False)
        self.register_buffer("qmc_z_hor", z_hor_bank[0].contiguous(), persistent=False)
        self.register_buffer("qmc_z_idio", z_idio_bank[0].contiguous(), persistent=False)
        self.register_buffer("qmc_z_rad", z_rad_bank[0].contiguous(), persistent=False)
        self.register_buffer("qmc_z_hor_bank", z_hor_bank.contiguous(), persistent=False)
        self.register_buffer("qmc_z_idio_bank", z_idio_bank.contiguous(), persistent=False)
        self.register_buffer("qmc_z_rad_bank", z_rad_bank.contiguous(), persistent=False)
        self.register_buffer(
            "taus_fp64",
            torch.tensor(self.quantile_levels, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "quad_weights_fp64",
            torch.tensor(
                compute_canonical_quadrature_weights(self.quantile_levels), dtype=torch.float64
            ),
            persistent=False,
        )

        self._tuple_scales_cache: dict[tuple[torch.device, tuple[float, ...]], Tensor] = {}
        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_scales_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def _validate_fixed_horizon_scales(
        self,
        horizon_scales: Tensor | tuple[float, ...] | None,
        device: torch.device,
        *,
        out_err_flag: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        if horizon_scales is None:
            return torch.ones((self.n_horizons,), dtype=torch.float64, device=device), None
        if isinstance(horizon_scales, Tensor):
            _assert_floating_input(horizon_scales, "horizon_scales")
            if horizon_scales.requires_grad:
                raise ValueError(
                    "ANTI_CHEAT_HORIZON_SCALES: learnable horizon_scales (requires_grad=True) "
                    "are strictly forbidden to prevent scale-shrinking loss cheats"
                )
            if horizon_scales.ndim != 1 or int(horizon_scales.shape[0]) != self.n_horizons:
                raise ValueError(
                    "ANTI_CHEAT_HORIZON_SCALES: horizon_scales must have shape "
                    f"({self.n_horizons},), got {tuple(horizon_scales.shape)}"
                )
            s64 = horizon_scales.to(device=device, dtype=torch.float64)
            if device.type == "cpu":
                bad_s = (~torch.isfinite(s64)) | (s64 <= 0.0)
                strict_wave4_device_check(
                    bad_s,
                    "ANTI_CHEAT_HORIZON_SCALES: horizon_scales must be finite and strictly > 0",
                )
                return s64, None
            return _validate_non_cpu_horizon_scales_zero_sync(s64, out_err_flag)
        if isinstance(horizon_scales, tuple):
            if len(horizon_scales) != self.n_horizons:
                raise ValueError(
                    f"ANTI_CHEAT_HORIZON_SCALES: expected {self.n_horizons} horizon scales, "
                    f"got {len(horizon_scales)}"
                )
            vals = tuple(_require_pos_float(v, "ANTI_CHEAT_HORIZON_SCALES") for v in horizon_scales)
            if device.type == "meta":
                return torch.empty((self.n_horizons,), dtype=torch.float64, device=device), None
            cache_key = (device, vals)
            cached = self._tuple_scales_cache.get(cache_key)
            if cached is None:
                with torch.inference_mode(False), torch.no_grad():
                    if device.type == "cuda":
                        # Pure on-device scalar fill avoids synchronous H2D memcpy on cold cache!
                        cached = torch.stack(
                            [
                                torch.full((), float(v), dtype=torch.float64, device=device)
                                for v in vals
                            ],
                            dim=0,
                        )
                    else:
                        cached = torch.tensor(vals, dtype=torch.float64, device=device)
                if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
                    self._tuple_scales_cache[cache_key] = cached
            return cached, None
        raise TypeError(
            "ANTI_CHEAT_HORIZON_SCALES: horizon_scales must be Tensor, tuple[float, ...], or None"
        )

    def _per_row_crps_mix_fp64(
        self,
        q64: Tensor,
        p64: Tensor,
        rec64: Tensor,
        y_safe: Tensor,
        obs_mask: Tensor,
        scales64: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute exact 20-atom `CRPS_mix` `[N, H]` and active mean `[N]` (`0` pad dilution)."""
        x_ruin = (rec64 - 1.0).unsqueeze(-1)
        x_surv = torch.expm1(torch.clamp(q64, min=-self.expm1_log_clamp, max=self.expm1_log_clamp))
        atoms = torch.cat([x_ruin, x_surv], dim=-1)
        p_clamped = p64.clamp(0.0, 1.0)
        m_ruin = p_clamped.unsqueeze(-1)
        quad_w = self.quad_weights_fp64.to(device=q64.device, dtype=torch.float64)
        m_surv = (1.0 - p_clamped).unsqueeze(-1) * quad_w
        masses = torch.cat([m_ruin, m_surv], dim=-1)

        if q64.device.type != "meta":
            # Exact tie-aware O(Q log Q) discrete CRPS (0 [N, H, 20, 20] 4D allocation!)
            crps_raw = _crps_step_cdf_oq_fp64(atoms, masses, y_safe)
        else:
            term1 = (masses * torch.abs(atoms - y_safe.unsqueeze(-1))).sum(dim=-1)
            pair_dist = torch.abs(atoms.unsqueeze(-1) - atoms.unsqueeze(-2))
            pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)
            term2 = 0.5 * (pair_mass * pair_dist).sum(dim=(-1, -2))
            crps_raw = torch.clamp(term1 - term2, min=0.0)
        crps_nh = crps_raw / scales64.unsqueeze(0)

        obs_f = obs_mask.to(dtype=torch.float64)
        crps_masked = torch.where(obs_mask, crps_nh, torch.zeros_like(crps_nh))
        row_cnt = obs_f.sum(dim=-1).clamp_min(1.0)
        row_mean = crps_masked.sum(dim=-1) / row_cnt
        return crps_masked, row_mean

    def marginal_crps_mix_fp64(
        self,
        quantiles_log: Tensor,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        target_simple: Tensor,
        *,
        mask_valid: Tensor | None = None,
        horizon_scales: Tensor | tuple[float, ...] | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Exact marginal `CRPS_mix` baseline matching `HEDProperLoss(..., enabled=False)`."""
        assert_wave4_strict_ieee_fp32(
            quantiles_log, p_ruin, ruin_recovery_factor, target_simple, module=self
        )
        n_rows = int(quantiles_log.shape[0])
        scales64, bad_scales = self._validate_fixed_horizon_scales(
            horizon_scales, quantiles_log.device, out_err_flag=out_err_flag
        )
        obs = (
            torch.ones((n_rows, self.n_horizons), dtype=torch.bool, device=quantiles_log.device)
            if mask_valid is None
            else mask_valid.to(device=quantiles_log.device, dtype=torch.bool)
        )
        q64 = torch.where(
            obs.unsqueeze(-1),
            quantiles_log.to(dtype=torch.float64),
            torch.zeros_like(quantiles_log, dtype=torch.float64),
        )
        p64 = torch.where(
            obs,
            p_ruin.to(dtype=torch.float64),
            torch.zeros_like(p_ruin, dtype=torch.float64),
        )
        r64 = torch.where(
            obs,
            ruin_recovery_factor.to(dtype=torch.float64),
            torch.zeros_like(ruin_recovery_factor, dtype=torch.float64),
        )
        y64 = torch.where(
            obs,
            target_simple.to(dtype=torch.float64),
            torch.zeros_like(target_simple, dtype=torch.float64),
        )
        _, row_crps = self._per_row_crps_mix_fp64(q64, p64, r64, y64, obs, scales64)
        row_act = obs.any(dim=-1).to(dtype=torch.float64)
        out = (row_crps * row_act).sum() / row_act.sum().clamp_min(1.0)
        if bad_scales is not None and quantiles_log.device.type != "cpu":
            out = torch.where(bad_scales.any(), torch.full_like(out, float("nan")), out)
        return attach_strict_ieee_fp32_backward_guard(out)

    def _interpolate_smooth_particles_fp64(
        self,
        q64: Tensor,
        p64: Tensor,
        rec64: Tensor,
        u_pit: Tensor,
    ) -> Tensor:
        """Map PIT draws `u_pit` `[N, M_s, H] in (0, 1)` smoothly (`C^inf`) to simple returns."""
        x_ruin = (rec64 - 1.0).unsqueeze(1)
        x_surv = torch.expm1(torch.clamp(q64, min=-self.expm1_log_clamp, max=self.expm1_log_clamp))
        x_base = x_surv[:, :, 0].unsqueeze(1)
        dx = (x_surv[:, :, 1:] - x_surv[:, :, :-1]).unsqueeze(1)

        taus = self.taus_fp64.to(device=q64.device, dtype=torch.float64)
        tau_lo = taus[:-1].view(1, 1, 1, -1)
        dtau = (taus[1:] - taus[:-1]).view(1, 1, 1, -1)

        p_exp = p64.clamp(0.0, 1.0).unsqueeze(1)
        eta_r = 1e-3
        # Exact closed-form integral normalization Z(p) = int_0^1 sigmoid((p - v)/eta_r) dv
        z_int = _soft_unit_ramp_fp64(p_exp, eta=eta_r)
        denom_r = torch.sqrt(z_int * z_int + (eta_r * math.log(2.0) * p_exp) ** 2).clamp_min(1e-8)
        w_ruin = (p_exp * torch.sigmoid((p_exp - u_pit) / eta_r) / denom_r).clamp(0.0, 1.0)

        one_minus_p = (1.0 - p_exp).clamp_min(1e-3)
        u_surv = _soft_unit_ramp_fp64((u_pit - p_exp) / one_minus_p, eta=eta_r)

        z_knots = (u_surv.unsqueeze(-1) - tau_lo) / dtau
        ramps = _soft_unit_ramp_fp64(z_knots, eta=0.01)
        q_interp = x_base + (dx * ramps).sum(dim=-1)

        # C^inf outer-knot linear tail extrapolation preserving full (<tau_0, >tau_{K-1}) variance
        slope_lo = dx[..., 0] / (taus[1] - taus[0])
        slope_hi = dx[..., -1] / (taus[-1] - taus[-2])
        eta_tail = 1e-3
        exc_lo = eta_tail * F.softplus((taus[0] - u_surv) / eta_tail)
        exc_hi = eta_tail * F.softplus((u_surv - taus[-1]) / eta_tail)
        q_extrap = q_interp - exc_lo * slope_lo + exc_hi * slope_hi
        return w_ruin * x_ruin + (1.0 - w_ruin) * q_extrap

    def _compute_fm8_compact_and_ranks(
        self,
        p_safe: Tensor,
        row_active: Tensor,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, int]:
        """Map `p_safe` to compact `10`-slot FM-8 indices and detached within-bucket ranks."""
        compact_lut, n_bkts = _get_wave4_fm8_compact_lut(device)
        b_idx = torch.index_select(compact_lut, 0, p_safe)
        slot_ids = torch.arange(n_bkts, device=device, dtype=b_idx.dtype)
        in_bucket = (b_idx.unsqueeze(-1) == slot_ids.unsqueeze(0)) & row_active.unsqueeze(-1)
        prefix_ranks = torch.cumsum(in_bucket.to(dtype=torch.long), dim=0) - 1
        rank_in_bkt = torch.gather(prefix_ranks, 1, b_idx.unsqueeze(-1)).squeeze(-1).clamp_min(0)
        return b_idx, rank_in_bkt, n_bkts

    def _select_per_asset_qmc_draws_from_ranks_fp64(
        self,
        rank_in_bkt: Tensor,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Select per-asset within-`FM-8`-bucket uncorrelated QMC draws from precomputed ranks."""
        m_s = self.n_particles
        slot_idx = torch.remainder(rank_in_bkt, _QMC_ASSET_BANK_SLOTS)
        cycle_idx = torch.div(rank_in_bkt, _QMC_ASSET_BANK_SLOTS, rounding_mode="floor")

        # Distinct coprime bank-slot rotations + coprime particle shifts (never 0 mod M_s)
        slot_hor = torch.remainder(slot_idx + 13 * cycle_idx, _QMC_ASSET_BANK_SLOTS)
        slot_idio = torch.remainder(slot_idx + 29 * cycle_idx, _QMC_ASSET_BANK_SLOTS)
        slot_rad = torch.remainder(slot_idx + 47 * cycle_idx, _QMC_ASSET_BANK_SLOTS)

        stride_hor = _coprime_qmc_stride(m_s, 7)
        stride_idio = _coprime_qmc_stride(m_s, stride_hor + 1)
        stride_rad = _coprime_qmc_stride(m_s, stride_idio + 1)
        base_m = torch.arange(m_s, device=device, dtype=torch.long).unsqueeze(0)
        perm_hor = torch.remainder(
            base_m + torch.remainder(stride_hor * cycle_idx, m_s).unsqueeze(-1), m_s
        )
        perm_idio = torch.remainder(
            base_m + torch.remainder(stride_idio * cycle_idx, m_s).unsqueeze(-1), m_s
        )
        perm_rad = torch.remainder(
            base_m + torch.remainder(stride_rad * cycle_idx, m_s).unsqueeze(-1), m_s
        )

        z_mkt = self.qmc_z_mkt.to(device=device, dtype=torch.float64)
        hor_bank = self.qmc_z_hor_bank.to(device=device, dtype=torch.float64)
        idio_bank = self.qmc_z_idio_bank.to(device=device, dtype=torch.float64)
        rad_bank = self.qmc_z_rad_bank.to(device=device, dtype=torch.float64)

        hor_sel = torch.index_select(hor_bank, 0, slot_hor)
        idio_sel = torch.index_select(idio_bank, 0, slot_idio)
        rad_sel = torch.index_select(rad_bank, 0, slot_rad)

        z_hor = torch.gather(hor_sel, 1, perm_hor.unsqueeze(-1).expand(-1, -1, self.r_hor))
        z_idio = torch.gather(idio_sel, 1, perm_idio.unsqueeze(-1).expand(-1, -1, self.n_horizons))
        z_rad = torch.gather(rad_sel, 1, perm_rad)
        return z_mkt, z_hor, z_idio, z_rad

    def _select_per_asset_qmc_draws_fp64(
        self,
        p_safe: Tensor,
        row_active: Tensor,
        device: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Select per-asset within-`FM-8`-bucket uncorrelated QMC draws (`0` syncs, `0` bleed)."""
        _, rank_in_bkt, _ = self._compute_fm8_compact_and_ranks(p_safe, row_active, device)
        return self._select_per_asset_qmc_draws_from_ranks_fp64(rank_in_bkt, device)

    def _hed_chunk_forward_fp64(
        self,
        h_c: Tensor,
        q_c: Tensor,
        p_c: Tensor,
        r_c: Tensor,
        y_c: Tensor,
        obs_c: Tensor,
        row_act_c: Tensor,
        b_idx_c: Tensor,
        rank_c: Tensor,
        scales64: Tensor,
        cop_w_in: Tensor,
        cop_w_out: Tensor,
        *,
        valid_era_c: Tensor | None,
        n_bkts: int,
        use_cuda_fp32: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Evaluate `[B_c]` row-chunk returning `(row_crps, es_hor, sum_xi_b, sum_y_b, cnt_h_b)`."""
        b_rows = int(h_c.shape[0])
        q_count = len(self.quantile_levels)
        q64 = torch.where(
            obs_c.unsqueeze(-1),
            q_c.to(dtype=torch.float64),
            torch.zeros((b_rows, self.n_horizons, q_count), dtype=torch.float64, device=h_c.device),
        )
        p64 = torch.where(
            obs_c,
            p_c.to(dtype=torch.float64),
            torch.zeros((b_rows, self.n_horizons), dtype=torch.float64, device=h_c.device),
        )
        r64 = torch.where(
            obs_c,
            r_c.to(dtype=torch.float64),
            torch.zeros((b_rows, self.n_horizons), dtype=torch.float64, device=h_c.device),
        )
        y64 = torch.where(
            obs_c,
            y_c.to(dtype=torch.float64),
            torch.zeros((b_rows, self.n_horizons), dtype=torch.float64, device=h_c.device),
        )
        _, row_crps = self._per_row_crps_mix_fp64(q64, p64, r64, y64, obs_c, scales64)

        if use_cuda_fp32:
            h_clean32 = h_c
            if valid_era_c is not None:
                h_clean32 = torch.where(valid_era_c, h_clean32, torch.zeros_like(h_clean32))
            h_clean32 = torch.where(row_act_c.unsqueeze(-1), h_clean32, torch.zeros_like(h_clean32))
            cop_feat32 = _conic_radial_envelope_ieee_fp32(
                F.silu(_wave4_scaled_linear_fp32_out(h_clean32, cop_w_in)),
                tau=1.5,
            )
            cop_raw = _wave4_scaled_linear_fp64_out(cop_feat32, cop_w_out, use_cuda_fp32=True)
        else:
            h_clean = h_c.to(dtype=torch.float64)
            if valid_era_c is not None:
                h_clean = torch.where(valid_era_c, h_clean, torch.zeros_like(h_clean))
            h_clean = torch.where(row_act_c.unsqueeze(-1), h_clean, torch.zeros_like(h_clean))
            cop_feat = _conic_radial_envelope_fp64(
                F.silu(_wave4_scaled_linear_fp64_out(h_clean, cop_w_in, use_cuda_fp32=False)),
                tau=1.5,
            )
            cop_raw = _wave4_scaled_linear_fp64_out(cop_feat, cop_w_out, use_cuda_fp32=False)

        load_raw = cop_raw[:, :-1].reshape(b_rows, self.n_horizons, self.r_mkt + self.r_hor)
        nu_raw = cop_raw[:, -1:]

        load_norm_sq = (load_raw * load_raw).sum(dim=-1, keepdim=True)
        load_bounded = 0.95 * load_raw * torch.rsqrt(1.0 + load_norm_sq)
        b_mkt = load_bounded[:, :, : self.r_mkt]
        b_hor = load_bounded[:, :, self.r_mkt :]
        sigma_idio = torch.sqrt((1.0 - (load_bounded * load_bounded).sum(dim=-1)).clamp_min(1e-6))
        nu_df = 2.5 + F.softplus(nu_raw + 0.5)

        z_mkt_q, z_hor_q, z_idio_q, z_rad_q = self._select_per_asset_qmc_draws_from_ranks_fp64(
            rank_c, h_c.device
        )
        g_mkt = torch.einsum("nhr,mr->nmh", b_mkt, z_mkt_q)
        g_hor = torch.einsum("nhr,nmr->nmh", b_hor, z_hor_q)
        g_idio = sigma_idio.unsqueeze(1) * z_idio_q
        g_lat = g_mkt + g_hor + g_idio

        two_over_9nu = 2.0 / (9.0 * nu_df)
        wh_lin = 1.0 - two_over_9nu + z_rad_q * torch.sqrt(two_over_9nu)
        wh_pos = 0.5 * (wh_lin + torch.sqrt(wh_lin * wh_lin + 1e-4))
        rad_scale = torch.pow(wh_pos, 1.5).unsqueeze(-1)

        t_lat = g_lat / rad_scale
        u_pit = wallace_student_t_cdf_fp64(t_lat, nu_df.unsqueeze(-1))
        xi_raw = self._interpolate_smooth_particles_fp64(q64, p64, r64, u_pit)

        inv_scales = 1.0 / scales64
        obs_exp = obs_c.unsqueeze(1)
        xi_tilde = torch.where(
            obs_exp, xi_raw * inv_scales.view(1, 1, self.n_horizons), torch.zeros_like(xi_raw)
        )
        y_tilde = torch.where(
            obs_c, y64 * inv_scales.view(1, self.n_horizons), torch.zeros_like(y64)
        )

        es_horizon_row = imq_energy_score_ustat_fp64(
            xi_tilde, y_tilde, beta=self.beta, delta=self.delta, qmc_stratified=True
        )

        m_s = self.n_particles
        h_dim = self.n_horizons
        xi_flat = xi_tilde.reshape(b_rows, m_s * h_dim)
        idx_mh = b_idx_c.unsqueeze(-1).expand(b_rows, m_s * h_dim)
        idx_h = b_idx_c.unsqueeze(-1).expand(b_rows, h_dim)

        sum_xi_b = torch.zeros((n_bkts, m_s * h_dim), device=h_c.device, dtype=torch.float64)
        sum_y_b = torch.zeros((n_bkts, h_dim), device=h_c.device, dtype=torch.float64)
        cnt_h_b = torch.zeros((n_bkts, h_dim), device=h_c.device, dtype=torch.float64)

        sum_xi_b = sum_xi_b.scatter_add(0, idx_mh, xi_flat)
        sum_y_b = sum_y_b.scatter_add(0, idx_h, y_tilde)
        cnt_h_b = cnt_h_b.scatter_add(0, idx_h, obs_c.to(dtype=torch.float64))
        return row_crps, es_horizon_row, sum_xi_b, sum_y_b, cnt_h_b

    def _apply_non_cpu_fault_firewall_fp64(
        self,
        per_row: Tensor,
        total_loss: Tensor,
        fault_any: Tensor | None,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        if fault_any is not None and device.type != "cpu":
            per_row = torch.where(fault_any, torch.full_like(per_row, float("nan")), per_row)
            total_loss = torch.where(
                fault_any, torch.full_like(total_loss, float("nan")), total_loss
            )
        return (
            attach_strict_ieee_fp32_backward_guard(per_row),
            attach_strict_ieee_fp32_backward_guard(total_loss),
        )

    def _compute_per_row_and_total_fp64(
        self,
        h: Tensor,
        quantiles_log: Tensor,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        target_simple: Tensor,
        *,
        mask_valid: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        horizon_scales: Tensor | tuple[float, ...] | None = None,
        out_err_flag: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        assert_wave4_strict_ieee_fp32(
            h, quantiles_log, p_ruin, ruin_recovery_factor, target_simple, module=self
        )
        _assert_floating_input(h, "h")
        _assert_floating_input(quantiles_log, "quantiles_log")
        _assert_floating_input(p_ruin, "p_ruin")
        _assert_floating_input(ruin_recovery_factor, "ruin_recovery_factor")
        _assert_floating_input(target_simple, "target_simple")

        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(f"h must be 2D [N, {self.d_model}], got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        q_count = len(self.quantile_levels)
        if tuple(quantiles_log.shape) != (n_rows, self.n_horizons, q_count):
            raise ValueError(
                f"quantiles_log expected shape ({n_rows}, {self.n_horizons}, {q_count}), "
                f"got {tuple(quantiles_log.shape)}"
            )
        for name, ten in (
            ("p_ruin", p_ruin),
            ("ruin_recovery_factor", ruin_recovery_factor),
            ("target_simple", target_simple),
        ):
            if tuple(ten.shape) != (n_rows, self.n_horizons):
                raise ValueError(
                    f"{name} expected shape ({n_rows}, {self.n_horizons}), got {tuple(ten.shape)}"
                )

        scales64, bad_scales = self._validate_fixed_horizon_scales(
            horizon_scales, h.device, out_err_flag=out_err_flag
        )

        if fm8_partition_ids is not None:
            valid_p, p_safe, illegal_fm8 = validate_wave4_fm8_with_fault_mask(
                fm8_partition_ids, n_rows, h.device, out_err_flag=out_err_flag
            )
        else:
            valid_p = torch.ones((n_rows,), dtype=torch.bool, device=h.device)
            p_safe = torch.zeros((n_rows,), dtype=torch.long, device=h.device)
            illegal_fm8 = None

        valid_era: Tensor | None = None
        illegal_era: Tensor | None = None
        if era_tags is not None:
            tags_safe, illegal_era = validate_wave4_era_tags_with_fault_mask(
                era_tags, (n_rows, self.d_model), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags_safe >= 0
            row_has_era = valid_era.any(dim=-1)
        else:
            row_has_era = torch.ones((n_rows,), dtype=torch.bool, device=h.device)

        self.last_fm8_fault_mask = illegal_fm8.detach() if illegal_fm8 is not None else None
        self.last_era_fault_mask = illegal_era.detach() if illegal_era is not None else None
        self.last_scales_fault_mask = bad_scales.detach() if bad_scales is not None else None
        fault_parts: list[Tensor] = []
        if illegal_fm8 is not None:
            fault_parts.append(illegal_fm8.any().reshape(1))
        if illegal_era is not None:
            fault_parts.append(illegal_era.any().reshape(1))
        if bad_scales is not None:
            fault_parts.append(bad_scales.any().reshape(1))
        fault_vec = torch.cat(fault_parts, dim=0) if fault_parts else None
        fault_any = fault_vec.any() if fault_vec is not None else None
        self.last_device_fault_mask = fault_vec.detach() if fault_vec is not None else None

        if mask_valid is not None:
            if (
                not isinstance(mask_valid, Tensor)
                or mask_valid.dtype != torch.bool
                or tuple(mask_valid.shape) != (n_rows, self.n_horizons)
            ):
                raise ValueError(
                    f"mask_valid must be bool Tensor of shape ({n_rows}, {self.n_horizons})"
                )
            m_bool = mask_valid.to(device=h.device)
        else:
            m_bool = torch.ones((n_rows, self.n_horizons), dtype=torch.bool, device=h.device)

        row_gate = valid_p & row_has_era
        obs_mask = m_bool & row_gate.unsqueeze(-1)
        row_active = obs_mask.any(dim=-1)
        row_act_f = row_active.to(dtype=torch.float64)

        if not self.enabled or self.lambda_hed == 0.0:
            q64 = torch.where(
                obs_mask.unsqueeze(-1),
                quantiles_log.to(dtype=torch.float64),
                torch.zeros(
                    (n_rows, self.n_horizons, q_count), dtype=torch.float64, device=h.device
                ),
            )
            p64 = torch.where(
                obs_mask,
                p_ruin.to(dtype=torch.float64),
                torch.zeros((n_rows, self.n_horizons), dtype=torch.float64, device=h.device),
            )
            r64 = torch.where(
                obs_mask,
                ruin_recovery_factor.to(dtype=torch.float64),
                torch.zeros((n_rows, self.n_horizons), dtype=torch.float64, device=h.device),
            )
            y64 = torch.where(
                obs_mask,
                target_simple.to(dtype=torch.float64),
                torch.zeros((n_rows, self.n_horizons), dtype=torch.float64, device=h.device),
            )
            _, row_crps_off = self._per_row_crps_mix_fp64(q64, p64, r64, y64, obs_mask, scales64)
            per_row_off = row_crps_off * row_act_f
            tot_off = per_row_off.sum() / row_act_f.sum().clamp_min(1.0)
            return self._apply_non_cpu_fault_firewall_fp64(
                per_row_off, tot_off, fault_any, h.device
            )

        b_idx, rank_in_bkt, n_bkts = self._compute_fm8_compact_and_ranks(
            p_safe, row_active, h.device
        )
        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(h, self.copula_in.weight, self.w_out.weight)
        m_s = self.n_particles
        h_dim = self.n_horizons
        chunk_sz = self.row_chunk_size
        if chunk_sz is None or n_rows <= chunk_sz or h.device.type == "meta":
            row_crps, es_horizon_row, sum_xi_b, sum_y_b, cnt_h_b = self._hed_chunk_forward_fp64(
                h,
                quantiles_log,
                p_ruin,
                ruin_recovery_factor,
                target_simple,
                obs_mask,
                row_active,
                b_idx,
                rank_in_bkt,
                scales64,
                self.copula_in.weight,
                self.w_out.weight,
                valid_era_c=valid_era,
                n_bkts=n_bkts,
                use_cuda_fp32=use_cuda_fp32,
            )
        else:
            any_grad = (
                h.requires_grad
                or quantiles_log.requires_grad
                or p_ruin.requires_grad
                or ruin_recovery_factor.requires_grad
                or target_simple.requires_grad
                or self.copula_in.weight.requires_grad
                or self.w_out.weight.requires_grad
            )
            is_capturing = h.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
            use_ckpt = torch.is_grad_enabled() and any_grad and (not is_capturing)
            row_crps_parts: list[Tensor] = []
            es_hor_parts: list[Tensor] = []
            sum_xi_b = torch.zeros((n_bkts, m_s * h_dim), device=h.device, dtype=torch.float64)
            sum_y_b = torch.zeros((n_bkts, h_dim), device=h.device, dtype=torch.float64)
            cnt_h_b = torch.zeros((n_bkts, h_dim), device=h.device, dtype=torch.float64)
            for row0 in range(0, n_rows, chunk_sz):
                row1 = min(row0 + chunk_sz, n_rows)
                era_c = None if valid_era is None else valid_era[row0:row1]
                if use_ckpt:

                    def _chunk_runner(
                        hc: Tensor,
                        qc: Tensor,
                        pc: Tensor,
                        rc: Tensor,
                        yc: Tensor,
                        cw_in: Tensor,
                        cw_out: Tensor,
                        _obs: Tensor = obs_mask[row0:row1],
                        _ract: Tensor = row_active[row0:row1],
                        _bidx: Tensor = b_idx[row0:row1],
                        _rank: Tensor = rank_in_bkt[row0:row1],
                        _era: Tensor | None = era_c,
                    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
                        return self._hed_chunk_forward_fp64(
                            hc,
                            qc,
                            pc,
                            rc,
                            yc,
                            _obs,
                            _ract,
                            _bidx,
                            _rank,
                            scales64,
                            cw_in,
                            cw_out,
                            valid_era_c=_era,
                            n_bkts=n_bkts,
                            use_cuda_fp32=use_cuda_fp32,
                        )

                    rc_c, es_c, sxi_c, sy_c, cnt_c = _torch_checkpoint(
                        _chunk_runner,
                        h[row0:row1],
                        quantiles_log[row0:row1],
                        p_ruin[row0:row1],
                        ruin_recovery_factor[row0:row1],
                        target_simple[row0:row1],
                        self.copula_in.weight,
                        self.w_out.weight,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    rc_c, es_c, sxi_c, sy_c, cnt_c = self._hed_chunk_forward_fp64(
                        h[row0:row1],
                        quantiles_log[row0:row1],
                        p_ruin[row0:row1],
                        ruin_recovery_factor[row0:row1],
                        target_simple[row0:row1],
                        obs_mask[row0:row1],
                        row_active[row0:row1],
                        b_idx[row0:row1],
                        rank_in_bkt[row0:row1],
                        scales64,
                        self.copula_in.weight,
                        self.w_out.weight,
                        valid_era_c=era_c,
                        n_bkts=n_bkts,
                        use_cuda_fp32=use_cuda_fp32,
                    )
                row_crps_parts.append(rc_c)
                es_hor_parts.append(es_c)
                sum_xi_b = sum_xi_b + sxi_c
                sum_y_b = sum_y_b + sy_c
                cnt_h_b = cnt_h_b + cnt_c
            row_crps = torch.cat(row_crps_parts, dim=0)
            es_horizon_row = torch.cat(es_hor_parts, dim=0)

        cnt_h_safe = cnt_h_b.clamp_min(1.0)
        port_xi_b = sum_xi_b.reshape(n_bkts, m_s, h_dim) / cnt_h_safe.unsqueeze(1)
        port_y_b = sum_y_b / cnt_h_safe
        es_fm8_b = imq_energy_score_ustat_fp64(
            port_xi_b, port_y_b, beta=self.beta, delta=self.delta, qmc_stratified=True
        )
        es_fm8_row = torch.gather(es_fm8_b, 0, b_idx)

        per_row = (row_crps + self.lambda_hed * (es_horizon_row + 0.5 * es_fm8_row)) * row_act_f
        total_loss = per_row.sum() / row_act_f.sum().clamp_min(1.0)
        return self._apply_non_cpu_fault_firewall_fp64(per_row, total_loss, fault_any, h.device)

    def forward_per_row(
        self,
        h: Tensor,
        quantiles_log: Tensor,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        target_simple: Tensor,
        *,
        mask_valid: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        horizon_scales: Tensor | tuple[float, ...] | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Return per-row `HED-ProperLoss` `[N]` (`0.0` on inactive rows, `FM-8` isolated)."""
        per_row, _ = self._compute_per_row_and_total_fp64(
            h,
            quantiles_log,
            p_ruin,
            ruin_recovery_factor,
            target_simple,
            mask_valid=mask_valid,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            horizon_scales=horizon_scales,
            out_err_flag=out_err_flag,
        )
        return per_row

    def forward(
        self,
        h: Tensor,
        quantiles_log: Tensor,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        target_simple: Tensor,
        *,
        mask_valid: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        horizon_scales: Tensor | tuple[float, ...] | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Return active-row mean `HED-ProperLoss` scalar in `FP64` (`0` padded-row dilution)."""
        _, total_loss = self._compute_per_row_and_total_fp64(
            h,
            quantiles_log,
            p_ruin,
            ruin_recovery_factor,
            target_simple,
            mask_valid=mask_valid,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            horizon_scales=horizon_scales,
            out_err_flag=out_err_flag,
        )
        return total_loss


# ---------------------------------------------------------------------------
# INNOVATION 4: `ZeroSyncTraceBreaker` (`ZeroSync-TraceBreaker`)
# ---------------------------------------------------------------------------


def _dyadic_scale_3stage_fp64(x64: Tensor, shift: Tensor, ones_ref: Tensor) -> Tensor:
    """Apply exact `x64 * 2^shift` via 3 detached `[-358, 358]` `FP64` `ldexp` multipliers."""
    sh_a = torch.div(shift, 3, rounding_mode="trunc")
    rem = shift - sh_a
    sh_b = torch.div(rem, 2, rounding_mode="trunc")
    sh_c = rem - sh_b
    s_a = torch.ldexp(ones_ref, sh_a)
    s_b = torch.ldexp(ones_ref, sh_b)
    s_c = torch.ldexp(ones_ref, sh_c)
    return ((x64 * s_a) * s_b) * s_c


def _dyadic_scale_detached_fp64(
    x64: Tensor,
    shift: Tensor,
    ones_ref: Tensor,
    *,
    max_bwd_shift: Tensor | int = 1010,
) -> Tensor:
    """Apply `x64 * 2^shift` via 3-stage `[-358, 358]` detached `FP64` factors (`0` `ldexp` bwd).

    Preserves 0-ULP forward AND analytically exact derivatives across `[1e-303, 1.7e308]`
    (`shift <= 1010`, including `1e-40`, `1e-160`, `1e-200`, `1e-300`), capping backward cumulative
    exponent at `2^1010 < DBL_MAX` ONLY on ultra-subnormals (`5e-324`) where `1/||x|| > DBL_MAX`.
    """
    max_t = (
        max_bwd_shift
        if isinstance(max_bwd_shift, Tensor)
        else torch.full_like(shift, int(max_bwd_shift))
    )
    sh_bwd = torch.minimum(shift, max_t)
    y_diff = _dyadic_scale_3stage_fp64(x64, sh_bwd, ones_ref)
    y_exact = _dyadic_scale_3stage_fp64(x64.detach(), shift, ones_ref)
    return torch.where(shift <= max_t, y_diff, y_diff + (y_exact - y_diff.detach()))


def dyadic_spatial_kurtosis_fp64(
    values: Tensor,
    *,
    dim: int = -1,
    eps: float = 1e-12,
) -> Tensor:
    """`frexp`/3-stage-detached-`ldexp` 0-ULP spatial kurtosis safe on `[5e-324, 1e+307]`."""
    assert_wave4_strict_ieee_fp32(values)
    _assert_floating_input(values, "values")
    if values.ndim < 1 or int(values.shape[dim]) < 1:
        raise ValueError(f"values must have non-empty reduction dim, got {tuple(values.shape)}")
    eps_k = _require_pos_float(eps, "eps", allow_zero=True)

    x64 = values.to(dtype=torch.float64)
    raw_amax0 = x64.detach().abs().amax(dim=dim, keepdim=True)
    nz0 = raw_amax0 > 0.0
    ones0 = torch.ones_like(raw_amax0)
    safe_amax0 = torch.where(nz0, raw_amax0, ones0)
    _m0, exp0 = torch.frexp(safe_amax0)
    shift0 = torch.where(nz0, (-(exp0 - 1)).clamp(-1074, 1074), torch.zeros_like(exp0))
    x_clean0 = torch.where(nz0, x64, torch.zeros_like(x64))
    x_s0 = _dyadic_scale_detached_fp64(x_clean0, shift0, ones0, max_bwd_shift=1010)

    centered = x_s0 - x_s0.mean(dim=dim, keepdim=True)
    raw_amax1 = centered.detach().abs().amax(dim=dim, keepdim=True)
    nz1 = raw_amax1 > 0.0
    ones1 = torch.ones_like(raw_amax1)
    safe_amax1 = torch.where(nz1, raw_amax1, ones1)
    _m1, exp1 = torch.frexp(safe_amax1)
    shift1 = torch.where(nz1, (-(exp1 - 1)).clamp(-1074, 1074), torch.zeros_like(exp1))
    c_clean1 = torch.where(nz1, centered, torch.zeros_like(centered))
    rem_bwd = (1010 - shift0.clamp_min(0)).clamp_min(0)
    u = _dyadic_scale_detached_fp64(c_clean1, shift1, ones1, max_bwd_shift=rem_bwd)

    u_sq = u * u
    m2 = u_sq.mean(dim=dim)
    m4 = (u_sq * u_sq).mean(dim=dim)
    if eps_k > 0.0:
        # Scale eps_k by 2^{2 * (shift0 + shift1)} so m4 / (m2 + eps_scaled)^2 is 0-ULP invariant
        # across every 2^k frexp seam and smooth C^inf near constant vectors!
        tot_sh = (shift0 + shift1).squeeze(dim).clamp(-500, 500)
        eps_scaled = torch.ldexp(torch.ldexp(torch.full_like(m2, eps_k), tot_sh), tot_sh)
        denom = (m2 + eps_scaled).clamp_min(1e-300)
    else:
        denom = m2.clamp_min(1e-300)
    kurt = m4 / (denom * denom)
    zero_var = m2 <= 0.0
    out = torch.where(zero_var, torch.zeros_like(kurt), kurt)
    return attach_strict_ieee_fp32_backward_guard(out)


def pebay_4th_moment_step_fp64(
    n_prev: Tensor,
    mean_prev: Tensor,
    m2_prev: Tensor,
    m3_prev: Tensor,
    m4_prev: Tensor,
    x_val: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact 1-pass Pebay (2008) central-moment recurrence `(n, mean, M2, M3, M4)` in `FP64`."""
    assert_wave4_strict_ieee_fp32(n_prev, mean_prev, m2_prev, m3_prev, m4_prev, x_val)
    n0 = n_prev.to(dtype=torch.float64)
    mu0 = mean_prev.to(dtype=torch.float64)
    m2_0 = m2_prev.to(dtype=torch.float64)
    m3_0 = m3_prev.to(dtype=torch.float64)
    m4_0 = m4_prev.to(dtype=torch.float64)
    x64 = x_val.to(dtype=torch.float64)

    n1 = n0 + 1.0
    delta = x64 - mu0
    delta_n = delta / n1
    delta_n2 = delta_n * delta_n
    tau1 = delta * delta_n * n0

    mu1 = mu0 + delta_n
    m4_1 = (
        m4_0
        + tau1 * delta_n2 * (n1 * n1 - 3.0 * n1 + 3.0)
        + 6.0 * delta_n2 * m2_0
        - 4.0 * delta_n * m3_0
    )
    m3_1 = m3_0 + tau1 * delta_n * (n1 - 2.0) - 3.0 * delta_n * m2_0
    m2_1 = m2_0 + tau1
    return (
        attach_strict_ieee_fp32_backward_guard(n1),
        attach_strict_ieee_fp32_backward_guard(mu1),
        attach_strict_ieee_fp32_backward_guard(m2_1),
        attach_strict_ieee_fp32_backward_guard(m3_1),
        attach_strict_ieee_fp32_backward_guard(m4_1),
    )


def encode_fault_bitmask_word(
    *,
    trigger_bits: int,
    rolled_back: bool,
    family_id: str,
    organ_id: int = 0,
    offending_fm8: int = 0,
    step_tag: int = 0,
) -> int:
    """Pack a canonical 64-bit signed two's-complement `int64` fault word (Python helper)."""
    fam = assert_wave4_canonical_family(family_id)
    trigs = int(trigger_bits) & TRIP_TRIGGER_MASK
    rb_bit = BIT_STEP_ROLLED_BACK if _require_strict_bool(rolled_back, "rolled_back") else 0
    fam_bit = 1 << _FAMILY_TO_BIT_SHIFT[fam]
    org_bits = (_require_pos_int(organ_id, "organ_id", min_value=0) & 0xFF) << 21
    fm8_bits = (_require_pos_int(offending_fm8, "offending_fm8", min_value=0) & 0x7F) << 29
    step_bits = (_require_pos_int(step_tag, "step_tag", min_value=0) & 0xFFFFFFF) << 36
    u64 = (trigs | rb_bit | fam_bit | org_bits | fm8_bits | step_bits) & 0xFFFFFFFFFFFFFFFF
    return u64 - (1 << 64) if u64 >= (1 << 63) else u64


def decode_fault_bitmask(
    mask_i64: int | Tensor,
    *,
    entry_point: str = "offline_telemetry_flush",
    correlation_id: str | None = None,
) -> dict[str, Any]:
    """Structured JSON-serializable host summary exporter (MUST be called outside hot loops!)."""
    if type(entry_point) is not str or not entry_point.strip():
        raise ValueError("entry_point must be a non-empty str")
    if correlation_id is not None and (
        type(correlation_id) is not str or not correlation_id.strip()
    ):
        raise ValueError("correlation_id must be a non-empty str or None")

    if isinstance(mask_i64, Tensor):
        if mask_i64.dtype not in (*_SIGNED_INT_DTYPES, torch.uint64):
            raise TypeError(
                f"mask_i64 must be an int or scalar integer Tensor, got Tensor({mask_i64.dtype})"
            )
        if mask_i64.numel() != 1 or mask_i64.device.type == "meta":
            raise ValueError(
                "mask_i64 Tensor must contain a single scalar materialized integer value"
            )
        scalar_t = mask_i64.reshape(())
        if scalar_t.dtype == torch.uint64:
            raw_val = int(scalar_t.view(torch.int64)) & 0xFFFFFFFFFFFFFFFF
        else:
            raw_val = int(scalar_t)
    elif type(mask_i64) is not bool and isinstance(mask_i64, int):
        raw_val = int(mask_i64)
    else:
        raise TypeError(
            f"mask_i64 must be an int or scalar integer Tensor, got {type(mask_i64).__name__}"
        )

    if raw_val < -(1 << 63) or raw_val >= (1 << 64):
        raise ValueError(f"mask_i64={raw_val} out of 64-bit integer range")

    u64 = raw_val & 0xFFFFFFFFFFFFFFFF
    s64 = u64 - (1 << 64) if u64 >= (1 << 63) else u64

    trig_mask = u64 & TRIP_TRIGGER_MASK
    trigger_names = [name for bit, name in _TRIGGER_BIT_SPECS if (trig_mask & bit) != 0]
    rolled_back = bool((u64 & BIT_STEP_ROLLED_BACK) != 0)
    tripped = bool(trig_mask != 0 or rolled_back)

    families = [fam for fam, shift in _FAMILY_TO_BIT_SHIFT.items() if ((u64 >> shift) & 0x1) != 0]
    organ_id = int((u64 >> 21) & 0xFF)
    offending_fm8 = int((u64 >> 29) & 0x7F)
    step_tag = int((u64 >> 36) & 0xFFFFFFF)

    return {
        "event": "wave4_zerosync_tracebreaker_summary",
        "severity": "error" if tripped else "info",
        "entry_point": entry_point,
        "correlation_id": correlation_id,
        "raw_uint64": u64,
        "raw_int64": s64,
        "hex_uint64": f"0x{u64:016x}",
        "tripped": tripped,
        "step_rolled_back": rolled_back,
        "trigger_mask": trig_mask,
        "trigger_names": trigger_names,
        "families": families,
        "organ_id": organ_id,
        "offending_fm8_code": offending_fm8,
        "step_tag": step_tag,
    }


class ZeroSyncTraceBreaker(nn.Module):
    """On-Device 64-Bit Fault-Bitmask Telemetry, Pebay Kurtosis Breaker & Atomic Rollback.

    Provides:
    1. `guarded_adamw_step(...)`: `0`-host-sync `CUDAGraph`-safe parameter & optimizer moment
       update with dyadic spatial kurtosis stealth-SDC detection, counterfactually frozen 1-pass
       Pebay running kurtosis, 64-bit provenance bitmask latching, and atomic `torch.where`
       step rollback (`0.000e+00` weight and moment corruption).
    2. `forward(h, ...)`: Differentiable in-graph `C^inf` `Single-Zero` kurtosis-trust residual
       gate (`FP64 gradcheck=True` across `F1..F5`).
    """

    def __init__(
        self,
        family_id: str = "F1",
        d_model: int = 128,
        *,
        organ_id: int = 1,
        warmup_steps: int = 16,
        spatial_kurt_threshold: float = 25.0,
        temporal_kurt_threshold: float = 25.0,
        z_threshold: float = 6.0,
        spam_momentum_decay: float = 0.5,
        max_consecutive_rollbacks: int = 8,
        f2_radius_tol: float = 1e-6,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.family_id, self.d_model = _validate_family_and_dim(family_id, d_model)
        self.organ_id = _require_pos_int(organ_id, "organ_id", min_value=0) & 0xFF
        self.warmup_steps = _require_pos_int(warmup_steps, "warmup_steps", min_value=2)
        self.spatial_kurt_threshold = _require_pos_float(
            spatial_kurt_threshold, "spatial_kurt_threshold"
        )
        self.temporal_kurt_threshold = _require_pos_float(
            temporal_kurt_threshold, "temporal_kurt_threshold"
        )
        self.z_threshold = _require_pos_float(z_threshold, "z_threshold")
        self.spam_momentum_decay = _require_pos_float(
            spam_momentum_decay, "spam_momentum_decay", allow_zero=True
        )
        if self.spam_momentum_decay > 1.0:
            raise ValueError(
                f"spam_momentum_decay must lie in [0.0, 1.0], got {self.spam_momentum_decay}"
            )
        self.max_consecutive_rollbacks = _require_pos_int(
            max_consecutive_rollbacks, "max_consecutive_rollbacks", min_value=1
        )
        self.f2_radius_tol = _require_pos_float(f2_radius_tol, "f2_radius_tol")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.margin_bias = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=4401)
        nn.init.zeros_(self.w_out.weight)

        self.register_buffer("fault_bitmask", torch.zeros((), dtype=torch.int64))
        self.register_buffer("pebay_n", torch.zeros((), dtype=torch.float64))
        self.register_buffer("pebay_mean", torch.zeros((), dtype=torch.float64))
        self.register_buffer("pebay_m2", torch.zeros((), dtype=torch.float64))
        self.register_buffer("pebay_m3", torch.zeros((), dtype=torch.float64))
        self.register_buffer("pebay_m4", torch.zeros((), dtype=torch.float64))
        self.register_buffer("consecutive_rollbacks", torch.zeros((), dtype=torch.int64))
        self.register_buffer("total_rollbacks", torch.zeros((), dtype=torch.int64))
        self.register_buffer("lr_backoff_scale", torch.ones((), dtype=torch.float64))

        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def _apply(self, fn: Any, recurse: bool = True) -> ZeroSyncTraceBreaker:
        super()._apply(fn, recurse=recurse)
        # Preserve exact FP64 accumulator precision on Pebay moments when `.float()` is called,
        # without masking reduced-precision (`fp16`/`bf16`) `#1934` violations.
        for bname in (
            "pebay_n",
            "pebay_mean",
            "pebay_m2",
            "pebay_m3",
            "pebay_m4",
            "lr_backoff_scale",
        ):
            buf = self._buffers.get(bname)
            if isinstance(buf, Tensor) and buf.dtype == torch.float32:
                self._buffers[bname] = buf.to(dtype=torch.float64)
        return self

    def reset_fault_state(self) -> None:
        """Reset cumulative fault bitmask, Pebay running moments, and rollback counters."""
        with torch.no_grad():
            self.fault_bitmask.zero_()
            self.pebay_n.zero_()
            self.pebay_mean.zero_()
            self.pebay_m2.zero_()
            self.pebay_m3.zero_()
            self.pebay_m4.zero_()
            self.consecutive_rollbacks.zero_()
            self.total_rollbacks.zero_()
            self.lr_backoff_scale.fill_(1.0)

    def _flag_bit(self, cond_bool: Tensor, bit_const: int) -> Tensor:
        return cond_bool.any().to(dtype=torch.int64) * int(bit_const)

    def guarded_adamw_step(
        self,
        param: Tensor,
        grad: Tensor,
        exp_avg: Tensor,
        exp_avg_sq: Tensor,
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        step_idx: int = 1,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        activations: Tensor | None = None,
        quantiles_log: Tensor | None = None,
        p_ruin: Tensor | None = None,
        loss_val: Tensor | None = None,
        f2_input_pairs: Tensor | None = None,
        f2_output_pairs: Tensor | None = None,
        certified_lip: Tensor | None = None,
        target_lip: float | None = None,
        precision_fault: Tensor | bool | None = None,
        strict_ieee_check: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Execute a `0`-sync kurtosis-guarded AdamW step with atomic `torch.where` rollback."""
        strict_ieee = _require_strict_bool(strict_ieee_check, "strict_ieee_check")
        for label, ten in (
            ("param", param),
            ("grad", grad),
            ("exp_avg", exp_avg),
            ("exp_avg_sq", exp_avg_sq),
        ):
            if not isinstance(ten, Tensor) or not ten.is_floating_point():
                raise TypeError(f"{label} must be a floating-point torch.Tensor")

        soft_precision_violation = False
        if strict_ieee:
            assert_wave4_strict_ieee_fp32(
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                activations,
                quantiles_log,
                p_ruin,
                loss_val,
                f2_input_pairs,
                f2_output_pairs,
                certified_lip,
                module=self,
            )
            _assert_floating_input(param, "param")
            _assert_floating_input(grad, "grad")
            _assert_floating_input(exp_avg, "exp_avg")
            _assert_floating_input(exp_avg_sq, "exp_avg_sq")
        else:
            try:
                assert_wave4_strict_ieee_fp32(
                    param,
                    grad,
                    exp_avg,
                    exp_avg_sq,
                    activations,
                    quantiles_log,
                    p_ruin,
                    loss_val,
                    f2_input_pairs,
                    f2_output_pairs,
                    certified_lip,
                    module=self,
                )
            except (TypeError, RuntimeError):
                soft_precision_violation = True

        if (
            param.shape != grad.shape
            or param.shape != exp_avg.shape
            or param.shape != exp_avg_sq.shape
        ):
            raise ValueError("param, grad, exp_avg, and exp_avg_sq must share identical shapes")

        lr_f = _require_pos_float(lr, "lr")
        eps_f = _require_pos_float(eps, "eps")
        wd_f = _require_pos_float(weight_decay, "weight_decay", allow_zero=True)
        step_i = _require_pos_int(step_idx, "step_idx", min_value=1)
        if not isinstance(betas, (tuple, list)) or len(betas) != 2:
            raise ValueError("betas must be a 2-tuple (beta1, beta2) in [0.0, 1.0)")
        if (
            type(betas[0]) is bool
            or type(betas[1]) is bool
            or not isinstance(betas[0], (int, float))
            or not isinstance(betas[1], (int, float))
        ):
            raise TypeError("betas elements must be real floats in [0.0, 1.0)")
        b1, b2 = float(betas[0]), float(betas[1])
        if not (math.isfinite(b1) and 0.0 <= b1 < 1.0 and math.isfinite(b2) and 0.0 <= b2 < 1.0):
            raise ValueError(f"betas must satisfy 0.0 <= beta1, beta2 < 1.0, got {betas!r}")

        dev = param.device
        orig_dtype = param.dtype
        word = torch.zeros((), dtype=torch.int64, device=dev)
        offending_fm8 = torch.zeros((), dtype=torch.int64, device=dev)

        if soft_precision_violation:
            word = word | int(BIT_PRECISION_1934)
        if precision_fault is not None:
            if isinstance(precision_fault, Tensor):
                if precision_fault.dtype != torch.bool:
                    raise TypeError("precision_fault Tensor must have dtype torch.bool")
                word = word | self._flag_bit(precision_fault.to(device=dev), BIT_PRECISION_1934)
            else:
                pf_bool = _require_strict_bool(precision_fault, "precision_fault")
                if pf_bool:
                    word = word | int(BIT_PRECISION_1934)

        # 1. Finiteness & Contract Bit Checks (Bits 0..10 and Bit 14)
        grad_nonfinite = ~torch.isfinite(grad)
        word = word | self._flag_bit(grad_nonfinite, BIT_NONFINITE_GRAD)

        g_clean64 = torch.where(
            grad_nonfinite,
            torch.zeros_like(grad, dtype=torch.float64),
            grad.to(dtype=torch.float64),
        )

        if activations is not None:
            act_nonfinite = ~torch.isfinite(activations)
            word = word | self._flag_bit(act_nonfinite, BIT_NONFINITE_ACT)
            if int(activations.numel()) > 0:
                act_abs_max = torch.where(
                    act_nonfinite,
                    torch.ones_like(activations, dtype=torch.float64),
                    activations.to(dtype=torch.float64).abs(),
                ).amax()
                word = word | self._flag_bit(act_abs_max < 1e-38, BIT_SUBNORMAL_COLLAPSE)

        if loss_val is not None:
            word = word | self._flag_bit(~torch.isfinite(loss_val), BIT_LOSS_SPIKE)

        if fm8_partition_ids is not None:
            if fm8_partition_ids.dtype not in _SIGNED_INT_DTYPES or fm8_partition_ids.ndim != 1:
                raise TypeError("fm8_partition_ids must be a 1D signed integer Tensor")
            part = fm8_partition_ids.to(device=dev, dtype=torch.long)
            _, _, legal_bool = _get_wave4_fm8_luts(dev)
            _, _, illegal_fm8_mask = _compute_wave4_fm8_non_cpu_masks(part, legal_bool)
            word = word | self._flag_bit(illegal_fm8_mask, BIT_ILLEGAL_FM8)
            if int(part.numel()) > 0:
                in_code_band = (part >= 1) & (part < _ILLEGAL_FM8_OOB_SENTINEL)
                encoded_codes = torch.where(
                    in_code_band,
                    part.to(dtype=torch.int64),
                    torch.full_like(part, _ILLEGAL_FM8_OOB_SENTINEL, dtype=torch.int64),
                )
                n_part = int(part.numel())
                pos_idx = torch.arange(n_part, device=dev, dtype=torch.long)
                first_pos = torch.where(
                    illegal_fm8_mask, pos_idx, torch.full_like(pos_idx, n_part)
                ).amin()
                first_code = torch.index_select(
                    encoded_codes, 0, first_pos.clamp_max(n_part - 1).reshape(1)
                ).reshape(())
                offending_fm8 = torch.where(
                    illegal_fm8_mask.any(), first_code, torch.zeros_like(first_code)
                )

        if era_tags is not None:
            if era_tags.dtype not in _SIGNED_INT_DTYPES:
                raise TypeError("era_tags must be a signed integer Tensor")
            tags = era_tags.to(device=dev, dtype=torch.long)
            _, illegal_era_mask = _compute_wave4_era_non_cpu_masks(tags)
            word = word | self._flag_bit(illegal_era_mask, BIT_ILLEGAL_ERATAG)
            if activations is not None:
                if activations.shape != tags.shape:
                    raise ValueError(
                        f"activations shape must match era_tags shape {tuple(tags.shape)}, "
                        f"got {tuple(activations.shape)}"
                    )
                leak_mask = (tags == -1) & ((activations != 0.0) | (~torch.isfinite(activations)))
                word = word | self._flag_bit(leak_mask, BIT_ERATAG_ABSENT_LEAK)

        if quantiles_log is not None:
            if quantiles_log.ndim < 1 or int(quantiles_log.shape[-1]) < 2:
                raise ValueError(
                    "quantiles_log must have ndim >= 1 and last dim >= 2, "
                    f"got {tuple(quantiles_log.shape)}"
                )
            q_cross = quantiles_log[..., 1:] < quantiles_log[..., :-1]
            word = word | self._flag_bit(q_cross, BIT_QUANTILE_CROSSING)

        if p_ruin is not None:
            p_oob = (~torch.isfinite(p_ruin)) | (p_ruin < 0.0) | (p_ruin > 1.0)
            word = word | self._flag_bit(p_oob, BIT_PROB_BOUNDS)

        if (f2_input_pairs is None) != (f2_output_pairs is None):
            raise ValueError(
                "f2_input_pairs and f2_output_pairs must both be provided or both be None"
            )
        if f2_input_pairs is not None and f2_output_pairs is not None:
            if f2_input_pairs.shape != f2_output_pairs.shape:
                raise ValueError(
                    "f2_input_pairs and f2_output_pairs must match shape, "
                    f"got {tuple(f2_input_pairs.shape)} vs {tuple(f2_output_pairs.shape)}"
                )
            d_f2 = int(f2_input_pairs.shape[-1]) if f2_input_pairs.ndim >= 1 else 0
            if d_f2 < 1:
                raise ValueError(
                    f"f2_input_pairs last dim must be >= 1, got {tuple(f2_input_pairs.shape)}"
                )
            if self.family_id == "F2":
                n_p = d_f2 // 2
                if n_p > 0:
                    d_ev = 2 * n_p
                    in_p = f2_input_pairs[..., :d_ev].to(dtype=torch.float64).reshape(-1, n_p, 2)
                    out_p = f2_output_pairs[..., :d_ev].to(dtype=torch.float64).reshape(-1, n_p, 2)
                    r_in = torch.hypot(in_p[..., 0], in_p[..., 1])
                    r_out = torch.hypot(out_p[..., 0], out_p[..., 1])
                    r_scale = torch.maximum(r_in.detach(), r_out.detach()).clamp_min(1.0)
                    drift_bad = (
                        (~torch.isfinite(r_in))
                        | (~torch.isfinite(r_out))
                        | ((r_out - r_in).abs() > self.f2_radius_tol * r_scale)
                    )
                    word = word | self._flag_bit(drift_bad, BIT_F2_SO2_DRIFT)
                if d_f2 % 2 == 1:
                    in_t = f2_input_pairs[..., -1].to(dtype=torch.float64)
                    out_t = f2_output_pairs[..., -1].to(dtype=torch.float64)
                    t_scale = torch.maximum(in_t.detach().abs(), out_t.detach().abs()).clamp_min(
                        1.0
                    )
                    tail_bad = (
                        (~torch.isfinite(in_t))
                        | (~torch.isfinite(out_t))
                        | ((out_t - in_t).abs() > self.f2_radius_tol * t_scale)
                    )
                    word = word | self._flag_bit(tail_bad, BIT_F2_SO2_DRIFT)

        if (certified_lip is None) != (target_lip is None):
            raise ValueError("certified_lip and target_lip must both be provided or both be None")
        if certified_lip is not None and target_lip is not None:
            t_lip = _require_pos_float(target_lip, "target_lip")
            word = word | self._flag_bit(
                certified_lip.to(dtype=torch.float64) > t_lip, BIT_LIPSCHITZ_BREACH
            )

        # 2. Spatial 4th-Moment Kurtosis Stealth-SDC Detector (Bit 12)
        flat_g = g_clean64.reshape(-1)
        if int(flat_g.numel()) >= 16 and not soft_precision_violation:
            kurt_sp = dyadic_spatial_kurtosis_fp64(flat_g, dim=0, eps=1e-18)
            word = word | self._flag_bit(
                kurt_sp > self.spatial_kurt_threshold, BIT_GRAD_SPATIAL_KURT
            )

        # 3. 1-Pass Pebay Running Kurtosis & Log-L2 Z-Score Detector (Bits 11 & 13)
        if int(flat_g.numel()) > 0:
            g_amax = flat_g.detach().abs().amax().clamp_min(1e-150)
            g_norm = g_amax * torch.sqrt(((flat_g / g_amax) ** 2).sum())
        else:
            g_norm = torch.zeros((), dtype=torch.float64, device=dev)
        x_obs = torch.log(g_norm + 1e-30)

        peb_n64 = self.pebay_n.to(dtype=torch.float64)
        peb_mu64 = self.pebay_mean.to(dtype=torch.float64)
        peb_m2_64 = self.pebay_m2.to(dtype=torch.float64)
        peb_m3_64 = self.pebay_m3.to(dtype=torch.float64)
        peb_m4_64 = self.pebay_m4.to(dtype=torch.float64)
        lr_scale64 = self.lr_backoff_scale.to(dtype=torch.float64)

        if soft_precision_violation:
            n_cand, mu_cand, m2_cand, m3_cand, m4_cand = (
                peb_n64,
                peb_mu64,
                peb_m2_64,
                peb_m3_64,
                peb_m4_64,
            )
        else:
            n_cand, mu_cand, m2_cand, m3_cand, m4_cand = pebay_4th_moment_step_fp64(
                peb_n64,
                peb_mu64,
                peb_m2_64,
                peb_m3_64,
                peb_m4_64,
                x_obs,
            )
        warmed_up = peb_n64 >= float(self.warmup_steps)
        prev_var = peb_m2_64 / (peb_n64 - 1.0).clamp_min(1.0)
        prev_std = torch.sqrt(prev_var + 1e-8)
        z_l2 = (x_obs - peb_mu64) / prev_std
        word = word | self._flag_bit(warmed_up & (z_l2 > self.z_threshold), BIT_GRAD_L2_ZSPIKE)

        kurt_temp = (n_cand * m4_cand) / ((m2_cand + 1e-12) ** 2)
        temp_spike = warmed_up & (z_l2 > 3.0) & (kurt_temp > self.temporal_kurt_threshold)
        word = word | self._flag_bit(temp_spike, BIT_GRAD_TEMPORAL_KURT)

        # Stage candidate optimizer update in FP64 -> target dtype BEFORE committing state so
        # target-dtype overflow (e.g. float32 v_next at grad=1e35) trips BIT_NONFINITE_GRAD!
        w64 = param.to(dtype=torch.float64)
        m64 = exp_avg.to(dtype=torch.float64)
        v64 = exp_avg_sq.to(dtype=torch.float64)

        m_cand = b1 * m64 + (1.0 - b1) * g_clean64
        v_cand = b2 * v64 + (1.0 - b2) * (g_clean64 * g_clean64)
        bc1 = 1.0 - (b1**step_i)
        bc2 = 1.0 - (b2**step_i)
        m_hat = m_cand / bc1
        v_hat = v_cand / bc2
        eff_lr = lr_f * lr_scale64
        w_cand = w64 * (1.0 - eff_lr * wd_f) - eff_lr * (m_hat / (torch.sqrt(v_hat) + eps_f))

        w_cand_out = w_cand.to(dtype=orig_dtype)
        m_cand_out = m_cand.to(dtype=orig_dtype)
        v_cand_out = v_cand.to(dtype=orig_dtype)
        if int(param.numel()) > 0:
            cast_nonfinite = (
                (~torch.isfinite(w_cand_out).all())
                | (~torch.isfinite(m_cand_out).all())
                | (~torch.isfinite(v_cand_out).all())
            )
            word = word | self._flag_bit(cast_nonfinite, BIT_NONFINITE_GRAD)

        # 4. Atomic Provenance Latch, Counterfactual Pebay Freeze & Optimizer Rollback (0 syncs!)
        trip = (word & TRIP_TRIGGER_MASK) != 0
        rb_flag = trip.to(dtype=torch.int64) * BIT_STEP_ROLLED_BACK
        fam_flag = 1 << _FAMILY_TO_BIT_SHIFT[self.family_id]
        org_flag = int(self.organ_id) << 21
        fm8_flag = (offending_fm8 & 0x7F) << 29
        step_flag = (int(step_i) & 0xFFFFFFF) << 36
        meta_word = torch.where(
            trip,
            word | rb_flag | fam_flag | org_flag | fm8_flag | step_flag,
            torch.zeros_like(word),
        )

        with torch.no_grad():
            # Bitwise-OR sticky flags/family bits (0..20); preserve FIRST non-zero organ_id &
            # offending_fm8 integer slots without bitwise-OR corruption; update step_tag cleanly.
            sticky_bits = (self.fault_bitmask & 0x1FFFFF) | (meta_word & 0x1FFFFF)
            prev_org = (self.fault_bitmask >> 21) & 0xFF
            cur_org = torch.full_like(prev_org, int(self.organ_id))
            next_org = torch.where(prev_org == 0, cur_org, prev_org)
            prev_fm8 = (self.fault_bitmask >> 29) & 0x7F
            cur_fm8 = offending_fm8 & 0x7F
            next_fm8 = torch.where(prev_fm8 == 0, cur_fm8, prev_fm8)
            merged_word = sticky_bits | (next_org << 21) | (next_fm8 << 29) | step_flag
            new_full = torch.where(trip, merged_word, self.fault_bitmask)
            self.fault_bitmask.copy_(new_full)

            cand_consec = torch.where(
                trip, self.consecutive_rollbacks + 1, torch.zeros_like(self.consecutive_rollbacks)
            )
            self.total_rollbacks.copy_(self.total_rollbacks + trip.to(dtype=torch.int64))

            hard_fault = (word & HARD_CONTRACT_TRIGGER_MASK) != 0
            stat_reanchor = trip & (~hard_fault) & (cand_consec > self.max_consecutive_rollbacks)

            next_lr_scale = torch.where(stat_reanchor, 0.5 * lr_scale64, lr_scale64)
            self.lr_backoff_scale.copy_(next_lr_scale.to(dtype=self.lr_backoff_scale.dtype))
            self.consecutive_rollbacks.copy_(
                torch.where(stat_reanchor, torch.zeros_like(cand_consec), cand_consec)
            )

            next_n = torch.where(trip, peb_n64, n_cand)
            next_mu = torch.where(stat_reanchor, x_obs, torch.where(trip, peb_mu64, mu_cand))
            next_m2 = torch.where(trip, peb_m2_64, m2_cand)
            next_m3 = torch.where(
                stat_reanchor,
                torch.zeros_like(peb_m3_64),
                torch.where(trip, peb_m3_64, m3_cand),
            )
            next_m4 = torch.where(
                stat_reanchor,
                torch.zeros_like(peb_m4_64),
                torch.where(trip, peb_m4_64, m4_cand),
            )
            self.pebay_n.copy_(next_n.to(dtype=self.pebay_n.dtype))
            self.pebay_mean.copy_(next_mu.to(dtype=self.pebay_mean.dtype))
            self.pebay_m2.copy_(next_m2.to(dtype=self.pebay_m2.dtype))
            self.pebay_m3.copy_(next_m3.to(dtype=self.pebay_m3.dtype))
            self.pebay_m4.copy_(next_m4.to(dtype=self.pebay_m4.dtype))

        m_decayed_out = (self.spam_momentum_decay * m64).to(dtype=orig_dtype)
        w_next = torch.where(trip, param, w_cand_out)
        m_next = torch.where(trip, m_decayed_out, m_cand_out)
        v_next = torch.where(trip, exp_avg_sq, v_cand_out)
        return w_next, m_next, v_next, meta_word

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        assert_wave4_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim < 2 or int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"ZeroSyncTraceBreaker expected [..., {self.d_model}] (ndim >= 2), "
                f"got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        orig_shape = h.shape
        orig_dtype = h.dtype
        n_lead = int(h.shape[0])

        valid_p: Tensor | None = None
        illegal_fm8: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p, _, illegal_fm8 = validate_wave4_fm8_with_fault_mask(
                fm8_partition_ids, n_lead, h.device, out_err_flag=out_err_flag
            )

        valid_era: Tensor | None = None
        illegal_era: Tensor | None = None
        if era_tags is not None:
            tags_safe, illegal_era = validate_wave4_era_tags_with_fault_mask(
                era_tags, tuple(orig_shape), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags_safe >= 0

        self.last_fm8_fault_mask = illegal_fm8.detach() if illegal_fm8 is not None else None
        self.last_era_fault_mask = illegal_era.detach() if illegal_era is not None else None
        combined_fault: Tensor | None = None
        if illegal_fm8 is not None:
            combined_fault = illegal_fm8.view(n_lead, *([1] * (h.ndim - 1))).expand(orig_shape)
        if illegal_era is not None:
            combined_fault = (
                illegal_era if combined_fault is None else (combined_fault | illegal_era)
            )
        self.last_device_fault_mask = (
            combined_fault.detach() if combined_fault is not None else None
        )

        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(h, self.w_in.weight, self.w_out.weight)
        if use_cuda_fp32:
            h_clean32 = h
            if valid_era is not None:
                h_clean32 = torch.where(valid_era, h_clean32, torch.zeros_like(h_clean32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                h_clean32 = torch.where(v_view, h_clean32, torch.zeros_like(h_clean32))

            u_feat32 = _wave4_scaled_linear_fp32_out(h_clean32, self.w_in.weight)
            u_det32 = u_feat32.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            u_det64 = u_det32.to(dtype=torch.float64)
            inv_u_det64 = 1.0 / u_det64
            inv_u_det2 = inv_u_det64 * inv_u_det64
            u_s32 = u_feat32 / u_det32
            u_c32 = u_s32 - u_s32.mean(dim=-1, keepdim=True)
            u_c2_32 = u_c32 * u_c32
            m2_s = u_c2_32.mean(dim=-1, keepdim=True, dtype=torch.float64)
            m4_s = (u_c2_32 * u_c2_32).mean(dim=-1, keepdim=True, dtype=torch.float64)
            e2_s = (u_s32 * u_s32).mean(dim=-1, keepdim=True, dtype=torch.float64)
            denom_s = (m2_s + 1e-4 * (inv_u_det2 + e2_s)).clamp_min(1e-300)
            kurt_row = m4_s / (denom_s * denom_s)
            energy_log = 2.0 * torch.log(u_det64) + torch.log(
                (e2_s + 1e-4 * inv_u_det2).clamp_min(1e-300)
            )
            severity = torch.logaddexp((kurt_row - 3.0) * 0.25, energy_log / 3.0)
            alpha_cb32 = torch.sigmoid(self.margin_bias.to(dtype=torch.float64) - severity).to(
                dtype=torch.float32
            )

            gated_u32 = alpha_cb32 * _conic_radial_envelope_ieee_fp32(u_feat32, tau=1.5)
            raw_delta32 = _wave4_scaled_linear_fp32_out(gated_u32, self.w_out.weight)
            if self.family_id == "F2":
                pair_angles = _extract_f2_pair_angles_fp64(raw_delta32.to(dtype=torch.float64))
                out32 = f2_governed_so2_phase_retract(
                    h_clean32, pair_angles, tau_bound=1.5 * math.sqrt(float(self.d_model))
                )
            else:
                out32 = h_clean32 + raw_delta32

            if valid_era is not None:
                out32 = torch.where(valid_era, out32, torch.zeros_like(out32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                out32 = torch.where(v_view, out32, torch.zeros_like(out32))
            if combined_fault is not None and h.device.type != "cpu":
                out32 = torch.where(
                    combined_fault.any(), torch.full_like(out32, float("nan")), out32
                )
            return attach_strict_ieee_fp32_backward_guard(out32)

        h_clean = h.to(dtype=torch.float64)
        if valid_era is not None:
            h_clean = torch.where(valid_era, h_clean, torch.zeros_like(h_clean))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            h_clean = torch.where(v_view, h_clean, torch.zeros_like(h_clean))

        u_feat = _wave4_scaled_linear_fp64_out(h_clean, self.w_in.weight, use_cuda_fp32=False)
        # Smooth C^inf frexp-free relative-energy kurtosis gate (0 2^k seams, 0 constant-row blowup)
        u_det = u_feat.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        inv_u_det = 1.0 / u_det
        inv_u_det2 = inv_u_det * inv_u_det
        u_s = u_feat * inv_u_det
        u_c = u_s - u_s.mean(dim=-1, keepdim=True)
        u_c2 = u_c * u_c
        m2_s = u_c2.mean(dim=-1, keepdim=True)
        m4_s = (u_c2 * u_c2).mean(dim=-1, keepdim=True)
        e2_s = (u_s * u_s).mean(dim=-1, keepdim=True)
        denom_s = (m2_s + 1e-4 * (inv_u_det2 + e2_s)).clamp_min(1e-300)
        kurt_row = m4_s / (denom_s * denom_s)
        energy_log = 2.0 * torch.log(u_det) + torch.log(
            (e2_s + 1e-4 * inv_u_det2).clamp_min(1e-300)
        )
        severity = torch.logaddexp((kurt_row - 3.0) * 0.25, energy_log / 3.0)
        alpha_cb = torch.sigmoid(self.margin_bias.to(dtype=torch.float64) - severity)

        gated_u = alpha_cb * _conic_radial_envelope_fp64(u_feat, tau=1.5)
        raw_delta = _wave4_scaled_linear_fp64_out(gated_u, self.w_out.weight, use_cuda_fp32=False)

        if self.family_id == "F2":
            pair_angles = _extract_f2_pair_angles_fp64(raw_delta)
            out64 = f2_governed_so2_phase_retract(
                h_clean, pair_angles, tau_bound=1.5 * math.sqrt(float(self.d_model))
            )
        else:
            out64 = h_clean + raw_delta

        if valid_era is not None:
            out64 = torch.where(valid_era, out64, torch.zeros_like(out64))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            out64 = torch.where(v_view, out64, torch.zeros_like(out64))
        if combined_fault is not None and h.device.type != "cpu":
            out64 = torch.where(combined_fault.any(), torch.full_like(out64, float("nan")), out64)
        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))


# ---------------------------------------------------------------------------
# PILLAR 5: Unified 5-Family Suite (`V15Wave4Config`, `V15Wave4LossAndTraceSuite`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V15Wave4Config:
    """Immutable configuration for `V15Wave4LossAndTraceSuite` (`F1`–`F5`)."""

    d_model: int = 128
    dlr_rank: int = 8
    n_organs: int = 4
    l_trunk: float = 2.0
    l_head: float = 1.5
    n_horizons: int = 10
    n_particles: int = 32
    hed_beta: float = 0.85
    hed_delta: float = 0.20
    lambda_hed: float = 0.50
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_pos_int(self.d_model, "d_model", min_value=1)
        _require_pos_int(self.dlr_rank, "dlr_rank", min_value=1)
        _require_pos_int(self.n_organs, "n_organs", min_value=1)
        lt = _require_pos_float(self.l_trunk, "l_trunk")
        if lt <= 1.0:
            raise ValueError(f"l_trunk must be > 1.0, got {self.l_trunk}")
        _require_pos_float(self.l_head, "l_head")
        _require_pos_int(self.n_horizons, "n_horizons", min_value=1)
        _require_pos_int(self.n_particles, "n_particles", min_value=4)
        if type(self.hed_beta) is bool or not isinstance(self.hed_beta, (int, float)):
            raise TypeError(f"hed_beta must be a real float, got {type(self.hed_beta).__name__}")
        hb = float(self.hed_beta)
        if not math.isfinite(hb) or not (0.0 < hb < 2.0):
            raise ValueError(f"hed_beta must lie strictly in (0.0, 2.0), got {self.hed_beta!r}")
        _require_pos_float(self.hed_delta, "hed_delta")
        _require_pos_float(self.lambda_hed, "lambda_hed", allow_zero=True)
        _require_strict_bool(self.enabled, "enabled")


class V15Wave4LossAndTraceSuite(nn.Module):
    """Top-Level Unified Wave-4 Geometry, Proper Loss & Zero-Sync Trace-Breaker (`F1`–`F5`)."""

    def __init__(
        self,
        family_id: str,
        d_model: int = 128,
        config: V15Wave4Config | None = None,
        *,
        enabled: bool | None = None,
    ) -> None:
        super().__init__()
        self.family_id, d_eff = _validate_family_and_dim(family_id, d_model)
        if config is None:
            en_eff = True if enabled is None else _require_strict_bool(enabled, "enabled")
            cfg = V15Wave4Config(d_model=d_eff, enabled=en_eff)
        else:
            if not isinstance(config, V15Wave4Config):
                raise TypeError(
                    f"config must be V15Wave4Config or None, got {type(config).__name__}"
                )
            en_eff = config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
            cfg = V15Wave4Config(
                d_model=d_eff,
                dlr_rank=min(config.dlr_rank, d_eff),
                n_organs=config.n_organs,
                l_trunk=config.l_trunk,
                l_head=config.l_head,
                n_horizons=config.n_horizons,
                n_particles=config.n_particles,
                hed_beta=config.hed_beta,
                hed_delta=config.hed_delta,
                lambda_hed=config.lambda_hed,
                enabled=en_eff,
            )

        self.config = cfg
        self.d_model = d_eff
        self.enabled: bool = cfg.enabled

        gov_mode: Literal["conic_residual", "conic_swiglu"] = (
            "conic_swiglu" if self.family_id in ("F2", "F4") else "conic_residual"
        )
        self.ig_dlr_head = IGDLRHeadPreconditioner(
            self.family_id,
            d_eff,
            rank=min(cfg.dlr_rank, d_eff),
            enabled=cfg.enabled,
        )
        self.speclip_governor = SpecLipCompGovernor(
            self.family_id,
            d_eff,
            n_organs=cfg.n_organs,
            l_trunk=cfg.l_trunk,
            l_head=cfg.l_head,
            mode=gov_mode,
            enabled=cfg.enabled,
        )
        self.hed_loss = HEDProperLoss(
            d_eff,
            n_horizons=cfg.n_horizons,
            n_particles=cfg.n_particles,
            beta=cfg.hed_beta,
            delta=cfg.hed_delta,
            lambda_hed=cfg.lambda_hed,
            enabled=cfg.enabled,
        )
        self.trace_breaker = ZeroSyncTraceBreaker(
            self.family_id,
            d_eff,
            organ_id=CANONICAL_FIVE_FAMILIES.index(self.family_id) + 1,
            enabled=cfg.enabled,
        )

        # Parallel Single-Zero trunk bridge ensuring live step-0 dL/d(self.w_out.weight) (FM-5 safe)
        self.suite_in = nn.Linear(d_eff, d_eff, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(d_eff, d_eff, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.suite_in.weight, seed=4501)
        nn.init.zeros_(self.w_out.weight)

        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def strict_device_check(self) -> None:
        """Fail-closed verifier on `self.last_device_fault_mask` (`0` host syncs on CPU/meta)."""
        strict_wave4_device_check(
            self.last_device_fault_mask,
            "WAVE4_DEVICE_FAULT: illegal FM-8 partition ID or EraTag detected in last forward",
        )

    def compute_joint_proper_loss(
        self,
        h: Tensor,
        quantiles_log: Tensor,
        p_ruin: Tensor,
        ruin_recovery_factor: Tensor,
        target_simple: Tensor,
        *,
        mask_valid: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        horizon_scales: Tensor | tuple[float, ...] | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        """Evaluate `HED-ProperLoss` under the suite's `#1934` strict IEEE `FP32`/`FP64` guard."""
        assert_wave4_strict_ieee_fp32(
            h, quantiles_log, p_ruin, ruin_recovery_factor, target_simple, module=self
        )
        out = self.hed_loss(
            h,
            quantiles_log,
            p_ruin,
            ruin_recovery_factor,
            target_simple,
            mask_valid=mask_valid,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            horizon_scales=horizon_scales,
            out_err_flag=out_err_flag,
        )
        self.last_fm8_fault_mask = self.hed_loss.last_fm8_fault_mask
        self.last_era_fault_mask = self.hed_loss.last_era_fault_mask
        self.last_device_fault_mask = self.hed_loss.last_device_fault_mask
        return out

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        assert_wave4_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim not in (2, 3) or int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"V15Wave4LossAndTraceSuite expected 2D [N, {self.d_model}] or 3D "
                f"[N, T, {self.d_model}], got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        orig_shape = h.shape
        orig_dtype = h.dtype
        n_lead = int(h.shape[0])

        valid_p: Tensor | None = None
        illegal_fm8: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p, _, illegal_fm8 = validate_wave4_fm8_with_fault_mask(
                fm8_partition_ids, n_lead, h.device, out_err_flag=out_err_flag
            )

        valid_era: Tensor | None = None
        illegal_era: Tensor | None = None
        if era_tags is not None:
            tags_safe, illegal_era = validate_wave4_era_tags_with_fault_mask(
                era_tags, tuple(orig_shape), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags_safe >= 0

        self.last_fm8_fault_mask = illegal_fm8.detach() if illegal_fm8 is not None else None
        self.last_era_fault_mask = illegal_era.detach() if illegal_era is not None else None
        combined_fault: Tensor | None = None
        if illegal_fm8 is not None:
            combined_fault = illegal_fm8.view(n_lead, *([1] * (h.ndim - 1))).expand(orig_shape)
        if illegal_era is not None:
            combined_fault = (
                illegal_era if combined_fault is None else (combined_fault | illegal_era)
            )
        self.last_device_fault_mask = (
            combined_fault.detach() if combined_fault is not None else None
        )

        use_cuda_fp32 = _is_cuda_fp32_fast_gemm(
            h,
            self.suite_in.weight,
            self.w_out.weight,
            self.speclip_governor.head_proj.weight,
        )
        if use_cuda_fp32:
            h_clean32 = h
            if valid_era is not None:
                h_clean32 = torch.where(valid_era, h_clean32, torch.zeros_like(h_clean32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                h_clean32 = torch.where(v_view, h_clean32, torch.zeros_like(h_clean32))

            cur32 = self.speclip_governor(
                h_clean32,
                fm8_partition_ids=fm8_partition_ids,
                era_tags=era_tags,
                out_err_flag=out_err_flag,
            )
            cur32 = self.ig_dlr_head(
                cur32,
                fm8_partition_ids=fm8_partition_ids,
                era_tags=era_tags,
                out_err_flag=out_err_flag,
            )
            cur32 = self.trace_breaker(
                cur32,
                fm8_partition_ids=fm8_partition_ids,
                era_tags=era_tags,
                out_err_flag=out_err_flag,
            )

            tail_certs = _batched_schatten_upper_spectral_certificate_fp64(
                (self.speclip_governor.head_proj.weight, self.w_out.weight),
                n_squarings=self.speclip_governor.n_squarings,
            )
            l_head_t = torch.full(
                (), self.speclip_governor.l_head, dtype=torch.float64, device=h.device
            )
            suite_b_t = torch.full((), 0.5, dtype=torch.float64, device=h.device)
            head_scale = self.speclip_governor._barrier_scale_fp64(tail_certs[0], l_head_t)
            suite_scale = self.speclip_governor._barrier_scale_fp64(
                tail_certs[1] * _F2_PHASE_LIP_MULT, suite_b_t
            )
            head_post_scale = head_scale / max(float(self.speclip_governor.l_head), 1.0)
            head_proj_h32 = _wave4_governed_linear_fp32_out(
                h_clean32,
                self.speclip_governor.head_proj.weight,
                head_post_scale,
                x_bounded=False,
            )
            suite_pre32 = (
                _wave4_scaled_linear_fp32_out(h_clean32, self.suite_in.weight) + head_proj_h32
            )
            trunk_feat32 = _conic_radial_envelope_ieee_fp32(F.silu(suite_pre32), tau=1.5)
            suite_delta32 = _wave4_governed_linear_fp32_out(
                trunk_feat32, self.w_out.weight, suite_scale, x_bounded=True
            )
            if self.family_id == "F2":
                pair_angles = _extract_f2_pair_angles_fp64(suite_delta32.to(dtype=torch.float64))
                out32 = f2_governed_so2_phase_retract(
                    cur32, pair_angles, tau_bound=1.5 * math.sqrt(float(self.d_model))
                )
            else:
                out32 = cur32 + suite_delta32

            if valid_era is not None:
                out32 = torch.where(valid_era, out32, torch.zeros_like(out32))
            if valid_p is not None:
                v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
                out32 = torch.where(v_view, out32, torch.zeros_like(out32))
            if combined_fault is not None and h.device.type != "cpu":
                out32 = torch.where(
                    combined_fault.any(), torch.full_like(out32, float("nan")), out32
                )
            return attach_strict_ieee_fp32_backward_guard(out32)

        h_clean = h.to(dtype=torch.float64)
        if valid_era is not None:
            h_clean = torch.where(valid_era, h_clean, torch.zeros_like(h_clean))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            h_clean = torch.where(v_view, h_clean, torch.zeros_like(h_clean))

        cur = h_clean.to(dtype=orig_dtype)
        cur = self.speclip_governor(
            cur,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            out_err_flag=out_err_flag,
        )
        cur = self.ig_dlr_head(
            cur,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            out_err_flag=out_err_flag,
        )
        cur = self.trace_breaker(
            cur,
            fm8_partition_ids=fm8_partition_ids,
            era_tags=era_tags,
            out_err_flag=out_err_flag,
        )

        head_scale = self.speclip_governor._govern_weight_scale_fp64(
            self.speclip_governor.head_proj.weight,
            budget=self.speclip_governor.l_head,
            inner_lip=1.0,
        )
        head_proj_h = (
            _wave4_scaled_linear_fp64_out(
                h_clean,
                self.speclip_governor.head_proj.weight,
                use_cuda_fp32=False,
            )
            * head_scale
        )
        suite_pre = _wave4_scaled_linear_fp64_out(
            h_clean, self.suite_in.weight, use_cuda_fp32=False
        ) + (head_proj_h / max(float(self.speclip_governor.l_head), 1.0))
        trunk_feat = _conic_radial_envelope_fp64(F.silu(suite_pre), tau=1.5)
        suite_scale = self.speclip_governor._govern_weight_scale_fp64(
            self.w_out.weight, budget=0.5, inner_lip=_F2_PHASE_LIP_MULT
        )
        suite_delta = (
            _wave4_scaled_linear_fp64_out(trunk_feat, self.w_out.weight, use_cuda_fp32=False)
            * suite_scale
        )

        cur64 = cur.to(dtype=torch.float64)
        if self.family_id == "F2":
            pair_angles = _extract_f2_pair_angles_fp64(suite_delta)
            out64 = f2_governed_so2_phase_retract(
                cur64, pair_angles, tau_bound=1.5 * math.sqrt(float(self.d_model))
            )
        else:
            out64 = cur64 + suite_delta

        if valid_era is not None:
            out64 = torch.where(valid_era, out64, torch.zeros_like(out64))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            out64 = torch.where(v_view, out64, torch.zeros_like(out64))
        if combined_fault is not None and h.device.type != "cpu":
            out64 = torch.where(combined_fault.any(), torch.full_like(out64, float("nan")), out64)
        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))
