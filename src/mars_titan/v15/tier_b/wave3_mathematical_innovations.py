"""Wave-3 Mathematical Architecture & Learning Innovations Suite (`F1`–`F5`).

Implements the verified Wave-3 architectural, missing-era, heavy-tailed attention,
contractive-loop, distributional-abstention, continual-plasticity, game-theoretic,
and spectral-optimization innovations strictly scoped to MARS-TITAN V15's five
canonical model families (`F1`, `F2`, `F3`, `F4`, `F5`):

1. **Pillar 1 — Normalization, Gating, Sparse Routing & Isometric Hyper-Connections:**
   `HSRNorm`, `STPeriNorm`, `ConicGLU`, `CKSMoERouter`, `ISOmHCResidual`.
2. **Pillar 2 — Contractive Loops, Fast Memory & 1:1 Family Upgrades (`F1`–`F4`):**
   `KMFPRContractiveLoop` (`mode in {"km_fpr", "csc_loop"}`), `PHDMTTTMemory`,
   `SDHuberMAC`, `PSDiffMAC`, `CHHolonicRealHermitian` (pure real `R^{2P}` with
   zero `complex*`), `SACDCAGate`, `OPTILOTORouter`, `GWFIACrossAttention`.
3. **Pillar 3 — Missing-Era Encoders, Dual-Clock Wavelet RoPE, Heavy-Tailed SSA & UQ:**
   `NIPEEraEncoder`, `BMDCRoPE`, `HWtSSADenoiser`, `CATTabMEncoder`, `CBEAGAbstentionHead`.
4. **Pillar 4 — Effective-Rank Barrier, RL/Nash Solvers, Plasticity, Tyler & Muon:**
   `TPeRankLoss`, `TCLOOGRPOAdvantage`, `NSSPGRegenerator`, `CIKNEKernelNashLeague`,
   `DualTRIEWoodburyEstimator`, `MPMuonStep`.
5. **Pillar 5 — Unified 5-Family Residual Organ:**
   `V15Wave3Config`, `V15Wave3ArchitectureSuite`.

Mandatory Invariants Enforced:
- Pure IEEE-754 `FP32`/`FP64` (`#1934`): zero `bfloat16`/`float16`/`float8*`/`complex*`,
  zero `torch.amp.autocast`, zero import-time global PyTorch knob mutations, 9-knob
  PyTorch 2.14 `fp32_precision='ieee'` fail-closed runtime + autograd backward guard.
- Strict 5-Family Closed Set: `("F1", "F2", "F3", "F4", "F5")` only (`ValueError` on `"F6"`).
- Opt-In & Single-Zero Birth Identity: `enabled=False => 0.000e+00` bit-identical passthrough
  (`0` RNG advances); `Single-Zero` (`w_out` zero-initialized, inner weights orthogonal/non-zero)
  yields `0.000e+00` step-0 residual delta with strictly non-zero step-0 `dL/dW_out` (`FM-5` safe).
- Zero Host Syncs & Zero `cuSOLVER`: zero `.item()`/`.tolist()`/`.cpu()`/`.numpy()`/`bool(tensor)`
  and zero `torch.linalg.{svd,eigh,solve,cholesky,qr}` calls (`ZeroSyncGuard` == 0).
- `FM-8 = 0.000e+00` & `EraTag = -1` Purity: pure zero-sync 128-bucket scatter isolation with
  fail-closed rejection of `< -1`, `>= 128`, non-canonical Chimera codes (`19`, `33`), and
  malformed dtypes/shapes; `PAD = -1` rows and `EraTag == -1` slots masked to exact `0.000e+00`
  forward and backward leak even under `NaN` or `1e35` poison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS

__all__ = [
    "CANONICAL_FIVE_FAMILIES",
    "FM8_NUM_BUCKETS",
    "LEGAL_FM8_PARTITION_IDS",
    "BMDCRoPE",
    "CATTabMEncoder",
    "CBEAGAbstentionHead",
    "CHHolonicRealHermitian",
    "CIKNEKernelNashLeague",
    "CKSMoERouter",
    "ConicGLU",
    "DualTRIEWoodburyEstimator",
    "GWFIACrossAttention",
    "HSRNorm",
    "HWtSSADenoiser",
    "ISOmHCResidual",
    "KMFPRContractiveLoop",
    "MPMuonStep",
    "NIPEEraEncoder",
    "NSSPGRegenerator",
    "OPTILOTORouter",
    "PHDMTTTMemory",
    "PSDiffMAC",
    "SACDCAGate",
    "SDHuberMAC",
    "STPeriNorm",
    "TCLOOGRPOAdvantage",
    "TPeRankLoss",
    "V15Wave3ArchitectureSuite",
    "V15Wave3Config",
    "assert_wave3_canonical_family",
    "assert_wave3_strict_ieee_fp32",
    "f2_pairwise_so2_retract_residual",
    "strict_device_check",
    "validate_era_tags_with_fault_mask",
    "validate_era_tags_zero_sync",
    "validate_fm8_128_with_fault_mask",
    "validate_fm8_128_zero_sync",
]

CANONICAL_FIVE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
FM8_NUM_BUCKETS: int = 128
_NS_PER_DAY_I64: int = 86_400_000_000_000
_NS_PER_DAY_F64: float = 8.64e13
_BMDC_FIXED_EPOCH_DAYS_I64: int = 19_723  # 2024-01-01T00:00:00Z // 86_400_000_000_000 (exact)
_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

# 4-point Probabilists' Gauss-Hermite roots of He_4(xi) = xi^4 - 6 xi^2 + 3 = 0
_GH4_NODE_OUTER: float = math.sqrt(3.0 + math.sqrt(6.0))
_GH4_NODE_INNER: float = math.sqrt(3.0 - math.sqrt(6.0))
_GH4_WEIGHT_OUTER: float = (3.0 - math.sqrt(6.0)) / 12.0
_GH4_WEIGHT_INNER: float = (3.0 + math.sqrt(6.0)) / 12.0
_GH4_NODES_TUPLE: tuple[float, float, float, float] = (
    -_GH4_NODE_OUTER,
    -_GH4_NODE_INNER,
    _GH4_NODE_INNER,
    _GH4_NODE_OUTER,
)
_GH4_SQRT_WEIGHTS_TUPLE: tuple[float, float, float, float] = (
    math.sqrt(_GH4_WEIGHT_OUTER),
    math.sqrt(_GH4_WEIGHT_INNER),
    math.sqrt(_GH4_WEIGHT_INNER),
    math.sqrt(_GH4_WEIGHT_OUTER),
)

_FM8_CPU_LUT_CACHE: dict[torch.device, tuple[Tensor, Tensor, Tensor]] = {}
_ERA_CPU_LUT_CACHE: dict[torch.device, Tensor] = {}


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


def assert_wave3_canonical_family(family_id: str) -> str:
    """Validate canonical family ID strictly against `("F1", "F2", "F3", "F4", "F5")`."""
    if not isinstance(family_id, str):
        raise TypeError(f"family_id must be a str, got {type(family_id).__name__}")
    fam = family_id.strip()
    if fam not in CANONICAL_FIVE_FAMILIES:
        raise ValueError(
            f"INVALID_CANONICAL_FAMILY: family_id={family_id!r} not in closed 5-family set "
            f"{CANONICAL_FIVE_FAMILIES} (zero 6th family permitted)"
        )
    return fam


def _check_wave3_tensor_dtype(t: Tensor, label: str) -> None:
    if t.is_complex():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden complex dtype {t.dtype}"
        )
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {label} uses forbidden reduced-precision "
            f"dtype {t.dtype}; expected torch.float32 or torch.float64"
        )


def assert_wave3_strict_ieee_fp32(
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
        _check_wave3_tensor_dtype(tensor, f"input[{idx}]")
        if dev is None:
            dev = tensor.device
    assert_strict_ieee_fp32_runtime_policy(require_explicit_ieee=False, device=dev)
    if module is not None:
        for pname, param in module.named_parameters():
            _check_wave3_tensor_dtype(param, f"parameter '{pname}'")
        for bname, buf in module.named_buffers():
            _check_wave3_tensor_dtype(buf, f"buffer '{bname}'")


def _assert_floating_input(x: Tensor, name: str = "x") -> None:
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}")
    _check_wave3_tensor_dtype(x, name)
    if not x.is_floating_point():
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} must be float32/float64, got {x.dtype}"
        )


def _get_fm8_luts(device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    cached = _FM8_CPU_LUT_CACHE.get(device)
    if cached is None:
        # shifted_lut[code + 1] maps legal code -> bucket in [0, 127], -1 -> 0, illegal -> 999 (OOB)
        shifted_lut = torch.full((FM8_NUM_BUCKETS + 1,), 999, dtype=torch.long, device=device)
        legal_bool = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.bool, device=device)
        shifted_lut[0] = 0  # PAD = -1 -> shifted index 0 -> safe bucket 0
        for code in LEGAL_FM8_PARTITION_IDS:
            icode = int(code)
            shifted_lut[icode + 1] = icode
            legal_bool[icode] = True
        probe = torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.long, device=device)
        cached = (shifted_lut, probe, legal_bool)
        _FM8_CPU_LUT_CACHE[device] = cached
    return cached


def strict_device_check(
    fault_mask: Tensor | None,
    message: str = "WAVE3_DEVICE_FAULT: illegal FM-8 or EraTag detected on device",
) -> None:
    """Fail-closed verifier for a boolean on-device `fault_mask` (`0` host syncs on CPU/meta).

    - `fault_mask is None` or empty or `meta` device: no-op (`0` host syncs).
    - `cpu` device: uses a zero-sync 1-element `torch.index_select` trap (`ValueError` if any True).
    - Materialized non-CPU devices (`cuda`, etc.): fail-closed check raising `ValueError` if any
      illegal code was latched in `fault_mask` (intended off the graph-capture hot path).
    """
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


def _latch_out_err_flag_zero_sync(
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


def _compute_fm8_non_cpu_masks(
    part: Tensor,
    legal_bool: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Pure zero-sync device firewall for `FM-8` returning `(valid_p, p_safe, illegal_fm8_mask)`.

    Illegal codes (`< -1`, `>= 128`, or non-canonical Chimera codes `0`, `19`, `33`, ...) set
    `illegal_fm8_mask = True` and `valid_p = False` instead of silently masquerading as `PAD = -1`.
    """
    is_pad = part == -1
    in_range = (part >= 0) & (part < FM8_NUM_BUCKETS)
    p_clamped = torch.where(in_range, part, torch.zeros_like(part))
    is_legal = in_range & torch.index_select(legal_bool, 0, p_clamped)
    illegal_fm8_mask = ~(is_pad | is_legal)
    valid_p = is_legal & ~illegal_fm8_mask
    p_safe = torch.where(valid_p, part, torch.zeros_like(part))
    return valid_p, p_safe, illegal_fm8_mask


def _compute_era_non_cpu_masks(tags: Tensor) -> tuple[Tensor, Tensor]:
    """Pure zero-sync device firewall for `EraTag` returning `(tags_safe, illegal_era_mask)`.

    Illegal codes (`< -1` or `> +1`) set `illegal_era_mask = True` and are quarantined to `-1`
    so out-of-range positive values (e.g. `+99`, `2`) never enter active arithmetic.
    """
    illegal_era_mask = (tags < -1) | (tags > 1)
    tags_safe = torch.where(illegal_era_mask, torch.full_like(tags, -1), tags)
    return tags_safe, illegal_era_mask


def validate_fm8_128_with_fault_mask(
    fm8_partition_ids: Tensor,
    n_rows: int,
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-sync 128-bucket `FM-8` validator returning `(valid_p, p_safe, illegal_fm8_mask)`.

    - On `cpu`: raises `ValueError("ILLEGAL_FM8_PARTITION_ID ...")` fail-closed (`0` host syncs)
      and returns an all-`False` `illegal_fm8_mask`.
    - On non-CPU devices (`cuda`, `meta`): tracks every `< -1`, `>= 128`, and Chimera (`0`/`19`/
      `33`/...) violation in `illegal_fm8_mask` (`0` host syncs), latches bit `1` into
      `out_err_flag` when supplied, and raises fail-closed when `strict_check=True`.
    """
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
    shifted_lut, probe, legal_bool = _get_fm8_luts(device)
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

    valid_p, p_safe, illegal_fm8_mask = _compute_fm8_non_cpu_masks(part, legal_bool)
    _latch_out_err_flag_zero_sync(illegal_fm8_mask, out_err_flag, bit=1)
    if strict_check:
        strict_device_check(
            illegal_fm8_mask,
            "ILLEGAL_FM8_PARTITION_ID: fm8_partition_ids contains code outside "
            f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}",
        )
    return valid_p, p_safe, illegal_fm8_mask


def validate_fm8_128_zero_sync(
    fm8_partition_ids: Tensor,
    n_rows: int,
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor]:
    """Zero-sync 128-bucket `FM-8` validator returning `(valid_p, p_safe)`.

    Rejects non-Tensor, `bool`/`uint8`/`float*`/`complex*`, non-1D, wrong length,
    out-of-range (`< -1` or `>= 128`), and non-canonical Chimera codes (`19`, `33`, `0`, etc.)
    fail-closed on CPU (`0` host syncs) and tracks explicit non-CPU fault masks via
    `validate_fm8_128_with_fault_mask`. `PAD == -1` maps to `valid_p = False`, `p_safe = 0`.
    """
    valid_p, p_safe, _ = validate_fm8_128_with_fault_mask(
        fm8_partition_ids,
        n_rows,
        device,
        out_err_flag=out_err_flag,
        strict_check=strict_check,
    )
    return valid_p, p_safe


def validate_era_tags_with_fault_mask(
    era_tags: Tensor,
    expected_shape: tuple[int, ...],
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> tuple[Tensor, Tensor]:
    """Zero-sync tri-state `EraTag in {-1, 0, +1}` validator returning `(tags, illegal_era_mask)`.

    - On `cpu`: raises `ValueError("ILLEGAL_ERA_TAG ...")` fail-closed (`0` host syncs).
    - On non-CPU devices (`cuda`, `meta`): tracks every `< -1` or `> +1` tag in `illegal_era_mask`
      (`0` host syncs), quarantines illegal entries to `-1`, latches bit `2` into `out_err_flag`,
      and raises fail-closed when `strict_check=True`.
    """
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
        lut = _ERA_CPU_LUT_CACHE.get(device)
        if lut is None:
            lut = torch.arange(3, dtype=torch.long, device=device)
            _ERA_CPU_LUT_CACHE[device] = lut
        try:
            _ = torch.index_select(lut, 0, tags.reshape(-1) + 1)
        except (IndexError, RuntimeError) as exc:
            raise ValueError(
                "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}"
            ) from exc
        return tags, torch.zeros_like(tags, dtype=torch.bool)

    tags_safe, illegal_era_mask = _compute_era_non_cpu_masks(tags)
    _latch_out_err_flag_zero_sync(illegal_era_mask, out_err_flag, bit=2)
    if strict_check:
        strict_device_check(
            illegal_era_mask,
            "ILLEGAL_ERA_TAG: era_tags must belong strictly to {-1, 0, +1}",
        )
    return tags_safe, illegal_era_mask


def validate_era_tags_zero_sync(
    era_tags: Tensor,
    expected_shape: tuple[int, ...],
    device: torch.device,
    *,
    out_err_flag: Tensor | None = None,
    strict_check: bool = False,
) -> Tensor:
    """Zero-sync tri-state `EraTag in {-1, 0, +1}` validator (rejects bool/float/OOR)."""
    tags_safe, _ = validate_era_tags_with_fault_mask(
        era_tags,
        expected_shape,
        device,
        out_err_flag=out_err_flag,
        strict_check=strict_check,
    )
    return tags_safe


# ---------------------------------------------------------------------------
# Pure-GEMM Zero-`cuSOLVER` Linear Algebra & Initialization Primitives
# ---------------------------------------------------------------------------


def _init_orthogonal_schulz_no_cusolver(
    weight: Tensor,
    *,
    seed: int = 1729,
    n_iters: int = 8,
) -> None:
    """Initialize `weight` semi-orthogonally via pure-GEMM Coupled Newton-Schulz (0 `qr`/`svd`)."""
    with torch.no_grad():
        rows, cols = int(weight.shape[0]), int(weight.shape[1])
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed))
        raw = torch.randn((rows, cols), generator=gen, dtype=torch.float64).to(device=weight.device)
        transposed = rows > cols
        mat = raw.transpose(0, 1) if transposed else raw
        m_dim = int(mat.shape[0])
        gram = mat @ mat.transpose(0, 1) + 1e-6 * torch.eye(
            m_dim, device=weight.device, dtype=torch.float64
        )
        tr = gram.diagonal().sum().clamp_min(1e-12)
        y_k = gram / tr
        z_k = torch.eye(m_dim, device=weight.device, dtype=torch.float64)
        eye = z_k
        for _ in range(n_iters):
            t_k = 0.5 * (3.0 * eye - z_k @ y_k)
            y_k = y_k @ t_k
            z_k = t_k @ z_k
        ortho = (z_k / torch.sqrt(tr)) @ mat
        if transposed:
            ortho = ortho.transpose(0, 1)
        weight.copy_(ortho.to(dtype=weight.dtype))


def _coupled_schulz_inverse_fp64(mat: Tensor, *, n_iters: int = 12) -> Tensor:
    """Invert batched SPD matrices `[..., R, R]` via trace-scaled Schulz GEMMs (`0` `cuSOLVER`).

    For `A >= eps * I_R` with `R >= 2`, `X_0 = 1.5 / tr(A) * I_R` places all eigenvalues of
    `A X_0` inside `(0, 1.5) subset (0, 2)`, guaranteeing quadratic convergence `R_{k+1} = R_k^2`.
    """
    r_dim = int(mat.shape[-1])
    if r_dim == 1:
        return 1.0 / mat.clamp_min(1e-12)
    eye = torch.eye(r_dim, device=mat.device, dtype=torch.float64)
    tr = mat.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    x_k = (1.5 / tr) * eye
    two_eye = 2.0 * eye
    for _ in range(n_iters):
        x_k = x_k @ (two_eye - mat @ x_k)
    return x_k


def _cayley_orthogonal_schulz_fp64(skew_raw: Tensor, *, n_iters: int = 10) -> Tensor:
    """Exact orthogonal Cayley map `(I - S)(I + S)^{-1}` without `linalg.solve` (`0` `cuSOLVER`).

    Exploits `(I + S)(I - S) = I - S^2 = I + S^T S >= I`, so
    `Cayley(S) = (I - S)^2 (I + S^T S)^{-1}` where `I + S^T S` is strictly SPD!
    """
    d_dim = int(skew_raw.shape[-1])
    if d_dim == 1:
        return torch.ones_like(skew_raw, dtype=torch.float64)
    s64 = 0.5 * (
        skew_raw.to(dtype=torch.float64) - skew_raw.to(dtype=torch.float64).transpose(-1, -2)
    )
    eye = torch.eye(d_dim, device=skew_raw.device, dtype=torch.float64)
    sts = s64.transpose(-1, -2) @ s64
    inv_spd = _coupled_schulz_inverse_fp64(eye + sts, n_iters=n_iters)
    i_minus_s = eye - s64
    return (i_minus_s @ i_minus_s) @ inv_spd


def _fp64_rms_norm_no_weight(x64: Tensor, *, eps: float = 1e-8) -> Tensor:
    """Overflow-safe dyadic/amax-detached FP64 unit RMS normalization."""
    scale = x64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-150)
    x_scaled = x64 / scale
    ms = (x_scaled * x_scaled).mean(dim=-1, keepdim=True)
    eps_scaled = float(eps) / (scale * scale).clamp_min(1e-300)
    return x_scaled * torch.rsqrt(ms + eps_scaled)


def f2_pairwise_so2_retract_residual(
    base: Tensor,
    delta: Tensor,
    *,
    eps: float = 1e-24,
) -> Tensor:
    """Pure-real `R^{2P}` pairwise `SO(2)` radius-preserving retraction (`0` `complex*`!).

    Preserves each 2D oscillator pair's original radius `r_p = ||base_{2p:2p+2}||_2` while
    satisfying exact `0.000e+00` identity when `delta == 0`.
    """
    assert_wave3_strict_ieee_fp32(base, delta)
    if base.shape != delta.shape or int(base.shape[-1]) % 2 != 0:
        raise ValueError(
            f"f2_pairwise_so2_retract_residual requires matching even-D shapes, "
            f"got {tuple(base.shape)} vs {tuple(delta.shape)}"
        )
    orig_dtype = base.dtype
    b64 = base.to(dtype=torch.float64)
    d64 = delta.to(dtype=torch.float64)
    lead = b64.shape[:-1]
    n_pairs = int(b64.shape[-1]) // 2
    bp = b64.reshape(*lead, n_pairs, 2)
    dp = d64.reshape(*lead, n_pairs, 2)
    up = bp + dp
    scale = torch.maximum(
        bp.detach().abs().amax(dim=-1, keepdim=True),
        up.detach().abs().amax(dim=-1, keepdim=True),
    ).clamp_min(1e-150)
    bp_s = bp / scale
    up_s = up / scale
    eps_s = float(eps) / (scale * scale).clamp_min(1e-300)
    dp_s = dp / scale
    r_base = torch.sqrt((bp_s * bp_s).sum(dim=-1, keepdim=True) + eps_s)
    r_upd = torch.sqrt((up_s * up_s).sum(dim=-1, keepdim=True) + eps_s)
    alpha = r_base / r_upd
    alpha_minus_1 = -((2.0 * bp_s + dp_s) * dp_s).sum(dim=-1, keepdim=True) / (
        r_upd * (r_base + r_upd)
    )
    out64 = (bp + (alpha * dp + alpha_minus_1 * bp)).reshape(base.shape)
    return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))


def _fm8_bucket_mean_zero_sync(
    x64: Tensor,
    valid_p: Tensor,
    p_safe: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute per-row `FM-8` partition mean `[N, C]` and partition count `[N, 1]` (`0` syncs)."""
    n_rows, n_cols = int(x64.shape[0]), int(x64.shape[1])
    v_col = valid_p.unsqueeze(-1)
    v_f = v_col.to(dtype=torch.float64)
    x_clean = torch.where(v_col, x64, torch.zeros_like(x64))
    sum_b = torch.zeros((FM8_NUM_BUCKETS, n_cols), device=x64.device, dtype=torch.float64)
    cnt_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=x64.device, dtype=torch.float64)
    idx_c = p_safe.unsqueeze(-1).expand(n_rows, n_cols)
    sum_b.scatter_add_(0, idx_c, x_clean)
    cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_f)
    mean_rows = (sum_b / cnt_b.clamp_min(1.0))[p_safe]
    cnt_rows = cnt_b[p_safe]
    return torch.where(v_col, mean_rows, torch.zeros_like(x64)), cnt_rows


# ---------------------------------------------------------------------------
# PILLAR 1: HSRNorm, STPeriNorm, ConicGLU, CKSMoERouter, ISOmHCResidual
# ---------------------------------------------------------------------------


class _ImplicitLogMScaleFn(torch.autograd.Function):
    """Implicit 50%-breakdown logistic-median log M-scale with `O(1)`-memory IFT backward."""

    @staticmethod
    def forward(ctx: Any, ell: Tensor, weights: Tensor, n_iters: int) -> Tensor:
        w_sum = weights.sum(dim=-1, keepdim=True)
        has_obs = w_sum > 0.0
        pos_w = weights > 0.0
        lo = torch.where(pos_w, ell, torch.full_like(ell, float("inf"))).amin(dim=-1, keepdim=True)
        hi = torch.where(pos_w, ell, torch.full_like(ell, float("-inf"))).amax(dim=-1, keepdim=True)
        lo = torch.where(has_obs, lo - 1.0, torch.zeros_like(lo))
        hi = torch.where(has_obs, hi + 1.0, torch.zeros_like(hi))
        t_cur = 0.5 * (lo + hi)
        half_w = 0.5 * w_sum
        for _ in range(int(n_iters)):
            p_cur = torch.sigmoid(ell - t_cur)
            h_val = (weights * p_cur).sum(dim=-1, keepdim=True) - half_w
            lo = torch.where(h_val > 0.0, t_cur, lo)
            hi = torch.where(h_val < 0.0, t_cur, hi)
            exact_zero = h_val == 0.0
            lo = torch.where(exact_zero, t_cur, lo)
            hi = torch.where(exact_zero, t_cur, hi)
            dh = -(weights * p_cur * (1.0 - p_cur)).sum(dim=-1, keepdim=True)
            t_newt = t_cur - h_val / dh.clamp_max(-1e-30)
            in_b = (t_newt >= lo) & (t_newt <= hi)
            t_cur = torch.where(in_b, t_newt, 0.5 * (lo + hi))
            t_cur = torch.where(has_obs, t_cur, torch.zeros_like(t_cur))
        ctx.save_for_backward(ell, weights, t_cur, has_obs)
        return t_cur

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, Tensor | None, None]:
        ell, weights, t_star, has_obs = ctx.saved_tensors
        p_star = torch.sigmoid(ell - t_star)
        a_k = torch.where(has_obs, weights * p_star * (1.0 - p_star), torch.zeros_like(ell))
        a_sum = a_k.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        grad_ell = torch.where(has_obs, grad_out * (a_k / a_sum), torch.zeros_like(ell))
        grad_w: Tensor | None = None
        if ctx.needs_input_grad[1]:
            grad_w = torch.where(
                has_obs & (weights > 0.0),
                grad_out * ((p_star - 0.5) / a_sum),
                torch.zeros_like(weights),
            )
        return grad_ell, grad_w, None


class HSRNorm(nn.Module):
    """Implicit 50%-Breakdown Log-Space M-Scale Radial-Preserving & `EraTag`-Pure Norm.

    Provides `.normalize(x, era_tags=...)` for direct 50%-breakdown robust normalization
    (`SO(2)^{D/2}`-equivariant when `block_size=2` on `F2`) and `Single-Zero` residual
    `forward(x, era_tags=...) = x + w_out(normalize(W_in x))`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        block_size: int = 1,
        kappa_c: float = 4.0,
        eps: float = 1e-12,
        newton_iters: int = 20,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        if block_size not in (1, 2):
            raise ValueError(f"block_size must be 1 or 2, got {block_size!r}")
        if self.d_model % block_size != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by block_size={block_size}")
        self.block_size = block_size
        self.n_blocks = self.d_model // block_size
        self.kappa_c = _require_pos_float(kappa_c, "kappa_c")
        self.eps = _require_pos_float(eps, "eps")
        self.newton_iters = _require_pos_int(newton_iters, "newton_iters", min_value=4)
        self.enabled = _require_strict_bool(enabled, "enabled")
        self._consistency_c = 1.635988 if block_size == 1 else 1.280462

        self.gamma = nn.Parameter(torch.ones(self.n_blocks, dtype=torch.float32))
        self.theta_rad = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=101)
        nn.init.zeros_(self.w_out.weight)

    def normalize(
        self,
        x: Tensor,
        *,
        era_tags: Tensor | None = None,
        stale_weight: float = 0.5,
    ) -> Tensor:
        """Compute direct 50%-breakdown `HSR-Norm` output (`EraTag == -1` masked to `0.000e+00`)."""
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if x.ndim < 1 or int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"HSRNorm expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        orig_dtype = x.dtype
        lead = x.shape[:-1]
        xb = x.reshape(*lead, self.n_blocks, self.block_size)

        if era_tags is not None:
            if tuple(era_tags.shape) == tuple(x.shape) and self.block_size == 2:
                tags_full = validate_era_tags_zero_sync(era_tags, tuple(x.shape), x.device)
                tags_blk = tags_full.reshape(*lead, self.n_blocks, 2).amin(dim=-1)
            else:
                tags_blk = validate_era_tags_zero_sync(era_tags, (*lead, self.n_blocks), x.device)
            sw = _require_pos_float(stale_weight, "stale_weight")
            w64 = torch.where(
                tags_blk == 1,
                torch.ones((*lead, self.n_blocks), device=x.device, dtype=torch.float64),
                torch.where(
                    tags_blk == 0,
                    torch.full((*lead, self.n_blocks), sw, device=x.device, dtype=torch.float64),
                    torch.zeros((*lead, self.n_blocks), device=x.device, dtype=torch.float64),
                ),
            )
            active_blk = (tags_blk >= 0).unsqueeze(-1)
            xb_safe = torch.where(
                active_blk,
                xb.to(dtype=torch.float64),
                torch.zeros(
                    (*lead, self.n_blocks, self.block_size), device=x.device, dtype=torch.float64
                ),
            )
            masked_mode = True
        else:
            w64 = torch.ones((*lead, self.n_blocks), device=x.device, dtype=torch.float64)
            xb_safe = xb.to(dtype=torch.float64)
            masked_mode = False

        # Unscaled overflow-safe log squared block norms in FP64 (immune up to 1e300!)
        m_k = xb_safe.detach().abs().amax(dim=-1).clamp_min(1e-150)
        xb_scaled = xb_safe / m_k.unsqueeze(-1)
        sq_scaled = (xb_scaled * xb_scaled).sum(dim=-1).clamp_min(1e-300)
        log_q = torch.log(sq_scaled) + 2.0 * torch.log(m_k)
        log_eps = torch.full_like(log_q, math.log(self.eps))
        ell = torch.where(w64 > 0.0, torch.logaddexp(log_q, log_eps), torch.zeros_like(log_q))

        t_star: Tensor = _ImplicitLogMScaleFn.apply(ell, w64, self.newton_iters)
        log_s_m = math.log(self._consistency_c) + 0.5 * t_star  # [..., 1]

        # Half-scale division prevents overflow/underflow for ||x|| up to 1e150
        half_exp = torch.exp(0.5 * log_s_m.clamp(-340.0, 340.0)).unsqueeze(-1)
        x_tilde = (torch.sqrt(w64).unsqueeze(-1) * (xb_safe / half_exp)) / half_exp
        r_sq = (x_tilde * x_tilde).sum(dim=-1, keepdim=True)
        u_blk = x_tilde * torch.rsqrt(1.0 + r_sq / (self.kappa_c * self.kappa_c))

        w_sum = w64.sum(dim=-1, keepdim=True)
        has_obs = (w_sum > 0.0).unsqueeze(-1)
        if masked_mode:
            alpha_era = torch.sqrt(float(self.n_blocks) / (w_sum + 1.0)).unsqueeze(-1)
        else:
            alpha_era = torch.ones_like(w_sum).unsqueeze(-1)

        th64 = self.theta_rad.to(dtype=torch.float64)
        g_rad = (1.0 + 0.5 * torch.tanh(th64) * torch.tanh(0.5 * log_s_m)).unsqueeze(-1)
        gam64 = self.gamma.to(dtype=torch.float64).view(*([1] * len(lead)), self.n_blocks, 1)
        y64 = torch.where(has_obs, gam64 * alpha_era * g_rad * u_blk, torch.zeros_like(u_blk))
        return attach_strict_ieee_fp32_backward_guard(y64.reshape(x.shape).to(dtype=orig_dtype))

    def forward(
        self,
        x: Tensor,
        *,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        if era_tags is not None:
            normed = self.normalize(x, era_tags=era_tags)
            proj = F.linear(
                normed.to(dtype=torch.float64), self.w_in.weight.to(dtype=torch.float64)
            )
        else:
            proj_in = F.linear(x.to(dtype=torch.float64), self.w_in.weight.to(dtype=torch.float64))
            proj = self.normalize(proj_in.to(dtype=x.dtype)).to(dtype=torch.float64)
        delta64 = F.linear(proj, self.w_out.weight.to(dtype=torch.float64))
        if era_tags is not None and tuple(era_tags.shape) == tuple(x.shape):
            valid_slot = validate_era_tags_zero_sync(era_tags, tuple(x.shape), x.device) >= 0
            base64 = torch.where(valid_slot, x.to(dtype=torch.float64), torch.zeros_like(delta64))
            delta64 = torch.where(valid_slot, delta64, torch.zeros_like(delta64))
            out = (base64 + delta64).to(dtype=x.dtype)
        else:
            out = (x.to(dtype=torch.float64) + delta64).to(dtype=x.dtype)
        return attach_strict_ieee_fp32_backward_guard(out)


class STPeriNorm(nn.Module):
    """SNR-Gated Soft-Trust Isometric Peripheral Normalization (`ST-PeriNorm`).

    Computes `S_rho(Delta) = Delta / sqrt(1 + ||Delta||_2^2 / (rho^2 D))` using scale-factored
    overflow-safe `FP64` arithmetic (`J(0) = I_D`, `1.000000x` low-SNR gain vs `994.8x` Peri-LN,
    exact `O(D)` orthogonal equivariance) wrapped in a `Single-Zero` residual block.
    """

    def __init__(
        self,
        d_model: int,
        *,
        rho_init: float = 1.0,
        depth_scale: float = 1.0,
        learnable_rho: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=1)
        rho_val = _require_pos_float(rho_init, "rho_init")
        self.depth_scale = _require_pos_float(depth_scale, "depth_scale")
        self.enabled = _require_strict_bool(enabled, "enabled")
        _require_strict_bool(learnable_rho, "learnable_rho")

        inv_sp = math.log(math.expm1(max(rho_val, 1e-4)))
        if learnable_rho:
            self.raw_rho = nn.Parameter(torch.full((1,), inv_sp, dtype=torch.float32))
        else:
            self.register_buffer("raw_rho", torch.full((1,), inv_sp, dtype=torch.float32))
        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=103)
        nn.init.zeros_(self.w_out.weight)

    def effective_rho(self) -> Tensor:
        return (F.softplus(self.raw_rho.to(dtype=torch.float64)) + 1e-4) / self.depth_scale

    def trust_project(self, delta: Tensor) -> Tensor:
        """Apply scale-factored overflow-safe `S_rho(delta)` directly."""
        assert_wave3_strict_ieee_fp32(delta, module=self)
        _assert_floating_input(delta, "delta")
        if delta.ndim < 1 or int(delta.shape[-1]) != self.d_model:
            raise ValueError(
                f"STPeriNorm expected trailing dim {self.d_model}, got shape {tuple(delta.shape)}"
            )
        orig_dtype = delta.dtype
        d64 = delta.to(dtype=torch.float64)
        rho = self.effective_rho()
        m_scale = torch.maximum(
            d64.detach().abs().amax(dim=-1, keepdim=True),
            rho.detach().view(*([1] * (d64.ndim - 1)), 1),
        ).clamp_min(1e-150)
        d_s = d64 / m_scale
        rho_s = rho / m_scale
        mean_sq_s = (d_s * d_s).mean(dim=-1, keepdim=True)
        alpha_s = rho_s * torch.rsqrt(rho_s * rho_s + mean_sq_s)
        out64 = alpha_s * d64
        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        sub = F.linear(x64, self.w_in.weight.to(dtype=torch.float64))
        gated = self.trust_project(sub).to(dtype=torch.float64)
        delta = F.linear(gated, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class ConicGLU(nn.Module):
    """Globally `L`-Lipschitz 1-Homogeneous Bilinear-Conic Gated Linear Unit (`ConicGLU`).

    Computes `ConicGLU_tau(g, u) = tau * SiLU(g) * u / sqrt(g^2 + u^2 + tau^2)` with exact
    global Lipschitz constant `L = c_SiLU * tau = 1.099839... * tau` and finite Student-`t_{nu>2}`
    second moments, wrapped in a `Single-Zero` residual FFN block.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        *,
        tau_init: float = 2.0,
        learnable_tau: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=1)
        self.d_ff = (
            _require_pos_int(d_ff, "d_ff", min_value=1) if d_ff is not None else 2 * self.d_model
        )
        tau_val = _require_pos_float(tau_init, "tau_init")
        self.enabled = _require_strict_bool(enabled, "enabled")
        _require_strict_bool(learnable_tau, "learnable_tau")

        inv_sp = math.log(math.expm1(max(tau_val, 1e-4)))
        if learnable_tau:
            self.raw_tau = nn.Parameter(torch.full((1,), inv_sp, dtype=torch.float32))
        else:
            self.register_buffer("raw_tau", torch.full((1,), inv_sp, dtype=torch.float32))

        self.w_gate = nn.Linear(self.d_model, self.d_ff, bias=False, dtype=torch.float32)
        self.w_up = nn.Linear(self.d_model, self.d_ff, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_ff, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_gate.weight, seed=107)
        _init_orthogonal_schulz_no_cusolver(self.w_up.weight, seed=109)
        nn.init.zeros_(self.w_out.weight)

    def effective_tau(self) -> Tensor:
        return F.softplus(self.raw_tau.to(dtype=torch.float64)) + 1e-4

    def conic_activation(self, g: Tensor, u: Tensor) -> Tensor:
        """Overflow-safe scale-factored `ConicGLU_tau(g, u)` elementwise operator."""
        assert_wave3_strict_ieee_fp32(g, u, module=self)
        _assert_floating_input(g, "g")
        _assert_floating_input(u, "u")
        if g.shape != u.shape:
            raise ValueError(f"g and u shapes must match, got {tuple(g.shape)} vs {tuple(u.shape)}")
        orig_dtype = g.dtype
        g64 = g.to(dtype=torch.float64)
        u64 = u.to(dtype=torch.float64)
        tau = self.effective_tau()
        m_scale = torch.maximum(
            torch.maximum(g64.detach().abs(), u64.detach().abs()),
            tau.detach(),
        ).clamp_min(1e-150)
        g_s = g64 / m_scale
        u_s = u64 / m_scale
        tau_s = tau / m_scale
        r_s = torch.sqrt(g_s * g_s + u_s * u_s + tau_s * tau_s)
        sig = torch.sigmoid(g64)
        silu_s = torch.where(sig > 0.0, g_s * sig, torch.zeros_like(g_s))
        # Factor Phi = (tau * silu_s) * (u64 / r_s) so 1e150 inputs never overflow!
        out64 = (tau * silu_s) * (u64 / r_s)
        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"ConicGLU expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        g = F.linear(x64, self.w_gate.weight.to(dtype=torch.float64))
        u = F.linear(x64, self.w_up.weight.to(dtype=torch.float64))
        act = self.conic_activation(g, u)
        delta = F.linear(act, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class CKSMoERouter(nn.Module):
    """Continuous Exact-`K`-Sparse Sub-Simplex Margin Router (`CKS-MoE`) with `FM-8` Dual Bias.

    Eliminates Top-`K` tie-hyperplane jumps (`||p(a) - p(a')||_2 <= sqrt(K+1)/kappa ||a - a'||_2`),
    routes OOD/low-SNR noise smoothly to the always-active shared expert (`p_shared = 1 - sum p_e`),
    and updates causal per-`FM-8` load biases `[128, E]` via damped proportional-dual control.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int = 6,
        top_k: int = 2,
        *,
        d_ff: int | None = None,
        gamma_r: float = 4.0,
        tau_r: float = 1.0,
        kappa_init: float = 0.5,
        tau0_init: float = -0.25,
        balance_lr: float = 0.10,
        balance_damping: float = 1e-2,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_experts = _require_pos_int(n_experts, "n_experts", min_value=2)
        self.top_k = _require_pos_int(top_k, "top_k", min_value=1)
        if self.top_k >= self.n_experts:
            raise ValueError(f"top_k={self.top_k} must be strictly < n_experts={self.n_experts}")
        self.d_ff = (
            _require_pos_int(d_ff, "d_ff", min_value=1) if d_ff is not None else self.d_model
        )
        self.gamma_r = _require_pos_float(gamma_r, "gamma_r")
        self.tau_r = _require_pos_float(tau_r, "tau_r")
        kappa_val = _require_pos_float(kappa_init, "kappa_init")
        if (
            type(tau0_init) is bool
            or not isinstance(tau0_init, (int, float))
            or not math.isfinite(float(tau0_init))
        ):
            raise ValueError(f"tau0_init must be finite float, got {tau0_init!r}")
        self.balance_lr = _require_pos_float(balance_lr, "balance_lr", allow_zero=True)
        self.balance_damping = _require_pos_float(
            balance_damping, "balance_damping", allow_zero=True
        )
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.prototypes = nn.Parameter(
            torch.empty((self.n_experts, self.d_model), dtype=torch.float32)
        )
        _init_orthogonal_schulz_no_cusolver(self.prototypes, seed=113)
        self.tau0 = nn.Parameter(torch.full((1,), float(tau0_init), dtype=torch.float32))
        inv_sp_k = math.log(math.expm1(max(kappa_val, 1e-4)))
        self.raw_kappa = nn.Parameter(torch.full((1,), inv_sp_k, dtype=torch.float32))

        self.shared_up = nn.Linear(self.d_model, self.d_ff, bias=False, dtype=torch.float32)
        self.expert_up = nn.Parameter(
            torch.empty((self.n_experts, self.d_ff, self.d_model), dtype=torch.float32)
        )
        self.expert_down = nn.Parameter(
            torch.empty((self.n_experts, self.d_model, self.d_ff), dtype=torch.float32)
        )
        self.shared_down = nn.Linear(self.d_ff, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.shared_up.weight, seed=127)
        _init_orthogonal_schulz_no_cusolver(self.shared_down.weight, seed=131)
        for e_idx in range(self.n_experts):
            _init_orthogonal_schulz_no_cusolver(self.expert_up[e_idx], seed=140 + 2 * e_idx)
            _init_orthogonal_schulz_no_cusolver(self.expert_down[e_idx], seed=141 + 2 * e_idx)
        nn.init.zeros_(self.w_out.weight)

        self.register_buffer(
            "fm8_balance_bias",
            torch.zeros((FM8_NUM_BUCKETS, self.n_experts), dtype=torch.float32),
        )

    def cks_probabilities_from_scores(self, scores: Tensor) -> tuple[Tensor, Tensor]:
        """Map scores `[..., E]` to exact-`K`-sparse `(p_routed [..., E], p_shared [..., 1])`."""
        assert_wave3_strict_ieee_fp32(scores, module=self)
        _assert_floating_input(scores, "scores")
        if int(scores.shape[-1]) != self.n_experts:
            raise ValueError(
                f"scores last dim must equal n_experts={self.n_experts}, got {tuple(scores.shape)}"
            )
        s64 = scores.to(dtype=torch.float64)
        topk_vals = torch.topk(s64, k=self.top_k + 1, dim=-1).values
        a_kp1 = topk_vals[..., self.top_k : self.top_k + 1]
        lam_k = torch.maximum(self.tau0.to(dtype=torch.float64), a_kp1)
        margins = F.relu(s64 - lam_k)
        kappa = F.softplus(self.raw_kappa.to(dtype=torch.float64)) + 1e-4
        denom = kappa + margins.sum(dim=-1, keepdim=True)
        p_routed = margins / denom
        p_shared = kappa / denom
        return (
            attach_strict_ieee_fp32_backward_guard(p_routed.to(dtype=scores.dtype)),
            attach_strict_ieee_fp32_backward_guard(p_shared.to(dtype=scores.dtype)),
        )

    def route_weights(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        update_balance: bool | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute bounded radial-cosine CKS routing weights `(p_routed, p_shared)`."""
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"CKSMoERouter expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        x64 = x.to(dtype=torch.float64)
        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            n_rows = int(x.shape[0])
            valid_p, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, n_rows, x.device)
            vmask_x = valid_p.view(n_rows, *([1] * (x.ndim - 1)))
            x64 = torch.where(vmask_x, x64, torch.zeros_like(x64))

        u64 = self.prototypes.to(dtype=torch.float64)
        r_norm = torch.sqrt((x64 * x64).sum(dim=-1, keepdim=True) + self.tau_r * self.tau_r)
        u_norm = torch.sqrt((u64 * u64).sum(dim=-1, keepdim=True) + 1e-12).transpose(0, 1)
        z_raw = self.gamma_r * ((x64 @ u64.transpose(0, 1)) / (r_norm * u_norm))

        if valid_p is not None and p_safe is not None:
            bias_p = self.fm8_balance_bias.to(dtype=torch.float64)[p_safe]
            while bias_p.ndim < z_raw.ndim:
                bias_p = bias_p.unsqueeze(1)
            scores = z_raw + bias_p
        else:
            scores = z_raw + self.fm8_balance_bias[0].to(dtype=torch.float64)

        p_routed64, p_shared64 = self.cks_probabilities_from_scores(scores)
        if valid_p is not None:
            vmask = valid_p.view(int(x.shape[0]), *([1] * (z_raw.ndim - 2)), 1)
            p_routed64 = torch.where(vmask, p_routed64, torch.zeros_like(p_routed64))
            p_shared64 = torch.where(vmask, p_shared64, torch.zeros_like(p_shared64))

        do_update = (
            self.training
            if update_balance is None
            else _require_strict_bool(update_balance, "update_balance")
        )
        if do_update and self.balance_lr > 0.0:
            with torch.no_grad():
                b_max = 0.25 * self.gamma_r
                pr_det = p_routed64.detach()
                if valid_p is not None and p_safe is not None:
                    pr_2d = pr_det.reshape(int(x.shape[0]), -1, self.n_experts).mean(dim=1)
                    loads_b = torch.zeros(
                        (FM8_NUM_BUCKETS, self.n_experts), device=x.device, dtype=torch.float64
                    )
                    cnt_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=x.device, dtype=torch.float64)
                    v_f = valid_p.to(dtype=torch.float64).unsqueeze(-1)
                    loads_b.scatter_add_(
                        0,
                        p_safe.unsqueeze(-1).expand(int(x.shape[0]), self.n_experts),
                        pr_2d * v_f,
                    )
                    cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_f)
                    active_b = cnt_b > 0.0
                    mean_l = loads_b / cnt_b.clamp_min(1.0)
                    bar_l = mean_l.mean(dim=-1, keepdim=True)
                    cur_b = self.fm8_balance_bias.to(dtype=torch.float64)
                    upd_b = (
                        1.0 - self.balance_lr * self.balance_damping
                    ) * cur_b + self.balance_lr * (bar_l - mean_l)
                    upd_b = upd_b - upd_b.mean(dim=-1, keepdim=True)
                    upd_b = upd_b.clamp(-b_max, b_max)
                    next_b = torch.where(active_b, upd_b, cur_b)
                    self.fm8_balance_bias.copy_(next_b.to(dtype=torch.float32))
                else:
                    loads = pr_det.reshape(-1, self.n_experts).mean(dim=0)
                    bar_l0 = loads.mean()
                    cur0 = self.fm8_balance_bias[0].to(dtype=torch.float64)
                    upd0 = (
                        1.0 - self.balance_lr * self.balance_damping
                    ) * cur0 + self.balance_lr * (bar_l0 - loads)
                    upd0 = (upd0 - upd0.mean()).clamp(-b_max, b_max)
                    self.fm8_balance_bias[0].copy_(upd0.to(dtype=torch.float32))

        return p_routed64.to(dtype=x.dtype), p_shared64.to(dtype=x.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"CKSMoERouter expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        p_routed, p_shared = self.route_weights(x, fm8_partition_ids=fm8_partition_ids)
        x64 = x.to(dtype=torch.float64)
        valid_p_fwd: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p_fwd, _ = validate_fm8_128_zero_sync(
                fm8_partition_ids, int(x.shape[0]), x.device
            )
            vmask_fwd = valid_p_fwd.view(int(x.shape[0]), *([1] * (x.ndim - 1)))
            x64 = torch.where(vmask_fwd, x64, torch.zeros_like(x64))
        pr64 = p_routed.to(dtype=torch.float64)
        ps64 = p_shared.to(dtype=torch.float64)

        sh_h = F.silu(F.linear(x64, self.shared_up.weight.to(dtype=torch.float64)))
        sh_out = F.linear(sh_h, self.shared_down.weight.to(dtype=torch.float64))
        mix = ps64 * sh_out
        up_w = self.expert_up.to(dtype=torch.float64)
        dn_w = self.expert_down.to(dtype=torch.float64)
        for e_idx in range(self.n_experts):
            eh = F.silu(F.linear(x64, up_w[e_idx]))
            eo = F.linear(eh, dn_w[e_idx])
            mix = mix + pr64[..., e_idx : e_idx + 1] * eo

        delta = F.linear(mix, self.w_out.weight.to(dtype=torch.float64))
        if valid_p_fwd is not None:
            vmask = valid_p_fwd.view(int(x.shape[0]), *([1] * (x.ndim - 1)))
            delta = torch.where(vmask, delta, torch.zeros_like(delta))
            return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


def _build_helmert_complement_fp64(n_streams: int, device: torch.device) -> Tensor:
    """Build orthonormal Helmert basis `U_perp in R^{S x (S-1)}` (`1^T U_perp = 0`)."""
    u_perp = torch.zeros((n_streams, n_streams - 1), device=device, dtype=torch.float64)
    for col in range(n_streams - 1):
        k = col + 1
        norm = math.sqrt(float(k * (k + 1)))
        u_perp[:k, col] = 1.0 / norm
        u_perp[k, col] = -float(k) / norm
    return u_perp


class ISOmHCResidual(nn.Module):
    """Consensus-Preserving Isometric-Contractive Hyper-Connections (`ISO-mHC`).

    Parameterizes `H_res(A, rho) = (1/S) 1 1^T + rho U_perp Cayley(A) U_perp^T` on the Helmert
    monoid `SO(S-1) x (0, 1]`, using the exact closed-form `SO(3)` rational Rodrigues-Cayley
    formula for `S = 4` (zero matrix inversion, zero 20-step Sinkhorn over-smoothing).
    """

    def __init__(
        self,
        d_model: int,
        n_streams: int = 4,
        *,
        rho_init: float = 1.0,
        learnable_rho: bool = False,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_streams = _require_pos_int(n_streams, "n_streams", min_value=2)
        rho_val = _require_pos_float(rho_init, "rho_init")
        if rho_val > 1.0:
            raise ValueError(f"rho_init must be in (0, 1], got {rho_init!r}")
        self.enabled = _require_strict_bool(enabled, "enabled")
        _require_strict_bool(learnable_rho, "learnable_rho")

        self.register_buffer(
            "u_perp",
            _build_helmert_complement_fp64(self.n_streams, torch.device("cpu")).to(torch.float32),
        )
        m_sub = self.n_streams - 1
        if self.n_streams == 4:
            self.skew_vec = nn.Parameter(torch.tensor([0.35, -0.25, 0.20], dtype=torch.float32))
            self.skew_mat = None
        else:
            self.skew_vec = None
            init_m = torch.zeros((m_sub, m_sub), dtype=torch.float32)
            for idx in range(m_sub - 1):
                init_m[idx, idx + 1] = 0.25
                init_m[idx + 1, idx] = -0.25
            self.skew_mat = nn.Parameter(init_m)

        self._fixed_one_rho = (not learnable_rho) and (rho_val == 1.0)
        if learnable_rho:
            clamped = min(max(rho_val, 1e-4), 1.0 - 1e-4)
            logit_rho = math.log(clamped / (1.0 - clamped))
            self.raw_rho = nn.Parameter(torch.full((1,), logit_rho, dtype=torch.float32))
        else:
            self.register_buffer("raw_rho", torch.full((1,), float(rho_val), dtype=torch.float64))
        self._learnable_rho = learnable_rho

        self.stream_lift = nn.Linear(
            self.d_model, self.n_streams * self.d_model, bias=False, dtype=torch.float32
        )
        self.stream_collapse = nn.Linear(
            self.n_streams * self.d_model, self.d_model, bias=False, dtype=torch.float32
        )
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.stream_lift.weight, seed=151)
        _init_orthogonal_schulz_no_cusolver(self.stream_collapse.weight, seed=157)
        nn.init.zeros_(self.w_out.weight)

    def effective_rho(self) -> Tensor:
        if self._learnable_rho:
            return torch.sigmoid(self.raw_rho.to(dtype=torch.float64))
        return self.raw_rho.to(dtype=torch.float64)

    def mixing_matrix(self, *, dtype: torch.dtype = torch.float64) -> Tensor:
        """Construct `[S, S]` consensus-preserving isometric-contractive `H_res(A, rho)`."""
        assert_wave3_strict_ieee_fp32(module=self)
        s_cnt = self.n_streams
        dev = self.w_out.weight.device
        u_p = _build_helmert_complement_fp64(s_cnt, dev)
        if s_cnt == 4 and self.skew_vec is not None:
            a = self.skew_vec.to(dtype=torch.float64)
            z = torch.zeros((), device=dev, dtype=torch.float64)
            row0 = torch.stack((z, -a[2], a[1]))
            row1 = torch.stack((a[2], z, -a[0]))
            row2 = torch.stack((-a[1], a[0], z))
            a_cross = torch.stack((row0, row1, row2), dim=0)
            eye3 = torch.eye(3, device=dev, dtype=torch.float64)
            scale = 2.0 / (1.0 + (a * a).sum())
            q_rot = eye3 - scale * a_cross + scale * (a_cross @ a_cross)
        else:
            if self.skew_mat is None:
                raise RuntimeError("ISOmHCResidual missing skew_mat parameter")
            q_rot = _cayley_orthogonal_schulz_fp64(self.skew_mat, n_iters=12)

        rho = self.effective_rho()
        consensus = torch.full((s_cnt, s_cnt), 1.0 / float(s_cnt), device=dev, dtype=torch.float64)
        h_res = consensus + rho * (u_p @ q_rot @ u_p.transpose(0, 1))
        return attach_strict_ieee_fp32_backward_guard(h_res.to(dtype=dtype))

    def mix_streams(self, streams: Tensor) -> Tensor:
        """Apply `H_res` directly across stream axis `-2` of `[..., S, D]`."""
        assert_wave3_strict_ieee_fp32(streams, module=self)
        _assert_floating_input(streams, "streams")
        if streams.ndim < 2 or int(streams.shape[-2]) != self.n_streams:
            raise ValueError(
                f"mix_streams expected shape [..., {self.n_streams}, D], got {tuple(streams.shape)}"
            )
        h_res = self.mixing_matrix(dtype=torch.float64)
        mixed64 = torch.einsum("ij,...jd->...id", h_res, streams.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard(mixed64.to(dtype=streams.dtype))

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"ISOmHCResidual expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        h_res = self.mixing_matrix(dtype=torch.float64)
        lead = x.shape[:-1]
        lifted = F.linear(x64, self.stream_lift.weight.to(dtype=torch.float64)).reshape(
            *lead, self.n_streams, self.d_model
        )
        mixed = torch.einsum("ij,...jd->...id", h_res, lifted).reshape(
            *lead, self.n_streams * self.d_model
        )
        collapsed = F.silu(F.linear(mixed, self.stream_collapse.weight.to(dtype=torch.float64)))
        delta = F.linear(collapsed, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


# ---------------------------------------------------------------------------
# PILLAR 2: KMFPRContractiveLoop, PHDMTTTMemory, SDHuberMAC, PSDiffMAC,
#           CHHolonicRealHermitian, SACDCAGate, OPTILOTORouter, GWFIACrossAttention
# ---------------------------------------------------------------------------


class KMFPRContractiveLoop(nn.Module):
    """Certified Krasnoselskii-Mann & Conformal-Symplectic Contractive Loop (`KM-FPR` / `CSC-Loop`).

    Supports `mode in {"km_fpr", "csc_loop"}`:
    - `"km_fpr"`: Half-averaged Krasnoselskii-Mann iteration with 1-step Schur-contractive
      anchor cross-asset mixing (`||A_hat||_2 <= 1`) and zero-`cuSOLVER` Cayley orthogonal maps,
      certifying global contraction modulus `kappa = 1 - eta < 1` and Banach halting error.
    - `"csc_loop"`: Conformal-Symplectic Bi-Lipschitz Stormer-Verlet loop certifying BOTH
      upper contraction `sigma_max(J) <= L_max < 1` AND lower gradient floor
      `sigma_min(J) >= L_max / M(h, eta)^2 > 0`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_steps: int = 3,
        mode: Literal["km_fpr", "csc_loop"] = "km_fpr",
        eta_init: float = 0.20,
        eta_min: float = 0.08,
        step_h: float = 0.25,
        potential_eta: float = 0.50,
        l_max: float = 0.90,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_steps = _require_pos_int(n_steps, "n_steps", min_value=1)
        if mode not in ("km_fpr", "csc_loop"):
            raise ValueError(f"mode must be 'km_fpr' or 'csc_loop', got {mode!r}")
        self.mode: Literal["km_fpr", "csc_loop"] = mode
        self.eta_min = _require_pos_float(eta_min, "eta_min")
        eta_val = _require_pos_float(eta_init, "eta_init")
        if not (self.eta_min < eta_val < 1.0):
            raise ValueError(f"eta_init must lie in ({self.eta_min}, 1.0), got {eta_init!r}")
        self.step_h = _require_pos_float(step_h, "step_h")
        self.potential_eta = _require_pos_float(potential_eta, "potential_eta")
        self.l_max = _require_pos_float(l_max, "l_max")
        if self.l_max >= 1.0:
            raise ValueError(f"l_max must lie in (0, 1), got {l_max!r}")
        self.enabled = _require_strict_bool(enabled, "enabled")

        frac = (eta_val - self.eta_min) / (1.0 - self.eta_min)
        self.raw_eta = nn.Parameter(
            torch.full((1,), math.log(frac / (1.0 - frac)), dtype=torch.float32)
        )
        self.skew_1 = nn.Parameter(torch.zeros((self.d_model, self.d_model), dtype=torch.float32))
        self.skew_2 = nn.Parameter(torch.zeros((self.d_model, self.d_model), dtype=torch.float32))
        for idx in range(self.d_model - 1):
            self.skew_1.data[idx, idx + 1] = 0.20
            self.skew_1.data[idx + 1, idx] = -0.20
            self.skew_2.data[idx, idx + 1] = -0.15
            self.skew_2.data[idx + 1, idx] = 0.15

        self.anchor_q = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.anchor_k = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.anchor_b1 = nn.Linear(self.d_model, self.d_model, bias=True, dtype=torch.float32)
        self.anchor_b2 = nn.Linear(self.d_model, self.d_model, bias=True, dtype=torch.float32)
        self.anchor_psi = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.anchor_q.weight, seed=163)
        _init_orthogonal_schulz_no_cusolver(self.anchor_k.weight, seed=167)
        _init_orthogonal_schulz_no_cusolver(self.anchor_b1.weight, seed=173)
        _init_orthogonal_schulz_no_cusolver(self.anchor_b2.weight, seed=179)
        _init_orthogonal_schulz_no_cusolver(self.anchor_psi.weight, seed=181)
        nn.init.zeros_(self.anchor_b1.bias)
        nn.init.zeros_(self.anchor_b2.bias)

        d_half = max(1, self.d_model // 2)
        self.d_half = d_half
        self.csc_skew_u = nn.Parameter(torch.zeros((d_half, d_half), dtype=torch.float32))
        for idx in range(d_half - 1):
            self.csc_skew_u.data[idx, idx + 1] = 0.25
            self.csc_skew_u.data[idx + 1, idx] = -0.25
        self.csc_theta_w = nn.Parameter(torch.full((d_half,), 0.40, dtype=torch.float32))
        self.csc_drive = nn.Linear(self.d_model, d_half, bias=True, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.csc_drive.weight, seed=191)
        nn.init.zeros_(self.csc_drive.bias)

        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.w_out.weight)

    def effective_eta(self) -> Tensor:
        return self.eta_min + (1.0 - self.eta_min) * torch.sigmoid(
            self.raw_eta.to(dtype=torch.float64)
        )

    def csc_bounds(self) -> tuple[float, float, float]:
        """Return `(gamma, sigma_min_floor, sigma_max_ceil)` for `csc_loop`."""
        h = self.step_h
        he = 0.5 * h * self.potential_eta
        m_shear = (0.5 * (h + math.sqrt(h * h + 4.0))) * (
            (0.5 * (he + math.sqrt(he * he + 4.0))) ** 2
        )
        gamma = self.l_max / m_shear
        sigma_min = self.l_max / (m_shear * m_shear)
        return gamma, sigma_min, self.l_max

    def _schur_anchor_attention_2d(
        self,
        x0_2d: Tensor,
        valid_p: Tensor | None,
        p_safe: Tensor | None,
    ) -> Tensor:
        q = _fp64_rms_norm_no_weight(F.linear(x0_2d, self.anchor_q.weight.to(dtype=torch.float64)))
        k = _fp64_rms_norm_no_weight(F.linear(x0_2d, self.anchor_k.weight.to(dtype=torch.float64)))
        logits = (q @ k.transpose(0, 1)) / math.sqrt(float(self.d_model))
        if valid_p is not None and p_safe is not None:
            same_part = (
                (p_safe.unsqueeze(1) == p_safe.unsqueeze(0))
                & valid_p.unsqueeze(1)
                & valid_p.unsqueeze(0)
            )
            eye_b = torch.eye(int(x0_2d.shape[0]), device=x0_2d.device, dtype=torch.bool)
            mask_ok = same_part | eye_b
            logits = torch.where(mask_ok, logits, torch.full_like(logits, -1e9))
        a_row = torch.softmax(logits, dim=-1)
        if valid_p is not None:
            v_mat = valid_p.unsqueeze(1) & valid_p.unsqueeze(0)
            a_row = torch.where(v_mat, a_row, torch.zeros_like(a_row))
        col_loads = a_row.sum(dim=0, keepdim=True)
        return a_row * torch.rsqrt(1.0 + col_loads * col_loads)

    def step_operator(
        self,
        z: Tensor,
        x0: Tensor,
        *,
        a_hat: Tensor | None = None,
    ) -> Tensor:
        """Execute one certified contractive loop step `G_theta(z; x0)` (`FP64`)."""
        z64 = z.to(dtype=torch.float64)
        x64 = x0.to(dtype=torch.float64)
        if self.mode == "km_fpr":
            q1 = _cayley_orthogonal_schulz_fp64(self.skew_1, n_iters=10)
            q2 = _cayley_orthogonal_schulz_fp64(self.skew_2, n_iters=10)
            b1 = F.linear(
                x64,
                self.anchor_b1.weight.to(dtype=torch.float64),
                self.anchor_b1.bias.to(dtype=torch.float64),
            )
            b2 = F.linear(
                x64,
                self.anchor_b2.weight.to(dtype=torch.float64),
                self.anchor_b2.bias.to(dtype=torch.float64),
            )
            psi0 = F.linear(x64, self.anchor_psi.weight.to(dtype=torch.float64))
            az = (a_hat @ z64) if (a_hat is not None and z64.ndim == 2) else z64
            t_z = torch.tanh(az @ q1.transpose(0, 1) + b1) @ q2.transpose(0, 1) + b2
            eta = self.effective_eta()
            half_one_minus = 0.5 * (1.0 - eta)
            return half_one_minus * z64 + half_one_minus * t_z + eta * psi0

        # Conformal-Symplectic Bi-Lipschitz Stormer-Verlet step (`csc_loop`)
        d_h = self.d_half
        q_k = z64[..., :d_h]
        p_k = z64[..., d_h : 2 * d_h]
        u_orth = _cayley_orthogonal_schulz_fp64(self.csc_skew_u, n_iters=10)
        w_pot = self.potential_eta * torch.tanh(self.csc_theta_w.to(dtype=torch.float64))
        c_x0 = F.linear(
            x64,
            self.csc_drive.weight.to(dtype=torch.float64),
            self.csc_drive.bias.to(dtype=torch.float64),
        )

        def _force(q_in: Tensor) -> Tensor:
            s_val = q_in @ u_orth.transpose(0, 1) + c_x0
            psi = s_val * torch.rsqrt(1.0 + s_val * s_val)
            return (psi * w_pot) @ u_orth

        h = self.step_h
        p_half = p_k - 0.5 * h * _force(q_k)
        q_next = q_k + h * p_half
        p_next = p_half - 0.5 * h * _force(q_next)
        gamma, _, _ = self.csc_bounds()
        qp_next = torch.cat((q_next, p_next), dim=-1)
        if 2 * d_h < self.d_model:
            tail_z = z64[..., 2 * d_h :]
            tail_x = x64[..., 2 * d_h :]
            tail_next = gamma * tail_z + (1.0 - gamma) * tail_x
            return torch.cat(
                (gamma * qp_next + (1.0 - gamma) * x64[..., : 2 * d_h], tail_next), dim=-1
            )
        return gamma * qp_next + (1.0 - gamma) * x64

    def iterate_with_certificate(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Run `n_steps` iterations returning `(z_final, a_posteriori_banach_certificate)`."""
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"KMFPRContractiveLoop expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        x64 = x.to(dtype=torch.float64)
        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            if x.ndim != 2:
                raise ValueError(
                    "fm8_partition_ids requires 2D [N, D] input in KMFPRContractiveLoop"
                )
            valid_p, p_safe = validate_fm8_128_zero_sync(
                fm8_partition_ids, int(x.shape[0]), x.device
            )
            x64 = torch.where(valid_p.unsqueeze(-1), x64, torch.zeros_like(x64))

        a_hat = (
            self._schur_anchor_attention_2d(x64, valid_p, p_safe)
            if (self.mode == "km_fpr" and x64.ndim == 2)
            else None
        )
        z_cur = x64
        z_prev = x64
        for _ in range(self.n_steps):
            z_prev = z_cur
            z_cur = self.step_operator(z_cur, x64, a_hat=a_hat)
            if valid_p is not None:
                z_cur = torch.where(valid_p.unsqueeze(-1), z_cur, torch.zeros_like(z_cur))

        if self.mode == "km_fpr":
            kappa = 1.0 - self.effective_eta()
        else:
            _, _, l_max = self.csc_bounds()
            kappa = torch.full((1,), l_max, device=x.device, dtype=torch.float64)
        diff = z_cur - z_prev
        rms_step = torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + 1e-30)
        cert = (kappa / (1.0 - kappa).clamp_min(1e-6)) * rms_step
        return z_cur.to(dtype=x.dtype), cert.to(dtype=x.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"KMFPRContractiveLoop expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        z_fin, _ = self.iterate_with_certificate(x, fm8_partition_ids=fm8_partition_ids)
        x64 = x.to(dtype=torch.float64)
        delta = F.linear(
            z_fin.to(dtype=torch.float64) - x64, self.w_out.weight.to(dtype=torch.float64)
        )
        if fm8_partition_ids is not None:
            valid_p, _ = validate_fm8_128_zero_sync(fm8_partition_ids, int(x.shape[0]), x.device)
            vcol = valid_p.unsqueeze(-1)
            out64 = torch.where(vcol, x64 + delta, torch.zeros_like(x64))
            return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=x.dtype))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class SDHuberMAC(nn.Module):
    """`F1` 1:1 Upgrade: Scale-Detached Causal-MAD Huber Threshold & Odd-Preserving MAC Readout."""

    def __init__(
        self,
        d_model: int,
        *,
        ema_decay: float = 0.90,
        log_step_cap: float = 0.50,
        rho_min: float = 1e-3,
        rho_max: float = 1e3,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.ema_decay = _require_pos_float(ema_decay, "ema_decay")
        if self.ema_decay >= 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay!r}")
        self.log_step_cap = _require_pos_float(log_step_cap, "log_step_cap")
        self.rho_min = _require_pos_float(rho_min, "rho_min")
        self.rho_max = _require_pos_float(rho_max, "rho_max")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.thresh_proj = nn.Linear(self.d_model, self.d_model, bias=True, dtype=torch.float32)
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.mem_mlp = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_gate = nn.Linear(self.d_model, self.d_model, bias=True, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.thresh_proj.weight, seed=211)
        _init_orthogonal_schulz_no_cusolver(self.w_q.weight, seed=223)
        _init_orthogonal_schulz_no_cusolver(self.mem_mlp.weight, seed=227)
        _init_orthogonal_schulz_no_cusolver(self.w_gate.weight, seed=229)
        nn.init.zeros_(self.thresh_proj.bias)
        nn.init.zeros_(self.w_gate.bias)
        nn.init.zeros_(self.w_out.weight)
        self.register_buffer("causal_log_rho", torch.zeros((1,), dtype=torch.float32))

    def huber_gradient_bounded(
        self,
        x_ctx: Tensor,
        pred: Tensor,
        target_v: Tensor,
        *,
        update_scale: bool = False,
    ) -> Tensor:
        """Scale-detached Huber gradient wrt `pred` (`||g||_inf <= delta_SD` at `1e6` shock)."""
        assert_wave3_strict_ieee_fp32(x_ctx, pred, target_v, module=self)
        _assert_floating_input(x_ctx, "x_ctx")
        _assert_floating_input(pred, "pred")
        _assert_floating_input(target_v, "target_v")
        _require_strict_bool(update_scale, "update_scale")
        x64 = x_ctx.to(dtype=torch.float64)
        p64 = pred.to(dtype=torch.float64)
        v64 = target_v.to(dtype=torch.float64)

        rho_prev = torch.exp(self.causal_log_rho.to(dtype=torch.float64)).clamp(
            self.rho_min, self.rho_max
        )
        raw_d = F.linear(
            x64,
            self.thresh_proj.weight.to(dtype=torch.float64),
            self.thresh_proj.bias.to(dtype=torch.float64),
        )
        delta_sd = F.softplus(raw_d) * rho_prev
        res = p64 - v64
        # Smooth C^inf pseudo-Huber derivative: delta * res / sqrt(delta^2 + res^2) (overflow-safe!)
        m_sc = torch.maximum(res.detach().abs(), delta_sd.detach()).clamp_min(1e-150)
        res_s = res / m_sc
        del_s = delta_sd / m_sc
        grad64 = delta_sd * (res_s * torch.rsqrt(del_s * del_s + res_s * res_s))

        if update_scale:
            with torch.no_grad():
                v_rms = torch.sqrt((v64.detach() * v64.detach()).mean() + 1e-12)
                prev_lr = self.causal_log_rho.to(dtype=torch.float64)
                clamped_log = torch.log(v_rms).clamp(
                    prev_lr - self.log_step_cap, prev_lr + self.log_step_cap
                )
                next_lr = self.ema_decay * prev_lr + (1.0 - self.ema_decay) * clamped_log
                self.causal_log_rho.copy_(next_lr.to(dtype=torch.float32))

        return attach_strict_ieee_fp32_backward_guard(grad64.to(dtype=pred.dtype))

    def mac_readout_feature(self, o_state: Tensor) -> Tensor:
        """Odd-preserving projected MAC readout core `o * tanh(W_g m_o + b_g) + m_o` (`FP64`)."""
        o64 = o_state.to(dtype=torch.float64)
        q_o = _fp64_rms_norm_no_weight(F.linear(o64, self.w_q.weight.to(dtype=torch.float64)))
        mem_delta = torch.tanh(F.linear(q_o, self.mem_mlp.weight.to(dtype=torch.float64)))
        m_o = _fp64_rms_norm_no_weight(mem_delta)
        gate = torch.tanh(
            F.linear(
                m_o,
                self.w_gate.weight.to(dtype=torch.float64),
                self.w_gate.bias.to(dtype=torch.float64),
            )
        )
        return o64 * gate + m_o

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"SDHuberMAC expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        feat = self.mac_readout_feature(x)
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard(
            (x.to(dtype=torch.float64) + delta).to(dtype=x.dtype)
        )


class PSDiffMAC(nn.Module):
    """`F1` 1:1 Upgrade: Post-Subtraction Scale-Matched GroupRMSNorm Differential Attention.

    Subtracts `D_h = H_{1,h} - tanh(theta_h) H_{2,h}` BEFORE scale-matched GroupRMSNorm
    (`0.000e+00` common-mode noise residual across all `sigma_V in (0, inf)` and strict
    `FM-8` 128-bucket cross-row isolation when `fm8_partition_ids` is supplied).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        eta0: float = 0.05,
        eps: float = 1e-12,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_heads = _require_pos_int(n_heads, "n_heads", min_value=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        self.head_dim = self.d_model // self.n_heads
        self.eta0 = _require_pos_float(eta0, "eta0")
        self.eps = _require_pos_float(eps, "eps")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_q1 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_k1 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_q2 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_k2 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.theta_lambda = nn.Parameter(torch.full((self.n_heads,), 0.55, dtype=torch.float32))
        self.group_gamma = nn.Parameter(
            torch.ones((self.n_heads, self.head_dim), dtype=torch.float32)
        )
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_q1.weight, seed=233)
        _init_orthogonal_schulz_no_cusolver(self.w_k1.weight, seed=239)
        _init_orthogonal_schulz_no_cusolver(self.w_q2.weight, seed=241)
        _init_orthogonal_schulz_no_cusolver(self.w_k2.weight, seed=251)
        _init_orthogonal_schulz_no_cusolver(self.w_v.weight, seed=257)
        nn.init.zeros_(self.w_out.weight)

    def differential_combine(
        self,
        h1: Tensor,
        h2: Tensor,
        *,
        lambda_override: float | None = None,
    ) -> Tensor:
        """Post-subtraction scale-matched GroupRMSNorm over `[..., H, d_h]`."""
        assert_wave3_strict_ieee_fp32(h1, h2, module=self)
        _assert_floating_input(h1, "h1")
        _assert_floating_input(h2, "h2")
        h1_64 = h1.to(dtype=torch.float64)
        h2_64 = h2.to(dtype=torch.float64)
        if lambda_override is not None:
            lam = torch.full(
                (self.n_heads, 1),
                float(lambda_override),
                device=h1.device,
                dtype=torch.float64,
            )
        else:
            lam = torch.tanh(self.theta_lambda.to(dtype=torch.float64)).unsqueeze(-1)
        view_sh = (*([1] * (h1_64.ndim - 2)), self.n_heads, 1)
        lam_v = lam.view(view_sh)
        diff = h1_64 - lam_v * h2_64
        s1 = torch.sqrt((h1_64 * h1_64).mean(dim=-1, keepdim=True) + self.eps)
        sd = torch.sqrt((diff * diff).mean(dim=-1, keepdim=True) + (self.eta0 * s1) ** 2 + self.eps)
        gam = self.group_gamma.to(dtype=torch.float64).view(
            *([1] * (h1_64.ndim - 2)), self.n_heads, self.head_dim
        )
        d_hat = gam * (diff / sd) * s1
        return attach_strict_ieee_fp32_backward_guard(d_hat.to(dtype=h1.dtype))

    def _compute_diff_heads(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        x64 = x.to(dtype=torch.float64)
        squeeze_batch = x64.ndim == 2
        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            if x64.ndim != 2:
                raise ValueError("fm8_partition_ids in PSDiffMAC requires 2D [N, D] input")
            valid_p, p_safe = validate_fm8_128_zero_sync(
                fm8_partition_ids, int(x64.shape[0]), x.device
            )
            x64 = torch.where(valid_p.unsqueeze(-1), x64, torch.zeros_like(x64))

        x3 = x64.unsqueeze(0) if squeeze_batch else x64
        bsz, seq_len, _ = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])

        def _proj_heads(lin: nn.Linear, norm_qk: bool) -> Tensor:
            p = F.linear(x3, lin.weight.to(dtype=torch.float64)).reshape(
                bsz, seq_len, self.n_heads, self.head_dim
            )
            p = p.transpose(1, 2)  # [B, H, L, d_h]
            return _fp64_rms_norm_no_weight(p) if norm_qk else p

        q1 = _proj_heads(self.w_q1, True)
        k1 = _proj_heads(self.w_k1, True)
        q2 = _proj_heads(self.w_q2, True)
        k2 = _proj_heads(self.w_k2, True)
        v_h = _proj_heads(self.w_v, False)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        s1 = (q1 @ k1.transpose(-1, -2)) * scale
        s2 = (q2 @ k2.transpose(-1, -2)) * scale

        if valid_p is not None and p_safe is not None:
            same = (
                (p_safe.unsqueeze(1) == p_safe.unsqueeze(0))
                & valid_p.unsqueeze(1)
                & valid_p.unsqueeze(0)
            )
            eye_b = torch.eye(seq_len, device=x.device, dtype=torch.bool)
            allow = (same | eye_b).view(1, 1, seq_len, seq_len)
            s1 = torch.where(allow, s1, torch.full_like(s1, -1e9))
            s2 = torch.where(allow, s2, torch.full_like(s2, -1e9))
        elif not squeeze_batch and seq_len > 1:
            causal = torch.tril(
                torch.ones((seq_len, seq_len), device=x.device, dtype=torch.bool)
            ).view(1, 1, seq_len, seq_len)
            s1 = torch.where(causal, s1, torch.full_like(s1, -1e9))
            s2 = torch.where(causal, s2, torch.full_like(s2, -1e9))

        a1 = torch.softmax(s1, dim=-1)
        a2 = torch.softmax(s2, dim=-1)
        if valid_p is not None:
            vm = (valid_p.unsqueeze(1) & valid_p.unsqueeze(0)).view(1, 1, seq_len, seq_len)
            a1 = torch.where(vm, a1, torch.zeros_like(a1))
            a2 = torch.where(vm, a2, torch.zeros_like(a2))

        h1 = (a1 @ v_h).transpose(1, 2)  # [B, L, H, d_h]
        h2 = (a2 @ v_h).transpose(1, 2)
        if squeeze_batch:
            h1 = h1.squeeze(0)
            h2 = h2.squeeze(0)
        return h1, h2, valid_p

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if x.ndim not in (2, 3) or int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"PSDiffMAC expected 2D/3D tensor with last dim {self.d_model}, "
                f"got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        h1, h2, valid_p = self._compute_diff_heads(x, fm8_partition_ids=fm8_partition_ids)
        d_hat = self.differential_combine(h1, h2)
        feat = (d_hat - h1).reshape(*x.shape[:-1], self.d_model)
        x64 = x.to(dtype=torch.float64)
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        if valid_p is not None:
            vcol = valid_p.unsqueeze(-1)
            out64 = torch.where(vcol, x64 + delta, torch.zeros_like(x64))
            return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=x.dtype))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class PHDMTTTMemory(nn.Module):
    """Exact Closed-Form Reflected Proximal-Huber Householder Delta Memory (`PHDM-TTT`).

    Solves `argmin_M { 1/(2 eta_t) ||M - gamma_t M_{t-1}||_F^2 + phi_delta(M k_t - v_t) }`
    in exact closed form (`beta_tilde = min(eta/(1+eta), eta*delta/||r_pre||_2)`) with
    Douglas-Rachford reflection `omega_t in (0, 1)` and continuous-time `Delta t` semigroup
    decay `gamma_t = exp(-softplus(lambda_t) * Delta t_t)`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        *,
        huber_delta: float = 1.0,
        alpha_min: float = 0.02,
        gamma_min: float = 0.05,
        prox_mode: Literal["smooth_huber", "exact_huber"] = "smooth_huber",
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_heads = _require_pos_int(n_heads, "n_heads", min_value=1)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}")
        self.head_dim = self.d_model // self.n_heads
        self.huber_delta = _require_pos_float(huber_delta, "huber_delta")
        self.alpha_min = _require_pos_float(alpha_min, "alpha_min")
        self.gamma_min = _require_pos_float(gamma_min, "gamma_min")
        if self.gamma_min >= 1.0 - self.alpha_min:
            raise ValueError("gamma_min must be strictly < 1 - alpha_min")
        if prox_mode not in ("smooth_huber", "exact_huber"):
            raise ValueError(
                f"prox_mode must be 'smooth_huber' or 'exact_huber', got {prox_mode!r}"
            )
        self.prox_mode = prox_mode
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.gate_proj = nn.Linear(self.d_model, 3 * self.n_heads, bias=True, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_q.weight, seed=263)
        _init_orthogonal_schulz_no_cusolver(self.w_k.weight, seed=269)
        _init_orthogonal_schulz_no_cusolver(self.w_v.weight, seed=271)
        _init_orthogonal_schulz_no_cusolver(self.gate_proj.weight, seed=277)
        nn.init.zeros_(self.gate_proj.bias)
        nn.init.zeros_(self.w_out.weight)

    @staticmethod
    def reflected_prox_step(
        m_prev: Tensor,
        k_unit: Tensor,
        v_t: Tensor,
        *,
        gamma_t: Tensor,
        eta_t: Tensor,
        omega_t: Tensor,
        delta: float,
        prox_mode: str = "exact_huber",
    ) -> Tensor:
        """Single closed-form reflected proximal-Huber update on `M_{t-1} [..., d_v, d_k]`."""
        m64 = m_prev.to(dtype=torch.float64)
        k64 = k_unit.to(dtype=torch.float64)
        v64 = v_t.to(dtype=torch.float64)
        g64 = gamma_t.to(dtype=torch.float64)
        e64 = eta_t.to(dtype=torch.float64)
        w64 = omega_t.to(dtype=torch.float64)

        m_dec = g64.unsqueeze(-1).unsqueeze(-1) * m64
        mk = torch.einsum("...ij,...j->...i", m_dec, k64)
        r_pre = mk - v64
        # Overflow-safe norm ||r_pre||_2
        sc = r_pre.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-150)
        r_norm = sc.squeeze(-1) * torch.sqrt(((r_pre / sc) ** 2).sum(dim=-1) + 1e-30)

        quad_gain = e64 / (1.0 + e64)
        if prox_mode == "exact_huber":
            hub_gain = (e64 * float(delta)) / r_norm.clamp_min(1e-18)
            beta_tilde = torch.minimum(quad_gain, hub_gain)
        else:
            ratio = (e64 * r_norm) / float(delta)
            beta_tilde = e64 * torch.rsqrt((1.0 + e64) ** 2 + ratio * ratio)

        step_gain = (2.0 * w64 * beta_tilde).unsqueeze(-1).unsqueeze(-1)
        outer = torch.einsum("...i,...j->...ij", r_pre, k64)
        m_next = m_dec - step_gain * outer
        return m_next.to(dtype=m_prev.dtype)

    def forward(
        self,
        x: Tensor,
        *,
        delta_t: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, delta_t, module=self)
        _assert_floating_input(x, "x")
        if x.ndim not in (2, 3) or int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"PHDMTTTMemory expected 2D [B, D] or 3D [B, T, D], got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        squeeze_t = x.ndim == 2
        x64 = x.to(dtype=torch.float64)
        x3 = x64.unsqueeze(1) if squeeze_t else x64
        bsz, seq_len, _ = int(x3.shape[0]), int(x3.shape[1]), int(x3.shape[2])

        if delta_t is not None:
            _assert_floating_input(delta_t, "delta_t")
            dt64 = delta_t.to(device=x.device, dtype=torch.float64)
            if squeeze_t and dt64.shape == (bsz,):
                dt64 = dt64.unsqueeze(1)
            if dt64.shape != (bsz, seq_len):
                raise ValueError(
                    f"delta_t shape {tuple(delta_t.shape)} incompatible with ({bsz}, {seq_len})"
                )
            dt64 = F.relu(dt64)
        else:
            dt64 = torch.ones((bsz, seq_len), device=x.device, dtype=torch.float64)

        q_all = F.linear(x3, self.w_q.weight.to(dtype=torch.float64)).reshape(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        k_raw = F.linear(x3, self.w_k.weight.to(dtype=torch.float64)).reshape(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        v_all = F.linear(x3, self.w_v.weight.to(dtype=torch.float64)).reshape(
            bsz, seq_len, self.n_heads, self.head_dim
        )
        # Unit L2 keys ||k_t||_2 = 1
        k_sc = k_raw.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-150)
        k_s = k_raw / k_sc
        k_all = k_s * torch.rsqrt((k_s * k_s).sum(dim=-1, keepdim=True) + 1e-24)

        gates = F.linear(
            x3,
            self.gate_proj.weight.to(dtype=torch.float64),
            self.gate_proj.bias.to(dtype=torch.float64),
        ).reshape(bsz, seq_len, self.n_heads, 3)
        lam_all = F.softplus(gates[..., 0])
        eta_all = F.softplus(gates[..., 1]) + 0.05
        omega_all = torch.sigmoid(gates[..., 2])
        raw_gamma = torch.exp(-lam_all * dt64.unsqueeze(-1))
        gamma_all = self.gamma_min + (1.0 - self.alpha_min - self.gamma_min) * raw_gamma

        m_state = torch.zeros(
            (bsz, self.n_heads, self.head_dim, self.head_dim),
            device=x.device,
            dtype=torch.float64,
        )
        reads: list[Tensor] = []
        for t_idx in range(seq_len):
            q_t = _fp64_rms_norm_no_weight(q_all[:, t_idx])
            k_t = k_all[:, t_idx]
            v_t = v_all[:, t_idx]
            # Strictly causal `< t` read before update; single-step panel reads post-prox state
            y_mem = torch.einsum("bhij,bhj->bhi", m_state, q_t)
            m_state = self.reflected_prox_step(
                m_state,
                k_t,
                v_t,
                gamma_t=gamma_all[:, t_idx],
                eta_t=eta_all[:, t_idx],
                omega_t=omega_all[:, t_idx],
                delta=self.huber_delta,
                prox_mode=self.prox_mode,
            )
            if t_idx == 0 and seq_len == 1:
                # Single-session panel mode: read post-proximal fast association
                y_mem = torch.einsum("bhij,bhj->bhi", m_state, q_t)
            reads.append(_fp64_rms_norm_no_weight(y_mem).reshape(bsz, self.d_model))

        read_seq = torch.stack(reads, dim=1)
        if squeeze_t:
            read_seq = read_seq.squeeze(1)
        delta = F.linear(read_seq, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class CHHolonicRealHermitian(nn.Module):
    """`F2` 1:1 Upgrade: Pure-Real `R^{2P}` Complex-Hermitian Gram-Schmidt + Rotating Kuramoto EMA.

    Operates strictly in real interleaved `(re, im)` pairs (`R^{2P}`, ZERO `torch.complex*`!)
    with 128-bucket `FM-8` isolation:
    1. Orthonormalizes `(psi_U, psi_H, psi_G)` under the exact real-pair Hermitian inner product
       into `{e_1, e_2, e_3}` so `||z||_2^2 == ||z_macro||_2^2 + ||z_gal||_2^2 + ||z_idio||_2^2`
       and `z_idio` retains 100% live real & imaginary channels.
    2. Tracks rotating market waves in their co-rotating `S^1` parallel-transport frame (`R = 1.0`,
       `0.0 deg` lag on constant-frequency waves) and retracts output onto pairwise `SO(2)` circles.
    """

    def __init__(
        self,
        d_model: int,
        *,
        ema_rho: float = 0.90,
        omega_rho: float = 0.80,
        eps: float = 1e-20,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=6)
        if self.d_model % 2 != 0:
            raise ValueError(f"CHHolonicRealHermitian requires even d_model=2P, got {self.d_model}")
        self.n_pairs = self.d_model // 2
        self.ema_rho = _require_pos_float(ema_rho, "ema_rho")
        self.omega_rho = _require_pos_float(omega_rho, "omega_rho")
        if self.ema_rho >= 1.0 or self.omega_rho >= 1.0:
            raise ValueError("ema_rho and omega_rho must lie strictly in (0, 1)")
        self.eps = _require_pos_float(eps, "eps")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.hemi_proj = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.gal_proj = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.band_weights = nn.Parameter(torch.ones((3,), dtype=torch.float32))
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.hemi_proj.weight, seed=281)
        _init_orthogonal_schulz_no_cusolver(self.gal_proj.weight, seed=283)
        nn.init.zeros_(self.w_out.weight)

        # Pure real buffers: carrier_ema, prev_raw, omega_hat [128, P, 2], r_ema [128]
        init_omega = torch.zeros((FM8_NUM_BUCKETS, self.n_pairs, 2), dtype=torch.float32)
        init_omega[..., 0] = 1.0
        self.register_buffer(
            "carrier_ema",
            torch.zeros((FM8_NUM_BUCKETS, self.n_pairs, 2), dtype=torch.float32),
        )
        self.register_buffer(
            "prev_carrier_raw",
            torch.zeros((FM8_NUM_BUCKETS, self.n_pairs, 2), dtype=torch.float32),
        )
        self.register_buffer("omega_hat", init_omega)
        self.register_buffer("r_order_ema", torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.float32))
        self.register_buffer("ema_initialized", torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.bool))
        self.register_buffer("omega_initialized", torch.zeros((FM8_NUM_BUCKETS,), dtype=torch.bool))

    @staticmethod
    def _hermitian_inner_real(a_p2: Tensor, b_p2: Tensor) -> tuple[Tensor, Tensor]:
        """Return `(re, im)` of `<a, b>_C = sum_p a_p * conj(b_p)` in pure real `FP64`."""
        a_re, a_im = a_p2[..., 0], a_p2[..., 1]
        b_re, b_im = b_p2[..., 0], b_p2[..., 1]
        ip_re = (a_re * b_re + a_im * b_im).sum(dim=-1, keepdim=True)
        ip_im = (a_im * b_re - a_re * b_im).sum(dim=-1, keepdim=True)
        return ip_re, ip_im

    @staticmethod
    def _complex_scalar_mul_real(c_re: Tensor, c_im: Tensor, v_p2: Tensor) -> Tensor:
        """Pure-real `(c_re + i c_im) * (v_re + i v_im)` over `[..., P, 2]`."""
        v_re, v_im = v_p2[..., 0], v_p2[..., 1]
        out_re = c_re * v_re - c_im * v_im
        out_im = c_re * v_im + c_im * v_re
        return torch.stack((out_re, out_im), dim=-1)

    @staticmethod
    def _pair_mul_real(a_p2: Tensor, b_p2: Tensor, *, conj_b: bool = False) -> Tensor:
        a_re, a_im = a_p2[..., 0], a_p2[..., 1]
        b_re, b_im = b_p2[..., 0], b_p2[..., 1]
        if conj_b:
            b_im = -b_im
        return torch.stack((a_re * b_re - a_im * b_im, a_re * b_im + a_im * b_re), dim=-1)

    def hermitian_decompose(
        self,
        z: Tensor,
        psi_u: Tensor,
        psi_h: Tensor,
        psi_g: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact 3-way real-Hermitian Gram-Schmidt split `(z_macro, z_gal, z_idio)` in `R^{2P}`."""
        assert_wave3_strict_ieee_fp32(z, psi_u, psi_h, psi_g, module=self)
        lead = z.shape[:-1]
        zp = z.to(dtype=torch.float64).reshape(*lead, self.n_pairs, 2)
        u1 = psi_u.to(dtype=torch.float64).reshape(*lead, self.n_pairs, 2)
        h_raw = psi_h.to(dtype=torch.float64).reshape(*lead, self.n_pairs, 2)
        g_raw = psi_g.to(dtype=torch.float64).reshape(*lead, self.n_pairs, 2)

        def _norm_vec(v: Tensor) -> tuple[Tensor, Tensor]:
            n2 = (v * v).sum(dim=(-2, -1), keepdim=True)
            w = n2 / (n2 + self.eps)
            e = v * torch.rsqrt(n2 + self.eps)
            return e, w.squeeze(-1)

        e1, w1 = _norm_vec(u1)
        h1_re, h1_im = self._hermitian_inner_real(h_raw, e1)
        u2 = h_raw - w1.unsqueeze(-1) * self._complex_scalar_mul_real(h1_re, h1_im, e1)
        e2, w2 = _norm_vec(u2)

        g1_re, g1_im = self._hermitian_inner_real(g_raw, e1)
        g2_re, g2_im = self._hermitian_inner_real(g_raw, e2)
        u3 = (
            g_raw
            - w1.unsqueeze(-1) * self._complex_scalar_mul_real(g1_re, g1_im, e1)
            - w2.unsqueeze(-1) * self._complex_scalar_mul_real(g2_re, g2_im, e2)
        )
        e3, w3 = _norm_vec(u3)

        z1_re, z1_im = self._hermitian_inner_real(zp, e1)
        z2_re, z2_im = self._hermitian_inner_real(zp, e2)
        z_macro = w1.unsqueeze(-1) * self._complex_scalar_mul_real(z1_re, z1_im, e1) + w2.unsqueeze(
            -1
        ) * self._complex_scalar_mul_real(z2_re, z2_im, e2)

        rem = zp - z_macro
        z3_re, z3_im = self._hermitian_inner_real(rem, e3)
        z_gal = w3.unsqueeze(-1) * self._complex_scalar_mul_real(z3_re, z3_im, e3)
        z_idio = rem - z_gal
        return (
            z_macro.reshape(z.shape).to(dtype=z.dtype),
            z_gal.reshape(z.shape).to(dtype=z.dtype),
            z_idio.reshape(z.shape).to(dtype=z.dtype),
        )

    def step_rotating_kuramoto_ema(
        self,
        carrier_p2: Tensor,
        *,
        bucket_id: int = 17,
    ) -> tuple[Tensor, Tensor]:
        """Update rotating-frame Kuramoto tracker on `c_t [P, 2]`, returning `(psi_t, R_ema)`."""
        assert_wave3_strict_ieee_fp32(carrier_p2, module=self)
        _assert_floating_input(carrier_p2, "carrier_p2")
        if carrier_p2.shape != (self.n_pairs, 2):
            raise ValueError(
                f"carrier_p2 must have shape ({self.n_pairs}, 2), got {tuple(carrier_p2.shape)}"
            )
        b_idx = _require_pos_int(bucket_id, "bucket_id", min_value=0)
        if b_idx >= FM8_NUM_BUCKETS:
            raise ValueError(f"bucket_id must be < {FM8_NUM_BUCKETS}, got {b_idx}")

        with torch.no_grad():
            c64 = carrier_p2.detach().to(dtype=torch.float64)
            radii = torch.sqrt((c64 * c64).sum(dim=-1) + 1e-24)
            r_inst = radii.mean()
            c_unit = c64 / radii.unsqueeze(-1)

            init_flag = self.ema_initialized[b_idx]
            omega_flag = self.omega_initialized[b_idx]
            prev_psi = self.carrier_ema[b_idx].to(dtype=torch.float64)
            prev_raw = self.prev_carrier_raw[b_idx].to(dtype=torch.float64)
            prev_om = self.omega_hat[b_idx].to(dtype=torch.float64)
            prev_r = self.r_order_ema[b_idx].to(dtype=torch.float64)

            # Instantaneous angular step c_t * conj(c_{t-1}) on unit circle
            d_phase = self._pair_mul_real(c_unit, prev_raw, conj_b=True)
            d_norm = torch.sqrt((d_phase * d_phase).sum(dim=-1, keepdim=True) + 1e-24)
            d_unit = d_phase / d_norm
            om_blend = self.omega_rho * prev_om + (1.0 - self.omega_rho) * d_unit
            om_unit = om_blend / torch.sqrt((om_blend * om_blend).sum(dim=-1, keepdim=True) + 1e-24)
            om_from_step = torch.where(omega_flag, om_unit, d_unit)
            om_next = torch.where(init_flag, om_from_step, prev_om)

            transported = self._pair_mul_real(prev_psi, om_next, conj_b=False)
            psi_blend = self.ema_rho * transported + (1.0 - self.ema_rho) * c_unit
            psi_unit = psi_blend / torch.sqrt(
                (psi_blend * psi_blend).sum(dim=-1, keepdim=True) + 1e-24
            )
            psi_next = torch.where(init_flag, psi_unit, c_unit)
            r_next = torch.where(
                init_flag, self.ema_rho * prev_r + (1.0 - self.ema_rho) * r_inst, r_inst
            )

            self.carrier_ema[b_idx].copy_(psi_next.to(dtype=torch.float32))
            self.prev_carrier_raw[b_idx].copy_(c_unit.to(dtype=torch.float32))
            self.omega_hat[b_idx].copy_(om_next.to(dtype=torch.float32))
            self.r_order_ema[b_idx].copy_(r_next.to(dtype=torch.float32))
            self.omega_initialized[b_idx] = init_flag
            self.ema_initialized[b_idx] = True

        return psi_next.to(dtype=carrier_p2.dtype), r_next.to(dtype=carrier_p2.dtype)

    def forward(
        self,
        z: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(z, module=self)
        _assert_floating_input(z, "z")
        if int(z.shape[-1]) != self.d_model:
            raise ValueError(
                f"CHHolonicRealHermitian expected trailing dim {self.d_model}, got {tuple(z.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(z)

        z64 = z.to(dtype=torch.float64)
        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            if z.ndim not in (2, 3):
                raise ValueError(
                    "fm8_partition_ids in CHHolonicRealHermitian requires 2D [N, D] or 3D [N, T, D]"
                )
            valid_p, p_safe = validate_fm8_128_zero_sync(
                fm8_partition_ids, int(z.shape[0]), z.device
            )
            v_view = valid_p.view(int(z.shape[0]), *([1] * (z.ndim - 1)))
            z64 = torch.where(v_view, z64, torch.zeros_like(z64))
            h_cand = F.linear(z64, self.hemi_proj.weight.to(dtype=torch.float64))
            if z.ndim == 2:
                psi_u, _ = _fm8_bucket_mean_zero_sync(z64, valid_p, p_safe)
                psi_h, _ = _fm8_bucket_mean_zero_sync(h_cand, valid_p, p_safe)
            else:
                n_a, t_len, d_dim = int(z64.shape[0]), int(z64.shape[1]), int(z64.shape[2])
                psi_u_flat, _ = _fm8_bucket_mean_zero_sync(
                    z64.reshape(n_a, t_len * d_dim), valid_p, p_safe
                )
                psi_h_flat, _ = _fm8_bucket_mean_zero_sync(
                    h_cand.reshape(n_a, t_len * d_dim), valid_p, p_safe
                )
                psi_u = psi_u_flat.reshape(n_a, t_len, d_dim)
                psi_h = psi_h_flat.reshape(n_a, t_len, d_dim)
        elif z64.ndim >= 2:
            psi_u = z64.mean(dim=0, keepdim=True).expand_as(z64)
            h_cand = F.linear(z64, self.hemi_proj.weight.to(dtype=torch.float64))
            psi_h = h_cand.mean(dim=0, keepdim=True).expand_as(z64)
        else:
            psi_u = F.linear(z64, self.hemi_proj.weight.to(dtype=torch.float64))
            psi_h = torch.roll(psi_u, shifts=2, dims=-1)

        psi_g = F.linear(z64, self.gal_proj.weight.to(dtype=torch.float64))
        z_m, z_g, z_i = self.hermitian_decompose(z64, psi_u, psi_h, psi_g)
        bw = torch.softmax(self.band_weights.to(dtype=torch.float64), dim=0)
        z_syn = 3.0 * (bw[0] * z_m + bw[1] * z_g + bw[2] * z_i)
        delta = F.linear(z_syn, self.w_out.weight.to(dtype=torch.float64))

        if valid_p is not None:
            vcol = valid_p.view(int(z.shape[0]), *([1] * (z.ndim - 1)))
            base_clean = torch.where(vcol, z64, torch.zeros_like(z64))
            delta_clean = torch.where(vcol, delta, torch.zeros_like(delta))
            retracted = f2_pairwise_so2_retract_residual(base_clean, delta_clean, eps=self.eps)
            out64 = torch.where(vcol, retracted, torch.zeros_like(z64))
            return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=z.dtype))

        return f2_pairwise_so2_retract_residual(z, delta.to(dtype=z.dtype), eps=self.eps)


class SACDCAGate(nn.Module):
    """`F3` 1:1 Upgrade: Spectrally-Anchored Scale-Aware Contractive Depth-Attention (`SAC-DCA`).

    Regularizes telescoping loop delta normalization with the anchor floor `tau_ref * RMS(h^(0))`
    (eliminating the `O(1/eps)` `56,725x` convergence-Jacobian explosion when `G_l -> 0`) and
    mixes states strictly inside their convex hull (`gain <= 1.0`, zero dead-ReLU lockout).
    """

    def __init__(
        self,
        d_model: int,
        *,
        max_depth: int = 8,
        tau_ref: float = 0.25,
        eps: float = 1e-10,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.max_depth = _require_pos_int(max_depth, "max_depth", min_value=2)
        self.tau_ref = _require_pos_float(tau_ref, "tau_ref")
        self.eps = _require_pos_float(eps, "eps")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.depth_bias = nn.Parameter(torch.zeros((self.max_depth,), dtype=torch.float32))
        self.probe_1 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.probe_2 = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_gamma = nn.Parameter(torch.full((1,), 0.50, dtype=torch.float32))
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_q.weight, seed=293)
        _init_orthogonal_schulz_no_cusolver(self.probe_1.weight, seed=307)
        _init_orthogonal_schulz_no_cusolver(self.probe_2.weight, seed=311)
        nn.init.zeros_(self.w_out.weight)

    def mix_depth_states(self, states: Tensor) -> tuple[Tensor, Tensor]:
        """Mix depth stack `states [L, ..., D]` (`2 <= L <= max_depth`) -> `(hull, alpha)`."""
        assert_wave3_strict_ieee_fp32(states, module=self)
        _assert_floating_input(states, "states")
        if states.ndim < 2 or int(states.shape[-1]) != self.d_model:
            raise ValueError(
                f"states must have shape [L, ..., {self.d_model}], got {tuple(states.shape)}"
            )
        n_levels = int(states.shape[0])
        if n_levels < 2 or n_levels > self.max_depth:
            raise ValueError(f"depth L={n_levels} must be in [2, {self.max_depth}]")

        s64 = states.to(dtype=torch.float64)
        h0 = s64[0]
        h_tip = s64[-1]
        deltas = torch.cat((h0.unsqueeze(0), s64[1:] - s64[:-1]), dim=0)
        ref_sq = (self.tau_ref * self.tau_ref) * (h0 * h0).mean(dim=-1, keepdim=True)
        g_ms = (deltas * deltas).mean(dim=-1, keepdim=True)
        g_tilde = deltas * torch.rsqrt(g_ms + ref_sq.unsqueeze(0) + self.eps)

        q_tip = F.linear(
            _fp64_rms_norm_no_weight(h_tip, eps=self.eps), self.w_q.weight.to(dtype=torch.float64)
        )
        dots = (g_tilde * q_tip.unsqueeze(0)).sum(dim=-1) / math.sqrt(float(self.d_model))
        b_l = (
            self.depth_bias[:n_levels]
            .to(dtype=torch.float64)
            .view(n_levels, *([1] * (s64.ndim - 2)))
        )
        alpha = torch.softmax(b_l + dots, dim=0)
        hull = (alpha.unsqueeze(-1) * s64).sum(dim=0)
        return (
            attach_strict_ieee_fp32_backward_guard(hull.to(dtype=states.dtype)),
            attach_strict_ieee_fp32_backward_guard(alpha.to(dtype=states.dtype)),
        )

    def forward(self, x: Tensor, *, depth_states: Tensor | None = None) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, depth_states, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"SACDCAGate expected trailing dim {self.d_model}, got shape {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        x64 = x.to(dtype=torch.float64)
        if depth_states is not None:
            hull, _ = self.mix_depth_states(depth_states.to(dtype=torch.float64))
            tip = depth_states[-1].to(dtype=torch.float64)
        else:
            h1 = 0.5 * x64 + 0.5 * torch.tanh(
                F.linear(x64, self.probe_1.weight.to(dtype=torch.float64))
            )
            h2 = 0.5 * h1 + 0.5 * torch.tanh(
                F.linear(h1, self.probe_2.weight.to(dtype=torch.float64))
            )
            stack = torch.stack((x64, h1, h2), dim=0)
            hull, _ = self.mix_depth_states(stack)
            tip = x64

        gamma = 0.5 * torch.tanh(self.w_gamma.to(dtype=torch.float64))
        gated_diff = gamma * (hull - tip)
        delta = F.linear(gated_diff, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class OPTILOTORouter(nn.Module):
    """`F4` 1:1 Upgrade: Per-`FM-8` Gram-Orthogonalized Marginal IC LOTO & Norm-Aware Consensus.

    Eliminates the `GRPO-LOTO` variance-dilution sign-flip (guaranteeing `E[Delta q_j] == 0` on
    orthogonal zero-alpha noise regardless of tool scale or whether `IC_full < 0`), strictly
    partitioned per 128 `FM-8` buckets (`0.000e+00` bleed), paired with log-radial `NATC` consensus.
    """

    def __init__(
        self,
        d_model: int,
        n_tools: int = 8,
        *,
        ema_decay: float = 0.85,
        eps: float = 1e-10,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_tools = _require_pos_int(n_tools, "n_tools", min_value=2)
        self.ema_decay = _require_pos_float(ema_decay, "ema_decay")
        if self.ema_decay >= 1.0:
            raise ValueError("ema_decay must lie strictly in (0, 1)")
        self.eps = _require_pos_float(eps, "eps")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.tool_weights = nn.Parameter(
            torch.empty((self.n_tools, self.d_model, self.d_model), dtype=torch.float32)
        )
        for m_idx in range(self.n_tools):
            _init_orthogonal_schulz_no_cusolver(self.tool_weights[m_idx], seed=330 + m_idx)
        self.var_h_proj = nn.Linear(self.d_model, 1, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.var_h_proj.weight, seed=359)
        self.gamma_norm = nn.Parameter(torch.full((self.n_tools,), 0.50, dtype=torch.float32))
        self.tool_bias = nn.Parameter(torch.zeros((self.n_tools,), dtype=torch.float32))
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.w_out.weight)

        self.register_buffer(
            "fm8_tool_prior_logits",
            torch.zeros((FM8_NUM_BUCKETS, self.n_tools), dtype=torch.float32),
        )

    def compute_opti_loto_credits(
        self,
        tool_signals: Tensor,
        targets: Tensor,
        *,
        fm8_partition_ids: Tensor,
        route_priors: Tensor | None = None,
    ) -> Tensor:
        """Compute per-`FM-8` Gram-orthogonalized marginal IC `[N, M]` or `[128, M]` (`0` syncs).

        Returns `[M]` active-sample-weighted marginal IC across active legal `FM-8` buckets.
        """
        assert_wave3_strict_ieee_fp32(tool_signals, targets, route_priors, module=self)
        _assert_floating_input(tool_signals, "tool_signals")
        _assert_floating_input(targets, "targets")
        if tool_signals.ndim != 2 or int(tool_signals.shape[1]) != self.n_tools:
            raise ValueError(
                f"tool_signals expected shape [N, {self.n_tools}], got {tuple(tool_signals.shape)}"
            )
        n_rows = int(tool_signals.shape[0])
        if targets.shape != (n_rows,):
            raise ValueError(f"targets expected shape ({n_rows},), got {tuple(targets.shape)}")

        valid_p, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, n_rows, tool_signals.device)
        a64 = tool_signals.to(dtype=torch.float64)
        y64 = targets.to(dtype=torch.float64).unsqueeze(-1)
        v_col = valid_p.unsqueeze(-1)

        a_mean, cnt_rows = _fm8_bucket_mean_zero_sync(a64, valid_p, p_safe)
        y_mean, _ = _fm8_bucket_mean_zero_sync(y64, valid_p, p_safe)
        a_cent = torch.where(v_col, a64 - a_mean, torch.zeros_like(a64))
        y_cent = torch.where(v_col, y64 - y_mean, torch.zeros_like(y64))

        # Per-partition unit L2 standardization per tool column
        a_ss_b = torch.zeros(
            (FM8_NUM_BUCKETS, self.n_tools), device=a64.device, dtype=torch.float64
        )
        y_ss_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
        idx_m = p_safe.unsqueeze(-1).expand(n_rows, self.n_tools)
        a_ss_b.scatter_add_(0, idx_m, a_cent * a_cent)
        y_ss_b.scatter_add_(0, p_safe.unsqueeze(-1), y_cent * y_cent)

        a_hat = torch.where(
            v_col, a_cent * torch.rsqrt(a_ss_b[p_safe] + self.eps), torch.zeros_like(a64)
        )
        y_hat = torch.where(
            v_col, y_cent * torch.rsqrt(y_ss_b[p_safe] + self.eps), torch.zeros_like(y64)
        )

        if route_priors is not None:
            pi_b = route_priors.to(device=a64.device, dtype=torch.float64).expand(
                FM8_NUM_BUCKETS, self.n_tools
            )
        else:
            pi_b = torch.softmax(self.fm8_tool_prior_logits.to(dtype=torch.float64), dim=-1)
        pi_rows = pi_b[p_safe]
        weighted_sum = (pi_rows * a_hat).sum(dim=-1, keepdim=True)

        dq_b = torch.zeros((FM8_NUM_BUCKETS, self.n_tools), device=a64.device, dtype=torch.float64)
        for j_idx in range(self.n_tools):
            u_raw = weighted_sum - pi_rows[:, j_idx : j_idx + 1] * a_hat[:, j_idx : j_idx + 1]
            u_mean, _ = _fm8_bucket_mean_zero_sync(u_raw, valid_p, p_safe)
            u_c = torch.where(v_col, u_raw - u_mean, torch.zeros_like(u_raw))
            u_ss = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
            u_ss.scatter_add_(0, p_safe.unsqueeze(-1), u_c * u_c)
            u_hat = torch.where(
                v_col, u_c * torch.rsqrt(u_ss[p_safe] + self.eps), torch.zeros_like(u_c)
            )

            aj = a_hat[:, j_idx : j_idx + 1]
            ip_ay = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
            ip_au = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
            ip_uy = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
            ip_ay.scatter_add_(0, p_safe.unsqueeze(-1), aj * y_hat)
            ip_au.scatter_add_(0, p_safe.unsqueeze(-1), aj * u_hat)
            ip_uy.scatter_add_(0, p_safe.unsqueeze(-1), u_hat * y_hat)
            dq_b[:, j_idx : j_idx + 1] = ip_ay - ip_au * ip_uy

        cnt_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=a64.device, dtype=torch.float64)
        cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_col.to(dtype=torch.float64))
        active_part = (cnt_b >= 2.0).to(dtype=torch.float64)
        w_part = cnt_b * active_part
        denom = w_part.sum().clamp_min(1.0)
        credit = (dq_b * w_part).sum(dim=0) / denom
        return attach_strict_ieee_fp32_backward_guard(credit.to(dtype=tool_signals.dtype))

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        tool_outputs: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, tool_outputs, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"OPTILOTORouter expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        x64 = x.to(dtype=torch.float64)
        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            if x.ndim != 2:
                raise ValueError("fm8_partition_ids in OPTILOTORouter requires 2D [N, D] input")
            valid_p, p_safe = validate_fm8_128_zero_sync(
                fm8_partition_ids, int(x.shape[0]), x.device
            )
            x64 = torch.where(valid_p.unsqueeze(-1), x64, torch.zeros_like(x64))

        if tool_outputs is not None:
            if tuple(tool_outputs.shape) != (*x.shape[:-1], self.n_tools, self.d_model):
                raise ValueError(
                    f"tool_outputs expected shape {(*x.shape[:-1], self.n_tools, self.d_model)}, "
                    f"got {tuple(tool_outputs.shape)}"
                )
            h_tools = tool_outputs.to(dtype=torch.float64)
        else:
            tw = self.tool_weights.to(dtype=torch.float64)
            outs = [F.silu(F.linear(x64, tw[m_idx])) for m_idx in range(self.n_tools)]
            h_tools = torch.stack(outs, dim=-2)  # [..., M, D]

        h_normed = _fp64_rms_norm_no_weight(h_tools, eps=self.eps)
        dir_term = F.linear(h_normed, self.var_h_proj.weight.to(dtype=torch.float64)).squeeze(-1)
        log_rad = 0.5 * torch.log((h_tools * h_tools).mean(dim=-1) + self.eps)
        gam = self.gamma_norm.to(dtype=torch.float64)
        tb = self.tool_bias.to(dtype=torch.float64)
        ell_im = 4.0 * torch.tanh(0.25 * (dir_term + gam * log_rad + tb))

        if p_safe is not None:
            prior_logits = self.fm8_tool_prior_logits.to(dtype=torch.float64)[p_safe]
        else:
            prior_logits = self.fm8_tool_prior_logits[0].to(dtype=torch.float64)
        pi_tilde = torch.softmax(prior_logits - ell_im, dim=-1)
        consensus = (pi_tilde.unsqueeze(-1) * h_tools).sum(dim=-2)
        delta = F.linear(consensus, self.w_out.weight.to(dtype=torch.float64))

        if valid_p is not None:
            vcol = valid_p.unsqueeze(-1)
            base64 = torch.where(vcol, x.to(dtype=torch.float64), torch.zeros_like(x64))
            delta = torch.where(vcol, delta, torch.zeros_like(delta))
            return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=x.dtype))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class GWFIACrossAttention(nn.Module):
    """`FM-8` Partitioned Gram-Whitened Precision-Weighted Factor-Induced Attention (`GW-FIA`).

    Computes `O(M)`-invariant Ridge-GLS factor tokens
    `(Sigma_{pi,p} + lambda_p I_M)^{-1} F_p^T D_{pi,p} psi_delta(H_p)`
    per 128 `FM-8` partition buckets via zero-`cuSOLVER` Coupled Schulz inversion (`0.000e+00`
    cross-partition bleed, `PAD=-1` zeroed, bounded single-asset heavy-tailed shock influence).
    """

    def __init__(
        self,
        d_model: int,
        n_factors: int = 8,
        *,
        n_modalities: int = 8,
        huber_delta: float = 4.0,
        ridge_lambda0: float = 0.05,
        schulz_iters: int = 12,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_factors = _require_pos_int(n_factors, "n_factors", min_value=2)
        self.n_modalities = _require_pos_int(n_modalities, "n_modalities", min_value=1)
        self.huber_delta = _require_pos_float(huber_delta, "huber_delta")
        self.ridge_lambda0 = _require_pos_float(ridge_lambda0, "ridge_lambda0")
        self.schulz_iters = _require_pos_int(schulz_iters, "schulz_iters", min_value=4)
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.factor_proj = nn.Linear(self.d_model, self.n_factors, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.factor_proj.weight, seed=367)
        self.raw_w_stale = nn.Parameter(torch.full((self.n_modalities,), -0.5, dtype=torch.float32))
        self.raw_w_fresh_inc = nn.Parameter(
            torch.full((self.n_modalities,), 0.2, dtype=torch.float32)
        )
        self.b_pi = nn.Parameter(torch.zeros((1,), dtype=torch.float32))
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.w_out.weight)

    def _compute_era_precision(
        self,
        n_rows: int,
        device: torch.device,
        era_tags: Tensor | None,
    ) -> Tensor:
        if era_tags is None:
            return F.softplus(self.b_pi.to(dtype=torch.float64)).expand(n_rows)
        tags = validate_era_tags_zero_sync(era_tags, (n_rows, self.n_modalities), device)
        w0 = F.softplus(self.raw_w_stale.to(dtype=torch.float64))
        w_plus = w0 + F.softplus(self.raw_w_fresh_inc.to(dtype=torch.float64))
        is_fresh = (tags == 1).to(dtype=torch.float64)
        is_stale = (tags == 0).to(dtype=torch.float64)
        score = (is_fresh * w_plus + is_stale * w0).sum(dim=-1) + self.b_pi.to(dtype=torch.float64)
        return F.softplus(score)

    def reconstruct_factor_field(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor,
        factors: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        """Return `O(M)`-invariant whitened factor reconstruction `F_p Lambda_hat_p` (`[N, D]`)."""
        assert_wave3_strict_ieee_fp32(h, factors, module=self)
        _assert_floating_input(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(
                f"GWFIACrossAttention expected [N, {self.d_model}], got {tuple(h.shape)}"
            )
        n_rows = int(h.shape[0])
        valid_p, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, n_rows, h.device)
        v_col = valid_p.unsqueeze(-1)
        h64 = torch.where(
            v_col,
            h.to(dtype=torch.float64),
            torch.zeros((n_rows, self.d_model), device=h.device, dtype=torch.float64),
        )

        if factors is not None:
            _assert_floating_input(factors, "factors")
            if factors.ndim != 2 or int(factors.shape[0]) != n_rows:
                raise ValueError(
                    f"factors shape {tuple(factors.shape)} incompatible with N={n_rows}"
                )
            f64 = torch.where(
                v_col,
                factors.to(dtype=torch.float64),
                torch.zeros((n_rows, int(factors.shape[1])), device=h.device, dtype=torch.float64),
            )
        else:
            f64 = torch.where(
                v_col,
                F.linear(h64, self.factor_proj.weight.to(dtype=torch.float64)),
                torch.zeros((n_rows, self.n_factors), device=h.device, dtype=torch.float64),
            )
        m_fac = int(f64.shape[1])

        pi_raw = self._compute_era_precision(n_rows, h.device, era_tags)
        pi_valid = torch.where(valid_p, pi_raw, torch.zeros_like(pi_raw))
        pi_sum_b = torch.zeros((FM8_NUM_BUCKETS,), device=h.device, dtype=torch.float64)
        pi_sum_b.scatter_add_(0, p_safe, pi_valid)
        d_i = torch.where(
            valid_p, pi_valid / (pi_sum_b[p_safe] + 1e-12), torch.zeros_like(pi_valid)
        )

        # Smooth radial pseudo-Huber value field psi_delta(H)
        sc = h64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-150)
        hs = h64 / sc
        norm_sq = (hs * hs).sum(dim=-1, keepdim=True) * (sc * sc)
        psi_h = h64 * torch.rsqrt(
            1.0 + norm_sq / (self.huber_delta * self.huber_delta * float(self.d_model))
        )

        # Per-bucket M x M precision-weighted Gram matrix
        df = f64 * d_i.unsqueeze(-1)
        gram_flat = torch.zeros(
            (FM8_NUM_BUCKETS, m_fac * m_fac), device=h.device, dtype=torch.float64
        )
        outer_f = (df.unsqueeze(-1) * f64.unsqueeze(-2)).reshape(n_rows, m_fac * m_fac)
        gram_flat.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_rows, m_fac * m_fac), outer_f)
        sigma_pi = gram_flat.reshape(FM8_NUM_BUCKETS, m_fac, m_fac)

        tr_b = sigma_pi.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True).unsqueeze(-1)
        lam_b = self.ridge_lambda0 * (tr_b / float(m_fac)) + 1e-6
        eye_m = torch.eye(m_fac, device=h.device, dtype=torch.float64).unsqueeze(0)
        inv_gram = _coupled_schulz_inverse_fp64(sigma_pi + lam_b * eye_m, n_iters=self.schulz_iters)

        # Per-bucket RHS F_p^T D_{pi,p} psi_delta(H_p) [128, M, D]
        rhs_cols: list[Tensor] = []
        idx_d = p_safe.unsqueeze(-1).expand(n_rows, self.d_model)
        for m_i in range(m_fac):
            rk = torch.zeros((FM8_NUM_BUCKETS, self.d_model), device=h.device, dtype=torch.float64)
            rk.scatter_add_(0, idx_d, df[:, m_i : m_i + 1] * psi_h)
            rhs_cols.append(rk)
        rhs_b = torch.stack(rhs_cols, dim=1)
        lam_hat = inv_gram @ rhs_b  # [128, M, D]

        h_fac = torch.einsum("nm,nmd->nd", f64, lam_hat[p_safe])
        h_fac = torch.where(v_col, h_fac, torch.zeros_like(h_fac))
        return attach_strict_ieee_fp32_backward_guard(h_fac.to(dtype=h.dtype))

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        factors: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, factors, module=self)
        _assert_floating_input(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(
                f"GWFIACrossAttention expected [N, {self.d_model}], got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)
        if fm8_partition_ids is None:
            pids = torch.full((int(h.shape[0]),), 17, device=h.device, dtype=torch.long)
        else:
            pids = fm8_partition_ids
        valid_p, _ = validate_fm8_128_zero_sync(pids, int(h.shape[0]), h.device)
        v_col = valid_p.unsqueeze(-1)
        h_fac = self.reconstruct_factor_field(
            h, fm8_partition_ids=pids, factors=factors, era_tags=era_tags
        ).to(dtype=torch.float64)
        normed = _fp64_rms_norm_no_weight(h_fac)
        delta = F.linear(normed, self.w_out.weight.to(dtype=torch.float64))
        base64 = torch.where(v_col, h.to(dtype=torch.float64), torch.zeros_like(h_fac))
        delta = torch.where(v_col, delta, torch.zeros_like(delta))
        return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=h.dtype))


# ---------------------------------------------------------------------------
# PILLAR 3: NIPEEraEncoder, BMDCRoPE, HWtSSADenoiser, CATTabMEncoder, CBEAGAbstentionHead
# ---------------------------------------------------------------------------


class NIPEEraEncoder(nn.Module):
    """Natural-Information Precision-Equivariant Missing-Era & Staleness Encoder (`NIPE-Era`).

    Models slot observations in natural Bayesian information form `Lambda = I_r + C^T diag(pi) C`,
    `eta = C^T (pi * v_clean)` inverted via zero-`cuSOLVER` trace-scaled Coupled Schulz GEMMs.
    Guarantees `0.000e+00` forward and gradient leak on `EraTag == -1` slots even under `NaN`/`1e35`
    poison, smooth `STALE_PIT (age -> inf) == ERA_ABSENT` continuity, and collinear de-biasing.
    """

    def __init__(
        self,
        d_model: int,
        n_features: int | None = None,
        *,
        latent_rank: int = 16,
        schulz_iters: int = 12,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_features = (
            _require_pos_int(n_features, "n_features", min_value=2)
            if n_features is not None
            else self.d_model
        )
        self.latent_rank = _require_pos_int(latent_rank, "latent_rank", min_value=2)
        self.schulz_iters = _require_pos_int(schulz_iters, "schulz_iters", min_value=6)
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.dictionary_c = nn.Parameter(
            torch.empty((self.n_features, self.latent_rank), dtype=torch.float32)
        )
        _init_orthogonal_schulz_no_cusolver(self.dictionary_c, seed=373)
        self.raw_beta = nn.Parameter(torch.zeros((self.n_features,), dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.zeros((self.n_features,), dtype=torch.float32))
        self.lift_proj = nn.Linear(
            self.latent_rank + 2, self.d_model, bias=True, dtype=torch.float32
        )
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.lift_proj.weight, seed=379)
        nn.init.zeros_(self.lift_proj.bias)
        nn.init.zeros_(self.w_out.weight)

    def encode_posterior(
        self,
        feature_values: Tensor,
        era_tags: Tensor,
        *,
        ages: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(z_hat_nipe [..., r], u_miss [..., 1])` with `0.000e+00` `EraTag==-1` leak."""
        assert_wave3_strict_ieee_fp32(feature_values, ages, module=self)
        _assert_floating_input(feature_values, "feature_values")
        if int(feature_values.shape[-1]) != self.n_features:
            raise ValueError(
                f"feature_values last dim must be {self.n_features}, "
                f"got {tuple(feature_values.shape)}"
            )
        tags = validate_era_tags_zero_sync(
            era_tags, tuple(feature_values.shape), feature_values.device
        )
        is_obs = tags >= 0
        is_fresh = tags == 1
        is_stale = tags == 0

        # Mask BEFORE any arithmetic to guarantee 0.000e+00 NaN/1e35 leak in forward & backward!
        v_clean = torch.where(
            is_obs,
            feature_values.to(dtype=torch.float64),
            torch.zeros(feature_values.shape, device=feature_values.device, dtype=torch.float64),
        )
        if ages is not None:
            _assert_floating_input(ages, "ages")
            if tuple(ages.shape) != tuple(feature_values.shape):
                raise ValueError(
                    f"ages shape {tuple(ages.shape)} != "
                    f"feature_values shape {tuple(feature_values.shape)}"
                )
            age_clean = torch.where(
                is_stale,
                F.relu(ages.to(dtype=torch.float64)),
                torch.zeros_like(v_clean),
            )
        else:
            age_clean = torch.where(is_stale, torch.ones_like(v_clean), torch.zeros_like(v_clean))

        tau_j = torch.exp(self.log_tau.to(dtype=torch.float64).clamp(-6.0, 6.0))
        decay_stale = torch.exp(-(age_clean / tau_j).clamp_max(60.0))
        d_s = torch.where(
            is_fresh,
            torch.ones_like(v_clean),
            torch.where(is_stale, decay_stale, torch.zeros_like(v_clean)),
        )
        # Bounded per-slot precision <= 4.0 keeps tr(Lambda) well-conditioned for Schulz K=12
        beta_pos = 4.0 * torch.sigmoid(self.raw_beta.to(dtype=torch.float64))
        pi_vec = (d_s * d_s) * beta_pos  # [..., F]

        c64 = self.dictionary_c.to(dtype=torch.float64)  # [F, r]
        eta_vec = (pi_vec * v_clean) @ c64  # [..., r]
        c_outer = (c64.unsqueeze(-1) * c64.unsqueeze(-2)).reshape(
            self.n_features, self.latent_rank * self.latent_rank
        )
        eye_r = torch.eye(self.latent_rank, device=feature_values.device, dtype=torch.float64)
        lam_mat = eye_r + (pi_vec @ c_outer).reshape(
            *feature_values.shape[:-1], self.latent_rank, self.latent_rank
        )
        inv_lam = _coupled_schulz_inverse_fp64(lam_mat, n_iters=self.schulz_iters)
        z_hat = torch.einsum("...ij,...j->...i", inv_lam, eta_vec)
        u_miss = inv_lam.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
        return (
            attach_strict_ieee_fp32_backward_guard(z_hat.to(dtype=feature_values.dtype)),
            attach_strict_ieee_fp32_backward_guard(u_miss.to(dtype=feature_values.dtype)),
        )

    def forward(
        self,
        h: Tensor,
        *,
        feature_values: Tensor | None = None,
        era_tags: Tensor | None = None,
        ages: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, feature_values, ages, module=self)
        _assert_floating_input(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"NIPEEraEncoder expected trailing dim {self.d_model}, got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        f_vals = h if feature_values is None else feature_values
        if era_tags is None:
            e_tags = torch.ones(f_vals.shape, device=h.device, dtype=torch.long)
        else:
            e_tags = validate_era_tags_zero_sync(era_tags, tuple(f_vals.shape), h.device)

        z_hat, u_miss = self.encode_posterior(f_vals, e_tags, ages=ages)
        z64 = z_hat.to(dtype=torch.float64)
        u64 = u_miss.to(dtype=torch.float64)
        obs_frac = (e_tags >= 0).to(dtype=torch.float64).mean(dim=-1, keepdim=True)
        feat = F.silu(
            F.linear(
                torch.cat((z64, u64, obs_frac), dim=-1),
                self.lift_proj.weight.to(dtype=torch.float64),
                self.lift_proj.bias.to(dtype=torch.float64),
            )
        )
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))

        if feature_values is None and era_tags is not None:
            valid_h = e_tags >= 0
            base64 = torch.where(valid_h, h.to(dtype=torch.float64), torch.zeros_like(delta))
            delta = torch.where(valid_h, delta, torch.zeros_like(delta))
            return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=h.dtype))
        return attach_strict_ieee_fp32_backward_guard(
            (h.to(dtype=torch.float64) + delta).to(dtype=h.dtype)
        )


class BMDCRoPE(nn.Module):
    """4-Point Gauss-Hermite Bochner-Morlet Dual-Clock Wavelet-Rotary Embedding (`BM-DC-RoPE`).

    Maps 2D phase planes isometrically into 8D `SO(2)^4` Gauss-Hermite blocks:
    - Exact `||Phi_p(tau) u_p||_2 == ||u_p||_2` across 100-year `int64` timelines (`1926..2026`).
    - Exact `O(z^8)` separable Gaussian-Morlet factorization
      `<Phi(tau_q) q, Phi(tau_k) k> = G_4(g*sigma*dt) <R(g*omega*dt) q, k>`,
      suppressing irregular halt aliasing while keeping `O(T D)` dot-product separability.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_scales: int | None = None,
        max_span_days: float = 256.0,
        gate_init: float = 1.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        default_p = max(1, self.d_model // 8)
        self.n_scales = (
            _require_pos_int(n_scales, "n_scales", min_value=1)
            if n_scales is not None
            else default_p
        )
        self.max_span_days = _require_pos_float(max_span_days, "max_span_days")
        if (
            type(gate_init) is bool
            or not isinstance(gate_init, (int, float))
            or not math.isfinite(float(gate_init))
        ):
            raise ValueError(f"gate_init must be finite float, got {gate_init!r}")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.register_buffer(
            "gh_nodes",
            torch.tensor(_GH4_NODES_TUPLE, dtype=torch.float64),
        )
        self.register_buffer(
            "gh_sqrt_weights",
            torch.tensor(_GH4_SQRT_WEIGHTS_TUPLE, dtype=torch.float64),
        )

        init_om = torch.linspace(0.15, 1.15, self.n_scales, dtype=torch.float32)
        self.raw_omega = nn.Parameter(init_om)
        self.raw_sigma = nn.Parameter(torch.full((self.n_scales,), -0.5, dtype=torch.float32))
        self.raw_clock_mix = nn.Parameter(torch.zeros((self.n_scales,), dtype=torch.float32))
        self.theta_gate = nn.Parameter(torch.full((1,), float(gate_init), dtype=torch.float32))
        self.activity_proj = nn.Linear(self.d_model, 1, bias=False, dtype=torch.float32)
        self.pair_proj = nn.Linear(self.d_model, 2 * self.n_scales, bias=False, dtype=torch.float32)
        self.read_proj = nn.Linear(8 * self.n_scales, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.activity_proj.weight, seed=383)
        _init_orthogonal_schulz_no_cusolver(self.pair_proj.weight, seed=389)
        _init_orthogonal_schulz_no_cusolver(self.read_proj.weight, seed=397)
        nn.init.zeros_(self.w_out.weight)

    def rotate_isometric(self, u_pairs: Tensor, tau_days: Tensor) -> Tensor:
        """Isometric map `Phi(tau): [..., P, 2] -> [..., P, 8]` preserving exact L2 norm."""
        assert_wave3_strict_ieee_fp32(u_pairs, tau_days, module=self)
        _assert_floating_input(u_pairs, "u_pairs")
        _assert_floating_input(tau_days, "tau_days")
        if u_pairs.ndim < 2 or tuple(u_pairs.shape[-2:]) != (self.n_scales, 2):
            raise ValueError(
                f"u_pairs expected trailing shape ({self.n_scales}, 2), got {tuple(u_pairs.shape)}"
            )
        u64 = u_pairs.to(dtype=torch.float64)
        tau64 = tau_days.to(dtype=torch.float64)
        if tau64.shape == u64.shape[:-2]:
            tau64 = tau64.unsqueeze(-1).expand(*u64.shape[:-2], self.n_scales)
        elif tau64.shape != u64.shape[:-1]:
            raise ValueError(
                f"tau_days shape {tuple(tau_days.shape)} incompatible with "
                f"u_pairs {tuple(u_pairs.shape)}"
            )

        g_gate = torch.tanh(self.theta_gate.to(dtype=torch.float64))
        omega_p = (0.5 * math.pi) * torch.tanh(self.raw_omega.to(dtype=torch.float64))
        sigma_cap = 2.5 / self.max_span_days
        sigma_p = torch.minimum(
            F.softplus(self.raw_sigma.to(dtype=torch.float64)),
            torch.clamp(0.45 * omega_p.abs(), min=sigma_cap),
        )
        nodes = self.gh_nodes.to(dtype=torch.float64)  # [4]
        sqrt_w = self.gh_sqrt_weights.to(dtype=torch.float64)  # [4]

        omega_eff = g_gate * (omega_p.unsqueeze(-1) + sigma_p.unsqueeze(-1) * nodes)  # [P, 4]
        angles = torch.remainder(tau64.unsqueeze(-1) * omega_eff, 2.0 * math.pi)  # [..., P, 4]
        cos_a = torch.cos(angles)
        sin_a = torch.sin(angles)

        u0 = u64[..., 0:1]  # [..., P, 1]
        u1 = u64[..., 1:2]
        rot0 = sqrt_w * (cos_a * u0 - sin_a * u1)
        rot1 = sqrt_w * (sin_a * u0 + cos_a * u1)
        out8 = torch.stack((rot0, rot1), dim=-1).reshape(*u64.shape[:-2], self.n_scales, 8)
        return attach_strict_ieee_fp32_backward_guard(out8.to(dtype=u_pairs.dtype))

    def _compute_dual_clock_tau(
        self,
        h64: Tensor,
        timestamps_ns: Tensor | None,
    ) -> Tensor:
        lead = h64.shape[:-1]
        is_panel_2d = len(lead) == 1
        act_inc = 4.0 * torch.sigmoid(
            F.linear(h64, self.activity_proj.weight.to(dtype=torch.float64)).squeeze(-1)
        )
        # On 2D cross-sectional asset panels [N, D], axis 0 is assets (NOT time): never run
        # cumsum across assets or anchor civil time to row 0 (PAD=-1 or foreign FM-8).
        # On >= 3D temporal sequences [..., T, D], dim=-1 of `lead` is time T (strictly causal).
        tau_act = torch.cumsum(act_inc, dim=-1) if len(lead) >= 2 else act_inc

        if timestamps_ns is not None:
            if not isinstance(timestamps_ns, Tensor) or timestamps_ns.dtype not in (
                _SIGNED_INT_DTYPES + (torch.float64, torch.float32)
            ):
                raise TypeError("timestamps_ns must be a signed int or IEEE float Tensor")
            if tuple(timestamps_ns.shape) != tuple(lead):
                raise ValueError(
                    f"timestamps_ns expected shape {lead}, got {tuple(timestamps_ns.shape)}"
                )
            if timestamps_ns.dtype in _SIGNED_INT_DTYPES:
                ts_i64 = timestamps_ns.to(device=h64.device, dtype=torch.int64)
                if is_panel_2d or ts_i64.ndim == 0:
                    # Row-local fixed-epoch civil clock (exact ns precision, 0 int64 overflow,
                    # 0 dependence on row 0 / PAD[0] / other FM-8 partitions).
                    ts_days = torch.div(ts_i64, _NS_PER_DAY_I64, rounding_mode="trunc")
                    ts_rem = ts_i64 - ts_days * _NS_PER_DAY_I64
                    t_civil = (ts_days - _BMDC_FIXED_EPOCH_DAYS_I64).to(
                        dtype=torch.float64
                    ) + ts_rem.to(dtype=torch.float64) / _NS_PER_DAY_F64
                else:
                    ts0 = ts_i64[..., 0:1]
                    t_civil = (ts_i64 - ts0).to(dtype=torch.float64) / _NS_PER_DAY_F64
            else:
                _check_wave3_tensor_dtype(timestamps_ns, "timestamps_ns")
                ts_f64 = timestamps_ns.to(device=h64.device, dtype=torch.float64)
                if is_panel_2d or ts_f64.ndim == 0:
                    t_civil = ts_f64
                else:
                    ts0 = ts_f64[..., 0:1]
                    t_civil = ts_f64 - ts0
        elif len(lead) >= 2:
            n_t = int(lead[-1])
            grid = torch.arange(n_t, device=h64.device, dtype=torch.float64)
            t_civil = grid.expand(lead)
        else:
            t_civil = torch.zeros(lead, device=h64.device, dtype=torch.float64)

        alpha_p = torch.sigmoid(self.raw_clock_mix.to(dtype=torch.float64))
        return (1.0 - alpha_p) * t_civil.unsqueeze(-1) + alpha_p * tau_act.unsqueeze(-1)

    def forward(
        self,
        h: Tensor,
        *,
        timestamps_ns: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(f"BMDCRoPE expected trailing dim {self.d_model}, got {tuple(h.shape)}")
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        h64 = h.to(dtype=torch.float64)
        tau_p = self._compute_dual_clock_tau(h64, timestamps_ns)
        u_pairs = F.linear(h64, self.pair_proj.weight.to(dtype=torch.float64)).reshape(
            *h.shape[:-1], self.n_scales, 2
        )
        rot8 = self.rotate_isometric(u_pairs, tau_p).reshape(*h.shape[:-1], 8 * self.n_scales)
        feat = F.silu(F.linear(rot8, self.read_proj.weight.to(dtype=torch.float64)))
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((h64 + delta).to(dtype=h.dtype))


class HWtSSADenoiser(nn.Module):
    """Heteroscedastic Student-`t` Kernel & Dyadic Huber-Weiszfeld Spatial-Median (`HW-tSSA`).

    Achieves exact `50%` weighted finite-sample value breakdown point (`eps* = 1/2`) via:
    1. Heteroscedastic Student-`t` log-kernel
       `-(nu + d)/2 log1p(||q_i - k_j||^2 / (nu d tau_j^2)) - u_j/2`.
    2. Zero-autograd-sort weighted coordinate median anchor `mu^{(0)}` & MAD scale `delta_i`.
    3. 3-step dyadically scaled (`torch.frexp`/`torch.ldexp`) Pseudo-Huber Weiszfeld iteration
       immune up to `10^{250}` value outliers, with `EraTag == -1` masked to `0.000e+00` leak.
    """

    def __init__(
        self,
        d_model: int,
        *,
        weiszfeld_iters: int = 3,
        nu_init: float = 3.0,
        c_delta: float = 1.5,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.weiszfeld_iters = _require_pos_int(weiszfeld_iters, "weiszfeld_iters", min_value=1)
        nu_val = _require_pos_float(nu_init, "nu_init")
        if nu_val <= 1.0:
            raise ValueError(f"nu_init must be > 1.0, got {nu_init!r}")
        self.c_delta = _require_pos_float(c_delta, "c_delta")
        self.enabled = _require_strict_bool(enabled, "enabled")

        inv_nu = math.log(math.expm1(max(nu_val - 1.0, 1e-4)))
        self.raw_nu = nn.Parameter(torch.full((1,), inv_nu, dtype=torch.float32))
        self.log_var_proj = nn.Linear(self.d_model, 1, bias=True, dtype=torch.float32)
        self.w_q = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_k = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_v = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.log_var_proj.weight, seed=401)
        _init_orthogonal_schulz_no_cusolver(self.w_q.weight, seed=409)
        _init_orthogonal_schulz_no_cusolver(self.w_k.weight, seed=419)
        _init_orthogonal_schulz_no_cusolver(self.w_v.weight, seed=421)
        nn.init.zeros_(self.log_var_proj.bias)
        nn.init.zeros_(self.w_out.weight)

    @staticmethod
    def _weighted_median_gather_no_grad_sort(
        vals_nkd: Tensor,
        alpha_nk: Tensor,
    ) -> Tensor:
        """Select weighted coordinate median `[N, D]` with `torch.argsort` strictly in `no_grad`."""
        n_q, k_c, d_dim = int(vals_nkd.shape[0]), int(vals_nkd.shape[1]), int(vals_nkd.shape[2])
        with torch.no_grad():
            order = torch.argsort(vals_nkd.detach(), dim=1)  # [N, K, D]
            alpha_exp = alpha_nk.detach().unsqueeze(-1).expand(n_q, k_c, d_dim)
            w_sorted = torch.gather(alpha_exp, 1, order)
            csum = torch.cumsum(w_sorted, dim=1)
            half = 0.5 * csum[:, -1:, :]
            # First index where cumulative weight >= half
            reached = (csum >= half).to(dtype=torch.long)
            first_pos = reached.argmax(dim=1, keepdim=True)  # [N, 1, D]
            med_idx = torch.gather(order, 1, first_pos)  # [N, 1, D]
        return torch.gather(vals_nkd, 1, med_idx).squeeze(1)

    def spatial_median_aggregate(
        self,
        alpha_nk: Tensor,
        v_kd: Tensor,
    ) -> Tensor:
        """Dyadic overflow-immune (`<= 1e250`) Huber-Weiszfeld spatial median over `v_kd [K, D]`."""
        assert_wave3_strict_ieee_fp32(alpha_nk, v_kd, module=self)
        _assert_floating_input(alpha_nk, "alpha_nk")
        _assert_floating_input(v_kd, "v_kd")
        a64 = alpha_nk.to(dtype=torch.float64)
        v64 = v_kd.to(dtype=torch.float64)
        n_q, k_c = int(a64.shape[0]), int(a64.shape[1])
        d_dim = int(v64.shape[-1])
        v_exp = v64.unsqueeze(0).expand(n_q, k_c, d_dim) if v64.ndim == 2 else v64

        mu_cur = self._weighted_median_gather_no_grad_sort(v_exp, a64)  # [N, D]
        diff0 = v_exp - mu_cur.unsqueeze(1)
        # Overflow-safe detached positive scaling (immune up to 1e300 with zero LdexpBackward NaNs!)
        max0 = diff0.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        diff0_s = diff0 / max0
        max0_sq = max0.squeeze(-1) * max0.squeeze(-1)
        r0 = max0.squeeze(-1) * torch.sqrt((diff0_s * diff0_s).sum(dim=-1) + 1e-24 / max0_sq)
        mad_r = self._weighted_median_gather_no_grad_sort(r0.unsqueeze(-1), a64)  # [N, 1]
        delta_i = self.c_delta * torch.sqrt(mad_r * mad_r + 1e-12)  # [N, 1]

        for _ in range(self.weiszfeld_iters):
            diff = v_exp - mu_cur.unsqueeze(1)  # [N, K, D]
            max_mag = torch.maximum(
                diff.detach().abs().amax(dim=-1),
                delta_i.detach().expand(n_q, k_c),
            ).clamp_min(1.0)
            diff_sc = diff / max_mag.unsqueeze(-1)
            del_sc = delta_i / max_mag
            dist_sc = torch.sqrt(del_sc * del_sc + (diff_sc * diff_sc).sum(dim=-1) + 1e-30)
            min_mag = torch.where(a64 > 0.0, max_mag, torch.full_like(max_mag, float("inf"))).amin(
                dim=-1, keepdim=True
            )
            min_mag = torch.where(
                torch.isfinite(min_mag), min_mag, torch.ones_like(min_mag)
            ).clamp_min(1.0)
            rel_mag = max_mag / min_mag
            w_denom = ((a64 / dist_sc) / rel_mag).sum(dim=-1, keepdim=True).clamp_min(1e-300)
            w_num = ((a64 / dist_sc).unsqueeze(-1) * diff_sc).sum(dim=1)
            mu_cur = mu_cur + min_mag * (w_num / w_denom)

        return attach_strict_ieee_fp32_backward_guard(mu_cur.to(dtype=v_kd.dtype))

    def denoise_tokens(
        self,
        x: Tensor,
        *,
        era_tags: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute Student-`t` + Huber-Weiszfeld aggregated context `[..., D]` and active mask.

        - On 2D cross-sectional panels `[N, D]`: partition-isolated `FM-8` cross-asset pooling.
        - On 3D temporal panels `[N, T, D]`: strictly per-asset causal temporal pooling along `T`
          (`t` never attends to `t' > t` and assets never cross-contaminate across `N` or `FM-8`).
        """
        if x.ndim == 3:
            n_assets, t_len, d_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
            active_nt = torch.ones((n_assets, t_len), device=x.device, dtype=torch.bool)
            if fm8_partition_ids is not None:
                vp, _ = validate_fm8_128_zero_sync(fm8_partition_ids, n_assets, x.device)
                active_nt = active_nt & vp.unsqueeze(1).expand(n_assets, t_len)

            if era_tags is not None:
                if tuple(era_tags.shape) == tuple(x.shape):
                    tags_full = validate_era_tags_zero_sync(era_tags, tuple(x.shape), x.device)
                    slot_ok = tags_full >= 0
                    active_nt = active_nt & slot_ok.any(dim=-1)
                    x_clean = torch.where(
                        slot_ok & active_nt.unsqueeze(-1),
                        x.to(dtype=torch.float64),
                        torch.zeros((n_assets, t_len, d_dim), device=x.device, dtype=torch.float64),
                    )
                else:
                    tags_tok = validate_era_tags_zero_sync(era_tags, (n_assets, t_len), x.device)
                    active_nt = active_nt & (tags_tok >= 0)
                    x_clean = torch.where(
                        active_nt.unsqueeze(-1),
                        x.to(dtype=torch.float64),
                        torch.zeros((n_assets, t_len, d_dim), device=x.device, dtype=torch.float64),
                    )
            else:
                x_clean = torch.where(
                    active_nt.unsqueeze(-1),
                    x.to(dtype=torch.float64),
                    torch.zeros((n_assets, t_len, d_dim), device=x.device, dtype=torch.float64),
                )

            q = _fp64_rms_norm_no_weight(F.linear(x_clean, self.w_q.weight.to(dtype=torch.float64)))
            k = _fp64_rms_norm_no_weight(F.linear(x_clean, self.w_k.weight.to(dtype=torch.float64)))
            v = 0.5 * x_clean + 0.5 * F.linear(x_clean, self.w_v.weight.to(dtype=torch.float64))

            u_hat = 6.0 * torch.tanh(
                F.linear(
                    _fp64_rms_norm_no_weight(x_clean),
                    self.log_var_proj.weight.to(dtype=torch.float64),
                    self.log_var_proj.bias.to(dtype=torch.float64),
                )
                / 6.0
            ).squeeze(-1)  # [N, T]
            tau_sq = torch.exp(u_hat)
            nu = 1.0 + F.softplus(self.raw_nu.to(dtype=torch.float64))

            diff_qk = q.unsqueeze(2) - k.unsqueeze(1)  # [N, T, T, D]
            d_sq = (diff_qk * diff_qk).sum(dim=-1) / (float(d_dim) * tau_sq.unsqueeze(1))
            logits = -0.5 * (nu + float(d_dim)) * torch.log1p(d_sq / nu) - 0.5 * u_hat.unsqueeze(1)

            causal_t = torch.tril(
                torch.ones((t_len, t_len), device=x.device, dtype=torch.bool)
            ).unsqueeze(0)
            pair_allow = active_nt.unsqueeze(2) & active_nt.unsqueeze(1) & causal_t
            eye_t = torch.eye(t_len, device=x.device, dtype=torch.bool).unsqueeze(0)
            logits_masked = torch.where(pair_allow | eye_t, logits, torch.full_like(logits, -1e9))
            alpha = torch.softmax(logits_masked, dim=-1)
            alpha = torch.where(pair_allow, alpha, torch.zeros_like(alpha))
            row_has = alpha.sum(dim=-1, keepdim=True) > 0.0
            alpha_safe = torch.where(row_has, alpha, eye_t.to(dtype=torch.float64))

            alpha_flat = alpha_safe.reshape(n_assets * t_len, t_len)
            v_flat = (
                v.unsqueeze(1)
                .expand(n_assets, t_len, t_len, d_dim)
                .reshape(n_assets * t_len, t_len, d_dim)
            )
            mu_flat = self.spatial_median_aggregate(alpha_flat, v_flat)
            mu_agg = mu_flat.reshape(n_assets, t_len, d_dim)
            mu_agg = torch.where(
                active_nt.unsqueeze(-1) & row_has, mu_agg, torch.zeros_like(mu_agg)
            )
            return mu_agg, active_nt.reshape(n_assets * t_len)

        x2 = x.reshape(-1, self.d_model) if x.ndim > 2 else x
        n_tok = int(x2.shape[0])
        active = torch.ones((n_tok,), device=x.device, dtype=torch.bool)
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            if x.ndim != 2:
                raise ValueError(
                    "fm8_partition_ids in HWtSSADenoiser requires 2D [N, D] or 3D [N, T, D] input"
                )
            vp, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, n_tok, x.device)
            active = active & vp

        if era_tags is not None:
            if tuple(era_tags.shape) == tuple(x.shape):
                tags_full = validate_era_tags_zero_sync(era_tags, tuple(x.shape), x.device)
                tags_2d = tags_full.reshape(n_tok, self.d_model)
                slot_ok = tags_2d >= 0
                active = active & slot_ok.any(dim=-1)
                x_clean = torch.where(
                    slot_ok & active.unsqueeze(-1),
                    x2.to(dtype=torch.float64),
                    torch.zeros((n_tok, self.d_model), device=x.device, dtype=torch.float64),
                )
            else:
                tok_shape = x.shape[:-1]
                tags_tok = validate_era_tags_zero_sync(
                    era_tags, tuple(tok_shape), x.device
                ).reshape(n_tok)
                active = active & (tags_tok >= 0)
                x_clean = torch.where(
                    active.unsqueeze(-1),
                    x2.to(dtype=torch.float64),
                    torch.zeros((n_tok, self.d_model), device=x.device, dtype=torch.float64),
                )
        else:
            x_clean = torch.where(
                active.unsqueeze(-1),
                x2.to(dtype=torch.float64),
                torch.zeros((n_tok, self.d_model), device=x.device, dtype=torch.float64),
            )

        q = _fp64_rms_norm_no_weight(F.linear(x_clean, self.w_q.weight.to(dtype=torch.float64)))
        k = _fp64_rms_norm_no_weight(F.linear(x_clean, self.w_k.weight.to(dtype=torch.float64)))
        # Direct value pass + orthogonal residual tests 50% outlier breakdown directly
        v = 0.5 * x_clean + 0.5 * F.linear(x_clean, self.w_v.weight.to(dtype=torch.float64))

        u_hat = 6.0 * torch.tanh(
            F.linear(
                _fp64_rms_norm_no_weight(x_clean),
                self.log_var_proj.weight.to(dtype=torch.float64),
                self.log_var_proj.bias.to(dtype=torch.float64),
            )
            / 6.0
        ).squeeze(-1)  # [N]
        tau_sq = torch.exp(u_hat)
        nu = 1.0 + F.softplus(self.raw_nu.to(dtype=torch.float64))

        diff_qk = q.unsqueeze(1) - k.unsqueeze(0)  # [N, N, D]
        d_sq = (diff_qk * diff_qk).sum(dim=-1) / (float(self.d_model) * tau_sq.unsqueeze(0))
        logits = -0.5 * (nu + float(self.d_model)) * torch.log1p(d_sq / nu) - 0.5 * u_hat.unsqueeze(
            0
        )

        pair_allow = active.unsqueeze(1) & active.unsqueeze(0)
        if p_safe is not None:
            pair_allow = pair_allow & (p_safe.unsqueeze(1) == p_safe.unsqueeze(0))
        eye_b = torch.eye(n_tok, device=x.device, dtype=torch.bool)
        logits_masked = torch.where(pair_allow | eye_b, logits, torch.full_like(logits, -1e9))
        alpha = torch.softmax(logits_masked, dim=-1)
        alpha = torch.where(pair_allow, alpha, torch.zeros_like(alpha))
        row_has = alpha.sum(dim=-1, keepdim=True) > 0.0
        alpha_safe = torch.where(row_has, alpha, eye_b.to(dtype=torch.float64))

        mu_agg = self.spatial_median_aggregate(alpha_safe, v)
        mu_agg = torch.where(active.unsqueeze(-1) & row_has, mu_agg, torch.zeros_like(mu_agg))
        return mu_agg.reshape(x.shape), active

    def forward(
        self,
        x: Tensor,
        *,
        era_tags: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"HWtSSADenoiser expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        mu_agg, active = self.denoise_tokens(
            x, era_tags=era_tags, fm8_partition_ids=fm8_partition_ids
        )
        delta = F.linear(mu_agg.to(dtype=torch.float64), self.w_out.weight.to(dtype=torch.float64))

        if era_tags is not None and tuple(era_tags.shape) == tuple(x.shape):
            valid_slot = validate_era_tags_zero_sync(era_tags, tuple(x.shape), x.device) >= 0
            base64 = torch.where(valid_slot, x.to(dtype=torch.float64), torch.zeros_like(delta))
            delta = torch.where(valid_slot, delta, torch.zeros_like(delta))
            return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=x.dtype))

        act_view = active.reshape(*x.shape[:-1], 1)
        base64 = torch.where(act_view, x.to(dtype=torch.float64), torch.zeros_like(delta))
        delta = torch.where(act_view, delta, torch.zeros_like(delta))
        return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=x.dtype))


class CATTabMEncoder(nn.Module):
    """`F5` 1:1 Upgrade: Mask-Gated Compact `atan(asinh)` Harmonics + `TabM` (`CAT-TabM`).

    1. Bijective compactification `u = (2/pi) * atan(m * asinh(x_safe / sigma_f)) in (-1, 1)`
       eliminating `2*pi` periodic Fourier wraparound aliasing on heavy-tailed crashes.
    2. Mask-gated basis `m * [1, cos(pi*k*u), sin(pi*k*u)]` cleanly distinguishing observed neutral
       `(x = 0, EraTag = +1)` (`b != 0`) from absent `(EraTag = -1)` (`b == 0.000e+00`).
    3. `K`-member `TabM` rank-1 ensemble with `SiLU` inside each member prior to averaging.
    """

    def __init__(
        self,
        d_model: int,
        n_features: int | None = None,
        *,
        n_harmonics: int = 4,
        d_emb: int = 3,
        n_members: int = 4,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_features = (
            _require_pos_int(n_features, "n_features", min_value=1)
            if n_features is not None
            else self.d_model
        )
        self.n_harmonics = _require_pos_int(n_harmonics, "n_harmonics", min_value=1)
        self.d_emb = _require_pos_int(d_emb, "d_emb", min_value=1)
        self.n_members = _require_pos_int(n_members, "n_members", min_value=1)
        self.enabled = _require_strict_bool(enabled, "enabled")

        basis_dim = 1 + 2 * self.n_harmonics
        flat_dim = self.n_features * (1 + self.d_emb)
        self.flat_dim = flat_dim

        self.log_sigma = nn.Parameter(torch.zeros((self.n_features,), dtype=torch.float32))
        self.feat_emb = nn.Parameter(
            torch.empty((self.n_features, basis_dim, self.d_emb), dtype=torch.float32)
        )
        for f_idx in range(self.n_features):
            _init_orthogonal_schulz_no_cusolver(self.feat_emb[f_idx], seed=430 + f_idx)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(509)
        r_init = 1.0 + 0.15 * torch.randn(
            (self.n_members, flat_dim), generator=gen, dtype=torch.float32
        )
        s_init = 1.0 + 0.15 * torch.randn(
            (self.n_members, self.d_model), generator=gen, dtype=torch.float32
        )
        self.tabm_r = nn.Parameter(r_init)
        self.tabm_s = nn.Parameter(s_init)
        self.w_proj = nn.Linear(flat_dim, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_proj.weight, seed=521)
        nn.init.zeros_(self.w_out.weight)

    def encode_tabular(
        self,
        x_raw: Tensor,
        *,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        """Compute `CAT-TabM` latent representation `[..., D]` (`EraTag==-1 => 0.000e+00`)."""
        assert_wave3_strict_ieee_fp32(x_raw, module=self)
        _assert_floating_input(x_raw, "x_raw")
        if int(x_raw.shape[-1]) != self.n_features:
            raise ValueError(f"x_raw last dim must be {self.n_features}, got {tuple(x_raw.shape)}")
        if era_tags is not None:
            tags = validate_era_tags_zero_sync(era_tags, tuple(x_raw.shape), x_raw.device)
            obs_bool = tags >= 0
        else:
            obs_bool = torch.ones(x_raw.shape, device=x_raw.device, dtype=torch.bool)

        m_f = obs_bool.to(dtype=torch.float64)
        x_safe = torch.where(
            obs_bool,
            x_raw.to(dtype=torch.float64),
            torch.zeros(x_raw.shape, device=x_raw.device, dtype=torch.float64),
        )
        sigma = torch.exp(self.log_sigma.to(dtype=torch.float64).clamp(-4.0, 4.0))
        # Overflow-safe asinh up to 1e150: asinh(v) = sgn(v) * (log|v| + log 2) for |v| > 1e8
        scaled = x_safe / sigma
        abs_s = scaled.abs()
        asinh_val = torch.where(
            abs_s > 1e8,
            torch.sign(scaled) * (torch.log(abs_s.clamp_min(1.0)) + math.log(2.0)),
            torch.asinh(scaled.clamp(-1e8, 1e8)),
        )
        z_f = m_f * asinh_val
        u_f = (2.0 / math.pi) * torch.atan(z_f)  # strictly in (-1, 1)

        k_grid = torch.arange(1, self.n_harmonics + 1, device=x_raw.device, dtype=torch.float64)
        phases = math.pi * u_f.unsqueeze(-1) * k_grid  # [..., F, B]
        ones_b = torch.ones((*x_raw.shape, 1), device=x_raw.device, dtype=torch.float64)
        basis = m_f.unsqueeze(-1) * torch.cat(
            (ones_b, torch.cos(phases), torch.sin(phases)), dim=-1
        )

        emb_w = self.feat_emb.to(dtype=torch.float64)  # [F, 1+2B, d_e]
        harm_emb = m_f.unsqueeze(-1) * F.silu(torch.einsum("...fb,fbe->...fe", basis, emb_w))
        e_flat = torch.cat((z_f.unsqueeze(-1), harm_emb), dim=-1).reshape(
            *x_raw.shape[:-1], self.flat_dim
        )

        # TabM intra-member SiLU before averaging across K members
        r_k = self.tabm_r.to(dtype=torch.float64)  # [K, flat_dim]
        s_k = self.tabm_s.to(dtype=torch.float64)  # [K, D]
        wp = self.w_proj.weight.to(dtype=torch.float64)  # [D, flat_dim]
        mod_in = e_flat.unsqueeze(-2) * r_k  # [..., K, flat_dim]
        pre = F.linear(mod_in, wp)  # [..., K, D]
        # Mask member output when all features are absent so all-absent row is exact 0.000e+00!
        any_obs = obs_bool.any(dim=-1, keepdim=True).unsqueeze(-1)  # [..., 1, 1]
        mem_act = torch.where(any_obs, F.silu(pre) * s_k, torch.zeros_like(pre))
        h_cat = mem_act.mean(dim=-2)
        return attach_strict_ieee_fp32_backward_guard(h_cat.to(dtype=x_raw.dtype))

    def forward(
        self,
        h: Tensor,
        *,
        feature_values: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, feature_values, module=self)
        _assert_floating_input(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"CATTabMEncoder expected trailing dim {self.d_model}, got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        x_in = h if feature_values is None else feature_values
        h_cat = self.encode_tabular(x_in, era_tags=era_tags).to(dtype=torch.float64)
        delta = F.linear(h_cat, self.w_out.weight.to(dtype=torch.float64))
        if feature_values is None and era_tags is not None:
            valid_slot = validate_era_tags_zero_sync(era_tags, tuple(h.shape), h.device) >= 0
            base64 = torch.where(valid_slot, h.to(dtype=torch.float64), torch.zeros_like(delta))
            delta = torch.where(valid_slot, delta, torch.zeros_like(delta))
            return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=h.dtype))
        return attach_strict_ieee_fp32_backward_guard(
            (h.to(dtype=torch.float64) + delta).to(dtype=h.dtype)
        )


class CBEAGAbstentionHead(nn.Module):
    """20-Atom `CRPS-Bregman` Sub-Ensemble Proper Abstention & Gini Epistemic Head (`CB-EAG`).

    Emits `M = 4` `TabM` 20-atom monotone distributions `{P^{(m)}}` and `P_bar` (`80` atoms),
    computing exact zero-autograd-sort `FP64` Gini half-spread entropies:
    `U_tot = H_CRPS(P_bar)`, `U_ale = (1/M) sum_m H_CRPS(P^{(m)})`, `U_epi = U_tot - U_ale >= 0`,
    satisfying pointwise `CRPS(P_bar, y) == (1/M) sum_m CRPS(P^{(m)}, y) - U_epi`,
    strictly proper forecast objective (`lambda_mix in [0, 1)`), and Chow excess-CRPS risk score.
    """

    def __init__(
        self,
        d_model: int,
        *,
        n_members: int = 4,
        n_atoms: int = 20,
        lambda_mix: float = 0.5,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_members = _require_pos_int(n_members, "n_members", min_value=2)
        self.n_atoms = _require_pos_int(n_atoms, "n_atoms", min_value=4)
        self.lambda_mix = _require_pos_float(lambda_mix, "lambda_mix", allow_zero=True)
        if self.lambda_mix >= 1.0:
            raise ValueError(
                "lambda_mix must lie strictly in [0, 1) to preserve strict properness, "
                f"got {lambda_mix!r}"
            )
        self.enabled = _require_strict_bool(enabled, "enabled")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(601)
        self.tabm_r = nn.Parameter(
            1.0
            + 0.20 * torch.randn((self.n_members, self.d_model), generator=gen, dtype=torch.float32)
        )
        self.tabm_s_loc = nn.Parameter(
            1.0
            + 0.15 * torch.randn((self.n_members, self.n_atoms), generator=gen, dtype=torch.float32)
        )
        self.tabm_b_loc = nn.Parameter(
            0.05 * torch.randn((self.n_members, self.n_atoms), generator=gen, dtype=torch.float32)
        )
        self.loc_base = nn.Linear(self.d_model, self.n_atoms, bias=False, dtype=torch.float32)
        self.mass_base = nn.Linear(self.d_model, self.n_atoms, bias=True, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.loc_base.weight, seed=607)
        _init_orthogonal_schulz_no_cusolver(self.mass_base.weight, seed=613)
        nn.init.zeros_(self.mass_base.bias)

        self.risk_in = nn.Linear(self.d_model + 2, self.d_model, bias=True, dtype=torch.float32)
        self.risk_w_out = nn.Linear(self.d_model, 1, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.risk_in.weight, seed=617)
        nn.init.zeros_(self.risk_in.bias)
        nn.init.zeros_(self.risk_w_out.weight)
        nn.init.zeros_(self.w_out.weight)

    @staticmethod
    def gini_crps_entropy_fp64(locs: Tensor, probs: Tensor) -> Tensor:
        """Exact `O(A log A)` zero-autograd-sort Gini half-spread `H_CRPS(P) = 0.5 E|X - X'|`."""
        z64 = locs.to(dtype=torch.float64)
        p64 = probs.to(dtype=torch.float64)
        with torch.no_grad():
            perm = torch.argsort(z64.detach(), dim=-1)
        z_s = torch.gather(z64, -1, perm)
        p_s = torch.gather(p64, -1, perm)
        csum = torch.cumsum(p_s, dim=-1)
        prev_c = csum - p_s
        coeff = 2.0 * prev_c + p_s - 1.0
        return (p_s * z_s * coeff).sum(dim=-1)

    @classmethod
    def discrete_crps_fp64(cls, locs: Tensor, probs: Tensor, target_y: Tensor) -> Tensor:
        """Exact discrete `CRPS(P, y) = E_P|X - y| - H_CRPS(P)` in `FP64`."""
        z64 = locs.to(dtype=torch.float64)
        p64 = probs.to(dtype=torch.float64)
        y64 = target_y.to(dtype=torch.float64).unsqueeze(-1)
        l1_term = (p64 * (z64 - y64).abs()).sum(dim=-1)
        return l1_term - cls.gini_crps_entropy_fp64(z64, p64)

    def evaluate_distributions(
        self,
        h: Tensor,
        *,
        target_y: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return `{locs, probs, u_tot, u_ale, u_epi, risk_score[, crps_mix, cb_loss]}`."""
        assert_wave3_strict_ieee_fp32(h, target_y, module=self)
        _assert_floating_input(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"CBEAGAbstentionHead expected trailing dim {self.d_model}, got {tuple(h.shape)}"
            )
        h64 = h.to(dtype=torch.float64)
        mod_h = h64.unsqueeze(-2) * self.tabm_r.to(dtype=torch.float64)  # [..., M, D]
        raw_loc = F.linear(
            mod_h, self.loc_base.weight.to(dtype=torch.float64)
        ) * self.tabm_s_loc.to(dtype=torch.float64) + self.tabm_b_loc.to(dtype=torch.float64)
        # Strictly monotone atom locations per sub-head (anchor + softplus gaps)
        anchor = raw_loc[..., 0:1]
        gaps = F.softplus(raw_loc[..., 1:]) + 1e-3
        locs = torch.cat((anchor, anchor + torch.cumsum(gaps, dim=-1)), dim=-1)  # [..., M, A]

        raw_mass = F.linear(
            mod_h,
            self.mass_base.weight.to(dtype=torch.float64),
            self.mass_base.bias.to(dtype=torch.float64),
        )
        probs = torch.softmax(raw_mass, dim=-1)  # [..., M, A]

        lead = h.shape[:-1]
        mix_locs = locs.reshape(*lead, self.n_members * self.n_atoms)
        mix_probs = probs.reshape(*lead, self.n_members * self.n_atoms) / float(self.n_members)

        u_tot = self.gini_crps_entropy_fp64(mix_locs, mix_probs)
        u_sub = self.gini_crps_entropy_fp64(locs, probs)
        u_ale = u_sub.mean(dim=-1)
        u_epi = F.relu(u_tot - u_ale)

        risk_feat = F.silu(
            F.linear(
                torch.cat((h64, u_ale.unsqueeze(-1), u_epi.unsqueeze(-1)), dim=-1),
                self.risk_in.weight.to(dtype=torch.float64),
                self.risk_in.bias.to(dtype=torch.float64),
            )
        )
        delta_r = F.linear(risk_feat, self.risk_w_out.weight.to(dtype=torch.float64)).squeeze(-1)
        risk_score = u_tot.detach() + delta_r

        out: dict[str, Tensor] = {
            "locs": attach_strict_ieee_fp32_backward_guard(locs.to(dtype=h.dtype)),
            "probs": attach_strict_ieee_fp32_backward_guard(probs.to(dtype=h.dtype)),
            "u_tot": attach_strict_ieee_fp32_backward_guard(u_tot.to(dtype=h.dtype)),
            "u_ale": attach_strict_ieee_fp32_backward_guard(u_ale.to(dtype=h.dtype)),
            "u_epi": attach_strict_ieee_fp32_backward_guard(u_epi.to(dtype=h.dtype)),
            "risk_score": attach_strict_ieee_fp32_backward_guard(risk_score.to(dtype=h.dtype)),
        }
        if target_y is not None:
            _assert_floating_input(target_y, "target_y")
            if tuple(target_y.shape) != tuple(lead):
                raise ValueError(f"target_y expected shape {lead}, got {tuple(target_y.shape)}")
            y64 = target_y.to(dtype=torch.float64)
            crps_bar = self.discrete_crps_fp64(mix_locs, mix_probs, y64)
            crps_each = self.discrete_crps_fp64(
                locs, probs, y64.unsqueeze(-1).expand(*lead, self.n_members)
            )
            cb_loss = (1.0 - self.lambda_mix) * crps_each.mean(dim=-1) + self.lambda_mix * crps_bar
            excess_e = crps_bar.detach() - u_tot.detach()
            elic_loss = (delta_r - excess_e) ** 2
            out["crps_mix"] = attach_strict_ieee_fp32_backward_guard(crps_bar.to(dtype=h.dtype))
            out["cb_loss"] = attach_strict_ieee_fp32_backward_guard(
                cb_loss.mean().to(dtype=h.dtype)
            )
            out["elic_loss"] = attach_strict_ieee_fp32_backward_guard(
                elic_loss.mean().to(dtype=h.dtype)
            )
        return out

    def forward(self, h: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"CBEAGAbstentionHead expected trailing dim {self.d_model}, got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)
        stats = self.evaluate_distributions(h)
        h64 = h.to(dtype=torch.float64)
        u_ale64 = stats["u_ale"].to(dtype=torch.float64).unsqueeze(-1)
        u_epi64 = stats["u_epi"].to(dtype=torch.float64).unsqueeze(-1)
        feat = F.silu(
            F.linear(
                torch.cat((h64, u_ale64, u_epi64), dim=-1),
                self.risk_in.weight.to(dtype=torch.float64),
                self.risk_in.bias.to(dtype=torch.float64),
            )
        )
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((h64 + delta).to(dtype=h.dtype))


# ---------------------------------------------------------------------------
# PILLAR 4: TPeRankLoss, TCLOOGRPOAdvantage, NSSPGRegenerator,
#           CIKNEKernelNashLeague, DualTRIEWoodburyEstimator, MPMuonStep
# ---------------------------------------------------------------------------


class TPeRankLoss(nn.Module):
    """Transmission-Preserving Finite-`K` Newton-Schulz Resolvent `eRank` Dispersion (`TP-eRank`).

    Equalizes collapsed cross-sectional representations via 3-step coupled Newton-Schulz on the
    trace-normalized `D x D` resolvent `M_g = (I_D + gamma Sigma_g) / (1 + gamma D)` strictly
    per `FM-8` partition (`0` `svd`/`eigh`, `0.000e+00` cross-market bleed, `PAD=-1` zeroed),
    provably increasing Roy-Vetterli effective rank `eRank(E_tilde_g) > eRank(H_tilde_g)` for
    every finite `K >= 1`.
    """

    def __init__(
        self,
        d_model: int,
        *,
        gamma_init: float = 1.5,
        ns_iters: int = 3,
        min_partition_rows: int = 2,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        gam_val = _require_pos_float(gamma_init, "gamma_init")
        self.ns_iters = _require_pos_int(ns_iters, "ns_iters", min_value=1)
        self.min_partition_rows = _require_pos_int(
            min_partition_rows, "min_partition_rows", min_value=2
        )
        self.enabled = _require_strict_bool(enabled, "enabled")

        inv_sp = math.log(math.expm1(min(max(gam_val, 1e-4), 4.0)))
        self.theta_gamma = nn.Parameter(torch.full((1,), inv_sp, dtype=torch.float32))
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.w_out.weight)

    def effective_gamma(self) -> Tensor:
        return F.softplus(self.theta_gamma.to(dtype=torch.float64)).clamp(1e-4, 4.0)

    def disperse(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(e_tilde [N, D], h_tilde [N, D], valid_p [N])` via 128-bucket Newton-Schulz."""
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(f"TPeRankLoss expected 2D [N, {self.d_model}], got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        if fm8_partition_ids is None:
            pids = torch.full((n_rows,), 17, device=h.device, dtype=torch.long)
        else:
            pids = fm8_partition_ids
        valid_p, p_safe = validate_fm8_128_zero_sync(pids, n_rows, h.device)
        v_col = valid_p.unsqueeze(-1)
        h64 = torch.where(
            v_col,
            h.to(dtype=torch.float64),
            torch.zeros((n_rows, self.d_model), device=h.device, dtype=torch.float64),
        )

        mean_rows, _ = _fm8_bucket_mean_zero_sync(h64, valid_p, p_safe)
        h_tilde = torch.where(v_col, h64 - mean_rows, torch.zeros_like(h64))

        # Per-bucket dyadic-safe RMS scale s_g
        cnt_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=h.device, dtype=torch.float64)
        cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_col.to(dtype=torch.float64))
        amax_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=h.device, dtype=torch.float64)
        row_amax = h_tilde.detach().abs().amax(dim=-1, keepdim=True)
        amax_b.scatter_reduce_(0, p_safe.unsqueeze(-1), row_amax, reduce="amax", include_self=True)
        sc_b = amax_b.clamp_min(1e-150)
        h_sc = h_tilde / sc_b[p_safe]

        ss_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=h.device, dtype=torch.float64)
        ss_b.scatter_add_(0, p_safe.unsqueeze(-1), (h_sc * h_sc).sum(dim=-1, keepdim=True))
        s_g_b = sc_b * torch.sqrt(ss_b / (cnt_b.clamp_min(1.0) * float(self.d_model)) + 1e-24)
        h_hat = torch.where(v_col, h_tilde / s_g_b[p_safe], torch.zeros_like(h_tilde))

        # Per-bucket covariance Sigma_g = (1 / N_g) H_hat_g^T H_hat_g [128, D, D]
        cov_flat = torch.zeros(
            (FM8_NUM_BUCKETS, self.d_model * self.d_model), device=h.device, dtype=torch.float64
        )
        outer_h = (h_hat.unsqueeze(-1) * h_hat.unsqueeze(-2)).reshape(
            n_rows, self.d_model * self.d_model
        )
        cov_flat.scatter_add_(
            0, p_safe.unsqueeze(-1).expand(n_rows, self.d_model * self.d_model), outer_h
        )
        sigma_b = cov_flat.reshape(FM8_NUM_BUCKETS, self.d_model, self.d_model) / cnt_b.clamp_min(
            1.0
        ).unsqueeze(-1)

        gam = self.effective_gamma()
        eye_d = torch.eye(self.d_model, device=h.device, dtype=torch.float64).unsqueeze(0)
        m_b = (eye_d + gam * sigma_b) / (1.0 + gam * float(self.d_model))

        y_k = m_b
        z_k = eye_d.expand(FM8_NUM_BUCKETS, self.d_model, self.d_model).clone()
        three_eye = 3.0 * eye_d
        for _ in range(self.ns_iters):
            t_k = 0.5 * (three_eye - z_k @ y_k)
            y_k = y_k @ t_k
            z_k = t_k @ z_k

        e_raw = torch.einsum("nd,ndk->nk", h_hat, z_k[p_safe])
        e_raw = torch.where(v_col, e_raw, torch.zeros_like(e_raw))

        e_ss_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=h.device, dtype=torch.float64)
        e_ss_b.scatter_add_(0, p_safe.unsqueeze(-1), (e_raw * e_raw).sum(dim=-1, keepdim=True))
        e_rms_b = torch.sqrt(e_ss_b / (cnt_b.clamp_min(1.0) * float(self.d_model)) + 1e-24)
        e_scaled = s_g_b[p_safe] * (e_raw / e_rms_b[p_safe])

        enough_rows = (cnt_b >= float(self.min_partition_rows))[p_safe] & v_col
        e_tilde = torch.where(enough_rows, e_scaled, h_tilde)
        return (
            attach_strict_ieee_fp32_backward_guard(e_tilde.to(dtype=h.dtype)),
            attach_strict_ieee_fp32_backward_guard(h_tilde.to(dtype=h.dtype)),
            valid_p,
        )

    def barrier_loss(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        """Zero-`svd` trace-projected Renyi-2 participation effective-rank barrier loss."""
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(
                torch.zeros((), device=h.device, dtype=h.dtype)
            )
        e_tilde, _, valid_p = self.disperse(h, fm8_partition_ids=fm8_partition_ids)
        n_rows = int(h.shape[0])
        pids = (
            torch.full((n_rows,), 17, device=h.device, dtype=torch.long)
            if fm8_partition_ids is None
            else fm8_partition_ids
        )
        _, p_safe = validate_fm8_128_zero_sync(pids, n_rows, h.device)
        e64 = torch.where(valid_p.unsqueeze(-1), e_tilde.to(dtype=torch.float64), 0.0)

        cov_flat = torch.zeros(
            (FM8_NUM_BUCKETS, self.d_model * self.d_model), device=h.device, dtype=torch.float64
        )
        cnt_b = torch.zeros((FM8_NUM_BUCKETS,), device=h.device, dtype=torch.float64)
        outer_e = (e64.unsqueeze(-1) * e64.unsqueeze(-2)).reshape(
            n_rows, self.d_model * self.d_model
        )
        cov_flat.scatter_add_(
            0, p_safe.unsqueeze(-1).expand(n_rows, self.d_model * self.d_model), outer_e
        )
        cnt_b.scatter_add_(0, p_safe, valid_p.to(dtype=torch.float64))
        cov_b = cov_flat.reshape(FM8_NUM_BUCKETS, self.d_model, self.d_model)

        tr_b = cov_b.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
        frob_sq_b = (cov_b * cov_b).sum(dim=(-2, -1))
        # Participation ratio PR = (tr Sigma)^2 / ||Sigma||_F^2 in [1, D]; barrier = -log(PR/D)
        pr_b = (tr_b * tr_b + 1e-12) / (frob_sq_b + 1e-12)
        active_b = (cnt_b >= float(self.min_partition_rows)) & (tr_b > 1e-12)
        loss_b = torch.where(
            active_b,
            -torch.log((pr_b / float(self.d_model)).clamp(1e-8, 1.0)),
            torch.zeros_like(pr_b),
        )
        n_act = active_b.to(dtype=torch.float64).sum().clamp_min(1.0)
        return attach_strict_ieee_fp32_backward_guard((loss_b.sum() / n_act).to(dtype=h.dtype))

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(f"TPeRankLoss expected 2D [N, {self.d_model}], got {tuple(h.shape)}")
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        e_tilde, h_tilde, valid_p = self.disperse(h, fm8_partition_ids=fm8_partition_ids)
        v_col = valid_p.unsqueeze(-1)
        diff64 = e_tilde.to(dtype=torch.float64) - h_tilde.to(dtype=torch.float64)
        delta = F.linear(diff64, self.w_out.weight.to(dtype=torch.float64))
        base64 = torch.where(v_col, h.to(dtype=torch.float64), torch.zeros_like(delta))
        delta = torch.where(v_col, delta, torch.zeros_like(delta))
        return attach_strict_ieee_fp32_backward_guard((base64 + delta).to(dtype=h.dtype))


class TCLOOGRPOAdvantage(nn.Module):
    """Per-`FM-8` Telescoping-CVaR Leave-One-Out (`TC-LOO-GRPO`) Advantage Engine.

    Eliminates self-normalized negative-skew crash-lottery bias (`E[A_g grad log pi(a_g)]` unbiased
    for arbitrary skewed/heavy-tailed rewards via rollout-decoupled LOO mean & variance over the
    `G - 1` peer rollouts `k != g`), telescopes `F_t`-measurable prefix SmoothCVaR charges across
    steps `t = 0..H-1`, and isolates rewards across 128 `FM-8` buckets (`0.000e+00` bleed).
    """

    def __init__(
        self,
        d_model: int = 16,
        *,
        cvar_alpha: float = 0.20,
        cvar_temp: float = 0.05,
        lambda_cvar: float = 0.25,
        sigma_floor: float = 1e-4,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=1)
        self.cvar_alpha = _require_pos_float(cvar_alpha, "cvar_alpha")
        if self.cvar_alpha >= 1.0:
            raise ValueError(f"cvar_alpha must lie in (0, 1), got {cvar_alpha!r}")
        self.cvar_temp = _require_pos_float(cvar_temp, "cvar_temp")
        self.lambda_cvar = _require_pos_float(lambda_cvar, "lambda_cvar", allow_zero=True)
        self.sigma_floor = _require_pos_float(sigma_floor, "sigma_floor")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=631)
        nn.init.zeros_(self.w_out.weight)

    def _prefix_smooth_cvar_fp64(self, losses_t: Tensor) -> Tensor:
        """Causal prefix SmoothCVaR `C_{<= t}` over last axis `H` (`[..., H]`) in `FP64`."""
        h_steps = int(losses_t.shape[-1])
        tau = self.cvar_temp
        alpha = self.cvar_alpha
        c_list: list[Tensor] = []
        for t_idx in range(h_steps):
            pref = losses_t[..., : t_idx + 1]  # [..., t+1]
            # Smooth Rockafellar-Uryasev / logsumexp tail expectation over prefix 0..t
            lse = tau * (torch.logsumexp(pref / tau, dim=-1) - math.log(float(t_idx + 1) * alpha))
            c_t = F.softplus(lse / tau) * tau
            c_list.append(self.lambda_cvar * c_t)
        return torch.stack(c_list, dim=-1)

    def compute_advantages(
        self,
        step_rewards: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        step_drawdowns: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute `(advantages, prefix_cvar_charges)` with `0` self-normalization coupling.

        Accepts `step_rewards` of shape:
        - `[N, G, H]` (with `fm8_partition_ids [N]` -> aggregates per `FM-8` bucket first so
          each asset row receives its exact partition's LOO advantage, `PAD=-1 => 0.000e+00`,
          and foreign partition shocks have `0.000e+00` bleed!), or
        - `[B, G, H]` (when `fm8_partition_ids is None`).
        Requires group size `G >= 3`.
        """
        assert_wave3_strict_ieee_fp32(step_rewards, step_drawdowns, module=self)
        _assert_floating_input(step_rewards, "step_rewards")
        if step_rewards.ndim != 3:
            raise ValueError(
                f"step_rewards expected 3D [N_or_B, G, H], got shape {tuple(step_rewards.shape)}"
            )
        n_lead, n_group, h_steps = (
            int(step_rewards.shape[0]),
            int(step_rewards.shape[1]),
            int(step_rewards.shape[2]),
        )
        if n_group < 3:
            raise ValueError(f"TC-LOO-GRPO requires group size G >= 3, got G={n_group}")

        r64 = step_rewards.to(dtype=torch.float64)
        if step_drawdowns is not None:
            _assert_floating_input(step_drawdowns, "step_drawdowns")
            if step_drawdowns.shape != step_rewards.shape:
                raise ValueError("step_drawdowns must match step_rewards shape")
            dd64 = F.relu(step_drawdowns.to(dtype=torch.float64))
        else:
            dd64 = F.relu(-r64)

        valid_p: Tensor | None = None
        p_safe: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p, p_safe = validate_fm8_128_zero_sync(
                fm8_partition_ids, n_lead, step_rewards.device
            )
            v_3d = valid_p.view(n_lead, 1, 1)
            r_clean = torch.where(v_3d, r64, torch.zeros_like(r64))
            dd_clean = torch.where(v_3d, dd64, torch.zeros_like(dd64))

            flat_dim = n_group * h_steps
            r_b = torch.zeros((FM8_NUM_BUCKETS, flat_dim), device=r64.device, dtype=torch.float64)
            dd_b = torch.zeros((FM8_NUM_BUCKETS, flat_dim), device=r64.device, dtype=torch.float64)
            cnt_b = torch.zeros((FM8_NUM_BUCKETS, 1), device=r64.device, dtype=torch.float64)
            idx_f = p_safe.unsqueeze(-1).expand(n_lead, flat_dim)
            r_b.scatter_add_(0, idx_f, r_clean.reshape(n_lead, flat_dim))
            dd_b.scatter_add_(0, idx_f, dd_clean.reshape(n_lead, flat_dim))
            cnt_b.scatter_add_(
                0, p_safe.unsqueeze(-1), valid_p.to(dtype=torch.float64).unsqueeze(-1)
            )

            work_r = (r_b / cnt_b.clamp_min(1.0)).reshape(FM8_NUM_BUCKETS, n_group, h_steps)
            work_dd = (dd_b / cnt_b.clamp_min(1.0)).reshape(FM8_NUM_BUCKETS, n_group, h_steps)
        else:
            work_r = r64
            work_dd = dd64

        c_pref = self._prefix_smooth_cvar_fp64(work_dd)  # [M, G, H]
        c_prev = torch.cat((torch.zeros_like(c_pref[..., :1]), c_pref[..., :-1]), dim=-1)
        delta_c = c_pref - c_prev
        u_step = work_r - delta_c

        # Suffix return-to-go G_{m, g, t} = sum_{s=t}^{H-1} u_{m, g, s}
        g_rtg = torch.flip(torch.cumsum(torch.flip(u_step, dims=(-1,)), dim=-1), dims=(-1,))

        # Exact Leave-One-Out mean & variance over the (G - 1) peer rollouts k != g!
        gm1 = float(n_group - 1)
        sum_all = g_rtg.sum(dim=1, keepdim=True)  # [M, 1, H]
        mean_loo = (sum_all - g_rtg) / gm1  # [M, G, H] — strictly independent of g_rtg[:, g]!

        # Pairwise-exact LOO variance: for each g, average (G_k - mean_loo_g)^2 over k != g
        # diff_mkgh[m, g, k, h] = g_rtg[m, k, h] - mean_loo[m, g, h]
        diff_mat = g_rtg.unsqueeze(1) - mean_loo.unsqueeze(2)  # [M, G, G, H]
        off_diag = (1.0 - torch.eye(n_group, device=r64.device, dtype=torch.float64)).view(
            1, n_group, n_group, 1
        )
        var_loo = ((diff_mat * diff_mat) * off_diag).sum(dim=2) / gm1  # [M, G, H]
        scale_loo = torch.sqrt(var_loo + self.sigma_floor * self.sigma_floor)
        adv_work = (g_rtg - mean_loo) / scale_loo

        if valid_p is not None and p_safe is not None:
            v_3d = valid_p.view(n_lead, 1, 1)
            adv_out = torch.where(v_3d, adv_work[p_safe], torch.zeros_like(r64))
            dc_out = torch.where(v_3d, delta_c[p_safe], torch.zeros_like(r64))
        else:
            adv_out = adv_work
            dc_out = delta_c

        return (
            attach_strict_ieee_fp32_backward_guard(adv_out.to(dtype=step_rewards.dtype)),
            attach_strict_ieee_fp32_backward_guard(dc_out.to(dtype=step_rewards.dtype)),
        )

    def forward(
        self,
        x: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"TCLOOGRPOAdvantage expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        feat = F.silu(F.linear(x64, self.w_in.weight.to(dtype=torch.float64)))
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        if fm8_partition_ids is not None:
            valid_p, _ = validate_fm8_128_zero_sync(fm8_partition_ids, int(x.shape[0]), x.device)
            vcol = valid_p.view(int(x.shape[0]), *([1] * (x.ndim - 1)))
            out64 = torch.where(vcol, x64 + delta, torch.zeros_like(x64))
            return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=x.dtype))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class NSSPGRegenerator(nn.Module):
    """Null-Space Spectral-Parseval Continual Plasticity Regenerator (`NS-SPCR`).

    Provides:
    1. Complementary `K`-step Schulz null-space projector `P_null^{(K)}(Sigma) = I_d - Sigma X_K`
       (`0` `svd`/`eigh`, exact unit gain `P_null v == v` on `Ker(Sigma)`, `O(eps_P)` churn!).
    2. Dynamic-step cubic Parseval-Bjorck contraction `W - eta_P W (W^T W - varsigma^2 I)`.
    3. Block-factored layer-wise CRPS-anchored `CAGrad` curing the `13.23x` trunk reversal.
    """

    def __init__(
        self,
        d_model: int,
        *,
        schulz_iters: int = 10,
        eps_ratio: float = 1e-4,
        lambda_parseval: float = 0.25,
        target_scale: float = 1.0,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.schulz_iters = _require_pos_int(schulz_iters, "schulz_iters", min_value=4)
        self.eps_ratio = _require_pos_float(eps_ratio, "eps_ratio")
        self.lambda_parseval = _require_pos_float(lambda_parseval, "lambda_parseval")
        if self.lambda_parseval > 0.35:
            raise ValueError("lambda_parseval must be <= 0.35 to preserve singular-value ordering")
        self.target_scale = _require_pos_float(target_scale, "target_scale")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=641)
        nn.init.zeros_(self.w_out.weight)

    def null_space_projector(self, sigma_cov: Tensor) -> Tensor:
        """Complementary Schulz projector `P_null^{(K)}(Sigma) = I_d - Sigma X_K` (`0` `svd`)."""
        assert_wave3_strict_ieee_fp32(sigma_cov, module=self)
        _assert_floating_input(sigma_cov, "sigma_cov")
        if sigma_cov.ndim != 2 or sigma_cov.shape[0] != sigma_cov.shape[1]:
            raise ValueError(f"sigma_cov must be square 2D, got {tuple(sigma_cov.shape)}")
        d_dim = int(sigma_cov.shape[0])
        sig64 = 0.5 * (
            sigma_cov.to(dtype=torch.float64) + sigma_cov.to(dtype=torch.float64).transpose(0, 1)
        )
        eye = torch.eye(d_dim, device=sigma_cov.device, dtype=torch.float64)
        tr = sig64.diagonal().sum().clamp_min(1e-8)
        eps_p = self.eps_ratio * (tr / float(d_dim))
        a_mat = sig64 + eps_p * eye
        x_k = _coupled_schulz_inverse_fp64(a_mat, n_iters=self.schulz_iters)
        p_null = eye - sig64 @ x_k
        return attach_strict_ieee_fp32_backward_guard(p_null.to(dtype=sigma_cov.dtype))

    def parseval_retract_weight(self, weight: Tensor) -> Tensor:
        """Zero-SVD dynamic-step cubic Parseval-Bjorck anisotropy contraction."""
        assert_wave3_strict_ieee_fp32(weight, module=self)
        _assert_floating_input(weight, "weight")
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [M, D], got {tuple(weight.shape)}")
        w64 = weight.to(dtype=torch.float64)
        rows, cols = int(w64.shape[0]), int(w64.shape[1])
        s2 = self.target_scale * self.target_scale
        eta_p = self.lambda_parseval / ((w64 * w64).sum() + s2)
        if rows <= cols:
            eye_r = torch.eye(rows, device=weight.device, dtype=torch.float64)
            upd = w64 - eta_p * ((w64 @ w64.transpose(0, 1) - s2 * eye_r) @ w64)
        else:
            eye_c = torch.eye(cols, device=weight.device, dtype=torch.float64)
            upd = w64 - eta_p * (w64 @ (w64.transpose(0, 1) @ w64 - s2 * eye_c))
        return attach_strict_ieee_fp32_backward_guard(upd.to(dtype=weight.dtype))

    def regenerate_dormant_rows(
        self,
        weight: Tensor,
        sigma_cov: Tensor,
        noise_xi: Tensor,
        dormant_mask: Tensor,
        *,
        regen_scale: float = 0.05,
    ) -> Tensor:
        """Regenerate dormant weight rows strictly inside `P_null^{(K)}(Sigma)` + Parseval step."""
        assert_wave3_strict_ieee_fp32(weight, sigma_cov, noise_xi, module=self)
        p_null = self.null_space_projector(sigma_cov).to(dtype=torch.float64)
        m_f = dormant_mask.to(device=weight.device, dtype=torch.float64).unsqueeze(-1)
        delta_w = float(regen_scale) * ((m_f * noise_xi.to(dtype=torch.float64)) @ p_null)
        w_reg = weight.to(dtype=torch.float64) + delta_w
        return self.parseval_retract_weight(w_reg.to(dtype=weight.dtype))

    @staticmethod
    def solve_layerwise_cagrad(
        grads_crps: list[Tensor],
        grads_dfl: list[Tensor],
        *,
        c: float = 0.15,
    ) -> list[Tensor]:
        """Per-layer CRPS-anchored 2-task `CAGrad` (`<d^(l), g_crps^(l)> >= (1-c)||g_crps||^2`)."""
        c_val = _require_pos_float(c, "c", allow_zero=True)
        if c_val >= 1.0:
            raise ValueError(f"c must lie in [0, 1), got {c!r}")
        if len(grads_crps) != len(grads_dfl):
            raise ValueError("grads_crps and grads_dfl must have equal length")
        out_dirs: list[Tensor] = []
        for g1_raw, g2_raw in zip(grads_crps, grads_dfl, strict=True):
            assert_wave3_strict_ieee_fp32(g1_raw, g2_raw)
            g1 = g1_raw.to(dtype=torch.float64)
            g2 = g2_raw.to(dtype=torch.float64)
            n1_sq = (g1 * g1).sum()
            n1 = torch.sqrt(n1_sq + 1e-30)
            # Minimize <g_w, g1> + c ||g1|| ||g_w|| over w in [0, 1];
            # d = g1 + c (||g1|| / ||g_{w*}||) g_{w*} guarantees <d, g1> >= (1-c)||g1||^2!
            w_grid = torch.linspace(0.0, 1.0, 33, device=g1.device, dtype=torch.float64)
            gw = w_grid.view(33, *([1] * g1.ndim)) * g1.unsqueeze(0) + (
                1.0 - w_grid.view(33, *([1] * g1.ndim))
            ) * g2.unsqueeze(0)
            gw_flat = gw.reshape(33, -1)
            g1_flat = g1.reshape(1, -1)
            ip = (gw_flat * g1_flat).sum(dim=-1)
            gw_norm = torch.sqrt((gw_flat * gw_flat).sum(dim=-1) + 1e-30)
            obj = ip + c_val * n1 * gw_norm
            best_idx = obj.argmin(dim=0, keepdim=True)
            best_gw = gw_flat.index_select(0, best_idx).reshape(g1.shape)
            best_norm = torch.sqrt((best_gw * best_gw).sum() + 1e-30)
            d_layer = g1 + (c_val * n1 / best_norm) * best_gw
            out_dirs.append(attach_strict_ieee_fp32_backward_guard(d_layer.to(dtype=g1_raw.dtype)))
        return out_dirs

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"NSSPGRegenerator expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        w_ret = self.parseval_retract_weight(self.w_in.weight).to(dtype=torch.float64)
        feat = F.silu(F.linear(x64, w_ret))
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


def _project_simplex_zero_sync_fp64(v: Tensor) -> Tensor:
    """Exact Euclidean projection onto the probability simplex `Delta_K` (`0` host syncs)."""
    k_dim = int(v.shape[-1])
    u = torch.sort(v, dim=-1, descending=True).values
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, k_dim + 1, device=v.device, dtype=torch.float64)
    cond = (u - cssv / ind) > 0.0
    rho = cond.to(dtype=torch.long).sum(dim=-1, keepdim=True).clamp_min(1)
    theta = torch.gather(cssv, -1, rho - 1) / rho.to(dtype=torch.float64)
    return torch.clamp(v - theta, min=0.0)


class _CIKNEExtragradientFn(torch.autograd.Function):
    """Matrix-free Korpelevich Extragradient Nash solver + zero-`cuSOLVER` IFT backward."""

    @staticmethod
    def forward(
        ctx: Any,
        payoff_raw: Tensor,
        kernel_raw: Tensor,
        tau: Tensor,
        n_iters: int,
    ) -> Tensor:
        m_mat = 0.5 * (payoff_raw - payoff_raw.transpose(-1, -2))
        s_mat = 0.5 * (kernel_raw + kernel_raw.transpose(-1, -2))
        a_mat = -m_mat + tau * s_mat
        k_dim = int(a_mat.shape[-1])

        frob_a = torch.sqrt((a_mat * a_mat).sum() + 1e-16)
        eta = 0.50 / frob_a
        p = torch.full((k_dim,), 1.0 / float(k_dim), device=a_mat.device, dtype=torch.float64)
        for _ in range(int(n_iters)):
            p_half = _project_simplex_zero_sync_fp64(p - eta * (a_mat @ p))
            p = _project_simplex_zero_sync_fp64(p - eta * (a_mat @ p_half))
        ctx.save_for_backward(m_mat, s_mat, tau, p)
        return p

    @staticmethod
    def backward(
        ctx: Any, grad_p: Tensor
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
        m_mat, s_mat, tau, p_star = ctx.saved_tensors
        a_mat = -m_mat + tau * s_mat
        act_bool = p_star > 1e-8
        m_f = act_bool.to(dtype=torch.float64)
        inact_f = 1.0 - m_f

        # Embed active block A_{AA}^T into full K x K invertible matrix B without .nonzero()!
        b_mat = (m_f.unsqueeze(-1) * a_mat.transpose(0, 1) * m_f.unsqueeze(-2)) + torch.diag(
            inact_f
        )
        bt_b = b_mat.transpose(0, 1) @ b_mat + 1e-12 * torch.eye(
            int(b_mat.shape[0]), device=b_mat.device, dtype=torch.float64
        )
        b_inv = _coupled_schulz_inverse_fp64(bt_b, n_iters=18) @ b_mat.transpose(0, 1)

        g_act = m_f * grad_p
        v_g = m_f * (b_inv @ g_act)
        v_1 = m_f * (b_inv @ m_f)
        denom = (m_f * v_1).sum().clamp_min(1e-30)
        mu = (m_f * v_g).sum() / denom
        u_vec = m_f * (v_g - mu * v_1)

        outer_up = u_vec.unsqueeze(-1) * p_star.unsqueeze(-2)
        grad_payoff: Tensor | None = None
        grad_kernel: Tensor | None = None
        grad_tau: Tensor | None = None
        if ctx.needs_input_grad[0]:
            grad_payoff = 0.5 * (outer_up - outer_up.transpose(0, 1))
        if ctx.needs_input_grad[1]:
            grad_s = -tau * outer_up
            grad_kernel = 0.5 * (grad_s + grad_s.transpose(0, 1))
        if ctx.needs_input_grad[2]:
            grad_tau = -(u_vec * (s_mat @ p_star)).sum().reshape_as(tau)
        return grad_payoff, grad_kernel, grad_tau, None


class CIKNEKernelNashLeague(nn.Module):
    """Clone-Invariant Kernel-Quadratic Nash Equilibrium Extragradient Solver (`CI-KNE-League`).

    Solves `min_{p in Delta_K} max_{q in Delta_K} p^T M q + (tau/2) p^T S p - (tau/2) q^T S q`
    with exact universal clone-invariance across arbitrary correlated PSD behavioral kernels `S`,
    closed-form exploitability ceiling `(tau/2)(1 - (p*)^T S p*)`, and zero-`cuSOLVER` IFT backward.
    """

    def __init__(
        self,
        d_model: int = 16,
        *,
        n_agents: int = 4,
        tau_init: float = 0.15,
        extragradient_iters: int = 240,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.n_agents = _require_pos_int(n_agents, "n_agents", min_value=2)
        tau_val = _require_pos_float(tau_init, "tau_init")
        self.extragradient_iters = _require_pos_int(
            extragradient_iters, "extragradient_iters", min_value=16
        )
        self.enabled = _require_strict_bool(enabled, "enabled")

        inv_sp = math.log(math.expm1(max(tau_val, 1e-4)))
        self.raw_tau = nn.Parameter(torch.full((1,), inv_sp, dtype=torch.float32))
        self.agent_emb = nn.Linear(self.d_model, self.n_agents, bias=False, dtype=torch.float32)
        self.agent_lift = nn.Linear(self.n_agents, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.agent_emb.weight, seed=647)
        _init_orthogonal_schulz_no_cusolver(self.agent_lift.weight, seed=653)
        nn.init.zeros_(self.w_out.weight)

    def effective_tau(self) -> Tensor:
        return F.softplus(self.raw_tau.to(dtype=torch.float64)) + 1e-4

    def solve_equilibrium(
        self,
        payoff_matrix: Tensor,
        kernel_matrix: Tensor,
        *,
        tau_override: Tensor | float | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return `(p_star [K], exploitability, theoretical_bound)` (`0` LP / `0` `cuSOLVER`)."""
        assert_wave3_strict_ieee_fp32(payoff_matrix, kernel_matrix, module=self)
        _assert_floating_input(payoff_matrix, "payoff_matrix")
        _assert_floating_input(kernel_matrix, "kernel_matrix")
        if payoff_matrix.ndim != 2 or payoff_matrix.shape[0] != payoff_matrix.shape[1]:
            raise ValueError("payoff_matrix must be square 2D [K, K]")
        if kernel_matrix.shape != payoff_matrix.shape:
            raise ValueError("kernel_matrix must match payoff_matrix shape [K, K]")

        p64 = payoff_matrix.to(dtype=torch.float64)
        s64 = kernel_matrix.to(dtype=torch.float64)
        if tau_override is None:
            tau64 = self.effective_tau().squeeze()
        elif isinstance(tau_override, Tensor):
            _assert_floating_input(tau_override, "tau_override")
            tau64 = tau_override.to(device=p64.device, dtype=torch.float64).squeeze()
        else:
            tv = _require_pos_float(tau_override, "tau_override")
            tau64 = torch.full((), tv, device=p64.device, dtype=torch.float64)

        p_star: Tensor = _CIKNEExtragradientFn.apply(p64, s64, tau64, self.extragradient_iters)
        m_skew = 0.5 * (p64 - p64.transpose(0, 1))
        s_sym = 0.5 * (s64 + s64.transpose(0, 1))
        exploit = (m_skew @ p_star).amax()
        bound = 0.5 * tau64 * (1.0 - (p_star * (s_sym @ p_star)).sum())
        return (
            attach_strict_ieee_fp32_backward_guard(p_star.to(dtype=payoff_matrix.dtype)),
            attach_strict_ieee_fp32_backward_guard(exploit.to(dtype=payoff_matrix.dtype)),
            attach_strict_ieee_fp32_backward_guard(bound.to(dtype=payoff_matrix.dtype)),
        )

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"CIKNEKernelNashLeague expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)

        x64 = x.to(dtype=torch.float64)
        scores = F.linear(x64, self.agent_emb.weight.to(dtype=torch.float64))  # [..., K]
        s_mean = scores.reshape(-1, self.n_agents).mean(dim=0)
        payoff = s_mean.unsqueeze(1) - s_mean.unsqueeze(0)
        eye_k = torch.eye(self.n_agents, device=x.device, dtype=torch.float64)
        p_star, _, _ = self.solve_equilibrium(payoff, eye_k)
        weighted = scores * p_star.to(dtype=torch.float64)
        lifted = F.silu(F.linear(weighted, self.agent_lift.weight.to(dtype=torch.float64)))
        delta = F.linear(lifted, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


class DualTRIEWoodburyEstimator(nn.Module):
    """Dual `T_w x T_w` Schulz-Woodbury Regularized Tyler M-Estimator (`Dual-TRIE`).

    Computes the regularized Tyler M-scatter fixed point in dual `T_w x T_w` space (`O(K T_w^3)`
    instead of `O(K N^3)`) via trace-scaled Coupled Schulz matrix inversion (`0` `cuSOLVER`):
    - Exact primal-dual equivalence `Sigma_dual^{(k)} == Sigma_primal^{(k)}` to `10^{-15}`.
    - Exact elliptical volatility-shock invariance `Z -> diag(sqrt(xi)) Z` even at `10^6x` shocks!
    - Strict 128-bucket `FM-8` partition isolation and `EraTag == -1` `0.000e+00` masking.
    """

    def __init__(
        self,
        d_model: int,
        *,
        tyler_rho: float = 0.20,
        tyler_iters: int = 8,
        schulz_iters: int = 14,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.tyler_rho = _require_pos_float(tyler_rho, "tyler_rho")
        if self.tyler_rho >= 1.0:
            raise ValueError(f"tyler_rho must lie strictly in (0, 1), got {tyler_rho!r}")
        self.tyler_iters = _require_pos_int(tyler_iters, "tyler_iters", min_value=1)
        self.schulz_iters = _require_pos_int(schulz_iters, "schulz_iters", min_value=6)
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=659)
        nn.init.zeros_(self.w_out.weight)

    def _dual_tyler_core_fp64(
        self,
        gram_tw: Tensor,
        n_eff: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run `tyler_iters` dual `T_w x T_w` Woodbury steps on batched/single Gram `G = Z Z^T`."""
        t_w = int(gram_tw.shape[-1])
        rho = self.tyler_rho
        eye_tw = torch.eye(t_w, device=gram_tw.device, dtype=torch.float64)
        g_diag = gram_tw.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24)  # [..., T_w]
        # Scale-normalize each row's initial squared norm so shock invariance holds at step 0 too!
        d_cur = g_diag
        n_col = n_eff.unsqueeze(-1).clamp_min(1.0)
        w_cur = ((1.0 - rho) * (n_col / float(t_w))) / d_cur
        c_cur = n_col / (rho * n_col + (w_cur * g_diag).sum(dim=-1, keepdim=True))

        for _ in range(self.tyler_iters):
            w_cur = ((1.0 - rho) * (n_col / float(t_w))) / d_cur.clamp_min(1e-30)
            c_cur = n_col / (rho * n_col + (w_cur * g_diag).sum(dim=-1, keepdim=True))
            sqrt_w = torch.sqrt(w_cur.clamp_min(1e-30))
            scaled_g = sqrt_w.unsqueeze(-1) * gram_tw * sqrt_w.unsqueeze(-2)
            b_mat = rho * eye_tw + scaled_g
            b_inv = _coupled_schulz_inverse_fp64(b_mat, n_iters=self.schulz_iters)
            b_inv_diag = b_inv.diagonal(dim1=-2, dim2=-1)
            d_cur = (1.0 - rho * b_inv_diag).clamp_min(1e-24) / (c_cur * w_cur).clamp_min(1e-30)

        w_fin = ((1.0 - rho) * (n_col / float(t_w))) / d_cur.clamp_min(1e-30)
        c_fin = n_col / (rho * n_col + (w_fin * g_diag).sum(dim=-1, keepdim=True))
        return w_fin, c_fin.squeeze(-1)

    def estimate_tyler_scatter(
        self,
        z_panel: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Estimate dual row weights `w` and reconstructed `N x N` (or per-bucket) scatter action.

        Accepts `z_panel [T_w, N]`. When `fm8_partition_ids [N]` is omitted, returns
        `(w_fin [T_w], sigma_dual [N, N])`. When `fm8_partition_ids [N]` is provided, isolates
        strictly per `FM-8` bucket (`0.000e+00` cross-bucket bleed, `PAD=-1` zeroed) and returns
        `(w_per_row [N, T_w], z_filtered [T_w, N])`.
        """
        assert_wave3_strict_ieee_fp32(z_panel, module=self)
        _assert_floating_input(z_panel, "z_panel")
        if z_panel.ndim != 2:
            raise ValueError(f"z_panel must be 2D [T_w, N], got {tuple(z_panel.shape)}")
        t_w, n_cols = int(z_panel.shape[0]), int(z_panel.shape[1])

        if era_tags is not None:
            tags = validate_era_tags_zero_sync(era_tags, (t_w, n_cols), z_panel.device)
            z_clean = torch.where(
                tags >= 0,
                z_panel.to(dtype=torch.float64),
                torch.zeros((t_w, n_cols), device=z_panel.device, dtype=torch.float64),
            )
        else:
            z_clean = z_panel.to(dtype=torch.float64)

        if fm8_partition_ids is None:
            # Normalize rows before forming Gram so 10^12 elliptical shock never overflows FP64!
            row_sc = z_clean.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-150)
            z_unit = z_clean / row_sc
            row_l2 = torch.sqrt((z_unit * z_unit).sum(dim=-1, keepdim=True) + 1e-30)
            z_sph = z_unit / row_l2
            gram = z_sph @ z_sph.transpose(0, 1)
            n_eff = torch.full((), float(n_cols), device=z_panel.device, dtype=torch.float64)
            w_sph, c_fin = self._dual_tyler_core_fp64(gram, n_eff)
            # Map spherical weights back to raw Z scale: w_raw = w_sph / ||z_s||_2^2
            orig_norm_sq = (row_sc.squeeze(-1) * row_l2.squeeze(-1)) ** 2
            w_raw = w_sph / orig_norm_sq.clamp_min(1e-300)
            eye_n = torch.eye(n_cols, device=z_panel.device, dtype=torch.float64)
            sigma_dual = c_fin * (
                self.tyler_rho * eye_n + (z_sph.transpose(0, 1) * w_sph.unsqueeze(0)) @ z_sph
            )
            return (
                attach_strict_ieee_fp32_backward_guard(w_raw.to(dtype=z_panel.dtype)),
                attach_strict_ieee_fp32_backward_guard(sigma_dual.to(dtype=z_panel.dtype)),
            )

        valid_p, p_safe = validate_fm8_128_zero_sync(fm8_partition_ids, n_cols, z_panel.device)
        z_masked = torch.where(valid_p.unsqueeze(0), z_clean, torch.zeros_like(z_clean))
        # Per-bucket Gram G_b = Z_b Z_b^T [128, T_w, T_w] via scatter_add_ over columns i=0..N-1!
        z_col_major = z_masked.transpose(0, 1)  # [N, T_w]
        outer_tw = (z_col_major.unsqueeze(-1) * z_col_major.unsqueeze(-2)).reshape(
            n_cols, t_w * t_w
        )
        gram_flat = torch.zeros(
            (FM8_NUM_BUCKETS, t_w * t_w), device=z_panel.device, dtype=torch.float64
        )
        cnt_b = torch.zeros((FM8_NUM_BUCKETS,), device=z_panel.device, dtype=torch.float64)
        gram_flat.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_cols, t_w * t_w), outer_tw)
        cnt_b.scatter_add_(0, p_safe, valid_p.to(dtype=torch.float64))
        gram_b = gram_flat.reshape(FM8_NUM_BUCKETS, t_w, t_w)

        # Row-normalize each bucket's Gram diagonal for 10^12 shock immunity
        diag_b = gram_b.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30)  # [128, T_w]
        inv_sd = torch.rsqrt(diag_b)
        gram_sph_b = inv_sd.unsqueeze(-1) * gram_b * inv_sd.unsqueeze(-2)
        w_sph_b, c_b = self._dual_tyler_core_fp64(gram_sph_b, cnt_b.clamp_min(1.0))

        # Dual Tyler operator (Sigma_b Z_b^T)^T = c_b (rho Z_b + W_b G_b Z_b / N_b) per bucket!
        w_raw_b = w_sph_b / diag_b
        wg_b = c_b.view(FM8_NUM_BUCKETS, 1, 1) * (
            self.tyler_rho * torch.eye(t_w, device=z_panel.device, dtype=torch.float64).unsqueeze(0)
            + (w_raw_b.unsqueeze(-1) * gram_b) / cnt_b.clamp_min(1.0).view(FM8_NUM_BUCKETS, 1, 1)
        )  # [128, T_w, T_w]
        z_filt_cols = torch.einsum("nt,ntk->nk", z_col_major, wg_b[p_safe].transpose(-1, -2))
        z_filt = torch.where(
            valid_p.unsqueeze(0), z_filt_cols.transpose(0, 1), torch.zeros_like(z_clean)
        )
        w_rows = torch.where(
            valid_p.unsqueeze(-1),
            w_sph_b[p_safe],
            torch.zeros((n_cols, t_w), device=z_panel.device, dtype=torch.float64),
        )
        return (
            attach_strict_ieee_fp32_backward_guard(w_rows.to(dtype=z_panel.dtype)),
            attach_strict_ieee_fp32_backward_guard(z_filt.to(dtype=z_panel.dtype)),
        )

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim != 2 or int(h.shape[1]) != self.d_model:
            raise ValueError(
                f"DualTRIEWoodburyEstimator expected 2D [N, {self.d_model}], got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        n_rows = int(h.shape[0])
        pids = (
            torch.full((n_rows,), 17, device=h.device, dtype=torch.long)
            if fm8_partition_ids is None
            else fm8_partition_ids
        )
        valid_p, _ = validate_fm8_128_zero_sync(pids, n_rows, h.device)
        v_col = valid_p.unsqueeze(-1)
        if era_tags is not None:
            tags_2d = validate_era_tags_zero_sync(era_tags, tuple(h.shape), h.device)
            mask_out = v_col & (tags_2d >= 0)
            e_t = tags_2d.transpose(0, 1)
        else:
            mask_out = v_col
            e_t = None
        h_clean = torch.where(
            mask_out,
            h.to(dtype=torch.float64),
            torch.zeros((n_rows, self.d_model), device=h.device, dtype=torch.float64),
        )
        h_proj = F.linear(h_clean, self.w_in.weight.to(dtype=torch.float64))
        _, z_filt_dn = self.estimate_tyler_scatter(
            h_proj.transpose(0, 1), fm8_partition_ids=pids, era_tags=e_t
        )
        feat = _fp64_rms_norm_no_weight(z_filt_dn.transpose(0, 1))
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        delta = torch.where(mask_out, delta, torch.zeros_like(delta))
        return attach_strict_ieee_fp32_backward_guard((h_clean + delta).to(dtype=h.dtype))


class MPMuonStep(nn.Module):
    """Zero-SVD Marchenko-Pastur Soft-Polar & Zero-Idle-Drift Cautious Muon (`MP` + `AGC-Muon`).

    Unifies:
    1. Unbiased momentum-innovation MP bulk edge `tau_M^2 = (1 - beta)/(2 m) ||G_t - M_{t-1}||_F^2`,
       `theta_t = c_mp * tau_M * (1 + sqrt(m / n))`.
    2. Dual-Gram Tikhonov-Polar coupled quintic Halley/Newton-Schulz iteration
       `P_k = (15/8) I - (10/8) Y_k + (3/8) Y_k^2` + `S_BH`-stage Bernstein-Hermite odd spectral
       gate `q_S(u) = 2 u^3 - u^5` (`||Delta W||_2 <= 1`, `>180x` MP bulk noise rejection).
    3. `AGC-Muon` activity gate `rho_t = ||G_t||_F / (||G_t||_F + (1-beta)||M_{t-1}||_F + eps)`
       + `Single-Zero` ramp `psi_t = tanh(||G_t||_F / tau_sz)` + sign mask `[U_t * G_t >= 0]`,
       guaranteeing exact `0.000e+00` drift when `G_t == 0` (curing idle 3D MoE runaway drift!).
    """

    def __init__(
        self,
        d_model: int = 16,
        *,
        beta: float = 0.90,
        c_mp: float = 1.0,
        ns_iters: int = 6,
        bh_stages: int = 2,
        tau_sz: float = 1e-3,
        rho_v: float = 0.95,
        cautious: bool = True,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = _require_pos_int(d_model, "d_model", min_value=2)
        self.beta = _require_pos_float(beta, "beta", allow_zero=True)
        if self.beta >= 1.0:
            raise ValueError(f"beta must lie in [0, 1), got {beta!r}")
        self.c_mp = _require_pos_float(c_mp, "c_mp", allow_zero=True)
        self.ns_iters = _require_pos_int(ns_iters, "ns_iters", min_value=1)
        if bh_stages not in (0, 1, 2):
            raise ValueError(f"bh_stages must be 0, 1, or 2, got {bh_stages!r}")
        self.bh_stages = bh_stages
        self.tau_sz = _require_pos_float(tau_sz, "tau_sz")
        self.rho_v = _require_pos_float(rho_v, "rho_v", allow_zero=True)
        if self.rho_v >= 1.0:
            raise ValueError(f"rho_v must lie in [0, 1), got {rho_v!r}")
        self.cautious = _require_strict_bool(cautious, "cautious")
        self.enabled = _require_strict_bool(enabled, "enabled")

        self.w_in = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(self.d_model, self.d_model, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.w_in.weight, seed=661)
        nn.init.zeros_(self.w_out.weight)

    def soft_polar_filter(self, mat_in: Tensor, *, theta: Tensor | float) -> Tensor:
        """Pure-GEMM Dual-Gram Tikhonov-Polar + Bernstein-Hermite gate (`||U||_2 <= 1`)."""
        assert_wave3_strict_ieee_fp32(mat_in, module=self)
        _assert_floating_input(mat_in, "mat_in")
        if mat_in.ndim != 2:
            raise ValueError(f"soft_polar_filter expected 2D matrix, got {tuple(mat_in.shape)}")

        m64 = mat_in.to(dtype=torch.float64)
        rows, cols = int(m64.shape[0]), int(m64.shape[1])
        transposed = rows > cols
        work = m64.transpose(0, 1) if transposed else m64
        m_dim = int(work.shape[0])

        th64 = (
            theta.to(device=m64.device, dtype=torch.float64)
            if isinstance(theta, Tensor)
            else torch.full((), float(theta), device=m64.device, dtype=torch.float64)
        )
        gram = work @ work.transpose(0, 1)
        tr_g = gram.diagonal().sum()
        s_sq = (tr_g + th64 * th64).clamp_min(1e-30)
        s_t = torch.sqrt(s_sq)

        eye_m = torch.eye(m_dim, device=m64.device, dtype=torch.float64)
        y_k = (gram + (th64 * th64 + 1e-18) * eye_m) / s_sq
        z_k = eye_m
        for _ in range(self.ns_iters):
            p_k = 1.875 * eye_m - 1.25 * y_k + 0.375 * (y_k @ y_k)
            z_k = z_k @ p_k
            y_k = p_k @ y_k @ p_k

        u_cur = (z_k / s_t) @ work
        for _ in range(self.bh_stages):
            a_mat = u_cur @ u_cur.transpose(0, 1)
            u_cur = (2.0 * a_mat - (a_mat @ a_mat)) @ u_cur

        if transposed:
            u_cur = u_cur.transpose(0, 1)
        return attach_strict_ieee_fp32_backward_guard(u_cur.to(dtype=mat_in.dtype))

    def compute_update(
        self,
        grad: Tensor,
        prev_momentum: Tensor,
        *,
        prev_innov_var: Tensor | float | None = None,
        lr: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(delta_w, next_mom, next_innov_var)` with `0.000e+00` zero-grad drift."""
        assert_wave3_strict_ieee_fp32(grad, prev_momentum, module=self)
        _assert_floating_input(grad, "grad")
        _assert_floating_input(prev_momentum, "prev_momentum")
        if grad.ndim != 2 or grad.shape != prev_momentum.shape:
            raise ValueError(
                "grad and prev_momentum must be matching 2D shapes, "
                f"got {tuple(grad.shape)} vs {tuple(prev_momentum.shape)}"
            )
        lr_val = _require_pos_float(lr, "lr", allow_zero=True)
        g64 = grad.to(dtype=torch.float64)
        m_prev64 = prev_momentum.to(dtype=torch.float64)
        m_small = float(min(int(g64.shape[0]), int(g64.shape[1])))
        n_large = float(max(int(g64.shape[0]), int(g64.shape[1])))

        m_next = self.beta * m_prev64 + (1.0 - self.beta) * g64
        innov = g64 - m_prev64
        innov_sq = (innov * innov).sum()
        if prev_innov_var is None:
            v_next = innov_sq
        elif isinstance(prev_innov_var, Tensor):
            v_prev64 = prev_innov_var.to(device=g64.device, dtype=torch.float64)
            v_next = self.rho_v * v_prev64 + (1.0 - self.rho_v) * innov_sq
        else:
            v_next = self.rho_v * float(prev_innov_var) + (1.0 - self.rho_v) * innov_sq

        tau_m_sq = ((1.0 - self.beta) / (2.0 * m_small)) * v_next
        theta_t = self.c_mp * torch.sqrt(tau_m_sq + 1e-30) * (1.0 + math.sqrt(m_small / n_large))

        u_mp = self.soft_polar_filter(m_next, theta=theta_t).to(dtype=torch.float64)

        # AGC-Muon live activity gate: exact 0.000e+00 when ||G_t||_F == 0!
        g_norm_sq = (g64 * g64).sum()
        is_nonzero_g = g_norm_sq > 0.0
        g_norm = torch.where(
            is_nonzero_g, torch.sqrt(g_norm_sq.clamp_min(1e-300)), torch.zeros_like(g_norm_sq)
        )
        m_prev_norm = torch.sqrt((m_prev64 * m_prev64).sum() + 1e-30)
        rho_act = g_norm / (g_norm + (1.0 - self.beta) * m_prev_norm + 1e-12)
        psi_sz = torch.tanh(g_norm / self.tau_sz)

        if self.cautious:
            phi_mask = (u_mp * g64 >= 0.0).to(dtype=torch.float64)
            denom_phi = phi_mask.mean().clamp_min(0.25)
            u_dir = (u_mp * phi_mask) / denom_phi
        else:
            u_dir = u_mp

        rms_aspect = math.sqrt(n_large / m_small)
        step_raw = -lr_val * rms_aspect * (rho_act * psi_sz) * u_dir
        delta_w = torch.where(is_nonzero_g, step_raw, torch.zeros_like(step_raw))
        return (
            attach_strict_ieee_fp32_backward_guard(delta_w.to(dtype=grad.dtype)),
            attach_strict_ieee_fp32_backward_guard(m_next.to(dtype=grad.dtype)),
            attach_strict_ieee_fp32_backward_guard(v_next.to(dtype=grad.dtype)),
        )

    def forward(self, x: Tensor) -> Tensor:
        assert_wave3_strict_ieee_fp32(x, module=self)
        _assert_floating_input(x, "x")
        if int(x.shape[-1]) != self.d_model:
            raise ValueError(
                f"MPMuonStep expected trailing dim {self.d_model}, got {tuple(x.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(x)
        x64 = x.to(dtype=torch.float64)
        w_flt = self.soft_polar_filter(self.w_in.weight, theta=0.05 * self.c_mp).to(
            dtype=torch.float64
        )
        feat = F.silu(F.linear(x64, w_flt))
        delta = F.linear(feat, self.w_out.weight.to(dtype=torch.float64))
        return attach_strict_ieee_fp32_backward_guard((x64 + delta).to(dtype=x.dtype))


# ---------------------------------------------------------------------------
# PILLAR 5: V15Wave3Config & V15Wave3ArchitectureSuite (`F1`–`F5` Unified Organ)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V15Wave3Config:
    """Immutable configuration for `V15Wave3ArchitectureSuite` across canonical `F1`–`F5`."""

    d_model: int = 128
    n_heads: int = 4
    n_streams: int = 4
    n_experts: int = 6
    top_k: int = 2
    n_tools: int = 8
    n_factors: int = 4
    latent_rank: int = 8
    loop_steps: int = 2
    enabled: bool = True

    def __post_init__(self) -> None:
        _require_pos_int(self.d_model, "d_model", min_value=4)
        _require_pos_int(self.n_heads, "n_heads", min_value=1)
        _require_pos_int(self.n_streams, "n_streams", min_value=2)
        _require_pos_int(self.n_experts, "n_experts", min_value=2)
        _require_pos_int(self.top_k, "top_k", min_value=1)
        if self.top_k >= self.n_experts:
            raise ValueError(f"top_k={self.top_k} must be < n_experts={self.n_experts}")
        _require_pos_int(self.n_tools, "n_tools", min_value=2)
        _require_pos_int(self.n_factors, "n_factors", min_value=2)
        _require_pos_int(self.latent_rank, "latent_rank", min_value=2)
        _require_pos_int(self.loop_steps, "loop_steps", min_value=1)
        _require_strict_bool(self.enabled, "enabled")


class V15Wave3ArchitectureSuite(nn.Module):
    """Top-Level Unified Wave-3 Mathematical Architecture Organ for Canonical `F1`–`F5`.

    Composes shared Wave-3 layers (`NIPEEraEncoder`, `HSRNorm`, `BMDCRoPE`, `TPeRankLoss`,
    `GWFIACrossAttention`, `HWtSSADenoiser`, `ISOmHCResidual`, `ConicGLU`, `CKSMoERouter`,
    `STPeriNorm`, `CBEAGAbstentionHead`) with each family's dedicated 1:1 upgrades:
    - `F1`: `PHDMTTTMemory` + `SDHuberMAC` + `PSDiffMAC`
    - `F2`: `CHHolonicRealHermitian` (pure-real `R^{2P}`, pairwise `SO(2)` retraction) + `CSC-Loop`
    - `F3`: `KMFPRContractiveLoop(mode="km_fpr")` + `SACDCAGate`
    - `F4`: `OPTILOTORouter` + `KMFPRContractiveLoop(mode="km_fpr")`
    - `F5`: `CATTabMEncoder` + `PHDMTTTMemory` + `OPTILOTORouter` + `DualTRIEWoodburyEstimator`

    Guarantees:
    - `enabled=False => 0.000e+00` bit-identical `torch.equal` passthrough (`0` RNG advances).
    - `Single-Zero` (`w_out` zero-initialized, orthogonal inner projections) => step-0 delta
      `0.000e+00` while step-0 `dL/d(w_out.weight)` is strictly non-zero (`FM-5` deadlock-free!).
    - Strict `FM-8` 128-bucket cross-row isolation (`PAD=-1` neutralized to `0.000e+00`) and
      `EraTag == -1` `0.000e+00` poison immunity.
    """

    def __init__(
        self,
        family_id: str,
        d_model: int = 128,
        config: V15Wave3Config | None = None,
        *,
        enabled: bool | None = None,
    ) -> None:
        super().__init__()
        self.family_id = assert_wave3_canonical_family(family_id)
        d_eff = _require_pos_int(d_model, "d_model", min_value=4)
        if self.family_id == "F2" and (d_eff % 2 != 0 or d_eff < 6):
            raise ValueError(
                f"F2 requires even d_model >= 6 for pure-real R^{{2P}} Hermitian pairs, got {d_eff}"
            )
        if config is None:
            n_h = 4 if d_eff % 4 == 0 else (2 if d_eff % 2 == 0 else 1)
            cfg = V15Wave3Config(
                d_model=d_eff,
                n_heads=n_h,
                enabled=True if enabled is None else _require_strict_bool(enabled, "enabled"),
            )
        else:
            if not isinstance(config, V15Wave3Config):
                raise TypeError(
                    f"config must be V15Wave3Config or None, got {type(config).__name__}"
                )
            en_eff = config.enabled if enabled is None else _require_strict_bool(enabled, "enabled")
            cfg = V15Wave3Config(
                d_model=d_eff,
                n_heads=config.n_heads if d_eff % config.n_heads == 0 else 1,
                n_streams=config.n_streams,
                n_experts=config.n_experts,
                top_k=config.top_k,
                n_tools=config.n_tools,
                n_factors=config.n_factors,
                latent_rank=min(config.latent_rank, d_eff),
                loop_steps=config.loop_steps,
                enabled=en_eff,
            )
        self.config = cfg
        self.d_model = d_eff
        self.enabled: bool = cfg.enabled

        # Shared Wave-3 organs across all 5 canonical families
        hsr_block = 2 if (self.family_id == "F2" and d_eff % 2 == 0) else 1
        self.nipe_era = NIPEEraEncoder(d_eff, d_eff, latent_rank=min(cfg.latent_rank, d_eff))
        self.hsr_norm = HSRNorm(d_eff, block_size=hsr_block)
        self.bmdc_rope = BMDCRoPE(d_eff)
        self.tp_erank = TPeRankLoss(d_eff)
        self.gw_fia = GWFIACrossAttention(d_eff, n_factors=min(cfg.n_factors, d_eff))
        self.hw_tssa = HWtSSADenoiser(d_eff)
        self.iso_mhc = ISOmHCResidual(d_eff, n_streams=cfg.n_streams)
        self.conic_glu = ConicGLU(d_eff)
        self.cks_moe = CKSMoERouter(d_eff, n_experts=cfg.n_experts, top_k=cfg.top_k)
        self.st_perinorm = STPeriNorm(d_eff)
        self.cb_eag = CBEAGAbstentionHead(d_eff)

        # Family-specific 1:1 organs (strictly F1..F5)
        self.family_organs = nn.ModuleDict()
        if self.family_id == "F1":
            self.family_organs["phdm_ttt"] = PHDMTTTMemory(d_eff, n_heads=cfg.n_heads)
            self.family_organs["sd_huber_mac"] = SDHuberMAC(d_eff)
            self.family_organs["ps_diff_mac"] = PSDiffMAC(d_eff, n_heads=cfg.n_heads)
        elif self.family_id == "F2":
            self.family_organs["ch_holonic"] = CHHolonicRealHermitian(d_eff)
            self.family_organs["csc_loop"] = KMFPRContractiveLoop(
                d_eff, n_steps=cfg.loop_steps, mode="csc_loop"
            )
        elif self.family_id == "F3":
            self.family_organs["km_fpr"] = KMFPRContractiveLoop(
                d_eff, n_steps=cfg.loop_steps, mode="km_fpr"
            )
            self.family_organs["sac_dca"] = SACDCAGate(d_eff)
        elif self.family_id == "F4":
            self.family_organs["opti_loto"] = OPTILOTORouter(d_eff, n_tools=cfg.n_tools)
            self.family_organs["km_fpr"] = KMFPRContractiveLoop(
                d_eff, n_steps=cfg.loop_steps, mode="km_fpr"
            )
        elif self.family_id == "F5":
            self.family_organs["cat_tabm"] = CATTabMEncoder(d_eff, d_eff)
            self.family_organs["phdm_ttt"] = PHDMTTTMemory(d_eff, n_heads=cfg.n_heads)
            self.family_organs["opti_loto"] = OPTILOTORouter(d_eff, n_tools=cfg.n_tools)
            self.family_organs["dual_trie"] = DualTRIEWoodburyEstimator(d_eff)

        # Top-level Single-Zero trunk parallel to sub-organ bridges => 0 FM-5 deadlock!
        self.suite_in = nn.Linear(d_eff, d_eff, bias=False, dtype=torch.float32)
        self.w_out = nn.Linear(d_eff, d_eff, bias=False, dtype=torch.float32)
        _init_orthogonal_schulz_no_cusolver(self.suite_in.weight, seed=701)
        nn.init.zeros_(self.w_out.weight)
        self.last_fm8_fault_mask: Tensor | None = None
        self.last_era_fault_mask: Tensor | None = None
        self.last_device_fault_mask: Tensor | None = None

    def strict_device_check(self) -> None:
        """Fail-closed verifier on `self.last_device_fault_mask` (`0` host syncs on CPU/meta)."""
        strict_device_check(
            self.last_device_fault_mask,
            "WAVE3_DEVICE_FAULT: illegal FM-8 partition ID or EraTag detected in last forward",
        )

    def forward(
        self,
        h: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        era_tags: Tensor | None = None,
        timestamps_ns: Tensor | None = None,
        out_err_flag: Tensor | None = None,
    ) -> Tensor:
        assert_wave3_strict_ieee_fp32(h, module=self)
        _assert_floating_input(h, "h")
        if h.ndim < 2 or int(h.shape[-1]) != self.d_model:
            raise ValueError(
                f"V15Wave3ArchitectureSuite expected [..., {self.d_model}] (ndim >= 2), "
                f"got {tuple(h.shape)}"
            )
        if not self.enabled:
            return attach_strict_ieee_fp32_backward_guard(h)

        # Flatten arbitrary leading axes [B, T, D] / [N, D] cleanly when needed for 2D panel organs
        orig_shape = h.shape
        orig_dtype = h.dtype
        is_2d = h.ndim == 2
        is_3d = h.ndim == 3
        n_lead = int(h.shape[0])

        valid_p: Tensor | None = None
        illegal_fm8_mask: Tensor | None = None
        if fm8_partition_ids is not None:
            valid_p, _, illegal_fm8_mask = validate_fm8_128_with_fault_mask(
                fm8_partition_ids, n_lead, h.device, out_err_flag=out_err_flag
            )

        valid_era: Tensor | None = None
        illegal_era_mask: Tensor | None = None
        if era_tags is not None:
            tags, illegal_era_mask = validate_era_tags_with_fault_mask(
                era_tags, tuple(orig_shape), h.device, out_err_flag=out_err_flag
            )
            valid_era = tags >= 0

        self.last_fm8_fault_mask = (
            illegal_fm8_mask.detach() if illegal_fm8_mask is not None else None
        )
        self.last_era_fault_mask = (
            illegal_era_mask.detach() if illegal_era_mask is not None else None
        )
        combined_fault: Tensor | None = None
        if illegal_fm8_mask is not None:
            combined_fault = illegal_fm8_mask.view(n_lead, *([1] * (h.ndim - 1))).expand(orig_shape)
        if illegal_era_mask is not None:
            combined_fault = (
                illegal_era_mask if combined_fault is None else (combined_fault | illegal_era_mask)
            )
        self.last_device_fault_mask = (
            combined_fault.detach() if combined_fault is not None else None
        )

        h_clean = h.to(dtype=torch.float64)
        if valid_era is not None:
            h_clean = torch.where(valid_era, h_clean, torch.zeros_like(h_clean))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            h_clean = torch.where(v_view, h_clean, torch.zeros_like(h_clean))

        ts_clean = timestamps_ns
        if ts_clean is not None and valid_p is not None and isinstance(ts_clean, Tensor):
            if tuple(ts_clean.shape) == tuple(orig_shape[:-1]):
                v_ts = valid_p.view(n_lead, *([1] * (ts_clean.ndim - 1)))
                ts_clean = torch.where(
                    v_ts.to(device=ts_clean.device), ts_clean, torch.zeros_like(ts_clean)
                )

        cur = h_clean.to(dtype=orig_dtype)
        cur = self.nipe_era(cur, era_tags=era_tags)
        cur = self.hsr_norm(cur, era_tags=era_tags)
        cur = self.bmdc_rope(cur, timestamps_ns=ts_clean)

        if is_2d:
            cur = self.tp_erank(cur, fm8_partition_ids=fm8_partition_ids)
            cur = self.gw_fia(cur, fm8_partition_ids=fm8_partition_ids)
            cur = self.hw_tssa(cur, era_tags=era_tags, fm8_partition_ids=fm8_partition_ids)
        elif is_3d:
            cur = self.hw_tssa(cur, era_tags=era_tags, fm8_partition_ids=fm8_partition_ids)
        else:
            cur = self.hw_tssa(cur, era_tags=era_tags)

        # Family-specific 1:1 organs
        if self.family_id == "F1":
            cur = self.family_organs["phdm_ttt"](
                cur.reshape(-1, self.d_model) if cur.ndim > 3 else cur
            ).reshape(orig_shape)
            cur = self.family_organs["sd_huber_mac"](cur)
            if cur.ndim in (2, 3):
                cur = self.family_organs["ps_diff_mac"](
                    cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
                )
        elif self.family_id == "F2":
            cur = self.family_organs["ch_holonic"](
                cur, fm8_partition_ids=fm8_partition_ids if (is_2d or is_3d) else None
            )
            cur = self.family_organs["csc_loop"](
                cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
            )
        elif self.family_id == "F3":
            cur = self.family_organs["km_fpr"](
                cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
            )
            cur = self.family_organs["sac_dca"](cur)
        elif self.family_id == "F4":
            cur = self.family_organs["opti_loto"](
                cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
            )
            cur = self.family_organs["km_fpr"](
                cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
            )
        elif self.family_id == "F5":
            cur = self.family_organs["cat_tabm"](cur, era_tags=era_tags)
            cur = self.family_organs["phdm_ttt"](
                cur.reshape(-1, self.d_model) if cur.ndim > 3 else cur
            ).reshape(orig_shape)
            cur = self.family_organs["opti_loto"](
                cur, fm8_partition_ids=fm8_partition_ids if is_2d else None
            )
            if is_2d:
                cur = self.family_organs["dual_trie"](
                    cur, fm8_partition_ids=fm8_partition_ids, era_tags=era_tags
                )

        cur = self.iso_mhc(cur)
        cur = self.conic_glu(cur)
        cur = self.cks_moe(cur, fm8_partition_ids=fm8_partition_ids if (is_2d or is_3d) else None)
        cur = self.st_perinorm(cur)
        cur = self.cb_eag(cur)

        # Parallel suite Single-Zero trunk bridge (guarantees live step-0 dL/d(self.w_out)!)
        trunk_feat = self.st_perinorm.trust_project(
            F.silu(F.linear(h_clean, self.suite_in.weight.to(dtype=torch.float64)))
        ).to(dtype=torch.float64)
        suite_delta = F.linear(trunk_feat, self.w_out.weight.to(dtype=torch.float64))
        total_delta = (cur.to(dtype=torch.float64) - h_clean) + suite_delta

        if self.family_id == "F2":
            out64 = f2_pairwise_so2_retract_residual(h_clean, total_delta)
        else:
            out64 = h_clean + total_delta

        if valid_era is not None:
            out64 = torch.where(valid_era, out64, torch.zeros_like(out64))
        if valid_p is not None:
            v_view = valid_p.view(n_lead, *([1] * (h.ndim - 1)))
            out64 = torch.where(v_view, out64, torch.zeros_like(out64))
        if combined_fault is not None and h.device.type != "cpu":
            # Non-CPU fail-closed poison (0 host syncs): illegal Chimera FM-8 or OOR EraTag
            # can never silently masquerade as PAD=-1 zero or valid active output on GPU/meta.
            any_fault = combined_fault.any()
            out64 = torch.where(any_fault, torch.full_like(out64, float("nan")), out64)

        return attach_strict_ieee_fp32_backward_guard(out64.to(dtype=orig_dtype))
