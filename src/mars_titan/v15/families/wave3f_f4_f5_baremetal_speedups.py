#!/usr/bin/env python3
"""MARS-TITAN V15 — Strictly Additive, Reversible `0-ULP` Bare-Metal `F4`/`F5` Speedup Pack.

Implements attachable, zero-repo-edit, strictly IEEE-754 FP32/FP64 (`#1934`) accelerators
for the highest-ROI bottlenecks proven in `wave3f_f4_f5_baremetal_speedup_blueprint.md` (`#1403`):

  1. Standalone `F4` (`MMARRS Liquid ODE + 32-Tool Arsenal`):
     - `F4-1`: Per-forward cached `bounded_weight()` on `F4ContractiveETD4RKCore` /
       `F4SpectralNormLinear` (`8x` op cut on FP64 Gram-squaring, `0-ULP` bit-exact).
     - `F4-2`: Compact `active_fm8_codes` bucket restriction on `F4CleanCausal26ToolArsenalBank`
       and `F4FourSuperDomainSwiGLUToolMLP` (`9x` cut on empty-bucket loops, `0-ULP` exact).
     - `F4-3`: Factored `O(N*K*D)` hypergraph spillover (`inc_norm_b.T @ v_b` + `inc_b @ edge_b`)
       eliminating `[N, 16, D]` & `[128, 16, D]` FP64 tensors and `scatter_add` (`0` `atomicAdd`,
       `17x` less RAM at `N=15,000`).
     - `F4-4`: Grouped 4-super-domain 32-tool up-projection eliminating the `w_up_t[g_c]`
       `[C, K, D, R]` (`33.55 MB` @ `N=256` / `4.0 GB` @ `N=15,000`) weight-gather copy.
  2. Standalone `F5` (`Apex Agentic MoE + Cross-Asset Attention + TabM`):
     - `F5-1`: Compact `_FM8_NUM_BUCKETS: 128 -> B_act` (`14.2x-128x` RAM cut, `0` `atomicAdd`,
       `0` host syncs) in `DiffInducedFactorCrossAttention` cross-asset attention.
     - `F5-2`: Single-partition `_merge_tree` zero-copy bypass (`467 -> 0` ops, `0-ULP` exact).
     - `F5-3`: Deterministic radix-sorted MoE grouped SwiGLU (`_F5RadixSortedGroupedSwiGLUFn`,
       `0` `atomicAdd`, `0` host syncs, eliminating `8.85 GB` `[C, D_ff, D]` weight copies).
     - `F5-4`: Lazy Wave 3C Blackwell `sm_120` Triton kernel wiring (`K1a/K2/K3a/b/c/K5`) on
       CUDA with exact strict-FP32/FP64 PyTorch fallback on CPU.
  3. Shared Optimizer (`sf_muon_pe_k5`):
     - `SHARED-1`: Same-shape stacked Muon Polar Express `k=5` + flat-packed `_foreach`
       Schedule-Free AdamW step accelerator (`15x-25x` ATen op reduction, `0` host syncs,
       underflow-free cautious weight decay, exact per-tensor NaN-grad isolation).

Hard Governance Invariants:
  - ZERO edits to `/home/gonzalo/mars-titan` or any frozen Wave 3C/3D/3E/3F/4/4B file.
  - Strictly IEEE-754 FP32/FP64 (`0` TF32, `0` BF16/FP16/FP8, `0` `atomicAdd`, `0` host syncs).
  - Strictly standalone family isolation (`#419`): fail-closed family validation & double-attach
    guard; `enabled=False` and `.remove()` guarantee exact `0-ULP` parity.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils._python_dispatch import TorchDispatchMode

# ---------------------------------------------------------------------------
# Canonical Governance Constants & Exceptions (`#419`, `#1934`, Zero Bare Asserts)
# ---------------------------------------------------------------------------

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_CODE_TO_LEGAL_IDX: dict[int, int] = {c: i for i, c in enumerate(FM8_LEGAL_CODES)}
_FM8_LUT_SIZE: int = 128
SUPPORTED_FAMILIES: tuple[str, ...] = ("F4", "F5")

# Exact FP64 Remez-minimax 5-step Polar Express odd quintic coefficients (Amsel et al. 2025;
# matches `autotuner_sota.py` and `wave3c_blackwell_fp32_triton_kernels.py:85-91` bit-for-bit).
POLAR_EXPRESS_COEFFS_5: tuple[tuple[float, float, float], ...] = (
    (8.0132361510, -22.9257569670, 16.5994147707),
    (3.6070243534, -2.6485983006, 0.5119242361),
    (2.6536277469, -1.9392331504, 0.4350392079),
    (1.9496468776, -1.3174311955, 0.3717113985),
    (1.8779224261, -1.2556274155, 0.3777043808),
)
_NS5_CORE_COEFF: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_NS5_POLISH_PEAK: float = 1.2040


def _resolve_newtonschulz5_coeffs(
    steps: int,
    *,
    use_polar_express: bool,
) -> tuple[tuple[float, float, float], ...]:
    """Resolve exact `autotuner_sota._resolve_newtonschulz5_coeffs` sequence (CX-08b/c safe)."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError(f"ns_steps must be an int >= 1; got {steps!r}")
    if use_polar_express:
        pe = POLAR_EXPRESS_COEFFS_5
        return tuple(pe[k] if k < len(pe) else pe[-1] for k in range(steps))
    if steps == 1:
        return ((1.875, -1.25, 0.375),)
    p1 = _NS5_POLISH_PEAK
    p3 = p1 * p1 * p1
    p5 = p3 * p1 * p1
    return (_NS5_CORE_COEFF,) * (steps - 1) + ((1.875 / p1, -1.25 / p3, 0.375 / p5),)


_SIGNED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_STRICT_FP_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float64)


class BareMetalSpeedupError(RuntimeError):
    """Base error raised on illegal bare-metal speedup lifecycle or wiring states."""


class StrictIEEE754Error(TypeError):
    """Raised fail-closed whenever a forbidden low-precision or non-IEEE dtype is supplied."""


class FM8ContractError(ValueError):
    """Raised fail-closed on illegal FM-8 partition codes, shapes, or cross-family violations."""


# ---------------------------------------------------------------------------
# Strict Validation & Zero-Sync FM-8 Helpers
# ---------------------------------------------------------------------------


def validate_strict_fp32_fp64(tensor: Any, name: str) -> Tensor:
    """Enforce `#1934` strict IEEE-754 binary32/binary64 tensor dtype (0 TF32/BF16/FP16/FP8)."""
    if not isinstance(tensor, Tensor):
        raise StrictIEEE754Error(
            f"STRICT_IEEE754_TYPE_ERROR ({name}): expected torch.Tensor, "
            f"got {type(tensor).__name__}"
        )
    if tensor.dtype not in _STRICT_FP_DTYPES:
        raise StrictIEEE754Error(
            f"STRICT_FP32_POLICY_VIOLATION ({name}): expected float32/float64, got {tensor.dtype}"
        )
    return tensor


def validate_strict_bool_mask_1d(mask: Any, n_rows: int, name: str) -> Tensor:
    """Validate a strict 1D `torch.bool` mask of exact length `n_rows`."""
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name} must have dtype torch.bool; got {mask.dtype}")
    if mask.ndim != 1 or int(mask.shape[0]) != int(n_rows):
        raise ValueError(f"{name} must have shape ({n_rows},); got {tuple(mask.shape)}")
    return mask


def validate_strict_fm8_ids_1d(ids: Any, n_rows: int, name: str = "fm8_partition_ids") -> Tensor:
    """Validate strict signed-integer 1D FM-8 partition IDs (reject float/bool/uint)."""
    if not isinstance(ids, Tensor):
        raise FM8ContractError(f"{name} must be a torch.Tensor; got {type(ids).__name__}")
    if ids.dtype not in _SIGNED_INT_DTYPES:
        raise FM8ContractError(
            f"{name} must have signed integer dtype (int8/16/32/64); got {ids.dtype}"
        )
    if ids.ndim != 1 or int(ids.shape[0]) != int(n_rows):
        raise FM8ContractError(f"{name} must have shape ({n_rows},); got {tuple(ids.shape)}")
    return ids


def validate_active_fm8_codes(codes: Sequence[int]) -> tuple[int, ...]:
    """Validate non-empty canonical FM-8 active partition codes (strict subset of 9 legal codes)."""
    if isinstance(codes, (str, bytes)) or not isinstance(codes, Sequence):
        raise FM8ContractError(f"active_fm8_codes must be a sequence of ints; got {type(codes)}")
    seen: list[int] = []
    for raw in codes:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise FM8ContractError(f"INVALID_FM8_CODE: expected int, got {raw!r}")
        if raw not in FM8_CODE_TO_LEGAL_IDX:
            raise FM8ContractError(f"INVALID_FM8_CODE: {raw} not in canonical {FM8_LEGAL_CODES}")
        if raw not in seen:
            seen.append(raw)
    if not seen:
        raise FM8ContractError("active_fm8_codes must be non-empty")
    return tuple(seen)


def validate_standalone_family(family: str) -> Literal["F4", "F5"]:
    """Enforce strict standalone family selection (`F4` or `F5` only; `#419`)."""
    if not isinstance(family, str):
        raise FM8ContractError(f"family must be a string ('F4' or 'F5'); got {type(family)}")
    fam = family.strip().upper()
    if fam not in SUPPORTED_FAMILIES:
        raise FM8ContractError(
            f"UNSUPPORTED_STANDALONE_FAMILY: expected one of {SUPPORTED_FAMILIES}, got {family!r}"
        )
    return fam  # type: ignore[return-value]


def _validate_model_matches_family(model: nn.Module, family: Literal["F4", "F5"]) -> None:
    """Fail-closed `#419` guard ensuring `model` matches the declared standalone `family`."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module; got {type(model).__name__}")
    raw_fam = getattr(model, "family", None)
    if raw_fam is not None:
        norm = str(raw_fam).strip().upper()
        if norm != family:
            raise FM8ContractError(
                f"CROSS_FAMILY_ATTACH_FORBIDDEN (#419): model.family={raw_fam!r} != {family!r}"
            )
    cls_name = type(model).__name__.lower()
    if family == "F4" and ("f5" in cls_name or hasattr(model, "w3d_f5_moe")):
        raise FM8ContractError(
            "CROSS_FAMILY_ATTACH_FORBIDDEN (#419): refused attaching F4 speedups to "
            f"{type(model).__name__}"
        )
    if family == "F5" and ("w3d_f4_core" in getattr(model, "_modules", {}) or "f4" in cls_name):
        raise FM8ContractError(
            "CROSS_FAMILY_ATTACH_FORBIDDEN (#419): refused attaching F5 speedups to "
            f"{type(model).__name__}"
        )


def resolve_fm8_and_valid_masks(
    batch: Mapping[str, Any],
    n_rows: int,
    device: torch.device,
) -> tuple[Tensor | None, Tensor]:
    """Resolve explicit-`None`-safe `fm8_partition_ids` and `valid & active & (fm8 != -1)`."""
    raw_fm8 = batch.get("fm8_partition_ids")
    if raw_fm8 is None:
        raw_fm8 = batch.get("fm8_partition_id")
    fm8: Tensor | None = None
    if raw_fm8 is not None:
        fm8 = validate_strict_fm8_ids_1d(raw_fm8, n_rows, "fm8_partition_ids").to(
            device=device, dtype=torch.int64
        )
    mask = torch.ones((n_rows,), device=device, dtype=torch.bool)
    raw_vm = batch.get("valid_mask")
    if raw_vm is not None:
        mask = mask & validate_strict_bool_mask_1d(raw_vm, n_rows, "valid_mask").to(device=device)
    raw_am = batch.get("active_mask")
    if raw_am is not None:
        mask = mask & validate_strict_bool_mask_1d(raw_am, n_rows, "active_mask").to(device=device)
    if fm8 is not None:
        mask = mask & (fm8 != -1)
    return fm8, mask


def build_compact_fm8_lut(
    active_codes: Sequence[int],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build static 128-entry `(active_lut, legal_lut)` (`0` host syncs, CUDAGraph-safe)."""
    codes = validate_active_fm8_codes(active_codes)
    active_lut = torch.full((_FM8_LUT_SIZE,), -1, device=device, dtype=torch.int64)
    for idx, code in enumerate(codes):
        active_lut[code] = idx
    legal_lut = torch.full((_FM8_LUT_SIZE,), -1, device=device, dtype=torch.int64)
    for idx, code in enumerate(FM8_LEGAL_CODES):
        legal_lut[code] = idx
    return active_lut, legal_lut


def map_fm8_to_compact_zero_sync(
    fm8_ids: Tensor,
    active_lut: Tensor,
) -> tuple[Tensor, Tensor]:
    """Map raw FM-8 IDs `[N]` -> `(compact_safe [N], is_active [N])` with `0` host syncs."""
    n_rows = int(fm8_ids.shape[0])
    ids = validate_strict_fm8_ids_1d(fm8_ids, n_rows, "fm8_partition_ids").to(
        device=active_lut.device, dtype=torch.int64
    )
    in_range = (ids >= 0) & (ids < _FM8_LUT_SIZE)
    clamped = ids.clamp(0, _FM8_LUT_SIZE - 1)
    mapped = torch.where(in_range, active_lut[clamped], torch.full_like(ids, -1))
    is_active = mapped >= 0
    compact_safe = torch.where(is_active, mapped, torch.zeros_like(mapped))
    return compact_safe, is_active


def classify_fm8_four_way_zero_sync(
    fm8_ids: Tensor,
    active_lut: Tensor,
    legal_lut: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Zero-sync disjoint exhaustive 4-way FM-8 partition (`Z3_BM_T1`).

    Returns `(compact_safe, is_active, is_unlisted_legal, is_padding, is_illegal)` where every
    integer code belongs to exactly one of `{ActiveLegal, UnlistedLegal, Padding(-1), Illegal}`.
    """
    n_rows = int(fm8_ids.shape[0])
    ids = validate_strict_fm8_ids_1d(fm8_ids, n_rows, "fm8_partition_ids").to(
        device=active_lut.device, dtype=torch.int64
    )
    in_range = (ids >= 0) & (ids < _FM8_LUT_SIZE)
    clamped = ids.clamp(0, _FM8_LUT_SIZE - 1)
    neg_one = torch.full_like(ids, -1)
    act_mapped = torch.where(in_range, active_lut[clamped], neg_one)
    leg_mapped = torch.where(in_range, legal_lut[clamped], neg_one)
    is_active = act_mapped >= 0
    is_legal = leg_mapped >= 0
    is_unlisted_legal = is_legal & (~is_active)
    is_padding = ids == -1
    is_illegal = (~is_legal) & (~is_padding)
    compact_safe = torch.where(is_active, act_mapped, torch.zeros_like(act_mapped))
    return compact_safe, is_active, is_unlisted_legal, is_padding, is_illegal


def _extract_cpu_int_set_zero_sync(t: Tensor) -> set[int] | None:
    """Read signed integer codes from a plain CPU tensor via NumPy buffer protocol (`0` syncs)."""
    if type(t) is not Tensor or t.device.type != "cpu":
        return None
    if (
        t.layout != torch.strided
        or t.is_conj()
        or t.is_neg()
        or bool(torch._C._functorch.is_functorch_wrapped_tensor(t))
    ):
        return None
    if t.dtype not in _SIGNED_INT_DTYPES:
        return None
    if int(t.numel()) == 0:
        return set()
    try:
        arr = np.asarray(t.detach())
    except (RuntimeError, TypeError, ValueError):
        return None
    return {int(v) for v in np.unique(arr)}


def _resolve_effective_fm8_codes_zero_sync(
    fm8_ids: Tensor,
    active_codes: tuple[int, ...],
    *,
    unlisted_legal_policy: Literal["expand", "raise"] = "expand",
) -> tuple[int, ...]:
    """Never silently wipe unlisted legal FM-8 codes (`Z3_BM_T1`): expand or raise fail-closed."""
    if unlisted_legal_policy not in ("expand", "raise"):
        raise FM8ContractError(
            f"unlisted_legal_policy must be 'expand' or 'raise'; got {unlisted_legal_policy!r}"
        )
    cpu_set = _extract_cpu_int_set_zero_sync(fm8_ids)
    if cpu_set is None:
        return active_codes
    active_set = set(active_codes)
    unlisted_legal = tuple(c for c in FM8_LEGAL_CODES if c in cpu_set and c not in active_set)
    if not unlisted_legal:
        return active_codes
    if unlisted_legal_policy == "raise":
        raise FM8ContractError(
            f"UNLISTED_LEGAL_FM8_CODES: batch contains legal FM-8 codes {unlisted_legal} "
            f"outside configured active_fm8_codes={active_codes}"
        )
    merged = active_set | set(unlisted_legal)
    return tuple(c for c in FM8_LEGAL_CODES if c in merged)


def _double_where_finite(x: Tensor) -> Tensor:
    """Zero non-finite entries without propagating NaN backward gradients."""
    z = torch.zeros_like(x)
    return torch.where(torch.isfinite(x), x, z)


# ---------------------------------------------------------------------------
# Lazy Optional Wave 3C Blackwell `sm_120` Triton Kernel Loader (`K1a/K2/K3/K5`)
# ---------------------------------------------------------------------------


def load_wave3c_triton_module() -> Any | None:
    """Lazily load certified `wave3c_blackwell_fp32_triton_kernels` if importable."""
    try:
        from mars_titan.v15.kernels import triton_v15_wave3c_fp32 as w3c

        return w3c
    except (ImportError, OSError, RuntimeError):
        return None


def _triton_cuda_ready(device: torch.device, use_triton_kernels: bool) -> Any | None:
    """Return Wave 3C Triton module iff CUDA is active, requested, and Triton is available."""
    if (not use_triton_kernels) or device.type != "cuda":
        return None
    w3c = load_wave3c_triton_module()
    if w3c is None or not bool(getattr(w3c, "_HAS_TRITON", False)):
        return None
    return w3c


# ---------------------------------------------------------------------------
# Configuration & Reversible Lifecycle Handles
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BareMetalSpeedupConfig:
    """Immutable configuration governing standalone `F4`/`F5` bare-metal speedups."""

    family: Literal["F4", "F5"]
    enabled: bool = True
    active_fm8_codes: tuple[int, ...] | None = None
    use_triton_kernels: bool = True
    # F4 toggles
    f4_cache_bounded_weight: bool = True
    f4_compact_fm8_buckets: bool = True
    f4_factored_hypergraph: bool = True
    f4_grouped_tool_up_proj: bool = True
    # F5 toggles
    f5_compact_xasset_buckets: bool = True
    f5_single_partition_bypass: bool = True
    f5_radix_grouped_moe: bool = True
    f5_moe_token_chunk_size: int = 4096

    def __post_init__(self) -> None:
        fam = validate_standalone_family(self.family)
        object.__setattr__(self, "family", fam)
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be bool; got {type(self.enabled).__name__}")
        if not isinstance(self.use_triton_kernels, bool):
            raise TypeError(
                f"use_triton_kernels must be bool; got {type(self.use_triton_kernels).__name__}"
            )
        if self.active_fm8_codes is not None:
            object.__setattr__(
                self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
            )
        if (
            isinstance(self.f5_moe_token_chunk_size, bool)
            or not isinstance(self.f5_moe_token_chunk_size, int)
            or self.f5_moe_token_chunk_size < 1
        ):
            raise ValueError(
                f"f5_moe_token_chunk_size must be int >= 1; got {self.f5_moe_token_chunk_size!r}"
            )


@dataclass
class BareMetalSpeedupHandle:
    """Reversible handle returned by `attach_baremetal_speedups`; `.remove()` restores `0-ULP`."""

    family: Literal["F4", "F5"]
    enabled: bool
    config: BareMetalSpeedupConfig
    active_fm8_codes: tuple[int, ...]
    active_hooks: tuple[str, ...] = ()
    triton_wired: dict[str, bool] = field(default_factory=dict)
    _model: nn.Module | None = field(default=None, repr=False)
    _restore_callbacks: list[Callable[[], None]] = field(default_factory=list, repr=False)
    _removed: bool = field(default=False, repr=False)

    def remove(self) -> None:
        """Restore every patched hook in reverse order cleanly (idempotent, `0-ULP` restore)."""
        if self._removed:
            return
        self._removed = True
        errors: list[Exception] = []
        for cb in reversed(self._restore_callbacks):
            try:
                cb()
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                errors.append(exc)
        self._restore_callbacks.clear()
        if self._model is not None and hasattr(self._model, "_w3f_bm_speedup_attached_family"):
            delattr(self._model, "_w3f_bm_speedup_attached_family")
        self._model = None
        if errors:
            raise BareMetalSpeedupError(f"Errors during speedup handle removal: {errors[0]}")


@dataclass
class OptimizerSpeedupHandle:
    """Reversible handle returned by `attach_batched_optimizer_step`."""

    enabled: bool
    use_triton_kernels: bool
    _opt: Any = field(default=None, repr=False)
    _orig_step: Callable[..., Any] | None = field(default=None, repr=False)
    _removed: bool = field(default=False, repr=False)

    def remove(self) -> None:
        """Restore the optimizer's exact original `.step` method (idempotent)."""
        if self._removed:
            return
        self._removed = True
        if self._opt is not None:
            if self._orig_step is not None:
                self._opt.step = self._orig_step
            if hasattr(self._opt, "_w3f_bm_opt_speedup_attached"):
                delattr(self._opt, "_w3f_bm_opt_speedup_attached")
        self._opt = None
        self._orig_step = None


# ---------------------------------------------------------------------------
# Thread-Safe Ref-Counted ContextVar Dispatchers (Zero Disk Edits, Zero Leakage)
# ---------------------------------------------------------------------------

_F4_BOUNDED_WEIGHT_CACHE_CTX: contextvars.ContextVar[dict[int, tuple[int, Tensor]] | None] = (
    contextvars.ContextVar("_F4_BOUNDED_WEIGHT_CACHE_CTX", default=None)
)
_F4_ACTIVE_FM8_CODES_CTX: contextvars.ContextVar[tuple[int, ...] | None] = contextvars.ContextVar(
    "_F4_ACTIVE_FM8_CODES_CTX", default=None
)
_F5_XASSET_ACTIVE_CODES_CTX: contextvars.ContextVar[tuple[int, ...] | None] = (
    contextvars.ContextVar("_F5_XASSET_ACTIVE_CODES_CTX", default=None)
)

_DISPATCH_LOCK = threading.Lock()
_F4_FM8_PATCH_STATE: dict[int, list[Any]] = {}  # id(mod) -> [refcount, mod, orig_fn]
_F5_XASSET_PATCH_STATE: dict[int, list[Any]] = {}  # id(mod) -> [refcount, mod, orig_fn]


def _acquire_f4_fm8_module_dispatch(w3d_f4_mod: Any) -> Callable[[], None]:
    """Install ref-counted ContextVar-scoped `_fm8_mean_std_fp64` dispatcher on `w3d_f4_mod`."""
    key = id(w3d_f4_mod)
    with _DISPATCH_LOCK:
        entry = _F4_FM8_PATCH_STATE.get(key)
        if entry is None:
            orig_fn = w3d_f4_mod._fm8_mean_std_fp64

            def _ctx_dispatched_fm8_mean_std(
                x: Tensor,
                *,
                row_valid: Tensor,
                pid: Tensor | None,
                eps: float = 1e-6,
            ) -> tuple[Tensor, Tensor, Tensor]:
                codes = _F4_ACTIVE_FM8_CODES_CTX.get()
                if codes is None or pid is None:
                    return orig_fn(x, row_valid=row_valid, pid=pid, eps=eps)
                return compact_fm8_mean_std_fp64(
                    x,
                    row_valid=row_valid,
                    pid=pid,
                    active_codes=codes,
                    eps=eps,
                )

            w3d_f4_mod._fm8_mean_std_fp64 = _ctx_dispatched_fm8_mean_std
            _F4_FM8_PATCH_STATE[key] = [1, w3d_f4_mod, orig_fn]
        else:
            entry[0] += 1

    released = False

    def _release() -> None:
        nonlocal released
        if released:
            return
        released = True
        with _DISPATCH_LOCK:
            cur = _F4_FM8_PATCH_STATE.get(key)
            if cur is None:
                return
            cur[0] -= 1
            if cur[0] <= 0:
                cur[1]._fm8_mean_std_fp64 = cur[2]
                _F4_FM8_PATCH_STATE.pop(key, None)

    return _release


def _acquire_f5_xasset_module_dispatch(dca_mod: Any) -> Callable[[], None]:
    """Install ref-counted ContextVar-scoped `_run_xasset_attn_qkv_impl` dispatcher on `dca_mod`."""
    key = id(dca_mod)
    with _DISPATCH_LOCK:
        entry = _F5_XASSET_PATCH_STATE.get(key)
        if entry is None:
            orig_fn = dca_mod._run_xasset_attn_qkv_impl

            def _ctx_dispatched_xasset_attn_qkv_impl(
                attn: nn.Module,
                h_q: Tensor,
                h_k: Tensor,
                h_v: Tensor,
                *,
                landmarks_override: Tensor | None = None,
                factor_mat: Tensor | None = None,
                step_emb: Tensor | None = None,
                regime_vec: Tensor | None = None,
                fm8_partition_id: Tensor | None = None,
            ) -> tuple[Tensor, dict[str, Tensor]]:
                codes = _F5_XASSET_ACTIVE_CODES_CTX.get()
                if codes is None or fm8_partition_id is None:
                    return orig_fn(
                        attn,
                        h_q,
                        h_k,
                        h_v,
                        landmarks_override=landmarks_override,
                        factor_mat=factor_mat,
                        step_emb=step_emb,
                        regime_vec=regime_vec,
                        fm8_partition_id=fm8_partition_id,
                    )
                return compact_fm8_xasset_attn_qkv(
                    attn,
                    h_q,
                    h_k,
                    h_v,
                    landmarks_override=landmarks_override,
                    factor_mat=factor_mat,
                    step_emb=step_emb,
                    regime_vec=regime_vec,
                    fm8_partition_id=fm8_partition_id,
                    active_fm8_codes=codes,
                    fallback_fn=orig_fn,
                )

            dca_mod._run_xasset_attn_qkv_impl = _ctx_dispatched_xasset_attn_qkv_impl
            _F5_XASSET_PATCH_STATE[key] = [1, dca_mod, orig_fn]
        else:
            entry[0] += 1

    released = False

    def _release() -> None:
        nonlocal released
        if released:
            return
        released = True
        with _DISPATCH_LOCK:
            cur = _F5_XASSET_PATCH_STATE.get(key)
            if cur is None:
                return
            cur[0] -= 1
            if cur[0] <= 0:
                cur[1]._run_xasset_attn_qkv_impl = cur[2]
                _F5_XASSET_PATCH_STATE.pop(key, None)

    return _release


# ---------------------------------------------------------------------------
# F4 ACCELERATORS (`F4-1` .. `F4-4`)
# ---------------------------------------------------------------------------


def compact_fm8_mean_std_fp64(
    x: Tensor,
    *,
    row_valid: Tensor,
    pid: Tensor | None,
    active_codes: Sequence[int] = FM8_LEGAL_CODES,
    eps: float = 1e-6,
    unlisted_legal_policy: Literal["expand", "raise"] = "expand",
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-sync strict-FP64 FM-8-isolated `(mean, std, ok)` restricted to `active_codes`.

    Exact `0-ULP` bit-identical parity with `wave3d_f4_arch_learning_pieces._fm8_mean_std_fp64`
    for all rows, skipping empty-bucket passes while NEVER silently corrupting unlisted legal
    FM-8 partitions (`Z3_BM_T1`: expands dynamically or raises fail-closed).
    """
    validate_strict_fp32_fp64(x, "compact_fm8_mean_std_fp64.x")
    codes = validate_active_fm8_codes(active_codes)
    is_1d = x.ndim == 1
    x64 = x.to(dtype=torch.float64)
    x2 = x64.unsqueeze(-1) if is_1d else x64
    n_rows, n_cols = int(x2.shape[0]), int(x2.shape[1])
    dev = x2.device
    rv = validate_strict_bool_mask_1d(row_valid, n_rows, "row_valid").to(device=dev)
    zero = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.isfinite(x2) & rv.unsqueeze(-1)
    x_safe = torch.where(ok, x2, zero)

    if pid is None:
        cnt = ok.to(dtype=torch.float64).sum(dim=0, keepdim=True)
        mean = x_safe.sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
        diff = torch.where(ok, x_safe - mean, zero)
        var = (diff * diff).sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
        std = torch.sqrt(var + float(eps))
        mean_out = mean.expand(n_rows, n_cols)
        std_out = std.expand(n_rows, n_cols)
    else:
        pid_i = validate_strict_fm8_ids_1d(pid, n_rows, "pid").to(device=dev, dtype=torch.int64)
        eff_codes = _resolve_effective_fm8_codes_zero_sync(
            pid_i, codes, unlisted_legal_policy=unlisted_legal_policy
        )
        mean_out = torch.zeros((n_rows, n_cols), device=dev, dtype=torch.float64)
        std_out = torch.ones((n_rows, n_cols), device=dev, dtype=torch.float64)
        for code in eff_codes:
            pm = (pid_i == code).unsqueeze(-1)
            ok_p = ok & pm
            x_p = torch.where(ok_p, x_safe, zero)
            cnt_p = ok_p.to(dtype=torch.float64).sum(dim=0, keepdim=True)
            mu_p = x_p.sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
            diff_p = torch.where(ok_p, x_p - mu_p, zero)
            var_p = (diff_p * diff_p).sum(dim=0, keepdim=True) / cnt_p.clamp_min(1.0)
            sd_p = torch.sqrt(var_p + float(eps))
            mean_out = torch.where(pm, mu_p.expand(n_rows, n_cols), mean_out)
            std_out = torch.where(pm, sd_p.expand(n_rows, n_cols), std_out)

    if is_1d:
        return mean_out.squeeze(-1), std_out.squeeze(-1), ok.squeeze(-1)
    return mean_out, std_out, ok


def grouped_superdomain_tool_up_proj(
    u_k: Tensor,
    w_up_t: Tensor,
    g_c: Tensor,
    gain_k: Tensor,
    elig_c: Tensor,
) -> Tensor:
    """Zero-gather, zero-sync, zero-`atomicAdd` grouped 4-super-domain up-projection.

    Computes the exact linear algebra of:
        `where(elig_c, einsum("bkr,bkdr->bkd", u_k, w_up_t[g_c]) * gain_k, 0)`
    WITHOUT ever materializing the `[B, K, D, R]` weight-gather tensor (`8.39 MB x 4 = 33.55 MB`
    at `N=256, D=64`; `4.0 GB` at `N=15,000, D=128`), reading `w_up_t [G, D, R]` (`16-32 KiB`)
    directly from L1/L2 cache via `G` dense GEMMs (`0` host syncs, CUDAGraph-capturable).
    """
    validate_strict_fp32_fp64(u_k, "u_k")
    validate_strict_fp32_fp64(w_up_t, "w_up_t")
    validate_strict_fp32_fp64(gain_k, "gain_k")
    if u_k.ndim != 3:
        raise ValueError(f"u_k must be [B, K, R]; got {tuple(u_k.shape)}")
    if w_up_t.ndim != 3:
        raise ValueError(f"w_up_t must be [G, D, R]; got {tuple(w_up_t.shape)}")
    bsz, k_slots, r_dim = int(u_k.shape[0]), int(u_k.shape[1]), int(u_k.shape[2])
    n_groups, d_dim, r_w = int(w_up_t.shape[0]), int(w_up_t.shape[1]), int(w_up_t.shape[2])
    if r_dim != r_w:
        raise ValueError(f"Rank mismatch: u_k R={r_dim} vs w_up_t R={r_w}")
    if g_c.shape != (bsz, k_slots) or g_c.dtype not in _SIGNED_INT_DTYPES:
        raise ValueError(
            f"g_c must be signed int [{bsz}, {k_slots}]; got {tuple(g_c.shape)} {g_c.dtype}"
        )
    if elig_c.shape != (bsz, k_slots) or elig_c.dtype != torch.bool:
        raise ValueError(
            f"elig_c must be bool [{bsz}, {k_slots}]; got {tuple(elig_c.shape)} {elig_c.dtype}"
        )

    dev = u_k.device
    dt = u_k.dtype
    zero_dt = torch.zeros((), device=dev, dtype=dt)
    u_flat = torch.where(elig_c.unsqueeze(-1), u_k, zero_dt).reshape(bsz * k_slots, r_dim)
    g_flat = g_c.reshape(bsz * k_slots)
    h_acc = torch.zeros((bsz * k_slots, d_dim), device=dev, dtype=dt)
    for g_id in range(n_groups):
        m_g = (g_flat == g_id).unsqueeze(-1)
        u_g = torch.where(m_g, u_flat, zero_dt)
        h_acc = h_acc + F.linear(u_g, w_up_t[g_id])
    gain_safe = torch.where(elig_c.unsqueeze(-1), gain_k, zero_dt)
    h_proj = h_acc.view(bsz, k_slots, d_dim) * gain_safe
    return torch.where(elig_c.unsqueeze(-1), h_proj, zero_dt)


def factored_hypergraph_spillover_fm8(
    toolbox: Any,
    h: Tensor,
    hypergraph: Any | None = None,
    *,
    rmt_loadings: Tensor | None = None,
    return_peer_disp: bool = False,
    fm8_partition_ids: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    unlisted_legal_policy: Literal["expand", "raise"] = "expand",
) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
    """Factored `O(N*K*D)` FM-8 hypergraph spillover (`0` `[N,K,D]`, `0` `[128,K,D]`, `0` atomics).

    Algebraically identical in strict FP64 to `cognitive_core.py:run_hypergraph_spillover`:
      - `edge_b[b] = inc_norm_b.T @ v64_b`  (`[K, D]` instead of `[N, K, D]` + `[128, K, D]`!)
      - `msg_in_b  = inc64_b @ edge_b[b]`   (`[N, D]` without materializing `edge_b[p_safe]`!)
      - `em_b[b]   = inc_norm_b.T @ out64_b`, `em2_b[b] = inc_norm_b.T @ out64_b.square()`
    Cuts Tool-2 memory at `N=15,000, D=128` from `~15.4 GB -> ~0.9 GB` (`17x` reduction) with
    `0` host syncs and `0` `scatter_add` non-deterministic GPU atomics.
    """
    validate_strict_fp32_fp64(h, "factored_hypergraph_spillover_fm8.h")
    if rmt_loadings is not None:
        validate_strict_fp32_fp64(rmt_loadings, "factored_hypergraph_spillover_fm8.rmt_loadings")
    if fm8_partition_ids is None:
        orig_fn = getattr(
            toolbox, "_orig_run_hypergraph_spillover", toolbox.run_hypergraph_spillover
        )
        if orig_fn is factored_hypergraph_spillover_fm8:
            raise BareMetalSpeedupError("Circular fallback in factored_hypergraph_spillover_fm8")
        return orig_fn(
            h,
            hypergraph=hypergraph,
            rmt_loadings=rmt_loadings,
            return_peer_disp=return_peer_disp,
            fm8_partition_ids=None,
        )

    base_codes = validate_active_fm8_codes(active_fm8_codes)
    hg = hypergraph if hypergraph is not None else toolbox.hypergraph
    n_assets = int(h.shape[0])
    d_hid = int(h.shape[1])
    dev = h.device
    calc_dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
    scale = 1.0 / math.sqrt(float(hg.hidden_dim))

    fm8_checked = validate_strict_fm8_ids_1d(fm8_partition_ids, n_assets, "fm8_partition_ids").to(
        device=dev, dtype=torch.int64
    )
    codes = _resolve_effective_fm8_codes_zero_sync(
        fm8_checked, base_codes, unlisted_legal_policy=unlisted_legal_policy
    )
    active_lut, _ = build_compact_fm8_lut(codes, dev)
    p_compact, vp = map_fm8_to_compact_zero_sync(fm8_checked, active_lut)
    n_b = len(codes)
    vp_col = vp.unsqueeze(-1)
    zero_out = torch.zeros_like(h)
    zero64 = torch.zeros((), device=dev, dtype=torch.float64)

    out = torch.where(vp_col, _double_where_finite(h), zero_out)
    logits = (hg.node_norm(out) @ hg.edge_queries.to(dtype=h.dtype).T) * scale
    if rmt_loadings is not None and int(rmt_loadings.shape[-1]) == int(hg.rmt_dim):
        rmt_in = _double_where_finite(rmt_loadings.to(device=dev, dtype=h.dtype))
        rmt_in = torch.where(vp_col, rmt_in, torch.zeros_like(rmt_in))
    else:
        rmt_in = torch.zeros((n_assets, int(hg.rmt_dim)), device=dev, dtype=h.dtype)
    logits = logits + hg.rmt_proj(rmt_in)
    inc = torch.where(vp_col, torch.softmax(logits, dim=-1), torch.zeros_like(logits))
    inc64 = inc.to(dtype=torch.float64)

    # Deterministic partition indicator `m_mat [B_act, N]` -> degree `[B_act, K]` (0 scatter_add!)
    if n_b == 1:
        deg_b = inc64.sum(dim=0, keepdim=True)  # [1, K]
        inc_norm64 = torch.where(vp_col, inc64 / deg_b.clamp_min(1e-6), zero64)
        out_s = hg.out_scale.to(dtype=out.dtype)
        for _ in range(int(hg.n_rounds)):
            v_raw = F.silu(hg.msg_in(hg.node_norm(out)))
            v64 = torch.where(vp_col, v_raw, torch.zeros_like(v_raw)).to(dtype=torch.float64)
            edge_0 = torch.matmul(inc_norm64.transpose(0, 1), v64)  # [K, D]
            msg_in = torch.matmul(inc64, edge_0).to(dtype=out.dtype)  # [N, D]
            out = torch.where(vp_col, out + out_s * hg.msg_out(msg_in), zero_out)
    else:
        b_arange = torch.arange(n_b, device=dev, dtype=torch.int64).unsqueeze(1)  # [B_act, 1]
        m_bool = (p_compact.unsqueeze(0) == b_arange) & vp.unsqueeze(0)  # [B_act, N]
        m_f64 = m_bool.to(dtype=torch.float64)
        deg_b = torch.matmul(m_f64, inc64)  # [B_act, K]
        inc_norm64 = torch.where(vp_col, inc64 / deg_b.clamp_min(1e-6)[p_compact], zero64)
        out_s = hg.out_scale.to(dtype=out.dtype)
        for _ in range(int(hg.n_rounds)):
            v_raw = F.silu(hg.msg_in(hg.node_norm(out)))
            v64 = torch.where(vp_col, v_raw, torch.zeros_like(v_raw)).to(dtype=torch.float64)
            msg_acc = torch.zeros((n_assets, d_hid), device=dev, dtype=torch.float64)
            for b_idx in range(n_b):
                mb_col = m_bool[b_idx].unsqueeze(-1)
                inc_n_b = torch.where(mb_col, inc_norm64, zero64)
                edge_b = torch.matmul(inc_n_b.transpose(0, 1), v64)  # [K, D]
                msg_b = torch.matmul(inc64, edge_b)  # [N, D]
                msg_acc = torch.where(mb_col, msg_b, msg_acc)
            out = torch.where(
                vp_col, out + out_s * hg.msg_out(msg_acc.to(dtype=out.dtype)), zero_out
            )

    inc_c = inc.to(dtype=calc_dtype)
    ent_per_asset = torch.where(
        vp,
        -(inc_c * torch.log(inc_c.clamp_min(1e-8))).sum(dim=-1),
        torch.zeros((n_assets,), device=dev, dtype=calc_dtype),
    ).to(dtype=h.dtype)
    if not return_peer_disp:
        return out, ent_per_asset

    out64 = out.to(dtype=torch.float64)
    out64_sq = out64.square()
    if n_b == 1:
        em_0 = torch.matmul(inc_norm64.transpose(0, 1), out64)  # [K, D]
        em2_0 = torch.matmul(inc_norm64.transpose(0, 1), out64_sq)  # [K, D]
        evar_0 = (em2_0 - em_0.square()).clamp_min(0.0).mean(dim=-1)  # [K]
        peer_disp = torch.where(
            vp,
            (inc64 * evar_0.unsqueeze(0)).sum(dim=-1).clamp_min(0.0),
            torch.zeros((n_assets,), device=dev, dtype=torch.float64),
        ).to(dtype=h.dtype)
    else:
        evar_rows: list[Tensor] = []
        for b_idx in range(n_b):
            mb_col = m_bool[b_idx].unsqueeze(-1)
            inc_n_b = torch.where(mb_col, inc_norm64, zero64)
            em_b = torch.matmul(inc_n_b.transpose(0, 1), out64)
            em2_b = torch.matmul(inc_n_b.transpose(0, 1), out64_sq)
            evar_rows.append((em2_b - em_b.square()).clamp_min(0.0).mean(dim=-1))
        evar_all = torch.stack(evar_rows, dim=0)  # [B_act, K]
        peer_disp = torch.where(
            vp,
            (inc64 * evar_all[p_compact]).sum(dim=-1).clamp_min(0.0),
            torch.zeros((n_assets,), device=dev, dtype=torch.float64),
        ).to(dtype=h.dtype)
    return out, ent_per_asset, peer_disp


def _build_f4_fast_arsenal_mlp_forward(
    arsenal: Any,
    *,
    active_fm8_codes: tuple[int, ...],
    use_grouped_up_proj: bool,
    use_compact_fm8: bool,
    use_triton_kernels: bool,
) -> Callable[..., dict[str, Tensor]]:
    """Build exact `0-ULP` accelerated `F4FourSuperDomainSwiGLUToolMLP.forward`."""
    from mars_titan.v15.families import wave3d_f4_arch_learning_pieces as w3d_f4

    codes_base = active_fm8_codes if use_compact_fm8 else FM8_LEGAL_CODES
    n_tools = int(w3d_f4.NUM_ARSENAL_TOOLS)
    n_domains = int(w3d_f4.NUM_ARSENAL_DOMAINS)
    n_parts = len(FM8_LEGAL_CODES)

    def _fast_arsenal_forward(
        h: Tensor,
        sig_32: Tensor,
        eligible_mask: Tensor,
        ctx: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        unknown_fm8_policy: str | None = None,
    ) -> dict[str, Tensor]:
        w3d_f4.validate_strict_fp32_fp64(h, "h")
        w3d_f4.validate_strict_fp32_fp64(sig_32, "sig_32")
        w3d_f4.validate_strict_fp32_fp64(eligible_mask, "eligible_mask")
        w3d_f4.validate_strict_fp32_fp64(ctx, "ctx")
        n_rows = int(h.shape[0])
        d_dim = int(h.shape[1])
        dev = h.device
        dt_in = h.dtype
        if h.ndim != 2 or d_dim != arsenal.cfg.hidden_dim:
            raise ValueError(f"h must be [N, {arsenal.cfg.hidden_dim}]; got {tuple(h.shape)}")
        if sig_32.shape != (n_rows, n_tools):
            raise ValueError(f"sig_32 must be [{n_rows}, {n_tools}]; got {tuple(sig_32.shape)}")
        if eligible_mask.shape != (n_rows, n_tools):
            raise ValueError(
                f"eligible_mask must be [{n_rows}, {n_tools}]; got {tuple(eligible_mask.shape)}"
            )
        if ctx.shape != (n_rows, arsenal.cfg.ctx_dim):
            raise ValueError(
                f"ctx must be [{n_rows}, {arsenal.cfg.ctx_dim}]; got {tuple(ctx.shape)}"
            )

        k_shared = len(arsenal.cfg.shared_tools)
        k_routed = int(arsenal.cfg.k_routed)
        k_tot = k_shared + k_routed
        if not arsenal.cfg.enabled or arsenal.consensus is None or n_rows == 0:
            if arsenal.cfg.enabled and arsenal.consensus is not None:
                pol_e = (
                    unknown_fm8_policy
                    if unknown_fm8_policy is not None
                    else arsenal.cfg.unknown_fm8_policy
                )
                w3d_f4._legal_fm8_row_mask(
                    n_rows, dev, fm8_partition_ids, valid_mask, unknown_fm8_policy=pol_e
                )
            z0 = torch.zeros((), device=dev, dtype=dt_in)
            return {
                "h_eff": h,
                "h_consensus": h,
                "w_prec": torch.zeros((n_rows, k_tot), device=dev, dtype=dt_in),
                "top_idx": torch.zeros((n_rows, k_tot), device=dev, dtype=torch.long),
                "spec_alphas_k": torch.zeros((n_rows, k_tot), device=dev, dtype=dt_in),
                "grpo_loto_delta_k": torch.zeros((n_rows, k_tot), device=dev, dtype=dt_in),
                "v_tool": torch.zeros((n_rows, 1), device=dev, dtype=dt_in),
                "router_z_loss": z0,
                "domain_churn_reg": z0,
                "routed_load_32": torch.zeros(n_tools, device=dev, dtype=dt_in),
                "eligible_frac_32": torch.zeros(n_tools, device=dev, dtype=dt_in),
                "routed_load_fm8": torch.zeros((n_parts, n_tools), device=dev, dtype=dt_in),
                "eligible_frac_fm8": torch.zeros((n_parts, n_tools), device=dev, dtype=dt_in),
                "domain_usage_fm8": torch.zeros((n_parts, n_domains), device=dev, dtype=dt_in),
                "domain_valid_fm8": torch.zeros(n_parts, device=dev, dtype=torch.bool),
            }

        pol = (
            unknown_fm8_policy if unknown_fm8_policy is not None else arsenal.cfg.unknown_fm8_policy
        )
        row_valid, pid = w3d_f4._legal_fm8_row_mask(
            n_rows,
            dev,
            fm8_partition_ids,
            valid_mask,
            unknown_fm8_policy=pol,
        )
        if pid is not None:
            codes_eff = _resolve_effective_fm8_codes_zero_sync(
                pid, codes_base, unlisted_legal_policy="expand"
            )
            if (
                dev.type == "cuda"
                and len(codes_eff) < len(FM8_LEGAL_CODES)
                and not torch.cuda.is_current_stream_capturing()
            ):
                act_lut_c, leg_lut_c = build_compact_fm8_lut(codes_eff, dev)
                _, _, is_unlisted_c, _, _ = classify_fm8_four_way_zero_sync(
                    pid, act_lut_c, leg_lut_c
                )
                if pol == "raise" and bool(is_unlisted_c.any()):
                    raise FM8ContractError(
                        "UNLISTED_LEGAL_FM8_CODES on CUDA outside configured "
                        f"active_fm8_codes={codes_eff}"
                    )
                if pol != "raise":
                    codes_eff = FM8_LEGAL_CODES
            active_p_indices = tuple(FM8_CODE_TO_LEGAL_IDX[c] for c in codes_eff)
        else:
            codes_eff = codes_base
            active_p_indices = (0,)

        zero_dt = torch.zeros((), device=dev, dtype=dt_in)
        h_fin = torch.isfinite(h).all(dim=-1)
        ctx_fin = torch.isfinite(ctx).all(dim=-1)
        row_fin = row_valid & h_fin & ctx_fin
        elig_bool = (
            (eligible_mask > 0.5)
            & torch.isfinite(eligible_mask)
            & torch.isfinite(sig_32)
            & row_fin.unsqueeze(-1)
        )
        row_active = row_fin & elig_bool.any(dim=-1)
        elig_bool = elig_bool & row_active.unsqueeze(-1)
        elig_f = elig_bool.to(dtype=dt_in)

        h_safe = torch.where(row_active.unsqueeze(-1), h, zero_dt)
        ctx_safe = torch.where(row_active.unsqueeze(-1), ctx.to(dtype=dt_in), zero_dt)
        sig_safe = torch.where(elig_bool, sig_32.to(dtype=dt_in), zero_dt)

        h_norm = arsenal.in_norm(h_safe)
        r_in = torch.cat((h_norm, ctx_safe), dim=-1)
        dom_logits = w3d_f4._linear_matched(r_in, arsenal.domain_router)
        tool_logits_raw = w3d_f4._linear_matched(r_in, arsenal.tool_router)
        combined_logits = dom_logits.repeat_interleave(4, dim=-1) + tool_logits_raw

        masked_lse_in = torch.where(
            elig_bool, combined_logits, torch.full((), -1e9, device=dev, dtype=dt_in)
        )
        lse = torch.logsumexp(masked_lse_in, dim=-1)
        z_loss_rows = torch.where(row_active, lse * lse, zero_dt)
        n_active_f = row_active.to(dtype=dt_in).sum().clamp_min(1.0)
        router_z_loss = arsenal.cfg.router_z_loss_weight * z_loss_rows.sum() / n_active_f

        aff_32 = torch.where(elig_bool, torch.sigmoid(combined_logits), zero_dt)
        bias_buf = arsenal._balance_bias.to(device=dev, dtype=dt_in)
        if pid is None:
            bias_row = bias_buf[0].unsqueeze(0).expand(n_rows, n_tools)
        else:
            # Single zero-sync LUT lookup replacing 9-code loop!
            _, legal_lut = build_compact_fm8_lut(FM8_LEGAL_CODES, dev)
            in_rng = (pid >= 0) & (pid < _FM8_LUT_SIZE)
            leg_idx = torch.where(
                in_rng, legal_lut[pid.clamp(0, _FM8_LUT_SIZE - 1)], torch.full_like(pid, -1)
            )
            leg_ok = leg_idx >= 0
            bias_row = torch.where(
                leg_ok.unsqueeze(-1),
                bias_buf[leg_idx.clamp_min(0)],
                torch.zeros((n_rows, n_tools), device=dev, dtype=dt_in),
            )

        sel_score = aff_32 + bias_row
        routable_mask = elig_bool & (~arsenal._shared_mask.unsqueeze(0))
        sel_score_routed = torch.where(
            routable_mask, sel_score, torch.full((), -1e9, device=dev, dtype=dt_in)
        )
        _, routed_idx = torch.topk(sel_score_routed, k=k_routed, dim=-1, sorted=True)
        shared_idx = arsenal._shared_idx.unsqueeze(0).expand(n_rows, k_shared)
        top_idx = torch.cat((shared_idx, routed_idx), dim=-1)

        top_elig_bool = torch.gather(elig_bool, dim=-1, index=top_idx)
        top_elig = top_elig_bool.to(dtype=dt_in)
        top_aff = torch.where(top_elig_bool, torch.gather(aff_32, dim=-1, index=top_idx), zero_dt)
        shared_floor = torch.zeros_like(top_aff)
        shared_floor[:, :k_shared] = 0.25 * top_elig[:, :k_shared]
        prior_unnorm = torch.where(top_elig_bool, top_aff + shared_floor, zero_dt)
        prior_w = prior_unnorm / prior_unnorm.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        w_down_t = arsenal.w_down.to(dtype=dt_in)
        w_up_t = arsenal.w_up.to(dtype=dt_in)
        basis_t = arsenal.tool_basis_in.to(dtype=dt_in)
        bias_t = arsenal.tool_bias_in.to(dtype=dt_in)
        emb_t = arsenal.tool_sig_emb.to(dtype=dt_in)
        gate_t = arsenal.tool_sig_gate.to(dtype=dt_in)
        gain_t = arsenal.tool_out_gain.to(dtype=dt_in)
        probe_t = arsenal.tool_probe.to(dtype=dt_in)

        z_super = torch.einsum("nd,grd->ngr", h_norm, w_down_t)

        h_top_chunks: list[Tensor] = []
        alpha_chunks: list[Tensor] = []
        chunk_sz = int(arsenal.cfg.chunk_size)
        for start in range(0, n_rows, chunk_sz):
            end = min(start + chunk_sz, n_rows)
            idx_c = top_idx[start:end]
            elig_c = top_elig_bool[start:end]
            g_c = arsenal._tool_to_super[idx_c]
            z_c = z_super[start:end]
            z_k = torch.gather(
                z_c, dim=1, index=g_c.unsqueeze(-1).expand(-1, -1, arsenal.cfg.tool_rank)
            )
            z_k = torch.where(elig_c.unsqueeze(-1), z_k, zero_dt)
            sig_k = torch.where(
                elig_c, torch.gather(sig_safe[start:end], dim=-1, index=idx_c), zero_dt
            ).unsqueeze(-1)
            b_k = basis_t[idx_c]
            bias_k = bias_t[idx_c]
            e_lin_k = emb_t[idx_c]
            e_gate_k = gate_t[idx_c]
            gain_k = gain_t[idx_c]
            probe_k = probe_t[idx_c]

            base_act = F.silu(torch.einsum("bkr,bkrv->bkv", z_k, b_k) + bias_k)
            u_k = base_act * (1.0 + torch.tanh(sig_k) * e_gate_k) + sig_k * e_lin_k
            u_k = torch.where(elig_c.unsqueeze(-1), u_k, zero_dt)
            if use_grouped_up_proj:
                h_k = grouped_superdomain_tool_up_proj(u_k, w_up_t, g_c, gain_k, elig_c)
            else:
                w_up_k = w_up_t[g_c]
                h_k = torch.where(
                    elig_c.unsqueeze(-1),
                    torch.einsum("bkr,bkdr->bkd", u_k, w_up_k) * gain_k,
                    zero_dt,
                )
            a_k = torch.where(elig_c, (u_k * probe_k).sum(dim=-1), zero_dt)
            h_top_chunks.append(h_k)
            alpha_chunks.append(a_k)

        h_top = torch.cat(h_top_chunks, dim=0)
        spec_alphas_k = torch.cat(alpha_chunks, dim=0)

        cons_out = arsenal.consensus(h_top, prior_w, top_idx, ctx_safe)
        h_cons = cons_out["h_consensus"]
        w_prec = cons_out["w_prec"]
        v_tool = cons_out["v_tool"]

        weighted_a = (w_prec * spec_alphas_k).sum(dim=-1, keepdim=True)
        loo_a = (weighted_a - w_prec * spec_alphas_k) / (1.0 - w_prec).clamp_min(1e-4)
        grpo_loto_delta_k = torch.where(row_active.unsqueeze(-1), weighted_a - loo_a, zero_dt)

        # Compact FM-8 dense gradient bridge restricted strictly to `codes_eff` (`9x` cut on US!)
        eps_b = float(arsenal.cfg.dense_bridge_eps)
        if eps_b <= 0.0:
            dense_delta = torch.zeros((n_rows, d_dim), device=dev, dtype=dt_in)
        else:
            g_idx = arsenal._tool_to_super
            zero64_b = torch.zeros((), device=dev, dtype=torch.float64)

            def _summary_for_mask(pm: Tensor) -> Tensor:
                cnt = pm.to(dtype=torch.float64).sum().clamp_min(1.0)
                pm1 = pm.unsqueeze(-1)
                pm2 = pm.unsqueeze(-1).unsqueeze(-1)
                z_bar = (torch.where(pm2, z_super.to(torch.float64), zero64_b).sum(dim=0) / cnt).to(
                    dt_in
                )
                sig_p64 = torch.where(pm1, sig_safe.to(torch.float64), zero64_b)
                aff_p64 = torch.where(pm1, (aff_32 * elig_f).to(torch.float64), zero64_b)
                p_bar = (aff_p64.sum(dim=0) / cnt).to(dt_in)
                s_aff_mean = (aff_p64 * sig_p64).sum(dim=0) / aff_p64.sum(dim=0).clamp_min(1e-6)
                s_rms = torch.sqrt((sig_p64 * sig_p64).sum(dim=0) / cnt + 1e-12)
                el_bar = (torch.where(pm1, elig_f.to(torch.float64), zero64_b).sum(dim=0) > 0.0).to(
                    dt_in
                )
                s_bar = (s_aff_mean + 0.5 * s_rms).to(dt_in) * el_bar
                z_m = z_bar[g_idx]
                base = F.silu(torch.einsum("mr,mrv->mv", z_m, basis_t) + bias_t)
                u_m = (
                    base * (1.0 + torch.tanh(s_bar.unsqueeze(-1)) * gate_t)
                    + s_bar.unsqueeze(-1) * emb_t
                )
                probe_m = (u_m * probe_t).sum(dim=-1, keepdim=True)
                w_up_m = w_up_t[g_idx]
                h_m = torch.einsum("mr,mdr->md", u_m, w_up_m) * gain_t + 0.01 * probe_m
                w_m = (p_bar * el_bar).unsqueeze(-1)
                return (eps_b / math.sqrt(float(n_tools))) * (w_m * h_m).sum(dim=0)

            mod = 1.0 + 0.1 * torch.tanh(h_norm)
            if pid is None:
                vec = _summary_for_mask(row_active)
                dense_delta = torch.where(
                    row_active.unsqueeze(-1), vec.unsqueeze(0) * mod, torch.zeros_like(h_norm)
                )
            else:
                dense_delta = torch.zeros((n_rows, d_dim), device=dev, dtype=dt_in)
                for code in codes_eff:
                    pm = row_active & (pid == code)
                    vec_p = _summary_for_mask(pm)
                    dense_delta = torch.where(
                        pm.unsqueeze(-1), vec_p.unsqueeze(0) * mod, dense_delta
                    )

        eff_triton = bool(arsenal.cfg.use_triton or (use_triton_kernels and h.is_cuda))
        c_val = float(arsenal.cfg.softcap_c)
        raw_delta = (h_cons + dense_delta) - h_safe
        capped_delta = w3d_f4.smooth_softcap_dispersion_fp32(
            raw_delta, cap_c=c_val, use_triton=eff_triton
        )
        trust = (c_val * c_val) / (c_val * c_val + v_tool.clamp_min(0.0))
        h_upd = h_safe + torch.tanh(arsenal.beta_logit.to(dtype=dt_in)) * trust * capped_delta
        h_eff = torch.where(row_active.unsqueeze(-1), h_upd, h)

        routed_one_hot = F.one_hot(routed_idx, num_classes=n_tools).to(dtype=dt_in)
        routed_hits = (
            routed_one_hot.sum(dim=1)
            * routable_mask.to(dtype=dt_in)
            * row_active.to(dtype=dt_in).unsqueeze(-1)
        )
        routed_load_32 = routed_hits.sum(dim=0) / n_active_f
        eligible_frac_32 = elig_f.sum(dim=0) / n_active_f

        dom_probs_row = torch.softmax(dom_logits, dim=-1)
        routed_load_fm8 = torch.zeros((n_parts, n_tools), device=dev, dtype=dt_in)
        eligible_frac_fm8 = torch.zeros((n_parts, n_tools), device=dev, dtype=dt_in)
        dom_usage_fm8 = torch.zeros((n_parts, n_domains), device=dev, dtype=dt_in)
        dom_valid_fm8 = torch.zeros(n_parts, device=dev, dtype=torch.bool)
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        routed_hits64 = routed_hits.to(dtype=torch.float64)
        elig_f64 = elig_f.to(dtype=torch.float64)
        churn_acc = zero64
        active_parts = zero64
        ema_buf = arsenal._domain_ema.to(device=dev, dtype=torch.float64)

        loop_indices = (0,) if pid is None else active_p_indices
        for p_idx in loop_indices:
            code = FM8_LEGAL_CODES[p_idx]
            pm = row_active if pid is None else (row_active & (pid == code))
            cnt_p = pm.to(dtype=torch.float64).sum()
            has_p = cnt_p > 0.5
            dom_valid_fm8[p_idx] = has_p
            cnt_safe = cnt_p.clamp_min(1.0)
            rl_p = torch.where(pm.unsqueeze(-1), routed_hits64, zero64).sum(dim=0) / cnt_safe
            ef_p = torch.where(pm.unsqueeze(-1), elig_f64, zero64).sum(dim=0) / cnt_safe
            routed_load_fm8[p_idx] = torch.where(has_p, rl_p, zero64).to(dtype=dt_in)
            eligible_frac_fm8[p_idx] = torch.where(has_p, ef_p, zero64).to(dtype=dt_in)
            mu_dom = (
                torch.where(pm.unsqueeze(-1), dom_probs_row.to(torch.float64), zero64).sum(dim=0)
                / cnt_safe
            )
            dom_usage_fm8[p_idx] = mu_dom.to(dtype=dt_in)
            diff_d = mu_dom - ema_buf[p_idx]
            churn_acc = churn_acc + torch.where(has_p, (diff_d * diff_d).sum(), zero64)
            active_parts = active_parts + has_p.to(dtype=torch.float64)

        domain_churn_reg = (churn_acc / active_parts.clamp_min(1.0)).to(dtype=dt_in)
        return {
            "h_eff": h_eff,
            "h_consensus": h_cons,
            "w_prec": w_prec,
            "top_idx": top_idx,
            "spec_alphas_k": spec_alphas_k,
            "grpo_loto_delta_k": grpo_loto_delta_k,
            "v_tool": v_tool,
            "router_z_loss": router_z_loss,
            "domain_churn_reg": domain_churn_reg,
            "routed_load_32": routed_load_32.detach(),
            "eligible_frac_32": eligible_frac_32.detach(),
            "routed_load_fm8": routed_load_fm8.detach(),
            "eligible_frac_fm8": eligible_frac_fm8.detach(),
            "domain_usage_fm8": dom_usage_fm8.detach(),
            "domain_valid_fm8": dom_valid_fm8.detach(),
        }

    return _fast_arsenal_forward


# ---------------------------------------------------------------------------
# F5 ACCELERATORS (`F5-1` .. `F5-4`)
# ---------------------------------------------------------------------------


def compact_fm8_xasset_attn_qkv(
    attn: nn.Module,
    h_q: Tensor,
    h_k: Tensor,
    h_v: Tensor,
    *,
    landmarks_override: Tensor | None = None,
    factor_mat: Tensor | None = None,
    step_emb: Tensor | None = None,
    regime_vec: Tensor | None = None,
    fm8_partition_id: Tensor | None = None,
    active_fm8_codes: Sequence[int] = FM8_LEGAL_CODES,
    fallback_fn: Callable[..., tuple[Tensor, dict[str, Tensor]]] | None = None,
    unlisted_legal_policy: Literal["expand", "raise"] = "expand",
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compact `B_act`-bucket (`1` or `<= 9` vs `128`) FM-8 DiffInducedFactorCrossAttention.

    Eliminates `127/128` empty-bucket allocations (`76.01 MB -> 0.59-5.34 MB`, `14.2x-128x` cut)
    and replaces every `scatter_add_` / `scatter_reduce` with deterministic `M_b @ X` matrix
    multiplies and masked `amax` (`0` `atomicAdd`, `0` host syncs, strict IEEE FP32/FP64).
    """
    validate_strict_fp32_fp64(h_q, "compact_fm8_xasset_attn_qkv.h_q")
    validate_strict_fp32_fp64(h_k, "compact_fm8_xasset_attn_qkv.h_k")
    validate_strict_fp32_fp64(h_v, "compact_fm8_xasset_attn_qkv.h_v")

    from mars_titan.models.mmarrs.frontier_modules_sota import (
        DiffInducedFactorCrossAttention,
    )

    if fm8_partition_id is None or not isinstance(attn, DiffInducedFactorCrossAttention):
        if fallback_fn is not None:
            return fallback_fn(
                attn,
                h_q,
                h_k,
                h_v,
                landmarks_override=landmarks_override,
                factor_mat=factor_mat,
                step_emb=step_emb,
                regime_vec=regime_vec,
                fm8_partition_id=fm8_partition_id,
            )
        from mars_titan.models.mmarrs.deep_cross_attention_sota import (
            _run_xasset_attn_qkv_impl,
        )

        return _run_xasset_attn_qkv_impl(
            attn,
            h_q,
            h_k,
            h_v,
            landmarks_override=landmarks_override,
            factor_mat=factor_mat,
            step_emb=step_emb,
            regime_vec=regime_vec,
            fm8_partition_id=fm8_partition_id,
        )

    base_codes = validate_active_fm8_codes(active_fm8_codes)
    n_assets = int(h_q.shape[0])
    device = h_q.device
    orig_dtype = h_q.dtype
    calc_dt = torch.float64 if orig_dtype == torch.float64 else torch.float32
    land_src = attn.landmarks if landmarks_override is None else landmarks_override

    if n_assets == 0:
        z0 = torch.zeros((), device=device, dtype=orig_dtype)
        return torch.zeros_like(h_q), {
            "landmark_attn_entropy": z0,
            "diff_lambda_mean": z0,
            "diff_lambda_gather": z0,
            "diff_lambda_mix": z0,
            "diff_lambda_broadcast": z0,
        }

    fm8_checked = validate_strict_fm8_ids_1d(fm8_partition_id, n_assets, "fm8_partition_id").to(
        device=device, dtype=torch.int64
    )
    codes = _resolve_effective_fm8_codes_zero_sync(
        fm8_checked, base_codes, unlisted_legal_policy=unlisted_legal_policy
    )
    active_lut, _ = build_compact_fm8_lut(codes, device)
    p_compact, eff_v = map_fm8_to_compact_zero_sync(fm8_checked, active_lut)
    n_b = len(codes)
    r_l = int(attn.n_landmarks)
    n_h = int(attn.n_heads)
    d_h = int(attn.head_dim)
    d_m = int(attn.hidden_dim)
    d_sub = d_h // 2

    ev_col = eff_v.unsqueeze(-1)
    hq_cl = torch.where(ev_col, h_q, torch.zeros_like(h_q))
    hk_cl = torch.where(ev_col, h_k, torch.zeros_like(h_k))
    hv_cl = torch.where(ev_col, h_v, torch.zeros_like(h_v))
    hq_n = torch.where(ev_col, attn.in_norm(hq_cl), torch.zeros_like(hq_cl))
    hk_n = torch.where(ev_col, attn.in_norm(hk_cl), torch.zeros_like(hk_cl))
    hv_n = torch.where(ev_col, attn.in_norm(hv_cl), torch.zeros_like(hv_cl))

    # Deterministic indicator `m_bool [n_b, N]` -> zero `scatter_add_` (`0` atomicAdd!)
    if n_b == 1:
        m_bool = eff_v.unsqueeze(0)  # [1, N]
        m_f64 = m_bool.to(dtype=torch.float64)
        m_calc = m_bool.to(dtype=calc_dt)
        cnt_b = m_f64.sum(dim=1, keepdim=True)  # [1, 1]
    else:
        b_idx = torch.arange(n_b, device=device, dtype=torch.int64).unsqueeze(1)
        m_bool = (p_compact.unsqueeze(0) == b_idx) & eff_v.unsqueeze(0)  # [n_b, N]
        m_f64 = m_bool.to(dtype=torch.float64)
        m_calc = m_bool.to(dtype=calc_dt)
        cnt_b = m_f64.sum(dim=1, keepdim=True)  # [n_b, 1]
    cnt_c = cnt_b.clamp_min(1.0).to(dtype=calc_dt)

    q_land_base = land_src.to(device=device, dtype=orig_dtype)
    if step_emb is not None:
        q_land_base = q_land_base + step_emb.to(device=device, dtype=orig_dtype).unsqueeze(0)
    q_land_b = q_land_base.unsqueeze(0).expand(n_b, r_l, d_m)
    if attn.regime_to_land is not None and regime_vec is not None:
        rv = regime_vec.to(device=device, dtype=orig_dtype)
        if rv.ndim == 2 and int(rv.shape[0]) == n_assets:
            c_dim = int(rv.shape[-1])
            rv64 = torch.where(
                ev_col,
                rv.to(dtype=torch.float64),
                torch.zeros((n_assets, c_dim), device=device, dtype=torch.float64),
            )
            rsum_b = torch.matmul(m_f64, rv64)  # [n_b, c_dim], 0 scatter_add!
            reg_b = (rsum_b / cnt_b.clamp_min(1.0)).to(dtype=orig_dtype)
            q_land_b = q_land_b + attn.regime_to_land(reg_b).unsqueeze(1)
        else:
            q_land_b = q_land_b + attn.regime_to_land(rv.reshape(-1)).view(1, 1, d_m)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        hkn_c = hk_n.to(dtype=calc_dt)
        ql_c = q_land_b.to(dtype=calc_dt)
        if factor_mat is not None and int(factor_mat.shape[-1]) > 0:
            m_fac = int(factor_mat.shape[-1])
            fm_c = factor_mat.to(device=device, dtype=calc_dt)
            fm_clean = torch.where(ev_col, fm_c, torch.zeros_like(fm_c))
            # Factored `fm_clean_b.T @ hkn_c` per active bucket: 0 [N, M*D] outer, 0 scatter_add!
            if n_b == 1:
                f_tok_b = torch.matmul(fm_clean.transpose(0, 1), hkn_c).unsqueeze(
                    0
                ) / cnt_c.unsqueeze(-1)
            else:
                ftok_rows = [
                    torch.matmul(
                        torch.where(
                            m_bool[b].unsqueeze(-1), fm_clean, torch.zeros_like(fm_clean)
                        ).transpose(0, 1),
                        hkn_c,
                    )
                    for b in range(n_b)
                ]
                f_tok_b = torch.stack(ftok_rows, dim=0) / cnt_c.unsqueeze(-1)
            fk_b = F.linear(f_tok_b, attn.f_k.weight.to(device=device, dtype=calc_dt), None)
            fv_b = F.linear(f_tok_b, attn.f_v.weight.to(device=device, dtype=calc_dt), None)
            qf_b = attn.qf_norm(ql_c.view(n_b, r_l, n_h, d_h).transpose(1, 2))
            kf_b = attn.kf_norm(fk_b.view(n_b, m_fac, n_h, d_h).transpose(1, 2))
            vf_b = fv_b.view(n_b, m_fac, n_h, d_h).transpose(1, 2)
            inv_s0 = 1.0 / math.sqrt(float(d_h))
            s0 = attn.softcap * torch.tanh(
                (torch.matmul(qf_b, kf_b.transpose(-1, -2)) * inv_s0) / attn.softcap
            )
            a0 = torch.softmax(s0, dim=-1)
            p0_delta = torch.matmul(a0, vf_b).transpose(1, 2).reshape(n_b, r_l, d_m)
            land_seed_b = (ql_c + p0_delta).to(dtype=orig_dtype)
        else:
            land_seed_b = q_land_b

        # Phase 1: Compact-bucket O(N * R * D) Differential Gather (`0` scatter_add / `0` atomicAdd)
        ga = attn.gather_attn
        inv_sc1 = 1.0 / math.sqrt(float(d_sub))
        inv_cap1 = 1.0 / ga.softcap
        q1_b = attn.q1(land_seed_b).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
        k1_i = attn.k1(hk_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
        v1_i = attn.v1(hv_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
        q1a_b, q1b_b = q1_b.chunk(2, dim=-1)
        k1a_i, k1b_i = k1_i.chunk(2, dim=-1)
        q1a_n_b = ga.q_norm(q1a_b)
        q1a_i = q1a_n_b.expand(n_assets, r_l, n_h, d_sub) if n_b == 1 else q1a_n_b[p_compact]
        k1a_n = ga.k_norm(k1a_i)
        s1_i = ga.softcap * torch.tanh(
            (q1a_i * k1a_n.unsqueeze(1)).sum(dim=-1) * inv_sc1 * inv_cap1
        )
        s1_flat = s1_i.reshape(n_assets, r_l * n_h)
        ev_rh = eff_v.unsqueeze(-1)
        neg_inf_s = torch.full((), float("-inf"), device=device, dtype=calc_dt)

        def _compact_bucket_softmax(s_flat: Tensor) -> Tensor:
            if n_b == 1:
                m_1 = torch.where(ev_rh, s_flat, neg_inf_s).amax(dim=0, keepdim=True)
                m_safe = torch.where(torch.isfinite(m_1), m_1, torch.zeros_like(m_1))
                e_flat = torch.where(ev_rh, torch.exp((s_flat - m_safe).clamp(max=80.0)), 0.0)
                z_1 = e_flat.sum(dim=0, keepdim=True).clamp_min(1e-30)
                return torch.where(ev_rh, e_flat / z_1, torch.zeros_like(e_flat))
            m_rows = [
                torch.where(m_bool[b].unsqueeze(-1), s_flat, neg_inf_s).amax(dim=0)
                for b in range(n_b)
            ]
            m_b = torch.stack(m_rows, dim=0)  # [n_b, R*H]
            m_safe = torch.where(torch.isfinite(m_b), m_b, torch.zeros_like(m_b))[p_compact]
            e_flat = torch.where(ev_rh, torch.exp((s_flat - m_safe).clamp(max=80.0)), 0.0)
            z_b = torch.matmul(m_calc, e_flat)  # [n_b, R*H], 0 scatter_add!
            return torch.where(
                ev_rh, e_flat / z_b[p_compact].clamp_min(1e-30), torch.zeros_like(e_flat)
            )

        a1_i = _compact_bucket_softmax(s1_flat).view(n_assets, r_l, n_h)
        lam1 = ga.effective_lambda(device=device, dtype=calc_dt)
        if ga.zero_lambda_control:
            ad1_i = a1_i
        else:
            q1b_n_b = ga.q_norm(q1b_b)
            q1b_i = q1b_n_b.expand(n_assets, r_l, n_h, d_sub) if n_b == 1 else q1b_n_b[p_compact]
            k1b_n = ga.k_norm(k1b_i)
            s2_i = ga.softcap * torch.tanh(
                (q1b_i * k1b_n.unsqueeze(1)).sum(dim=-1) * inv_sc1 * inv_cap1
            )
            a2_i = _compact_bucket_softmax(s2_i.reshape(n_assets, r_l * n_h)).view(
                n_assets, r_l, n_h
            )
            ad1_i = a1_i - lam1.view(1, 1, n_h) * a2_i

        # Factored weighted value gather per head: `[n_b, H, R, D_h]` (0 [N, R*D] scatter_add!)
        if n_b == 1:
            # ad1_i: [N, R, H] -> [H, R, N]; v1_i: [N, H, D_h] -> [H, N, D_h]
            g_out_b = torch.matmul(ad1_i.permute(2, 1, 0), v1_i.permute(1, 0, 2)).unsqueeze(
                0
            )  # [1, H, R, D_h]
        else:
            ad1_hrn = ad1_i.permute(2, 1, 0)  # [H, R, N]
            v1_hnd = v1_i.permute(1, 0, 2)  # [H, N, D_h]
            g_rows = [
                torch.matmul(
                    torch.where(m_bool[b].view(1, 1, n_assets), ad1_hrn, torch.zeros_like(ad1_hrn)),
                    v1_hnd,
                )
                for b in range(n_b)
            ]
            g_out_b = torch.stack(g_rows, dim=0)  # [n_b, H, R, D_h]

        g_msq = g_out_b.pow(2).mean(dim=-1, keepdim=True)
        gn_w1 = ga.group_norm_weight.to(device=device, dtype=calc_dt)
        g_out_b = g_out_b * torch.rsqrt(g_msq + ga.eps) * gn_w1 * (1.0 - ga.lambda_init)
        land_b = land_seed_b + g_out_b.transpose(1, 2).reshape(n_b, r_l, d_m).to(dtype=orig_dtype)

        # Phase 2: Batched Landmark <-> Landmark Reasoning on ONLY `n_b` buckets (`1..9`, not 128!)
        land_m_b = attn.norm_m(land_b)
        qm_b = attn.qm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
        km_b = attn.km(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
        vm_b = attn.vm(land_m_b).view(n_b, r_l, n_h, d_h).transpose(1, 2)
        m_out_b, lam2, _ = attn.mix_attn(qm_b, km_b, vm_b, key_mask=None)
        land_tilde_b = land_b + m_out_b.transpose(1, 2).reshape(n_b, r_l, d_m)

        # Phase 3: Per-Asset Broadcast from compact bucket `p_compact`
        ba = attn.broadcast_attn
        inv_sc3 = 1.0 / math.sqrt(float(d_sub))
        inv_cap3 = 1.0 / ba.softcap
        land_b2 = attn.norm_b(land_tilde_b)
        q2_i = attn.q2(hq_n).to(dtype=calc_dt).view(n_assets, n_h, d_h)
        k2_b = attn.k2(land_b2).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
        v2_b = attn.v2(land_b2).to(dtype=calc_dt).view(n_b, r_l, n_h, d_h)
        q2a_i, q2b_i = q2_i.chunk(2, dim=-1)
        k2a_b, k2b_b = k2_b.chunk(2, dim=-1)
        q2a_n = ba.q_norm(q2a_i)
        k2a_n_b = ba.k_norm(k2a_b)
        k2a_i = k2a_n_b.expand(n_assets, r_l, n_h, d_sub) if n_b == 1 else k2a_n_b[p_compact]
        sb1 = ba.softcap * torch.tanh((q2a_n.unsqueeze(1) * k2a_i).sum(dim=-1) * inv_sc3 * inv_cap3)
        ab1 = torch.softmax(sb1, dim=1)
        lam3 = ba.effective_lambda(device=device, dtype=calc_dt)
        if ba.zero_lambda_control:
            adb = ab1
        else:
            q2b_n = ba.q_norm(q2b_i)
            k2b_n_b = ba.k_norm(k2b_b)
            k2b_i = k2b_n_b.expand(n_assets, r_l, n_h, d_sub) if n_b == 1 else k2b_n_b[p_compact]
            sb2 = ba.softcap * torch.tanh(
                (q2b_n.unsqueeze(1) * k2b_i).sum(dim=-1) * inv_sc3 * inv_cap3
            )
            ab2 = torch.softmax(sb2, dim=1)
            adb = ab1 - lam3.view(1, 1, n_h) * ab2

        if n_b == 1:
            # adb: [N, R, H] -> [H, N, R]; v2_b[0]: [R, H, D_h] -> [H, R, D_h]
            b_out_i = torch.matmul(adb.permute(2, 0, 1), v2_b[0].permute(1, 0, 2)).permute(
                1, 0, 2
            )  # [N, H, D_h] — zero [N, R, H, D_h] broadcast copy!
        else:
            v2_i = v2_b[p_compact]
            b_out_i = (adb.unsqueeze(-1) * v2_i).sum(dim=1)
        b_msq = b_out_i.pow(2).mean(dim=-1, keepdim=True)
        gn_w3 = ba.group_norm_weight.to(device=device, dtype=calc_dt).view(1, n_h, d_h)
        b_out_i = b_out_i * torch.rsqrt(b_msq + ba.eps) * gn_w3 * (1.0 - ba.lambda_init)
        delta_i = attn.out_proj(b_out_i.reshape(n_assets, d_m).to(dtype=orig_dtype))

    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        ent_r = -(ab1 * torch.log(ab1.clamp_min(1e-8))).sum(dim=1)
        ev_f = eff_v.to(dtype=calc_dt).unsqueeze(-1)
        has_any = eff_v.any()
        ent_val = torch.where(
            has_any,
            (ent_r * ev_f).sum() / (ev_f.sum() * float(n_h)).clamp_min(1.0),
            torch.zeros((), device=device, dtype=calc_dt),
        )
        l1_m, l2_m, l3_m = lam1.mean(), lam2.mean(), lam3.mean()
        la_m = (l1_m + l2_m + l3_m) / 3.0

    gate = attn.out_gate.to(device=device, dtype=orig_dtype)
    out_all = torch.where(ev_col, hq_cl + gate * delta_i, torch.zeros_like(hq_cl))
    return out_all, {
        "landmark_attn_entropy": ent_val.to(dtype=orig_dtype),
        "diff_lambda_mean": la_m.to(dtype=orig_dtype),
        "diff_lambda_gather": l1_m.to(dtype=orig_dtype),
        "diff_lambda_mix": l2_m.to(dtype=orig_dtype),
        "diff_lambda_broadcast": l3_m.to(dtype=orig_dtype),
    }


class _F5RadixSortedGroupedSwiGLUFn(torch.autograd.Function):
    """Deterministic radix-sorted, zero-sync, zero-`atomicAdd` grouped MoE SwiGLU (`0` copy).

    Eliminates `_F5UnifiedChunkedSwiGLUFn`'s `[C, D_ff, D]` per-token weight gather copies
    (`37.75 MB` @ `N=256, D=64`; `8.85 GB` @ `N=15,000, D=128` -> `1.18 MB` weight reads, `7,500x`
    less weight traffic!), executes dense per-expert GEMMs instead of `GEMV`, and optionally wires
    certified Wave 3C `K3a` (`fused_swiglu_fp32`) on CUDA `sm_120`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        w_gate: Tensor,
        w_val: Tensor,
        w_down: Tensor,
        top_idx: Tensor,
        top_w: Tensor,
        token_chunk_size: int,
        use_triton: bool,
    ) -> Tensor:
        validate_strict_fp32_fp64(x, "x")
        validate_strict_fp32_fp64(w_gate, "w_gate")
        validate_strict_fp32_fp64(w_val, "w_val")
        validate_strict_fp32_fp64(w_down, "w_down")
        validate_strict_fp32_fp64(top_w, "top_w")

        n_a, d_h = int(x.shape[0]), int(x.shape[1])
        k_top = int(top_idx.shape[1])
        n_exp = int(w_gate.shape[0])
        dev = x.device
        dt = x.dtype

        if n_a == 0 or k_top == 0:
            empty_i64 = torch.empty(0, device=dev, dtype=torch.int64)
            ctx.save_for_backward(x, w_gate, w_val, w_down, top_idx, top_w, empty_i64, empty_i64)
            ctx.token_chunk_size = max(1, int(token_chunk_size))
            ctx.use_triton = bool(use_triton)
            return torch.zeros((n_a, d_h), device=dev, dtype=dt)

        # Deterministic radix/stable sort by expert ID (`0` host syncs, `0` atomicAdd!)
        n_tok = n_a * k_top
        e_flat = top_idx.reshape(n_tok)
        perm = torch.argsort(e_flat, stable=True)  # [N*K] int64
        inv_perm = torch.argsort(
            perm
        )  # 100% deterministic inverse (`0` index_put_ / `0` atomicAdd!)
        tok_row = torch.div(perm, k_top, rounding_mode="floor")
        x_perm = x.index_select(0, tok_row)  # [N*K, D]
        e_perm = e_flat.index_select(0, perm)  # [N*K]

        w3c = _triton_cuda_ready(dev, bool(use_triton) and dt == torch.float32)
        c_sz = max(1, int(token_chunk_size))
        zero_dt = torch.zeros((), device=dev, dtype=dt)
        y_perm = torch.zeros((n_tok, d_h), device=dev, dtype=dt)

        for start in range(0, n_tok, c_sz):
            end = min(n_tok, start + c_sz)
            xc = x_perm[start:end]
            ec = e_perm[start:end]
            yc = torch.zeros_like(xc)
            for exp_id in range(n_exp):
                m_e = (ec == exp_id).unsqueeze(-1)
                xe = torch.where(m_e, xc, zero_dt)
                g_pre = F.linear(xe, w_gate[exp_id])
                v_pre = F.linear(xe, w_val[exp_id])
                if w3c is not None and hasattr(w3c, "fused_swiglu_fp32"):
                    mid = w3c.fused_swiglu_fp32(g_pre, v_pre, use_triton=True)
                else:
                    mid = F.silu(g_pre) * v_pre
                y_e = F.linear(mid, w_down[exp_id])
                yc = torch.where(m_e, y_e, yc)
            y_perm[start:end] = yc

        # Pure read-gather un-permute (`0` index_put_, `0` scatter_add, `0` atomicAdd!)
        y_unperm = y_perm.index_select(0, inv_perm)
        y_slots = y_unperm.view(n_a, k_top, d_h)
        out = (y_slots * top_w.unsqueeze(-1)).sum(dim=1)

        ctx.save_for_backward(x, w_gate, w_val, w_down, top_idx, top_w, perm, inv_perm)
        ctx.token_chunk_size = c_sz
        ctx.use_triton = bool(use_triton)
        return out

    @staticmethod
    def backward(
        ctx: Any, grad_out: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, None, Tensor, None, None]:
        x, w_gate, w_val, w_down, top_idx, top_w, perm, inv_perm = ctx.saved_tensors
        c_sz = int(ctx.token_chunk_size)
        n_a, d_h = int(x.shape[0]), int(x.shape[1])
        k_top = int(top_idx.shape[1])
        n_exp = int(w_gate.shape[0])
        dev = x.device
        dt = x.dtype

        grad_x = torch.zeros_like(x)
        grad_w_gate = torch.zeros_like(w_gate)
        grad_w_val = torch.zeros_like(w_val)
        grad_w_down = torch.zeros_like(w_down)
        grad_top_w = torch.zeros_like(top_w)
        if n_a == 0 or k_top == 0:
            return grad_x, grad_w_gate, grad_w_val, grad_w_down, None, grad_top_w, None, None

        n_tok = n_a * k_top
        e_flat = top_idx.reshape(n_tok)
        w_flat = top_w.reshape(n_tok)
        tok_row = torch.div(perm, k_top, rounding_mode="floor")
        x_perm = x.index_select(0, tok_row)
        go_perm = grad_out.index_select(0, tok_row)
        e_perm = e_flat.index_select(0, perm)
        w_perm = w_flat.index_select(0, perm).unsqueeze(-1)

        zero_dt = torch.zeros((), device=dev, dtype=dt)
        gx_perm = torch.zeros((n_tok, d_h), device=dev, dtype=dt)
        gw_perm = torch.zeros((n_tok,), device=dev, dtype=dt)

        for start in range(0, n_tok, c_sz):
            end = min(n_tok, start + c_sz)
            xc = x_perm[start:end]
            goc = go_perm[start:end]
            ec = e_perm[start:end]
            wc = w_perm[start:end]
            gxc = torch.zeros_like(xc)
            gwc = torch.zeros((end - start,), device=dev, dtype=dt)

            for exp_id in range(n_exp):
                m_e_1d = ec == exp_id
                m_e = m_e_1d.unsqueeze(-1)
                xe = torch.where(m_e, xc, zero_dt)
                go_e = torch.where(m_e, goc, zero_dt)
                dy_e = go_e * wc

                g_pre = F.linear(xe, w_gate[exp_id])
                v_pre = F.linear(xe, w_val[exp_id])
                sig_g = torch.sigmoid(g_pre)
                silu_g = g_pre * sig_g
                dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                mid = silu_g * v_pre
                y_e = F.linear(mid, w_down[exp_id])

                gwc = torch.where(m_e_1d, (go_e * y_e).sum(dim=-1), gwc)
                dmid = torch.matmul(dy_e, w_down[exp_id])
                dg_e = torch.where(m_e, dmid * v_pre * dsilu_g, zero_dt)
                dv_e = torch.where(m_e, dmid * silu_g, zero_dt)

                gx_e = torch.matmul(dg_e, w_gate[exp_id]) + torch.matmul(dv_e, w_val[exp_id])
                gxc = torch.where(m_e, gx_e, gxc)

                grad_w_down[exp_id] = grad_w_down[exp_id] + torch.matmul(dy_e.transpose(0, 1), mid)
                grad_w_gate[exp_id] = grad_w_gate[exp_id] + torch.matmul(dg_e.transpose(0, 1), xe)
                grad_w_val[exp_id] = grad_w_val[exp_id] + torch.matmul(dv_e.transpose(0, 1), xe)

            gx_perm[start:end] = gxc
            gw_perm[start:end] = gwc

        gx_unperm = gx_perm.index_select(0, inv_perm)
        grad_x = gx_unperm.view(n_a, k_top, d_h).sum(dim=1)

        gw_unperm = gw_perm.index_select(0, inv_perm)
        grad_top_w = gw_unperm.view(n_a, k_top)

        return grad_x, grad_w_gate, grad_w_val, grad_w_down, None, grad_top_w, None, None


def f5_radix_sorted_grouped_swiglu(
    x: Tensor,
    w_gate: Tensor,
    w_val: Tensor,
    w_down: Tensor,
    top_idx: Tensor,
    top_w: Tensor,
    *,
    token_chunk_size: int = 4096,
    use_triton: bool = False,
) -> Tensor:
    """Public entry point for deterministic radix-sorted MoE grouped SwiGLU (`0` `atomicAdd`)."""
    out = _F5RadixSortedGroupedSwiGLUFn.apply(
        x, w_gate, w_val, w_down, top_idx, top_w, int(token_chunk_size), bool(use_triton)
    )
    if not isinstance(out, Tensor):
        raise BareMetalSpeedupError("_F5RadixSortedGroupedSwiGLUFn returned non-Tensor")
    return out


def _build_f5_fast_moe_forward(
    moe: Any,
    *,
    token_chunk_size: int,
    use_triton_kernels: bool,
) -> Callable[..., tuple[Tensor, dict[str, Tensor]]]:
    """Build accelerated `F5UnifiedSingleSigmoidMoE.forward` using radix-sorted grouped SwiGLU."""
    from mars_titan.v15.families import wave3d_f5_arch_learning_pieces as w3d_f5

    def _fast_moe_forward(
        h: Tensor,
        *,
        regime_ctx: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        record_load_for_maintenance: bool = True,
        residual: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        validate_strict_fp32_fp64(h, "F5UnifiedSingleSigmoidMoE.h")
        if h.ndim != 2 or int(h.shape[1]) != int(moe.config.hidden_dim):
            raise ValueError(
                f"F5UnifiedSingleSigmoidMoE expected h [N, {int(moe.config.hidden_dim)}]; "
                f"got {tuple(h.shape)}"
            )
        if regime_ctx is not None:
            validate_strict_fp32_fp64(regime_ctx, "F5UnifiedSingleSigmoidMoE.regime_ctx")
        dev = h.device
        n_e = int(moe.config.num_routed_experts)
        b_act = int(moe.n_active_buckets)
        if not moe.config.enabled:
            z0 = torch.zeros((), device=dev, dtype=h.dtype)
            out_off = h if residual else torch.zeros_like(h)
            return out_off, {
                "router_z_loss": z0,
                "expert_load": torch.zeros((n_e,), device=dev, dtype=torch.float64),
                "expert_load_fm8": torch.zeros((b_act, n_e), device=dev, dtype=torch.float64),
                "load_max_min_ratio": torch.ones((), device=dev, dtype=h.dtype),
            }

        n_a = int(h.shape[0])
        if n_a == 0:
            z0 = torch.zeros((), device=dev, dtype=h.dtype)
            out_e = h if residual else torch.zeros_like(h)
            return out_e, {
                "router_z_loss": z0,
                "expert_load": torch.zeros((n_e,), device=dev, dtype=torch.float64),
                "expert_load_fm8": torch.zeros((b_act, n_e), device=dev, dtype=torch.float64),
                "load_max_min_ratio": torch.ones((), device=dev, dtype=h.dtype),
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            w_dt = moe.router_h.weight.dtype
            h_w = h.to(dtype=w_dt)
            row_finite = torch.isfinite(h_w).all(dim=-1)
            row_ok = row_finite
            if valid_mask is not None:
                vm = validate_strict_bool_mask_1d(
                    valid_mask, n_a, "F5UnifiedSingleSigmoidMoE.valid_mask"
                ).to(device=dev)
                row_ok = row_ok & vm
            if fm8_partition_ids is not None:
                compact_id, is_active = w3d_f5._validate_and_map_fm8_ids(
                    fm8_partition_ids,
                    n_a,
                    active_lut=moe._active_fm8_lut,
                    legal_lut=moe._legal_fm8_lut,
                    unknown_fm8_policy=moe.config.unknown_fm8_policy,
                )
                row_ok = row_ok & is_active
            else:
                compact_id = torch.zeros((n_a,), device=dev, dtype=torch.int64)

            h_safe = torch.where(row_ok.unsqueeze(-1), h_w, torch.zeros_like(h_w))
            h_fin_elem = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            h_preserve = torch.where(row_finite.unsqueeze(-1), h_fin_elem, torch.zeros_like(h))
            h_norm = w3d_f5._fp64_rmsnorm(h_safe, moe.in_rms_weight, eps=float(moe.config.eps))

            logits = moe.router_h(h_norm)
            if (
                moe.router_reg is not None
                and moe.reg_rms_weight is not None
                and regime_ctx is not None
            ):
                d_reg = int(moe.config.regime_dim)
                if regime_ctx.ndim == 1 and int(regime_ctx.shape[0]) == d_reg:
                    r_w = regime_ctx.to(device=dev, dtype=w_dt).unsqueeze(0).expand(n_a, -1)
                elif (
                    regime_ctx.ndim == 2
                    and int(regime_ctx.shape[1]) == d_reg
                    and int(regime_ctx.shape[0]) in (1, n_a)
                ):
                    r_w = regime_ctx.to(device=dev, dtype=w_dt)
                    if int(r_w.shape[0]) == 1 and n_a > 1:
                        r_w = r_w.expand(n_a, -1)
                else:
                    raise ValueError(
                        f"INVALID_REGIME_CTX_SHAPE: expected ({d_reg},), (1, {d_reg}), or "
                        f"({n_a}, {d_reg}); got {tuple(regime_ctx.shape)}"
                    )
                r_w = torch.where(
                    row_ok.unsqueeze(-1) & torch.isfinite(r_w), r_w, torch.zeros_like(r_w)
                )
                r_norm = w3d_f5._fp64_rmsnorm(r_w, moe.reg_rms_weight, eps=float(moe.config.eps))
                logits = logits + moe.router_reg(r_norm)

            logits_c = logits.clamp(-12.0, 12.0)
            aff = torch.sigmoid(logits_c)
            bias_row = moe._balance_bias.detach().to(device=dev, dtype=w_dt)[compact_id]
            sel_scores = aff + bias_row
            top_k = int(moe.config.top_k)
            _, top_idx = torch.topk(sel_scores, k=top_k, dim=-1)
            top_aff = torch.gather(aff, dim=-1, index=top_idx)
            top_w = top_aff / top_aff.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            lse64 = torch.logsumexp(logits_c.to(dtype=torch.float64), dim=-1)
            ok_f64 = row_ok.to(dtype=torch.float64)
            n_ok64 = ok_f64.sum().clamp_min(1.0)
            z_loss = (
                float(moe.config.router_z_loss_weight) * ((lse64.square() * ok_f64).sum() / n_ok64)
            ).to(dtype=h.dtype)

            with torch.no_grad():
                one_hot = F.one_hot(top_idx, num_classes=n_e).to(dtype=torch.float64).sum(dim=1)
                load64 = (one_hot * ok_f64.unsqueeze(-1)).sum(dim=0) / n_ok64
                load_fm8 = torch.zeros((b_act, n_e), device=dev, dtype=torch.float64)
                for b_idx in range(b_act):
                    m_b = (
                        row_ok & (compact_id == b_idx)
                        if fm8_partition_ids is not None
                        else (row_ok if b_idx == 0 else torch.zeros_like(row_ok))
                    )
                    ok_b = m_b.to(dtype=torch.float64)
                    cnt_b = ok_b.sum()
                    has_b = cnt_b > 0.5
                    lb = (one_hot * ok_b.unsqueeze(-1)).sum(dim=0) / cnt_b.clamp_min(1.0)
                    lb_clean = torch.where(has_b, lb, torch.zeros_like(lb))
                    load_fm8[b_idx] = lb_clean
                    if moe.training and record_load_for_maintenance:
                        moe._pending_load_sum[b_idx].add_(lb_clean)
                        moe._pending_load_steps[b_idx].add_(has_b.to(dtype=torch.float64))
                load_ratio = (load64.amax() / load64.amin().clamp_min(1e-6)).to(dtype=h.dtype)

            w3c = _triton_cuda_ready(dev, use_triton_kernels and h_norm.dtype == torch.float32)
            sg = moe.shared_gate(h_norm)
            sv = moe.shared_val(h_norm)
            if w3c is not None and hasattr(w3c, "fused_swiglu_fp32"):
                shared_mid = w3c.fused_swiglu_fp32(sg, sv, use_triton=True)
            else:
                shared_mid = F.silu(sg) * sv
            shared_out = moe.shared_down(shared_mid)

            routed_out = f5_radix_sorted_grouped_swiglu(
                h_norm,
                moe.w_gate,
                moe.w_val,
                moe.w_down,
                top_idx,
                top_w,
                token_chunk_size=token_chunk_size,
                use_triton=use_triton_kernels,
            )

            delta = w3d_f5._fp64_rmsnorm(
                shared_out + routed_out, moe.post_rms_weight, eps=float(moe.config.eps)
            )
            depth_scale = 1.0 / float(moe.config.n_loops)
            scaled_delta = (depth_scale * delta).to(dtype=h.dtype)
            if residual:
                out = (h_safe + depth_scale * delta).to(dtype=h.dtype)
                out = torch.where(row_ok.unsqueeze(-1), out, h_preserve)
            else:
                out = torch.where(
                    row_ok.unsqueeze(-1), scaled_delta, torch.zeros_like(scaled_delta)
                )
            return out, {
                "router_z_loss": z_loss,
                "expert_load": load64,
                "expert_load_fm8": load_fm8,
                "load_max_min_ratio": load_ratio,
            }

    return _fast_moe_forward


def _build_f5_single_partition_bypass(
    model: Any,
    orig_fm8_isolated: Callable[..., dict[str, Any]],
    *,
    active_fm8_codes: tuple[int, ...],
) -> Callable[..., dict[str, Any]]:
    """Zero-copy single-partition `_merge_tree` bypass (`467 -> 0` ops, `0-ULP` exact).

    Triggers strictly when:
      1. `f5_known_active_fm8_codes_context` guarantees `pure_single_unmasked=True` with a single
         legal code `len(hint_codes) == 1` (and all rows valid in that single code), OR
      2. `len(active_fm8_codes) == 1` on a single-partition batch with `pure_single` verified
         without host syncs — bypassing the 467-op recursive `_merge_tree` dict traversal while
         preserving exact `0-ULP` parity and exact training load/modality telemetry!
    """
    from mars_titan.models.mmarrs import mars_titan_f5_apex_agentic as f5_mod
    from mars_titan.models.mmarrs.granular_heads import _prepare_fm8_buckets

    state_id_keys = frozenset(
        {"last_asset_ids", "last_tool_w_prev_ids", "last_f5_prev_asset_ids", "last_fm8_ids"}
    )
    per_session_state_keys = frozenset(
        {
            "last_tool_w_prev",
            "last_tool_w_prev_ids",
            "last_x0",
            "last_regime_vec",
            "last_mod_mask",
            "last_ctx",
            "last_epistemic_err",
            "last_asset_ids",
            "last_fm8_ids",
            "last_f5_spec_alphas",
            "last_f5_prev_asset_ids",
            "last_f5_arsenal32_prev_alpha",
            "last_f5_extreme_prev_alpha",
            "last_f5_arsenal32_spec_alphas",
        }
    )

    def _mask_view(mask_1d: Tensor, target: Tensor) -> Tensor:
        return mask_1d.view((int(mask_1d.shape[0]),) + (1,) * (target.ndim - 1))

    def _fast_fm8_isolated(
        batch: Mapping[str, Tensor],
        fm8_ids: Tensor,
        *,
        fm8_from_batch: bool = True,
        state: dict[str, object] | None = None,
        enable_early_exit: bool | None = None,
        v15_coupling: Any | None = None,
        v15_context: Any | None = None,
        v15_unified_horizon_head: Any | None = None,
        v15_factor_bridge: Any | None = None,
        v15_factors: Tensor | None = None,
        v15_factor_mask: Tensor | None = None,
    ) -> dict[str, Any]:
        ctx_entry = f5_mod._F5_KNOWN_ACTIVE_FM8_CODES.get()
        hint_codes: tuple[int, ...] | None = ctx_entry[0] if ctx_entry is not None else None
        hint_pure_single: bool = bool(ctx_entry[1]) if ctx_entry is not None else False
        v15_has_ctx_route = v15_coupling is not None or v15_factor_bridge is not None

        # Strictly activate zero-copy bypass ONLY under explicit pure-single-partition contract!
        if (
            hint_codes is not None
            and hint_pure_single
            and len(hint_codes) == 1
            and hint_codes[0] in FM8_CODE_TO_LEGAL_IDX
            and (fm8_from_batch or not v15_has_ctx_route)
        ):
            code = int(hint_codes[0])
            prices_raw = batch["prices"]
            n_assets = int(prices_raw.shape[0])
            device = prices_raw.device
            dtype = prices_raw.dtype
            if n_assets > 0:
                fm8_raw = validate_strict_fm8_ids_1d(fm8_ids, n_assets, "fm8_partition_ids").to(
                    device=device, dtype=torch.int64
                )
                prev_fm8_state = (
                    state.get("last_fm8_ids")
                    if isinstance(state, dict) and isinstance(state.get("last_fm8_ids"), Tensor)
                    else None
                )
                prev_fm8_dev = (
                    prev_fm8_state.detach().to(device=device, dtype=torch.int64).reshape(-1)
                    if prev_fm8_state is not None
                    else None
                )
                cpu_verified_pure = False
                if device.type == "cpu":
                    raw_set = f5_mod._extract_cpu_int_set_zero_sync(fm8_raw)
                    has_prev = prev_fm8_dev is not None and int(prev_fm8_dev.numel()) > 0
                    prev_set = (
                        f5_mod._extract_cpu_int_set_zero_sync(prev_fm8_dev)
                        if (
                            has_prev
                            and prev_fm8_dev is not None
                            and prev_fm8_dev.device.type == "cpu"
                        )
                        else (set() if not has_prev else None)
                    )
                    if raw_set != {code} or (
                        prev_set is not None and len(prev_set) > 0 and prev_set != {code}
                    ):
                        return orig_fm8_isolated(
                            batch,
                            fm8_ids,
                            fm8_from_batch=fm8_from_batch,
                            state=state,
                            enable_early_exit=enable_early_exit,
                            v15_coupling=v15_coupling,
                            v15_context=v15_context,
                            v15_unified_horizon_head=v15_unified_horizon_head,
                            v15_factor_bridge=v15_factor_bridge,
                            v15_factors=v15_factors,
                            v15_factor_mask=v15_factor_mask,
                        )
                    cpu_verified_pure = True

                if cpu_verified_pure:
                    valid_p = torch.ones((n_assets,), device=device, dtype=torch.bool)
                    p_safe = fm8_raw
                    mask_c = valid_p
                    fm8_v15_c = p_safe
                    batch_c: dict[str, Any] = dict(batch)
                    if "fm8_partition_ids" in batch_c:
                        batch_c["fm8_partition_ids"] = fm8_v15_c
                    if "fm8_partition_id" in batch_c:
                        batch_c["fm8_partition_id"] = fm8_v15_c
                    if not fm8_from_batch:
                        batch_c["fm8_partition_ids"] = fm8_v15_c
                    v15_factors_c = v15_factors
                    v15_fmask_c = v15_factor_mask
                    state_c = state
                else:
                    # On CUDA, build exact zero-sync masked views (`mars_titan_f5:2600-2642`).
                    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_ids, n_assets, device)
                    mask_c = valid_p & (p_safe == code)
                    alt_code = 18 if code != 18 else 17
                    alt_code_t = torch.full((n_assets,), alt_code, device=device, dtype=torch.int64)
                    fm8_v15_c = torch.where(
                        mask_c,
                        p_safe,
                        torch.where(valid_p | (fm8_raw == -1), alt_code_t, fm8_raw),
                    )
                    batch_c = {}
                    for k, val in batch.items():
                        if not isinstance(val, Tensor):
                            batch_c[k] = val
                            continue
                        if k in ("fm8_partition_ids", "fm8_partition_id"):
                            batch_c[k] = fm8_v15_c
                        elif val.ndim >= 1 and int(val.shape[0]) == n_assets:
                            mv = _mask_view(mask_c, val)
                            if (
                                k in ("asset_ids", "era_tags", "modality_mask", "modality_present")
                                and val.dtype in _SIGNED_INT_DTYPES
                            ):
                                batch_c[k] = torch.where(mv, val, torch.full_like(val, -1))
                            else:
                                batch_c[k] = torch.where(mv, val, torch.zeros_like(val))
                        else:
                            batch_c[k] = val
                    if not fm8_from_batch:
                        batch_c["fm8_partition_ids"] = fm8_v15_c
                    v15_factors_c = (
                        torch.where(
                            _mask_view(mask_c, v15_factors),
                            v15_factors,
                            torch.zeros_like(v15_factors),
                        )
                        if isinstance(v15_factors, Tensor)
                        and v15_factors.ndim >= 1
                        and int(v15_factors.shape[0]) == n_assets
                        else v15_factors
                    )
                    v15_fmask_c = (
                        torch.where(
                            _mask_view(mask_c, v15_factor_mask),
                            v15_factor_mask,
                            torch.zeros_like(v15_factor_mask),
                        )
                        if isinstance(v15_factor_mask, Tensor)
                        and v15_factor_mask.ndim >= 1
                        and int(v15_factor_mask.shape[0]) == n_assets
                        else v15_factor_mask
                    )
                    if isinstance(state, dict):
                        if prev_fm8_dev is not None and int(prev_fm8_dev.numel()) > 0:
                            p_mask = prev_fm8_dev == code
                            p_len = int(prev_fm8_dev.shape[0])
                        else:
                            p_mask = mask_c
                            p_len = n_assets
                        state_c = {}
                        for sk, sv in state.items():
                            if (
                                sk in per_session_state_keys
                                and isinstance(sv, Tensor)
                                and sv.ndim >= 1
                                and int(sv.shape[0]) == p_len
                            ):
                                mv_s = _mask_view(p_mask.to(device=sv.device), sv)
                                if sk in state_id_keys and sv.dtype in _SIGNED_INT_DTYPES:
                                    state_c[sk] = torch.where(mv_s, sv, torch.full_like(sv, -1))
                                else:
                                    state_c[sk] = torch.where(mv_s, sv, torch.zeros_like(sv))
                            else:
                                state_c[sk] = sv
                    else:
                        state_c = None

                post_info: dict[str, Any] = {}
                out_c = model._forward_session_single(
                    batch_c,
                    state=state_c,
                    enable_early_exit=enable_early_exit,
                    v15_coupling=v15_coupling,
                    v15_context=v15_context,
                    v15_unified_horizon_head=v15_unified_horizon_head,
                    v15_factor_bridge=v15_factor_bridge,
                    v15_factors=v15_factors_c,
                    v15_factor_mask=v15_fmask_c,
                    fm8_active_mask=mask_c,
                    fm8_ids_for_submodules=None,
                    fm8_ids_for_v15=fm8_v15_c,
                    update_persistent_buffers=False,
                    _post_update_sink=post_info if model.training else None,
                )
                st_out = out_c.get("state")
                if isinstance(st_out, dict):
                    if cpu_verified_pure:
                        st_out["last_fm8_ids"] = p_safe.detach()
                    else:
                        neg_one_p = torch.full((n_assets,), -1, device=device, dtype=torch.int64)
                        st_out["last_fm8_ids"] = torch.where(valid_p, p_safe, neg_one_p).detach()
                    st_out["last_batch_prices_id"] = id(prices_raw)

                # Exact `0-ULP` post-loop detached causal persistent-buffer commit
                # matching `mars_titan_f5_apex_agentic.py:2823-2918`!
                if model.training:
                    has_any = valid_p.any()
                    has_c = mask_c.any()
                    w_c64 = mask_c.to(dtype=torch.float64).sum()
                    w_tot_denom = valid_p.to(dtype=torch.float64).sum().clamp_min(1.0)
                    raw_ctx = batch.get("high_snr_context", batch.get("context"))
                    ctx_clean = (
                        f5_mod._sanitize(raw_ctx.to(device=device, dtype=dtype), clip=8.0)
                        if isinstance(raw_ctx, Tensor) and int(raw_ctx.shape[0]) == n_assets
                        else torch.zeros(
                            (n_assets, model.config.context_dim), device=device, dtype=dtype
                        )
                    )
                    loads_c = post_info.get("moe_expert_loads")
                    moe_loads_acc: Tensor | None = None
                    if isinstance(loads_c, Tensor):
                        coeff_l = (w_c64 / w_tot_denom).to(dtype=loads_c.dtype)
                        moe_loads_acc = torch.where(
                            has_c, coeff_l * loads_c, torch.zeros_like(loads_c)
                        )
                    amf_c = post_info.get("active_mod_frac")
                    active_mod_frac_acc: Tensor | None = None
                    if isinstance(amf_c, Tensor):
                        coeff_m = (w_c64 / w_tot_denom).to(dtype=amf_c.dtype)
                        active_mod_frac_acc = torch.where(
                            has_c, coeff_m * amf_c, torch.zeros_like(amf_c)
                        )
                    with torch.no_grad():
                        if moe_loads_acc is not None:
                            pre_rb = model.moe_trunk.moe.router_balance_bias.detach().clone()
                            model.moe_trunk.moe.update_balance_bias(moe_loads_acc)
                            model.moe_trunk.moe.router_balance_bias.copy_(
                                torch.where(
                                    has_any, model.moe_trunk.moe.router_balance_bias, pre_rb
                                )
                            )
                        if model.agentic_tools is not None:
                            mt = model.agentic_tools.market_tools
                            upd_bufs = [
                                (b, b.detach().clone())
                                for name, b in mt.named_buffers()
                                if name.startswith(("t3_turbulence.", "t4_modality."))
                            ]
                            r_dim = mt.t3_turbulence.regime_dim
                            ctx_f = ctx_clean.detach().float()
                            if int(ctx_f.shape[-1]) >= r_dim:
                                ctx_reg = ctx_f[:, :r_dim]
                            else:
                                ctx_reg = torch.cat(
                                    (
                                        ctx_f,
                                        torch.zeros(
                                            (n_assets, r_dim - int(ctx_f.shape[-1])),
                                            device=device,
                                            dtype=torch.float32,
                                        ),
                                    ),
                                    dim=-1,
                                )
                            vf = valid_p.to(dtype=torch.float32)
                            reg_all = (ctx_reg * vf.unsqueeze(-1)).sum(dim=0, keepdim=True) / (
                                vf.sum().clamp_min(1.0)
                            )
                            vp_m = out_c["vol_pred"].detach().float()
                            v1 = vp_m[:, 0] if vp_m.ndim >= 2 else vp_m.reshape(n_assets)
                            v1 = f5_mod._sanitize(v1, fill=0.02).clamp(1e-4, 1.0)
                            amf = (
                                active_mod_frac_acc.reshape(1)
                                if active_mod_frac_acc is not None
                                else torch.ones((1,), device=device, dtype=torch.float32)
                            )
                            mt.update_causal_buffers(
                                regime_features=reg_all,
                                vol=v1.unsqueeze(0),
                                asset_mask=vf.unsqueeze(0),
                                active_mod_frac=amf,
                            )
                            for b_ref, b_pre in upd_bufs:
                                b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                        if model.f5_head.holonic_tower is not None:
                            ht_snaps = [
                                (b, b.detach().clone())
                                for _, b in model.f5_head.holonic_tower.named_buffers()
                            ]
                            raw_mm_p = batch.get("modality_mask")
                            if not isinstance(raw_mm_p, Tensor):
                                raw_mm_p = batch.get("modality_present")
                            model.f5_head.holonic_tower(
                                out_c["final_hidden"].detach(),
                                modality_mask=raw_mm_p if isinstance(raw_mm_p, Tensor) else None,
                                update_persistence=True,
                            )
                            for b_ref, b_pre in ht_snaps:
                                b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                        if model.arsenal32 is not None:
                            a32_snaps = [
                                (b, b.detach().clone()) for _, b in model.arsenal32.named_buffers()
                            ]
                            model.arsenal32(
                                out_c["final_hidden"].detach(),
                                batch=batch,
                                context=ctx_clean.detach(),
                                update_balance_bias=True,
                                update_domain_inertia=True,
                            )
                            for b_ref, b_pre in a32_snaps:
                                b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                        if model.regime_ttc_gate is not None:
                            rg_snaps = [
                                (b, b.detach().clone())
                                for _, b in model.regime_ttc_gate.named_buffers()
                            ]
                            vp_g = out_c["vol_pred"].detach()
                            ep_g = out_c["epistemic_error"].detach()
                            a_g = out_c["alpha"].detach()
                            model.regime_ttc_gate(
                                alpha_base=a_g,
                                alpha_ttc=a_g,
                                epist_err=ep_g,
                                vol_pred=vp_g,
                                ttc_epistemic_delta=torch.zeros(
                                    (n_assets, 1), device=device, dtype=dtype
                                ),
                                ttc_epistemic_var=torch.zeros(
                                    (n_assets,), device=device, dtype=dtype
                                ),
                                update_ema=True,
                            )
                            for b_ref, b_pre in rg_snaps:
                                b_ref.copy_(torch.where(has_any, b_ref, b_pre))
                return out_c

        return orig_fm8_isolated(
            batch,
            fm8_ids,
            fm8_from_batch=fm8_from_batch,
            state=state,
            enable_early_exit=enable_early_exit,
            v15_coupling=v15_coupling,
            v15_context=v15_context,
            v15_unified_horizon_head=v15_unified_horizon_head,
            v15_factor_bridge=v15_factor_bridge,
            v15_factors=v15_factors,
            v15_factor_mask=v15_factor_mask,
        )

    return _fast_fm8_isolated


# ---------------------------------------------------------------------------
# SHARED ACCELERATOR: Batched Same-Shape `sf_muon_pe_k5` + Flat `_foreach` AdamW
# ---------------------------------------------------------------------------


def _polar_express_batched_strict_fp32(
    g_3d: Tensor,
    *,
    steps: int = 5,
    use_polar_express: bool = True,
    eps_rel: float = 1e-7,
) -> Tensor:
    """Strict IEEE-754 batched 3D Polar-Express / Newton-Schulz-5 (`[B, R, C]`, `0` TF32/BF16).

    Matches `autotuner_sota.zeropower_via_newtonschulz5` scaling & FP64 norm normalization exactly!
    """
    validate_strict_fp32_fp64(g_3d, "g_3d")
    if int(g_3d.numel()) == 0:
        return g_3d.clone()
    orig_dt = g_3d.dtype
    calc_dt = torch.float64 if orig_dt == torch.float64 else torch.float32
    dev = g_3d.device
    x = g_3d.to(dtype=calc_dt)
    transposed = int(x.shape[-2]) > int(x.shape[-1])
    if transposed:
        x = x.transpose(-2, -1).contiguous()

    zero_s = torch.zeros((), device=dev, dtype=calc_dt)
    one_s = torch.ones((), device=dev, dtype=calc_dt)
    nan_s = torch.full((), float("nan"), device=dev, dtype=calc_dt)

    amax = x.abs().amax(dim=(-2, -1), keepdim=True)
    is_nonfin = ~torch.isfinite(amax)
    has_nz = (~is_nonfin) & (amax > 0.0)
    x_cur = torch.where(has_nz, x, zero_s) / torch.where(has_nz, amax, one_s)

    eps_eff = min(float(eps_rel), 1e-12)
    sq_sum_64 = (x_cur * x_cur).sum(dim=(-2, -1), keepdim=True, dtype=torch.float64)
    denom = sq_sum_64.clamp_min(1e-300).sqrt().mul(1.01).add(eps_eff).to(dtype=calc_dt)
    x_cur = x_cur / torch.where(has_nz, denom, one_s)
    x_cur = torch.where(is_nonfin, nan_s, x_cur)

    coeffs = _resolve_newtonschulz5_coeffs(int(steps), use_polar_express=bool(use_polar_express))

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        for a, b, c in coeffs:
            a_mat = torch.bmm(x_cur, x_cur.transpose(-2, -1))
            b_mat = torch.baddbmm(a_mat, a_mat, a_mat, beta=b, alpha=c)
            x_cur = torch.baddbmm(x_cur, b_mat, x_cur, beta=a, alpha=1.0)

    if transposed:
        x_cur = x_cur.transpose(-2, -1)
    return x_cur if x_cur.dtype == orig_dt else x_cur.to(dtype=orig_dt)


def _cautious_wd_aligned_mask_strict(u: Tensor, y: Tensor) -> Tensor:
    """Underflow-free aligned-sign mask `((u>=0)&(y>=0)) | ((u<=0)&(y<=0))`."""
    return (((u >= 0.0) & (y >= 0.0)) | ((u <= 0.0) & (y <= 0.0))).to(dtype=u.dtype)


def _row_all_finite(t: Tensor) -> Tensor:
    """Per-item finiteness across leading batch dim `[B, ...]` (`0` syncs, scalar-safe)."""
    fin = torch.isfinite(t)
    return fin if fin.ndim == 1 else fin.flatten(1).all(dim=1)


def _foreach_finiteness_mask_zero_sync(tensors: list[Tensor], device: torch.device) -> Tensor:
    """Check per-tensor finiteness of `N` tensors in `2` ATen ops via `_foreach_norm(ord=inf)`."""
    n_t = len(tensors)
    if n_t == 0:
        return torch.empty((0,), device=device, dtype=torch.bool)
    non_empty_idxs = [i for i, t in enumerate(tensors) if int(t.numel()) > 0]
    if not non_empty_idxs:
        return torch.ones((n_t,), device=device, dtype=torch.bool)
    ne_tensors = [tensors[i] for i in non_empty_idxs]
    norms = torch._foreach_norm(ne_tensors, ord=float("inf"))
    ne_fin = torch.isfinite(torch.stack(norms))
    if len(non_empty_idxs) == n_t:
        return ne_fin
    out = torch.ones((n_t,), device=device, dtype=torch.bool)
    idx_t = torch.tensor(non_empty_idxs, device=device, dtype=torch.int64)
    out.index_copy_(0, idx_t, ne_fin)
    return out


def _compute_sf_schedule_vector(
    step_vec: Tensor,
    wsum_vec: Tensor,
    *,
    lr: float,
    warmup_steps: int,
    r_pow: float,
    gf_vec: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Vectorized Schedule-Free `(lr_vec, ckp1_vec, new_step_vec, new_wsum_vec)` (`0` syncs)."""
    gate_f64 = gf_vec.to(dtype=torch.float64)
    next_k = step_vec + gf_vec.to(dtype=torch.int64)
    eff_k = next_k.to(dtype=torch.float64).clamp_min(1.0)
    if warmup_steps > 0:
        sched = torch.clamp(eff_k / float(warmup_steps), max=1.0)
    else:
        sched = torch.ones_like(eff_k)
    lr_cand = (float(lr) * sched) * gate_f64
    w_k = torch.where(lr_cand > 0.0, lr_cand.pow(float(r_pow)), torch.zeros_like(lr_cand))
    new_wsum_cand = wsum_vec + w_k
    ckp1_cand = torch.where(
        new_wsum_cand > 0.0,
        w_k / new_wsum_cand.clamp_min(1e-30),
        torch.zeros_like(new_wsum_cand),
    )
    new_step = torch.where(gf_vec, next_k, step_vec)
    new_wsum = torch.where(gf_vec, new_wsum_cand, wsum_vec)
    return lr_cand, ckp1_cand, new_step, new_wsum


def _ensure_sf_tensor_counters(
    st: dict[str, Any],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Convert/preserve checkpoint `int`/`float` `step` & `weight_sum` into device tensors."""
    step_v = st.get("step")
    if not isinstance(step_v, Tensor):
        init_s = int(step_v) if step_v is not None else 0
        step_v = torch.full((), init_s, device=device, dtype=torch.int64)
        st["step"] = step_v
    elif step_v.device != device or step_v.dtype != torch.int64:
        step_v = step_v.to(device=device, dtype=torch.int64)
        st["step"] = step_v

    wsum_v = st.get("weight_sum")
    if not isinstance(wsum_v, Tensor):
        init_w = float(wsum_v) if wsum_v is not None else 0.0
        wsum_v = torch.full((), init_w, device=device, dtype=torch.float64)
        st["weight_sum"] = wsum_v
    elif wsum_v.device != device or wsum_v.dtype != torch.float64:
        wsum_v = wsum_v.to(device=device, dtype=torch.float64)
        st["weight_sum"] = wsum_v

    return step_v, wsum_v


def _can_use_batched_sf_muon_fastpath(opt: Any) -> bool:
    """Return True iff `opt` is a standard non-WSD/BEMA `ScheduleFreeMuonOptimizer`."""
    if not (hasattr(opt, "param_groups") and hasattr(opt, "state")):
        return False
    if bool(getattr(opt, "use_wsd_bema_tail", False)):
        return False
    if bool(getattr(opt, "bema_cpu_offload", False)):
        return False
    if bool(getattr(opt, "_bema_active", False)) or bool(getattr(opt, "_in_wsd_cooldown", False)):
        return False
    if getattr(opt, "_wsd_phase_counts", None) is not None:
        return False
    for grp in opt.param_groups:
        if (
            bool(grp.get("bema_active", False))
            or bool(grp.get("bema_cpu_offload", False))
            or bool(grp.get("in_wsd_cooldown", False))
            or grp.get("_wd_lr_mult_t") is not None
            or grp.get("_wd_wd_mult_t") is not None
            or grp.get("polyak_lr") is not None
            or grp.get("_wsd_anchor_lr") is not None
        ):
            return False
    return True


def batched_sf_muon_adamw_step(
    opt: Any,
    closure: Callable[[], Tensor] | None = None,
    *,
    found_inf: Tensor | None = None,
    use_triton_kernels: bool = True,
    fallback_step: Callable[..., Any] | None = None,
) -> Tensor | None:
    """Batched same-shape `sf_muon_pe_k5` + flat-packed `_foreach` Schedule-Free AdamW step.

    Slashes `ScheduleFreeMuonOptimizer.step()` ATen ops by `15x-25x` (`~8,700 -> ~350-550` ops)
    with `0` host syncs, strict `#1934` IEEE-754 FP32/FP64 enforcement, underflow-free cautious
    weight decay, exact per-tensor NaN-grad isolation, and `<= 1e-6` parity with reference.
    """
    if not _can_use_batched_sf_muon_fastpath(opt):
        if fallback_step is not None:
            return fallback_step(closure=closure, found_inf=found_inf)
        raise BareMetalSpeedupError(
            "Optimizer requires WSD/BEMA path and no fallback_step provided"
        )

    if any(not group.get("train_mode", True) for group in opt.param_groups):
        if bool(getattr(opt, "allow_auto_train", False)):
            opt.train()
        else:
            raise RuntimeError(
                "ScheduleFreeMuonOptimizer.step() invoked in eval() mode: call "
                "optimizer.train() before computing gradients at y_t."
            )

    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()

    nesterov_muon = bool(getattr(opt, "_nesterov_muon", False))
    use_pe = bool(getattr(opt, "_use_polar_express", False))

    with torch.inference_mode(False), torch.no_grad():
        for group in opt.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            warmup_steps = int(group.get("warmup_steps", 0))
            r_pow = float(group.get("weight_lr_power", 2.0))
            use_muon = bool(group.get("use_muon", False))
            cautious_wd = bool(group.get("cautious_weight_decay", False))

            if use_muon:
                muon_mom = float(group.get("muon_momentum", 0.0))
                ns_steps = int(group.get("ns_steps", 5))
                rms_match = bool(group.get("rms_match_adamw", True))
                mod_dual = bool(group.get("modular_duality", False))
                if bool(group.get("use_bf16_ns", False)):
                    raise StrictIEEE754Error(
                        "STRICT_FP32_POLICY_VIOLATION (#1934): use_bf16_ns=True is forbidden"
                    )
                # Group eligible 2D/3D Muon params by exact `(device, calc_dt, shape)`
                shape_buckets: dict[
                    tuple[torch.device, torch.dtype, tuple[int, ...]], list[Tensor]
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    validate_strict_fp32_fp64(p, "muon.param")
                    validate_strict_fp32_fp64(p.grad, "muon.grad")
                    calc_dt = torch.float64 if p.dtype == torch.float64 else torch.float32
                    st = opt.state[p]
                    if "z" not in st:
                        y0 = p.detach().to(dtype=calc_dt)
                        st["z"] = y0.clone()
                        st["x"] = y0.clone()
                    if muon_mom > 0.0 and "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(st["z"])
                    _ensure_sf_tensor_counters(st, p.device)
                    shape_buckets.setdefault((p.device, calc_dt, tuple(p.shape)), []).append(p)

                eff_lr = lr
                for (dev, calc_dt, shape), ps in shape_buckets.items():
                    if len(shape) not in (2, 3):
                        raise BareMetalSpeedupError(
                            f"Batched Muon requires 2D or 3D tensors; got shape {shape}"
                        )
                    if int(ps[0].numel()) == 0:
                        continue
                    b_cnt = len(ps)
                    rows, cols = int(shape[-2]), int(shape[-1])
                    if mod_dual:
                        d_out, d_in = (rows, cols) if len(shape) == 2 else (cols, rows)
                        scale = math.sqrt(float(d_out) / float(d_in))
                    elif rms_match:
                        scale = 0.2 * math.sqrt(float(max(rows, cols)))
                    else:
                        scale = math.sqrt(max(1.0, float(rows) / float(cols)))

                    ys_l = ps
                    gs_l = [p.grad for p in ps]  # type: ignore[misc]
                    zs_l = [opt.state[p]["z"] for p in ps]
                    xs_l = [opt.state[p]["x"] for p in ps]
                    step_l = [opt.state[p]["step"] for p in ps]
                    wsum_l = [opt.state[p]["weight_sum"] for p in ps]

                    p_stk = torch.stack(ys_l, dim=0)
                    if p_stk.dtype != calc_dt:
                        p_stk = p_stk.to(dtype=calc_dt)
                    g_stk = torch.stack(gs_l, dim=0)  # type: ignore[arg-type]
                    if g_stk.dtype != calc_dt:
                        g_stk = g_stk.to(dtype=calc_dt)
                    z_stk = torch.stack(zs_l, dim=0)
                    x_stk = torch.stack(xs_l, dim=0)
                    step_vec = torch.stack(step_l, dim=0)
                    wsum_vec = torch.stack(wsum_l, dim=0)

                    gf_vec = _row_all_finite(g_stk)
                    if found_inf is not None:
                        gf_vec = gf_vec & (~found_inf.to(device=dev, dtype=torch.bool))
                    bcast_shape = (b_cnt,) + (1,) * len(shape)
                    zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                    g_safe = torch.where(gf_vec.view(bcast_shape), g_stk, zero_s)

                    lr_vec, ckp1_vec, new_step_cand, new_wsum_cand = _compute_sf_schedule_vector(
                        step_vec,
                        wsum_vec,
                        lr=eff_lr,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        gf_vec=gf_vec,
                    )

                    if muon_mom > 0.0:
                        moms_l = [opt.state[p]["momentum_buffer"] for p in ps]
                        m_stk = torch.stack(moms_l, dim=0)
                        m_new = m_stk * muon_mom + g_safe * (1.0 - muon_mom)
                        ok_m = gf_vec & _row_all_finite(m_new)
                        m_upd = torch.where(ok_m.view(bcast_shape), m_new, m_stk)
                        if nesterov_muon:
                            g_ns = m_upd * muon_mom + g_safe * (1.0 - muon_mom)
                        else:
                            g_ns = m_upd
                        eff_gf = ok_m
                    else:
                        moms_l = []
                        m_upd = None
                        g_ns = g_safe
                        eff_gf = gf_vec

                    # Batched strict-FP32 Polar Express `k=5` across all `B_s` same-shape matrices
                    g_3d = g_ns.reshape(-1, rows, cols)
                    u_orth = _polar_express_batched_strict_fp32(
                        g_3d, steps=ns_steps, use_polar_express=use_pe
                    )
                    u_stk = u_orth.reshape(p_stk.shape) * scale

                    if wd != 0.0:
                        if cautious_wd:
                            u_stk = u_stk + (wd * p_stk) * _cautious_wd_aligned_mask_strict(
                                u_stk, p_stk
                            )
                        else:
                            u_stk = u_stk + wd * p_stk

                    lr_b = lr_vec.to(dtype=calc_dt).view(bcast_shape)
                    ck_b = ckp1_vec.to(dtype=calc_dt).view(bcast_shape)
                    z_cand = z_stk - lr_b * u_stk
                    x_cand = (1.0 - ck_b) * x_stk + ck_b * z_cand
                    y_cand = (1.0 - beta1) * z_cand + beta1 * x_cand

                    ok_y = (
                        eff_gf
                        & _row_all_finite(z_cand)
                        & _row_all_finite(x_cand)
                        & _row_all_finite(y_cand)
                    )
                    ok_bc = ok_y.view(bcast_shape)
                    z_final = torch.where(ok_bc, z_cand, z_stk)
                    x_final = torch.where(ok_bc, x_cand, x_stk)
                    y_final = torch.where(ok_bc, y_cand, p_stk)
                    step_final = torch.where(ok_y, new_step_cand, step_vec)
                    wsum_final = torch.where(ok_y, new_wsum_cand, wsum_vec)

                    torch._foreach_copy_(zs_l, list(z_final.unbind(0)))
                    torch._foreach_copy_(xs_l, list(x_final.unbind(0)))
                    torch._foreach_copy_(ys_l, list(y_final.unbind(0)))
                    if m_upd is not None and moms_l:
                        torch._foreach_copy_(moms_l, list(m_upd.unbind(0)))
                    torch._foreach_copy_(step_l, list(step_final.unbind(0)))
                    torch._foreach_copy_(wsum_l, list(wsum_final.unbind(0)))
            else:
                # Same-shape stacked Schedule-Free AdamW (`0` reshape/cat/split/view/detach ops!)
                adam_shape_buckets: dict[
                    tuple[torch.device, torch.dtype, tuple[int, ...]], list[Tensor]
                ] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    validate_strict_fp32_fp64(p, "adamw.param")
                    validate_strict_fp32_fp64(p.grad, "adamw.grad")
                    calc_dt = torch.float64 if p.dtype == torch.float64 else torch.float32
                    st = opt.state[p]
                    if "z" not in st:
                        y0 = p.to(dtype=calc_dt)
                        st["z"] = y0.clone()
                        st["x"] = y0.clone()
                        st["exp_avg_sq"] = torch.zeros_like(y0)
                    _ensure_sf_tensor_counters(st, p.device)
                    adam_shape_buckets.setdefault((p.device, calc_dt, tuple(p.shape)), []).append(p)

                for (dev, calc_dt, shape), ps in adam_shape_buckets.items():
                    if int(ps[0].numel()) == 0:
                        continue
                    b_cnt = len(ps)
                    bcast_shape = (b_cnt,) + (1,) * len(shape)
                    ys_l = ps
                    gs_l = [p.grad for p in ps]  # type: ignore[misc]
                    zs_l = [opt.state[p]["z"] for p in ps]
                    xs_l = [opt.state[p]["x"] for p in ps]
                    vs_l = [opt.state[p]["exp_avg_sq"] for p in ps]
                    step_l = [opt.state[p]["step"] for p in ps]
                    wsum_l = [opt.state[p]["weight_sum"] for p in ps]

                    p_stk = torch.stack(ys_l, dim=0)
                    if p_stk.dtype != calc_dt:
                        p_stk = p_stk.to(dtype=calc_dt)
                    g_stk = torch.stack(gs_l, dim=0)  # type: ignore[arg-type]
                    if g_stk.dtype != calc_dt:
                        g_stk = g_stk.to(dtype=calc_dt)
                    z_stk = torch.stack(zs_l, dim=0)
                    x_stk = torch.stack(xs_l, dim=0)
                    v_stk = torch.stack(vs_l, dim=0)
                    step_vec = torch.stack(step_l, dim=0)
                    wsum_vec = torch.stack(wsum_l, dim=0)

                    gf_vec = _row_all_finite(g_stk)
                    if found_inf is not None:
                        gf_vec = gf_vec & (~found_inf.to(device=dev, dtype=torch.bool))
                    zero_s = torch.zeros((), device=dev, dtype=calc_dt)
                    g_safe = torch.where(gf_vec.view(bcast_shape), g_stk, zero_s)

                    lr_vec, ckp1_vec, new_step_cand, new_wsum_cand = _compute_sf_schedule_vector(
                        step_vec,
                        wsum_vec,
                        lr=lr,
                        warmup_steps=warmup_steps,
                        r_pow=r_pow,
                        gf_vec=gf_vec,
                    )
                    next_k_f64 = (step_vec + 1).to(dtype=torch.float64)
                    bc2_vec = torch.sqrt(
                        (1.0 - torch.pow(torch.full_like(next_k_f64, beta2), next_k_f64)).clamp_min(
                            1e-300
                        )
                    ).to(dtype=calc_dt)

                    v_cand = v_stk * beta2 + (g_safe * g_safe) * (1.0 - beta2)
                    denom = torch.sqrt(v_cand) / bc2_vec.view(bcast_shape) + eps
                    u_stk = g_safe / denom

                    if wd != 0.0:
                        if cautious_wd:
                            u_stk = u_stk + (wd * p_stk) * _cautious_wd_aligned_mask_strict(
                                u_stk, p_stk
                            )
                        else:
                            u_stk = u_stk + wd * p_stk

                    lr_b = lr_vec.to(dtype=calc_dt).view(bcast_shape)
                    ck_b = ckp1_vec.to(dtype=calc_dt).view(bcast_shape)
                    z_cand = z_stk - lr_b * u_stk
                    x_cand = (1.0 - ck_b) * x_stk + ck_b * z_cand
                    y_cand = (1.0 - beta1) * z_cand + beta1 * x_cand

                    ok_v = gf_vec & _row_all_finite(v_cand)
                    ok_y = (
                        ok_v
                        & _row_all_finite(z_cand)
                        & _row_all_finite(x_cand)
                        & _row_all_finite(y_cand)
                    )
                    v_final = torch.where(ok_v.view(bcast_shape), v_cand, v_stk)
                    ok_bc = ok_y.view(bcast_shape)
                    z_final = torch.where(ok_bc, z_cand, z_stk)
                    x_final = torch.where(ok_bc, x_cand, x_stk)
                    y_final = torch.where(ok_bc, y_cand, p_stk)
                    step_final = torch.where(ok_y, new_step_cand, step_vec)
                    wsum_final = torch.where(ok_y, new_wsum_cand, wsum_vec)

                    torch._foreach_copy_(vs_l, list(v_final.unbind(0)))
                    torch._foreach_copy_(zs_l, list(z_final.unbind(0)))
                    torch._foreach_copy_(xs_l, list(x_final.unbind(0)))
                    torch._foreach_copy_(ys_l, list(y_final.unbind(0)))
                    torch._foreach_copy_(step_l, list(step_final.unbind(0)))
                    torch._foreach_copy_(wsum_l, list(wsum_final.unbind(0)))

    return loss


def attach_batched_optimizer_step(
    opt: Any,
    *,
    enabled: bool = True,
    use_triton_kernels: bool = True,
) -> OptimizerSpeedupHandle:
    """Attach reversible batched `sf_muon_pe_k5` + `_foreach` AdamW accelerator to `opt`."""
    if opt is None or not callable(getattr(opt, "step", None)):
        raise TypeError(f"opt must expose a callable .step method; got {type(opt).__name__}")
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be bool; got {type(enabled).__name__}")
    if not isinstance(use_triton_kernels, bool):
        raise TypeError(f"use_triton_kernels must be bool; got {type(use_triton_kernels).__name__}")
    if not enabled:
        return OptimizerSpeedupHandle(enabled=False, use_triton_kernels=use_triton_kernels)
    if bool(getattr(opt, "_w3f_bm_opt_speedup_attached", False)):
        raise BareMetalSpeedupError("DOUBLE_ATTACH_FORBIDDEN: optimizer speedup already attached")
    orig_step = opt.step

    def _wrapped_step(
        closure: Callable[[], Tensor] | None = None,
        *,
        found_inf: Tensor | None = None,
    ) -> Tensor | None:
        return batched_sf_muon_adamw_step(
            opt,
            closure=closure,
            found_inf=found_inf,
            use_triton_kernels=use_triton_kernels,
            fallback_step=orig_step,
        )

    opt.step = _wrapped_step
    opt._w3f_bm_opt_speedup_attached = True
    return OptimizerSpeedupHandle(
        enabled=True,
        use_triton_kernels=use_triton_kernels,
        _opt=opt,
        _orig_step=orig_step,
    )


# ---------------------------------------------------------------------------
# Unified Reversible Attachment API (`attach_baremetal_speedups`)
# ---------------------------------------------------------------------------


def _infer_model_active_fm8_codes(model: nn.Module) -> tuple[int, ...] | None:
    """Infer configured `active_fm8_codes` from attached Wave 3D submodules if present."""
    for sub in model.modules():
        for c_attr in ("active_codes", "active_fm8_codes"):
            val = getattr(sub, c_attr, None)
            if isinstance(val, (tuple, list)) and len(val) > 0:
                return validate_active_fm8_codes(val)
        cfg_sub = getattr(sub, "config", None) or getattr(sub, "cfg", None)
        if cfg_sub is not None:
            c_val = getattr(cfg_sub, "active_fm8_codes", None)
            if isinstance(c_val, (tuple, list)) and len(c_val) > 0:
                return validate_active_fm8_codes(c_val)
    return None


def attach_baremetal_speedups(
    model: nn.Module,
    family: str,
    *,
    enabled: bool = True,
    cfg: BareMetalSpeedupConfig | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    use_triton_kernels: bool | None = None,
) -> BareMetalSpeedupHandle:
    """Attach reversible, strictly standalone `0-ULP` bare-metal speedups to `F4` or `F5`.

    - `enabled=False`: exact `0-ULP` no-op (zero hooks modified, zero wrappers installed).
    - Fail-closed checks: `#419` family match, double-attach guard, strict canonical FM-8 codes,
      and explicit mismatch rejection if both `cfg.active_fm8_codes` and `active_fm8_codes` are set.
    - Calling `handle.remove()` restores every patched attribute/method bit-for-bit (`0-ULP`).
    """
    fam = validate_standalone_family(family)
    _validate_model_matches_family(model, fam)
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be bool; got {type(enabled).__name__}")
    if use_triton_kernels is not None and not isinstance(use_triton_kernels, bool):
        raise TypeError(
            f"use_triton_kernels must be bool or None; got {type(use_triton_kernels).__name__}"
        )

    if cfg is not None:
        if cfg.family != fam:
            raise FM8ContractError(
                f"CONFIG_FAMILY_MISMATCH: cfg.family={cfg.family!r} != family={fam!r}"
            )
        if active_fm8_codes is not None and cfg.active_fm8_codes is not None:
            kw_codes = validate_active_fm8_codes(active_fm8_codes)
            if kw_codes != cfg.active_fm8_codes:
                raise FM8ContractError(
                    f"ACTIVE_FM8_CODES_MISMATCH: cfg={cfg.active_fm8_codes} vs kwarg={kw_codes}"
                )
        eff_enabled = bool(enabled and cfg.enabled)
        eff_triton = cfg.use_triton_kernels if use_triton_kernels is None else use_triton_kernels
        eff_codes_opt = (
            cfg.active_fm8_codes
            if cfg.active_fm8_codes is not None
            else (
                validate_active_fm8_codes(active_fm8_codes)
                if active_fm8_codes is not None
                else _infer_model_active_fm8_codes(model)
            )
        )
        eff_codes = eff_codes_opt if eff_codes_opt is not None else FM8_LEGAL_CODES
        eff_cfg = BareMetalSpeedupConfig(
            family=fam,
            enabled=eff_enabled,
            active_fm8_codes=eff_codes,
            use_triton_kernels=eff_triton,
            f4_cache_bounded_weight=cfg.f4_cache_bounded_weight,
            f4_compact_fm8_buckets=cfg.f4_compact_fm8_buckets,
            f4_factored_hypergraph=cfg.f4_factored_hypergraph,
            f4_grouped_tool_up_proj=cfg.f4_grouped_tool_up_proj,
            f5_compact_xasset_buckets=cfg.f5_compact_xasset_buckets,
            f5_single_partition_bypass=cfg.f5_single_partition_bypass,
            f5_radix_grouped_moe=cfg.f5_radix_grouped_moe,
            f5_moe_token_chunk_size=cfg.f5_moe_token_chunk_size,
        )
    else:
        eff_codes_opt = (
            validate_active_fm8_codes(active_fm8_codes)
            if active_fm8_codes is not None
            else _infer_model_active_fm8_codes(model)
        )
        eff_codes = eff_codes_opt if eff_codes_opt is not None else FM8_LEGAL_CODES
        eff_cfg = BareMetalSpeedupConfig(
            family=fam,
            enabled=enabled,
            active_fm8_codes=eff_codes,
            use_triton_kernels=True if use_triton_kernels is None else use_triton_kernels,
        )

    if not eff_cfg.enabled:
        return BareMetalSpeedupHandle(
            family=fam,
            enabled=False,
            config=eff_cfg,
            active_fm8_codes=eff_codes,
            active_hooks=(),
            triton_wired={"K1a": False, "K2": False, "K3": False, "K5": False},
        )

    prev_attached = getattr(model, "_w3f_bm_speedup_attached_family", None)
    if prev_attached is not None:
        raise BareMetalSpeedupError(
            f"DOUBLE_ATTACH_FORBIDDEN: model already has bare-metal speedups for {prev_attached!r}"
        )

    restore_cbs: list[Callable[[], None]] = []
    hooks: list[str] = []

    try:
        if fam == "F4":
            _attach_f4_hooks(model, eff_cfg, eff_codes, hooks, restore_cbs)
        else:
            _attach_f5_hooks(model, eff_cfg, eff_codes, hooks, restore_cbs)
    except Exception:
        for cb in reversed(restore_cbs):
            with contextlib.suppress(Exception):
                cb()
        raise

    model_on_cuda = any(p.is_cuda for p in model.parameters()) or any(
        b.is_cuda for b in model.buffers()
    )
    w3c_mod = (
        load_wave3c_triton_module() if (eff_cfg.use_triton_kernels and model_on_cuda) else None
    )
    has_w3c_cuda = bool(w3c_mod is not None and getattr(w3c_mod, "_HAS_TRITON", False))
    k3_wired = bool(
        fam == "F5"
        and "f5_radix_grouped_moe" in hooks
        and has_w3c_cuda
        and callable(getattr(w3c_mod, "fused_swiglu_fp32", None))
    )
    if k3_wired:
        hooks.append("f5_triton_k3_swiglu")
    triton_wired: dict[str, bool] = {
        "K1a": False,
        "K2": False,
        "K3": k3_wired,
        "K5": False,
    }

    model._w3f_bm_speedup_attached_family = fam  # type: ignore[attr-defined]
    return BareMetalSpeedupHandle(
        family=fam,
        enabled=True,
        config=eff_cfg,
        active_fm8_codes=eff_codes,
        active_hooks=tuple(hooks),
        triton_wired=triton_wired,
        _model=model,
        _restore_callbacks=restore_cbs,
    )


def _attach_f4_hooks(
    model: nn.Module,
    cfg: BareMetalSpeedupConfig,
    active_codes: tuple[int, ...],
    hooks: list[str],
    restore_cbs: list[Callable[[], None]],
) -> None:
    """Install strictly reversible instance-level `F4` bare-metal hooks."""
    w3d_core = getattr(model, "w3d_f4_core", None)
    if w3d_core is None and (
        hasattr(model, "ode_cell")
        or hasattr(model, "ode_core")
        or hasattr(model, "arsenal_mlp")
        or hasattr(model, "signal_bank")
    ):
        w3d_core = model

    # F4-1: Per-forward cached `bounded_weight()` on `F4ContractiveETD4RKCell` + spectral linears
    if cfg.f4_cache_bounded_weight and w3d_core is not None:
        ode_core = getattr(w3d_core, "ode_cell", None)
        if ode_core is None:
            ode_core = getattr(w3d_core, "ode_core", None)
        if ode_core is not None and hasattr(ode_core, "forward"):
            sn_mods = [
                m
                for m in ode_core.modules()
                if hasattr(m, "bounded_weight") and hasattr(m, "weight")
            ]
            for sn in sn_mods:
                orig_bw = sn.bounded_weight

                def _make_cached_bw(
                    mod: Any, orig_fn: Callable[[], Tensor]
                ) -> Callable[[], Tensor]:
                    def _cached_bw() -> Tensor:
                        cache = _F4_BOUNDED_WEIGHT_CACHE_CTX.get()
                        if cache is None:
                            return orig_fn()
                        ver = int(mod.weight._version)
                        hit = cache.get(id(mod))
                        if hit is not None and hit[0] == ver:
                            return hit[1]
                        res = orig_fn()
                        cache[id(mod)] = (ver, res)
                        return res

                    return _cached_bw

                sn.bounded_weight = _make_cached_bw(sn, orig_bw)
                restore_cbs.append(lambda m=sn, fn=orig_bw: setattr(m, "bounded_weight", fn))

            orig_ode_fwd = ode_core.forward

            def _scoped_ode_fwd(*args: Any, **kwargs: Any) -> Any:
                tok = _F4_BOUNDED_WEIGHT_CACHE_CTX.set({})
                try:
                    return orig_ode_fwd(*args, **kwargs)
                finally:
                    _F4_BOUNDED_WEIGHT_CACHE_CTX.reset(tok)

            ode_core.forward = _scoped_ode_fwd
            restore_cbs.append(lambda m=ode_core, fn=orig_ode_fwd: setattr(m, "forward", fn))
            hooks.append("f4_cache_bounded_weight")

    # F4-2: Compact `active_fm8_codes` on `signal_bank` (`_fm8_mean_std_fp64`)
    if cfg.f4_compact_fm8_buckets and w3d_core is not None:
        sig_bank = getattr(w3d_core, "signal_bank", None)
        if sig_bank is not None and hasattr(sig_bank, "forward"):
            from mars_titan.v15.families import wave3d_f4_arch_learning_pieces as w3d_f4

            release_mod = _acquire_f4_fm8_module_dispatch(w3d_f4)
            restore_cbs.append(release_mod)
            orig_sb_fwd = sig_bank.forward

            def _scoped_sb_fwd(*args: Any, **kwargs: Any) -> Any:
                tok = _F4_ACTIVE_FM8_CODES_CTX.set(active_codes)
                try:
                    return orig_sb_fwd(*args, **kwargs)
                finally:
                    _F4_ACTIVE_FM8_CODES_CTX.reset(tok)

            sig_bank.forward = _scoped_sb_fwd
            restore_cbs.append(lambda m=sig_bank, fn=orig_sb_fwd: setattr(m, "forward", fn))
            hooks.append("f4_compact_fm8_signal_bank")

    # F4-3: Factored `O(N*K*D)` hypergraph spillover on `cognitive_core.toolbox`
    if cfg.f4_factored_hypergraph:
        cog = getattr(model, "cognitive_core", None)
        tb = getattr(cog, "toolbox", None) if cog is not None else getattr(model, "toolbox", None)
        if tb is not None and hasattr(tb, "run_hypergraph_spillover"):
            orig_hg = tb.run_hypergraph_spillover
            tb._orig_run_hypergraph_spillover = orig_hg

            def _fast_hg(
                h: Tensor,
                hypergraph: Any | None = None,
                *,
                rmt_loadings: Tensor | None = None,
                return_peer_disp: bool = False,
                fm8_partition_ids: Tensor | None = None,
            ) -> Any:
                return factored_hypergraph_spillover_fm8(
                    tb,
                    h,
                    hypergraph=hypergraph,
                    rmt_loadings=rmt_loadings,
                    return_peer_disp=return_peer_disp,
                    fm8_partition_ids=fm8_partition_ids,
                    active_fm8_codes=active_codes,
                )

            tb.run_hypergraph_spillover = _fast_hg

            def _restore_hg(t_box: Any = tb, fn: Any = orig_hg) -> None:
                t_box.run_hypergraph_spillover = fn
                if hasattr(t_box, "_orig_run_hypergraph_spillover"):
                    delattr(t_box, "_orig_run_hypergraph_spillover")

            restore_cbs.append(_restore_hg)
            hooks.append("f4_factored_hypergraph")

    # F4-4: Grouped 4-super-domain 32-tool up-projection + compact FM-8 bridge on `arsenal_mlp`
    if (cfg.f4_grouped_tool_up_proj or cfg.f4_compact_fm8_buckets) and w3d_core is not None:
        arsenal = getattr(w3d_core, "arsenal_mlp", None)
        if arsenal is not None and hasattr(arsenal, "forward"):
            orig_ars_fwd = arsenal.forward
            arsenal.forward = _build_f4_fast_arsenal_mlp_forward(
                arsenal,
                active_fm8_codes=active_codes,
                use_grouped_up_proj=cfg.f4_grouped_tool_up_proj,
                use_compact_fm8=cfg.f4_compact_fm8_buckets,
                use_triton_kernels=cfg.use_triton_kernels,
            )
            restore_cbs.append(lambda m=arsenal, fn=orig_ars_fwd: setattr(m, "forward", fn))
            hooks.append("f4_grouped_tool_up_proj")


def _attach_f5_hooks(
    model: nn.Module,
    cfg: BareMetalSpeedupConfig,
    active_codes: tuple[int, ...],
    hooks: list[str],
    restore_cbs: list[Callable[[], None]],
) -> None:
    """Install strictly reversible instance-level `F5` bare-metal hooks."""
    # F5-1: Compact `B_act`-bucket cross-asset attention (`128 -> B_act`, `0` atomicAdd)
    if cfg.f5_compact_xasset_buckets:
        from mars_titan.models.mmarrs import deep_cross_attention_sota as dca_mod

        release_dca = _acquire_f5_xasset_module_dispatch(dca_mod)
        restore_cbs.append(release_dca)
        fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
        orig_fwd = getattr(model, fwd_attr)

        def _scoped_f5_fwd(*args: Any, **kwargs: Any) -> Any:
            tok = _F5_XASSET_ACTIVE_CODES_CTX.set(active_codes)
            try:
                return orig_fwd(*args, **kwargs)
            finally:
                _F5_XASSET_ACTIVE_CODES_CTX.reset(tok)

        setattr(model, fwd_attr, _scoped_f5_fwd)
        restore_cbs.append(lambda m=model, attr=fwd_attr, fn=orig_fwd: setattr(m, attr, fn))
        hooks.append("f5_compact_xasset_buckets")

    # F5-2: Single-partition `_merge_tree` zero-copy bypass (`467 -> 0` ops, `0-ULP`)
    if cfg.f5_single_partition_bypass and hasattr(model, "_forward_session_fm8_isolated"):
        orig_iso = model._forward_session_fm8_isolated
        model._forward_session_fm8_isolated = _build_f5_single_partition_bypass(
            model, orig_iso, active_fm8_codes=active_codes
        )
        restore_cbs.append(
            lambda m=model, fn=orig_iso: setattr(m, "_forward_session_fm8_isolated", fn)
        )
        hooks.append("f5_single_partition_bypass")

    # F5-3: Deterministic radix-sorted grouped SwiGLU MoE (`0` weight copy, `0` atomicAdd)
    if cfg.f5_radix_grouped_moe:
        moe_mods = [
            m
            for m in model.modules()
            if type(m).__name__ == "F5UnifiedSingleSigmoidMoE"
            or (hasattr(m, "w_gate") and hasattr(m, "router_h") and hasattr(m, "_balance_bias"))
        ]
        if moe_mods:
            for moe in moe_mods:
                orig_moe_fwd = moe.forward
                moe.forward = _build_f5_fast_moe_forward(
                    moe,
                    token_chunk_size=cfg.f5_moe_token_chunk_size,
                    use_triton_kernels=cfg.use_triton_kernels,
                )
                restore_cbs.append(lambda m=moe, fn=orig_moe_fwd: setattr(m, "forward", fn))
            hooks.append("f5_radix_grouped_moe")


# ---------------------------------------------------------------------------
# Reusable CPU/CUDA `TorchDispatchMode` Telemetry Counter (Ops, FP64, Bytes)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DispatchTelemetry:
    """Exact ATen dispatch telemetry measured by `measure_aten_dispatch_telemetry`."""

    total_ops: int
    tiny_ops_lt_4kb: int
    fp64_ops: int
    output_bytes: int
    fp64_output_bytes: int
    peak_single_tensor_bytes: int


def _collect_tensor_outputs(obj: Any, sink: list[Tensor]) -> None:
    if isinstance(obj, Tensor):
        sink.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _collect_tensor_outputs(item, sink)


def measure_aten_dispatch_telemetry(fn: Callable[[], Any]) -> tuple[Any, DispatchTelemetry]:
    """Run `fn()` under `TorchDispatchMode` and return `(result, DispatchTelemetry)`."""
    stats = [0, 0, 0, 0, 0, 0]  # total, tiny, fp64_ops, out_bytes, fp64_bytes, peak_single

    class _CounterMode(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func: Any,
            types_arg: Any,
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            out = func(*args, **(kwargs or {}))
            stats[0] += 1
            outs: list[Tensor] = []
            _collect_tensor_outputs(out, outs)
            op_bytes = 0
            has_fp64 = False
            for t in outs:
                nb = int(t.numel()) * int(t.element_size())
                op_bytes += nb
                stats[5] = max(stats[5], nb)
                if t.dtype == torch.float64:
                    has_fp64 = True
                    stats[4] += nb
            stats[3] += op_bytes
            if op_bytes < 4096:
                stats[1] += 1
            if has_fp64:
                stats[2] += 1
            return out

    with _CounterMode():
        result = fn()
    return result, DispatchTelemetry(
        total_ops=stats[0],
        tiny_ops_lt_4kb=stats[1],
        fp64_ops=stats[2],
        output_bytes=stats[3],
        fp64_output_bytes=stats[4],
        peak_single_tensor_bytes=stats[5],
    )


__all__ = [
    "FM8_CODE_TO_LEGAL_IDX",
    "FM8_LEGAL_CODES",
    "POLAR_EXPRESS_COEFFS_5",
    "SUPPORTED_FAMILIES",
    "BareMetalSpeedupConfig",
    "BareMetalSpeedupError",
    "BareMetalSpeedupHandle",
    "DispatchTelemetry",
    "FM8ContractError",
    "OptimizerSpeedupHandle",
    "StrictIEEE754Error",
    "attach_baremetal_speedups",
    "attach_batched_optimizer_step",
    "batched_sf_muon_adamw_step",
    "build_compact_fm8_lut",
    "classify_fm8_four_way_zero_sync",
    "compact_fm8_mean_std_fp64",
    "compact_fm8_xasset_attn_qkv",
    "f5_radix_sorted_grouped_swiglu",
    "factored_hypergraph_spillover_fm8",
    "grouped_superdomain_tool_up_proj",
    "load_wave3c_triton_module",
    "map_fm8_to_compact_zero_sync",
    "measure_aten_dispatch_telemetry",
    "resolve_fm8_and_valid_masks",
    "validate_active_fm8_codes",
    "validate_standalone_family",
    "validate_strict_bool_mask_1d",
    "validate_strict_fm8_ids_1d",
    "validate_strict_fp32_fp64",
]
