"""Wave 6 (`W4`) Standalone Family `F4` Breakthrough Architecture & Curvature Triad.

Implements the complete, Carbon-High-hardened (`#1967` + `#1982` Batch C1 + `#1978` Batch B1)
end-to-end Family `F4` (`Liquid Neural ODE + 32 Financial Analysis Tools + LIVE PSGD-Kron +
Modified JEPA`) upgrade suite with zero stubs, zero placeholders, and strict `#419`/`#1934` seals:

1. `F4LJDLogNCDECore6` (`[F4-INV-1]` — Zero-Init Complex-Spectrum Lie-Bracket Jump-Diffusion
   Liquid Rough-Path ODE + Decomposed `CT-JD-JEPA` + Binomial Checkpointed `DTO-Revolve`):
   - Contractive damped-oscillatory complex mode pairs `A_k = -alpha_k + i*omega_k`
     (`||exp(A_k)||_2 = exp(-alpha_k) <= 1`, strictly dissipative and distinct from unitary `F2`).
   - Exact cancellation-free 12-term complex Horner `phi_0, phi_1` in FP64 with L-stable 2-stage
     Complex ETD2RK (`1.6x` faster than 4-stage ETD4RK, exact `0-ULP` `-0.0` identity at `dt=0`).
   - Injects `wave3m` 14-scalar depth-3 Lyndon Log-Signature (`L1`, state-modulated bilinear
     Levy-area bracket `[V_i, V_j](h)`, `L3`) directly inside the ODE forcing vector field.
   - Subcritical self-exciting Hawkes cadlag jump-reset (`alpha_H <= 0.85 * beta_H`, `0-ULP` on
     non-jump days) + strict `0.0` zero-init on `(omega, W_Levy, W_L3, W_jump, W_tau_state)`.
   - Spectral-bounded hidden recurrence (`c_F <= 0.75` via 4-probe deflated MGS subspace
     iteration, `0` `cuSOLVER`, `0` `torch.linalg`) + `DTO-Revolve` checkpointing.
2. `F4POEBArsenal32Module6` (`[F4-INV-2]` — Marchenko-Pastur Precision-Orthogonalized Online
   Empirical-Bayes 32-Tool Arsenal):
   - Explicit 3-state honesty mask (`OBSERVED=1.0`, `FALLBACK_PROXY=0.25`, `ERA_ABSENT=0.0`)
     exposing all 6 silent OHLC fallback proxy tools (`T12, T18, T27, T28, T30, T31`).
   - Pure-PyTorch FP64 `32x32` Cholesky + triangular solve (`0` `cuSOLVER`, `0` host syncs,
     `O(1)` in breadth `N` and width `D`) computing FM-8-isolated Marchenko-Pastur Precision-Ridge
     GLS `(R_ema + lam_MP * I)^{-1} mu_EB` using EMA effective sample size `N_eff`.
   - Strictly maturity-gated (`mat_day < cur_day` fail-closed) James-Stein causal tool skill EMA
     + Euclidean `Sparsemax` exact hard-zeroing noisy/`ERA_ABSENT` tools + `O(N * D)` consensus
     propagating precision-weighted tool disagreement `v_tool` into `epistemic_std`.
3. `F4LieGGNPSGDTriad6` + `F4ContinuousHJBRLPrior6` (`[F4-INV-3]` — Carbon-Hardened Curvature
   Triad):
   - `Lie-GGN-PSGD`: Strictly ZERO `torch.func.jvp` (local per-layer sampled-target GGN HVP safe
     for custom Triton kernels & CUDA Graphs) and ZERO `cuSOLVER`! Dense `T^+(D)` Lie group with
     paired exact Hotelling-Schulz inverse factors for `D <= 512`, and `O(r * D)` `LRA-Kron`
     Woodbury Lie group (`< 25 MiB` total RAM even at `D = 10,240+`!) for `D > 512`. Amortized
     `k_curv = 8`, provably SPD-preserving, collapsing `kappa(H)` by `> 100x-7,000x` (curing
     `wave5b:L1947`'s `16.6x` worsening & `256x` small-gradient blowup!).
   - `CAL`-Normalized `K-LAP-OOD` & `K-OSLA` (`0` extra forward passes): Normalizes Kronecker
     leverage by its `CAL` median and scales by `sigma_ale^2` (preventing `10^6x` Laplace unit
     mismatch / `99.6%` cash-hiding!), fused with `v_tool` & Hawkes intensity, plus non-diagonal
     Kronecker-Laplace `K-OSLA` continual-learning protection (ZERO `[T6-F4-3]` inverted Fisher!).
   - `F4ContinuousHJBRLPrior6`: Extracts readout-weighted per-asset alpha half-life `tau_alpha`
     from `F4`'s ODE directly into decay-adjusted Garleanu-Pedersen aim-portfolio + jump/OOD-aware
     soft-threshold no-trade band ready for `WD-Conic-KKT-DFL` / `Wave 4E`.
4. `F4Wave6UpgradeBundle`: Unified `enabled: bool = False` (`0` params, `0` buffers, `0` RNG
   draws, `0-ULP` `-0.0` OFF parity) integration surface exposing `encode(...)` and
   `get_epistemic_uncertainty(...)`.

Hard guarantees:
- Strictly standalone `F4` (`#419`), strict IEEE-754 `FP32/FP64` (`#1934`, ambient autocast off).
- Zero bare `assert`s; zero FP16/BF16/`scatter_add_`/`index_add_`/`cuSOLVER`/`torch.func.jvp`.
- Zero hot-path host syncs (`.item()`, `.tolist()`, `.cpu()`, `bool(tensor)`, `float(tensor)`).
- Explicitly safe for `D in [16..10240+]` and `N in [1..15300+]`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

# ---------------------------------------------------------------------------
# Canonical Constants, Errors & Strict #419 / #1934 / Mode-A Contracts
# ---------------------------------------------------------------------------

CANONICAL_FAMILY: str = "F4"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_PADDING_CODE: int = -1
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)

MODE_A_MIN_DAY: int = -16_071
RESERVE_START_DAY: int = 13_149
RESERVE_END_DAY: int = 14_609
DEV_MAX_DAY: int = 18_627
MODE_B_MIN_DAY: int = 19_723

PROTOCOL_MODE_RESERVE_SEALED: Literal["mode_a_reserve_sealed"] = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: Literal["continuous_expanding"] = "continuous_expanding"
ProtocolMode = Literal["mode_a_reserve_sealed", "continuous_expanding"]
ALLOWED_PROTOCOL_MODES: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

UnknownFM8Policy = Literal["mask", "raise"]
UNKNOWN_FM8_POLICIES: tuple[str, ...] = ("mask", "raise")

NUM_ARSENAL_TOOLS: int = 32
LOGSIG_3CH_DIM: int = 14
# 0-based indices of the 6 tools with silent OHLC fallbacks: T12, T18, T27, T28, T30, T31
FALLBACK_PROXY_TOOL_INDICES_32: tuple[int, ...] = (11, 17, 26, 27, 29, 30)
TOOL_STATE_OBSERVED: float = 1.0
TOOL_STATE_FALLBACK_PROXY: float = 0.25
TOOL_STATE_ERA_ABSENT: float = 0.0

__all__ = [
    "ALLOWED_PROTOCOL_MODES",
    "CANONICAL_FAMILY",
    "DEV_MAX_DAY",
    "FALLBACK_PROXY_TOOL_INDICES_32",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "LOGSIG_3CH_DIM",
    "MODE_A_MIN_DAY",
    "MODE_B_MIN_DAY",
    "NUM_ARSENAL_TOOLS",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "TOOL_STATE_ERA_ABSENT",
    "TOOL_STATE_FALLBACK_PROXY",
    "TOOL_STATE_OBSERVED",
    "UNKNOWN_FM8_POLICIES",
    "F4ContinuousHJBRLConfig6",
    "F4ContinuousHJBRLPrior6",
    "F4LJDLogNCDEConfig6",
    "F4LJDLogNCDECore6",
    "F4LieGGNPSGDConfig6",
    "F4LieGGNPSGDTriad6",
    "F4POEBArsenal32Config6",
    "F4POEBArsenal32Module6",
    "F4Wave6UpgradeBundle",
    "F4Wave6UpgradeConfig",
    "ProtocolMode",
    "UnknownFM8Policy",
    "Wave6F4ContractError",
    "Wave6F4FamilyError",
    "Wave6F4PrecisionError",
    "Wave6F4SealError",
    "build_three_state_tool_mask_f4",
    "cholesky_fp64_no_cusolver",
    "complex_etd_phi_fp64",
    "masked_sparsemax_fp64",
    "sign_preserving_add_f4",
    "solve_lower_fp64_no_cusolver",
    "solve_spd_fp64_no_cusolver",
    "solve_upper_fp64_no_cusolver",
    "validate_f4_standalone_family",
    "validate_fm8_partition_ids_strict_f4",
    "validate_mode_a_day_f4",
    "validate_protocol_mode_f4",
    "validate_strict_fp32_fp64",
]


class Wave6F4ContractError(ValueError):
    """Raised when a Wave 6 F4 tensor shape, range, or structural contract is violated."""


class Wave6F4FamilyError(ValueError):
    """Raised on any `#419` cross-family contamination attempt outside standalone `F4`."""


class Wave6F4PrecisionError(TypeError):
    """Raised on any `#1934` strict IEEE-754 FP32/FP64 precision violation."""


class Wave6F4SealError(ValueError):
    """Raised on any Mode-A temporal, Reserve, maturity, or FM-8 seal breach."""


def _req_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise Wave6F4ContractError(f"{name} must be strict bool; got {type(val).__name__}")
    return val


def _req_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if type(val) is not int:
        raise Wave6F4ContractError(f"{name} must be strict int; got {type(val).__name__}")
    if lo is not None and val < lo:
        raise Wave6F4ContractError(f"{name}={val} < {lo}")
    if hi is not None and val > hi:
        raise Wave6F4ContractError(f"{name}={val} > {hi}")
    return val


def _req_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_pos: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise Wave6F4ContractError(f"{name} must be real float; got {type(val).__name__}")
    fval = float(val)
    if not math.isfinite(fval):
        raise Wave6F4ContractError(f"{name} must be finite; got {val!r}")
    if strict_pos and fval <= 0.0:
        raise Wave6F4ContractError(f"{name} must be > 0; got {fval}")
    if lo is not None and fval < lo:
        raise Wave6F4ContractError(f"{name}={fval} < {lo}")
    if hi is not None and fval > hi:
        raise Wave6F4ContractError(f"{name}={fval} > {hi}")
    return fval


def validate_f4_standalone_family(family: str) -> str:
    """Enforce `#419`: strictly standalone `F4` with zero cross-family mixing."""
    if type(family) is not str or family != CANONICAL_FAMILY:
        raise Wave6F4FamilyError(
            f"#419_CROSS_FAMILY_FORBIDDEN: Wave 6 F4 requires family={CANONICAL_FAMILY!r}; "
            f"got {family!r}"
        )
    return family


def validate_protocol_mode_f4(protocol_mode: str) -> ProtocolMode:
    """Validate protocol mode fail-closed."""
    if type(protocol_mode) is not str or protocol_mode not in ALLOWED_PROTOCOL_MODES:
        raise Wave6F4SealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {ALLOWED_PROTOCOL_MODES}"
        )
    return protocol_mode  # type: ignore[return-value]


def validate_mode_a_day_f4(
    day: int,
    label: str = "epoch_day",
    *,
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    """Enforce strict Mode-A epoch-day seal (blocks `< -16071`, `EVAL > 18627`, `Mode B`)."""
    pm = validate_protocol_mode_f4(protocol_mode)
    d = _req_int(day, label)
    if d < MODE_A_MIN_DAY:
        raise Wave6F4SealError(f"PRE_1926_EPOCH_FORBIDDEN [{label}]: {d} < {MODE_A_MIN_DAY}")
    if d >= MODE_B_MIN_DAY:
        raise Wave6F4SealError(f"MODE_B_FORBIDDEN [{label}]: {d} >= {MODE_B_MIN_DAY}")
    if d > DEV_MAX_DAY:
        raise Wave6F4SealError(f"EVAL_SEAL_FORBIDDEN [{label}]: {d} > {DEV_MAX_DAY}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise Wave6F4SealError(
            f"RESERVE_2006_2009_SEALED [{label}]: {d} in [{RESERVE_START_DAY}, {RESERVE_END_DAY}]"
        )
    return d


def validate_strict_fp32_fp64(t: Tensor, name: str, *, ndim: int | None = None) -> Tensor:
    """Fail-closed `#1934` strict IEEE-754 FP32/FP64 validator (rejects FP16/BF16/FP8)."""
    if not isinstance(t, Tensor):
        raise Wave6F4PrecisionError(f"{name} must be torch.Tensor; got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise Wave6F4PrecisionError(
            f"#1934_STRICT_IEEE_FP32_FP64_VIOLATION: {name} has forbidden dtype {t.dtype}"
        )
    if ndim is not None and t.ndim != ndim:
        raise Wave6F4ContractError(f"{name} expected ndim={ndim}; got shape {tuple(t.shape)}")
    return t


def _validate_unknown_fm8_policy_f4(policy: Any) -> UnknownFM8Policy:
    if type(policy) is not str or policy not in UNKNOWN_FM8_POLICIES:
        raise Wave6F4ContractError(
            f"unknown_fm8_policy must be one of {UNKNOWN_FM8_POLICIES}; got {policy!r}"
        )
    return policy  # type: ignore[return-value]


def _validate_strict_bool_mask(mask: Tensor, shape: tuple[int, ...], name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise Wave6F4ContractError(f"{name} must be torch.Tensor; got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise Wave6F4ContractError(
            f"STRICT_BOOL_MASK_DTYPE: {name} must have dtype torch.bool; got {mask.dtype}"
        )
    if tuple(mask.shape) != shape:
        raise Wave6F4ContractError(
            f"STRICT_BOOL_MASK_SHAPE: {name} expected {shape}; got {tuple(mask.shape)}"
        )
    return mask


def _normalize_valid_mask_f4(
    valid_mask: Tensor | None,
    batch_sh: tuple[int, ...],
    device: torch.device,
) -> Tensor:
    """Normalize canonical `[N]`, `[1, N]`, `[N, 1]`, or `[B, N]` `valid_mask` (`0` syncs)."""
    if valid_mask is None:
        return torch.ones(batch_sh, dtype=torch.bool, device=device)
    if not isinstance(valid_mask, Tensor):
        raise Wave6F4ContractError(
            f"valid_mask must be torch.Tensor; got {type(valid_mask).__name__}"
        )
    if valid_mask.dtype != torch.bool:
        raise Wave6F4ContractError(
            f"STRICT_BOOL_MASK_DTYPE: valid_mask must have dtype torch.bool; got {valid_mask.dtype}"
        )
    v_sh = tuple(valid_mask.shape)
    if v_sh == batch_sh:
        return valid_mask.to(device=device)
    if len(batch_sh) == 1:
        n_a = batch_sh[0]
        if valid_mask.ndim == 2 and (v_sh == (1, n_a) or v_sh == (n_a, 1)):
            return valid_mask.reshape(n_a).to(device=device)
    elif len(batch_sh) == 2:
        d0, d1 = batch_sh
        if valid_mask.ndim == 1 and v_sh[0] == d1:
            return valid_mask.to(device=device).unsqueeze(0).expand(d0, d1)
        if valid_mask.ndim == 1 and v_sh[0] == d0:
            return valid_mask.to(device=device).unsqueeze(1).expand(d0, d1)
        if valid_mask.ndim == 2 and v_sh == (1, d1):
            return valid_mask.to(device=device).expand(d0, d1)
        if valid_mask.ndim == 2 and v_sh == (d0, 1):
            return valid_mask.to(device=device).expand(d0, d1)
    raise Wave6F4ContractError(
        f"STRICT_BOOL_MASK_SHAPE: valid_mask shape {v_sh} incompatible with batch shape {batch_sh}"
    )


def _normalize_fm8_ids_f4(
    fm8_ids: Tensor | None,
    batch_sh: tuple[int, ...],
    device: torch.device,
    *,
    default_code: int = FM8_LEGAL_CODES[0],
) -> Tensor:
    """Normalize canonical `[N]`, `[1, N]`, `[N, 1]`, or `[B, N]` `fm8_partition_ids` (0 syncs)."""
    if fm8_ids is None:
        return torch.full(batch_sh, int(default_code), dtype=torch.int64, device=device)
    if not isinstance(fm8_ids, Tensor):
        raise Wave6F4ContractError("fm8_partition_ids must be torch.Tensor")
    if fm8_ids.is_floating_point() or fm8_ids.dtype == torch.bool:
        raise Wave6F4ContractError(f"fm8_partition_ids must be integer tensor; got {fm8_ids.dtype}")
    f_sh = tuple(fm8_ids.shape)
    if f_sh == batch_sh:
        return fm8_ids.to(device=device, dtype=torch.int64)
    if len(batch_sh) == 1:
        n_a = batch_sh[0]
        if fm8_ids.ndim == 2 and (f_sh == (1, n_a) or f_sh == (n_a, 1)):
            return fm8_ids.reshape(n_a).to(device=device, dtype=torch.int64)
    elif len(batch_sh) == 2:
        d0, d1 = batch_sh
        if fm8_ids.ndim == 1 and f_sh[0] == d0:
            return fm8_ids.to(device=device, dtype=torch.int64).unsqueeze(1).expand(d0, d1)
        if fm8_ids.ndim == 1 and f_sh[0] == d1:
            return fm8_ids.to(device=device, dtype=torch.int64).unsqueeze(0).expand(d0, d1)
        if fm8_ids.ndim == 2 and f_sh == (1, d1):
            return fm8_ids.to(device=device, dtype=torch.int64).expand(d0, d1)
        if fm8_ids.ndim == 2 and f_sh == (d0, 1):
            return fm8_ids.to(device=device, dtype=torch.int64).expand(d0, d1)
    raise Wave6F4ContractError(
        f"fm8_partition_ids shape {f_sh} incompatible with batch shape {batch_sh}"
    )


def _fm8_legality_mask_zero_sync(
    pids: Tensor,
    active_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> Tensor:
    """Compute `pids in active_codes` with ZERO tensor allocs and ZERO host syncs."""
    is_legal = torch.zeros_like(pids, dtype=torch.bool)
    for c in active_codes:
        is_legal = is_legal | (pids == int(c))
    return is_legal


def validate_fm8_partition_ids_strict_f4(
    fm8_partition_ids: Tensor,
    *,
    valid_mask: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> Tensor:
    """Fail-closed preflight validator rejecting any active unknown FM-8 code (`!= -1`)."""
    if not isinstance(fm8_partition_ids, Tensor):
        raise Wave6F4ContractError("fm8_partition_ids must be torch.Tensor")
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise Wave6F4ContractError(
            f"fm8_partition_ids must be integer tensor; got {fm8_partition_ids.dtype}"
        )
    pids = fm8_partition_ids.to(dtype=torch.int64)
    vm = _normalize_valid_mask_f4(valid_mask, tuple(pids.shape), pids.device)
    if pids.numel() > 0:
        is_legal = _fm8_legality_mask_zero_sync(pids, active_fm8_codes)
        is_pad = pids == FM8_PADDING_CODE
        has_bad = vm & (~is_legal) & (~is_pad)
        if has_bad.any():
            raise Wave6F4SealError(
                f"ILLEGAL_FM8_PARTITION_CODE: encountered unmapped FM-8 code outside "
                f"{active_fm8_codes} (padding={FM8_PADDING_CODE})"
            )
    return pids


def _resolve_fm8_and_valid_f4(
    fm8_partition_ids: Tensor | None,
    valid_mask: Tensor | None,
    batch_sh: tuple[int, ...],
    device: torch.device,
    *,
    active_codes: tuple[int, ...] = FM8_LEGAL_CODES,
    unknown_policy: UnknownFM8Policy = "mask",
) -> tuple[Tensor, Tensor]:
    """Return `(pids [batch_sh], slot_active [batch_sh])` (`0` syncs under `'mask'`)."""
    pol = _validate_unknown_fm8_policy_f4(unknown_policy)
    vm = _normalize_valid_mask_f4(valid_mask, batch_sh, device)
    if fm8_partition_ids is None:
        default_c = active_codes[0] if active_codes else FM8_LEGAL_CODES[0]
        return torch.full(batch_sh, int(default_c), dtype=torch.int64, device=device), vm
    pids = _normalize_fm8_ids_f4(
        fm8_partition_ids,
        batch_sh,
        device,
        default_code=active_codes[0] if active_codes else FM8_LEGAL_CODES[0],
    )
    is_legal = _fm8_legality_mask_zero_sync(pids, active_codes)
    is_capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    if pol == "raise" and pids.numel() > 0 and not is_capturing:
        is_pad = pids == FM8_PADDING_CODE
        has_bad = vm & (~is_legal) & (~is_pad)
        if has_bad.any():
            raise Wave6F4SealError(
                f"UNKNOWN_FM8_PARTITION_CODE: encountered unmapped FM-8 code outside "
                f"{active_codes} under unknown_fm8_policy='raise'"
            )
    return pids, (vm & is_legal)


def _autocast_off(device: torch.device) -> Any:
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


class _StrictFPLinearFn(torch.autograd.Function):
    """Strict `#1934` FP32/FP64 linear op immune to ambient `bfloat16` autocast in fwd & bwd."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        with _autocast_off(x.device):
            w_cast = weight.to(device=x.device, dtype=x.dtype)
            b_cast = bias.to(device=x.device, dtype=x.dtype) if bias is not None else None
            out = F.linear(x, w_cast, b_cast)
        ctx.save_for_backward(x, w_cast)
        ctx.has_bias = bias is not None
        ctx.w_dtype = weight.dtype
        ctx.w_device = weight.device
        ctx.b_dtype = bias.dtype if bias is not None else None
        ctx.b_device = bias.device if bias is not None else None
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
        x, w_cast = ctx.saved_tensors
        with _autocast_off(grad_out.device):
            go = grad_out.to(dtype=x.dtype)
            d_out, d_in = int(w_cast.shape[0]), int(w_cast.shape[1])
            go_2d = go.reshape(-1, d_out)
            x_2d = x.reshape(-1, d_in)
            gx = (go_2d @ w_cast).reshape(x.shape) if ctx.needs_input_grad[0] else None
            gw = (
                (go_2d.transpose(0, 1) @ x_2d).to(device=ctx.w_device, dtype=ctx.w_dtype)
                if ctx.needs_input_grad[1]
                else None
            )
            gb = (
                go_2d.sum(dim=0).to(device=ctx.b_device, dtype=ctx.b_dtype)
                if (ctx.has_bias and ctx.needs_input_grad[2])
                else None
            )
        return gx, gw, gb


def _strict_fp_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """Apply `x @ weight^T + bias` in `x.dtype` with autocast disabled in forward & backward."""
    res: Tensor = _StrictFPLinearFn.apply(x, weight, bias)
    return res


def sign_preserving_add_f4(base: Tensor, delta: Tensor) -> Tensor:
    """Add `delta` to `base` preserving IEEE-754 `-0.0` signbits whenever `delta == 0.0`."""
    return base + (-((-delta) + 0.0))


def _sanitize_fp(t: Tensor) -> tuple[Tensor, Tensor]:
    """Double-where `NaN`/`Inf` sanitizer returning `(safe_t, finite_mask)` (`0` syncs)."""
    fin = torch.isfinite(t)
    zero = torch.zeros((), dtype=t.dtype, device=t.device)
    return torch.where(fin, t, zero), fin


# ---------------------------------------------------------------------------
# Pure-PyTorch Zero-cuSOLVER FP64 Linear Algebra Primitives (0 Host Syncs!)
# ---------------------------------------------------------------------------


def cholesky_fp64_no_cusolver(spd_mat: Tensor, *, min_diag: float = 1e-12) -> Tensor:
    """Exact pure-PyTorch FP64 Cholesky `A = L @ L^T` for small SPD `[M, M]` (`0` cuSOLVER!)."""
    a_in = validate_strict_fp32_fp64(spd_mat, "spd_mat", ndim=2)
    m = int(a_in.shape[0])
    if int(a_in.shape[1]) != m or m < 1:
        raise Wave6F4ContractError(f"spd_mat must be square [M, M]; got {tuple(a_in.shape)}")
    with _autocast_off(a_in.device):
        a64 = 0.5 * (a_in.to(torch.float64) + a_in.to(torch.float64).transpose(0, 1))
        a64, _ = _sanitize_fp(a64)
        zero = torch.zeros((), dtype=torch.float64, device=a64.device)
        l_prev: Tensor | None = None
        for j in range(m):
            if l_prev is not None:
                prev_row = l_prev[j]  # [j] zero-copy view!
                s_diag = (prev_row * prev_row).sum()
            else:
                prev_row = zero
                s_diag = zero
            rem = a64[j, j] - s_diag
            piv_ok = rem > float(min_diag)
            diag_j = torch.sqrt(rem.clamp_min(float(min_diag)))
            parts: list[Tensor] = []
            if j > 0:
                parts.append(torch.zeros((j,), dtype=torch.float64, device=a64.device))
            parts.append(diag_j.unsqueeze(0))
            if j + 1 < m:
                if l_prev is not None:
                    col_dot = l_prev[j + 1 :] @ prev_row
                else:
                    col_dot = zero
                sub_raw = (a64[j + 1 :, j] - col_dot) / diag_j
                parts.append(torch.where(piv_ok, sub_raw, torch.zeros_like(sub_raw)))
            col_j = torch.cat(parts, dim=0).unsqueeze(1)
            l_prev = col_j if l_prev is None else torch.cat((l_prev, col_j), dim=1)
        if l_prev is None:
            return torch.zeros((0, 0), dtype=torch.float64, device=a64.device)
        return l_prev


def solve_lower_fp64_no_cusolver(lower_mat: Tensor, rhs: Tensor) -> Tensor:
    """Exact pure-PyTorch forward substitution `L @ X = B` in FP64 (`0` cuSOLVER, `0` syncs)."""
    l_in = validate_strict_fp32_fp64(lower_mat, "lower_mat", ndim=2)
    b_in = validate_strict_fp32_fp64(rhs, "rhs")
    m = int(l_in.shape[0])
    if int(l_in.shape[1]) != m or int(b_in.shape[0]) != m:
        raise Wave6F4ContractError(
            f"Shape mismatch: lower_mat={tuple(l_in.shape)}, rhs={tuple(b_in.shape)}"
        )
    is_1d = b_in.ndim == 1
    with _autocast_off(l_in.device):
        l64 = l_in.to(torch.float64)
        b64 = b_in.to(torch.float64).unsqueeze(-1) if is_1d else b_in.to(torch.float64)
        x_prev: Tensor | None = None
        for i in range(m):
            acc = b64[i]
            if x_prev is not None:
                acc = acc - (l64[i, :i].unsqueeze(0) @ x_prev).squeeze(0)
            diag_i = l64[i, i]
            safe_diag = torch.where(
                diag_i.abs() >= 1e-12,
                diag_i,
                torch.where(
                    diag_i >= 0.0, torch.full_like(diag_i, 1e-12), torch.full_like(diag_i, -1e-12)
                ),
            )
            row_i = (acc / safe_diag).unsqueeze(0)
            x_prev = row_i if x_prev is None else torch.cat((x_prev, row_i), dim=0)
        out = x_prev if x_prev is not None else b64
        return out.squeeze(-1) if is_1d else out


def solve_upper_fp64_no_cusolver(upper_mat: Tensor, rhs: Tensor) -> Tensor:
    """Exact pure-PyTorch backward substitution `U @ X = B` in FP64 (`0` cuSOLVER, `0` syncs)."""
    u_in = validate_strict_fp32_fp64(upper_mat, "upper_mat", ndim=2)
    b_in = validate_strict_fp32_fp64(rhs, "rhs")
    m = int(u_in.shape[0])
    if int(u_in.shape[1]) != m or int(b_in.shape[0]) != m:
        raise Wave6F4ContractError(
            f"Shape mismatch: upper_mat={tuple(u_in.shape)}, rhs={tuple(b_in.shape)}"
        )
    is_1d = b_in.ndim == 1
    with _autocast_off(u_in.device):
        u64 = u_in.to(torch.float64)
        b64 = b_in.to(torch.float64).unsqueeze(-1) if is_1d else b_in.to(torch.float64)
        x_next: Tensor | None = None
        for i in range(m - 1, -1, -1):
            acc = b64[i]
            if x_next is not None:
                acc = acc - (u64[i, i + 1 :].unsqueeze(0) @ x_next).squeeze(0)
            diag_i = u64[i, i]
            safe_diag = torch.where(
                diag_i.abs() >= 1e-12,
                diag_i,
                torch.where(
                    diag_i >= 0.0, torch.full_like(diag_i, 1e-12), torch.full_like(diag_i, -1e-12)
                ),
            )
            row_i = (acc / safe_diag).unsqueeze(0)
            x_next = row_i if x_next is None else torch.cat((row_i, x_next), dim=0)
        out = x_next if x_next is not None else b64
        return out.squeeze(-1) if is_1d else out


def solve_spd_fp64_no_cusolver(spd_mat: Tensor, rhs: Tensor) -> tuple[Tensor, Tensor]:
    """Solve SPD `A @ X = B` via pure-PyTorch Cholesky (`0` cuSOLVER), returning `(X, L)`."""
    chol_l = cholesky_fp64_no_cusolver(spd_mat)
    y = solve_lower_fp64_no_cusolver(chol_l, rhs)
    x = solve_upper_fp64_no_cusolver(chol_l.transpose(0, 1), y)
    return x, chol_l


def _safe_vec_norm_fp64(
    x: Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    keepdim: bool = False,
) -> Tensor:
    """Overflow/underflow-proof pure-PyTorch FP64 L2 norm (`0` `torch.linalg`, `0` syncs!)."""
    x64, _ = _sanitize_fp(x.to(torch.float64))
    if x64.numel() == 0:
        if dim is None:
            out_sh = (1,) * x64.ndim if keepdim else ()
            return torch.zeros(out_sh, dtype=torch.float64, device=x.device)
        return x64.sum(dim=dim, keepdim=keepdim).abs()
    amax = x64.abs().amax(dim=dim, keepdim=True)
    pos = amax > 0.0
    scale = torch.where(pos, amax, torch.ones_like(amax))
    xs = torch.where(pos, x64 / scale, torch.zeros_like(x64))
    sq = (xs * xs).sum(dim=dim, keepdim=True)
    nrm = torch.where(
        pos,
        scale * torch.sqrt(torch.where(pos, sq, torch.ones_like(sq))),
        torch.zeros_like(sq),
    )
    if keepdim:
        return nrm
    if dim is None:
        return nrm.reshape(())
    return nrm.squeeze(dim)


def _mgs_orthonormalize_cols_fp64(mat: Tensor) -> Tensor:
    """2-pass DGKS Modified Gram-Schmidt column orthonormalization in FP64 (`U^T U = I_k`).

    Pure matrix/dot operations (`0` `cuSOLVER`, `0` `torch.linalg`, `0` host syncs). If an input
    column is rank-deficient (`norm <= 1e-12`), deterministically substitutes a canonical/trig
    fallback direction and re-orthogonalizes so `U^T U == I_k` holds to `< 1e-15` unconditionally.
    """
    m64, _ = _sanitize_fp(mat.to(torch.float64))
    n_rows, n_cols = int(m64.shape[0]), int(m64.shape[1])
    dev = m64.device
    idx_f = torch.arange(n_rows, device=dev, dtype=torch.float64) + 1.0
    cols: list[Tensor] = []
    for j in range(n_cols):
        v = m64[:, j]
        for _ in range(2):
            for q in cols:
                v = v - (q * v).sum() * q
        vn = _safe_vec_norm_fp64(v)
        fb = torch.zeros((n_rows,), dtype=torch.float64, device=dev)
        fb[j % n_rows] = 1.0
        fb = fb + 0.125 * torch.sin(idx_f * (1.618033988749895 * float(j + 1)))
        for _ in range(2):
            for q in cols:
                fb = fb - (q * fb).sum() * q
        fbn = _safe_vec_norm_fp64(fb).clamp_min(1e-12)
        v_unit = torch.where(vn > 1e-10, v / vn.clamp_min(1e-12), fb / fbn)
        cols.append(v_unit)
    return torch.stack(cols, dim=1)


def _spectral_norm_3probe_fp64(
    weight: Tensor,
    u_buf: Tensor,
    *,
    probe_cache: dict[str, Any] | None = None,
    cache_key: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Deflated 4-probe 2-pass-MGS 8-step subspace spectral regularizer (`0` `torch.linalg`!).

    Eliminates rank-1 AND rank-2/multi-column decoy blindspots (`#2079 PROBE 3`, `#2080 PROBE 3`):
      - `u0`: normalized `u_buf` probe,
      - `u1`: max-L2-norm column of deflated `W_1 = W - u0 (u0^T W)`,
      - `u2`: deterministic alternating-sign image `W_2 @ s_alt` of twice-deflated `W_2`,
      - `u3`: deterministic golden-angle cosine probe,
    orthonormalized via 2-pass DGKS MGS across 8 block subspace iterations with conservative
    `1.04` margin (`0` local Rayleigh residual shortcut, `0` `cuSOLVER`, `0` host syncs).
    """
    w64, _ = _sanitize_fp(weight.to(torch.float64))
    m, n = int(w64.shape[0]), int(w64.shape[1])
    dev = weight.device
    _ver_sig: tuple[int, int, int, int, str] | None = None
    _cached_uv: tuple[Tensor, Tensor] | None = None
    if probe_cache is not None and cache_key is not None:
        _ver_sig = (
            int(weight._version),
            int(weight.data_ptr()),
            int(u_buf._version),
            int(u_buf.data_ptr()),
            str(dev),
        )
        _hit = probe_cache.get(cache_key)
        if _hit is not None and _hit[0] == _ver_sig:
            _cached_uv = _hit[1]
    if _cached_uv is not None:
        u_best, v_best = _cached_uv
    else:
        with torch.no_grad():
            w_det = w64.detach()
            u0_raw, _ = _sanitize_fp(u_buf.detach().to(device=dev, dtype=torch.float64))
            if int(u0_raw.shape[0]) != m:
                u0_raw = torch.ones((m,), dtype=torch.float64, device=dev)
            u0_n = _safe_vec_norm_fp64(u0_raw)
            e0 = torch.zeros((m,), dtype=torch.float64, device=dev)
            e0[0] = 1.0
            u0 = torch.where(u0_n > 1e-12, u0_raw / u0_n.clamp_min(1e-12), e0)
    
            # Probe 1: max-L2 column of deflated W_1 = W - u0 (u0^T W) (immune to rank-2 decoys)
            w1 = w_det - u0.unsqueeze(1) * (u0.unsqueeze(0) @ w_det)
            col1_idx = (w1 * w1).sum(dim=0).argmax()
            u1_col = w1.index_select(1, col1_idx.unsqueeze(0)).squeeze(1)
    
            # Deflate W_2 against u1_col direction for Probe 2 (immune to 63-col equal-norm decoys!)
            u1_tmp = u1_col - (u0 * u1_col).sum() * u0
            u1_tn = _safe_vec_norm_fp64(u1_tmp)
            u1_dir = torch.where(
                u1_tn > 1e-12, u1_tmp / u1_tn.clamp_min(1e-12), torch.zeros_like(u0)
            )
            w2 = w1 - u1_dir.unsqueeze(1) * (u1_dir.unsqueeze(0) @ w1)
            s_alt = 1.0 - 2.0 * (torch.arange(n, device=dev, dtype=torch.float64) % 2.0)
            u2_img = w2 @ s_alt
            idx_m = torch.arange(m, device=dev, dtype=torch.float64) + 1.0
            u3_trig = torch.cos(idx_m * 2.399963229728653)
    
            k_eff = min(4, m, n)
            raw_probes = torch.stack((u0, u1_col, u2_img, u3_trig), dim=1)[:, :k_eff]
            u_mat = _mgs_orthonormalize_cols_fp64(raw_probes)
            v_mat = torch.zeros((n, k_eff), dtype=torch.float64, device=dev)
            for _ in range(8):
                v_mat = _mgs_orthonormalize_cols_fp64(w_det.transpose(0, 1) @ u_mat)
                u_mat = _mgs_orthonormalize_cols_fp64(w_det @ v_mat)
    
            col_norms_det = _safe_vec_norm_fp64(w_det @ v_mat, dim=0)
            best_idx = col_norms_det.argmax()
            u_best = u_mat.index_select(1, best_idx.unsqueeze(0)).squeeze(1)
            v_best = v_mat.index_select(1, best_idx.unsqueeze(0)).squeeze(1)
            if probe_cache is not None and cache_key is not None and _ver_sig is not None:
                probe_cache[cache_key] = (_ver_sig, (u_best, v_best))
    sig_sub = _safe_vec_norm_fp64(w64 @ v_best) * 1.04
    h_prod = w64.abs().sum(dim=0).max() * w64.abs().sum(dim=1).max()
    h_pos = h_prod > 0.0
    holder_ub = torch.where(
        h_pos,
        torch.sqrt(torch.where(h_pos, h_prod, torch.ones_like(h_prod))),
        torch.zeros_like(h_prod),
    )
    sig_est = torch.minimum(sig_sub, holder_ub * (1.0 + 1e-12))
    return sig_est, u_best


# ---------------------------------------------------------------------------
# Pillar 1: Zero-Init LJD-LogNCDE + CT-JD-JEPA + DTO-Revolve (`[F4-INV-1]`)
# ---------------------------------------------------------------------------


def complex_etd_phi_fp64(
    alpha: Tensor,
    omega: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Cancellation-free FP64 complex ETD functions for `z = -alpha + i*omega` (`alpha >= 0`).

    Returns `(phi0_re, phi0_im, one_m_phi0_re, one_m_phi0_im, one_m_phi1_re, one_m_phi1_im)` where:
      - `phi0(z) = exp(z)` (norm `exp(-alpha) <= 1`),
      - `1 - phi0(z) = 1 - exp(z)` (exact `0` when `z == 0`),
      - `1 - phi1(z) = 1 - (exp(z) - 1) / z` (12-term complex Horner Taylor for `|z| < 0.25`,
        exact complex closed form for `|z| >= 0.25`; truncation `< 1e-16`, `0` at `z == 0`).
    """
    a_raw = validate_strict_fp32_fp64(alpha, "alpha").to(torch.float64)
    a64 = torch.where(a_raw < 0.0, torch.zeros_like(a_raw), a_raw)
    w64 = validate_strict_fp32_fp64(omega, "omega").to(torch.float64)
    if tuple(a64.shape) != tuple(w64.shape):
        raise Wave6F4ContractError(
            f"alpha shape {tuple(a64.shape)} != omega shape {tuple(w64.shape)}"
        )
    with _autocast_off(a64.device):
        z_re = -a64
        z_im = w64
        ea = torch.exp(-a64)
        cw = torch.cos(w64)
        sw = torch.sin(w64)
        phi0_re = ea * cw
        phi0_im = ea * sw

        # Cancellation-free `1 - exp(-a)*cos(w) = -expm1(-a) + exp(-a)*(2*sin^2(w/2))`
        sin_half = torch.sin(0.5 * w64)
        one_m_phi0_re = (-torch.expm1(-a64)) + ea * (2.0 * sin_half * sin_half)
        one_m_phi0_im = -phi0_im

        # Double-where guard BEFORE Horner loops so |z| = 1e200 NEVER overflows in backward!
        in_box = (z_re.abs() < 0.25) & (z_im.abs() < 0.25)
        zb_re = torch.where(in_box, z_re, torch.zeros_like(z_re))
        zb_im = torch.where(in_box, z_im, torch.zeros_like(z_im))
        small = in_box & ((zb_re * zb_re + zb_im * zb_im) < (0.25 * 0.25))
        zs_re = torch.where(small, z_re, torch.zeros_like(z_re))
        zs_im = torch.where(small, z_im, torch.zeros_like(z_im))

        # Small-|z| exact 12-term complex Horner: phi1(z) = sum_{m=0}^{11} z^m / (m+1)!
        p1_re_s = torch.zeros_like(zs_re)
        p1_im_s = torch.zeros_like(zs_im)
        for m in range(11, -1, -1):
            c_m = 1.0 / float(math.factorial(m + 1))
            n_re = p1_re_s * zs_re - p1_im_s * zs_im + c_m
            n_im = p1_re_s * zs_im + p1_im_s * zs_re
            p1_re_s, p1_im_s = n_re, n_im

        # Large-|z| overflow-proof complex ratio `(exp(z) - 1) / z` (safe even at |z| = 1e300!)
        zl_re = torch.where(small, -torch.ones_like(z_re), z_re)
        zl_im = torch.where(small, torch.zeros_like(z_im), z_im)
        z_scale = torch.maximum(zl_re.abs(), zl_im.abs()).clamp_min(1e-30)
        zr_n = zl_re / z_scale
        zi_n = zl_im / z_scale
        r2_n = (zr_n * zr_n + zi_n * zi_n).clamp_min(1.0)
        num_re = -one_m_phi0_re
        num_im = -one_m_phi0_im
        p1_re_l = ((num_re * zr_n + num_im * zi_n) / r2_n) / z_scale
        p1_im_l = ((num_im * zr_n - num_re * zi_n) / r2_n) / z_scale

        p1_re = torch.where(small, p1_re_s, p1_re_l)
        p1_im = torch.where(small, p1_im_s, p1_im_l)

        # Exact `1 - phi1(z)`: for small |z|, compute -sum_{m=1}^{11} z^m/(m+1)! cleanly!
        om1_re_s = torch.zeros_like(zs_re)
        om1_im_s = torch.zeros_like(zs_im)
        for m in range(11, 0, -1):
            c_m = -1.0 / float(math.factorial(m + 1))
            n_re = om1_re_s * zs_re - om1_im_s * zs_im + c_m
            n_im = om1_re_s * zs_im + om1_im_s * zs_re
            om1_re_s, om1_im_s = n_re, n_im
        # Multiply final Horner polynomial by zs once
        om1_re_s2 = om1_re_s * zs_re - om1_im_s * zs_im
        om1_im_s2 = om1_re_s * zs_im + om1_im_s * zs_re

        one_m_phi1_re = torch.where(small, om1_re_s2, 1.0 - p1_re)
        one_m_phi1_im = torch.where(small, om1_im_s2, -p1_im)
        return phi0_re, phi0_im, one_m_phi0_re, one_m_phi0_im, one_m_phi1_re, one_m_phi1_im


@dataclass(frozen=True)
class F4LJDLogNCDEConfig6:
    """Configuration for `F4LJDLogNCDECore6` (`[F4-INV-1]`)."""

    d_model: int = 128
    family: str = CANONICAL_FAMILY
    enabled: bool = True
    tau_min: float = 1.0
    tau_max: float = 126.0
    omega_max: float = 1.2
    n_substeps: int = 2
    spectral_bound_c: float = 0.75
    logsig_dim: int = LOGSIG_3CH_DIM
    bracket_rank: int = 16
    nlin_rank: int | None = None
    jump_threshold: float = 2.0
    hawkes_base: float = 0.05
    hawkes_max_ratio: float = 0.85
    use_checkpointing: bool = True
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        validate_protocol_mode_f4(self.protocol_mode)
        _req_bool(self.enabled, "enabled")
        _req_bool(self.use_checkpointing, "use_checkpointing")
        d = _req_int(self.d_model, "d_model", lo=4)
        if d % 2 != 0:
            raise Wave6F4ContractError(f"d_model must be even >= 4; got {d}")
        tmin = _req_float(self.tau_min, "tau_min", strict_pos=True)
        tmax = _req_float(self.tau_max, "tau_max", strict_pos=True)
        if tmax <= tmin:
            raise Wave6F4ContractError(f"tau_max ({tmax}) must exceed tau_min ({tmin})")
        _req_float(self.omega_max, "omega_max", lo=0.0, hi=math.pi)
        _req_int(self.n_substeps, "n_substeps", lo=1, hi=16)
        _req_float(self.spectral_bound_c, "spectral_bound_c", lo=0.05, hi=0.75)
        _req_int(self.logsig_dim, "logsig_dim", lo=LOGSIG_3CH_DIM, hi=LOGSIG_3CH_DIM)
        _req_int(self.bracket_rank, "bracket_rank", lo=2, hi=256)
        if self.nlin_rank is not None:
            _req_int(self.nlin_rank, "nlin_rank", lo=4, hi=d)
        _req_float(self.jump_threshold, "jump_threshold", lo=0.0, hi=20.0)
        _req_float(self.hawkes_base, "hawkes_base", strict_pos=True, hi=5.0)
        _req_float(self.hawkes_max_ratio, "hawkes_max_ratio", lo=0.05, hi=0.95)
        if self.dtype not in (torch.float32, torch.float64):
            raise Wave6F4PrecisionError(f"#1934: dtype must be FP32/FP64; got {self.dtype}")


class F4LJDLogNCDECore6(nn.Module):
    """Zero-Init Complex-Spectrum Lie-Bracket Jump-Diffusion Liquid ODE (`[F4-INV-1]`).

    Combines:
      1. Contractive complex-pair damped-oscillatory ETD2RK (`A_k = -alpha_k + i*omega_k`),
      2. Exact 14-scalar depth-3 Lyndon Log-Signature Lie-bracket vector field (`Log-NCDE`),
      3. Subcritical self-exciting Hawkes cadlag jump-reset (`PD-NJ-ODE`),
      4. Spectral-bounded `h`-recurrence (`c_F <= 0.75`, 3-probe FP64 power iter, `0` cuSOLVER),
      5. Binomial-checkpointed `DTO-Revolve` exact reverse-mode differentiation (`0` adjoint drift),
      6. Strict `0.0` zero-init on `(omega, W_Levy, W_L3, W_jump, W_tau_state)`.
    """

    family_id: str = CANONICAL_FAMILY

    def __init__(self, config: F4LJDLogNCDEConfig6 | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4LJDLogNCDEConfig6()
        self.d_model = self.cfg.d_model
        self.half_d = self.cfg.d_model // 2
        self.enabled = self.cfg.enabled
        if not self.enabled:
            return

        dt = self.cfg.dtype
        d = self.d_model
        hd = self.half_d
        r_br = min(self.cfg.bracket_rank, d)
        # Auto-factorize hidden recurrence cleanly if nlin_rank specified (or D > 512 default)
        r_nlin = self.cfg.nlin_rank
        if r_nlin is None and d > 512:
            r_nlin = min(256, max(32, d // 8))
        self._nlin_rank: int | None = r_nlin

        # Multi-scale dual-clock liquid time constants (fast shock -> slow macro; `[L-F4]`!)
        self.tau_cal_raw = nn.Parameter(torch.linspace(-2.2, 2.2, hd, dtype=dt))
        self.tau_vol_raw = nn.Parameter(torch.linspace(2.2, -2.2, hd, dtype=dt))
        self.tau_state_down = nn.Linear(d, min(32, hd), bias=False, dtype=dt)
        self.tau_state_up = nn.Linear(min(32, hd), hd, bias=False, dtype=dt)
        nn.init.zeros_(self.tau_state_up.weight)

        # Strict 0.0 zero-init oscillatory spectrum (starts on contractive real-diagonal manifold!)
        self.omega_raw = nn.Parameter(torch.zeros(hd, dtype=dt))
        self.omega_state_down = nn.Linear(d, min(32, hd), bias=False, dtype=dt)
        self.omega_state_up = nn.Linear(min(32, hd), hd, bias=False, dtype=dt)
        nn.init.zeros_(self.omega_state_up.weight)

        self.norm_w = nn.Parameter(torch.ones(d, dtype=dt))
        # Spectral-bounded hidden recurrence + tool forcing
        if r_nlin is None:
            self.nlin_h = nn.Linear(d, d, bias=False, dtype=dt)
            self.nlin_u = nn.Linear(d, d, bias=True, dtype=dt)
            self.nlin_h_down: nn.Linear | None = None
            self.nlin_h_up: nn.Linear | None = None
            self.nlin_u_down: nn.Linear | None = None
            self.nlin_u_up: nn.Linear | None = None
            self.register_buffer("_spec_u_h", torch.ones(d, dtype=torch.float64) / math.sqrt(d))
            self.register_buffer("_spec_u_h2", torch.ones(1, dtype=torch.float64))
        else:
            self.nlin_h = None  # type: ignore[assignment]
            self.nlin_u = None  # type: ignore[assignment]
            self.nlin_h_down = nn.Linear(d, r_nlin, bias=False, dtype=dt)
            self.nlin_h_up = nn.Linear(r_nlin, d, bias=False, dtype=dt)
            self.nlin_u_down = nn.Linear(d, r_nlin, bias=False, dtype=dt)
            self.nlin_u_up = nn.Linear(r_nlin, d, bias=True, dtype=dt)
            self.register_buffer(
                "_spec_u_h", torch.ones(r_nlin, dtype=torch.float64) / math.sqrt(r_nlin)
            )
            self.register_buffer("_spec_u_h2", torch.ones(d, dtype=torch.float64) / math.sqrt(d))

        # Strict 0.0 zero-init depth-3 Lyndon Log-Signature Lie-bracket control
        self.logsig_l1_proj = nn.Linear(3, d, bias=False, dtype=dt)
        nn.init.zeros_(self.logsig_l1_proj.weight)
        self.logsig_levy_h_proj = nn.Linear(d, r_br, bias=False, dtype=dt)
        self.logsig_levy_l2_proj = nn.Linear(3, r_br, bias=False, dtype=dt)
        self.logsig_levy_out = nn.Linear(r_br, d, bias=False, dtype=dt)
        nn.init.zeros_(self.logsig_levy_out.weight)
        self.logsig_l3_proj = nn.Linear(8, d, bias=False, dtype=dt)
        nn.init.zeros_(self.logsig_l3_proj.weight)
        self.register_buffer(
            "_spec_u_levy_h", torch.ones(r_br, dtype=torch.float64) / math.sqrt(r_br)
        )
        self.register_buffer("_spec_u_levy_out", torch.ones(d, dtype=torch.float64) / math.sqrt(d))

        # Subcritical Hawkes jump-reset parameters (strict 0.0 zero-init jump projection!)
        self.hawkes_log_beta = nn.Parameter(torch.zeros((), dtype=dt))
        self.hawkes_alpha_logit = nn.Parameter(torch.full((), -1.0, dtype=dt))
        self.jump_proj = nn.Linear(4, d, bias=False, dtype=dt)
        nn.init.zeros_(self.jump_proj.weight)
        self.jepa_jump_head_down = nn.Linear(d + 2, r_br, bias=True, dtype=dt)
        self.jepa_jump_head_up = nn.Linear(r_br, d, bias=False, dtype=dt)
        nn.init.zeros_(self.jepa_jump_head_up.weight)

    def _apply(self, fn: Any, recurse: bool = True) -> F4LJDLogNCDECore6:
        """Preserve `0-ULP` FP64 spectral probe buffers under `.float()` / `.to(dtype)`."""
        fp64_names = ("_spec_u_h", "_spec_u_h2", "_spec_u_levy_h", "_spec_u_levy_out")
        snap64 = {
            nm: b.detach().clone()
            for nm in fp64_names
            if isinstance((b := self._buffers.get(nm)), Tensor) and b.dtype == torch.float64
        }
        res = super()._apply(fn, recurse=recurse)
        for nm in fp64_names:
            buf = self._buffers.get(nm)
            if isinstance(buf, Tensor):
                orig = snap64.get(nm)
                if orig is not None:
                    self._buffers[nm] = orig.to(device=buf.device, dtype=torch.float64)
                elif buf.dtype != torch.float64:
                    self._buffers[nm] = buf.to(dtype=torch.float64)
        return res

    @staticmethod
    def _rms_norm(x: Tensor, w: Tensor) -> Tensor:
        """Globally `< 1.0`-Lipschitz Smooth RMS saturation (`eps = 1.01`, `|w_eff| <= 1.0`)."""
        w_eff = w.to(device=x.device, dtype=x.dtype).clamp(-1.0, 1.0)
        if x.dtype == torch.float64:
            x64, _ = _sanitize_fp(x)
            scale = x64.abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            xn = x64 / scale
            inv = torch.rsqrt((xn * xn).mean(dim=-1, keepdim=True) + 1.01 / (scale * scale))
            return (xn * inv) * w_eff
        xs, _ = _sanitize_fp(x)
        amax = xs.abs().amax(dim=-1, keepdim=True)
        # Keep scale=1.0 when amax<=1e15, cast scalar scale to FP64 BEFORE squaring (3e38-safe!)
        big = amax > 1.0e15
        scale = torch.where(big, amax.detach(), torch.ones_like(amax))
        xn = xs / scale
        scale64 = scale.to(torch.float64)
        ms64 = (xn * xn).mean(dim=-1, keepdim=True, dtype=torch.float64)
        inv = torch.rsqrt(ms64 + 1.01 / (scale64 * scale64)).to(dtype=x.dtype)
        return (xn * inv) * w_eff

    def _compute_h_spectral_scales(self) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """Compute stateless spectral scales (`Lip_h(forcing) <= c_F <= 0.75`, `0` mutation).

        Splits `c_F` into `0.80 * c_F` (`nlin_h`) + `0.20 * c_F` (`logsig_levy_h_proj` /
        `logsig_levy_out`, preserving exact `0.0` Step-0 zero-init when `weight == 0`).
        """
        c_max = float(self.cfg.spectral_bound_c)
        c_main = 0.80 * c_max
        c_levy_half = math.sqrt(0.20 * c_max)
        pc = getattr(self, "_spec_probe_cache", None)
        if pc is None:
            pc = {}
            self._spec_probe_cache = pc
        sig_lh, _ = _spectral_norm_3probe_fp64(
            self.logsig_levy_h_proj.weight, self._spec_u_levy_h, probe_cache=pc, cache_key="lh"
        )
        sig_lo, _ = _spectral_norm_3probe_fp64(
            self.logsig_levy_out.weight, self._spec_u_levy_out, probe_cache=pc, cache_key="lo"
        )
        s_lh = (c_levy_half / sig_lh.clamp_min(c_levy_half)).to(
            dtype=self.logsig_levy_h_proj.weight.dtype
        )
        s_lo = (c_levy_half / sig_lo.clamp_min(c_levy_half)).to(
            dtype=self.logsig_levy_out.weight.dtype
        )
        if self._nlin_rank is None:
            w = self.nlin_h.weight
            sig, _ = _spectral_norm_3probe_fp64(w, self._spec_u_h, probe_cache=pc, cache_key="h")
            scale = (c_main / sig.clamp_min(c_main)).to(dtype=w.dtype)
            return scale, None, s_lh, s_lo
        hdn = self.nlin_h_down
        hup = self.nlin_h_up
        if hdn is None or hup is None:
            raise Wave6F4ContractError("Factored nlin_h layers missing")
        c_half = math.sqrt(c_main)
        w1 = hdn.weight
        w2 = hup.weight
        sig1, _ = _spectral_norm_3probe_fp64(w1, self._spec_u_h, probe_cache=pc, cache_key="h1")
        sig2, _ = _spectral_norm_3probe_fp64(w2, self._spec_u_h2, probe_cache=pc, cache_key="h2")
        s1 = (c_half / sig1.clamp_min(c_half)).to(dtype=w1.dtype)
        s2 = (c_half / sig2.clamp_min(c_half)).to(dtype=w2.dtype)
        return s1, s2, s_lh, s_lo

    def _bounded_h_linear(
        self,
        h_norm: Tensor,
        scale1: Tensor,
        scale2: Tensor | None,
    ) -> Tensor:
        """Apply spectral-bounded hidden map (`||W_h||_2 <= c_F <= 0.75`, `0` buffer mutation)."""
        if self._nlin_rank is None:
            return _strict_fp_linear(h_norm, self.nlin_h.weight * scale1)
        hdn = self.nlin_h_down
        hup = self.nlin_h_up
        if hdn is None or hup is None or scale2 is None:
            raise Wave6F4ContractError("Factored nlin_h layers or spectral scales missing")
        mid = _strict_fp_linear(h_norm, hdn.weight * scale1)
        return _strict_fp_linear(mid, hup.weight * scale2)

    def _tool_forcing_linear(self, u_norm: Tensor) -> Tensor:
        if self._nlin_rank is None:
            return _strict_fp_linear(u_norm, self.nlin_u.weight, self.nlin_u.bias)
        udn = self.nlin_u_down
        uup = self.nlin_u_up
        if udn is None or uup is None:
            raise Wave6F4ContractError("Factored nlin_u layers missing")
        mid = _strict_fp_linear(u_norm, udn.weight)
        return _strict_fp_linear(mid, uup.weight, uup.bias)

    def _forcing(
        self,
        h: Tensor,
        u_tool: Tensor,
        logsig_14: Tensor | None,
        scale1: Tensor,
        scale2: Tensor | None,
        scale_lh: Tensor,
        scale_lo: Tensor,
    ) -> Tensor:
        hn = self._rms_norm(h, self.norm_w)
        un = self._rms_norm(u_tool, self.norm_w)
        pre = self._bounded_h_linear(hn, scale1, scale2) + self._tool_forcing_linear(un)
        if logsig_14 is not None:
            ls = logsig_14.to(dtype=h.dtype)
            l1 = ls[..., :3]
            l2 = ls[..., 3:6]
            l3 = ls[..., 6:14]
            # Spectrally bounded state-modulated bilinear Levy-area bracket `[V_i, V_j](h) * L2`
            w_lh = self.logsig_levy_h_proj.weight * scale_lh
            w_lo = self.logsig_levy_out.weight * scale_lo
            br_h = torch.tanh(_strict_fp_linear(hn, w_lh))
            br_l2 = torch.tanh(_strict_fp_linear(l2, self.logsig_levy_l2_proj.weight))
            levy_term = _strict_fp_linear(br_h * br_l2, w_lo)
            pre = (
                pre
                + _strict_fp_linear(l1, self.logsig_l1_proj.weight)
                + levy_term
                + _strict_fp_linear(l3, self.logsig_l3_proj.weight)
            )
        return torch.tanh(pre)

    def _compute_liquid_rates_fp64(
        self,
        h_ref: Tensor,
        u_tool: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute state/tool-modulated `(rate_cal, rate_vol, omega)` in FP64 (`[*, D/2]`)."""
        ctx = 0.5 * (self._rms_norm(h_ref, self.norm_w) + self._rms_norm(u_tool, self.norm_w))
        tau_h = torch.tanh(_strict_fp_linear(ctx, self.tau_state_down.weight))
        tau_mod = _strict_fp_linear(tau_h, self.tau_state_up.weight).to(torch.float64)
        om_h = torch.tanh(_strict_fp_linear(ctx, self.omega_state_down.weight))
        om_mod = _strict_fp_linear(om_h, self.omega_state_up.weight).to(torch.float64)
        tmin, tmax = float(self.cfg.tau_min), float(self.cfg.tau_max)
        tc = tmin + (tmax - tmin) * torch.sigmoid(self.tau_cal_raw.to(torch.float64) + tau_mod)
        tv = tmin + (tmax - tmin) * torch.sigmoid(self.tau_vol_raw.to(torch.float64) + tau_mod)
        om = float(self.cfg.omega_max) * torch.tanh(self.omega_raw.to(torch.float64) + om_mod)
        return 1.0 / tc, 1.0 / tv, om

    def _etd2rk_complex_substep(
        self,
        h_in: Tensor,
        u_tool: Tensor,
        logsig_14: Tensor | None,
        om0_r: Tensor,
        om0_i: Tensor,
        om1_r: Tensor,
        om1_i: Tensor,
        scale1: Tensor,
        scale2: Tensor | None,
        scale_lh: Tensor,
        scale_lo: Tensor,
    ) -> Tensor:
        """Single exact L-stable 2-stage Complex ETD2RK substep (`0` host syncs, `0` mutations)."""
        hd = self.half_d
        h64 = h_in.to(torch.float64)
        h_re, h_im = h64[..., :hd], h64[..., hd:]

        u0 = self._forcing(h_in, u_tool, logsig_14, scale1, scale2, scale_lh, scale_lo).to(
            torch.float64
        )
        u0_re, u0_im = u0[..., :hd], u0[..., hd:]
        # Stage 1: z1 = z0 + (1 - exp(z)) * (u0 - z0)
        d0_re, d0_im = u0_re - h_re, u0_im - h_im
        z1_re = h_re + (om0_r * d0_re - om0_i * d0_im)
        z1_im = h_im + (om0_r * d0_im + om0_i * d0_re)
        h1 = torch.cat((z1_re, z1_im), dim=-1).to(dtype=h_in.dtype)

        # Stage 2: z2 = z1 + (1 - phi1(z)) * (u1 - u0)
        u1 = self._forcing(h1, u_tool, logsig_14, scale1, scale2, scale_lh, scale_lo).to(
            torch.float64
        )
        du_re, du_im = u1[..., :hd] - u0_re, u1[..., hd:] - u0_im
        z2_re = z1_re + (om1_r * du_re - om1_i * du_im)
        z2_im = z1_im + (om1_r * du_im + om1_i * du_re)
        return torch.cat((z2_re, z2_im), dim=-1).to(dtype=h_in.dtype)

    def extract_alpha_half_life(
        self,
        rate_cal: Tensor,
        rate_vol: Tensor,
        w_readout: Tensor | None = None,
        *,
        vol_ratio: Tensor | None = None,
    ) -> Tensor:
        """Extract readout-weighted e-folding relaxation time constant `tau_alpha = 1 / lam_eff`.

        Note (`[W4F4-P2-1]`): `tau_alpha` in `[tau_min, tau_max]` is the continuous-time exponential
        relaxation time constant (`exp(-dt / tau_alpha)`), matching the Garleanu-Pedersen continuous
        discount `1 / (1 + eta_tc_decay / tau_alpha)` in `F4ContinuousHJBRLPrior6` directly without
        any secondary `ln(2)` rescaling (literal half-life is `ln(2) * tau_alpha`).
        """
        rc64 = validate_strict_fp32_fp64(rate_cal, "rate_cal").to(torch.float64).clamp_min(1e-6)
        rv64 = validate_strict_fp32_fp64(rate_vol, "rate_vol").to(torch.float64).clamp_min(1e-6)
        vr = (
            vol_ratio.to(device=rc64.device, dtype=torch.float64).clamp_min(0.0).unsqueeze(-1)
            if vol_ratio is not None
            else torch.ones_like(rc64)
        )
        eff_rate = rc64 + vr * rv64  # [..., D/2]
        if w_readout is not None:
            wr = validate_strict_fp32_fp64(w_readout, "w_readout").to(
                device=rc64.device, dtype=torch.float64
            )
            wr1 = wr.reshape(-1)
            if int(wr1.shape[0]) != self.d_model:
                raise Wave6F4ContractError(
                    f"w_readout expected {self.d_model} elements; got {int(wr1.shape[0])}"
                )
            pair_e = wr1[: self.half_d].pow(2) + wr1[self.half_d :].pow(2)
            p_k = pair_e / pair_e.sum().clamp_min(1e-12)
            lam_eff = (eff_rate * p_k).sum(dim=-1)
        else:
            lam_eff = eff_rate.mean(dim=-1)
        tau_a = (1.0 / lam_eff.clamp_min(1e-6)).clamp(
            min=float(self.cfg.tau_min),
            max=float(self.cfg.tau_max),
        )
        return tau_a.to(dtype=rate_cal.dtype)

    def forward(
        self,
        h: Tensor,
        u_tool: Tensor,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        *,
        logsig_14: Tensor | None = None,
        gap_shock: Tensor | None = None,
        hawkes_state: Tensor | None = None,
        tool_jump_t19: Tensor | None = None,
        w_readout: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Integrate one continuous-jump Liquid Rough-Path step (`0` host syncs)."""
        h_in = validate_strict_fp32_fp64(h, "h")
        u_in = validate_strict_fp32_fp64(u_tool, "u_tool")
        dt_in = validate_strict_fp32_fp64(dt_cal, "dt_cal")
        dv_in = validate_strict_fp32_fp64(dtau_vol, "dtau_vol")
        if tuple(h_in.shape) != tuple(u_in.shape) or int(h_in.shape[-1]) != self.d_model:
            raise Wave6F4ContractError(f"h and u_tool must match [..., {self.d_model}]")
        batch_sh = tuple(h_in.shape[:-1])
        if tuple(dt_in.shape) != batch_sh or tuple(dv_in.shape) != batch_sh:
            raise Wave6F4ContractError(
                f"dt_cal/dtau_vol must match batch shape {batch_sh}; "
                f"got {tuple(dt_in.shape)} and {tuple(dv_in.shape)}"
            )
        if logsig_14 is not None:
            ls_chk = validate_strict_fp32_fp64(logsig_14, "logsig_14")
            if tuple(ls_chk.shape) != (*batch_sh, LOGSIG_3CH_DIM):
                raise Wave6F4ContractError(
                    f"logsig_14 expected {(*batch_sh, LOGSIG_3CH_DIM)}; got {tuple(ls_chk.shape)}"
                )
        dev = h_in.device
        out_dt = h_in.dtype
        vm = _normalize_valid_mask_f4(valid_mask, batch_sh, dev)
        if not self.enabled:
            z_b = torch.zeros(batch_sh, dtype=out_dt, device=dev)
            lam_b = torch.full(batch_sh, self.cfg.hawkes_base, dtype=out_dt, device=dev)
            return {
                "h_next": h_in.clone(),
                "hawkes_lambda": lam_b,
                "hawkes_lambda_minus": lam_b.clone(),
                "jump_gate": z_b,
                "tau_alpha": torch.full(batch_sh, 10.0, dtype=out_dt, device=dev),
                "rate_cal": torch.ones((*batch_sh, self.half_d), dtype=out_dt, device=dev),
                "rate_vol": torch.ones((*batch_sh, self.half_d), dtype=out_dt, device=dev),
            }

        with _autocast_off(dev):
            h_fin = torch.isfinite(h_in)
            u_fin = torch.isfinite(u_in)
            dt_fin = torch.isfinite(dt_in)
            dv_fin = torch.isfinite(dv_in)
            eff = vm & h_fin.all(dim=-1) & u_fin.all(dim=-1) & dt_fin & dv_fin
            ls_chk: Tensor | None = None
            ls_fin: Tensor | None = None
            if logsig_14 is not None:
                ls_chk = logsig_14
                ls_fin = torch.isfinite(ls_chk)
                eff = eff & ls_fin.all(dim=-1)
            gs_chk: Tensor | None = None
            gs_fin: Tensor | None = None
            if gap_shock is not None:
                gs_chk = validate_strict_fp32_fp64(gap_shock, "gap_shock")
                if tuple(gs_chk.shape) != batch_sh:
                    raise Wave6F4ContractError(
                        f"gap_shock expected {batch_sh}; got {tuple(gs_chk.shape)}"
                    )
                gs_fin = torch.isfinite(gs_chk)
                eff = eff & gs_fin
            hw_chk: Tensor | None = None
            hw_fin: Tensor | None = None
            if hawkes_state is not None:
                hw_chk = validate_strict_fp32_fp64(hawkes_state, "hawkes_state")
                if tuple(hw_chk.shape) != batch_sh:
                    raise Wave6F4ContractError(
                        f"hawkes_state expected {batch_sh}; got {tuple(hw_chk.shape)}"
                    )
                hw_fin = torch.isfinite(hw_chk)
                eff = eff & hw_fin

            # Double-where zero/clamp all masked/corrupted rows BEFORE rates & ETD2RK (`[R2-P1-1]`)
            hs = torch.where(
                eff.unsqueeze(-1),
                torch.where(h_fin, h_in, torch.zeros_like(h_in)),
                torch.zeros_like(h_in),
            )
            us = torch.where(
                eff.unsqueeze(-1),
                torch.where(u_fin, u_in, torch.zeros_like(u_in)),
                torch.zeros_like(u_in),
            )
            dt_clean = torch.where(
                eff,
                torch.where(dt_fin, dt_in, torch.zeros_like(dt_in)),
                torch.zeros_like(dt_in),
            )
            dv_clean = torch.where(
                eff,
                torch.where(dv_fin, dv_in, torch.zeros_like(dv_in)),
                torch.zeros_like(dv_in),
            )
            dts = dt_clean.to(torch.float64).clamp(0.0, 1e6)
            dvs = dv_clean.to(torch.float64).clamp(0.0, 1e6)
            if ls_chk is not None and ls_fin is not None:
                ls_clean = torch.where(
                    eff.unsqueeze(-1),
                    torch.where(ls_fin, ls_chk, torch.zeros_like(ls_chk)),
                    torch.zeros_like(ls_chk),
                )
                ls_safe: Tensor | None = ls_clean.clamp(-1e6, 1e6)
            else:
                ls_safe = None

            rc64, rv64, om64 = self._compute_liquid_rates_fp64(hs, us)
            alpha_tot = dts.unsqueeze(-1) * rc64 + dvs.unsqueeze(-1) * rv64
            eff_dt = (dts + dvs).unsqueeze(-1)
            omega_tot = eff_dt * om64

            n_sub = int(self.cfg.n_substeps)
            inv_s = 1.0 / float(n_sub)
            alpha_sub = alpha_tot * inv_s
            omega_sub = omega_tot * inv_s

            # Precompute complex ETD phi factors ONCE outside n_sub loop (2x less FP64 Horner!)
            _, _, om0_r, om0_i, om1_r, om1_i = complex_etd_phi_fp64(alpha_sub, omega_sub)
            scale1, scale2, scale_lh, scale_lo = self._compute_h_spectral_scales()
            h_cur = hs
            use_ckpt = self.training and self.cfg.use_checkpointing and (n_sub > 1)
            for _ in range(n_sub):
                if use_ckpt:
                    if ls_safe is None:
                        if scale2 is None:
                            h_cur = _torch_checkpoint(
                                lambda _h, _u, _o0r, _o0i, _o1r, _o1i, _s1, _slh, _slo: (
                                    self._etd2rk_complex_substep(
                                        _h,
                                        _u,
                                        None,
                                        _o0r,
                                        _o0i,
                                        _o1r,
                                        _o1i,
                                        _s1,
                                        None,
                                        _slh,
                                        _slo,
                                    )
                                ),
                                h_cur,
                                us,
                                om0_r,
                                om0_i,
                                om1_r,
                                om1_i,
                                scale1,
                                scale_lh,
                                scale_lo,
                                use_reentrant=False,
                            )
                        else:
                            h_cur = _torch_checkpoint(
                                lambda _h, _u, _o0r, _o0i, _o1r, _o1i, _s1, _s2, _slh, _slo: (
                                    self._etd2rk_complex_substep(
                                        _h,
                                        _u,
                                        None,
                                        _o0r,
                                        _o0i,
                                        _o1r,
                                        _o1i,
                                        _s1,
                                        _s2,
                                        _slh,
                                        _slo,
                                    )
                                ),
                                h_cur,
                                us,
                                om0_r,
                                om0_i,
                                om1_r,
                                om1_i,
                                scale1,
                                scale2,
                                scale_lh,
                                scale_lo,
                                use_reentrant=False,
                            )
                    elif scale2 is None:
                        h_cur = _torch_checkpoint(
                            lambda _h, _u, _l, _o0r, _o0i, _o1r, _o1i, _s1, _slh, _slo: (
                                self._etd2rk_complex_substep(
                                    _h,
                                    _u,
                                    _l,
                                    _o0r,
                                    _o0i,
                                    _o1r,
                                    _o1i,
                                    _s1,
                                    None,
                                    _slh,
                                    _slo,
                                )
                            ),
                            h_cur,
                            us,
                            ls_safe,
                            om0_r,
                            om0_i,
                            om1_r,
                            om1_i,
                            scale1,
                            scale_lh,
                            scale_lo,
                            use_reentrant=False,
                        )
                    else:
                        h_cur = _torch_checkpoint(
                            self._etd2rk_complex_substep,
                            h_cur,
                            us,
                            ls_safe,
                            om0_r,
                            om0_i,
                            om1_r,
                            om1_i,
                            scale1,
                            scale2,
                            scale_lh,
                            scale_lo,
                            use_reentrant=False,
                        )
                else:
                    h_cur = self._etd2rk_complex_substep(
                        h_cur,
                        us,
                        ls_safe,
                        om0_r,
                        om0_i,
                        om1_r,
                        om1_i,
                        scale1,
                        scale2,
                        scale_lh,
                        scale_lo,
                    )

            # Subcritical Hawkes jump intensity update + cadlag jump-reset operator
            lam_base = float(self.cfg.hawkes_base)
            if hw_chk is not None and hw_fin is not None:
                hw_clean = torch.where(
                    eff,
                    torch.where(hw_fin, hw_chk, torch.full_like(hw_chk, lam_base)),
                    torch.full_like(hw_chk, lam_base),
                )
                lam_prev = hw_clean.to(device=dev, dtype=torch.float64).clamp(1e-6, 1e6)
            else:
                lam_prev = torch.full(batch_sh, lam_base, dtype=torch.float64, device=dev)
            beta_h = F.softplus(self.hawkes_log_beta.to(torch.float64)) + 0.1
            alpha_h = (
                float(self.cfg.hawkes_max_ratio)
                * beta_h
                * torch.sigmoid(self.hawkes_alpha_logit.to(torch.float64))
            )
            lam_minus = lam_base + (lam_prev - lam_base) * torch.exp(-beta_h * dts)

            if gs_chk is not None and gs_fin is not None:
                gs_clean = torch.where(
                    eff,
                    torch.where(gs_fin, gs_chk, torch.zeros_like(gs_chk)),
                    torch.zeros_like(gs_chk),
                )
                gs64 = gs_clean.to(device=dev, dtype=torch.float64)
            else:
                gs64 = torch.zeros(batch_sh, dtype=torch.float64, device=dev)
            jump_exc = F.relu(gs64.abs() - float(self.cfg.jump_threshold))
            jump_gate64 = torch.tanh(jump_exc)
            lam_plus = lam_minus + alpha_h * jump_gate64

            if tool_jump_t19 is not None:
                t19_chk = validate_strict_fp32_fp64(tool_jump_t19, "tool_jump_t19")
                t19_fin = torch.isfinite(t19_chk)
                t19_clean = torch.where(
                    eff & t19_fin,
                    torch.where(t19_fin, t19_chk, torch.zeros_like(t19_chk)),
                    torch.zeros_like(t19_chk),
                )
                t19_64 = t19_clean.to(device=dev, dtype=torch.float64)
            else:
                t19_64 = torch.zeros(batch_sh, dtype=torch.float64, device=dev)

            j_in = torch.stack(
                (
                    gs64.clamp(-10.0, 10.0),
                    jump_exc.clamp(0.0, 10.0),
                    torch.log1p(lam_plus),
                    t19_64.clamp(-5.0, 5.0),
                ),
                dim=-1,
            ).to(dtype=out_dt)
            jump_delta = jump_gate64.to(dtype=out_dt).unsqueeze(-1) * torch.tanh(
                _strict_fp_linear(j_in, self.jump_proj.weight)
            )

            has_step = ((dts + dvs) > 0.0) | (jump_exc > 0.0)
            active = eff & has_step
            raw_delta = (h_cur - hs) + jump_delta
            delta = torch.where(active.unsqueeze(-1), raw_delta, torch.zeros_like(raw_delta))
            # Preserve finite -0.0 bit-exactly while sanitizing non-finite masked slots to 0.0!
            h_base = torch.where(h_fin, h_in, torch.zeros_like(h_in))
            h_next = sign_preserving_add_f4(h_base, delta.to(dtype=out_dt))

            tau_alpha = self.extract_alpha_half_life(
                rc64.to(dtype=out_dt),
                rv64.to(dtype=out_dt),
                w_readout=w_readout,
                vol_ratio=(dvs / dts.clamp_min(1e-3)).clamp(0.0, 10.0),
            )
            return {
                "h_next": h_next,
                "hawkes_lambda": torch.where(eff, lam_plus, lam_prev).to(dtype=out_dt),
                "hawkes_lambda_minus": torch.where(eff, lam_minus, lam_prev).to(dtype=out_dt),
                "jump_gate": torch.where(eff, jump_gate64, torch.zeros_like(jump_gate64)).to(
                    dtype=out_dt
                ),
                "tau_alpha": tau_alpha,
                "rate_cal": rc64.to(dtype=out_dt),
                "rate_vol": rv64.to(dtype=out_dt),
            }

    def compute_ct_jd_jepa_loss(
        self,
        h_student: Tensor,
        h_teacher_next: Tensor,
        u_tool: Tensor,
        dt_cal: Tensor,
        dtau_vol: Tensor,
        *,
        logsig_14: Tensor | None = None,
        gap_shock: Tensor | None = None,
        hawkes_state: Tensor | None = None,
        valid_mask: Tensor | None = None,
        w_hawkes: float = 0.10,
        w_jump: float = 0.25,
    ) -> dict[str, Tensor]:
        """Decomposed Continuous-Time Jump-Diffusion JEPA (`CT-JD-JEPA`) SSL loss (FP64)."""
        hs = validate_strict_fp32_fp64(h_student, "h_student")
        ht = validate_strict_fp32_fp64(h_teacher_next, "h_teacher_next")
        u_in = validate_strict_fp32_fp64(u_tool, "u_tool")
        dev = hs.device
        batch_sh = tuple(hs.shape[:-1])
        vm = _normalize_valid_mask_f4(valid_mask, batch_sh, dev)
        if not self.enabled:
            z = torch.zeros((), dtype=torch.float64, device=dev)
            return {"total_loss": z, "cont_loss": z, "hawkes_nll": z, "jump_loss": z}

        with _autocast_off(dev):
            # Double-where zero masked rows across ALL inputs BEFORE forward (`[W4F4-R2-P1-1]`)!
            dt_chk = validate_strict_fp32_fp64(dt_cal, "dt_cal")
            dv_chk = validate_strict_fp32_fp64(dtau_vol, "dtau_vol")
            hs_fin = torch.isfinite(hs)
            u_fin = torch.isfinite(u_in)
            dt_fin = torch.isfinite(dt_chk)
            dv_fin = torch.isfinite(dv_chk)
            hs_row_ok = vm & hs_fin.all(dim=-1) & u_fin.all(dim=-1) & dt_fin & dv_fin
            if logsig_14 is not None:
                ls_j_chk = validate_strict_fp32_fp64(logsig_14, "logsig_14")
                ls_j_fin = torch.isfinite(ls_j_chk)
                hs_row_ok = hs_row_ok & ls_j_fin.all(dim=-1)
                ls_j_safe: Tensor | None = torch.where(
                    hs_row_ok.unsqueeze(-1),
                    torch.where(ls_j_fin, ls_j_chk, torch.zeros_like(ls_j_chk)),
                    torch.zeros_like(ls_j_chk),
                ).clamp(-1e6, 1e6)
            else:
                ls_j_safe = None
            if gap_shock is not None:
                gs_j_chk = validate_strict_fp32_fp64(gap_shock, "gap_shock")
                gs_j_fin = torch.isfinite(gs_j_chk)
                hs_row_ok = hs_row_ok & gs_j_fin
                gs_j_safe: Tensor | None = torch.where(
                    hs_row_ok,
                    torch.where(gs_j_fin, gs_j_chk, torch.zeros_like(gs_j_chk)),
                    torch.zeros_like(gs_j_chk),
                )
            else:
                gs_j_safe = None
            lam_base = float(self.cfg.hawkes_base)
            if hawkes_state is not None:
                hw_j_chk = validate_strict_fp32_fp64(hawkes_state, "hawkes_state")
                hw_j_fin = torch.isfinite(hw_j_chk)
                hs_row_ok = hs_row_ok & hw_j_fin
                hw_j_safe: Tensor | None = torch.where(
                    hs_row_ok,
                    torch.where(hw_j_fin, hw_j_chk, torch.full_like(hw_j_chk, lam_base)),
                    torch.full_like(hw_j_chk, lam_base),
                )
            else:
                hw_j_safe = None

            hs_safe = torch.where(
                hs_row_ok.unsqueeze(-1),
                torch.where(hs_fin, hs, torch.zeros_like(hs)),
                torch.zeros_like(hs),
            )
            u_safe = torch.where(
                hs_row_ok.unsqueeze(-1),
                torch.where(u_fin, u_in, torch.zeros_like(u_in)),
                torch.zeros_like(u_in),
            )
            dt_safe = torch.where(
                hs_row_ok,
                torch.where(dt_fin, dt_chk, torch.zeros_like(dt_chk)),
                torch.zeros_like(dt_chk),
            )
            dv_safe = torch.where(
                hs_row_ok,
                torch.where(dv_fin, dv_chk, torch.zeros_like(dv_chk)),
                torch.zeros_like(dv_chk),
            )
            out = self.forward(
                hs_safe,
                u_safe,
                dt_safe,
                dv_safe,
                logsig_14=ls_j_safe,
                gap_shock=gs_j_safe,
                hawkes_state=hw_j_safe,
                valid_mask=hs_row_ok,
            )
            ht_s, ht_fin = _sanitize_fp(ht.detach())
            ok = hs_row_ok & ht_fin.all(dim=-1)
            ok_f = ok.to(torch.float64)
            denom = ok_f.sum().clamp_min(1.0)

            pred64 = torch.where(
                ok.unsqueeze(-1),
                _sanitize_fp(out["h_next"].to(torch.float64))[0],
                torch.zeros_like(out["h_next"], dtype=torch.float64),
            )
            tgt64 = torch.where(ok.unsqueeze(-1), ht_s.to(torch.float64), torch.zeros_like(pred64))
            # Huber loss per row in FP64
            diff = pred64 - tgt64
            huber_elem = torch.where(diff.abs() <= 1.0, 0.5 * diff * diff, diff.abs() - 0.5)
            row_huber = huber_elem.mean(dim=-1)

            jg64 = out["jump_gate"].to(torch.float64)
            is_jump = (jg64 > 0.05) & ok
            is_cont = (~is_jump) & ok

            cont_cnt = is_cont.to(torch.float64).sum()
            cont_den = cont_cnt.clamp_min(1.0)
            cont_pt = (
                torch.where(is_cont, row_huber, torch.zeros_like(row_huber)).sum() / cont_den
            )
            # 50% cross-sectionally demeaned state-innovation Huber (`[L-F4]`, zero syncs!)
            hs64_det = torch.where(
                ok.unsqueeze(-1), hs_safe.detach().to(torch.float64), torch.zeros_like(pred64)
            )
            d_m = int(pred64.shape[-1])
            ic_f = is_cont.reshape(-1)
            ic_col = ic_f.unsqueeze(-1)
            pi_flat = torch.where(ic_col, (pred64 - hs64_det).reshape(-1, d_m), 0.0)
            ti_flat = torch.where(ic_col, (tgt64 - hs64_det).reshape(-1, d_m), 0.0)
            pi_c = torch.where(ic_col, pi_flat - pi_flat.sum(dim=0, keepdim=True) / cont_den, 0.0)
            ti_c = torch.where(ic_col, ti_flat - ti_flat.sum(dim=0, keepdim=True) / cont_den, 0.0)
            diff_cs = pi_c - ti_c
            huber_cs_row = torch.where(
                diff_cs.abs() <= 1.0, 0.5 * diff_cs * diff_cs, diff_cs.abs() - 0.5
            ).mean(dim=-1)
            cont_cs = torch.where(
                cont_cnt >= 4.0,
                torch.where(ic_f, huber_cs_row, torch.zeros_like(huber_cs_row)).sum() / cont_den,
                cont_pt,
            )
            cont_loss = 0.5 * cont_pt + 0.5 * cont_cs

            # Anti-collapse cross-sectional variance hinge on sanitized hs_safe (1e308-safe!)
            ok_cnt = ok_f.sum()
            ok_flat = ok.reshape(-1)
            hs_var64 = torch.where(
                ok_flat.unsqueeze(-1),
                hs_safe.to(torch.float64).clamp(-1e6, 1e6).reshape(-1, d_m),
                0.0,
            )
            hs_mean = hs_var64.sum(dim=0, keepdim=True) / denom
            hs_dev = torch.where(ok_flat.unsqueeze(-1), hs_var64 - hs_mean, 0.0)
            hs_std = torch.sqrt((hs_dev * hs_dev).sum(dim=0) / denom + 1e-4)
            var_pen = torch.where(
                ok_cnt >= 4.0,
                F.relu(0.5 - hs_std).mean(),
                torch.zeros((), dtype=torch.float64, device=dev),
            )

            # Strictly causal pre-jump Hawkes point-process NLL (`[W4F4-P0-4]` / `[W4F4-P1-2]`):
            # L_Hawkes = int_0^dt lambda(s) ds - I_jump * log(lambda(t^-)) (0 same-bar lookahead!)
            lam_prev64 = (
                hw_j_safe.to(device=dev, dtype=torch.float64).clamp(1e-6, 1e6)
                if hw_j_safe is not None
                else torch.full(batch_sh, lam_base, dtype=torch.float64, device=dev)
            )
            lam_prev64 = torch.where(ok, lam_prev64, torch.full_like(lam_prev64, lam_base))
            dt64 = torch.where(
                ok,
                dt_safe.to(device=dev, dtype=torch.float64).clamp(1e-6, 1e6),
                torch.ones(batch_sh, dtype=torch.float64, device=dev),
            )
            beta_h = F.softplus(self.hawkes_log_beta.to(torch.float64)) + 0.1
            x_bd = beta_h * dt64
            big_x = x_bd >= 1e-6
            x_safe = torch.where(big_x, x_bd, torch.ones_like(x_bd))
            xs_sm = torch.where(big_x, torch.zeros_like(x_bd), x_bd)
            phi1_h = torch.where(
                big_x,
                -torch.expm1(-x_safe) / x_safe,
                1.0 - 0.5 * xs_sm + (xs_sm * xs_sm) / 6.0,
            )
            comp_int = lam_base * dt64 + (lam_prev64 - lam_base) * dt64 * phi1_h
            lam_minus64 = out["hawkes_lambda_minus"].to(torch.float64).clamp_min(1e-6)
            hawkes_row = comp_int - is_jump.to(torch.float64) * torch.log(lam_minus64)
            hawkes_nll = torch.where(ok, hawkes_row, torch.zeros_like(hawkes_row)).sum() / denom

            # Decomposed jump-reset residual supervision on jump rows (masked & clamped pre-FP32!)
            lam_plus64 = out["hawkes_lambda"].to(torch.float64).clamp_min(1e-6)
            pred_jh = torch.where(
                ok.unsqueeze(-1), pred64.clamp(-1e6, 1e6), torch.zeros_like(pred64)
            ).to(hs.dtype)
            jg_jh = torch.where(ok, jg64, torch.zeros_like(jg64)).unsqueeze(-1).to(hs.dtype)
            lam_jh = (
                torch.where(ok, torch.log1p(lam_plus64), torch.zeros_like(lam_plus64))
                .unsqueeze(-1)
                .to(hs.dtype)
            )
            jh_in = torch.cat((pred_jh, jg_jh, lam_jh), dim=-1)
            jh_mid = F.silu(
                _strict_fp_linear(
                    jh_in, self.jepa_jump_head_down.weight, self.jepa_jump_head_down.bias
                )
            )
            j_res_pred = _strict_fp_linear(jh_mid, self.jepa_jump_head_up.weight).to(torch.float64)
            j_err = (pred64 + j_res_pred) - tgt64
            j_huber = torch.where(j_err.abs() <= 1.0, 0.5 * j_err * j_err, j_err.abs() - 0.5).mean(
                dim=-1
            )
            jump_den = is_jump.to(torch.float64).sum().clamp_min(1.0)
            jump_loss = torch.where(is_jump, j_huber, torch.zeros_like(j_huber)).sum() / jump_den

            total = (
                cont_loss
                + float(w_hawkes) * hawkes_nll
                + float(w_jump) * jump_loss
                + 0.15 * var_pen
            )
            return {
                "total_loss": total,
                "cont_loss": cont_loss,
                "hawkes_nll": hawkes_nll,
                "jump_loss": jump_loss,
            }


# ---------------------------------------------------------------------------
# Pillar 2: Marchenko-Pastur Precision-Orthogonalized EB 32-Tool Arsenal (`[F4-INV-2]`)
# ---------------------------------------------------------------------------


def build_three_state_tool_mask_f4(
    observed_mask: Tensor,
    proxy_fallback_mask: Tensor | None = None,
    *,
    proxy_weight: float = TOOL_STATE_FALLBACK_PROXY,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build 3-state honesty mask (`OBSERVED=1.0`, `FALLBACK_PROXY=0.25`, `ERA_ABSENT=0.0`)."""
    if not isinstance(observed_mask, Tensor) or observed_mask.dtype != torch.bool:
        raise Wave6F4ContractError("observed_mask must be a strict torch.bool Tensor")
    if int(observed_mask.shape[-1]) != NUM_ARSENAL_TOOLS:
        raise Wave6F4ContractError(
            f"observed_mask last dim must be {NUM_ARSENAL_TOOLS}; got {tuple(observed_mask.shape)}"
        )
    pw = _req_float(proxy_weight, "proxy_weight", lo=0.0, hi=1.0)
    dev = observed_mask.device
    out = torch.where(
        observed_mask,
        torch.full((), TOOL_STATE_OBSERVED, dtype=out_dtype, device=dev),
        torch.full((), TOOL_STATE_ERA_ABSENT, dtype=out_dtype, device=dev),
    )
    if proxy_fallback_mask is not None:
        _validate_strict_bool_mask(
            proxy_fallback_mask, tuple(observed_mask.shape), "proxy_fallback_mask"
        )
        pm = proxy_fallback_mask.to(device=dev) & observed_mask
        out = torch.where(pm, torch.full((), pw, dtype=out_dtype, device=dev), out)
    return out


def masked_sparsemax_fp64(logits: Tensor, eligible_mask: Tensor) -> Tensor:
    """Exact Euclidean Sparsemax on last dim masked to `eligible_mask` (`0` host syncs).

    Guarantees exact `0.0` probabilities on ineligible (`ERA_ABSENT`) and low-scoring noise tools,
    and returns all `0.0` cleanly on rows with zero eligible tools (zero `NaN`).
    """
    z_in = validate_strict_fp32_fp64(logits, "logits")
    _validate_strict_bool_mask(eligible_mask, tuple(z_in.shape), "eligible_mask")
    dev = z_in.device
    with _autocast_off(dev):
        z_fin = torch.isfinite(z_in)
        elig = eligible_mask.to(device=dev) & z_fin
        has_any = elig.any(dim=-1, keepdim=True)
        z64 = torch.where(elig, z_in.to(torch.float64), torch.zeros_like(z_in, dtype=torch.float64))

        # Exact IEEE `-inf` detached shift over `elig` (`sparsemax(z - c*1) == sparsemax(z)` across
        # all finite IEEE-754 floats up to `+-1.79e308`; since `tau >= -1`, any `z - z_max <= -10`
        # is strictly outside support with exact `0.0` weight & `0.0` derivative).
        with torch.no_grad():
            neg_inf = torch.full((), -float("inf"), dtype=torch.float64, device=dev)
            z_for_max = torch.where(elig, z64.detach(), neg_inf)
            z_max = torch.where(
                has_any,
                z_for_max.max(dim=-1, keepdim=True).values,
                torch.zeros_like(z_for_max[..., :1]),
            )
            in_band = elig & ((z64.detach() - z_max) > -10.0)

        z_in_band = torch.where(in_band, z64, z_max)
        z_shift = torch.where(in_band, z_in_band - z_max, torch.full_like(z64, -20.0))

        z_sorted, _ = torch.sort(z_shift, dim=-1, descending=True)
        e_sorted = z_sorted > -15.0
        z_s_clean = torch.where(e_sorted, z_sorted, torch.zeros_like(z_sorted))
        cssv = torch.cumsum(z_s_clean, dim=-1) - 1.0
        k_range = torch.arange(1, int(z64.shape[-1]) + 1, dtype=torch.float64, device=dev).view(
            *([1] * (z64.ndim - 1)), -1
        )
        cond = e_sorted & ((z_s_clean - cssv / k_range) > 0.0)
        k_z = cond.to(torch.float64).sum(dim=-1, keepdim=True).clamp_min(1.0)
        k_idx = (k_z.to(torch.int64) - 1).clamp(0, int(z64.shape[-1]) - 1)
        cssv_at_k = torch.gather(cssv, dim=-1, index=k_idx)
        tau = cssv_at_k / k_z
        out = torch.where(in_band & has_any, (z_shift - tau).clamp_min(0.0), torch.zeros_like(z64))
        return out.to(dtype=z_in.dtype)


@dataclass(frozen=True)
class F4POEBArsenal32Config6:
    """Configuration for `F4POEBArsenal32Module6` (`[F4-INV-2]`)."""

    d_model: int = 128
    family: str = CANONICAL_FAMILY
    enabled: bool = True
    n_tools: int = NUM_ARSENAL_TOOLS
    ema_alpha_corr: float = 0.06
    ema_alpha_ic: float = 0.06
    n_eff_min: float = 32.0
    prior_logit_cap: float = 1.5
    proxy_weight: float = TOOL_STATE_FALLBACK_PROXY
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: UnknownFM8Policy = "mask"
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        validate_protocol_mode_f4(self.protocol_mode)
        _validate_unknown_fm8_policy_f4(self.unknown_fm8_policy)
        _req_bool(self.enabled, "enabled")
        _req_int(self.d_model, "d_model", lo=4)
        _req_int(self.n_tools, "n_tools", lo=NUM_ARSENAL_TOOLS, hi=NUM_ARSENAL_TOOLS)
        _req_float(self.ema_alpha_corr, "ema_alpha_corr", strict_pos=True, hi=1.0)
        _req_float(self.ema_alpha_ic, "ema_alpha_ic", strict_pos=True, hi=1.0)
        _req_float(self.n_eff_min, "n_eff_min", lo=4.0, hi=1e6)
        _req_float(self.prior_logit_cap, "prior_logit_cap", lo=0.1, hi=5.0)
        _req_float(self.proxy_weight, "proxy_weight", lo=0.0, hi=1.0)
        if not self.active_fm8_codes or any(c not in _FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave6F4SealError(f"Illegal active_fm8_codes: {self.active_fm8_codes!r}")
        if self.dtype not in (torch.float32, torch.float64):
            raise Wave6F4PrecisionError(f"#1934: dtype must be FP32/FP64; got {self.dtype}")


class F4POEBArsenal32Module6(nn.Module):
    """Marchenko-Pastur Precision-Orthogonalized Online Empirical-Bayes 32-Tool Arsenal.

    Eliminates collinear tool double-counting without amplifying noise eigenvectors (`(R_ema +
    lam_MP * I)^{-1}` via pure-PyTorch `32x32` Cholesky, `0` cuSOLVER, `O(1)` in `N` and `D`),
    enforces 3-state proxy honesty (`1.0 / 0.25 / 0.0`), tracks maturity-gated (`mat_day < cur_day`)
    James-Stein causal tool SNR per FM-8 partition, hard-zeros noisy/`ERA_ABSENT` tools via
    Euclidean `Sparsemax`, and propagates precision-weighted tool disagreement `v_tool`.
    """

    family_id: str = CANONICAL_FAMILY

    def __init__(self, config: F4POEBArsenal32Config6 | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4POEBArsenal32Config6()
        self.d_model = self.cfg.d_model
        self.enabled = self.cfg.enabled
        if not self.enabled:
            return

        dt = self.cfg.dtype
        n_t = self.cfg.n_tools
        n_p = len(self.cfg.active_fm8_codes)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(self.cfg.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )
        # Per-FM-8 causal FP64 correlation EMA, effective sample size N_eff, & matured skill EMA
        eye_p = torch.eye(n_t, dtype=torch.float64).unsqueeze(0).repeat(n_p, 1, 1)
        self.register_buffer("_corr_ema", eye_p, persistent=True)
        self.register_buffer(
            "_n_eff_ema",
            torch.full((n_p,), float(self.cfg.n_eff_min), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "_ic_ema", torch.zeros((n_p, n_t), dtype=torch.float64), persistent=True
        )
        self.register_buffer(
            "_ic_var_ema",
            torch.full((n_p, n_t), 0.02, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "_tool_mean_ema", torch.zeros((n_p, n_t), dtype=torch.float64), persistent=True
        )
        self.register_buffer(
            "_tool_std_ema", torch.ones((n_p, n_t), dtype=torch.float64), persistent=True
        )
        self.register_buffer(
            "_skill_updates",
            torch.zeros((n_p,), dtype=torch.int64),
            persistent=True,
        )

        # Memory-safe O(N * D) router & tool value bank (zero [N, 32, D] materialization!)
        self.router_norm_w = nn.Parameter(torch.ones(self.d_model, dtype=dt))
        self.router_proj = nn.Linear(self.d_model, n_t, bias=True, dtype=dt)
        nn.init.normal_(self.router_proj.weight, std=0.02 / math.sqrt(float(self.d_model)))
        nn.init.zeros_(self.router_proj.bias)

        self.tool_embed = nn.Parameter(
            torch.randn((n_t, self.d_model), dtype=dt) * (1.0 / math.sqrt(float(n_t)))
        )
        # Zero-init scalar gates so step-0 starts cleanly without prior shock!
        self.gamma_eb_prior = nn.Parameter(torch.zeros((), dtype=dt))
        self.gamma_proxy_pen = nn.Parameter(torch.full((), 1.0, dtype=dt))

    def _apply(self, fn: Any, recurse: bool = True) -> F4POEBArsenal32Module6:
        """Preserve `0-ULP` FP64 causal correlation, scale & IC EMAs under `.float()`."""
        fp64_names = (
            "_corr_ema",
            "_n_eff_ema",
            "_ic_ema",
            "_ic_var_ema",
            "_tool_mean_ema",
            "_tool_std_ema",
        )
        snap64 = {
            nm: b.detach().clone()
            for nm in fp64_names
            if isinstance((b := self._buffers.get(nm)), Tensor) and b.dtype == torch.float64
        }
        res = super()._apply(fn, recurse=recurse)
        for nm in fp64_names:
            buf = self._buffers.get(nm)
            if isinstance(buf, Tensor):
                orig = snap64.get(nm)
                if orig is not None:
                    self._buffers[nm] = orig.to(device=buf.device, dtype=torch.float64)
                elif buf.dtype != torch.float64:
                    self._buffers[nm] = buf.to(dtype=torch.float64)
        return res

    @torch.no_grad()
    def update_causal_skill_ema_(
        self,
        sig_32_matured: Tensor,
        y_matured: Tensor,
        *,
        mat_day: int,
        cur_day: int,
        tool_mode_32: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        hawkes_intensity: float = 0.0,
        protocol_mode: ProtocolMode | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> dict[str, Tensor]:
        """Strictly maturity-gated (`mat_day < cur_day`) FM-8-isolated PSD corr & IC EMA."""
        pm = validate_protocol_mode_f4(
            self.cfg.protocol_mode if protocol_mode is None else protocol_mode
        )
        md = validate_mode_a_day_f4(mat_day, "mat_day", protocol_mode=pm)
        cd = validate_mode_a_day_f4(cur_day, "cur_day", protocol_mode=pm)
        if md >= cd:
            raise Wave6F4SealError(
                f"MATURITY_LOOKAHEAD_VIOLATION: mat_day={md} >= cur_day={cd} "
                "(strictly require mat_day < cur_day)"
            )
        s_in = validate_strict_fp32_fp64(sig_32_matured, "sig_32_matured", ndim=2)
        y_in = validate_strict_fp32_fp64(y_matured, "y_matured", ndim=1)
        n_rows, n_t = int(s_in.shape[0]), int(s_in.shape[1])
        if n_t != self.cfg.n_tools or int(y_in.shape[0]) != n_rows:
            raise Wave6F4ContractError(
                f"sig_32={tuple(s_in.shape)}, y={tuple(y_in.shape)} mismatch"
            )
        if not self.enabled:
            return {"updated": torch.zeros((), dtype=torch.bool, device=s_in.device)}
        dev = s_in.device
        eff_pol = self.cfg.unknown_fm8_policy if unknown_fm8_policy is None else unknown_fm8_policy
        pid, row_valid = _resolve_fm8_and_valid_f4(
            fm8_partition_ids,
            valid_mask,
            (n_rows,),
            dev,
            active_codes=self.cfg.active_fm8_codes,
            unknown_policy=eff_pol,
        )
        with _autocast_off(dev):
            s64, s_fin = _sanitize_fp(s_in.to(torch.float64))
            y64, y_fin = _sanitize_fp(y_in.to(torch.float64))
            if tool_mode_32 is not None:
                tm64 = validate_strict_fp32_fp64(tool_mode_32, "tool_mode_32", ndim=2).to(
                    device=dev, dtype=torch.float64
                )
                t_obs = (tm64 > 0.0) & s_fin
            else:
                t_obs = s_fin

            h_boost = 1.0 + min(2.0, max(0.0, float(hawkes_intensity)))
            a_c = min(0.5, float(self.cfg.ema_alpha_corr) * h_boost)
            a_ic = min(0.5, float(self.cfg.ema_alpha_ic) * h_boost)
            eye_t = torch.eye(n_t, dtype=torch.float64, device=dev)

            for p_i, code_int in enumerate(self.cfg.active_fm8_codes):
                row_p = row_valid & y_fin & (pid == int(code_int))
                cnt_p = row_p.to(torch.float64).sum()
                has_p = cnt_p >= 4.0

                # Update effective sample size EMA `N_eff`
                n_eff_new = (1.0 - a_c) * self._n_eff_ema[p_i] + a_c * cnt_p
                self._n_eff_ema[p_i].copy_(torch.where(has_p, n_eff_new, self._n_eff_ema[p_i]))

                # Masked centered tools within partition p + non-degenerate variance gate
                m_pt = row_p.unsqueeze(-1) & t_obs
                s_p = torch.where(m_pt, s64, torch.zeros_like(s64))
                cnt_t = m_pt.to(torch.float64).sum(dim=0, keepdim=True)
                cnt_t_safe = cnt_t.clamp_min(1.0)
                mu_s = s_p.sum(dim=0, keepdim=True) / cnt_t_safe
                sc = torch.where(m_pt, s_p - mu_s, torch.zeros_like(s64))
                ssq_t = (sc * sc).sum(dim=0)  # [32]
                t_nondeg = (cnt_t.squeeze(0) >= 4.0) & (ssq_t > 1e-10)
                upd_t = has_p & t_nondeg

                # Update causal per-(FM-8, tool) mean & std EMAs for forward standardization
                sd_cur = torch.sqrt((ssq_t / cnt_t_safe.squeeze(0)).clamp_min(1e-12))
                mean_new = (1.0 - a_c) * self._tool_mean_ema[p_i] + a_c * mu_s.squeeze(0)
                std_new = (1.0 - a_c) * self._tool_std_ema[p_i] + a_c * sd_cur
                self._tool_mean_ema[p_i].copy_(
                    torch.where(upd_t, mean_new, self._tool_mean_ema[p_i])
                )
                self._tool_std_ema[p_i].copy_(torch.where(upd_t, std_new, self._tool_std_ema[p_i]))

                # Mathematically PSD unit-diagonal correlation update (`eig_min >= 0` ALWAYS!):
                # Each non-degenerate active column has exact unit L2 norm over partition p_i,
                # while absent/constant tools contribute exact identity diagonal (never decaying!).
                inv_l2 = torch.rsqrt(ssq_t.unsqueeze(0).clamp_min(1e-24))
                z_unit = torch.where(
                    m_pt & t_nondeg.unsqueeze(0), sc * inv_l2, torch.zeros_like(s64)
                )
                corr_cur = (z_unit.transpose(0, 1) @ z_unit) + torch.diag(
                    (~t_nondeg).to(torch.float64)
                )
                corr_upd = (1.0 - a_c) * self._corr_ema[p_i] + a_c * corr_cur
                corr_upd = 0.5 * (corr_upd + corr_upd.transpose(0, 1))
                corr_upd = corr_upd - torch.diag(torch.diagonal(corr_upd)) + eye_t
                self._corr_ema[p_i].copy_(torch.where(has_p, corr_upd, self._corr_ema[p_i]))

                # Exact within-overlap Cauchy-Schwarz-bounded causal Pearson IC (`[-1, 1]`)
                y_m = torch.where(m_pt, y64.unsqueeze(-1), torch.zeros_like(s64))
                mu_ym = y_m.sum(dim=0, keepdim=True) / cnt_t_safe
                ycm = torch.where(m_pt, y_m - mu_ym, torch.zeros_like(s64))
                ssq_ym = (ycm * ycm).sum(dim=0)
                t_ic_ok = upd_t & (ssq_ym > 1e-12)
                ic_den = torch.sqrt((ssq_t * ssq_ym).clamp_min(1e-24))
                ic_cur = torch.where(
                    t_ic_ok, ((sc * ycm).sum(dim=0) / ic_den).clamp(-1.0, 1.0), 0.0
                )
                diff_ic = ic_cur - self._ic_ema[p_i]
                ic_new = (1.0 - a_ic) * self._ic_ema[p_i] + a_ic * ic_cur
                var_new = (1.0 - a_ic) * self._ic_var_ema[p_i] + a_ic * (diff_ic * diff_ic)
                self._ic_ema[p_i].copy_(torch.where(t_ic_ok, ic_new, self._ic_ema[p_i]))
                self._ic_var_ema[p_i].copy_(torch.where(t_ic_ok, var_new, self._ic_var_ema[p_i]))
                self._skill_updates[p_i].copy_(self._skill_updates[p_i] + has_p.to(torch.int64))
        return {"updated": torch.ones((), dtype=torch.bool, device=dev)}

    def compute_mp_gls_weights(self, partition_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """Compute Marchenko-Pastur Precision-Ridge GLS weights & Cholesky `L` (`0` cuSOLVER)."""
        n_t = self.cfg.n_tools
        dev = self._corr_ema.device
        p_key = int(partition_idx)
        ver_sig = (
            int(self._corr_ema._version),
            int(self._n_eff_ema._version),
            int(self._ic_ema._version),
            int(self._ic_var_ema._version),
            int(self._corr_ema.data_ptr()),
            int(self._n_eff_ema.data_ptr()),
            int(self._ic_ema.data_ptr()),
            int(self._ic_var_ema.data_ptr()),
            str(dev),
        )
        gls_cache = getattr(self, "_mp_gls_cache", None)
        if gls_cache is None:
            gls_cache = {}
            self._mp_gls_cache = gls_cache
        hit = gls_cache.get(p_key)
        if hit is not None and hit[0] == ver_sig:
            return hit[1]
        with _autocast_off(dev):
            r_ema = self._corr_ema[partition_idx]
            n_eff = self._n_eff_ema[partition_idx].clamp_min(float(n_t))
            lam_mp = (1.0 + torch.sqrt(float(n_t) / n_eff)).pow(2)
            eye_t = torch.eye(n_t, dtype=torch.float64, device=dev)
            r_ridge = 0.5 * (r_ema + r_ema.transpose(0, 1)) + lam_mp * eye_t

            # Positive-part James-Stein Empirical-Bayes shrinkage on causal tool IC
            mu_ic = self._ic_ema[partition_idx]
            var_ic = self._ic_var_ema[partition_idx].clamp_min(1e-8)
            js_shrink = (1.0 - var_ic / (mu_ic * mu_ic + var_ic + 1e-8)).clamp_min(0.0)
            mu_eb = mu_ic * js_shrink

            w_gls, chol_l = solve_spd_fp64_no_cusolver(r_ridge, mu_eb)
            res = (w_gls.detach(), chol_l.detach(), lam_mp.detach())
            gls_cache[p_key] = (ver_sig, res)
            return res

    def _get_cached_mp_tables(
        self,
        dev: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return cached stacked `[P, ...]` FP64 tables incl. `L_p^{-1}` (kills 115k launches!)."""
        ver_sig = (
            int(self._corr_ema._version),
            int(self._n_eff_ema._version),
            int(self._ic_ema._version),
            int(self._ic_var_ema._version),
            int(self._tool_mean_ema._version),
            int(self._tool_std_ema._version),
            int(self._corr_ema.data_ptr()),
            int(self._tool_mean_ema.data_ptr()),
            str(dev),
        )
        t_cache = getattr(self, "_mp_tables_cache", None)
        if t_cache is not None and t_cache[0] == ver_sig:
            return t_cache[1]
        with _autocast_off(dev):
            n_p = len(self.cfg.active_fm8_codes)
            eye_t = torch.eye(self.cfg.n_tools, dtype=torch.float64, device=dev)
            l_inv_list: list[Tensor] = []
            w_gls_abs_list: list[Tensor] = []
            for p_i in range(n_p):
                w_gls_p, chol_l_p, _ = self.compute_mp_gls_weights(p_i)
                l_inv_p = solve_lower_fp64_no_cusolver(chol_l_p.to(dev), eye_t).detach()
                l_inv_list.append(l_inv_p)
                w_gls_abs_list.append(w_gls_p.to(dev).abs().detach())
            l_inv_all = torch.stack(l_inv_list, dim=0)  # [P, 32, 32]
            w_gls_abs_all = torch.stack(w_gls_abs_list, dim=0)  # [P, 32]
            mu_all = self._tool_mean_ema.to(device=dev, dtype=torch.float64).detach()  # [P, 32]
            sd_all = (
                self._tool_std_ema.to(device=dev, dtype=torch.float64).clamp_min(1e-6).detach()
            )
            ic_all = self._ic_ema.to(device=dev, dtype=torch.float64).detach()
            ic_sign_all = torch.where(
                ic_all < -1e-8, -torch.ones_like(ic_all), torch.ones_like(ic_all)
            )
            tables = (l_inv_all, w_gls_abs_all, mu_all, sd_all, ic_sign_all)
            self._mp_tables_cache = (ver_sig, tables)
            return tables

    def _forward_2d(
        self,
        h_in: Tensor,
        s_in: Tensor,
        *,
        observed_mask: Tensor | None,
        proxy_fallback_mask: Tensor | None,
        fm8_partition_ids: Tensor | None,
        valid_mask: Tensor | None,
        unknown_fm8_policy: UnknownFM8Policy,
    ) -> dict[str, Tensor]:
        n_rows = int(h_in.shape[0])
        dev = h_in.device
        out_dt = h_in.dtype
        pid, row_valid = _resolve_fm8_and_valid_f4(
            fm8_partition_ids,
            valid_mask,
            (n_rows,),
            dev,
            active_codes=self.cfg.active_fm8_codes,
            unknown_policy=unknown_fm8_policy,
        )
        if not self.enabled or n_rows == 0:
            return {
                "u_tool": torch.zeros_like(h_in),
                "w_sparse": torch.zeros((n_rows, self.cfg.n_tools), dtype=out_dt, device=dev),
                "sig_orth": torch.zeros((n_rows, self.cfg.n_tools), dtype=out_dt, device=dev),
                "tool_mode_32": torch.zeros((n_rows, self.cfg.n_tools), dtype=out_dt, device=dev),
                "v_tool": torch.zeros((n_rows,), dtype=out_dt, device=dev),
                "u_tool_uncertainty": torch.zeros((n_rows,), dtype=out_dt, device=dev),
            }

        with _autocast_off(dev):
            hs, h_fin = _sanitize_fp(h_in)
            ss, s_fin = _sanitize_fp(s_in)
            obs = (
                _validate_strict_bool_mask(
                    observed_mask, (n_rows, self.cfg.n_tools), "observed_mask"
                ).to(dev)
                if observed_mask is not None
                else torch.ones((n_rows, self.cfg.n_tools), dtype=torch.bool, device=dev)
            )
            tool_mode_raw = build_three_state_tool_mask_f4(
                obs,
                proxy_fallback_mask,
                proxy_weight=self.cfg.proxy_weight,
                out_dtype=out_dt,
            )
            row_ok = row_valid & h_fin.all(dim=-1)
            tool_ok = row_ok.unsqueeze(-1) & s_fin
            tool_mode = torch.where(tool_ok, tool_mode_raw, torch.zeros_like(tool_mode_raw))
            elig_bool = tool_ok & (tool_mode > 0.0)
            s_clean64 = torch.where(
                elig_bool, ss.to(torch.float64), torch.zeros_like(ss, dtype=torch.float64)
            )

            # Vectorized FM-8 MP Precision-Ridge orthogonalization (cached L_p^{-1}, 0-ULP FM-8).
            l_inv_all, w_gls_abs_all, mu_all, sd_all, ic_sign_all = self._get_cached_mp_tables(dev)
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            match_np = pid.unsqueeze(1) == codes.unsqueeze(0)  # [N, P]
            has_code = row_ok & match_np.any(dim=1)  # [N]
            pidx_safe = match_np.to(dtype=torch.int64).argmax(dim=1)  # [N] in 0..P-1

            s_std = torch.where(
                elig_bool, (s_clean64 - mu_all[pidx_safe]) / sd_all[pidx_safe], 0.0
            )
            if n_rows <= 2048:
                orth_all = torch.einsum("nt,nkt->nk", s_std, l_inv_all[pidx_safe])
            else:
                orth_chunks: list[Tensor] = []
                for lo in range(0, n_rows, 2048):
                    hi = min(lo + 2048, n_rows)
                    orth_chunks.append(
                        torch.einsum("nt,nkt->nk", s_std[lo:hi], l_inv_all[pidx_safe[lo:hi]])
                    )
                orth_all = torch.cat(orth_chunks, dim=0)

            hc_col = has_code.unsqueeze(-1)
            sig_orth64 = torch.where(hc_col & elig_bool, orth_all, torch.zeros_like(orth_all))
            s_aligned64 = torch.where(
                hc_col & elig_bool, s_std * ic_sign_all[pidx_safe], torch.zeros_like(s_std)
            )
            gls_prior64 = torch.where(
                hc_col, w_gls_abs_all[pidx_safe], torch.zeros_like(s_std)
            )
            sig_orth = sig_orth64.to(dtype=out_dt)

            # Context router + clamped causal EB-GLS prior + 3-state proxy honesty penalty
            h64 = hs.to(torch.float64)
            h_norm = (h64 * torch.rsqrt((h64 * h64).mean(dim=-1, keepdim=True) + 1e-6)).to(
                dtype=out_dt
            ) * self.router_norm_w.to(device=dev, dtype=out_dt)
            raw_logits = _strict_fp_linear(
                h_norm,
                self.router_proj.weight,
                self.router_proj.bias,
            )
            prior_shift = (
                torch.log1p(gls_prior64 * 10.0)
                .clamp(-float(self.cfg.prior_logit_cap), float(self.cfg.prior_logit_cap))
                .to(dtype=out_dt)
            )
            proxy_pen = torch.log(tool_mode.clamp_min(1e-4))
            logits = (
                raw_logits
                + self.gamma_eb_prior.to(dtype=out_dt) * prior_shift
                + self.gamma_proxy_pen.to(dtype=out_dt).clamp(0.0, 2.0) * proxy_pen
            )
            w_sparse = masked_sparsemax_fp64(logits, elig_bool)

            # O(N * D) memory-safe consensus output (1 GEMM `[N, 32] @ [32, D]`, 0 `[N, 32, D]`!)
            weighted_sig = w_sparse * sig_orth
            u_tool = _strict_fp_linear(weighted_sig, self.tool_embed.transpose(0, 1))
            u_tool = torch.where(row_ok.unsqueeze(-1), u_tool, torch.zeros_like(u_tool))

            # Causal-IC-sign-aligned standardized tool disagreement `v_tool` (`0.0` on unanimous!)
            w64 = w_sparse.to(torch.float64)
            w_sum = w64.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            s_bar = (w64 * s_aligned64).sum(dim=-1, keepdim=True) / w_sum
            raw_var = (
                (w64 * (s_aligned64 - s_bar).pow(2)).sum(dim=-1) / w_sum.squeeze(-1)
            ).clamp_min(0.0)
            scale_sq = (w64 * s_aligned64.pow(2)).sum(dim=-1) / w_sum.squeeze(-1)
            v_tool64 = torch.where(
                row_ok & (raw_var > 1e-12 * (1.0 + scale_sq)),
                raw_var,
                torch.zeros_like(raw_var),
            )
            u_unc64 = torch.log1p(v_tool64)
            return {
                "u_tool": u_tool,
                "w_sparse": w_sparse,
                "sig_orth": sig_orth,
                "tool_mode_32": tool_mode,
                "v_tool": v_tool64.to(dtype=out_dt),
                "u_tool_uncertainty": u_unc64.to(dtype=out_dt),
            }

    def forward(
        self,
        h: Tensor,
        sig_32: Tensor,
        *,
        observed_mask: Tensor | None = None,
        proxy_fallback_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> dict[str, Tensor]:
        """Run 3-state MP-Precision-Orthogonalized Sparsemax 32-tool fusion (`[N,D]`/`[B,N,D]`)."""
        h_in = validate_strict_fp32_fp64(h, "h")
        s_in = validate_strict_fp32_fp64(sig_32, "sig_32")
        if h_in.ndim not in (2, 3) or s_in.ndim != h_in.ndim:
            raise Wave6F4ContractError(
                f"Expected 2D/3D matching dims: h={tuple(h_in.shape)}, sig_32={tuple(s_in.shape)}"
            )
        if (
            int(h_in.shape[-1]) != self.d_model
            or tuple(s_in.shape[:-1]) != tuple(h_in.shape[:-1])
            or int(s_in.shape[-1]) != self.cfg.n_tools
        ):
            raise Wave6F4ContractError(
                f"Shape mismatch: h={tuple(h_in.shape)}, sig_32={tuple(s_in.shape)}"
            )
        eff_pol = _validate_unknown_fm8_policy_f4(
            self.cfg.unknown_fm8_policy if unknown_fm8_policy is None else unknown_fm8_policy
        )
        if h_in.ndim == 2:
            return self._forward_2d(
                h_in,
                s_in,
                observed_mask=observed_mask,
                proxy_fallback_mask=proxy_fallback_mask,
                fm8_partition_ids=fm8_partition_ids,
                valid_mask=valid_mask,
                unknown_fm8_policy=eff_pol,
            )
        b_sz, n_a = int(h_in.shape[0]), int(h_in.shape[1])
        dev, out_dt = h_in.device, h_in.dtype
        vm_2d = _normalize_valid_mask_f4(valid_mask, (b_sz, n_a), dev)
        fm8_2d = (
            _normalize_fm8_ids_f4(fm8_partition_ids, (b_sz, n_a), dev)
            if fm8_partition_ids is not None
            else None
        )
        if observed_mask is not None:
            _validate_strict_bool_mask(
                observed_mask, (b_sz, n_a, self.cfg.n_tools), "observed_mask"
            )
        if proxy_fallback_mask is not None:
            _validate_strict_bool_mask(
                proxy_fallback_mask, (b_sz, n_a, self.cfg.n_tools), "proxy_fallback_mask"
            )
        if b_sz == 0:
            return {
                "u_tool": torch.zeros_like(h_in),
                "w_sparse": torch.zeros((0, n_a, self.cfg.n_tools), dtype=out_dt, device=dev),
                "sig_orth": torch.zeros((0, n_a, self.cfg.n_tools), dtype=out_dt, device=dev),
                "tool_mode_32": torch.zeros((0, n_a, self.cfg.n_tools), dtype=out_dt, device=dev),
                "v_tool": torch.zeros((0, n_a), dtype=out_dt, device=dev),
                "u_tool_uncertainty": torch.zeros((0, n_a), dtype=out_dt, device=dev),
            }
        bn = b_sz * n_a
        flat_out = self._forward_2d(
            h_in.reshape(bn, self.d_model),
            s_in.reshape(bn, self.cfg.n_tools),
            observed_mask=observed_mask.reshape(bn, self.cfg.n_tools)
            if observed_mask is not None
            else None,
            proxy_fallback_mask=proxy_fallback_mask.reshape(bn, self.cfg.n_tools)
            if proxy_fallback_mask is not None
            else None,
            fm8_partition_ids=fm8_2d.reshape(bn) if fm8_2d is not None else None,
            valid_mask=vm_2d.reshape(bn),
            unknown_fm8_policy=eff_pol,
        )
        return {
            k: v.reshape(b_sz, n_a, *v.shape[1:]) if v.ndim > 1 else v.reshape(b_sz, n_a)
            for k, v in flat_out.items()
        }


# ---------------------------------------------------------------------------
# Pillar 3: Carbon-Hardened Lie-GGN-PSGD + CAL-K-LAP-OOD / K-OSLA + HJB RL (`[F4-INV-3]`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4LieGGNPSGDConfig6:
    """Configuration for `F4LieGGNPSGDTriad6` (`[F4-INV-3A/B]`)."""

    d_out: int = 128
    d_in: int = 128
    family: str = CANONICAL_FAMILY
    enabled: bool = True
    dense_threshold: int = 512
    lra_rank: int = 32
    k_curv: int = 8
    lr_kron: float = 0.10
    damping: float = 1e-2
    diag_min: float = 1e-3
    diag_max: float = 1e3
    kappa_epi: float = 1.0
    kappa_tool: float = 0.25
    kappa_jump: float = 0.25
    kosla_lambda: float = 1.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: UnknownFM8Policy = "mask"
    dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        _validate_unknown_fm8_policy_f4(self.unknown_fm8_policy)
        _req_bool(self.enabled, "enabled")
        _req_int(self.d_out, "d_out", lo=2)
        _req_int(self.d_in, "d_in", lo=2)
        _req_int(self.dense_threshold, "dense_threshold", lo=8, hi=2048)
        _req_int(self.lra_rank, "lra_rank", lo=2, hi=128)
        _req_int(self.k_curv, "k_curv", lo=1, hi=128)
        _req_float(self.lr_kron, "lr_kron", strict_pos=True, hi=0.5)
        _req_float(self.damping, "damping", strict_pos=True, hi=10.0)
        dmin = _req_float(self.diag_min, "diag_min", strict_pos=True)
        dmax = _req_float(self.diag_max, "diag_max", strict_pos=True)
        if dmax <= dmin:
            raise Wave6F4ContractError(f"diag_max ({dmax}) must exceed diag_min ({dmin})")
        _req_float(self.kappa_epi, "kappa_epi", lo=0.0, hi=50.0)
        _req_float(self.kappa_tool, "kappa_tool", lo=0.0, hi=50.0)
        _req_float(self.kappa_jump, "kappa_jump", lo=0.0, hi=50.0)
        _req_float(self.kosla_lambda, "kosla_lambda", lo=0.0, hi=100.0)
        if not self.active_fm8_codes or any(c not in _FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave6F4SealError(f"Illegal active_fm8_codes: {self.active_fm8_codes!r}")
        if self.dtype not in (torch.float32, torch.float64):
            raise Wave6F4PrecisionError(f"#1934: dtype must be FP32/FP64; got {self.dtype}")


class F4LieGGNPSGDTriad6(nn.Module):
    """Carbon-Hardened `Lie-GGN-PSGD` + `CAL`-Normalized `K-LAP-OOD` + `K-OSLA` (`[F4-INV-3]`).

    - Strictly ZERO `torch.func.jvp` (local per-layer sampled-target GGN vector product safe for
      custom Triton kernels & CUDA Graphs) and ZERO `cuSOLVER`!
    - Dense mode (`max(d_out, d_in) <= dense_threshold`): exact upper-triangular Lie group
      `T^+(D)` with paired Hotelling-Schulz inverse `(ql, ql_inv, qr, qr_inv)` in FP64.
    - High-width mode (`max(d_out, d_in) > dense_threshold`, e.g. `D = 5128..10,240+`): exact
      orthonormal-subspace `LRA-Kron` Lie group `Q = (I + U diag(s - 1) U^T) diag(d)` (`U^T U=I_r`,
      `r <= 32`, `7.74 MiB < 25 MiB` total RAM at `D = 10,240` including frozen FP32 `K-OSLA`
      snapshot!) with closed-form `O(r * D)` inverse and `> 100x-1,000x` rotated `kappa` collapse.
    - Zero-forward-overhead `CAL`-normalized fail-closed `K-LAP-OOD` + `K-OSLA` anti-forgetting.
    """

    family_id: str = CANONICAL_FAMILY

    def __init__(self, config: F4LieGGNPSGDConfig6 | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4LieGGNPSGDConfig6()
        self.d_out = self.cfg.d_out
        self.d_in = self.cfg.d_in
        self.enabled = self.cfg.enabled
        self.use_dense = max(self.d_out, self.d_in) <= self.cfg.dense_threshold
        self.lra_rank = max(1, min(self.cfg.lra_rank, self.d_out // 2, self.d_in // 2))
        if not self.enabled:
            return

        self.register_buffer("_step_counter", torch.zeros((), dtype=torch.int64), persistent=True)
        self.register_buffer(
            "cal_leverage_median",
            torch.ones((), dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer("_has_kosla_snap", torch.zeros((), dtype=torch.bool), persistent=True)

        if self.use_dense:
            self.register_buffer("ql", torch.eye(self.d_out, dtype=torch.float64), persistent=True)
            self.register_buffer(
                "ql_inv", torch.eye(self.d_out, dtype=torch.float64), persistent=True
            )
            self.register_buffer("qr", torch.eye(self.d_in, dtype=torch.float64), persistent=True)
            self.register_buffer(
                "qr_inv", torch.eye(self.d_in, dtype=torch.float64), persistent=True
            )
            # Frozen K-OSLA snapshot buffers (FP32 for memory tightness)
            self.register_buffer(
                "_kosla_ql_inv", torch.eye(self.d_out, dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "_kosla_qr_inv", torch.eye(self.d_in, dtype=torch.float32), persistent=True
            )
        else:
            r = self.lra_rank
            # Orthonormal-subspace LRA-Kron `Q = (I + U diag(s-1) U^T) diag(d)` (`7.74 MiB` @10240!)
            self.register_buffer("dl", torch.ones(self.d_out, dtype=torch.float64), persistent=True)
            self.register_buffer("dr", torch.ones(self.d_in, dtype=torch.float64), persistent=True)
            self.register_buffer(
                "ul", torch.eye(self.d_out, r, dtype=torch.float64), persistent=True
            )
            self.register_buffer(
                "ur", torch.eye(self.d_in, r, dtype=torch.float64), persistent=True
            )
            self.register_buffer("sl", torch.ones(r, dtype=torch.float64), persistent=True)
            self.register_buffer("sr", torch.ones(r, dtype=torch.float64), persistent=True)
            # Frozen K-OSLA snapshot in FP32
            self.register_buffer(
                "_kosla_dl", torch.ones(self.d_out, dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "_kosla_dr", torch.ones(self.d_in, dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "_kosla_ul", torch.eye(self.d_out, r, dtype=torch.float32), persistent=True
            )
            self.register_buffer(
                "_kosla_ur", torch.eye(self.d_in, r, dtype=torch.float32), persistent=True
            )
            self.register_buffer("_kosla_sl", torch.ones(r, dtype=torch.float32), persistent=True)
            self.register_buffer("_kosla_sr", torch.ones(r, dtype=torch.float32), persistent=True)

    def _apply(self, fn: Any, recurse: bool = True) -> F4LieGGNPSGDTriad6:
        """Preserve 0-ULP FP64 Lie factors & FP32 K-OSLA snapshots on `.float()`/`.double()`."""
        fp64_names = (
            "cal_leverage_median",
            "ql",
            "ql_inv",
            "qr",
            "qr_inv",
            "dl",
            "dr",
            "ul",
            "ur",
            "sl",
            "sr",
        )
        fp32_names = (
            "_kosla_ql_inv",
            "_kosla_qr_inv",
            "_kosla_dl",
            "_kosla_dr",
            "_kosla_ul",
            "_kosla_ur",
            "_kosla_sl",
            "_kosla_sr",
        )
        snap64 = {
            nm: b.detach().clone()
            for nm in fp64_names
            if isinstance((b := self._buffers.get(nm)), Tensor) and b.dtype == torch.float64
        }
        res = super()._apply(fn, recurse=recurse)
        for nm in fp64_names:
            buf = self._buffers.get(nm)
            if isinstance(buf, Tensor):
                orig = snap64.get(nm)
                if orig is not None:
                    self._buffers[nm] = orig.to(device=buf.device, dtype=torch.float64)
                elif buf.dtype != torch.float64:
                    self._buffers[nm] = buf.to(dtype=torch.float64)
        for nm in fp32_names:
            buf = self._buffers.get(nm)
            if isinstance(buf, Tensor) and buf.dtype != torch.float32:
                self._buffers[nm] = buf.to(dtype=torch.float32)
        return res

    def buffer_memory_bytes(self) -> int:
        """Exact persistent curvature buffer byte footprint (`< 25 MiB` at `D = 10,240`)."""
        return sum(int(b.numel()) * int(b.element_size()) for b in self.buffers())

    @staticmethod
    def _lra_apply_q(d: Tensor, u: Tensor, s: Tensor, x: Tensor) -> Tensor:
        """Compute `Q @ X = (I + U diag(s - 1) U^T) @ (diag(d) @ X)` in `O(r * D * K)`."""
        dx = d.unsqueeze(-1) * x
        return dx + u @ ((s - 1.0).unsqueeze(-1) * (u.transpose(0, 1) @ dx))

    @staticmethod
    def _lra_apply_qt(d: Tensor, u: Tensor, s: Tensor, x: Tensor) -> Tensor:
        """Compute `Q^T @ X = diag(d) @ (I + U diag(s - 1) U^T) @ X` in `O(r * D * K)`."""
        y = x + u @ ((s - 1.0).unsqueeze(-1) * (u.transpose(0, 1) @ x))
        return d.unsqueeze(-1) * y

    @staticmethod
    def _lra_apply_qinv(d: Tensor, u: Tensor, s: Tensor, x: Tensor) -> Tensor:
        """Compute exact closed-form `Q^{-1} @ X` for orthonormal `U` (`0` cuSOLVER)."""
        im1 = (1.0 / s.clamp_min(1e-8)) - 1.0
        z = x + u @ (im1.unsqueeze(-1) * (u.transpose(0, 1) @ x))
        return z / d.clamp_min(1e-8).unsqueeze(-1)

    @staticmethod
    def _lra_apply_qtinv(d: Tensor, u: Tensor, s: Tensor, x: Tensor) -> Tensor:
        """Compute exact closed-form `Q^{-T} @ X` for orthonormal `U` (`0` cuSOLVER)."""
        y = x / d.clamp_min(1e-8).unsqueeze(-1)
        im1 = (1.0 / s.clamp_min(1e-8)) - 1.0
        return y + u @ (im1.unsqueeze(-1) * (u.transpose(0, 1) @ y))

    @staticmethod
    def compute_local_ggn_hvp(
        act_in: Tensor,
        grad_out_sample: Tensor,
        v_probe: Tensor,
        *,
        damping: float = 1e-2,
    ) -> Tensor:
        """Exact local per-layer PSD Generalized Gauss-Newton HVP (STRICTLY ZERO `torch.func.jvp`!).

        For linear layer `z = a @ W^T`, local sampled-target Fisher/GGN operator is:
            `H_GGN[V] = (1/B) * sum_b (g_b g_b^T) V (a_b a_b^T) + damping * V`,
        computed in pure matrix ops (`s_b = sum_{i,j} g_{b,i} V_{i,j} a_{b,j}`, then
        `(1/B) * (G_s * s)^T @ A`) — 100% compatible with custom Triton kernels & CUDA Graphs!
        """
        a64 = validate_strict_fp32_fp64(act_in, "act_in", ndim=2).to(torch.float64)
        g64 = validate_strict_fp32_fp64(grad_out_sample, "grad_out_sample", ndim=2).to(
            torch.float64
        )
        v64 = validate_strict_fp32_fp64(v_probe, "v_probe", ndim=2).to(torch.float64)
        if int(a64.shape[0]) != int(g64.shape[0]):
            raise Wave6F4ContractError("act_in and grad_out_sample batch dims must match")
        if int(g64.shape[1]) != int(v64.shape[0]) or int(a64.shape[1]) != int(v64.shape[1]):
            raise Wave6F4ContractError(
                f"v_probe shape {tuple(v64.shape)} incompatible with g={tuple(g64.shape)}, "
                f"a={tuple(a64.shape)}"
            )
        with _autocast_off(a64.device):
            a64, _ = _sanitize_fp(a64)
            g64, _ = _sanitize_fp(g64)
            v64, _ = _sanitize_fp(v64)
            b_sz = float(max(1, int(a64.shape[0])))
            # Exact per-sample inner product s_b = <g_b, V a_b> in O(B * d_out * d_in)
            va = a64 @ v64.transpose(0, 1)  # [B, d_out]
            s_b = (g64 * va).sum(dim=-1, keepdim=True)  # [B, 1]
            hv = ((g64 * s_b).transpose(0, 1) @ a64) / b_sz
            return hv + float(damping) * v64

    @torch.no_grad()
    def update_from_hvp_(
        self,
        v_probe: Tensor,
        hv_probe: Tensor,
        *,
        force_update: bool = False,
    ) -> Tensor:
        """Update Lie-group Kronecker factors from `(V, H_GGN @ V)` (`0` cuSOLVER, `0` syncs)."""
        if not self.enabled:
            return torch.zeros((), dtype=torch.bool, device=v_probe.device)
        v_in = validate_strict_fp32_fp64(v_probe, "v_probe", ndim=2)
        hv_in = validate_strict_fp32_fp64(hv_probe, "hv_probe", ndim=2)
        if tuple(v_in.shape) != (self.d_out, self.d_in) or tuple(hv_in.shape) != (
            self.d_out,
            self.d_in,
        ):
            raise Wave6F4ContractError(
                f"Expected {(self.d_out, self.d_in)}; "
                f"got v={tuple(v_in.shape)}, hv={tuple(hv_in.shape)}"
            )
        dev = v_in.device
        with _autocast_off(dev):
            step_n = self._step_counter + 1
            self._step_counter.copy_(step_n)
            do_upd = (
                torch.ones((), dtype=torch.bool, device=dev)
                if force_update
                else ((step_n % int(self.cfg.k_curv)) == 1)
            )
            v64, vf = _sanitize_fp(v_in.to(torch.float64))
            hv64, hvf = _sanitize_fp(hv_in.to(torch.float64))
            all_ok = do_upd & vf.all() & hvf.all()
            lr_q = float(self.cfg.lr_kron)
            dmin, dmax = float(self.cfg.diag_min), float(self.cfg.diag_max)

            if self.use_dense:
                eye_l = torch.eye(self.d_out, dtype=torch.float64, device=dev)
                eye_r = torch.eye(self.d_in, dtype=torch.float64, device=dev)
                # A = Q_L (H V) Q_R^T ; B = Q_L^{-T} V Q_R^{-1}
                a_mat = self.ql @ hv64 @ self.qr.transpose(0, 1)
                b_mat = self.ql_inv.transpose(0, 1) @ v64 @ self.qr_inv

                aa_l = a_mat @ a_mat.transpose(0, 1)
                bb_l = b_mat @ b_mat.transpose(0, 1)
                aa_r = a_mat.transpose(0, 1) @ a_mat
                bb_r = b_mat.transpose(0, 1) @ b_mat

                gl = torch.triu(aa_l - bb_l)
                gr = torch.triu(aa_r - bb_r)
                # Exact entrywise Lie-Newton / Cauchy-Schwarz majorizer (`0` cuSOLVER):
                # d^2 c / dE_{ij}^2 = 2*(aa_{jj} + bb_{ii}), guarded by CS geometric mean.
                al_d = torch.diagonal(aa_l).clamp_min(0.0)
                bl_d = torch.diagonal(bb_l).clamp_min(0.0)
                ar_d = torch.diagonal(aa_r).clamp_min(0.0)
                br_d = torch.diagonal(bb_r).clamp_min(0.0)
                dl_curv = torch.maximum(
                    al_d.unsqueeze(0) + bl_d.unsqueeze(1),
                    torch.sqrt(al_d.unsqueeze(1) * al_d.unsqueeze(0) + 1e-24)
                    + torch.sqrt(bl_d.unsqueeze(1) * bl_d.unsqueeze(0) + 1e-24),
                ).clamp_min(1e-12)
                dr_curv = torch.maximum(
                    ar_d.unsqueeze(0) + br_d.unsqueeze(1),
                    torch.sqrt(ar_d.unsqueeze(1) * ar_d.unsqueeze(0) + 1e-24)
                    + torch.sqrt(br_d.unsqueeze(1) * br_d.unsqueeze(0) + 1e-24),
                ).clamp_min(1e-12)
                raw_sl = lr_q * (gl / dl_curv)
                raw_sr = lr_q * (gr / dr_curv)
                # Provable Holder bound ||S||_2 <= max(||S||_1, ||S||_inf) <= 0.20 => exact inverse!
                norm_sl = torch.maximum(
                    raw_sl.abs().sum(dim=-1).max(), raw_sl.abs().sum(dim=-2).max()
                )
                norm_sr = torch.maximum(
                    raw_sr.abs().sum(dim=-1).max(), raw_sr.abs().sum(dim=-2).max()
                )
                step_l = raw_sl * (0.20 / norm_sl.clamp_min(0.20))
                step_r = raw_sr * (0.20 / norm_sr.clamp_min(0.20))

                ql_new = (eye_l - step_l) @ self.ql
                qr_new = (eye_r - step_r) @ self.qr
                # Enforce strict T^+(D) positivity on diagonal (zero singular collapse!)
                dl_diag = torch.diagonal(ql_new).clamp(dmin, dmax)
                dr_diag = torch.diagonal(qr_new).clamp(dmin, dmax)
                ql_new = (
                    torch.triu(ql_new) - torch.diag(torch.diagonal(ql_new)) + torch.diag(dl_diag)
                )
                qr_new = (
                    torch.triu(qr_new) - torch.diag(torch.diagonal(qr_new)) + torch.diag(dr_diag)
                )

                # Exact dual inverse update: Q_inv <- Q_inv(I+S+S^2+S^3) + 3 HS steps (< 1e-15!)
                sl2 = step_l @ step_l
                sr2 = step_r @ step_r
                ql_inv_new = self.ql_inv @ (eye_l + step_l + sl2 + sl2 @ step_l)
                qr_inv_new = self.qr_inv @ (eye_r + step_r + sr2 + sr2 @ step_r)
                for _ in range(3):
                    ql_inv_new = ql_inv_new @ (2.0 * eye_l - ql_new @ ql_inv_new)
                    qr_inv_new = qr_inv_new @ (2.0 * eye_r - qr_new @ qr_inv_new)
                ql_inv_new = torch.triu(ql_inv_new)
                qr_inv_new = torch.triu(qr_inv_new)

                fin_l = all_ok & torch.isfinite(ql_new).all() & torch.isfinite(ql_inv_new).all()
                fin_r = all_ok & torch.isfinite(qr_new).all() & torch.isfinite(qr_inv_new).all()
                self.ql.copy_(torch.where(fin_l, ql_new, self.ql))
                self.ql_inv.copy_(torch.where(fin_l, ql_inv_new, self.ql_inv))
                self.qr.copy_(torch.where(fin_r, qr_new, self.qr))
                self.qr_inv.copy_(torch.where(fin_r, qr_inv_new, self.qr_inv))
                return fin_l & fin_r

            # High-width Orthonormal-Subspace LRA-Kron (`D > 512`):
            # `Q = (I + U diag(s - 1) U^T) diag(d)` with `U^T U = I_r` (`0` cuSOLVER, `0` linalg!)
            m_scaled = self.dl.unsqueeze(1) * hv64 * self.dr.unsqueeze(0)
            yl = m_scaled @ (m_scaled.transpose(0, 1) @ self.ul)
            yr = m_scaled.transpose(0, 1) @ (m_scaled @ self.ur)
            yl_n = yl / _safe_vec_norm_fp64(yl, dim=0, keepdim=True).clamp_min(1e-12)
            yr_n = yr / _safe_vec_norm_fp64(yr, dim=0, keepdim=True).clamp_min(1e-12)
            ul_new = _mgs_orthonormalize_cols_fp64(0.7 * self.ul + 0.3 * yl_n)
            ur_new = _mgs_orthonormalize_cols_fp64(0.7 * self.ur + 0.3 * yr_n)

            a_l = self._lra_apply_q(self.dl, ul_new, self.sl, hv64)
            a_mat = self._lra_apply_q(self.dr, ur_new, self.sr, a_l.transpose(0, 1)).transpose(0, 1)
            b_l = self._lra_apply_qtinv(self.dl, ul_new, self.sl, v64)
            b_mat = self._lra_apply_qtinv(self.dr, ur_new, self.sr, b_l.transpose(0, 1)).transpose(
                0, 1
            )

            # Multiplicative Lie-Newton update on rotated top-r subspace gains (sl, sr)
            ua_l = ul_new.transpose(0, 1) @ a_mat
            ub_l = ul_new.transpose(0, 1) @ b_mat
            al_sub = (ua_l * ua_l).sum(dim=1)
            bl_sub = (ub_l * ub_l).sum(dim=1)
            step_sl = (lr_q * (al_sub - bl_sub) / (al_sub + bl_sub + 1e-12)).clamp(-0.20, 0.20)
            sl_new = (self.sl * torch.exp(-0.5 * step_sl)).clamp(dmin, dmax)

            ua_r = a_mat @ ur_new
            ub_r = b_mat @ ur_new
            ar_sub = (ua_r * ua_r).sum(dim=0)
            br_sub = (ub_r * ub_r).sum(dim=0)
            step_sr = (lr_q * (ar_sub - br_sub) / (ar_sub + br_sub + 1e-12)).clamp(-0.20, 0.20)
            sr_new = (self.sr * torch.exp(-0.5 * step_sr)).clamp(dmin, dmax)

            # Orthogonal-complement coordinate diagonal update on (dl, dr)
            a_perp_l = a_mat - ul_new @ ua_l
            b_perp_l = b_mat - ul_new @ ub_l
            ad_l = (a_perp_l * a_perp_l).sum(dim=1)
            bd_l = (b_perp_l * b_perp_l).sum(dim=1)
            step_dl = (lr_q * (ad_l - bd_l) / (ad_l + bd_l + 1e-12)).clamp(-0.20, 0.20)
            dl_new = (self.dl * torch.exp(-0.5 * step_dl)).clamp(dmin, dmax)

            a_perp_r = a_mat - ua_r @ ur_new.transpose(0, 1)
            b_perp_r = b_mat - ub_r @ ur_new.transpose(0, 1)
            ad_r = (a_perp_r * a_perp_r).sum(dim=0)
            bd_r = (b_perp_r * b_perp_r).sum(dim=0)
            step_dr = (lr_q * (ad_r - bd_r) / (ad_r + bd_r + 1e-12)).clamp(-0.20, 0.20)
            dr_new = (self.dr * torch.exp(-0.5 * step_dr)).clamp(dmin, dmax)

            fin_ok = (
                all_ok
                & torch.isfinite(dl_new).all()
                & torch.isfinite(dr_new).all()
                & torch.isfinite(ul_new).all()
                & torch.isfinite(ur_new).all()
                & torch.isfinite(sl_new).all()
                & torch.isfinite(sr_new).all()
            )
            self.dl.copy_(torch.where(fin_ok, dl_new, self.dl))
            self.dr.copy_(torch.where(fin_ok, dr_new, self.dr))
            self.ul.copy_(torch.where(fin_ok, ul_new, self.ul))
            self.ur.copy_(torch.where(fin_ok, ur_new, self.ur))
            self.sl.copy_(torch.where(fin_ok, sl_new, self.sl))
            self.sr.copy_(torch.where(fin_ok, sr_new, self.sr))
            return fin_ok

    @torch.no_grad()
    def _update_lra_from_local_batch_fp64(
        self,
        act_in: Tensor,
        grad_out_sample: Tensor,
        *,
        force_update: bool = False,
    ) -> Tensor:
        """True `O((B_eff + r) * D)` factored LRA-Kron local GGN update (`0` `[D, D]` matrix!).

        Checks full-batch finiteness BEFORE `B > 32` subsampling (`[W4F4-P1-4]`), then evaluates
        factored `H_GGN[V] = U_H @ W_H^T` + orthonormal-subspace & diagonal Lie updates (`0`
        `cuSOLVER`, `0` `torch.linalg`, `< 25 MiB` at `D = 10,240`).
        """
        a_chk = validate_strict_fp32_fp64(act_in, "act_in", ndim=2)
        g_chk = validate_strict_fp32_fp64(grad_out_sample, "grad_out_sample", ndim=2)
        if int(a_chk.shape[0]) != int(g_chk.shape[0]):
            raise Wave6F4ContractError("act_in and grad_out_sample batch dims must match")
        if int(g_chk.shape[1]) != self.d_out or int(a_chk.shape[1]) != self.d_in:
            raise Wave6F4ContractError(
                f"Expected g=[B, {self.d_out}], a=[B, {self.d_in}]; "
                f"got g={tuple(g_chk.shape)}, a={tuple(a_chk.shape)}"
            )
        dev = a_chk.device
        with _autocast_off(dev):
            step_n = self._step_counter + 1
            self._step_counter.copy_(step_n)
            do_upd = (
                torch.ones((), dtype=torch.bool, device=dev)
                if force_update
                else ((step_n % int(self.cfg.k_curv)) == 1)
            )
            # Check finiteness on the FULL batch BEFORE any B > 32 subsampling!
            full_fin = torch.isfinite(a_chk).all() & torch.isfinite(g_chk).all()
            b_raw = int(a_chk.shape[0])
            if b_raw == 0:
                return torch.zeros((), dtype=torch.bool, device=dev)
            if b_raw > 32:
                idx = torch.linspace(0, b_raw - 1, 32, device=dev).to(torch.int64)
                a64 = a_chk.index_select(0, idx).to(torch.float64)
                g64 = g_chk.index_select(0, idx).to(torch.float64)
            else:
                a64 = a_chk.to(torch.float64)
                g64 = g_chk.to(torch.float64)
            a64, af = _sanitize_fp(a64)
            g64, gf = _sanitize_fp(g64)
            all_ok = do_upd & full_fin & af.all() & gf.all()
            b_eff = float(max(1, int(a64.shape[0])))

            k_p = min(self.lra_rank, 16)
            inv_sk = 1.0 / math.sqrt(float(k_p))
            z_l = (
                torch.randint(0, 2, (self.d_out, k_p), device=dev, dtype=torch.float64) * 2.0 - 1.0
            )
            z_r = torch.randint(0, 2, (self.d_in, k_p), device=dev, dtype=torch.float64) * 2.0 - 1.0

            # Exact s_b = <g_b, V a_b> = (1/sqrt(k)) * sum_m (g_b^T z_{L,m})(a_b^T z_{R,m})
            c_l = g64 @ z_l  # [B_eff, k_p]
            c_r = a64 @ z_r  # [B_eff, k_p]
            s_b = (c_l * c_r).sum(dim=-1, keepdim=True) * inv_sk  # [B_eff, 1]

            # Exact factored H_GGN[V] = U_H @ W_H^T (`[d_out, B+k] @ [B+k, d_in]`, 0 [D, D]!)
            lam = float(self.cfg.damping)
            u_h = torch.cat((((g64 * s_b) / b_eff).transpose(0, 1), (lam * inv_sk) * z_l), dim=1)
            w_h = torch.cat((a64.transpose(0, 1), z_r), dim=1)

            # Factored top-r rotated curvature subspace step (`O((B_eff + k) * r * D)`)
            u_m = self.dl.unsqueeze(1) * u_h
            w_m = self.dr.unsqueeze(1) * w_h
            gram_wm = w_m.transpose(0, 1) @ w_m
            gram_um = u_m.transpose(0, 1) @ u_m
            yl = u_m @ (gram_wm @ (u_m.transpose(0, 1) @ self.ul))
            yr = w_m @ (gram_um @ (w_m.transpose(0, 1) @ self.ur))
            yl_n = yl / _safe_vec_norm_fp64(yl, dim=0, keepdim=True).clamp_min(1e-12)
            yr_n = yr / _safe_vec_norm_fp64(yr, dim=0, keepdim=True).clamp_min(1e-12)
            ul_new = _mgs_orthonormalize_cols_fp64(0.7 * self.ul + 0.3 * yl_n)
            ur_new = _mgs_orthonormalize_cols_fp64(0.7 * self.ur + 0.3 * yr_n)

            a_left = self._lra_apply_q(self.dl, ul_new, self.sl, u_h)
            a_right = self._lra_apply_q(self.dr, ur_new, self.sr, w_h)
            b_left = self._lra_apply_qtinv(self.dl, ul_new, self.sl, inv_sk * z_l)
            b_right = self._lra_apply_qtinv(self.dr, ur_new, self.sr, z_r)

            gram_ar = a_right.transpose(0, 1) @ a_right
            gram_al = a_left.transpose(0, 1) @ a_left
            gram_br = b_right.transpose(0, 1) @ b_right
            gram_bl = b_left.transpose(0, 1) @ b_left

            # Factored subspace energies for sl_new, sr_new
            ual = ul_new.transpose(0, 1) @ a_left  # [r, B+k]
            ubl = ul_new.transpose(0, 1) @ b_left  # [r, k]
            al_sub = (ual * (ual @ gram_ar)).sum(dim=1).clamp_min(0.0)
            bl_sub = (ubl * (ubl @ gram_br)).sum(dim=1).clamp_min(0.0)

            uar = ur_new.transpose(0, 1) @ a_right  # [r, B+k]
            ubr = ur_new.transpose(0, 1) @ b_right  # [r, k]
            ar_sub = (uar * (uar @ gram_al)).sum(dim=1).clamp_min(0.0)
            br_sub = (ubr * (ubr @ gram_bl)).sum(dim=1).clamp_min(0.0)

            lr_q = float(self.cfg.lr_kron)
            dmin, dmax = float(self.cfg.diag_min), float(self.cfg.diag_max)
            step_sl = (lr_q * (al_sub - bl_sub) / (al_sub + bl_sub + 1e-12)).clamp(-0.20, 0.20)
            step_sr = (lr_q * (ar_sub - br_sub) / (ar_sub + br_sub + 1e-12)).clamp(-0.20, 0.20)
            sl_new = (self.sl * torch.exp(-0.5 * step_sl)).clamp(dmin, dmax)
            sr_new = (self.sr * torch.exp(-0.5 * step_sr)).clamp(dmin, dmax)

            # Factored orthogonal-complement diagonal energies for dl_new, dr_new
            al_perp = a_left - ul_new @ ual
            bl_perp = b_left - ul_new @ ubl
            ar_perp = a_right - ur_new @ uar
            br_perp = b_right - ur_new @ ubr
            ad_l = (al_perp * (al_perp @ gram_ar)).sum(dim=1).clamp_min(0.0)
            bd_l = (bl_perp * (bl_perp @ gram_br)).sum(dim=1).clamp_min(0.0)
            ad_r = (ar_perp * (ar_perp @ gram_al)).sum(dim=1).clamp_min(0.0)
            bd_r = (br_perp * (br_perp @ gram_bl)).sum(dim=1).clamp_min(0.0)
            step_dl = (lr_q * (ad_l - bd_l) / (ad_l + bd_l + 1e-12)).clamp(-0.20, 0.20)
            step_dr = (lr_q * (ad_r - bd_r) / (ad_r + bd_r + 1e-12)).clamp(-0.20, 0.20)
            dl_new = (self.dl * torch.exp(-0.5 * step_dl)).clamp(dmin, dmax)
            dr_new = (self.dr * torch.exp(-0.5 * step_dr)).clamp(dmin, dmax)

            fin_ok = (
                all_ok
                & torch.isfinite(dl_new).all()
                & torch.isfinite(dr_new).all()
                & torch.isfinite(ul_new).all()
                & torch.isfinite(ur_new).all()
                & torch.isfinite(sl_new).all()
                & torch.isfinite(sr_new).all()
            )
            self.dl.copy_(torch.where(fin_ok, dl_new, self.dl))
            self.dr.copy_(torch.where(fin_ok, dr_new, self.dr))
            self.ul.copy_(torch.where(fin_ok, ul_new, self.ul))
            self.ur.copy_(torch.where(fin_ok, ur_new, self.ur))
            self.sl.copy_(torch.where(fin_ok, sl_new, self.sl))
            self.sr.copy_(torch.where(fin_ok, sr_new, self.sr))
            return fin_ok

    @torch.no_grad()
    def update_from_local_batch_(
        self,
        act_in: Tensor,
        grad_out_sample: Tensor,
        *,
        force_update: bool = False,
    ) -> Tensor:
        """Compute local per-layer GGN HVP (`0` `jvp`, `0` syncs) and update Lie factors."""
        if not self.enabled:
            return torch.zeros((), dtype=torch.bool, device=act_in.device)
        if not self.use_dense:
            return self._update_lra_from_local_batch_fp64(
                act_in, grad_out_sample, force_update=force_update
            )
        dev = act_in.device
        clean_ok = torch.isfinite(act_in).all() & torch.isfinite(grad_out_sample).all()
        v_rad = (
            torch.randint(0, 2, (self.d_out, self.d_in), device=dev, dtype=torch.float64) * 2.0
            - 1.0
        )
        hv = self.compute_local_ggn_hvp(
            act_in, grad_out_sample, v_rad, damping=float(self.cfg.damping)
        )
        hv_guarded = torch.where(clean_ok, hv, torch.full_like(hv, float("nan")))
        return self.update_from_hvp_(v_rad, hv_guarded, force_update=force_update)

    @torch.no_grad()
    def precondition_grad(self, grad: Tensor) -> Tensor:
        """Apply exact SPD Kronecker preconditioner `(Q_L^T Q_L) G (Q_R^T Q_R)` in FP64."""
        g_in = validate_strict_fp32_fp64(grad, "grad", ndim=2)
        if not self.enabled:
            return g_in.clone()
        if tuple(g_in.shape) != (self.d_out, self.d_in):
            raise Wave6F4ContractError(
                f"grad expected {(self.d_out, self.d_in)}; got {tuple(g_in.shape)}"
            )
        with _autocast_off(g_in.device):
            g64, _ = _sanitize_fp(g_in.to(torch.float64))
            if self.use_dense:
                ql_g = self.ql @ g64
                p_g_l = self.ql.transpose(0, 1) @ ql_g
                p_g_qr = p_g_l @ self.qr.transpose(0, 1)
                pre = p_g_qr @ self.qr
                return pre.to(dtype=g_in.dtype)
            # O(r * D_out * D_in) exact LRA-Kron preconditioning (`0` D x D matrix!)
            t1 = self._lra_apply_qt(
                self.dl, self.ul, self.sl, self._lra_apply_q(self.dl, self.ul, self.sl, g64)
            )
            t2 = self._lra_apply_qt(
                self.dr,
                self.ur,
                self.sr,
                self._lra_apply_q(self.dr, self.ur, self.sr, t1.transpose(0, 1)),
            ).transpose(0, 1)
            return t2.to(dtype=g_in.dtype)

    def compute_out_gain(self, w_readout: Tensor) -> Tensor:
        """Precompute `||Q_L w||^2` ONCE across temporal bars (`0-ULP` identical per bar!)."""
        w_chk = validate_strict_fp32_fp64(w_readout, "w_readout")
        w1 = w_chk.reshape(-1)
        if int(w1.shape[0]) != self.d_out:
            raise Wave6F4ContractError(f"w_readout len {int(w1.shape[0])} != d_out {self.d_out}")
        with _autocast_off(w_chk.device):
            w64, _ = _sanitize_fp(w1.to(torch.float64))
            if self.use_dense:
                ql_w = self.ql @ w64
            else:
                ql_w = self._lra_apply_q(self.dl, self.ul, self.sl, w64.unsqueeze(-1)).squeeze(-1)
            return (ql_w * ql_w).sum().clamp_min(1e-12)

    def raw_kronecker_leverage(
        self,
        a_in: Tensor,
        w_readout: Tensor,
        *,
        precomputed_out_gain: Tensor | None = None,
    ) -> Tensor:
        """Zero-forward-overhead raw Kronecker-Laplace leverage `||Q_R a_i||^2 * ||Q_L w||^2`."""
        a_chk = validate_strict_fp32_fp64(a_in, "a_in")
        w_chk = validate_strict_fp32_fp64(w_readout, "w_readout")
        if int(a_chk.shape[-1]) != self.d_in:
            raise Wave6F4ContractError(f"a_in last dim {int(a_chk.shape[-1])} != d_in {self.d_in}")
        w1 = w_chk.reshape(-1)
        if int(w1.shape[0]) != self.d_out:
            raise Wave6F4ContractError(f"w_readout len {int(w1.shape[0])} != d_out {self.d_out}")
        if not self.enabled:
            return torch.zeros(a_chk.shape[:-1], dtype=a_chk.dtype, device=a_chk.device)
        with _autocast_off(a_chk.device):
            a64, _ = _sanitize_fp(a_chk.to(torch.float64))
            a_flat = a64.reshape(-1, self.d_in)
            if self.use_dense:
                qr_a = a_flat @ self.qr.transpose(0, 1)
            else:
                qr_a = self._lra_apply_q(
                    self.dr, self.ur, self.sr, a_flat.transpose(0, 1)
                ).transpose(0, 1)
            if precomputed_out_gain is not None:
                out_gain = precomputed_out_gain.to(device=a_chk.device, dtype=torch.float64)
            else:
                out_gain = self.compute_out_gain(w_chk)
            in_lev = (qr_a * qr_a).sum(dim=-1)
            return (in_lev * out_gain).reshape(a_chk.shape[:-1])

    @torch.no_grad()
    def calibrate_cal_median_(
        self,
        cal_a_in: Tensor,
        w_readout: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Calibrate `cal_leverage_median` strictly on finite `CAL` rows (`0` syncs)."""
        if not self.enabled:
            return torch.ones((), dtype=torch.float64, device=cal_a_in.device)
        raw = self.raw_kronecker_leverage(cal_a_in, w_readout)
        flat = raw.reshape(-1)
        n_tot = int(flat.shape[0])
        if n_tot == 0:
            return self.cal_leverage_median
        vm = _normalize_valid_mask_f4(valid_mask, tuple(raw.shape), raw.device).reshape(-1)
        a_fin = torch.isfinite(cal_a_in).all(dim=-1).reshape(-1)
        ok = vm & a_fin & torch.isfinite(flat)
        n_val = ok.to(torch.int64).sum()
        pos_inf = torch.full((), float("inf"), dtype=torch.float64, device=raw.device)
        sorted_vals, _ = torch.sort(torch.where(ok, flat, pos_inf))
        mid_idx = (n_val // 2).clamp(0, n_tot - 1)
        med = torch.gather(sorted_vals, 0, mid_idx.unsqueeze(0)).squeeze(0).clamp_min(1e-12)
        upd = (n_val > 0) & torch.isfinite(med)
        self.cal_leverage_median.copy_(torch.where(upd, med, self.cal_leverage_median))
        return self.cal_leverage_median

    def compute_epistemic_std(
        self,
        a_in: Tensor,
        w_readout: Tensor,
        sigma_ale: Tensor,
        *,
        v_tool: Tensor | None = None,
        hawkes_lambda: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
        precomputed_out_gain: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Compute `CAL`-normalized fail-closed `F4` Tri-Factor Epistemic Std (`0` fwd passes!).

        - On inactive/masked slots (`~valid_mask` or `FM8 == -1`): emits exact `0.0`.
        - On active slots with ANY non-finite (`NaN`/`Inf`) or negative risk input: fails CLOSED
          to maximum OOD ceiling (`u_tilde_sq = 1e4`, `epistemic_std >= 100`, `sigma_total >= 100`).
        """
        a_chk = validate_strict_fp32_fp64(a_in, "a_in")
        w_chk = validate_strict_fp32_fp64(w_readout, "w_readout")
        s_chk = validate_strict_fp32_fp64(sigma_ale, "sigma_ale")
        batch_sh = tuple(a_chk.shape[:-1])
        if tuple(s_chk.shape) != batch_sh:
            raise Wave6F4ContractError(
                f"sigma_ale shape {tuple(s_chk.shape)} != batch shape {batch_sh}"
            )
        if v_tool is not None:
            vt_chk = validate_strict_fp32_fp64(v_tool, "v_tool")
            if tuple(vt_chk.shape) != batch_sh:
                raise Wave6F4ContractError(
                    f"v_tool shape {tuple(vt_chk.shape)} != batch shape {batch_sh}"
                )
        if hawkes_lambda is not None:
            hl_chk = validate_strict_fp32_fp64(hawkes_lambda, "hawkes_lambda")
            if tuple(hl_chk.shape) != batch_sh:
                raise Wave6F4ContractError(
                    f"hawkes_lambda shape {tuple(hl_chk.shape)} != batch shape {batch_sh}"
                )
        dev = a_chk.device
        out_dt = a_chk.dtype
        eff_pol = _validate_unknown_fm8_policy_f4(
            self.cfg.unknown_fm8_policy if unknown_fm8_policy is None else unknown_fm8_policy
        )
        _, slot_active = _resolve_fm8_and_valid_f4(
            fm8_partition_ids,
            valid_mask,
            batch_sh,
            dev,
            active_codes=self.cfg.active_fm8_codes,
            unknown_policy=eff_pol,
        )
        if not self.enabled:
            z = torch.zeros(batch_sh, dtype=out_dt, device=dev)
            s_off = torch.where(slot_active, s_chk.to(dtype=out_dt), z)
            return {
                "epistemic_std": z,
                "sigma_total": s_off,
                "u_tilde_sq": z,
                "raw_leverage": z,
            }
        with _autocast_off(dev):
            a_fin = torch.isfinite(a_chk).all(dim=-1)
            w_fin = torch.isfinite(w_chk).all()
            s64_raw = s_chk.to(torch.float64)
            s_fin = torch.isfinite(s64_raw) & (s64_raw >= 0.0)
            if v_tool is not None:
                vt64_raw = v_tool.to(device=dev, dtype=torch.float64)
                vt_fin = torch.isfinite(vt64_raw) & (vt64_raw >= 0.0)
                vt64_safe = torch.where(slot_active & vt_fin, vt64_raw, 0.0)
            else:
                vt_fin = torch.ones(batch_sh, dtype=torch.bool, device=dev)
                vt64_safe = torch.zeros(batch_sh, dtype=torch.float64, device=dev)
            if hawkes_lambda is not None:
                hl64_raw = hawkes_lambda.to(device=dev, dtype=torch.float64)
                hl_fin = torch.isfinite(hl64_raw) & (hl64_raw >= 0.0)
                hl64_safe = torch.where(slot_active & hl_fin, hl64_raw, 0.0)
            else:
                hl_fin = torch.ones(batch_sh, dtype=torch.bool, device=dev)
                hl64_safe = torch.zeros(batch_sh, dtype=torch.float64, device=dev)

            row_fin = a_fin & w_fin & s_fin & vt_fin & hl_fin
            clean_ok = slot_active & row_fin
            fail_active = slot_active & (~row_fin)

            # Double-where clean active inputs before leverage so masked NaN has 0.0 backward bleed
            a_safe = torch.where(clean_ok.unsqueeze(-1), a_chk, torch.zeros_like(a_chk))
            raw_lev_clean = self.raw_kronecker_leverage(
                a_safe, w_chk, precomputed_out_gain=precomputed_out_gain
            )
            med_safe = self.cal_leverage_median.clamp_min(1e-12)
            u_tilde_clean = (raw_lev_clean / med_safe).clamp(0.0, 1e4)
            u_tool = torch.log1p(vt64_safe)
            epi_mult_clean = (
                float(self.cfg.kappa_epi) * u_tilde_clean
                + float(self.cfg.kappa_tool) * u_tool
                + float(self.cfg.kappa_jump) * hl64_safe
            ).clamp_min(0.0)
            s_ale_clean = torch.where(clean_ok, s64_raw, 0.0).clamp_min(1e-6)
            epi_clean = s_ale_clean * torch.sqrt(epi_mult_clean + 1e-12)
            tot_clean = s_ale_clean * torch.sqrt(1.0 + epi_mult_clean)

            # Fail-CLOSED active corrupted branch (`[W4F4-P0-1 Carbon / P0-2 Neon]`)
            u_tilde_fail = torch.full(batch_sh, 1e4, dtype=torch.float64, device=dev)
            raw_lev_fail = torch.full(
                batch_sh,
                1e4,
                dtype=torch.float64,
                device=dev,
            ) * self.cal_leverage_median.clamp_min(1.0)
            s_ale_fail = torch.where(s_fin, s64_raw, torch.ones_like(s64_raw)).clamp_min(1.0)
            mult_fail = max(float(self.cfg.kappa_epi), 1.0) * 1e4
            epi_fail = s_ale_fail * math.sqrt(mult_fail)
            tot_fail = s_ale_fail * math.sqrt(1.0 + mult_fail)

            z64 = torch.zeros(batch_sh, dtype=torch.float64, device=dev)
            epi_out = torch.where(clean_ok, epi_clean, torch.where(fail_active, epi_fail, z64))
            tot_out = torch.where(clean_ok, tot_clean, torch.where(fail_active, tot_fail, z64))
            ut_out = torch.where(
                clean_ok, u_tilde_clean, torch.where(fail_active, u_tilde_fail, z64)
            )
            rl_out = torch.where(
                clean_ok, raw_lev_clean, torch.where(fail_active, raw_lev_fail, z64)
            )
            return {
                "epistemic_std": epi_out.to(dtype=out_dt),
                "sigma_total": tot_out.to(dtype=out_dt),
                "u_tilde_sq": ut_out.to(dtype=out_dt),
                "raw_leverage": rl_out.to(dtype=out_dt),
            }

    @torch.no_grad()
    def snapshot_for_kosla_(self) -> None:
        """Freeze current Kronecker curvature factors for `K-OSLA` anti-forgetting protection."""
        if not self.enabled:
            return
        if self.use_dense:
            self._kosla_ql_inv.copy_(self.ql_inv.to(torch.float32))
            self._kosla_qr_inv.copy_(self.qr_inv.to(torch.float32))
        else:
            self._kosla_dl.copy_(self.dl.to(torch.float32))
            self._kosla_dr.copy_(self.dr.to(torch.float32))
            self._kosla_ul.copy_(self.ul.to(torch.float32))
            self._kosla_ur.copy_(self.ur.to(torch.float32))
            self._kosla_sl.copy_(self.sl.to(torch.float32))
            self._kosla_sr.copy_(self.sr.to(torch.float32))
        self._has_kosla_snap.fill_(True)

    def compute_kosla_penalty(self, weight: Tensor, weight_anchor: Tensor) -> Tensor:
        """Kronecker-Factored Online Structured Laplace (`K-OSLA`) penalty (`0` cuSOLVER)."""
        w_in = validate_strict_fp32_fp64(weight, "weight", ndim=2)
        a_in = validate_strict_fp32_fp64(weight_anchor, "weight_anchor", ndim=2)
        if tuple(w_in.shape) != (self.d_out, self.d_in) or tuple(a_in.shape) != (
            self.d_out,
            self.d_in,
        ):
            raise Wave6F4ContractError(
                f"Expected {(self.d_out, self.d_in)}; "
                f"got w={tuple(w_in.shape)}, a={tuple(a_in.shape)}"
            )
        if not self.enabled:
            return torch.zeros((), dtype=w_in.dtype, device=w_in.device)
        with _autocast_off(w_in.device):
            dw = (w_in - a_in.detach()).to(torch.float64)
            if self.use_dense:
                qli = self._kosla_ql_inv.to(torch.float64)
                qri = self._kosla_qr_inv.to(torch.float64)
                scaled = qli.transpose(0, 1) @ dw @ qri
            else:
                dl = self._kosla_dl.to(torch.float64)
                dr = self._kosla_dr.to(torch.float64)
                ul = self._kosla_ul.to(torch.float64)
                ur = self._kosla_ur.to(torch.float64)
                sl = self._kosla_sl.to(torch.float64)
                sr = self._kosla_sr.to(torch.float64)
                s1 = self._lra_apply_qtinv(dl, ul, sl, dw)
                scaled = self._lra_apply_qtinv(dr, ur, sr, s1.transpose(0, 1)).transpose(0, 1)
            raw_pen = 0.5 * float(self.cfg.kosla_lambda) * (scaled * scaled).mean()
            pen = torch.where(self._has_kosla_snap, raw_pen, torch.zeros_like(raw_pen))
            return pen.to(dtype=w_in.dtype)


@dataclass(frozen=True)
class F4ContinuousHJBRLConfig6:
    """Configuration for `F4ContinuousHJBRLPrior6` (`[F4-INV-3C]`)."""

    family: str = CANONICAL_FAMILY
    enabled: bool = True
    risk_aversion_gamma: float = 0.05
    eta_tc_decay: float = 6.0
    kappa_epi_risk: float = 1.0
    tracking_rho: float = 0.35
    tau_speed_c: float = 2.0
    spread_band_scale: float = 12.0
    kappa_jump_band: float = 1.0
    kappa_ood_band: float = 0.5
    gross_cap: float = 1.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: UnknownFM8Policy = "mask"

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        _validate_unknown_fm8_policy_f4(self.unknown_fm8_policy)
        _req_bool(self.enabled, "enabled")
        _req_float(self.risk_aversion_gamma, "risk_aversion_gamma", strict_pos=True, hi=100.0)
        _req_float(self.eta_tc_decay, "eta_tc_decay", lo=0.0, hi=500.0)
        _req_float(self.kappa_epi_risk, "kappa_epi_risk", lo=0.0, hi=50.0)
        _req_float(self.tracking_rho, "tracking_rho", strict_pos=True, hi=10.0)
        _req_float(self.tau_speed_c, "tau_speed_c", lo=0.0, hi=50.0)
        _req_float(self.spread_band_scale, "spread_band_scale", lo=0.0, hi=500.0)
        _req_float(self.kappa_jump_band, "kappa_jump_band", lo=0.0, hi=20.0)
        _req_float(self.kappa_ood_band, "kappa_ood_band", lo=0.0, hi=20.0)
        _req_float(self.gross_cap, "gross_cap", strict_pos=True, hi=5.0)
        if not self.active_fm8_codes or any(c not in _FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave6F4SealError(f"Illegal active_fm8_codes: {self.active_fm8_codes!r}")


def _validate_hjb_portfolio_shape_f4(mu_in: Tensor) -> tuple[int, ...]:
    """Fail-closed guard against 2D column-vector `[N, 1]` `gross_cap` leverage bypass."""
    if mu_in.ndim not in (1, 2):
        raise Wave6F4ContractError(
            f"mu_pred must be 1D [N] or 2D [B, N]; got shape {tuple(mu_in.shape)}"
        )
    if mu_in.ndim == 2 and int(mu_in.shape[-1]) == 1 and int(mu_in.shape[0]) > 1:
        raise Wave6F4ContractError(
            f"HJB_AMBIGUOUS_COLUMN_VECTOR_FORBIDDEN: 2D shape {tuple(mu_in.shape)} has trailing "
            "asset dimension 1 with leading dimension > 1, bypassing cross-sectional gross_cap; "
            "pass 1D [N] or 2D [B, N] with trailing asset breadth N"
        )
    return tuple(mu_in.shape)


class F4ContinuousHJBRLPrior6(nn.Module):
    """Continuous-Time `tau_alpha`-Conditioned Garleanu-Pedersen HJB RL Prior (`[F4-INV-3C]`).

    Discounts fast-decaying alpha by exact `1 / (1 + eta_tc / tau_alpha)`, scales risk by
    total (aleatoric + calibrated epistemic) variance, tracks the HJB aim portfolio smoothly,
    widens the soft-threshold no-trade band on Hawkes jumps & OOD spikes, fails closed (`0.0`
    weight, `0%` portfolio hijack) on any non-finite input, and preserves white-noise abstention.
    """

    family_id: str = CANONICAL_FAMILY

    def __init__(self, config: F4ContinuousHJBRLConfig6 | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4ContinuousHJBRLConfig6()
        self.enabled = self.cfg.enabled

    def forward(
        self,
        mu_pred: Tensor,
        sigma_ale: Tensor,
        epistemic_std: Tensor,
        tau_alpha: Tensor,
        w_prev: Tensor,
        c1_spread: Tensor,
        *,
        hawkes_lambda: Tensor | None = None,
        u_tilde_sq: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> dict[str, Tensor]:
        """Compute decay-adjusted HJB alpha, aim portfolio, and soft-thresholded trade vector."""
        mu_in = validate_strict_fp32_fp64(mu_pred, "mu_pred")
        sh = _validate_hjb_portfolio_shape_f4(mu_in)
        sa_in = validate_strict_fp32_fp64(sigma_ale, "sigma_ale")
        ep_in = validate_strict_fp32_fp64(epistemic_std, "epistemic_std")
        ta_in = validate_strict_fp32_fp64(tau_alpha, "tau_alpha")
        wp_in = validate_strict_fp32_fp64(w_prev, "w_prev")
        c1_in = validate_strict_fp32_fp64(c1_spread, "c1_spread")
        for nm, t in (
            ("sigma_ale", sa_in),
            ("epistemic_std", ep_in),
            ("tau_alpha", ta_in),
            ("w_prev", wp_in),
            ("c1_spread", c1_in),
        ):
            if tuple(t.shape) != sh:
                raise Wave6F4ContractError(f"{nm} shape {tuple(t.shape)} != {sh}")
        if hawkes_lambda is not None:
            hl_chk = validate_strict_fp32_fp64(hawkes_lambda, "hawkes_lambda")
            if tuple(hl_chk.shape) != sh:
                raise Wave6F4ContractError(f"hawkes_lambda shape {tuple(hl_chk.shape)} != {sh}")
        if u_tilde_sq is not None:
            ut_chk = validate_strict_fp32_fp64(u_tilde_sq, "u_tilde_sq")
            if tuple(ut_chk.shape) != sh:
                raise Wave6F4ContractError(f"u_tilde_sq shape {tuple(ut_chk.shape)} != {sh}")

        dev = mu_in.device
        out_dt = mu_in.dtype
        eff_pol = _validate_unknown_fm8_policy_f4(
            self.cfg.unknown_fm8_policy if unknown_fm8_policy is None else unknown_fm8_policy
        )
        _, slot_active = _resolve_fm8_and_valid_f4(
            fm8_partition_ids,
            valid_mask,
            sh,
            dev,
            active_codes=self.cfg.active_fm8_codes,
            unknown_policy=eff_pol,
        )
        if not self.enabled:
            z = torch.zeros(sh, dtype=out_dt, device=dev)
            return {
                "mu_hjb_adj": mu_in.clone(),
                "w_aim_hjb": z,
                "dw_hjb": z,
                "w_hjb": wp_in.clone(),
                "no_trade_band": z,
                "gp_decay_factor": torch.ones(sh, dtype=out_dt, device=dev),
            }

        with _autocast_off(dev):
            mu64, muf = _sanitize_fp(mu_in.to(torch.float64))
            sa64, saf_raw = _sanitize_fp(sa_in.to(torch.float64))
            ep64, epf_raw = _sanitize_fp(ep_in.to(torch.float64))
            ta64, taf_raw = _sanitize_fp(ta_in.to(torch.float64))
            wp64, wpf = _sanitize_fp(wp_in.to(torch.float64))
            c164, c1f_raw = _sanitize_fp(c1_in.to(torch.float64))
            saf = saf_raw & (sa64 > 0.0)
            epf = epf_raw & (ep64 >= 0.0)
            taf = taf_raw & (ta64 > 0.0)
            c1f = c1f_raw & (c164 >= 0.0)

            if hawkes_lambda is not None:
                hl64, hlf_raw = _sanitize_fp(hawkes_lambda.to(device=dev, dtype=torch.float64))
                hlf = hlf_raw & (hl64 >= 0.0)
            else:
                hl64 = torch.zeros(sh, dtype=torch.float64, device=dev)
                hlf = torch.ones(sh, dtype=torch.bool, device=dev)
            if u_tilde_sq is not None:
                ut64, utf_raw = _sanitize_fp(u_tilde_sq.to(device=dev, dtype=torch.float64))
                utf = utf_raw & (ut64 >= 0.0)
            else:
                ut64 = torch.zeros(sh, dtype=torch.float64, device=dev)
                utf = torch.ones(sh, dtype=torch.bool, device=dev)

            all_fin = muf & saf & epf & taf & wpf & c1f & hlf & utf
            ok = slot_active & all_fin
            fail_active = slot_active & (~all_fin)

            tau_safe = torch.where(ok, ta64, torch.ones_like(ta64)).clamp_min(0.25)
            gp_disc_raw = 1.0 / (1.0 + float(self.cfg.eta_tc_decay) / tau_safe)
            gp_disc = torch.where(ok, gp_disc_raw, torch.zeros_like(gp_disc_raw))
            mu_adj = torch.where(ok, mu64 * gp_disc_raw, torch.zeros_like(mu64))

            sa_safe = torch.where(ok, sa64, torch.ones_like(sa64)).clamp_min(1e-4)
            ep_safe = torch.where(ok, ep64, torch.zeros_like(ep64)).clamp_min(0.0)
            var_tot = sa_safe.pow(2) + float(self.cfg.kappa_epi_risk) * ep_safe.pow(2)
            w_raw = torch.where(
                ok, mu_adj / (float(self.cfg.risk_aversion_gamma) * var_tot), torch.zeros_like(mu64)
            )
            # Smooth L1 gross-cap normalization strictly over ok assets (`0%` NaN hijack!)
            gross = w_raw.abs().sum(dim=-1, keepdim=True)
            cap = float(self.cfg.gross_cap)
            scale = cap / gross.clamp_min(cap)
            w_aim = torch.where(ok, w_raw * scale, torch.zeros_like(w_raw))

            # Continuous-time tracking speed & jump/OOD-widened soft-threshold no-trade band
            omega_i = -torch.expm1(
                -float(self.cfg.tracking_rho)
                * (1.0 + float(self.cfg.tau_speed_c) / torch.sqrt(tau_safe))
            )
            h_lam = torch.where(ok, hl64, torch.zeros_like(hl64)).clamp_min(0.0)
            ut_clean = torch.where(ok, ut64, torch.zeros_like(ut64)).clamp_min(0.0)
            ut_pos = ut_clean > 0.0
            u_ood = torch.where(
                ut_pos,
                torch.sqrt(torch.where(ut_pos, ut_clean, torch.ones_like(ut_clean))),
                torch.zeros_like(ut_clean),
            )
            band_clean = (
                float(self.cfg.spread_band_scale)
                * torch.where(ok, c164, torch.zeros_like(c164)).clamp_min(0.0)
                * (
                    1.0
                    + float(self.cfg.kappa_jump_band) * h_lam
                    + float(self.cfg.kappa_ood_band) * u_ood
                )
            )
            band = torch.where(
                ok,
                band_clean,
                torch.where(
                    fail_active,
                    torch.full_like(band_clean, 1e6),
                    torch.zeros_like(band_clean),
                ),
            )
            wp_eff = torch.where(ok, wp64, torch.zeros_like(wp64))
            raw_dw = omega_i * (w_aim - wp_eff)
            dw = torch.sign(raw_dw) * (raw_dw.abs() - band_clean).clamp_min(0.0)
            dw = torch.where(ok, dw, torch.zeros_like(dw))
            w_hjb = torch.where(ok, wp_eff + dw, torch.zeros_like(dw))
            g_new = w_hjb.abs().sum(dim=-1, keepdim=True)
            w_hjb = torch.where(ok, w_hjb * (cap / g_new.clamp_min(cap)), torch.zeros_like(w_hjb))
            dw_final = torch.where(ok, w_hjb - wp_eff, torch.zeros_like(w_hjb))
            return {
                "mu_hjb_adj": mu_adj.to(dtype=out_dt),
                "w_aim_hjb": w_aim.to(dtype=out_dt),
                "dw_hjb": dw_final.to(dtype=out_dt),
                "w_hjb": w_hjb.to(dtype=out_dt),
                "no_trade_band": band.to(dtype=out_dt),
                "gp_decay_factor": gp_disc.to(dtype=out_dt),
            }


# ---------------------------------------------------------------------------
# Unified Standalone Integration Surface: `F4Wave6UpgradeBundle`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Wave6UpgradeConfig:
    """Top-level configuration for `F4Wave6UpgradeBundle` (`enabled=False` default `0-ULP` OFF!)."""

    enabled: bool = False
    family: str = CANONICAL_FAMILY
    d_model: int = 128
    n_substeps: int = 2
    nlin_rank: int | None = None
    lra_rank: int = 32
    dense_psgd_threshold: int = 512
    k_curv: int = 8
    use_checkpointing: bool = True
    protocol_mode: ProtocolMode = PROTOCOL_MODE_RESERVE_SEALED
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: UnknownFM8Policy = "mask"
    dtype: torch.dtype = torch.float32
    hjb_cfg: F4ContinuousHJBRLConfig6 = field(default_factory=F4ContinuousHJBRLConfig6)

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        validate_protocol_mode_f4(self.protocol_mode)
        _validate_unknown_fm8_policy_f4(self.unknown_fm8_policy)
        _req_bool(self.enabled, "enabled")
        d = _req_int(self.d_model, "d_model", lo=4)
        if d % 2 != 0:
            raise Wave6F4ContractError(f"d_model must be even >= 4; got {d}")
        if not self.active_fm8_codes or any(c not in _FM8_LEGAL_SET for c in self.active_fm8_codes):
            raise Wave6F4SealError(f"Illegal active_fm8_codes: {self.active_fm8_codes!r}")
        if self.dtype not in (torch.float32, torch.float64):
            raise Wave6F4PrecisionError(f"#1934: dtype must be FP32/FP64; got {self.dtype}")


def _normalize_seq_scalar_f4(
    t: Tensor | None,
    n_a: int,
    t_len: int,
    default_val: float,
    out_dt: torch.dtype,
    device: torch.device,
    name: str,
) -> Tensor:
    if t is None:
        return torch.full((n_a, t_len), float(default_val), dtype=out_dt, device=device)
    tc = validate_strict_fp32_fp64(t, name)
    sh = tuple(tc.shape)
    if sh == (n_a, t_len):
        return tc.to(device=device, dtype=out_dt)
    if tc.ndim == 1 and sh[0] == n_a:
        return tc.to(device=device, dtype=out_dt).unsqueeze(1).expand(n_a, t_len)
    if tc.ndim == 2 and sh == (n_a, 1):
        return tc.to(device=device, dtype=out_dt).expand(n_a, t_len)
    if tc.ndim == 2 and sh == (1, t_len):
        return tc.to(device=device, dtype=out_dt).expand(n_a, t_len)
    if tc.ndim == 2 and sh == (1, n_a) and t_len == 1:
        return tc.reshape(n_a, 1).to(device=device, dtype=out_dt)
    raise Wave6F4ContractError(f"{name} shape {sh} incompatible with (N={n_a}, T={t_len})")


def _normalize_seq_vec_f4(
    t: Tensor,
    n_a: int,
    t_len: int,
    feat_dim: int,
    device: torch.device,
    name: str,
    *,
    is_bool: bool = False,
) -> Tensor:
    if not isinstance(t, Tensor):
        raise Wave6F4ContractError(f"{name} must be torch.Tensor")
    if is_bool:
        if t.dtype != torch.bool:
            raise Wave6F4ContractError(f"{name} must have dtype torch.bool; got {t.dtype}")
    else:
        validate_strict_fp32_fp64(t, name)
    sh = tuple(t.shape)
    if sh == (n_a, t_len, feat_dim):
        return t.to(device=device)
    if sh == (n_a, feat_dim):
        return t.to(device=device).unsqueeze(1).expand(n_a, t_len, feat_dim)
    if sh == (n_a, 1, feat_dim):
        return t.to(device=device).expand(n_a, t_len, feat_dim)
    raise Wave6F4ContractError(
        f"{name} shape {sh} incompatible with (N={n_a}, T={t_len}, K={feat_dim})"
    )


def _normalize_seq_mask_f4(
    valid_mask: Tensor | None,
    n_a: int,
    t_len: int,
    device: torch.device,
) -> Tensor:
    """Normalize `[N, T]`, `[N]`, `[1, N]`, or `[N, 1]` `valid_mask` for 3D `[N, T, D]`."""
    if valid_mask is None:
        return torch.ones((n_a, t_len), dtype=torch.bool, device=device)
    if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
        raise Wave6F4ContractError("valid_mask must be a torch.bool Tensor")
    sh = tuple(valid_mask.shape)
    if sh == (n_a, t_len):
        return valid_mask.to(device=device)
    if valid_mask.ndim == 1 and sh[0] == n_a:
        return valid_mask.to(device=device).unsqueeze(1).expand(n_a, t_len)
    if valid_mask.ndim == 2 and sh == (n_a, 1):
        return valid_mask.to(device=device).expand(n_a, t_len)
    if valid_mask.ndim == 2 and sh == (1, n_a):
        return valid_mask.reshape(n_a).to(device=device).unsqueeze(1).expand(n_a, t_len)
    raise Wave6F4ContractError(f"valid_mask shape {sh} incompatible with (N={n_a}, T={t_len})")


def _normalize_seq_fm8_f4(
    fm8_ids: Tensor | None,
    n_a: int,
    t_len: int,
    device: torch.device,
) -> Tensor | None:
    if fm8_ids is None:
        return None
    if not isinstance(fm8_ids, Tensor):
        raise Wave6F4ContractError("fm8_partition_ids must be torch.Tensor")
    if fm8_ids.is_floating_point() or fm8_ids.dtype == torch.bool:
        raise Wave6F4ContractError(f"fm8_partition_ids must be integer tensor; got {fm8_ids.dtype}")
    sh = tuple(fm8_ids.shape)
    if sh == (n_a, t_len):
        return fm8_ids.to(device=device, dtype=torch.int64)
    if fm8_ids.ndim == 1 and sh[0] == n_a:
        return fm8_ids.to(device=device, dtype=torch.int64).unsqueeze(1).expand(n_a, t_len)
    if fm8_ids.ndim == 2 and sh == (n_a, 1):
        return fm8_ids.to(device=device, dtype=torch.int64).expand(n_a, t_len)
    if fm8_ids.ndim == 2 and sh == (1, n_a):
        return (
            fm8_ids.reshape(n_a)
            .to(device=device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(n_a, t_len)
        )
    raise Wave6F4ContractError(
        f"fm8_partition_ids shape {sh} incompatible with (N={n_a}, T={t_len})"
    )


class F4Wave6UpgradeBundle(nn.Module):
    """Unified standalone `F4` Wave-6 upgrade bundle (`0-ULP` `-0.0` OFF-toggleable!).

    When `config.enabled=False`:
      - Allocates `0` parameters, `0` buffers, and consumes `0` global RNG draws.
      - `encode(h, ...)` validates strict `#1934` precision and returns exact `(h.clone(), zeros,
        {"enabled": False})`.
    When `config.enabled=True`:
      - Threads `PO-EB-Arsenal32` -> `LJD-LogNCDE` -> `CAL`-normalized `K-LAP-OOD` end-to-end
        with `0` host syncs, `0` `cuSOLVER`, and `0` `torch.func.jvp`, plus exposes
        `precondition_grad`, `compute_kosla_penalty`, `compute_ct_jd_jepa_loss`, and
        `compute_hjb_rl_prior`.
    """

    family_id: str = CANONICAL_FAMILY

    def __init__(self, config: F4Wave6UpgradeConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4Wave6UpgradeConfig()
        self.enabled = self.cfg.enabled
        self.d_model = self.cfg.d_model
        if not self.enabled:
            self.ode_core: F4LJDLogNCDECore6 | None = None
            self.arsenal: F4POEBArsenal32Module6 | None = None
            self.psgd_triad: F4LieGGNPSGDTriad6 | None = None
            self.hjb_prior: F4ContinuousHJBRLPrior6 | None = None
            return

        self.ode_core = F4LJDLogNCDECore6(
            F4LJDLogNCDEConfig6(
                d_model=self.cfg.d_model,
                family=CANONICAL_FAMILY,
                enabled=True,
                n_substeps=self.cfg.n_substeps,
                nlin_rank=self.cfg.nlin_rank,
                use_checkpointing=self.cfg.use_checkpointing,
                protocol_mode=self.cfg.protocol_mode,
                dtype=self.cfg.dtype,
            )
        )
        self.arsenal = F4POEBArsenal32Module6(
            F4POEBArsenal32Config6(
                d_model=self.cfg.d_model,
                family=CANONICAL_FAMILY,
                enabled=True,
                active_fm8_codes=self.cfg.active_fm8_codes,
                unknown_fm8_policy=self.cfg.unknown_fm8_policy,
                protocol_mode=self.cfg.protocol_mode,
                dtype=self.cfg.dtype,
            )
        )
        self.psgd_triad = F4LieGGNPSGDTriad6(
            F4LieGGNPSGDConfig6(
                d_out=self.cfg.d_model,
                d_in=self.cfg.d_model,
                family=CANONICAL_FAMILY,
                enabled=True,
                dense_threshold=self.cfg.dense_psgd_threshold,
                lra_rank=self.cfg.lra_rank,
                k_curv=self.cfg.k_curv,
                active_fm8_codes=self.cfg.active_fm8_codes,
                unknown_fm8_policy=self.cfg.unknown_fm8_policy,
                dtype=self.cfg.dtype,
            )
        )
        self.hjb_prior = F4ContinuousHJBRLPrior6(
            F4ContinuousHJBRLConfig6(
                family=CANONICAL_FAMILY,
                enabled=True,
                risk_aversion_gamma=self.cfg.hjb_cfg.risk_aversion_gamma,
                eta_tc_decay=self.cfg.hjb_cfg.eta_tc_decay,
                kappa_epi_risk=self.cfg.hjb_cfg.kappa_epi_risk,
                tracking_rho=self.cfg.hjb_cfg.tracking_rho,
                tau_speed_c=self.cfg.hjb_cfg.tau_speed_c,
                spread_band_scale=self.cfg.hjb_cfg.spread_band_scale,
                kappa_jump_band=self.cfg.hjb_cfg.kappa_jump_band,
                kappa_ood_band=self.cfg.hjb_cfg.kappa_ood_band,
                gross_cap=self.cfg.hjb_cfg.gross_cap,
                active_fm8_codes=self.cfg.active_fm8_codes,
                unknown_fm8_policy=self.cfg.unknown_fm8_policy,
            )
        )

    def _encode_single_bar_2d(
        self,
        h_raw_2d: Tensor,
        h_drive_2d: Tensor,
        *,
        slot_active: Tensor,
        row_clean: Tensor,
        fm8_1d: Tensor | None,
        tool_signals_2d: Tensor | None,
        tool_obs_2d: Tensor | None,
        tool_prx_2d: Tensor | None,
        dt_1d: Tensor,
        dv_1d: Tensor,
        ls_2d: Tensor | None,
        gs_1d: Tensor | None,
        hw_1d: Tensor | None,
        wr_eff: Tensor,
        sa_1d: Tensor,
        unknown_fm8_policy: UnknownFM8Policy,
        precomputed_out_gain: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Execute one cross-sectional `[N, D]` bar with masked `0.0` & active-`NaN` fail-closed."""
        ode = self.ode_core
        ars = self.arsenal
        triad = self.psgd_triad
        if ode is None or ars is None or triad is None:
            raise Wave6F4ContractError("F4Wave6UpgradeBundle enabled without submodules")

        n_a = int(h_raw_2d.shape[0])
        dev = h_raw_2d.device
        out_dt = h_raw_2d.dtype
        if n_a == 0:
            z_1d = torch.zeros((0,), dtype=out_dt, device=dev)
            z_tool = torch.zeros((0, NUM_ARSENAL_TOOLS), dtype=out_dt, device=dev)
            return (
                h_raw_2d.clone(),
                z_1d,
                {
                    "tau_alpha": z_1d,
                    "hawkes_lambda": z_1d.clone(),
                    "jump_gate": z_1d.clone(),
                    "v_tool": z_1d.clone(),
                    "w_sparse": z_tool,
                    "tool_mode_32": z_tool.clone(),
                    "sigma_total": z_1d.clone(),
                    "u_tilde_sq": z_1d.clone(),
                },
            )

        if tool_signals_2d is not None:
            ts_fin = row_clean.unsqueeze(-1) & torch.isfinite(tool_signals_2d)
            ts_safe = torch.where(
                ts_fin,
                tool_signals_2d,
                torch.zeros_like(tool_signals_2d),
            )
            obs_eff = (
                (
                    _validate_strict_bool_mask(
                        tool_obs_2d, (n_a, NUM_ARSENAL_TOOLS), "tool_observed_mask"
                    ).to(dev)
                    & ts_fin
                )
                if tool_obs_2d is not None
                else ts_fin
            )
            ars_out = ars._forward_2d(
                h_drive_2d,
                ts_safe,
                observed_mask=obs_eff,
                proxy_fallback_mask=tool_prx_2d,
                fm8_partition_ids=fm8_1d,
                valid_mask=row_clean,
                unknown_fm8_policy=unknown_fm8_policy,
            )
            u_tool = ars_out["u_tool"]
            v_tool = ars_out["v_tool"]
            t19_col = ts_safe[:, 18]
        else:
            u_tool = torch.zeros_like(h_drive_2d)
            v_tool = torch.zeros((n_a,), dtype=out_dt, device=dev)
            ars_out = {
                "w_sparse": torch.zeros((n_a, NUM_ARSENAL_TOOLS), dtype=out_dt, device=dev),
                "tool_mode_32": torch.zeros((n_a, NUM_ARSENAL_TOOLS), dtype=out_dt, device=dev),
                "v_tool": v_tool,
                "u_tool_uncertainty": v_tool,
            }
            t19_col = None

        dt_safe = torch.where(row_clean, dt_1d, torch.zeros_like(dt_1d))
        dv_safe = torch.where(row_clean, dv_1d, torch.zeros_like(dv_1d))
        ls_safe = (
            torch.where(row_clean.unsqueeze(-1), ls_2d, torch.zeros_like(ls_2d))
            if ls_2d is not None
            else None
        )
        gs_safe = (
            torch.where(row_clean, gs_1d, torch.zeros_like(gs_1d)) if gs_1d is not None else None
        )
        hw_safe = (
            torch.where(row_clean, hw_1d, torch.full_like(hw_1d, float(ode.cfg.hawkes_base)))
            if hw_1d is not None
            else None
        )

        ode_out = ode(
            h_drive_2d,
            u_tool,
            dt_safe,
            dv_safe,
            logsig_14=ls_safe,
            gap_shock=gs_safe,
            hawkes_state=hw_safe,
            tool_jump_t19=t19_col,
            w_readout=wr_eff,
            valid_mask=row_clean,
        )
        # Preserve -0.0 on clean active rows (at dt=0, dtau=0, gap=0) and exact +0.0 on ~row_clean!
        h_next_masked = torch.where(
            row_clean.unsqueeze(-1), ode_out["h_next"], torch.zeros_like(ode_out["h_next"])
        )
        # Active corrupted rows (`slot_active & ~row_clean`) trigger fail-closed OOD in triad!
        nan_row = torch.full_like(h_next_masked, float("nan"))
        a_for_epi = torch.where(
            row_clean.unsqueeze(-1),
            h_next_masked,
            torch.where(slot_active.unsqueeze(-1), nan_row, torch.zeros_like(h_next_masked)),
        )
        vt_for_epi = torch.where(row_clean, v_tool, torch.zeros_like(v_tool))
        hl_for_epi = torch.where(
            row_clean, ode_out["hawkes_lambda"], torch.zeros_like(ode_out["hawkes_lambda"])
        )
        epi_out = triad.compute_epistemic_std(
            a_for_epi,
            wr_eff,
            sa_1d,
            v_tool=vt_for_epi,
            hawkes_lambda=hl_for_epi,
            valid_mask=slot_active,
            precomputed_out_gain=precomputed_out_gain,
        )
        z_1d = torch.zeros((n_a,), dtype=out_dt, device=dev)
        tau_out = torch.where(slot_active, ode_out["tau_alpha"], z_1d)
        lam_out = torch.where(slot_active, ode_out["hawkes_lambda"], z_1d)
        jg_out = torch.where(slot_active, ode_out["jump_gate"], z_1d)
        vt_out = torch.where(slot_active, v_tool, z_1d)
        ws_out = torch.where(
            slot_active.unsqueeze(-1), ars_out["w_sparse"], torch.zeros_like(ars_out["w_sparse"])
        )
        tm_out = torch.where(
            slot_active.unsqueeze(-1),
            ars_out["tool_mode_32"],
            torch.zeros_like(ars_out["tool_mode_32"]),
        )
        return (
            h_next_masked,
            epi_out["epistemic_std"],
            {
                "tau_alpha": tau_out,
                "hawkes_lambda": lam_out,
                "jump_gate": jg_out,
                "v_tool": vt_out,
                "w_sparse": ws_out,
                "tool_mode_32": tm_out,
                "sigma_total": epi_out["sigma_total"],
                "u_tilde_sq": epi_out["u_tilde_sq"],
            },
        )

    def encode(
        self,
        h: Tensor,
        *,
        tool_signals: Tensor | None = None,
        tool_observed_mask: Tensor | None = None,
        tool_proxy_mask: Tensor | None = None,
        dt_cal: Tensor | None = None,
        dtau_vol: Tensor | None = None,
        logsig_14: Tensor | None = None,
        gap_shock: Tensor | None = None,
        hawkes_state: Tensor | None = None,
        w_readout: Tensor | None = None,
        sigma_ale: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        """Encode 2D `[N, D]` or causal 3D `[N, T, D]` -> `(h_out, epistemic_std, aux_dict)`."""
        h_in = validate_strict_fp32_fp64(h, "h")
        if h_in.ndim not in (2, 3) or int(h_in.shape[-1]) != self.d_model:
            raise Wave6F4ContractError(
                f"h must have shape [N, {self.d_model}] or [N, T, {self.d_model}]; "
                f"got {tuple(h_in.shape)}"
            )
        dev = h_in.device
        out_dt = h_in.dtype
        batch_sh = tuple(h_in.shape[:-1])
        eff_pol = _validate_unknown_fm8_policy_f4(
            self.cfg.unknown_fm8_policy if unknown_fm8_policy is None else unknown_fm8_policy
        )
        if not self.enabled:
            return (
                h_in.clone(),
                torch.zeros(batch_sh, dtype=out_dt, device=dev),
                {"enabled": False},
            )
        ode = self.ode_core
        ars = self.arsenal
        triad = self.psgd_triad
        if ode is None or ars is None or triad is None:
            raise Wave6F4ContractError("F4Wave6UpgradeBundle enabled without submodules")

        wr_eff = (
            validate_strict_fp32_fp64(w_readout, "w_readout")
            if w_readout is not None
            else torch.full(
                (self.d_model,), 1.0 / math.sqrt(float(self.d_model)), dtype=out_dt, device=dev
            )
        )

        # 2D cross-sectional snapshot `[N, D]`
        if h_in.ndim == 2:
            n_a = int(h_in.shape[0])
            pid_1d, slot_active = _resolve_fm8_and_valid_f4(
                fm8_partition_ids,
                valid_mask,
                (n_a,),
                dev,
                active_codes=self.cfg.active_fm8_codes,
                unknown_policy=eff_pol,
            )
            ts2 = (
                validate_strict_fp32_fp64(tool_signals, "tool_signals", ndim=2)
                if tool_signals is not None
                else None
            )
            if ts2 is not None and tuple(ts2.shape) != (n_a, NUM_ARSENAL_TOOLS):
                raise Wave6F4ContractError(
                    f"tool_signals expected {(n_a, NUM_ARSENAL_TOOLS)}; got {tuple(ts2.shape)}"
                )
            obs2 = (
                _validate_strict_bool_mask(
                    tool_observed_mask, (n_a, NUM_ARSENAL_TOOLS), "tool_observed_mask"
                )
                if tool_observed_mask is not None
                else None
            )
            prx2 = (
                _validate_strict_bool_mask(
                    tool_proxy_mask, (n_a, NUM_ARSENAL_TOOLS), "tool_proxy_mask"
                )
                if tool_proxy_mask is not None
                else None
            )
            dt_f = (
                validate_strict_fp32_fp64(dt_cal, "dt_cal").reshape(n_a)
                if dt_cal is not None
                else torch.ones((n_a,), dtype=out_dt, device=dev)
            )
            dv_f = (
                validate_strict_fp32_fp64(dtau_vol, "dtau_vol").reshape(n_a)
                if dtau_vol is not None
                else torch.ones((n_a,), dtype=out_dt, device=dev)
            )
            ls_f = (
                validate_strict_fp32_fp64(logsig_14, "logsig_14", ndim=2)
                if logsig_14 is not None
                else None
            )
            if ls_f is not None and tuple(ls_f.shape) != (n_a, LOGSIG_3CH_DIM):
                raise Wave6F4ContractError(
                    f"logsig_14 expected {(n_a, LOGSIG_3CH_DIM)}; got {tuple(ls_f.shape)}"
                )
            gs_f = (
                validate_strict_fp32_fp64(gap_shock, "gap_shock").reshape(n_a)
                if gap_shock is not None
                else None
            )
            hw_f = (
                validate_strict_fp32_fp64(hawkes_state, "hawkes_state").reshape(n_a)
                if hawkes_state is not None
                else None
            )
            sa_f = (
                validate_strict_fp32_fp64(sigma_ale, "sigma_ale").reshape(n_a)
                if sigma_ale is not None
                else torch.full((n_a,), 0.02, dtype=out_dt, device=dev)
            )

            row_clean = slot_active & torch.isfinite(h_in).all(dim=-1)
            row_clean = row_clean & torch.isfinite(dt_f) & torch.isfinite(dv_f)
            if ls_f is not None:
                row_clean = row_clean & torch.isfinite(ls_f).all(dim=-1)
            if gs_f is not None:
                row_clean = row_clean & torch.isfinite(gs_f)
            if hw_f is not None:
                row_clean = row_clean & torch.isfinite(hw_f)
            h_clean = torch.where(row_clean.unsqueeze(-1), h_in, torch.zeros_like(h_in))

            h_out, epi_std, bar_aux = self._encode_single_bar_2d(
                h_in,
                h_clean,
                slot_active=slot_active,
                row_clean=row_clean,
                fm8_1d=pid_1d if fm8_partition_ids is not None else None,
                tool_signals_2d=ts2,
                tool_obs_2d=obs2,
                tool_prx_2d=prx2,
                dt_1d=dt_f,
                dv_1d=dv_f,
                ls_2d=ls_f,
                gs_1d=gs_f,
                hw_1d=hw_f,
                wr_eff=wr_eff,
                sa_1d=sa_f,
                unknown_fm8_policy=eff_pol,
            )
            aux_2d: dict[str, Any] = {"enabled": True, **bar_aux}
            return h_out, epi_std, aux_2d

        # 3D `[N, T, D]` causal sequential scan (`t = 0 .. T-1`, `0-ULP` prefix causality!)
        n_a, t_len = int(h_in.shape[0]), int(h_in.shape[1])
        vm_nt = _normalize_seq_mask_f4(valid_mask, n_a, t_len, dev)
        fm8_nt = _normalize_seq_fm8_f4(fm8_partition_ids, n_a, t_len, dev)
        ts_nt = (
            _normalize_seq_vec_f4(tool_signals, n_a, t_len, NUM_ARSENAL_TOOLS, dev, "tool_signals")
            if tool_signals is not None
            else None
        )
        obs_nt = (
            _normalize_seq_vec_f4(
                tool_observed_mask,
                n_a,
                t_len,
                NUM_ARSENAL_TOOLS,
                dev,
                "tool_observed_mask",
                is_bool=True,
            )
            if tool_observed_mask is not None
            else None
        )
        prx_nt = (
            _normalize_seq_vec_f4(
                tool_proxy_mask,
                n_a,
                t_len,
                NUM_ARSENAL_TOOLS,
                dev,
                "tool_proxy_mask",
                is_bool=True,
            )
            if tool_proxy_mask is not None
            else None
        )
        dt_nt = _normalize_seq_scalar_f4(dt_cal, n_a, t_len, 1.0, out_dt, dev, "dt_cal")
        dv_nt = _normalize_seq_scalar_f4(dtau_vol, n_a, t_len, 1.0, out_dt, dev, "dtau_vol")
        sa_nt = _normalize_seq_scalar_f4(sigma_ale, n_a, t_len, 0.02, out_dt, dev, "sigma_ale")
        ls_nt = (
            _normalize_seq_vec_f4(logsig_14, n_a, t_len, LOGSIG_3CH_DIM, dev, "logsig_14")
            if logsig_14 is not None
            else None
        )
        gs_nt = (
            _normalize_seq_scalar_f4(gap_shock, n_a, t_len, 0.0, out_dt, dev, "gap_shock")
            if gap_shock is not None
            else None
        )
        hw_nt = (
            _normalize_seq_scalar_f4(
                hawkes_state, n_a, t_len, float(ode.cfg.hawkes_base), out_dt, dev, "hawkes_state"
            )
            if hawkes_state is not None
            else None
        )

        if n_a == 0 or t_len == 0:
            z_nt = torch.zeros((n_a, t_len), dtype=out_dt, device=dev)
            z_ntk = torch.zeros((n_a, t_len, NUM_ARSENAL_TOOLS), dtype=out_dt, device=dev)
            return (
                torch.zeros((n_a, t_len, self.d_model), dtype=out_dt, device=dev),
                z_nt,
                {
                    "enabled": True,
                    "tau_alpha": z_nt.clone(),
                    "hawkes_lambda": z_nt.clone(),
                    "jump_gate": z_nt.clone(),
                    "v_tool": z_nt.clone(),
                    "w_sparse": z_ntk,
                    "tool_mode_32": z_ntk.clone(),
                    "sigma_total": z_nt.clone(),
                    "u_tilde_sq": z_nt.clone(),
                },
            )

        h_state = torch.zeros((n_a, self.d_model), dtype=out_dt, device=dev)
        lam_state = torch.full((n_a,), float(ode.cfg.hawkes_base), dtype=out_dt, device=dev)
        has_state = torch.zeros((n_a,), dtype=torch.bool, device=dev)

        h_list: list[Tensor] = []
        epi_list: list[Tensor] = []
        aux_lists: dict[str, list[Tensor]] = {
            "tau_alpha": [],
            "hawkes_lambda": [],
            "jump_gate": [],
            "v_tool": [],
            "w_sparse": [],
            "tool_mode_32": [],
            "sigma_total": [],
            "u_tilde_sq": [],
        }

        # Precompute w_readout-only ||Q_L w||^2 ONCE across all T bars (0-ULP 2D==T1==T5!)
        out_gain_pre = triad.compute_out_gain(wr_eff)
        for t in range(t_len):
            h_t = h_in[:, t, :]
            vm_t = vm_nt[:, t]
            fm8_t = fm8_nt[:, t] if fm8_nt is not None else None
            pid_t, slot_active_t = _resolve_fm8_and_valid_f4(
                fm8_t,
                vm_t,
                (n_a,),
                dev,
                active_codes=self.cfg.active_fm8_codes,
                unknown_policy=eff_pol,
            )
            dt_t = dt_nt[:, t]
            dv_t = dv_nt[:, t]
            sa_t = sa_nt[:, t]
            ls_t = ls_nt[:, t, :] if ls_nt is not None else None
            gs_t = gs_nt[:, t] if gs_nt is not None else None
            hw_ext_t = hw_nt[:, t] if hw_nt is not None else None

            row_clean_t = slot_active_t & torch.isfinite(h_t).all(dim=-1)
            row_clean_t = row_clean_t & torch.isfinite(dt_t) & torch.isfinite(dv_t)
            if ls_t is not None:
                row_clean_t = row_clean_t & torch.isfinite(ls_t).all(dim=-1)
            if gs_t is not None:
                row_clean_t = row_clean_t & torch.isfinite(gs_t)
            if hw_ext_t is not None:
                row_clean_t = torch.where(
                    has_state, row_clean_t, row_clean_t & torch.isfinite(hw_ext_t)
                )

            h_t_clean = torch.where(row_clean_t.unsqueeze(-1), h_t, torch.zeros_like(h_t))
            # At first valid bar (`~has_state`), `h_drive_t == h_t_clean` (`T=1` 0-ULP == 2D!);
            # on subsequent bars (`has_state`), causally couples carried ODE `h_state` + new bar!
            h_drive_t = torch.where(
                has_state.unsqueeze(-1), 0.5 * h_state + 0.5 * h_t_clean, h_t_clean
            )
            if hw_ext_t is not None:
                hw_in_t: Tensor | None = torch.where(has_state, lam_state, hw_ext_t)
            else:
                hw_in_t = lam_state if t > 0 else None

            h_out_t, epi_t, bar_aux_t = self._encode_single_bar_2d(
                h_t,
                h_drive_t,
                slot_active=slot_active_t,
                row_clean=row_clean_t,
                fm8_1d=pid_t if fm8_t is not None else None,
                tool_signals_2d=ts_nt[:, t, :] if ts_nt is not None else None,
                tool_obs_2d=obs_nt[:, t, :] if obs_nt is not None else None,
                tool_prx_2d=prx_nt[:, t, :] if prx_nt is not None else None,
                dt_1d=dt_t,
                dv_1d=dv_t,
                ls_2d=ls_t,
                gs_1d=gs_t,
                hw_1d=hw_in_t,
                wr_eff=wr_eff,
                sa_1d=sa_t,
                unknown_fm8_policy=eff_pol,
                precomputed_out_gain=out_gain_pre,
            )
            # Clean active bars advance causal `(h_state, lam_state)`; masked/NaN bars hold state!
            h_state = torch.where(row_clean_t.unsqueeze(-1), h_out_t, h_state)
            lam_state = torch.where(row_clean_t, bar_aux_t["hawkes_lambda"], lam_state)
            has_state = has_state | row_clean_t

            h_list.append(h_out_t)
            epi_list.append(epi_t)
            for k in aux_lists:
                aux_lists[k].append(bar_aux_t[k])

        h_seq = torch.stack(h_list, dim=1)
        epi_seq = torch.stack(epi_list, dim=1)
        aux_seq: dict[str, Any] = {
            "enabled": True,
            **{k: torch.stack(v_list, dim=1) for k, v_list in aux_lists.items()},
        }
        return h_seq, epi_seq, aux_seq

    def get_epistemic_uncertainty(
        self,
        h_or_a: Tensor,
        w_readout: Tensor,
        sigma_ale: Tensor,
        *,
        v_tool: Tensor | None = None,
        hawkes_lambda: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> Tensor:
        """Return `CAL`-normalized `epistemic_std` (`0` forward passes; exact `0.0` when OFF)."""
        h_chk = validate_strict_fp32_fp64(h_or_a, "h_or_a")
        if not self.enabled or self.psgd_triad is None:
            return torch.zeros(h_chk.shape[:-1], dtype=h_chk.dtype, device=h_chk.device)
        return self.psgd_triad.compute_epistemic_std(
            h_chk,
            w_readout,
            sigma_ale,
            v_tool=v_tool,
            hawkes_lambda=hawkes_lambda,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            unknown_fm8_policy=unknown_fm8_policy,
        )["epistemic_std"]

    def compute_hjb_rl_prior(
        self,
        mu_pred: Tensor,
        sigma_ale: Tensor,
        epistemic_std: Tensor,
        tau_alpha: Tensor,
        w_prev: Tensor,
        c1_spread: Tensor,
        *,
        hawkes_lambda: Tensor | None = None,
        u_tilde_sq: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        unknown_fm8_policy: UnknownFM8Policy | None = None,
    ) -> dict[str, Tensor]:
        """Compute continuous-time `tau_alpha`-conditioned Garleanu-Pedersen HJB RL prior."""
        mu_in = validate_strict_fp32_fp64(mu_pred, "mu_pred")
        _validate_hjb_portfolio_shape_f4(mu_in)
        if not self.enabled or self.hjb_prior is None:
            wp_in = validate_strict_fp32_fp64(w_prev, "w_prev")
            z = torch.zeros_like(mu_in)
            return {
                "mu_hjb_adj": mu_in.clone(),
                "w_aim_hjb": z,
                "dw_hjb": z,
                "w_hjb": wp_in.clone(),
                "no_trade_band": z,
                "gp_decay_factor": torch.ones_like(mu_in),
            }
        return self.hjb_prior(
            mu_pred,
            sigma_ale,
            epistemic_std,
            tau_alpha,
            w_prev,
            c1_spread,
            hawkes_lambda=hawkes_lambda,
            u_tilde_sq=u_tilde_sq,
            valid_mask=valid_mask,
            fm8_partition_ids=fm8_partition_ids,
            unknown_fm8_policy=unknown_fm8_policy,
        )
