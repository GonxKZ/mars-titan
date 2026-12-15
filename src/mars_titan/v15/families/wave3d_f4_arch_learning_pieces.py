"""Wave 3D Phase-1 Standalone F4 (`MMARRSTitan` Cognitive/Arsenal) Breakthrough Pieces.

Implements the 3-model-locked (`Neon #794` + `Carbon #810/#842` + `Codex Astra #824/#859`)
`BUILD_NOW` architectural and learning primitives for strictly standalone `F4` (Round-2 hardened
against `#914` Neon XHigh & `#930` Carbon High):

1. `F4CleanCausal26ToolArsenalBank`:
   - Cures all 16 active defects from `#794 W3C-F4-GAP-02` (`T27` awake via `[20:26]`, `26` clean
     orthogonal US tools; `T21..T26` fail-closed `ERA_ABSENT` with isolated partial-observed z-score
     stats), strict `0-ULP` causal cut-test, `0-ULP` FM-8 isolation, strict 1-D `torch.bool` masks.
2. `F4Domain8PrecisionConsensus`:
   - Domain-indexed `var_ctx_proj: C -> 8` (`+96` params) restoring calm->crash reallocation > 0.30.
3. `F4FourSuperDomainSwiGLUToolMLP`:
   - 4 super-domains (`rank <= 64`, `+48 KiB` params), `chunk = 256` L2-resident `O(N)` to `15k`,
     DeepSeek-V3 Sigmoid aux-free routing (`2` shared `[T07, T30]` + `6` routed), pure `forward()`
     (buffers mutated ONLY in `post_step_maintenance()`), sparse-era safe (`0.0` grad & `0.0` load
     on `ERA_ABSENT` even when `< k_routed` tools eligible), `O(1)` FM-8 dense gradient bridge,
     double-`where` `NaN`/`Inf`-safe, single dispersion-preserving SmoothSoftCap live bridge.
4. `F4PrunedInnerToolboxGate`:
   - Prunes untrained-legacy-head inner `T3..T8`, routes strictly over `{T0, T1, T2, T9}` with
     `valid_mask` gating (`0-ULP` inactive passthrough, `NaN`-safe `router_z_loss`).
5. `F4ContractiveETD4RKCell`:
   - `ETD4RK(n_substeps=1)` + `_SpectralBoundedLinear` using 5-step FP64 repeated Gram squaring
     (zero nullspace blindspot, mathematically `sigma_ub >= ||W||_2` for EVERY matrix, `0` cuSOLVER)
     + `SmoothSoftCap-GroupSort-2` (`mu_2(J_f) < 0` on `20-sigma` crash shocks), `NaN`-safe
     `sigma_dds`, dispersion-preserving SmoothSoftCap, optional `2x2` Birkhoff `mHC-lite`, and
     optional Triton `K1a`/`K2`/`K3c` dispatch.

Hard invariants:
- Strictly standalone `F4` (`#419` zero cross-family mixing; `validate_f4_standalone_family`).
- Strict IEEE-754 FP32/FP64 only (`#1934` — rejects FP16/BF16/FP8 fail-closed, even when OFF).
- `enabled=False`: `0` allocated parameters, `0` buffers, `0` global RNG drift, `0-ULP` OFF.
- Zero bare `assert`s; zero hot syncs/cuSOLVER; `CUDAGraph`-capturable.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Canonical Constants & Strict IEEE-754 / FM-8 / #419 Utilities
# ---------------------------------------------------------------------------

CANONICAL_FAMILY: str = "F4"
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)

NUM_ARSENAL_TOOLS: int = 32
NUM_ARSENAL_DOMAINS: int = 8
NUM_SUPER_DOMAINS: int = 4
SHARED_TOOL_INDICES: tuple[int, int] = (6, 29)  # T07 (idx 6) + T30 (idx 29)
US_MODE_A_ERA_ABSENT_SLICE: slice = slice(20, 26)  # T21..T26 (6 tools; T27 idx 26 ALIVE!)
US_MODE_A_ACTIVE_COUNT: int = 26

CLEAN_INNER_TOOL_INDICES: tuple[int, ...] = (0, 1, 2, 9)  # T0, T1, T2, T9
PRUNED_INNER_TOOL_INDICES: tuple[int, ...] = (3, 4, 5, 6, 7, 8)  # T3..T8 (legacy head noise)

TOOL_TO_SUPER_DOMAIN: tuple[int, ...] = (
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    2,
    2,
    2,
    2,
    3,
    3,
    3,
    3,
    1,
    1,
    1,
    1,
    3,
    3,
    3,
    3,
    2,
    2,
    2,
    2,
)

_ACTIVE_US_DOMAIN_TOOL_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
    (16, 17, 18, 19),
    (26, 27, 28, 29, 30),
)
_T32_DOMAIN_TOOL_GROUPS: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
    (16, 17, 18, 19),
    (20, 21, 22, 23),
    (24, 25),
    (26, 27, 28, 29, 30),
)

_SQRT2: float = math.sqrt(2.0)
_SQRT3: float = math.sqrt(3.0)
_SQRT5: float = math.sqrt(5.0)
_SQRT15: float = math.sqrt(15.0)
_SQRT19: float = math.sqrt(19.0)
_SQRT20: float = math.sqrt(20.0)
_SQRT_4LN2: float = math.sqrt(4.0 * math.log(2.0))
_HALF_PI: float = 0.5 * math.pi


def _load_optional_triton_kernels() -> Any | None:
    """Lazily import optional Wave 3C strict-IEEE Triton kernels if installed in `sys.path`."""
    try:
        from mars_titan.v15.kernels import triton_v15_wave3c_fp32 as triton_k

        return triton_k
    except Exception:
        return None


def validate_f4_standalone_family(family: str) -> str:
    """Enforce `#419` standalone `F4` isolation (zero cross-family mixing)."""
    fam = str(family).strip().upper()
    if fam != CANONICAL_FAMILY:
        raise ValueError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): Wave 3D F4 module requires family='F4'; "
            f"got {family!r}"
        )
    return fam


def validate_strict_fp32_fp64(t: Tensor, name: str) -> None:
    """Fail-closed strict IEEE-754 FP32/FP64 validator (`#1934`, zero BF16/FP16/FP8)."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(t).__name__}")
    if t.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} has forbidden dtype {t.dtype}; "
            "only torch.float32 and torch.float64 are permitted."
        )


def _validate_strict_bool_mask_1d(mask: Tensor, n_rows: int, name: str) -> Tensor:
    """Reject non-bool masks (`NaN -> True` `T04-P0-01` leak!) and non-1D shapes fail-closed."""
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise TypeError(
            f"STRICT_BOOL_MASK_DTYPE_ERROR: {name} must have strict dtype torch.bool "
            f"(blocking NaN->True casts); got {mask.dtype}"
        )
    if mask.ndim != 1 or int(mask.shape[0]) != int(n_rows):
        raise ValueError(
            f"STRICT_BOOL_MASK_SHAPE_ERROR: {name} must have shape ({int(n_rows)},); "
            f"got {tuple(mask.shape)}"
        )
    return mask


def validate_fm8_partition_ids_strict(fm8_partition_ids: Tensor, n_rows: int) -> Tensor:
    """Pre-flight validator rejecting any unknown FM-8 partition code outside `FM8_LEGAL_CODES`."""
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError("fm8_partition_ids must be a torch.Tensor")
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_rows):
        raise ValueError(
            f"fm8_partition_ids must have shape ({int(n_rows)},); "
            f"got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise ValueError(
            f"fm8_partition_ids must be an integer tensor; got {fm8_partition_ids.dtype}"
        )
    legal_t = torch.tensor(
        FM8_LEGAL_CODES, device=fm8_partition_ids.device, dtype=fm8_partition_ids.dtype
    )
    is_legal = (fm8_partition_ids.unsqueeze(-1) == legal_t.unsqueeze(0)).any(dim=-1)
    if not bool(is_legal.all()):
        raise ValueError(
            f"UNKNOWN_FM8_PARTITION_CODE: all partition IDs must lie in {FM8_LEGAL_CODES}"
        )
    return fm8_partition_ids


def validate_fm8_partition_ids_or_padding(fm8_partition_ids: Tensor, n_rows: int) -> Tensor:
    """Segment-boundary validator: legal FM-8 codes or negative padding (`pid < 0`) only.

    Call strictly outside hot GPU training loops (forbids CUDAGraph capture).
    """
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError("fm8_partition_ids must be a torch.Tensor")
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
        raise ValueError(
            f"fm8_partition_ids must have shape ({n_rows},); got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise ValueError(
            f"fm8_partition_ids must be an integer tensor; got {fm8_partition_ids.dtype}"
        )
    legal_t = torch.tensor(
        FM8_LEGAL_CODES, device=fm8_partition_ids.device, dtype=fm8_partition_ids.dtype
    )
    is_legal = (fm8_partition_ids.unsqueeze(-1) == legal_t.unsqueeze(0)).any(dim=-1)
    bad_nonneg = (~is_legal) & (fm8_partition_ids >= 0)
    if bool(bad_nonneg.any()):
        raise ValueError(
            f"ILLEGAL_FM8_PARTITION_IDS: unmapped non-negative partition IDs detected; "
            f"legal codes are {FM8_LEGAL_CODES} (use negative pid for padding)"
        )
    return fm8_partition_ids


def _validate_strict_1d_rows(
    t: Tensor,
    n_rows: int,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Validate strictly 1D `[N]` or `[N, 1]` row vector (`G4`: zero quadratic broadcast)."""
    validate_strict_fp32_fp64(t, name)
    if t.ndim == 1 and int(t.shape[0]) == n_rows:
        return t.to(device=device, dtype=dtype)
    if t.ndim == 2 and int(t.shape[0]) == n_rows and int(t.shape[1]) == 1:
        return t.to(device=device, dtype=dtype).reshape(n_rows)
    raise ValueError(
        f"INVALID_1D_ROW_SHAPE: {name} must have shape ({n_rows},) or ({n_rows}, 1); "
        f"got {tuple(t.shape)}"
    )


def _validate_strict_2d_rows(
    t: Tensor,
    n_rows: int,
    name: str,
    *,
    min_cols: int = 1,
) -> Tensor:
    """Validate strictly 2D `[N, F]` feature matrix (`G4`: rejects 1D cross-row collapse)."""
    validate_strict_fp32_fp64(t, name)
    if t.ndim != 2 or int(t.shape[0]) != n_rows or int(t.shape[1]) < min_cols:
        raise ValueError(
            f"INVALID_2D_SHAPE: {name} must be 2D [{n_rows}, >={min_cols}]; got {tuple(t.shape)}"
        )
    return t


def _normalize_scalar_or_col_tensor(
    t: Tensor,
    n_rows: int,
    name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Normalize scalar or per-row `[N]`/`[N,1]` strictly to `[1,1]` or `[N,1]` (`G4` guard)."""
    validate_strict_fp32_fp64(t, name)
    if t.ndim == 0:
        return t.to(device=device, dtype=dtype).reshape(1, 1)
    if t.ndim == 1:
        if int(t.shape[0]) == n_rows:
            return t.to(device=device, dtype=dtype).reshape(n_rows, 1)
        if int(t.shape[0]) == 1:
            return t.to(device=device, dtype=dtype).reshape(1, 1)
    elif t.ndim == 2 and int(t.shape[1]) == 1:
        if int(t.shape[0]) == n_rows:
            return t.to(device=device, dtype=dtype).reshape(n_rows, 1)
        if int(t.shape[0]) == 1:
            return t.to(device=device, dtype=dtype).reshape(1, 1)
    raise ValueError(
        f"INVALID_ROW_BROADCAST_SHAPE: {name} must be scalar, (1,), ({n_rows},), "
        f"(1, 1), or ({n_rows}, 1); got {tuple(t.shape)}"
    )


def _is_cuda_graph_capturing(device: torch.device) -> bool:
    """Return True iff `device` is CUDA and the current stream is capturing a CUDAGraph."""
    if device.type != "cuda":
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def _legal_fm8_row_mask(
    n_rows: int,
    device: torch.device,
    fm8_partition_ids: Tensor | None,
    valid_mask: Tensor | None,
    *,
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask",
) -> tuple[Tensor, Tensor | None]:
    """Build zero-sync legal-row mask `[N]` and normalized `pid` (`G2` sync-free hot path)."""
    if valid_mask is not None:
        vm = _validate_strict_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=device)
    else:
        vm = torch.ones(n_rows, device=device, dtype=torch.bool)
    if fm8_partition_ids is None:
        return vm, None
    if not isinstance(fm8_partition_ids, Tensor):
        raise TypeError("fm8_partition_ids must be a torch.Tensor")
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != n_rows:
        raise ValueError(
            f"fm8_partition_ids must have shape ({n_rows},); got {tuple(fm8_partition_ids.shape)}"
        )
    if fm8_partition_ids.is_floating_point() or fm8_partition_ids.dtype == torch.bool:
        raise ValueError(
            f"fm8_partition_ids must be an integer tensor; got {fm8_partition_ids.dtype}"
        )
    if unknown_fm8_policy not in ("mask", "auto", "raise"):
        raise ValueError(f"unknown_fm8_policy must be mask|auto|raise; got {unknown_fm8_policy!r}")
    pid = fm8_partition_ids.to(device=device)
    if unknown_fm8_policy == "raise":
        if _is_cuda_graph_capturing(device):
            raise RuntimeError(
                "FM8_RAISE_POLICY_FORBIDDEN_IN_CUDAGRAPH: use unknown_fm8_policy='mask' inside "
                "CUDAGraph capture and validate partition IDs at segment boundaries."
            )
        validate_fm8_partition_ids_or_padding(pid, n_rows)
    legal_any = torch.zeros(n_rows, device=device, dtype=torch.bool)
    for code in FM8_LEGAL_CODES:
        legal_any = legal_any | (pid == code)
    return vm & legal_any, pid


def _fm8_mean_std_fp64(
    x: Tensor,
    *,
    row_valid: Tensor,
    pid: Tensor | None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor]:
    """Zero-sync strict-FP64 FM-8-isolated per-row `(mean, std, ok)` (`0*NaN`-safe, `O(N*C)`)."""
    is_1d = x.ndim == 1
    x64 = x.to(dtype=torch.float64)
    x2 = x64.unsqueeze(-1) if is_1d else x64
    n_rows, n_cols = int(x2.shape[0]), int(x2.shape[1])
    dev = x2.device
    zero = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.isfinite(x2) & row_valid.unsqueeze(-1)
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
        mean_out = torch.zeros((n_rows, n_cols), device=dev, dtype=torch.float64)
        std_out = torch.ones((n_rows, n_cols), device=dev, dtype=torch.float64)
        for code in FM8_LEGAL_CODES:
            pm = (pid == code).unsqueeze(-1)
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


def _fm8_zscore_typed(
    x: Tensor,
    *,
    row_valid: Tensor,
    pid: Tensor | None,
    out_dtype: torch.dtype,
    clip: float = 5.0,
    eps: float = 1e-6,
) -> Tensor:
    """Zero-sync strict-FP64 FM-8 cross-sectional z-score returning `out_dtype` (`0` on invalid)."""
    mean, std, ok = _fm8_mean_std_fp64(x, row_valid=row_valid, pid=pid, eps=eps)
    x64 = x.to(dtype=torch.float64)
    zero = torch.zeros((), device=x.device, dtype=torch.float64)
    x_safe = torch.where(ok, x64, zero)
    z = (x_safe - mean) / std
    z = torch.clamp(z, -float(clip), float(clip))
    z = torch.where(ok, z, zero)
    return z.to(dtype=out_dtype)


def _fm8_weighted_mean_fp64(
    x: Tensor,
    weights: Tensor,
    *,
    row_valid: Tensor,
    pid: Tensor | None,
    leave_one_out: bool = False,
) -> Tensor:
    """Zero-sync strict-FP64 FM-8 weighted mean (optional exact `0-bit` leave-one-out)."""
    x64 = x.to(dtype=torch.float64).reshape(-1)
    w64 = weights.to(dtype=torch.float64).reshape(-1)
    dev = x64.device
    n_rows = int(x64.shape[0])
    zero = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.isfinite(x64) & torch.isfinite(w64) & (w64 > 0.0) & row_valid
    xs = torch.where(ok, x64, zero)
    ws = torch.where(ok, w64, zero)

    if pid is None:
        tot_wx = (ws * xs).sum()
        tot_w = ws.sum()
        if leave_one_out:
            num = tot_wx - ws * xs
            den = tot_w - ws
            return torch.where(ok & (den > 1e-12), num / den.clamp_min(1e-12), zero)
        return torch.where(ok & (tot_w > 1e-12), tot_wx / tot_w.clamp_min(1e-12), zero)

    out = torch.zeros(n_rows, device=dev, dtype=torch.float64)
    for code in FM8_LEGAL_CODES:
        pm = pid == code
        ok_p = ok & pm
        xs_p = torch.where(ok_p, xs, zero)
        ws_p = torch.where(ok_p, ws, zero)
        tot_wx = (ws_p * xs_p).sum()
        tot_w = ws_p.sum()
        if leave_one_out:
            num = tot_wx - ws_p * xs_p
            den = tot_w - ws_p
            val = torch.where(ok_p & (den > 1e-12), num / den.clamp_min(1e-12), zero)
        else:
            val = torch.where(ok_p & (tot_w > 1e-12), tot_wx / tot_w.clamp_min(1e-12), zero)
        out = torch.where(pm, val, out)
    return out


def _fm8_ols_residual_fp64(
    y: Tensor,
    x_reg: Tensor,
    *,
    row_valid: Tensor,
    pid: Tensor | None,
) -> Tensor:
    """Zero-sync strict-FP64 FM-8 univariate OLS residual `y - (a + b * x_reg)`."""
    y64 = y.to(dtype=torch.float64).reshape(-1)
    x64 = x_reg.to(dtype=torch.float64).reshape(-1)
    dev = y64.device
    zero = torch.zeros((), device=dev, dtype=torch.float64)
    ok = torch.isfinite(y64) & torch.isfinite(x64) & row_valid
    ys = torch.where(ok, y64, zero)
    xs = torch.where(ok, x64, zero)

    mu_y, _, _ = _fm8_mean_std_fp64(ys, row_valid=ok, pid=pid)
    mu_x, _, _ = _fm8_mean_std_fp64(xs, row_valid=ok, pid=pid)
    dy = torch.where(ok, ys - mu_y, zero)
    dx = torch.where(ok, xs - mu_x, zero)

    if pid is None:
        cov = (dx * dy).sum()
        var = (dx * dx).sum()
        beta = cov / var.clamp_min(1e-12)
        return torch.where(ok, dy - beta * dx, zero)

    out = torch.zeros_like(y64)
    for code in FM8_LEGAL_CODES:
        pm = pid == code
        ok_p = ok & pm
        dx_p = torch.where(ok_p, dx, zero)
        dy_p = torch.where(ok_p, dy, zero)
        beta_p = (dx_p * dy_p).sum() / (dx_p * dx_p).sum().clamp_min(1e-12)
        out = torch.where(pm, torch.where(ok_p, dy_p - beta_p * dx_p, zero), out)
    return out


def _linear_matched(x: Tensor, lin: nn.Linear) -> Tensor:
    """Apply `nn.Linear` matching `x.dtype` cleanly (FP32 or FP64 without dtype mismatch)."""
    w = lin.weight.to(dtype=x.dtype)
    b = lin.bias.to(dtype=x.dtype) if lin.bias is not None else None
    return F.linear(x, w, b)


def smooth_softcap_dispersion_fp32(
    x: Tensor,
    *,
    cap_c: float = 3.0,
    use_triton: bool = False,
) -> Tensor:
    """Dispersion-preserving radial SmoothSoftCap `x * rsqrt(1 + (rms(x) / c)^2)`.

    Cures `#794 W3C-F4-GAP-01`: preserves near-linear conviction dispersion for normal signals
    (`rms << c`) while smoothly capping crash outliers below `c`.
    """
    validate_strict_fp32_fp64(x, "x")
    c_val = float(cap_c)
    if not math.isfinite(c_val) or c_val <= 0.0:
        raise ValueError(f"cap_c must be finite > 0; got {cap_c!r}")
    if use_triton and x.is_cuda and x.dtype == torch.float32:
        tk = _load_optional_triton_kernels()
        if tk is not None and hasattr(tk, "fused_rmsnorm_smooth_softcap_fp32"):
            return tk.fused_rmsnorm_smooth_softcap_fp32(
                x, gamma=None, cap_c=c_val, apply_rmsnorm=False, use_triton=True
            )
    orig_dtype = x.dtype
    x64 = x.to(dtype=torch.float64)
    s_max = x64.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
    x_sc = x64 / s_max
    rms2 = (x_sc * x_sc).mean(dim=-1, keepdim=True) * (s_max * s_max)
    out = x64 * torch.rsqrt(1.0 + rms2 / (c_val * c_val))
    return out.to(dtype=orig_dtype)


def groupsort2_fp32(x: Tensor) -> Tensor:
    """Exact 1-Lipschitz orthogonal-Jacobian `GroupSort-2` activation (requires even last dim)."""
    validate_strict_fp32_fp64(x, "x")
    d_dim = int(x.shape[-1])
    if (d_dim % 2) != 0:
        raise ValueError(f"GroupSort-2 requires even last dim; got {d_dim}")
    pairs = x.reshape(*x.shape[:-1], d_dim // 2, 2)
    lo = torch.minimum(pairs[..., 0], pairs[..., 1])
    hi = torch.maximum(pairs[..., 0], pairs[..., 1])
    return torch.stack((lo, hi), dim=-1).reshape_as(x)


def groupsort2_smooth_softcap_fp32(
    x: Tensor,
    *,
    cap_c: float = 2.0,
    cap_scale: float = 1.0,
    use_triton: bool = False,
) -> Tensor:
    """Bounded 1-Lipschitz `cap_scale * GroupSort2(x) * rsqrt(1 + rms(x)^2 / cap_c^2)`."""
    validate_strict_fp32_fp64(x, "x")
    c_val = float(cap_c)
    s_val = float(cap_scale)
    if not math.isfinite(c_val) or c_val <= 0.0:
        raise ValueError(f"cap_c must be finite > 0; got {cap_c!r}")
    if not math.isfinite(s_val) or s_val <= 0.0:
        raise ValueError(f"cap_scale must be finite > 0; got {cap_scale!r}")
    if use_triton and x.is_cuda and x.dtype == torch.float32:
        tk = _load_optional_triton_kernels()
        if tk is not None and hasattr(tk, "fused_groupsort2_smooth_softcap_fp32"):
            return tk.fused_groupsort2_smooth_softcap_fp32(
                x, cap_scale=s_val, cap_c=c_val, use_triton=True
            )
    g = groupsort2_fp32(x)
    capped = smooth_softcap_dispersion_fp32(g, cap_c=c_val, use_triton=False)
    return capped * s_val if s_val != 1.0 else capped


class _RMSNormFP32(nn.Module):
    """Strict FP32/FP64 RMSNorm with FP64 variance accumulation and zero host syncs."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be > 0; got {dim}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        validate_strict_fp32_fp64(x, "x")
        orig = x.dtype
        x64 = x.to(dtype=torch.float64)
        rms = torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + self.eps)
        return (x64 * rms * self.weight.to(dtype=torch.float64)).to(dtype=orig)


class _SpectralBoundedLinear(nn.Module):
    """Linear layer guaranteeing exact `||W||_2 <= max_sigma` via FP64 repeated Gram squaring.

    Closes `#930 [F4-CARBON-P0-01]` (zero nullspace blindspot!):
    For `G_0 = W W^T` (or `W^T W`), `k` normalized squarings compute exact Frobenius norm
    `||(W W^T)^{2^k}||_F = (sum_i sigma_i^{2^{k+2}})^{1/2} >= sigma_max^{2^{k+1}}`.
    Thus `sigma_ub = exp(log_acc / 2^{k+1}) >= ||W||_2` mathematically for EVERY matrix `W`,
    with `0` cuSOLVER calls, `0` host syncs, and `100%` CUDAGraph safety!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        max_sigma: float = 1.0,
        n_gram_squarings: int = 5,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be > 0")
        if max_sigma <= 0.0:
            raise ValueError(f"max_sigma must be > 0; got {max_sigma}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.max_sigma = float(max_sigma)
        self.n_gram_squarings = max(1, int(n_gram_squarings))
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=torch.float32))
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(out_features, dtype=torch.float32)
            )
        else:
            self.bias = None
        nn.init.orthogonal_(self.weight)
        with torch.no_grad():
            self.weight.mul_(0.90 * self.max_sigma)

    def bounded_weight(self) -> Tensor:
        """Return `W_eff` with mathematically guaranteed `||W_eff||_2 <= max_sigma`."""
        w = self.weight
        with torch.no_grad():
            w64 = w.detach().to(dtype=torch.float64)
            if self.out_features <= self.in_features:
                g = torch.matmul(w64, w64.transpose(0, 1))
            else:
                g = torch.matmul(w64.transpose(0, 1), w64)
            frob0 = torch.sqrt((g * g).sum()).clamp_min(1e-30)
            g = g / frob0
            log_acc = torch.log(frob0)
            for _ in range(self.n_gram_squarings):
                g = torch.matmul(g, g)
                frob_k = torch.sqrt((g * g).sum()).clamp_min(1e-30)
                g = g / frob_k
                log_acc = 2.0 * log_acc + torch.log(frob_k)
            denom_pow = float(2 ** (self.n_gram_squarings + 1))
            sigma_ub = torch.exp(log_acc / denom_pow)
            scale = torch.clamp(self.max_sigma / sigma_ub.clamp_min(1e-12), max=1.0)
        return w * scale.to(dtype=w.dtype)

    def forward(self, x: Tensor) -> Tensor:
        validate_strict_fp32_fp64(x, "x")
        w_eff = self.bounded_weight().to(dtype=x.dtype)
        b_eff = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w_eff, b_eff)


# ---------------------------------------------------------------------------
# PIECE 1: `F4CleanCausal26ToolArsenalBank`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Clean26ToolConfig:
    """Configuration for `F4CleanCausal26ToolArsenalBank`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    n_cluster_anchors: int = 8
    disp_proj_dim: int = 16
    z_clip: float = 5.0
    default_cost_2x: float = 0.0015
    default_adv_usd: float = 5e7
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0 or (self.hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be even > 0; got {self.hidden_dim}")
        if self.n_cluster_anchors <= 0:
            raise ValueError(f"n_cluster_anchors must be > 0; got {self.n_cluster_anchors}")
        if self.z_clip <= 0.0:
            raise ValueError(f"z_clip must be > 0; got {self.z_clip}")


class F4CleanCausal26ToolArsenalBank(nn.Module):
    """Causal 32-slot Arsenal signal bank with all 16 active US defects repaired (`26` tools).

    Cures `#794 W3C-F4-GAP-02`, `#824 §5.4`, `#914 H6`, and `#930 P0-04`:
    - `enabled=False` allocates `0` parameters, `0` buffers, and consumes `0` global RNG draws.
    - `T21..T26` (`[20:26]`) strictly fail-closed `ERA_ABSENT` with isolated `elig_fund`/`elig_news`
      z-scoring (`#914 H6` — unobserved rows NEVER contaminate observed rows' mean/std!).
    - `T27` (index `26`) is AWAKE (`new_mask[20:26] = 0.0`).
    """

    def __init__(self, config: F4Clean26ToolConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4Clean26ToolConfig()
        if not self.cfg.enabled:
            self.cluster_anchors: nn.Parameter | None = None
            self.disp_proj: nn.Linear | None = None
            return
        d_dim = self.cfg.hidden_dim
        self.cluster_anchors = nn.Parameter(
            torch.randn(self.cfg.n_cluster_anchors, d_dim, dtype=torch.float32) / math.sqrt(d_dim)
        )
        self.disp_proj = nn.Linear(d_dim, self.cfg.disp_proj_dim, bias=False, dtype=torch.float32)
        nn.init.orthogonal_(self.disp_proj.weight)
        us_mask = torch.ones(NUM_ARSENAL_TOOLS, dtype=torch.float32)
        us_mask[US_MODE_A_ERA_ABSENT_SLICE] = 0.0
        self.register_buffer("_default_us_mask", us_mask, persistent=False)

    def forward(
        self,
        prices: Tensor,
        h: Tensor,
        *,
        adv_usd: Tensor | None = None,
        cost_2x: Tensor | None = None,
        charts: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        physics_v4: Tensor | None = None,
        macro: Tensor | None = None,
        hist_hl_prev: Tensor | None = None,
        prev_alpha: Tensor | None = None,
        fundamentals: Tensor | None = None,
        fundamentals_observed: Tensor | None = None,
        news: Tensor | None = None,
        news_observed: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        era_tool_mask: Tensor | None = None,
        unknown_fm8_policy: Literal["mask", "auto", "raise"] | None = None,
    ) -> dict[str, Tensor]:
        """Extract `[N, 32]` FM-8-isolated causal signals + `[N, 32]` fail-closed eligibility."""
        validate_strict_fp32_fp64(prices, "prices")
        validate_strict_fp32_fp64(h, "h")
        if prices.ndim != 2 or int(prices.shape[1]) < 16:
            raise ValueError(f"prices must be [N, >=16]; got {tuple(prices.shape)}")
        if h.ndim != 2 or int(h.shape[0]) != int(prices.shape[0]):
            raise ValueError(f"h must be [N, D] matching prices; got {tuple(h.shape)}")
        if int(h.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(
                f"h dim {int(h.shape[1])} does not match hidden_dim={self.cfg.hidden_dim}"
            )

        n_rows = int(prices.shape[0])
        dev = prices.device
        out_dt = h.dtype
        if not self.cfg.enabled:
            z_sig = torch.zeros((n_rows, NUM_ARSENAL_TOOLS), device=dev, dtype=out_dt)
            z_el = torch.zeros((n_rows, NUM_ARSENAL_TOOLS), device=dev, dtype=out_dt)
            return {
                "sig_32": z_sig,
                "eligible_mask": z_el,
                "active_mask_32": torch.zeros(NUM_ARSENAL_TOOLS, device=dev, dtype=out_dt),
            }

        pol = unknown_fm8_policy if unknown_fm8_policy is not None else self.cfg.unknown_fm8_policy
        row_valid, pid = _legal_fm8_row_mask(
            n_rows, dev, fm8_partition_ids, valid_mask, unknown_fm8_policy=pol
        )
        if era_tool_mask is not None:
            validate_strict_fp32_fp64(era_tool_mask, "era_tool_mask")
            if era_tool_mask.ndim != 1 or int(era_tool_mask.shape[0]) != NUM_ARSENAL_TOOLS:
                raise ValueError(
                    f"era_tool_mask must have shape (32,); got {tuple(era_tool_mask.shape)}"
                )
            active_32 = (era_tool_mask.to(device=dev, dtype=out_dt) > 0.5).to(out_dt)
        else:
            active_32 = self._default_us_mask.to(device=dev, dtype=out_dt).clone()
            if fundamentals is not None and fundamentals_observed is not None:
                active_32[20:24] = 1.0
            if news is not None and news_observed is not None:
                active_32[24:26] = 1.0

        # Validate optional shapes strictly before any arithmetic (`G4` guard!)
        if adv_usd is not None:
            adv_raw = _validate_strict_1d_rows(adv_usd, n_rows, "adv_usd", device=dev, dtype=out_dt)
        else:
            adv_raw = None
        if cost_2x is not None:
            c2_raw = _validate_strict_1d_rows(cost_2x, n_rows, "cost_2x", device=dev, dtype=out_dt)
        else:
            c2_raw = None
        if hist_hl_prev is not None:
            hl_raw = _validate_strict_1d_rows(
                hist_hl_prev, n_rows, "hist_hl_prev", device=dev, dtype=out_dt
            )
        else:
            hl_raw = None
        if prev_alpha is not None:
            pa = _validate_strict_1d_rows(
                prev_alpha, n_rows, "prev_alpha", device=dev, dtype=out_dt
            )
        else:
            pa = None
        if rmt_loadings is not None:
            _validate_strict_2d_rows(rmt_loadings, n_rows, "rmt_loadings", min_cols=1)
        if physics_v4 is not None:
            _validate_strict_2d_rows(physics_v4, n_rows, "physics_v4", min_cols=1)
        if fundamentals is not None and fundamentals_observed is not None:
            _validate_strict_2d_rows(fundamentals, n_rows, "fundamentals", min_cols=1)
            _validate_strict_bool_mask_1d(fundamentals_observed, n_rows, "fundamentals_observed")
        if news is not None and news_observed is not None:
            _validate_strict_2d_rows(news, n_rows, "news", min_cols=1)
            _validate_strict_bool_mask_1d(news_observed, n_rows, "news_observed")
        if charts is not None:
            _validate_strict_2d_rows(charts, n_rows, "charts", min_cols=1)
        if macro is not None:
            _validate_strict_2d_rows(macro, n_rows, "macro", min_cols=1)

        if n_rows == 0:
            z_sig = torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=out_dt)
            z_el = torch.zeros((0, NUM_ARSENAL_TOOLS), device=dev, dtype=out_dt)
            return {
                "sig_32": z_sig,
                "eligible_mask": z_el,
                "active_mask_32": active_32,
            }

        p_fin = torch.isfinite(prices[:, :16]).all(dim=-1) & row_valid
        zero_dt = torch.zeros((), device=dev, dtype=out_dt)
        p_safe = torch.where(p_fin.unsqueeze(-1), prices[:, :16].to(dtype=out_dt), zero_dt)
        r1 = p_safe[:, 0]
        r5 = p_safe[:, 1]
        r20 = p_safe[:, 2]
        oc = p_safe[:, 3]
        hl = p_safe[:, 4].abs()
        gap = p_safe[:, 5]
        vol = p_safe[:, 6].abs().clamp_min(1e-3)
        z_r1 = p_safe[:, 7]
        z_r5 = p_safe[:, 8]
        z_rv = p_safe[:, 10]
        z_adv = p_safe[:, 11]
        z_vol = p_safe[:, 12]
        vs_r1 = p_safe[:, 13]
        vs_r20 = p_safe[:, 15]

        if adv_raw is not None:
            adv_ok = torch.isfinite(adv_raw) & (adv_raw > 0.0) & p_fin
            adv_safe = torch.where(adv_ok, adv_raw.clamp_min(1e4), torch.full_like(adv_raw, 1e4))
        else:
            adv_safe = torch.exp(torch.clamp(17.5 + 1.5 * z_adv, 9.2, 24.0))

        if c2_raw is not None:
            c2_safe = torch.where(
                torch.isfinite(c2_raw) & (c2_raw >= 0.0),
                c2_raw,
                torch.full_like(c2_raw, self.cfg.default_cost_2x),
            )
        else:
            c2_safe = torch.full((n_rows,), self.cfg.default_cost_2x, device=dev, dtype=out_dt)

        # ---- Domain 0: Trend (T01..T04) ----
        t01 = (r20 - r1) / (_SQRT19 * vol + 1e-3)
        t02 = r20 / (r1.abs() + (r5 - r1).abs() + (r20 - r5).abs() + 1e-3)
        t03 = (r20 - r5) / (_SQRT15 * vol + 1e-3)
        t04_raw = vs_r1 - vs_r20
        t04_mu, _, _ = _fm8_mean_std_fp64(t04_raw, row_valid=p_fin, pid=pid)
        t04 = (t04_raw.to(torch.float64) - t04_mu).to(out_dt)

        # ---- Domain 1: Reversal (T05..T08) ----
        t05 = -r1 * torch.sigmoid(-z_adv.clamp(-4.0, 4.0))
        t06 = -(gap - oc) / (hl + 2.0 * vol + 1e-3)
        t07 = -(z_r1 * z_r1 * z_r1) / (1.0 + 0.25 * z_r1 * z_r1)
        t08 = (r5 - r20) / (hl + 3.0 * vol + 1e-3)

        # ---- Domain 2: Liquidity & Microstructure (T09..T12) ----
        amihud_signed = -torch.sign(r1) * torch.log1p(r1.abs() / (adv_safe * 1e-6).clamp_min(1e-2))
        t09 = _fm8_ols_residual_fp64(amihud_signed, z_adv, row_valid=p_fin, pid=pid).to(out_dt)
        t10 = torch.tanh(r1 / (vol + 1e-3)) * (z_vol - z_adv)
        edge_raw = 0.5 * r1 + 0.5 * (r5 / _SQRT5)
        t11 = torch.sign(edge_raw) * F.relu(edge_raw.abs() - c2_safe) / (vol + 5e-3)
        if hl_raw is not None:
            hl_p = torch.where(torch.isfinite(hl_raw), hl_raw.abs(), hl)
            hl_2bar = torch.maximum(hl, hl_p)
            t12 = torch.log1p(F.relu(hl_2bar - 0.5 * (hl + hl_p)) / (vol + 1e-3))
        else:
            t12 = (hl - _SQRT2 * oc.abs()) / (vol + 1e-3)

        # ---- Domain 3: Cross-Sectional & Lead-Lag (T13..T16) ----
        liq_w = torch.log1p(adv_safe).clamp_min(1.0)
        mkt_r1 = _fm8_weighted_mean_fp64(
            r1, liq_w, row_valid=p_fin, pid=pid, leave_one_out=False
        ).to(out_dt)
        if rmt_loadings is not None:
            rmt0 = rmt_loadings.to(device=dev, dtype=out_dt)[:, 0]
            rmt0 = torch.where(torch.isfinite(rmt0), rmt0, torch.zeros_like(rmt0))
            beta_hat = 1.0 + 0.5 * torch.tanh(rmt0)
        else:
            vol_mu, _, _ = _fm8_mean_std_fp64(vol, row_valid=p_fin, pid=pid)
            beta_hat = (vol / vol_mu.to(out_dt).clamp_min(1e-3)).clamp(0.25, 2.5)
        t13 = r1 - beta_hat * mkt_r1

        h_fin = torch.isfinite(h).all(dim=-1) & p_fin
        h_safe = torch.where(h_fin.unsqueeze(-1), h, zero_dt)
        h_unit = F.normalize(h_safe, p=2, dim=-1, eps=1e-6)
        anc = self.cluster_anchors
        dproj = self.disp_proj
        if anc is None or dproj is None:
            raise RuntimeError("F4CleanCausal26ToolArsenalBank enabled without parameters")
        anc_unit = F.normalize(anc.to(device=dev, dtype=out_dt), p=2, dim=-1)
        assign = torch.softmax(torch.matmul(h_unit, anc_unit.transpose(0, 1)) * 4.0, dim=-1)
        r1_64 = r1.to(dtype=torch.float64).unsqueeze(-1)
        asg_64 = assign.to(dtype=torch.float64)
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        if pid is None:
            asg_m = torch.where(h_fin.unsqueeze(-1), asg_64, zero64)
            c_num = (asg_m * r1_64).sum(dim=0, keepdim=True)
            c_den = asg_m.sum(dim=0, keepdim=True).clamp_min(1e-6)
            cluster_r1 = (asg_64 * (c_num / c_den)).sum(dim=-1)
        else:
            cluster_r1 = torch.zeros(n_rows, device=dev, dtype=torch.float64)
            for code in FM8_LEGAL_CODES:
                pm = pid == code
                asg_p = torch.where((h_fin & pm).unsqueeze(-1), asg_64, zero64)
                c_num = (asg_p * r1_64).sum(dim=0, keepdim=True)
                c_den = asg_p.sum(dim=0, keepdim=True).clamp_min(1e-6)
                cr_p = (asg_64 * (c_num / c_den)).sum(dim=-1)
                cluster_r1 = torch.where(pm, cr_p, cluster_r1)
        t14 = r1 - cluster_r1.to(dtype=out_dt)

        h_disp = _linear_matched(h_safe, dproj)
        hd_mu, _, _ = _fm8_mean_std_fp64(h_disp, row_valid=h_fin, pid=pid)
        hd_diff = h_disp.to(torch.float64) - hd_mu
        t15 = torch.sqrt((hd_diff * hd_diff).mean(dim=-1) + 1e-6).to(dtype=out_dt)

        peer_r1 = _fm8_weighted_mean_fp64(
            r1, liq_w, row_valid=p_fin, pid=pid, leave_one_out=True
        ).to(out_dt)
        t16 = peer_r1 - r1

        # ---- Domain 4: Risk / Tail / Diffusion (T17..T20) ----
        down_r1 = F.relu(-r1) / (vol + 1e-3)
        t17 = -(down_r1 * down_r1)
        if physics_v4 is not None:
            p0 = physics_v4.to(device=dev, dtype=out_dt)[:, 0]
            t18 = torch.where(torch.isfinite(p0), p0, z_rv.abs() * (hl / (vol + 1e-3)))
        else:
            t18 = z_rv.abs() * (hl / (vol + 1e-3))
        bv_proxy = _HALF_PI * (r5.abs() / _SQRT5) * (r20.abs() / _SQRT20)
        t19 = (r1 * r1 - bv_proxy) / (vol * vol + 1e-5)
        t20 = torch.log((hl + 1e-4) / (_SQRT_4LN2 * vol + 1e-4))

        # ---- Domain 5 (T21..T24) & 6a (T25..T26): ISOLATED OBSERVED STATS (`#914 H6`) ----
        zeros_n = torch.zeros(n_rows, device=dev, dtype=out_dt)
        false_n = torch.zeros(n_rows, device=dev, dtype=torch.bool)
        if fundamentals is not None and fundamentals_observed is not None:
            f_obs = (
                fundamentals_observed.to(device=dev)
                & torch.isfinite(fundamentals.to(device=dev)).all(dim=-1)
                & p_fin
            )
            f_safe = torch.where(
                f_obs.unsqueeze(-1),
                fundamentals.to(device=dev, dtype=out_dt),
                zeros_n.unsqueeze(-1),
            )
            nf = int(f_safe.shape[-1])
            t21 = f_safe[:, 0] if nf >= 1 else zeros_n
            t22 = f_safe[:, 1] if nf >= 2 else zeros_n
            t23 = torch.where(f_obs, t21 - 0.5 * t01, zeros_n) if nf >= 1 else zeros_n
            t24 = f_safe[:, min(3, nf - 1)] if nf >= 1 else zeros_n
            elig_fund = f_obs
        else:
            t21 = t22 = t23 = t24 = zeros_n
            elig_fund = false_n

        if news is not None and news_observed is not None:
            n_obs = (
                news_observed.to(device=dev)
                & torch.isfinite(news.to(device=dev)).all(dim=-1)
                & p_fin
            )
            n_safe = torch.where(
                n_obs.unsqueeze(-1),
                news.to(device=dev, dtype=out_dt),
                zeros_n.unsqueeze(-1),
            )
            nn_c = int(n_safe.shape[-1])
            t25 = n_safe[:, 0] if nn_c >= 1 else zeros_n
            t26 = (
                torch.where(n_obs, torch.tanh(t01) * torch.tanh(t25), zeros_n)
                if nn_c >= 1
                else zeros_n
            )
            elig_news = n_obs
        else:
            t25 = t26 = zeros_n
            elig_news = false_n

        # ---- Domain 6b: Charts / Candle Geometry (T27..T28 — T27 AWAKE!) ----
        if charts is not None:
            ch_ok = torch.isfinite(charts.to(device=dev)).all(dim=-1) & p_fin
            ch_safe = torch.where(
                ch_ok.unsqueeze(-1), charts.to(device=dev, dtype=out_dt), zeros_n.unsqueeze(-1)
            )
            if int(ch_safe.shape[-1]) >= 4:
                t27 = (ch_safe[:, 1] - ch_safe[:, 0]) / (hl + 1e-3)
                t28 = ch_safe[:, 3] * torch.tanh(z_vol - z_adv)
            else:
                t27 = (oc - 0.5 * gap) / (hl + 1e-3)
                t28 = (oc / (hl + 1e-3)) * torch.tanh(z_vol - z_adv)
        else:
            t27 = (oc - 0.5 * gap) / (hl + 1e-3)
            t28 = (oc / (hl + 1e-3)) * torch.tanh(z_vol - z_adv)

        # ---- Domain 7: Macro / Systemic RMT / Inertia / Epistemic (T29..T32) ----
        if macro is not None:
            m0 = macro.to(device=dev, dtype=out_dt)[:, 0]
            m0 = torch.where(torch.isfinite(m0), m0, torch.ones_like(m0))
            macro_scale = 1.0 + 0.5 * torch.tanh(m0)
        else:
            vol_mu2, _, _ = _fm8_mean_std_fp64(vol, row_valid=p_fin, pid=pid)
            macro_scale = 1.0 + 0.5 * torch.tanh((vol_mu2.to(out_dt) - 0.018) / 0.018)
        t29 = macro_scale * z_rv

        if rmt_loadings is not None:
            rmt_safe = torch.where(
                torch.isfinite(rmt_loadings.to(device=dev)),
                rmt_loadings.to(device=dev, dtype=out_dt),
                zero_dt,
            )
            t30 = torch.sqrt((rmt_safe * rmt_safe).mean(dim=-1) + 1e-6) * torch.tanh(z_rv)
        else:
            t30 = beta_hat * torch.tanh(r20 / (vol + 1e-3))

        if pa is not None:
            pa_ok = torch.isfinite(pa) & p_fin
            pa_z = _fm8_zscore_typed(
                pa, row_valid=pa_ok, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
            )
            t31 = -((z_r1 - pa_z).abs())
        else:
            t31 = z_r5 - z_r1

        # Z-score market tools over p_fin, fund tools STRICTLY over elig_fund, news over elig_news
        raw_mkt_a = torch.stack(
            (
                t01,
                t02,
                t03,
                t04,
                t05,
                t06,
                t07,
                t08,
                t09,
                t10,
                t11,
                t12,
                t13,
                t14,
                t15,
                t16,
                t17,
                t18,
                t19,
                t20,
            ),
            dim=-1,
        )
        raw_fund = torch.stack((t21, t22, t23, t24), dim=-1)
        raw_news = torch.stack((t25, t26), dim=-1)
        raw_mkt_b = torch.stack((t27, t28, t29, t30, t31), dim=-1)

        z_mkt_a = _fm8_zscore_typed(
            raw_mkt_a, row_valid=p_fin, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
        )
        z_fund = _fm8_zscore_typed(
            raw_fund, row_valid=elig_fund, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
        )
        z_news = _fm8_zscore_typed(
            raw_news, row_valid=elig_news, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
        )
        z_mkt_b = _fm8_zscore_typed(
            raw_mkt_b, row_valid=p_fin, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
        )
        z_31 = torch.cat((z_mkt_a, z_fund, z_news, z_mkt_b), dim=-1)

        # `P0-F4-01`: Resolve `era_tool_mask` & row eligibility STRICTLY BEFORE `T32` aggregates
        # `dom_means`, excluding disabled/ineligible tools and empty domains (`0-ULP` no-leak!).
        active_bool_32 = active_32 > 0.5
        row_elig_31 = p_fin.unsqueeze(-1).expand(n_rows, 31).clone()
        row_elig_31[:, 20:24] = row_elig_31[:, 20:24] & elig_fund.unsqueeze(-1)
        row_elig_31[:, 24:26] = row_elig_31[:, 24:26] & elig_news.unsqueeze(-1)
        row_elig_31 = row_elig_31 & active_bool_32[:31].unsqueeze(0) & torch.isfinite(z_31)
        z_31_clean = torch.where(row_elig_31, z_31, zero_dt)
        z_31_64 = z_31_clean.to(dtype=torch.float64)

        dom_mean_cols: list[Tensor] = []
        dom_has_cols: list[Tensor] = []
        for grp in _T32_DOMAIN_TOOL_GROUPS:
            m_g = row_elig_31[:, grp]
            cnt_g = m_g.to(dtype=torch.float64).sum(dim=-1)
            has_g = cnt_g > 0.5
            sum_g = torch.where(m_g, z_31_64[:, grp], zero64).sum(dim=-1)
            mean_g = torch.where(has_g, sum_g / cnt_g.clamp_min(1.0), zero64)
            dom_mean_cols.append(mean_g)
            dom_has_cols.append(has_g)
        dom_means = torch.stack(dom_mean_cols, dim=-1)  # [N, G]
        dom_has_all = torch.stack(dom_has_cols, dim=-1)  # [N, G] bool
        n_dom_act = dom_has_all.to(dtype=torch.float64).sum(dim=-1, keepdim=True)  # [N, 1]
        has_t32_disp = (n_dom_act.squeeze(-1) >= 2.0) & p_fin & active_bool_32[31]
        dom_mu = torch.where(dom_has_all, dom_means, zero64).sum(
            dim=-1, keepdim=True
        ) / n_dom_act.clamp_min(1.0)
        dom_sq = torch.where(dom_has_all, (dom_means - dom_mu) ** 2, zero64).sum(
            dim=-1
        ) / n_dom_act.squeeze(-1).clamp_min(1.0)
        t32_raw = torch.where(has_t32_disp, torch.sqrt(dom_sq + 1e-6), zero64).to(dtype=out_dt)
        z_32_col = _fm8_zscore_typed(
            t32_raw, row_valid=has_t32_disp, pid=pid, out_dtype=out_dt, clip=self.cfg.z_clip
        )
        t32_elig = has_t32_disp & torch.isfinite(z_32_col)
        sig_all = torch.cat((z_31_clean, z_32_col.unsqueeze(-1)), dim=-1)
        row_elig = torch.cat((row_elig_31, t32_elig.unsqueeze(-1)), dim=-1)

        sig_clean = torch.where(row_elig, sig_all, zero_dt)
        return {
            "sig_32": sig_clean,
            "eligible_mask": row_elig.to(dtype=out_dt),
            "active_mask_32": active_32,
        }


# ---------------------------------------------------------------------------
# PIECE 2: `F4Domain8PrecisionConsensus`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Domain8ConsensusConfig:
    """Configuration for `F4Domain8PrecisionConsensus`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    ctx_dim: int = 12
    num_domains: int = NUM_ARSENAL_DOMAINS
    logvar_cap: float = 3.0
    zero_init_ctx: bool = True

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0; got {self.hidden_dim}")
        if self.ctx_dim <= 0:
            raise ValueError(f"ctx_dim must be > 0; got {self.ctx_dim}")
        if self.num_domains != NUM_ARSENAL_DOMAINS:
            raise ValueError(f"num_domains must be 8; got {self.num_domains}")
        if self.logvar_cap <= 0.0:
            raise ValueError(f"logvar_cap must be > 0; got {self.logvar_cap}")


class F4Domain8PrecisionConsensus(nn.Module):
    """Regime-conditioned domain-indexed precision consensus (`C -> 8` domains, `+96` params)."""

    def __init__(self, config: F4Domain8ConsensusConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4Domain8ConsensusConfig()
        if not self.cfg.enabled:
            self.h_norm: _RMSNormFP32 | None = None
            self.var_h_proj: nn.Linear | None = None
            self.var_ctx_proj: nn.Linear | None = None
            return
        self.h_norm = _RMSNormFP32(self.cfg.hidden_dim)
        self.var_h_proj = nn.Linear(self.cfg.hidden_dim, 1, bias=True, dtype=torch.float32)
        self.var_ctx_proj = nn.Linear(
            self.cfg.ctx_dim, self.cfg.num_domains, bias=True, dtype=torch.float32
        )
        nn.init.normal_(self.var_h_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.var_h_proj.bias)
        if self.cfg.zero_init_ctx:
            nn.init.zeros_(self.var_ctx_proj.weight)
            nn.init.zeros_(self.var_ctx_proj.bias)
        else:
            nn.init.normal_(self.var_ctx_proj.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.var_ctx_proj.bias)

    def forward(
        self,
        h_routed: Tensor,
        prior_weights: Tensor,
        tool_indices: Tensor,
        ctx: Tensor,
    ) -> dict[str, Tensor]:
        """Fuse `[N, K, D]` routed tool outputs via inverse-variance domain-conditioned weights."""
        validate_strict_fp32_fp64(h_routed, "h_routed")
        validate_strict_fp32_fp64(prior_weights, "prior_weights")
        validate_strict_fp32_fp64(ctx, "ctx")
        if h_routed.ndim != 3:
            raise ValueError(f"h_routed must be 3D [N, K, D]; got {tuple(h_routed.shape)}")
        n_rows, k_slots, d_dim = (
            int(h_routed.shape[0]),
            int(h_routed.shape[1]),
            int(h_routed.shape[2]),
        )
        if prior_weights.shape != (n_rows, k_slots):
            raise ValueError(
                f"prior_weights must have shape {(n_rows, k_slots)}; "
                f"got {tuple(prior_weights.shape)}"
            )
        if tool_indices.shape != (n_rows, k_slots):
            raise ValueError(
                f"tool_indices must have shape {(n_rows, k_slots)}; got {tuple(tool_indices.shape)}"
            )
        if ctx.shape != (n_rows, self.cfg.ctx_dim):
            raise ValueError(
                f"ctx must have shape {(n_rows, self.cfg.ctx_dim)}; got {tuple(ctx.shape)}"
            )
        if d_dim != self.cfg.hidden_dim:
            raise ValueError(f"h_routed dim {d_dim} != hidden_dim {self.cfg.hidden_dim}")

        dt_in = h_routed.dtype
        dev = h_routed.device
        if not self.cfg.enabled:
            h_cons = (prior_weights.to(dt_in).unsqueeze(-1) * h_routed).sum(dim=1)
            diff = h_routed - h_cons.unsqueeze(1)
            v_tool = (prior_weights.to(dt_in) * (diff * diff).mean(dim=-1)).sum(dim=1, keepdim=True)
            return {
                "h_consensus": h_cons,
                "w_prec": prior_weights,
                "v_tool": v_tool,
                "domain_logvar": torch.zeros(
                    (n_rows, self.cfg.num_domains), device=dev, dtype=dt_in
                ),
            }

        h_norm = self.h_norm
        vh_p = self.var_h_proj
        vc_p = self.var_ctx_proj
        if h_norm is None or vh_p is None or vc_p is None:
            raise RuntimeError("F4Domain8PrecisionConsensus enabled without parameters")

        zero_dt = torch.zeros((), device=dev, dtype=dt_in)
        h_fin = torch.isfinite(h_routed).all(dim=-1, keepdim=True)
        h_safe = torch.where(h_fin, h_routed, zero_dt)
        ctx_fin = torch.isfinite(ctx).all(dim=-1, keepdim=True)
        ctx_safe = torch.where(ctx_fin, ctx.to(dtype=dt_in), zero_dt)

        dom_idx = torch.div(tool_indices.to(dtype=torch.long), 4, rounding_mode="floor").clamp(
            0, self.cfg.num_domains - 1
        )
        lv_h = _linear_matched(h_norm(h_safe), vh_p).squeeze(-1)
        dom_lv_all = _linear_matched(ctx_safe, vc_p)
        lv_ctx = torch.gather(dom_lv_all, dim=-1, index=dom_idx)
        cap = float(self.cfg.logvar_cap)
        lv = cap * torch.tanh((lv_h + lv_ctx) / cap)

        valid_slot = (
            (prior_weights > 0.0)
            & torch.isfinite(prior_weights)
            & torch.isfinite(lv)
            & h_fin.squeeze(-1)
        )
        pw64 = torch.where(
            valid_slot,
            prior_weights.to(dtype=torch.float64).clamp_min(1e-12),
            torch.ones((), device=dev, dtype=torch.float64),
        )
        log_unnorm = torch.where(
            valid_slot,
            torch.log(pw64) - lv.to(dtype=torch.float64),
            torch.full((), -1e9, device=dev, dtype=torch.float64),
        )
        w_prec64 = torch.softmax(log_unnorm, dim=-1)
        w_prec64 = torch.where(
            valid_slot, w_prec64, torch.zeros((), device=dev, dtype=torch.float64)
        )
        w_sum = w_prec64.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        w_prec = (w_prec64 / w_sum).to(dtype=dt_in)

        h_cons = (w_prec.unsqueeze(-1) * h_safe).sum(dim=1)
        diff = h_safe - h_cons.unsqueeze(1)
        v_tool = (w_prec * (diff * diff).mean(dim=-1)).sum(dim=1, keepdim=True)
        return {
            "h_consensus": h_cons,
            "w_prec": w_prec,
            "v_tool": v_tool,
            "domain_logvar": dom_lv_all,
        }


# ---------------------------------------------------------------------------
# PIECE 3: `F4FourSuperDomainSwiGLUToolMLP`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4SuperDomainMLPConfig:
    """Configuration for `F4FourSuperDomainSwiGLUToolMLP`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    ctx_dim: int = 12
    tool_rank: int = 16
    k_routed: int = 6
    shared_tools: tuple[int, ...] = SHARED_TOOL_INDICES
    chunk_size: int = 256
    dense_bridge_eps: float = 0.02
    softcap_c: float = 3.0
    beta_init: float = 0.15
    balance_lr: float = 0.01
    balance_deadzone: float = 0.02
    balance_bias_cap: float = 2.0
    domain_inertia_ema: float = 0.85
    router_z_loss_weight: float = 1e-4
    use_triton: bool = False
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0 or (self.hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be even > 0; got {self.hidden_dim}")
        if self.tool_rank <= 0:
            raise ValueError(f"tool_rank must be > 0; got {self.tool_rank}")
        if self.k_routed <= 0 or (self.k_routed + len(self.shared_tools)) > US_MODE_A_ACTIVE_COUNT:
            raise ValueError("k_routed + len(shared_tools) must be in (0, 26]")
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0; got {self.chunk_size}")
        if not (0.0 <= self.domain_inertia_ema < 1.0):
            raise ValueError(f"domain_inertia_ema must be in [0, 1); got {self.domain_inertia_ema}")


class F4FourSuperDomainSwiGLUToolMLP(nn.Module):
    """4-Super-Domain Rank-16 `SwiGLU-ToolMLP` (`rank <= 64`) + Sigmoid Aux-Free Routing.

    Round-2 hardened (`#914 P0-01/02/03/04` + `#930 P0-02/03/04`):
    - `enabled=False` allocates `0` params, `0` buffers, `0` RNG calls.
    - Halted/0-eligible rows excluded via `row_active = row_valid & h_fin & ctx_fin & elig.any(-1)`
      (zero `1.56e12` `router_z_loss` blowup, `0-ULP` passthrough `h_eff == h`).
    - Double-`where` pre-sanitization on `h`, `ctx`, `sig_32` prevents `NaN`/`Inf` grad poison from
      masked-out or adjacent FM-8 rows.
    - Sparse-era (`< k_routed`) chunks mask `u_k`, `h_k`, `a_k`, and `routed_hits` by `top_elig`
      (exact `0.0` grad and `0.0` `routed_load_32` on `ERA_ABSENT` `T21..T26`).
    """

    def __init__(self, config: F4SuperDomainMLPConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4SuperDomainMLPConfig()
        if not self.cfg.enabled:
            self.consensus: F4Domain8PrecisionConsensus | None = None
            return
        d_dim = self.cfg.hidden_dim
        r_dim = self.cfg.tool_rank
        c_dim = self.cfg.ctx_dim

        self.in_norm = _RMSNormFP32(d_dim)
        self.w_down = nn.Parameter(
            torch.empty(NUM_SUPER_DOMAINS, r_dim, d_dim, dtype=torch.float32)
        )
        self.w_up = nn.Parameter(torch.empty(NUM_SUPER_DOMAINS, d_dim, r_dim, dtype=torch.float32))
        for g in range(NUM_SUPER_DOMAINS):
            nn.init.orthogonal_(self.w_down[g])
            nn.init.orthogonal_(self.w_up[g])
        with torch.no_grad():
            self.w_down.mul_(0.5)
            self.w_up.mul_(0.5)

        self.tool_basis_in = nn.Parameter(
            torch.empty(NUM_ARSENAL_TOOLS, r_dim, r_dim, dtype=torch.float32)
        )
        for m in range(NUM_ARSENAL_TOOLS):
            nn.init.orthogonal_(self.tool_basis_in[m])
        with torch.no_grad():
            self.tool_basis_in.mul_(0.5)
        self.tool_bias_in = nn.Parameter(torch.zeros(NUM_ARSENAL_TOOLS, r_dim, dtype=torch.float32))
        self.tool_sig_emb = nn.Parameter(
            torch.randn(NUM_ARSENAL_TOOLS, r_dim, dtype=torch.float32) * 0.10
        )
        self.tool_sig_gate = nn.Parameter(
            torch.randn(NUM_ARSENAL_TOOLS, r_dim, dtype=torch.float32) * 0.10
        )
        self.tool_out_gain = nn.Parameter(
            torch.ones(NUM_ARSENAL_TOOLS, d_dim, dtype=torch.float32) * 0.25
        )
        self.tool_probe = nn.Parameter(
            torch.randn(NUM_ARSENAL_TOOLS, r_dim, dtype=torch.float32) * (1.0 / math.sqrt(r_dim))
        )

        self.domain_router = nn.Linear(d_dim + c_dim, NUM_ARSENAL_DOMAINS, dtype=torch.float32)
        self.tool_router = nn.Linear(d_dim + c_dim, NUM_ARSENAL_TOOLS, dtype=torch.float32)
        nn.init.normal_(self.domain_router.weight, std=0.02)
        nn.init.zeros_(self.domain_router.bias)
        nn.init.normal_(self.tool_router.weight, std=0.02)
        nn.init.zeros_(self.tool_router.bias)

        self.consensus = F4Domain8PrecisionConsensus(
            F4Domain8ConsensusConfig(
                enabled=True,
                hidden_dim=d_dim,
                ctx_dim=c_dim,
                zero_init_ctx=True,
            )
        )
        self.beta_logit = nn.Parameter(torch.tensor(float(self.cfg.beta_init), dtype=torch.float32))

        # `G3`: Per-FM-8 partition balance bias `[P, 32]` (`0-ULP` cross-partition isolation!).
        self.register_buffer(
            "_balance_bias",
            torch.zeros((len(FM8_LEGAL_CODES), NUM_ARSENAL_TOOLS), dtype=torch.float32),
        )
        self.register_buffer(
            "_domain_ema",
            torch.full((len(FM8_LEGAL_CODES), NUM_ARSENAL_DOMAINS), 1.0 / 8.0, dtype=torch.float32),
        )
        self.register_buffer(
            "_tool_to_super",
            torch.tensor(TOOL_TO_SUPER_DOMAIN, dtype=torch.long),
            persistent=False,
        )
        shared_mask = torch.zeros(NUM_ARSENAL_TOOLS, dtype=torch.bool)
        for idx in self.cfg.shared_tools:
            shared_mask[int(idx)] = True
        self.register_buffer("_shared_mask", shared_mask, persistent=False)
        self.register_buffer(
            "_shared_idx",
            torch.tensor(self.cfg.shared_tools, dtype=torch.long),
            persistent=False,
        )

    def get_optimizer_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Explicit role-based registry (`3D` tool banks separated from 2D `K5` Muon!)."""
        if not self.cfg.enabled or self.consensus is None:
            return {"adamw_3d_tool_banks": [], "adamw_router_low_lr": [], "adamw_no_decay": []}
        cons = self.consensus
        if cons.h_norm is None or cons.var_ctx_proj is None or cons.var_h_proj is None:
            raise RuntimeError("Consensus enabled without parameters")
        return {
            "adamw_3d_tool_banks": [self.w_down, self.w_up, self.tool_basis_in],
            "adamw_router_low_lr": [
                self.domain_router.weight,
                self.domain_router.bias,
                self.tool_router.weight,
                self.tool_router.bias,
                cons.var_ctx_proj.weight,
                cons.var_ctx_proj.bias,
                cons.var_h_proj.weight,
                cons.var_h_proj.bias,
                self.tool_probe,
            ],
            "adamw_no_decay": [
                self.in_norm.weight,
                cons.h_norm.weight,
                self.tool_bias_in,
                self.tool_sig_emb,
                self.tool_sig_gate,
                self.tool_out_gain,
                self.beta_logit,
            ],
        }

    def forward(
        self,
        h: Tensor,
        sig_32: Tensor,
        eligible_mask: Tensor,
        ctx: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        unknown_fm8_policy: Literal["mask", "auto", "raise"] | None = None,
    ) -> dict[str, Tensor]:
        """Run chunked 4-super-domain `SwiGLU-ToolMLP` + domain-8 consensus + SmoothSoftCap."""
        validate_strict_fp32_fp64(h, "h")
        validate_strict_fp32_fp64(sig_32, "sig_32")
        validate_strict_fp32_fp64(eligible_mask, "eligible_mask")
        validate_strict_fp32_fp64(ctx, "ctx")
        if h.ndim != 2:
            raise ValueError(f"h must be 2D [N, {self.cfg.hidden_dim}]; got {tuple(h.shape)}")
        n_rows, d_dim = int(h.shape[0]), int(h.shape[1])
        if d_dim != self.cfg.hidden_dim:
            raise ValueError(f"h dim {d_dim} != hidden_dim {self.cfg.hidden_dim}")
        if sig_32.shape != (n_rows, NUM_ARSENAL_TOOLS):
            raise ValueError(f"sig_32 must be [N, 32]; got {tuple(sig_32.shape)}")
        if eligible_mask.shape != (n_rows, NUM_ARSENAL_TOOLS):
            raise ValueError(f"eligible_mask must be [N, 32]; got {tuple(eligible_mask.shape)}")
        if ctx.shape != (n_rows, self.cfg.ctx_dim):
            raise ValueError(f"ctx must be [N, {self.cfg.ctx_dim}]; got {tuple(ctx.shape)}")

        dev = h.device
        dt_in = h.dtype
        k_shared = len(self.cfg.shared_tools)
        k_routed = int(self.cfg.k_routed)
        k_total = k_shared + k_routed
        n_parts = len(FM8_LEGAL_CODES)

        if not self.cfg.enabled or self.consensus is None or n_rows == 0:
            if self.cfg.enabled and self.consensus is not None:
                pol_e = (
                    unknown_fm8_policy
                    if unknown_fm8_policy is not None
                    else self.cfg.unknown_fm8_policy
                )
                _legal_fm8_row_mask(
                    n_rows, dev, fm8_partition_ids, valid_mask, unknown_fm8_policy=pol_e
                )
            zero_s = torch.zeros((), device=dev, dtype=dt_in)
            return {
                "h_eff": h,
                "h_consensus": h,
                "w_prec": torch.zeros((n_rows, k_total), device=dev, dtype=dt_in),
                "top_idx": torch.zeros((n_rows, k_total), device=dev, dtype=torch.long),
                "spec_alphas_k": torch.zeros((n_rows, k_total), device=dev, dtype=dt_in),
                "grpo_loto_delta_k": torch.zeros((n_rows, k_total), device=dev, dtype=dt_in),
                "v_tool": torch.zeros((n_rows, 1), device=dev, dtype=dt_in),
                "router_z_loss": zero_s,
                "domain_churn_reg": zero_s,
                "routed_load_32": torch.zeros(NUM_ARSENAL_TOOLS, device=dev, dtype=dt_in),
                "eligible_frac_32": torch.zeros(NUM_ARSENAL_TOOLS, device=dev, dtype=dt_in),
                "routed_load_fm8": torch.zeros(
                    (n_parts, NUM_ARSENAL_TOOLS), device=dev, dtype=dt_in
                ),
                "eligible_frac_fm8": torch.zeros(
                    (n_parts, NUM_ARSENAL_TOOLS), device=dev, dtype=dt_in
                ),
                "domain_usage_fm8": torch.zeros(
                    (n_parts, NUM_ARSENAL_DOMAINS), device=dev, dtype=dt_in
                ),
                "domain_valid_fm8": torch.zeros(n_parts, device=dev, dtype=torch.bool),
            }

        pol = unknown_fm8_policy if unknown_fm8_policy is not None else self.cfg.unknown_fm8_policy
        row_valid, pid = _legal_fm8_row_mask(
            n_rows, dev, fm8_partition_ids, valid_mask, unknown_fm8_policy=pol
        )
        zero_dt = torch.zeros((), device=dev, dtype=dt_in)

        # Double-where pre-sanitization (`#914 P0-01/02` + `#930 P0-02`): zero NaN grad leak!
        h_fin = torch.isfinite(h).all(dim=-1)
        ctx_fin = torch.isfinite(ctx).all(dim=-1)
        row_fin = row_valid & h_fin & ctx_fin
        elig_bool = (
            (eligible_mask > 0.5)
            & torch.isfinite(eligible_mask)
            & torch.isfinite(sig_32)
            & row_fin.unsqueeze(-1)
        )
        # Critical `#914 P0-01`: exclude 0-eligible halted rows from z-loss, routing, & h_eff!
        row_active = row_fin & elig_bool.any(dim=-1)
        elig_bool = elig_bool & row_active.unsqueeze(-1)
        elig_f = elig_bool.to(dtype=dt_in)

        h_safe = torch.where(row_active.unsqueeze(-1), h, zero_dt)
        ctx_safe = torch.where(row_active.unsqueeze(-1), ctx.to(dtype=dt_in), zero_dt)
        sig_safe = torch.where(elig_bool, sig_32.to(dtype=dt_in), zero_dt)

        h_norm = self.in_norm(h_safe)
        r_in = torch.cat((h_norm, ctx_safe), dim=-1)
        dom_logits = _linear_matched(r_in, self.domain_router)
        tool_logits_raw = _linear_matched(r_in, self.tool_router)
        combined_logits = dom_logits.repeat_interleave(4, dim=-1) + tool_logits_raw

        masked_lse_in = torch.where(
            elig_bool, combined_logits, torch.full((), -1e9, device=dev, dtype=dt_in)
        )
        lse = torch.logsumexp(masked_lse_in, dim=-1)
        z_loss_rows = torch.where(row_active, lse * lse, zero_dt)
        n_active_f = row_active.to(dtype=dt_in).sum().clamp_min(1.0)
        router_z_loss = self.cfg.router_z_loss_weight * z_loss_rows.sum() / n_active_f

        # `torch.where` prevents `NaN * 0`; `G3` selects per-FM-8 partition balance bias `[P, 32]`.
        aff_32 = torch.where(elig_bool, torch.sigmoid(combined_logits), zero_dt)
        bias_buf = self._balance_bias.to(device=dev, dtype=dt_in)
        if pid is None:
            bias_row = bias_buf[0].unsqueeze(0).expand(n_rows, NUM_ARSENAL_TOOLS)
        else:
            bias_row = torch.zeros((n_rows, NUM_ARSENAL_TOOLS), device=dev, dtype=dt_in)
            for p_idx, code in enumerate(FM8_LEGAL_CODES):
                pm_b = pid == code
                bias_row = torch.where(pm_b.unsqueeze(-1), bias_buf[p_idx].unsqueeze(0), bias_row)
        sel_score = aff_32 + bias_row
        routable_mask = elig_bool & (~self._shared_mask.unsqueeze(0))
        sel_score_routed = torch.where(
            routable_mask, sel_score, torch.full((), -1e9, device=dev, dtype=dt_in)
        )
        _, routed_idx = torch.topk(sel_score_routed, k=k_routed, dim=-1, sorted=True)
        shared_idx = self._shared_idx.unsqueeze(0).expand(n_rows, k_shared)
        top_idx = torch.cat((shared_idx, routed_idx), dim=-1)

        top_elig_bool = torch.gather(elig_bool, dim=-1, index=top_idx)
        top_elig = top_elig_bool.to(dtype=dt_in)
        top_aff = torch.where(top_elig_bool, torch.gather(aff_32, dim=-1, index=top_idx), zero_dt)
        shared_floor = torch.zeros_like(top_aff)
        shared_floor[:, :k_shared] = 0.25 * top_elig[:, :k_shared]
        prior_unnorm = torch.where(top_elig_bool, top_aff + shared_floor, zero_dt)
        prior_w = prior_unnorm / prior_unnorm.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        w_down_t = self.w_down.to(dtype=dt_in)
        w_up_t = self.w_up.to(dtype=dt_in)
        basis_t = self.tool_basis_in.to(dtype=dt_in)
        bias_t = self.tool_bias_in.to(dtype=dt_in)
        emb_t = self.tool_sig_emb.to(dtype=dt_in)
        gate_t = self.tool_sig_gate.to(dtype=dt_in)
        gain_t = self.tool_out_gain.to(dtype=dt_in)
        probe_t = self.tool_probe.to(dtype=dt_in)

        z_super = torch.einsum("nd,grd->ngr", h_norm, w_down_t)

        h_top_chunks: list[Tensor] = []
        alpha_chunks: list[Tensor] = []
        chunk_sz = int(self.cfg.chunk_size)
        for start in range(0, n_rows, chunk_sz):
            end = min(start + chunk_sz, n_rows)
            idx_c = top_idx[start:end]
            elig_c = top_elig_bool[start:end]  # [B, K] bool (`#914 P0-03` sparse-era guard!)
            g_c = self._tool_to_super[idx_c]
            z_c = z_super[start:end]
            z_k = torch.gather(
                z_c, dim=1, index=g_c.unsqueeze(-1).expand(-1, -1, self.cfg.tool_rank)
            )
            # Zero z_k on ineligible tied slots so their params get EXACT 0.0 grad!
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
            w_up_k = w_up_t[g_c]

            base_act = F.silu(torch.einsum("bkr,bkrv->bkv", z_k, b_k) + bias_k)
            u_k = base_act * (1.0 + torch.tanh(sig_k) * e_gate_k) + sig_k * e_lin_k
            u_k = torch.where(elig_c.unsqueeze(-1), u_k, zero_dt)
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

        cons_out = self.consensus(h_top, prior_w, top_idx, ctx_safe)
        h_cons = cons_out["h_consensus"]
        w_prec = cons_out["w_prec"]
        v_tool = cons_out["v_tool"]

        weighted_a = (w_prec * spec_alphas_k).sum(dim=-1, keepdim=True)
        loo_a = (weighted_a - w_prec * spec_alphas_k) / (1.0 - w_prec).clamp_min(1e-4)
        grpo_loto_delta_k = torch.where(row_active.unsqueeze(-1), weighted_a - loo_a, zero_dt)

        dense_delta = self._compute_fm8_dense_gradient_bridge(
            h_norm=h_norm,
            z_super=z_super,
            sig_safe=sig_safe,
            aff_32=aff_32,
            elig_f=elig_f,
            row_active=row_active,
            pid=pid,
            w_up_t=w_up_t,
            basis_t=basis_t,
            bias_t=bias_t,
            emb_t=emb_t,
            gate_t=gate_t,
            gain_t=gain_t,
            probe_t=probe_t,
        )

        c_val = float(self.cfg.softcap_c)
        raw_delta = (h_cons + dense_delta) - h_safe
        capped_delta = smooth_softcap_dispersion_fp32(
            raw_delta, cap_c=c_val, use_triton=self.cfg.use_triton
        )
        trust = (c_val * c_val) / (c_val * c_val + v_tool.clamp_min(0.0))
        h_upd = h_safe + torch.tanh(self.beta_logit.to(dtype=dt_in)) * trust * capped_delta
        h_eff = torch.where(row_active.unsqueeze(-1), h_upd, h)

        # Sparse-era safe `routed_hits` (`#914 P0-03`): NEVER count tied ERA_ABSENT slots!
        routed_one_hot = F.one_hot(routed_idx, num_classes=NUM_ARSENAL_TOOLS).to(dtype=dt_in)
        routed_hits = (
            routed_one_hot.sum(dim=1)
            * routable_mask.to(dtype=dt_in)
            * row_active.to(dtype=dt_in).unsqueeze(-1)
        )
        routed_load_32 = routed_hits.sum(dim=0) / n_active_f
        eligible_frac_32 = elig_f.sum(dim=0) / n_active_f

        dom_probs_row = torch.softmax(dom_logits, dim=-1)
        routed_load_fm8 = torch.zeros((n_parts, NUM_ARSENAL_TOOLS), device=dev, dtype=dt_in)
        eligible_frac_fm8 = torch.zeros((n_parts, NUM_ARSENAL_TOOLS), device=dev, dtype=dt_in)
        dom_usage_fm8 = torch.zeros((n_parts, NUM_ARSENAL_DOMAINS), device=dev, dtype=dt_in)
        dom_valid_fm8 = torch.zeros(n_parts, device=dev, dtype=torch.bool)
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        routed_hits64 = routed_hits.to(dtype=torch.float64)
        elig_f64 = elig_f.to(dtype=torch.float64)
        churn_acc = zero64
        active_parts = zero64
        ema_buf = self._domain_ema.to(device=dev, dtype=torch.float64)
        for p_idx, code in enumerate(FM8_LEGAL_CODES):
            if pid is None:
                pm = row_active if p_idx == 0 else torch.zeros_like(row_active)
            else:
                pm = row_active & (pid == code)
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

    def _compute_fm8_dense_gradient_bridge(
        self,
        *,
        h_norm: Tensor,
        z_super: Tensor,
        sig_safe: Tensor,
        aff_32: Tensor,
        elig_f: Tensor,
        row_active: Tensor,
        pid: Tensor | None,
        w_up_t: Tensor,
        basis_t: Tensor,
        bias_t: Tensor,
        emb_t: Tensor,
        gate_t: Tensor,
        gain_t: Tensor,
        probe_t: Tensor,
    ) -> Tensor:
        """O(1)-memory FM-8 summary bridge preserving `dL/dtheta != 0` on all eligible tools."""
        n_rows, d_dim = int(h_norm.shape[0]), int(h_norm.shape[1])
        dev = h_norm.device
        dt_in = h_norm.dtype
        eps_b = float(self.cfg.dense_bridge_eps)
        if eps_b <= 0.0:
            return torch.zeros((n_rows, d_dim), device=dev, dtype=dt_in)

        g_idx = self._tool_to_super
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)

        def _summary_for_mask(pm: Tensor) -> Tensor:
            cnt = pm.to(dtype=torch.float64).sum().clamp_min(1.0)
            pm1 = pm.unsqueeze(-1)
            pm2 = pm.unsqueeze(-1).unsqueeze(-1)
            z_bar = (torch.where(pm2, z_super.to(torch.float64), zero64).sum(dim=0) / cnt).to(dt_in)
            sig_p64 = torch.where(pm1, sig_safe.to(torch.float64), zero64)
            aff_p64 = torch.where(pm1, (aff_32 * elig_f).to(torch.float64), zero64)
            p_bar = (aff_p64.sum(dim=0) / cnt).to(dt_in)
            s_aff_mean = (aff_p64 * sig_p64).sum(dim=0) / aff_p64.sum(dim=0).clamp_min(1e-6)
            s_rms = torch.sqrt((sig_p64 * sig_p64).sum(dim=0) / cnt + 1e-12)
            el_bar = (torch.where(pm1, elig_f.to(torch.float64), zero64).sum(dim=0) > 0.0).to(dt_in)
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
            return (eps_b / math.sqrt(float(NUM_ARSENAL_TOOLS))) * (w_m * h_m).sum(dim=0)

        mod = 1.0 + 0.1 * torch.tanh(h_norm)
        if pid is None:
            vec = _summary_for_mask(row_active)
            return torch.where(
                row_active.unsqueeze(-1), vec.unsqueeze(0) * mod, torch.zeros_like(h_norm)
            )

        out = torch.zeros((n_rows, d_dim), device=dev, dtype=dt_in)
        for code in FM8_LEGAL_CODES:
            pm = row_active & (pid == code)
            vec_p = _summary_for_mask(pm)
            out = torch.where(pm.unsqueeze(-1), vec_p.unsqueeze(0) * mod, out)
        return out

    @torch.no_grad()
    def post_step_maintenance(self, aux: Mapping[str, Tensor]) -> None:
        """Update per-FM-8 `_balance_bias [P, 32]` & `_domain_ema` strictly in `train()` (`G3`)."""
        if (not self.cfg.enabled) or (not self.training):
            return
        load_fm8 = aux.get("routed_load_fm8")
        elig_fm8 = aux.get("eligible_frac_fm8")
        dom_v = aux.get("domain_valid_fm8")
        if load_fm8 is not None and elig_fm8 is not None and dom_v is not None:
            dev_b = self._balance_bias.device
            ld = load_fm8.to(device=dev_b, dtype=torch.float32)
            el = elig_fm8.to(device=dev_b, dtype=torch.float32)
            pv = dom_v.to(device=dev_b, dtype=torch.bool).unsqueeze(-1)
            routable_elig = (el > 0.05) & (~self._shared_mask.to(device=dev_b).unsqueeze(0))
            n_routable = routable_elig.to(torch.float32).sum(dim=-1, keepdim=True).clamp_min(1.0)
            target = float(self.cfg.k_routed) / n_routable
            err = target - ld
            dz = float(self.cfg.balance_deadzone)
            step = torch.where(
                routable_elig & (err.abs() >= dz),
                torch.sign(err) * float(self.cfg.balance_lr),
                torch.zeros_like(err),
            )
            cap = float(self.cfg.balance_bias_cap)
            cand_bias = torch.clamp(self._balance_bias + step, -cap, cap)
            cand_bias = torch.where(routable_elig, cand_bias, torch.zeros_like(cand_bias))
            # Preserve empty/absent FM-8 partitions verbatim (`0-ULP` cross-partition isolation!).
            self._balance_bias.copy_(torch.where(pv, cand_bias, self._balance_bias))

        dom_u = aux.get("domain_usage_fm8")
        if dom_u is not None and dom_v is not None:
            alpha = float(self.cfg.domain_inertia_ema)
            du = dom_u.to(device=self._domain_ema.device, dtype=torch.float32)
            dv = dom_v.to(device=self._domain_ema.device, dtype=torch.bool).unsqueeze(-1)
            updated = alpha * self._domain_ema + (1.0 - alpha) * du
            self._domain_ema.copy_(torch.where(dv, updated, self._domain_ema))


# ---------------------------------------------------------------------------
# PIECE 4: `F4PrunedInnerToolboxGate`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4PrunedToolboxConfig:
    """Configuration for `F4PrunedInnerToolboxGate`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    ctx_dim: int = 12
    clean_tool_indices: tuple[int, ...] = CLEAN_INNER_TOOL_INDICES
    total_legacy_tools: int = 10
    k_loops: int = 3
    router_z_loss_weight: float = 1e-4

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0; got {self.hidden_dim}")
        if self.ctx_dim <= 0:
            raise ValueError(f"ctx_dim must be > 0; got {self.ctx_dim}")
        if len(self.clean_tool_indices) == 0:
            raise ValueError("clean_tool_indices must be non-empty")
        if self.k_loops <= 0:
            raise ValueError(f"k_loops must be > 0; got {self.k_loops}")


class F4PrunedInnerToolboxGate(nn.Module):
    """Prunes untrained-legacy-head inner `DifferentiableQuantToolbox` tools (`T3..T8`)."""

    def __init__(self, config: F4PrunedToolboxConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4PrunedToolboxConfig()
        self.bypass_legacy_head_monotonic_accept: bool = bool(self.cfg.enabled)
        self.n_clean = len(self.cfg.clean_tool_indices)
        if not self.cfg.enabled:
            self.pre_norm: _RMSNormFP32 | None = None
            self.post_norm: _RMSNormFP32 | None = None
            self.router: nn.Linear | None = None
            return
        self.pre_norm = _RMSNormFP32(self.cfg.hidden_dim)
        self.post_norm = _RMSNormFP32(self.cfg.hidden_dim)
        self.router = nn.Linear(
            self.cfg.hidden_dim + self.cfg.ctx_dim, self.n_clean, dtype=torch.float32
        )
        nn.init.normal_(self.router.weight, std=0.02)
        nn.init.zeros_(self.router.bias)
        mask_10 = torch.zeros(self.cfg.total_legacy_tools, dtype=torch.bool)
        for idx in self.cfg.clean_tool_indices:
            mask_10[int(idx)] = True
        self.register_buffer("_clean_mask_10", mask_10, persistent=False)

    def get_optimizer_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Explicit role-based parameter registry."""
        if (
            not self.cfg.enabled
            or self.router is None
            or self.pre_norm is None
            or self.post_norm is None
        ):
            return {"adamw_router_low_lr": [], "adamw_no_decay": []}
        return {
            "adamw_router_low_lr": [self.router.weight, self.router.bias],
            "adamw_no_decay": [self.pre_norm.weight, self.post_norm.weight],
        }

    def mask_legacy_10tool_logits(self, logits_10: Tensor) -> Tensor:
        """Drop-in mask for legacy 10-tool `ToolRouter` (`0-ULP` passthrough when OFF)."""
        validate_strict_fp32_fp64(logits_10, "logits_10")
        if int(logits_10.shape[-1]) != self.cfg.total_legacy_tools:
            raise ValueError(
                f"logits_10 last dim must be {self.cfg.total_legacy_tools}; "
                f"got {int(logits_10.shape[-1])}"
            )
        if not self.cfg.enabled:
            return logits_10
        m = self._clean_mask_10.to(device=logits_10.device)
        return torch.where(
            m,
            logits_10,
            torch.full((), float("-inf"), device=logits_10.device, dtype=logits_10.dtype),
        )

    def forward(
        self,
        h: Tensor,
        ctx: Tensor,
        tool_callables: Sequence[Callable[[Tensor, Tensor], Tensor]]
        | Mapping[int, Callable[[Tensor, Tensor], Tensor]],
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Execute ONLY clean inner tools `{T0, T1, T2, T9}` with `valid_mask` `0-ULP` isolation."""
        validate_strict_fp32_fp64(h, "h")
        validate_strict_fp32_fp64(ctx, "ctx")
        if h.ndim != 2 or int(h.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(f"h must be [N, {self.cfg.hidden_dim}]; got {tuple(h.shape)}")
        if (
            ctx.ndim != 2
            or int(ctx.shape[0]) != int(h.shape[0])
            or int(ctx.shape[1]) != self.cfg.ctx_dim
        ):
            raise ValueError(f"ctx must be [N, {self.cfg.ctx_dim}]; got {tuple(ctx.shape)}")

        n_rows = int(h.shape[0])
        dev = h.device
        dt_in = h.dtype
        if (
            not self.cfg.enabled
            or self.router is None
            or self.pre_norm is None
            or self.post_norm is None
        ):
            return {
                "h_out": h,
                "weights_4": torch.zeros((n_rows, self.n_clean), device=dev, dtype=dt_in),
                "weights_10": torch.zeros(
                    (n_rows, self.cfg.total_legacy_tools), device=dev, dtype=dt_in
                ),
                "router_z_loss": torch.zeros((), device=dev, dtype=dt_in),
            }

        if valid_mask is not None:
            vm = _validate_strict_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        else:
            vm = torch.ones(n_rows, device=dev, dtype=torch.bool)
        row_ok = vm & torch.isfinite(h).all(dim=-1) & torch.isfinite(ctx).all(dim=-1)
        zero_dt = torch.zeros((), device=dev, dtype=dt_in)

        h_safe = torch.where(row_ok.unsqueeze(-1), h, zero_dt)
        ctx_safe = torch.where(row_ok.unsqueeze(-1), ctx.to(dtype=dt_in), zero_dt)

        h_norm = self.pre_norm(h_safe)
        logits_4 = _linear_matched(torch.cat((h_norm, ctx_safe), dim=-1), self.router)
        w_4 = torch.softmax(logits_4, dim=-1)
        w_4 = torch.where(row_ok.unsqueeze(-1), w_4, zero_dt)

        lse = torch.logsumexp(logits_4, dim=-1)
        z_rows = torch.where(row_ok, lse * lse, zero_dt)
        router_z_loss = (
            self.cfg.router_z_loss_weight
            * z_rows.sum()
            / row_ok.to(dtype=dt_in).sum().clamp_min(1.0)
        )

        outs: list[Tensor] = []
        for idx in self.cfg.clean_tool_indices:
            fn = tool_callables[idx]
            y_t = fn(h_norm, ctx_safe)
            validate_strict_fp32_fp64(y_t, f"inner_tool_{idx}_out")
            outs.append(torch.where(row_ok.unsqueeze(-1), y_t.to(dtype=dt_in), zero_dt))
        stacked = torch.stack(outs, dim=1)
        fused = (w_4.unsqueeze(-1) * stacked).sum(dim=1)
        h_upd = h_safe + (1.0 / float(self.cfg.k_loops)) * self.post_norm(fused)
        h_out = torch.where(row_ok.unsqueeze(-1), h_upd, h)

        w_10 = torch.zeros((n_rows, self.cfg.total_legacy_tools), device=dev, dtype=dt_in)
        for pos, idx in enumerate(self.cfg.clean_tool_indices):
            w_10[:, idx] = w_4[:, pos]

        return {
            "h_out": h_out,
            "weights_4": w_4,
            "weights_10": w_10,
            "router_z_loss": router_z_loss,
        }


# ---------------------------------------------------------------------------
# PIECE 5: `F4ContractiveETD4RKCell`
# ---------------------------------------------------------------------------


def _etd4rk_phi_weights_fp64(
    inv_tau: Tensor,
    dt: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Exact Cox-Matthews ETD4RK `(e_full, e_half, half_q, w1, w2, w3)` in strict FP64."""
    c64 = inv_tau.to(dtype=torch.float64)
    dt64 = dt.to(device=c64.device, dtype=torch.float64)
    if dt64.ndim == 0:
        dt64 = dt64.reshape(1, 1)
    elif dt64.ndim == 1 and int(dt64.shape[0]) == int(c64.shape[0]):
        dt64 = dt64.unsqueeze(-1)
    z = c64 * dt64
    z_half = 0.5 * z
    e_full = torch.exp(-z)
    e_half = torch.exp(-z_half)

    small_h = z_half < 1e-2
    zh_safe = torch.where(small_h, torch.ones_like(z_half), z_half)
    phi1_h_exact = -torch.expm1(-zh_safe) / zh_safe
    phi1_h_taylor = 1.0 - z_half * (
        0.5 - z_half * (1.0 / 6.0 - z_half * (1.0 / 24.0 - z_half / 120.0))
    )
    phi1_h = torch.where(small_h, phi1_h_taylor, phi1_h_exact)
    half_q = 0.5 * dt64 * phi1_h

    small = z < 0.05
    z_safe = torch.where(small, torch.ones_like(z), z)
    z3 = z_safe * z_safe * z_safe
    e_safe = torch.exp(-z_safe)

    w1_ex = (4.0 - z_safe - e_safe * (4.0 + 3.0 * z_safe + z_safe * z_safe)) / z3
    w2_ex = 2.0 * (e_safe * (2.0 + z_safe) - 2.0 + z_safe) / z3
    w3_ex = (4.0 - 3.0 * z_safe + z_safe * z_safe - e_safe * (4.0 + z_safe)) / z3

    z2 = z * z
    w1_tay = (
        (1.0 / 6.0)
        - z * (1.0 / 6.0)
        + z2 * (3.0 / 40.0)
        - (z2 * z) * (1.0 / 45.0)
        + (z2 * z2) * (5.0 / 1008.0)
    )
    w2_tay = (
        (1.0 / 3.0)
        - z * (1.0 / 6.0)
        + z2 * (1.0 / 20.0)
        - (z2 * z) * (1.0 / 90.0)
        + (z2 * z2) * (1.0 / 504.0)
    )
    w3_tay = (
        (1.0 / 6.0) - z2 * (1.0 / 120.0) + (z2 * z) * (1.0 / 360.0) - (z2 * z2) * (1.0 / 1680.0)
    )

    w1 = torch.where(small, w1_tay, w1_ex)
    w2 = torch.where(small, w2_tay, w2_ex)
    w3 = torch.where(small, w3_tay, w3_ex)
    return e_full, e_half, half_q, w1, w2, w3


@dataclass(frozen=True)
class F4ContractiveETD4RKConfig:
    """Configuration for `F4ContractiveETD4RKCell`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    drive_dim: int = 128
    n_substeps: int = 1
    tau_min: float = 1.0
    tau_max: float = 5.0
    lipschitz_cap: float = 0.90 / _SQRT3
    phi_softcap_c: float = 2.0
    out_softcap_c: float = 3.0
    skip_mix: float = 0.35
    highway_lambda: float = 0.70
    use_mhc_lite: bool = False
    use_triton: bool = False

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0 or (self.hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be even > 0; got {self.hidden_dim}")
        if self.drive_dim <= 0:
            raise ValueError(f"drive_dim must be > 0; got {self.drive_dim}")
        if self.n_substeps <= 0:
            raise ValueError(f"n_substeps must be > 0; got {self.n_substeps}")
        if not (0.0 < self.tau_min < self.tau_max):
            raise ValueError(f"require 0 < tau_min < tau_max; got {self.tau_min}, {self.tau_max}")
        # Exact closed-form Euclidean contraction bound (`mu_2(-D + D*M) < 0` for all
        # `||M||_2 <= L` and `tau in [tau_min, tau_max]`):
        # `L < 2 * sqrt(tau_min * tau_max) / (tau_min + tau_max)`.
        max_certified_cap = (
            2.0 * math.sqrt(self.tau_min * self.tau_max) / (self.tau_min + self.tau_max)
        )
        if not (0.0 < self.lipschitz_cap < max_certified_cap):
            raise ValueError(
                f"lipschitz_cap must lie in (0, {max_certified_cap:.6f}) for strict contraction "
                f"with tau in [{self.tau_min}, {self.tau_max}]; got {self.lipschitz_cap}"
            )
        if not (0.0 <= self.skip_mix <= 0.5):
            raise ValueError(f"skip_mix must be in [0, 0.5]; got {self.skip_mix}")
        if not (0.0 < self.highway_lambda <= 1.0):
            raise ValueError(f"highway_lambda must be in (0, 1]; got {self.highway_lambda}")


class F4ContractiveETD4RKCell(nn.Module):
    """Globally contractive `ETD4RK(1)` Liquid ODE Cell with `SmoothSoftCap-GroupSort-2`."""

    def __init__(self, config: F4ContractiveETD4RKConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4ContractiveETD4RKConfig()
        if not self.cfg.enabled:
            self.mhc_logits: nn.Parameter | None = None
            return
        d_dim = self.cfg.hidden_dim
        u_dim = self.cfg.drive_dim

        self.drive_norm = _RMSNormFP32(u_dim)
        self.drive_proj = _SpectralBoundedLinear(u_dim, d_dim, bias=True, max_sigma=1.0)
        self.tau_proj = nn.Linear(u_dim, d_dim, bias=True, dtype=torch.float32)
        nn.init.normal_(self.tau_proj.weight, std=0.02)
        nn.init.zeros_(self.tau_proj.bias)

        self.sn_in = _SpectralBoundedLinear(d_dim, d_dim, bias=True, max_sigma=1.0)
        self.sn_out = _SpectralBoundedLinear(d_dim, d_dim, bias=True, max_sigma=1.0)
        self.sn_skip = _SpectralBoundedLinear(d_dim, d_dim, bias=False, max_sigma=1.0)

        if self.cfg.use_mhc_lite:
            self.mhc_logits = nn.Parameter(
                torch.tensor([[0.85, 0.0], [0.0, 0.85]], dtype=torch.float32)
            )
        else:
            self.mhc_logits = None

    def get_optimizer_param_groups(self) -> dict[str, list[nn.Parameter]]:
        """Explicit role-based parameter registry (`_SpectralBoundedLinear` off 5x Muon)."""
        if not self.cfg.enabled:
            return {"adamw_spectral": [], "adamw_no_decay": []}
        no_decay: list[nn.Parameter] = [
            self.drive_norm.weight,
            self.tau_proj.bias,
        ]
        for lin in (self.drive_proj, self.sn_in, self.sn_out):
            if lin.bias is not None:
                no_decay.append(lin.bias)
        if self.mhc_logits is not None:
            no_decay.append(self.mhc_logits)
        return {
            "adamw_spectral": [
                self.drive_proj.weight,
                self.sn_in.weight,
                self.sn_out.weight,
                self.sn_skip.weight,
                self.tau_proj.weight,
            ],
            "adamw_no_decay": no_decay,
        }

    def mhc_lite_matrix(self) -> Tensor:
        """Exact closed-form `2x2` doubly-stochastic Birkhoff matrix (`||H||_2 == 1.0`)."""
        if self.mhc_logits is None:
            lam = float(self.cfg.highway_lambda)
            dev = self.drive_norm.weight.device if self.cfg.enabled else torch.device("cpu")
            return torch.tensor(
                [[lam, 1.0 - lam], [1.0 - lam, lam]], device=dev, dtype=torch.float32
            )
        a = self.mhc_logits
        p = torch.sigmoid(0.5 * (a[0, 0] + a[1, 1] - a[0, 1] - a[1, 0]))
        q = 1.0 - p
        return torch.stack((torch.stack((p, q)), torch.stack((q, p))), dim=0)

    def eval_phi(self, h: Tensor, u_proj: Tensor) -> Tensor:
        """Evaluate globally bounded, globally contractive `SmoothSoftCap-GroupSort-2` RHS `phi`."""
        z = self.sn_in(h) + u_proj
        g_cap = groupsort2_smooth_softcap_fp32(
            z, cap_c=self.cfg.phi_softcap_c, cap_scale=1.0, use_triton=self.cfg.use_triton
        )
        main = self.sn_out(g_cap)
        h_cap = smooth_softcap_dispersion_fp32(
            h, cap_c=self.cfg.phi_softcap_c, use_triton=self.cfg.use_triton
        )
        skip = self.sn_skip(h_cap)
        s = float(self.cfg.skip_mix)
        return float(self.cfg.lipschitz_cap) * ((1.0 - s) * main + s * skip)

    def forward(
        self,
        h: Tensor,
        u_drive: Tensor,
        *,
        dt: float | Tensor = 1.0 / 3.0,
        sigma_dds: Tensor | None = None,
        highway_x0: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Integrate one Liquid ODE loop step via `ETD4RK(n_substeps)`."""
        validate_strict_fp32_fp64(h, "h")
        validate_strict_fp32_fp64(u_drive, "u_drive")
        if h.ndim != 2 or int(h.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(f"h must be [N, {self.cfg.hidden_dim}]; got {tuple(h.shape)}")
        if (
            u_drive.ndim != 2
            or int(u_drive.shape[0]) != int(h.shape[0])
            or int(u_drive.shape[1]) != self.cfg.drive_dim
        ):
            raise ValueError(
                f"u_drive must be [N, {self.cfg.drive_dim}]; got {tuple(u_drive.shape)}"
            )
        if highway_x0 is not None:
            validate_strict_fp32_fp64(highway_x0, "highway_x0")
            if highway_x0.shape != h.shape:
                raise ValueError(f"highway_x0 must match h shape {tuple(h.shape)}")

        n_rows = int(h.shape[0])
        dev = h.device
        dt_in = h.dtype
        if not self.cfg.enabled:
            return {
                "h_next": h,
                "anchor_next": highway_x0 if highway_x0 is not None else h,
                "tau": torch.ones_like(h),
                "dt_eff": torch.zeros((), device=dev, dtype=dt_in),
            }

        if valid_mask is not None:
            vm = _validate_strict_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        else:
            vm = torch.ones(n_rows, device=dev, dtype=torch.bool)
        row_ok = vm & torch.isfinite(h).all(dim=-1) & torch.isfinite(u_drive).all(dim=-1)
        if highway_x0 is not None:
            row_ok = row_ok & torch.isfinite(highway_x0).all(dim=-1)
        zero_dt = torch.zeros((), device=dev, dtype=dt_in)

        h_safe = torch.where(row_ok.unsqueeze(-1), h, zero_dt)
        u_safe = torch.where(row_ok.unsqueeze(-1), u_drive.to(dtype=dt_in), zero_dt)
        x0_safe = (
            torch.where(row_ok.unsqueeze(-1), highway_x0.to(dtype=dt_in), zero_dt)
            if highway_x0 is not None
            else None
        )

        u_norm = smooth_softcap_dispersion_fp32(
            self.drive_norm(u_safe), cap_c=self.cfg.out_softcap_c, use_triton=self.cfg.use_triton
        )
        u_proj = self.drive_proj(u_norm)
        tau = self.cfg.tau_min + (self.cfg.tau_max - self.cfg.tau_min) * torch.sigmoid(
            _linear_matched(u_norm, self.tau_proj)
        )
        inv_tau = 1.0 / tau

        # `G4`: Normalize BOTH `dt` and `sigma_dds` strictly to `[1, 1]` or `[N, 1]` so
        # `dt[N, 1] * sigma_dds[N]` NEVER broadcasts quadratically to `[N, N]` (even at `N == D`)!
        if isinstance(dt, Tensor):
            dt_t = _normalize_scalar_or_col_tensor(dt, n_rows, "dt", device=dev, dtype=dt_in)
            dt_t = torch.where(torch.isfinite(dt_t) & (dt_t >= 0.0), dt_t, zero_dt)
        else:
            if not math.isfinite(float(dt)) or float(dt) < 0.0:
                raise ValueError(f"dt must be finite >= 0; got {dt!r}")
            dt_t = torch.full((1, 1), float(dt), device=dev, dtype=dt_in)

        # `#914 H8`: sanitize non-finite or <= 0 `sigma_dds` to nominal 0.018 (zero NaN leak!)
        if sigma_dds is not None:
            s_raw = _normalize_scalar_or_col_tensor(
                sigma_dds, n_rows, "sigma_dds", device=dev, dtype=dt_in
            )
            s_safe = torch.where(
                torch.isfinite(s_raw) & (s_raw > 0.0),
                s_raw,
                torch.full_like(s_raw, 0.018),
            )
            dds_scale = torch.clamp(s_safe / 0.018, 0.5, 2.0)
            dt_eff = torch.minimum(dt_t * dds_scale, torch.full_like(dt_t * dds_scale, 2.5))
        else:
            dt_eff = torch.minimum(dt_t, torch.full_like(dt_t, 2.5))

        dt_sub = dt_eff / float(self.cfg.n_substeps)
        use_triton_k1a = bool(self.cfg.use_triton and h.is_cuda and dt_in == torch.float32)
        tk = _load_optional_triton_kernels() if use_triton_k1a else None
        has_k1a = bool(
            tk is not None
            and hasattr(tk, "fused_etd4rk_phi_weights_fp32")
            and hasattr(tk, "fused_etd4rk_stage_combine_fp32")
        )

        h_cur = h_safe
        if has_k1a:
            e_full, e_half, half_q, w1, w2, w3 = tk.fused_etd4rk_phi_weights_fp32(
                inv_tau, dt_sub, use_triton=True
            )
            e_half_f, half_q_f = e_half, half_q
        else:
            e_full, e_half, half_q, w1, w2, w3 = _etd4rk_phi_weights_fp64(inv_tau, dt_sub)
            e_half_f = e_half.to(dtype=dt_in)
            half_q_f = half_q.to(dtype=dt_in)

        for _ in range(self.cfg.n_substeps):
            na = inv_tau * self.eval_phi(h_cur, u_proj)
            st_a = e_half_f * h_cur + half_q_f * na
            nb = inv_tau * self.eval_phi(st_a, u_proj)
            st_b = e_half_f * h_cur + half_q_f * nb
            nc = inv_tau * self.eval_phi(st_b, u_proj)
            st_c = e_half_f * st_a + half_q_f * (2.0 * nc - na)
            nd = inv_tau * self.eval_phi(st_c, u_proj)

            if has_k1a:
                h_cur = tk.fused_etd4rk_stage_combine_fp32(
                    h_cur,
                    inv_tau,
                    dt_sub,
                    na,
                    nb,
                    nc,
                    nd,
                    highway_x0=None,
                    highway_lambda=1.0,
                    use_triton=True,
                )
            else:
                dt64 = dt_sub.to(device=dev, dtype=torch.float64)
                if dt64.ndim == 1 and int(dt64.shape[0]) == n_rows:
                    dt64 = dt64.unsqueeze(-1)
                h_cur64 = e_full * h_cur.to(torch.float64) + dt64 * (
                    w1 * na.to(torch.float64)
                    + w2 * (nb.to(torch.float64) + nc.to(torch.float64))
                    + w3 * nd.to(torch.float64)
                )
                h_cur = h_cur64.to(dtype=dt_in)

        anchor_out = x0_safe if x0_safe is not None else h_safe
        if x0_safe is not None:
            if self.cfg.use_mhc_lite:
                h_mat = self.mhc_lite_matrix().to(dtype=dt_in)
                h_upd = h_mat[0, 0] * h_cur + h_mat[0, 1] * x0_safe
                anchor_out = h_mat[1, 0] * h_cur + h_mat[1, 1] * x0_safe
            else:
                lam = float(self.cfg.highway_lambda)
                h_upd = (1.0 - lam) * x0_safe + lam * h_cur
        else:
            h_upd = h_cur

        h_upd = smooth_softcap_dispersion_fp32(
            h_upd, cap_c=self.cfg.out_softcap_c, use_triton=self.cfg.use_triton
        )
        h_next = torch.where(row_ok.unsqueeze(-1), h_upd, h)
        anchor_orig = highway_x0 if highway_x0 is not None else h
        anchor_next = torch.where(row_ok.unsqueeze(-1), anchor_out, anchor_orig)
        return {
            "h_next": h_next,
            "anchor_next": anchor_next,
            "tau": tau,
            "dt_eff": dt_eff,
        }


# ---------------------------------------------------------------------------
# End-to-End Standalone F4 Composer (`F4Wave3DBreakthroughBlock`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Wave3DBlockConfig:
    """Configuration for end-to-end standalone `F4Wave3DBreakthroughBlock`."""

    enabled: bool = True
    family: str = CANONICAL_FAMILY
    hidden_dim: int = 128
    ctx_dim: int = 12
    k_loops: int = 2
    n_substeps: int = 1
    tool_rank: int = 16
    k_routed: int = 6
    chunk_size: int = 256
    use_mhc_lite: bool = False
    use_triton: bool = False
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        validate_f4_standalone_family(self.family)
        if self.hidden_dim <= 0 or (self.hidden_dim % 2) != 0:
            raise ValueError(f"hidden_dim must be even > 0; got {self.hidden_dim}")
        if self.ctx_dim <= 0:
            raise ValueError(f"ctx_dim must be > 0; got {self.ctx_dim}")
        if self.k_loops <= 0:
            raise ValueError(f"k_loops must be > 0; got {self.k_loops}")


class F4Wave3DBreakthroughBlock(nn.Module):
    """Standalone `F4` end-to-end composer uniting all 5 locked `BUILD_NOW` pieces.

    Round-2 guarantees (`#914` + `#930`):
    - `enabled=False`: `0` allocated params/buffers, `0` RNG drift, still validates `#1934` dtypes,
      and returns exact `0-ULP` passthrough `h0`.
    - `get_optimizer_param_groups()`: exact `AS6-08` split (`f4_muon_2d` strictly 2-D with
      `lr = base_lr * muon_lr_scale`, `wd = wd / muon_lr_scale`, `muon_lr_scale = 1.0`;
      `f4_adamw_3d_and_spectral` for 3-D tool banks & ODE spectral weights; `f4_routers_low_lr`;
      `f4_no_decay` incl. spherical `cluster_anchors`, all biases, and norms).
    """

    def __init__(self, config: F4Wave3DBlockConfig | None = None) -> None:
        super().__init__()
        self.cfg = config if config is not None else F4Wave3DBlockConfig()
        if not self.cfg.enabled:
            self.inner_gate: F4PrunedInnerToolboxGate | None = None
            self.clean_inner_projs: nn.ModuleList | None = None
            self.ode_cell: F4ContractiveETD4RKCell | None = None
            self.signal_bank: F4CleanCausal26ToolArsenalBank | None = None
            self.arsenal_mlp: F4FourSuperDomainSwiGLUToolMLP | None = None
            return

        d_dim = self.cfg.hidden_dim
        c_dim = self.cfg.ctx_dim

        self.inner_gate = F4PrunedInnerToolboxGate(
            F4PrunedToolboxConfig(
                enabled=True,
                family=self.cfg.family,
                hidden_dim=d_dim,
                ctx_dim=c_dim,
                k_loops=self.cfg.k_loops,
            )
        )
        self.clean_inner_projs = nn.ModuleList(
            [nn.Linear(d_dim, d_dim, bias=True, dtype=torch.float32) for _ in range(4)]
        )
        for lin in self.clean_inner_projs:
            nn.init.orthogonal_(lin.weight)
            with torch.no_grad():
                lin.weight.mul_(0.35)
            nn.init.zeros_(lin.bias)

        self.ode_cell = F4ContractiveETD4RKCell(
            F4ContractiveETD4RKConfig(
                enabled=True,
                family=self.cfg.family,
                hidden_dim=d_dim,
                drive_dim=d_dim,
                n_substeps=self.cfg.n_substeps,
                use_mhc_lite=self.cfg.use_mhc_lite,
                use_triton=self.cfg.use_triton,
            )
        )
        self.signal_bank = F4CleanCausal26ToolArsenalBank(
            F4Clean26ToolConfig(
                enabled=True,
                family=self.cfg.family,
                hidden_dim=d_dim,
                unknown_fm8_policy=self.cfg.unknown_fm8_policy,
            )
        )
        self.arsenal_mlp = F4FourSuperDomainSwiGLUToolMLP(
            F4SuperDomainMLPConfig(
                enabled=True,
                family=self.cfg.family,
                hidden_dim=d_dim,
                ctx_dim=c_dim,
                tool_rank=self.cfg.tool_rank,
                k_routed=self.cfg.k_routed,
                chunk_size=self.cfg.chunk_size,
                use_triton=self.cfg.use_triton,
                unknown_fm8_policy=self.cfg.unknown_fm8_policy,
            )
        )

    def get_optimizer_param_groups(
        self,
        *,
        base_lr: float = 3e-4,
        weight_decay: float = 1e-4,
        muon_lr_scale: float = 5.0,
        router_lr_scale: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Build `AS6-08` explicit role-separated optimizer groups (strictly 2D Muon)."""
        if (
            not self.cfg.enabled
            or self.inner_gate is None
            or self.clean_inner_projs is None
            or self.ode_cell is None
            or self.signal_bank is None
            or self.arsenal_mlp is None
        ):
            return []
        if muon_lr_scale <= 0.0 or base_lr <= 0.0 or router_lr_scale <= 0.0 or weight_decay < 0.0:
            raise ValueError("Invalid optimizer scale / lr / weight_decay")

        inner_g = self.inner_gate.get_optimizer_param_groups()
        ode_g = self.ode_cell.get_optimizer_param_groups()
        ars_g = self.arsenal_mlp.get_optimizer_param_groups()

        anc = self.signal_bank.cluster_anchors
        dproj = self.signal_bank.disp_proj
        if anc is None or dproj is None:
            raise RuntimeError("signal_bank enabled without parameters")

        muon_2d = [
            p
            for p in ([lin.weight for lin in self.clean_inner_projs] + [dproj.weight])
            if p.requires_grad
        ]
        adamw_3d_spec = [
            p for p in (ars_g["adamw_3d_tool_banks"] + ode_g["adamw_spectral"]) if p.requires_grad
        ]
        routers_low_lr = [
            p
            for p in (inner_g["adamw_router_low_lr"] + ars_g["adamw_router_low_lr"])
            if p.requires_grad
        ]
        no_decay = [
            p
            for p in (
                inner_g["adamw_no_decay"]
                + ode_g["adamw_no_decay"]
                + ars_g["adamw_no_decay"]
                + [lin.bias for lin in self.clean_inner_projs]
                + [anc]  # Spherical L2-normalized anchors off Muon & zero WD (`#930 P0-03`)!
            )
            if p.requires_grad
        ]
        groups: list[dict[str, Any]] = []
        if muon_2d:
            groups.append(
                {
                    "name": "f4_muon_2d",
                    "params": muon_2d,
                    "lr": float(base_lr) * float(muon_lr_scale),
                    "weight_decay": float(weight_decay) / float(muon_lr_scale),
                    "use_muon": True,
                    "muon_lr_scale": 1.0,
                }
            )
        if adamw_3d_spec:
            groups.append(
                {
                    "name": "f4_adamw_3d_and_spectral",
                    "params": adamw_3d_spec,
                    "lr": float(base_lr),
                    "weight_decay": float(weight_decay),
                    "use_muon": False,
                }
            )
        if routers_low_lr:
            groups.append(
                {
                    "name": "f4_routers_low_lr",
                    "params": routers_low_lr,
                    "lr": float(base_lr) * float(router_lr_scale),
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        if no_decay:
            groups.append(
                {
                    "name": "f4_no_decay",
                    "params": no_decay,
                    "lr": float(base_lr),
                    "weight_decay": 0.0,
                    "use_muon": False,
                }
            )
        return groups

    def forward(
        self,
        h0: Tensor,
        prices: Tensor,
        ctx: Tensor,
        *,
        adv_usd: Tensor | None = None,
        cost_2x: Tensor | None = None,
        charts: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        physics_v4: Tensor | None = None,
        macro: Tensor | None = None,
        sigma_dds: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        unknown_fm8_policy: Literal["mask", "auto", "raise"] | None = None,
    ) -> dict[str, Tensor]:
        """Run complete standalone `F4` Wave 3D pipeline (`0-ULP` OFF & `0-ULP` inactive rows)."""
        # `#914 H7` + `NEW-P0-F4-A`: Validate strict IEEE FP32/FP64 & exact 2D shapes BEFORE
        # OFF early return and BEFORE `row_active` (kills `(N, 1, 16) -> (N, N)` quadratic OOM!).
        validate_strict_fp32_fp64(h0, "h0")
        validate_strict_fp32_fp64(prices, "prices")
        validate_strict_fp32_fp64(ctx, "ctx")
        if h0.ndim != 2 or int(h0.shape[1]) != int(self.cfg.hidden_dim):
            raise ValueError(
                f"INVALID_2D_SHAPE: h0 must be 2D [N, {int(self.cfg.hidden_dim)}]; "
                f"got {tuple(h0.shape)}"
            )
        n_rows = int(h0.shape[0])
        _validate_strict_2d_rows(prices, n_rows, "prices", min_cols=16)
        if (
            ctx.ndim != 2
            or int(ctx.shape[0]) != n_rows
            or int(ctx.shape[1]) != int(self.cfg.ctx_dim)
        ):
            raise ValueError(
                f"INVALID_2D_SHAPE: ctx must be 2D [{n_rows}, {int(self.cfg.ctx_dim)}]; "
                f"got {tuple(ctx.shape)}"
            )

        dt_in = h0.dtype
        dev = h0.device
        if (
            not self.cfg.enabled
            or self.inner_gate is None
            or self.clean_inner_projs is None
            or self.ode_cell is None
            or self.signal_bank is None
            or self.arsenal_mlp is None
        ):
            return {
                "h_eff": h0,
                "router_z_loss": torch.zeros((), device=dev, dtype=dt_in),
                "domain_churn_reg": torch.zeros((), device=dev, dtype=dt_in),
            }

        pol = unknown_fm8_policy if unknown_fm8_policy is not None else self.cfg.unknown_fm8_policy
        row_valid, _ = _legal_fm8_row_mask(
            n_rows, dev, fm8_partition_ids, valid_mask, unknown_fm8_policy=pol
        )
        row_active = (
            row_valid
            & torch.isfinite(h0).all(dim=-1)
            & torch.isfinite(prices[:, :16]).all(dim=-1)
            & torch.isfinite(ctx).all(dim=-1)
        )

        projs = self.clean_inner_projs
        tool_map: dict[int, Callable[[Tensor, Tensor], Tensor]] = {
            CLEAN_INNER_TOOL_INDICES[i]: (lambda x, _c, m=projs[i]: F.silu(_linear_matched(x, m)))
            for i in range(4)
        }

        h_cur = h0
        anchor = h0
        z_loss_total = torch.zeros((), device=dev, dtype=dt_in)
        dt_step = 1.0 / float(self.cfg.k_loops)

        for _ in range(self.cfg.k_loops):
            gate_out = self.inner_gate(h_cur, ctx, tool_map, valid_mask=row_active)
            z_loss_total = z_loss_total + gate_out["router_z_loss"]
            ode_out = self.ode_cell(
                h_cur,
                gate_out["h_out"],
                dt=dt_step,
                sigma_dds=sigma_dds,
                highway_x0=anchor,
                valid_mask=row_active,
            )
            h_cur = ode_out["h_next"]
            anchor = ode_out["anchor_next"]

        bank_out = self.signal_bank(
            prices,
            h_cur,
            adv_usd=adv_usd,
            cost_2x=cost_2x,
            charts=charts,
            rmt_loadings=rmt_loadings,
            physics_v4=physics_v4,
            macro=macro,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=row_active,
            unknown_fm8_policy=pol,
        )
        ars_out = self.arsenal_mlp(
            h_cur,
            bank_out["sig_32"],
            bank_out["eligible_mask"],
            ctx,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=row_active,
            unknown_fm8_policy=pol,
        )
        # Strict 0-ULP passthrough of original h0 on inactive/halted rows (`#930 P0-02`)!
        h_eff_final = torch.where(row_active.unsqueeze(-1), ars_out["h_eff"], h0)
        return {
            **ars_out,
            "h_eff": h_eff_final,
            "sig_32": bank_out["sig_32"],
            "eligible_mask": bank_out["eligible_mask"],
            "active_mask_32": bank_out["active_mask_32"],
            "router_z_loss": z_loss_total + ars_out["router_z_loss"],
        }

    @torch.no_grad()
    def post_step_maintenance(self, aux: Mapping[str, Tensor]) -> None:
        """Delegate post-step aux-free bias & FM-8 domain EMA maintenance cleanly."""
        if self.cfg.enabled and self.arsenal_mlp is not None:
            self.arsenal_mlp.post_step_maintenance(aux)
