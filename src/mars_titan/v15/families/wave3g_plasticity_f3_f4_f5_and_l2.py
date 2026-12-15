#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3G Standalone Plasticity, `L // 2` & `BRO` RL Critic (`F3`, `F4`, `F5`).

Strictly additive, standalone per-family (`#419` — ZERO cross-family imports, parameters, buffers,
or state sharing) Wave 3G plasticity and architectural upgrades grounded directly in `#1393` and
`#1395` with ZERO edits to `/home/gonzalo/mars-titan` or any frozen Wave 3C/3D/3E/3F/4/4B file:

  - **Standalone `F3` (`F3L2TwoPassPlasticityModule`, `G1-DiffAttn`, `SwiGLU-MoE`):**
    1. Gonzalo's canonical `L // 2` 2-pass financial self-encoding recurrence: heavy Q/K/V/O
       projections and SwiGLU expert banks (`w_gate, w_up, w_down`) are 100% SHARED across
       Pass 1 and Pass 2 (`+0 B` heavy VRAM, identical `data_ptr()`), driven by INDEPENDENT
       per-pass FP64 `QK-Norm`, per-pass `Post-SDPA G1` sigmoid gates, per-pass `RMSNorm`s,
       per-pass MoE routers + FM-8 Aux-Loss-Free `_balance_bias`, contractive `KM-FPR` bridge
       (`alpha_km in (0.15, 0.85)`), and an exact Single-Zero `pass2_gate` (`0.0` step-0 diff,
       live step-1 gradient!).
    2. Sink-Free `G1-DiffAttn` (`QK-Norm` + Differential cancellation + `Post-SDPA G1` gate)
       with exact `0-ULP` FM-8 partition isolation and both `O(N)` landmark (`n_landmarks > 0`)
       and exact pairwise (`n_landmarks == 0`) modes.
    3. Post-step Zero-Shock Dead-Expert Revival (`w_down[e] = 0`, router isolated -> exact `0-ULP`!)
       and Zero-Shock SwiGLU `ReDo` (`Pre-LN`, `w_down[e, :, j] = 0`, optional DC bias absorption,
       surgical optimizer-slice reset) + one-sided Router-Entropy Floor + Parseval & `L2-Init`
       (strictly excluding readout heads!).

  - **Standalone `F4` (`F4Wave3GPlasticityBlock`, `Bounded-tau ETD`, `Eligible 32-Tool Bank`):**
    1. Bounded liquid time-constant plasticity: `z_eff = c_tau * tanh(tau_proj(u_norm) / c_tau)`
       (`c_tau = 3.0`) + `L2-Init` on `tau_proj` (`0.0%` `|z| > 5` saturation), preserving the
       certified Euclidean contraction bound `L < 2*sqrt(tau_min*tau_max)/(tau_min+tau_max)`
       inside an unconditionally A-stable ETD-Liquid step with 5-step FP64 repeated-Gram spectral
       normalization (`0` cuSOLVER) and optional causal depth-2 Lévy-area / Lie-bracket control.
    2. Eligibility-Conditioned Zero-Shock 32-Tool Revival (`tool_out_gain[m] = 0.0`, router
       isolated -> exact `0-ULP`!) with guaranteed **`0-ULP` `ERA_ABSENT` immunity** (tools with
       `eligible_frac < 0.05` are never mutated in weights, gains, biases, ages, or optimizer state)
       + optional `L // 2` 2-pass shared-tool / independent-router refinement.
    3. FM-8-isolated FP64 Gram participation-ratio rank floor + Parseval orthogonality loss.

  - **Standalone `F5` (`QR TabM`, `BRO Pre-LN Critic`, `EWC Handoff Shrink-and-Perturb`):**
    1. Immutable FP64 QR-orthogonal simplex anchors (`r1_0, r_skip_0`, exact `-1/(K-1)` off-diag
       cosine) with Kumar (2024) `L2-Init` strictly excluding readout `w2` (`0.05/sqrt(H)` init,
       `Dropout(0.20)` with `0-ULP` eval parity, zero-anchored WD on `w2`) + Zero-Shock `TabM`
       `h1` `ReDo` (`w2[:, :, j] = 0` -> exact `0-ULP` across all `K` members and `O` horizons!).
    2. Deep RL `BRO Pre-LN` Residual Skip Critic (`E=5` EDAC/PBRL-ready Q-critics) permanently
       blocking BOTH Falsified Traps (`#1395`):
       - Trap #1 blocked: `FP64LayerNorm` sits strictly BEFORE `w2` (`Pre-LN`), NEVER between `w2`
         and `w_out` -> exact **`0.000000e+00` (`0-ULP`)** critic `ReDo`!
       - Trap #2 blocked: explicit linear radial skip `xa @ q_skip` preserves exact radial scale!
    3. Diagonal-Fisher EWC-guarded Stage-Handoff `Shrink-and-Perturb` (strictly restricted to
       coarse stage transitions `pretrain -> sft`, `sft -> rl`, `pretrain -> rl` with Mode-A day
       seal; mid-regime destructive resets fail closed!).

Hard Guarantees:
  - Strict `enabled=False` `0-ULP` OFF parity (`0` params, `0` buffers, `0` RNG draws, `0` edits;
    `.remove()` restores exact `0-ULP` pre-attach outputs preserving `-0.0` `0x80000000`).
  - Strict IEEE-754 FP32/FP64 (`#1934` — rejects FP16/BF16/FP8 fail-closed even when OFF).
  - Zero bare `assert`s, zero `scatter_add_`, zero hot-loop host syncs, strict Mode-A day seals.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# ---------------------------------------------------------------------------
# Section 0: Canonical Constants, `#419`/`#1934`/Mode-A Seals & Core Plasticity
# ---------------------------------------------------------------------------

CANONICAL_FAMILIES: tuple[str, ...] = ("F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_DEFAULT_US_CODE: int = 17
FM8_PADDING_CODE: int = -1

MODE_A_MIN_DAY: int = -16071
MODE_A_MAX_DAY: int = 18627
RESERVE_START_DAY: int = 13149
RESERVE_END_DAY: int = 14609
MODE_B_START_DAY: int = 19723

ALLOWED_HANDOFF_TRANSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("pretrain", "sft"),
        ("sft", "rl"),
        ("pretrain", "rl"),
    }
)
_ALLOWED_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float32, torch.float64})
_SF_PRIMAL_SYNC_KEYS: tuple[str, ...] = ("z", "x", "x_polyak", "y_train_backup")
_TORCH_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
)
_FORBIDDEN_L2_INIT_READOUT_TOKENS: tuple[str, ...] = (
    "w_head",
    "head_a",
    "head_b",
    "fp_head",
    "readout",
    "w_out",
    "q_out",
    "q_skip",
    "w_skip",
    "tabm_head",
    "tabm_w2",
    "tabm.w2",
)


def _is_readout_param_name(name: str) -> bool:
    """Detect readout/skip-readout parameter names forbidden from L2-Init & EWC noise."""
    low_n = name.lower()
    if low_n == "w2" or (low_n.endswith(".w2") and "hidden" not in low_n):
        return True
    return any(tok in low_n for tok in _FORBIDDEN_L2_INIT_READOUT_TOKENS)


def validate_wave3g_f345_family(family: str) -> Literal["F3", "F4", "F5"]:
    """Validate strictly standalone family identity (`F3`, `F4`, or `F5` ONLY `#419`)."""
    if not isinstance(family, str):
        raise TypeError(f"STANDALONE_FAMILY_ERROR: expected str, got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise ValueError(
            f"STANDALONE_FAMILY_VIOLATION (#419): expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r} (cross-family mixing and F1/F2 routing are strictly forbidden)."
        )
    return fam  # type: ignore[return-value]


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a bool; got {type(val).__name__}")
    return val


def _require_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an int; got {val!r}")
    if min_value is not None and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}; got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}; got {val}")
    return int(val)


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_closed: float | None = None,
    min_open: float | None = None,
    max_closed: float | None = None,
    max_open: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real float; got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite; got {val!r}")
    if min_closed is not None and fv < min_closed:
        raise ValueError(f"{name} must be >= {min_closed}; got {fv}")
    if min_open is not None and fv <= min_open:
        raise ValueError(f"{name} must be > {min_open}; got {fv}")
    if max_closed is not None and fv > max_closed:
        raise ValueError(f"{name} must be <= {max_closed}; got {fv}")
    if max_open is not None and fv >= max_open:
        raise ValueError(f"{name} must be < {max_open}; got {fv}")
    return fv


def _validate_fm8_codes_tuple(codes: Sequence[int]) -> tuple[int, ...]:
    if not isinstance(codes, (tuple, list)) or len(codes) == 0:
        raise ValueError(f"active_fm8_codes must be a non-empty sequence; got {codes!r}")
    out: list[int] = []
    seen: set[int] = set()
    legal = set(FM8_LEGAL_CODES)
    for c in codes:
        if isinstance(c, bool) or not isinstance(c, int):
            raise TypeError(f"FM-8 code must be int; got {c!r}")
        if c not in legal:
            raise ValueError(f"Illegal FM-8 code {c}; allowed={FM8_LEGAL_CODES}")
        if c not in seen:
            seen.add(c)
            out.append(int(c))
    return tuple(out)


def _require_unknown_fm8_policy(policy: str) -> Literal["mask", "auto", "raise"]:
    if policy not in ("mask", "auto", "raise"):
        raise ValueError(f"unknown_fm8_policy must be in ('mask', 'auto', 'raise'); got {policy!r}")
    return policy  # type: ignore[return-value]


def _effective_fm8_codes(
    active_fm8_codes: Sequence[int],
    policy: Literal["mask", "auto", "raise"],
) -> tuple[int, ...]:
    """Resolve active FM-8 partition table (`auto` pre-allocates all legal FM-8 markets)."""
    base = _validate_fm8_codes_tuple(active_fm8_codes)
    if policy != "auto":
        return base
    out = list(base)
    seen = set(base)
    for code in FM8_LEGAL_CODES:
        if code not in seen:
            seen.add(code)
            out.append(int(code))
    return tuple(out)


def _check_unknown_fm8_raise(
    pid: Tensor,
    known: Tensor,
    vm: Tensor,
    *,
    policy: Literal["mask", "auto", "raise"],
    caller: str,
) -> None:
    """Fail-closed unknown-FM-8 guard for `policy='raise'` (CUDAGraph-capture aware)."""
    if policy != "raise":
        return
    if pid.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"CUDAGRAPH_CAPTURE_INCOMPATIBLE_WITH_FM8_RAISE: {caller} cannot execute "
            "host-synchronized unknown_fm8_policy='raise' inside CUDA Graph capture; "
            "use unknown_fm8_policy='mask' or 'auto' for captured graphs."
        )
    if bool(((~known) & (pid != FM8_PADDING_CODE) & vm).any().item()):
        raise ValueError(f"UNKNOWN_FM8_PARTITION_CODE in {caller}")


def _match_dtype(t: Tensor, dtype: torch.dtype) -> Tensor:
    """Zero-copy dtype match (lossless FP32 -> FP64 promotion when input is FP64)."""
    return t if t.dtype == dtype else t.to(dtype=dtype)


def _lin_match(linear: nn.Linear, x: Tensor) -> Tensor:
    """Apply `nn.Linear` matching input IEEE FP32/FP64 dtype without downcasting FP64."""
    w = _match_dtype(linear.weight, x.dtype)
    b = None if linear.bias is None else _match_dtype(linear.bias, x.dtype)
    return F.linear(x, w, b)


def _unit_lipschitz_state_map(h: Tensor) -> Tensor:
    """Zero-parameter smooth `C^inf` FP64 map `psi(h) = h / sqrt(1 + ||h||^2 / D)`.

    Proved strictly `1`-Lipschitz everywhere on `R^D`: Jacobian eigenvalues are
    `s^{-1} <= 1` (orthogonal) and `s^{-3} <= 1` (parallel) with `s = sqrt(1 + ||h||^2/D) >= 1`,
    eliminating RMSNorm's `1/||h||` singularity near `h = 0` and learnable gain blowup.
    """
    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        h64 = h.to(dtype=torch.float64)
        inv_s = torch.rsqrt(1.0 + h64.square().mean(dim=-1, keepdim=True))
        return (h64 * inv_s).to(dtype=h.dtype)


def _reject_low_precision_dtype(t: Tensor, name: str) -> None:
    """Enforce strict IEEE-754 FP32/FP64 contract (`#1934`, rejects FP16/BF16/FP8)."""
    if not isinstance(t, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(t).__name__}")
    if t.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): {name} has unsupported dtype "
            f"{t.dtype}; only torch.float32 and torch.float64 are permitted."
        )


def _require_bool_mask_1d(mask: Tensor, n_rows: int, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a bool torch.Tensor; got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise ValueError(
            f"MASK_MUST_BE_BOOL: {name} has dtype={mask.dtype} "
            "(coercing float NaN to True is strictly forbidden)."
        )
    if mask.ndim != 1 or int(mask.shape[0]) != int(n_rows):
        raise ValueError(f"{name} must have shape ({n_rows},); got {tuple(mask.shape)}")
    return mask


def _require_bool_mask_2d(mask: Tensor, n_rows: int, n_cols: int, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name} must be a bool torch.Tensor; got {type(mask).__name__}")
    if mask.dtype != torch.bool:
        raise ValueError(f"MASK_MUST_BE_BOOL: {name} has dtype={mask.dtype}")
    if mask.ndim != 2 or int(mask.shape[0]) != int(n_rows) or int(mask.shape[1]) != int(n_cols):
        raise ValueError(f"{name} must have shape ({n_rows}, {n_cols}); got {tuple(mask.shape)}")
    return mask


def _validate_fm8_ids_1d(fm8_ids: Tensor, n_rows: int, name: str) -> Tensor:
    if not isinstance(fm8_ids, Tensor):
        raise TypeError(f"{name} must be a 1D integer Tensor; got {type(fm8_ids).__name__}")
    if fm8_ids.dtype not in _TORCH_INT_DTYPES:
        raise ValueError(
            f"{name} must have integer dtype (not uint64/bool/float); got {fm8_ids.dtype}"
        )
    if fm8_ids.ndim != 1 or int(fm8_ids.shape[0]) != int(n_rows):
        raise ValueError(f"{name} must be 1D ({n_rows},); got {tuple(fm8_ids.shape)}")
    return fm8_ids.to(dtype=torch.int64)


def validate_mode_a_day(day: int, name: str = "cur_day", *, caller: str = "wave3g") -> int:
    """Fail-closed Mode-A / Reserve / EVAL / Mode-B epoch-day seal validator."""
    d = _require_int(day, name)
    if d >= MODE_B_START_DAY:
        raise ValueError(
            f"MODE_B_SEAL_VIOLATION: {caller} forbids Mode-B day {name}={d} >= {MODE_B_START_DAY}"
        )
    if d > MODE_A_MAX_DAY:
        raise ValueError(
            f"MODE_A_SEAL_VIOLATION: {caller} forbids EVAL/post-Mode-A day "
            f"{name}={d} > {MODE_A_MAX_DAY}"
        )
    if d < MODE_A_MIN_DAY:
        raise ValueError(
            f"MODE_A_SEAL_VIOLATION: {caller} forbids pre-1926 day {name}={d} < {MODE_A_MIN_DAY}"
        )
    if RESERVE_START_DAY <= d <= RESERVE_END_DAY:
        raise ValueError(
            f"RESERVE_SEAL_VIOLATION: {caller} forbids Reserve day "
            f"{name}={d} in [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
        )
    return d


def _assert_target_family_matches(model: Any, family: Literal["F3", "F4", "F5"]) -> None:
    """Fail closed if a model explicitly identifies itself as another family (`#419`)."""
    other_tokens = {
        "F3": ("f1", "f2", "f4", "f5"),
        "F4": ("f1", "f2", "f3", "f5"),
        "F5": ("f1", "f2", "f3", "f4"),
    }[family]
    for attr in ("family", "family_id", "architecture_family"):
        val = getattr(model, attr, None)
        if isinstance(val, str) and val.strip():
            norm = val.strip().upper()
            if norm != family:
                raise ValueError(
                    f"CROSS_FAMILY_TARGET_VIOLATION (#419): cannot attach {family} upgrade "
                    f"to model with {attr}={val!r}"
                )
    cls_low = type(model).__name__.lower()
    for tok in other_tokens:
        if cls_low.startswith(f"{tok}_") or f"_{tok}_" in cls_low or cls_low.endswith(f"_{tok}"):
            raise ValueError(
                f"CROSS_FAMILY_TARGET_VIOLATION (#419): cannot attach {family} upgrade "
                f"to model class {type(model).__name__!r}"
            )


def _infer_model_device_and_hidden_dim(
    model: nn.Module,
    *,
    device: torch.device | str | None,
    default_hidden_dim: int,
) -> tuple[torch.device, int]:
    ref_p = next(model.parameters(), None)
    if device is not None:
        dev = torch.device(device)
    elif ref_p is not None:
        dev = ref_p.device
    else:
        dev = torch.device("cpu")
    for attr in ("hidden_dim", "d_model", "d_h"):
        v = getattr(model, attr, None)
        if isinstance(v, int) and not isinstance(v, bool) and v >= 8:
            return dev, int(v)
    core = getattr(model, "core", None)
    if core is not None:
        for attr in ("hidden_dim", "d_model", "d_h"):
            v = getattr(core, attr, None)
            if isinstance(v, int) and not isinstance(v, bool) and v >= 8:
                return dev, int(v)
    return dev, int(default_hidden_dim)


def _infer_model_float_dtype(model: nn.Module) -> torch.dtype:
    """Infer model's IEEE FP32/FP64 dtype (`#1934`, fails closed on FP16/BF16 params)."""
    found: torch.dtype | None = None
    for name, param in model.named_parameters():
        if param.is_floating_point():
            _reject_low_precision_dtype(param, f"model.param[{name}]")
            if found is None or param.dtype == torch.float64:
                found = param.dtype
    return found if found is not None else torch.float32


def _extract_batch_fm8_and_valid(
    batch: Mapping[str, Any],
    n_rows: int,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    raw_fm8 = batch.get("fm8_partition_ids")
    if raw_fm8 is None:
        raw_fm8 = batch.get("fm8_partition_id")
    if raw_fm8 is None:
        fm8 = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=device, dtype=torch.int64)
    else:
        fm8 = _validate_fm8_ids_1d(raw_fm8, n_rows, "fm8_partition_ids").to(device=device)

    vm: Tensor | None = None
    for key in ("valid_mask", "active_mask"):
        raw_m = batch.get(key)
        if raw_m is not None:
            m = _require_bool_mask_1d(raw_m, n_rows, key).to(device=device)
            vm = m if vm is None else (vm & m)
    if vm is None:
        vm = torch.ones((n_rows,), device=device, dtype=torch.bool)
    vm = vm & (fm8 != FM8_PADDING_CODE)
    return fm8, vm


def _seeded_randn(
    shape: tuple[int, ...],
    *,
    seed: int,
    std: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Deterministic local-generator normal draw with ZERO global RNG mutation."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    z = torch.randn(shape, generator=gen, dtype=torch.float64) * float(std)
    return z.to(device=device, dtype=dtype)


def _is_in_cooldown(
    *,
    in_cooldown: bool = False,
    cur_epoch: int | None = None,
    total_epochs: int | None = None,
    cooldown_epochs: int = 2,
) -> bool:
    _require_bool(in_cooldown, "in_cooldown")
    cd = _require_int(cooldown_epochs, "cooldown_epochs", min_value=0, max_value=1000)
    if in_cooldown:
        return True
    if cur_epoch is not None and total_epochs is not None:
        ce = _require_int(cur_epoch, "cur_epoch", min_value=0)
        te = _require_int(total_epochs, "total_epochs", min_value=1)
        return ce > (te - cd)
    return False


class FP64RMSNorm(nn.Module):
    """IEEE-754 FP64-denominator RMSNorm (`#1934`, zero host syncs)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = _require_int(dim, "dim", min_value=1, max_value=16384)
        self.eps = _require_finite_float(eps, "eps", min_open=0.0, max_closed=1.0)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "FP64RMSNorm.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x64 = x.to(dtype=torch.float64)
            inv_rms = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + self.eps)
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            return (x64 * inv_rms * w64).to(dtype=x.dtype)


class FP64LayerNorm(nn.Module):
    """IEEE-754 FP64-denominator LayerNorm (`#1934`, zero host syncs)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = _require_int(dim, "dim", min_value=1, max_value=16384)
        self.eps = _require_finite_float(eps, "eps", min_open=0.0, max_closed=1.0)
        self.weight = nn.Parameter(torch.ones((self.dim,), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.dim,), dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        _reject_low_precision_dtype(x, "FP64LayerNorm.x")
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x64 = x.to(dtype=torch.float64)
            mean = x64.mean(dim=-1, keepdim=True)
            var = (x64 - mean).square().mean(dim=-1, keepdim=True)
            inv_std = torch.rsqrt(var + self.eps)
            w64 = self.weight.to(device=x.device, dtype=torch.float64)
            b64 = self.bias.to(device=x.device, dtype=torch.float64)
            return ((x64 - mean) * inv_std * w64 + b64).to(dtype=x.dtype)


def _fp64_gram_spectral_upper_bound(w: Tensor, *, n_squarings: int = 5) -> Tensor:
    """Differentiable FP64 upper bound `sigma_ub >= ||W||_2` via repeated Gram squaring.

    Zero cuSOLVER, zero nullspace blindspot (`||W||_2 <= (Tr((W^T W)^{2^k}))^{1 / 2^{k+1}}`).
    """
    _reject_low_precision_dtype(w, "weight")
    if w.ndim != 2:
        raise ValueError(f"Expected 2D matrix; got {tuple(w.shape)}")
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        w64 = w.to(dtype=torch.float64)
        g = w64 @ w64.transpose(0, 1) if w64.shape[0] <= w64.shape[1] else w64.transpose(0, 1) @ w64
        # Scale-stabilized repeated squaring prevents FP64 overflow on large norms
        log_scale = torch.zeros((), device=w.device, dtype=torch.float64)
        tr0 = torch.diagonal(g).sum().clamp_min(1e-30)
        g = g / tr0
        log_scale = log_scale + torch.log(tr0)
        for _ in range(n_squarings):
            g = g @ g
            tr_i = torch.diagonal(g).sum().clamp_min(1e-30)
            g = g / tr_i
            log_scale = 2.0 * log_scale + torch.log(tr_i)
        denom = float(2 ** (n_squarings + 1))
        return torch.exp(log_scale / denom)


def compute_parseval_orthogonality_loss(
    weights: Sequence[Tensor],
    *,
    target_scale: float = 1.0,
    weight: float = 1e-3,
) -> Tensor:
    """Compute Stiefel-friendly FP64 Parseval orthogonality loss `(weight/4)*||G - s^2 I||_F^2/d`.

    Accepts 2D `[M, N]` or batched 3D `[B, M, N]` weight tensors (Chung et al. NeurIPS 2024).
    """
    s_t = _require_finite_float(target_scale, "target_scale", min_open=0.0, max_closed=10.0)
    lam = _require_finite_float(weight, "weight", min_closed=0.0, max_closed=10.0)
    if len(weights) == 0:
        return torch.zeros((), dtype=torch.float64)
    dev = weights[0].device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        total = torch.zeros((), device=dev, dtype=torch.float64)
        s2 = s_t * s_t
        for w in weights:
            _reject_low_precision_dtype(w, "parseval_weight")
            w64 = w.to(dtype=torch.float64)
            if w64.ndim == 2:
                w3 = w64.unsqueeze(0)
            elif w64.ndim == 3:
                w3 = w64
            else:
                raise ValueError(f"Parseval weight must be 2D or 3D; got {tuple(w64.shape)}")
            m_d, n_d = int(w3.shape[1]), int(w3.shape[2])
            if m_d <= n_d:
                gram = torch.matmul(w3, w3.transpose(-1, -2))
                d_min = m_d
            else:
                gram = torch.matmul(w3.transpose(-1, -2), w3)
                d_min = n_d
            eye = torch.eye(d_min, device=dev, dtype=torch.float64).unsqueeze(0) * s2
            diff = gram - eye
            total = total + (diff.square().sum(dim=(-1, -2)) / float(max(1, d_min))).mean()
        return (0.25 * lam) * total


def compute_l2_init_loss(
    named_params_and_anchors: Sequence[tuple[str, Tensor, Tensor]],
    *,
    weight: float = 1e-3,
    forbid_readout_names: bool = True,
) -> Tensor:
    """Compute Kumar (2024) `L2-Init` loss enforcing Theorem 1.2 (forbids readout L2-Init).

    Raises `ValueError("READOUT_L2_INIT_FORBIDDEN")` if a readout head parameter is passed when
    `forbid_readout_names=True` (readout heads MUST use origin-centered WD to prevent amplitude
    overshoot under low financial SNR).
    """
    lam = _require_finite_float(weight, "weight", min_closed=0.0, max_closed=10.0)
    _require_bool(forbid_readout_names, "forbid_readout_names")
    if len(named_params_and_anchors) == 0:
        return torch.zeros((), dtype=torch.float64)
    dev = named_params_and_anchors[0][1].device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        total = torch.zeros((), device=dev, dtype=torch.float64)
        for name, param, anchor in named_params_and_anchors:
            _reject_low_precision_dtype(param, f"l2_init.param[{name}]")
            _reject_low_precision_dtype(anchor, f"l2_init.anchor[{name}]")
            if param.shape != anchor.shape:
                raise ValueError(
                    f"L2-Init shape mismatch on {name!r}: {tuple(param.shape)} vs "
                    f"{tuple(anchor.shape)}"
                )
            if forbid_readout_names and _is_readout_param_name(name):
                raise ValueError(
                    f"READOUT_L2_INIT_FORBIDDEN (Theorem 1.2): parameter {name!r} is a readout "
                    "head and must use origin-centered weight decay, never L2-Init."
                )
            diff = param.to(dtype=torch.float64) - anchor.detach().to(
                device=dev, dtype=torch.float64
            )
            total = total + diff.square().mean()
        return (0.5 * lam) * total


@torch.no_grad()
def zero_optimizer_param_slices(
    optimizer: torch.optim.Optimizer | None,
    param: nn.Parameter,
    indices: Sequence[int],
    *,
    dim: int = 0,
    outer_index: int | None = None,
    outer_dim: int = 0,
) -> int:
    """Surgically clear optimizer state ONLY on recycled slices (live slices stay 0-ULP intact!).

    Handles AdamW (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`), SGD (`momentum_buffer`), and
    Schedule-Free (`z` copied from current `param.data` on recycled slices only).
    Returns number of state tensors surgically updated.
    """
    if optimizer is None or len(indices) == 0:
        return 0
    state = optimizer.state.get(param)
    if not isinstance(state, dict) or len(state) == 0:
        return 0
    updated = 0
    idx_t = torch.tensor(list(indices), device=param.device, dtype=torch.int64)
    for key, buf in state.items():
        if not isinstance(buf, Tensor) or buf.shape != param.shape:
            continue
        if outer_index is not None:
            slc: list[Any] = [slice(None)] * buf.ndim
            slc[outer_dim] = int(outer_index)
            slc[dim] = idx_t
            target_slc = tuple(slc)
        else:
            slc = [slice(None)] * buf.ndim
            slc[dim] = idx_t
            target_slc = tuple(slc)
        if key in _SF_PRIMAL_SYNC_KEYS:
            buf[target_slc] = param.detach()[target_slc]
        else:
            buf[target_slc] = 0.0
        updated += 1
    return updated


@torch.no_grad()
def _get_optimizer_primal_tensor(
    optimizer: torch.optim.Optimizer | None,
    param: nn.Parameter,
    key: str,
) -> Tensor:
    """Return Schedule-Free primal state tensor `key` if tracked, else detached `param`."""
    if optimizer is not None:
        state = optimizer.state.get(param)
        if isinstance(state, dict):
            buf = state.get(key)
            if isinstance(buf, Tensor) and buf.shape == param.shape:
                return buf
    return param.detach()


@torch.no_grad()
def _absorb_dc_bias_into_optimizer_primals_f3(
    optimizer: torch.optim.Optimizer | None,
    b_down: nn.Parameter,
    w_down: nn.Parameter,
    e_idx: int,
    j: int,
    sgn_j: float,
) -> None:
    """Apply per-primal-key DC bias absorption for `F3` SwiGLU `ReDo` (`0-ULP` `opt.eval()`)."""
    if optimizer is None:
        return
    b_state = optimizer.state.get(b_down)
    if not isinstance(b_state, dict):
        return
    for key in _SF_PRIMAL_SYNC_KEYS:
        b_buf = b_state.get(key)
        if isinstance(b_buf, Tensor) and b_buf.shape == b_down.shape:
            w_buf = _get_optimizer_primal_tensor(optimizer, w_down, key)
            b_buf[e_idx].add_(w_buf[e_idx, :, j].to(device=b_buf.device, dtype=b_buf.dtype) * sgn_j)


@torch.no_grad()
def _absorb_dc_bias_into_optimizer_primals_tabm(
    optimizer: torch.optim.Optimizer | None,
    b2: nn.Parameter,
    w2: nn.Parameter,
    r2: nn.Parameter,
    j: int,
    sgn_j: Tensor,
) -> None:
    """Apply per-primal-key DC bias absorption for `F5 TabM` `ReDo` (`0-ULP` `opt.eval()`)."""
    if optimizer is None:
        return
    b_state = optimizer.state.get(b2)
    if not isinstance(b_state, dict):
        return
    for key in _SF_PRIMAL_SYNC_KEYS:
        b_buf = b_state.get(key)
        if isinstance(b_buf, Tensor) and b_buf.shape == b2.shape:
            w_buf = _get_optimizer_primal_tensor(optimizer, w2, key).to(
                device=b_buf.device, dtype=b_buf.dtype
            )
            r_buf = _get_optimizer_primal_tensor(optimizer, r2, key).to(
                device=b_buf.device, dtype=b_buf.dtype
            )
            sgn_d = sgn_j.to(device=b_buf.device, dtype=b_buf.dtype)
            b_buf.add_((sgn_d * r_buf[:, j]).unsqueeze(-1) * w_buf[:, :, j])


@torch.no_grad()
def compute_plasticity_scorecard_fp64(
    h: Tensor,
    *,
    valid_mask: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    act_scores: Tensor | None = None,
    weights_for_parseval: Sequence[Tensor] = (),
    dormant_tau: float = 0.05,
) -> dict[str, float]:
    """Compute offline/per-epoch FP64 Wave 3G Plasticity Scorecard (`O(N * D^2)`, `#1393 §1.3`).

    Intended strictly outside the CUDAGraph hot loop (end-of-epoch telemetry).
    """
    _reject_low_precision_dtype(h, "scorecard.h")
    if h.ndim != 2:
        raise ValueError(f"scorecard.h must be 2D [N, D]; got {tuple(h.shape)}")
    tau = _require_finite_float(dormant_tau, "dormant_tau", min_open=0.0, max_closed=1.0)
    n_rows, d_dim = int(h.shape[0]), int(h.shape[1])
    dev = h.device
    vm = (
        _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    if fm8_partition_ids is not None:
        pid = _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(device=dev)
        vm = vm & (pid != FM8_PADDING_CODE)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        h64 = h.detach().to(dtype=torch.float64)
        ok = vm & torch.isfinite(h64).all(dim=-1)
        h_ok = h64[ok]
        n_ok = int(h_ok.shape[0])
        if n_ok < 2 or d_dim == 0:
            r_eff_pr = 0.0
            rank_me = 0.0
            srank_001 = 0.0
        else:
            hc = h_ok - h_ok.mean(dim=0, keepdim=True)
            gram = (hc.transpose(0, 1) @ hc) / float(n_ok)
            evals = torch.linalg.eigvalsh(gram).clamp_min(0.0)
            tr = float(evals.sum().item())
            tr2 = float(evals.square().sum().item())
            r_eff_pr = (tr * tr / tr2) if tr2 > 1e-30 else 0.0
            svals = torch.sqrt(evals)
            s_sum = float(svals.sum().item())
            if s_sum > 1e-30:
                p_s = (svals / s_sum).clamp_min(1e-30)
                ent = float(-(p_s * torch.log(p_s)).sum().item())
                rank_me = float(math.exp(ent))
                s_desc = torch.sort(svals, descending=True).values
                csum = torch.cumsum(s_desc, dim=0) / s_sum
                idx = torch.nonzero(csum >= 0.99 - 1e-12, as_tuple=False)
                srank_001 = float(int(idx[0].item()) + 1) if idx.numel() > 0 else float(d_dim)
            else:
                rank_me = 0.0
                srank_001 = 0.0

        if act_scores is not None:
            _reject_low_precision_dtype(act_scores, "act_scores")
            sc = act_scores.detach().to(dtype=torch.float64).reshape(-1).abs()
        elif n_ok > 0:
            sc = h_ok.abs().mean(dim=0)
        else:
            sc = torch.zeros((max(1, d_dim),), device=dev, dtype=torch.float64)
        sc_mean = float(sc.mean().item())
        if sc_mean <= 1e-30:
            dormant_pct = 100.0
            dead_pct = 100.0
        else:
            rel = sc / sc_mean
            dormant_pct = 100.0 * float((rel < tau).to(dtype=torch.float64).mean().item())
            dead_pct = 100.0 * float((sc < 1e-10).to(dtype=torch.float64).mean().item())

        p_errs: list[float] = []
        for w in weights_for_parseval:
            _reject_low_precision_dtype(w, "weights_for_parseval")
            w64 = w.detach().to(dtype=torch.float64)
            w3 = w64.unsqueeze(0) if w64.ndim == 2 else w64
            m_d, n_d = int(w3.shape[1]), int(w3.shape[2])
            d_min = min(m_d, n_d)
            g = (
                torch.matmul(w3, w3.transpose(-1, -2))
                if m_d <= n_d
                else torch.matmul(w3.transpose(-1, -2), w3)
            )
            eye = torch.eye(d_min, device=w.device, dtype=torch.float64).unsqueeze(0)
            err = torch.linalg.matrix_norm(g - eye, ord="fro") / math.sqrt(float(max(1, d_min)))
            p_errs.append(float(err.mean().item()))
        parseval_err = float(sum(p_errs) / len(p_errs)) if p_errs else 0.0

    return {
        "r_eff_pr": float(r_eff_pr),
        "rank_me": float(rank_me),
        "srank_001": float(srank_001),
        "dormant_pct": float(dormant_pct),
        "dead_pct": float(dead_pct),
        "parseval_err": float(parseval_err),
    }


# ---------------------------------------------------------------------------
# Section 1: Standalone `F3` Wave 3G Plasticity & `L // 2` 2-Pass Recurrence
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3Wave3GPlasticityConfig:
    """Configuration for standalone Wave 3G `F3` `L // 2` recurrence & plasticity (`0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F3"
    hidden_dim: int = 128
    n_heads: int = 4
    n_phys_blocks: int = 2
    n_landmarks: int = 16
    n_experts: int = 8
    k_top: int = 2
    d_ff: int = 128
    use_g1_diff_attn: bool = True
    km_alpha_init: float = 0.35
    balance_bias_lr: float = 0.01
    router_entropy_min_frac: float = 0.65
    router_entropy_weight: float = 0.005
    parseval_weight: float = 1e-3
    l2_init_weight: float = 1e-3
    expert_load_ema_beta: float = 0.95
    expert_dormant_frac: float = 0.15
    expert_mature_steps: int = 64
    swiglu_act_ema_beta: float = 0.95
    swiglu_dormant_tau: float = 0.05
    swiglu_mature_steps: int = 64
    absorb_dc_bias: bool = True
    cooldown_epochs: int = 2
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"
    seed: int = 42

    def __post_init__(self) -> None:
        fam = validate_wave3g_f345_family(self.family)
        if fam != "F3":
            raise ValueError(f"F3Wave3GPlasticityConfig requires family='F3'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        d_h = _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        n_h = _require_int(self.n_heads, "n_heads", min_value=1, max_value=64)
        if (d_h % n_h) != 0:
            raise ValueError(f"hidden_dim ({d_h}) must be divisible by n_heads ({n_h})")
        _require_int(self.n_phys_blocks, "n_phys_blocks", min_value=1, max_value=16)
        _require_int(self.n_landmarks, "n_landmarks", min_value=0, max_value=256)
        n_e = _require_int(self.n_experts, "n_experts", min_value=2, max_value=64)
        _require_int(self.k_top, "k_top", min_value=1, max_value=n_e)
        _require_int(self.d_ff, "d_ff", min_value=4, max_value=4096)
        _require_bool(self.use_g1_diff_attn, "use_g1_diff_attn")
        _require_finite_float(self.km_alpha_init, "km_alpha_init", min_open=0.15, max_open=0.85)
        _require_finite_float(
            self.balance_bias_lr, "balance_bias_lr", min_closed=0.0, max_closed=1.0
        )
        _require_finite_float(
            self.router_entropy_min_frac,
            "router_entropy_min_frac",
            min_closed=0.0,
            max_closed=1.0,
        )
        _require_finite_float(
            self.router_entropy_weight, "router_entropy_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.parseval_weight, "parseval_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.l2_init_weight, "l2_init_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.expert_load_ema_beta, "expert_load_ema_beta", min_open=0.0, max_open=1.0
        )
        _require_finite_float(
            self.expert_dormant_frac, "expert_dormant_frac", min_open=0.0, max_closed=1.0
        )
        _require_int(self.expert_mature_steps, "expert_mature_steps", min_value=1, max_value=100000)
        _require_finite_float(
            self.swiglu_act_ema_beta, "swiglu_act_ema_beta", min_open=0.0, max_open=1.0
        )
        _require_finite_float(
            self.swiglu_dormant_tau, "swiglu_dormant_tau", min_open=0.0, max_closed=1.0
        )
        _require_int(self.swiglu_mature_steps, "swiglu_mature_steps", min_value=1, max_value=100000)
        _require_bool(self.absorb_dc_bias, "absorb_dc_bias")
        _require_int(self.cooldown_epochs, "cooldown_epochs", min_value=0, max_value=100)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)
        _require_int(self.seed, "seed", min_value=0)


class F3SharedG1DiffAttnBlock(nn.Module):
    """Shared-QKV/O `G1-DiffAttn` with independent per-pass `QK-Norm` & `Post-SDPA G1` gates.

    Supports BOTH `O(N * M)` linear-scaling landmark mode (`n_landmarks > 0`) AND exact
    within-partition pairwise mode (`n_landmarks == 0`), strictly `0-ULP` FM-8 isolated.
    """

    def __init__(self, cfg: F3Wave3GPlasticityConfig, *, block_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.block_idx = int(block_idx)
        d_h = cfg.hidden_dim
        self.n_heads = cfg.n_heads
        self.head_dim = d_h // cfg.n_heads
        self.n_landmarks = cfg.n_landmarks

        # Shared heavy projections across Pass 1 & Pass 2 (+0 B heavy VRAM, exact same data_ptr!)
        self.q_proj = nn.Linear(d_h, 2 * d_h, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(d_h, 2 * d_h, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(d_h, d_h, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(d_h, d_h, bias=False, dtype=torch.float32)

        # Immutable L2-Init anchors for incoming Q/K/V projections (NOT output head)
        self.register_buffer("q_proj_w0", self.q_proj.weight.detach().clone(), persistent=True)
        self.register_buffer("k_proj_w0", self.k_proj.weight.detach().clone(), persistent=True)
        self.register_buffer("v_proj_w0", self.v_proj.weight.detach().clone(), persistent=True)

        # Independent per-pass (`p in {0, 1}`) control parameters: norms, QK-Norm, G1 gate, lambda
        self.in_norms = nn.ModuleList([FP64RMSNorm(d_h) for _ in range(2)])
        self.q1_norms = nn.ModuleList([FP64RMSNorm(self.head_dim) for _ in range(2)])
        self.k1_norms = nn.ModuleList([FP64RMSNorm(self.head_dim) for _ in range(2)])
        self.q2_norms = nn.ModuleList([FP64RMSNorm(self.head_dim) for _ in range(2)])
        self.k2_norms = nn.ModuleList([FP64RMSNorm(self.head_dim) for _ in range(2)])

        # Post-SDPA G1 headwise sigmoid gate (`2 * sigmoid(0) == 1.0` exact step-0 identity!)
        g1_list: list[nn.Linear] = []
        for _ in range(2):
            g_lin = nn.Linear(d_h, self.n_heads, bias=True, dtype=torch.float32)
            with torch.no_grad():
                g_lin.weight.zero_()
                g_lin.bias.zero_()
            g1_list.append(g_lin)
        self.g1_gates = nn.ModuleList(g1_list)

        # Learnable differential cancellation weight lambda in (0.05, 0.95), init ~0.50
        self.diff_lambda_raw = nn.Parameter(torch.zeros((2, self.n_heads), dtype=torch.float32))
        if self.n_landmarks > 0:
            self.landmark_q = nn.Parameter(
                _seeded_randn(
                    (2, self.n_landmarks, d_h),
                    seed=cfg.seed + 101 * (block_idx + 1),
                    std=1.0 / math.sqrt(float(d_h)),
                    device=torch.device("cpu"),
                    dtype=torch.float32,
                )
            )
        else:
            self.register_parameter("landmark_q", None)

        eff_codes = _effective_fm8_codes(cfg.active_fm8_codes, cfg.unknown_fm8_policy)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(eff_codes, dtype=torch.int64),
            persistent=False,
        )

    def _attention_partition_exact(
        self,
        q1: Tensor,
        k1: Tensor,
        q2: Tensor,
        k2: Tensor,
        v: Tensor,
        ok: Tensor,
        pid: Tensor,
        lam: Tensor,
        g1: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Exact `0-ULP` FM-8-isolated pairwise `G1-DiffAttn` (`[N, H, Dh]`)."""
        scale = 1.0 / math.sqrt(float(self.head_dim))
        # [H, N, N]
        q1h, k1h = q1.transpose(0, 1), k1.transpose(0, 1)
        q2h, k2h = q2.transpose(0, 1), k2.transpose(0, 1)
        vh = v.transpose(0, 1)

        s1 = torch.matmul(q1h, k1h.transpose(-1, -2)) * scale
        s2 = torch.matmul(q2h, k2h.transpose(-1, -2)) * scale

        same_p = (pid.unsqueeze(1) == pid.unsqueeze(0)) & ok.unsqueeze(1) & ok.unsqueeze(0)
        # Ensure every row has at least its self-diagonal valid to prevent softmax(-inf) NaN
        eye_n = torch.eye(int(ok.shape[0]), device=ok.device, dtype=torch.bool)
        mask_nn = (same_p | (~ok.unsqueeze(1) & eye_n)).unsqueeze(0)  # [1, N, N]

        neg_inf = torch.full_like(s1, -1e9)
        s1_m = torch.where(mask_nn, s1, neg_inf)
        s2_m = torch.where(mask_nn, s2, neg_inf)
        a1 = torch.softmax(s1_m.to(dtype=torch.float64), dim=-1).to(dtype=q1.dtype)
        a2 = torch.softmax(s2_m.to(dtype=torch.float64), dim=-1).to(dtype=q1.dtype)

        if self.cfg.use_g1_diff_attn:
            a_eff = a1 - lam.view(self.n_heads, 1, 1) * a2
        else:
            a_eff = a1
        # Zero invalid key columns explicitly
        a_eff = torch.where(same_p.unsqueeze(0), a_eff, torch.zeros_like(a_eff))
        out_h = torch.matmul(a_eff, vh)  # [H, N, Dh]
        out = out_h.transpose(0, 1)  # [N, H, Dh]
        if self.cfg.use_g1_diff_attn:
            out = out * g1.unsqueeze(-1)
        max_logit = torch.where(same_p.unsqueeze(0), s1.abs(), torch.zeros_like(s1)).amax()
        return out, max_logit.detach()

    def _attention_partition_landmark(
        self,
        x_n: Tensor,
        q1: Tensor,
        k1: Tensor,
        q2: Tensor,
        k2: Tensor,
        v: Tensor,
        ok: Tensor,
        pid: Tensor,
        lam: Tensor,
        g1: Tensor,
        pass_idx: int,
    ) -> tuple[Tensor, Tensor]:
        """Linear `O(N * M)` `0-ULP` FM-8-isolated landmark `G1-DiffAttn` (scales to `N=15k`)."""
        n_rows = int(x_n.shape[0])
        m_lm = self.n_landmarks
        d_h = self.cfg.hidden_dim
        scale_d = 1.0 / math.sqrt(float(d_h))
        scale_hd = 1.0 / math.sqrt(float(self.head_dim))

        codes = self._fm8_codes.to(device=x_n.device, dtype=torch.int64)
        k_p = int(codes.shape[0])
        match_np = (pid.unsqueeze(1) == codes.unsqueeze(0)) & ok.unsqueeze(1)  # [N, K_fm8]
        match_f = match_np.to(dtype=torch.float64)

        # Summarize each FM-8 partition independently into M landmarks (`0-ULP` CN -> US isolated!)
        lq = self.landmark_q[pass_idx]  # [M, D]
        raw_pool = torch.matmul(
            x_n.to(dtype=torch.float64), lq.to(dtype=torch.float64).transpose(0, 1)
        )
        raw_pool = (raw_pool * scale_d).clamp(-20.0, 20.0)  # [N, M]
        w_exp = torch.exp(raw_pool)  # [N, M]
        # [N, K_fm8, M] pooled strictly per partition `p`
        # Avoid allocating [N, K, M] by matmul: denom [K_fm8, M] = match_f^T @ w_exp
        denom_pm = torch.matmul(match_f.transpose(0, 1), w_exp).clamp_min(1e-12)  # [K_fm8, M]

        # Build per-partition landmark K1, K2, V via O(N * K_fm8 * M) factored contractions:
        # We reshape K1/K2/V to [N, D] and accumulate per partition!
        k1_f = k1.reshape(n_rows, d_h).to(dtype=torch.float64)
        k2_f = k2.reshape(n_rows, d_h).to(dtype=torch.float64)
        v_f = v.reshape(n_rows, d_h).to(dtype=torch.float64)

        out_accum = torch.zeros(
            (n_rows, self.n_heads, self.head_dim), device=x_n.device, dtype=x_n.dtype
        )
        max_logit = torch.zeros((), device=x_n.device, dtype=x_n.dtype)

        # Loop strictly over tiny constant `K_fm8 <= 9` (0 host syncs, CUDAGraph-safe!)
        for p_i in range(k_p):
            m_p = match_f[:, p_i : p_i + 1]  # [N, 1]
            wp = m_p * w_exp  # [N, M]
            inv_d = 1.0 / denom_pm[p_i : p_i + 1, :]  # [1, M]
            wn = wp * inv_d  # [N, M], zero outside partition p_i!
            wt = wn.transpose(0, 1)  # [M, N]

            lm_k1 = (
                torch.matmul(wt, k1_f).to(dtype=x_n.dtype).view(m_lm, self.n_heads, self.head_dim)
            )
            lm_k2 = (
                torch.matmul(wt, k2_f).to(dtype=x_n.dtype).view(m_lm, self.n_heads, self.head_dim)
            )
            lm_v = torch.matmul(wt, v_f).to(dtype=x_n.dtype).view(m_lm, self.n_heads, self.head_dim)

            # Re-normalize landmark keys with pass-specific QK-Norm so logits stay strictly bounded!
            lm_k1 = self.k1_norms[pass_idx](lm_k1)
            lm_k2 = self.k2_norms[pass_idx](lm_k2)

            # [N, H, M]
            s1 = torch.einsum("nhd,mhd->nhm", q1, lm_k1) * scale_hd
            s2 = torch.einsum("nhd,mhd->nhm", q2, lm_k2) * scale_hd
            a1 = torch.softmax(s1.to(dtype=torch.float64), dim=-1).to(dtype=x_n.dtype)
            a2 = torch.softmax(s2.to(dtype=torch.float64), dim=-1).to(dtype=x_n.dtype)
            if self.cfg.use_g1_diff_attn:
                a_eff = a1 - lam.view(1, self.n_heads, 1) * a2
            else:
                a_eff = a1
            out_p = torch.einsum("nhm,mhd->nhd", a_eff, lm_v)
            mask_p_b = match_np[:, p_i].view(n_rows, 1, 1)
            out_accum = torch.where(mask_p_b, out_p, out_accum)
            max_p = torch.where(mask_p_b, s1.abs(), torch.zeros_like(s1)).amax()
            max_logit = torch.maximum(max_logit, max_p.detach())

        if self.cfg.use_g1_diff_attn:
            out_accum = out_accum * g1.unsqueeze(-1)
        return out_accum, max_logit

    def forward(
        self,
        x: Tensor,
        *,
        pass_idx: int,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        _fm8_checked: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Run pass `pass_idx in {0, 1}` with shared QKV/O and independent pass norms/gates."""
        _reject_low_precision_dtype(x, "F3SharedG1DiffAttnBlock.x")
        if x.ndim != 2 or int(x.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(f"Expected x [N, {self.cfg.hidden_dim}]; got {tuple(x.shape)}")
        p_i = _require_int(pass_idx, "pass_idx", min_value=0, max_value=1)
        n_rows = int(x.shape[0])
        dev = x.device
        vm = (
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(device=dev)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        if n_rows == 0:
            return x, {"attn_max_logit": torch.zeros((), device=dev, dtype=x.dtype)}
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
        if not _fm8_checked and fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.cfg.unknown_fm8_policy,
                caller="F3SharedG1DiffAttnBlock",
            )

        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x).all(dim=-1)
        x_safe = torch.where(ok.unsqueeze(-1), x, torch.zeros_like(x))
        x_n = self.in_norms[p_i](x_safe)

        q12 = _lin_match(self.q_proj, x_n).view(n_rows, 2, self.n_heads, self.head_dim)
        k12 = _lin_match(self.k_proj, x_n).view(n_rows, 2, self.n_heads, self.head_dim)
        v = _lin_match(self.v_proj, x_n).view(n_rows, self.n_heads, self.head_dim)

        # Per-pass independent QK-Norm (Dehghani ICML 2023) -> strictly bounds attention logits!
        q1 = self.q1_norms[p_i](q12[:, 0])
        k1 = self.k1_norms[p_i](k12[:, 0])
        q2 = self.q2_norms[p_i](q12[:, 1])
        k2 = self.k2_norms[p_i](k12[:, 1])

        lam = 0.05 + 0.90 * torch.sigmoid(self.diff_lambda_raw[p_i]).to(dtype=x.dtype)
        g1 = (2.0 * torch.sigmoid(_lin_match(self.g1_gates[p_i], x_n))).to(dtype=x.dtype)  # [N, H]

        if self.n_landmarks > 0:
            attn_h, max_logit = self._attention_partition_landmark(
                x_n, q1, k1, q2, k2, v, ok, pid, lam, g1, p_i
            )
        else:
            attn_h, max_logit = self._attention_partition_exact(q1, k1, q2, k2, v, ok, pid, lam, g1)

        out = _lin_match(self.o_proj, attn_h.reshape(n_rows, self.cfg.hidden_dim))
        delta = torch.where(ok.unsqueeze(-1), out, torch.zeros_like(x))
        return delta, {"attn_max_logit": max_logit}


class F3SharedSwiGLUMoEBlock(nn.Module):
    """Shared-expert SwiGLU MoE with independent per-pass routers, Dead-Expert Revival & ReDo.

    Enforces Theorem 1 (`#1395`):
      - Strict Pre-LN (`in_norms[p]` BEFORE `w_gate`/`w_up`, NEVER before `w_down`).
      - Pure `forward()` (ZERO buffer mutations, ZERO host syncs!).
      - Post-step exact `0-ULP` Dead-Expert Revival (`w_down[e] = 0`, router isolated) and
        Zero-Shock SwiGLU `ReDo` (`w_down[e, :, j] = 0` + optional DC bias absorption).
    """

    def __init__(self, cfg: F3Wave3GPlasticityConfig, *, block_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.block_idx = int(block_idx)
        d_h, d_ff, n_e = cfg.hidden_dim, cfg.d_ff, cfg.n_experts
        eff_codes = _effective_fm8_codes(cfg.active_fm8_codes, cfg.unknown_fm8_policy)
        k_fm8 = len(eff_codes)
        std_in = 1.0 / math.sqrt(float(d_h))
        std_out = 1.0 / math.sqrt(float(d_ff))

        # Shared heavy expert tensors across Pass 1 & Pass 2 (+0 B heavy VRAM!)
        self.w_gate = nn.Parameter(
            _seeded_randn(
                (n_e, d_ff, d_h),
                seed=cfg.seed + 1000 + 31 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.w_up = nn.Parameter(
            _seeded_randn(
                (n_e, d_ff, d_h),
                seed=cfg.seed + 2000 + 31 * block_idx,
                std=std_in,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.w_down = nn.Parameter(
            _seeded_randn(
                (n_e, d_h, d_ff),
                seed=cfg.seed + 3000 + 31 * block_idx,
                std=std_out,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.b_down = nn.Parameter(torch.zeros((n_e, d_h), dtype=torch.float32))

        # Immutable L2-Init anchors for incoming expert weights (NEVER readout head!)
        self.register_buffer("w_gate_0", self.w_gate.detach().clone(), persistent=True)
        self.register_buffer("w_up_0", self.w_up.detach().clone(), persistent=True)

        # Independent per-pass Pre-LN and routers (`p in {0, 1}`)
        self.in_norms = nn.ModuleList([FP64RMSNorm(d_h) for _ in range(2)])
        self.routers = nn.ModuleList(
            [nn.Linear(d_h, n_e, bias=False, dtype=torch.float32) for _ in range(2)]
        )

        # Non-persistent FP64 EMA & DeepSeek-V3 Aux-Free balance buffers (mutated ONLY post-step!)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(eff_codes, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_balance_bias", torch.zeros((2, k_fm8, n_e), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_exp_load_ema", torch.zeros((2, k_fm8, n_e), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_has_load_ema", torch.zeros((2, k_fm8), dtype=torch.bool), persistent=False
        )
        self.register_buffer("_exp_age", torch.zeros((n_e,), dtype=torch.int64), persistent=False)
        self.register_buffer(
            "_swiglu_act_ema", torch.zeros((n_e, d_ff), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_swiglu_signed_ema", torch.zeros((n_e, d_ff), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_swiglu_age", torch.zeros((n_e, d_ff), dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_has_act_ema", torch.zeros((n_e,), dtype=torch.bool), persistent=False
        )

        self._pending_stats: dict[int, dict[str, Tensor]] = {}
        self._recycle_counter: int = 0

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        fp64_names = ("_balance_bias", "_exp_load_ema", "_swiglu_act_ema", "_swiglu_signed_ema")
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def assert_pre_ln_non_coupling(self) -> None:
        """Static guard (`3G-F345-K03`): confirm NO norm exists downstream of SwiGLU activation."""
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.LayerNorm, FP64LayerNorm, FP64RMSNorm)) and not name.startswith(
                "in_norms"
            ):
                raise RuntimeError(
                    f"PRE_LN_COUPLING_VIOLATION (Trap #1): unexpected norm {name!r} inside MoE"
                )

    def forward(
        self,
        x: Tensor,
        *,
        pass_idx: int,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        _fm8_checked: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Pure `forward()` (`0` buffer mutations, `0` host syncs, `0-ULP` FM-8 isolated)."""
        _reject_low_precision_dtype(x, "F3SharedSwiGLUMoEBlock.x")
        if x.ndim != 2 or int(x.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(f"Expected x [N, {self.cfg.hidden_dim}]; got {tuple(x.shape)}")
        p_i = _require_int(pass_idx, "pass_idx", min_value=0, max_value=1)
        n_rows = int(x.shape[0])
        dev = x.device
        vm = (
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(device=dev)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        if n_rows == 0:
            return x, {
                "router_ent": torch.zeros((), device=dev, dtype=torch.float64),
                "router_entropy_loss": torch.zeros((), device=dev, dtype=torch.float64),
                "gates": torch.zeros((0, self.cfg.n_experts), device=dev, dtype=x.dtype),
            }
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        match_np = pid.unsqueeze(1) == codes.unsqueeze(0)  # [N, K_fm8]
        known = match_np.any(dim=1)
        if not _fm8_checked and fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.cfg.unknown_fm8_policy,
                caller="F3SharedSwiGLUMoEBlock",
            )

        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x).all(dim=-1)
        x_safe = torch.where(ok.unsqueeze(-1), x, torch.zeros_like(x))
        x_n = self.in_norms[p_i](x_safe)

        logits = _lin_match(self.routers[p_i], x_n)  # [N, E]
        # Per-partition DeepSeek-V3 Aux-Free balance bias (`0-ULP` CN -> US isolated!)
        bias_row = torch.matmul(
            match_np.to(dtype=torch.float64),
            self._balance_bias[p_i].to(device=dev, dtype=torch.float64),
        ).to(dtype=x.dtype)
        aff = torch.sigmoid(logits)
        sel_scores = aff + bias_row
        top_idx = torch.topk(sel_scores, k=self.cfg.k_top, dim=-1).indices  # [N, k_top]
        top_mask = torch.zeros_like(logits)
        top_mask.scatter_(1, top_idx, 1.0)
        raw_g = aff * top_mask
        g_sum = raw_g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        gates = torch.where(ok.unsqueeze(-1), raw_g / g_sum, torch.zeros_like(raw_g))  # [N, E]

        # One-sided Router-Entropy Floor (FP64, zero penalty when entropy >= H_min!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            probs64 = torch.softmax(logits.to(dtype=torch.float64), dim=-1).clamp_min(1e-12)
            ok64 = ok.to(dtype=torch.float64)
            n_ok = ok64.sum()
            mean_p = torch.where(
                n_ok > 0.5,
                (probs64 * ok64.unsqueeze(-1)).sum(dim=0) / n_ok.clamp_min(1.0),
                torch.full(
                    (self.cfg.n_experts,),
                    1.0 / float(self.cfg.n_experts),
                    device=dev,
                    dtype=torch.float64,
                ),
            ).clamp_min(1e-12)
            router_ent = -(mean_p * torch.log(mean_p)).sum()
            h_min = float(self.cfg.router_entropy_min_frac) * math.log(float(self.cfg.n_experts))
            ent_shortfall = F.relu(h_min - router_ent)
            ent_loss = (
                float(self.cfg.router_entropy_weight)
                * ent_shortfall
                * ent_shortfall
                * (n_ok > 0.5).to(dtype=torch.float64)
            )

        # Shared SwiGLU expert bank evaluation (Pre-LN input `x_n`, ZERO norm after activation!)
        dt_x = x.dtype
        gate_pre = torch.einsum("nd,efd->nef", x_n, _match_dtype(self.w_gate, dt_x))  # [N, E, d_ff]
        up_pre = torch.einsum("nd,efd->nef", x_n, _match_dtype(self.w_up, dt_x))  # [N, E, d_ff]
        act = F.silu(gate_pre) * up_pre  # [N, E, d_ff]
        exp_out = torch.einsum("nef,edf->ned", act, _match_dtype(self.w_down, dt_x)) + _match_dtype(
            self.b_down, dt_x
        ).unsqueeze(0)
        y_moe = torch.einsum("ne,ned->nd", gates, exp_out)
        delta = torch.where(ok.unsqueeze(-1), y_moe, torch.zeros_like(x))

        # Cache detached per-step summary for post-step maintenance ONLY when training
        if self.training:
            with torch.no_grad():
                ok_np = (match_np & ok.unsqueeze(1)).to(dtype=torch.float64)  # [N, K_fm8]
                cnt_p = ok_np.sum(dim=0)  # [K_fm8]
                sel_f = (top_mask * ok.unsqueeze(-1).to(dtype=top_mask.dtype)).to(
                    dtype=torch.float64
                )
                load_pe = torch.matmul(ok_np.transpose(0, 1), sel_f) / cnt_p.clamp_min(
                    1.0
                ).unsqueeze(-1)  # [K_fm8, E]
                # Weighted expert activation statistics (strictly over routed rows!)
                route_w = sel_f  # [N, E]
                route_cnt = route_w.sum(dim=0)  # [E]
                act64 = act.detach().to(dtype=torch.float64)
                abs_mean = torch.einsum("ne,nef->ef", route_w, act64.abs()) / route_cnt.clamp_min(
                    1.0
                ).unsqueeze(-1)
                sgn_mean = torch.einsum("ne,nef->ef", route_w, act64) / route_cnt.clamp_min(
                    1.0
                ).unsqueeze(-1)
                self._pending_stats[p_i] = {
                    "cnt_p": cnt_p,
                    "load_pe": load_pe,
                    "route_cnt": route_cnt,
                    "abs_mean": abs_mean,
                    "sgn_mean": sgn_mean,
                }

        return delta, {
            "router_ent": router_ent.detach(),
            "router_entropy_loss": ent_loss,
            "gates": gates.detach(),
        }

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
        update_balance_bias: bool = True,
        pass2_weight: float | None = None,
    ) -> dict[str, Any]:
        """Update EMAs/balance biases and perform exact Zero-Shock Expert Revival & SwiGLU ReDo."""
        _require_bool(update_balance_bias, "update_balance_bias")
        w_p1 = (
            1.0
            if pass2_weight is None
            else _require_finite_float(pass2_weight, "pass2_weight", min_closed=0.0, max_closed=1.0)
        )
        w_pass = {0: 1.0, 1: w_p1}
        if not self.training:
            self._pending_stats.clear()
            return {"revived_experts": [], "recycled_swiglu_units": 0}

        cooldown = _is_in_cooldown(
            in_cooldown=in_cooldown,
            cur_epoch=cur_epoch,
            total_epochs=total_epochs,
            cooldown_epochs=self.cfg.cooldown_epochs,
        )
        beta_e = float(self.cfg.expert_load_ema_beta)
        beta_a = float(self.cfg.swiglu_act_ema_beta)
        target_load = float(self.cfg.k_top) / float(self.cfg.n_experts)
        lr_b = float(self.cfg.balance_bias_lr)
        dev = self._balance_bias.device

        # 1. Commit pending per-pass load EMAs & DeepSeek-V3 balance bias updates
        pending_items = list(self._pending_stats.items())
        has_any_valid_step = False
        w_rc_sum = torch.zeros((self.cfg.n_experts,), device=dev, dtype=torch.float64)
        abs_num = torch.zeros((self.cfg.n_experts, self.cfg.d_ff), device=dev, dtype=torch.float64)
        sgn_num = torch.zeros((self.cfg.n_experts, self.cfg.d_ff), device=dev, dtype=torch.float64)

        for p_i, st_d in pending_items:
            cnt_p = st_d["cnt_p"].to(device=dev)
            load_pe = st_d["load_pe"].to(device=dev)
            has_p = cnt_p > 0.5
            pass_has_valid = bool(has_p.any().item())
            if pass_has_valid and w_pass[p_i] > 0.0:
                has_any_valid_step = True
            first_p = has_p & (~self._has_load_ema[p_i])
            upd_p = has_p & self._has_load_ema[p_i]

            new_ema = torch.where(
                first_p.unsqueeze(-1),
                load_pe,
                torch.where(
                    upd_p.unsqueeze(-1),
                    beta_e * self._exp_load_ema[p_i] + (1.0 - beta_e) * load_pe,
                    self._exp_load_ema[p_i],
                ),
            )
            self._exp_load_ema[p_i].copy_(new_ema)
            self._has_load_ema[p_i].copy_(self._has_load_ema[p_i] | has_p)

            # DeepSeek-V3 auxiliary-loss-free sign update per FM-8 partition
            if update_balance_bias:
                err_pe = target_load - load_pe
                delta_b = lr_b * torch.sign(err_pe)
                new_b = torch.where(
                    has_p.unsqueeze(-1),
                    (self._balance_bias[p_i] + delta_b).clamp(-4.0, 4.0),
                    self._balance_bias[p_i],
                )
                self._balance_bias[p_i].copy_(new_b)

            # Accumulate gate-weighted SwiGLU activation stats (single EMA step per train step!)
            wp = w_pass[p_i]
            if wp > 0.0:
                rc = st_d["route_cnt"].to(device=dev)
                eff_rc = wp * rc
                w_rc_sum = w_rc_sum + eff_rc
                abs_num = abs_num + eff_rc.unsqueeze(-1) * st_d["abs_mean"].to(device=dev)
                sgn_num = sgn_num + eff_rc.unsqueeze(-1) * st_d["sgn_mean"].to(device=dev)

        has_e = w_rc_sum > 1e-12
        if bool(has_e.any().item()):
            denom_e = w_rc_sum.clamp_min(1e-12).unsqueeze(-1)
            abs_m = abs_num / denom_e
            sgn_m = sgn_num / denom_e
            first_e = has_e & (~self._has_act_ema)
            upd_e = has_e & self._has_act_ema
            self._swiglu_act_ema.copy_(
                torch.where(
                    first_e.unsqueeze(-1),
                    abs_m,
                    torch.where(
                        upd_e.unsqueeze(-1),
                        beta_a * self._swiglu_act_ema + (1.0 - beta_a) * abs_m,
                        self._swiglu_act_ema,
                    ),
                )
            )
            self._swiglu_signed_ema.copy_(
                torch.where(
                    first_e.unsqueeze(-1),
                    sgn_m,
                    torch.where(
                        upd_e.unsqueeze(-1),
                        beta_a * self._swiglu_signed_ema + (1.0 - beta_a) * sgn_m,
                        self._swiglu_signed_ema,
                    ),
                )
            )
            self._has_act_ema.copy_(self._has_act_ema | has_e)

        self._pending_stats.clear()
        if has_any_valid_step:
            self._exp_age.add_(1)
            self._swiglu_age.add_(1)

        if cooldown:
            return {"revived_experts": [], "recycled_swiglu_units": 0}

        revived_experts: list[int] = []
        recycled_units = 0
        std_in = 1.0 / math.sqrt(float(self.cfg.hidden_dim))

        # 2. Zero-Shock Dead-Expert Revival (`w_down[e] = 0`, router isolated -> exact 0-ULP!)
        pass_w_t = torch.tensor([w_pass[0], w_pass[1]], device=dev, dtype=torch.float64).view(
            2, 1, 1
        )
        ap_w = self._has_load_ema.to(dtype=torch.float64).unsqueeze(-1) * pass_w_t  # [2, K_fm8, 1]
        ap_w_sum = ap_w.sum()
        if float(ap_w_sum.item()) > 1e-12:
            mean_load_e = (self._exp_load_ema * ap_w).sum(dim=(0, 1)) / ap_w_sum.clamp_min(1e-12)
            thresh_e = float(self.cfg.expert_dormant_frac) * target_load
            dead_mask = (self._exp_age >= int(self.cfg.expert_mature_steps)) & (
                mean_load_e < thresh_e
            )
            dead_ids = [
                int(i) for i in torch.nonzero(dead_mask, as_tuple=False).reshape(-1).tolist()
            ]
            if dead_ids:
                for e_idx in dead_ids:
                    self._recycle_counter += 1
                    s_base = (
                        self.cfg.seed + 50000 + 100 * self.block_idx + 7 * self._recycle_counter
                    )
                    self.w_gate[e_idx].copy_(
                        _seeded_randn(
                            (self.cfg.d_ff, self.cfg.hidden_dim),
                            seed=s_base,
                            std=std_in,
                            device=self.w_gate.device,
                            dtype=self.w_gate.dtype,
                        )
                    )
                    self.w_up[e_idx].copy_(
                        _seeded_randn(
                            (self.cfg.d_ff, self.cfg.hidden_dim),
                            seed=s_base + 1,
                            std=std_in,
                            device=self.w_up.device,
                            dtype=self.w_up.dtype,
                        )
                    )
                    # Refresh L2-Init anchors on revived slices (zero drag back to dead weights!)
                    self.w_gate_0[e_idx].copy_(self.w_gate[e_idx].detach())
                    self.w_up_0[e_idx].copy_(self.w_up[e_idx].detach())
                    self.w_down[e_idx].zero_()
                    # Zero b_down only if strictly zero load; otherwise keep b_down to preserve DC
                    if float(mean_load_e[e_idx].item()) <= 1e-12:
                        self.b_down[e_idx].zero_()
                    self._exp_age[e_idx] = 0
                    self._swiglu_age[e_idx].zero_()
                    self._swiglu_act_ema[e_idx].zero_()
                    self._swiglu_signed_ema[e_idx].zero_()
                    self._has_act_ema[e_idx] = False
                    revived_experts.append(e_idx)
                zero_optimizer_param_slices(optimizer, self.w_gate, dead_ids, dim=0)
                zero_optimizer_param_slices(optimizer, self.w_up, dead_ids, dim=0)
                zero_optimizer_param_slices(optimizer, self.w_down, dead_ids, dim=0)
                zero_optimizer_param_slices(optimizer, self.b_down, dead_ids, dim=0)

        # 3. Zero-Shock SwiGLU Dormant-Channel `ReDo` (skip experts just revived above)
        revived_set = set(revived_experts)
        tau_s = float(self.cfg.swiglu_dormant_tau)
        for e_idx in range(self.cfg.n_experts):
            if e_idx in revived_set or not bool(self._has_act_ema[e_idx].item()):
                continue
            sc_e = self._swiglu_act_ema[e_idx]
            mean_e = float(sc_e.mean().item())
            if mean_e <= 1e-30:
                continue
            rel_e = sc_e / mean_e
            dorm_e = (self._swiglu_age[e_idx] >= int(self.cfg.swiglu_mature_steps)) & (
                rel_e < tau_s
            )
            j_ids = [int(j) for j in torch.nonzero(dorm_e, as_tuple=False).reshape(-1).tolist()]
            if not j_ids:
                continue
            for j in j_ids:
                self._recycle_counter += 1
                s_base = self.cfg.seed + 90000 + 100 * self.block_idx + 11 * self._recycle_counter
                # Optional exact first-order DC bias absorption (incl. Schedule-Free primal states!)
                sgn_j = float(self._swiglu_signed_ema[e_idx, j].item())
                if self.cfg.absorb_dc_bias and abs(sgn_j) > 1e-12:
                    _absorb_dc_bias_into_optimizer_primals_f3(
                        optimizer, self.b_down, self.w_down, e_idx, j, sgn_j
                    )
                    self.b_down[e_idx].add_(self.w_down[e_idx, :, j] * sgn_j)
                self.w_gate[e_idx, j].copy_(
                    _seeded_randn(
                        (self.cfg.hidden_dim,),
                        seed=s_base,
                        std=std_in,
                        device=self.w_gate.device,
                        dtype=self.w_gate.dtype,
                    )
                )
                self.w_up[e_idx, j].copy_(
                    _seeded_randn(
                        (self.cfg.hidden_dim,),
                        seed=s_base + 1,
                        std=std_in,
                        device=self.w_up.device,
                        dtype=self.w_up.dtype,
                    )
                )
                # Refresh L2-Init anchors on recycled SwiGLU channels
                self.w_gate_0[e_idx, j].copy_(self.w_gate[e_idx, j].detach())
                self.w_up_0[e_idx, j].copy_(self.w_up[e_idx, j].detach())
                self.w_down[e_idx, :, j].zero_()
                self._swiglu_age[e_idx, j] = 0
                self._swiglu_act_ema[e_idx, j] = mean_e
                self._swiglu_signed_ema[e_idx, j] = 0.0
                recycled_units += 1
            zero_optimizer_param_slices(
                optimizer, self.w_gate, j_ids, dim=1, outer_index=e_idx, outer_dim=0
            )
            zero_optimizer_param_slices(
                optimizer, self.w_up, j_ids, dim=1, outer_index=e_idx, outer_dim=0
            )
            zero_optimizer_param_slices(
                optimizer, self.w_down, j_ids, dim=2, outer_index=e_idx, outer_dim=0
            )

        return {
            "revived_experts": revived_experts,
            "recycled_swiglu_units": recycled_units,
        }


class F3L2TwoPassPlasticityModule(nn.Module):
    """Gonzalo's Canonical `L // 2` 2-Pass Financial Self-Encoding Engine for Standalone `F3`.

    - `enabled=False`: `0` params, `0` buffers, `0` RNG draws, exact `0-ULP` passthrough!
    - `enabled=True`: `M = n_phys_blocks` shared `(G1-DiffAttn, SwiGLU-MoE)` blocks executed
      over Pass 1 (`p=0`) -> Contractive `KM-FPR` Bridge -> Pass 2 (`p=1`, identical heavy
      `data_ptr()`, independent routers/norms/G1 gates) -> Single-Zero `pass2_gate` blend!
    """

    def __init__(self, config: F3Wave3GPlasticityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F3Wave3GPlasticityConfig()
        if not self.config.enabled:
            return
        d_h = self.config.hidden_dim
        self.attn_blocks = nn.ModuleList(
            [
                F3SharedG1DiffAttnBlock(self.config, block_idx=i)
                for i in range(self.config.n_phys_blocks)
            ]
        )
        self.moe_blocks = nn.ModuleList(
            [
                F3SharedSwiGLUMoEBlock(self.config, block_idx=i)
                for i in range(self.config.n_phys_blocks)
            ]
        )
        self.km_norm = FP64RMSNorm(d_h)
        # Invert alpha_km = 0.15 + 0.70 * sigmoid(logit)
        p_init = (float(self.config.km_alpha_init) - 0.15) / 0.70
        logit_init = math.log(p_init / (1.0 - p_init))
        self.km_logit = nn.Parameter(torch.tensor(logit_init, dtype=torch.float32))
        self.pass2_out_norm = FP64RMSNorm(d_h)
        # Exact Single-Zero Pass-2 gate (`0.0` step-0 diff, live step-1 gradient!)
        self.pass2_gate = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))

    def assert_pre_ln_non_coupling(self) -> None:
        if not self.config.enabled:
            return
        for moe in self.moe_blocks:
            moe.assert_pre_ln_non_coupling()

    def forward(
        self,
        x0: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        _reject_low_precision_dtype(x0, "F3L2TwoPassPlasticityModule.x0")
        if x0.ndim != 2 or int(x0.shape[1]) != self.config.hidden_dim:
            raise ValueError(f"Expected x0 [N, {self.config.hidden_dim}]; got {tuple(x0.shape)}")
        n_rows = int(x0.shape[0])
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask")
        if fm8_partition_ids is not None:
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids")
        if not self.config.enabled:
            return x0, {}
        dev = x0.device
        if n_rows == 0:
            alpha_km = (0.15 + 0.70 * torch.sigmoid(self.km_logit)).to(dtype=x0.dtype)
            z64 = torch.zeros((), device=dev, dtype=torch.float64)
            z_x = torch.zeros((), device=dev, dtype=x0.dtype)
            return x0, {
                "h_pass1": x0,
                "h_pass2": x0,
                "alpha_km": alpha_km.detach(),
                "router_ent": z64,
                "router_entropy_loss": z64,
                "attn_max_logit": z_x,
            }
        vm = (
            valid_mask.to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            fm8_partition_ids.to(device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        codes = self.attn_blocks[0]._fm8_codes.to(device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
        if fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.config.unknown_fm8_policy,
                caller="F3L2TwoPassPlasticityModule",
            )
        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x0).all(dim=-1)
        m_inv = 1.0 / float(self.config.n_phys_blocks)

        ent_loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
        max_logit = torch.zeros((), device=dev, dtype=x0.dtype)
        ent_vals: list[Tensor] = []

        # Pass 1 (`p = 0`, residual scale 1/M)
        h1 = torch.where(ok.unsqueeze(-1), x0, torch.zeros_like(x0))
        for blk_a, blk_m in zip(self.attn_blocks, self.moe_blocks, strict=True):
            da, da_d = blk_a(
                h1, pass_idx=0, valid_mask=ok, fm8_partition_ids=pid, _fm8_checked=True
            )
            h1 = h1 + m_inv * da
            dm, dm_d = blk_m(
                h1, pass_idx=0, valid_mask=ok, fm8_partition_ids=pid, _fm8_checked=True
            )
            h1 = h1 + m_inv * dm
            ent_loss_sum = ent_loss_sum + dm_d["router_entropy_loss"]
            ent_vals.append(dm_d["router_ent"])
            max_logit = torch.maximum(max_logit, da_d["attn_max_logit"])

        # Contractive KM-FPR Pass Bridge (`alpha_km in (0.15, 0.85)`)
        alpha_km = (0.15 + 0.70 * torch.sigmoid(self.km_logit)).to(dtype=x0.dtype)
        x0_safe = torch.where(ok.unsqueeze(-1), x0, torch.zeros_like(x0))
        h2 = self.km_norm((1.0 - alpha_km) * h1 + alpha_km * x0_safe)

        # Pass 2 (`p = 1`, SAME heavy weights, independent routers/norms/G1 gates, scale 1/(2M))
        m2_inv = 0.5 * m_inv
        for blk_a, blk_m in zip(self.attn_blocks, self.moe_blocks, strict=True):
            da, da_d = blk_a(
                h2, pass_idx=1, valid_mask=ok, fm8_partition_ids=pid, _fm8_checked=True
            )
            h2 = h2 + m2_inv * da
            dm, dm_d = blk_m(
                h2, pass_idx=1, valid_mask=ok, fm8_partition_ids=pid, _fm8_checked=True
            )
            h2 = h2 + m2_inv * dm
            ent_loss_sum = ent_loss_sum + dm_d["router_entropy_loss"]
            ent_vals.append(dm_d["router_ent"])
            max_logit = torch.maximum(max_logit, da_d["attn_max_logit"])

        # Exact Single-Zero Pass-2 gate (`0-ULP` at step 0, live non-saddle grad at step 1!)
        gate_eff = torch.tanh(self.pass2_gate).to(dtype=x0.dtype).unsqueeze(0)
        h_blend = h1 + gate_eff * self.pass2_out_norm(h2 - h1)
        h_out = torch.where(ok.unsqueeze(-1), h_blend, x0)

        mean_ent = torch.stack(ent_vals).mean()
        return h_out, {
            "h_pass1": torch.where(ok.unsqueeze(-1), h1, x0),
            "h_pass2": torch.where(ok.unsqueeze(-1), h2, x0),
            "alpha_km": alpha_km.detach(),
            "router_ent": mean_ent.detach(),
            "router_entropy_loss": ent_loss_sum / float(2 * self.config.n_phys_blocks),
            "attn_max_logit": max_logit.detach(),
        }

    def compute_plasticity_losses(self) -> dict[str, Tensor]:
        """Compute hidden Parseval + incoming `L2-Init` (strictly excluding readout heads!)."""
        if not self.config.enabled:
            z = torch.zeros((), dtype=torch.float64)
            return {"parseval_loss": z, "l2_init_loss": z, "total_loss": z}
        p_weights: list[Tensor] = []
        l2_pairs: list[tuple[str, Tensor, Tensor]] = []
        for idx, (blk_a, blk_m) in enumerate(zip(self.attn_blocks, self.moe_blocks, strict=True)):
            p_weights.extend(
                [
                    blk_a.q_proj.weight,
                    blk_a.k_proj.weight,
                    blk_a.v_proj.weight,
                    blk_m.w_gate,
                    blk_m.w_up,
                ]
            )
            l2_pairs.extend(
                [
                    (f"attn_{idx}.q_proj", blk_a.q_proj.weight, blk_a.q_proj_w0),
                    (f"attn_{idx}.k_proj", blk_a.k_proj.weight, blk_a.k_proj_w0),
                    (f"attn_{idx}.v_proj", blk_a.v_proj.weight, blk_a.v_proj_w0),
                    (f"moe_{idx}.w_gate", blk_m.w_gate, blk_m.w_gate_0),
                    (f"moe_{idx}.w_up", blk_m.w_up, blk_m.w_up_0),
                ]
            )
        p_loss = compute_parseval_orthogonality_loss(
            p_weights, target_scale=1.0, weight=self.config.parseval_weight
        )
        l2_loss = compute_l2_init_loss(
            l2_pairs, weight=self.config.l2_init_weight, forbid_readout_names=True
        )
        return {"parseval_loss": p_loss, "l2_init_loss": l2_loss, "total_loss": p_loss + l2_loss}

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, Any]:
        if not self.config.enabled:
            return {"revived_experts": 0, "recycled_swiglu_units": 0}
        tot_exp = 0
        tot_units = 0
        pass2_w = float(torch.tanh(self.pass2_gate).detach().abs().mean().item())
        for blk_m in self.moe_blocks:
            rep = blk_m.post_step_maintenance(
                optimizer=optimizer,
                in_cooldown=in_cooldown,
                cur_epoch=cur_epoch,
                total_epochs=total_epochs,
                pass2_weight=pass2_w,
            )
            tot_exp += len(rep["revived_experts"])
            tot_units += int(rep["recycled_swiglu_units"])
        return {"revived_experts": tot_exp, "recycled_swiglu_units": tot_units}


# ---------------------------------------------------------------------------
# Section 2: Standalone `F4` Wave 3G Plasticity (Bounded-tau ETD & Eligible Tools)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4Wave3GPlasticityConfig:
    """Configuration for standalone Wave 3G `F4` Liquid-ODE & 32-Tool plasticity (`0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F4"
    hidden_dim: int = 128
    n_tools: int = 32
    k_routed: int = 6
    tool_rank: int = 16
    use_l2_two_pass_tools: bool = True
    tau_min: float = 0.25
    tau_max: float = 4.0
    c_tau: float = 3.0
    lip_margin: float = 0.90
    tau_l2_init_weight: float = 2e-3
    use_levy_area_control: bool = True
    balance_bias_lr: float = 0.01
    tool_load_ema_beta: float = 0.95
    tool_elig_min_frac: float = 0.05
    tool_dormant_rel_frac: float = 0.05
    tool_mature_steps: int = 64
    rank_floor_target: float = 12.0
    rank_floor_weight: float = 0.01
    parseval_weight: float = 1e-3
    parseval_target_scale: float = 0.35
    cooldown_epochs: int = 2
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"
    seed: int = 42

    def __post_init__(self) -> None:
        fam = validate_wave3g_f345_family(self.family)
        if fam != "F4":
            raise ValueError(f"F4Wave3GPlasticityConfig requires family='F4'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        n_t = _require_int(self.n_tools, "n_tools", min_value=4, max_value=64)
        _require_int(self.k_routed, "k_routed", min_value=1, max_value=n_t)
        _require_int(self.tool_rank, "tool_rank", min_value=2, max_value=128)
        _require_bool(self.use_l2_two_pass_tools, "use_l2_two_pass_tools")
        t_min = _require_finite_float(self.tau_min, "tau_min", min_open=0.0, max_closed=10.0)
        _require_finite_float(self.tau_max, "tau_max", min_open=t_min, max_closed=100.0)
        _require_finite_float(self.c_tau, "c_tau", min_open=0.2, max_closed=4.9)
        _require_finite_float(self.lip_margin, "lip_margin", min_open=0.05, max_open=1.0)
        _require_finite_float(
            self.tau_l2_init_weight, "tau_l2_init_weight", min_closed=0.0, max_closed=10.0
        )
        _require_bool(self.use_levy_area_control, "use_levy_area_control")
        _require_finite_float(
            self.balance_bias_lr, "balance_bias_lr", min_closed=0.0, max_closed=1.0
        )
        _require_finite_float(
            self.tool_load_ema_beta, "tool_load_ema_beta", min_open=0.0, max_open=1.0
        )
        _require_finite_float(
            self.tool_elig_min_frac, "tool_elig_min_frac", min_open=0.0, max_closed=1.0
        )
        _require_finite_float(
            self.tool_dormant_rel_frac, "tool_dormant_rel_frac", min_open=0.0, max_closed=1.0
        )
        _require_int(self.tool_mature_steps, "tool_mature_steps", min_value=1, max_value=100000)
        _require_finite_float(
            self.rank_floor_target, "rank_floor_target", min_closed=1.0, max_closed=4096.0
        )
        _require_finite_float(
            self.rank_floor_weight, "rank_floor_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.parseval_weight, "parseval_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.parseval_target_scale, "parseval_target_scale", min_open=0.0, max_closed=5.0
        )
        _require_int(self.cooldown_epochs, "cooldown_epochs", min_value=0, max_value=100)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)
        _require_int(self.seed, "seed", min_value=0)

    @property
    def certified_contraction_bound(self) -> float:
        """Exact Euclidean contraction bound `L < 2*sqrt(tau_min*tau_max)/(tau_min+tau_max)`."""
        return (2.0 * math.sqrt(self.tau_min * self.tau_max)) / (self.tau_min + self.tau_max)


def compute_causal_levy_area_term(
    dr_t: Tensor,
    dv_t: Tensor,
    dr_prev: Tensor,
    dv_prev: Tensor,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute strictly causal depth-2 Lévy-area / Lie-bracket cross-term (`Log-NCDE`, `#1393`).

    `A_t = 0.5 * (dr_t * dv_prev - dv_t * dr_prev)`: anti-symmetric under path-order swap
    (`rally-then-vol-spike` vs `vol-spike-then-rally`), computed in IEEE FP64 -> input dtype.
    """
    for name, ten in (
        ("dr_t", dr_t),
        ("dv_t", dv_t),
        ("dr_prev", dr_prev),
        ("dv_prev", dv_prev),
    ):
        _reject_low_precision_dtype(ten, name)
    if not (dr_t.shape == dv_t.shape == dr_prev.shape == dv_prev.shape) or dr_t.ndim != 1:
        raise ValueError(
            f"All Lévy-area increment tensors must align on 1D [N]; got {tuple(dr_t.shape)}"
        )
    n_rows = int(dr_t.shape[0])
    dev = dr_t.device
    vm = (
        _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        if valid_mask is not None
        else torch.ones((n_rows,), device=dev, dtype=torch.bool)
    )
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        a64 = 0.5 * (
            dr_t.to(dtype=torch.float64) * dv_prev.to(dtype=torch.float64)
            - dv_t.to(dtype=torch.float64) * dr_prev.to(dtype=torch.float64)
        )
        ok = vm & torch.isfinite(a64)
        return torch.where(ok, a64, torch.zeros_like(a64)).to(dtype=dr_t.dtype)


class F4BoundedTauLiquidETDCell(nn.Module):
    """Unconditionally A-stable contractive ETD-Liquid cell with bounded `c_tau=3.0` plasticity.

    Guarantees:
      - `z_eff = c_tau * tanh(tau_proj(u_norm) / c_tau)` -> strictly `|z_eff| < c_tau <= 4.9`,
        eliminating `sigmoid'(z) < 0.0067` saturation (`0.0%` saturation at `|z| > 5`!).
      - Strictly `tau_min < tau < tau_max` -> preserves `certified_contraction_bound` identically!
      - Spectral-bounded forcing (`sigma_ub <= lip_margin * certified_contraction_bound`) via
        5-step FP64 repeated Gram squaring (zero cuSOLVER, zero nullspace blindspot).
    """

    def __init__(self, cfg: F4Wave3GPlasticityConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_h = cfg.hidden_dim
        self.u_norm = FP64RMSNorm(d_h)
        self.tau_proj = nn.Linear(d_h, d_h, bias=True, dtype=torch.float32)
        self.w_force_h = nn.Parameter(
            _seeded_randn(
                (d_h, d_h),
                seed=cfg.seed + 4101,
                std=0.35 / math.sqrt(float(d_h)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.w_force_u = nn.Parameter(
            _seeded_randn(
                (d_h, d_h),
                seed=cfg.seed + 4102,
                std=0.35 / math.sqrt(float(d_h)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.b_force = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))
        if cfg.use_levy_area_control:
            self.levy_proj = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))
        else:
            self.register_parameter("levy_proj", None)
        # Immutable L2-Init anchor for `tau_proj.weight` (zero-mean anchor for `tau_proj.bias`)
        self.register_buffer("tau_w0", self.tau_proj.weight.detach().clone(), persistent=True)
        self.register_buffer(
            "tau_b0", torch.zeros_like(self.tau_proj.bias.detach()), persistent=True
        )

    def _spectrally_bounded_weight(self, w: Tensor, *, max_lip: float) -> Tensor:
        sig_ub = _fp64_gram_spectral_upper_bound(w, n_squarings=5)
        scale = (float(max_lip) / sig_ub.clamp_min(float(max_lip))).to(dtype=w.dtype)
        return w * scale

    def forward(
        self,
        h: Tensor,
        u: Tensor,
        *,
        dt_eff: Tensor | float = 1.0,
        levy_area: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        _reject_low_precision_dtype(h, "F4BoundedTauLiquidETDCell.h")
        _reject_low_precision_dtype(u, "F4BoundedTauLiquidETDCell.u")
        if h.ndim != 2 or u.shape != h.shape or int(h.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(
                f"Expected h, u [N, {self.cfg.hidden_dim}]; got {tuple(h.shape)}, {tuple(u.shape)}"
            )
        n_rows = int(h.shape[0])
        dev = h.device
        vm = (
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        if isinstance(dt_eff, Tensor):
            _reject_low_precision_dtype(dt_eff, "dt_eff")
            if dt_eff.ndim != 1 or int(dt_eff.shape[0]) != n_rows:
                raise ValueError(f"dt_eff must be 1D ({n_rows},); got {tuple(dt_eff.shape)}")
            dt64 = dt_eff.to(device=dev, dtype=torch.float64)
            dt_ok = torch.isfinite(dt64) & (dt64 > 0.0)
            dt_safe = torch.where(dt_ok, dt64, torch.ones_like(dt64)).clamp(1e-4, 1e3).unsqueeze(-1)
        else:
            dt_f = _require_finite_float(dt_eff, "dt_eff", min_open=0.0, max_closed=1e3)
            dt_ok = torch.ones((n_rows,), device=dev, dtype=torch.bool)
            dt_safe = torch.full((n_rows, 1), dt_f, device=dev, dtype=torch.float64)

        if levy_area is not None:
            _reject_low_precision_dtype(levy_area, "levy_area")
            if levy_area.ndim != 1 or int(levy_area.shape[0]) != n_rows:
                raise ValueError(f"levy_area must be 1D ({n_rows},); got {tuple(levy_area.shape)}")

        if n_rows == 0:
            z64 = torch.zeros((), device=dev, dtype=torch.float64)
            return h, {
                "tau": torch.zeros((0, self.cfg.hidden_dim), device=dev, dtype=torch.float64),
                "z_tau_eff": torch.zeros((0, self.cfg.hidden_dim), device=dev, dtype=h.dtype),
                "tau_sat_pct": z64,
                "mean_tau_grad_sens": z64,
                "decay_max": z64,
            }

        ok = vm & dt_ok & torch.isfinite(h).all(dim=-1) & torch.isfinite(u).all(dim=-1)
        h_safe = torch.where(ok.unsqueeze(-1), h, torch.zeros_like(h))
        u_safe = torch.where(ok.unsqueeze(-1), u, torch.zeros_like(u))

        u_n = self.u_norm(u_safe)
        h_n = _unit_lipschitz_state_map(h_safe)
        if self.levy_proj is not None and levy_area is not None:
            la = torch.where(
                ok & torch.isfinite(levy_area),
                levy_area.to(device=dev, dtype=u.dtype),
                torch.zeros((n_rows,), device=dev, dtype=u.dtype),
            ).clamp(-10.0, 10.0)
            u_n = u_n + la.unsqueeze(-1) * _match_dtype(self.levy_proj, u.dtype).unsqueeze(0)

        # Bounded liquid time-constant logit softcap (`c_tau = 3.0`) -> 0.0% saturation!
        c_t = float(self.cfg.c_tau)
        z_raw = _lin_match(self.tau_proj, u_n)
        z_eff = c_t * torch.tanh(z_raw / c_t)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z64 = z_eff.to(dtype=torch.float64)
            sig64 = torch.sigmoid(z64)
            tau64 = (
                float(self.cfg.tau_min)
                + (float(self.cfg.tau_max) - float(self.cfg.tau_min)) * sig64
            )
            decay64 = torch.exp(-dt_safe / tau64)  # Strictly in (0, 1), unconditionally A-stable!

            # Certified unconditional Euclidean contraction bound on forcing operator:
            # ||J_h||_2 <= d_max + (1 - d_max) * lip_margin * certified_contraction_bound < 1.0!
            max_lip = float(self.cfg.lip_margin) * self.cfg.certified_contraction_bound
            w_h_b = self._spectrally_bounded_weight(
                self.w_force_h, max_lip=max_lip / float(self.cfg.tau_max)
            )
            w_u_b = self._spectrally_bounded_weight(self.w_force_u, max_lip=1.0)
            f_pre = (
                torch.matmul(
                    h_n.to(dtype=torch.float64), w_h_b.to(dtype=torch.float64).transpose(0, 1)
                )
                + torch.matmul(
                    u_n.to(dtype=torch.float64), w_u_b.to(dtype=torch.float64).transpose(0, 1)
                )
                + self.b_force.to(dtype=torch.float64).unsqueeze(0)
            )
            f_bounded = torch.tanh(f_pre)
            h_next64 = (
                decay64 * h_safe.to(dtype=torch.float64) + (1.0 - decay64) * tau64 * f_bounded
            )
            h_out = torch.where(ok.unsqueeze(-1), h_next64.to(dtype=h.dtype), h)

            # Analytical tau gradient sensitivity & saturation diagnostics (zero host syncs)
            d_sig_dz = sig64 * (1.0 - sig64)
            d_zeff_dzraw = 1.0 - torch.tanh(z_raw.detach().to(dtype=torch.float64) / c_t).square()
            tau_grad_sens = (
                (float(self.cfg.tau_max) - float(self.cfg.tau_min)) * d_sig_dz * d_zeff_dzraw
            )
            sat_pct = (z64.abs() > 5.0).to(dtype=torch.float64).mean() * 100.0

        return h_out, {
            "tau": tau64.detach(),
            "z_tau_eff": z_eff.detach(),
            "tau_sat_pct": sat_pct.detach(),
            "mean_tau_grad_sens": tau_grad_sens.mean().detach(),
            "decay_max": decay64.detach().amax(),
        }

    def compute_tau_l2_init_loss(self) -> Tensor:
        return compute_l2_init_loss(
            [
                ("f4.tau_proj.weight", self.tau_proj.weight, self.tau_w0),
                ("f4.tau_proj.bias", self.tau_proj.bias, self.tau_b0),
            ],
            weight=self.cfg.tau_l2_init_weight,
            forbid_readout_names=True,
        )


class F4EligibleOnlyToolPlasticityBank(nn.Module):
    """32-Tool SwiGLU bank with Eligibility-Conditioned Zero-Shock Revival (`0-ULP` `ERA_ABSENT`!).

    Guarantees:
      - Pre-LN (`in_norms[p]` BEFORE `tool_basis_in`, ZERO norm before `tool_out_gain`).
      - Pure `forward()` (`0` buffer mutations, `0` host syncs, `0-ULP` FM-8 isolated!).
      - Post-step revival checks ONLY eligible tools (`elig_ema >= tool_elig_min_frac`); sets
        `tool_out_gain[m] = 0.0` WITHOUT touching `routers[p]` (`0.000000e+00` forward shock!)
        and leaves ALL `ERA_ABSENT` slots 100% bit-exact (`0-ULP`) untouched!
      - Optional `L // 2` 2-pass shared-tool / independent-router refinement (`pass2_gate = 0`).
    """

    def __init__(self, cfg: F4Wave3GPlasticityConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d_h, n_t, r_t = cfg.hidden_dim, cfg.n_tools, cfg.tool_rank
        eff_codes = _effective_fm8_codes(cfg.active_fm8_codes, cfg.unknown_fm8_policy)
        k_fm8 = len(eff_codes)
        n_passes = 2 if cfg.use_l2_two_pass_tools else 1
        std_in = 1.0 / math.sqrt(float(d_h))
        std_out = 1.0 / math.sqrt(float(r_t))

        # Shared heavy tool bank across Pass 1 & Pass 2 (+0 B heavy VRAM!)
        self.tool_basis_in = nn.Parameter(
            _seeded_randn(
                (n_t, r_t, d_h),
                seed=cfg.seed + 6101,
                std=std_in,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.tool_bias_in = nn.Parameter(torch.zeros((n_t, r_t), dtype=torch.float32))
        self.tool_basis_out = nn.Parameter(
            _seeded_randn(
                (n_t, d_h, r_t),
                seed=cfg.seed + 6102,
                std=std_out,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.tool_out_gain = nn.Parameter(torch.ones((n_t,), dtype=torch.float32))

        # Independent per-pass Pre-LN & tool routers
        self.in_norms = nn.ModuleList([FP64RMSNorm(d_h) for _ in range(n_passes)])
        self.routers = nn.ModuleList(
            [nn.Linear(d_h, n_t, bias=False, dtype=torch.float32) for _ in range(n_passes)]
        )
        if cfg.use_l2_two_pass_tools:
            self.pass2_gate = nn.Parameter(torch.zeros((d_h,), dtype=torch.float32))
        else:
            self.register_parameter("pass2_gate", None)

        # Non-persistent FP64 EMA & balance bias buffers (mutated ONLY post-step!)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(eff_codes, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_balance_bias",
            torch.zeros((n_passes, k_fm8, n_t), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_tool_load_ema",
            torch.zeros((n_passes, k_fm8, n_t), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_tool_elig_ema",
            torch.zeros((n_passes, k_fm8, n_t), dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "_has_tool_ema", torch.zeros((n_passes, k_fm8), dtype=torch.bool), persistent=False
        )
        self.register_buffer("_tool_age", torch.zeros((n_t,), dtype=torch.int64), persistent=False)

        self._pending_stats: dict[int, dict[str, Tensor]] = {}
        self._recycle_counter: int = 0

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        fp64_names = ("_balance_bias", "_tool_load_ema", "_tool_elig_ema")
        snaps = {n: getattr(self, n) for n in fp64_names}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def assert_pre_ln_non_coupling(self) -> None:
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.LayerNorm, FP64LayerNorm, FP64RMSNorm)) and not name.startswith(
                "in_norms"
            ):
                raise RuntimeError(
                    f"PRE_LN_COUPLING_VIOLATION (Trap #1): unexpected norm {name!r} inside ToolBank"
                )

    def _single_pass(
        self,
        x_safe: Tensor,
        *,
        pass_idx: int,
        ok: Tensor,
        match_np: Tensor,
        elig: Tensor,
    ) -> Tensor:
        x_n = self.in_norms[pass_idx](x_safe)  # Pre-LN strictly BEFORE tool_basis_in!
        logits = _lin_match(self.routers[pass_idx], x_n)  # [N, T]
        bias_row = torch.matmul(
            match_np.to(dtype=torch.float64),
            self._balance_bias[pass_idx].to(device=x_safe.device, dtype=torch.float64),
        ).to(dtype=x_safe.dtype)
        aff = torch.sigmoid(logits)
        elig_ok = elig & ok.unsqueeze(-1)
        # Strictly zero score for ERA_ABSENT tools (-1e9 ensures never selected!)
        sel_scores = torch.where(elig_ok, aff + bias_row, torch.full_like(aff, -1e9))
        top_idx = torch.topk(sel_scores, k=self.cfg.k_routed, dim=-1).indices  # [N, k_routed]
        top_mask = torch.zeros_like(logits)
        top_mask.scatter_(1, top_idx, 1.0)
        # Sparse-era safety (`#914`): even if fewer than k_routed tools are eligible, mask out!
        top_mask = torch.where(elig_ok, top_mask, torch.zeros_like(top_mask))
        raw_g = aff * top_mask
        g_sum = raw_g.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        gates = torch.where(elig_ok, raw_g / g_sum, torch.zeros_like(raw_g))  # [N, T]

        # Low-rank tool bank evaluation + zeroable scalar `tool_out_gain[m]`!
        dt_x = x_safe.dtype
        z_in = torch.einsum("nd,trd->ntr", x_n, _match_dtype(self.tool_basis_in, dt_x)) + (
            _match_dtype(self.tool_bias_in, dt_x).unsqueeze(0)
        )
        act = F.silu(z_in)  # [N, T, R]
        t_out = torch.einsum(
            "ntr,tdr->ntd", act, _match_dtype(self.tool_basis_out, dt_x)
        ) * _match_dtype(self.tool_out_gain, dt_x).view(1, self.cfg.n_tools, 1)
        y_t = torch.einsum("nt,ntd->nd", gates, t_out)

        if self.training:
            with torch.no_grad():
                ok_np = (match_np & ok.unsqueeze(1)).to(dtype=torch.float64)  # [N, K_fm8]
                cnt_p = ok_np.sum(dim=0)  # [K_fm8]
                sel_f = top_mask.to(dtype=torch.float64)
                el_f = elig_ok.to(dtype=torch.float64)
                load_pt = torch.matmul(ok_np.transpose(0, 1), sel_f) / cnt_p.clamp_min(
                    1.0
                ).unsqueeze(-1)
                elig_pt = torch.matmul(ok_np.transpose(0, 1), el_f) / cnt_p.clamp_min(
                    1.0
                ).unsqueeze(-1)
                self._pending_stats[pass_idx] = {
                    "cnt_p": cnt_p,
                    "load_pt": load_pt,
                    "elig_pt": elig_pt,
                }
        return torch.where(ok.unsqueeze(-1), y_t, torch.zeros_like(x_safe))

    def forward(
        self,
        x: Tensor,
        *,
        eligible_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        _fm8_checked: bool = False,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        _reject_low_precision_dtype(x, "F4EligibleOnlyToolPlasticityBank.x")
        if x.ndim != 2 or int(x.shape[1]) != self.cfg.hidden_dim:
            raise ValueError(f"Expected x [N, {self.cfg.hidden_dim}]; got {tuple(x.shape)}")
        n_rows = int(x.shape[0])
        dev = x.device
        vm = (
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(device=dev)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        elig = (
            _require_bool_mask_2d(eligible_mask, n_rows, self.cfg.n_tools, "eligible_mask").to(
                device=dev
            )
            if eligible_mask is not None
            else torch.ones((n_rows, self.cfg.n_tools), device=dev, dtype=torch.bool)
        )
        if n_rows == 0:
            return x, {"h_pass1": x}
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        match_np = pid.unsqueeze(1) == codes.unsqueeze(0)
        known = match_np.any(dim=1)
        if not _fm8_checked and fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.cfg.unknown_fm8_policy,
                caller="F4EligibleOnlyToolPlasticityBank",
            )

        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x).all(dim=-1)
        x_safe = torch.where(ok.unsqueeze(-1), x, torch.zeros_like(x))

        d1 = self._single_pass(x_safe, pass_idx=0, ok=ok, match_np=match_np, elig=elig)
        h1 = x_safe + d1
        if self.pass2_gate is not None:
            d2 = self._single_pass(h1, pass_idx=1, ok=ok, match_np=match_np, elig=elig)
            g2 = torch.tanh(self.pass2_gate).to(dtype=x.dtype).unsqueeze(0)
            h_blend = h1 + g2 * d2
        else:
            h_blend = h1
        h_out = torch.where(ok.unsqueeze(-1), h_blend, x)
        return h_out, {"h_pass1": torch.where(ok.unsqueeze(-1), h1, x)}

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
        update_balance_bias: bool = True,
    ) -> dict[str, Any]:
        """Eligibility-conditioned zero-shock 32-tool revival (`0-ULP` immune on `ERA_ABSENT`!)."""
        _require_bool(update_balance_bias, "update_balance_bias")
        if not self.training:
            self._pending_stats.clear()
            return {"revived_tools": [], "era_absent_tools": []}

        cooldown = _is_in_cooldown(
            in_cooldown=in_cooldown,
            cur_epoch=cur_epoch,
            total_epochs=total_epochs,
            cooldown_epochs=self.cfg.cooldown_epochs,
        )
        beta = float(self.cfg.tool_load_ema_beta)
        lr_b = float(self.cfg.balance_bias_lr)
        dev = self._balance_bias.device
        n_passes = int(self._has_tool_ema.shape[0])
        if n_passes == 2 and self.pass2_gate is not None:
            w_p1 = float(torch.tanh(self.pass2_gate).detach().abs().mean().item())
            pass_w_list = [1.0, w_p1]
        else:
            pass_w_list = [1.0] * n_passes
        has_any_valid = False

        for p_i, st_d in list(self._pending_stats.items()):
            cnt_p = st_d["cnt_p"].to(device=dev)
            load_pt = st_d["load_pt"].to(device=dev)
            elig_pt = st_d["elig_pt"].to(device=dev)
            has_p = cnt_p > 0.5
            if bool(has_p.any().item()) and pass_w_list[p_i] > 0.0:
                has_any_valid = True
            first_p = has_p & (~self._has_tool_ema[p_i])
            upd_p = has_p & self._has_tool_ema[p_i]

            self._tool_load_ema[p_i].copy_(
                torch.where(
                    first_p.unsqueeze(-1),
                    load_pt,
                    torch.where(
                        upd_p.unsqueeze(-1),
                        beta * self._tool_load_ema[p_i] + (1.0 - beta) * load_pt,
                        self._tool_load_ema[p_i],
                    ),
                )
            )
            self._tool_elig_ema[p_i].copy_(
                torch.where(
                    first_p.unsqueeze(-1),
                    elig_pt,
                    torch.where(
                        upd_p.unsqueeze(-1),
                        beta * self._tool_elig_ema[p_i] + (1.0 - beta) * elig_pt,
                        self._tool_elig_ema[p_i],
                    ),
                )
            )
            self._has_tool_ema[p_i].copy_(self._has_tool_ema[p_i] | has_p)

            # DeepSeek-V3 balance bias ONLY on eligible tools (`ERA_ABSENT` bias stays 0-ULP!)
            if update_balance_bias:
                elig_active = elig_pt >= float(self.cfg.tool_elig_min_frac)
                n_elig_p = (
                    elig_active.to(dtype=torch.float64).sum(dim=-1, keepdim=True).clamp_min(1.0)
                )
                target_pt = float(self.cfg.k_routed) / n_elig_p
                cond_load = load_pt / elig_pt.clamp_min(1e-6)
                step_b = lr_b * torch.sign(target_pt - cond_load)
                upd_mask = has_p.unsqueeze(-1) & elig_active
                self._balance_bias[p_i].copy_(
                    torch.where(
                        upd_mask,
                        (self._balance_bias[p_i] + step_b).clamp(-4.0, 4.0),
                        self._balance_bias[p_i],
                    )
                )

        self._pending_stats.clear()
        pass_w_t = torch.tensor(pass_w_list, device=dev, dtype=torch.float64).view(n_passes, 1, 1)
        ap_w = self._has_tool_ema.to(dtype=torch.float64).unsqueeze(-1) * pass_w_t
        ap_w_sum = ap_w.sum()
        if float(ap_w_sum.item()) <= 1e-12:
            return {"revived_tools": [], "era_absent_tools": []}

        # Aggregate eligibility weighted strictly by active pass output participation!
        mean_elig_t = (self._tool_elig_ema * ap_w).sum(dim=(0, 1)) / ap_w_sum.clamp_min(1e-12)
        mean_load_t = (self._tool_load_ema * ap_w).sum(dim=(0, 1)) / ap_w_sum.clamp_min(1e-12)
        elig_set_mask = mean_elig_t >= float(self.cfg.tool_elig_min_frac)
        era_absent_ids = [
            int(m) for m in torch.nonzero(~elig_set_mask, as_tuple=False).reshape(-1).tolist()
        ]
        # Increment age ONLY for eligible tools on steps with valid rows (`ERA_ABSENT` untouched!)
        if has_any_valid:
            self._tool_age.copy_(self._tool_age + elig_set_mask.to(dtype=torch.int64))

        if cooldown or not bool(elig_set_mask.any().item()):
            return {"revived_tools": [], "era_absent_tools": era_absent_ids}

        # Eligibility-conditioned utilization rho_m = load_m / (elig_m + 1e-6) ONLY over E!
        rho_t = mean_load_t / (mean_elig_t + 1e-6)
        rho_mean_elig = float(rho_t[elig_set_mask].mean().item())
        thresh = float(self.cfg.tool_dormant_rel_frac) * max(rho_mean_elig, 1e-9)
        revive_mask = (
            elig_set_mask & (self._tool_age >= int(self.cfg.tool_mature_steps)) & (rho_t < thresh)
        )
        revive_ids = [
            int(m) for m in torch.nonzero(revive_mask, as_tuple=False).reshape(-1).tolist()
        ]
        if not revive_ids:
            return {"revived_tools": [], "era_absent_tools": era_absent_ids}

        std_in = 1.0 / math.sqrt(float(self.cfg.hidden_dim))
        for m_idx in revive_ids:
            self._recycle_counter += 1
            s_base = self.cfg.seed + 70000 + 13 * self._recycle_counter
            self.tool_basis_in[m_idx].copy_(
                _seeded_randn(
                    (self.cfg.tool_rank, self.cfg.hidden_dim),
                    seed=s_base,
                    std=std_in,
                    device=self.tool_basis_in.device,
                    dtype=self.tool_basis_in.dtype,
                )
            )
            self.tool_bias_in[m_idx].zero_()
            # Exact zero-shock revival: zero scalar `tool_out_gain[m]` WITHOUT mutating routers!
            self.tool_out_gain[m_idx] = 0.0
            self._tool_age[m_idx] = 0

        zero_optimizer_param_slices(optimizer, self.tool_basis_in, revive_ids, dim=0)
        zero_optimizer_param_slices(optimizer, self.tool_bias_in, revive_ids, dim=0)
        zero_optimizer_param_slices(optimizer, self.tool_out_gain, revive_ids, dim=0)
        return {"revived_tools": revive_ids, "era_absent_tools": era_absent_ids}


class F4GramRankFloorFP64(nn.Module):
    """FM-8-isolated one-sided FP64 Gram participation-ratio rank-floor regularizer (`O(N*D^2)`)."""

    def __init__(
        self,
        *,
        r_target: float = 12.0,
        weight: float = 0.01,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask",
    ) -> None:
        super().__init__()
        self.r_target = _require_finite_float(
            r_target, "r_target", min_closed=1.0, max_closed=4096.0
        )
        self.weight = _require_finite_float(weight, "weight", min_closed=0.0, max_closed=10.0)
        pol = _require_unknown_fm8_policy(unknown_fm8_policy)
        self.unknown_fm8_policy: Literal["mask", "auto", "raise"] = pol
        codes = _effective_fm8_codes(active_fm8_codes, pol)
        self.register_buffer("_fm8_codes", torch.tensor(codes, dtype=torch.int64), persistent=False)

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        _fm8_checked: bool = False,
    ) -> tuple[Tensor, Tensor]:
        _reject_low_precision_dtype(h, "F4GramRankFloorFP64.h")
        if h.ndim != 2:
            raise ValueError(f"F4GramRankFloorFP64.h must be 2D [N, D]; got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        dev = h.device
        vm = (
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(device=dev)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        if n_rows > 0:
            known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
            if not _fm8_checked and fm8_partition_ids is not None:
                _check_unknown_fm8_raise(
                    pid,
                    known,
                    vm,
                    policy=self.unknown_fm8_policy,
                    caller="F4GramRankFloorFP64",
                )
        else:
            known = torch.zeros((0,), device=dev, dtype=torch.bool)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h64 = h.to(dtype=torch.float64)
            ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(h64).all(dim=-1)
            loss_sum = torch.zeros((), device=dev, dtype=torch.float64)
            pr_sum = torch.zeros((), device=dev, dtype=torch.float64)
            active_cnt = torch.zeros((), device=dev, dtype=torch.float64)

            for k_i in range(int(codes.shape[0])):
                m_k = ok & (pid == codes[k_i])
                mf = m_k.to(dtype=torch.float64)
                cnt = mf.sum()
                has_k = cnt >= 2.0
                safe_h = torch.where(m_k.unsqueeze(-1), h64, torch.zeros_like(h64))
                mean_k = safe_h.sum(dim=0, keepdim=True) / cnt.clamp_min(1.0)
                hc = torch.where(m_k.unsqueeze(-1), safe_h - mean_k, torch.zeros_like(safe_h))
                gram = (hc.transpose(0, 1) @ hc) / cnt.clamp_min(1.0)
                tr = torch.diagonal(gram).sum()
                tr2 = gram.square().sum()
                pr = torch.where(
                    has_k & (tr2 > 1e-24), (tr * tr) / tr2.clamp_min(1e-24), torch.zeros_like(tr)
                )
                shortfall = F.relu(self.r_target - pr)
                loss_k = torch.where(
                    has_k, self.weight * shortfall * shortfall, torch.zeros_like(pr)
                )
                loss_sum = loss_sum + loss_k
                pr_sum = pr_sum + torch.where(has_k, pr, torch.zeros_like(pr))
                active_cnt = active_cnt + has_k.to(dtype=torch.float64)

            mean_pr = torch.where(
                active_cnt > 0.5, pr_sum / active_cnt.clamp_min(1.0), torch.zeros_like(pr_sum)
            )
            mean_loss = torch.where(
                active_cnt > 0.5, loss_sum / active_cnt.clamp_min(1.0), torch.zeros_like(loss_sum)
            )
            return mean_loss, mean_pr.detach()


class F4Wave3GPlasticityBlock(nn.Module):
    """Standalone `F4` Wave 3G block (`Bounded-tau ETD` + `Eligible Tools` + `RankFloor`)."""

    def __init__(self, config: F4Wave3GPlasticityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F4Wave3GPlasticityConfig()
        if not self.config.enabled:
            return
        self.etd_cell = F4BoundedTauLiquidETDCell(self.config)
        self.tool_bank = F4EligibleOnlyToolPlasticityBank(self.config)
        self.rank_floor = F4GramRankFloorFP64(
            r_target=self.config.rank_floor_target,
            weight=self.config.rank_floor_weight,
            active_fm8_codes=self.config.active_fm8_codes,
            unknown_fm8_policy=self.config.unknown_fm8_policy,
        )

    def assert_pre_ln_non_coupling(self) -> None:
        if self.config.enabled:
            self.tool_bank.assert_pre_ln_non_coupling()

    def forward(
        self,
        h: Tensor,
        u: Tensor | None = None,
        *,
        dt_eff: Tensor | float = 1.0,
        levy_area: Tensor | None = None,
        eligible_mask: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        _reject_low_precision_dtype(h, "F4Wave3GPlasticityBlock.h")
        if h.ndim != 2 or int(h.shape[1]) != self.config.hidden_dim:
            raise ValueError(f"Expected h [N, {self.config.hidden_dim}]; got {tuple(h.shape)}")
        n_rows = int(h.shape[0])
        if u is not None:
            _reject_low_precision_dtype(u, "F4Wave3GPlasticityBlock.u")
            if u.shape != h.shape:
                raise ValueError(f"Expected u shape {tuple(h.shape)}; got {tuple(u.shape)}")
        if isinstance(dt_eff, Tensor):
            _reject_low_precision_dtype(dt_eff, "dt_eff")
            if dt_eff.ndim != 1 or int(dt_eff.shape[0]) != n_rows:
                raise ValueError(f"dt_eff must be 1D ({n_rows},); got {tuple(dt_eff.shape)}")
        else:
            _require_finite_float(dt_eff, "dt_eff", min_open=0.0, max_closed=1e3)
        if levy_area is not None:
            _reject_low_precision_dtype(levy_area, "levy_area")
            if levy_area.ndim != 1 or int(levy_area.shape[0]) != n_rows:
                raise ValueError(f"levy_area must be 1D ({n_rows},); got {tuple(levy_area.shape)}")
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask")
        if fm8_partition_ids is not None:
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids")
        if eligible_mask is not None:
            _require_bool_mask_2d(eligible_mask, n_rows, self.config.n_tools, "eligible_mask")
        if not self.config.enabled:
            return h, {}
        dev = h.device
        if n_rows == 0:
            z64 = torch.zeros((), device=dev, dtype=torch.float64)
            return h, {
                "tau": torch.zeros((0, self.config.hidden_dim), device=dev, dtype=torch.float64),
                "z_tau_eff": torch.zeros((0, self.config.hidden_dim), device=dev, dtype=h.dtype),
                "tau_sat_pct": z64,
                "mean_tau_grad_sens": z64,
                "decay_max": z64,
                "h_pass1": h,
                "rank_floor_loss": z64,
                "mean_pr": z64,
            }
        vm = (
            valid_mask.to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            fm8_partition_ids.to(device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        codes = self.tool_bank._fm8_codes.to(device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
        if fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.config.unknown_fm8_policy,
                caller="F4Wave3GPlasticityBlock",
            )
        eff_vm = vm & known & (pid != FM8_PADDING_CODE)
        u_in = u if u is not None else h
        h_tools, tb_diag = self.tool_bank(
            h,
            eligible_mask=eligible_mask,
            valid_mask=eff_vm,
            fm8_partition_ids=pid,
            _fm8_checked=True,
        )
        h_etd, etd_diag = self.etd_cell(
            h_tools,
            u_in,
            dt_eff=dt_eff,
            levy_area=levy_area,
            valid_mask=eff_vm,
        )
        rf_loss, mean_pr = self.rank_floor(
            h_etd, valid_mask=eff_vm, fm8_partition_ids=pid, _fm8_checked=True
        )
        diag = {
            **etd_diag,
            **tb_diag,
            "rank_floor_loss": rf_loss,
            "mean_pr": mean_pr,
        }
        return h_etd, diag

    def compute_plasticity_losses(self) -> dict[str, Tensor]:
        if not self.config.enabled:
            z = torch.zeros((), dtype=torch.float64)
            return {"tau_l2_init_loss": z, "parseval_loss": z, "total_loss": z}
        tau_l2 = self.etd_cell.compute_tau_l2_init_loss()
        p_loss = compute_parseval_orthogonality_loss(
            [self.etd_cell.w_force_h, self.etd_cell.w_force_u, self.tool_bank.tool_basis_in],
            target_scale=self.config.parseval_target_scale,
            weight=self.config.parseval_weight,
        )
        return {"tau_l2_init_loss": tau_l2, "parseval_loss": p_loss, "total_loss": tau_l2 + p_loss}

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, Any]:
        if not self.config.enabled:
            return {"revived_tools": [], "era_absent_tools": []}
        return self.tool_bank.post_step_maintenance(
            optimizer=optimizer,
            in_cooldown=in_cooldown,
            cur_epoch=cur_epoch,
            total_epochs=total_epochs,
        )


# ---------------------------------------------------------------------------
# Section 3: Standalone `F5` Wave 3G Plasticity (`TabM` QR/ReDo, `BRO` Critic, EWC S&P)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5Wave3GPlasticityConfig:
    """Configuration for standalone Wave 3G `F5` `TabM` & `BRO Pre-LN` RL Critic (`0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F5"
    in_dim: int = 128
    tabm_k: int = 8
    tabm_hidden_dim: int = 64
    n_horizons: int = 4
    tabm_dropout: float = 0.20
    w2_init_scale: float = 0.05
    qr_init_scale: float = 0.15
    l2_init_weight: float = 2e-3
    cos_div_weight: float = 1e-3
    redo_act_ema_beta: float = 0.95
    redo_dormant_tau: float = 0.05
    redo_mature_steps: int = 64
    absorb_dc_bias: bool = True
    tabm_activation: Literal["relu", "silu"] = "relu"
    critic_state_dim: int = 32
    critic_action_dim: int = 8
    critic_hidden_dim: int = 64
    critic_ensemble_size: int = 5
    critic_l2_init_weight: float = 1e-3
    critic_redo_mature_steps: int = 64
    critic_redo_tau: float = 0.05
    cooldown_epochs: int = 2
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"
    seed: int = 42

    def __post_init__(self) -> None:
        fam = validate_wave3g_f345_family(self.family)
        if fam != "F5":
            raise ValueError(f"F5Wave3GPlasticityConfig requires family='F5'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        _require_int(self.in_dim, "in_dim", min_value=8, max_value=4096)
        if self.tabm_k not in (4, 8, 16):
            raise ValueError(f"tabm_k must be in (4, 8, 16); got {self.tabm_k}")
        _require_int(self.tabm_hidden_dim, "tabm_hidden_dim", min_value=4, max_value=1024)
        _require_int(self.n_horizons, "n_horizons", min_value=1, max_value=16)
        _require_finite_float(self.tabm_dropout, "tabm_dropout", min_closed=0.0, max_open=1.0)
        _require_finite_float(self.w2_init_scale, "w2_init_scale", min_open=0.0, max_closed=1.0)
        _require_finite_float(self.qr_init_scale, "qr_init_scale", min_open=0.0, max_closed=1.0)
        _require_finite_float(
            self.l2_init_weight, "l2_init_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.cos_div_weight, "cos_div_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.redo_act_ema_beta, "redo_act_ema_beta", min_open=0.0, max_open=1.0
        )
        _require_finite_float(
            self.redo_dormant_tau, "redo_dormant_tau", min_open=0.0, max_closed=1.0
        )
        _require_int(self.redo_mature_steps, "redo_mature_steps", min_value=1, max_value=100000)
        _require_bool(self.absorb_dc_bias, "absorb_dc_bias")
        if self.tabm_activation not in ("relu", "silu"):
            raise ValueError(
                f"tabm_activation must be 'relu' or 'silu'; got {self.tabm_activation!r}"
            )
        _require_int(self.critic_state_dim, "critic_state_dim", min_value=2, max_value=2048)
        _require_int(self.critic_action_dim, "critic_action_dim", min_value=1, max_value=512)
        _require_int(self.critic_hidden_dim, "critic_hidden_dim", min_value=4, max_value=1024)
        _require_int(self.critic_ensemble_size, "critic_ensemble_size", min_value=1, max_value=16)
        _require_finite_float(
            self.critic_l2_init_weight, "critic_l2_init_weight", min_closed=0.0, max_closed=10.0
        )
        _require_int(
            self.critic_redo_mature_steps, "critic_redo_mature_steps", min_value=1, max_value=100000
        )
        _require_finite_float(self.critic_redo_tau, "critic_redo_tau", min_open=0.0, max_closed=1.0)
        _require_int(self.cooldown_epochs, "cooldown_epochs", min_value=0, max_value=100)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)
        _require_int(self.seed, "seed", min_value=0)


def build_qr_orthogonal_simplex_adapters(
    k_members: int,
    dim: int,
    *,
    scale: float = 0.15,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Build exact zero-sum QR-orthogonal simplex adapters `1 + c * S` in IEEE FP64.

    When `dim >= k_members - 1`, satisfies:
      - `mean_k(S[k]) == 0` (`0` mean bias on initialization),
      - exact pairwise off-diagonal cosine `cos(S[i], S[j]) == -1 / (K - 1)` for all `i != j`!
    """
    k_m = _require_int(k_members, "k_members", min_value=2, max_value=64)
    d_m = _require_int(dim, "dim", min_value=2, max_value=4096)
    sc = _require_finite_float(scale, "scale", min_open=0.0, max_closed=1.0)
    if not isinstance(dtype, torch.dtype) or dtype not in _ALLOWED_FLOAT_DTYPES:
        raise ValueError(
            f"STRICT_IEEE_FP32_FP64_VIOLATION (#1934): build_qr_orthogonal_simplex_adapters "
            f"has unsupported dtype {dtype!r}; only torch.float32 and torch.float64 are permitted."
        )
    gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0x7FFFFFFFFFFFFFFF)
    # Build (K-1)-dimensional regular simplex in R^{K x (K-1)}, then embed isometrically into R^D!
    # Centering I_K gives exact Gram matrix I_K - (1/K) 1 1^T with off-diagonal cosine -1/(K-1)!
    eye_k = torch.eye(k_m, dtype=torch.float64)
    centered = eye_k - (1.0 / float(k_m))
    # Orthonormal basis U_s in R^{K x (K-1)} via SVD of centered simplex
    u_s, s_s, _ = torch.linalg.svd(centered, full_matrices=False)
    r_eff = min(k_m - 1, d_m)
    simplex_basis = u_s[:, :r_eff] * s_s[:r_eff].unsqueeze(0)  # [K, r_eff]
    # Random orthogonal embedding Q_d in R^{D x r_eff} via FP64 QR
    rand_d = torch.randn((d_m, r_eff), generator=gen, dtype=torch.float64)
    q_d, _ = torch.linalg.qr(rand_d, mode="reduced")  # [D, r_eff], Q_d^T Q_d = I_{r_eff}
    pert = simplex_basis @ q_d.transpose(0, 1)  # [K, D]
    # Normalize each row to exact RMS `sc` (preserves exact -1/(K-1) off-diagonal cosine!)
    row_rms = torch.sqrt(pert.square().mean(dim=-1, keepdim=True)).clamp_min(1e-12)
    adapters = 1.0 + sc * (pert / row_rms)
    return adapters.to(dtype=dtype)


class F5OrthogonalQRTabMPlasticityHead(nn.Module):
    """Standalone `F5` `TabM-mini+` with immutable QR-orthogonal `L2-Init` & `0-ULP` `h1` `ReDo`.

    Enforces:
      - Pre-LN (`pre_norm` strictly BEFORE `w1`, NEVER between `h1` and `w2` -> Trap #1 blocked!).
      - Immutable QR simplex anchors `r1_0, r_skip_0` (`persistent=True`, exact `-1/(K-1)` cosine!).
      - `L2-Init` strictly on `(r1, r_skip, s1, r2, w1)`, NEVER on readout `w2` (Theorem 1.2!).
      - Small `0.05 / sqrt(H)` `w2` init + training-only `Dropout(p)` (`0-ULP` eval parity!).
      - Post-step `0-ULP` `h1` `ReDo` (`w2[:, :, j] = 0` across all `K` members & `O` horizons!).
    """

    def __init__(self, config: F5Wave3GPlasticityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5Wave3GPlasticityConfig()
        if not self.config.enabled:
            return
        d_in = self.config.in_dim
        k_m = self.config.tabm_k
        h_dim = self.config.tabm_hidden_dim
        n_o = self.config.n_horizons

        self.pre_norm = FP64RMSNorm(d_in)
        r1_init = build_qr_orthogonal_simplex_adapters(
            k_m, d_in, scale=self.config.qr_init_scale, seed=self.config.seed + 8101
        )
        r_skip_init = build_qr_orthogonal_simplex_adapters(
            k_m, d_in, scale=self.config.qr_init_scale, seed=self.config.seed + 8102
        )
        w1_init = _seeded_randn(
            (h_dim, d_in),
            seed=self.config.seed + 8103,
            std=1.0 / math.sqrt(float(d_in)),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        w2_init = _seeded_randn(
            (k_m, n_o, h_dim),
            seed=self.config.seed + 8104,
            std=float(self.config.w2_init_scale) / math.sqrt(float(h_dim)),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        w_skip_init = _seeded_randn(
            (n_o, d_in),
            seed=self.config.seed + 8105,
            std=float(self.config.w2_init_scale) / math.sqrt(float(d_in)),
            device=torch.device("cpu"),
            dtype=torch.float32,
        )

        self.r1 = nn.Parameter(r1_init.clone())
        self.r_skip = nn.Parameter(r_skip_init.clone())
        self.w1 = nn.Parameter(w1_init.clone())
        self.s1 = nn.Parameter(torch.ones((k_m, h_dim), dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros((k_m, h_dim), dtype=torch.float32))
        self.r2 = nn.Parameter(torch.ones((k_m, h_dim), dtype=torch.float32))
        self.w2 = nn.Parameter(w2_init)
        self.b2 = nn.Parameter(torch.zeros((k_m, n_o), dtype=torch.float32))
        self.w_skip = nn.Parameter(w_skip_init)

        # Immutable persistent QR & w1 L2-Init anchors (readout w2 & w_skip NEVER anchored here!)
        self.register_buffer("r1_0", r1_init, persistent=True)
        self.register_buffer("r_skip_0", r_skip_init, persistent=True)
        self.register_buffer("w1_0", w1_init, persistent=True)
        self.register_buffer(
            "ones_kh", torch.ones((k_m, h_dim), dtype=torch.float32), persistent=True
        )

        # Non-persistent FP64 ReDo tracking & FM-8 partition buffers (mutated ONLY post-step!)
        eff_codes = _effective_fm8_codes(
            self.config.active_fm8_codes, self.config.unknown_fm8_policy
        )
        self.register_buffer(
            "_fm8_codes", torch.tensor(eff_codes, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "_h1_act_ema", torch.zeros((h_dim,), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_h1_signed_ema", torch.zeros((k_m, h_dim), dtype=torch.float64), persistent=False
        )
        self.register_buffer("_h1_age", torch.zeros((h_dim,), dtype=torch.int64), persistent=False)
        self.register_buffer("_has_h1_ema", torch.zeros((), dtype=torch.bool), persistent=False)

        self._pending_h1_stats: dict[str, Tensor] | None = None
        self._recycle_counter: int = 0

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        snaps = {n: getattr(self, n) for n in ("_h1_act_ema", "_h1_signed_ema")}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    def assert_pre_ln_non_coupling(self) -> None:
        if not self.config.enabled:
            return
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.LayerNorm, FP64LayerNorm, FP64RMSNorm)) and name != "pre_norm":
                raise RuntimeError(
                    f"PRE_LN_COUPLING_VIOLATION (Trap #1): unexpected norm {name!r} inside TabM"
                )

    def r1_offdiag_cosine_fp64(self) -> Tensor:
        """Return mean off-diagonal cosine of `(r1 - 1)` in FP64 (ideal = `-1 / (K - 1)`)."""
        with torch.amp.autocast(device_type=self.r1.device.type, enabled=False):
            d = self.r1.to(dtype=torch.float64) - 1.0
            dn = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_m = dn @ dn.transpose(0, 1)
            k_m = int(cos_m.shape[0])
            off = ~torch.eye(k_m, device=cos_m.device, dtype=torch.bool)
            return cos_m[off].mean()

    def forward(
        self,
        x_a: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _reject_low_precision_dtype(x_a, "F5OrthogonalQRTabMPlasticityHead.x_a")
        if x_a.ndim != 2 or int(x_a.shape[1]) != self.config.in_dim:
            raise ValueError(f"Expected x_a [N, {self.config.in_dim}]; got {tuple(x_a.shape)}")
        n_rows = int(x_a.shape[0])
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask")
        if fm8_partition_ids is not None:
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids")
        if not self.config.enabled:
            return {"tabm_passthrough": x_a}

        dev = x_a.device
        if n_rows == 0:
            k_m = self.config.tabm_k
            n_o = self.config.n_horizons
            return {
                "tabm_members": torch.zeros((0, k_m, n_o), device=dev, dtype=x_a.dtype),
                "tabm_mu_a": torch.zeros((0, n_o), device=dev, dtype=x_a.dtype),
                "tabm_epistemic_var": torch.zeros((0, n_o), device=dev, dtype=x_a.dtype),
                "u_f5": torch.zeros((0,), device=dev, dtype=x_a.dtype),
                "tabm_dir_consensus": torch.zeros((0, n_o), device=dev, dtype=x_a.dtype),
                "r1_offdiag_cos": self.r1_offdiag_cosine_fp64().detach(),
            }

        vm = (
            valid_mask.to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        pid = (
            fm8_partition_ids.to(device=dev, dtype=torch.int64)
            if fm8_partition_ids is not None
            else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)
        )
        codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
        known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
        if fm8_partition_ids is not None:
            _check_unknown_fm8_raise(
                pid,
                known,
                vm,
                policy=self.config.unknown_fm8_policy,
                caller="F5OrthogonalQRTabMPlasticityHead",
            )
        ok = vm & known & (pid != FM8_PADDING_CODE) & torch.isfinite(x_a).all(dim=-1)
        x_safe = torch.where(ok.unsqueeze(-1), x_a, torch.zeros_like(x_a))
        x_n = self.pre_norm(x_safe)  # Strict Pre-LN BEFORE w1!

        # Factored TabM-mini+ hidden layer (`[N, K, H]`, ZERO norm after w1!)
        dt_x = x_a.dtype
        x_r1 = x_n.unsqueeze(1) * _match_dtype(self.r1, dt_x).unsqueeze(0)  # [N, K, D]
        z1 = torch.einsum("nkd,hd->nkh", x_r1, _match_dtype(self.w1, dt_x)) * _match_dtype(
            self.s1, dt_x
        ).unsqueeze(0) + _match_dtype(self.b1, dt_x).unsqueeze(0)
        h1 = F.relu(z1) if self.config.tabm_activation == "relu" else F.silu(z1)

        if self.training and self.config.tabm_dropout > 0.0:
            h1_eff = F.dropout(h1, p=float(self.config.tabm_dropout), training=True)
        else:
            h1_eff = h1

        h1_r2 = h1_eff * _match_dtype(self.r2, dt_x).unsqueeze(0)  # [N, K, H]
        main_out = torch.einsum("nkh,koh->nko", h1_r2, _match_dtype(self.w2, dt_x)) + _match_dtype(
            self.b2, dt_x
        ).unsqueeze(0)
        skip_out = torch.einsum(
            "nd,kd,od->nko",
            x_n,
            _match_dtype(self.r_skip, dt_x),
            _match_dtype(self.w_skip, dt_x),
        )
        members = main_out + skip_out
        members = torch.where(ok.view(n_rows, 1, 1), members, torch.zeros_like(members))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mem64 = members.to(dtype=torch.float64)
            mu64 = mem64.mean(dim=1)  # [N, O]
            ep_var64 = mem64.var(dim=1, unbiased=True).clamp_min(0.0)  # Bessel epistemic var!
            u_f5 = torch.where(ok, torch.log1p(ep_var64[:, 0]), torch.zeros_like(ep_var64[:, 0]))
            dir_c = torch.sign(mem64).mean(dim=1).abs()  # [N, O]

        if self.training:
            with torch.no_grad():
                ok64 = ok.to(dtype=torch.float64)
                cnt = ok64.sum()
                h1_64 = h1.detach().to(dtype=torch.float64)
                abs_h = torch.einsum("n,nkh->h", ok64, h1_64.abs()) / (
                    cnt.clamp_min(1.0) * float(self.config.tabm_k)
                )
                sgn_kh = torch.einsum("n,nkh->kh", ok64, h1_64) / cnt.clamp_min(1.0)
                self._pending_h1_stats = {"cnt": cnt, "abs_h": abs_h, "sgn_kh": sgn_kh}

        return {
            "tabm_members": members,
            "tabm_mu_a": mu64.to(dtype=x_a.dtype),
            "tabm_epistemic_var": ep_var64.to(dtype=x_a.dtype),
            "u_f5": u_f5.to(dtype=x_a.dtype),
            "tabm_dir_consensus": dir_c.to(dtype=x_a.dtype),
            "r1_offdiag_cos": self.r1_offdiag_cosine_fp64().detach(),
        }

    def compute_plasticity_losses(self) -> dict[str, Tensor]:
        """Compute QR `L2-Init` (STRICTLY excluding readout `w2`!) + cosine diversity loss."""
        if not self.config.enabled:
            z = torch.zeros((), dtype=torch.float64)
            return {"l2_init_loss": z, "cos_div_loss": z, "total_loss": z}
        l2_loss = compute_l2_init_loss(
            [
                ("tabm.r1", self.r1, self.r1_0),
                ("tabm.r_skip", self.r_skip, self.r_skip_0),
                ("tabm.s1", self.s1, self.ones_kh),
                ("tabm.r2", self.r2, self.ones_kh),
                ("tabm.w1", self.w1, self.w1_0),
            ],
            weight=self.config.l2_init_weight,
            forbid_readout_names=True,
        )
        # Pairwise cosine diversity regularization toward ideal -1/(K-1) simplex geometry
        with torch.amp.autocast(device_type=self.r1.device.type, enabled=False):
            d = self.r1.to(dtype=torch.float64) - 1.0
            dn = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_m = dn @ dn.transpose(0, 1)
            k_m = int(cos_m.shape[0])
            off = ~torch.eye(k_m, device=cos_m.device, dtype=torch.bool)
            target_c = -1.0 / float(k_m - 1)
            cos_div = float(self.config.cos_div_weight) * (cos_m[off] - target_c).square().mean()
        return {
            "l2_init_loss": l2_loss,
            "cos_div_loss": cos_div,
            "total_loss": l2_loss + cos_div,
        }

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, Any]:
        """Exact `0-ULP` Zero-Shock `TabM` `h1` hidden-unit `ReDo` (`w2[:, :, j] = 0`)."""
        if not self.config.enabled or not self.training:
            self._pending_h1_stats = None
            return {"recycled_units": []}

        cooldown = _is_in_cooldown(
            in_cooldown=in_cooldown,
            cur_epoch=cur_epoch,
            total_epochs=total_epochs,
            cooldown_epochs=self.config.cooldown_epochs,
        )
        st = self._pending_h1_stats
        self._pending_h1_stats = None
        if st is not None:
            dev = self._h1_act_ema.device
            cnt = st["cnt"].to(device=dev)
            if float(cnt.item()) > 0.5:
                beta = float(self.config.redo_act_ema_beta)
                abs_h = st["abs_h"].to(device=dev)
                sgn_kh = st["sgn_kh"].to(device=dev)
                if not bool(self._has_h1_ema.item()):
                    self._h1_act_ema.copy_(abs_h)
                    self._h1_signed_ema.copy_(sgn_kh)
                    self._has_h1_ema.fill_(True)
                else:
                    self._h1_act_ema.copy_(beta * self._h1_act_ema + (1.0 - beta) * abs_h)
                    self._h1_signed_ema.copy_(beta * self._h1_signed_ema + (1.0 - beta) * sgn_kh)
                self._h1_age.add_(1)

        if cooldown or not bool(self._has_h1_ema.item()):
            return {"recycled_units": []}

        mean_a = float(self._h1_act_ema.mean().item())
        if mean_a <= 1e-30:
            return {"recycled_units": []}
        rel_a = self._h1_act_ema / mean_a
        dorm_m = (self._h1_age >= int(self.config.redo_mature_steps)) & (
            rel_a < float(self.config.redo_dormant_tau)
        )
        j_ids = [int(j) for j in torch.nonzero(dorm_m, as_tuple=False).reshape(-1).tolist()]
        if not j_ids:
            return {"recycled_units": []}

        std_in = 1.0 / math.sqrt(float(self.config.in_dim))
        for j in j_ids:
            self._recycle_counter += 1
            s_base = self.cfg_seed_offset(j)
            # Optional exact first-order DC bias absorption (incl. Schedule-Free primal states!)
            if self.config.absorb_dc_bias:
                sgn_j = self._h1_signed_ema[:, j].to(device=self.w2.device, dtype=self.w2.dtype)
                if float(sgn_j.abs().max().item()) > 1e-12:
                    _absorb_dc_bias_into_optimizer_primals_tabm(
                        optimizer, self.b2, self.w2, self.r2, j, sgn_j
                    )
                    # contribution per (k, o): sgn_j[k] * r2[k, j] * w2[k, o, j]
                    dc_ko = (sgn_j * self.r2[:, j]).unsqueeze(-1) * self.w2[:, :, j]
                    self.b2.add_(dc_ko)
            self.w1[j].copy_(
                _seeded_randn(
                    (self.config.in_dim,),
                    seed=s_base,
                    std=std_in,
                    device=self.w1.device,
                    dtype=self.w1.dtype,
                )
            )
            # Refresh L2-Init anchor on recycled hidden unit (zero drag back to dead weights!)
            self.w1_0[j].copy_(self.w1[j].detach())
            self.s1[:, j] = 1.0
            self.b1[:, j] = 0.0
            self.r2[:, j] = 1.0
            # Zero outgoing readout slice across ALL K members & O horizons -> exact 0-ULP!
            self.w2[:, :, j].zero_()
            self._h1_age[j] = 0
            self._h1_act_ema[j] = mean_a
            self._h1_signed_ema[:, j] = 0.0

        zero_optimizer_param_slices(optimizer, self.w1, j_ids, dim=0)
        zero_optimizer_param_slices(optimizer, self.s1, j_ids, dim=1)
        zero_optimizer_param_slices(optimizer, self.b1, j_ids, dim=1)
        zero_optimizer_param_slices(optimizer, self.r2, j_ids, dim=1)
        zero_optimizer_param_slices(optimizer, self.w2, j_ids, dim=2)
        return {"recycled_units": j_ids}

    def cfg_seed_offset(self, j: int) -> int:
        return self.config.seed + 120000 + 37 * self._recycle_counter + j


class F5BROPreLNResidualCritic(nn.Module):
    """Deep RL `BRO Pre-LN` Residual Skip Critic Ensemble (`E=5`, cures primacy bias).

    Permanently blocks BOTH Falsified Traps proved live in `#1395`:
      - **Trap #1 Blocked (`3G-F345-K03`):** `FP64LayerNorm` sits STRICTLY BEFORE `w2` (`Pre-LN`),
        NEVER between `w2` and `w_out` -> recycling dead `h2` units via `w_out[e, j] = 0` yields
        exact **`0.000000e+00` (`0-ULP`)** forward Q-value invariance across all `E` critics!
      - **Trap #2 Blocked (`3G-F345-K04`):** Explicit radial-scale-preserving linear skip
        `xa @ q_skip` preserves radial input magnitude (`dQ / d||xa|| != 0`)!
      - **Theorem 1.2 Enforced:** `L2-Init` applies strictly to hidden `(w1, w2)`, NEVER to
        readouts `(w_out, q_skip)`.
    """

    def __init__(self, config: F5Wave3GPlasticityConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5Wave3GPlasticityConfig()
        if not self.config.enabled:
            return
        d_sa = self.config.critic_state_dim + self.config.critic_action_dim
        h_dim = self.config.critic_hidden_dim
        e_cnt = self.config.critic_ensemble_size

        self.w1 = nn.Parameter(
            _seeded_randn(
                (e_cnt, h_dim, d_sa),
                seed=self.config.seed + 14101,
                std=math.sqrt(2.0 / float(d_sa)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.b1 = nn.Parameter(torch.zeros((e_cnt, h_dim), dtype=torch.float32))
        # Strict Pre-LN BEFORE w2 (NEVER after w2!) — per-critic independent FP64 LayerNorm
        self.pre_lns = nn.ModuleList([FP64LayerNorm(h_dim) for _ in range(e_cnt)])
        self.w2 = nn.Parameter(
            _seeded_randn(
                (e_cnt, h_dim, h_dim),
                seed=self.config.seed + 14102,
                std=math.sqrt(2.0 / float(h_dim)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.b2 = nn.Parameter(torch.zeros((e_cnt, h_dim), dtype=torch.float32))
        self.w_out = nn.Parameter(
            _seeded_randn(
                (e_cnt, h_dim),
                seed=self.config.seed + 14103,
                std=0.1 / math.sqrt(float(h_dim)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )
        self.b_out = nn.Parameter(torch.zeros((e_cnt,), dtype=torch.float32))
        # Explicit radial-scale-preserving linear skip (`wave4b:7777` law -> blocks Trap #2!)
        self.q_skip = nn.Parameter(
            _seeded_randn(
                (e_cnt, d_sa),
                seed=self.config.seed + 14104,
                std=0.25 / math.sqrt(float(d_sa)),
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
        )

        # Immutable hidden L2-Init anchors (strictly excluding w_out & q_skip!)
        self.register_buffer("w1_0", self.w1.detach().clone(), persistent=True)
        self.register_buffer("w2_0", self.w2.detach().clone(), persistent=True)

        # Non-persistent FP64 ReDo tracking buffers (mutated ONLY post-step!)
        self.register_buffer(
            "_h2_act_ema", torch.zeros((e_cnt, h_dim), dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "_h2_age", torch.zeros((e_cnt, h_dim), dtype=torch.int64), persistent=False
        )
        self.register_buffer("_has_h2_ema", torch.zeros((), dtype=torch.bool), persistent=False)

        self._pending_h2_stats: dict[str, Tensor] | None = None
        self._recycle_counter: int = 0

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        snap = self._h2_act_ema
        out = super()._apply(fn, recurse=recurse)
        if self._h2_act_ema.dtype != torch.float64:
            self._h2_act_ema = snap.to(device=self._h2_act_ema.device, dtype=torch.float64)
        return out

    def assert_pre_ln_non_coupling(self) -> None:
        """Static guard (`3G-F345-K03`): confirm NO norm exists between `w2` and `w_out`."""
        if not self.config.enabled:
            return
        for name, mod in self.named_modules():
            if isinstance(mod, (nn.LayerNorm, FP64LayerNorm, FP64RMSNorm)) and not name.startswith(
                "pre_lns"
            ):
                raise RuntimeError(
                    f"PRE_LN_COUPLING_VIOLATION (Trap #1): unexpected norm {name!r} inside Critic"
                )

    def forward(
        self,
        state: Tensor,
        action: Tensor,
        *,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _reject_low_precision_dtype(state, "F5BROPreLNResidualCritic.state")
        _reject_low_precision_dtype(action, "F5BROPreLNResidualCritic.action")
        if (
            state.ndim != 2
            or action.ndim != 2
            or int(state.shape[0]) != int(action.shape[0])
            or int(state.shape[1]) != self.config.critic_state_dim
            or int(action.shape[1]) != self.config.critic_action_dim
        ):
            raise ValueError(
                f"Expected state [N, {self.config.critic_state_dim}] and action "
                f"[N, {self.config.critic_action_dim}]; "
                f"got {tuple(state.shape)}, {tuple(action.shape)}"
            )
        n_rows = int(state.shape[0])
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask")
        if not self.config.enabled:
            return {
                "q_values": torch.zeros(
                    (n_rows, self.config.critic_ensemble_size),
                    device=state.device,
                    dtype=state.dtype,
                )
            }

        dev = state.device
        if n_rows == 0:
            e_c = self.config.critic_ensemble_size
            h_d = self.config.critic_hidden_dim
            out_dt = torch.promote_types(state.dtype, action.dtype)
            return {
                "q_values": torch.zeros((0, e_c), device=dev, dtype=out_dt),
                "q_min": torch.zeros((0,), device=dev, dtype=out_dt),
                "q_mean": torch.zeros((0,), device=dev, dtype=out_dt),
                "h2_features": torch.zeros((0, e_c, h_d), device=dev, dtype=out_dt),
            }
        vm = (
            valid_mask.to(device=dev)
            if valid_mask is not None
            else torch.ones((n_rows,), device=dev, dtype=torch.bool)
        )
        xa = torch.cat([state, action], dim=-1)  # [N, D_sa]
        ok = vm & torch.isfinite(xa).all(dim=-1)
        xa_safe = torch.where(ok.unsqueeze(-1), xa, torch.zeros_like(xa))

        # Layer 1 -> Strict Pre-LN (per critic) -> Layer 2 (ReLU) -> Zeroable Readout + Linear Skip!
        dt_x = xa.dtype
        h1 = F.relu(
            torch.einsum("nd,ehd->neh", xa_safe, _match_dtype(self.w1, dt_x))
            + _match_dtype(self.b1, dt_x).unsqueeze(0)
        )
        h1_norm = torch.stack(
            [self.pre_lns[e](h1[:, e, :]) for e in range(self.config.critic_ensemble_size)],
            dim=1,
        )
        h2 = F.relu(
            torch.einsum("neh,ekh->nek", h1_norm, _match_dtype(self.w2, dt_x))
            + _match_dtype(self.b2, dt_x).unsqueeze(0)
        )
        q_nl = torch.einsum("neh,eh->ne", h2, _match_dtype(self.w_out, dt_x)) + _match_dtype(
            self.b_out, dt_x
        ).unsqueeze(0)
        q_lin = torch.einsum("nd,ed->ne", xa_safe, _match_dtype(self.q_skip, dt_x))
        q_vals = torch.where(ok.unsqueeze(-1), q_nl + q_lin, torch.zeros_like(q_nl))

        if self.training:
            with torch.no_grad():
                ok64 = ok.to(dtype=torch.float64)
                cnt = ok64.sum()
                abs_eh = torch.einsum("n,neh->eh", ok64, h2.detach().to(dtype=torch.float64).abs())
                abs_eh = abs_eh / cnt.clamp_min(1.0)
                self._pending_h2_stats = {"cnt": cnt, "abs_eh": abs_eh}

        return {
            "q_values": q_vals,
            "q_min": q_vals.amin(dim=-1),
            "q_mean": q_vals.mean(dim=-1),
            "h2_features": h2,
        }

    def compute_l2_init_loss(self) -> Tensor:
        """Compute hidden `L2-Init` strictly on `(w1, w2)`, NEVER on `(w_out, q_skip)`!"""
        if not self.config.enabled:
            return torch.zeros((), dtype=torch.float64)
        return compute_l2_init_loss(
            [
                ("critic.hidden_w1", self.w1, self.w1_0),
                ("critic.hidden_w2", self.w2, self.w2_0),
            ],
            weight=self.config.critic_l2_init_weight,
            forbid_readout_names=True,
        )

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
    ) -> dict[str, Any]:
        """Exact `0-ULP` Zero-Shock Critic `ReDo` on dead/dormant `h2` units (`w_out[e, j] = 0`)."""
        if not self.config.enabled or not self.training:
            self._pending_h2_stats = None
            return {"recycled_critic_units": 0}

        cooldown = _is_in_cooldown(
            in_cooldown=in_cooldown,
            cur_epoch=cur_epoch,
            total_epochs=total_epochs,
            cooldown_epochs=self.config.cooldown_epochs,
        )
        st = self._pending_h2_stats
        self._pending_h2_stats = None
        if st is not None:
            dev = self._h2_act_ema.device
            cnt = st["cnt"].to(device=dev)
            if float(cnt.item()) > 0.5:
                beta = float(self.config.redo_act_ema_beta)
                abs_eh = st["abs_eh"].to(device=dev)
                if not bool(self._has_h2_ema.item()):
                    self._h2_act_ema.copy_(abs_eh)
                    self._has_h2_ema.fill_(True)
                else:
                    self._h2_act_ema.copy_(beta * self._h2_act_ema + (1.0 - beta) * abs_eh)
                self._h2_age.add_(1)

        if cooldown or not bool(self._has_h2_ema.item()):
            return {"recycled_critic_units": 0}

        recycled = 0
        h_dim = self.config.critic_hidden_dim
        std_w2 = math.sqrt(2.0 / float(h_dim))
        for e_idx in range(self.config.critic_ensemble_size):
            sc_e = self._h2_act_ema[e_idx]
            mean_e = float(sc_e.mean().item())
            if mean_e <= 1e-30:
                continue
            rel_e = sc_e / mean_e
            dorm_e = (self._h2_age[e_idx] >= int(self.config.critic_redo_mature_steps)) & (
                rel_e < float(self.config.critic_redo_tau)
            )
            j_ids = [int(j) for j in torch.nonzero(dorm_e, as_tuple=False).reshape(-1).tolist()]
            if not j_ids:
                continue
            for j in j_ids:
                self._recycle_counter += 1
                s_base = self.config.seed + 180000 + 29 * self._recycle_counter + e_idx * 997 + j
                self.w2[e_idx, j].copy_(
                    _seeded_randn(
                        (h_dim,),
                        seed=s_base,
                        std=std_w2,
                        device=self.w2.device,
                        dtype=self.w2.dtype,
                    )
                )
                # Refresh L2-Init anchor on recycled critic unit (zero drag back to dead weights!)
                self.w2_0[e_idx, j].copy_(self.w2[e_idx, j].detach())
                self.b2[e_idx, j] = 0.0
                # Exact 0-ULP forward Q-value invariance (Pre-LN sits BEFORE w2, NEVER after!)
                self.w_out[e_idx, j] = 0.0
                self._h2_age[e_idx, j] = 0
                self._h2_act_ema[e_idx, j] = mean_e
                recycled += 1
            zero_optimizer_param_slices(
                optimizer, self.w2, j_ids, dim=1, outer_index=e_idx, outer_dim=0
            )
            zero_optimizer_param_slices(
                optimizer, self.b2, j_ids, dim=1, outer_index=e_idx, outer_dim=0
            )
            zero_optimizer_param_slices(
                optimizer, self.w_out, j_ids, dim=1, outer_index=e_idx, outer_dim=0
            )

        return {"recycled_critic_units": recycled}


@torch.no_grad()
def apply_ewc_guarded_handoff_shrink_and_perturb(
    named_params: Sequence[tuple[str, nn.Parameter]],
    fisher_diag_by_name: Mapping[str, Tensor],
    *,
    stage_from: str,
    stage_to: str,
    handoff_day: int | None = None,
    alpha_max: float = 0.20,
    alpha_min: float = 0.05,
    fresh_init_by_name: Mapping[str, Tensor] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    skip_readout_heads: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Apply Fisher-EWC-guarded `Shrink-and-Perturb` strictly at coarse stage handoffs.

    Mathematical law (`#1393 §1.2`, `#1395 §5.1`):
      `p_F = Omega / (Omega + kappa)` where `kappa = median(Omega > 0)`,
      `alpha_i = alpha_min + (alpha_max - alpha_min) * (1 - p_F)`,
      `theta_i <- (1 - alpha_i) * theta_i + alpha_i * theta_fresh_i` (strictly in IEEE FP64!).

    Hard Safety Seals:
      - Rejects mid-regime or invalid transitions (`(stage_from, stage_to)` MUST be in
        `{('pretrain','sft'), ('sft','rl'), ('pretrain','rl')}`)!
      - Enforces strict Mode-A day seal on `handoff_day` (rejects Reserve/EVAL/Mode-B!).
      - Rejects non-finite, negative, or FP16/BF16 Fisher/parameter tensors (`#1934`)!
      - Skips readout heads by default (`skip_readout_heads=True`) so random noise is never
        injected into linear alpha/Q readouts (Theorem 1.2!).
      - Uses deterministic local generator (`0` global RNG mutation!).
    """
    if not isinstance(stage_from, str) or not isinstance(stage_to, str):
        raise TypeError("stage_from and stage_to must be strings")
    pair = (stage_from.strip().lower(), stage_to.strip().lower())
    if pair not in ALLOWED_HANDOFF_TRANSITIONS:
        raise ValueError(
            f"INVALID_STAGE_HANDOFF: EWC-guarded Shrink-and-Perturb is permitted ONLY at "
            f"coarse stage handoffs {sorted(ALLOWED_HANDOFF_TRANSITIONS)}; got {pair!r} "
            "(mid-regime destructive resets are strictly forbidden)."
        )
    if handoff_day is not None:
        validate_mode_a_day(
            handoff_day, "handoff_day", caller="apply_ewc_guarded_handoff_shrink_and_perturb"
        )
    a_min = _require_finite_float(alpha_min, "alpha_min", min_closed=0.0, max_closed=1.0)
    a_max = _require_finite_float(alpha_max, "alpha_max", min_closed=a_min, max_closed=1.0)
    _require_bool(skip_readout_heads, "skip_readout_heads")
    base_seed = _require_int(seed, "seed", min_value=0)

    staged: list[tuple[str, nn.Parameter, Tensor, float]] = []
    skipped_readouts: list[str] = []

    # Phase 1: Pure read-only validation & FP64 staging across ALL params (`0` mutations on error!)
    for idx, (name, param) in enumerate(named_params):
        _reject_low_precision_dtype(param, f"param[{name}]")
        if skip_readout_heads and _is_readout_param_name(name):
            skipped_readouts.append(name)
            continue

        p64 = param.detach().to(dtype=torch.float64)
        if not bool(torch.isfinite(p64).all().item()):
            raise ValueError(f"NON_FINITE_PARAM: parameter {name!r} contains NaN/Inf")

        if name not in fisher_diag_by_name:
            raise KeyError(f"MISSING_FISHER_DIAG: missing EWC Fisher diagonal for {name!r}")
        f_raw = fisher_diag_by_name[name]
        _reject_low_precision_dtype(f_raw, f"fisher_diag[{name}]")
        if f_raw.shape != param.shape:
            raise ValueError(
                f"Fisher shape mismatch on {name!r}: {tuple(f_raw.shape)} vs {tuple(param.shape)}"
            )
        f64 = f_raw.detach().to(device=param.device, dtype=torch.float64)
        if not bool(torch.isfinite(f64).all().item()):
            raise ValueError(f"NON_FINITE_FISHER: Fisher diagonal for {name!r} contains NaN/Inf")
        if bool((f64 < 0.0).any().item()):
            raise ValueError(f"NEGATIVE_FISHER: Fisher diagonal for {name!r} must be >= 0.0")

        pos = f64[f64 > 0.0]
        kappa = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
        p_f = f64 / (f64 + max(kappa, 1e-12))
        alpha_t = a_min + (a_max - a_min) * (1.0 - p_f)

        if fresh_init_by_name is not None and name in fresh_init_by_name:
            fr = fresh_init_by_name[name]
            _reject_low_precision_dtype(fr, f"fresh_init[{name}]")
            if fr.shape != param.shape:
                raise ValueError(
                    f"fresh_init shape mismatch on {name!r}: "
                    f"{tuple(fr.shape)} vs {tuple(param.shape)}"
                )
            fresh64 = fr.detach().to(device=param.device, dtype=torch.float64)
            if not bool(torch.isfinite(fresh64).all().item()):
                raise ValueError(f"NON_FINITE_FRESH_INIT: fresh_init for {name!r} contains NaN/Inf")
        else:
            fan_in = max(1, int(param.shape[-1]))
            fresh64 = _seeded_randn(
                tuple(param.shape),
                seed=base_seed + 250000 + 17 * idx,
                std=1.0 / math.sqrt(float(fan_in)),
                device=param.device,
                dtype=torch.float64,
            )

        p_new_cast = ((1.0 - alpha_t) * p64 + alpha_t * fresh64).to(dtype=param.dtype)
        if not bool(torch.isfinite(p_new_cast).all().item()):
            raise ValueError(
                f"NON_FINITE_UPDATE: shrink-and-perturb output for {name!r} overflowed "
                f"{param.dtype}"
            )
        staged.append((name, param, p_new_cast, float(alpha_t.mean().item())))

    # Phase 2: Atomic commit (reached ONLY if 100% of Phase 1 validations passed!)
    updated_names: list[str] = []
    mean_alpha_vals: list[float] = []
    for name, param, p_new_cast, mean_a in staged:
        param.copy_(p_new_cast)
        if optimizer is not None and param in optimizer.state:
            st = optimizer.state[param]
            if isinstance(st, dict):
                for k, buf in st.items():
                    if isinstance(buf, Tensor) and buf.shape == param.shape:
                        if k in _SF_PRIMAL_SYNC_KEYS:
                            buf.copy_(param.detach())
                        else:
                            buf.zero_()

        updated_names.append(name)
        mean_alpha_vals.append(mean_a)

    return {
        "stage_transition": f"{pair[0]}->{pair[1]}",
        "updated_params": updated_names,
        "skipped_readouts": skipped_readouts,
        "mean_alpha": float(sum(mean_alpha_vals) / len(mean_alpha_vals))
        if mean_alpha_vals
        else 0.0,
    }


# ---------------------------------------------------------------------------
# Section 4: Unified Standalone `Wave3GPlasticityHandle` & Reversible Attachment
# ---------------------------------------------------------------------------


@dataclass
class Wave3GPlasticityHandle:
    """Reversible standalone Wave 3G attachment handle (`enabled=False` -> `0-ULP` no-op)."""

    family: Literal["F3", "F4", "F5"]
    enabled: bool
    model: nn.Module
    cfg: F3Wave3GPlasticityConfig | F4Wave3GPlasticityConfig | F5Wave3GPlasticityConfig | None = (
        None
    )
    f3_module: F3L2TwoPassPlasticityModule | None = None
    f4_module: F4Wave3GPlasticityBlock | None = None
    f5_tabm_head: F5OrthogonalQRTabMPlasticityHead | None = None
    f5_bro_critic: F5BROPreLNResidualCritic | None = None
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list)
    removed: bool = False

    def compute_plasticity_losses(self) -> dict[str, Tensor]:
        if not self.enabled or self.removed:
            z = torch.zeros((), dtype=torch.float64)
            return {"total_loss": z}
        if self.family == "F3" and self.f3_module is not None:
            return self.f3_module.compute_plasticity_losses()
        if self.family == "F4" and self.f4_module is not None:
            return self.f4_module.compute_plasticity_losses()
        if self.family == "F5":
            tabm_d = (
                self.f5_tabm_head.compute_plasticity_losses()
                if self.f5_tabm_head is not None
                else {"total_loss": torch.zeros((), dtype=torch.float64)}
            )
            crit_l2 = (
                self.f5_bro_critic.compute_l2_init_loss()
                if self.f5_bro_critic is not None
                else torch.zeros((), dtype=torch.float64)
            )
            return {
                **tabm_d,
                "critic_l2_init_loss": crit_l2,
                "total_loss": tabm_d["total_loss"] + crit_l2,
            }
        return {"total_loss": torch.zeros((), dtype=torch.float64)}

    @torch.no_grad()
    def post_step_maintenance(
        self,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        in_cooldown: bool = False,
        cur_epoch: int | None = None,
        total_epochs: int | None = None,
        cur_day: int | None = None,
    ) -> dict[str, Any]:
        """Run strictly post-step plasticity maintenance (enforces Mode-A seal even when OFF!)."""
        if cur_day is not None:
            validate_mode_a_day(
                cur_day, "cur_day", caller="Wave3GPlasticityHandle.post_step_maintenance"
            )
        if not self.enabled or self.removed or not self.model.training:
            return {}
        if self.family == "F3" and self.f3_module is not None:
            return self.f3_module.post_step_maintenance(
                optimizer=optimizer,
                in_cooldown=in_cooldown,
                cur_epoch=cur_epoch,
                total_epochs=total_epochs,
            )
        if self.family == "F4" and self.f4_module is not None:
            return self.f4_module.post_step_maintenance(
                optimizer=optimizer,
                in_cooldown=in_cooldown,
                cur_epoch=cur_epoch,
                total_epochs=total_epochs,
            )
        if self.family == "F5":
            out: dict[str, Any] = {}
            if self.f5_tabm_head is not None:
                out.update(
                    self.f5_tabm_head.post_step_maintenance(
                        optimizer=optimizer,
                        in_cooldown=in_cooldown,
                        cur_epoch=cur_epoch,
                        total_epochs=total_epochs,
                    )
                )
            if self.f5_bro_critic is not None:
                out.update(
                    self.f5_bro_critic.post_step_maintenance(
                        optimizer=optimizer,
                        in_cooldown=in_cooldown,
                        cur_epoch=cur_epoch,
                        total_epochs=total_epochs,
                    )
                )
            return out
        return {}

    def assert_pre_ln_non_coupling(self) -> None:
        if not self.enabled or self.removed:
            return
        if self.f3_module is not None:
            self.f3_module.assert_pre_ln_non_coupling()
        if self.f4_module is not None:
            self.f4_module.assert_pre_ln_non_coupling()
        if self.f5_tabm_head is not None:
            self.f5_tabm_head.assert_pre_ln_non_coupling()
        if self.f5_bro_critic is not None:
            self.f5_bro_critic.assert_pre_ln_non_coupling()

    def remove(self) -> None:
        """Restore pre-attach model state bit-exact (`0-ULP`, idempotent)."""
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        self.removed = True


def attach_wave3g_plasticity_upgrade(
    model: nn.Module,
    family: str,
    *,
    cfg: F3Wave3GPlasticityConfig
    | F4Wave3GPlasticityConfig
    | F5Wave3GPlasticityConfig
    | None = None,
    active_fm8_codes: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Wave3GPlasticityHandle:
    """Attach ONE strictly standalone Wave 3G plasticity upgrade (`F3`, `F4`, or `F5`; `0-ULP` OFF).

    Guarantees:
      - `enabled=False` (or `cfg.enabled=False`): allocates `0` params, `0` buffers, `0` RNG draws,
        registers `0` submodules/wrappers, and returns a no-op `Wave3GPlasticityHandle`.
      - Preserves `cfg.active_fm8_codes` when `active_fm8_codes is None` and raises
        `FM8_CODES_CONFIG_MISMATCH` on explicit mismatch.
      - Fails closed on double-attachment or cross-family mismatch (`#419`).
    """
    fam = validate_wave3g_f345_family(family)
    _require_bool(enabled, "enabled")
    _assert_target_family_matches(model, fam)
    ref_dtype = _infer_model_float_dtype(model)

    if cfg is not None:
        expected_cls = {
            "F3": F3Wave3GPlasticityConfig,
            "F4": F4Wave3GPlasticityConfig,
            "F5": F5Wave3GPlasticityConfig,
        }[fam]
        if not isinstance(cfg, expected_cls):
            raise TypeError(
                f"CONFIG_FAMILY_MISMATCH (#419): family={fam!r} requires {expected_cls.__name__}, "
                f"got {type(cfg).__name__}"
            )
        eff_cfg = cfg
        if active_fm8_codes is None:
            codes = eff_cfg.active_fm8_codes
        else:
            explicit_codes = _validate_fm8_codes_tuple(active_fm8_codes)
            if explicit_codes != eff_cfg.active_fm8_codes:
                raise ValueError(
                    f"FM8_CODES_CONFIG_MISMATCH: explicit active_fm8_codes={explicit_codes} "
                    f"!= cfg.active_fm8_codes={eff_cfg.active_fm8_codes}"
                )
            codes = explicit_codes
    else:
        codes = (
            _validate_fm8_codes_tuple(active_fm8_codes)
            if active_fm8_codes is not None
            else FM8_LEGAL_CODES
        )
        _, inferred_d = _infer_model_device_and_hidden_dim(
            model, device=device, default_hidden_dim=128
        )
        if fam == "F3":
            eff_cfg = F3Wave3GPlasticityConfig(
                enabled=enabled, family="F3", hidden_dim=inferred_d, active_fm8_codes=codes
            )
        elif fam == "F4":
            eff_cfg = F4Wave3GPlasticityConfig(
                enabled=enabled, family="F4", hidden_dim=inferred_d, active_fm8_codes=codes
            )
        else:
            eff_cfg = F5Wave3GPlasticityConfig(
                enabled=enabled, family="F5", in_dim=inferred_d, active_fm8_codes=codes
            )

    if not (enabled and eff_cfg.enabled):
        return Wave3GPlasticityHandle(family=fam, enabled=False, model=model, cfg=eff_cfg)

    if getattr(model, "_w3g_attached_family", None) is not None:
        raise RuntimeError(
            f"DOUBLE_ATTACH_FORBIDDEN: Wave 3G upgrade ({model._w3g_attached_family}) is already "
            "attached; call handle.remove() before re-attaching."
        )

    dev, _ = _infer_model_device_and_hidden_dim(model, device=device, default_hidden_dim=128)
    restore_cbs: list[Callable[[], None]] = []
    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_fwd = getattr(model, fwd_attr)

    f3_mod: F3L2TwoPassPlasticityModule | None = None
    f4_mod: F4Wave3GPlasticityBlock | None = None
    f5_tabm: F5OrthogonalQRTabMPlasticityHead | None = None
    f5_crit: F5BROPreLNResidualCritic | None = None

    if fam == "F3":
        if not isinstance(eff_cfg, F3Wave3GPlasticityConfig):
            raise TypeError("Expected F3Wave3GPlasticityConfig")
        f3_mod = F3L2TwoPassPlasticityModule(eff_cfg).to(device=dev, dtype=ref_dtype)
        model.add_module("w3g_f3_l2_plasticity", f3_mod)
        restore_cbs.append(lambda: delattr(model, "w3g_f3_l2_plasticity"))

        def _f3_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            res = orig_fwd(batch, *args, **kwargs)
            out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
            if not isinstance(out_d, dict):
                return res
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                fm8, vm = _extract_batch_fm8_and_valid(batch, int(h_t.shape[0]), h_t.device)
                h_new, diag = f3_mod(h_t, valid_mask=vm, fm8_partition_ids=fm8)
                out_d[h_key] = h_new
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_new
                p_losses = f3_mod.compute_plasticity_losses()
                out_d["w3g_aux_reg_loss"] = (
                    p_losses["total_loss"] + diag["router_entropy_loss"]
                ).to(dtype=h_t.dtype)
                out_d["w3g_f3_attn_max_logit"] = diag["attn_max_logit"]
                out_d["w3g_f3_router_ent"] = diag["router_ent"]
                out_d["w3g_f3_alpha_km"] = diag["alpha_km"]
            return res

        setattr(model, fwd_attr, _f3_fwd)
        restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))

    elif fam == "F4":
        if not isinstance(eff_cfg, F4Wave3GPlasticityConfig):
            raise TypeError("Expected F4Wave3GPlasticityConfig")
        f4_mod = F4Wave3GPlasticityBlock(eff_cfg).to(device=dev, dtype=ref_dtype)
        model.add_module("w3g_f4_liquid_plasticity", f4_mod)
        restore_cbs.append(lambda: delattr(model, "w3g_f4_liquid_plasticity"))

        def _f4_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            res = orig_fwd(batch, *args, **kwargs)
            out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
            if not isinstance(out_d, dict):
                return res
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                n_a = int(h_t.shape[0])
                fm8, vm = _extract_batch_fm8_and_valid(batch, n_a, h_t.device)
                elig = batch.get("tool_eligible_mask")
                dt_in = batch.get("dt_eff", 1.0)
                levy_in = batch.get("levy_area")
                h_new, diag = f4_mod(
                    h_t,
                    h_t,
                    dt_eff=dt_in if dt_in is not None else 1.0,
                    levy_area=levy_in,
                    eligible_mask=elig,
                    valid_mask=vm,
                    fm8_partition_ids=fm8,
                )
                out_d[h_key] = h_new
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_new
                p_losses = f4_mod.compute_plasticity_losses()
                out_d["w3g_aux_reg_loss"] = (p_losses["total_loss"] + diag["rank_floor_loss"]).to(
                    dtype=h_t.dtype
                )
                out_d["w3g_f4_tau_sat_pct"] = diag["tau_sat_pct"]
                out_d["w3g_f4_mean_tau_grad_sens"] = diag["mean_tau_grad_sens"]
                out_d["w3g_f4_mean_pr"] = diag["mean_pr"]
            return res

        setattr(model, fwd_attr, _f4_fwd)
        restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))

    else:
        if not isinstance(eff_cfg, F5Wave3GPlasticityConfig):
            raise TypeError("Expected F5Wave3GPlasticityConfig")
        f5_tabm = F5OrthogonalQRTabMPlasticityHead(eff_cfg).to(device=dev, dtype=ref_dtype)
        f5_crit = F5BROPreLNResidualCritic(eff_cfg).to(device=dev, dtype=ref_dtype)
        model.add_module("w3g_f5_tabm_plasticity", f5_tabm)
        model.add_module("w3g_f5_bro_critic", f5_crit)
        restore_cbs.append(lambda: delattr(model, "w3g_f5_bro_critic"))
        restore_cbs.append(lambda: delattr(model, "w3g_f5_tabm_plasticity"))

        def _f5_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            res = orig_fwd(batch, *args, **kwargs)
            out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
            if not isinstance(out_d, dict):
                return res
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2:
                n_a = int(h_t.shape[0])
                fm8, vm = _extract_batch_fm8_and_valid(batch, n_a, h_t.device)
                t_out = f5_tabm(h_t, valid_mask=vm, fm8_partition_ids=fm8)
                out_d.update(t_out)
                p_losses = f5_tabm.compute_plasticity_losses()
                out_d["w3g_aux_reg_loss"] = p_losses["total_loss"].to(dtype=h_t.dtype)
            return res

        setattr(model, fwd_attr, _f5_fwd)
        restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))

    model._w3g_attached_family = fam  # type: ignore[attr-defined]
    restore_cbs.append(lambda: delattr(model, "_w3g_attached_family"))

    return Wave3GPlasticityHandle(
        family=fam,
        enabled=True,
        model=model,
        cfg=eff_cfg,
        f3_module=f3_mod,
        f4_module=f4_mod,
        f5_tabm_head=f5_tabm,
        f5_bro_critic=f5_crit,
        restore_callbacks=restore_cbs,
    )


__all__ = [
    "ALLOWED_HANDOFF_TRANSITIONS",
    "CANONICAL_FAMILIES",
    "FM8_DEFAULT_US_CODE",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_MAX_DAY",
    "MODE_A_MIN_DAY",
    "MODE_B_START_DAY",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "F3L2TwoPassPlasticityModule",
    "F3SharedG1DiffAttnBlock",
    "F3SharedSwiGLUMoEBlock",
    "F3Wave3GPlasticityConfig",
    "F4BoundedTauLiquidETDCell",
    "F4EligibleOnlyToolPlasticityBank",
    "F4GramRankFloorFP64",
    "F4Wave3GPlasticityBlock",
    "F4Wave3GPlasticityConfig",
    "F5BROPreLNResidualCritic",
    "F5OrthogonalQRTabMPlasticityHead",
    "F5Wave3GPlasticityConfig",
    "FP64LayerNorm",
    "FP64RMSNorm",
    "Wave3GPlasticityHandle",
    "apply_ewc_guarded_handoff_shrink_and_perturb",
    "attach_wave3g_plasticity_upgrade",
    "build_qr_orthogonal_simplex_adapters",
    "compute_causal_levy_area_term",
    "compute_l2_init_loss",
    "compute_parseval_orthogonality_loss",
    "compute_plasticity_scorecard_fp64",
    "validate_mode_a_day",
    "validate_wave3g_f345_family",
    "zero_optimizer_param_slices",
]
