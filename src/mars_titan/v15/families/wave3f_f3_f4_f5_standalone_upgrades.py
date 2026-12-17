#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 3F Standalone Native Upgrades (`F3`, `F4`, `F5` Only).

Strictly standalone architectural, training-dynamics, and causal-calibration upgrades
built cleanly on top of the frozen `3/3 GO` Wave 3D packs (`#1167`) with ZERO edits
to frozen files and ZERO cross-family parameter, buffer, or state mixing (`#419`):

  - **Standalone `F3` (Titans / Neuromodulated Memory — `wave3d_f3_arch_learning_pieces`):**
    1. Causal volatility-scaled lag-2 matured RLS residual updates (`rls_ridge=8.0`,
       `gamma_rls_init=0.05`, `rls_lambda_min=0.92`, `rls_lambda_max=0.995`) eliminating
       unshrunk `2.27x` DEV crash residual drift (`#1366 RC-F3`).
    2. Causal RLS emission multiplier `h_emit = h_loop + alpha_rls * delta_rls` with
       `alpha_rls in [0.0, 1.0]` (ablation grid `{0.0, 0.5, 1.0}`), per-setting isolated
       causal RLS replay (`set_alpha_rls(..., reset_memory=True)`), and `rank_floor`
       re-evaluation directly on emitted `h_emit` (`#1369 §2.3`).
    3. Router z-loss effective scaling + stability guard + non-mutating gradient-norm
       stability diagnostic (`diagnose_f3_z_loss_stability`, `#1369 L870-872`).

  - **Standalone `F4` (Liquid Neural ODE + 26/32-Tool Arsenal — `wave3d_f4_arch_learning_pieces`):**
    1. `use_triton=True` (active on CUDA, clean FP32 fallback on CPU) + `k_loops=1`
       eliminating `9.7x` latency overhead and 2-loop ODE cross-sectional over-contraction.
    2. `router_lr_scale=0.50` (up from `0.25`) curing router starvation (`#1366 RC-F4`).
    3. Native tool-disagreement uncertainty `u^F4 = log(1 + v_tool)` (`#1369 L885`).
    4. Single owner of `dt_eff` volatility clock (`dt_clock_owner="ode_vol_only"` default,
       preventing runner `sqrt(dt)` * ODE `sigma_dds` double-scaling; `#1369 L890-895`).
    5. Standalone FM-8-isolated FP64 Gram participation-ratio rank-floor regularizer
       (`r_target=12.0, weight=0.01`, `O(N * D^2)`, zero SVD/eigh, zero host syncs).

  - **Standalone `F5` (Tabular / DiffX + mHC-lite + Unified Sigmoid MoE + True TabM-mini+):**
    1. Fixes inverted Wave 3D TabM loss (`0.85 * mse_mem + 0.15 * mse_mu`, Gorishniy ICLR 2025)
       with explicit controlled ablation flag (`individual_loss_weight` in `[0.0, 1.0]`),
       per-step `loss_member_mean`, `loss_ensemble_mean`, & `member_dispersion_var` telemetry,
       and mild rank-1 adapter anchor-pull L2 (`1e-3 * ((r1-1)^2 + (r_skip-1)^2)`).
    2. Small `0.05 / sqrt(H)` `w2` readout initialization + `Dropout(p=0.20)` on `h1`
       (active strictly in `.train()`, exact `0-ULP` eval parity).
    3. Moves `tabm_head.w1` OFF `10x` Muon into dedicated AdamW `1x` LR with `WD=0.03`
       while keeping exact `AS6-08` (`lr_muon * wd_muon == lr * wd`, `muon_lr_scale=1.0`).
    4. Exposes native Bessel epistemic variance/std & directional consensus (`u_f5`,
       `w3f_f5_dir_consensus`, `w3f_f5_member_dispersion`) plus strictly causal
       (`mat_day < cur_day`) FM-8-isolated `1/sigma^2` Empirical-Bayes amplitude calibration
       applied before Channel-B quantile anchoring (`Delta RankIC == 0.000000`).

Hard Guarantees:
  - Strict `0-ULP` reversible OFF (`enabled=False` -> `0` params, `0` buffers, `0` RNG draws,
    `0` model mutations; `.remove()` restores bit-exact pre-attach behavior).
  - Strict IEEE-754 FP32/FP64 (`#1934`, rejects FP16/BF16/FP8 before OFF early return).
  - Zero cross-family imports or state sharing (`#419`), zero hot-loop host syncs, zero bare
    `assert`s, zero mutations to `/home/gonzalo/mars-titan` or frozen Wave 3D packs.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

CANONICAL_FAMILIES: tuple[str, ...] = ("F3", "F4", "F5")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_DEFAULT_US_CODE: int = 17
FM8_PADDING_CODE: int = -1

# Strictly sealed Mode-A calendar bounds (`#1400`, `#1402`: zero Reserve / EVAL / Mode B)
MODE_A_MIN_DAY: int = -16071
MODE_A_MAX_DAY: int = 18627
RESERVE_START_DAY: int = 13149
RESERVE_END_DAY: int = 14609
MODE_B_START_DAY: int = 19723

_WAVE3D_PACK_NAMES: dict[str, str] = {
    "F3": "wave3d_f3_arch_learning_pieces",
    "F4": "wave3d_f4_arch_learning_pieces",
    "F5": "wave3d_f5_arch_learning_pieces",
}
_ALLOWED_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset({torch.float32, torch.float64})
_TORCH_INT_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8}
)
_EXACT_F5_ZERO_WD_LEAVES: frozenset[str] = frozenset(
    {
        "bias",
        "r1",
        "r2",
        "s1",
        "s2",
        "b1",
        "b2",
        "r_skip",
        "rms_weight",
        "feature_scale",
        "r_in",
        "s_mid",
        "s_out",
    }
)
_EXACT_F5_ADAMW_DECAY_LEAVES: frozenset[str] = frozenset(
    {"w2", "landmarks", "g1_gate", "router_h", "router_reg"}
)
_EXACT_F5_ADAMW_DECAY_SEGMENTS: frozenset[str] = frozenset(
    {
        "router_h",
        "router_reg",
        "g1_gate",
        "res_linear",
        "landmarks",
        "head",
        "head_a",
        "head_b",
        "fp_head",
        "readout",
    }
)


# ---------------------------------------------------------------------------
# Strict Validation Helpers (Zero Bare Asserts, Strict IEEE FP32/FP64 `#1934`)
# ---------------------------------------------------------------------------


def validate_wave3f_f345_family(family: str) -> Literal["F3", "F4", "F5"]:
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


def _validate_1d_float(t: Tensor, n_rows: int, name: str) -> Tensor:
    _reject_low_precision_dtype(t, name)
    if t.ndim != 1 or int(t.shape[0]) != int(n_rows):
        raise ValueError(f"{name} must be 1D ({n_rows},); got {tuple(t.shape)}")
    return t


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


def _first_non_none(mapping: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    """Return the first non-None value across `keys` (prevents explicit-None shadowing)."""
    for key in keys:
        val = mapping.get(key)
        if val is not None:
            return val
    return None


def _validate_mode_a_causal_days(
    *,
    origin_day: int | None = None,
    mat_day: int | None = None,
    cur_day: int | None = None,
    caller: str = "step_matured",
) -> tuple[int | None, int | None, int | None]:
    """Fail-closed Mode-A / Reserve / Mode-B day seal & strict causal ordering validator."""
    parsed: list[int | None] = []
    for name, raw_val in (
        ("origin_day", origin_day),
        ("mat_day", mat_day),
        ("cur_day", cur_day),
    ):
        if raw_val is None:
            parsed.append(None)
            continue
        day = _require_int(raw_val, name)
        if day >= MODE_B_START_DAY:
            raise ValueError(
                f"MODE_B_SEAL_VIOLATION: {caller} forbids Mode-B day "
                f"{name}={day} >= {MODE_B_START_DAY}"
            )
        if day > MODE_A_MAX_DAY:
            raise ValueError(
                f"MODE_A_SEAL_VIOLATION: {caller} forbids EVAL/post-Mode-A day "
                f"{name}={day} > {MODE_A_MAX_DAY}"
            )
        if day < MODE_A_MIN_DAY:
            raise ValueError(
                f"MODE_A_SEAL_VIOLATION: {caller} forbids pre-1926 day "
                f"{name}={day} < {MODE_A_MIN_DAY}"
            )
        if RESERVE_START_DAY <= day <= RESERVE_END_DAY:
            raise ValueError(
                f"RESERVE_SEAL_VIOLATION: {caller} forbids Reserve day "
                f"{name}={day} in [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
            )
        parsed.append(day)

    o_d, m_d, c_d = parsed[0], parsed[1], parsed[2]
    if o_d is not None and m_d is not None:
        if o_d >= m_d:
            raise ValueError(
                f"CAUSALITY_VIOLATION: {caller} requires origin_day < mat_day; "
                f"got origin_day={o_d}, mat_day={m_d}"
            )
        if o_d < RESERVE_START_DAY and m_d > RESERVE_END_DAY:
            raise ValueError(
                f"RESERVE_SEAL_VIOLATION: {caller} forbids Reserve-spanning maturity "
                f"({o_d} -> {m_d}) crossing [{RESERVE_START_DAY}..{RESERVE_END_DAY}]"
            )
    if m_d is not None and c_d is not None and m_d >= c_d:
        raise ValueError(
            f"CAUSALITY_VIOLATION: {caller} requires mat_day < cur_day; "
            f"got mat_day={m_d}, cur_day={c_d}"
        )
    if o_d is not None and c_d is not None and o_d >= c_d:
        raise ValueError(
            f"CAUSALITY_VIOLATION: {caller} requires origin_day < cur_day; "
            f"got origin_day={o_d}, cur_day={c_d}"
        )
    return o_d, m_d, c_d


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


def _load_wave3d_pack(family: Literal["F3", "F4", "F5"]) -> Any:
    """Lazily import ONLY the single standalone Wave 3D pack for `family` (read-only)."""
    fam = validate_wave3f_f345_family(family)
    mod_name = _WAVE3D_PACK_NAMES[fam]
    return importlib.import_module(f"mars_titan.v15.families.{mod_name}")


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


def _infer_batch_rows(
    batch: Mapping[str, Any],
) -> tuple[int | None, torch.device | None]:
    px = batch.get("prices")
    if isinstance(px, Tensor) and px.ndim == 2:
        return int(px.shape[0]), px.device
    for key in (
        "h_init",
        "channel_a_features",
        "asset_ids",
        "valid_mask",
        "active_mask",
    ):
        t = batch.get(key)
        if isinstance(t, Tensor) and t.ndim >= 1:
            return int(t.shape[0]), t.device
    return None, None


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


def _fp64_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """IEEE-754 FP64 denominator RMSNorm matching frozen Wave 3D TabM precision."""
    x64 = x.to(dtype=torch.float64)
    inv_rms = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + float(eps))
    return (x64 * inv_rms).to(dtype=x.dtype) * weight.to(device=x.device, dtype=x.dtype)


# ---------------------------------------------------------------------------
# Section 1: Standalone `F3` Wave 3F Upgrade (Vol-Scaled RLS + alpha_RLS + Z-Loss)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F3Wave3FConfig:
    """Configuration for standalone Wave 3F `F3` upgrades (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F3"
    rls_ridge: float = 8.0
    gamma_rls_init: float = 0.05
    rls_lambda_min: float = 0.92
    rls_lambda_max: float = 0.995
    alpha_rls: float = 1.0
    resid_clip: float = 5.0
    sigma_floor: float = 0.004
    sigma_ceil: float = 0.30
    z_loss_runner_scale: float = 1.0
    z_loss_max_cap: float = 0.1
    router_rls_lr_ratio: float = 1.0 / 3.0
    hidden_dim: int = 128
    n_heads: int = 4
    n_landmarks: int = 16
    rls_dim: int = 32
    rank_floor_target: float = 16.0
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        fam = validate_wave3f_f345_family(self.family)
        if fam != "F3":
            raise ValueError(f"F3Wave3FConfig requires family='F3'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        _require_finite_float(self.rls_ridge, "rls_ridge", min_open=0.0, max_closed=100.0)
        _require_finite_float(
            self.gamma_rls_init, "gamma_rls_init", min_closed=-5.0, max_closed=5.0
        )
        l_min = _require_finite_float(
            self.rls_lambda_min, "rls_lambda_min", min_closed=0.5, max_open=1.0
        )
        _require_finite_float(self.rls_lambda_max, "rls_lambda_max", min_closed=l_min, max_open=1.0)
        _require_finite_float(self.alpha_rls, "alpha_rls", min_closed=0.0, max_closed=1.0)
        _require_finite_float(self.resid_clip, "resid_clip", min_open=0.1, max_closed=50.0)
        s_fl = _require_finite_float(self.sigma_floor, "sigma_floor", min_open=0.0, max_closed=1.0)
        _require_finite_float(self.sigma_ceil, "sigma_ceil", min_open=s_fl, max_closed=10.0)
        _require_finite_float(
            self.z_loss_runner_scale,
            "z_loss_runner_scale",
            min_closed=0.0,
            max_closed=100.0,
        )
        _require_finite_float(self.z_loss_max_cap, "z_loss_max_cap", min_open=0.0, max_closed=10.0)
        _require_finite_float(
            self.router_rls_lr_ratio,
            "router_rls_lr_ratio",
            min_open=0.0,
            max_closed=1.0,
        )
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        _require_int(self.n_heads, "n_heads", min_value=1, max_value=64)
        _require_int(self.n_landmarks, "n_landmarks", min_value=2, max_value=256)
        _require_int(self.rls_dim, "rls_dim", min_value=4, max_value=256)
        _require_finite_float(
            self.rank_floor_target,
            "rank_floor_target",
            min_closed=1.0,
            max_closed=4096.0,
        )
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


def compute_f3_vol_scaled_residual(
    matured_y: Tensor,
    origin_pred: Tensor,
    *,
    origin_sigma: Tensor | None = None,
    valid_mask: Tensor | None = None,
    sigma_floor: float = 0.004,
    sigma_ceil: float = 0.30,
    resid_clip: float = 5.0,
) -> tuple[Tensor, Tensor]:
    """Compute strictly causal volatility-standardized matured residual for `F3` RLS.

    Returns `(resid_vol, effective_valid_mask)` in FP64 -> input dtype with zero host syncs.
    Rows with non-finite or non-positive `origin_sigma` are masked out cleanly.
    """
    _reject_low_precision_dtype(matured_y, "matured_y")
    _reject_low_precision_dtype(origin_pred, "origin_pred")
    if matured_y.ndim != 1 or origin_pred.ndim != 1 or matured_y.shape != origin_pred.shape:
        raise ValueError(
            f"matured_y and origin_pred must be matching 1D tensors; got "
            f"{tuple(matured_y.shape)} vs {tuple(origin_pred.shape)}"
        )
    n_rows = int(matured_y.shape[0])
    dev = matured_y.device
    s_fl = _require_finite_float(sigma_floor, "sigma_floor", min_open=0.0, max_closed=1.0)
    s_ce = _require_finite_float(sigma_ceil, "sigma_ceil", min_open=s_fl, max_closed=10.0)
    r_cl = _require_finite_float(resid_clip, "resid_clip", min_open=0.1, max_closed=50.0)

    if valid_mask is not None:
        vm = _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
    else:
        vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        y64 = matured_y.to(device=dev, dtype=torch.float64)
        p64 = origin_pred.to(device=dev, dtype=torch.float64)
        raw_ok = vm & torch.isfinite(y64) & torch.isfinite(p64)
        diff64 = torch.where(raw_ok, y64 - p64, torch.zeros_like(y64))

        if origin_sigma is not None:
            sig_t = _validate_1d_float(origin_sigma, n_rows, "origin_sigma").to(
                device=dev, dtype=torch.float64
            )
            sig_ok = torch.isfinite(sig_t) & (sig_t > 0.0)
            eff_ok = raw_ok & sig_ok
            sig_safe = torch.where(sig_ok, sig_t, torch.full_like(sig_t, s_fl)).clamp(s_fl, s_ce)
            res64 = torch.where(
                eff_ok, (diff64 / sig_safe).clamp(-r_cl, r_cl), torch.zeros_like(y64)
            )
        else:
            eff_ok = raw_ok
            res64 = torch.where(eff_ok, diff64.clamp(-r_cl, r_cl), torch.zeros_like(y64))

        return res64.to(dtype=matured_y.dtype), eff_ok


def diagnose_f3_z_loss_stability(
    z_loss: Tensor,
    router_params: Sequence[nn.Parameter],
    *,
    main_loss: Tensor | None = None,
    z_loss_runner_scale: float = 1.0,
    z_loss_internal_weight: float = 1e-4,
    max_grad_ratio: float = 0.25,
) -> dict[str, float | bool]:
    """Non-mutating pre-step gradient-norm diagnostic for `F3` ST-MoE z-loss (`#1369 L870-872`).

    Measures exact FP64 L2 gradient norm of `z_loss_runner_scale * z_loss` against `main_loss`
    on `router_params` without mutating any `.grad` attribute.
    """
    _reject_low_precision_dtype(z_loss, "z_loss")
    if main_loss is not None:
        _reject_low_precision_dtype(main_loss, "main_loss")
    scale = _require_finite_float(z_loss_runner_scale, "z_loss_runner_scale", min_closed=0.0)
    int_w = _require_finite_float(z_loss_internal_weight, "z_loss_internal_weight", min_closed=0.0)
    max_r = _require_finite_float(max_grad_ratio, "max_grad_ratio", min_open=0.0)

    active_params = [p for p in router_params if isinstance(p, Tensor) and p.requires_grad]
    z_val = float(z_loss.detach().to(dtype=torch.float64).item())
    eff_z = z_loss.to(dtype=torch.float64) * scale
    eff_z_val = float(eff_z.detach().item())
    is_val_finite = math.isfinite(z_val) and math.isfinite(eff_z_val)

    z_gn = 0.0
    if active_params and eff_z.requires_grad and is_val_finite:
        grads_z = torch.autograd.grad(
            eff_z,
            active_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        sq_z = 0.0
        for g in grads_z:
            if g is not None:
                g64 = g.detach().to(dtype=torch.float64)
                if not bool(torch.isfinite(g64).all().item()):
                    sq_z = float("nan")
                    break
                sq_z += float(g64.square().sum().item())
        z_gn = math.sqrt(sq_z) if math.isfinite(sq_z) else float("nan")

    main_gn = float("nan")
    ratio = float("nan")
    if main_loss is not None and active_params and main_loss.requires_grad:
        grads_m = torch.autograd.grad(
            main_loss.to(dtype=torch.float64),
            active_params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        sq_m = 0.0
        for g in grads_m:
            if g is not None:
                g64 = g.detach().to(dtype=torch.float64)
                if not bool(torch.isfinite(g64).all().item()):
                    sq_m = float("nan")
                    break
                sq_m += float(g64.square().sum().item())
        main_gn = math.sqrt(sq_m) if math.isfinite(sq_m) else float("nan")
        if math.isfinite(z_gn) and math.isfinite(main_gn):
            ratio = z_gn / max(main_gn, 1e-12)

    if main_loss is None:
        is_stable = is_val_finite and math.isfinite(z_gn) and (eff_z_val >= 0.0)
    else:
        is_stable = (
            is_val_finite
            and math.isfinite(z_gn)
            and math.isfinite(main_gn)
            and math.isfinite(ratio)
            and (ratio <= max_r)
        )

    return {
        "z_loss_raw": z_val,
        "z_loss_scaled": eff_z_val,
        "effective_coeff": int_w * scale,
        "z_grad_norm": z_gn,
        "main_grad_norm": main_gn,
        "grad_norm_ratio": ratio,
        "is_stable": bool(is_stable),
    }


# ---------------------------------------------------------------------------
# Section 2: Standalone `F4` Wave 3F Upgrade (Triton + k_loops=1 + u^F4 + Rank Floor)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F4GramRankFloorConfig:
    """Configuration for standalone `F4` FM-8-isolated FP64 Gram rank-floor regularizer."""

    enabled: bool = True
    family: str = "F4"
    r_target: float = 12.0
    weight: float = 0.01
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        fam = validate_wave3f_f345_family(self.family)
        if fam != "F4":
            raise ValueError(f"F4GramRankFloorConfig requires family='F4'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        _require_finite_float(self.r_target, "r_target", min_closed=1.0, max_closed=4096.0)
        _require_finite_float(self.weight, "weight", min_closed=0.0, max_closed=10.0)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F4GramRankFloorRegularizer(nn.Module):
    """Standalone `F4` FM-8-isolated FP64 one-sided participation-ratio floor (`O(N * D^2)`).

    Zero SVD, zero eigh, zero host syncs; zero penalty whenever `PR(C_p) >= min(r_target, D, n-1)`.
    Strict `0-ULP` OFF (`enabled=False` -> `0` params, `0` buffers, `0` RNG draws).
    """

    def __init__(self, config: F4GramRankFloorConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F4GramRankFloorConfig()
        if not self.config.enabled:
            return
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(self.config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )

    def forward(
        self,
        h: Tensor,
        *,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        _reject_low_precision_dtype(h, "F4GramRankFloorRegularizer.h")
        if h.ndim != 2:
            raise ValueError(f"F4GramRankFloorRegularizer expects 2D [N, D]; got {tuple(h.shape)}")
        n_rows, d_dim = int(h.shape[0]), int(h.shape[1])
        dev = h.device
        if valid_mask is not None:
            vm = _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        else:
            vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)
        if fm8_partition_ids is not None:
            pid = _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(
                device=dev
            )
        else:
            pid = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        if not self.config.enabled or n_rows == 0 or d_dim == 0:
            return zero64, {"mean_pr": zero64, "active_partitions": zero64}

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            known = (pid.unsqueeze(1) == codes.unsqueeze(0)).any(dim=1)
            if self.config.unknown_fm8_policy == "raise" and fm8_partition_ids is not None:
                is_pad = pid == FM8_PADDING_CODE
                if bool(((~known) & (~is_pad) & vm).any().item()):
                    raise ValueError("UNKNOWN_FM8_PARTITION_CODE encountered under policy='raise'")

            ok = vm & known & torch.isfinite(h).all(dim=-1)
            h64 = torch.where(ok.unsqueeze(-1), h.to(dtype=torch.float64), zero64)

            loss_acc = zero64
            pr_acc = zero64
            active_p = zero64
            r_tgt = float(self.config.r_target)
            d_f = float(d_dim)

            for code_int in self.config.active_fm8_codes:
                pm = ok & (pid == int(code_int))
                cnt = pm.to(dtype=torch.float64).sum()
                has_p = cnt >= 2.0
                cnt_safe = cnt.clamp_min(1.0)
                pm_f = pm.to(dtype=torch.float64).unsqueeze(-1)
                mean_p = (h64 * pm_f).sum(dim=0, keepdim=True) / cnt_safe
                centered = (h64 - mean_p) * pm_f
                denom_cov = (cnt - 1.0).clamp_min(1.0)
                cov = torch.matmul(centered.transpose(0, 1), centered) / denom_cov
                tr1 = torch.diagonal(cov, dim1=-2, dim2=-1).sum()
                tr2 = cov.square().sum()
                pr_p = (tr1 * tr1) / tr2.clamp_min(1e-24)
                r_cap = torch.minimum(
                    torch.full_like(cnt, min(r_tgt, d_f)),
                    (cnt - 1.0).clamp_min(1.0),
                )
                deficit = F.relu(r_cap - pr_p) / r_cap.clamp_min(1.0)
                pen_p = deficit * deficit
                loss_acc = loss_acc + torch.where(has_p, pen_p, zero64)
                pr_acc = pr_acc + torch.where(has_p, pr_p, zero64)
                active_p = active_p + has_p.to(dtype=torch.float64)

            has_any = active_p > 0.5
            denom_p = active_p.clamp_min(1.0)
            loss_out = torch.where(
                has_any,
                float(self.config.weight) * (loss_acc / denom_p),
                zero64,
            )
            mean_pr = torch.where(has_any, pr_acc / denom_p, zero64)
            return loss_out, {
                "mean_pr": mean_pr.detach(),
                "active_partitions": active_p.detach(),
            }


def compute_f4_tool_uncertainty_u(
    v_tool: Tensor,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Compute standalone `F4` tool-disagreement uncertainty `u^F4 = log(1 + v_tool)` (`#1369`).

    Accepts `[N]` or `[N, 1]` FP32/FP64 `v_tool`; returns `[N]` finite nonnegative uncertainty
    (strictly `0.0` on inactive/masked or non-finite rows, zero host syncs).
    """
    _reject_low_precision_dtype(v_tool, "v_tool")
    if v_tool.ndim == 2 and int(v_tool.shape[1]) == 1:
        v1 = v_tool.squeeze(-1)
    elif v_tool.ndim == 1:
        v1 = v_tool
    else:
        raise ValueError(f"v_tool must have shape [N] or [N, 1]; got {tuple(v_tool.shape)}")
    n_rows = int(v1.shape[0])
    dev = v1.device
    if valid_mask is not None:
        vm = _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
    else:
        vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        v64 = v1.to(dtype=torch.float64)
        ok = vm & torch.isfinite(v64)
        v_safe = torch.where(ok, v64.clamp_min(0.0), torch.zeros_like(v64))
        u64 = torch.log1p(v_safe)
        return torch.where(ok, u64, torch.zeros_like(u64)).to(dtype=v_tool.dtype)


def resolve_f4_single_owner_clock_inputs(
    batch: Mapping[str, Any],
    *,
    dt_clock_owner: Literal["ode_vol_only", "calendar_dt_only", "raw_passthrough"],
    n_rows: int,
    device: torch.device,
) -> tuple[dict[str, Any], Tensor]:
    """Enforce single ownership of `F4` `dt_eff` clock (zero `sqrt(dt) * sigma` double-scaling).

    Returns `(batch_for_f4, dt_eff_proxy_1d)`.
    """
    if dt_clock_owner not in ("ode_vol_only", "calendar_dt_only", "raw_passthrough"):
        raise ValueError(
            f"dt_clock_owner must be in ('ode_vol_only', 'calendar_dt_only', 'raw_passthrough'); "
            f"got {dt_clock_owner!r}"
        )
    raw_dt = batch.get("session_dt_days")
    dt_days = (
        1.0 if raw_dt is None else _require_finite_float(raw_dt, "session_dt_days", min_open=0.0)
    )
    raw_sig = _first_non_none(batch, ("sigma_o2o", "dds_sigma", "realized_vol"))
    sig_t: Tensor | None = None
    if isinstance(raw_sig, Tensor) and int(raw_sig.numel()) >= n_rows:
        _reject_low_precision_dtype(raw_sig, "sigma_dds")
        sig_t = raw_sig.to(device=device, dtype=torch.float32).reshape(-1)[:n_rows]

    out_batch = dict(batch)
    if dt_clock_owner == "ode_vol_only":
        # Single owner = F4 ODE vol clock (`dt_step = 1/k_loops`, `dds_scale = sig/0.018`).
        # Neutralize `session_dt_days` so outer Wave 3D wrapper never double-scales by sqrt(dt).
        out_batch["session_dt_days"] = 1.0
        if sig_t is not None:
            out_batch["dds_sigma"] = sig_t
            s_safe = torch.where(
                torch.isfinite(sig_t) & (sig_t > 0.0),
                sig_t,
                torch.full_like(sig_t, 0.018),
            )
            dt_proxy = torch.clamp(s_safe / 0.018, 0.5, 2.0)
        else:
            dt_proxy = torch.ones((n_rows,), device=device, dtype=torch.float32)
    elif dt_clock_owner == "calendar_dt_only":
        # Single owner = calendar dt (`clamp(sqrt(max(1.0, dt_days)), 0.5, 2.0)`),
        # disabling volatility scaling! Pre-clamping `dt_scale` guarantees bounded finite
        # `dds_sigma in [0.009, 0.036]` in both Mode 1 and Mode 2.
        dt_scale = min(2.0, max(0.5, math.sqrt(max(1.0, dt_days))))
        cal_sig = torch.full((n_rows,), 0.018 * dt_scale, device=device, dtype=torch.float32)
        out_batch["session_dt_days"] = 1.0
        out_batch["dds_sigma"] = cal_sig
        out_batch["realized_vol"] = None
        out_batch["sigma_o2o"] = None
        dt_proxy = torch.full((n_rows,), dt_scale, device=device, dtype=torch.float32)
    else:
        # Raw passthrough parity diagnostic (FP64 scale product prevents float32 overflow)
        if sig_t is not None:
            s_safe = torch.where(
                torch.isfinite(sig_t) & (sig_t > 0.0),
                sig_t,
                torch.full_like(sig_t, 0.018),
            )
            dt_scale = math.sqrt(max(1.0, dt_days))
            dt_proxy = (
                ((s_safe.to(dtype=torch.float64) * dt_scale) / 0.018)
                .clamp(0.5, 2.0)
                .to(dtype=torch.float32)
            )
        else:
            dt_proxy = torch.ones((n_rows,), device=device, dtype=torch.float32)
    return out_batch, dt_proxy


@dataclass(frozen=True)
class F4Wave3FConfig:
    """Configuration for standalone Wave 3F `F4` upgrades (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F4"
    use_triton: bool = True
    k_loops: int = 1
    n_substeps: int = 1
    router_lr_scale: float = 0.50
    dt_clock_owner: Literal["ode_vol_only", "calendar_dt_only", "raw_passthrough"] = "ode_vol_only"
    rank_floor_target: float = 12.0
    rank_floor_weight: float = 0.01
    z_loss_runner_scale: float = 0.001
    domain_churn_scale: float = 0.0
    hidden_dim: int = 128
    ctx_dim: int = 12
    tool_rank: int = 16
    k_routed: int = 6
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        fam = validate_wave3f_f345_family(self.family)
        if fam != "F4":
            raise ValueError(f"F4Wave3FConfig requires family='F4'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        _require_bool(self.use_triton, "use_triton")
        _require_int(self.k_loops, "k_loops", min_value=1, max_value=8)
        _require_int(self.n_substeps, "n_substeps", min_value=1, max_value=8)
        _require_finite_float(self.router_lr_scale, "router_lr_scale", min_open=0.0, max_closed=2.0)
        if self.dt_clock_owner not in (
            "ode_vol_only",
            "calendar_dt_only",
            "raw_passthrough",
        ):
            raise ValueError(f"Invalid dt_clock_owner: {self.dt_clock_owner!r}")
        _require_finite_float(
            self.rank_floor_target,
            "rank_floor_target",
            min_closed=1.0,
            max_closed=4096.0,
        )
        _require_finite_float(
            self.rank_floor_weight, "rank_floor_weight", min_closed=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.z_loss_runner_scale,
            "z_loss_runner_scale",
            min_closed=0.0,
            max_closed=10.0,
        )
        _require_finite_float(
            self.domain_churn_scale,
            "domain_churn_scale",
            min_closed=0.0,
            max_closed=10.0,
        )
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        if (self.hidden_dim % 2) != 0:
            raise ValueError(f"F4 hidden_dim must be even; got {self.hidden_dim}")
        _require_int(self.ctx_dim, "ctx_dim", min_value=1, max_value=256)
        _require_int(self.tool_rank, "tool_rank", min_value=4, max_value=128)
        _require_int(self.k_routed, "k_routed", min_value=1, max_value=32)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


# ---------------------------------------------------------------------------
# Section 3: Standalone `F5` Wave 3F Upgrade (Fixed TabM Loss, Dropout, w2, w1 AdamW, EB)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F5CausalEBConfig:
    """Config for standalone `F5` causal (`mat_day < cur_day`) `1/sigma^2` EB calibrator."""

    enabled: bool = True
    family: str = "F5"
    beta0: float = 1.0
    n0: float = 252.0
    min_matured_sessions: int = 20
    min_scale: float = 0.05
    max_scale: float = 2.0
    decay: float = 1.0
    sigma_floor: float = 0.004
    sigma_ceil: float = 0.30
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        fam = validate_wave3f_f345_family(self.family)
        if fam != "F5":
            raise ValueError(f"F5CausalEBConfig requires family='F5'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        s_min = _require_finite_float(self.min_scale, "min_scale", min_open=0.0, max_closed=10.0)
        s_max = _require_finite_float(
            self.max_scale, "max_scale", min_closed=s_min, max_closed=20.0
        )
        _require_finite_float(self.beta0, "beta0", min_closed=s_min, max_closed=s_max)
        _require_finite_float(self.n0, "n0", min_open=0.0, max_closed=1e7)
        _require_int(
            self.min_matured_sessions,
            "min_matured_sessions",
            min_value=1,
            max_value=10000,
        )
        _require_finite_float(self.decay, "decay", min_open=0.0, max_closed=1.0)
        s_fl = _require_finite_float(self.sigma_floor, "sigma_floor", min_open=0.0, max_closed=1.0)
        _require_finite_float(self.sigma_ceil, "sigma_ceil", min_open=s_fl, max_closed=10.0)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


class F5CausalEBAmplitudeCalibrator(nn.Module):
    """Strictly causal (`mat_day < cur_day`), FM-8-isolated `1/sigma^2` Empirical-Bayes shrinker.

    For each FM-8 partition `p`, accumulates dimensionless FP64 precision-weighted sufficient
    statistics from matured raw `F5` predictions `(origin_mu_raw, matured_y, origin_sigma)`:
      `Q_p = sum (mu_i / sigma_i)^2`,  `C_p = sum (mu_i * y_i) / sigma_i^2`,
      `lambda_eb,p = n0 * (Q_p / n_eff,p)` (session-scaled prior precision, matching M1:1650!),
      `a_p = clip((C_p + lambda_eb,p * beta0) / (Q_p + lambda_eb,p), min_scale, max_scale)`
      once `n_updates,p >= min_matured_sessions` and `Q_p > 0` (else identity `beta0`).

    Properties:
      - Exact scale invariance under `(mu, y, sigma) -> (c*mu, c*y, c*sigma)` AND invariant
        shrinkage horizon `n0` across `w2_init_scale` / breadth (`Top-64`, `Top-256`, `15,000`).
      - Exact `0.000000` `RankIC` drift within every FM-8 partition (`a_p > 0` constant per `p`).
      - Zero cross-partition bleed (`0-ULP` CN -> US invariance).
      - Strict `0-ULP` OFF (`enabled=False` -> `0` params, `0` buffers, `0` RNG draws).
    """

    def __init__(self, config: F5CausalEBConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else F5CausalEBConfig()
        if not self.config.enabled:
            return
        k_s = len(self.config.active_fm8_codes)
        self.register_buffer(
            "_fm8_codes",
            torch.tensor(self.config.active_fm8_codes, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer("_s_xy", torch.zeros((k_s,), dtype=torch.float64), persistent=False)
        self.register_buffer("_s_xx", torch.zeros((k_s,), dtype=torch.float64), persistent=False)
        self.register_buffer("_n_eff", torch.zeros((k_s,), dtype=torch.float64), persistent=False)
        self.register_buffer("_n_updates", torch.zeros((k_s,), dtype=torch.int64), persistent=False)

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        if not self.config.enabled:
            return super()._apply(fn, recurse=recurse)
        fp64_snaps = {n: getattr(self, n) for n in ("_s_xy", "_s_xx", "_n_eff")}
        out = super()._apply(fn, recurse=recurse)
        for n, orig_t in fp64_snaps.items():
            cur_t = getattr(self, n)
            if cur_t.dtype != torch.float64:
                setattr(self, n, orig_t.to(device=cur_t.device, dtype=torch.float64))
        return out

    @torch.no_grad()
    def reset_state(self) -> None:
        if not self.config.enabled:
            return
        self._s_xy.zero_()
        self._s_xx.zero_()
        self._n_eff.zero_()
        self._n_updates.zero_()

    def get_partition_scales_fp64(self, device: torch.device | None = None) -> Tensor:
        """Return current posterior amplitude multipliers `[K_fm8]` in IEEE FP64."""
        b0 = float(self.config.beta0)
        s_min = float(self.config.min_scale)
        s_max = float(self.config.max_scale)
        if not self.config.enabled:
            dev = device if device is not None else torch.device("cpu")
            b0_c = max(s_min, min(s_max, b0))
            return torch.full(
                (len(self.config.active_fm8_codes),),
                b0_c,
                device=dev,
                dtype=torch.float64,
            )
        s_xy = self._s_xy if device is None else self._s_xy.to(device=device)
        s_xx = self._s_xx if device is None else self._s_xx.to(device=device)
        n_eff = self._n_eff if device is None else self._n_eff.to(device=device)
        n_upd = self._n_updates if device is None else self._n_updates.to(device=device)
        n0 = float(self.config.n0)
        min_sess = int(self.config.min_matured_sessions)

        ready = (n_upd >= min_sess) & (n_eff > 0.0) & (s_xx > 0.0)
        avg_q = torch.where(ready, s_xx / n_eff.clamp_min(1.0), torch.ones_like(s_xx))
        lam_eb = n0 * avg_q
        denom = torch.where(ready, s_xx + lam_eb, torch.ones_like(s_xx))
        raw = torch.where(ready, (s_xy + lam_eb * b0) / denom, torch.full_like(s_xx, b0))
        return raw.clamp(s_min, s_max)

    @torch.no_grad()
    def update_matured(
        self,
        origin_mu_raw: Tensor,
        matured_y: Tensor,
        *,
        origin_sigma: Tensor | None = None,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
    ) -> Tensor:
        """Update per-partition FP64 EB moments from strictly matured (`mat_day < cur_day`) obs."""
        _reject_low_precision_dtype(origin_mu_raw, "origin_mu_raw")
        _reject_low_precision_dtype(matured_y, "matured_y")
        _validate_mode_a_causal_days(
            origin_day=origin_day,
            mat_day=mat_day,
            cur_day=cur_day,
            caller="F5CausalEBAmplitudeCalibrator.update_matured",
        )
        mu1 = origin_mu_raw[:, 0] if origin_mu_raw.ndim == 2 else origin_mu_raw
        if mu1.ndim != 1 or matured_y.ndim != 1 or mu1.shape != matured_y.shape:
            raise ValueError(
                f"origin_mu_raw and matured_y must align on [N]; got "
                f"{tuple(origin_mu_raw.shape)} vs {tuple(matured_y.shape)}"
            )
        n_rows = int(mu1.shape[0])
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, n_rows, "valid_mask")
        if fm8_partition_ids is not None:
            _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids")
        if origin_sigma is not None:
            _validate_1d_float(origin_sigma, n_rows, "origin_sigma")

        if not self.config.enabled or n_rows == 0:
            return self.get_partition_scales_fp64(device=mu1.device)

        dev = self._s_xy.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mu64 = mu1.detach().to(device=dev, dtype=torch.float64)
            y64 = matured_y.detach().to(device=dev, dtype=torch.float64)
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
            if (
                self.config.unknown_fm8_policy == "raise"
                and fm8_partition_ids is not None
                and bool(((~known) & (pid != FM8_PADDING_CODE) & vm).any().item())
            ):
                raise ValueError("UNKNOWN_FM8_PARTITION_CODE in F5CausalEBAmplitudeCalibrator")

            if origin_sigma is not None:
                sig64 = origin_sigma.detach().to(device=dev, dtype=torch.float64)
                sig_ok = torch.isfinite(sig64) & (sig64 > 0.0)
                s_safe = torch.where(
                    sig_ok,
                    sig64,
                    torch.full_like(sig64, float(self.config.sigma_floor)),
                ).clamp(float(self.config.sigma_floor), float(self.config.sigma_ceil))
                ok = vm & known & sig_ok & torch.isfinite(mu64) & torch.isfinite(y64)
                inv_sig = torch.where(ok, 1.0 / s_safe, torch.zeros_like(s_safe))
            else:
                ok = vm & known & torch.isfinite(mu64) & torch.isfinite(y64)
                inv_sig = ok.to(dtype=torch.float64)

            mu_n = torch.where(ok, mu64 * inv_sig, torch.zeros_like(mu64))
            y_n = torch.where(ok, y64 * inv_sig, torch.zeros_like(y64))
            q_row = mu_n * mu_n
            c_row = mu_n * y_n

            match_nk = (pid.unsqueeze(1) == codes.unsqueeze(0)) & ok.unsqueeze(1)
            match_f = match_nk.to(dtype=torch.float64)  # [N, K]
            cnt_k = match_f.sum(dim=0)  # [K]
            has_k = cnt_k > 0.5
            q_add = torch.matmul(match_f.transpose(0, 1), q_row)  # [K]
            c_add = torch.matmul(match_f.transpose(0, 1), c_row)  # [K]

            dec = float(self.config.decay)
            cand_xx = torch.where(has_k, self._s_xx * dec + q_add, self._s_xx)
            cand_xy = torch.where(has_k, self._s_xy * dec + c_add, self._s_xy)
            cand_neff = torch.where(has_k, self._n_eff * dec + 1.0, self._n_eff)
            fin_k = (
                torch.isfinite(cand_xx)
                & torch.isfinite(cand_xy)
                & torch.isfinite(cand_neff)
                & (cand_xx >= 0.0)
            )
            commit_k = has_k & fin_k

            self._s_xx.copy_(torch.where(commit_k, cand_xx, self._s_xx))
            self._s_xy.copy_(torch.where(commit_k, cand_xy, self._s_xy))
            self._n_eff.copy_(torch.where(commit_k, cand_neff, self._n_eff))
            self._n_updates.copy_(self._n_updates + commit_k.to(dtype=torch.int64))
            return self.get_partition_scales_fp64(device=dev)

    def predict(
        self,
        mu_raw: Tensor,
        *,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Scale `mu_raw` (`[N]` or `[N, O]`) by strictly positive causal EB scales.

        Preserves bit-exact `mu_raw` (including `-0.0` sign bit `0x80000000`) on masked rows and
        returns `(mu_cal, row_scales_1d)` with zero host syncs under default `mask` policy.
        """
        _reject_low_precision_dtype(mu_raw, "mu_raw")
        if mu_raw.ndim not in (1, 2):
            raise ValueError(f"mu_raw must be 1D [N] or 2D [N, O]; got {tuple(mu_raw.shape)}")
        n_rows = int(mu_raw.shape[0])
        dev = mu_raw.device
        if valid_mask is not None:
            vm = _require_bool_mask_1d(valid_mask, n_rows, "valid_mask").to(device=dev)
        else:
            vm = torch.ones((n_rows,), device=dev, dtype=torch.bool)
        if fm8_partition_ids is not None:
            pid = _validate_fm8_ids_1d(fm8_partition_ids, n_rows, "fm8_partition_ids").to(
                device=dev
            )
        else:
            pid = torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev, dtype=torch.int64)

        if not self.config.enabled or n_rows == 0:
            ones = torch.ones((n_rows,), device=dev, dtype=mu_raw.dtype)
            return mu_raw, ones

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            codes = self._fm8_codes.to(device=dev, dtype=torch.int64)
            scales_k = self.get_partition_scales_fp64(device=dev)  # [K] FP64
            match_nk = pid.unsqueeze(1) == codes.unsqueeze(0)  # [N, K]
            known = match_nk.any(dim=1)
            if (
                self.config.unknown_fm8_policy == "raise"
                and fm8_partition_ids is not None
                and bool(((~known) & (pid != FM8_PADDING_CODE) & vm).any().item())
            ):
                raise ValueError(
                    "UNKNOWN_FM8_PARTITION_CODE in F5CausalEBAmplitudeCalibrator.predict"
                )
            row_scale64 = torch.matmul(match_nk.to(dtype=torch.float64), scales_k)
            b0_clamped = max(
                float(self.config.min_scale),
                min(float(self.config.max_scale), float(self.config.beta0)),
            )
            row_scale64 = torch.where(known, row_scale64, torch.full_like(row_scale64, b0_clamped))

            if mu_raw.ndim == 1:
                ok = vm & known & torch.isfinite(mu_raw)
                scaled = (mu_raw.to(dtype=torch.float64) * row_scale64).to(dtype=mu_raw.dtype)
                mu_out = torch.where(ok, scaled, mu_raw)
            else:
                ok = vm & known & torch.isfinite(mu_raw).all(dim=-1)
                scaled = (mu_raw.to(dtype=torch.float64) * row_scale64.unsqueeze(-1)).to(
                    dtype=mu_raw.dtype
                )
                mu_out = torch.where(ok.unsqueeze(-1), scaled, mu_raw)

            scale_out = torch.where(ok, row_scale64, torch.ones_like(row_scale64)).to(
                dtype=mu_raw.dtype
            )
            return mu_out, scale_out


def _tabm_mini_plus_forward_with_dropout(
    tabm_head: nn.Module,
    x_a: Tensor,
    *,
    dropout_p: float,
    fallback_mu: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Exact factored `TabM-mini+` forward with optional training-only `Dropout(p)` on `h1`.

    Bit-exact `0-ULP` parity with frozen `F5TrueTabMMiniPlusHead.forward` in `.eval()` or when
    `dropout_p == 0.0`, plus native `u_epistemic = log1p(epistemic_var[:, 0])`.
    """
    _reject_low_precision_dtype(x_a, "F5Wave3FRegularizedTabM.x_a")
    if fallback_mu is not None:
        _reject_low_precision_dtype(fallback_mu, "F5Wave3FRegularizedTabM.fallback_mu")
    n_a = int(x_a.shape[0])
    if valid_mask is not None:
        _require_bool_mask_1d(valid_mask, n_a, "valid_mask")
    dp = _require_finite_float(dropout_p, "dropout_p", min_closed=0.0, max_open=1.0)

    cfg_h = getattr(tabm_head, "config", None)
    enabled_h = bool(getattr(cfg_h, "enabled", True))
    n_horizons = int(getattr(tabm_head, "n_horizons", 4))
    k_members = int(getattr(tabm_head, "k_members", 8))
    in_dim = int(getattr(tabm_head, "in_dim", int(x_a.shape[-1]) if x_a.ndim == 2 else 0))
    eps_h = float(getattr(cfg_h, "eps", 1e-6))

    dev = x_a.device
    if not enabled_h:
        if fallback_mu is not None:
            z = torch.zeros_like(fallback_mu)
            u_z = torch.zeros((n_a,), device=dev, dtype=fallback_mu.dtype)
            return {
                "mu_a": fallback_mu,
                "members": fallback_mu.unsqueeze(1),
                "epistemic_var": z,
                "epistemic_std": z,
                "dir_consensus": torch.ones_like(fallback_mu),
                "u_epistemic": u_z,
            }
        z_out = torch.zeros((n_a, n_horizons), device=dev, dtype=x_a.dtype)
        return {
            "mu_a": z_out,
            "members": z_out.unsqueeze(1),
            "epistemic_var": z_out,
            "epistemic_std": z_out,
            "dir_consensus": torch.ones_like(z_out),
            "u_epistemic": torch.zeros((n_a,), device=dev, dtype=x_a.dtype),
        }

    if n_a == 0:
        z_mu = torch.zeros((0, n_horizons), device=dev, dtype=torch.float32)
        z_m = torch.zeros((0, k_members, n_horizons), device=dev, dtype=torch.float32)
        return {
            "mu_a": z_mu,
            "members": z_m,
            "epistemic_var": z_mu,
            "epistemic_std": z_mu,
            "dir_consensus": z_mu,
            "u_epistemic": torch.zeros((0,), device=dev, dtype=torch.float32),
        }

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        x32 = x_a.to(dtype=torch.float32)
        x32 = torch.where(torch.isfinite(x32), x32, torch.zeros_like(x32))
        if x32.ndim != 2 or int(x32.shape[1]) != in_dim:
            raise ValueError(
                f"F5Wave3FRegularizedTabM expected shape [N, {in_dim}]; got {tuple(x32.shape)}"
            )

        rms_w = getattr(tabm_head, "rms_weight", None)
        w1 = getattr(tabm_head, "w1", None)
        r1 = getattr(tabm_head, "r1", None)
        s1 = getattr(tabm_head, "s1", None)
        b1 = getattr(tabm_head, "b1", None)
        r2 = getattr(tabm_head, "r2", None)
        w2 = getattr(tabm_head, "w2", None)
        s2 = getattr(tabm_head, "s2", None)
        b2 = getattr(tabm_head, "b2", None)
        r_skip = getattr(tabm_head, "r_skip", None)
        res_lin = getattr(tabm_head, "res_linear", None)
        if any(p is None for p in (rms_w, w1, r1, s1, b1, r2, w2, s2, b2, r_skip, res_lin)):
            raise RuntimeError("TabM parameters missing while enabled=True")

        xn = _fp64_rmsnorm(x32, rms_w, eps=eps_h)

        # Factored Layer 1 + Wave 3F training-only Dropout on h1 (0-ULP identity in eval!)
        w1_k = w1.unsqueeze(0) * r1.unsqueeze(1)  # [K, H, D_in]
        pre1 = torch.einsum("nd,khd->nkh", xn, w1_k)
        h1 = F.silu(pre1 * s1.unsqueeze(0) + b1.unsqueeze(0))
        if dp > 0.0 and tabm_head.training:
            h1 = F.dropout(h1, p=dp, training=True)

        # Factored Layer 2: independent per-member readout `w2 [K, O, H]`
        h1_r2 = h1 * r2.unsqueeze(0)
        out_mlp = torch.einsum("nkh,koh->nko", h1_r2, w2) * s2.unsqueeze(0) + b2.unsqueeze(0)

        # Member-diverse linear skip
        w_skip_k = res_lin.weight.unsqueeze(0) * r_skip.unsqueeze(1)
        out_skip = torch.einsum("nd,kod->nko", xn, w_skip_k)
        if res_lin.bias is not None:
            out_skip = out_skip + res_lin.bias.view(1, 1, n_horizons)

        members = out_mlp + out_skip  # [N, K, O]

        # Exact IEEE-754 FP64 ensemble mean & unbiased Bessel `1/(K-1)` epistemic variance
        m64 = members.to(dtype=torch.float64)
        mu64 = m64.mean(dim=1)
        var64 = (m64 - mu64.unsqueeze(1)).square().sum(dim=1) / float(max(1, k_members - 1))
        std64 = torch.sqrt(var64.clamp_min(0.0) + 1e-12)
        dir_cons = torch.sign(members.detach()).mean(dim=1).abs()
        u_ep64 = torch.log1p(var64[:, 0].clamp_min(0.0))

        mu_out = mu64.to(dtype=torch.float32)
        var_out = var64.to(dtype=torch.float32)
        std_out = std64.to(dtype=torch.float32)
        u_ep_out = u_ep64.to(dtype=torch.float32)
        if valid_mask is not None:
            vm = valid_mask.to(device=dev)
            vm2 = vm.unsqueeze(-1)
            vm3 = vm.view(n_a, 1, 1)
            if fallback_mu is not None:
                mu_fb = fallback_mu.to(device=dev, dtype=torch.float32)
                if mu_fb.ndim == 1 and n_horizons == 1 and int(mu_fb.shape[0]) == n_a:
                    mu_fb = mu_fb.unsqueeze(-1)
                if mu_fb.shape != mu_out.shape:
                    raise ValueError(
                        f"fallback_mu shape {tuple(mu_fb.shape)} != expected {tuple(mu_out.shape)}"
                    )
            else:
                mu_fb = torch.zeros_like(mu_out)
            mu_out = torch.where(vm2, mu_out, mu_fb)
            members = torch.where(vm3, members, mu_fb.unsqueeze(1).expand_as(members))
            var_out = torch.where(vm2, var_out, torch.zeros_like(var_out))
            std_out = torch.where(vm2, std_out, torch.zeros_like(std_out))
            dir_cons = torch.where(vm2, dir_cons, torch.ones_like(dir_cons))
            u_ep_out = torch.where(vm, u_ep_out, torch.zeros_like(u_ep_out))

        return {
            "mu_a": mu_out,
            "members": members,
            "epistemic_var": var_out,
            "epistemic_std": std_out,
            "dir_consensus": dir_cons,
            "u_epistemic": u_ep_out,
        }


class F5Wave3FRegularizedTabMHead(nn.Module):
    """Standalone Wave 3F `F5` `TabM-mini+` head with `0.05/sqrt(H)` `w2` init & `Dropout(0.20)`.

    Strict `0-ULP` OFF (`enabled=False` -> `0` params, `0` buffers, `0` RNG draws).
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        family: str = "F5",
        in_dim: int = 128,
        tabm_k: int = 8,
        tabm_hidden_dim: int = 64,
        n_horizons: int = 4,
        w2_init_scale: float = 0.05,
        tabm_dropout: float = 0.20,
        individual_loss_weight: float = 0.85,
    ) -> None:
        super().__init__()
        fam = validate_wave3f_f345_family(family)
        if fam != "F5":
            raise ValueError(f"F5Wave3FRegularizedTabMHead requires family='F5'; got {family!r}")
        _require_bool(enabled, "enabled")
        _require_finite_float(w2_init_scale, "w2_init_scale", min_open=0.0, max_closed=1.0)
        _require_finite_float(tabm_dropout, "tabm_dropout", min_closed=0.0, max_open=1.0)
        _require_finite_float(
            individual_loss_weight,
            "individual_loss_weight",
            min_closed=0.0,
            max_closed=1.0,
        )
        self.enabled = bool(enabled)
        self.family = fam
        self.in_dim = int(in_dim)
        self.k_members = int(tabm_k)
        self.n_horizons = int(n_horizons)
        self.w2_init_scale = float(w2_init_scale)
        self.tabm_dropout = float(tabm_dropout)
        self.individual_loss_weight = float(individual_loss_weight)

        if not self.enabled:
            self.base_tabm: nn.Module | None = None
            return

        pack = _load_wave3d_pack("F5")
        self.base_tabm = pack.F5TrueTabMMiniPlusHead(
            pack.F5TrueTabMConfig(
                enabled=True,
                family="F5",
                in_dim=int(in_dim),
                tabm_k=int(tabm_k),
                tabm_hidden_dim=int(tabm_hidden_dim),
                n_horizons=int(n_horizons),
                individual_loss_weight=float(individual_loss_weight),
                ensemble_loss_weight=1.0 - float(individual_loss_weight),
            )
        )
        with torch.no_grad():
            if self.base_tabm.w2 is not None:
                self.base_tabm.w2.mul_(self.w2_init_scale)

    def forward(
        self,
        x_a: Tensor,
        *,
        fallback_mu: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _reject_low_precision_dtype(x_a, "F5Wave3FRegularizedTabMHead.x_a")
        if fallback_mu is not None:
            _reject_low_precision_dtype(fallback_mu, "F5Wave3FRegularizedTabMHead.fallback_mu")
        if valid_mask is not None:
            _require_bool_mask_1d(valid_mask, int(x_a.shape[0]), "valid_mask")
        if not self.enabled or self.base_tabm is None:
            n_a = int(x_a.shape[0])
            dev = x_a.device
            if fallback_mu is not None:
                z = torch.zeros_like(fallback_mu)
                return {
                    "mu_a": fallback_mu,
                    "members": fallback_mu.unsqueeze(1),
                    "epistemic_var": z,
                    "epistemic_std": z,
                    "dir_consensus": torch.ones_like(fallback_mu),
                    "u_epistemic": torch.zeros((n_a,), device=dev, dtype=fallback_mu.dtype),
                }
            z_out = torch.zeros((n_a, self.n_horizons), device=dev, dtype=x_a.dtype)
            return {
                "mu_a": z_out,
                "members": z_out.unsqueeze(1),
                "epistemic_var": z_out,
                "epistemic_std": z_out,
                "dir_consensus": torch.ones_like(z_out),
                "u_epistemic": torch.zeros((n_a,), device=dev, dtype=x_a.dtype),
            }
        self.base_tabm.train(self.training)
        return _tabm_mini_plus_forward_with_dropout(
            self.base_tabm,
            x_a,
            dropout_p=self.tabm_dropout,
            fallback_mu=fallback_mu,
            valid_mask=valid_mask,
        )


def compute_f5_tabm_channel_a_loss(
    members: Tensor,
    targets: Tensor,
    *,
    valid_mask: Tensor | None = None,
    sample_weights: Tensor | None = None,
    individual_loss_weight: float = 0.85,
    loss_kind: Literal["mse", "huber"] = "mse",
    huber_delta: float = 3.0,
    r1: Tensor | None = None,
    r_skip: Tensor | None = None,
    anchor_pull_weight: float = 0.0,
) -> dict[str, Tensor]:
    """Fixed Wave 3F `F5` TabM objective (`0.85 * mse_mem + 0.15 * mse_mu` + controlled ablation!).

    Cures the inverted `run_wave3d:4255` formula (`0.85 * mse_mu + 0.15 * mse_mem`), logs
    per-member loss, ensemble-mean loss, exact population member dispersion (`mse_mem - mse_mu`
    under MSE!), Bessel epistemic variance, and optional rank-1 adapter anchor-pull L2.
    """
    _reject_low_precision_dtype(members, "compute_f5_tabm_channel_a_loss.members")
    _reject_low_precision_dtype(targets, "compute_f5_tabm_channel_a_loss.targets")
    if sample_weights is not None:
        _reject_low_precision_dtype(sample_weights, "compute_f5_tabm_channel_a_loss.sample_weights")
    if members.ndim != 3:
        raise ValueError(f"members must be 3D [N, K, O]; got {tuple(members.shape)}")
    w_ind = _require_finite_float(
        individual_loss_weight, "individual_loss_weight", min_closed=0.0, max_closed=1.0
    )
    w_ens = 1.0 - w_ind
    if loss_kind not in ("mse", "huber"):
        raise ValueError(f"loss_kind must be 'mse' or 'huber'; got {loss_kind!r}")
    h_del = _require_finite_float(huber_delta, "huber_delta", min_open=0.0, max_closed=100.0)
    ap_w = _require_finite_float(
        anchor_pull_weight, "anchor_pull_weight", min_closed=0.0, max_closed=1.0
    )

    n_rows, k_mem, n_o = (
        int(members.shape[0]),
        int(members.shape[1]),
        int(members.shape[2]),
    )
    dev = members.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        m64 = members.to(dtype=torch.float64)
        y64 = targets.to(device=dev, dtype=torch.float64)
        if y64.ndim == 1:
            y64 = y64.unsqueeze(-1)
        if y64.ndim != 2 or y64.shape != (n_rows, n_o):
            raise ValueError(f"targets shape {tuple(y64.shape)} != expected {(n_rows, n_o)}")

        ok = torch.isfinite(y64) & torch.isfinite(m64).all(dim=1)
        if valid_mask is not None:
            if not isinstance(valid_mask, Tensor) or valid_mask.dtype != torch.bool:
                raise ValueError("valid_mask must be a bool Tensor")
            vm = valid_mask.to(device=dev)
            if vm.ndim == 1 and int(vm.shape[0]) == n_rows:
                vm = vm.unsqueeze(-1)
            elif vm.ndim == 2 and int(vm.shape[0]) == n_rows and int(vm.shape[1]) in (1, n_o):
                pass
            else:
                raise ValueError(
                    f"valid_mask shape {tuple(vm.shape)} incompatible with {(n_rows, n_o)}"
                )
            ok = ok & vm

        w = ok.to(dtype=torch.float64)
        if sample_weights is not None:
            if sample_weights.ndim not in (1, 2) or int(sample_weights.shape[0]) != n_rows:
                raise ValueError(
                    f"sample_weights shape {tuple(sample_weights.shape)} "
                    f"incompatible with N={n_rows}"
                )
            sw = sample_weights.to(device=dev, dtype=torch.float64)
            if sw.ndim == 1:
                sw = sw.unsqueeze(-1)
            elif int(sw.shape[1]) not in (1, n_o):
                raise ValueError(
                    f"sample_weights shape {tuple(sample_weights.shape)} incompatible with O={n_o}"
                )
            sw_s = torch.where(torch.isfinite(sw) & (sw > 0.0), sw, torch.zeros_like(sw))
            w = w * sw_s

        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        w_sum = w.sum()
        has_w = w_sum > 0.0
        denom = torch.where(has_w, w_sum, torch.ones_like(w_sum))

        y_s = torch.where(ok, y64, zero64)
        m_s = torch.where(ok.unsqueeze(1), m64, zero64)
        mu_s = m_s.mean(dim=1)  # [N, O]

        if loss_kind == "mse":
            ind_el = (m_s - y_s.unsqueeze(1)).square().mean(dim=1)
            ens_el = (mu_s - y_s).square()
        else:
            ind_el = F.huber_loss(
                m_s, y_s.unsqueeze(1).expand_as(m_s), reduction="none", delta=h_del
            ).mean(dim=1)
            ens_el = F.huber_loss(mu_s, y_s, reduction="none", delta=h_del)

        disp_el = (m_s - mu_s.unsqueeze(1)).square().mean(dim=1)  # population Var_K
        loss_ind = torch.where(has_w, (ind_el * w).sum() / denom, zero64)
        loss_ens = torch.where(has_w, (ens_el * w).sum() / denom, zero64)
        disp_mean = torch.where(has_w, (disp_el * w).sum() / denom, zero64)
        bessel_scale = float(k_mem) / float(max(1, k_mem - 1)) if k_mem > 1 else 0.0
        bessel_var = disp_mean * bessel_scale

        anchor_loss = zero64
        if ap_w > 0.0:
            if r1 is not None:
                _reject_low_precision_dtype(r1, "r1")
                anchor_loss = (
                    anchor_loss + (r1.to(device=dev, dtype=torch.float64) - 1.0).square().mean()
                )
            if r_skip is not None:
                _reject_low_precision_dtype(r_skip, "r_skip")
                anchor_loss = (
                    anchor_loss + (r_skip.to(device=dev, dtype=torch.float64) - 1.0).square().mean()
                )
            anchor_loss = anchor_loss * ap_w

        loss_total = w_ind * loss_ind + w_ens * loss_ens + anchor_loss
        out_dt = members.dtype
        return {
            "loss_total": loss_total.to(dtype=out_dt),
            "loss_member_mean": loss_ind.to(dtype=out_dt),
            "loss_ensemble_mean": loss_ens.to(dtype=out_dt),
            "member_dispersion_var": disp_mean.detach().to(dtype=out_dt),
            "bessel_epistemic_var": bessel_var.detach().to(dtype=out_dt),
            "anchor_pull_loss": anchor_loss.to(dtype=out_dt),
            "individual_loss_weight": torch.tensor(w_ind, device=dev, dtype=torch.float64),
            "ensemble_loss_weight": torch.tensor(w_ens, device=dev, dtype=torch.float64),
        }


@dataclass(frozen=True)
class F5Wave3FConfig:
    """Configuration for standalone Wave 3F `F5` upgrades (`enabled=False` -> `0-ULP` OFF)."""

    enabled: bool = True
    family: str = "F5"
    individual_loss_weight: float = 0.85
    ensemble_loss_weight: float = 0.15
    loss_kind: Literal["mse", "huber"] = "mse"
    huber_delta: float = 3.0
    w2_init_scale: float = 0.05
    tabm_dropout: float = 0.20
    tabm_w1_lr_scale: float = 1.0
    tabm_w1_weight_decay: float = 0.03
    anchor_pull_weight: float = 1e-3
    eb_enabled: bool = True
    eb_apply_in_eval: bool = True
    eb_beta0: float = 1.0
    eb_n0: float = 252.0
    eb_min_matured_sessions: int = 20
    eb_min_scale: float = 0.05
    eb_max_scale: float = 2.0
    eb_decay: float = 1.0
    sigma_floor: float = 0.004
    sigma_ceil: float = 0.30
    hidden_dim: int = 128
    in_prices_dim: int = 16
    in_ch_a_dim: int = 43
    n_heads: int = 4
    n_landmarks: int = 16
    tabm_k: int = 8
    tabm_hidden_dim: int = 64
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES
    unknown_fm8_policy: Literal["mask", "auto", "raise"] = "mask"

    def __post_init__(self) -> None:
        fam = validate_wave3f_f345_family(self.family)
        if fam != "F5":
            raise ValueError(f"F5Wave3FConfig requires family='F5'; got {self.family!r}")
        _require_bool(self.enabled, "enabled")
        w_ind = _require_finite_float(
            self.individual_loss_weight,
            "individual_loss_weight",
            min_closed=0.0,
            max_closed=1.0,
        )
        w_ens = _require_finite_float(
            self.ensemble_loss_weight,
            "ensemble_loss_weight",
            min_closed=0.0,
            max_closed=1.0,
        )
        if abs((w_ind + w_ens) - 1.0) > 1e-6:
            raise ValueError(
                f"individual_loss_weight + ensemble_loss_weight must equal 1.0; "
                f"got {w_ind} + {w_ens}"
            )
        if self.loss_kind not in ("mse", "huber"):
            raise ValueError(f"loss_kind must be 'mse' or 'huber'; got {self.loss_kind!r}")
        _require_finite_float(self.huber_delta, "huber_delta", min_open=0.0, max_closed=100.0)
        _require_finite_float(self.w2_init_scale, "w2_init_scale", min_open=0.0, max_closed=1.0)
        _require_finite_float(self.tabm_dropout, "tabm_dropout", min_closed=0.0, max_open=1.0)
        _require_finite_float(
            self.tabm_w1_lr_scale, "tabm_w1_lr_scale", min_open=0.0, max_closed=10.0
        )
        _require_finite_float(
            self.tabm_w1_weight_decay,
            "tabm_w1_weight_decay",
            min_closed=0.0,
            max_closed=1.0,
        )
        _require_finite_float(
            self.anchor_pull_weight,
            "anchor_pull_weight",
            min_closed=0.0,
            max_closed=1.0,
        )
        _require_bool(self.eb_enabled, "eb_enabled")
        _require_bool(self.eb_apply_in_eval, "eb_apply_in_eval")
        F5CausalEBConfig(
            enabled=self.eb_enabled,
            family="F5",
            beta0=self.eb_beta0,
            n0=self.eb_n0,
            min_matured_sessions=self.eb_min_matured_sessions,
            min_scale=self.eb_min_scale,
            max_scale=self.eb_max_scale,
            decay=self.eb_decay,
            sigma_floor=self.sigma_floor,
            sigma_ceil=self.sigma_ceil,
            active_fm8_codes=self.active_fm8_codes,
            unknown_fm8_policy=self.unknown_fm8_policy,
        )
        _require_int(self.hidden_dim, "hidden_dim", min_value=8, max_value=4096)
        _require_int(self.in_prices_dim, "in_prices_dim", min_value=1, max_value=512)
        _require_int(self.in_ch_a_dim, "in_ch_a_dim", min_value=0, max_value=512)
        _require_int(self.n_heads, "n_heads", min_value=1, max_value=64)
        _require_int(self.n_landmarks, "n_landmarks", min_value=2, max_value=256)
        if self.tabm_k not in (4, 8, 16):
            raise ValueError(f"tabm_k must be in (4, 8, 16); got {self.tabm_k}")
        _require_int(self.tabm_hidden_dim, "tabm_hidden_dim", min_value=4, max_value=1024)
        _validate_fm8_codes_tuple(self.active_fm8_codes)
        _require_unknown_fm8_policy(self.unknown_fm8_policy)


def build_f5_wave3f_param_groups(
    modules: Sequence[nn.Module],
    *,
    tabm_head: nn.Module | None,
    base_lr: float,
    weight_decay: float,
    muon_lr_scale: float,
    tabm_w1_lr_scale: float = 1.0,
    tabm_w1_weight_decay: float = 0.03,
) -> list[dict[str, Any]]:
    """Build exact `AS6-08` `F5` optimizer groups moving `tabm_head.w1` OFF Muon -> AdamW `WD=0.03`.

    Guarantees:
      - `tabm_head.w1` ALWAYS routes to `use_muon=False`, `lr = base_lr * tabm_w1_lr_scale`,
        `weight_decay = tabm_w1_weight_decay` (default `0.03`), NEVER `10x` Muon!
      - Non-exempt 2D hidden weights route to `use_muon=True`, `lr = base_lr * muon_lr_scale`,
        `weight_decay = weight_decay / muon_lr_scale`, `muon_lr_scale = 1.0` (exact `AS6-08`,
        zero double-scaling!).
      - 3D/readout/router/spectral/memory weights route to `adamw_decay` (`base_lr`, `wd`).
      - Zero-WD leaves (`.r1/.r2/.s1/.s2/.b1/.b2/.r_skip/.bias/.rms_weight/.feature_scale`) and
        all 1D/norm params route to `adamw_no_decay` (`wd = 0.0`).
    """
    lr_b = _require_finite_float(base_lr, "base_lr", min_open=0.0)
    wd_b = _require_finite_float(weight_decay, "weight_decay", min_closed=0.0, max_closed=1.0)
    m_sc = _require_finite_float(muon_lr_scale, "muon_lr_scale", min_open=0.0)
    w1_lrs = _require_finite_float(tabm_w1_lr_scale, "tabm_w1_lr_scale", min_open=0.0)
    w1_wd = _require_finite_float(
        tabm_w1_weight_decay, "tabm_w1_weight_decay", min_closed=0.0, max_closed=1.0
    )

    tabm_w1_ids: set[int] = set()
    if tabm_head is not None:
        w1_p = getattr(tabm_head, "w1", None)
        if isinstance(w1_p, nn.Parameter):
            tabm_w1_ids.add(id(w1_p))
        base_t = getattr(tabm_head, "base_tabm", None)
        if base_t is not None and isinstance(getattr(base_t, "w1", None), nn.Parameter):
            tabm_w1_ids.add(id(base_t.w1))

    param_to_mod: dict[int, nn.Module] = {}
    for root_m in modules:
        for sub_m in root_m.modules():
            for p_loc in sub_m.parameters(recurse=False):
                param_to_mod[id(p_loc)] = sub_m

    tabm_w1_params: list[nn.Parameter] = []
    muon_2d: list[nn.Parameter] = []
    adamw_decay: list[nn.Parameter] = []
    adamw_no_decay: list[nn.Parameter] = []
    seen: set[int] = set()

    for root_m in modules:
        for name, p in root_m.named_parameters():
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            parts = tuple(seg.lower() for seg in name.split(".") if seg)
            leaf = parts[-1] if parts else ""
            parent_segs = set(parts[:-1])
            owner = param_to_mod.get(id(p))

            # Wave 3F F5 cure: move `tabm_head.w1` strictly OFF Muon -> 1x AdamW with WD=0.03!
            is_tabm_w1 = (id(p) in tabm_w1_ids) or (
                leaf == "w1" and any("tabm" in seg for seg in parent_segs)
            )
            if is_tabm_w1:
                tabm_w1_params.append(p)
                continue

            if p.ndim < 2 or leaf in _EXACT_F5_ZERO_WD_LEAVES:
                adamw_no_decay.append(p)
                continue
            if owner is not None:
                m_cls = type(owner).__name__.lower()
                if isinstance(owner, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm)) or (
                    "rmsnorm" in m_cls
                ):
                    adamw_no_decay.append(p)
                    continue
                if (
                    "spectrallinear" in m_cls
                    or hasattr(owner, "weight_u")
                    or isinstance(owner, nn.Embedding)
                    or "router" in m_cls
                    or any(tok in m_cls for tok in ("memory", "titans", "hrr"))
                ):
                    adamw_decay.append(p)
                    continue

            if (
                p.ndim > 2
                or min(int(s) for s in p.shape) <= 1
                or leaf in _EXACT_F5_ADAMW_DECAY_LEAVES
                or bool(parent_segs.intersection(_EXACT_F5_ADAMW_DECAY_SEGMENTS))
            ):
                adamw_decay.append(p)
            else:
                muon_2d.append(p)

    groups: list[dict[str, Any]] = []
    if muon_2d:
        groups.append(
            {
                "name": "f5_muon_2d",
                "params": muon_2d,
                "lr": lr_b * m_sc,
                "weight_decay": wd_b / m_sc,
                "use_muon": True,
                "muon_lr_scale": 1.0,
                "modular_duality": False,
            }
        )
    if tabm_w1_params:
        groups.append(
            {
                "name": "f5_tabm_w1_adamw_decay",
                "params": tabm_w1_params,
                "lr": lr_b * w1_lrs,
                "weight_decay": w1_wd,
                "use_muon": False,
            }
        )
    if adamw_decay:
        groups.append(
            {
                "name": "f5_adamw_decay",
                "params": adamw_decay,
                "lr": lr_b,
                "weight_decay": wd_b,
                "use_muon": False,
            }
        )
    if adamw_no_decay:
        groups.append(
            {
                "name": "f5_adamw_no_decay",
                "params": adamw_no_decay,
                "lr": lr_b,
                "weight_decay": 0.0,
                "use_muon": False,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# Section 4: Unified Reversible `Wave3FFamilyHandle` & `attach_wave3f_family_upgrade`
# ---------------------------------------------------------------------------


@dataclass
class Wave3FFamilyHandle:
    """Reversible standalone Wave 3F upgrade handle (`enabled=False` -> literal `0-ULP` OFF!)."""

    family: Literal["F3", "F4", "F5"]
    enabled: bool
    model: nn.Module
    cfg: F3Wave3FConfig | F4Wave3FConfig | F5Wave3FConfig
    w3d_handle: Any = None
    w3d_module: nn.Module | None = None
    f4_rank_floor: F4GramRankFloorRegularizer | None = None
    f5_eb_calibrator: F5CausalEBAmplitudeCalibrator | None = None
    f5_tabm_head: nn.Module | None = None
    f5_modules: tuple[nn.Module, ...] = ()
    aux_state: dict[str, Any] = field(default_factory=dict)
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list)
    removed: bool = False

    def set_alpha_rls(self, alpha_rls: float, *, reset_memory: bool = True) -> None:
        """Set causal `F3` RLS emission multiplier (`alpha_rls in [0, 1]`) w/ isolated replay."""
        if self.family != "F3":
            raise ValueError(f"set_alpha_rls is strictly F3-only; handle family={self.family}")
        a_val = _require_finite_float(alpha_rls, "alpha_rls", min_closed=0.0, max_closed=1.0)
        if not self.enabled or self.removed:
            return
        self.aux_state["alpha_rls"] = a_val
        if reset_memory:
            self.reset_memory()

    def reset_memory(self) -> None:
        """Reset family-native causal memory / calibration state cleanly."""
        if not self.enabled or self.removed:
            return
        if self.family == "F3":
            if self.w3d_module is not None and hasattr(self.w3d_module, "reset_memory"):
                self.w3d_module.reset_memory()
        elif self.family == "F4":
            self.aux_state.pop("f4_last_out", None)
            self.aux_state.pop("f4_last_u_tool", None)
        elif self.family == "F5" and self.f5_eb_calibrator is not None:
            self.f5_eb_calibrator.reset_state()

    def post_step_maintenance(self) -> None:
        """Delegate post-step family maintenance cleanly (0 mutations when OFF or removed)."""
        if not self.enabled or self.removed:
            return
        if self.w3d_handle is not None and hasattr(self.w3d_handle, "post_step_maintenance"):
            self.w3d_handle.post_step_maintenance()
            return
        if self.family == "F3" and self.w3d_module is not None:
            self.w3d_module.post_step_maintenance()
        elif self.family == "F4" and self.w3d_module is not None:
            last_out = self.aux_state.get("f4_last_out")
            if isinstance(last_out, Mapping):
                self.w3d_module.post_step_maintenance(last_out)
        elif self.family == "F5":
            for mod in self.f5_modules:
                fn = getattr(mod, "post_step_maintenance", None)
                if callable(fn):
                    fn()

    def step_matured(
        self,
        *,
        origin_h: Tensor | None = None,
        matured_y: Tensor,
        origin_pred: Tensor,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        asset_ids: Tensor | None = None,
        origin_sigma: Tensor | None = None,
        dt_days: float = 1.0,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
    ) -> Any:
        """Strictly causal lag-2 matured update (`F3`: vol-scaled RLS; `F5`: `1/sigma^2` EB).

        Accepts the unified `#1374` runner contract (`valid_mask=None`, `fm8_partition_ids=None`,
        optional `asset_ids` and `origin_day`) and enforces Mode-A / Reserve / causal day seals
        fail-closed even when `enabled=False`.
        """
        _validate_mode_a_causal_days(
            origin_day=origin_day,
            mat_day=mat_day,
            cur_day=cur_day,
            caller="Wave3FFamilyHandle.step_matured",
        )
        dt_val = _require_finite_float(dt_days, "dt_days", min_open=0.0)
        if asset_ids is not None:
            n_check = int(matured_y.shape[0]) if isinstance(matured_y, Tensor) else 0
            _validate_fm8_ids_1d(asset_ids, n_check, "asset_ids")
        if not self.enabled or self.removed:
            return None

        if self.family == "F3":
            if self.w3d_module is None or origin_h is None:
                return None
            f3_cfg = self.cfg
            if not isinstance(f3_cfg, F3Wave3FConfig):
                raise TypeError("Invalid F3 config on Wave3FFamilyHandle")
            n_rows = int(matured_y.shape[0])
            dev_y = matured_y.device
            vm_eff = (
                valid_mask
                if valid_mask is not None
                else torch.ones((n_rows,), device=dev_y, dtype=torch.bool)
            )
            fm8_eff = (
                fm8_partition_ids
                if fm8_partition_ids is not None
                else torch.full((n_rows,), FM8_DEFAULT_US_CODE, device=dev_y, dtype=torch.int64)
            )
            resid_vol, eff_vm = compute_f3_vol_scaled_residual(
                matured_y,
                origin_pred,
                origin_sigma=origin_sigma,
                valid_mask=vm_eff,
                sigma_floor=f3_cfg.sigma_floor,
                sigma_ceil=f3_cfg.sigma_ceil,
                resid_clip=f3_cfg.resid_clip,
            )
            return self.w3d_module.update_matured(
                origin_h.detach(),
                resid_vol.detach(),
                valid_mask=eff_vm,
                dt_days=max(1e-3, dt_val),
                fm8_partition_ids=fm8_eff,
            )

        if self.family == "F5":
            if self.f5_eb_calibrator is None:
                return None
            return self.f5_eb_calibrator.update_matured(
                origin_pred,
                matured_y,
                origin_sigma=origin_sigma,
                valid_mask=valid_mask,
                fm8_partition_ids=fm8_partition_ids,
                origin_day=origin_day,
                mat_day=mat_day,
                cur_day=cur_day,
            )

        return None

    def compute_channel_a_loss(
        self,
        out_dict: Mapping[str, Any],
        targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
        individual_loss_weight: float | None = None,
        horizon_idx: int | None = None,
    ) -> dict[str, Tensor] | None:
        """Family-native Channel-A objective (`F5`: `0.85*mse_mem + 0.15*mse_mu` + ablation)."""
        if not self.enabled or self.removed:
            return None
        if self.family != "F5":
            return None
        f5_cfg = self.cfg
        if not isinstance(f5_cfg, F5Wave3FConfig):
            raise TypeError("Invalid F5 config on Wave3FFamilyHandle")
        members = out_dict.get("tabm_members")
        if not isinstance(members, Tensor):
            raise KeyError("F5 compute_channel_a_loss requires 'tabm_members' Tensor in out_dict")
        if horizon_idx is not None:
            h_i = _require_int(
                horizon_idx,
                "horizon_idx",
                min_value=0,
                max_value=int(members.shape[2]) - 1,
            )
            members_eff = members[:, :, h_i : h_i + 1]
        elif targets.ndim == 1 and int(members.shape[2]) > 1:
            members_eff = members[:, :, 0:1]
        else:
            members_eff = members
        w_ind = (
            float(individual_loss_weight)
            if individual_loss_weight is not None
            else float(f5_cfg.individual_loss_weight)
        )
        r1_p = getattr(self.f5_tabm_head, "r1", None) if self.f5_tabm_head is not None else None
        rsk_p = (
            getattr(self.f5_tabm_head, "r_skip", None) if self.f5_tabm_head is not None else None
        )
        return compute_f5_tabm_channel_a_loss(
            members_eff,
            targets,
            valid_mask=valid_mask,
            sample_weights=sample_weights,
            individual_loss_weight=w_ind,
            loss_kind=f5_cfg.loss_kind,
            huber_delta=f5_cfg.huber_delta,
            r1=r1_p,
            r_skip=rsk_p,
            anchor_pull_weight=f5_cfg.anchor_pull_weight,
        )

    def get_param_groups(
        self,
        *,
        base_lr: float,
        weight_decay: float,
        muon_lr_scale: float,
        router_lr_scale: float | None = None,
    ) -> list[dict[str, Any]]:
        """Build exact `AS6-08` standalone family param groups (`muon_lr_scale=1.0` on Muon)."""
        if not self.enabled or self.removed:
            return []
        lr_b = _require_finite_float(base_lr, "base_lr", min_open=0.0)
        wd_b = _require_finite_float(weight_decay, "weight_decay", min_closed=0.0, max_closed=1.0)
        m_sc = _require_finite_float(muon_lr_scale, "muon_lr_scale", min_open=0.0)

        if self.family == "F3":
            if self.w3d_module is None or not isinstance(self.cfg, F3Wave3FConfig):
                return []
            pack = _load_wave3d_pack("F3")
            rr_sc = (
                _require_finite_float(
                    router_lr_scale, "router_lr_scale", min_open=0.0, max_closed=1.0
                )
                if router_lr_scale is not None
                else float(self.cfg.router_rls_lr_ratio)
            )
            raw = pack.classify_f3_wave3d_param_groups(
                self.w3d_module,
                base_lr=lr_b,
                muon_lr_scale=m_sc,
                weight_decay=wd_b,
                router_rls_lr_ratio=rr_sc,
            )
            out: list[dict[str, Any]] = []
            for grp in raw:
                g_copy = dict(grp)
                if "name" not in g_copy:
                    g_copy["name"] = str(g_copy.get("group_role", "f3_group"))
                if bool(g_copy.get("use_muon", False)):
                    g_copy["muon_lr_scale"] = 1.0
                    g_copy["modular_duality"] = False
                out.append(g_copy)
            return out

        if self.family == "F4":
            if self.w3d_module is None or not isinstance(self.cfg, F4Wave3FConfig):
                return []
            r_sc = (
                _require_finite_float(
                    router_lr_scale, "router_lr_scale", min_open=0.0, max_closed=2.0
                )
                if router_lr_scale is not None
                else float(self.cfg.router_lr_scale)
            )
            raw_f4 = self.w3d_module.get_optimizer_param_groups(
                base_lr=lr_b,
                weight_decay=wd_b,
                muon_lr_scale=m_sc,
                router_lr_scale=r_sc,
            )
            out_f4: list[dict[str, Any]] = []
            for grp in raw_f4:
                g_copy = dict(grp)
                if bool(g_copy.get("use_muon", False)):
                    g_copy["muon_lr_scale"] = 1.0
                    g_copy["modular_duality"] = False
                out_f4.append(g_copy)
            return out_f4

        # F5
        if not isinstance(self.cfg, F5Wave3FConfig):
            return []
        mods = self.f5_modules
        if not mods and self.f5_tabm_head is not None:
            mods = (self.f5_tabm_head,)
        return build_f5_wave3f_param_groups(
            mods,
            tabm_head=self.f5_tabm_head,
            base_lr=lr_b,
            weight_decay=wd_b,
            muon_lr_scale=m_sc,
            tabm_w1_lr_scale=self.cfg.tabm_w1_lr_scale,
            tabm_w1_weight_decay=self.cfg.tabm_w1_weight_decay,
        )

    def remove(self) -> None:
        """Restore every wrapper, hook, snapshot, and owned submodule (`0-ULP` reversible)."""
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        self.removed = True


def _attach_f3_upgrade(
    model: nn.Module,
    cfg: F3Wave3FConfig,
    *,
    w3d_handle: Any,
    active_fm8_codes: tuple[int, ...],
    device: torch.device,
) -> Wave3FFamilyHandle:
    pack = _load_wave3d_pack("F3")
    restore_cbs: list[Callable[[], None]] = []
    aux_state: dict[str, Any] = {"alpha_rls": float(cfg.alpha_rls)}

    if w3d_handle is not None:
        w3d_mod = getattr(w3d_handle, "w3d_module", None)
        if w3d_mod is None:
            raise ValueError("F3 w3d_handle provided without w3d_module")
        owns_w3d = False
    else:
        _, d_h = _infer_model_device_and_hidden_dim(
            model, device=device, default_hidden_dim=cfg.hidden_dim
        )
        n_heads = 4 if (d_h % 4 == 0 and d_h >= 32) else 2
        n_landmarks = min(16, max(4, d_h // 4))
        w3d_mod = pack.F3Wave3DArchBundle(
            pack.F3Wave3DConfig(
                enabled=True,
                family="F3",
                hidden_dim=d_h,
                n_phys_blocks=1,
                num_loops=2,
                min_loops=2,
                n_heads=n_heads,
                n_landmarks=n_landmarks,
                d_ff=d_h,
                rls_dim=min(cfg.rls_dim, max(8, d_h // 2)),
                rls_ridge=cfg.rls_ridge,
                rls_lambda_min=cfg.rls_lambda_min,
                rls_lambda_max=cfg.rls_lambda_max,
                rank_floor_target=float(min(cfg.rank_floor_target, max(4.0, float(d_h // 4)))),
                active_fm8_codes=active_fm8_codes,
                unknown_fm8_policy=cfg.unknown_fm8_policy,
            )
        ).to(device=device, dtype=torch.float32)
        model.add_module("w3f_f3_core", w3d_mod)
        restore_cbs.append(lambda: delattr(model, "w3f_f3_core"))
        owns_w3d = True

    # Apply Wave 3F RLS stabilization (`rls_ridge=8.0, gamma_rls=0.05, lambda in [0.92, 0.995]`)
    rls_mod = getattr(w3d_mod, "rls", None)
    if rls_mod is not None and getattr(rls_mod, "config", None) is not None:
        orig_rls_cfg = rls_mod.config
        orig_gamma_snap = rls_mod.gamma_rls.detach().clone()
        orig_lam_snap = rls_mod._last_lam_eff_fm8.detach().clone()
        new_rls_cfg = dataclasses.replace(
            orig_rls_cfg,
            rls_ridge=float(cfg.rls_ridge),
            rls_lambda_min=float(cfg.rls_lambda_min),
            rls_lambda_max=float(cfg.rls_lambda_max),
        )
        rls_mod.config = new_rls_cfg
        with torch.no_grad():
            rls_mod.gamma_rls.fill_(float(cfg.gamma_rls_init))
            if not bool(rls_mod._has_innov_ema_fm8.any().item()):
                rls_mod._last_lam_eff_fm8.fill_(float(cfg.rls_lambda_max))

        def _restore_rls() -> None:
            rls_mod.config = orig_rls_cfg
            with torch.no_grad():
                rls_mod.gamma_rls.copy_(orig_gamma_snap.to(device=rls_mod.gamma_rls.device))
                rls_mod._last_lam_eff_fm8.copy_(
                    orig_lam_snap.to(device=rls_mod._last_lam_eff_fm8.device)
                )

        restore_cbs.append(_restore_rls)

    # Wrap `w3d_mod.forward` to enforce exact `h_emit = h_loop + alpha_rls * delta_rls` + diag
    orig_w3d_fwd = w3d_mod.forward

    def _f3_alpha_rls_fwd(x0: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, dict[str, Any]]:
        h_final, diag = orig_w3d_fwd(x0, *args, **kwargs)
        alpha = float(aux_state["alpha_rls"])
        h_loop = diag["h_loop"]
        dev_x = x0.device
        n_a = int(x0.shape[0])

        vm_kw = kwargs.get("valid_mask")
        fm8_kw = kwargs.get("fm8_partition_ids")
        vm_b = (
            vm_kw.to(device=dev_x, dtype=torch.bool)
            if isinstance(vm_kw, Tensor)
            else torch.ones((n_a,), device=dev_x, dtype=torch.bool)
        )
        if isinstance(fm8_kw, Tensor) and w3d_mod.loop_driver is not None:
            codes_b = w3d_mod.loop_driver._fm8_codes.to(device=dev_x, dtype=torch.int64)
            known_b = (
                fm8_kw.to(device=dev_x, dtype=torch.int64).unsqueeze(1) == codes_b.unsqueeze(0)
            ).any(dim=1)
        else:
            known_b = torch.ones((n_a,), device=dev_x, dtype=torch.bool)
        ok_b = vm_b & known_b & torch.isfinite(x0).all(dim=-1)

        zero_x = torch.zeros_like(x0)
        raw_delta = torch.where(ok_b.unsqueeze(-1), h_final - h_loop, zero_x)
        if alpha == 1.0:
            h_emit = h_final
            eff_delta = raw_delta
        elif alpha == 0.0:
            # Strict zero RLS injection (no 0.0 * NaN; preserves -0.0 on inactive rows!)
            h_emit = torch.where(ok_b.unsqueeze(-1), h_loop, x0)
            eff_delta = zero_x
        else:
            eff_delta = alpha * raw_delta
            h_emit = torch.where(ok_b.unsqueeze(-1), h_loop + eff_delta, x0)

        if alpha != 1.0 and w3d_mod.rank_floor is not None:
            rf_loss, rf_diag = w3d_mod.rank_floor(
                h_emit,
                valid_mask=ok_b,
                fm8_partition_ids=fm8_kw,
            )
            diag = dict(diag)
            diag["rank_floor_loss"] = rf_loss
            diag["mean_pr"] = rf_diag["mean_pr"]
        else:
            diag = dict(diag)

        h_loop_ok = torch.where(ok_b.unsqueeze(-1), h_loop.detach(), zero_x)
        d_norm = torch.linalg.vector_norm(eff_delta.detach().to(dtype=torch.float64))
        h_norm = torch.linalg.vector_norm(h_loop_ok.to(dtype=torch.float64))
        diag["alpha_rls"] = torch.tensor(alpha, device=dev_x, dtype=torch.float64)
        diag["rls_delta_norm_ratio"] = (d_norm / (h_norm + 1e-8)).to(dtype=torch.float32)
        aux_state["f3_last_diag"] = diag
        aux_state["last_origin_h"] = h_loop.detach()
        return h_emit, diag

    w3d_mod.forward = _f3_alpha_rls_fwd  # type: ignore[method-assign]
    restore_cbs.append(lambda: setattr(w3d_mod, "forward", orig_w3d_fwd))

    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_model_fwd = getattr(model, fwd_attr)

    def _f3_model_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        aux_state.pop("f3_last_diag", None)
        res = orig_model_fwd(batch, *args, **kwargs)
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if not isinstance(out_d, dict):
            return res
        if owns_w3d:
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_t = out_d.get(h_key)
            if isinstance(h_t, Tensor) and h_t.ndim == 2 and int(h_t.shape[0]) > 0:
                n_a = int(h_t.shape[0])
                fm8, vm = _extract_batch_fm8_and_valid(batch, n_a, h_t.device)
                adv = batch.get("adv_usd")
                adv_t = (
                    adv.to(device=h_t.device, dtype=torch.float32).reshape(-1)[:n_a]
                    if isinstance(adv, Tensor) and int(adv.numel()) >= n_a
                    else None
                )
                h_emit, _ = w3d_mod(h_t, adv_usd=adv_t, valid_mask=vm, fm8_partition_ids=fm8)
                out_d[h_key] = h_emit
                if "hidden" in out_d and h_key != "hidden":
                    out_d["hidden"] = h_emit

        f3_diag = aux_state.get("f3_last_diag")
        if isinstance(f3_diag, Mapping):
            z_raw = f3_diag["z_loss"].to(dtype=torch.float32)
            rf_l = f3_diag["rank_floor_loss"].to(dtype=torch.float32)
            z_scaled = (float(cfg.z_loss_runner_scale) * z_raw).clamp(
                min=0.0, max=float(cfg.z_loss_max_cap)
            )
            out_d["w3f_aux_reg_loss"] = rf_l + z_scaled
            out_d["w3d_aux_reg_loss"] = out_d["w3f_aux_reg_loss"]
            out_d["w3f_f3_z_loss_raw"] = z_raw
            out_d["w3f_f3_z_loss_scaled"] = z_scaled
            out_d["w3f_f3_alpha_rls"] = f3_diag["alpha_rls"]
            out_d["w3f_f3_rls_delta_norm_ratio"] = f3_diag["rls_delta_norm_ratio"]
            out_d["w3f_f3_mean_pr"] = f3_diag["mean_pr"]
        return res

    setattr(model, fwd_attr, _f3_model_fwd)
    restore_cbs.append(lambda: setattr(model, fwd_attr, orig_model_fwd))

    model._w3f_attached_family = "F3"  # type: ignore[attr-defined]
    restore_cbs.append(lambda: delattr(model, "_w3f_attached_family"))

    return Wave3FFamilyHandle(
        family="F3",
        enabled=True,
        model=model,
        cfg=cfg,
        w3d_handle=w3d_handle,
        w3d_module=w3d_mod,
        aux_state=aux_state,
        restore_callbacks=restore_cbs,
    )


def _attach_f4_upgrade(
    model: nn.Module,
    cfg: F4Wave3FConfig,
    *,
    w3d_handle: Any,
    active_fm8_codes: tuple[int, ...],
    device: torch.device,
) -> Wave3FFamilyHandle:
    pack = _load_wave3d_pack("F4")
    restore_cbs: list[Callable[[], None]] = []
    aux_state: dict[str, Any] = {}
    eff_triton = bool(cfg.use_triton and device.type == "cuda")

    if w3d_handle is not None:
        w3d_mod = getattr(w3d_handle, "w3d_module", None)
        if w3d_mod is None:
            raise ValueError("F4 w3d_handle provided without w3d_module")
        owns_w3d = False
        orig_cfgs: list[tuple[Any, Any]] = []
        for sub_m, updates in (
            (
                w3d_mod,
                {
                    "k_loops": int(cfg.k_loops),
                    "n_substeps": int(cfg.n_substeps),
                    "use_triton": eff_triton,
                },
            ),
            (getattr(w3d_mod, "inner_gate", None), {"k_loops": int(cfg.k_loops)}),
            (
                getattr(w3d_mod, "ode_cell", None),
                {"n_substeps": int(cfg.n_substeps), "use_triton": eff_triton},
            ),
            (getattr(w3d_mod, "arsenal_mlp", None), {"use_triton": eff_triton}),
        ):
            if sub_m is not None and hasattr(sub_m, "cfg"):
                orig_c = sub_m.cfg
                orig_cfgs.append((sub_m, orig_c))
                sub_m.cfg = dataclasses.replace(orig_c, **updates)

        def _restore_f4_cfgs() -> None:
            for sub_m, orig_c in orig_cfgs:
                sub_m.cfg = orig_c

        restore_cbs.append(_restore_f4_cfgs)
    else:
        _, d_h = _infer_model_device_and_hidden_dim(
            model, device=device, default_hidden_dim=cfg.hidden_dim
        )
        w3d_mod = pack.F4Wave3DBreakthroughBlock(
            pack.F4Wave3DBlockConfig(
                enabled=True,
                family="F4",
                hidden_dim=d_h,
                ctx_dim=cfg.ctx_dim,
                k_loops=int(cfg.k_loops),
                n_substeps=int(cfg.n_substeps),
                tool_rank=min(cfg.tool_rank, max(4, d_h // 4)),
                k_routed=cfg.k_routed,
                use_triton=eff_triton,
                unknown_fm8_policy=cfg.unknown_fm8_policy,
            )
        ).to(device=device, dtype=torch.float32)
        model.add_module("w3f_f4_core", w3d_mod)
        restore_cbs.append(lambda: delattr(model, "w3f_f4_core"))
        owns_w3d = True

    rank_floor = F4GramRankFloorRegularizer(
        F4GramRankFloorConfig(
            enabled=True,
            family="F4",
            r_target=cfg.rank_floor_target,
            weight=cfg.rank_floor_weight,
            active_fm8_codes=active_fm8_codes,
            unknown_fm8_policy=cfg.unknown_fm8_policy,
        )
    ).to(device=device)
    model.add_module("w3f_f4_rank_floor", rank_floor)
    restore_cbs.append(lambda: delattr(model, "w3f_f4_rank_floor"))

    # Capture live differentiable `f4_out` via a read-only forward hook (zero detaching!)
    def _f4_capture_hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
        if isinstance(out, Mapping):
            aux_state["f4_live_out"] = out
            aux_state["f4_last_out"] = {
                k: v.detach() for k, v in out.items() if isinstance(v, Tensor)
            }

    hook_h = w3d_mod.register_forward_hook(_f4_capture_hook)
    restore_cbs.append(hook_h.remove)

    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_model_fwd = getattr(model, fwd_attr)

    def _f4_model_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        aux_state.pop("f4_live_out", None)
        n_pre, dev_pre = _infer_batch_rows(batch)
        dt_proxy: Tensor | None = None
        if n_pre is not None and dev_pre is not None:
            batch_f4, dt_proxy = resolve_f4_single_owner_clock_inputs(
                batch,
                dt_clock_owner=cfg.dt_clock_owner,
                n_rows=n_pre,
                device=dev_pre,
            )
        else:
            batch_f4 = dict(batch)

        res = orig_model_fwd(batch_f4, *args, **kwargs)
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if not isinstance(out_d, dict):
            return res

        h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
        h_t = out_d.get(h_key)
        if not isinstance(h_t, Tensor) or h_t.ndim != 2 or int(h_t.shape[0]) == 0:
            return res
        n_a = int(h_t.shape[0])
        fm8, vm = _extract_batch_fm8_and_valid(batch_f4, n_a, h_t.device)

        if owns_w3d:
            px = batch_f4.get("prices")
            px_t = (
                px.to(device=h_t.device, dtype=torch.float32)[:n_a]
                if isinstance(px, Tensor) and px.ndim == 2 and int(px.shape[0]) >= n_a
                else torch.zeros((n_a, 16), device=h_t.device, dtype=torch.float32)
            )
            ctx = batch_f4.get("context")
            ctx_t = (
                ctx.to(device=h_t.device, dtype=torch.float32)[:n_a]
                if isinstance(ctx, Tensor) and ctx.ndim == 2 and int(ctx.shape[0]) >= n_a
                else torch.zeros((n_a, cfg.ctx_dim), device=h_t.device, dtype=torch.float32)
            )
            adv = batch_f4.get("adv_usd")
            adv_t = (
                adv.to(device=h_t.device, dtype=torch.float32).reshape(-1)[:n_a]
                if isinstance(adv, Tensor) and int(adv.numel()) >= n_a
                else None
            )
            sig_in = _first_non_none(batch_f4, ("dds_sigma", "realized_vol", "sigma_o2o"))
            sig_t = (
                sig_in.to(device=h_t.device, dtype=torch.float32).reshape(-1)[:n_a]
                if isinstance(sig_in, Tensor) and int(sig_in.numel()) >= n_a
                else None
            )
            f4_out = w3d_mod(
                h_t,
                px_t,
                ctx_t,
                adv_usd=adv_t,
                sigma_dds=sig_t,
                fm8_partition_ids=fm8,
                valid_mask=vm,
            )
            h_eff = f4_out["h_eff"]
            out_d[h_key] = h_eff
            if "hidden" in out_d and h_key != "hidden":
                out_d["hidden"] = h_eff
        else:
            f4_out = aux_state.get("f4_live_out")
            h_eff = f4_out["h_eff"] if isinstance(f4_out, Mapping) and "h_eff" in f4_out else h_t

        rf_loss, rf_diag = rank_floor(h_eff, valid_mask=vm, fm8_partition_ids=fm8)
        z_loss = (
            f4_out["router_z_loss"].to(dtype=torch.float32)
            if isinstance(f4_out, Mapping) and isinstance(f4_out.get("router_z_loss"), Tensor)
            else torch.zeros((), device=h_t.device, dtype=torch.float32)
        )
        churn_l = (
            f4_out["domain_churn_reg"].to(dtype=torch.float32)
            if isinstance(f4_out, Mapping) and isinstance(f4_out.get("domain_churn_reg"), Tensor)
            else torch.zeros((), device=h_t.device, dtype=torch.float32)
        )
        reg_total = (
            rf_loss.to(dtype=torch.float32)
            + float(cfg.z_loss_runner_scale) * z_loss
            + float(cfg.domain_churn_scale) * churn_l
        )
        out_d["w3f_aux_reg_loss"] = reg_total
        out_d["w3d_aux_reg_loss"] = reg_total
        out_d["w3f_f4_rank_floor_loss"] = rf_loss.to(dtype=torch.float32)
        out_d["w3f_f4_mean_pr"] = rf_diag["mean_pr"]
        out_d["w3f_f4_dt_clock_owner"] = cfg.dt_clock_owner
        if dt_proxy is not None:
            out_d["w3f_f4_dt_eff_proxy"] = dt_proxy.to(device=h_t.device)

        if isinstance(f4_out, Mapping) and isinstance(f4_out.get("v_tool"), Tensor):
            u_f4 = compute_f4_tool_uncertainty_u(f4_out["v_tool"], valid_mask=vm)
            out_d["w3f_f4_u_tool"] = u_f4
            out_d["u_f4"] = u_f4
            aux_state["f4_last_u_tool"] = u_f4.detach()

        return res

    setattr(model, fwd_attr, _f4_model_fwd)
    restore_cbs.append(lambda: setattr(model, fwd_attr, orig_model_fwd))

    model._w3f_attached_family = "F4"  # type: ignore[attr-defined]
    restore_cbs.append(lambda: delattr(model, "_w3f_attached_family"))

    return Wave3FFamilyHandle(
        family="F4",
        enabled=True,
        model=model,
        cfg=cfg,
        w3d_handle=w3d_handle,
        w3d_module=w3d_mod,
        f4_rank_floor=rank_floor,
        aux_state=aux_state,
        restore_callbacks=restore_cbs,
    )


def _attach_f5_upgrade(
    model: nn.Module,
    cfg: F5Wave3FConfig,
    *,
    w3d_handle: Any,
    active_fm8_codes: tuple[int, ...],
    device: torch.device,
) -> Wave3FFamilyHandle:
    pack = _load_wave3d_pack("F5")
    restore_cbs: list[Callable[[], None]] = []
    aux_state: dict[str, Any] = {}

    if w3d_handle is not None:
        tabm_head = getattr(model, "w3d_f5_tabm_head", getattr(w3d_handle, "w3d_module", None))
        f5_h = getattr(w3d_handle, "f5_handle", None)
        f5_mods: tuple[nn.Module, ...] = (
            tuple(f5_h.modules)
            if f5_h is not None
            else ((tabm_head,) if tabm_head is not None else ())
        )
        if tabm_head is None:
            raise ValueError("F5 w3d_handle provided without attached w3d_f5_tabm_head")
    else:
        _, d_h = _infer_model_device_and_hidden_dim(
            model, device=device, default_hidden_dim=cfg.hidden_dim
        )
        n_heads = 4 if (d_h % 4 == 0 and d_h >= 32) else 2
        n_landmarks = min(16, max(4, d_h // 4))
        f5_w3d_cfg = pack.F5Wave3DConfig(
            enabled=True,
            family="F5",
            hidden_dim=d_h,
            in_prices_dim=cfg.in_prices_dim,
            in_ch_a_dim=cfg.in_ch_a_dim,
            n_heads=n_heads,
            n_landmarks=n_landmarks,
            tabm_k=cfg.tabm_k,
            tabm_hidden_dim=min(cfg.tabm_hidden_dim, max(32, d_h // 2)),
            d_ff_shared=d_h,
            d_ff_routed=max(32, (d_h * 3) // 4),
            active_fm8_codes=active_fm8_codes,
            unknown_fm8_policy=cfg.unknown_fm8_policy,
        )
        f5_h = pack.attach_f5_wave3d_arch_pieces(model, f5_w3d_cfg)
        restore_cbs.append(f5_h.remove)
        tabm_head = getattr(model, "w3d_f5_tabm_head", None)
        f5_mods = tuple(f5_h.modules)
        if tabm_head is None:
            raise RuntimeError("F5 Wave 3D attachment failed to register w3d_f5_tabm_head")

    # 1. Scale `tabm_head.w2` by `0.05` (`0.05 / sqrt(H)` init) with exact snapshot restore!
    if getattr(tabm_head, "w2", None) is not None:
        orig_w2_snap = tabm_head.w2.detach().clone()
        with torch.no_grad():
            tabm_head.w2.mul_(float(cfg.w2_init_scale))

        def _restore_w2() -> None:
            with torch.no_grad():
                tabm_head.w2.copy_(orig_w2_snap.to(device=tabm_head.w2.device))

        restore_cbs.append(_restore_w2)

    # 2. Wrap `tabm_head.forward` with Wave 3F `Dropout(p=0.20)` on `h1` (`0-ULP` eval parity!)
    orig_tabm_fwd = tabm_head.forward

    def _f5_tabm_dropout_fwd(
        x_a: Tensor,
        *,
        fallback_mu: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        return _tabm_mini_plus_forward_with_dropout(
            tabm_head,
            x_a,
            dropout_p=cfg.tabm_dropout,
            fallback_mu=fallback_mu,
            valid_mask=valid_mask,
        )

    tabm_head.forward = _f5_tabm_dropout_fwd  # type: ignore[method-assign]
    restore_cbs.append(lambda: setattr(tabm_head, "forward", orig_tabm_fwd))

    # 3. Attach standalone causal `1/sigma^2` EB amplitude calibrator
    eb_cal = F5CausalEBAmplitudeCalibrator(
        F5CausalEBConfig(
            enabled=cfg.eb_enabled,
            family="F5",
            beta0=cfg.eb_beta0,
            n0=cfg.eb_n0,
            min_matured_sessions=cfg.eb_min_matured_sessions,
            min_scale=cfg.eb_min_scale,
            max_scale=cfg.eb_max_scale,
            decay=cfg.eb_decay,
            sigma_floor=cfg.sigma_floor,
            sigma_ceil=cfg.sigma_ceil,
            active_fm8_codes=active_fm8_codes,
            unknown_fm8_policy=cfg.unknown_fm8_policy,
        )
    ).to(device=device)
    model.add_module("w3f_f5_eb_calibrator", eb_cal)
    restore_cbs.append(lambda: delattr(model, "w3f_f5_eb_calibrator"))

    # 4. Wrap model forward to expose native uncertainty + causal EB amplitude calibration
    fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_model_fwd = getattr(model, fwd_attr)

    def _f5_model_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        res = orig_model_fwd(batch, *args, **kwargs)
        out_d = res[0] if isinstance(res, tuple) and isinstance(res[0], dict) else res
        if not isinstance(out_d, dict):
            return res
        mu_raw = out_d.get("tabm_mu_a")
        if isinstance(mu_raw, Tensor) and mu_raw.ndim >= 1 and int(mu_raw.shape[0]) > 0:
            n_a = int(mu_raw.shape[0])
            fm8, vm = _extract_batch_fm8_and_valid(batch, n_a, mu_raw.device)
            out_d["tabm_mu_a_raw"] = mu_raw
            mu_cal, eb_scale = eb_cal.predict(mu_raw, fm8_partition_ids=fm8, valid_mask=vm)
            out_d["tabm_mu_a_cal"] = mu_cal
            out_d["w3f_f5_eb_scale"] = eb_scale
            # During eval, anchor downstream Channel-B quantiles & OOS scoring on EB-calibrated mu!
            if cfg.eb_enabled and cfg.eb_apply_in_eval and (not model.training):
                out_d["tabm_mu_a"] = mu_cal

            ep_var = out_d.get("tabm_epistemic_var")
            if isinstance(ep_var, Tensor) and ep_var.ndim == 2 and int(ep_var.shape[0]) == n_a:
                v0 = ep_var[:, 0].to(dtype=torch.float64)
                ok_v = vm & torch.isfinite(v0)
                u_f5 = torch.where(ok_v, torch.log1p(v0.clamp_min(0.0)), torch.zeros_like(v0))
                out_d["w3f_f5_u_epistemic"] = u_f5.to(dtype=mu_raw.dtype)
                out_d["u_f5"] = out_d["w3f_f5_u_epistemic"]
                cnt = ok_v.to(dtype=torch.float64).sum()
                mean_disp = torch.where(
                    cnt > 0.5,
                    torch.where(ok_v, v0, torch.zeros_like(v0)).sum() / cnt.clamp_min(1.0),
                    torch.zeros((), device=mu_raw.device, dtype=torch.float64),
                )
                out_d["w3f_f5_member_dispersion"] = mean_disp.detach()

            dir_c = out_d.get("tabm_dir_consensus")
            if isinstance(dir_c, Tensor) and dir_c.ndim == 2 and int(dir_c.shape[0]) == n_a:
                out_d["w3f_f5_dir_consensus"] = dir_c[:, 0]
        return res

    setattr(model, fwd_attr, _f5_model_fwd)
    restore_cbs.append(lambda: setattr(model, fwd_attr, orig_model_fwd))

    model._w3f_attached_family = "F5"  # type: ignore[attr-defined]
    restore_cbs.append(lambda: delattr(model, "_w3f_attached_family"))

    return Wave3FFamilyHandle(
        family="F5",
        enabled=True,
        model=model,
        cfg=cfg,
        w3d_handle=w3d_handle,
        w3d_module=tabm_head,
        f5_eb_calibrator=eb_cal,
        f5_tabm_head=tabm_head,
        f5_modules=f5_mods,
        aux_state=aux_state,
        restore_callbacks=restore_cbs,
    )


def attach_wave3f_family_upgrade(
    model: nn.Module,
    family: str,
    *,
    cfg: F3Wave3FConfig | F4Wave3FConfig | F5Wave3FConfig | None = None,
    w3d_handle: Any = None,
    active_fm8_codes: Sequence[int] | None = None,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Wave3FFamilyHandle:
    """Attach ONE strictly standalone Wave 3F upgrade (`F3`, `F4`, or `F5`; `0-ULP` OFF).

    Matches `#1374` runner wiring contract:
      - `enabled=False` (or `cfg.enabled=False`): allocates `0` params, `0` buffers, `0` RNG draws,
        registers `0` submodules/wrappers, and returns a no-op `Wave3FFamilyHandle`.
      - Supports BOTH wrapping an already-attached `w3d_handle` AND standalone fresh attach
        (`w3d_handle=None`).
      - Preserves `cfg.active_fm8_codes` when `active_fm8_codes is None` and fails closed on
        explicit mismatch (`FM8_CODES_CONFIG_MISMATCH`).
      - Fails closed on double-attachment or cross-family mismatch (`#419`).
    """
    fam = validate_wave3f_f345_family(family)
    _require_bool(enabled, "enabled")
    _assert_target_family_matches(model, fam)

    if w3d_handle is not None:
        h_fam = getattr(w3d_handle, "family", None)
        if not isinstance(h_fam, str) or h_fam.strip().upper() != fam:
            raise ValueError(
                f"CROSS_FAMILY_HANDLE_MISMATCH (#419): expected w3d_handle.family=={fam!r}, "
                f"got {h_fam!r}"
            )

    if cfg is not None:
        expected_cls = {
            "F3": F3Wave3FConfig,
            "F4": F4Wave3FConfig,
            "F5": F5Wave3FConfig,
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
            eff_cfg = F3Wave3FConfig(
                enabled=enabled,
                family="F3",
                hidden_dim=inferred_d,
                active_fm8_codes=codes,
            )
        elif fam == "F4":
            eff_cfg = F4Wave3FConfig(
                enabled=enabled,
                family="F4",
                hidden_dim=inferred_d,
                active_fm8_codes=codes,
            )
        else:
            eff_cfg = F5Wave3FConfig(
                enabled=enabled,
                family="F5",
                hidden_dim=inferred_d,
                active_fm8_codes=codes,
            )

    eff_enabled = bool(enabled and eff_cfg.enabled)
    if not eff_enabled:
        return Wave3FFamilyHandle(
            family=fam,
            enabled=False,
            model=model,
            cfg=eff_cfg,
            w3d_handle=w3d_handle,
        )

    if getattr(model, "_w3f_attached_family", None) is not None:
        raise RuntimeError(
            f"DOUBLE_ATTACH_FORBIDDEN: Wave 3F upgrade ({model._w3f_attached_family}) is already "
            "attached; call handle.remove() before re-attaching."
        )

    dev, _ = _infer_model_device_and_hidden_dim(model, device=device, default_hidden_dim=128)
    if fam == "F3":
        if not isinstance(eff_cfg, F3Wave3FConfig):
            raise TypeError("Expected F3Wave3FConfig")
        return _attach_f3_upgrade(
            model, eff_cfg, w3d_handle=w3d_handle, active_fm8_codes=codes, device=dev
        )
    if fam == "F4":
        if not isinstance(eff_cfg, F4Wave3FConfig):
            raise TypeError("Expected F4Wave3FConfig")
        return _attach_f4_upgrade(
            model, eff_cfg, w3d_handle=w3d_handle, active_fm8_codes=codes, device=dev
        )
    if not isinstance(eff_cfg, F5Wave3FConfig):
        raise TypeError("Expected F5Wave3FConfig")
    return _attach_f5_upgrade(
        model, eff_cfg, w3d_handle=w3d_handle, active_fm8_codes=codes, device=dev
    )


__all__ = [
    "CANONICAL_FAMILIES",
    "FM8_DEFAULT_US_CODE",
    "FM8_LEGAL_CODES",
    "FM8_PADDING_CODE",
    "MODE_A_MAX_DAY",
    "MODE_A_MIN_DAY",
    "MODE_B_START_DAY",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "F3Wave3FConfig",
    "F4GramRankFloorConfig",
    "F4GramRankFloorRegularizer",
    "F4Wave3FConfig",
    "F5CausalEBAmplitudeCalibrator",
    "F5CausalEBConfig",
    "F5Wave3FConfig",
    "F5Wave3FRegularizedTabMHead",
    "Wave3FFamilyHandle",
    "attach_wave3f_family_upgrade",
    "build_f5_wave3f_param_groups",
    "compute_f3_vol_scaled_residual",
    "compute_f4_tool_uncertainty_u",
    "compute_f5_tabm_channel_a_loss",
    "diagnose_f3_z_loss_stability",
    "resolve_f4_single_owner_clock_inputs",
    "validate_wave3f_f345_family",
]
