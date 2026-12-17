#!/usr/bin/env python3
"""Standalone Wave 3F Native Predictive-Precision Upgrades for `F1` & `F2` (`#1371`).

Strictly standalone (`#419`: ZERO cross-family sharing between `F1` Titans-LMM and `F2`
Neuro-Brain / Holonic SSM SO(2)), strictly reversible `0-ULP` OFF (`3F-K12`), strictly
IEEE-754 FP32/FP64 (`#1934`, `0` TF32/BF16/FP16), `0` edits to frozen Wave 3D packs
(`wave3d_f1_arch_learning_pieces.py` `3d8d16aa...`, `wave3d_f2_arch_learning_pieces.py`
`5907173e...`), `0` hot host syncs, `O(N)` scaling to `N=15,000`, and strict FM-8
cross-market isolation (`0-ULP`).

Implements every verified `F1` and `F2` Wave 3F upgrade from `#1366` and `#1369`:
  - **Standalone `F1` (`Titans-LMM / Three-Memory SOTA`):**
    1. True zero-init residual scaling on `peri_ffn_1` & `peri_ffn_2` (`step-0 rel_diff == 0.0`,
       `norm_ratio == 1.0`, nonzero step-1 gradient, exact `0-ULP` restore on `.remove()`).
    2. Coherent representation space (`h_coh`, default `"h_new"`) shared across `epistemic_head`
       queries, `epistemic_head.update_matured`, and `delta_mem.step_matured` (`#1369 §2.3`).
    3. Origin-scale standardized matured memory residual `e_j = clip((Y_j - mu_j) / s_j, -c, c)`
       using origin-time volatility `s_j` (`#1369 §2.3`).
    4. Strictly ex-ante `eligible_at_origin` market centering (`3F-K06` `0-ULP` invariant to
       future target validity!) + harmonized vol-standardized Channel-A loss eliminating the
       `50/50` un-orthogonalized `d3_head` leak (configurable `d3_blend_weight` ablation +
       exact Pythagorean/convex-blend identity verification).
    5. Exact FP64 location-coherent 9-quantile re-anchoring to emitted `F1` mean (`3F-K11`
       `0-XOR` detached `mu_emitted`).

  - **Standalone `F2` (`Neuro-Brain / Holonic SSM SO(2) + Predictive Coding`):**
    1. Zero-init norm-preserving residual wrapper (`F2ResidualLateralInhibitionWrapper`) around
       frozen `F2LiquidityWeightedLateralInhibition` eliminating the `-45.4%` step-0 hidden-norm
       collapse (`0.5638 -> 1.0000`) and `1.83x` `student_t_pc` anchor mismatch (`#1366 RC-F2`).
    2. Reversible zero-init on `dendritic.gamma_soma`, `ecd.out_proj.weight`, and
       `student_t_pc.st_pc_out.weight` (reducing `F2Wave3DArchBundle` step-0 perturbation from
       `49.35%` / `0.5497x` norm to `< 3%` / `[0.98, 1.02]` norm, bit-exact `.remove()` restore).
    3. Stable injective positive UID-0 mapping (`uid >= 0 -> uid + 1`) for ECD state table with
       fail-closed ban on positional fallback & pre-capture collision checking (`#1369 §2.3`).
    4. Per-row Predictive Coding energy uncertainty features (`u^F2 = log(1 + E_0 / D)`,
       `d^F2 = (E_0 - E_K) / (E_0 + eps)`) preserved detached per row for epistemic abstention.
    5. Strictly causal (`<= t-1`, matured-only) `T_w = 64` per-`(FM8, UID)` `window_returns` ring
       buffer & `12`-dim FM-8-isolated `apical_context` builder feeding real causal inputs to
       `F2DualGramRMTSpilloverHypergraph` and `F2DendriticPreGateBlock`.
    6. Standalone `F2` vol-standardized FM-8-isolated market-demeaned Huber/MSE Channel-A objective
       + `3F-K06` origin-mask causality + exact FP64 `0-XOR` quantile re-anchoring.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn

CANONICAL_W3F_F12_FAMILIES: tuple[str, ...] = ("F1", "F2")
FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
MODE_A_MIN_DAY: int = -16071
MODE_A_DEV_MAX_DAY: int = 18627
RESERVE_MIN_DAY: int = 13149
RESERVE_MAX_DAY: int = 14609
MODE_B_MIN_DAY: int = 19723
QUANTILE_LEVELS_9: tuple[float, ...] = (
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
)
PIECEWISE_LINEAR_QUAD_WEIGHTS_9: tuple[float, ...] = (
    0.03125,
    0.04375,
    0.10000,
    0.20000,
    0.25000,
    0.20000,
    0.10000,
    0.04375,
    0.03125,
)
_INT64_MAX: int = (1 << 63) - 1
_ALLOWED_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


# ---------------------------------------------------------------------------
# Strict Validation Helpers (Zero Cross-Family, Strict FP32/FP64, Zero Syncs)
# ---------------------------------------------------------------------------


def validate_w3f_f12_family(family: str, *, expected: str | None = None) -> Literal["F1", "F2"]:
    """Fail closed on any family outside standalone `F1` / `F2` (`#419`)."""
    fam = str(family).strip().upper()
    if fam not in CANONICAL_W3F_F12_FAMILIES:
        raise ValueError(
            f"W3F_F12_CROSS_FAMILY_FORBIDDEN (#419): expected one of "
            f"{CANONICAL_W3F_F12_FAMILIES}, got {family!r}"
        )
    if expected is not None and fam != str(expected).strip().upper():
        raise ValueError(
            f"W3F_F12_FAMILY_MISMATCH (#419): expected strictly standalone {expected!r}, "
            f"got {family!r}"
        )
    return fam  # type: ignore[return-value]


def validate_active_fm8_codes(codes: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Validate canonical FM-8 partition codes (non-empty unique subset of canonical 9 codes)."""
    raw = tuple(int(c) for c in codes)
    if not raw:
        raise ValueError("active_fm8_codes must be non-empty")
    seen: set[int] = set()
    out: list[int] = []
    for c in raw:
        if c not in FM8_LEGAL_CODES:
            raise ValueError(
                f"INVALID_FM8_CODE: got {c}, allowed canonical codes are {FM8_LEGAL_CODES}"
            )
        if c not in seen:
            seen.add(c)
            out.append(c)
    return tuple(out)


def _assert_strict_fp32_or_fp64(t: Tensor | None, name: str) -> None:
    """Reject sub-FP32 dtypes (`float16`, `bfloat16`, `float8`) fail-closed (`#1934`)."""
    if t is None:
        return
    if not isinstance(t, Tensor):
        raise TypeError(f"STRICT_FP32_FP64_TYPE_ERROR ({name}): expected Tensor, got {type(t)}")
    dt_s = str(t.dtype).lower()
    if "float16" in dt_s or "bfloat16" in dt_s or "float8" in dt_s:
        raise TypeError(f"STRICT_FP32_FP64_VIOLATION ({name}): forbidden dtype {t.dtype}")
    if t.is_floating_point() and t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_FP64_VIOLATION ({name}): expected float32/float64, got {t.dtype}"
        )


def _validate_bool_mask_1d(mask: Tensor, n_a: int, device: torch.device, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        raise TypeError(f"{name}_TYPE_ERROR: expected Tensor, got {type(mask)}")
    if mask.dtype != torch.bool:
        raise TypeError(f"{name}_DTYPE_ERROR: expected torch.bool, got {mask.dtype}")
    if mask.ndim != 1 or int(mask.shape[0]) != int(n_a):
        raise ValueError(f"{name}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(mask.shape)}")
    return mask.to(device=device)


def _validate_1d_float(t: Tensor, n_a: int, device: torch.device, name: str) -> Tensor:
    _assert_strict_fp32_or_fp64(t, name)
    if not t.is_floating_point():
        raise TypeError(f"{name}_DTYPE_ERROR: expected floating-point tensor, got {t.dtype}")
    if t.ndim != 1 or int(t.shape[0]) != int(n_a):
        raise ValueError(f"{name}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
    return t.to(device=device)


def _validate_integer_1d(t: Tensor, n_a: int, device: torch.device, name: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise TypeError(f"{name}_TYPE_ERROR: expected Tensor, got {type(t)}")
    if t.dtype not in _ALLOWED_INT_DTYPES:
        raise TypeError(
            f"{name}_DTYPE_ERROR: expected signed int8..int64 or uint8 tensor, got {t.dtype}"
        )
    if t.ndim != 1 or int(t.shape[0]) != int(n_a):
        raise ValueError(f"{name}_SHAPE_MISMATCH: expected ({n_a},), got {tuple(t.shape)}")
    return t.to(device=device, dtype=torch.int64)


def _first_not_none(mapping: Mapping[str, Any], *keys: str) -> Any:
    """Return the first mapping value that is explicitly not `None` (no `None`-shadowing)."""
    for k in keys:
        val = mapping.get(k)
        if val is not None:
            return val
    return None


def _extract_strict_batch_fm8_and_mask(
    batch: Mapping[str, Any],
    n_a: int,
    device: torch.device,
) -> tuple[Tensor | None, Tensor | None]:
    """Strictly extract `(fm8_ids, eff_valid_mask)` without `None`-shadowing or silent casts.

    Intersects `valid_mask & active_mask & (fm8 != -1)` strictly in device tensor ops (`0` syncs).
    """
    raw_fm8 = _first_not_none(batch, "fm8_partition_ids", "fm8_partition_id")
    fm8_t: Tensor | None = None
    if raw_fm8 is not None:
        if not isinstance(raw_fm8, Tensor):
            raise TypeError(f"fm8_partition_ids_TYPE_ERROR: expected Tensor, got {type(raw_fm8)}")
        if raw_fm8.dtype not in _ALLOWED_INT_DTYPES:
            raise TypeError(
                f"fm8_partition_ids_DTYPE_ERROR: expected signed integer tensor, "
                f"got {raw_fm8.dtype}"
            )
        if raw_fm8.ndim != 1 or int(raw_fm8.shape[0]) < int(n_a):
            raise ValueError(
                f"fm8_partition_ids_SHAPE_MISMATCH: expected 1D len >= {n_a}, "
                f"got {tuple(raw_fm8.shape)}"
            )
        fm8_t = raw_fm8[:n_a].detach().to(device=device, dtype=torch.int64)

    eff_mask: Tensor | None = None
    for key_m in ("valid_mask", "active_mask"):
        raw_m = batch.get(key_m)
        if raw_m is not None:
            if not isinstance(raw_m, Tensor):
                raise TypeError(f"{key_m}_TYPE_ERROR: expected Tensor, got {type(raw_m)}")
            if raw_m.dtype != torch.bool:
                raise TypeError(f"{key_m}_DTYPE_ERROR: expected torch.bool, got {raw_m.dtype}")
            if raw_m.ndim != 1 or int(raw_m.shape[0]) < int(n_a):
                raise ValueError(
                    f"{key_m}_SHAPE_MISMATCH: expected 1D len >= {n_a}, got {tuple(raw_m.shape)}"
                )
            m_t = raw_m[:n_a].detach().to(device=device)
            eff_mask = m_t if eff_mask is None else (eff_mask & m_t)

    if fm8_t is not None:
        non_pad = fm8_t != -1
        eff_mask = non_pad if eff_mask is None else (eff_mask & non_pad)

    return fm8_t, eff_mask


def _validate_mode_a_and_causal_days(
    origin_day: int | None,
    mat_day: int | None,
    cur_day: int | None,
    *,
    enforce_mode_a_seal: bool,
    label: str,
) -> None:
    """Enforce Mode-A/Reserve day seals and strict `origin_day < mat_day < cur_day` causality."""
    parsed: dict[str, int] = {}
    for lbl, d_val in (
        ("origin_day", origin_day),
        ("mat_day", mat_day),
        ("cur_day", cur_day),
    ):
        if d_val is None:
            continue
        if isinstance(d_val, bool):
            raise TypeError(f"{label}_DAY_TYPE_ERROR ({lbl}): bool is forbidden")
        d_int = int(d_val)
        if enforce_mode_a_seal and (
            d_int < MODE_A_MIN_DAY
            or d_int > MODE_A_DEV_MAX_DAY
            or d_int >= MODE_B_MIN_DAY
            or (RESERVE_MIN_DAY <= d_int <= RESERVE_MAX_DAY)
        ):
            raise ValueError(
                f"{label}_MODE_A_SEAL_BREACH ({lbl}): day={d_int} violates Mode-A seal "
                f"[{MODE_A_MIN_DAY}..{MODE_A_DEV_MAX_DAY}] excluding Reserve "
                f"[{RESERVE_MIN_DAY}..{RESERVE_MAX_DAY}]"
            )
        parsed[lbl] = d_int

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


def _resolve_fm8_mask(
    fm8_partition_ids: Tensor | None,
    n_a: int,
    device: torch.device,
    active_fm8_codes: tuple[int, ...],
) -> tuple[Tensor | None, Tensor]:
    """Zero-sync FM-8 legal-partition mask (`0-ULP` isolation for unknown/negative codes)."""
    if fm8_partition_ids is None:
        return None, torch.ones((n_a,), device=device, dtype=torch.bool)
    pid = _validate_integer_1d(fm8_partition_ids, n_a, device, "fm8_partition_ids")
    legal = torch.zeros((n_a,), device=device, dtype=torch.bool)
    for code in active_fm8_codes:
        legal = legal | (pid == int(code))
    return pid, legal


def _piecewise_linear_quad_weights_fp64(device: torch.device) -> Tensor:
    """Exact symmetric 9-quantile Gasthaus piecewise-linear quadrature weights (`sum == 1.0`)."""
    return torch.tensor(PIECEWISE_LINEAR_QUAD_WEIGHTS_9, device=device, dtype=torch.float64)


def _reanchor_quantiles_core_fp64(
    quantiles_9: Tensor,
    mu_emitted: Tensor,
    *,
    quadrature_weights: Tensor | None = None,
    valid_mask: Tensor | None = None,
    label: str,
) -> Tensor:
    """Exact FP64 location-coherent 9-quantile re-anchoring (`3F-K11` `0-XOR` detached `mu`).

    Shifts monotonic sorted 9 quantiles rigidly by `(mu_emitted.detach() - sum_k w_k * q_k)` so
    the piecewise-linear distribution mean equals `mu_emitted` identically while preserving
    spread, monotonicity, `0-ULP` invalid-row passthrough, and `0-XOR` gradient isolation
    from Channel B back to Channel A!
    """
    _assert_strict_fp32_or_fp64(quantiles_9, f"{label}.quantiles_9")
    _assert_strict_fp32_or_fp64(mu_emitted, f"{label}.mu_emitted")
    if quantiles_9.ndim not in (2, 3) or int(quantiles_9.shape[-1]) != 9:
        raise ValueError(
            f"{label}_Q9_SHAPE_MISMATCH: expected [N, 9] or [N, H, 9], "
            f"got {tuple(quantiles_9.shape)}"
        )
    n_a = int(quantiles_9.shape[0])
    dev = quantiles_9.device
    if n_a == 0:
        return quantiles_9

    if quantiles_9.ndim == 2:
        mu_1d = _validate_1d_float(mu_emitted, n_a, dev, f"{label}.mu_emitted")
        mu_exp = mu_1d.detach().to(dtype=torch.float64).unsqueeze(-1)  # [N, 1]
    else:
        n_h = int(quantiles_9.shape[1])
        if mu_emitted.ndim == 1 and int(mu_emitted.shape[0]) == n_a:
            # Re-anchor horizon 0 only when 1D mu_emitted is supplied for [N, H, 9]!
            q_h0 = _reanchor_quantiles_core_fp64(
                quantiles_9[:, 0, :],
                mu_emitted,
                quadrature_weights=quadrature_weights,
                valid_mask=valid_mask,
                label=label,
            )
            if n_h == 1:
                return q_h0.unsqueeze(1)
            return torch.cat([q_h0.unsqueeze(1), quantiles_9[:, 1:, :]], dim=1)
        if mu_emitted.ndim != 2 or tuple(mu_emitted.shape) != (n_a, n_h):
            raise ValueError(
                f"{label}_MU_SHAPE_MISMATCH: expected ({n_a},) or ({n_a}, {n_h}), "
                f"got {tuple(mu_emitted.shape)}"
            )
        mu_exp = mu_emitted.detach().to(device=dev, dtype=torch.float64).unsqueeze(-1)  # [N, H, 1]

    if quadrature_weights is not None:
        _assert_strict_fp32_or_fp64(quadrature_weights, f"{label}.quadrature_weights")
        if quadrature_weights.ndim != 1 or int(quadrature_weights.shape[0]) != 9:
            raise ValueError(
                f"{label}_QUAD_WEIGHTS_SHAPE: expected (9,), got {tuple(quadrature_weights.shape)}"
            )
        w64 = quadrature_weights.detach().to(device=dev, dtype=torch.float64)
        w64 = w64 / w64.sum().clamp_min(1e-12)
    else:
        w64 = _piecewise_linear_quad_weights_fp64(dev)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        q64 = quantiles_9.to(dtype=torch.float64)
        q_fin = torch.isfinite(q64).all(dim=-1)
        mu_fin = torch.isfinite(mu_exp).squeeze(-1)
        ok = q_fin & mu_fin
        if valid_mask is not None:
            vm = _validate_bool_mask_1d(valid_mask, n_a, dev, f"{label}.valid_mask")
            ok = ok & (vm if q64.ndim == 2 else vm.unsqueeze(-1))
        q_safe = torch.where(ok.unsqueeze(-1), q64, torch.zeros_like(q64))
        q_sorted, _ = torch.sort(q_safe, dim=-1)
        q_mean = (q_sorted * w64).sum(dim=-1, keepdim=True)
        shift = torch.where(ok.unsqueeze(-1), mu_exp - q_mean, torch.zeros_like(q_mean))
        q_shifted = (q_sorted + shift).to(dtype=quantiles_9.dtype)
        return torch.where(ok.unsqueeze(-1), q_shifted, quantiles_9)


def _huber_or_mse_elem_fp64(
    err64: Tensor,
    *,
    loss_kind: Literal["huber", "mse"],
    huber_delta: float,
) -> Tensor:
    """Exact elementwise FP64 MSE or Huber loss on standardized residuals."""
    if loss_kind == "mse":
        return err64 * err64
    if loss_kind == "huber":
        d = float(huber_delta)
        abs_e = err64.abs()
        return torch.where(abs_e <= d, 0.5 * err64 * err64, d * (abs_e - 0.5 * d))
    raise ValueError(f"Unsupported loss_kind={loss_kind!r}; expected 'huber' or 'mse'")


# ===========================================================================
# PART 1 — STANDALONE `F1` (TITANS-LMM / THREE-MEMORY SOTA) WAVE 3F UPGRADES
# ===========================================================================


@dataclass(frozen=True)
class Wave3FF1UpgradeConfig:
    """Immutable standalone `F1` Wave 3F upgrade config (`0-ULP` OFF when `enabled=False`)."""

    family: Literal["F1"] = "F1"
    enabled: bool = True
    zero_init_peri_ffn: bool = True
    coherent_leverage_space: Literal["h_new", "h_origin"] = "h_new"
    d3_blend_weight: float = 0.0
    loss_kind: Literal["huber", "mse"] = "huber"
    huber_delta: float = 3.0
    residual_clamp_z: float = 5.0
    target_z_clip: float = 12.0
    sigma_floor: float = 1e-4
    enforce_mode_a_seal: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        validate_w3f_f12_family(self.family, expected="F1")
        if self.coherent_leverage_space not in ("h_new", "h_origin"):
            raise ValueError(
                f"coherent_leverage_space must be 'h_new' or 'h_origin', "
                f"got {self.coherent_leverage_space!r}"
            )
        if not (0.0 <= float(self.d3_blend_weight) <= 1.0):
            raise ValueError(f"d3_blend_weight must lie in [0, 1], got {self.d3_blend_weight}")
        if self.loss_kind not in ("huber", "mse"):
            raise ValueError(f"loss_kind must be 'huber' or 'mse', got {self.loss_kind!r}")
        if not (math.isfinite(float(self.huber_delta)) and float(self.huber_delta) > 0.0):
            raise ValueError(f"huber_delta must be finite > 0, got {self.huber_delta}")
        if not (math.isfinite(float(self.residual_clamp_z)) and float(self.residual_clamp_z) > 0.0):
            raise ValueError(f"residual_clamp_z must be finite > 0, got {self.residual_clamp_z}")
        if not (math.isfinite(float(self.target_z_clip)) and float(self.target_z_clip) > 0.0):
            raise ValueError(f"target_z_clip must be finite > 0, got {self.target_z_clip}")
        if not (math.isfinite(float(self.sigma_floor)) and float(self.sigma_floor) > 0.0):
            raise ValueError(f"sigma_floor must be finite > 0, got {self.sigma_floor}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


def compute_f1_origin_scaled_residual_fp64(
    matured_y: Tensor,
    origin_pred: Tensor,
    origin_sigma: Tensor | None,
    *,
    valid_mask: Tensor | None = None,
    clamp_z: float = 5.0,
    sigma_floor: float = 1e-4,
) -> Tensor:
    """Compute strictly origin-scale standardized memory residual `e_j = (Y_j - mu_j) / s_j`.

    Implements `#1369 §2.3 L814-820`: preserves origin-time scale `s_j` (never future maturity-day
    volatility!) in FP64 with fail-closed non-finite masking (`0` host syncs).
    """
    _assert_strict_fp32_or_fp64(matured_y, "F1.origin_resid.matured_y")
    _assert_strict_fp32_or_fp64(origin_pred, "F1.origin_resid.origin_pred")
    _assert_strict_fp32_or_fp64(origin_sigma, "F1.origin_resid.origin_sigma")
    if matured_y.ndim != 1:
        raise ValueError(f"F1_RESID_Y_SHAPE: expected 1D, got {tuple(matured_y.shape)}")
    n_a = int(matured_y.shape[0])
    dev = matured_y.device
    if origin_pred.ndim != 1 or int(origin_pred.shape[0]) != n_a:
        raise ValueError(f"F1_RESID_PRED_SHAPE: expected ({n_a},), got {tuple(origin_pred.shape)}")
    if n_a == 0:
        return torch.zeros((0,), device=dev, dtype=matured_y.dtype)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        y64 = matured_y.detach().to(dtype=torch.float64)
        mu64 = origin_pred.detach().to(device=dev, dtype=torch.float64)
        ok = torch.isfinite(y64) & torch.isfinite(mu64)
        if valid_mask is not None:
            ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F1.origin_resid.valid_mask")
        if origin_sigma is not None:
            s_t = _validate_1d_float(origin_sigma, n_a, dev, "F1.origin_resid.origin_sigma")
            s64 = s_t.detach().to(dtype=torch.float64)
            ok = ok & torch.isfinite(s64) & (s64 > 0.0)
            denom = torch.where(ok, s64.clamp_min(float(sigma_floor)), torch.ones_like(s64))
        else:
            denom = torch.ones((n_a,), device=dev, dtype=torch.float64)

        diff = torch.where(ok, y64 - mu64, torch.zeros_like(y64))
        e_z = (diff / denom).clamp(-float(clamp_z), float(clamp_z))
        return torch.where(ok, e_z, torch.zeros_like(e_z)).to(dtype=matured_y.dtype)


def predict_f1_wave3f_mu(
    w3d_f1_core: nn.Module,
    h_out: Tensor,
    mu_d3_z: Tensor | None = None,
    *,
    cfg: Wave3FF1UpgradeConfig,
    adv_usd: Tensor | None = None,
    origin_sigma: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    eligible_at_origin: Tensor | None = None,
) -> dict[str, Tensor]:
    """Emit strictly ex-ante `F1` prediction (`3F-K06` `0-ULP` invariant to future validity!).

    Uses ONLY `eligible_at_origin` inside `ortho_loss.predict(...)` so cross-sectional market
    centering can NEVER depend on future target availability `target_valid_future`!
    """
    validate_w3f_f12_family(cfg.family, expected="F1")
    _assert_strict_fp32_or_fp64(h_out, "F1.predict.h_out")
    _assert_strict_fp32_or_fp64(mu_d3_z, "F1.predict.mu_d3_z")
    _assert_strict_fp32_or_fp64(adv_usd, "F1.predict.adv_usd")
    _assert_strict_fp32_or_fp64(origin_sigma, "F1.predict.origin_sigma")
    if h_out.ndim != 2:
        raise ValueError(f"F1_PREDICT_H_SHAPE: expected 2D [N, D], got {tuple(h_out.shape)}")
    n_a = int(h_out.shape[0])
    dev = h_out.device

    if not cfg.enabled:
        _, legal_off = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        ok_off = torch.isfinite(h_out).all(dim=-1) & legal_off
        if eligible_at_origin is not None:
            ok_off = ok_off & _validate_bool_mask_1d(
                eligible_at_origin, n_a, dev, "F1.predict.eligible_at_origin"
            )
        if mu_d3_z is None:
            z0 = torch.zeros((n_a,), device=dev, dtype=h_out.dtype)
            return {
                "mu_emitted_z": z0,
                "mu_emitted_raw": z0,
                "mu_ortho_z": z0,
                "mu_bar_z": z0,
                "mu_tilde_z": z0,
                "eligible_at_origin": ok_off,
                "weights_fp64": ok_off.to(dtype=torch.float64),
            }
        mu_d3 = _validate_1d_float(mu_d3_z, n_a, dev, "F1.predict.mu_d3_z")
        return {
            "mu_emitted_z": mu_d3,
            "mu_emitted_raw": mu_d3,
            "mu_ortho_z": mu_d3,
            "mu_bar_z": torch.zeros_like(mu_d3),
            "mu_tilde_z": mu_d3,
            "eligible_at_origin": ok_off & torch.isfinite(mu_d3),
            "weights_fp64": (ok_off & torch.isfinite(mu_d3)).to(dtype=torch.float64),
        }

    ortho_loss = getattr(w3d_f1_core, "ortho_loss", None)
    if ortho_loss is None or not callable(getattr(ortho_loss, "predict", None)):
        raise ValueError("F1_W3F_MISSING_ORTHO_LOSS: expected F1Wave3DStandaloneCore.ortho_loss")

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        pid, legal_pid = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        ok_orig = torch.isfinite(h_out).all(dim=-1) & legal_pid
        if eligible_at_origin is not None:
            ok_orig = ok_orig & _validate_bool_mask_1d(
                eligible_at_origin, n_a, dev, "F1.predict.eligible_at_origin"
            )
        if origin_sigma is not None:
            sig_t = _validate_1d_float(origin_sigma, n_a, dev, "F1.predict.origin_sigma")
            sig_fin = torch.isfinite(sig_t) & (sig_t > 0.0)
            ok_orig = ok_orig & sig_fin
            sig_safe = torch.where(
                ok_orig,
                sig_t.clamp_min(float(cfg.sigma_floor)),
                torch.full_like(sig_t, float(cfg.sigma_floor)),
            )
        else:
            sig_safe = None

        # Strictly ex-ante centering on `ok_orig` ONLY (`3F-K06` proof!)
        pr_o = ortho_loss.predict(
            h_out,
            adv_usd=adv_usd,
            trailing_sigma=sig_safe,
            fm8_partition_ids=pid,
            valid_mask=ok_orig,
        )
        mu_ortho_z = pr_o["mu_raw"]
        mu_bar_z = pr_o["mu_bar"]
        mu_tilde_z = pr_o["mu_tilde"]

        w_d3 = float(cfg.d3_blend_weight)
        if w_d3 > 0.0 and mu_d3_z is not None:
            d3_1d = _validate_1d_float(mu_d3_z, n_a, dev, "F1.predict.mu_d3_z")
            d3_safe = torch.where(ok_orig & torch.isfinite(d3_1d), d3_1d, torch.zeros_like(d3_1d))
            mu_emit_z = (1.0 - w_d3) * mu_ortho_z + w_d3 * d3_safe
        else:
            mu_emit_z = mu_ortho_z

        mu_emit_z = torch.where(ok_orig, mu_emit_z, torch.zeros_like(mu_emit_z))
        if sig_safe is not None:
            mu_emit_raw = (
                mu_emit_z.to(dtype=torch.float64) * sig_safe.detach().to(dtype=torch.float64)
            ).to(dtype=h_out.dtype)
            mu_emit_raw = torch.where(ok_orig, mu_emit_raw, torch.zeros_like(mu_emit_raw))
        else:
            mu_emit_raw = mu_emit_z

        return {
            "mu_emitted_z": mu_emit_z,
            "mu_emitted_raw": mu_emit_raw,
            "mu_ortho_z": mu_ortho_z,
            "mu_bar_z": mu_bar_z,
            "mu_tilde_z": mu_tilde_z,
            "eligible_at_origin": ok_orig,
            "weights_fp64": pr_o["weights_fp64"],
        }


def compute_f1_wave3f_channel_a_loss(
    w3d_f1_core: nn.Module,
    h_out: Tensor,
    mu_d3_z: Tensor | None,
    y_raw: Tensor,
    *,
    origin_sigma: Tensor,
    cfg: Wave3FF1UpgradeConfig,
    adv_usd: Tensor | None = None,
    sample_weights: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    eligible_at_origin: Tensor | None = None,
    target_valid_future: Tensor | None = None,
) -> dict[str, Tensor]:
    """Compute harmonized, vol-standardized, `3F-K06`-safe Channel-A loss for standalone `F1`.

    Key mathematical guarantees:
      1. `mu_emitted_z` & `mu_emitted_raw` depend EXCLUSIVELY on `eligible_at_origin` — mutating
         `y_raw` or `target_valid_future` causes `0-ULP` change in emitted predictions (`3F-K06`).
      2. Default `d3_blend_weight == 0.0` routes 100% of trunk gradient through Pythagorean
         orthogonalized `mu_ortho_z` (eliminating `run_wave3d:4221-4230`'s `50/50` un-orthogonalized
         gradient leak).
      3. When `d3_blend_weight > 0`, optimizes the EXACT emitted convex combination `mu_emitted_z`
         under harmonized weights and reports the exact convex-blend identity residual
         `|(1-w)(a-y)^2 + w(b-y)^2 - ((1-w)a + w b - y)^2 - w(1-w)(a-b)^2|` (`< 1e-12` in FP64!).
      4. `y_z = clip(y_raw / origin_sigma, -target_z_clip, target_z_clip)` equalizes cross-asset
         and cross-regime variance (`~1.0` instead of `2.565`).
    """
    validate_w3f_f12_family(cfg.family, expected="F1")
    _assert_strict_fp32_or_fp64(y_raw, "F1.loss_a.y_raw")
    _assert_strict_fp32_or_fp64(origin_sigma, "F1.loss_a.origin_sigma")
    _assert_strict_fp32_or_fp64(sample_weights, "F1.loss_a.sample_weights")
    n_a = int(h_out.shape[0])
    dev = h_out.device
    y_1d = _validate_1d_float(y_raw, n_a, dev, "F1.loss_a.y_raw")
    sig_1d = _validate_1d_float(origin_sigma, n_a, dev, "F1.loss_a.origin_sigma")

    if n_a == 0:
        z_s = torch.zeros((), device=dev, dtype=h_out.dtype)
        z_v = torch.zeros((0,), device=dev, dtype=h_out.dtype)
        return {
            "loss_total": z_s,
            "loss_mkt": z_s,
            "loss_cs": z_s,
            "blend_identity_residual": z_s,
            "mu_emitted_z": z_v,
            "mu_emitted_raw": z_v,
            "mu_ortho_z": z_v,
            "mu_bar_z": z_v,
            "mu_tilde_z": z_v,
        }

    pred = predict_f1_wave3f_mu(
        w3d_f1_core,
        h_out,
        mu_d3_z,
        cfg=cfg,
        adv_usd=adv_usd,
        origin_sigma=sig_1d,
        fm8_partition_ids=fm8_partition_ids,
        eligible_at_origin=eligible_at_origin,
    )

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        ok_orig = pred["eligible_at_origin"]
        ok_loss = ok_orig & torch.isfinite(y_1d)
        if target_valid_future is not None:
            ok_loss = ok_loss & _validate_bool_mask_1d(
                target_valid_future, n_a, dev, "F1.loss_a.target_valid_future"
            )

        sig64 = torch.where(
            ok_orig,
            sig_1d.detach().to(dtype=torch.float64).clamp_min(float(cfg.sigma_floor)),
            torch.ones((n_a,), device=dev, dtype=torch.float64),
        )
        y64 = torch.where(ok_loss, y_1d.detach().to(dtype=torch.float64), torch.zeros_like(sig64))
        y_z64 = (y64 / sig64).clamp(-float(cfg.target_z_clip), float(cfg.target_z_clip))

        # Harmonized non-negative weights: align with `ortho_loss.predict`'s origin weights when
        # `sample_weights is None` so `sum(w_norm * mu_tilde) == 0` identically on full support!
        if sample_weights is not None:
            sw_1d = _validate_1d_float(sample_weights, n_a, dev, "F1.loss_a.sample_weights")
            sw64 = sw_1d.detach().to(dtype=torch.float64)
            ok_loss = ok_loss & torch.isfinite(sw64) & (sw64 >= 0.0)
            w_raw = torch.where(ok_loss, sw64, torch.zeros_like(sw64))
        else:
            w_pred = pred.get("weights_fp64")
            if isinstance(w_pred, Tensor) and int(w_pred.shape[0]) == n_a:
                wp64 = w_pred.detach().to(device=dev, dtype=torch.float64)
                use_wp = ok_loss & torch.isfinite(wp64) & (wp64 > 0.0)
                w_raw = torch.where(use_wp, wp64, torch.zeros_like(wp64))
            else:
                w_raw = ok_loss.to(dtype=torch.float64)
        w_sum = w_raw.sum().clamp_min(1e-12)
        w_norm = w_raw / w_sum

        mu_emit64 = pred["mu_emitted_z"].to(dtype=torch.float64)
        mu_bar64 = pred["mu_bar_z"].to(dtype=torch.float64)
        mu_tilde64 = pred["mu_tilde_z"].to(dtype=torch.float64)

        pid, _ = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        # Per-FM8 partition target decomposition for Pythagorean diagnostics (strictly on ok_loss)
        y_bar64 = torch.zeros_like(y_z64)
        codes_iter: tuple[int | None, ...] = cfg.active_fm8_codes if pid is not None else (None,)
        for code in codes_iter:
            mc = ok_loss if (pid is None or code is None) else (ok_loss & (pid == int(code)))
            wc = torch.where(mc, w_raw, torch.zeros_like(w_raw))
            wc_sum = wc.sum().clamp_min(1e-12)
            yb_c = (wc * y_z64).sum() / wc_sum
            y_bar64 = torch.where(mc, yb_c, y_bar64)
        y_tilde64 = torch.where(ok_loss, y_z64 - y_bar64, torch.zeros_like(y_z64))

        err_total = torch.where(ok_loss, mu_emit64 - y_z64, torch.zeros_like(y_z64))
        err_mkt = torch.where(ok_loss, mu_bar64 - y_bar64, torch.zeros_like(y_z64))
        err_cs = torch.where(ok_loss, mu_tilde64 - y_tilde64, torch.zeros_like(y_z64))

        # Strictly proper loss evaluated directly on the exact emitted prediction `mu_emitted_z`
        # (`#1369 §2.3 L803`: guarantees alignment between trained objective and emitted mean under
        # both complete & incomplete `target_valid_future` masks; `mu_bar` is already detached from
        # `h_out` inside `ortho_loss.predict` so market shocks cannot leak into trunk `h_out`!)
        loss_total64 = (
            w_norm
            * _huber_or_mse_elem_fp64(
                err_total, loss_kind=cfg.loss_kind, huber_delta=cfg.huber_delta
            )
        ).sum()
        loss_mkt64 = (
            w_norm
            * _huber_or_mse_elem_fp64(err_mkt, loss_kind=cfg.loss_kind, huber_delta=cfg.huber_delta)
        ).sum()
        loss_cs64 = (
            w_norm
            * _huber_or_mse_elem_fp64(err_cs, loss_kind=cfg.loss_kind, huber_delta=cfg.huber_delta)
        ).sum()

        # Exact harmonized convex-blend identity diagnostic (`#1369 L804-812`)
        w_d3 = float(cfg.d3_blend_weight)
        if w_d3 > 0.0 and mu_d3_z is not None:
            a64 = pred["mu_ortho_z"].detach().to(dtype=torch.float64)
            b64 = (
                _validate_1d_float(mu_d3_z, n_a, dev, "F1.loss_a.mu_d3_z")
                .detach()
                .to(dtype=torch.float64)
            )
            b64 = torch.where(ok_loss & torch.isfinite(b64), b64, torch.zeros_like(b64))
            m64 = (1.0 - w_d3) * a64 + w_d3 * b64
            lhs = (w_norm * ((1.0 - w_d3) * (a64 - y_z64) ** 2 + w_d3 * (b64 - y_z64) ** 2)).sum()
            rhs = (w_norm * ((m64 - y_z64) ** 2 + w_d3 * (1.0 - w_d3) * (a64 - b64) ** 2)).sum()
            blend_res = (lhs - rhs).abs().detach()
        else:
            blend_res = torch.zeros((), device=dev, dtype=torch.float64)

        has_any = ok_loss.any()
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        loss_total64 = torch.where(has_any, loss_total64, zero64)
        loss_mkt64 = torch.where(has_any, loss_mkt64, zero64)
        loss_cs64 = torch.where(has_any, loss_cs64, zero64)

        return {
            "loss_total": loss_total64.to(dtype=h_out.dtype),
            "loss_mkt": loss_mkt64.detach().to(dtype=h_out.dtype),
            "loss_cs": loss_cs64.detach().to(dtype=h_out.dtype),
            "blend_identity_residual": blend_res.to(dtype=h_out.dtype),
            "mu_emitted_z": pred["mu_emitted_z"],
            "mu_emitted_raw": pred["mu_emitted_raw"],
            "mu_ortho_z": pred["mu_ortho_z"],
            "mu_bar_z": pred["mu_bar_z"],
            "mu_tilde_z": pred["mu_tilde_z"],
        }


def reanchor_f1_quantiles_fp64(
    quantiles_9: Tensor,
    mu_emitted: Tensor,
    *,
    quadrature_weights: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Re-anchor standalone `F1` 9-quantiles onto emitted `F1` mean (`0-XOR` detached `mu`)."""
    return _reanchor_quantiles_core_fp64(
        quantiles_9,
        mu_emitted,
        quadrature_weights=quadrature_weights,
        valid_mask=valid_mask,
        label="F1.reanchor",
    )


# ===========================================================================
# PART 2 — STANDALONE `F2` (HOLONIC SSM SO(2) + PC) WAVE 3F UPGRADES
# ===========================================================================


@dataclass(frozen=True)
class Wave3FF2UpgradeConfig:
    """Immutable standalone `F2` Wave 3F upgrade config (`0-ULP` OFF when `enabled=False`)."""

    family: Literal["F2"] = "F2"
    enabled: bool = True
    residual_li: bool = True
    zero_init_dendritic: bool = True
    zero_init_ecd_out: bool = True
    zero_init_pc_out: bool = True
    zero_init_rmt_scale: bool = False
    safe_uid0_map: bool = True
    forbid_positional_fallback: bool = True
    window_len: int = 64
    min_window_history: int = 8
    window_table_cap: int = 16384
    context_dim: int = 12
    loss_kind: Literal["huber", "mse"] = "huber"
    huber_delta: float = 3.0
    demean_emitted_pred: bool = False
    target_z_clip: float = 12.0
    sigma_floor: float = 1e-4
    pc_energy_eps: float = 1e-6
    enforce_mode_a_seal: bool = True
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES

    def __post_init__(self) -> None:
        validate_w3f_f12_family(self.family, expected="F2")
        if int(self.window_len) < 4:
            raise ValueError(f"window_len must be >= 4, got {self.window_len}")
        if not (1 <= int(self.min_window_history) <= int(self.window_len)):
            raise ValueError(
                f"min_window_history must be in [1, {self.window_len}], "
                f"got {self.min_window_history}"
            )
        if int(self.window_table_cap) < 2:
            raise ValueError(f"window_table_cap must be >= 2, got {self.window_table_cap}")
        if int(self.context_dim) != 12:
            raise ValueError(
                f"context_dim must be 12 for F2Wave3DArchBundle, got {self.context_dim}"
            )
        if self.loss_kind not in ("huber", "mse"):
            raise ValueError(f"loss_kind must be 'huber' or 'mse', got {self.loss_kind!r}")
        if not (math.isfinite(float(self.huber_delta)) and float(self.huber_delta) > 0.0):
            raise ValueError(f"huber_delta must be finite > 0, got {self.huber_delta}")
        if not (math.isfinite(float(self.target_z_clip)) and float(self.target_z_clip) > 0.0):
            raise ValueError(f"target_z_clip must be finite > 0, got {self.target_z_clip}")
        if not (math.isfinite(float(self.sigma_floor)) and float(self.sigma_floor) > 0.0):
            raise ValueError(f"sigma_floor must be finite > 0, got {self.sigma_floor}")
        if not (math.isfinite(float(self.pc_energy_eps)) and float(self.pc_energy_eps) > 0.0):
            raise ValueError(f"pc_energy_eps must be finite > 0, got {self.pc_energy_eps}")
        object.__setattr__(
            self, "active_fm8_codes", validate_active_fm8_codes(self.active_fm8_codes)
        )


class F2ResidualLateralInhibitionWrapper(nn.Module):
    """Zero-init norm-preserving residual wrapper for `F2LiquidityWeightedLateralInhibition`.

    Cures `#1366 RC-F2`: frozen `F2LiquidityWeightedLateralInhibition` (`wave3d_f2:1762-1856`)
    lacks a residual skip and divides `RMSNorm(x)` by `ln(2)+1 = 1.693`, slashing hidden norm by
    `-45.4%` (`norm_ratio = 0.5638`) at step 0 and creating a `1.83x` anchor mismatch into
    `student_t_pc`.

    Computes in strict FP64 (`autocast=False`, `0` host syncs):
      `h_out = x + tanh(alpha_li) * rms(x) * (y_inh / rms(y_inh) - x / rms(x))`
    with `alpha_li|_{t=0} = 0` (tagged no-decay for `f2_poles_spheres_norms_biases_no_decay`).
      - Step 0: `h_out == x` bit-exact (`rel_diff == 0.0000`, `norm_ratio == 1.0000`)!
      - Step 1: `dL/d(alpha_li)` is strictly nonzero because `y_inh / rms(y_inh) != x / rms(x)`.
      - `enabled=False`: allocates `0` params/buffers and calls `inner_li` untouched (`0-ULP`).
    """

    def __init__(
        self,
        inner_li: nn.Module,
        *,
        hidden_dim: int,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enabled: bool = True,
    ) -> None:
        super().__init__()
        self.inner_li = inner_li
        self.hidden_dim = int(hidden_dim)
        self.active_fm8_codes = validate_active_fm8_codes(active_fm8_codes)
        self.enabled = bool(enabled)
        if self.enabled:
            p_alpha = nn.Parameter(torch.zeros((self.hidden_dim,), dtype=torch.float32))
            # Explicit no-decay tag matching `F2` pole/scale optimizer policy (`wd == 0.0`)
            p_alpha._w3f_f2_no_decay = True  # type: ignore[attr-defined]
            self.alpha_li: nn.Parameter | None = p_alpha
        else:
            self.alpha_li = None

    def forward(
        self,
        x: Tensor,
        *,
        adv_usd: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        _assert_strict_fp32_or_fp64(x, "F2ResidualLI.x")
        _assert_strict_fp32_or_fp64(adv_usd, "F2ResidualLI.adv_usd")
        y_inh = self.inner_li(
            x,
            adv_usd=adv_usd,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_mask,
        )
        if not self.enabled or self.alpha_li is None:
            return y_inh
        if x.ndim != 2 or int(x.shape[1]) != self.hidden_dim:
            raise ValueError(
                f"F2_RESID_LI_SHAPE_MISMATCH: expected [N, {self.hidden_dim}], got {tuple(x.shape)}"
            )
        n_a = int(x.shape[0])
        if n_a == 0:
            return x
        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x_fin = torch.isfinite(x).all(dim=-1)
            _, legal_pid = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, self.active_fm8_codes)
            ok = x_fin & legal_pid & torch.isfinite(y_inh).all(dim=-1)
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2ResidualLI.valid_mask")
            x_pass = torch.where((x_fin & legal_pid).unsqueeze(-1), x, torch.zeros_like(x))
            xs64 = torch.where(ok.unsqueeze(-1), x.to(dtype=torch.float64), 0.0)
            y64 = torch.where(ok.unsqueeze(-1), y_inh.to(dtype=torch.float64), 0.0)
            rms_x = torch.sqrt(xs64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            rms_y = torch.sqrt(y64.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            delta = rms_x * (y64 / rms_y - xs64 / rms_x)
            gate = torch.tanh(self.alpha_li.to(device=dev, dtype=torch.float64)).unsqueeze(0)
            h_out = (xs64 + gate * delta).to(dtype=x.dtype)
            return torch.where(ok.unsqueeze(-1), h_out, x_pass)


def map_f2_ecd_asset_ids_safe(
    asset_ids: Tensor | None,
    *,
    n_a: int,
    device: torch.device,
    valid_mask: Tensor | None = None,
    forbid_positional_fallback: bool = True,
    enabled: bool = True,
) -> Tensor | None:
    """Stable injective positive UID-0 mapping for `F2ExactSO2DuhamelECD` (`#1369 §2.3 L845`).

    Frozen `F2ExactSO2DuhamelECD` reserves slot `0` as dummy sink (`valid_aid = aids > 0`), which
    silently drops historical UID `0`, and falls back to positional `1..N` when `asset_ids=None`
    (corrupting memory when universe composition changes!).
      - When `enabled=False`: returns `asset_ids` bit-exact (`0-ULP`).
      - When `enabled=True`:
        1. Raises `ValueError("F2_W3F_ECD_POSITIONAL_FALLBACK_FORBIDDEN")` if `asset_ids is None`
           and `forbid_positional_fallback=True`.
        2. Maps every active `uid >= 0` injectively to `uid + 1 >= 1` (`0 -> 1, 1 -> 2, ...`),
           maps invalid / negative UIDs safely to dummy sink `0`, and guards against `int64` max
           overflow cleanly with zero host syncs in hot forward!
    """
    if not enabled:
        return asset_ids
    if asset_ids is None:
        if forbid_positional_fallback:
            raise ValueError(
                "F2_W3F_ECD_POSITIONAL_FALLBACK_FORBIDDEN: explicit asset_ids Tensor is required "
                "when ECD state table is active (positional 1..N fallback corrupts memory across "
                "changing universe compositions)."
            )
        return None
    aids = _validate_integer_1d(asset_ids, n_a, device, "F2.ecd.asset_ids")
    if n_a == 0:
        return aids
    ok = (aids >= 0) & (aids < _INT64_MAX)
    if valid_mask is not None:
        ok = ok & _validate_bool_mask_1d(valid_mask, n_a, device, "F2.ecd.valid_mask")
    safe_in = torch.where(ok, aids, torch.zeros_like(aids))
    return torch.where(ok, safe_in + 1, torch.zeros_like(aids))


def validate_f2_ecd_mapped_slots_strict(
    asset_ids: Tensor,
    *,
    table_cap: int,
    fm8_partition_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
) -> Tensor:
    """Pre-capture fail-closed UID-0 + collision validator for `F2` ECD state table.

    Call outside `CUDAGraph` capture to reject negative/overflow active UIDs AND any same-session
    `(fm8_partition_id, slot)` collision modulo `table_cap - 1`. Returns the mapped `int64` UIDs.
    """
    codes = validate_active_fm8_codes(active_fm8_codes)
    if int(table_cap) < 2:
        raise ValueError(f"table_cap must be >= 2, got {table_cap}")
    dev = asset_ids.device
    n_a = int(asset_ids.shape[0]) if asset_ids.ndim == 1 else -1
    if n_a < 0:
        raise ValueError(f"F2_W3F_ECD_UID_SHAPE: expected 1D, got {tuple(asset_ids.shape)}")
    aids = _validate_integer_1d(asset_ids, n_a, dev, "F2.ecd.asset_ids")
    if n_a == 0:
        return aids
    ok = torch.ones((n_a,), device=dev, dtype=torch.bool)
    if valid_mask is not None:
        ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2.ecd.valid_mask")
    pid, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, codes)
    ok = ok & legal
    bad_neg = ok & ((aids < 0) | (aids >= _INT64_MAX))
    if bool(bad_neg.any().item()):
        raise ValueError(
            "F2_W3F_ECD_INVALID_ACTIVE_UID: active rows contain negative or int64-max UIDs"
        )
    mapped = map_f2_ecd_asset_ids_safe(
        aids,
        n_a=n_a,
        device=dev,
        valid_mask=ok,
        forbid_positional_fallback=True,
        enabled=True,
    )
    if mapped is None:
        raise RuntimeError("map_f2_ecd_asset_ids_safe returned None unexpectedly")
    usable_cap = int(table_cap) - 1
    part_idx = torch.zeros((n_a,), device=dev, dtype=torch.int64)
    if pid is not None:
        for p_i, code in enumerate(codes):
            part_idx = torch.where(pid == int(code), torch.full_like(part_idx, int(p_i)), part_idx)
    local_slot = torch.where(ok, 1 + (mapped - 1).remainder(usable_cap), torch.zeros_like(mapped))
    flat_slot = part_idx * int(table_cap) + local_slot
    active_slots = flat_slot[ok]
    if int(active_slots.numel()) > 1:
        sorted_s, _ = torch.sort(active_slots)
        if bool((sorted_s[1:] == sorted_s[:-1]).any().item()):
            raise ValueError(
                "F2_W3F_ECD_SLOT_COLLISION: multiple active assets in one session map to the "
                "same (fm8_partition_id, ECD slot); increase table_cap or deduplicate UIDs."
            )
    return mapped


def compute_f2_pc_energy_uncertainty_fp64(
    energy_init: Tensor,
    energy_final: Tensor,
    *,
    hidden_dim: int,
    valid_mask: Tensor | None = None,
    eps: float = 1e-6,
) -> dict[str, Tensor]:
    """Compute per-row detached Predictive Coding uncertainty features (`#1369 §2.3 L834-844`).

    Equations:
      `u_i^F2 = log(1 + max(E_{0,i}, 0) / D)`
      `d_i^F2 = (max(E_{0,i}, 0) - max(E_{K,i}, 0)) / (max(E_{0,i}, 0) + eps)`
    Strictly detached (`0-XOR` from Channel A), computed in FP64, zero host syncs.
    """
    _assert_strict_fp32_or_fp64(energy_init, "F2.pc_energy.energy_init")
    _assert_strict_fp32_or_fp64(energy_final, "F2.pc_energy.energy_final")
    if int(hidden_dim) < 1:
        raise ValueError(f"hidden_dim must be >= 1, got {hidden_dim}")
    if energy_init.ndim != 1 or energy_final.shape != energy_init.shape:
        raise ValueError(
            f"F2_PC_ENERGY_SHAPE: expected matching 1D tensors, got "
            f"{tuple(energy_init.shape)} vs {tuple(energy_final.shape)}"
        )
    n_a = int(energy_init.shape[0])
    dev = energy_init.device
    if n_a == 0:
        z = torch.zeros((0,), device=dev, dtype=torch.float32)
        return {
            "u_energy": z,
            "d_energy_drop": z,
            "energy_init": z,
            "energy_final": z,
        }
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        e0 = energy_init.detach().to(device=dev, dtype=torch.float64)
        ek = energy_final.detach().to(device=dev, dtype=torch.float64)
        ok = torch.isfinite(e0) & torch.isfinite(ek)
        if valid_mask is not None:
            ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2.pc_energy.valid_mask")
        e0_pos = torch.where(ok, e0.clamp_min(0.0), torch.zeros_like(e0))
        ek_pos = torch.where(ok, ek.clamp_min(0.0), torch.zeros_like(ek))
        u_f2 = torch.where(ok, torch.log1p(e0_pos / float(hidden_dim)), torch.zeros_like(e0))
        d_f2 = torch.where(ok, (e0_pos - ek_pos) / (e0_pos + float(eps)), torch.zeros_like(e0))
        return {
            "u_energy": u_f2.to(dtype=torch.float32).detach(),
            "d_energy_drop": d_f2.to(dtype=torch.float32).detach(),
            "energy_init": e0_pos.to(dtype=torch.float32).detach(),
            "energy_final": ek_pos.to(dtype=torch.float32).detach(),
        }


def _detect_duplicate_active_slots_zero_sync(flat_slot: Tensor, active_mask: Tensor) -> Tensor:
    """Zero-sync, zero-atomic `O(N log N)` duplicate-slot detector for active rows."""
    n_a = int(flat_slot.shape[0])
    dev = flat_slot.device
    if n_a <= 1:
        return torch.zeros((n_a,), device=dev, dtype=torch.bool)
    sentinel = torch.full_like(flat_slot, -1)
    key = torch.where(active_mask, flat_slot, sentinel)
    order = torch.argsort(key, stable=True)
    sorted_k = key.index_select(0, order)
    sorted_act = active_mask.index_select(0, order)
    same_prev = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    same_next = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    same_prev[1:] = sorted_act[1:] & sorted_act[:-1] & (sorted_k[1:] == sorted_k[:-1])
    same_next[:-1] = sorted_act[:-1] & sorted_act[1:] & (sorted_k[:-1] == sorted_k[1:])
    dup_sorted = same_prev | same_next
    out = torch.zeros((n_a,), device=dev, dtype=torch.bool)
    out.scatter_(0, order, dup_sorted)
    return out


class F2CausalWindowAndContextState:
    """Zero-sync strictly causal (`<= t-1` matured) `T_w=64` ring buffer & `12`-dim context builder.

    Solves `#1366 W3F-F2-3` with ZERO host syncs (`0` `.item()` / `.cpu()` / `.tolist()` in hot
    forward or `update_matured`), `CUDAGraph`-capturable, tag-matched `(fm8_code, mapped_uid)`
    device storage, and `0-ULP` FM-8 cross-market isolation:
      - Maintains per-`(FM8, mapped_uid)` trailing `window_len` matured returns updated ONLY in
        `update_matured(...)` (enforcing `origin_day < mat_day <= cur_day` and Mode-A `<= 18627`!),
        emitting `[N, window_len]` FP32 `window_returns` for `F2DualGramRMTSpilloverHypergraph`
        once at least `min_window_history` matured sessions have been observed.
      - Constructs a deterministic, strictly causal `12`-dim FM-8-isolated `apical_context [N, 12]`
        from origin-time session observables (`dds_sigma`/`realized_vol`, `adv_usd`, `prices`, and
        within-partition dispersion/ranks) whenever `batch.get("context")` is absent or all-zero
        (using zero-sync `torch.where` — never `.item()`!).
    """

    def __init__(
        self,
        *,
        window_len: int = 64,
        min_window_history: int = 8,
        table_cap: int = 16384,
        context_dim: int = 12,
        active_fm8_codes: tuple[int, ...] = FM8_LEGAL_CODES,
        enforce_mode_a_seal: bool = True,
        device: torch.device | str | None = None,
    ) -> None:
        self.window_len = int(window_len)
        self.min_window_history = int(min_window_history)
        self.table_cap = max(2, int(table_cap))
        self.context_dim = int(context_dim)
        self.active_fm8_codes = validate_active_fm8_codes(active_fm8_codes)
        self.enforce_mode_a_seal = bool(enforce_mode_a_seal)
        self._n_parts = len(self.active_fm8_codes)
        self._device: torch.device | None = torch.device(device) if device is not None else None
        self._buf: Tensor | None = None  # [n_parts * table_cap, window_len] float32
        self._part_tag: Tensor | None = None  # [n_parts * table_cap] int64
        self._uid_tag: Tensor | None = None  # [n_parts * table_cap] int64
        self._n_matured_updates: int = 0
        self._last_day: int | None = None

    def _ensure_tables(self, dev: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        total_slots = self._n_parts * self.table_cap
        if self._buf is None or self._part_tag is None or self._uid_tag is None:
            self._device = dev
            self._buf = torch.zeros((total_slots, self.window_len), device=dev, dtype=torch.float32)
            self._part_tag = torch.full((total_slots,), -1, device=dev, dtype=torch.int64)
            self._uid_tag = torch.zeros((total_slots,), device=dev, dtype=torch.int64)
        elif self._buf.device != dev:
            self._device = dev
            self._buf = self._buf.to(device=dev)
            self._part_tag = self._part_tag.to(device=dev)
            self._uid_tag = self._uid_tag.to(device=dev)
        return self._buf, self._part_tag, self._uid_tag

    def reset(self) -> None:
        if self._buf is not None:
            self._buf.zero_()
        if self._part_tag is not None:
            self._part_tag.fill_(-1)
        if self._uid_tag is not None:
            self._uid_tag.zero_()
        self._n_matured_updates = 0
        self._last_day = None

    @property
    def n_matured_updates(self) -> int:
        return self._n_matured_updates

    def _resolve_slots(
        self,
        mapped_asset_ids: Tensor,
        fm8_partition_ids: Tensor | None,
        valid_mask: Tensor | None,
        n_a: int,
        dev: torch.device,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        aids = _validate_integer_1d(mapped_asset_ids, n_a, dev, "F2CausalWindow.mapped_asset_ids")
        pid, legal = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, self.active_fm8_codes)
        ok = (aids > 0) & legal
        if valid_mask is not None:
            ok = ok & _validate_bool_mask_1d(valid_mask, n_a, dev, "F2CausalWindow.valid_mask")
        part_idx = torch.zeros((n_a,), device=dev, dtype=torch.int64)
        part_tag = torch.full((n_a,), int(self.active_fm8_codes[0]), device=dev, dtype=torch.int64)
        if pid is not None:
            part_tag = torch.where(legal, pid, torch.full_like(pid, -1))
            for p_i, code in enumerate(self.active_fm8_codes):
                part_idx = torch.where(
                    pid == int(code), torch.full_like(part_idx, int(p_i)), part_idx
                )
        usable_cap = self.table_cap - 1
        local_slot = torch.where(ok, 1 + (aids - 1).remainder(usable_cap), torch.zeros_like(aids))
        flat_slot = part_idx * self.table_cap + local_slot
        dup = _detect_duplicate_active_slots_zero_sync(flat_slot, ok)
        eff_ok = ok & (~dup)
        eff_slot = torch.where(eff_ok, flat_slot, part_idx * self.table_cap)
        return eff_slot, eff_ok, part_tag, aids

    def update_matured(
        self,
        *,
        matured_returns: Tensor,
        mapped_asset_ids: Tensor,
        fm8_partition_ids: Tensor | None,
        valid_mask: Tensor | None = None,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
        dt_days: float = 1.0,
    ) -> None:
        """Ingest strictly matured returns into tag-matched device ring buffer (`0` hot syncs!)."""
        _assert_strict_fp32_or_fp64(matured_returns, "F2CausalWindow.matured_returns")
        _validate_mode_a_and_causal_days(
            origin_day,
            mat_day,
            cur_day,
            enforce_mode_a_seal=self.enforce_mode_a_seal,
            label="F2_W3F",
        )
        if float(dt_days) > 30.0 or (
            cur_day is not None
            and self._last_day is not None
            and (int(cur_day) < self._last_day or (int(cur_day) - self._last_day) > 30)
        ):
            self.reset()
        if cur_day is not None:
            self._last_day = int(cur_day)

        n_a = int(matured_returns.shape[0])
        if n_a == 0:
            return
        dev = matured_returns.device
        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, enabled=False):
            buf, p_tbl, u_tbl = self._ensure_tables(dev)
            r_1d = _validate_1d_float(matured_returns, n_a, dev, "F2CausalWindow.matured_returns")
            r_fin = torch.isfinite(r_1d)
            eff_slot, eff_ok, part_tag, aids = self._resolve_slots(
                mapped_asset_ids, fm8_partition_ids, valid_mask, n_a, dev
            )
            eff_ok = eff_ok & r_fin
            r_safe = torch.where(eff_ok, r_1d.to(dtype=torch.float32).clamp(-0.5, 0.5), 0.0)

            old_rows = buf.index_select(0, eff_slot)
            old_p = p_tbl.index_select(0, eff_slot)
            old_u = u_tbl.index_select(0, eff_slot)
            same_asset = eff_ok & (old_p == part_tag) & (old_u == aids)
            base_rows = torch.where(same_asset.unsqueeze(-1), old_rows, torch.zeros_like(old_rows))
            shifted = torch.cat([base_rows[:, 1:], r_safe.unsqueeze(-1)], dim=1)
            write_rows = torch.where(eff_ok.unsqueeze(-1), shifted, old_rows)
            write_p = torch.where(eff_ok, part_tag, old_p)
            write_u = torch.where(eff_ok, aids, old_u)

            # Safe non-colliding write (`eff_slot` unique across all `eff_ok` rows; dummy slot 0
            # restored to 0 unconditionally so inactive/colliding rows never corrupt slot 0!)
            buf.index_copy_(0, eff_slot, write_rows)
            p_tbl.index_copy_(0, eff_slot, write_p)
            u_tbl.index_copy_(0, eff_slot, write_u)
            for p_i in range(self._n_parts):
                dummy_idx = p_i * self.table_cap
                buf[dummy_idx].zero_()
                p_tbl[dummy_idx] = -1
                u_tbl[dummy_idx] = 0
            self._n_matured_updates += 1

    def build_window_returns(
        self,
        *,
        mapped_asset_ids: Tensor | None,
        fm8_partition_ids: Tensor | None,
        valid_mask: Tensor | None,
        n_a: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor | None:
        """Zero-sync tag-matched gather of `[N, T_w]` matured returns (`0` host syncs!)."""
        if (
            self._n_matured_updates < self.min_window_history
            or mapped_asset_ids is None
            or self._buf is None
            or self._part_tag is None
            or self._uid_tag is None
            or n_a == 0
        ):
            return None
        with (
            torch.no_grad(),
            torch.amp.autocast(device_type=device.type, enabled=False),
        ):
            buf, p_tbl, u_tbl = self._ensure_tables(device)
            eff_slot, eff_ok, part_tag, aids = self._resolve_slots(
                mapped_asset_ids, fm8_partition_ids, valid_mask, n_a, device
            )
            gathered = buf.index_select(0, eff_slot)
            stored_p = p_tbl.index_select(0, eff_slot)
            stored_u = u_tbl.index_select(0, eff_slot)
            tag_match = eff_ok & (stored_p == part_tag) & (stored_u == aids)
            return torch.where(tag_match.unsqueeze(-1), gathered, torch.zeros_like(gathered)).to(
                dtype=dtype
            )

    def build_causal_apical_context(
        self,
        batch: Mapping[str, Any],
        *,
        n_a: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Zero-sync strictly causal FM-8-isolated `12`-dim `apical_context` builder."""
        if n_a == 0:
            return torch.zeros((0, self.context_dim), device=device, dtype=dtype)

        ctx_in = batch.get("context")
        has_user_ctx_tensor = (
            isinstance(ctx_in, Tensor)
            and ctx_in.ndim == 2
            and int(ctx_in.shape[0]) >= n_a
            and int(ctx_in.shape[1]) == self.context_dim
        )
        c_fin: Tensor | None = None
        if has_user_ctx_tensor and isinstance(ctx_in, Tensor):
            _assert_strict_fp32_or_fp64(ctx_in, "F2.context")
            c_sub = ctx_in[:n_a].to(device=device, dtype=dtype)
            c_fin = torch.where(torch.isfinite(c_sub), c_sub, torch.zeros_like(c_sub))

        with torch.amp.autocast(device_type=device.type, enabled=False):
            pid, legal_pid = _resolve_fm8_mask(
                fm8_partition_ids, n_a, device, self.active_fm8_codes
            )
            ok = legal_pid
            if valid_mask is not None:
                ok = ok & _validate_bool_mask_1d(valid_mask, n_a, device, "F2.ctx.valid_mask")

            rv = _first_not_none(batch, "dds_sigma", "realized_vol")
            if isinstance(rv, Tensor) and int(rv.numel()) >= n_a:
                _assert_strict_fp32_or_fp64(rv, "F2.ctx.rv")
                rv64 = rv.detach().to(device=device, dtype=torch.float64).reshape(-1)[:n_a]
                rv_ok = ok & torch.isfinite(rv64) & (rv64 > 0.0)
                sig64 = torch.where(rv_ok, rv64.clamp(1e-4, 1.0), torch.full_like(rv64, 0.02))
            else:
                sig64 = torch.full((n_a,), 0.02, device=device, dtype=torch.float64)
            log_sig = torch.log(sig64)

            adv = batch.get("adv_usd")
            if isinstance(adv, Tensor) and int(adv.numel()) >= n_a:
                _assert_strict_fp32_or_fp64(adv, "F2.ctx.adv")
                a64 = adv.detach().to(device=device, dtype=torch.float64).reshape(-1)[:n_a]
                a_ok = ok & torch.isfinite(a64) & (a64 >= 0.0)
                log_adv = torch.where(
                    a_ok, torch.log1p(a64.clamp_min(0.0)), torch.full_like(a64, 15.0)
                )
            else:
                log_adv = torch.full((n_a,), 15.0, device=device, dtype=torch.float64)

            px = batch.get("prices")
            if isinstance(px, Tensor) and px.ndim == 2 and int(px.shape[0]) >= n_a:
                _assert_strict_fp32_or_fp64(px, "F2.ctx.prices")
                p64 = px[:n_a].detach().to(device=device, dtype=torch.float64)
                p_safe = torch.where(torch.isfinite(p64), p64, torch.zeros_like(p64))
                c_dim = int(p_safe.shape[1])
                f_p0 = p_safe[:, 0].clamp(-10.0, 10.0) if c_dim >= 1 else torch.zeros_like(log_sig)
                f_p1 = p_safe[:, 1].clamp(-10.0, 10.0) if c_dim >= 2 else torch.zeros_like(log_sig)
                f_p2 = p_safe[:, 2].clamp(-10.0, 10.0) if c_dim >= 3 else torch.zeros_like(log_sig)
                f_p3 = p_safe[:, 3].clamp(-10.0, 10.0) if c_dim >= 4 else torch.zeros_like(log_sig)
            else:
                f_p0 = torch.zeros_like(log_sig)
                f_p1 = torch.zeros_like(log_sig)
                f_p2 = torch.zeros_like(log_sig)
                f_p3 = torch.zeros_like(log_sig)

            cs_sig_mean = torch.zeros_like(log_sig)
            cs_sig_std = torch.ones_like(log_sig)
            cs_adv_mean = torch.zeros_like(log_adv)
            cs_adv_std = torch.ones_like(log_adv)
            cs_p0_mean = torch.zeros_like(f_p0)
            cs_breadth = torch.zeros_like(log_sig)
            codes_iter: tuple[int | None, ...] = (
                self.active_fm8_codes if pid is not None else (None,)
            )
            for code in codes_iter:
                mc = ok if (pid is None or code is None) else (ok & (pid == int(code)))
                cnt = mc.to(dtype=torch.float64).sum()
                has_c = cnt >= 1.0
                den = cnt.clamp_min(1.0)
                sm = torch.where(mc, log_sig, 0.0).sum() / den
                sv = torch.sqrt(
                    (torch.where(mc, (log_sig - sm) ** 2, 0.0).sum() / den).clamp_min(1e-6)
                )
                am = torch.where(mc, log_adv, 0.0).sum() / den
                av = torch.sqrt(
                    (torch.where(mc, (log_adv - am) ** 2, 0.0).sum() / den).clamp_min(1e-6)
                )
                pm0 = torch.where(mc, f_p0, 0.0).sum() / den
                br = torch.log1p(cnt) / 10.0
                cs_sig_mean = torch.where(mc & has_c, sm, cs_sig_mean)
                cs_sig_std = torch.where(mc & has_c, sv, cs_sig_std)
                cs_adv_mean = torch.where(mc & has_c, am, cs_adv_mean)
                cs_adv_std = torch.where(mc & has_c, av, cs_adv_std)
                cs_p0_mean = torch.where(mc & has_c, pm0, cs_p0_mean)
                cs_breadth = torch.where(mc & has_c, br, cs_breadth)

            z_sig = ((log_sig - cs_sig_mean) / cs_sig_std).clamp(-5.0, 5.0)
            z_adv = ((log_adv - cs_adv_mean) / cs_adv_std).clamp(-5.0, 5.0)
            z_p0 = (f_p0 - cs_p0_mean).clamp(-5.0, 5.0)
            cols = [
                (log_sig + 4.0).clamp(-5.0, 5.0),
                z_sig,
                (cs_sig_mean + 4.0).clamp(-5.0, 5.0),
                cs_sig_std.clamp(0.0, 5.0),
                ((log_adv - 15.0) / 5.0).clamp(-5.0, 5.0),
                z_adv,
                cs_breadth.clamp(0.0, 2.0),
                z_p0,
                f_p1.clamp(-5.0, 5.0),
                f_p2.clamp(-5.0, 5.0),
                f_p3.clamp(-5.0, 5.0),
                (z_sig * z_adv).clamp(-5.0, 5.0),
            ]
            ctx64 = torch.stack(cols, dim=-1)
            ctx_out = torch.where(ok.unsqueeze(-1), ctx64, torch.zeros_like(ctx64)).to(dtype=dtype)
            if c_fin is not None:
                # Zero-sync tensor predicate: keep caller context iff nonzero, else use causal ctx!
                use_caller = c_fin.abs().sum() > 0.0
                return torch.where(use_caller, c_fin, ctx_out)
            return ctx_out


def predict_f2_wave3f_mu(
    mu_z: Tensor,
    *,
    cfg: Wave3FF2UpgradeConfig,
    origin_sigma: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    eligible_at_origin: Tensor | None = None,
) -> dict[str, Tensor]:
    """Emit strictly ex-ante `F2` prediction (`3F-K06` `0-ULP` invariant to future validity!)."""
    validate_w3f_f12_family(cfg.family, expected="F2")
    _assert_strict_fp32_or_fp64(mu_z, "F2.predict.mu_z")
    _assert_strict_fp32_or_fp64(origin_sigma, "F2.predict.origin_sigma")
    if mu_z.ndim != 1:
        raise ValueError(f"F2_PREDICT_MU_SHAPE: expected 1D, got {tuple(mu_z.shape)}")
    n_a = int(mu_z.shape[0])
    dev = mu_z.device
    if not cfg.enabled or n_a == 0:
        _, legal_off = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        ok_off = torch.isfinite(mu_z) & legal_off
        if eligible_at_origin is not None:
            ok_off = ok_off & _validate_bool_mask_1d(
                eligible_at_origin, n_a, dev, "F2.predict.eligible_at_origin"
            )
        return {
            "mu_emitted_z": mu_z,
            "mu_emitted_raw": mu_z,
            "mu_bar_z": torch.zeros_like(mu_z),
            "mu_idio_z": mu_z,
            "eligible_at_origin": ok_off,
        }
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        pid, legal_pid = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        ok_orig = torch.isfinite(mu_z) & legal_pid
        if eligible_at_origin is not None:
            ok_orig = ok_orig & _validate_bool_mask_1d(
                eligible_at_origin, n_a, dev, "F2.predict.eligible_at_origin"
            )
        if origin_sigma is not None:
            sig_t = _validate_1d_float(origin_sigma, n_a, dev, "F2.predict.origin_sigma")
            ok_orig = ok_orig & torch.isfinite(sig_t) & (sig_t > 0.0)
            sig64 = torch.where(
                ok_orig,
                sig_t.detach().to(dtype=torch.float64).clamp_min(float(cfg.sigma_floor)),
                torch.ones((n_a,), device=dev, dtype=torch.float64),
            )
        else:
            sig64 = None

        mu64 = torch.where(
            ok_orig,
            mu_z.to(dtype=torch.float64),
            torch.zeros((n_a,), device=dev, dtype=torch.float64),
        )
        mu_bar64 = torch.zeros_like(mu64)
        codes_iter: tuple[int | None, ...] = cfg.active_fm8_codes if pid is not None else (None,)
        for code in codes_iter:
            mc = ok_orig if (pid is None or code is None) else (ok_orig & (pid == int(code)))
            cnt = mc.to(dtype=torch.float64).sum().clamp_min(1.0)
            m_c = torch.where(mc, mu64, 0.0).sum() / cnt
            mu_bar64 = torch.where(mc, m_c, mu_bar64)
        mu_idio64 = torch.where(ok_orig, mu64 - mu_bar64, torch.zeros_like(mu64))
        mu_emit64 = mu_idio64 if cfg.demean_emitted_pred else mu64
        mu_emit_z = torch.where(ok_orig, mu_emit64, 0.0).to(dtype=mu_z.dtype)
        if sig64 is not None:
            mu_emit_raw = torch.where(ok_orig, mu_emit64 * sig64, 0.0).to(dtype=mu_z.dtype)
        else:
            mu_emit_raw = mu_emit_z
        return {
            "mu_emitted_z": mu_emit_z,
            "mu_emitted_raw": mu_emit_raw,
            "mu_bar_z": torch.where(ok_orig, mu_bar64, 0.0).to(dtype=mu_z.dtype),
            "mu_idio_z": torch.where(ok_orig, mu_idio64, 0.0).to(dtype=mu_z.dtype),
            "eligible_at_origin": ok_orig,
        }


def compute_f2_wave3f_channel_a_loss(
    mu_z: Tensor,
    y_raw: Tensor,
    *,
    origin_sigma: Tensor,
    cfg: Wave3FF2UpgradeConfig,
    sample_weights: Tensor | None = None,
    fm8_partition_ids: Tensor | None = None,
    eligible_at_origin: Tensor | None = None,
    target_valid_future: Tensor | None = None,
    mkt_loss_weight: float = 0.25,
) -> dict[str, Tensor]:
    """Standalone `F2` vol-standardized FM-8-isolated market-demeaned Huber/MSE Channel-A loss.

    Completely standalone from `F1` (`#419`), guarantees `3F-K06` ex-ante prediction invariance,
    and shields `F2`'s `SO(2) ECD + Dendritic + PC` parameters from homoscedastic market shocks!
    """
    validate_w3f_f12_family(cfg.family, expected="F2")
    _assert_strict_fp32_or_fp64(mu_z, "F2.loss_a.mu_z")
    _assert_strict_fp32_or_fp64(y_raw, "F2.loss_a.y_raw")
    _assert_strict_fp32_or_fp64(origin_sigma, "F2.loss_a.origin_sigma")
    _assert_strict_fp32_or_fp64(sample_weights, "F2.loss_a.sample_weights")
    n_a = int(mu_z.shape[0])
    dev = mu_z.device
    y_1d = _validate_1d_float(y_raw, n_a, dev, "F2.loss_a.y_raw")
    sig_1d = _validate_1d_float(origin_sigma, n_a, dev, "F2.loss_a.origin_sigma")

    if n_a == 0:
        z_s = torch.zeros((), device=dev, dtype=mu_z.dtype)
        z_v = torch.zeros((0,), device=dev, dtype=mu_z.dtype)
        return {
            "loss_total": z_s,
            "loss_mkt": z_s,
            "loss_idio": z_s,
            "mu_emitted_z": z_v,
            "mu_emitted_raw": z_v,
            "mu_bar_z": z_v,
            "mu_idio_z": z_v,
        }

    pred = predict_f2_wave3f_mu(
        mu_z,
        cfg=cfg,
        origin_sigma=sig_1d,
        fm8_partition_ids=fm8_partition_ids,
        eligible_at_origin=eligible_at_origin,
    )
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        ok_orig = pred["eligible_at_origin"]
        ok_loss = ok_orig & torch.isfinite(y_1d)
        if target_valid_future is not None:
            ok_loss = ok_loss & _validate_bool_mask_1d(
                target_valid_future, n_a, dev, "F2.loss_a.target_valid_future"
            )
        sig64 = torch.where(
            ok_orig,
            sig_1d.detach().to(dtype=torch.float64).clamp_min(float(cfg.sigma_floor)),
            torch.ones((n_a,), device=dev, dtype=torch.float64),
        )
        y64 = torch.where(ok_loss, y_1d.detach().to(dtype=torch.float64), torch.zeros_like(sig64))
        y_z64 = (y64 / sig64).clamp(-float(cfg.target_z_clip), float(cfg.target_z_clip))

        if sample_weights is not None:
            sw_1d = _validate_1d_float(sample_weights, n_a, dev, "F2.loss_a.sample_weights")
            sw64 = sw_1d.detach().to(dtype=torch.float64)
            ok_loss = ok_loss & torch.isfinite(sw64) & (sw64 >= 0.0)
            w_raw = torch.where(ok_loss, sw64, torch.zeros_like(sw64))
        else:
            w_raw = ok_loss.to(dtype=torch.float64)
        w_norm = w_raw / w_raw.sum().clamp_min(1e-12)

        pid, _ = _resolve_fm8_mask(fm8_partition_ids, n_a, dev, cfg.active_fm8_codes)
        y_bar64 = torch.zeros_like(y_z64)
        codes_iter: tuple[int | None, ...] = cfg.active_fm8_codes if pid is not None else (None,)
        for code in codes_iter:
            mc = ok_loss if (pid is None or code is None) else (ok_loss & (pid == int(code)))
            wc = torch.where(mc, w_raw, torch.zeros_like(w_raw))
            yb_c = (wc * y_z64).sum() / wc.sum().clamp_min(1e-12)
            y_bar64 = torch.where(mc, yb_c, y_bar64)
        y_idio64 = torch.where(ok_loss, y_z64 - y_bar64, torch.zeros_like(y_z64))

        mu_bar64 = pred["mu_bar_z"].to(dtype=torch.float64)
        mu_idio64 = pred["mu_idio_z"].to(dtype=torch.float64)
        err_idio = torch.where(ok_loss, mu_idio64 - y_idio64, torch.zeros_like(y_z64))
        err_mkt = torch.where(ok_loss, mu_bar64 - y_bar64, torch.zeros_like(y_z64))

        loss_idio64 = (
            w_norm
            * _huber_or_mse_elem_fp64(
                err_idio, loss_kind=cfg.loss_kind, huber_delta=cfg.huber_delta
            )
        ).sum()
        loss_mkt64 = (
            w_norm
            * _huber_or_mse_elem_fp64(err_mkt, loss_kind=cfg.loss_kind, huber_delta=cfg.huber_delta)
        ).sum()
        mw = 0.0 if cfg.demean_emitted_pred else max(0.0, float(mkt_loss_weight))
        loss_total64 = loss_idio64 + mw * loss_mkt64

        has_any = ok_loss.any()
        zero64 = torch.zeros((), device=dev, dtype=torch.float64)
        loss_total64 = torch.where(has_any, loss_total64, zero64)
        loss_idio64 = torch.where(has_any, loss_idio64, zero64)
        loss_mkt64 = torch.where(has_any, loss_mkt64, zero64)

        return {
            "loss_total": loss_total64.to(dtype=mu_z.dtype),
            "loss_mkt": loss_mkt64.detach().to(dtype=mu_z.dtype),
            "loss_idio": loss_idio64.detach().to(dtype=mu_z.dtype),
            "mu_emitted_z": pred["mu_emitted_z"],
            "mu_emitted_raw": pred["mu_emitted_raw"],
            "mu_bar_z": pred["mu_bar_z"],
            "mu_idio_z": pred["mu_idio_z"],
        }


def reanchor_f2_quantiles_fp64(
    quantiles_9: Tensor,
    mu_emitted: Tensor,
    *,
    quadrature_weights: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Re-anchor standalone `F2` 9-quantiles onto emitted `F2` mean (`0-XOR` detached `mu`)."""
    return _reanchor_quantiles_core_fp64(
        quantiles_9,
        mu_emitted,
        quadrature_weights=quadrature_weights,
        valid_mask=valid_mask,
        label="F2.reanchor",
    )


# ===========================================================================
# PART 3 — UNIFIED REVERSIBLE HANDLE & RUNNER ATTACHMENT (`#1374` CONTRACT)
# ===========================================================================


@dataclass
class Wave3FF1F2Handle:
    """Reversible standalone Wave 3F handle for `F1` or `F2` (`0-ULP` restore on `.remove()`)."""

    family: Literal["F1", "F2"]
    enabled: bool
    model: nn.Module
    cfg: Wave3FF1UpgradeConfig | Wave3FF2UpgradeConfig
    w3d_handle: Any = None
    w3d_module: nn.Module | None = None
    w3f_module: nn.Module | None = None
    f2_causal_state: F2CausalWindowAndContextState | None = None
    aux_state: dict[str, Any] = field(default_factory=dict)
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list)
    removed: bool = False

    def reset_memory(self) -> None:
        if self.f2_causal_state is not None:
            self.f2_causal_state.reset()
        self.aux_state.pop("last_origin_h_coh", None)
        self.aux_state.pop("last_origin_sigma", None)
        self.aux_state.pop("last_f2_pc_uncertainty", None)
        if self.w3d_handle is not None and hasattr(self.w3d_handle, "reset_memory"):
            self.w3d_handle.reset_memory()
        elif self.w3d_module is not None and hasattr(self.w3d_module, "reset_memory"):
            self.w3d_module.reset_memory()

    def post_step_maintenance(self) -> int:
        if not self.enabled or self.removed:
            return 0
        if self.w3d_handle is not None and hasattr(self.w3d_handle, "post_step_maintenance"):
            res = self.w3d_handle.post_step_maintenance()
            return int(res) if isinstance(res, int) else 0
        if self.family == "F1" and self.w3d_module is not None:
            fn = getattr(self.w3d_module, "post_step_maintenance_", None)
            if callable(fn):
                return int(fn())
        return 0

    def step_matured(
        self,
        *,
        origin_h: Tensor | None = None,
        matured_y: Tensor,
        origin_pred: Tensor,
        valid_mask: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        origin_sigma: Tensor | None = None,
        asset_ids: Tensor | None = None,
        dt_days: float = 1.0,
        origin_day: int | None = None,
        mat_day: int | None = None,
        cur_day: int | None = None,
    ) -> None:
        """Strictly causal lag-2 matured update (`F1` coherent-space origin-`s_j` / `F2` ring)."""
        if not self.enabled or self.removed:
            if self.w3d_handle is not None and hasattr(self.w3d_handle, "step_matured"):
                self.w3d_handle.step_matured(
                    origin_h=origin_h,
                    matured_y=matured_y,
                    origin_pred=origin_pred,
                    valid_mask=valid_mask,
                    fm8_partition_ids=fm8_partition_ids,
                    dt_days=dt_days,
                )
            return

        if self.family == "F1" and self.w3d_module is not None:
            cfg_f1 = self.cfg
            if not isinstance(cfg_f1, Wave3FF1UpgradeConfig):
                raise TypeError("Expected Wave3FF1UpgradeConfig for F1 handle")
            _validate_mode_a_and_causal_days(
                origin_day,
                mat_day,
                cur_day,
                enforce_mode_a_seal=cfg_f1.enforce_mode_a_seal,
                label="F1_W3F",
            )
            h_use = origin_h if origin_h is not None else self.aux_state.get("last_origin_h_coh")
            mem = (
                self.w3d_handle.aux_state.get("f1_mem_state")
                if self.w3d_handle is not None
                else self.aux_state.get("f1_mem_state")
            )
            if mem is not None and isinstance(h_use, Tensor):
                e_j = compute_f1_origin_scaled_residual_fp64(
                    matured_y,
                    origin_pred,
                    origin_sigma,
                    valid_mask=valid_mask,
                    clamp_z=cfg_f1.residual_clamp_z,
                    sigma_floor=cfg_f1.sigma_floor,
                )
                v_mat = h_use.detach() * e_j.unsqueeze(-1)
                new_mem = self.w3d_module.delta_mem.step_matured(
                    h_use.detach(),
                    v_mat,
                    mem.detach(),
                    fm8_partition_ids=fm8_partition_ids,
                    valid_mask=valid_mask,
                ).detach()
                if self.w3d_handle is not None:
                    self.w3d_handle.aux_state["f1_mem_state"] = new_mem
                else:
                    self.aux_state["f1_mem_state"] = new_mem
                self.w3d_module.epistemic_head.update_matured(
                    h_use.detach(),
                    fm8_partition_ids=fm8_partition_ids,
                    valid_mask=valid_mask,
                )
                self.aux_state["last_f1_origin_resid"] = e_j.detach()
        elif self.family == "F2" and self.f2_causal_state is not None:
            cfg_f2 = self.cfg
            if not isinstance(cfg_f2, Wave3FF2UpgradeConfig):
                raise TypeError("Expected Wave3FF2UpgradeConfig for F2 handle")
            _validate_mode_a_and_causal_days(
                origin_day,
                mat_day,
                cur_day,
                enforce_mode_a_seal=cfg_f2.enforce_mode_a_seal,
                label="F2_W3F",
            )
            n_a = int(matured_y.shape[0])
            if asset_ids is not None and n_a > 0:
                mapped_aids = map_f2_ecd_asset_ids_safe(
                    asset_ids,
                    n_a=n_a,
                    device=matured_y.device,
                    valid_mask=valid_mask,
                    forbid_positional_fallback=cfg_f2.forbid_positional_fallback,
                    enabled=cfg_f2.safe_uid0_map,
                )
                if mapped_aids is not None:
                    self.f2_causal_state.update_matured(
                        matured_returns=matured_y,
                        mapped_asset_ids=mapped_aids,
                        fm8_partition_ids=fm8_partition_ids,
                        valid_mask=valid_mask,
                        origin_day=origin_day,
                        mat_day=mat_day,
                        cur_day=cur_day,
                        dt_days=dt_days,
                    )

    def predict_emitted_mu(
        self,
        h_out: Tensor,
        mu_d3_z: Tensor | None = None,
        *,
        adv_usd: Tensor | None = None,
        origin_sigma: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        eligible_at_origin: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.family == "F1":
            if self.w3d_module is None or not isinstance(self.cfg, Wave3FF1UpgradeConfig):
                raise RuntimeError("F1 Wave 3F handle missing F1Wave3DStandaloneCore")
            return predict_f1_wave3f_mu(
                self.w3d_module,
                h_out,
                mu_d3_z,
                cfg=self.cfg,
                adv_usd=adv_usd,
                origin_sigma=origin_sigma,
                fm8_partition_ids=fm8_partition_ids,
                eligible_at_origin=eligible_at_origin,
            )
        if not isinstance(self.cfg, Wave3FF2UpgradeConfig):
            raise TypeError("F2 Wave 3F handle missing Wave3FF2UpgradeConfig")
        if mu_d3_z is None:
            raise ValueError("F2 predict_emitted_mu requires 1D mu_d3_z")
        return predict_f2_wave3f_mu(
            mu_d3_z,
            cfg=self.cfg,
            origin_sigma=origin_sigma,
            fm8_partition_ids=fm8_partition_ids,
            eligible_at_origin=eligible_at_origin,
        )

    def compute_channel_a_loss(
        self,
        h_out: Tensor,
        mu_d3_z: Tensor | None,
        y_raw: Tensor,
        *,
        origin_sigma: Tensor,
        adv_usd: Tensor | None = None,
        sample_weights: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        eligible_at_origin: Tensor | None = None,
        target_valid_future: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if self.family == "F1":
            if self.w3d_module is None or not isinstance(self.cfg, Wave3FF1UpgradeConfig):
                raise RuntimeError("F1 Wave 3F handle missing F1Wave3DStandaloneCore")
            return compute_f1_wave3f_channel_a_loss(
                self.w3d_module,
                h_out,
                mu_d3_z,
                y_raw,
                origin_sigma=origin_sigma,
                cfg=self.cfg,
                adv_usd=adv_usd,
                sample_weights=sample_weights,
                fm8_partition_ids=fm8_partition_ids,
                eligible_at_origin=eligible_at_origin,
                target_valid_future=target_valid_future,
            )
        if not isinstance(self.cfg, Wave3FF2UpgradeConfig):
            raise TypeError("F2 Wave 3F handle missing Wave3FF2UpgradeConfig")
        if mu_d3_z is None:
            raise ValueError("F2 compute_channel_a_loss requires 1D mu_d3_z")
        return compute_f2_wave3f_channel_a_loss(
            mu_d3_z,
            y_raw,
            origin_sigma=origin_sigma,
            cfg=self.cfg,
            sample_weights=sample_weights,
            fm8_partition_ids=fm8_partition_ids,
            eligible_at_origin=eligible_at_origin,
            target_valid_future=target_valid_future,
        )

    def reanchor_quantiles(
        self,
        quantiles_9: Tensor,
        mu_emitted: Tensor,
        *,
        quadrature_weights: Tensor | None = None,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if self.family == "F1":
            return reanchor_f1_quantiles_fp64(
                quantiles_9,
                mu_emitted,
                quadrature_weights=quadrature_weights,
                valid_mask=valid_mask,
            )
        return reanchor_f2_quantiles_fp64(
            quantiles_9,
            mu_emitted,
            quadrature_weights=quadrature_weights,
            valid_mask=valid_mask,
        )

    def get_param_groups(
        self,
        *,
        base_lr: float,
        weight_decay: float,
        muon_lr_scale: float = 3.0,
        poles_lr_scale: float = 0.5,
        router_lr_scale: float = 1.0 / 3.0,
    ) -> list[dict[str, Any]]:
        """Return exact `AS6-08` param groups for new Wave 3F params (`wd=0` on gates)."""
        if not self.enabled or self.removed:
            return []
        if not (math.isfinite(float(base_lr)) and float(base_lr) > 0.0):
            raise ValueError(f"base_lr must be finite > 0, got {base_lr}")
        if not (math.isfinite(float(weight_decay)) and float(weight_decay) >= 0.0):
            raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay}")
        if not (math.isfinite(float(muon_lr_scale)) and float(muon_lr_scale) > 0.0):
            raise ValueError(f"muon_lr_scale must be finite > 0, got {muon_lr_scale}")
        _ = router_lr_scale  # Accepted for unified runner signature compatibility (`#1374`)

        if self.family == "F2" and isinstance(self.w3f_module, F2ResidualLateralInhibitionWrapper):
            p_alpha = self.w3f_module.alpha_li
            if p_alpha is not None and p_alpha.requires_grad:
                return [
                    {
                        "name": "w3f_f2_residual_li_gate_no_decay",
                        "group_role": "f2_poles_spheres_norms_biases_no_decay",
                        "params": [p_alpha],
                        "lr": float(base_lr) * float(poles_lr_scale),
                        "weight_decay": 0.0,
                        "use_muon": False,
                    }
                ]
        return []

    def remove(self) -> None:
        """Restore EVERY patched method, swapped submodule, and original init weight (`0-ULP`)."""
        if self.removed:
            return
        for cb in reversed(self.restore_callbacks):
            cb()
        self.restore_callbacks.clear()
        self.w3f_module = None
        if self.f2_causal_state is not None:
            self.f2_causal_state.reset()
        self.removed = True


def attach_wave3f_family_upgrade(
    model: nn.Module,
    family: str,
    *,
    cfg: Wave3FF1UpgradeConfig | Wave3FF2UpgradeConfig | None = None,
    w3d_handle: Any = None,
    active_fm8_codes: tuple[int, ...] | list[int] | None = None,
    device: torch.device | str | None = None,
    enabled: bool = True,
) -> Wave3FF1F2Handle:
    """Attach standalone reversible Wave 3F native upgrades onto `F1` or `F2` (`0-ULP` OFF!).

    Matches `@blackwell-auditor` `#1374` runner contract. Never mutates frozen Wave 3D files on
    disk; all runtime overrides and method wrappers are restored bit-identically by `.remove()`.
    """
    fam = validate_w3f_f12_family(family)
    explicit_codes = (
        validate_active_fm8_codes(active_fm8_codes) if active_fm8_codes is not None else None
    )
    model_fam_raw = getattr(model, "family", None)
    if model_fam_raw is not None:
        m_fam = str(model_fam_raw).strip().upper()
        if m_fam != fam:
            raise ValueError(
                f"W3F_MODEL_FAMILY_MISMATCH (#419): family={fam!r} vs model.family={m_fam!r}"
            )
    if w3d_handle is not None:
        h_fam = str(getattr(w3d_handle, "family", fam)).strip().upper()
        if h_fam != fam:
            raise ValueError(
                f"W3F_HANDLE_FAMILY_MISMATCH (#419): family={fam!r} vs w3d_handle.family={h_fam!r}"
            )

    if fam == "F1":
        if cfg is not None and not isinstance(cfg, Wave3FF1UpgradeConfig):
            raise TypeError(f"Expected Wave3FF1UpgradeConfig for F1, got {type(cfg)}")
        if isinstance(cfg, Wave3FF1UpgradeConfig):
            if explicit_codes is not None and tuple(cfg.active_fm8_codes) != explicit_codes:
                raise ValueError(
                    f"W3F_ACTIVE_FM8_CODES_MISMATCH: cfg={cfg.active_fm8_codes} vs "
                    f"kwarg={explicit_codes}"
                )
            eff_cfg_f1 = cfg
        else:
            eff_cfg_f1 = Wave3FF1UpgradeConfig(
                enabled=bool(enabled),
                active_fm8_codes=explicit_codes if explicit_codes is not None else FM8_LEGAL_CODES,
            )
        is_on = bool(enabled) and bool(eff_cfg_f1.enabled)
        w3d_mod = (
            getattr(w3d_handle, "w3d_module", None)
            if w3d_handle is not None
            else getattr(model, "w3d_f1_core", None)
        )
        if not is_on:
            return Wave3FF1F2Handle(
                family="F1",
                enabled=False,
                model=model,
                cfg=eff_cfg_f1,
                w3d_handle=w3d_handle,
                w3d_module=w3d_mod,
            )
        existing_fam = getattr(model, "_w3f_attached_family", None)
        if existing_fam is not None:
            raise RuntimeError(
                f"W3F_DOUBLE_ATTACH_FORBIDDEN: model already has Wave 3F attached for "
                f"{existing_fam!r}; call handle.remove() before re-attaching"
            )
        if (
            w3d_mod is None
            or not hasattr(w3d_mod, "peri_ffn_1")
            or not hasattr(w3d_mod, "ortho_loss")
        ):
            raise ValueError(
                "F1_W3F_ATTACH_REQUIRES_W3D_CORE: attach F1Wave3DStandaloneCore before Wave 3F"
            )

        restore_cbs: list[Callable[[], None]] = []
        aux_state: dict[str, Any] = {}
        model._w3f_attached_family = "F1"  # type: ignore[attr-defined]
        restore_cbs.append(
            lambda: (
                delattr(model, "_w3f_attached_family")
                if hasattr(model, "_w3f_attached_family")
                else None
            )
        )

        # 1. Reversible exact zero-init on `peri_ffn_1.layer_scale` & `peri_ffn_2.layer_scale`
        if eff_cfg_f1.zero_init_peri_ffn:
            for attr_ffn in ("peri_ffn_1", "peri_ffn_2"):
                blk = getattr(w3d_mod, attr_ffn, None)
                ls = getattr(blk, "layer_scale", None)
                if isinstance(ls, nn.Parameter):
                    saved_ls = ls.detach().clone()

                    def _restore_param(p_ref: nn.Parameter = ls, orig_v: Tensor = saved_ls) -> None:
                        with torch.no_grad():
                            p_ref.copy_(orig_v.to(device=p_ref.device, dtype=p_ref.dtype))

                    with torch.no_grad():
                        ls.zero_()
                    restore_cbs.append(_restore_param)

        # 2. Wrap `model.{forward_session|forward}` for coherent `h_coh` leverage/memory space
        fwd_attr = "forward_session" if hasattr(model, "forward_session") else "forward"
        orig_fwd = getattr(model, fwd_attr)

        def _f1_w3f_wrapped_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
            res = orig_fwd(batch, *args, **kwargs)
            out_d = res[0] if (isinstance(res, tuple) and isinstance(res[0], dict)) else res
            if not isinstance(out_d, dict):
                return res
            h_key = "final_hidden" if isinstance(out_d.get("final_hidden"), Tensor) else "hidden"
            h_new = out_d.get(h_key)
            if not isinstance(h_new, Tensor) or h_new.ndim != 2 or int(h_new.shape[0]) == 0:
                return res

            # Enforce ONE coherent representation space across leverage query, leverage update,
            # and `delta_mem.step_matured` (`#1369 §2.3 L793-801`)!
            if eff_cfg_f1.coherent_leverage_space == "h_new":
                h_coh = h_new.detach()
                if w3d_handle is not None and isinstance(
                    getattr(w3d_handle, "aux_state", None), dict
                ):
                    w3d_handle.aux_state["last_origin_h"] = h_coh
                aux_state["last_origin_h_coh"] = h_coh
            else:
                h_orig = (
                    w3d_handle.aux_state.get("last_origin_h")
                    if (w3d_handle is not None and isinstance(w3d_handle.aux_state, dict))
                    else None
                )
                h_coh = h_orig.detach() if isinstance(h_orig, Tensor) else h_new.detach()
                aux_state["last_origin_h_coh"] = h_coh

            # Compute / align detached epistemic leverage strictly in `h_coh`
            n_a = int(h_coh.shape[0])
            dev_h = h_coh.device
            rv = _first_not_none(batch, "dds_sigma", "realized_vol")
            if isinstance(rv, Tensor) and int(rv.numel()) >= n_a:
                rv_t = rv.detach().to(device=dev_h, dtype=torch.float32).reshape(-1)[:n_a]
                aux_state["last_origin_sigma"] = rv_t
                log_sig = torch.log(
                    torch.where(torch.isfinite(rv_t) & (rv_t > 0.0), rv_t, 0.02).clamp_min(1e-4)
                )
            else:
                log_sig = torch.full((n_a,), math.log(0.02), device=dev_h, dtype=torch.float32)
            adv = batch.get("adv_usd")
            if isinstance(adv, Tensor) and int(adv.numel()) >= n_a:
                adv_t = adv.detach().to(device=dev_h, dtype=torch.float32).reshape(-1)[:n_a]
                log_liq = torch.log1p(torch.where(torch.isfinite(adv_t), adv_t, 0.0).clamp_min(0.0))
            else:
                log_liq = torch.full((n_a,), 15.0, device=dev_h, dtype=torch.float32)
            mm = _first_not_none(batch, "modality_mask", "mod_mask")
            if isinstance(mm, Tensor) and mm.ndim == 2 and int(mm.shape[0]) >= n_a:
                cov = mm[:n_a].detach().to(device=dev_h, dtype=torch.float32).mean(dim=-1)
            else:
                cov = torch.ones((n_a,), device=dev_h, dtype=torch.float32)
            fm8_t, vm_t = _extract_strict_batch_fm8_and_mask(batch, n_a, dev_h)
            ep_d = w3d_mod.epistemic_head(
                h_coh,
                log_sigma=log_sig,
                log_liq=log_liq,
                coverage=cov,
                fm8_partition_ids=fm8_t,
                valid_mask=vm_t,
            )
            out_d["w3f_f1_epistemic_raw"] = ep_d["raw_leverage"].detach()
            out_d["w3f_f1_epistemic_orth"] = ep_d["u_orth"].detach()
            out_d["w3f_f1_coherent_space"] = eff_cfg_f1.coherent_leverage_space
            out_d["w3d_f1_epistemic_raw"] = ep_d["raw_leverage"].detach()
            return res

        setattr(model, fwd_attr, _f1_w3f_wrapped_fwd)
        restore_cbs.append(lambda: setattr(model, fwd_attr, orig_fwd))

        return Wave3FF1F2Handle(
            family="F1",
            enabled=True,
            model=model,
            cfg=eff_cfg_f1,
            w3d_handle=w3d_handle,
            w3d_module=w3d_mod,
            aux_state=aux_state,
            restore_callbacks=restore_cbs,
        )

    # ------------------------------ Standalone F2 ------------------------------
    if cfg is not None and not isinstance(cfg, Wave3FF2UpgradeConfig):
        raise TypeError(f"Expected Wave3FF2UpgradeConfig for F2, got {type(cfg)}")
    if isinstance(cfg, Wave3FF2UpgradeConfig):
        if explicit_codes is not None and tuple(cfg.active_fm8_codes) != explicit_codes:
            raise ValueError(
                f"W3F_ACTIVE_FM8_CODES_MISMATCH: cfg={cfg.active_fm8_codes} vs "
                f"kwarg={explicit_codes}"
            )
        eff_cfg_f2 = cfg
    else:
        eff_cfg_f2 = Wave3FF2UpgradeConfig(
            enabled=bool(enabled),
            active_fm8_codes=explicit_codes if explicit_codes is not None else FM8_LEGAL_CODES,
        )
    is_on_f2 = bool(enabled) and bool(eff_cfg_f2.enabled)
    w3d_bundle = (
        getattr(w3d_handle, "w3d_module", None)
        if w3d_handle is not None
        else getattr(model, "w3d_f2_core", None)
    )
    if not is_on_f2:
        return Wave3FF1F2Handle(
            family="F2",
            enabled=False,
            model=model,
            cfg=eff_cfg_f2,
            w3d_handle=w3d_handle,
            w3d_module=w3d_bundle,
        )
    existing_fam_f2 = getattr(model, "_w3f_attached_family", None)
    if existing_fam_f2 is not None:
        raise RuntimeError(
            f"W3F_DOUBLE_ATTACH_FORBIDDEN: model already has Wave 3F attached for "
            f"{existing_fam_f2!r}; call handle.remove() before re-attaching"
        )
    if (
        w3d_bundle is None
        or not hasattr(w3d_bundle, "lateral_inhibition")
        or not hasattr(w3d_bundle, "dendritic")
        or not hasattr(w3d_bundle, "ecd")
        or not hasattr(w3d_bundle, "student_t_pc")
    ):
        raise ValueError(
            "F2_W3F_ATTACH_REQUIRES_W3D_BUNDLE: attach F2Wave3DArchBundle before Wave 3F"
        )

    restore_cbs_f2: list[Callable[[], None]] = []
    aux_state_f2: dict[str, Any] = {}
    model._w3f_attached_family = "F2"  # type: ignore[attr-defined]
    restore_cbs_f2.append(
        lambda: (
            delattr(model, "_w3f_attached_family")
            if hasattr(model, "_w3f_attached_family")
            else None
        )
    )
    d_h = int(w3d_bundle.config.hidden_dim)
    target_dev = (
        torch.device(device) if device is not None else next(w3d_bundle.parameters()).device
    )

    # 1. Reversible exact zero-init (`dendritic.gamma_soma`, `ecd.out_proj`, `pc.st_pc_out`)
    def _zero_init_param_reversible(param: nn.Parameter | None) -> None:
        if not isinstance(param, nn.Parameter):
            return
        saved = param.detach().clone()

        def _restore(p_ref: nn.Parameter = param, orig_v: Tensor = saved) -> None:
            with torch.no_grad():
                p_ref.copy_(orig_v.to(device=p_ref.device, dtype=p_ref.dtype))

        with torch.no_grad():
            param.zero_()
        restore_cbs_f2.append(_restore)

    if eff_cfg_f2.zero_init_dendritic:
        _zero_init_param_reversible(getattr(w3d_bundle.dendritic, "gamma_soma", None))
    if eff_cfg_f2.zero_init_ecd_out:
        _zero_init_param_reversible(getattr(w3d_bundle.ecd.out_proj, "weight", None))
    if eff_cfg_f2.zero_init_pc_out:
        _zero_init_param_reversible(getattr(w3d_bundle.student_t_pc.st_pc_out, "weight", None))
    if eff_cfg_f2.zero_init_rmt_scale:
        _zero_init_param_reversible(getattr(w3d_bundle.rmt_hypergraph, "out_scale", None))

    # 2. Swap `w3d_bundle.lateral_inhibition` with zero-init norm-preserving residual wrapper!
    orig_li = w3d_bundle.lateral_inhibition
    li_wrapper: F2ResidualLateralInhibitionWrapper | None = None
    if eff_cfg_f2.residual_li:
        li_wrapper = F2ResidualLateralInhibitionWrapper(
            orig_li,
            hidden_dim=d_h,
            active_fm8_codes=eff_cfg_f2.active_fm8_codes,
            enabled=True,
        ).to(device=target_dev, dtype=torch.float32)
        w3d_bundle.lateral_inhibition = li_wrapper
        restore_cbs_f2.append(lambda: setattr(w3d_bundle, "lateral_inhibition", orig_li))

    # 3. Causal `T_w=64` ring buffer & `12`-dim context builder
    f2_causal_state = F2CausalWindowAndContextState(
        window_len=eff_cfg_f2.window_len,
        min_window_history=eff_cfg_f2.min_window_history,
        table_cap=eff_cfg_f2.window_table_cap,
        context_dim=eff_cfg_f2.context_dim,
        active_fm8_codes=eff_cfg_f2.active_fm8_codes,
        enforce_mode_a_seal=eff_cfg_f2.enforce_mode_a_seal,
        device=target_dev,
    )

    # 4. Wrap `w3d_bundle.forward` cleanly for UID-0 safe mapping, causal window_returns, &
    #    per-row Predictive Coding energy uncertainty (`u^F2, d^F2`)!
    orig_bundle_fwd = w3d_bundle.forward

    def _f2_bundle_w3f_fwd(
        x: Tensor,
        *,
        apical_context: Tensor | None = None,
        adv_usd: Tensor | None = None,
        rmt_loadings: Tensor | None = None,
        window_returns: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        valid_mask: Tensor | None = None,
        asset_ids: Tensor | None = None,
        dt: Tensor | float = 1.0,
        z_prev: Tensor | None = None,
        pi_diag: Tensor | None = None,
        update_table: bool | None = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        n_a = int(x.shape[0])
        dev_x = x.device
        use_tbl = bool(getattr(w3d_bundle.ecd, "_ecd_table", None) is not None)
        # Always map `asset_ids` identically to `step_matured` for `build_window_returns`
        # regardless of `use_tbl` (`[W3F-M3-NEON-P0-03]`: zero UID-0 off-by-one shift!).
        mapped_win_aids = (
            map_f2_ecd_asset_ids_safe(
                asset_ids,
                n_a=n_a,
                device=dev_x,
                valid_mask=valid_mask,
                forbid_positional_fallback=bool(eff_cfg_f2.forbid_positional_fallback and use_tbl),
                enabled=eff_cfg_f2.safe_uid0_map,
            )
            if (use_tbl or asset_ids is not None)
            else None
        )
        mapped_ecd_aids = mapped_win_aids if use_tbl else asset_ids
        eff_win_ret = window_returns
        if eff_win_ret is None and rmt_loadings is None:
            eff_win_ret = f2_causal_state.build_window_returns(
                mapped_asset_ids=mapped_win_aids,
                fm8_partition_ids=fm8_partition_ids,
                valid_mask=valid_mask,
                n_a=n_a,
                device=dev_x,
                dtype=x.dtype,
            )
        eff_ctx = apical_context
        cached_ctx = aux_state_f2.get("_pending_causal_ctx")
        if isinstance(cached_ctx, Tensor) and int(cached_ctx.shape[0]) == n_a:
            c_t = cached_ctx.to(device=dev_x, dtype=x.dtype)
            if eff_ctx is None:
                eff_ctx = c_t
            else:
                # Zero-sync tensor check: keep caller context iff nonzero, else use causal context!
                has_eff = eff_ctx.detach().abs().sum() > 0.0
                eff_ctx = torch.where(has_eff, eff_ctx, c_t)

        h_out, diag = orig_bundle_fwd(
            x,
            apical_context=eff_ctx,
            adv_usd=adv_usd,
            rmt_loadings=rmt_loadings,
            window_returns=eff_win_ret,
            fm8_partition_ids=fm8_partition_ids,
            valid_mask=valid_mask,
            asset_ids=mapped_ecd_aids,
            dt=dt,
            z_prev=z_prev,
            pi_diag=pi_diag,
            update_table=update_table,
        )
        e0 = diag.get("energy_init")
        ek = diag.get("energy_final")
        if (
            isinstance(e0, Tensor)
            and isinstance(ek, Tensor)
            and e0.ndim == 1
            and int(e0.shape[0]) == n_a
        ):
            _, legal_pid = _resolve_fm8_mask(
                fm8_partition_ids, n_a, dev_x, eff_cfg_f2.active_fm8_codes
            )
            ok_e = legal_pid & torch.isfinite(x).all(dim=-1)
            if valid_mask is not None:
                ok_e = ok_e & _validate_bool_mask_1d(valid_mask, n_a, dev_x, "F2.diag.valid_mask")
            pc_u = compute_f2_pc_energy_uncertainty_fp64(
                e0,
                ek,
                hidden_dim=d_h,
                valid_mask=ok_e,
                eps=eff_cfg_f2.pc_energy_eps,
            )
            diag["w3f_f2_u_energy"] = pc_u["u_energy"]
            diag["w3f_f2_d_energy_drop"] = pc_u["d_energy_drop"]
            aux_state_f2["last_f2_pc_uncertainty"] = pc_u
        return h_out, diag

    w3d_bundle.forward = _f2_bundle_w3f_fwd  # type: ignore[method-assign]
    restore_cbs_f2.append(lambda: setattr(w3d_bundle, "forward", orig_bundle_fwd))

    # 5. Wrap `model.{forward_session|forward}` to build causal `apical_context` before inner call
    #    and expose `w3f_f2_u_energy` / `w3f_f2_d_energy_drop` on output dict `out_d`!
    fwd_attr_f2 = "forward_session" if hasattr(model, "forward_session") else "forward"
    orig_model_fwd_f2 = getattr(model, fwd_attr_f2)

    def _f2_model_w3f_fwd(batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> Any:
        # Infer row count & build strictly causal origin-time `12`-dim `apical_context`
        n_pre: int | None = None
        dev_pre = target_dev
        for k_probe in ("prices", "channel_a_features", "adv_usd", "asset_ids"):
            v_p = batch.get(k_probe)
            if isinstance(v_p, Tensor) and v_p.ndim >= 1:
                n_pre = int(v_p.shape[0])
                dev_pre = v_p.device
                break
        if n_pre is not None and n_pre > 0:
            fm8_t, vm_t = _extract_strict_batch_fm8_and_mask(batch, n_pre, dev_pre)
            aux_state_f2["_pending_causal_ctx"] = f2_causal_state.build_causal_apical_context(
                batch,
                n_a=n_pre,
                device=dev_pre,
                dtype=torch.float32,
                fm8_partition_ids=fm8_t,
                valid_mask=vm_t,
            )
        # Clear stale PC uncertainty pre-forward so skipped-bundle calls never inherit old rows!
        aux_state_f2.pop("last_f2_pc_uncertainty", None)
        try:
            res = orig_model_fwd_f2(batch, *args, **kwargs)
        finally:
            aux_state_f2.pop("_pending_causal_ctx", None)

        out_d = res[0] if (isinstance(res, tuple) and isinstance(res[0], dict)) else res
        pc_u = aux_state_f2.get("last_f2_pc_uncertainty")
        if isinstance(out_d, dict) and isinstance(pc_u, dict):
            out_d["w3f_f2_u_energy"] = pc_u["u_energy"]
            out_d["w3f_f2_d_energy_drop"] = pc_u["d_energy_drop"]
            out_d["w3f_f2_energy_init"] = pc_u["energy_init"]
            out_d["w3f_f2_energy_final"] = pc_u["energy_final"]
        return res

    setattr(model, fwd_attr_f2, _f2_model_w3f_fwd)
    restore_cbs_f2.append(lambda: setattr(model, fwd_attr_f2, orig_model_fwd_f2))

    return Wave3FF1F2Handle(
        family="F2",
        enabled=True,
        model=model,
        cfg=eff_cfg_f2,
        w3d_handle=w3d_handle,
        w3d_module=w3d_bundle,
        w3f_module=li_wrapper,
        f2_causal_state=f2_causal_state,
        aux_state=aux_state_f2,
        restore_callbacks=restore_cbs_f2,
    )


__all__ = [
    "CANONICAL_W3F_F12_FAMILIES",
    "FM8_LEGAL_CODES",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_MIN_DAY",
    "MODE_B_MIN_DAY",
    "PIECEWISE_LINEAR_QUAD_WEIGHTS_9",
    "QUANTILE_LEVELS_9",
    "RESERVE_MAX_DAY",
    "RESERVE_MIN_DAY",
    "F2CausalWindowAndContextState",
    "F2ResidualLateralInhibitionWrapper",
    "Wave3FF1F2Handle",
    "Wave3FF1UpgradeConfig",
    "Wave3FF2UpgradeConfig",
    "attach_wave3f_family_upgrade",
    "compute_f1_origin_scaled_residual_fp64",
    "compute_f1_wave3f_channel_a_loss",
    "compute_f2_pc_energy_uncertainty_fp64",
    "compute_f2_wave3f_channel_a_loss",
    "map_f2_ecd_asset_ids_safe",
    "predict_f1_wave3f_mu",
    "predict_f2_wave3f_mu",
    "reanchor_f1_quantiles_fp64",
    "reanchor_f2_quantiles_fp64",
    "validate_active_fm8_codes",
    "validate_f2_ecd_mapped_slots_strict",
    "validate_w3f_f12_family",
]
