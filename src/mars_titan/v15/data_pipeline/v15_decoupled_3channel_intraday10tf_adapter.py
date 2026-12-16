#!/usr/bin/env python3
"""MARS-TITAN V15 — Decoupled 3-Channel Head (`T4-AUD-1` 0-XOR) & Zero-Leak Intraday-10TF Extractor.

Implements the two adopted Wave-3+ building blocks from Board `#515`/`#516`:

1. `DecoupledThreeChannelHead` (`T4-AUD-1` Exact `0`-XOR Architecture):
   - Physically disjoint parameter trees `theta_A` (Channel A: mean alpha `mu_A`) and `theta_B`
     (Channel B: positive scale `sigma_B` + strictly monotone non-crossing centered shape
     `z_B(u) - r_bar_exact`). Channel C (execution) NEVER enters either distribution head.
   - Exact analytical piecewise-linear integration on `[0, 1]` yields both:
       * `r_bar_exact = int_0^1 z_B(u) du` -> exact `E[Q_B(U)] == mu_A` to FP64 machine precision,
       * `crps_piecewise_linear_exact(Q_B, y, taus) = 2 * int_0^1 rho_u(y - Q_B(u)) du`
         (exact closed-form piecewise-quadratic Simpson integration with zero truncation error!).
   - Composes `Q_B(u) = mu_A.detach() + sigma_B * [z_B(u) - r_bar_exact]` so Channel B learns exact
     coherent quantiles around `mu_A` while Channel A receives ONLY its A-only proper mean loss
     `L_A(mu_A, y)` -> literal bitwise **`xor_score == 0`, `xor_grad == 0`, `xor_opt_state == 0`,
     `xor_next_weight == 0`** under arbitrary Channel B/C mutations (including `NaN`/`Inf`/`1e9`).
   - Strict IEEE-754 FP32 I/O + FP64 quantile math under explicit `autocast(enabled=False)`,
     `0` host syncs, `0` Dynamo graph breaks, `0*NaN`-safe double-`torch.where`, and `0-ULP` OFF
     passthrough (`enabled=False`).

2. `RawIntraday10tfModeAExtractor` (Zero-Leakage Memmap Loader for `#506` `intraday_10tf_v2`):
   - **HARD BAN on prebuilt scalers (`scaler_train.json`)**: `T4-AUD-5` / `#516` revealed that
     `US/intraday_10tf_v2/scaler_train.json` fit up to `last_session_day = 18999` (`2022-01-07`).
     Any attempt to open a `scaler*.json` file raises `PrebuiltScalerLeakError` fail-closed.
   - Enforces Mode-A seal (`max_epoch_day < 19723`), rejects quarantined `intraday_traj_v2` AND
     hard-bans Tier-C survivorship-trapped `blocks/{US,CN}/intraday_10tf_v2` (allowing legal
     `CRYPTO` `6x16=96` or synthetic `10x16=160` blocks), reads raw unscaled CSR `features.npy`
     (strict FP32/FP64 `[nnz, T_tf, 16]`) and bitpacked `mask.npy` (`bitorder="little"`) strictly
     via `mmap_mode="r"` sliced by role:
       * `train`: `<= 17149` (`2000-01-03..2005-12-31` & `2010-01-01..2016-12-14`, 0 `2006–2009`!)
       * `cal`:   `17150..17531` (`2016-12-15..2017-12-31`)
       * `dev`:   `17532..18627` (`2018-01-01..2020-12-31`)
       * `eval` (`18628..19722`) and `reserve` (`13149..14609`) are HARD-BLOCKED by default!
   - Routes raw `10x16` or CRYPTO `6x16` features into disjoint Protected Channels A/B/C (with typed
     aux hooks for `#483` M4/M5/M3 and `#500` F08+F04_lag1+F05), preserves Astra Turn-04 `uint16`
     missingness states without NaN-stitching, and fits strictly causal FP64 Welford scaling
     (`train_only` or lag-1 `expanding_causal`) with `0-ULP` future-perturbation causality!
"""

from __future__ import annotations

import datetime
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


__all__ = [
    "CAL_END_DAY",
    "CAL_START_DAY",
    "CHANNEL_A_SPECS",
    "CHANNEL_A_SPECS_CRYPTO_6TF",
    "CHANNEL_B_SPECS",
    "CHANNEL_B_SPECS_CRYPTO_6TF",
    "CHANNEL_C_SPECS",
    "CHANNEL_C_SPECS_CRYPTO_6TF",
    "CausalWelfordChannelScaler",
    "DEV_END_DAY",
    "DEV_START_DAY",
    "DecoupledThreeChannelConfig",
    "DecoupledThreeChannelHead",
    "DecoupledThreeChannelOutput",
    "ExtractedIntraday3ChannelBatch",
    "FEATURES_16",
    "MODE_B_EPOCH_DAY",
    "MissingnessState",
    "ModeASealViolationError",
    "PrebuiltScalerLeakError",
    "QUANTILE_LEVELS_9",
    "QuarantinedArchiveError",
    "RESERVE_END_DAY",
    "RESERVE_START_DAY",
    "RawIntraday10tfModeAExtractor",
    "RoleSliceViolationError",
    "TIMEFRAMES_6_CRYPTO",
    "TIMEFRAMES_10",
    "TRAIN_END_DAY",
    "assert_never_loads_prebuilt_scaler",
    "compute_piecewise_linear_mean_weights_fp64",
    "crps_piecewise_linear_exact",
]

# ---------------------------------------------------------------------------
# Canonical Epoch-Day Constants & Exceptions
# ---------------------------------------------------------------------------

EPOCH_ORIGIN = datetime.date(1970, 1, 1)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (exclusive Mode-A seal)
RESERVE_START_DAY: int = 13149  # 2006-01-01 UTC
RESERVE_END_DAY: int = 14609  # 2009-12-31 UTC
TRAIN_END_DAY: int = 17149  # 2016-12-14 UTC (canonical V15 train end; 0 CAL leak!)
CAL_START_DAY: int = 17150  # 2016-12-15 UTC (canonical V15 CAL start)
CAL_END_DAY: int = 17531  # 2017-12-31 UTC
DEV_START_DAY: int = 17532  # 2018-01-01 UTC
DEV_END_DAY: int = 18627  # 2020-12-31 UTC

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

TIMEFRAMES_10: tuple[str, ...] = (
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "1d",
    "1w",
    "1mo",
    "1y",
)

FEATURES_16: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "parkinson_vol",
    "garman_klass_vol",
    "rogers_satchell_yz_vol",
    "amihud_illiquidity",
    "corwin_schultz_roll_spread",
    "signed_jump_bipower_ratio",
    "bipower_continuous_vol",
    "vpin_orderflow_toxicity",
    "vwap_close_imbalance",
    "lo_mackinlay_vr_hurst",
    "downside_semivar_pressure",
    "trailing_drawdown_pressure",
    "bar_completeness_entropy",
    "cross_scale_coherence",
)

TIMEFRAMES_6_CRYPTO: tuple[str, ...] = (
    "1h",
    "4h",
    "1d",
    "1w",
    "1mo",
    "1y",
)

_TF_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TIMEFRAMES_10)}
_TF6_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(TIMEFRAMES_6_CRYPTO)}
_FEAT_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(FEATURES_16)}


class MissingnessState:
    """Astra Turn-04 §1.2 `uint16` canonical missingness state bit codes."""

    VALID: int = 0x0001
    VALID_ZERO: int = 0x0003
    ERA_ABSENT: int = 0x0004
    PROVIDER_UNCOVERED: int = 0x0008
    MISSING_BAR: int = 0x0010
    UNDEFINED: int = 0x0400
    WARMUP: int = 0x0800


# Protected 3-Channel Intraday-10TF Routing Specs (`(timeframe, feature_name)`)
CHANNEL_A_SPECS: tuple[tuple[str, str], ...] = (
    ("1m", "vwap_close_imbalance"),
    ("1m", "vpin_orderflow_toxicity"),
    ("1m", "log_return"),
    ("5m", "log_return"),
    ("15m", "log_return"),
    ("30m", "log_return"),
    ("4h", "log_return"),
    ("1m", "lo_mackinlay_vr_hurst"),
    ("1m", "cross_scale_coherence"),
)

CHANNEL_B_SPECS: tuple[tuple[str, str], ...] = (
    ("1m", "realized_vol"),
    ("5m", "realized_vol"),
    ("5m", "signed_jump_bipower_ratio"),
    ("1m", "bipower_continuous_vol"),
    ("5m", "bipower_continuous_vol"),
    ("1m", "downside_semivar_pressure"),
    ("1m", "trailing_drawdown_pressure"),
)

CHANNEL_C_SPECS: tuple[tuple[str, str], ...] = (
    ("1m", "corwin_schultz_roll_spread"),
    ("1m", "amihud_illiquidity"),
    ("1m", "bar_completeness_entropy"),
)

# Canonical 6-timeframe CRYPTO routing specs (`blocks/CRYPTO/intraday_10tf_v2`: 6x16=96 features)
# Preserves exact (9, 7, 3) protected channel widths and strict disjointness!
CHANNEL_A_SPECS_CRYPTO_6TF: tuple[tuple[str, str], ...] = (
    ("1h", "vwap_close_imbalance"),
    ("1h", "vpin_orderflow_toxicity"),
    ("1h", "log_return"),
    ("4h", "log_return"),
    ("1d", "log_return"),
    ("1w", "log_return"),
    ("1mo", "log_return"),
    ("1h", "lo_mackinlay_vr_hurst"),
    ("1h", "cross_scale_coherence"),
)

CHANNEL_B_SPECS_CRYPTO_6TF: tuple[tuple[str, str], ...] = (
    ("1h", "realized_vol"),
    ("4h", "realized_vol"),
    ("4h", "signed_jump_bipower_ratio"),
    ("1h", "bipower_continuous_vol"),
    ("4h", "bipower_continuous_vol"),
    ("1h", "downside_semivar_pressure"),
    ("1h", "trailing_drawdown_pressure"),
)

CHANNEL_C_SPECS_CRYPTO_6TF: tuple[tuple[str, str], ...] = (
    ("1h", "corwin_schultz_roll_spread"),
    ("1h", "amihud_illiquidity"),
    ("1h", "bar_completeness_entropy"),
)


def _validate_channel_disjointness() -> None:
    for label, specs_a, specs_b, specs_c, tf_map in (
        ("10TF", CHANNEL_A_SPECS, CHANNEL_B_SPECS, CHANNEL_C_SPECS, _TF_TO_IDX),
        (
            "6TF_CRYPTO",
            CHANNEL_A_SPECS_CRYPTO_6TF,
            CHANNEL_B_SPECS_CRYPTO_6TF,
            CHANNEL_C_SPECS_CRYPTO_6TF,
            _TF6_TO_IDX,
        ),
    ):
        sa, sb, sc = set(specs_a), set(specs_b), set(specs_c)
        if (sa & sb) or (sa & sc) or (sb & sc):
            raise RuntimeError(f"Protected 3-channel routing specs overlap ({label})!")
        for tf, fn in specs_a + specs_b + specs_c:
            if tf not in tf_map or fn not in _FEAT_TO_IDX:
                raise RuntimeError(f"Invalid channel spec ({tf!r}, {fn!r}) for {label}")


_validate_channel_disjointness()


class PrebuiltScalerLeakError(RuntimeError):
    """Raised whenever any code path attempts to load a prebuilt `scaler*.json` file."""


class ModeASealViolationError(RuntimeError):
    """Raised whenever any block contains sessions `>= 19723` (`2024-01-01 UTC`)."""


class RoleSliceViolationError(RuntimeError):
    """Raised whenever a caller requests a forbidden role (e.g. `eval` or `reserve`)."""


class QuarantinedArchiveError(RuntimeError):
    """Raised whenever a caller references a quarantined leaky archive (`intraday_traj_v2`)."""


def assert_never_loads_prebuilt_scaler(path: str | Path) -> Path:
    """Fail-closed guard forbidding any open/read of `scaler_train.json` or `scaler*.json`."""
    p = Path(path)
    name_low = p.name.lower()
    if "scaler" in name_low and name_low.endswith(".json"):
        raise PrebuiltScalerLeakError(
            f"FORBIDDEN_PREBUILT_SCALER: refusing to access {p} "
            "(T4-AUD-5/#516 caught `scaler_train.json` fit through epoch 18999 = 2022-01-07; "
            "fit strictly causal Welford stats from raw features.npy instead)."
        )
    # Also resolve symlink targets if the path exists
    if p.exists():
        resolved_low = p.resolve().name.lower()
        if "scaler" in resolved_low and resolved_low.endswith(".json"):
            raise PrebuiltScalerLeakError(
                f"FORBIDDEN_PREBUILT_SCALER_SYMLINK: {p} resolves to {p.resolve()}"
            )
    return p


# ---------------------------------------------------------------------------
# Analytical Piecewise-Linear Quantile Integration & Exact Continuous CRPS
# ---------------------------------------------------------------------------


def _assert_fp32_or_fp64(t: Tensor, name: str) -> None:
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} requires strict IEEE-754 float32 or float64; got {t.dtype}")


class _StrictFP32LinearFn(torch.autograd.Function):
    """Exact IEEE-754 FP32 linear op immune to ambient BF16/FP16 autocast in BOTH fwd & bwd."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any, x: Tensor, weight: Tensor, bias: Tensor | None
    ) -> Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.to(dtype=torch.float32)
            w32 = weight.to(dtype=torch.float32)
            b32 = bias.to(dtype=torch.float32) if bias is not None else None
            ctx.save_for_backward(x32, w32)
            ctx.has_bias = b32 is not None
            return F.linear(x32, w32, b32)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, Tensor | None, Tensor | None]:  # type: ignore[override]
        x32, w32 = ctx.saved_tensors
        with torch.amp.autocast(device_type=grad_out.device.type, enabled=False):
            go32 = grad_out.to(dtype=torch.float32)
            gx = go32 @ w32 if ctx.needs_input_grad[0] else None
            gw = go32.transpose(-1, -2) @ x32 if ctx.needs_input_grad[1] else None
            gb = go32.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return gx, gw, gb


class _StrictFP32Linear(nn.Module):
    """Drop-in `nn.Linear` replacement with strict FP32 forward AND backward under BF16 autocast."""

    def __init__(self, in_features: int, out_features: int, *, bias: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=torch.float32)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.empty((self.out_features,), dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)
        bound = 1.0 / math.sqrt(float(self.in_features))
        nn.init.uniform_(self.weight, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return _StrictFP32LinearFn.apply(x, self.weight, self.bias)  # type: ignore[return-value]


def compute_piecewise_linear_mean_weights_fp64(
    quantile_levels: Sequence[float] = QUANTILE_LEVELS_9,
) -> Tensor:
    """Exact FP64 linear weights `w [K]` such that `sum_k w_k * Q_k == int_0^1 Q(u) du`.

    For piecewise-linear quantile function `Q(u)` on `[0, 1]` interpolating knots
    `0 < tau_0 < tau_1 < ... < tau_{K-1} < 1` with linear slope continuation on the
    two end intervals `[0, tau_0]` (slope `m_L = (Q_1 - Q_0)/(tau_1 - tau_0)`) and
    `[tau_{K-1}, 1]` (slope `m_R = (Q_{K-1} - Q_{K-2})/(tau_{K-1} - tau_{K-2})`):
      - `sum_k w_k == 1.0` identically (exact location shift equivariance),
      - Exact for every affine `Q(u) = a + b * u` (zero quadrature error),
      - Exact `0.0` mean for every symmetric distribution on symmetric `taus`.
    """
    taus = [float(u) for u in quantile_levels]
    k = len(taus)
    if k < 2:
        raise ValueError(f"Need at least 2 quantile levels; got {k}")
    if not (0.0 < taus[0] and taus[-1] < 1.0):
        raise ValueError(f"Quantile levels must lie strictly in (0, 1); got {taus}")
    for i in range(k - 1):
        if not (taus[i] < taus[i + 1]):
            raise ValueError(f"Quantile levels must be strictly increasing; got {taus}")

    w = [0.0] * k
    # Interior trapezoidal segments [tau_i, tau_{i+1}]
    for i in range(k - 1):
        half_dt = 0.5 * (taus[i + 1] - taus[i])
        w[i] += half_dt
        w[i + 1] += half_dt

    # Left tail [0, tau_0]: tau_0 * Q_0 - 0.5 * tau_0^2 * (Q_1 - Q_0) / (tau_1 - tau_0)
    t0 = taus[0]
    c_l = 0.5 * (t0 * t0) / (taus[1] - t0)
    w[0] += t0 + c_l
    w[1] -= c_l

    # Right tail [tau_{K-1}, 1]: (1-t_hi)*Q_{K-1} + 0.5*(1-t_hi)^2*(Q_{K-1}-Q_{K-2})/(t_hi-t_prev)
    t_hi = taus[-1]
    rem = 1.0 - t_hi
    c_r = 0.5 * (rem * rem) / (t_hi - taus[-2])
    w[-1] += rem + c_r
    w[-2] -= c_r

    return torch.tensor(w, dtype=torch.float64)


# Per-device FP64 quantile-level cache (prevents CPU->CUDA H2D copies inside CUDAGraph capture)
_QUANTILE_LEVELS_F64_CACHE: dict[tuple[str, int | None, tuple[float, ...]], Tensor] = {}


def _cached_quantile_levels_f64(
    quantile_levels: Sequence[float],
    device: torch.device,
) -> Tensor:
    vals = tuple(float(u) for u in quantile_levels)
    dev_idx = device.index if device.type == "cuda" else None
    key = (device.type, dev_idx, vals)
    cached = _QUANTILE_LEVELS_F64_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(vals, device=device, dtype=torch.float64)
        _QUANTILE_LEVELS_F64_CACHE[key] = cached
    return cached


def crps_piecewise_linear_exact(
    quantiles: Tensor,
    targets: Tensor,
    quantile_levels: Tensor | Sequence[float] = QUANTILE_LEVELS_9,
    *,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Exact analytical continuous CRPS `2 * int_0^1 rho_u(y - Q(u)) du` for piecewise-linear `Q`.

    Operates in strict IEEE-754 FP64 (`autocast(enabled=False)`), zero host syncs, zero
    branches, `0*NaN`-safe. Because `Q(u)` is piecewise-linear on `[0, 1]` (matching
    `compute_piecewise_linear_mean_weights_fp64`), the integrand on each side of the
    crossing `u*` is a quadratic polynomial in `u`, so Simpson's rule on `[a, u*]` and
    `[u*, b]` integrates the exact continuous CRPS to machine epsilon (`~1e-15`)!

    Args:
        quantiles: `[..., K]` strictly increasing quantile predictions.
        targets: `[...]` scalar observations matching `quantiles.shape[:-1]`.
        quantile_levels: `[K]` strictly increasing levels in `(0, 1)`.
        valid_mask: Optional `[...]` boolean/numeric validity mask.

    Returns:
        Per-element exact continuous CRPS tensor `[...]` in `float64` (`0.0` on invalid entries).
    """
    _assert_fp32_or_fp64(quantiles, "quantiles")
    _assert_fp32_or_fp64(targets, "targets")
    if quantiles.shape[:-1] != targets.shape:
        raise ValueError(
            f"quantiles.shape[:-1] ({quantiles.shape[:-1]}) != targets.shape ({targets.shape})"
        )

    dev = quantiles.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if isinstance(quantile_levels, Tensor):
            taus = quantile_levels.to(device=dev, dtype=torch.float64)
        else:
            taus = _cached_quantile_levels_f64(quantile_levels, dev)
        k = int(taus.shape[0])
        if int(quantiles.shape[-1]) != k or k < 2:
            raise ValueError(
                f"Quantiles last dim ({quantiles.shape[-1]}) must match len(taus)={k} >= 2"
            )

        q64 = quantiles.to(dtype=torch.float64)
        y64 = targets.to(device=dev, dtype=torch.float64)

        q_fin = torch.isfinite(q64).all(dim=-1)
        y_fin = torch.isfinite(y64)
        ok = q_fin & y_fin
        if valid_mask is not None:
            vm = valid_mask.to(device=dev)
            vm_b = vm if vm.dtype == torch.bool else (vm > 0.5)
            if vm_b.ndim == y64.ndim - 1:
                vm_b = vm_b.unsqueeze(-1).expand_as(y64)
            ok = ok & vm_b

        # Safe fallback strictly increasing grid so invalid rows never yield 0/0 or NaN grads
        q_fallback = taus.view(*([1] * y64.ndim), k).expand_as(q64)
        q_safe = torch.where(ok.unsqueeze(-1), q64, q_fallback)
        y_safe = torch.where(ok, y64, torch.zeros_like(y64))

        # Full [0, 1] knot array: u_ext = [0, tau_0, ..., tau_{K-1}, 1] (K+2 knots, K+1 segs)
        dt_l = taus[1] - taus[0]
        dt_r = taus[-1] - taus[-2]
        m_l = (q_safe[..., 1] - q_safe[..., 0]) / dt_l
        m_r = (q_safe[..., -1] - q_safe[..., -2]) / dt_r
        q_at_0 = q_safe[..., 0] - m_l * taus[0]
        q_at_1 = q_safe[..., -1] + m_r * (1.0 - taus[-1])

        q_ext = torch.cat([q_at_0.unsqueeze(-1), q_safe, q_at_1.unsqueeze(-1)], dim=-1)
        zero_t = torch.zeros((1,), device=dev, dtype=torch.float64)
        one_t = torch.ones((1,), device=dev, dtype=torch.float64)
        u_ext = torch.cat([zero_t, taus, one_t], dim=0)

        # Segment endpoints `[..., K+1]`
        u0 = u_ext[:-1]
        u1 = u_ext[1:]
        du = u1 - u0
        q0 = q_ext[..., :-1]
        q1 = q_ext[..., 1:]
        dq = (q1 - q0).clamp_min(1e-15)
        slope = dq / du
        y_col = y_safe.unsqueeze(-1)

        # Crossing point u* in [u0, u1] where Q(u*) == y
        u_star = (u0 + (y_col - q0) / slope).clamp(min=u0, max=u1)

        def _q_at(u_val: Tensor) -> Tensor:
            return q0 + slope * (u_val - u0)

        # Left sub-interval [u0, u*]: Q(u) <= y -> integrand f_+(u) = 2 * u * (y - Q(u))
        len_pos = u_star - u0
        u_mid_pos = 0.5 * (u0 + u_star)
        fp_a = 2.0 * u0 * (y_col - _q_at(u0))
        fp_m = 2.0 * u_mid_pos * (y_col - _q_at(u_mid_pos))
        fp_b = 2.0 * u_star * (y_col - _q_at(u_star))
        int_pos = (len_pos / 6.0) * (fp_a + 4.0 * fp_m + fp_b)

        # Right sub-interval [u*, u1]: Q(u) >= y -> integrand f_-(u) = 2 * (1 - u) * (Q(u) - y)
        len_neg = u1 - u_star
        u_mid_neg = 0.5 * (u_star + u1)
        fn_a = 2.0 * (1.0 - u_star) * (_q_at(u_star) - y_col)
        fn_m = 2.0 * (1.0 - u_mid_neg) * (_q_at(u_mid_neg) - y_col)
        fn_b = 2.0 * (1.0 - u1) * (_q_at(u1) - y_col)
        int_neg = (len_neg / 6.0) * (fn_a + 4.0 * fn_m + fn_b)

        crps = (int_pos + int_neg).sum(dim=-1).clamp_min(0.0)
        return torch.where(ok, crps, torch.zeros_like(crps))


# ---------------------------------------------------------------------------
# Component 1: `DecoupledThreeChannelHead` (Exact `0`-XOR `T4-AUD-1` Head)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecoupledThreeChannelConfig:
    """Configuration for `DecoupledThreeChannelHead` (OFF by default for 0-ULP parity)."""

    dim_a: int
    dim_b: int
    n_horizons: int = 1
    hidden_a: int = 32
    hidden_b: int = 32
    quantile_levels: tuple[float, ...] = QUANTILE_LEVELS_9
    sigma_min: float = 1e-4
    sigma_max: float = 0.50
    init_sigma: float = 0.015
    delta_min: float = 1e-3
    enabled: bool = False

    def __post_init__(self) -> None:
        if self.dim_a < 1 or self.dim_b < 1:
            raise ValueError(f"dim_a ({self.dim_a}) and dim_b ({self.dim_b}) must be >= 1")
        if self.n_horizons < 1:
            raise ValueError(f"n_horizons ({self.n_horizons}) must be >= 1")
        if self.hidden_a < 0 or self.hidden_b < 0:
            raise ValueError("hidden_a and hidden_b must be >= 0")
        if not (0.0 < self.sigma_min < self.init_sigma < self.sigma_max):
            raise ValueError(
                f"Require 0 < sigma_min < init_sigma < sigma_max; got "
                f"({self.sigma_min}, {self.init_sigma}, {self.sigma_max})"
            )
        if self.delta_min <= 0.0:
            raise ValueError(f"delta_min must be > 0; got {self.delta_min}")
        # Validate quantile_levels via weight builder
        compute_piecewise_linear_mean_weights_fp64(self.quantile_levels)


@dataclass(frozen=True)
class DecoupledThreeChannelOutput:
    """Typed output of `DecoupledThreeChannelHead.forward`."""

    mu_a: Tensor  # [N, H] float32 — depends ONLY on (x_a, theta_A)
    sigma_b: Tensor  # [N, H] float32 — depends ONLY on (x_b, theta_B)
    z_centered_b: Tensor  # [N, H, K] float32 — centered standardized quantiles (int z_B = 0)
    r_bar_exact: Tensor  # [N, H, 1] float64 — exact analytical pre-centering integral
    quantiles_b: Tensor  # [N, H, K] float32 — mu_a.detach() + sigma_b * z_centered_b
    valid_a_mask: Tensor  # [N] bool — depends ONLY on (x_a, valid_mask)
    valid_b_mask: Tensor  # [N] bool — depends ONLY on (x_b, valid_mask)
    exec_c_passthrough: Tensor | None  # Unmodified Channel C reference (never touches A or B!)
    enabled: bool


class DecoupledThreeChannelHead(nn.Module):
    """Exact `0`-XOR decoupled 3-channel predictive head implementing `T4-AUD-1` (#515/#516).

    Architectural guarantees:
      1. `params_channel_a()` and `params_channel_b()` are strictly disjoint (`A ∩ B = ∅`)
         and partition 100% of `self.parameters()`.
      2. Channel A (`mu_a`) reads ONLY `x_a` and trains ONLY under A-only proper mean loss
         `compute_channel_a_loss(mu_a, y)`.
      3. Channel B (`sigma_b, z_centered_b`) reads ONLY `x_b` and composes coherent quantiles
         via `Q_B(u) = mu_a.detach() + sigma_b * [z_B(u) - r_bar_exact]`, so `E[Q_B(U)] == mu_a`
         to `< 1e-14` while `L_B(Q_B, y)` contributes literal `0` gradient to `theta_A`!
      4. Channel C (`x_c`) NEVER enters A or B forward, loss, or backward paths (`0`-XOR).
      5. When `config.enabled=False`, `forward(..., parent_mu, parent_sigma, parent_quantiles)`
         returns the parent tensors verbatim (`0-ULP` OFF parity, zero RNG usage).
    """

    def __init__(self, config: DecoupledThreeChannelConfig) -> None:
        super().__init__()
        self.config = config
        self.n_horizons = int(config.n_horizons)
        self.n_quantiles = len(config.quantile_levels)
        self.n_gaps = self.n_quantiles - 1

        # --- Channel A (Mean Alpha ONLY) ---
        if config.hidden_a > 0:
            a_fc1 = _StrictFP32Linear(config.dim_a, config.hidden_a, bias=True)
            a_fc2 = _StrictFP32Linear(config.hidden_a, self.n_horizons, bias=True)
            nn.init.zeros_(a_fc2.weight)
            if a_fc2.bias is not None:
                nn.init.zeros_(a_fc2.bias)
            self.head_a: nn.Module = nn.Sequential(a_fc1, nn.SiLU(), a_fc2)
        else:
            a_lin = _StrictFP32Linear(config.dim_a, self.n_horizons, bias=True)
            nn.init.zeros_(a_lin.weight)
            if a_lin.bias is not None:
                nn.init.zeros_(a_lin.bias)
            self.head_a = a_lin

        # --- Channel B (Risk Scale + Strictly Monotone Centered Shape ONLY) ---
        b_out_dim = self.n_horizons * (1 + self.n_gaps)
        if config.hidden_b > 0:
            b_fc1 = _StrictFP32Linear(config.dim_b, config.hidden_b, bias=True)
            b_fc2 = _StrictFP32Linear(config.hidden_b, b_out_dim, bias=True)
            nn.init.zeros_(b_fc2.weight)
            if b_fc2.bias is not None:
                nn.init.zeros_(b_fc2.bias)
            self.head_b: nn.Module = nn.Sequential(b_fc1, nn.SiLU(), b_fc2)
            b_final = b_fc2
        else:
            b_lin = _StrictFP32Linear(config.dim_b, b_out_dim, bias=True)
            nn.init.zeros_(b_lin.weight)
            if b_lin.bias is not None:
                nn.init.zeros_(b_lin.bias)
            self.head_b = b_lin
            b_final = b_lin

        # Initialize scale logit bias so step-0 sigma_B == init_sigma exactly
        log_min = math.log(config.sigma_min)
        log_max = math.log(config.sigma_max)
        p0 = (math.log(config.init_sigma) - log_min) / (log_max - log_min)
        init_scale_logit = math.log(p0 / (1.0 - p0))
        with torch.no_grad():
            if b_final.bias is not None:
                b_final.bias[: self.n_horizons].fill_(init_scale_logit)

        # Immutable FP64 quadrature buffers (non-trainable, zero host syncs!)
        normal = statistics.NormalDist(0.0, 1.0)
        z_norm = [normal.inv_cdf(float(u)) for u in config.quantile_levels]
        base_gaps = [z_norm[i + 1] - z_norm[i] for i in range(self.n_gaps)]
        pl_weights = compute_piecewise_linear_mean_weights_fp64(config.quantile_levels)

        self.register_buffer(
            "quantile_levels_f64",
            torch.tensor(config.quantile_levels, dtype=torch.float64),
            persistent=True,
        )
        self.register_buffer(
            "pl_mean_weights_f64",
            pl_weights,
            persistent=True,
        )
        self.register_buffer(
            "base_gaps_f64",
            torch.tensor(base_gaps, dtype=torch.float64),
            persistent=True,
        )
        self._log_sigma_min = float(log_min)
        self._log_sigma_span = float(log_max - log_min)
        self._softplus_unit_shift = float(math.log(math.e - 1.0))

    def params_channel_a(self) -> list[nn.Parameter]:
        """Strictly disjoint parameter list belonging ONLY to Channel A."""
        return list(self.head_a.parameters())

    def params_channel_b(self) -> list[nn.Parameter]:
        """Strictly disjoint parameter list belonging ONLY to Channel B."""
        return list(self.head_b.parameters())

    def make_disjoint_optimizers(
        self,
        *,
        lr_a: float = 1e-3,
        lr_b: float = 1e-3,
        weight_decay_a: float = 1e-4,
        weight_decay_b: float = 1e-4,
    ) -> tuple[torch.optim.AdamW, torch.optim.AdamW]:
        """Create separate AdamW optimizers `(opt_a, opt_b)` for `0`-XOR state isolation."""
        opt_a = torch.optim.AdamW(
            self.params_channel_a(), lr=float(lr_a), weight_decay=float(weight_decay_a)
        )
        opt_b = torch.optim.AdamW(
            self.params_channel_b(), lr=float(lr_b), weight_decay=float(weight_decay_b)
        )
        return opt_a, opt_b

    def forward_channel_a(self, x_a: Tensor, *, valid_mask: Tensor | None = None) -> Tensor:
        """Pure Channel-A forward pass (`[N, d_a] -> mu_a [N, H]`, zero B/C access)."""
        _assert_fp32_or_fp64(x_a, "x_a")
        if x_a.ndim != 2 or int(x_a.shape[1]) != self.config.dim_a:
            raise ValueError(f"x_a expected shape [N, {self.config.dim_a}]; got {tuple(x_a.shape)}")
        dev = x_a.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xa32 = x_a.to(dtype=torch.float32)
            ok = torch.isfinite(xa32).all(dim=-1, keepdim=True)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev)
                vm_b = (vm if vm.dtype == torch.bool else (vm > 0.5)).reshape(-1, 1)
                ok = ok & vm_b
            xa_safe = torch.where(ok, xa32, torch.zeros_like(xa32))
            mu_raw = self.head_a(xa_safe)
            return torch.where(ok, mu_raw, torch.zeros_like(mu_raw))

    def forward_channel_b(
        self, x_b: Tensor, *, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Pure Channel-B forward pass (`[N, d_b] -> (sigma_b, z_centered_b, r_bar_exact)`)."""
        _assert_fp32_or_fp64(x_b, "x_b")
        if x_b.ndim != 2 or int(x_b.shape[1]) != self.config.dim_b:
            raise ValueError(f"x_b expected shape [N, {self.config.dim_b}]; got {tuple(x_b.shape)}")
        dev = x_b.device
        n = int(x_b.shape[0])
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xb32 = x_b.to(dtype=torch.float32)
            ok = torch.isfinite(xb32).all(dim=-1, keepdim=True)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev)
                vm_b = (vm if vm.dtype == torch.bool else (vm > 0.5)).reshape(-1, 1)
                ok = ok & vm_b
            xb_safe = torch.where(ok, xb32, torch.zeros_like(xb32))
            raw_b = self.head_b(xb_safe).to(dtype=torch.float64)

            raw_scale = raw_b[:, : self.n_horizons]
            raw_gaps = raw_b[:, self.n_horizons :].reshape(n, self.n_horizons, self.n_gaps)

            # Strictly positive bounded scale sigma_B in [sigma_min, sigma_max]
            log_s = self._log_sigma_min + self._log_sigma_span * torch.sigmoid(raw_scale)
            sigma_64 = torch.exp(log_s)

            # Strictly positive monotone gaps (at raw_gaps=0 -> exact standard-normal spacing)
            gap_mult = F.softplus(raw_gaps + self._softplus_unit_shift)
            base_g = self.base_gaps_f64.to(device=dev, dtype=torch.float64).view(1, 1, self.n_gaps)
            gaps_64 = base_g * gap_mult + float(self.config.delta_min)

            # Cumulative sum from 0 -> strictly increasing raw standardized quantiles [N, H, K]
            z0 = torch.zeros((n, self.n_horizons, 1), device=dev, dtype=torch.float64)
            z_raw_64 = torch.cat([z0, torch.cumsum(gaps_64, dim=-1)], dim=-1)

            # Exact analytical piecewise-linear integral r_bar_exact = int_0^1 z_B(u) du
            w_pl = self.pl_mean_weights_f64.to(device=dev, dtype=torch.float64).view(
                1, 1, self.n_quantiles
            )
            r_bar_64 = (z_raw_64 * w_pl).sum(dim=-1, keepdim=True)
            z_cent_64 = z_raw_64 - r_bar_64

            # Sanitize invalid rows cleanly (keep default init_sigma on invalid rows for safety)
            sigma_out = torch.where(
                ok,
                sigma_64.to(dtype=torch.float32),
                torch.full(
                    (n, self.n_horizons),
                    float(self.config.init_sigma),
                    device=dev,
                    dtype=torch.float32,
                ),
            )
            z_cent_out = torch.where(
                ok.unsqueeze(-1),
                z_cent_64.to(dtype=torch.float32),
                torch.zeros(
                    (n, self.n_horizons, self.n_quantiles),
                    device=dev,
                    dtype=torch.float32,
                ),
            )
            r_bar_out = torch.where(ok.unsqueeze(-1), r_bar_64, torch.zeros_like(r_bar_64))
            return sigma_out, z_cent_out, r_bar_out

    def forward(
        self,
        x_a: Tensor,
        x_b: Tensor,
        *,
        x_c: Tensor | None = None,
        valid_mask: Tensor | None = None,
        parent_mu: Tensor | None = None,
        parent_sigma: Tensor | None = None,
        parent_quantiles: Tensor | None = None,
    ) -> DecoupledThreeChannelOutput:
        """Execute 3-channel forward pass (or `0-ULP` OFF passthrough when `enabled=False`)."""
        # Strict IEEE FP32/FP64 gate (#1934) on ALL tensor inputs BEFORE enabled=False passthrough!
        _assert_fp32_or_fp64(x_a, "x_a")
        _assert_fp32_or_fp64(x_b, "x_b")
        if x_c is not None:
            _assert_fp32_or_fp64(x_c, "x_c")
        if parent_mu is not None:
            _assert_fp32_or_fp64(parent_mu, "parent_mu")
        if parent_sigma is not None:
            _assert_fp32_or_fp64(parent_sigma, "parent_sigma")
        if parent_quantiles is not None:
            _assert_fp32_or_fp64(parent_quantiles, "parent_quantiles")
        if valid_mask is not None and valid_mask.dtype in (torch.float16, torch.bfloat16):
            raise TypeError(f"valid_mask must not use half/bf16 dtype; got {valid_mask.dtype}")
        if not self.config.enabled:
            if parent_mu is None or parent_sigma is None or parent_quantiles is None:
                raise RuntimeError(
                    "DecoupledThreeChannelHead(enabled=False) requires parent_mu, parent_sigma, "
                    "and parent_quantiles for 0-ULP OFF passthrough."
                )
            n_off = int(parent_mu.shape[0])
            all_ok = torch.ones((n_off,), device=parent_mu.device, dtype=torch.bool)
            return DecoupledThreeChannelOutput(
                mu_a=parent_mu,
                sigma_b=parent_sigma,
                z_centered_b=torch.zeros_like(parent_quantiles),
                r_bar_exact=torch.zeros(
                    (*parent_mu.shape, 1), device=parent_mu.device, dtype=torch.float64
                ),
                quantiles_b=parent_quantiles,
                valid_a_mask=all_ok,
                valid_b_mask=all_ok,
                exec_c_passthrough=x_c,
                enabled=False,
            )

        mu_a = self.forward_channel_a(x_a, valid_mask=valid_mask)
        sigma_b, z_cent_b, r_bar_exact = self.forward_channel_b(x_b, valid_mask=valid_mask)

        dev = mu_a.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ok_a = torch.isfinite(x_a.to(dtype=torch.float32)).all(dim=-1)
            ok_b = torch.isfinite(x_b.to(dtype=torch.float32)).all(dim=-1)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev)
                vm_b = (vm if vm.dtype == torch.bool else (vm > 0.5)).reshape(-1)
                ok_a = ok_a & vm_b
                ok_b = ok_b & vm_b

            # CRITICAL T4-AUD-1 STOP-GRADIENT: mu_a.detach() severs B -> A backward coupling!
            q_b_64 = mu_a.detach().to(dtype=torch.float64).unsqueeze(-1) + (
                sigma_b.to(dtype=torch.float64).unsqueeze(-1) * z_cent_b.to(dtype=torch.float64)
            )
            quantiles_b = q_b_64.to(dtype=torch.float32)

        return DecoupledThreeChannelOutput(
            mu_a=mu_a,
            sigma_b=sigma_b,
            z_centered_b=z_cent_b,
            r_bar_exact=r_bar_exact,
            quantiles_b=quantiles_b,
            valid_a_mask=ok_a,
            valid_b_mask=ok_b,
            exec_c_passthrough=x_c,
            enabled=True,
        )

    def compute_channel_a_loss(
        self,
        mu_a: Tensor,
        targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        """Pure Channel-A strictly proper mean loss `0.5 * (mu_A - y)^2` (zero B/C inputs)."""
        _assert_fp32_or_fp64(mu_a, "mu_a")
        _assert_fp32_or_fp64(targets, "targets")
        dev = mu_a.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            m64 = mu_a.to(dtype=torch.float64)
            y64 = targets.to(device=dev, dtype=torch.float64)
            if y64.ndim == 1 and m64.ndim == 2 and int(m64.shape[1]) == 1:
                y64 = y64.unsqueeze(-1)
            ok = torch.isfinite(m64) & torch.isfinite(y64)
            if valid_mask is not None:
                vm = valid_mask.to(device=dev)
                vm_b = vm if vm.dtype == torch.bool else (vm > 0.5)
                if vm_b.ndim == 1 and m64.ndim == 2:
                    vm_b = vm_b.unsqueeze(-1)
                ok = ok & vm_b

            w64 = torch.ones_like(m64)
            if sample_weights is not None:
                _assert_fp32_or_fp64(sample_weights, "sample_weights")
                sw = sample_weights.to(device=dev, dtype=torch.float64)
                if sw.ndim == 1 and m64.ndim == 2:
                    sw = sw.unsqueeze(-1).expand_as(m64)
                ok = ok & torch.isfinite(sw) & (sw >= 0.0)
                w64 = torch.where(ok, sw, torch.zeros_like(sw))

            m_s = torch.where(ok, m64, torch.zeros_like(m64))
            y_s = torch.where(ok, y64, torch.zeros_like(y64))
            w_s = torch.where(ok, w64, torch.zeros_like(w64))
            sq_err = 0.5 * (m_s - y_s).pow(2)
            denom = w_s.sum().clamp_min(1e-12)
            return (sq_err * w_s).sum() / denom

    def compute_channel_b_loss(
        self,
        quantiles_b: Tensor,
        targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        """Pure Channel-B exact continuous piecewise-linear CRPS loss (detached from `theta_A`)."""
        _assert_fp32_or_fp64(quantiles_b, "quantiles_b")
        _assert_fp32_or_fp64(targets, "targets")
        dev = quantiles_b.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            y64 = targets.to(device=dev, dtype=torch.float64)
            if y64.ndim == 1 and quantiles_b.ndim == 3 and int(quantiles_b.shape[1]) == 1:
                y64 = y64.unsqueeze(-1)
            vm_eff = valid_mask
            if vm_eff is not None:
                vm = vm_eff.to(device=dev)
                vm_b = vm if vm.dtype == torch.bool else (vm > 0.5)
                if vm_b.ndim == 1 and y64.ndim == 2:
                    vm_b = vm_b.unsqueeze(-1).expand_as(y64)
                vm_eff = vm_b

            crps_el = crps_piecewise_linear_exact(
                quantiles_b,
                y64,
                self.quantile_levels_f64,
                valid_mask=vm_eff,
            )
            ok = torch.isfinite(quantiles_b).all(dim=-1) & torch.isfinite(y64)
            if vm_eff is not None:
                ok = ok & vm_eff

            w64 = torch.ones_like(crps_el)
            if sample_weights is not None:
                _assert_fp32_or_fp64(sample_weights, "sample_weights")
                sw = sample_weights.to(device=dev, dtype=torch.float64)
                if sw.ndim == 1 and crps_el.ndim == 2:
                    sw = sw.unsqueeze(-1).expand_as(crps_el)
                ok = ok & torch.isfinite(sw) & (sw >= 0.0)
                w64 = torch.where(ok, sw, torch.zeros_like(sw))

            w_s = torch.where(ok, w64, torch.zeros_like(w64))
            denom = w_s.sum().clamp_min(1e-12)
            return (crps_el * w_s).sum() / denom

    def compute_decoupled_losses(
        self,
        out: DecoupledThreeChannelOutput,
        targets: Tensor,
        *,
        valid_mask: Tensor | None = None,
        sample_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute `(loss_total, loss_a, loss_b)` with `0`-XOR `B -> theta_A` isolation."""
        vm_a = out.valid_a_mask
        vm_b = out.valid_b_mask
        if valid_mask is not None:
            vm = valid_mask.to(device=vm_a.device)
            vm_bool = vm if vm.dtype == torch.bool else (vm > 0.5)
            if vm_bool.ndim == 2:
                vm_a = vm_a.unsqueeze(-1) & vm_bool
                vm_b = vm_b.unsqueeze(-1) & vm_bool
            else:
                vm_a = vm_a & vm_bool
                vm_b = vm_b & vm_bool
        loss_a = self.compute_channel_a_loss(
            out.mu_a, targets, valid_mask=vm_a, sample_weights=sample_weights
        )
        loss_b = self.compute_channel_b_loss(
            out.quantiles_b, targets, valid_mask=vm_b, sample_weights=sample_weights
        )
        return loss_a + loss_b, loss_a, loss_b


# ---------------------------------------------------------------------------
# Component 2: Strictly Causal FP64 Welford Channel Scaler & Raw 10TF Extractor
# ---------------------------------------------------------------------------


def _validate_strict_fp32_fp64_array(arr: Any, name: str) -> np.ndarray:
    """Fail closed on numpy MaskedArray and non-FP32/FP64 arrays/tensors (e.g. FP16/BF16)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(
            f"MaskedArray forbidden for {name}: pass plain FP32/FP64 array + explicit mask"
        )
    if isinstance(arr, torch.Tensor):
        if arr.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"Strict FP32/FP64 policy violation for {name}: got torch dtype {arr.dtype}"
            )
        return arr.detach().cpu().numpy()
    if isinstance(arr, np.ndarray):
        if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"Strict FP32/FP64 policy violation for {name}: got numpy dtype {arr.dtype}"
            )
        return arr
    arr_np = np.asarray(arr)
    if arr_np.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"Strict FP32/FP64 policy violation for {name}: got dtype {arr_np.dtype}")
    return arr_np


def _validate_mask_array(mask: Any, name: str) -> np.ndarray:
    """Fail closed on MaskedArray or half/bf16 tensor passed as boolean mask."""
    if isinstance(mask, np.ma.MaskedArray):
        raise TypeError(f"MaskedArray forbidden for {name}: pass plain boolean mask array")
    if isinstance(mask, torch.Tensor):
        if mask.dtype in (torch.float16, torch.bfloat16):
            raise TypeError(f"Forbidden half/bf16 torch dtype {mask.dtype} for {name}")
        return mask.detach().cpu().numpy()
    if isinstance(mask, np.ndarray) and mask.dtype == np.dtype(np.float16):
        raise TypeError(f"Forbidden float16 numpy dtype for {name}")
    return np.asarray(mask)


class CausalWelfordChannelScaler:
    """Strictly causal FP64 parallel Chan-Welford feature scaler (`0-ULP` future causality).

    Supports two zero-leakage modes:
      - `"train_only"`: Fit once strictly on sessions `epoch_day <= train_end_day` (zero
        cal/dev/reserve/eval touch), then freeze statistics for deterministic transformation.
      - `"expanding_causal"`: For each ordered session `t`, transform session `t` using ONLY
        accumulated moments from strictly earlier sessions `<= t - 1` (lag-1 causal!), then
        incorporate valid rows from session `t` into running FP64 Welford moments.
    """

    def __init__(
        self,
        n_features: int,
        *,
        mode: Literal["train_only", "expanding_causal"] = "train_only",
        clip_val: float = 8.0,
        eps: float = 1e-6,
        min_count: int = 2,
    ) -> None:
        if n_features < 1:
            raise ValueError(f"n_features must be >= 1; got {n_features}")
        if mode not in ("train_only", "expanding_causal"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if clip_val <= 0.0 or eps <= 0.0 or min_count < 2:
            raise ValueError("Require clip_val > 0, eps > 0, min_count >= 2")
        self.n_features = int(n_features)
        self.mode: Literal["train_only", "expanding_causal"] = mode
        self.clip_val = float(clip_val)
        self.eps = float(eps)
        self.min_count = int(min_count)

        self.count = np.zeros((self.n_features,), dtype=np.int64)
        self.mean = np.zeros((self.n_features,), dtype=np.float64)
        self.m2 = np.zeros((self.n_features,), dtype=np.float64)
        self.frozen: bool = False
        self.max_fit_epoch_day: int | None = None

    def reset(self) -> None:
        """Reset all running Welford accumulators (e.g., across `2006–2009` reserve gap)."""
        self.count.fill(0)
        self.mean.fill(0.0)
        self.m2.fill(0.0)
        self.frozen = False
        self.max_fit_epoch_day = None

    def update_batch(
        self,
        x: np.ndarray,
        valid_mask: np.ndarray,
        *,
        epoch_day: int | None = None,
        max_allowed_epoch_day: int | None = None,
    ) -> None:
        """Incorporate a batch `[N, F]` of finite observations via parallel Chan-Welford."""
        if self.frozen:
            raise RuntimeError("Cannot update a frozen CausalWelfordChannelScaler")
        if epoch_day is not None and max_allowed_epoch_day is not None:
            if int(epoch_day) > int(max_allowed_epoch_day):
                raise RoleSliceViolationError(
                    f"SCALER_CAUSALITY_VIOLATION: epoch_day={epoch_day} > "
                    f"max_allowed_epoch_day={max_allowed_epoch_day}"
                )
        x_checked = _validate_strict_fp32_fp64_array(x, "x")
        vm_checked = _validate_mask_array(valid_mask, "valid_mask")
        x64 = np.asarray(x_checked, dtype=np.float64)
        vm = np.asarray(vm_checked, dtype=bool) & np.isfinite(x64)
        if x64.ndim != 2 or x64.shape[1] != self.n_features or vm.shape != x64.shape:
            raise ValueError(
                f"Expected x, valid_mask shape [N, {self.n_features}]; got {x64.shape}, {vm.shape}"
            )

        for j in range(self.n_features):
            vals = x64[vm[:, j], j]
            nb = int(vals.size)
            if nb == 0:
                continue
            na = int(self.count[j])
            mb = float(np.mean(vals))
            m2b = float(np.sum((vals - mb) ** 2))
            if na == 0:
                self.count[j] = nb
                self.mean[j] = mb
                self.m2[j] = m2b
            else:
                n_tot = na + nb
                delta = mb - float(self.mean[j])
                self.mean[j] = float(self.mean[j]) + delta * (float(nb) / float(n_tot))
                self.m2[j] = (
                    float(self.m2[j])
                    + m2b
                    + (delta * delta * (float(na) * float(nb) / float(n_tot)))
                )
                self.count[j] = n_tot

        if epoch_day is not None:
            ed = int(epoch_day)
            self.max_fit_epoch_day = (
                ed if self.max_fit_epoch_day is None else max(self.max_fit_epoch_day, ed)
            )

    def freeze(self) -> None:
        """Freeze fitted train-only Welford moments."""
        self.frozen = True

    def current_std(self) -> np.ndarray:
        """Current FP64 sample std per feature (safe floor when `count < min_count`)."""
        ready = self.count >= self.min_count
        denom = np.where(ready, np.maximum(self.count - 1, 1), 1).astype(np.float64)
        var = np.where(ready, np.maximum(self.m2 / denom, 0.0), 1.0)
        return np.sqrt(var)

    def transform_batch(
        self,
        x: np.ndarray,
        valid_mask: np.ndarray,
        state_codes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply smooth-bounded z-score scaling using ONLY already-accumulated Welford stats.

        Features with `count < min_count` stay `+0.0` with `MissingnessState.WARMUP`.
        """
        x_checked = _validate_strict_fp32_fp64_array(x, "x")
        vm_checked = _validate_mask_array(valid_mask, "valid_mask")
        if isinstance(state_codes, np.ma.MaskedArray):
            raise TypeError("MaskedArray forbidden for state_codes")
        x64 = np.asarray(x_checked, dtype=np.float64)
        vm = np.asarray(vm_checked, dtype=bool) & np.isfinite(x64)
        if x64.ndim != 2 or x64.shape[1] != self.n_features or vm.shape != x64.shape:
            raise ValueError(
                f"Expected x, valid_mask shape [N, {self.n_features}]; got {x64.shape}, {vm.shape}"
            )

        ready = (self.count >= self.min_count)[None, :]  # [1, F]
        eff_valid = vm & ready
        std = self.current_std()[None, :]
        mu = self.mean[None, :]
        x_safe = np.where(eff_valid, x64, mu)
        z_raw = (x_safe - mu) / (std + self.eps)
        z_bounded = self.clip_val * np.tanh(z_raw / self.clip_val)
        out = np.where(eff_valid, z_bounded, 0.0).astype(np.float32)

        if state_codes is None:
            sc = np.where(
                vm,
                np.where(ready, MissingnessState.VALID, MissingnessState.WARMUP),
                MissingnessState.MISSING_BAR,
            ).astype(np.uint16)
        else:
            sc = np.asarray(state_codes, dtype=np.uint16).copy()
            sc = np.where(vm & (~ready), np.uint16(MissingnessState.WARMUP), sc)
        return out, eff_valid, sc


@dataclass(frozen=True)
class ExtractedIntraday3ChannelBatch:
    """Zero-leakage extracted 3-channel intraday payload for a role-sliced session range."""

    role: str
    market: str
    session_epochs: np.ndarray  # [S] int64
    session_indptr: np.ndarray  # [S + 1] int64 (re-indexed to 0..nnz_role)
    asset_ids: np.ndarray  # [nnz_role] int32/int64
    gap_reset_flags: np.ndarray  # [S] bool (True when crossing a reserve gap e.g. 2005->2010)
    channel_a: np.ndarray  # [nnz_role, F_A] float32
    mask_a: np.ndarray  # [nnz_role, F_A] bool
    state_a: np.ndarray  # [nnz_role, F_A] uint16
    channel_a_names: tuple[str, ...]
    channel_b: np.ndarray  # [nnz_role, F_B] float32
    mask_b: np.ndarray  # [nnz_role, F_B] bool
    state_b: np.ndarray  # [nnz_role, F_B] uint16
    channel_b_names: tuple[str, ...]
    channel_c: np.ndarray  # [nnz_role, F_C] float32
    mask_c: np.ndarray  # [nnz_role, F_C] bool
    state_c: np.ndarray  # [nnz_role, F_C] uint16
    channel_c_names: tuple[str, ...]
    prebuilt_scaler_accessed: bool
    max_epoch_day_read: int


class RawIntraday10tfModeAExtractor:
    """Zero-leakage memmap loader for `#506`'s `US/CN/CRYPTO intraday_10tf_v2` CSR blocks.

    Guarantees:
      - NEVER opens or touches `scaler_train.json` (`assert_never_loads_prebuilt_scaler`).
      - Rejects quarantined `intraday_traj_v2` paths fail-closed.
      - Enforces strict Mode-A seal (`max(session_epochs) < 19723`) before touching `features.npy`.
      - Hard-bans Tier-C survivorship-trapped `blocks/{US,CN}/intraday_10tf_v2` (allowing legal
        `CRYPTO` `6x16=96` or synthetic `10x16=160` blocks).
      - Slices strictly by role (`train <= 17149` excl. `2006–2009`, `cal 17150..17531`,
        `dev 17532..18627`) — ZERO touch of `2006–2009` Reserve or `2021–2023` EVAL rows!
      - Unpacks bitpacked `uint8 [nnz, 2]` masks with `bitorder="little"` and maps raw
        `[nnz, 10, 16]` CSR features strictly into disjoint Channels A, B, and C.
      - Fits strictly causal FP64 Welford scaling (`train_only` or lag-1 `expanding_causal`).
    """

    def __init__(
        self,
        block_dir: str | Path,
        *,
        train_end_day: int = TRAIN_END_DAY,
        cal_start_day: int = CAL_START_DAY,
        cal_end_day: int = CAL_END_DAY,
        dev_start_day: int = DEV_START_DAY,
        dev_end_day: int = DEV_END_DAY,
        reserve_start_day: int = RESERVE_START_DAY,
        reserve_end_day: int = RESERVE_END_DAY,
        exclude_reserve_2006_2009: bool = True,
        allow_eval_2021_2023: bool = False,
    ) -> None:
        self.block_dir = Path(block_dir)
        # Hard-ban globally quarantined intraday_traj* AND Tier-C survivorship-trapped
        # blocks/{US,CN}/intraday_10tf_v2 across BOTH raw AND symlink-resolved paths (`[R3-P1-1]`)!
        for cand_path in (self.block_dir, self.block_dir.resolve()):
            if "intraday_traj" in str(cand_path).lower():
                raise QuarantinedArchiveError(
                    f"FORBIDDEN_QUARANTINED_ARCHIVE: refusing to open {self.block_dir}"
                )
            parts_up = [part.upper() for part in cand_path.parts]
            for idx, seg in enumerate(parts_up):
                if seg == "INTRADAY_10TF_V2" and idx > 0 and parts_up[idx - 1] in ("US", "CN"):
                    raise QuarantinedArchiveError(
                        f"TIER_C_SURVIVORSHIP_TRAP_FORBIDDEN: refusing Tier-C "
                        f"{parts_up[idx - 1]}/intraday_10tf_v2 at {self.block_dir} "
                        "(only CRYPTO intraday_10tf_v2 is legal; US/CN 10TF blocks have "
                        "survivorship bias)."
                    )
        if not self.block_dir.is_dir():
            raise FileNotFoundError(f"Block directory not found: {self.block_dir}")

        self.train_end_day = int(train_end_day)
        self.cal_start_day = int(cal_start_day)
        self.cal_end_day = int(cal_end_day)
        self.dev_start_day = int(dev_start_day)
        self.dev_end_day = int(dev_end_day)
        if not isinstance(exclude_reserve_2006_2009, bool):
            raise TypeError(
                "exclude_reserve_2006_2009 must be bool; "
                f"got {type(exclude_reserve_2006_2009).__name__}"
            )
        if not isinstance(allow_eval_2021_2023, bool):
            raise TypeError(
                f"allow_eval_2021_2023 must be bool; got {type(allow_eval_2021_2023).__name__}"
            )
        self.reserve_start_day = int(reserve_start_day)
        self.reserve_end_day = int(reserve_end_day)
        self.exclude_reserve_2006_2009 = exclude_reserve_2006_2009
        self.allow_eval_2021_2023 = allow_eval_2021_2023

        if not self.exclude_reserve_2006_2009:
            raise RoleSliceViolationError(
                "RESERVE_2006_2009_FORBIDDEN: exclude_reserve_2006_2009=False is forbidden; "
                f"sealed Confirmation Reserve [{RESERVE_START_DAY}..{RESERVE_END_DAY}] cannot "
                "be unlocked."
            )
        if self.reserve_start_day > RESERVE_START_DAY or self.reserve_end_day < RESERVE_END_DAY:
            raise RoleSliceViolationError(
                f"RESERVE_2006_2009_FORBIDDEN: reserve window [{self.reserve_start_day}.."
                f"{self.reserve_end_day}] cannot shrink canonical sealed Reserve "
                f"[{RESERVE_START_DAY}..{RESERVE_END_DAY}]."
            )

        if self.dev_end_day >= MODE_B_EPOCH_DAY:
            raise ModeASealViolationError(
                f"dev_end_day={self.dev_end_day} >= MODE_B_EPOCH_DAY ({MODE_B_EPOCH_DAY})"
            )
        if not self.allow_eval_2021_2023 and (
            self.dev_end_day > DEV_END_DAY
            or self.cal_end_day > DEV_END_DAY
            or self.train_end_day > DEV_END_DAY
        ):
            raise RoleSliceViolationError(
                f"EVAL_2021_2023_FORBIDDEN: dev_end_day={self.dev_end_day}, "
                f"cal_end_day={self.cal_end_day}, train_end_day={self.train_end_day} "
                f"exceed DEV_END_DAY ({DEV_END_DAY}) with allow_eval_2021_2023=False."
            )
        if not (
            self.train_end_day
            < self.cal_start_day
            <= self.cal_end_day
            < self.dev_start_day
            <= self.dev_end_day
        ):
            raise RoleSliceViolationError(
                "Invalid role day boundaries: require "
                "train_end_day < cal_start_day <= cal_end_day < dev_start_day <= dev_end_day; "
                f"got train_end={self.train_end_day}, "
                f"cal={self.cal_start_day}..{self.cal_end_day}, "
                f"dev={self.dev_start_day}..{self.dev_end_day}"
            )

        eff_res_lo = min(RESERVE_START_DAY, self.reserve_start_day)
        eff_res_hi = max(RESERVE_END_DAY, self.reserve_end_day)
        if eff_res_lo <= self.train_end_day <= eff_res_hi:
            raise RoleSliceViolationError(
                f"RESERVE_2006_2009_FORBIDDEN: train_end_day={self.train_end_day} lies inside "
                f"sealed Reserve [{eff_res_lo}..{eff_res_hi}]."
            )
        if self.cal_start_day <= eff_res_hi and self.cal_end_day >= eff_res_lo:
            raise RoleSliceViolationError(
                f"RESERVE_2006_2009_FORBIDDEN: cal range [{self.cal_start_day}.."
                f"{self.cal_end_day}] overlaps sealed Reserve [{eff_res_lo}..{eff_res_hi}]."
            )
        if self.dev_start_day <= eff_res_hi and self.dev_end_day >= eff_res_lo:
            raise RoleSliceViolationError(
                f"RESERVE_2006_2009_FORBIDDEN: dev range [{self.dev_start_day}.."
                f"{self.dev_end_day}] overlaps sealed Reserve [{eff_res_lo}..{eff_res_hi}]."
            )

        manifest_p = self._guarded_path("manifest.json")
        self.manifest: dict[str, Any] = json.loads(
            manifest_p.read_text(encoding="utf-8"),
            parse_constant=_reject_json_nonfinite,
        )
        self.market = str(self.manifest.get("market", "UNKNOWN"))
        self.bitpack_mask = bool(self.manifest.get("bitpack_mask", True))

        # Support BOTH canonical 10x16=160 and CRYPTO 6x16=96 manifest layouts cleanly
        feat_names = list(self.manifest.get("feature_names", []))
        n_feats_per_tf = len(FEATURES_16)
        if len(feat_names) == len(TIMEFRAMES_10) * n_feats_per_tf:
            active_tfs = TIMEFRAMES_10
            tf_to_idx = _TF_TO_IDX
            specs_a, specs_b, specs_c = CHANNEL_A_SPECS, CHANNEL_B_SPECS, CHANNEL_C_SPECS
        elif len(feat_names) == len(TIMEFRAMES_6_CRYPTO) * n_feats_per_tf:
            active_tfs = TIMEFRAMES_6_CRYPTO
            tf_to_idx = _TF6_TO_IDX
            specs_a = CHANNEL_A_SPECS_CRYPTO_6TF
            specs_b = CHANNEL_B_SPECS_CRYPTO_6TF
            specs_c = CHANNEL_C_SPECS_CRYPTO_6TF
        else:
            raise ValueError(
                f"Expected {len(TIMEFRAMES_10) * n_feats_per_tf} (10x16) or "
                f"{len(TIMEFRAMES_6_CRYPTO) * n_feats_per_tf} (6x16 CRYPTO) feature_names "
                f"in manifest; got {len(feat_names)}"
            )
        for tf_i, tf in enumerate(active_tfs):
            for f_i, fn in enumerate(FEATURES_16):
                expected = f"{tf}:{fn}"
                actual = feat_names[tf_i * n_feats_per_tf + f_i]
                if actual != expected:
                    raise ValueError(
                        f"Manifest schema mismatch at ({tf_i},{f_i}): {actual!r} != {expected!r}"
                    )
        self.active_timeframes: tuple[str, ...] = active_tfs
        self.n_timeframes: int = len(active_tfs)
        self.mask_width = int(self.manifest.get("mask_shape", [self.n_timeframes])[0])
        if self.mask_width != self.n_timeframes:
            raise ValueError(
                f"Manifest mask_shape width {self.mask_width} != n_timeframes {self.n_timeframes}"
            )

        # Open session_epochs & indptr via memmap and enforce Mode-A seal FIRST!
        se_p = self._guarded_path("session_epochs.npy")
        ip_p = self._guarded_path("indptr.npy")
        self._session_epochs = np.load(se_p, mmap_mode="r")
        self._indptr = np.load(ip_p, mmap_mode="r")

        if self._session_epochs.size == 0:
            raise ValueError("Empty session_epochs.npy")
        max_ep = int(np.max(self._session_epochs))
        if max_ep >= MODE_B_EPOCH_DAY:
            raise ModeASealViolationError(
                f"MODE_A_SEAL_VIOLATION in {self.block_dir}: "
                f"max_epoch_day={max_ep} >= {MODE_B_EPOCH_DAY}"
            )
        if self._session_epochs.shape[0] > 1 and not bool(
            np.all(np.diff(self._session_epochs) > 0)
        ):
            raise ValueError("session_epochs.npy must be strictly increasing")
        if int(self._indptr.shape[0]) != int(self._session_epochs.shape[0]) + 1:
            raise ValueError("indptr length != n_sessions + 1")

        # Open raw features, mask, asset_ids strictly read-only memmap (NEVER scaler_train.json!)
        self._asset_ids = np.load(self._guarded_path("asset_ids.npy"), mmap_mode="r")
        self._features = np.load(self._guarded_path("features.npy"), mmap_mode="r")
        self._mask = np.load(self._guarded_path("mask.npy"), mmap_mode="r")

        nnz = int(self._asset_ids.shape[0])
        if int(self._indptr[0]) != 0 or int(self._indptr[-1]) != nnz:
            raise ValueError("indptr endpoints do not match asset_ids nnz")
        if self._features.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"Strict FP32/FP64 policy violation in {self.block_dir / 'features.npy'}: "
                f"got dtype={self._features.dtype}; FP16/BF16/non-IEEE32-64 forbidden!"
            )
        if tuple(self._features.shape) != (nnz, self.n_timeframes, len(FEATURES_16)):
            raise ValueError(
                f"Unexpected features.npy shape: {self._features.shape}; "
                f"expected {(nnz, self.n_timeframes, len(FEATURES_16))}"
            )
        if int(self._mask.shape[0]) != nnz:
            raise ValueError(f"mask.npy leading dim {self._mask.shape[0]} != nnz {nnz}")
        if self.bitpack_mask and (
            self._mask.ndim != 2 or int(self._mask.shape[1]) * 8 < self.mask_width
        ):
            raise ValueError(
                f"Unexpected bitpacked mask.npy shape {self._mask.shape} "
                f"for mask_width={self.mask_width}"
            )

        self._a_idx = [(tf_to_idx[tf], _FEAT_TO_IDX[fn]) for tf, fn in specs_a]
        self._b_idx = [(tf_to_idx[tf], _FEAT_TO_IDX[fn]) for tf, fn in specs_b]
        self._c_idx = [(tf_to_idx[tf], _FEAT_TO_IDX[fn]) for tf, fn in specs_c]
        self._a_names = tuple(f"{tf}:{fn}" for tf, fn in specs_a)
        self._b_names = tuple(f"{tf}:{fn}" for tf, fn in specs_b)
        self._c_names = tuple(f"{tf}:{fn}" for tf, fn in specs_c)

    def _guarded_path(self, filename: str) -> Path:
        p = assert_never_loads_prebuilt_scaler(self.block_dir / filename)
        if not p.is_file():
            raise FileNotFoundError(f"Required block file missing: {p}")
        return p

    def select_role_session_indices(
        self, role: Literal["train", "cal", "dev", "eval", "reserve"]
    ) -> np.ndarray:
        """Return role-filtered session indices (blocking `eval` & `reserve` by default)."""
        ep = np.asarray(self._session_epochs, dtype=np.int64)
        in_reserve = ((ep >= RESERVE_START_DAY) & (ep <= RESERVE_END_DAY)) | (
            (ep >= self.reserve_start_day) & (ep <= self.reserve_end_day)
        )
        if role == "train":
            sel = ep <= self.train_end_day
        elif role == "cal":
            sel = (ep >= self.cal_start_day) & (ep <= self.cal_end_day)
        elif role == "dev":
            sel = (ep >= self.dev_start_day) & (ep <= self.dev_end_day)
        elif role == "eval":
            if not self.allow_eval_2021_2023:
                raise RoleSliceViolationError(
                    "EVAL_2021_2023_FORBIDDEN: role='eval' is sealed by default "
                    "(allow_eval_2021_2023=False)."
                )
            sel = (ep > self.dev_end_day) & (ep < MODE_B_EPOCH_DAY)
        elif role == "reserve":
            raise RoleSliceViolationError(
                "RESERVE_2006_2009_FORBIDDEN: role='reserve' is sealed during discovery."
            )
        else:
            raise ValueError(f"Unknown role: {role!r}")
        # Unconditional defense-in-depth Reserve exclusion across ALL roles (train/cal/dev/eval)!
        sel = sel & (~in_reserve)
        return np.flatnonzero(sel)

    def _unpack_tf_mask(self, raw_mask: np.ndarray) -> np.ndarray:
        if self.bitpack_mask:
            return np.unpackbits(raw_mask, axis=-1, bitorder="little")[..., : self.mask_width] > 0
        return np.asarray(raw_mask) > 0

    def _extract_channel_matrix(
        self,
        raw_feats: np.ndarray,
        tf_mask: np.ndarray,
        idx_pairs: Sequence[tuple[int, int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_rows = int(raw_feats.shape[0])
        n_cols = len(idx_pairs)
        vals = np.zeros((n_rows, n_cols), dtype=np.float32)
        valid = np.zeros((n_rows, n_cols), dtype=bool)
        states = np.full((n_rows, n_cols), MissingnessState.MISSING_BAR, dtype=np.uint16)

        for col_i, (tf_i, f_i) in enumerate(idx_pairs):
            raw_col = np.asarray(raw_feats[:, tf_i, f_i], dtype=np.float32)
            obs_tf = tf_mask[:, tf_i]
            fin = np.isfinite(raw_col)
            ok = obs_tf & fin
            vals[:, col_i] = np.where(ok, raw_col, np.float32(0.0))
            valid[:, col_i] = ok
            is_zero = ok & (raw_col == 0.0)
            st_col = np.where(
                ok,
                np.where(is_zero, MissingnessState.VALID_ZERO, MissingnessState.VALID),
                np.where(
                    obs_tf & (~fin),
                    MissingnessState.UNDEFINED,
                    MissingnessState.MISSING_BAR,
                ),
            ).astype(np.uint16)
            states[:, col_i] = st_col
        return vals, valid, states

    def _append_aux_features(
        self,
        base_vals: np.ndarray,
        base_mask: np.ndarray,
        base_state: np.ndarray,
        base_names: tuple[str, ...],
        aux: Mapping[str, np.ndarray] | None,
        channel_tag: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
        if not aux:
            return base_vals, base_mask, base_state, base_names
        n_rows = int(base_vals.shape[0])
        extra_vals: list[np.ndarray] = []
        extra_masks: list[np.ndarray] = []
        extra_states: list[np.ndarray] = []
        extra_names: list[str] = []
        for k in sorted(aux.keys()):
            arr_checked = _validate_strict_fp32_fp64_array(aux[k], f"aux_{channel_tag}[{k!r}]")
            arr = np.asarray(arr_checked, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2 or int(arr.shape[0]) != n_rows:
                raise ValueError(
                    f"aux_{channel_tag}[{k!r}] expected leading dim {n_rows}; got {arr.shape}"
                )
            fin = np.isfinite(arr)
            clean = np.where(fin, arr, np.float32(0.0))
            st = np.where(
                fin,
                np.where(clean == 0.0, MissingnessState.VALID_ZERO, MissingnessState.VALID),
                MissingnessState.UNDEFINED,
            ).astype(np.uint16)
            extra_vals.append(clean)
            extra_masks.append(fin)
            extra_states.append(st)
            if int(arr.shape[1]) == 1:
                extra_names.append(f"aux_{channel_tag}:{k}")
            else:
                extra_names.extend(f"aux_{channel_tag}:{k}_{j}" for j in range(int(arr.shape[1])))
        return (
            np.concatenate([base_vals, *extra_vals], axis=1),
            np.concatenate([base_mask, *extra_masks], axis=1),
            np.concatenate([base_state, *extra_states], axis=1),
            base_names + tuple(extra_names),
        )

    def extract_role_raw(
        self,
        role: Literal["train", "cal", "dev", "eval"],
        *,
        aux_channel_a: Mapping[str, np.ndarray] | None = None,
        aux_channel_b: Mapping[str, np.ndarray] | None = None,
        aux_channel_c: Mapping[str, np.ndarray] | None = None,
        max_sessions: int | None = None,
    ) -> ExtractedIntraday3ChannelBatch:
        """Read ONLY the permitted role's CSR slices via memmap into disjoint Channels A, B, C."""
        sess_idxs = self.select_role_session_indices(role)
        if max_sessions is not None:
            sess_idxs = sess_idxs[: max(0, int(max_sessions))]
        n_sel = int(sess_idxs.size)
        if n_sel == 0:
            raise ValueError(f"No sessions found for role={role!r} in {self.block_dir}")

        ep_sel = np.asarray(self._session_epochs[sess_idxs], dtype=np.int64)
        # Flag any rolling-state reset boundary (e.g. jump across 2006-2009 reserve gap)
        gap_reset = np.zeros((n_sel,), dtype=bool)
        if n_sel > 1:
            gap_reset[1:] = (ep_sel[:-1] < self.reserve_start_day) & (
                ep_sel[1:] > self.reserve_end_day
            )

        # Materialize ONLY selected session slices (never reading forbidden rows!)
        aids_list: list[np.ndarray] = []
        a_v_list: list[np.ndarray] = []
        a_m_list: list[np.ndarray] = []
        a_s_list: list[np.ndarray] = []
        b_v_list: list[np.ndarray] = []
        b_m_list: list[np.ndarray] = []
        b_s_list: list[np.ndarray] = []
        c_v_list: list[np.ndarray] = []
        c_m_list: list[np.ndarray] = []
        c_s_list: list[np.ndarray] = []

        new_indptr = np.zeros((n_sel + 1,), dtype=np.int64)
        cursor = 0
        for pos, s_idx in enumerate(sess_idxs):
            st = int(self._indptr[int(s_idx)])
            en = int(self._indptr[int(s_idx) + 1])
            n_r = en - st
            new_indptr[pos + 1] = cursor + n_r
            cursor += n_r
            if n_r == 0:
                continue
            aids_list.append(np.asarray(self._asset_ids[st:en]))
            rf = np.asarray(self._features[st:en])
            rm = self._unpack_tf_mask(np.asarray(self._mask[st:en]))
            av, am, as_ = self._extract_channel_matrix(rf, rm, self._a_idx)
            bv, bm, bs_ = self._extract_channel_matrix(rf, rm, self._b_idx)
            cv, cm, cs_ = self._extract_channel_matrix(rf, rm, self._c_idx)
            a_v_list.append(av)
            a_m_list.append(am)
            a_s_list.append(as_)
            b_v_list.append(bv)
            b_m_list.append(bm)
            b_s_list.append(bs_)
            c_v_list.append(cv)
            c_m_list.append(cm)
            c_s_list.append(cs_)

        aids = (
            np.concatenate(aids_list, axis=0)
            if aids_list
            else np.empty((0,), dtype=self._asset_ids.dtype)
        )
        ch_a = (
            np.concatenate(a_v_list, axis=0)
            if a_v_list
            else np.empty((0, len(self._a_idx)), dtype=np.float32)
        )
        mk_a = (
            np.concatenate(a_m_list, axis=0)
            if a_m_list
            else np.empty((0, len(self._a_idx)), dtype=bool)
        )
        st_a = (
            np.concatenate(a_s_list, axis=0)
            if a_s_list
            else np.empty((0, len(self._a_idx)), dtype=np.uint16)
        )

        ch_b = (
            np.concatenate(b_v_list, axis=0)
            if b_v_list
            else np.empty((0, len(self._b_idx)), dtype=np.float32)
        )
        mk_b = (
            np.concatenate(b_m_list, axis=0)
            if b_m_list
            else np.empty((0, len(self._b_idx)), dtype=bool)
        )
        st_b = (
            np.concatenate(b_s_list, axis=0)
            if b_s_list
            else np.empty((0, len(self._b_idx)), dtype=np.uint16)
        )

        ch_c = (
            np.concatenate(c_v_list, axis=0)
            if c_v_list
            else np.empty((0, len(self._c_idx)), dtype=np.float32)
        )
        mk_c = (
            np.concatenate(c_m_list, axis=0)
            if c_m_list
            else np.empty((0, len(self._c_idx)), dtype=bool)
        )
        st_c = (
            np.concatenate(c_s_list, axis=0)
            if c_s_list
            else np.empty((0, len(self._c_idx)), dtype=np.uint16)
        )

        ch_a, mk_a, st_a, a_names = self._append_aux_features(
            ch_a, mk_a, st_a, self._a_names, aux_channel_a, "A"
        )
        ch_b, mk_b, st_b, b_names = self._append_aux_features(
            ch_b, mk_b, st_b, self._b_names, aux_channel_b, "B"
        )
        ch_c, mk_c, st_c, c_names = self._append_aux_features(
            ch_c, mk_c, st_c, self._c_names, aux_channel_c, "C"
        )

        return ExtractedIntraday3ChannelBatch(
            role=role,
            market=self.market,
            session_epochs=ep_sel,
            session_indptr=new_indptr,
            asset_ids=aids,
            gap_reset_flags=gap_reset,
            channel_a=ch_a,
            mask_a=mk_a,
            state_a=st_a,
            channel_a_names=a_names,
            channel_b=ch_b,
            mask_b=mk_b,
            state_b=st_b,
            channel_b_names=b_names,
            channel_c=ch_c,
            mask_c=mk_c,
            state_c=st_c,
            channel_c_names=c_names,
            prebuilt_scaler_accessed=False,
            max_epoch_day_read=int(np.max(ep_sel)),
        )

    def fit_train_only_scalers(
        self,
        train_batch: ExtractedIntraday3ChannelBatch,
        *,
        clip_val: float = 8.0,
        eps: float = 1e-6,
    ) -> tuple[
        CausalWelfordChannelScaler,
        CausalWelfordChannelScaler,
        CausalWelfordChannelScaler,
    ]:
        """Fit strictly frozen train-only (`<= train_end_day`) FP64 Welford scalers for A, B, C."""
        if train_batch.role != "train" or train_batch.max_epoch_day_read > self.train_end_day:
            raise RoleSliceViolationError(
                f"Train-only scaler requires role='train' with max_day <= {self.train_end_day}; "
                f"got role={train_batch.role!r}, max_day={train_batch.max_epoch_day_read}"
            )
        sc_a = CausalWelfordChannelScaler(
            train_batch.channel_a.shape[1],
            mode="train_only",
            clip_val=clip_val,
            eps=eps,
        )
        sc_b = CausalWelfordChannelScaler(
            train_batch.channel_b.shape[1],
            mode="train_only",
            clip_val=clip_val,
            eps=eps,
        )
        sc_c = CausalWelfordChannelScaler(
            train_batch.channel_c.shape[1],
            mode="train_only",
            clip_val=clip_val,
            eps=eps,
        )
        for s_i, ep in enumerate(train_batch.session_epochs):
            st = int(train_batch.session_indptr[s_i])
            en = int(train_batch.session_indptr[s_i + 1])
            if en <= st:
                continue
            ed = int(ep)
            sc_a.update_batch(
                train_batch.channel_a[st:en],
                train_batch.mask_a[st:en],
                epoch_day=ed,
                max_allowed_epoch_day=self.train_end_day,
            )
            sc_b.update_batch(
                train_batch.channel_b[st:en],
                train_batch.mask_b[st:en],
                epoch_day=ed,
                max_allowed_epoch_day=self.train_end_day,
            )
            sc_c.update_batch(
                train_batch.channel_c[st:en],
                train_batch.mask_c[st:en],
                epoch_day=ed,
                max_allowed_epoch_day=self.train_end_day,
            )
        sc_a.freeze()
        sc_b.freeze()
        sc_c.freeze()
        return sc_a, sc_b, sc_c

    def transform_with_scalers(
        self,
        batch: ExtractedIntraday3ChannelBatch,
        scalers: tuple[
            CausalWelfordChannelScaler,
            CausalWelfordChannelScaler,
            CausalWelfordChannelScaler,
        ],
        *,
        reset_on_reserve_gap: bool = True,
    ) -> ExtractedIntraday3ChannelBatch:
        """Transform a role batch using frozen `train_only` OR lag-1 `expanding_causal` scalers."""
        sc_a, sc_b, sc_c = scalers
        modes = {sc_a.mode, sc_b.mode, sc_c.mode}
        if len(modes) != 1:
            raise ValueError(f"All 3 channel scalers must share one mode; got {modes}")
        mode = next(iter(modes))

        if mode == "train_only":
            if not (sc_a.frozen and sc_b.frozen and sc_c.frozen):
                raise RuntimeError("train_only scalers must be frozen before transform!")
            ca, ma, sa = sc_a.transform_batch(batch.channel_a, batch.mask_a, batch.state_a)
            cb, mb, sb = sc_b.transform_batch(batch.channel_b, batch.mask_b, batch.state_b)
            cc, mc, sc_ = sc_c.transform_batch(batch.channel_c, batch.mask_c, batch.state_c)
        else:
            # Strict lag-1 expanding causal: transform session t BEFORE updating moments with t!
            ca = np.zeros_like(batch.channel_a)
            ma = np.zeros_like(batch.mask_a)
            sa = np.zeros_like(batch.state_a)
            cb = np.zeros_like(batch.channel_b)
            mb = np.zeros_like(batch.mask_b)
            sb = np.zeros_like(batch.state_b)
            cc = np.zeros_like(batch.channel_c)
            mc = np.zeros_like(batch.mask_c)
            sc_ = np.zeros_like(batch.state_c)

            for s_i, ep in enumerate(batch.session_epochs):
                if reset_on_reserve_gap and bool(batch.gap_reset_flags[s_i]):
                    sc_a.reset()
                    sc_b.reset()
                    sc_c.reset()
                st = int(batch.session_indptr[s_i])
                en = int(batch.session_indptr[s_i + 1])
                if en <= st:
                    continue
                ca[st:en], ma[st:en], sa[st:en] = sc_a.transform_batch(
                    batch.channel_a[st:en], batch.mask_a[st:en], batch.state_a[st:en]
                )
                cb[st:en], mb[st:en], sb[st:en] = sc_b.transform_batch(
                    batch.channel_b[st:en], batch.mask_b[st:en], batch.state_b[st:en]
                )
                cc[st:en], mc[st:en], sc_[st:en] = sc_c.transform_batch(
                    batch.channel_c[st:en], batch.mask_c[st:en], batch.state_c[st:en]
                )
                ed = int(ep)
                sc_a.update_batch(batch.channel_a[st:en], batch.mask_a[st:en], epoch_day=ed)
                sc_b.update_batch(batch.channel_b[st:en], batch.mask_b[st:en], epoch_day=ed)
                sc_c.update_batch(batch.channel_c[st:en], batch.mask_c[st:en], epoch_day=ed)

        return ExtractedIntraday3ChannelBatch(
            role=batch.role,
            market=batch.market,
            session_epochs=batch.session_epochs,
            session_indptr=batch.session_indptr,
            asset_ids=batch.asset_ids,
            gap_reset_flags=batch.gap_reset_flags,
            channel_a=ca,
            mask_a=ma,
            state_a=sa,
            channel_a_names=batch.channel_a_names,
            channel_b=cb,
            mask_b=mb,
            state_b=sb,
            channel_b_names=batch.channel_b_names,
            channel_c=cc,
            mask_c=mc,
            state_c=sc_,
            channel_c_names=batch.channel_c_names,
            prebuilt_scaler_accessed=False,
            max_epoch_day_read=batch.max_epoch_day_read,
        )
