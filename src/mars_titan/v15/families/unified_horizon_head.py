"""V15 Unified 10-Horizon TradingView Distributional Prediction Head & Pure-PyTorch Losses.

Implements the canonical 10-slot TradingView multi-horizon curve head (`H_5M`, `H_15M`, `H_1H`,
`H_4H`, `H_1D`, `H_O2O`, `H_1W`/`H_7D`, `H_1M`, `H_3M`, `H_1Y`) shared across all 5 MARS-TITAN
model families (`F1`–`F5`) with:

1. **Strictly non-crossing 19-quantile distribution** across all 10 horizons using FP64-safe
   overflow-free softplus ``max(x, 0) + log1p(exp(-|x|))`` + minimum spacing + FP64 cumulative sum
   centered on the median ``q(0.50)``, guaranteeing ``q[..., k+1] > q[..., k]`` even under
   extreme 1929/2008/2020 tail hidden states (`|h| ~ 1e4`).
2. **Discrete ruin probability & recovery factor:** ``p_ruin in [0, 1]`` and conditional recovery
   ``ruin_recovery_factor in [0, eps_ruin]`` (``eps_ruin = 1e-4``), with exact Jensen quadrature
   converting the surviving 19-quantile log-distribution + ruin atom into expected simple return:
   ``E[R_simp] = (1 - p_ruin) * sum_j omega_j * expm1(q_log_j) + p_ruin * (g_rec - 1)``.
3. **Selective abstention head:** ``abstain_logits``, ``p_abstain in [0, 1]``, and
   ``confidence = 1 - p_abstain in [0, 1]``, trained strictly with zero positive abstention bonus
   (``r_abstain_bonus = 0``) and detached from the proper forecast head loss.
4. **Log-space telescoping consistency penalty:** enforces exact additive log-space telescoping
   along the contiguous intraday branch ``(H_5M -> H_15M -> H_1H -> H_4H)`` and inter-session
   branch ``(H_1D -> H_1W -> H_1M -> H_3M -> H_1Y)``, keeping ``H_O2O`` on its own executable
   open-to-open branch, with a smooth variance-ratio barrier outside ``[0.25, 4.0]`` and a strict
   architectural prohibition on ``y1 * sqrt(h)`` synthetic scaling.
5. **Pure PyTorch FP32/FP64 losses:** exact discrete-continuous mixture ``CRPS_mix`` via the
   strictly proper energy-score identity, 19-quantile ``pinball`` loss, ruin BCE + recovery Huber,
   and log-space telescoping loss — zero ``NaN``/``Inf`` gradients even on all-masked batches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_10_HORIZONS as CONTRACT_CANONICAL_10_HORIZONS,
)
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    HORIZON_ID_TO_SLOT12,
    HorizonSlot12,
    normalize_horizon_code_12,
    resolve_horizon_id,
)
from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZONS as CONTRACT_CANONICAL_12_HORIZONS,
)
from mars_titan.v15.contracts.types import HorizonId, MarketId

if TYPE_CHECKING:
    from mars_titan.v15.families.dataset_era_adapter import TypedEraBatch

# ---------------------------------------------------------------------------
# Canonical 10-Slot TradingView Curve & 19-Quantile Quadrature Grid (§17.4 B)
# ---------------------------------------------------------------------------


class HorizonSlot(IntEnum):
    """Canonical 10 TradingView horizon slots (aliases: H_7D=H_1W=6, H_1MTH=H_1M=7, H_3MTH=8)."""

    H_5M = 0
    H_15M = 1
    H_1H = 2
    H_4H = 3
    H_1D = 4
    H_O2O = 5
    H_1W = 6
    H_7D = 6
    H_1MTH = 7
    H_1M = 7
    H_3MTH = 8
    H_3M = 8
    H_1Y = 9


# Unambiguous canonical string vocabulary across BOTH 10-slot and 12-slot curves:
# uses "H_1MIN" (1-minute) and "H_1MTH"/"H_3MTH" (1-month/3-month), NEVER bare "H_1M",
# so every head-emitted identifier resolves identically across contracts.horizon_labels
# and zero_noise_purifier without 1m-vs-1mo vocabulary collisions!
CANONICAL_HORIZON_SLOTS: tuple[str, ...] = (
    "H_5M",
    "H_15M",
    "H_1H",
    "H_4H",
    "H_1D",
    "H_O2O",
    "H_1W",
    "H_1MTH",
    "H_3MTH",
    "H_1Y",
)

TRADINGVIEW_10_HORIZONS: tuple[str, ...] = CANONICAL_HORIZON_SLOTS

NUM_CANONICAL_HORIZONS: int = len(CANONICAL_HORIZON_SLOTS)  # 10

CANONICAL_12_HORIZONS: tuple[str, ...] = (
    "H_1MIN",
    "H_5M",
    "H_15M",
    "H_30M",
    "H_1H",
    "H_4H",
    "H_1D",
    "H_O2O",
    "H_1W",
    "H_1MTH",
    "H_3MTH",
    "H_1Y",
)

NUM_CANONICAL_12_HORIZONS: int = len(CANONICAL_12_HORIZONS)  # 12
SUPPORTED_HORIZON_COUNTS: tuple[int, ...] = (
    NUM_CANONICAL_HORIZONS,
    NUM_CANONICAL_12_HORIZONS,
)

# Indices inside CANONICAL_12_HORIZONS that correspond 1-to-1 to TRADINGVIEW_10_HORIZONS
HORIZON_12_TO_10_INDICES: tuple[int, ...] = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11)

# Shared contract HorizonId and HorizonSlot12 tuples aligned 1-to-1 with head slots
CANONICAL_HORIZON_IDS_10: tuple[HorizonId, ...] = CONTRACT_CANONICAL_10_HORIZONS
CANONICAL_HORIZON_IDS_12: tuple[HorizonId, ...] = CONTRACT_CANONICAL_12_HORIZONS
CANONICAL_HORIZON_SLOTS_12_FOR_10: tuple[HorizonSlot12, ...] = tuple(
    HORIZON_ID_TO_SLOT12[h] for h in CANONICAL_HORIZON_IDS_10
)
CANONICAL_HORIZON_SLOTS_12: tuple[HorizonSlot12, ...] = tuple(
    HORIZON_ID_TO_SLOT12[h] for h in CANONICAL_HORIZON_IDS_12
)


def resolve_head_horizon_id(
    horizon: HorizonId | HorizonSlot12 | HorizonSlot | str,
    *,
    n_horizons: int | None = None,
) -> HorizonId:
    """Resolve any head horizon identifier to the canonical contract ``HorizonId`` fail-closed.

    Delegates directly to ``mars_titan.v15.contracts.horizon_labels.resolve_horizon_id`` using
    ``vocabulary="strict"`` by default (rejecting bare ambiguous ``"H_1M"`` / ``"H_3M"`` unless
    ``n_horizons`` explicitly selects ``"10_slot"`` or ``"12_slot"``). Every head-emitted
    identifier in ``output.horizon_names``, ``output.horizon_ids``, and
    ``output.horizon_slots_12`` resolves unambiguously under ``vocabulary="strict"``.
    """
    if isinstance(horizon, HorizonSlot):
        return CANONICAL_HORIZON_IDS_10[int(horizon)]
    if isinstance(horizon, (HorizonId, HorizonSlot12)):
        return resolve_horizon_id(horizon)
    if isinstance(horizon, str):
        if n_horizons is None:
            return resolve_horizon_id(horizon, vocabulary="strict")
        if int(n_horizons) == NUM_CANONICAL_HORIZONS:
            return resolve_horizon_id(horizon, vocabulary="10_slot")
        if int(n_horizons) == NUM_CANONICAL_12_HORIZONS:
            return resolve_horizon_id(horizon, vocabulary="12_slot")
        raise ValueError(f"Unsupported n_horizons={n_horizons!r}")
    raise TypeError(f"Unsupported horizon identifier type: {type(horizon).__name__}")


# Approximate duration in trading-session units (strictly for variance-ratio barrier & design
# weights, NEVER for y1 * sqrt(h) synthetic label or prediction generation!)
HORIZON_SESSION_EQUIVALENTS: tuple[float, ...] = (
    5.0 / 390.0,  # H_5M
    15.0 / 390.0,  # H_15M
    60.0 / 390.0,  # H_1H
    240.0 / 390.0,  # H_4H
    1.0,  # H_1D (close->close)
    1.0,  # H_O2O (executable open->open, independent branch)
    5.0,  # H_1W / H_7D (~5 trading sessions / 7 calendar days)
    21.0,  # H_1M
    63.0,  # H_3M
    252.0,  # H_1Y
)

HORIZON_12_SESSION_EQUIVALENTS: tuple[float, ...] = (
    1.0 / 390.0,  # H_1M (1 minute)
    5.0 / 390.0,  # H_5M
    15.0 / 390.0,  # H_15M
    30.0 / 390.0,  # H_30M (30 minutes)
    60.0 / 390.0,  # H_1H
    240.0 / 390.0,  # H_4H
    1.0,  # H_1D (close->close)
    1.0,  # H_O2O (executable open->open, independent branch)
    5.0,  # H_1W / H_7D
    21.0,  # H_1MTH (1 month)
    63.0,  # H_3MTH (3 months)
    252.0,  # H_1Y (1 year)
)


def horizon_session_equivalents_for_market(
    market_id: MarketId | int | str,
    n_horizons: int = NUM_CANONICAL_12_HORIZONS,
) -> tuple[float, ...]:
    """Return market-calibrated session equivalents (US=390m/252d, CN=240m/243d, CRYPTO=1440m)."""
    from mars_titan.v15.families.dataset_era_adapter import parse_market_id

    mkt = parse_market_id(market_id)
    if mkt == MarketId.US:
        mins_per_session, days_w, days_m, days_q, days_y = 390.0, 5.0, 21.0, 63.0, 252.0
    elif mkt == MarketId.CN:
        mins_per_session, days_w, days_m, days_q, days_y = 240.0, 5.0, 20.25, 60.75, 243.0
    else:
        mins_per_session, days_w, days_m, days_q, days_y = 1440.0, 7.0, 30.0, 91.0, 365.0

    if int(n_horizons) == NUM_CANONICAL_12_HORIZONS:
        return (
            1.0 / mins_per_session,
            5.0 / mins_per_session,
            15.0 / mins_per_session,
            30.0 / mins_per_session,
            60.0 / mins_per_session,
            240.0 / mins_per_session,
            1.0,
            1.0,
            days_w,
            days_m,
            days_q,
            days_y,
        )
    if int(n_horizons) == NUM_CANONICAL_HORIZONS:
        return (
            5.0 / mins_per_session,
            15.0 / mins_per_session,
            60.0 / mins_per_session,
            240.0 / mins_per_session,
            1.0,
            1.0,
            days_w,
            days_m,
            days_q,
            days_y,
        )
    raise ValueError(
        f"Unsupported n_horizons={n_horizons!r}; expected one of {SUPPORTED_HORIZON_COUNTS}"
    )


# Contiguous telescoping branches (strictly excluding H_O2O from C2C chains!)
INTRADAY_TELESCOPING_BRANCH: tuple[int, ...] = (
    int(HorizonSlot.H_5M),
    int(HorizonSlot.H_15M),
    int(HorizonSlot.H_1H),
    int(HorizonSlot.H_4H),
)
INTERSESSION_TELESCOPING_BRANCH: tuple[int, ...] = (
    int(HorizonSlot.H_1D),
    int(HorizonSlot.H_1W),
    int(HorizonSlot.H_1M),
    int(HorizonSlot.H_3M),
    int(HorizonSlot.H_1Y),
)

# 12-horizon clock-consistent disjoint branches (P1-15):
# - Intraday active-session clock: 1m -> 5m -> 15m -> 30m -> 1h -> 4h (slots 0..5)
# - Daily close-to-close clock: 1d -> 1W -> 1MTH -> 3MTH -> 1Y (slots 6, 8, 9, 10, 11)
# - Executable open-to-open clock: H_O2O (slot 7, strictly standalone)
INTRADAY_12_SUBBRANCH: tuple[int, ...] = (
    int(HorizonSlot12.H_1M),
    int(HorizonSlot12.H_5M),
    int(HorizonSlot12.H_15M),
    int(HorizonSlot12.H_30M),
    int(HorizonSlot12.H_1H),
    int(HorizonSlot12.H_4H),
)
INTERSESSION_12_SUBBRANCH: tuple[int, ...] = (
    int(HorizonSlot12.H_1D),
    int(HorizonSlot12.H_1W),
    int(HorizonSlot12.H_1MTH),
    int(HorizonSlot12.H_3MTH),
    int(HorizonSlot12.H_1Y),
)
TELESCOPING_12_BRANCHES: tuple[tuple[int, ...], ...] = (
    INTRADAY_12_SUBBRANCH,
    INTERSESSION_12_SUBBRANCH,
)


_UHH_DEVICE_FP64_VEC_CACHE: dict[tuple[torch.device, tuple[float, ...]], Tensor] = {}
_UHH_DEVICE_INT64_VEC_CACHE: dict[tuple[torch.device, tuple[int, ...]], Tensor] = {}


def _is_cuda_stream_capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_current_stream_capturing()


def _get_cached_device_fp64_vector(device: torch.device, values: tuple[float, ...]) -> Tensor:
    """Zero-sync cached on-device FP64 1D constant vector (0 H2D copies, CUDAGraph-safe)."""
    key = (device, values)
    cached = _UHH_DEVICE_FP64_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        if device.type == "cuda":
            vec = torch.stack(
                [torch.full((), float(v), device=device, dtype=torch.float64) for v in values]
            )
        else:
            vec = torch.tensor(values, device=device, dtype=torch.float64)
    if not _is_cuda_stream_capturing(device) and len(_UHH_DEVICE_FP64_VEC_CACHE) < 256:
        _UHH_DEVICE_FP64_VEC_CACHE[key] = vec
    return vec


def _get_cached_device_int64_vector(device: torch.device, values: tuple[int, ...]) -> Tensor:
    """Zero-sync cached on-device int64 1D constant vector (0 H2D copies, CUDAGraph-safe)."""
    key = (device, values)
    cached = _UHH_DEVICE_INT64_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        if device.type == "cuda":
            vec = torch.stack(
                [torch.full((), int(v), device=device, dtype=torch.long) for v in values]
            )
        else:
            vec = torch.tensor(values, device=device, dtype=torch.long)
    if not _is_cuda_stream_capturing(device) and len(_UHH_DEVICE_INT64_VEC_CACHE) < 256:
        _UHH_DEVICE_INT64_VEC_CACHE[key] = vec
    return vec


def extract_10_from_12_horizons(tensor_12: Tensor, *, horizon_dim: int = -1) -> Tensor:
    """Project a 12-horizon tensor cleanly onto the canonical 10-slot TradingView subset."""
    if int(tensor_12.shape[horizon_dim]) != NUM_CANONICAL_12_HORIZONS:
        raise ValueError(
            f"Expected size {NUM_CANONICAL_12_HORIZONS} along dim={horizon_dim}, "
            f"got {tensor_12.shape[horizon_dim]}"
        )
    idx = _get_cached_device_int64_vector(tensor_12.device, HORIZON_12_TO_10_INDICES)
    return torch.index_select(tensor_12, dim=horizon_dim, index=idx)


# Canonical 19-quantile grid from sealed V15 specification (§17.4 B)
CANONICAL_QUANTILE_LEVELS: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)

NUM_CANONICAL_QUANTILES: int = len(CANONICAL_QUANTILE_LEVELS)  # 19
MEDIAN_QUANTILE_INDEX: int = 9  # tau = 0.50
Q25_INDEX: int = 6  # tau = 0.25
Q75_INDEX: int = 12  # tau = 0.75
EPS_RUIN_DEFAULT: float = 1e-4


def compute_canonical_quadrature_weights(
    taus: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
) -> tuple[float, ...]:
    """Compute exact trapezoidal quadrature weights ``omega_j`` summing to ``1.0`` (§17.4 B)."""
    n_q = len(taus)
    if n_q < 2:
        raise ValueError("Quadrature requires at least 2 quantile levels")
    for idx in range(n_q - 1):
        if not (0.0 < taus[idx] < taus[idx + 1] < 1.0):
            raise ValueError(f"Quantile levels must be strictly increasing in (0, 1): {taus}")
    weights: list[float] = [0.5 * (taus[0] + taus[1])]
    for idx in range(1, n_q - 1):
        weights.append(0.5 * (taus[idx + 1] - taus[idx - 1]))
    weights.append(1.0 - 0.5 * (taus[-2] + taus[-1]))
    return tuple(weights)


CANONICAL_QUADRATURE_WEIGHTS: tuple[float, ...] = compute_canonical_quadrature_weights()


# ---------------------------------------------------------------------------
# Numerically Stable FP64 Primitives (write-numerically-stable-kernel)
# ---------------------------------------------------------------------------


def fp64_safe_softplus(x: Tensor) -> Tensor:
    """Overflow-free softplus in FP64 with exact smooth derivative ``sigmoid(x)`` at ``x == 0``.

    Guarantees finite output and exact derivative ``sigmoid(x) in [0, 1]`` (incl. ``0.5`` at
    ``x == 0``) for all finite inputs ``x in (-1e300, +1e300)`` without ever overflowing ``exp``.
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
    )

    _assert_no_autocast_active("fp64_safe_softplus")
    x64 = _assert_float_ieee_tensor(x, "x").to(dtype=torch.float64)
    return F.softplus(x64, beta=1.0, threshold=20.0)


def fp64_safe_rmsnorm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """FP64-accumulated RMSNorm preventing overflow on extreme 1929/2008/2020 hidden norms.

    Delegates to the upward 106-bit ``EFDD`` custom autograd RMSNorm with detached power-of-2
    scaling so ``x^2`` never overflows/underflows and radial/transverse VJP gradients suffer zero
    catastrophic cancellation or ``amax`` gradient-stealing across extreme scales (``CX-07``).
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
    )
    from mars_titan.v15.tier_b.candle_image_denoised_signals import (
        _fp64_safe_rmsnorm as _cids_fp64_safe_rmsnorm,
    )

    _assert_no_autocast_active("fp64_safe_rmsnorm")
    x_t = _assert_float_ieee_tensor(x, "x")
    if x_t.ndim < 1:
        raise ValueError(f"fp64_safe_rmsnorm requires x.ndim >= 1, got shape {tuple(x_t.shape)}")
    d_last = int(x_t.shape[-1])
    if x_t.device.type == "meta":
        x64 = x_t.to(dtype=torch.float64)
        normed = x64 * torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + float(eps))
        if weight is None:
            return normed.to(dtype=x_t.dtype)
        w_meta = _assert_float_ieee_tensor(weight, "weight").to(device=x_t.device)
        out_dt = (
            torch.float32
            if (
                x_t.dtype == torch.float32
                and w_meta.dtype == torch.float32
                and w_meta.ndim == 1
                and int(w_meta.shape[0]) == d_last
            )
            else torch.float64
        )
        return (normed * w_meta.to(dtype=torch.float64)).to(dtype=out_dt)
    if weight is None:
        unit_w = torch.ones((d_last,), device=x_t.device, dtype=x_t.dtype)
        return _cids_fp64_safe_rmsnorm(x_t, unit_w, eps=eps)
    w_t = _assert_float_ieee_tensor(weight, "weight").to(device=x_t.device)
    if w_t.ndim == 1 and int(w_t.shape[0]) == d_last:
        if x_t.dtype == torch.float32 and w_t.dtype == torch.float32:
            return _cids_fp64_safe_rmsnorm(x_t, w_t, eps=eps)
        return _cids_fp64_safe_rmsnorm(
            x_t.to(dtype=torch.float64), w_t.to(dtype=torch.float64), eps=eps
        )
    unit_w = torch.ones((d_last,), device=x_t.device, dtype=x_t.dtype)
    return _cids_fp64_safe_rmsnorm(x_t, unit_w, eps=eps) * w_t.to(dtype=torch.float64)


def _compute_default_horizon_scales(
    n_horizons: int,
    *,
    ref_sigma: float = 0.015,
    floor: float = 1e-4,
) -> tuple[float, ...]:
    """Deterministic ``F_t``-measurable horizon prior ``max(ref_sigma * sqrt(s_h), floor)``."""
    sess = (
        HORIZON_12_SESSION_EQUIVALENTS
        if int(n_horizons) == NUM_CANONICAL_12_HORIZONS
        else HORIZON_SESSION_EQUIVALENTS
    )
    return tuple(max(float(ref_sigma) * math.sqrt(float(sh)), float(floor)) for sh in sess)


def _resolve_horizon_scales_tensor(
    horizon_scales: Tensor | tuple[float, ...] | None,
    *,
    n_horizons: int,
    device: torch.device,
    floor: float = 1e-4,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> Tensor | None:
    """Validate and convert optional ``F_t``-measurable per-horizon scales to FP64 ``(H,)``."""
    if horizon_scales is None:
        return None
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _record_or_raise_device_flag,
    )

    if isinstance(floor, bool) or not isinstance(floor, (int, float)):
        raise TypeError(f"horizon_scale_floor must be a finite positive float, got {floor!r}")
    floor_f = float(floor)
    if not math.isfinite(floor_f) or floor_f <= 0.0:
        raise ValueError(f"horizon_scale_floor must be finite > 0, got {floor!r}")

    if isinstance(horizon_scales, Tensor):
        s_t = _assert_float_ieee_tensor(horizon_scales, "horizon_scales").to(
            device=device, dtype=torch.float64
        )
        if s_t.ndim < 1 or int(s_t.shape[-1]) != int(n_horizons):
            raise ValueError(
                f"horizon_scales trailing dim {tuple(s_t.shape)} != "
                f"expected n_horizons={n_horizons}"
            )
        _record_or_raise_device_flag(
            (~torch.isfinite(s_t) | (s_t <= 0.0)).any(),
            "horizon_scales must be strictly positive and finite",
            out_err_flag=out_err_flag,
            bit=4,
            check_finite=check_finite,
        )
        return torch.where(
            torch.isfinite(s_t) & (s_t > 0.0), s_t, torch.full_like(s_t, floor_f)
        ).clamp(min=floor_f)
    vals = tuple(horizon_scales)
    if len(vals) != int(n_horizons):
        raise ValueError(f"horizon_scales length {len(vals)} != expected n_horizons={n_horizons}")
    cleaned: list[float] = []
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TypeError(f"horizon_scales entries must be positive finite floats, got {v!r}")
        vf = float(v)
        if not math.isfinite(vf) or vf <= 0.0:
            raise ValueError(
                f"horizon_scales entries must be strictly positive and finite, got {v!r}"
            )
        cleaned.append(max(vf, floor_f))
    return _get_cached_device_fp64_vector(device, tuple(cleaned))


class _SmoothRecoveryClampSTE(torch.autograd.Function):
    """Exact hard ``[0, 1]`` forward clamp with leaky straight-through backward (``FIX-05``).

    Preserves exact ``0.0`` (total bankruptcy) and ``1.0`` (``eps_ruin``) forward endpoints while
    eliminating dead-cell zero-gradient saturation outside ``[0, 1]`` during training.
    """

    @staticmethod
    def forward(ctx, raw: Tensor, leak: float) -> Tensor:  # type: ignore[override]
        in_band = (raw >= 0.0) & (raw <= 1.0)
        ctx.save_for_backward(in_band)
        ctx.leak = float(leak)
        return torch.clamp(raw, min=0.0, max=1.0)

    @staticmethod
    def backward(ctx, grad_out: Tensor) -> tuple[Tensor, None]:  # type: ignore[override]
        (in_band,) = ctx.saved_tensors
        scale = torch.where(
            in_band,
            torch.ones((), device=grad_out.device, dtype=grad_out.dtype),
            torch.full((), ctx.leak, device=grad_out.device, dtype=grad_out.dtype),
        )
        return grad_out * scale, None


def _branchless_masked_mean(elem: Tensor, mask_f64: Tensor) -> Tensor:
    """Zero-sync masked mean returning exact ``0.0`` (with ``0.0`` grad) when ``mask`` is empty."""
    denom = mask_f64.sum()
    safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
    return torch.where(denom > 0.0, (elem * mask_f64).sum() / safe_denom, (elem * 0.0).sum())


# ---------------------------------------------------------------------------
# Output Contract & Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnifiedHorizonHeadConfig:
    """Configuration for ``UnifiedHorizonHead``."""

    hidden_dim: int = 128
    n_horizons: int = NUM_CANONICAL_HORIZONS
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS
    eps_ruin: float = EPS_RUIN_DEFAULT
    expm1_log_clamp: float = 10.0
    vr_min: float = 0.25
    vr_max: float = 4.0
    log_return_bound: float = 6.0
    delta_scale: float = 0.02
    min_quantile_step: float = 1e-4
    delta_softcap: float = 20.0
    # FIX-05 stability defaults (backward-compatible forward endpoints & all-ruin tests)
    detach_abstain_input: bool = True
    smooth_recovery_clamp: bool = True
    smooth_recovery_leak: float = 0.25
    # U-02 opt-in multi-horizon scale normalization & Gaussian gap init (False => 0.000e+00)
    horizon_scale_norm: bool = False
    horizon_scale_ref_sigma: float = 0.015
    horizon_scale_floor: float = 1e-4
    horizon_scales: tuple[float, ...] | None = None
    use_gaussian_gap_init: bool = False

    def __post_init__(self) -> None:
        for bname in (
            "detach_abstain_input",
            "smooth_recovery_clamp",
            "horizon_scale_norm",
            "use_gaussian_gap_init",
        ):
            bval = getattr(self, bname)
            if type(bval) is not bool:
                raise TypeError(
                    f"{bname} must be a strict bool, got {type(bval).__name__}: {bval!r}"
                )
        if isinstance(self.hidden_dim, bool):
            raise ValueError(f"hidden_dim must be int >= 1, got {self.hidden_dim!r}")
        if type(self.hidden_dim) is not int:
            raise TypeError(
                f"hidden_dim must be exact int (no subclass), got {type(self.hidden_dim).__name__}"
            )
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be int >= 1, got {self.hidden_dim!r}")
        if isinstance(self.n_horizons, bool):
            raise ValueError(
                f"UnifiedHorizonHead supports {SUPPORTED_HORIZON_COUNTS} canonical horizon slots, "
                f"got n_horizons={self.n_horizons}"
            )
        if type(self.n_horizons) is not int:
            raise TypeError(
                f"n_horizons must be exact int (no subclass), got {type(self.n_horizons).__name__}"
            )
        if self.n_horizons not in SUPPORTED_HORIZON_COUNTS:
            raise ValueError(
                f"UnifiedHorizonHead supports {SUPPORTED_HORIZON_COUNTS} canonical horizon slots, "
                f"got n_horizons={self.n_horizons}"
            )
        if tuple(self.quantile_levels) != CANONICAL_QUANTILE_LEVELS:
            raise ValueError(
                "UnifiedHorizonHead requires the exact canonical 19-quantile grid "
                f"{CANONICAL_QUANTILE_LEVELS}, got {self.quantile_levels!r}"
            )
        if not math.isfinite(self.eps_ruin) or not (1e-12 <= self.eps_ruin < 0.1):
            raise ValueError(f"eps_ruin must be finite in [1e-12, 0.1), got {self.eps_ruin}")
        if isinstance(self.smooth_recovery_leak, bool) or not isinstance(
            self.smooth_recovery_leak, (int, float)
        ):
            raise TypeError(
                f"smooth_recovery_leak must be float in (0, 1], got {self.smooth_recovery_leak!r}"
            )
        leak_f = float(self.smooth_recovery_leak)
        if not math.isfinite(leak_f) or not (0.0 < leak_f <= 1.0):
            raise ValueError(f"smooth_recovery_leak must be finite in (0, 1], got {leak_f!r}")
        for fname in (
            "log_return_bound",
            "delta_scale",
            "min_quantile_step",
            "delta_softcap",
            "expm1_log_clamp",
            "vr_min",
            "vr_max",
            "horizon_scale_ref_sigma",
            "horizon_scale_floor",
        ):
            raw_v = getattr(self, fname)
            if isinstance(raw_v, bool) or not isinstance(raw_v, (int, float)):
                raise TypeError(f"{fname} must be a finite float > 0, got {raw_v!r}")
            val = float(raw_v)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{fname} must be finite and > 0, got {val!r}")
        if self.horizon_scales is not None:
            if not isinstance(self.horizon_scales, tuple) or len(self.horizon_scales) != int(
                self.n_horizons
            ):
                raise ValueError(
                    f"horizon_scales must be a tuple of length {self.n_horizons}, "
                    f"got {self.horizon_scales!r}"
                )
            for s_v in self.horizon_scales:
                if isinstance(s_v, bool) or not isinstance(s_v, (int, float)):
                    raise TypeError(
                        f"horizon_scales entries must be finite positive floats, got {s_v!r}"
                    )
                if not math.isfinite(float(s_v)) or float(s_v) <= 0.0:
                    raise ValueError(
                        f"horizon_scales entries must be finite positive floats, got {s_v!r}"
                    )
        if float(self.log_return_bound) < 1e-6:
            raise ValueError(
                f"log_return_bound ({self.log_return_bound}) too small for safe FP64/FP32 "
                "scaling (0.5 * log_return_bound must stay well above subnormal underflow); "
                "require >= 1e-6"
            )
        if float(self.vr_max) <= float(self.vr_min):
            raise ValueError(f"vr_max ({self.vr_max}) must exceed vr_min ({self.vr_min})")
        if float(self.expm1_log_clamp) > 80.0:
            raise ValueError(
                f"expm1_log_clamp ({self.expm1_log_clamp}) exceeds FP32-safe bound 80.0 "
                "(expm1(x) overflows IEEE FP32 above ~88.7)"
            )
        # Forward uses softplus(cap * tanh(raw / cap)) <= softplus(cap) = cap + log1p(exp(-cap))
        # (which is >= log(2) even as cap -> 0!), so bound using true softplus(cap), NEVER raw cap!
        cap_f = float(self.delta_softcap)
        max_softplus = cap_f + math.log1p(math.exp(-cap_f))
        max_q_abs = float(self.log_return_bound) + 9.0 * (
            float(self.delta_scale) * max_softplus + float(self.min_quantile_step)
        )
        if not math.isfinite(max_q_abs) or max_q_abs > 1e6:
            raise ValueError(
                f"Configured max |quantile| ({max_q_abs:.3e}) exceeds safe finite bound 1e6"
            )
        # IEEE-754 FP32 ULP at max_q_abs is <= 1.192e-7 * max(1, max_q_abs); require >= 8x ULP
        min_safe_step = 1e-6 * max(1.0, max_q_abs)
        if float(self.min_quantile_step) < min_safe_step:
            raise ValueError(
                f"min_quantile_step ({self.min_quantile_step}) too small for strict FP32 "
                f"monotonicity at max |q|~{max_q_abs:.2f}; require >= {min_safe_step:.3e}"
            )


@dataclass(frozen=True)
class UnifiedHorizonOutput:
    """Structured output emitted by ``UnifiedHorizonHead`` over all 10 horizons & 19 quantiles."""

    quantiles_log: Tensor  # (..., 10, 19), strictly increasing along last dim
    mu_log_quadrature: Tensor  # (..., 10), sum_j omega_j * quantiles_log[..., j]
    mu_log_telescoped: Tensor  # (..., 10), cumulative log-increments along each branch
    branch_log_increments: Tensor  # (..., 10), direct predicted step increments
    expected_simple_return: Tensor  # (..., 10), exact Jensen quadrature + ruin mixture
    p_ruin: Tensor  # (..., 10), in [0, 1]
    ruin_logits: Tensor  # (..., 10)
    ruin_recovery_factor: Tensor  # (..., 10), in [0, eps_ruin]
    p_abstain: Tensor  # (..., 10), in [0, 1]
    abstain_logits: Tensor  # (..., 10)
    confidence: Tensor  # (..., 10), 1 - p_abstain in [0, 1]
    horizon_names: tuple[str, ...] = CANONICAL_HORIZON_SLOTS
    horizon_ids: tuple[HorizonId, ...] = CANONICAL_HORIZON_IDS_10
    horizon_slots_12: tuple[HorizonSlot12, ...] = CANONICAL_HORIZON_SLOTS_12_FOR_10
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS
    eps_ruin: float = EPS_RUIN_DEFAULT
    expm1_log_clamp: float = 10.0
    vr_min: float = 0.25
    vr_max: float = 4.0
    horizon_scales: tuple[float, ...] | None = None

    @property
    def n_horizons(self) -> int:
        """Number of horizon slots emitted by this output (10 or 12)."""
        return len(self.horizon_names)

    @property
    def horizon_codes_contract(self) -> tuple[str, ...]:
        """Contract horizon codes (``CANONICAL_12_HORIZON_CODES`` on 12H, e.g. ``H_1M``)."""
        if self.n_horizons == NUM_CANONICAL_12_HORIZONS:
            return CANONICAL_12_HORIZON_CODES
        return tuple(
            normalize_horizon_code_12(nm, vocabulary="strict") for nm in self.horizon_names
        )

    def slot_index(self, horizon: HorizonId | HorizonSlot12 | HorizonSlot | str) -> int:
        """Resolve any horizon code/alias (incl. ``H_O2O``, ``H_1MIN``, ``H_1M``) to its slot."""
        hid = resolve_head_horizon_id(horizon, n_horizons=self.n_horizons)
        for idx, slot_hid in enumerate(self.horizon_ids):
            if slot_hid == hid:
                return idx
        raise ValueError(
            f"Horizon {horizon!r} (resolved {hid!r}) is not present in {self.n_horizons}-slot "
            f"UnifiedHorizonOutput (slots={self.horizon_names})"
        )


_INVERT_TAUS_FP64_CACHE: dict[tuple[str, tuple[float, ...]], Tensor] = {}


def _get_validated_taus_fp64(
    quantile_levels: tuple[float, ...],
    device: torch.device,
) -> Tensor:
    """Validate `quantile_levels` purely in Python (0 syncs) and return cached FP64 tensor."""
    q_tuple = tuple(float(t) for t in quantile_levels)
    key = (str(device), q_tuple)
    cached = _INVERT_TAUS_FP64_CACHE.get(key)
    if cached is not None:
        return cached
    if len(q_tuple) < 2:
        raise ValueError(
            "quantile_levels must contain at least 2 strictly increasing probabilities"
        )
    prev = 0.0
    for idx, tv in enumerate(q_tuple):
        if not math.isfinite(tv) or tv <= 0.0 or tv >= 1.0:
            raise ValueError(
                "quantile_levels must be finite probabilities strictly inside (0, 1)"
            )
        if idx > 0 and tv <= prev:
            raise ValueError("quantile_levels must be strictly increasing without duplicates")
        prev = tv
    taus = torch.tensor(q_tuple, dtype=torch.float64, device=device)
    if len(_INVERT_TAUS_FP64_CACHE) >= 32:
        _INVERT_TAUS_FP64_CACHE.clear()
    _INVERT_TAUS_FP64_CACHE[key] = taus
    return taus


def invert_20atom_unconditional_simple_quantiles_fp64(
    quantiles_log: Tensor,
    p_ruin: Tensor,
    ruin_recovery_factor: Tensor | float = 0.0,
    *,
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
    expm1_log_clamp: float = 10.0,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> Tensor:
    """Invert 2-component survivor-log + discrete-ruin mixture to unconditional simple quantiles.

    Evaluates ``F_mix(r) = p_ruin * 1[r >= g_rec - 1] + (1 - p_ruin) * F_surv(ln(1 + r))``
    strictly in IEEE FP64 at every target probability level ``tau`` in ``quantile_levels``:
    - For ``tau <= p_ruin``: exact ruin atom ``r_ruin = g_rec - 1``.
    - For ``tau > p_ruin``: shifted survivor level ``u_eff = (tau - p_ruin) / (1 - p_ruin)``
      inverted by piecewise-linear interpolation on ``(quantile_levels, quantiles_log)`` and
      transformed via ``max(r_ruin, expm1(clamp(q_log_eff)))``.
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
    )

    _assert_no_autocast_active("invert_20atom_unconditional_simple_quantiles_fp64")
    if check_finite is not None and type(check_finite) is not bool:
        raise TypeError(f"check_finite must be bool or None, got {type(check_finite).__name__}")
    q_chk = _assert_float_ieee_tensor(quantiles_log, "quantiles_log")
    p_chk = _assert_float_ieee_tensor(p_ruin, "p_ruin")
    if q_chk.ndim < 1 or int(q_chk.shape[-1]) != len(quantile_levels):
        raise ValueError(
            f"quantiles_log trailing dim {tuple(q_chk.shape)} != len(quantile_levels) "
            f"({len(quantile_levels)})"
        )
    if p_chk.shape != q_chk.shape[:-1]:
        raise ValueError(
            f"p_ruin shape {tuple(p_chk.shape)} != quantiles_log prefix {tuple(q_chk.shape[:-1])}"
        )
    if isinstance(expm1_log_clamp, bool) or not isinstance(expm1_log_clamp, (int, float)):
        raise TypeError(
            f"expm1_log_clamp must be a finite float in (0, 700], got {expm1_log_clamp!r}"
        )
    clamp_val = float(expm1_log_clamp)
    if not math.isfinite(clamp_val) or not (0.0 < clamp_val <= 700.0):
        raise ValueError(
            "expm1_log_clamp must be finite in (0, 700] to prevent expm1 overflow, "
            f"got {clamp_val!r}"
        )

    q64 = q_chk.to(dtype=torch.float64)
    p64 = p_chk.to(device=q64.device, dtype=torch.float64)
    dev = q64.device

    g_is_tensor = isinstance(ruin_recovery_factor, Tensor)
    if g_is_tensor:
        g_rec = _assert_float_ieee_tensor(ruin_recovery_factor, "ruin_recovery_factor").to(
            device=dev, dtype=torch.float64
        )
        g_rec = torch.broadcast_to(g_rec, p64.shape)
    else:
        g_val = float(ruin_recovery_factor)
        if not math.isfinite(g_val) or g_val < 0.0 or g_val >= 1.0:
            raise ValueError("ruin_recovery_factor must be finite in [0, 1)")
        g_rec = torch.full_like(p64, g_val)

    # Validate quantile_levels purely in Python (0 syncs) and fetch cached FP64 tensor (0 H2D)
    taus = _get_validated_taus_fp64(quantile_levels, dev)
    num_q = int(taus.shape[0])

    # Coalesce ALL tensor invariant checks into 1 on-device flag (1 sync standalone, 0 deferred)
    bad_q_fin = ~torch.isfinite(q64).all()
    bad_q_mono = (q64[..., 1:] < q64[..., :-1]).any()
    bad_p = (~torch.isfinite(p64).all()) | ((p64 < 0.0) | (p64 > 1.0)).any()
    if g_is_tensor:
        bad_g = (~torch.isfinite(g_rec).all()) | ((g_rec < 0.0) | (g_rec >= 1.0)).any()
        any_bad = bad_q_fin | bad_q_mono | bad_p | bad_g
    else:
        any_bad = bad_q_fin | bad_q_mono | bad_p

    if check_finite is False:
        if out_err_flag is not None:
            out_err_flag.bitwise_or_(
                any_bad.to(device=out_err_flag.device, dtype=out_err_flag.dtype).reshape_as(
                    out_err_flag
                )
            )
    elif bool(any_bad.item()):
        if bool(bad_q_fin.item()):
            raise ValueError(
                "NON-FINITE quantiles_log in invert_20atom_unconditional_simple_quantiles"
            )
        if bool(bad_q_mono.item()):
            raise ValueError(
                "NON-MONOTONIC quantiles_log in invert_20atom_unconditional_simple_quantiles: "
                "quantiles must be non-decreasing along the last dimension"
            )
        if bool(bad_p.item()):
            raise ValueError("p_ruin must be finite in [0, 1]")
        raise ValueError("ruin_recovery_factor must be finite in [0, 1)")

    p_exp = p64.unsqueeze(-1)
    r_ruin = (g_rec - 1.0).unsqueeze(-1)
    taus_view = taus.view(*([1] * (q64.ndim - 1)), num_q)

    is_ruin_q = taus_view <= p_exp
    denom = torch.where(is_ruin_q, torch.ones_like(p_exp), (1.0 - p_exp).clamp(min=1e-15))
    u_eff = torch.where(is_ruin_q, torch.zeros_like(taus_view), (taus_view - p_exp) / denom)

    idx_hi = torch.searchsorted(taus, u_eff.contiguous(), right=False).clamp(1, num_q - 1)
    idx_lo = idx_hi - 1
    tau_lo = taus[idx_lo]
    tau_hi = taus[idx_hi]
    q_lo = torch.gather(q64, dim=-1, index=idx_lo)
    q_hi = torch.gather(q64, dim=-1, index=idx_hi)
    weight = (u_eff - tau_lo) / (tau_hi - tau_lo)
    q_log_eff = q_lo + weight * (q_hi - q_lo)

    r_surv = torch.expm1(q_log_eff.clamp(min=-clamp_val, max=clamp_val))
    r_surv = torch.maximum(r_surv, r_ruin)
    return torch.where(is_ruin_q, r_ruin.expand_as(r_surv), r_surv)


# ---------------------------------------------------------------------------
# UnifiedHorizonHead Module
# ---------------------------------------------------------------------------


class UnifiedHorizonHead(nn.Module):
    """Multi-horizon distributional prediction head across all 10 TradingView slots & 19 quantiles.

    Never generates horizon forecasts by multiplying a 1-day return by ``sqrt(h)``. Each of the
    10 slots receives dedicated parameters, strictly ordered 19-quantile spacing via FP64-safe
    softplus + cumsum, discrete ruin mass ``p_ruin``, selective abstention ``p_abstain``, and
    explicit branch log-increments for exact log-space telescoping consistency.
    """

    def __init__(
        self,
        config: UnifiedHorizonHeadConfig | None = None,
        *,
        hidden_dim: int | None = None,
        n_horizons: int | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = UnifiedHorizonHeadConfig(
                hidden_dim=128 if hidden_dim is None else int(hidden_dim),
                n_horizons=NUM_CANONICAL_HORIZONS if n_horizons is None else int(n_horizons),
            )
        else:
            if hidden_dim is not None and int(hidden_dim) != config.hidden_dim:
                raise ValueError(
                    f"Conflicting hidden_dim={hidden_dim} vs config.hidden_dim={config.hidden_dim}"
                )
            if n_horizons is not None and int(n_horizons) != config.n_horizons:
                raise ValueError(
                    f"Conflicting n_horizons={n_horizons} vs config.n_horizons={config.n_horizons}"
                )
        self.config = config
        self.hidden_dim = int(config.hidden_dim)
        self.n_horizons = int(config.n_horizons)
        self.horizon_names: tuple[str, ...] = (
            CANONICAL_12_HORIZONS
            if self.n_horizons == NUM_CANONICAL_12_HORIZONS
            else CANONICAL_HORIZON_SLOTS
        )
        self.horizon_ids: tuple[HorizonId, ...] = (
            CANONICAL_HORIZON_IDS_12
            if self.n_horizons == NUM_CANONICAL_12_HORIZONS
            else CANONICAL_HORIZON_IDS_10
        )
        self.horizon_slots_12: tuple[HorizonSlot12, ...] = (
            CANONICAL_HORIZON_SLOTS_12
            if self.n_horizons == NUM_CANONICAL_12_HORIZONS
            else CANONICAL_HORIZON_SLOTS_12_FOR_10
        )
        session_eqs = (
            HORIZON_12_SESSION_EQUIVALENTS
            if self.n_horizons == NUM_CANONICAL_12_HORIZONS
            else HORIZON_SESSION_EQUIVALENTS
        )
        self.n_quantiles = len(config.quantile_levels)
        self.n_lo = MEDIAN_QUANTILE_INDEX  # 9 lower increments
        self.n_hi = self.n_quantiles - 1 - self.n_lo  # 9 upper increments

        self.register_buffer(
            "taus_fp64",
            torch.tensor(config.quantile_levels, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "quad_weights_fp64",
            torch.tensor(
                compute_canonical_quadrature_weights(config.quantile_levels), dtype=torch.float64
            ),
            persistent=False,
        )
        self.register_buffer(
            "horizon_sessions_fp64",
            torch.tensor(session_eqs, dtype=torch.float64),
            persistent=False,
        )
        from mars_titan.v15.families.dataset_era_adapter import LEGAL_FM8_PARTITION_IDS

        fm8_legal_lut = torch.zeros((128,), dtype=torch.bool)
        fm8_cpu_shifted_lut = torch.full((129,), 2, dtype=torch.int64)
        fm8_cpu_shifted_lut[0] = 0
        for code in LEGAL_FM8_PARTITION_IDS:
            fm8_legal_lut[int(code)] = True
            fm8_cpu_shifted_lut[int(code) + 1] = 1
        self.register_buffer("_fm8_legal_lut", fm8_legal_lut, persistent=False)
        self.register_buffer("_fm8_cpu_shifted_lut", fm8_cpu_shifted_lut, persistent=False)
        self.register_buffer(
            "_fm8_cpu_probe", torch.zeros((2,), dtype=torch.int64), persistent=False
        )

        # Overflow-safe input RMSNorm + projections (strict FP32 parameters)
        self.in_norm_weight = nn.Parameter(torch.ones(self.hidden_dim, dtype=torch.float32))
        self.q_median_head = nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float32)
        self.q_delta_lo_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_lo, dtype=torch.float32
        )
        self.q_delta_hi_head = nn.Linear(
            self.hidden_dim, self.n_horizons * self.n_hi, dtype=torch.float32
        )

        # Direct log-return increment head for branch-wise additive log-space telescoping
        self.log_inc_head = nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float32)

        # Discrete ruin probability & conditional recovery factor heads
        self.ruin_head = nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float32)
        self.recovery_head = nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float32)

        # Selective abstention logit head
        self.abstain_head = nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float32)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.ones_(self.in_norm_weight)
            for mod in (
                self.q_median_head,
                self.q_delta_lo_head,
                self.q_delta_hi_head,
                self.log_inc_head,
                self.ruin_head,
                self.recovery_head,
                self.abstain_head,
            ):
                nn.init.normal_(mod.weight, mean=0.0, std=0.01)
                nn.init.zeros_(mod.bias)
            # Financially sensible priors: low initial ruin (~0.5%), interior recovery, neutral abst
            nn.init.constant_(self.ruin_head.bias, -5.3)
            nn.init.constant_(self.recovery_head.bias, -1.0)
            nn.init.constant_(self.abstain_head.bias, 0.0)
            if self.config.use_gaussian_gap_init:
                # U-02 opt-in: calibrate per-horizon initial quantile spacing to Gaussian gaps
                scales = (
                    self.config.horizon_scales
                    if self.config.horizon_scales is not None
                    else _compute_default_horizon_scales(
                        self.n_horizons,
                        ref_sigma=float(self.config.horizon_scale_ref_sigma),
                        floor=float(self.config.horizon_scale_floor),
                    )
                )
                width_scale = min(1.0, 128.0 / float(self.hidden_dim))
                for m_head in (
                    self.q_median_head,
                    self.q_delta_lo_head,
                    self.q_delta_hi_head,
                    self.log_inc_head,
                    self.ruin_head,
                    self.recovery_head,
                    self.abstain_head,
                ):
                    m_head.weight.mul_(width_scale)
                taus_t = torch.tensor(self.config.quantile_levels, dtype=torch.float64)
                z_q = math.sqrt(2.0) * torch.erfinv(2.0 * taus_t - 1.0)
                lo_gaps = (z_q[1 : self.n_lo + 1] - z_q[: self.n_lo]).flip(dims=[0])
                hi_gaps = z_q[self.n_lo + 1 :] - z_q[self.n_lo : -1]
                d_scale = float(self.config.delta_scale)
                min_step = float(self.config.min_quantile_step)
                cap = float(self.config.delta_softcap)

                def _gap_to_raw_bias(target_gap: float) -> float:
                    sp_tgt = max((target_gap - min_step) / d_scale, 1e-6)
                    if sp_tgt > 20.0:
                        inv_sp = sp_tgt + math.log(-math.expm1(-sp_tgt))
                    else:
                        inv_sp = math.log(max(math.expm1(sp_tgt), 1e-15))
                    u = max(-0.98, min(0.98, inv_sp / cap))
                    return cap * math.atanh(u)

                lo_b = torch.empty((self.n_horizons, self.n_lo), dtype=torch.float32)
                hi_b = torch.empty((self.n_horizons, self.n_hi), dtype=torch.float32)
                for h_idx, s_h in enumerate(scales):
                    for j in range(self.n_lo):
                        lo_b[h_idx, j] = float(
                            _gap_to_raw_bias(float(s_h) * float(lo_gaps[j].item()))
                        )
                    for j in range(self.n_hi):
                        hi_b[h_idx, j] = float(
                            _gap_to_raw_bias(float(s_h) * float(hi_gaps[j].item()))
                        )
                self.q_delta_lo_head.bias.copy_(
                    lo_b.reshape(-1).to(self.q_delta_lo_head.bias.device)
                )
                self.q_delta_hi_head.bias.copy_(
                    hi_b.reshape(-1).to(self.q_delta_hi_head.bias.device)
                )

    @staticmethod
    def reconstruct_total_19q(
        idio_quantiles_19: Tensor,
        factor_loadings: Tensor,
        factor_cov: Tensor,
        *,
        factor_mean: Tensor | None = None,
        valid_mask: Tensor | None = None,
        era_tag: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        method: Literal["exact_convolution", "gaussian_variance_add"] = "exact_convolution",
        check_finite: bool = True,
    ) -> Tensor:
        """Certified ``FE-4`` hook: reconstruct total-return 19Q quantiles from idio 19Q."""
        from mars_titan.v15.kernels.triton_v15_fe_and_targets import (
            reconstruct_total_19q_from_idio_fp64,
        )

        return reconstruct_total_19q_from_idio_fp64(
            idio_quantiles_19,
            factor_loadings,
            factor_cov,
            factor_mean=factor_mean,
            valid_mask=valid_mask,
            era_tag=era_tag,
            fm8_partition_id=fm8_partition_id,
            method=method,
            check_finite=check_finite,
        )

    def _assemble_branch_telescoped_mu(self, branch_inc_64: Tensor) -> Tensor:
        """Assemble additive log-space telescoped means along clock-consistent disjoint branches.

        - 10-slot mode:
          - Intraday active-session clock: ``H_5M -> H_15M -> H_1H -> H_4H`` (slots 0..3)
          - Inter-session close-to-close clock: ``H_1D -> H_1W -> H_1M -> H_3M -> H_1Y`` (4,6..9)
          - Standalone executable open-to-open clock: ``H_O2O`` (slot 5)
        - 12-slot superset (P1-15 — strictly resets at ``H_1D`` so daily loss never leaks into
          masked pre-1992 intraday increments!):
          - Intraday active-session clock: ``H_1MIN..H_4H`` (slots 0..5)
          - Inter-session close-to-close clock: ``H_1D -> H_1W -> H_1MTH -> H_3MTH -> H_1Y``
            (slots 6, 8..11)
          - Standalone executable open-to-open clock: ``H_O2O`` (slot 7)
        """
        slots: list[Tensor | None] = [None] * self.n_horizons

        if self.n_horizons == NUM_CANONICAL_12_HORIZONS:
            for branch in TELESCOPING_12_BRANCHES:
                acc = branch_inc_64[..., branch[0]]
                slots[branch[0]] = acc
                for idx in branch[1:]:
                    acc = acc + branch_inc_64[..., idx]
                    slots[idx] = acc
            slots[int(HorizonSlot12.H_O2O)] = branch_inc_64[..., int(HorizonSlot12.H_O2O)]
            return torch.stack([s for s in slots if s is not None], dim=-1)

        # 10-slot canonical mode: intraday additive chain
        acc = branch_inc_64[..., INTRADAY_TELESCOPING_BRANCH[0]]
        slots[INTRADAY_TELESCOPING_BRANCH[0]] = acc
        for idx in INTRADAY_TELESCOPING_BRANCH[1:]:
            acc = acc + branch_inc_64[..., idx]
            slots[idx] = acc

        # Standalone executable O2O branch
        slots[int(HorizonSlot.H_O2O)] = branch_inc_64[..., int(HorizonSlot.H_O2O)]

        # Inter-session additive chain (reset cleanly at H_1D)
        acc_d = branch_inc_64[..., INTERSESSION_TELESCOPING_BRANCH[0]]
        slots[INTERSESSION_TELESCOPING_BRANCH[0]] = acc_d
        for idx in INTERSESSION_TELESCOPING_BRANCH[1:]:
            acc_d = acc_d + branch_inc_64[..., idx]
            slots[idx] = acc_d

        return torch.stack([s for s in slots if s is not None], dim=-1)

    def forward(
        self,
        hidden: Tensor,
        *,
        factor_loadings: Tensor | None = None,
        factor_cov: Tensor | None = None,
        factor_mean: Tensor | None = None,
        fm8_partition_id: Tensor | None = None,
        factor_valid_mask: Tensor | None = None,
        factor_reconstruct_method: Literal[
            "exact_convolution", "gaussian_variance_add"
        ] = "exact_convolution",
        check_finite: bool | None = None,
        out_err_flag: Tensor | None = None,
    ) -> UnifiedHorizonOutput:
        """Decode 10/12 horizons & 19 strictly non-crossing quantiles from ``hidden (..., D)``."""
        from mars_titan.v15.families.dataset_era_adapter import (
            _SIGNED_INT_DTYPES,
            LEGAL_FM8_PARTITION_IDS,
            _assert_no_autocast_active,
            _latch_trace_hub_from_device_flag,
            _record_or_raise_device_flag,
            attach_strict_fp32_backward_guard,
        )

        _assert_no_autocast_active("UnifiedHorizonHead.forward")
        if hidden.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                f"UnifiedHorizonHead requires IEEE FP32/FP64 input (U01), got {hidden.dtype}"
            )
        if hidden.ndim < 2 or int(hidden.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden must have shape (..., {self.hidden_dim}), got {tuple(hidden.shape)}"
            )

        orig_dtype = hidden.dtype
        prefix_shape = hidden.shape[:-1]

        # Validate fm8_partition_id and build branchless zero-sync active mask BEFORE finite check
        # so NaN/±Inf strictly inside FM-8 == -1 PAD rows are quarantined without false errors.
        fm8_active_prefix: Tensor | None = None
        if fm8_partition_id is not None:
            if not isinstance(fm8_partition_id, Tensor):
                raise TypeError(
                    "fm8_partition_id must be a signed integer torch.Tensor, "
                    f"got {type(fm8_partition_id).__name__}"
                )
            if fm8_partition_id.dtype not in _SIGNED_INT_DTYPES:
                raise TypeError(
                    "fm8_partition_id must have signed integer dtype (int8/int16/int32/int64), "
                    f"got {fm8_partition_id.dtype}"
                )
            fm8_t = fm8_partition_id.to(device=hidden.device, dtype=torch.int64)
            if tuple(fm8_t.shape) == tuple(prefix_shape):
                fm8_aligned = fm8_t
            elif fm8_t.ndim == 1 and int(fm8_t.shape[0]) == int(prefix_shape[0]):
                fm8_aligned = fm8_t.view(int(prefix_shape[0]), *([1] * (len(prefix_shape) - 1)))
            elif fm8_t.ndim == 1 and int(fm8_t.shape[0]) == int(prefix_shape[-1]):
                fm8_aligned = fm8_t.view(*([1] * (len(prefix_shape) - 1)), int(prefix_shape[-1]))
            else:
                raise ValueError(
                    f"fm8_partition_id shape {tuple(fm8_t.shape)} incompatible with "
                    f"hidden prefix {tuple(prefix_shape)}"
                )

            lut = self._fm8_legal_lut
            if lut.device != fm8_aligned.device:
                lut = lut.to(device=fm8_aligned.device)
            is_pad = fm8_aligned == -1
            in_lut_range = (fm8_aligned >= 0) & (fm8_aligned < 128)
            safe_idx = torch.where(in_lut_range, fm8_aligned, torch.zeros_like(fm8_aligned))
            is_legal_active = in_lut_range & lut[safe_idx]
            illegal_fm8 = ~(is_pad | is_legal_active)

            if fm8_aligned.device.type == "cpu" and out_err_flag is None:
                flat_p = fm8_aligned.reshape(-1)
                if flat_p.numel() > 0:
                    shifted_lut = self._fm8_cpu_shifted_lut
                    probe = self._fm8_cpu_probe
                    if shifted_lut.device != fm8_aligned.device:
                        shifted_lut = shifted_lut.to(device=fm8_aligned.device)
                    if probe.device != fm8_aligned.device:
                        probe = probe.to(device=fm8_aligned.device)
                    in_shift_range = (flat_p >= -1) & (flat_p < 128)
                    idx_shifted = torch.where(
                        in_shift_range, flat_p + 1, torch.full_like(flat_p, 129)
                    )
                    try:
                        mapped = torch.index_select(shifted_lut, 0, idx_shifted)
                        _ = torch.index_select(probe, 0, mapped)
                    except (IndexError, RuntimeError) as exc:
                        _latch_trace_hub_from_device_flag(
                            illegal_fm8.any(), "ILLEGAL_FM8_PARTITION_ID", 4
                        )
                        raise ValueError(
                            "ILLEGAL_FM8_PARTITION_ID: fm8_partition_id contains code outside "
                            f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}"
                        ) from exc
            else:
                _record_or_raise_device_flag(
                    illegal_fm8.any(),
                    "ILLEGAL_FM8_PARTITION_ID: fm8_partition_id contains code outside "
                    f"{{-1}} | canonical legal FM-8 set {sorted(LEGAL_FM8_PARTITION_IDS)}",
                    out_err_flag=out_err_flag,
                    bit=4,
                    check_finite=check_finite,
                )
            fm8_active_prefix = is_legal_active

        if fm8_active_prefix is not None:
            active_nonfin = (fm8_active_prefix.unsqueeze(-1) & (~torch.isfinite(hidden))).any()
        else:
            active_nonfin = (~torch.isfinite(hidden)).any()
        _record_or_raise_device_flag(
            active_nonfin,
            "NON-FINITE hidden tensor passed to UnifiedHorizonHead",
            out_err_flag=out_err_flag,
            bit=1,
            check_finite=check_finite,
        )
        if fm8_active_prefix is not None:
            hidden_safe = torch.where(
                fm8_active_prefix.unsqueeze(-1), hidden, torch.zeros_like(hidden)
            )
        else:
            hidden_safe = hidden
        if out_err_flag is not None or check_finite is False:
            hidden_safe = torch.where(
                torch.isfinite(hidden_safe), hidden_safe, torch.zeros_like(hidden_safe)
            )

        # Overflow-safe FP64 RMSNorm followed by FP32 linear projections
        h_norm_32 = fp64_safe_rmsnorm(hidden_safe, self.in_norm_weight).to(dtype=torch.float32)

        # Smoothly bounded median & increments in FP64 so extreme tail inputs never overflow
        bound = float(self.config.log_return_bound)
        raw_med_64 = self.q_median_head(h_norm_32).to(dtype=torch.float64)
        med_64 = bound * torch.tanh(raw_med_64 / bound)  # (..., 10)

        raw_lo_64 = (
            self.q_delta_lo_head(h_norm_32)
            .view(*prefix_shape, self.n_horizons, self.n_lo)
            .to(dtype=torch.float64)
        )
        raw_hi_64 = (
            self.q_delta_hi_head(h_norm_32)
            .view(*prefix_shape, self.n_horizons, self.n_hi)
            .to(dtype=torch.float64)
        )

        cap = float(self.config.delta_softcap)
        soft_lo = fp64_safe_softplus(cap * torch.tanh(raw_lo_64 / cap))
        soft_hi = fp64_safe_softplus(cap * torch.tanh(raw_hi_64 / cap))

        d_scale = float(self.config.delta_scale)
        min_step = float(self.config.min_quantile_step)
        d_lo_64 = d_scale * soft_lo + min_step
        d_hi_64 = d_scale * soft_hi + min_step

        # Exact FP64 cumsum around median -> strictly non-crossing quantiles
        lo_cum_64 = torch.cumsum(d_lo_64, dim=-1).flip(dims=[-1])
        hi_cum_64 = torch.cumsum(d_hi_64, dim=-1)
        q_lo_64 = med_64.unsqueeze(-1) - lo_cum_64
        q_hi_64 = med_64.unsqueeze(-1) + hi_cum_64
        quantiles_64 = torch.cat([q_lo_64, med_64.unsqueeze(-1), q_hi_64], dim=-1)  # (..., H, 19)

        # Optional FE-4 idiosyncratic -> total-return 19Q convolution hook (None => 0.000e+00)
        if (factor_loadings is None) ^ (factor_cov is None):
            raise ValueError(
                "factor_loadings and factor_cov must either both be provided or both be None"
            )
        if factor_loadings is not None and factor_cov is not None:
            eff_cf = (
                (hidden_safe.device.type == "cpu") if check_finite is None else bool(check_finite)
            )
            if out_err_flag is not None:
                eff_cf = False
            quantiles_64 = self.reconstruct_total_19q(
                quantiles_64,
                factor_loadings,
                factor_cov,
                factor_mean=factor_mean,
                valid_mask=factor_valid_mask,
                fm8_partition_id=fm8_partition_id,
                method=factor_reconstruct_method,
                check_finite=eff_cf,
            ).to(dtype=torch.float64)

        # Quadrature survival mean in log space
        w_quad = self.quad_weights_fp64.to(device=hidden_safe.device)
        mu_log_quad_64 = (quantiles_64 * w_quad).sum(dim=-1)

        # Direct branch log-increments and additive telescoped log-means
        raw_inc_64 = self.log_inc_head(h_norm_32).to(dtype=torch.float64)
        inc_bound = bound * 0.5
        branch_inc_64 = inc_bound * torch.tanh(raw_inc_64 / inc_bound)
        mu_log_tele_64 = self._assemble_branch_telescoped_mu(branch_inc_64)

        # Ruin probability, recovery factor, and selective abstention in FP64
        logit_cap = 15.0
        ruin_logits_64 = logit_cap * torch.tanh(
            self.ruin_head(h_norm_32).to(dtype=torch.float64) / logit_cap
        )
        p_ruin_64 = torch.sigmoid(ruin_logits_64)

        # Endpoint-capable stretched sigmoid in [0.0, eps_ruin]: reaches EXACT 0.0 for total
        # bankruptcy (rec_logits <= -2.4) and EXACT eps_ruin for max residual recovery (P1-16).
        # Under FIX-05, training uses a smooth leaky straight-through backward outside [0, 1] so
        # forward endpoints stay exact while dead-cell gradient starvation drops to 0%.
        rec_logits_64 = logit_cap * torch.tanh(
            self.recovery_head(h_norm_32).to(dtype=torch.float64) / logit_cap
        )
        rec_raw_64 = 1.2 * torch.sigmoid(rec_logits_64) - 0.1
        if self.training and self.config.smooth_recovery_clamp:
            rec_unit_64 = _SmoothRecoveryClampSTE.apply(
                rec_raw_64, float(self.config.smooth_recovery_leak)
            )
        else:
            rec_unit_64 = torch.clamp(rec_raw_64, min=0.0, max=1.0)
        ruin_rec_64 = float(self.config.eps_ruin) * rec_unit_64

        # FIX-05: detach shared trunk h_norm_32 before abstain_head to eliminate trunk grad leak
        h_abst_32 = h_norm_32.detach() if self.config.detach_abstain_input else h_norm_32
        abstain_logits_64 = logit_cap * torch.tanh(
            self.abstain_head(h_abst_32).to(dtype=torch.float64) / logit_cap
        )
        p_abstain_64 = torch.sigmoid(abstain_logits_64)
        confidence_64 = 1.0 - p_abstain_64

        # Exact Jensen quadrature for expected simple return (§17.4 B)
        q_clamped_64 = torch.clamp(
            quantiles_64,
            min=-float(self.config.expm1_log_clamp),
            max=float(self.config.expm1_log_clamp),
        )
        e_surv_simple_64 = (torch.expm1(q_clamped_64) * w_quad).sum(dim=-1)
        expected_simple_64 = (1.0 - p_ruin_64) * e_surv_simple_64 + p_ruin_64 * (ruin_rec_64 - 1.0)

        if fm8_active_prefix is not None:
            m_h = fm8_active_prefix.unsqueeze(-1)
            m_hq = m_h.unsqueeze(-1)
            quantiles_64 = torch.where(m_hq, quantiles_64, torch.zeros_like(quantiles_64))
            mu_log_quad_64 = torch.where(m_h, mu_log_quad_64, torch.zeros_like(mu_log_quad_64))
            mu_log_tele_64 = torch.where(m_h, mu_log_tele_64, torch.zeros_like(mu_log_tele_64))
            branch_inc_64 = torch.where(m_h, branch_inc_64, torch.zeros_like(branch_inc_64))
            expected_simple_64 = torch.where(
                m_h, expected_simple_64, torch.zeros_like(expected_simple_64)
            )
            p_ruin_64 = torch.where(m_h, p_ruin_64, torch.zeros_like(p_ruin_64))
            ruin_logits_64 = torch.where(m_h, ruin_logits_64, torch.zeros_like(ruin_logits_64))
            ruin_rec_64 = torch.where(m_h, ruin_rec_64, torch.zeros_like(ruin_rec_64))
            p_abstain_64 = torch.where(m_h, p_abstain_64, torch.zeros_like(p_abstain_64))
            abstain_logits_64 = torch.where(
                m_h, abstain_logits_64, torch.zeros_like(abstain_logits_64)
            )
            confidence_64 = torch.where(m_h, confidence_64, torch.zeros_like(confidence_64))

        eff_h_scales: tuple[float, ...] | None = None
        if self.config.horizon_scale_norm:
            eff_h_scales = (
                self.config.horizon_scales
                if self.config.horizon_scales is not None
                else _compute_default_horizon_scales(
                    self.n_horizons,
                    ref_sigma=float(self.config.horizon_scale_ref_sigma),
                    floor=float(self.config.horizon_scale_floor),
                )
            )
        elif self.config.horizon_scales is not None:
            eff_h_scales = self.config.horizon_scales

        def _guard(t: Tensor) -> Tensor:
            return attach_strict_fp32_backward_guard(
                t.to(dtype=orig_dtype), "UnifiedHorizonHead.forward"
            )

        q_out = _guard(quantiles_64)
        from mars_titan.v15.tier_b.v15_observability_traces import (
            BIT_QUANTILE_CROSSING,
            get_active_v15_trace_hub,
        )

        trace_hub = get_active_v15_trace_hub()
        if trace_hub is not None and q_out.device.type != "meta" and q_out.numel() > 0:
            with torch.no_grad():
                trace_hub.record_fault_bit_nosync(
                    BIT_QUANTILE_CROSSING, (torch.diff(q_out.detach(), dim=-1) < 0.0).any()
                )
                if fm8_partition_id is not None:
                    trace_hub.record_fm8_and_era_nosync(fm8_ids=fm8_partition_id)

        return UnifiedHorizonOutput(
            quantiles_log=q_out,
            mu_log_quadrature=_guard(mu_log_quad_64),
            mu_log_telescoped=_guard(mu_log_tele_64),
            branch_log_increments=_guard(branch_inc_64),
            expected_simple_return=_guard(expected_simple_64),
            p_ruin=_guard(p_ruin_64),
            ruin_logits=_guard(ruin_logits_64),
            ruin_recovery_factor=_guard(ruin_rec_64),
            p_abstain=_guard(p_abstain_64),
            abstain_logits=_guard(abstain_logits_64),
            confidence=_guard(confidence_64),
            horizon_names=self.horizon_names,
            horizon_ids=self.horizon_ids,
            horizon_slots_12=self.horizon_slots_12,
            quantile_levels=self.config.quantile_levels,
            eps_ruin=float(self.config.eps_ruin),
            expm1_log_clamp=float(self.config.expm1_log_clamp),
            vr_min=float(self.config.vr_min),
            vr_max=float(self.config.vr_max),
            horizon_scales=eff_h_scales,
        )


# ---------------------------------------------------------------------------
# Pure-PyTorch FP64 Loss Functions: CRPS_mix + Pinball + Telescoping + Ruin
# ---------------------------------------------------------------------------


def _validate_bool_mask(
    mask: Tensor,
    expected_shape: tuple[int, ...],
    name: str,
    device: torch.device,
) -> Tensor:
    """Enforce strict ``torch.bool`` dtype & exact shape on public loss masks (no NaN->True)."""
    if not isinstance(mask, Tensor) or mask.dtype != torch.bool:
        got_t = mask.dtype if isinstance(mask, Tensor) else type(mask).__name__
        raise TypeError(f"{name} must be a torch.bool Tensor, got {got_t}")
    if tuple(mask.shape) != tuple(expected_shape):
        raise ValueError(f"{name} shape {tuple(mask.shape)} != expected {tuple(expected_shape)}")
    return mask.to(device=device)


def pinball_loss_fp64(
    quantiles_log: Tensor,
    target_log: Tensor,
    *,
    mask_log: Tensor | None = None,
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
    horizon_scales: Tensor | tuple[float, ...] | None = None,
    horizon_scale_floor: float = 1e-4,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> Tensor:
    """Strictly proper 19-quantile pinball loss computed in FP64 with safe empty-mask guard."""
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
        _record_or_raise_device_flag,
    )

    _assert_no_autocast_active("pinball_loss_fp64")
    q64 = _assert_float_ieee_tensor(quantiles_log, "quantiles_log").to(dtype=torch.float64)
    y64 = _assert_float_ieee_tensor(target_log, "target_log").to(
        device=q64.device, dtype=torch.float64
    )
    if y64.shape != q64.shape[:-1]:
        raise ValueError(
            f"target_log shape {tuple(y64.shape)} != quantiles_log prefix {tuple(q64.shape[:-1])}"
        )

    # Replace masked non-finite targets safely before diff so masked NaN never enters backward
    if mask_log is not None:
        m64 = _validate_bool_mask(mask_log, tuple(y64.shape), "mask_log", q64.device)
        y_safe = torch.where(m64, y64, torch.zeros_like(y64))
    else:
        m64 = torch.ones_like(y64, dtype=torch.bool)
        y_safe = y64

    y_fin = torch.isfinite(y_safe)
    bad_y = (m64 & ~y_fin).any()
    _record_or_raise_device_flag(
        bad_y,
        "NON-FINITE active target_log passed to pinball_loss_fp64",
        out_err_flag=out_err_flag,
        bit=2,
        check_finite=check_finite,
    )
    if out_err_flag is not None or check_finite is False:
        # CE-6: Exclude non-finite active targets from m64 denominator (zero -23.22% dilution!).
        m64 = m64 & y_fin
        y_safe = torch.where(m64, y_safe, torch.zeros_like(y_safe))

    taus = _get_cached_device_fp64_vector(q64.device, tuple(float(t) for t in quantile_levels))
    zero_64 = q64.new_zeros(())
    q_safe = torch.where(m64.unsqueeze(-1), q64, zero_64)
    diff = y_safe.unsqueeze(-1) - q_safe  # (..., H, 19)
    pinball = torch.maximum(taus * diff, (taus - 1.0) * diff).mean(dim=-1)  # (..., H)
    if horizon_scales is not None and pinball.ndim >= 1:
        s_h = _resolve_horizon_scales_tensor(
            horizon_scales,
            n_horizons=int(pinball.shape[-1]),
            device=q64.device,
            floor=horizon_scale_floor,
            check_finite=check_finite,
            out_err_flag=out_err_flag,
        )
        if s_h is not None:
            pinball = pinball / s_h

    return _branchless_masked_mean(pinball, m64.to(dtype=torch.float64))


def _crps_step_cdf_oq_fp64(atoms: Tensor, masses: Tensor, y_safe: Tensor) -> Tensor:
    """Exact ``O(Q log Q)`` discrete energy score matching ``O(Q^2)`` forward AND subgradients.

    Uses the exact tie-aware strict order-statistic identity:
        ``0.5 * sum_{k,l} m_k m_l |a_k - a_l| = sum_k m_k * a_k * (F_{<}(a_k) - F_{>}(a_k))``
    where ``F_{<}(a_k)`` sums masses of atoms strictly less than ``a_k`` and ``F_{>}(a_k)`` sums
    masses strictly greater than ``a_k``. Both forward values AND backward subgradients w.r.t.
    ``(atoms, masses, y_safe)`` match the naive ``O(Q^2)`` energy score even when all quantiles
    collapse to a single point (no ``Q-1`` quantile zero-gradient starvation, ``#2695 P1-4``).
    """
    a_sorted, order = torch.sort(atoms, dim=-1)
    m_sorted = torch.gather(masses, dim=-1, index=order)
    a_det = a_sorted.detach().contiguous()
    q_max = max(int(a_det.shape[-1]) - 1, 0)
    first_idx = torch.searchsorted(a_det, a_det, right=False).clamp(0, q_max)
    last_idx = (torch.searchsorted(a_det, a_det, right=True) - 1).clamp(0, q_max)
    c_inc = torch.cumsum(m_sorted, dim=-1)
    c_exc = c_inc - m_sorted
    total_m = c_inc[..., -1:]
    f_strict_lt = torch.gather(c_exc, dim=-1, index=first_idx)
    f_strict_gt = total_m - torch.gather(c_inc, dim=-1, index=last_idx)
    term1 = (m_sorted * torch.abs(a_sorted - y_safe.unsqueeze(-1))).sum(dim=-1)
    a0 = a_sorted[..., :1].detach()
    shift = torch.where(torch.isfinite(a0), a0, a0.new_zeros(()))
    term2 = (m_sorted * (a_sorted - shift) * (f_strict_lt - f_strict_gt)).sum(dim=-1)
    return torch.clamp(term1 - term2, min=0.0)


def _sqf_linear_seg_integral_fp64(
    al: Tensor,
    ar: Tensor,
    fl: Tensor,
    fr: Tensor,
    y_exp: Tensor,
) -> Tensor:
    """Exact ``integral_{al}^{ar} (F(x) - 1[x >= y])^2 dx`` for linear ``F`` from ``fl`` to ``fr``.

    On collapsed segments (``ar == al``), assigns exact endpoint ``u_y in {0, 0.5, 1}`` from
    ``y`` vs ``0.5 * (al + ar)`` so every knot retains its exact non-zero linear subgradient.
    """
    span = ar - al
    pos_span = span > 0.0
    safe_span = torch.where(pos_span, span, torch.ones_like(span))
    mid = 0.5 * (al + ar)
    uy_deg = torch.where(
        y_exp > mid,
        torch.ones_like(span),
        torch.where(y_exp < mid, torch.zeros_like(span), torch.full_like(span, 0.5)),
    )
    uy = torch.where(pos_span, torch.clamp((y_exp - al) / safe_span, 0.0, 1.0), uy_deg)
    fm = fl + (fr - fl) * uy
    int_lo = uy * (fl.pow(2) + fl * fm + fm.pow(2)) / 3.0
    gm = fm - 1.0
    gr = fr - 1.0
    int_hi = (1.0 - uy) * (gm.pow(2) + gm * gr + gr.pow(2)) / 3.0
    return span * (int_lo + int_hi)


def _crps_sqf_linear_fp64(
    x_ruin: Tensor,
    x_surv: Tensor,
    p_ruin: Tensor,
    quantile_levels: tuple[float, ...],
    y_safe: Tensor,
) -> Tensor:
    """Closed-form ``FP64`` CRPS for piecewise-linear surviving quantile function + ruin atom.

    Splits every surviving segment ``[s_k, s_{k+1}]`` at the ruin atom ``a_0 = g_rec - 1`` so the
    exact mixture CDF ``F_mix(x) = p_ruin * 1[x >= a_0] + (1 - p_ruin) * F_surv_sqf(x)`` is
    integrated cleanly even when ``a_0`` crosses inside or above ``[s_0, s_{Q-1}]``, preserving
    exact non-zero ``d(CRPS)/d(rec)`` AND avoiding collapsed-quantile zero-grad starvation
    (``#2695 P1-4``).
    """
    dev = x_surv.device
    taus = _get_cached_device_fp64_vector(dev, tuple(float(t) for t in quantile_levels))
    # Sort surviving knots safely without asymmetric torch.maximum zero-grad trapping
    x_s, _ = torch.sort(x_surv, dim=-1)
    p_e = p_ruin.unsqueeze(-1)
    surv_w = 1.0 - p_e
    a0 = x_ruin.squeeze(-1)
    a0_e = a0.unsqueeze(-1)
    s0 = x_s[..., 0]
    s_last = x_s[..., -1]
    y_exp = y_safe.unsqueeze(-1)

    # Gap below s_0 when a_0 < s_0: constant CDF = p_ruin on [a_0, s_0]
    lo_edge = torch.minimum(a0, s0)
    ruin_lo_span = _sqf_linear_seg_integral_fp64(lo_edge, s0, p_ruin, p_ruin, y_safe)
    # Gap above s_{Q-1} when a_0 > s_{Q-1}: constant CDF = 1 - p_ruin on [s_{Q-1}, a_0]
    hi_edge = torch.maximum(a0, s_last)
    surv_scalar = 1.0 - p_ruin
    ruin_hi_span = _sqf_linear_seg_integral_fp64(s_last, hi_edge, surv_scalar, surv_scalar, y_safe)

    # Split each surviving linear segment [al, ar] at a0_c = clamp(a0, al, ar):
    # - left [al, a0_c] has x < a0: F_mix = (1 - p_ruin) * tau(x)
    # - right [a0_c, ar] has x >= a0: F_mix = p_ruin + (1 - p_ruin) * tau(x)
    al = x_s[..., :-1]
    ar = x_s[..., 1:]
    span = ar - al
    pos_span = span > 0.0
    safe_span = torch.where(pos_span, span, torch.ones_like(span))
    tl = taus[:-1]
    tr = taus[1:]
    mid_s = 0.5 * (al + ar)
    ua_deg = torch.where(
        a0_e > mid_s,
        torch.ones_like(span),
        torch.where(a0_e < mid_s, torch.zeros_like(span), torch.full_like(span, 0.5)),
    )
    ua = torch.where(pos_span, torch.clamp((a0_e - al) / safe_span, 0.0, 1.0), ua_deg)
    a0_c = torch.where(
        a0_e <= al,
        al,
        torch.where(a0_e >= ar, ar, a0_e.expand_as(al)),
    )
    t_mid = tl + (tr - tl) * ua
    left_int = _sqf_linear_seg_integral_fp64(al, a0_c, surv_w * tl, surv_w * t_mid, y_exp)
    right_int = _sqf_linear_seg_integral_fp64(
        a0_c, ar, p_e + surv_w * t_mid, p_e + surv_w * tr, y_exp
    )
    interior = (left_int + right_int).sum(dim=-1)

    # Smooth symmetric tail distances outside [min(a0, s0), max(a0, s_{Q-1})]
    tail_lo = torch.relu(lo_edge - y_safe)
    tail_hi = torch.relu(y_safe - hi_edge)
    return torch.clamp(tail_lo + ruin_lo_span + interior + ruin_hi_span + tail_hi, min=0.0)


def crps_mix_loss_fp64(
    quantiles_log: Tensor,
    p_ruin: Tensor,
    ruin_recovery_factor: Tensor,
    target_simple: Tensor,
    *,
    mask_valid: Tensor | None = None,
    quantile_levels: tuple[float, ...] = CANONICAL_QUANTILE_LEVELS,
    expm1_log_clamp: float = 10.0,
    crps_mode: Literal["discrete_q2", "discrete_oq", "sqf_linear"] = "discrete_q2",
    horizon_scales: Tensor | tuple[float, ...] | None = None,
    horizon_scale_floor: float = 1e-4,
    use_fused_kernel: bool | None = None,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> Tensor:
    """Exact strictly proper discrete-continuous mixture ``CRPS_mix`` in FP64 (§17.4 B, §17.5.5).

    Scores the exact 20-atom mixture distribution in simple-return space:
        ``F_mix(x) = p_ruin*1[x >= g_rec-1] + (1-p_ruin)*sum_j omega_j*1[x >= expm1(q_j)]``
    using the exact closed-form energy score identity:
        ``CRPS(F_mix, y) = sum_k m_k |x_k - y| - 0.5 * sum_k sum_l m_k m_l |x_k - x_l| >= 0``.
    Dispatches to the certified ``K3-CRPS-FZ0`` kernel (``fused_crps_mix_fz0_loss_fp32``)
    on strict ``torch.float32`` CUDA inputs (or when ``use_fused_kernel=True``).
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
        _record_or_raise_device_flag,
    )

    _assert_no_autocast_active("crps_mix_loss_fp64")
    if crps_mode not in ("discrete_q2", "discrete_oq", "sqf_linear"):
        raise ValueError(
            f"Unsupported crps_mode={crps_mode!r}; "
            "expected 'discrete_q2', 'discrete_oq', or 'sqf_linear'"
        )
    if use_fused_kernel is not None and type(use_fused_kernel) is not bool:
        raise TypeError(
            f"use_fused_kernel must be bool or None, got {type(use_fused_kernel).__name__}"
        )

    q_in = _assert_float_ieee_tensor(quantiles_log, "quantiles_log")
    p_in = _assert_float_ieee_tensor(p_ruin, "p_ruin")
    rec_in = _assert_float_ieee_tensor(ruin_recovery_factor, "ruin_recovery_factor")
    y_in = _assert_float_ieee_tensor(target_simple, "target_simple")

    dev = q_in.device
    expected_prefix = q_in.shape[:-1]
    if (
        p_in.shape != expected_prefix
        or rec_in.shape != expected_prefix
        or y_in.shape != expected_prefix
    ):
        raise ValueError(
            f"Shape mismatch in crps_mix_loss_fp64: quantiles prefix={tuple(expected_prefix)}, "
            f"p_ruin={tuple(p_in.shape)}, rec={tuple(rec_in.shape)}, target={tuple(y_in.shape)}"
        )

    if mask_valid is not None:
        m_bool = _validate_bool_mask(mask_valid, tuple(expected_prefix), "mask_valid", dev)
    else:
        m_bool = torch.ones(expected_prefix, device=dev, dtype=torch.bool)

    y_dev = y_in.to(device=dev)
    y_masked = torch.where(m_bool, y_dev, torch.zeros_like(y_dev))
    y_fin = torch.isfinite(y_masked)
    bad_y = (m_bool & ~y_fin).any()
    _record_or_raise_device_flag(
        bad_y,
        "NON-FINITE active target_simple passed to crps_mix_loss_fp64",
        out_err_flag=out_err_flag,
        bit=2,
        check_finite=check_finite,
    )
    if out_err_flag is not None or check_finite is False:
        # CE-6: Exclude non-finite active targets from m_bool denominator (zero -23.22% dilution!).
        m_bool = m_bool & y_fin
        y_masked = torch.where(m_bool, y_masked, torch.zeros_like(y_masked))

    # K3-CRPS-FZ0 certified fused kernel wiring (strict FP32, 19Q, discrete_q2)
    can_fuse = (
        crps_mode == "discrete_q2"
        and use_fused_kernel is not False
        and (dev.type == "cuda" or use_fused_kernel is True)
        and q_in.dtype == torch.float32
        and p_in.dtype == torch.float32
        and rec_in.dtype == torch.float32
        and y_in.dtype == torch.float32
        and q_in.ndim >= 1
        and int(q_in.shape[-1]) == NUM_CANONICAL_QUANTILES
        and len(quantile_levels) == NUM_CANONICAL_QUANTILES
    )
    if can_fuse:
        from mars_titan.v15.kernels.triton_v15_decision_kernels import (
            fused_crps_mix_fz0_loss_fp32,
        )

        eff_cf = (dev.type == "cpu") if check_finite is None else bool(check_finite)
        if out_err_flag is not None:
            eff_cf = False
        zero_32 = q_in.new_zeros(())
        q_32 = torch.where(m_bool.unsqueeze(-1), q_in, zero_32)
        p_32 = torch.where(m_bool, p_in.to(device=dev), zero_32).clamp(0.0, 1.0)
        rec_32 = torch.where(m_bool, rec_in.to(device=dev), zero_32)
        if horizon_scales is None:
            return fused_crps_mix_fz0_loss_fp32(
                q_32,
                p_32,
                rec_32,
                y_masked,
                mask_valid=m_bool,
                quantile_levels=quantile_levels,
                expm1_log_clamp=float(expm1_log_clamp),
                fz0_weight=0.0,
                reduction="mean",
                check_finite=eff_cf,
            ).to(dtype=torch.float64)
        crps_elem_64 = fused_crps_mix_fz0_loss_fp32(
            q_32,
            p_32,
            rec_32,
            y_masked,
            mask_valid=m_bool,
            quantile_levels=quantile_levels,
            expm1_log_clamp=float(expm1_log_clamp),
            fz0_weight=0.0,
            reduction="none",
            check_finite=eff_cf,
        ).to(dtype=torch.float64)
        s_h = _resolve_horizon_scales_tensor(
            horizon_scales,
            n_horizons=int(crps_elem_64.shape[-1]),
            device=dev,
            floor=horizon_scale_floor,
            check_finite=check_finite,
            out_err_flag=out_err_flag,
        )
        if s_h is not None:
            crps_elem_64 = crps_elem_64 / s_h
        return _branchless_masked_mean(crps_elem_64, m_bool.to(dtype=torch.float64))

    zero_64 = q_in.new_zeros((), dtype=torch.float64)
    q64 = torch.where(m_bool.unsqueeze(-1), q_in.to(dtype=torch.float64), zero_64)
    p64 = torch.where(m_bool, p_in.to(device=dev, dtype=torch.float64), zero_64).clamp(0.0, 1.0)
    rec64 = torch.where(m_bool, rec_in.to(device=dev, dtype=torch.float64), zero_64)
    y_safe = y_masked.to(dtype=torch.float64)

    # Atom locations (20 atoms): ruin atom x_0 = g_rec - 1, plus 19 surviving simple-return atoms
    x_ruin = (rec64 - 1.0).unsqueeze(-1)  # (..., H, 1)
    x_surv = torch.expm1(
        torch.clamp(q64, min=-expm1_log_clamp, max=expm1_log_clamp)
    )  # (..., H, 19)

    if crps_mode == "sqf_linear":
        crps = _crps_sqf_linear_fp64(x_ruin, x_surv, p64, quantile_levels, y_safe)
    else:
        omega = _get_cached_device_fp64_vector(
            dev, compute_canonical_quadrature_weights(quantile_levels)
        )
        atoms = torch.cat([x_ruin, x_surv], dim=-1)  # (..., H, 20)
        m_ruin = p64.unsqueeze(-1)  # (..., H, 1)
        m_surv = (1.0 - p64).unsqueeze(-1) * omega  # (..., H, 19)
        masses = torch.cat([m_ruin, m_surv], dim=-1)  # (..., H, 20)
        if crps_mode == "discrete_oq" or (dev.type != "meta" and int(y_safe.numel()) > 2560):
            # Exact O(Q log Q) tie-aware identity (matches O(Q^2) fwd & bwd to <=1e-15 while
            # avoiding [N, H, 20, 20] 4D FP64 materialization: 422 MiB -> ~30 MiB at N=2048!)
            crps = _crps_step_cdf_oq_fp64(atoms, masses, y_safe)
        else:
            term1 = (masses * torch.abs(atoms - y_safe.unsqueeze(-1))).sum(dim=-1)
            pair_dist = torch.abs(atoms.unsqueeze(-1) - atoms.unsqueeze(-2))  # (..., H, 20, 20)
            pair_mass = masses.unsqueeze(-1) * masses.unsqueeze(-2)
            term2 = 0.5 * (pair_mass * pair_dist).sum(dim=(-1, -2))
            crps = torch.clamp(term1 - term2, min=0.0)

    if horizon_scales is not None and crps.ndim >= 1:
        s_h = _resolve_horizon_scales_tensor(
            horizon_scales,
            n_horizons=int(crps.shape[-1]),
            device=dev,
            floor=horizon_scale_floor,
            check_finite=check_finite,
            out_err_flag=out_err_flag,
        )
        if s_h is not None:
            crps = crps / s_h

    return _branchless_masked_mean(crps, m_bool.to(dtype=torch.float64))


def telescoping_consistency_loss_fp64(
    output: UnifiedHorizonOutput,
    *,
    mask_log: Tensor | None = None,
    vr_min: float = 0.25,
    vr_max: float = 4.0,
    w_vr_barrier: float = 0.1,
    huber_delta: float = 0.05,
) -> Tensor:
    """Log-space telescoping consistency + soft dispersion variance-ratio barrier in FP64.

    1. Reconciles the cumulative additive log-increment branch mean ``mu_log_telescoped`` against
       the 19-quantile quadrature mean ``mu_log_quadrature`` via Huber loss (log-space additive
       consistency across intraday ``5m->15m->1h->4h`` and inter-session ``1d->1w->1m->3m->1y``,
       leaving ``H_O2O`` on its own independent branch).
    2. Applies a soft variance-ratio barrier strictly outside ``[vr_min, vr_max]`` (``[0.25, 4.0]``)
       on consecutive branch horizons without ever forcing ``y1 * sqrt(h)`` scaling!
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
    )

    _assert_no_autocast_active("telescoping_consistency_loss_fp64")
    if (
        isinstance(huber_delta, bool)
        or not math.isfinite(float(huber_delta))
        or float(huber_delta) <= 0.0
    ):
        raise ValueError(f"huber_delta must be finite and > 0, got {huber_delta!r}")
    if isinstance(vr_min, bool) or not math.isfinite(float(vr_min)) or float(vr_min) <= 0.0:
        raise ValueError(f"vr_min must be finite and > 0, got {vr_min!r}")
    if isinstance(vr_max, bool) or not math.isfinite(float(vr_max)) or float(vr_max) <= 0.0:
        raise ValueError(f"vr_max must be finite and > 0, got {vr_max!r}")
    if float(vr_min) > float(vr_max):
        raise ValueError(f"vr_min ({vr_min!r}) must be <= vr_max ({vr_max!r})")
    if (
        isinstance(w_vr_barrier, bool)
        or not math.isfinite(float(w_vr_barrier))
        or float(w_vr_barrier) < 0.0
    ):
        raise ValueError(f"w_vr_barrier must be finite and >= 0, got {w_vr_barrier!r}")

    mu_q = _assert_float_ieee_tensor(output.mu_log_quadrature, "output.mu_log_quadrature").to(
        dtype=torch.float64
    )
    mu_t = _assert_float_ieee_tensor(output.mu_log_telescoped, "output.mu_log_telescoped").to(
        dtype=torch.float64
    )
    q64 = _assert_float_ieee_tensor(output.quantiles_log, "output.quantiles_log").to(
        dtype=torch.float64
    )
    dev = mu_q.device
    zero_64 = mu_q.new_zeros(())
    one_64 = mu_q.new_ones(())

    if mask_log is not None:
        m_bool = _validate_bool_mask(mask_log, tuple(mu_q.shape), "mask_log", dev)
        mu_q_safe = torch.where(m_bool, mu_q, zero_64)
        mu_t_safe = torch.where(m_bool, mu_t, zero_64)
        q64_safe = torch.where(m_bool.unsqueeze(-1), q64, zero_64)
    else:
        m_bool = torch.ones_like(mu_q, dtype=torch.bool)
        mu_q_safe = mu_q
        mu_t_safe = mu_t
        q64_safe = q64

    err = mu_q_safe - mu_t_safe
    abs_err = torch.abs(err)
    huber = torch.where(
        abs_err <= huber_delta,
        0.5 * err.pow(2) / huber_delta,
        abs_err - 0.5 * huber_delta,
    )

    if mask_log is not None:
        reconcile_loss = _branchless_masked_mean(huber, m_bool.to(dtype=torch.float64))
    else:
        reconcile_loss = huber.mean()

    # Soft variance-ratio barrier on IQR^2 along clock-consistent branches (0 in [0.25, 4.0])
    n_h = int(q64.shape[-2])
    if n_h == NUM_CANONICAL_12_HORIZONS:
        branches: tuple[tuple[int, ...], ...] = TELESCOPING_12_BRANCHES
        sess_eq = HORIZON_12_SESSION_EQUIVALENTS
    elif n_h == NUM_CANONICAL_HORIZONS:
        branches = (INTRADAY_TELESCOPING_BRANCH, INTERSESSION_TELESCOPING_BRANCH)
        sess_eq = HORIZON_SESSION_EQUIVALENTS
    else:
        raise ValueError(
            f"Unsupported horizon dimension {n_h}; expected one of {SUPPORTED_HORIZON_COUNTS}"
        )

    iqr = (q64_safe[..., Q75_INDEX] - q64_safe[..., Q25_INDEX]).clamp(min=1e-4)  # (..., H)
    vr_penalties: list[Tensor] = []
    log_vr_min = math.log(float(vr_min))
    log_vr_max = math.log(float(vr_max))
    for branch in branches:
        for i_short, i_long in zip(branch[:-1], branch[1:], strict=True):
            dt_ratio = sess_eq[i_long] / sess_eq[i_short]
            pair_bool = m_bool[..., i_short] & m_bool[..., i_long]
            iqr_s = torch.where(pair_bool, iqr[..., i_short], one_64)
            iqr_l = torch.where(pair_bool, iqr[..., i_long], one_64)
            vr = (iqr_l / i_short_safe(iqr_s)).pow(2) / dt_ratio
            log_vr = torch.log(vr.clamp(min=1e-8))
            # Soft log-barrier strictly outside [vr_min, vr_max] (zero H2D syncs)
            below = torch.relu(log_vr_min - log_vr)
            above = torch.relu(log_vr - log_vr_max)
            pair_pen = below.pow(2) + above.pow(2)
            pair_mask = pair_bool.to(dtype=torch.float64)
            vr_penalties.append(_branchless_masked_mean(pair_pen, pair_mask))

    vr_loss = torch.stack(vr_penalties).mean() if vr_penalties else (mu_q_safe * 0.0).sum()
    return reconcile_loss + float(w_vr_barrier) * vr_loss


def i_short_safe(x: Tensor) -> Tensor:
    return x.clamp(min=1e-4)


def derive_horizon_validity_mask_from_batch(
    batch: TypedEraBatch,
    *,
    n_horizons: int = NUM_CANONICAL_HORIZONS,
    cutoff_ts_ns: int | None = None,
) -> Tensor:
    """Derive contract-faithful horizon validity mask ``(B, T, N, H)`` from ``TypedEraBatch``.

    Enforces:
    1. Row active validity (`batch.valid_mask`, excluding padding sentinel `-1`).
    2. Intraday availability: slots `H_5M..H_4H` (10-slot) or `H_1M..H_4H` (12-slot) are masked
       ``False`` whenever ``presence_flags[..., INTRADAY_STREAM_IDX] == ERA_ABSENT_FLAG``
       (e.g., all pre-1992 US rows and ``CRSP_PORTFOLIO_1926`` portfolios!).
    3. ``H_O2O`` requires executable open-to-open bars (masked ``False`` on
       ``CRSP_PORTFOLIO_1926``).
    4. Label maturity: when ``batch.label_avail_ts_ns`` is present, masks cells immature relative
       to ``cutoff_ts_ns`` (or ``< SEAL_CUTOFF_TS_NS`` in ``MODE_A_PRE2024``).
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        EARLIEST_VALID_TS_NS,
        ERA_ABSENT_FLAG,
        ERA_SPECS,
        FRESH_FLAG,
        INT64_MIN,
        INTRADAY_STREAM_IDX,
        LEGAL_MARKET_INSTRUMENT_PAIRS,
        MODERN_2000_START_TS_NS,
        PADDING_ASSET_UID,
        SEAL_CUTOFF_TS_NS,
        DataMode,
        DatasetEra,
        InstrumentType,
        _assert_int_tensor,
        _cpu_safe_any,
        _cpu_safe_masked_min_int,
        _cpu_safe_masked_unique_ints,
        enforce_mode_a_seal,
        infer_era_presence_and_reason,
        parse_data_mode,
        parse_dataset_era,
        validate_asset_uid_range,
        validate_original_market_and_instrument,
    )

    if n_horizons not in SUPPORTED_HORIZON_COUNTS:
        raise ValueError(
            f"Unsupported n_horizons={n_horizons}; expected {SUPPORTED_HORIZON_COUNTS}"
        )
    if cutoff_ts_ns is not None and (
        isinstance(cutoff_ts_ns, bool) or not isinstance(cutoff_ts_ns, int)
    ):
        raise TypeError(f"cutoff_ts_ns must be int or None, got {type(cutoff_ts_ns).__name__}")

    batch_era = parse_dataset_era(batch.dataset_era)
    batch_mode = parse_data_mode(batch.data_mode)
    era_spec = ERA_SPECS[batch_era]

    b, t, n = batch.shape_btn
    dev = batch.valid_mask.device
    if batch.valid_mask.dtype != torch.bool:
        raise TypeError(
            f"TypedEraBatch valid_mask must have torch.bool dtype, got {batch.valid_mask.dtype}"
        )
    uid_ts = _assert_int_tensor(batch.asset_uid, "batch.asset_uid").to(device=dev)
    mkt_ts = _assert_int_tensor(batch.market_id, "batch.market_id").to(device=dev)
    inst_ts = _assert_int_tensor(batch.instrument_type, "batch.instrument_type").to(device=dev)
    dec_ts = _assert_int_tensor(batch.decision_ts_ns, "batch.decision_ts_ns").to(device=dev)
    if not (uid_ts.shape == mkt_ts.shape == inst_ts.shape == dec_ts.shape == (b, t, n)):
        raise ValueError("TypedEraBatch metadata shapes do not match (B, T, N)")

    expected_valid = uid_ts != PADDING_ASSET_UID
    valid_bool = batch.valid_mask.to(device=dev, dtype=torch.bool)
    if valid_bool.shape != (b, t, n) or not bool(torch.equal(valid_bool, expected_valid)):
        raise ValueError("TypedEraBatch valid_mask inconsistent with asset_uid != -1")
    validate_asset_uid_range(uid_ts, valid_bool)

    has_any_valid = _cpu_safe_any(valid_bool)
    if has_any_valid:
        # Reject duplicate active asset_uid per (b, t) session (parity with DatasetEraAdapter)
        if uid_ts.device.type == "cpu":
            u_np_chk = uid_ts.detach().numpy()
            vm_np_chk = valid_bool.detach().numpy()
            for b_i in range(b):
                for t_i in range(t):
                    uv_np = u_np_chk[b_i, t_i][vm_np_chk[b_i, t_i]]
                    if uv_np.size > 1:
                        us_np = np.sort(uv_np)
                        if bool(np.any(us_np[1:] == us_np[:-1])):
                            raise ValueError(
                                f"DUPLICATE ASSET_UID VIOLATION at (b={b_i}, t={t_i}): each "
                                "active asset in a session must have a unique 64-bit asset_uid"
                            )
        else:
            for b_i in range(b):
                for t_i in range(t):
                    u_valid = uid_ts[b_i, t_i][valid_bool[b_i, t_i]]
                    if u_valid.numel() > 1:
                        u_sorted, _ = torch.sort(u_valid)
                        if bool((u_sorted[1:] == u_sorted[:-1]).any().item()):
                            raise ValueError(
                                f"DUPLICATE ASSET_UID VIOLATION at (b={b_i}, t={t_i}): each "
                                "active asset in a session must have a unique 64-bit asset_uid"
                            )
        min_dec = _cpu_safe_masked_min_int(dec_ts, valid_bool)
        if min_dec < EARLIEST_VALID_TS_NS:
            raise ValueError(
                f"Active decision_ts_ns {min_dec} precedes earliest valid era "
                f"1926-01-01Z ({EARLIEST_VALID_TS_NS})"
            )
        if batch_era == DatasetEra.DATASET_2000 and min_dec < MODERN_2000_START_TS_NS:
            raise ValueError(
                f"dataset_2000 rejects pre-2000 timestamp {min_dec} "
                f"(< {MODERN_2000_START_TS_NS}); use dataset_1926 for century data"
            )
        validate_original_market_and_instrument(mkt_ts, inst_ts, valid_bool)
        allowed_mkts = {int(m) for m in era_spec.allowed_markets}
        allowed_insts = {int(i) for i in era_spec.allowed_instruments}
        pair_keys = _cpu_safe_masked_unique_ints(mkt_ts * 16 + inst_ts, valid_bool)
        for pkey in pair_keys:
            m_val = int(pkey) // 16
            i_val = int(pkey) % 16
            if (m_val, i_val) not in LEGAL_MARKET_INSTRUMENT_PAIRS:
                raise ValueError(
                    f"FM-8 ILLEGAL PAIR: (market_id={m_val}, instrument_type={i_val}) "
                    "is not a legal jurisdiction/instrument combination"
                )
            if m_val not in allowed_mkts:
                raise ValueError(
                    f"FM-8 ERA VIOLATION: market_id={m_val} is not allowed in "
                    f"{batch_era.value} (allowed={sorted(allowed_mkts)})"
                )
            if i_val not in allowed_insts:
                raise ValueError(
                    f"FM-8 INSTRUMENT VIOLATION: instrument_type={i_val} is not allowed in "
                    f"{batch_era.value} (allowed={sorted(allowed_insts)})"
                )

    pub_ts: Tensor | None = None
    if batch.public_avail_ts_ns is not None:
        pub_ts = _assert_int_tensor(batch.public_avail_ts_ns, "batch.public_avail_ts_ns").to(
            device=dev
        )
        if pub_ts.shape != (b, t, n):
            raise ValueError(f"batch.public_avail_ts_ns shape {tuple(pub_ts.shape)} != {(b, t, n)}")
        if has_any_valid:
            if _cpu_safe_masked_min_int(pub_ts, valid_bool) < EARLIEST_VALID_TS_NS:
                raise ValueError(
                    "INVALID PUBLIC AVAILABILITY TIMESTAMP: active public_avail_ts_ns precedes "
                    f"1926-01-01Z ({EARLIEST_VALID_TS_NS})"
                )
            if _cpu_safe_any(valid_bool & (pub_ts > dec_ts)):
                raise ValueError(
                    "CAUSAL LOOKAHEAD VIOLATION: active public_avail_ts_ns > decision_ts_ns"
                )

    pres_ts = _assert_int_tensor(batch.presence_flags, "batch.presence_flags").to(device=dev)
    if pres_ts.ndim != 4 or pres_ts.shape[:3] != (b, t, n):
        raise ValueError(
            f"TypedEraBatch presence_flags shape {tuple(pres_ts.shape)} incompatible with "
            f"(B={b}, T={t}, N={n}, M)"
        )
    if _cpu_safe_any((pres_ts < ERA_ABSENT_FLAG) | (pres_ts > FRESH_FLAG)):
        raise ValueError("TypedEraBatch presence_flags must lie in {-1, 0, +1}")

    mask = valid_bool.unsqueeze(-1).expand(b, t, n, n_horizons).clone()

    expected_pres, _ = infer_era_presence_and_reason(
        dataset_era=batch_era,
        decision_ts_ns=dec_ts,
        market_id=mkt_ts,
        instrument_type=inst_ts,
        valid_mask=valid_bool,
    )
    # Mask ALL horizons False when stream 0 (prices_daily) is omitted, flagged ERA_ABSENT (-1),
    # or structurally absent (e.g. pre-2017 CRYPTO)!
    if int(pres_ts.shape[-1]) > 0:
        daily_ok = (pres_ts[..., 0] != ERA_ABSENT_FLAG) & (expected_pres[..., 0] != ERA_ABSENT_FLAG)
    else:
        daily_ok = torch.zeros((b, t, n), dtype=torch.bool, device=dev)
    mask &= daily_ok.unsqueeze(-1)

    # Mask intraday slots where intraday_1m is omitted (num_modality_streams <= 2), flagged
    # ERA_ABSENT (-1), or structurally absent for the row's (era, market, instrument, date)!
    intra_slots = (
        INTRADAY_12_SUBBRANCH
        if n_horizons == NUM_CANONICAL_12_HORIZONS
        else INTRADAY_TELESCOPING_BRANCH
    )
    if INTRADAY_STREAM_IDX < int(pres_ts.shape[-1]):
        intraday_ok = (pres_ts[..., INTRADAY_STREAM_IDX] != ERA_ABSENT_FLAG) & (
            expected_pres[..., INTRADAY_STREAM_IDX] != ERA_ABSENT_FLAG
        )
    else:
        intraday_ok = torch.zeros((b, t, n), dtype=torch.bool, device=dev)
    for s_idx in intra_slots:
        mask[..., s_idx] &= intraday_ok

    # Mask H_O2O on CRSP_PORTFOLIO_1926 rows (portfolios lack executable open-to-open tape)
    is_kf = inst_ts == int(InstrumentType.CRSP_PORTFOLIO_1926)
    o2o_slot = int(
        HorizonSlot12.H_O2O if n_horizons == NUM_CANONICAL_12_HORIZONS else HorizonSlot.H_O2O
    )
    mask[..., o2o_slot] &= ~is_kf

    # Maturity cutoff & strict physical horizon duration check: canonical label contract requires
    # decision <= entry < exit <= settlement <= availability with at least each horizon's physical
    # active duration elapsing before cutoff (and before explicit 4D per-horizon label_avail_ts_ns,
    # blocking D+1ns and late-Dec 2023 H_1Y under Mode A!).
    from mars_titan.v15.families.dataset_era_adapter import MarketId

    eff_cutoff = cutoff_ts_ns
    if eff_cutoff is not None:
        if isinstance(eff_cutoff, bool) or not isinstance(eff_cutoff, int):
            raise TypeError(f"cutoff_ts_ns must be an int or None, got {type(eff_cutoff).__name__}")
        if batch_mode == DataMode.MODE_A_PRE2024 and eff_cutoff >= SEAL_CUTOFF_TS_NS:
            raise ValueError(
                f"MODE_A_PRE2024 SEAL VIOLATION: cutoff_ts_ns={eff_cutoff} >= "
                f"SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS}, 2024-01-01T00:00:00Z)"
            )
    elif batch_mode == DataMode.MODE_A_PRE2024:
        eff_cutoff = SEAL_CUTOFF_TS_NS - 1

    min_ns = 60 * 1_000_000_000
    hr_ns = 3600 * 1_000_000_000
    day_ns = 86_400 * 1_000_000_000
    if n_horizons == NUM_CANONICAL_12_HORIZONS:
        min_dur_eq = (
            1 * min_ns,
            5 * min_ns,
            15 * min_ns,
            30 * min_ns,
            60 * min_ns,
            240 * min_ns,
            20 * hr_ns,
            24 * hr_ns,
            7 * day_ns,
            29 * day_ns,
            87 * day_ns,
            360 * day_ns,
        )
        min_dur_cry = (
            1 * min_ns,
            5 * min_ns,
            15 * min_ns,
            30 * min_ns,
            60 * min_ns,
            240 * min_ns,
            24 * hr_ns,
            24 * hr_ns,
            7 * day_ns,
            30 * day_ns,
            90 * day_ns,
            365 * day_ns,
        )
    else:
        min_dur_eq = (
            5 * min_ns,
            15 * min_ns,
            60 * min_ns,
            240 * min_ns,
            20 * hr_ns,
            24 * hr_ns,
            7 * day_ns,
            29 * day_ns,
            87 * day_ns,
            360 * day_ns,
        )
        min_dur_cry = (
            5 * min_ns,
            15 * min_ns,
            60 * min_ns,
            240 * min_ns,
            24 * hr_ns,
            24 * hr_ns,
            7 * day_ns,
            30 * day_ns,
            90 * day_ns,
            365 * day_ns,
        )
    is_cry = mkt_ts == int(MarketId.CRYPTO)

    if eff_cutoff is not None:
        mask &= (dec_ts < int(eff_cutoff)).unsqueeze(-1)
        i64_min = -(1 << 63)
        i64_max = (1 << 63) - 1
        eff_c = int(eff_cutoff)
        for h_i in range(n_horizons):
            lim_eq = eff_c - min_dur_eq[h_i]
            lim_cry = eff_c - min_dur_cry[h_i]
            ok_eq = (
                torch.zeros_like(valid_bool)
                if lim_eq < i64_min
                else (torch.ones_like(valid_bool) if lim_eq > i64_max else (dec_ts <= lim_eq))
            )
            ok_cry = (
                torch.zeros_like(valid_bool)
                if lim_cry < i64_min
                else (torch.ones_like(valid_bool) if lim_cry > i64_max else (dec_ts <= lim_cry))
            )
            mask[..., h_i] &= torch.where(is_cry, ok_cry, ok_eq)
    if batch.label_avail_ts_ns is not None:
        lbl_ts = _assert_int_tensor(batch.label_avail_ts_ns, "batch.label_avail_ts_ns").to(
            device=dev
        )
        enforce_mode_a_seal(
            batch_mode,
            decision_ts_ns=dec_ts,
            label_avail_ts_ns=lbl_ts,
            public_avail_ts_ns=pub_ts,
        )
        # Unknown-maturity sentinels (INT64_MIN) are ALWAYS immature & excluded in Mode A & B;
        # illegal non-INT64_MIN pre-1926 timestamps or non-causal labels (<= decision_ts_ns)
        # fail closed even on prebuilt/hand-constructed TypedEraBatch!
        is_unknown_sentinel = lbl_ts == INT64_MIN
        known_maturity = lbl_ts >= EARLIEST_VALID_TS_NS
        if lbl_ts.ndim == 4:
            if lbl_ts.shape[:3] != (b, t, n):
                raise ValueError(
                    f"TypedEraBatch label_avail_ts_ns spatial shape {tuple(lbl_ts.shape[:3])} "
                    f"!= {(b, t, n)}"
                )
            if int(lbl_ts.shape[-1]) != n_horizons:
                raise ValueError(
                    f"MATURITY CLOCK HORIZON MISMATCH: batch.label_avail_ts_ns has "
                    f"{int(lbl_ts.shape[-1])} horizons != head n_horizons={n_horizons}; "
                    "refusing to silently skip maturity masking"
                )
            active_lbl = valid_bool.unsqueeze(-1).expand_as(lbl_ts)
            if _cpu_safe_any(active_lbl & (~is_unknown_sentinel) & (~known_maturity)):
                raise ValueError(
                    "INVALID LABEL MATURITY TIMESTAMP: active label_avail_ts_ns precedes "
                    f"1926-01-01Z ({EARLIEST_VALID_TS_NS}) and is not INT64_MIN"
                )
            if _cpu_safe_any(
                active_lbl & (~is_unknown_sentinel) & (lbl_ts <= dec_ts.unsqueeze(-1))
            ):
                raise ValueError(
                    "LABEL CAUSALITY VIOLATION: active label_avail_ts_ns <= decision_ts_ns"
                )
            mask &= known_maturity
            # Enforce per-horizon minimum physical duration against explicit 4D label_avail_ts_ns
            # (overflow-safe subtraction on known_maturity >= EARLIEST_VALID_TS_NS).
            for h_i in range(n_horizons):
                lbl_safe_h = torch.where(
                    known_maturity[..., h_i],
                    lbl_ts[..., h_i],
                    torch.zeros_like(lbl_ts[..., h_i]),
                )
                ok_lbl_eq = (lbl_safe_h - min_dur_eq[h_i]) >= dec_ts
                ok_lbl_cry = (lbl_safe_h - min_dur_cry[h_i]) >= dec_ts
                mask[..., h_i] &= torch.where(is_cry, ok_lbl_cry, ok_lbl_eq)
            if eff_cutoff is not None:
                mask &= lbl_ts <= int(eff_cutoff)
        elif lbl_ts.ndim == 3:
            if lbl_ts.shape != (b, t, n):
                raise ValueError(
                    f"TypedEraBatch label_avail_ts_ns shape {tuple(lbl_ts.shape)} != {(b, t, n)}"
                )
            if _cpu_safe_any(valid_bool & (~is_unknown_sentinel) & (~known_maturity)):
                raise ValueError(
                    "INVALID LABEL MATURITY TIMESTAMP: active label_avail_ts_ns precedes "
                    f"1926-01-01Z ({EARLIEST_VALID_TS_NS}) and is not INT64_MIN"
                )
            if _cpu_safe_any(valid_bool & (~is_unknown_sentinel) & (lbl_ts <= dec_ts)):
                raise ValueError(
                    "LABEL CAUSALITY VIOLATION: active label_avail_ts_ns <= decision_ts_ns"
                )
            mask &= known_maturity.unsqueeze(-1)
            if eff_cutoff is not None:
                mask &= (lbl_ts <= int(eff_cutoff)).unsqueeze(-1)
        else:
            raise ValueError(
                f"Expected batch.label_avail_ts_ns of rank 3 or 4, got shape {tuple(lbl_ts.shape)}"
            )
    else:
        enforce_mode_a_seal(
            batch_mode,
            decision_ts_ns=dec_ts,
            public_avail_ts_ns=pub_ts,
        )

    return mask


@dataclass(frozen=True)
class UnifiedHorizonLossBreakdown:
    """Detailed FP64 loss breakdown returned by ``compute_unified_horizon_loss``."""

    total_loss: Tensor
    crps_mix_loss: Tensor
    pinball_loss: Tensor
    telescoping_loss: Tensor
    ruin_bce_loss: Tensor
    ruin_recovery_loss: Tensor
    abstain_calibration_loss: Tensor


def compute_unified_horizon_loss(
    output: UnifiedHorizonOutput,
    *,
    target_simple: Tensor,
    target_log: Tensor | None = None,
    is_ruin_terminal: Tensor | None = None,
    mask_valid: Tensor | None = None,
    mask_log: Tensor | None = None,
    typed_batch: TypedEraBatch | None = None,
    cutoff_ts_ns: int | None = None,
    eps_ruin: float | None = None,
    w_crps: float = 1.0,
    w_pinball: float = 1.0,
    w_telescoping: float = 0.25,
    w_ruin_bce: float = 0.5,
    w_ruin_recovery: float = 0.25,
    w_abstain_cal: float = 0.1,
    abstain_error_threshold: float = 0.05,
    ruin_recovery_norm_mode: Literal["valid", "ruin_count"] = "valid",
    horizon_scales: Tensor | tuple[float, ...] | None = None,
    horizon_scale_floor: float = 1e-4,
    crps_mode: Literal["discrete_q2", "discrete_oq", "sqf_linear"] = "discrete_q2",
    use_fused_kernel: bool | None = None,
    check_finite: bool | None = None,
    out_err_flag: Tensor | None = None,
) -> UnifiedHorizonLossBreakdown:
    """Compute complete pure-PyTorch FP64 loss for ``UnifiedHorizonHead``.

    - ``typed_batch`` (optional) automatically derives the contract-based horizon maturity &
      ``[ERA_ABSENT]=-1`` mask (intersected with ``mask_valid`` when both are given).
    - ``eps_ruin`` defaults automatically to ``output.eps_ruin`` (failing closed if caller passes
      a conflicting value) so near-ruin thresholds always match the head's own parameterization.
    - ``mask_valid`` covers all matured targets including terminal ruin (``DLRET = -100%``).
    - ``mask_log`` restricts log-space pinball & telescoping strictly to surviving returns
      (``1 + target_simple > eps_ruin``), never discarding ruin events from ``CRPS_mix`` / ruin BCE.
    - ``ruin_recovery_loss`` supervises ``ruin_recovery_factor in [0, eps_ruin]`` via FP64 Huber
      loss on terminal/near-ruin events (``G <= eps_ruin``), enabling exact ``0.0`` recovery.
    - ``abstain_calibration_loss`` trains ``abstain_logits`` with a detached error indicator
      (zero positive abstention bonus; never distorts proper scoring rules of the forecast head).
    """
    from mars_titan.v15.families.dataset_era_adapter import (
        _assert_float_ieee_tensor,
        _assert_no_autocast_active,
        _record_or_raise_device_flag,
    )

    _assert_no_autocast_active("compute_unified_horizon_loss")
    if ruin_recovery_norm_mode not in ("valid", "ruin_count"):
        raise ValueError(
            f"ruin_recovery_norm_mode must be 'valid' or 'ruin_count', "
            f"got {ruin_recovery_norm_mode!r}"
        )
    _assert_float_ieee_tensor(target_simple, "target_simple")
    if target_log is not None:
        _assert_float_ieee_tensor(target_log, "target_log")
    for out_field in (
        "quantiles_log",
        "mu_log_quadrature",
        "mu_log_telescoped",
        "expected_simple_return",
        "p_ruin",
        "ruin_logits",
        "ruin_recovery_factor",
        "p_abstain",
        "abstain_logits",
    ):
        _assert_float_ieee_tensor(getattr(output, out_field), f"output.{out_field}")

    head_eps_ruin = float(output.eps_ruin)
    if not math.isfinite(head_eps_ruin) or not (1e-12 <= head_eps_ruin < 0.1):
        raise ValueError(f"Invalid output.eps_ruin={head_eps_ruin!r}; must be in [1e-12, 0.1)")
    if eps_ruin is None:
        eff_eps_ruin = head_eps_ruin
    else:
        caller_eps = float(eps_ruin)
        if not math.isfinite(caller_eps) or not (1e-12 <= caller_eps < 0.1):
            raise ValueError(f"eps_ruin must be finite in [1e-12, 0.1), got {eps_ruin!r}")
        if not math.isclose(caller_eps, head_eps_ruin, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"CONFLICTING EPS_RUIN: caller passed eps_ruin={caller_eps} != "
                f"output.eps_ruin={head_eps_ruin}"
            )
        eff_eps_ruin = head_eps_ruin

    dev = output.quantiles_log.device
    y_simp = target_simple.to(device=dev, dtype=torch.float64)
    prefix = output.quantiles_log.shape[:-1]
    n_h = int(prefix[-1])
    if y_simp.shape != prefix:
        raise ValueError(f"target_simple shape {tuple(y_simp.shape)} != expected {tuple(prefix)}")

    batch_mask: Tensor | None = None
    if typed_batch is not None:
        raw_bm = derive_horizon_validity_mask_from_batch(
            typed_batch, n_horizons=n_h, cutoff_ts_ns=cutoff_ts_ns
        ).to(device=dev)
        batch_mask = typed_batch.restore_rank(raw_bm) if raw_bm.shape != prefix else raw_bm
        if batch_mask.shape != prefix:
            raise ValueError(
                f"Derived typed_batch horizon mask shape {tuple(batch_mask.shape)} != "
                f"{tuple(prefix)}"
            )

    if mask_valid is None and batch_mask is None:
        m_valid = torch.ones(prefix, device=dev, dtype=torch.bool)
    elif mask_valid is None:
        if batch_mask is None:
            raise RuntimeError("Internal invariant violation: batch_mask is None")
        m_valid = batch_mask
    else:
        m_valid = _validate_bool_mask(mask_valid, tuple(prefix), "mask_valid", dev)
        if batch_mask is not None:
            m_valid = m_valid & batch_mask

    y_simp_safe = torch.where(m_valid, y_simp, torch.zeros_like(y_simp))
    y_simp_fin = torch.isfinite(y_simp_safe)
    _record_or_raise_device_flag(
        (m_valid & ~y_simp_fin).any(),
        "NON-FINITE active target_simple passed to compute_unified_horizon_loss",
        out_err_flag=out_err_flag,
        bit=2,
        check_finite=check_finite,
    )
    if out_err_flag is not None or check_finite is False:
        # CE-6: Exclude non-finite active targets from m_valid denominator (zero -23.22% dilution!).
        m_valid = m_valid & y_simp_fin
        y_simp_safe = torch.where(m_valid, y_simp_safe, torch.zeros_like(y_simp_safe))

    wealth_factor = 1.0 + y_simp_safe
    near_ruin_bool = m_valid & (wealth_factor <= eff_eps_ruin)
    if is_ruin_terminal is None:
        ruin_bool = near_ruin_bool
    else:
        if not isinstance(is_ruin_terminal, Tensor) or is_ruin_terminal.dtype != torch.bool:
            got_rt = (
                is_ruin_terminal.dtype
                if isinstance(is_ruin_terminal, Tensor)
                else type(is_ruin_terminal).__name__
            )
            raise TypeError(f"is_ruin_terminal must be a torch.bool Tensor, got {got_rt}")
        if is_ruin_terminal.shape != prefix:
            raise ValueError(
                f"is_ruin_terminal shape {tuple(is_ruin_terminal.shape)} "
                f"!= expected {tuple(prefix)}"
            )
        ruin_bool = (m_valid & is_ruin_terminal.to(device=dev)) | near_ruin_bool

    if mask_log is None:
        m_log = m_valid & (~ruin_bool) & (wealth_factor > eff_eps_ruin)
    else:
        if not isinstance(mask_log, Tensor) or mask_log.dtype != torch.bool:
            got_ml = mask_log.dtype if isinstance(mask_log, Tensor) else type(mask_log).__name__
            raise TypeError(f"mask_log must be a torch.bool Tensor, got {got_ml}")
        if mask_log.shape != prefix:
            raise ValueError(f"mask_log shape {tuple(mask_log.shape)} != expected {tuple(prefix)}")
        m_log = mask_log.to(device=dev) & m_valid & (~ruin_bool) & (wealth_factor > eff_eps_ruin)

    if target_log is None:
        y_log = torch.log(wealth_factor.clamp(min=eff_eps_ruin))
    else:
        y_log_raw = target_log.to(device=dev, dtype=torch.float64)
        y_log_safe = torch.where(m_log, y_log_raw, torch.zeros_like(y_log_raw))
        y_log_fin = torch.isfinite(y_log_safe)
        _record_or_raise_device_flag(
            (m_log & ~y_log_fin).any(),
            "NON-FINITE active target_log passed to compute_unified_horizon_loss",
            out_err_flag=out_err_flag,
            bit=2,
            check_finite=check_finite,
        )
        if out_err_flag is not None or check_finite is False:
            m_log = m_log & y_log_fin
            y_log_safe = torch.where(m_log, y_log_safe, torch.zeros_like(y_log_safe))
        y_log = y_log_safe

    eff_scales = output.horizon_scales if horizon_scales is None else horizon_scales
    y_simp_for_crps = (
        y_simp_safe.to(dtype=torch.float32)
        if (
            output.quantiles_log.dtype == torch.float32
            and target_simple.dtype == torch.float32
            and (dev.type == "cuda" or use_fused_kernel is True)
            and use_fused_kernel is not False
            and crps_mode == "discrete_q2"
        )
        else y_simp_safe
    )
    loss_crps = crps_mix_loss_fp64(
        output.quantiles_log,
        output.p_ruin,
        output.ruin_recovery_factor,
        y_simp_for_crps,
        mask_valid=m_valid,
        quantile_levels=output.quantile_levels,
        expm1_log_clamp=float(output.expm1_log_clamp),
        crps_mode=crps_mode,
        horizon_scales=eff_scales,
        horizon_scale_floor=horizon_scale_floor,
        use_fused_kernel=use_fused_kernel,
        check_finite=check_finite,
        out_err_flag=out_err_flag,
    )
    loss_pinball = (
        pinball_loss_fp64(
            output.quantiles_log,
            y_log,
            mask_log=m_log,
            quantile_levels=output.quantile_levels,
            horizon_scales=eff_scales,
            horizon_scale_floor=horizon_scale_floor,
            check_finite=check_finite,
            out_err_flag=out_err_flag,
        )
        if float(w_pinball) != 0.0
        else y_simp_safe.new_zeros(())
    )
    loss_tele = telescoping_consistency_loss_fp64(
        output,
        mask_log=m_log,
        vr_min=float(output.vr_min),
        vr_max=float(output.vr_max),
    )

    # Numerically stable ruin BCE directly from logits in FP64 with exact smooth grad at logit==0!
    zero_64 = y_simp_safe.new_zeros(())
    ruin_logits_64 = torch.where(m_valid, output.ruin_logits.to(dtype=torch.float64), zero_64)
    ruin_tgt_64 = ruin_bool.to(dtype=torch.float64)
    ruin_bce_elem = F.binary_cross_entropy_with_logits(
        ruin_logits_64, ruin_tgt_64, reduction="none"
    )
    mf_valid = m_valid.to(dtype=torch.float64)
    denom_v = mf_valid.sum()
    loss_ruin = _branchless_masked_mean(ruin_bce_elem, mf_valid)

    # Conditional recovery factor Huber supervision strictly on ruin/near-ruin rows (P1-16 / FIX-05)
    # Normalizing by denom_v (default 'valid') prevents a single rare ruin cell from spiking 13-16x
    # above CRPS_mix while staying bit-identical when all valid cells are ruin events.
    rec_pred_unit = torch.where(
        ruin_bool, output.ruin_recovery_factor.to(dtype=torch.float64) / eff_eps_ruin, zero_64
    )
    rec_tgt_unit = wealth_factor.clamp(min=0.0, max=eff_eps_ruin) / eff_eps_ruin
    rec_err = rec_pred_unit - rec_tgt_unit
    rec_abs = torch.abs(rec_err)
    rec_huber = torch.where(rec_abs <= 0.1, 0.5 * rec_err.pow(2) / 0.1, rec_abs - 0.05)
    mf_ruin = ruin_bool.to(dtype=torch.float64)
    if ruin_recovery_norm_mode == "valid":
        safe_dv = torch.where(denom_v > 0.0, denom_v, torch.ones_like(denom_v))
        loss_rec = torch.where(
            denom_v > 0.0, (rec_huber * mf_ruin).sum() / safe_dv, (rec_huber * 0.0).sum()
        )
    else:
        loss_rec = _branchless_masked_mean(rec_huber, mf_ruin)

    # Detached selective abstention calibration (ZERO cash-hiding bonus; exact grad at logit==0!)
    exp_ret_det = torch.where(
        m_valid, output.expected_simple_return.detach().to(dtype=torch.float64), zero_64
    )
    abs_err_det = torch.abs(exp_ret_det - y_simp_safe)
    should_abstain_tgt = (abs_err_det > float(abstain_error_threshold)).to(dtype=torch.float64)
    abst_logits_64 = torch.where(m_valid, output.abstain_logits.to(dtype=torch.float64), zero_64)
    abst_bce_elem = F.binary_cross_entropy_with_logits(
        abst_logits_64, should_abstain_tgt, reduction="none"
    )
    loss_abst = _branchless_masked_mean(abst_bce_elem, mf_valid)

    total = (
        float(w_crps) * loss_crps
        + float(w_pinball) * loss_pinball
        + float(w_telescoping) * loss_tele
        + float(w_ruin_bce) * loss_ruin
        + float(w_ruin_recovery) * loss_rec
        + float(w_abstain_cal) * loss_abst
    )
    return UnifiedHorizonLossBreakdown(
        total_loss=total,
        crps_mix_loss=loss_crps,
        pinball_loss=loss_pinball,
        telescoping_loss=loss_tele,
        ruin_bce_loss=loss_ruin,
        ruin_recovery_loss=loss_rec,
        abstain_calibration_loss=loss_abst,
    )


__all__ = [
    "CANONICAL_12_HORIZONS",
    "CANONICAL_HORIZON_IDS_10",
    "CANONICAL_HORIZON_IDS_12",
    "CANONICAL_HORIZON_SLOTS",
    "CANONICAL_HORIZON_SLOTS_12",
    "CANONICAL_HORIZON_SLOTS_12_FOR_10",
    "CANONICAL_QUADRATURE_WEIGHTS",
    "CANONICAL_QUANTILE_LEVELS",
    "EPS_RUIN_DEFAULT",
    "HORIZON_12_SESSION_EQUIVALENTS",
    "HORIZON_12_TO_10_INDICES",
    "HORIZON_SESSION_EQUIVALENTS",
    "HorizonId",
    "HorizonSlot",
    "HorizonSlot12",
    "INTERSESSION_12_SUBBRANCH",
    "INTERSESSION_TELESCOPING_BRANCH",
    "INTRADAY_12_SUBBRANCH",
    "INTRADAY_TELESCOPING_BRANCH",
    "MEDIAN_QUANTILE_INDEX",
    "NUM_CANONICAL_12_HORIZONS",
    "NUM_CANONICAL_HORIZONS",
    "NUM_CANONICAL_QUANTILES",
    "SUPPORTED_HORIZON_COUNTS",
    "TELESCOPING_12_BRANCHES",
    "TRADINGVIEW_10_HORIZONS",
    "UnifiedHorizonHead",
    "UnifiedHorizonHeadConfig",
    "UnifiedHorizonLossBreakdown",
    "UnifiedHorizonOutput",
    "compute_canonical_quadrature_weights",
    "compute_unified_horizon_loss",
    "crps_mix_loss_fp64",
    "derive_horizon_validity_mask_from_batch",
    "extract_10_from_12_horizons",
    "fp64_safe_rmsnorm",
    "fp64_safe_softplus",
    "horizon_session_equivalents_for_market",
    "invert_20atom_unconditional_simple_quantiles_fp64",
    "pinball_loss_fp64",
    "resolve_head_horizon_id",
    "telescoping_consistency_loss_fp64",
]
