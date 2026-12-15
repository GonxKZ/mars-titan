"""Coherent Piecewise-Linear + Exponential-Tail Predictive Distribution & Astra Turn-1 Bugfixes.

Implements the core scientific prediction, calibration, causal feature, SSL, and correctness
interventions from Persistent GPT-6.3 Astra Turn 1 (`#280` / `#281` #2), engineered for:
  - Pure IEEE-754 FP32 I/O with exact upward FP64 internal math (zero sub-FP32 / TF32 / FTZ).
  - 100% branchless, zero-host-sync PyTorch hot paths (`CUDAGraph`-capturable, `0*NaN`-immune).
  - Strict `0-ULP` toggle-off compatibility (self-contained opt-in module in `scratch/`).

Components:
  1. `CoherentPiecewiseExpDistribution` & `compute_coherent_sft_loss` (`BUG-01/02/04/05/17/19/21`):
     Single coherent conditional distribution over the 9 canonical quantiles
     `(0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)` with piecewise-linear interior,
     C^1-matched exponential tails, exact mean `int_0^1 Q(u) du == m = s * f_theta`, exact
     closed-form `VaR05`, `ES05`, `p_up = 1 - F(0)`, variance, and cancellation-free continuous
     `CRPS`, supporting both location-scale reference **G** (`EXP-NEXT-1`) and conditional
     8-spacing **S** (`EXP-NEXT-2`), plus repaired SG-1 discrete CRPS comparability metric.
  2. Two-parameter `cal_stage2` calibration (`a_hat`, `k_scale`) + moving-block bootstrap lower
     bound `a_L` conservative abstention rule with 5+1 economically distinct outcome counters.
  3. Four causal `physics_v4` signals + 4 availability flags (`BUG-09/10/13/14/35`), strictly
     standardized over `feature_valid_asof` (NEVER `target_valid_mask`).
  4. Exact correctness fixes (`BUG-03` tie-safe Spearman `rankdata` + 3 receipts; `BUG-11`
     explicit-keyword `nan_to_num` `rvol` guard; `BUG-15/16` permanent `asset_ids`-aligned &
     drift-aware turnover; `BUG-39` matched `±35%` economic return clip).
  5. Forward 2-dim volatility & liquidity innovation SSL (`EXP-NEXT-3`) directly on
     `hidden[..., :2]`, hidden effective rank `r_eff`, and equal-update `TA` vs `TB` schedule.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.stats import norm as _scipy_norm
from scipy.stats import rankdata as _scipy_rankdata
from torch import Tensor, nn

# ---------------------------------------------------------------------------
# Canonical Constants (Exact IEEE-754 FP64)
# ---------------------------------------------------------------------------

CANONICAL_QUANTILE_LEVELS: tuple[float, ...] = (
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
CANONICAL_DTAUS: tuple[float, ...] = tuple(
    float(CANONICAL_QUANTILE_LEVELS[i + 1] - CANONICAL_QUANTILE_LEVELS[i])
    for i in range(len(CANONICAL_QUANTILE_LEVELS) - 1)
)
CANONICAL_NORMAL_SPACINGS_D0: tuple[float, ...] = tuple(
    float(v)
    for v in np.diff(_scipy_norm.ppf(np.asarray(CANONICAL_QUANTILE_LEVELS, dtype=np.float64)))
)
# Exact SG-1 discrete CRPS atom masses whose midpoints equal CANONICAL_QUANTILE_LEVELS (0.01..0.99).
REPAIRED_DISCRETE_CRPS_MASSES: tuple[float, ...] = (
    0.02,
    0.06,
    0.04,
    0.26,
    0.24,
    0.26,
    0.04,
    0.06,
    0.02,
)
# Fixed 7-point calibration scale grid: 2^{j/2} for j in {-2, -1, 0, 1, 2, 3, 4}.
CAL_SCALE_GRID: tuple[float, ...] = (
    0.5,
    math.sqrt(0.5),
    1.0,
    math.sqrt(2.0),
    2.0,
    math.sqrt(8.0),
    4.0,
)
# Matched to C++20 WorldStepperV3 ±35% execution clip (BUG-39).
ECONOMIC_RETURN_CLIP: float = 0.35
DEFAULT_RVOL_NAN_FILL: float = 0.02
DEFAULT_RVOL_FLOOR: float = 1e-3
DEFAULT_RVOL_CEILING: float = 0.50
DEFAULT_SPACING_EPS: float = 1e-4

_LOG2_F64: float = math.log(2.0)
_SQRT5_F64: float = math.sqrt(5.0)


# Per-device constant cache preventing per-step pageable H2D copies inside CUDAGraph capture.
_CONST_F64_CACHE: dict[tuple[str, int | None, str], Tensor] = {}


def _const_f64(key: str, values: Sequence[float], *, device: torch.device) -> Tensor:
    dev_idx = device.index if device.type == "cuda" else None
    cache_key = (device.type, dev_idx, key)
    cached = _CONST_F64_CACHE.get(cache_key)
    if cached is None:
        cached = torch.tensor(values, dtype=torch.float64, device=device)
        _CONST_F64_CACHE[cache_key] = cached
    return cached


def prewarm_coherent_dist_constants(device: torch.device) -> None:
    """Pre-populate per-device FP64 constant buffers BEFORE `torch.cuda.graph(...)` capture."""
    _const_f64("taus", CANONICAL_QUANTILE_LEVELS, device=device)
    _const_f64("dtaus", CANONICAL_DTAUS, device=device)
    _const_f64("d0", CANONICAL_NORMAL_SPACINGS_D0, device=device)
    _const_f64("disc_w", REPAIRED_DISCRETE_CRPS_MASSES, device=device)


# ---------------------------------------------------------------------------
# 4. Exact Bugfixes: BUG-11 (rvol), BUG-39 (clip), BUG-03 (Spearman), BUG-15/16 (Turnover)
# ---------------------------------------------------------------------------


def safe_rvol_scale_np(
    rvol: np.ndarray,
    *,
    nan_fill: float = DEFAULT_RVOL_NAN_FILL,
    floor: float = DEFAULT_RVOL_FLOOR,
    ceiling: float = DEFAULT_RVOL_CEILING,
) -> np.ndarray:
    """BUG-11 guard: explicit-keyword `nan_to_num` preventing 40,000x inverse-variance spikes."""
    arr = np.asarray(rvol, dtype=np.float64)
    clean = np.nan_to_num(arr, nan=float(nan_fill), posinf=float(ceiling), neginf=float(floor))
    return np.clip(clean, float(floor), float(ceiling))


def safe_rvol_scale_torch(
    rvol: Tensor,
    *,
    nan_fill: float = DEFAULT_RVOL_NAN_FILL,
    floor: float = DEFAULT_RVOL_FLOOR,
    ceiling: float = DEFAULT_RVOL_CEILING,
) -> Tensor:
    """CUDAGraph-safe detached causal scale `s = clip(nan_to_num(rvol, nan=...), lo, hi)`."""
    clean = torch.nan_to_num(
        rvol.detach().to(dtype=torch.float64),
        nan=float(nan_fill),
        posinf=float(ceiling),
        neginf=float(floor),
    )
    return torch.clamp(clean, min=float(floor), max=float(ceiling))


def clip_economic_returns_np(
    returns: np.ndarray,
    *,
    clip: float = ECONOMIC_RETURN_CLIP,
) -> np.ndarray:
    """BUG-39: match training/evaluation ±35% clip while preserving ±Inf/NaN for rejection."""
    arr = np.asarray(returns, dtype=np.float64)
    fin = np.isfinite(arr)
    safe = np.where(fin, arr, 0.0)
    return np.where(fin, np.clip(safe, -float(clip), float(clip)), arr)


def clip_economic_returns_torch(
    returns: Tensor,
    *,
    clip: float = ECONOMIC_RETURN_CLIP,
) -> Tensor:
    """BUG-39: branchless matched ±35% economic return clip preserving non-finite positions."""
    r64 = returns.to(dtype=torch.float64)
    return torch.where(
        torch.isfinite(r64), torch.clamp(r64, min=-float(clip), max=float(clip)), r64
    )


@dataclass(frozen=True)
class RankICReceipts:
    """Mandatory 3-receipt Spearman RankIC summary preventing flat-day gaming (BUG-03)."""

    conditional_rank_ic: float
    defined_day_fraction: float
    unconditional_selection_rank_ic: float
    n_eligible_days: int
    n_defined_days: int


def spearman_rank_ic_valid(
    x: np.ndarray,
    y: np.ndarray,
    valid: np.ndarray | None = None,
) -> float:
    """BUG-03 fix: tie-averaged midrank Spearman correlation (NaN on flat/constant inputs)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.shape != ya.shape:
        raise ValueError(f"Shape mismatch in spearman_rank_ic_valid: {xa.shape} vs {ya.shape}")
    if valid is not None:
        va = np.asarray(valid, dtype=bool).reshape(-1)
        if va.shape != xa.shape:
            raise ValueError(f"Valid mask shape mismatch: {va.shape} vs {xa.shape}")
        xa = xa[va]
        ya = ya[va]
    if xa.size < 3:
        return float("nan")
    if not (np.isfinite(xa).all() and np.isfinite(ya).all()):
        return float("nan")
    rx = _scipy_rankdata(xa, method="average")
    ry = _scipy_rankdata(ya, method="average")
    if float(np.ptp(rx)) == 0.0 or float(np.ptp(ry)) == 0.0:
        return float("nan")
    rx_c = rx - float(np.mean(rx))
    ry_c = ry - float(np.mean(ry))
    den = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if den <= 0.0 or not math.isfinite(den):
        return float("nan")
    return float(np.clip(float(np.dot(rx_c, ry_c)) / den, -1.0, 1.0))


def aggregate_rank_ic_receipts(
    daily_ics: Sequence[float],
    eligible_mask: Sequence[bool] | None = None,
) -> RankICReceipts:
    """Compute 3 mandatory RankIC receipts (conditional, defined fraction, unconditional 0-flat)."""
    arr = np.asarray(daily_ics, dtype=np.float64).reshape(-1)
    if eligible_mask is not None:
        elig = np.asarray(eligible_mask, dtype=bool).reshape(-1)
        if elig.shape != arr.shape:
            raise ValueError(f"eligible_mask shape {elig.shape} != daily_ics shape {arr.shape}")
        arr = arr[elig]
    n_elig = int(arr.size)
    if n_elig == 0:
        return RankICReceipts(
            conditional_rank_ic=float("nan"),
            defined_day_fraction=0.0,
            unconditional_selection_rank_ic=0.0,
            n_eligible_days=0,
            n_defined_days=0,
        )
    fin = np.isfinite(arr)
    n_def = int(np.sum(fin))
    cond = float(np.mean(arr[fin])) if n_def > 0 else float("nan")
    uncond = float(np.sum(np.where(fin, arr, 0.0)) / float(n_elig))
    return RankICReceipts(
        conditional_rank_ic=cond,
        defined_day_fraction=float(n_def) / float(n_elig),
        unconditional_selection_rank_ic=uncond,
        n_eligible_days=n_elig,
        n_defined_days=n_def,
    )


def compute_drifted_pretrade_weights_np(
    w_prev: np.ndarray,
    prev_returns: np.ndarray,
    *,
    min_gross_nav: float = 1e-6,
) -> np.ndarray:
    """BUG-16: exact frictionless single-period drifted pre-trade weights `w^-_{i,t}`."""
    wp = np.asarray(w_prev, dtype=np.float64).reshape(-1)
    rp = np.asarray(prev_returns, dtype=np.float64).reshape(-1)
    if wp.shape != rp.shape:
        raise ValueError(f"w_prev shape {wp.shape} != prev_returns shape {rp.shape}")
    rp_safe = np.where(np.isfinite(rp), rp, 0.0)
    wp_safe = np.where(np.isfinite(wp), wp, 0.0)
    nav_factor = max(1.0 + float(np.dot(wp_safe, rp_safe)), float(min_gross_nav))
    return wp_safe * (1.0 + rp_safe) / nav_factor


def compute_drifted_pretrade_weights_torch(
    w_prev: Tensor,
    prev_returns: Tensor,
    *,
    min_gross_nav: float = 1e-6,
) -> Tensor:
    """BUG-16: differentiable FP64 drifted pre-trade weights `w^-_{i,t}`."""
    if w_prev.ndim != 1 or prev_returns.ndim != 1 or w_prev.shape != prev_returns.shape:
        raise ValueError(f"1D shape mismatch: {tuple(w_prev.shape)} vs {tuple(prev_returns.shape)}")
    wp = w_prev.to(dtype=torch.float64)
    rp = torch.where(
        torch.isfinite(prev_returns), prev_returns.to(dtype=torch.float64), 0.0
    ).detach()
    nav_factor = torch.clamp(1.0 + torch.sum(wp * rp), min=float(min_gross_nav))
    return wp * (1.0 + rp) / nav_factor


def aligned_union_turnover_np(
    w_curr: np.ndarray,
    curr_ids: np.ndarray,
    w_prev: np.ndarray | None,
    prev_ids: np.ndarray | None,
    *,
    prev_returns: np.ndarray | None = None,
    cost_curr: np.ndarray | None = None,
    cost_prev: np.ndarray | None = None,
) -> tuple[float, float]:
    """BUG-15/16: exact permanent `asset_ids` union gross turnover & optional one-way cost.

    Returns `(gross_turnover, one_way_cost)` with `gross_turnover = sum_{U_t U U_{t-1}} |w^+ - w^-|`
    Non-positive IDs (`id <= 0`) are treated as padding and excluded.
    """
    wc = np.asarray(w_curr, dtype=np.float64).reshape(-1)
    ci = np.asarray(curr_ids, dtype=np.int64).reshape(-1)
    if wc.shape != ci.shape:
        raise ValueError(f"w_curr shape {wc.shape} != curr_ids shape {ci.shape}")
    c_ok = ci > 0
    wc_v = np.where(np.isfinite(wc[c_ok]), wc[c_ok], 0.0)
    ci_v = ci[c_ok]
    cc_v = (
        np.asarray(cost_curr, dtype=np.float64).reshape(-1)[c_ok]
        if cost_curr is not None
        else np.ones_like(wc_v)
    )

    if w_prev is None or prev_ids is None:
        dw0 = np.abs(wc_v)
        cc_safe = np.where(dw0 > 0.0, cc_v, 0.0)
        return float(np.sum(dw0)), float(np.sum(cc_safe * dw0))

    wp = np.asarray(w_prev, dtype=np.float64).reshape(-1)
    pi = np.asarray(prev_ids, dtype=np.int64).reshape(-1)
    if wp.shape != pi.shape:
        raise ValueError(f"w_prev shape {wp.shape} != prev_ids shape {pi.shape}")
    # Filter padded slots (prev_ids <= 0) BEFORE drifting so junk/NaN padding never poisons NAV!
    p_ok = pi > 0
    wp_v = np.where(np.isfinite(wp[p_ok]), wp[p_ok], 0.0)
    pi_v = pi[p_ok]
    if prev_returns is not None:
        rp_arr = np.asarray(prev_returns, dtype=np.float64).reshape(-1)
        if rp_arr.shape != wp.shape:
            raise ValueError(f"w_prev shape {wp.shape} != prev_returns shape {rp_arr.shape}")
        if wp_v.size > 0:
            wp_v = compute_drifted_pretrade_weights_np(wp_v, rp_arr[p_ok])
    cp_v = (
        np.asarray(cost_prev, dtype=np.float64).reshape(-1)[p_ok]
        if cost_prev is not None
        else np.ones_like(wp_v)
    )

    if ci_v.size == 0 and pi_v.size == 0:
        return 0.0, 0.0

    union = np.union1d(ci_v, pi_v)
    w_new_u = np.zeros((union.size,), dtype=np.float64)
    w_pre_u = np.zeros((union.size,), dtype=np.float64)
    c_u = np.zeros((union.size,), dtype=np.float64)

    if pi_v.size > 0:
        idx_p = np.searchsorted(union, pi_v)
        np.add.at(w_pre_u, idx_p, wp_v)
        c_u[idx_p] = cp_v
    if ci_v.size > 0:
        idx_c = np.searchsorted(union, ci_v)
        np.add.at(w_new_u, idx_c, wc_v)
        c_u[idx_c] = cc_v

    dw = np.abs(w_new_u - w_pre_u)
    c_u_safe = np.where(dw > 0.0, c_u, 0.0)
    return float(np.sum(dw)), float(np.sum(c_u_safe * dw))


def aligned_union_turnover_torch(
    w_curr: Tensor,
    curr_ids: Tensor,
    w_prev: Tensor | None,
    prev_ids: Tensor | None,
    *,
    prev_returns: Tensor | None = None,
    cost_curr: Tensor | None = None,
    cost_prev: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """BUG-15/16: branchless, differentiable, CUDAGraph-safe permanent `asset_ids` union turnover.

    Uses pairwise ID equality `[N_curr, N_prev]` (zero `torch.unique` host sync, exact `O(N^2)`
    for `N <= 1024`) to decompose `sum_{i in U_t U U_{t-1}} |w^+ - w^-|` into:
      - matched/current assets `U_t`: `|w_curr[i] - sum_{j: prev_ids[j]==curr_ids[i]} w_pre[j]|`
      - exited assets `U_{t-1} \\ U_t`: `|w_pre[j]|` for valid `prev_ids[j]` absent from `curr_ids`
    Precondition: positive entries in `curr_ids` (and in `prev_ids`) are unique permanent asset IDs;
    non-positive entries (`id <= 0`) denote padding and are masked BEFORE drift & turnover.
    Preserves exact autograd w.r.t. BOTH `w_curr` and `w_prev` (enabling 2-period cost gradients).
    """
    if w_curr.ndim != 1 or curr_ids.ndim != 1 or w_curr.shape != curr_ids.shape:
        raise ValueError(
            f"Expected 1D (w_curr, curr_ids), got {tuple(w_curr.shape)} vs {tuple(curr_ids.shape)}"
        )
    wc = w_curr.to(dtype=torch.float64)
    ci = curr_ids.to(dtype=torch.int64)
    c_valid = ci > 0
    wc_v = torch.where(c_valid, wc, 0.0)
    cc_v = (
        torch.where(c_valid, cost_curr.to(dtype=torch.float64), 0.0)
        if cost_curr is not None
        else torch.where(c_valid, 1.0, 0.0)
    )

    if w_prev is None or prev_ids is None:
        dw0 = torch.abs(wc_v)
        cc_eff = torch.where(dw0 > 0.0, cc_v, 0.0)
        return torch.sum(dw0), torch.sum(cc_eff * dw0)

    if w_prev.ndim != 1 or prev_ids.ndim != 1 or w_prev.shape != prev_ids.shape:
        raise ValueError(
            f"Expected 1D (w_prev, prev_ids), got {tuple(w_prev.shape)} vs {tuple(prev_ids.shape)}"
        )
    pi = prev_ids.to(dtype=torch.int64)
    p_valid = pi > 0
    # Sanitize padded slots (prev_ids <= 0) BEFORE drifting so NaN/junk padding never poisons NAV!
    wp_clean = torch.where(p_valid, w_prev.to(dtype=torch.float64), 0.0)
    if prev_returns is not None:
        if prev_returns.ndim != 1 or prev_returns.shape != w_prev.shape:
            raise ValueError(
                f"1D shape mismatch: {tuple(w_prev.shape)} vs {tuple(prev_returns.shape)}"
            )
        rp_clean = torch.where(p_valid, prev_returns.to(dtype=torch.float64), 0.0)
        wp_v = compute_drifted_pretrade_weights_torch(wp_clean, rp_clean)
    else:
        wp_v = wp_clean
    cp_v = (
        torch.where(p_valid, cost_prev.to(dtype=torch.float64), 0.0)
        if cost_prev is not None
        else torch.where(p_valid, 1.0, 0.0)
    )

    # Exact indicator matrix M[i, j] = 1 iff curr_ids[i] == prev_ids[j] > 0 (unique permanent IDs)
    match = (ci[:, None] == pi[None, :]) & c_valid[:, None] & p_valid[None, :]
    match_f = match.to(dtype=torch.float64)

    w_prev_on_curr = torch.matmul(match_f, wp_v)
    dw_curr = torch.where(c_valid, torch.abs(wc_v - w_prev_on_curr), 0.0)

    is_exited = p_valid & (~match.any(dim=0))
    dw_exit = torch.where(is_exited, torch.abs(wp_v), 0.0)

    gross_turnover = torch.sum(dw_curr) + torch.sum(dw_exit)
    cc_eff = torch.where(dw_curr > 0.0, cc_v, 0.0)
    cp_eff = torch.where(dw_exit > 0.0, cp_v, 0.0)
    one_way_cost = torch.sum(cc_eff * dw_curr) + torch.sum(cp_eff * dw_exit)
    return gross_turnover, one_way_cost


# ---------------------------------------------------------------------------
# 1. Coherent Piecewise-Linear + Exponential-Tail Conditional Distribution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoherentPiecewiseExpDistribution:
    """Single coherent conditional return distribution over 9 canonical quantiles (`#280` §13).

    Guarantees by construction (in pure IEEE-754 FP64):
      - `int_0^1 Q(u) du == mean` exactly (to `< 1e-15`).
      - Strictly increasing knots `q_01 < q_05 < ... < q_99` (`0` quantile crossings).
      - C^1-matched exponential tails (`beta_l = 0.25 * d_1`, `beta_r = 0.25 * d_8`).
      - Exact closed-form `VaR05`, `ES05`, `cdf(y)`, `survival(y)` (`p_up = survival(0)`),
        `variance`, and cancellation-free continuous `CRPS`.
      - 100% branchless and `CUDAGraph`-capturable.
    """

    mean: Tensor  # [..., ] FP64
    quantiles: Tensor  # [..., 9] FP64
    spacings: Tensor  # [..., 8] FP64 strictly > 0
    beta_l: Tensor  # [..., ] FP64 strictly > 0
    beta_r: Tensor  # [..., ] FP64 strictly > 0
    scale_s: Tensor  # [..., ] FP64 detached causal scale > 0
    mode: Literal["G", "S"]

    @classmethod
    def from_raw_outputs(
        cls,
        f_theta: Tensor,
        z_logits: Tensor,
        scale_s: Tensor,
        *,
        valid_mask: Tensor | None = None,
        mode: Literal["G", "S"] = "S",
        eps: float = DEFAULT_SPACING_EPS,
    ) -> CoherentPiecewiseExpDistribution:
        """Build coherent distribution from `f_theta`, `z_logits`, and causal `scale_s`."""
        if mode not in ("G", "S"):
            raise ValueError(f"mode must be 'G' or 'S', got {mode!r}")
        eps_f = float(eps)
        if not (math.isfinite(eps_f) and eps_f > 0.0):
            raise ValueError(f"eps spacing floor must be finite and > 0, got {eps!r}")
        if f_theta.shape != scale_s.shape:
            raise ValueError(
                f"BUG-17 guard: f_theta {tuple(f_theta.shape)} != scale_s {tuple(scale_s.shape)}"
            )
        if z_logits.ndim != f_theta.ndim + 1 or z_logits.shape[:-1] != f_theta.shape:
            raise ValueError(
                f"BUG-17 guard: z_logits {tuple(z_logits.shape)} != (*{tuple(f_theta.shape)}, K)"
            )
        n_sp = int(z_logits.shape[-1])
        if mode == "S" and n_sp != 8:
            raise ValueError(f"Mode 'S' requires 8 spacing logits, got {n_sp}")
        if mode == "G" and n_sp not in (1, 8):
            raise ValueError(f"Mode 'G' requires 1 or 8 spacing logits, got {n_sp}")

        dev = f_theta.device
        dtaus = _const_f64("dtaus", CANONICAL_DTAUS, device=dev)
        d0 = _const_f64("d0", CANONICAL_NORMAL_SPACINGS_D0, device=dev)
        ell = CANONICAL_QUANTILE_LEVELS[0]
        one_m_b = 1.0 - CANONICAL_QUANTILE_LEVELS[-1]

        s64 = safe_rvol_scale_torch(scale_s)
        f64 = f_theta.to(dtype=torch.float64)
        z64 = z_logits.to(dtype=torch.float64)
        if valid_mask is not None:
            if valid_mask.shape != f_theta.shape:
                raise ValueError(
                    f"BUG-17 guard: mask {tuple(valid_mask.shape)} != {tuple(f_theta.shape)}"
                )
            vm_b = valid_mask.to(dtype=torch.bool)
            f64 = torch.where(vm_b, f64, 0.0)
            z64 = torch.where(vm_b.unsqueeze(-1), z64, 0.0)
        if mode == "G":
            z_eff = z64.mean(dim=-1, keepdim=True).expand(*f_theta.shape, 8)
        else:
            z_eff = z64

        mean = s64 * f64
        sp = torch.nn.functional.softplus(z_eff)
        spacings = s64.unsqueeze(-1) * d0 * ((sp + float(eps)) / (_LOG2_F64 + float(eps)))

        zero_lead = torch.zeros_like(spacings[..., :1])
        r = torch.cat([zero_lead, torch.cumsum(spacings, dim=-1)], dim=-1)  # [..., 9]
        beta_l = ell * (spacings[..., 0] / dtaus[0])
        beta_r = one_m_b * (spacings[..., -1] / dtaus[-1])
        r_bar = (
            ell * (r[..., 0] - beta_l)
            + torch.sum(0.5 * dtaus * (r[..., :-1] + r[..., 1:]), dim=-1)
            + one_m_b * (r[..., -1] + beta_r)
        )
        quantiles = (mean - r_bar).unsqueeze(-1) + r
        return cls(
            mean=mean,
            quantiles=quantiles,
            spacings=spacings,
            beta_l=beta_l,
            beta_r=beta_r,
            scale_s=s64,
            mode=mode,
        )

    @property
    def var05(self) -> Tensor:
        """5% quantile VaR threshold `Q(0.05)`."""
        return self.quantiles[..., 1]

    @property
    def es05(self) -> Tensor:
        """Exact closed-form lower-5% Expected Shortfall `20 * int_0^{0.05} Q(u) du`."""
        ell = CANONICAL_QUANTILE_LEVELS[0]
        tau05 = CANONICAL_QUANTILE_LEVELS[1]
        dt0 = CANONICAL_DTAUS[0]
        q01 = self.quantiles[..., 0]
        q05 = self.quantiles[..., 1]
        return (ell * (q01 - self.beta_l) + 0.5 * dt0 * (q01 + q05)) / tau05

    @property
    def variance(self) -> Tensor:
        """Exact closed-form predictive variance `int_0^1 (Q(u) - m)^2 du > 0`."""
        dev = self.mean.device
        dtaus = _const_f64("dtaus", CANONICAL_DTAUS, device=dev)
        ell = CANONICAL_QUANTILE_LEVELS[0]
        one_m_b = 1.0 - CANONICAL_QUANTILE_LEVELS[-1]
        qc = self.quantiles - self.mean.unsqueeze(-1)
        v_low = ell * ((qc[..., 0] - self.beta_l) ** 2 + self.beta_l**2)
        v_mid = torch.sum(
            (dtaus / 3.0) * (qc[..., :-1] ** 2 + qc[..., :-1] * qc[..., 1:] + qc[..., 1:] ** 2),
            dim=-1,
        )
        v_hi = one_m_b * ((qc[..., -1] + self.beta_r) ** 2 + self.beta_r**2)
        return v_low + v_mid + v_hi

    @property
    def std(self) -> Tensor:
        """Exact predictive standard deviation `sqrt(Var(Q))`."""
        return torch.sqrt(self.variance)

    @property
    def p_up(self) -> Tensor:
        """Exact directional probability `P(Y > 0) = 1 - F(0)` (cancellation-free on upper tail)."""
        return self.survival(torch.zeros_like(self.mean))

    def _sanitized_view(self, ok: Tensor) -> CoherentPiecewiseExpDistribution:
        """Double-where operand sanitization on masked rows (`0*NaN` backward immunity)."""
        ok_q = ok.unsqueeze(-1)
        dev = self.mean.device
        d0 = _const_f64("d0", CANONICAL_NORMAL_SPACINGS_D0, device=dev)
        # Safe standard-normal unit knots for masked-out rows (zero gradient via torch.where)
        safe_d = d0.expand_as(self.spacings)
        safe_q = torch.cat(
            [torch.zeros_like(safe_d[..., :1]), torch.cumsum(safe_d, dim=-1)], dim=-1
        )
        return CoherentPiecewiseExpDistribution(
            mean=torch.where(ok, self.mean, 0.0),
            quantiles=torch.where(ok_q, self.quantiles, safe_q),
            spacings=torch.where(ok_q, self.spacings, safe_d),
            beta_l=torch.where(ok, self.beta_l, 1.0),
            beta_r=torch.where(ok, self.beta_r, 1.0),
            scale_s=self.scale_s,
            mode=self.mode,
        )

    def _cdf_and_survival_raw(
        self, y64: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Compute exact `(p, surv, is_low, is_hi, in_seg, t_seg)` for sanitized finite `y64`."""
        dev = self.mean.device
        taus = _const_f64("taus", CANONICAL_QUANTILE_LEVELS, device=dev)
        dtaus = _const_f64("dtaus", CANONICAL_DTAUS, device=dev)
        ell = CANONICAL_QUANTILE_LEVELS[0]
        one_m_b = 1.0 - CANONICAL_QUANTILE_LEVELS[-1]

        q0 = self.quantiles[..., 0]
        q8 = self.quantiles[..., -1]
        is_low = y64 < q0
        is_hi = y64 > q8

        z_low = torch.clamp(torch.where(is_low, (y64 - q0) / self.beta_l, 0.0), min=-700.0, max=0.0)
        p_low = ell * torch.exp(z_low)

        z_hi = torch.clamp(torch.where(is_hi, -(y64 - q8) / self.beta_r, 0.0), min=-700.0, max=0.0)
        s_hi = one_m_b * torch.exp(z_hi)
        p_hi = 1.0 - s_hi

        y_exp = y64.unsqueeze(-1)
        ge_lo = y_exp >= self.quantiles[..., :-1]
        lt_hi = y_exp < self.quantiles[..., 1:]
        in_seg = torch.cat(
            [
                ge_lo[..., :-1] & lt_hi[..., :-1],
                ge_lo[..., -1:] & (y_exp <= self.quantiles[..., -1:]),
            ],
            dim=-1,
        )
        t_seg = torch.clamp((y_exp - self.quantiles[..., :-1]) / self.spacings, min=0.0, max=1.0)
        p_mid = torch.sum(torch.where(in_seg, taus[:-1] + dtaus * t_seg, 0.0), dim=-1)

        p = torch.where(is_low, p_low, torch.where(is_hi, p_hi, p_mid))
        surv = torch.where(is_hi, s_hi, 1.0 - p)
        return p, surv, is_low, is_hi, in_seg, t_seg

    def cdf(self, y: Tensor) -> Tensor:
        """Evaluate exact strictly monotone CDF `F(y) in [0, 1]` (`F(-inf)=0`, `F(+inf)=1`)."""
        if y.shape != self.mean.shape:
            raise ValueError(
                f"BUG-17 guard: y {tuple(y.shape)} != dist.mean {tuple(self.mean.shape)}"
            )
        y64 = y.to(dtype=torch.float64)
        fin = torch.isfinite(y64)
        y_safe = torch.where(fin, y64, 0.0)
        p, _, _, _, _, _ = self._cdf_and_survival_raw(y_safe)
        is_pos_inf = torch.isposinf(y64)
        is_neg_inf = torch.isneginf(y64)
        return torch.where(fin, p, torch.where(is_pos_inf, 1.0, torch.where(is_neg_inf, 0.0, y64)))

    def survival(self, y: Tensor) -> Tensor:
        """Evaluate exact survival `S(y) = 1 - F(y) in [0, 1]` (`S(-inf)=1`, `S(+inf)=0`)."""
        if y.shape != self.mean.shape:
            raise ValueError(
                f"BUG-17 guard: y {tuple(y.shape)} != dist.mean {tuple(self.mean.shape)}"
            )
        y64 = y.to(dtype=torch.float64)
        fin = torch.isfinite(y64)
        y_safe = torch.where(fin, y64, 0.0)
        _, surv, _, _, _, _ = self._cdf_and_survival_raw(y_safe)
        is_pos_inf = torch.isposinf(y64)
        is_neg_inf = torch.isneginf(y64)
        return torch.where(
            fin, surv, torch.where(is_pos_inf, 0.0, torch.where(is_neg_inf, 1.0, y64))
        )

    def crps_continuous(
        self,
        y: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Exact closed-form continuous CRPS per element (cancellation-free, `0*NaN`-immune)."""
        if y.shape != self.mean.shape:
            raise ValueError(
                f"BUG-17 guard: y {tuple(y.shape)} != dist.mean {tuple(self.mean.shape)}"
            )
        dev = self.mean.device
        taus = _const_f64("taus", CANONICAL_QUANTILE_LEVELS, device=dev)
        dtaus = _const_f64("dtaus", CANONICAL_DTAUS, device=dev)
        ell = CANONICAL_QUANTILE_LEVELS[0]
        one_m_b = 1.0 - CANONICAL_QUANTILE_LEVELS[-1]

        y64 = y.to(dtype=torch.float64)
        if valid_mask is not None:
            if valid_mask.shape != self.mean.shape:
                raise ValueError(
                    f"BUG-17 guard: mask {tuple(valid_mask.shape)} != {tuple(self.mean.shape)}"
                )
            ok = valid_mask.to(dtype=torch.bool) & torch.isfinite(y64)
        else:
            ok = torch.isfinite(y64)
        # Double-where pre-sanitization on BOTH y and distribution params -> 0*NaN backward immune!
        y_safe = torch.where(ok, y64, 0.0)
        d_s = self._sanitized_view(ok)

        # B = int_0^1 u Q(u) du
        a = taus[:-1]
        b = taus[1:]
        b_int = torch.sum(
            (dtaus / 6.0)
            * ((2.0 * a + b) * d_s.quantiles[..., :-1] + (a + 2.0 * b) * d_s.quantiles[..., 1:]),
            dim=-1,
        )
        b_low = (ell * ell) * (0.5 * d_s.quantiles[..., 0] - 0.25 * d_s.beta_l)
        b_hi = one_m_b * (d_s.quantiles[..., -1] + d_s.beta_r) - (one_m_b * one_m_b) * (
            0.5 * d_s.quantiles[..., -1] + 0.25 * d_s.beta_r
        )
        b_moment = b_low + b_int + b_hi

        # Prefix integrals I_j = int_0^{tau_j} Q(u) du
        seg_areas = 0.5 * dtaus * (d_s.quantiles[..., :-1] + d_s.quantiles[..., 1:])
        i0 = (ell * (d_s.quantiles[..., 0] - d_s.beta_l)).unsqueeze(-1)
        i_knots = torch.cat([i0, i0 + torch.cumsum(seg_areas, dim=-1)], dim=-1)

        p, surv, is_low, is_hi, in_seg, t_seg = d_s._cdf_and_survival_raw(y_safe)
        y_exp = y_safe.unsqueeze(-1)

        # Exact cancellation-free expressions on all 3 regimes:
        # Lower tail: y*p - A(p) = beta_l * p
        term_low = d_s.beta_l * p - 0.5 * y_safe + d_s.mean - b_moment
        # Upper tail: y*(p - 0.5) + (m - A(p)) = 0.5*y + beta_r * (1 - p)
        term_hi = 0.5 * y_safe + d_s.beta_r * surv - b_moment
        # Interior: A(p) = I_j + 0.5 * (p - tau_j) * (q_j + y)
        a_seg = i_knots[..., :-1] + 0.5 * (dtaus * t_seg) * (d_s.quantiles[..., :-1] + y_exp)
        a_mid = torch.sum(torch.where(in_seg, a_seg, 0.0), dim=-1)
        term_mid = y_safe * (p - 0.5) - a_mid + d_s.mean - b_moment

        crps_raw = 2.0 * torch.where(is_low, term_low, torch.where(is_hi, term_hi, term_mid))
        return torch.where(ok, crps_raw, 0.0)

    def crps_discrete_repaired(
        self,
        y: Tensor,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        """Repaired SG-1 9-atom discrete CRPS comparability metric (exact masses summing to 1)."""
        if y.shape != self.mean.shape:
            raise ValueError(
                f"BUG-17 guard: y {tuple(y.shape)} != dist.mean {tuple(self.mean.shape)}"
            )
        y64 = y.to(dtype=torch.float64)
        ok = (
            (valid_mask.to(dtype=torch.bool) & torch.isfinite(y64))
            if valid_mask is not None
            else torch.isfinite(y64)
        )
        y_safe = torch.where(ok, y64, 0.0)
        d_s = self._sanitized_view(ok)
        w = _const_f64("disc_w", REPAIRED_DISCRETE_CRPS_MASSES, device=self.mean.device)
        q = d_s.quantiles
        term1 = torch.sum(w * torch.abs(q - y_safe.unsqueeze(-1)), dim=-1)
        pw = w[:, None] * w[None, :]
        pair_abs = torch.abs(q.unsqueeze(-1) - q.unsqueeze(-2))
        term2 = 0.5 * torch.sum(pw * pair_abs, dim=(-1, -2))
        return torch.where(ok, term1 - term2, 0.0)

    def apply_calibration(
        self, a_hat: float | Tensor, k_scale: float | Tensor
    ) -> CoherentPiecewiseExpDistribution:
        """Exact 2-parameter affine calibration `Q_cal(u) = a_hat * m + k_scale * (Q(u) - m)`."""
        if isinstance(a_hat, Tensor):
            a_v: float | Tensor = a_hat.to(dtype=torch.float64, device=self.mean.device)
            if not bool(torch.isfinite(a_v).all().item()):
                raise ValueError("a_hat tensor must be finite")
        else:
            a_v = float(a_hat)
            if not math.isfinite(a_v):
                raise ValueError(f"a_hat must be finite, got {a_hat!r}")
        if isinstance(k_scale, Tensor):
            k_v: float | Tensor = k_scale.to(dtype=torch.float64, device=self.mean.device)
            if not bool((torch.isfinite(k_v) & (k_v > 0.0)).all().item()):
                raise ValueError("k_scale tensor must be finite and strictly positive")
        else:
            k_v = float(k_scale)
            if not (math.isfinite(k_v) and k_v > 0.0):
                raise ValueError(f"k_scale must be finite and strictly positive, got {k_scale!r}")
        m_cal = a_v * self.mean
        q_cal = m_cal.unsqueeze(-1) + k_v * (self.quantiles - self.mean.unsqueeze(-1))
        return CoherentPiecewiseExpDistribution(
            mean=m_cal,
            quantiles=q_cal,
            spacings=k_v * self.spacings,
            beta_l=k_v * self.beta_l,
            beta_r=k_v * self.beta_r,
            scale_s=self.scale_s,
            mode=self.mode,
        )

    def zero_mean_reference(self) -> CoherentPiecewiseExpDistribution:
        """Identical distribution shifted to `mean = 0` (`EXP-NEXT-1` zero-mean baseline)."""
        return self.apply_calibration(0.0, 1.0)


class CoherentDistributionHead(nn.Module):
    """Minimal FP32 projection head `(hidden [N, D]) -> (f_theta [N], z_logits [N, 8])`.

    Zero-initialized so at step 0 `m = 0` and `d_j = s * d_j^0` (exact standard-normal spacing).
    """

    def __init__(self, d_in: int, *, mode: Literal["G", "S"] = "S") -> None:
        super().__init__()
        if mode not in ("G", "S"):
            raise ValueError(f"mode must be 'G' or 'S', got {mode!r}")
        self.d_in = int(d_in)
        self.mode: Literal["G", "S"] = mode
        self.proj = nn.Linear(self.d_in, 9, bias=True, dtype=torch.float32)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        hidden: Tensor,
        scale_s: Tensor,
        *,
        valid_mask: Tensor | None = None,
        mode_override: Literal["G", "S"] | None = None,
    ) -> CoherentPiecewiseExpDistribution:
        h_f32 = hidden.to(dtype=torch.float32)
        h_fin = torch.isfinite(h_f32).all(dim=-1, keepdim=True)
        if valid_mask is not None:
            vm_b = valid_mask.to(device=h_f32.device, dtype=torch.bool).unsqueeze(-1)
            h_fin = h_fin & vm_b
        h_safe = torch.where(h_fin, h_f32, 0.0)
        with torch.autocast(device_type=h_safe.device.type, enabled=False):
            raw_safe = self.proj(h_safe)
        raw = torch.where(h_fin, raw_safe, float("nan"))
        f_theta = raw[..., 0]
        z_logits = raw[..., 1:]
        eff_vm = h_fin.squeeze(-1) if valid_mask is not None else None
        return CoherentPiecewiseExpDistribution.from_raw_outputs(
            f_theta,
            z_logits,
            scale_s,
            valid_mask=eff_vm,
            mode=self.mode if mode_override is None else mode_override,
        )


def compute_coherent_sft_loss(
    dist: CoherentPiecewiseExpDistribution,
    y: Tensor,
    valid_mask: Tensor | None = None,
    *,
    brier_weight: float = 0.1,
    return_clip: float | None = ECONOMIC_RETURN_CLIP,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Preregistered Astra Turn-1 SFT objective (NO Huber skew bias, NO broken FZ0, CUDAGraph-safe).

    `L_SFT = L_mu + mean(CRPS / s) + brier_weight * mean((p_up - 1_{Y > 0})^2)`
    where `L_mu = 0.5 * mean(((m - y) / s)^2)` with causal detached `s`.
    Returns `(total_loss, l_mu, l_crps_norm, l_brier)` as scalar FP64 tensors.
    """
    if y.shape != dist.mean.shape:
        raise ValueError(
            f"BUG-17 guard: y shape {tuple(y.shape)} != dist.mean shape {tuple(dist.mean.shape)}"
        )
    y64 = (
        clip_economic_returns_torch(y, clip=return_clip)
        if return_clip is not None
        else y.to(dtype=torch.float64)
    )
    if valid_mask is not None:
        if valid_mask.shape != dist.mean.shape:
            raise ValueError(
                f"BUG-17 guard: valid_mask {tuple(valid_mask.shape)} != {tuple(dist.mean.shape)}"
            )
        ok = valid_mask.to(dtype=torch.bool) & torch.isfinite(y64)
    else:
        ok = torch.isfinite(y64)

    ok_f = ok.to(dtype=torch.float64)
    denom = torch.clamp(torch.sum(ok_f), min=1.0)
    y_safe = torch.where(ok, y64, 0.0)
    d_s = dist._sanitized_view(ok)

    # 1. Absolute volatility-weighted cardinal MSE (NO Huber skew bias!)
    res_norm = torch.where(ok, (d_s.mean - y_safe) / d_s.scale_s, 0.0)
    l_mu = 0.5 * torch.sum(res_norm * res_norm) / denom

    # 2. Scale-normalized exact continuous CRPS
    crps_el = d_s.crps_continuous(y_safe, valid_mask=ok)
    l_crps_norm = torch.sum(torch.where(ok, crps_el / d_s.scale_s, 0.0)) / denom

    # 3. Coherent directional Brier score using p_up = 1 - F(0)
    y_pos = (y_safe > 0.0).to(dtype=torch.float64)
    brier_el = torch.where(ok, (d_s.p_up - y_pos) ** 2, 0.0)
    l_brier = torch.sum(brier_el) / denom

    total = l_mu + l_crps_norm + float(brier_weight) * l_brier
    return total, l_mu, l_crps_norm, l_brier


# ---------------------------------------------------------------------------
# 2. Two-Parameter cal_stage2 Calibration + Bootstrap a_L Abstention Rule
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalStage2Params:
    """Two-parameter `cal_stage2` calibration receipt + bootstrap lower slope `a_L`."""

    a_hat: float
    k_scale: float
    a_lower: float
    lower_quantile: float
    n_sessions: int
    n_obs: int
    estimand_mode: Literal["uncentered", "market_neutral"]
    grid_crps: dict[float, float]


def fit_cal_stage2_two_param(
    dists: Sequence[CoherentPiecewiseExpDistribution],
    y_sessions: Sequence[Tensor | np.ndarray],
    valid_sessions: Sequence[Tensor | np.ndarray],
    *,
    market_neutral: bool = False,
    scale_grid: Sequence[float] = CAL_SCALE_GRID,
    n_boot: int = 2000,
    block_len: int = 5,
    lower_quantile: float = 0.05,
    seed: int = 314159,
    return_clip: float | None = ECONOMIC_RETURN_CLIP,
) -> CalStage2Params:
    """Fit 2-parameter `(a_hat, k_scale)` + block-bootstrap lower bound `a_L` on `cal_stage2`."""
    n_sess = len(dists)
    if n_sess == 0 or len(y_sessions) != n_sess or len(valid_sessions) != n_sess:
        raise ValueError("Mismatched or empty cal_stage2 session lists")

    sess_num = np.zeros((n_sess,), dtype=np.float64)
    sess_den = np.zeros((n_sess,), dtype=np.float64)
    n_obs_total = 0

    y_tensors: list[Tensor] = []
    v_tensors: list[Tensor] = []
    for idx, (dist, y_raw, v_raw) in enumerate(zip(dists, y_sessions, valid_sessions, strict=True)):
        dev = dist.mean.device
        y_t = (
            y_raw.detach().to(device=dev, dtype=torch.float64)
            if isinstance(y_raw, Tensor)
            else torch.tensor(np.asarray(y_raw, dtype=np.float64), dtype=torch.float64, device=dev)
        )
        if return_clip is not None:
            y_t = clip_economic_returns_torch(y_t, clip=return_clip)
        v_t = (
            v_raw.detach().to(device=dev, dtype=torch.bool)
            if isinstance(v_raw, Tensor)
            else torch.tensor(np.asarray(v_raw, dtype=bool), dtype=torch.bool, device=dev)
        )
        ok_t = v_t & torch.isfinite(y_t) & torch.isfinite(dist.mean.detach())
        y_tensors.append(y_t)
        v_tensors.append(ok_t)

        ok_np = ok_t.detach().cpu().numpy()
        n_v = int(np.sum(ok_np))
        if n_v == 0:
            continue
        n_obs_total += n_v
        m_np = dist.mean.detach().cpu().numpy().astype(np.float64)[ok_np]
        y_np = y_t.detach().cpu().numpy().astype(np.float64)[ok_np]
        s_np = dist.scale_s.detach().cpu().numpy().astype(np.float64)[ok_np]
        if market_neutral:
            m_np = m_np - float(np.mean(m_np))
            y_np = y_np - float(np.mean(y_np))
        w_inv_var = 1.0 / (s_np * s_np)
        sess_num[idx] = float(np.sum(w_inv_var * m_np * y_np))
        sess_den[idx] = float(np.sum(w_inv_var * m_np * m_np))

    if n_obs_total == 0:
        raise ValueError("cal_stage2 has 0 valid finite observations; cannot fit calibration")
    if len(scale_grid) == 0:
        raise ValueError("scale_grid must be non-empty")

    tot_den = float(np.sum(sess_den))
    tot_num = float(np.sum(sess_num))
    a_hat = max(0.0, tot_num / tot_den) if tot_den > 1e-18 else 0.0

    # Moving-block bootstrap over sessions for conservative lower slope quantile a_L
    if n_boot > 0 and tot_den > 1e-18:
        rng = np.random.default_rng(int(seed))
        bl = max(1, min(int(block_len), n_sess))
        n_blocks = int(math.ceil(n_sess / bl))
        starts = rng.integers(0, n_sess, size=(int(n_boot), n_blocks))
        offsets = np.arange(bl, dtype=np.int64)[None, None, :]
        idx_mat = ((starts[:, :, None] + offsets) % n_sess).reshape(int(n_boot), -1)[:, :n_sess]
        b_num = np.sum(sess_num[idx_mat], axis=1)
        b_den = np.sum(sess_den[idx_mat], axis=1)
        b_slopes = np.where(b_den > 1e-18, np.maximum(0.0, b_num / np.maximum(b_den, 1e-18)), 0.0)
        a_lower = float(np.quantile(b_slopes, float(lower_quantile)))
    else:
        a_lower = 0.0

    # 7-point CRPS scale grid search for k_scale
    grid_crps: dict[float, float] = {}
    best_k = float("nan")
    best_crps = float("inf")
    with torch.no_grad():
        for k_val in scale_grid:
            kf = float(k_val)
            sum_crps = 0.0
            cnt = 0
            for dist, y_t, ok_t in zip(dists, y_tensors, v_tensors, strict=True):
                n_v = int(ok_t.sum().item())
                if n_v == 0:
                    continue
                d_cal = dist.apply_calibration(a_hat, kf)
                sum_crps += float(d_cal.crps_continuous(y_t, valid_mask=ok_t).sum().item())
                cnt += n_v
            mean_crps = sum_crps / float(max(cnt, 1)) if cnt > 0 else float("nan")
            grid_crps[kf] = mean_crps
            if math.isfinite(mean_crps) and mean_crps < best_crps:
                best_crps = mean_crps
                best_k = kf
    if not (math.isfinite(best_crps) and math.isfinite(best_k)):
        raise ValueError("cal_stage2 CRPS scale grid produced no finite score")

    return CalStage2Params(
        a_hat=float(a_hat),
        k_scale=float(best_k),
        a_lower=float(a_lower),
        lower_quantile=float(lower_quantile),
        n_sessions=n_sess,
        n_obs=n_obs_total,
        estimand_mode="market_neutral" if market_neutral else "uncentered",
        grid_crps=grid_crps,
    )


@dataclass
class AbstentionOutcomeCounters:
    """Economically distinct counters separating trade/hold/forced-exit/cash/missing outcomes."""

    executed_active_trade: int = 0
    no_incremental_trade: int = 0
    retention_of_existing_exposure: int = 0
    forced_liquidation: int = 0
    uninvested_capital: int = 0
    unavailable_forecast: int = 0


def evaluate_conservative_abstention_rule(
    m: np.ndarray,
    delta_w: np.ndarray,
    cost_one_way: np.ndarray,
    a_lower: float,
    *,
    delta_risk_penalty: float = 0.0,
    forecast_available: bool = True,
    is_forced_liquidation: bool = False,
    has_existing_exposure: bool = False,
    counters: AbstentionOutcomeCounters | None = None,
    eps_trade: float = 1e-12,
) -> tuple[bool, float, float]:
    """Evaluate Astra Turn-1 abstention inequality `a_L * m^T dw > 2 * c^T |dw| + dRisk`.

    Returns `(execute_trade, expected_edge, required_hurdle)`.
    """
    if is_forced_liquidation:
        if counters is not None:
            counters.forced_liquidation += 1
        return True, 0.0, 0.0

    if not forecast_available:
        if counters is not None:
            counters.unavailable_forecast += 1
            if has_existing_exposure:
                counters.retention_of_existing_exposure += 1
            else:
                counters.uninvested_capital += 1
        return False, 0.0, float("inf")

    mv = np.asarray(m, dtype=np.float64).reshape(-1)
    dw = np.asarray(delta_w, dtype=np.float64).reshape(-1)
    cv = np.asarray(cost_one_way, dtype=np.float64).reshape(-1)
    if not (mv.shape == dw.shape == cv.shape):
        raise ValueError(f"Shape mismatch: m={mv.shape}, dw={dw.shape}, c={cv.shape}")
    a_l = float(a_lower)
    d_risk = float(delta_risk_penalty)
    eps_t = float(eps_trade)
    if not (
        np.isfinite(mv).all()
        and np.isfinite(dw).all()
        and np.isfinite(cv).all()
        and math.isfinite(a_l)
        and math.isfinite(d_risk)
        and math.isfinite(eps_t)
    ):
        if counters is not None:
            counters.unavailable_forecast += 1
            if has_existing_exposure:
                counters.retention_of_existing_exposure += 1
            else:
                counters.uninvested_capital += 1
        return False, float("nan"), float("inf")

    gross_dw = float(np.sum(np.abs(dw)))
    if gross_dw <= eps_t:
        if counters is not None:
            counters.no_incremental_trade += 1
            if has_existing_exposure:
                counters.retention_of_existing_exposure += 1
            else:
                counters.uninvested_capital += 1
        return False, 0.0, 0.0

    edge = a_l * float(np.dot(mv, dw))
    hurdle = 2.0 * float(np.dot(cv, np.abs(dw))) + d_risk
    if not (math.isfinite(edge) and math.isfinite(hurdle)):
        if counters is not None:
            counters.unavailable_forecast += 1
            if has_existing_exposure:
                counters.retention_of_existing_exposure += 1
            else:
                counters.uninvested_capital += 1
        return False, float("nan"), float("inf")
    execute = edge > hurdle
    if counters is not None:
        if execute:
            counters.executed_active_trade += 1
        else:
            counters.no_incremental_trade += 1
            if has_existing_exposure:
                counters.retention_of_existing_exposure += 1
            else:
                counters.uninvested_capital += 1
    return execute, edge, hurdle


# ---------------------------------------------------------------------------
# 3. Four Causal `physics_v4` Signals + 4 Availability Flags (BUG-09/10/13/14/35)
# ---------------------------------------------------------------------------


def masked_csz_np(
    x: np.ndarray,
    available: np.ndarray,
    *,
    eps: float = 1e-8,
) -> np.ndarray:
    """BUG-09/10: exact valid-only CS z-score per feature; missing -> 0 AFTER valid moments."""
    xa = np.asarray(x, dtype=np.float64)
    av = np.asarray(available, dtype=bool)
    if xa.ndim == 1:
        xa = xa[:, None]
        squeeze_out = True
    else:
        squeeze_out = False
    if av.ndim == 1:
        av = np.broadcast_to(av[:, None], xa.shape)
    if av.shape != xa.shape:
        raise ValueError(f"available shape {av.shape} != x shape {xa.shape}")

    ok = av & np.isfinite(xa)
    ok_f = ok.astype(np.float64)
    cnt = np.sum(ok_f, axis=0, keepdims=True)
    x_zero = np.where(ok, xa, 0.0)
    mu = np.sum(x_zero, axis=0, keepdims=True) / np.maximum(cnt, 1.0)
    diff = np.where(ok, x_zero - mu, 0.0)
    var = np.sum(diff * diff, axis=0, keepdims=True) / np.maximum(cnt, 1.0)
    sd = np.sqrt(var)
    has_spread = (cnt >= 2.0) & (sd > float(eps))
    out = np.where(ok & has_spread, diff / np.where(has_spread, sd, 1.0), 0.0)
    return out[:, 0] if squeeze_out else out


def masked_csz_torch(
    x: Tensor,
    available: Tensor,
    *,
    eps: float = 1e-8,
) -> Tensor:
    """BUG-09/10: branchless, CUDAGraph-safe valid-only CS z-score (0*NaN-immune)."""
    x64 = x.to(dtype=torch.float64)
    squeeze_out = x64.ndim == 1
    if squeeze_out:
        x64 = x64.unsqueeze(-1)
    av = available.to(dtype=torch.bool)
    if av.ndim == 1:
        av = av.unsqueeze(-1).expand_as(x64)
    if av.shape != x64.shape:
        raise ValueError(f"available shape {tuple(av.shape)} != x shape {tuple(x64.shape)}")

    ok = av & torch.isfinite(x64)
    ok_f = ok.to(dtype=torch.float64)
    cnt = torch.sum(ok_f, dim=0, keepdim=True)
    x_zero = torch.where(ok, x64, 0.0)
    mu = torch.sum(x_zero, dim=0, keepdim=True) / torch.clamp(cnt, min=1.0)
    diff = torch.where(ok, x_zero - mu, 0.0)
    var = torch.sum(diff * diff, dim=0, keepdim=True) / torch.clamp(cnt, min=1.0)
    eps_f = float(eps)
    has_spread = (cnt >= 2.0) & (var > eps_f * eps_f)
    safe_var = torch.where(has_spread, var, 1.0)
    sd = torch.sqrt(safe_var)
    out = torch.where(ok & has_spread, diff / sd, 0.0)
    return out[:, 0] if squeeze_out else out


def build_causal_physics_v4_8d(
    open_hist: np.ndarray,
    high_hist: np.ndarray,
    low_hist: np.ndarray,
    close_hist: np.ndarray,
    vol_hist: np.ndarray,
    adv_hist: np.ndarray,
    rvol_hist: np.ndarray,
    feature_valid_asof_hist: np.ndarray,
    *,
    t: int,
    cols: np.ndarray | None = None,
    adv_is_dollar: bool = True,
    eps: float = 1e-8,
) -> np.ndarray:
    """Construct exact 8D causal `physics_v4` (`4 masked-CSZ signals + 4 availability flags`).

    Strictly causal: reads ONLY history indices `<= t` and `feature_valid_asof_hist` (NEVER reads
    `t' > t` or `target_valid_mask`!). Preserves the canonical `[N, 8]` `float32` interface:
      - col 0: 5d overnight-vs-intraday imbalance `/ (s_t * sqrt(5))`
      - col 1: liquidity shock `log((C_t * V_t + eps) / (ADV_{t-1} + eps))`
      - col 2: 20d volatility instability `sd_20(log s_{t-j})`
      - col 3: close location in session range `(2*C_t - H_t - L_t) / (H_t - L_t)`
      - cols 4..7: exact binary availability indicators `{0.0, 1.0}` for cols 0..3.
    """
    t_idx = int(t)
    if t_idx < 0 or t_idx >= int(close_hist.shape[0]):
        raise IndexError(f"Session index t={t_idx} out of range [0, {close_hist.shape[0]})")

    def _slice_row(arr: np.ndarray, idx: int) -> np.ndarray:
        row = arr[idx] if cols is None else arr[idx, cols]
        return np.asarray(row, dtype=np.float64)

    def _slice_win(arr: np.ndarray, start: int, end_excl: int) -> np.ndarray:
        win = arr[start:end_excl] if cols is None else arr[start:end_excl, cols]
        return np.asarray(win, dtype=np.float64)

    def _slice_mask_row(idx: int) -> np.ndarray:
        row = feature_valid_asof_hist[idx] if cols is None else feature_valid_asof_hist[idx, cols]
        return np.asarray(row, dtype=bool)

    def _slice_mask_win(start: int, end_excl: int) -> np.ndarray:
        win = (
            feature_valid_asof_hist[start:end_excl]
            if cols is None
            else feature_valid_asof_hist[start:end_excl, cols]
        )
        return np.asarray(win, dtype=bool)

    c_t = _slice_row(close_hist, t_idx)
    h_t = _slice_row(high_hist, t_idx)
    l_t = _slice_row(low_hist, t_idx)
    v_t = _slice_row(vol_hist, t_idx)
    rv_t = _slice_row(rvol_hist, t_idx)
    m_t = _slice_mask_row(t_idx)
    n_a = int(c_t.shape[0])

    raw_4 = np.zeros((n_a, 4), dtype=np.float64)
    avail_4 = np.zeros((n_a, 4), dtype=bool)

    # Feature 1: 5-day overnight vs intraday imbalance / (s_t * sqrt(5))
    if t_idx >= 5:
        o_w = _slice_win(open_hist, t_idx - 4, t_idx + 1)  # [5, N]
        c_w = _slice_win(close_hist, t_idx - 4, t_idx + 1)  # [5, N]
        c_prev_w = _slice_win(close_hist, t_idx - 5, t_idx)  # [5, N]
        m_w = _slice_mask_win(t_idx - 5, t_idx + 1)  # [6, N]
        ok1 = (
            np.all(m_w, axis=0)
            & np.all(np.isfinite(o_w) & (o_w > float(eps)), axis=0)
            & np.all(np.isfinite(c_w) & (c_w > float(eps)), axis=0)
            & np.all(np.isfinite(c_prev_w) & (c_prev_w > float(eps)), axis=0)
            & np.isfinite(rv_t)
            & (rv_t >= 0.0)
        )
        o_s = np.where(ok1[None, :], o_w, 1.0)
        c_s = np.where(ok1[None, :], c_w, 1.0)
        cp_s = np.where(ok1[None, :], c_prev_w, 1.0)
        s_t = np.maximum(np.where(ok1, rv_t, DEFAULT_RVOL_FLOOR), DEFAULT_RVOL_FLOOR)
        imbal = np.sum(np.log(o_s / cp_s) - np.log(c_s / o_s), axis=0)
        raw_4[:, 0] = np.where(ok1, imbal / (s_t * _SQRT5_F64), 0.0)
        avail_4[:, 0] = ok1

    # Feature 2: Liquidity shock log((DV_t + eps) / (ADV_{t-1} + eps))
    if t_idx >= 1:
        adv_prev = _slice_row(adv_hist, t_idx - 1)
        m_prev = _slice_mask_row(t_idx - 1)
        if adv_is_dollar:
            ok2 = (
                m_t
                & m_prev
                & np.isfinite(c_t)
                & (c_t > 0.0)
                & np.isfinite(v_t)
                & (v_t >= 0.0)
                & np.isfinite(adv_prev)
                & (adv_prev >= 0.0)
            )
            num2 = np.where(ok2, c_t * v_t, 0.0)
        else:
            ok2 = (
                m_t
                & m_prev
                & np.isfinite(v_t)
                & (v_t >= 0.0)
                & np.isfinite(adv_prev)
                & (adv_prev >= 0.0)
            )
            num2 = np.where(ok2, v_t, 0.0)
        den2 = np.where(ok2, adv_prev, 0.0)
        raw_4[:, 1] = np.where(ok2, np.log((num2 + float(eps)) / (den2 + float(eps))), 0.0)
        avail_4[:, 1] = ok2

    # Feature 3: 20-day volatility instability sd_20(log s_{t-j})
    if t_idx >= 19:
        rv_w = _slice_win(rvol_hist, t_idx - 19, t_idx + 1)  # [20, N]
        m_rv_w = _slice_mask_win(t_idx - 19, t_idx + 1)  # [20, N]
        ok3 = np.all(m_rv_w & np.isfinite(rv_w) & (rv_w >= 0.0), axis=0)
        s_w = np.maximum(np.where(ok3[None, :], rv_w, DEFAULT_RVOL_FLOOR), DEFAULT_RVOL_FLOOR)
        log_s = np.log(s_w)
        raw_4[:, 2] = np.where(ok3, np.std(log_s, axis=0, ddof=0), 0.0)
        avail_4[:, 2] = ok3

    # Feature 4: Close location within valid positive session range (2*C - H - L) / (H - L)
    rng_hl = h_t - l_t
    ok4 = (
        m_t
        & np.isfinite(c_t)
        & np.isfinite(h_t)
        & np.isfinite(l_t)
        & (l_t > 0.0)
        & (rng_hl > float(eps))
    )
    rng_safe = np.where(ok4, rng_hl, 1.0)
    clv = np.clip(
        (2.0 * np.where(ok4, c_t, 0.0) - np.where(ok4, h_t, 0.0) - np.where(ok4, l_t, 0.0))
        / rng_safe,
        -1.0,
        1.0,
    )
    raw_4[:, 3] = np.where(ok4, clv, 0.0)
    avail_4[:, 3] = ok4

    norm_4 = masked_csz_np(raw_4, avail_4, eps=eps)
    out_8 = np.concatenate([norm_4, avail_4.astype(np.float64)], axis=1)
    return out_8.astype(np.float32)


# ---------------------------------------------------------------------------
# 5. Forward 2-Dim Vol & Liquidity Innovation SSL (`EXP-NEXT-3`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EqualUpdateSSLSchedule:
    """Astra Turn-1 `EXP-NEXT-3` equal-update schedule (`TB` vs `TA`, moment reset at boundary)."""

    arm: Literal["TA", "TB"]
    ssl_updates: int
    sft_updates: int
    reset_optimizer_at_transition: bool = True

    @classmethod
    def canonical(
        cls, arm: Literal["TA", "TB"], *, total_updates: int = 1008
    ) -> EqualUpdateSSLSchedule:
        if arm == "TA":
            return cls(arm="TA", ssl_updates=0, sft_updates=int(total_updates))
        if arm == "TB":
            n_ssl = int(total_updates) // 4  # 252 of 1008
            return cls(arm="TB", ssl_updates=n_ssl, sft_updates=int(total_updates) - n_ssl)
        raise ValueError(f"arm must be 'TA' or 'TB', got {arm!r}")

    @property
    def total_updates(self) -> int:
        return self.ssl_updates + self.sft_updates


def predictive_vol_liq_ssl_loss(
    hidden: Tensor,
    next_high: Tensor | None,
    next_low: Tensor | None,
    next_dv: Tensor,
    rvol_t: Tensor,
    adv_t: Tensor,
    valid_mask: Tensor,
    *,
    next_range: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """EXP-NEXT-3 forward 2-dim vol & liquidity innovation SSL directly on `hidden[..., :2]`.

    100% branchless, zero host syncs (`CUDAGraph`-capturable), pre-sanitized before every `log`
    (`0*NaN`-immune), zero trainable projection head (cannot collapse head to zero).
    """
    if hidden.ndim != 2 or int(hidden.shape[1]) < 2:
        raise ValueError(f"Expected hidden [N, D>=2], got {tuple(hidden.shape)}")
    n_rows = int(hidden.shape[0])
    for name, t_in in (
        ("next_dv", next_dv),
        ("rvol_t", rvol_t),
        ("adv_t", adv_t),
        ("valid_mask", valid_mask),
    ):
        if tuple(t_in.shape) != (n_rows,):
            raise ValueError(f"BUG-17 guard: {name} shape {tuple(t_in.shape)} != ({n_rows},)")

    v_base = valid_mask.to(dtype=torch.bool)
    rv64 = rvol_t.detach().to(dtype=torch.float64)
    adv64 = adv_t.detach().to(dtype=torch.float64)
    dv64 = next_dv.detach().to(dtype=torch.float64)

    if next_range is not None:
        if tuple(next_range.shape) != (n_rows,):
            raise ValueError(
                f"BUG-17 guard: next_range shape {tuple(next_range.shape)} != ({n_rows},)"
            )
        nr64 = next_range.detach().to(dtype=torch.float64)
        ok_rng = (
            v_base & torch.isfinite(nr64) & (nr64 >= 0.0) & torch.isfinite(rv64) & (rv64 >= 0.0)
        )
        rng_safe = torch.where(ok_rng, nr64, 0.0)
    else:
        if next_high is None or next_low is None:
            raise ValueError("Provide either (next_high, next_low) or next_range")
        if tuple(next_high.shape) != (n_rows,) or tuple(next_low.shape) != (n_rows,):
            raise ValueError("BUG-17 guard: next_high/next_low shape mismatch")
        nh64 = next_high.detach().to(dtype=torch.float64)
        nl64 = next_low.detach().to(dtype=torch.float64)
        ok_rng = (
            v_base
            & torch.isfinite(nh64)
            & torch.isfinite(nl64)
            & (nl64 > 0.0)
            & (nh64 >= nl64)
            & torch.isfinite(rv64)
            & (rv64 >= 0.0)
        )
        nh_s = torch.where(ok_rng, nh64, 1.0)
        nl_s = torch.where(ok_rng, nl64, 1.0)
        rng_safe = torch.log(nh_s / nl_s)

    s_safe = torch.clamp(torch.where(ok_rng, rv64, DEFAULT_RVOL_FLOOR), min=DEFAULT_RVOL_FLOOR)
    ok_liq = v_base & torch.isfinite(dv64) & (dv64 >= 0.0) & torch.isfinite(adv64) & (adv64 >= 0.0)
    dv_safe = torch.where(ok_liq, dv64, 0.0)
    adv_safe = torch.where(ok_liq, adv64, 0.0)

    z1 = torch.where(ok_rng, torch.log((rng_safe + float(eps)) / (s_safe + float(eps))), 0.0)
    z2 = torch.where(ok_liq, torch.log((dv_safe + float(eps)) / (adv_safe + float(eps))), 0.0)
    raw_target = torch.stack([z1, z2], dim=-1)
    avail_2 = torch.stack([ok_rng, ok_liq], dim=-1)
    target = masked_csz_torch(raw_target, avail_2).detach()

    pred = hidden[:, :2].to(dtype=torch.float64)
    mask = avail_2 & torch.isfinite(target)
    diff = torch.where(mask, pred - target, 0.0)
    denom = torch.clamp(torch.sum(mask.to(dtype=torch.float64)), min=1.0)
    return 0.5 * torch.sum(diff * diff) / denom


def compute_hidden_effective_rank_fp64(
    hidden: Tensor,
    valid_mask: Tensor | None = None,
) -> float:
    """Compute exact hidden representation participation ratio `r_eff = (tr C)^2 / tr(C^2)`."""
    h = hidden.detach().to(dtype=torch.float64)
    if h.ndim != 2:
        raise ValueError(f"Expected hidden [N, D], got {tuple(h.shape)}")
    if valid_mask is not None:
        m = valid_mask.detach().to(dtype=torch.bool)
        h = h[m]
    if int(h.shape[0]) < 2:
        return 0.0
    fin_rows = torch.isfinite(h).all(dim=-1)
    h = h[fin_rows]
    if int(h.shape[0]) < 2:
        return 0.0
    hc = h - h.mean(dim=0, keepdim=True)
    # Gram eigenvalues match covariance eigenvalues up to identical scaling (faster when N < D)
    gram = hc @ hc.T if int(hc.shape[0]) <= int(hc.shape[1]) else hc.T @ hc
    tr_c = float(torch.trace(gram).item())
    tr_c2 = float(torch.sum(gram * gram).item())
    if tr_c2 <= 1e-30 or tr_c <= 0.0:
        return 0.0
    return (tr_c * tr_c) / tr_c2
