#!/usr/bin/env python3
"""Per-Family Zero-Memorization / Zero-Overfitting / Zero-Underfitting Diagnostic Gate.

Strictly enforces `#419` (each canonical family F1, F2, F3, F4, F5 is diagnosed independently —
NEVER blended across families) and `#420` (10,000x effective learning & avoidable-loss reduction
strictly WITHOUT memorization, overfitting, or underfitting).

Four Orthogonal Diagnostic Pillars (strict IEEE-754 FP64 math, 0 Mode B >= 19723, 0 bare asserts):
  1. Train vs `cal_stage2` vs `DEV` Loss, CRPS, MSE, OOS R^2, Cross-Sectional RankIC (with
     Newey-West HAC t-stat & quintile monotonicity), Generalization Gap (`overfit_ratio`), and
     Excess-Loss Decomposition (`L = L_bayes_est + L_excess`, plus `ml4t-data-leakage` sentinel).
  2. Memorization Sentinel:
     (a) Shuffled-label memorization ratio & Bayes noise-floor penetration (`L_train < L_bayes`),
     (b) Asset-ID / static memorization index (static fixed-effect variance share + train-vs-DEV
         entity-mean correlation + optional live asset-ID permutation sensitivity),
     (c) Late-epoch train-loss drop vs frozen-probe transfer stagnation detector.
  3. Underfitting Sentinel (3-way root-cause disambiguation):
     (a) Simultaneous high train & DEV excess loss,
     (b) Gradient-SNR (`||E[g]||^2 / E[||g - E[g]||^2]`) optimization-vs-signal disambiguation,
     (c) Representation effective-rank (`r_eff_pr`, `erank_rv`, `rank_utilization = r_eff / r_max`)
         distinguishing representation collapse (`#394`) vs capacity saturation vs Bayes limit.
  4. Effective Learning Efficiency (strictly OOS, zero credit for train memorization):
     `Delta excess_loss_OOS` per effective independent observation `N_eff` (Bartlett HAC time-series
     x cross-sectional `r_eff`), per valid optimizer step, per GPU-second, and per byte read.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

__all__ = [
    "CANONICAL_FAMILIES",
    "PRE_2024_EPOCH_DAY",
    "EffectiveLearningReport",
    "EpochTracePoint",
    "FamilyDiagnosticBundle",
    "FamilyGateReport",
    "GateThresholds",
    "MemorizationProbeInputs",
    "MemorizationReport",
    "SplitMetrics",
    "SplitPredictions",
    "TrainingTelemetry",
    "UnderfittingReport",
    "compute_cross_sectional_rank_ic_hac",
    "compute_crps_gaussian",
    "compute_crps_quantiles",
    "compute_effective_sample_size",
    "compute_gradient_snr_metrics",
    "compute_representation_rank_metrics",
    "diagnose_all_families_independently",
    "diagnose_family_checkpoint",
    "validate_chronological_splits",
    "validate_family_id",
    "write_diagnostic_report",
]

CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")
PRE_2024_EPOCH_DAY: int = 19723  # 2024-01-01T00:00:00Z strictly sealed (Mode B)

RegimeLabel = Literal[
    "HEALTHY_GENERALIZATION",
    "SUSPECT_LEAKAGE",
    "MEMORIZATION",
    "OVERFITTING",
    "UNDERFIT_REPRESENTATION_COLLAPSE",
    "UNDERFIT_OPTIMIZATION_BOTTLENECK",
    "UNDERFIT_CAPACITY_LIMITED",
    "UNDERFIT_GENERAL",
    "INSUFFICIENT_DATA",
]


def _assert_strict_fp32_or_fp64(arr: Any, name: str) -> np.ndarray:
    """Enforce strict IEEE-754 FP32/FP64 policy (`#1934`: reject float16/bfloat16/float8)."""
    dt_str = str(getattr(arr, "dtype", "")).lower()
    if any(tok in dt_str for tok in ("float16", "bfloat16", "float8", "fp8", "half")):
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} forbidden low-precision dtype {dt_str!r}"
        )
    out = np.asarray(arr)
    if out.dtype == np.float16:
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype float16"
        )
    if np.issubdtype(out.dtype, np.floating) and out.dtype.itemsize < 4:
        raise ValueError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} has forbidden dtype {out.dtype}"
        )
    return out.astype(np.float64, copy=False)


def _req_finite_float(val: float, name: str, *, min_val: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None and f < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {f}")
    return f


def validate_family_id(family_id: str) -> str:
    """Enforce strict standalone canonical family ID (`#419`: NEVER mix F1..F5!)."""
    if not isinstance(family_id, str):
        raise TypeError(f"family_id must be str, got {type(family_id).__name__}")
    fid = family_id.strip().upper()
    if fid not in CANONICAL_FAMILIES:
        raise ValueError(
            f"CROSS_FAMILY_OR_INVALID_ID: family_id={family_id!r} not in {CANONICAL_FAMILIES}. "
            "Each canonical family (F1..F5) MUST be diagnosed independently (never blended!)."
        )
    return fid


def _validate_days_array(days: Sequence[int] | np.ndarray, split_name: str) -> np.ndarray:
    arr = np.asarray(days)
    if arr.size == 0:
        raise ValueError(f"{split_name} day_ints must be non-empty")
    if arr.dtype == np.bool_:
        raise TypeError(f"{split_name} day_ints must be integer epoch days, not bool")
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{split_name} day_ints contains non-finite values")
        if not np.all(arr == np.floor(arr)):
            raise ValueError(f"{split_name} day_ints contains non-integer floats")
    elif not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{split_name} day_ints must be integer epoch days, got {arr.dtype}")
    out = arr.astype(np.int64, copy=False).reshape(-1)
    max_d = int(np.max(out))
    if max_d >= PRE_2024_EPOCH_DAY:
        raise RuntimeError(
            f"MODE_B_SEAL_VIOLATION in {split_name}: max_epoch_day={max_d} >= {PRE_2024_EPOCH_DAY}"
        )
    if np.any(np.diff(out) < 0):
        raise ValueError(f"{split_name} day_ints must be chronologically non-decreasing")
    return out


def validate_chronological_splits(
    train_days: Sequence[int] | np.ndarray,
    cal_days: Sequence[int] | np.ndarray | None,
    dev_days: Sequence[int] | np.ndarray,
    *,
    min_purge_days: int = 1,
) -> dict[str, int]:
    """Fail-closed Mode-A `< 19723` seal + chronological purge validation across splits."""
    if (
        isinstance(min_purge_days, bool)
        or not isinstance(min_purge_days, int)
        or min_purge_days < 1
    ):
        raise ValueError(f"min_purge_days must be int >= 1, got {min_purge_days!r}")
    tr = _validate_days_array(train_days, "train")
    dv = _validate_days_array(dev_days, "dev")
    tr_max = int(tr[-1])
    dv_min = int(dv[0])
    dv_max = int(dv[-1])
    out: dict[str, int] = {
        "train_min_day": int(tr[0]),
        "train_max_day": tr_max,
        "dev_min_day": dv_min,
        "dev_max_day": dv_max,
    }
    if cal_days is not None:
        ca = _validate_days_array(cal_days, "cal_stage2")
        ca_min = int(ca[0])
        ca_max = int(ca[-1])
        if tr_max + min_purge_days > ca_min:
            raise RuntimeError(
                f"TEMPORAL_SPLIT_CONTAMINATION: train_max={tr_max} + purge={min_purge_days} "
                f"> cal_min={ca_min}"
            )
        if ca_max + min_purge_days > dv_min:
            raise RuntimeError(
                f"TEMPORAL_SPLIT_CONTAMINATION: cal_max={ca_max} + purge={min_purge_days} "
                f"> dev_min={dv_min}"
            )
        out["cal_min_day"] = ca_min
        out["cal_max_day"] = ca_max
    else:
        if tr_max + min_purge_days > dv_min:
            raise RuntimeError(
                f"TEMPORAL_SPLIT_CONTAMINATION: train_max={tr_max} + purge={min_purge_days} "
                f"> dev_min={dv_min}"
            )
    return out


@dataclass(frozen=True)
class GateThresholds:
    """Calibrated thresholds for zero-memorization / zero-overfit / zero-underfit gating."""

    min_purge_days: int = 1
    max_overfit_ratio_mse: float = 1.15
    max_overfit_ratio_crps: float = 1.15
    max_rank_ic_gap: float = 0.08
    min_rank_ic_retention: float = 0.30
    low_snr_train_r2_min: float = 0.002
    low_snr_dev_r2_max: float = -0.001
    low_snr_rank_ic_train_min: float = 0.05
    low_snr_rank_ic_gap_min: float = 0.04
    low_snr_rank_ic_min_retention: float = 0.40
    max_shuffled_mem_ratio: float = 0.15
    max_bayes_penetration_z: float = 2.0
    max_static_pred_var_share: float = 0.65
    max_id_mem_train_corr: float = 0.50
    min_id_mem_dev_corr: float = 0.10
    max_id_perm_sensitivity: float = 0.25
    probe_stagnation_min_train_drop_frac: float = 0.05
    probe_stagnation_max_probe_gain: float = 0.002
    underfit_min_r2_gain_over_null: float = 1e-4
    underfit_max_reducible_captured_frac: float = 0.25
    underfit_low_grad_snr: float = 1e-2
    underfit_collapse_rank_util: float = 0.10
    underfit_collapse_r_eff_abs: float = 4.0
    underfit_capacity_rank_util: float = 0.65
    leakage_suspicious_dev_rank_ic: float = 0.30
    leakage_suspicious_dev_r2: float = 0.25
    leakage_bayes_underflow_z: float = 3.0


@dataclass(frozen=True)
class SplitPredictions:
    """Predictions and realized targets for one chronological split (`[T, N]`)."""

    day_ints: np.ndarray
    y_pred: np.ndarray
    y_true: np.ndarray
    valid_mask: np.ndarray | None = None
    sigma_hat: np.ndarray | None = None
    quantiles: np.ndarray | None = None
    quantile_levels: tuple[float, ...] | None = None
    asset_ids: np.ndarray | None = None
    hidden_repr: np.ndarray | None = None


@dataclass(frozen=True)
class EpochTracePoint:
    """One checkpoint snapshot along a family's training trajectory."""

    step: int
    train_loss: float
    val_loss: float
    frozen_probe_rank_ic: float | None = None
    frozen_probe_r2: float | None = None
    r_eff_pr: float | None = None


@dataclass(frozen=True)
class TrainingTelemetry:
    """Optimization & resource telemetry for underfitting and effective-learning efficiency."""

    optimizer_steps: int = 1
    gpu_seconds: float | None = None
    bytes_read: int | None = None
    grad_samples: np.ndarray | None = None
    grad_mean_norm_sq: float | None = None
    grad_var_norm_sq: float | None = None
    update_to_weight_ratio: float | None = None
    dead_param_fraction: float | None = None
    init_dev_mse: float | None = None
    init_dev_crps: float | None = None
    epoch_trace: tuple[EpochTracePoint, ...] = ()


@dataclass(frozen=True)
class MemorizationProbeInputs:
    """Optional memorization controls (shuffled-label control & live ID-permutation probe)."""

    shuffled_label_train_mse: float | None = None
    shuffled_label_dev_mse: float | None = None
    id_perm_sensitivity: float | None = None
    live_predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    live_features: np.ndarray | None = None
    live_asset_ids: np.ndarray | None = None


@dataclass(frozen=True)
class FamilyDiagnosticBundle:
    """Complete strictly single-family input bundle for gate evaluation."""

    family_id: str
    train: SplitPredictions
    dev: SplitPredictions
    cal_stage2: SplitPredictions | None = None
    bayes_floor_mse: float | None = None
    bayes_floor_crps: float | None = None
    bayes_floor_mse_train: float | None = None
    bayes_floor_mse_dev: float | None = None
    bayes_floor_crps_train: float | None = None
    bayes_floor_crps_dev: float | None = None
    bayes_r2_ceiling: float | None = None
    telemetry: TrainingTelemetry = field(default_factory=TrainingTelemetry)
    mem_probes: MemorizationProbeInputs = field(default_factory=MemorizationProbeInputs)
    checkpoint_id: str = ""
    extra_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitMetrics:
    """FP64 predictive, probabilistic, ranking, and excess-loss metrics for one split."""

    split_name: str
    n_sessions: int
    n_valid_obs: int
    mse: float
    mse_se: float
    rmse: float
    mse_null: float
    r2_zero: float
    r2_centered: float
    crps: float
    crps_null: float
    crps_mode: str
    rank_ic_mean: float
    rank_ic_std: float
    rank_ic_ir: float
    rank_ic_hac_se: float
    rank_ic_hac_t: float
    rank_ic_hac_lags: int
    rank_ic_n_sessions: int
    quintile_q5_minus_q1: float
    quintile_monotone: bool
    excess_mse_vs_bayes: float | None
    excess_crps_vs_bayes: float | None
    avoidable_excess_mse: float
    reducible_gain_mse_vs_null: float


@dataclass(frozen=True)
class MemorizationReport:
    """Orthogonal memorization evidence (shuffled-label, Bayes, asset-ID, stagnation)."""

    flagged: bool
    reasons: tuple[str, ...]
    shuffled_label_mem_ratio: float | None
    bayes_penetration_frac: float | None
    bayes_penetration_z: float | None
    static_pred_var_share_train: float
    static_pred_var_share_dev: float
    id_mem_corr_train: float | None
    id_mem_corr_dev: float | None
    id_perm_sensitivity: float | None
    probe_stagnation_detected: bool
    late_train_drop_frac: float | None
    late_probe_ic_delta: float | None


@dataclass(frozen=True)
class UnderfittingReport:
    """Three-way underfitting diagnosis (representation collapse vs optimization vs capacity)."""

    flagged: bool
    subtype: str
    reasons: tuple[str, ...]
    both_splits_high_excess: bool
    reducible_captured_frac_train: float | None
    reducible_captured_frac_dev: float | None
    grad_snr: float | None
    r_eff_pr: float | None
    erank_rv: float | None
    r_max: float | None
    rank_utilization: float | None
    dead_feature_frac: float | None


@dataclass(frozen=True)
class EffectiveLearningReport:
    """Strictly OOS effective learning efficiency metrics (zero credit for memorization)."""

    n_eff_obs_dev: float
    t_eff_sessions_dev: float
    cs_eff_breadth_dev: float
    delta_excess_mse_oos: float
    delta_excess_crps_oos: float
    certified_delta_excess_mse_oos: float
    certified_delta_excess_crps_oos: float
    eff_per_n_eff_obs: float
    eff_per_opt_step: float
    eff_per_gpu_sec: float | None
    eff_per_byte_read: float | None
    excess_mse_reduction_factor: float | None
    null_mse_gain_pct: float
    zero_credit_reason: str | None


@dataclass(frozen=True)
class FamilyGateReport:
    """Complete per-family independent gate verdict and full quantitative telemetry."""

    family_id: str
    checkpoint_id: str
    cross_family_blending_forbidden: bool
    mode_a_seal_verified: bool
    split_day_bounds: dict[str, int]
    regime_label: RegimeLabel
    gate_pass: bool
    leakage_flagged: bool
    overfit_flagged: bool
    overfit_ratio_mse: float
    overfit_ratio_crps: float
    mse_generalization_gap: float
    rank_ic_generalization_gap: float
    rank_ic_retention: float | None
    train_metrics: SplitMetrics
    cal_metrics: SplitMetrics | None
    dev_metrics: SplitMetrics
    memorization: MemorizationReport
    underfitting: UnderfittingReport
    effective_learning: EffectiveLearningReport
    summary_flags: tuple[str, ...]
    remediation_actions: tuple[str, ...]


def _norm_cdf_pdf(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    inv_sqrt2pi = 1.0 / math.sqrt(2.0 * math.pi)
    # Vectorized exact math.erf in FP64 (no scipy dependency required!)
    vec_erf = np.frompyfunc(math.erf, 1, 1)
    cdf = 0.5 * (1.0 + vec_erf(z * inv_sqrt2).astype(np.float64))
    pdf = inv_sqrt2pi * np.exp(-0.5 * np.minimum(z * z, 700.0))
    return cdf, pdf


def compute_crps_gaussian(
    y_true: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    valid: np.ndarray,
) -> float:
    """Exact closed-form Gaussian CRPS in FP64 on valid entries."""
    y = _assert_strict_fp32_or_fp64(y_true, "y_true")[valid]
    m = _assert_strict_fp32_or_fp64(mu, "mu")[valid]
    s = _assert_strict_fp32_or_fp64(sigma, "sigma")[valid]
    if y.size == 0:
        return 0.0
    if np.any(~np.isfinite(s)) or np.any(s < 0.0):
        raise ValueError("sigma_hat must be finite and >= 0 on all valid entries")
    # Scale-invariant Gaussian CRPS (exact homogeneity across 1e-200..1e+200)
    scale = float(
        max(
            float(np.max(np.abs(y))),
            float(np.max(np.abs(m))),
            float(np.max(s)),
        )
    )
    if scale == 0.0:
        return 0.0
    ys = y / scale
    ms = m / scale
    ss = s / scale
    # Limit sigma -> 0+ is exact |y - mu|
    pos = ss > 1e-15
    crps_arr = np.abs(ys - ms)
    if np.any(pos):
        sp = ss[pos]
        zp = (ys[pos] - ms[pos]) / sp
        cdf, pdf = _norm_cdf_pdf(zp)
        crps_pos = sp * (zp * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / math.sqrt(math.pi))
        crps_arr[pos] = np.maximum(crps_pos, 0.0)
    return float(scale * float(np.mean(crps_arr)))


def compute_crps_quantiles(
    y_true: np.ndarray,
    quantiles: np.ndarray,
    quantile_levels: Sequence[float],
    valid: np.ndarray,
) -> float:
    """Exact CRPS (`2 * integral_0^1 rho_tau(y, Q(tau)) dtau`) of the piecewise-linear quantile law.

    Linearly interpolates the monotone-sorted quantile knots `(tau_k, q_k)` on `[tau_0, tau_{K-1}]`
    and linearly continues the two outer segments to `tau = 0` and `tau = 1`, then integrates
    `2 * pinball_tau(y, Q(tau))` analytically on every segment (splitting exactly at `Q(tau) == y`).
    Eliminates narrow-grid normalization bias while remaining exact to machine precision.
    """
    taus = _assert_strict_fp32_or_fp64(quantile_levels, "quantile_levels").reshape(-1)
    if taus.ndim != 1 or taus.size < 2 or np.any((taus <= 0.0) | (taus >= 1.0)):
        raise ValueError("quantile_levels must be 1D strictly inside (0, 1) with >= 2 levels")
    if np.any(np.diff(taus) <= 0.0):
        raise ValueError("quantile_levels must be strictly increasing")
    q_arr = _assert_strict_fp32_or_fp64(quantiles, "quantiles")
    y_arr = _assert_strict_fp32_or_fp64(y_true, "y_true")
    if q_arr.shape != (*y_arr.shape, taus.size):
        raise ValueError(f"quantiles shape {q_arr.shape} != {(*y_arr.shape, taus.size)}")
    yv = y_arr[valid]
    qv = q_arr[valid]
    if yv.size == 0:
        return 0.0
    if not np.all(np.isfinite(qv)):
        raise ValueError("quantiles contains non-finite values on valid entries")
    # Scale-normalize for exact homogeneity across 1e-200..1e+200 without threshold bias
    q_scale = float(max(float(np.max(np.abs(yv))), float(np.max(np.abs(qv)))))
    if q_scale == 0.0:
        return 0.0
    yv_s = yv / q_scale
    # Ensure non-crossing monotone quantile knots per observation
    q_sorted = np.sort(qv / q_scale, axis=1)
    slope_lo = (q_sorted[:, 1] - q_sorted[:, 0]) / max(float(taus[1] - taus[0]), 1e-12)
    slope_hi = (q_sorted[:, -1] - q_sorted[:, -2]) / max(float(taus[-1] - taus[-2]), 1e-12)
    q0 = q_sorted[:, 0] - slope_lo * float(taus[0])
    q1 = q_sorted[:, -1] + slope_hi * (1.0 - float(taus[-1]))
    q_ext = np.concatenate([q0[:, None], q_sorted, q1[:, None]], axis=1)
    t_ext = np.concatenate([[0.0], taus, [1.0]])

    def _int_linear_branch(
        c: np.ndarray,
        slope: np.ndarray,
        ta: np.ndarray,
        tb: np.ndarray,
        upper_branch: bool,
    ) -> np.ndarray:
        """Exact integral of 2 * (tau - s) * (c - slope * tau) dtau on [ta, tb]."""
        s_off = 0.0 if upper_branch else 1.0
        dt = tb - ta
        t2 = 0.5 * (tb * tb - ta * ta)
        t3 = (tb * tb * tb - ta * ta * ta) / 3.0
        return 2.0 * (-slope * t3 + (c + s_off * slope) * t2 - s_off * c * dt)

    total_crps = np.zeros_like(yv_s, dtype=np.float64)
    for k in range(t_ext.size - 1):
        ta = float(t_ext[k])
        tb = float(t_ext[k + 1])
        dt = tb - ta
        if dt <= 0.0:
            continue
        qa = q_ext[:, k]
        qb = q_ext[:, k + 1]
        m = (qb - qa) / dt
        c = yv_s - qa + m * ta
        ta_v = np.full_like(yv_s, ta)
        tb_v = np.full_like(yv_s, tb)
        pos_m = m > 1e-15
        t_star = np.where(
            pos_m,
            np.clip(ta + (yv_s - qa) / np.where(pos_m, m, 1.0), ta, tb),
            np.where(yv_s >= qa, tb, ta),
        )
        seg_upper = _int_linear_branch(c, m, ta_v, t_star, upper_branch=True)
        seg_lower = _int_linear_branch(c, m, t_star, tb_v, upper_branch=False)
        total_crps += np.maximum(seg_upper + seg_lower, 0.0)
    return float(q_scale * float(np.mean(total_crps)))


def _midranks(x: np.ndarray) -> np.ndarray:
    """Tie-aware average ranks in FP64 (zero scipy dependency)."""
    n = x.size
    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _spearman_corr_1d(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 4:
        return None
    ra = _midranks(a)
    rb = _midranks(b)
    da = ra - float(np.mean(ra))
    db = rb - float(np.mean(rb))
    na = float(np.dot(da, da))
    nb = float(np.dot(db, db))
    if na <= 1e-18 or nb <= 1e-18:
        return 0.0
    return float(np.dot(da, db) / math.sqrt(na * nb))


def _bartlett_hac_mean_se(
    series: np.ndarray, max_lags: int | None = None
) -> tuple[float, float, int, float]:
    """Scale-invariant Newey-West Bartlett HAC mean, SE, lag count, and LRV/Var inflation ratio."""
    arr = np.asarray(series, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    t_n = int(arr.size)
    if t_n == 0:
        return 0.0, 0.0, 0, 1.0
    mean_v = float(np.mean(arr))
    if t_n == 1:
        return mean_v, 0.0, 0, 1.0
    x = arr - mean_v
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return mean_v, 0.0, 0, 1.0
    xs = x / scale
    var0 = float(np.dot(xs, xs) / t_n)
    lags = (
        min(math.floor(4.0 * ((t_n / 100.0) ** (2.0 / 9.0))), t_n - 1)
        if max_lags is None
        else min(max(0, int(max_lags)), t_n - 1)
    )
    lrv = var0
    for k in range(1, lags + 1):
        w_k = 1.0 - float(k) / float(lags + 1)
        cov_k = float(np.dot(xs[k:], xs[:-k]) / t_n)
        lrv += 2.0 * w_k * cov_k
    lrv = max(lrv, 0.0)
    se = scale * math.sqrt(lrv / t_n)
    inflation = (lrv / var0) if var0 > 1e-30 else 1.0
    return mean_v, se, lags, max(inflation, 1.0)


def compute_cross_sectional_rank_ic_hac(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    valid: np.ndarray,
    *,
    hac_lags: int | None = None,
) -> dict[str, Any]:
    """Compute per-session Spearman RankIC, ICIR, Newey-West HAC t-stat, and quintile spread."""
    yp = np.asarray(y_pred, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.float64)
    vm = np.asarray(valid, dtype=np.bool_)
    if yp.ndim != 2 or yt.shape != yp.shape or vm.shape != yp.shape:
        raise ValueError(
            f"Expected matching 2D [T, N] arrays, got {yp.shape}, {yt.shape}, {vm.shape}"
        )
    ics: list[float] = []
    q_spreads: list[float] = []
    q_means_acc = np.zeros(5, dtype=np.float64)
    q_sessions = 0

    for t in range(yp.shape[0]):
        mt = vm[t]
        if int(np.sum(mt)) < 4:
            continue
        pt = yp[t, mt]
        rt = yt[t, mt]
        c = _spearman_corr_1d(pt, rt)
        if c is not None and math.isfinite(c):
            ics.append(c)
        if pt.size >= 5:
            ranks = _midranks(pt)
            bins = np.minimum((np.ceil(ranks / pt.size * 5.0).astype(np.int64) - 1), 4)
            bins = np.maximum(bins, 0)
            ok_all = True
            q_cur = np.zeros(5, dtype=np.float64)
            for q in range(5):
                mq = bins == q
                if not np.any(mq):
                    ok_all = False
                    break
                q_cur[q] = float(np.mean(rt[mq]))
            if ok_all:
                q_means_acc += q_cur
                q_spreads.append(float(q_cur[4] - q_cur[0]))
                q_sessions += 1

    ic_arr = np.asarray(ics, dtype=np.float64)
    if ic_arr.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "icir": 0.0,
            "hac_se": 0.0,
            "hac_t": 0.0,
            "hac_lags": 0,
            "n_sessions": 0,
            "q5_minus_q1": 0.0,
            "quintile_monotone": False,
        }
    mean_ic, hac_se, lags, _ = _bartlett_hac_mean_se(ic_arr, max_lags=hac_lags)
    std_ic = float(np.std(ic_arr, ddof=1)) if ic_arr.size >= 2 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 1e-15 else 0.0
    hac_t = (mean_ic / hac_se) if hac_se > 1e-15 else 0.0
    if q_sessions > 0:
        q_avg = q_means_acc / float(q_sessions)
        q_spread = float(np.mean(q_spreads))
        q_mono = bool(np.all(np.diff(q_avg) >= -1e-12) and (q_avg[4] > q_avg[0]))
    else:
        q_spread = 0.0
        q_mono = False
    return {
        "mean": mean_ic,
        "std": std_ic,
        "icir": icir,
        "hac_se": hac_se,
        "hac_t": hac_t,
        "hac_lags": lags,
        "n_sessions": int(ic_arr.size),
        "q5_minus_q1": q_spread,
        "quintile_monotone": q_mono,
    }


def compute_representation_rank_metrics(
    hidden_repr: np.ndarray,
    *,
    dead_std_tol: float = 1e-6,
) -> dict[str, float]:
    """Compute exact scale-invariant FP64 `r_eff_pr` & Roy-Vetterli `erank_rv`."""
    arr = _assert_strict_fp32_or_fp64(hidden_repr, "hidden_repr")
    if arr.ndim == 3:
        arr = arr.reshape(-1, arr.shape[-1])
    if arr.ndim != 2:
        raise ValueError(f"hidden_repr must be 2D [N, D] or 3D [T, N, D], got {arr.shape}")
    row_ok = np.all(np.isfinite(arr), axis=-1)
    h = arr[row_ok]
    n_rows, d_feat = int(h.shape[0]), int(h.shape[1])
    if n_rows < 2 or d_feat < 1:
        return {
            "r_eff_pr": 0.0,
            "erank_rv": 0.0,
            "r_max": 0.0,
            "rank_utilization": 0.0,
            "dead_feature_frac": 1.0,
        }
    r_max = float(min(n_rows - 1, d_feat))
    scale = float(np.max(np.abs(h)))
    if scale == 0.0:
        return {
            "r_eff_pr": 0.0,
            "erank_rv": 0.0,
            "r_max": r_max,
            "rank_utilization": 0.0,
            "dead_feature_frac": 1.0,
        }
    hs = h / scale
    zc = hs - np.mean(hs, axis=0, keepdims=True)
    zc_scale = float(np.max(np.abs(zc)))
    col_std = scale * np.std(zc, axis=0, ddof=1)
    dead_frac = float(np.mean(col_std < dead_std_tol))
    if zc_scale == 0.0:
        return {
            "r_eff_pr": 0.0,
            "erank_rv": 0.0,
            "r_max": r_max,
            "rank_utilization": 0.0,
            "dead_feature_frac": dead_frac,
        }
    zn = zc / zc_scale
    s = np.linalg.svd(zn, full_matrices=False, compute_uv=False)
    lam = s * s
    tr = float(np.sum(lam))
    tr2 = float(np.sum(lam * lam))
    if tr <= 1e-300 or tr2 <= 1e-300:
        r_eff = 0.0
        erank = 0.0
    else:
        r_eff = float(min(max((tr * tr) / tr2, 1.0), r_max))
        p = lam / tr
        p = p[p > 1e-18]
        erank = float(min(max(math.exp(-float(np.sum(p * np.log(p)))), 1.0), r_max))
    return {
        "r_eff_pr": r_eff,
        "erank_rv": erank,
        "r_max": r_max,
        "rank_utilization": r_eff / r_max,
        "dead_feature_frac": dead_frac,
    }


def compute_gradient_snr_metrics(
    grad_samples: np.ndarray | None = None,
    *,
    grad_mean_norm_sq: float | None = None,
    grad_var_norm_sq: float | None = None,
    eps: float = 1e-18,
) -> float | None:
    """Compute scale-invariant gradient SNR `||E[g]||^2 / E[||g - E[g]||^2]` in FP64."""
    if grad_samples is not None:
        g = _assert_strict_fp32_or_fp64(grad_samples, "grad_samples")
        if g.ndim != 2 or g.shape[0] < 2 or g.shape[1] < 1:
            raise ValueError(f"grad_samples must be 2D [M>=2, P>=1], got {g.shape}")
        if not np.all(np.isfinite(g)):
            raise ValueError("grad_samples contains non-finite values")
        scale = float(np.max(np.abs(g)))
        if scale == 0.0:
            return 0.0
        gs = g / scale
        mean_g = np.mean(gs, axis=0, keepdims=True)
        sig_sq = float(np.sum(mean_g * mean_g))
        diff = gs - mean_g
        noise_sq = float(np.sum(diff * diff) / float(g.shape[0] - 1))
        return sig_sq / (noise_sq + eps)
    if grad_mean_norm_sq is not None and grad_var_norm_sq is not None:
        sig = _req_finite_float(grad_mean_norm_sq, "grad_mean_norm_sq", min_val=0.0)
        noi = _req_finite_float(grad_var_norm_sq, "grad_var_norm_sq", min_val=0.0)
        return sig / (noi + eps)
    return None


def compute_effective_sample_size(
    y_true: np.ndarray,
    valid: np.ndarray,
) -> tuple[float, float, float]:
    """Estimate `N_eff = T_eff * N_cs_eff` adjusting for serial & cross-sectional correlation.

    Never conflates `T * N` correlated observations with independent draws (`#390`):
      - `T_eff`: Bartlett HAC autocorrelation adjustment using BOTH daily cross-sectional squared
        energy `E_t = mean_i(y_{t,i}^2)` (volatility clustering!) and daily cross-sectional mean
        `m_t = mean_i(y_{t,i})`: `T / max(LRV_E/Var_E, LRV_m/Var_m, 1.0)`.
      - `N_cs_eff`: empirical participation ratio `(tr C)^2 / tr(C^2)` of the cross-sectional
        target correlation matrix (capped by mean valid assets per session).
    """
    yt = _assert_strict_fp32_or_fp64(y_true, "y_true")
    vm = np.asarray(valid, dtype=np.bool_)
    t_len, _n_assets = yt.shape
    sess_valid_counts = np.sum(vm, axis=1)
    active_t = sess_valid_counts >= 1
    n_active_t = int(np.sum(active_t))
    if n_active_t == 0:
        return 0.0, 0.0, 0.0

    y_valid_all = yt[vm]
    y_scale = float(np.max(np.abs(y_valid_all))) if y_valid_all.size > 0 else 0.0
    if y_scale == 0.0:
        y_scale = 1.0

    # Serial dependence via BOTH daily cross-sectional squared energy (vol clustering) and mean
    cs_energy = np.zeros(n_active_t, dtype=np.float64)
    cs_mean = np.zeros(n_active_t, dtype=np.float64)
    idx = 0
    for t in range(t_len):
        if active_t[t]:
            ys = yt[t, vm[t]] / y_scale
            cs_energy[idx] = float(np.mean(ys * ys))
            cs_mean[idx] = float(np.mean(ys))
            idx += 1
    _, _, _, infl_energy = _bartlett_hac_mean_se(cs_energy)
    _, _, _, infl_mean = _bartlett_hac_mean_se(cs_mean)
    inflation = max(infl_energy, infl_mean, 1.0)
    t_eff = max(float(n_active_t) / inflation, 1.0)

    # Cross-sectional effective breadth via centered target matrix participation ratio
    mean_cs_valid = float(np.mean(sess_valid_counts[active_t]))
    y_clean = (np.where(vm, yt, 0.0)[active_t]) / y_scale
    y_std = np.std(y_clean, axis=0)
    ok_cols = y_std > 1e-12
    if int(np.sum(ok_cols)) >= 2 and n_active_t >= 2:
        yn = (y_clean[:, ok_cols] - np.mean(y_clean[:, ok_cols], axis=0, keepdims=True)) / y_std[
            ok_cols
        ]
        # Dual or primal Gram for speed
        if yn.shape[0] <= yn.shape[1]:
            g = yn @ yn.T
        else:
            g = yn.T @ yn
        tr = float(np.trace(g))
        tr2 = float(np.sum(g * g))
        cs_eff = (tr * tr) / tr2 if tr2 > 1e-30 else 1.0
        cs_eff = float(min(max(cs_eff, 1.0), mean_cs_valid))
    else:
        cs_eff = min(mean_cs_valid, 1.0)
    return t_eff * cs_eff, t_eff, cs_eff


def _prepare_split_arrays(
    sp: SplitPredictions, split_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yp = _assert_strict_fp32_or_fp64(sp.y_pred, f"{split_name}.y_pred")
    yt = _assert_strict_fp32_or_fp64(sp.y_true, f"{split_name}.y_true")
    if yp.ndim == 1:
        yp = yp[:, None]
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim != 2 or yt.shape != yp.shape:
        raise ValueError(
            f"{split_name}: y_pred {yp.shape} and y_true {yt.shape} must match 2D [T, N]"
        )
    days = np.asarray(sp.day_ints).reshape(-1)
    if days.shape[0] != yp.shape[0]:
        raise ValueError(f"{split_name}: day_ints length {days.shape[0]} != T ({yp.shape[0]})")
    if sp.valid_mask is None:
        vm = np.ones_like(yp, dtype=np.bool_)
    else:
        vm_raw = np.asarray(sp.valid_mask)
        if vm_raw.ndim == 1:
            vm_raw = vm_raw[:, None]
        if vm_raw.shape != yp.shape:
            raise ValueError(f"{split_name}: valid_mask shape {vm_raw.shape} != {yp.shape}")
        vm = (
            vm_raw.astype(np.bool_, copy=False)
            if vm_raw.dtype == np.bool_
            else (np.isfinite(vm_raw) & (vm_raw > 0.5))
        )
    vm_eff = vm & np.isfinite(yp) & np.isfinite(yt)
    return yp, yt, vm_eff


_MAX_FINITE_SQ: float = 1e300


def _safe_square(x: float) -> float:
    ax = abs(float(x))
    if ax > 1e150:
        return _MAX_FINITE_SQ
    return ax * ax


def _evaluate_split(
    sp: SplitPredictions,
    split_name: str,
    *,
    bayes_floor_mse: float | None,
    bayes_floor_crps: float | None,
) -> SplitMetrics:
    yp, yt, vm = _prepare_split_arrays(sp, split_name)
    n_obs = int(np.sum(vm))
    if n_obs == 0:
        return SplitMetrics(
            split_name=split_name,
            n_sessions=int(yp.shape[0]),
            n_valid_obs=0,
            mse=0.0,
            mse_se=0.0,
            rmse=0.0,
            mse_null=0.0,
            r2_zero=0.0,
            r2_centered=0.0,
            crps=0.0,
            crps_null=0.0,
            crps_mode="empty",
            rank_ic_mean=0.0,
            rank_ic_std=0.0,
            rank_ic_ir=0.0,
            rank_ic_hac_se=0.0,
            rank_ic_hac_t=0.0,
            rank_ic_hac_lags=0,
            rank_ic_n_sessions=0,
            quintile_q5_minus_q1=0.0,
            quintile_monotone=False,
            excess_mse_vs_bayes=None,
            excess_crps_vs_bayes=None,
            avoidable_excess_mse=0.0,
            reducible_gain_mse_vs_null=0.0,
        )

    # Scale-invariant RMS / R^2 (exact from 1e-200 to 1e+200 without float64 squaring overflow!)
    err_v = yp[vm] - yt[vm]
    y_v = yt[vm]
    s_err = float(np.max(np.abs(err_v))) if err_v.size > 0 else 0.0
    s_y = float(np.max(np.abs(y_v))) if y_v.size > 0 else 0.0
    rmse = s_err * math.sqrt(float(np.mean((err_v / s_err) ** 2))) if s_err > 0.0 else 0.0
    y_rms = s_y * math.sqrt(float(np.mean((y_v / s_y) ** 2))) if s_y > 0.0 else 0.0
    y_mean = float(np.mean(y_v))
    yc_v = y_v - y_mean
    s_yc = float(np.max(np.abs(yc_v))) if yc_v.size > 0 else 0.0
    y_std = s_yc * math.sqrt(float(np.mean((yc_v / s_yc) ** 2))) if s_yc > 0.0 else 0.0

    mse = _safe_square(rmse)
    mse_null = _safe_square(y_rms)
    r2_zero = (1.0 - (rmse / y_rms) ** 2) if y_rms > 0.0 else 0.0
    r2_centered = (1.0 - (rmse / y_std) ** 2) if y_std > 0.0 else 0.0

    # Session-clustered HAC SE on daily mean squared error (overflow-safe)
    s_day = max(s_err, 1e-300)
    daily_mse_scaled = [
        float(np.mean(((yp[t, vm[t]] - yt[t, vm[t]]) / s_day) ** 2))
        for t in range(yp.shape[0])
        if np.any(vm[t])
    ]
    _, mse_se_scaled, _, _ = _bartlett_hac_mean_se(np.asarray(daily_mse_scaled, dtype=np.float64))
    mse_se = (
        min(mse_se_scaled * s_day * s_day, _MAX_FINITE_SQ) if s_day <= 1e150 else _MAX_FINITE_SQ
    )

    # CRPS (quantile > Gaussian > point-mass MAE) with MATCHED empirical-distribution null!
    if sp.quantiles is not None and sp.quantile_levels is not None:
        crps = compute_crps_quantiles(yt, sp.quantiles, sp.quantile_levels, vm)
        crps_mode = "quantiles"
        taus_arr = _assert_strict_fp32_or_fp64(sp.quantile_levels, "quantile_levels").reshape(-1)
        q_emp_1d = np.quantile(y_v, taus_arr)
        q_null = np.broadcast_to(q_emp_1d[None, None, :], (*yt.shape, taus_arr.size))
        crps_null = compute_crps_quantiles(yt, q_null, taus_arr, vm)
    elif sp.sigma_hat is not None:
        sig = _assert_strict_fp32_or_fp64(sp.sigma_hat, f"{split_name}.sigma_hat")
        if sig.ndim == 1:
            sig = sig[:, None]
        crps = compute_crps_gaussian(yt, yp, sig, vm)
        crps_mode = "gaussian"
        sig_null = np.full_like(yt, max(y_rms, 1e-18))
        crps_null = compute_crps_gaussian(yt, np.zeros_like(yt), sig_null, vm)
    else:
        crps = float(np.mean(np.abs(err_v)))
        crps_mode = "point_mae"
        crps_null = float(np.mean(np.abs(y_v)))

    ric = compute_cross_sectional_rank_ic_hac(yp, yt, vm)
    ex_mse = (mse - bayes_floor_mse) if bayes_floor_mse is not None else None
    ex_crps = (crps - bayes_floor_crps) if bayes_floor_crps is not None else None
    ref_floor = min(mse_null, bayes_floor_mse) if bayes_floor_mse is not None else mse_null
    avoidable_ex = max(mse - ref_floor, 0.0)
    gain_vs_null = mse_null - mse

    return SplitMetrics(
        split_name=split_name,
        n_sessions=int(yp.shape[0]),
        n_valid_obs=n_obs,
        mse=mse,
        mse_se=mse_se,
        rmse=rmse,
        mse_null=mse_null,
        r2_zero=r2_zero,
        r2_centered=r2_centered,
        crps=crps,
        crps_null=crps_null,
        crps_mode=crps_mode,
        rank_ic_mean=float(ric["mean"]),
        rank_ic_std=float(ric["std"]),
        rank_ic_ir=float(ric["icir"]),
        rank_ic_hac_se=float(ric["hac_se"]),
        rank_ic_hac_t=float(ric["hac_t"]),
        rank_ic_hac_lags=int(ric["hac_lags"]),
        rank_ic_n_sessions=int(ric["n_sessions"]),
        quintile_q5_minus_q1=float(ric["q5_minus_q1"]),
        quintile_monotone=bool(ric["quintile_monotone"]),
        excess_mse_vs_bayes=ex_mse,
        excess_crps_vs_bayes=ex_crps,
        avoidable_excess_mse=avoidable_ex,
        reducible_gain_mse_vs_null=gain_vs_null,
    )


def _static_entity_var_share_by_ids(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    valid: np.ndarray,
    asset_ids: np.ndarray | None,
) -> tuple[float, dict[int, float], dict[int, float]]:
    """Decompose cross-sectional prediction variance into static entity fixed-effect vs dynamic.

    When `asset_ids` (`[T, N]` or `[N]`) is provided, aggregates by permanent entity ID so dynamic
    universes and unequal `N_train != N_dev` panels align cleanly without column-index drift.
    """
    t_len, n_assets = y_pred.shape
    if n_assets < 2 or t_len < 2:
        return 0.0, {}, {}

    # Remove daily cross-sectional mean so pure market-level shifts don't bias entity fixed effects
    yp_cs = np.full_like(y_pred, np.nan)
    for t in range(t_len):
        mt = valid[t]
        if int(np.sum(mt)) >= 2:
            yp_cs[t, mt] = y_pred[t, mt] - float(np.mean(y_pred[t, mt]))

    if asset_ids is not None:
        aids_raw = np.asarray(asset_ids)
        if aids_raw.ndim == 1 and aids_raw.shape[0] == n_assets:
            aids_2d = np.broadcast_to(aids_raw[None, :], (t_len, n_assets))
        elif aids_raw.shape == (t_len, n_assets):
            aids_2d = aids_raw
        else:
            raise ValueError(
                f"asset_ids shape {aids_raw.shape} incompatible with [T={t_len}, N={n_assets}]"
            )
    else:
        aids_2d = np.broadcast_to(np.arange(n_assets, dtype=np.int64)[None, :], (t_len, n_assets))

    ok_all = np.isfinite(yp_cs) & valid & (aids_2d >= 0)
    if not np.any(ok_all):
        return 0.0, {}, {}
    vals_cs = yp_cs[ok_all]
    s_v = float(np.max(np.abs(vals_cs)))
    if s_v == 0.0:
        return 0.0, {}, {}
    tot_var = float(np.var(vals_cs / s_v))
    if tot_var <= 1e-18:
        return 0.0, {}, {}

    sum_p: dict[int, float] = {}
    sum_y: dict[int, float] = {}
    cnt: dict[int, int] = {}
    a_flat = aids_2d[ok_all].astype(np.int64, copy=False)
    p_flat = vals_cs
    y_flat = y_true[ok_all]
    for aid_i, pv, yv in zip(a_flat.tolist(), p_flat.tolist(), y_flat.tolist(), strict=True):
        sum_p[aid_i] = sum_p.get(aid_i, 0.0) + pv
        sum_y[aid_i] = sum_y.get(aid_i, 0.0) + yv
        cnt[aid_i] = cnt.get(aid_i, 0) + 1

    alpha_by_id: dict[int, float] = {}
    ybar_by_id: dict[int, float] = {}
    for aid_i, c_i in cnt.items():
        if c_i >= 2:
            alpha_by_id[aid_i] = sum_p[aid_i] / float(c_i)
            ybar_by_id[aid_i] = sum_y[aid_i] / float(c_i)

    static_vals = [alpha_by_id[aid_i] / s_v for aid_i in a_flat.tolist() if aid_i in alpha_by_id]
    if len(static_vals) < 2:
        return 0.0, alpha_by_id, ybar_by_id
    static_var = float(np.var(np.asarray(static_vals, dtype=np.float64)))
    return float(min(max(static_var / tot_var, 0.0), 1.0)), alpha_by_id, ybar_by_id


def _resolve_split_bayes_mse_floors(
    bundle: FamilyDiagnosticBundle,
    tr_m: SplitMetrics,
    dv_m: SplitMetrics,
) -> tuple[float | None, float | None]:
    """Resolve vol-regime-safe per-split Bayes MSE floors (immune to GFC <-> Calm vol shifts)."""
    if bundle.bayes_r2_ceiling is not None:
        r2_cap = _req_finite_float(bundle.bayes_r2_ceiling, "bayes_r2_ceiling", min_val=0.0)
        if r2_cap >= 1.0:
            raise ValueError(f"bayes_r2_ceiling must be < 1.0, got {r2_cap}")
        return (1.0 - r2_cap) * tr_m.mse_null, (1.0 - r2_cap) * dv_m.mse_null

    if bundle.bayes_floor_mse_train is not None or bundle.bayes_floor_mse_dev is not None:
        fl_tr = (
            _req_finite_float(bundle.bayes_floor_mse_train, "bayes_floor_mse_train", min_val=0.0)
            if bundle.bayes_floor_mse_train is not None
            else bundle.bayes_floor_mse
        )
        fl_dv = (
            _req_finite_float(bundle.bayes_floor_mse_dev, "bayes_floor_mse_dev", min_val=0.0)
            if bundle.bayes_floor_mse_dev is not None
            else bundle.bayes_floor_mse
        )
        return fl_tr, fl_dv

    if bundle.bayes_floor_mse is None:
        return None, None

    scalar_fl = _req_finite_float(bundle.bayes_floor_mse, "bayes_floor_mse", min_val=0.0)
    min_null = min(tr_m.mse_null, dv_m.mse_null)
    max_null = max(tr_m.mse_null, dv_m.mse_null)
    if min_null <= 1e-30:
        return scalar_fl, scalar_fl
    vol_ratio = max_null / min_null
    if vol_ratio <= 1.25 and scalar_fl <= min_null:
        return scalar_fl, scalar_fl

    # Volatility regime shift between train & dev: translate scalar floor into scale-invariant
    # implied Bayes R^2 ceiling so neither high->low nor low->high vol shifts trigger false flags!
    n_tot = max(tr_m.n_valid_obs + dv_m.n_valid_obs, 1)
    pooled_null = (tr_m.n_valid_obs * tr_m.mse_null + dv_m.n_valid_obs * dv_m.mse_null) / float(
        n_tot
    )
    mid_null = 0.5 * (tr_m.mse_null + dv_m.mse_null)
    inter_ref = max(pooled_null, mid_null)
    if scalar_fl <= min_null:
        ref_null = min_null
    elif scalar_fl <= inter_ref:
        ref_null = inter_ref
    else:
        ref_null = max_null
    r2_implied = min(max(1.0 - scalar_fl / max(ref_null, 1e-300), 0.0), 0.999)
    return (1.0 - r2_implied) * tr_m.mse_null, (1.0 - r2_implied) * dv_m.mse_null


def _diagnose_memorization(
    bundle: FamilyDiagnosticBundle,
    tr_m: SplitMetrics,
    dv_m: SplitMetrics,
    tr_yp: np.ndarray,
    tr_yt: np.ndarray,
    tr_vm: np.ndarray,
    dv_yp: np.ndarray,
    dv_yt: np.ndarray,
    dv_vm: np.ndarray,
    th: GateThresholds,
    *,
    bayes_floor_mse_train: float | None,
) -> MemorizationReport:
    reasons: list[str] = []

    # 1. Shuffled-label memorization ratio
    shuf_ratio: float | None = None
    if bundle.mem_probes.shuffled_label_train_mse is not None and tr_m.mse_null > 0.0:
        shuf_mse = _req_finite_float(
            bundle.mem_probes.shuffled_label_train_mse,
            "shuffled_label_train_mse",
            min_val=0.0,
        )
        shuf_ratio = 1.0 - shuf_mse / tr_m.mse_null
        if shuf_ratio > th.max_shuffled_mem_ratio:
            reasons.append(
                f"SHUFFLED_LABEL_MEMORIZATION(ratio={shuf_ratio:.4f}>{th.max_shuffled_mem_ratio})"
            )

    # 2. Vol-normalized Bayes noise-floor penetration in training (fitting irreducible noise!)
    bayes_pen_frac: float | None = None
    bayes_pen_z: float | None = None
    if bayes_floor_mse_train is not None and bayes_floor_mse_train > 0.0:
        eff_fl_tr = min(bayes_floor_mse_train, tr_m.mse_null)
        pen = eff_fl_tr - tr_m.mse
        scale_tol_tr = 1e-12 * max(eff_fl_tr, 1e-300)
        bayes_pen_frac = pen / max(eff_fl_tr, 1e-300)
        bayes_pen_z = pen / max(tr_m.mse_se, scale_tol_tr)
        if bayes_pen_z > th.max_bayes_penetration_z and pen > scale_tol_tr:
            reasons.append(
                f"BAYES_NOISE_FLOOR_PENETRATION(train_mse={tr_m.mse:.6g}<bayes={eff_fl_tr:.6g},z={bayes_pen_z:.2f})"
            )

    # 3. Asset-ID / static-entity memorization (aligned by permanent asset_ids across N_tr != N_dv!)
    static_tr, alpha_tr_map, ybar_tr_map = _static_entity_var_share_by_ids(
        tr_yp, tr_yt, tr_vm, bundle.train.asset_ids
    )
    static_dv, alpha_dv_map, ybar_dv_map = _static_entity_var_share_by_ids(
        dv_yp, dv_yt, dv_vm, bundle.dev.asset_ids
    )

    id_corr_tr: float | None = None
    id_corr_dv: float | None = None
    tr_ids = sorted(set(alpha_tr_map.keys()) & set(ybar_tr_map.keys()))
    dv_ids = sorted(set(alpha_dv_map.keys()) & set(ybar_dv_map.keys()))
    if len(tr_ids) >= 4:
        id_corr_tr = _spearman_corr_1d(
            np.asarray([alpha_tr_map[k] for k in tr_ids], dtype=np.float64),
            np.asarray([ybar_tr_map[k] for k in tr_ids], dtype=np.float64),
        )
    if len(dv_ids) >= 4:
        id_corr_dv = _spearman_corr_1d(
            np.asarray([alpha_dv_map[k] for k in dv_ids], dtype=np.float64),
            np.asarray([ybar_dv_map[k] for k in dv_ids], dtype=np.float64),
        )
    if (
        static_tr > th.max_static_pred_var_share
        and id_corr_tr is not None
        and id_corr_tr > th.max_id_mem_train_corr
        and (
            id_corr_dv is None
            or id_corr_dv < th.min_id_mem_dev_corr
            or (id_corr_tr - id_corr_dv) > 0.35
            or dv_m.r2_zero <= 0.0
        )
    ):
        reasons.append(
            f"ASSET_ID_STATIC_MEMORIZATION(static_share={static_tr:.3f},corr_tr={id_corr_tr:.3f},corr_dv={id_corr_dv})"
        )

    # 4. Live asset-ID permutation sensitivity (optional)
    id_perm_sens = bundle.mem_probes.id_perm_sensitivity
    if (
        id_perm_sens is None
        and bundle.mem_probes.live_predict_fn is not None
        and bundle.mem_probes.live_features is not None
        and bundle.mem_probes.live_asset_ids is not None
    ):
        feats = np.asarray(bundle.mem_probes.live_features, dtype=np.float64)
        aids = np.asarray(bundle.mem_probes.live_asset_ids)
        base_out = np.asarray(bundle.mem_probes.live_predict_fn(feats, aids), dtype=np.float64)
        rng = np.random.default_rng(20260420)
        perm_aids = rng.permutation(aids)
        perm_out = np.asarray(bundle.mem_probes.live_predict_fn(feats, perm_aids), dtype=np.float64)
        base_norm = float(np.linalg.norm(base_out))
        id_perm_sens = float(np.linalg.norm(perm_out - base_out) / max(base_norm, 1e-12))
    if id_perm_sens is not None:
        id_perm_sens = _req_finite_float(id_perm_sens, "id_perm_sensitivity", min_val=0.0)
        if id_perm_sens > th.max_id_perm_sensitivity:
            reasons.append(
                f"LIVE_ASSET_ID_MEMORIZATION(perm_sens={id_perm_sens:.3f}>{th.max_id_perm_sensitivity})"
            )

    # 5. Late-epoch train-loss drop while frozen-probe transfer stagnates/degrades
    probe_stag = False
    late_tr_drop: float | None = None
    late_probe_delta: float | None = None
    trace = bundle.telemetry.epoch_trace
    if len(trace) >= 3:
        mid = len(trace) // 2
        p_mid, p_end = trace[mid], trace[-1]
        if p_mid.train_loss > 1e-18:
            late_tr_drop = (p_mid.train_loss - p_end.train_loss) / p_mid.train_loss
        if p_mid.frozen_probe_rank_ic is not None and p_end.frozen_probe_rank_ic is not None:
            late_probe_delta = float(p_end.frozen_probe_rank_ic - p_mid.frozen_probe_rank_ic)
            val_worsened_or_flat = p_end.val_loss >= p_mid.val_loss * 0.995
            if (
                late_tr_drop is not None
                and late_tr_drop >= th.probe_stagnation_min_train_drop_frac
                and late_probe_delta <= th.probe_stagnation_max_probe_gain
                and val_worsened_or_flat
            ):
                probe_stag = True
                reasons.append(
                    f"FROZEN_PROBE_STAGNATION(late_train_drop={late_tr_drop:.3f},delta_probe_ic={late_probe_delta:.4f})"
                )

    return MemorizationReport(
        flagged=len(reasons) > 0,
        reasons=tuple(reasons),
        shuffled_label_mem_ratio=shuf_ratio,
        bayes_penetration_frac=bayes_pen_frac,
        bayes_penetration_z=bayes_pen_z,
        static_pred_var_share_train=static_tr,
        static_pred_var_share_dev=static_dv,
        id_mem_corr_train=id_corr_tr,
        id_mem_corr_dev=id_corr_dv,
        id_perm_sensitivity=id_perm_sens,
        probe_stagnation_detected=probe_stag,
        late_train_drop_frac=late_tr_drop,
        late_probe_ic_delta=late_probe_delta,
    )


def _diagnose_underfitting(
    bundle: FamilyDiagnosticBundle,
    tr_m: SplitMetrics,
    dv_m: SplitMetrics,
    th: GateThresholds,
    *,
    bayes_floor_mse_train: float | None,
    bayes_floor_mse_dev: float | None,
) -> UnderfittingReport:
    reasons: list[str] = []

    # Representation rank metrics (prefer DEV hidden_repr, fallback train hidden_repr)
    h_repr = (
        bundle.dev.hidden_repr if bundle.dev.hidden_repr is not None else bundle.train.hidden_repr
    )
    r_eff_pr: float | None = None
    erank_rv: float | None = None
    r_max: float | None = None
    rank_util: float | None = None
    dead_frac: float | None = None
    if h_repr is not None:
        rm = compute_representation_rank_metrics(h_repr)
        r_eff_pr = rm["r_eff_pr"]
        erank_rv = rm["erank_rv"]
        r_max = rm["r_max"]
        rank_util = rm["rank_utilization"]
        dead_frac = rm["dead_feature_frac"]

    # Gradient SNR
    grad_snr = compute_gradient_snr_metrics(
        bundle.telemetry.grad_samples,
        grad_mean_norm_sq=bundle.telemetry.grad_mean_norm_sq,
        grad_var_norm_sq=bundle.telemetry.grad_var_norm_sq,
    )

    # Reducible gap captured on train & dev when per-split bayes floor is known
    cap_tr: float | None = None
    cap_dv: float | None = None
    if bayes_floor_mse_train is not None and bayes_floor_mse_dev is not None:
        red_tr = tr_m.mse_null - bayes_floor_mse_train
        red_dv = dv_m.mse_null - bayes_floor_mse_dev
        if red_tr > 1e-12 * max(tr_m.mse_null, 1e-300):
            cap_tr = (tr_m.mse_null - tr_m.mse) / red_tr
        if red_dv > 1e-12 * max(dv_m.mse_null, 1e-300):
            cap_dv = (dv_m.mse_null - dv_m.mse) / red_dv

    # Simultaneous high train & DEV excess loss
    if cap_tr is not None and cap_dv is not None:
        both_high_excess = (
            cap_tr < th.underfit_max_reducible_captured_frac
            and cap_dv < th.underfit_max_reducible_captured_frac
        )
    else:
        both_high_excess = (
            tr_m.r2_zero < th.underfit_min_r2_gain_over_null
            and dv_m.r2_zero < th.underfit_min_r2_gain_over_null
        )

    subtype = "NONE"
    if both_high_excess:
        reasons.append(
            f"BOTH_SPLITS_HIGH_EXCESS(r2_tr={tr_m.r2_zero:.5f},r2_dv={dv_m.r2_zero:.5f},cap_tr={cap_tr},cap_dv={cap_dv})"
        )
        is_collapsed = (
            r_eff_pr is not None
            and r_max is not None
            and r_max >= 4.0
            and (
                (rank_util is not None and rank_util < th.underfit_collapse_rank_util)
                or (r_max >= 16.0 and r_eff_pr < th.underfit_collapse_r_eff_abs)
            )
        )
        if is_collapsed:
            subtype = "UNDERFIT_REPRESENTATION_COLLAPSE"
            reasons.append(
                f"REPRESENTATION_COLLAPSE(r_eff={r_eff_pr:.2f},r_max={r_max:.1f},util={rank_util:.3f})"
            )
        elif grad_snr is not None and grad_snr < th.underfit_low_grad_snr:
            subtype = "UNDERFIT_OPTIMIZATION_BOTTLENECK"
            reasons.append(f"LOW_GRADIENT_SNR(grad_snr={grad_snr:.3e}<{th.underfit_low_grad_snr})")
        elif rank_util is not None and rank_util >= th.underfit_capacity_rank_util:
            subtype = "UNDERFIT_CAPACITY_LIMITED"
            reasons.append(
                f"REPRESENTATION_SATURATED_CAPACITY_LIMIT(util={rank_util:.3f}>={th.underfit_capacity_rank_util})"
            )
        else:
            subtype = "UNDERFIT_GENERAL"

    return UnderfittingReport(
        flagged=both_high_excess,
        subtype=subtype,
        reasons=tuple(reasons),
        both_splits_high_excess=both_high_excess,
        reducible_captured_frac_train=cap_tr,
        reducible_captured_frac_dev=cap_dv,
        grad_snr=grad_snr,
        r_eff_pr=r_eff_pr,
        erank_rv=erank_rv,
        r_max=r_max,
        rank_utilization=rank_util,
        dead_feature_frac=dead_frac,
    )


def _compute_effective_learning(
    bundle: FamilyDiagnosticBundle,
    dv_m: SplitMetrics,
    dv_yt: np.ndarray,
    dv_vm: np.ndarray,
    *,
    disqualified_reason: str | None,
    bayes_floor_mse_dev: float | None = None,
) -> EffectiveLearningReport:
    n_eff, t_eff, cs_eff = compute_effective_sample_size(dv_yt, dv_vm)
    init_mse = (
        _req_finite_float(bundle.telemetry.init_dev_mse, "init_dev_mse", min_val=0.0)
        if bundle.telemetry.init_dev_mse is not None
        else dv_m.mse_null
    )
    init_crps = (
        _req_finite_float(bundle.telemetry.init_dev_crps, "init_dev_crps", min_val=0.0)
        if bundle.telemetry.init_dev_crps is not None
        else dv_m.crps_null
    )
    delta_mse = init_mse - dv_m.mse
    delta_crps = init_crps - dv_m.crps

    if disqualified_reason is not None:
        cert_mse = 0.0
        cert_crps = 0.0
        zero_reason: str | None = disqualified_reason
    elif delta_mse <= 0.0:
        cert_mse = 0.0
        cert_crps = 0.0
        zero_reason = "NO_POSITIVE_OOS_MSE_REDUCTION"
    else:
        cert_mse = delta_mse
        cert_crps = max(delta_crps, 0.0)
        zero_reason = None

    opt_steps = max(int(bundle.telemetry.optimizer_steps), 1)
    eff_per_obs = cert_mse / max(n_eff, 1.0)
    eff_per_step = cert_mse / float(opt_steps)
    eff_per_gpu_sec = (
        cert_mse / _req_finite_float(bundle.telemetry.gpu_seconds, "gpu_seconds", min_val=1e-12)
        if bundle.telemetry.gpu_seconds is not None
        else None
    )
    eff_per_byte = (
        cert_mse
        / float(_req_finite_float(float(bundle.telemetry.bytes_read), "bytes_read", min_val=1.0))
        if bundle.telemetry.bytes_read is not None
        else None
    )

    # Honest excess-loss reduction factor (ONLY when Bayes floor is strictly below DEV MSE)
    red_factor: float | None = None
    eff_fl_dev = bayes_floor_mse_dev if bayes_floor_mse_dev is not None else bundle.bayes_floor_mse
    if eff_fl_dev is not None and disqualified_reason is None:
        ex_init = init_mse - eff_fl_dev
        ex_now = dv_m.mse - eff_fl_dev
        if ex_init > 1e-15 and ex_now > 1e-15:
            red_factor = ex_init / ex_now

    null_gain_pct = 100.0 * (dv_m.mse_null - dv_m.mse) / max(dv_m.mse_null, 1e-18)
    return EffectiveLearningReport(
        n_eff_obs_dev=n_eff,
        t_eff_sessions_dev=t_eff,
        cs_eff_breadth_dev=cs_eff,
        delta_excess_mse_oos=delta_mse,
        delta_excess_crps_oos=delta_crps,
        certified_delta_excess_mse_oos=cert_mse,
        certified_delta_excess_crps_oos=cert_crps,
        eff_per_n_eff_obs=eff_per_obs,
        eff_per_opt_step=eff_per_step,
        eff_per_gpu_sec=eff_per_gpu_sec,
        eff_per_byte_read=eff_per_byte,
        excess_mse_reduction_factor=red_factor,
        null_mse_gain_pct=null_gain_pct,
        zero_credit_reason=zero_reason,
    )


def diagnose_family_checkpoint(
    bundle: FamilyDiagnosticBundle,
    thresholds: GateThresholds | None = None,
) -> FamilyGateReport:
    """Run the full zero-memorization / zero-overfit / zero-underfit gate for ONE family."""
    fid = validate_family_id(bundle.family_id)
    th = thresholds if thresholds is not None else GateThresholds()

    if bundle.bayes_floor_mse is not None:
        _req_finite_float(bundle.bayes_floor_mse, "bayes_floor_mse", min_val=0.0)
    if bundle.bayes_floor_crps is not None:
        _req_finite_float(bundle.bayes_floor_crps, "bayes_floor_crps", min_val=0.0)
    crps_fl_tr = (
        _req_finite_float(bundle.bayes_floor_crps_train, "bayes_floor_crps_train", min_val=0.0)
        if bundle.bayes_floor_crps_train is not None
        else bundle.bayes_floor_crps
    )
    crps_fl_dv = (
        _req_finite_float(bundle.bayes_floor_crps_dev, "bayes_floor_crps_dev", min_val=0.0)
        if bundle.bayes_floor_crps_dev is not None
        else bundle.bayes_floor_crps
    )

    bounds = validate_chronological_splits(
        bundle.train.day_ints,
        bundle.cal_stage2.day_ints if bundle.cal_stage2 is not None else None,
        bundle.dev.day_ints,
        min_purge_days=th.min_purge_days,
    )

    tr_yp, tr_yt, tr_vm = _prepare_split_arrays(bundle.train, "train")
    dv_yp, dv_yt, dv_vm = _prepare_split_arrays(bundle.dev, "dev")

    tr_m = _evaluate_split(
        bundle.train,
        "train",
        bayes_floor_mse=bundle.bayes_floor_mse,
        bayes_floor_crps=crps_fl_tr,
    )
    ca_m = (
        _evaluate_split(
            bundle.cal_stage2,
            "cal_stage2",
            bayes_floor_mse=bundle.bayes_floor_mse,
            bayes_floor_crps=bundle.bayes_floor_crps,
        )
        if bundle.cal_stage2 is not None
        else None
    )
    dv_m = _evaluate_split(
        bundle.dev,
        "dev",
        bayes_floor_mse=bundle.bayes_floor_mse,
        bayes_floor_crps=crps_fl_dv,
    )

    if tr_m.n_valid_obs < 4 or dv_m.n_valid_obs < 4:
        mem_empty = MemorizationReport(
            flagged=False,
            reasons=(),
            shuffled_label_mem_ratio=None,
            bayes_penetration_frac=None,
            bayes_penetration_z=None,
            static_pred_var_share_train=0.0,
            static_pred_var_share_dev=0.0,
            id_mem_corr_train=None,
            id_mem_corr_dev=None,
            id_perm_sensitivity=None,
            probe_stagnation_detected=False,
            late_train_drop_frac=None,
            late_probe_ic_delta=None,
        )
        und_empty = UnderfittingReport(
            flagged=False,
            subtype="NONE",
            reasons=(),
            both_splits_high_excess=False,
            reducible_captured_frac_train=None,
            reducible_captured_frac_dev=None,
            grad_snr=None,
            r_eff_pr=None,
            erank_rv=None,
            r_max=None,
            rank_utilization=None,
            dead_feature_frac=None,
        )
        eff_empty = _compute_effective_learning(
            bundle, dv_m, dv_yt, dv_vm, disqualified_reason="INSUFFICIENT_DATA"
        )
        return FamilyGateReport(
            family_id=fid,
            checkpoint_id=bundle.checkpoint_id,
            cross_family_blending_forbidden=True,
            mode_a_seal_verified=True,
            split_day_bounds=bounds,
            regime_label="INSUFFICIENT_DATA",
            gate_pass=False,
            leakage_flagged=False,
            overfit_flagged=False,
            overfit_ratio_mse=1.0,
            overfit_ratio_crps=1.0,
            mse_generalization_gap=0.0,
            rank_ic_generalization_gap=0.0,
            rank_ic_retention=None,
            train_metrics=tr_m,
            cal_metrics=ca_m,
            dev_metrics=dv_m,
            memorization=mem_empty,
            underfitting=und_empty,
            effective_learning=eff_empty,
            summary_flags=("INSUFFICIENT_VALID_OBSERVATIONS",),
            remediation_actions=("Verify valid_mask and minimum session coverage before gating.",),
        )

    # Resolve vol-normalized per-split Bayes MSE floors (immune to GFC <-> Calm vol shifts!)
    fl_tr, fl_dv = _resolve_split_bayes_mse_floors(bundle, tr_m, dv_m)
    if fl_tr is not None:
        tr_m = dataclasses.replace(
            tr_m,
            excess_mse_vs_bayes=tr_m.mse - fl_tr,
            avoidable_excess_mse=max(tr_m.mse - min(tr_m.mse_null, fl_tr), 0.0),
        )
    if fl_dv is not None:
        dv_m = dataclasses.replace(
            dv_m,
            excess_mse_vs_bayes=dv_m.mse - fl_dv,
            avoidable_excess_mse=max(dv_m.mse - min(dv_m.mse_null, fl_dv), 0.0),
        )

    # 1. Scale-invariant generalization gaps & overfit ratios (exact at 1e-200..1e+200)
    if tr_m.rmse > 0.0:
        overfit_ratio_mse = min((dv_m.rmse / tr_m.rmse) ** 2, _MAX_FINITE_SQ)
    else:
        overfit_ratio_mse = dv_m.mse / max(tr_m.mse, 1e-18)
    overfit_ratio_crps = dv_m.crps / max(tr_m.crps, 1e-18)
    mse_gap = dv_m.mse - tr_m.mse
    ric_gap = tr_m.rank_ic_mean - dv_m.rank_ic_mean
    ric_ret = (dv_m.rank_ic_mean / tr_m.rank_ic_mean) if tr_m.rank_ic_mean > 0.01 else None

    # 2. Vol-normalized Leakage red-flag sentinel (`ml4t-data-leakage`)
    leakage_reasons: list[str] = []
    if fl_dv is not None and fl_dv > 0.0:
        eff_fl_dv = min(fl_dv, dv_m.mse_null)
        scale_tol_dv = 1e-12 * max(eff_fl_dv, 1e-300)
        dev_underflow_z = (eff_fl_dv - dv_m.mse) / max(dv_m.mse_se, scale_tol_dv)
        if dev_underflow_z > th.leakage_bayes_underflow_z and (eff_fl_dv - dv_m.mse) > scale_tol_dv:
            leakage_reasons.append(
                f"DEV_BELOW_BAYES_FLOOR(dev_mse={dv_m.mse:.6g}<bayes={eff_fl_dv:.6g},z={dev_underflow_z:.2f})"
            )
    if (
        dv_m.rank_ic_mean > th.leakage_suspicious_dev_rank_ic
        and dv_m.r2_zero > th.leakage_suspicious_dev_r2
        and (fl_dv is None or dv_m.mse < fl_dv)
    ):
        leakage_reasons.append(
            f"IMPLAUSIBLE_OOS_LEAKAGE_SIGNAL(dev_ic={dv_m.rank_ic_mean:.3f},dev_r2={dv_m.r2_zero:.3f})"
        )
    leakage_flagged = len(leakage_reasons) > 0

    # 3. Memorization sentinel
    mem_rep = _diagnose_memorization(
        bundle,
        tr_m,
        dv_m,
        tr_yp,
        tr_yt,
        tr_vm,
        dv_yp,
        dv_yt,
        dv_vm,
        th,
        bayes_floor_mse_train=fl_tr,
    )

    # 4. Overfitting sentinel (normalized against null-loss drift + low-SNR financial rules!)
    r2_gap = tr_m.r2_zero - dv_m.r2_zero
    overfit_reasons: list[str] = []
    if overfit_ratio_mse > th.max_overfit_ratio_mse and r2_gap > 0.02:
        overfit_reasons.append(
            f"MSE_OVERFIT_RATIO(ratio={overfit_ratio_mse:.3f}>{th.max_overfit_ratio_mse},r2_gap={r2_gap:.4f})"
        )
    if overfit_ratio_crps > th.max_overfit_ratio_crps and r2_gap > 0.02:
        overfit_reasons.append(
            f"CRPS_OVERFIT_RATIO(ratio={overfit_ratio_crps:.3f}>{th.max_overfit_ratio_crps})"
        )
    if ric_gap > th.max_rank_ic_gap and (ric_ret is None or ric_ret < th.min_rank_ic_retention):
        overfit_reasons.append(
            f"RANK_IC_COLLAPSE_OOS(tr={tr_m.rank_ic_mean:.4f},dv={dv_m.rank_ic_mean:.4f},ret={ric_ret})"
        )
    if tr_m.r2_zero > 0.02 and dv_m.r2_zero < -0.01:
        overfit_reasons.append(
            f"POSITIVE_TRAIN_NEGATIVE_DEV_R2(r2_tr={tr_m.r2_zero:.4f},r2_dv={dv_m.r2_zero:.4f})"
        )
    if tr_m.r2_zero > 0.05 and dv_m.r2_zero < 0.25 * tr_m.r2_zero:
        overfit_reasons.append(
            f"R2_RETENTION_COLLAPSE(r2_tr={tr_m.r2_zero:.4f},r2_dv={dv_m.r2_zero:.4f})"
        )
    # Low-SNR daily-equity financial overfitting rules (MEM-AUD-3)
    if tr_m.r2_zero > th.low_snr_train_r2_min and dv_m.r2_zero < th.low_snr_dev_r2_max:
        overfit_reasons.append(
            f"LOW_SNR_TRAIN_POS_DEV_NEG_R2(r2_tr={tr_m.r2_zero:.5f},r2_dv={dv_m.r2_zero:.5f})"
        )
    if (
        tr_m.rank_ic_mean > th.low_snr_rank_ic_train_min
        and ric_gap > th.low_snr_rank_ic_gap_min
        and (ric_ret is None or ric_ret < th.low_snr_rank_ic_min_retention)
        and dv_m.r2_zero <= 0.0
    ):
        overfit_reasons.append(
            f"LOW_SNR_RANK_IC_DECAY(tr={tr_m.rank_ic_mean:.4f},dv={dv_m.rank_ic_mean:.4f},ret={ric_ret},r2_dv={dv_m.r2_zero:.5f})"
        )
    overfit_flagged = len(overfit_reasons) > 0

    # 5. Underfitting sentinel
    und_rep = _diagnose_underfitting(
        bundle,
        tr_m,
        dv_m,
        th,
        bayes_floor_mse_train=fl_tr,
        bayes_floor_mse_dev=fl_dv,
    )

    # 6. Priority regime classification & remediation actions
    remediation: list[str] = []
    summary_flags: list[str] = []
    summary_flags.extend(leakage_reasons)
    summary_flags.extend(mem_rep.reasons)
    summary_flags.extend(overfit_reasons)
    summary_flags.extend(und_rep.reasons)

    disq_reason: str | None = None
    regime: RegimeLabel
    gate_pass: bool

    if leakage_flagged:
        regime = "SUSPECT_LEAKAGE"
        gate_pass = False
        disq_reason = "SUSPECT_LEAKAGE"
        remediation.append(
            "HALT PROMOTION: audit feature causality, scalers, and "
            "target alignment (0-ULP future test)."
        )
    elif mem_rep.flagged:
        regime = "MEMORIZATION"
        gate_pass = False
        disq_reason = "MEMORIZATION_DETECTED"
        remediation.append(
            "Increase weight decay / dropout / rank-preserving SSL; "
            "strip static asset-ID shortcuts; shorten SFT epochs."
        )
    elif overfit_flagged:
        regime = "OVERFITTING"
        gate_pass = False
        disq_reason = "OVERFITTING_DETECTED"
        remediation.append(
            "Strengthen causal regularization, early-stop on cal_stage2 "
            "CRPS/RankIC, apply recency/regime weighting."
        )
    elif und_rep.flagged:
        regime = und_rep.subtype  # type: ignore[assignment]
        gate_pass = False
        disq_reason = und_rep.subtype
        if und_rep.subtype == "UNDERFIT_REPRESENTATION_COLLAPSE":
            remediation.append(
                "Enable rank_preserving_ssl_regularizer + F3 maintenance "
                "hooks / RMSNorm residual stabilizer (#394)."
            )
        elif und_rep.subtype == "UNDERFIT_OPTIMIZATION_BOTTLENECK":
            remediation.append(
                "Improve gradient SNR: FP32 Muon/orthogonalized updates, "
                "larger effective batch, or PCGrad safeguard."
            )
        elif und_rep.subtype == "UNDERFIT_CAPACITY_LIMITED":
            remediation.append(
                "Representation rank is saturated; scale hidden width D / "
                "depth within Stage-2 Blackwell budget."
            )
        else:
            remediation.append(
                "Inspect feature SNR, target scaling (DDS vol-clock), and optimizer LR schedule."
            )
    else:
        regime = "HEALTHY_GENERALIZATION"
        gate_pass = True
        remediation.append(
            "PASS: genuine OOS generalization verified without "
            "memorization, overfitting, or underfitting."
        )

    eff_rep = _compute_effective_learning(
        bundle,
        dv_m,
        dv_yt,
        dv_vm,
        disqualified_reason=disq_reason,
        bayes_floor_mse_dev=fl_dv,
    )

    return FamilyGateReport(
        family_id=fid,
        checkpoint_id=bundle.checkpoint_id,
        cross_family_blending_forbidden=True,
        mode_a_seal_verified=True,
        split_day_bounds=bounds,
        regime_label=regime,
        gate_pass=gate_pass,
        leakage_flagged=leakage_flagged,
        overfit_flagged=overfit_flagged,
        overfit_ratio_mse=overfit_ratio_mse,
        overfit_ratio_crps=overfit_ratio_crps,
        mse_generalization_gap=mse_gap,
        rank_ic_generalization_gap=ric_gap,
        rank_ic_retention=ric_ret,
        train_metrics=tr_m,
        cal_metrics=ca_m,
        dev_metrics=dv_m,
        memorization=mem_rep,
        underfitting=und_rep,
        effective_learning=eff_rep,
        summary_flags=tuple(summary_flags),
        remediation_actions=tuple(remediation),
    )


def diagnose_all_families_independently(
    bundles: Mapping[str, FamilyDiagnosticBundle],
    thresholds: GateThresholds | None = None,
) -> dict[str, FamilyGateReport]:
    """Diagnose each provided family strictly independently (`#419`: zero cross-family mixing)."""
    if not bundles:
        raise ValueError("bundles mapping must be non-empty")
    reports: dict[str, FamilyGateReport] = {}
    for key, bundle in bundles.items():
        k_fid = validate_family_id(key)
        b_fid = validate_family_id(bundle.family_id)
        if k_fid != b_fid:
            raise ValueError(f"Key family_id={k_fid!r} != bundle.family_id={b_fid!r}")
        if k_fid in reports:
            raise ValueError(f"Duplicate family_id={k_fid!r}")
        reports[k_fid] = diagnose_family_checkpoint(bundle, thresholds=thresholds)
    return reports


def _to_json_safe(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_json_safe(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float {f!r} forbidden in strict RFC-8259 JSON")
        return f
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def write_diagnostic_report(
    reports: Mapping[str, FamilyGateReport],
    json_path: Path,
    md_path: Path | None = None,
) -> dict[str, str]:
    """Write strict RFC-8259 JSON (`allow_nan=False`) + optional Markdown summary & SHA-256s."""
    validated_reports: dict[str, FamilyGateReport] = {}
    for raw_k, rep in reports.items():
        k_fid = validate_family_id(raw_k)
        r_fid = validate_family_id(rep.family_id)
        if k_fid != r_fid:
            raise ValueError(
                f"FAMILY_KEY_MISMATCH: report dict key={k_fid!r} != report.family_id={r_fid!r}"
            )
        if k_fid in validated_reports:
            raise ValueError(f"Duplicate canonical family key {k_fid!r}")
        validated_reports[k_fid] = rep
    payload = {
        "schema": "mars_titan_v15_per_family_mem_overfit_underfit_gate_v1",
        "cross_family_blending_forbidden": True,
        "mode_a_epoch_day_ceiling_exclusive": PRE_2024_EPOCH_DAY,
        "families": {fid: _to_json_safe(rep) for fid, rep in sorted(validated_reports.items())},
    }
    json_text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    shas = {"json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest()}

    if md_path is not None:
        lines = [
            "# Per-Family Zero-Memorization / Zero-Overfit / Zero-Underfit Gate Report",
            "",
            "> Strictly per-family independent (`F1..F5` NEVER blended); "
            "Mode-A `< 2024-01-01Z` verified.",
            "",
            "| Family | Regime | Pass | Train/DEV MSE (Ratio) | DEV R2 | "
            "DEV RankIC (HAC t) | r_eff/r_max | Cert dMSE/N_eff | Flags |",
            "|---|---|---|---|---:|---:|---:|---:|---|",
        ]
        for fid, rep in sorted(validated_reports.items()):
            r_str = (
                f"{rep.underfitting.r_eff_pr:.2f}/{rep.underfitting.r_max:.0f}"
                if rep.underfitting.r_eff_pr is not None and rep.underfitting.r_max is not None
                else "N/A"
            )
            flags_str = "; ".join(rep.summary_flags) if rep.summary_flags else "CLEAN"
            lines.append(
                f"| `{fid}` | `{rep.regime_label}` | `{rep.gate_pass}` | "
                f"`{rep.train_metrics.mse:.5g}` / `{rep.dev_metrics.mse:.5g}` "
                f"(`{rep.overfit_ratio_mse:.2f}x`) | "
                f"`{rep.dev_metrics.r2_zero:+.4f}` | "
                f"`{rep.dev_metrics.rank_ic_mean:+.4f}` (`{rep.dev_metrics.rank_ic_hac_t:+.2f}`) | "
                f"`{r_str}` | `{rep.effective_learning.eff_per_n_eff_obs:.3e}` | {flags_str} |"
            )
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shas["md_sha256"] = hashlib.sha256(md_path.read_bytes()).hexdigest()
    return shas
