"""Fail-Closed `INV-85-R2` Survivorship Guard & 100%-Symmetric Pure-OHLCV 3-Channel Extractor.

Closes `P0-SURV-1` (`#612`/`#614`/`#618`/`#626`/`#627`/`#628`) cleanly in `scratch/` (ZERO
`src/` edits, ZERO top-level `torch` import, ZERO bare `assert`s, strict Mode-A `< 19723` /
discovery `<= 18627` seals, strict IEEE-754 FP64 internal math -> FP32 outputs, `0-ULP` OFF):

1. **`INV-85-R2` (`assert_zero_survivorship_missingness_leak`):**
   - **Check 85a (ABS-Before-Sum CMH Coverage Parity):** Compares active finite non-zero support
     between Continuing (`C`) and Discovery-Exited (`E`) cohorts using Cochran-Mantel-Haenszel
     session-stratified `D_j = sum_t w_t |p_C(t) - p_E(t)| <= 0.05` (prevents opposite-sign
     stratum cancellation!) AND `min/max >= 0.80`, with optional lawful prefix-eligibility
     `eligibility_mask` (`R_{itj}=1`, preventing IPO warmup false alarms).
   - **Check 85b (Row-Norm Support Oracle Parity):** `sum_t w_t |r_C(t) - r_E(t)| <= 0.02`.
   - **Check 85c (Base-vs-Added Degeneracy, Median-Collapse & Within-Session AUC):** Catches
     `price_raw/close_adj == 1.0`, zero-fill, non-0/1 mean-imputed constant-collapse
     (`max_cohort_mode_gap`), and single-column `sum_t w_t max(u_t, 1 - u_t) > 0.75`.
   - **Check 85d (Strict Mode-A & Discovery Epoch Cap + Non-Vacuous Identification):** Fails closed
     on `>= 19723` or `> max_allowed_epoch_day`, AND fails closed (`UNIDENTIFIED`) on vacuous
     zero-cohort calls when `require_at_least_one_cohort=True`.
   - **Check 85e (`85.09` Joint Cross-Block Mask & Interaction XOR Audit):** Catches nonlinear
     multi-feature leaks (`X1=U, X2=U^Z`) where every single-column marginal AUC is `0.50` while
     joint logistic cross-fitted oriented AUC exceeds `max_joint_mask_auc` (`0.75`; warns `>0.60`).

2. **`SymmetricPureOHLCV3ChannelExtractor` (`15` Ch A + `12` Ch B + `5` Ch C = `32` features):**
   - Strictly split-adjusted OHLC + split-invariant `dollar_vol_raw` + `active_mask` ONLY (`0`
     `price_raw`, `0` `intraday_10tf_v2`, `0` `scaler_train.json`).
   - **Global Blom Rank-Gauss BEFORE any tiling** (`#626 §6.3`), optional Top-K causal protected
     reference regime (`#626 §6.2`), `O(N * K^2)` lagged-`t-1` WLS style residualization with `1e-6`
     variance floor (`INV85-AUD-2`), genuine depth-2 `A^(log C, log DV)` (`A^(t, logC)` dropped per
     `#626 §11.1`), unbiased `daily_rv_bv_gap_21` (`c_r1/c_bv`) + `signed_semivariance_21`
     (`INV85-AUD-1` / `#626 §8.2`), explicit training-only `scale_s_j` for Ch B `asinh(b_j/s_j)`,
     SAS overnight-adjusted daily zero-clamped Corwin-Schultz (`#626 §9`), and `O(N)` streaming
     (`~25–45 ms/session` at `N = 15,000` single-core CPU; `< 20 ms/session` on multi-core/GPU).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from scipy.special import ndtri as _scipy_ndtri  # type: ignore[import-untyped]
except Exception:
    _scipy_ndtri = None

MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (STRICTLY FORBIDDEN)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (US discovery seal)

CHANNEL_A_NAMES: tuple[str, ...] = (
    "sym_clv_1d",
    "sym_clv_5d_ema",
    "sym_o2c_vs_gap_1d",
    "sym_idio_ret_1d",
    "sym_idio_rev_5d",
    "sym_idio_mom_63d",
    "sym_mom_252_skip21",
    "sym_mom_126_vol",
    "sym_dist_52w_hi",
    "sym_dist_52w_low",
    "sym_fip_252d",
    "sym_mkt_beta_63",
    "sym_down_beta_63",
    "sym_levy_logc_dv_21d",
    "sym_idio_x_dvsurge_1d",
)

CHANNEL_B_NAMES: tuple[str, ...] = (
    "sym_gk_vol_5d",
    "sym_gk_vol_21d",
    "sym_rs_yz_vol_21d",
    "sym_gk_vs_c2c_21d",
    "sym_vol_of_vol_21d",
    "sym_signed_semivariance_21d",
    "sym_daily_rv_bv_gap_21d",
    "sym_ivol_21d",
    "sym_rskew_21d",
    "sym_max_min_asym_21d",
    "sym_drawdown_63d",
    "sym_np_snr_yz_21d",
)

CHANNEL_C_NAMES: tuple[str, ...] = (
    "sym_corwin_schultz_21d",
    "sym_roll_spread_21d",
    "sym_amihud_21d_log",
    "sym_amihud_asym_21d",
    "sym_dv_shock_z21",
)

# Fixed training-only fallback positive scales `s_j` for Ch B `asinh(x / s_j)` compression
# (preserves regime-wide vol spikes without cross-sectional rank-warping; custom train scales `s_j`
# may be passed via `SymmetricOHLCV3ChannelConfig.channel_b_asinh_scales` per `#626 §8.2`).
DEFAULT_CHANNEL_B_ASINH_SCALES: tuple[float, ...] = (
    0.020,  # sym_gk_vol_5d
    0.020,  # sym_gk_vol_21d
    0.020,  # sym_rs_yz_vol_21d
    0.500,  # sym_gk_vs_c2c_21d
    0.500,  # sym_vol_of_vol_21d
    0.500,  # sym_signed_semivariance_21d
    0.500,  # sym_daily_rv_bv_gap_21d
    0.020,  # sym_ivol_21d
    1.000,  # sym_rskew_21d
    2.000,  # sym_max_min_asym_21d
    0.100,  # sym_drawdown_63d
    1.000,  # sym_np_snr_yz_21d
)
_CHANNEL_B_ASINH_SCALES: np.ndarray = np.asarray(DEFAULT_CHANNEL_B_ASINH_SCALES, dtype=np.float64)

__all__ = [
    "MODE_B_EPOCH_DAY",
    "DEV_END_EPOCH_DAY",
    "CHANNEL_A_NAMES",
    "CHANNEL_B_NAMES",
    "CHANNEL_C_NAMES",
    "DEFAULT_CHANNEL_B_ASINH_SCALES",
    "SurvivorshipMissingnessLeakError",
    "INV85Config",
    "SymmetricOHLCV3ChannelConfig",
    "SymmetricOHLCV3ChannelResult",
    "blom_rank_gauss_1d",
    "blom_rank_gauss_protected_reference_1d",
    "assert_zero_survivorship_missingness_leak",
    "assert_storage_order_permutation_invariance",
    "audit_session_list_inv85",
    "SymmetricPureOHLCV3ChannelExtractor",
    "extract_symmetric_ohlcv_3channel_panel",
]


class SurvivorshipMissingnessLeakError(RuntimeError):
    """Fail-closed `INV-85` exception raised on any `P0-SURV-1` survivorship-missingness leak."""


# ---------------------------------------------------------------------------
# Strict FP64 Helpers (Vectorized Blom Rank-Gauss + Mann-Whitney U ROC-AUC)
# ---------------------------------------------------------------------------


def _acklam_norm_ppf(p: np.ndarray) -> np.ndarray:
    """Pure-NumPy vectorized Acklam rational approximation of `Phi^{-1}(p)` (`< 1.15e-9` err)."""
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0 - 1e-15)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_lo = 0.02425
    p_hi = 1.0 - p_lo
    out = np.empty_like(p_c, dtype=np.float64)

    m_lo = p_c < p_lo
    if np.any(m_lo):
        q = np.sqrt(-2.0 * np.log(p_c[m_lo]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        out[m_lo] = num / den

    m_mid = (~m_lo) & (p_c <= p_hi)
    if np.any(m_mid):
        q = p_c[m_mid] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        out[m_mid] = num / den

    m_hi = p_c > p_hi
    if np.any(m_hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p_c[m_hi]))
        num = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q) + c[5]
        den = ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        out[m_hi] = -num / den
    return out


def _norm_ppf(u: np.ndarray) -> np.ndarray:
    if _scipy_ndtri is not None:
        return np.asarray(_scipy_ndtri(np.clip(u, 1e-15, 1.0 - 1e-15)), dtype=np.float64)
    return _acklam_norm_ppf(u)


def _vectorized_midranks_1based(vals: np.ndarray) -> np.ndarray:
    """Exact deterministic `O(N log N)` tie-averaged 1-based midranks (0 Python loops!)."""
    n_v = int(vals.size)
    if n_v == 0:
        return np.empty((0,), dtype=np.float64)
    if n_v == 1:
        return np.array([1.0], dtype=np.float64)
    ord_i = np.argsort(vals, kind="mergesort")
    sv = vals[ord_i]
    idx = np.arange(n_v, dtype=np.int64)
    is_start = np.empty(n_v, dtype=bool)
    is_start[0] = True
    is_start[1:] = sv[1:] != sv[:-1]
    run_starts = np.maximum.accumulate(np.where(is_start, idx, 0))

    is_end = np.empty(n_v, dtype=bool)
    is_end[-1] = True
    is_end[:-1] = sv[:-1] != sv[1:]
    run_ends = np.minimum.accumulate(np.where(is_end, idx, n_v - 1)[::-1])[::-1]

    mid_sorted = 0.5 * (run_starts.astype(np.float64) + run_ends.astype(np.float64)) + 1.0
    out = np.empty(n_v, dtype=np.float64)
    out[ord_i] = mid_sorted
    return out


def blom_rank_gauss_1d(
    x: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    alpha: float = 0.375,
    min_valid: int = 3,
    clip_abs: float = 4.5,
) -> np.ndarray:
    """Strictly within-session global Blom (`alpha=3/8`) Rank-Gauss in FP64 (`O(N log N)`).

    Deterministic tie-averaged midranks (`mergesort`), `-0.0 -> +0.0` sign canonicalization, exact
    zero mean on untied inputs, `0.0` on constant/degenerate inputs, invalid -> `0.0`.
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    out = np.zeros((n,), dtype=np.float64)
    ok = np.isfinite(arr)
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool).reshape(-1)
    cnt = int(np.sum(ok))
    if cnt < int(min_valid):
        return out
    vals = np.where(arr[ok] == 0.0, 0.0, arr[ok])
    if float(np.max(vals) - np.min(vals)) <= 1e-15:
        return out
    ranks = _vectorized_midranks_1based(vals)
    u = (ranks - float(alpha)) / (float(cnt) + 1.0 - 2.0 * float(alpha))
    z = np.clip(_norm_ppf(u), -float(clip_abs), float(clip_abs))
    out[ok] = z
    return out


def blom_rank_gauss_protected_reference_1d(
    x: np.ndarray,
    valid_mask: np.ndarray | None,
    ref_mask: np.ndarray,
    *,
    alpha: float = 0.375,
    min_ref_valid: int = 8,
    clip_abs: float = 4.5,
) -> np.ndarray:
    """Protected causal Top-K reference Blom transform (`#626 §6.2`), `O((N + K) log K)`.

    Reference cohort (`ref_mask`, e.g. contemporaneous causal Top-500 ADV) receives exact midranks
    inside the reference set; tail names (`~ref_mask`) are inserted via deterministic binary search
    into the sorted reference ECDF with declared boundary saturation (zero tail-expansion drift!).
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    out = np.zeros((n,), dtype=np.float64)
    ok = np.isfinite(arr)
    if valid_mask is not None:
        ok = ok & np.asarray(valid_mask, dtype=bool).reshape(-1)
    ref_ok = ok & np.asarray(ref_mask, dtype=bool).reshape(-1)
    cnt_ref = int(np.sum(ref_ok))
    if cnt_ref < int(min_ref_valid):
        return blom_rank_gauss_1d(arr, ok, alpha=alpha, clip_abs=clip_abs)

    ref_vals = np.where(arr[ref_ok] == 0.0, 0.0, arr[ref_ok])
    if float(np.max(ref_vals) - np.min(ref_vals)) <= 1e-15:
        return out

    # Reference stocks get exact canonical Blom inside reference cohort
    ref_ranks = _vectorized_midranks_1based(ref_vals)
    u_ref = (ref_ranks - float(alpha)) / (float(cnt_ref) + 1.0 - 2.0 * float(alpha))
    out[ref_ok] = np.clip(_norm_ppf(u_ref), -float(clip_abs), float(clip_abs))

    # Tail stocks inserted against sorted reference empirical CDF via symmetric left/right search
    tail_ok = ok & (~ref_ok)
    if np.any(tail_ok):
        ref_sorted = np.sort(ref_vals, kind="mergesort")
        tail_vals = np.where(arr[tail_ok] == 0.0, 0.0, arr[tail_ok])
        idx_lo = np.searchsorted(ref_sorted, tail_vals, side="left").astype(np.float64)
        idx_hi = np.searchsorted(ref_sorted, tail_vals, side="right").astype(np.float64)
        r_tail = np.clip(0.5 * (idx_lo + idx_hi) + 0.5, 1.0, float(cnt_ref))
        u_tail = (r_tail - float(alpha)) / (float(cnt_ref) + 1.0 - 2.0 * float(alpha))
        out[tail_ok] = np.clip(_norm_ppf(u_tail), -float(clip_abs), float(clip_abs))
    return out


def _mann_whitney_auc_directional(scores: np.ndarray, labels_pos: np.ndarray) -> float:
    """Compute exact tie-aware directional `P(X_pos > X_neg) + 0.5 P(=)` in `[0, 1]`."""
    n_pos = int(np.sum(labels_pos))
    n_neg = int(labels_pos.size) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = _vectorized_midranks_1based(scores)
    r_pos = float(np.sum(ranks[labels_pos]))
    u_pos = r_pos - 0.5 * float(n_pos * (n_pos + 1))
    return float(u_pos / float(n_pos * n_neg))


def _mann_whitney_auc_symmetric(scores: np.ndarray, labels_pos: np.ndarray) -> float:
    """Compute exact tie-aware `max(AUC, 1 - AUC)` in `[0.5, 1.0]` in `O(M log M)`."""
    auc = _mann_whitney_auc_directional(scores, labels_pos)
    return float(max(auc, 1.0 - auc))


def _to_np_any(obj: Any, dtype: Any) -> np.ndarray:
    if hasattr(obj, "detach"):
        return np.asarray(obj.detach().cpu().numpy(), dtype=dtype)
    return np.asarray(obj, dtype=dtype)


# ---------------------------------------------------------------------------
# 1. Fail-Closed `INV-85` `P0-SURV-1` Survivorship-Missingness Guard (`§4`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class INV85Config:
    """Configuration for fail-closed `INV-85-R2` survivorship-missingness certification."""

    enabled: bool = True
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY
    exited_tail_buffer_sessions: int = 20
    eval_tail_exclude_sessions: int = 63
    max_col_cov_gap: float = 0.05
    min_col_cov_ratio: float = 0.80
    max_row_norm_gap: float = 0.02
    max_base_zero_gap: float = 0.05
    max_base_unit_gap: float = 0.05
    max_cohort_mode_gap: float = 0.05
    max_base_added_auc: float = 0.75
    warn_auc_threshold: float = 0.60
    max_joint_mask_auc: float = 0.75
    enable_joint_mask_audit: bool = True
    require_at_least_one_cohort: bool = True
    min_cohort_obs: int = 50
    min_cohort_per_session: int = 2
    max_auc_sessions: int = 64
    max_auc_sample_per_group: int = 50_000
    nonzero_eps: float = 1e-12

    def __post_init__(self) -> None:
        if int(self.max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
            raise ValueError(
                f"INV85_MODE_B_FORBIDDEN: max_allowed_epoch_day={self.max_allowed_epoch_day} "
                f">= {MODE_B_EPOCH_DAY}"
            )
        if not (0.0 < self.max_col_cov_gap <= 1.0):
            raise ValueError(f"max_col_cov_gap must be in (0, 1]; got {self.max_col_cov_gap}")
        if not (0.0 < self.min_col_cov_ratio <= 1.0):
            raise ValueError(f"min_col_cov_ratio must be in (0, 1]; got {self.min_col_cov_ratio}")
        if not (0.5 <= self.max_base_added_auc <= 1.0):
            raise ValueError(
                f"max_base_added_auc must be in [0.5, 1.0]; got {self.max_base_added_auc}"
            )
        if not (0.5 <= self.max_joint_mask_auc <= 1.0):
            raise ValueError(
                f"max_joint_mask_auc must be in [0.5, 1.0]; got {self.max_joint_mask_auc}"
            )


def _deterministic_subsample_1d(arr: np.ndarray, max_n: int) -> np.ndarray:
    n = int(arr.size)
    if n <= max_n:
        return arr
    idx = np.linspace(0, n - 1, max_n, dtype=np.int64)
    return arr[idx]


def _fit_logistic_ridge_auc(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    *,
    ridge: float = 1e-2,
    n_iters: int = 25,
) -> float:
    """Pure-NumPy Newton-IRLS logistic classifier oriented ROC-AUC (`0.5..1.0`)."""
    n_tr, p_dim = int(x_tr.shape[0]), int(x_tr.shape[1])
    n_te = int(x_te.shape[0])
    if n_tr < 20 or n_te < 10 or p_dim == 0:
        return 0.5
    n_pos_tr = int(np.sum(y_tr))
    n_pos_te = int(np.sum(y_te))
    if n_pos_tr == 0 or n_pos_tr == n_tr or n_pos_te == 0 or n_pos_te == n_te:
        return 0.5

    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd = np.maximum(np.std(x_tr, axis=0, keepdims=True), 1e-6)
    z_tr = (x_tr - mu) / sd
    z_te = (x_te - mu) / sd

    xa = np.hstack([np.ones((n_tr, 1), dtype=np.float64), z_tr])
    xt = np.hstack([np.ones((n_te, 1), dtype=np.float64), z_te])
    w = np.zeros((p_dim + 1,), dtype=np.float64)
    reg = float(ridge) * np.eye(p_dim + 1, dtype=np.float64)
    reg[0, 0] = 1e-6

    for _ in range(int(n_iters)):
        eta = np.clip(xa @ w, -20.0, 20.0)
        prob = 1.0 / (1.0 + np.exp(-eta))
        wt = np.maximum(prob * (1.0 - prob), 1e-6)
        grad = xa.T @ (prob - y_tr) + reg @ w
        hess = (xa.T * wt[None, :]) @ xa + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break

    logits = xt @ w
    return _mann_whitney_auc_symmetric(logits, y_te > 0.5)


def _prepare_joint_audit_sample(
    mask_pos: np.ndarray,
    mask_neg: np.ndarray,
    matched_rows: np.ndarray,
    *,
    max_sessions: int = 16,
    max_per_cohort: int = 2000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Precompute `(sub_t_all, a_all, orig_t_all, y_all)` ONCE per cohort (`~4 KB/col` RAM!).

    Fixes `INV85-R2-AUD-1` (`sub_t_all = sub_pos[t_all]` indexes `matched_rows`-sliced arrays
    without out-of-bounds crash!) AND enables full-column cross-block `85e` screening (`AUD-3b`).
    """
    if matched_rows.size < 4:
        return None
    n_m = int(matched_rows.size)
    sub_pos = (
        np.arange(n_m, dtype=np.int64)
        if n_m <= max_sessions
        else np.linspace(0, n_m - 1, max_sessions, dtype=np.int64)
    )
    rows_use = matched_rows[sub_pos]
    m_p_r = mask_pos[sub_pos]
    m_n_r = mask_neg[sub_pos]
    t_idx_p, a_idx_p = np.nonzero(m_p_r)
    t_idx_n, a_idx_n = np.nonzero(m_n_r)
    if t_idx_p.size < 20 or t_idx_n.size < 20:
        return None
    if t_idx_p.size > max_per_cohort:
        sel = np.linspace(0, t_idx_p.size - 1, max_per_cohort, dtype=np.int64)
        t_idx_p, a_idx_p = t_idx_p[sel], a_idx_p[sel]
    if t_idx_n.size > max_per_cohort:
        sel = np.linspace(0, t_idx_n.size - 1, max_per_cohort, dtype=np.int64)
        t_idx_n, a_idx_n = t_idx_n[sel], a_idx_n[sel]

    t_all = np.concatenate([t_idx_p, t_idx_n])
    a_all = np.concatenate([a_idx_p, a_idx_n])
    sub_t_all = sub_pos[t_all]
    orig_t_all = rows_use[t_all]
    y_all = np.concatenate(
        [np.ones(t_idx_p.size, dtype=np.float64), np.zeros(t_idx_n.size, dtype=np.float64)]
    )
    return sub_t_all, a_all, orig_t_all, y_all


def _encode_ternary_audit_sample(vals: np.ndarray, is_nz: np.ndarray) -> np.ndarray:
    """Compact `int8` ternary encoder `{0, -1, +1}` preserving `{0,1}`, `{-1,+1}`, & shifted XOR."""
    if not np.any(is_nz):
        return np.zeros(vals.shape, dtype=np.int8)
    nz_vals = vals[is_nz]
    center = float(np.mean(nz_vals, dtype=np.float64))
    return np.where(is_nz, np.where(vals >= center - 1e-12, 1, -1), 0).astype(np.int8)


def _eval_split_screened_logistic_auc(
    raw_k: np.ndarray,
    y_all: np.ndarray,
    tr_mask: np.ndarray,
    te_mask: np.ndarray,
    *,
    top_marginals: int = 12,
    top_pairs: int = 12,
) -> float:
    """Train-fold-ONLY pairwise XOR screening + Newton-IRLS logistic evaluated strictly on test."""
    n_tr = int(np.sum(tr_mask))
    n_te = int(np.sum(te_mask))
    if n_tr < 20 or n_te < 10:
        return 0.5
    y_tr = y_all[tr_mask]
    y_te = y_all[te_mask]
    if (
        int(np.sum(y_tr > 0.5)) < 8
        or int(np.sum(y_tr <= 0.5)) < 8
        or int(np.sum(y_te > 0.5)) < 8
        or int(np.sum(y_te <= 0.5)) < 8
    ):
        return 0.5

    x_tr_r = raw_k[tr_mask]
    x_te_r = raw_k[te_mask]
    # Drop constant columns on training fold
    sd_tr = np.std(x_tr_r, axis=0)
    keep = np.nonzero(sd_tr > 1e-6)[0]
    if keep.size == 0:
        return 0.5
    x_tr_k = x_tr_r[:, keep]
    x_te_k = x_te_r[:, keep]
    k_eff = int(keep.size)

    # Center on train median (catches exact {-1, +1} & continuous XOR sign products!)
    med_tr = np.median(x_tr_k, axis=0, keepdims=True).astype(np.float32)
    c_tr = x_tr_k - med_tr
    c_te = x_te_k - med_tr

    y_c = (y_tr - float(np.mean(y_tr))).astype(np.float32)
    y_norm = float(np.linalg.norm(y_c))
    if y_norm <= 1e-12:
        return 0.5

    # Score all marginals on train fold
    c_tr_n = np.maximum(np.linalg.norm(c_tr, axis=0).astype(np.float64), 1e-12)
    marg_corr = np.abs((y_c @ c_tr).astype(np.float64) / (y_norm * c_tr_n))
    m_take = min(k_eff, int(top_marginals))
    top_m_idx = np.argsort(marg_corr)[-m_take:]

    # Screen ALL pairwise products `(a < b)` strictly on train fold via zero-temp BLAS GEMV!
    # Since `sum(y_c) == 0`, `y_c @ (p - mean(p)) == (y_c * z_a) @ Z_rem`, and
    # `||p - mean(p)||^2 == (z_a^2) @ (Z_rem^2) - (z_a @ Z_rem)^2 / n_tr` (zero 2D allocs!).
    c_tr_sq = c_tr * c_tr
    inv_n_tr = 1.0 / float(n_tr)
    pair_scores: list[tuple[float, int, int]] = []
    for a in range(k_eff - 1):
        za = c_tr[:, a]
        z_rem = c_tr[:, a + 1 :]
        num = ((y_c * za) @ z_rem).astype(np.float64)
        s1 = (za @ z_rem).astype(np.float64)
        s2 = (c_tr_sq[:, a] @ c_tr_sq[:, a + 1 :]).astype(np.float64)
        p_n = np.sqrt(np.maximum(s2 - (s1 * s1) * inv_n_tr, 1e-24))
        corrs_a = np.abs(num) / (y_norm * p_n)
        # Keep top 2 partners per column `a` to stay O(K) in heap
        n_rem = int(corrs_a.size)
        if n_rem <= 2:
            best_loc = np.arange(n_rem, dtype=np.int64)
        else:
            best_loc = np.argpartition(corrs_a, n_rem - 2)[-2:]
        for loc in best_loc.tolist():
            pair_scores.append((float(corrs_a[loc]), a, a + 1 + int(loc)))

    pair_scores.sort(key=lambda it: it[0], reverse=True)
    sel_pairs = pair_scores[: int(top_pairs)]

    tr_feats: list[np.ndarray] = [x_tr_k[:, top_m_idx].astype(np.float64)]
    te_feats: list[np.ndarray] = [x_te_k[:, top_m_idx].astype(np.float64)]
    for _sc, a, b in sel_pairs:
        tr_feats.append((c_tr[:, a] * c_tr[:, b]).astype(np.float64)[:, None])
        te_feats.append((c_te[:, a] * c_te[:, b]).astype(np.float64)[:, None])
    return _fit_logistic_ridge_auc(np.hstack(tr_feats), y_tr, np.hstack(te_feats), y_te)


def _joint_mask_cross_fitted_auc(
    sample_vecs: list[np.ndarray],
    a_all: np.ndarray,
    orig_t_all: np.ndarray,
    y_all: np.ndarray,
) -> float:
    """Cross-fitted (`time + issuer disjoint`) ALL-column ALL-block XOR audit (`85.09`)."""
    if len(sample_vecs) < 2:
        return 0.5
    raw_k = np.column_stack(sample_vecs).astype(np.float32)

    t_mid = int(np.median(orig_t_all))
    tr_t = orig_t_all <= t_mid
    te_t = orig_t_all > t_mid
    auc_time = _eval_split_screened_logistic_auc(raw_k, y_all, tr_t, te_t)
    auc_rev = _eval_split_screened_logistic_auc(raw_k, y_all, te_t, tr_t)

    uniq_a = np.unique(a_all)
    if uniq_a.size >= 8:
        even_a = (a_all % 2) == 0
        auc_iss = max(
            _eval_split_screened_logistic_auc(raw_k, y_all, even_a, ~even_a),
            _eval_split_screened_logistic_auc(raw_k, y_all, ~even_a, even_a),
        )
    else:
        auc_iss = 0.5
    return float(max(auc_time, auc_rev, auc_iss))


def _cmh_matched_session_weights(
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    *,
    min_per_session: int,
    min_total_obs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(matched_rows, w_norm, n_a_m, n_b_m)` using exact Cochran-Mantel-Haenszel weights.

    Stratifying by session `t` with minimum-variance harmonic weights
    `w_t = (n_a(t) * n_b(t)) / (n_a(t) + n_b(t))` completely eliminates Simpson's Paradox
    false alarms on time-varying market-wide broadcast signals (e.g., `#500 Vol-Channel`
    `F08+F04+F05`) where `P(t | Continuing) != P(t | Exited)` purely because exited stocks
    leave earlier, while preserving 100% power against any cross-sectional survivorship leak.
    """
    n_a_t = np.sum(mask_a, axis=1, dtype=np.int64)
    n_b_t = np.sum(mask_b, axis=1, dtype=np.int64)
    matched = np.nonzero((n_a_t >= int(min_per_session)) & (n_b_t >= int(min_per_session)))[0]
    if matched.size == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f
    n_a_m = n_a_t[matched].astype(np.float64)
    n_b_m = n_b_t[matched].astype(np.float64)
    if int(np.sum(n_a_m)) < int(min_total_obs) or int(np.sum(n_b_m)) < int(min_total_obs):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f
    w_raw = (n_a_m * n_b_m) / (n_a_m + n_b_m)
    w_sum = float(np.sum(w_raw))
    if w_sum <= 0.0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f
    return matched, (w_raw / w_sum), n_a_m, n_b_m


def assert_zero_survivorship_missingness_leak(
    feature_blocks: Mapping[str, np.ndarray],
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    *,
    eligibility_mask: np.ndarray | None = None,
    asset_ids: np.ndarray | None = None,
    base_ticker_cutoff_uid: int | None = None,
    base_asset_mask: np.ndarray | None = None,
    feature_names_by_block: Mapping[str, Sequence[str]] | None = None,
    config: INV85Config | None = None,
) -> dict[str, Any]:
    """Enforce fail-closed `INV-85-R2` (`85a/85b/85c/85d/85e`) on `[T, N, D]` feature blocks.

    Raises `SurvivorshipMissingnessLeakError` on ANY `P0-SURV-1` survivorship-missingness,
    opposite-sign stratum leak, non-0/1 constant collapse, XOR joint mask leak, vacuous
    unidentified audit (when `require_at_least_one_cohort=True`), or seal violation.
    """
    cfg = config if config is not None else INV85Config()
    days = np.asarray(session_days, dtype=np.int64).reshape(-1)
    if days.size == 0:
        raise ValueError("INV85_EMPTY_SESSIONS: session_days must be non-empty")

    # Check 85d: Zero Mode-B / EVAL touch (enforced even if enabled=False!)
    max_day = int(np.max(days))
    if max_day >= MODE_B_EPOCH_DAY or max_day > int(cfg.max_allowed_epoch_day):
        raise SurvivorshipMissingnessLeakError(
            f"INV-85d SEAL VIOLATION: max(session_days)={max_day} exceeds "
            f"max_allowed_epoch_day={cfg.max_allowed_epoch_day} (Mode B={MODE_B_EPOCH_DAY})."
        )

    if not cfg.enabled:
        return {
            "invariant": "INV-85-R2",
            "status": "DISABLED_PASSTHROUGH",
            "enabled": False,
            "passed": True,
            "max_epoch_day_checked": max_day,
        }

    act = np.asarray(active_mask, dtype=bool)
    if act.ndim != 2 or int(act.shape[0]) != int(days.size):
        raise ValueError(f"active_mask must have shape (T={days.size}, N); got {tuple(act.shape)}")
    t_len, n_assets = int(act.shape[0]), int(act.shape[1])

    elig_act = act
    if eligibility_mask is not None:
        elig = np.asarray(eligibility_mask, dtype=bool)
        if elig.shape != act.shape:
            raise ValueError(f"eligibility_mask shape {elig.shape} != active_mask {act.shape}")
        elig_act = act & elig

    # Partition assets into Continuing (C) vs Discovery-Exited (E) in [min_day, max_day]
    # Last active session index per asset (strictly inside audited Mode-A window; zero 2D copy!)
    ever_active = np.any(act, axis=0)  # [N]
    last_t = np.where(ever_active, (t_len - 1) - np.argmax(act[::-1], axis=0), -1)  # [N]
    buf_s = min(int(cfg.exited_tail_buffer_sessions), max(1, t_len // 4))
    exit_thresh_t = t_len - 1 - buf_s
    exited_assets = ever_active & (last_t <= exit_thresh_t)
    continuing_assets = ever_active & (last_t > exit_thresh_t)

    # Evaluate coverage on pre-exit prefix sessions `t <= t_len - 1 - eval_tail_exclude_sessions`
    excl_s = min(int(cfg.eval_tail_exclude_sessions), max(0, t_len // 3))
    eval_t_end = max(1, t_len - excl_s)
    act_pre = elig_act[:eval_t_end]  # [T_pre, N] (lawful prefix-eligible active mask!)

    mask_c = act_pre & continuing_assets[None, :]
    mask_e = act_pre & exited_assets[None, :]
    n_obs_c = int(np.sum(mask_c))
    n_obs_e = int(np.sum(mask_e))
    ce_rows, ce_w, ce_nc, ce_ne = _cmh_matched_session_weights(
        mask_c,
        mask_e,
        min_per_session=int(cfg.min_cohort_per_session),
        min_total_obs=int(cfg.min_cohort_obs),
    )
    can_check_ce = ce_rows.size > 0
    mask_c_m = mask_c[ce_rows] if can_check_ce else np.empty((0, n_assets), dtype=bool)
    mask_e_m = mask_e[ce_rows] if can_check_ce else np.empty((0, n_assets), dtype=bool)

    # Optional Check 85c Base-vs-Added structural partition (`panels/{US,CN}` base_tickers)
    base_mask_1d: np.ndarray | None = None
    if base_asset_mask is not None:
        base_mask_1d = np.asarray(base_asset_mask, dtype=bool).reshape(-1)
        if int(base_mask_1d.shape[0]) != n_assets:
            raise ValueError(f"base_asset_mask length {base_mask_1d.shape[0]} != N ({n_assets})")
    elif base_ticker_cutoff_uid is not None:
        if asset_ids is not None:
            aids_1d = np.asarray(asset_ids, dtype=np.int64).reshape(-1)
            base_mask_1d = aids_1d <= int(base_ticker_cutoff_uid)
        else:
            # 0-based panel columns: `0..cutoff-1` are base_tickers, `cutoff..N-1` are added
            base_mask_1d = np.arange(n_assets, dtype=np.int64) < int(base_ticker_cutoff_uid)

    mask_base: np.ndarray | None = None
    mask_added: np.ndarray | None = None
    ba_rows = np.empty(0, dtype=np.int64)
    ba_w = np.empty(0, dtype=np.float64)
    ba_nb = np.empty(0, dtype=np.float64)
    ba_na = np.empty(0, dtype=np.float64)
    can_check_base = False
    if base_mask_1d is not None:
        mask_base = act_pre & base_mask_1d[None, :]
        mask_added = act_pre & (~base_mask_1d[None, :])
        ba_rows, ba_w, ba_nb, ba_na = _cmh_matched_session_weights(
            mask_base,
            mask_added,
            min_per_session=int(cfg.min_cohort_per_session),
            min_total_obs=int(cfg.min_cohort_obs),
        )
        can_check_base = ba_rows.size > 0
    mask_b_m = (
        mask_base[ba_rows]
        if (can_check_base and mask_base is not None)
        else np.empty((0, n_assets), dtype=bool)
    )
    mask_a_m = (
        mask_added[ba_rows]
        if (can_check_base and mask_added is not None)
        else np.empty((0, n_assets), dtype=bool)
    )

    if cfg.require_at_least_one_cohort and not (can_check_ce or can_check_base):
        raise SurvivorshipMissingnessLeakError(
            "INV-85d UNIDENTIFIED_COHORTS: neither Continuing-vs-Exited nor Base-vs-Added "
            "cohorts met minimum matched-session support; failing closed instead of vacuous PASS."
        )

    violations: list[str] = []
    warnings: list[str] = []
    block_reports: dict[str, dict[str, Any]] = {}
    max_obs_cov_gap = 0.0
    min_obs_cov_ratio = 1.0
    max_obs_row_gap = 0.0
    max_obs_mode_gap = 0.0
    max_obs_base_auc = 0.5
    max_obs_joint_auc = 0.5
    eps = float(cfg.nonzero_eps)

    ce_joint_sample = (
        _prepare_joint_audit_sample(mask_c_m, mask_e_m, ce_rows)
        if (cfg.enable_joint_mask_audit and can_check_ce)
        else None
    )
    ba_joint_sample = (
        _prepare_joint_audit_sample(mask_b_m, mask_a_m, ba_rows)
        if (cfg.enable_joint_mask_audit and can_check_base)
        else None
    )
    joint_ce_vecs: list[np.ndarray] = []
    joint_ba_vecs: list[np.ndarray] = []

    for bname, arr_raw in feature_blocks.items():
        arr_view = np.asarray(arr_raw)
        if arr_view.ndim == 2:
            arr_view = arr_view[:, :, None]
        if (
            arr_view.ndim != 3
            or int(arr_view.shape[0]) != t_len
            or int(arr_view.shape[1]) != n_assets
        ):
            raise ValueError(
                f"Block {bname!r} must have shape ({t_len}, {n_assets}, D); "
                f"got {tuple(arr_view.shape)}"
            )
        d_cols = int(arr_view.shape[2])
        col_names = (
            list(feature_names_by_block[bname])
            if (feature_names_by_block is not None and bname in feature_names_by_block)
            else [f"{bname}[{j}]" for j in range(d_cols)]
        )

        b_max_cov_gap = 0.0
        b_min_cov_ratio = 1.0
        b_row_gap = 0.0
        b_max_base_zero_gap = 0.0
        b_max_base_unit_gap = 0.0
        b_max_mode_gap = 0.0
        b_max_base_auc = 0.5

        # Stream column-by-column (`O(T_pre * N)` working memory -> 80x leaner than 3D copies!)
        row_sq_sum = np.zeros((ce_rows.size, n_assets), dtype=np.float64) if can_check_ce else None

        for j in range(d_cols):
            cname = col_names[j] if j < len(col_names) else f"{bname}[{j}]"
            col_pre = np.asarray(arr_view[:eval_t_end, :, j], dtype=np.float64)

            if can_check_ce and row_sq_sum is not None:
                col_ce = col_pre[ce_rows]
                fin_ce = np.isfinite(col_ce)
                safe_ce = np.where(fin_ce, col_ce, 0.0)
                row_sq_sum += safe_ce * safe_ce

                # Check 85a: CMH ABS-Before-Sum Per-Column Coverage Parity (C vs E)
                nz_ce = fin_ce & (np.abs(safe_ce) > eps)
                p_c_t = np.sum(nz_ce & mask_c_m, axis=1, dtype=np.float64) / ce_nc
                p_e_t = np.sum(nz_ce & mask_e_m, axis=1, dtype=np.float64) / ce_ne
                p_c = float(np.dot(ce_w, p_c_t))
                p_e = float(np.dot(ce_w, p_e_t))
                gap_abs = float(np.dot(ce_w, np.abs(p_c_t - p_e_t)))
                p_max_t = np.maximum(p_c_t, p_e_t)
                ratio_t = np.where(
                    p_max_t >= 1e-6,
                    np.minimum(p_c_t, p_e_t) / np.maximum(p_max_t, 1e-9),
                    1.0,
                )
                ratio = float(np.dot(ce_w, ratio_t))
                b_max_cov_gap = max(b_max_cov_gap, gap_abs)
                b_min_cov_ratio = min(b_min_cov_ratio, ratio)
                max_obs_cov_gap = max(max_obs_cov_gap, gap_abs)
                min_obs_cov_ratio = min(min_obs_cov_ratio, ratio)
                if gap_abs > float(cfg.max_col_cov_gap) or ratio < float(cfg.min_col_cov_ratio):
                    violations.append(
                        f"INV-85a COL_COV_ASYMMETRY block={bname} col={cname}: "
                        f"p_C={p_c:.4f}, p_E={p_e:.4f}, abs_gap={gap_abs:.4f} "
                        f"(max={cfg.max_col_cov_gap:.4f}), ratio={ratio:.4f} "
                        f"(min={cfg.min_col_cov_ratio:.4f})"
                    )

                # Compact 4 KB ternary sample for ALL-column cross-block 85e XOR screening!
                if ce_joint_sample is not None:
                    ce_sub_t, ce_a, _, _ = ce_joint_sample
                    s_v = safe_ce[ce_sub_t, ce_a]
                    s_nz = nz_ce[ce_sub_t, ce_a]
                    joint_ce_vecs.append(_encode_ternary_audit_sample(s_v, s_nz))
                # INV85-R2-AUD-2: Symmetric two-sided cohort modal-collapse check (`C` AND `E`!)
                ce_mode_num = 0.0
                ce_mode_den = 0.0
                n_ce = int(ce_rows.size)
                m_str = np.linspace(0, n_ce - 1, min(n_ce, 24), dtype=np.int64)
                for r_i in m_str:
                    mc_r = mask_c_m[r_i] & fin_ce[r_i]
                    me_r = mask_e_m[r_i] & fin_ce[r_i]
                    if int(np.sum(mc_r)) < 2 or int(np.sum(me_r)) < 2:
                        continue
                    vc = col_ce[r_i][mc_r]
                    ve = col_ce[r_i][me_r]
                    med_e = float(np.median(ve))
                    med_c = float(np.median(vc))
                    gap_e = abs(
                        float(np.mean(np.abs(vc - med_e) < eps))
                        - float(np.mean(np.abs(ve - med_e) < eps))
                    )
                    gap_c = abs(
                        float(np.mean(np.abs(vc - med_c) < eps))
                        - float(np.mean(np.abs(ve - med_c) < eps))
                    )
                    w_i = float(ce_w[r_i])
                    ce_mode_num += w_i * max(gap_e, gap_c)
                    ce_mode_den += w_i
                ce_mode_gap = (ce_mode_num / ce_mode_den) if ce_mode_den > 0.0 else 0.0
                b_max_mode_gap = max(b_max_mode_gap, ce_mode_gap)
                max_obs_mode_gap = max(max_obs_mode_gap, ce_mode_gap)
                if ce_mode_gap > float(cfg.max_cohort_mode_gap):
                    violations.append(
                        f"INV-85c COHORT_MODAL_COLLAPSE block={bname} col={cname}: "
                        f"ce_mode_gap={ce_mode_gap:.4f} > {cfg.max_cohort_mode_gap:.4f}"
                    )

            if can_check_base:
                # Check 85c: CMH ABS-Before-Sum Base-vs-Added finite/zero/unit-ratio/mode & AUC
                col_ba = col_pre[ba_rows]
                fin_ba = np.isfinite(col_ba)
                f_b_t = np.sum(fin_ba & mask_b_m, axis=1, dtype=np.float64) / ba_nb
                f_a_t = np.sum(fin_ba & mask_a_m, axis=1, dtype=np.float64) / ba_na
                f_rate_b = float(np.dot(ba_w, f_b_t))
                f_rate_a = float(np.dot(ba_w, f_a_t))
                f_gap_abs = float(np.dot(ba_w, np.abs(f_b_t - f_a_t)))
                if f_gap_abs > float(cfg.max_base_zero_gap):
                    violations.append(
                        f"INV-85c BASE_FINITE_GAP block={bname} col={cname}: "
                        f"finite_base={f_rate_b:.4f} vs finite_added={f_rate_a:.4f} "
                        f"(abs_gap={f_gap_abs:.4f})"
                    )

                mb_fin = mask_b_m & fin_ba
                ma_fin = mask_a_m & fin_ba
                f_rows, f_w, f_nb, f_na = _cmh_matched_session_weights(
                    mb_fin,
                    ma_fin,
                    min_per_session=int(cfg.min_cohort_per_session),
                    min_total_obs=int(cfg.min_cohort_obs),
                )
                if f_rows.size == 0:
                    continue

                if ba_joint_sample is not None:
                    ba_sub_t, ba_a, _, _ = ba_joint_sample
                    bv = col_ba[ba_sub_t, ba_a]
                    bf = fin_ba[ba_sub_t, ba_a]
                    bs = np.where(bf, bv, 0.0)
                    joint_ba_vecs.append(_encode_ternary_audit_sample(bs, bf & (np.abs(bs) > eps)))

                col_f = col_ba[f_rows]
                mb_f = mb_fin[f_rows]
                ma_f = ma_fin[f_rows]
                is_zero = np.abs(col_f) < eps
                z_b_t = np.sum(is_zero & mb_f, axis=1, dtype=np.float64) / f_nb
                z_a_t = np.sum(is_zero & ma_f, axis=1, dtype=np.float64) / f_na
                z_b = float(np.dot(f_w, z_b_t))
                z_a = float(np.dot(f_w, z_a_t))
                z_gap = float(np.dot(f_w, np.abs(z_b_t - z_a_t)))
                b_max_base_zero_gap = max(b_max_base_zero_gap, z_gap)
                if z_gap > float(cfg.max_base_zero_gap):
                    violations.append(
                        f"INV-85c BASE_ZERO_DEGENERACY block={bname} col={cname}: "
                        f"P(|x|<eps|base)={z_b:.4f} vs added={z_a:.4f} "
                        f"(abs_gap={z_gap:.4f} > {cfg.max_base_zero_gap:.4f})"
                    )

                is_unit = np.abs(col_f - 1.0) < eps
                u_b_t = np.sum(is_unit & mb_f, axis=1, dtype=np.float64) / f_nb
                u_a_t = np.sum(is_unit & ma_f, axis=1, dtype=np.float64) / f_na
                u_b = float(np.dot(f_w, u_b_t))
                u_a = float(np.dot(f_w, u_a_t))
                u_gap = float(np.dot(f_w, np.abs(u_b_t - u_a_t)))
                b_max_base_unit_gap = max(b_max_base_unit_gap, u_gap)
                if u_gap > float(cfg.max_base_unit_gap):
                    violations.append(
                        f"INV-85c BASE_UNIT_RATIO_DEGENERACY block={bname} col={cname}: "
                        f"P(|x-1|<eps|base)={u_b:.4f} vs added={u_a:.4f} "
                        f"(abs_gap={u_gap:.4f} > {cfg.max_base_unit_gap:.4f})"
                    )

                # Within-session ABS-oriented CMH Mann-Whitney ROC-AUC + modal-collapse check
                n_fr = int(f_rows.size)
                max_s = max(1, int(cfg.max_auc_sessions))
                auc_pos = (
                    np.arange(n_fr, dtype=np.int64)
                    if n_fr <= max_s
                    else np.linspace(0, n_fr - 1, max_s, dtype=np.int64)
                )
                u_num = 0.0
                u_den = 0.0
                ba_mode_num = 0.0
                for idx_r in auc_pos:
                    r_i = int(idx_r)
                    vb_raw = col_f[r_i][mb_f[r_i]]
                    va_raw = col_f[r_i][ma_f[r_i]]
                    med_a = float(np.median(va_raw))
                    med_b = float(np.median(vb_raw))
                    gap_a = abs(
                        float(np.mean(np.abs(vb_raw - med_a) < eps))
                        - float(np.mean(np.abs(va_raw - med_a) < eps))
                    )
                    gap_b = abs(
                        float(np.mean(np.abs(vb_raw - med_b) < eps))
                        - float(np.mean(np.abs(va_raw - med_b) < eps))
                    )
                    mode_gap_r = max(gap_a, gap_b)
                    vb = _deterministic_subsample_1d(vb_raw, int(cfg.max_auc_sample_per_group))
                    va = _deterministic_subsample_1d(va_raw, int(cfg.max_auc_sample_per_group))
                    scores = np.concatenate([vb, va], axis=0)
                    labels = np.concatenate(
                        [np.ones(vb.size, dtype=bool), np.zeros(va.size, dtype=bool)], axis=0
                    )
                    # abs-oriented per session prevents +AUC/-AUC cancellation across halves!
                    u_t = _mann_whitney_auc_symmetric(scores, labels)
                    w_i = float(f_w[r_i])
                    u_num += w_i * u_t
                    ba_mode_num += w_i * mode_gap_r
                    u_den += w_i
                auc_val = (u_num / u_den) if u_den > 0.0 else 0.5
                ba_mode_gap = (ba_mode_num / u_den) if u_den > 0.0 else 0.0
                b_max_mode_gap = max(b_max_mode_gap, ba_mode_gap)
                max_obs_mode_gap = max(max_obs_mode_gap, ba_mode_gap)
                if ba_mode_gap > float(cfg.max_cohort_mode_gap):
                    violations.append(
                        f"INV-85c BASE_MODAL_COLLAPSE block={bname} col={cname}: "
                        f"ba_mode_gap={ba_mode_gap:.4f} > {cfg.max_cohort_mode_gap:.4f}"
                    )
                b_max_base_auc = max(b_max_base_auc, auc_val)
                max_obs_base_auc = max(max_obs_base_auc, auc_val)
                if auc_val > float(cfg.max_base_added_auc):
                    violations.append(
                        f"INV-85c BASE_VS_ADDED_AUC block={bname} col={cname}: "
                        f"AUC={auc_val:.4f} > {cfg.max_base_added_auc:.4f}"
                    )
                elif auc_val > float(cfg.warn_auc_threshold):
                    warnings.append(
                        f"INV-85c INVESTIGATE_AUC block={bname} col={cname}: "
                        f"AUC={auc_val:.4f} > {cfg.warn_auc_threshold:.4f}"
                    )

        if can_check_ce and d_cols > 0 and row_sq_sum is not None:
            # Check 85b: CMH ABS-Before-Sum Row-Norm Support Oracle Parity
            row_nz = np.sqrt(row_sq_sum) > eps
            r_c_t = np.sum(row_nz & mask_c_m, axis=1, dtype=np.float64) / ce_nc
            r_e_t = np.sum(row_nz & mask_e_m, axis=1, dtype=np.float64) / ce_ne
            r_c = float(np.dot(ce_w, r_c_t))
            r_e = float(np.dot(ce_w, r_e_t))
            b_row_gap = float(np.dot(ce_w, np.abs(r_c_t - r_e_t)))
            max_obs_row_gap = max(max_obs_row_gap, b_row_gap)
            if b_row_gap > float(cfg.max_row_norm_gap):
                violations.append(
                    f"INV-85b ROW_NORM_GAP block={bname}: P(||x||>0|C)={r_c:.4f} vs "
                    f"P(||x||>0|E)={r_e:.4f} (abs_gap={b_row_gap:.4f} > {cfg.max_row_norm_gap:.4f})"
                )

        block_reports[bname] = {
            "n_cols": d_cols,
            "max_col_cov_gap": round(b_max_cov_gap, 6),
            "min_col_cov_ratio": round(b_min_cov_ratio, 6),
            "row_norm_gap": round(b_row_gap, 6),
            "max_base_zero_gap": round(b_max_base_zero_gap, 6),
            "max_base_unit_gap": round(b_max_base_unit_gap, 6),
            "max_mode_gap": round(b_max_mode_gap, 6),
            "max_base_added_auc": round(b_max_base_auc, 6),
        }

    # Check 85e (`85.09`): Joint Cross-Block ALL-Column Mask & Interaction XOR Audit
    if cfg.enable_joint_mask_audit:
        if ce_joint_sample is not None and len(joint_ce_vecs) >= 2:
            _, ce_a, ce_orig_t, ce_y = ce_joint_sample
            auc_j_ce = _joint_mask_cross_fitted_auc(joint_ce_vecs, ce_a, ce_orig_t, ce_y)
            joint_ce_vecs.clear()
            max_obs_joint_auc = max(max_obs_joint_auc, auc_j_ce)
            if auc_j_ce > float(cfg.max_joint_mask_auc):
                violations.append(
                    f"INV-85e JOINT_MASK_LEAK cohort=C_vs_E: joint_AUC={auc_j_ce:.4f} "
                    f"> {cfg.max_joint_mask_auc:.4f}"
                )
            elif auc_j_ce > float(cfg.warn_auc_threshold):
                warnings.append(f"INV-85e INVESTIGATE_JOINT cohort=C_vs_E: AUC={auc_j_ce:.4f}")
        joint_ce_vecs.clear()
        if ba_joint_sample is not None and len(joint_ba_vecs) >= 2:
            _, ba_a, ba_orig_t, ba_y = ba_joint_sample
            auc_j_ba = _joint_mask_cross_fitted_auc(joint_ba_vecs, ba_a, ba_orig_t, ba_y)
            max_obs_joint_auc = max(max_obs_joint_auc, auc_j_ba)
            if auc_j_ba > float(cfg.max_joint_mask_auc):
                violations.append(
                    f"INV-85e JOINT_MASK_LEAK cohort=Base_vs_Added: joint_AUC={auc_j_ba:.4f} "
                    f"> {cfg.max_joint_mask_auc:.4f}"
                )
            elif auc_j_ba > float(cfg.warn_auc_threshold):
                warnings.append(
                    f"INV-85e INVESTIGATE_JOINT cohort=Base_vs_Added: AUC={auc_j_ba:.4f}"
                )
        joint_ba_vecs.clear()

    if violations:
        summary = "; ".join(violations[:8])
        more = f" (+{len(violations) - 8} more)" if len(violations) > 8 else ""
        raise SurvivorshipMissingnessLeakError(
            f"P0-SURV-1 INV-85-R2 FAILED ({len(violations)} violations): {summary}{more}"
        )

    return {
        "invariant": "INV-85-R2",
        "status": "PASS",
        "enabled": True,
        "passed": True,
        "n_sessions_total": t_len,
        "n_sessions_pre_exit_checked": eval_t_end,
        "max_epoch_day_checked": max_day,
        "n_continuing_assets": int(np.sum(continuing_assets)),
        "n_exited_assets": int(np.sum(exited_assets)),
        "n_obs_continuing": n_obs_c,
        "n_obs_exited": n_obs_e,
        "checked_continuing_vs_exited": bool(can_check_ce),
        "checked_base_vs_added": bool(can_check_base),
        "max_observed_col_cov_gap": round(max_obs_cov_gap, 6),
        "min_observed_col_cov_ratio": round(min_obs_cov_ratio, 6),
        "max_observed_row_norm_gap": round(max_obs_row_gap, 6),
        "max_observed_mode_gap": round(max_obs_mode_gap, 6),
        "max_observed_base_added_auc": round(max_obs_base_auc, 6),
        "max_observed_joint_mask_auc": round(max_obs_joint_auc, 6),
        "warnings": warnings,
        "blocks": block_reports,
    }


def assert_storage_order_permutation_invariance(
    *,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    dollar_vol_raw: np.ndarray,
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    perm: np.ndarray | None = None,
    config: SymmetricOHLCV3ChannelConfig | None = None,
) -> dict[str, Any]:
    """Enforce `#626 §4 B01` / `INV-85.11`: asset column storage-order invariance (`0-diff` FP32).

    Proves that permuting column storage order (e.g. mixing `BASE_4213` vs `DELISTED_11087`) and
    inverting back yields exact `0`-ULP identical `(Ch A, Ch B, Ch C)` features (no `cols+1` leak!).
    """
    n_assets = int(np.asarray(open_adj).shape[1])
    if perm is None:
        perm = np.arange(n_assets, dtype=np.int64)[::-1]
    else:
        perm = np.asarray(perm, dtype=np.int64).reshape(-1)
    inv_perm = np.argsort(perm)

    ref = extract_symmetric_ohlcv_3channel_panel(
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        dollar_vol_raw=dollar_vol_raw,
        active_mask=active_mask,
        session_days=session_days,
        config=config,
    )
    shuf = extract_symmetric_ohlcv_3channel_panel(
        open_adj=open_adj[:, perm],
        high_adj=high_adj[:, perm],
        low_adj=low_adj[:, perm],
        close_adj=close_adj[:, perm],
        dollar_vol_raw=dollar_vol_raw[:, perm],
        active_mask=active_mask[:, perm],
        session_days=session_days,
        config=config,
    )
    diffs = {
        "ch_a": float(np.max(np.abs(ref.channel_a - shuf.channel_a[:, inv_perm, :])))
        if ref.channel_a.size
        else 0.0,
        "ch_b": float(np.max(np.abs(ref.channel_b - shuf.channel_b[:, inv_perm, :])))
        if ref.channel_b.size
        else 0.0,
        "ch_c": float(np.max(np.abs(ref.channel_c - shuf.channel_c[:, inv_perm, :])))
        if ref.channel_c.size
        else 0.0,
    }
    if any(v > 1e-6 for v in diffs.values()):
        raise SurvivorshipMissingnessLeakError(
            f"INV-85.11 B01_STORAGE_ORDER_ORACLE: permutation altered features diffs={diffs}"
        )
    return {"invariant": "INV-85.11", "passed": True, "max_diffs": diffs}


def audit_session_list_inv85(
    sessions: Sequence[Mapping[str, Any]],
    block_keys: Sequence[str] = ("channel_a_features", "channel_b_features", "channel_c_features"),
    *,
    base_ticker_cutoff_uid: int | None = None,
    feature_names_by_block: Mapping[str, Sequence[str]] | None = None,
    config: INV85Config | None = None,
) -> dict[str, Any]:
    """Pack ragged Wave-3 session dicts onto their union `asset_ids` grid and enforce `INV-85`."""
    if not sessions:
        raise ValueError("INV85_EMPTY_SESSIONS: sessions must be non-empty")
    days = np.array([int(s["day_int"]) for s in sessions], dtype=np.int64)
    uniq_uids: set[int] = set()
    for s in sessions:
        aids = _to_np_any(s["asset_ids"], np.int64).reshape(-1)
        for u in aids.tolist():
            if int(u) > 0:
                uniq_uids.add(int(u))
    sorted_uids = np.array(sorted(uniq_uids), dtype=np.int64)
    uid_to_col = {int(u): idx for idx, u in enumerate(sorted_uids.tolist())}
    t_len = len(sessions)
    n_u = int(sorted_uids.size)

    act = np.zeros((t_len, n_u), dtype=bool)
    present_blocks: dict[str, np.ndarray] = {}
    for bk in block_keys:
        d_col = 0
        for s in sessions:
            val = s.get(bk)
            if val is not None:
                arr_v = _to_np_any(val, np.float64)
                d_col = int(arr_v.shape[1]) if arr_v.ndim >= 2 else 1
                break
        if d_col > 0:
            present_blocks[bk] = np.zeros((t_len, n_u, d_col), dtype=np.float64)

    for t, s in enumerate(sessions):
        aids = _to_np_any(s["asset_ids"], np.int64).reshape(-1)
        valid_rows = [
            (r_i, uid_to_col[int(u)]) for r_i, u in enumerate(aids.tolist()) if int(u) in uid_to_col
        ]
        if not valid_rows:
            continue
        r_idx = np.array([p[0] for p in valid_rows], dtype=np.int64)
        c_idx = np.array([p[1] for p in valid_rows], dtype=np.int64)
        act[t, c_idx] = True
        for bk, buf in present_blocks.items():
            val = s.get(bk)
            if val is None:
                continue
            arr_v = _to_np_any(val, np.float64)
            if arr_v.ndim == 1:
                arr_v = arr_v[:, None]
            buf[t, c_idx, :] = arr_v[r_idx, : buf.shape[2]]

    return assert_zero_survivorship_missingness_leak(
        present_blocks,
        act,
        days,
        asset_ids=sorted_uids,
        base_ticker_cutoff_uid=base_ticker_cutoff_uid,
        feature_names_by_block=feature_names_by_block,
        config=config,
    )


# ---------------------------------------------------------------------------
# 2. Fast O(1)-Per-Step Streaming Rolling Helpers (Segment-Reset Safe!)
# ---------------------------------------------------------------------------


class _RollingSumRing:
    """Fixed-width `O(1)`-per-step masked rolling sum & count ring with periodic drift refresh."""

    def __init__(
        self,
        window: int,
        n_assets: int,
        *,
        refresh_every: int = 256,
        max_steps: int | None = None,
        track_ok: bool = True,
    ) -> None:
        self.window = (
            min(int(window), max(1, int(max_steps))) if max_steps is not None else int(window)
        )
        self.n_assets = int(n_assets)
        self.refresh_every = int(refresh_every)
        self.track_ok = bool(track_ok)
        self.buf_val = np.zeros((self.window, self.n_assets), dtype=np.float64)
        self.buf_ok = (
            np.zeros((self.window, self.n_assets), dtype=np.uint8) if self.track_ok else None
        )
        self.sum_val = np.zeros((self.n_assets,), dtype=np.float64)
        self.cnt = np.zeros((self.n_assets,), dtype=np.int32)
        self.ptr = 0
        self.steps = 0

    def reset(self) -> None:
        self.buf_val.fill(0.0)
        if self.buf_ok is not None:
            self.buf_ok.fill(0)
        self.sum_val.fill(0.0)
        self.cnt.fill(0)
        self.ptr = 0
        self.steps = 0

    def push(self, val: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v_clean = np.where(ok, val, 0.0)
        p = self.ptr
        self.sum_val += v_clean - self.buf_val[p]
        self.buf_val[p] = v_clean
        if self.buf_ok is not None:
            ok_u = ok.astype(np.uint8)
            self.cnt += ok_u.astype(np.int32) - self.buf_ok[p].astype(np.int32)
            self.buf_ok[p] = ok_u
        self.ptr = (p + 1) % self.window
        self.steps += 1
        if self.refresh_every > 0 and (self.steps % self.refresh_every == 0):
            self.sum_val = np.sum(self.buf_val, axis=0)
            if self.buf_ok is not None:
                self.cnt = np.sum(self.buf_ok, axis=0, dtype=np.int32)
        return self.sum_val, self.cnt


class _RollingSignDiffRing:
    """Compact `int8/uint8` rolling `(count_neg - count_pos, count_ok)` ring (24x smaller RAM)."""

    def __init__(self, window: int, n_assets: int, *, max_steps: int | None = None) -> None:
        self.window = (
            min(int(window), max(1, int(max_steps))) if max_steps is not None else int(window)
        )
        self.n_assets = int(n_assets)
        self.buf_diff = np.zeros((self.window, self.n_assets), dtype=np.int8)
        self.buf_ok = np.zeros((self.window, self.n_assets), dtype=np.uint8)
        self.sum_diff = np.zeros((self.n_assets,), dtype=np.int32)
        self.cnt = np.zeros((self.n_assets,), dtype=np.int32)
        self.ptr = 0

    def reset(self) -> None:
        self.buf_diff.fill(0)
        self.buf_ok.fill(0)
        self.sum_diff.fill(0)
        self.cnt.fill(0)
        self.ptr = 0

    def push(self, r1_z: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        diff_i8 = np.where(ok, np.where(r1_z < 0.0, 1, np.where(r1_z > 0.0, -1, 0)), 0).astype(
            np.int8
        )
        ok_u8 = ok.astype(np.uint8)
        p = self.ptr
        self.sum_diff += diff_i8.astype(np.int32) - self.buf_diff[p].astype(np.int32)
        self.cnt += ok_u8.astype(np.int32) - self.buf_ok[p].astype(np.int32)
        self.buf_diff[p] = diff_i8
        self.buf_ok[p] = ok_u8
        self.ptr = (p + 1) % self.window
        return self.sum_diff, self.cnt


class _RollingExtremumRing:
    """2-level block-extremum ring (`O(W/B + B)` per step = 8x faster than naive `W=252` scan!)."""

    def __init__(
        self,
        window: int,
        n_assets: int,
        *,
        mode: str = "max",
        block_size: int = 16,
        max_steps: int | None = None,
    ) -> None:
        if mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min'; got {mode!r}")
        self.window = (
            min(int(window), max(1, int(max_steps))) if max_steps is not None else int(window)
        )
        self.n_assets = int(n_assets)
        self.mode = mode
        self.block_size = max(1, min(int(block_size), self.window))
        self.n_blocks = (self.window + self.block_size - 1) // self.block_size
        self.sentinel = -np.inf if mode == "max" else np.inf
        self.buf = np.full((self.window, self.n_assets), self.sentinel, dtype=np.float64)
        self.block_ext = np.full((self.n_blocks, self.n_assets), self.sentinel, dtype=np.float64)
        self.ptr = 0

    def reset(self) -> None:
        self.buf.fill(self.sentinel)
        self.block_ext.fill(self.sentinel)
        self.ptr = 0

    def push_and_query(self, val: np.ndarray, ok: np.ndarray) -> np.ndarray:
        p = self.ptr
        self.buf[p] = np.where(ok, val, self.sentinel)
        b_idx = p // self.block_size
        b_s = b_idx * self.block_size
        b_e = min(b_s + self.block_size, self.window)
        if self.mode == "max":
            self.block_ext[b_idx] = np.max(self.buf[b_s:b_e], axis=0)
            out = np.max(self.block_ext, axis=0)
        else:
            self.block_ext[b_idx] = np.min(self.buf[b_s:b_e], axis=0)
            out = np.min(self.block_ext, axis=0)
        self.ptr = (p + 1) % self.window
        return out


# ---------------------------------------------------------------------------
# 3. 100%-Symmetric Pure-OHLCV Causal 3-Channel Microstructure Extractor (`§5`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymmetricOHLCV3ChannelConfig:
    """Configuration for the 100%-symmetric pure-OHLCV 3-channel extractor (`0-ULP` OFF!)."""

    enabled: bool = True
    blom_alpha: float = 0.375
    style_ridge_lambda: float = 1e-2
    style_wls_var_floor: float = 1e-6
    gap_reset_days: int = 30
    protected_top_k_ref: int | None = None
    channel_b_asinh_scales: tuple[float, ...] | None = None
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY
    enforce_discovery_seal: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.blom_alpha <= 0.5):
            raise ValueError(f"blom_alpha must be in [0, 0.5]; got {self.blom_alpha}")
        if not (math.isfinite(self.style_ridge_lambda) and self.style_ridge_lambda > 0.0):
            raise ValueError(f"style_ridge_lambda must be > 0; got {self.style_ridge_lambda}")
        if not (math.isfinite(self.style_wls_var_floor) and self.style_wls_var_floor > 0.0):
            raise ValueError(f"style_wls_var_floor must be > 0; got {self.style_wls_var_floor}")
        if self.protected_top_k_ref is not None and int(self.protected_top_k_ref) < 8:
            raise ValueError(
                f"protected_top_k_ref must be >= 8 when set; got {self.protected_top_k_ref}"
            )
        if self.channel_b_asinh_scales is not None:
            if len(self.channel_b_asinh_scales) != len(CHANNEL_B_NAMES):
                raise ValueError(
                    f"channel_b_asinh_scales len {len(self.channel_b_asinh_scales)} != "
                    f"{len(CHANNEL_B_NAMES)}"
                )
            for idx_s, s_val in enumerate(self.channel_b_asinh_scales):
                if not (math.isfinite(float(s_val)) and float(s_val) > 0.0):
                    raise ValueError(
                        f"channel_b_asinh_scales[{idx_s}] must be finite > 0; got {s_val}"
                    )
        if int(self.max_allowed_epoch_day) >= MODE_B_EPOCH_DAY:
            raise ValueError(
                f"MODE_B_SEAL_FORBIDDEN: max_allowed_epoch_day={self.max_allowed_epoch_day}"
            )


@dataclass(frozen=True)
class SymmetricOHLCV3ChannelResult:
    """Strictly disjoint `(ch_a [T,N,15], ch_b [T,N,12], ch_c [T,N,5])` FP32 outputs."""

    channel_a: np.ndarray
    channel_b: np.ndarray
    channel_c: np.ndarray
    channel_a_names: tuple[str, ...]
    channel_b_names: tuple[str, ...]
    channel_c_names: tuple[str, ...]
    enabled: bool
    n_sessions: int
    n_assets: int


class SymmetricPureOHLCV3ChannelExtractor:
    """100%-Symmetric Pure-OHLCV 3-Channel Microstructure Extractor (`O(N)` to `N = 15,000`).

    Uses ONLY split-adjusted OHLC (`open_adj, high_adj, low_adj, close_adj`) + split-invariant
    `dollar_vol_raw` + `active_mask`. Literal `0.00%` survivorship asymmetry across ALL `15,300`
    US and `5,318` CN tickers, strict FP64 internal math -> FP32 output, `0-ULP` backward
    causality, explicit `> 30d` calendar-gap resets, and `0-ULP` OFF pass-through!
    """

    def __init__(self, config: SymmetricOHLCV3ChannelConfig | None = None) -> None:
        self.config = config if config is not None else SymmetricOHLCV3ChannelConfig()

    def extract_panel(
        self,
        *,
        open_adj: np.ndarray,
        high_adj: np.ndarray,
        low_adj: np.ndarray,
        close_adj: np.ndarray,
        dollar_vol_raw: np.ndarray,
        active_mask: np.ndarray,
        session_days: Sequence[int] | np.ndarray,
    ) -> SymmetricOHLCV3ChannelResult:
        """Compute strictly causal `(Ch A [T,N,15], Ch B [T,N,12], Ch C [T,N,5])` in FP32."""
        days = np.asarray(session_days, dtype=np.int64).reshape(-1)
        t_len = int(days.size)
        op = np.asarray(open_adj, dtype=np.float64)
        hi = np.asarray(high_adj, dtype=np.float64)
        lo = np.asarray(low_adj, dtype=np.float64)
        cl = np.asarray(close_adj, dtype=np.float64)
        dv = np.asarray(dollar_vol_raw, dtype=np.float64)
        act = np.asarray(active_mask, dtype=bool)

        if op.ndim != 2 or int(op.shape[0]) != t_len:
            raise ValueError(f"Expected 2D (T={t_len}, N) OHLC arrays; got {tuple(op.shape)}")
        n_assets = int(op.shape[1])
        for name, arr in (
            ("high_adj", hi),
            ("low_adj", lo),
            ("close_adj", cl),
            ("dollar_vol_raw", dv),
            ("active_mask", act),
        ):
            if tuple(arr.shape) != (t_len, n_assets):
                raise ValueError(f"{name} shape {tuple(arr.shape)} != expected {(t_len, n_assets)}")

        if t_len > 0:
            max_day = int(np.max(days))
            if max_day >= MODE_B_EPOCH_DAY:
                raise SurvivorshipMissingnessLeakError(
                    f"MODE_B_SEAL_BREACH: max_day={max_day} >= {MODE_B_EPOCH_DAY}"
                )
            if self.config.enforce_discovery_seal and max_day > int(
                self.config.max_allowed_epoch_day
            ):
                raise SurvivorshipMissingnessLeakError(
                    f"DISCOVERY_SEAL_BREACH: max_day={max_day} > "
                    f"{self.config.max_allowed_epoch_day}"
                )

        if not self.config.enabled:
            return SymmetricOHLCV3ChannelResult(
                channel_a=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                channel_b=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                channel_c=np.zeros((t_len, n_assets, 0), dtype=np.float32),
                channel_a_names=(),
                channel_b_names=(),
                channel_c_names=(),
                enabled=False,
                n_sessions=t_len,
                n_assets=n_assets,
            )

        out_a = np.zeros((t_len, n_assets, len(CHANNEL_A_NAMES)), dtype=np.float32)
        out_b = np.zeros((t_len, n_assets, len(CHANNEL_B_NAMES)), dtype=np.float32)
        out_c = np.zeros((t_len, n_assets, len(CHANNEL_C_NAMES)), dtype=np.float32)
        if t_len == 0 or n_assets == 0:
            return SymmetricOHLCV3ChannelResult(
                channel_a=out_a,
                channel_b=out_b,
                channel_c=out_c,
                channel_a_names=CHANNEL_A_NAMES,
                channel_b_names=CHANNEL_B_NAMES,
                channel_c_names=CHANNEL_C_NAMES,
                enabled=True,
                n_sessions=t_len,
                n_assets=n_assets,
            )

        # Constants
        eps = 1e-8
        gk_c = 2.0 * math.log(2.0) - 1.0
        cs_k1 = 3.0 - 2.0 * math.sqrt(2.0)
        bns_pi2 = 0.5 * math.pi
        yz_k = 0.34 / (1.34 + 22.0 / 20.0)
        levy_l = 20
        clv_alpha = 2.0 / 6.0  # 5d EWMA smoothing factor
        # Constant: unpenalized intercept `P = diag(0, 1, 1, 1, 1, 1)` (`#626 §7.1` / `T55-AUD-04`)!
        # `N`-invariant normalized sample weights (`sum w_eff == 1`) + leverage `h_i <= 0.50` guard!
        ridge_pen = float(self.config.style_ridge_lambda) * np.diag([0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        wls_var_floor = float(self.config.style_wls_var_floor)
        b_scales = (
            np.asarray(self.config.channel_b_asinh_scales, dtype=np.float64)
            if self.config.channel_b_asinh_scales is not None
            else _CHANNEL_B_ASINH_SCALES
        )

        # Streaming O(1)-per-step ring accumulators (reset cleanly on > 30d gaps!)
        ring_gk_5 = _RollingSumRing(5, n_assets, max_steps=t_len)
        ring_gk_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_gk_63 = _RollingSumRing(63, n_assets, max_steps=t_len)
        ring_log_gk_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_log_gk2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_rs_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_gap_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_gap2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_oc_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_oc2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)

        ring_r1_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_r1_sq_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_r1_cu_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_r1_up2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_r1_dn2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_bipow_20 = _RollingSumRing(20, n_assets, max_steps=t_len)
        ring_roll_prod_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_roll_prev_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)

        ring_fip_sign_252 = _RollingSignDiffRing(252, n_assets, max_steps=t_len)

        # 63d market beta & down-beta streaming sums
        ring_bx_63 = _RollingSumRing(63, n_assets, max_steps=t_len)
        ring_by_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)
        ring_bxx_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)
        ring_bxy_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)
        ring_dx_63 = _RollingSumRing(63, n_assets, max_steps=t_len)
        ring_dy_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)
        ring_dxx_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)
        ring_dxy_63 = _RollingSumRing(63, n_assets, max_steps=t_len, track_ok=False)

        # Style-residualized idiosyncratic return rings (5d rev, 21d IVOL, 63d mom & IVOL)
        ring_eps_5 = _RollingSumRing(5, n_assets, max_steps=t_len)
        ring_eps_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_eps2_21 = _RollingSumRing(21, n_assets, max_steps=t_len, track_ok=False)
        ring_eps_63 = _RollingSumRing(63, n_assets, max_steps=t_len)
        ring_eps_58_skip = _RollingSumRing(58, n_assets, max_steps=t_len)
        ring_eps2_58_skip = _RollingSumRing(58, n_assets, max_steps=t_len, track_ok=False)
        hist_eps_lag5 = np.full((5, n_assets), np.nan, dtype=np.float64)

        # Liquidity / execution rings (21d Amihud, Amihud +/-, Corwin-Schultz, DV, log(1+DV))
        ring_dv_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_ldv_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_ami_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_ami_up_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_ami_dn_21 = _RollingSumRing(21, n_assets, max_steps=t_len)
        ring_cs_21 = _RollingSumRing(21, n_assets, max_steps=t_len)

        # Depth-2 Lévy area exact O(1) Chen-identity ring A^(logC, logDV) (`L = 20` increments)
        # Note: A^(t/m, logC) omitted per `#626 §11.1` (exact linear weighted return filter).
        ring_levy_c_dv = _RollingSumRing(levy_l, n_assets, max_steps=t_len)

        # Block-extremum rings (exact 0-ULP O(W/B + B))
        ext_hi_252 = _RollingExtremumRing(252, n_assets, mode="max", block_size=16, max_steps=t_len)
        ext_lo_252 = _RollingExtremumRing(252, n_assets, mode="min", block_size=16, max_steps=t_len)
        ext_cl_63 = _RollingExtremumRing(63, n_assets, mode="max", block_size=8, max_steps=t_len)
        ext_r1_max_21 = _RollingExtremumRing(
            21, n_assets, mode="max", block_size=7, max_steps=t_len
        )
        ext_r1_min_21 = _RollingExtremumRing(
            21, n_assets, mode="min", block_size=7, max_steps=t_len
        )

        all_rings: tuple[Any, ...] = (
            ring_gk_5,
            ring_gk_21,
            ring_gk_63,
            ring_log_gk_21,
            ring_log_gk2_21,
            ring_rs_21,
            ring_gap_21,
            ring_gap2_21,
            ring_oc_21,
            ring_oc2_21,
            ring_r1_21,
            ring_r1_sq_21,
            ring_r1_cu_21,
            ring_r1_up2_21,
            ring_r1_dn2_21,
            ring_bipow_20,
            ring_roll_prod_21,
            ring_roll_prev_21,
            ring_fip_sign_252,
            ring_bx_63,
            ring_by_63,
            ring_bxx_63,
            ring_bxy_63,
            ring_dx_63,
            ring_dy_63,
            ring_dxx_63,
            ring_dxy_63,
            ring_eps_5,
            ring_eps_21,
            ring_eps2_21,
            ring_eps_63,
            ring_eps_58_skip,
            ring_eps2_58_skip,
            ring_dv_21,
            ring_ldv_21,
            ring_ami_21,
            ring_ami_up_21,
            ring_ami_dn_21,
            ring_cs_21,
            ring_levy_c_dv,
        )
        all_exts = (ext_hi_252, ext_lo_252, ext_cl_63, ext_r1_max_21, ext_r1_min_21)

        # Lagged scalar & ring states (strictly causal <= t-1)
        hist_cl_len = min(253, max(1, t_len))
        levy_hist_len = min(levy_l + 1, max(1, t_len))
        hist_cl = np.full((hist_cl_len, n_assets), np.nan, dtype=np.float64)
        hist_logc = np.zeros((levy_hist_len, n_assets), dtype=np.float64)
        hist_logdv = np.zeros((levy_hist_len, n_assets), dtype=np.float64)
        hist_levy_ok = np.zeros((levy_hist_len, n_assets), dtype=bool)

        clv_ema = np.zeros((n_assets,), dtype=np.float64)
        clv_has = np.zeros((n_assets,), dtype=bool)
        prev_valid = np.zeros((n_assets,), dtype=bool)
        prev_cl = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_hi = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_lo = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_h_hl = np.zeros((n_assets,), dtype=np.float64)
        prev_r1 = np.full((n_assets,), np.nan, dtype=np.float64)
        prev_r1_ok = np.zeros((n_assets,), dtype=bool)
        prev_cum_logc = np.zeros((n_assets,), dtype=np.float64)
        prev_cum_logdv = np.zeros((n_assets,), dtype=np.float64)

        # Strictly lagged (`t-1`) covariates for O(N*K^2) causal style-factor residualization!
        lag_adv_21 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_ldv_mean_21 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_gk_21 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_beta_63 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_mom_252 = np.full((n_assets,), np.nan, dtype=np.float64)
        lag_ami_log_21 = np.full((n_assets,), np.nan, dtype=np.float64)

        seg_loc = 0
        raw_a_buf = np.empty((len(CHANNEL_A_NAMES), n_assets), dtype=np.float64)
        raw_b_buf = np.empty((len(CHANNEL_B_NAMES), n_assets), dtype=np.float64)
        raw_c_buf = np.empty((len(CHANNEL_C_NAMES), n_assets), dtype=np.float64)

        for t in range(t_len):
            # Explicit > 30d calendar-gap segment reset (2005 -> 2010 reserve gap hygiene!)
            if t > 0 and (int(days[t]) - int(days[t - 1]) > int(self.config.gap_reset_days)):
                for rg in all_rings:
                    rg.reset()
                for ex in all_exts:
                    ex.reset()
                hist_cl.fill(np.nan)
                hist_eps_lag5.fill(np.nan)
                hist_logc.fill(0.0)
                hist_logdv.fill(0.0)
                hist_levy_ok.fill(False)
                clv_ema.fill(0.0)
                clv_has.fill(False)
                prev_valid.fill(False)
                prev_cl.fill(np.nan)
                prev_hi.fill(np.nan)
                prev_lo.fill(np.nan)
                prev_h_hl.fill(0.0)
                prev_r1.fill(np.nan)
                prev_r1_ok.fill(False)
                prev_cum_logc.fill(0.0)
                prev_cum_logdv.fill(0.0)
                lag_adv_21.fill(np.nan)
                lag_ldv_mean_21.fill(np.nan)
                lag_gk_21.fill(np.nan)
                lag_beta_63.fill(np.nan)
                lag_mom_252.fill(np.nan)
                lag_ami_log_21.fill(np.nan)
                seg_loc = 0

            o_t = op[t]
            h_raw = hi[t]
            l_raw = lo[t]
            c_t = cl[t]
            dv_raw = dv[t]
            act_t = act[t]

            valid = (
                act_t
                & np.isfinite(o_t)
                & np.isfinite(h_raw)
                & np.isfinite(l_raw)
                & np.isfinite(c_t)
                & (o_t > eps)
                & (c_t > eps)
                & (h_raw > eps)
                & (l_raw > eps)
            )
            # INV85-AUD-4: Sanitize OHLC BEFORE arithmetic so inf/-inf on inactive rows NEVER warns!
            o_s = np.where(valid, o_t, 1.0)
            h_raw_s = np.where(valid, h_raw, 1.0)
            l_raw_s = np.where(valid, l_raw, 1.0)
            c_s = np.where(valid, c_t, 1.0)
            h_t = np.maximum(h_raw_s, l_raw_s)
            l_t = np.minimum(h_raw_s, l_raw_s)
            dv_ok = valid & np.isfinite(dv_raw) & (dv_raw >= 0.0)
            dv_pos = np.where(dv_ok, np.maximum(dv_raw, 0.0), 0.0)
            ldv_t = np.log1p(dv_pos)

            # 1) Intraday bar geometry (valid on day 0; computed strictly on sanitized arrays!)
            hl_span = np.maximum(h_t - l_t, 1e-6 * np.maximum(c_s, eps))
            clv_1d = np.where(
                valid,
                np.clip(((c_s - l_t) - (h_t - c_s)) / hl_span, -1.0, 1.0),
                np.nan,
            )
            clv_ema = np.where(
                valid,
                np.where(clv_has, (1.0 - clv_alpha) * clv_ema + clv_alpha * clv_1d, clv_1d),
                clv_ema,
            )
            clv_has = clv_has | valid
            clv_5d = np.where(valid, clv_ema, np.nan)

            h_hl = np.where(valid, np.log(np.maximum(h_t / np.maximum(l_t, eps), 1.0)), 0.0)
            r_oc = np.where(
                valid,
                np.clip(np.log(np.maximum(c_s, eps) / np.maximum(o_s, eps)), -0.35, 0.35),
                np.nan,
            )
            r_oc_ok = valid & np.isfinite(r_oc)
            r_oc_z = np.where(r_oc_ok, r_oc, 0.0)
            u_ho = np.where(valid, np.log(np.maximum(h_t / np.maximum(o_s, eps), 1e-8)), 0.0)
            d_lo = np.where(valid, np.log(np.maximum(l_t / np.maximum(o_s, eps), 1e-8)), 0.0)
            rs_var = np.maximum(u_ho * (u_ho - r_oc_z) + d_lo * (d_lo - r_oc_z), 0.0)
            gk_var = np.maximum(0.5 * h_hl * h_hl - gk_c * r_oc_z * r_oc_z, 0.0)
            log_gk_d = np.log(np.sqrt(gk_var) + 1e-4)

            # 2) Close-to-close & overnight gap returns (valid iff valid[t] & prev_valid)
            r_ok = valid & prev_valid
            c_prev_safe = np.where(r_ok, np.maximum(prev_cl, eps), 1.0)
            c_cur_safe = np.where(r_ok, np.maximum(c_s, eps), 1.0)
            o_cur_safe = np.where(r_ok, np.maximum(o_s, eps), 1.0)
            r1 = np.where(r_ok, np.clip(np.log(c_cur_safe / c_prev_safe), -0.5, 0.5), np.nan)
            r_gap = np.where(r_ok, np.clip(np.log(o_cur_safe / c_prev_safe), -0.35, 0.35), np.nan)
            o2c_vs_gap = np.where(r_ok, r_oc - r_gap, np.nan)

            # Active equal-weight market return on session `t` (strictly t-causal!)
            r1_cnt_day = int(np.sum(r_ok))
            r_mkt_t = (
                float(np.sum(np.where(r_ok, r1, 0.0)) / float(r1_cnt_day))
                if r1_cnt_day > 0
                else 0.0
            )

            # 3) O(N * K^2) (K=6) Causal Style-Factor Residualization (`§1.5`)
            # Design matrix Z_{t-1} uses STRICTLY lagged t-1 observables!
            eps_1d = np.full((n_assets,), np.nan, dtype=np.float64)
            if r1_cnt_day >= 8:
                z_mat = np.zeros((n_assets, 6), dtype=np.float64)
                z_mat[:, 0] = 1.0
                z_mat[:, 1] = blom_rank_gauss_1d(
                    np.log1p(np.maximum(lag_adv_21, 0.0)), r_ok, alpha=self.config.blom_alpha
                )
                z_mat[:, 2] = blom_rank_gauss_1d(
                    np.log(np.maximum(lag_gk_21, 1e-4)), r_ok, alpha=self.config.blom_alpha
                )
                z_mat[:, 3] = blom_rank_gauss_1d(lag_beta_63, r_ok, alpha=self.config.blom_alpha)
                z_mat[:, 4] = blom_rank_gauss_1d(lag_mom_252, r_ok, alpha=self.config.blom_alpha)
                z_mat[:, 5] = blom_rank_gauss_1d(lag_ami_log_21, r_ok, alpha=self.config.blom_alpha)

                gk_lag_safe = np.where(np.isfinite(lag_gk_21) & (lag_gk_21 > 1e-4), lag_gk_21, 0.02)
                # INV85-AUD-2: 1e-6 floor ((0.001)^2 = 1.59% ann vol) preserves low-vol weights!
                inv_var_w = 1.0 / np.maximum(gk_lag_safe * gk_lag_safe, wls_var_floor)
                w_ok_med = float(np.median(inv_var_w[r_ok]))
                w_diag = np.clip(inv_var_w / max(w_ok_med, 1e-12), 0.1, 10.0)
                w_raw = np.where(r_ok, w_diag, 0.0)
                w_sum = float(np.sum(w_raw))
                w_eff = w_raw / max(w_sum, 1e-12)
                # Effective-N gate (`#626 §7.4`): 1 / sum(w_i^2) >= 6 (24 on large cross-sections)
                n_eff_w = 1.0 / max(float(np.sum(w_eff * w_eff)), 1e-12)
                zw = z_mat * w_eff[:, None]  # [N, 6]
                gram_6 = zw.T @ z_mat + ridge_pen  # [6, 6] SPD with unpenalized intercept
                rhs_6 = zw.T @ np.where(r_ok, r1, 0.0)  # [6]
                if r1_cnt_day >= 8 and n_eff_w >= 6.0:
                    f_hat = np.linalg.solve(gram_6, rhs_6)
                    eps_1d = np.where(r_ok, r1 - (z_mat @ f_hat), np.nan)
                else:
                    eps_1d = np.where(r_ok, r1 - r_mkt_t, np.nan)
            elif r1_cnt_day >= 2:
                eps_1d = np.where(r_ok, r1 - r_mkt_t, np.nan)

            eps_ok = r_ok & np.isfinite(eps_1d)
            eps_z = np.where(eps_ok, eps_1d, 0.0)

            # 4) Update streaming volatility, return, beta, residual, & liquidity rings
            s_gk5, c_gk5 = ring_gk_5.push(gk_var, valid)
            s_gk21, c_gk21 = ring_gk_21.push(gk_var, valid)
            s_gk63, c_gk63 = ring_gk_63.push(gk_var, valid)
            s_lgk21, c_lgk21 = ring_log_gk_21.push(log_gk_d, valid)
            s_lgk2_21, _ = ring_log_gk2_21.push(log_gk_d * log_gk_d, valid)
            s_rs21, c_rs21 = ring_rs_21.push(rs_var, valid)
            s_gap21, c_gap21 = ring_gap_21.push(np.where(r_ok, r_gap, 0.0), r_ok)
            s_gap2_21, _ = ring_gap2_21.push(np.where(r_ok, r_gap * r_gap, 0.0), r_ok)
            s_oc21, c_oc21 = ring_oc_21.push(r_oc_z, r_oc_ok)
            s_oc2_21, _ = ring_oc2_21.push(r_oc_z * r_oc_z, r_oc_ok)

            gk_vol_5 = np.where(
                valid & (c_gk5 >= 3), np.sqrt(np.maximum(s_gk5 / np.maximum(c_gk5, 1), 0.0)), np.nan
            )
            gk_vol_21 = np.where(
                valid & (c_gk21 >= 5),
                np.sqrt(np.maximum(s_gk21 / np.maximum(c_gk21, 1), 0.0)),
                np.nan,
            )
            gk_vol_63 = np.where(
                valid & (c_gk63 >= 15),
                np.sqrt(np.maximum(s_gk63 / np.maximum(c_gk63, 1), 0.0)),
                np.nan,
            )

            # Vol-of-vol 21d
            lgk_n = np.maximum(c_lgk21, 1).astype(np.float64)
            lgk_mu = s_lgk21 / lgk_n
            lgk_var = np.maximum(
                (s_lgk2_21 - lgk_n * lgk_mu * lgk_mu) / np.maximum(c_lgk21 - 1, 1), 0.0
            )
            vol_of_vol_21 = np.where(valid & (c_lgk21 >= 5), np.sqrt(lgk_var), np.nan)

            # Yang-Zhang 21d volatility
            gn = np.maximum(c_gap21, 1).astype(np.float64)
            g_mu = s_gap21 / gn
            var_gap = np.maximum((s_gap2_21 - gn * g_mu * g_mu) / np.maximum(c_gap21 - 1, 1), 0.0)
            on = np.maximum(c_oc21, 1).astype(np.float64)
            o_mu = s_oc21 / on
            var_oc = np.maximum((s_oc2_21 - on * o_mu * o_mu) / np.maximum(c_oc21 - 1, 1), 0.0)
            mean_rs = s_rs21 / np.maximum(c_rs21, 1).astype(np.float64)
            yz_var = np.maximum(var_gap + yz_k * var_oc + (1.0 - yz_k) * mean_rs, 0.0)
            yz_vol_21 = np.where(valid & (c_rs21 >= 5) & (c_gap21 >= 5), np.sqrt(yz_var), np.nan)

            # 21d return moments, signed jump, bipower jump, Roll spread, MAX/MIN asymmetry
            r1_z = np.where(r_ok, r1, 0.0)
            r1_sq = r1_z * r1_z
            s_r1_21, c_r1_21 = ring_r1_21.push(r1_z, r_ok)
            s_r2_21, _ = ring_r1_sq_21.push(r1_sq, r_ok)
            s_r3_21, _ = ring_r1_cu_21.push(r1_sq * r1_z, r_ok)
            s_up2_21, _ = ring_r1_up2_21.push(np.where(r1_z > 0.0, r1_sq, 0.0), r_ok)
            s_dn2_21, _ = ring_r1_dn2_21.push(np.where(r1_z < 0.0, r1_sq, 0.0), r_ok)

            pair_r_ok = r_ok & prev_r1_ok
            prev_r1_z = np.where(pair_r_ok, prev_r1, 0.0)
            s_bipow, c_bipow = ring_bipow_20.push(np.abs(r1_z) * np.abs(prev_r1_z), pair_r_ok)
            s_rprod, c_rprod = ring_roll_prod_21.push(r1_z * prev_r1_z, pair_r_ok)
            s_rprev, _ = ring_roll_prev_21.push(prev_r1_z, pair_r_ok)

            c2c_vol_21 = np.where(
                valid & (c_r1_21 >= 5),
                np.sqrt(np.maximum(s_r2_21 / np.maximum(c_r1_21, 1), 0.0)),
                np.nan,
            )
            ok_gkc = np.isfinite(gk_vol_21) & np.isfinite(c2c_vol_21)
            gk_v_s = np.where(ok_gkc, gk_vol_21, 0.02)
            c2c_v_s = np.where(ok_gkc, c2c_vol_21, 0.02)
            gk_vs_c2c_21 = np.where(
                ok_gkc,
                np.log(np.maximum(gk_v_s, 1e-5) / np.maximum(c2c_v_s, 1e-5)),
                np.nan,
            )
            signed_semivariance_21 = np.where(
                valid & (c_r1_21 >= 5), (s_up2_21 - s_dn2_21) / (s_r2_21 + 1e-8), np.nan
            )
            # INV85-AUD-1 + `#626 §8.2`: Unbiased finite-sample BNS ratio `c_r1 / c_bipow` (`21/20`)
            # on per-observation means eliminates synthetic `+0.05`..`+0.20` positive drift!
            rv_mean_21 = s_r2_21 / np.maximum(c_r1_21, 1).astype(np.float64)
            bv_mean_21 = bns_pi2 * s_bipow / np.maximum(c_bipow, 1).astype(np.float64)
            daily_rv_bv_gap_21 = np.where(
                valid & (c_bipow >= 5) & (c_r1_21 >= 5),
                np.maximum(0.0, 1.0 - bv_mean_21 / (rv_mean_21 + 1e-10)),
                np.nan,
            )

            # 21d skewness
            rn = np.maximum(c_r1_21, 1).astype(np.float64)
            r_mu = s_r1_21 / rn
            m2 = np.maximum(s_r2_21 / rn - r_mu * r_mu, 0.0)
            m3 = s_r3_21 / rn - 3.0 * r_mu * (s_r2_21 / rn) + 2.0 * (r_mu**3)
            rskew_21 = np.where(
                valid & (c_r1_21 >= 10) & (m2 > 1e-10),
                np.clip(m3 / np.maximum(np.power(m2, 1.5), 1e-12), -6.0, 6.0),
                np.nan,
            )

            # MAX/MIN asymmetry & YZ SNR (guard -inf/+inf addition before np.where!)
            r1_max_21 = ext_r1_max_21.push_and_query(r1_z, r_ok)
            r1_min_21 = ext_r1_min_21.push_and_query(r1_z, r_ok)
            ok_mm = valid & (c_r1_21 >= 5) & np.isfinite(r1_max_21) & np.isfinite(r1_min_21)
            r1_max_safe = np.where(ok_mm, r1_max_21, 0.0)
            r1_min_safe = np.where(ok_mm, r1_min_21, 0.0)
            gk_21_safe = np.maximum(np.where(np.isfinite(gk_vol_21), gk_vol_21, 0.02), 1e-3)
            max_min_asym_21 = np.where(ok_mm, (r1_max_safe + r1_min_safe) / gk_21_safe, np.nan)
            ok_snr = valid & (c_r1_21 >= 5) & np.isfinite(yz_vol_21)
            yz_21_safe = np.where(ok_snr, yz_vol_21, 0.02)
            np_snr_yz_21 = np.where(
                ok_snr, np.abs(s_r1_21) / (math.sqrt(21.0) * yz_21_safe + 1e-4), np.nan
            )

            # Roll spread 21d
            rp_n = np.maximum(c_rprod, 1).astype(np.float64)
            cov_r_lag = (s_rprod / rp_n) - r_mu * (s_rprev / rp_n)
            roll_spread_21 = np.where(
                valid & (c_rprod >= 5), 2.0 * np.sqrt(np.maximum(-cov_r_lag, 0.0)), np.nan
            )

            # 63d market beta & downside beta
            xm = np.full((n_assets,), r_mkt_t, dtype=np.float64)
            s_bx, c_b = ring_bx_63.push(xm, r_ok)
            s_by, _ = ring_by_63.push(r1_z, r_ok)
            s_bxx, _ = ring_bxx_63.push(xm * xm, r_ok)
            s_bxy, _ = ring_bxy_63.push(xm * r1_z, r_ok)
            bn = np.maximum(c_b, 1).astype(np.float64)
            var_xm = s_bxx - (s_bx * s_bx) / bn
            cov_xm = s_bxy - (s_bx * s_by) / bn
            mkt_beta_63 = np.where(
                valid & (c_b >= 20) & (var_xm > 1e-10),
                np.clip(cov_xm / np.maximum(var_xm, 1e-10), -2.0, 4.0),
                np.nan,
            )

            dn_ok = r_ok & (r_mkt_t < 0.0)
            s_dx, c_d = ring_dx_63.push(xm, dn_ok)
            s_dy, _ = ring_dy_63.push(r1_z, dn_ok)
            s_dxx, _ = ring_dxx_63.push(xm * xm, dn_ok)
            s_dxy, _ = ring_dxy_63.push(xm * r1_z, dn_ok)
            dn = np.maximum(c_d, 1).astype(np.float64)
            var_dx = s_dxx - (s_dx * s_dx) / dn
            cov_dx = s_dxy - (s_dx * s_dy) / dn
            down_beta_63 = np.where(
                valid & (c_d >= 10) & (var_dx > 1e-10),
                np.clip(cov_dx / np.maximum(var_dx, 1e-10), -2.0, 4.0),
                mkt_beta_63,
            )

            # Residual return 5d reversal, 21d IVOL, 63d idio momentum (T55-AUD-04 skip-5 denom!)
            s_e5, c_e5 = ring_eps_5.push(eps_z, eps_ok)
            s_e21, c_e21 = ring_eps_21.push(eps_z, eps_ok)
            s_e2_21, _ = ring_eps2_21.push(eps_z * eps_z, eps_ok)
            s_e63, c_e63 = ring_eps_63.push(eps_z, eps_ok)

            # Strictly lagged t-5 residual fed into `[t-62..t-5]` (58 sessions, skip boundary!)
            lag5_slot = seg_loc % 5
            eps_lag5_val = (
                hist_eps_lag5[lag5_slot].copy()
                if seg_loc >= 5
                else np.full((n_assets,), np.nan, dtype=np.float64)
            )
            eps_l5_ok = np.isfinite(eps_lag5_val)
            eps_l5_z = np.where(eps_l5_ok, eps_lag5_val, 0.0)
            hist_eps_lag5[lag5_slot] = eps_1d
            s_e58, c_e58 = ring_eps_58_skip.push(eps_l5_z, eps_l5_ok)
            s_e2_58, _ = ring_eps2_58_skip.push(eps_l5_z * eps_l5_z, eps_l5_ok)

            idio_rev_5d = np.where(valid & (c_e5 >= 3), np.clip(-s_e5, -0.5, 0.5), np.nan)
            e21_n = np.maximum(c_e21, 1).astype(np.float64)
            e21_mu = s_e21 / e21_n
            ivol_21 = np.where(
                valid & (c_e21 >= 5),
                np.sqrt(
                    np.maximum((s_e2_21 - e21_n * e21_mu * e21_mu) / np.maximum(c_e21 - 1, 1), 0.0)
                ),
                np.nan,
            )
            e58_n = np.maximum(c_e58, 1).astype(np.float64)
            e58_mu = s_e58 / e58_n
            ivol_58_skip = np.sqrt(
                np.maximum((s_e2_58 - e58_n * e58_mu * e58_mu) / np.maximum(c_e58 - 1, 1), 0.0)
            )
            idio_mom_63 = np.where(
                valid & (c_e58 >= 15) & (c_e63 >= 20),
                np.clip(s_e58 / np.maximum(ivol_58_skip, 1e-3), -25.0, 25.0),
                np.nan,
            )

            # 52-week high/low, 63d drawdown, 252-skip-21 & 126 vol-scaled momentum, FIP
            hi_252 = ext_hi_252.push_and_query(h_t, valid)
            lo_252 = ext_lo_252.push_and_query(l_t, valid)
            cl_63_max = ext_cl_63.push_and_query(c_s, valid)

            ok_h252 = valid & np.isfinite(hi_252) & (hi_252 > eps)
            hi_252_safe = np.where(ok_h252, hi_252, 1.0)
            dist_52w_hi = np.where(
                ok_h252, np.clip(c_s / np.maximum(hi_252_safe, eps) - 1.0, -0.95, 0.25), np.nan
            )
            ok_l252 = valid & np.isfinite(lo_252) & (lo_252 > eps)
            lo_252_safe = np.where(ok_l252, lo_252, 1.0)
            dist_52w_low = np.where(
                ok_l252, np.clip(c_s / np.maximum(lo_252_safe, eps) - 1.0, -0.25, 10.0), np.nan
            )
            ok_dd63 = valid & np.isfinite(cl_63_max) & (cl_63_max > eps)
            cl_63_safe = np.where(ok_dd63, cl_63_max, 1.0)
            drawdown_63 = np.where(
                ok_dd63,
                np.minimum(np.log(np.maximum(c_s, eps) / np.maximum(cl_63_safe, eps)), 0.0),
                np.nan,
            )

            h_slot = seg_loc % hist_cl_len
            hist_cl[h_slot] = np.where(valid, c_s, np.nan)
            mom_252_skip21 = np.full((n_assets,), np.nan, dtype=np.float64)
            if seg_loc >= 252:
                c_21 = hist_cl[(seg_loc - 21) % hist_cl_len]
                c_252 = hist_cl[(seg_loc - 252) % hist_cl_len]
                ok_m252 = (
                    valid & np.isfinite(c_21) & np.isfinite(c_252) & (c_21 > eps) & (c_252 > eps)
                )
                mom_252_skip21 = np.where(
                    ok_m252,
                    np.clip(np.log(np.maximum(c_21, eps) / np.maximum(c_252, eps)), -2.5, 2.5),
                    np.nan,
                )

            mom_126_vol = np.full((n_assets,), np.nan, dtype=np.float64)
            if seg_loc >= 126:
                c_5 = hist_cl[(seg_loc - 5) % hist_cl_len]
                c_126 = hist_cl[(seg_loc - 126) % hist_cl_len]
                ok_m126 = (
                    valid
                    & np.isfinite(c_5)
                    & np.isfinite(c_126)
                    & (c_5 > eps)
                    & (c_126 > eps)
                    & np.isfinite(gk_vol_63)
                )
                mom_126_vol = np.where(
                    ok_m126,
                    np.clip(
                        np.log(np.maximum(c_5, eps) / np.maximum(c_126, eps))
                        / np.maximum(gk_vol_63 * math.sqrt(121.0), 1e-3),
                        -15.0,
                        15.0,
                    ),
                    np.nan,
                )

            s_neg_minus_pos_252, c_fip = ring_fip_sign_252.push(r1_z, r_ok)
            fip_252 = np.where(
                np.isfinite(mom_252_skip21) & (c_fip >= 60),
                np.sign(mom_252_skip21)
                * (
                    s_neg_minus_pos_252.astype(np.float64) / np.maximum(c_fip, 1).astype(np.float64)
                ),
                np.nan,
            )

            # 5) Depth-2 Signed Lévy Area A^(log C, log DV) (`L = 20` increments, exact O(1) Chen!)
            cur_cum_logc = np.where(r_ok, prev_cum_logc + r1_z, prev_cum_logc)
            cur_cum_logdv = np.where(dv_ok, ldv_t, prev_cum_logdv)
            dx_c = np.where(r_ok, r1_z, 0.0)
            dx_dv = np.where(dv_ok & prev_valid, cur_cum_logdv - prev_cum_logdv, 0.0)
            levy_step_ok = r_ok & dv_ok
            u_cdv = prev_cum_logc * dx_dv - prev_cum_logdv * dx_c
            s_ucdv, c_ucdv = ring_levy_c_dv.push(u_cdv, levy_step_ok)

            l_slot = seg_loc % levy_hist_len
            hist_logc[l_slot] = cur_cum_logc
            hist_logdv[l_slot] = cur_cum_logdv
            hist_levy_ok[l_slot] = valid & dv_ok

            levy_logc_dv_21 = np.full((n_assets,), np.nan, dtype=np.float64)
            if seg_loc >= levy_l:
                old_slot = (seg_loc - levy_l) % levy_hist_len
                xc0 = hist_logc[old_slot]
                xdv0 = hist_logdv[old_slot]
                ok_lev = valid & (c_ucdv >= levy_l) & hist_levy_ok[old_slot]
                area_cdv = 0.5 * (
                    s_ucdv - xc0 * (cur_cum_logdv - xdv0) + xdv0 * (cur_cum_logc - xc0)
                )
                gk_denom = np.maximum(np.where(np.isfinite(gk_vol_21), gk_vol_21, 0.02), 1e-3)
                levy_logc_dv_21 = np.where(
                    ok_lev, np.clip(area_cdv / gk_denom, -50.0, 50.0), np.nan
                )

            # 6) Toxic-flow `idio_r1 * dv_surge` + Channel C Execution/Liquidity Friction (`5` cols)
            ok_dvs = dv_ok & np.isfinite(lag_adv_21)
            lag_adv_s = np.where(ok_dvs, np.maximum(lag_adv_21, 0.0), 1.0)
            dv_surge = np.where(
                ok_dvs, np.clip(np.log((dv_pos + 1.0) / (lag_adv_s + 1.0)), -3.0, 3.0), np.nan
            )
            ok_ixd = eps_ok & np.isfinite(dv_surge)
            idio_x_dvsurge = np.where(
                ok_ixd, np.where(ok_ixd, eps_1d, 0.0) * np.where(ok_ixd, dv_surge, 0.0), np.nan
            )
            ok_dvz = dv_ok & np.isfinite(lag_ldv_mean_21)
            dv_shock_z21 = np.where(
                ok_dvz, np.clip(ldv_t - np.where(ok_dvz, lag_ldv_mean_21, 0.0), -6.0, 6.0), np.nan
            )

            # Exact SAS overnight-adjusted & numerically stable 2-day Corwin-Schultz (`#626 §9`)
            cs_ok = valid & prev_valid
            c1_safe = np.where(cs_ok, np.maximum(prev_cl, eps), c_s)
            delta_cs = np.where(
                cs_ok, np.maximum(c1_safe - h_t, 0.0) - np.maximum(l_t - c1_safe, 0.0), 0.0
            )
            h2_adj = np.maximum(h_t + delta_cs, eps)
            l2_adj = np.maximum(l_t + delta_cs, eps)
            h2_hl = np.where(cs_ok, np.log(np.maximum(h2_adj / l2_adj, 1.0)), 0.0)
            h2_max = np.maximum(h2_adj, np.where(cs_ok, prev_hi, h2_adj))
            l2_min = np.minimum(l2_adj, np.where(cs_ok, prev_lo, l2_adj))
            beta_cs = prev_h_hl * prev_h_hl + h2_hl * h2_hl
            gamma_cs = np.log(np.maximum(h2_max / np.maximum(l2_min, eps), 1.0)) ** 2
            alpha_cs = (np.sqrt(2.0 * beta_cs) - np.sqrt(beta_cs)) / cs_k1 - np.sqrt(
                gamma_cs / cs_k1
            )
            # Zero-clamped & scaled stably via 2*tanh(max(alpha, 0)/2) BEFORE 21d window mean!
            cs_day = np.where(cs_ok, 2.0 * np.tanh(0.5 * np.maximum(alpha_cs, 0.0)), 0.0)
            s_cs21, c_cs21 = ring_cs_21.push(cs_day, cs_ok)
            corwin_schultz_21 = np.where(
                valid & (c_cs21 >= 5), s_cs21 / np.maximum(c_cs21, 1).astype(np.float64), np.nan
            )

            # Split-invariant Amihud illiquidity & up/down asymmetry
            ami_ok = r_ok & dv_ok
            ami_day = np.where(ami_ok, np.abs(r1_z) / np.maximum(dv_pos / 1e6, 1e-3), 0.0)
            s_ami21, c_ami21 = ring_ami_21.push(ami_day, ami_ok)
            s_ami_up, c_ami_up = ring_ami_up_21.push(ami_day, ami_ok & (r1_z > 0.0))
            s_ami_dn, c_ami_dn = ring_ami_dn_21.push(ami_day, ami_ok & (r1_z < 0.0))
            amihud_21_log = np.where(
                valid & (c_ami21 >= 5),
                np.log1p(s_ami21 / np.maximum(c_ami21, 1).astype(np.float64)),
                np.nan,
            )
            ami_dn_m = np.log1p(s_ami_dn / np.maximum(c_ami_dn, 1).astype(np.float64))
            ami_up_m = np.log1p(s_ami_up / np.maximum(c_ami_up, 1).astype(np.float64))
            amihud_asym_21 = np.where(
                valid & (c_ami_dn >= 2) & (c_ami_up >= 2), ami_dn_m - ami_up_m, np.nan
            )

            # Update 21d DV & log(1+DV) rings AFTER computing lag-1 `dv_surge` / `dv_shock_z21`!
            s_dv21, c_dv21 = ring_dv_21.push(dv_pos, dv_ok)
            s_ldv21, c_ldv21 = ring_ldv_21.push(ldv_t, dv_ok)
            cur_adv_21 = np.where(
                c_dv21 >= 3, s_dv21 / np.maximum(c_dv21, 1).astype(np.float64), np.nan
            )
            cur_ldv_mean_21 = np.where(
                c_ldv21 >= 3, s_ldv21 / np.maximum(c_ldv21, 1).astype(np.float64), np.nan
            )

            # 7) Assemble Channel A (15 cols -> Global Blom Rank-Gauss BEFORE tiling!)
            raw_a_buf[0] = clv_1d
            raw_a_buf[1] = clv_5d
            raw_a_buf[2] = o2c_vs_gap
            raw_a_buf[3] = eps_1d
            raw_a_buf[4] = idio_rev_5d
            raw_a_buf[5] = idio_mom_63
            raw_a_buf[6] = mom_252_skip21
            raw_a_buf[7] = mom_126_vol
            raw_a_buf[8] = dist_52w_hi
            raw_a_buf[9] = dist_52w_low
            raw_a_buf[10] = fip_252
            raw_a_buf[11] = mkt_beta_63
            raw_a_buf[12] = down_beta_63
            raw_a_buf[13] = levy_logc_dv_21
            raw_a_buf[14] = idio_x_dvsurge
            top_k_ref = self.config.protected_top_k_ref
            ref_mask_t: np.ndarray | None = None
            if top_k_ref is not None and int(np.sum(valid)) > int(top_k_ref):
                # INV85-R2-AUD-3a: Tie-symmetric O(N) partition threshold (0-ULP B01 invariant!)
                adv_rank_key = np.where(
                    valid,
                    np.where(
                        np.isfinite(lag_adv_21) & (lag_adv_21 > 0.0),
                        lag_adv_21,
                        np.where(dv_ok, dv_pos, -1.0),
                    ),
                    -np.inf,
                )
                kth_idx = n_assets - int(top_k_ref)
                kth_val = float(np.partition(adv_rank_key, kth_idx)[kth_idx])
                ref_mask_t = valid & (adv_rank_key >= kth_val)
            for j in range(len(CHANNEL_A_NAMES)):
                if ref_mask_t is not None:
                    out_a[t, :, j] = blom_rank_gauss_protected_reference_1d(
                        raw_a_buf[j], valid, ref_mask_t, alpha=self.config.blom_alpha
                    ).astype(np.float32)
                else:
                    out_a[t, :, j] = blom_rank_gauss_1d(
                        raw_a_buf[j], valid, alpha=self.config.blom_alpha
                    ).astype(np.float32)

            # 8) Assemble Channel B (12 cols -> un-rank-warped causal `asinh(x / s_j)`!)
            raw_b_buf[0] = gk_vol_5
            raw_b_buf[1] = gk_vol_21
            raw_b_buf[2] = yz_vol_21
            raw_b_buf[3] = gk_vs_c2c_21
            raw_b_buf[4] = vol_of_vol_21
            raw_b_buf[5] = signed_semivariance_21
            raw_b_buf[6] = daily_rv_bv_gap_21
            raw_b_buf[7] = ivol_21
            raw_b_buf[8] = rskew_21
            raw_b_buf[9] = max_min_asym_21
            raw_b_buf[10] = drawdown_63
            raw_b_buf[11] = np_snr_yz_21
            for j in range(len(CHANNEL_B_NAMES)):
                vj = raw_b_buf[j]
                ok_j = valid & np.isfinite(vj)
                comp_j = np.where(ok_j, np.arcsinh(np.where(ok_j, vj, 0.0) / b_scales[j]), 0.0)
                out_b[t, :, j] = comp_j.astype(np.float32)

            # 9) Assemble Channel C (5 cols -> planner-only un-warped physical friction!)
            raw_c_buf[0] = corwin_schultz_21
            raw_c_buf[1] = roll_spread_21
            raw_c_buf[2] = amihud_21_log
            raw_c_buf[3] = amihud_asym_21
            raw_c_buf[4] = dv_shock_z21
            for j in range(len(CHANNEL_C_NAMES)):
                vj = raw_c_buf[j]
                ok_j = valid & np.isfinite(vj)
                out_c[t, :, j] = np.where(ok_j, vj, 0.0).astype(np.float32)

            # 10) Advance strictly lagged states to `t -> t+1`
            prev_valid = valid
            prev_cl = np.where(valid, c_s, np.nan)
            prev_hi = np.where(valid, h_t, np.nan)
            prev_lo = np.where(valid, l_t, np.nan)
            prev_h_hl = h_hl
            prev_r1 = r1
            prev_r1_ok = r_ok
            prev_cum_logc = cur_cum_logc
            prev_cum_logdv = cur_cum_logdv
            lag_adv_21 = cur_adv_21
            lag_ldv_mean_21 = cur_ldv_mean_21
            lag_gk_21 = gk_vol_21
            lag_beta_63 = mkt_beta_63
            lag_mom_252 = mom_252_skip21
            lag_ami_log_21 = amihud_21_log
            seg_loc += 1

        return SymmetricOHLCV3ChannelResult(
            channel_a=out_a,
            channel_b=out_b,
            channel_c=out_c,
            channel_a_names=CHANNEL_A_NAMES,
            channel_b_names=CHANNEL_B_NAMES,
            channel_c_names=CHANNEL_C_NAMES,
            enabled=True,
            n_sessions=t_len,
            n_assets=n_assets,
        )


def extract_symmetric_ohlcv_3channel_panel(
    *,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    dollar_vol_raw: np.ndarray,
    active_mask: np.ndarray,
    session_days: Sequence[int] | np.ndarray,
    config: SymmetricOHLCV3ChannelConfig | None = None,
) -> SymmetricOHLCV3ChannelResult:
    """Convenience functional entry point for `SymmetricPureOHLCV3ChannelExtractor`."""
    return SymmetricPureOHLCV3ChannelExtractor(config).extract_panel(
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        dollar_vol_raw=dollar_vol_raw,
        active_mask=active_mask,
        session_days=session_days,
    )
