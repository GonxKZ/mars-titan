"""Dataset V14 Track 2 — 74-channel GPU/CPU-vectorized TA, Statistical/Risk & Factor block.

Produces the strictly causal ``ta_stat_factor_v14`` per-asset feature block (74 orthogonal
channels, IEEE FP32 features + explicit ``uint8`` 0/1 masks, zero overlap with ``physics_v4``
or ``quant34_v2`` / ``quant40``):

* **Sub-block A (0..24, 25 channels) — Technical Indicators** (split-invariant):
  Wilder ``ADX(14)``, ``+DI(14)``, ``-DI(14)``, ``DI_diff(14)``; split-invariant relative-dollar-vol
  ``OBV`` 21d slope & 63d z-score; ``MFI(14)``, ``MFI(28)``; ``CMF(20)``; Stochastic ``%K(14)``,
  ``%D(14,3)``, ``%K-%D``; Williams ``%R(14)``, ``%R(28)``; ``CCI(20)``; **strictly causal**
  Ichimoku (active cloud strictly shifted backward from ``t - 26``, zero forward shift!);
  ``Aroon_Up(25)``, ``Aroon_Down(25)``, ``Aroon_Osc(25)``; ``ROC(5)``, ``ROC(63)``, ``TRIX(15)``.
* **Sub-block B (25..51, 27 channels) — Statistical, Tail-Risk & 63d Range-Vol Estimators**:
  Causal rolling empirical ``VaR(95%)`` (21d/63d/252d), ``VaR(99%)`` (63d/252d), ``CVaR(95%)``
  (21d/63d/252d), ``CVaR(99%)`` (252d); Cornish-Fisher ``VaR(99%, 63d)``; Tail Ratio 63d;
  Omega Ratio 63d; Calmar 252d; Ulcer Index 63d; Max Drawdown 63d & 252d; Time-Under-Water 252d;
  Return Autocorrelation ``ACF(1, 63d)``, ``ACF(5, 63d)``, ``ACF(21, 126d)``; fixed non-zero
  Lo-MacKinlay Variance Ratio ``VR(q=5, 63d)``; 63d OHLC volatility & jump estimators
  (Parkinson, Garman-Klass, Rogers-Satchell, Yang-Zhang, Bipower Variation, Jump Ratio).
* **Sub-block C (52..73, 22 channels) — Factor Investing & Cross-Sectional Factor Models**:
  6 PIT equity carry & valuation yields (``div_yield_12m``, ``shareholder_yield_12m``,
  ``earnings_yield_ep``, ``book_to_market_bp``, ``sales_to_price_sp``, ``cashflow_yield_cfp``);
  10 causal 252d ridge-regularized FF6 exposures & out-of-sample residual alpha/risk channels
  (``beta_{mkt,smb,hml,rmw,cma,umd}_252d``, ``alpha_ff6_63d``, ``resid_mom_12_1``,
  ``idiovol_63d``, ``idioskew_63d``); 2 PIT Quality/Investment composites (``qmj_composite_pit``,
  ``q_investment_pit``); 4 sector-neutral cross-sectional ranks (``mom_12_1``, ``bab_vol``,
  ``idiovol``, ``rev_21d``).

Hard invariants (fail-closed):
* Strict IEEE FP32 output (FP64 internal accumulation inside ``autocast(enabled=False)``).
* Strict causality: output at session ``t`` reads ONLY observations ``<= t`` (``0.0`` future diff).
* Strict ``< 2024-01-01`` (``day_int < 19723``) seal; ``holdout_2024`` paths are refused.
* Zero NaN/Inf; exact ``0.0`` wherever ``mask == 0``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    assert_pre2024_days,
    refuse_sealed_path,
)
from mars_titan.data.csr_block_v14 import (
    finalize_csr_feature_block,
    pack_mask_bits,
)

__all__ = [
    "CARRY_VALUATION_KEYS",
    "FACTOR_MODEL_NAMES",
    "PRE_2024_EPOCH_DAY",
    "STAT_RISK_NAMES",
    "TA_INDICATOR_NAMES",
    "TA_STAT_FACTOR_DIM",
    "TA_STAT_FACTOR_NAMES",
    "build_causal_panel_factors_6",
    "compute_ta_stat_factor_v14",
    "materialize_ta_stat_factor_csr_v14",
]

TA_INDICATOR_NAMES: tuple[str, ...] = (
    # Wilder ADX / DI (4)
    "ta_adx_14",
    "ta_plus_di_14",
    "ta_minus_di_14",
    "ta_di_diff_14",
    # Split-invariant OBV (2)
    "ta_obv_slope_21",
    "ta_obv_zscore_63",
    # Money Flow (3)
    "ta_mfi_14",
    "ta_mfi_28",
    "ta_cmf_20",
    # Stochastic Oscillator (3)
    "ta_stoch_k_14",
    "ta_stoch_d_14_3",
    "ta_stoch_kd_spread",
    # Williams %R (2)
    "ta_williams_r_14",
    "ta_williams_r_28",
    # CCI (1)
    "ta_cci_20",
    # Strictly Causal Ichimoku (4, cloud strictly lagged by t-26)
    "ta_ichi_price_vs_tenkan",
    "ta_ichi_tenkan_kijun_spread",
    "ta_ichi_price_vs_cloud_mid",
    "ta_ichi_cloud_thickness_signed",
    # Aroon (3)
    "ta_aroon_up_25",
    "ta_aroon_down_25",
    "ta_aroon_osc_25",
    # ROC & TRIX (3)
    "ta_roc_5",
    "ta_roc_63",
    "ta_trix_15",
)

STAT_RISK_NAMES: tuple[str, ...] = (
    # Empirical VaR & CVaR (9)
    "stat_var95_21d",
    "stat_var95_63d",
    "stat_var95_252d",
    "stat_var99_63d",
    "stat_var99_252d",
    "stat_cvar95_21d",
    "stat_cvar95_63d",
    "stat_cvar95_252d",
    "stat_cvar99_252d",
    # Tail & Drawdown Risk Ratios (8)
    "stat_cf_var99_63d",
    "stat_tail_ratio_63d",
    "stat_omega_ratio_63d",
    "stat_calmar_252d",
    "stat_ulcer_index_63d",
    "stat_max_dd_63d",
    "stat_max_dd_252d",
    "stat_time_under_water_252d",
    # Serial Dependence & Variance Ratio (4)
    "stat_autocorr_1_63d",
    "stat_autocorr_5_63d",
    "stat_autocorr_21_126d",
    "stat_vr_q5_63d",
    # 63d OHLC Range-Volatility & Jump Estimators (6)
    "stat_vol_parkinson_63d",
    "stat_vol_garman_klass_63d",
    "stat_vol_rogers_satchell_63d",
    "stat_vol_yang_zhang_63d",
    "stat_bipower_var_63d",
    "stat_jump_ratio_63d",
)

CARRY_VALUATION_KEYS: tuple[str, ...] = (
    "div_yield_12m",
    "shareholder_yield_12m",
    "earnings_yield_ep",
    "book_to_market_bp",
    "sales_to_price_sp",
    "cashflow_yield_cfp",
)

FACTOR_MODEL_NAMES: tuple[str, ...] = (
    # 6 Equity Carry & Valuation Yields
    "fac_div_yield_12m",
    "fac_shareholder_yield_12m",
    "fac_earnings_yield_ep",
    "fac_book_to_market_bp",
    "fac_sales_to_price_sp",
    "fac_cashflow_yield_cfp",
    # 10 Multi-Factor Exposure & Out-of-Sample Residual Alpha/Risk
    "fac_beta_mkt_252d",
    "fac_beta_smb_252d",
    "fac_beta_hml_252d",
    "fac_beta_rmw_252d",
    "fac_beta_cma_252d",
    "fac_beta_umd_252d",
    "fac_alpha_ff6_63d",
    "fac_resid_mom_12_1",
    "fac_idiovol_63d",
    "fac_idioskew_63d",
    # 2 Quality / Investment Composite Factors
    "fac_qmj_composite_pit",
    "fac_q_investment_pit",
    # 4 Sector-Neutral Cross-Sectional Factor Ranks
    "fac_sn_rank_mom_12_1",
    "fac_sn_rank_bab_vol",
    "fac_sn_rank_idiovol",
    "fac_sn_rank_rev_21d",
)

TA_STAT_FACTOR_NAMES: tuple[str, ...] = (
    *TA_INDICATOR_NAMES,
    *STAT_RISK_NAMES,
    *FACTOR_MODEL_NAMES,
)
TA_STAT_FACTOR_DIM: int = len(TA_STAT_FACTOR_NAMES)

if len(TA_INDICATOR_NAMES) != 25:
    raise AssertionError(f"Expected 25 TA channels, got {len(TA_INDICATOR_NAMES)}")
if len(STAT_RISK_NAMES) != 27:
    raise AssertionError(f"Expected 27 Stat/Risk channels, got {len(STAT_RISK_NAMES)}")
if len(FACTOR_MODEL_NAMES) != 22:
    raise AssertionError(f"Expected 22 Factor channels, got {len(FACTOR_MODEL_NAMES)}")
if TA_STAT_FACTOR_DIM != 74:
    raise AssertionError(f"Expected 74 total channels, got {TA_STAT_FACTOR_DIM}")

_IDX: dict[str, int] = {name: i for i, name in enumerate(TA_STAT_FACTOR_NAMES)}
_SQRT_252: float = math.sqrt(252.0)
_FOUR_LN2: float = 4.0 * math.log(2.0)
_GK_COEFF: float = 2.0 * math.log(2.0) - 1.0
_HALF_PI: float = math.pi / 2.0
_Z_99: float = -2.3263478740408408  # Phi^{-1}(0.01)


def _autocast_off(device: torch.device) -> Any:
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _to_f64_tensor(
    arr: np.ndarray | torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device=device, dtype=torch.float64)
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float64)).to(device=device)


# ---------------------------------------------------------------------------
# Strictly causal rolling primitives (FP64 internal, exact gap handling)
# ---------------------------------------------------------------------------


def _rolling_sum_cnt(
    x: torch.Tensor,
    ok: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal trailing sum & valid count over ``[max(0, t-W+1) .. t]``."""
    t_len = int(x.shape[0])
    w = int(window)
    clean = torch.where(ok, x, torch.zeros_like(x))
    cs_x = torch.cumsum(clean, dim=0)
    cs_c = torch.cumsum(ok.to(dtype=torch.int64), dim=0)
    if t_len > w:
        win_x = cs_x.clone()
        win_c = cs_c.clone()
        win_x[w:] = cs_x[w:] - cs_x[:-w]
        win_c[w:] = cs_c[w:] - cs_c[:-w]
        return win_x, win_c
    return cs_x, cs_c


def _causal_unfold_2d(
    x: torch.Tensor,
    window: int,
    pad_value: float = 0.0,
) -> torch.Tensor:
    """Pad top by ``window - 1`` and unfold along time -> ``[T, N, window]`` strictly ``<= t``."""
    w = int(window)
    t_len, n_a = int(x.shape[0]), int(x.shape[1])
    if t_len == 0:
        return x.new_empty((0, n_a, w))
    if w <= 1:
        return x.unsqueeze(-1)
    pad = x.new_full((w - 1, n_a), pad_value)
    cat = torch.cat((pad, x), dim=0)
    return cat.unfold(0, w, 1)


def _causal_unfold_bool(ok: torch.Tensor, window: int) -> torch.Tensor:
    w = int(window)
    t_len, n_a = int(ok.shape[0]), int(ok.shape[1])
    if t_len == 0:
        return ok.new_empty((0, n_a, w))
    if w <= 1:
        return ok.unsqueeze(-1)
    pad = torch.zeros((w - 1, n_a), dtype=torch.bool, device=ok.device)
    return torch.cat((pad, ok), dim=0).unfold(0, w, 1)


def _masked_ema_scan(
    x: torch.Tensor,
    ok: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal masked EMA: freezes state on invalid bars, starts at first valid bar.

    Returns ``(ema [T, N], obs_count [T, N])`` where ``obs_count`` is cumulative valid bars.
    """
    t_len, n_a = int(x.shape[0]), int(x.shape[1])
    out = torch.zeros((t_len, n_a), dtype=torch.float64, device=x.device)
    cnt_out = torch.zeros((t_len, n_a), dtype=torch.int64, device=x.device)
    if t_len == 0 or n_a == 0:
        return out, cnt_out
    state = torch.zeros((n_a,), dtype=torch.float64, device=x.device)
    seen = torch.zeros((n_a,), dtype=torch.int64, device=x.device)
    one_minus = 1.0 - float(alpha)
    a_f = float(alpha)
    clean_x = torch.where(ok, x, torch.zeros_like(x))
    for t in range(t_len):
        v = ok[t]
        xt = clean_x[t]
        first = v & (seen == 0)
        upd = v & (seen > 0)
        state = torch.where(first, xt, torch.where(upd, one_minus * state + a_f * xt, state))
        seen = seen + v.to(dtype=torch.int64)
        out[t] = state
        cnt_out[t] = seen
    return out, cnt_out


def _prev_valid_value(x: torch.Tensor, ok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(prev_val [T, N], has_prev [T, N])`` using the most recent valid bar ``< t``."""
    t_len, n_a = int(x.shape[0]), int(x.shape[1])
    prev_val = torch.zeros((t_len, n_a), dtype=torch.float64, device=x.device)
    has_prev = torch.zeros((t_len, n_a), dtype=torch.bool, device=x.device)
    if t_len == 0 or n_a == 0:
        return prev_val, has_prev
    last_v = torch.zeros((n_a,), dtype=torch.float64, device=x.device)
    has_v = torch.zeros((n_a,), dtype=torch.bool, device=x.device)
    clean_x = torch.where(ok, x, torch.zeros_like(x))
    for t in range(t_len):
        prev_val[t] = last_v
        has_prev[t] = has_v
        vt = ok[t]
        last_v = torch.where(vt, clean_x[t], last_v)
        has_v = has_v | vt
    return prev_val, has_prev


def _rolling_var_cmean(
    x: torch.Tensor,
    ok: torch.Tensor,
    window: int,
    min_obs: int,
    *,
    ddof: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Numerically exact causal rolling ``(mean, var, valid_mask)`` via unfolded windows."""
    win_x = _causal_unfold_2d(torch.where(ok, x, torch.zeros_like(x)), window, 0.0)
    win_ok = _causal_unfold_bool(ok, window)
    cnt = win_ok.sum(dim=-1)
    denom = cnt.clamp(min=1).to(dtype=torch.float64)
    mean = win_x.sum(dim=-1) / denom
    diff = torch.where(win_ok, win_x - mean.unsqueeze(-1), torch.zeros_like(win_x))
    v_denom = (cnt - int(ddof)).clamp(min=1).to(dtype=torch.float64)
    var = (diff * diff).sum(dim=-1) / v_denom
    valid = ok & (cnt >= int(min_obs))
    return mean, var, valid


def _rolling_moments_4(
    x: torch.Tensor,
    ok: torch.Tensor,
    window: int,
    min_obs: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Causal rolling ``(mean, std, skew, excess_kurt, valid_mask)`` in FP64."""
    win_x = _causal_unfold_2d(torch.where(ok, x, torch.zeros_like(x)), window, 0.0)
    win_ok = _causal_unfold_bool(ok, window)
    cnt = win_ok.sum(dim=-1)
    denom = cnt.clamp(min=1).to(dtype=torch.float64)
    mean = win_x.sum(dim=-1) / denom
    diff = torch.where(win_ok, win_x - mean.unsqueeze(-1), torch.zeros_like(win_x))
    m2 = (diff * diff).sum(dim=-1) / denom
    m3 = (diff * diff * diff).sum(dim=-1) / denom
    m4 = (diff * diff * diff * diff).sum(dim=-1) / denom
    v_unb = (diff * diff).sum(dim=-1) / (cnt - 1).clamp(min=1).to(dtype=torch.float64)
    std = torch.sqrt(v_unb.clamp(min=0.0))
    pos_var = m2 > 1e-18
    safe_m2 = torch.where(pos_var, m2, torch.ones_like(m2))
    skew = torch.where(pos_var, m3 / (safe_m2 * torch.sqrt(safe_m2)), torch.zeros_like(m2))
    ex_kurt = torch.where(pos_var, m4 / (safe_m2 * safe_m2) - 3.0, torch.zeros_like(m2))
    valid = ok & (cnt >= int(min_obs))
    return mean, std, skew, ex_kurt, valid


def _rolling_autocorr(
    r: torch.Tensor,
    ok: torch.Tensor,
    lag: int,
    window: int,
    min_obs: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal rolling lag-``k`` return autocorrelation in ``[-1, 1]``."""
    t_len, n_a = int(r.shape[0]), int(r.shape[1])
    k = int(lag)
    if t_len <= k:
        z = torch.zeros((t_len, n_a), dtype=torch.float64, device=r.device)
        return z, torch.zeros((t_len, n_a), dtype=torch.bool, device=r.device)
    r_lag = torch.zeros_like(r)
    ok_lag = torch.zeros_like(ok)
    r_lag[k:] = r[:-k]
    ok_lag[k:] = ok[:-k]
    pair_ok = ok & ok_lag

    wx = _causal_unfold_2d(torch.where(pair_ok, r, torch.zeros_like(r)), window, 0.0)
    wy = _causal_unfold_2d(torch.where(pair_ok, r_lag, torch.zeros_like(r_lag)), window, 0.0)
    wok = _causal_unfold_bool(pair_ok, window)
    cnt = wok.sum(dim=-1)
    denom = cnt.clamp(min=1).to(dtype=torch.float64)
    mx = wx.sum(dim=-1) / denom
    my = wy.sum(dim=-1) / denom
    dx = torch.where(wok, wx - mx.unsqueeze(-1), torch.zeros_like(wx))
    dy = torch.where(wok, wy - my.unsqueeze(-1), torch.zeros_like(wy))
    cov = (dx * dy).sum(dim=-1)
    vx = (dx * dx).sum(dim=-1)
    vy = (dy * dy).sum(dim=-1)
    den = torch.sqrt((vx * vy).clamp(min=0.0))
    acf = torch.where(den > 1e-18, cov / torch.where(den > 1e-18, den, torch.ones_like(den)), 0.0)
    acf = acf.clamp(-1.0, 1.0)
    valid = ok & (cnt >= int(min_obs))
    return acf, valid


def _rolling_var_cvar(
    r: torch.Tensor,
    ok: torch.Tensor,
    window: int,
    min_obs: int,
    alphas: Sequence[float],
    *,
    time_slab: int = 1024,
) -> tuple[dict[float, torch.Tensor], dict[float, torch.Tensor], torch.Tensor]:
    """Causal rolling empirical ``VaR(alpha)`` & ``CVaR(alpha)`` (positive-loss convention).

    Slabs along the time axis so ``unfold(window)`` + ``torch.sort`` keeps peak memory bounded.
    """
    t_len, n_a = int(r.shape[0]), int(r.shape[1])
    w = int(window)
    vars_out = {
        float(a): torch.zeros((t_len, n_a), dtype=torch.float64, device=r.device) for a in alphas
    }
    cvars_out = {
        float(a): torch.zeros((t_len, n_a), dtype=torch.float64, device=r.device) for a in alphas
    }
    valid_out = torch.zeros((t_len, n_a), dtype=torch.bool, device=r.device)
    if t_len == 0 or n_a == 0:
        return vars_out, cvars_out, valid_out

    sentinel = 1e6  # valid clamped log returns live in [-2, 2], so invalid entries sort last
    r_masked = torch.where(ok, r, torch.full_like(r, sentinel))
    pos_idx = torch.arange(w, dtype=torch.int64, device=r.device).view(1, 1, w)
    step = max(1, int(time_slab))
    for t0 in range(0, t_len, step):
        t1 = min(t_len, t0 + step)
        src0 = max(0, t0 - (w - 1))
        need_pad = (w - 1) - (t0 - src0)
        r_sl = r_masked[src0:t1]
        ok_sl = ok[src0:t1]
        if need_pad > 0:
            r_sl = torch.cat((r.new_full((need_pad, n_a), sentinel), r_sl), dim=0)
            ok_sl = torch.cat(
                (torch.zeros((need_pad, n_a), dtype=torch.bool, device=r.device), ok_sl), dim=0
            )
        win_r = r_sl.unfold(0, w, 1)  # [slab, N, W]
        win_ok = ok_sl.unfold(0, w, 1)
        cnt = win_ok.sum(dim=-1)  # [slab, N]
        valid_sl = ok[t0:t1] & (cnt >= int(min_obs))
        valid_out[t0:t1] = valid_sl
        sorted_r = torch.sort(win_r, dim=-1).values
        in_valid = pos_idx < cnt.unsqueeze(-1)
        cs = torch.cumsum(torch.where(in_valid, sorted_r, torch.zeros_like(sorted_r)), dim=-1)
        cnt_f = cnt.clamp(min=1).to(dtype=torch.float64)
        for a in alphas:
            af = float(a)
            p = af * (cnt_f - 1.0)
            lo = torch.floor(p).clamp(min=0.0, max=float(w - 1)).to(dtype=torch.int64)
            hi = torch.ceil(p).clamp(min=0.0, max=float(w - 1)).to(dtype=torch.int64)
            frac = p - lo.to(dtype=torch.float64)
            v_lo = sorted_r.gather(-1, lo.unsqueeze(-1)).squeeze(-1)
            v_hi = sorted_r.gather(-1, hi.unsqueeze(-1)).squeeze(-1)
            q_val = (1.0 - frac) * v_lo + frac * v_hi
            vars_out[af][t0:t1] = (-q_val).clamp(-1.0, 2.0)

            k_tail = torch.ceil(af * cnt_f).clamp(min=1.0, max=float(w)).to(dtype=torch.int64)
            tail_sum = cs.gather(-1, (k_tail - 1).unsqueeze(-1)).squeeze(-1)
            tail_mean = tail_sum / k_tail.to(dtype=torch.float64)
            cvars_out[af][t0:t1] = (-tail_mean).clamp(-1.0, 2.0)
    return vars_out, cvars_out, valid_out


def _rolling_drawdown_stats(
    close: torch.Tensor,
    ok: torch.Tensor,
    window: int,
    min_obs: int,
    *,
    need_ulcer: bool = False,
    need_tuw: bool = False,
    time_slab: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Exact causal rolling MaxDD, Ulcer Index and Time-Under-Water over ``[t-W+1 .. t]``."""
    t_len, n_a = int(close.shape[0]), int(close.shape[1])
    w = int(window)
    max_dd = torch.zeros((t_len, n_a), dtype=torch.float64, device=close.device)
    ulcer = (
        torch.zeros((t_len, n_a), dtype=torch.float64, device=close.device) if need_ulcer else None
    )
    tuw = torch.zeros((t_len, n_a), dtype=torch.float64, device=close.device) if need_tuw else None
    valid_out = torch.zeros((t_len, n_a), dtype=torch.bool, device=close.device)
    if t_len == 0 or n_a == 0:
        return max_dd, ulcer, tuw, valid_out

    clean_c = torch.where(ok, close, torch.zeros_like(close))
    step = max(1, int(time_slab))
    for t0 in range(0, t_len, step):
        t1 = min(t_len, t0 + step)
        src0 = max(0, t0 - (w - 1))
        need_pad = (w - 1) - (t0 - src0)
        c_sl = clean_c[src0:t1]
        ok_sl = ok[src0:t1]
        if need_pad > 0:
            c_sl = torch.cat(
                (torch.zeros((need_pad, n_a), dtype=torch.float64, device=close.device), c_sl),
                dim=0,
            )
            ok_sl = torch.cat(
                (torch.zeros((need_pad, n_a), dtype=torch.bool, device=close.device), ok_sl), dim=0
            )
        win_c = c_sl.unfold(0, w, 1)  # [slab, N, W]
        win_ok = ok_sl.unfold(0, w, 1)
        cnt = win_ok.sum(dim=-1)
        valid_out[t0:t1] = ok[t0:t1] & (cnt >= int(min_obs))

        cum_peak = torch.cummax(win_c, dim=-1).values
        pos_peak = win_ok & (cum_peak > 0.0)
        safe_peak = torch.where(pos_peak, cum_peak, torch.ones_like(cum_peak))
        dd = torch.where(pos_peak, (cum_peak - win_c) / safe_peak, torch.zeros_like(win_c)).clamp(
            0.0, 1.0
        )
        max_dd[t0:t1] = dd.max(dim=-1).values
        if ulcer is not None:
            denom = cnt.clamp(min=1).to(dtype=torch.float64)
            ulcer[t0:t1] = torch.sqrt(((dd * dd).sum(dim=-1) / denom).clamp(min=0.0))
        if tuw is not None:
            # Fraction of trailing window since the most recent window peak (ties -> most recent).
            flipped = torch.flip(
                torch.where(win_ok, win_c, torch.full_like(win_c, -1.0)), dims=(-1,)
            )
            bars_since_peak = torch.argmax(flipped, dim=-1).to(dtype=torch.float64)
            tuw[t0:t1] = (bars_since_peak / float(max(w - 1, 1))).clamp(0.0, 1.0)
    return max_dd, ulcer, tuw, valid_out


# ---------------------------------------------------------------------------
# Strictly causal 6-factor panel fallback & rolling 252d ridge OLS
# ---------------------------------------------------------------------------


def _causal_ls_factor(
    ret: np.ndarray,
    ret_ok: np.ndarray,
    lagged_score: np.ndarray,
    score_ok: np.ndarray,
    *,
    min_assets: int = 6,
) -> np.ndarray:
    """Strictly causal long-short factor return using ``t-1`` scores applied to ``r_t``."""
    t_len, n_a = ret.shape
    out = np.full((t_len,), np.nan, dtype=np.float64)
    if t_len == 0 or n_a < min_assets:
        return out
    for t in range(1, t_len):
        ok = ret_ok[t] & score_ok[t - 1]
        n_ok = int(ok.sum())
        if n_ok < min_assets:
            continue
        sc = lagged_score[t - 1, ok]
        mu = float(sc.mean())
        dev = sc - mu
        l1 = float(np.abs(dev).sum())
        if l1 <= 1e-12:
            out[t] = 0.0
            continue
        # Normalize long leg = +1, short leg = -1 (sum(|w|) = 2)
        w = 2.0 * dev / l1
        out[t] = float(np.clip(np.dot(w, ret[t, ok]), -0.5, 0.5))
    return out


def build_causal_panel_factors_6(
    close: np.ndarray,
    dollar_vol: np.ndarray,
    *,
    min_assets: int = 6,
) -> np.ndarray:
    """Construct strictly causal ``[T, 6]`` daily factor returns ``[Mkt, SMB, HML, RMW, CMA, UMD]``.

    Every long-short portfolio weight at session ``t`` uses ONLY panel information ``<= t - 1``
    applied to day ``t`` returns, guaranteeing exact ``0.0`` future-mutation leakage.
    """
    c = np.asarray(close, dtype=np.float64)
    dv = np.asarray(dollar_vol, dtype=np.float64)
    t_len, n_a = c.shape
    valid_c = np.isfinite(c) & (c > 0.0)
    ret = np.zeros((t_len, n_a), dtype=np.float64)
    ret_ok = np.zeros((t_len, n_a), dtype=bool)
    if t_len > 1:
        pair = valid_c[1:] & valid_c[:-1]
        safe_c = np.where(valid_c, c, 1.0)
        ret[1:] = np.where(pair, np.clip(np.log(safe_c[1:] / safe_c[:-1]), -2.0, 2.0), 0.0)
        ret_ok[1:] = pair

    factors = np.full((t_len, 6), np.nan, dtype=np.float64)
    # 0: Equal-weight market return at t
    n_ret = ret_ok.sum(axis=1)
    mkt_ok = n_ret >= min_assets
    factors[mkt_ok, 0] = (ret[mkt_ok] * ret_ok[mkt_ok]).sum(axis=1) / n_ret[mkt_ok]

    # Rolling 21d & 63d dollar-volume sums (causal)
    dv_ok = valid_c & np.isfinite(dv) & (dv > 0.0)
    dv_clean = np.where(dv_ok, dv, 0.0)
    cs_dv = np.cumsum(dv_clean, axis=0)
    cs_dvc = np.cumsum(dv_ok.astype(np.int64), axis=0)

    def _rmean(cs_v: np.ndarray, cs_n: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
        ws, wn = cs_v.copy(), cs_n.copy()
        if t_len > w:
            ws[w:] -= cs_v[:-w]
            wn[w:] -= cs_n[:-w]
        return ws / np.maximum(wn, 1), wn >= min(w, 5)

    dv21, dv21_ok = _rmean(cs_dv, cs_dvc, 21)
    dv63, dv63_ok = _rmean(cs_dv, cs_dvc, 63)

    # 1: SMB proxy = -log1p(trailing 21d dollar volume) (small/illiquid minus large/liquid)
    smb_score = -np.log1p(np.maximum(dv21, 0.0))
    factors[:, 1] = _causal_ls_factor(ret, ret_ok, smb_score, dv21_ok, min_assets=min_assets)

    # Trailing log-price returns for HML (long-horizon value/reversal) & UMD (medium momentum)
    log_c = np.where(valid_c, np.log(np.where(valid_c, c, 1.0)), 0.0)
    hml_score = np.zeros((t_len, n_a), dtype=np.float64)
    hml_ok = np.zeros((t_len, n_a), dtype=bool)
    umd_score = np.zeros((t_len, n_a), dtype=np.float64)
    umd_ok = np.zeros((t_len, n_a), dtype=bool)
    for t in range(t_len):
        lb_h = min(t, 126)
        if lb_h >= 21:
            ok_h = valid_c[t] & valid_c[t - lb_h]
            hml_score[t] = np.where(ok_h, -(log_c[t] - log_c[t - lb_h]), 0.0)
            hml_ok[t] = ok_h
        if t >= 26:
            skip = 5 if t < 126 else 21
            lb_u = min(t, 252)
            if lb_u > skip:
                ok_u = valid_c[t - skip] & valid_c[t - lb_u]
                umd_score[t] = np.where(ok_u, log_c[t - skip] - log_c[t - lb_u], 0.0)
                umd_ok[t] = ok_u

    # 2: HML proxy
    factors[:, 2] = _causal_ls_factor(ret, ret_ok, hml_score, hml_ok, min_assets=min_assets)

    # 3: RMW proxy = trailing 63d risk-adjusted return (Sharpe / stability quality)
    cs_r = np.cumsum(np.where(ret_ok, ret, 0.0), axis=0)
    cs_r2 = np.cumsum(np.where(ret_ok, ret * ret, 0.0), axis=0)
    cs_rc = np.cumsum(ret_ok.astype(np.int64), axis=0)
    r63_m, r63_ok = _rmean(cs_r, cs_rc, 63)
    r63_m2, _ = _rmean(cs_r2, cs_rc, 63)
    r63_sd = np.sqrt(np.maximum(r63_m2 - r63_m * r63_m, 0.0))
    rmw_score = r63_m / (r63_sd + 1e-4)
    factors[:, 3] = _causal_ls_factor(ret, ret_ok, rmw_score, r63_ok, min_assets=min_assets)

    # 4: CMA proxy = -log(dv21 / dv63) (conservative liquidity contraction minus expansion)
    cma_ok = dv21_ok & dv63_ok & (dv21 > 0.0) & (dv63 > 0.0)
    cma_score = np.where(
        cma_ok,
        -np.log(np.where(cma_ok, dv21, 1.0) / np.where(cma_ok, dv63, 1.0)),
        0.0,
    )
    factors[:, 4] = _causal_ls_factor(ret, ret_ok, cma_score, cma_ok, min_assets=min_assets)

    # 5: UMD proxy = causal momentum
    factors[:, 5] = _causal_ls_factor(ret, ret_ok, umd_score, umd_ok, min_assets=min_assets)
    return factors


def _rolling_ff6_ridge_ols(
    ret: torch.Tensor,
    ret_ok: torch.Tensor,
    factors: torch.Tensor,
    *,
    window: int = 252,
    min_obs: int = 126,
    ridge_lam: float = 1e-4,
    time_slab: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched FP64 causal rolling 252d ridge OLS ``(F^T F + lam I)^{-1} F^T r`` with intercept.

    Uses exact prefix sums over symmetric design entries ``[1, F_0..F_5]`` -> ``O(T * N)`` time!
    Returns ``(betas [T, N, 6], valid [T, N])``.
    """
    t_len, n_a = int(ret.shape[0]), int(ret.shape[1])
    betas = torch.zeros((t_len, n_a, 6), dtype=torch.float64, device=ret.device)
    valid_out = torch.zeros((t_len, n_a), dtype=torch.bool, device=ret.device)
    if t_len == 0 or n_a == 0:
        return betas, valid_out

    f_ok = torch.isfinite(factors).all(dim=1)  # [T]
    f_clean = torch.where(f_ok.unsqueeze(1), factors, torch.zeros_like(factors))
    # Design matrix X_t = [1.0, F_0, ..., F_5] of width 7
    ones = torch.ones((t_len, 1), dtype=torch.float64, device=ret.device)
    x_mat = torch.cat((ones, f_clean), dim=1)  # [T, 7]
    # 28 upper-triangular entries of X_t X_t^T
    tri_i, tri_j = torch.triu_indices(7, 7, device=ret.device)
    xx_upper = x_mat[:, tri_i] * x_mat[:, tri_j]  # [T, 28]

    obs = ret_ok & f_ok.unsqueeze(1)  # [T, N]
    obs_f = obs.to(dtype=torch.float64)
    r_clean = torch.where(obs, ret, torch.zeros_like(ret))

    # Prefix sums of X^T X upper triangle [T, N, 28] and X^T y [T, N, 7]
    w = int(window)
    cs_xx = torch.cumsum(obs_f.unsqueeze(-1) * xx_upper.unsqueeze(1), dim=0)
    cs_xy = torch.cumsum(r_clean.unsqueeze(-1) * x_mat.unsqueeze(1), dim=0)
    cs_cnt = torch.cumsum(obs.to(dtype=torch.int64), dim=0)

    # Ridge penalty applied ONLY to the 6 factor slopes (tiny 1e-8 stabilizer on intercept)
    eye_pen = torch.diag(
        torch.tensor(
            [1e-8, ridge_lam, ridge_lam, ridge_lam, ridge_lam, ridge_lam, ridge_lam],
            dtype=torch.float64,
            device=ret.device,
        )
    )
    step = max(1, int(time_slab))
    for t0 in range(0, t_len, step):
        t1 = min(t_len, t0 + step)
        s_xx = cs_xx[t0:t1].clone()
        s_xy = cs_xy[t0:t1].clone()
        s_cnt = cs_cnt[t0:t1].clone()
        if t1 > w:
            hi_start = max(t0, w)
            if hi_start < t1:
                off = hi_start - t0
                s_xx[off:] = s_xx[off:] - cs_xx[hi_start - w : t1 - w]
                s_xy[off:] = s_xy[off:] - cs_xy[hi_start - w : t1 - w]
                s_cnt[off:] = s_cnt[off:] - cs_cnt[hi_start - w : t1 - w]

        slab_t = t1 - t0
        a_mat = torch.zeros((slab_t, n_a, 7, 7), dtype=torch.float64, device=ret.device)
        a_mat[:, :, tri_i, tri_j] = s_xx
        a_mat[:, :, tri_j, tri_i] = s_xx
        # Scale ridge penalty by sample count so lambda is comparable to daily factor variance
        scale_cnt = s_cnt.clamp(min=1).to(dtype=torch.float64).view(slab_t, n_a, 1, 1)
        a_mat = a_mat / scale_cnt + eye_pen.view(1, 1, 7, 7)
        rhs = (s_xy / scale_cnt.squeeze(-1)).unsqueeze(-1)  # [slab_t, N, 7, 1]
        sol, info = torch.linalg.solve_ex(a_mat, rhs, check_errors=False)
        sol = sol.squeeze(-1)  # [slab_t, N, 7]
        ok_sl = (
            ret_ok[t0:t1]
            & f_ok[t0:t1].unsqueeze(1)
            & (s_cnt >= int(min_obs))
            & (info == 0)
            & torch.isfinite(sol).all(dim=-1)
        )
        betas[t0:t1] = torch.where(ok_sl.unsqueeze(-1), sol[:, :, 1:7].clamp(-5.0, 5.0), 0.0)
        valid_out[t0:t1] = ok_sl
    return betas, valid_out


# ---------------------------------------------------------------------------
# Per-asset chunk engine (68 time-series channels + scalars for cross-section)
# ---------------------------------------------------------------------------


def _compute_asset_chunk_ts(
    open_c: torch.Tensor,
    high_c: torch.Tensor,
    low_c: torch.Tensor,
    close_c: torch.Tensor,
    dv_c: torch.Tensor,
    raw_close_c: torch.Tensor | None,
    factors: torch.Tensor,
    carry_chunk: Mapping[str, torch.Tensor | None],
    *,
    allow_causal_proxy_fallback: bool,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Compute the 68 per-asset channels + auxiliary tensors for cross-sectional Pass 2.

    Returns ``(feats [T, Nc, 74] f32, mask [T, Nc, 74] uint8, aux)`` where channels ``68..73``
    are populated later by the cross-sectional pass.
    """
    t_len, n_c = int(close_c.shape[0]), int(close_c.shape[1])
    dev = close_c.device
    feats = torch.zeros((t_len, n_c, TA_STAT_FACTOR_DIM), dtype=torch.float32, device=dev)
    mask = torch.zeros((t_len, n_c, TA_STAT_FACTOR_DIM), dtype=torch.uint8, device=dev)

    valid_bar = (
        torch.isfinite(open_c)
        & torch.isfinite(high_c)
        & torch.isfinite(low_c)
        & torch.isfinite(close_c)
        & (open_c > 0.0)
        & (high_c > 0.0)
        & (low_c > 0.0)
        & (close_c > 0.0)
        & (high_c >= low_c)
    )
    dv_ok = valid_bar & torch.isfinite(dv_c) & (dv_c >= 0.0)
    dv_clean = torch.where(dv_ok, dv_c, torch.zeros_like(dv_c))

    safe_o = torch.where(valid_bar, open_c, torch.ones_like(open_c))
    safe_h = torch.where(valid_bar, high_c, torch.ones_like(high_c))
    safe_l = torch.where(valid_bar, low_c, torch.ones_like(low_c))
    safe_c = torch.where(valid_bar, close_c, torch.ones_like(close_c))

    def _put(name: str, val: torch.Tensor, obs: torch.Tensor, lo: float, hi: float) -> None:
        idx = _IDX[name]
        ok_f = valid_bar & obs & torch.isfinite(val)
        cl = torch.where(ok_f, val.clamp(lo, hi), torch.zeros_like(val))
        feats[:, :, idx] = cl.to(dtype=torch.float32)
        mask[:, :, idx] = ok_f.to(dtype=torch.uint8)

    # 1-day close-to-close log return (strictly consecutive calendar bars with both valid)
    ret_cc = torch.zeros((t_len, n_c), dtype=torch.float64, device=dev)
    ret_ok = torch.zeros((t_len, n_c), dtype=torch.bool, device=dev)
    if t_len > 1:
        pair = valid_bar[1:] & valid_bar[:-1]
        ret_cc[1:] = torch.where(pair, torch.log(safe_c[1:] / safe_c[:-1]).clamp(-2.0, 2.0), 0.0)
        ret_ok[1:] = pair

    # Previous valid close/high/low (for Wilder TR/DM across occasional halts)
    prev_c, has_prev = _prev_valid_value(safe_c, valid_bar)
    prev_h, _ = _prev_valid_value(safe_h, valid_bar)
    prev_l, _ = _prev_valid_value(safe_l, valid_bar)

    # =========================================================================
    # SUB-BLOCK A: 25 Technical Indicators
    # =========================================================================
    # 1-4: Wilder ADX(14), +DI(14), -DI(14), DI_diff(14)
    hl = safe_h - safe_l
    hc = torch.abs(safe_h - prev_c)
    lc = torch.abs(safe_l - prev_c)
    tr = torch.where(has_prev, torch.maximum(hl, torch.maximum(hc, lc)), hl)
    up_move = torch.where(has_prev, safe_h - prev_h, torch.zeros_like(safe_h))
    dn_move = torch.where(has_prev, prev_l - safe_l, torch.zeros_like(safe_l))
    plus_dm = torch.where((up_move > dn_move) & (up_move > 0.0), up_move, torch.zeros_like(up_move))
    minus_dm = torch.where(
        (dn_move > up_move) & (dn_move > 0.0), dn_move, torch.zeros_like(dn_move)
    )

    alpha_14 = 1.0 / 14.0
    atr_14, seen_bar = _masked_ema_scan(tr, valid_bar, alpha_14)
    pdm_14, _ = _masked_ema_scan(plus_dm, valid_bar, alpha_14)
    mdm_14, _ = _masked_ema_scan(minus_dm, valid_bar, alpha_14)
    atr_pos = atr_14 > 0.0
    safe_atr = torch.where(atr_pos, atr_14, torch.ones_like(atr_14))
    plus_di = torch.where(atr_pos, pdm_14 / safe_atr, torch.zeros_like(pdm_14)).clamp(0.0, 1.0)
    minus_di = torch.where(atr_pos, mdm_14 / safe_atr, torch.zeros_like(mdm_14)).clamp(0.0, 1.0)
    di_sum = plus_di + minus_di
    dx = torch.where(
        di_sum > 0.0,
        torch.abs(plus_di - minus_di) / torch.where(di_sum > 0.0, di_sum, torch.ones_like(di_sum)),
        torch.zeros_like(di_sum),
    )
    dx_ok = valid_bar & (seen_bar >= 14)
    adx_14, seen_dx = _masked_ema_scan(dx, dx_ok, alpha_14)
    _put("ta_adx_14", adx_14, seen_dx >= 14, 0.0, 1.0)
    _put("ta_plus_di_14", plus_di, seen_bar >= 14, 0.0, 1.0)
    _put("ta_minus_di_14", minus_di, seen_bar >= 14, 0.0, 1.0)
    _put("ta_di_diff_14", plus_di - minus_di, seen_bar >= 14, -1.0, 1.0)

    # 5-6: Split-invariant OBV (sign(ret) * dollar_vol / rolling_21d_mean(dollar_vol))
    dv21_sum, dv21_cnt = _rolling_sum_cnt(dv_clean, dv_ok, 21)
    dv21_mean = dv21_sum / dv21_cnt.clamp(min=1).to(dtype=torch.float64)
    dv_norm_ok = dv_ok & ret_ok & (dv21_cnt >= 10) & (dv21_mean > 0.0)
    dv_norm = torch.where(
        dv_norm_ok,
        (dv_clean / torch.where(dv_norm_ok, dv21_mean, torch.ones_like(dv21_mean))).clamp(
            0.0, 20.0
        ),
        torch.zeros_like(dv_clean),
    )
    obv_step = torch.where(dv_norm_ok, torch.sign(ret_cc) * dv_norm, torch.zeros_like(dv_norm))
    obv_cum = torch.cumsum(obv_step, dim=0)

    # 21d linear regression slope of OBV (shift-invariant, split-invariant)
    w_obv_s = _causal_unfold_2d(obv_cum, 21, 0.0)
    wok_obv_s = _causal_unfold_bool(dv_norm_ok, 21)
    cnt_s = wok_obv_s.sum(dim=-1)
    t_grid = torch.arange(21, dtype=torch.float64, device=dev).view(1, 1, 21)
    denom_s = cnt_s.clamp(min=1).to(dtype=torch.float64)
    t_mean = torch.where(wok_obv_s, t_grid, torch.zeros_like(w_obv_s)).sum(dim=-1) / denom_s
    y_mean = torch.where(wok_obv_s, w_obv_s, torch.zeros_like(w_obv_s)).sum(dim=-1) / denom_s
    dt = torch.where(wok_obv_s, t_grid - t_mean.unsqueeze(-1), torch.zeros_like(w_obv_s))
    dy = torch.where(wok_obv_s, w_obv_s - y_mean.unsqueeze(-1), torch.zeros_like(w_obv_s))
    t_var = (dt * dt).sum(dim=-1)
    obv_slope_21 = torch.where(
        t_var > 1e-12,
        (dt * dy).sum(dim=-1) / torch.where(t_var > 1e-12, t_var, torch.ones_like(t_var)),
        torch.zeros_like(t_var),
    )
    _put("ta_obv_slope_21", obv_slope_21, dv_norm_ok & (cnt_s >= 14), -5.0, 5.0)

    # 63d z-score of OBV (shift-invariant, split-invariant)
    obv_m63, obv_v63, obv_ok63 = _rolling_var_cmean(obv_cum, dv_norm_ok, 63, 32, ddof=1)
    obv_sd63 = torch.sqrt(obv_v63.clamp(min=0.0))
    obv_z63 = torch.where(
        obv_sd63 > 1e-9,
        (obv_cum - obv_m63) / torch.where(obv_sd63 > 1e-9, obv_sd63, torch.ones_like(obv_sd63)),
        torch.zeros_like(obv_cum),
    )
    _put("ta_obv_zscore_63", obv_z63, obv_ok63, -5.0, 5.0)

    # 7-8: Money Flow Index MFI(14), MFI(28) — split-invariant via (TP / C) * dollar_vol
    tp = (safe_h + safe_l + safe_c) / 3.0
    prev_tp, has_prev_tp = _prev_valid_value(tp, valid_bar)
    raw_mf = (tp / safe_c) * dv_clean  # == TP * V when dollar_vol == C * V; 100% split-invariant
    mf_ok = dv_ok & has_prev_tp
    pos_mf = torch.where(mf_ok & (tp > prev_tp), raw_mf, torch.zeros_like(raw_mf))
    neg_mf = torch.where(mf_ok & (tp < prev_tp), raw_mf, torch.zeros_like(raw_mf))
    for w_mfi, name_mfi in ((14, "ta_mfi_14"), (28, "ta_mfi_28")):
        p_sum, m_cnt = _rolling_sum_cnt(pos_mf, mf_ok, w_mfi)
        n_sum, _ = _rolling_sum_cnt(neg_mf, mf_ok, w_mfi)
        tot_mf = p_sum + n_sum
        mfi = torch.where(
            tot_mf > 0.0,
            2.0 * (p_sum / torch.where(tot_mf > 0.0, tot_mf, torch.ones_like(tot_mf))) - 1.0,
            torch.zeros_like(tot_mf),
        )
        _put(name_mfi, mfi, mf_ok & (m_cnt >= max(10, w_mfi // 2)), -1.0, 1.0)

    # 9: Chaikin Money Flow CMF(20) — split-invariant via MFM * dollar_vol / sum(dollar_vol)
    hl_pos = hl > 0.0
    mfm = torch.where(
        hl_pos,
        (2.0 * safe_c - safe_h - safe_l) / torch.where(hl_pos, hl, torch.ones_like(hl)),
        torch.zeros_like(hl),
    ).clamp(-1.0, 1.0)
    mfv = torch.where(dv_ok, mfm * dv_clean, torch.zeros_like(dv_clean))
    mfv_20, cmf_cnt = _rolling_sum_cnt(mfv, dv_ok, 20)
    dv_20, _ = _rolling_sum_cnt(dv_clean, dv_ok, 20)
    cmf_20 = torch.where(
        dv_20 > 0.0,
        mfv_20 / torch.where(dv_20 > 0.0, dv_20, torch.ones_like(dv_20)),
        torch.zeros_like(dv_20),
    )
    _put("ta_cmf_20", cmf_20, dv_ok & (cmf_cnt >= 14), -1.0, 1.0)

    # Helper for causal rolling high/low
    def _hh_ll(w_hl: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        wh = _causal_unfold_2d(
            torch.where(valid_bar, safe_h, torch.full_like(safe_h, -1e300)), w_hl, -1e300
        )
        wl = _causal_unfold_2d(
            torch.where(valid_bar, safe_l, torch.full_like(safe_l, 1e300)), w_hl, 1e300
        )
        wc = _causal_unfold_bool(valid_bar, w_hl).sum(dim=-1)
        return wh.max(dim=-1).values, wl.min(dim=-1).values, wc

    hh14, ll14, cnt14 = _hh_ll(14)
    hh28, ll28, cnt28 = _hh_ll(28)

    # 10-12: Stochastic %K(14), %D(14,3), %K - %D (centered [-0.5, 0.5])
    rng14 = hh14 - ll14
    stoch_k = torch.where(
        rng14 > 0.0,
        (safe_c - ll14) / torch.where(rng14 > 0.0, rng14, torch.ones_like(rng14)) - 0.5,
        torch.zeros_like(rng14),
    ).clamp(-0.5, 0.5)
    k_ok = valid_bar & (cnt14 >= 14)
    d_sum, d_cnt = _rolling_sum_cnt(stoch_k, k_ok, 3)
    stoch_d = d_sum / d_cnt.clamp(min=1).to(dtype=torch.float64)
    d_ok = k_ok & (d_cnt >= 3)
    _put("ta_stoch_k_14", stoch_k, k_ok, -0.5, 0.5)
    _put("ta_stoch_d_14_3", stoch_d, d_ok, -0.5, 0.5)
    _put("ta_stoch_kd_spread", stoch_k - stoch_d, d_ok, -1.0, 1.0)

    # 13-14: Williams %R(14), %R(28) in [-1, 0]
    wr14 = torch.where(
        rng14 > 0.0,
        -(hh14 - safe_c) / torch.where(rng14 > 0.0, rng14, torch.ones_like(rng14)),
        torch.full_like(rng14, -0.5),
    ).clamp(-1.0, 0.0)
    rng28 = hh28 - ll28
    wr28 = torch.where(
        rng28 > 0.0,
        -(hh28 - safe_c) / torch.where(rng28 > 0.0, rng28, torch.ones_like(rng28)),
        torch.full_like(rng28, -0.5),
    ).clamp(-1.0, 0.0)
    _put("ta_williams_r_14", wr14, valid_bar & (cnt14 >= 14), -1.0, 0.0)
    _put("ta_williams_r_28", wr28, valid_bar & (cnt28 >= 20), -1.0, 0.0)

    # 15: Commodity Channel Index CCI(20) = (TP - SMA20(TP)) / (0.015 * MAD20(TP))
    w_tp = _causal_unfold_2d(torch.where(valid_bar, tp, torch.zeros_like(tp)), 20, 0.0)
    wok_tp = _causal_unfold_bool(valid_bar, 20)
    cnt_tp = wok_tp.sum(dim=-1)
    sma_tp = w_tp.sum(dim=-1) / cnt_tp.clamp(min=1).to(dtype=torch.float64)
    mad_tp = torch.where(
        wok_tp, torch.abs(w_tp - sma_tp.unsqueeze(-1)), torch.zeros_like(w_tp)
    ).sum(dim=-1) / cnt_tp.clamp(min=1).to(dtype=torch.float64)
    cci_den = 0.015 * mad_tp
    cci_20 = torch.where(
        cci_den > 0.0,
        (tp - sma_tp) / torch.where(cci_den > 0.0, cci_den, torch.ones_like(cci_den)),
        torch.zeros_like(tp),
    )
    _put("ta_cci_20", cci_20, valid_bar & (cnt_tp >= 14), -5.0, 5.0)

    # 16-19: STRICTLY CAUSAL Ichimoku (ZERO forward shift! Active cloud uses t - 26!)
    hh9, ll9, cnt9 = _hh_ll(9)
    hh26, ll26, cnt26 = _hh_ll(26)
    hh52, ll52, cnt52 = _hh_ll(52)
    tenkan = 0.5 * (hh9 + ll9)
    kijun = 0.5 * (hh26 + ll26)
    tenkan_ok = valid_bar & (cnt9 >= 9)
    kijun_ok = valid_bar & (cnt26 >= 26)
    span_a_base = 0.5 * (tenkan + kijun)
    span_b_base = 0.5 * (hh52 + ll52)
    span_a_base_ok = tenkan_ok & kijun_ok
    span_b_base_ok = valid_bar & (cnt52 >= 40)

    senkou_a_now = torch.zeros_like(span_a_base)
    senkou_b_now = torch.zeros_like(span_b_base)
    cloud_ok = torch.zeros_like(valid_bar)
    if t_len > 26:
        senkou_a_now[26:] = span_a_base[:-26]
        senkou_b_now[26:] = span_b_base[:-26]
        cloud_ok[26:] = valid_bar[26:] & span_a_base_ok[:-26] & span_b_base_ok[:-26]

    cloud_mid = 0.5 * (senkou_a_now + senkou_b_now)
    _put("ta_ichi_price_vs_tenkan", (safe_c - tenkan) / safe_c, tenkan_ok, -1.0, 1.0)
    _put(
        "ta_ichi_tenkan_kijun_spread",
        (tenkan - kijun) / safe_c,
        tenkan_ok & kijun_ok,
        -1.0,
        1.0,
    )
    _put("ta_ichi_price_vs_cloud_mid", (safe_c - cloud_mid) / safe_c, cloud_ok, -1.0, 1.0)
    _put(
        "ta_ichi_cloud_thickness_signed",
        (senkou_a_now - senkou_b_now) / safe_c,
        cloud_ok,
        -1.0,
        1.0,
    )

    # 20-22: Aroon(25) over 26 bars [t-25 .. t] (ties broken toward most recent bar)
    w_ah = _causal_unfold_2d(
        torch.where(valid_bar, safe_h, torch.full_like(safe_h, -1e300)), 26, -1e300
    )
    w_al = _causal_unfold_2d(
        torch.where(valid_bar, safe_l, torch.full_like(safe_l, 1e300)), 26, 1e300
    )
    cnt_a25 = _causal_unfold_bool(valid_bar, 26).sum(dim=-1)
    bars_since_hi = torch.argmax(torch.flip(w_ah, dims=(-1,)), dim=-1).to(dtype=torch.float64)
    bars_since_lo = torch.argmin(torch.flip(w_al, dims=(-1,)), dim=-1).to(dtype=torch.float64)
    aroon_up = (25.0 - bars_since_hi) / 25.0
    aroon_dn = (25.0 - bars_since_lo) / 25.0
    aroon_ok = valid_bar & (cnt_a25 >= 20)
    _put("ta_aroon_up_25", aroon_up, aroon_ok, 0.0, 1.0)
    _put("ta_aroon_down_25", aroon_dn, aroon_ok, 0.0, 1.0)
    _put("ta_aroon_osc_25", aroon_up - aroon_dn, aroon_ok, -1.0, 1.0)

    # 23-24: ROC(5), ROC(63) (log-return, scale/split-invariant)
    log_c = torch.log(safe_c)
    for lag_roc, name_roc, clip_r in ((5, "ta_roc_5", 2.0), (63, "ta_roc_63", 3.0)):
        roc = torch.zeros_like(log_c)
        roc_ok = torch.zeros_like(valid_bar)
        if t_len > lag_roc:
            roc_ok[lag_roc:] = valid_bar[lag_roc:] & valid_bar[:-lag_roc]
            roc[lag_roc:] = torch.where(roc_ok[lag_roc:], log_c[lag_roc:] - log_c[:-lag_roc], 0.0)
        _put(name_roc, roc, roc_ok, -clip_r, clip_r)

    # 25: TRIX(15) — triple EMA(15) 1-valid-bar log diff (scale/split-invariant)
    alpha_trix = 2.0 / 16.0
    e1, seen_e1 = _masked_ema_scan(log_c, valid_bar, alpha_trix)
    e2, _ = _masked_ema_scan(e1, valid_bar, alpha_trix)
    e3, _ = _masked_ema_scan(e2, valid_bar, alpha_trix)
    prev_e3, has_prev_e3 = _prev_valid_value(e3, valid_bar)
    trix_15 = torch.where(has_prev_e3, e3 - prev_e3, torch.zeros_like(e3))
    _put("ta_trix_15", trix_15, valid_bar & has_prev_e3 & (seen_e1 >= 30), -0.5, 0.5)

    # =========================================================================
    # SUB-BLOCK B: 27 Exhaustive Statistical & Risk Estimators
    # =========================================================================
    # 26-34 (9): Rolling empirical VaR & CVaR at 21d, 63d, 252d
    var21, cvar21, ok_v21 = _rolling_var_cvar(ret_cc, ret_ok, 21, 14, (0.05,))
    var63, cvar63, ok_v63 = _rolling_var_cvar(ret_cc, ret_ok, 63, 32, (0.05, 0.01, 0.95))
    var252, cvar252, ok_v252 = _rolling_var_cvar(ret_cc, ret_ok, 252, 126, (0.05, 0.01))

    _put("stat_var95_21d", var21[0.05], ok_v21, -1.0, 2.0)
    _put("stat_var95_63d", var63[0.05], ok_v63, -1.0, 2.0)
    _put("stat_var95_252d", var252[0.05], ok_v252, -1.0, 2.0)
    _put("stat_var99_63d", var63[0.01], ok_v63, -1.0, 2.0)
    _put("stat_var99_252d", var252[0.01], ok_v252, -1.0, 2.0)
    _put("stat_cvar95_21d", cvar21[0.05], ok_v21, -1.0, 2.0)
    _put("stat_cvar95_63d", cvar63[0.05], ok_v63, -1.0, 2.0)
    _put("stat_cvar95_252d", cvar252[0.05], ok_v252, -1.0, 2.0)
    _put("stat_cvar99_252d", cvar252[0.01], ok_v252, -1.0, 2.0)

    # 35: Cornish-Fisher VaR(99%, 63d)
    mu63, sd63, sk63, ku63, ok_m63 = _rolling_moments_4(ret_cc, ret_ok, 63, 32)
    sk_c = sk63.clamp(-5.0, 5.0)
    ku_c = ku63.clamp(-2.0, 15.0)
    z = _Z_99
    z_cf = (
        z
        + ((z * z - 1.0) / 6.0) * sk_c
        + ((z * z * z - 3.0 * z) / 24.0) * ku_c
        - ((2.0 * z * z * z - 5.0 * z) / 36.0) * (sk_c * sk_c)
    ).clamp(-8.0, -0.5)
    cf_var99 = -(mu63 + z_cf * sd63)
    _put("stat_cf_var99_63d", cf_var99, ok_m63, -0.5, 2.0)

    # 36: Tail Ratio 63d = log((|q95| + 1e-4) / (|q05| + 1e-4))
    q95_abs = torch.abs(-var63[0.95])
    q05_abs = torch.abs(-var63[0.05])
    tail_ratio = torch.log((q95_abs + 1e-4) / (q05_abs + 1e-4))
    _put("stat_tail_ratio_63d", tail_ratio, ok_v63, -4.0, 4.0)

    # 37: Omega Ratio 63d = log((sum(max(r,0)) + 1e-4) / (sum(max(-r,0)) + 1e-4))
    gain_63, om_cnt = _rolling_sum_cnt(ret_cc.clamp(min=0.0), ret_ok, 63)
    loss_63, _ = _rolling_sum_cnt((-ret_cc).clamp(min=0.0), ret_ok, 63)
    omega_63 = torch.log((gain_63 + 1e-4) / (loss_63 + 1e-4))
    _put("stat_omega_ratio_63d", omega_63, ret_ok & (om_cnt >= 32), -4.0, 4.0)

    # 38-42: MaxDD(63d), Ulcer(63d), MaxDD(252d), TUW(252d), Calmar(252d)
    mdd63, ulcer63, _, ok_dd63 = _rolling_drawdown_stats(
        safe_c, valid_bar, 63, 32, need_ulcer=True, need_tuw=False
    )
    mdd252, _, tuw252, ok_dd252 = _rolling_drawdown_stats(
        safe_c, valid_bar, 252, 126, need_ulcer=False, need_tuw=True
    )
    rsum252, rcnt252 = _rolling_sum_cnt(ret_cc, ret_ok, 252)
    ann_ret252 = (rsum252 / rcnt252.clamp(min=1).to(dtype=torch.float64)) * 252.0
    calmar252 = ann_ret252 / (mdd252 + 0.02)
    _put("stat_calmar_252d", calmar252, ok_dd252 & ret_ok & (rcnt252 >= 126), -10.0, 10.0)
    assert ulcer63 is not None and tuw252 is not None
    _put("stat_ulcer_index_63d", ulcer63, ok_dd63, 0.0, 1.0)
    _put("stat_max_dd_63d", mdd63, ok_dd63, 0.0, 1.0)
    _put("stat_max_dd_252d", mdd252, ok_dd252, 0.0, 1.0)
    _put("stat_time_under_water_252d", tuw252, ok_dd252, 0.0, 1.0)

    # 43-45: Return Autocorrelation ACF(1, 63d), ACF(5, 63d), ACF(21, 126d)
    acf1, ok_a1 = _rolling_autocorr(ret_cc, ret_ok, 1, 63, 32)
    acf5, ok_a5 = _rolling_autocorr(ret_cc, ret_ok, 5, 63, 32)
    acf21, ok_a21 = _rolling_autocorr(ret_cc, ret_ok, 21, 126, 63)
    _put("stat_autocorr_1_63d", acf1, ok_a1, -1.0, 1.0)
    _put("stat_autocorr_5_63d", acf5, ok_a5, -1.0, 1.0)
    _put("stat_autocorr_21_126d", acf21, ok_a21, -1.0, 1.0)

    # 46: Fixed non-zero Lo-MacKinlay Variance Ratio VR(q=5, 63d)
    r5_sum, r5_cnt = _rolling_sum_cnt(ret_cc, ret_ok, 5)
    r5_ok = ret_ok & (r5_cnt == 5)
    _, var1_63, ok_var1 = _rolling_var_cmean(ret_cc, ret_ok, 63, 32, ddof=1)
    _, var5_63, ok_var5 = _rolling_var_cmean(r5_sum, r5_ok, 63, 24, ddof=1)
    vr_den = 5.0 * var1_63
    vr_q5 = torch.where(
        vr_den > 1e-16,
        var5_63 / torch.where(vr_den > 1e-16, vr_den, torch.ones_like(vr_den)) - 1.0,
        torch.zeros_like(vr_den),
    )
    _put("stat_vr_q5_63d", vr_q5, ok_var1 & ok_var5 & (vr_den > 1e-16), -1.5, 3.0)

    # 47-52 (6): 63d OHLC volatility & jump estimators
    log_hl = torch.log(safe_h / safe_l).clamp(0.0, 2.0)
    log_co = torch.log(safe_c / safe_o).clamp(-2.0, 2.0)
    log_ho = torch.log(safe_h / safe_o).clamp(-2.0, 2.0)
    log_lo = torch.log(safe_l / safe_o).clamp(-2.0, 2.0)
    log_hc = torch.log(safe_h / safe_c).clamp(-2.0, 2.0)
    log_lc = torch.log(safe_l / safe_c).clamp(-2.0, 2.0)
    log_oc_prev = torch.zeros_like(log_co)
    if t_len > 1:
        pair_oc = valid_bar[1:] & valid_bar[:-1]
        log_oc_prev[1:] = torch.where(
            pair_oc, torch.log(safe_o[1:] / safe_c[:-1]).clamp(-2.0, 2.0), 0.0
        )

    pk_sum, oh_cnt = _rolling_sum_cnt(log_hl * log_hl, valid_bar, 63)
    oh_ok = valid_bar & (oh_cnt >= 32)
    oh_den = oh_cnt.clamp(min=1).to(dtype=torch.float64)
    vol_pk = torch.sqrt((pk_sum / (oh_den * _FOUR_LN2)).clamp(min=0.0)) * _SQRT_252
    _put("stat_vol_parkinson_63d", vol_pk, oh_ok, 0.0, 5.0)

    gk_daily = 0.5 * (log_hl * log_hl) - _GK_COEFF * (log_co * log_co)
    gk_sum, _ = _rolling_sum_cnt(gk_daily, valid_bar, 63)
    vol_gk = torch.sqrt((gk_sum / oh_den).clamp(min=0.0)) * _SQRT_252
    _put("stat_vol_garman_klass_63d", vol_gk, oh_ok, 0.0, 5.0)

    rs_daily = log_ho * log_hc + log_lo * log_lc
    rs_sum, _ = _rolling_sum_cnt(rs_daily, valid_bar, 63)
    rs_mean = rs_sum / oh_den
    vol_rs = torch.sqrt(rs_mean.clamp(min=0.0)) * _SQRT_252
    _put("stat_vol_rogers_satchell_63d", vol_rs, oh_ok, 0.0, 5.0)

    _, var_o, ok_vo = _rolling_var_cmean(log_oc_prev, ret_ok, 63, 32, ddof=1)
    _, var_c, ok_vc = _rolling_var_cmean(log_co, valid_bar, 63, 32, ddof=1)
    n_yz = oh_den.clamp(min=2.0)
    k_yz = 0.34 / (1.34 + (n_yz + 1.0) / (n_yz - 1.0))
    var_yz = var_o + k_yz * var_c + (1.0 - k_yz) * rs_mean.clamp(min=0.0)
    vol_yz = torch.sqrt(var_yz.clamp(min=0.0)) * _SQRT_252
    _put("stat_vol_yang_zhang_63d", vol_yz, oh_ok & ok_vo & ok_vc, 0.0, 5.0)

    # Bipower Variation & Jump Ratio 63d
    bp_prod = torch.zeros_like(ret_cc)
    bp_ok = torch.zeros_like(ret_ok)
    if t_len > 1:
        bp_ok[1:] = ret_ok[1:] & ret_ok[:-1]
        bp_prod[1:] = torch.where(bp_ok[1:], torch.abs(ret_cc[1:]) * torch.abs(ret_cc[:-1]), 0.0)
    bp_sum, bp_cnt = _rolling_sum_cnt(bp_prod, bp_ok, 63)
    rv_sum, rv_cnt = _rolling_sum_cnt(ret_cc * ret_cc, ret_ok, 63)
    bv_daily = _HALF_PI * (bp_sum / bp_cnt.clamp(min=1).to(dtype=torch.float64))
    rv_daily = rv_sum / rv_cnt.clamp(min=1).to(dtype=torch.float64)
    bv_ok = ret_ok & (bp_cnt >= 31) & (rv_cnt >= 32)
    vol_bv = torch.sqrt(bv_daily.clamp(min=0.0)) * _SQRT_252
    jump_ratio = ((rv_daily - bv_daily) / (rv_daily + 1e-12)).clamp(0.0, 1.0)
    _put("stat_bipower_var_63d", vol_bv, bv_ok, 0.0, 5.0)
    _put("stat_jump_ratio_63d", jump_ratio, bv_ok, 0.0, 1.0)

    # =========================================================================
    # SUB-BLOCK C (Part 1): 6 Carry/Valuation Yields + 10 FF6/Residual Channels
    # =========================================================================
    # 53-58 (6): Equity Carry & Valuation Yields (strict PIT mask; optional causal fallback).
    # P1-8b: NEVER infer dividends from `log(close_adj) - log(raw_close)` because corporate splits
    # confound that ratio; require explicit PIT dividend/carry arrays or mask=0!

    # Causal market-derived fallback signals (ONLY used when allow_causal_proxy_fallback=True
    # AND the supplied PIT channel has zero observed cells).
    dv63_sum, dv63_cnt = _rolling_sum_cnt(dv_clean, dv_ok, 63)
    dv63_mean = dv63_sum / dv63_cnt.clamp(min=1).to(dtype=torch.float64)
    rev252 = torch.zeros_like(log_c)
    rev252_ok = torch.zeros_like(valid_bar)
    if t_len > 252:
        rev252_ok[252:] = valid_bar[252:] & valid_bar[:-252]
        rev252[252:] = torch.where(rev252_ok[252:], log_c[252:] - log_c[:-252], 0.0)

    carry_bounds: dict[str, tuple[float, float]] = {
        "div_yield_12m": (-0.05, 0.50),
        "shareholder_yield_12m": (-0.50, 0.50),
        "earnings_yield_ep": (-2.0, 2.0),
        "book_to_market_bp": (-2.0, 10.0),
        "sales_to_price_sp": (0.0, 20.0),
        "cashflow_yield_cfp": (-2.0, 2.0),
    }
    for key in CARRY_VALUATION_KEYS:
        ch_name = f"fac_{key}"
        lo_b, hi_b = carry_bounds[key]
        src = carry_chunk.get(key)
        if src is not None:
            obs = valid_bar & torch.isfinite(src)
            _put(ch_name, src, obs, lo_b, hi_b)
        elif allow_causal_proxy_fallback:
            # Strictly causal real-panel structural fallback (zero fabrication, zero future info)
            if key == "div_yield_12m":
                # Low-vol carry proxy: inverse trailing 63d volatility scaled to yield units
                val_fb = (0.01 / (sd63 * _SQRT_252 + 0.10)).clamp(lo_b, hi_b)
                _put(ch_name, val_fb, ok_m63, lo_b, hi_b)
            elif key == "shareholder_yield_12m":
                # Liquidity contraction proxy (net supply reduction)
                ok_fb = (
                    dv_ok
                    & (dv21_cnt >= 14)
                    & (dv63_cnt >= 32)
                    & (dv21_mean > 0.0)
                    & (dv63_mean > 0.0)
                )
                val_fb = torch.where(
                    ok_fb,
                    -0.1
                    * torch.log(
                        torch.where(ok_fb, dv21_mean, torch.ones_like(dv21_mean))
                        / torch.where(ok_fb, dv63_mean, torch.ones_like(dv63_mean))
                    ),
                    torch.zeros_like(dv21_mean),
                )
                _put(ch_name, val_fb, ok_fb, lo_b, hi_b)
            elif key == "earnings_yield_ep":
                val_fb = (mu63 * 252.0 / (sd63 * _SQRT_252 + 0.25)).clamp(lo_b, hi_b)
                _put(ch_name, val_fb, ok_m63, lo_b, hi_b)
            elif key == "book_to_market_bp":
                # Long-horizon value proxy: negative 252d log-price appreciation
                val_fb = torch.exp((-rev252).clamp(-2.0, 2.0)) - 1.0
                _put(ch_name, val_fb, rev252_ok, lo_b, hi_b)
            elif key == "sales_to_price_sp":
                # Turnover intensity proxy: log1p(dollar_vol / median_scale) -> bounded positive
                ok_fb = dv_ok & (dv63_cnt >= 32) & (dv63_mean > 0.0)
                val_fb = torch.where(
                    ok_fb,
                    (dv_clean / torch.where(ok_fb, dv63_mean, torch.ones_like(dv63_mean))).clamp(
                        0.0, 20.0
                    ),
                    torch.zeros_like(dv_clean),
                )
                _put(ch_name, val_fb, ok_fb, lo_b, hi_b)
            else:  # cashflow_yield_cfp
                val_fb = (cmf_20 * (1.0 - mdd63)).clamp(lo_b, hi_b)
                _put(ch_name, val_fb, dv_ok & (cmf_cnt >= 14) & ok_dd63, lo_b, hi_b)

    # 59-68 (10): Causal 252d Ridge FF6 Exposures + Out-of-Sample Residual Alpha/Vol/Skew/Mom
    betas, beta_ok = _rolling_ff6_ridge_ols(
        ret_cc, ret_ok, factors, window=252, min_obs=126, ridge_lam=1e-4
    )
    beta_names = (
        "fac_beta_mkt_252d",
        "fac_beta_smb_252d",
        "fac_beta_hml_252d",
        "fac_beta_rmw_252d",
        "fac_beta_cma_252d",
        "fac_beta_umd_252d",
    )
    for k, bname in enumerate(beta_names):
        _put(bname, betas[:, :, k], beta_ok, -5.0, 5.0)

    # Out-of-sample 1-step causal factor residual: e_t = r_t - F_t @ beta_{t-1}
    f_ok = torch.isfinite(factors).all(dim=1)
    f_clean = torch.where(f_ok.unsqueeze(1), factors, torch.zeros_like(factors))
    daily_resid = torch.zeros_like(ret_cc)
    resid_ok = torch.zeros_like(ret_ok)
    if t_len > 1:
        pred = torch.einsum("tk,tnk->tn", f_clean[1:], betas[:-1])
        ok_r = ret_ok[1:] & f_ok[1:].unsqueeze(1) & beta_ok[:-1]
        daily_resid[1:] = torch.where(ok_r, (ret_cc[1:] - pred).clamp(-2.0, 2.0), 0.0)
        resid_ok[1:] = ok_r

    res_mu63, res_sd63, res_sk63, _, res_ok63 = _rolling_moments_4(daily_resid, resid_ok, 63, 32)
    _put("fac_alpha_ff6_63d", res_mu63 * 252.0, res_ok63, -5.0, 5.0)
    _put("fac_idiovol_63d", res_sd63 * _SQRT_252, res_ok63, 0.0, 5.0)
    _put("fac_idioskew_63d", res_sk63, res_ok63, -5.0, 5.0)

    # Blitz-Huij-Martens Residual Momentum 12-1 (252d window skipping last 21d -> [t-251..t-21])
    res_lag21 = torch.zeros_like(daily_resid)
    res_ok_lag21 = torch.zeros_like(resid_ok)
    if t_len > 21:
        res_lag21[21:] = daily_resid[:-21]
        res_ok_lag21[21:] = resid_ok[:-21]
    rm_sum, rm_cnt = _rolling_sum_cnt(res_lag21, res_ok_lag21, 231)
    _, rm_var, rm_vok = _rolling_var_cmean(res_lag21, res_ok_lag21, 231, 63, ddof=1)
    rm_sd = torch.sqrt(rm_var.clamp(min=0.0))
    rm_den = rm_sd * torch.sqrt(rm_cnt.clamp(min=1).to(dtype=torch.float64))
    resid_mom = torch.where(
        rm_den > 1e-9,
        rm_sum / torch.where(rm_den > 1e-9, rm_den, torch.ones_like(rm_den)),
        torch.zeros_like(rm_sum),
    )
    _put("fac_resid_mom_12_1", resid_mom, valid_bar & rm_vok & (rm_cnt >= 63), -6.0, 6.0)

    # Auxiliary per-asset arrays needed for cross-sectional Pass 2 (QMJ, q-inv, 4 SN ranks)
    mom_12_1 = torch.zeros_like(log_c)
    mom_12_1_ok = torch.zeros_like(valid_bar)
    if t_len > 252:
        mom_12_1_ok[252:] = valid_bar[252:] & valid_bar[231:-21] & valid_bar[:-252]
        mom_12_1[252:] = torch.where(mom_12_1_ok[252:], log_c[231:-21] - log_c[:-252], 0.0)

    rev_21 = torch.zeros_like(log_c)
    rev_21_ok = torch.zeros_like(valid_bar)
    if t_len > 21:
        rev_21_ok[21:] = valid_bar[21:] & valid_bar[:-21]
        rev_21[21:] = torch.where(rev_21_ok[21:], -(log_c[21:] - log_c[:-21]), 0.0)

    aux: dict[str, torch.Tensor] = {
        "valid_bar": valid_bar,
        "mom_12_1": torch.where(mom_12_1_ok, mom_12_1, torch.full_like(mom_12_1, float("nan"))).to(
            torch.float32
        ),
        "vol_63d": torch.where(ok_m63, sd63 * _SQRT_252, torch.full_like(sd63, float("nan"))).to(
            torch.float32
        ),
        "idiovol_63d": torch.where(
            res_ok63, res_sd63 * _SQRT_252, torch.full_like(res_sd63, float("nan"))
        ).to(torch.float32),
        "rev_21d": torch.where(rev_21_ok, rev_21, torch.full_like(rev_21, float("nan"))).to(
            torch.float32
        ),
        "beta_mkt": torch.where(beta_ok, betas[:, :, 0], torch.full_like(sd63, float("nan"))).to(
            torch.float32
        ),
        "sharpe_63d": torch.where(
            ok_m63,
            (mu63 / (sd63 + 1e-4)).clamp(-5.0, 5.0),
            torch.full_like(sd63, float("nan")),
        ).to(torch.float32),
        "dv_growth_21_63": torch.where(
            dv_ok & (dv21_cnt >= 14) & (dv63_cnt >= 32) & (dv21_mean > 0.0) & (dv63_mean > 0.0),
            torch.log(
                torch.where(dv21_mean > 0.0, dv21_mean, torch.ones_like(dv21_mean))
                / torch.where(dv63_mean > 0.0, dv63_mean, torch.ones_like(dv63_mean))
            ).clamp(-4.0, 4.0),
            torch.full_like(sd63, float("nan")),
        ).to(torch.float32),
    }
    return feats, mask, aux


# ---------------------------------------------------------------------------
# Cross-sectional Pass 2 (QMJ, q-Investment, 4 Sector-Neutral Ranks)
# ---------------------------------------------------------------------------


def _cs_zscore_row(vals: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-sectional z-score within a single session ``t`` (clipped ``[-5, 5]``)."""
    out = np.zeros(vals.shape, dtype=np.float64)
    n_ok = int(ok.sum())
    if n_ok < 3:
        return out, np.zeros(vals.shape, dtype=bool)
    v = vals[ok].astype(np.float64)
    mu = float(v.mean())
    sd = float(v.std())
    if sd <= 1e-12:
        return out, ok.copy()
    out[ok] = np.clip((v - mu) / sd, -5.0, 5.0)
    return out, ok.copy()


def _sector_neutral_rank_row(
    vals: np.ndarray,
    ok: np.ndarray,
    sector_ids: np.ndarray | None,
    *,
    min_sector_size: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniform ``[-1, 1]`` rank within session ``t`` and sector (fallback: full market)."""
    n_a = int(vals.shape[0])
    out = np.zeros((n_a,), dtype=np.float32)
    mask = np.zeros((n_a,), dtype=np.uint8)
    valid_idx = np.nonzero(ok & np.isfinite(vals))[0]
    if valid_idx.size < 2:
        return out, mask

    def _rank_group(g_idx: np.ndarray) -> None:
        m = int(g_idx.size)
        if m < 2:
            return
        g_vals = vals[g_idx].astype(np.float64)
        # Average tie-breaking via dual argsort
        order = np.argsort(g_vals, kind="mergesort")
        sorted_v = g_vals[order]
        ranks = np.empty(m, dtype=np.float64)
        i = 0
        while i < m:
            j = i + 1
            while j < m and sorted_v[j] == sorted_v[i]:
                j += 1
            avg_r = 0.5 * (i + j - 1)
            ranks[order[i:j]] = avg_r
            i = j
        out[g_idx] = (2.0 * ranks / float(m - 1) - 1.0).astype(np.float32)
        mask[g_idx] = 1

    if sector_ids is None:
        _rank_group(valid_idx)
        return out, mask

    sec_valid = sector_ids[valid_idx]
    fallback_parts: list[np.ndarray] = []
    for sec in np.unique(sec_valid).tolist():
        sel = valid_idx[sec_valid == sec]
        if int(sec) >= 0 and sel.size >= int(min_sector_size):
            _rank_group(sel)
        else:
            fallback_parts.append(sel)
    if fallback_parts:
        fb_idx = np.concatenate(fallback_parts)
        if fb_idx.size >= 2:
            _rank_group(fb_idx)
        elif valid_idx.size >= 2:
            # Rank singleton sector assets against full cross-section at session t without
            # overwriting already sector-neutralized ranks.
            all_vals = vals[valid_idx].astype(np.float64)
            m_all = int(valid_idx.size)
            for idx_s in fb_idx.tolist():
                v_s = float(vals[idx_s])
                less = float(np.sum(all_vals < v_s))
                eq = float(np.sum(all_vals == v_s))
                avg_r = less + 0.5 * (eq - 1.0)
                out[idx_s] = np.float32(2.0 * avg_r / float(m_all - 1) - 1.0)
                mask[idx_s] = 1
    return out, mask


def _compute_cross_sectional_session(
    t: int,
    aux_np: Mapping[str, np.ndarray],
    quality_np: Mapping[str, np.ndarray],
    sector_ids: np.ndarray | None,
    *,
    allow_causal_proxy_fallback: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 6 cross-sectional channels ``[N, 6]`` + ``uint8 [N, 6]`` for session ``t``."""
    vbar = aux_np["valid_bar"][t]
    n_a = int(vbar.shape[0])
    out_f = np.zeros((n_a, 6), dtype=np.float32)
    out_m = np.zeros((n_a, 6), dtype=np.uint8)

    # 0: fac_qmj_composite_pit (Profitability + Growth + Safety)
    beta_m = aux_np["beta_mkt"][t]
    iv = aux_np["idiovol_63d"][t]
    sh = aux_np["sharpe_63d"][t]
    dvg = aux_np["dv_growth_21_63"][t]

    pillars_sum = np.zeros((n_a,), dtype=np.float64)
    pillars_cnt = np.zeros((n_a,), dtype=np.int64)

    def _add_pillar(arr_t: np.ndarray, sign: float = 1.0) -> None:
        ok_p = vbar & np.isfinite(arr_t)
        if int(ok_p.sum()) < 3:
            return
        z, zok = _cs_zscore_row(sign * arr_t, ok_p)
        pillars_sum[zok] += z[zok]
        pillars_cnt[zok] += 1

    # Safety pillars (always causal market-based: low beta + low idiovol; + low leverage if PIT)
    _add_pillar(beta_m, -1.0)
    _add_pillar(iv, -1.0)
    if "leverage" in quality_np:
        _add_pillar(quality_np["leverage"][t], -1.0)

    # Profitability & Growth pillars (PIT fundamentals first, optional causal Sharpe fallback)
    has_pit_prof = False
    for k_prof in ("roe", "gross_profitability", "earnings_yield_ep"):
        if k_prof in quality_np:
            arr_p = quality_np[k_prof][t]
            if int((vbar & np.isfinite(arr_p)).sum()) >= 3:
                _add_pillar(arr_p, 1.0)
                has_pit_prof = True
                break
    if not has_pit_prof and allow_causal_proxy_fallback:
        _add_pillar(sh, 1.0)
    if "earnings_growth" in quality_np:
        _add_pillar(quality_np["earnings_growth"][t], 1.0)

    qmj_ok = vbar & (pillars_cnt >= 1)
    if bool(qmj_ok.any()):
        qmj_val = np.clip(pillars_sum[qmj_ok] / np.sqrt(pillars_cnt[qmj_ok]), -5.0, 5.0)
        out_f[qmj_ok, 0] = qmj_val.astype(np.float32)
        out_m[qmj_ok, 0] = 1

    # 1: fac_q_investment_pit (Hou-Xue-Zhang: z(ROE) - z(Asset Growth); optional causal fallback)
    q_sum = np.zeros((n_a,), dtype=np.float64)
    q_cnt = np.zeros((n_a,), dtype=np.int64)
    pit_q_used = False
    if "roe" in quality_np:
        ok_r = vbar & np.isfinite(quality_np["roe"][t])
        if int(ok_r.sum()) >= 3:
            z, zok = _cs_zscore_row(quality_np["roe"][t], ok_r)
            q_sum[zok] += z[zok]
            q_cnt[zok] += 1
            pit_q_used = True
    if "asset_growth" in quality_np:
        ok_ag = vbar & np.isfinite(quality_np["asset_growth"][t])
        if int(ok_ag.sum()) >= 3:
            z, zok = _cs_zscore_row(-quality_np["asset_growth"][t], ok_ag)
            q_sum[zok] += z[zok]
            q_cnt[zok] += 1
            pit_q_used = True
    if not pit_q_used and allow_causal_proxy_fallback:
        ok_sh = vbar & np.isfinite(sh)
        if int(ok_sh.sum()) >= 3:
            z, zok = _cs_zscore_row(sh, ok_sh)
            q_sum[zok] += z[zok]
            q_cnt[zok] += 1
        ok_dg = vbar & np.isfinite(dvg)
        if int(ok_dg.sum()) >= 3:
            z, zok = _cs_zscore_row(-dvg, ok_dg)
            q_sum[zok] += z[zok]
            q_cnt[zok] += 1

    q_ok = vbar & (q_cnt >= 1)
    if bool(q_ok.any()):
        q_val = np.clip(q_sum[q_ok] / np.sqrt(q_cnt[q_ok]), -5.0, 5.0)
        out_f[q_ok, 1] = q_val.astype(np.float32)
        out_m[q_ok, 1] = 1

    # 2-5: 4 Sector-Neutral Cross-Sectional Factor Ranks
    mom = aux_np["mom_12_1"][t]
    vol = aux_np["vol_63d"][t]
    rev = aux_np["rev_21d"][t]
    for j, (arr_s, sign) in enumerate(((mom, 1.0), (vol, -1.0), (iv, -1.0), (rev, 1.0))):
        r_f, r_m = _sector_neutral_rank_row(sign * arr_s, vbar & np.isfinite(arr_s), sector_ids)
        out_f[:, 2 + j] = r_f
        out_m[:, 2 + j] = r_m

    return out_f, out_m


# ---------------------------------------------------------------------------
# Public API: dense compute & streaming CSR materialization
# ---------------------------------------------------------------------------


def _prepare_inputs(
    open_p: np.ndarray | torch.Tensor,
    high_p: np.ndarray | torch.Tensor,
    low_p: np.ndarray | torch.Tensor,
    close_p: np.ndarray | torch.Tensor,
    volume: np.ndarray | torch.Tensor,
    *,
    dollar_vol: np.ndarray | torch.Tensor | None = None,
    raw_close: np.ndarray | torch.Tensor | None = None,
    session_epochs: np.ndarray | Sequence[int] | None = None,
    factor_returns: np.ndarray | torch.Tensor | None = None,
    carry_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    quality_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    sector_ids: np.ndarray | Sequence[int] | None = None,
) -> dict[str, Any]:
    if session_epochs is not None:
        se = np.asarray(session_epochs, dtype=np.int64)
        assert_pre2024_days(se, "ta_stat_factor_v14 session_epochs")
        if se.ndim != 1 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
            raise ValueError("session_epochs must be strictly increasing 1-D")

    def _as_np(x: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy().astype(np.float64, copy=False)
        return np.asarray(x, dtype=np.float64)

    o = _as_np(open_p)
    h = _as_np(high_p)
    l_p = _as_np(low_p)
    c = _as_np(close_p)
    v = _as_np(volume)
    if not (o.ndim == 2 and o.shape == h.shape == l_p.shape == c.shape == v.shape):
        raise ValueError(
            f"OHLCV arrays must share 2-D [T, N] shape; got {o.shape}, {h.shape}, "
            f"{l_p.shape}, {c.shape}, {v.shape}"
        )
    t_len, n_a = int(c.shape[0]), int(c.shape[1])
    if session_epochs is not None and len(session_epochs) != t_len:
        raise ValueError(f"session_epochs len={len(session_epochs)} != T={t_len}")

    if dollar_vol is not None:
        dv = _as_np(dollar_vol)
        if dv.shape != (t_len, n_a):
            raise ValueError(f"dollar_vol shape {dv.shape} != {(t_len, n_a)}")
    else:
        dv = c * v

    rc: np.ndarray | None = None
    if raw_close is not None:
        rc = _as_np(raw_close)
        if rc.shape != (t_len, n_a):
            raise ValueError(f"raw_close shape {rc.shape} != {(t_len, n_a)}")

    if factor_returns is not None:
        fac = _as_np(factor_returns)
        if fac.shape != (t_len, 6):
            raise ValueError(f"factor_returns must have shape {(t_len, 6)}; got {fac.shape}")
        # Fill any completely missing factor column with causal panel proxy so OLS never degenerates
        if not bool(np.isfinite(fac).any(axis=0).all()):
            fb = build_causal_panel_factors_6(c, dv)
            for k in range(6):
                if not bool(np.isfinite(fac[:, k]).any()):
                    fac[:, k] = fb[:, k]
    else:
        fac = build_causal_panel_factors_6(c, dv)

    carry_map: dict[str, np.ndarray] = {}
    for k, arr in (carry_fundamentals or {}).items():
        if k in CARRY_VALUATION_KEYS:
            a_np = _as_np(arr)
            if a_np.shape != (t_len, n_a):
                raise ValueError(f"carry_fundamentals[{k!r}] shape {a_np.shape} != {(t_len, n_a)}")
            if bool(np.isfinite(a_np).any()):
                carry_map[k] = a_np

    qual_map: dict[str, np.ndarray] = {}
    for k, arr in (quality_fundamentals or {}).items():
        a_np = _as_np(arr)
        if a_np.shape != (t_len, n_a):
            raise ValueError(f"quality_fundamentals[{k!r}] shape {a_np.shape} != {(t_len, n_a)}")
        if bool(np.isfinite(a_np).any()):
            qual_map[str(k)] = a_np
    # Also expose PIT E/P to QMJ if profitability wasn't explicitly passed in quality_fundamentals
    if "earnings_yield_ep" in carry_map and "earnings_yield_ep" not in qual_map:
        qual_map["earnings_yield_ep"] = carry_map["earnings_yield_ep"]

    sec_arr: np.ndarray | None = None
    if sector_ids is not None:
        sec_arr = np.asarray(sector_ids, dtype=np.int64)
        if sec_arr.shape != (n_a,):
            raise ValueError(f"sector_ids shape {sec_arr.shape} != {(n_a,)}")

    return {
        "open": o,
        "high": h,
        "low": l_p,
        "close": c,
        "volume": v,
        "dollar_vol": dv,
        "raw_close": rc,
        "factors": fac,
        "carry": carry_map,
        "quality": qual_map,
        "sector_ids": sec_arr,
        "shape": (t_len, n_a),
    }


def compute_ta_stat_factor_v14(
    open_p: np.ndarray | torch.Tensor,
    high_p: np.ndarray | torch.Tensor,
    low_p: np.ndarray | torch.Tensor,
    close_p: np.ndarray | torch.Tensor,
    volume: np.ndarray | torch.Tensor,
    *,
    dollar_vol: np.ndarray | torch.Tensor | None = None,
    raw_close: np.ndarray | torch.Tensor | None = None,
    session_epochs: np.ndarray | Sequence[int] | None = None,
    factor_returns: np.ndarray | torch.Tensor | None = None,
    carry_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    quality_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    sector_ids: np.ndarray | Sequence[int] | None = None,
    device: str | torch.device = "cpu",
    asset_chunk_size: int = 128,
    allow_causal_proxy_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dense ``(features [T, N, 74] float32, mask [T, N, 74] uint8)`` strictly causally.

    Processes assets in chunks of ``asset_chunk_size`` on ``device`` inside
    ``autocast(enabled=False)`` with FP64 accumulation, producing bit-identical results regardless
    of ``asset_chunk_size``.
    """
    prep = _prepare_inputs(
        open_p,
        high_p,
        low_p,
        close_p,
        volume,
        dollar_vol=dollar_vol,
        raw_close=raw_close,
        session_epochs=session_epochs,
        factor_returns=factor_returns,
        carry_fundamentals=carry_fundamentals,
        quality_fundamentals=quality_fundamentals,
        sector_ids=sector_ids,
    )
    t_len, n_a = prep["shape"]
    out_f = np.zeros((t_len, n_a, TA_STAT_FACTOR_DIM), dtype=np.float32)
    out_m = np.zeros((t_len, n_a, TA_STAT_FACTOR_DIM), dtype=np.uint8)
    if t_len == 0 or n_a == 0:
        return out_f, out_m

    dev = torch.device(device)
    chunk_n = max(1, int(asset_chunk_size))
    aux_keys = (
        "valid_bar",
        "mom_12_1",
        "vol_63d",
        "idiovol_63d",
        "rev_21d",
        "beta_mkt",
        "sharpe_63d",
        "dv_growth_21_63",
    )
    aux_np: dict[str, np.ndarray] = {
        "valid_bar": np.zeros((t_len, n_a), dtype=bool),
        **{
            k: np.full((t_len, n_a), np.nan, dtype=np.float32) for k in aux_keys if k != "valid_bar"
        },
    }

    with torch.no_grad(), _autocast_off(dev):
        fac_t = _to_f64_tensor(prep["factors"], dev)
        for a0 in range(0, n_a, chunk_n):
            a1 = min(n_a, a0 + chunk_n)
            carry_ch = {k: _to_f64_tensor(v[:, a0:a1], dev) for k, v in prep["carry"].items()}
            rc_t = (
                _to_f64_tensor(prep["raw_close"][:, a0:a1], dev)
                if prep["raw_close"] is not None
                else None
            )
            f_ch, m_ch, aux_ch = _compute_asset_chunk_ts(
                _to_f64_tensor(prep["open"][:, a0:a1], dev),
                _to_f64_tensor(prep["high"][:, a0:a1], dev),
                _to_f64_tensor(prep["low"][:, a0:a1], dev),
                _to_f64_tensor(prep["close"][:, a0:a1], dev),
                _to_f64_tensor(prep["dollar_vol"][:, a0:a1], dev),
                rc_t,
                fac_t,
                carry_ch,
                allow_causal_proxy_fallback=allow_causal_proxy_fallback,
            )
            out_f[:, a0:a1, :68] = f_ch[:, :, :68].cpu().numpy()
            out_m[:, a0:a1, :68] = m_ch[:, :, :68].cpu().numpy()
            for ak in aux_keys:
                aux_np[ak][:, a0:a1] = aux_ch[ak].cpu().numpy()

    # Pass 2: cross-sectional channels 68..73 (session-by-session, exact)
    for t in range(t_len):
        cs_f, cs_m = _compute_cross_sectional_session(
            t,
            aux_np,
            prep["quality"],
            prep["sector_ids"],
            allow_causal_proxy_fallback=allow_causal_proxy_fallback,
        )
        out_f[t, :, 68:74] = cs_f
        out_m[t, :, 68:74] = cs_m

    # Hard invariant: exact 0.0 where mask == 0, zero NaN/Inf
    out_f = np.where(out_m > 0, out_f, np.float32(0.0)).astype(np.float32, copy=False)
    if not bool(np.isfinite(out_f).all()):
        raise RuntimeError("ta_stat_factor_v14 produced non-finite values")
    return out_f, out_m


def materialize_ta_stat_factor_csr_v14(
    out_dir: Path | str,
    *,
    open_p: np.ndarray | torch.Tensor,
    high_p: np.ndarray | torch.Tensor,
    low_p: np.ndarray | torch.Tensor,
    close_p: np.ndarray | torch.Tensor,
    volume: np.ndarray | torch.Tensor,
    session_epochs: np.ndarray | Sequence[int],
    traded_mask: np.ndarray | None = None,
    dollar_vol: np.ndarray | torch.Tensor | None = None,
    raw_close: np.ndarray | torch.Tensor | None = None,
    factor_returns: np.ndarray | torch.Tensor | None = None,
    carry_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    quality_fundamentals: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    sector_ids: np.ndarray | Sequence[int] | None = None,
    tickers: Sequence[str] | None = None,
    tickers_subset: Sequence[str] | None = None,
    device: str | torch.device = "cpu",
    asset_chunk_size: int = 128,
    allow_causal_proxy_fallback: bool = True,
    allow_dead_columns: bool = False,
    bitpack_mask: bool = True,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream-materialize ``ta_stat_factor_v14`` directly to sparse CSR ``v14_csr_block_1``.

    Avoids ever allocating dense ``[T, N, 74]`` in RAM by scattering each asset chunk straight
    into memory-mapped CSR ``features.npy`` (and bit-packed ``mask.npy``) over ``traded_mask``
    cells only, then finalizing via :func:`finalize_csr_feature_block`.
    """
    root = refuse_sealed_path(out_dir)
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"ta_stat_factor_v14 {root.name}")

    prep = _prepare_inputs(
        open_p,
        high_p,
        low_p,
        close_p,
        volume,
        dollar_vol=dollar_vol,
        raw_close=raw_close,
        session_epochs=se,
        factor_returns=factor_returns,
        carry_fundamentals=carry_fundamentals,
        quality_fundamentals=quality_fundamentals,
        sector_ids=sector_ids,
    )
    t_len, n_a = prep["shape"]

    if traded_mask is not None:
        active = np.asarray(traded_mask, dtype=bool)
        if active.shape != (t_len, n_a):
            raise ValueError(f"traded_mask shape {active.shape} != {(t_len, n_a)}")
    else:
        active = (
            np.isfinite(prep["open"])
            & np.isfinite(prep["high"])
            & np.isfinite(prep["low"])
            & np.isfinite(prep["close"])
            & (prep["open"] > 0.0)
            & (prep["high"] > 0.0)
            & (prep["low"] > 0.0)
            & (prep["close"] > 0.0)
            & (prep["high"] >= prep["low"])
        )

    # Build CSR structure [indptr, asset_ids] strictly in session-major, asset-sorted order
    row_counts = active.sum(axis=1, dtype=np.int64)
    indptr = np.zeros(t_len + 1, dtype=np.int64)
    np.cumsum(row_counts, out=indptr[1:])
    nnz = int(indptr[-1])
    nz_t, nz_a = np.nonzero(active)
    asset_ids = nz_a.astype(np.int32, copy=False)

    # Build per-asset active (t_indices, csr_indices) in a single O(NNZ) pass via argsort on nz_a
    order_a = np.argsort(nz_a, kind="mergesort")
    sorted_a = nz_a[order_a]
    sorted_t = nz_t[order_a]
    csr_idx_sorted = order_a.astype(np.int64)
    a_splits = np.searchsorted(sorted_a, np.arange(n_a + 1))

    root.mkdir(parents=True, exist_ok=True)
    tmp_feat_p = root / f".features.{os.getpid()}.tmp.npy"
    tmp_mask_raw_p = root / f".mask_unpacked.{os.getpid()}.tmp.npy"

    feat_mm = np.lib.format.open_memmap(
        str(tmp_feat_p), mode="w+", dtype=np.float32, shape=(nnz, TA_STAT_FACTOR_DIM)
    )
    mask_mm = np.lib.format.open_memmap(
        str(tmp_mask_raw_p), mode="w+", dtype=np.uint8, shape=(nnz, TA_STAT_FACTOR_DIM)
    )

    dev = torch.device(device)
    chunk_n = max(1, int(asset_chunk_size))
    aux_keys = (
        "valid_bar",
        "mom_12_1",
        "vol_63d",
        "idiovol_63d",
        "rev_21d",
        "beta_mkt",
        "sharpe_63d",
        "dv_growth_21_63",
    )
    aux_np: dict[str, np.ndarray] = {
        "valid_bar": np.zeros((t_len, n_a), dtype=bool),
        **{
            k: np.full((t_len, n_a), np.nan, dtype=np.float32) for k in aux_keys if k != "valid_bar"
        },
    }

    try:
        with torch.no_grad(), _autocast_off(dev):
            fac_t = _to_f64_tensor(prep["factors"], dev)
            for a0 in range(0, n_a, chunk_n):
                a1 = min(n_a, a0 + chunk_n)
                carry_ch = {k: _to_f64_tensor(v[:, a0:a1], dev) for k, v in prep["carry"].items()}
                rc_t = (
                    _to_f64_tensor(prep["raw_close"][:, a0:a1], dev)
                    if prep["raw_close"] is not None
                    else None
                )
                f_ch_t, m_ch_t, aux_ch = _compute_asset_chunk_ts(
                    _to_f64_tensor(prep["open"][:, a0:a1], dev),
                    _to_f64_tensor(prep["high"][:, a0:a1], dev),
                    _to_f64_tensor(prep["low"][:, a0:a1], dev),
                    _to_f64_tensor(prep["close"][:, a0:a1], dev),
                    _to_f64_tensor(prep["dollar_vol"][:, a0:a1], dev),
                    rc_t,
                    fac_t,
                    carry_ch,
                    allow_causal_proxy_fallback=allow_causal_proxy_fallback,
                )
                f_ch = f_ch_t[:, :, :68].cpu().numpy()
                m_ch = m_ch_t[:, :, :68].cpu().numpy()
                for ak in aux_keys:
                    aux_np[ak][:, a0:a1] = aux_ch[ak].cpu().numpy()

                # Scatter only active CSR rows for assets in [a0, a1)
                c_lo, c_hi = int(a_splits[a0]), int(a_splits[a1])
                if c_hi > c_lo:
                    loc_t = sorted_t[c_lo:c_hi]
                    loc_a = sorted_a[c_lo:c_hi] - a0
                    dst = csr_idx_sorted[c_lo:c_hi]
                    feat_mm[dst, :68] = f_ch[loc_t, loc_a]
                    mask_mm[dst, :68] = m_ch[loc_t, loc_a]

        # Pass 2: cross-sectional channels 68..73 written contiguously per session
        for t in range(t_len):
            lo, hi = int(indptr[t]), int(indptr[t + 1])
            if hi <= lo:
                continue
            cs_f, cs_m = _compute_cross_sectional_session(
                t,
                aux_np,
                prep["quality"],
                prep["sector_ids"],
                allow_causal_proxy_fallback=allow_causal_proxy_fallback,
            )
            a_row = asset_ids[lo:hi]
            feat_mm[lo:hi, 68:74] = cs_f[a_row]
            mask_mm[lo:hi, 68:74] = cs_m[a_row]

        feat_mm.flush()
        mask_mm.flush()

        # Bit-pack mask streaming in slabs -> final mask.npy
        packed_bytes = (TA_STAT_FACTOR_DIM + 7) // 8
        tmp_mask_p = root / f".mask.{os.getpid()}.tmp.npy"
        if bitpack_mask:
            packed_mm = np.lib.format.open_memmap(
                str(tmp_mask_p), mode="w+", dtype=np.uint8, shape=(nnz, packed_bytes)
            )
            slab = 250_000
            for lo in range(0, nnz, slab):
                hi = min(nnz, lo + slab)
                m_sl = np.asarray(mask_mm[lo:hi], dtype=np.uint8)
                # Enforce exact 0.0 where mask == 0
                f_sl = np.asarray(feat_mm[lo:hi], dtype=np.float32)
                bad = (m_sl == 0) & (f_sl != 0.0)
                if bool(bad.any()):
                    f_sl = np.where(m_sl > 0, f_sl, np.float32(0.0)).astype(np.float32)
                    feat_mm[lo:hi] = f_sl
                packed_mm[lo:hi] = pack_mask_bits(m_sl)
            feat_mm.flush()
            packed_mm.flush()
            del packed_mm
        else:
            os.replace(tmp_mask_raw_p, tmp_mask_p)

        del feat_mm, mask_mm
        if tmp_mask_raw_p.exists():
            tmp_mask_raw_p.unlink()

        for fname, arr in (("indptr.npy", indptr), ("asset_ids.npy", asset_ids)):
            tmp_p = root / f".{fname}.{os.getpid()}.tmp.npy"
            np.save(tmp_p, np.ascontiguousarray(arr))
            os.replace(tmp_p, root / fname)
        os.replace(tmp_feat_p, root / "features.npy")
        os.replace(tmp_mask_p, root / "mask.npy")
    except Exception:
        for p in (tmp_feat_p, tmp_mask_raw_p, root / f".mask.{os.getpid()}.tmp.npy"):
            if p.exists():
                p.unlink()
        raise

    return finalize_csr_feature_block(
        root,
        feature_names=TA_STAT_FACTOR_NAMES,
        session_epochs=se,
        feat_shape=(TA_STAT_FACTOR_DIM,),
        mask_shape=(TA_STAT_FACTOR_DIM,),
        n_assets=n_a,
        bitpack_mask=bitpack_mask,
        tickers=tickers,
        tickers_subset=tickers_subset,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )
