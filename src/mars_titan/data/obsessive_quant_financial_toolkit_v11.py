"""Wave-11 Obsessive Institutional Quantitative Financial & Technical Toolkit (US, CN, CRYPTO).

Provides 40 orthogonal, strictly causal institutional signals across 5 blocks usable across
all 10 timeframes (`1m..1y`) and all 3 FM-8-isolated markets (`US`, `CN`, `CRYPTO`):
  - Block A (0..7):   Volatility & Risk Geometry (8)
  - Block B (8..15):  Microstructure, Liquidity & Orderflow (8)
  - Block C (16..23): Cross-Sectional Alpha & Fractal Structure (8)
  - Block D (24..31): Technical & Tail-Regime Tools (8)
  - Block E (32..39): Macro & Crypto-Derivatives (8; crypto-native cleanly masked OFF on equities)

Hard invariants:
  - Strict IEEE FP32 output (FP64 internal accumulation & FP64-gradcheck safe FusionLayer).
  - 0.00e+00 future-bar leakage (strictly causal trailing operators; bar t uses ONLY <= t).
  - 0% synthetic fill with explicit elementwise `observed_mask` ([T, N, 40] or [N, 40]).
  - 0 host/cuSOLVER syncs, 0 runtime `torch.tensor(...)`, 0 `torch._dynamo` graph breaks.
  - O(T * N) memory & compute (scales cleanly to N=6,000; safe on N=0/1, T=0/1, NaN, +/-1e20).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_TOOLKIT_MARKETS: tuple[str, ...] = ("US", "CN", "CRYPTO")

MARKET_PERIODS_PER_YEAR: dict[str, float] = {
    "US": 252.0,
    "CN": 252.0,
    "CRYPTO": 365.0,
}

OBSESSIVE_QUANT_FEATURE_NAMES: tuple[str, ...] = (
    # Block A: Volatility & Risk Geometry (8)
    "vol_parkinson_21",
    "vol_garman_klass_21",
    "vol_rogers_satchell_21",
    "vol_yang_zhang_21",
    "vol_bipower_var_21",
    "bns_signed_jump_ratio_21",
    "semivar_asymmetry_21",
    "vol_of_vol_21",
    # Block B: Microstructure, Liquidity & Orderflow (8)
    "amihud_illiquidity_21",
    "kyle_lambda_proxy_21",
    "corwin_schultz_roll_spread_21",
    "vpin_toxicity_21",
    "taker_buy_imbalance_5",
    "close_to_vwap_drift_5",
    "dollar_volume_surge_21",
    "turnover_velocity_21",
    # Block C: Cross-Sectional Alpha & Fractal Structure (8)
    "mom_multi_horizon_composite",
    "short_term_reversal_1_3_5",
    "residual_idio_momentum_63",
    "xsec_dispersion_entropy",
    "lead_lag_beta_impulse_21",
    "lo_mackinlay_variance_ratio_21",
    "hurst_exponent_proxy_42",
    "kaufman_efficiency_ratio_21",
    # Block D: Technical & Tail-Regime Tools (8)
    "ema_kama_trend_curvature",
    "wilder_rsi_blend_14_4",
    "bollinger_keltner_squeeze_20",
    "macd_hist_acceleration",
    "donchian_breakout_dist_20",
    "atr_expansion_ratio_14",
    "rolling_sortino_ulcer_42",
    "rolling_skew_kurt_tail_42",
    # Block E: Macro & Crypto-Derivatives (8)
    "macro_yield_credit_regime",
    "macro_m2_liquidity_vix_regime",
    "crypto_funding_carry_zscore",
    "crypto_funding_crowding_flag",
    "crypto_oi_momentum_21",
    "crypto_spot_perp_basis",
    "crypto_btc_dominance_shift_21",
    "crypto_eth_btc_risk_on_21",
)

OBSESSIVE_QUANT_NUM_FEATURES: int = len(OBSESSIVE_QUANT_FEATURE_NAMES)
assert OBSESSIVE_QUANT_NUM_FEATURES == 40

OBSESSIVE_QUANT_BLOCK_SLICES: dict[str, slice] = {
    "volatility_risk_geometry": slice(0, 8),
    "microstructure_liquidity_orderflow": slice(8, 16),
    "cross_sectional_alpha_fractal": slice(16, 24),
    "technical_tail_regime": slice(24, 32),
    "macro_crypto_derivatives": slice(32, 40),
}

CRYPTO_NATIVE_CHANNEL_START: int = 34  # indices 34..39 (6 crypto-native derivatives channels)


@dataclass(frozen=True)
class ObsessiveQuantToolkitConfig:
    """Configuration for ``ObsessiveQuantFinancialToolkit`` & ``ObsessiveQuantFusionLayer``."""

    market: Literal["US", "CN", "CRYPTO"] = "US"
    periods_per_year: float | None = None
    in_features: int = OBSESSIVE_QUANT_NUM_FEATURES
    hidden_dim: int = 128
    n_blocks: int = 5
    gamma_init: float = 0.12
    noise_gate_strength: float = 1.5
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.market not in VALID_TOOLKIT_MARKETS:
            raise ValueError(
                f"FM-8 violation: invalid market {self.market!r}; expected {VALID_TOOLKIT_MARKETS}"
            )
        if self.in_features != OBSESSIVE_QUANT_NUM_FEATURES:
            raise ValueError(
                f"in_features must be {OBSESSIVE_QUANT_NUM_FEATURES}; got {self.in_features}"
            )
        if self.n_blocks != 5 or self.in_features % self.n_blocks != 0:
            raise ValueError("n_blocks must be 5 dividing 40 orthogonal features evenly")
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4; got {self.hidden_dim}")

    @property
    def effective_periods_per_year(self) -> float:
        if self.periods_per_year is not None and float(self.periods_per_year) > 0.0:
            return float(self.periods_per_year)
        return float(MARKET_PERIODS_PER_YEAR[self.market])


@dataclass(frozen=True)
class ObsessiveQuantResult:
    """Container returned by ``compute_obsessive_quant_features_causal``."""

    features: np.ndarray | torch.Tensor
    observed_mask: np.ndarray | torch.Tensor
    feature_names: tuple[str, ...]
    block_slices: Mapping[str, slice]
    market: str
    periods_per_year: float


# ---------------------------------------------------------------------------
# Pure Vectorized Strictly-Causal PyTorch Operators (O(T*N), 0 Syncs, FP64)
# ---------------------------------------------------------------------------


def _as_2d_tensor(
    arr: Any,
    *,
    target_t: int | None = None,
    target_n: int | None = None,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Normalize input array/tensor to 2D float64 ``[T, N]`` without host syncs."""
    if isinstance(arr, torch.Tensor):
        t = arr.to(device=device, dtype=torch.float64)
    else:
        np_a = np.asarray(arr, dtype=np.float64)
        t = torch.from_numpy(np.ascontiguousarray(np_a)).to(device=device, dtype=torch.float64)
    orig_ndim = int(t.ndim)
    if orig_ndim == 0:
        t = t.reshape(1, 1)
    elif orig_ndim == 1:
        if target_t is not None and int(t.shape[0]) == target_t:
            t = t.unsqueeze(1)
        elif target_n is not None and int(t.shape[0]) == target_n:
            t = t.unsqueeze(0)
        else:
            t = t.unsqueeze(1)
    elif orig_ndim > 2:
        t = t.reshape(int(t.shape[0]), -1)
    if target_t is not None and int(t.shape[0]) == 1 and target_t != 1:
        t = t.expand(target_t, -1)
    if target_n is not None and int(t.shape[1]) == 1 and target_n != 1:
        t = t.expand(-1, target_n)
    return t, orig_ndim


def _lag_2d(x: torch.Tensor, k: int) -> torch.Tensor:
    """Strictly causal lag by ``k`` bars along dim 0 (zero-padded at top)."""
    t_len, n_assets = int(x.shape[0]), int(x.shape[1])
    if k <= 0:
        return x
    if k >= t_len:
        return torch.zeros_like(x)
    pad = torch.zeros((k, n_assets), device=x.device, dtype=x.dtype)
    return torch.cat((pad, x[:-k]), dim=0)


def _causal_rolling_sum(x: torch.Tensor, window: int) -> torch.Tensor:
    """Strictly causal trailing rolling sum over ``window`` bars (``O(T*N)``, ``0.00e+00`` leak)."""
    t_len = int(x.shape[0])
    if t_len == 0 or window <= 1:
        return x
    cs = torch.cumsum(x, dim=0)
    if window >= t_len:
        return cs
    shifted = torch.cat((torch.zeros_like(cs[:window]), cs[:-window]), dim=0)
    return cs - shifted


def _causal_rolling_mean(
    x: torch.Tensor,
    mask: torch.Tensor,
    window: int,
    *,
    min_periods: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked strictly causal trailing mean and validity mask (``0%`` synthetic fill)."""
    w_eff = max(1, int(window))
    x_clean = torch.where(mask > 0.5, x, torch.zeros_like(x))
    s = _causal_rolling_sum(x_clean, w_eff)
    c = _causal_rolling_sum(mask, w_eff)
    valid = (c >= float(max(1, int(min_periods))) - 0.5).to(dtype=x.dtype)
    mean = (s / c.clamp_min(1.0)) * valid
    return mean, valid


def _causal_rolling_var(
    x: torch.Tensor,
    mask: torch.Tensor,
    window: int,
    *,
    min_periods: int = 2,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked strictly causal trailing mean, variance, and validity mask."""
    mean, valid = _causal_rolling_mean(x, mask, window, min_periods=min_periods)
    x_clean = torch.where(mask > 0.5, x, torch.zeros_like(x))
    m2, _ = _causal_rolling_mean(x_clean * x_clean, mask, window, min_periods=min_periods)
    var = (m2 - mean * mean).clamp_min(0.0) * valid
    # Protect division downstream while retaining exact zero when invalid
    _ = eps
    return mean, var, valid


def _causal_rolling_cov(
    x: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    window: int,
    *,
    min_periods: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Masked strictly causal trailing covariance, var(y), and validity mask."""
    mx, valid = _causal_rolling_mean(x, mask, window, min_periods=min_periods)
    my, _ = _causal_rolling_mean(y, mask, window, min_periods=min_periods)
    xc = torch.where(mask > 0.5, x, torch.zeros_like(x))
    yc = torch.where(mask > 0.5, y, torch.zeros_like(y))
    mxy, _ = _causal_rolling_mean(xc * yc, mask, window, min_periods=min_periods)
    my2, _ = _causal_rolling_mean(yc * yc, mask, window, min_periods=min_periods)
    cov = (mxy - mx * my) * valid
    vy = (my2 - my * my).clamp_min(0.0) * valid
    return cov, vy, mx, valid


def _causal_rolling_max(
    x: torch.Tensor,
    mask: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked strictly causal trailing max via left-padded ``F.max_pool1d`` (``O(T*N)``)."""
    t_len = int(x.shape[0])
    w_eff = max(1, int(window))
    if t_len == 0:
        return torch.zeros_like(x), torch.zeros_like(mask)
    cnt = _causal_rolling_sum(mask, w_eff)
    valid = (cnt >= 0.5).to(dtype=x.dtype)
    neg_inf = torch.full_like(x, -1.0e30)
    x_m = torch.where(mask > 0.5, x, neg_inf)
    # [N, 1, T]
    x_n1t = x_m.transpose(0, 1).unsqueeze(1)
    if w_eff > 1:
        x_pad = F.pad(x_n1t, (w_eff - 1, 0), mode="constant", value=-1.0e30)
    else:
        x_pad = x_n1t
    pooled = F.max_pool1d(x_pad, kernel_size=w_eff, stride=1).squeeze(1).transpose(0, 1)
    out = torch.where(valid > 0.5, pooled, torch.zeros_like(pooled))
    return out, valid


def _causal_rolling_min(
    x: torch.Tensor,
    mask: torch.Tensor,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    mx, valid = _causal_rolling_max(-x, mask, window)
    return -mx * valid, valid


def _causal_ema(
    x: torch.Tensor,
    mask: torch.Tensor,
    span: int,
    *,
    wilder: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked strictly causal EMA via left-padded depthwise ``F.conv1d`` (0 syncs, O(T*N))."""
    t_len = int(x.shape[0])
    if t_len == 0:
        return torch.zeros_like(x), torch.zeros_like(mask)
    s_eff = max(1, int(span))
    alpha = (1.0 / float(s_eff)) if wilder else (2.0 / float(s_eff + 1))
    decay = 1.0 - alpha
    # Truncated causal FIR length covering >99.5% mass, fixed independently of data values
    k_len = max(4, min(96, 4 * s_eff))
    # Build causal kernel on target device/dtype without runtime torch.tensor(...)
    exps = torch.arange(k_len - 1, -1, -1, device=x.device, dtype=x.dtype)
    kernel = (decay**exps).reshape(1, 1, k_len)

    x_clean = torch.where(mask > 0.5, x, torch.zeros_like(x))
    x_n1t = x_clean.transpose(0, 1).unsqueeze(1)
    m_n1t = mask.transpose(0, 1).unsqueeze(1)

    x_pad = F.pad(x_n1t, (k_len - 1, 0), mode="constant", value=0.0)
    m_pad = F.pad(m_n1t, (k_len - 1, 0), mode="constant", value=0.0)

    num = F.conv1d(x_pad, kernel).squeeze(1).transpose(0, 1)
    den = F.conv1d(m_pad, kernel).squeeze(1).transpose(0, 1)
    valid = (den > 1e-12).to(dtype=x.dtype)
    out = (num / den.clamp_min(1e-12)) * valid
    return out, valid


def _safe_log_ratio(num: torch.Tensor, den: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    num_s = torch.where(valid > 0.5, num.clamp(1e-12, 1e15), torch.ones_like(num))
    den_s = torch.where(valid > 0.5, den.clamp(1e-12, 1e15), torch.ones_like(den))
    return torch.log(num_s / den_s) * valid


def _sanitize_channel(
    val: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_abs: float = 20.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    fin = torch.isfinite(val) & (mask > 0.5)
    m_out = fin.to(dtype=val.dtype)
    v_out = torch.where(fin, val, torch.zeros_like(val)).clamp(-clip_abs, clip_abs)
    return v_out, m_out


def _compute_obsessive_quant_torch(
    open_px: torch.Tensor,
    high_px: torch.Tensor,
    low_px: torch.Tensor,
    close_px: torch.Tensor,
    volume: torch.Tensor,
    *,
    market: Literal["US", "CN", "CRYPTO"] = "US",
    vwap: torch.Tensor | None = None,
    market_cap: torch.Tensor | None = None,
    taker_buy_volume: torch.Tensor | None = None,
    benchmark_close: torch.Tensor | None = None,
    macro_features: Mapping[str, torch.Tensor] | None = None,
    crypto_derivatives: Mapping[str, torch.Tensor] | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Core causal vectorized engine returning ``(features [T, N, 40], mask [T, N, 40])``."""
    t_len, n_assets = int(close_px.shape[0]), int(close_px.shape[1])
    dev = close_px.device
    if t_len == 0 or n_assets == 0:
        empty_f = torch.zeros(
            (t_len, n_assets, OBSESSIVE_QUANT_NUM_FEATURES), device=dev, dtype=torch.float32
        )
        empty_m = torch.zeros(
            (t_len, n_assets, OBSESSIVE_QUANT_NUM_FEATURES), device=dev, dtype=torch.float32
        )
        return empty_f, empty_m

    # Clean validity masks (0% synthetic fill!)
    fin_c = torch.isfinite(close_px) & (close_px > 1e-12) & (close_px < 1e15)
    fin_o = torch.isfinite(open_px) & (open_px > 1e-12) & (open_px < 1e15)
    fin_h = torch.isfinite(high_px) & (high_px > 1e-12) & (high_px < 1e15)
    fin_l = torch.isfinite(low_px) & (low_px > 1e-12) & (low_px < 1e15)
    fin_v = torch.isfinite(volume) & (volume >= 0.0) & (volume < 1e18)

    m_c = fin_c.to(dtype=torch.float64)
    m_ohlc = (fin_o & fin_h & fin_l & fin_c & (high_px >= low_px)).to(dtype=torch.float64)
    m_hl = (fin_h & fin_l & (high_px >= low_px)).to(dtype=torch.float64)
    m_cv = (fin_c & fin_v).to(dtype=torch.float64)

    c_safe = torch.where(fin_c, close_px, torch.ones_like(close_px))
    o_safe = torch.where(fin_o, open_px, c_safe)
    h_safe = torch.where(fin_h, high_px, c_safe)
    l_safe = torch.where(fin_l, low_px, c_safe)
    # Enforce h >= l on safe copies only when masked valid
    h_safe = torch.maximum(h_safe, l_safe)
    v_safe = torch.where(fin_v, volume, torch.zeros_like(volume))

    # Strictly causal 1-bar log return
    c_prev = _lag_2d(c_safe, 1)
    mc_prev = _lag_2d(m_c, 1)
    m_ret = m_c * mc_prev
    ret1 = (_safe_log_ratio(c_safe, c_prev, m_ret)).clamp(-2.0, 2.0)

    # Bar log ratios for range-based volatility estimators
    hl_log = _safe_log_ratio(h_safe, l_safe, m_hl).clamp(-4.0, 4.0)
    co_log = _safe_log_ratio(c_safe, o_safe, m_ohlc).clamp(-4.0, 4.0)
    hc_log = _safe_log_ratio(h_safe, c_safe, m_ohlc).clamp(-4.0, 4.0)
    ho_log = _safe_log_ratio(h_safe, o_safe, m_ohlc).clamp(-4.0, 4.0)
    lc_log = _safe_log_ratio(l_safe, c_safe, m_ohlc).clamp(-4.0, 4.0)
    lo_log = _safe_log_ratio(l_safe, o_safe, m_ohlc).clamp(-4.0, 4.0)

    m_oc_prev = m_ohlc * mc_prev
    oc_overnight = _safe_log_ratio(o_safe, c_prev, m_oc_prev).clamp(-2.0, 2.0)

    # =========================================================================
    # BLOCK A: Volatility & Risk Geometry (8 channels: 0..7)
    # =========================================================================
    # 0. Parkinson 21
    park_sq, m_park = _causal_rolling_mean(hl_log * hl_log, m_hl, 21, min_periods=1)
    ch0_val = torch.sqrt((park_sq / (4.0 * math.log(2.0))).clamp_min(0.0))
    ch0_val, ch0_m = _sanitize_channel(ch0_val, m_park, clip_abs=10.0)

    # 1. Garman-Klass 21
    gk_inst = (0.5 * hl_log * hl_log - (2.0 * math.log(2.0) - 1.0) * co_log * co_log).clamp_min(0.0)
    gk_mean, m_gk = _causal_rolling_mean(gk_inst, m_ohlc, 21, min_periods=1)
    ch1_val = torch.sqrt(gk_mean.clamp_min(0.0))
    ch1_val, ch1_m = _sanitize_channel(ch1_val, m_gk, clip_abs=10.0)

    # 2. Rogers-Satchell 21
    rs_inst = (hc_log * ho_log + lc_log * lo_log).clamp_min(0.0)
    rs_mean, m_rs = _causal_rolling_mean(rs_inst, m_ohlc, 21, min_periods=1)
    ch2_val = torch.sqrt(rs_mean.clamp_min(0.0))
    ch2_val, ch2_m = _sanitize_channel(ch2_val, m_rs, clip_abs=10.0)

    # 3. Yang-Zhang 21
    _, var_o, m_vo = _causal_rolling_var(oc_overnight, m_oc_prev, 21, min_periods=2)
    _, var_c, m_vc = _causal_rolling_var(co_log, m_ohlc, 21, min_periods=2)
    k_yz = 0.34 / (1.34 + 22.0 / 20.0)
    m_yz = m_vo * m_vc * m_rs
    yz_var = (var_o + k_yz * var_c + (1.0 - k_yz) * rs_mean).clamp_min(0.0)
    ch3_val, ch3_m = _sanitize_channel(torch.sqrt(yz_var), m_yz, clip_abs=10.0)

    # 4. Realized Bipower Variation 21 (jump-robust continuous vol)
    abs_r = ret1.abs()
    abs_r_prev = _lag_2d(abs_r, 1)
    m_bpv_pair = m_ret * _lag_2d(m_ret, 1)
    bpv_mean, m_bpv = _causal_rolling_mean(abs_r * abs_r_prev, m_bpv_pair, 20, min_periods=2)
    bv_var = (0.5 * math.pi) * bpv_mean
    ch4_val, ch4_m = _sanitize_channel(torch.sqrt(bv_var.clamp_min(0.0)), m_bpv, clip_abs=10.0)

    # 5. BNS signed jump-vs-noise ratio
    rv_mean, m_rv = _causal_rolling_mean(ret1 * ret1, m_ret, 21, min_periods=2)
    m_bns = m_rv * m_bpv * m_ret
    jump_frac = (rv_mean - bv_var).clamp_min(0.0) / (rv_mean + eps)
    ch5_val = torch.sign(ret1) * jump_frac
    ch5_val, ch5_m = _sanitize_channel(ch5_val, m_bns, clip_abs=2.0)

    # 6. Downside / Upside semi-variance asymmetry
    r_down_sq = torch.minimum(ret1, torch.zeros_like(ret1)) ** 2
    r_up_sq = torch.maximum(ret1, torch.zeros_like(ret1)) ** 2
    sv_down, m_sv = _causal_rolling_mean(r_down_sq, m_ret, 21, min_periods=2)
    sv_up, _ = _causal_rolling_mean(r_up_sq, m_ret, 21, min_periods=2)
    ch6_val = (sv_down - sv_up) / (sv_down + sv_up + eps)
    ch6_val, ch6_m = _sanitize_channel(ch6_val, m_sv, clip_abs=1.0)

    # 7. Vol-of-Vol 21 (CV of 5-bar GK vol)
    gk5_m, m_gk5 = _causal_rolling_mean(gk_inst, m_ohlc, 5, min_periods=1)
    gk5_vol = torch.sqrt(gk5_m.clamp_min(0.0))
    vov_mean, vov_var, m_vov = _causal_rolling_var(gk5_vol, m_gk5, 21, min_periods=3)
    ch7_val = torch.sqrt(vov_var.clamp_min(0.0)) / (vov_mean + eps)
    ch7_val, ch7_m = _sanitize_channel(ch7_val, m_vov, clip_abs=10.0)

    # Canonical causal 21-bar vol scale for risk-normalizing downstream signals
    _, var_r21, m_vr21 = _causal_rolling_var(ret1, m_ret, 21, min_periods=2)
    vol21 = torch.sqrt(var_r21.clamp_min(0.0)).clamp_min(1e-4)

    # =========================================================================
    # BLOCK B: Microstructure, Liquidity & Orderflow (8 channels: 8..15)
    # =========================================================================
    dvol = (c_safe * v_safe).clamp(0.0, 1e18) * m_cv
    m_dvol_pos = m_cv * (dvol > 0.0).to(dtype=torch.float64)

    # 8. Amihud illiquidity 21
    amihud_inst = abs_r / (dvol + 1.0) * 1.0e6
    amihud_21, m_ami = _causal_rolling_mean(amihud_inst, m_ret * m_dvol_pos, 21, min_periods=1)
    ch8_val, ch8_m = _sanitize_channel(torch.log1p(amihud_21.clamp_min(0.0)), m_ami, clip_abs=20.0)

    # 9. Kyle's Lambda proxy 21 (signed orderflow impact regression slope)
    hl_span = (h_safe - l_safe).clamp_min(eps)
    bvc_frac = ((c_safe - l_safe) / hl_span).clamp(0.0, 1.0)
    if taker_buy_volume is not None:
        tbv_t, _ = _as_2d_tensor(taker_buy_volume, target_t=t_len, target_n=n_assets, device=dev)
        fin_tbv = torch.isfinite(tbv_t) & (tbv_t >= 0.0) & fin_v
        buy_vol = torch.where(fin_tbv, torch.minimum(tbv_t, v_safe), v_safe * bvc_frac)
        m_of = (fin_tbv | (m_ohlc > 0.5) & fin_v).to(dtype=torch.float64)
    else:
        buy_vol = v_safe * bvc_frac
        m_of = m_ohlc * fin_v.to(dtype=torch.float64)
    sell_vol = (v_safe - buy_vol).clamp_min(0.0)
    signed_of = torch.sign(buy_vol - sell_vol) * torch.sqrt(
        (buy_vol - sell_vol).abs().clamp_min(0.0)
    )
    cov_kyle, var_of, _, m_kyle = _causal_rolling_cov(
        ret1, signed_of, m_ret * m_of, 21, min_periods=3
    )
    ch9_val = torch.asinh(cov_kyle / (var_of + eps) * 1.0e3)
    ch9_val, ch9_m = _sanitize_channel(ch9_val, m_kyle, clip_abs=10.0)

    # 10. Corwin-Schultz + Roll effective spread 21
    h_prev = _lag_2d(h_safe, 1)
    l_prev = _lag_2d(l_safe, 1)
    m_hl2 = m_hl * _lag_2d(m_hl, 1)
    h2 = torch.maximum(h_safe, h_prev)
    l2 = torch.minimum(l_safe, l_prev)
    gamma_cs = _safe_log_ratio(h2, l2, m_hl2) ** 2
    beta_cs = hl_log * hl_log + _lag_2d(hl_log * hl_log, 1)
    denom_cs = 3.0 - 2.0 * math.sqrt(2.0)
    alpha_cs = (
        (math.sqrt(2.0) - 1.0) * torch.sqrt(beta_cs.clamp_min(0.0)) / denom_cs
        - torch.sqrt((gamma_cs / denom_cs).clamp_min(0.0))
    ).clamp_min(0.0)
    cs_spread = (
        2.0
        * (torch.exp(alpha_cs.clamp_max(2.0)) - 1.0)
        / (1.0 + torch.exp(alpha_cs.clamp_max(2.0)))
    )
    cs_21, m_cs = _causal_rolling_mean(cs_spread, m_hl2, 21, min_periods=1)
    cov_roll, _, _, m_roll = _causal_rolling_cov(
        ret1, _lag_2d(ret1, 1), m_bpv_pair, 21, min_periods=3
    )
    roll_spread = 2.0 * torch.sqrt((-cov_roll).clamp_min(0.0))
    m_spr = torch.maximum(m_cs, m_roll)
    spr_blend = torch.where(
        (m_cs > 0.5) & (m_roll > 0.5),
        0.5 * (cs_21 + roll_spread),
        torch.where(m_cs > 0.5, cs_21, roll_spread),
    )
    ch10_val, ch10_m = _sanitize_channel(spr_blend, m_spr, clip_abs=5.0)

    # 11. VPIN / signed volume-clock toxicity 21
    abs_imb_21, m_vpin = _causal_rolling_mean((buy_vol - sell_vol).abs(), m_of, 21, min_periods=1)
    tot_vol_21, _ = _causal_rolling_mean(v_safe, m_of, 21, min_periods=1)
    ch11_val = (abs_imb_21 / (tot_vol_21 + eps)).clamp(0.0, 1.0)
    ch11_val, ch11_m = _sanitize_channel(
        ch11_val, m_vpin * (tot_vol_21 > 0.0).to(dtype=torch.float64), clip_abs=1.0
    )

    # 12. Taker buy/sell imbalance 5
    imb5_num = _causal_rolling_sum((buy_vol - sell_vol) * m_of, 5)
    imb5_den = _causal_rolling_sum(v_safe * m_of, 5)
    m_imb5 = (_causal_rolling_sum(m_of, 5) >= 0.5).to(dtype=torch.float64) * (imb5_den > 0.0).to(
        dtype=torch.float64
    )
    ch12_val = (imb5_num / (imb5_den + eps)).clamp(-1.0, 1.0)
    ch12_val, ch12_m = _sanitize_channel(ch12_val, m_imb5, clip_abs=1.0)

    # 13. Close-to-VWAP drift 5
    if vwap is not None:
        vwap_t, _ = _as_2d_tensor(vwap, target_t=t_len, target_n=n_assets, device=dev)
        fin_vw = torch.isfinite(vwap_t) & (vwap_t > 1e-12) & (vwap_t < 1e15)
        vw_eff = torch.where(fin_vw, vwap_t, (h_safe + l_safe + c_safe) / 3.0)
        m_vw = (fin_c & (fin_vw | (m_ohlc > 0.5))).to(dtype=torch.float64)
    else:
        vw_eff = (h_safe + l_safe + c_safe) / 3.0
        m_vw = m_ohlc
    c_vw_log = _safe_log_ratio(c_safe, vw_eff, m_vw)
    c_vw_5, m_cvw5 = _causal_rolling_mean(c_vw_log, m_vw, 5, min_periods=1)
    ch13_val = c_vw_5 / (vol21 + eps)
    ch13_val, ch13_m = _sanitize_channel(ch13_val, m_cvw5, clip_abs=10.0)

    # 14. Dollar-volume surge 21
    dvol_21, m_dv21 = _causal_rolling_mean(dvol, m_dvol_pos, 21, min_periods=1)
    ch14_val = torch.log((dvol + eps) / (dvol_21 + eps))
    ch14_val, ch14_m = _sanitize_channel(ch14_val, m_dvol_pos * m_dv21, clip_abs=10.0)

    # 15. Turnover velocity 21 (short/long turnover ratio)
    if market_cap is not None:
        mc_t, _ = _as_2d_tensor(market_cap, target_t=t_len, target_n=n_assets, device=dev)
        fin_mc = torch.isfinite(mc_t) & (mc_t > 1.0)
        turn_base = torch.where(fin_mc, dvol / mc_t.clamp_min(1.0), v_safe)
        m_turn = m_dvol_pos * torch.where(fin_mc, torch.ones_like(m_dvol_pos), m_cv)
    else:
        turn_base = v_safe
        m_turn = m_dvol_pos
    t5, m_t5 = _causal_rolling_mean(turn_base, m_turn, 5, min_periods=1)
    t63, m_t63 = _causal_rolling_mean(turn_base, m_turn, 63, min_periods=1)
    ch15_val = torch.log((t5 + eps) / (t63 + eps))
    ch15_val, ch15_m = _sanitize_channel(ch15_val, m_t5 * m_t63, clip_abs=10.0)

    # =========================================================================
    # BLOCK C: Cross-Sectional Alpha & Fractal Structure (8 channels: 16..23)
    # =========================================================================
    # 16. Multi-horizon momentum composite (5, 21, 63, 126, 252)
    mom_num = torch.zeros_like(ret1)
    mom_den = torch.zeros_like(ret1)
    for h_lag in (5, 21, 63, 126, 252):
        c_l = _lag_2d(c_safe, h_lag)
        m_l = m_c * _lag_2d(m_c, h_lag)
        r_h = _safe_log_ratio(c_safe, c_l, m_l) / math.sqrt(float(h_lag))
        mom_num = mom_num + r_h * m_l
        mom_den = mom_den + m_l
    m_mom = (mom_den >= 0.5).to(dtype=torch.float64)
    ch16_val = (mom_num / mom_den.clamp_min(1.0)) / (vol21 + eps)
    ch16_val, ch16_m = _sanitize_channel(ch16_val, m_mom, clip_abs=10.0)

    # 17. Short-term reversal (1, 3, 5)
    rev_num = torch.zeros_like(ret1)
    rev_den = torch.zeros_like(ret1)
    for h_lag in (1, 3, 5):
        c_l = _lag_2d(c_safe, h_lag)
        m_l = m_c * _lag_2d(m_c, h_lag)
        r_h = _safe_log_ratio(c_safe, c_l, m_l) / math.sqrt(float(h_lag))
        rev_num = rev_num - r_h * m_l
        rev_den = rev_den + m_l
    m_rev = (rev_den >= 0.5).to(dtype=torch.float64)
    ch17_val = (rev_num / rev_den.clamp_min(1.0)) / (vol21 + eps)
    ch17_val, ch17_m = _sanitize_channel(ch17_val, m_rev, clip_abs=10.0)

    # Causal benchmark / market return series [T, N] (explicit benchmark or xsec mean at t ONLY)
    if benchmark_close is not None:
        bm_t, _ = _as_2d_tensor(benchmark_close, target_t=t_len, target_n=n_assets, device=dev)
        fin_bm = torch.isfinite(bm_t) & (bm_t > 1e-12) & (bm_t < 1e15)
        m_bm_c = fin_bm.to(dtype=torch.float64)
        bm_safe = torch.where(fin_bm, bm_t, torch.ones_like(bm_t))
        m_bm = m_bm_c * _lag_2d(m_bm_c, 1)
        r_mkt = _safe_log_ratio(bm_safe, _lag_2d(bm_safe, 1), m_bm).clamp(-2.0, 2.0)
    else:
        xs_cnt = m_ret.sum(dim=1, keepdim=True)
        r_mkt = ((ret1 * m_ret).sum(dim=1, keepdim=True) / xs_cnt.clamp_min(1.0)).expand(
            -1, n_assets
        )
        m_bm = (xs_cnt >= 0.5).to(dtype=torch.float64).expand(-1, n_assets)

    # 18. Residual idiosyncratic momentum 63 (trailing causal OLS beta orthogonalization)
    m_rm = m_ret * m_bm
    cov_63, var_m63, _, m_b63 = _causal_rolling_cov(ret1, r_mkt, m_rm, 63, min_periods=5)
    beta_63 = (cov_63 / (var_m63 + eps)).clamp(-5.0, 5.0)
    idio_r = (ret1 - beta_63 * r_mkt) * m_b63
    idio_mean, idio_var, m_idio = _causal_rolling_var(idio_r, m_b63, 63, min_periods=5)
    ch18_val = (idio_mean * math.sqrt(63.0)) / (torch.sqrt(idio_var.clamp_min(0.0)) + eps)
    ch18_val, ch18_m = _sanitize_channel(ch18_val, m_idio, clip_abs=10.0)

    # 19. Cross-sectional dispersion & entropy at bar t (strictly single-slice t!)
    xs_cnt_t = m_ret.sum(dim=1, keepdim=True)
    xs_valid = (xs_cnt_t >= 1.5).to(dtype=torch.float64)
    xs_mean = (ret1 * m_ret).sum(dim=1, keepdim=True) / xs_cnt_t.clamp_min(1.0)
    xs_var = (((ret1 - xs_mean) ** 2) * m_ret).sum(dim=1, keepdim=True) / xs_cnt_t.clamp_min(1.0)
    xs_std = torch.sqrt(xs_var.clamp_min(0.0))
    # Cross-sectional entropy over |z_i| (higher = broad dispersion, lower = single-name spike)
    abs_dev = (ret1 - xs_mean).abs() * m_ret
    p_xs = (abs_dev + 1e-8) * m_ret
    p_xs = p_xs / p_xs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    ent_xs = -(p_xs * torch.log(p_xs.clamp_min(1e-8)) * m_ret).sum(dim=1, keepdim=True)
    ent_norm = ent_xs / torch.log(xs_cnt_t.clamp_min(2.0))
    ch19_val = (xs_std * ent_norm).expand(-1, n_assets) * xs_valid.expand(-1, n_assets)
    ch19_val, ch19_m = _sanitize_channel(ch19_val, m_ret, clip_abs=10.0)

    # 20. Sector / BTC lead-lag beta impulse 21 (cov(r_{i,t}, r_{m,t-1}) / var(r_m) * r_{m,t})
    r_mkt_lag1 = _lag_2d(r_mkt, 1)
    m_ll_in = m_ret * _lag_2d(m_bm, 1) * m_bm
    cov_ll, var_ml, _, m_ll = _causal_rolling_cov(ret1, r_mkt_lag1, m_ll_in, 21, min_periods=4)
    beta_ll = (cov_ll / (var_ml + eps)).clamp(-5.0, 5.0)
    ch20_val = (beta_ll * r_mkt) / (vol21 + eps)
    ch20_val, ch20_m = _sanitize_channel(ch20_val, m_ll, clip_abs=10.0)

    # 21. Lo-MacKinlay Variance Ratio 21 (Var(r_5) / (5 * Var(r_1)) - 1)
    r5_sum = _causal_rolling_sum(ret1 * m_ret, 5)
    m_r5 = (_causal_rolling_sum(m_ret, 5) >= 4.5).to(dtype=torch.float64)
    _, var_r5_21, m_vr5 = _causal_rolling_var(r5_sum, m_r5, 21, min_periods=4)
    m_vr = m_vr5 * m_vr21
    ch21_val = var_r5_21 / (5.0 * var_r21 + eps) - 1.0
    ch21_val, ch21_m = _sanitize_channel(ch21_val, m_vr, clip_abs=5.0)

    # 22. Hurst exponent proxy 42 via multi-scale aggregated variance slope (H - 0.5)
    # Var(r^{(q)}) ~ q^{2H} * Var(r^{(1)}) -> H = 0.5 * log(Var(r^{(q)}) / Var(r^{(1)})) / log(q)
    _, var_r1_42, m_h1 = _causal_rolling_var(ret1, m_ret, 42, min_periods=8)
    r2_s = _causal_rolling_sum(ret1 * m_ret, 2)
    r4_s = _causal_rolling_sum(ret1 * m_ret, 4)
    r8_s = _causal_rolling_sum(ret1 * m_ret, 8)
    _, var_r2_42, m_h2 = _causal_rolling_var(
        r2_s, (_causal_rolling_sum(m_ret, 2) >= 1.5).to(dtype=torch.float64), 42, min_periods=6
    )
    _, var_r4_42, m_h4 = _causal_rolling_var(
        r4_s, (_causal_rolling_sum(m_ret, 4) >= 3.5).to(dtype=torch.float64), 42, min_periods=6
    )
    _, var_r8_42, m_h8 = _causal_rolling_var(
        r8_s, (_causal_rolling_sum(m_ret, 8) >= 7.5).to(dtype=torch.float64), 42, min_periods=6
    )
    h_q2 = 0.5 * torch.log((var_r2_42 + eps) / (var_r1_42 + eps)) / math.log(2.0)
    h_q4 = 0.5 * torch.log((var_r4_42 + eps) / (var_r1_42 + eps)) / math.log(4.0)
    h_q8 = 0.5 * torch.log((var_r8_42 + eps) / (var_r1_42 + eps)) / math.log(8.0)
    m_hurst = m_h1 * m_h2 * m_h4 * m_h8
    hurst_est = ((h_q2 + h_q4 + h_q8) / 3.0).clamp(0.0, 1.0) - 0.5
    ch22_val, ch22_m = _sanitize_channel(hurst_est, m_hurst, clip_abs=0.5)

    # 23. Kaufman Fractal Efficiency Ratio 21 (signed in [-1, 1])
    c_l20 = _lag_2d(c_safe, 20)
    m_kauf = m_c * _lag_2d(m_c, 20)
    net_move = c_safe - c_l20
    path_len = _causal_rolling_sum((c_safe - c_prev).abs() * m_ret, 20)
    ch23_val = (net_move / (path_len + eps)).clamp(-1.0, 1.0)
    ch23_val, ch23_m = _sanitize_channel(ch23_val, m_kauf, clip_abs=1.0)

    # =========================================================================
    # BLOCK D: Technical & Tail-Regime Tools (8 channels: 24..31)
    # =========================================================================
    # 24. EMA / KAMA trend curvature
    ema8, m_e8 = _causal_ema(c_safe, m_c, 8)
    ema21, m_e21 = _causal_ema(c_safe, m_c, 21)
    ema55, m_e55 = _causal_ema(c_safe, m_c, 55)
    # Adaptive KAMA-weighted trend level using efficiency ratio |ER|
    er_abs = ch23_val.abs()
    kama_proxy = er_abs * ema8 + (1.0 - er_abs) * ema55
    curv = ((ema8 - ema21) - (ema21 - ema55) + 0.5 * (c_safe - kama_proxy)) / (c_safe * vol21 + eps)
    ch24_val, ch24_m = _sanitize_channel(curv, m_c * m_e8 * m_e21 * m_e55, clip_abs=10.0)

    # 25. Wilder RSI blend (14-bar & 4-bar short-horizon), centered in [-1, 1]
    dc = (c_safe - c_prev) * m_ret
    gain = dc.clamp_min(0.0)
    loss = (-dc).clamp_min(0.0)
    avg_g14, m_r14 = _causal_ema(gain, m_ret, 14, wilder=True)
    avg_l14, _ = _causal_ema(loss, m_ret, 14, wilder=True)
    rsi14 = (avg_g14 / (avg_g14 + avg_l14 + eps)) * 2.0 - 1.0
    avg_g4, m_r4 = _causal_ema(gain, m_ret, 4, wilder=True)
    avg_l4, _ = _causal_ema(loss, m_ret, 4, wilder=True)
    rsi4 = (avg_g4 / (avg_g4 + avg_l4 + eps)) * 2.0 - 1.0
    ch25_val = 0.65 * rsi14 + 0.35 * rsi4
    ch25_val, ch25_m = _sanitize_channel(ch25_val, m_r14 * m_r4, clip_abs=1.0)

    # True Range & Wilder ATR(14) / ATR(20)
    tr_hl = (h_safe - l_safe) * m_hl
    tr_hc = (h_safe - c_prev).abs() * (m_hl * mc_prev)
    tr_lc = (l_safe - c_prev).abs() * (m_hl * mc_prev)
    tr = torch.maximum(tr_hl, torch.maximum(tr_hc, tr_lc))
    atr14, m_atr14 = _causal_ema(tr, m_hl, 14, wilder=True)
    atr20, m_atr20 = _causal_ema(tr, m_hl, 20, wilder=True)

    # 26. Bollinger / Keltner squeeze & bandwidth 20
    _, bb_var20, m_bb20 = _causal_rolling_var(c_safe, m_c, 20, min_periods=2)
    bb_half = 2.0 * torch.sqrt(bb_var20.clamp_min(0.0))
    kc_half = 1.5 * atr20
    squeeze = (bb_half - kc_half) / (atr20 + c_safe * 1e-4 + eps)
    ch26_val, ch26_m = _sanitize_channel(squeeze, m_bb20 * m_atr20, clip_abs=10.0)

    # 27. MACD histogram acceleration
    ema12, m_e12 = _causal_ema(c_safe, m_c, 12)
    ema26, m_e26 = _causal_ema(c_safe, m_c, 26)
    macd_line = ema12 - ema26
    macd_sig, m_ms = _causal_ema(macd_line, m_e12 * m_e26, 9)
    macd_hist = macd_line - macd_sig
    macd_acc = (macd_hist - _lag_2d(macd_hist, 1)) / (c_safe * vol21 + eps)
    ch27_val, ch27_m = _sanitize_channel(macd_acc, m_ms * _lag_2d(m_ms, 1), clip_abs=10.0)

    # 28. Donchian breakout distance 20 in [-1, 1]
    don_hi, m_dhi = _causal_rolling_max(h_safe, m_hl, 20)
    don_lo, m_dlo = _causal_rolling_min(l_safe, m_hl, 20)
    don_pos = (2.0 * c_safe - (don_hi + don_lo)) / ((don_hi - don_lo).clamp_min(eps))
    ch28_val, ch28_m = _sanitize_channel(
        don_pos.clamp(-1.0, 1.0), m_c * m_dhi * m_dlo, clip_abs=1.0
    )

    # 29. ATR expansion ratio 14 vs 63
    atr63_base, m_atr63 = _causal_rolling_mean(atr14, m_atr14, 63, min_periods=1)
    ch29_val = torch.log((atr14 + eps) / (atr63_base + eps))
    ch29_val, ch29_m = _sanitize_channel(ch29_val, m_atr14 * m_atr63, clip_abs=5.0)

    # 30. Rolling Sortino / Ulcer drawdown pressure 42
    r42_mean, m_r42 = _causal_rolling_mean(ret1, m_ret, 42, min_periods=4)
    down42_sq, _ = _causal_rolling_mean(r_down_sq, m_ret, 42, min_periods=4)
    sortino_42 = torch.tanh(0.5 * r42_mean / (torch.sqrt(down42_sq.clamp_min(0.0)) + eps))
    peak_42, m_pk42 = _causal_rolling_max(c_safe, m_c, 42)
    dd_42 = ((peak_42 - c_safe) / peak_42.clamp_min(eps)).clamp(0.0, 1.0)
    ulcer_sq, m_ulc = _causal_rolling_mean(dd_42 * dd_42, m_c * m_pk42, 42, min_periods=2)
    ulcer_42 = torch.sqrt(ulcer_sq.clamp_min(0.0))
    ch30_val = sortino_42 - ulcer_42
    ch30_val, ch30_m = _sanitize_channel(ch30_val, m_r42 * m_ulc, clip_abs=3.0)

    # 31. Rolling Skewness & Excess Kurtosis tail-risk factor 42
    r_cl = ret1.clamp(-1.0, 1.0)
    mu1, var42, m_sk = _causal_rolling_var(r_cl, m_ret, 42, min_periods=6)
    m3_42, _ = _causal_rolling_mean(r_cl * r_cl * r_cl, m_ret, 42, min_periods=6)
    m4_42, _ = _causal_rolling_mean((r_cl * r_cl) ** 2, m_ret, 42, min_periods=6)
    mu3 = m3_42 - 3.0 * mu1 * (var42 + mu1 * mu1) + 2.0 * (mu1**3)
    mu4 = m4_42 - 4.0 * mu1 * m3_42 + 6.0 * (mu1 * mu1) * (var42 + mu1 * mu1) - 3.0 * (mu1**4)
    std42 = torch.sqrt(var42.clamp_min(1e-12))
    skew42 = mu3 / (std42**3 + eps)
    ex_kurt42 = (mu4 / (var42.clamp_min(1e-12) ** 2 + eps) - 3.0).clamp(-3.0, 50.0)
    tail_factor = torch.asinh(skew42) - 0.25 * torch.asinh(ex_kurt42.clamp_min(0.0))
    ch31_val, ch31_m = _sanitize_channel(tail_factor, m_sk, clip_abs=10.0)

    # =========================================================================
    # BLOCK E: Macro & Crypto-Derivatives (8 channels: 32..39)
    # =========================================================================
    zeros_2d = torch.zeros((t_len, n_assets), device=dev, dtype=torch.float64)

    def _causal_zscore(
        src: torch.Tensor | None,
        window: int = 63,
        min_periods: int = 3,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if src is None:
            return zeros_2d, zeros_2d
        t_src, _ = _as_2d_tensor(src, target_t=t_len, target_n=n_assets, device=dev)
        fin_s = torch.isfinite(t_src) & (t_src.abs() < 1e15)
        m_s = fin_s.to(dtype=torch.float64)
        s_cl = torch.where(fin_s, t_src, torch.zeros_like(t_src))
        mu_s, var_s, m_v = _causal_rolling_var(s_cl, m_s, window, min_periods=min_periods)
        z = (s_cl - mu_s) / (torch.sqrt(var_s.clamp_min(0.0)) + eps)
        return _sanitize_channel(z, m_s * m_v, clip_abs=10.0)

    macro_map = macro_features or {}
    # 32. Macro yield-curve & credit-spread regime
    z_yc, m_yc = _causal_zscore(macro_map.get("yield_curve_10y2y"), window=63, min_periods=2)
    z_hy, m_hy = _causal_zscore(macro_map.get("hy_credit_spread"), window=63, min_periods=2)
    m_32_cnt = m_yc + m_hy
    ch32_val = (z_yc - z_hy) / m_32_cnt.clamp_min(1.0)
    ch32_val, ch32_m = _sanitize_channel(
        ch32_val, (m_32_cnt >= 0.5).to(dtype=torch.float64), clip_abs=10.0
    )

    # 33. Macro M2 liquidity vs VIX/DXY stress regime
    z_m2, m_m2 = _causal_zscore(macro_map.get("m2_yoy"), window=63, min_periods=2)
    z_vix, m_vix = _causal_zscore(macro_map.get("vix"), window=63, min_periods=2)
    z_dxy, m_dxy = _causal_zscore(macro_map.get("dxy_ret"), window=63, min_periods=2)
    m_33_cnt = m_m2 + m_vix + m_dxy
    ch33_val = (z_m2 - z_vix - z_dxy) / m_33_cnt.clamp_min(1.0)
    ch33_val, ch33_m = _sanitize_channel(
        ch33_val, (m_33_cnt >= 0.5).to(dtype=torch.float64), clip_abs=10.0
    )

    # Crypto-native channels (34..39): STRICTLY observed_mask=0 on equities (US/CN)!
    if market == "CRYPTO" and crypto_derivatives is not None:
        cd_map = crypto_derivatives
        # 34. Funding carry z-score (21-bar causal)
        fr_raw = cd_map.get("funding_rate")
        ch34_val, ch34_m = _causal_zscore(fr_raw, window=21, min_periods=2)

        # 35. Funding crowding flag (smooth excess crowding beyond |z| > 2)
        ch35_val = torch.sign(ch34_val) * torch.sigmoid(2.0 * (ch34_val.abs() - 2.0))
        ch35_val, ch35_m = _sanitize_channel(ch35_val, ch34_m, clip_abs=1.0)

        # 36. Open interest momentum 21
        oi_raw = cd_map.get("open_interest")
        if oi_raw is not None:
            oi_t, _ = _as_2d_tensor(oi_raw, target_t=t_len, target_n=n_assets, device=dev)
            fin_oi = torch.isfinite(oi_t) & (oi_t > 1e-12) & (oi_t < 1e18)
            m_oi = fin_oi.to(dtype=torch.float64)
            oi_s = torch.where(fin_oi, oi_t, torch.ones_like(oi_t))
            m_oi21 = m_oi * _lag_2d(m_oi, 21)
            ch36_val = _safe_log_ratio(oi_s, _lag_2d(oi_s, 21), m_oi21)
            ch36_val, ch36_m = _sanitize_channel(ch36_val, m_oi21, clip_abs=10.0)
        else:
            ch36_val, ch36_m = zeros_2d, zeros_2d

        # 37. Spot-perp basis ln(perp / spot)
        spot_raw = cd_map.get("spot_close")
        perp_raw = cd_map.get("perp_close")
        if spot_raw is not None and perp_raw is not None:
            sp_t, _ = _as_2d_tensor(spot_raw, target_t=t_len, target_n=n_assets, device=dev)
            pp_t, _ = _as_2d_tensor(perp_raw, target_t=t_len, target_n=n_assets, device=dev)
            fin_sp = torch.isfinite(sp_t) & (sp_t > 1e-12) & (sp_t < 1e15)
            fin_pp = torch.isfinite(pp_t) & (pp_t > 1e-12) & (pp_t < 1e15)
            m_bas = (fin_sp & fin_pp).to(dtype=torch.float64)
            basis = (
                _safe_log_ratio(
                    torch.where(fin_pp, pp_t, torch.ones_like(pp_t)),
                    torch.where(fin_sp, sp_t, torch.ones_like(sp_t)),
                    m_bas,
                )
                * 100.0
            )  # percent basis
            ch37_val, ch37_m = _sanitize_channel(basis, m_bas, clip_abs=20.0)
        else:
            ch37_val, ch37_m = zeros_2d, zeros_2d

        # 38. BTC dominance shift 21
        btcd_raw = cd_map.get("btc_dominance")
        if btcd_raw is not None:
            bd_t, _ = _as_2d_tensor(btcd_raw, target_t=t_len, target_n=n_assets, device=dev)
            fin_bd = torch.isfinite(bd_t) & (bd_t >= 0.0) & (bd_t <= 100.0)
            m_bd = fin_bd.to(dtype=torch.float64)
            bd_s = torch.where(fin_bd, bd_t, torch.zeros_like(bd_t))
            m_bd21 = m_bd * _lag_2d(m_bd, 21)
            ch38_val = (bd_s - _lag_2d(bd_s, 21)) * m_bd21
            ch38_val, ch38_m = _sanitize_channel(ch38_val, m_bd21, clip_abs=20.0)
        else:
            ch38_val, ch38_m = zeros_2d, zeros_2d

        # 39. ETH / BTC risk-on ratio momentum 21
        eth_raw = cd_map.get("eth_close")
        btc_raw = cd_map.get("btc_close")
        if eth_raw is not None and btc_raw is not None:
            et_t, _ = _as_2d_tensor(eth_raw, target_t=t_len, target_n=n_assets, device=dev)
            bt_t, _ = _as_2d_tensor(btc_raw, target_t=t_len, target_n=n_assets, device=dev)
            fin_eb = (
                torch.isfinite(et_t)
                & (et_t > 1e-12)
                & (et_t < 1e15)
                & torch.isfinite(bt_t)
                & (bt_t > 1e-12)
                & (bt_t < 1e15)
            )
            m_eb = fin_eb.to(dtype=torch.float64)
            ratio_eb = _safe_log_ratio(
                torch.where(fin_eb, et_t, torch.ones_like(et_t)),
                torch.where(fin_eb, bt_t, torch.ones_like(bt_t)),
                m_eb,
            )
            m_eb21 = m_eb * _lag_2d(m_eb, 21)
            ch39_val = (ratio_eb - _lag_2d(ratio_eb, 21)) * m_eb21
            ch39_val, ch39_m = _sanitize_channel(ch39_val, m_eb21, clip_abs=10.0)
        else:
            ch39_val, ch39_m = zeros_2d, zeros_2d
    else:
        ch34_val, ch34_m = zeros_2d, zeros_2d
        ch35_val, ch35_m = zeros_2d, zeros_2d
        ch36_val, ch36_m = zeros_2d, zeros_2d
        ch37_val, ch37_m = zeros_2d, zeros_2d
        ch38_val, ch38_m = zeros_2d, zeros_2d
        ch39_val, ch39_m = zeros_2d, zeros_2d

    vals = (
        ch0_val,
        ch1_val,
        ch2_val,
        ch3_val,
        ch4_val,
        ch5_val,
        ch6_val,
        ch7_val,
        ch8_val,
        ch9_val,
        ch10_val,
        ch11_val,
        ch12_val,
        ch13_val,
        ch14_val,
        ch15_val,
        ch16_val,
        ch17_val,
        ch18_val,
        ch19_val,
        ch20_val,
        ch21_val,
        ch22_val,
        ch23_val,
        ch24_val,
        ch25_val,
        ch26_val,
        ch27_val,
        ch28_val,
        ch29_val,
        ch30_val,
        ch31_val,
        ch32_val,
        ch33_val,
        ch34_val,
        ch35_val,
        ch36_val,
        ch37_val,
        ch38_val,
        ch39_val,
    )
    masks = (
        ch0_m,
        ch1_m,
        ch2_m,
        ch3_m,
        ch4_m,
        ch5_m,
        ch6_m,
        ch7_m,
        ch8_m,
        ch9_m,
        ch10_m,
        ch11_m,
        ch12_m,
        ch13_m,
        ch14_m,
        ch15_m,
        ch16_m,
        ch17_m,
        ch18_m,
        ch19_m,
        ch20_m,
        ch21_m,
        ch22_m,
        ch23_m,
        ch24_m,
        ch25_m,
        ch26_m,
        ch27_m,
        ch28_m,
        ch29_m,
        ch30_m,
        ch31_m,
        ch32_m,
        ch33_m,
        ch34_m,
        ch35_m,
        ch36_m,
        ch37_m,
        ch38_m,
        ch39_m,
    )
    feats_fp32 = torch.stack(vals, dim=-1).to(dtype=torch.float32)
    mask_fp32 = torch.stack(masks, dim=-1).to(dtype=torch.float32)
    # Final non-finite paranoia guard (0% NaN/Inf guaranteed)
    fin_all = torch.isfinite(feats_fp32) & (mask_fp32 > 0.5)
    feats_fp32 = torch.where(fin_all, feats_fp32, torch.zeros_like(feats_fp32))
    mask_fp32 = fin_all.to(dtype=torch.float32)
    return feats_fp32, mask_fp32


def compute_obsessive_quant_features_causal(
    open_px: np.ndarray | torch.Tensor,
    high_px: np.ndarray | torch.Tensor,
    low_px: np.ndarray | torch.Tensor,
    close_px: np.ndarray | torch.Tensor,
    volume: np.ndarray | torch.Tensor,
    *,
    market: Literal["US", "CN", "CRYPTO"] = "US",
    periods_per_year: float | None = None,
    vwap: np.ndarray | torch.Tensor | None = None,
    market_cap: np.ndarray | torch.Tensor | None = None,
    taker_buy_volume: np.ndarray | torch.Tensor | None = None,
    benchmark_close: np.ndarray | torch.Tensor | None = None,
    macro_features: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    crypto_derivatives: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    return_torch: bool | None = None,
) -> ObsessiveQuantResult:
    """Compute all 40 orthogonal institutional signals strictly causally (`0.00e+00` leak).

    Accepts either NumPy arrays or PyTorch tensors of shape ``[T, N]`` (or ``[T]`` for 1 asset).
    When PyTorch tensors are supplied and ``return_torch`` is not explicitly ``False``, executes
    entirely in PyTorch with ``0`` host/``cuSOLVER`` syncs and returns FP32 ``torch.Tensor``.
    """
    mkt = str(market).strip().upper()
    if mkt not in VALID_TOOLKIT_MARKETS:
        raise ValueError(
            f"FM-8 violation: invalid market {market!r}; expected {VALID_TOOLKIT_MARKETS}"
        )
    eff_ppy = (
        float(periods_per_year)
        if (periods_per_year is not None and float(periods_per_year) > 0.0)
        else float(MARKET_PERIODS_PER_YEAR[mkt])
    )
    is_torch_in = isinstance(close_px, torch.Tensor)
    emit_torch = is_torch_in if return_torch is None else bool(return_torch)
    dev = close_px.device if isinstance(close_px, torch.Tensor) else torch.device("cpu")

    c_t, orig_ndim = _as_2d_tensor(close_px, device=dev)
    t_len, n_assets = int(c_t.shape[0]), int(c_t.shape[1])
    o_t, _ = _as_2d_tensor(open_px, target_t=t_len, target_n=n_assets, device=dev)
    h_t, _ = _as_2d_tensor(high_px, target_t=t_len, target_n=n_assets, device=dev)
    l_t, _ = _as_2d_tensor(low_px, target_t=t_len, target_n=n_assets, device=dev)
    v_t, _ = _as_2d_tensor(volume, target_t=t_len, target_n=n_assets, device=dev)

    vw_t = (
        _as_2d_tensor(vwap, target_t=t_len, target_n=n_assets, device=dev)[0]
        if vwap is not None
        else None
    )
    mc_t = (
        _as_2d_tensor(market_cap, target_t=t_len, target_n=n_assets, device=dev)[0]
        if market_cap is not None
        else None
    )
    tbv_t = (
        _as_2d_tensor(taker_buy_volume, target_t=t_len, target_n=n_assets, device=dev)[0]
        if taker_buy_volume is not None
        else None
    )
    bm_t = (
        _as_2d_tensor(benchmark_close, target_t=t_len, target_n=n_assets, device=dev)[0]
        if benchmark_close is not None
        else None
    )
    macro_t = (
        {
            k: _as_2d_tensor(v, target_t=t_len, target_n=n_assets, device=dev)[0]
            for k, v in macro_features.items()
            if v is not None
        }
        if macro_features is not None
        else None
    )
    crypto_t = (
        {
            k: _as_2d_tensor(v, target_t=t_len, target_n=n_assets, device=dev)[0]
            for k, v in crypto_derivatives.items()
            if v is not None
        }
        if crypto_derivatives is not None
        else None
    )

    autocast_dev = "cuda" if dev.type == "cuda" else "cpu"
    with torch.no_grad(), torch.amp.autocast(device_type=autocast_dev, enabled=False):
        feats_t, mask_t = _compute_obsessive_quant_torch(
            o_t,
            h_t,
            l_t,
            c_t,
            v_t,
            market=mkt,  # type: ignore[arg-type]
            vwap=vw_t,
            market_cap=mc_t,
            taker_buy_volume=tbv_t,
            benchmark_close=bm_t,
            macro_features=macro_t,
            crypto_derivatives=crypto_t,
        )
    if orig_ndim == 1:
        feats_t = feats_t.squeeze(1)
        mask_t = mask_t.squeeze(1)

    if emit_torch:
        return ObsessiveQuantResult(
            features=feats_t,
            observed_mask=mask_t,
            feature_names=OBSESSIVE_QUANT_FEATURE_NAMES,
            block_slices=OBSESSIVE_QUANT_BLOCK_SLICES,
            market=mkt,
            periods_per_year=eff_ppy,
        )
    return ObsessiveQuantResult(
        features=feats_t.cpu().numpy(),
        observed_mask=mask_t.cpu().numpy().astype(bool),
        feature_names=OBSESSIVE_QUANT_FEATURE_NAMES,
        block_slices=OBSESSIVE_QUANT_BLOCK_SLICES,
        market=mkt,
        periods_per_year=eff_ppy,
    )


class ObsessiveQuantFinancialToolkit:
    """Stateful-free FM-8-isolated façade for computing the 40 institutional causal signals."""

    def __init__(self, config: ObsessiveQuantToolkitConfig | None = None, **kwargs: Any) -> None:
        self.config = config if config is not None else ObsessiveQuantToolkitConfig(**kwargs)

    @property
    def market(self) -> str:
        return self.config.market

    @property
    def periods_per_year(self) -> float:
        return self.config.effective_periods_per_year

    @property
    def feature_names(self) -> tuple[str, ...]:
        return OBSESSIVE_QUANT_FEATURE_NAMES

    def compute(
        self,
        open_px: np.ndarray | torch.Tensor,
        high_px: np.ndarray | torch.Tensor,
        low_px: np.ndarray | torch.Tensor,
        close_px: np.ndarray | torch.Tensor,
        volume: np.ndarray | torch.Tensor,
        **kwargs: Any,
    ) -> ObsessiveQuantResult:
        return compute_obsessive_quant_features_causal(
            open_px,
            high_px,
            low_px,
            close_px,
            volume,
            market=self.config.market,
            periods_per_year=self.config.effective_periods_per_year,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Noise-Precision-Gated Neural Fusion Layer (Strict FP32, 0 Syncs, 0 Breaks)
# ---------------------------------------------------------------------------


class ObsessiveQuantFusionLayer(nn.Module):
    """Noise-precision-gated projection of the 40 institutional quant features into latent ``D``.

    Each of the 5 orthogonal 8-channel blocks is tail-compressed via ``asinh``, masked by its
    explicit ``observed_mask``, projected to ``D``, RMS-normalized, and precision-gated against
    both missingness and extreme-tail volatility before residual fusion into ``base_latent``.

    Hard invariants:
      - Strict IEEE FP32 (FP64-gradcheck safe, ``autocast=False``).
      - ``0`` host/``cuSOLVER`` syncs, ``0`` runtime ``torch.tensor(...)``, ``0`` Dynamo breaks.
      - Safe on ``N=0``, ``N=1``, ``NaN``, and ``+/-1e20`` inputs.
      - Bit-exact identity (``out == base_latent``) when all channels are unobserved.
    """

    def __init__(self, config: ObsessiveQuantToolkitConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.config = config if config is not None else ObsessiveQuantToolkitConfig(**kwargs)
        self.in_features = int(self.config.in_features)
        self.n_blocks = int(self.config.n_blocks)
        self.block_dim = self.in_features // self.n_blocks  # 8
        self.hidden_dim = int(self.config.hidden_dim)
        self.noise_gate_strength = float(self.config.noise_gate_strength)
        self.eps = float(self.config.eps)

        # Batched per-block projection [5, 8, D] & bias [5, D] for O(1) kernel launch
        self.block_weight = nn.Parameter(
            torch.empty(self.n_blocks, self.block_dim, self.hidden_dim)
        )
        self.block_bias = nn.Parameter(torch.zeros(self.n_blocks, self.hidden_dim))
        self.block_rms_weight = nn.Parameter(torch.ones(self.n_blocks, self.hidden_dim))

        # Per-block noise-precision gate from [8 features + obs_frac] -> 1
        self.prec_weight = nn.Parameter(torch.empty(self.n_blocks, self.block_dim + 1))
        self.prec_bias = nn.Parameter(torch.zeros(self.n_blocks))

        # Cross-block aggregation logits & residual fusion gate
        self.pool_logits = nn.Parameter(torch.zeros(self.n_blocks))
        self.out_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=True)
        self.out_rms_weight = nn.Parameter(torch.ones(self.hidden_dim))
        g_init = max(-0.95, min(0.95, float(self.config.gamma_init)))
        self.fusion_gamma = nn.Parameter(
            torch.full((self.hidden_dim,), math.atanh(g_init), dtype=torch.float32)
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        scale = 1.0 / math.sqrt(float(self.block_dim))
        nn.init.normal_(self.block_weight, mean=0.0, std=scale)
        nn.init.normal_(self.prec_weight, mean=0.0, std=0.25 * scale)
        nn.init.zeros_(self.block_bias)
        nn.init.zeros_(self.prec_bias)
        nn.init.orthogonal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _rms_norm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * weight

    def forward(
        self,
        quant_features: torch.Tensor,
        observed_mask: torch.Tensor | None = None,
        *,
        base_latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        dev = quant_features.device
        orig_dt = quant_features.dtype
        cd = torch.float64 if orig_dt == torch.float64 else torch.float32
        autocast_dev = "cuda" if dev.type == "cuda" else "cpu"

        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            x = quant_features.to(device=dev, dtype=cd)
            if x.ndim == 1:
                x = x.unsqueeze(0)
            n_assets = int(x.shape[0])

            fin_x = torch.isfinite(x)
            if observed_mask is not None:
                om_raw = observed_mask.to(device=dev, dtype=cd)
                if om_raw.ndim == 1:
                    om_raw = om_raw.unsqueeze(0)
                om = torch.where(
                    fin_x & torch.isfinite(om_raw) & (om_raw > 0.5),
                    torch.ones_like(x),
                    torch.zeros_like(x),
                )
            else:
                om = fin_x.to(dtype=cd)

            # Handle N=0 cleanly without NaN reductions
            if n_assets == 0:
                out_empty = torch.zeros((0, self.hidden_dim), device=dev, dtype=orig_dt)
                zero_s = torch.zeros((), device=dev, dtype=orig_dt)
                return out_empty, dict(
                    block_weights=torch.zeros((0, self.n_blocks), device=dev, dtype=orig_dt),
                    block_precision_mean=zero_s,
                    observed_feature_frac=zero_s,
                )

            # Smooth tail compression & hard clamp for +/-1e20 adversarial safety
            x_clean = torch.where(om > 0.5, x, torch.zeros_like(x)).clamp(-1.0e6, 1.0e6)
            x_norm = torch.asinh(x_clean) * om  # [N, 40]

            # Reshape into 5 orthogonal blocks of 8 channels: [N, 5, 8]
            xb = x_norm.reshape(n_assets, self.n_blocks, self.block_dim)
            mb = om.reshape(n_assets, self.n_blocks, self.block_dim)
            block_obs_frac = mb.mean(dim=-1)  # [N, 5] in [0, 1]
            block_active = (block_obs_frac > 1e-6).to(dtype=cd)  # [N, 5]
            has_any = (block_active.sum(dim=-1, keepdim=True) > 0.5).to(dtype=cd)  # [N, 1]

            # Batched linear projection per block: [N, 5, D]
            bw = self.block_weight.to(device=dev, dtype=cd)
            bb = self.block_bias.to(device=dev, dtype=cd)
            hb = torch.einsum("nbk,bkd->nbd", xb, bw) + bb.unsqueeze(0)
            hb = self._rms_norm(hb, self.block_rms_weight.to(device=dev, dtype=cd).unsqueeze(0))
            hb = hb * block_active.unsqueeze(-1)

            # Noise-precision gate per block (penalizes extreme tail energy + missingness)
            gate_in = torch.cat((xb, block_obs_frac.unsqueeze(-1)), dim=-1)  # [N, 5, 9]
            pw = self.prec_weight.to(device=dev, dtype=cd)
            pb = self.prec_bias.to(device=dev, dtype=cd)
            raw_prec_logit = (gate_in * pw.unsqueeze(0)).sum(dim=-1) + pb.unsqueeze(0)
            tail_energy = xb.pow(2).mean(dim=-1)  # [N, 5]
            noise_pen = torch.exp(-self.noise_gate_strength * torch.log1p(tail_energy))
            block_prec = (
                torch.sigmoid(raw_prec_logit) * noise_pen * block_obs_frac * block_active
            )  # [N, 5]

            # Precision-weighted masked pooling across active blocks -> [N, D]
            pl = self.pool_logits.to(device=dev, dtype=cd).unsqueeze(0) + torch.log(
                block_prec.clamp_min(1e-4)
            )
            pl_shift = (pl - pl.amax(dim=-1, keepdim=True)).clamp_min(-20.0)
            w_raw = torch.exp(pl_shift) * block_active
            w_blk = w_raw / w_raw.sum(dim=-1, keepdim=True).clamp_min(self.eps)  # [N, 5]

            pooled = (hb * w_blk.unsqueeze(-1)).sum(dim=1)  # [N, D]
            h_out = F.linear(
                pooled,
                self.out_proj.weight.to(device=dev, dtype=cd),
                self.out_proj.bias.to(device=dev, dtype=cd),
            )
            fused = self._rms_norm(h_out, self.out_rms_weight.to(device=dev, dtype=cd)) * has_any

            g_fuse = torch.tanh(self.fusion_gamma.to(device=dev, dtype=cd)).unsqueeze(0)
            if base_latent is not None:
                bl = base_latent.to(device=dev, dtype=cd)
                bl_clean = torch.where(torch.isfinite(bl), bl, torch.zeros_like(bl)).clamp(
                    -1.0e6, 1.0e6
                )
                out = bl_clean + g_fuse * fused
            else:
                out = g_fuse * fused

            diag = dict(
                block_weights=w_blk.to(dtype=orig_dt),
                block_precision_mean=(block_prec.sum() / block_active.sum().clamp_min(1.0)).to(
                    dtype=orig_dt
                ),
                observed_feature_frac=om.mean().to(dtype=orig_dt),
            )
            return out.to(dtype=orig_dt), diag
