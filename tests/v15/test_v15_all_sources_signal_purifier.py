"""Strict adversarial & property-based test suite for ``all_sources_signal_purifier``.

Proves:
- Martingale random-walk zero-alpha property (Gaussian & Student-t vs leaky Savitzky-Golay control)
- ``0.000e+00`` future causality under ``±1e6`` / ``NaN`` mutations
- ``0.000e+00`` ``FM-8`` cross-market bleed across Crypto vs US/CN/EU/APAC/FX/Rates/Commodities/Vol
- ``CE-DENOISE-3`` zero burn-in cliff + heterogeneous per-asset ``ffd_orders_`` + oracle parity
- ``CE-DENOISE-5`` 100% ``>= 8x``-vol earnings preservation + ``>= 99%`` ``1x``-vol ``12σ`` bad-tick
  suppression + measurable ``+dB`` SNR gain
- ``CE-DENOISE-2`` flat-bar micro-dust suppression + ``1000x`` scale invariance + diagnostic flags
- All 6 modality classes, PIT enforcement, ``enabled=False => 0.000e+00``, Mode B fail-closed
- ``#1934`` pure IEEE ``FP32`` guards in both ``forward()`` and ``.backward()``
- Pre-1970 negative timestamps (``1926->1969``) and subnormal / ``1e300`` finite guards
- 10 derandomized Hypothesis ``@given`` property tests
"""

from __future__ import annotations

import enum
import math
import struct
from fractions import Fraction
from types import MappingProxyType

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.signal import savgol_filter

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.tier_b.all_sources_signal_purifier import (
    ALL_MODALITY_CLASSES,
    AVAIL_ERA_ABSENT,
    AVAIL_FRESH,
    AVAIL_STALE_PIT,
    CANONICAL_FIVE_FAMILIES,
    DEFAULT_MODALITY_POLICIES,
    FLAG_BAD_TICK,
    FLAG_EARNINGS_PRESERVED,
    FLAG_NEG_VOLUME,
    FLAG_NON_FINITE,
    FLAG_NONPOS_PRICE,
    FLAG_OHLC_INVERTED,
    FLAG_PHANTOM_WICK,
    FLAG_SPLIT_CLIFF,
    FLAG_STALE_FLAT,
    NS_PER_DAY,
    NS_PER_HOUR,
    NS_PER_MINUTE,
    AllSourcesPurifierConfig,
    AllSourcesSignalPurifier,
    CausalFFDConfig,
    CausalHampelConfig,
    CausalOHLCVConfig,
    CausalOHLCVSanitizer,
    CausalPerAssetFFD,
    CausalSignalPurifierBridgeFP32,
    MacroAssetBucket,
    ModalityClass,
    ModalityPITPolicy,
    PITViolationError,
    VolumeProtectedCausalHampel,
    _build_digest,
    _canon_round,
    _StrictFP32BackwardGuard,
    assert_strict_ieee_fp32_runtime,
    causal_ffd_1d_fp64,
    causal_ffd_direct_sum_oracle_fp64,
    compute_causal_snr_db_fp64,
    compute_ffd_weights_exact_fp64,
    compute_staleness_decay_weights_fp64,
    dyadic_prescale_fp64,
    dyadic_unscale_fp64,
    encode_fm8_partition_id,
    enforce_strict_ieee_fp32,
    safe_cast_fp64_to_fp32,
    validate_fm8_buckets,
    validate_pit_timestamps_ns,
)


@pytest.fixture(autouse=True)
def _ensure_strict_ieee_fp32_env():
    """Keep PyTorch 2.14+ in strict IEEE FP32 before and after every test (#1934)."""
    old_dtype = torch.get_default_dtype()
    enforce_strict_ieee_fp32()
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)
        enforce_strict_ieee_fp32()


US_EQ = encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)  # 17
CN_A = encode_fm8_partition_id(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)  # 35
CRYPTO_SPOT = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_SPOT)  # 52
CRYPTO_PERP = encode_fm8_partition_id(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP)  # 53

ALL_CROSS_BUCKETS: tuple[int, ...] = (
    US_EQ,
    CN_A,
    int(MacroAssetBucket.EU_EQ),
    int(MacroAssetBucket.APAC_EX_CN),
    int(MacroAssetBucket.FX),
    int(MacroAssetBucket.RATES),
    int(MacroAssetBucket.COMMODITIES),
    int(MacroAssetBucket.VOL),
    CRYPTO_SPOT,
    CRYPTO_PERP,
)

_BASE_TS_2015 = 1_420_070_400_000_000_000  # 2015-01-01T00:00:00Z


def _make_daily_ts(n: int, start_ns: int = _BASE_TS_2015) -> np.ndarray:
    return start_ns + np.arange(n, dtype=np.int64) * NS_PER_DAY


def _annualized_sharpe(pnl: np.ndarray) -> float:
    sd = float(np.std(pnl, ddof=1))
    if sd <= 1e-30:
        return 0.0
    return float(np.mean(pnl) / sd * math.sqrt(252.0))


def _make_synthetic_ohlcv(
    rng: np.random.Generator,
    t_len: int,
    n_assets: int = 1,
    base_price: float = 100.0,
    sigma: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rets = rng.normal(0.0, sigma, size=(t_len, n_assets))
    log_c = math.log(base_price) + np.cumsum(rets, axis=0)
    close = np.exp(log_c)
    open_ = close * np.exp(rng.normal(0.0, 0.3 * sigma, size=(t_len, n_assets)))
    hi_pad = np.abs(rng.normal(0.0, 0.4 * sigma, size=(t_len, n_assets)))
    lo_pad = np.abs(rng.normal(0.0, 0.4 * sigma, size=(t_len, n_assets)))
    high = np.maximum(open_, close) * np.exp(hi_pad)
    low = np.minimum(open_, close) * np.exp(-lo_pad)
    vol = rng.lognormal(mean=12.0, sigma=0.25, size=(t_len, n_assets))
    if n_assets == 1:
        return open_[:, 0], high[:, 0], low[:, 0], close[:, 0], vol[:, 0]
    return open_, high, low, close, vol


# ---------------------------------------------------------------------------
# 1. Martingale Random-Walk Zero-Alpha Proof (vs Leaky Control)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dist_kind", ["gaussian", "student_t5"])
def test_martingale_random_walk_zero_alpha_vs_leaky_savgol(dist_kind: str) -> None:
    """Purifying a zero-drift random walk must NOT manufacture fake Sharpe ratio."""
    rng = np.random.default_rng(20261206 if dist_kind == "gaussian" else 20261207)
    n_paths = 12
    t_len = 800
    ts = _make_daily_ts(t_len)
    mom_sharpes: list[float] = []
    rev_sharpes: list[float] = []
    ffd_sharpes: list[float] = []
    leaky_sharpes: list[float] = []

    hampel = VolumeProtectedCausalHampel(CausalHampelConfig(window=21, n_sigma=5.0))
    san = CausalOHLCVSanitizer(CausalOHLCVConfig(window=21, hampel_n_sigma=5.0))

    for _ in range(n_paths):
        if dist_kind == "gaussian":
            eps = rng.normal(0.0, 0.01, size=t_len)
        else:
            eps = rng.standard_t(df=5.0, size=t_len) * (0.01 / math.sqrt(5.0 / 3.0))
        log_p = math.log(100.0) + np.cumsum(eps)
        close = np.exp(log_p)
        open_ = np.concatenate(([close[0]], close[:-1]))
        high = np.maximum(open_, close) * 1.002
        low = np.minimum(open_, close) * 0.998
        vol = rng.lognormal(mean=10.0, sigma=0.2, size=t_len)

        san_out = san.sanitize(open_, high, low, close, volume=vol, timestamps_ns=ts)
        h_out = hampel.filter(san_out.log_returns_clean_fp64, volume=vol, timestamps_ns=ts)
        w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-3, max_width=64)
        ffd_val, ffd_ok = causal_ffd_1d_fp64(log_p, w)

        # Next-bar RAW unsmoothed returns (never target-smoothed!)
        next_r = eps[1:]
        filt = h_out.filtered_fp64[:-1]
        sig_mom = np.sign(filt)
        # Independent 5-bar causal trailing cumulative return mean-reversion signal
        csum = np.concatenate(([0.0], np.cumsum(filt)))
        trail5 = np.zeros_like(filt)
        trail5[4:] = csum[5:] - csum[:-5]
        sig_rev = -np.sign(trail5)
        mom_sharpes.append(_annualized_sharpe(sig_mom[30:] * next_r[30:]))
        rev_sharpes.append(_annualized_sharpe(sig_rev[30:] * next_r[30:]))

        valid_slope = ffd_ok[1:-1] & ffd_ok[:-2]
        ffd_sig = np.sign(ffd_val[1:-1][valid_slope] - ffd_val[:-2][valid_slope])
        ffd_sharpes.append(_annualized_sharpe(ffd_sig * eps[2:][valid_slope]))

        # Positive control: centered Savitzky-Golay leaks future bars -> huge fake Sharpe!
        sg = savgol_filter(log_p, window_length=15, polyorder=3)
        leaky_sig = np.sign(np.diff(sg))[:-1]
        leaky_sharpes.append(_annualized_sharpe(leaky_sig[30:] * eps[2:][30:]))

    # Mean across 12 independent paths has standard error ~ 1/sqrt(12 * 800/252) ~ 0.16
    assert abs(float(np.mean(mom_sharpes))) < 0.75, f"Fake mom alpha: {mom_sharpes}"
    assert abs(float(np.mean(rev_sharpes))) < 0.75, f"Fake rev alpha: {rev_sharpes}"
    assert abs(float(np.mean(ffd_sharpes))) < 0.75, f"Fake FFD alpha: {ffd_sharpes}"
    # Contrast: leaky centered Savitzky-Golay generates massive mirage alpha (> +3.0 SR!)
    assert float(np.mean(leaky_sharpes)) > 3.0, f"Positive control weak: {leaky_sharpes}"


# ---------------------------------------------------------------------------
# 2. 0.000e+00 Future Causality Proof
# ---------------------------------------------------------------------------


def test_zero_future_causality_all_components() -> None:
    """Perturbing t > t0 with ±1e6 and NaN must produce literal 0.000e+00 diff on [0..t0]."""
    rng = np.random.default_rng(101)
    t_len = 240
    t0 = 150
    ts = _make_daily_ts(t_len)
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, t_len, n_assets=3)
    buckets = [US_EQ, CN_A, CRYPTO_SPOT]

    o2, h2, lo2, c2, v2 = o.copy(), h.copy(), lo.copy(), c.copy(), v.copy()
    o2[t0 + 1 :] = np.where(np.arange(t_len - t0 - 1)[:, None] % 3 == 0, np.nan, 1e6)
    h2[t0 + 1 :] = 1e6
    lo2[t0 + 1 :] = -1e6
    c2[t0 + 1 :] = np.where(np.arange(t_len - t0 - 1)[:, None] % 2 == 0, 1e6, 1e-4)
    v2[t0 + 1 :] = 1e9

    # (a) CausalOHLCVSanitizer
    san = CausalOHLCVSanitizer()
    r1 = san.sanitize(o, h, lo, c, volume=v, timestamps_ns=ts, fm8_bucket_ids=buckets)
    r2 = san.sanitize(o2, h2, lo2, c2, volume=v2, timestamps_ns=ts, fm8_bucket_ids=buckets)
    assert np.array_equal(r1.open_fp64[: t0 + 1], r2.open_fp64[: t0 + 1])
    assert np.array_equal(r1.high_fp64[: t0 + 1], r2.high_fp64[: t0 + 1])
    assert np.array_equal(r1.low_fp64[: t0 + 1], r2.low_fp64[: t0 + 1])
    assert np.array_equal(r1.close_fp64[: t0 + 1], r2.close_fp64[: t0 + 1])
    assert np.array_equal(r1.geometry_fp64[: t0 + 1], r2.geometry_fp64[: t0 + 1])
    assert np.array_equal(r1.log_returns_clean_fp64[: t0 + 1], r2.log_returns_clean_fp64[: t0 + 1])
    assert np.array_equal(r1.flags_u32[: t0 + 1], r2.flags_u32[: t0 + 1])
    assert np.array_equal(r1.stale_run_len[: t0 + 1], r2.stale_run_len[: t0 + 1])
    assert np.array_equal(r1.availability[: t0 + 1], r2.availability[: t0 + 1])

    # (b) VolumeProtectedCausalHampel
    s1 = rng.normal(0.0, 1.0, size=(t_len, 3))
    s2 = s1.copy()
    s2[t0 + 1 :: 2] = 1e6
    s2[t0 + 2 :: 2] = -1e6
    s2[t0 + 1, 0] = np.nan
    hampel = VolumeProtectedCausalHampel()
    ho1 = hampel.filter(s1, volume=v, timestamps_ns=ts, fm8_bucket_ids=buckets)
    ho2 = hampel.filter(s2, volume=v2, timestamps_ns=ts, fm8_bucket_ids=buckets)
    assert np.array_equal(ho1.filtered_fp64[: t0 + 1], ho2.filtered_fp64[: t0 + 1])
    assert np.array_equal(ho1.repaired_mask[: t0 + 1], ho2.repaired_mask[: t0 + 1])
    assert np.array_equal(ho1.protected_jump_mask[: t0 + 1], ho2.protected_jump_mask[: t0 + 1])

    # (c) CausalPerAssetFFD (both fit with train_end_ts_ns and transform!)
    log_c1 = np.log(c)
    log_c2 = log_c1.copy()
    log_c2[t0 + 1 :] = 1e6
    log_c2[t0 + 2, 1] = np.nan
    cutoff_ns = int(ts[t0 + 1])
    f1 = CausalPerAssetFFD(CausalFFDConfig(max_width=32, thresh=1e-3)).fit(
        log_c1, ts, buckets, train_end_ts_ns=cutoff_ns
    )
    f2 = CausalPerAssetFFD(CausalFFDConfig(max_width=32, thresh=1e-3)).fit(
        log_c2, ts, buckets, train_end_ts_ns=cutoff_ns
    )
    assert f1.ffd_orders_ == f2.ffd_orders_
    ft1 = f1.transform(log_c1, buckets, timestamps_ns=ts)
    ft2 = f2.transform(log_c2, buckets, timestamps_ns=ts)
    assert np.array_equal(ft1.values_fp64[: t0 + 1], ft2.values_fp64[: t0 + 1])
    assert np.array_equal(ft1.valid_mask[: t0 + 1], ft2.valid_mask[: t0 + 1])
    assert np.array_equal(ft1.availability[: t0 + 1], ft2.availability[: t0 + 1])

    # (d) AllSourcesSignalPurifier across all 6 modality classes
    pur = AllSourcesSignalPurifier()
    for mod in ALL_MODALITY_CLASSES:
        as_of = ts + (NS_PER_MINUTE if mod == ModalityClass.INTRADAY_1M else 0)
        dec = as_of + NS_PER_HOUR
        po1 = pur.purify_series(
            s1,
            modality=mod,
            obs_ts_ns=ts,
            as_of_ts_ns=as_of,
            decision_ts_ns=dec,
            fm8_bucket_ids=buckets,
            volume=v if mod in (ModalityClass.OHLCV_DAILY, ModalityClass.INTRADAY_1M) else None,
        )
        po2 = pur.purify_series(
            s2,
            modality=mod,
            obs_ts_ns=ts,
            as_of_ts_ns=as_of,
            decision_ts_ns=dec,
            fm8_bucket_ids=buckets,
            volume=v2 if mod in (ModalityClass.OHLCV_DAILY, ModalityClass.INTRADAY_1M) else None,
        )
        assert np.array_equal(po1.values_fp64[: t0 + 1], po2.values_fp64[: t0 + 1]), mod
        assert np.array_equal(po1.availability[: t0 + 1], po2.availability[: t0 + 1]), mod
        assert np.array_equal(po1.purity_score_fp32[: t0 + 1], po2.purity_score_fp32[: t0 + 1]), mod


# ---------------------------------------------------------------------------
# 3. 0.000e+00 FM-8 Cross-Market Bleed Proof
# ---------------------------------------------------------------------------


def test_zero_fm8_cross_market_bleed_all_buckets_and_autograd() -> None:
    """Poisoning Crypto buckets leaves US/CN/EU/APAC/FX/Rates/Commodities/Vol bit-exact."""
    rng = np.random.default_rng(202)
    t_len = 180
    n_b = len(ALL_CROSS_BUCKETS)
    crypto_cols = [i for i, b in enumerate(ALL_CROSS_BUCKETS) if b in (CRYPTO_SPOT, CRYPTO_PERP)]
    other_cols = [i for i, b in enumerate(ALL_CROSS_BUCKETS) if b not in (CRYPTO_SPOT, CRYPTO_PERP)]
    ts = _make_daily_ts(t_len)

    o, h, lo, c, v = _make_synthetic_ohlcv(rng, t_len, n_assets=n_b)
    o_p, h_p, lo_p, c_p, v_p = o.copy(), h.copy(), lo.copy(), c.copy(), v.copy()
    for cc in crypto_cols:
        o_p[:, cc] = np.nan
        h_p[:, cc] = 1e12
        lo_p[:, cc] = -1e12
        c_p[::2, cc] = 1e12
        c_p[1::2, cc] = -5.0
        v_p[:, cc] = -999.0

    # Purifier OHLCV + per-asset FFD
    cfg = AllSourcesPurifierConfig(
        apply_ffd=True,
        ffd_config=CausalFFDConfig(max_width=32, thresh=1e-3, min_valid_obs=32),
    )
    prefix_end = int(ts[120])
    out_clean = AllSourcesSignalPurifier(cfg).purify_ohlcv(
        o,
        h,
        lo,
        c,
        volume=v,
        obs_ts_ns=ts,
        fm8_bucket_ids=ALL_CROSS_BUCKETS,
        fit_ffd_prefix_end_ts_ns=prefix_end,
    )
    out_poison = AllSourcesSignalPurifier(cfg).purify_ohlcv(
        o_p,
        h_p,
        lo_p,
        c_p,
        volume=v_p,
        obs_ts_ns=ts,
        fm8_bucket_ids=ALL_CROSS_BUCKETS,
        fit_ffd_prefix_end_ts_ns=prefix_end,
    )
    assert np.array_equal(
        out_clean.values_fp64[:, other_cols, :], out_poison.values_fp64[:, other_cols, :]
    )
    assert np.array_equal(
        out_clean.availability[:, other_cols], out_poison.availability[:, other_cols]
    )
    assert np.array_equal(
        out_clean.purity_score_fp32[:, other_cols], out_poison.purity_score_fp32[:, other_cols]
    )
    assert out_clean.ffd_result is not None and out_poison.ffd_result is not None
    assert np.array_equal(
        out_clean.ffd_result.values_fp64[:, other_cols],
        out_poison.ffd_result.values_fp64[:, other_cols],
    )
    for b in other_cols:
        bid = str(ALL_CROSS_BUCKETS[b])
        assert (
            out_clean.digest.raw_snr_db_by_bucket[bid]
            == out_poison.digest.raw_snr_db_by_bucket[bid]
        )
        assert (
            out_clean.digest.purified_snr_db_by_bucket[bid]
            == out_poison.digest.purified_snr_db_by_bucket[bid]
        )

    # Differentiable FP32 bridge forward + backward zero cross-market bleed
    enforce_strict_ieee_fp32()
    torch.manual_seed(7)
    bridge = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=8, family_id="F1")
    with torch.no_grad():
        bridge.out_proj.weight.fill_(0.25)

    hid = torch.randn(n_b, 8, dtype=torch.float32, requires_grad=True)
    sig_c = torch.randn(n_b, 4, dtype=torch.float32)
    sig_p = sig_c.clone()
    pur_c = torch.full((n_b,), 0.8, dtype=torch.float32)
    pur_p = pur_c.clone()
    av_c = torch.full((n_b,), AVAIL_FRESH, dtype=torch.int8)
    av_p = av_c.clone()
    for cc in crypto_cols:
        sig_p[cc] = float("nan")
        pur_p[cc] = float("nan")
        av_p[cc] = AVAIL_ERA_ABSENT

    sig_c_in = sig_c.clone().requires_grad_(True)
    sig_p_in = sig_p.clone().requires_grad_(True)
    yc = bridge(hid, sig_c_in, pur_c, av_c)
    yp = bridge(hid, sig_p_in, pur_p, av_p)
    assert torch.equal(yc[other_cols], yp[other_cols])
    assert torch.isfinite(yp).all()

    yc[other_cols].sum().backward()
    gc = sig_c_in.grad[other_cols].clone()
    bridge.zero_grad()
    yp[other_cols].sum().backward()
    gp = sig_p_in.grad[other_cols].clone()
    assert torch.equal(gc, gp)
    assert torch.isfinite(sig_p_in.grad).all()

    # Illegal FM-8 bucket rejected fail-closed
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        CausalOHLCVSanitizer().sanitize(o, h, lo, c, fm8_bucket_ids=[999] * n_b)


# ---------------------------------------------------------------------------
# 4. CE-DENOISE-3 Zero-Cliff, Per-Asset ffd_orders_, Oracle Parity & Gaps
# ---------------------------------------------------------------------------


def test_ce_denoise_3_zero_cliff_and_heterogeneous_ffd_orders() -> None:
    """No 145.9σ burn-in cliff; distinct ffd_orders_ per asset; exact parity vs oracle."""
    rng = np.random.default_rng(303)
    t_len = 600
    ts = _make_daily_ts(t_len)

    # Asset 0: I(0) stationary white noise (d* == 0.0)
    a0 = rng.normal(0.0, 0.02, size=t_len)
    # Asset 1: Moderately persistent AR(1) rho=0.92 around level 5.0
    a1 = np.zeros(t_len, dtype=np.float64)
    for t in range(1, t_len):
        a1[t] = 0.92 * a1[t - 1] + rng.normal(0.0, 0.02)
    a1 += 5.0
    # Asset 2: Pure I(1) random walk with high price level ~ 100+ (strong level cliff if spliced!)
    a2 = 100.0 + np.cumsum(rng.normal(0.05, 0.25, size=t_len))

    panel = np.column_stack([a0, a1, a2])
    buckets = [US_EQ, US_EQ, US_EQ]
    asset_ids = ["I0_NOISE", "AR1_PERSIST", "I1_WALK"]

    ffd = CausalPerAssetFFD(CausalFFDConfig(thresh=1e-3, max_width=64, min_valid_obs=64))
    ffd.fit(panel, ts, buckets, asset_ids=asset_ids)

    # Asset 0 MUST NOT be broadcast to Asset 2!
    assert ffd.ffd_orders_["I0_NOISE"] == 0.0
    assert ffd.ffd_orders_["I1_WALK"] > 0.25, f"Expected I(1) d* > 0.25, got {ffd.ffd_orders_}"
    assert ffd.ffd_orders_["I1_WALK"] > ffd.ffd_orders_["I0_NOISE"]

    res = ffd.transform(panel, buckets, asset_ids=asset_ids, timestamps_ns=ts)
    w2 = res.burnin_widths["I1_WALK"]
    assert w2 >= 2

    # Burn-in prefix [0 : w2 - 1] strictly ERA_ABSENT (-1), valid_mask=False, payload=0.0!
    assert not bool(np.any(res.valid_mask[: w2 - 1, 2]))
    assert bool(np.all(res.availability[: w2 - 1, 2] == AVAIL_ERA_ABSENT))
    assert bool(np.all(res.values_fp64[: w2 - 1, 2] == 0.0))

    # Active region: NO artificial 145.9σ seam jump across first valid bars!
    active_vals = res.values_fp64[res.valid_mask[:, 2], 2]
    diffs = np.abs(np.diff(active_vals))
    sigma_d = float(np.median(np.abs(diffs - np.median(diffs)))) * 1.482602218505602
    assert diffs[0] / max(sigma_d, 1e-12) < 10.0

    # Gap reset check: insert NaN gap at t=300
    panel_gap = panel.copy()
    panel_gap[300, 2] = np.nan
    res_gap = ffd.transform(panel_gap, buckets, asset_ids=asset_ids, timestamps_ns=ts)
    assert not bool(np.any(res_gap.valid_mask[300 : 300 + w2, 2]))
    assert bool(np.all(res_gap.availability[300 : 300 + w2, 2] == AVAIL_ERA_ABSENT))
    assert bool(np.all(res_gap.values_fp64[300 : 300 + w2, 2] == 0.0))
    assert bool(res_gap.valid_mask[300 + w2, 2])
    # Pre-gap untouched bit-for-bit
    assert np.array_equal(res.values_fp64[:300, 2], res_gap.values_fp64[:300, 2])

    # Exact parity vs direct-sum oracle (0.000e+00) and math.fsum oracle (<= 1e-13 rel)
    w = compute_ffd_weights_exact_fp64(0.35, thresh=1e-4, max_width=64)
    out_dir, ok_dir = causal_ffd_1d_fp64(a2, w, backend="direct_exact")
    out_orc, ok_orc = causal_ffd_direct_sum_oracle_fp64(a2, w, use_math_fsum=False)
    out_fsum, ok_fsum = causal_ffd_direct_sum_oracle_fp64(a2, w, use_math_fsum=True)
    assert np.array_equal(ok_dir, ok_orc) and np.array_equal(ok_dir, ok_fsum)
    assert float(np.max(np.abs(out_dir - out_orc))) == 0.0
    rel_fsum = float(np.max(np.abs(out_dir[ok_dir] - out_fsum[ok_dir]))) / max(
        float(np.max(np.abs(out_fsum[ok_dir]))), 1.0
    )
    assert rel_fsum <= 1e-13

    # Also verify conv1d_causal and fft_overlap_save backends
    out_conv, ok_conv = causal_ffd_1d_fp64(a2, w, backend="conv1d_causal")
    out_fft, ok_fft = causal_ffd_1d_fp64(a2, w, backend="fft_overlap_save")
    assert np.array_equal(ok_dir, ok_conv) and np.array_equal(ok_dir, ok_fft)
    scale_ref = max(float(np.max(np.abs(a2))), 1.0)
    assert float(np.max(np.abs(out_conv[ok_dir] - out_fsum[ok_dir]))) / scale_ref <= 1e-13
    assert float(np.max(np.abs(out_fft[ok_dir] - out_fsum[ok_dir]))) / scale_ref <= 1e-12

    # Exact rational Fraction check of FFD weight recurrence
    d_frac = Fraction(7, 20)  # 0.35
    w_exact = [Fraction(1, 1)]
    for k in range(1, w.size):
        w_exact.append(-w_exact[-1] * (d_frac - k + 1) / k)
    w_ref = np.asarray([float(x) for x in w_exact], dtype=np.float64)
    assert float(np.max(np.abs(w - w_ref))) <= 1e-14


# ---------------------------------------------------------------------------
# 5. CE-DENOISE-5 Volume-Protected Causal Hampel Proof
# ---------------------------------------------------------------------------


def test_ce_denoise_5_earnings_preserved_and_bad_ticks_suppressed() -> None:
    """100% of >=8x-vol earnings preserved; >=99% of 1x-vol 12σ bad ticks suppressed; +dB SNR."""
    rng = np.random.default_rng(505)
    t_len = 2500
    # Underlying slow smooth signal + realistic small observation noise
    t_grid = np.linspace(0.0, 20.0 * math.pi, t_len)
    clean_signal = 0.015 * np.sin(t_grid) + rng.normal(0.0, 0.005, size=t_len)
    vol = rng.uniform(0.85, 1.15, size=t_len) * 1_000_000.0

    corrupted = clean_signal.copy()
    # Inject 25 genuine 8x-volume earnings/macro shocks (+10% to +15%, ~12σ-20σ)
    earnings_idx = np.arange(80, 2400, 95)[:25]
    earnings_jumps = rng.choice([-1.0, 1.0], size=earnings_idx.size) * 0.12
    corrupted[earnings_idx] += earnings_jumps
    vol[earnings_idx] *= 8.5  # >= 8x causal median volume

    # Inject 100 isolated 1x-volume 12σ+ bad ticks (well separated from earnings)
    bad_idx = np.arange(45, 2445, 24)
    bad_idx = np.asarray([i for i in bad_idx if np.min(np.abs(earnings_idx - i)) >= 5])[:100]
    assert bad_idx.size >= 80
    bad_signs = rng.choice([-1.0, 1.0], size=bad_idx.size)
    corrupted[bad_idx] += bad_signs * 0.14  # > 12σ relative to local MAD (~0.006)

    hampel = VolumeProtectedCausalHampel(
        CausalHampelConfig(
            window=21,
            n_sigma=5.0,
            vol_protect_thresh=3.0,
            repair_mode="median",
        )
    )
    out = hampel.filter(corrupted, volume=vol)

    # 100% of high-volume earnings jumps preserved identically (0% false clipping!)
    assert bool(np.all(out.protected_jump_mask[earnings_idx]))
    assert not bool(np.any(out.repaired_mask[earnings_idx]))
    assert float(np.max(np.abs(out.filtered_fp64[earnings_idx] - corrupted[earnings_idx]))) == 0.0

    # >= 99% of isolated 1x-volume bad ticks suppressed!
    caught_frac = float(np.mean(out.repaired_mask[bad_idx]))
    assert caught_frac >= 0.99, f"Expected >= 99% bad ticks suppressed, got {caught_frac:.4f}"

    # Measurable +dB SNR gain relative to true clean signal (+ genuine earnings shocks!)
    truth = clean_signal.copy()
    truth[earnings_idx] += earnings_jumps
    err_raw = float(np.mean((corrupted - truth) ** 2))
    err_clean = float(np.mean((out.filtered_fp64 - truth) ** 2))
    snr_gain_db = 10.0 * math.log10(err_raw / max(err_clean, 1e-30))
    assert snr_gain_db > 15.0, f"Expected large +dB SNR gain, got {snr_gain_db:.2f} dB"

    # Also causal intrinsic SNR improves cleanly when no huge spikes remain
    non_earn = np.ones(t_len, dtype=bool)
    non_earn[earnings_idx] = False
    raw_c_snr, _ = compute_causal_snr_db_fp64(corrupted[non_earn])
    pur_c_snr, _ = compute_causal_snr_db_fp64(out.filtered_fp64[non_earn])
    assert pur_c_snr > raw_c_snr + 3.0

    # Event mask protects even 1x-volume jumps
    ev_mask = np.zeros(t_len, dtype=bool)
    ev_mask[bad_idx[0]] = True
    out_ev = hampel.filter(corrupted, volume=vol, event_mask=ev_mask)
    assert out_ev.filtered_fp64[bad_idx[0]] == corrupted[bad_idx[0]]
    assert bool(out_ev.protected_jump_mask[bad_idx[0]])

    # Soft-clip & hard-clip modes + missing-volume macro mode (ERA_ABSENT)
    for rmode in ("soft_clip", "hard_clip"):
        ho_m = VolumeProtectedCausalHampel(CausalHampelConfig(repair_mode=rmode)).filter(
            corrupted, volume=None
        )
        assert ho_m.volume_availability == AVAIL_ERA_ABSENT
        assert ho_m.repaired_count > 0

    # Asset identity transition resets rolling Hampel history
    aids = np.zeros(t_len, dtype=np.int64)
    aids[500:] = 1
    out_id = hampel.filter(corrupted, volume=vol, asset_ids=aids)
    # First min_obs bars after identity transition have NaN rolling median (fresh reset!)
    assert bool(np.all(np.isnan(out_id.rolling_median_fp64[500:505])))


# ---------------------------------------------------------------------------
# 6. CE-DENOISE-2 Flat-Bar Dust, 1000x Scale Invariance & All OHLCV Flags
# ---------------------------------------------------------------------------


def test_ce_denoise_2_flat_bar_dust_scale_invariance_and_flags() -> None:
    """Relative TR floor kills 500x dust blowup; 1000x scale invariance exact to <= 1e-13 FP64."""
    # (a) Flat-bar legal 5e-7 rounding dust (legacy candle_geometry.py blew up to 500.0!)
    t_flat = 40
    o_f = np.full(t_flat, 100.0, dtype=np.float64)
    c_f = np.full(t_flat, 100.0, dtype=np.float64)
    l_f = np.full(t_flat, 100.0, dtype=np.float64)
    h_f = np.full(t_flat, 100.0, dtype=np.float64)
    h_f[25] = 100.0 + 5e-7
    san = CausalOHLCVSanitizer(CausalOHLCVConfig(eps_rel=1e-3, stale_flat_thresh=3))
    rf = san.sanitize(o_f, h_f, l_f, c_f)
    assert float(np.max(np.abs(rf.geometry_fp64))) < 1e-4  # 5e-6 instead of 500.0!
    assert (rf.flags_u32[25] & FLAG_PHANTOM_WICK) == 0
    assert rf.stale_run_len[3] == 3
    assert (rf.flags_u32[3] & FLAG_STALE_FLAT) != 0
    assert rf.availability[3] == AVAIL_STALE_PIT
    assert rf.availability[0] == AVAIL_FRESH

    # (b) Exact 1000x multiplicative scale invariance (FP64 <= 1e-13, FP32 <= 1e-6)
    rng = np.random.default_rng(606)
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, 160, base_price=42.5)
    # Inject inverted bar, phantom wick, bad tick, earnings jump, 2:1 split cliff, NaN, <=0, neg vol
    lo[20] = max(o[20], c[20]) * 1.01  # inverted low
    h[35] = max(o[35], c[35]) * 1.25  # low-vol phantom wick
    v[35] = float(np.median(v[14:35])) * 0.5
    c[55] = c[54] * 1.18  # isolated 1x-vol bad tick
    h[55] = max(h[55], c[55])
    v[55] = float(np.median(v[34:55])) * 0.9
    c[80] = c[79] * 1.15  # 9x-vol genuine earnings jump
    h[80] = max(h[80], c[80])
    v[80] = float(np.median(v[59:80])) * 9.0
    # Unadjusted 2:1 forward split at t=110 (all OHLC halved from 110 onward)
    o[110:] *= 0.5
    h[110:] *= 0.5
    lo[110:] *= 0.5
    c[110:] *= 0.5
    o[130] = np.nan
    c[135] = -1.0
    v[140] = -50.0

    r_base = san.sanitize(o, h, lo, c, volume=v)
    r_1000 = san.sanitize(o * 1000.0, h * 1000.0, lo * 1000.0, c * 1000.0, volume=v * 1000.0)

    assert np.array_equal(r_base.flags_u32, r_1000.flags_u32)
    assert np.array_equal(r_base.availability, r_1000.availability)
    assert float(np.max(np.abs(r_base.geometry_fp64 - r_1000.geometry_fp64))) <= 1e-13
    assert float(np.max(np.abs(r_base.geometry_fp32 - r_1000.geometry_fp32))) <= 1e-6
    assert float(np.max(np.abs(r_base.close_fp64 - r_1000.close_fp64 / 1000.0))) <= 1e-12

    # Every diagnostic flag fired on its exact bar!
    assert (r_base.flags_u32[20] & FLAG_OHLC_INVERTED) != 0
    assert r_base.low_fp64[20] <= min(r_base.open_fp64[20], r_base.close_fp64[20])
    assert r_base.high_fp64[20] >= max(r_base.open_fp64[20], r_base.close_fp64[20])
    assert (r_base.flags_u32[35] & FLAG_PHANTOM_WICK) != 0
    assert r_base.high_fp64[35] < h[35]
    assert (r_base.flags_u32[55] & FLAG_BAD_TICK) != 0
    assert (r_base.flags_u32[80] & FLAG_EARNINGS_PRESERVED) != 0
    assert r_base.close_fp64[80] == c[80]
    assert (r_base.flags_u32[110] & FLAG_SPLIT_CLIFF) != 0
    assert (r_base.flags_u32[130] & FLAG_NON_FINITE) != 0
    assert r_base.availability[130] == AVAIL_ERA_ABSENT
    assert (r_base.flags_u32[135] & FLAG_NONPOS_PRICE) != 0
    assert r_base.availability[135] == AVAIL_ERA_ABSENT
    assert (r_base.flags_u32[140] & FLAG_NEG_VOLUME) != 0
    assert r_base.volume_fp64 is not None and r_base.volume_fp64[140] == 0.0

    # Split-cliff sentinel strictly causal (mutating t=111 leaves t=110 untouched!)
    c_mut = c.copy()
    c_mut[111:] *= 10.0
    r_mut = san.sanitize(o, h, lo, c_mut, volume=v)
    assert r_mut.flags_u32[110] == r_base.flags_u32[110]

    # Never promotes input STALE_PIT (0) to FRESH (+1)
    in_av = np.full(160, AVAIL_FRESH, dtype=np.int8)
    in_av[10] = AVAIL_STALE_PIT
    r_st = san.sanitize(o, h, lo, c, volume=v, input_availability=in_av)
    assert r_st.availability[10] == AVAIL_STALE_PIT


# ---------------------------------------------------------------------------
# 7. enabled=False => 0.000e+00, Mode B Fail-Closed, PIT, Digest & 6 Modalities
# ---------------------------------------------------------------------------


def test_enabled_false_exact_identity_everywhere() -> None:
    rng = np.random.default_rng(707)
    t_len = 80
    ts = _make_daily_ts(t_len)
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, t_len, n_assets=2)
    x = rng.normal(0.0, 2.0, size=(t_len, 2))
    buckets = [US_EQ, CRYPTO_SPOT]

    ffd_off = CausalPerAssetFFD(CausalFFDConfig(enabled=False))
    assert np.array_equal(ffd_off.transform(x, buckets).values_fp64, x)

    h_off = VolumeProtectedCausalHampel(CausalHampelConfig(enabled=False))
    assert np.array_equal(h_off.filter(x, volume=v).filtered_fp64, x)

    s_off = CausalOHLCVSanitizer(CausalOHLCVConfig(enabled=False))
    so = s_off.sanitize(o, h, lo, c, volume=v)
    assert np.array_equal(so.open_fp64, o) and np.array_equal(so.close_fp64, c)

    p_off = AllSourcesSignalPurifier(AllSourcesPurifierConfig(enabled=False))
    po_s = p_off.purify_series(
        x, modality=ModalityClass.MACRO_FRED, obs_ts_ns=ts, fm8_bucket_ids=buckets
    )
    assert np.array_equal(po_s.values_fp64, x)
    assert po_s.digest.enabled is False
    po_o = p_off.purify_ohlcv(o, h, lo, c, obs_ts_ns=ts, fm8_bucket_ids=buckets)
    assert np.array_equal(po_o.values_fp64, np.stack([o, h, lo, c], axis=-1))

    enforce_strict_ieee_fp32()
    br_off = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=6, family_id="F3", enabled=False)
    hid = torch.randn(5, 6, dtype=torch.float32)
    sig = torch.full((5, 4), float("nan"), dtype=torch.float32)
    pur = torch.ones(5, dtype=torch.float32)
    av = torch.ones(5, dtype=torch.int8)
    assert torch.equal(br_off(hid, sig, pur, av), hid)


def test_mode_b_fail_closed_pit_and_canonical_contracts() -> None:
    ts_ok = np.asarray([SEAL_CUTOFF_TS_NS - 10, SEAL_CUTOFF_TS_NS - 1], dtype=np.int64)
    ts_boundary = np.asarray([SEAL_CUTOFF_TS_NS - 10, SEAL_CUTOFF_TS_NS], dtype=np.int64)
    x = np.asarray([1.0, 2.0], dtype=np.float64)

    pur = AllSourcesSignalPurifier(
        AllSourcesPurifierConfig(family_id="F5", horizon_id=HorizonId.H_O2O)
    )
    assert pur.config.horizon_id == HorizonId.H_O2O and int(HorizonId.H_O2O) == 5
    out_a = pur.purify_series(
        x,
        modality="macro_fred",
        obs_ts_ns=ts_ok,
        fm8_bucket_ids=[US_EQ],
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert out_a.digest.horizon_id == "H_O2O" and out_a.digest.family_id == "F5"
    assert len(out_a.digest.digest_sha256) == 64

    # Exact Mode A seal cutoff >= 2024-01-01T00:00:00Z rejected fail-closed!
    with pytest.raises(SealViolationError):
        pur.purify_series(
            x,
            modality="macro_fred",
            obs_ts_ns=ts_boundary,
            fm8_bucket_ids=[US_EQ],
            data_mode=DataMode.MODE_A_PRE2024,
        )
    # Allowed explicitly in Mode B
    out_b = pur.purify_series(
        x,
        modality="macro_fred",
        obs_ts_ns=ts_boundary,
        fm8_bucket_ids=[US_EQ],
        data_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert out_b.digest.data_mode == "MODE_B_LIVE_T0"

    # PIT enforcement: as_of > decision_ts rejected by default, or masked when configured
    dec_early = ts_ok - 1
    with pytest.raises(PITViolationError):
        pur.purify_series(
            x,
            modality="high_density_b9",
            obs_ts_ns=ts_ok,
            as_of_ts_ns=ts_ok,
            decision_ts_ns=dec_early,
            fm8_bucket_ids=[US_EQ],
        )
    pur_mask = AllSourcesSignalPurifier(AllSourcesPurifierConfig(on_pit_violation="mask_absent"))
    om = pur_mask.purify_series(
        x,
        modality="high_density_b9",
        obs_ts_ns=ts_ok,
        as_of_ts_ns=ts_ok,
        decision_ts_ns=dec_early,
        fm8_bucket_ids=[US_EQ],
    )
    assert bool(np.all(om.availability == AVAIL_ERA_ABSENT))
    assert bool(np.all(om.values_fp64 == 0.0))
    assert om.digest.pit_masked_count == 2

    # INT64_MIN, non-monotonic, float timestamps, bool, and 6th family rejected!
    with pytest.raises(ValueError, match="INT64_MIN"):
        pur.purify_series(
            x, modality="fda_overlay", obs_ts_ns=[INT64_MIN, 0], fm8_bucket_ids=[US_EQ]
        )
    with pytest.raises(ValueError, match="non-decreasing"):
        pur.purify_series(x, modality="fda_overlay", obs_ts_ns=[100, 50], fm8_bucket_ids=[US_EQ])
    with pytest.raises(TypeError):
        pur.purify_series(
            x, modality="fda_overlay", obs_ts_ns=np.asarray([1.0, 2.0]), fm8_bucket_ids=[US_EQ]
        )
    with pytest.raises(ValueError):
        AllSourcesPurifierConfig(family_id="F6")
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")

    # Deterministic SHA-256 digest repeatability
    out_a2 = pur.purify_series(
        x,
        modality="macro_fred",
        obs_ts_ns=ts_ok,
        fm8_bucket_ids=[US_EQ],
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert out_a.digest.digest_sha256 == out_a2.digest.digest_sha256
    assert out_a.digest.output_payload_sha256 == out_a2.digest.output_payload_sha256
    out_a_diff = pur.purify_series(
        np.asarray([1.0, 2.5]), modality="macro_fred", obs_ts_ns=ts_ok, fm8_bucket_ids=[US_EQ]
    )
    assert out_a.digest.digest_sha256 != out_a_diff.digest.digest_sha256


# ---------------------------------------------------------------------------
# 8. #1934 Pure IEEE FP32 Forward + Backward Guards
# ---------------------------------------------------------------------------


def test_1934_strict_ieee_fp32_forward_and_backward_guards() -> None:
    enforce_strict_ieee_fp32()
    br = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=8, family_id="F2")

    hid = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    sig = torch.randn(4, 4, dtype=torch.float32, requires_grad=True)
    pur = torch.full((4,), 0.9, dtype=torch.float32)
    av = torch.full((4,), AVAIL_FRESH, dtype=torch.int8)

    # Single-Zero W_out=0: exact initial identity + NON-ZERO grad to out_proj.weight!
    out = br(hid, sig, pur, av)
    assert out.dtype == torch.float32
    assert torch.equal(out, hid)
    out.sum().backward()
    assert br.out_proj.weight.grad is not None
    assert float(br.out_proj.weight.grad.abs().max().item()) > 0.0
    br.zero_grad()

    # Reject reduced-precision tensor inputs in forward & NumPy API
    for bad_dt in (torch.float16, torch.bfloat16):
        with pytest.raises(TypeError, match="#1934"):
            br(hid.to(bad_dt), sig, pur, av)
        with pytest.raises(TypeError, match="#1934"):
            VolumeProtectedCausalHampel().filter(torch.ones(10, dtype=bad_dt))
    with pytest.raises(TypeError, match="#1934"):
        VolumeProtectedCausalHampel().filter(np.ones(10, dtype=np.float16))

    # Reject active autocast in forward()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            br(hid, sig, pur, av)

    # Reject active autocast in .backward()!
    y = br(hid, sig, pur, av)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            y.sum().backward()

    # Reject lowered float32_matmul_precision in forward() and .backward()!
    prev_prec = torch.get_float32_matmul_precision()
    try:
        y2 = br(hid, sig, pur, av)
        torch.set_float32_matmul_precision("medium")
        with pytest.raises(RuntimeError, match="#1934"):
            y2.sum().backward()
        with pytest.raises(RuntimeError, match="#1934"):
            br(hid, sig, pur, av)
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    # Reject illegal tri-state code (e.g. +2)
    with pytest.raises(ValueError, match="illegal tri-state"):
        br(hid, sig, pur, torch.full((4,), 2, dtype=torch.int8))


# ---------------------------------------------------------------------------
# 9. Pre-1970 Negative Timestamps & Subnormal / 1e300 Finite Guards
# ---------------------------------------------------------------------------


def test_pre_1970_negative_timestamps_1926_to_1969() -> None:
    """Full support for negative signed int64 UTC ns from 1926-01-01Z through 1969-12-31Z."""
    t_len = 120
    obs = EARLIEST_VALID_TS_NS + np.arange(t_len, dtype=np.int64) * NS_PER_DAY
    assert bool(np.all(obs < 0))
    as_of = obs + 2 * NS_PER_DAY
    dec = as_of + 10 * NS_PER_DAY
    rng = np.random.default_rng(1926)
    vals = 100.0 + np.cumsum(rng.normal(0.0, 1.0, size=t_len))

    pur = AllSourcesSignalPurifier(
        AllSourcesPurifierConfig(
            apply_ffd=True,
            ffd_config=CausalFFDConfig(max_width=16, thresh=1e-2, min_valid_obs=24),
        )
    )
    out = pur.purify_series(
        vals,
        modality=ModalityClass.MACRO_FRED,
        obs_ts_ns=obs,
        as_of_ts_ns=as_of,
        decision_ts_ns=dec,
        fm8_bucket_ids=[US_EQ],
        source_name="shiller_1926",
        fit_ffd_prefix_end_ts_ns=int(obs[80]),
    )
    assert np.all(np.isfinite(out.values_fp64))
    assert np.all(np.isfinite(out.values_fp32))
    assert out.values_fp32.dtype == np.float32
    expected_w = math.exp(-math.log(2.0) * (10.0 / 30.0))
    active = out.availability != AVAIL_ERA_ABSENT
    assert bool(np.any(active))
    assert np.allclose(out.staleness_weight_fp64[active], expected_w, rtol=1e-12)

    # Pre-1926 rejected by default, accepted with allow_pre_1926=True (e.g. Shiller 1871)
    ts_1871 = np.asarray(
        [EARLIEST_VALID_TS_NS - 365 * NS_PER_DAY, EARLIEST_VALID_TS_NS], dtype=np.int64
    )
    with pytest.raises(ValueError, match="EARLIEST_VALID_TS_NS"):
        pur.purify_series(
            np.asarray([1.0, 2.0]), modality="macro_fred", obs_ts_ns=ts_1871, fm8_bucket_ids=[US_EQ]
        )
    pur_1871 = AllSourcesSignalPurifier(AllSourcesPurifierConfig(allow_pre_1926=True))
    out_1871 = pur_1871.purify_series(
        np.asarray([1.0, 2.0]), modality="macro_fred", obs_ts_ns=ts_1871, fm8_bucket_ids=[US_EQ]
    )
    assert out_1871.digest.fresh_count == 2


@pytest.mark.parametrize("scale", [5e-324, 1e-310, 1e-180, 1e180, 1e300])
def test_subnormal_and_1e300_finite_guards(scale: float) -> None:
    """Zero NaN/Inf/OverflowError on subnormals (5e-324, 1e-310) and huge 1e300 magnitudes."""
    t_len = 80
    ts = _make_daily_ts(t_len)
    mult = 1.0 + 0.01 * np.sin(np.linspace(0.0, 6.0, t_len))
    x = mult * scale
    if scale == 5e-324:
        # Preserve non-zero subnormal
        x = np.full(t_len, 5e-324, dtype=np.float64)

    # FFD
    ffd = CausalPerAssetFFD(CausalFFDConfig(max_width=16, thresh=1e-2, min_valid_obs=20))
    ffd.fit(x, ts, [US_EQ])
    fres = ffd.transform(x, [US_EQ], timestamps_ns=ts)
    assert np.all(np.isfinite(fres.values_fp64))
    assert np.all(np.isfinite(fres.values_fp32))

    # Hampel
    hres = VolumeProtectedCausalHampel().filter(x, timestamps_ns=ts)
    assert np.all(np.isfinite(hres.filtered_fp64))
    assert np.all(np.isfinite(hres.filtered_fp32))

    # OHLCV sanitizer
    o = x.copy()
    c = x.copy()
    h = np.minimum(x * 1.005, 1.7e308) if scale > 1.0 else x.copy()
    lo = x * 0.995 if scale > 1e-320 else x.copy()
    sres = CausalOHLCVSanitizer().sanitize(o, h, lo, c, timestamps_ns=ts)
    assert np.all(np.isfinite(sres.close_fp64))
    assert np.all(np.isfinite(sres.ohlc_fp32))
    assert np.all(np.isfinite(sres.geometry_fp64))
    assert np.all(np.isfinite(sres.geometry_fp32))
    assert np.all(np.isfinite(safe_cast_fp64_to_fp32(x)))


# ---------------------------------------------------------------------------
# 10. Ten Derandomized Hypothesis @given Property Tests
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    vals=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=12,
        max_size=60,
    ),
    d=st.floats(min_value=0.0, max_value=1.5, allow_nan=False, allow_infinity=False),
    cut_frac=st.floats(min_value=0.1, max_value=0.85),
    shock=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_1_ffd_zero_future_drift(
    vals: list[float], d: float, cut_frac: float, shock: float
) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    t0 = max(0, min(arr.size - 2, int(cut_frac * (arr.size - 1))))
    mut = arr.copy()
    mut[t0 + 1 :] = shock
    w = compute_ffd_weights_exact_fp64(d, thresh=1e-3, max_width=24)
    y1, m1 = causal_ffd_1d_fp64(arr, w, backend="direct_exact")
    y2, m2 = causal_ffd_1d_fp64(mut, w, backend="direct_exact")
    assert np.array_equal(y1[: t0 + 1], y2[: t0 + 1])
    assert np.array_equal(m1[: t0 + 1], m2[: t0 + 1])


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    vals=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=10,
        max_size=50,
    ),
    d=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_prop_2_ffd_exact_oracle_parity(vals: list[float], d: float) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    w = compute_ffd_weights_exact_fp64(d, thresh=1e-3, max_width=20)
    y_fast, m_fast = causal_ffd_1d_fp64(arr, w, backend="direct_exact")
    y_orc, m_orc = causal_ffd_direct_sum_oracle_fp64(arr, w, use_math_fsum=False)
    assert np.array_equal(m_fast, m_orc)
    assert np.array_equal(y_fast, y_orc)


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    d=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    max_width=st.integers(min_value=1, max_value=64),
)
def test_prop_3_ffd_weights_recurrence_and_bounds(d: float, max_width: int) -> None:
    w = compute_ffd_weights_exact_fp64(d, thresh=1e-5, max_width=max_width)
    assert w.ndim == 1 and 1 <= w.size <= max_width
    assert w[0] == 1.0
    assert np.all(np.isfinite(w))
    for k in range(1, w.size):
        expected = -w[k - 1] * ((d - float(k) + 1.0) / float(k))
        assert math.isclose(float(w[k]), expected, rel_tol=1e-14, abs_tol=1e-15)


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    vals=st.lists(
        st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
        min_size=15,
        max_size=55,
    ),
    window=st.integers(min_value=5, max_value=15),
    cut_frac=st.floats(min_value=0.2, max_value=0.85),
)
def test_prop_4_hampel_zero_future_drift(vals: list[float], window: int, cut_frac: float) -> None:
    arr = np.asarray(vals, dtype=np.float64)
    vol = np.linspace(100.0, 200.0, arr.size)
    t0 = max(0, min(arr.size - 2, int(cut_frac * (arr.size - 1))))
    arr_m = arr.copy()
    arr_m[t0 + 1 :] = 1e6
    vol_m = vol.copy()
    vol_m[t0 + 1 :] = 1e9
    h = VolumeProtectedCausalHampel(CausalHampelConfig(window=window, min_obs=3))
    o1 = h.filter(arr, volume=vol)
    o2 = h.filter(arr_m, volume=vol_m)
    assert np.array_equal(o1.filtered_fp64[: t0 + 1], o2.filtered_fp64[: t0 + 1])
    assert np.array_equal(o1.repaired_mask[: t0 + 1], o2.repaired_mask[: t0 + 1])


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    spike=st.floats(min_value=5.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    vol_mult=st.floats(min_value=3.5, max_value=50.0, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from([-1.0, 1.0]),
)
def test_prop_5_hampel_high_volume_always_preserved(
    spike: float, vol_mult: float, sign: float
) -> None:
    base = np.sin(np.arange(35, dtype=np.float64)) * 0.01
    vol = np.full(35, 1000.0, dtype=np.float64)
    base[28] = sign * spike
    vol[28] = 1000.0 * vol_mult
    out = VolumeProtectedCausalHampel(
        CausalHampelConfig(window=15, min_obs=5, n_sigma=5.0, vol_protect_thresh=3.0)
    ).filter(base, volume=vol)
    assert out.filtered_fp64[28] == base[28]
    assert bool(out.protected_jump_mask[28])
    assert not bool(out.repaired_mask[28])


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    rows=st.lists(
        st.tuples(
            st.floats(min_value=0.1, max_value=1e4, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=1e4, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=1e4, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.1, max_value=1e4, allow_nan=False, allow_infinity=False),
        ),
        min_size=8,
        max_size=40,
    )
)
def test_prop_6_ohlcv_envelope_invariant(rows: list[tuple[float, float, float, float]]) -> None:
    a = np.asarray(rows, dtype=np.float64)
    res = CausalOHLCVSanitizer().sanitize(a[:, 0], a[:, 1], a[:, 2], a[:, 3])
    ok = res.availability != AVAIL_ERA_ABSENT
    assert bool(np.all(res.low_fp64[ok] <= np.minimum(res.open_fp64[ok], res.close_fp64[ok])))
    assert bool(np.all(res.high_fp64[ok] >= np.maximum(res.open_fp64[ok], res.close_fp64[ok])))
    assert bool(np.all(res.geometry_fp64[:, 0] >= -1.0)) and bool(
        np.all(res.geometry_fp64[:, 0] <= 1.0)
    )


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    alpha=st.floats(min_value=1e-4, max_value=1e4, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_7_ohlcv_multiplicative_scale_invariance(alpha: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, 45, base_price=50.0, sigma=0.015)
    san = CausalOHLCVSanitizer(CausalOHLCVConfig(window=12, min_obs=4))
    r1 = san.sanitize(o, h, lo, c, volume=v)
    r2 = san.sanitize(o * alpha, h * alpha, lo * alpha, c * alpha, volume=v * alpha)
    assert np.array_equal(r1.flags_u32, r2.flags_u32)
    assert float(np.max(np.abs(r1.geometry_fp64 - r2.geometry_fp64))) <= 1e-13
    assert float(np.max(np.abs(r1.geometry_fp32 - r2.geometry_fp32))) <= 1e-6


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    base_ts=st.integers(
        min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS - 100 * NS_PER_DAY
    ),
    age1_days=st.integers(min_value=0, max_value=40),
    delta_days=st.integers(min_value=0, max_value=40),
    halflife_days=st.integers(min_value=1, max_value=60),
)
def test_prop_8_staleness_decay_monotone_and_bounded(
    base_ts: int, age1_days: int, delta_days: int, halflife_days: int
) -> None:
    as_of = np.asarray([base_ts, base_ts], dtype=np.int64)
    dec = np.asarray(
        [base_ts + age1_days * NS_PER_DAY, base_ts + (age1_days + delta_days) * NS_PER_DAY],
        dtype=np.int64,
    )
    av = np.asarray([AVAIL_FRESH, AVAIL_FRESH], dtype=np.int8)
    w, out_av = compute_staleness_decay_weights_fp64(
        as_of,
        dec,
        availability=av,
        halflife_ns=halflife_days * NS_PER_DAY,
        stale_pit_cutoff_ns=30 * NS_PER_DAY,
    )
    assert 0.0 < float(w[1]) <= float(w[0]) <= 1.0
    if age1_days > 30:
        assert int(out_av[0]) == AVAIL_STALE_PIT


@settings(derandomize=True, max_examples=20, deadline=None, database=None)
@given(
    poison_val=st.one_of(
        st.just(float("nan")),
        st.just(float("inf")),
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
    ),
    seed=st.integers(min_value=0, max_value=5_000),
)
def test_prop_9_fm8_zero_cross_bucket_bleed(poison_val: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    t_len = 40
    ts = _make_daily_ts(t_len)
    x = rng.normal(0.0, 1.0, size=(t_len, 2))
    xp = x.copy()
    xp[:, 1] = poison_val
    pur = AllSourcesSignalPurifier()
    o1 = pur.purify_series(
        x, modality="high_density_b9", obs_ts_ns=ts, fm8_bucket_ids=[US_EQ, CRYPTO_PERP]
    )
    o2 = pur.purify_series(
        xp, modality="high_density_b9", obs_ts_ns=ts, fm8_bucket_ids=[US_EQ, CRYPTO_PERP]
    )
    assert np.array_equal(o1.values_fp64[:, 0], o2.values_fp64[:, 0])
    assert np.array_equal(o1.availability[:, 0], o2.availability[:, 0])
    assert np.array_equal(o1.purity_score_fp32[:, 0], o2.purity_score_fp32[:, 0])


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    exp=st.integers(min_value=-295, max_value=295),
    mant=st.floats(min_value=0.5, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_prop_10_dyadic_prescale_exact_roundtrip(exp: int, mant: float) -> None:
    val = math.ldexp(mant, exp * 3) if abs(exp * 3) <= 1010 else mant * (10.0**exp)
    if not math.isfinite(val) or val == 0.0:
        return
    arr = np.asarray([val, -0.5 * val, 0.0], dtype=np.float64)
    scaled, sh = dyadic_prescale_fp64(arr)
    restored = dyadic_unscale_fp64(scaled, sh)
    assert np.array_equal(arr, restored)


# ---------------------------------------------------------------------------
# 11. Additional Adversarial Edge-Case & Real-World Crash-vs-Split Tests
# ---------------------------------------------------------------------------


def test_split_vs_high_dollar_volume_earnings_crash() -> None:
    """True 2:1 split (dvol ~ 1x) -> FLAG_SPLIT_CLIFF; AAPL 2000-09-29-like crash
    (-51.87% on 24.25x share volume / 10.25x dollar volume) -> FLAG_EARNINGS_PRESERVED!
    """
    rng = np.random.default_rng(20000929)
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, 120, base_price=100.0, sigma=0.01)
    # Bar 50: true unadjusted 2:1 forward split (price halves, share vol doubles -> dvol ~ 1x)
    o[50:] *= 0.5
    h[50:] *= 0.5
    lo[50:] *= 0.5
    c[50:] *= 0.5
    v[50:] *= 2.0
    # Bar 90: genuine profit-warning crash (-51.87%, 24.25x vol -> ~11.7x dollar vol)
    o[90] = c[89] * 0.5268
    c[90] = c[89] * 0.4813
    h[90] = o[90] * 1.005
    lo[90] = c[90] * 0.995
    v[90] = float(np.median(v[69:90])) * 24.25

    res = CausalOHLCVSanitizer().sanitize(o, h, lo, c, volume=v)
    assert (res.flags_u32[50] & FLAG_SPLIT_CLIFF) != 0
    assert (res.flags_u32[90] & FLAG_SPLIT_CLIFF) == 0
    assert (res.flags_u32[90] & FLAG_EARNINGS_PRESERVED) != 0
    assert res.close_fp64[90] == c[90]


def test_ffd_purge_embargo_bucket_fallback_mismatch_and_split_reset() -> None:
    rng = np.random.default_rng(808)
    t_len = 220
    ts = _make_daily_ts(t_len)
    x = np.column_stack(
        [
            rng.normal(0.0, 1.0, size=t_len),
            100.0 + np.cumsum(rng.normal(0.0, 1.0, size=t_len)),
            np.full(t_len, 42.0, dtype=np.float64),
        ]
    )
    buckets = [US_EQ, US_EQ, CRYPTO_SPOT]
    aids = ["u0", "u1", "c0"]

    # Calling transform before fit raises RuntimeError
    with pytest.raises(RuntimeError, match="before fit"):
        CausalPerAssetFFD().transform(x, buckets, asset_ids=aids)

    # Poisoning rows inside the purged+embargoed gap yields exact same ffd_orders_
    x_gap = x.copy()
    x_gap[150:160, :] = 1e9
    cut = int(ts[160])
    f1 = CausalPerAssetFFD(CausalFFDConfig(max_width=24, thresh=1e-2, min_valid_obs=32)).fit(
        x, ts, buckets, asset_ids=aids, train_end_ts_ns=cut, purge_bars=5, embargo_bars=5
    )
    f2 = CausalPerAssetFFD(CausalFFDConfig(max_width=24, thresh=1e-2, min_valid_obs=32)).fit(
        x_gap, ts, buckets, asset_ids=aids, train_end_ts_ns=cut, purge_bars=5, embargo_bars=5
    )
    assert f1.ffd_orders_ == f2.ffd_orders_
    assert f1.ffd_orders_["c0"] == 0.0  # constant track -> d* = 0.0

    # Bucket mismatch rejected fail-closed
    with pytest.raises(ValueError, match="FM-8 bucket mismatch"):
        f1.transform(x[:, :1], [CRYPTO_SPOT], asset_ids=["u0"])

    # Unfitted asset rejected when allow_bucket_fallback=False, uses same-bucket Q75 when True
    with pytest.raises(KeyError, match="Unfitted asset"):
        f1.transform(x[:, :1], [US_EQ], asset_ids=["new_us"])
    f_fb = CausalPerAssetFFD(
        CausalFFDConfig(
            max_width=24,
            thresh=1e-2,
            min_valid_obs=32,
            allow_bucket_fallback=True,
            require_kpss_confirmation=True,
        )
    ).fit(x, ts, buckets, asset_ids=aids)
    out_fb = f_fb.transform(x[:, :1], [US_EQ], asset_ids=["new_us"])
    assert out_fb.ffd_orders_used["new_us"] == f_fb.bucket_q75_orders_[US_EQ]

    # STALE_PIT input availability is preserved (never promoted to FRESH)
    in_av = np.full((t_len, 3), AVAIL_FRESH, dtype=np.int8)
    in_av[100, :] = AVAIL_STALE_PIT
    out_st = f1.transform(x, buckets, asset_ids=aids, availability=in_av)
    assert bool(np.all(out_st.availability[100, out_st.valid_mask[100]] == AVAIL_STALE_PIT))

    # purify_ohlcv resets FFD cleanly across unadjusted split cliff
    o, h, lo, c, v = _make_synthetic_ohlcv(rng, 200, base_price=100.0, sigma=0.01)
    o[110:] *= 0.5
    h[110:] *= 0.5
    lo[110:] *= 0.5
    c[110:] *= 0.5
    v[110:] *= 2.0
    pur = AllSourcesSignalPurifier(
        AllSourcesPurifierConfig(
            apply_ffd=True,
            ffd_config=CausalFFDConfig(max_width=20, thresh=1e-2, min_valid_obs=30),
        )
    )
    po = pur.purify_ohlcv(
        o,
        h,
        lo,
        c,
        volume=v,
        obs_ts_ns=ts[:200],
        fm8_bucket_ids=[US_EQ],
        fit_ffd_prefix_end_ts_ns=int(ts[90]),
    )
    assert po.ffd_result is not None
    w_used = po.ffd_result.burnin_widths[0]
    assert not bool(np.any(po.ffd_result.valid_mask[110 : 110 + w_used]))
    assert bool(np.all(po.ffd_result.availability[110 : 110 + w_used] == AVAIL_ERA_ABSENT))


def test_intraday_1m_min_lag_max_staleness_and_backward_param_mutation() -> None:
    ts = _make_daily_ts(4)
    x = np.asarray([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    pur = AllSourcesSignalPurifier()

    # intraday_1m requires >= 60s publication lag
    with pytest.raises(PITViolationError, match="min_publication_lag_ns"):
        pur.purify_series(
            x,
            modality=ModalityClass.INTRADAY_1M,
            obs_ts_ns=ts,
            as_of_ts_ns=ts,
            decision_ts_ns=ts,
            fm8_bucket_ids=[US_EQ],
        )
    # as_of < obs rejected
    with pytest.raises(PITViolationError, match="publication precedes observation"):
        pur.purify_series(
            x,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=ts,
            as_of_ts_ns=ts - 1,
            decision_ts_ns=ts,
            fm8_bucket_ids=[US_EQ],
        )
    # purify_ohlcv rejects non-OHLCV modality
    with pytest.raises(ValueError, match="ohlcv_daily or intraday_1m"):
        pur.purify_ohlcv(x, x, x, x, obs_ts_ns=ts, fm8_bucket_ids=[US_EQ], modality="macro_fred")

    # Expiration past max_staleness_ns (30d for ohlcv_daily) -> ERA_ABSENT + 0.0 weight/payload
    out_exp = pur.purify_series(
        x,
        modality=ModalityClass.OHLCV_DAILY,
        obs_ts_ns=ts,
        as_of_ts_ns=ts,
        decision_ts_ns=ts + 45 * NS_PER_DAY,
        fm8_bucket_ids=[US_EQ],
    )
    assert bool(np.all(out_exp.availability == AVAIL_ERA_ABSENT))
    assert bool(np.all(out_exp.staleness_weight_fp64 == 0.0))
    assert bool(np.all(out_exp.values_fp64 == 0.0))

    # Mutating module parameter to bfloat16 between forward() and backward() trips #1934 guard!
    enforce_strict_ieee_fp32()
    br = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=6, family_id="F4")
    hid = torch.randn(3, 6, dtype=torch.float32, requires_grad=True)
    sig = torch.randn(3, 4, dtype=torch.float32)
    ps = torch.ones(3, dtype=torch.float32)
    av = torch.full((3,), AVAIL_FRESH, dtype=torch.int8)
    y = br(hid, sig, ps, av)
    br.out_proj.weight = torch.nn.Parameter(br.out_proj.weight.detach().to(torch.bfloat16))
    with pytest.raises(TypeError, match="#1934"):
        y.sum().backward()


def test_hardening_uint64_wrap_complex_bf16_buffer_and_init_autocast() -> None:
    """Block uint64->int64 wraparound, complex dtypes, bf16 buffers, and autocast __init__."""
    pur = AllSourcesSignalPurifier()
    x = np.asarray([1.0, 2.0], dtype=np.float64)
    u64_wrap = np.asarray([(1 << 64) - 10**18, (1 << 64) - 1], dtype=np.uint64)
    with pytest.raises(ValueError, match="overflows signed int64"):
        pur.purify_series(x, modality="macro_fred", obs_ts_ns=u64_wrap, fm8_bucket_ids=[US_EQ])
    with pytest.raises(TypeError, match="#1934"):
        VolumeProtectedCausalHampel().filter(
            np.asarray([1.0 + 2.0j, 3.0 + 0.0j], dtype=np.complex64)
        )

    enforce_strict_ieee_fp32()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=6, family_id="F1")

    br = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=6, family_id="F1")
    hid = torch.randn(2, 6, dtype=torch.float32, requires_grad=True)
    sig = torch.randn(2, 4, dtype=torch.float32)
    ps = torch.ones(2, dtype=torch.float32)
    av = torch.full((2,), AVAIL_FRESH, dtype=torch.int8)
    y = br(hid, sig, ps, av)
    br.register_buffer("rogue_bf16", torch.zeros(1, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="#1934"):
        y.sum().backward()
    with pytest.raises(TypeError, match="#1934"):
        br(hid, sig, ps, av)

    # enabled=False also guards .backward() under autocast!
    br_off = CausalSignalPurifierBridgeFP32(in_dim=4, hidden_dim=6, family_id="F1", enabled=False)
    y_off = br_off(hid, sig, ps, av)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="#1934"):
            y_off.sum().backward()


# ---------------------------------------------------------------------------
# 12. Pass 2 Adversarial Regression Suite (P0-1..5, P1-1..6, P2-1..5)
# ---------------------------------------------------------------------------


def test_p0_1_ffd_zero_future_causality_all_backends_extreme_shocks() -> None:
    """All FFD backends maintain literal 0.000e+00 causality under extreme future shocks."""
    rng = np.random.default_rng(701)
    base = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 260))
    w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-4)
    t0 = 120
    for backend in ("direct_exact", "conv1d_causal", "fft_overlap_save"):
        y0, m0 = causal_ffd_1d_fp64(base, w, backend=backend)
        for shock in (1e6, -1e6, 1e20, 1e200, float("nan"), float("inf"), -float("inf")):
            pert = base.copy()
            pert[t0 + 1] = shock
            y1, m1 = causal_ffd_1d_fp64(pert, w, backend=backend)
            assert np.array_equal(m0[: t0 + 1], m1[: t0 + 1]), f"{backend} mask drift on {shock}"
            assert np.array_equal(y0[: t0 + 1], y1[: t0 + 1]), f"{backend} val drift on {shock}"

    # Tiny-to-huge shift must NOT alter pre-shock outputs via whole-segment prescaling
    tiny = np.full(200, 1e-120, dtype=np.float64)
    tiny_p = tiny.copy()
    tiny_p[150] = 1e200
    for backend in ("direct_exact", "conv1d_causal", "fft_overlap_save"):
        y0, m0 = causal_ffd_1d_fp64(tiny, w, backend=backend)
        y1, m1 = causal_ffd_1d_fp64(tiny_p, w, backend=backend)
        assert np.array_equal(m0[:150], m1[:150])
        assert np.array_equal(y0[:150], y1[:150])

    # Boundary and prime lengths across all 3 backends
    width = len(w)
    for t_sz in (0, 1, max(1, width - 1), width, width + 1, 97, 131):
        arr = rng.normal(10.0, 1.0, t_sz)
        for backend in ("direct_exact", "conv1d_causal", "fft_overlap_save"):
            y, m = causal_ffd_1d_fp64(arr, w, backend=backend)
            assert y.shape == (t_sz,) and m.shape == (t_sz,)
            assert np.all(np.isfinite(y))

    # Explicit opt-in strict_causal=False raw FFT still agrees closely on smooth series
    y_raw, m_raw = causal_ffd_1d_fp64(base, w, backend="fft_overlap_save", strict_causal=False)
    y_ex, m_ex = causal_ffd_1d_fp64(base, w, backend="direct_exact")
    assert np.array_equal(m_raw, m_ex)
    assert float(np.max(np.abs(y_raw - y_ex))) < 1e-11


def test_p0_2_mode_b_ffd_fit_seal_and_explicit_prefix_causality() -> None:
    """Reject Mode B FFD fit & unfitted full-sample auto-fit; prove prefix-fit causality."""
    rng = np.random.default_rng(702)
    x = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 120))
    ts_a = SEAL_CUTOFF_TS_NS - np.arange(120, 0, -1, dtype=np.int64) * NS_PER_DAY
    ts_b = SEAL_CUTOFF_TS_NS + np.arange(120, dtype=np.int64) * NS_PER_DAY

    ffd = CausalPerAssetFFD(CausalFFDConfig(max_width=16, thresh=1e-2, min_valid_obs=24))
    with pytest.raises(SealViolationError):
        ffd.fit(x, ts_a, [US_EQ], asset_ids=("A",), data_mode=DataMode.MODE_B_LIVE_T0)
    with pytest.raises(SealViolationError):
        ffd.fit(x, ts_b, [US_EQ], asset_ids=("A",), data_mode=DataMode.MODE_A_PRE2024)
    with pytest.raises(SealViolationError):
        ffd.fit(
            x,
            ts_a,
            [US_EQ],
            asset_ids=("A",),
            data_mode=DataMode.MODE_A_PRE2024,
            train_end_ts_ns=SEAL_CUTOFF_TS_NS + 1,
        )

    # Unfitted purify_series / purify_ohlcv with apply_ffd=True fail closed
    pur_a = AllSourcesSignalPurifier()
    with pytest.raises(RuntimeError, match="fit_ffd_prefix_end_ts_ns"):
        pur_a.purify_series(
            x,
            modality=ModalityClass.OHLCV_DAILY,
            obs_ts_ns=ts_a,
            fm8_bucket_ids=[US_EQ],
            asset_ids=("A",),
            data_mode=DataMode.MODE_A_PRE2024,
            apply_ffd=True,
        )
    with pytest.raises(SealViolationError):
        pur_a.purify_series(
            x,
            modality=ModalityClass.OHLCV_DAILY,
            obs_ts_ns=ts_b,
            fm8_bucket_ids=[US_EQ],
            asset_ids=("A",),
            data_mode=DataMode.MODE_B_LIVE_T0,
            apply_ffd=True,
        )
    with pytest.raises(RuntimeError, match="fit_ffd_prefix_end_ts_ns"):
        pur_a.purify_ohlcv(
            x,
            x * 1.01,
            x * 0.99,
            x,
            obs_ts_ns=ts_a,
            fm8_bucket_ids=[US_EQ],
            asset_ids=("A",),
            apply_ffd=True,
        )

    # Explicit prefix fit yields bit-identical outputs on [0..t0] under extreme t > t0 perturbation
    cfg = AllSourcesPurifierConfig(
        apply_ffd=True,
        ffd_config=CausalFFDConfig(max_width=16, thresh=1e-2, min_valid_obs=24),
    )
    prefix_end = int(ts_a[60])
    out0 = AllSourcesSignalPurifier(cfg).purify_series(
        x,
        modality=ModalityClass.OHLCV_DAILY,
        obs_ts_ns=ts_a,
        fm8_bucket_ids=[US_EQ],
        asset_ids=("A",),
        fit_ffd_prefix_end_ts_ns=prefix_end,
    )
    xp = x.copy()
    xp[65:] = 1e6
    out1 = AllSourcesSignalPurifier(cfg).purify_series(
        xp,
        modality=ModalityClass.OHLCV_DAILY,
        obs_ts_ns=ts_a,
        fm8_bucket_ids=[US_EQ],
        asset_ids=("A",),
        fit_ffd_prefix_end_ts_ns=prefix_end,
    )
    assert np.array_equal(out0.values_fp64[:65], out1.values_fp64[:65])
    assert out0.ffd_result is not None and out1.ffd_result is not None
    assert np.array_equal(out0.ffd_result.values_fp64[:65], out1.ffd_result.values_fp64[:65])


def test_p0_3_bridge_zero_times_nan_backward_and_inf_purity_isolation() -> None:
    """Zero 0.0 * NaN gradient bleed on ERA_ABSENT, purity=0, and purity=NaN/±Inf lanes."""
    br = CausalSignalPurifierBridgeFP32(in_dim=2, hidden_dim=4, family_id="F1")
    hidden = torch.randn(1, 4, 2, 4, dtype=torch.float32, requires_grad=True)
    sig = torch.randn(1, 4, 2, 2, dtype=torch.float32)
    sig[0, :, 1, :] = float("nan")  # ERA_ABSENT crypto lane
    sig[0, 0, 0, :] = float("nan")  # active lane with purity == 0.0
    sig[0, 1, 0, :] = float("nan")  # active lane with purity == NaN
    sig[0, 2, 0, :] = float("inf")  # active lane with purity == +Inf
    sig.requires_grad_(True)

    purity = torch.ones(1, 4, 2, dtype=torch.float32)
    purity[0, 0, 0] = 0.0
    purity[0, 1, 0] = float("nan")
    purity[0, 2, 0] = float("inf")
    purity.requires_grad_(True)

    avail = torch.tensor(
        [[[AVAIL_FRESH, AVAIL_ERA_ABSENT]] * 4],
        dtype=torch.int8,
    )
    out = br(hidden, sig, purity, avail)
    assert bool(torch.isfinite(out).all())

    grad_out = torch.ones_like(out)
    grad_out[0, :, 1, :] = float("nan")
    grad_out[0, 0, 0, :] = float("nan")
    grad_out[0, 1, 0, :] = float("nan")
    grad_out[0, 2, 0, :] = float("nan")
    out.backward(grad_out)

    for name, param in br.named_parameters():
        assert param.grad is not None and bool(torch.isfinite(param.grad).all()), name
    assert sig.grad is not None
    assert bool(torch.isfinite(sig.grad[0, 3, 0]).all())
    assert bool((sig.grad[0, :, 1] == 0.0).all())
    assert bool((sig.grad[0, :3, 0] == 0.0).all())
    assert purity.grad is not None
    assert bool(torch.isfinite(purity.grad).all())
    assert bool((purity.grad[0, :3, 0] == 0.0).all())
    assert bool((purity.grad[0, :, 1] == 0.0).all())


def test_p0_4_strict_ieee_fp32_py214_knobs_standalone_early_returns_and_bwd_guard() -> None:
    """Reject all PyTorch 2.14 TF32/bf16 knobs, standalone reduced dtypes & complex buffers."""
    attacks = [
        ("backends.fp32_precision", lambda: setattr(torch.backends, "fp32_precision", "tf32")),
        (
            "cuda.matmul.fp32_precision",
            lambda: setattr(torch.backends.cuda.matmul, "fp32_precision", "tf32"),
        ),
        ("cudnn.fp32_precision", lambda: setattr(torch.backends.cudnn, "fp32_precision", "tf32")),
        (
            "cudnn.conv.fp32_precision",
            lambda: setattr(torch.backends.cudnn.conv, "fp32_precision", "tf32"),
        ),
        (
            "cudnn.rnn.fp32_precision",
            lambda: setattr(torch.backends.cudnn.rnn, "fp32_precision", "tf32"),
        ),
        ("mkldnn.fp32_precision", lambda: setattr(torch.backends.mkldnn, "fp32_precision", "bf16")),
        (
            "mkldnn.matmul.fp32_precision",
            lambda: setattr(torch.backends.mkldnn.matmul, "fp32_precision", "bf16"),
        ),
        (
            "mkldnn.conv.fp32_precision",
            lambda: setattr(torch.backends.mkldnn.conv, "fp32_precision", "bf16"),
        ),
        (
            "mkldnn.rnn.fp32_precision",
            lambda: setattr(torch.backends.mkldnn.rnn, "fp32_precision", "bf16"),
        ),
        (
            "cuda.matmul.allow_tf32",
            lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
        ),
        ("cudnn.allow_tf32", lambda: setattr(torch.backends.cudnn, "allow_tf32", True)),
        ("matmul_prec=high", lambda: torch.set_float32_matmul_precision("high")),
        ("matmul_prec=medium", lambda: torch.set_float32_matmul_precision("medium")),
    ]
    for label, attack in attacks:
        enforce_strict_ieee_fp32()
        attack()
        with pytest.raises(RuntimeError, match="#1934"), np.errstate(all="raise"):
            assert_strict_ieee_fp32_runtime()
        # conv1d_causal also enforces #1934 runtime guard
        w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-2)
        with pytest.raises(RuntimeError, match="#1934"):
            causal_ffd_1d_fp64(np.ones(20, dtype=np.float64), w, backend="conv1d_causal")
        enforce_strict_ieee_fp32()
        assert_strict_ieee_fp32_runtime()
        assert label

    # Setting cudnn.conv='ieee' keeps strict IEEE valid; creating mixed-API state recovers cleanly
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    assert_strict_ieee_fp32_runtime()
    torch.backends.cudnn.conv.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "none"
    torch.backends.cudnn.rnn.fp32_precision = "none"
    torch.backends.cudnn.fp32_precision = "none"
    try:
        assert_strict_ieee_fp32_runtime()
    except RuntimeError as exc:
        assert "#1934" in str(exc)
    enforce_strict_ieee_fp32()
    assert_strict_ieee_fp32_runtime()

    # Default dtype bf16/fp16
    for dt in (torch.bfloat16, torch.float16):
        torch.set_default_dtype(dt)
        with pytest.raises(RuntimeError, match="#1934"):
            assert_strict_ieee_fp32_runtime()
    torch.set_default_dtype(torch.float32)

    # All 6 standalone float helpers reject reduced, integer, bool, complex, scalar fp16 & lists
    w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-2)
    bad_inputs = [
        np.float16(1.0),
        np.asarray([1.0, 2.0], dtype=np.float16),
        np.asarray([1, 2], dtype=np.int64),
        np.asarray([1, 2], dtype=np.uint8),
        np.asarray([True, False], dtype=np.bool_),
        [1.0, np.float16(2.0)],
        [1.0, True],
        [1.0, 2],
        torch.tensor([1.0, 2.0], dtype=torch.bfloat16),
        torch.tensor([1.0, 2.0], dtype=torch.float16),
        torch.tensor([1, 2], dtype=torch.int32),
        torch.tensor([1.0, 2.0], dtype=torch.float8_e4m3fn),
        torch.tensor([1.0, 2.0], dtype=torch.float8_e5m2),
        np.asarray([1.0 + 2.0j, 3.0 + 4.0j], dtype=np.complex64),
    ]
    for bi in bad_inputs:
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            dyadic_prescale_fp64(bi)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            dyadic_unscale_fp64(bi, 0)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            safe_cast_fp64_to_fp32(bi)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            causal_ffd_1d_fp64(bi, w)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            causal_ffd_direct_sum_oracle_fp64(bi, w)
        with pytest.raises((TypeError, ValueError, RuntimeError), match="#1934|integer|dtype"):
            compute_causal_snr_db_fp64(bi)

    # Scalar np.float16 rejected in config/helpers
    with pytest.raises((TypeError, ValueError)):
        compute_ffd_weights_exact_fp64(np.float16(0.5))  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        CausalHampelConfig(n_sigma=np.float16(5.0))  # type: ignore[arg-type]

    # Early-return paths validate volume & event_mask
    ts5 = _make_daily_ts(5)
    ones5 = np.ones(5, dtype=np.float64)
    fp16_v = np.ones(5, dtype=np.float16)
    pur_on = AllSourcesSignalPurifier()
    pur_off = AllSourcesSignalPurifier(AllSourcesPurifierConfig(enabled=False))
    with pytest.raises(TypeError, match="#1934"):
        pur_on.purify_series(
            ones5,
            modality=ModalityClass.NEWS_TEXT_EMB,
            obs_ts_ns=ts5,
            fm8_bucket_ids=[US_EQ],
            volume=fp16_v,
        )
    with pytest.raises(TypeError, match="#1934"):
        pur_off.purify_series(
            ones5,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=ts5,
            fm8_bucket_ids=[US_EQ],
            volume=fp16_v,
        )
    with pytest.raises(TypeError, match="#1934"):
        pur_off.purify_ohlcv(
            ones5,
            ones5,
            ones5,
            ones5,
            obs_ts_ns=ts5,
            fm8_bucket_ids=[US_EQ],
            volume=fp16_v,
        )
    with pytest.raises(TypeError, match="#1934"):
        VolumeProtectedCausalHampel(CausalHampelConfig(enabled=False)).filter(ones5, volume=fp16_v)

    # Complex buffer rejected on Bridge
    br = CausalSignalPurifierBridgeFP32(in_dim=2, hidden_dim=4, family_id="F1")
    br.register_buffer("rogue_c64", torch.zeros(1, dtype=torch.complex64))
    with pytest.raises((TypeError, RuntimeError), match="#1934"):
        br(
            torch.zeros(2, 4),
            torch.zeros(2, 2),
            torch.ones(2),
            torch.ones(2, dtype=torch.int8),
        )

    # Direct _StrictFP32BackwardGuard.backward(ctx, bad_grad) check
    class _DummyCtx:
        pass

    for bad_dt in (torch.bfloat16, torch.float16, torch.float64, torch.complex64):
        with pytest.raises((TypeError, RuntimeError), match="#1934"):
            _StrictFP32BackwardGuard.backward(_DummyCtx(), torch.ones(2, dtype=bad_dt))


def test_p0_5_empty_t0_ohlcv_and_0d_3d_shape_guards() -> None:
    """Legal T=0 OHLCV returns empty cleanly; 0D/3D/mismatched shapes raise ValueError."""
    san = CausalOHLCVSanitizer()
    e1 = np.empty((0,), dtype=np.float64)
    r1 = san.sanitize(e1, e1, e1, e1)
    assert r1.ohlc_fp32.shape == (0, 4) and r1.availability.shape == (0,)

    e2 = np.empty((0, 2), dtype=np.float64)
    r2 = san.sanitize(e2, e2, e2, e2, volume=e2)
    assert r2.ohlc_fp32.shape == (0, 2, 4) and r2.availability.shape == (0, 2)

    ts0 = np.empty((0,), dtype=np.int64)
    po_on = AllSourcesSignalPurifier().purify_ohlcv(
        e2, e2, e2, e2, obs_ts_ns=ts0, fm8_bucket_ids=[US_EQ, CN_A], asset_ids=("A", "B")
    )
    po_off = AllSourcesSignalPurifier(AllSourcesPurifierConfig(enabled=False)).purify_ohlcv(
        e2, e2, e2, e2, obs_ts_ns=ts0, fm8_bucket_ids=[US_EQ, CN_A], asset_ids=("A", "B")
    )
    assert po_on.values_fp32.shape == (0, 2, 4)
    assert po_off.values_fp32.shape == (0, 2, 4)

    ts1 = _make_daily_ts(1)
    for bad in (np.asarray(1.0, dtype=np.float64), np.ones((2, 2, 2), dtype=np.float64)):
        with pytest.raises(ValueError):
            AllSourcesSignalPurifier(AllSourcesPurifierConfig(enabled=False)).purify_ohlcv(
                bad, bad, bad, bad, obs_ts_ns=ts1, fm8_bucket_ids=[US_EQ]
            )
    with pytest.raises(ValueError):
        AllSourcesSignalPurifier(AllSourcesPurifierConfig(enabled=False)).purify_ohlcv(
            np.ones(3), np.ones(4), np.ones(3), np.ones(3), obs_ts_ns=ts1, fm8_bucket_ids=[US_EQ]
        )


def test_p1_1_exact_int64_1ns_pit_lag_and_staleness_boundaries() -> None:
    """Exact integer PIT lag & staleness checks avoid 256 ns float64 truncation around 1.7e18."""
    obs = np.asarray([1_700_000_000_000_000_000], dtype=np.int64)
    x1 = np.asarray([1.0], dtype=np.float64)
    lag_60s = 60_000_000_000
    pur_default = AllSourcesSignalPurifier()
    for short_ns in (1, 128):
        with pytest.raises(PITViolationError, match="min_publication_lag_ns"):
            pur_default.purify_series(
                x1,
                modality=ModalityClass.INTRADAY_1M,
                obs_ts_ns=obs,
                as_of_ts_ns=obs + lag_60s - short_ns,
                decision_ts_ns=obs + lag_60s,
                fm8_bucket_ids=[US_EQ],
            )
    ok_60 = pur_default.purify_series(
        x1,
        modality=ModalityClass.INTRADAY_1M,
        obs_ts_ns=obs,
        as_of_ts_ns=obs + lag_60s,
        decision_ts_ns=obs + lag_60s,
        fm8_bucket_ids=[US_EQ],
    )
    assert ok_60.availability[0] == AVAIL_FRESH

    pol_100 = dict(DEFAULT_MODALITY_POLICIES)
    pol_100[ModalityClass.MACRO_FRED] = ModalityPITPolicy(
        min_publication_lag_ns=100,
        staleness_halflife_ns=NS_PER_DAY,
        stale_pit_cutoff_ns=NS_PER_DAY,
        max_staleness_ns=30 * NS_PER_DAY,
        apply_hampel=False,
        hampel_n_sigma=5.0,
        macro_n_sigma=8.0,
    )
    pur_100 = AllSourcesSignalPurifier(AllSourcesPurifierConfig(policies=pol_100))
    assert (
        pur_100.purify_series(
            x1,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=obs,
            as_of_ts_ns=obs + 100,
            decision_ts_ns=obs + 100,
            fm8_bucket_ids=[US_EQ],
        ).availability[0]
        == AVAIL_FRESH
    )
    with pytest.raises(PITViolationError, match="min_publication_lag_ns"):
        pur_100.purify_series(
            x1,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=obs,
            as_of_ts_ns=obs + 99,
            decision_ts_ns=obs + 100,
            fm8_bucket_ids=[US_EQ],
        )
    # Also verify exact 1 ns future as_of > decision rejection at 1.7e18
    with pytest.raises(PITViolationError):
        pur_default.purify_series(
            x1,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=obs,
            as_of_ts_ns=obs + 1,
            decision_ts_ns=obs,
            fm8_bucket_ids=[US_EQ],
        )

    av = np.asarray([AVAIL_FRESH], dtype=np.int8)
    cutoff_5d = 5 * NS_PER_DAY
    _, av_eq = compute_staleness_decay_weights_fp64(
        obs, obs + cutoff_5d, availability=av, halflife_ns=NS_PER_DAY, stale_pit_cutoff_ns=cutoff_5d
    )
    _, av_over1 = compute_staleness_decay_weights_fp64(
        obs,
        obs + cutoff_5d + 1,
        availability=av,
        halflife_ns=NS_PER_DAY,
        stale_pit_cutoff_ns=cutoff_5d,
    )
    _, av_over128 = compute_staleness_decay_weights_fp64(
        obs,
        obs + cutoff_5d + 128,
        availability=av,
        halflife_ns=NS_PER_DAY,
        stale_pit_cutoff_ns=cutoff_5d,
    )
    assert av_eq[0] == AVAIL_FRESH
    assert av_over1[0] == AVAIL_STALE_PIT
    assert av_over128[0] == AVAIL_STALE_PIT

    # Exact equality at non-ULP-aligned timestamp must NOT falsely expire
    a_unaligned = np.asarray([1_700_000_000_000_000_029], dtype=np.int64)
    d_exact = np.asarray([1_700_000_000_000_000_129], dtype=np.int64)
    w_ex, av_ex = compute_staleness_decay_weights_fp64(
        a_unaligned,
        d_exact,
        availability=av,
        halflife_ns=100,
        stale_pit_cutoff_ns=50,
        max_staleness_ns=100,
    )
    assert av_ex[0] == AVAIL_STALE_PIT and w_ex[0] > 0.0
    w_exp, av_exp = compute_staleness_decay_weights_fp64(
        a_unaligned,
        d_exact + 1,
        availability=av,
        halflife_ns=100,
        stale_pit_cutoff_ns=50,
        max_staleness_ns=100,
    )
    assert av_exp[0] == AVAIL_ERA_ABSENT and w_exp[0] == 0.0


def test_p1_2_and_p1_4_unsigned_bool_enum_staleness_and_tristate_mask_guards() -> None:
    """Reject uint64 wrap, uint8, mixed bool lists, foreign IntEnum, illegal avail, int8(-1)."""
    ts = np.asarray([_BASE_TS_2015], dtype=np.int64)
    av_ok = np.asarray([AVAIL_FRESH], dtype=np.int8)

    with pytest.raises((ValueError, TypeError)):
        compute_staleness_decay_weights_fp64(
            np.asarray([(1 << 63) + 123], dtype=np.uint64),
            ts,
            availability=av_ok,
            halflife_ns=NS_PER_DAY,
            stale_pit_cutoff_ns=NS_PER_DAY,
        )
    with pytest.raises(ValueError):
        compute_staleness_decay_weights_fp64(
            ts,
            ts,
            availability=np.asarray([99], dtype=np.int8),
            halflife_ns=NS_PER_DAY,
            stale_pit_cutoff_ns=NS_PER_DAY,
        )
    with pytest.raises(PITViolationError):
        compute_staleness_decay_weights_fp64(
            ts + 1,
            ts,
            availability=av_ok,
            halflife_ns=NS_PER_DAY,
            stale_pit_cutoff_ns=NS_PER_DAY,
        )

    class _RogueEnum(enum.IntEnum):
        X = 17

    for bad_int in (
        np.asarray([100], dtype=np.uint64),
        np.asarray([17], dtype=np.uint8),
        [True, 17],
        [_RogueEnum.X],
    ):
        with pytest.raises(
            (TypeError, ValueError),
            match="unsigned|bool|Enum|signed integer",
        ):
            validate_fm8_buckets(bad_int, len(bad_int))

    # Strict bool masks reject int8(-1) (ERA_ABSENT must NEVER coerce to True!)
    bad_mask = np.full(10, AVAIL_ERA_ABSENT, dtype=np.int8)
    x10 = np.ones(10, dtype=np.float64)
    ts10 = _make_daily_ts(10)
    w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-2)
    with pytest.raises(TypeError, match="strict bool"):
        AllSourcesSignalPurifier().purify_series(
            x10,
            modality=ModalityClass.NEWS_TEXT_EMB,
            obs_ts_ns=ts10,
            fm8_bucket_ids=[US_EQ],
            event_mask=bad_mask,
        )
    with pytest.raises(TypeError, match="strict bool"):
        AllSourcesSignalPurifier().purify_series(
            x10,
            modality=ModalityClass.MACRO_FRED,
            obs_ts_ns=ts10,
            fm8_bucket_ids=[US_EQ],
            event_mask=bad_mask,
        )
    with pytest.raises(TypeError, match="strict bool"):
        VolumeProtectedCausalHampel().filter(x10, event_mask=bad_mask)
    with pytest.raises(TypeError, match="strict bool"):
        causal_ffd_1d_fp64(x10, w, valid_mask=bad_mask)
    with pytest.raises(TypeError, match="strict bool"):
        causal_ffd_direct_sum_oracle_fp64(x10, w, valid_mask=bad_mask)
    with pytest.raises(TypeError, match="strict bool"):
        dyadic_prescale_fp64(x10, valid_mask=bad_mask)
    with pytest.raises(TypeError, match="strict bool"):
        compute_causal_snr_db_fp64(x10, valid_mask=bad_mask)


def test_p1_3_mad_zero_step_peg_discrete_ticks_and_stale_pit_exclusion() -> None:
    """MAD == 0 preserves policy-rate steps & discrete ticks while excluding STALE_PIT (0)."""
    hm = VolumeProtectedCausalHampel(CausalHampelConfig(window=21, macro_n_sigma=8.0, min_obs=5))
    # 1. 25 bp FOMC rate step after flat 5.0 peg -> ZERO false clamps!
    peg = np.asarray([5.0] * 25 + [4.75] * 15, dtype=np.float64)
    r_peg = hm.filter(peg)
    assert r_peg.repaired_count == 0
    assert np.array_equal(r_peg.filtered_fp64, peg)

    # 2. 10 bp return after flat zero returns -> ZERO false clamps!
    zr = np.asarray([0.0] * 25 + [0.001] * 10, dtype=np.float64)
    r_zr = hm.filter(zr)
    assert r_zr.repaired_count == 0

    # 3. Genuine bad tick on discrete-tick series IS caught & is 1000x scale-invariant!
    disc = np.asarray([0.0] * 17 + [0.001, -0.001, 0.001, -0.001, 0.05], dtype=np.float64)
    r_d1 = hm.filter(disc)
    r_d1000 = hm.filter(disc * 1000.0)
    assert bool(r_d1.repaired_mask[-1]) and bool(r_d1000.repaired_mask[-1])
    assert np.allclose(r_d1.robust_z_fp64[-1], r_d1000.robust_z_fp64[-1], rtol=1e-13)

    # 4. STALE_PIT (0) carried-forward bars are excluded from causal median/MAD baseline!
    x_st = np.concatenate([np.linspace(10.0, 10.5, 10), np.full(15, 10.5), [10.6]])
    av_st = np.asarray([AVAIL_FRESH] * 10 + [AVAIL_STALE_PIT] * 15 + [AVAIL_FRESH], dtype=np.int8)
    r_st = hm.filter(x_st, availability=av_st)
    assert not bool(r_st.repaired_mask[-1])


def test_p1_5_ohlcv_nan_vol_warmup_doji_lower_wick_and_expired_zeroing() -> None:
    """Prevent NaN-vol median pollution, warm-up Doji scrub, lower-wick inversion & expiry leak."""
    san = CausalOHLCVSanitizer()
    rng = np.random.default_rng(705)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, 40)))
    c[30] = c[29] * 1.25
    o = np.r_[c[0], c[:-1]]
    v = np.full(40, 1000.0)
    v[15:30] = float("nan")  # missing volume stretch must NOT drag med_v to 0!
    v[30] = 1000.0  # 1x normal volume bad tick
    res = san.sanitize(o, np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999, c, volume=v)
    assert (int(res.flags_u32[30]) & FLAG_BAD_TICK) != 0
    assert (int(res.flags_u32[30]) & FLAG_EARNINGS_PRESERVED) == 0

    # Warm-up Doji (t < min_obs) has no med_tr -> never falsely flagged phantom wick
    od = np.full(4, 100.0)
    rd = san.sanitize(od, od + 1.0, od - 1.0, od)
    assert bool(np.all((rd.flags_u32 & FLAG_PHANTOM_WICK) == 0))

    # Lower-wick floor respects open=1e-14 << close=100
    o3 = np.full(25, 100.0)
    c3 = np.full(25, 100.0)
    h3 = np.full(25, 100.5)
    l3 = np.full(25, 99.5)
    o3[22] = 1e-14
    l3[22] = 1e-20
    r3 = san.sanitize(o3, h3, l3, c3)
    assert r3.low_fp64[22] <= min(r3.open_fp64[22], r3.close_fp64[22])

    # Expired purify_ohlcv zeroes BOTH output payload AND nested ohlcv_result
    ts25 = _make_daily_ts(25)
    dec25 = ts25.copy()
    dec25[24] = ts25[24] + 365 * NS_PER_DAY
    po = AllSourcesSignalPurifier().purify_ohlcv(
        o3,
        h3,
        l3,
        c3,
        obs_ts_ns=ts25,
        as_of_ts_ns=ts25,
        decision_ts_ns=dec25,
        fm8_bucket_ids=[US_EQ],
        asset_ids=("A",),
    )
    assert po.availability[24] == AVAIL_ERA_ABSENT
    assert bool(np.all(po.values_fp32[24] == 0.0))
    assert bool(np.all(po.values_fp64[24] == 0.0))
    assert po.ohlcv_result is not None
    assert po.ohlcv_result.availability[24] == AVAIL_ERA_ABSENT
    assert bool(np.all(po.ohlcv_result.ohlc_fp32[24] == 0.0))
    assert po.ohlcv_result.close_fp64[24] == 0.0


def test_p1_6_extreme_1e308_zero_warnings_and_subnormal_volume_ratio() -> None:
    """Zero overflow RuntimeWarnings at ±1e308 under -W error; exact 1x ratio on 1e-40 volume."""
    w = compute_ffd_weights_exact_fp64(0.4, thresh=1e-3)
    big = np.full(60, 1e308, dtype=np.float64)
    big[30] = -1e308
    y, _m = causal_ffd_1d_fp64(big, w)
    assert bool(np.all(np.isfinite(y)))

    hm = VolumeProtectedCausalHampel(CausalHampelConfig(window=10, min_obs=5))
    rh = hm.filter(big)
    assert bool(np.all(np.isfinite(rh.filtered_fp64)))

    # 1e-40 subnormal volume with 1x ratio must repair isolated spike (NOT falsely protect!)
    x = 100.0 + 0.5 * np.sin(np.arange(30, dtype=np.float64))
    x[25] = 150.0
    rv = hm.filter(x, volume=np.full(30, 1e-40, dtype=np.float64))
    assert bool(rv.repaired_mask[25])
    assert rv.vol_ratio_fp64 is not None
    assert abs(float(rv.vol_ratio_fp64[25]) - 1.0) < 1e-12


def test_p2_1_2_3_4_immutability_canonical_digest_logvar_nrr_and_edge_contracts() -> None:
    """Verify MappingProxyType immutability, canonical NaN/-0.0 digest, NRR & API edges."""
    # P2-1: immutability & ModalityPITPolicy validation
    assert isinstance(DEFAULT_MODALITY_POLICIES, MappingProxyType)
    caller_pol = dict(DEFAULT_MODALITY_POLICIES)
    cfg = AllSourcesPurifierConfig(policies=caller_pol)
    caller_pol.clear()
    assert isinstance(cfg.policies, MappingProxyType)
    assert len(cfg.policies) == len(DEFAULT_MODALITY_POLICIES)
    with pytest.raises(ValueError):
        ModalityPITPolicy(
            min_publication_lag_ns=-5,
            staleness_halflife_ns=0,
            stale_pit_cutoff_ns=-1,
            max_staleness_ns=-10,
            apply_hampel=True,
            hampel_n_sigma=float("nan"),
            macro_n_sigma=8.0,
        )

    # P2-3: 1e150 spike repaired -> scale-invariant log-variance NRR near +1.0
    xs = 10.0 + np.sin(np.arange(40, dtype=np.float64) * 0.3)
    xs_noisy = xs.copy()
    xs_noisy[30] = 1e150
    ts40 = _make_daily_ts(40)
    out = AllSourcesSignalPurifier(cfg).purify_series(
        xs_noisy,
        modality=ModalityClass.MACRO_FRED,
        obs_ts_ns=ts40,
        fm8_bucket_ids=[US_EQ],
        asset_ids=("A",),
    )
    assert out.digest.noise_reduction_ratio > 0.99
    assert isinstance(out.digest.flag_counts, MappingProxyType)
    assert isinstance(out.digest.raw_snr_db_by_bucket, MappingProxyType)
    with pytest.raises(TypeError):
        out.digest.flag_counts["FLAG_BAD_TICK"] = 999  # type: ignore[index]

    # P2-2: NaN payload canonicalization, -0.0 -> +0.0, allow_nan=False
    assert _canon_round(-0.0) == 0.0 and not bool(np.signbit(_canon_round(-0.0)))
    n_pos = np.frombuffer(struct.pack("<I", 0x7FC00001), dtype=np.float32).copy()
    n_neg = np.frombuffer(struct.pack("<I", 0xFFC01234), dtype=np.float32).copy()
    d1 = _build_digest(
        source_name="s",
        modality=ModalityClass.MACRO_FRED,
        data_mode=DataMode.MODE_A_PRE2024,
        horizon_id=HorizonId.H_O2O,
        family_id="F1",
        enabled=True,
        shape=(1,),
        availability=np.asarray([AVAIL_ERA_ABSENT], dtype=np.int8),
        pit_masked_count=0,
        repaired_count=0,
        protected_jump_count=0,
        burnin_masked_count=0,
        flag_counts={},
        raw_snr_db_by_bucket={"17": -0.0},
        purified_snr_db_by_bucket={"17": -0.0},
        noise_reduction_ratio=-0.0,
        mean_purity_score=-0.0,
        ffd_orders={},
        payload_fp32=n_pos,
    )
    d2 = _build_digest(
        source_name="s",
        modality=ModalityClass.MACRO_FRED,
        data_mode=DataMode.MODE_A_PRE2024,
        horizon_id=HorizonId.H_O2O,
        family_id="F1",
        enabled=True,
        shape=(1,),
        availability=np.asarray([AVAIL_ERA_ABSENT], dtype=np.int8),
        pit_masked_count=0,
        repaired_count=0,
        protected_jump_count=0,
        burnin_masked_count=0,
        flag_counts={},
        raw_snr_db_by_bucket={"17": 0.0},
        purified_snr_db_by_bucket={"17": 0.0},
        noise_reduction_ratio=0.0,
        mean_purity_score=0.0,
        ffd_orders={},
        payload_fp32=n_neg,
    )
    assert d1.output_payload_sha256 == d2.output_payload_sha256
    assert d1.digest_sha256 == d2.digest_sha256
    with pytest.raises(ValueError):
        _build_digest(
            source_name="s",
            modality=ModalityClass.MACRO_FRED,
            data_mode=DataMode.MODE_A_PRE2024,
            horizon_id=HorizonId.H_O2O,
            family_id="F1",
            enabled=True,
            shape=(1,),
            availability=np.asarray([AVAIL_ERA_ABSENT], dtype=np.int8),
            pit_masked_count=0,
            repaired_count=0,
            protected_jump_count=0,
            burnin_masked_count=0,
            flag_counts={},
            raw_snr_db_by_bucket={"17": float("nan")},
            purified_snr_db_by_bucket={"17": 0.0},
            noise_reduction_ratio=0.0,
            mean_purity_score=0.0,
            ffd_orders={},
            payload_fp32=n_neg,
        )

    # P2-4 (1..4): thresh < 1, finite weights, duplicate asset_ids in transform, disabled Hampel
    with pytest.raises(ValueError):
        compute_ffd_weights_exact_fp64(0.5, thresh=1.0)
    with pytest.raises(ValueError):
        causal_ffd_1d_fp64(np.ones(10), np.asarray([1.0, float("nan")], dtype=np.float64))
    ts80 = _make_daily_ts(80)
    ffd = CausalPerAssetFFD(CausalFFDConfig(max_width=12, thresh=1e-2, min_valid_obs=20))
    ffd.fit(np.linspace(1.0, 2.0, 80), ts80, [US_EQ], asset_ids=("A",))
    with pytest.raises(ValueError):
        ffd.transform(np.ones((80, 2)), [US_EQ, US_EQ], asset_ids=("A", "A"))
    with pytest.raises((TypeError, ValueError)):
        VolumeProtectedCausalHampel(CausalHampelConfig(enabled=False)).filter(
            np.ones(5), asset_ids=np.full(5, (1 << 63) + 1, dtype=np.uint64)
        )

    # P2-4 (5): successor reconciliation (Case A reversion + Case B persistent shift + 3:2 split)
    rng = np.random.default_rng(742)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, 45)))
    c[30] = c[29] * 1.25  # 1x-vol bad tick
    c[31] = c[29] * 1.01  # reverts to +1% vs c[29] on 9x vol
    o = np.r_[c[0], c[:-1]]
    vv = np.full(45, 1000.0)
    vv[31] = 9000.0
    sr = CausalOHLCVSanitizer().sanitize(
        o, np.maximum(o, c) * 1.001, np.minimum(o, c) * 0.999, c, volume=vv
    )
    assert (int(sr.flags_u32[30]) & FLAG_BAD_TICK) != 0
    assert (int(sr.flags_u32[31]) & FLAG_EARNINGS_PRESERVED) == 0
    assert np.allclose(
        sr.log_returns_clean_fp64[1:], np.log(sr.close_fp64[1:] / sr.close_fp64[:-1])
    )

    # Case B: persistent regime jump (VIX-style, no volume) must NOT cascade-clamp days 31..39!
    cp = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, 45)))
    cp[30:] *= 1.35
    op = np.r_[cp[0], cp[:-1]]
    sr_p = CausalOHLCVSanitizer().sanitize(
        op, np.maximum(op, cp) * 1.001, np.minimum(op, cp) * 0.999, cp
    )
    assert int(np.sum((sr_p.flags_u32[30:40] & FLAG_BAD_TICK) != 0)) <= 1
    assert np.allclose(
        sr_p.log_returns_clean_fp64[1:], np.log(sr_p.close_fp64[1:] / sr_p.close_fp64[:-1])
    )

    # 3:2 split (ratio 2/3 = 0.6667) is reachable under default split_ret_thresh=0.30
    cs = np.full(40, 120.0, dtype=np.float64)
    cs[30:] = 80.0
    vs = np.r_[np.full(30, 1000.0), np.full(10, 1500.0)]
    srs = CausalOHLCVSanitizer().sanitize(cs, cs * 1.005, cs * 0.995, cs, volume=vs)
    assert (int(srs.flags_u32[30]) & FLAG_SPLIT_CLIFF) != 0

    # P2-4 (6): Bridge exact shape checks, disabled tri-state validation & non-tensor hidden
    br = CausalSignalPurifierBridgeFP32(in_dim=2, hidden_dim=4, family_id="F1")
    for bad_p in (torch.ones(1), torch.ones(2, 1)):
        with pytest.raises(ValueError):
            br(torch.zeros(2, 4), torch.zeros(2, 2), bad_p, torch.ones(2, dtype=torch.int8))
    with pytest.raises(TypeError, match="#1934"):
        br(
            np.zeros((2, 4), dtype=np.float32),  # type: ignore[arg-type]
            torch.zeros(2, 2),
            torch.ones(2),
            torch.ones(2, dtype=torch.int8),
        )
    br_off = CausalSignalPurifierBridgeFP32(in_dim=2, hidden_dim=4, family_id="F1", enabled=False)
    with pytest.raises(ValueError, match="tri-state"):
        br_off(
            torch.zeros(2, 4),
            torch.zeros(2, 2),
            torch.ones(2),
            torch.tensor([1, 9], dtype=torch.int8),
        )


def test_carbon_xseam_p0_5_and_cx_asp_2_3_timestamp_mask_and_bounds() -> None:
    """Verify CARBON-XSEAM-P0-5 ERA_ABSENT INT64_MIN masking, CX-ASP-2 (<2**62) & CX-ASP-3."""
    ts_bridge = np.asarray(
        [INT64_MIN, INT64_MIN, -NS_PER_DAY, 0, INT64_MIN, _BASE_TS_2015], dtype=np.int64
    )
    era = np.asarray(
        [
            AVAIL_ERA_ABSENT,
            AVAIL_ERA_ABSENT,
            AVAIL_FRESH,
            AVAIL_STALE_PIT,
            AVAIL_ERA_ABSENT,
            AVAIL_FRESH,
        ],
        dtype=np.int8,
    )
    bmask = np.asarray([False, False, True, True, False, True], dtype=np.bool_)

    # Masked ERA_ABSENT / False INT64_MIN cells skipped cleanly; 0 ns (1970-01-01Z) accepted
    out_era = validate_pit_timestamps_ns(ts_bridge, era_tag=era)
    out_avail = validate_pit_timestamps_ns(ts_bridge, availability_mask=era)
    out_bool = validate_pit_timestamps_ns(ts_bridge, availability_mask=bmask)
    assert np.array_equal(out_era, ts_bridge)
    assert np.array_equal(out_avail, ts_bridge)
    assert np.array_equal(out_bool, ts_bridge)
    assert np.array_equal(
        validate_pit_timestamps_ns(np.asarray([0], dtype=np.int64)),
        np.asarray([0], dtype=np.int64),
    )

    # All-absent INT64_MIN array succeeds when masked
    all_nat = np.full(4, INT64_MIN, dtype=np.int64)
    validate_pit_timestamps_ns(all_nat, era_tag=np.full(4, AVAIL_ERA_ABSENT, dtype=np.int8))

    # Unmasked AND active (FRESH=+1 / STALE_PIT=0 / True) INT64_MIN stay strictly fail-closed
    with pytest.raises(ValueError, match="INT64_MIN"):
        validate_pit_timestamps_ns(ts_bridge)
    for bad_code in (AVAIL_FRESH, AVAIL_STALE_PIT):
        bad_era = era.copy()
        bad_era[1] = bad_code
        with pytest.raises(ValueError, match="INT64_MIN"):
            validate_pit_timestamps_ns(ts_bridge, era_tag=bad_era)
    bad_bmask = bmask.copy()
    bad_bmask[0] = True
    with pytest.raises(ValueError, match="INT64_MIN"):
        validate_pit_timestamps_ns(ts_bridge, availability_mask=bad_bmask)

    # Active non-monotonicity across ERA_ABSENT gap still rejected (1D & 2D)
    ts_nonmono = np.asarray([INT64_MIN, 100, INT64_MIN, 50], dtype=np.int64)
    era_nm = np.asarray([AVAIL_ERA_ABSENT, AVAIL_FRESH, AVAIL_ERA_ABSENT, AVAIL_FRESH], np.int8)
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        validate_pit_timestamps_ns(ts_nonmono, era_tag=era_nm)
    ts_2d = np.column_stack([ts_bridge[:4], ts_nonmono])
    era_2d = np.column_stack([era[:4], era_nm])
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        validate_pit_timestamps_ns(ts_2d, era_tag=era_2d)

    # Strict mask validation: reject both args, unsigned, mixed bool/int, illegal code, bad shape
    with pytest.raises(ValueError, match="at most one"):
        validate_pit_timestamps_ns(ts_bridge, availability_mask=bmask, era_tag=era)
    with pytest.raises((TypeError, ValueError)):
        validate_pit_timestamps_ns(ts_bridge, availability_mask=np.ones(6, dtype=np.uint8))
    with pytest.raises((TypeError, ValueError)):
        validate_pit_timestamps_ns(ts_bridge, era_tag=[True, 1, 1, 1, 1, 1])
    with pytest.raises((TypeError, ValueError)):
        validate_pit_timestamps_ns(ts_bridge, era_tag=[1, True, 1, 1, 1, 1])
    with pytest.raises(ValueError):
        validate_pit_timestamps_ns(ts_bridge, era_tag=np.asarray([2, 1, 1, 1, 1, 1], dtype=np.int8))
    with pytest.raises(ValueError):
        validate_pit_timestamps_ns(ts_bridge, era_tag=era[:-1])
    # Empty T=0 still validates mask shape & dtype fail-closed
    e0 = np.empty((0,), dtype=np.int64)
    validate_pit_timestamps_ns(e0, era_tag=np.empty((0,), dtype=np.int8))
    with pytest.raises(ValueError):
        validate_pit_timestamps_ns(e0, era_tag=np.ones((1,), dtype=np.int8))
    with pytest.raises((TypeError, ValueError)):
        validate_pit_timestamps_ns(e0, availability_mask=np.empty((0,), dtype=np.uint8))

    # Bounded allow_pre_1926 (>= 1850-01-01T00:00:00Z = -3_786_825_600_000_000_000 ns)
    ts_1850 = np.asarray([-3_786_825_600_000_000_000], dtype=np.int64)
    validate_pit_timestamps_ns(ts_1850, allow_pre_1926=True)
    with pytest.raises(ValueError, match="MIN_PRE_1926_TS_NS"):
        validate_pit_timestamps_ns(ts_1850 - 1, allow_pre_1926=True)

    # CX-ASP-2: Mode B strict upper bound ts < 2**62 (reject 2**62 and INT64_MAX)
    max_ok_b = np.asarray([(1 << 62) - 1], dtype=np.int64)
    assert np.array_equal(
        validate_pit_timestamps_ns(max_ok_b, data_mode=DataMode.MODE_B_LIVE_T0), max_ok_b
    )
    for bad_hi in (1 << 62, (1 << 63) - 1):
        with pytest.raises(ValueError, match="2\\*\\*62"):
            validate_pit_timestamps_ns(
                np.asarray([bad_hi], dtype=np.int64), data_mode=DataMode.MODE_B_LIVE_T0
            )
    # Inactive (ERA_ABSENT) Mode B cell with INT64_MAX is skipped cleanly when masked
    validate_pit_timestamps_ns(
        np.asarray([(1 << 63) - 1, SEAL_CUTOFF_TS_NS], dtype=np.int64),
        data_mode=DataMode.MODE_B_LIVE_T0,
        era_tag=np.asarray([AVAIL_ERA_ABSENT, AVAIL_FRESH], dtype=np.int8),
    )

    # compute_staleness_decay_weights_fp64 skips ERA_ABSENT INT64_MIN, rejects active INT64_MIN/2^62
    d_arr = np.asarray([INT64_MIN, 0, _BASE_TS_2015], dtype=np.int64)
    a_arr = np.asarray([INT64_MIN, 0, _BASE_TS_2015], dtype=np.int64)
    av_arr = np.asarray([AVAIL_ERA_ABSENT, AVAIL_FRESH, AVAIL_STALE_PIT], dtype=np.int8)
    w_s, av_s = compute_staleness_decay_weights_fp64(
        a_arr, d_arr, availability=av_arr, halflife_ns=NS_PER_DAY, stale_pit_cutoff_ns=NS_PER_DAY
    )
    assert w_s[0] == 0.0 and av_s[0] == AVAIL_ERA_ABSENT and w_s[1] == 1.0
    with pytest.raises(ValueError, match="INT64_MIN"):
        compute_staleness_decay_weights_fp64(
            a_arr,
            d_arr,
            availability=np.asarray([AVAIL_FRESH, AVAIL_FRESH, AVAIL_FRESH], dtype=np.int8),
            halflife_ns=NS_PER_DAY,
            stale_pit_cutoff_ns=NS_PER_DAY,
        )
    with pytest.raises(ValueError, match="2\\*\\*62"):
        compute_staleness_decay_weights_fp64(
            np.asarray([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            np.asarray([(1 << 63) - 1], dtype=np.int64),
            availability=np.asarray([AVAIL_FRESH], dtype=np.int8),
            halflife_ns=NS_PER_DAY,
            stale_pit_cutoff_ns=NS_PER_DAY,
        )

    # CX-ASP-3: validate_fm8_buckets rejects np.uint64 (valid call control + rejection!)
    assert np.array_equal(
        validate_fm8_buckets(np.asarray([17], dtype=np.int64), 1),
        np.asarray([17], dtype=np.int64),
    )
    with pytest.raises(TypeError, match="unsigned"):
        validate_fm8_buckets(np.asarray([17], dtype=np.uint64), 1)


def test_pass3_p1_n1_and_p2_n1_to_n4_micro_regressions() -> None:
    """Regression proofs for P1-N1 (width==2 conv1d) and P2-N1..P2-N4."""
    # P1-N1: width == 2 (incl. d == 1.0 standard I(1) kernel) across ALL FFD backends!
    rng = np.random.default_rng(801)
    rw = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 80))
    w_d1 = compute_ffd_weights_exact_fp64(1.0)
    assert len(w_d1) == 2
    y_ref, m_ref = causal_ffd_direct_sum_oracle_fp64(rw, w_d1)
    for backend in ("direct_exact", "conv1d_causal", "fft_overlap_save"):
        y_b, m_b = causal_ffd_1d_fp64(rw, w_d1, backend=backend)
        assert np.array_equal(m_b, m_ref)
        assert np.allclose(y_b, y_ref, atol=1e-13, rtol=1e-13)
    # Also test extreme dyadic path of width == 2 under conv1d_causal
    rw_big = rw * 1e200
    yb_ex, mb_ex = causal_ffd_1d_fp64(rw_big, w_d1, backend="direct_exact")
    yb_cv, mb_cv = causal_ffd_1d_fp64(rw_big, w_d1, backend="conv1d_causal")
    assert np.array_equal(mb_cv, mb_ex)
    assert np.allclose(yb_cv, yb_ex, rtol=1e-13)
    # Also test CausalPerAssetFFD configured with conv1d_causal and d_grid=(1.0,)
    ts80 = _make_daily_ts(80)
    ffd_d1 = CausalPerAssetFFD(
        CausalFFDConfig(d_grid=(1.0,), backend="conv1d_causal", min_valid_obs=20)
    ).fit(rw, ts80, [US_EQ], asset_ids=("I1",))
    tr_d1 = ffd_d1.transform(rw, [US_EQ], asset_ids=("I1",))
    assert tr_d1.ffd_orders_used["I1"] == 1.0
    assert np.allclose(tr_d1.values_fp64[1:], np.diff(rw), atol=1e-12)

    # P2-N1: _StrictFP32BackwardGuard.backward(ctx, non-Tensor) raises #1934 TypeError;
    # enforce_strict_ieee_fp32() restores default_dtype from bf16/fp16 -> float32.
    class _Ctx:
        module_ref = None

    for bad_grad in (None, "bad", 123):
        with pytest.raises(TypeError, match="#1934"):
            _StrictFP32BackwardGuard.backward(_Ctx(), bad_grad)  # type: ignore[arg-type]
    for bad_dt in (torch.bfloat16, torch.float16):
        torch.set_default_dtype(bad_dt)
        with pytest.raises(RuntimeError, match="#1934"):
            assert_strict_ieee_fp32_runtime()
        enforce_strict_ieee_fp32()
        assert torch.get_default_dtype() == torch.float32
        assert_strict_ieee_fp32_runtime()

    # P2-N2: cyclic Python lists raise ValueError (not RecursionError); shared DAG passes!
    cyc_int: list[object] = []
    cyc_int.append(cyc_int)
    with pytest.raises(ValueError, match="cyclic"):
        validate_pit_timestamps_ns(cyc_int)
    cyc_mask: list[object] = []
    cyc_mask.append(cyc_mask)
    with pytest.raises(ValueError, match="cyclic"):
        validate_pit_timestamps_ns(np.asarray([0], dtype=np.int64), availability_mask=cyc_mask)
    cyc_bool: list[object] = [True]
    cyc_bool.append(cyc_bool)
    with pytest.raises(ValueError, match="cyclic"):
        validate_pit_timestamps_ns(np.asarray([0], dtype=np.int64), availability_mask=cyc_bool)
    cyc_flt: list[object] = [1.0]
    cyc_flt.append(cyc_flt)
    with pytest.raises(ValueError, match="cyclic"):
        dyadic_prescale_fp64(cyc_flt)
    cyc_obj = np.empty(1, dtype=object)
    cyc_obj[0] = cyc_obj
    with pytest.raises(ValueError, match="cyclic"):
        validate_pit_timestamps_ns(cyc_obj)
    # Non-cyclic shared DAG sublists MUST succeed!
    shared_f = [1.0, 2.0]
    scaled_dag, _ = dyadic_prescale_fp64([shared_f, shared_f])
    assert scaled_dag.shape == (2, 2)
    shared_b = [True, False]
    validate_pit_timestamps_ns(
        np.asarray([[0, INT64_MIN], [NS_PER_DAY, INT64_MIN]], dtype=np.int64),
        availability_mask=[shared_b, shared_b],
    )

    # P2-N3: +50% big-body bad tick repaired at t + flat reversion to c[t-1] (raw ratio 2/3)
    # must CLEAR spurious FLAG_SPLIT_CLIFF at t+1 (purity == 1.0, FFD intact, 0.000e+00 causal)!
    t_len = 50
    c_sp = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.005, t_len)))
    o_sp = np.r_[c_sp[0], c_sp[:-1]]
    c_base = float(c_sp[29])
    o_sp[30] = c_base
    c_sp[30] = c_base * 1.5  # big intraday body (50/150 = 0.333 > 0.15) -> NOT split, repaired
    o_sp[31] = c_base  # flat reversion: raw ratio = 2/3 = 0.6667, intraday body = 0.0!
    c_sp[31] = c_base
    o_sp[32] = c_base
    c_sp[32:] = c_base * np.exp(np.cumsum(rng.normal(0.0, 0.005, t_len - 32)))
    h_sp = np.maximum(o_sp, c_sp) * 1.001
    l_sp = np.minimum(o_sp, c_sp) * 0.999
    v_sp = np.full(t_len, 1000.0, dtype=np.float64)
    ts50 = _make_daily_ts(t_len)
    ffd_sp_cfg = AllSourcesPurifierConfig(
        apply_ffd=True,
        ffd_config=CausalFFDConfig(max_width=10, thresh=1e-2, min_valid_obs=20),
    )
    po_sp = AllSourcesSignalPurifier(ffd_sp_cfg).purify_ohlcv(
        o_sp,
        h_sp,
        l_sp,
        c_sp,
        volume=v_sp,
        obs_ts_ns=ts50,
        fm8_bucket_ids=[US_EQ],
        fit_ffd_prefix_end_ts_ns=int(ts50[28]),
    )
    assert po_sp.ohlcv_result is not None
    assert (int(po_sp.ohlcv_result.flags_u32[30]) & FLAG_BAD_TICK) != 0
    assert (int(po_sp.ohlcv_result.flags_u32[31]) & FLAG_SPLIT_CLIFF) == 0
    assert float(po_sp.purity_score_fp32[31]) == pytest.approx(1.0, abs=1e-6)
    assert po_sp.ffd_result is not None and bool(po_sp.ffd_result.valid_mask[31])
    exp_r31 = math.log(float(po_sp.ohlcv_result.close_fp64[31] / po_sp.ohlcv_result.close_fp64[30]))
    assert abs(float(po_sp.ohlcv_result.log_returns_clean_fp64[31]) - exp_r31) < 1e-12
    # Causality check: mutating bar 32 does NOT alter bars 0..31!
    c_sp2 = c_sp.copy()
    c_sp2[32] = c_base * 5.0
    po_sp2 = AllSourcesSignalPurifier(ffd_sp_cfg).purify_ohlcv(
        o_sp,
        np.maximum(o_sp, c_sp2) * 1.001,
        np.minimum(o_sp, c_sp2) * 0.999,
        c_sp2,
        volume=v_sp,
        obs_ts_ns=ts50,
        fm8_bucket_ids=[US_EQ],
        fit_ffd_prefix_end_ts_ns=int(ts50[28]),
    )
    assert np.array_equal(po_sp.values_fp64[:32], po_sp2.values_fp64[:32])
    assert po_sp2.ohlcv_result is not None
    assert np.array_equal(po_sp.ohlcv_result.flags_u32[:32], po_sp2.ohlcv_result.flags_u32[:32])

    # P2-N4: exact log_returns_clean sync when new_c overflows FP64_MAX or |lr| > 20 clips!
    c_ov = np.full(30, 1.79769e308, dtype=np.float64)
    c_ov[:20] = 1.0e308 * np.exp(np.linspace(0.0, 0.5, 20))
    c_ov[20:25] = 1.79769e308
    c_ov[25] = 1.0e307
    san_clip = CausalOHLCVSanitizer(CausalOHLCVConfig(hampel_repair_mode="hard_clip"))
    r_ov = san_clip.sanitize(c_ov, c_ov, c_ov, c_ov, volume=np.full(30, 1000.0))
    act = r_ov.availability != AVAIL_ERA_ABSENT
    both = act[1:] & act[:-1]
    exp_lr = np.log(r_ov.close_fp64[1:][both]) - np.log(r_ov.close_fp64[:-1][both])
    assert np.allclose(r_ov.log_returns_clean_fp64[1:][both], exp_lr, atol=1e-12, rtol=1e-12)

    # |lr| > 20 clip case (raise split thresholds so bars stay Hampel-eligible, non-vacuous!)
    c_huge = np.ones(15, dtype=np.float64)
    for k in range(1, 12):
        c_huge[k] = c_huge[k - 1] * math.exp(21.0)
    c_huge[12] = c_huge[11] * math.exp(1.0)  # huge negative deviation vs 21.0 median!
    c_huge[13:] = c_huge[12]
    san_med = CausalOHLCVSanitizer(
        CausalOHLCVConfig(
            window=8,
            min_obs=5,
            hampel_repair_mode="median",
            extreme_cliff_log_thresh=50.0,
            split_ret_thresh=1e12,
        )
    )
    r_hg = san_med.sanitize(c_huge, c_huge, c_huge, c_huge, volume=np.full(15, 1000.0))
    assert (int(r_hg.flags_u32[12]) & FLAG_BAD_TICK) != 0
    assert (int(r_hg.flags_u32[12]) & FLAG_SPLIT_CLIFF) == 0
    assert float(r_hg.log_returns_clean_fp64[12]) == pytest.approx(20.0, abs=1e-12)
    act_h = r_hg.availability != AVAIL_ERA_ABSENT
    both_h = act_h[1:] & act_h[:-1]
    exp_lrh = np.log(r_hg.close_fp64[1:][both_h]) - np.log(r_hg.close_fp64[:-1][both_h])
    assert np.allclose(r_hg.log_returns_clean_fp64[1:][both_h], exp_lrh, atol=1e-12, rtol=1e-12)
