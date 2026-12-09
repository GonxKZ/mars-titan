"""Exhaustive verification suite for the V15 Multi-Scale PhD Context Engine (ALL 12 Horizons).

Proves:
1. Canonical 12-horizon superset (`1m, 5m, 15m, 30m, 1h, 4h, 1d, O2O, 7d, 1mth, 3mth, 1y`).
2. Exact Hawkes O(T) recursion vs O(T^2) direct Neumaier sum (max_abs_err <= 1e-12).
3. Strictly causal BVC lagged-volatility & volume-clock VPIN (0.000e+00 future mutation,
   0.000e+00 contemporaneous sigma contamination, plus naive-leak positive control).
4. Exact Lou-Polk-Skouras r_CO + r_OC == r_CC log-additivity (<= 1e-13) + open-clock H_O2O
   same-day close blinding (0.000e+00 drift).
5. Exact LOO (ex-i) cross-asset & cross-market UTC lead-lag (0.000e+00 self-leakage even
   under 99.9% whale weight + 0.000e+00 cross-timezone future leakage across US/CN/CRYPTO).
6. Strictly causal known-event calendar encoder (pre-known countdowns, unscheduled event
   non-leakage, post-event surprise impulse strictly gated by event_avail_ts_ns <= t_dec).
7. Options vol term structure, matched-unit VRP, Binance USD-M 8h funding clamp & carry.
8. Unified MultiScaleContextRouter: 0.000e+00 future-mutation invariance across ALL 12
   horizons, honest [ERA_ABSENT]=-1 pre-1992/pre-inception gating across US/CN/CRYPTO,
   hard MODE_A_PRE2024 (< 2024-01-01) seal enforcement, and adversarial numerical stability.
"""

from __future__ import annotations

import datetime as dt
import math
from enum import IntEnum, StrEnum
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.multiscale_phd_context import (
    ALL_12_HORIZONS,
    BINANCE_FUNDING_PERIODS_PER_YEAR,
    CANONICAL_12_HORIZONS,
    CONTEXT_FEATURE_NAMES,
    DEFAULT_EVENT_TYPES,
    DEFAULT_HAWKES_TAUS_SEC,
    ERA_ABSENT,
    ERA_FRESH,
    EXTERNAL_TARGET_IDX,
    HORIZON_BAND_SPECS,
    INTRADAY_OVERNIGHT_HORIZONS,
    MACRO_MULTI_DAY_HORIZONS,
    NS_PER_DAY,
    NS_PER_HOUR,
    NS_PER_SEC,
    ULTRA_SHORT_HORIZONS,
    MultiScaleContextRouter,
    MultiScaleContextStreams,
    ScheduledEventV15,
    _as_float64_masked_to_nan,
    _assert_mode_a_ts_array,
    _decay_scaled_fp64,
    _exact_finite_sum_fp64,
    _ldexp_power_of_two_array,
    _mul_exp_neg_fp64,
    _safe_exp_neg,
    _safe_log_ratio_fp64,
    _standard_normal_cdf_fp64,
    _welford_corr_1d,
    _welford_mean_var_1d,
    binance_funding_rate_from_premium_fp64,
    bns_signed_jump_variation_fp64,
    bvc_volume_clock_toxicity_fp64,
    coerce_data_mode,
    cross_asset_causal_lead_lag_fp64,
    hawkes_causal_intensity_fp64,
    hawkes_naive_reference_fp64,
    known_event_calendar_encoder_fp64,
    overnight_intraday_tug_of_war_fp64,
    vol_term_structure_and_carry_fp64,
)


def _utc_ns(
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> int:
    epoch = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    cur = dt.datetime(year, month, day, hour, minute, second, tzinfo=dt.UTC)
    delta = cur - epoch
    return (delta.days * 86_400 + delta.seconds) * NS_PER_SEC


# ---------------------------------------------------------------------------
# 1. Canonical 12-Horizon Spec Tests
# ---------------------------------------------------------------------------


def test_all_12_horizons_canonical_spec() -> None:
    expected = (
        "H_1M",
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
    assert ALL_12_HORIZONS == expected
    assert CANONICAL_12_HORIZONS == expected
    assert len(ALL_12_HORIZONS) == 12
    assert ULTRA_SHORT_HORIZONS + INTRADAY_OVERNIGHT_HORIZONS + MACRO_MULTI_DAY_HORIZONS == expected

    for idx, h_code in enumerate(ALL_12_HORIZONS):
        spec = HORIZON_BAND_SPECS[h_code]
        assert spec.slot_index == idx
        assert spec.horizon_code == h_code
        assert spec.duration_sec_equity > 0
        assert spec.duration_sec_crypto > 0


# ---------------------------------------------------------------------------
# 2. Hawkes O(T) vs O(T^2) Direct-Sum Parity (<= 1e-12) & Causality
# ---------------------------------------------------------------------------


def test_hawkes_recursion_parity_vs_naive_o_t2_seconds_and_ns() -> None:
    rng = np.random.default_rng(2026)
    n_events = 140
    # Irregular inter-arrival times spanning sub-second bursts to multi-hour quiet periods
    dts = np.concatenate(
        [
            rng.exponential(scale=45.0, size=60),
            np.array([0.0, 0.0, 15_000.0, 200_000.0]),  # simultaneous + long gap
            rng.exponential(scale=600.0, size=n_events - 64),
        ]
    )
    times_sec = np.cumsum(dts)
    marks_unit = rng.uniform(0.05, 5.0, size=n_events)
    alphas = (0.4, 0.25, 0.15, 0.05)
    mu = 0.125

    fast = hawkes_causal_intensity_fp64(
        times_sec,
        marks_unit,
        taus_sec=DEFAULT_HAWKES_TAUS_SEC,
        baseline_mu=mu,
        alphas=alphas,
    )
    ref = hawkes_naive_reference_fp64(
        times_sec,
        marks_unit,
        taus_sec=DEFAULT_HAWKES_TAUS_SEC,
        baseline_mu=mu,
        alphas=alphas,
    )

    err_state_pre = float(np.max(np.abs(fast["kernel_state_pre"] - ref["kernel_state_pre"])))
    err_state_post = float(np.max(np.abs(fast["kernel_state_post"] - ref["kernel_state_post"])))
    err_int_pre = float(np.max(np.abs(fast["intensity_pre"] - ref["intensity_pre"])))
    err_int_post = float(np.max(np.abs(fast["intensity_post"] - ref["intensity_post"])))

    assert err_state_pre <= 1e-12, f"state_pre err={err_state_pre:.3e}"
    assert err_state_post <= 1e-12, f"state_post err={err_state_post:.3e}"
    assert err_int_pre <= 1e-12, f"intensity_pre err={err_int_pre:.3e}"
    assert err_int_post <= 1e-12, f"intensity_post err={err_int_post:.3e}"

    # High-magnitude adversarial marks (||R||_inf ~ 10^4): verify 1-ULP relative parity (<= 1e-14)
    marks_big = rng.uniform(0.05, 250.0, size=n_events)
    fast_big = hawkes_causal_intensity_fp64(
        times_sec, marks_big, taus_sec=DEFAULT_HAWKES_TAUS_SEC, baseline_mu=mu, alphas=alphas
    )
    ref_big = hawkes_naive_reference_fp64(
        times_sec, marks_big, taus_sec=DEFAULT_HAWKES_TAUS_SEC, baseline_mu=mu, alphas=alphas
    )
    scale_r = max(1.0, float(np.max(np.abs(ref_big["kernel_state_post"]))))
    rel_err_big = (
        float(np.max(np.abs(fast_big["kernel_state_pre"] - ref_big["kernel_state_pre"]))) / scale_r
    )
    assert rel_err_big <= 1e-14, f"high-scale rel_err={rel_err_big:.3e}"
    assert float(np.max(np.abs(fast_big["intensity_pre"] - ref_big["intensity_pre"]))) <= 1e-12

    # Verify exact int64 nanosecond epoch handling (~1.7e18 ns -> zero cancellation!)
    base_ns = _utc_ns(2023, 6, 15, 13, 30, 0)
    times_ns = base_ns + np.round(times_sec * NS_PER_SEC).astype(np.int64)
    fast_ns = hawkes_causal_intensity_fp64(
        times_ns,
        marks_unit,
        taus_sec=DEFAULT_HAWKES_TAUS_SEC,
        baseline_mu=mu,
        alphas=alphas,
        times_are_ns=True,
    )
    ref_ns = hawkes_naive_reference_fp64(
        times_ns,
        marks_unit,
        taus_sec=DEFAULT_HAWKES_TAUS_SEC,
        baseline_mu=mu,
        alphas=alphas,
        times_are_ns=True,
    )
    err_ns = float(np.max(np.abs(fast_ns["intensity_pre"] - ref_ns["intensity_pre"])))
    assert err_ns <= 1e-12, f"ns intensity_pre err={err_ns:.3e}"


def test_hawkes_future_mutation_zero_drift_and_validation() -> None:
    times = np.linspace(0.0, 7200.0, 80, dtype=np.float64)
    marks = np.linspace(1.0, 10.0, 80, dtype=np.float64)
    cut = 40

    base = hawkes_causal_intensity_fp64(times, marks, baseline_mu=0.05)

    times_mut = times.copy()
    marks_mut = marks.copy()
    times_mut[cut + 1 :] = times_mut[cut] + np.cumsum(np.full(80 - cut - 1, 5.0))
    marks_mut[cut + 1 :] *= 10_000.0
    mut = hawkes_causal_intensity_fp64(times_mut, marks_mut, baseline_mu=0.05)

    diff_pre = float(
        np.max(np.abs(base["intensity_pre"][: cut + 1] - mut["intensity_pre"][: cut + 1]))
    )
    diff_post = float(
        np.max(np.abs(base["intensity_post"][: cut + 1] - mut["intensity_post"][: cut + 1]))
    )
    assert diff_pre == 0.0
    assert diff_post == 0.0

    # Non-monotonic timestamps must fail closed
    with pytest.raises(ValueError, match="monotonic"):
        hawkes_causal_intensity_fp64(np.array([10.0, 5.0, 20.0]))


def test_bns_signed_jump_variation_direction_and_causality() -> None:
    rng = np.random.default_rng(11)
    r = rng.normal(0.0, 0.001, size=80)
    r[35] = 0.08  # large upside jump
    r[65] = -0.09  # large downside jump

    res = bns_signed_jump_variation_fp64(r, window=20, min_obs=5)
    assert res["signed_jump_var"][35] > 0.0
    assert res["jump_share"][35] > 0.5
    assert res["signed_jump_var"][65] < 0.0
    assert res["jump_share"][65] > 0.5

    # Future mutation at t > 45 leaves <= 45 bit-exact
    r_mut = r.copy()
    r_mut[46:] = 0.5
    res_mut = bns_signed_jump_variation_fp64(r_mut, window=20, min_obs=5)
    for key in ("rv", "bv", "jump_var", "jump_share", "signed_jump_var"):
        a = res[key][:46]
        b = res_mut[key][:46]
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b))
        assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0


# ---------------------------------------------------------------------------
# 3. BVC Lagged-Volatility Causality & Volume-Clock VPIN Toxicity
# ---------------------------------------------------------------------------


def test_bvc_lagged_vol_causality_zero_future_drift_and_positive_control() -> None:
    rng = np.random.default_rng(42)
    t_len = 120
    rets = rng.normal(0.0, 0.004, size=t_len)
    close = 100.0 * np.exp(np.cumsum(rets))
    volume = rng.uniform(500.0, 2500.0, size=t_len)

    base = bvc_volume_clock_toxicity_fp64(close, volume, vol_window=20, min_vol_obs=5)

    # Conservation & bounds
    vol_err = float(np.max(np.abs((base["buy_volume"] + base["sell_volume"]) - volume)))
    assert vol_err <= 1e-11
    assert np.all((base["buy_prob"] >= 0.0) & (base["buy_prob"] <= 1.0))
    fin_vpin = base["vpin_volume_clock"][np.isfinite(base["vpin_volume_clock"])]
    assert fin_vpin.size > 0
    assert np.all((fin_vpin >= 0.0) & (fin_vpin <= 1.0))

    # Mutate all future bars t > 60 massively -> literal 0.000e+00 change at 0..60
    cut = 60
    close_mut = close.copy()
    vol_mut = volume.copy()
    close_mut[cut + 1 :] *= np.exp(rng.normal(0.0, 0.5, size=t_len - cut - 1))
    vol_mut[cut + 1 :] *= 500.0
    mut = bvc_volume_clock_toxicity_fp64(close_mut, vol_mut, vol_window=20, min_vol_obs=5)

    for key in (
        "lagged_sigma",
        "buy_prob",
        "buy_volume",
        "sell_volume",
        "signed_order_flow",
        "order_imbalance_ratio",
        "vpin_volume_clock",
        "vpin_bar_proxy",
    ):
        a = base[key][: cut + 1]
        b = mut[key][: cut + 1]
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b))
        if fin.any():
            assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0, f"leak in {key}"

    # Strictly lagged sigma check: mutating bar `cut` itself MUST NOT change lagged_sigma[cut]!
    close_bar_t = close.copy()
    close_bar_t[cut] *= 3.0
    mut_t = bvc_volume_clock_toxicity_fp64(close_bar_t, volume, vol_window=20, min_vol_obs=5)
    assert float(abs(base["lagged_sigma"][cut] - mut_t["lagged_sigma"][cut])) == 0.0

    # Positive control: naive full-sample sigma WOULD leak when future bars change!
    naive_sig_base = float(np.std(np.diff(np.log(close)), ddof=1))
    naive_sig_mut = float(np.std(np.diff(np.log(close_mut)), ddof=1))
    assert abs(naive_sig_base - naive_sig_mut) > 0.05


def test_bvc_adversarial_zero_volume_and_constant_price() -> None:
    close = np.full(40, 100.0, dtype=np.float64)
    volume = np.zeros(40, dtype=np.float64)
    res = bvc_volume_clock_toxicity_fp64(close, volume, vol_window=10, min_vol_obs=3)
    assert np.all(np.isfinite(res["buy_prob"]))
    assert np.all(res["buy_prob"] == 0.5)
    assert np.all(res["presence_mask"] == ERA_ABSENT)


# ---------------------------------------------------------------------------
# 4. Lou-Polk-Skouras Overnight vs Intraday Tug-of-War
# ---------------------------------------------------------------------------


def test_lps_log_additivity_open_clock_causality_and_tug_regime() -> None:
    rng = np.random.default_rng(77)
    t_len = 80
    # Construct classic LPS tug-of-war regime: persistent positive overnight, reversing intraday
    r_co_true = 0.008 + rng.normal(0.0, 0.002, size=t_len)
    r_oc_true = -0.75 * r_co_true + rng.normal(0.0, 0.001, size=t_len)
    close = np.empty(t_len, dtype=np.float64)
    open_p = np.empty(t_len, dtype=np.float64)
    open_p[0] = 100.0
    close[0] = open_p[0] * np.exp(r_oc_true[0])
    for t in range(1, t_len):
        open_p[t] = close[t - 1] * np.exp(r_co_true[t])
        close[t] = open_p[t] * np.exp(r_oc_true[t])

    # Include extreme adversarial price shock (crash & rebound)
    open_p[50] = close[49] * 0.25
    close[50] = open_p[50] * 3.10

    res = overnight_intraday_tug_of_war_fp64(open_p, close, window=20, min_obs=5)

    # Exact log-additivity: r_CO + r_OC == r_CC to <= 1e-13
    max_add_err = float(np.max(res["log_additivity_err"]))
    assert max_add_err <= 1e-13, f"LPS log additivity error={max_add_err:.3e}"

    # Verify LPS regime statistics before extreme bar 50
    assert res["tug_of_war_rolling_eod"][40] > 0.0
    assert res["tug_reversal_corr_eod"][40] < -0.5
    assert res["gap_fill_rate_open"][40] > 0.7

    # CRITICAL H_O2O OPEN-CLOCK CAUSALITY: mutating close[t] AND future [t+1:] MUST produce
    # literal 0.000e+00 drift in open-observable features at bar t!
    cut = 40
    open_mut = open_p.copy()
    close_mut = close.copy()
    close_mut[cut] *= 9.5  # mutate SAME-DAY close C_t!
    open_mut[cut + 1 :] *= 4.0
    close_mut[cut + 1 :] *= 0.1
    res_mut = overnight_intraday_tug_of_war_fp64(open_mut, close_mut, window=20, min_obs=5)

    for open_key in (
        "r_co",
        "opening_gap_ratio",
        "tug_of_war_rolling_open",
        "gap_fill_rate_open",
    ):
        assert float(abs(res[open_key][cut] - res_mut[open_key][cut])) == 0.0, (
            f"same-day close leaked into open feature {open_key}"
        )

    # Missing pre-1992 open prices emit ERA_ABSENT
    nan_open = np.full(t_len, np.nan, dtype=np.float64)
    res_nan = overnight_intraday_tug_of_war_fp64(nan_open, close, window=20, min_obs=5)
    assert np.all(res_nan["has_real_open_mask"] == ERA_ABSENT)


# ---------------------------------------------------------------------------
# 5. Cross-Asset LOO (ex-i) & Cross-Market UTC Lead-Lag
# ---------------------------------------------------------------------------


def test_cross_asset_loo_zero_self_leakage_even_under_whale_weight() -> None:
    rng = np.random.default_rng(123)
    t_src, n_assets = 12, 8
    avail_ts = np.array([_utc_ns(2023, 3, 1 + d, 21, 0) for d in range(t_src)], dtype=np.int64)
    rets = rng.normal(0.0, 0.02, size=(t_src, n_assets))
    weights = rng.uniform(0.5, 2.0, size=(t_src, n_assets))
    # Asset 0 is a dominant 99.9% whale (where naive `sum_all - x_i` suffers cancellation!)
    weights[:, 0] = 1e6

    base = cross_asset_causal_lead_lag_fp64(
        rets, avail_ts, avail_ts, source_weights=weights, same_universe_loo=True
    )

    # Perturb whale asset 0 massively -> asset 0's own LOO peer shock changes by literal 0.000e+00!
    rets_mut = rets.copy()
    weights_mut = weights.copy()
    rets_mut[:, 0] += 1e7
    weights_mut[:, 0] *= 1e5
    mut = cross_asset_causal_lead_lag_fp64(
        rets_mut, avail_ts, avail_ts, source_weights=weights_mut, same_universe_loo=True
    )

    assert float(np.max(np.abs(base["lead_shock"][:, 0] - mut["lead_shock"][:, 0]))) == 0.0
    assert float(np.max(np.abs(base["peer_abs_shock"][:, 0] - mut["peer_abs_shock"][:, 0]))) == 0.0
    assert np.array_equal(base["peer_count"][:, 0], mut["peer_count"][:, 0])

    # Brute-force masked reference parity <= 1e-13 across every (t, i)
    for k in range(t_src):
        for i in range(n_assets):
            mask = np.ones(n_assets, dtype=bool)
            mask[i] = False
            expected = float(np.sum(weights[k, mask] * rets[k, mask]) / np.sum(weights[k, mask]))
            assert abs(float(base["lead_shock"][k, i]) - expected) <= 1e-13


def test_cross_market_utc_timezone_strict_causality() -> None:
    # Source col 0 = CN close (07:00 UTC), Source col 1 = US close (21:00 UTC)
    # Two consecutive trading days: 2023-05-10 & 2023-05-11
    avail_2d = np.array(
        [
            [_utc_ns(2023, 5, 10, 7, 0), _utc_ns(2023, 5, 10, 21, 0)],
            [_utc_ns(2023, 5, 11, 7, 0), _utc_ns(2023, 5, 11, 21, 0)],
        ],
        dtype=np.int64,
    )
    vals = np.array([[0.01, 0.04], [-0.02, -0.05]], dtype=np.float64)

    # Target decision timestamps:
    # 0: 2023-05-10 07:00 UTC (CN close -> sees CN day1 only; US day1 21:00 UTC BLOCKED!)
    # 1: 2023-05-10 14:30 UTC (US open  -> sees CN day1 only; US day1 21:00 UTC BLOCKED!)
    # 2: 2023-05-11 01:30 UTC (CN open  -> sees BOTH CN day1 & US day1 21:00 UTC!)
    dec_ts = np.array(
        [
            _utc_ns(2023, 5, 10, 7, 0),
            _utc_ns(2023, 5, 10, 14, 30),
            _utc_ns(2023, 5, 11, 1, 30),
        ],
        dtype=np.int64,
    )

    base = cross_asset_causal_lead_lag_fp64(vals, avail_2d, dec_ts, same_universe_loo=False)
    assert base["peer_count"][0, 0] == 1
    assert abs(float(base["lead_shock"][0, 0]) - 0.01) <= 1e-14
    assert base["peer_count"][1, 0] == 1
    assert abs(float(base["lead_shock"][1, 0]) - 0.01) <= 1e-14
    assert base["peer_count"][2, 0] == 2
    assert abs(float(base["lead_shock"][2, 0]) - 0.025) <= 1e-14

    # Mutate US day1 (21:00 UTC) and ALL day2 bars -> literal 0.000e+00 change at decisions 0 & 1!
    vals_mut = vals.copy()
    vals_mut[0, 1] = 999.0
    vals_mut[1, :] = -999.0
    mut = cross_asset_causal_lead_lag_fp64(vals_mut, avail_2d, dec_ts, same_universe_loo=False)
    assert float(np.max(np.abs(base["lead_shock"][:2] - mut["lead_shock"][:2]))) == 0.0
    # And mutating ONLY day2 (after 01:30 UTC) leaves decision 2 unchanged!
    vals_mut2 = vals.copy()
    vals_mut2[1, :] = -999.0
    mut2 = cross_asset_causal_lead_lag_fp64(vals_mut2, avail_2d, dec_ts, same_universe_loo=False)
    assert float(abs(base["lead_shock"][2, 0] - mut2["lead_shock"][2, 0])) == 0.0


# ---------------------------------------------------------------------------
# 6. Known-Event Calendar Encoder & Post-Event Impulse Decay
# ---------------------------------------------------------------------------


def test_known_event_calendar_encoder_causality_and_unscheduled_protection() -> None:
    t_sched_known = _utc_ns(2023, 1, 1, 0, 0)
    t_fomc = _utc_ns(2023, 6, 14, 18, 0)  # 14:00 EDT = 18:00 UTC
    t_emerg = _utc_ns(2023, 6, 15, 12, 0)

    ev_fomc = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_fomc,
        schedule_known_ts_ns=t_sched_known,
        event_avail_ts_ns=t_fomc,
        surprise_value=-1.5,
    )
    # Unscheduled emergency FOMC: schedule_known_ts_ns == event_avail_ts_ns
    ev_emergency = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_emerg,
        schedule_known_ts_ns=t_emerg,
        event_avail_ts_ns=t_emerg,
        surprise_value=-3.0,
    )

    dec_ts = np.array(
        [
            t_fomc - 12 * NS_PER_HOUR,  # inside 24h Pre-FOMC window
            t_fomc - 1,  # 1 nanosecond BEFORE announcement!
            t_fomc,  # exact announcement timestamp
            t_fomc + 12 * NS_PER_HOUR,  # 12h after announcement (1 tau decay)
        ],
        dtype=np.int64,
    )

    res_base = known_event_calendar_encoder_fp64(
        dec_ts, [ev_fomc], post_event_tau_hours=12.0, pre_event_window_hours=24.0
    )
    fomc_idx = res_base["event_types"].index("FOMC")

    # Pre-FOMC window & zero post-event leak even 1 ns before release!
    assert abs(float(res_base["hours_to_next"][0, fomc_idx]) - 12.0) <= 1e-12
    assert float(res_base["in_pre_window"][0, fomc_idx]) == 1.0
    assert float(res_base["post_event_impulse"][0, fomc_idx]) == 0.0
    assert float(res_base["post_event_impulse"][1, fomc_idx]) == 0.0

    # At & after release: exact exponential decay
    assert abs(float(res_base["post_event_impulse"][2, fomc_idx]) - (-1.5)) <= 1e-14
    assert abs(float(res_base["post_event_impulse"][3, fomc_idx]) - (-1.5 * np.exp(-1.0))) <= 1e-14

    # Adding an unscheduled future emergency meeting causes 0.000e+00 change before t_emerg!
    res_with_emerg = known_event_calendar_encoder_fp64(
        dec_ts, [ev_fomc, ev_emergency], post_event_tau_hours=12.0, pre_event_window_hours=24.0
    )
    d_prox = float(np.max(np.abs(res_base["proximity_decay"] - res_with_emerg["proximity_decay"])))
    d_imp = float(
        np.max(np.abs(res_base["post_event_impulse"] - res_with_emerg["post_event_impulse"]))
    )
    assert d_prox == 0.0
    assert d_imp == 0.0

    # Mutating future surprise before release -> 0.000e+00 drift at pre-release timestamps!
    ev_fomc_mut = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_fomc,
        schedule_known_ts_ns=t_sched_known,
        event_avail_ts_ns=t_fomc,
        surprise_value=999_999.0,
    )
    res_mut = known_event_calendar_encoder_fp64(
        dec_ts[:2], [ev_fomc_mut], post_event_tau_hours=12.0, pre_event_window_hours=24.0
    )
    d_mut = float(
        np.max(np.abs(res_base["post_event_impulse"][:2] - res_mut["post_event_impulse"]))
    )
    assert d_mut == 0.0

    # Deterministic 8h funding clock + 3rd Friday OpEx (2023-06-16) & Quarter-End (2023-06-30)
    cal_ts = np.array(
        [
            _utc_ns(2023, 6, 16, 6, 0),  # 2h before 08:00 UTC funding reset, OpEx day!
            _utc_ns(2023, 6, 30, 15, 0),  # 1h before 16:00 UTC reset, Month+Quarter End!
        ],
        dtype=np.int64,
    )
    cal = known_event_calendar_encoder_fp64(cal_ts)
    assert abs(float(cal["funding_8h_hours_to_reset"][0]) - 2.0) <= 1e-12
    assert abs(float(cal["funding_8h_hours_to_reset"][1]) - 1.0) <= 1e-12
    unit_circle = cal["funding_8h_phase_sin"] ** 2 + cal["funding_8h_phase_cos"] ** 2
    assert np.allclose(unit_circle, 1.0, atol=1e-14)
    assert float(cal["is_opex_day"][0]) == 1.0
    assert float(cal["is_month_end_window"][1]) == 1.0
    assert float(cal["is_quarter_end_window"][1]) == 1.0


# ---------------------------------------------------------------------------
# 7. Vol Term Structure, VRP & Binance 8h Funding Carry
# ---------------------------------------------------------------------------


def test_vol_term_structure_vrp_and_binance_funding_carry() -> None:
    # Verify official Binance USD-M clamp formula: F = P + clamp(0.0001 - P, -0.0005, +0.0005)
    prem = np.array([0.0001, 0.0004, 0.0020, -0.0020], dtype=np.float64)
    f_calc = binance_funding_rate_from_premium_fp64(prem)
    expected_f = np.array([0.0001, 0.0001, 0.0015, -0.0015], dtype=np.float64)
    assert float(np.max(np.abs(f_calc - expected_f))) <= 1e-15

    rng = np.random.default_rng(99)
    n = 90
    vix = rng.uniform(14.0, 26.0, size=n)
    vix1d = vix * rng.uniform(0.75, 1.15, size=n)
    vix9d = vix * rng.uniform(0.85, 1.10, size=n)
    vix3m = vix * rng.uniform(1.02, 1.20, size=n)
    vvix = rng.uniform(80.0, 125.0, size=n)
    skew = rng.uniform(118.0, 148.0, size=n)
    rv = rng.uniform(0.10, 0.22, size=n)
    funding = rng.normal(0.0001, 0.0002, size=n)

    base = vol_term_structure_and_carry_fp64(
        vix=vix,
        rv_21d_ann=rv,
        vix1d=vix1d,
        vix9d=vix9d,
        vix3m=vix3m,
        vvix=vvix,
        skew=skew,
        funding_rate_8h=funding,
        zscore_window=30,
        min_zscore_obs=10,
    )

    # Exact VRP & simple/compounded funding carry formulas
    assert float(np.max(np.abs(base["vrp"] - ((vix / 100.0) ** 2 - rv**2)))) <= 1e-15
    exp_simple = funding * BINANCE_FUNDING_PERIODS_PER_YEAR
    assert float(np.max(np.abs(base["funding_ann_simple"] - exp_simple))) <= 1e-14

    # Future mutation invariance on lagged z-scores & 7d cumulative funding
    cut = 50
    vvix_mut = vvix.copy()
    skew_mut = skew.copy()
    fund_mut = funding.copy()
    vvix_mut[cut + 1 :] *= 10.0
    skew_mut[cut + 1 :] *= 5.0
    fund_mut[cut + 1 :] += 0.05
    mut = vol_term_structure_and_carry_fp64(
        vix=vix,
        rv_21d_ann=rv,
        vix1d=vix1d,
        vix9d=vix9d,
        vix3m=vix3m,
        vvix=vvix_mut,
        skew=skew_mut,
        funding_rate_8h=fund_mut,
        zscore_window=30,
        min_zscore_obs=10,
    )
    for k in ("vvix_zscore", "skew_zscore", "funding_cum_7d", "funding_carry_zscore"):
        a = base[k][: cut + 1]
        b = mut[k][: cut + 1]
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b))
        assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0


# ---------------------------------------------------------------------------
# 8. Unified MultiScaleContextRouter: ALL 12 Horizons Causality, Era Honesty, Mode A
# ---------------------------------------------------------------------------


def _build_full_streams_fixture(
    rng: np.random.Generator,
    t_dec: int,
    *,
    mutate_future: bool = False,
    mutate_same_day_close: bool = False,
    daily_is_open_decision: bool = False,
) -> MultiScaleContextStreams:
    # Intraday 1m bars: 40 past + 20 future (all strictly < 2024-01-01)
    n_id = 60
    id_ts = np.array([t_dec + (i - 39) * 60 * NS_PER_SEC for i in range(n_id)], dtype=np.int64)
    id_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, size=n_id)))
    id_vol = rng.uniform(1000.0, 5000.0, size=n_id)

    # Hawkes events: 25 past + 10 future
    hk_ts = np.array([t_dec + (i - 24) * 180 * NS_PER_SEC for i in range(35)], dtype=np.int64)
    hk_m = rng.uniform(0.5, 5.0, size=35)

    # News arrivals: 10 past + 5 future
    nw_ts = np.array([t_dec + (i - 9) * 600 * NS_PER_SEC for i in range(15)], dtype=np.int64)
    nw_sc = rng.normal(0.2, 1.0, size=15)

    # Daily OHLC: 30 past + 5 future (index 29 is t_dec)
    n_dy = 35
    dy_ts = np.array([t_dec + (i - 29) * NS_PER_DAY for i in range(n_dy)], dtype=np.int64)
    dy_close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n_dy)))
    dy_open = dy_close * np.exp(rng.normal(0.0, 0.005, size=n_dy))

    # Vol term structure + VRP: 30 past + 5 future
    vix = rng.uniform(15.0, 24.0, size=n_dy)
    rv = rng.uniform(0.11, 0.19, size=n_dy)
    vix1d = vix * 0.92
    vix9d = vix * 0.96
    vix3m = vix * 1.12
    vvix = rng.uniform(85.0, 115.0, size=n_dy)
    skew = rng.uniform(122.0, 142.0, size=n_dy)

    # Funding 8h: 30 past + 5 future
    fd_ts = np.array([t_dec + (i - 29) * 8 * NS_PER_HOUR for i in range(n_dy)], dtype=np.int64)
    fd_rate = rng.normal(0.0001, 0.00015, size=n_dy)

    # Cross-asset 6 peers: 30 past + 5 future
    ca_rets = rng.normal(0.0, 0.015, size=(n_dy, 6))
    ca_w = rng.uniform(0.5, 3.0, size=(n_dy, 6))

    # Macro / factor / short-vol / halt streams
    short_vol = rng.uniform(0.35, 0.60, size=n_dy)
    halt_prox = rng.uniform(0.0, 0.25, size=n_dy)
    y_slope = rng.uniform(-0.8, 1.2, size=n_dy)
    c_oas = rng.uniform(3.0, 5.5, size=n_dy)
    pit_inn = rng.normal(0.0, 1.0, size=n_dy)
    real_r = rng.uniform(0.5, 2.2, size=n_dy)
    cape = rng.uniform(25.0, 32.0, size=n_dy)
    fac_mom = rng.normal(0.01, 0.03, size=n_dy)
    fac_disp = rng.uniform(0.5, 2.0, size=n_dy)
    rmt_abs = rng.uniform(0.55, 0.85, size=n_dy)
    mah_turb = rng.uniform(1.0, 6.0, size=n_dy)
    p_ruin = rng.uniform(0.001, 0.02, size=n_dy)

    # Events: one past realized FOMC, one pre-known upcoming CPI, one future surprise
    fut_surprise = 9999.0 if mutate_future else 0.75
    events = [
        ScheduledEventV15(
            "FOMC", t_dec - 6 * NS_PER_HOUR, t_dec - 30 * NS_PER_DAY, t_dec - 6 * NS_PER_HOUR, -0.8
        ),
        ScheduledEventV15(
            "CPI",
            t_dec + 10 * NS_PER_HOUR,
            t_dec - 20 * NS_PER_DAY,
            t_dec + 10 * NS_PER_HOUR,
            fut_surprise,
        ),
    ]

    if mutate_same_day_close:
        dy_close[29] *= 15.0

    if mutate_future:
        id_close[40:] *= 25.0
        id_vol[40:] *= 1000.0
        hk_m[25:] *= 10_000.0
        nw_sc[10:] += 5000.0
        dy_open[30:] *= 12.0
        dy_close[30:] *= 12.0
        vix[30:] = 99.0
        vix1d[30:] = 150.0
        vix9d[30:] = 120.0
        vix3m[30:] = 80.0
        vvix[30:] = 300.0
        skew[30:] = 200.0
        rv[30:] = 0.95
        fd_rate[30:] = 0.25
        ca_rets[30:, :] = 50.0
        short_vol[30:] = 0.99
        halt_prox[30:] = 1.0
        y_slope[30:] = 50.0
        c_oas[30:] = 50.0
        pit_inn[30:] = 50.0
        real_r[30:] = 50.0
        cape[30:] = 500.0
        fac_mom[30:] = 50.0
        fac_disp[30:] = 50.0
        rmt_abs[30:] = 1.0
        mah_turb[30:] = 500.0
        p_ruin[30:] = 0.99

    return MultiScaleContextStreams(
        intraday_avail_ts_ns=id_ts,
        intraday_close=id_close,
        intraday_volume=id_vol,
        hawkes_event_ts_ns=hk_ts,
        hawkes_marks=hk_m,
        news_avail_ts_ns=nw_ts,
        news_impulse_scores=nw_sc,
        daily_avail_ts_ns=dy_ts,
        daily_open=dy_open,
        daily_close=dy_close,
        daily_is_open_decision=daily_is_open_decision,
        vol_avail_ts_ns=dy_ts,
        vix=vix,
        rv_21d_ann=rv,
        vix1d=vix1d,
        vix9d=vix9d,
        vix3m=vix3m,
        vvix=vvix,
        skew=skew,
        funding_avail_ts_ns=fd_ts,
        funding_rate_8h=fd_rate,
        short_vol_avail_ts_ns=dy_ts,
        short_vol_ratio=short_vol,
        limit_halt_avail_ts_ns=dy_ts,
        limit_halt_proximity=halt_prox,
        scheduled_events=events,
        cross_asset_avail_ts_ns=dy_ts,
        cross_asset_returns=ca_rets,
        cross_asset_weights=ca_w,
        target_asset_idx=0,
        macro_avail_ts_ns=dy_ts,
        yield_curve_slope_10y_2y=y_slope,
        credit_spread_oas=c_oas,
        pit_macro_innovation_shock=pit_inn,
        real_rate_pit=real_r,
        shiller_cape_pit4m=cape,
        factor_avail_ts_ns=dy_ts,
        factor_term_momentum=fac_mom,
        factor_crowding_dispersion=fac_disp,
        rmt_absorption_ratio=rmt_abs,
        mahalanobis_turbulence=mah_turb,
        delist_p_ruin_hazard=p_ruin,
    )


def test_router_all_12_horizons_zero_future_mutation_invariance() -> None:
    t_dec = _utc_ns(2023, 8, 15, 16, 0)
    router = MultiScaleContextRouter()

    streams_base = _build_full_streams_fixture(np.random.default_rng(7), t_dec, mutate_future=False)
    streams_mut = _build_full_streams_fixture(np.random.default_rng(7), t_dec, mutate_future=True)

    res_base = router.route(
        streams_base, decision_ts_ns=t_dec, market_id=MarketId.US_EQ, era_year=2023
    )
    res_mut = router.route(
        streams_mut, decision_ts_ns=t_dec, market_id=MarketId.US_EQ, era_year=2023
    )

    assert res_base.horizons == ALL_12_HORIZONS
    assert res_base.tensor.shape == (12, len(CONTEXT_FEATURE_NAMES))
    assert np.isfinite(res_base.tensor).all()
    assert np.all(res_base.horizon_active_mask == ERA_FRESH)
    # Every single channel in all 12 horizons must be active & populated
    assert int(np.sum(res_base.presence_mask == ERA_FRESH)) == 12 * len(CONTEXT_FEATURE_NAMES)

    # LITERAL 0.000e+00 future-mutation invariance across ALL 12 horizons!
    for hi, h_code in enumerate(ALL_12_HORIZONS):
        v_base, m_base = res_base.route_horizon_slice(h_code)
        v_mut, m_mut = res_mut.route_horizon_slice(h_code)
        diff = float(np.max(np.abs(v_base - v_mut)))
        assert diff == 0.0, f"Future leak detected at horizon {h_code}: diff={diff:.3e}"
        assert np.array_equal(m_base, m_mut)
        assert res_base.horizon_active_mask[hi] == ERA_FRESH


def test_router_open_decision_blinds_same_day_close() -> None:
    t_dec = _utc_ns(2023, 8, 15, 13, 30)
    router = MultiScaleContextRouter()

    s_base = _build_full_streams_fixture(
        np.random.default_rng(19),
        t_dec,
        mutate_same_day_close=False,
        daily_is_open_decision=True,
    )
    s_mut = _build_full_streams_fixture(
        np.random.default_rng(19),
        t_dec,
        mutate_same_day_close=True,
        daily_is_open_decision=True,
    )
    r_base = router.route(s_base, decision_ts_ns=t_dec, market_id=MarketId.US_EQ)
    r_mut = router.route(s_mut, decision_ts_ns=t_dec, market_id=MarketId.US_EQ)
    assert float(np.max(np.abs(r_base.tensor - r_mut.tensor))) == 0.0


def test_router_pre_1992_era_absent_honesty_across_markets() -> None:
    router = MultiScaleContextRouter()

    # 1. US 1975 (pre-1992 century era): intraday/O2O/options/Hawkes/BVC MUST be ERA_ABSENT (-1),
    # while daily/multi-day macro/Shiller/factor/RMT channels stay ERA_FRESH (+1)!
    t_1975 = _utc_ns(1975, 6, 16, 20, 0)
    streams_1975 = _build_full_streams_fixture(np.random.default_rng(5), t_1975)
    res_us_75 = router.route(
        streams_1975, decision_ts_ns=t_1975, market_id=MarketId.US_EQ, era_year=1975
    )
    assert np.isfinite(res_us_75.tensor).all()

    absent_us_75 = {"H_1M", "H_5M", "H_15M", "H_30M", "H_1H", "H_4H", "H_O2O"}
    active_us_75 = {"H_1D", "H_1W", "H_1MTH", "H_3MTH", "H_1Y"}
    for hi, hc in enumerate(ALL_12_HORIZONS):
        if hc in absent_us_75:
            assert res_us_75.horizon_active_mask[hi] == ERA_ABSENT
            assert np.all(res_us_75.presence_mask[hi] == ERA_ABSENT)
            assert float(np.max(np.abs(res_us_75.tensor[hi]))) == 0.0
        else:
            assert hc in active_us_75
            assert res_us_75.horizon_active_mask[hi] == ERA_FRESH
            # Inside H_1D..H_1Y in 1975, pre-inception channels (Hawkes, BVC, VIX, Funding) are -1!
            idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
            pre_inc_chs = (
                "hawkes_intensity_5m",
                "bvc_vpin_toxicity",
                "vix_slope_3m_1m",
                "crypto_funding_ann_carry",
            )
            for ch in pre_inc_chs:
                assert res_us_75.presence_mask[hi, idx_of[ch]] == ERA_ABSENT
                assert res_us_75.tensor[hi, idx_of[ch]] == 0.0
            # Genuinely historical 1975 channels (Shiller +4M, factors, RMT, LOO) are +1!
            hist_chs = (
                "shiller_cape_pit4m",
                "factor_term_momentum",
                "rmt_absorption_ratio",
                "cross_asset_loo_lead_shock",
            )
            for ch in hist_chs:
                assert res_us_75.presence_mask[hi, idx_of[ch]] == ERA_FRESH

    # 2. CN pre-1992 (1989): ALL 12 horizons strictly ERA_ABSENT (-1)
    t_1989 = _utc_ns(1989, 6, 1, 7, 0)
    res_cn_89 = router.route(
        MultiScaleContextStreams(), decision_ts_ns=t_1989, market_id="CN", era_year=1989
    )
    assert np.all(res_cn_89.horizon_active_mask == ERA_ABSENT)
    assert np.all(res_cn_89.presence_mask == ERA_ABSENT)
    assert float(np.max(np.abs(res_cn_89.tensor))) == 0.0

    # 3. CRYPTO 2015: daily+ active (+1), sub-day intraday absent (-1) before 2017 Binance launch
    t_2015 = _utc_ns(2015, 6, 15, 0, 0)
    res_cr_15 = router.route(
        MultiScaleContextStreams(), decision_ts_ns=t_2015, market_id="CRYPTO", era_year=2015
    )
    subday = {"H_1M", "H_5M", "H_15M", "H_30M", "H_1H", "H_4H"}
    for hi, hc in enumerate(ALL_12_HORIZONS):
        expected_st = ERA_ABSENT if hc in subday else ERA_FRESH
        assert res_cr_15.horizon_active_mask[hi] == expected_st


def test_router_hard_mode_a_pre2024_seal_and_mode_b_live() -> None:
    router = MultiScaleContextRouter()

    # Exact boundary: SEAL_CUTOFF_TS_NS - 1 (2023-12-31T23:59:59.999999999Z) PASSES Mode A!
    res_ok = router.route(
        MultiScaleContextStreams(),
        decision_ts_ns=SEAL_CUTOFF_TS_NS - 1,
        market_id=MarketId.CRYPTO_24X7,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert res_ok.era_year == 2023
    assert np.isfinite(res_ok.tensor).all()

    # Exact cutoff: 2024-01-01T00:00:00Z MUST FAIL CLOSED with SealViolationError!
    with pytest.raises(SealViolationError):
        router.route(
            MultiScaleContextStreams(),
            decision_ts_ns=SEAL_CUTOFF_TS_NS,
            market_id=MarketId.US_EQ,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Stream containing any 2024+ timestamp MUST FAIL CLOSED under Mode A even if decision < 2024!
    t_2023 = _utc_ns(2023, 12, 20, 16, 0)
    bad_streams = MultiScaleContextStreams(
        macro_avail_ts_ns=np.array([t_2023, SEAL_CUTOFF_TS_NS], dtype=np.int64),
        yield_curve_slope_10y_2y=np.array([-0.4, -0.3], dtype=np.float64),
    )
    with pytest.raises(SealViolationError):
        router.route(
            bad_streams,
            decision_ts_ns=t_2023,
            market_id=MarketId.US_EQ,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Realized 2024 event under Mode A MUST FAIL CLOSED!
    bad_ev_streams = MultiScaleContextStreams(
        scheduled_events=[
            ScheduledEventV15(
                "FOMC",
                SEAL_CUTOFF_TS_NS + 30 * NS_PER_DAY,
                t_2023,
                SEAL_CUTOFF_TS_NS + 30 * NS_PER_DAY,
                0.5,
            )
        ]
    )
    with pytest.raises(SealViolationError):
        router.route(
            bad_ev_streams,
            decision_ts_ns=t_2023,
            market_id=MarketId.US_EQ,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Mode B (live 1926 -> T-0) explicitly accepts 2024+ timestamps cleanly!
    t_2024 = _utc_ns(2024, 6, 15, 16, 0)
    res_b = router.route(
        MultiScaleContextStreams(
            macro_avail_ts_ns=np.array([t_2023, t_2024], dtype=np.int64),
            yield_curve_slope_10y_2y=np.array([-0.4, -0.25], dtype=np.float64),
        ),
        decision_ts_ns=t_2024,
        market_id=MarketId.US_EQ,
        data_mode=DataMode.MODE_B_LIVE_T0,
    )
    assert res_b.era_year == 2024
    assert res_b.data_mode == DataMode.MODE_B_LIVE_T0
    assert np.isfinite(res_b.tensor).all()


def test_router_adversarial_extreme_values_nan_holes_and_empty() -> None:
    """Adversarial stability test: extreme scales, NaN holes, zeros & empty streams stay finite."""
    router = MultiScaleContextRouter()
    t_dec = _utc_ns(2023, 10, 10, 15, 0)

    # Empty streams -> 100% finite zeros + honest ERA_ABSENT masks
    res_empty = router.route(
        MultiScaleContextStreams(), decision_ts_ns=t_dec, market_id=MarketId.US_EQ
    )
    assert np.isfinite(res_empty.tensor).all()
    assert res_empty.to_dict()["all_finite"] is True

    # Adversarial extreme magnitudes + NaN/Inf holes inside streams
    ts = np.array([t_dec - (10 - i) * NS_PER_DAY for i in range(11)], dtype=np.int64)
    adv = MultiScaleContextStreams(
        intraday_avail_ts_ns=ts,
        intraday_close=np.array(
            [1e6, 1e6 + 1e-4, np.nan, 1e6, 1e6, 1e6, 1e-4, 1e-4, 1e6, 1e6, 1e6], dtype=np.float64
        ),
        intraday_volume=np.array(
            [0.0, 1e9, np.nan, 0.0, 1e-9, 1e9, 0.0, 1.0, 1e9, 0.0, 1e9], dtype=np.float64
        ),
        daily_avail_ts_ns=ts,
        daily_open=np.array([1e5, np.nan, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5]),
        daily_close=np.array([1e5, 1e5, np.nan, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5, 1e5]),
        vol_avail_ts_ns=ts,
        vix=np.full(11, 20.0),
        rv_21d_ann=np.full(11, 0.0),
        funding_avail_ts_ns=ts,
        funding_rate_8h=np.array([0.5, -0.5, np.nan, 0.0, 0.0001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        macro_avail_ts_ns=ts,
        yield_curve_slope_10y_2y=np.array([np.nan] * 10 + [np.inf]),
    )
    res_adv = router.route(adv, decision_ts_ns=t_dec, market_id=MarketId.CRYPTO_24X7)
    assert np.isfinite(res_adv.tensor).all()


def test_real_disk_cboe_v15_clean_layer_readonly_smoke() -> None:
    """Read-only smoke check on actual harvested v15_clean_data_layer CBOE Mode A Parquets."""
    cboe_dir = Path(
        "/home/gpic/.local/state/mars-titan/v15_clean_data_layer/modeA_pre2024/macro_cboe"
    )
    vix_p = cboe_dir / "VIX.parquet"
    vix3m_p = cboe_dir / "VIX3M.parquet"
    skew_p = cboe_dir / "SKEW.parquet"
    if not (vix_p.exists() and vix3m_p.exists() and skew_p.exists()):
        pytest.skip("v15_clean_data_layer CBOE parquets not present on this host")

    import pandas as pd

    df_vix = pd.read_parquet(vix_p)[["obs_date", "avail_ts_ns", "value"]].rename(
        columns={"value": "vix"}
    )
    df_3m = pd.read_parquet(vix3m_p)[["obs_date", "value"]].rename(columns={"value": "vix3m"})
    df_sk = pd.read_parquet(skew_p)[["obs_date", "value"]].rename(columns={"value": "skew"})
    merged = df_vix.merge(df_3m, on="obs_date", how="inner").merge(
        df_sk, on="obs_date", how="inner"
    )
    merged = merged.sort_values("avail_ts_ns").tail(120)

    out = vol_term_structure_and_carry_fp64(
        vix=merged["vix"].to_numpy(dtype=np.float64),
        vix3m=merged["vix3m"].to_numpy(dtype=np.float64),
        skew=merged["skew"].to_numpy(dtype=np.float64),
        rv_21d_ann=np.full(len(merged), 0.14, dtype=np.float64),
        timestamps_ns=merged["avail_ts_ns"].to_numpy(dtype=np.int64),
        zscore_window=30,
        min_zscore_obs=10,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert np.isfinite(out["vix_slope_3m_1m"]).all()
    assert np.isfinite(out["vrp"]).all()
    assert np.isfinite(out["skew_zscore"][-1])
    assert int(merged["avail_ts_ns"].max()) < SEAL_CUTOFF_TS_NS


# ---------------------------------------------------------------------------
# 9. Codex Astra Max Pass 1B Regression Tests (P0-15, P0-16, P1-17, P1-18, P2-1..3)
# ---------------------------------------------------------------------------


def test_p0_15_cross_enum_data_mode_seal_and_era_year_validation() -> None:
    """Only recognized DataMode enums/str/exact-int are accepted; unrelated enums fail closed."""
    from mars_titan.v15.families.dataset_era_adapter import DataMode as FamilyDataMode

    class _ForeignStrDataMode(StrEnum):
        MODE_A_PRE2024 = "MODE_A_PRE2024"
        MODE_B_LIVE_T0 = "MODE_B_LIVE_T0"

    class _ForeignIntEnum(IntEnum):
        ZERO = 0
        ONE = 1

    assert coerce_data_mode(DataMode.MODE_A_PRE2024) == DataMode.MODE_A_PRE2024
    assert coerce_data_mode(DataMode.MODE_B_LIVE_T0) == DataMode.MODE_B_LIVE_T0
    assert coerce_data_mode(FamilyDataMode.MODE_A_PRE2024) == DataMode.MODE_A_PRE2024
    assert coerce_data_mode(FamilyDataMode.MODE_B_LIVE_T0) == DataMode.MODE_B_LIVE_T0
    assert coerce_data_mode("MODE_A_PRE2024") == DataMode.MODE_A_PRE2024
    assert coerce_data_mode("MODE_B_LIVE_T0") == DataMode.MODE_B_LIVE_T0
    assert coerce_data_mode(0) == DataMode.MODE_A_PRE2024
    assert coerce_data_mode(1) == DataMode.MODE_B_LIVE_T0

    for bad_mode in ("MODE_C", "unknown", 2, -1):
        with pytest.raises(ValueError):
            coerce_data_mode(bad_mode)

    # Unrelated enums (incl. MarketId.US_EQ == 1 & EraTag.FRESH == 1!) MUST fail closed!
    for bad_enum_or_type in (
        MarketId.US_EQ,
        MarketId.CN_A,
        EraTag.FRESH,
        _ForeignStrDataMode.MODE_A_PRE2024,
        _ForeignIntEnum.ONE,
        True,
        False,
        None,
        1.5,
    ):
        with pytest.raises(TypeError):
            coerce_data_mode(bad_enum_or_type)  # type: ignore[arg-type]

    router = MultiScaleContextRouter()
    t_2024 = _utc_ns(2024, 2, 1, 16, 0)
    t_2023 = _utc_ns(2023, 12, 20, 16, 0)

    # Passing MarketId.US_EQ as data_mode MUST NOT promote to MODE_B_LIVE_T0!
    with pytest.raises(TypeError, match="Unrecognized Enum"):
        router.route(
            MultiScaleContextStreams(),
            decision_ts_ns=t_2024,
            market_id=MarketId.US_EQ,
            data_mode=MarketId.US_EQ,  # type: ignore[arg-type]
        )

    # FamilyDataMode.MODE_A_PRE2024 (StrEnum) & string MUST reject 2024 at ALL entry points!
    for mode_a_variant in (FamilyDataMode.MODE_A_PRE2024, "MODE_A_PRE2024"):
        with pytest.raises(SealViolationError):
            router.route(
                MultiScaleContextStreams(),
                decision_ts_ns=t_2024,
                market_id=MarketId.US_EQ,
                data_mode=mode_a_variant,
            )
        with pytest.raises(SealViolationError):
            router.route(
                MultiScaleContextStreams(
                    macro_avail_ts_ns=np.array([t_2023, t_2024], dtype=np.int64),
                    yield_curve_slope_10y_2y=np.array([-0.4, -0.3]),
                ),
                decision_ts_ns=t_2023,
                market_id=MarketId.US_EQ,
                data_mode=mode_a_variant,
            )
        with pytest.raises(SealViolationError):
            cross_asset_causal_lead_lag_fp64(
                np.array([[0.01, 0.02]]),
                np.array([t_2024], dtype=np.int64),
                np.array([t_2024], dtype=np.int64),
                data_mode=mode_a_variant,
            )
        with pytest.raises(SealViolationError):
            known_event_calendar_encoder_fp64(
                np.array([t_2024], dtype=np.int64), data_mode=mode_a_variant
            )
        with pytest.raises(SealViolationError):
            vol_term_structure_and_carry_fp64(
                vix=np.array([20.0]),
                timestamps_ns=np.array([t_2024], dtype=np.int64),
                data_mode=mode_a_variant,
            )

    # Forged era_year contradicting decision_ts_ns (e.g., 1926 ts claiming 2023) MUST fail!
    t_1926 = _utc_ns(1926, 7, 1, 20, 0)
    with pytest.raises(ValueError, match="contradicts"):
        router.route(
            MultiScaleContextStreams(),
            decision_ts_ns=t_1926,
            market_id=MarketId.US_EQ,
            era_year=2023,
        )


def test_p0_16_future_record_existence_invariance_all_event_types() -> None:
    """Appending ANY future-known event record causes 0.000e+00 change for ALL event types."""
    t_midnight = _utc_ns(2023, 6, 15, 0, 0)
    dec_ts = np.array([t_midnight, t_midnight + 3 * NS_PER_HOUR], dtype=np.int64)

    base = known_event_calendar_encoder_fp64(dec_ts, events=())
    f_idx = base["event_types"].index("FUNDING_8H")
    assert abs(float(base["hours_to_next"][0, f_idx]) - 8.0) <= 1e-12
    exp_hl = math.exp(-math.log(2.0) * 8.0 / 24.0)
    assert abs(float(base["proximity_decay"][0, f_idx]) - exp_hl) <= 1e-12
    assert int(base["presence_mask"][0, f_idx]) == ERA_FRESH

    # Exact Codex counterexample: append a future-known FUNDING_8H record tomorrow
    fut_known = t_midnight + NS_PER_DAY
    fut_sched = fut_known + 8 * NS_PER_HOUR
    ev_fut_funding = ScheduledEventV15(
        event_type="FUNDING_8H",
        scheduled_ts_ns=fut_sched,
        schedule_known_ts_ns=fut_known,
        event_avail_ts_ns=fut_sched,
        surprise_value=0.02,
    )
    mut_fund = known_event_calendar_encoder_fp64(dec_ts, events=[ev_fut_funding])
    assert np.array_equal(base["presence_mask"], mut_fund["presence_mask"])
    for key in (
        "hours_to_next",
        "proximity_decay",
        "in_pre_window",
        "post_event_impulse",
        "post_event_activity",
    ):
        a = base[key]
        b = mut_fund[key]
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b))
        if fin.any():
            assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0

    # Exhaustive future-record-existence mutation across EVERY event type in DEFAULT_EVENT_TYPES
    for et in DEFAULT_EVENT_TYPES:
        ev_fut = ScheduledEventV15(
            event_type=et,
            scheduled_ts_ns=fut_sched,
            schedule_known_ts_ns=fut_known,
            event_avail_ts_ns=fut_sched,
            surprise_value=5.0,
        )
        mut_et = known_event_calendar_encoder_fp64(dec_ts, events=[ev_fut])
        assert np.array_equal(base["presence_mask"], mut_et["presence_mask"]), f"mask leak {et}"
        for key in (
            "hours_to_next",
            "proximity_decay",
            "in_pre_window",
            "post_event_impulse",
            "post_event_activity",
        ):
            a = base[key]
            b = mut_et[key]
            fin = np.isfinite(a)
            assert np.array_equal(fin, np.isfinite(b)), f"fin leak {et}:{key}"
            if fin.any():
                assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0, f"val leak {et}:{key}"


def test_p1_17_default_h_o2o_open_clock_and_separate_open_close_clocks() -> None:
    """Default H_O2O MUST blind same-day close (0.000e+00); explicit open/close clocks bind all."""
    router = MultiScaleContextRouter(lps_window=10, lps_min_obs=3)
    n_days = 15
    t_open = _utc_ns(2023, 7, 20, 13, 30)  # 09:30 EDT
    open_ts = np.array(
        [t_open - (n_days - 1 - i) * NS_PER_DAY for i in range(n_days)], dtype=np.int64
    )
    close_ts = open_ts + int(6.5 * NS_PER_HOUR)  # 16:00 EDT

    # Exact Codex counterexample: flat prior prices 100, current open 100, close 100 vs 110
    d_open = np.full(n_days, 100.0, dtype=np.float64)
    d_close_a = np.full(n_days, 100.0, dtype=np.float64)
    d_close_b = d_close_a.copy()
    d_close_b[-1] = 110.0

    # 1. Default config (daily_is_open_decision=False, single legacy daily_avail_ts_ns at 09:30):
    # Exact Pass 3B 2B-P0-3 witness: ALL 12 horizons (H_O2O, H_1D, H_1W, ...) MUST be
    # 0.000e+00 invariant to current close mutation (100 -> 110) — NEVER -0.09531018 on H_1D!
    res_a = router.route(
        MultiScaleContextStreams(
            daily_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    res_b = router.route(
        MultiScaleContextStreams(
            daily_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    assert float(np.max(np.abs(res_a.tensor - res_b.tensor))) == 0.0
    assert np.array_equal(res_a.presence_mask, res_b.presence_mask)
    for hc in ALL_12_HORIZONS:
        sl_a, m_a = res_a.route_horizon_slice(hc)
        sl_b, m_b = res_b.route_horizon_slice(hc)
        assert float(np.max(np.abs(sl_a - sl_b))) == 0.0, f"legacy 09:30 leak in {hc}"
        assert np.array_equal(m_a, m_b), f"legacy 09:30 mask leak in {hc}"

    # 1b. Legacy single daily_avail_ts_ns at 09:30 queried mid-session (11:30 EDT < 16:00 close):
    # Same UTC calendar day without explicit daily_close_avail_ts_ns MUST STILL blind close_t!
    t_midday = t_open + 2 * NS_PER_HOUR
    res_mid_a = router.route(
        MultiScaleContextStreams(
            daily_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_midday,
        market_id=MarketId.US_EQ,
    )
    res_mid_b = router.route(
        MultiScaleContextStreams(
            daily_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_midday,
        market_id=MarketId.US_EQ,
    )
    assert float(np.max(np.abs(res_mid_a.tensor - res_mid_b.tensor))) == 0.0
    assert np.array_equal(res_mid_a.presence_mask, res_mid_b.presence_mask)

    # 2. Separate daily_open_avail_ts_ns / daily_close_avail_ts_ns at 09:30 EDT:
    # ALL 12 horizons MUST be 0.000e+00 invariant to unobserved 16:00 EDT close!
    res_sep_a = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_close_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    res_sep_b = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_close_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    assert float(np.max(np.abs(res_sep_a.tensor - res_sep_b.tensor))) == 0.0
    assert np.array_equal(res_sep_a.presence_mask, res_sep_b.presence_mask)

    # 3. Exact Astra 2B-P0-3 counterexample: explicit daily_open_avail_ts_ns + legacy
    # daily_avail_ts_ns at close (daily_close_avail_ts_ns omitted!) -> H_1D AND ALL 12
    # horizons MUST blind unclosed close_t (0.000e+00 drift, NEVER -0.09531018)!
    res_mix_a = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    res_mix_b = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    h1d_a, h1d_ma = res_mix_a.route_horizon_slice("H_1D")
    h1d_b, h1d_mb = res_mix_b.route_horizon_slice("H_1D")
    assert float(np.max(np.abs(h1d_a - h1d_b))) == 0.0
    assert np.array_equal(h1d_ma, h1d_mb)
    assert float(np.max(np.abs(res_mix_a.tensor - res_mix_b.tensor))) == 0.0

    # 4. Open-clock-only stream (daily_open_avail_ts_ns set, both close clocks omitted):
    # ALL 12 horizons MUST blind unconfirmed close_t (0.000e+00 drift)!
    res_open_only_a = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    res_open_only_b = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_open,
        market_id=MarketId.US_EQ,
    )
    assert float(np.max(np.abs(res_open_only_a.tensor - res_open_only_b.tensor))) == 0.0

    # 5. Positive control: explicit daily_close_avail_ts_ns <= dec_ns at 16:00 EDT close
    # DOES cleanly propagate confirmed EOD close into H_1D (while daily_is_open_decision blinds it)
    t_close = int(close_ts[-1])
    res_eod_a = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_close_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_a,
        ),
        decision_ts_ns=t_close,
        market_id=MarketId.US_EQ,
    )
    res_eod_b = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts,
            daily_close_avail_ts_ns=close_ts,
            daily_open=d_open,
            daily_close=d_close_b,
        ),
        decision_ts_ns=t_close,
        market_id=MarketId.US_EQ,
    )
    tug_idx = CONTEXT_FEATURE_NAMES.index("lps_tug_of_war_spread")
    h1d_eod_a, _ = res_eod_a.route_horizon_slice("H_1D")
    h1d_eod_b, _ = res_eod_b.route_horizon_slice("H_1D")
    assert abs(float(h1d_eod_b[tug_idx] - h1d_eod_a[tug_idx]) - (-math.log(1.1))) <= 1e-13


def test_p1_18_bvc_bulk_bucket_consumption_zero_tape_length_dependency() -> None:
    """Exact O(1) bulk bucket consumption: scale-invariant, zero promotion, zero tape-length dep."""
    # Exact Codex Pass 1B witness: bucket_volume=1.0, first-bar volume=200,000, 2-row vs 3-row
    c2 = np.array([100.0, 101.0], dtype=np.float64)
    v2 = np.array([200_000.0, 1.0], dtype=np.float64)
    c3 = np.array([100.0, 101.0, 102.0], dtype=np.float64)
    v3 = np.array([200_000.0, 1.0, 50_000.0], dtype=np.float64)

    r2 = bvc_volume_clock_toxicity_fp64(c2, v2, bucket_volume=1.0, vol_window=5, min_vol_obs=2)
    r3 = bvc_volume_clock_toxicity_fp64(c3, v3, bucket_volume=1.0, vol_window=5, min_vol_obs=2)

    assert int(r2["completed_buckets_cum"][0]) == 200_000
    assert int(r3["completed_buckets_cum"][0]) == 200_000
    assert int(r2["completed_buckets_cum"][1]) == 200_001
    assert int(r3["completed_buckets_cum"][1]) == 200_001
    assert float(np.max(np.abs(r2["vpin_volume_clock"] - r3["vpin_volume_clock"][:2]))) == 0.0

    # Exact fractional remainder conservation across bars: 200_000.25 + 0.50 + 0.25 == 200_001!
    c_rem = np.array([100.0, 101.0, 102.0], dtype=np.float64)
    v_rem = np.array([200_000.25, 0.50, 0.25], dtype=np.float64)
    r_rem = bvc_volume_clock_toxicity_fp64(
        c_rem, v_rem, bucket_volume=1.0, vol_window=5, min_vol_obs=2
    )
    assert int(r_rem["completed_buckets_cum"][0]) == 200_000
    assert int(r_rem["completed_buckets_cum"][1]) == 200_000
    assert int(r_rem["completed_buckets_cum"][2]) == 200_001

    # Exact Codex Pass 2B scale-invariance witness: bucket = 2**-38, 4 bars of 0.75 * 2**-38
    # MUST report exactly 3 completed buckets [0, 1, 2, 3] (NEVER 4!)
    b_tiny = 2.0**-38
    c_tiny = np.array([100.0, 100.5, 101.0, 101.5], dtype=np.float64)
    v_tiny = np.full(4, 0.75 * b_tiny, dtype=np.float64)
    r_tiny = bvc_volume_clock_toxicity_fp64(
        c_tiny, v_tiny, bucket_volume=b_tiny, vol_window=3, min_vol_obs=2
    )
    assert list(r_tiny["completed_buckets_cum"].tolist()) == [0, 1, 2, 3]

    # Exact Codex Pass 3B zero-upward-promotion witness: v_bkt=1.0, vol=1.0 - 2**-52 -> 0!
    # Adding the exact missing 2**-52 on the next bar completes bucket 1.
    c_sub = np.array([100.0, 100.5], dtype=np.float64)
    v_sub = np.array([1.0 - 2.0**-52, 2.0**-52], dtype=np.float64)
    r_sub = bvc_volume_clock_toxicity_fp64(
        c_sub, v_sub, bucket_volume=1.0, vol_window=3, min_vol_obs=2
    )
    assert list(r_sub["completed_buckets_cum"].tolist()) == [0, 1]

    # Extreme 1-ULP sub-bucket witness: 1.0 - 2**-53 + 2**-54 < 1.0 (0 buckets!) -> +2**-54 == 1!
    c_ulp = np.array([100.0, 100.5, 101.0], dtype=np.float64)
    v_ulp = np.array([1.0 - 2.0**-53, 2.0**-54, 2.0**-54], dtype=np.float64)
    r_ulp = bvc_volume_clock_toxicity_fp64(
        c_ulp, v_ulp, bucket_volume=1.0, vol_window=3, min_vol_obs=2
    )
    assert list(r_ulp["completed_buckets_cum"].tolist()) == [0, 0, 1]

    # Exact Codex Pass 4B witness: [0.5 - 2**-54, 0.5] has exact sum 1 - 2**-54 < 1.0 -> [0, 0]!
    # Adding the exact missing 2**-54 on bar 2 completes bucket 1 -> [0, 0, 1]!
    c_4b = np.array([100.0, 100.5, 101.0], dtype=np.float64)
    v_4b = np.array([0.5 - 2.0**-54, 0.5, 2.0**-54], dtype=np.float64)
    r_4b = bvc_volume_clock_toxicity_fp64(
        c_4b, v_4b, bucket_volume=1.0, vol_window=3, min_vol_obs=2
    )
    assert list(r_4b["completed_buckets_cum"].tolist()) == [0, 0, 1]

    # Exact Codex Pass 5B-1 witness 1: vol=1.0, v_bkt=2**-100 (exact quotient 2**100 > INT64_MAX)
    # MUST fail closed with OverflowError (NEVER silently saturate to 2**63 - 1!)
    with pytest.raises(OverflowError, match="INT64_MAX"):
        bvc_volume_clock_toxicity_fp64(
            np.array([100.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
            bucket_volume=2.0**-100,
            vol_window=3,
            min_vol_obs=2,
        )

    # Exact Codex Pass 5B-1 witness 2: adaptive bucket_volume=None, mult=2.0, bar0 = 2**1023
    # MUST compute v_bkt_q = Fraction(2) * Fraction(2**1023) without binary64 overflow -> [0, 1]!
    r_huge = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0], dtype=np.float64),
        np.array([2.0**1023, 2.0**1023], dtype=np.float64),
        bucket_volume=None,
        bucket_vol_mult=2.0,
        vol_window=3,
        min_vol_obs=2,
    )
    assert list(r_huge["completed_buckets_cum"].tolist()) == [0, 1]
    assert np.isfinite(r_huge["vpin_bar_proxy"]).all()
    assert np.isfinite(r_huge["vpin_volume_clock"][1])

    # Exact Codex Pass 6B-1 witness P1-1: shrinking adaptive threshold MUST conserve ALL
    # accumulated volume (divmod(10, 2) == (5, 0)), NEVER discard excess volume!
    r_shrink = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0, 102.0], dtype=np.float64),
        np.array([8.0, 1.0, 1.0], dtype=np.float64),
        bucket_volume=None,
        vol_bucket_window=1,
        bucket_vol_mult=2.0,
        vol_window=3,
        min_vol_obs=2,
    )
    assert list(r_shrink["completed_buckets_cum"].tolist()) == [0, 0, 5]

    # Shrinking adaptive threshold overflow witness: [2**100, 1, 1] -> > INT64_MAX OverflowError!
    with pytest.raises(OverflowError, match="INT64_MAX"):
        bvc_volume_clock_toxicity_fp64(
            np.array([100.0, 101.0, 102.0], dtype=np.float64),
            np.array([2.0**100, 1.0, 1.0], dtype=np.float64),
            bucket_volume=None,
            vol_bucket_window=1,
            bucket_vol_mult=2.0,
            vol_window=3,
            min_vol_obs=2,
        )

    # Exact Codex Pass 6B-1 witness P1-2: trailing adaptive mean includes zero-volume bars!
    # vols=[8, 0, 1], window=2, mult=2 -> bar 2 threshold = mean([8, 0]) * 2 = 8 -> [0, 0, 1]!
    r_zmean = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0, 102.0], dtype=np.float64),
        np.array([8.0, 0.0, 1.0], dtype=np.float64),
        bucket_volume=None,
        vol_bucket_window=2,
        bucket_vol_mult=2.0,
        vol_window=3,
        min_vol_obs=2,
    )
    assert list(r_zmean["completed_buckets_cum"].tolist()) == [0, 0, 1]

    # Exact Codex Pass 6B-1 witness P1-3: extreme finite positive prices [2**600, 2**-600]
    # MUST compute exact log(p_t) - log(p_{t-1}) = -1200*ln(2) without ratio underflow crash!
    r_ext_px = bvc_volume_clock_toxicity_fp64(
        np.array([2.0**600, 2.0**-600, 2.0**600], dtype=np.float64),
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        bucket_volume=1.0,
        vol_window=3,
        min_vol_obs=2,
    )
    expected_lr = -1200.0 * math.log(2.0)
    assert abs(float(r_ext_px["delta_p"][1]) - expected_lr) <= 1e-12
    assert abs(float(r_ext_px["delta_p"][2]) - (-expected_lr)) <= 1e-12


def test_p2_1_bns_original_timeline_no_nan_compression() -> None:
    """BNS bipower variation must NEVER compress NaNs to create synthetic adjacent pairs."""
    # Exact Codex counterexample: [1.0, NaN, 2.0] with min_obs=2 has 0 true adjacent pairs!
    r_gap = np.array([1.0, np.nan, 2.0], dtype=np.float64)
    out_gap = bns_signed_jump_variation_fp64(r_gap, window=5, min_obs=2)
    assert abs(float(out_gap["rv"][2]) - 5.0) <= 1e-14
    assert math.isnan(float(out_gap["bv"][2]))
    assert math.isnan(float(out_gap["jump_var"][2]))

    # Mixed timeline: [0.01, -0.02, NaN, 0.03, 0.04] -> ONLY pairs (0.01,-0.02) & (0.03,0.04)!
    r_mix = np.array([0.01, -0.02, np.nan, 0.03, 0.04], dtype=np.float64)
    out_mix = bns_signed_jump_variation_fp64(r_mix, window=5, min_obs=2)
    expected_bv = (0.5 * math.pi) * (4.0 / 2.0) * (0.01 * 0.02 + 0.03 * 0.04)
    assert abs(float(out_mix["bv"][-1]) - expected_bv) <= 1e-15


def test_p2_2_hawkes_multi_decade_1ns_integer_anchor_precision() -> None:
    """Late events separated by 10ns after a 31-year span must NOT collapse in FP64."""
    t_1992 = _utc_ns(1992, 1, 2, 14, 30)
    t_2023 = _utc_ns(2023, 12, 30, 12, 0)  # > 1e18 ns after t_1992 (>> 2^53!)
    times_ns = np.array([t_1992, t_2023, t_2023 + 10], dtype=np.int64)
    marks = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    taus = (1e-8,)  # 10 ns decay constant

    fast = hawkes_causal_intensity_fp64(times_ns, marks, taus_sec=taus, times_are_ns=True)
    ref = hawkes_naive_reference_fp64(times_ns, marks, taus_sec=taus, times_are_ns=True)

    # Event 2 (10ns after event 1) MUST see exact 2.0 * exp(-1.0), NEVER collapsed 2.0!
    expected_r2 = 2.0 * math.exp(-1.0)
    assert abs(float(fast["kernel_state_pre"][2, 0]) - expected_r2) <= 1e-14
    diff_ref = abs(float(fast["kernel_state_pre"][2, 0]) - float(ref["kernel_state_pre"][2, 0]))
    assert diff_ref <= 1e-14


def test_p2_3_cross_asset_loo_rejects_out_of_range_target_indices() -> None:
    """Out-of-range same-universe LOO targets MUST fail closed instead of falling back."""
    avail = np.array([_utc_ns(2023, 5, 1, 21, 0)], dtype=np.int64)
    vals = np.array([[0.01, 0.02, 0.03]], dtype=np.float64)  # N_src = 3

    for bad_idx in (-1, -5, 3, 999):
        with pytest.raises(ValueError, match="same_universe_loo"):
            cross_asset_causal_lead_lag_fp64(
                vals,
                avail,
                avail,
                target_asset_indices=np.array([bad_idx], dtype=np.int64),
                same_universe_loo=True,
            )

    # Explicit external mode accepts EXTERNAL_TARGET_IDX (-1) and rejects other out-of-range indices
    ok_ext = cross_asset_causal_lead_lag_fp64(
        vals,
        avail,
        avail,
        target_asset_indices=np.array([EXTERNAL_TARGET_IDX], dtype=np.int64),
        same_universe_loo=False,
    )
    assert abs(float(ok_ext["lead_shock"][0, 0]) - 0.02) <= 1e-14
    for bad_ext in (-2, 3, 50):
        with pytest.raises(ValueError, match="out of range"):
            cross_asset_causal_lead_lag_fp64(
                vals,
                avail,
                avail,
                target_asset_indices=np.array([bad_ext], dtype=np.int64),
                same_universe_loo=False,
            )

    # Router fails closed on out-of-range target_asset_idx
    router = MultiScaleContextRouter()
    with pytest.raises(ValueError):
        router.route(
            MultiScaleContextStreams(
                cross_asset_avail_ts_ns=avail,
                cross_asset_returns=vals,
                target_asset_idx=99,
            ),
            decision_ts_ns=int(avail[0]),
            market_id=MarketId.US_EQ,
        )


# ---------------------------------------------------------------------------
# 10. Bug-to-Property & Implicit-Invariant Formal Proof Suite (Hypothesis)
# ---------------------------------------------------------------------------
# Permanent mandate (#1694): EVERY fixed bug class (P0-15, P0-16, P1-17,
# 2B-P0-3, P1-18, P2-1, P2-2, P2-3) and EVERY implicit invariant (clock wrap
# non-aliasing, overflow-free monotonicity, Welford +2^53 shift / 2^-1074..1e300
# scale invariance, BNS scale invariance, LOO peer-permutation invariance,
# pre-1992 honesty, pure stateless idempotence) is generalized into a fast,
# deterministic (`derandomize=True`) Hypothesis property test!


class _PropSpoofIntEnum(IntEnum):
    ZERO = 0
    ONE = 1


class _PropSpoofStrEnum(StrEnum):
    MODE_B = "MODE_B_LIVE_T0"


@settings(derandomize=True, max_examples=35, deadline=None, database=None)
@given(
    year=st.integers(min_value=1926, max_value=2023),
    day_of_year=st.integers(min_value=0, max_value=364),
    hour=st.integers(min_value=0, max_value=23),
    year_offset=st.sampled_from([-50, -1, 1, 25]),
    bad_u64=st.integers(min_value=INT64_MAX + 1, max_value=(1 << 64) - 1),
    foreign_enum=st.sampled_from(
        [
            MarketId.US_EQ,
            MarketId.CN_A,
            MarketId.CRYPTO_24X7,
            EraTag.FRESH,
            _PropSpoofIntEnum.ZERO,
            _PropSpoofIntEnum.ONE,
            _PropSpoofStrEnum.MODE_B,
        ]
    ),
)
def test_prop_p0_15_data_mode_coercion_era_year_and_clock_wrap_seal(
    year: int,
    day_of_year: int,
    hour: int,
    year_offset: int,
    bad_u64: int,
    foreign_enum: IntEnum | StrEnum,
) -> None:
    """Bug-to-Property (P0-15 + uint64/INT64_MIN/bool clock closure across 1926..2023)."""
    t_ns = _utc_ns(year, 1, 1, hour, 0) + day_of_year * NS_PER_DAY
    if t_ns >= SEAL_CUTOFF_TS_NS:
        t_ns = SEAL_CUTOFF_TS_NS - NS_PER_HOUR

    # 1. Foreign enums & bools NEVER coerce into DataMode
    with pytest.raises(TypeError):
        coerce_data_mode(foreign_enum)
    with pytest.raises(TypeError):
        coerce_data_mode(True)
    with pytest.raises(TypeError):
        coerce_data_mode(False)

    # 2. uint64, timedelta64, datetime64, INT64_MIN, bool, float NEVER wrap into valid clocks
    with pytest.raises(TypeError, match="signed integer"):
        _assert_mode_a_ts_array(
            np.array([bad_u64], dtype=np.uint64), DataMode.MODE_A_PRE2024, "u64"
        )
    with pytest.raises(TypeError, match="signed integer"):
        _assert_mode_a_ts_array(
            np.array([1_704_067_200], dtype="timedelta64[s]"), DataMode.MODE_A_PRE2024, "td64"
        )
    with pytest.raises(TypeError, match="signed integer"):
        _assert_mode_a_ts_array(
            np.array(["2024-01-01"], dtype="datetime64[s]"), DataMode.MODE_A_PRE2024, "dt64"
        )
    with pytest.raises(ValueError, match="EARLIEST_VALID_TS_NS"):
        _assert_mode_a_ts_array(
            np.array([INT64_MIN], dtype=np.int64), DataMode.MODE_A_PRE2024, "i64min"
        )
    with pytest.raises(ValueError, match="EARLIEST_VALID_TS_NS"):
        _assert_mode_a_ts_array(
            np.array([EARLIEST_VALID_TS_NS - 1], dtype=np.int64),
            DataMode.MODE_A_PRE2024,
            "pre_1926",
        )
    with pytest.raises(TypeError):
        _assert_mode_a_ts_array(
            np.array([True], dtype=np.bool_), DataMode.MODE_A_PRE2024, "bool_ts"
        )
    with pytest.raises(TypeError):
        _assert_mode_a_ts_array(
            np.array([float(t_ns)], dtype=np.float64), DataMode.MODE_A_PRE2024, "f64_ts"
        )

    # 3. Valid 1926..2023 (incl. pre-1970 negative ns) passes Mode A; wrong era_year fails closed
    arr_ok = _assert_mode_a_ts_array(
        np.array([t_ns], dtype=np.int64), DataMode.MODE_A_PRE2024, "valid_ts"
    )
    assert int(arr_ok[0]) == t_ns

    router = MultiScaleContextRouter()
    sec, rem_ns = divmod(t_ns, NS_PER_SEC)
    derived_yr = (
        dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
        + dt.timedelta(seconds=sec, microseconds=rem_ns // 1000)
    ).year
    res = router.route(
        MultiScaleContextStreams(),
        decision_ts_ns=t_ns,
        market_id=MarketId.US_EQ,
        era_year=derived_yr,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert res.era_year == derived_yr
    with pytest.raises(ValueError, match="contradicts"):
        router.route(
            MultiScaleContextStreams(),
            decision_ts_ns=t_ns,
            market_id=MarketId.US_EQ,
            era_year=derived_yr + year_offset,
            data_mode=DataMode.MODE_A_PRE2024,
        )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    year=st.integers(min_value=1926, max_value=2023),
    day_off=st.integers(min_value=0, max_value=300),
    hour=st.integers(min_value=0, max_value=23),
    et_idx=st.integers(min_value=0, max_value=len(DEFAULT_EVENT_TYPES) - 1),
    fut_delay_h=st.integers(min_value=1, max_value=72),
    fut_surprise=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_16_event_calendar_future_record_invariance(
    year: int,
    day_off: int,
    hour: int,
    et_idx: int,
    fut_delay_h: int,
    fut_surprise: float,
) -> None:
    """Bug-to-Property (P0-16): Appending ANY future-known event gives 0.000e+00 drift."""
    t_dec = _utc_ns(year, 1, 1, hour, 0) + day_off * NS_PER_DAY
    fut_known = t_dec + fut_delay_h * NS_PER_HOUR
    fut_sched = fut_known + 4 * NS_PER_HOUR
    if fut_sched >= SEAL_CUTOFF_TS_NS:
        t_dec = SEAL_CUTOFF_TS_NS - 200 * NS_PER_HOUR
        fut_known = t_dec + fut_delay_h * NS_PER_HOUR
        fut_sched = fut_known + 4 * NS_PER_HOUR

    dec_arr = np.array([t_dec], dtype=np.int64)
    ev_future = ScheduledEventV15(
        event_type=DEFAULT_EVENT_TYPES[et_idx],
        scheduled_ts_ns=fut_sched,
        schedule_known_ts_ns=fut_known,
        event_avail_ts_ns=fut_sched,
        surprise_value=fut_surprise,
    )
    base = known_event_calendar_encoder_fp64(dec_arr, events=[])
    mut = known_event_calendar_encoder_fp64(dec_arr, events=[ev_future])

    assert np.array_equal(base["presence_mask"], mut["presence_mask"])
    for key in (
        "hours_to_next",
        "proximity_decay",
        "in_pre_window",
        "post_event_impulse",
        "post_event_activity",
    ):
        a = base[key]
        b = mut[key]
        fin = np.isfinite(a)
        assert np.array_equal(fin, np.isfinite(b))
        if fin.any():
            assert float(np.max(np.abs(a[fin] - b[fin]))) == 0.0


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    year=st.integers(min_value=1993, max_value=2023),
    day_off=st.integers(min_value=20, max_value=300),
    intra_min=st.integers(min_value=0, max_value=360),
    close_mult=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    clock_mode=st.sampled_from(["legacy_only", "open_only", "open_plus_legacy", "explicit_sep"]),
)
def test_prop_p1_17_2b_p0_3_daily_clock_blinding_all_12_horizons(
    year: int,
    day_off: int,
    intra_min: int,
    close_mult: float,
    clock_mode: str,
) -> None:
    """Bug-to-Property (P1-17 + 2B-P0-3): Unconfirmed same-day close = 0.000e+00 on ALL 12H."""
    n_days = 10
    t_open = _utc_ns(year, 1, 1, 13, 30) + day_off * NS_PER_DAY
    if t_open + NS_PER_DAY >= SEAL_CUTOFF_TS_NS:
        t_open = SEAL_CUTOFF_TS_NS - 5 * NS_PER_DAY
    open_ts = np.array(
        [t_open - (n_days - 1 - i) * NS_PER_DAY for i in range(n_days)], dtype=np.int64
    )
    close_ts = open_ts + int(6.5 * NS_PER_HOUR)
    t_dec = t_open + intra_min * 60 * NS_PER_SEC  # strictly <= 19:30 UTC < 20:00 UTC close

    d_open = np.linspace(95.0, 105.0, n_days, dtype=np.float64)
    d_close_a = np.linspace(96.0, 106.0, n_days, dtype=np.float64)
    d_close_b = d_close_a.copy()
    d_close_b[-1] = d_close_a[-1] * close_mult

    if clock_mode == "legacy_only":
        kw = {"daily_avail_ts_ns": open_ts}
    elif clock_mode == "open_only":
        kw = {"daily_open_avail_ts_ns": open_ts}
    elif clock_mode == "open_plus_legacy":
        kw = {"daily_open_avail_ts_ns": open_ts, "daily_avail_ts_ns": close_ts}
    else:
        kw = {"daily_open_avail_ts_ns": open_ts, "daily_close_avail_ts_ns": close_ts}

    router = MultiScaleContextRouter(lps_window=6, lps_min_obs=3)
    ra = router.route(
        MultiScaleContextStreams(daily_open=d_open, daily_close=d_close_a, **kw),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    rb = router.route(
        MultiScaleContextStreams(daily_open=d_open, daily_close=d_close_b, **kw),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    assert float(np.max(np.abs(ra.tensor - rb.tensor))) == 0.0
    assert np.array_equal(ra.presence_mask, rb.presence_mask)


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    bkt_exp=st.integers(min_value=-100, max_value=40),
    raw_fracs=st.lists(
        st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    split_k=st.integers(min_value=2, max_value=5),
    future_vol_mult=st.integers(min_value=1, max_value=100_000),
)
def test_prop_p1_18_bvc_volume_clock_exact_conservation_and_zero_promotion(
    bkt_exp: int,
    raw_fracs: list[float],
    split_k: int,
    future_vol_mult: int,
) -> None:
    """Bug-to-Property (P1-18): Exact Fraction conservation over ANY binary64 sequence in R."""
    v_bkt = math.ldexp(1.0, bkt_exp)
    vb_frac = Fraction(v_bkt)

    # 1. Zero upward promotion at exact 1-ULP below bucket threshold (single-bar AND multi-bar!)
    sub_v = math.nextafter(v_bkt, 0.0)
    r_sub = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0], dtype=np.float64),
        np.array([sub_v, v_bkt - sub_v], dtype=np.float64),
        bucket_volume=v_bkt,
        vol_window=3,
        min_vol_obs=2,
    )
    assert list(r_sub["completed_buckets_cum"].tolist()) == [0, 1]

    # Multi-bar sub-bucket sum strictly < v_bkt (generalizes Pass 4B [0.5 - 2^-54, 0.5] across
    # all scales 2^-100..2^40 and split counts k=2..5): MUST yield 0 completions on every bar!
    half_sub = math.nextafter(v_bkt / float(split_k), 0.0)
    rest_v = v_bkt / float(split_k)
    v_multi = np.array([half_sub] + [rest_v] * (split_k - 1), dtype=np.float64)
    if sum(Fraction(float(x)) for x in v_multi) < vb_frac:
        r_multi = bvc_volume_clock_toxicity_fp64(
            np.linspace(100.0, 100.0 + float(split_k), split_k, dtype=np.float64),
            v_multi,
            bucket_volume=v_bkt,
            vol_window=3,
            min_vol_obs=2,
        )
        assert list(r_multi["completed_buckets_cum"].tolist()) == [0] * split_k

    # 2. Universal exact conservation vs rational Fraction oracle on ARBITRARY finite floats!
    n = len(raw_fracs)
    vols = np.array([math.ldexp(f, bkt_exp) for f in raw_fracs], dtype=np.float64)
    closes = np.linspace(100.0, 100.0 + float(n), n, dtype=np.float64)
    out = bvc_volume_clock_toxicity_fp64(
        closes, vols, bucket_volume=v_bkt, vol_window=3, min_vol_obs=2
    )
    running = Fraction(0)
    for t in range(n):
        running += Fraction(float(vols[t]))
        assert int(out["completed_buckets_cum"][t]) == int(running // vb_frac)

    # 3. Tape-length / future-prefix invariance: appending huge future bar = 0.000e+00 drift
    vols_ext = np.append(vols, float(future_vol_mult) * v_bkt)
    closes_ext = np.append(closes, 999.0)
    out_ext = bvc_volume_clock_toxicity_fp64(
        closes_ext, vols_ext, bucket_volume=v_bkt, vol_window=3, min_vol_obs=2
    )
    assert np.array_equal(out["completed_buckets_cum"], out_ext["completed_buckets_cum"][:n])
    a_vp = out["vpin_volume_clock"]
    b_vp = out_ext["vpin_volume_clock"][:n]
    fin = np.isfinite(a_vp)
    assert np.array_equal(fin, np.isfinite(b_vp))
    if fin.any():
        assert float(np.max(np.abs(a_vp[fin] - b_vp[fin]))) == 0.0

    # 4. Exact INT64_MAX overflow fail-closed (never silent saturation) & adaptive 2^1023 safety
    ovf_vol = math.ldexp(1.0, bkt_exp + 64)
    with pytest.raises(OverflowError, match="INT64_MAX"):
        bvc_volume_clock_toxicity_fp64(
            np.array([100.0], dtype=np.float64),
            np.array([ovf_vol], dtype=np.float64),
            bucket_volume=v_bkt,
            vol_window=3,
            min_vol_obs=2,
        )
    r_adapt = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0], dtype=np.float64),
        np.array([2.0**1023, 2.0**1023], dtype=np.float64),
        bucket_volume=None,
        bucket_vol_mult=float(split_k),
        vol_window=3,
        min_vol_obs=2,
    )
    assert list(r_adapt["completed_buckets_cum"].tolist()) == [0, 1 if split_k == 2 else 0]


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    vals=st.lists(
        st.one_of(
            st.none(),
            st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=5,
        max_size=12,
    ),
    scale_exp=st.integers(min_value=-400, max_value=400),
)
def test_prop_p2_1_bns_no_nan_compression_and_extreme_scale_invariance(
    vals: list[float | None],
    scale_exp: int,
) -> None:
    """Bug-to-Property (P2-1): Zero NaN compression, RV=RS++RS-, exact jump_share scale inv."""
    arr = np.array([np.nan if x is None else float(x) for x in vals], dtype=np.float64)
    scaled = np.ldexp(arr, scale_exp)

    base = bns_signed_jump_variation_fp64(arr, window=6, min_obs=2)
    sc = bns_signed_jump_variation_fp64(scaled, window=6, min_obs=2)

    t_len = arr.shape[0]
    for t in range(t_len):
        lo = max(0, t - 6 + 1)
        seg = arr[lo : t + 1]
        fm = np.isfinite(seg)
        n_fin = int(fm.sum())
        n_adj = int((fm[1:] & fm[:-1]).sum())
        if n_fin < 2 or n_adj < 1:
            assert math.isnan(float(base["bv"][t]))
            assert math.isnan(float(sc["bv"][t]))
        else:
            js_b = float(base["jump_share"][t])
            js_s = float(sc["jump_share"][t])
            assert 0.0 <= js_b <= 1.0
            assert 0.0 <= js_s <= 1.0
            # Exact power-of-2 rescaling makes jump_share bit-identical across 2^-400..2^400!
            assert abs(js_b - js_s) <= 1e-14
        if n_fin >= 2 and math.isfinite(float(base["rv"][t])):
            rv_t = float(base["rv"][t])
            sum_rs = float(base["rs_pos"][t]) + float(base["rs_neg"][t])
            assert abs(rv_t - sum_rs) <= 1e-13 * max(1.0, rv_t)


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    start_year=st.integers(min_value=1926, max_value=2010),
    gaps_ns=st.lists(
        st.one_of(
            st.integers(min_value=0, max_value=1000),
            st.integers(min_value=NS_PER_SEC, max_value=30 * NS_PER_DAY),
        ),
        min_size=2,
        max_size=8,
    ),
    marks=st.lists(
        st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=9,
    ),
    tau_exp=st.integers(min_value=-8, max_value=5),
    scale_c=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p2_2_hawkes_recursion_parity_linearity_and_1ns_precision(
    start_year: int,
    gaps_ns: list[int],
    marks: list[float],
    tau_exp: int,
    scale_c: float,
) -> None:
    """Bug-to-Property (P2-2): O(T) vs O(T^2) parity, linearity, 1ns precision, pre-1970 safe."""
    n = min(len(gaps_ns) + 1, len(marks))
    t0 = _utc_ns(start_year, 6, 15, 12, 0)
    ts_list = [t0]
    for g in gaps_ns[: n - 1]:
        ts_list.append(ts_list[-1] + int(g))
    ts = np.array(ts_list, dtype=np.int64)
    m_arr = np.array(marks[:n], dtype=np.float64)
    taus = (10.0**tau_exp,)

    fast = hawkes_causal_intensity_fp64(ts, m_arr, taus_sec=taus, times_are_ns=True)
    ref = hawkes_naive_reference_fp64(ts, m_arr, taus_sec=taus, times_are_ns=True)

    # 1. Exact O(T) vs O(T^2) parity across 1926..2023 + 1ns bursts
    diff = np.abs(fast["kernel_state_pre"] - ref["kernel_state_pre"])
    scale = np.maximum(1.0, np.abs(ref["kernel_state_pre"]))
    assert float(np.max(diff / scale)) <= 1e-12

    # 2. Exact post-jump identity R^+ == R^- + m
    post_err = float(
        np.max(np.abs(fast["kernel_state_post"][:, 0] - (fast["kernel_state_pre"][:, 0] + m_arr)))
    )
    assert post_err <= 1e-13 * max(1.0, float(np.max(fast["kernel_state_post"])))

    # 3. Positive homogeneity in marks: H(c * m) == c * H(m)
    fast_c = hawkes_causal_intensity_fp64(ts, scale_c * m_arr, taus_sec=taus, times_are_ns=True)
    h_diff = np.abs(fast_c["kernel_state_pre"] - scale_c * fast["kernel_state_pre"])
    h_scale = np.maximum(1.0, np.abs(fast_c["kernel_state_pre"]))
    assert float(np.max(h_diff / h_scale)) <= 1e-12

    # 4. Prefix causality: mutating final mark leaves [0..n-2] bit-identical (0.000e+00)
    m_mut = m_arr.copy()
    m_mut[-1] = m_mut[-1] + 1000.0
    fast_mut = hawkes_causal_intensity_fp64(ts, m_mut, taus_sec=taus, times_are_ns=True)
    pre_d = float(np.max(np.abs(fast["kernel_state_pre"][:-1] - fast_mut["kernel_state_pre"][:-1])))
    post_d = float(
        np.max(np.abs(fast["kernel_state_post"][:-1] - fast_mut["kernel_state_post"][:-1]))
    )
    assert pre_d == 0.0
    assert post_d == 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    n_src=st.integers(min_value=2, max_value=5),
    target_pos=st.integers(min_value=0, max_value=4),
    seed=st.integers(min_value=0, max_value=10_000),
    whale_shock=st.floats(min_value=-1e9, max_value=1e9, allow_nan=False, allow_infinity=False),
)
def test_prop_p2_3_cross_asset_loo_zero_self_bleed_and_peer_permutation(
    n_src: int,
    target_pos: int,
    seed: int,
    whale_shock: float,
) -> None:
    """Bug-to-Property (P2-3): 0.000e+00 self-bleed, peer permutation inv, out-of-range reject."""
    tgt = target_pos % n_src
    rng = np.random.default_rng(seed)
    t_src = 4
    base_ts = _utc_ns(2022, 3, 1, 20, 0)
    avail = np.array([base_ts + i * NS_PER_DAY for i in range(t_src)], dtype=np.int64)
    vals = rng.normal(0.0, 0.05, size=(t_src, n_src))
    weights = rng.uniform(0.5, 5.0, size=(t_src, n_src))

    # 1. Exact 0.000e+00 self-bleed even under whale return & weight shock on target i
    vals_shock = vals.copy()
    weights_shock = weights.copy()
    vals_shock[:, tgt] += whale_shock
    weights_shock[:, tgt] = 1e8

    res_a = cross_asset_causal_lead_lag_fp64(
        vals,
        avail,
        avail,
        source_weights=weights,
        target_asset_indices=np.array([tgt], dtype=np.int64),
        same_universe_loo=True,
    )
    res_b = cross_asset_causal_lead_lag_fp64(
        vals_shock,
        avail,
        avail,
        source_weights=weights_shock,
        target_asset_indices=np.array([tgt], dtype=np.int64),
        same_universe_loo=True,
    )
    assert float(np.max(np.abs(res_a["lead_shock"] - res_b["lead_shock"]))) == 0.0
    assert float(np.max(np.abs(res_a["peer_abs_shock"] - res_b["peer_abs_shock"]))) == 0.0

    # 2. Peer-column permutation invariance
    perm = rng.permutation(n_src)
    new_tgt = int(np.where(perm == tgt)[0][0])
    res_p = cross_asset_causal_lead_lag_fp64(
        vals[:, perm],
        avail,
        avail,
        source_weights=weights[:, perm],
        target_asset_indices=np.array([new_tgt], dtype=np.int64),
        same_universe_loo=True,
    )
    assert float(np.max(np.abs(res_a["lead_shock"] - res_p["lead_shock"]))) <= 1e-12

    # 3. Out-of-range targets fail closed
    for bad in (-1, n_src, n_src + 5):
        with pytest.raises(ValueError, match="same_universe_loo"):
            cross_asset_causal_lead_lag_fp64(
                vals,
                avail,
                avail,
                target_asset_indices=np.array([bad], dtype=np.int64),
                same_universe_loo=True,
            )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    xs=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=10,
    ),
    ys=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=10,
    ),
    scale_exp=st.integers(min_value=-300, max_value=300),
)
def test_prop_implicit_welford_shift_scale_invariance_and_lps_additivity(
    xs: list[float],
    ys: list[float],
    scale_exp: int,
) -> None:
    """Implicit Invariants: Welford +2^53 shift & 2^-300..2^300 affine inv; LPS r_CO+r_OC==r_CC."""
    n = min(len(xs), len(ys))
    x = np.array(xs[:n], dtype=np.float64)
    y = np.array(ys[:n], dtype=np.float64)

    # 1. Exact shift invariance at +2^53 (integer-spaced subset preserves all LSBs after +2^53)
    x_int = np.round(x) * 2.0
    _, _, var_base = _welford_mean_var_1d(x_int, ddof=1)
    _, _, var_shift = _welford_mean_var_1d(x_int + float(1 << 53), ddof=1)
    assert abs(var_base - var_shift) <= 1e-12 * max(1.0, var_base)

    # 2. Exact affine correlation invariance across 2^-300 .. 2^300
    c_base = _welford_corr_1d(x, y, min_obs=4)
    c_scaled = _welford_corr_1d(np.ldexp(x, scale_exp), np.ldexp(y, -scale_exp), min_obs=4)
    if math.isfinite(c_base):
        assert abs(c_base - c_scaled) <= 1e-12

    # 3. LPS exact log-additivity r_CO + r_OC == r_CC & open-clock 0.000e+00 close invariance
    o_p = 100.0 * np.exp(0.02 * x)
    c_p = 100.0 * np.exp(0.02 * y)
    lps = overnight_intraday_tug_of_war_fp64(o_p, c_p, window=4, min_obs=2)
    assert float(np.max(lps["log_additivity_err"])) <= 1e-13

    c_p_mut = c_p.copy()
    c_p_mut[-1] *= 7.5
    lps_mut = overnight_intraday_tug_of_war_fp64(o_p, c_p_mut, window=4, min_obs=2)
    for k_open in ("r_co", "tug_of_war_rolling_open", "opening_gap_ratio", "gap_fill_rate_open"):
        a = float(lps[k_open][-1])
        b = float(lps_mut[k_open][-1])
        if math.isfinite(a) or math.isfinite(b):
            assert a == b


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    year=st.integers(min_value=1926, max_value=1991),
    day_off=st.integers(min_value=6, max_value=360),
    mkt=st.sampled_from([MarketId.US_EQ, MarketId.CN_A, MarketId.CRYPTO_24X7]),
)
def test_prop_implicit_router_pre1992_era_absent_and_stateless_idempotence(
    year: int,
    day_off: int,
    mkt: MarketId,
) -> None:
    """Implicit Invariants: Pre-1992 intraday/O2O ALWAYS ERA_ABSENT=-1 & 0.0; route() pure."""
    t_dec = _utc_ns(year, 1, 1, 20, 0) + day_off * NS_PER_DAY
    ts = np.array([t_dec - (5 - i) * NS_PER_DAY for i in range(6)], dtype=np.int64)
    vals = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], dtype=np.float64)
    vols = np.full(6, 5000.0, dtype=np.float64)
    streams = MultiScaleContextStreams(
        intraday_avail_ts_ns=ts,
        intraday_close=vals,
        intraday_volume=vols,
        daily_avail_ts_ns=ts,
        daily_open=vals,
        daily_close=vals * 1.01,
        macro_avail_ts_ns=ts,
        shiller_cape_pit4m=np.full(6, 18.0),
    )

    router = MultiScaleContextRouter()
    r1 = router.route(streams, decision_ts_ns=t_dec, market_id=mkt)
    r2 = router.route(streams, decision_ts_ns=t_dec, market_id=mkt)

    # 1. Pure stateless idempotence (exact bit-for-bit equality)
    assert np.array_equal(r1.tensor, r2.tensor)
    assert np.array_equal(r1.presence_mask, r2.presence_mask)
    assert np.isfinite(r1.tensor).all()

    # 2. Structural pre-1992 honesty: ALL intraday + O2O horizons MUST be ERA_ABSENT (-1) & 0.0
    for hc in ULTRA_SHORT_HORIZONS + ("H_1H", "H_4H", "H_O2O"):
        hi = ALL_12_HORIZONS.index(hc)
        assert r1.horizon_active_mask[hi] == ERA_ABSENT
        assert np.all(r1.presence_mask[hi] == ERA_ABSENT)
        assert float(np.max(np.abs(r1.tensor[hi]))) == 0.0
    # CN pre-1990 & Crypto pre-2017 MUST have ALL 12 horizons ERA_ABSENT (-1)
    if (mkt == MarketId.CN_A and year < 1990) or (mkt == MarketId.CRYPTO_24X7 and year < 2017):
        assert np.all(r1.horizon_active_mask == ERA_ABSENT)
        assert float(np.max(np.abs(r1.tensor))) == 0.0


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    vols_raw=st.lists(
        st.one_of(
            st.just(0.0),
            st.floats(min_value=0.125, max_value=64.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=3,
        max_size=10,
    ),
    vb_win=st.integers(min_value=1, max_value=4),
    mult=st.sampled_from([1.0, 1.5, 2.0, 3.0]),
    e1=st.integers(min_value=-900, max_value=900),
    e2=st.integers(min_value=-900, max_value=900),
)
def test_prop_p6b_adaptive_bvc_conservation_zero_vol_and_extreme_log_returns(
    vols_raw: list[float],
    vb_win: int,
    mult: float,
    e1: int,
    e2: int,
) -> None:
    """Bug-to-Property (Pass 6B-1 P1-1/2/3): Adaptive divmod conservation & extreme log-ratios."""
    n = len(vols_raw)
    vols = np.array(vols_raw, dtype=np.float64)
    closes = np.linspace(100.0, 100.0 + float(n), n, dtype=np.float64)
    out = bvc_volume_clock_toxicity_fp64(
        closes,
        vols,
        bucket_volume=None,
        vol_bucket_window=vb_win,
        bucket_vol_mult=mult,
        vol_window=3,
        min_vol_obs=2,
    )

    # Exact rational oracle: trailing mean over ALL lagged bars (incl. 0-vol) + exact divmod
    mult_q = Fraction(mult)
    rem_q = Fraction(0)
    cum_expected = 0
    for t in range(n):
        vt_q = Fraction(float(vols[t]))
        if t >= 1:
            lo = max(0, t - vb_win)
            h_seg = vols[lo:t]
            h_sum = sum((Fraction(float(x)) for x in h_seg), Fraction(0))
            v_bkt_q = (h_sum / int(h_seg.size)) * mult_q if h_sum > 0 else vt_q * mult_q
        else:
            v_bkt_q = vt_q * mult_q
        if v_bkt_q > 0 and (vt_q > 0 or rem_q >= v_bkt_q):
            dn, rem_q = divmod(rem_q + vt_q, v_bkt_q)
            cum_expected += int(dn)
        assert int(out["completed_buckets_cum"][t]) == cum_expected

    # Extreme finite positive price ratios (2**e1 -> 2**e2 across 1800 binary orders of magnitude)
    p1 = math.ldexp(1.0, e1)
    p2 = math.ldexp(1.0, e2)
    r_px = bvc_volume_clock_toxicity_fp64(
        np.array([p1, p2], dtype=np.float64),
        np.array([1.0, 1.0], dtype=np.float64),
        bucket_volume=1.0,
        vol_window=3,
        min_vol_obs=2,
    )
    expected_lr = float(e2 - e1) * math.log(2.0)
    assert math.isfinite(float(r_px["delta_p"][1]))
    assert abs(float(r_px["delta_p"][1]) - expected_lr) <= 1e-12 * max(1.0, abs(expected_lr))

    # LPS also stays overflow/underflow-free across extreme price ratios
    lps_ext = overnight_intraday_tug_of_war_fp64(
        np.array([p1, p2], dtype=np.float64),
        np.array([p1, p1], dtype=np.float64),
        window=2,
        min_obs=2,
    )
    assert math.isfinite(float(lps_ext["r_co"][1]))
    assert math.isfinite(float(lps_ext["r_oc"][1]))
    assert float(lps_ext["log_additivity_err"][1]) <= 1e-12 * max(1.0, abs(expected_lr))


# ---------------------------------------------------------------------------
# 11. Pass 7B-PHD Full-File Deep Sweep Closure Regressions & Properties
# ---------------------------------------------------------------------------


def test_pass7b_all_3_p0_regressions() -> None:
    """Exact Astra Max Pass 7B-PHD witnesses for ALL 3 P0 blockers."""
    router = MultiScaleContextRouter(lps_window=2, lps_min_obs=2)

    # P0-1: Unfinished cross-midnight 24h Crypto daily bar (Aug 3 16:00Z queried Aug 4 00:01Z)
    open_ts = np.array(
        [
            _utc_ns(2023, 8, 1, 16, 0),
            _utc_ns(2023, 8, 2, 16, 0),
            _utc_ns(2023, 8, 3, 16, 0),
            _utc_ns(2023, 8, 4, 16, 0),
        ],
        dtype=np.int64,
    )
    t_dec = _utc_ns(2023, 8, 4, 0, 1)
    d_open = np.full(4, 100.0, dtype=np.float64)
    d_close_a = np.full(4, 100.0, dtype=np.float64)
    d_close_b = np.array([100.0, 100.0, 110.0, 100.0], dtype=np.float64)
    ra = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts, daily_open=d_open, daily_close=d_close_a
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    rb = router.route(
        MultiScaleContextStreams(
            daily_open_avail_ts_ns=open_ts, daily_open=d_open, daily_close=d_close_b
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    assert float(np.max(np.abs(ra.tensor - rb.tensor))) == 0.0
    assert np.array_equal(ra.presence_mask, rb.presence_mask)

    # P0-2: timedelta64[s](1_704_067_200) MUST NOT bypass Mode A seal!
    with pytest.raises(TypeError, match="signed integer"):
        router.route(
            MultiScaleContextStreams(
                macro_avail_ts_ns=np.array([1_704_067_200], dtype="timedelta64[s]"),
                yield_curve_slope_10y_2y=np.array([1.25], dtype=np.float64),
            ),
            decision_ts_ns=_utc_ns(2023, 6, 1, 16, 0),
            market_id=MarketId.US_EQ,
        )

    # P0-3: Unsorted timestamps [Jan 2, Jan 1] in vol_term_structure_and_carry_fp64 MUST fail!
    with pytest.raises(ValueError, match="monotonic"):
        vol_term_structure_and_carry_fp64(
            funding_rate_8h=np.array([0.01, 0.02], dtype=np.float64),
            timestamps_ns=np.array(
                [_utc_ns(2023, 1, 2, 0, 0), _utc_ns(2023, 1, 1, 0, 0)], dtype=np.int64
            ),
        )


def test_pass7b_all_12_p1_regressions() -> None:
    """Exact Astra Max Pass 7B-PHD witnesses for ALL 12 P1 findings."""
    # P1-4 (Inherited P1-1): Whole-bar overflow check BEFORE deque loop even at n_vpin=2**62!
    with pytest.raises(OverflowError, match="INT64_MAX"):
        bvc_volume_clock_toxicity_fp64(
            np.array([100.0, 101.0, 102.0], dtype=np.float64),
            np.array([float(1 << 63), 1.0, float(1 << 64)], dtype=np.float64),
            bucket_volume=None,
            vol_bucket_window=1,
            bucket_vol_mult=2.0,
            n_vpin_buckets=1 << 62,
            vol_window=3,
            min_vol_obs=2,
        )
    # Non-overflowing huge n_vpin_buckets=2**62 finishes in O(1) time & memory via RLE deque!
    r_rle = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0], dtype=np.float64),
        np.array([float(1 << 50), 1.0], dtype=np.float64),
        bucket_volume=1.0,
        n_vpin_buckets=1 << 62,
        vol_window=3,
        min_vol_obs=2,
    )
    assert int(r_rle["completed_buckets_cum"][1]) == (1 << 50) + 1

    # P1-5: Subnormal volume 2**-1074 preserves exact OI, bar VPIN, and bucket VPIN!
    r_subn = bvc_volume_clock_toxicity_fp64(
        np.array([1.0, 2.0, 2.0, 4.0], dtype=np.float64),
        np.array([0.0, 0.0, 0.0, 2.0**-1074], dtype=np.float64),
        bucket_volume=2.0**-1074,
        vol_window=2,
        min_vol_obs=2,
    )
    expected_imb = abs(2.0 * float(r_subn["buy_prob"][3]) - 1.0)
    assert abs(float(r_subn["order_imbalance_ratio"][3]) - expected_imb) <= 1e-12
    assert abs(float(r_subn["vpin_bar_proxy"][3]) - expected_imb) <= 1e-12
    assert abs(float(r_subn["vpin_volume_clock"][3]) - expected_imb) <= 1e-12

    # P1-6: Missing BVC volumes or all-NaN closes NEVER produce ERA_FRESH!
    r_nan_v = bvc_volume_clock_toxicity_fp64(
        np.array([1.0, 2.0, 2.0, 4.0], dtype=np.float64),
        np.full(4, np.nan, dtype=np.float64),
        vol_window=2,
        min_vol_obs=2,
    )
    assert np.all(r_nan_v["presence_mask"] == ERA_ABSENT)

    router = MultiScaleContextRouter(bvc_window=2, bvc_min_obs=2)
    t_id = _utc_ns(2023, 6, 1, 15, 0)
    res_nan_c = router.route(
        MultiScaleContextStreams(
            intraday_avail_ts_ns=np.array([t_id - 60 * NS_PER_SEC, t_id], dtype=np.int64),
            intraday_close=np.array([np.nan, np.nan], dtype=np.float64),
            intraday_volume=np.array([1.0, 1.0], dtype=np.float64),
        ),
        decision_ts_ns=t_id,
        market_id=MarketId.US_EQ,
    )
    oi_i = CONTEXT_FEATURE_NAMES.index("bvc_order_imbalance")
    vp_i = CONTEXT_FEATURE_NAMES.index("bvc_vpin_toxicity")
    h1m_vals, h1m_mask = res_nan_c.route_horizon_slice("H_1M")
    assert int(h1m_mask[oi_i]) == ERA_ABSENT
    assert int(h1m_mask[vp_i]) == ERA_ABSENT

    # P1-7: Raw-price BVC extreme positive move (+inf z-score -> buy_prob == 1.0, NOT 0.5!)
    r_raw = bvc_volume_clock_toxicity_fp64(
        np.array([1.0, 1.25, 1.25, 2.0**1023], dtype=np.float64),
        np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64),
        use_log_returns=False,
        vol_window=2,
        min_vol_obs=2,
    )
    assert float(r_raw["buy_prob"][3]) == 1.0
    assert float(r_raw["order_imbalance_ratio"][3]) == 1.0

    # P1-8: LPS flat lagged closes honor documented r_CO / max(sigma, eps)
    lps_flat = overnight_intraday_tug_of_war_fp64(
        np.array([1.0, 1.0, 1.0, 2.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        window=2,
        min_obs=2,
        eps=1e-12,
    )
    assert abs(float(lps_flat["opening_gap_ratio"][3]) - (math.log(2.0) / 1e-12)) <= 1e-3

    # P1-9: VIX term-structure slope uses _safe_log_ratio_fp64 (2**-600 / 2**600 -> -831.7766)
    v_ext = vol_term_structure_and_carry_fp64(
        vix=np.array([2.0**600], dtype=np.float64),
        vix3m=np.array([2.0**-600], dtype=np.float64),
    )
    assert abs(float(v_ext["vix_slope_3m_1m"][0]) - (-1200.0 * math.log(2.0))) <= 1e-12
    assert int(v_ext["presence_masks"]["vix_slope_3m_1m"][0]) == ERA_FRESH

    # P1-10: VRP factored (iv - rv) * (iv + rv) gives exact 0.0 when VIX=100*2**600, rv=2**600
    vrp_eq = vol_term_structure_and_carry_fp64(
        vix=np.array([100.0 * 2.0**600], dtype=np.float64),
        rv_21d_ann=np.array([2.0**600], dtype=np.float64),
    )
    assert float(vrp_eq["vrp"][0]) == 0.0
    assert int(vrp_eq["presence_masks"]["vrp"][0]) == ERA_FRESH
    # Non-representable VRP overflow emits NaN + ERA_ABSENT (never NaN + ERA_FRESH!)
    vrp_ovf = vol_term_structure_and_carry_fp64(
        vix=np.array([100.0 * 2.0**600], dtype=np.float64),
        rv_21d_ann=np.array([0.0], dtype=np.float64),
    )
    assert math.isnan(float(vrp_ovf["vrp"][0]))
    assert int(vrp_ovf["presence_masks"]["vrp"][0]) == ERA_ABSENT

    # P1-11: Bit-exact LOO peer permutation on [2**55, 1, -2**55] regardless of target slot!
    av = np.array([_utc_ns(2023, 5, 1, 20, 0)], dtype=np.int64)
    ll_mid = cross_asset_causal_lead_lag_fp64(
        np.array([[2.0**55, 1.0, 0.0, -(2.0**55)]], dtype=np.float64),
        av,
        av,
        target_asset_indices=np.array([2], dtype=np.int64),
        same_universe_loo=True,
    )
    ll_end = cross_asset_causal_lead_lag_fp64(
        np.array([[2.0**55, 1.0, -(2.0**55), 0.0]], dtype=np.float64),
        av,
        av,
        target_asset_indices=np.array([3], dtype=np.int64),
        same_universe_loo=True,
    )
    assert float(ll_mid["lead_shock"][0, 0]) == float(ll_end["lead_shock"][0, 0])
    assert abs(float(ll_mid["lead_shock"][0, 0]) - (1.0 / 3.0)) <= 1e-15

    # P1-12: Hawkes exact 2**1023 at [0,1,1] AND exact 2**1023 * exp(-710) = 0.40235!
    hk_huge = hawkes_causal_intensity_fp64(
        np.array([0.0, 1.0, 1.0], dtype=np.float64),
        np.array([0.0, 2.0**1023, 0.0], dtype=np.float64),
        taus_sec=(1.0,),
    )
    assert float(hk_huge["kernel_state_pre"][2, 0]) == 2.0**1023

    hk_710 = hawkes_causal_intensity_fp64(
        np.array([0.0, 710.0], dtype=np.float64),
        np.array([2.0**1023, 0.0], dtype=np.float64),
        taus_sec=(1.0,),
    )
    expected_710 = math.exp(1023.0 * math.log(2.0) - 710.0)
    assert abs(float(hk_710["kernel_state_pre"][1, 0]) - expected_710) / expected_710 <= 1e-12

    # P1-13: BNS exact signed semivariance on [512, -512, 2**-18] == 2**-36!
    bns_c = bns_signed_jump_variation_fp64(
        np.array([512.0, -512.0, 2.0**-18], dtype=np.float64), window=5, min_obs=2
    )
    assert abs(float(bns_c["signed_jump_var"][2]) - (2.0**-36)) <= 1e-24

    # P1-14: Mode A seal enforced even when value arrays are omitted!
    with pytest.raises(SealViolationError):
        router.route(
            MultiScaleContextStreams(
                macro_avail_ts_ns=np.array([SEAL_CUTOFF_TS_NS], dtype=np.int64),
            ),
            decision_ts_ns=_utc_ns(2023, 6, 1, 16, 0),
            market_id=MarketId.US_EQ,
        )

    # P1-15: Exact market-aware inception (VIX1D 2022-05-13, CN Hawkes 2006-01-01)
    t_jan22 = _utc_ns(2022, 1, 3, 21, 0)
    res_v1d = router.route(
        MultiScaleContextStreams(
            vol_avail_ts_ns=np.array([t_jan22], dtype=np.int64),
            vix9d=np.array([18.0], dtype=np.float64),
            vix1d=np.array([15.0], dtype=np.float64),
        ),
        decision_ts_ns=t_jan22,
        market_id=MarketId.US_EQ,
    )
    v1d_i = CONTEXT_FEATURE_NAMES.index("vix_slope_9d_1d")
    _, h1d_m_v1d = res_v1d.route_horizon_slice("H_1D")
    assert int(h1d_m_v1d[v1d_i]) == ERA_ABSENT

    t_cn05 = _utc_ns(2005, 6, 15, 7, 0)
    res_cn05 = router.route(
        MultiScaleContextStreams(
            hawkes_event_ts_ns=np.array([t_cn05 - 60 * NS_PER_SEC], dtype=np.int64),
            hawkes_marks=np.array([1.0], dtype=np.float64),
        ),
        decision_ts_ns=t_cn05,
        market_id=MarketId.CN_A,
    )
    hk5_i = CONTEXT_FEATURE_NAMES.index("hawkes_intensity_5m")
    h1d_v_cn, h1d_m_cn = res_cn05.route_horizon_slice("H_1D")
    assert int(h1d_m_cn[hk5_i]) == ERA_ABSENT
    assert float(h1d_v_cn[hk5_i]) == 0.0


def test_pass7b_all_8_p2_regressions() -> None:
    """Exact Astra Max Pass 7B-PHD witnesses for ALL 8 P2 items."""
    # P2-17: Welford mean preserves cancellation residual on [2**54, 1, -2**54] == 1/3!
    _, mu_c, _ = _welford_mean_var_1d(np.array([2.0**54, 1.0, -(2.0**54)], dtype=np.float64))
    assert abs(mu_c - (1.0 / 3.0)) <= 1e-15

    # P2-18: uint64 target_asset_indices rejected instead of wrapping 2**64-1 -> -1!
    av = np.array([_utc_ns(2023, 5, 1, 20, 0)], dtype=np.int64)
    with pytest.raises(TypeError, match="signed integer"):
        cross_asset_causal_lead_lag_fp64(
            np.array([[0.01, 0.02]], dtype=np.float64),
            av,
            av,
            target_asset_indices=np.array([(1 << 64) - 1], dtype=np.uint64),
            same_universe_loo=False,
        )

    # P2-19 & P2-20: Unclipped pre-window membership (48h event != in 24h window when max=24h)
    # AND exact half-life decay (hours == half_life -> proximity == 0.5)!
    t0 = _utc_ns(2023, 6, 1, 12, 0)
    ev48 = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t0 + 48 * NS_PER_HOUR,
        schedule_known_ts_ns=t0 - NS_PER_DAY,
    )
    ev24 = ScheduledEventV15(
        event_type="CPI",
        scheduled_ts_ns=t0 + 24 * NS_PER_HOUR,
        schedule_known_ts_ns=t0 - NS_PER_DAY,
    )
    cal = known_event_calendar_encoder_fp64(
        np.array([t0], dtype=np.int64),
        events=[ev48, ev24],
        countdown_half_life_hours=24.0,
        pre_event_window_hours=24.0,
        max_countdown_hours=24.0,
    )
    fomc_i = DEFAULT_EVENT_TYPES.index("FOMC")
    cpi_i = DEFAULT_EVENT_TYPES.index("CPI")
    assert float(cal["in_pre_window"][0, fomc_i]) == 0.0  # 48h away MUST NOT trigger 24h window!
    assert abs(float(cal["proximity_decay"][0, fomc_i]) - 0.25) <= 1e-14
    assert float(cal["in_pre_window"][0, cpi_i]) == 1.0
    assert abs(float(cal["proximity_decay"][0, cpi_i]) - 0.5) <= 1e-14

    # P2-21: Compounded funding removes silent 0.5 clip (F=0.6 -> exact expm1(1095 * log1p(0.6)))
    fc = vol_term_structure_and_carry_fp64(funding_rate_8h=np.array([0.6], dtype=np.float64))
    exp_06 = math.expm1(BINANCE_FUNDING_PERIODS_PER_YEAR * math.log1p(0.6))
    assert abs(float(fc["funding_ann_compounded"][0]) - exp_06) / exp_06 <= 1e-12

    # P2-22: 7-day cumulative funding uses true elapsed timestamp window (31d apart -> only 0.02!)
    fc_7d = vol_term_structure_and_carry_fp64(
        funding_rate_8h=np.array([0.01, 0.02], dtype=np.float64),
        timestamps_ns=np.array(
            [_utc_ns(2023, 1, 1, 0, 0), _utc_ns(2023, 2, 1, 0, 0)], dtype=np.int64
        ),
    )
    assert abs(float(fc_7d["funding_cum_7d"][1]) - 0.02) <= 1e-15

    # P2-23: Router rejects mismatched custom hawkes_taus_sec fail-closed
    with pytest.raises(ValueError, match="hawkes_taus_sec"):
        MultiScaleContextRouter(hawkes_taus_sec=(1.0,))


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    open_hour=st.integers(min_value=1, max_value=23),
    elapsed_hours=st.integers(min_value=0, max_value=23),
    close_shock=st.floats(min_value=0.5, max_value=3.0, allow_nan=False, allow_infinity=False),
    large_exp=st.integers(min_value=45, max_value=60),
    mark_exp=st.integers(min_value=500, max_value=1023),
    gap_tau=st.floats(min_value=600.0, max_value=720.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass7b_cross_midnight_timedelta_loo_hawkes_and_carry(
    open_hour: int,
    elapsed_hours: int,
    close_shock: float,
    large_exp: int,
    mark_exp: int,
    gap_tau: float,
) -> None:
    """Bug-to-Property (Pass 7B-PHD): Cross-midnight crypto, bit-exact LOO, extreme Hawkes."""
    # 1. Cross-midnight 24h Crypto bar: ANY elapsed < 24h MUST blind close (0.000e+00 drift)
    router = MultiScaleContextRouter(lps_window=2, lps_min_obs=2)
    t_bar2 = _utc_ns(2023, 8, 3, open_hour, 0)
    open_ts = np.array(
        [t_bar2 - 2 * NS_PER_DAY, t_bar2 - NS_PER_DAY, t_bar2, t_bar2 + NS_PER_DAY],
        dtype=np.int64,
    )
    t_dec = t_bar2 + elapsed_hours * NS_PER_HOUR + 60 * NS_PER_SEC
    if t_dec >= t_bar2 + NS_PER_DAY:
        t_dec = t_bar2 + NS_PER_DAY - 60 * NS_PER_SEC
    d_o = np.full(4, 100.0, dtype=np.float64)
    c_a = np.full(4, 100.0, dtype=np.float64)
    c_b = np.array([100.0, 100.0, 100.0 * close_shock, 100.0], dtype=np.float64)
    ra = router.route(
        MultiScaleContextStreams(daily_open_avail_ts_ns=open_ts, daily_open=d_o, daily_close=c_a),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    rb = router.route(
        MultiScaleContextStreams(daily_open_avail_ts_ns=open_ts, daily_open=d_o, daily_close=c_b),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    assert float(np.max(np.abs(ra.tensor - rb.tensor))) == 0.0

    # 2. Bit-exact LOO permutation invariance under catastrophic [2**E, 1, -2**E] cancellation
    big = math.ldexp(1.0, large_exp)
    av = np.array([_utc_ns(2023, 5, 1, 20, 0)], dtype=np.int64)
    ll1 = cross_asset_causal_lead_lag_fp64(
        np.array([[big, 1.0, 0.0, -big]], dtype=np.float64),
        av,
        av,
        target_asset_indices=np.array([2], dtype=np.int64),
        same_universe_loo=True,
    )
    ll2 = cross_asset_causal_lead_lag_fp64(
        np.array([[big, 1.0, -big, 0.0]], dtype=np.float64),
        av,
        av,
        target_asset_indices=np.array([3], dtype=np.int64),
        same_universe_loo=True,
    )
    assert float(ll1["lead_shock"][0, 0]) == float(ll2["lead_shock"][0, 0])
    assert abs(float(ll1["lead_shock"][0, 0]) - (1.0 / 3.0)) <= 1e-15

    # 3. Extreme Hawkes mark 2**E * exp(-gap_tau) matches exact log-space analytical value
    mk = math.ldexp(1.0, mark_exp)
    hk = hawkes_causal_intensity_fp64(
        np.array([0.0, gap_tau], dtype=np.float64),
        np.array([mk, 0.0], dtype=np.float64),
        taus_sec=(1.0,),
    )
    log_expected = float(mark_exp) * math.log(2.0) - gap_tau
    if -700.0 <= log_expected <= 700.0:
        exp_val = math.exp(log_expected)
        assert abs(float(hk["kernel_state_pre"][1, 0]) - exp_val) / exp_val <= 1e-11


# ===========================================================================
# Pass 8B-PHD Exhaustive Regressions (2 P0 + 13 P1 + 15 P2 -> 10.0/10 GO)
# ===========================================================================


def test_pass8b_all_2_p0_regressions() -> None:
    """Close Pass 8B-PHD P0-2 (MaskedArray/mixed-bool clock) and New P0 (Hawkes ref order)."""
    # 1. P0-2: MaskedArray & mixed-sequence bool clocks MUST raise TypeError (never authorize!)
    t_dec = _utc_ns(2023, 6, 15, 16, 0)
    masked_clock = np.ma.array([t_dec - NS_PER_SEC, t_dec], mask=[False, True], dtype=np.int64)
    router = MultiScaleContextRouter()
    streams_masked = MultiScaleContextStreams(
        macro_avail_ts_ns=masked_clock,
        yield_curve_slope_10y_2y=np.array([1.0, 9.0], dtype=np.float64),
    )
    with pytest.raises(TypeError, match="MaskedArray"):
        router.route(streams_masked, decision_ts_ns=t_dec, market_id=MarketId.US_EQ)

    # Mixed Python sequence with bool must NOT silently promote [True, t+1s] -> [1, t+1s]
    with pytest.raises(TypeError):
        _assert_mode_a_ts_array([True, t_dec + NS_PER_SEC], DataMode.MODE_A_PRE2024, "mixed_bool")

    # MaskedArray on float event_times_sec in both Hawkes kernels also rejected
    masked_f = np.ma.array([0.0, 1.0], mask=[False, True], dtype=np.float64)
    with pytest.raises(TypeError, match="MaskedArray"):
        hawkes_causal_intensity_fp64(masked_f, [1.0, 0.0], taus_sec=(1.0,))
    with pytest.raises(TypeError, match="MaskedArray"):
        hawkes_naive_reference_fp64(masked_f, [1.0, 0.0], taus_sec=(1.0,))

    # 2. New P0: hawkes_naive_reference_fp64 MUST reject non-monotonic timestamps ([2, 1])!
    with pytest.raises(ValueError, match="monotonic non-decreasing"):
        hawkes_naive_reference_fp64([2.0, 1.0], [1.0, 0.0], taus_sec=(1.0,))
    with pytest.raises(ValueError, match="monotonic non-decreasing"):
        hawkes_naive_reference_fp64(
            np.array([t_dec, t_dec - NS_PER_SEC], dtype=np.int64),
            [1.0, 0.0],
            taus_sec=(1.0,),
            times_are_ns=True,
        )


def test_pass8b_all_13_p1_regressions() -> None:
    """Close ALL 13 Pass 8B-PHD P1 findings (6 inherited + 7 new) with exact witnesses."""
    idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
    h_1d_idx = ALL_12_HORIZONS.index("H_1D")

    # P1-1: O(1) running rational RLE sum on alternating raw-price increments (no O(T^2) scan!)
    n_alt = 1024
    alt_closes = np.empty(n_alt, dtype=np.float64)
    cur_p = 100.0
    for j in range(n_alt):
        alt_closes[j] = cur_p
        cur_p += 1.0 if (j % 2 == 0) else 2.0
    alt_vols = np.ones(n_alt, dtype=np.float64)
    bvc_alt = bvc_volume_clock_toxicity_fp64(
        alt_closes,
        alt_vols,
        use_log_returns=False,
        bucket_volume=1.0,
        n_vpin_buckets=2048,
        vol_window=10,
        min_vol_obs=2,
    )
    assert int(bvc_alt["completed_buckets_cum"][-1]) == n_alt
    assert math.isfinite(float(bvc_alt["vpin_volume_clock"][-1]))
    assert int(bvc_alt["vpin_vc_presence_mask"][-1]) == ERA_FRESH
    # Exact oracle check against average of per-bar |2p - 1| for unit buckets
    expected_vpin_vc = float(
        sum(Fraction(abs(2.0 * float(bvc_alt["buy_prob"][t]) - 1.0)) for t in range(n_alt)) / n_alt
    )
    assert abs(float(bvc_alt["vpin_volume_clock"][-1]) - expected_vpin_vc) <= 1e-15

    # P1-2: Subnormal bar weight alongside unit bar ([0, 0, 1, 2**-1074] -> bar VPIN == 2**-1074)
    sub_min = math.ldexp(1.0, -1074)
    bvc_sub = bvc_volume_clock_toxicity_fp64(
        np.array([1.0, 2.0, 2.0, 4.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0, sub_min], dtype=np.float64),
        bucket_volume=1.0,
        vol_window=2,
        min_vol_obs=2,
    )
    assert float(bvc_sub["vpin_bar_proxy"][3]) == sub_min
    assert int(bvc_sub["vpin_bar_presence_mask"][3]) == ERA_FRESH

    # P1-3: Public BVC all-NaN closes with positive volume gives ERA_ABSENT on EVERY row (incl 0!)
    bvc_nan = bvc_volume_clock_toxicity_fp64(
        np.array([np.nan, np.nan], dtype=np.float64),
        np.array([1.0, 1.0], dtype=np.float64),
    )
    assert np.all(bvc_nan["presence_mask"] == ERA_ABSENT)
    assert np.all(np.isnan(bvc_nan["delta_p"]))

    # P1-9: Hawkes mark 2**199 decayed by 840*tau -> exact normal 1.2520026...e-305
    hk_840 = hawkes_causal_intensity_fp64(
        [0.0, 840.0], [math.ldexp(1.0, 199), 0.0], taus_sec=(1.0,)
    )
    expected_840 = math.exp(199.0 * math.log(2.0) - 840.0)
    got_840 = float(hk_840["kernel_state_pre"][1, 0])
    assert got_840 > 0.0 and abs(got_840 - expected_840) / expected_840 <= 1e-11

    # P1-10: BNS signed semivariance cancellation across 550 powers of two ([2**500,-2**500,2**-50])
    bns_ext = bns_signed_jump_variation_fp64(
        np.array([math.ldexp(1.0, 500), -math.ldexp(1.0, 500), math.ldexp(1.0, -50)]),
        window=5,
        min_obs=2,
    )
    assert float(bns_ext["signed_jump_var"][2]) == math.ldexp(1.0, -100)

    # P1-12: Exact market-aware inception filters INPUT timestamps (zero pre-inception bleed!)
    router = MultiScaleContextRouter()
    t_may12 = _utc_ns(2022, 5, 12, 0, 0)
    t_may13 = _utc_ns(2022, 5, 13, 0, 0)
    res_vix1d = router.route(
        MultiScaleContextStreams(
            vol_avail_ts_ns=np.array([t_may12], dtype=np.int64),
            vix9d=np.array([18.0], dtype=np.float64),
            vix1d=np.array([9.0], dtype=np.float64),
        ),
        decision_ts_ns=t_may13,
        market_id=MarketId.US_EQ,
    )
    fi_9d1d = idx_of["vix_slope_9d_1d"]
    assert int(res_vix1d.presence_mask[h_1d_idx, fi_9d1d]) == ERA_ABSENT
    assert float(res_vix1d.tensor[h_1d_idx, fi_9d1d]) == 0.0

    t_cn_pre = _utc_ns(2005, 12, 31, 23, 59, 59)
    t_cn_inc = _utc_ns(2006, 1, 1, 0, 0, 0)
    res_cn_hk = router.route(
        MultiScaleContextStreams(
            hawkes_event_ts_ns=np.array([t_cn_pre], dtype=np.int64),
            hawkes_marks=np.array([1.0], dtype=np.float64),
        ),
        decision_ts_ns=t_cn_inc,
        market_id=MarketId.CN_A,
    )
    fi_hk5 = idx_of["hawkes_intensity_5m"]
    assert int(res_cn_hk.presence_mask[h_1d_idx, fi_hk5]) == ERA_ABSENT
    assert float(res_cn_hk.tensor[h_1d_idx, fi_hk5]) == 0.0

    # New P1-1: News & realized-event score 2**1023 observed 710*tau earlier -> 0.40234945...
    a_big = math.ldexp(1.0, 1023)
    exp_710 = math.exp(1023.0 * math.log(2.0) - 710.0)
    t_news_dec = _utc_ns(2023, 8, 15, 12, 0)
    r_news = MultiScaleContextRouter(news_tau_sec=1.0)
    res_news_710 = r_news.route(
        MultiScaleContextStreams(
            news_avail_ts_ns=np.array([t_news_dec - 710 * NS_PER_SEC], dtype=np.int64),
            news_impulse_scores=np.array([a_big], dtype=np.float64),
        ),
        decision_ts_ns=t_news_dec,
        market_id=MarketId.US_EQ,
    )
    fi_news = idx_of["news_impulse_decay"]
    assert int(res_news_710.presence_mask[h_1d_idx, fi_news]) == ERA_FRESH
    w_news = float(res_news_710.horizon_band_weights[h_1d_idx, fi_news])
    got_news_raw = float(res_news_710.tensor[h_1d_idx, fi_news]) / w_news
    assert abs(got_news_raw - exp_710) / exp_710 <= 1e-12

    ev_710 = ScheduledEventV15(
        event_type="CPI",
        scheduled_ts_ns=t_news_dec - 710 * NS_PER_HOUR,
        schedule_known_ts_ns=t_news_dec - 800 * NS_PER_HOUR,
        event_avail_ts_ns=t_news_dec - 710 * NS_PER_HOUR,
        surprise_value=a_big,
    )
    ev_res_710 = known_event_calendar_encoder_fp64(
        np.array([t_news_dec], dtype=np.int64),
        (ev_710,),
        post_event_tau_hours=1.0,
    )
    cpi_idx = DEFAULT_EVENT_TYPES.index("CPI")
    got_ev_710 = float(ev_res_710["post_event_impulse"][0, cpi_idx])
    assert abs(got_ev_710 - exp_710) / exp_710 <= 1e-12

    # New P1-2: Simultaneous news [2**1023, 2**1023, -2**1023] -> exact 2**1023 / FRESH
    res_news_sum = r_news.route(
        MultiScaleContextStreams(
            news_avail_ts_ns=np.array([t_news_dec, t_news_dec, t_news_dec], dtype=np.int64),
            news_impulse_scores=np.array([a_big, a_big, -a_big], dtype=np.float64),
        ),
        decision_ts_ns=t_news_dec,
        market_id=MarketId.US_EQ,
    )
    assert int(res_news_sum.presence_mask[h_1d_idx, fi_news]) == ERA_FRESH
    got_sum_raw = float(res_news_sum.tensor[h_1d_idx, fi_news]) / w_news
    assert abs(got_sum_raw - a_big) / a_big <= 1e-14

    # New P1-3: Empty scheduled_events -> proximity FRESH, post_impulse 0.0 / ERA_ABSENT!
    res_empty_ev = router.route(
        MultiScaleContextStreams(),
        decision_ts_ns=t_news_dec,
        market_id=MarketId.US_EQ,
    )
    fi_prox = idx_of["event_calendar_proximity"]
    fi_post = idx_of["event_post_impulse_decay"]
    assert int(res_empty_ev.presence_mask[h_1d_idx, fi_prox]) == ERA_FRESH
    assert int(res_empty_ev.presence_mask[h_1d_idx, fi_post]) == ERA_ABSENT
    assert float(res_empty_ev.tensor[h_1d_idx, fi_post]) == 0.0

    # New P1-4: Price-only BNS (intraday_volume=None) produces exact 0.9609060278364028 / FRESH!
    r_bns = MultiScaleContextRouter(bvc_window=2, bvc_min_obs=2)
    t_id = np.array(
        [t_news_dec - 120 * NS_PER_SEC, t_news_dec - 60 * NS_PER_SEC, t_news_dec], dtype=np.int64
    )
    res_po_bns = r_bns.route(
        MultiScaleContextStreams(
            intraday_avail_ts_ns=t_id,
            intraday_close=np.array([1.0, 2.0, 4.0], dtype=np.float64),
            intraday_volume=None,
        ),
        decision_ts_ns=t_news_dec,
        market_id=MarketId.US_EQ,
    )
    fi_bns = idx_of["bns_signed_jump_var"]
    assert int(res_po_bns.presence_mask[h_1d_idx, fi_bns]) == ERA_FRESH
    w_bns = float(res_po_bns.horizon_band_weights[h_1d_idx, fi_bns])
    got_bns_raw = float(res_po_bns.tensor[h_1d_idx, fi_bns]) / w_bns
    assert abs(got_bns_raw - (2.0 * (math.log(2.0) ** 2))) <= 1e-14

    # New P1-5: LOO weight-unit invariance ([2**-50, 2**-50] on peers [2, 4] -> 3.0 / FRESH)
    w_tiny = math.ldexp(1.0, -50)
    ll_tiny = cross_asset_causal_lead_lag_fp64(
        np.array([[2.0, 4.0]], dtype=np.float64),
        np.array([t_news_dec], dtype=np.int64),
        np.array([t_news_dec], dtype=np.int64),
        source_weights=np.array([w_tiny, w_tiny], dtype=np.float64),
        target_asset_indices=np.array([EXTERNAL_TARGET_IDX], dtype=np.int64),
        same_universe_loo=False,
    )
    assert int(ll_tiny["presence_mask"][0, 0]) == ERA_FRESH
    assert float(ll_tiny["lead_shock"][0, 0]) == 3.0

    # New P1-6: VVIX=[1, 2**600, 1] preserves representable std -> z == -1/sqrt(2) / FRESH
    vv_res = vol_term_structure_and_carry_fp64(
        vvix=np.array([1.0, math.ldexp(1.0, 600), 1.0], dtype=np.float64),
        zscore_window=10,
        min_zscore_obs=2,
    )
    assert int(vv_res["presence_masks"]["vvix_zscore"][2]) == ERA_FRESH
    assert abs(float(vv_res["vvix_zscore"][2]) - (-1.0 / math.sqrt(2.0))) <= 1e-14

    # New P1-7: Hawkes endogeneity ratio at denominator floor (exc=1e-12, mu=0 -> 1.0!)
    hk_floor = hawkes_causal_intensity_fp64(
        [0.0, 0.0],
        [1e-12, 0.0],
        taus_sec=(1.0,),
        baseline_mu=0.0,
        alphas=(1.0,),
    )
    assert float(hk_floor["endogeneity_ratio"][1]) == 1.0


def test_pass8b_all_15_p2_regressions() -> None:
    """Close ALL 15 Pass 8B-PHD P2 findings (7 inherited + 8 new)."""
    t_dec = _utc_ns(2023, 6, 15, 16, 0)

    # Inherited P2-1: LPS docstring matches relative precision contract & holds on powers of two
    assert "max(1, |r_CO| + |r_OC|)" in (overnight_intraday_tug_of_war_fp64.__doc__ or "")

    # Inherited P2-2: Welford unscaled exact mean preserves 2**-600/3 AND avoids 2**1023 overflow
    cnt_c, mu_c, _ = _welford_mean_var_1d(
        [math.ldexp(1.0, 500), math.ldexp(1.0, -600), -math.ldexp(1.0, 500)]
    )
    assert cnt_c == 3 and abs(mu_c - math.ldexp(1.0, -600) / 3.0) <= math.ldexp(1.0, -650)
    cnt_hi, mu_hi, _ = _welford_mean_var_1d(
        [math.ldexp(1.0, 1023), math.ldexp(1.0, 1023), math.ldexp(1.0, 1023)]
    )
    assert cnt_hi == 3 and mu_hi == math.ldexp(1.0, 1023)

    # Inherited P2-3: Strict signed target indices in router (0.9) and direct kernel ([True, 0])
    router = MultiScaleContextRouter()
    with pytest.raises(TypeError):
        router.route(
            MultiScaleContextStreams(
                cross_asset_avail_ts_ns=np.array([t_dec], dtype=np.int64),
                cross_asset_returns=np.array([[0.01, 0.02]], dtype=np.float64),
                target_asset_idx=0.9,  # type: ignore[arg-type]
            ),
            decision_ts_ns=t_dec,
            market_id=MarketId.US_EQ,
        )
    with pytest.raises(TypeError):
        cross_asset_causal_lead_lag_fp64(
            np.array([[0.01, 0.02]], dtype=np.float64),
            np.array([t_dec], dtype=np.int64),
            np.array([t_dec], dtype=np.int64),
            target_asset_indices=[True, 0],
        )

    # Inherited P2-4 & P2-5: Calendar exact-ns membership (200d + 1ns) & half-life 2**-1074
    ev_200d = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_dec + 200 * NS_PER_DAY + 1,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
    )
    cal_200d = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64),
        (ev_200d,),
        pre_event_window_hours=4800.0,
        max_countdown_hours=5000.0,
    )
    fomc_i = DEFAULT_EVENT_TYPES.index("FOMC")
    assert float(cal_200d["in_pre_window"][0, fomc_i]) == 0.0

    ev_now = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_dec,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
    )
    cal_sub = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64),
        (ev_now,),
        countdown_half_life_hours=math.ldexp(1.0, -1074),
    )
    assert float(cal_sub["proximity_decay"][0, fomc_i]) == 1.0
    assert _safe_exp_neg(1024.0 * math.log(2.0)) > 0.0

    # Inherited P2-7: Dense 8h grid (25 rows) counts exact 21 settlements == clock-less path
    ts_8h = np.array([t_dec - (24 - k) * 8 * NS_PER_HOUR for k in range(25)], dtype=np.int64)
    f_ones = np.full(25, 0.001, dtype=np.float64)
    v_with_ts = vol_term_structure_and_carry_fp64(funding_rate_8h=f_ones, timestamps_ns=ts_8h)
    v_no_ts = vol_term_structure_and_carry_fp64(funding_rate_8h=f_ones)
    assert abs(float(v_with_ts["funding_cum_7d"][-1]) - 0.021) <= 1e-15
    assert float(v_with_ts["funding_cum_7d"][-1]) == float(v_no_ts["funding_cum_7d"][-1])
    v_win6 = vol_term_structure_and_carry_fp64(
        funding_rate_8h=f_ones, timestamps_ns=ts_8h, funding_cum_window_8h=6
    )
    assert abs(float(v_win6["funding_cum_7d"][-1]) - 0.006) <= 1e-15

    # Inherited P2-8: router.hawkes_taus_sec is read-only!
    with pytest.raises(AttributeError):
        router.hawkes_taus_sec = (1.0,)  # type: ignore[misc]

    # New P2-1: Empty BVC result schema matches nonempty keys
    bvc_empty = bvc_volume_clock_toxicity_fp64(
        np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    )
    bvc_nonempty = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0], dtype=np.float64), np.array([10.0, 12.0], dtype=np.float64)
    )
    assert set(bvc_empty.keys()) == set(bvc_nonempty.keys())

    # New P2-2: Normal CDF preserves finite lower tail at z=-38 (~2.88542835e-316)
    p_m38 = _standard_normal_cdf_fp64(-38.0)
    assert p_m38 > 0.0 and abs(p_m38 - 2.885428352527494e-316) / 2.885428352527494e-316 <= 1e-12
    assert math.ldexp(1.0, 1023) * p_m38 > 2.5e-8

    # New P2-3: Near-equal VIX Sterbenz log1p slope precision (1.5 + 2**-52 vs 1.5)
    eps_52 = math.ldexp(1.0, -52)
    lr_near = _safe_log_ratio_fp64(1.5 + eps_52, 1.5)
    expected_near = math.log1p(eps_52 / 1.5)
    assert abs(lr_near - expected_near) <= 1e-17

    # New P2-4: Contango honors documented max(VIX, eps) denominator floor
    v_ctg = vol_term_structure_and_carry_fp64(
        vix=np.array([1e-13], dtype=np.float64),
        vix3m=np.array([2e-13], dtype=np.float64),
        eps=1e-12,
    )
    assert abs(float(v_ctg["vix_contango_ratio"][0]) - 0.1) <= 1e-14

    # New P2-5: BNS jump_share matches scale-invariant contract on [2**-30, 0]
    bns_small = bns_signed_jump_variation_fp64(
        np.array([math.ldexp(1.0, -30), 0.0], dtype=np.float64), window=5, min_obs=2
    )
    assert float(bns_small["jump_share"][1]) == 1.0
    assert "jump_var / rv" in (bns_signed_jump_variation_fp64.__doc__ or "")

    # New P2-6: Out-of-domain compounded funding F=-2 -> NaN & ERA_ABSENT
    v_ood = vol_term_structure_and_carry_fp64(funding_rate_8h=np.array([-2.0], dtype=np.float64))
    assert math.isnan(float(v_ood["funding_ann_compounded"][0]))
    assert int(v_ood["presence_masks"]["funding_carry"][0]) == ERA_ABSENT

    # New P2-7: Invalid decay parameters rejected fail-closed
    with pytest.raises(ValueError, match="news_tau_sec"):
        MultiScaleContextRouter(news_tau_sec=-1.0)
    with pytest.raises(ValueError, match="news_tau_sec"):
        MultiScaleContextRouter(news_tau_sec=float("nan"))
    with pytest.raises(ValueError, match="countdown_half_life_hours"):
        known_event_calendar_encoder_fp64(
            np.array([t_dec], dtype=np.int64), (), countdown_half_life_hours=float("nan")
        )
    with pytest.raises(ValueError, match="post_event_tau_hours"):
        known_event_calendar_encoder_fp64(
            np.array([t_dec], dtype=np.int64), (), post_event_tau_hours=float("inf")
        )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    mark_exp=st.integers(min_value=-400, max_value=1000),
    decay_u=st.floats(min_value=0.0, max_value=900.0, allow_nan=False, allow_infinity=False),
    w_exp=st.integers(min_value=-400, max_value=400),
    lead_a=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    lead_b=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_pass8b_masked_clocks_preinception_rle_and_extreme_numerics(
    mark_exp: int,
    decay_u: float,
    w_exp: int,
    lead_a: float,
    lead_b: float,
) -> None:
    """Property #1694: Hawkes/news/LOO scale invariance & exact cancellation (2^-400..2^1000)."""
    # 1. Exact Hawkes O(T) vs O(T^2) parity across extreme exponents (zero premature cutoff!)
    mark = math.ldexp(1.0, mark_exp)
    hk_fast = hawkes_causal_intensity_fp64([0.0, decay_u], [mark, 0.0], taus_sec=(1.0,))
    hk_ref = hawkes_naive_reference_fp64([0.0, decay_u], [mark, 0.0], taus_sec=(1.0,))
    f_val = float(hk_fast["kernel_state_pre"][1, 0])
    r_val = float(hk_ref["kernel_state_pre"][1, 0])
    if r_val == 0.0:
        assert f_val == 0.0
    else:
        assert abs(f_val - r_val) / abs(r_val) <= 1e-12

    # 2. LOO weight-unit scale invariance across 2^-400..2^400
    t_dec = _utc_ns(2023, 6, 15, 16, 0)
    w_scale = math.ldexp(1.0, w_exp)
    ll_unit = cross_asset_causal_lead_lag_fp64(
        np.array([[lead_a, lead_b]], dtype=np.float64),
        np.array([t_dec], dtype=np.int64),
        np.array([t_dec], dtype=np.int64),
        source_weights=np.array([1.0, 1.0], dtype=np.float64),
        target_asset_indices=np.array([EXTERNAL_TARGET_IDX], dtype=np.int64),
        same_universe_loo=False,
    )
    ll_scaled = cross_asset_causal_lead_lag_fp64(
        np.array([[lead_a, lead_b]], dtype=np.float64),
        np.array([t_dec], dtype=np.int64),
        np.array([t_dec], dtype=np.int64),
        source_weights=np.array([w_scale, w_scale], dtype=np.float64),
        target_asset_indices=np.array([EXTERNAL_TARGET_IDX], dtype=np.int64),
        same_universe_loo=False,
    )
    assert int(ll_scaled["presence_mask"][0, 0]) == int(ll_unit["presence_mask"][0, 0])
    assert float(ll_scaled["lead_shock"][0, 0]) == float(ll_unit["lead_shock"][0, 0])

    # 3. Exact cancellation invariance [A, A, -A] -> A for _exact_finite_sum_fp64
    assert _exact_finite_sum_fp64([mark, mark, -mark]) == mark


# ===========================================================================
# Pass 9B-PHD Exhaustive Regressions (2 P0 + 12 P1 + 8 P2 -> 10.0/10 GO)
# ===========================================================================


def test_pass9b_all_2_p0_regressions() -> None:
    """Close Pass 9B-PHD P0-2 (cross-asset MaskedArray) and 8B New P0 (raw Hawkes order)."""
    t_dec = _utc_ns(2023, 6, 15, 16, 0)

    # 1. P0-2: Exported cross_asset_causal_lead_lag_fp64 MUST reject MaskedArray availability clock!
    masked_avail = np.ma.array([t_dec - NS_PER_SEC, t_dec], mask=[False, True], dtype=np.int64)
    with pytest.raises(TypeError, match="MaskedArray"):
        cross_asset_causal_lead_lag_fp64(
            np.array([[1.0], [9.0]], dtype=np.float64),
            masked_avail,
            np.array([t_dec], dtype=np.int64),
            target_asset_indices=np.array([EXTERNAL_TARGET_IDX], dtype=np.int64),
            same_universe_loo=False,
        )

    # 2. 8B New P0: Both Hawkes seconds paths MUST check monotonicity BEFORE float64 rounding!
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        with pytest.raises(ValueError, match="monotonic non-decreasing"):
            fn([2**53 + 1, 2**53], [1.0, 0.0], taus_sec=(1.0,))
        with pytest.raises(ValueError, match="monotonic non-decreasing"):
            fn(np.array([2**53 + 1, 2**53], dtype=np.int64), [1.0, 0.0], taus_sec=(1.0,))
        ld_hi = np.longdouble(2**30) + np.longdouble(2**-24)
        ld_lo = np.longdouble(2**30)
        if ld_hi > ld_lo:
            with pytest.raises(ValueError, match="monotonic non-decreasing"):
                fn(np.array([ld_hi, ld_lo], dtype=np.longdouble), [1.0, 0.0], taus_sec=(1.0,))


def test_pass9b_all_12_p1_regressions() -> None:
    """Close ALL 12 Pass 9B-PHD P1 findings (6 partial + 1 reopened + 5 new) with witnesses."""
    idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
    h_1d_idx = ALL_12_HORIZONS.index("H_1D")
    h_1y_idx = ALL_12_HORIZONS.index("H_1Y")
    t_dec = _utc_ns(2023, 8, 15, 12, 0)

    # 3. P1-1: Amortized O(1) RLE eviction (128 distinct runs evicted by 127 identical buckets)
    closes_129 = np.cumsum(
        np.concatenate([[100.0], [1.0 + 0.01 * ((i % 7) + 1) for i in range(128)], [5.0]])
    )
    vols_129 = np.concatenate([np.ones(129, dtype=np.float64), [127.0]])
    bvc_evict = bvc_volume_clock_toxicity_fp64(
        closes_129,
        vols_129,
        use_log_returns=False,
        bucket_volume=1.0,
        n_vpin_buckets=128,
        vol_window=10,
        min_vol_obs=2,
    )
    assert int(bvc_evict["completed_buckets_cum"][-1]) == 256
    assert math.isfinite(float(bvc_evict["vpin_volume_clock"][-1]))

    # 4. P1-9: Hawkes scale-first lag ([-1e308, 1e308], tau=1e308 -> exp(-2) = 0.1353352832!)
    exp_m2 = math.exp(-2.0)
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_wide = fn([-1e308, 1e308], [1.0, 0.0], taus_sec=(1e308,))
        got_m2 = float(hk_wide["kernel_state_pre"][1, 0])
        assert abs(got_m2 - exp_m2) / exp_m2 <= 1e-12

    # 5. P1-10: BNS signed overflow recovery ([0, 2**512, -2**512] -> sjv[1]=+inf, sjv[2]=0.0!)
    bns_ovf = bns_signed_jump_variation_fp64(
        np.array([0.0, math.ldexp(1.0, 512), -math.ldexp(1.0, 512)], dtype=np.float64),
        window=3,
        min_obs=2,
    )
    assert math.isinf(float(bns_ovf["signed_jump_var"][1]))
    assert float(bns_ovf["signed_jump_var"][1]) > 0.0
    assert float(bns_ovf["signed_jump_var"][2]) == 0.0

    # 6. P1-12: 1D AND 2D cross-asset inception masking (CN 1992-01-01, 1s pre-inception -> ABSENT)
    router = MultiScaleContextRouter()
    t_cn_inc = _utc_ns(1992, 1, 1, 0, 0, 0)
    fi_loo = idx_of["cross_asset_loo_lead_shock"]
    for ret_arr in (np.array([9.0], dtype=np.float64), np.array([[9.0]], dtype=np.float64)):
        res_ca = router.route(
            MultiScaleContextStreams(
                cross_asset_avail_ts_ns=np.array([t_cn_inc - NS_PER_SEC], dtype=np.int64),
                cross_asset_returns=ret_arr,
                target_asset_idx=EXTERNAL_TARGET_IDX,
            ),
            decision_ts_ns=t_cn_inc,
            market_id=MarketId.CN_A,
        )
        assert int(res_ca.presence_mask[h_1d_idx, fi_loo]) == ERA_ABSENT
        assert float(res_ca.tensor[h_1d_idx, fi_loo]) == 0.0

    # 7. 8B New P1-1: Very short valid decay constant (2**-1074) -> 0.0 without floor(-inf) crash!
    sub_min = math.ldexp(1.0, -1074)
    r_sub_news = MultiScaleContextRouter(news_tau_sec=sub_min)
    res_sub_news = r_sub_news.route(
        MultiScaleContextStreams(
            news_avail_ts_ns=np.array([t_dec - NS_PER_SEC], dtype=np.int64),
            news_impulse_scores=np.array([1.0], dtype=np.float64),
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    fi_news = idx_of["news_impulse_decay"]
    assert int(res_sub_news.presence_mask[h_1d_idx, fi_news]) == ERA_FRESH
    assert float(res_sub_news.tensor[h_1d_idx, fi_news]) == 0.0

    ev_sub_tau = ScheduledEventV15(
        event_type="CPI",
        scheduled_ts_ns=t_dec - NS_PER_SEC,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
        event_avail_ts_ns=t_dec - NS_PER_SEC,
        surprise_value=1.0,
    )
    ev_res_sub = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64), (ev_sub_tau,), post_event_tau_hours=sub_min
    )
    assert float(ev_res_sub["post_event_impulse_total"][0]) == 0.0

    # 8. 8B New P1-2: Cross-type exact realized-event sum (CPI [2**53, 1] + FOMC [-2**53] -> 1.0!)
    big53 = float(2**53)
    evs_cancel = (
        ScheduledEventV15("CPI", t_dec, t_dec - NS_PER_DAY, t_dec, big53),
        ScheduledEventV15("CPI", t_dec, t_dec - NS_PER_DAY, t_dec, 1.0),
        ScheduledEventV15("FOMC", t_dec, t_dec - NS_PER_DAY, t_dec, -big53),
    )
    res_ev_c = router.route(
        MultiScaleContextStreams(scheduled_events=evs_cancel),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    fi_post = idx_of["event_post_impulse_decay"]
    w_post = float(res_ev_c.horizon_band_weights[h_1d_idx, fi_post])
    assert int(res_ev_c.presence_mask[h_1d_idx, fi_post]) == ERA_FRESH
    assert abs(float(res_ev_c.tensor[h_1d_idx, fi_post]) / w_post - 1.0) <= 1e-15
    assert _exact_finite_sum_fp64([math.ldexp(1.0, 1023), math.ldexp(1.0, 1023)]) == math.inf
    assert _exact_finite_sum_fp64([-math.ldexp(1.0, 1023), -math.ldexp(1.0, 1023)]) == -math.inf

    # 9. Reopened Raw-price BVC: [-A, -A+d, -A, A] (A=2**1023, d=2**971) -> buy_prob=1.0 / FRESH!
    a_big = math.ldexp(1.0, 1023)
    d_big = math.ldexp(1.0, 971)
    bvc_raw_ovf = bvc_volume_clock_toxicity_fp64(
        np.array([-a_big, -a_big + d_big, -a_big, a_big], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        use_log_returns=False,
        vol_window=5,
        min_vol_obs=2,
    )
    assert int(bvc_raw_ovf["presence_mask"][3]) == ERA_FRESH
    assert float(bvc_raw_ovf["buy_prob"][3]) == 1.0

    # 10. Masked numeric payload: valid clock [t-1s, t] + masked payload [1, 9] -> publishes 1.0!
    masked_vals = np.ma.array([1.0, 9.0], mask=[False, True], dtype=np.float64)
    res_mv = router.route(
        MultiScaleContextStreams(
            macro_avail_ts_ns=np.array([t_dec - NS_PER_SEC, t_dec], dtype=np.int64),
            yield_curve_slope_10y_2y=masked_vals,
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    fi_yc = idx_of["yield_curve_slope_10y_2y"]
    assert int(res_mv.presence_mask[h_1y_idx, fi_yc]) == ERA_FRESH
    assert float(res_mv.tensor[h_1y_idx, fi_yc]) == 1.0

    # 11. VVIX common offset: [2**53, 2**53 + 2, 2**53] -> -1/sqrt(2) / FRESH!
    vv_off = vol_term_structure_and_carry_fp64(
        vvix=np.array([big53, big53 + 2.0, big53], dtype=np.float64),
        zscore_window=10,
        min_zscore_obs=2,
    )
    assert int(vv_off["presence_masks"]["vvix_zscore"][2]) == ERA_FRESH
    assert abs(float(vv_off["vvix_zscore"][2]) - (-1.0 / math.sqrt(2.0))) <= 1e-14

    # 12. Hawkes representable weighted state: [A, A, 0], A=2**1023, alpha=0.5 -> intensity=A, E=1!
    hk_w_prod = hawkes_causal_intensity_fp64(
        [0.0, 0.0, 0.0], [a_big, a_big, 0.0], taus_sec=(1.0,), baseline_mu=0.0, alphas=(0.5,)
    )
    hk_w_ref = hawkes_naive_reference_fp64(
        [0.0, 0.0, 0.0], [a_big, a_big, 0.0], taus_sec=(1.0,), baseline_mu=0.0, alphas=(0.5,)
    )
    assert float(hk_w_prod["intensity_pre"][2]) == a_big
    assert float(hk_w_prod["endogeneity_ratio"][2]) == 1.0
    assert float(hk_w_ref["intensity_pre"][2]) == a_big

    # 13. Hawkes reference subnormal aggregate: [0, 0, 1], marks=[2**-1074, 2**-1074, 0] -> 2**-1074
    hk_sub_prod = hawkes_causal_intensity_fp64(
        [0.0, 0.0, 1.0], [sub_min, sub_min, 0.0], taus_sec=(1.0,)
    )
    hk_sub_ref = hawkes_naive_reference_fp64(
        [0.0, 0.0, 1.0], [sub_min, sub_min, 0.0], taus_sec=(1.0,)
    )
    assert float(hk_sub_prod["kernel_state_pre"][2, 0]) == sub_min
    assert float(hk_sub_ref["kernel_state_pre"][2, 0]) == sub_min

    # 14. BNS exact downside semivariance & bipower variation across extreme scales
    bns_dn = bns_signed_jump_variation_fp64(
        np.array([math.ldexp(1.0, 500), -math.ldexp(1.0, -50)], dtype=np.float64),
        window=2,
        min_obs=2,
    )
    assert float(bns_dn["rs_neg"][1]) == math.ldexp(1.0, -100)
    bns_bv = bns_signed_jump_variation_fp64(
        np.array([math.ldexp(1.0, 500), math.ldexp(1.0, -600)], dtype=np.float64),
        window=2,
        min_obs=2,
    )
    exp_bv = math.pi * math.ldexp(1.0, -100)
    assert abs(float(bns_bv["bv"][1]) - exp_bv) / exp_bv <= 1e-14


def test_pass9b_all_8_p2_regressions() -> None:
    """Close ALL 8 Pass 9B-PHD P2 findings (5 inherited + 3 new) with exact witnesses."""
    import array as py_array

    idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
    h_1d_idx = ALL_12_HORIZONS.index("H_1D")
    t_dec = _utc_ns(2023, 6, 15, 16, 0)

    # 15. P2-2: Exact Fraction Welford mean on [2**53, 1, 0] -> 3002399751580331.0
    cnt, mu_exact, _ = _welford_mean_var_1d([float(2**53), 1.0, 0.0])
    assert cnt == 3 and mu_exact == 3002399751580331.0

    # 16. P2-3: Unsigned memoryview(array('B', [0])) rejected fail-closed!
    u8_mv = memoryview(py_array.array("B", [0]))
    with pytest.raises(TypeError, match="memoryview format"):
        cross_asset_causal_lead_lag_fp64(
            np.array([[0.01, 0.02]], dtype=np.float64),
            np.array([t_dec], dtype=np.int64),
            np.array([t_dec], dtype=np.int64),
            target_asset_indices=u8_mv,  # type: ignore[arg-type]
        )

    # 17. P2-5: Calendar proximity 1075 days - 1 ns with 1d half-life rounds UP to 2**-1074!
    ev_1075m1 = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_dec + 1075 * NS_PER_DAY - 1,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
    )
    cal_1075m1 = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64),
        (ev_1075m1,),
        countdown_half_life_hours=24.0,
    )
    fomc_i = DEFAULT_EVENT_TYPES.index("FOMC")
    assert float(cal_1075m1["proximity_decay"][0, fomc_i]) == math.ldexp(1.0, -1074)
    ev_1075 = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_dec + 1075 * NS_PER_DAY,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
    )
    cal_1075 = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64),
        (ev_1075,),
        countdown_half_life_hours=24.0,
    )
    assert float(cal_1075["proximity_decay"][0, fomc_i]) == 0.0

    # 18. New P2-7: router.news_tau_sec is read-only!
    router = MultiScaleContextRouter()
    with pytest.raises(AttributeError):
        router.news_tau_sec = -1.0  # type: ignore[misc]

    # 19. New P2-8: Report synchronized (no stale "Neumaier prefix-suffix" / "strictly O(1)")
    report_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "research"
        / "v15_multiscale_1m_to_1y_phd_context_report.md"
    )
    report_txt = report_path.read_text(encoding="utf-8")
    assert "Neumaier prefix-suffix" not in report_txt
    assert "strictly O(1) per bar" not in report_txt

    # 20. BVC complementary sell tail at z=+38, vol=2**1023 -> ~2.59355737e-8!
    a_big = math.ldexp(1.0, 1023)
    bvc_sell = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 99.0, 99.0, 100.0, 138.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, a_big], dtype=np.float64),
        use_log_returns=False,
        bucket_volume=a_big,
        vol_window=3,
        min_vol_obs=3,
    )
    # Exact 80-digit Decimal oracle for 2**1023 * Phi(-38) = 2.5935573770163421e-08
    # (more accurate than subnormal math.erfc(38/sqrt(2)) which loses ~27 bits of mantissa!)
    exp_sell = 2.5935573770163421e-08
    assert abs(float(bvc_sell["sell_volume"][4]) - exp_sell) / exp_sell <= 1e-12

    # 21. Near-equal VIX curvature (VIX9D=VIX3M=100, VIX=100+2**-46 -> 1.42108547e-16 / FRESH!)
    eps_46 = math.ldexp(1.0, -46)
    v_curv = vol_term_structure_and_carry_fp64(
        vix=np.array([100.0 + eps_46], dtype=np.float64),
        vix9d=np.array([100.0], dtype=np.float64),
        vix3m=np.array([100.0], dtype=np.float64),
    )
    assert int(v_curv["presence_masks"]["vix_curvature"][0]) == ERA_FRESH
    exp_curv = math.log1p(eps_46 / 100.0)
    assert abs(float(v_curv["vix_curvature"][0]) - exp_curv) / exp_curv <= 1e-12

    # 22. Separate simple vs compounded funding masks (F=-1 and F=1)!
    v_f = vol_term_structure_and_carry_fp64(funding_rate_8h=np.array([-1.0, 1.0], dtype=np.float64))
    assert float(v_f["funding_ann_simple"][0]) == -float(BINANCE_FUNDING_PERIODS_PER_YEAR)
    assert int(v_f["presence_masks"]["funding_simple"][0]) == ERA_FRESH
    assert math.isnan(float(v_f["funding_ann_compounded"][0]))
    assert int(v_f["presence_masks"]["funding_compounded"][0]) == ERA_ABSENT
    assert float(v_f["funding_ann_simple"][1]) == float(BINANCE_FUNDING_PERIODS_PER_YEAR)
    assert int(v_f["presence_masks"]["funding_simple"][1]) == ERA_FRESH
    assert math.isinf(float(v_f["funding_ann_compounded"][1]))
    assert int(v_f["presence_masks"]["funding_compounded"][1]) == ERA_ABSENT

    res_fm1 = router.route(
        MultiScaleContextStreams(
            funding_avail_ts_ns=np.array([t_dec], dtype=np.int64),
            funding_rate_8h=np.array([-1.0], dtype=np.float64),
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    fi_fd = idx_of["crypto_funding_ann_carry"]
    w_fd = float(res_fm1.horizon_band_weights[h_1d_idx, fi_fd])
    assert int(res_fm1.presence_mask[h_1d_idx, fi_fd]) == ERA_FRESH
    assert abs(float(res_fm1.tensor[h_1d_idx, fi_fd]) / w_fd - (-1095.0)) <= 1e-12


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    offset_exp=st.integers(min_value=40, max_value=53),
    step_val=st.floats(min_value=1.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    bns_hi_exp=st.integers(min_value=200, max_value=500),
    bns_lo_exp=st.integers(min_value=-400, max_value=-50),
)
def test_prop_pass9b_masked_payloads_offset_zscore_bns_and_hawkes_scaling(
    offset_exp: int,
    step_val: float,
    bns_hi_exp: int,
    bns_lo_exp: int,
) -> None:
    """Property #1694: Offset-invariant z-scores & exact extreme-spread BNS semivariances."""
    # 1. Lagged z-score is offset-invariant for [offset, offset + 2*step, offset] -> -1/sqrt(2)
    off = math.ldexp(1.0, offset_exp)
    step = float(int(step_val)) * 2.0  # exact binary64 increment cleanly above ULP at 2**53
    res_z = vol_term_structure_and_carry_fp64(
        vvix=np.array([off, off + step, off], dtype=np.float64),
        zscore_window=10,
        min_zscore_obs=2,
    )
    assert int(res_z["presence_masks"]["vvix_zscore"][2]) == ERA_FRESH
    assert abs(float(res_z["vvix_zscore"][2]) - (-1.0 / math.sqrt(2.0))) <= 1e-12

    # 2. BNS downside semivariance and bipower variation preserve exact extreme-spread products
    r_hi = math.ldexp(1.0, bns_hi_exp)
    r_lo = math.ldexp(1.0, bns_lo_exp)
    bns_r = bns_signed_jump_variation_fp64(
        np.array([r_hi, -r_lo], dtype=np.float64), window=2, min_obs=2
    )
    assert float(bns_r["rs_neg"][1]) == math.ldexp(1.0, 2 * bns_lo_exp)
    exp_bv = math.pi * math.ldexp(1.0, bns_hi_exp + bns_lo_exp)
    assert abs(float(bns_r["bv"][1]) - exp_bv) / exp_bv <= 1e-13


# ===========================================================================
# Pass 10B-PHD Exhaustive Regressions (1 P0 + 12 P1 + 6 P2 -> 10.0/10 GO)
# ===========================================================================


def test_pass10b_p0_hawkes_mixed_and_string_clocks() -> None:
    """Close Pass 10B-PHD P0: exact Fraction Hawkes clock parsing rejects mixed/string descents."""
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        # Mixed NumPy types [int64(2**53+1), float32(2**53)] MUST NOT promote to equal float64!
        with pytest.raises(ValueError, match="monotonic non-decreasing"):
            fn([np.int64(2**53 + 1), np.float32(2**53)], [9.0, 0.0], taus_sec=(1.0,))
        # String timestamps ["10", "2"] MUST raise TypeError (never lexicographic compare!)
        with pytest.raises(TypeError):
            fn(["10", "2"], [1.0, 0.0], taus_sec=(1.0,))


def test_pass10b_all_12_p1_regressions() -> None:
    """Close ALL 12 Pass 10B-PHD P1 findings with exact numerical & causal witnesses."""
    idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
    h_1d_idx = ALL_12_HORIZONS.index("H_1D")
    h_1y_idx = ALL_12_HORIZONS.index("H_1Y")
    t_dec = _utc_ns(2023, 8, 15, 12, 0)
    a_big = math.ldexp(1.0, 1023)
    s_min = math.ldexp(1.0, -1074)

    # 2. P1-1: Report ledger states amortized O(1) (no unqualified "O(1)/bar")
    report_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "research"
        / "v15_multiscale_1m_to_1y_phd_context_report.md"
    )
    report_txt = report_path.read_text(encoding="utf-8")
    assert "O(1)/bar" not in report_txt

    # 3. P1-12: 1D return [9] with 2D clock [[inception - 1s]] yields 0 / ERA_ABSENT at CN inception
    router = MultiScaleContextRouter()
    t_cn_inc = _utc_ns(1992, 1, 1, 0, 0, 0)
    res_ca = router.route(
        MultiScaleContextStreams(
            cross_asset_avail_ts_ns=np.array([[t_cn_inc - NS_PER_SEC]], dtype=np.int64),
            cross_asset_returns=np.array([9.0], dtype=np.float64),
            target_asset_idx=EXTERNAL_TARGET_IDX,
        ),
        decision_ts_ns=t_cn_inc,
        market_id=MarketId.CN_A,
    )
    fi_loo = idx_of["cross_asset_loo_lead_shock"]
    assert int(res_ca.presence_mask[h_1d_idx, fi_loo]) == ERA_ABSENT
    assert float(res_ca.tensor[h_1d_idx, fi_loo]) == 0.0

    # 4. 8B New P1-1: Nonfinite u (-inf / NaN / +inf) checked BEFORE u <= 0!
    assert math.isinf(_mul_exp_neg_fp64(1.0, -math.inf))
    assert math.isnan(_mul_exp_neg_fp64(1.0, math.nan))
    assert _mul_exp_neg_fp64(1.0, math.inf) == 0.0
    assert math.isinf(_decay_scaled_fp64(1.0, 0, -math.inf)[0])
    assert math.isnan(_decay_scaled_fp64(1.0, 0, math.nan)[0])

    # 5. 8B New P1-2: Equal-age realized events [2**53+2, -2**53, -2] at age 1*tau -> exact 0.0!
    t_age1 = t_dec - NS_PER_HOUR
    evs_eq_age = (
        ScheduledEventV15("CPI", t_age1, t_age1 - NS_PER_DAY, t_age1, float(2**53 + 2)),
        ScheduledEventV15("CPI", t_age1, t_age1 - NS_PER_DAY, t_age1, -float(2**53)),
        ScheduledEventV15("FOMC", t_age1, t_age1 - NS_PER_DAY, t_age1, -2.0),
    )
    ev_res_eq = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64), evs_eq_age, post_event_tau_hours=1.0
    )
    assert float(ev_res_eq["post_event_impulse_total"][0]) == 0.0

    # 6. Reopened Raw-price BVC: [-A, A, A, 0] (historical overflowing diff 2A) -> 0.23975006/FRESH
    bvc_hist = bvc_volume_clock_toxicity_fp64(
        np.array([-a_big, a_big, a_big, 0.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        use_log_returns=False,
        vol_window=5,
        min_vol_obs=2,
    )
    exp_pb = 0.5 * math.erfc(1.0 / 2.0)  # Phi(-1/sqrt(2)) = 0.5 * erfc(1/2)
    assert int(bvc_hist["presence_mask"][3]) == ERA_FRESH
    assert abs(float(bvc_hist["buy_prob"][3]) - exp_pb) <= 1e-14

    # 7. Masked object payload [1, 10**400] (masked 10**400!) & masked Hawkes alphas
    obj_arr = np.empty(2, dtype=object)
    obj_arr[0] = 1
    obj_arr[1] = 10**400
    masked_obj = np.ma.array(obj_arr, mask=[False, True])
    res_obj = router.route(
        MultiScaleContextStreams(
            macro_avail_ts_ns=np.array([t_dec - NS_PER_SEC, t_dec], dtype=np.int64),
            yield_curve_slope_10y_2y=masked_obj,
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    fi_yc = idx_of["yield_curve_slope_10y_2y"]
    assert int(res_obj.presence_mask[h_1y_idx, fi_yc]) == ERA_FRESH
    assert float(res_obj.tensor[h_1y_idx, fi_yc]) == 1.0

    masked_alphas = np.ma.array([1.0], mask=[True], dtype=np.float64)
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        with pytest.raises(ValueError, match="alphas"):
            fn([0.0, 1.0], [1.0, 0.0], taus_sec=(1.0,), alphas=masked_alphas)

    # 8. Hawkes weighted state: [s, s], alpha=0.5 -> post=s; unit mark u=800, alpha=A -> 3.297e-40
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_ss = fn([0.0, 0.0], [s_min, s_min], taus_sec=(1.0,), alphas=(0.5,))
        assert float(hk_ss["intensity_post"][1]) == s_min
        hk_800 = fn([0.0, 800.0], [1.0, 0.0], taus_sec=(1.0,), alphas=(a_big,))
        exp_800 = math.exp(1023.0 * math.log(2.0) - 800.0)
        assert abs(float(hk_800["intensity_pre"][1]) - exp_800) / exp_800 <= 1e-12

    # 9. Hawkes subnormal single-rounding: u = 2*math.log(2.0), marks=[s, s, 0] -> exact s!
    u_2ln2 = 2.0 * math.log(2.0)
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_2ln2 = fn([0.0, 0.0, u_2ln2], [s_min, s_min, 0.0], taus_sec=(1.0,))
        assert float(hk_2ln2["kernel_state_pre"][2, 0]) == s_min

    # 10. Exact single-rounded BNS bipower: [a, a*0.15915494309189535], a=2**-537 -> exact s!
    a_537 = math.ldexp(1.0, -537)
    bns_sub = bns_signed_jump_variation_fp64(
        np.array([a_537, a_537 * 0.15915494309189535], dtype=np.float64),
        window=2,
        min_obs=2,
    )
    assert float(bns_sub["bv"][1]) == s_min

    # 11. New P1-1: Valid ascending integer clock [2**53, 2**53+1], tau=1 -> exact exp(-1)!
    exp_m1 = math.exp(-1.0)
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_asc = fn([2**53, 2**53 + 1], [1.0, 0.0], taus_sec=(1.0,))
        assert abs(float(hk_asc["kernel_state_pre"][1, 0]) - exp_m1) / exp_m1 <= 1e-13

    # 12. New P1-2: Hawkes endogeneity ratio under [A, A, 0], alpha=1, mu=A -> exact 2/3!
    hk_23 = hawkes_causal_intensity_fp64(
        [0.0, 0.0, 0.0], [a_big, a_big, 0.0], taus_sec=(1.0,), baseline_mu=a_big, alphas=(1.0,)
    )
    assert abs(float(hk_23["endogeneity_ratio"][2]) - (2.0 / 3.0)) <= 1e-15

    # 13. New P1-3: Batch calendar streaming O(T+E) memory works cleanly over 500 decisions/events
    n_batch = 500
    dec_batch = np.array([t_dec - (n_batch - k) * NS_PER_HOUR for k in range(n_batch)], np.int64)
    evs_batch = tuple(
        ScheduledEventV15(
            "CPI", int(dec_batch[k]), int(dec_batch[k]) - NS_PER_DAY, int(dec_batch[k]), 1.0
        )
        for k in range(n_batch)
    )
    cal_b = known_event_calendar_encoder_fp64(dec_batch, evs_batch, post_event_tau_hours=24.0)
    assert cal_b["post_event_impulse_total"].shape == (n_batch,)
    assert float(cal_b["post_event_impulse_total"][-1]) > 1.0


def test_pass10b_all_6_p2_regressions() -> None:
    """Close ALL 6 Pass 10B-PHD P2 findings with exact numerical & validation witnesses."""
    t_dec = _utc_ns(2023, 6, 15, 16, 0)
    a_big = math.ldexp(1.0, 1023)
    s_min = math.ldexp(1.0, -1074)

    # 14. P2-5: Single-rounded Decimal calendar proximity at 31h half-life subnormal cliff -> s!
    ev_31h = ScheduledEventV15(
        event_type="FOMC",
        scheduled_ts_ns=t_dec + 119793118184919519,
        schedule_known_ts_ns=t_dec - NS_PER_DAY,
    )
    cal_31h = known_event_calendar_encoder_fp64(
        np.array([t_dec], dtype=np.int64), (ev_31h,), countdown_half_life_hours=31.0
    )
    fomc_i = DEFAULT_EVENT_TYPES.index("FOMC")
    assert float(cal_31h["proximity_decay"][0, fomc_i]) == s_min

    # 15. New P2-8: Report synced (exact rational BNS, amortized O(1) ledger, 50 tests)
    report_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "research"
        / "v15_multiscale_1m_to_1y_phd_context_report.md"
    )
    report_txt = report_path.read_text(encoding="utf-8")
    assert "Implemented in compensated FP64 in `bns_signed_jump_variation_fp64`" not in report_txt
    assert "-test verification suite" in report_txt

    # 16. BVC extreme upper sell tail: z=40, vol=2**1023 -> ~3.28609e-42!
    bvc_z40 = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 99.0, 99.0, 100.0, 140.0], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, a_big], dtype=np.float64),
        use_log_returns=False,
        bucket_volume=a_big,
        vol_window=3,
        min_vol_obs=3,
    )
    # Exact 80-digit Decimal oracle for 2**1023 * Phi(-40) = 3.2860873601452160e-42
    exp_z40 = 3.2860873601452160e-42
    assert abs(float(bvc_z40["sell_volume"][4]) - exp_z40) / exp_z40 <= 1e-12

    # 17. BVC near-zero imbalance via erf: [0, -1, -1, 0, 2**-60] -> ~6.92055e-19 / FRESH!
    bvc_tiny = bvc_volume_clock_toxicity_fp64(
        np.array([0.0, -1.0, -1.0, 0.0, math.ldexp(1.0, -60)], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        use_log_returns=False,
        vol_window=3,
        min_vol_obs=3,
    )
    exp_imb = math.erf(math.ldexp(1.0, -60) / math.sqrt(2.0))
    assert int(bvc_tiny["presence_mask"][4]) == ERA_FRESH
    assert abs(float(bvc_tiny["order_imbalance_ratio"][4]) - exp_imb) / exp_imb <= 1e-14

    # 18. Matched-unit exact Fraction VRP sign near equality (rv=1+2**-52)
    rv_near = 1.0 + math.ldexp(1.0, -52)
    v_vrp = vol_term_structure_and_carry_fp64(
        vix=np.array(
            [100.0 + math.ldexp(1.0, -46), 100.0 + math.ldexp(1.0, -45)], dtype=np.float64
        ),
        rv_21d_ann=np.array([rv_near, rv_near], dtype=np.float64),
    )
    assert float(v_vrp["vrp"][0]) < 0.0
    assert abs(float(v_vrp["vrp"][0]) - (-1.5987211554602254e-16)) <= 1e-22
    assert float(v_vrp["vrp"][1]) > 0.0
    assert abs(float(v_vrp["vrp"][1]) - 1.2434497875801753e-16) <= 1e-22

    # 19. Cross-asset exported kernel rejects max_staleness_ns=NaN!
    with pytest.raises(ValueError, match="max_staleness_ns"):
        cross_asset_causal_lead_lag_fp64(
            np.array([[0.01]], dtype=np.float64),
            np.array([t_dec], dtype=np.int64),
            np.array([t_dec], dtype=np.int64),
            max_staleness_ns=float("nan"),  # type: ignore[arg-type]
            same_universe_loo=False,
        )


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    base_exp=st.integers(min_value=50, max_value=60),
    lag_sec=st.integers(min_value=1, max_value=10),
    z_tail=st.floats(min_value=38.0, max_value=44.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass10b_exact_hawkes_lag_endogeneity_and_bvc_tails(
    base_exp: int,
    lag_sec: int,
    z_tail: float,
) -> None:
    """Property #1694: Exact integer Hawkes lags above 2**53 & Mills-ratio BVC tail symmetry."""
    t0 = 1 << base_exp
    t1 = t0 + lag_sec
    hk_p = hawkes_causal_intensity_fp64([t0, t1], [1.0, 0.0], taus_sec=(1.0,))
    hk_r = hawkes_naive_reference_fp64([t0, t1], [1.0, 0.0], taus_sec=(1.0,))
    exp_d = math.exp(-float(lag_sec))
    assert abs(float(hk_p["kernel_state_pre"][1, 0]) - exp_d) / exp_d <= 1e-12
    assert abs(float(hk_r["kernel_state_pre"][1, 0]) - exp_d) / exp_d <= 1e-12

    # Symmetric positive vs negative extreme BVC tail volumes at vol = 2**1023
    a_big = math.ldexp(1.0, 1023)
    bvc_pos = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 99.0, 99.0, 100.0, 100.0 + z_tail], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, a_big], dtype=np.float64),
        use_log_returns=False,
        bucket_volume=a_big,
        vol_window=3,
        min_vol_obs=3,
    )
    bvc_neg = bvc_volume_clock_toxicity_fp64(
        np.array([100.0, 101.0, 101.0, 100.0, 100.0 - z_tail], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, a_big], dtype=np.float64),
        use_log_returns=False,
        bucket_volume=a_big,
        vol_window=3,
        min_vol_obs=3,
    )
    sell_hi = float(bvc_pos["sell_volume"][4])
    buy_lo = float(bvc_neg["buy_volume"][4])
    assert sell_hi > 0.0 and buy_lo > 0.0
    assert abs(sell_hi - buy_lo) / sell_hi <= 1e-12


# ===========================================================================
# Pass 11B-PHD Final Closures (3 P1 + 4 P2 -> 10.0/10 CERTIFIED GO)
# ===========================================================================


def test_pass11b_all_3_p1_regressions() -> None:
    """Close ALL 3 Pass 11B-PHD P1 blockers (signed scaled overflow + full-53-bit Hawkes decay)."""
    idx_of = {name: i for i, name in enumerate(CONTEXT_FEATURE_NAMES)}
    h_1d_idx = ALL_12_HORIZONS.index("H_1D")
    t_dec = _utc_ns(2023, 8, 15, 12, 0)
    a_big = math.ldexp(1.0, 1023)
    s_min = math.ldexp(1.0, -1074)
    router = MultiScaleContextRouter()

    # P1-1: Simultaneous [A, A] / [-A, -A] calendar & news overflow MUST propagate ±inf -> ABSENT!
    evs_aa = (
        ScheduledEventV15("CPI", t_dec, t_dec - NS_PER_DAY, t_dec, a_big),
        ScheduledEventV15("FOMC", t_dec, t_dec - NS_PER_DAY, t_dec, a_big),
    )
    cal_aa = known_event_calendar_encoder_fp64(np.array([t_dec], dtype=np.int64), evs_aa)
    assert math.isinf(float(cal_aa["post_event_impulse_total"][0]))
    assert float(cal_aa["post_event_impulse_total"][0]) > 0.0

    evs_cpi_aa = (
        ScheduledEventV15("CPI", t_dec, t_dec - NS_PER_DAY, t_dec, a_big),
        ScheduledEventV15("CPI", t_dec, t_dec - NS_PER_DAY, t_dec, a_big),
    )
    cal_cpi_aa = known_event_calendar_encoder_fp64(np.array([t_dec], dtype=np.int64), evs_cpi_aa)
    cpi_i = DEFAULT_EVENT_TYPES.index("CPI")
    assert math.isinf(float(cal_cpi_aa["post_event_impulse"][0, cpi_i]))
    assert math.isinf(float(cal_cpi_aa["post_event_impulse_total"][0]))

    # Older finite NFP + simultaneous [A, A] MUST NOT drop the +inf shock!
    evs_mix = (
        ScheduledEventV15("NFP", t_dec - NS_PER_HOUR, t_dec - NS_PER_DAY, t_dec - NS_PER_HOUR, 1.0),
        *evs_aa,
    )
    cal_mix = known_event_calendar_encoder_fp64(np.array([t_dec], dtype=np.int64), evs_mix)
    assert math.isinf(float(cal_mix["post_event_impulse_total"][0]))

    fi_post = idx_of["event_post_impulse_decay"]
    res_cal_aa = router.route(
        MultiScaleContextStreams(scheduled_events=evs_aa),
        decision_ts_ns=t_dec,
        market_id=MarketId.US_EQ,
    )
    assert int(res_cal_aa.presence_mask[h_1d_idx, fi_post]) == ERA_ABSENT
    assert float(res_cal_aa.tensor[h_1d_idx, fi_post]) == 0.0

    fi_news = idx_of["news_impulse_decay"]
    for nw_ts, nw_sc in (
        (np.array([t_dec, t_dec], dtype=np.int64), np.array([a_big, a_big], dtype=np.float64)),
        (np.array([t_dec, t_dec], dtype=np.int64), np.array([-a_big, -a_big], dtype=np.float64)),
        (
            np.array([t_dec - NS_PER_HOUR, t_dec, t_dec], dtype=np.int64),
            np.array([1.0, a_big, a_big], dtype=np.float64),
        ),
    ):
        res_nw = router.route(
            MultiScaleContextStreams(news_avail_ts_ns=nw_ts, news_impulse_scores=nw_sc),
            decision_ts_ns=t_dec,
            market_id=MarketId.US_EQ,
        )
        assert int(res_nw.presence_mask[h_1d_idx, fi_news]) == ERA_ABSENT
        assert float(res_nw.tensor[h_1d_idx, fi_news]) == 0.0

    # P1-2: Full-53-bit monotonic Hawkes decay across u in [744..753], alpha=A & small/mod alpha!
    prev_val = math.inf
    for u_val in (744.0, 745.0, 746.0, 752.0, 753.0):
        exp_u = math.exp(1023.0 * math.log(2.0) - u_val)
        hk_p = hawkes_causal_intensity_fp64(
            [0.0, u_val], [1.0, 0.0], taus_sec=(1.0,), alphas=(a_big,)
        )
        hk_r = hawkes_naive_reference_fp64(
            [0.0, u_val], [1.0, 0.0], taus_sec=(1.0,), alphas=(a_big,)
        )
        vp = float(hk_p["intensity_pre"][1])
        vr = float(hk_r["intensity_pre"][1])
        assert vp < prev_val
        assert abs(vp - exp_u) / exp_u <= 1e-12
        assert abs(vr - exp_u) / exp_u <= 1e-12
        prev_val = vp

    # Zero state wipeout on 3-event tape [0, 746, 753], marks=[1, 0, 0], alpha=A
    hk_3p = hawkes_causal_intensity_fp64(
        [0.0, 746.0, 753.0], [1.0, 0.0, 0.0], taus_sec=(1.0,), alphas=(a_big,)
    )
    hk_3r = hawkes_naive_reference_fp64(
        [0.0, 746.0, 753.0], [1.0, 0.0, 0.0], taus_sec=(1.0,), alphas=(a_big,)
    )
    exp_753 = math.exp(1023.0 * math.log(2.0) - 753.0)
    assert abs(float(hk_3p["intensity_pre"][2]) - exp_753) / exp_753 <= 1e-12
    assert abs(float(hk_3r["intensity_pre"][2]) - exp_753) / exp_753 <= 1e-12

    # Small/moderate alpha subnormal preservation: mark=s, u=1, alpha=100; [2s,2s,0], u=2ln2, a=0.5
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_100 = fn([0.0, 1.0], [s_min, 0.0], taus_sec=(1.0,), alphas=(100.0,))
        exp_100 = 100.0 * s_min * math.exp(-1.0)
        assert abs(float(hk_100["intensity_pre"][1]) - exp_100) / exp_100 <= 0.02
        hk_2s = fn(
            [0.0, 0.0, 2.0 * math.log(2.0)],
            [2.0 * s_min, 2.0 * s_min, 0.0],
            taus_sec=(1.0,),
            alphas=(0.5,),
        )
        assert float(hk_2s["intensity_pre"][2]) == s_min

    # P1-3: Multi-scale & multi-timestamp aggregation at default alpha=1.0 (zero parity break!)
    for fn in (hawkes_causal_intensity_fp64, hawkes_naive_reference_fp64):
        hk_ms = fn([0.0, 746.0], [1.0, 0.0], taus_sec=(1.0, 1.0, 1.0), alphas=(1.0, 1.0, 1.0))
        assert float(hk_ms["intensity_pre"][1]) == s_min

    hk_mt_p = hawkes_causal_intensity_fp64(
        [0.0, 1e-10, 2e-10, 746.0], [1.0, 1.0, 1.0, 0.0], taus_sec=(1.0,)
    )
    hk_mt_r = hawkes_naive_reference_fp64(
        [0.0, 1e-10, 2e-10, 746.0], [1.0, 1.0, 1.0, 0.0], taus_sec=(1.0,)
    )
    assert float(hk_mt_p["intensity_pre"][3]) == s_min
    assert float(hk_mt_r["intensity_pre"][3]) == s_min


def test_pass11b_all_4_p2_regressions() -> None:
    """Close ALL 4 Pass 11B-PHD P2 items (-W error clean, NaN/masked hygiene, erf BVC, report)."""
    t_dec = _utc_ns(2023, 8, 15, 12, 0)

    # P2-1: Report synced (-2200 cutoff, zero stale -1100 cutoff, 53 tests)
    report_path = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "research"
        / "v15_multiscale_1m_to_1y_phd_context_report.md"
    )
    report_txt = report_path.read_text(encoding="utf-8")
    assert "-1100 cutoff" not in report_txt
    assert "-2200" in report_txt
    assert "53-test verification suite" in report_txt

    # P2-2: Zero RuntimeWarning under -W error on extreme VIX/contango/funding inputs
    v_inf = vol_term_structure_and_carry_fp64(
        vix=np.array([math.inf, 1e-300], dtype=np.float64),
        vix3m=np.array([math.inf, 1e308], dtype=np.float64),
        funding_rate_8h=np.array([1e308, 0.0001], dtype=np.float64),
    )
    assert math.isnan(float(v_inf["vix_contango_ratio"][0]))
    assert math.isinf(float(v_inf["vix_contango_ratio"][1]))
    assert math.isinf(float(v_inf["funding_ann_simple"][0]))
    assert int(v_inf["presence_masks"]["funding_simple"][0]) == ERA_ABSENT

    router = MultiScaleContextRouter()
    res_f = router.route(
        MultiScaleContextStreams(
            funding_avail_ts_ns=np.array([t_dec], dtype=np.int64),
            funding_rate_8h=np.array([1e308], dtype=np.float64),
        ),
        decision_ts_ns=t_dec,
        market_id=MarketId.CRYPTO_24X7,
    )
    assert np.all(np.isfinite(res_f.tensor))

    # P2-3: _ldexp_power_of_two_array preserves NaN at +2201 & Python list with np.ma.masked clean
    arr_ld = _ldexp_power_of_two_array(np.array([math.nan, 0.0, 1.0, -1.0], dtype=np.float64), 2201)
    assert math.isnan(float(arr_ld[0]))
    assert float(arr_ld[1]) == 0.0
    assert float(arr_ld[2]) == math.inf and float(arr_ld[3]) == -math.inf

    cleaned = _as_float64_masked_to_nan([1.0, np.ma.masked])
    assert float(cleaned[0]) == 1.0 and math.isnan(float(cleaned[1]))

    # P2-4: Unified erf(z/sqrt(2)) across signed_order_flow & vpin_volume_clock + continuous u < 0
    bvc_tiny = bvc_volume_clock_toxicity_fp64(
        np.array([0.0, -1.0, -1.0, 0.0, math.ldexp(1.0, -60)], dtype=np.float64),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64),
        use_log_returns=False,
        bucket_volume=1.0,
        vol_window=3,
        min_vol_obs=3,
    )
    exp_imb = math.erf(math.ldexp(1.0, -60) / math.sqrt(2.0))
    assert abs(float(bvc_tiny["signed_order_flow"][4]) - exp_imb) / exp_imb <= 1e-14
    assert float(bvc_tiny["vpin_volume_clock"][4]) > 0.0
    assert abs(_mul_exp_neg_fp64(1.0, -1.0) - math.e) <= 1e-14


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    u_mid=st.floats(min_value=740.0, max_value=760.0, allow_nan=False, allow_infinity=False),
    alpha_exp=st.integers(min_value=1000, max_value=1023),
)
def test_prop_pass11b_hawkes_monotonic_full53bit_decay_across_subnormal_band(
    u_mid: float,
    alpha_exp: int,
) -> None:
    """Property #1694: Hawkes decay is strictly monotonic & prod==ref across u in [740, 760]."""
    alpha_w = math.ldexp(1.0, alpha_exp)
    u2 = u_mid + 1.0
    hk_p = hawkes_causal_intensity_fp64(
        [0.0, u_mid, u2], [1.0, 0.0, 0.0], taus_sec=(1.0,), alphas=(alpha_w,)
    )
    hk_r = hawkes_naive_reference_fp64(
        [0.0, u_mid, u2], [1.0, 0.0, 0.0], taus_sec=(1.0,), alphas=(alpha_w,)
    )
    v1_p, v2_p = float(hk_p["intensity_pre"][1]), float(hk_p["intensity_pre"][2])
    v1_r, v2_r = float(hk_r["intensity_pre"][1]), float(hk_r["intensity_pre"][2])
    assert v1_p > v2_p > 0.0
    assert abs(v1_p - v1_r) / v1_r <= 1e-12
    assert abs(v2_p - v2_r) / v2_r <= 1e-12
