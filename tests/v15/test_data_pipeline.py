"""Exhaustive V15 Tier A Data Pipeline, Causal Derived Indices, PIT Macro & Real-Layer Tests.

Covers:
1. Gate A positive-control intraday afternoon-volume leak detector (``intraday_traj_v3``
   0.000e+00 morning diff vs legacy ~0.671956494 leak).
2. Leave-One-Out (``ex-i``) 0.000e+00 self-leakage (both normal & 99% dominant-weight +
   grouped sectors) and FP64 weighted conservation identity.
3. Corwin-Schultz (``2*tanh(alpha/2)``) & Abdi-Ranaldo ``(t-1, t)`` 0.000e+00 future-shock
   invariance, limit-lock exclusion, and Amihud / Breadth causality.
4. Fast ``O(P*T)`` pairwise corr parity, Dual-Gram RMT / Absorption Ratio, lagged
   Mahalanobis Turbulence, Yang-Zhang exact ``k(W)`` / GK / RS non-negativity, Rough-Vol
   Hurst fBm recovery, VRP unit parity, and Gate_DM_6 same-vintage CPI rebasing + revision
   shock causality.
5. Shiller ``+4M (>= 120d)`` PIT lag enforcement (both harvester & ``century_tape_v13``),
   Binance ``.CHECKSUM`` verification, and fail-closed anti-CAPTCHA challenge detection.
6. QuantMind V15 source-scoped anti-flood quarantine preserving Benzinga / SEC 8-K /
   earnings (both ``quantmind_causal_v15`` & ``quantmind_v2_v14``), Gate_QM_4 dual
   ``pub_ts_ns`` + ``arrival_ts_ns`` causality, and ``mask_shape=[2]`` + ``asinh``
   anti-saturation collapse fix.
7. Eastmoney hard column allowlist & lookahead stripping (``D10/BD10/D30_CLOSE_ADJCHRATE``,
   ``EX_DIVIDEND_DAYS``, ``RCHANGE*``, snapshot prices).
8. End-to-end cryptographic & Mode A seal verification of the real harvested
   ``/home/gpic/.local/state/mars-titan/v15_clean_data_layer/``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.data.century_tape_v13 import (
    SHILLER_CAPE_MIN_PIT_LAG_DAYS,
    CenturyTapeConfig,
    shiller_cape_availability_dates,
)
from mars_titan.data.multires_10tf_vectorized_v13 import (
    trajectory_slices,
    trajectory_slices_causal,
)
from mars_titan.data.quantmind_v2_v14 import NewsEventV2, compute_quantmind_v2_csr
from mars_titan.v15.contracts.asset_uid import (
    ASSET_UID_MASK_62,
    build_crypto_asset_descriptor,
    build_equity_asset_descriptor,
)
from mars_titan.v15.contracts.types import (
    EraTag,
    InstrumentType,
    LabelAbsentReason,
)
from mars_titan.v15.data_pipeline.causal_derived_indices import (
    ABSENT_DATA_MISSING,
    ABSENT_ERA_ABSENT,
    ABSENT_OK,
    ABSENT_ZERO_SCALE_DEGENERATE,
    DEGENERATE_OR_HALTED,
    ERA_ABSENT,
    ERA_OBSERVED,
    MIN_VALID_TS_NS,
    PRESENCE_ERA_ABSENT,
    PRESENCE_FRESH,
    PRESENCE_STALE_PIT,
    _align_pit_cpi_or_fx,
    asof_align_pit,
    compute_abdi_ranaldo_spread,
    compute_amihud_illiquidity,
    compute_century_parquet_causal_derived_indices,
    compute_corwin_schultz_spread,
    compute_covariance_absorption_ratio,
    compute_crypto_daily_causal_derived_indices,
    compute_fast_mean_pairwise_corr,
    compute_fisher_real_rate,
    compute_loo_return_and_vol_1d,
    compute_mahalanobis_turbulence,
    compute_market_breadth,
    compute_panel_causal_derived_indices,
    compute_pit_macro_composites,
    compute_pit_release_innovation_shocks,
    compute_revised_proxy_macro_supplement,
    compute_rmt_and_absorption,
    compute_rough_vol_hurst,
    compute_same_vintage_pit_yoy,
    compute_session_loo_sufficient_stats,
    compute_volatility_suite,
    compute_vrp_and_vol_term_structure,
    neumaier_sum_1d,
    qis_covariance_fp64,
    qis_shrink_eigenvalues_fp64,
    reconstruct_asset_loo_from_sufficient_stats,
    yang_zhang_k,
)
from mars_titan.v15.data_pipeline.causal_intraday_prefix import (
    TRAJ_CAUSAL_FEATURES_8,
    build_causal_intraday_traj_v3,
    build_causal_intraday_traj_v15_8ch,
    build_trailing_tod_volume_profile,
    run_gate_a_positive_control_detector,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import (
    MUTABLE_OUTCOME_COLUMNS,
    EastmoneyLeakageError,
    assert_no_lookahead_columns,
    sanitize_eastmoney_dataframe,
)
from mars_titan.v15.data_pipeline.public_harvesters import (
    SEAL_DATE_ISO,
    SEAL_TS_NS,
    VIX1D_LIVE_INCEPTION_ISO,
    ChecksumMismatchError,
    SealViolationError,
    _parse_shiller_date_float,
    assert_mode_a_sealed,
    build_alfred_vintage_schedule,
    compute_shiller_cape_avail_date,
    harvest_alfred_pit_vintages,
    is_challenge_page,
    parse_cboe_csv,
    run_all_public_harvesters,
    sha256_bytes,
    sha256_file,
    split_mode_a_mode_b,
    us_session_open_utc_ns,
    verify_binance_zip_checksum,
)
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    CausalNewsEventV15,
    EventScope,
    TimestampPrecision,
    assign_causal_session_index_v15,
    check_gate_qm4_causality,
    classify_event_scope,
    compute_event_asset_uid,
    compute_quantmind_causal_v15_csr,
    filter_and_quarantine_events_causal,
    fit_quantmind_v15_asinh_scaler,
    summarize_saturation_stats,
)

REAL_CLEAN_LAYER = Path("/home/gpic/.local/state/mars-titan/v15_clean_data_layer")


def _ts_ns(iso_utc: str) -> int:
    return int(dt.datetime.fromisoformat(iso_utc.replace("Z", "+00:00")).timestamp() * 1e9)


def _simulate_fbm_cholesky(n: int, hurst: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Cholesky fractional Brownian motion path of length ``n`` in FP64."""
    idx = np.arange(1, n + 1, dtype=np.float64)
    t_i = idx[:, None]
    t_j = idx[None, :]
    h2 = 2.0 * hurst
    cov = 0.5 * (t_i**h2 + t_j**h2 - np.abs(t_i - t_j) ** h2)
    cov += 1e-12 * np.eye(n)
    chol = np.linalg.cholesky(cov)
    return chol @ rng.standard_normal(n)


# ---------------------------------------------------------------------------
# 1. Gate A Positive-Control Intraday Afternoon-Volume Leak Detector
# ---------------------------------------------------------------------------


def test_gate_a_positive_control_intraday_prefix_and_legacy_failure() -> None:
    report = run_gate_a_positive_control_detector(build_causal_intraday_traj_v3)
    assert report.passed is True
    assert report.max_morning_abs_diff == 0.0
    assert all(v == 0.0 for v in report.per_channel_max_diff.values())
    # Positive control MUST catch the exact ~0.671956494 legacy leak on unit 13-slice fixture!
    assert report.positive_control_detected_leak is True
    assert report.legacy_positive_control_bar0_ch3_diff == pytest.approx(0.671956494, abs=1e-4)

    # Verify surgical fix in multires_10tf_vectorized_v13 passes Gate A too
    rep_v13 = run_gate_a_positive_control_detector(trajectory_slices_causal)
    assert rep_v13.passed is True and rep_v13.max_morning_abs_diff == 0.0

    # Verify legacy opt-out explicitly fails Gate A
    rep_legacy = run_gate_a_positive_control_detector(
        lambda *a: trajectory_slices(*a, causal_prefix=False)
    )
    assert rep_legacy.passed is False
    assert rep_legacy.max_morning_abs_diff > 0.65


def test_trailing_tod_volume_profile_strict_causality() -> None:
    rng = np.random.default_rng(11)
    vols = rng.uniform(100.0, 5000.0, size=(40, 13))
    tod_base = build_trailing_tod_volume_profile(vols, window=20, min_obs=3)

    # Mutate session t_cut = 25 and all future sessions by 1000x
    t_cut = 25
    vols_mut = vols.copy()
    vols_mut[t_cut:] *= 1000.0
    tod_mut = build_trailing_tod_volume_profile(vols_mut, window=20, min_obs=3)

    # Session t_cut's TOD reference MUST depend strictly on < t_cut -> 0.0 diff up to t_cut!
    np.testing.assert_array_equal(
        np.nan_to_num(tod_base[: t_cut + 1], nan=-1.0),
        np.nan_to_num(tod_mut[: t_cut + 1], nan=-1.0),
    )

    # Feed TOD profile into build_causal_intraday_traj_v3 and verify afternoon 100x shock = 0.0 diff
    counts = np.array([13], dtype=np.int64)
    o = np.linspace(50.0, 51.2, 13)
    c = o + 0.1
    h = c + 0.2
    lo = o - 0.2
    v = np.ones(13)
    vw = 0.5 * (o + c)
    tod_day = tod_base[t_cut]

    v_mut = v.copy()
    v_mut[7:] *= 100.0
    f0 = build_causal_intraday_traj_v3(13, counts, o, h, lo, c, v, vw, tod_vol_ref=tod_day)
    f1 = build_causal_intraday_traj_v3(13, counts, o, h, lo, c, v_mut, vw, tod_vol_ref=tod_day)
    assert float(np.abs(f0[:7] - f1[:7]).max()) == 0.0


# ---------------------------------------------------------------------------
# 2. Leave-One-Out (ex-i) 0.000e+00 Self-Leakage & Conservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_assets", [200, 1024])
def test_loo_zero_self_leakage_and_weighted_conservation(n_assets: int) -> None:
    rng = np.random.default_rng(42 + n_assets)
    r = rng.normal(0.001, 0.02, size=n_assets)
    w = rng.lognormal(mean=10.0, sigma=1.5, size=n_assets)
    valid = np.ones(n_assets, dtype=bool)

    # Dominant-weight stress test (asset 0 holds 99% of total weight, like BTC!)
    w[0] = 99.0 * float(w[1:].sum())

    f_ret, f_vol, status = compute_loo_return_and_vol_1d(r, w, valid, min_peers=5)
    assert np.all(status == ERA_OBSERVED)

    # Exact weighted conservation identity: sum_i w_i * (W - w_i) * (r_i - f^{(-i)}) == 0
    w_tot = neumaier_sum_1d(w)
    cons_err = abs(neumaier_sum_1d(w * (w_tot - w) * (r - f_ret))) / (w_tot * w_tot)
    assert cons_err < 1e-12

    # Shock asset 0 (dominant) and asset 77 by +1e6 -> BIT-EXACT 0.000e+00 change in their own LOO!
    for target_i in (0, 77, n_assets - 1):
        r_shock = r.copy()
        r_shock[target_i] += 1e6
        f_ret_s, f_vol_s, _ = compute_loo_return_and_vol_1d(r_shock, w, valid, min_peers=5)
        assert abs(f_ret_s[target_i] - f_ret[target_i]) == 0.0
        assert abs(f_vol_s[target_i] - f_vol[target_i]) == 0.0

    # Sector-grouped LOO isolation: shocking sector 1 never moves sector 0; tiny sector -> STALE_PIT
    groups = np.zeros(n_assets, dtype=np.int64)
    groups[100 : n_assets - 4] = 1
    groups[n_assets - 4 :] = 2  # strictly 4 assets (< min_peers+1) -> PRESENCE_STALE_PIT (0)
    fg0, vg0, stg0 = compute_loo_return_and_vol_1d(r, w, valid, group_ids=groups, min_peers=5)
    assert np.all(stg0[n_assets - 4 :] == PRESENCE_STALE_PIT)
    assert np.all(np.isnan(fg0[n_assets - 4 :]))
    r_g1 = r.copy()
    r_g1[100 : n_assets - 4] += 50.0
    fg1, vg1, _ = compute_loo_return_and_vol_1d(r_g1, w, valid, group_ids=groups, min_peers=5)
    assert float(np.abs(fg1[:100] - fg0[:100]).max()) == 0.0
    assert float(np.abs(vg1[:100] - vg0[:100]).max()) == 0.0


# ---------------------------------------------------------------------------
# 3. Corwin-Schultz, Abdi-Ranaldo, Amihud & Breadth 0.000e+00 Future-Invariance
# ---------------------------------------------------------------------------


def test_corwin_schultz_abdi_ranaldo_amihud_breadth_zero_future_leak() -> None:
    rng = np.random.default_rng(7)
    t_len, n_assets = 90, 12
    t_cut = 55

    log_ret = rng.normal(0.0003, 0.015, size=(t_len, n_assets))
    close = 50.0 * np.exp(np.cumsum(log_ret, axis=0))
    gap = np.exp(rng.normal(0.0, 0.004, size=(t_len - 1, n_assets)))
    open_p = np.vstack([close[:1], close[:-1] * gap])
    hi_jit = np.exp(np.abs(rng.normal(0.0, 0.012, size=(t_len, n_assets))))
    lo_jit = np.exp(-np.abs(rng.normal(0.0, 0.012, size=(t_len, n_assets))))
    high = np.maximum(open_p, close) * hi_jit
    low = np.minimum(open_p, close) * lo_jit
    vol = rng.uniform(1e5, 5e6, size=(t_len, n_assets))
    dvol = vol * close
    ret = np.vstack([np.full((1, n_assets), np.nan), close[1:] / close[:-1] - 1.0])
    traded = np.ones((t_len, n_assets), dtype=bool)

    # Inject a CN limit-lock bar (H == L) at (20, 0) and zero volume at (25, 1)
    high[20, 0] = low[20, 0] = close[20, 0]
    vol[25, 1] = 0.0

    # Mutate all bars strictly AFTER t_cut by 100x!
    h_mut, l_mut, c_mut, v_mut = high.copy(), low.copy(), close.copy(), vol.copy()
    dv_mut, r_mut = dvol.copy(), ret.copy()
    h_mut[t_cut + 1 :] *= 100.0
    l_mut[t_cut + 1 :] *= 100.0
    c_mut[t_cut + 1 :] *= 100.0
    v_mut[t_cut + 1 :] *= 100.0
    dv_mut[t_cut + 1 :] *= 100.0
    r_mut[t_cut + 1 :] *= 10.0

    # Corwin-Schultz
    cs0 = compute_corwin_schultz_spread(high, low, close, traded_mask=traded, volume=vol, window=21)
    cs1 = compute_corwin_schultz_spread(
        h_mut, l_mut, c_mut, traded_mask=traded, volume=v_mut, window=21
    )
    assert cs0["pair_status"][20, 0] == PRESENCE_STALE_PIT
    assert cs0["pair_status"][25, 1] == PRESENCE_STALE_PIT
    assert cs0["pair_absent_reason"][20, 0] == DEGENERATE_OR_HALTED
    assert cs0["pair_absent_reason"][25, 1] == DEGENERATE_OR_HALTED
    np.testing.assert_array_equal(
        np.nan_to_num(cs0["spread_rolling"][: t_cut + 1], nan=-999.0),
        np.nan_to_num(cs1["spread_rolling"][: t_cut + 1], nan=-999.0),
    )

    # Overflow-free 2*tanh(a/2) vs 2*(exp(a)-1)/(1+exp(a)) parity < 1e-15
    alphas = cs0["alpha_pair"][np.isfinite(cs0["alpha_pair"])]
    pos_a = alphas[alphas > 0.0]
    if pos_a.size > 0:
        lhs = 2.0 * np.tanh(0.5 * pos_a)
        rhs = 2.0 * (np.exp(pos_a) - 1.0) / (1.0 + np.exp(pos_a))
        assert float(np.max(np.abs(lhs - rhs))) < 1e-15

    # Abdi-Ranaldo (strictly causal (t-1, t) anchor!)
    ar0 = compute_abdi_ranaldo_spread(high, low, close, traded_mask=traded, volume=vol, window=21)
    ar1 = compute_abdi_ranaldo_spread(
        h_mut, l_mut, c_mut, traded_mask=traded, volume=v_mut, window=21
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ar0["ar_2d_mean"][: t_cut + 1], nan=-999.0),
        np.nan_to_num(ar1["ar_2d_mean"][: t_cut + 1], nan=-999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ar0["ar_pooled"][: t_cut + 1], nan=-999.0),
        np.nan_to_num(ar1["ar_pooled"][: t_cut + 1], nan=-999.0),
    )

    # Amihud
    am0 = compute_amihud_illiquidity(ret, dvol, traded, window=21)
    am1 = compute_amihud_illiquidity(r_mut, dv_mut, traded, window=21)
    np.testing.assert_array_equal(
        np.nan_to_num(am0["log_amihud"][: t_cut + 1], nan=-999.0),
        np.nan_to_num(am1["log_amihud"][: t_cut + 1], nan=-999.0),
    )

    # Market Breadth
    br0 = compute_market_breadth(ret, close, traded, ma_windows=(10, 20), nhnl_window=30)
    br1 = compute_market_breadth(r_mut, c_mut, traded, ma_windows=(10, 20), nhnl_window=30)
    for col in br0.columns:
        np.testing.assert_array_equal(
            np.nan_to_num(br0[col].to_numpy()[: t_cut + 1], nan=-999.0),
            np.nan_to_num(br1[col].to_numpy()[: t_cut + 1], nan=-999.0),
        )


# ---------------------------------------------------------------------------
# 4. RMT, Fast Pairwise Corr, Turbulence, Vol Suite, Hurst, VRP & Gate_DM_6
# ---------------------------------------------------------------------------


def test_rmt_fast_corr_turbulence_vol_hurst_vrp_accuracy() -> None:
    rng = np.random.default_rng(42)

    # A. Exact O(P * T_w) pairwise correlation vs brute-force np.corrcoef (ddof=0 & ddof=1)
    t_w, p = 120, 60
    fac = rng.normal(0.0, 0.015, size=(t_w, 1))
    rets = 0.8 * fac + rng.normal(0.0, 0.015, size=(t_w, p))
    cmat = np.corrcoef(rets, rowvar=False)
    exact_rho = float((np.sum(cmat) - p) / (p * (p - 1)))
    assert abs(compute_fast_mean_pairwise_corr(rets, ddof=0) - exact_rho) < 1e-13
    assert abs(compute_fast_mean_pairwise_corr(rets, ddof=1) - exact_rho) < 1e-13

    # B. Dual Gram RMT (P > T_w) matches direct C = (Z^T Z)/T_w nonzero eigenvalues < 1e-12
    fac_wide = rng.normal(0.0, 0.02, size=(50, 1))
    rets_wide = 0.9 * fac_wide + rng.normal(0.0, 0.01, size=(50, 120))
    rmt_res = compute_rmt_and_absorption(rets_wide, top_k_frac=0.20)
    z = (rets_wide - rets_wide.mean(axis=0)) / rets_wide.std(axis=0)
    direct_eigs = np.sort(np.linalg.eigvalsh((z.T @ z) / 50.0))[::-1]
    assert abs(rmt_res["lambda_1"] - float(direct_eigs[0])) < 1e-12
    assert rmt_res["lambda_1"] > rmt_res["mp_edge_raw"]
    assert 0.0 < rmt_res["absorption_ratio_k1"] <= rmt_res["absorption_ratio_k20"] <= 1.0

    # C. Strictly lagged Mahalanobis Turbulence: E[d_t] ~ 1 & zero future leak
    port = rng.normal(0.0, 0.01, size=(320, 8))
    d0, dl0 = compute_mahalanobis_turbulence(port, window=126, min_obs=63)
    port_mut = port.copy()
    port_mut[251:] *= 50.0
    d1, dl1 = compute_mahalanobis_turbulence(port_mut, window=126, min_obs=63)
    np.testing.assert_array_equal(
        np.nan_to_num(d0[:251], nan=-1.0), np.nan_to_num(d1[:251], nan=-1.0)
    )
    assert 0.7 < float(np.nanmean(d0)) < 1.35
    assert np.all(np.isfinite(dl0[126:]))

    # D. Yang-Zhang exact k(W) constants & PK/GK/RS non-negativity
    assert yang_zhang_k(5) == pytest.approx(0.1197183099, abs=1e-9)
    assert yang_zhang_k(21) == pytest.approx(0.1393442623, abs=1e-9)
    assert yang_zhang_k(63) == pytest.approx(0.1433233614, abs=1e-9)
    assert yang_zhang_k(252) == pytest.approx(0.1448060542, abs=1e-9)

    c_1d = 100.0 * np.exp(np.cumsum(rng.normal(0.001, 0.012, size=100)))
    o_1d = np.concatenate([[c_1d[0]], c_1d[:-1] * np.exp(rng.normal(0.0, 0.004, size=99))])
    h_1d = np.maximum(o_1d, c_1d) * np.exp(np.abs(rng.normal(0.0, 0.008, size=100)))
    l_1d = np.minimum(o_1d, c_1d) * np.exp(-np.abs(rng.normal(0.0, 0.008, size=100)))
    vs = compute_volatility_suite(o_1d, h_1d, l_1d, c_1d, window=21)
    for k in ("pk_var", "gk_var", "rs_var", "yz_var"):
        vals = vs[k][np.isfinite(vs[k])]
        assert vals.size > 60 and float(vals.min()) >= 0.0

    # E. Rough-Vol Hurst recovery on exact Cholesky fBm (H=0.10 rough vs H=0.50 Brownian)
    h_rough_ests = []
    h_brown_ests = []
    for s in range(8):
        r_gen = np.random.default_rng(100 + s)
        p_rough = _simulate_fbm_cholesky(512, 0.10, r_gen)
        p_brown = _simulate_fbm_cholesky(512, 0.50, r_gen)
        hr = compute_rough_vol_hurst(p_rough, window=512, already_log=True)["hurst_q2"][-1]
        hb = compute_rough_vol_hurst(p_brown, window=512, already_log=True)["hurst_q2"][-1]
        h_rough_ests.append(hr)
        h_brown_ests.append(hb)
    assert abs(float(np.mean(h_rough_ests)) - 0.10) < 0.05
    assert abs(float(np.mean(h_brown_ests)) - 0.50) < 0.05

    # F. VRP exact matched variance units & VIX term-structure era mask
    vix = np.array([20.0, 25.0, 15.0])
    rv = np.array([0.15, 0.20, 0.10])
    vix1d = np.array([np.nan, np.nan, 12.0])
    vix9d = np.array([18.0, 22.0, 14.0])
    vrp_df = compute_vrp_and_vol_term_structure(vix, rv, vix1d=vix1d, vix9d=vix9d)
    assert vrp_df["vrp"].iloc[0] == pytest.approx(0.04 - 0.0225, abs=1e-12)
    assert int(vrp_df["vix_ts_9d_1d_status"].iloc[0]) == ERA_ABSENT
    assert int(vrp_df["vix_ts_9d_1d_status"].iloc[2]) == ERA_OBSERVED


def test_gate_dm6_same_vintage_cpi_rebasing_and_revision_shock_causality() -> None:
    """Gate_DM_6: 0.5x CPI index rebasing produces 0.0 jump; revision shock never leaks early."""
    # Construct 3 monthly vintages with 2% exact annual inflation; vintage 2 rebases CPI by 0.5x
    # AND revises 2023-01 upward by +1%!
    months = [f"2022-{m:02d}-01" for m in range(1, 13)] + [
        "2023-01-01",
        "2023-02-01",
        "2023-03-01",
    ]
    base_vals = [100.0 * (1.02 ** (i / 12.0)) for i in range(len(months))]

    rows = []
    # Vintage 1 (avail 2023-02-15): knows through 2023-01
    v1_ts = _ts_ns("2023-02-15T14:00:00Z")
    for od, val in zip(months[:13], base_vals[:13], strict=True):
        rows.append(
            {
                "avail_ts_ns": v1_ts,
                "vintage_date": "2023-02-15",
                "obs_date": od,
                "value": val,
                "is_strict_pit_eligible": True,
                "vintage_provenance": "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1",
            }
        )

    # Vintage 2 (avail 2023-03-15): knows through 2023-02, REBASED BY 0.5x!
    v2_ts = _ts_ns("2023-03-15T14:00:00Z")
    for od, val in zip(months[:14], base_vals[:14], strict=True):
        rows.append(
            {
                "avail_ts_ns": v2_ts,
                "vintage_date": "2023-03-15",
                "obs_date": od,
                "value": 0.5 * val,
                "is_strict_pit_eligible": True,
                "vintage_provenance": "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1",
            }
        )

    # Vintage 3 (avail 2023-04-15): knows through 2023-03, revises 2023-02 by +1.0%
    v3_ts = _ts_ns("2023-04-15T14:00:00Z")
    for i, (od, val) in enumerate(zip(months[:15], base_vals[:15], strict=True)):
        v_adj = 0.5 * val * (1.01 if i == 13 else 1.0)
        rows.append(
            {
                "avail_ts_ns": v3_ts,
                "vintage_date": "2023-04-15",
                "obs_date": od,
                "value": v_adj,
                "is_strict_pit_eligible": True,
                "vintage_provenance": "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1",
            }
        )

    vdf = pd.DataFrame(rows)
    dec_ts = np.array(
        [
            _ts_ns("2023-02-14T21:00:00Z"),  # before v1
            _ts_ns("2023-02-20T21:00:00Z"),  # sees v1
            _ts_ns("2023-03-20T21:00:00Z"),  # sees v2 (0.5x rebased!)
            _ts_ns("2023-04-14T21:00:00Z"),  # day BEFORE v3 revision
            _ts_ns("2023-04-16T21:00:00Z"),  # day AFTER v3 revision
        ],
        dtype=np.int64,
    )

    yoy, _ = compute_same_vintage_pit_yoy(vdf, dec_ts)
    assert np.isnan(yoy[0])
    # Exact 2.000000% both before AND after the 0.5x rebasing -> 0.0 jump!
    assert abs(yoy[1] - 2.0) < 1e-12
    assert abs(yoy[2] - 2.0) < 1e-12
    assert abs(yoy[2] - yoy[1]) < 1e-14

    # Revision shock test: v3 revision (+1% on 2023-02) MUST NOT appear on 2023-04-14!
    sh = compute_pit_release_innovation_shocks(vdf, dec_ts, is_rate_level=False)
    assert np.isnan(sh["revision_delta_raw"].iloc[0])
    assert sh["revision_delta_raw"].iloc[3] != pytest.approx(math.log(1.01), abs=1e-4)
    assert sh["revision_delta_raw"].iloc[4] == pytest.approx(math.log(1.01), abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Shiller +4M (>= 120d) PIT Lag, Checksums & Challenge Detection
# ---------------------------------------------------------------------------


def test_shiller_pit_4m_lag_and_harvester_guards() -> None:
    # Shiller float date parsing: 1871.1 == Oct (10), 1871.01 == Jan (1)
    assert _parse_shiller_date_float(1871.01) == (1871, 1)
    assert _parse_shiller_date_float(1871.1) == (1871, 10)
    assert _parse_shiller_date_float(2023.12) == (2023, 12)

    # Every single month across leap & non-leap years MUST satisfy >= 120d from MONTH-END (P0-7)!
    import calendar

    for yr in (2020, 2021, 2023, 2024):
        for mo in range(1, 13):
            av = compute_shiller_cape_avail_date(yr, mo, lag_months=4)
            month_end = dt.date(yr, mo, calendar.monthrange(yr, mo)[1])
            assert (av - month_end).days >= SHILLER_CAPE_MIN_PIT_LAG_DAYS
    assert compute_shiller_cape_avail_date(2023, 8, lag_months=4) == dt.date(2023, 12, 29)
    assert compute_shiller_cape_avail_date(2023, 9, lag_months=4) == dt.date(2024, 1, 28)

    with pytest.raises(ValueError, match=">= 4"):
        compute_shiller_cape_avail_date(2023, 1, lag_months=1)

    # 5A-P1-3: CenturyTapeConfig keeps exact V14 default lag (1M), while v15_strict_pit() enforces
    # >= 4M (120d) & strict PIT exclusion!
    cfg_default = CenturyTapeConfig()
    assert cfg_default.shiller_cape_pit_lag_months == 1
    cfg_v15 = CenturyTapeConfig.v15_strict_pit()
    assert cfg_v15.shiller_cape_pit_lag_months == 4
    assert cfg_v15.include_revised_shiller_proxy is False
    cfg_ref = CenturyTapeConfig.reference()
    assert cfg_ref.shiller_cape_pit_lag_months == 1

    months_s = pd.Series([f"2023-{m:02d}" for m in range(1, 13)])
    av_s = shiller_cape_availability_dates(months_s, lag_months=4)
    month_ends_s = pd.to_datetime(months_s + "-01") + pd.offsets.MonthEnd(0)
    assert int((av_s - month_ends_s).dt.days.min()) >= 120
    assert av_s.iloc[7].strftime("%Y-%m-%d") == "2023-12-29"  # Aug 2023 -> Dec 29
    assert av_s.iloc[8].strftime("%Y-%m-%d") == "2024-01-28"  # Sep 2023 -> Jan 28 (post-seal!)

    # Mode A / Mode B split seal check
    df_mix = pd.DataFrame(
        {
            "obs_date": ["2023-08-01", "2023-09-01", "2024-01-01"],
            "avail_date": ["2023-12-01", "2024-01-01", "2024-05-01"],
            "obs_ts_ns": [
                _ts_ns("2023-08-01T00:00:00Z"),
                _ts_ns("2023-09-01T00:00:00Z"),
                _ts_ns("2024-01-01T00:00:00Z"),
            ],
            "avail_ts_ns": [
                _ts_ns("2023-12-01T00:00:00Z"),
                SEAL_TS_NS,
                _ts_ns("2024-05-01T00:00:00Z"),
            ],
            "value": [30.0, 31.0, 32.0],
        }
    )
    df_a, df_b = split_mode_a_mode_b(df_mix)
    assert len(df_a) == 1 and df_a["obs_date"].iloc[0] == "2023-08-01"
    assert len(df_b) == 2
    with pytest.raises(SealViolationError):
        assert_mode_a_sealed(df_mix)

    # Binance .CHECKSUM verification
    payload = b"real-binance-zip-bytes"
    good_chk = f"{sha256_bytes(payload)}  BTCUSDT-1d-2023-12.zip\n".encode()
    assert verify_binance_zip_checksum(payload, good_chk, "test") == sha256_bytes(payload)
    with pytest.raises(ChecksumMismatchError):
        verify_binance_zip_checksum(payload + b"!", good_chk, "test")

    # Anti-CAPTCHA / Cloudflare fail-closed detection
    cf_html = b"<!DOCTYPE html><html><body>Just a moment... cf-chl-opt</body></html>"
    assert is_challenge_page(cf_html)
    assert not is_challenge_page(b"observation_date,DGS10\n2023-01-03,3.79\n")


# ---------------------------------------------------------------------------
# 6. QuantMind V15 Anti-Flood Preservation, Gate_QM_4 & Anti-Saturation
# ---------------------------------------------------------------------------


def test_quantmind_v15_antiflood_preserves_primaries_and_gate_qm4() -> None:
    # A. Gate_QM_4 dual pub_ts_ns + arrival_ts_ns witness (Pass #5 counterexample!)
    ev_late_arr = CausalNewsEventV15(
        source="us_sec_8k",
        event_id="8k_late",
        headline="Material agreement filed",
        pub_ts_ns=_ts_ns("2023-12-12T09:59:00Z"),
        arrival_ts_ns=_ts_ns("2023-12-12T10:05:00Z"),
        market="US",
        ticker="AAPL",
        is_filing=True,
    )
    ok_1000, reason_1000 = check_gate_qm4_causality(ev_late_arr, _ts_ns("2023-12-12T10:00:00Z"))
    assert not ok_1000 and reason_1000 == "arrival_after_cutoff"
    ok_1006, _ = check_gate_qm4_causality(ev_late_arr, _ts_ns("2023-12-12T10:06:00Z"))
    assert ok_1006

    # Mode A seal rejects arrival >= 2024 even when pub < 2024
    ev_seal_arr = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="bz_seal",
        headline="Year end note",
        pub_ts_ns=_ts_ns("2023-12-31T23:55:00Z"),
        arrival_ts_ns=_ts_ns("2024-01-01T00:02:00Z"),
        market="US",
        ticker="AAPL",
    )
    ok_seal, r_seal = check_gate_qm4_causality(ev_seal_arr, _ts_ns("2024-01-02T00:00:00Z"))
    assert not ok_seal and r_seal == "arrival_violates_modeA_seal"

    # B. Source-scoped anti-flood quarantine (FNSPID flood MUST NOT wipe Benzinga/8-K/earnings!)
    base_t = _ts_ns("2023-12-18T14:00:00Z")
    events: list[CausalNewsEventV15] = []
    # 150 noisy FNSPID/FinMultiTime flood events on BPYPO with distinct vocabulary so
    # both SimHash dedup AND per-source burst quarantine (>50 cap) are exercised!
    vocab = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "omega",
        "copper",
        "solar",
        "freight",
        "tariff",
        "yield",
        "credit",
        "retail",
        "timber",
        "energy",
        "cloud",
        "chip",
    ]
    for i in range(150):
        w1 = vocab[i % len(vocab)]
        w2 = vocab[(i * 7 + 3) % len(vocab)]
        w3 = vocab[(i * 11 + 5) % len(vocab)]
        # First 110 have distinct token profiles (trigger rate-cap quarantine);
        # remaining 40 repeat near-duplicate template (trigger SimHash lineage dedup!)
        if i < 110:
            hl_txt = f"{w1} {w2} {w3} sector digest dispatch code{i:03d} report{i * 3:04d}"
        else:
            hl_txt = f"Generic macro stock market update alert #{i}"
        events.append(
            CausalNewsEventV15(
                source="us_fnspid" if i < 110 else "us_finmultitime_hl",
                event_id=f"flood_{i}",
                headline=hl_txt,
                pub_ts_ns=base_t + i * 1_000_000_000,
                arrival_ts_ns=base_t + i * 1_000_000_000,
                market="US",
                ticker="BPYPO",
            )
        )
    # Generic cross-ticker fan-out headline hitting 7 distinct non-capped tickers (> 5)
    for idx, tk in enumerate(("BHFAL", "PMAY", "ACGLO", "HVTA", "BHA", "AAPL", "MSFT")):
        events.append(
            CausalNewsEventV15(
                source="us_fnspid",
                event_id=f"fanout_{idx}",
                headline="Market Wrap: S&P 500 closes mixed ahead of Fed minutes",
                pub_ts_ns=base_t + (200 + idx) * 1_000_000_000,
                arrival_ts_ns=base_t + (200 + idx) * 1_000_000_000,
                market="US",
                ticker=tk,
            )
        )
    # Protected primary events on the EXACT same flooded (BPYPO, 2023-12-18) cell!
    prim_bz = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="bz_1",
        headline="BPYPO announces quarterly distribution",
        pub_ts_ns=base_t + 50_000_000_000,
        arrival_ts_ns=base_t + 50_000_000_000,
        market="US",
        ticker="BPYPO",
    )
    prim_8k = CausalNewsEventV15(
        source="us_sec_8k",
        event_id="sec8k_1",
        accession_id="0001234567-23-000111",
        headline="Item 2.02 results of operations",
        pub_ts_ns=base_t + 60_000_000_000,
        arrival_ts_ns=base_t + 60_000_000_000,
        market="US",
        ticker="BPYPO",
        is_filing=True,
    )
    prim_8k_amend = CausalNewsEventV15(
        source="us_sec_8k",
        event_id="sec8k_2",
        accession_id="0001234567-23-000112",
        headline="Item 2.02 results of operations",  # Distinct accession -> MUST KEEP!
        pub_ts_ns=base_t + 70_000_000_000,
        arrival_ts_ns=base_t + 70_000_000_000,
        market="US",
        ticker="BPYPO",
        is_filing=True,
    )
    prim_earn = CausalNewsEventV15(
        source="us_earnings_calls_v14",
        event_id="earn_1",
        accession_id="earn_q4_2023",
        headline="BPYPO beats quarterly earnings estimate",
        pub_ts_ns=base_t + 80_000_000_000,
        arrival_ts_ns=base_t + 80_000_000_000,
        market="US",
        ticker="BPYPO",
    )
    events.extend([prim_bz, prim_8k, prim_8k_amend, prim_earn])

    qres = filter_and_quarantine_events_causal(
        events, max_fanout_tickers=5, scraper_cap_per_ticker_24h=50
    )
    accepted_ids = {e.event_id for e in qres.accepted_events}
    # ALL 4 protected primary events MUST survive intact!
    assert {"bz_1", "sec8k_1", "sec8k_2", "earn_1"} <= accepted_ids
    # Excess scraper flood + >5 fanout tickers quarantined (0 flood_dropped!)
    assert qres.accounting["n_events_flood_dropped"] == 0
    assert qres.accounting["n_quarantined"] >= 50
    assert (
        qres.accounting["n_primaries_kept"]
        + qres.accounting["n_emitted_news"]
        + qres.accounting["n_dedup_with_lineage"]
        + qres.accounting["n_quarantined"]
        + qres.accounting["n_rejected_causality"]
        == qres.accounting["n_in"]
    )
    # Causal intra-session invariance: 6th & 7th fanout tickers quarantined, first 5 unaffected!
    assert "fanout_0" in accepted_ids and "fanout_4" in accepted_ids
    assert "fanout_5" not in accepted_ids and "fanout_6" not in accepted_ids

    # C. Verify surgical bugfix in legacy quantmind_v2_v14.compute_quantmind_v2_csr!
    days = pd.bdate_range("2023-12-01", "2023-12-29")
    epochs = np.array([(d.date() - dt.date(1970, 1, 1)).days for d in days], dtype=np.int64)
    ts_us = int(dt.datetime(2023, 12, 18, 15, 0, tzinfo=dt.UTC).timestamp() * 1e6)
    v14_evs = [
        NewsEventV2("us_fnspid", f"f{i}", ts_us + i, f"Noise flood item {i}", "BPYPO")
        for i in range(130)
    ] + [
        NewsEventV2("us_news_benzinga", "bz", ts_us + 500, "BPYPO beats earnings upgrade", "BPYPO"),
        NewsEventV2("us_sec_8k", "k8", ts_us + 600, "Item 2.02 results", "BPYPO", is_filing=True),
    ]
    csr_v14_fixed = compute_quantmind_v2_csr(
        v14_evs,
        session_epochs=epochs,
        tickers=["BPYPO", "AAPL"],
        market="US",
        max_events_per_ticker_day=100,
        source_scoped_flood_quarantine=True,
        emit_dual_mask=True,
        use_asinh_compression=True,
    )
    assert csr_v14_fixed.stats["n_events_flood_dropped"] == 0
    assert csr_v14_fixed.stats["n_primaries_preserved_in_flood"] == 2
    assert csr_v14_fixed.stats["n_events_quarantined"] == 30
    assert csr_v14_fixed.mask.shape == (csr_v14_fixed.features.shape[0], 2)
    assert csr_v14_fixed.features.shape[0] > 0


def test_quantmind_v15_mask2_asinh_eliminates_iqr_collapse_saturation() -> None:
    """Prove mask_shape=[2] + asinh kills >40% |z|>=8 saturation caused by 0.5**21 carry tails."""
    days = pd.bdate_range("2023-01-03", "2023-12-29")
    epochs = np.array([(d.date() - dt.date(1970, 1, 1)).days for d in days], dtype=np.int64)
    tickers = [f"STK{i:02d}" for i in range(15)]

    rng = np.random.default_rng(123)
    events: list[CausalNewsEventV15] = []
    headlines = [
        "Company beats quarterly earnings and raises guidance",
        "Shares plunge after profit warning and lawsuit",
        "Merger announced with strategic partner",
        "Regulator opens probe into pricing practices",
    ]
    # Sparse events (~1 every 25 sessions per ticker) -> ~90% of CSR rows are carry-only decay!
    for i, tk in enumerate(tickers):
        for s_idx in range(2, len(days) - 25, 25):
            d = days[s_idx].date()
            ts = int(dt.datetime(d.year, d.month, d.day, 15, 0, tzinfo=dt.UTC).timestamp() * 1e9)
            hl = headlines[(i + s_idx) % len(headlines)]
            events.append(
                CausalNewsEventV15(
                    source="us_news_benzinga",
                    event_id=f"ev_{i}_{s_idx}",
                    headline=hl,
                    pub_ts_ns=ts,
                    arrival_ts_ns=ts,
                    market="US",
                    ticker=tk,
                    sentiment_hint=float(rng.choice([-0.9, -0.6, 0.6, 0.9])),
                )
            )

    csr, _ = compute_quantmind_causal_v15_csr(
        events, session_epochs=epochs, tickers=tickers, market="US", decay_carry_sessions=21
    )
    assert csr.mask.shape == (csr.features.shape[0], 2)
    assert csr.stats["n_carry_only_rows"] > 5 * csr.stats["n_event_day_rows"]

    # Legacy mask=[1] naive IQR on ch19 (qm_decay_sentiment_1d) collapses due to 0.5**21 tails!
    ch19 = csr.features[:, 19].astype(np.float64)
    q25, q50, q75 = np.quantile(ch19, [0.25, 0.50, 0.75])
    legacy_iqr_scale = max((q75 - q25) / 1.34898, 1e-12)
    legacy_z = (ch19 - q50) / legacy_iqr_scale
    legacy_sat_rate = float(np.mean(np.abs(legacy_z) >= 8.0))
    assert legacy_sat_rate > 0.25  # Reproduces the exact 23.77%-47.70% collapse!

    # V15 mask_shape=[2] active-only IQR + asinh kills saturation cleanly!
    scaler = fit_quantmind_v15_asinh_scaler(csr.features, csr.mask, scale_min=0.05)
    z_v15 = scaler.transform(csr.features, csr.mask)
    sat = summarize_saturation_stats(z_v15, csr.mask)
    assert sat["ch19_saturation_rate"] < 0.005
    assert sat["max_channel_saturation_rate"] < 0.005
    assert sat["per_channel_active_iqr"]["qm_decay_sentiment_1d"] >= 0.25


# ---------------------------------------------------------------------------
# 7. Eastmoney Hard Column Allowlist & Denylist Stripping
# ---------------------------------------------------------------------------


def test_eastmoney_allowlist_strips_future_columns_and_seals_mode_a() -> None:
    df_div = pd.DataFrame(
        {
            "SECUCODE": ["000001.SZ", "000002.SZ"],
            "NOTICE_DATE": ["2023-03-15", "2024-03-20"],
            "PLAN_NOTICE_DATE": ["2023-03-15", "2024-03-20"],
            "EX_DIVIDEND_DATE": ["2023-05-10", "2024-05-12"],
            "PRETAX_BONUS_RMB": [2.85, 3.10],
            "D10_CLOSE_ADJCHRATE": [-6.28, 4.12],
            "BD10_CLOSE_ADJCHRATE": [-5.82, 1.05],
            "D30_CLOSE_ADJCHRATE": [-17.38, 9.40],
            "EX_DIVIDEND_DAYS": [12996, 900],
            "UNKNOWN_EXTRA_COL": [1, 2],
        }
    )
    with pytest.raises(EastmoneyLeakageError):
        assert_no_lookahead_columns(df_div.columns, table_kind="dividends")

    clean_a, rep_a = sanitize_eastmoney_dataframe(df_div, "dividends", mode="modeA_pre2024")
    assert len(clean_a) == 1
    assert clean_a["SECUCODE"].iloc[0] == "000001.SZ"
    assert set(rep_a.stripped_denylisted) == {
        "D10_CLOSE_ADJCHRATE",
        "BD10_CLOSE_ADJCHRATE",
        "D30_CLOSE_ADJCHRATE",
        "EX_DIVIDEND_DAYS",
    }
    assert rep_a.stripped_non_allowlisted == ("UNKNOWN_EXTRA_COL",)
    assert_no_lookahead_columns(clean_a.columns, table_kind="dividends")

    df_bb = pd.DataFrame(
        {
            "SECUCODE": ["600001.SH"],
            "DIM_DATE": ["2023-01-15"],
            "NOTICEDATE": ["2023-01-16"],
            "REPURAMOUNTLIMIT": [1e8],
            "REPURAMOUNT": [0.95e8],  # post-announcement execution outcome -> MUST strip (P1-10)!
            "REPURPROGRESS": ["004"],
            "FINISHDATE": ["2023-10-20"],
            "UPDATEDATE": ["2023-10-21"],
            "RCHANGE1DCP": [1.5],
            "RCHANGE20DC": [-6.4],
            "RCHANGE20DCP_CP": [-11.7],
            "NEWPRICE": [12.3],
        }
    )
    with pytest.raises(EastmoneyLeakageError):
        assert_no_lookahead_columns(df_bb.columns, table_kind="buybacks")
    clean_bb, rep_bb = sanitize_eastmoney_dataframe(df_bb, "buybacks", mode="modeA_pre2024")
    assert set(rep_bb.stripped_denylisted) == {
        "REPURAMOUNT",
        "REPURPROGRESS",
        "FINISHDATE",
        "UPDATEDATE",
        "RCHANGE1DCP",
        "RCHANGE20DC",
        "RCHANGE20DCP_CP",
        "NEWPRICE",
    }
    assert "REPURAMOUNTLIMIT" in clean_bb.columns
    assert "announcement_date" in clean_bb.columns and "avail_ts_ns" in clean_bb.columns
    assert_no_lookahead_columns(clean_bb.columns, table_kind="buybacks")


# ---------------------------------------------------------------------------
# 8. Real Harvested v15_clean_data_layer End-to-End Verification (Mode A Only)
# ---------------------------------------------------------------------------


def _read_recorded_sha256(sidecar: Path) -> str:
    txt = sidecar.read_text(encoding="utf-8").strip()
    digest = txt.split()[0].lower()
    assert len(digest) == 64
    return digest


@pytest.mark.skipif(
    not (REAL_CLEAN_LAYER / "audit_summary.json").is_file(),
    reason="v15_clean_data_layer not yet materialized on disk",
)
def test_real_v15_clean_data_layer_manifest_seal_and_coverage() -> None:
    audit_path = REAL_CLEAN_LAYER / "audit_summary.json"
    manifest_path = REAL_CLEAN_LAYER / "manifest_sha256.json"
    mode_a_root = REAL_CLEAN_LAYER / "modeA_pre2024"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mode_a_audit = json.loads((mode_a_root / "audit_summary.json").read_text(encoding="utf-8"))

    # 1. Fail-closed Mode A seal, disk budget, AND strict P1-7 Mode A certification isolation!
    assert audit["certification_mode"] == "modeA_pre2024_sealed_only"
    assert audit["canonical_certification_complete"] is True
    assert manifest["canonical_certification_complete"] is True
    assert audit["mode_a_seal_passed"] is True
    assert audit["mode_a_seal_violations"] == []
    assert audit["mode_b_live_enabled"] is False
    assert manifest["modeB_live_t0_enabled"] is False
    assert "modeB_live_t0" not in manifest
    assert not (REAL_CLEAN_LAYER / "modeB_live_t0").exists()
    assert "us_pit_macro_mode_b" not in mode_a_audit.get("derived_indices", {})
    assert audit["disk_budget"]["within_budget"] is True
    assert audit["disk_budget"]["total_parquet_bytes"] < int(1.2 * (1024**3))

    # 2. Verify EVERY SHA-256 hash & re-assert Mode A < 2024-01-01 seal on real parquets!
    assert len(manifest["modeA_pre2024"]["files"]) >= 30
    for rel, meta in manifest["modeA_pre2024"]["files"].items():
        fp = mode_a_root / rel
        assert fp.is_file(), f"Missing Mode A file: {fp}"
        assert sha256_file(fp) == meta["sha256"]
        df = pd.read_parquet(fp)
        assert_mode_a_sealed(df, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)

    # 3. Verify key real harvested series & provenance tags (P0-7, P0-8, P1-9)
    wb_a = pd.read_parquet(mode_a_root / "macro_wb" / "wb_gold_monthly.parquet")
    assert len(wb_a) >= 700 and str(wb_a["obs_date"].min()) <= "1960-01-01"
    assert (wb_a["vintage_provenance"] == "REVISED_HISTORICAL_PROXY").all()
    assert (~wb_a["is_strict_pit_eligible"].astype(bool)).all()

    sh_a = pd.read_parquet(mode_a_root / "macro_shiller" / "shiller_ie_data_pit4m.parquet")
    assert len(sh_a) >= 1800 and int(sh_a["pit_lag_days"].min()) >= 120
    assert str(sh_a["avail_date"].max()) < SEAL_DATE_ISO
    assert (sh_a["vintage_provenance"] == "REVISED_HISTORICAL_PROXY").all()
    assert (~sh_a["is_strict_pit_eligible"].astype(bool)).all()
    # P0-7: exact 120.000000 elapsed days from period_end_ts_ns to avail_ts_ns
    if "period_end_ts_ns" in sh_a.columns:
        elapsed_ns = sh_a["avail_ts_ns"].to_numpy(dtype=np.int64) - sh_a[
            "period_end_ts_ns"
        ].to_numpy(dtype=np.int64)
        assert int(elapsed_ns.min()) >= 120 * 86_400 * 1_000_000_000

    for sid in ("PCEPILFE", "RSXFS", "CPIAUCSL", "DGS2", "DGS10", "DHHNGSP"):
        df_s = pd.read_parquet(mode_a_root / "macro_fred" / f"{sid}.parquet")
        assert len(df_s) > 100

    # P1-9: ALFRED vintage parquets carry row-level api_release_ledger_used & vintage_cadence
    alf_cpi = pd.read_parquet(mode_a_root / "macro_alfred_pit" / "CPIAUCSL_vintages.parquet")
    assert "api_release_ledger_used" in alf_cpi.columns and not bool(
        alf_cpi["api_release_ledger_used"].any()
    )
    assert "vintage_cadence" in alf_cpi.columns
    assert "alfred_vintage_cadence_disclosure" in audit

    for sym in ("VIX", "VIX1D", "VIX9D", "VIX3M", "VVIX", "SKEW"):
        df_c = pd.read_parquet(mode_a_root / "macro_cboe" / f"{sym}.parquet")
        assert len(df_c) > 100
    vix1d_disk = pd.read_parquet(mode_a_root / "macro_cboe" / "VIX1D.parquet")
    pre_inc = vix1d_disk.loc[vix1d_disk["obs_date"] < VIX1D_LIVE_INCEPTION_ISO]
    assert len(pre_inc) > 0
    assert (pre_inc["is_backcalculated"].astype(bool)).all()
    assert (pre_inc["presence_i8"].to_numpy(dtype=np.int8) == int(EraTag.ERA_ABSENT)).all()

    # 4. Verify Eastmoney sanitized parquets strip BOTH lookahead & mutable outcomes (P1-10 -> P0)
    for kind, fname in (
        ("dividends", "em_cn_dividends_clean.parquet"),
        ("buybacks", "em_cn_buybacks_clean.parquet"),
        ("buybacks_outcome", "em_cn_buybacks_outcome_clean.parquet"),
        ("share_capital", "em_cn_share_capital_clean.parquet"),
    ):
        ep = mode_a_root / "cn_eastmoney_sanitized" / fname
        assert ep.is_file()
        cols = pq.read_schema(ep).names
        assert_no_lookahead_columns(cols, table_kind=kind)
        if kind != "buybacks_outcome":
            assert not (set(cols) & MUTABLE_OUTCOME_COLUMNS)
    # P1-10 / 5A-P0-1 real-disk check: buybacks strip SHMRSLTNOTICEDATE & >= NOTICEDATE!
    bb_disk = pd.read_parquet(
        mode_a_root / "cn_eastmoney_sanitized" / "em_cn_buybacks_clean.parquet"
    )
    assert "SHMRSLTNOTICEDATE" not in bb_disk.columns
    assert bb_disk["NOTICEDATE"].notna().all()
    notice_iso = bb_disk["NOTICEDATE"].astype(str).str.slice(0, 10)
    assert (bb_disk["announcement_date"].astype(str).str.slice(0, 10) >= notice_iso).all()
    assert (bb_disk["avail_date"].astype(str).str.slice(0, 10) > notice_iso).all()
    div_disk = pd.read_parquet(
        mode_a_root / "cn_eastmoney_sanitized" / "em_cn_dividends_clean.parquet"
    )
    assert div_disk["NOTICE_DATE"].notna().all()
    div_notice_iso = div_disk["NOTICE_DATE"].astype(str).str.slice(0, 10)
    assert (div_disk["announcement_date"].astype(str).str.slice(0, 10) >= div_notice_iso).all()
    assert (div_disk["avail_date"].astype(str).str.slice(0, 10) > div_notice_iso).all()

    # 5. Verify full-span FP64 derived indices (P0-6, P0-9, P0-10, P1-14, P1-17)
    der_a = mode_a_root / "derived_indices"
    us_cont = pd.read_parquet(der_a / "us_continuous_1926_2023_derived_indices.parquet")
    assert len(us_cont) >= 25_000
    assert str(us_cont["date"].min()) == "1926-07-01"
    assert str(us_cont["date"].max()) == "2023-12-29"
    assert "liquidity_presence_i8" in us_cont.columns
    assert "amihud_currency_basis" in us_cont.columns
    nom_mask = us_cont["amihud_currency_basis"].astype(str) == "NOMINAL_UNDEFLATED"
    if nom_mask.any():
        assert (
            us_cont.loc[nom_mask, "liquidity_presence_i8"].to_numpy(dtype=np.int8)
            != int(EraTag.FRESH)
        ).all()
    assert set(np.unique(us_cont["liquidity_presence_i8"].to_numpy(dtype=np.int8))) <= {
        int(EraTag.ERA_ABSENT),
        int(EraTag.STALE_PIT),
        int(EraTag.FRESH),
    }
    assert "loo_ew_sum_r" in us_cont.columns and "loo_ew_m2" in us_cont.columns

    cn_cont = pd.read_parquet(der_a / "cn_continuous_1990_2023_derived_indices.parquet")
    assert len(cn_cont) >= 7_700
    assert str(cn_cont["date"].max()) == "2023-12-29"

    # P0-6: CRYPTO completed daily bar 2023-12-31 becomes available at 2024-01-01T00:00:00Z -> SEAL!
    crypto_der = pd.read_parquet(der_a / "crypto_pre2024_derived_indices.parquet")
    assert len(crypto_der) >= 3_300
    assert str(crypto_der["date"].min()) == "2014-09-17"
    assert str(crypto_der["date"].max()) == "2023-12-30"
    assert str(crypto_der["avail_date"].max()) == "2023-12-31"
    assert int(crypto_der["avail_ts_ns"].max()) < SEAL_TS_NS
    assert float(crypto_der["annualization_basis"].iloc[0]) == 365.0

    # 3A-P1-2 real-disk check: ALL 7 derived parquets with absorption_ratio_cov_qis persist status!
    for der_name in (
        "us_modern_2000_2023_derived_indices.parquet",
        "us_century_1926_1999_derived_indices.parquet",
        "us_continuous_1926_2023_derived_indices.parquet",
        "cn_modern_2000_2023_derived_indices.parquet",
        "cn_century_1990_1999_derived_indices.parquet",
        "cn_continuous_1990_2023_derived_indices.parquet",
        "crypto_pre2024_derived_indices.parquet",
    ):
        dcols = set(pq.read_schema(der_a / der_name).names)
        assert "absorption_ratio_cov_qis" in dcols
        assert "absorption_ratio_cov_qis_status" in dcols
        assert "absorption_ratio_cov_presence_i8" in dcols
        assert "absorption_ratio_cov_absent_reason_u8" in dcols

    # Strict PIT macro composite excludes back-calculated VIX1D & revised-proxy WB Gold / Shiller!
    pit_macro = pd.read_parquet(der_a / "us_pit_macro_composites.parquet")
    pre_v1d = pit_macro.loc[pit_macro["date"] < VIX1D_LIVE_INCEPTION_ISO]
    assert (
        pre_v1d["vix_ts_9d_1d_presence_i8"].to_numpy(dtype=np.int8) == int(EraTag.ERA_ABSENT)
    ).all()
    assert (
        pre_v1d["vix_ts_9d_1d_absent_reason_u8"].to_numpy(dtype=np.uint8)
        == int(LabelAbsentReason.ERA_ABSENT)
    ).all()
    assert pre_v1d["vix_ts_9d_1d"].isna().all()
    assert "wb_gold_usd_oz" not in pit_macro.columns
    assert "shiller_cape_pit4m" not in pit_macro.columns
    rev_proxy = pd.read_parquet(der_a / "us_revised_proxy_macro_non_pit.parquet")
    assert len(rev_proxy) == len(pit_macro)
    assert (rev_proxy["provenance_tier"] == "REVISED_HISTORICAL_PROXY_NOT_STRICT_PIT").all()
    assert "wb_gold_revised_proxy_usd_oz" in rev_proxy.columns
    assert "shiller_cape_revised_proxy_pit4m" in rev_proxy.columns

    # 6. P2-1: Compare computed SHA-256 against independently recorded .sha256 sidecar digests!
    assert hashlib.sha256(audit_path.read_bytes()).hexdigest() == _read_recorded_sha256(
        REAL_CLEAN_LAYER / "audit_summary.sha256"
    )
    assert hashlib.sha256(
        (mode_a_root / "audit_summary.json").read_bytes()
    ).hexdigest() == _read_recorded_sha256(mode_a_root / "audit_summary.sha256")
    assert hashlib.sha256(
        (mode_a_root / "manifest_sha256.json").read_bytes()
    ).hexdigest() == _read_recorded_sha256(mode_a_root / "manifest_sha256.sha256")
    assert manifest["modeA_pre2024"]["manifest_sha256"] == sha256_file(
        mode_a_root / "manifest_sha256.json"
    )


# ---------------------------------------------------------------------------
# 9. Codex Astra Max Pass 1A Targeted Regression Suite (ALL 21 Findings!)
# ---------------------------------------------------------------------------


def test_p0_6_crypto_daily_availability_seal_excludes_2023_12_31(tmp_path: Path) -> None:
    """P0-6: Completed 24/7 bar 2023-12-31 has avail_ts_ns=2024-01-01T00:00Z -> excluded!"""
    rows = []
    dates = [f"2023-12-{d:02d}" for d in range(1, 32)]
    for sym in ("BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE"):
        px = 100.0
        for d in dates:
            rows.append(
                {
                    "symbol": sym,
                    "session_date": d,
                    "open": px,
                    "high": px * 1.02,
                    "low": px * 0.98,
                    "close": px * 1.005,
                    "volume": 1000.0,
                    "quote_volume": 1000.0 * px,
                }
            )
            px *= 1.005
    p_in = tmp_path / "crypto_daily.parquet"
    pd.DataFrame(rows).to_parquet(p_in, index=False)

    df_out, summary = compute_crypto_daily_causal_derived_indices(p_in, seal_ts_ns=SEAL_TS_NS)
    assert str(df_out["date"].max()) == "2023-12-30"
    assert "2023-12-31" not in set(df_out["date"])
    assert str(df_out["avail_date"].max()) == "2023-12-31"
    assert int(df_out["avail_ts_ns"].max()) < SEAL_TS_NS
    assert summary["last_date"] == "2023-12-30"
    assert summary["max_avail_date"] == "2023-12-31"


def test_p0_7_and_p0_8_shiller_vix1d_and_wb_gold_strict_pit_exclusion() -> None:
    """P0-7 & P0-8: Harvested VIX1D pre-2023-04-24 & revised WB Gold/Shiller blocked from PIT."""
    cboe_vix1d_csv = (
        b"DATE,OPEN,HIGH,LOW,CLOSE\n"
        b"05/13/2022,18.0,19.0,17.0,18.5\n"
        b"04/21/2023,14.0,15.0,13.5,14.2\n"
        b"04/24/2023,13.0,14.0,12.5,13.1\n"
        b"04/25/2023,14.5,16.0,14.0,15.2\n"
    )
    df_v1d = parse_cboe_csv(cboe_vix1d_csv, "VIX1D")
    pre = df_v1d.loc[df_v1d["obs_date"] < VIX1D_LIVE_INCEPTION_ISO]
    live = df_v1d.loc[df_v1d["obs_date"] >= VIX1D_LIVE_INCEPTION_ISO]
    assert len(pre) == 2 and bool(pre["is_backcalculated"].all())
    assert (pre["presence_i8"].to_numpy(dtype=np.int8) == PRESENCE_ERA_ABSENT).all()
    assert (pre["absent_reason_u8"].to_numpy(dtype=np.uint8) == ABSENT_ERA_ABSENT).all()
    assert len(live) == 2 and bool((~live["is_backcalculated"]).all())
    assert (live["presence_i8"].to_numpy(dtype=np.int8) == PRESENCE_FRESH).all()

    cboe_vix9d_csv = (
        b"DATE,OPEN,HIGH,LOW,CLOSE\n"
        b"05/13/2022,20.0,21.0,19.0,20.5\n"
        b"04/21/2023,16.0,17.0,15.5,16.2\n"
        b"04/24/2023,15.0,16.0,14.5,15.1\n"
        b"04/25/2023,16.5,17.0,16.0,16.8\n"
    )
    df_v9d = parse_cboe_csv(cboe_vix9d_csv, "VIX9D")
    df_vix = parse_cboe_csv(cboe_vix9d_csv, "VIX")

    # Revised-only WB Gold and Shiller CAPE with month_end(M)+120d provenance
    df_gold = pd.DataFrame(
        {
            "obs_date": ["2022-04-01", "2023-03-01"],
            "avail_date": ["2022-05-15", "2023-04-15"],
            "avail_ts_ns": [_ts_ns("2022-05-15T00:00:00Z"), _ts_ns("2023-04-15T00:00:00Z")],
            "value": [1900.0, 2000.0],
            "vintage_provenance": ["REVISED_HISTORICAL_PROXY", "REVISED_HISTORICAL_PROXY"],
            "is_strict_pit_eligible": [False, False],
        }
    )
    df_shiller = pd.DataFrame(
        {
            "obs_date": ["2022-01-01"],
            "period_end_date": ["2022-01-31"],
            "avail_date": ["2022-05-31"],
            "avail_ts_ns": [_ts_ns("2022-05-31T00:00:00Z")],
            "cape": [34.5],
            "vintage_provenance": ["REVISED_HISTORICAL_PROXY"],
            "is_strict_pit_eligible": [False],
        }
    )

    dec_dates = ["2022-05-16", "2023-04-22", "2023-04-25", "2023-04-26"]
    series = {
        "VIX": df_vix,
        "VIX9D": df_v9d,
        "VIX1D": df_v1d,
        "WB_GOLD_USD_OZ": df_gold,
        "SHILLER": df_shiller,
    }
    comp = compute_pit_macro_composites(dec_dates, series, strict_pit_only=True)
    # Pre-2023-04-24 decision rows MUST see ERA_ABSENT (-1) and NaN for VIX1D spread!
    assert np.isnan(comp["vix_ts_9d_1d"].iloc[0])
    assert np.isnan(comp["vix_ts_9d_1d"].iloc[1])
    assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[0]) == PRESENCE_ERA_ABSENT
    assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[1]) == PRESENCE_ERA_ABSENT
    assert int(comp["vix_ts_9d_1d_absent_reason_u8"].iloc[0]) == ABSENT_ERA_ABSENT
    # Live 2023-04-25+ rows observe genuine live VIX1D (FRESH = +1)!
    assert np.isfinite(comp["vix_ts_9d_1d"].iloc[2])
    assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[2]) == PRESENCE_FRESH
    assert int(comp["vix_ts_9d_1d_absent_reason_u8"].iloc[2]) == ABSENT_OK
    # Revised-only proxies MUST NOT enter strict PIT macro composite!
    assert "wb_gold_usd_oz" not in comp.columns
    assert "shiller_cape_pit4m" not in comp.columns

    # Separate revised-proxy supplement explicitly preserves them with non-PIT provenance!
    supp = compute_revised_proxy_macro_supplement(dec_dates, series)
    assert "wb_gold_revised_proxy_usd_oz" in supp.columns
    assert "shiller_cape_revised_proxy_pit4m" in supp.columns
    assert (supp["provenance_tier"] == "REVISED_HISTORICAL_PROXY_NOT_STRICT_PIT").all()


def test_p0_9_century_materializer_exact_zero_kf_to_equity_mutation(tmp_path: Path) -> None:
    """P0-9: Mutating KF portfolio rows on post-1962 dates produces 0.000e+00 change on equities."""
    pre_dates = ["1961-12-27", "1961-12-28", "1961-12-29"]
    post_dates = ["1962-01-03", "1962-01-04", "1962-01-05", "1962-01-08"]

    def _build_rows(kf_shock: float) -> pd.DataFrame:
        rows = []
        for d in pre_dates + post_dates:
            for k in range(8):
                r_kf = 0.002 * (k - 3) + (kf_shock if d in post_dates else 0.0)
                rows.append(
                    {
                        "date": d,
                        "asset": f"KF_IND_{k}",
                        "ret_1d": r_kf,
                        "asset_tier": "crsp_zero_survivorship_1926",
                    }
                )
        for d in post_dates:
            for j in range(10):
                rows.append(
                    {
                        "date": d,
                        "asset": f"STK_{j:02d}",
                        "ret_1d": 0.005 * ((j % 5) - 2),
                        "asset_tier": "us_individual_1962_1999",
                    }
                )
        return pd.DataFrame(rows)

    p0 = tmp_path / "cent_base.parquet"
    p1 = tmp_path / "cent_kf_mut.parquet"
    _build_rows(0.0).to_parquet(p0, index=False)
    _build_rows(1.25).to_parquet(p1, index=False)

    df0, s0 = compute_century_parquet_causal_derived_indices(p0, "US")
    df1, s1 = compute_century_parquet_causal_derived_indices(p1, "US")

    assert s0["n_kf_rows_excluded_on_stock_dates"] == len(post_dates) * 8
    assert s1["n_kf_rows_excluded_on_stock_dates"] == len(post_dates) * 8

    # Pre-1962 tagged CRSP_PORTFOLIO_1926; post-1962 tagged SINGLE_STOCK_US
    pre_df0 = df0.loc[df0["date"].isin(pre_dates)]
    post_df0 = df0.loc[df0["date"].isin(post_dates)]
    post_df1 = df1.loc[df1["date"].isin(post_dates)]
    assert (pre_df0["instrument_type_id"] == int(InstrumentType.CRSP_PORTFOLIO_1926)).all()
    assert (post_df0["instrument_type_id"] == int(InstrumentType.SINGLE_STOCK_US)).all()
    assert (post_df0["n_active"] == 10).all()

    # Exact 0.000e+00 KF-to-equity mutation across ALL equity metrics on post-1962 dates!
    for col in ("mkt_ret_ew", "loo_ew_mean", "loo_ew_m2", "ad_ratio", "cs_dispersion", "cs_iqr"):
        np.testing.assert_array_equal(
            post_df0[col].to_numpy(dtype=np.float64),
            post_df1[col].to_numpy(dtype=np.float64),
        )


def test_p0_10_persisted_loo_sufficient_stats_write_read_join_zero_self_leak(
    tmp_path: Path,
) -> None:
    """P0-10: Write/read/join LOO sufficient stats on Astra's [0.6, 0, 0, 0, 0, 0] -> exact 0.0!"""
    r_base = np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    w_ew = np.ones(6, dtype=np.float64)
    valid = np.ones(6, dtype=bool)
    stats = compute_session_loo_sufficient_stats(r_base, w_ew, valid)

    # Persist session-level sufficient stats to parquet and reload (real write/read/join path!)
    pq_path = tmp_path / "session_loo_stats.parquet"
    pd.DataFrame([{"date": "2023-06-15", **stats}]).to_parquet(pq_path, index=False)
    reloaded = pd.read_parquet(pq_path).iloc[0].to_dict()

    # Asset 0's ex-i return MUST be exact 0.0 (NOT market-wide mean 0.1!)
    rec0 = reconstruct_asset_loo_from_sufficient_stats(
        count=int(reloaded["count"]),
        sum_w=float(reloaded["sum_w"]),
        mean=float(reloaded["mean"]),
        m2=float(reloaded["m2"]),
        sum_wr=float(reloaded["sum_wr"]),
        sum_abs_wr=float(reloaded["sum_abs_wr"]),
        asset_r=0.6,
        asset_w=1.0,
        asset_in_support=True,
        min_peers=5,
        peer_returns=r_base,
        peer_weights=w_ew,
        peer_valid=valid,
        subject_index=0,
    )
    assert rec0["loo_ret"] == 0.0
    assert rec0["loo_vol"] == 0.0
    assert rec0["presence_i8"] == PRESENCE_FRESH and rec0["absent_reason_u8"] == ABSENT_OK

    # Asset 1's ex-i return MUST be exact 0.6 / 5 = 0.12
    rec1 = reconstruct_asset_loo_from_sufficient_stats(
        count=int(reloaded["count"]),
        sum_w=float(reloaded["sum_w"]),
        mean=float(reloaded["mean"]),
        m2=float(reloaded["m2"]),
        sum_wr=float(reloaded["sum_wr"]),
        sum_abs_wr=float(reloaded["sum_abs_wr"]),
        asset_r=0.0,
        asset_w=1.0,
        asset_in_support=True,
        min_peers=5,
    )
    assert rec1["loo_ret"] == pytest.approx(0.12, abs=1e-15)

    # Shock asset 0 by +500 -> reload -> reconstructed LOO for asset 0 changes by 0.000e+00!
    r_shock = r_base.copy()
    r_shock[0] += 500.0
    stats_s = compute_session_loo_sufficient_stats(r_shock, w_ew, valid)
    rec0_s = reconstruct_asset_loo_from_sufficient_stats(
        count=int(stats_s["count"]),
        sum_w=float(stats_s["sum_w"]),
        mean=float(stats_s["mean"]),
        m2=float(stats_s["m2"]),
        sum_wr=float(stats_s["sum_wr"]),
        sum_abs_wr=float(stats_s["sum_abs_wr"]),
        asset_r=float(r_shock[0]),
        asset_w=1.0,
        asset_in_support=True,
        min_peers=5,
        peer_returns=r_shock,
        peer_weights=w_ew,
        peer_valid=valid,
        subject_index=0,
    )
    assert abs(rec0_s["loo_ret"] - rec0["loo_ret"]) == 0.0
    assert abs(rec0_s["loo_vol"] - rec0["loo_vol"]) == 0.0

    # Non-member asset (asset_in_support=False) receives exact full-support mean without downdate
    rec_ext = reconstruct_asset_loo_from_sufficient_stats(
        count=int(reloaded["count"]),
        sum_w=float(reloaded["sum_w"]),
        mean=float(reloaded["mean"]),
        m2=float(reloaded["m2"]),
        sum_wr=float(reloaded["sum_wr"]),
        sum_abs_wr=float(reloaded["sum_abs_wr"]),
        asset_r=999.0,
        asset_w=1.0,
        asset_in_support=False,
        min_peers=5,
    )
    assert rec_ext["loo_ret"] == pytest.approx(0.1, abs=1e-15)
    assert rec_ext["presence_i8"] == PRESENCE_FRESH


def test_p1_7_mode_a_isolation_and_mode_b_activation_gate(tmp_path: Path) -> None:
    """P1-7: Mode A harvest emits 0 Mode B files; Mode B activation gate fails closed."""
    import importlib.util

    # 1. Harvester default (write_mode_b=False) writes ZERO Mode B files!
    def _mock_fetch(url: str) -> tuple[int, bytes, str]:
        if "fredgraph.csv?id=DGS10" in url:
            return (
                200,
                b"observation_date,DGS10\n2023-12-28,3.85\n2024-01-02,3.95\n",
                "",
            )
        return 404, b"", "mock_skip"

    recs = run_all_public_harvesters(tmp_path / "layer", fetch_fn=_mock_fetch, write_mode_b=False)
    assert not (tmp_path / "layer" / "modeB_live_t0").exists()
    assert (tmp_path / "layer" / "modeA_pre2024" / "macro_fred" / "DGS10.parquet").is_file()
    dgs10_rec = next(r for r in recs if r.series_id == "DGS10")
    rec_dict_a = dgs10_rec.to_dict(include_mode_b=False)
    assert "rows_mode_b" not in rec_dict_a and "mode_b_path" not in rec_dict_a

    # 2. Load CLI module and test fail-closed validate_mode_b_activation_gate (§17.3 / §21.4)
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    mode_a_dir = tmp_path / "layer" / "modeA_pre2024"
    man_a = mode_a_dir / "manifest_sha256.json"
    # 2A-P1-2: Minimal legacy {"mode":"modeA_pre2024"} MUST be rejected by Mode B promotion gate!
    man_a.write_text('{"mode": "modeA_pre2024"}\n', encoding="utf-8")
    min_sha = sha256_file(man_a)
    live_dir = tmp_path / "dataset_v15_modeB_live_t0"
    test_key = "super-secret-tfm-signoff-key-32bytes!"
    valid_digests = {
        g: hashlib.sha256(g.encode()).hexdigest() for g in cli_mod.REQUIRED_MODE_B_GATES_I1_I5
    }
    min_att_payload: dict[str, object] = {
        "tfm_closed_signed": True,
        "signer_id": "committee-chair@tfm",
        "signed_at_utc": "2026-12-03T12:00:00Z",
        "tier_a_b_certified": True,
        "mode_a_manifest_sha256": min_sha,
        "ingestion_gates_i1_i5": {k: True for k in cli_mod.REQUIRED_MODE_B_GATES_I1_I5},
        "gate_evidence_digests": dict(valid_digests),
    }
    min_att_payload["tfm_signoff_signature"] = cli_mod.compute_mode_b_signoff_hmac(
        min_att_payload, test_key
    )
    min_att = tmp_path / "minimal_legacy_signoff.json"
    min_att.write_text(json.dumps(min_att_payload), encoding="utf-8")
    with pytest.raises(PermissionError, match="positive canonical certification markers"):
        cli_mod.validate_mode_b_activation_gate(min_att, mode_a_dir, live_dir, signing_key=test_key)

    # 7A-P1-1: Manifest with canonical markers but NO files map MUST be rejected!
    man_a.write_text(
        json.dumps(
            {
                "mode": "modeA_pre2024",
                "certification_mode": "modeA_pre2024_sealed_only",
                "canonical_certification_complete": True,
                "seal_passed": True,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    nofiles_sha = sha256_file(man_a)
    nofiles_att_payload: dict[str, object] = {
        "tfm_closed_signed": True,
        "signer_id": "committee-chair@tfm",
        "signed_at_utc": "2026-12-03T12:00:00Z",
        "tier_a_b_certified": True,
        "mode_a_manifest_sha256": nofiles_sha,
        "ingestion_gates_i1_i5": {k: True for k in cli_mod.REQUIRED_MODE_B_GATES_I1_I5},
        "gate_evidence_digests": dict(valid_digests),
    }
    nofiles_att_payload["tfm_signoff_signature"] = cli_mod.compute_mode_b_signoff_hmac(
        nofiles_att_payload, test_key
    )
    nofiles_att = tmp_path / "nofiles_signoff.json"
    nofiles_att.write_text(json.dumps(nofiles_att_payload), encoding="utf-8")
    with pytest.raises(PermissionError, match="non-empty signed files inventory"):
        cli_mod.validate_mode_b_activation_gate(
            nofiles_att, mode_a_dir, live_dir, signing_key=test_key
        )

    # Now write a positively certified canonical Mode A manifest with non-empty signed files map
    dummy_pq = mode_a_dir / "macro_fred" / "DGS10.parquet"
    dummy_pq.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_ts_ns": np.array([_ts_ns("2023-06-06T13:30:00Z")], dtype=np.int64),
            "value": [3.7],
        }
    ).to_parquet(dummy_pq, index=False)
    man_a.write_text(
        json.dumps(
            {
                "mode": "modeA_pre2024",
                "certification_mode": "modeA_pre2024_sealed_only",
                "canonical_certification_complete": True,
                "seal_passed": True,
                "files": {
                    "macro_fred/DGS10.parquet": {
                        "sha256": sha256_file(dummy_pq),
                        "n_rows": 1,
                    }
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    man_a_sha = sha256_file(man_a)

    def _make_signed(
        overrides: dict[str, object] | None = None, *, sign: bool = True
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "tfm_closed_signed": True,
            "signer_id": "committee-chair@tfm",
            "signed_at_utc": "2026-12-03T12:00:00Z",
            "tier_a_b_certified": True,
            "mode_a_manifest_sha256": man_a_sha,
            "ingestion_gates_i1_i5": {k: True for k in cli_mod.REQUIRED_MODE_B_GATES_I1_I5},
            "gate_evidence_digests": dict(valid_digests),
        }
        if overrides:
            payload.update(overrides)
        if sign:
            payload["tfm_signoff_signature"] = cli_mod.compute_mode_b_signoff_hmac(
                payload, test_key
            )
        else:
            payload["tfm_signoff_signature"] = "a" * 64
        return payload

    # Reject missing signing key
    good_att = tmp_path / "good_signoff.json"
    good_att.write_text(json.dumps(_make_signed()), encoding="utf-8")
    with pytest.raises(PermissionError, match="Missing cryptographic sign-off key"):
        cli_mod.validate_mode_b_activation_gate(good_att, mode_a_dir, live_dir)

    # Reject missing sign-off file
    with pytest.raises(PermissionError, match="MODE B BLOCKED"):
        cli_mod.validate_mode_b_activation_gate(None, mode_a_dir, live_dir, signing_key=test_key)

    # Reject missing I5 gate
    bad_att = tmp_path / "bad_signoff.json"
    bad_gates = {k: True for k in cli_mod.REQUIRED_MODE_B_GATES_I1_I5}
    bad_gates["I5_purged_rolling_holdout_replay"] = False
    bad_att.write_text(
        json.dumps(_make_signed({"ingestion_gates_i1_i5": bad_gates})), encoding="utf-8"
    )
    with pytest.raises(PermissionError, match="I5_purged_rolling_holdout_replay"):
        cli_mod.validate_mode_b_activation_gate(bad_att, mode_a_dir, live_dir, signing_key=test_key)

    # Reject Mode A manifest SHA mismatch
    wrong_sha = tmp_path / "wrong_sha_signoff.json"
    wrong_sha.write_text(
        json.dumps(_make_signed({"mode_a_manifest_sha256": "0" * 64})), encoding="utf-8"
    )
    with pytest.raises(PermissionError, match="mode_a_manifest_sha256 mismatch"):
        cli_mod.validate_mode_b_activation_gate(
            wrong_sha, mode_a_dir, live_dir, signing_key=test_key
        )

    # Reject forged / non-HMAC signature ("a"*64)
    forged_att = tmp_path / "forged_signoff.json"
    forged_att.write_text(json.dumps(_make_signed(sign=False)), encoding="utf-8")
    with pytest.raises(PermissionError, match="HMAC-SHA256"):
        cli_mod.validate_mode_b_activation_gate(
            forged_att, mode_a_dir, live_dir, signing_key=test_key
        )

    # Reject 1-byte tamper after signing
    tampered = _make_signed()
    tampered["signer_id"] = "attacker@evil"
    tampered_att = tmp_path / "tampered_signoff.json"
    tampered_att.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(PermissionError, match="HMAC-SHA256"):
        cli_mod.validate_mode_b_activation_gate(
            tampered_att, mode_a_dir, live_dir, signing_key=test_key
        )

    # Reject missing gate_evidence_digests
    no_ev = tmp_path / "no_ev_signoff.json"
    no_ev.write_text(json.dumps(_make_signed({"gate_evidence_digests": {}})), encoding="utf-8")
    with pytest.raises(PermissionError, match="gate_evidence_digests"):
        cli_mod.validate_mode_b_activation_gate(no_ev, mode_a_dir, live_dir, signing_key=test_key)

    # Accept complete valid HMAC-SHA256 signed attestation with physically isolated live_root!
    receipt = cli_mod.validate_mode_b_activation_gate(
        good_att, mode_a_dir, live_dir, signing_key=test_key
    )
    assert receipt["gate_passed"] is True
    assert receipt["signature_verified"] == "HMAC-SHA256"
    assert receipt["frozen_mode_a_manifest_sha256"] == man_a_sha

    # 2A-P0-2: Pre-existing sibling modeB_live_t0/ MUST NEVER be deleted by Mode A pipeline!
    sibling_b = tmp_path / "layer" / "modeB_live_t0"
    sibling_b.mkdir(parents=True, exist_ok=True)
    sentinel = sibling_b / "sentinel_live.txt"
    sentinel.write_text("DO_NOT_DELETE\n", encoding="utf-8")
    cli_mod.run_mode_a_certification_pipeline(
        out_root=tmp_path / "layer",
        v14_dataset_dir=tmp_path / "empty_v14",
        v13_launch_dir=tmp_path / "empty_v13",
        v10_continuo_dir=tmp_path / "empty_v10",
        v11_crypto_dir=tmp_path / "empty_v11",
        lake_v10_dir=tmp_path / "empty_lake",
        external_v13_dir=tmp_path / "empty_e13",
        external_v14_dir=tmp_path / "empty_e14",
        skip_network=True,
        required_public_parquets=(),
    )
    assert sentinel.is_file() and sentinel.read_text(encoding="utf-8") == "DO_NOT_DELETE\n"


def test_p1_8_and_p2_2_causal_intraday_8ch_median_tod_and_n_slices_14() -> None:
    """P1-8 & P2-2: 8ch §12.5 traj, trailing MEDIAN TOD, explicit absent codes, n_slices=14."""
    # Trailing TOD profile defaults to MEDIAN (single 1e6 outlier session does NOT skew profile!)
    vols = np.full((15, 13), 100.0, dtype=np.float64)
    vols[5, :] = 1e6
    tod = build_trailing_tod_volume_profile(vols, window=10, min_obs=3)
    assert tod[10, 0] == pytest.approx(100.0, abs=1e-12)

    # Gate A detector works across n_slices=8 (CN), 13 (US), AND 14 (P2-2)!
    for ns in (8, 13, 14):
        rep = run_gate_a_positive_control_detector(build_causal_intraday_traj_v3, n_slices=ns)
        assert rep.passed is True and rep.max_morning_abs_diff == 0.0
        rep8 = run_gate_a_positive_control_detector(
            lambda n_s, cnt, o, h, lo, c, v, vw: (
                build_causal_intraday_traj_v15_8ch(n_s, cnt, o, h, lo, c, v, vw).features
            ),
            n_slices=ns,
        )
        assert rep8.passed is True and rep8.max_morning_abs_diff == 0.0

    # 8-channel missing TOD reference emits explicit DATA_MISSING (NOT silent 0.0 fill!)
    cnt = np.array([13], dtype=np.int64)
    o = np.linspace(100.0, 101.2, 13)
    c = o + 0.1
    h = c + 0.2
    lo = o - 0.2
    v = np.full(13, 500.0)
    vw = 0.5 * (o + c)
    res_no_tod = build_causal_intraday_traj_v15_8ch(
        13, cnt, o, h, lo, c, v, vw, tod_vol_median_ref=None
    )
    assert res_no_tod.features.shape == (13, 8)
    assert res_no_tod.feature_names == TRAJ_CAUSAL_FEATURES_8
    assert (res_no_tod.presence_i8[:, 4] == PRESENCE_STALE_PIT).all()
    assert (res_no_tod.absent_reason_u8[:, 4] == ABSENT_DATA_MISSING).all()


def test_p1_9_alfred_date_only_shifted_t_plus_1_open_clock(tmp_path: Path) -> None:
    """P1-9: ALFRED date-only vintage CSVs shift to next weekday 09:30 ET (DST-aware)."""

    def _mock_alfred(url: str) -> tuple[int, bytes, str]:
        if "id=CPIAUCSL" in url and "vintage_date=2023-12-20" in url:
            return (
                200,
                b"observation_date,CPIAUCSL\n2023-10-01,307.6\n2023-11-01,307.9\n",
                "",
            )
        return 404, b"", "not_mocked"

    recs = harvest_alfred_pit_vintages(
        tmp_path / "modeA",
        mode_b_root=None,
        series_ids=("CPIAUCSL",),
        fetch_fn=_mock_alfred,
        today=dt.date(2023, 12, 29),
    )
    assert len(recs) == 1
    rec = recs[0]
    assert rec.extra["timestamp_precision"] == "DATE_ONLY_SHIFTED_T_PLUS_1"
    assert "vintage_cadence" in rec.extra and "missed_vintage_dates" in rec.extra
    assert "unharvested_spec_18_series" in rec.extra

    df_v = pd.read_parquet(tmp_path / "modeA" / "macro_alfred_pit" / "CPIAUCSL_vintages.parquet")
    assert (df_v["vintage_date"] == "2023-12-20").all()
    # 2023-12-20 (Wed) -> next weekday 2023-12-21 (Thu) at 09:30 EST (= 14:30 UTC, NOT 14:00!)
    assert (df_v["avail_date"] == "2023-12-21").all()
    assert (df_v["avail_ts_ns"] == us_session_open_utc_ns("2023-12-21")).all()
    assert (df_v["timestamp_precision"] == "DATE_ONLY_SHIFTED_T_PLUS_1").all()


def test_p1_10_eastmoney_mutable_strip_outcome_edition_and_clock_quarantine() -> None:
    """P1-10: Jan notice + Oct completion split cleanly; undated & unparseable rows quarantined."""
    df_mix = pd.DataFrame(
        {
            "SECUCODE": ["600001.SH", "600002.SH", "600003.SH"],
            "DIM_DATE": ["2023-01-10", None, "2023-02-05"],
            "NOTICEDATE": ["2023-01-11", None, "BAD_DATE_TEXT"],
            "REPURAMOUNTLIMIT": [1e8, 2e8, 3e8],
            "REPURPROGRESS": ["004", "004", "004"],
            "FINISHDATE": ["2023-10-15", "2023-10-15", "2023-10-15"],
            "UPDATEDATE": ["2023-10-16", "2023-10-16", "2023-10-16"],
            "REPURAMOUNT": [0.9e8, 1.8e8, 2.7e8],
        }
    )
    clean_ann, rep_ann = sanitize_eastmoney_dataframe(df_mix, "buybacks", mode="modeA_pre2024")
    # P1-10 -> P0: NOTICEDATE (2023-01-11) REQUIRED — DIM_DATE (2023-01-10) NEVER releases early!
    assert len(clean_ann) == 1
    assert clean_ann["SECUCODE"].iloc[0] == "600001.SH"
    assert clean_ann["announcement_date"].iloc[0] == "2023-01-11"
    assert rep_ann.rows_quarantined_undated == 1
    assert rep_ann.rows_quarantined_unparseable == 1
    for col in ("REPURPROGRESS", "FINISHDATE", "UPDATEDATE", "REPURAMOUNT"):
        assert col not in clean_ann.columns

    # Row with DIM_DATE only (missing NOTICEDATE) MUST be quarantined (NEVER released via DIM_DATE!)
    df_dim_only = pd.DataFrame(
        {
            "SECUCODE": ["600009.SH"],
            "DIM_DATE": ["2023-01-10"],
            "NOTICEDATE": [None],
            "REPURAMOUNTLIMIT": [1e8],
        }
    )
    dim_clean, dim_rep = sanitize_eastmoney_dataframe(df_dim_only, "buybacks", mode="modeA_pre2024")
    assert len(dim_clean) == 0 and dim_rep.rows_quarantined_undated == 1

    # Separate outcome edition exposes completion values ONLY gated on UPDATEDATE (not FINISHDATE!)
    clean_out, _ = sanitize_eastmoney_dataframe(df_mix, "buybacks_outcome", mode="modeA_pre2024")
    assert len(clean_out) == 3
    assert (clean_out["announcement_date"] == "2023-10-16").all()
    assert "REPURPROGRESS" in clean_out.columns and "REPURAMOUNT" in clean_out.columns

    df_fin_only = pd.DataFrame(
        {
            "SECUCODE": ["600010.SH"],
            "FINISHDATE": ["2023-10-15"],
            "UPDATEDATE": [None],
            "REPURAMOUNT": [1e8],
        }
    )
    fin_clean, fin_rep = sanitize_eastmoney_dataframe(
        df_fin_only, "buybacks_outcome", mode="modeA_pre2024"
    )
    assert len(fin_clean) == 0 and fin_rep.rows_quarantined_undated == 1

    # Missing announcement clock column: quarantines all rows by default, raises when requested!
    no_clock = pd.DataFrame({"SECUCODE": ["000001.SZ"], "PRETAX_BONUS_RMB": [1.0]})
    q_df, q_rep = sanitize_eastmoney_dataframe(no_clock, "dividends", mode="modeA_pre2024")
    assert len(q_df) == 0 and q_rep.rows_quarantined_undated == 1
    with pytest.raises(EastmoneyLeakageError, match="announcement clock"):
        sanitize_eastmoney_dataframe(
            no_clock, "dividends", mode="modeA_pre2024", raise_on_missing_clock=True
        )


def test_p1_11_century_turbulence_zero_future_mutation_with_nans_and_rescaling(
    tmp_path: Path,
) -> None:
    """P1-11: Mutating post-cutoff ind49 rows (1000x rescale + NaNs) -> 0.000e+00 drift <= t_cut."""
    rng = np.random.default_rng(314)
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1928-01-03", periods=320)]
    t_cut = 280

    cent_rows = [
        {"date": d, "asset": f"KF_{k}", "ret_1d": float(rng.normal(0.0, 0.01))}
        for d in dates
        for k in range(6)
    ]
    p_cent = tmp_path / "cent.parquet"
    pd.DataFrame(cent_rows).to_parquet(p_cent, index=False)

    ind_cols = [f"IND_{k:02d}" for k in range(8)]
    ind_base = pd.DataFrame(rng.normal(0.0, 0.01, size=(len(dates), 8)), columns=ind_cols)
    ind_base.insert(0, "date", dates)

    # Future-mutated copy: rescale post-cutoff by 1000x AND inject NaNs in half of columns!
    ind_mut = ind_base.copy()
    ind_mut.loc[t_cut + 1 :, ind_cols] *= 1000.0
    ind_mut.loc[t_cut + 1 :, ind_cols[:4]] = np.nan

    p_ind0 = tmp_path / "ind0.parquet"
    p_ind1 = tmp_path / "ind1.parquet"
    ind_base.to_parquet(p_ind0, index=False)
    ind_mut.to_parquet(p_ind1, index=False)

    # Test BOTH predeclared columns AND trailing-window fallback (ind49_declared_cols=None)!
    for decl in (ind_cols, None):
        d0, _ = compute_century_parquet_causal_derived_indices(
            p_cent, "US", ind49_parquet=p_ind0, ind49_units="decimal", ind49_declared_cols=decl
        )
        d1, _ = compute_century_parquet_causal_derived_indices(
            p_cent, "US", ind49_parquet=p_ind1, ind49_units="decimal", ind49_declared_cols=decl
        )
        for col in (
            "mahalanobis_turbulence",
            "mahalanobis_turbulence_log1p",
            "absorption_ratio_cov_qis",
        ):
            np.testing.assert_array_equal(
                np.nan_to_num(d0[col].to_numpy()[: t_cut + 1], nan=-999.0),
                np.nan_to_num(d1[col].to_numpy()[: t_cut + 1], nan=-999.0),
            )


def test_p1_12_qis_covariance_absorption_ratio_and_turbulence() -> None:
    """P1-12: Ledoit-Wolf (2022) QIS SPD covariance, cov Absorption Ratio (K=16, m=4), QIS turb."""
    rng = np.random.default_rng(2026)

    # High-dimensional P=40 > T=25: QIS produces strictly SPD matrix with positive eigenvalues!
    x_hd = rng.normal(0.0, 0.02, size=(25, 40))
    x_hd -= x_hd.mean(axis=0, keepdims=True)
    cov_qis = qis_covariance_fp64(x_hd, eig_floor=1e-8)
    assert cov_qis.shape == (40, 40)
    np.testing.assert_allclose(cov_qis, cov_qis.T, atol=1e-14)
    assert float(np.linalg.eigvalsh(cov_qis).min()) > 0.0

    # Covariance Absorption Ratio on K=16 portfolios (top_k_frac=0.20 -> m = ceil(3.2) = 4):
    # Isotropic independent portfolios -> ~4/16 = 0.25 vs strong common factor -> > 0.85!
    x_iso = rng.normal(0.0, 0.01, size=(252, 16))
    ar_iso = compute_covariance_absorption_ratio(x_iso, top_k_frac=0.20, use_qis=True)
    assert ar_iso["n_components"] == 4.0 and ar_iso["n_portfolios"] == 16.0
    assert 0.20 < ar_iso["absorption_ratio_cov"] < 0.42

    fac = rng.normal(0.0, 0.05, size=(252, 1))
    x_fac = fac + rng.normal(0.0, 0.003, size=(252, 16))
    ar_fac = compute_covariance_absorption_ratio(x_fac, top_k_frac=0.20, use_qis=True)
    assert ar_fac["absorption_ratio_cov"] > 0.85

    # Default Mahalanobis Turbulence uses QIS and yields E[d_t] ~ 1.0 with 0.0 future leak
    d_qis, _ = compute_mahalanobis_turbulence(
        rng.normal(0.0, 0.01, size=(300, 12)), window=126, min_obs=63, shrinkage_method="qis"
    )
    assert 0.70 < float(np.nanmean(d_qis)) < 1.35


def test_p1_13_exact_decimal_fisher_real_rate() -> None:
    """P1-13: Fisher exact decimal real rate (4.5% nominal, 3.0% YoY -> 0.0145631067961165)."""
    got = compute_fisher_real_rate(4.5, 3.0)
    expected = (1.045 / 1.03) - 1.0
    assert float(got) == pytest.approx(expected, abs=1e-15)
    assert abs(float(got) - 1.5) > 1.0  # NOT linear percentage-point subtraction!


def test_p1_14_amihud_constant_currency_scale_invariance() -> None:
    """P1-14: Doubling nominal prices AND PIT CPI simultaneously gives 0.000e+00 Amihud drift."""
    rng = np.random.default_rng(14)
    t_len, n_assets = 40, 6
    ret = rng.normal(0.0, 0.015, size=(t_len, n_assets))
    dv_nom = rng.uniform(1e6, 5e7, size=(t_len, n_assets))
    cpi = np.linspace(180.0, 260.0, t_len)
    fx = np.linspace(0.12, 0.15, t_len)
    tm = np.ones((t_len, n_assets), dtype=bool)

    base = compute_amihud_illiquidity(ret, dv_nom, tm, window=21, cpi_pit=cpi, fx_to_base_pit=fx)
    inflated = compute_amihud_illiquidity(
        ret, 2.0 * dv_nom, tm, window=21, cpi_pit=2.0 * cpi, fx_to_base_pit=fx
    )
    fx_rescaled = compute_amihud_illiquidity(
        ret, 2.0 * dv_nom, tm, window=21, cpi_pit=cpi, fx_to_base_pit=0.5 * fx
    )
    for key in ("illiq", "log_amihud", "mkt_amihud_median"):
        np.testing.assert_array_equal(
            np.nan_to_num(base[key], nan=-999.0),
            np.nan_to_num(inflated[key], nan=-999.0),
        )
        np.testing.assert_array_equal(
            np.nan_to_num(base[key], nan=-999.0),
            np.nan_to_num(fx_rescaled[key], nan=-999.0),
        )


def test_p1_15_rough_vol_hurst_min_window_128_and_75pct_lag_support() -> None:
    """P1-15: Enforce window >= 128 (absent NaN for W<128) AND >= 75% lag support (188/251)."""
    rng = np.random.default_rng(15)
    x = np.cumsum(rng.normal(0.0, 0.01, size=300))
    out_small = compute_rough_vol_hurst(x, window=64, already_log=True)
    assert np.all(np.isnan(out_small["hurst_q2"]))
    assert np.all(out_small["presence_i8"] == PRESENCE_STALE_PIT)
    assert np.all(out_small["absent_reason_u8"] == ABSENT_DATA_MISSING)

    # At W=252, only 152 contiguous valid observations (< 188 = floor(0.75 * 251)) -> MUST be NaN!
    x_sparse = np.full(260, np.nan, dtype=np.float64)
    x_sparse[108:260] = np.cumsum(rng.normal(0.0, 0.01, size=152))
    out = compute_rough_vol_hurst(x_sparse, window=252, already_log=True)
    assert np.isnan(out["hurst_q2"][-1])
    assert int(out["presence_i8"][-1]) == PRESENCE_STALE_PIT
    assert int(out["absent_reason_u8"][-1]) == ABSENT_DATA_MISSING


def test_p1_16_breadth_nh_nl_strict_greater_than_previous_window() -> None:
    """P1-16: Repeating yesterday's 20-day high is NOT a new high; strictly higher IS."""
    prices = np.linspace(10.0, 100.0, 21)[:, None]  # index 20 has px=100.0 (max of 0..20)
    # Day 21 repeats 100.0 (equal to previous 20-day max 100.0 -> NOT new high!)
    # Day 22 hits 100.01 (strictly > previous 20-day max 100.0 -> IS new high!)
    prices = np.vstack([prices, [[100.0]], [[100.01]]])
    rets = np.vstack([[np.nan], prices[1:] / prices[:-1] - 1.0])
    tm = np.ones_like(prices, dtype=bool)
    br = compute_market_breadth(rets, prices, tm, ma_windows=(5,), nhnl_window=20)
    assert br["nh_nl_spread"].iloc[21] == 0.0
    assert br["nh_nl_spread"].iloc[22] == 1.0


def test_p1_17_canonical_presence_and_absent_reason_codes_match_contracts(tmp_path: Path) -> None:
    """P1-17: Canonical EraTag (+1/0/-1) & LabelAbsentReason codes survive parquet round-trip."""
    assert PRESENCE_FRESH == int(EraTag.FRESH) == 1
    assert PRESENCE_STALE_PIT == int(EraTag.STALE_PIT) == 0
    assert PRESENCE_ERA_ABSENT == int(EraTag.ERA_ABSENT) == -1
    assert ABSENT_OK == int(LabelAbsentReason.OK) == 0
    assert ABSENT_ERA_ABSENT == int(LabelAbsentReason.ERA_ABSENT) == 6
    assert ABSENT_DATA_MISSING == int(LabelAbsentReason.DATA_MISSING) == 8

    df_codes = pd.DataFrame(
        {
            "presence_i8": np.array(
                [PRESENCE_FRESH, PRESENCE_STALE_PIT, PRESENCE_ERA_ABSENT], dtype=np.int8
            ),
            "absent_reason_u8": np.array(
                [ABSENT_OK, ABSENT_DATA_MISSING, ABSENT_ERA_ABSENT], dtype=np.uint8
            ),
        }
    )
    p = tmp_path / "codes.parquet"
    df_codes.to_parquet(p, index=False)
    reloaded = pd.read_parquet(p)
    assert reloaded["presence_i8"].to_list() == [1, 0, -1]
    assert reloaded["absent_reason_u8"].to_list() == [0, 8, 6]


def test_p1_18_and_p1_19_quantmind_clocks_seal_carry_instrument_and_macro_scope() -> None:
    """P1-18 & P1-19: arrival<pub rejection, civil date Monday 00:00Z, 2024 seal carry stop,
    distinct instrument_type CSR isolation, and tickerless scraper quarantine (never ch18!).
    """
    # 1. Reject arrival_ts_ns < pub_ts_ns fail-closed!
    ev_bad_order = CausalNewsEventV15(
        source="us_sec_8k",
        event_id="bad_arr",
        headline="Backdated arrival",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T14:55:00Z"),
        market="US",
        ticker="AAPL",
    )
    ok_ord, reason_ord = check_gate_qm4_causality(ev_bad_order, _ts_ns("2023-05-02T14:00:00Z"))
    assert not ok_ord and reason_ord == "arrival_before_pub"

    # 2. US DATE_ONLY_SHIFTED_T_PLUS_1 stamped Monday 2023-05-01T00:00:00Z enters TUESDAY, NOT MON!
    days_may = pd.bdate_range("2023-05-01", "2023-05-05")
    ep_may = np.array([(d.date() - dt.date(1970, 1, 1)).days for d in days_may], dtype=np.int64)
    ev_mon_date_only = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="mon_donly",
        headline="Monday date-only record",
        pub_ts_ns=_ts_ns("2023-05-01T00:00:00Z"),
        market="US",
        ticker="AAPL",
        precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        civil_date="2023-05-01",
    )
    s_idx_may = assign_causal_session_index_v15(
        ev_mon_date_only, session_epochs=ep_may, market="US"
    )
    assert s_idx_may == 1  # Index 1 == 2023-05-02 (Tuesday), NOT 0 (Monday 2023-05-01)!

    # 3. Mixed 2023-2024 grid under Mode A seal: ZERO event OR carry rows emitted in 2024!
    days_ye = [
        dt.date(2023, 12, 27),
        dt.date(2023, 12, 28),
        dt.date(2023, 12, 29),
        dt.date(2024, 1, 2),
        dt.date(2024, 1, 3),
    ]
    ep_ye = np.array([(d - dt.date(1970, 1, 1)).days for d in days_ye], dtype=np.int64)
    ev_pre_28 = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="dec28_ev",
        headline="AAPL year-end product launch beats expectations",
        pub_ts_ns=_ts_ns("2023-12-28T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-12-28T15:00:05Z"),
        market="US",
        ticker="AAPL",
    )
    ev_pre_29_late = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="dec29_late",
        headline="AAPL late Dec 29 note targeting Jan 2",
        pub_ts_ns=_ts_ns("2023-12-29T18:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-12-29T18:00:05Z"),
        market="US",
        ticker="AAPL",
    )
    csr_ye, _ = compute_quantmind_causal_v15_csr(
        [ev_pre_28, ev_pre_29_late],
        session_epochs=ep_ye,
        tickers=["AAPL"],
        market="US",
        seal_ts_ns=SEAL_TS_NS,
        decay_carry_sessions=21,
    )
    # Dec 29 (idx 2) receives Dec 28 event; Jan 2 (idx 3) & Jan 3 (idx 4) MUST have ZERO rows!
    assert csr_ye.indptr[3] - csr_ye.indptr[2] == 1
    assert csr_ye.indptr[4] - csr_ye.indptr[3] == 0
    assert csr_ye.indptr[5] - csr_ye.indptr[4] == 0
    assert csr_ye.stats["n_carry_rows_blocked_by_seal"] >= 1
    assert csr_ye.stats["max_emitted_row_cutoff_ts_ns"] < SEAL_TS_NS

    # 4. P1-19: Distinct instrument_types sharing ticker "XYZ" NEVER merge in CSR!
    ev_eq = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="xyz_eq",
        headline="XYZ Corp beats earnings and raises guidance",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker="XYZ",
        instrument_type="EQUITY_CS",
        sentiment_hint=0.9,
    )
    ev_etf = CausalNewsEventV15(
        source="us_news_benzinga",
        event_id="xyz_etf",
        headline="XYZ ETF plunges after redemptions and lawsuit",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker="XYZ",
        instrument_type="ETF",
        sentiment_hint=-0.9,
    )
    # 5. P1-19: Unresolved tickerless scraper NEVER touches MACRO_ROOT / ch18!
    ev_tickerless = CausalNewsEventV15(
        source="us_fnspid",
        event_id="scrap_none",
        headline="Unresolved tickerless market commentary",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker=None,
        is_macro=False,
    )
    ev_fake_macro = CausalNewsEventV15(
        source="us_fnspid",
        event_id="scrap_fake_macro",
        headline="Scraper claiming macro scope",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker=None,
        is_macro=True,
    )
    ev_real_fomc = CausalNewsEventV15(
        source="us_fomc",
        event_id="fomc_1",
        headline="Federal Reserve FOMC statement",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker=None,
        instrument_type="SINGLE_STOCK_US",
        is_macro=True,
    )
    assert classify_event_scope(ev_tickerless) == EventScope.QUARANTINED_AMBIGUOUS
    assert classify_event_scope(ev_fake_macro) == EventScope.QUARANTINED_AMBIGUOUS
    assert classify_event_scope(ev_real_fomc) == EventScope.MACRO_ROOT

    csr_no_macro, q_no = compute_quantmind_causal_v15_csr(
        [ev_eq, ev_etf, ev_tickerless, ev_fake_macro],
        session_epochs=ep_may,
        tickers=["XYZ", "XYZ"],
        instrument_types=["EQUITY_CS", "ETF"],
        market="US",
    )
    assert q_no.accounting["n_quarantined_unresolved_tickerless"] == 2
    assert csr_no_macro.stats["n_mapped_macro"] == 0
    # Two distinct CSR rows on session 1 (slot 0 EQUITY_CS positive, slot 1 ETF negative!)
    s1_lo, s1_hi = int(csr_no_macro.indptr[1]), int(csr_no_macro.indptr[2])
    assert s1_hi - s1_lo == 2
    assert csr_no_macro.asset_ids[s1_lo:s1_hi].tolist() == [0, 1]
    assert csr_no_macro.asset_uids is not None
    assert csr_no_macro.asset_uids[s1_lo] != csr_no_macro.asset_uids[s1_lo + 1]
    assert float(csr_no_macro.features[s1_lo, 12]) > 0.0
    assert float(csr_no_macro.features[s1_lo + 1, 12]) < 0.0
    assert float(csr_no_macro.features[s1_lo, 18]) == 0.0  # ZERO macro pollution from scraper!

    # Accredited FOMC event DOES populate ch18!
    csr_with_fomc, _ = compute_quantmind_causal_v15_csr(
        [ev_eq, ev_real_fomc],
        session_epochs=ep_may,
        tickers=["XYZ"],
        instrument_types=["EQUITY_CS"],
        market="US",
    )
    assert csr_with_fomc.stats["n_mapped_macro"] == 1
    assert float(csr_with_fomc.features[0, 18]) > 0.0


def test_p2_5_loo_centered_moments_catastrophic_cancellation() -> None:
    """P2-5: Centered Chan/Pebay LOO moments recover exact 1.58113883e-10 without cancellation!"""
    r = np.array([0.1, 0.1 - 2e-10, 0.1 - 1e-10, 0.1, 0.1 + 1e-10, 0.1 + 2e-10], dtype=np.float64)
    w = np.ones(6, dtype=np.float64)
    valid = np.ones(6, dtype=bool)
    f_ret, f_vol, status = compute_loo_return_and_vol_1d(r, w, valid, min_peers=5)
    assert np.all(status == PRESENCE_FRESH)
    # Peer set of element 0: [0.1-2e-10..0.1+2e-10] -> exact sample std = sqrt(2.5) * 1e-10
    expected_std = math.sqrt(2.5) * 1e-10
    assert abs(float(f_ret[0]) - 0.1) < 1e-15
    assert abs(float(f_vol[0]) - expected_std) < 1e-15


# ---------------------------------------------------------------------------
# Pass 2A-1 Surgical Regression Witnesses (ALL 16 Findings -> 0 P0 / 0 P1!)
# ---------------------------------------------------------------------------


def test_pass2a_p0_7_shiller_exact_120d_and_century_tape_strict_pit_exclusion(
    tmp_path: Path,
) -> None:
    """P0-7: Shiller elapsed lag == exact 120.000000d AND CenturyTape excludes revised CAPE."""
    from mars_titan.data.century_tape_v13 import _regime_frame

    # 1. 5A-P1-3: CenturyTapeConfig keeps exact V14 legacy non-breaking default (lag=1M &
    # included with shiller_cape_strict_pit_eligible=False), while v15_strict_pit() enforces
    # +4M (>= 120d) & excludes it!
    cfg_default = CenturyTapeConfig()
    assert cfg_default.include_revised_shiller_proxy is True
    assert cfg_default.shiller_cape_pit_lag_months == 1
    cfg_v15 = CenturyTapeConfig.v15_strict_pit()
    assert cfg_v15.include_revised_shiller_proxy is False
    assert cfg_v15.shiller_cape_pit_lag_months == 4
    cfg_ref = CenturyTapeConfig.reference()
    assert cfg_ref.include_revised_shiller_proxy is True
    assert cfg_ref.shiller_cape_pit_lag_months == 1

    # 2. Mutating shiller_ie_data_1871.parquet changes default strict PIT _regime_frame by 0.0!
    lake = tmp_path / "lake"
    sh_path = (
        lake / "century_pre2000" / "US" / "century_macro_1871" / "shiller_ie_data_1871.parquet"
    )
    sh_path.parent.mkdir(parents=True, exist_ok=True)
    months = [f"199{y}-{m:02d}" for y in range(5, 9) for m in range(1, 13)]
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1997-01-02", periods=60)]
    pd.DataFrame({"date": months, "cape": np.linspace(20.0, 35.0, len(months))}).to_parquet(
        sh_path, index=False
    )
    st_strict: dict[str, object] = {}
    reg_strict = _regime_frame(
        dates, lake, "US", st_strict, tmp_path, include_revised_shiller_proxy=False
    )
    assert st_strict["shiller_cape_excluded_strict_pit"] is True
    assert float(np.abs(reg_strict["century_shiller_cape_z"].to_numpy()).max()) == 0.0

    # Opt-in revised proxy mode DOES populate century_shiller_cape_z
    st_opt: dict[str, object] = {}
    reg_opt = _regime_frame(dates, lake, "US", st_opt, tmp_path, include_revised_shiller_proxy=True)
    assert st_opt["shiller_cape_excluded_strict_pit"] is False
    assert float(np.abs(reg_opt["century_shiller_cape_z"].to_numpy()).max()) > 0.0


def test_pass2a_p0_8_vintage_yoy_and_shocks_enforce_strict_pit_filter() -> None:
    """P0-8: Vintage YoY, Fisher real rates & shocks reject is_strict_pit_eligible=False rows."""
    obs_dates = [f"2022-{m:02d}-01" for m in range(1, 13)] + [
        f"2023-{m:02d}-01" for m in range(1, 7)
    ]
    rows = []
    for k, od in enumerate(obs_dates):
        rows.append(
            {
                "obs_date": od,
                "avail_ts_ns": _ts_ns("2023-07-20T13:30:00Z"),
                "value": 250.0 + 1.5 * k,
                "vintage_provenance": "REVISED_HISTORICAL_PROXY",
                "is_strict_pit_eligible": False,
            }
        )
    rev_vin = pd.DataFrame(rows)
    dec_dates = ["2023-08-01", "2023-09-01"]
    dec_ts = np.array([_ts_ns("2023-08-01T21:00:00Z"), _ts_ns("2023-09-01T21:00:00Z")])

    yoy, age = compute_same_vintage_pit_yoy(rev_vin, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy).all() and np.isnan(age).all()

    sh = compute_pit_release_innovation_shocks(rev_vin, dec_ts, strict_pit_only=True)
    assert sh["release_innovation_decayed"].isna().all()
    assert sh["revision_delta_decayed"].isna().all()

    dgs10 = pd.DataFrame(
        {
            "obs_date": ["2023-07-31"],
            "avail_ts_ns": [_ts_ns("2023-08-01T13:30:00Z")],
            "value": [4.0],
            "is_strict_pit_eligible": [True],
        }
    )
    comp = compute_pit_macro_composites(
        dec_dates, {"DGS10": dgs10}, vintage_frames={"CPIAUCSL": rev_vin}, strict_pit_only=True
    )
    assert comp["cpi_yoy_pit"].isna().all()
    assert comp["real_rate_10y_pit_fisher_dec"].isna().all()
    assert comp["cpiaucsl_release_innov"].isna().all()


def test_pass2a_p0_9_century_stratum_boundary_reset_zero_kf_bleed(tmp_path: Path) -> None:
    """P0-9: Extreme pre-1962 KF RANA (+1000 vs -1000) causes 0.000e+00 bleed on equity day 1."""
    kf_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1961-10-02", periods=40)]
    eq_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1962-01-02", periods=30)]

    def _run_with_kf_sign(sign: float) -> pd.DataFrame:
        rows = []
        for d in kf_dates:
            for k in range(6):
                rows.append(
                    {
                        "date": d,
                        "asset": f"KF_{k}",
                        "asset_tier": "kf_ind49",
                        "ret_1d": sign * (0.04 + 0.002 * k),
                    }
                )
        for idx, d in enumerate(eq_dates):
            for k in range(8):
                rows.append(
                    {
                        "date": d,
                        "asset": f"STK_{k}",
                        "asset_tier": "us_individual_1962_1999",
                        "ret_1d": 0.005 * ((-1) ** (idx + k)) + 0.001 * k,
                    }
                )
        p = tmp_path / f"cent_{'pos' if sign > 0 else 'neg'}.parquet"
        pd.DataFrame(rows).to_parquet(p, index=False)
        df_out, _ = compute_century_parquet_causal_derived_indices(p, "US")
        return df_out

    df_pos = _run_with_kf_sign(+1.0)
    df_neg = _run_with_kf_sign(-1.0)
    eq_pos = df_pos.loc[df_pos["date"] >= "1962-01-02"].reset_index(drop=True)
    eq_neg = df_neg.loc[df_neg["date"] >= "1962-01-02"].reset_index(drop=True)
    for col in ("mcclellan_osc", "vol_cc_21d_ann", "rough_vol_hurst_q2", "mkt_amihud_z252"):
        np.testing.assert_array_equal(
            np.nan_to_num(eq_pos[col].to_numpy(), nan=-999.0),
            np.nan_to_num(eq_neg[col].to_numpy(), nan=-999.0),
        )


def test_pass2a_p0_10_loo_downdate_cancellation_fail_closed_and_peer_fallback() -> None:
    """P0-10: Astra witness [1.0, 0.1, 0.1+-1e-10, 0.1+-2e-10] fails closed without peers."""
    expected_std = math.sqrt(2.5) * 1e-10
    for shift in (0.0, 100.0):
        r = (
            np.array(
                [1.0, 0.1, 0.1 + 1e-10, 0.1 - 1e-10, 0.1 + 2e-10, 0.1 - 2e-10], dtype=np.float64
            )
            + shift
        )
        w = np.ones(6, dtype=np.float64)
        valid = np.ones(6, dtype=bool)
        st = compute_session_loo_sufficient_stats(r, w, valid)

        # Without peer arrays: MUST NOT return cancelled 0.0 as PRESENCE_FRESH!
        no_peers = reconstruct_asset_loo_from_sufficient_stats(
            count=int(st["count"]),
            sum_w=float(st["sum_w"]),
            mean=float(st["mean"]),
            m2=float(st["m2"]),
            sum_wr=float(st["sum_wr"]),
            sum_abs_wr=float(st["sum_abs_wr"]),
            asset_r=float(r[0]),
            asset_w=1.0,
            asset_in_support=True,
            min_peers=5,
        )
        assert math.isnan(no_peers["loo_vol"])
        assert no_peers["presence_i8"] == PRESENCE_STALE_PIT
        assert no_peers["vol_cancellation_detected"] is True
        assert no_peers["needs_exact_peer_recompute"] is True

        # With peer arrays: recovers exact 1.58113883e-10 & PRESENCE_FRESH!
        with_peers = reconstruct_asset_loo_from_sufficient_stats(
            count=int(st["count"]),
            sum_w=float(st["sum_w"]),
            mean=float(st["mean"]),
            m2=float(st["m2"]),
            sum_wr=float(st["sum_wr"]),
            sum_abs_wr=float(st["sum_abs_wr"]),
            asset_r=float(r[0]),
            asset_w=1.0,
            asset_in_support=True,
            min_peers=5,
            peer_returns=r,
            peer_weights=w,
            peer_valid=valid,
            subject_index=0,
        )
        assert with_peers["presence_i8"] == PRESENCE_FRESH
        assert with_peers["needs_exact_peer_recompute"] is False
        tol = 1e-15 if shift == 0.0 else 1e-14
        assert abs(with_peers["loo_vol"] - expected_std) < tol


def test_pass2a_2a_p0_3_century_ohlcv_vol_zero_future_count_guard(tmp_path: Path) -> None:
    """2A-P0-3: 29 vs 30 century OHLCV sessions give 0.000e+00 drift on session 21 vol."""
    dates30 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1962-02-01", periods=30)]

    def _run_n(n_days: int) -> pd.DataFrame:
        ds = dates30[:n_days]
        cent_rows = [
            {
                "date": d,
                "asset": f"S{k}",
                "asset_tier": "us_individual_1962_1999",
                "ret_1d": 0.001 * (k + 1),
            }
            for d in ds
            for k in range(6)
        ]
        ohlcv_rows = [
            {
                "ticker": f"S{k}",
                "session_date": d,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0 + 0.05 * i,
                "volume": 10_000.0,
            }
            for i, d in enumerate(ds)
            for k in range(6)
        ]
        cp = tmp_path / f"c_{n_days}.parquet"
        op = tmp_path / f"o_{n_days}.parquet"
        pd.DataFrame(cent_rows).to_parquet(cp, index=False)
        pd.DataFrame(ohlcv_rows).to_parquet(op, index=False)
        df_out, _ = compute_century_parquet_causal_derived_indices(
            cp, "US", ohlcv_1962_1999_parquet=op
        )
        return df_out

    d29 = _run_n(29)
    d30 = _run_n(30)
    assert np.isfinite(d29["vol_pk_21d_ann"].iloc[25])
    for col in ("vol_pk_21d_ann", "vol_gk_21d_ann", "vol_rs_21d_ann", "vol_yz_21d_ann"):
        np.testing.assert_array_equal(
            np.nan_to_num(d29[col].to_numpy()[:29], nan=-999.0),
            np.nan_to_num(d30[col].to_numpy()[:29], nan=-999.0),
        )


def test_pass2a_p1_9_alfred_quarterly_monthly_cadence_and_row_metadata(tmp_path: Path) -> None:
    """P1-9: ALFRED schedule uses quarterly (to 2019) + monthly (2020+) and emits row flags."""
    sched = build_alfred_vintage_schedule("CPIAUCSL", today=dt.date(2023, 12, 29))
    y2010 = [d for d in sched if d.startswith("2010-")]
    y2021 = [d for d in sched if d.startswith("2021-")]
    assert y2010 == ["2010-03-20", "2010-06-20", "2010-09-20", "2010-12-20"]
    assert len(y2021) == 12 and y2021[0] == "2021-01-20" and y2021[-1] == "2021-12-20"

    def _mock(url: str) -> tuple[int, bytes, str]:
        if "vintage_date=2023-12-20" in url:
            return 200, b"observation_date,CPIAUCSL\n2023-11-01,307.0\n", ""
        return 404, b"", "skip"

    harvest_alfred_pit_vintages(
        tmp_path / "modeA",
        mode_b_root=None,
        series_ids=("CPIAUCSL",),
        fetch_fn=_mock,
        today=dt.date(2023, 12, 29),
    )
    df_v = pd.read_parquet(tmp_path / "modeA" / "macro_alfred_pit" / "CPIAUCSL_vintages.parquet")
    assert (df_v["api_release_ledger_used"] == False).all()  # noqa: E712
    assert (df_v["vintage_cadence"] == "sampled_quarterly_to_2019_monthly_day20_2020_plus").all()


def test_pass2a_p1_12_qis_exact_spec_eigenvalues_witnesses() -> None:
    """P1-12: Exact §13.3 L815-823 QIS eigenvalue parity on BOTH Astra witnesses!"""
    # Witness 1 (p <= n_eff): lam=(1, 4), n_eff=4 -> (1.57218639, 3.42781361)
    d1 = qis_shrink_eigenvalues_fp64(np.array([1.0, 4.0]), n_eff=4, eig_floor=1e-6)
    assert d1[0] == pytest.approx(1.57218639, abs=1e-6)
    assert d1[1] == pytest.approx(3.42781361, abs=1e-6)
    assert float(d1.sum()) == pytest.approx(5.0, abs=1e-12)

    # Witness 2 (p > n_eff): lam=(0, 1, 9), n_eff=2 -> raw positive (1.03813384, 5.40879989)
    d2, raw2 = qis_shrink_eigenvalues_fp64(
        np.array([0.0, 1.0, 9.0]), n_eff=2, eig_floor=1e-6, return_raw=True
    )
    assert raw2[1] == pytest.approx(1.03813384, abs=1e-6)
    assert raw2[2] == pytest.approx(5.40879989, abs=1e-6)
    assert float(d2.sum()) == pytest.approx(10.0, abs=1e-12)
    assert d2[0] <= d2[1] <= d2[2] and d2[0] >= 1e-6


def test_pass2a_p1_14_amihud_undeflated_never_fresh_and_basis_tracked() -> None:
    """P1-14: Undeflated Amihud is NEVER PRESENCE_FRESH; CPI-deflated IS REAL_CPI_DEFLATED."""
    rng = np.random.default_rng(144)
    ret = rng.normal(0.0, 0.01, size=(30, 5))
    dv = rng.uniform(1e6, 1e7, size=(30, 5))
    tm = np.ones((30, 5), dtype=bool)
    cpi = np.full(30, 250.0, dtype=np.float64)

    nom = compute_amihud_illiquidity(ret, dv, tm, window=21, cpi_pit=None)
    assert (nom["mkt_presence_i8"] == PRESENCE_STALE_PIT).all()
    assert (nom["mkt_absent_reason_u8"] == ABSENT_DATA_MISSING).all()
    assert (nom["amihud_currency_basis"] == "NOMINAL_UNDEFLATED").all()

    real = compute_amihud_illiquidity(ret, dv, tm, window=21, cpi_pit=cpi)
    assert real["mkt_presence_i8"][-1] == PRESENCE_FRESH
    assert real["mkt_absent_reason_u8"][-1] == ABSENT_OK
    assert real["amihud_currency_basis"][-1] == "REAL_CPI_DEFLATED"


def test_pass2a_p1_16_flat_positive_history_breakout_nh_nl() -> None:
    """P1-16: 252-day flat positive stock breaking to 101.0 counts as NH (+1.0), NOT NaN!"""
    t_len = 255
    px = np.full((t_len, 1), 100.0, dtype=np.float64)
    px[252, 0] = 101.0  # strict new 52-week high after 252 flat days!
    px[253, 0] = 101.0  # repeating high -> 0.0
    px[254, 0] = 99.0  # strict new 52-week low -> -1.0
    ret = np.zeros_like(px)
    ret[1:] = px[1:] / px[:-1] - 1.0
    tm = np.ones_like(px, dtype=bool)
    br = compute_market_breadth(ret, px, tm, ma_windows=(20,), nhnl_window=252)
    assert br["nh_nl_spread"].iloc[252] == pytest.approx(1.0, abs=1e-12)
    assert br["nh_nl_spread"].iloc[253] == pytest.approx(0.0, abs=1e-12)
    assert br["nh_nl_spread"].iloc[254] == pytest.approx(-1.0, abs=1e-12)


def test_pass2a_p1_17_stitcher_fail_closed_and_vix1d_post_inception_missing() -> None:
    """P1-17: Stitcher fails closed on missing status; post-inception VIX1D gap is DATA_MISSING."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p17", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    c_df = pd.DataFrame({"market": ["US"], "date": ["1999-12-31"], "mkt_ret_ew": [0.01]})
    m_df = pd.DataFrame({"market": ["US"], "date": ["2000-01-03"], "mkt_ret_ew": [0.02]})
    stitched = cli_mod._stitch_continuous_indices(c_df, m_df, "US")
    assert (stitched["liquidity_presence_i8"].to_numpy() == PRESENCE_STALE_PIT).all()
    assert (stitched["liquidity_absent_reason_u8"].to_numpy() == ABSENT_DATA_MISSING).all()

    # Pre-inception (2023-04-21) -> ERA_ABSENT (-1/6); post-inception gap (2023-05-02) -> STALE/8!
    vix9d_df = pd.DataFrame(
        {
            "obs_date": ["2023-04-21", "2023-05-02"],
            "avail_ts_ns": [_ts_ns("2023-04-21T20:00:00Z"), _ts_ns("2023-05-02T20:00:00Z")],
            "value": [15.0, 16.0],
            "is_strict_pit_eligible": [True, True],
        }
    )
    vix1d_df = pd.DataFrame(
        {
            "obs_date": ["2023-04-25"],
            "avail_ts_ns": [_ts_ns("2023-04-25T20:00:00Z")],
            "value": [np.nan],  # invalid/missing post-inception!
            "is_strict_pit_eligible": [True],
        }
    )
    vix_df = pd.DataFrame(
        {
            "obs_date": ["2023-04-21", "2023-05-02"],
            "avail_ts_ns": [_ts_ns("2023-04-21T20:00:00Z"), _ts_ns("2023-05-02T20:00:00Z")],
            "value": [17.0, 18.0],
            "is_strict_pit_eligible": [True, True],
        }
    )
    comp = compute_pit_macro_composites(
        ["2023-04-21", "2023-05-02"],
        {"VIX": vix_df, "VIX9D": vix9d_df, "VIX1D": vix1d_df},
        rv_21d_ann=np.array([0.15, 0.16]),
        strict_pit_only=True,
    )
    assert int(comp["vix1d_presence_i8"].iloc[0]) == PRESENCE_ERA_ABSENT
    assert int(comp["vix1d_absent_reason_u8"].iloc[0]) == ABSENT_ERA_ABSENT
    assert int(comp["vix1d_presence_i8"].iloc[1]) == PRESENCE_STALE_PIT
    assert int(comp["vix1d_absent_reason_u8"].iloc[1]) == ABSENT_DATA_MISSING
    assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[0]) == PRESENCE_ERA_ABSENT
    assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[1]) == PRESENCE_STALE_PIT
    assert int(comp["vix_ts_9d_1d_absent_reason_u8"].iloc[1]) == ABSENT_DATA_MISSING


def test_pass2a_p1_18_and_p1_19_quantmind_62bit_uid_ambiguous_and_cutoff_seal() -> None:
    """P1-19 (now P0) + P1-18: strict 62-bit UID, ambiguous ticker fail-closed, cutoff vs date."""
    # 1. Exact 62-bit AssetUIDRegistry parity (P1-19 / P0: AAPL == 0x1192001181e8213c!)
    uid = compute_event_asset_uid("US", "EQUITY_CS", "AAPL")
    expected = build_equity_asset_descriptor("US", "AAPL").asset_uid
    assert uid == expected == 0x1192001181E8213C
    assert 0 <= uid <= ASSET_UID_MASK_62
    assert uid != compute_event_asset_uid("US", "ETF", "AAPL")

    # 2. Ambiguous multi-UID same-(market, instrument_type, ticker) without asset_uid fails closed!
    ep = np.array(
        [
            (dt.date(2023, 5, 1) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 5, 2) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int32,
    )
    ev_ambig = CausalNewsEventV15(
        source="us_benzinga",
        event_id="ambig_1",
        headline="Ambiguous ticker with no asset_uid",
        pub_ts_ns=_ts_ns("2023-05-01T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-05-01T15:00:01Z"),
        market="US",
        ticker="DUP",
        instrument_type="EQUITY_CS",
        asset_uid=None,
    )
    csr, _ = compute_quantmind_causal_v15_csr(
        [ev_ambig],
        session_epochs=ep,
        tickers=["DUP", "DUP"],
        instrument_types=["EQUITY_CS", "EQUITY_CS"],
        asset_uids=np.array([101, 202], dtype=np.int64),
        market="US",
    )
    assert csr.stats["n_events_blocked_ambiguous_ticker"] == 1
    assert csr.stats["n_mapped_asset"] == 0 and len(csr.asset_ids) == 0

    # 3. P1-18: Post-seal civil date 2024-01-02 with pre-seal custom cutoff raises ValueError!
    ep_2024 = np.array(
        [(dt.date(2024, 1, 2) - dt.date(1970, 1, 1)).days],
        dtype=np.int32,
    )
    with pytest.raises(ValueError, match="contradicts civil date"):
        compute_quantmind_causal_v15_csr(
            [],
            session_epochs=ep_2024,
            tickers=["AAPL"],
            market="US",
            session_cutoff_ts_ns=np.array([_ts_ns("2023-12-29T20:00:00Z")], dtype=np.int64),
            seal_ts_ns=SEAL_TS_NS,
        )

    # 4. Pass 2A-2 addendum (#1651): inactive macro ch18 & ALL inactive channels 0..23 -> exact 0.0!
    rng = np.random.default_rng(1651)
    n_fit = 80
    x_fit = np.zeros((n_fit, 24), dtype=np.float64)
    m_fit = np.zeros((n_fit, 2), dtype=np.uint8)
    # First 40 rows: active event + active macro (shifted around +5.0) + active carry
    x_fit[:40, :18] = rng.normal(2.0, 0.5, size=(40, 18))
    x_fit[:40, 18] = rng.normal(5.0, 0.4, size=40)
    x_fit[:40, 19:] = rng.normal(1.5, 0.3, size=(40, 5))
    m_fit[:40, 0] = 1
    m_fit[:40, 1] = 1
    # Last 40 rows: completely inactive (raw == 0.0, mask == [0, 0])
    scaler = fit_quantmind_v15_asinh_scaler(x_fit, m_fit, min_active_obs=32)
    z_out = scaler.transform(x_fit, m_fit)
    # ALL 24 channels 0..23 must scale to exact 0.0 when inactive!
    assert float(np.abs(z_out[40:, :]).max()) == 0.0
    assert float(np.abs(z_out[:40, 18]).max()) > 0.0  # active macro rows remain scaled!


def test_pass2a_2a_p1_2_audit_mode_a_fail_closed_empty_and_stale(tmp_path: Path) -> None:
    """2A-P1-2: _audit_mode_a_directory fails closed on empty dir / missing required / stale."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p12", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    empty_dir = tmp_path / "empty_modeA"
    empty_dir.mkdir()
    aud_empty = cli_mod._audit_mode_a_directory(empty_dir)
    assert aud_empty["seal_passed"] is False and aud_empty["n_parquets_checked"] == 0

    # Fresh parquet + stale leftover parquet -> stale excluded from manifest!
    fresh_p = empty_dir / "fresh.parquet"
    stale_p = empty_dir / "stale_leftover.parquet"
    pd.DataFrame({"date": ["2023-12-29"], "avail_ts_ns": [SEAL_TS_NS - 10]}).to_parquet(
        fresh_p, index=False
    )
    pd.DataFrame({"date": ["2023-12-28"], "avail_ts_ns": [SEAL_TS_NS - 20]}).to_parquet(
        stale_p, index=False
    )
    aud_tracked = cli_mod._audit_mode_a_directory(
        empty_dir,
        expected_rel_paths={"fresh.parquet"},
        required_rel_paths={"fresh.parquet"},
    )
    assert aud_tracked["seal_passed"] is True
    assert list(aud_tracked["files"]) == ["fresh.parquet"]
    assert aud_tracked["untracked_stale_parquets"] == ["stale_leftover.parquet"]

    # Missing required parquet -> seal_passed=False!
    aud_miss = cli_mod._audit_mode_a_directory(
        empty_dir,
        expected_rel_paths={"fresh.parquet"},
        required_rel_paths={"fresh.parquet", "missing_required.parquet"},
    )
    assert aud_miss["seal_passed"] is False


# ===========================================================================
# 10. Pass 3A-1 Final Surgical Closures (Exact Astra Counterexamples)
# ===========================================================================


def test_pass3a_p0_8_missing_provenance_and_string_false_rejected() -> None:
    """P0-8: Missing eligibility/provenance columns and string 'False' fail closed in strict PIT."""
    months = [f"2022-{m:02d}-01" for m in range(1, 13)] + ["2023-01-01", "2023-02-01"]
    v1_ts = _ts_ns("2023-02-15T14:00:00Z")
    v2_ts = _ts_ns("2023-03-15T14:00:00Z")
    base_rows = [
        {"avail_ts_ns": v1_ts, "obs_date": od, "value": 100.0 + float(i)}
        for i, od in enumerate(months[:13])
    ] + [
        {"avail_ts_ns": v2_ts, "obs_date": od, "value": 100.0 + float(i)}
        for i, od in enumerate(months[:14])
    ]
    dec_ts = np.array([_ts_ns("2023-03-20T21:00:00Z")], dtype=np.int64)

    # 1. Missing provenance/eligibility columns MUST fail closed -> all NaN!
    df_missing = pd.DataFrame(base_rows)
    yoy_m, _ = compute_same_vintage_pit_yoy(df_missing, dec_ts, strict_pit_only=True)
    sh_m = compute_pit_release_innovation_shocks(df_missing, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy_m[0])
    assert np.isnan(sh_m["release_innovation_raw"].iloc[0])
    assert _align_pit_cpi_or_fx(dec_ts, df_missing, strict_pit_only=True) is None

    # 2. String "False" in is_strict_pit_eligible MUST NOT convert to True via bool("False")!
    df_str_false = pd.DataFrame(base_rows)
    df_str_false["is_strict_pit_eligible"] = "False"
    df_str_false["vintage_provenance"] = "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"
    yoy_sf, _ = compute_same_vintage_pit_yoy(df_str_false, dec_ts, strict_pit_only=True)
    sh_sf = compute_pit_release_innovation_shocks(df_str_false, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy_sf[0])
    assert np.isnan(sh_sf["release_innovation_raw"].iloc[0])
    assert _align_pit_cpi_or_fx(dec_ts, df_str_false, strict_pit_only=True) is None

    # 3. Macro composite rejects untagged / string-"False" series & vintages!
    dgs10_untagged = pd.DataFrame(
        {
            "obs_date": ["2023-03-20"],
            "avail_ts_ns": [_ts_ns("2023-03-20T21:00:00Z")],
            "value": [3.5],
        }
    )
    comp = compute_pit_macro_composites(
        ["2023-03-20"],
        {"DGS10": dgs10_untagged},
        vintage_frames={"CPIAUCSL": df_str_false},
        strict_pit_only=True,
    )
    assert np.isnan(comp["dgs10"].iloc[0])
    assert np.isnan(comp["cpi_yoy_pit"].iloc[0])
    assert np.isnan(comp["real_rate_10y_pit_fisher_dec"].iloc[0])


def test_pass3a_p0_9_untagged_mixed_pre_post_1962_us_century_fails_closed(tmp_path: Path) -> None:
    """P0-9: Removing asset_tier from a mixed pre/post-1962 US century parquet raises ValueError."""
    rows = [
        {"date": "1961-12-28", "asset": "KF_PORT1", "ret_1d": 0.02},
        {"date": "1961-12-29", "asset": "KF_PORT1", "ret_1d": 0.02},
        {"date": "1962-01-03", "asset": "IBM", "ret_1d": 0.00},
        {"date": "1962-01-04", "asset": "IBM", "ret_1d": 0.01},
    ]
    p_untagged = tmp_path / "us_untagged_mixed.parquet"
    pd.DataFrame(rows).to_parquet(p_untagged, index=False)
    with pytest.raises(ValueError, match="FM-8 stratum isolation"):
        compute_century_parquet_causal_derived_indices(p_untagged, "US")

    # Tagged equivalent isolates KF RANA=+1000 vs -1000 -> 0.000e+00 bleed on 1962-01-03 McClellan!
    for kf_sign in (+0.02, -0.02):
        tagged_rows = [
            {
                "date": "1961-12-28",
                "asset": "KF_PORT1",
                "ret_1d": kf_sign,
                "asset_tier": "crsp_zero_survivorship_1926",
            },
            {
                "date": "1961-12-29",
                "asset": "KF_PORT1",
                "ret_1d": kf_sign,
                "asset_tier": "crsp_zero_survivorship_1926",
            },
            {"date": "1962-01-03", "asset": "IBM", "ret_1d": 0.00, "asset_tier": "stock_us"},
            {"date": "1962-01-04", "asset": "IBM", "ret_1d": 0.01, "asset_tier": "stock_us"},
        ]
        p_t = tmp_path / f"us_tagged_{'pos' if kf_sign > 0 else 'neg'}.parquet"
        pd.DataFrame(tagged_rows).to_parquet(p_t, index=False)
        out_t, _ = compute_century_parquet_causal_derived_indices(p_t, "US")
        row_62 = out_t.loc[out_t["date"] == "1962-01-03"].iloc[0]
        assert float(row_62["mcclellan_osc"]) == 0.0


def test_pass3a_p1_10_eastmoney_dividend_null_notice_quarantined_and_publish_ceiling() -> None:
    """P1-10 / P0: Dividend with Jan-10 plan, null NOTICE_DATE, Oct-16 PUBLISH_DATE quarantined."""
    df_null_notice = pd.DataFrame(
        {
            "SECUCODE": ["000001.SZ"],
            "PLAN_NOTICE_DATE": ["2023-01-10"],
            "NOTICE_DATE": [None],
            "PUBLISH_DATE": ["2023-10-16"],
            "EX_DIVIDEND_DATE": ["2023-10-25"],
            "PRETAX_BONUS_RMB": [1.20],
        }
    )
    clean_null, rep_null = sanitize_eastmoney_dataframe(
        df_null_notice, "dividends", mode="modeA_pre2024"
    )
    assert len(clean_null) == 0
    assert rep_null.rows_quarantined_undated == 1

    # When NOTICE_DATE is present (2023-01-10) but PUBLISH_DATE is later (2023-10-16),
    # availability MUST wait until after max(NOTICE_DATE, PUBLISH_DATE) -> >= 2023-10-17!
    df_late_pub = pd.DataFrame(
        {
            "SECUCODE": ["000001.SZ"],
            "PLAN_NOTICE_DATE": ["2023-01-05"],
            "NOTICE_DATE": ["2023-01-10"],
            "PUBLISH_DATE": ["2023-10-16"],
            "EX_DIVIDEND_DATE": ["2023-10-25"],
            "PRETAX_BONUS_RMB": [1.20],
        }
    )
    clean_pub, rep_pub = sanitize_eastmoney_dataframe(
        df_late_pub, "dividends", mode="modeA_pre2024"
    )
    assert len(clean_pub) == 1 and rep_pub.rows_quarantined_undated == 0
    assert str(clean_pub["avail_date"].iloc[0]) >= "2023-10-17"


def test_pass3a_3a_p0_1_century_ind49_63_vs_64_rows_zero_drift(tmp_path: Path) -> None:
    """3A-P0-1: Extending ind49 from 63 rows to 64 rows yields 0.000e+00 drift on index 21."""
    bdays = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1963-01-02", periods=64)]
    c_rows = [
        {"date": d, "asset": "IBM", "ret_1d": 0.001 * ((i % 5) - 2), "asset_tier": "stock_us"}
        for i, d in enumerate(bdays)
    ]
    # Two identical, varying portfolio series -> exact correlation 1.0 on every 21d window!
    series_vals = np.sin(np.arange(64, dtype=np.float64) * 0.4) * 0.02
    ind_df_64 = pd.DataFrame({"date": bdays, "P1": series_vals, "P2": series_vals})

    p_c63 = tmp_path / "c63.parquet"
    p_c64 = tmp_path / "c64.parquet"
    p_i63 = tmp_path / "i63.parquet"
    p_i64 = tmp_path / "i64.parquet"
    pd.DataFrame(c_rows[:63]).to_parquet(p_c63, index=False)
    pd.DataFrame(c_rows).to_parquet(p_c64, index=False)
    ind_df_64.iloc[:63].to_parquet(p_i63, index=False)
    ind_df_64.to_parquet(p_i64, index=False)

    out63, _ = compute_century_parquet_causal_derived_indices(
        p_c63, "US", ind49_parquet=p_i63, ind49_units="decimal", ind49_declared_cols=("P1", "P2")
    )
    out64, _ = compute_century_parquet_causal_derived_indices(
        p_c64, "US", ind49_parquet=p_i64, ind49_units="decimal", ind49_declared_cols=("P1", "P2")
    )
    assert out63["rho_bar_21d"].iloc[21] == pytest.approx(1.0, abs=1e-12)
    assert out64["rho_bar_21d"].iloc[21] == pytest.approx(1.0, abs=1e-12)
    assert abs(float(out64["rho_bar_21d"].iloc[21]) - float(out63["rho_bar_21d"].iloc[21])) == 0.0


def test_pass3a_p1_14_and_p1_16_cn_partial_cpi_basis_and_single_asset_nh_nl(
    tmp_path: Path,
) -> None:
    """P1-14 + P1-16: CN CPI-only without FX labeled CPI_DEFLATED_NO_FX; 1-asset NH-NL == +1.0."""
    # Build minimal synthetic CN panel (6 assets for Amihud >= 5 eligibility, 15 sessions)
    n_t, n_n = 15, 6
    bdays = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-02", periods=n_t)]
    ep = np.array(
        [(dt.date.fromisoformat(d) - dt.date(1970, 1, 1)).days for d in bdays], dtype=np.int32
    )
    cn_dir = tmp_path / "panel_cn"
    cn_dir.mkdir()
    np.save(cn_dir / "session_epochs.npy", ep)
    (cn_dir / "tickers.json").write_text(
        json.dumps([f"60000{i}.SH" for i in range(n_n)]), encoding="utf-8"
    )
    close = np.full((n_t, n_n), 10.0, dtype=np.float32)
    for t in range(1, n_t):
        close[t, :] = close[t - 1, :] * (1.0 + 0.01 * ((t % 3) - 1))
    np.save(cn_dir / "close_adj.npy", close)
    np.save(cn_dir / "open_adj.npy", close)
    np.save(cn_dir / "high_adj.npy", close * 1.01)
    np.save(cn_dir / "low_adj.npy", close * 0.99)
    np.save(cn_dir / "dollar_vol_raw.npy", np.full((n_t, n_n), 1e6, dtype=np.float32))
    np.save(cn_dir / "adv_usd.npy", np.full((n_t, n_n), 1e6, dtype=np.float32))
    np.save(cn_dir / "traded_mask.npy", np.ones((n_t, n_n), dtype=np.bool_))

    cpi_df = pd.DataFrame(
        {
            "obs_date": ["2019-12-01"],
            "vintage_date": ["2019-12-31"],
            "avail_ts_ns": [_ts_ns("2020-01-01T14:30:00Z")],
            "value": [258.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )
    df_cn, _ = compute_panel_causal_derived_indices(
        cn_dir, "CN", cpi_pit_frame=cpi_df, fx_to_base_pit_frame=None
    )
    # P1-14: CPI was applied without FX -> MUST be CPI_DEFLATED_NO_FX (NEVER NOMINAL_UNDEFLATED!)
    assert (df_cn["amihud_currency_basis"] == "CPI_DEFLATED_NO_FX").all()
    assert (df_cn["liquidity_presence_i8"] == PRESENCE_STALE_PIT).all()
    assert (df_cn["liquidity_absent_reason_u8"] == ABSENT_DATA_MISSING).all()

    # P1-16: Single-asset modern panel (N=1) with 252 closes at 100.0 and day 252 at 101.0 -> +1.0!
    n_t1 = 253
    bdays1 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-01-02", periods=n_t1)]
    ep1 = np.array(
        [(dt.date.fromisoformat(d) - dt.date(1970, 1, 1)).days for d in bdays1], dtype=np.int32
    )
    p1_dir = tmp_path / "panel_us_1asset"
    p1_dir.mkdir()
    np.save(p1_dir / "session_epochs.npy", ep1)
    (p1_dir / "tickers.json").write_text(json.dumps(["AAPL"]), encoding="utf-8")
    c1 = np.full((n_t1, 1), 100.0, dtype=np.float32)
    c1[252, 0] = 101.0
    np.save(p1_dir / "close_adj.npy", c1)
    np.save(p1_dir / "open_adj.npy", c1)
    np.save(p1_dir / "high_adj.npy", c1)
    np.save(p1_dir / "low_adj.npy", c1)
    np.save(p1_dir / "dollar_vol_raw.npy", np.full((n_t1, 1), 1e7, dtype=np.float32))
    np.save(p1_dir / "adv_usd.npy", np.full((n_t1, 1), 1e7, dtype=np.float32))
    np.save(p1_dir / "traded_mask.npy", np.ones((n_t1, 1), dtype=np.bool_))

    df_1, _ = compute_panel_causal_derived_indices(p1_dir, "US")
    assert df_1["nh_nl_spread"].iloc[252] == pytest.approx(1.0, abs=1e-12)


def test_pass3a_p1_17_vix1d_positive_then_missing_gap_marked_stale_not_fresh() -> None:
    """P1-17: Positive VIX1D quote followed by missing quote is STALE_PIT/DATA_MISSING."""
    dates = ["2023-04-21", "2023-04-25", "2023-04-26"]
    vix_df = pd.DataFrame(
        {
            "obs_date": dates,
            "avail_ts_ns": [_ts_ns(f"{d}T21:00:00Z") for d in dates],
            "value": [17.0, 18.0, 19.0],
            "is_strict_pit_eligible": [True, True, True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"] * 3,
        }
    )
    vix9d_df = pd.DataFrame(
        {
            "obs_date": dates,
            "avail_ts_ns": [_ts_ns(f"{d}T21:00:00Z") for d in dates],
            "value": [15.0, 16.0, 16.5],
            "is_strict_pit_eligible": [True, True, True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"] * 3,
        }
    )
    # VIX1D has a valid positive quote on 2023-04-25, then MISSING (NaN) on 2023-04-26!
    vix1d_df = pd.DataFrame(
        {
            "obs_date": ["2023-04-25", "2023-04-26"],
            "avail_ts_ns": [_ts_ns("2023-04-25T21:00:00Z"), _ts_ns("2023-04-26T21:00:00Z")],
            "value": [14.0, np.nan],
            "is_strict_pit_eligible": [True, True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE", "TRUE_PIT_MARKET_PRICE"],
        }
    )
    for rv in (np.array([0.15, 0.16, 0.17]), None):
        comp = compute_pit_macro_composites(
            dates,
            {"VIX": vix_df, "VIX9D": vix9d_df, "VIX1D": vix1d_df},
            rv_21d_ann=rv,
            strict_pit_only=True,
        )
        # Day 0 (pre-launch): ERA_ABSENT (-1/6)
        assert int(comp["vix1d_presence_i8"].iloc[0]) == PRESENCE_ERA_ABSENT
        assert int(comp["vix1d_absent_reason_u8"].iloc[0]) == ABSENT_ERA_ABSENT
        # Day 1 (same-day positive print): FRESH (+1/0)
        assert int(comp["vix1d_presence_i8"].iloc[1]) == PRESENCE_FRESH
        assert int(comp["vix1d_absent_reason_u8"].iloc[1]) == ABSENT_OK
        assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[1]) == PRESENCE_FRESH
        # Day 2 (post-launch gap after valid print): STALE_PIT (0) / DATA_MISSING (8)!
        assert int(comp["vix1d_presence_i8"].iloc[2]) == PRESENCE_STALE_PIT
        assert int(comp["vix1d_absent_reason_u8"].iloc[2]) == ABSENT_DATA_MISSING
        assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[2]) == PRESENCE_STALE_PIT
        assert int(comp["vix_ts_9d_1d_absent_reason_u8"].iloc[2]) == ABSENT_DATA_MISSING
        assert np.isnan(comp["vix_ts_9d_1d"].iloc[2])


def test_pass3a_p1_18_local_market_civil_day_cutoff_rejects_adjacent_day() -> None:
    """P1-18: US 2023-06-05 rejects 2023-06-06T09:30:00Z (June 6 05:30 EDT, next NY civil day!)."""
    ep = np.array([(dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days], dtype=np.int32)
    with pytest.raises(ValueError, match="contradicts civil date"):
        compute_quantmind_causal_v15_csr(
            [],
            session_epochs=ep,
            tickers=["AAPL"],
            market="US",
            session_cutoff_ts_ns=np.array([_ts_ns("2023-06-06T09:30:00Z")], dtype=np.int64),
        )
    # Legitimate US 2023-06-05 16:00 EDT == 2023-06-05T20:00:00Z passes cleanly!
    csr, _ = compute_quantmind_causal_v15_csr(
        [],
        session_epochs=ep,
        tickers=["AAPL"],
        market="US",
        session_cutoff_ts_ns=np.array([_ts_ns("2023-06-05T20:00:00Z")], dtype=np.int64),
    )
    assert len(csr.indptr) == 2


def test_pass3a_2a_p1_2_failed_cpi_refresh_cannot_consume_stale_or_drop_required(
    tmp_path: Path,
) -> None:
    """2A-P1-2: Failed CPI refresh cannot feed stale CPI downstream & fails static required set."""
    import importlib.util

    from mars_titan.v15.data_pipeline.public_harvesters import load_harvested_mode_frames

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_3a_p12", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    mode_a = tmp_path / "modeA_pre2024"
    (mode_a / "macro_alfred_pit").mkdir(parents=True)
    (mode_a / "macro_fred").mkdir(parents=True)
    stale_cpi = mode_a / "macro_alfred_pit" / "CPIAUCSL_vintages.parquet"
    fresh_dgs10 = mode_a / "macro_fred" / "DGS10.parquet"
    pd.DataFrame(
        {
            "obs_date": ["2023-11-01"],
            "avail_ts_ns": [_ts_ns("2023-12-13T14:30:00Z")],
            "value": [307.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    ).to_parquet(stale_cpi, index=False)
    pd.DataFrame(
        {
            "obs_date": ["2023-12-29"],
            "avail_ts_ns": [_ts_ns("2023-12-29T21:00:00Z")],
            "value": [3.88],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    ).to_parquet(fresh_dgs10, index=False)

    # Simulate failed CPI refresh: only DGS10 succeeded -> produced_rel_paths excludes stale CPI!
    produced = {"macro_fred/DGS10.parquet"}
    cpi_disallowed = cli_mod._load_pit_cpi_frame(mode_a, allowed_rel_paths=produced)
    assert cpi_disallowed is not None and len(cpi_disallowed) == 0
    ser, vin = load_harvested_mode_frames(mode_a, allowed_rel_paths=produced)
    assert "DGS10" in ser and "CPIAUCSL" not in vin
    # Static canonical required set catches missing CPIAUCSL and all other missing required files!
    assert "macro_alfred_pit/CPIAUCSL_vintages.parquet" in (
        cli_mod.CANONICAL_MODE_A_REQUIRED_PUBLIC_PARQUETS
    )
    aud = cli_mod._audit_mode_a_directory(
        mode_a,
        expected_rel_paths=produced,
        required_rel_paths=set(cli_mod.CANONICAL_MODE_A_REQUIRED_PUBLIC_PARQUETS),
    )
    assert aud["seal_passed"] is False
    assert "macro_alfred_pit/CPIAUCSL_vintages.parquet" in aud["untracked_stale_parquets"]


def test_pass3a_3a_p1_2_qis_zero_variance_emits_degenerate_low_trace() -> None:
    """3A-P1-2: Zero-variance 2-portfolio window emits QIS_DEGENERATE_LOW_TRACE & NaN AR."""
    zero_win = np.zeros((25, 2), dtype=np.float64)
    cov, status = qis_covariance_fp64(zero_win, eig_floor=1e-6, return_status=True)
    assert status == "QIS_DEGENERATE_LOW_TRACE"
    assert np.allclose(cov, np.eye(2) * 1e-6, atol=0.0)

    ar = compute_covariance_absorption_ratio(zero_win, use_qis=True, eig_floor=1e-6)
    assert ar["status"] == "QIS_DEGENERATE_LOW_TRACE"
    assert ar["qis_status"] == "QIS_DEGENERATE_LOW_TRACE"
    assert ar["presence_i8"] == PRESENCE_STALE_PIT
    assert ar["absent_reason_u8"] == ABSENT_ZERO_SCALE_DEGENERATE
    assert np.isnan(ar["absorption_ratio_cov"])
    assert np.isnan(ar["absorption_ratio_cov_k1"])


def test_pass3a_3a_p1_3_skipped_physical_slots_use_slot_plus_1() -> None:
    """3A-P1-3: Equal-volume physical slots [0, 2] yield ch3[1] == log(2.5) = 0.916291."""
    res = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([2], dtype=np.int64),
        np.array([100.0, 100.0]),
        np.array([101.0, 101.0]),
        np.array([99.0, 99.0]),
        np.array([100.5, 100.5]),
        np.array([100.0, 100.0]),
        np.array([100.2, 100.2]),
        slots=np.array([0, 2], dtype=np.int64),
    )
    assert float(res.features[0, 3]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(res.features[1, 3]) == pytest.approx(math.log(2.5), abs=1e-6)


def test_pass3a_3a_p2_1_mode_b_gate_rejects_date_only_and_naive_timestamps(
    tmp_path: Path,
) -> None:
    """3A-P2-1: validate_mode_b_activation_gate rejects date-only & naive signed_at_utc."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_3a_p21", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    mode_a = tmp_path / "modeA_pre2024"
    mode_a.mkdir()
    man = mode_a / "manifest_sha256.json"
    man.write_text('{"mode": "modeA_pre2024"}\n', encoding="utf-8")
    man_sha = sha256_file(man)
    live = tmp_path / "modeB_live_t0"
    key = "strict-utc-timestamp-signing-key-32b!"
    digests = {
        g: hashlib.sha256(g.encode()).hexdigest() for g in cli_mod.REQUIRED_MODE_B_GATES_I1_I5
    }

    for bad_ts in ("2023-12-29", "2026-12-03T12:00:00", "2026-12-03T12:00:00+02:00"):
        payload: dict[str, object] = {
            "tfm_closed_signed": True,
            "signer_id": "committee@tfm",
            "signed_at_utc": bad_ts,
            "tier_a_b_certified": True,
            "mode_a_manifest_sha256": man_sha,
            "ingestion_gates_i1_i5": {g: True for g in cli_mod.REQUIRED_MODE_B_GATES_I1_I5},
            "gate_evidence_digests": digests,
        }
        payload["tfm_signoff_signature"] = cli_mod.compute_mode_b_signoff_hmac(payload, key)
        att_p = tmp_path / f"bad_{abs(hash(bad_ts))}.json"
        att_p.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(PermissionError, match="signed_at_utc"):
            cli_mod.validate_mode_b_activation_gate(att_p, mode_a, live, signing_key=key)


# ===========================================================================
# 11. Deterministic Hypothesis Bug-to-Property & Implicit-Invariant Suites
#     (Permanent Quality Mandate #1694 + 100x-Velocity Mandate #1696)
# ===========================================================================


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    bad_flag=st.sampled_from(["False", "false", "0", "no", "f", "", "unknown", None, False, 0]),
    good_val=st.floats(min_value=50.0, max_value=500.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_8_strict_pit_bool_and_provenance_fail_closed(
    bad_flag: object, good_val: float
) -> None:
    """Property P0-8: Any falsy/string-'False'/null/missing eligibility fails closed."""
    months = [f"2022-{m:02d}-01" for m in range(1, 13)] + ["2023-01-01"]
    v_ts = _ts_ns("2023-02-15T14:00:00Z")
    dec_ts = np.array([_ts_ns("2023-02-20T21:00:00Z")], dtype=np.int64)
    df_bad = pd.DataFrame(
        {
            "avail_ts_ns": [v_ts] * 13,
            "obs_date": months,
            "value": [good_val] * 13,
            "is_strict_pit_eligible": [bad_flag] * 13,
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"] * 13,
        }
    )
    yoy, _ = compute_same_vintage_pit_yoy(df_bad, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy[0])
    assert _align_pit_cpi_or_fx(dec_ts, df_bad, strict_pit_only=True) is None


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    peer_rets=st.lists(
        st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=6,
    ),
    whale_ret=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    whale_w=st.floats(min_value=1.0, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_prop_p0_10_loo_zero_self_bleed_and_cancellation_guard(
    peer_rets: list[float], whale_ret: float, whale_w: float
) -> None:
    """Property P0-10: Exact 0.000e+00 self-bleed and cancellation guard on persisted LOO stats."""
    rets = np.array([whale_ret, *peer_rets], dtype=np.float64)
    weights = np.array([whale_w] + [1.0] * len(peer_rets), dtype=np.float64)
    valid = np.ones(len(rets), dtype=bool)
    mu_loo, vol_loo, _ = compute_loo_return_and_vol_1d(rets, weights, valid, min_peers=3)
    exact_peer_mu = float(np.mean(peer_rets, dtype=np.float64))
    assert abs(float(mu_loo[0]) - exact_peer_mu) <= 1e-12
    # Mutating subject 0's return changes mu_loo[0] and vol_loo[0] by exact 0.000e+00!
    rets2 = rets.copy()
    rets2[0] = -whale_ret * 3.0 + 7.5
    mu_loo2, vol_loo2, _ = compute_loo_return_and_vol_1d(rets2, weights, valid, min_peers=3)
    assert float(mu_loo2[0]) == float(mu_loo[0])
    assert float(vol_loo2[0]) == float(vol_loo[0])

    # Persisted sufficient stats must never produce negative variance or false FRESH on cancellation
    st_dict = compute_session_loo_sufficient_stats(rets, weights, valid)
    rec = reconstruct_asset_loo_from_sufficient_stats(
        count=int(st_dict["count"]),
        sum_w=float(st_dict["sum_w"]),
        mean=float(st_dict["mean"]),
        m2=float(st_dict["m2"]),
        sum_wr=float(st_dict["sum_wr"]),
        sum_abs_wr=float(st_dict["sum_abs_wr"]),
        asset_r=whale_ret,
        asset_w=whale_w,
        asset_in_support=True,
        min_peers=3,
    )
    if rec["presence_i8"] == PRESENCE_FRESH:
        assert math.isfinite(rec["loo_vol"]) and rec["loo_vol"] >= 0.0
    else:
        assert rec["presence_i8"] == PRESENCE_STALE_PIT


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    scale=st.sampled_from([0.0, 1e-10, 1e-4, 1e-2, 1.0, 100.0]),
    k=st.integers(min_value=2, max_value=5),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_3a_p1_2_qis_trace_psd_and_low_trace_status(scale: float, k: int, seed: int) -> None:
    """Property 3A-P1-2: QIS enforces low-trace flag vs exact trace conservation & PSD bounds."""
    rng = np.random.default_rng(seed)
    t_w = 24
    x = rng.normal(0.0, scale, size=(t_w, k)) if scale > 0.0 else np.zeros((t_w, k))
    cen = x - np.mean(x, axis=0, keepdims=True)
    eig_floor = 1e-6
    sample = (cen.T @ cen) / float(t_w - 1)
    tr_s = float(np.trace(sample))
    cov, status = qis_covariance_fp64(cen, eig_floor=eig_floor, return_status=True)
    ar = compute_covariance_absorption_ratio(x, use_qis=True, eig_floor=eig_floor)
    if tr_s < float(k) * eig_floor:
        assert status == "QIS_DEGENERATE_LOW_TRACE"
        assert ar["status"] == "QIS_DEGENERATE_LOW_TRACE"
        assert ar["presence_i8"] == PRESENCE_STALE_PIT
        assert ar["absent_reason_u8"] == ABSENT_ZERO_SCALE_DEGENERATE
        assert np.isnan(ar["absorption_ratio_cov"])
    else:
        assert status == "OK"
        assert ar["status"] == "OK" and ar["presence_i8"] == PRESENCE_FRESH
        eigs = np.linalg.eigvalsh(cov)
        assert float(eigs.min()) >= eig_floor - 1e-12
        assert abs(float(np.trace(cov)) - tr_s) <= max(1e-10, 1e-10 * tr_s)
        assert 0.0 < float(ar["absorption_ratio_cov"]) <= 1.0 + 1e-12


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    plan_off=st.integers(min_value=0, max_value=300),
    notice_off=st.one_of(st.none(), st.integers(min_value=0, max_value=300)),
    pub_off=st.one_of(st.none(), st.integers(min_value=0, max_value=300)),
)
def test_prop_p1_10_eastmoney_dividend_clock_monotonicity_and_null_quarantine(
    plan_off: int, notice_off: int | None, pub_off: int | None
) -> None:
    """Property P1-10: Null NOTICE_DATE always quarantined; avail_date > max(notice, publish)."""
    base = dt.date(2022, 1, 1)
    d_plan = (base + dt.timedelta(days=plan_off)).isoformat()
    d_notice = None if notice_off is None else (base + dt.timedelta(days=notice_off)).isoformat()
    d_pub = None if pub_off is None else (base + dt.timedelta(days=pub_off)).isoformat()
    df = pd.DataFrame(
        {
            "SECUCODE": ["000001.SZ"],
            "PLAN_NOTICE_DATE": [d_plan],
            "NOTICE_DATE": [d_notice],
            "PUBLISH_DATE": [d_pub],
            "PRETAX_BONUS_RMB": [1.0],
            "D10_CLOSE_ADJCHRATE": [5.0],
        }
    )
    clean, rep = sanitize_eastmoney_dataframe(df, "dividends", mode="modeA_pre2024")
    assert "D10_CLOSE_ADJCHRATE" not in clean.columns
    if d_notice is None:
        assert len(clean) == 0 and rep.rows_quarantined_undated == 1
    else:
        assert len(clean) == 1
        max_known = max(d for d in (d_plan, d_notice, d_pub) if d is not None)
        assert str(clean["avail_date"].iloc[0]) > max_known


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    market_alias=st.sampled_from(["US", "US_EQ", "CN", "CN_A", "CRYPTO", "CRYPTO_24X7"]),
    crypto_perp=st.booleans(),
    ticker=st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=1, max_size=6),
    shift_hours=st.integers(min_value=-24, max_value=48),
)
def test_prop_p1_18_19_quantmind_uid_parity_and_local_civil_cutoff(
    market_alias: str, crypto_perp: bool, ticker: str, shift_hours: int
) -> None:
    """Property P1-18/19: Registry UID parity across ALL 3 markets/aliases & local TZ bounds."""
    if market_alias in ("CRYPTO", "CRYPTO_24X7"):
        itype = "CRYPTO_PERP" if crypto_perp else "CRYPTO_SPOT"
        uid = compute_event_asset_uid(market_alias, itype, ticker)
        reg_uid = build_crypto_asset_descriptor(ticker, is_perp_only=crypto_perp).asset_uid
        assert uid == reg_uid and 0 <= uid <= ASSET_UID_MASK_62
        # Default instrument_types=None in CSR resolves to canonical CRYPTO_SPOT UID!
        ep = np.array([(dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days], dtype=np.int32)
        base_utc = _ts_ns("2023-06-05T00:00:00Z")
        cutoff = base_utc + shift_hours * 3600 * 1_000_000_000
        ev_cr = CausalNewsEventV15(
            event_id=f"ev_cr_{ticker}",
            ticker=ticker,
            market=market_alias,
            instrument_type="CRYPTO_SPOT",
            source="benzinga",
            headline="Crypto spot update",
            pub_ts_ns=_ts_ns("2023-06-04T22:00:00Z"),
            arrival_ts_ns=_ts_ns("2023-06-04T22:00:01Z"),
        )
        in_local_day = 0 <= shift_hours < 24
        if in_local_day:
            csr, _ = compute_quantmind_causal_v15_csr(
                [ev_cr],
                session_epochs=ep,
                tickers=[ticker],
                market=market_alias,
                session_cutoff_ts_ns=np.array([cutoff], dtype=np.int64),
            )
            assert csr.asset_uids is not None and len(csr.asset_uids) == 1
            assert (
                int(csr.asset_uids[0])
                == build_crypto_asset_descriptor(ticker, is_perp_only=False).asset_uid
            )
        else:
            with pytest.raises(ValueError, match="contradicts civil date"):
                compute_quantmind_causal_v15_csr(
                    [],
                    session_epochs=ep,
                    tickers=[ticker],
                    market=market_alias,
                    session_cutoff_ts_ns=np.array([cutoff], dtype=np.int64),
                )
        return

    canon_mkt = "US" if market_alias in ("US", "US_EQ") else "CN"
    for eq_itype in ("EQUITY_CS", f"SINGLE_STOCK_{canon_mkt}"):
        uid = compute_event_asset_uid(market_alias, eq_itype, ticker)
        reg_uid = build_equity_asset_descriptor(canon_mkt, ticker).asset_uid
        assert uid == reg_uid and 0 <= uid <= ASSET_UID_MASK_62

    # 2023-06-05 civil day:
    # - US (EDT=UTC-4): [2023-06-05T04:00Z, 2023-06-06T04:00Z) -> shift_hours in [4, 28)
    # - CN (CST=UTC+8): [2023-06-04T16:00Z, 2023-06-05T16:00Z) -> shift_hours in [-8, 16)
    epoch0 = dt.date(1970, 1, 1)
    ep = np.array(
        [(dt.date(2023, 6, 2) - epoch0).days, (dt.date(2023, 6, 5) - epoch0).days],
        dtype=np.int32,
    )
    prev_cutoff = (
        _ts_ns("2023-06-02T13:30:00Z") if canon_mkt == "US" else _ts_ns("2023-06-02T01:30:00Z")
    )
    ev_pub = _ts_ns("2023-06-02T15:00:00Z") if canon_mkt == "US" else _ts_ns("2023-06-02T03:00:00Z")
    base_utc = _ts_ns("2023-06-05T00:00:00Z")
    cutoff = base_utc + shift_hours * 3600 * 1_000_000_000
    in_local_day = (4 <= shift_hours < 28) if canon_mkt == "US" else (-8 <= shift_hours < 16)
    ev_eq = CausalNewsEventV15(
        event_id=f"ev_eq_{ticker}",
        ticker=ticker,
        market=market_alias,
        instrument_type="EQUITY_CS",
        source="benzinga",
        headline="Equity news update",
        pub_ts_ns=ev_pub,
        arrival_ts_ns=ev_pub + 1_000_000_000,
    )
    if in_local_day:
        csr, _ = compute_quantmind_causal_v15_csr(
            [ev_eq],
            session_epochs=ep,
            tickers=[ticker],
            market=market_alias,
            session_cutoff_ts_ns=np.array([prev_cutoff, cutoff], dtype=np.int64),
        )
        assert len(csr.indptr) == 3
        assert csr.asset_uids is not None and len(csr.asset_uids) == 1
        assert int(csr.asset_uids[0]) == build_equity_asset_descriptor(canon_mkt, ticker).asset_uid
    else:
        with pytest.raises(ValueError, match="contradicts civil date"):
            compute_quantmind_causal_v15_csr(
                [],
                session_epochs=ep,
                tickers=[ticker],
                market=market_alias,
                session_cutoff_ts_ns=np.array([prev_cutoff, cutoff], dtype=np.int64),
            )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    present_flags=st.lists(st.booleans(), min_size=2, max_size=6),
    v_level=st.floats(min_value=8.0, max_value=80.0, allow_nan=False, allow_infinity=False),
)
def test_prop_p1_17_vix1d_post_inception_fresh_iff_same_day_quote(
    present_flags: list[bool], v_level: float
) -> None:
    """Property P1-17: Post-launch VIX1D is FRESH iff present on same day; gaps always STALE_PIT."""
    bdr = pd.bdate_range("2023-04-25", periods=len(present_flags))
    dates = [d.strftime("%Y-%m-%d") for d in bdr]
    vix_df = pd.DataFrame(
        {
            "obs_date": dates,
            "avail_ts_ns": [_ts_ns(f"{d}T21:00:00Z") for d in dates],
            "value": [20.0] * len(dates),
            "is_strict_pit_eligible": [True] * len(dates),
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"] * len(dates),
        }
    )
    vix1d_df = pd.DataFrame(
        {
            "obs_date": dates,
            "avail_ts_ns": [_ts_ns(f"{d}T21:00:00Z") for d in dates],
            "value": [v_level if f else np.nan for f in present_flags],
            "is_strict_pit_eligible": [True] * len(dates),
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"] * len(dates),
        }
    )
    comp = compute_pit_macro_composites(
        dates,
        {"VIX": vix_df, "VIX9D": vix_df, "VIX1D": vix1d_df},
        rv_21d_ann=np.full(len(dates), 0.15, dtype=np.float64),
        strict_pit_only=True,
    )
    for i, is_present in enumerate(present_flags):
        if is_present:
            assert int(comp["vix1d_presence_i8"].iloc[i]) == PRESENCE_FRESH
            assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[i]) == PRESENCE_FRESH
        else:
            assert int(comp["vix1d_presence_i8"].iloc[i]) == PRESENCE_STALE_PIT
            assert int(comp["vix1d_absent_reason_u8"].iloc[i]) == ABSENT_DATA_MISSING
            assert int(comp["vix_ts_9d_1d_presence_i8"].iloc[i]) == PRESENCE_STALE_PIT
            assert np.isnan(comp["vix_ts_9d_1d"].iloc[i])


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    raw_slots=st.lists(st.integers(min_value=0, max_value=12), min_size=2, max_size=7),
    vol_scale=st.sampled_from([1e-13, 1.0, 1e4]),
    vols=st.lists(
        st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=7,
        max_size=7,
    ),
    shock=st.floats(min_value=0.01, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_3a_p1_3_causal_intraday_sparse_slot_and_future_invariance(
    raw_slots: list[int], vol_scale: float, vols: list[float], shock: float
) -> None:
    """Property 3A-P1-3: Rejects unordered/duplicate slots; ordered slots preserve tiny vols."""
    m = len(raw_slots)
    sl = np.array(raw_slots, dtype=np.int64)
    v = np.array(vols[:m], dtype=np.float64) * vol_scale
    o = np.full(m, 100.0)
    h = np.full(m, 101.0)
    lo = np.full(m, 99.0)
    c = np.full(m, 100.5)
    vw = np.full(m, 100.2)

    strictly_increasing = all(raw_slots[i] < raw_slots[i + 1] for i in range(m - 1))
    if not strictly_increasing:
        with pytest.raises(ValueError, match="strictly increasing"):
            build_causal_intraday_traj_v15_8ch(13, np.array([m]), o, h, lo, c, v, vw, slots=sl)
        with pytest.raises(ValueError, match="strictly increasing"):
            build_causal_intraday_traj_v3(13, np.array([m]), o, h, lo, c, v, vw, slots=sl)
        return

    r1 = build_causal_intraday_traj_v15_8ch(13, np.array([m]), o, h, lo, c, v, vw, slots=sl)
    # Exact slot+1 formula on every retained bar even at 1e-13 positive volume!
    cum_v = np.cumsum(v)
    expected_ch3 = np.clip(np.log1p((v / cum_v) * (sl.astype(np.float64) + 1.0)), 0.0, 4.0)
    assert np.allclose(r1.features[:, 3], expected_ch3.astype(np.float32), atol=1e-6)
    assert (r1.presence_i8[:, 3] == PRESENCE_FRESH).all()
    assert (r1.absent_reason_u8[:, 3] == ABSENT_OK).all()

    # Mutating final bar volume leaves all earlier bars 0..m-2 100% invariant (0.000e+00 drift!)
    v2 = v.copy()
    v2[-1] = shock * vol_scale
    r2 = build_causal_intraday_traj_v15_8ch(13, np.array([m]), o, h, lo, c, v2, vw, slots=sl)
    assert np.array_equal(r1.features[:-1], r2.features[:-1])


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    year=st.integers(min_value=1871, max_value=2025),
    month=st.integers(min_value=1, max_value=12),
)
def test_prop_shiller_pit4m_120d_lag_and_mode_a_seal(year: int, month: int) -> None:
    """Property P0-7: Shiller CAPE avail_date is ALWAYS >= month_end + 120d & sealed in Mode A."""
    avail_d = compute_shiller_cape_avail_date(year, month)
    avail_iso = avail_d.isoformat()
    next_m = dt.date(year + (month // 12), (month % 12) + 1, 1)
    month_end = next_m - dt.timedelta(days=1)
    assert (avail_d - month_end).days >= 120
    obs_iso = f"{year:04d}-{month:02d}-01"
    av_ts = _ts_ns(f"{avail_iso}T00:00:00Z")
    obs_ts = _ts_ns(f"{obs_iso}T00:00:00Z")
    df = pd.DataFrame(
        {
            "obs_date": [obs_iso],
            "obs_ts_ns": [obs_ts],
            "avail_date": [avail_iso],
            "avail_ts_ns": [av_ts],
        }
    )
    df_a, df_b = split_mode_a_mode_b(df)
    if av_ts < SEAL_TS_NS:
        assert len(df_a) == 1 and len(df_b) == 0
    else:
        assert len(df_a) == 0 and len(df_b) == 1


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    day=st.integers(min_value=1, max_value=28),
    hour=st.integers(min_value=0, max_value=23),
    tz_suffix=st.sampled_from(["", "+02:00", "-05:00", "Z", "+00:00"]),
)
def test_prop_3a_p2_1_mode_b_utc_timestamp_grammar(day: int, hour: int, tz_suffix: str) -> None:
    """Property 3A-P2-1: Only strict UTC ISO-8601 instants ('Z' or '+00:00') match gate regex."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_prop_p21", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    ts_str = f"2026-06-{day:02d}T{hour:02d}:15:30{tz_suffix}"
    date_only = f"2026-06-{day:02d}"
    assert cli_mod._STRICT_UTC_ISO8601_RE.fullmatch(date_only) is None
    if tz_suffix in ("Z", "+00:00"):
        assert cli_mod._STRICT_UTC_ISO8601_RE.fullmatch(ts_str) is not None
    else:
        assert cli_mod._STRICT_UTC_ISO8601_RE.fullmatch(ts_str) is None


# ---------------------------------------------------------------------------
# 11. Pass 4A-2 Surgical Closures (All 14 Non-Block Astra Witnesses + Properties)
# ---------------------------------------------------------------------------


def test_pass4a_p0_8_strict_vintage_provenance_and_vintage_date_required() -> None:
    """P0-8: Bare is_strict_pit_eligible=True without vintage_provenance/vintage_date rejected."""
    months = [f"2022-{m:02d}-01" for m in range(1, 13)] + ["2023-01-01"]
    vals = [100.0 + float(i) for i in range(13)]
    av = _ts_ns("2023-02-15T14:30:00Z")
    dec_ts = np.array([_ts_ns("2023-02-20T21:00:00Z")], dtype=np.int64)

    # Exact Astra witness: bare True without vintage_provenance & vintage_date -> ALL NaN!
    df_bare = pd.DataFrame(
        {
            "obs_date": months,
            "avail_ts_ns": [av] * 13,
            "value": vals,
            "is_strict_pit_eligible": [True] * 13,
        }
    )
    yoy_bare, _ = compute_same_vintage_pit_yoy(df_bare, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy_bare[0])
    sh_bare = compute_pit_release_innovation_shocks(df_bare, dec_ts, strict_pit_only=True)
    assert sh_bare["release_innovation_raw"].isna().all()

    # Even with vintage_provenance but NO vintage_date -> still rejected for vintage YoY!
    df_no_vd = df_bare.copy()
    df_no_vd["vintage_provenance"] = "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"
    yoy_no_vd, _ = compute_same_vintage_pit_yoy(df_no_vd, dec_ts, strict_pit_only=True)
    assert np.isnan(yoy_no_vd[0])

    # With BOTH explicit provenance AND valid vintage_date -> exact 12.0% YoY!
    df_ok = df_no_vd.copy()
    df_ok["vintage_date"] = "2023-02-15"
    yoy_ok, _ = compute_same_vintage_pit_yoy(df_ok, dec_ts, strict_pit_only=True)
    assert yoy_ok[0] == pytest.approx(12.0, abs=1e-12)


def test_pass4a_p0_9_numeric_instrument_type_isolation_and_null_fail_closed(
    tmp_path: Path,
) -> None:
    """P0-9: Numeric 2->1 isolates KF from stocks (0.0 bleed); nulls/unknowns fail closed."""
    kf_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1961-12-01", periods=10)]
    eq_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1962-01-02", periods=5)]

    def _run_numeric(sign: float) -> pd.DataFrame:
        rows = []
        for d in kf_dates:
            for k in range(6):
                rows.append(
                    {
                        "date": d,
                        "asset": f"KF_{k}",
                        "instrument_type": int(InstrumentType.CRSP_PORTFOLIO_1926),  # 2
                        "ret_1d": sign * 0.05,
                    }
                )
        for d in eq_dates:
            for k in range(6):
                rows.append(
                    {
                        "date": d,
                        "asset": f"STK_{k}",
                        "instrument_type": int(InstrumentType.SINGLE_STOCK_US),  # 1
                        "ret_1d": 0.0,
                    }
                )
        p = tmp_path / f"num_{'p' if sign > 0 else 'n'}.parquet"
        pd.DataFrame(rows).to_parquet(p, index=False)
        out, _ = compute_century_parquet_causal_derived_indices(p, "US")
        return out

    df_pos = _run_numeric(+1.0)
    df_neg = _run_numeric(-1.0)
    eq_pos = df_pos.loc[df_pos["date"] >= "1962-01-02"].reset_index(drop=True)
    eq_neg = df_neg.loc[df_neg["date"] >= "1962-01-02"].reset_index(drop=True)
    # Exact Astra witness: flat equity day 1 McClellan is 0.0 for BOTH +1000 and -1000 KF RANA!
    assert float(eq_pos["mcclellan_osc"].iloc[0]) == 0.0
    assert float(eq_neg["mcclellan_osc"].iloc[0]) == 0.0
    assert (eq_pos["instrument_type_id"].to_numpy() == int(InstrumentType.SINGLE_STOCK_US)).all()

    # Null or unrecognized value in asset_tier / instrument_type MUST raise ValueError!
    for bad_col, bad_vals in (
        ("asset_tier", ["crsp_zero_survivorship_1926", None]),
        ("asset_tier", ["crsp_zero_survivorship_1926", "unrecognized_garbage"]),
        ("instrument_type", [int(InstrumentType.CRSP_PORTFOLIO_1926), 99]),
    ):
        bad_df = pd.DataFrame(
            {
                "date": ["1961-12-29", "1962-01-02"],
                "asset": ["KF_0", "STK_0"],
                bad_col: bad_vals,
                "ret_1d": [0.01, 0.02],
            }
        )
        bp = tmp_path / f"bad_{bad_col}_{str(bad_vals[1])}.parquet"
        bad_df.to_parquet(bp, index=False)
        with pytest.raises(ValueError, match="FM-8 stratum isolation violation"):
            compute_century_parquet_causal_derived_indices(bp, "US")


def test_pass4a_p1_19_and_p1_18_crypto_default_uid_us_join_and_market_aliases() -> None:
    """P1-19/P1-18: Default CRYPTO BTCUSDT UID == 0x24737ffece03ef38; US join & alias TZ bounds."""
    ep = np.array([(dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days], dtype=np.int32)
    # 1. Exact Astra witness: omitting instrument_types for CRYPTO BTCUSDT yields canonical spot UID
    ev_btc = CausalNewsEventV15(
        event_id="ev_btc_spot",
        ticker="BTCUSDT",
        market="CRYPTO",
        instrument_type="CRYPTO_SPOT",
        source="benzinga",
        headline="Bitcoin spot ETF update",
        pub_ts_ns=_ts_ns("2023-06-04T22:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-06-04T22:00:01Z"),
    )
    csr_cr, _ = compute_quantmind_causal_v15_csr(
        [ev_btc],
        session_epochs=ep,
        tickers=["BTCUSDT"],
        market="CRYPTO",
        session_cutoff_ts_ns=np.array([_ts_ns("2023-06-05T00:00:00Z")], dtype=np.int64),
    )
    assert csr_cr.asset_uids is not None and len(csr_cr.asset_uids) == 1
    assert int(csr_cr.asset_uids[0]) == 0x24737FFECE03EF38
    assert (
        int(csr_cr.asset_uids[0])
        == build_crypto_asset_descriptor("BTCUSDT", is_perp_only=False).asset_uid
    )

    # 2. Exact Astra witness: US catalog SINGLE_STOCK_US joins with event EQUITY_CS!
    epoch0 = dt.date(1970, 1, 1)
    ep2 = np.array(
        [(dt.date(2023, 6, 2) - epoch0).days, (dt.date(2023, 6, 5) - epoch0).days],
        dtype=np.int32,
    )
    ev_us = CausalNewsEventV15(
        event_id="ev_aapl_join",
        ticker="AAPL",
        market="US",
        instrument_type="EQUITY_CS",
        source="benzinga",
        headline="Apple launches new product line",
        pub_ts_ns=_ts_ns("2023-06-02T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2023-06-02T15:00:01Z"),
        asset_uid=0x1192001181E8213C,
    )
    us_cutoffs = np.array(
        [_ts_ns("2023-06-02T13:30:00Z"), _ts_ns("2023-06-05T13:30:00Z")], dtype=np.int64
    )
    csr_us, _ = compute_quantmind_causal_v15_csr(
        [ev_us],
        session_epochs=ep2,
        tickers=["AAPL"],
        market="US",
        instrument_types=["SINGLE_STOCK_US"],
        session_cutoff_ts_ns=us_cutoffs,
    )
    assert csr_us.asset_uids is not None and len(csr_us.asset_uids) == 1
    assert int(csr_us.asset_uids[0]) == 0x1192001181E8213C
    assert csr_us.indptr[2] - csr_us.indptr[1] == 1

    # 3. Exact Astra P1-18 alias witnesses: US_EQ rejects 2023-06-05T02:00Z; CN_A rejects 17:00Z!
    with pytest.raises(ValueError, match="contradicts civil date"):
        compute_quantmind_causal_v15_csr(
            [],
            session_epochs=ep,
            tickers=["AAPL"],
            market="US_EQ",
            session_cutoff_ts_ns=np.array([_ts_ns("2023-06-05T02:00:00Z")], dtype=np.int64),
        )
    with pytest.raises(ValueError, match="contradicts civil date"):
        compute_quantmind_causal_v15_csr(
            [],
            session_epochs=ep,
            tickers=["000001.SZ"],
            market="CN_A",
            session_cutoff_ts_ns=np.array([_ts_ns("2023-06-05T17:00:00Z")], dtype=np.int64),
        )
    # Valid local-day timestamps accepted on both aliases
    csr_alias_us, _ = compute_quantmind_causal_v15_csr(
        [ev_us],
        session_epochs=ep2,
        tickers=["AAPL"],
        market="US_EQ",
        session_cutoff_ts_ns=us_cutoffs,
    )
    assert csr_alias_us.asset_uids is not None and len(csr_alias_us.asset_uids) == 1
    assert int(csr_alias_us.asset_uids[0]) == 0x1192001181E8213C


def test_pass4a_4a_p0_1_impossible_alfred_obs_after_vintage_and_int64_min(tmp_path: Path) -> None:
    """4A-P0-1: ALFRED drops obs_date > vintage_date; seal & asof_align_pit reject INT64_MIN."""
    # 1. ALFRED parser drops future obs_date > vintage_date (e.g. 2021-01-01 in 2020-01-02 vintage)
    csv_lines = ["observation_date,CPIAUCSL"]
    for m in range(1, 13):
        csv_lines.append(f"2020-{m:02d}-01,{100.0 + m:.1f}")
    csv_lines.append("2021-01-01,113.0")
    bad_csv = ("\n".join(csv_lines) + "\n").encode("utf-8")

    def _mock(url: str) -> tuple[int, bytes, str]:
        if "vintage_date=2020-01-20" in url:
            return 200, bad_csv, ""
        return 404, b"", "skip"

    harvest_alfred_pit_vintages(
        tmp_path / "modeA",
        mode_b_root=None,
        series_ids=("CPIAUCSL",),
        fetch_fn=_mock,
        today=dt.date(2020, 1, 25),
    )
    vdf = pd.read_parquet(tmp_path / "modeA" / "macro_alfred_pit" / "CPIAUCSL_vintages.parquet")
    assert (vdf["obs_date"].astype(str) <= vdf["vintage_date"].astype(str)).all()
    assert len(vdf) == 1  # ONLY 2020-01-01 survives; 2020-02..2021-01 dropped!

    # 2. Seal rejects INT64_MIN and obs_date > vintage_date
    int64_min = np.iinfo(np.int64).min
    with pytest.raises(SealViolationError, match="sentinel/clock"):
        assert_mode_a_sealed(pd.DataFrame({"avail_ts_ns": [int64_min]}))
    with pytest.raises(SealViolationError, match="obs_date > vintage_date"):
        assert_mode_a_sealed(
            pd.DataFrame(
                {
                    "obs_date": ["2021-01-01"],
                    "vintage_date": ["2020-01-02"],
                    "avail_ts_ns": [_ts_ns("2020-01-03T14:30:00Z")],
                }
            )
        )

    # 3. asof_align_pit rejects INT64_MIN (never emits negative age -87,238.116 days!)
    dec = np.array([_ts_ns("2023-06-05T21:00:00Z")], dtype=np.int64)
    vals, ages = asof_align_pit(
        dec, np.array([int64_min], dtype=np.int64), np.array([42.0], dtype=np.float64)
    )
    assert np.isnan(vals[0]) and np.isnan(ages[0])


def test_pass4a_4a_p0_2_century_amihud_cross_ticker_isolation(tmp_path: Path) -> None:
    """4A-P0-2: Ticker A +64 illiquidity causes 0.000e+00 drift on Ticker B's 1e-9 log-Amihud."""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1962-02-01", periods=10)]
    cpi_df = pd.DataFrame(
        {
            "obs_date": ["1962-01-01"],
            "vintage_date": ["1962-01-20"],
            "avail_ts_ns": [_ts_ns("1962-01-21T14:30:00Z")],
            "value": [250.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )

    def _run_with_ticker_a_shock(shock_a: bool) -> pd.DataFrame:
        cent_rows = [
            {
                "date": d,
                "asset": tk,
                "asset_tier": "us_individual_1962_1999",
                "ret_1d": 0.0001,
            }
            for d in dates
            for tk in ("AAA", "BBB")
        ]
        ohlcv_rows = []
        # Ticker AAA on later date (index 9): 0 illiquidity vs ~64 illiquidity!
        for i, d in enumerate(dates):
            if i == 8:
                ohlcv_rows.append(
                    {
                        "ticker": "AAA",
                        "session_date": d,
                        "open": 1.0,
                        "high": 1.1,
                        "low": 0.9,
                        "close": 1.0,
                        "volume": 100.0,
                    }
                )
            elif i == 9:
                c_a = 1.64 if shock_a else 1.0
                v_a = 1.0 / (1.64 * 100.0) if shock_a else 100.0
                ohlcv_rows.append(
                    {
                        "ticker": "AAA",
                        "session_date": d,
                        "open": c_a,
                        "high": c_a * 1.01,
                        "low": c_a * 0.99,
                        "close": c_a,
                        "volume": v_a,
                    }
                )
            # Ticker BBB: 8 earlier closes alternating 100 / 100.01, volume 1e9
            if i < 8:
                c_b = 100.0 if i % 2 == 0 else 100.01
                ohlcv_rows.append(
                    {
                        "ticker": "BBB",
                        "session_date": d,
                        "open": c_b,
                        "high": c_b + 0.05,
                        "low": c_b - 0.05,
                        "close": c_b,
                        "volume": 1e9,
                    }
                )
        cp = tmp_path / f"c_4ap02_{int(shock_a)}.parquet"
        op = tmp_path / f"o_4ap02_{int(shock_a)}.parquet"
        pd.DataFrame(cent_rows).to_parquet(cp, index=False)
        pd.DataFrame(ohlcv_rows).to_parquet(op, index=False)
        out, _ = compute_century_parquet_causal_derived_indices(
            cp, "US", ohlcv_1962_1999_parquet=op, cpi_pit_frame=cpi_df, cpi_ref=250.0
        )
        return out

    d_base = _run_with_ticker_a_shock(False)
    d_shock = _run_with_ticker_a_shock(True)
    # Day 7 (index 7) has 7 valid BBB pairs -> exact 9.999e-10 with 0.000e+00 drift!
    val_base = float(d_base["mkt_amihud_median"].iloc[7])
    val_shock = float(d_shock["mkt_amihud_median"].iloc[7])
    assert val_base == pytest.approx(9.999e-10, rel=1e-3)
    assert val_base == val_shock
    assert int(d_shock["liquidity_presence_i8"].iloc[7]) == PRESENCE_FRESH


def test_pass4a_p1_14_p1_17_3a_p1_3_4a_p1_4_helper_and_kernel_witnesses() -> None:
    """P1-14 FX-only basis, P1-17 delayed Monday VIX1D, 3A-P1-3 unordered/1e-13, 4A-P1-4 OFI."""
    # 1. P1-14: Exported compute_amihud_illiquidity with FX=2 & cpi_pit=None -> FX_CONVERTED_NO_CPI
    r = np.full((7, 1), 0.01, dtype=np.float64)
    dv = np.full((7, 1), 100.0, dtype=np.float64)
    tm = np.ones((7, 1), dtype=bool)
    fx = np.full(7, 2.0, dtype=np.float64)
    am = compute_amihud_illiquidity(r, dv, tm, window=21, fx_to_base_pit=fx)
    assert float(am["mkt_amihud_median"][-1]) == pytest.approx(math.log1p(50.0), abs=1e-6)
    assert str(am["amihud_currency_basis"][-1]) == "FX_CONVERTED_NO_CPI"
    assert int(am["mkt_presence_i8"][-1]) == PRESENCE_STALE_PIT

    # 2. P1-17: Monday VIX1D=10 delivered Tuesday 20:00Z with Tuesday quote missing -> STALE/NaN!
    vix9d_df = pd.DataFrame(
        {
            "obs_date": ["2023-04-24", "2023-04-25"],
            "avail_ts_ns": [_ts_ns("2023-04-24T20:00:00Z"), _ts_ns("2023-04-25T20:00:00Z")],
            "value": [20.0, 20.0],
            "is_strict_pit_eligible": [True, True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE", "TRUE_PIT_MARKET_PRICE"],
        }
    )
    vix1d_delayed = pd.DataFrame(
        {
            "obs_date": ["2023-04-24"],
            "avail_ts_ns": [_ts_ns("2023-04-25T20:00:00Z")],
            "value": [10.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    comp = compute_pit_macro_composites(
        ["2023-04-24", "2023-04-25"],
        {"VIX": vix9d_df, "VIX9D": vix9d_df, "VIX1D": vix1d_delayed},
        rv_21d_ann=np.array([0.15, 0.15], dtype=np.float64),
        strict_pit_only=True,
    )
    assert int(comp["vix1d_presence_i8"].iloc[1]) == PRESENCE_STALE_PIT
    assert int(comp["vix1d_absent_reason_u8"].iloc[1]) == ABSENT_DATA_MISSING
    assert np.isnan(comp["vix_ts_9d_1d"].iloc[1])

    # 3. 3A-P1-3: Unordered slots [2, 0] rejected; tiny positive volumes [1e-13, 1e-13] preserved!
    o = np.array([100.0, 100.0])
    h = np.array([101.0, 101.0])
    lo = np.array([99.0, 99.0])
    c = np.array([100.5, 100.5])
    vw = np.array([100.2, 100.2])
    with pytest.raises(ValueError, match="strictly increasing"):
        build_causal_intraday_traj_v15_8ch(
            13, np.array([2]), o, h, lo, c, np.array([100.0, 100.0]), vw, slots=np.array([2, 0])
        )
    res_tiny = build_causal_intraday_traj_v15_8ch(
        13, np.array([2]), o, h, lo, c, np.array([1e-13, 1e-13]), vw, slots=np.array([0, 1])
    )
    assert float(res_tiny.features[0, 3]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(res_tiny.features[1, 3]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert (res_tiny.presence_i8[:, 3] == PRESENCE_FRESH).all()

    # 4. 4A-P1-4 & 5A-P1-2: OFI fallback uses strictly lagged prior-only dispersion (MAD/IQR)!
    # Bars 0 & 1 (< 2 prior OFIs) -> DATA_MISSING; varied prior [1, 9, 16] -> bar 3 FRESH/OK!
    o4 = np.full(4, 100.0)
    h4 = np.full(4, 101.0)
    lo4 = np.full(4, 99.0)
    c4 = np.full(4, 100.5)
    v4 = np.full(4, 100.0)
    vw4 = np.full(4, 100.2)
    res_ofi = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([4]),
        o4,
        h4,
        lo4,
        c4,
        v4,
        vw4,
        ofi_raw=np.array([1.0, 9.0, 16.0, 4.0]),
        ofi_scale_lagged=None,
    )
    assert float(res_ofi.features[0, 7]) == 0.0
    assert int(res_ofi.presence_i8[0, 7]) == PRESENCE_STALE_PIT
    assert int(res_ofi.absent_reason_u8[0, 7]) == ABSENT_DATA_MISSING
    assert float(res_ofi.features[1, 7]) == 0.0
    assert int(res_ofi.presence_i8[1, 7]) == PRESENCE_STALE_PIT
    assert int(res_ofi.absent_reason_u8[1, 7]) == ABSENT_DATA_MISSING
    # Prior bars [1, 9, 16] -> signed_rt = [1, 3, 4], med=3, MAD = 1.482602218505602 * 1.0!
    expected_ch7 = 2.0 / 1.482602218505602
    assert float(res_ofi.features[3, 7]) == pytest.approx(expected_ch7, abs=1e-5)
    assert int(res_ofi.presence_i8[3, 7]) == PRESENCE_FRESH
    assert int(res_ofi.absent_reason_u8[3, 7]) == ABSENT_OK


def test_pass4a_4a_p1_1_and_3a_p1_2_future_cpi_invariance_and_qis_status_columns(
    tmp_path: Path,
) -> None:
    """4A-P1-1: Future eligible CPI causes 0.0 drift on earlier panel; 3A-P1-2 persists QIS."""
    t_len, n_assets = 90, 6
    pdir = tmp_path / "panel_us"
    pdir.mkdir()
    bdr = pd.bdate_range("2020-01-02", periods=t_len)
    epoch0 = dt.date(1970, 1, 1)
    se = np.array([(d.date() - epoch0).days for d in bdr], dtype=np.int32)
    closes = np.tile(np.where(np.arange(t_len) % 2 == 0, 1.0, 2.0)[:, None], (1, n_assets))
    np.save(pdir / "session_epochs.npy", se)
    np.save(pdir / "close_adj.npy", closes)
    np.save(pdir / "open_adj.npy", closes)
    np.save(pdir / "high_adj.npy", closes * 1.01)
    np.save(pdir / "low_adj.npy", closes * 0.99)
    np.save(pdir / "traded_mask.npy", np.ones((t_len, n_assets), dtype=bool))
    np.save(pdir / "dollar_vol_raw.npy", np.full((t_len, n_assets), 1e6, dtype=np.float64))
    np.save(pdir / "adv_usd.npy", np.full((t_len, n_assets), 1e6, dtype=np.float64))

    cpi_inelig = pd.DataFrame(
        {
            "obs_date": ["2019-12-01"],
            "vintage_date": ["2020-01-01"],
            "avail_ts_ns": [_ts_ns("2020-01-02T14:30:00Z")],
            "value": [250.0],
            "is_strict_pit_eligible": [False],
            "vintage_provenance": ["REVISED_NOT_PIT"],
        }
    )
    cpi_with_future = pd.concat(
        [
            cpi_inelig,
            pd.DataFrame(
                {
                    "obs_date": ["2022-12-01"],
                    "vintage_date": ["2023-01-20"],
                    "avail_ts_ns": [_ts_ns("2023-01-23T14:30:00Z")],
                    "value": [300.0],
                    "is_strict_pit_eligible": [True],
                    "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
                }
            ),
        ],
        ignore_index=True,
    )
    df1, _ = compute_panel_causal_derived_indices(pdir, "US", cpi_pit_frame=cpi_inelig)
    df2, _ = compute_panel_causal_derived_indices(pdir, "US", cpi_pit_frame=cpi_with_future)

    # Exact Astra 4A-P1-1 invariant: 0.000e+00 drift on EVERY earlier session (both NaN / STALE!)
    np.testing.assert_array_equal(
        np.nan_to_num(df1["mkt_amihud_median"].to_numpy(), nan=-999.0),
        np.nan_to_num(df2["mkt_amihud_median"].to_numpy(), nan=-999.0),
    )
    assert df1["mkt_amihud_median"].isna().all()
    assert (df1["liquidity_presence_i8"].to_numpy() == PRESENCE_STALE_PIT).all()
    assert (df1["amihud_currency_basis"].astype(str) == "MISSING_DEFLATOR").all()

    # 3A-P1-2: QIS status, presence_i8, and absent_reason_u8 columns persisted!
    for col in (
        "absorption_ratio_cov_qis_status",
        "absorption_ratio_cov_presence_i8",
        "absorption_ratio_cov_absent_reason_u8",
    ):
        assert col in df1.columns


def test_pass4a_2a_p1_2_and_4a_p1_2_missing_eastmoney_and_atomic_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2A-P1-2: Missing Eastmoney fails closed; 4A-P1-2: Failed refresh preserves old bytes."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p4a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # 1. 2A-P1-2: Missing Eastmoney dir fails closed under default canonical required set!
    assert len(cli_mod.CANONICAL_MODE_A_REQUIRED_EASTMONEY_PARQUETS) == 4
    with pytest.raises(RuntimeError, match="em_cn_dividends_clean.parquet"):
        cli_mod.run_mode_a_certification_pipeline(
            out_root=tmp_path / "layer_missing_em",
            v14_dataset_dir=tmp_path / "none1",
            v13_launch_dir=tmp_path / "none2",
            v10_continuo_dir=tmp_path / "none3",
            v11_crypto_dir=tmp_path / "none4",
            lake_v10_dir=tmp_path / "none5",
            external_v13_dir=tmp_path / "none6",
            external_v14_dir=tmp_path / "missing_em_dir",
            skip_network=True,
        )

    # 2. 4A-P1-2: Pre-certified snapshot remains 100% byte-identical when a refresh fails!
    out_root = tmp_path / "layer_atomic"
    mode_a = out_root / "modeA_pre2024"
    (mode_a / "macro_fred").mkdir(parents=True, exist_ok=True)
    (mode_a / "derived_indices").mkdir(parents=True, exist_ok=True)
    dgs_p = mode_a / "macro_fred" / "DGS10.parquet"
    comp_p = mode_a / "derived_indices" / "us_pit_macro_composites.parquet"
    pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_date": ["2023-06-05"],
            "avail_ts_ns": [_ts_ns("2023-06-05T21:00:00Z")],
            "value": [3.7],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    ).to_parquet(dgs_p, index=False)
    pd.DataFrame(
        {
            "date": ["2023-06-05"],
            "avail_date": ["2023-06-05"],
            "avail_ts_ns": [_ts_ns("2023-06-05T21:00:00Z")],
            "dgs10": [3.7],
            "cpi_yoy_pit": [4.0],
        }
    ).to_parquet(comp_p, index=False)
    man_p = mode_a / "manifest_sha256.json"
    man_p.write_text('{"certified": "v1"}\n', encoding="utf-8")

    before_dgs = dgs_p.read_bytes()
    before_comp = comp_p.read_bytes()
    before_man = man_p.read_bytes()

    # Run a refresh requiring CPIAUCSL_vintages.parquet (which is missing!) -> fails audit,
    # MUST NOT overwrite DGS10, us_pit_macro_composites.parquet, OR manifest_sha256.json!
    with pytest.raises(RuntimeError, match="CPIAUCSL_vintages.parquet"):
        cli_mod.run_mode_a_certification_pipeline(
            out_root=out_root,
            v14_dataset_dir=tmp_path / "none1",
            v13_launch_dir=tmp_path / "none2",
            v10_continuo_dir=tmp_path / "none3",
            v11_crypto_dir=tmp_path / "none4",
            lake_v10_dir=tmp_path / "none5",
            external_v13_dir=tmp_path / "none6",
            external_v14_dir=tmp_path / "none7",
            skip_network=True,
            required_public_parquets=(
                "macro_fred/DGS10.parquet",
                "macro_alfred_pit/CPIAUCSL_vintages.parquet",
            ),
        )
    assert dgs_p.read_bytes() == before_dgs
    assert comp_p.read_bytes() == before_comp
    assert man_p.read_bytes() == before_man
    assert not list(out_root.glob(".staging_modeA_*"))


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    bad_ts=st.integers(min_value=np.iinfo(np.int64).min, max_value=MIN_VALID_TS_NS - 1),
    val=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_prop_4a_p0_1_sentinel_avail_ts_always_rejected(bad_ts: int, val: float) -> None:
    """Property 4A-P0-1: Any avail_ts_ns < 1850-01-01Z (incl. INT64_MIN) is never matched."""
    dec = np.array([_ts_ns("2023-06-05T21:00:00Z")], dtype=np.int64)
    out_v, out_age = asof_align_pit(
        dec, np.array([bad_ts], dtype=np.int64), np.array([val], dtype=np.float64)
    )
    assert np.isnan(out_v[0]) and np.isnan(out_age[0])


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    ofi_seq=st.lists(
        st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=6,
    ),
    shock_last=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_4a_p1_4_ofi_fallback_strictly_lagged_and_bar0_absent(
    ofi_seq: list[float], shock_last: float
) -> None:
    """Property 4A-P1-4: Bar 0 has no prior OFI scale (STALE/MISSING); future OFI causes 0 drift."""
    m = len(ofi_seq)
    o = np.full(m, 100.0)
    h = np.full(m, 101.0)
    lo = np.full(m, 99.0)
    c = np.full(m, 100.5)
    v = np.full(m, 100.0)
    vw = np.full(m, 100.2)
    ofi1 = np.array(ofi_seq, dtype=np.float64)
    ofi2 = ofi1.copy()
    ofi2[-1] = shock_last
    r1 = build_causal_intraday_traj_v15_8ch(13, np.array([m]), o, h, lo, c, v, vw, ofi_raw=ofi1)
    r2 = build_causal_intraday_traj_v15_8ch(13, np.array([m]), o, h, lo, c, v, vw, ofi_raw=ofi2)
    assert float(r1.features[0, 7]) == 0.0
    assert int(r1.presence_i8[0, 7]) == PRESENCE_STALE_PIT
    assert int(r1.absent_reason_u8[0, 7]) == ABSENT_DATA_MISSING
    np.testing.assert_array_equal(r1.features[:-1, 7], r2.features[:-1, 7])


# ---------------------------------------------------------------------------
# Pass 5A-2 Astra Max Surgical Closures (ALL 24 Domain-2 Items + Properties!)
# ---------------------------------------------------------------------------


def test_pass5a_p0_8_p0_9_p1_19_4a_p0_1_pit_cpi_century_qm_and_unsigned_clocks(
    tmp_path: Path,
) -> None:
    """Pass 5A-2: P0-8 CPI vintage/clock, P0-9 century conflict, P1-19 QM alias, 4A-P0-1 uint64."""
    from mars_titan.v15.data_pipeline.causal_derived_indices import _filter_series_for_strict_pit

    # 1. P0-8: CPI deflator MUST carry valid vintage_date & TRUE_PIT_ALFRED*/VINTAGE provenance,
    # AND avail_ts_ns >= vintage_date 00:00Z!
    dec = np.array([_ts_ns("2023-06-05T21:00:00Z")], dtype=np.int64)
    cpi_no_vintage = pd.DataFrame(
        {
            "obs_date": ["2023-04-01"],
            "avail_ts_ns": [_ts_ns("2023-05-15T13:30:00Z")],
            "value": [303.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )
    assert (
        _align_pit_cpi_or_fx(
            dec, cpi_no_vintage, strict_pit_only=True, require_vintage_identity=True
        )
        is None
    )
    cpi_wrong_prov = cpi_no_vintage.copy()
    cpi_wrong_prov["vintage_date"] = ["2023-05-12"]
    cpi_wrong_prov["vintage_provenance"] = ["TRUE_PIT_MARKET_PRICE"]
    assert (
        _align_pit_cpi_or_fx(
            dec, cpi_wrong_prov, strict_pit_only=True, require_vintage_identity=True
        )
        is None
    )
    # Jan 2021 vintage with Jan 2020 avail_ts_ns (avail < vintage_date!) rejected EVERYWHERE!
    cpi_backdated = pd.DataFrame(
        {
            "obs_date": ["2019-12-01"],
            "vintage_date": ["2021-01-15"],
            "avail_date": ["2020-01-15"],
            "avail_ts_ns": [_ts_ns("2020-01-15T14:30:00Z")],
            "value": [258.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )
    assert len(_filter_series_for_strict_pit("CPIAUCSL", cpi_backdated, strict_pit_only=True)) == 0
    with pytest.raises(SealViolationError, match="avail_ts_ns < vintage_date"):
        assert_mode_a_sealed(cpi_backdated, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)

    # 2. P0-9: Century parquet with conflicting instrument_type=2 vs stock asset_tier fails closed;
    # unknown token containing "portfolio" substring rejected fail-closed!
    cent_conflict_p = tmp_path / "cent_conflict.parquet"
    pd.DataFrame(
        {
            "date": ["1963-01-02", "1963-01-03"],
            "asset": ["IND49_FOOD", "IND49_FOOD"],
            "ret_1d": [0.01, -0.01],
            "instrument_type": [2, 2],
            "asset_tier": ["SINGLE_STOCK_US", "SINGLE_STOCK_US"],
        }
    ).to_parquet(cent_conflict_p, index=False)
    with pytest.raises(ValueError, match="disagree"):
        compute_century_parquet_causal_derived_indices(cent_conflict_p, "US")

    cent_loose_p = tmp_path / "cent_loose_portfolio.parquet"
    pd.DataFrame(
        {
            "date": ["1963-01-02"],
            "asset": ["XYZ"],
            "ret_1d": [0.01],
            "asset_tier": ["random_portfolio_xyz"],
        }
    ).to_parquet(cent_loose_p, index=False)
    with pytest.raises(ValueError, match="unrecognized"):
        compute_century_parquet_causal_derived_indices(cent_loose_p, "US")

    # 3. P1-19: QuantMind dedup canonicalizes market & instrument_type aliases BEFORE partitioning!
    t_vis = _ts_ns("2023-06-05T15:00:00Z")
    ev_a = CausalNewsEventV15(
        event_id="dup_a",
        market="US",
        instrument_type="EQUITY_CS",
        source="fnspid",
        ticker="AAPL",
        headline="Apple announces quarterly product update",
        pub_ts_ns=t_vis,
        arrival_ts_ns=t_vis,
    )
    ev_b = CausalNewsEventV15(
        event_id="dup_b",
        market="US_EQ",
        instrument_type="SINGLE_STOCK_US",
        source="fnspid",
        ticker="AAPL",
        headline="Apple announces quarterly product update",
        pub_ts_ns=t_vis + 1_000_000_000,
        arrival_ts_ns=t_vis + 1_000_000_000,
    )
    q_rep = filter_and_quarantine_events_causal([ev_a, ev_b])
    assert len(q_rep.accepted_events) == 1 and q_rep.accepted_events[0].event_id == "dup_a"
    assert q_rep.accounting["n_dedup_with_lineage"] == 1
    assert q_rep.dedup_lineage.get("dup_a") == ["dup_b"]

    # 4. 4A-P0-1: Unsigned clocks (UINT64_MAX), missing avail_ts_ns, and null/NaT clocks rejected!
    u64_max = np.array([(1 << 64) - 1], dtype=np.uint64)
    with pytest.raises(TypeError, match="signed integer"):
        asof_align_pit(dec, u64_max, np.array([1.0], dtype=np.float64))
    with pytest.raises(TypeError, match="signed integer"):
        asof_align_pit(
            u64_max,
            np.array([_ts_ns("2023-01-02T14:30:00Z")], dtype=np.int64),
            np.array([1.0]),
        )

    with pytest.raises(SealViolationError, match="avail_ts_ns.*missing"):
        assert_mode_a_sealed(pd.DataFrame({"obs_date": ["2023-06-05"], "value": [1.0]}))
    with pytest.raises(SealViolationError, match="unsigned"):
        assert_mode_a_sealed(pd.DataFrame({"obs_date": ["2023-06-05"], "avail_ts_ns": u64_max}))
    with pytest.raises(SealViolationError, match="null/NaT|non-signed-integer"):
        assert_mode_a_sealed(pd.DataFrame({"obs_date": ["2023-06-05"], "avail_ts_ns": [np.nan]}))


def test_pass5a_5a_p0_1_5a_p0_2_5a_p0_3_5a_p0_4_zero_leak_witnesses(tmp_path: Path) -> None:
    """Pass 5A-2 P0 leaks: Eastmoney SHMRSLT, Crypto BTCUSDT vol, unsorted panel, QM ch18 scope."""
    # 1. 5A-P0-1: Eastmoney buybacks strips SHMRSLTNOTICEDATE & is 100% invariant to its future date
    assert "SHMRSLTNOTICEDATE" in MUTABLE_OUTCOME_COLUMNS
    bb_june20 = pd.DataFrame(
        {
            "SECURITY_CODE": ["600000"],
            "NOTICEDATE": ["2023-06-05"],
            "SHMRSLTNOTICEDATE": ["2023-06-20"],
            "REPURPRICE": [10.0],
        }
    )
    bb_2024 = bb_june20.copy()
    bb_2024["SHMRSLTNOTICEDATE"] = ["2024-01-15"]
    clean1, rep1 = sanitize_eastmoney_dataframe(bb_june20, "buybacks", mode="modeA_pre2024")
    clean2, rep2 = sanitize_eastmoney_dataframe(bb_2024, "buybacks", mode="modeA_pre2024")
    assert "SHMRSLTNOTICEDATE" not in clean1.columns
    assert "SHMRSLTNOTICEDATE" in rep1.stripped_denylisted
    assert len(clean1) == 1 and len(clean2) == 1
    assert str(clean1["avail_date"].iloc[0]) == "2023-06-06"
    pd.testing.assert_frame_equal(clean1, clean2)

    # 2. 5A-P0-2: 21 ETH-only sessions -> vol_pk_21d_ann[20] == 0.229481764 BEFORE & AFTER
    # appending first BTCUSDT row on session 22 (0.000e+00 retroactive drift!).
    dates_21 = [(dt.date(2023, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(21)]
    rows_eth = [
        {
            "symbol": "ETHUSDT",
            "session_date": d,
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "volume": 1000.0,
            "quote_volume": 100_000.0,
        }
        for d in dates_21
    ]
    p_eth21 = tmp_path / "crypto_eth21.parquet"
    p_eth21_btc22 = tmp_path / "crypto_eth21_btc22.parquet"
    pd.DataFrame(rows_eth).to_parquet(p_eth21, index=False)
    rows_plus = rows_eth + [
        {
            "symbol": "BTCUSDT",
            "session_date": "2023-01-22",
            "open": 20000.0,
            "high": 20200.0,
            "low": 19800.0,
            "close": 20000.0,
            "volume": 500.0,
            "quote_volume": 10_000_000.0,
        }
    ]
    pd.DataFrame(rows_plus).to_parquet(p_eth21_btc22, index=False)
    df_c1, _ = compute_crypto_daily_causal_derived_indices(p_eth21, seal_date=SEAL_DATE_ISO)
    df_c2, _ = compute_crypto_daily_causal_derived_indices(p_eth21_btc22, seal_date=SEAL_DATE_ISO)
    expected_pk = math.sqrt((math.log(101.0 / 99.0) ** 2) / (4.0 * math.log(2.0))) * math.sqrt(
        365.0
    )
    assert float(df_c1["vol_pk_21d_ann"].iloc[20]) == pytest.approx(expected_pk, rel=1e-7)
    assert float(df_c2["vol_pk_21d_ann"].iloc[20]) == pytest.approx(expected_pk, rel=1e-7)
    assert float(df_c1["vol_pk_21d_ann"].iloc[20]) == float(df_c2["vol_pk_21d_ann"].iloc[20])

    # 3. 5A-P0-3: Unsorted session_epochs (June 6 before June 5) rejected fail-closed!
    pdir = tmp_path / "unsorted_panel"
    pdir.mkdir()
    ep_unsorted = np.array(
        [
            (dt.date(2023, 6, 6) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int32,
    )
    np.save(pdir / "session_epochs.npy", ep_unsorted)
    for nm in ("close_adj", "open_adj", "high_adj", "low_adj", "dollar_vol_raw", "adv_usd"):
        np.save(pdir / f"{nm}.npy", np.full((2, 2), 100.0, dtype=np.float32))
    np.save(pdir / "traded_mask.npy", np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_panel_causal_derived_indices(pdir, "US")

    # 4. 5A-P0-4: Stock-scoped FOMC leaves ETF ch18 == 0.0; ordinary headline "inflation" -> ch18==0
    ep = np.array(
        [
            (dt.date(2023, 6, 2) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int64,
    )
    cut = np.array([_ts_ns("2023-06-02T13:30:00Z"), _ts_ns("2023-06-05T13:30:00Z")], dtype=np.int64)
    t_ev = _ts_ns("2023-06-02T15:00:00Z")
    ev_fomc_stock = CausalNewsEventV15(
        event_id="fomc_stock_only",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="us_fomc",
        ticker=None,
        headline="FOMC announces federal reserve rate decision",
        pub_ts_ns=t_ev,
        arrival_ts_ns=t_ev,
        is_macro=True,
        precision=TimestampPrecision.SECOND,
    )
    ev_spy_infl = CausalNewsEventV15(
        event_id="spy_ordinary_infl",
        market="US",
        instrument_type="US_ETF",
        source="benzinga",
        ticker="SPY",
        headline="Analyst discusses inflation outlook for retail sector",
        pub_ts_ns=t_ev,
        arrival_ts_ns=t_ev,
        precision=TimestampPrecision.SECOND,
    )
    ev_aapl = CausalNewsEventV15(
        event_id="aapl_ordinary",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="benzinga",
        ticker="AAPL",
        headline="Apple launches updated studio hardware",
        pub_ts_ns=t_ev,
        arrival_ts_ns=t_ev,
        precision=TimestampPrecision.SECOND,
    )
    csr_sc, _ = compute_quantmind_causal_v15_csr(
        [ev_fomc_stock, ev_spy_infl, ev_aapl],
        session_epochs=ep,
        tickers=["AAPL", "SPY"],
        market="US",
        instrument_types=["SINGLE_STOCK_US", "US_ETF"],
        session_cutoff_ts_ns=cut,
    )
    # Row for AAPL (idx 0) gets FOMC stock-scoped ch18 > 0; row for SPY (idx 1) MUST have ch18 == 0!
    row_by_col = {int(c): csr_sc.features[k] for k, c in enumerate(csr_sc.asset_ids)}
    assert 0 in row_by_col and 1 in row_by_col
    assert float(row_by_col[0][18]) > 0.0
    assert float(row_by_col[1][18]) == 0.0


def test_pass5a_p1_17_3a_p1_3_4a_p1_3_5a_p1_1_to_7_edge_witnesses(tmp_path: Path) -> None:
    """Pass 5A-2 P1 closures: P1-17, 3A-P1-3, 4A-P1-3, 5A-P1-1..5A-P1-7."""
    import io
    import zipfile

    from mars_titan.v15.data_pipeline.public_harvesters import _parse_binance_spot_1d_zip

    # 1. P1-17: Vol-surface series missing obs_date column fails closed (STALE/MISSING, NaN)!
    vix_no_obs = pd.DataFrame(
        {
            "avail_ts_ns": [_ts_ns("2023-04-24T20:00:00Z")],
            "value": [15.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    vix_ok = pd.DataFrame(
        {
            "obs_date": ["2023-04-24"],
            "avail_ts_ns": [_ts_ns("2023-04-24T20:00:00Z")],
            "value": [20.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    comp = compute_pit_macro_composites(
        ["2023-04-24"],
        {"VIX": vix_ok, "VIX9D": vix_ok, "VIX1D": vix_no_obs},
        rv_21d_ann=np.array([0.15]),
        strict_pit_only=True,
    )
    assert int(comp["vix1d_presence_i8"].iloc[0]) == PRESENCE_STALE_PIT
    assert int(comp["vix1d_absent_reason_u8"].iloc[0]) == ABSENT_DATA_MISSING
    assert np.isnan(comp["vix_ts_9d_1d"].iloc[0])

    # 2. 3A-P1-3: Float slots [0.5, 1.5] rejected; huge volumes [1e308, 1e308] -> exact log(2)!
    o2 = np.array([100.0, 100.0])
    h2 = np.array([101.0, 101.0])
    l2 = np.array([99.0, 99.0])
    c2 = np.array([100.5, 100.5])
    vw2 = np.array([100.2, 100.2])
    with pytest.raises(ValueError, match="integer dtype"):
        build_causal_intraday_traj_v15_8ch(
            13,
            np.array([2]),
            o2,
            h2,
            l2,
            c2,
            np.array([10.0, 10.0]),
            vw2,
            slots=np.array([0.5, 1.5]),
        )
    with pytest.raises(ValueError, match="integer dtype"):
        build_causal_intraday_traj_v3(
            13,
            np.array([2]),
            o2,
            h2,
            l2,
            c2,
            np.array([10.0, 10.0]),
            vw2,
            slots=np.array([0.5, 1.5]),
        )
    res_huge = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([2]),
        o2,
        h2,
        l2,
        c2,
        np.array([1e308, 1e308]),
        vw2,
        slots=np.array([0, 1]),
    )
    assert float(res_huge.features[0, 3]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert float(res_huge.features[1, 3]) == pytest.approx(math.log(2.0), abs=1e-6)
    assert (res_huge.presence_i8[:, 3] == PRESENCE_FRESH).all()
    out_v3_huge = build_causal_intraday_traj_v3(
        13, np.array([2]), o2, h2, l2, c2, np.array([1e308, 1e308]), vw2, slots=np.array([0, 1])
    )
    assert float(out_v3_huge[1, 3]) == pytest.approx(math.log(2.0), abs=1e-6)

    # 3. 4A-P1-3: Exported build_trailing_tod_volume_profile preserves 0.0 median -> ZERO_SCALE!
    tod_hist = np.array([0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0])[:, None, None]
    prof = build_trailing_tod_volume_profile(tod_hist, window=20, min_obs=3)
    assert float(prof[7, 0, 0]) == 0.0
    res_tod0 = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([1]),
        np.array([100.0]),
        np.array([101.0]),
        np.array([99.0]),
        np.array([100.5]),
        np.array([100.0]),
        np.array([100.2]),
        tod_vol_median_ref=np.array([prof[7, 0, 0]]),
    )
    assert float(res_tod0.features[0, 4]) == 0.0
    assert int(res_tod0.presence_i8[0, 4]) == PRESENCE_STALE_PIT
    assert int(res_tod0.absent_reason_u8[0, 4]) == ABSENT_ZERO_SCALE_DEGENERATE

    # 4. 5A-P1-1: Same-ticker +64 followed by 21 small entries 1e-15 recovers exact ~9.999e-10!
    t_am = 22
    r_am = np.full((t_am, 1), 1e-15, dtype=np.float64)
    dv_am = np.ones((t_am, 1), dtype=np.float64)
    r_am[0, 0] = 64.0
    am_res = compute_amihud_illiquidity(r_am, dv_am, np.ones((t_am, 1), dtype=bool), window=21)
    expected_am = math.log1p(1e-15 * 1e6)
    assert float(am_res["mkt_amihud_median"][21]) == pytest.approx(expected_am, rel=1e-9)

    # Also verify century OHLCV path recovers exact ~1e-9 after +64 exits 21d window!
    bdr_c = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1965-01-04", periods=24)]
    cent_p = tmp_path / "cent_am.parquet"
    ohlcv_p = tmp_path / "ohlcv_am.parquet"
    pd.DataFrame(
        {"date": bdr_c, "asset": ["IBM"] * 24, "ret_1d": [0.001] * 24, "asset_tier": ["stock"] * 24}
    ).to_parquet(cent_p, index=False)
    # Build prices so day 1 has |ret|/dv = 64 (ret=1.0, dv=1/64 -> c=2, v=1/128) and days 2..22 have
    # ret=1e-3, dv=1e12 -> |ret|/dv = 1e-15!
    closes_o = [1.0, 2.0]
    vols_o = [1.0, 1.0 / 128.0]
    for _ in range(22):
        c_next = closes_o[-1] * 1.001
        closes_o.append(c_next)
        vols_o.append((0.001 / 1e-15) / c_next)
    pd.DataFrame(
        {
            "ticker": ["IBM"] * 24,
            "session_date": bdr_c,
            "open": closes_o,
            "high": [c * 1.01 for c in closes_o],
            "low": [c * 0.99 for c in closes_o],
            "close": closes_o,
            "volume": vols_o,
        }
    ).to_parquet(ohlcv_p, index=False)
    df_cam, _ = compute_century_parquet_causal_derived_indices(
        cent_p, "US", ohlcv_1962_1999_parquet=ohlcv_p
    )
    assert float(df_cam["mkt_amihud_median"].iloc[22]) == pytest.approx(expected_am, rel=1e-4)

    # 5. 5A-P1-2: 7 prior OFIs == 4 -> next 4 yields MAD=IQR=0 -> 0.0/STALE/ZERO_SCALE_DEGENERATE!
    m8 = 8
    res_const = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([m8]),
        np.full(m8, 100.0),
        np.full(m8, 101.0),
        np.full(m8, 99.0),
        np.full(m8, 100.5),
        np.full(m8, 100.0),
        np.full(m8, 100.2),
        ofi_raw=np.full(m8, 4.0),
        ofi_scale_lagged=None,
    )
    assert float(res_const.features[7, 7]) == 0.0
    assert int(res_const.presence_i8[7, 7]) == PRESENCE_STALE_PIT
    assert int(res_const.absent_reason_u8[7, 7]) == ABSENT_ZERO_SCALE_DEGENERATE

    # 6. 5A-P1-3: Legacy compute_quantmind_v2_csr default preserves 6 identical headlines < cap 100!
    ep_v14 = np.array([(dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days], dtype=np.int64)
    ts_us = int(dt.datetime(2023, 6, 5, 14, 0, tzinfo=dt.UTC).timestamp() * 1e6)
    tks_6 = [f"T{i}" for i in range(6)]
    evs_6 = [
        NewsEventV2("us_fnspid", f"e{i}", ts_us + i, "Identical wire headline", tks_6[i])
        for i in range(6)
    ]
    csr_def = compute_quantmind_v2_csr(evs_6, session_epochs=ep_v14, tickers=tks_6, market="US")
    assert csr_def.features.shape[0] == 6
    assert csr_def.stats["n_events_quarantined"] == 0

    # 7. 5A-P1-4: Binance spot zip with null open_time_ms keeps ONLY jointly valid paired rows!
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "BTCUSDT-1d-2023-12.csv",
            (
                "bad,100,101,99,100,10,1701475199999,1000,5,5,500,0\n"
                "1701388800000,100,102,98,101,10,bad,1010,5,5,505,0\n"
                "1701475200000,101,103,100,102,20,1701561599999,2040,9,10,1020,0\n"
            ),
        )
    df_bn = _parse_binance_spot_1d_zip(buf.getvalue(), "BTCUSDT")
    assert len(df_bn) == 1
    assert str(df_bn["obs_date"].iloc[0]) == "2023-12-02"
    assert float(df_bn["close"].iloc[0]) == 102.0

    # 8. 5A-P1-5: fit_quantmind_v15_asinh_scaler on [2.0, 2.0] (< 32) -> center=0, scale=1, asinh(2)
    x_small = np.full((2, 24), 2.0, dtype=np.float64)
    m_small = np.ones((2, 2), dtype=np.uint8)
    scaler = fit_quantmind_v15_asinh_scaler(x_small, m_small, min_active_obs=32)
    assert float(scaler.center[0]) == 0.0
    assert float(scaler.scale[0]) == 1.0
    assert bool(scaler.fallback_mask[0]) is True
    z_small = scaler.transform(x_small, m_small)
    assert float(z_small[0, 0]) == pytest.approx(math.asinh(2.0), abs=1e-6)

    # 9. 5A-P1-6: Optional century OHLCV parquet with ZERO date overlap does NOT crash!
    ohlcv_empty_p = tmp_path / "ohlcv_disjoint.parquet"
    pd.DataFrame(
        {
            "ticker": ["IBM"],
            "session_date": ["1999-12-31"],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000.0],
        }
    ).to_parquet(ohlcv_empty_p, index=False)
    df_disj, _ = compute_century_parquet_causal_derived_indices(
        cent_p, "US", ohlcv_1962_1999_parquet=ohlcv_empty_p
    )
    assert len(df_disj) == 24
    # 6A-P1-6: Post-1962 OHLCV-capable US stock sessions with missing OHLCV -> DATA_MISSING!
    assert (df_disj["liquidity_presence_i8"] == PRESENCE_STALE_PIT).all()
    assert (df_disj["liquidity_absent_reason_u8"] == ABSENT_DATA_MISSING).all()

    # 10. 5A-P1-7: Close-only CBOE CSV (DATE,CLOSE) parses cleanly without .loc crash!
    df_cboe = parse_cboe_csv(b"DATE,CLOSE\n2023-01-03,22.90\n2023-01-04,22.01\n", "VIX")
    assert len(df_cboe) == 2
    assert float(df_cboe["value"].iloc[0]) == pytest.approx(22.90)
    assert float(df_cboe["open"].iloc[0]) == pytest.approx(22.90)


def test_pass5a_2a_p1_2_4a_p1_1_4a_p1_2_cli_canonical_fx_and_atomic_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass 5A-2 CLI closures: partial override flag, 0-row DEXCHUS anti-drift, atomic rollback."""
    import importlib.util
    import os

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p5a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # 1. 4A-P1-1: Existing DEXCHUS.parquet with 0 pre-2024 rows returns empty DataFrame (not None),
    # so appending a first future FX quote causes 0.000e+00 historical CN Amihud drift!
    ext_fx = tmp_path / "ext_fx"
    (ext_fx / "macros_fred").mkdir(parents=True)
    p_fx = ext_fx / "macros_fred" / "DEXCHUS.parquet"
    pd.DataFrame({"date": ["2024-01-02"], "value": [7.15]}).to_parquet(p_fx, index=False)
    fx_empty = cli_mod._load_pit_cny_to_usd_fx_frame(ext_fx)
    assert fx_empty is not None and len(fx_empty) == 0

    n_t, n_n = 15, 6
    bdays = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2023-05-01", periods=n_t)]
    ep = np.array(
        [(dt.date.fromisoformat(d) - dt.date(1970, 1, 1)).days for d in bdays], dtype=np.int32
    )
    cn_dir = tmp_path / "cn_fx_drift"
    cn_dir.mkdir()
    np.save(cn_dir / "session_epochs.npy", ep)
    closes = np.tile((10.0 * (1.01 ** np.arange(n_t)))[:, None], (1, n_n)).astype(np.float32)
    for nm in ("close_adj", "open_adj", "high_adj", "low_adj"):
        np.save(cn_dir / f"{nm}.npy", closes)
    np.save(cn_dir / "dollar_vol_raw.npy", np.full((n_t, n_n), 1e6, dtype=np.float32))
    np.save(cn_dir / "adv_usd.npy", np.full((n_t, n_n), 1e6, dtype=np.float32))
    np.save(cn_dir / "traded_mask.npy", np.ones((n_t, n_n), dtype=bool))
    cpi_ok = pd.DataFrame(
        {
            "obs_date": ["2023-03-01"],
            "vintage_date": ["2023-04-12"],
            "avail_ts_ns": [_ts_ns("2023-04-13T13:30:00Z")],
            "value": [301.8],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )
    df_cn_0, _ = compute_panel_causal_derived_indices(
        cn_dir, "CN", cpi_pit_frame=cpi_ok, fx_to_base_pit_frame=fx_empty
    )
    fx_future = pd.DataFrame(
        {
            "series_id": ["FX_CNY_TO_USD_DEXCHUS"],
            "obs_date": ["2023-06-01"],
            "avail_date": ["2023-06-02"],
            "avail_ts_ns": [_ts_ns("2023-06-02T13:30:00Z")],
            "value": [1.0 / 7.1],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
            "is_strict_pit_eligible": [True],
        }
    )
    df_cn_1, _ = compute_panel_causal_derived_indices(
        cn_dir, "CN", cpi_pit_frame=cpi_ok, fx_to_base_pit_frame=fx_future
    )
    assert df_cn_0["mkt_amihud_median"].isna().all()
    assert df_cn_1["mkt_amihud_median"].isna().all()
    assert (df_cn_0["amihud_currency_basis"] == df_cn_1["amihud_currency_basis"]).all()

    # 2. 2A-P1-2: Partial override required_public_parquets=() emits NOT_CANONICAL & False!
    out_root = tmp_path / "layer_partial_and_rollback"
    mode_a = out_root / "modeA_pre2024"
    (mode_a / "macro_fred").mkdir(parents=True)
    pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_date": ["2023-06-05"],
            "avail_ts_ns": [_ts_ns("2023-06-05T21:00:00Z")],
            "value": [3.7],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    ).to_parquet(mode_a / "macro_fred" / "DGS10.parquet", index=False)

    aud = cli_mod.run_mode_a_certification_pipeline(
        out_root=out_root,
        v14_dataset_dir=tmp_path / "none1",
        v13_launch_dir=tmp_path / "none2",
        v10_continuo_dir=tmp_path / "none3",
        v11_crypto_dir=tmp_path / "none4",
        lake_v10_dir=tmp_path / "none5",
        external_v13_dir=tmp_path / "none6",
        external_v14_dir=tmp_path / "none7",
        skip_network=True,
        required_public_parquets=(),
    )
    assert aud["certification_mode"] == "modeA_pre2024_partial_override_NOT_CANONICAL"
    assert aud["canonical_certification_complete"] is False
    ma_man = json.loads((mode_a / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert ma_man["certification_mode"] == "modeA_pre2024_partial_override_NOT_CANONICAL"
    assert ma_man["canonical_certification_complete"] is False

    # 3. 4A-P1-2: Fault-inject OSError on the SINGLE atomic modeA_pre2024 symlink swap ->
    # rollback/untouched previous generation stays 100% byte-identical with zero staging dirs left!
    comp_p = mode_a / "derived_indices" / "us_pit_macro_composites.parquet"
    rev_p = mode_a / "derived_indices" / "us_revised_proxy_macro_non_pit.parquet"
    man_p = mode_a / "manifest_sha256.json"
    before_comp = comp_p.read_bytes()
    before_rev = rev_p.read_bytes()
    before_man = man_p.read_bytes()

    real_replace = os.replace
    pub_calls = {"n": 0}

    def _faulty_replace(src: str | Path, dst: str | Path) -> None:
        dst_p = Path(dst)
        if mode_a in dst_p.parents or dst_p.parent == out_root:
            if ".staging_modeA_" not in str(dst_p) and ".backup_modeA_" not in str(dst_p):
                pub_calls["n"] += 1
                if pub_calls["n"] == 1:
                    raise OSError("Simulated mid-publish disk fault on atomic swap")
        real_replace(src, dst)

    monkeypatch.setattr(cli_mod.os, "replace", _faulty_replace)
    with pytest.raises(OSError, match="Simulated mid-publish disk fault"):
        cli_mod.run_mode_a_certification_pipeline(
            out_root=out_root,
            v14_dataset_dir=tmp_path / "none1",
            v13_launch_dir=tmp_path / "none2",
            v10_continuo_dir=tmp_path / "none3",
            v11_crypto_dir=tmp_path / "none4",
            lake_v10_dir=tmp_path / "none5",
            external_v13_dir=tmp_path / "none6",
            external_v14_dir=tmp_path / "none7",
            skip_network=True,
            required_public_parquets=(),
        )
    monkeypatch.setattr(cli_mod.os, "replace", real_replace)
    assert pub_calls["n"] == 1  # ONE single atomic rename(2) swap!
    assert comp_p.read_bytes() == before_comp
    assert rev_p.read_bytes() == before_rev
    assert man_p.read_bytes() == before_man
    assert not list(out_root.glob(".staging_modeA_*"))
    assert not list(out_root.glob(".backup_modeA_*"))


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    u_ts=st.integers(min_value=0, max_value=(1 << 64) - 1),
)
def test_prop_pass5a_4a_p0_1_unsigned_clocks_always_rejected(u_ts: int) -> None:
    """Property 4A-P0-1: Any uint64 clock fails closed in asof_align_pit & Mode A seal."""
    dec = np.array([_ts_ns("2023-06-05T21:00:00Z")], dtype=np.int64)
    u_arr = np.array([u_ts], dtype=np.uint64)
    with pytest.raises(TypeError, match="signed integer"):
        asof_align_pit(dec, u_arr, np.array([1.0], dtype=np.float64))
    with pytest.raises(SealViolationError, match="unsigned"):
        assert_mode_a_sealed(pd.DataFrame({"obs_date": ["2023-06-05"], "avail_ts_ns": u_arr}))


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    year=st.integers(min_value=2023, max_value=2029),
    month=st.integers(min_value=1, max_value=12),
    day=st.integers(min_value=1, max_value=28),
)
def test_prop_pass5a_5a_p0_1_buybacks_shmrslt_invariance(year: int, month: int, day: int) -> None:
    """Property 5A-P0-1: Arbitrary SHMRSLTNOTICEDATE values cause 0.0 drift in buybacks clean."""
    base = pd.DataFrame(
        {
            "SECURITY_CODE": ["600000"],
            "NOTICEDATE": ["2023-06-05"],
            "SHMRSLTNOTICEDATE": ["2023-06-15"],
            "REPURPRICE": [10.0],
        }
    )
    mut = base.copy()
    mut["SHMRSLTNOTICEDATE"] = [f"{year:04d}-{month:02d}-{day:02d}"]
    c0, _ = sanitize_eastmoney_dataframe(base, "buybacks", mode="modeA_pre2024")
    c1, _ = sanitize_eastmoney_dataframe(mut, "buybacks", mode="modeA_pre2024")
    assert "SHMRSLTNOTICEDATE" not in c1.columns
    pd.testing.assert_frame_equal(c0, c1)


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    log10_scale=st.floats(min_value=-12.0, max_value=307.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass5a_3a_p1_3_extreme_volume_log_scale_invariance(log10_scale: float) -> None:
    """Property 3A-P1-3: Equal volumes across [1e-12, 1e307] yield exact log(2) without overflow."""
    vol_s = 10.0**log10_scale
    o2 = np.array([100.0, 100.0])
    h2 = np.array([101.0, 101.0])
    l2 = np.array([99.0, 99.0])
    c2 = np.array([100.5, 100.5])
    vw2 = np.array([100.2, 100.2])
    res = build_causal_intraday_traj_v15_8ch(
        13, np.array([2]), o2, h2, l2, c2, np.array([vol_s, vol_s]), vw2, slots=np.array([0, 1])
    )
    assert np.isfinite(res.features[1, 3])
    assert float(res.features[1, 3]) == pytest.approx(math.log(2.0), abs=1e-5)
    assert int(res.presence_i8[1, 3]) == PRESENCE_FRESH


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    spike=st.floats(min_value=10.0, max_value=1e6, allow_nan=False, allow_infinity=False),
    small=st.floats(min_value=1e-15, max_value=1e-10, allow_nan=False, allow_infinity=False),
)
def test_prop_pass5a_5a_p1_1_amihud_post_spike_window_recovery(spike: float, small: float) -> None:
    """Property 5A-P1-1: Once a huge earlier spike exits the 21d window, Amihud recovers exact."""
    r = np.full((22, 1), small, dtype=np.float64)
    r[0, 0] = spike
    dv = np.ones((22, 1), dtype=np.float64)
    res = compute_amihud_illiquidity(r, dv, np.ones((22, 1), dtype=bool), window=21)
    assert float(res["mkt_amihud_median"][21]) == pytest.approx(math.log1p(small * 1e6), rel=1e-9)


# ---------------------------------------------------------------------------
# Pass 6A-2 Astra Max Surgical Closures (ALL 26 Findings + Properties!)
# ---------------------------------------------------------------------------


def test_pass6a_p0_8_p0_9_p1_19_4a_p0_1_5a_p0_4_6a_p0_1_6a_p0_2(tmp_path: Path) -> None:
    """Pass 6A-2 all remaining P0 witnesses (P0-8/9, P1-19, 4A-P0-1, 5A-P0-4, 6A-P0-1/2)."""
    import io
    import zipfile

    from mars_titan.v15.data_pipeline.causal_derived_indices import _filter_series_for_strict_pit
    from mars_titan.v15.data_pipeline.public_harvesters import _parse_binance_spot_1d_zip

    # 1. P0-8: Alternate vintage_ts_col (Jan 2020) vs valid avail_ts_ns/vintage_date (Jan 2021)
    # MUST NOT leak 12% YoY or shocks into Jan 2020 decision!
    obs_13 = [f"2020-{m:02d}-01" for m in range(1, 13)] + ["2021-01-01"]
    vals_13 = [100.0 + float(i) for i in range(13)]
    vdf_alt = pd.DataFrame(
        {
            "obs_date": obs_13,
            "vintage_date": ["2021-01-15"] * 13,
            "avail_ts_ns": [_ts_ns("2021-01-16T14:30:00Z")] * 13,
            "alt_ts_ns": [_ts_ns("2020-01-16T14:30:00Z")] * 13,
            "value": vals_13,
            "is_strict_pit_eligible": [True] * 13,
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"] * 13,
        }
    )
    dec_jan20 = np.array([_ts_ns("2020-01-20T21:00:00Z")], dtype=np.int64)
    yoy_alt, _ = compute_same_vintage_pit_yoy(
        vdf_alt, dec_jan20, vintage_ts_col="alt_ts_ns", strict_pit_only=True
    )
    assert np.isnan(yoy_alt[0])
    sh_alt = compute_pit_release_innovation_shocks(
        vdf_alt, dec_jan20, vintage_ts_col="alt_ts_ns", strict_pit_only=True
    )
    assert np.isnan(sh_alt["release_innovation_raw"].iloc[0])

    # 2. P0-9: Cross-market CN alias on US tape fails closed (never maps to US stock or KF!)
    p_cn_alias = tmp_path / "us_with_cn_alias.parquet"
    pd.DataFrame(
        {
            "date": ["1963-01-02"],
            "asset": ["600000"],
            "ret_1d": [0.01],
            "instrument_type": [1],
            "asset_tier": ["cn_individual_1990_2005"],
        }
    ).to_parquet(p_cn_alias, index=False)
    with pytest.raises(ValueError, match="cross-market|disagree"):
        compute_century_parquet_causal_derived_indices(p_cn_alias, "US")

    p_cn_only_on_us = tmp_path / "us_with_cn_only.parquet"
    pd.DataFrame(
        {
            "date": ["1963-01-02"],
            "asset": ["600000"],
            "ret_1d": [0.01],
            "instrument_type": [3],
        }
    ).to_parquet(p_cn_only_on_us, index=False)
    with pytest.raises(ValueError, match="cross-market"):
        compute_century_parquet_causal_derived_indices(p_cn_only_on_us, "US")

    # 3. P1-19 (+ Pass 4A-FDA P1-4 parity): Reused ticker with distinct asset_uids NOT deduped!
    t_v = _ts_ns("2023-06-05T15:00:00Z")
    ev_u1 = CausalNewsEventV15(
        event_id="uid_9001",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="fnspid",
        ticker="XYZ",
        asset_uid=9001,
        headline="Company XYZ reports strong quarterly revenue growth",
        pub_ts_ns=t_v,
        arrival_ts_ns=t_v,
    )
    ev_u2 = CausalNewsEventV15(
        event_id="uid_9002",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="fnspid",
        ticker="XYZ",
        asset_uid=9002,
        headline="Company XYZ reports strong quarterly revenue growth",
        pub_ts_ns=t_v + 1_000_000_000,
        arrival_ts_ns=t_v + 1_000_000_000,
    )
    q_uid = filter_and_quarantine_events_causal([ev_u1, ev_u2])
    assert len(q_uid.accepted_events) == 2
    assert q_uid.accounting["n_dedup_with_lineage"] == 0

    # 4. 4A-P0-1: Boolean avail_ts_ns=True rejected BEFORE numeric coercion in filter & seal!
    df_bool_clk = pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_ts_ns": [True],
            "value": [3.7],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    with pytest.raises(TypeError, match="bool|signed integer"):
        _filter_series_for_strict_pit("DGS10", df_bool_clk, strict_pit_only=True)
    with pytest.raises(SealViolationError, match="boolean"):
        assert_mode_a_sealed(df_bool_clk, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)
    # Also boxed object-dtype Python bool!
    df_bool_obj = pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_ts_ns": pd.Series([True], dtype=object),
            "value": [3.7],
        }
    )
    with pytest.raises(SealViolationError, match="boolean"):
        assert_mode_a_sealed(df_bool_obj, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)

    # 5. 5A-P0-4: Unrecognized instrument_type on accredited MACRO_ROOT NEVER leaks to stock ch18!
    ep2 = np.array(
        [
            (dt.date(2023, 6, 2) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int64,
    )
    cut2 = np.array(
        [_ts_ns("2023-06-02T13:30:00Z"), _ts_ns("2023-06-05T13:30:00Z")], dtype=np.int64
    )
    t_m = _ts_ns("2023-06-02T15:00:00Z")
    ev_unk_macro = CausalNewsEventV15(
        event_id="fomc_unk_tag",
        market="US",
        instrument_type="UNRECOGNIZED_SCOPE_TAG",
        source="us_fomc",
        ticker=None,
        headline="FOMC rate decision",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
        is_macro=True,
    )
    ev_stk = CausalNewsEventV15(
        event_id="aapl_neutral",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="benzinga",
        ticker="AAPL",
        headline="Apple unveils desktop monitor",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
    )
    csr_unk, _ = compute_quantmind_causal_v15_csr(
        [ev_unk_macro, ev_stk],
        session_epochs=ep2,
        tickers=["AAPL"],
        market="US",
        instrument_types=["SINGLE_STOCK_US"],
        session_cutoff_ts_ns=cut2,
    )
    assert csr_unk.features.shape[0] == 1
    assert float(csr_unk.features[0, 18]) == 0.0

    # 6. 6A-P0-1: DGS10 obs Jan 2021 with avail Jan 2020 rejected; Binance mixed ms/us dropped!
    dgs_back = pd.DataFrame(
        {
            "obs_date": ["2021-01-04"],
            "avail_date": ["2020-01-04"],
            "avail_ts_ns": [_ts_ns("2020-01-04T21:00:00Z")],
            "value": [0.93],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    with pytest.raises(SealViolationError, match="avail_ts_ns < obs_date"):
        assert_mode_a_sealed(dgs_back, seal_ts_ns=SEAL_TS_NS, seal_iso=SEAL_DATE_ISO)
    comp_back = compute_pit_macro_composites(
        ["2020-01-06"], {"DGS10": dgs_back}, strict_pit_only=True
    )
    assert np.isnan(comp_back["dgs10"].iloc[0])

    # Binance mixed-unit row: June 5 2023 in microseconds (1685923200000000) vs June 4 2023 ms
    # (1685836800000) -> normalized close_ns < open_ns -> MUST be dropped!
    buf_m = io.BytesIO()
    with zipfile.ZipFile(buf_m, "w") as zf:
        zf.writestr(
            "BTCUSDT-1d-mixed.csv",
            "1685923200000000,100,101,99,100,10,1685836800000,1000,5,5,500,0\n",
        )
    df_mixed = _parse_binance_spot_1d_zip(buf_m.getvalue(), "BTCUSDT")
    assert len(df_mixed) == 0

    # 7. 6A-P0-2: Adding 16th declared industry first observed at idx 63 causes 0.0 drift at idx 62!
    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        CANONICAL_16_IND49_1926,
        _select_causal_turbulence_columns,
    )

    rng = np.random.default_rng(602)
    t_q = 70
    cols_15 = list(CANONICAL_16_IND49_1926[:15])
    cols_16 = list(CANONICAL_16_IND49_1926[:16])
    base_15 = rng.normal(0.0, 0.01, size=(t_q, 15))
    mat_16 = np.full((t_q, 16), np.nan, dtype=np.float64)
    mat_16[:, :15] = base_15
    mat_16[63:, 15] = rng.normal(0.0, 0.01, size=t_q - 63)

    _, _, ar15, _, _, p15, r15 = _select_causal_turbulence_columns(
        base_15, cols_15, declared_cols=CANONICAL_16_IND49_1926
    )
    _, _, ar16, _, _, p16, r16 = _select_causal_turbulence_columns(
        mat_16, cols_16, declared_cols=CANONICAL_16_IND49_1926
    )
    assert float(ar15[62]) == float(ar16[62])
    assert int(p15[62]) == int(p16[62]) and int(r15[62]) == int(r16[62])


def test_pass6a_p1_and_p2_closures(tmp_path: Path) -> None:
    """Pass 6A-2 P1+P2: VRP stale VIX, OFI signed/abs, scaler floor, buybacks key, gap, MA/ADV."""
    import importlib.util

    # 1. P1-17: stale_vix=True (and undated VIX) MUST emit NaN vrp, NEVER 0.0175!
    vrp_st = compute_vrp_and_vol_term_structure(
        np.array([20.0]), np.array([0.15]), stale_vix=np.array([True])
    )
    assert np.isnan(vrp_st["vrp"].iloc[0]) and np.isnan(vrp_st["vix_iv"].iloc[0])
    vix_undated = pd.DataFrame(
        {
            "avail_ts_ns": [_ts_ns("2023-06-05T20:00:00Z")],
            "value": [20.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    comp_st = compute_pit_macro_composites(
        ["2023-06-05"], {"VIX": vix_undated}, rv_21d_ann=np.array([0.15]), strict_pit_only=True
    )
    assert np.isnan(comp_st["vrp"].iloc[0])

    # 2. 5A-P1-2: Alternating [-4, +4, -4, +4] -> unsigned magnitude roots all 2 -> ZERO_SCALE!
    m5 = 5
    res_alt = build_causal_intraday_traj_v15_8ch(
        13,
        np.array([m5]),
        np.full(m5, 100.0),
        np.full(m5, 101.0),
        np.full(m5, 99.0),
        np.full(m5, 100.5),
        np.full(m5, 100.0),
        np.full(m5, 100.2),
        ofi_raw=np.array([-4.0, 4.0, -4.0, 4.0, 4.0]),
    )
    assert float(res_alt.features[4, 7]) == 0.0
    assert int(res_alt.presence_i8[4, 7]) == PRESENCE_STALE_PIT
    assert int(res_alt.absent_reason_u8[4, 7]) == ABSENT_ZERO_SCALE_DEGENERATE

    # 3. 5A-P1-5: min_active_obs=2 rejected fail-closed (< 32 spec floor)!
    with pytest.raises(ValueError, match="min_active_obs must be >= 32"):
        fit_quantmind_v15_asinh_scaler(
            np.full((2, 24), 2.0), np.ones((2, 2), dtype=np.uint8), min_active_obs=2
        )

    # 4. 6A-P1-1: SECURITY_CODE survives buybacks allowlist; losing all security keys fails closed!
    bb_ok = pd.DataFrame({"SECURITY_CODE": ["600000"], "NOTICEDATE": ["2023-06-05"]})
    clean_bb, _ = sanitize_eastmoney_dataframe(bb_ok, "buybacks", mode="modeA_pre2024")
    assert "SECURITY_CODE" in clean_bb.columns and len(clean_bb) == 1
    bb_nokey = pd.DataFrame({"NOTICEDATE": ["2023-06-05"], "REPURAMOUNTLIMIT": [1e6]})
    with pytest.raises(EastmoneyLeakageError, match="security identifier"):
        sanitize_eastmoney_dataframe(bb_nokey, "buybacks", mode="modeA_pre2024")

    # 5. 6A-P1-2: Century Amihud 21-session window & prev-close respect 30-session suspension gap!
    bdr_50 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1965-01-04", periods=50)]
    cent_gap_p = tmp_path / "cent_gap.parquet"
    ohlcv_gap_p = tmp_path / "ohlcv_gap.parquet"
    pd.DataFrame(
        {
            "date": bdr_50,
            "asset": ["IBM"] * 50,
            "ret_1d": [0.005] * 50,
            "asset_tier": ["stock"] * 50,
        }
    ).to_parquet(cent_gap_p, index=False)
    # 10 consecutive sessions (0..9), then 30-session suspension gap, then 2 sessions (40, 41)!
    obs_days = bdr_50[:10] + bdr_50[40:42]
    pd.DataFrame(
        {
            "ticker": ["IBM"] * len(obs_days),
            "session_date": obs_days,
            "open": [100.0 + i for i in range(len(obs_days))],
            "high": [101.0 + i for i in range(len(obs_days))],
            "low": [99.0 + i for i in range(len(obs_days))],
            "close": [100.5 + i for i in range(len(obs_days))],
            "volume": [1e5] * len(obs_days),
        }
    ).to_parquet(ohlcv_gap_p, index=False)
    df_gap, _ = compute_century_parquet_causal_derived_indices(
        cent_gap_p, "US", ohlcv_1962_1999_parquet=ohlcv_gap_p
    )
    # At session 41, only 1 post-gap return falls within the latest 21 market sessions (< 7 -> NaN!)
    assert np.isnan(df_gap["mkt_amihud_median"].iloc[41])

    # 6. 6A-P1-3: Flat 0.1 price never exceeds its own 20d mean; Crypto 1e16 + 21x 1.0 -> adv > 0!
    flat_px = np.full((50, 1), 0.1, dtype=np.float64)
    flat_r = np.zeros((50, 1), dtype=np.float64)
    bd_flat = compute_market_breadth(flat_r, flat_px, np.ones((50, 1), dtype=bool))
    assert float(bd_flat["pct_above_ma20"].iloc[43]) == 0.0

    cr_dates = [(dt.date(2023, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(25)]
    cr_rows = []
    for i, d in enumerate(cr_dates):
        qv_a = 1e16 if i == 0 else 1.0
        cr_rows.append(
            {
                "symbol": "COIN_A",
                "session_date": d,
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0 * (1.02**i),
                "volume": 1.0,
                "quote_volume": qv_a,
            }
        )
        for j in range(5):
            cr_rows.append(
                {
                    "symbol": f"COIN_B{j}",
                    "session_date": d,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.0,
                    "volume": 1.0,
                    "quote_volume": 1.0,
                }
            )
    p_cr_adv = tmp_path / "cr_adv.parquet"
    pd.DataFrame(cr_rows).to_parquet(p_cr_adv, index=False)
    df_cr_adv, _ = compute_crypto_daily_causal_derived_indices(p_cr_adv, seal_date=SEAL_DATE_ISO)
    # At session 22 (after 1e16 exited 21d window), COIN_A has lagged weight 1.0 equal to 5 flat
    # peers -> mkt_ret_dvw[22] == 0.02 / 6.0 (NOT 0.0 from canceled weight!)
    assert float(df_cr_adv["mkt_ret_dvw"].iloc[22]) == pytest.approx(0.02 / 6.0, rel=1e-6)

    # 7. 6A-P1-4: 6-channel VWAP preserves ch2 == 0.15 at extreme volume=1e308!
    out_v3 = build_causal_intraday_traj_v3(
        13,
        np.array([1]),
        np.array([100.0]),
        np.array([101.0]),
        np.array([99.0]),
        np.array([100.5]),
        np.array([1e308]),
        np.array([100.2]),
    )
    assert float(out_v3[0, 2]) == pytest.approx(0.15, abs=1e-6)

    # 8. 6A-P1-5: Shortened session_epochs (2 vs 3 price rows) fails closed with ValueError!
    p_trunc = tmp_path / "panel_trunc"
    p_trunc.mkdir()
    np.save(p_trunc / "session_epochs.npy", np.array([19000, 19001], dtype=np.int32))
    for nm in ("close_adj", "open_adj", "high_adj", "low_adj", "dollar_vol_raw", "adv_usd"):
        np.save(p_trunc / f"{nm}.npy", np.full((3, 2), 100.0, dtype=np.float32))
    np.save(p_trunc / "traded_mask.npy", np.ones((3, 2), dtype=bool))
    with pytest.raises(ValueError, match="session_epochs length"):
        compute_panel_causal_derived_indices(p_trunc, "US")

    # 9. 4A-P1-1: Absent DEXCHUS returns empty DataFrame (NOT None) matching future-only file!
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p6a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    fx_absent = cli_mod._load_pit_cny_to_usd_fx_frame(tmp_path / "no_such_ext_dir")
    assert fx_absent is not None and len(fx_absent) == 0

    # 10. 6A-P2-2 & 6A-P2-3: Empty unsigned/float clock rejected; [1850, INT64_MAX] age > 0!
    with pytest.raises(TypeError, match="signed integer"):
        asof_align_pit(
            np.array([], dtype=np.uint64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )
    with pytest.raises(TypeError, match="signed integer"):
        asof_align_pit(
            np.array([], dtype=np.float64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.float64),
        )
    v_ext, age_ext = asof_align_pit(
        np.array([np.iinfo(np.int64).max], dtype=np.int64),
        np.array([MIN_VALID_TS_NS], dtype=np.int64),
        np.array([42.0], dtype=np.float64),
    )
    assert float(v_ext[0]) == 42.0 and float(age_ext[0]) > 150_000.0


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    av_ts=st.integers(min_value=MIN_VALID_TS_NS, max_value=np.iinfo(np.int64).max - 1),
    delta_ns=st.integers(min_value=0, max_value=10**18),
)
def test_prop_pass6a_6a_p2_3_asof_age_always_nonnegative_full_int64_range(
    av_ts: int, delta_ns: int
) -> None:
    """Property 6A-P2-3: Age across full [1850, INT64_MAX] signed range is always finite >= 0."""
    dec_ts = min(np.iinfo(np.int64).max, av_ts + delta_ns)
    v_out, age_out = asof_align_pit(
        np.array([dec_ts], dtype=np.int64),
        np.array([av_ts], dtype=np.int64),
        np.array([1.0], dtype=np.float64),
    )
    assert float(v_out[0]) == 1.0
    assert math.isfinite(float(age_out[0])) and float(age_out[0]) >= 0.0


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    log10_vol=st.floats(min_value=-12.0, max_value=308.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass6a_6a_p1_4_v3_vwap_ch2_invariant_across_extreme_volume(
    log10_vol: float,
) -> None:
    """Property 6A-P1-4: 6-ch VWAP ch2 remains exact 0.15 across volume in [1e-12, 1e308]."""
    vol_v = 10.0**log10_vol
    out = build_causal_intraday_traj_v3(
        13,
        np.array([1]),
        np.array([100.0]),
        np.array([101.0]),
        np.array([99.0]),
        np.array([100.5]),
        np.array([vol_v]),
        np.array([100.2]),
    )
    assert float(out[0, 2]) == pytest.approx(0.15, abs=1e-5)


def test_pass7a_p0_closures_all_seven_witnesses(tmp_path: Path) -> None:
    """Pass 7A-2 ALL 7 P0s: P0-8, P0-9, 4A-P0-1, 5A-P0-4, 6A-P0-1, 7A-P0-1 (+ multires)."""
    import io
    import zipfile

    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        _filter_series_for_strict_pit,
        compute_pit_release_innovation_shocks,
        compute_same_vintage_pit_yoy,
    )
    from mars_titan.v15.data_pipeline.public_harvesters import (
        _parse_binance_spot_1d_zip,
        next_us_trading_session,
        parse_fred_csv,
        split_mode_a_mode_b,
    )

    # 1. P0-8: YoY & 2-edition shocks NEVER publish earlier than canonical avail_ts_ns,
    # AND year-2300 date floor never wraps signed int64!
    obs_13 = [f"2020-{m:02d}-01" for m in range(1, 13)] + ["2021-01-01"]
    vals_13 = [100.0 + float(i) for i in range(13)]
    vdf_yoy = pd.DataFrame(
        {
            "obs_date": obs_13,
            "vintage_date": ["2021-01-13"] * 13,
            "avail_ts_ns": np.full(13, _ts_ns("2021-01-14T14:30:00Z"), dtype=np.int64),
            "alt_ts_ns": np.full(13, _ts_ns("2021-01-13T10:00:00Z"), dtype=np.int64),
            "value": vals_13,
            "is_strict_pit_eligible": [True] * 13,
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"] * 13,
        }
    )
    dec_pair = np.array(
        [_ts_ns("2021-01-13T21:00:00Z"), _ts_ns("2021-01-14T21:00:00Z")], dtype=np.int64
    )
    yoy_out, _ = compute_same_vintage_pit_yoy(
        vdf_yoy, dec_pair, vintage_ts_col="alt_ts_ns", strict_pit_only=True
    )
    assert np.isnan(yoy_out[0])
    assert float(yoy_out[1]) == pytest.approx(12.0, abs=1e-9)

    # 2-edition shocks: edition 2 has canonical avail Feb 14 vs earlier alt clock Feb 13
    ed1 = pd.DataFrame(
        {
            "obs_date": ["2020-12-01", "2021-01-01"],
            "vintage_date": ["2021-01-13", "2021-01-13"],
            "avail_ts_ns": np.full(2, _ts_ns("2021-01-14T14:30:00Z"), dtype=np.int64),
            "alt_ts_ns": np.full(2, _ts_ns("2021-01-14T14:30:00Z"), dtype=np.int64),
            "value": [100.0, 102.0],
            "is_strict_pit_eligible": [True, True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"] * 2,
        }
    )
    ed2 = pd.DataFrame(
        {
            "obs_date": ["2020-12-01", "2021-01-01", "2021-02-01"],
            "vintage_date": ["2021-02-13"] * 3,
            "avail_ts_ns": np.full(3, _ts_ns("2021-02-14T14:30:00Z"), dtype=np.int64),
            "alt_ts_ns": np.full(3, _ts_ns("2021-02-13T10:00:00Z"), dtype=np.int64),
            "value": [100.0, 102.0, 108.0],
            "is_strict_pit_eligible": [True] * 3,
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"] * 3,
        }
    )
    dec_sh = np.array(
        [_ts_ns("2021-02-13T21:00:00Z"), _ts_ns("2021-02-14T21:00:00Z")], dtype=np.int64
    )
    sh_2ed = compute_pit_release_innovation_shocks(
        pd.concat([ed1, ed2], ignore_index=True),
        dec_sh,
        vintage_ts_col="alt_ts_ns",
        strict_pit_only=True,
    )
    assert np.isnan(sh_2ed["release_innovation_raw"].iloc[0])
    assert math.isfinite(float(sh_2ed["release_innovation_raw"].iloc[1]))

    # Year 2300 date-floor overflow check (no int64 wrap!)
    df_2300 = pd.DataFrame(
        {
            "obs_date": ["2300-01-01"],
            "avail_ts_ns": np.array([_ts_ns("2023-06-05T14:30:00Z")], dtype=np.int64),
            "value": [5.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    assert len(_filter_series_for_strict_pit("DGS10", df_2300, strict_pit_only=True)) == 0
    with pytest.raises(SealViolationError):
        assert_mode_a_sealed(df_2300)

    # 2. P0-9: Untagged post-1962 IND49_*-only US tape -> CRSP_PORTFOLIO_1926 (2), NOT stock (1);
    # AND market="US_EQ" canonicalizes to US (not CN)!
    p_ind49_only = tmp_path / "us_1965_ind49_untagged.parquet"
    pd.DataFrame(
        {
            "date": ["1965-01-04", "1965-01-04"],
            "asset": ["IND49_Agric", "IND49_Food"],
            "ret_1d": [0.01, -0.005],
        }
    ).to_parquet(p_ind49_only, index=False)
    df_kf, _ = compute_century_parquet_causal_derived_indices(p_ind49_only, "US_EQ")
    assert int(df_kf["instrument_type_id"].iloc[0]) == 2  # CRSP_PORTFOLIO_1926!
    assert str(df_kf["market"].iloc[0]) == "US"

    # 3. 4A-P0-1: Object Series of Python ints rejected; Boolean clock in split_mode_a_mode_b fails!
    df_obj_int = pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_ts_ns": pd.Series([_ts_ns("2023-06-06T13:30:00Z")], dtype=object),
            "value": [3.7],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    with pytest.raises(TypeError, match="signed integer"):
        _filter_series_for_strict_pit("DGS10", df_obj_int, strict_pit_only=True)
    with pytest.raises(SealViolationError, match="non-signed-integer"):
        assert_mode_a_sealed(df_obj_int)
    df_bool_modeb = pd.DataFrame(
        {
            "obs_ts_ns": np.array([SEAL_TS_NS + 1_000_000_000], dtype=np.int64),
            "avail_ts_ns": np.array([True], dtype=bool),
            "value": [3.7],
        }
    )
    with pytest.raises(SealViolationError, match="boolean"):
        split_mode_a_mode_b(df_bool_modeb)

    # 4. 5A-P0-4: Omitted instrument_type on accredited FOMC -> rejected (ch18 == 0.0);
    # AND explicit CN_ETF on US macro event -> rejected (never enters US ETF ch18)!
    ep2 = np.array(
        [
            (dt.date(2023, 6, 2) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int64,
    )
    cut2 = np.array(
        [_ts_ns("2023-06-02T13:30:00Z"), _ts_ns("2023-06-05T13:30:00Z")], dtype=np.int64
    )
    t_m = _ts_ns("2023-06-02T15:00:00Z")
    ev_fomc_omitted = CausalNewsEventV15(
        event_id="fomc_omitted",
        market="US",
        source="us_fomc",
        ticker=None,
        headline="FOMC decision",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
        is_macro=True,
    )
    ev_fomc_cn_etf = CausalNewsEventV15(
        event_id="fomc_cn_etf",
        market="US",
        instrument_type="CN_ETF",
        source="us_fomc",
        ticker=None,
        headline="FOMC decision tagged CN_ETF",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
        is_macro=True,
    )
    ev_aapl = CausalNewsEventV15(
        event_id="aapl_p7",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="benzinga",
        ticker="AAPL",
        headline="Apple updates hardware lineup",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
    )
    ev_spy = CausalNewsEventV15(
        event_id="spy_p7",
        market="US",
        instrument_type="US_ETF",
        source="benzinga",
        ticker="SPY",
        headline="SPY volume update",
        pub_ts_ns=t_m,
        arrival_ts_ns=t_m,
    )
    csr_p7, _ = compute_quantmind_causal_v15_csr(
        [ev_fomc_omitted, ev_fomc_cn_etf, ev_aapl, ev_spy],
        session_epochs=ep2,
        tickers=["AAPL", "SPY"],
        market="US",
        instrument_types=["SINGLE_STOCK_US", "US_ETF"],
        session_cutoff_ts_ns=cut2,
    )
    assert csr_p7.stats["n_mapped_macro"] == 0
    assert np.all(csr_p7.features[:, 18] == 0.0)

    # 5. 6A-P0-1: obs_ts_ns > avail_ts_ns WITHOUT obs_date fails; Binance 1-tick reversed dropped!
    df_no_od = pd.DataFrame(
        {
            "obs_ts_ns": np.array([_ts_ns("2021-01-04T00:00:00Z")], dtype=np.int64),
            "avail_ts_ns": np.array([_ts_ns("2020-01-04T21:00:00Z")], dtype=np.int64),
            "value": [0.93],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    )
    with pytest.raises(SealViolationError, match="avail_ts_ns < obs_ts_ns"):
        assert_mode_a_sealed(df_no_od)
    comp_no_od = compute_pit_macro_composites(
        ["2020-01-06"], {"DGS10": df_no_od}, strict_pit_only=True
    )
    assert np.isnan(comp_no_od["dgs10"].iloc[0])

    buf_rev1 = io.BytesIO()
    with zipfile.ZipFile(buf_rev1, "w") as zf:
        zf.writestr(
            "BTCUSDT-1d-rev1.csv",
            "1685923200000,100,101,99,100,10,1685923199999,1000,5,5,500,0\n",
        )
    assert len(_parse_binance_spot_1d_zip(buf_rev1.getvalue(), "BTCUSDT")) == 0

    # 6. 7A-P0-1: ALFRED T+1 skips US exchange holidays (Presidents' Day 2022-02-21, Good Friday)!
    assert next_us_trading_session(dt.date(2022, 2, 20)) == dt.date(2022, 2, 22)
    assert next_us_trading_session(dt.date(2008, 3, 20)) == dt.date(2008, 3, 24)
    alf_df = parse_fred_csv(
        b"observation_date,CPIAUCSL\n2022-01-01,281.9\n",
        "CPIAUCSL",
        vintage_date="2022-02-20",
    )
    assert alf_df["avail_date"].iloc[0] == "2022-02-22"
    assert int(alf_df["avail_ts_ns"].iloc[0]) == _ts_ns("2022-02-22T14:30:00Z")


def test_pass7a_p1_and_p2_closures_all_sixteen_witnesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass 7A-2 ALL P1 + P2 witnesses (4A-P1-2, 5A-P1-3, 6A-P1-1/2/3/6, 7A-P1-1..9, 7A-P2-1..3)."""
    import importlib.util
    import os

    from mars_titan.data.quantmind_v2_v14 import NewsEventV2, compute_quantmind_v2_csr
    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        CANONICAL_16_IND49_1926,
        _filter_series_for_strict_pit,
        _select_causal_turbulence_columns,
        _validate_strict_i64_series,
    )
    from mars_titan.v15.data_pipeline.eastmoney_allowlist import sanitize_eastmoney_parquet

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p7a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    # 1. 5A-P1-3: Default CenturyTapeConfig preserves Aug 1965 -> Sep 1 V14 compatibility!
    assert CenturyTapeConfig().shiller_cape_pit_lag_months == 1
    assert (
        shiller_cape_availability_dates(
            pd.Series(["1965-08"]), lag_months=CenturyTapeConfig().shiller_cape_pit_lag_months
        )
        .iloc[0]
        .strftime("%Y-%m-%d")
        == "1965-09-01"
    )
    assert (
        shiller_cape_availability_dates(
            pd.Series(["1965-08"]),
            lag_months=CenturyTapeConfig.v15_strict_pit().shiller_cape_pit_lag_months,
        )
        .iloc[0]
        .strftime("%Y-%m-%d")
        == "1965-12-29"
    )

    # 2. 6A-P1-1: Parquet sanitizer enforces surviving security identifier fail-closed!
    p_bb_nokey = tmp_path / "bb_nokey.parquet"
    pd.DataFrame({"NOTICEDATE": ["2023-06-05"], "REPURAMOUNTLIMIT": [1e6]}).to_parquet(
        p_bb_nokey, index=False
    )
    with pytest.raises(EastmoneyLeakageError, match="security identifier"):
        sanitize_eastmoney_parquet(p_bb_nokey, tmp_path / "out_bb.parquet", "buybacks")

    # 3. 6A-P1-2 & 6A-P1-6 & 7A-P2-3: 30 all-NaN dated sessions stay in date_to_idx;
    # ohlcv=None on post-1962 US stock -> DATA_MISSING (not ERA_ABSENT); empty horizon safe!
    bdr_50 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("1965-01-04", periods=50)]
    rets_gap = [0.005] * 10 + [float("nan")] * 30 + [0.005] * 10
    p_cent_nan_gap = tmp_path / "cent_nan_gap.parquet"
    p_ohlcv_nan_gap = tmp_path / "ohlcv_nan_gap.parquet"
    pd.DataFrame(
        {"date": bdr_50, "asset": ["IBM"] * 50, "ret_1d": rets_gap, "asset_tier": ["stock"] * 50}
    ).to_parquet(p_cent_nan_gap, index=False)
    obs_days = bdr_50[:10] + bdr_50[40:42]
    pd.DataFrame(
        {
            "ticker": ["IBM"] * len(obs_days),
            "session_date": obs_days,
            "open": [100.0 + i for i in range(len(obs_days))],
            "high": [101.0 + i for i in range(len(obs_days))],
            "low": [99.0 + i for i in range(len(obs_days))],
            "close": [100.5 + i for i in range(len(obs_days))],
            "volume": [1e5] * len(obs_days),
        }
    ).to_parquet(p_ohlcv_nan_gap, index=False)
    df_ng, _ = compute_century_parquet_causal_derived_indices(
        p_cent_nan_gap, "US", ohlcv_1962_1999_parquet=p_ohlcv_nan_gap
    )
    assert len(df_ng) == 50 and np.isnan(df_ng["mkt_amihud_median"].iloc[41])

    df_no_ohlcv, _ = compute_century_parquet_causal_derived_indices(
        p_cent_nan_gap, "US", ohlcv_1962_1999_parquet=None
    )
    assert int(df_no_ohlcv["liquidity_presence_i8"].iloc[0]) == PRESENCE_STALE_PIT
    assert int(df_no_ohlcv["liquidity_absent_reason_u8"].iloc[0]) == ABSENT_DATA_MISSING
    assert str(df_no_ohlcv["amihud_currency_basis"].iloc[0]) == "DATA_MISSING"

    p_sealed_all = tmp_path / "cent_sealed_out.parquet"
    pd.DataFrame(
        {"date": ["2024-01-02"], "asset": ["IBM"], "ret_1d": [0.01], "asset_tier": ["stock"]}
    ).to_parquet(p_sealed_all, index=False)
    df_empty, sum_empty = compute_century_parquet_causal_derived_indices(p_sealed_all, "US")
    assert len(df_empty) == 0 and sum_empty["n_sessions"] == 0 and sum_empty["first_date"] is None

    # 4. 6A-P1-3: Three identical 0.7 prices are NEVER strictly above their own 3-session mean!
    px07 = np.full((5, 1), 0.7, dtype=np.float64)
    r07 = np.zeros((5, 1), dtype=np.float64)
    bd07 = compute_market_breadth(r07, px07, np.ones((5, 1), dtype=bool), ma_windows=(3,))
    assert float(bd07["pct_above_ma3"].iloc[2]) == 0.0

    # 5. 7A-P1-2: Continuous stitch preserves all modern columns (mkt_ret_dvw, loo_dvw_*, MAs)!
    df_c_st = pd.DataFrame(
        {"date": ["1999-12-31"], "mkt_ret_ew": [0.01], "avail_ts_ns": [946_674_000_000_000_000]}
    )
    df_m_st = pd.DataFrame(
        {
            "date": ["2000-01-03"],
            "mkt_ret_ew": [0.02],
            "mkt_ret_dvw": [0.025],
            "loo_dvw_mean": [0.024],
            "pct_above_ma20": [0.6],
            "avail_ts_ns": [946_933_200_000_000_000],
        }
    )
    stitched = cli_mod._stitch_continuous_indices(df_c_st, df_m_st, "US")
    for req_c in ("mkt_ret_dvw", "loo_dvw_mean", "pct_above_ma20"):
        assert req_c in stitched.columns
        assert np.isnan(stitched[req_c].iloc[0])
        assert math.isfinite(float(stitched[req_c].iloc[1]))

    # 6. 7A-P1-3: 16 incomplete priority columns (missing day 0) do NOT displace 16 complete peers!
    rng = np.random.default_rng(713)
    t_q = 65
    cols_32 = list(CANONICAL_16_IND49_1926) + [f"ALT_{i}" for i in range(16)]
    mat_32 = rng.normal(0.0, 0.01, size=(t_q, 32))
    mat_32[0, :16] = np.nan  # First 16 priority columns each missing day 0!
    _, _, ar32, _, st32, p32, _ = _select_causal_turbulence_columns(
        mat_32, cols_32, declared_cols=CANONICAL_16_IND49_1926
    )
    assert str(st32[62]) == "OK" and int(p32[62]) == PRESENCE_FRESH and math.isfinite(ar32[62])

    # 7. 7A-P1-4: Stale VIX -> NaN vvix_ratio (NOT 5.0)!
    vrp_vv = compute_vrp_and_vol_term_structure(
        np.array([20.0]),
        np.array([0.15]),
        vvix=np.array([100.0]),
        stale_vix=np.array([True]),
    )
    assert np.isnan(vrp_vv["vvix_ratio"].iloc[0])

    # 8. 7A-P1-5: Old 2020 US equity filing NEVER replays onto grid row 2 of a 2023 grid!
    ep_2023 = np.array(
        [
            (dt.date(2023, 6, 1) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 2) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 5) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int64,
    )
    ev_old2020 = CausalNewsEventV15(
        event_id="sec_2020_old",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="us_sec_8k",
        ticker="AAPL",
        headline="Old 2020 filing",
        pub_ts_ns=_ts_ns("2020-01-15T15:00:00Z"),
        arrival_ts_ns=_ts_ns("2020-01-15T15:00:00Z"),
        is_filing=True,
    )
    assert assign_causal_session_index_v15(ev_old2020, session_epochs=ep_2023, market="US") == -1
    csr_old, _ = compute_quantmind_causal_v15_csr(
        [ev_old2020], session_epochs=ep_2023, tickers=["AAPL"], market="US"
    )
    assert csr_old.features.shape[0] == 0

    # 9. 7A-P1-6: V14 opt-in source_scoped_flood_quarantine is strictly ONLINE (adding 6th later
    # ticker NEVER retroactively quarantines first 5 tickers!).
    se_v14 = np.array(
        [
            (dt.date(2023, 6, 1) - dt.date(1970, 1, 1)).days,
            (dt.date(2023, 6, 2) - dt.date(1970, 1, 1)).days,
        ],
        dtype=np.int64,
    )
    tks_6 = [f"TK{i}" for i in range(6)]
    base_us = int(_ts_ns("2023-06-01T14:00:00Z") // 1000)
    evs_5 = [
        NewsEventV2(
            key=f"fn_{i}",
            timestamp_us=base_us + i * 1_000_000,
            has_exact_time=True,
            ticker=tks_6[i],
            headline="Repeated wire headline across tickers",
            source="fnspid",
        )
        for i in range(5)
    ]
    evs_6 = evs_5 + [
        NewsEventV2(
            key="fn_5",
            timestamp_us=base_us + 60_000_000,
            has_exact_time=True,
            ticker=tks_6[5],
            headline="Repeated wire headline across tickers",
            source="fnspid",
        )
    ]
    csr_5 = compute_quantmind_v2_csr(
        evs_5,
        session_epochs=se_v14,
        tickers=tks_6,
        market="US",
        source_scoped_flood_quarantine=True,
        max_fanout_tickers_per_headline=5,
    )
    csr_6 = compute_quantmind_v2_csr(
        evs_6,
        session_epochs=se_v14,
        tickers=tks_6,
        market="US",
        source_scoped_flood_quarantine=True,
        max_fanout_tickers_per_headline=5,
    )
    assert sorted(set(csr_5.asset_ids.tolist())) == [0, 1, 2, 3, 4]
    assert csr_6.asset_ids.tolist() == csr_5.asset_ids.tolist()  # 6th quarantined, first 5 EXACT!
    assert np.array_equal(csr_5.features, csr_6.features)

    # 10. 7A-P1-7: 21 valid flat bars (o=h=l=c=100) give Parkinson vol == 0.0 (NOT NaN)!
    p100 = np.full(21, 100.0, dtype=np.float64)
    v_flat = compute_volatility_suite(p100, p100, p100, p100, window=21)
    assert float(v_flat["pk_var"][-1]) == 0.0 and float(v_flat["pk_ann"][-1]) == 0.0

    # 11. 7A-P1-8: Missing crypto calendar day (June 1 -> June 3, June 2 absent) -> NaN daily ret!
    p_cr_gap = tmp_path / "cr_day_gap.parquet"
    pd.DataFrame(
        {
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "session_date": ["2023-06-01", "2023-06-03"],
            "open": [27000.0, 28000.0],
            "high": [27500.0, 28500.0],
            "low": [26500.0, 27500.0],
            "close": [27000.0, 29700.0],
            "volume": [100.0, 100.0],
            "quote_volume": [2.7e6, 2.97e6],
        }
    ).to_parquet(p_cr_gap, index=False)
    df_cr_g, _ = compute_crypto_daily_causal_derived_indices(p_cr_gap, seal_date=SEAL_DATE_ISO)
    assert np.isnan(df_cr_g["mkt_ret_ew"].iloc[1])

    # 12. 7A-P1-9: Source capitalization (us_sec_8k vs US_SEC_8K) deduplicates protected filings!
    t_f = _ts_ns("2023-06-05T15:00:00Z")
    f_lo = CausalNewsEventV15(
        event_id="sec_lo",
        accession_id="0000320193-23-000064",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="us_sec_8k",
        ticker="AAPL",
        asset_uid=1001,
        headline="Form 8-K filed",
        pub_ts_ns=t_f,
        arrival_ts_ns=t_f,
        is_filing=True,
    )
    f_hi = CausalNewsEventV15(
        event_id="sec_hi",
        accession_id="0000320193-23-000064",
        market="US",
        instrument_type="SINGLE_STOCK_US",
        source="US_SEC_8K",
        ticker="AAPL",
        asset_uid=1001,
        headline="Form 8-K filed",
        pub_ts_ns=t_f + 1_000,
        arrival_ts_ns=t_f + 1_000,
        is_filing=True,
    )
    q_cap = filter_and_quarantine_events_causal([f_lo, f_hi])
    assert len(q_cap.accepted_events) == 1 and q_cap.accounting["n_dedup_with_lineage"] == 1

    # 13. 7A-P2-2: Empty DataFrame with float/object/bool clock columns fails closed!
    df_empty_f = pd.DataFrame({"avail_ts_ns": pd.Series([], dtype="float64")})
    with pytest.raises(TypeError, match="signed integer"):
        _validate_strict_i64_series("avail_ts_ns", df_empty_f["avail_ts_ns"])
    with pytest.raises(TypeError, match="signed integer"):
        _filter_series_for_strict_pit("DGS10", df_empty_f, strict_pit_only=True)
    with pytest.raises(SealViolationError, match="non-signed-integer"):
        assert_mode_a_sealed(df_empty_f)

    # 14. 4A-P1-2 & 7A-P1-1 & 7A-P2-1: Relative --out-root works (no dangling symlink), prior gen
    # retained for active pinned readers, root manifests bound to modeA_pre2024/, and Mode B
    # reader ignores unsigned files outside manifest!
    monkeypatch.chdir(tmp_path)
    rel_out = Path("rel_clean_layer")
    (rel_out / "modeA_pre2024" / "macro_fred").mkdir(parents=True, exist_ok=True)
    dgs_p = rel_out / "modeA_pre2024" / "macro_fred" / "DGS10.parquet"
    pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_date": ["2023-06-06"],
            "avail_ts_ns": np.array([_ts_ns("2023-06-06T13:30:00Z")], dtype=np.int64),
            "value": [3.7],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_MARKET_PRICE"],
        }
    ).to_parquet(dgs_p, index=False)
    cli_mod.run_mode_a_certification_pipeline(
        out_root=rel_out,
        v14_dataset_dir=tmp_path / "none1",
        v13_launch_dir=tmp_path / "none2",
        v10_continuo_dir=tmp_path / "none3",
        v11_crypto_dir=tmp_path / "none4",
        lake_v10_dir=tmp_path / "none5",
        external_v13_dir=tmp_path / "none6",
        external_v14_dir=tmp_path / "none7",
        skip_network=True,
        required_public_parquets=(),
    )
    gen1_resolved = (rel_out / "modeA_pre2024").resolve()
    assert gen1_resolved.is_dir()
    assert (rel_out / "manifest_sha256.json").is_symlink()
    assert os.readlink(rel_out / "manifest_sha256.json").startswith("modeA_pre2024/")
    # Second publish retains gen1 so active pinned readers are NOT unlinked!
    cli_mod.run_mode_a_certification_pipeline(
        out_root=rel_out,
        v14_dataset_dir=tmp_path / "none1",
        v13_launch_dir=tmp_path / "none2",
        v10_continuo_dir=tmp_path / "none3",
        v11_crypto_dir=tmp_path / "none4",
        lake_v10_dir=tmp_path / "none5",
        external_v13_dir=tmp_path / "none6",
        external_v14_dir=tmp_path / "none7",
        skip_network=True,
        required_public_parquets=(),
    )
    gen2_resolved = (rel_out / "modeA_pre2024").resolve()
    assert gen2_resolved != gen1_resolved
    assert gen1_resolved.is_dir()  # Prior generation retained for active pinned readers!

    # 7A-P1-1: Mode B reader ignores an unsigned parquet outside the signed Mode A manifest!
    unsigned_extra = gen2_resolved / "macro_fred" / "ROGUE_UNSIGNED.parquet"
    pd.DataFrame(
        {
            "obs_date": ["2023-06-05"],
            "avail_ts_ns": np.array([_ts_ns("2023-06-06T13:30:00Z")], dtype=np.int64),
            "value": [99.9],
        }
    ).to_parquet(unsigned_extra, index=False)
    pinned_m = json.loads((gen2_resolved / "manifest_sha256.json").read_text(encoding="utf-8"))
    ser_bound, _ = cli_mod.load_harvested_mode_frames(
        gen2_resolved, allowed_rel_paths=set(pinned_m["files"].keys())
    )
    assert "DGS10" in ser_bound and "ROGUE_UNSIGNED" not in ser_bound


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    px_val=st.floats(min_value=1e-6, max_value=1e9, allow_nan=False, allow_infinity=False),
    w=st.integers(min_value=2, max_value=12),
)
def test_prop_pass7a_6a_p1_3_constant_price_never_above_own_mean(px_val: float, w: int) -> None:
    """Property 6A-P1-3: Any positive constant price NEVER exceeds its own w-session mean."""
    px = np.full((w + 2, 1), px_val, dtype=np.float64)
    rr = np.zeros((w + 2, 1), dtype=np.float64)
    bd = compute_market_breadth(rr, px, np.ones((w + 2, 1), dtype=bool), ma_windows=(w,))
    assert float(bd[f"pct_above_ma{w}"].iloc[-1]) == 0.0


@settings(derandomize=True, max_examples=25, deadline=None, database=None)
@given(
    day_offset=st.integers(min_value=0, max_value=12_500),
)
def test_prop_pass7a_7a_p0_1_next_us_trading_session_always_valid_xnys_session(
    day_offset: int,
) -> None:
    """Property 7A-P0-1: next_us_trading_session lands strictly > d on a real XNYS session."""
    from mars_titan.v15.data_pipeline.public_harvesters import (
        _get_xnys_sessions,
        next_us_trading_session,
    )

    d = dt.date(1990, 1, 1) + dt.timedelta(days=day_offset)
    nxt = next_us_trading_session(d)
    assert nxt > d and nxt.weekday() < 5
    sessions = _get_xnys_sessions()
    assert sessions is not None
    assert pd.Timestamp(nxt.isoformat()) in sessions


def test_pass8a_all_six_p1_and_six_p2_closures(tmp_path: Path) -> None:
    """Pass 8A-2 ALL 12 closures: 7A-P0-1, 7A-P1-5, P0-9 (5a+5b), 7A-P1-8, 8A-P2-1..6."""
    import importlib.util

    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        _align_pit_cpi_or_fx,
        _strictly_above_window_mean_last_axis,
        compute_pit_release_innovation_shocks,
        compute_same_vintage_pit_yoy,
    )
    from mars_titan.v15.data_pipeline.public_harvesters import (
        month_end_date,
        next_us_trading_session,
        us_session_open_utc_ns,
    )
    from mars_titan.v15.data_pipeline.quantmind_causal_v15 import quarantine_legacy_event_bucket

    # 1. 8A-P2-1: Pre-1970 US fixed NYSE holidays (NYD, Jul 4, Xmas + observed Fri/Mon) skipped!
    assert next_us_trading_session(dt.date(1965, 12, 31)) == dt.date(1966, 1, 3)  # Sat NYD
    assert next_us_trading_session(dt.date(1965, 7, 2)) == dt.date(1965, 7, 6)  # Sun Jul4 -> Mon5
    assert next_us_trading_session(dt.date(1965, 12, 23)) == dt.date(1965, 12, 27)  # Sat Xmas->Fri

    # 2. 7A-P0-1 + 8A-P2-2: --skip-network normalizes monthly REVISED_HISTORICAL_PROXY FRED
    # parquets to XNYS sessions AND populates cached HarvestRecord + reconciliation status=="ok"!
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "v15_harvest_clean_real_data.py"
    spec = importlib.util.spec_from_file_location("v15_harvest_cli_p8a", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    out_skip = tmp_path / "skip_monthly_fred"
    fred_dir = out_skip / "modeA_pre2024" / "macro_fred"
    fred_dir.mkdir(parents=True, exist_ok=True)
    # Monthly obs 2022-11-01 -> month_end=2022-11-30 + 30d = 2022-12-30 -> next weekday was
    # 2023-01-02 (NYD observed holiday!) -> MUST normalize to 2023-01-03!
    pd.DataFrame(
        {
            "series_id": ["CPIAUCSL"],
            "obs_date": ["2022-11-01"],
            "avail_date": ["2023-01-02"],
            "obs_ts_ns": np.array([_ts_ns("2022-11-01T00:00:00Z")], dtype=np.int64),
            "avail_ts_ns": np.array([us_session_open_utc_ns("2023-01-02")], dtype=np.int64),
            "value": [298.0],
            "timestamp_precision": ["DATE_ONLY_SHIFTED_T_PLUS_1"],
            "vintage_provenance": ["REVISED_HISTORICAL_PROXY"],
            "is_strict_pit_eligible": [False],
        }
    ).to_parquet(fred_dir / "CPIAUCSL.parquet", index=False)
    wb_dir = out_skip / "modeA_pre2024" / "macro_wb"
    wb_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "series_id": ["WB_GOLD_USD_OZ"],
            "obs_date": ["2022-11-01"],
            "avail_date": ["2022-12-15"],
            "obs_ts_ns": np.array([_ts_ns("2022-11-01T00:00:00Z")], dtype=np.int64),
            "avail_ts_ns": np.array([_ts_ns("2022-12-15T14:30:00Z")], dtype=np.int64),
            "value": [1750.0],
            "vintage_provenance": ["REVISED_HISTORICAL_PROXY"],
            "is_strict_pit_eligible": [False],
        }
    ).to_parquet(wb_dir / "wb_gold_monthly.parquet", index=False)
    aud_skip = cli_mod.run_mode_a_certification_pipeline(
        out_root=out_skip,
        v14_dataset_dir=tmp_path / "none1",
        v13_launch_dir=tmp_path / "none2",
        v10_continuo_dir=tmp_path / "none3",
        v11_crypto_dir=tmp_path / "none4",
        lake_v10_dir=tmp_path / "none5",
        external_v13_dir=tmp_path / "none6",
        external_v14_dir=tmp_path / "none7",
        skip_network=True,
        required_public_parquets=(),
    )
    cpi_norm = pd.read_parquet(out_skip / "modeA_pre2024" / "macro_fred" / "CPIAUCSL.parquet")
    exp_av = next_us_trading_session(month_end_date(2022, 11) + dt.timedelta(days=30)).isoformat()
    assert exp_av == "2023-01-03"
    assert str(cpi_norm["avail_date"].iloc[0]) == "2023-01-03"
    assert len(aud_skip["harvesters"]) >= 2
    assert aud_skip["reconciliation_vs_external_v14"]["resolutions"]["PGOLDUSDM"]["v15_status"] == (
        "ok"
    )

    # 3. 7A-P1-5: DATE_ONLY_SHIFTED_T_PLUS_1 pre-grid 2015 SEC 8-K returns -1 (nnz == 0)!
    se_jun = np.array(
        [(d.date() - dt.date(1970, 1, 1)).days for d in pd.bdate_range("2023-06-01", "2023-06-05")],
        dtype=np.int64,
    )
    ev_2015_donly = CausalNewsEventV15(
        source="US_SEC_8K",
        event_id="sec_2015_donly",
        headline="Historic 2015 SEC 8-K filing",
        pub_ts_ns=_ts_ns("2015-05-01T00:00:00Z"),
        precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        civil_date="2015-05-01",
        market="US",
        ticker="AAPL",
        instrument_type="SINGLE_STOCK_US",
        is_filing=True,
    )
    assert assign_causal_session_index_v15(ev_2015_donly, session_epochs=se_jun, market="US") == -1
    csr_2015, _ = compute_quantmind_causal_v15_csr(
        [ev_2015_donly], session_epochs=se_jun, tickers=["AAPL"], market="US"
    )
    assert csr_2015.features.shape[0] == 0
    # Valid prior trading day (2023-05-31 -> next XNYS session 2023-06-01) still maps to s_idx=0!
    ev_prev_donly = CausalNewsEventV15(
        source="US_SEC_8K",
        event_id="sec_prev_donly",
        headline="Prior session 8-K filing",
        pub_ts_ns=_ts_ns("2023-05-31T00:00:00Z"),
        precision=TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1,
        civil_date="2023-05-31",
        market="US",
        ticker="AAPL",
        instrument_type="SINGLE_STOCK_US",
        is_filing=True,
    )
    assert assign_causal_session_index_v15(ev_prev_donly, session_epochs=se_jun, market="US") == 0

    # 4. P0-9 (5a & 5b): Post-1962 pure-KF all-NaN date keeps CRSP_PORTFOLIO_1926 (-1, 6);
    # AND panel market="US_EQ" matches market="US" (SINGLE_STOCK_US, id=1, REAL_CPI_DEFLATED)!
    kf_rows = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "asset": aid,
            "ret_1d": float("nan") if i == 3 else 0.01 * (i + 1),
        }
        for i, d in enumerate(pd.bdate_range("1963-01-02", periods=6))
        for aid in ("IND49_01", "IND49_02")
    ]
    kf_pq = tmp_path / "kf_1963_allnan.parquet"
    pd.DataFrame(kf_rows).to_parquet(kf_pq, index=False)
    out_kf, _ = compute_century_parquet_causal_derived_indices(kf_pq, market="US")
    assert out_kf["instrument_type"].tolist() == ["CRSP_PORTFOLIO_1926"] * 6
    assert out_kf["liquidity_presence_i8"].tolist() == [-1] * 6
    assert out_kf["liquidity_absent_reason_u8"].tolist() == [6] * 6

    pdir = tmp_path / "panel_us_eq"
    pdir.mkdir()
    se_p = np.array(
        [(d.date() - dt.date(1970, 1, 1)).days for d in pd.bdate_range("2020-01-02", periods=25)],
        dtype=np.int32,
    )
    c_p = np.tile(np.arange(100.0, 125.0)[:, None], (1, 2))
    for fn, arr in (
        ("session_epochs.npy", se_p),
        ("close_adj.npy", c_p),
        ("open_adj.npy", c_p),
        ("high_adj.npy", c_p + 1.0),
        ("low_adj.npy", c_p - 1.0),
        ("traded_mask.npy", np.ones((25, 2), dtype=bool)),
        ("dollar_vol_raw.npy", c_p * 1e5),
        ("adv_usd.npy", c_p * 1e5),
    ):
        np.save(pdir / fn, arr)
    cpi_syn = pd.DataFrame(
        {
            "obs_date": ["2019-11-01"],
            "vintage_date": ["2019-12-15"],
            "avail_ts_ns": np.array([_ts_ns("2019-12-16T14:30:00Z")], dtype=np.int64),
            "value": [257.0],
            "is_strict_pit_eligible": [True],
            "vintage_provenance": ["TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1"],
        }
    )
    out_eq, _ = compute_panel_causal_derived_indices(pdir, market="US_EQ", cpi_pit_frame=cpi_syn)
    assert out_eq["market"].iloc[-1] == "US"
    assert out_eq["instrument_type"].iloc[-1] == "SINGLE_STOCK_US"
    assert int(out_eq["instrument_type_id"].iloc[-1]) == 1
    assert str(out_eq["amihud_currency_basis"].iloc[-1]) == "REAL_CPI_DEFLATED"

    # 5. 7A-P1-8: Crypto missing calendar day 2023-06-13 breaks adjacency across ret, CS, AR, vol!
    cr_rows = []
    for d in pd.date_range("2023-05-25", "2023-06-18", freq="D"):
        if d == pd.Timestamp("2023-06-13"):
            continue
        for sym in ("BTCUSDT", "ETHUSDT"):
            cv = 100.0 if d <= pd.Timestamp("2023-06-13") else 150.0
            cr_rows.append(
                {
                    "session_date": d.strftime("%Y-%m-%d"),
                    "symbol": sym,
                    "open": cv,
                    "high": cv * 1.02,
                    "low": cv * 0.98,
                    "close": cv,
                    "volume": 1000.0,
                    "quote_volume": cv * 1000.0,
                }
            )
    cr_gap_pq = tmp_path / "crypto_gap_0613.parquet"
    pd.DataFrame(cr_rows).to_parquet(cr_gap_pq, index=False)
    out_gap, _ = compute_crypto_daily_causal_derived_indices(cr_gap_pq)
    r18 = out_gap.loc[out_gap["date"] == "2023-06-18"].iloc[0]
    assert float(r18["vol_cc_21d_ann"]) == pytest.approx(0.0, abs=1e-12)
    assert float(r18["vol_yz_21d_ann"]) == pytest.approx(0.501402, abs=1e-4)
    assert float(r18["mkt_cs_spread_median"]) == pytest.approx(0.04, abs=1e-5)
    assert float(r18["mkt_ar_spread_median"]) == pytest.approx(0.0004, abs=1e-6)

    # 6. 8A-P2-3: Extreme dynamic range [1e16+2, 0.03*19] vs c=5e14+0.125 -> False (exact -0.07)!
    win_ext = np.array([[1e16 + 2.0] + [0.03] * 19], dtype=np.float64)
    cur_ext = np.array([5e14 + 0.125], dtype=np.float64)
    assert not bool(_strictly_above_window_mean_last_axis(cur_ext, win_ext)[0])

    # 7. 8A-P2-4: Empty DF with float64 avail_ts_ns raises TypeError in YoY, shocks, & CPI/FX!
    df_empty_bad = pd.DataFrame({"avail_ts_ns": pd.Series([], dtype="float64")})
    dec1 = np.array([_ts_ns("2023-06-05T14:30:00Z")], dtype=np.int64)
    with pytest.raises(TypeError, match="signed integer"):
        compute_same_vintage_pit_yoy(df_empty_bad, dec1)
    with pytest.raises(TypeError, match="signed integer"):
        compute_pit_release_innovation_shocks(df_empty_bad, dec1)
    with pytest.raises(TypeError, match="signed integer"):
        _align_pit_cpi_or_fx(dec1, df_empty_bad)

    # 8. 8A-P2-5: quarantine_legacy_event_bucket is strictly online + stale VVIX -> NaN vvix_ratio!
    class _StubEv:
        def __init__(self, ts: int, hl: str, src: str = "fnspid") -> None:
            self.timestamp_us = ts
            self.headline = hl
            self.source = src
            self.is_filing = False

    b5 = {i: [_StubEv(1000 + i, "Shared wire headline")] for i in range(5)}
    b6 = {**b5, 5: [_StubEv(2000, "Shared wire headline")]}
    k5, q5, _ = quarantine_legacy_event_bucket(b5, max_fanout_tickers=5)
    k6, q6, _ = quarantine_legacy_event_bucket(b6, max_fanout_tickers=5)
    assert sorted(k5.keys()) == [0, 1, 2, 3, 4] and q5 == 0
    assert sorted(k6.keys()) == [0, 1, 2, 3, 4] and q6 == 1

    vrp_vv_st = compute_vrp_and_vol_term_structure(
        np.array([20.0]),
        np.array([0.15]),
        vvix=np.array([100.0]),
        stale_vix=np.array([False]),
        stale_vvix=np.array([True]),
    )
    assert np.isnan(vrp_vv_st["vvix_ratio"].iloc[0])

    # 9. 8A-P2-6: Eastmoney rejects literal "None"/"nan" strings in security key columns!
    bb_lit_null = pd.DataFrame(
        {"SECURITY_CODE": ["None", "nan", "  "], "NOTICEDATE": ["2023-06-05"] * 3}
    )
    clean_null, rep_null = sanitize_eastmoney_dataframe(bb_lit_null, "buybacks")
    assert len(clean_null) == 0 and rep_null.rows_output == 0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    cur_v=st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
    win_vals=st.lists(
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
)
def test_prop_pass8a_8a_p2_3_strictly_above_mean_matches_exact_fraction(
    cur_v: float, win_vals: list[float]
) -> None:
    """Property 8A-P2-3: _strictly_above_window_mean_last_axis matches exact Fraction 100%."""
    from fractions import Fraction

    from mars_titan.v15.data_pipeline.causal_derived_indices import (
        _strictly_above_window_mean_last_axis,
    )

    w = len(win_vals)
    exact = Fraction(cur_v) * w > sum(Fraction(v) for v in win_vals)
    got = bool(
        _strictly_above_window_mean_last_axis(
            np.array([cur_v], dtype=np.float64),
            np.array([win_vals], dtype=np.float64),
        )[0]
    )
    assert got is exact
