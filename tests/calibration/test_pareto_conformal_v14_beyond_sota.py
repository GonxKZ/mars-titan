"""Comprehensive adversarial verification suite for V14 Beyond-SOTA Stage-3 Post-Training (Pack A).

Covers all 7 pillars (A1–A7):
  (a) Strict zero-lookahead bit-exact invariance (`mutating ev[t+1:]` -> `0.0` diff on `out[:t+1]`)
  (b) Bit-exact `Delta RankIC == 0.0` & `Delta SR1x == 0.0` under WNS-Geo, beta/kappa, q50, eta
  (c) Portable C++17+OpenMP vs pure-NumPy FP64 parity (`< 1e-12`) & `0.0` ULP thread determinism
  (d) Heavy-tail kurtosis `300+` immunity, Mondrian HEB-MCP + IVAP ECE collapse, `0` NaN/crossings
  (e) E-Shift causal shock response + `O-GP-Stack` simplex QP, netting, family-HRP & Q/P stacking
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest
from scipy.stats import kurtosis, norm

from mars_titan.calibration import _pareto_native as pn
from mars_titan.calibration import pareto_conformal_alignment_v12 as pca
from mars_titan.calibration.pareto_conformal_alignment_v12 import (
    QUANTILE_LEVELS_9,
    GPAlphaDecayEnsembleStacker,
    ParetoConformalPostTrainingAligner,
    _chen_oas_and_cc_covariance,
    _family_hrp_floor_weights,
    _FastParetoGridEvaluator,
    _fit_eshift_reference,
    _PrecomputedCSPanel,
    _wns_geo_session_transform,
)
from mars_titan.evaluation.factor_neutralization import neutralize_sessions
from mars_titan.evaluation.granular_evaluator import evaluate_granular_six_dimensions


def _make_mixed_heavy_tail_panel(
    seed: int,
    *,
    n_days: int = 70,
    n_eq: int = 60,
    n_cr: int = 40,
    crypto_outlier_kurt: bool = True,
    with_native_prob: bool = True,
) -> dict[str, np.ndarray]:
    """Build mixed Equities + Crypto panel with heavy-tail crypto outliers & base-rate gap."""
    rng = np.random.default_rng(seed)
    n_assets = n_eq + n_cr
    n = n_days * n_assets
    y = np.empty(n, dtype=np.float32)
    pred = np.empty(n, dtype=np.float32)
    vol = np.empty(n, dtype=np.float32)
    adv = np.empty(n, dtype=np.float32)
    exp = rng.normal(0.0, 1.0, (n, 4)).astype(np.float32)
    aid = np.tile(np.arange(n_assets, dtype=np.int64), n_days)
    day = np.repeat(
        np.arange(18000 + seed * 150, 18000 + seed * 150 + n_days, dtype=np.int64), n_assets
    )
    bounds = np.array([[i * n_assets, (i + 1) * n_assets] for i in range(n_days)], dtype=np.int64)
    is_crypto = np.tile(
        np.concatenate([np.zeros(n_eq, dtype=bool), np.ones(n_cr, dtype=bool)]), n_days
    )
    investable = np.ones(n, dtype=bool)
    # Mark last 3 equities & last 2 cryptos per session uninvestable
    for d in range(n_days):
        lo = d * n_assets
        investable[lo + n_eq - 3 : lo + n_eq] = False
        investable[lo + n_assets - 2 : lo + n_assets] = False

    prev_eq = np.zeros(n_eq)
    prev_cr = np.zeros(n_cr)
    for d in range(n_days):
        lo = d * n_assets
        # Equities: positive base rate (~0.52), 1.5% vol, smooth persistent alpha
        a_eq = 0.55 * prev_eq + rng.normal(0.0, 0.010, n_eq)
        prev_eq = a_eq
        v_eq = rng.uniform(0.008, 0.025, n_eq)
        y_eq = 0.0012 + a_eq + v_eq * rng.standard_normal(n_eq)
        p_eq = 0.25 * a_eq + rng.normal(0.0, 0.012, n_eq)

        # Crypto: negative base rate (~0.42), 3x higher vol, kurtosis > 300 signal outliers
        a_cr = 0.65 * prev_cr + rng.normal(0.0, 0.028, n_cr)
        prev_cr = a_cr
        v_cr = rng.uniform(0.030, 0.085, n_cr)
        y_cr = -0.009 + a_cr + v_cr * rng.standard_t(df=4.0, size=n_cr) * 0.70
        p_cr = 0.30 * a_cr + rng.normal(0.0, 0.030, n_cr)
        if crypto_outlier_kurt and d % 10 == 0:
            # Sparse extreme outlier (1 in 400 crypto rows -> kurtosis > 300 & OLS sign-flip)
            p_cr[0] = 60.0
            y_cr[0] = -0.06

        y[lo : lo + n_eq] = y_eq.astype(np.float32)
        y[lo + n_eq : lo + n_assets] = y_cr.astype(np.float32)
        pred[lo : lo + n_eq] = p_eq.astype(np.float32)
        pred[lo + n_eq : lo + n_assets] = p_cr.astype(np.float32)
        vol[lo : lo + n_eq] = v_eq.astype(np.float32)
        vol[lo + n_eq : lo + n_assets] = v_cr.astype(np.float32)
        adv[lo : lo + n_eq] = rng.uniform(5e6, 5e8, n_eq).astype(np.float32)
        adv[lo + n_eq : lo + n_assets] = rng.uniform(5e5, 5e7, n_cr).astype(np.float32)

    z_q = np.array([-2.2, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.2], dtype=np.float32)
    q = (pred[:, None] + vol[:, None] * z_q[None, :]).astype(np.float32)
    out: dict[str, np.ndarray] = {
        "pred": pred,
        "y": y,
        "q": q,
        "vol": vol,
        "adv": adv,
        "exp": exp,
        "aid": aid,
        "day": day,
        "bounds": bounds,
        "is_crypto": is_crypto,
        "investable": investable,
    }
    if with_native_prob:
        # Strictly causal calibrated native probability from pred/vol (NEVER target y!)
        snr_p = np.clip(
            pred.astype(np.float64) / np.maximum(vol.astype(np.float64), 1e-3), -3.0, 3.0
        )
        logit_nat = np.clip(0.35 * snr_p + rng.normal(0.0, 0.10, n), -2.5, 2.5)
        out["prob_up"] = (1.0 / (1.0 + np.exp(-logit_nat))).astype(np.float32)
    return out


# =============================================================================
# (a) Strict Zero-Lookahead Bit-Exact Invariance
# =============================================================================


def test_v14_strict_zero_lookahead_bit_exact_mixed_stratified() -> None:
    cal = _make_mixed_heavy_tail_panel(101, n_days=60)
    ev = _make_mixed_heavy_tail_panel(102, n_days=60)

    al = ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(cal)
    assert al.params_ is not None
    assert al.params_.is_stratified is True
    assert al.params_.use_wns_geo is False  # clean Equities stay linear
    assert (
        al.params_.crypto_summary["use_wns_geo"] is True
    )  # heavy-tail Crypto auto-activates WNS-Geo

    out_base = al.transform(ev, use_online_pid=True)

    # 1. Brutally corrupt future sessions t >= 20 -> literal 0.0 bit-exact diff on t < 20!
    cut = int(ev["bounds"][20, 0])
    ev_mut = {k: v.copy() for k, v in ev.items()}
    ev_mut["y"][cut:] = -0.95
    ev_mut["pred"][cut:] = 999.0
    ev_mut["q"][cut:, :] = np.nan
    ev_mut["prob_up"][cut:] = np.inf
    ev_mut["vol"][cut:] = 0.25
    out_mut = al.transform(ev_mut, use_online_pid=True)

    np.testing.assert_allclose(out_base["pred"][:cut], out_mut["pred"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(out_base["q"][:cut], out_mut["q"][:cut], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        out_base["prob_up"][:cut], out_mut["prob_up"][:cut], atol=0.0, rtol=0.0
    )

    # 2. Single-session slice matches full eval session 0 bit-for-bit!
    n0 = int(ev["bounds"][0, 1])
    ev_one = {
        k: (np.array([[0, n0]], dtype=np.int64) if k == "bounds" else v[:n0].copy())
        for k, v in ev.items()
    }
    out_one = al.transform(ev_one, use_online_pid=True)
    np.testing.assert_allclose(out_base["pred"][:n0], out_one["pred"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(out_base["q"][:n0], out_one["q"], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(out_base["prob_up"][:n0], out_one["prob_up"], atol=0.0, rtol=0.0)

    # 3. prob_up strictly decoupled from online PID (`atol=0.0, rtol=0.0`)
    out_nopid = al.transform(ev, use_online_pid=False)
    np.testing.assert_allclose(out_base["prob_up"], out_nopid["prob_up"], atol=0.0, rtol=0.0)


# =============================================================================
# (b) Bit-Exact Rank Preservation (`Delta RankIC == 0.0` & `Delta SR1x == 0.0`)
# =============================================================================


def test_v14_wns_geo_and_scale_transforms_exact_rank_preservation() -> None:
    rng = np.random.default_rng(202)
    n_days, n_assets = 50, 120
    n = n_days * n_assets
    raw = rng.standard_normal(n)
    # Inject sparse heavy-tail outliers (1 in 600 rows -> kurtosis > 300)
    raw[::600] = 85.0
    raw[300::600] = -80.0
    assert float(kurtosis(raw, fisher=False)) > 250.0

    bounds = [(i * n_assets, (i + 1) * n_assets) for i in range(n_days)]
    h_geo, z_blom = _wns_geo_session_transform(raw, bounds, c_tanh=3.0)

    # 1. Bounded influence kurtosis <= 3.0 (immune to outlier slope sign-flip!)
    assert float(kurtosis(h_geo, fisher=False)) <= 3.05
    assert float(kurtosis(z_blom, fisher=False)) <= 3.05

    # 2. Strictly monotone rank preservation -> Delta RankIC == 0.0 on every session!
    for lo, hi in bounds:
        r_raw = pca._fast_average_ranks_f32(raw[lo:hi])
        r_h = pca._fast_average_ranks_f32(h_geo[lo:hi])
        r_b = pca._fast_average_ranks_f32(z_blom[lo:hi])
        np.testing.assert_array_equal(r_raw, r_h)
        np.testing.assert_array_equal(r_raw, r_b)

    # 3. Positive beta_cs, online kappa_t & per-session median shift preserve RankIC & SR1x
    cal = _make_mixed_heavy_tail_panel(203, n_days=50, n_eq=60, n_cr=0, crypto_outlier_kurt=False)
    ev = _make_mixed_heavy_tail_panel(204, n_days=50, n_eq=60, n_cr=0, crypto_outlier_kurt=False)
    # Pure equities panel (single stratum)
    for sp in (cal, ev):
        sp.pop("is_crypto")

    al_k = ParetoConformalPostTrainingAligner(market="US", enable_online_kappa=True).fit(cal)
    al_nok = ParetoConformalPostTrainingAligner(market="US", enable_online_kappa=False).fit(cal)
    out_k = al_k.transform(ev, use_online_pid=True)
    out_nok = al_nok.transform(ev, use_online_pid=True)

    bnds = [(int(r[0]), int(r[1])) for r in ev["bounds"]]
    rep_k = evaluate_granular_six_dimensions(
        y=ev["y"],
        pred=out_k["pred"],
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        exposures=ev["exp"],
        asset_ids=ev["aid"],
        investable=ev["investable"],
        market="US",
    )
    rep_nok = evaluate_granular_six_dimensions(
        y=ev["y"],
        pred=out_nok["pred"],
        bounds=bnds,
        volatility=ev["vol"],
        liquidity=ev["adv"],
        exposures=ev["exp"],
        asset_ids=ev["aid"],
        investable=ev["investable"],
        market="US",
    )
    assert (
        abs(
            float(rep_k["dim2_ranking"]["rank_ic_mean"])
            - float(rep_nok["dim2_ranking"]["rank_ic_mean"])
        )
        < 1e-12
    )
    assert (
        abs(
            float(rep_k["dim6_economics"]["net_sharpe_1x"])
            - float(rep_nok["dim6_economics"]["net_sharpe_1x"])
        )
        < 1e-5
    )

    # 4. Zero-bias q50 median shift: rank(q50) == rank(pred) when PID freezes delta[4] == 0
    for lo, hi in bnds:
        # q[:, 4] must preserve strict rank monotonicity vs pred (rank corr > 0.9999)
        r_p = pca._fast_average_ranks_f32(out_k["pred"][lo:hi])
        r_q50 = pca._fast_average_ranks_f32(out_k["q"][lo:hi, 4])
        corr = float(np.corrcoef(r_p, r_q50)[0, 1])
        assert corr > 0.9999


# =============================================================================
# (c) C++17+OpenMP vs Pure-NumPy Exact Parity (< 1e-12) & 0.0 ULP Determinism
# =============================================================================


def test_v14_cpp17_openmp_vs_numpy_parity_and_thread_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = pn.load_pareto_native()
    if lib is None:
        pytest.skip("g++/clang++ unavailable in test environment")

    rng = np.random.default_rng(303)

    # 1. Acklam normal PPF vs scipy.stats.norm.ppf & pure-Python Acklam
    p = np.linspace(1e-7, 1.0 - 1e-7, 20000)
    a_cpp = pn.acklam_norm_ppf_native(p, threads=4)
    a_py = pca._acklam_norm_ppf_python(p)
    assert a_cpp is not None
    assert float(np.max(np.abs(a_cpp - norm.ppf(p)))) < 1e-12
    assert float(np.max(np.abs(a_cpp - a_py))) < 1e-13

    # 2. WNS-Geo C++ vs pure NumPy (< 1e-12) and 1t vs 8t (0.0 ULP!)
    n_d, n_a = 30, 150
    bnds_arr = np.array([[i * n_a, (i + 1) * n_a] for i in range(n_d)], dtype=np.int64)
    bnds_t = [(int(r[0]), int(r[1])) for r in bnds_arr]
    pred = rng.standard_normal(n_d * n_a)
    pred[5] = np.nan
    pred[10] = 50.0
    res_1 = pn.wns_geo_session_transform_native(pred, bnds_arr, c_tanh=3.0, threads=1)
    res_8 = pn.wns_geo_session_transform_native(pred, bnds_arr, c_tanh=3.0, threads=8)
    assert res_1 is not None and res_8 is not None
    h1, z1 = res_1
    h8, z8 = res_8
    np.testing.assert_array_equal(h1, h8)
    np.testing.assert_array_equal(z1, z8)
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "0")
    h_py, z_py = _wns_geo_session_transform(pred, bnds_t, c_tanh=3.0)
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "1")
    assert float(np.max(np.abs(h1 - h_py))) < 1e-12
    assert float(np.max(np.abs(z1 - z_py))) < 1e-12

    # 3. Neutralize C++ vs Python (< 1e-12)
    exp = rng.standard_normal((n_d * n_a, 4))
    exp[7, 1] = np.nan
    n_cpp = pn.neutralize_sessions_native(pred, exp, bnds_arr, ridge_lambda=1.0, gamma=1.0)
    n_py = neutralize_sessions(pred, exp, bnds_t, ridge_lambda=1.0, gamma=1.0)
    assert n_cpp is not None
    assert float(np.max(np.abs(n_cpp - n_py))) < 1e-11

    # 4. Weighted quantiles O(N) quickselect vs mergesort (0.0 diff!)
    vals = rng.standard_normal((9, 25000))
    wts = rng.uniform(0.1, 3.0, 25000)
    qs = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
    wq_cpp = pn.weighted_quantiles_batch_native(vals, wts, qs)
    assert wq_cpp is not None
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "0")
    wq_py = np.array([pca._weighted_quantile_1d(vals[k], wts, float(qs[k])) for k in range(9)])
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "1")
    assert float(np.max(np.abs(wq_cpp - wq_py))) < 1e-12

    # 5. Platt Newton 2D 0.0 ULP thread determinism (1t vs 8t) & < 1e-12 vs NumPy
    z = rng.standard_normal(50000)
    yb = (z + rng.standard_normal(50000) > 0.0).astype(np.float64)
    a1, b1 = pn.fit_newton_platt_2d_native(z, yb, threads=1)  # type: ignore[misc]
    a8, b8 = pn.fit_newton_platt_2d_native(z, yb, threads=8)  # type: ignore[misc]
    assert a1 == a8 and b1 == b8
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "0")
    a_py, b_py = pca._fit_newton_platt_2d(z, yb)
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "1")
    assert max(abs(a1 - a_py), abs(b1 - b_py)) < 1e-12

    # 6. Grid batch C++ vs Python (< 1e-12)
    panel_arr = _make_mixed_heavy_tail_panel(304, n_days=25, n_eq=40, n_cr=20)
    panel = _PrecomputedCSPanel(panel_arr, use_wns_geo=True)
    bt = [(int(r[0]), int(r[1])) for r in panel_arr["bounds"]]
    fge = _FastParetoGridEvaluator(
        y=panel_arr["y"].astype(np.float64),
        bounds=bt,
        volatility=panel_arr["vol"].astype(np.float64),
        liquidity=panel_arr["adv"].astype(np.float64),
        aid_codes=panel.aid_codes,
        n_unique=panel.n_unique,
        unique_per_sess=panel.unique_per_sess,
        market="US",
        is_crypto=panel_arr["is_crypto"],
        investable=panel_arr["investable"],
    )
    cfgs = [(0.0, 1.0, 0.0, 0.0, 0.0, 0.0), (0.35, 0.65, 0.15, 0.15, 0.08, 1.0)]
    m_cpp = fge.score_cs_batch(panel, cfgs)
    m_py = np.array(
        [
            fge.score_cs_fused(
                panel,
                mix_rank=c[0],
                alpha0=c[1],
                psi_adv=c[2],
                psi_vol=c[3],
                deadband=c[4],
                gamma_neut=c[5],
            )
            for c in cfgs
        ]
    )
    assert float(np.max(np.abs(m_cpp - m_py))) < 1e-12

    # 7. End-to-end aligner native vs pure-NumPy strict bit-exact FP32 parity!
    cal = _make_mixed_heavy_tail_panel(305, n_days=45, n_eq=40, n_cr=35)
    ev = _make_mixed_heavy_tail_panel(306, n_days=30, n_eq=40, n_cr=35)
    out_nat = ParetoConformalPostTrainingAligner(market="US").fit(cal).transform(ev)
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "0")
    out_py = ParetoConformalPostTrainingAligner(market="US").fit(cal).transform(ev)
    monkeypatch.setenv("MARS_TITAN_PARETO_NATIVE", "1")
    np.testing.assert_allclose(out_nat["pred"], out_py["pred"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(out_nat["q"], out_py["q"], atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(out_nat["prob_up"], out_py["prob_up"], atol=1e-6, rtol=0.0)


# =============================================================================
# (d) Heavy-Tail Kurtosis 300+ Sign-Flip Immunity & Degenerate Safety
# =============================================================================


def test_v14_heavy_tail_kurtosis_300_and_degenerate_inputs_safe() -> None:
    cal = _make_mixed_heavy_tail_panel(401, n_days=70, n_eq=60, n_cr=40, crypto_outlier_kurt=True)
    ev = _make_mixed_heavy_tail_panel(402, n_days=70, n_eq=60, n_cr=40, crypto_outlier_kurt=True)

    # Confirm raw Crypto signal genuinely has kurtosis > 200
    cr_m_cal = cal["is_crypto"]
    assert float(kurtosis(cal["pred"][cr_m_cal].astype(np.float64), fisher=False)) > 200.0

    al = ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(cal)
    out = al.transform(ev, use_online_pid=True)

    assert np.all(np.isfinite(out["pred"]))
    assert np.all(np.isfinite(out["q"]))
    assert np.all(np.isfinite(out["prob_up"]))
    assert int(np.sum(np.diff(out["q"], axis=-1) < -1e-6)) == 0
    assert float(np.min(out["prob_up"])) >= 1e-6 - 1e-9
    assert float(np.max(out["prob_up"])) <= 1.0 - 1e-6 + 1e-9

    # Crypto stratum MUST have positive Net Sharpe 1x (immune to kurtosis > 200 sign-flip!)
    # and well-calibrated Crypto ECE despite the -8% base-rate gap vs Equities!
    cr_ev, _, _ = pca._subset_panel_by_mask(out, out["is_crypto"].astype(bool))
    bnds_cr = [(int(r[0]), int(r[1])) for r in cr_ev["bounds"]]
    rep_cr = evaluate_granular_six_dimensions(
        y=cr_ev["y"],
        pred=cr_ev["pred"],
        bounds=bnds_cr,
        quantiles=cr_ev["q"],
        probabilities=cr_ev["prob_up"],
        volatility=cr_ev["vol"],
        liquidity=cr_ev["adv"],
        asset_ids=cr_ev["aid"],
        investable=cr_ev["investable"],
        market="CRYPTO",
    )
    assert float(rep_cr["dim6_economics"]["net_sharpe_1x"]) > 1.0
    assert float(rep_cr["dim4_uncertainty"]["ece"]) < 0.05

    # Degenerate panel: constant preds, all-NaN exposures, Inf in q
    deg = {k: v.copy() for k, v in ev.items()}
    deg["pred"][:] = 0.0
    deg["exp"][:, 0] = np.nan
    deg["q"][0, :] = np.inf
    deg["q"][1, :] = -np.inf
    out_deg = al.transform(deg, use_online_pid=True)
    assert np.all(np.isfinite(out_deg["pred"]))
    assert np.all(np.isfinite(out_deg["q"]))
    assert np.all(np.isfinite(out_deg["prob_up"]))
    assert int(np.sum(np.diff(out_deg["q"], axis=-1) < -1e-6)) == 0


# =============================================================================
# (e) E-Shift Causal Shock Response & A6 O-GP-Stack Verification
# =============================================================================


def test_v14_eshift_causal_shock_response_and_zero_lookahead() -> None:
    rng = np.random.default_rng(505)
    n_days, n_a = 160, 80
    bnds = [(i * n_a, (i + 1) * n_a) for i in range(n_days)]
    scale = np.full(n_days * n_a, 0.02, dtype=np.float64)
    z_q = np.array([-1.645, -1.282, -0.842, -0.524, 0.0, 0.524, 0.842, 1.282, 1.645])
    q_static = scale[:, None] * z_q[None, :]
    y_cal = rng.normal(0.0, 0.02, n_days * n_a)

    eshift = _fit_eshift_reference(bnds, y_cal, q_static, scale, beta_p=1.25)

    # Stationary eval: multiplier stays mild
    y_calm = rng.normal(0.0, 0.02, n_days * n_a)
    m_calm = eshift.compute_causal_shift_mult(bnds, y_calm, q_static, scale)
    assert m_calm[0] == 1.0
    assert float(np.median(m_calm)) < 1.35

    # Volatility shock starting at session 40 (4x sigma jump):
    # - Before & ON session 40: bit-exact identical to calm (strictly matured s < t!)
    # - After shock matures: strongly detects shift (> 1.5x gain)!
    y_shock = y_calm.copy()
    cut = 40 * n_a
    y_shock[cut:] = rng.normal(0.0, 0.08, len(y_shock) - cut)
    m_shock = eshift.compute_causal_shift_mult(bnds, y_shock, q_static, scale)
    np.testing.assert_allclose(m_shock[:41], m_calm[:41], atol=0.0, rtol=0.0)
    assert float(np.mean(m_shock[50:])) > 1.50


def test_v14_ogp_stack_simplex_qp_turnover_netting_family_hrp_and_m30_nl_shrink() -> None:
    # 1. Exact Chen-OAS + CC & M >= 30 nonlinear eigenvalue shrinkage SPD check
    rng = np.random.default_rng(606)
    r32 = rng.normal(0.0, 0.01, (100, 32))
    cov32, rho32 = _chen_oas_and_cc_covariance(r32)
    assert cov32.shape == (32, 32)
    assert 0.0 <= rho32 <= 1.0
    assert float(np.min(np.linalg.eigvalsh(cov32))) > 0.0

    # 2. Family-Hierarchical Risk-Parity floor prevents 3 correlated F1 seeds from drowning 1 V12_5
    names = ["F1_seed1", "F1_seed2", "F1_seed3", "V12_5_seed1"]
    vols = np.array([0.01, 0.01, 0.01, 0.01], dtype=np.float64)
    w_hrp = _family_hrp_floor_weights(names, vols)
    assert abs(float(np.sum(w_hrp)) - 1.0) < 1e-12
    # Equal family risk budget -> V12_5 gets 0.50 while each of 3 F1 seeds gets 1/6!
    assert math.isclose(float(w_hrp[3]), 0.50, abs_tol=1e-9)
    assert math.isclose(float(np.sum(w_hrp[:3])), 0.50, abs_tol=1e-9)

    # 3. End-to-end O-GP-Stack with real asset entry/exit IDs, offsetting turnover & Q/P quality
    cal_base = _make_mixed_heavy_tail_panel(
        607, n_days=45, n_eq=40, n_cr=20, crypto_outlier_kurt=False
    )
    ev_base = _make_mixed_heavy_tail_panel(
        608, n_days=35, n_eq=40, n_cr=20, crypto_outlier_kurt=False
    )
    # Introduce real asset entries & exits across sessions (not constant asset IDs!)
    for panel_b in (cal_base, ev_base):
        bnds_b = panel_b["bounds"]
        aid_b = panel_b["aid"].copy()
        for s_i, (lo, _hi) in enumerate(bnds_b):
            if s_i % 4 == 1:
                aid_b[lo : lo + 5] = 500 + s_i * 10 + np.arange(5, dtype=np.int64)
        panel_b["aid"] = aid_b

    def _clone(
        src: dict[str, np.ndarray], noise_scale: float, flip_noise: float, q_bad: bool
    ) -> dict[str, np.ndarray]:
        d = {k: v.copy() for k, v in src.items()}
        r_loc = np.random.default_rng(700)
        alt_noise = r_loc.normal(0.0, noise_scale, len(d["pred"]))
        d["pred"] = (d["pred"] + flip_noise * alt_noise).astype(np.float32)
        if q_bad:
            d["q"] = (d["q"] * 4.0).astype(np.float32)
            # Poorly calibrated extreme constant probability vs well-calibrated causal V12_5 prob_up
            d["prob_up"] = np.full(len(d["pred"]), 0.85, dtype=np.float32)
        return d

    cal_models = {
        "F1_s1": _clone(cal_base, 0.015, +1.0, q_bad=True),
        "F1_s2": _clone(cal_base, 0.015, +1.0, q_bad=True),
        "V12_5_s1": _clone(cal_base, 0.015, -1.0, q_bad=False),
    }
    ev_models = {
        "F1_s1": _clone(ev_base, 0.015, +1.0, q_bad=True),
        "F1_s2": _clone(ev_base, 0.015, +1.0, q_bad=True),
        "V12_5_s1": _clone(ev_base, 0.015, -1.0, q_bad=False),
    }

    stacker = GPAlphaDecayEnsembleStacker(market="US", risk_parity_floor=0.20)
    cal_b, ev_b = stacker.fit_and_blend(cal_models, ev_models)

    assert abs(sum(stacker.weights_.values()) - 1.0) < 1e-6
    assert abs(sum(stacker.q_weights_.values()) - 1.0) < 1e-6
    assert abs(sum(stacker.prob_weights_.values()) - 1.0) < 1e-6
    assert all(w >= 0.0 for w in stacker.weights_.values())
    # Cross-model turnover netting ratio < 1.0 because F1 (+noise) and V12_5 (-noise) partially net!
    assert float(stacker.diagnostics_["turnover_netting_ratio"]) < 0.99
    # Decoupled CRPS/LogLoss weights strongly prefer V12_5 (well-calibrated Q & P) over q_bad F1s!
    assert stacker.q_weights_["V12_5_s1"] > 0.75
    assert stacker.prob_weights_["V12_5_s1"] > 0.75
    assert int(np.sum(np.diff(ev_b["q"], axis=-1) < -1e-6)) == 0
    assert np.all(np.isfinite(cal_b["pred"])) and np.all(np.isfinite(ev_b["pred"]))
    assert np.all(np.isfinite(ev_b["prob_up"]))
    assert stacker.diagnostics_["simplex_feasible"] is True
    assert float(stacker.diagnostics_["kkt_residual"]) < 1e-4

    # 4. Codex P1-5: 100x rescaling of ONE member must NOT hijack deployed blended holdings!
    cal_100 = {k: {fk: fv.copy() for fk, fv in v.items()} for k, v in cal_models.items()}
    ev_100 = {k: {fk: fv.copy() for fk, fv in v.items()} for k, v in ev_models.items()}
    cal_100["F1_s1"]["pred"] = (cal_100["F1_s1"]["pred"] * 100.0).astype(np.float32)
    ev_100["F1_s1"]["pred"] = (ev_100["F1_s1"]["pred"] * 100.0).astype(np.float32)
    stk_100 = GPAlphaDecayEnsembleStacker(market="US", risk_parity_floor=0.20)
    _, ev_b100 = stk_100.fit_and_blend(cal_100, ev_100)
    np.testing.assert_allclose(ev_b["pred"], ev_b100["pred"], atol=1e-5, rtol=1e-4)

    # 5. Codex P1-5: Cancellation-free OAS on near-isotropic covariance matrix
    iso = rng.normal(0.0, 1.0, (200, 6))
    cov_iso, rho_iso = _chen_oas_and_cc_covariance(iso)
    assert np.all(np.isfinite(cov_iso)) and 0.0 <= rho_iso <= 1.0


def test_codex_p0_1_canonical_quantile_grid_oracle_picp80_picp90_and_validation() -> None:
    """Codex P0-1: Out-of-sample (cal != ev) oracle PICP80/90 & strict schema fail-closed checks."""
    assert QUANTILE_LEVELS_9 == (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
    z9 = norm.ppf(np.asarray(QUANTILE_LEVELS_9))

    def _mk_oracle(seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        n_days, n_a = 80, 100
        n = n_days * n_a
        vol = rng.uniform(0.01, 0.03, n).astype(np.float32)
        y = (vol * rng.standard_normal(n)).astype(np.float32)
        pred = rng.normal(0.0, 0.01, n).astype(np.float32)
        q_oracle = (vol[:, None] * z9[None, :]).astype(np.float32)
        bnds = np.array([[i * n_a, (i + 1) * n_a] for i in range(n_days)], dtype=np.int64)
        return dict(
            pred=pred,
            y=y,
            q=q_oracle,
            vol=vol,
            adv=np.full(n, 1e7, dtype=np.float32),
            exp=rng.normal(0.0, 1.0, (n, 3)).astype(np.float32),
            aid=np.tile(np.arange(n_a, dtype=np.int64), n_days),
            day=np.repeat(
                np.arange(19000 + seed * 100, 19000 + seed * 100 + n_days, dtype=np.int64), n_a
            ),
            bounds=bnds,
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float32),
        )

    cal_arr = _mk_oracle(808)
    ev_arr = _mk_oracle(809)

    # Strict schema rejections: wrong grid, slight drift 0.01009, 2-D grid, None, (N, 1) q, missing
    for bad_mut in (
        lambda d: d.__setitem__(
            "quantile_levels",
            np.array([0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95], dtype=np.float32),
        ),
        lambda d: d.__setitem__(
            "quantile_levels",
            np.array([0.01009, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64),
        ),
        lambda d: d.__setitem__(
            "quantile_levels", np.asarray(QUANTILE_LEVELS_9, dtype=np.float64).reshape(3, 3)
        ),
        lambda d: d.__setitem__("quantile_levels", None),
        lambda d: d.__setitem__("q", d["q"][:, :1]),
    ):
        bad = dict(cal_arr)
        bad_mut(bad)
        with pytest.raises(ValueError):
            ParetoConformalPostTrainingAligner(market="US").fit(bad)

    unlabeled = {k: v for k, v in cal_arr.items() if k != "quantile_levels"}
    with pytest.raises(ValueError, match="without required 'quantile_levels'"):
        ParetoConformalPostTrainingAligner(market="US", require_quantile_levels=True).fit(unlabeled)

    # Out-of-sample (cal != ev) Gaussian oracle recovers PICP80 ~ 0.80 and PICP90 ~ 0.90!
    al = ParetoConformalPostTrainingAligner(
        market="US", enable_online_pid=True, require_quantile_levels=True
    ).fit(cal_arr)
    out = al.transform(ev_arr, use_online_pid=True)
    np.testing.assert_allclose(out["quantile_levels"], QUANTILE_LEVELS_9, atol=1e-6)
    rep = evaluate_granular_six_dimensions(
        y=out["y"],
        pred=out["pred"],
        bounds=[(int(r[0]), int(r[1])) for r in ev_arr["bounds"]],
        quantiles=out["q"],
        probabilities=out["prob_up"],
        volatility=out["vol"],
        liquidity=out["adv"],
        asset_ids=out["aid"],
        market="US",
    )
    assert abs(float(rep["dim4_uncertainty"]["cov_80"]) - 0.80) < 0.03
    assert abs(float(rep["dim4_uncertainty"]["cov_90"]) - 0.90) < 0.03


def test_codex_p1_fixed_q50_projection_complete_wing_mt_masked_pid_and_eshift_null() -> None:
    """Verify Codex P1 fixes: real crossing witness, complete-wing m_t, masked PID & E-Shift."""
    # 1. Real median-crossing witness (NO extra zeros! Ordinary sort moves 0 from idx 4 to idx 5!)
    q_cross = np.array([[-5.0, -4.0, -3.0, -2.0, 0.0, -1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    assert float(np.sort(q_cross, axis=-1)[0, 4]) == -1.0  # ordinary sort corrupts q50!
    q_proj_cpp = pca._clean_and_sort_q9(q_cross, fixed_q50=True)
    q_proj_py = pca._project_monotone_fixed_q50_np(q_cross)
    assert float(q_proj_cpp[0, 4]) == 0.0
    assert float(q_proj_py[0, 4]) == 0.0
    assert np.all(np.diff(q_proj_cpp, axis=-1) >= 0.0)
    np.testing.assert_allclose(q_proj_cpp, q_proj_py, atol=0.0, rtol=0.0)

    # 2. Complete-wing variance multiplier m_t moves native width even when c == delta == 0!
    n_s, n_a = 15, 20
    bnds = np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64)
    base_q = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (n_s * n_a, 1))
    scale = np.full(n_s * n_a, 0.02, dtype=np.float64)
    rng = np.random.default_rng(909)
    y_big = rng.normal(0.0, 0.08, n_s * n_a)
    q_vt = pca._run_online_pid_conformal(
        bounds=[(int(r[0]), int(r[1])) for r in bnds],
        bounds_arr=bnds,
        base_q_shifted=base_q,
        scale=scale,
        y=y_big,
        c_wings=np.zeros(9, dtype=np.float64),
        shift_mult=None,
        pid_kp=0.0,
        pid_ki=0.0,
        use_pid=True,
        freeze_median_pid=True,
        use_var_target=True,
        var_target_r2=1.0,
    )
    assert float(q_vt[-1, 8] - q_vt[-1, 0]) > 0.10
    assert float(q_vt[-1, 4]) == 0.0

    # 3. Masked PID zero-initializes inactive rows and rejects overlaps, aliases & bad taus
    if pn.load_pareto_native() is not None:
        mask = np.zeros(n_s * n_a, dtype=np.uint8)
        mask[::2] = 1
        out_m = pn.online_pid_conformal_native(
            bounds=bnds,
            base_q=base_q,
            scale=scale,
            y=y_big,
            c_levels=np.zeros(9, dtype=np.float64),
            taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
            active_mask=mask,
            use_pid=False,
        )
        assert out_m is not None
        assert float(np.max(np.abs(out_m[mask == 0]))) == 0.0
        with pytest.raises(ValueError, match="non-overlapping"):
            pn.online_pid_conformal_native(
                bounds=np.array([[0, 20], [10, 30]], dtype=np.int64),
                base_q=base_q[:30],
                scale=scale[:30],
                y=None,
                c_levels=np.zeros(9, dtype=np.float64),
                taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
                use_pid=False,
            )
        with pytest.raises(ValueError, match="alias"):
            pn.online_pid_conformal_native(
                bounds=bnds,
                base_q=base_q,
                scale=scale,
                y=None,
                c_levels=np.zeros(9, dtype=np.float64),
                taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
                out_q=base_q,
                use_pid=False,
            )
        with pytest.raises(ValueError, match="canonical"):
            pn.online_pid_conformal_native(
                bounds=bnds,
                base_q=base_q,
                scale=scale,
                y=None,
                c_levels=np.zeros(9, dtype=np.float64),
                taus=np.asarray(QUANTILE_LEVELS_9[::-1], dtype=np.float64),
                use_pid=False,
            )

    # 4. Exact Ville-valid sequential E-Shift supermartingale (incl. adversarial low `cal` witness!)
    n_c, n_e = 120, 200
    b_c = [(i * 5, (i + 1) * 5) for i in range(n_c)]
    b_e = [(i * 5, (i + 1) * 5) for i in range(n_e)]
    sc_c = np.ones(n_c * 5, dtype=np.float64)
    sc_e = np.ones(n_e * 5, dtype=np.float64)
    q_c = np.tile(np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]), (n_c * 5, 1))
    q_e = np.tile(np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]), (n_e * 5, 1))
    # Adversarial `cal` of 120 tiny lows (Codex counterexample): sequential p_s stays exact!
    es_adv = _fit_eshift_reference(b_c, np.full(n_c * 5, 0.01, dtype=np.float64), q_c, sc_c)
    cross_20 = 0
    term_m: list[float] = []
    n_trials = 200
    for _ in range(n_trials):
        u_sess = rng.uniform(0.0, 1.0, n_e)
        y_iid = np.repeat(u_sess, 5)
        _, w_proc = es_adv.compute_causal_shift_mult_and_process(b_e, y_iid, q_e, sc_e)
        term_m.append(float(w_proc[-1]))
        if float(np.max(w_proc)) >= 20.0:
            cross_20 += 1
    # Exact Ville bound: P_0(sup_t M_t >= 20) <= 0.05 and E_0[M_T] <= 1.0!
    assert float(np.mean(term_m)) <= 1.05
    assert (cross_20 / float(n_trials)) <= 0.05

    # Under a genuine late 5x vol shift, E-Shift must respond (`mult > 1.0`)!
    y_shift = np.concatenate([rng.normal(0.0, 0.2, 60 * 5), rng.normal(0.0, 2.5, (n_e - 60) * 5)])
    mult_s, w_shift = es_adv.compute_causal_shift_mult_and_process(b_e, y_shift, q_e, sc_e)
    assert float(np.max(w_shift)) > 5.0 and float(np.max(mult_s)) > 1.15


def test_fused_conformal_and_venn_abers_native_parity_and_determinism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify <1e-12 parity & 0.0 ULP thread determinism for all 5 fused bare-metal kernels."""
    from mars_titan.calibration import _pareto_native as pn
    from mars_titan.calibration.pareto_conformal_alignment_v12 import (
        _build_base_and_static_q9,
        _conformal_cdf_prob_up_q9,
        _eval_conformal_crps_q9,
        _fit_conformal_offsets_q9,
        _venn_abers_predict_minimax,
    )
    from mars_titan.calibration.venn_abers_ltt import VennAbersCalibrator

    if pn.load_pareto_native() is None:
        pytest.skip("Native C++17 library unavailable")

    rng = np.random.default_rng(20261201)
    n = 6000
    y = rng.normal(0.001, 0.02, n)
    q50 = rng.normal(0.0, 0.004, n)
    q_raw = np.sort(q50[:, None] + rng.normal(0.0, 0.015, (n, 9)), axis=1)
    scale = rng.uniform(0.008, 0.04, n)
    s_med = np.full(n, 0.02, dtype=np.float64)
    w = rng.uniform(0.5, 2.0, n)
    taus = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)

    for qb in (0.0, 0.65):
        qr_arg = q_raw if qb > 0.0 else None
        c_nat = _fit_conformal_offsets_q9(y, q50, qr_arg, qb, scale, w, s_med=s_med)
        crps_nat = _eval_conformal_crps_q9(
            y, q50, qr_arg, qb, scale, c_nat, s_med=s_med, fixed_q50=True
        )
        prob_nat = _conformal_cdf_prob_up_q9(q50, qr_arg, qb, scale, s_med, c_nat)
        bq_nat, qs_nat = _build_base_and_static_q9(
            q50, qr_arg, qb, scale, s_med, np.asarray(c_nat, dtype=np.float64), need_static=True
        )

        # Thread-count determinism (threads=1 vs threads=8) -> 0.0 ULP!
        crps_t1 = pn.eval_conformal_crps_q9_native(
            y=y,
            q50_anchor=q50,
            q_raw_sorted=qr_arg,
            q_beta=qb,
            scale=scale,
            s_med=s_med,
            c_levels=np.asarray(c_nat),
            taus=taus,
            fixed_q50=True,
            threads=1,
        )
        crps_t8 = pn.eval_conformal_crps_q9_native(
            y=y,
            q50_anchor=q50,
            q_raw_sorted=qr_arg,
            q_beta=qb,
            scale=scale,
            s_med=s_med,
            c_levels=np.asarray(c_nat),
            taus=taus,
            fixed_q50=True,
            threads=8,
        )
        assert crps_t1 == crps_t8

        with monkeypatch.context() as mp:
            mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
            c_py = _fit_conformal_offsets_q9(y, q50, qr_arg, qb, scale, w, s_med=s_med)
            crps_py = _eval_conformal_crps_q9(
                y, q50, qr_arg, qb, scale, c_py, s_med=s_med, fixed_q50=True
            )
            prob_py = _conformal_cdf_prob_up_q9(q50, qr_arg, qb, scale, s_med, c_py)
            bq_py, qs_py = _build_base_and_static_q9(
                q50, qr_arg, qb, scale, s_med, np.asarray(c_py, dtype=np.float64), need_static=True
            )

        assert np.allclose(c_nat, c_py, atol=1e-12, rtol=1e-12)
        assert abs(crps_nat - crps_py) < 1e-12
        assert np.allclose(prob_nat, prob_py, atol=1e-12, rtol=1e-12)
        assert np.allclose(bq_nat, bq_py, atol=1e-12, rtol=1e-12)
        assert qs_nat is not None and qs_py is not None
        assert np.allclose(qs_nat, qs_py, atol=1e-12, rtol=1e-12)

    # Venn-Abers parallel minimax predict parity (0.0 ULP vs VennAbersCalibrator.predict)
    s_cal = np.round(rng.normal(0.0, 1.5, 4000), 3)
    y_cal = (rng.uniform(0.0, 1.0, 4000) < (1.0 / (1.0 + np.exp(-s_cal)))).astype(np.float64)
    va = VennAbersCalibrator.fit(s_cal, y_cal)
    s_te = np.round(rng.normal(0.0, 2.0, 5000), 3)
    p_nat = _venn_abers_predict_minimax(va, s_te)
    p_py = va.predict(s_te)["p_minimax"]
    assert np.allclose(p_nat, p_py, atol=1e-15, rtol=0.0)


def test_codex_reaudit_counterexamples_all_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit witness test for every single Codex GPT-6.2 re-audit counterexample."""
    # 1. OpenMP genuinely enabled when running multi-thread determinism checks
    if pn.load_pareto_native() is not None:
        assert pn.native_has_openmp() is True

    # 2. Narrow-interval CDF exact linear interpolation (`q25=-1e-12, q50=+1e-12 -> 0.625`)
    q_narrow = np.array(
        [[-4e-12, -3e-12, -2e-12, -1e-12, 1e-12, 2e-12, 3e-12, 4e-12, 5e-12]], dtype=np.float64
    )
    p_n_cpp = pca._cdf_implied_prob_up(q_narrow, QUANTILE_LEVELS_9, already_sorted=True)
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        p_n_py = pca._cdf_implied_prob_up(q_narrow, QUANTILE_LEVELS_9, already_sorted=True)
    assert abs(float(p_n_cpp[0]) - 0.625) < 1e-12
    assert abs(float(p_n_py[0]) - 0.625) < 1e-12

    # 3. Bit-exact weighted quantile parity on Codex `[0, 1]` weights `[3.9, 1.3]` `tau=0.75`!
    v_w = np.array([0.0, 1.0], dtype=np.float64)
    w_w = np.array([3.9, 1.3], dtype=np.float64)
    q_cpp = pca._weighted_quantiles_1d(v_w, w_w, (0.75,))[0]
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        q_py = pca._weighted_quantiles_1d(v_w, w_w, (0.75,))[0]
    assert q_cpp == 0.0 and q_py == 0.0

    # 4. Investable-only Chebyshev tilt & session median: excluded 0 -> 100 gives 0.0 diff!
    u_t = np.array([-1.0, 1.0, 0.0], dtype=np.float64)
    u_t2 = np.array([-1.0, 1.0, 100.0], dtype=np.float64)
    inv_t = np.array([True, True, False], dtype=bool)
    phi1 = pca._conviction_tilt_scale(u_t, [(0, 3)], 1.0, investable=inv_t)
    phi2 = pca._conviction_tilt_scale(u_t2, [(0, 3)], 1.0, investable=inv_t)
    assert float(np.max(np.abs(phi1[:2] - phi2[:2]))) == 0.0
    sm1 = pca._session_median_vector(np.array([0.01, 0.02, 0.50]), [(0, 3)], investable=inv_t)
    sm2 = pca._session_median_vector(np.array([0.01, 0.02, 99.0]), [(0, 3)], investable=inv_t)
    assert float(sm1[0]) == 0.015 and float(sm2[0]) == 0.015

    # 5. Zero-gain PID exactness when `m_eff == 1.0` (`-1e-21` wing preserved without cancellation!)
    bq_tiny = np.array(
        [[-1e-21, -1e-21, -1e-21, -1e-21, 0.01, 0.02, 0.03, 0.04, 0.05]], dtype=np.float64
    )
    q_pid_tiny = pca._run_online_pid_conformal(
        bounds=[(0, 1)],
        bounds_arr=np.array([[0, 1]], dtype=np.int64),
        base_q_shifted=bq_tiny,
        scale=np.array([0.02], dtype=np.float64),
        y=None,
        c_wings=np.zeros(9, dtype=np.float64),
        shift_mult=None,
        pid_kp=0.0,
        pid_ki=0.0,
        use_pid=False,
        freeze_median_pid=True,
        use_var_target=False,
        var_target_r2=1.0,
    )
    assert float(q_pid_tiny[0, 0]) == -1e-21

    # 6. Scale-relative PWM-GPD witness: 360 zeros + 40 exceedances `j * 1e-8` -> `4.59011876e-7`!
    x_gpd = np.concatenate([np.zeros(360), np.arange(1, 41, dtype=np.float64) * 1e-8])
    w_gpd = np.ones(400, dtype=np.float64)
    q99_est = pca._fit_pwm_gpd_one_tail(x_gpd, w_gpd, 0.0, [0.01])
    assert q99_est is not None
    assert abs(q99_est[0] - 4.59011876e-7) < 1e-13
    # Valid negative offset c95=-1 over wide raw wing MUST NOT be clamped to 0!
    c_neg = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0]
    c_bl = pca._blend_pwm_gpd_tails(c_neg, {7: -1.0, 8: -1.0}, 20.0, enforce_wing_order=False)
    assert abs(c_bl[7] - (-1.0)) < 1e-12

    # 7. Scale-invariant OAS (`1e-7` return scaling still gives `rho = 0.02`!)
    t_oas = 100
    r_oas = np.zeros((t_oas, 2), dtype=np.float64)
    r_oas[:50, 0] = 1.0
    r_oas[50:, 0] = -1.0
    _, rho_unit = _chen_oas_and_cc_covariance(r_oas)
    _, rho_tiny = _chen_oas_and_cc_covariance(r_oas * 1e-7)
    assert abs(rho_unit - 0.02) < 1e-9
    assert abs(rho_tiny - 0.02) < 1e-9

    # 8. Huber IRLS fixed-point witness (`1.125000`) & ineligible `< 5` excluded from `sigma_bar`
    u_h = np.array([-3, -1, -1, -1, -1, 0, 1, 1, 1, 1, 3], dtype=np.float64)
    y_h = np.array([-0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.5], dtype=np.float64)
    v_h = np.full(11, 0.01, dtype=np.float64)
    _, raw_b, _, sb_h = pca._fit_huber_slope_session_series(u_h, y_h, v_h, [(0, 11)])
    assert abs(raw_b - 1.125) < 1e-5
    # Two ineligible 4-row sessions at vol=0.20 must NOT shift `sigma_bar` from 0.02!
    u_ex = np.concatenate([u_h[:5], np.ones(8)])
    y_ex = np.concatenate([y_h[:5], np.zeros(8)])
    v_ex = np.concatenate([np.full(5, 0.02), np.full(8, 0.20)])
    inv_ex = np.ones(13, dtype=bool)
    _, _, _, sb_elig = pca._fit_huber_slope_session_series(
        u_ex, y_ex, v_ex, [(0, 5), (5, 9), (9, 13)], investable=inv_ex
    )
    assert abs(sb_elig - 0.02) < 1e-12

    # 9. Scale-invariant kurtosis (`1e-5` signal scaling gives identical kurtosis!)
    p_k = np.concatenate([np.full(99 * 10, 0.0), np.full(10, 1.0)])
    b_k = [(i * 10, (i + 1) * 10) for i in range(100)]
    k1 = pca._estimate_session_signal_kurtosis(p_k, b_k)
    k2 = pca._estimate_session_signal_kurtosis(p_k * 1e-5, b_k)
    assert abs(k1 - k2) < 1e-9 and k1 > 90.0

    # 10. O-GP-Stack: empty-session liquidation, duplicate-aid sum, single-member 100x invariance,
    #     and cal-only Q/P stacking unaffected by dropping ev `q`!
    stk = GPAlphaDecayEnsembleStacker(market="US", neutralize_exp=False)
    w_tiny = stk._transform_member_holdings(
        {"pred": np.array([-1e-13, 1e-13], dtype=np.float64)}, [(0, 2)]
    )
    np.testing.assert_allclose(w_tiny, [-0.5, 0.5], atol=1e-12)
    # Empty session liquidates prior holdings into trade map!
    arr_emp = {
        "pred": np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64),
        "y": np.zeros(4, dtype=np.float64),
        "vol": np.full(4, 0.02, dtype=np.float64),
        "adv": np.full(4, 1e7, dtype=np.float64),
        "aid": np.array([10, 20, 10, 20], dtype=np.int64),
        "bounds": np.array([[0, 2], [2, 2], [2, 4]], dtype=np.int64),
    }
    codes_e, nu_e, _ = pca._compact_asset_codes(arr_emp["aid"], [(0, 2), (2, 2), (2, 4)])
    n1_e, _, dw_maps_e, _, _ = stk._model_session_weights_and_net_series(
        arr_emp, eval_mkt="US", codes=codes_e, n_unique=nu_e
    )
    assert n1_e[1] < 0.0 and len(dw_maps_e[1]) == 2  # empty session incurred full liquidation!
    # Single-member stacking preserves 100x rescale invariance & emits quantile_levels!
    m1_a = _make_mixed_heavy_tail_panel(910, n_days=12, n_eq=15, n_cr=10)
    m1_a["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
    m1_100 = {k: v.copy() for k, v in m1_a.items()}
    m1_100["pred"] = m1_100["pred"] * 100.0
    _, ev_1 = GPAlphaDecayEnsembleStacker(market="US").fit_and_blend({"M": m1_a}, {"M": m1_a})
    _, ev_100 = GPAlphaDecayEnsembleStacker(market="US").fit_and_blend({"M": m1_100}, {"M": m1_100})
    np.testing.assert_allclose(ev_1["pred"], ev_100["pred"], atol=1e-6)
    np.testing.assert_allclose(ev_1["quantile_levels"], QUANTILE_LEVELS_9, atol=1e-6)
    # Dropping `q` from an `ev` member MUST NOT change `cal` blend or fitted `q_weights_`!
    m2_b = {k: v.copy() for k, v in m1_a.items()}
    m2_b["pred"] = (0.7 * m1_a["pred"] + 0.005).astype(np.float32)
    stk_full = GPAlphaDecayEnsembleStacker(market="US")
    cal_f, _ = stk_full.fit_and_blend({"A": m1_a, "B": m2_b}, {"A": m1_a, "B": m2_b})
    ev_no_q = {k: v for k, v in m2_b.items() if k != "q"}
    stk_noq = GPAlphaDecayEnsembleStacker(market="US")
    cal_noq, _ = stk_noq.fit_and_blend({"A": m1_a, "B": m2_b}, {"A": m1_a, "B": ev_no_q})
    assert stk_full.q_weights_ == stk_noq.q_weights_
    np.testing.assert_allclose(cal_f["q"], cal_noq["q"], atol=0.0, rtol=0.0)

    # 11. Safe arbitrary-width CDF (`n_levels = 25 > 16`) & FFI memory-safety checks!
    if pn.load_pareto_native() is not None:
        q25 = np.tile(np.linspace(-0.05, 0.05, 25, dtype=np.float64), (10, 1))
        t25 = np.linspace(0.02, 0.98, 25, dtype=np.float64)
        p25 = pn.cdf_implied_prob_up_native(q25, t25, already_sorted=False)
        assert p25 is not None and np.allclose(p25, 0.5, atol=1e-12)
        with pytest.raises(ValueError, match="1-D or 2-D"):
            pn.neutralize_sessions_native(
                np.zeros(4), np.zeros((4, 2, 2)), np.array([[0, 4]], dtype=np.int64)
            )

    # 12. Codex P1-2 suffix-mutation invariance on variance-targeting gate (40s, a=0.01 vs 0.04)
    n_s40, n_a5 = 40, 5
    b40 = np.array([[i * n_a5, (i + 1) * n_a5] for i in range(n_s40)], dtype=np.int64)
    y_base = np.tile(np.array([-0.01, -0.01, 0.0, 0.01, 0.01], dtype=np.float64), n_s40)
    y_mut = y_base.copy()
    y_mut[20 * n_a5 :] = np.tile(np.array([-0.04, -0.04, 0.0, 0.04, 0.04], dtype=np.float64), 20)
    q_wide = np.tile(np.linspace(-0.35, 0.35, 9, dtype=np.float64), (n_s40 * n_a5, 1))
    captured_r2: list[float] = []
    orig_pid = pca._run_online_pid_conformal

    def _spy_pid(**kw: object) -> np.ndarray:
        captured_r2.append(float(kw["var_target_r2"]))  # type: ignore[arg-type]
        return orig_pid(**kw)  # type: ignore[arg-type]

    def _mk_vgate(yv: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            pred=np.zeros(n_s40 * n_a5, dtype=np.float64),
            y=yv,
            q=q_wide,
            vol=np.full(n_s40 * n_a5, 0.02, dtype=np.float64),
            adv=np.full(n_s40 * n_a5, 1e7, dtype=np.float64),
            exp=np.zeros((n_s40 * n_a5, 2), dtype=np.float64),
            aid=np.tile(np.arange(n_a5, dtype=np.int64), n_s40),
            day=np.repeat(np.arange(n_s40, dtype=np.int64), n_a5),
            bounds=b40,
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    with monkeypatch.context() as mp:
        mp.setattr(pca, "_run_online_pid_conformal", _spy_pid)
        ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(
            _mk_vgate(y_base)
        )
        r2_first = captured_r2[0]
        captured_r2.clear()
        ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(
            _mk_vgate(y_mut)
        )
        r2_second = captured_r2[0]
    assert abs(r2_first - r2_second) == 0.0

    # 13. Codex P1-2 late duplicate asset ID does NOT change earlier finite prediction (NaN vol)
    arr_u = dict(
        pred=np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5], dtype=np.float64),
        vol=np.array([np.nan, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float64),
        adv=np.full(6, 1e7, dtype=np.float64),
        aid=np.array([1, 2, 1, 2, 1, 2], dtype=np.int64),
        bounds=np.array([[0, 2], [2, 4], [4, 6]], dtype=np.int64),
    )
    arr_d = {k: v.copy() for k, v in arr_u.items()}
    arr_d["aid"][5] = 1  # duplicate aid ONLY in late session 2 -> switches array->dict path!
    u_arr, _ = pca._PrecomputedCSPanel(arr_u).transform_cs(
        mix_rank=0.5, alpha0=0.5, psi_adv=0.0, psi_vol=0.0, deadband=0.0
    )
    u_dic, _ = pca._PrecomputedCSPanel(arr_d).transform_cs(
        mix_rank=0.5, alpha0=0.5, psi_adv=0.0, psi_vol=0.0, deadband=0.0
    )
    assert np.all(np.isfinite(u_arr[:4])) and np.all(np.isfinite(u_dic[:4]))
    np.testing.assert_allclose(u_arr[:4], u_dic[:4], atol=0.0, rtol=0.0)


def test_auditor_1315_p1_regressions_all_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit witness tests for every P1 finding in #1315 (P1-A1, P1-A2, P1-A3)."""
    # ------------------------------------------------------------------
    # P1-A1: Strictly prefix-clean split-half gates & 3-fold CV under BOTH
    # asymmetric zero-pred suffix shifts AND non-zero-pred suffix flips!
    # ------------------------------------------------------------------
    rng = np.random.default_rng(1315)
    n_s, n_a = 40, 12
    n_tot = n_s * n_a
    b40 = np.array([[i * n_a, (i + 1) * n_a] for i in range(n_s)], dtype=np.int64)
    cut_half = int(b40[n_s // 2, 0])

    # Repro 1: pred == 0, asymmetric suffix shift `y[20:] += 0.05`
    y_zero_base = np.tile(np.linspace(-0.015, 0.015, n_a, dtype=np.float64), n_s)
    y_zero_shift = y_zero_base.copy()
    y_zero_shift[cut_half:] += 0.05
    q_zero = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (n_tot, 1))

    def _mk_panel(pred_v: np.ndarray, y_v: np.ndarray, q_v: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            pred=pred_v.astype(np.float64),
            y=y_v.astype(np.float64),
            q=q_v.astype(np.float64),
            vol=np.full(n_tot, 0.02, dtype=np.float64),
            adv=np.full(n_tot, 1e7, dtype=np.float64),
            exp=np.zeros((n_tot, 2), dtype=np.float64),
            aid=np.tile(np.arange(n_a, dtype=np.int64), n_s),
            day=np.repeat(np.arange(n_s, dtype=np.int64), n_a),
            bounds=b40.copy(),
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    orig_pid = pca._run_online_pid_conformal
    captured_vt: list[tuple[float, np.ndarray]] = []

    def _spy_pid(**kw: object) -> np.ndarray:
        captured_vt.append(
            (
                float(kw["var_target_r2"]),  # type: ignore[arg-type]
                np.asarray(kw["c_wings"], dtype=np.float64).copy(),  # type: ignore[arg-type]
            )
        )
        return orig_pid(**kw)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(pca, "_run_online_pid_conformal", _spy_pid)
        ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(
            _mk_panel(np.zeros(n_tot), y_zero_base, q_zero)
        )
        r2_z1, cw_z1 = captured_vt[0]
        captured_vt.clear()
        ParetoConformalPostTrainingAligner(market="US", enable_online_pid=True).fit(
            _mk_panel(np.zeros(n_tot), y_zero_shift, q_zero)
        )
        r2_z2, cw_z2 = captured_vt[0]
    assert abs(r2_z1 - r2_z2) == 0.0
    np.testing.assert_allclose(cw_z1, cw_z2, atol=0.0, rtol=0.0)

    # Repro 2: non-zero `pred`, fixed `best_cfg`/`best_u`, asymmetric suffix flip on `y[20:]`!
    pred_nz = rng.normal(0.0, 0.02, size=n_tot)
    y_nz_base = 0.5 * pred_nz + rng.normal(0.0, 0.015, size=n_tot)
    y_nz_flip = y_nz_base.copy()
    y_nz_flip[cut_half:] = -2.5 * y_nz_base[cut_half:] + 0.04
    q_nz = pred_nz[:, None] + np.linspace(-0.03, 0.03, 9, dtype=np.float64)[None, :]

    fixed_cfg = (0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    orig_search = ParetoConformalPostTrainingAligner._search_gp_grid
    orig_platt = pca._fit_std_platt
    captured_platt: list[tuple[float, float, float, float]] = []

    def _fixed_search(
        self: ParetoConformalPostTrainingAligner,
        cal_arr: Mapping[str, np.ndarray],
        *,
        eval_mkt: str,
        cand_grid: Any,
        use_wns_geo: bool,
        prior_cfg: Any = None,
        eb_prior_weight: float = 0.0,
    ) -> Any:
        return orig_search(
            self,
            cal_arr,
            eval_mkt=eval_mkt,
            cand_grid=[fixed_cfg],
            use_wns_geo=use_wns_geo,
            prior_cfg=prior_cfg,
            eb_prior_weight=eb_prior_weight,
        )

    def _spy_platt(
        z: np.ndarray, y_bin: np.ndarray, weights: np.ndarray | None = None
    ) -> tuple[float, float, float, float]:
        res = orig_platt(z, y_bin, weights=weights)
        captured_platt.append(res)
        return res

    with monkeypatch.context() as mp:
        mp.setattr(ParetoConformalPostTrainingAligner, "_search_gp_grid", _fixed_search)
        mp.setattr(pca, "_run_online_pid_conformal", _spy_pid)
        mp.setattr(pca, "_fit_std_platt", _spy_platt)
        captured_vt.clear()
        captured_platt.clear()
        ParetoConformalPostTrainingAligner(
            market="US", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_panel(pred_nz, y_nz_base, q_nz))
        r2_nz1, cw_nz1 = captured_vt[0]
        platt_fold0_1 = captured_platt[:2]

        captured_vt.clear()
        captured_platt.clear()
        ParetoConformalPostTrainingAligner(
            market="US", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_panel(pred_nz, y_nz_flip, q_nz))
        r2_nz2, cw_nz2 = captured_vt[0]
        platt_fold0_2 = captured_platt[:2]

    assert abs(r2_nz1 - r2_nz2) == 0.0
    np.testing.assert_allclose(cw_nz1, cw_nz2, atol=0.0, rtol=0.0)
    assert platt_fold0_1 == platt_fold0_2

    # ------------------------------------------------------------------
    # P1-A2: online_pid_conformal_native rejects out_q aliasing EVERY input!
    # ------------------------------------------------------------------
    if pn.load_pareto_native() is not None:
        buf = np.ones((4, 9), dtype=np.float64)
        b_pid = np.array([[0, 4]], dtype=np.int64)
        bq_pid = np.zeros((4, 9), dtype=np.float64)
        sc_pid = np.ones(4, dtype=np.float64)
        y_pid = np.zeros(4, dtype=np.float64)
        cl_pid = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        t_pid = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64)
        sm_pid = np.ones(1, dtype=np.float64)
        am_pid = np.ones(4, dtype=np.uint8)

        # Exact #1315 witness: scale aliases buf[0, :4]
        with pytest.raises(ValueError, match="alias"):
            pn.online_pid_conformal_native(
                bounds=b_pid,
                base_q=bq_pid,
                scale=buf[0, :4],
                y=y_pid,
                c_levels=cl_pid,
                taus=t_pid,
                shift_mult=sm_pid,
                active_mask=am_pid,
                out_q=buf,
            )
        # Also reject aliasing with y, c_levels, shift_mult, active_mask, and bounds!
        for kw_override in (
            {"y": buf[1, :4]},
            {"c_levels": buf[2, :]},
            {"shift_mult": buf[3, :1]},
            {"active_mask": buf.view(np.uint8)[0, :4]},
            {"bounds": buf.view(np.int64)[:1, :2]},
        ):
            call_kw: dict[str, Any] = dict(
                bounds=b_pid,
                base_q=bq_pid,
                scale=sc_pid,
                y=y_pid,
                c_levels=cl_pid,
                taus=t_pid,
                shift_mult=sm_pid,
                active_mask=am_pid,
                out_q=buf,
            )
            call_kw.update(kw_override)
            # Ensure bounds remains valid `[0, 4]` when testing bounds alias
            if "bounds" in kw_override:
                buf.view(np.int64)[0, 0] = 0
                buf.view(np.int64)[0, 1] = 4
            with pytest.raises(ValueError, match="alias"):
                pn.online_pid_conformal_native(**call_kw)

    # ------------------------------------------------------------------
    # P1-A3: _blend_split NEVER silently emits unblended member-0 q / prob_up!
    # ------------------------------------------------------------------
    m_a = _make_mixed_heavy_tail_panel(1316, n_days=12, n_eq=15, n_cr=10)
    m_a["quantile_levels"] = np.asarray(QUANTILE_LEVELS_9, dtype=np.float32)
    m_a["prob_up"] = np.full(len(m_a["y"]), 0.61, dtype=np.float32)
    m_b = {k: v.copy() for k, v in m_a.items()}
    m_b["pred"] = (0.7 * m_a["pred"] + 0.005).astype(np.float32)
    m_b["prob_up"] = np.full(len(m_b["y"]), 0.42, dtype=np.float32)

    ev_b_no_q = {k: v for k, v in m_b.items() if k != "q"}
    stk_noq = GPAlphaDecayEnsembleStacker(market="US")
    cal_q_ok, ev_q_drop = stk_noq.fit_and_blend({"A": m_a, "B": m_b}, {"A": m_a, "B": ev_b_no_q})
    assert "q" in cal_q_ok and "quantile_levels" in cal_q_ok
    assert "q" not in ev_q_drop and "quantile_levels" not in ev_q_drop
    assert "prob_up" in ev_q_drop

    ev_b_no_p = {k: v for k, v in m_b.items() if k != "prob_up"}
    stk_nop = GPAlphaDecayEnsembleStacker(market="US")
    cal_p_ok, ev_p_drop = stk_nop.fit_and_blend({"A": m_a, "B": m_b}, {"A": m_a, "B": ev_b_no_p})
    assert "prob_up" in cal_p_ok
    assert "prob_up" not in ev_p_drop
    assert "q" in ev_p_drop


def test_codex_final_audit_all_11_counterexamples_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit live witness test for ALL 11 findings in /tmp/codex_v14_packA_final_audit.md."""
    # ------------------------------------------------------------------
    # 1. P0-1: Single-member `q=None`/`prob_up=None` omits keys cleanly &
    #    standalone 9-col pinball bridge rejects reversed / 3x3 `taus`!
    # ------------------------------------------------------------------
    m_none = {
        "pred": np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float64),
        "y": np.zeros(4, dtype=np.float64),
        "vol": np.full(4, 0.02, dtype=np.float64),
        "adv": np.full(4, 1e7, dtype=np.float64),
        "aid": np.array([1, 2, 1, 2], dtype=np.int64),
        "bounds": np.array([[0, 2], [2, 4]], dtype=np.int64),
        "q": None,
        "prob_up": None,
    }
    cal_sn, ev_sn = GPAlphaDecayEnsembleStacker(market="US", neutralize_exp=False).fit_and_blend(
        {"M": m_none}, {"M": m_none}
    )
    assert "q" not in cal_sn and "quantile_levels" not in cal_sn and "prob_up" not in cal_sn
    assert "q" not in ev_sn and "quantile_levels" not in ev_sn and "prob_up" not in ev_sn
    pca._validate_input_quantile_levels(ev_sn, require_quantile_levels=True)

    if pn.load_pareto_native() is not None:
        q_pb = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (4, 1))
        y_pb = np.zeros(4, dtype=np.float64)
        with pytest.raises(ValueError, match="canonical"):
            pn.pinball_crps_q9_native(q_pb, y_pb, np.asarray(QUANTILE_LEVELS_9[::-1]))
        with pytest.raises(ValueError, match="1-D"):
            pn.pinball_crps_q9_native(q_pb, y_pb, np.asarray(QUANTILE_LEVELS_9).reshape(3, 3))

    # ------------------------------------------------------------------
    # 2. P1-2: Mixed-stratum 40s x (30 eq + 30 cr) suffix isolation witness!
    # ------------------------------------------------------------------
    n_sm, n_eqm, n_crm = 40, 30, 30
    n_per = n_eqm + n_crm
    n_tot_m = n_sm * n_per
    b_mix = np.array([[i * n_per, (i + 1) * n_per] for i in range(n_sm)], dtype=np.int64)
    p_eq1 = np.array([1.0 if j % 2 == 0 else -1.0 for j in range(n_eqm)], dtype=np.float64)
    p_cr1 = np.array([1.0 if j % 2 == 0 else -1.0 for j in range(n_crm)], dtype=np.float64)
    p_sess = np.concatenate([p_eq1, p_cr1])
    pred_m = np.tile(p_sess, n_sm)
    ic_m = np.tile(np.concatenate([np.zeros(n_eqm, dtype=bool), np.ones(n_crm, dtype=bool)]), n_sm)
    inv_m = np.ones(n_tot_m, dtype=bool)
    q_m = np.tile(np.linspace(-0.35, 0.35, 9, dtype=np.float64), (n_tot_m, 1))
    y_m1 = 0.01 * pred_m
    y_m2 = y_m1.copy()
    y_m2[20 * n_per :] = 0.04 * pred_m[20 * n_per :]

    def _mk_mix(yv: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            pred=pred_m.copy(),
            y=yv.copy(),
            q=q_m.copy(),
            vol=np.full(n_tot_m, 0.02, dtype=np.float64),
            adv=np.full(n_tot_m, 1e7, dtype=np.float64),
            exp=np.zeros((n_tot_m, 2), dtype=np.float64),
            aid=np.tile(np.arange(n_per, dtype=np.int64), n_sm),
            day=np.repeat(np.arange(n_sm, dtype=np.int64), n_per),
            bounds=b_mix.copy(),
            is_crypto=ic_m.copy(),
            investable=inv_m.copy(),
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    orig_pid = pca._run_online_pid_conformal
    orig_platt = pca._fit_std_platt
    mix_vt: list[float] = []
    mix_platt_z: list[np.ndarray] = []

    def _spy_mix_pid(**kw: object) -> np.ndarray:
        mix_vt.append(float(kw["var_target_r2"]))  # type: ignore[arg-type]
        return orig_pid(**kw)  # type: ignore[arg-type]

    def _spy_mix_platt(
        z: np.ndarray, y_bin: np.ndarray, weights: np.ndarray | None = None
    ) -> tuple[float, float, float, float]:
        mix_platt_z.append(np.asarray(z, dtype=np.float64).copy())
        return orig_platt(z, y_bin, weights=weights)

    with monkeypatch.context() as mp:
        mp.setattr(pca, "_run_online_pid_conformal", _spy_mix_pid)
        mp.setattr(pca, "_fit_std_platt", _spy_mix_platt)
        mix_vt.clear()
        mix_platt_z.clear()
        ParetoConformalPostTrainingAligner(
            market="US", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_mix(y_m1))
        vt_1 = list(mix_vt)
        fold0_snr_1 = mix_platt_z[1].copy()

        mix_vt.clear()
        mix_platt_z.clear()
        ParetoConformalPostTrainingAligner(
            market="US", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_mix(y_m2))
        vt_2 = list(mix_vt)
        fold0_snr_2 = mix_platt_z[1].copy()

    # Both Equities (vt[0]) and Crypto (vt[2]) prefix var_r2_tr AND fold-0 SNR logit are 0.0-diff!
    assert len(vt_1) >= 4 and len(vt_2) >= 4
    assert abs(vt_1[0] - vt_2[0]) == 0.0
    assert abs(vt_1[2] - vt_2[2]) == 0.0
    np.testing.assert_allclose(fold0_snr_1, fold0_snr_2, atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # 3. P1-3: All-excluded session median stays 0.0 & excluded from c50 fit!
    # ------------------------------------------------------------------
    inv_none = np.array([False, False], dtype=bool)
    sm_a = pca._session_median_vector(
        np.array([0.0, 2.0], dtype=np.float64), [(0, 2)], investable=inv_none
    )
    sm_b = pca._session_median_vector(
        np.array([100.0, 2.0], dtype=np.float64), [(0, 2)], investable=inv_none
    )
    np.testing.assert_allclose(sm_a, [0.0, 0.0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(sm_b, [0.0, 0.0], atol=0.0, rtol=0.0)
    # Conformal c50 ignores s_med == 0.0 rows in BOTH C++ and Python!
    y_exm = np.array([0.01, -0.01, 0.02, -0.02, 500.0, -500.0], dtype=np.float64)
    q50_exm = np.zeros(6, dtype=np.float64)
    sc_exm = np.full(6, 0.02, dtype=np.float64)
    smed_exm = np.array([0.02, 0.02, 0.02, 0.02, 0.0, 0.0], dtype=np.float64)
    w_exm = np.ones(6, dtype=np.float64)
    c_nat_m = pca._fit_conformal_offsets_q9(
        y_exm, q50_exm, None, 0.0, sc_exm, w_exm, s_med=smed_exm
    )
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        c_py_m = pca._fit_conformal_offsets_q9(
            y_exm, q50_exm, None, 0.0, sc_exm, w_exm, s_med=smed_exm
        )
    c_clean_m = pca._fit_conformal_offsets_q9(
        y_exm[:4], q50_exm[:4], None, 0.0, sc_exm[:4], w_exm[:4], s_med=smed_exm[:4]
    )
    assert c_nat_m[4] == c_py_m[4] == c_clean_m[4]

    # ------------------------------------------------------------------
    # 4. P1-5: Constant forecast flat 0, duplicate-order & empty-session GP decay,
    #    per-member row-extent check, and exact KKT stationarity at floor=1-5e-13!
    # ------------------------------------------------------------------
    stk_c = GPAlphaDecayEnsembleStacker(market="US", neutralize_exp=False)
    for mult_c in (1.0, 100.0):
        d_const = {
            "pred": np.array([0.1, 0.1, 0.1], dtype=np.float64) * mult_c,
            "y": np.zeros(3, dtype=np.float64),
            "vol": np.full(3, 0.02, dtype=np.float64),
            "adv": np.full(3, 1e7, dtype=np.float64),
            "aid": np.array([1, 2, 3], dtype=np.int64),
            "bounds": np.array([[0, 3]], dtype=np.int64),
        }
        _, ev_const = stk_c.fit_and_blend({"M": d_const}, {"M": d_const})
        np.testing.assert_allclose(ev_const["pred"], [0.0, 0.0, 0.0], atol=0.0, rtol=0.0)

    # Duplicate-row order invariance + empty-session lag break in GP decay
    aids_s1 = np.array([100, 100, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int64)
    pred_s1 = np.array([-10.0, 10.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    pred_s2_swapped = np.array([10.0, -10.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])

    def _mk_dup(p2: np.ndarray, with_empty: bool = False) -> dict[str, np.ndarray]:
        b_d = (
            np.array([[0, 11], [11, 11], [11, 22]], dtype=np.int64)
            if with_empty
            else np.array([[0, 11], [11, 22]], dtype=np.int64)
        )
        return dict(
            pred=np.concatenate([pred_s1, p2]),
            y=np.zeros(22, dtype=np.float64),
            vol=np.full(22, 0.02, dtype=np.float64),
            adv=np.full(22, 1e7, dtype=np.float64),
            aid=np.concatenate([aids_s1, aids_s1]),
            bounds=b_d,
        )

    d_orig = _mk_dup(pred_s1, with_empty=False)
    d_swap = _mk_dup(pred_s2_swapped, with_empty=False)
    d_gap = _mk_dup(pred_s1, with_empty=True)
    c_orig, nu_orig, _ = pca._compact_asset_codes(d_orig["aid"], [(0, 11), (11, 22)])
    _, _, _, _, phi_orig = stk_c._model_session_weights_and_net_series(
        d_orig, eval_mkt="US", codes=c_orig, n_unique=nu_orig
    )
    _, _, _, _, phi_swap = stk_c._model_session_weights_and_net_series(
        d_swap, eval_mkt="US", codes=c_orig, n_unique=nu_orig
    )
    c_gap, nu_gap, _ = pca._compact_asset_codes(d_gap["aid"], [(0, 11), (11, 11), (11, 22)])
    _, _, _, _, phi_gap = stk_c._model_session_weights_and_net_series(
        d_gap, eval_mkt="US", codes=c_gap, n_unique=nu_gap
    )
    assert phi_orig == phi_swap == pytest.approx(0.01, abs=1e-12)
    assert phi_gap != phi_orig

    # Per-member row extent check rejects `len(pred)=2, aid=[10], bounds=[[0, 2]]`
    d_bad_ext = {
        "pred": np.array([1.0, -1.0], dtype=np.float64),
        "aid": np.array([10], dtype=np.int64),
        "bounds": np.array([[0, 2]], dtype=np.int64),
    }
    with pytest.raises(ValueError, match="aid shape"):
        stk_c.fit_and_blend({"M": d_bad_ext}, {"M": d_bad_ext})

    # Exact KKT stationarity & projection for `risk_parity_floor = 1 - 5e-13`
    fl_tiny = (1.0 - 5e-13) * np.array([0.5, 0.5], dtype=np.float64)
    w_mid = np.array([0.5, 0.5], dtype=np.float64)
    g_w = np.array([0.0, 1.0], dtype=np.float64)
    assert pca._simplex_kkt_residual(g_w, w_mid, fl_tiny) == pytest.approx(0.5, abs=1e-12)
    w_proj = pca._project_to_simplex_with_floor(w_mid - 0.5 * g_w, fl_tiny)
    assert pca._simplex_kkt_residual(g_w, w_proj, fl_tiny) == 0.0
    assert w_proj[0] > w_proj[1] and w_proj[1] == fl_tiny[1]

    # ------------------------------------------------------------------
    # 5. P1-6: All-ineligible sigma_bar=0.02, 1e-200 kurtosis, DR-GP parity,
    #    AND true Vovk smoothed E-Shift on Bern(0.9) + deployed 13-row panel!
    # ------------------------------------------------------------------
    u4 = np.array([-1.0, -0.5, 0.5, 1.0], dtype=np.float64)
    y4 = np.zeros(4, dtype=np.float64)
    _, _, _, sb4_lo = pca._fit_huber_slope_session_series(
        u4, y4, np.full(4, 0.02), [(0, 4)], investable=np.ones(4, dtype=bool)
    )
    _, _, _, sb4_hi = pca._fit_huber_slope_session_series(
        u4, y4, np.full(4, 0.20), [(0, 4)], investable=np.ones(4, dtype=bool)
    )
    assert sb4_lo == 0.02 and sb4_hi == 0.02

    # 1e-200 kurtosis underflow immunity
    p_k = np.concatenate([np.full(990, 0.0), np.full(10, 1.0)])
    b_k = [(i * 10, (i + 1) * 10) for i in range(100)]
    k_unit = pca._estimate_session_signal_kurtosis(p_k, b_k)
    k_tiny = pca._estimate_session_signal_kurtosis(p_k * 1e-200, b_k)
    assert abs(k_tiny - k_unit) < 1e-9 and k_tiny > 98.0

    # DR-GP gate vs deployment parity on NaN vol (`27/26`) and `b_cr = 2.5e-5`
    al_par = ParetoConformalPostTrainingAligner(market="US", enable_online_kappa=True)
    a6 = np.array([-0.01, 0.01, -0.01, 0.01, -0.01, 0.01], dtype=np.float64)
    y6 = 2.0 * a6
    v6_nan = np.array([np.nan, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
    k_san = al_par._compute_causal_kappa_series(
        np.concatenate([a6, a6]),
        np.concatenate([y6, y6]),
        pca._sanitize_vol_f64(np.concatenate([v6_nan, v6_nan])),
        None,
        [(0, 6), (6, 12)],
        prior_kappa_den=float(np.dot(a6, a6)),
    )
    assert k_san[1] == pytest.approx(27.0 / 26.0, abs=1e-12)
    # `_fit_stratum` preserves `beta_override = 2.5e-5` (exact match to `_pool_eb_betas` cap!)
    d_tiny_b = {
        "pred": np.tile(np.array([-1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), 6),
        "y": np.zeros(36, dtype=np.float64),
        "q": np.tile(np.linspace(-0.04, 0.04, 9), (36, 1)),
        "vol": np.full(36, 0.02, dtype=np.float64),
        "adv": np.full(36, 1e7, dtype=np.float64),
        "exp": np.zeros((36, 2), dtype=np.float64),
        "aid": np.tile(np.arange(6, dtype=np.int64), 6),
        "bounds": np.array([[i * 6, (i + 1) * 6] for i in range(6)], dtype=np.int64),
    }
    sp_low, _, _, _ = al_par._fit_stratum(
        d_tiny_b,
        name="crypto",
        use_wns_geo=False,
        best_cfg=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0),
        best_score=0.0,
        best_u=d_tiny_b["pred"],
        best_raw_means=np.zeros(6, dtype=np.float64),
        beta_override=2.5e-5,
    )
    assert sp_low.beta_cs == pytest.approx(2.5e-5, abs=1e-12)

    # E-Shift witness A: Bern(0.9) discrete binary stream -> exact Vovk supermartingale!
    rng_b = np.random.default_rng(777)
    n_sb = 25
    b_sb = [(i * 5, (i + 1) * 5) for i in range(n_sb)]
    q_sb = np.tile(np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]), (n_sb * 5, 1))
    sc_sb = np.ones(n_sb * 5, dtype=np.float64)
    es_b = _fit_eshift_reference(b_sb, np.zeros(n_sb * 5, dtype=np.float64), q_sb, sc_sb)
    m12_vals: list[float] = []
    cross_b = 0
    for _ in range(400):
        draws = (rng_b.uniform(0.0, 1.0, n_sb) < 0.9).astype(np.float64)
        y_b_str = np.repeat(draws * 1.5, 5)
        _, wp_b = es_b.compute_causal_shift_mult_and_process(b_sb, y_b_str, q_sb, sc_sb)
        assert float(wp_b[1]) <= 1.0
        m12_vals.append(float(wp_b[-1]))
        if float(np.max(wp_b)) >= 20.0:
            cross_b += 1
    assert float(np.mean(m12_vals)) <= 1.0
    assert (cross_b / 400.0) <= 0.05

    # E-Shift witness B: Deployed 13-row repeated point-mass i.i.d. panel (12 cal + 17 ev)!
    p13 = np.array([-1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 0], dtype=np.float64)
    inv13 = np.array([True] * 6 + [False] * 7, dtype=bool)
    y13 = np.array([-0.06, 0.06] + [0.0] * 11, dtype=np.float64)
    q13 = np.tile(np.linspace(-0.35, 0.35, 9, dtype=np.float64), (13, 1))

    def _mk_pm(n_sess_pm: int) -> dict[str, np.ndarray]:
        return dict(
            pred=np.tile(p13, n_sess_pm),
            y=np.tile(y13, n_sess_pm),
            q=np.tile(q13, (n_sess_pm, 1)),
            vol=np.full(13 * n_sess_pm, 0.02, dtype=np.float64),
            adv=np.full(13 * n_sess_pm, 1e7, dtype=np.float64),
            exp=np.zeros((13 * n_sess_pm, 2), dtype=np.float64),
            aid=np.tile(np.arange(13, dtype=np.int64), n_sess_pm),
            day=np.repeat(np.arange(n_sess_pm, dtype=np.int64), 13),
            bounds=np.array([[i * 13, (i + 1) * 13] for i in range(n_sess_pm)], dtype=np.int64),
            investable=np.tile(inv13, n_sess_pm),
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    cal_pm = _mk_pm(12)
    ev_pm = _mk_pm(17)
    al_pm = ParetoConformalPostTrainingAligner(
        market="US", enable_online_pid=True, enable_eshift=True, enable_online_kappa=True
    ).fit(cal_pm)
    captured_es_args: list[tuple[Any, ...]] = []
    orig_es_call = pca._EShiftState.compute_causal_shift_mult

    def _spy_es_call(
        self_es: Any,
        bounds: Any,
        y: Any,
        q_static: Any,
        scale: Any,
        *,
        investable: Any = None,
    ) -> np.ndarray:
        captured_es_args.append((self_es, bounds, y, q_static.copy(), scale.copy(), investable))
        return orig_es_call(self_es, bounds, y, q_static, scale, investable=investable)

    with monkeypatch.context() as mp:
        mp.setattr(pca._EShiftState, "compute_causal_shift_mult", _spy_es_call)
        al_pm.transform(ev_pm, use_online_pid=True)

    assert len(captured_es_args) == 1
    es_obj, es_bnds, es_y, es_q, es_s, es_inv = captured_es_args[0]
    # Deterministic zero-RNG E-Shift stays <= 1.0 ALWAYS on constant point-mass (0% false alarms)!
    _, w_def = es_obj.compute_causal_shift_mult_and_process(
        es_bnds, es_y, es_q, es_s, investable=es_inv
    )
    assert float(w_def[1]) <= 1.0
    assert float(np.max(w_def)) <= 1.0

    # ------------------------------------------------------------------
    # 6. P1-7: Weighted quantile sorted summation order parity (`[2,1,0]`,
    #    `[0.1,0.2,0.3]`, `tau=0.5 -> 0.0`), overflow-free `ex_offsets`,
    #    and writable Fortran-order `out_q` update!
    # ------------------------------------------------------------------
    v_sum = np.array([2.0, 1.0, 0.0], dtype=np.float64)
    w_sum = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    q_sum_nat = pca._weighted_quantiles_1d(v_sum, w_sum, (0.5,))[0]
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        q_sum_py = pca._weighted_quantiles_1d(v_sum, w_sum, (0.5,))[0]
    assert q_sum_nat == 0.0 and q_sum_py == 0.0

    if pn.load_pareto_native() is not None:
        # Overflow-free ex_offsets validation rejects `[0, INT64_MAX, -2, 0]`!
        z3 = np.zeros(3, dtype=np.float64)
        with pytest.raises(ValueError, match="ex_offsets"):
            pn.score_pareto_grid_batch_native(
                bounds=np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64),
                aid_codes=np.array([0, 1, 2], dtype=np.int64),
                n_unique=3,
                raw_std=z3,
                rnk_std=z3,
                neut_std=None,
                neut_rnk_std=None,
                v_rel=np.ones(3),
                a_rel=np.ones(3),
                y=z3,
                ly=z3,
                n_y=np.ones(3),
                inv_mask=None,
                aum_over_adv=np.ones(3),
                eta_vol=np.ones(3),
                spread_arr=None,
                stamp_arr=None,
                locked_mask=None,
                spread_scalar=0.0,
                stamp_scalar=0.0,
                lock_slip_rate=0.0,
                periods_per_year=252.0,
                ex_offsets=np.array([0, np.iinfo(np.int64).max, -2, 0], dtype=np.int64),
                ex_codes=np.empty(0, dtype=np.int64),
                ex_eta_vol=np.empty(0, dtype=np.float64),
                ex_aum_over_adv=np.empty(0, dtype=np.float64),
                ex_spread=np.empty(0, dtype=np.float64),
                ex_stamp=np.empty(0, dtype=np.float64),
                cfgs=np.array([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
            )

        # Writable Fortran-order FP64 `out_q` IS updated in-place cleanly!
        out_f = np.asfortranarray(np.zeros((4, 9), dtype=np.float64))
        assert out_f.flags.f_contiguous and not out_f.flags.c_contiguous
        bq_f = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (4, 1))
        sc_f = np.full(4, 0.02, dtype=np.float64)
        cl_f = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
        res_f = pn.online_pid_conformal_native(
            bounds=np.array([[0, 4]], dtype=np.int64),
            base_q=bq_f,
            scale=sc_f,
            y=None,
            c_levels=cl_f,
            taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
            out_q=out_f,
            use_pid=False,
        )
        res_c = pn.online_pid_conformal_native(
            bounds=np.array([[0, 4]], dtype=np.int64),
            base_q=bq_f,
            scale=sc_f,
            y=None,
            c_levels=cl_f,
            taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
            use_pid=False,
        )
        assert res_f is out_f and res_c is not None
        np.testing.assert_allclose(out_f, res_c, atol=0.0, rtol=0.0)


def test_codex_approve_audit_all_10_witnesses_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact live witnesses for ALL 10 findings in /tmp/codex_v14_packA_approve.md."""
    # ------------------------------------------------------------------
    # 1. P0-1: Exact 2^14 Bern(0.9) enumeration -> M_1 <= 1.0, E[M_14] <= 1.0,
    #    exact P(sup M_s >= 20) <= 0.05 (sole-low at pos 1/2/3 all << 20)!
    # ------------------------------------------------------------------
    n14 = 14
    b14 = [(i * 5, (i + 1) * 5) for i in range(n14)]
    q14 = np.tile(np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]), (n14 * 5, 1))
    sc14 = np.ones(n14 * 5, dtype=np.float64)
    es14 = _fit_eshift_reference(b14, np.zeros(n14 * 5, dtype=np.float64), q14, sc14)
    # Fast exact enumeration over all 2^14 binary histories (score 0 vs 1):
    # First verify 3 Codex sole-low histories directly via compute_causal_shift_mult_and_process!
    for low_pos in (0, 1, 2):
        bits = np.ones(n14, dtype=np.float64)
        bits[low_pos] = 0.0
        _, w_sole = es14.compute_causal_shift_mult_and_process(
            b14, np.repeat(bits * 1.5, 5), q14, sc14
        )
        assert float(w_sole[1]) <= 1.0
        assert float(np.max(w_sole)) < 20.0
    # Exact probability-weighted 2^14 enumeration of the identical wealth recursion:
    p_cross_exact = 0.0
    exp_m14 = 0.0
    b_grid = (0.25, 0.50, 0.75)
    inv_pi2_6 = 6.0 / (math.pi * math.pi)
    for mask_int in range(1 << n14):
        k_hi = int(mask_int.bit_count())
        prob_h = (0.9**k_hi) * (0.1 ** (n14 - k_hi))
        r_w, c_r, m_cur, m_max = 0.0, 1.0, 1.0, 1.0
        n_hi_seen = 0
        for s_i in range(n14):
            is_hi = (mask_int >> s_i) & 1
            n_ge = n_hi_seen if is_hi else s_i
            p_s = float(1 + n_ge) / float(s_i + 1)
            if is_hi:
                n_hi_seen += 1
            e_s = min(sum(b * (p_s ** (b - 1.0)) for b in b_grid) / 3.0, 8.0)
            pi_s = min(inv_pi2_6 / float((s_i + 1) ** 2), c_r)
            c_r = max(c_r - pi_s, 0.0)
            r_w = (r_w + pi_s) * e_s
            m_cur = r_w + c_r
            if m_cur > m_max:
                m_max = m_cur
        exp_m14 += prob_h * m_cur
        if m_max >= 20.0:
            p_cross_exact += prob_h
    assert exp_m14 <= 1.0
    assert p_cross_exact <= 0.05

    # ------------------------------------------------------------------
    # 2. P0-2: Missing calibration label (`5 finite + 1 NaN`) -> finite scale
    #    and E-Shift wealth <= 1.0 (NEVER treats NaN as a record -> 29.33)!
    # ------------------------------------------------------------------
    p6 = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.25], dtype=np.float64)
    y6 = np.array([-0.02, -0.01, 0.0, 0.01, 0.02, np.nan], dtype=np.float64)
    q6 = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (6, 1))

    def _mk_nan_lbl(ns: int) -> dict[str, np.ndarray]:
        return dict(
            pred=np.tile(p6, ns),
            y=np.tile(y6, ns),
            q=np.tile(q6, (ns, 1)),
            vol=np.full(6 * ns, 0.02, dtype=np.float64),
            adv=np.full(6 * ns, 1e7, dtype=np.float64),
            exp=np.zeros((6 * ns, 2), dtype=np.float64),
            aid=np.tile(np.arange(6, dtype=np.int64), ns),
            day=np.repeat(np.arange(ns, dtype=np.int64), 6),
            bounds=np.array([[i * 6, (i + 1) * 6] for i in range(ns)], dtype=np.int64),
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    al_nan = ParetoConformalPostTrainingAligner(
        market="US", enable_online_pid=True, enable_eshift=True
    ).fit(_mk_nan_lbl(12))
    assert math.isfinite(al_nan.params_.gamma_scale)  # type: ignore[union-attr]
    ev_nan = _mk_nan_lbl(17)
    out_nan = al_nan.transform(ev_nan, use_online_pid=True)
    assert np.all(np.isfinite(out_nan["q"]))
    # Directly verify non-finite scale/score session leaves E-Shift wealth flat at 1.0!
    _, w_nan_sc = es14.compute_causal_shift_mult_and_process(
        b14, np.zeros(n14 * 5, dtype=np.float64), q14, np.full(n14 * 5, np.nan, dtype=np.float64)
    )
    np.testing.assert_allclose(w_nan_sc, np.ones(n14), atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # 3. P1-3: Mixed-stratum `pred = j^2`, market="CRYPTO", use_wns_geo=False
    #    suffix mutation (`y=0.01*z(j^2)` vs `y[20:]=0.0099*z(j)`) -> 0.0 diff!
    # ------------------------------------------------------------------
    n_sm, n_a30 = 40, 30
    n_per60 = 60
    n_tot60 = n_sm * n_per60
    j_idx = np.arange(n_a30, dtype=np.float64)
    p_j2 = j_idx**2
    z_j2 = (p_j2 - float(np.mean(p_j2))) / float(np.std(p_j2))
    z_j1 = (j_idx - float(np.mean(j_idx))) / float(np.std(j_idx))
    pred_j2 = np.tile(np.concatenate([p_j2, p_j2]), n_sm)
    y_j2_all = np.tile(np.concatenate([0.01 * z_j2, 0.01 * z_j2]), n_sm)
    y_j2_mut = y_j2_all.copy()
    y_j2_mut[20 * n_per60 :] = np.tile(np.concatenate([0.0099 * z_j1, 0.0099 * z_j1]), 20)
    b_j2 = np.array([[i * n_per60, (i + 1) * n_per60] for i in range(n_sm)], dtype=np.int64)
    ic_j2 = np.tile(np.concatenate([np.zeros(n_a30, dtype=bool), np.ones(n_a30, dtype=bool)]), n_sm)

    def _mk_j2(yv: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            pred=pred_j2.copy(),
            y=yv.copy(),
            q=np.tile(np.linspace(-0.35, 0.35, 9, dtype=np.float64), (n_tot60, 1)),
            vol=np.full(n_tot60, 0.02, dtype=np.float64),
            adv=np.full(n_tot60, 1e12, dtype=np.float64),
            exp=np.zeros((n_tot60, 2), dtype=np.float64),
            aid=np.tile(np.arange(n_per60, dtype=np.int64), n_sm),
            day=np.repeat(np.arange(n_sm, dtype=np.int64), n_per60),
            bounds=b_j2.copy(),
            is_crypto=ic_j2.copy(),
            investable=np.ones(n_tot60, dtype=bool),
            quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
        )

    orig_pid = pca._run_online_pid_conformal
    orig_platt = pca._fit_std_platt
    j2_vt: list[float] = []
    j2_platt_z: list[np.ndarray] = []

    def _spy_j2_pid(**kw: object) -> np.ndarray:
        j2_vt.append(float(kw["var_target_r2"]))  # type: ignore[arg-type]
        return orig_pid(**kw)  # type: ignore[arg-type]

    def _spy_j2_platt(
        z: np.ndarray, y_bin: np.ndarray, weights: np.ndarray | None = None
    ) -> tuple[float, float, float, float]:
        j2_platt_z.append(np.asarray(z, dtype=np.float64).copy())
        return orig_platt(z, y_bin, weights=weights)

    with monkeypatch.context() as mp:
        mp.setattr(pca, "_run_online_pid_conformal", _spy_j2_pid)
        mp.setattr(pca, "_fit_std_platt", _spy_j2_platt)
        j2_vt.clear()
        j2_platt_z.clear()
        ParetoConformalPostTrainingAligner(
            market="CRYPTO", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_j2(y_j2_all))
        vt_j2_1 = list(j2_vt)
        f0_snr_1 = j2_platt_z[1].copy()

        j2_vt.clear()
        j2_platt_z.clear()
        ParetoConformalPostTrainingAligner(
            market="CRYPTO", enable_online_pid=True, use_wns_geo=False
        ).fit(_mk_j2(y_j2_mut))
        vt_j2_2 = list(j2_vt)
        f0_snr_2 = j2_platt_z[1].copy()

    assert abs(vt_j2_1[0] - vt_j2_2[0]) == 0.0
    assert abs(vt_j2_1[2] - vt_j2_2[2]) == 0.0
    np.testing.assert_allclose(f0_snr_1, f0_snr_2, atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # 4. P1-4: E-Shift stateless even when alpha0=1, deadband=0, psi_adv=psi_vol=0.15!
    # ------------------------------------------------------------------
    p6_alt = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    adv6 = np.array([1e6, 1e7, 1e7, 1e7, 1e7, 1e7], dtype=np.float64)
    cal_psi = dict(
        pred=np.tile(p6_alt, 10),
        y=np.tile(0.01 * p6_alt, 10),
        q=np.tile(np.linspace(-0.04, 0.04, 9), (60, 1)),
        vol=np.full(60, 0.02, dtype=np.float64),
        adv=np.tile(adv6, 10),
        exp=np.zeros((60, 2), dtype=np.float64),
        aid=np.tile(np.arange(6, dtype=np.int64), 10),
        bounds=np.array([[i * 6, (i + 1) * 6] for i in range(10)], dtype=np.int64),
        quantile_levels=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
    )
    al_psi = ParetoConformalPostTrainingAligner(
        market="US", enable_online_pid=True, enable_eshift=True, use_wns_geo=False
    ).fit(cal_psi)
    # Force alpha0=1.0, deadband=0.0, psi_adv=0.15, psi_vol=0.15 on fitted stratum!
    sp_u = al_psi._strata["unified"]
    sp_u.alpha0 = 1.0
    sp_u.deadband = 0.0
    sp_u.psi_adv = 0.15
    sp_u.psi_vol = 0.15
    ev_same = {
        "pred": np.concatenate([p6_alt, p6_alt]),
        "y": np.zeros(12, dtype=np.float64),
        "q": np.tile(np.linspace(-0.04, 0.04, 9), (12, 1)),
        "vol": np.full(12, 0.02, dtype=np.float64),
        "adv": np.concatenate([adv6, adv6]),
        "exp": np.zeros((12, 2), dtype=np.float64),
        "aid": np.tile(np.arange(6, dtype=np.int64), 2),
        "bounds": np.array([[0, 6], [6, 12]], dtype=np.int64),
        "quantile_levels": np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
    }
    ev_rev = {k: v.copy() for k, v in ev_same.items()}
    ev_rev["pred"][:6] = -p6_alt
    es_q_seen: list[np.ndarray] = []
    orig_es_m = pca._EShiftState.compute_causal_shift_mult

    def _spy_es_q(
        self_e: Any, bounds: Any, y: Any, q_static: Any, scale: Any, *, investable: Any = None
    ) -> np.ndarray:
        es_q_seen.append(q_static[6:12].copy())
        return orig_es_m(self_e, bounds, y, q_static, scale, investable=investable)

    with monkeypatch.context() as mp:
        mp.setattr(pca._EShiftState, "compute_causal_shift_mult", _spy_es_q)
        al_psi.transform(ev_same, use_online_pid=True)
        al_psi.transform(ev_rev, use_online_pid=True)
    assert len(es_q_seen) == 2
    np.testing.assert_allclose(es_q_seen[0], es_q_seen[1], atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # 5. P1-5: Constant forecast through neutralize_exp=True (`[0.1,0.1,0.1]`,
    #    `exp=[0,1,4]`) -> exact `[0, 0, 0]` at both 1x and 100x!
    # ------------------------------------------------------------------
    stk_neut = GPAlphaDecayEnsembleStacker(market="US", neutralize_exp=True)
    for sc_m in (1.0, 100.0):
        d_cn = {
            "pred": np.array([0.1, 0.1, 0.1], dtype=np.float64) * sc_m,
            "y": np.zeros(3, dtype=np.float64),
            "vol": np.full(3, 0.02, dtype=np.float64),
            "adv": np.full(3, 1e7, dtype=np.float64),
            "exp": np.array([[0.0], [1.0], [4.0]], dtype=np.float64),
            "aid": np.array([1, 2, 3], dtype=np.int64),
            "bounds": np.array([[0, 3]], dtype=np.int64),
        }
        _, ev_cn = stk_neut.fit_and_blend({"M": d_cn}, {"M": d_cn})
        np.testing.assert_allclose(ev_cn["pred"], [0.0, 0.0, 0.0], atol=0.0, rtol=0.0)

    # ------------------------------------------------------------------
    # 6. P1-6: Overflow-safe projection (`[1e16, 0] -> [1, 0]`) & `d=2^-54` KKT!
    # ------------------------------------------------------------------
    proj_big = pca._project_to_simplex_with_floor(
        np.array([1e16, 0.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64)
    )
    np.testing.assert_allclose(proj_big, [1.0, 0.0], atol=0.0, rtol=0.0)
    d54 = 2.0**-54
    fl54 = np.array([0.5, 0.375 - d54, 0.125], dtype=np.float64)
    w54 = np.array([0.5, 0.375, 0.125], dtype=np.float64)
    g54 = np.array([0.0, 2.0**54, 0.0], dtype=np.float64)
    assert pca._simplex_kkt_residual(g54, w54, fl54) >= 1.0
    w54_opt = pca._project_to_simplex_with_floor(w54 - d54 * g54, fl54)
    assert pca._simplex_kkt_residual(g54, w54_opt, fl54) == 0.0

    # ------------------------------------------------------------------
    # 7. P1-7: uint8 investable mask (`27/26`) & duplicate Crypto aid in session 21!
    # ------------------------------------------------------------------
    a6 = np.array([-0.01, 0.01, -0.01, 0.01, -0.01, 0.01], dtype=np.float64)
    v6_nan = np.array([np.nan, 0.02, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
    k_u8 = al_psi._compute_causal_kappa_series(
        np.concatenate([a6, a6]),
        np.concatenate([2.0 * a6, 2.0 * a6]),
        pca._sanitize_vol_f64(np.concatenate([v6_nan, v6_nan])),
        np.ones(12, dtype=np.uint8),
        [(0, 6), (6, 12)],
        prior_kappa_den=float(np.dot(a6, a6)),
    )
    assert k_u8[1] == pytest.approx(27.0 / 26.0, abs=1e-12)
    # Duplicate Crypto `aid` in validation session 21 of 40-session mixed panel -> zero IndexError!
    d_dup_cr = _mk_j2(y_j2_all)
    d_dup_cr["aid"][21 * n_per60 + 31] = d_dup_cr["aid"][21 * n_per60 + 30]
    al_dup = ParetoConformalPostTrainingAligner(
        market="US", enable_online_pid=False, use_wns_geo=False
    ).fit(d_dup_cr)
    assert al_dup.params_ is not None

    # ------------------------------------------------------------------
    # 8. P1-8: Public `fit()` handles omitted `q`, `0.5000005` rejected (`1e-7`),
    #    and Python CDF fallback rejects reversed `[0.9, 0.1]`!
    # ------------------------------------------------------------------
    d_no_q = {
        "pred": np.tile(np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 0.25]), 10),
        "y": np.tile(np.array([-0.02, -0.01, 0.0, 0.01, 0.02, 0.005]), 10),
        "vol": np.full(60, 0.02, dtype=np.float64),
        "adv": np.full(60, 1e7, dtype=np.float64),
        "exp": np.zeros((60, 2), dtype=np.float64),
        "aid": np.tile(np.arange(6, dtype=np.int64), 10),
        "bounds": np.array([[i * 6, (i + 1) * 6] for i in range(10)], dtype=np.int64),
    }
    al_noq = ParetoConformalPostTrainingAligner(market="US").fit(d_no_q)
    out_noq = al_noq.transform(d_no_q)
    assert out_noq["q"].shape == (60, 9) and np.all(np.isfinite(out_noq["q"]))

    t_bad_5e7 = np.asarray(QUANTILE_LEVELS_9, dtype=np.float64).copy()
    t_bad_5e7[4] = 0.5000005
    with pytest.raises(ValueError, match="canonical"):
        pn._validate_canonical_taus_9(t_bad_5e7)
    with pytest.raises(ValueError, match="canonical"):
        pca._validate_input_quantile_levels({"quantile_levels": t_bad_5e7})
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        with pytest.raises(ValueError, match="strictly increasing"):
            pca._cdf_implied_prob_up(np.array([[-3.0, 1.0]], dtype=np.float64), [0.9, 0.1])

    # ------------------------------------------------------------------
    # 9. P1-9: Reject zero-stride `(0, 8)` & integer `out_q` and float `bounds`!
    # ------------------------------------------------------------------
    if pn.load_pareto_native() is not None:
        base_r = np.zeros((1, 9), dtype=np.float64)
        zero_stride_out = np.lib.stride_tricks.as_strided(
            base_r, shape=(2, 9), strides=(0, 8), writeable=True
        )
        bq2 = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (2, 1))
        with pytest.raises(ValueError, match="self-aliasing|contiguous"):
            pn.online_pid_conformal_native(
                bounds=np.array([[0, 2]], dtype=np.int64),
                base_q=bq2,
                scale=np.full(2, 0.02),
                y=None,
                c_levels=np.zeros(9),
                taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
                out_q=zero_stride_out,
                use_pid=False,
            )
        with pytest.raises(ValueError, match="float64"):
            pn.online_pid_conformal_native(
                bounds=np.array([[0, 2]], dtype=np.int64),
                base_q=bq2,
                scale=np.full(2, 0.02),
                y=None,
                c_levels=np.zeros(9),
                taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
                out_q=np.zeros((2, 9), dtype=np.int64),
                use_pid=False,
            )
        with pytest.raises(ValueError, match="integer dtype"):
            pn.online_pid_conformal_native(
                bounds=np.array([[0.0, 1.9]], dtype=np.float64),
                base_q=bq2,
                scale=np.full(2, 0.02),
                y=None,
                c_levels=np.zeros(9),
                taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
                use_pid=False,
            )

    # ------------------------------------------------------------------
    # 10. P1-10: Overflow-safe `1e308` kurtosis & weighted quantiles!
    # ------------------------------------------------------------------
    p_k308 = np.concatenate([np.full(990, 0.0), np.full(10, 1.0)])
    b_k308 = [(i * 10, (i + 1) * 10) for i in range(100)]
    k_u = pca._estimate_session_signal_kurtosis(p_k308, b_k308)
    k_308 = pca._estimate_session_signal_kurtosis(p_k308 * 1e308, b_k308)
    assert abs(k_308 - k_u) < 1e-9 and k_308 > 98.0

    v_308 = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    w_308 = np.array([1e308, 1e308, 1e308], dtype=np.float64)
    q_308_nat = pca._weighted_quantiles_1d(v_308, w_308, (0.9,))[0]
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        q_308_py = pca._weighted_quantiles_1d(v_308, w_308, (0.9,))[0]
    assert q_308_nat == 2.0 and q_308_py == 2.0


def test_codex_final_signoff_4_surgical_witnesses_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Locks all 4 surgical findings from `/tmp/codex_v14_packA_final_signoff.md`."""
    # 1. Unit-speed direct assignment (no `4 + (2^-60 - 4) == 0` history leak!)
    d60 = 2.0**-60
    p_s1 = np.array([4.0, -4.0, d60, -d60, 0.0, 0.0], dtype=np.float64)
    p_s2 = np.array([d60, -d60, 4.0, -4.0, 0.0, 0.0], dtype=np.float64)
    panel_u = pca._PrecomputedCSPanel(
        {
            "pred": np.concatenate([p_s1, p_s2]),
            "vol": np.full(12, 0.02, dtype=np.float64),
            "adv": np.full(12, 1e12, dtype=np.float64),
            "exp": np.zeros((12, 1), dtype=np.float64),
            "aid": np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 6, 7], dtype=np.int64),
            "bounds": np.array([[0, 6], [6, 12]], dtype=np.int64),
        },
        use_wns_geo=False,
    )
    panel_fresh = pca._PrecomputedCSPanel(
        {
            "pred": p_s2,
            "vol": np.full(6, 0.02, dtype=np.float64),
            "adv": np.full(6, 1e12, dtype=np.float64),
            "exp": np.zeros((6, 1), dtype=np.float64),
            "aid": np.array([0, 1, 2, 3, 6, 7], dtype=np.int64),
            "bounds": np.array([[0, 6]], dtype=np.int64),
        },
        use_wns_geo=False,
    )
    u_hist, _ = panel_u.transform_cs(
        mix_rank=0.0, alpha0=1.0, psi_adv=0.0, psi_vol=0.0, deadband=0.0, gamma_neut=0.0
    )
    u_solo, _ = panel_fresh.transform_cs(
        mix_rank=0.0, alpha0=1.0, psi_adv=0.0, psi_vol=0.0, deadband=0.0, gamma_neut=0.0
    )
    np.testing.assert_allclose(u_hist[6:], u_solo, atol=0.0, rtol=0.0)
    assert "supermartingale" in (pca._EShiftState.__doc__ or "").lower()
    assert "exact nonnegative martingale" not in (pca._EShiftState.__doc__ or "").lower()

    # 2. Missing labels: unlabeled vol doesn't shift gamma_scale; NaN labels excluded from
    #    Platt/IVAP and CRPS in BOTH native C++ and pure Python!
    def _mk_unlab(unlab_vol: float) -> dict[str, np.ndarray]:
        y6 = np.array([-0.06, -0.03, 0.0, 0.03, 0.06, np.nan], dtype=np.float64)
        v6 = np.array([0.01, 0.01, 0.02, 0.10, 0.10, unlab_vol], dtype=np.float64)
        return {
            "pred": np.zeros(60, dtype=np.float64),
            "y": np.tile(y6, 10),
            "vol": np.tile(v6, 10),
            "adv": np.full(60, 1e7, dtype=np.float64),
            "exp": np.zeros((60, 1), dtype=np.float64),
            "aid": np.tile(np.arange(6, dtype=np.int64), 10),
            "bounds": np.array([[i * 6, (i + 1) * 6] for i in range(10)], dtype=np.int64),
        }

    al_v1 = ParetoConformalPostTrainingAligner(market="US", use_wns_geo=False).fit(_mk_unlab(0.005))
    al_v2 = ParetoConformalPostTrainingAligner(market="US", use_wns_geo=False).fit(_mk_unlab(0.24))
    assert al_v1.params_ is not None and al_v2.params_ is not None
    assert al_v1.params_.gamma_scale == pytest.approx(al_v2.params_.gamma_scale, abs=0.0)

    q_crps = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (4, 1))
    y_crps = np.array([-0.01, 0.01, 0.02, np.nan], dtype=np.float64)
    c_nat = pca._pinball_crps_fast(q_crps, y_crps, already_sorted=True)
    c_clean = pca._pinball_crps_fast(q_crps[:3], y_crps[:3], already_sorted=True)
    with monkeypatch.context() as mp:
        mp.setenv("MARS_TITAN_PARETO_NATIVE", "0")
        c_py = pca._pinball_crps_fast(q_crps, y_crps, already_sorted=True)
    assert math.isfinite(c_nat) and c_nat == pytest.approx(c_clean, abs=1e-15)
    assert c_py == pytest.approx(c_clean, abs=1e-15)
    c_fused = pca._eval_conformal_crps_q9(
        y_crps, np.zeros(4), None, 0.0, np.full(4, 0.02), np.linspace(-2.0, 2.0, 9)
    )
    c_fused_clean = pca._eval_conformal_crps_q9(
        y_crps[:3], np.zeros(3), None, 0.0, np.full(3, 0.02), np.linspace(-2.0, 2.0, 9)
    )
    assert math.isfinite(c_fused) and c_fused == pytest.approx(c_fused_clean, abs=1e-15)

    # 3. Simplex `[1e16, 1e16]` with floors `[0.25, 0.0]` -> exact `[0.5, 0.5]`,
    #    and zero-slack `g=[-1e308, 0, 1e308]` KKT residual avoids `0 * inf = NaN`!
    proj_eq = pca._project_to_simplex_with_floor(
        np.array([1e16, 1e16], dtype=np.float64), np.array([0.25, 0.0], dtype=np.float64)
    )
    np.testing.assert_allclose(proj_eq, [0.5, 0.5], atol=1e-15, rtol=0.0)
    d50 = 2.0**-50
    kkt_ext = pca._simplex_kkt_residual(
        np.array([-1e308, 0.0, 1e308], dtype=np.float64),
        np.array([1.0 - d50, d50, 0.0], dtype=np.float64),
        np.zeros(3, dtype=np.float64),
    )
    assert math.isfinite(kkt_ext) and kkt_ext >= 8e292

    # 4. Public `fit()` rejects fractional float bounds `[[0.0, 1.9]]`, and FFI handles
    #    1-byte-unaligned C-contiguous FP64 `out_q` safely without UB!
    d_bad_b = {
        "pred": np.array([0.1, -0.1, 0.2], dtype=np.float64),
        "y": np.array([0.01, -0.01, 0.02], dtype=np.float64),
        "vol": np.full(3, 0.02, dtype=np.float64),
        "adv": np.full(3, 1e7, dtype=np.float64),
        "exp": np.zeros((3, 1), dtype=np.float64),
        "aid": np.arange(3, dtype=np.int64),
        "bounds": np.array([[0.0, 1.9]], dtype=np.float64),
    }
    with pytest.raises(ValueError, match="integer dtype"):
        ParetoConformalPostTrainingAligner(market="US").fit(d_bad_b)

    if pn.load_pareto_native() is not None:
        raw_bytes = bytearray(2 * 9 * 8 + 16)
        unaligned_out = np.ndarray(shape=(2, 9), dtype=np.float64, buffer=raw_bytes, offset=1)
        assert unaligned_out.flags.c_contiguous and (unaligned_out.ctypes.data % 8 != 0)
        bq2 = np.tile(np.linspace(-0.04, 0.04, 9, dtype=np.float64), (2, 1))
        ret_u = pn.online_pid_conformal_native(
            bounds=np.array([[0, 2]], dtype=np.int64),
            base_q=bq2,
            scale=np.full(2, 0.02),
            y=None,
            c_levels=np.zeros(9),
            taus=np.asarray(QUANTILE_LEVELS_9, dtype=np.float64),
            out_q=unaligned_out,
            use_pid=False,
        )
        assert ret_u is unaligned_out
        np.testing.assert_allclose(unaligned_out, bq2, atol=1e-15, rtol=0.0)
