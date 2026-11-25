"""Unit and adversarial statistical tests for wave5_sota_certification_harness.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HARNESS_PATH = Path(
    "/home/gpic/.gemini/antigravity-cli/brain/"
    "3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/wave5_sota_certification_harness.py"
)


def _load_harness():
    spec = importlib.util.spec_from_file_location("wave5_sota_certification_harness", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["wave5_sota_certification_harness"] = mod
    spec.loader.exec_module(mod)
    return mod


H = _load_harness()


def _make_synthetic_trace(
    *,
    model_id: str = "m_synth",
    market: str = "US",
    n_sessions: int = 120,
    n_assets: int = 40,
    signal_strength: float = 0.08,
    seed: int = 42,
    unc_scales_noise: bool = True,
) -> object:
    rng = np.random.default_rng(seed)
    total_rows = n_sessions * n_assets
    bounds = np.column_stack(
        (
            np.arange(0, total_rows, n_assets, dtype=np.int64),
            np.arange(n_assets, total_rows + 1, n_assets, dtype=np.int64),
        )
    )
    sess_days = np.arange(15000, 15000 + n_sessions, dtype=np.int64)
    ev_pred = np.zeros(total_rows, dtype=np.float64)
    ev_y = np.zeros(total_rows, dtype=np.float64)
    ev_q = np.zeros((total_rows, 9), dtype=np.float64)
    ev_vol = np.full(total_rows, 0.015, dtype=np.float64)
    ev_adv = np.full(total_rows, 2e7, dtype=np.float64)
    ev_exp = rng.normal(size=(total_rows, 4))
    ev_aid = np.tile(np.arange(n_assets, dtype=np.int64), n_sessions)
    asset_unc = np.zeros(total_rows, dtype=np.float64)
    sess_unc = np.zeros(n_sessions, dtype=np.float64)

    z9 = np.array(
        [-2.326348, -1.644854, -1.281552, -0.67449, 0.0, 0.67449, 1.281552, 1.644854, 2.326348],
        dtype=np.float64,
    )
    sess_ric = np.zeros(n_sessions, dtype=np.float64)
    sess_neut = np.zeros(n_sessions, dtype=np.float64)
    sess_liq3 = np.zeros(n_sessions, dtype=np.float64)
    sess_crps = np.zeros(n_sessions, dtype=np.float64)
    sess_cov80 = np.zeros(n_sessions, dtype=np.float64)
    sess_cov90 = np.zeros(n_sessions, dtype=np.float64)

    for s in range(n_sessions):
        lo, hi = int(bounds[s, 0]), int(bounds[s, 1])
        # Higher epistemic uncertainty on the top 25% sessions/assets
        s_unc_level = 3.0 if (s % 4 == 0 and unc_scales_noise) else 0.5
        a_u = np.where(
            np.arange(n_assets) >= int(0.75 * n_assets),
            3.0 if unc_scales_noise else 1.0,
            0.5,
        )
        asset_unc[lo:hi] = a_u * s_unc_level
        sess_unc[s] = float(np.mean(asset_unc[lo:hi]))

        alpha_true = rng.normal(0.0, 0.015, size=n_assets)
        noise_sd = 0.012 * a_u * s_unc_level if unc_scales_noise else 0.015
        y_s = signal_strength * alpha_true + rng.normal(0.0, noise_sd)
        # On high-uncertainty sessions/assets, signal is weaker and noise dominates
        pred_s = alpha_true * (0.3 if s_unc_level > 1.0 else 1.0) * signal_strength
        ev_pred[lo:hi] = pred_s
        ev_y[lo:hi] = y_s
        ev_vol[lo:hi] = noise_sd
        qs = pred_s[:, None] + noise_sd[:, None] * z9[None, :]
        ev_q[lo:hi] = qs

        sess_ric[s] = H._rank_ic_1d(pred_s, y_s)
        sess_neut[s] = H._rank_ic_1d(H._neutralize_session(pred_s, ev_exp[lo:hi]), y_s)
        sess_liq3[s] = sess_ric[s]
        sess_crps[s] = float(np.mean(H._compute_discrete_crps_rows(qs, y_s)))
        sess_cov80[s] = float(np.mean((y_s >= qs[:, 2]) & (y_s <= qs[:, 6])))
        sess_cov90[s] = float(np.mean((y_s >= qs[:, 1]) & (y_s <= qs[:, 7])))

    gross, net1, net2, net3, to = H._simulate_session_portfolio(
        pred=ev_pred,
        y=ev_y,
        vol=ev_vol,
        adv_usd=ev_adv,
        aids=ev_aid,
        bounds=bounds,
        market=market,
    )
    var_p = float(np.var(ev_pred))
    mz = float(np.cov(ev_pred, ev_y, ddof=0)[0, 1] / var_p) if var_p > 1e-12 else 0.0

    return H.SessionModelTrace(
        model_id=model_id,
        market=market,
        family="titans_original",
        source="synthetic",
        session_days=sess_days,
        session_rank_ic=sess_ric,
        session_neut_ic=sess_neut,
        session_liq3_ic=sess_liq3,
        session_gross_ret=gross,
        session_net_ret_1x=net1,
        session_net_ret_2x=net2,
        session_net_ret_3x=net3,
        session_turnover=to,
        session_crps=sess_crps,
        session_cov80=sess_cov80,
        session_cov90=sess_cov90,
        mz_slope=mz,
        nan_count=0,
        session_uncertainty=sess_unc,
        ev_pred=ev_pred,
        ev_y=ev_y,
        ev_q=ev_q,
        ev_vol=ev_vol,
        ev_adv=ev_adv,
        ev_exp=ev_exp,
        ev_aid=ev_aid,
        ev_bounds=bounds,
        asset_uncertainty=asset_unc,
    )


def test_sealed_holdout_and_fm8_market_separation_guards() -> None:
    # Pre-2024 passes
    H.validate_seal_and_market(np.array([15000, 16069, 19722]), "US")
    H.validate_seal_and_market(np.array([15000, 16069]), "CN")

    # 2024-01-01 (epoch day 19723) or later MUST fail hard
    with pytest.raises(H.SealedHoldoutViolationError):
        H.validate_seal_and_market(np.array([16069, 19723]), "US")
    with pytest.raises(H.SealedHoldoutViolationError):
        H.validate_seal_and_market(np.array([20000]), "CN")

    # Mixed / invalid markets MUST fail (FM-8)
    with pytest.raises(H.MarketSeparationViolationError):
        H.validate_seal_and_market(np.array([15000]), "US+CN")

    tr_us = _make_synthetic_trace(model_id="us_m", market="US", n_sessions=40, n_assets=20)
    tr_cn = _make_synthetic_trace(model_id="cn_m", market="CN", n_sessions=40, n_assets=20)
    with pytest.raises(H.MarketSeparationViolationError):
        H.build_cross_family_ensemble_trace([tr_us, tr_cn], model_id="illegal_pool")


def test_purged_embargoed_mask_zero_overlap_guarantee() -> None:
    n_samples = 100
    test_mask = np.zeros(n_samples, dtype=bool)
    # Two disjoint test blocks: [20, 35) and [60, 75)
    test_mask[20:35] = True
    test_mask[60:75] = True
    horizon = 5
    embargo = 7

    train_mask = H.build_purged_embargoed_mask(
        n_samples, test_mask, label_horizon=horizon, embargo_sessions=embargo
    )
    train_idx = np.where(train_mask)[0]
    test_idx = np.where(test_mask)[0]

    # Exact disjointness
    assert len(np.intersect1d(train_idx, test_idx)) == 0
    # Purge check: no training sample i with i + horizon >= t_start before either test block
    assert not np.any(train_mask[15:20])
    assert not np.any(train_mask[55:60])
    assert train_mask[14] and train_mask[54]
    # Embargo check: no training sample in [t_end, t_end + embargo)
    assert not np.any(train_mask[35:42])
    assert not np.any(train_mask[75:82])
    assert train_mask[42] and train_mask[82]


def test_cpcv_pbo_separates_true_alpha_from_pure_noise() -> None:
    rng = np.random.default_rng(123)
    t_len, n_strats = 240, 12

    # Pure i.i.d. noise -> PBO should be near ~0.50 (high overfitting risk)
    noise_mat = rng.normal(0.0, 0.01, size=(t_len, n_strats))
    res_noise = H.compute_purged_cpcv_pbo(
        noise_mat, n_groups=8, n_test_groups=4, label_horizon=2, embargo_sessions=2
    )
    assert res_noise["n_splits"] == 70
    assert res_noise["pbo"] >= 0.30
    assert res_noise["mean_purged_and_embargoed_obs"] > 0

    # One genuinely strong alpha strategy + 11 noise strategies -> PBO should be ~0.0
    skill_mat = noise_mat.copy()
    skill_mat[:, 3] = rng.normal(0.004, 0.008, size=t_len)
    res_skill = H.compute_purged_cpcv_pbo(
        skill_mat, n_groups=8, n_test_groups=4, label_horizon=2, embargo_sessions=2
    )
    assert res_skill["pbo"] < 0.05
    assert res_skill["prob_oos_loss"] < 0.05
    assert res_skill["oos_sharpe_ann_mean"] > 3.0

    # Embargo < horizon must raise ValueError
    with pytest.raises(ValueError, match="embargo"):
        H.compute_purged_cpcv_pbo(noise_mat, label_horizon=5, embargo_sessions=2)


def test_cumulative_ledger_dsr_monotonic_in_trials_and_skill() -> None:
    rng = np.random.default_rng(7)
    r_strong = rng.normal(0.0035, 0.006, size=251)
    r_weak = rng.normal(0.0002, 0.010, size=251)
    trial_srs = rng.normal(2.5, 2.5, size=600)

    # Strong skill survives 600 trials
    d_strong_10 = H.compute_cumulative_ledger_dsr(
        r_strong, n_trials=10, trial_sharpes_annual=trial_srs[:10]
    )
    d_strong_600 = H.compute_cumulative_ledger_dsr(
        r_strong, n_trials=600, trial_sharpes_annual=trial_srs
    )
    assert d_strong_10["dsr_null"] >= d_strong_600["dsr_null"]
    assert d_strong_600["dsr_null"] > 0.99
    assert d_strong_600["n_trials"] == 600.0
    assert d_strong_600["sr_annual"] > 5.0

    # Weak noise strategy fails DSR under 600 trials
    d_weak = H.compute_cumulative_ledger_dsr(r_weak, n_trials=600, trial_sharpes_annual=trial_srs)
    assert d_weak["dsr_empirical"] < 0.10
    assert d_weak["haircut_sr_emp_annual"] < 0.0


def test_stationary_block_bootstrap_preserves_autocorrelation_and_covers_truth() -> None:
    rng = np.random.default_rng(99)
    n = 300
    # AR(1) with phi = 0.65 and true mean = 0.05
    eps = rng.normal(0.0, 0.02, size=n)
    x = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        x[t] = 0.05 * (1.0 - 0.65) + 0.65 * x[t - 1] + eps[t]

    blk = H.estimate_politis_white_block_len(x)
    assert blk >= 3.0

    ci_block = H.stationary_block_bootstrap_ci(
        x, stat="mean", n_boot=1500, mean_block_len=blk, seed=42
    )
    ci_iid = H.stationary_block_bootstrap_ci(
        x, stat="mean", n_boot=1500, mean_block_len=1.0, seed=42
    )
    # Under positive autocorrelation, block bootstrap SE MUST exceed naive i.i.d. SE
    assert ci_block["boot_se"] > ci_iid["boot_se"] * 1.25
    assert ci_block["ci_lo"] <= ci_block["point"] <= ci_block["ci_hi"]

    # Sharpe, MaxDD, Calmar, CVaR95 all produce finite ordered CIs
    for st in ("sharpe", "max_dd", "calmar", "cvar95"):
        res = H.stationary_block_bootstrap_ci(x, stat=st, n_boot=500, seed=42)
        assert res["ci_lo"] <= res["ci_hi"]
        assert np.isfinite(res["point"])


def test_diebold_mariano_and_hansen_spa_detect_genuine_superiority() -> None:
    rng = np.random.default_rng(2026)
    t_len = 250
    base = rng.normal(0.02, 0.04, size=t_len)
    # 4 candidates: 3 noise + 1 genuinely superior candidate (+0.025 per session)
    cands = np.column_stack(
        [
            base + rng.normal(0.0, 0.015, size=t_len),
            base + rng.normal(-0.005, 0.015, size=t_len),
            base + rng.normal(0.025, 0.015, size=t_len),
            base + rng.normal(0.001, 0.015, size=t_len),
        ]
    )

    dm_good = H.diebold_mariano_hac_test(cands[:, 2], base, higher_is_better=True)
    dm_noise = H.diebold_mariano_hac_test(cands[:, 0], base, higher_is_better=True)
    assert dm_good["dm_hln_stat"] > 5.0
    assert dm_good["p_value_one_sided"] < 1e-4
    assert dm_noise["p_value_two_sided"] > 0.05

    spa = H.hansen_spa_and_reality_check(
        base,
        cands,
        higher_is_better=True,
        n_boot=1000,
        seed=42,
        candidate_names=["c0", "c1", "c2_winner", "c3"],
    )
    assert spa["best_candidate"] == "c2_winner"
    # Hansen ordering invariant: p_lower <= p_consistent <= p_upper
    assert spa["p_spa_lower"] <= spa["p_spa_consistent"] + 1e-12
    assert spa["p_spa_consistent"] <= spa["p_spa_upper_white_rc"] + 1e-12
    assert spa["p_spa_consistent"] < 0.01
    assert spa["romano_wolf_stepm_pvals"]["c2_winner"] < 0.01
    assert spa["romano_wolf_stepm_pvals"]["c1"] > 0.50

    # Pure null benchmark: none better -> SPA should NOT falsely reject
    null_cands = base[:, None] + rng.normal(0.0, 0.015, size=(t_len, 4))
    spa_null = H.hansen_spa_and_reality_check(base, null_cands, n_boot=600, seed=7)
    assert spa_null["p_spa_consistent"] > 0.05


def test_selective_abstention_improves_reliability_when_uncertainty_calibrated() -> None:
    tr = _make_synthetic_trace(
        model_id="calibrated_unc", n_sessions=120, n_assets=40, signal_strength=0.12, seed=11
    )
    ab_sess = H.selective_abstention_audit(tr, mode="session")
    ab_asset = H.selective_abstention_audit(tr, mode="asset")

    assert len(ab_sess["curve"]) == 4
    assert [r["target_coverage"] for r in ab_sess["curve"]] == [1.0, 0.9, 0.8, 0.7]
    # Abstaining on the noisy 25% sessions MUST improve active IC, CVaR_95, and MaxDD
    assert ab_sess["ic_lift_tight_vs_full"] > 0.0
    assert ab_sess["cvar95_improvement_bps_tight_vs_full"] > 0.0
    assert ab_sess["abstention_improves_reliability"] is True

    # Asset-level selective abstention must also show positive uncertainty-error Spearman & IC lift
    assert ab_asset["uncertainty_error_spearman"] > 0.20
    assert ab_asset["ic_lift_tight_vs_full"] > 0.0
    assert ab_asset["abstention_improves_reliability"] is True


def test_multi_metric_scorecard_prevents_single_metric_illusion() -> None:
    # Passing all 14 gates -> CERTIFIED_PRODUCTION
    ok = H.evaluate_reliability_scorecard(
        model_id="champ_certified",
        market="US",
        oos_rank_ic=0.065,
        oos_neut_ic=0.052,
        oos_liq3_ic=0.050,
        oos_net_sharpe_1x=9.5,
        oos_net_sharpe_2x=7.5,
        oos_max_dd=0.02,
        oos_crps=0.007,
        oos_cov80=0.802,
        oos_cov90=0.901,
        oos_mz_slope=1.02,
        pbo=0.05,
        dsr=0.98,
        dm_p_value=0.001,
        nan_count=0,
    )
    assert ok["verdict"] == "CERTIFIED_PRODUCTION"
    assert ok["n_passed"] == 14
    assert ok["failed_gates"] == []

    # High IC + High Sharpe BUT FM-7 miscalibrated MZ slope & Cov80 -> flagged cleanly!
    fm7 = H.evaluate_reliability_scorecard(
        model_id="raw_stage1",
        market="US",
        oos_rank_ic=0.070,
        oos_neut_ic=0.055,
        oos_liq3_ic=0.050,
        oos_net_sharpe_1x=11.0,
        oos_net_sharpe_2x=9.0,
        oos_max_dd=0.01,
        oos_crps=0.007,
        oos_cov80=0.45,
        oos_cov90=0.60,
        oos_mz_slope=0.01,
        pbo=0.02,
        dsr=0.99,
        dm_p_value=0.001,
        nan_count=0,
    )
    assert fm7["verdict"] == "SIGNAL_PASS_NEEDS_STAGE2_CALIBRATION"
    assert set(fm7["failed_gates"]) == {"oos_cov80", "oos_cov90", "oos_mz_slope"}

    # High IC illusion with PBO=0.60 & DSR=0.40 & NaNs -> REJECTED / PROVISIONAL
    overfit = H.evaluate_reliability_scorecard(
        model_id="overfit_mirage",
        market="US",
        oos_rank_ic=0.060,
        oos_neut_ic=0.010,
        oos_liq3_ic=0.005,
        oos_net_sharpe_1x=1.2,
        oos_net_sharpe_2x=-0.5,
        oos_max_dd=0.28,
        oos_crps=0.025,
        oos_cov80=0.80,
        oos_cov90=0.90,
        oos_mz_slope=1.0,
        pbo=0.60,
        dsr=0.40,
        dm_p_value=0.45,
        nan_count=3,
    )
    assert overfit["verdict"] == "REJECTED"
    assert "pbo" in overfit["failed_gates"]
    assert "dsr" in overfit["failed_gates"]
    assert "nan_count" in overfit["failed_gates"]


def test_certify_market_cohort_end_to_end() -> None:
    base = _make_synthetic_trace(model_id="base", signal_strength=0.04, seed=1)
    c1 = _make_synthetic_trace(model_id="c1", signal_strength=0.10, seed=2)
    c2 = _make_synthetic_trace(model_id="c2", signal_strength=0.14, seed=3)
    # Align session_days / ev_y across cohort on same market for valid paired comparison
    c1.ev_y = base.ev_y
    c2.ev_y = base.ev_y
    coh = H.certify_market_cohort(
        {"base": base, "c1": c1, "c2": c2},
        market="US",
        baseline_id="base",
        cumulative_n_trials_market=50,
        cumulative_trial_sharpes_market=np.linspace(0.0, 4.0, 50),
        cumulative_n_trials_global=80,
        cumulative_trial_sharpes_global=np.linspace(0.0, 4.0, 80),
        n_boot=300,
        seed=42,
        cpcv_groups=6,
    )
    assert coh["market"] == "US"
    assert coh["n_models"] == 3
    assert "purged_cscv_pbo_net1x" in coh
    assert "hansen_spa_rank_ic" in coh
    assert set(coh["models"].keys()) == {"base", "c1", "c2"}
    for mid, mrep in coh["models"].items():
        assert mrep["quintile_monotonicity"]["available"] is True
        assert np.isfinite(mrep["quintile_monotonicity"]["spearman_monotonicity"])
        for k_ic in ("min_fold_ic", "pct_positive_folds", "worst_year_ic", "same_sign_as_mean"):
            assert k_ic in mrep["ic_sign_consistency"]
        assert set(mrep["vol_tertile_regimes"]["slices"].keys()) == {
            "low_vol",
            "mid_vol",
            "high_vol",
        }
        ab_s = mrep["selective_abstention_session"]
        assert ab_s["calibration_mode"] in {"cal_split", "causal_expanding"}
        assert all("tau_cov" in row for row in ab_s["curve"])
        dm_gate = mrep["scorecard"]["gates"]["dm_p_value"]
        assert dm_gate["adjusted_method"] == "holm_bonferroni"
        assert dm_gate["p_holm"] is not None
        assert dm_gate["q_fdr"] is not None
        if mid != "base":
            assert dm_gate["value"] == pytest.approx(mrep["dm_vs_baseline_ic"]["p_holm"])


def test_selective_abstention_zero_lookahead_causal_and_cal_split(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    tr = _make_synthetic_trace(
        model_id="causal_abst", n_sessions=100, n_assets=30, signal_strength=0.10, seed=19
    )
    unc_orig = rng.lognormal(mean=0.0, sigma=0.6, size=100)
    tr.session_uncertainty = unc_orig.copy()
    tr.cal_uncertainty = None

    res_orig = H.selective_abstention_audit(
        tr, coverages=(1.0, 0.9, 0.8, 0.7), mode="session", return_masks=True
    )
    assert res_orig["calibration_mode"] == "causal_expanding"
    for row in res_orig["curve"]:
        assert row["calibration_mode"] == "causal_expanding"
        assert np.isfinite(row["tau_cov"])

    # Empty cal_unc MUST fall back strictly causally to causal_expanding with identical masks
    res_empty_cal = H.selective_abstention_audit(
        tr,
        coverages=(1.0, 0.9, 0.8, 0.7),
        mode="session",
        cal_unc=np.array([], dtype=np.float64),
        return_masks=True,
    )
    assert res_empty_cal["calibration_mode"] == "causal_expanding"
    for r0, r1 in zip(res_orig["curve"], res_empty_cal["curve"], strict=True):
        assert r0["keep_mask"] == r1["keep_mask"]

    # Zero-lookahead proof: wildly perturbing future unc[t+1:] changes keep_mask[:t+1] by 0!
    for cut in (10, 35, 60, 85):
        for future_fill in (1e6, -1e6, None):
            unc_pert = unc_orig.copy()
            if future_fill is None:
                unc_pert[cut + 1 :] = rng.uniform(50.0, 500.0, size=100 - (cut + 1))
            else:
                unc_pert[cut + 1 :] = future_fill

            res_pert = H.selective_abstention_audit(
                tr,
                coverages=(1.0, 0.9, 0.8, 0.7),
                mode="session",
                session_uncertainty=unc_pert,
                return_masks=True,
            )
            for row_o, row_p in zip(res_orig["curve"], res_pert["curve"], strict=True):
                m_o = np.asarray(row_o["keep_mask"], dtype=bool)
                m_p = np.asarray(row_p["keep_mask"], dtype=bool)
                assert int(np.sum(m_o[: cut + 1] != m_p[: cut + 1])) == 0
                if row_o["target_coverage"] < 1.0 and future_fill == 1e6:
                    # Immediate future +1e6 spike must get abstained (non-vacuous check)
                    assert not m_p[cut + 1]

    # Strict cal_split calibration: tau_cov == np.quantile(cal_unc, cov), zero lookahead!
    cal_unc = rng.lognormal(mean=0.0, sigma=0.6, size=80)
    res_cal = H.selective_abstention_audit(
        tr,
        coverages=(1.0, 0.9, 0.8, 0.7),
        mode="session",
        cal_unc=cal_unc,
        return_masks=True,
    )
    assert res_cal["calibration_mode"] == "cal_split"
    for row in res_cal["curve"]:
        cov = row["target_coverage"]
        expected_tau = float(np.quantile(cal_unc, cov))
        assert row["calibration_mode"] == "cal_split"
        assert row["tau_cov"] == pytest.approx(expected_tau)
        m = np.asarray(row["keep_mask"], dtype=bool)
        if cov < 1.0:
            assert np.array_equal(m, unc_orig <= expected_tau)
        else:
            assert np.all(m)

    # Perturbing unc[t+1:] under cal_split also changes keep_mask[:t+1] by 0!
    unc_pert_cal = unc_orig.copy()
    unc_pert_cal[41:] = 1e6
    res_cal_pert = H.selective_abstention_audit(
        tr,
        coverages=(1.0, 0.9, 0.8, 0.7),
        mode="session",
        session_uncertainty=unc_pert_cal,
        cal_unc=cal_unc,
        return_masks=True,
    )
    for row_o, row_p in zip(res_cal["curve"], res_cal_pert["curve"], strict=True):
        m_o = np.asarray(row_o["keep_mask"], dtype=bool)
        m_p = np.asarray(row_p["keep_mask"], dtype=bool)
        assert int(np.sum(m_o[:41] != m_p[:41])) == 0
        if row_o["target_coverage"] < 1.0:
            assert not np.any(m_p[41:])

    # Verify .npz loader automatically populates SessionModelTrace.cal_uncertainty -> cal_split
    n_cal_s, n_ev_s, n_a = 15, 25, 20
    cal_rows, ev_rows = n_cal_s * n_a, n_ev_s * n_a
    cal_bounds = np.column_stack(
        (np.arange(0, cal_rows, n_a, dtype=np.int64), np.arange(n_a, cal_rows + 1, n_a))
    )
    ev_bounds = np.column_stack(
        (np.arange(0, ev_rows, n_a, dtype=np.int64), np.arange(n_a, ev_rows + 1, n_a))
    )
    z9 = np.linspace(-2.0, 2.0, 9, dtype=np.float64)
    cal_pred = rng.normal(0.0, 0.01, size=cal_rows)
    ev_pred = rng.normal(0.0, 0.01, size=ev_rows)
    cal_vol = rng.uniform(0.01, 0.04, size=cal_rows)
    ev_vol = rng.uniform(0.01, 0.04, size=ev_rows)
    npz_path = tmp_path / "mini_cal_unc.npz"
    np.savez(
        npz_path,
        cal_pred=cal_pred,
        cal_y=cal_pred + rng.normal(0.0, 0.02, size=cal_rows),
        cal_q=cal_pred[:, None] + cal_vol[:, None] * z9[None, :],
        cal_vol=cal_vol,
        cal_day=np.repeat(np.arange(15000, 15000 + n_cal_s, dtype=np.int64), n_a),
        cal_bounds=cal_bounds,
        ev_pred=ev_pred,
        ev_y=ev_pred + rng.normal(0.0, 0.02, size=ev_rows),
        ev_q=ev_pred[:, None] + ev_vol[:, None] * z9[None, :],
        ev_vol=ev_vol,
        ev_day=np.repeat(np.arange(15020, 15020 + n_ev_s, dtype=np.int64), n_a),
        ev_bounds=ev_bounds,
    )
    tr_npz = H.extract_session_trace_from_npz(npz_path, model_id="npz_m", market="US")
    assert tr_npz.cal_uncertainty is not None
    assert len(tr_npz.cal_uncertainty) == n_cal_s
    ab_npz = H.selective_abstention_audit(tr_npz, mode="session")
    assert ab_npz["calibration_mode"] == "cal_split"


def test_scorecard_dm_gate_rejects_raw_p_when_p_holm_fails_and_records_q_fdr() -> None:
    # 1. Direct scorecard check: raw dm_p_value=0.02 < 0.05 MUST FAIL when p_holm=0.12 >= 0.05
    sc_fail = H.evaluate_reliability_scorecard(
        model_id="marginal_mht",
        market="US",
        oos_rank_ic=0.065,
        oos_neut_ic=0.052,
        oos_liq3_ic=0.050,
        oos_net_sharpe_1x=9.5,
        oos_net_sharpe_2x=7.5,
        oos_max_dd=0.02,
        oos_crps=0.007,
        oos_cov80=0.802,
        oos_cov90=0.901,
        oos_mz_slope=1.02,
        pbo=0.05,
        dsr=0.98,
        dm_p_value=0.02,
        dm_p_holm=0.12,
        dm_q_fdr=0.06,
        nan_count=0,
    )
    assert sc_fail["gates"]["dm_p_value"]["passed"] is False
    assert "dm_p_value" in sc_fail["failed_gates"]
    assert sc_fail["verdict"] == "PROVISIONAL_GAPS_OPEN"
    assert sc_fail["gates"]["dm_p_value"]["value"] == pytest.approx(0.12)
    assert sc_fail["gates"]["dm_p_value"]["raw_p_value"] == pytest.approx(0.02)
    assert sc_fail["gates"]["dm_p_value"]["p_holm"] == pytest.approx(0.12)
    assert sc_fail["gates"]["dm_p_value"]["q_fdr"] == pytest.approx(0.06)
    assert sc_fail["dm_multiple_testing"]["gated_on"] == "p_holm"

    # Passing p_holm < 0.05 -> CERTIFIED_PRODUCTION
    sc_pass = H.evaluate_reliability_scorecard(
        model_id="strong_mht",
        market="US",
        oos_rank_ic=0.065,
        oos_neut_ic=0.052,
        oos_liq3_ic=0.050,
        oos_net_sharpe_1x=9.5,
        oos_net_sharpe_2x=7.5,
        oos_max_dd=0.02,
        oos_crps=0.007,
        oos_cov80=0.802,
        oos_cov90=0.901,
        oos_mz_slope=1.02,
        pbo=0.05,
        dsr=0.98,
        dm_p_value=0.004,
        dm_p_holm=0.032,
        dm_q_fdr=0.016,
        nan_count=0,
    )
    assert sc_pass["gates"]["dm_p_value"]["passed"] is True
    assert sc_pass["verdict"] == "CERTIFIED_PRODUCTION"
    assert sc_pass["n_passed"] == 14

    # 2. End-to-end certify_market_cohort: marginal candidate has raw p < 0.05 but p_holm >= 0.05
    rng = np.random.default_rng(77)
    base = _make_synthetic_trace(model_id="base", n_sessions=120, n_assets=30, seed=10)
    traces: dict[str, object] = {"base": base}
    # 10 candidates; cand_0 has a marginal positive IC edge (raw p < 0.05, p_holm >= 0.05)
    for idx in range(10):
        tr_c = _make_synthetic_trace(
            model_id=f"cand_{idx}", n_sessions=120, n_assets=30, seed=100 + idx
        )
        tr_c.ev_y = base.ev_y
        if idx == 0:
            # Construct exact diff with raw t ~ 2.0 (raw p ~ 0.024 < 0.05, Holm x10 ~ 0.24 >= 0.05)
            eps = rng.normal(0.0, 0.05, size=120)
            eps -= float(np.mean(eps))
            tr_c.session_rank_ic = base.session_rank_ic + 0.0095 + eps
        else:
            tr_c.session_rank_ic = base.session_rank_ic + rng.normal(-0.01, 0.05, size=120)
        traces[f"cand_{idx}"] = tr_c

    coh = H.certify_market_cohort(
        traces,
        market="US",
        baseline_id="base",
        cumulative_n_trials_market=20,
        cumulative_trial_sharpes_market=np.linspace(0.0, 2.0, 20),
        cumulative_n_trials_global=20,
        cumulative_trial_sharpes_global=np.linspace(0.0, 2.0, 20),
        n_boot=100,
        seed=42,
        cpcv_groups=6,
    )
    dm_c0 = coh["models"]["cand_0"]["dm_vs_baseline_ic"]
    sc_c0 = coh["models"]["cand_0"]["scorecard"]
    assert dm_c0["p_value_one_sided"] < 0.05
    assert dm_c0["p_holm"] >= 0.05
    assert sc_c0["gates"]["dm_p_value"]["passed"] is False
    assert "dm_p_value" in sc_c0["failed_gates"]
    assert sc_c0["gates"]["dm_p_value"]["raw_p_value"] == pytest.approx(dm_c0["p_value_one_sided"])
    assert sc_c0["gates"]["dm_p_value"]["p_holm"] == pytest.approx(dm_c0["p_holm"])
    assert sc_c0["gates"]["dm_p_value"]["q_fdr"] == pytest.approx(dm_c0["q_fdr"])


def test_quintile_monotonicity_monotonic_inverted_nonmonotonic_and_missing_panel() -> None:
    rng = np.random.default_rng(2025)
    n_sessions, n_assets = 60, 50
    total = n_sessions * n_assets
    bounds = np.column_stack(
        (np.arange(0, total, n_assets, dtype=np.int64), np.arange(n_assets, total + 1, n_assets))
    )
    pred = rng.normal(0.0, 1.0, size=total)

    # Strictly monotonic positive signal -> Spearman monotonicity == 1.0
    y_mono = 0.015 * pred + rng.normal(0.0, 0.002, size=total)
    res_mono = H.compute_quintile_monotonicity(pred, y_mono, bounds)
    assert res_mono["available"] is True
    assert res_mono["n_sessions_valid"] == n_sessions
    assert res_mono["spearman_monotonicity"] == pytest.approx(1.0)
    assert res_mono["is_strictly_monotonic"] is True
    assert res_mono["passes_monotonicity_080"] is True
    assert res_mono["q5_minus_q1"] > 0.0
    qm = res_mono["quintile_means"]
    assert qm["Q1"] < qm["Q2"] < qm["Q3"] < qm["Q4"] < qm["Q5"]

    # Inverted signal -> Spearman monotonicity == -1.0
    res_inv = H.compute_quintile_monotonicity(pred, -y_mono, bounds)
    assert res_inv["spearman_monotonicity"] == pytest.approx(-1.0)
    assert res_inv["q5_minus_q1"] < 0.0
    assert res_inv["passes_monotonicity_080"] is False

    # Non-monotonic U-shaped relationship -> fails monotonicity gate (< 0.80)
    y_u = 0.01 * (pred**2) + rng.normal(0.0, 0.001, size=total)
    res_u = H.compute_quintile_monotonicity(pred, y_u, bounds)
    assert res_u["available"] is True
    assert res_u["spearman_monotonicity"] < 0.80
    assert res_u["passes_monotonicity_080"] is False

    # Graceful fallback when panel arrays are unavailable on trace
    tr = _make_synthetic_trace(model_id="no_panel", n_sessions=30, n_assets=20, seed=5)
    tr.ev_pred = None
    res_none = H.compute_trace_quintile_monotonicity(tr)
    assert res_none["available"] is False
    assert res_none["spearman_monotonicity"] is None


def test_worst_fold_and_yearly_ic_sign_consistency() -> None:
    # 3 full calendar years (2019, 2020, 2021), 60 sessions each -> 180 sessions
    days_2019 = np.arange(17897, 17897 + 60, dtype=np.int64)
    days_2020 = np.arange(18262, 18262 + 60, dtype=np.int64)
    days_2021 = np.arange(18628, 18628 + 60, dtype=np.int64)
    sess_days = np.concatenate([days_2019, days_2020, days_2021])

    rng = np.random.default_rng(314)
    ic_good = rng.normal(0.05, 0.015, size=180)
    res_good = H.compute_ic_sign_consistency(ic_good, sess_days, n_folds=6)
    assert res_good["mean_ic"] > 0.03
    assert res_good["min_fold_ic"] > 0.0
    assert res_good["worst_year_ic"] > 0.0
    assert res_good["pct_positive_folds"] == pytest.approx(1.0)
    assert res_good["pct_positive_years"] == pytest.approx(1.0)
    assert res_good["same_sign_as_mean"] is True
    assert set(res_good["per_year_ic"].keys()) == {"2019", "2020", "2021"}

    # Flip year 2020 negative while overall 3-year mean stays positive
    ic_mixed = ic_good.copy()
    ic_mixed[60:120] = -0.025 + rng.normal(0.0, 0.005, size=60)
    res_mixed = H.compute_ic_sign_consistency(ic_mixed, sess_days, n_folds=6)
    assert res_mixed["mean_ic"] > 0.0
    assert res_mixed["worst_year_ic"] < 0.0
    assert res_mixed["min_fold_ic"] < 0.0
    assert res_mixed["pct_positive_folds"] < 1.0
    assert res_mixed["pct_positive_years"] == pytest.approx(2.0 / 3.0)
    assert res_mixed["year_same_sign_as_mean"] is False
    assert res_mixed["fold_same_sign_as_mean"] is False
    assert res_mixed["same_sign_as_mean"] is False


def test_causal_trailing_63d_vol_tertile_regime_slicing_and_zero_lookahead() -> None:
    rng = np.random.default_rng(20260)
    n_sessions = 300
    tr = _make_synthetic_trace(
        model_id="vol_reg", n_sessions=n_sessions, n_assets=25, signal_strength=0.10, seed=55
    )

    # Inject clean multi-regime market volatility pattern into observable market returns
    # Alternating low (0.5%), mid (1.5%), high (4.0%) daily vol blocks of 50 sessions
    mkt_ret = np.empty(n_sessions, dtype=np.float64)
    vols = [0.004, 0.015, 0.045, 0.005, 0.018, 0.050]
    for blk_i, sigma in enumerate(vols):
        lo, hi = blk_i * 50, (blk_i + 1) * 50
        mkt_ret[lo:hi] = rng.normal(0.0, sigma, size=50)

    res_orig = H.compute_vol_tertile_regime_slicing(
        tr,
        window=63,
        market_returns=mkt_ret,
        return_labels=True,
    )
    assert res_orig["window"] == 63
    assert res_orig["threshold_mode"] == "causal_expanding"
    assert res_orig["vol_source"] == "market_returns"
    assert res_orig["n_sessions_classified"] + res_orig["n_sessions_warmup"] == n_sessions

    slices = res_orig["slices"]
    for name in ("low_vol", "mid_vol", "high_vol"):
        assert slices[name]["n_sessions"] > 0
        assert slices[name]["rank_ic"] is not None and np.isfinite(slices[name]["rank_ic"])
        assert slices[name]["net_sr_1x"] is not None and np.isfinite(slices[name]["net_sr_1x"])
        assert slices[name]["mean_realized_vol"] is not None

    # Mean realized vol must be strictly ordered across low < mid < high tertiles
    assert (
        slices["low_vol"]["mean_realized_vol"]
        < slices["mid_vol"]["mean_realized_vol"]
        < slices["high_vol"]["mean_realized_vol"]
    )

    # Zero-lookahead proof (causal_expanding): perturbing future market_returns[t+1:]
    # MUST change regime_labels[:t+1] and realized_vol_series[:t+1] by EXACTLY 0!
    labels_orig = res_orig["regime_labels"]
    vol_orig = np.asarray(res_orig["realized_vol_series"], dtype=np.float64)
    for cut in (75, 150, 225):
        mkt_pert = mkt_ret.copy()
        mkt_pert[cut + 1 :] = rng.normal(0.0, 0.50, size=n_sessions - (cut + 1))
        res_pert = H.compute_vol_tertile_regime_slicing(
            tr,
            window=63,
            market_returns=mkt_pert,
            return_labels=True,
        )
        assert res_pert["regime_labels"][: cut + 1] == labels_orig[: cut + 1]
        vol_pert = np.asarray(res_pert["realized_vol_series"], dtype=np.float64)
        assert np.allclose(vol_pert[: cut + 1], vol_orig[: cut + 1], equal_nan=True)

    # Zero-lookahead proof for cal_split mode using explicit causal realized_vol
    cal_rv = np.linspace(0.08, 0.40, 90)
    ev_rv = rng.uniform(0.08, 0.40, size=n_sessions)
    res_cal = H.compute_vol_tertile_regime_slicing(
        tr,
        window=63,
        realized_vol=ev_rv,
        cal_realized_vol=cal_rv,
        return_labels=True,
    )
    assert res_cal["threshold_mode"] == "cal_split"
    assert res_cal["n_sessions_classified"] == n_sessions
    ev_rv_pert = ev_rv.copy()
    ev_rv_pert[121:] = 9.9
    res_cal_pert = H.compute_vol_tertile_regime_slicing(
        tr,
        window=63,
        realized_vol=ev_rv_pert,
        cal_realized_vol=cal_rv,
        return_labels=True,
    )
    assert res_cal_pert["regime_labels"][:121] == res_cal["regime_labels"][:121]
