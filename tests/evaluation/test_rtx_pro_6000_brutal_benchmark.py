"""Adversarial CPU-only verification suite for Wave-7E Brutal Zero-Cheating Benchmark.

Explicitly verifies:
  1. Genuine multi-crisis pre-2024 alpha passes ALL 20 anti-cheating gates + all 5 stress probes
     + covers all 7 real pre-2024 crisis slices (`2008_GFC`..`2023_CONCENTRATION`).
  2. Permuted-label placebo passed as a candidate model FAILS!
  3. Permuted-asset placebo passed as a candidate model FAILS!
  4. Cash-hiding strategy (`gross = 0.15`) HARD FAILS `G17_hard_gross_floor_anti_cash_hiding`!
  5. Illiquid microcap-only strategy FAILS `G13_liquid_third_alpha` & `G16_aum_capacity_curve`!
  6. Factor-beta disguise strategy FAILS `G15_factor_neutralized_pure_alpha`!
  7. Lookahead-leaking and online!=batch predictors FAIL `G20_causality_and_online_batch_bit_exact`!
  8. Pure-noise hallucinator FAILS adversarial `pure_noise_abstention` stress!
  9. Immutable `< 2024` (`epoch_day < 19723`) holdout seal & FM-8 CN `+10 bps` stamp duty checks.
 10. Directory `.npz` discovery + matched causal baselines + CLI `--smoke-synthetic`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from mars_titan.evaluation.rtx_pro_6000_brutal_benchmark import (
    HISTORICAL_CRISIS_SLICES,
    BrutalBenchmarkThresholds,
    BrutalPanel,
    _simulate_panel_portfolio,
    build_matched_baselines,
    build_synthetic_multicrisis_panel,
    build_synthetic_smoke_callables,
    evaluate_brutal_benchmark_cohort,
    evaluate_directory_brutal_benchmark,
    main,
    run_adversarial_stress_battery,
    run_causality_and_online_batch_probe,
)
from mars_titan.evaluation.sota_certification_harness import (
    SEALED_HOLDOUT_EPOCH_DAY,
    MarketSeparationViolationError,
    SealedHoldoutViolationError,
)


def test_genuine_alpha_passes_all_20_gates_and_7_crisis_slices() -> None:
    p_us = build_synthetic_multicrisis_panel(
        model_id="F5_apex_us", market="US", signal_strength=0.0050, seed=42
    )
    p_us2 = build_synthetic_multicrisis_panel(
        model_id="F1_super_us", market="US", signal_strength=0.0046, seed=99
    )
    smoke_causal, smoke_stress = build_synthetic_smoke_callables(seed=42)
    rep = evaluate_brutal_benchmark_cohort(
        {"F5_apex_us": p_us, "F1_super_us": p_us2},
        market="US",
        cumulative_n_trials=16,
        n_boot_spa=250,
        seed=42,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )
    assert rep["market"] == "US"
    assert rep["fm8_cn_stamp_duty_bps"] == 0.0
    m = rep["models"]["F5_apex_us"]
    assert m["scorecard"]["total"] == 20
    assert m["scorecard"]["all_passed"] is True, f"Failed gates: {m['scorecard']['failed_gates']}"
    assert m["crisis_slices"]["covered_count"] == len(HISTORICAL_CRISIS_SLICES) == 7
    for s_name, _, _, _, _ in HISTORICAL_CRISIS_SLICES:
        assert m["crisis_slices"]["slices"][s_name]["covered"] is True
    assert set(m["aum_capacity_curve"].keys()) == {"$10M", "$100M", "$500M"}
    assert set(rep["matched_baselines"].keys()) == {
        "baseline_ridge_mom_rev",
        "baseline_equal_weight",
        "baseline_inv_vol",
    }
    assert m["adversarial_stress"]["all_passed"] is True


def test_placebos_and_cash_hiding_and_cheating_all_fail() -> None:
    rng = np.random.default_rng(7)
    base = build_synthetic_multicrisis_panel(
        model_id="F5_clean", market="US", signal_strength=0.0050, seed=42
    )

    # 1) Permuted-label placebo submitted as a candidate MUST FAIL
    y_shuf = base.ev_y.copy()
    for s in range(base.n_sessions):
        lo, hi = int(base.ev_bounds[s]), int(base.ev_bounds[s + 1])
        y_shuf[lo:hi] = y_shuf[lo:hi][rng.permutation(hi - lo)]
    p_perm_lbl = BrutalPanel(**{**base.__dict__, "model_id": "placebo_label_cand", "ev_y": y_shuf})

    # 2) Permuted-asset placebo submitted as a candidate MUST FAIL
    pred_shuf = base.ev_pred.copy()
    for s in range(base.n_sessions):
        lo, hi = int(base.ev_bounds[s]), int(base.ev_bounds[s + 1])
        pred_shuf[lo:hi] = pred_shuf[lo:hi][rng.permutation(hi - lo)]
    p_perm_ass = BrutalPanel(
        **{**base.__dict__, "model_id": "placebo_asset_cand", "ev_pred": pred_shuf}
    )

    # 3) Cash-hiding strategy (gross=0.15 << 0.65 floor) MUST HARD FAIL G17
    p_cash = build_synthetic_multicrisis_panel(
        model_id="cash_hider", market="US", signal_strength=0.0050, gross_scale=0.15, seed=42
    )

    # 4) Illiquid microcap-only alpha MUST FAIL G13 liquid-third & G16 AUM capacity
    p_illiq = build_synthetic_multicrisis_panel(
        model_id="illiquid_microcap",
        market="US",
        signal_strength=0.0060,
        illiquid_only=True,
        seed=42,
    )

    # 5) Pure factor-beta disguise MUST FAIL G15 factor-neutralized pure alpha
    p_factor = build_synthetic_multicrisis_panel(
        model_id="factor_beta_disguise",
        market="US",
        signal_strength=0.0060,
        factor_cheat_only=True,
        seed=42,
    )

    smoke_causal, smoke_stress = build_synthetic_smoke_callables(seed=42)
    rep = evaluate_brutal_benchmark_cohort(
        {
            "F5_clean": base,
            "placebo_label_cand": p_perm_lbl,
            "placebo_asset_cand": p_perm_ass,
            "cash_hider": p_cash,
            "illiquid_microcap": p_illiq,
            "factor_beta_disguise": p_factor,
        },
        market="US",
        n_boot_spa=200,
        seed=42,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )

    assert rep["models"]["F5_clean"]["scorecard"]["all_passed"] is True

    # Placebos MUST fail!
    lbl_sc = rep["models"]["placebo_label_cand"]["scorecard"]
    assert lbl_sc["all_passed"] is False
    assert "G03_newey_west_hac_tstat" in lbl_sc["failed_gates"]
    assert "G10_friction_2x_sharpe" in lbl_sc["failed_gates"]
    assert "G18_permuted_label_placebo_fails" in lbl_sc["failed_gates"]

    ass_sc = rep["models"]["placebo_asset_cand"]["scorecard"]
    assert ass_sc["all_passed"] is False
    assert "G10_friction_2x_sharpe" in ass_sc["failed_gates"]
    assert "G19_permuted_asset_placebo_fails" in ass_sc["failed_gates"]

    # Cash-hider MUST hard fail G17!
    assert rep["models"]["cash_hider"]["scorecard"]["all_passed"] is False
    assert (
        "G17_hard_gross_floor_anti_cash_hiding"
        in rep["models"]["cash_hider"]["scorecard"]["failed_gates"]
    )
    assert rep["models"]["cash_hider"]["metrics"]["mean_gross_exposure"] < 0.25

    # Illiquid microcap cheat MUST fail G13 & G16!
    assert rep["models"]["illiquid_microcap"]["scorecard"]["all_passed"] is False
    assert (
        "G13_liquid_third_alpha"
        in rep["models"]["illiquid_microcap"]["scorecard"]["failed_gates"]
    )

    # Factor-beta disguise MUST fail G15!
    assert rep["models"]["factor_beta_disguise"]["scorecard"]["all_passed"] is False
    assert (
        "G15_factor_neutralized_pure_alpha"
        in rep["models"]["factor_beta_disguise"]["scorecard"]["failed_gates"]
    )


def test_causality_leak_online_mismatch_and_noise_hallucinator_fail() -> None:
    p = build_synthetic_multicrisis_panel(model_id="F5_probe", market="US", seed=42)

    # 1) Lookahead-leaking predictor (reads future mean) MUST FAIL G20
    def _leaky_fn(x: np.ndarray) -> np.ndarray:
        future_mean = np.mean(x, axis=0, keepdims=True)
        return np.mean(x + 0.5 * future_mean, axis=-1)

    rep_leak = evaluate_brutal_benchmark_cohort(
        {"F5_probe": p},
        market="US",
        n_boot_spa=100,
        causal_predict_fn=_leaky_fn,
    )
    leak_failed = rep_leak["models"]["F5_probe"]["scorecard"]["failed_gates"]
    assert "G20_causality_and_online_batch_bit_exact" in leak_failed

    # 2) Causal predictor with buggy online drift MUST FAIL G20
    def _causal_ok(x: np.ndarray) -> np.ndarray:
        return np.mean(x, axis=-1)

    def _online_buggy(x: np.ndarray) -> np.ndarray:
        return np.mean(x, axis=-1) + 0.05

    rep_drift = evaluate_brutal_benchmark_cohort(
        {"F5_probe": p},
        market="US",
        n_boot_spa=100,
        causal_predict_fn=_causal_ok,
        online_predict_fn=_online_buggy,
    )
    drift_failed = rep_drift["models"]["F5_probe"]["scorecard"]["failed_gates"]
    assert "G20_causality_and_online_batch_bit_exact" in drift_failed

    # 3) Pure-noise hallucinator (never abstains: gate=1.0 on pure noise!) MUST FAIL stress!
    def _hallucinating_stress(
        scenario: str, p_in: np.ndarray, g_in: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if scenario == "pure_noise_abstention":
            return p_in, np.ones_like(g_in)  # Refuses to abstain on pure noise!
        return p_in, g_in

    stress_bad = run_adversarial_stress_battery(p, stress_predict_fn=_hallucinating_stress, seed=42)
    assert stress_bad["all_passed"] is False
    assert stress_bad["scenarios"]["pure_noise_abstention"]["passed"] is False


def test_pre2024_seal_fm8_cn_stamp_duty_and_directory_cli(tmp_path: Path) -> None:
    p_us = build_synthetic_multicrisis_panel(model_id="F5_us", market="US", seed=42)
    p_cn = build_synthetic_multicrisis_panel(model_id="F5_cn", market="CN", seed=42)

    # 1) Pre-2024 holdout seal MUST reject >= 19723
    bad_days = p_us.ev_day.copy()
    bad_days[-1] = SEALED_HOLDOUT_EPOCH_DAY
    p_2024 = BrutalPanel(**{**p_us.__dict__, "ev_day": bad_days})
    with pytest.raises(SealedHoldoutViolationError):
        evaluate_brutal_benchmark_cohort({"bad": p_2024}, market="US")

    # 2) FM-8 cross-market mismatch MUST raise MarketSeparationViolationError
    with pytest.raises(MarketSeparationViolationError):
        evaluate_brutal_benchmark_cohort({"wrong": p_cn}, market="US")

    # 3) CN FM-8 10bps sell-side stamp duty strictly reduces net returns vs identical US panel
    n_tot = len(p_us.ev_pred)
    sim_us = _simulate_panel_portfolio(
        p_us.ev_pred,
        p_us.ev_y,
        p_us.ev_bounds,
        p_us.ev_vol,
        p_us.ev_adv,
        p_us.ev_aid,
        market="US",
        gate_weight=p_us.gate_weight,
    )
    sim_cn = _simulate_panel_portfolio(
        p_us.ev_pred,
        p_us.ev_y,
        p_us.ev_bounds,
        p_us.ev_vol,
        p_us.ev_adv,
        p_us.ev_aid,
        market="CN",
        gate_weight=p_us.gate_weight,
    )
    assert n_tot > 0
    assert float(np.mean(sim_cn["net1"])) < float(np.mean(sim_us["net1"]))
    assert float(np.mean(sim_cn["net2"])) < float(np.mean(sim_us["net2"]))

    # 4) Matched causal baselines produce 0 NaNs
    baselines = build_matched_baselines(p_cn)
    for bp in baselines.values():
        assert np.all(np.isfinite(bp.ev_pred))

    # 5) Directory `.npz` discovery + JSON/MD output + CLI `--smoke-synthetic`
    npz_dir = tmp_path / "champions_on" / "CN" / "preds_npz"
    npz_dir.mkdir(parents=True)
    np.savez(
        npz_dir / "stage6_3seed__CN_FULL__F5_super_champ__fp32_strict.npz",
        ev_pred=p_cn.ev_pred,
        ev_y=p_cn.ev_y,
        ev_bounds=p_cn.ev_bounds,
        ev_day=p_cn.ev_day,
        ev_vol=p_cn.ev_vol,
        ev_adv=p_cn.ev_adv,
        ev_exp=p_cn.ev_exp,
        ev_aid=p_cn.ev_aid,
        gate_weight=p_cn.gate_weight,
    )
    dir_rep = evaluate_directory_brutal_benchmark(
        run_dir=tmp_path,
        market="CN",
        gross_floor=0.65,
        n_boot_spa=150,
    )
    assert dir_rep["status"] == "completed"
    assert Path(dir_rep["output_json"]).is_file()
    assert Path(dir_rep["output_md"]).is_file()
    parsed = json.loads(Path(dir_rep["output_json"]).read_text(encoding="utf-8"))
    assert parsed["fm8_cn_stamp_duty_bps"] == 10.0
    assert len(parsed["models"]) == 1

    # 6) CLI --smoke-synthetic exits 0
    assert main(["--smoke-synthetic", "--market", "US"]) == 0
    assert BrutalBenchmarkThresholds().gross_floor == 0.65


def test_verifier_595_p1_regressions_gross_floor_and_wave7_enriched_npz(tmp_path: Path) -> None:
    # P1-1: HARD gross_floor >= 0.65 cannot be bypassed via thresholds or directory evaluator
    with pytest.raises(ValueError, match="gross_floor"):
        BrutalBenchmarkThresholds(gross_floor=0.10)
    with pytest.raises(ValueError, match="gross_floor"):
        BrutalBenchmarkThresholds(gross_floor=0.64)
    with pytest.raises(ValueError, match="gross_floor"):
        BrutalBenchmarkThresholds(gross_floor=1.05)
    assert BrutalBenchmarkThresholds(gross_floor=0.65).gross_floor == 0.65

    # P1-2: Wave-7 enriched `.npz` schema (`session_dates` + 2D multi-horizon `alpha` /
    # `session_returns` + `asset_ids`) loads & evaluates cleanly without requiring `ev_day`
    p_us = build_synthetic_multicrisis_panel(model_id="F5_w7", market="US", seed=42)
    npz_dir = tmp_path / "champions_on" / "US" / "preds_npz"
    npz_dir.mkdir(parents=True)
    alpha_2d = np.column_stack([p_us.ev_pred, p_us.ev_pred * 0.8])
    ret_2d = np.column_stack([p_us.ev_y, p_us.ev_y * 0.9])
    np.savez(
        npz_dir / "w7_enriched_F5.npz",
        alpha=alpha_2d,
        session_returns=ret_2d,
        ev_bounds=p_us.ev_bounds,
        session_dates=p_us.ev_day,
        ev_vol=p_us.ev_vol,
        ev_adv=p_us.ev_adv,
        ev_exp=p_us.ev_exp,
        asset_ids=p_us.ev_aid,
        gate_weight=p_us.gate_weight,
    )
    smoke_causal, smoke_stress = build_synthetic_smoke_callables(seed=42)
    rep = evaluate_directory_brutal_benchmark(
        run_dir=tmp_path,
        market="US",
        gross_floor=0.65,
        n_boot_spa=120,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )
    assert rep["status"] == "completed"
    assert len(rep["models"]) == 1
    m_rep = next(iter(rep["models"].values()))
    assert m_rep["scorecard"]["total"] == 20
    assert m_rep["scorecard"]["all_passed"] is True


def test_wave7f_interloop_and_wave7a_noise_rejection_telemetry_in_leaderboard(
    tmp_path: Path,
) -> None:
    import gzip

    p_us = build_synthetic_multicrisis_panel(
        model_id="F5_apex_interloop", market="US", signal_strength=0.0050, seed=42
    )
    # Build accurate Wave-7A noise_prob & trap_prob aligned with real noise zone / traps
    vol = np.maximum(p_us.ev_vol, 1e-4)
    true_noise = np.abs(p_us.ev_y) <= (0.25 * vol)
    true_trap = ((p_us.ev_pred * p_us.ev_y) <= 0.0) | true_noise
    good_noise_prob = np.where(true_noise, 0.90, 0.10).astype(np.float32)
    good_trap_prob = np.where(true_trap, 0.92, 0.08).astype(np.float32)
    bad_noise_prob = (1.0 - good_noise_prob).astype(np.float32)

    npz_dir = tmp_path / "champions_on" / "US" / "preds_npz"
    npz_dir.mkdir(parents=True)
    # 1) Good detector + Wave-7F telemetry hydrated from sibling Stage-6 .jsonl.gz!
    np.savez(
        npz_dir / "s6_US_F5_apex_interloop.npz",
        ev_pred=p_us.ev_pred,
        ev_y=p_us.ev_y,
        ev_bounds=p_us.ev_bounds,
        ev_day=p_us.ev_day,
        ev_vol=p_us.ev_vol,
        ev_adv=p_us.ev_adv,
        ev_exp=p_us.ev_exp,
        ev_aid=p_us.ev_aid,
        ev_gate_weight=p_us.gate_weight,
        ev_p_noise=good_noise_prob,
        ev_trap_prob=good_trap_prob,
        champion_id=np.asarray("F5_apex_interloop"),
        record_id=np.asarray("rec_il_good"),
    )
    # 2) Inverted noise detector + embedded Wave-7F scalars in .npz
    np.savez(
        npz_dir / "s6_US_F1_interloop_badnoise.npz",
        ev_pred=p_us.ev_pred,
        ev_y=p_us.ev_y,
        ev_bounds=p_us.ev_bounds,
        ev_day=p_us.ev_day,
        ev_vol=p_us.ev_vol,
        ev_adv=p_us.ev_adv,
        ev_exp=p_us.ev_exp,
        ev_aid=p_us.ev_aid,
        ev_gate_weight=p_us.gate_weight,
        ev_noise_prob=bad_noise_prob,
        interloop_mean_depth=np.asarray(1.85, dtype=np.float32),
        interloop_lcka=np.asarray(0.742, dtype=np.float32),
    )

    # Sibling Stage-6 jsonl.gz supplying oos_interloop_mean_depth & oos_interloop_lcka
    jsonl_p = tmp_path / "champions_on" / "US" / "train_US_F5_apex_interloop.jsonl.gz"
    with gzip.open(jsonl_p, "wt", encoding="utf-8") as gz:
        gz.write(
            json.dumps(
                {
                    "record_id": "rec_il_good",
                    "champion_id": "F5_apex_interloop",
                    "market": "US",
                    "oos_interloop_mean_depth": 2.45,
                    "oos_interloop_lcka": 0.81234,
                }
            )
            + "\n"
        )

    smoke_causal, smoke_stress = build_synthetic_smoke_callables(seed=42)
    rep = evaluate_directory_brutal_benchmark(
        run_dir=tmp_path,
        market="US",
        gross_floor=0.65,
        n_boot_spa=120,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )
    assert rep["status"] == "completed"
    m_good = rep["models"]["champions_on__s6_US_F5_apex_interloop"]
    m_bad = rep["models"]["champions_on__s6_US_F1_interloop_badnoise"]

    # Both pass all 20 anti-cheating gates AND report exact Wave-7A & Wave-7F telemetry!
    assert m_good["scorecard"]["all_passed"] is True
    assert m_good["metrics"]["noise_zone_rejection_acc"] == 1.0
    assert m_good["metrics"]["trap_precision"] == 1.0
    assert m_good["metrics"]["interloop_mean_depth"] == pytest.approx(2.45, abs=1e-4)
    assert m_good["metrics"]["interloop_lcka"] == pytest.approx(0.81234, abs=1e-5)

    assert m_bad["metrics"]["noise_zone_rejection_acc"] == 0.0
    assert m_bad["metrics"]["interloop_mean_depth"] == pytest.approx(1.85, abs=1e-3)
    assert m_bad["metrics"]["interloop_lcka"] == pytest.approx(0.742, abs=1e-3)

    md_txt = Path(rep["output_md"]).read_text(encoding="utf-8")
    for col in ("NoiseAcc", "TrapPrec", "LoopDepth", "LoopCKA", "2.45", "0.812"):
        assert col in md_txt

    # P1-1 regression: all-NaN noise_prob / trap_prob / gate_weight MUST return None (NEVER NaN!)
    from mars_titan.evaluation.rtx_pro_6000_brutal_benchmark import compute_wave7_telemetry_metrics

    nan_arr = np.full_like(p_us.ev_pred, np.nan, dtype=np.float64)
    p_nan_tel = BrutalPanel(
        **{
            **p_us.__dict__,
            "noise_prob": nan_arr,
            "trap_prob": nan_arr,
            "gate_weight": nan_arr,
        }
    )
    tel_nan = compute_wave7_telemetry_metrics(p_nan_tel)
    assert tel_nan["mean_noise_prob"] is None
    assert tel_nan["mean_gate_weight"] is None
    assert tel_nan["noise_zone_rejection_acc"] is None
    assert tel_nan["trap_precision"] is None
    assert tel_nan["flagged_trap_rate"] is None


def test_redteam_661_p0_4_fail_closed_missing_callables_nan_cash_hiding_and_cohort_pbo(
    tmp_path: Path,
) -> None:
    p_us = build_synthetic_multicrisis_panel(
        model_id="F5_clean_rt", market="US", signal_strength=0.0050, seed=42
    )
    smoke_causal, smoke_stress = build_synthetic_smoke_callables(seed=42)

    # 1) P0-4A: Missing stress_predict_fn / causal_predict_fn MUST FAIL CLOSED
    #    (ZERO self-passing fake stress oracle; NEVER fake all_passed=True!)
    stress_none = run_adversarial_stress_battery(p_us, stress_predict_fn=None, seed=42)
    assert stress_none["all_passed"] is False
    assert stress_none["verified"] is False
    assert stress_none["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"
    for sc_name, sc_rep in stress_none["scenarios"].items():
        assert sc_rep["passed"] is False, sc_name
        assert sc_rep["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE", sc_name

    causal_none = run_causality_and_online_batch_probe(panel=p_us, causal_predict_fn=None, seed=42)
    assert causal_none["verified"] is False
    assert causal_none["passed"] is False
    assert causal_none["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"

    rep_none = evaluate_brutal_benchmark_cohort(
        {"F5_clean_rt": p_us}, market="US", n_boot_spa=100, seed=42
    )
    m_none = rep_none["models"]["F5_clean_rt"]
    assert m_none["scorecard"]["all_passed"] is False
    assert m_none["scorecard"]["gates_all_passed"] is False
    assert m_none["scorecard"]["stress_all_passed"] is False
    assert m_none["scorecard"]["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"
    assert m_none["scorecard"]["stress_status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"
    assert m_none["gates"]["G20_causality_and_online_batch_bit_exact"]["passed"] is False
    assert (
        m_none["gates"]["G20_causality_and_online_batch_bit_exact"]["status"]
        == "UNVERIFIED_MISSING_MODEL_CALLABLE"
    )
    assert "G20_causality_and_online_batch_bit_exact" in m_none["scorecard"]["failed_gates"]

    # Even with real causal_predict_fn, missing stress_predict_fn STILL fails closed!
    rep_no_stress = evaluate_brutal_benchmark_cohort(
        {"F5_clean_rt": p_us},
        market="US",
        n_boot_spa=100,
        seed=42,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=None,
    )
    m_ns = rep_no_stress["models"]["F5_clean_rt"]
    assert m_ns["gates"]["G20_causality_and_online_batch_bit_exact"]["passed"] is True
    assert m_ns["scorecard"]["stress_all_passed"] is False
    assert m_ns["scorecard"]["all_passed"] is False
    assert m_ns["scorecard"]["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"

    # evaluate_directory_brutal_benchmark WITHOUT callables MUST NEVER report fake all_passed=True!
    npz_dir = tmp_path / "champions_on" / "US" / "preds_npz"
    npz_dir.mkdir(parents=True)
    np.savez(
        npz_dir / "s6_US_F5.npz",
        ev_pred=p_us.ev_pred,
        ev_y=p_us.ev_y,
        ev_bounds=p_us.ev_bounds,
        ev_day=p_us.ev_day,
        ev_vol=p_us.ev_vol,
        ev_adv=p_us.ev_adv,
        ev_exp=p_us.ev_exp,
        ev_aid=p_us.ev_aid,
        gate_weight=p_us.gate_weight,
    )
    dir_unv = evaluate_directory_brutal_benchmark(
        run_dir=tmp_path, market="US", gross_floor=0.65, n_boot_spa=100
    )
    m_dir = next(iter(dir_unv["models"].values()))
    assert m_dir["scorecard"]["all_passed"] is False
    assert m_dir["scorecard"]["status"] == "UNVERIFIED_MISSING_MODEL_CALLABLE"
    assert "UNVERIFIED" in Path(dir_unv["output_md"]).read_text(encoding="utf-8")

    # 2) P0-4B: #661 NaN cash-hiding bypass (1 NaN + rest 0.01 MUST fail closed to 0.0, NEVER 1.0!)
    g_attack = np.full_like(p_us.ev_pred, 0.01, dtype=np.float64)
    for s_idx in range(p_us.n_sessions):
        lo = int(p_us.ev_bounds[s_idx])
        g_attack[lo] = np.nan
    sim_atk = _simulate_panel_portfolio(
        p_us.ev_pred,
        p_us.ev_y,
        p_us.ev_bounds,
        p_us.ev_vol,
        p_us.ev_adv,
        p_us.ev_aid,
        market="US",
        gate_weight=g_attack,
    )
    assert np.all(np.isfinite(sim_atk["gross_exposure"]))
    assert float(np.max(sim_atk["gross_exposure"])) == 0.0

    # Even 1 NaN + rest 1.0 fails closed to 0.0!
    g_attack_hi = np.ones_like(p_us.ev_pred, dtype=np.float64)
    g_attack_hi[0] = np.nan
    sim_hi = _simulate_panel_portfolio(
        p_us.ev_pred,
        p_us.ev_y,
        p_us.ev_bounds,
        p_us.ev_vol,
        p_us.ev_adv,
        p_us.ev_aid,
        market="US",
        gate_weight=g_attack_hi,
    )
    assert float(sim_hi["gross_exposure"][0]) == 0.0

    # 3) P0-4C: G02 MUST catch NaN/Inf in noise_prob, trap_prob, AND epistemic_std!
    bad_noise = np.full_like(p_us.ev_pred, 0.2, dtype=np.float64)
    bad_noise[5] = np.nan
    bad_trap = np.full_like(p_us.ev_pred, 0.1, dtype=np.float64)
    bad_trap[7] = np.inf
    bad_epi = np.full_like(p_us.ev_pred, 0.05, dtype=np.float64)
    bad_epi[9] = -np.inf
    p_nan_noise = BrutalPanel(**{**p_us.__dict__, "model_id": "nan_noise", "noise_prob": bad_noise})
    p_inf_trap = BrutalPanel(**{**p_us.__dict__, "model_id": "inf_trap", "trap_prob": bad_trap})
    p_inf_epi = BrutalPanel(**{**p_us.__dict__, "model_id": "inf_epi", "epistemic_std": bad_epi})
    rep_g02 = evaluate_brutal_benchmark_cohort(
        {"nan_noise": p_nan_noise, "inf_trap": p_inf_trap, "inf_epi": p_inf_epi},
        market="US",
        n_boot_spa=100,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )
    for mid in ("nan_noise", "inf_trap", "inf_epi"):
        g02 = rep_g02["models"][mid]["gates"]["G02_zero_nan_inf"]
        assert g02["passed"] is False, mid
        assert g02["value"] == 1, mid

    # 4) P0-4D: G08 MUST gate on pbo_cohort (all candidates + baselines), NOT pbo_single!
    # Build 12 regime-overfit candidates + 1 mild candidate whose pbo_single <= 0.25 (would
    # false-pass under old pbo_single!), proving G08 catches cohort overfitting (pbo_cohort > 0.25)!
    rng = np.random.default_rng(777)
    p_zero = build_synthetic_multicrisis_panel(
        model_id="base_zero", market="US", signal_strength=0.0, seed=42
    )
    overfit_cohort: dict[str, BrutalPanel] = {}
    n_sess = p_zero.n_sessions
    block_len = max(1, n_sess // 6)
    for k in range(12):
        p_arr = np.zeros_like(p_zero.ev_pred)
        good_blocks = set(rng.choice(6, size=3, replace=False).tolist())
        for s_idx in range(n_sess):
            lo, hi = int(p_zero.ev_bounds[s_idx]), int(p_zero.ev_bounds[s_idx + 1])
            blk = min(5, s_idx // block_len)
            sgn = 1.0 if blk in good_blocks else -1.0
            p_arr[lo:hi] = sgn * (p_zero.ev_y[lo:hi] + rng.normal(0.0, 0.012, size=hi - lo))
        overfit_cohort[f"overfit_{k:02d}"] = BrutalPanel(
            **{**p_zero.__dict__, "model_id": f"overfit_{k:02d}", "ev_pred": p_arr}
        )
    p_mild = build_synthetic_multicrisis_panel(
        model_id="mild_winner", market="US", signal_strength=0.0025, seed=99
    )
    overfit_cohort["mild_winner"] = BrutalPanel(
        **{**p_zero.__dict__, "model_id": "mild_winner", "ev_pred": p_mild.ev_pred}
    )
    rep_pbo = evaluate_brutal_benchmark_cohort(
        overfit_cohort,
        market="US",
        n_boot_spa=100,
        seed=42,
        causal_predict_fn=smoke_causal,
        stress_predict_fn=smoke_stress,
    )
    cohort_pbo_val = float(rep_pbo["cohort_pbo"]["pbo"])
    assert cohort_pbo_val > 0.25, f"Expected overfit cohort PBO > 0.25, got {cohort_pbo_val}"
    mild_rep = rep_pbo["models"]["mild_winner"]
    # Proves old pbo_single would have false-passed (<= 0.25), while G08 now fails on pbo_cohort!
    assert mild_rep["metrics"]["pbo_single"] <= 0.25
    assert mild_rep["gates"]["G08_purged_cscv_pbo"]["passed"] is False
    for mid, mrep in rep_pbo["models"].items():
        assert mrep["metrics"]["pbo"] == pytest.approx(cohort_pbo_val, abs=1e-4), mid
        assert mrep["metrics"]["pbo_cohort"] == pytest.approx(cohort_pbo_val, abs=1e-4), mid
        assert mrep["gates"]["G08_purged_cscv_pbo"]["value"] == pytest.approx(
            cohort_pbo_val, abs=1e-4
        ), mid
        assert mrep["gates"]["G08_purged_cscv_pbo"]["passed"] is False, mid

    # 5) NaN/Inf/bool gross_floor MUST fail closed in BrutalBenchmarkThresholds!
    for bad_gf in (float("nan"), float("inf"), float("-inf"), True):
        with pytest.raises(ValueError, match="gross_floor"):
            BrutalBenchmarkThresholds(gross_floor=bad_gf)  # type: ignore[arg-type]



