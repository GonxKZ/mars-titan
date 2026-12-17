#!/usr/bin/env python3
"""Comprehensive First-Principles Test Suite for Wave 3H F1-Precision & Error-Collapse Engine.

Covers:
  - Pure-NumPy zero-top-level-torch hygiene, zero bare asserts, `#1934` strict FP32/FP64.
  - Strict Mode-A / Reserve / EVAL / Mode-B / banned-source & causal temporal split seals.
  - External `scoringrules` (`< 1e-12`) parity on `CRPS`, `Brier`, `LogScore`, and `RPS`.
  - `4` non-vacuous universal formal theorems via `Z3 5.5.0.0`.
  - Lipton-Elkan-Naryanaswamy exact fixed-point `tau* = F_beta* / (1+b^2)` & OOF 1D sweep.
  - Narasimhan-Lipton 3-class (`Down/Flat/Up`) Macro-F1 multiplier optimization.
  - Validation-only `Temperature`, `Beta`, `PAV-Isotonic`, & nested `auto_causal` calibration.
  - Lazy PyTorch multi-head + joint CRPS/vol-Huber/BCE/Soft-F1/Focal-Tversky loss (`FP32`/`FP64`,
    `#419` all 5 families, NaN-safe masks, `0` hot host syncs, `enabled=False` `0-ULP` `-0.0` safe).
  - Causal epistemic abstention selective Precision-Recall-F1-Error curve & AURC.
  - Full binary & 3-class anti-cheat scorecards with Majority & Persistence baselines.
  - `Hypothesis` property fuzzers + live sealed Mode-A DS2 smoke test.
"""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

w3h = importlib.import_module("mars_titan.v15.stats.wave3h_f1_precision_and_error_collapse_engine")


def _make_causal_days(
    n_obs: int,
    *,
    start_day: int = 17155,
    span_days: int = 240,
    lag_days: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    od = np.linspace(start_day, start_day + span_days, n_obs, dtype=np.int64)
    md = od + int(lag_days)
    return od, md


def test_01_pure_numpy_zero_top_level_torch_and_zero_bare_asserts() -> None:
    """Module must import cleanly without loading `torch`, contain 0 bare asserts & 0 BOM/CRLF."""
    mod_path = Path(w3h.__file__).resolve()
    raw = mod_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" not in raw

    tree = ast.parse(raw.decode("utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare asserts at lines {bare_asserts}"

    # Verify fresh subprocess import does NOT load torch
    probe = (
        "import sys; "
        "import mars_titan.v15.stats.wave3h_f1_precision_and_error_collapse_engine as m; "
        "assert 'torch' not in sys.modules, 'top-level torch leaked'; "
        "print('PURE_NUMPY_OK', len(m.__all__))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "PURE_NUMPY_OK" in proc.stdout


def test_02_mode_a_seals_sources_and_causal_split_fail_closed() -> None:
    """Every Mode-A, Reserve, EVAL, Mode-B, #1934, source, and causal seal must fail closed."""
    # Epoch seals
    for bad_day in (-16072, 13149, 14000, 14609, 18628):
        with pytest.raises(w3h.Wave3HPrecisionSealError):
            w3h.validate_mode_a_epochs_strict(np.array([15000, bad_day], dtype=np.int64))
    with pytest.raises(w3h.Wave3HPrecisionSealError, match="MODE_B_SEAL_BREACH"):
        w3h.validate_mode_a_epochs_strict(np.array([15000, 19723], dtype=np.int64))

    # Reserve-spanning maturity must fail closed
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        w3h.validate_causal_fit_eval_split(
            np.array([13148], dtype=np.int64),
            np.array([14610], dtype=np.int64),
        )

    # Negative maturity must fail closed
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        w3h.validate_causal_fit_eval_split(
            np.array([17200], dtype=np.int64),
            np.array([17199], dtype=np.int64),
        )

    # Causal overlap (fit_max_mat + embargo >= eval_min) must fail closed
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        w3h.validate_causal_fit_eval_split(
            np.array([17200, 17500], dtype=np.int64),
            np.array([17202, 17502], dtype=np.int64),
            np.array([17502, 17600], dtype=np.int64),
            embargo_days=0,
        )
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        w3h.validate_causal_fit_eval_split(
            np.array([17200, 17500], dtype=np.int64),
            np.array([17202, 17502], dtype=np.int64),
            np.array([17505, 17600], dtype=np.int64),
            embargo_days=3,
        )
    ok_meta = w3h.validate_causal_fit_eval_split(
        np.array([17200, 17500], dtype=np.int64),
        np.array([17202, 17502], dtype=np.int64),
        np.array([17506, 17600], dtype=np.int64),
        embargo_days=3,
    )
    assert ok_meta["fit_max_mat_day"] == 17502
    assert ok_meta["eval_min_origin_day"] == 17506

    # Banned sources fail closed
    assert w3h.validate_wave3h_source_names(["panels/US/open_adj.npy"]) == (
        "panels/US/open_adj.npy",
    )
    for bad_src in (
        "scaler" + "_train.json",
        "holdout_2024_purified/us.parquet",
        "panels/US/price_raw.npy",
        "intraday_10tf_v2/us.parquet",
        "finra_cnms_daily.parquet",
        "omni_5fam_blend.npy",
        "reserve_2006_2009.npy",
    ):
        with pytest.raises(w3h.Wave3HPrecisionSealError):
            w3h.validate_wave3h_source_names([bad_src])

    # #1934 strict FP32/FP64 & strict bool-vs-int checks
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        w3h.crps_normal_fp64(
            np.array([0.0], dtype=np.float16),
            np.array([0.0], dtype=np.float64),
            np.array([1.0], dtype=np.float64),
        )
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        w3h.BinaryF1ThresholdConfig3H(beta=True).validate()  # type: ignore[arg-type]
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        w3h.BinaryF1ThresholdConfig3H(family="F6").validate()


def test_03_exact_scoringrules_oracle_parity_and_degenerate_identities() -> None:
    """CRPS, Brier, LogScore, and RPS must match external `scoringrules` to `< 1e-12`."""
    parity = w3h.verify_wave3h_scoringrules_oracle_parity(tol=1e-12, seed=2026)
    assert parity["pass"] is True
    assert parity["crps_max_abs_err"] < 1e-12
    assert parity["brier_max_abs_err"] < 1e-12
    assert parity["log_score_max_abs_err"] < 1e-12
    assert parity["rps_max_abs_err"] < 1e-12

    # Point-mass limit: CRPS(N(mu, eps), y) -> |y - mu|
    y = np.array([-0.05, 0.0, 0.07, 0.12], dtype=np.float64)
    mu = np.array([0.01, -0.02, 0.07, 0.02], dtype=np.float64)
    c_pm = w3h.crps_normal_fp64(y, mu, np.full_like(y, 1e-10))
    assert float(np.max(np.abs(c_pm - np.abs(y - mu)))) < 1e-9

    # Constant predictions yield exact ROC-AUC == 0.5 and PR-AUC == base rate (tie grouping!)
    yb = np.array([0, 0, 1, 0, 1, 0, 0, 0, 1, 0], dtype=np.int64)
    const_s = np.full(yb.size, 0.3, dtype=np.float64)
    assert abs(w3h.compute_roc_auc_fp64(yb, const_s) - 0.5) < 1e-15
    assert abs(w3h.compute_pr_auc_fp64(yb, const_s) - 0.3) < 1e-15


def test_04_z3_four_nonvacuous_universal_formal_proofs() -> None:
    """All 4 universal real/integer theorems must prove non-vacuously via Z3 5.5.0.0."""
    res = w3h.run_wave3h_z3_formal_proofs()
    assert res["pass"] is True
    assert res["theorems_proven"] == 4
    if True:
        assert res["used_tier1_oracle_helper"] is True
    names = {p["theorem"] for p in res["proofs"]}
    assert names == {
        "len_f1_fixed_point_optimality_and_bounds",
        "causal_threshold_anti_cheat_temporal_seal",
        "proper_brier_selective_precision_and_majority_guard",
        "tversky_fbeta_exact_equivalence_and_bounds",
    }
    for pr in res["proofs"]:
        assert pr["premises_sat"] is True
        assert pr["status"] == "PROVEN_UNSAT_OF_NEGATION"


def test_05_len_fixed_point_theorem_and_exact_oof_sweep_optimality() -> None:
    """LEN fixed point `tau* = F_beta* / (1+b^2)` & causal OOF sweep crush naive `tau=0.5`."""
    rng = np.random.default_rng(7)
    n_val, n_eval = 4000, 4000
    # Rare calibrated event (base rate ~ 0.08, strong separation): naive tau=0.5 fails badly!
    z_v = rng.normal(0.0, 1.0, size=n_val)
    p_v = w3h.sigmoid_fp64(-2.9 + 1.8 * z_v)
    y_v = (rng.uniform(0.0, 1.0, size=n_val) < p_v).astype(np.int64)

    z_e = rng.normal(0.0, 1.0, size=n_eval)
    p_e = w3h.sigmoid_fp64(-2.9 + 1.8 * z_e)
    y_e = (rng.uniform(0.0, 1.0, size=n_eval) < p_e).astype(np.int64)

    # Exact LEN fixed-point theorem across beta in {0.5, 1.0, 2.0}
    for beta in (0.5, 1.0, 2.0):
        fp_res = w3h.solve_len_fbeta_fixed_point_fp64(p_v, beta=beta)
        expected_tau = fp_res["expected_f_beta"] / (1.0 + beta * beta)
        assert abs(fp_res["tau_star"] - expected_tau) < 1e-11
        assert fp_res["fixed_point_residual"] < 1e-11
        assert 0.0 < fp_res["tau_star"] < (1.0 / (1.0 + beta * beta))

    od_v, md_v = _make_causal_days(n_val, start_day=17160, span_days=300, lag_days=2)
    od_e, _ = _make_causal_days(n_eval, start_day=17535, span_days=600, lag_days=2)

    opt = w3h.CausalBinaryF1ThresholdOptimizer3H(
        w3h.BinaryF1ThresholdConfig3H(enabled=True, family="F5", method="hybrid_len_oof", beta=1.0)
    )
    fit = opt.fit(p_v, y_v, origin_days=od_v, mat_days=md_v)
    assert fit.tau_star < 0.40
    assert fit.val_f1_at_tau > fit.val_f1_at_05 + 0.08

    yh_e = opt.predict(p_e, eval_origin_days=od_e)
    sc_opt = w3h.compute_binary_anticheat_scorecard_fp64(y_true=y_e, probs=p_e, y_pred=yh_e)
    sc_05 = w3h.compute_binary_anticheat_scorecard_fp64(
        y_true=y_e, probs=p_e, y_pred=(p_e >= 0.5).astype(np.int64)
    )
    assert sc_opt["f1"] > sc_05["f1"] + 0.07
    assert sc_opt["mcc"] > sc_05["mcc"] + 0.03

    # Causal peek attack must raise Wave3HPrecisionSealError
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        opt.predict(p_e, eval_origin_days=od_v)

    # Anti-degeneracy: Macro-F1 sweep on balanced noisy signal NEVER collapses to all-1s!
    p_bal = w3h.sigmoid_fp64(0.18 * rng.normal(0.0, 1.0, size=n_val))
    y_bal = (rng.uniform(0.0, 1.0, size=n_val) < p_bal).astype(np.int64)
    sw_m = w3h.sweep_exact_binary_oof_threshold_fp64(p_bal, y_bal, objective="macro_f1")
    assert 0.15 < sw_m["positive_rate"] < 0.85
    assert sw_m["mcc"] > 0.02

    # enabled=False exact 0-ULP passthrough
    opt_off = w3h.CausalBinaryF1ThresholdOptimizer3H(
        w3h.BinaryF1ThresholdConfig3H(enabled=False, family="F5")
    )
    opt_off.fit(p_v, y_v, origin_days=od_v, mat_days=md_v)
    fb = np.array([1, 0] * (n_eval // 2), dtype=np.int64)
    out_off = opt_off.predict(p_e, eval_origin_days=od_e, fallback_preds=fb)
    assert np.array_equal(out_off, fb)
    assert out_off is not fb


def test_06_three_class_deadzone_macro_f1_optimizer_and_0ulp_off() -> None:
    """3-class Macro-F1 optimizer must match/improve argmax on skewed classes and preserve 0-ULP."""
    rng = np.random.default_rng(19)
    n = 3000
    sc = rng.uniform(0.01, 0.03, size=n)
    mu = rng.normal(0.0, 0.008, size=n)
    sp = sc * 1.05
    # Generate slightly wider deadzone so Flat dominates argmax while Down/Up are minorities
    p_v = w3h.gaussian_to_three_class_probs_fp64(mu, sp, sc, deadzone_c=0.75)
    assert float(np.max(np.abs(np.sum(p_v, axis=1) - 1.0))) < 1e-13
    y_cont_v = mu + rng.normal(0.0, 1.0, size=n) * sp
    y_v = w3h.make_three_class_deadzone_labels_fp64(y_cont_v, sc, deadzone_c=0.75)

    mu_e = rng.normal(0.0, 0.008, size=n)
    p_e = w3h.gaussian_to_three_class_probs_fp64(mu_e, sp, sc, deadzone_c=0.75)
    y_e = w3h.make_three_class_deadzone_labels_fp64(
        mu_e + rng.normal(0.0, 1.0, size=n) * sp, sc, deadzone_c=0.75
    )

    od_v, md_v = _make_causal_days(n, start_day=17160, span_days=250)
    od_e, _ = _make_causal_days(n, start_day=17540, span_days=400)

    opt = w3h.CausalThreeClassMacroF1Optimizer3H(
        w3h.ThreeClassMacroF1Config3H(enabled=True, family="F2", deadzone_c=0.75)
    )
    fit = opt.fit(p_v, y_v, origin_days=od_v, mat_days=md_v)
    assert fit.val_macro_f1_optimized >= fit.val_macro_f1_argmax + 0.02

    yh_opt = opt.predict(p_e, eval_origin_days=od_e)
    yh_arg = np.argmax(p_e, axis=1).astype(np.int64)
    sc_opt = w3h.compute_three_class_anticheat_scorecard_fp64(y_true=y_e, probs=p_e, y_pred=yh_opt)
    sc_arg = w3h.compute_three_class_anticheat_scorecard_fp64(y_true=y_e, probs=p_e, y_pred=yh_arg)
    assert sc_opt["macro_f1"] > sc_arg["macro_f1"] + 0.02
    assert sc_opt["balanced_acc"] > sc_arg["balanced_acc"] + 0.02

    # Causal peek attack fails closed
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        opt.predict(p_e, eval_origin_days=od_v)

    # enabled=False 0-ULP passthrough
    opt_off = w3h.CausalThreeClassMacroF1Optimizer3H(
        w3h.ThreeClassMacroF1Config3H(enabled=False, family="F2")
    )
    opt_off.fit(p_v, y_v, origin_days=od_v, mat_days=md_v)
    assert np.array_equal(opt_off.predict(p_e, eval_origin_days=od_e), yh_arg)


def test_07_validation_only_post_calibrators_temp_beta_pav_auto_causal() -> None:
    """Temperature, Beta, PAV-Isotonic, and `auto_causal` must collapse OOS Brier/NLL/ECE."""
    rng = np.random.default_rng(101)
    n = 3000
    # True calibrated probability vs severely overconfident & shifted raw forecast
    z_v = rng.normal(0.0, 1.0, size=n)
    p_true_v = w3h.sigmoid_fp64(-0.4 + 0.9 * z_v)
    y_v = (rng.uniform(0.0, 1.0, size=n) < p_true_v).astype(np.int64)
    p_raw_v = w3h.sigmoid_fp64(0.6 + 2.6 * z_v)

    z_e = rng.normal(0.0, 1.0, size=n)
    p_true_e = w3h.sigmoid_fp64(-0.4 + 0.9 * z_e)
    y_e = (rng.uniform(0.0, 1.0, size=n) < p_true_e).astype(np.int64)
    p_raw_e = w3h.sigmoid_fp64(0.6 + 2.6 * z_e)

    od_v, md_v = _make_causal_days(n, start_day=17160, span_days=260)
    od_e, _ = _make_causal_days(n, start_day=17535, span_days=400)

    raw_ll = float(np.mean(w3h.log_loss_binary_fp64(y_e, p_raw_e)))
    raw_br = float(np.mean(w3h.brier_binary_fp64(y_e, p_raw_e)))
    raw_ece = w3h.compute_ece_binary_fp64(y_e, p_raw_e, strategy="adaptive")
    raw_auc = w3h.compute_roc_auc_fp64(y_e, p_raw_e)

    for method in ("temperature", "beta", "isotonic", "auto_causal"):
        cal = w3h.CausalProbabilityCalibrator3H(
            w3h.CalibrationConfig3H(enabled=True, family="F3", method=method)
        )
        fit = cal.fit(p_raw_v, y_v, origin_days=od_v, mat_days=md_v)
        q_e = cal.transform(p_raw_e, eval_origin_days=od_e)
        ll_e = float(np.mean(w3h.log_loss_binary_fp64(y_e, q_e)))
        br_e = float(np.mean(w3h.brier_binary_fp64(y_e, q_e)))
        ece_e = w3h.compute_ece_binary_fp64(y_e, q_e, strategy="adaptive")
        assert ll_e < raw_ll - 0.10, f"{method} failed NLL collapse"
        assert br_e < raw_br - 0.03, f"{method} failed Brier collapse"
        assert ece_e < raw_ece - 0.08, f"{method} failed ECE collapse"
        if method in ("temperature", "beta"):
            # Strictly monotone calibrators must preserve ROC-AUC!
            assert abs(w3h.compute_roc_auc_fp64(y_e, q_e) - raw_auc) < 1e-12
        if method == "beta":
            assert fit.beta_a >= 0.0 and fit.beta_b >= 0.0
        if method == "auto_causal":
            assert fit.selected_method in ("beta", "isotonic", "temperature")
            assert len(fit.inner_selection_scores) == 4
        with pytest.raises(w3h.Wave3HPrecisionSealError):
            cal.transform(p_raw_e, eval_origin_days=od_v)

    # enabled=False exact 0-ULP copy including -0.0 signbits!
    cal_off = w3h.CausalProbabilityCalibrator3H(w3h.CalibrationConfig3H(enabled=False, family="F3"))
    cal_off.fit(p_raw_v, y_v, origin_days=od_v, mat_days=md_v)
    probe = np.array([-0.0, 0.0, 0.25, 1.0], dtype=np.float64)
    out_off = cal_off.transform(probe)
    assert np.array_equal(out_off.view(np.uint64), probe.view(np.uint64))
    assert out_off is not probe

    # Multiclass temperature calibrator reduces OOS NLL & preserves 0-ULP OFF
    logits_v = rng.normal(0.0, 1.0, size=(n, 3))
    p_true_mc = w3h.softmax_fp64(logits_v, axis=1)
    y_mc_v = np.array([rng.choice(3, p=row) for row in p_true_mc], dtype=np.int64)
    p_over_v = w3h.softmax_fp64(logits_v * 3.0 + np.array([0.8, -0.4, -0.4]), axis=1)

    logits_e = rng.normal(0.0, 1.0, size=(n, 3))
    p_true_mce = w3h.softmax_fp64(logits_e, axis=1)
    y_mc_e = np.array([rng.choice(3, p=row) for row in p_true_mce], dtype=np.int64)
    p_over_e = w3h.softmax_fp64(logits_e * 3.0 + np.array([0.8, -0.4, -0.4]), axis=1)

    mc_cal = w3h.CausalMulticlassTemperatureCalibrator3H(
        w3h.MulticlassCalibrationConfig3H(enabled=True, family="F4", fit_bias=True)
    )
    mc_fit = mc_cal.fit(p_over_v, y_mc_v, origin_days=od_v, mat_days=md_v, from_probs=True)
    assert mc_fit["val_nll_after"] < mc_fit["val_nll_before"] - 0.15
    q_mc_e = mc_cal.transform(p_over_e, from_probs=True, eval_origin_days=od_e)
    nll_bef = float(-np.mean(np.log(np.clip(p_over_e[np.arange(n), y_mc_e], 1e-12, 1.0))))
    nll_aft = float(-np.mean(np.log(np.clip(q_mc_e[np.arange(n), y_mc_e], 1e-12, 1.0))))
    assert nll_aft < nll_bef - 0.15


def test_08_pytorch_multihead_and_joint_loss_fp32_fp64_grad_and_0ulp_off() -> None:
    """Lazy PyTorch multi-head & joint loss: FP32/FP64 parity, NaN safety, 0 syncs, 0-ULP OFF."""
    import torch

    torch.manual_seed(42)
    bsz, d_in = 64, 16
    for fam in w3h.CANONICAL_FAMILIES:
        head_off = w3h.build_wave3h_calibrated_f1_multihead_torch(
            d_in=d_in, family=fam, enabled=False
        )
        assert sum(1 for _ in head_off.parameters()) == 0
        assert sum(1 for _ in head_off.buffers()) == 0
        assert sum(1 for _ in head_off.children()) == 0
        h = torch.randn(bsz, d_in, dtype=torch.float64)
        fb = torch.tensor([-0.0, 0.0, 0.25, -0.5] * (bsz // 4), dtype=torch.float64)
        out_off = head_off(h, fallback_mu=fb)
        assert torch.equal(out_off["mu"].view(torch.int64), fb.view(torch.int64))
        assert out_off["mu"].data_ptr() != fb.data_ptr()

    # Reject #1934 float16 / bfloat16 fail-closed
    head32 = w3h.build_wave3h_calibrated_f1_multihead_torch(d_in=d_in, family="F5", enabled=True)
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        head32(torch.randn(bsz, d_in, dtype=torch.float16))
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        head32(torch.randn(bsz, d_in, dtype=torch.bfloat16))

    # Exact FP64 parity between PyTorch loss and pure-FP64 reference + NaN-masked row immunity
    head64 = w3h.build_wave3h_calibrated_f1_multihead_torch(
        d_in=d_in, family="F5", enabled=True, dtype=torch.float64
    )
    loss_cfg = w3h.Wave3HMultiHeadLossConfig(enabled=True, family="F5")
    loss_fn = w3h.build_wave3h_f1_error_collapse_loss_torch(loss_cfg)

    h64 = torch.randn(bsz, d_in, dtype=torch.float64, requires_grad=True)
    sc64 = torch.full((bsz,), 0.02, dtype=torch.float64)
    ep64 = torch.full((bsz,), 0.005, dtype=torch.float64)
    out = head64(h64, sigma_causal=sc64, epistemic_std=ep64)
    y_cont = torch.randn(bsz, dtype=torch.float64) * 0.02
    y_dir = (y_cont > 0.0).to(torch.int64)
    y_tri = torch.where(y_cont < -0.01, 0, torch.where(y_cont > 0.01, 2, 1))
    y_tail = (y_cont.abs() > 0.03).to(torch.int64)

    # Spy on Tensor.item / Tensor.cpu to prove 0 hot-path host syncs!
    sync_calls = {"count": 0}
    orig_item = torch.Tensor.item

    def _spy_item(self: torch.Tensor) -> float | int | bool:
        sync_calls["count"] += 1
        return orig_item(self)

    torch.Tensor.item = _spy_item  # type: ignore[method-assign]
    try:
        losses = loss_fn(
            mu=out["mu"],
            sigma_pred=out["sigma_pred"],
            y_cont=y_cont,
            sigma_causal=sc64,
            dir_logit=out["dir_logit"],
            y_dir=y_dir,
            tri_logits=out["tri_logits"],
            y_tri=y_tri,
            tail_logit=out["tail_logit"],
            y_tail=y_tail,
        )
        losses["total_loss"].backward()
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]

    assert sync_calls["count"] == 0, f"Detected {sync_calls['count']} hot host syncs!"
    assert h64.grad is not None and bool(torch.all(torch.isfinite(h64.grad)))
    for p in head64.parameters():
        assert p.grad is not None and bool(torch.all(torch.isfinite(p.grad)))

    # Verify exact FP64 CRPS & vol-Huber/MSE & Tail Focal-Tversky agreement vs NumPy FP64
    ref_crps = float(
        np.mean(
            w3h.crps_normal_fp64(
                y_cont.detach().numpy(),
                out["mu"].detach().numpy(),
                out["sigma_pred"].detach().numpy(),
            )
            / sc64.numpy()
        )
    )
    assert abs(float(losses["crps_loss"].detach().numpy()) - ref_crps) < 1e-12
    ref_vhm = w3h.vol_normalized_huber_mse_fp64(
        y_cont.detach().numpy(),
        out["mu"].detach().numpy(),
        sc64.numpy(),
        huber_delta=loss_cfg.huber_delta,
        mse_mix=loss_cfg.mse_mix,
    )
    assert abs(float(losses["vol_huber_mse_loss"].detach().numpy()) - ref_vhm) < 1e-12
    ref_ft = w3h.asymmetric_focal_tversky_loss_fp64(
        y_tail.numpy(),
        torch.sigmoid(out["tail_logit"]).detach().numpy(),
        alpha=loss_cfg.tail_tversky_alpha,
        beta=loss_cfg.tail_tversky_beta,
        gamma=loss_cfg.tail_focal_gamma,
        smooth=loss_cfg.smooth,
    )
    assert abs(float(losses["tail_focal_tversky_loss"].detach().numpy()) - ref_ft) < 1e-12

    # Masked NaN rows must produce ZERO NaNs in loss and gradients!
    h_nan = h64.detach().clone().requires_grad_(True)
    y_nan = y_cont.clone()
    y_nan[0] = float("nan")
    vmask = torch.ones(bsz, dtype=torch.bool)
    vmask[0] = False
    out_n = head64(h_nan, sigma_causal=sc64)
    l_nan = loss_fn(
        mu=out_n["mu"],
        sigma_pred=out_n["sigma_pred"],
        y_cont=y_nan,
        sigma_causal=sc64,
        dir_logit=out_n["dir_logit"],
        y_dir=y_dir,
        valid_mask=vmask,
    )
    assert bool(torch.isfinite(l_nan["total_loss"]))
    l_nan["total_loss"].backward()
    assert h_nan.grad is not None and bool(torch.all(torch.isfinite(h_nan.grad)))

    # Loss enabled=False returns exact 0.0
    loss_off = w3h.build_wave3h_f1_error_collapse_loss_torch(
        w3h.Wave3HMultiHeadLossConfig(enabled=False, family="F5")
    )
    l_off = loss_off(mu=out["mu"], sigma_pred=out["sigma_pred"], y_cont=y_cont, sigma_causal=sc64)
    assert float(l_off["total_loss"].detach().numpy()) == 0.0


def test_09_causal_epistemic_abstention_selective_precision_monotonicity() -> None:
    """Abstaining on high epistemic uncertainty must lift OOS Precision/F1/MCC & cut MSE/Brier."""
    rng = np.random.default_rng(314)
    n = 4000

    def _gen(
        size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = rng.uniform(0.05, 1.0, size=size)  # Epistemic disagreement
        signal = rng.normal(0.0, 0.02, size=size)
        # Clean signal when u is small; noisy when u is large
        noise_scale = 0.008 + 0.045 * (u**1.5)
        y_cont = signal + rng.normal(0.0, 1.0, size=size) * noise_scale
        mu_hat = signal + rng.normal(0.0, 0.003, size=size) * u
        p_hat = w3h.sigmoid_fp64(mu_hat / np.maximum(noise_scale, 0.01))
        y_bin = (y_cont > 0.0).astype(np.int64)
        return y_bin, y_cont, mu_hat, noise_scale, p_hat, u

    yb_v, _, _, _, p_v, u_v = _gen(n)
    yb_e, yc_e, mu_e, sp_e, p_e, u_e = _gen(n)
    _ = yb_v
    od_v, md_v = _make_causal_days(n, start_day=17160, span_days=260)
    od_e, _ = _make_causal_days(n, start_day=17535, span_days=400)

    gate = w3h.CausalEpistemicAbstentionGate3H(
        w3h.EpistemicAbstentionConfig3H(
            enabled=True,
            family="F5",
            score_mode="confidence_over_epistemic",
            coverage_grid=(1.00, 0.50, 0.25),
        )
    )
    gate.fit(p_v, u_v, origin_days=od_v, mat_days=md_v, tau_ref=0.5)
    res = gate.evaluate_selective_curve(
        y_true=yb_e,
        probs_eval=p_e,
        y_pred_eval=(p_e >= 0.5).astype(np.int64),
        epistemic_uncertainty_eval=u_e,
        eval_origin_days=od_e,
        y_cont=yc_e,
        mu_pred=mu_e,
        sigma_pred=sp_e,
    )
    by_cov = {pt.target_coverage: pt for pt in res.points}
    assert by_cov[0.25].precision > by_cov[1.00].precision + 0.10
    assert by_cov[0.25].f1 > by_cov[1.00].f1 + 0.10
    assert by_cov[0.25].mcc > by_cov[1.00].mcc + 0.15
    assert by_cov[0.25].mse is not None and by_cov[1.00].mse is not None
    assert by_cov[0.25].mse < by_cov[1.00].mse * 0.50
    assert res.aurc_one_minus_f1 < (1.0 - by_cov[1.00].f1)

    with pytest.raises(w3h.Wave3HPrecisionSealError):
        gate.select_mask(p_e, u_e, target_coverage=0.50, eval_origin_days=od_v)

    # enabled=False selects 100%
    gate_off = w3h.CausalEpistemicAbstentionGate3H(
        w3h.EpistemicAbstentionConfig3H(enabled=False, family="F5", coverage_grid=(1.0, 0.25))
    )
    gate_off.fit(p_v, u_v, origin_days=od_v, mat_days=md_v)
    assert bool(np.all(gate_off.select_mask(p_e, u_e, target_coverage=0.25, eval_origin_days=od_e)))


def test_10_anticheat_scorecards_baselines_and_large_count_no_overflow() -> None:
    """Scorecards must expose Majority (MCC=0, BalAcc=0.5), Persistence, and zero int64 overflow."""
    n = 100_000
    rng = np.random.default_rng(77)
    y = rng.integers(0, 2, size=n, dtype=np.int64)
    p = np.where(y == 1, 0.72, 0.28).astype(np.float64)
    yh = (p >= 0.5).astype(np.int64)
    y_per = np.roll(y, 1)
    sc = w3h.compute_binary_anticheat_scorecard_fp64(
        y_true=y,
        probs=p,
        y_pred=yh,
        majority_class_causal=1,
        val_base_rate_causal=0.5,
        y_persistence_pred=y_per,
    )
    assert sc["tp"] + sc["fp"] + sc["tn"] + sc["fn"] == n
    assert abs(sc["mcc"] - 1.0) < 1e-12
    assert sc["majority_baseline"]["mcc"] == 0.0
    assert abs(sc["majority_baseline"]["balanced_acc"] - 0.5) < 1e-12
    assert sc["persistence_baseline"] is not None
    assert abs(sc["persistence_baseline"]["mcc"]) < 0.03


@settings(
    max_examples=25,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(
    n=st.integers(min_value=12, max_value=120),
    beta=st.floats(min_value=0.25, max_value=3.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_11_hypothesis_property_fuzzer_len_pav_crps_tversky(
    n: int,
    beta: float,
    scale: float,
    shift: float,
    seed: int,
) -> None:
    """Hypothesis property fuzzer verifying LEN, PAV monotonicity, CRPS homogeneity, & Tversky."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.99, size=n).astype(np.float64)
    y = (rng.uniform(0.0, 1.0, size=n) < p).astype(np.int64)

    # 1. LEN fixed-point exact bounds & residual
    fp = w3h.solve_len_fbeta_fixed_point_fp64(p, beta=beta)
    assert 0.0 <= fp["tau_star"] <= (1.0 / (1.0 + beta * beta)) + 1e-12
    assert fp["fixed_point_residual"] < 1e-9

    # 2. PAV isotonic strictly non-decreasing & bounded in [0, 1]
    kx, ky = w3h.pav_isotonic_regression_fp64(p, y.astype(np.float64), laplace_alpha=0.5)
    assert kx.size >= 1 and kx.size == ky.size
    if ky.size > 1:
        assert bool(np.all(np.diff(kx) > 0.0))
        assert bool(np.all(np.diff(ky) >= -1e-12))
    assert bool(np.all((ky >= 0.0) & (ky <= 1.0)))

    # 3. CRPS exact non-negativity, translation invariance, and 1-homogeneity
    mu = rng.normal(0.0, 0.05, size=n).astype(np.float64)
    sig = rng.uniform(0.005, 0.08, size=n).astype(np.float64)
    yc = (mu + rng.normal(0.0, 1.0, size=n) * sig).astype(np.float64)
    c0 = w3h.crps_normal_fp64(yc, mu, sig)
    c_sh = w3h.crps_normal_fp64(yc + shift, mu + shift, sig)
    c_sc = w3h.crps_normal_fp64(yc * scale, mu * scale, sig * scale)
    assert bool(np.all(c0 >= 0.0))
    assert float(np.max(np.abs(c_sh - c0))) < 1e-11
    assert float(np.max(np.abs(c_sc - scale * c0))) < 1e-11

    # 4. Soft-F1 == Tversky(0.5, 0.5, 1.0) exact identity
    sf1 = w3h.soft_f1_loss_fp64(y, p)
    tv = w3h.asymmetric_focal_tversky_loss_fp64(y, p, alpha=0.5, beta=0.5, gamma=1.0)
    assert 0.0 <= sf1 <= 1.0
    assert abs(sf1 - tv) < 1e-15


def test_12_live_sealed_mode_a_ds2_smoke_when_present() -> None:
    """Live sealed Mode-A DS2 smoke test (`top_k=32`, `0` Reserve/EVAL/Mode-B, `<1e-9` oracle)."""
    panels_root = Path(
        "/home/gonzalo/.local/state/mars-titan/dataset_v15_purified_sealed/dataset_v14_complete/panels"
    )
    if not (panels_root / "US" / "open_adj.npy").exists():
        pytest.skip("Sealed Mode-A DS2 panels not mounted in this environment")
    rep = w3h.run_real_mode_a_ds2_before_vs_after_benchmark(
        panels_root=panels_root,
        top_k=32,
        n_ensemble_members=4,
        seed=42,
    )
    assert rep["z3_formal_proofs"]["pass"] is True
    assert rep["z3_formal_proofs"]["theorems_proven"] == 4
    for mkt in ("US", "CN"):
        mres = rep["markets"][mkt]
        sp = mres["splits"]
        assert sp["train_max_mat_day"] < sp["val_origin_range"][0]
        assert sp["val_max_mat_day"] < sp["dev_origin_range"][0]
        assert sp["dev_max_mat_day"] <= w3h.DEV_END_EPOCH_DAY
        assert mres["scoringrules_oos_parity"]["pass"] is True
        # Tail/vol-regime shift AFTER F1 must dramatically beat naive tau=0.5 BEFORE!
        t15 = mres["tasks"]["vol_regime_shift_1p5sigma"]
        assert t15["after"]["f1"] > t15["before"]["f1"] + 0.05
        # Continuous CRPS must collapse AFTER vs BEFORE!
        d_res = mres["tasks"]["directional_sign"]
        assert d_res["after"]["crps"] < d_res["before"]["crps"]


def test_13_r2_audit_closures_and_all_mutant_kills() -> None:
    """Close ALL Neon R1 & Carbon R1 P0/P1/P2 findings and kill every surviving mutant."""
    import torch

    # 1. Source firewall: 14+ hostile paths & traversals rejected fail-closed
    for bad_src in (
        "eval2021.parquet",
        "2021eval.npy",
        "reserve2007.npy",
        "2008reserve.npy",
        "holdout2024.parquet",
        "scaler-train.json",
        "mode-b.parquet",
        "price-raw.npy",
        "intraday-10tf-v2.parquet",
        "post-2020.parquet",
        "post_2020.parquet",
        "../../sealed/panel.npy",
        "%2e%2e/us.npy",
        "data/ev\u200bal.parquet",
    ):
        with pytest.raises(w3h.Wave3HPrecisionSealError):
            w3h.validate_wave3h_source_names([bad_src])

    # 2. #1934 list float16 & MaskedArray rejection + subnormal crps_normal_fp64 -> exact |y-mu|
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        w3h.crps_normal_fp64([np.float16(0.0), 0.1], [0.0, 0.0], [0.02, 0.02])
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        w3h.crps_normal_fp64(
            np.ma.array([0.01, 50.0], mask=[False, True]),
            np.array([0.0, 0.0]),
            np.array([0.02, 0.02]),
        )
    c_sub = w3h.crps_normal_fp64([1.0], [0.0], [1e-320])
    assert np.isfinite(c_sub).all() and abs(float(c_sub[0]) - 1.0) < 1e-12

    # 3. Threshold optimizer: IEEE-754 1-ULP midpoint, infeasible fail-closed, tot_pos=0 abstain,
    #    hybrid_len_oof constraint enforcement, min_precision/min_recall kills (M15/M16), M07!
    p_lo = 0.5
    p_hi = float(np.nextafter(p_lo, 1.0))
    p_ulp = np.array([p_hi, p_lo, p_lo, p_lo, p_lo], dtype=np.float64)
    y_ulp = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    sw_ulp = w3h.sweep_exact_binary_oof_threshold_fp64(p_ulp, y_ulp, objective="f_beta", beta=1.0)
    pred_ulp = (p_ulp >= sw_ulp["tau_star"]).astype(np.int64)
    assert int(pred_ulp.sum()) == 1 and int(pred_ulp[0]) == 1 and abs(sw_ulp["f1"] - 1.0) < 1e-12

    # All-negative window abstains (tau = 1.0 -> 0 false positives!)
    sw_zero = w3h.sweep_exact_binary_oof_threshold_fp64(
        np.array([0.8, 0.6, 0.4, 0.2]), np.array([0, 0, 0, 0]), objective="macro_f1"
    )
    assert sw_zero["positive_rate"] == 0.0 and sw_zero["tau_star"] == 1.0

    # Infeasible min_precision fails closed!
    with pytest.raises(w3h.Wave3HPrecisionContractError, match="INFEASIBLE_THRESHOLD_CONSTRAINTS"):
        w3h.sweep_exact_binary_oof_threshold_fp64(
            np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 1, 0, 1]), min_precision=0.95
        )

    # Feasible min_precision & min_recall actively restrict threshold (kills M15 & M16!)
    p_c = np.array([0.95, 0.92, 0.90, 0.60, 0.58, 0.56, 0.55, 0.54, 0.53, 0.10], dtype=np.float64)
    y_c = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0], dtype=np.int64)
    od_c = np.arange(17200, 17210, dtype=np.int64)
    md_c = od_c + 2
    opt_prec = w3h.CausalBinaryF1ThresholdOptimizer3H(
        w3h.BinaryF1ThresholdConfig3H(method="hybrid_len_oof", min_precision=0.90)
    )
    res_prec = opt_prec.fit(p_c, y_c, origin_days=od_c, mat_days=md_c)
    pred_prec = opt_prec.predict(p_c, eval_origin_days=od_c + 50)
    tp_p = int(np.sum((pred_prec == 1) & (y_c == 1)))
    fp_p = int(np.sum((pred_prec == 1) & (y_c == 0)))
    assert tp_p / max(tp_p + fp_p, 1) >= 0.90 and res_prec.tau_star > 0.60

    sw_rec = w3h.sweep_exact_binary_oof_threshold_fp64(p_c, y_c, min_recall=0.99)
    assert sw_rec["recall"] >= 0.99 and sw_rec["tau_star"] <= 0.53

    # M07 kill: LEN rare-event case (max(p) < F_beta* with beta=0.5)
    p_rare = np.array([0.35, 0.30, 0.25, 0.10, 0.05], dtype=np.float64)
    fp_rare = w3h.solve_len_fbeta_fixed_point_fp64(p_rare, beta=0.5)
    assert abs(fp_rare["tau_star"] - fp_rare["expected_f_beta"] / 1.25) < 1e-9
    assert fp_rare["tau_star"] < fp_rare["expected_f_beta"] - 0.01

    # 4. Pre-OFF hygiene on binary/3-class/multiclass/abstention + M14/M17/M20 kills!
    opt_off = w3h.CausalBinaryF1ThresholdOptimizer3H(w3h.BinaryF1ThresholdConfig3H(enabled=False))
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        opt_off.predict(np.array([0.6, 0.4]), fallback_preds=np.array([1.0, 0.0], dtype=np.float16))
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        opt_off.predict(np.array([0.6, 0.4]), fallback_preds=np.array([99, -5], dtype=np.int64))

    opt3_off = w3h.CausalThreeClassMacroF1Optimizer3H(w3h.ThreeClassMacroF1Config3H(enabled=False))
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        opt3_off.predict(
            np.array([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]]),
            fallback_preds=np.array([99, 0], dtype=np.int64),
        )
    # M16 (Neon) kill: 3-class Stage-1 FP warm-start improves Macro-F1 on imbalanced probs
    rng3 = np.random.default_rng(1303)
    p3_im = rng3.dirichlet([0.6, 4.0, 0.6], size=120)
    y3_im = np.array([rng3.choice(3, p=row) for row in p3_im], dtype=np.int64)
    od3 = np.arange(17200, 17320, dtype=np.int64)
    opt3_on = w3h.CausalThreeClassMacroF1Optimizer3H(w3h.ThreeClassMacroF1Config3H())
    r3 = opt3_on.fit(p3_im, y3_im, origin_days=od3, mat_days=od3 + 2)
    assert r3.val_macro_f1_optimized >= r3.val_macro_f1_argmax

    # Multiclass calibrator: origin_days seal (M14), peek guard (M17), OFF validation (M20)
    mc_cal = w3h.CausalMulticlassTemperatureCalibrator3H(w3h.MulticlassCalibrationConfig3H())
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        mc_cal.fit(p3_im, y3_im, origin_days=od3[:2], mat_days=(od3 + 2)[:2], from_probs=True)
    mc_cal.fit(p3_im, y3_im, origin_days=od3, mat_days=od3 + 2, from_probs=True)
    with pytest.raises(w3h.Wave3HPrecisionSealError):
        mc_cal.transform(p3_im[:5], from_probs=True, eval_origin_days=od3[:5])
    mc_off = w3h.CausalMulticlassTemperatureCalibrator3H(
        w3h.MulticlassCalibrationConfig3H(enabled=False)
    )
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        mc_off.transform(np.array([[-999.0, float("nan"), 999.0]]), from_probs=True)
    p_off_in = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]], dtype=np.float64)
    assert np.array_equal(mc_off.transform(p_off_in, from_probs=True), p_off_in)

    # Abstention gate OFF validates target_coverage
    ab_off = w3h.CausalEpistemicAbstentionGate3H(w3h.EpistemicAbstentionConfig3H(enabled=False))
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        ab_off.select_mask(np.array([0.6, 0.4]), np.array([0.1, 0.1]), target_coverage=float("nan"))

    # 5. auto_causal embargo enforcement + M19 inner-fit overfit rejection + M17 beta a,b >= 0
    rng_ac = np.random.default_rng(1305)
    od_ac = np.arange(17200, 17260, dtype=np.int64)
    md_ac = od_ac + 2
    p_ac = rng_ac.uniform(0.2, 0.8, size=60)
    y_ac = rng_ac.integers(0, 2, size=60, dtype=np.int64)
    cal_emb = w3h.CausalProbabilityCalibrator3H(
        w3h.CalibrationConfig3H(method="auto_causal", embargo_days=50)
    )
    with pytest.raises(w3h.Wave3HPrecisionSealError, match="INFEASIBLE_AUTO_CAUSAL_EMBARGO"):
        cal_emb.fit(p_ac, y_ac, origin_days=od_ac, mat_days=md_ac)
    # M19 kill: on pure-noise VAL with isotonic overfit, auto_causal must NOT pick isotonic
    od_n = np.arange(17200, 17440, dtype=np.int64)
    p_n = rng_ac.uniform(0.05, 0.95, size=240)
    y_n = rng_ac.integers(0, 2, size=240, dtype=np.int64)
    cal_n = w3h.CausalProbabilityCalibrator3H(
        w3h.CalibrationConfig3H(method="auto_causal", embargo_days=0)
    )
    r_n = cal_n.fit(p_n, y_n, origin_days=od_n, mat_days=od_n + 2)
    assert r_n.inner_selection_scores["isotonic"] > r_n.inner_selection_scores["temperature"]
    # M17 (Neon) kill: beta calibration a >= 0, b >= 0 enforced even on inverted probs
    p_inv = np.linspace(0.05, 0.95, 100)
    y_inv = (p_inv < 0.5).astype(np.int64)
    cal_b = w3h.CausalProbabilityCalibrator3H(w3h.CalibrationConfig3H(method="beta"))
    rb = cal_b.fit(
        p_inv,
        y_inv,
        origin_days=np.arange(17200, 17300, dtype=np.int64),
        mat_days=np.arange(17202, 17302, dtype=np.int64),
    )
    assert rb.beta_a >= 0.0 and rb.beta_b >= 0.0

    # 6. PyTorch MultiHead & Joint Loss: autocast(bfloat16) immunity, NaN-pad 0/112 NaN grads,
    #    shape/bool guards, finite corrupt padding M13 kill, M09..M12 term kills, M18 role tag!
    head = w3h.build_wave3h_calibrated_f1_multihead_torch(d_in=16, family="F1", enabled=True)
    assert getattr(head.head.weight, "_v15_param_role", None) == "ROLE_READOUT_HEAD"  # Kills M18!
    loss_fn = w3h.build_wave3h_f1_error_collapse_loss_torch(
        w3h.Wave3HMultiHeadLossConfig(enabled=True)
    )
    torch.manual_seed(1306)
    h_t = torch.randn(8, 16, dtype=torch.float32)
    h_t[0, :] = float("nan")
    vm_t = torch.tensor([False] + [True] * 7, dtype=torch.bool)
    sc_t = torch.full((8,), 0.02, dtype=torch.float32)
    yc_t = torch.randn(8, dtype=torch.float32) * 0.02
    yc_t[0] = 999.0  # Finite corrupt padding kills M13!
    yd_t = torch.tensor([float("nan"), 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    yt_t = torch.tensor([-1, 0, 1, 2, 1, 0, 2, 1], dtype=torch.long)
    yta_t = torch.tensor([float("nan"), 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out_h = head(h_t, sigma_causal=sc_t, valid_mask=vm_t)
        assert out_h["mu"].dtype == torch.float32
        assert out_h["dir_logit"].dtype == torch.float32
        assert out_h["tri_logits"].dtype == torch.float32
        ld = loss_fn(
            mu=out_h["mu"],
            sigma_pred=out_h["sigma_pred"],
            y_cont=yc_t,
            sigma_causal=sc_t,
            dir_logit=out_h["dir_logit"],
            y_dir=yd_t,
            tri_logits=out_h["tri_logits"],
            y_tri=yt_t,
            tail_logit=out_h["tail_logit"],
            y_tail=yta_t,
            valid_mask=vm_t,
        )
    ld["total_loss"].backward()
    assert torch.isfinite(head.head.weight.grad).all()
    assert torch.isfinite(head.head.bias.grad).all()

    # M13 kill: finite corrupt padded row must have ZERO effect on total_loss!
    yc_t2 = yc_t.clone()
    yc_t2[0] = -12345.0
    ld2 = loss_fn(
        mu=out_h["mu"].detach(),
        sigma_pred=out_h["sigma_pred"].detach(),
        y_cont=yc_t2,
        sigma_causal=sc_t,
        dir_logit=out_h["dir_logit"].detach(),
        y_dir=yd_t,
        tri_logits=out_h["tri_logits"].detach(),
        y_tri=yt_t,
        tail_logit=out_h["tail_logit"].detach(),
        y_tail=yta_t,
        valid_mask=vm_t,
    )
    assert abs(float(ld["total_loss"].item()) - float(ld2["total_loss"].item())) < 1e-7

    # M09..M12 kills: exact additive decomposition of total_loss verifies every term is live!
    cfg_l = loss_fn.config
    expected_tot = (
        cfg_l.w_crps * ld2["crps_loss"]
        + cfg_l.w_vol_huber_mse * ld2["vol_huber_mse_loss"]
        + cfg_l.w_dir_bce * ld2["dir_bce_loss"]
        + cfg_l.w_dir_brier * ld2["dir_brier_loss"]
        + cfg_l.w_dir_soft_f1 * ld2["dir_soft_f1_loss"]
        + cfg_l.w_tri_ce * ld2["tri_ce_loss"]
        + cfg_l.w_tri_macro_soft_f1 * ld2["tri_macro_soft_f1_loss"]
        + cfg_l.w_tail_bce * ld2["tail_bce_loss"]
        + cfg_l.w_tail_focal_tversky * ld2["tail_focal_tversky_loss"]
    )
    assert float(ld2["crps_loss"].item()) > 0.0
    assert float(ld2["dir_soft_f1_loss"].item()) > 0.0
    assert float(ld2["tri_ce_loss"].item()) > 0.0
    assert float(ld2["tail_focal_tversky_loss"].item()) > 0.0
    assert abs(float(ld2["total_loss"].item()) - float(expected_tot.item())) < 1e-6

    # Shape broadcast & OFF #1934 checks
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        loss_fn(
            mu=torch.zeros(8, 1),
            sigma_pred=sc_t,
            y_cont=yc_t,
            sigma_causal=sc_t,
        )
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        loss_fn(
            mu=torch.zeros(8),
            sigma_pred=sc_t,
            y_cont=yc_t,
            sigma_causal=sc_t,
            valid_mask=torch.ones(8, dtype=torch.float32),
        )
    head_off = w3h.build_wave3h_calibrated_f1_multihead_torch(d_in=16, family="F1", enabled=False)
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        head_off(torch.zeros(4, 16), sigma_causal=torch.ones(4, dtype=torch.float16))
    loss_off = w3h.build_wave3h_f1_error_collapse_loss_torch(
        w3h.Wave3HMultiHeadLossConfig(enabled=False)
    )
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        loss_off(
            mu=torch.zeros(4),
            sigma_pred=torch.ones(4),
            y_cont=torch.zeros(4),
            sigma_causal=torch.ones(4),
            dir_logit=torch.zeros(4, dtype=torch.float16),
        )


def test_14_r3_neon_carbon_delta_closures_and_mutant_kills() -> None:
    """Close Neon/Carbon #1594/#1597 P1s & kill Reserve L486 + head L2743/L2766 mutants."""
    import torch

    # 1. All-negative threshold with max(p) == 1.0 MUST abstain at nextafter(1.0, 2.0) (0 FPs!)
    p_allneg = np.array([0.1, 0.5, 0.9, 1.0], dtype=np.float64)
    y_allneg = np.array([0, 0, 0, 0], dtype=np.int64)
    res_an = w3h.sweep_exact_binary_oof_threshold_fp64(p_allneg, y_allneg, objective="f_beta")
    assert res_an["tau_star"] == float(np.nextafter(1.0, 2.0))
    assert not bool(np.any(p_allneg >= res_an["tau_star"]))

    # 2. auto_causal with infeasible embargo_days=95 on 100d span MUST fail closed!
    od = np.arange(15000, 15100, dtype=np.int64)
    md = od + 1
    rng = np.random.default_rng(77)
    p100 = rng.uniform(0.1, 0.9, size=100)
    y100 = (rng.uniform(0.0, 1.0, size=100) < p100).astype(np.int64)
    cal = w3h.CausalProbabilityCalibrator3H(
        w3h.CalibrationConfig3H(method="auto_causal", embargo_days=95)
    )
    with pytest.raises(w3h.Wave3HPrecisionSealError, match="INFEASIBLE_AUTO_CAUSAL_EMBARGO"):
        cal.fit(p100, y100, origin_days=od, mat_days=md)

    # 3. Kill L486 Reserve mutant on _validate_single_mode_a_day (via config.max_allowed_day)
    with pytest.raises(w3h.Wave3HPrecisionSealError, match="RESERVE_SEAL_BREACH"):
        w3h.BinaryF1ThresholdConfig3H(max_allowed_day=13500).validate()

    # 4. Loss enabled=False MUST reject illegal y_tri=-1 on valid_mask=True row!
    loss_off = w3h.build_wave3h_f1_error_collapse_loss_torch(
        w3h.Wave3HMultiHeadLossConfig(enabled=False)
    )
    z4 = torch.zeros(4, dtype=torch.float32)
    o4 = torch.ones(4, dtype=torch.float32)
    with pytest.raises(w3h.Wave3HPrecisionContractError):
        loss_off(
            mu=z4,
            sigma_pred=o4,
            y_cont=z4,
            sigma_causal=o4,
            tri_logits=torch.zeros((4, 3), dtype=torch.float32),
            y_tri=torch.tensor([0, -1, 1, 2], dtype=torch.int64),
            valid_mask=torch.tensor([True, True, True, True], dtype=torch.bool),
        )

    # 5. head.forward rejects bool/float/999 fm8_partition_ids AND kills L2743 autocast + L2766 pad!
    head = w3h.build_wave3h_calibrated_f1_multihead_torch(d_in=8, family="F1", enabled=True)
    h = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    for bad_fm8 in (
        torch.tensor([True, False, True, False], dtype=torch.bool),
        torch.tensor([17.0, 17.0, 17.0, 17.0], dtype=torch.float32),
        torch.tensor([17, 999, 17, 17], dtype=torch.int64),
    ):
        with pytest.raises(w3h.Wave3HPrecisionContractError):
            head(h, fm8_partition_ids=bad_fm8)

    # Kill L2743: ambient autocast(bfloat16) MUST keep exact 0-ULP FP32 output!
    h_ac = torch.randn(4, 8, dtype=torch.float32)
    out_ref = head(h_ac, fm8_partition_ids=torch.tensor([17, 22, 35, -1], dtype=torch.int64))
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out_ac = head(h_ac, fm8_partition_ids=torch.tensor([17, 22, 35, -1], dtype=torch.int64))
    assert out_ac["mu"].dtype == torch.float32
    assert torch.equal(out_ac["mu"].view(torch.int32), out_ref["mu"].view(torch.int32))

    # Kill L2766: fm8_partition_ids == -1 row MUST be masked to 0 input grad even when h is NaN!
    h_pad = torch.randn(4, 8, dtype=torch.float32, requires_grad=True)
    h_in = h_pad.clone()
    h_in[3] = float("nan")
    out_pad = head(h_in, fm8_partition_ids=torch.tensor([17, 17, 17, -1], dtype=torch.int64))
    out_pad["mu"].pow(2).sum().backward()
    assert h_pad.grad is not None and bool(torch.isfinite(h_pad.grad).all())
    assert float(h_pad.grad[3].abs().max().item()) == 0.0


def test_wave3h_f1_precision_window2_continuous_expanding_protocol_mode():
    """Verify Window-2 continuous_expanding in Wave 3H F1 precision & calibration engine."""
    fit_od = np.arange(13150, 13190, dtype=np.int64)
    fit_md = fit_od + 1
    eval_od = np.arange(13200, 13220, dtype=np.int64)

    with pytest.raises(w3h.Wave3HPrecisionSealError):
        w3h.validate_causal_fit_eval_split(fit_od, fit_md, eval_od)

    meta = w3h.validate_causal_fit_eval_split(
        fit_od,
        fit_md,
        eval_od,
        protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING,
    )
    assert meta["fit_max_mat_day"] == 13190 and meta["eval_min_origin_day"] == 13200

    for pm in (w3h.PROTOCOL_MODE_RESERVE_SEALED, w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING):
        for bad in (-16072, 18628, 19723):
            with pytest.raises(w3h.Wave3HPrecisionSealError):
                w3h.validate_mode_a_epochs_strict(np.array([bad], dtype=np.int64), protocol_mode=pm)
        with pytest.raises(w3h.Wave3HPrecisionSealError):
            w3h.validate_causal_fit_eval_split(
                np.array([15005], dtype=np.int64),
                np.array([15000], dtype=np.int64),
                protocol_mode=pm,
            )
    with pytest.raises(w3h.Wave3HPrecisionSealError, match="INVALID_PROTOCOL_MODE"):
        w3h.validate_mode_a_epochs_strict(fit_od, protocol_mode="invalid_mode")

    # End-to-end BinaryF1 optimizer on Window-2 GFC days
    rng = np.random.default_rng(123)
    p_val = rng.uniform(0.1, 0.9, size=40)
    y_val = (p_val > 0.5).astype(np.int64)
    opt = w3h.CausalBinaryF1ThresholdOptimizer3H(
        w3h.BinaryF1ThresholdConfig3H(
            family="F5", protocol_mode=w3h.PROTOCOL_MODE_CONTINUOUS_EXPANDING
        )
    )
    fit_res = opt.fit(p_val, y_val, origin_days=fit_od, mat_days=fit_md)
    assert fit_res.enabled is True
    preds = opt.predict(rng.uniform(0.1, 0.9, size=20), eval_origin_days=eval_od)
    assert preds.shape == (20,)
