#!/usr/bin/env python3
"""Unit & property test suite for `wave3c_reliability_ortho_and_fp.py` (`INV-123..163`)."""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

MOD_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/mars_titan/v15/stats/wave3c_reliability_ortho_and_fp.py"
)


def _load_w3c() -> Any:
    mod_name = "test_w3c_rel_ortho_fp_mod"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(MOD_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {MOD_PATH}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


W3C = _load_w3c()


def test_seals_hygiene_standalone_family_fp32_and_wordwise_bitwise_equal() -> None:
    """Verify seals, `0` bare asserts, `0` top-level `torch`, & wordwise `uint8` equality."""
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Production module has bare asserts at lines {bare_asserts}"

    # Verify zero top-level `import torch` in AST
    top_imports = [
        n
        for n in tree.body
        if isinstance(n, ast.Import | ast.ImportFrom)
        and (
            (isinstance(n, ast.Import) and any(a.name.startswith("torch") for a in n.names))
            or (isinstance(n, ast.ImportFrom) and (n.module or "").startswith("torch"))
        )
    ]
    assert top_imports == [], "Module must NOT import torch at top level"

    # Strict seals: Mode B (>=19723), EVAL (>18627), Reserve (13149..14609) fail closed
    assert W3C.assert_discovery_day_sealed(18627) == 18627
    with pytest.raises(W3C.SealViolationError, match="MODE_B"):
        W3C.assert_discovery_day_sealed(19723)
    with pytest.raises(W3C.SealViolationError, match="DISCOVERY_SEAL"):
        W3C.assert_discovery_day_sealed(18628)
    with pytest.raises(W3C.SealViolationError, match="RESERVE_2006_2009"):
        W3C.assert_discovery_day_sealed(14000)

    # Standalone families (#419) & strict FP32/FP64
    assert W3C.validate_standalone_family("f2") == "F2"
    with pytest.raises(ValueError, match="CROSS_FAMILY_MIXING_FORBIDDEN"):
        W3C.validate_standalone_family("OMNI_5FAM")
    with pytest.raises(TypeError, match="STRICT_FP32_FP64_VIOLATION"):
        W3C.assert_strict_fp32_or_fp64(np.zeros(4, dtype=np.float16))

    # Wordwise uint8 bitwise equality catches signed +0.0 vs -0.0 and 1-ULP flips
    a = np.array([0.0, 1.0, -2.5], dtype=np.float64)
    b = np.array([-0.0, 1.0, -2.5], dtype=np.float64)
    W3C.assert_bitwise_equal(a, a.copy(), label="exact_copy")
    with pytest.raises(W3C.BitwiseParityError):
        W3C.assert_bitwise_equal(a, b, label="signed_zero")
    c = a.copy()
    c[1] = np.nextafter(c[1], 2.0)
    with pytest.raises(W3C.BitwiseParityError):
        W3C.assert_bitwise_equal(a, c, label="one_ulp")


def test_matured_origin_queue_lag2_exact_binding_gap_flush_and_smooth_tanh() -> None:
    """Verify `INV-123`/`INV-159`: `lag >= 2`, exact `t-2` origin binding, `>30d` flush, `tanh`."""
    q = W3C.MaturedOriginQueue(min_maturity_lag_days=2, gap_reset_days=30)

    # Rejects lag < 2 (`O_{t+1}` lookahead!) fail-closed
    with pytest.raises(W3C.CausalityViolationError, match="INV159"):
        q.enqueue(
            origin_day=15000,
            mat_day=15001,
            origin_x0=np.ones(4),
            origin_reg=np.zeros(2),
            matured_y=np.zeros(4),
        )

    # Enqueue day 15000 (matures day 15002) and day 15001 (matures day 15003)
    x0_d0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    reg_d0 = np.array([0.25, -0.5], dtype=np.float64)
    y_d0 = np.array([0.05, -0.02, 5.0, -5.0], dtype=np.float64)
    q.enqueue(
        origin_day=15000,
        mat_day=15002,
        origin_x0=x0_d0,
        origin_reg=reg_d0,
        matured_y=y_d0,
        apply_smooth_tanh=True,
    )
    # Day 15001: NOTHING matured yet!
    assert q.pop_matured(15001) == []
    q.enqueue(
        origin_day=15001,
        mat_day=15003,
        origin_x0=x0_d0 * 10.0,
        origin_reg=reg_d0 * 10.0,
        matured_y=y_d0 * -1.0,
    )
    # Day 15002: ONLY day 15000 pops, bound strictly to `x0_d0` and `reg_d0`!
    popped = q.pop_matured(15002)
    assert len(popped) == 1
    assert popped[0].origin_day == 15000 and popped[0].mat_day == 15002
    W3C.assert_bitwise_equal(popped[0].origin_x0, x0_d0)
    W3C.assert_bitwise_equal(popped[0].origin_reg, reg_d0)
    assert np.all(np.abs(popped[0].matured_y) < 3.0)

    # Cross-era `> 30d` gap (`2005-12-30` -> `2010-01-04`): flushes pending 15001 record cleanly!
    q2 = W3C.MaturedOriginQueue(min_maturity_lag_days=2, gap_reset_days=30)
    q2.enqueue(
        origin_day=13146,
        mat_day=13148,
        origin_x0=x0_d0,
        origin_reg=reg_d0,
        matured_y=y_d0,
    )
    assert len(q2) == 1
    assert q2.pop_matured(14610) == []
    assert len(q2) == 0 and q2.total_flushed_on_gap == 1

    # Smooth tanh `0-ULP` OFF + NaN double-where safety + no ±0.5 rail clipping!
    z_raw = np.array([-4.0, -0.8, 0.8, 4.0, np.nan], dtype=np.float64)
    W3C.assert_bitwise_equal(W3C.smooth_matured_target_tanh(z_raw, enabled=False), z_raw)
    z_sm = W3C.smooth_matured_target_tanh(z_raw, scale=3.0, enabled=True)
    assert np.all(np.isfinite(z_sm)) and z_sm[4] == 0.0
    # Unlike `clamp(-0.5, 0.5)*10`, 0.8 vs 4.0 are cleanly distinguished!
    assert abs(z_sm[2]) < abs(z_sm[3]) < 3.0

    # `W3C-REL-04`: Friday `17144` (2016-12-09) -> Monday `17147` (2016-12-12) is `lag=1`!
    q_wk = W3C.MaturedOriginQueue(min_maturity_lag_days=2, min_maturity_lag_sessions=2)
    with pytest.raises(W3C.CausalityViolationError, match="WEEKEND_LAG"):
        q_wk.enqueue(
            origin_day=17144,
            mat_day=17147,
            origin_x0=x0_d0,
            origin_reg=reg_d0,
            matured_y=y_d0,
        )
    # Explicit trading-session lag < 2 rejected even when calendar span is 4 days!
    with pytest.raises(W3C.CausalityViolationError, match="SESSION_LAG"):
        q_wk.enqueue(
            origin_day=17144,
            mat_day=17148,
            origin_session_idx=10,
            mat_session_idx=11,
            origin_x0=x0_d0,
            origin_reg=reg_d0,
            matured_y=y_d0,
        )
    # Valid Fri `17144` -> Tue `17148` (2 weekdays) stays pending on Mon `17147`, pops Tue `17148`!
    q_wk.enqueue(
        origin_day=17144,
        mat_day=17148,
        origin_x0=x0_d0,
        origin_reg=reg_d0,
        matured_y=y_d0,
    )
    assert q_wk.pop_matured(17147) == []
    pop_tue = q_wk.pop_matured(17148)
    assert len(pop_tue) == 1 and pop_tue[0].origin_day == 17144 and pop_tue[0].mat_day == 17148


def test_ortho_3l_v1_weighted_gram_hard_soft_calibrator_and_detached_heads() -> None:
    """Verify `ORTHO-3L-V1`: `<1e-14` orthogonality on soft `P`, shrinkage, & `0-XOR` heads."""
    rng = np.random.default_rng(7)
    n, k = 1024, 16
    # Overlapping soft cluster simplex `P in Delta^{K-1}` (where naive `G - M` fails!)
    raw_p = rng.exponential(1.0, size=(n, k))
    p_soft = raw_p / np.sum(raw_p, axis=1, keepdims=True)
    w = rng.uniform(0.2, 3.0, size=(n,))
    y = rng.normal(0.004, 0.02, size=(n,))

    # 0-ULP OFF pass-through
    dec_off = W3C.decompose_3level_weighted_gram_fp64(y, p_soft, weights=w, enabled=False)
    W3C.assert_bitwise_equal(dec_off["v_idio"], y)

    # Soft simplex weighted Gram orthogonalization: `<1e-14` orthogonality & Parseval identity!
    dec = W3C.decompose_3level_weighted_gram_fp64(y, p_soft, weights=w, enabled=True)
    assert dec["orthogonality_max_abs"] < 1e-14
    assert dec["parseval_residual_abs"] < 1e-14
    assert np.max(np.abs(dec["v_mkt"] + dec["v_sec"] + dec["v_idio"] - y)) < 1e-14

    # Hard one-hot cluster membership too
    p_hard = np.zeros((n, k), dtype=np.float64)
    p_hard[np.arange(n), rng.integers(0, k, size=(n,))] = 1.0
    dec_h = W3C.decompose_3level_weighted_gram_fp64(y, p_hard, weights=w, enabled=True)
    assert dec_h["orthogonality_max_abs"] < 1e-14
    assert dec_h["parseval_residual_abs"] < 1e-14

    # Allowlisted MarketModeRidgeSubHead rejects stock-asymmetric / banned columns fail-closed!
    for bad_col in (
        "intraday_10tf_vwap",
        "price_raw_ratio",
        "quantmind_csr_s0",
        "random_stock_col",
    ):
        with pytest.raises(ValueError):
            W3C.MarketModeRidgeSubHead(feature_names=["cboe_vix", bad_col])
    mm = W3C.MarketModeRidgeSubHead(feature_names=["cboe_vix", "macro_term", "breadth_adv"])
    xm = rng.normal(0.0, 1.0, size=(80, 3))
    ym = 0.002 * xm[:, 0] + rng.normal(0.0, 0.008, size=(80,))
    fit_m = mm.fit(xm, ym, session_days=list(range(17000, 17080)))
    assert fit_m["n_sessions"] == 80
    assert mm.predict(xm[:5]).shape == (5,)

    # Closed-form `Ortho3LevelCalibrator` shrinks noisy market mean toward `0.0` (`b_mkt in [0,1]`)
    t_cal, n_c, k_c = 60, 64, 8
    p_seq, y_seq, cl_seq = [], [], []
    for _ in range(t_cal):
        pc = rng.exponential(1.0, size=(n_c, k_c))
        pc /= np.sum(pc, axis=1, keepdims=True)
        sec_f = rng.normal(0.0, 0.01, size=(k_c,))
        e_sig = rng.normal(0.0, 0.01, size=(n_c,))
        # Model has noisy uninformative market mean (+0.005 noise) but genuine sector + idio alpha
        pred_t = rng.normal(0.0, 0.005) + 0.8 * (pc @ sec_f) + 1.0 * e_sig
        y_t = 0.0 + 0.4 * (pc @ sec_f) + 0.9 * e_sig + rng.normal(0.0, 0.015, size=(n_c,))
        p_seq.append(pred_t)
        y_seq.append(y_t)
        cl_seq.append(pc)

    cal = W3C.Ortho3LevelCalibrator(enabled=True)
    fm = cal.fit(p_seq, y_seq, cl_seq, session_days=list(range(17160, 17160 + t_cal)))
    assert 0.0 <= fm["b_mkt"] <= 1.0 and fm["b_mkt"] < 0.35
    assert 0.0 <= fm["b_sec"] <= 1.0
    assert 0.5 <= fm["a_idio"] <= 1.5
    assert fm["orthogonality_max_abs"] < 1e-14
    assert fm["beats_raw_identity"] is True
    # 0-ULP OFF pass-through
    cal_off = W3C.Ortho3LevelCalibrator(enabled=False)
    W3C.assert_bitwise_equal(cal_off.transform_session(p_seq[0], cl_seq[0])["y_hat"], p_seq[0])

    # `W3C-REL-05`: scale invariance on `10 bp` noiseless oracle + `w=0` valid preservation
    t_or = 123
    p_10bp, y_10bp, p_1000bp, y_1000bp, cl_or = [], [], [], [], []
    for _ in range(t_or):
        pc = rng.exponential(1.0, size=(32, 6))
        pc /= np.sum(pc, axis=1, keepdims=True)
        vm_o = rng.normal(0.0, 1e-3)
        vs_o = pc @ rng.normal(0.0, 1e-3, size=(6,))
        ve_o = rng.normal(0.0, 1e-3, size=(32,))
        pr = vm_o + vs_o + ve_o
        dec_o = W3C.decompose_3level_weighted_gram_fp64(pr, pc, enabled=True)
        yt_o = 1.0 * dec_o["v_mkt"] + 1.0 * dec_o["v_sec"] + 1.5 * dec_o["v_idio"]
        p_10bp.append(pr)
        y_10bp.append(yt_o)
        p_1000bp.append(pr * 100.0)
        y_1000bp.append(yt_o * 100.0)
        cl_or.append(pc)
    cal_10 = W3C.Ortho3LevelCalibrator(enabled=True)
    cal_1000 = W3C.Ortho3LevelCalibrator(enabled=True)
    fm_10 = cal_10.fit(p_10bp, y_10bp, cl_or)
    fm_1000 = cal_1000.fit(p_1000bp, y_1000bp, cl_or)
    assert abs(fm_10["b_mkt"] - fm_1000["b_mkt"]) < 1e-12
    assert abs(fm_10["b_sec"] - fm_1000["b_sec"]) < 1e-12
    assert abs(fm_10["a_idio"] - fm_1000["a_idio"]) < 1e-12
    assert fm_10["b_mkt"] > 0.10 and fm_10["b_sec"] > 0.65 and fm_10["a_idio"] > 1.15
    # Zero-weight valid asset (`weights_t[0] = 0.0`, `p_in[0] = 0.05`) MUST NOT be overwritten to 0!
    p_zw = p_10bp[0].copy()
    p_zw[0] = 0.05
    w_zw = np.ones_like(p_zw)
    w_zw[0] = 0.0
    out_zw = cal_10.transform_session(p_zw, cl_or[0], weights_t=w_zw)
    assert abs(float(out_zw["y_hat"][0])) > 0.04

    # Detached `stop_gradient(H)` heads (`T2-AUD-04` + `W3C-REL-08` FP64 cast): `h.grad is None`!
    import torch  # noqa: PLC0415

    heads = W3C.build_detached_rank_direction_heads(hidden_dim=16, enabled=True)
    h = torch.randn(32, 16, dtype=torch.float32, requires_grad=True)
    yt = torch.randn(32, dtype=torch.float32)
    out_h = heads(h)
    assert bool((out_h["direction_prob"] > 0.0).all() and (out_h["direction_prob"] < 1.0).all())
    # FP64 hidden input cleanly casts to head weight dtype without matmul error (`W3C-REL-08`)
    h64 = torch.randn(16, 16, dtype=torch.float64, requires_grad=True)
    out_h64 = heads(h64)
    assert out_h64["rank_score"].shape == (16,) and out_h64["rank_score"].dtype == torch.float32
    loss_h64 = heads.compute_loss(h64, torch.randn(16, dtype=torch.float64))
    loss_h64.backward()
    assert h64.grad is None
    heads.zero_grad()
    loss_h = heads.compute_loss(h, yt)
    loss_h.backward()
    assert h.grad is None, "Detached heads MUST NEVER leak gradients back into trunk H!"
    assert (
        heads.rank_head.weight.grad is not None
        and float(heads.rank_head.weight.grad.abs().sum()) > 0
    )
    assert (
        heads.direction_head.weight.grad is not None
        and float(heads.direction_head.weight.grad.abs().sum()) > 0
    )


def test_fp_cal_v2_jeffreys_right_censored_sharp_manski_0xor_and_thm9() -> None:
    """Verify `FP-CAL-V2`: Jeffreys init, `RIGHT_CENSORED`, sharp Manski, `0-XOR` A, & `Thm 9`."""
    import torch  # noqa: PLC0415

    rng = np.random.default_rng(17)
    t_len, n_a = 40, 32
    days = np.arange(16000, 16000 + t_len, dtype=np.int64)
    op = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_len, n_a)), axis=0))
    hi = op * (1.0 + np.abs(rng.normal(0.012, 0.014, size=(t_len, n_a))))
    lo = op * (1.0 - np.abs(rng.normal(0.012, 0.014, size=(t_len, n_a))))
    act = np.ones((t_len, n_a), dtype=bool)
    trd = np.ones((t_len, n_a), dtype=bool)
    sig = np.full((t_len, n_a), 0.015, dtype=np.float64)
    # Force an explicit RIGHT_CENSORED cell: day 5 asset 0 survives step 0, but O_{t+2} untraded!
    hi[6, 0] = op[6, 0] * 1.005
    lo[6, 0] = op[6, 0] * 0.995
    trd[7, 0] = False
    # Force an explicit AMBIGUOUS cell: day 8 asset 1 touches BOTH upper and lower barriers!
    hi[9, 1] = op[9, 1] * 1.15
    lo[9, 1] = op[9, 1] * 0.85

    lbls = W3C.build_h_o2o_2step_fp_labels_v2(op, hi, lo, act, sig, days, traded_mask=trd)
    assert int(lbls["fp_outcome"][5, 0]) == W3C.FP_OUTCOME_RIGHT_CENSORED
    assert int(lbls["fp_hit_step"][5, 0]) == 0 and bool(lbls["fp_valid"][5, 0]) is True
    assert int(lbls["fp_outcome"][8, 1]) == W3C.FP_OUTCOME_AMBIGUOUS

    # Mature-train Jeffreys step bias init -> Step-0 beats uniform Brier3 & NLL immediately!
    prior = W3C.compute_jeffreys_step_prior_biases_fp64(
        lbls["fp_outcome"],
        lbls["fp_hit_step"],
        lbls["fp_valid"],
        fp_mat_day=lbls["fp_mat_day"],
        actual_train_end_day=int(days[-1]),
    )
    fp_head = W3C.build_channel_b_first_passage_v2(
        dim_b=6,
        prior_biases_fp64=prior["biases_fp64"],
        hidden_dim=16,
        num_steps=2,
        include_mu_a_snr=True,
        include_vol_clock_2=True,
    )
    n_ev = int(np.sum(lbls["fp_valid"]))
    xb = torch.randn(n_ev, 6, dtype=torch.float32)
    vc = torch.zeros(n_ev, 2, dtype=torch.float32)
    mu_a = torch.randn(n_ev, dtype=torch.float32, requires_grad=True)
    sig_t = torch.full((n_ev,), 0.02, dtype=torch.float32)
    mu_a_before = mu_a.detach().clone()

    out_fp = fp_head(xb, vol_clock_2=vc, mu_a=mu_a, sigma_dds=sig_t)
    # Zero-init final residual + Jeffreys bias -> exact step-0 probabilities!
    u0_exp, d0_exp, s0_exp = prior["step_probs_fp64"][0]
    assert abs(float(out_fp["p_up_steps"][0, 0].detach().item()) - u0_exp) < 1e-6
    assert abs(float(out_fp["p_down_steps"][0, 0].detach().item()) - d0_exp) < 1e-6

    # Censored NLL includes RIGHT_CENSORED (-log s_0) AND keeps `mu_a.grad is None` (`0-XOR` A!)
    oc_t = torch.tensor(lbls["fp_outcome"][lbls["fp_valid"]], dtype=torch.int64)
    hs_t = torch.tensor(lbls["fp_hit_step"][lbls["fp_valid"]], dtype=torch.int64)
    nll = fp_head.compute_censored_nll_v2(
        xb, oc_t, hs_t, vol_clock_2=vc, mu_a=mu_a, sigma_dds=sig_t
    )
    nll_val = float(nll.detach().item())
    assert math.isfinite(nll_val) and nll_val < 1.55  # beats uniform 1.6059 at Step 0!
    nll.backward()
    assert mu_a.grad is None, "FirstPassage V2 MUST NOT backprop into Channel A `mu_a`!"
    W3C.assert_bitwise_equal(mu_a.detach(), mu_a_before, label="fp_v2_mu_a_0xor")

    # Verify exact RIGHT_CENSORED contribution equals `-log s_0`
    c_only = torch.tensor([W3C.FP_OUTCOME_RIGHT_CENSORED], dtype=torch.int64)
    h_only = torch.tensor([0], dtype=torch.int64)
    nll_c = fp_head.compute_censored_nll_v2(xb[:1], c_only, h_only, vol_clock_2=vc[:1])
    assert abs(float(nll_c.detach().item()) - (-math.log(s0_exp))) < 1e-6

    # Sharp 6-outcome Manski bounds + unified denominator audit
    eta_tbl = W3C.EmpiricalVolStratumEtaTable(n_bins=4)
    ck_2 = W3C.compute_fp_vol_clock_features(sig * 1.1, sig * 0.6, sig)
    eta_tbl.fit(
        ck_2[..., 0],
        lbls["fp_outcome"],
        lbls["fp_hit_step"],
        lbls["fp_valid"],
        fp_mat_day=lbls["fp_mat_day"],
        actual_train_end_day=int(days[-1]),
    )
    eta_vals = eta_tbl.lookup(ck_2[..., 0][lbls["fp_valid"]])
    pu_np = out_fp["p_up_steps"].detach().numpy()
    pd_np = out_fp["p_down_steps"].detach().numpy()
    ps_np = out_fp["p_surv_terminal"].detach().numpy()
    manski = W3C.compute_sharp_6outcome_manski_adverse_bounds(pu_np, pd_np, ps_np, eta=eta_vals)
    tot6 = (
        manski["p_u0_only"]
        + manski["p_d0_only"]
        + manski["p_amb"]
        + manski["p_u_rest"]
        + manski["p_d_rest"]
        + manski["p_surv"]
    )
    assert np.max(np.abs(tot6 - 1.0)) < 1e-13
    assert np.max(np.abs(manski["interval_width"] - eta_vals * (pu_np[:, 0] + pd_np[:, 0]))) < 1e-13

    ev_fp = W3C.evaluate_first_passage_metrics_v2(
        pu_np,
        pd_np,
        ps_np,
        lbls["fp_outcome"][lbls["fp_valid"]],
        lbls["fp_hit_step"][lbls["fp_valid"]],
        np.ones(n_ev, dtype=bool),
        eta=eta_vals,
    )
    assert ev_fp["n_right_censored"] >= 1 and ev_fp["n_ambiguous"] >= 1
    assert ev_fp["brier3_sum_lo"] <= ev_fp["brier3_sum_hi"] + 1e-15
    assert abs(ev_fp["brier3_half_lo"] - 0.5 * ev_fp["brier3_sum_lo"]) < 1e-15
    # Exact unified definitive denominator: components sum identically to `brier3_definitive_sum`!
    comp_sum = (
        ev_fp["brier_surv_definitive"]
        + ev_fp["brier_up_definitive"]
        + ev_fp["brier_down_definitive"]
    )
    assert abs(comp_sum - ev_fp["brier3_definitive_sum"]) < 1e-15

    # `Thm 9` exact `L1 = 2*delta` cross-head coherence projection + idempotence + 0-ULP OFF
    pu_t9 = np.array([0.10, 0.25], dtype=np.float64)
    pd_t9 = np.array([0.10, 0.25], dtype=np.float64)
    ps_t9 = np.array([0.80, 0.50], dtype=np.float64)
    pi_in = np.array([0.65, 0.70], dtype=np.float64)  # row 0 violates by delta = 0.15, row 1 clean
    diag_t9 = W3C.project_fp_quantile_coherence_thm9(
        pu_t9, pd_t9, ps_t9, pi_inside_barrier=pi_in, apply_projection=False
    )
    W3C.assert_bitwise_equal(diag_t9["p_surv"], ps_t9)
    assert diag_t9["n_violations"] == 1 and abs(diag_t9["max_violation"] - 0.15) < 1e-15
    proj_t9 = W3C.project_fp_quantile_coherence_thm9(
        pu_t9, pd_t9, ps_t9, pi_inside_barrier=pi_in, apply_projection=True
    )
    assert proj_t9["max_l1_minus_2delta"] < 1e-14
    assert np.all(proj_t9["p_surv"] <= pi_in + 1e-15)
    assert np.max(np.abs(proj_t9["p_up"] + proj_t9["p_down"] + proj_t9["p_surv"] - 1.0)) < 1e-15
    # Idempotence
    proj_twice = W3C.project_fp_quantile_coherence_thm9(
        proj_t9["p_up"],
        proj_t9["p_down"],
        proj_t9["p_surv"],
        pi_inside_barrier=pi_in,
        apply_projection=True,
    )
    assert proj_twice["n_violations"] == 0

    # `W3C-REL-03`: full 3-component `Thm 9` catches `v_U > pi_U` breach (`s0=0.80`) & log barrier!
    # Counterexample: s0=0.80, v=(0.40, 0.00, 0.40), pi=(0.10, 0.10, 0.80) -> v'=(0.10, 0.06, 0.64)
    ce_diag = W3C.project_fp_quantile_coherence_thm9(
        np.array([0.40]),
        np.array([0.00]),
        np.array([0.40]),
        pi_upper=np.array([0.10]),
        pi_down=np.array([0.10]),
        pi_inside_barrier=np.array([0.80]),
        apply_projection=False,
    )
    assert ce_diag["n_violations"] == 1 and abs(ce_diag["max_violation"] - 0.30) < 1e-14
    ce_proj = W3C.project_fp_quantile_coherence_thm9(
        np.array([0.40]),
        np.array([0.00]),
        np.array([0.40]),
        pi_upper=np.array([0.10]),
        pi_down=np.array([0.10]),
        pi_inside_barrier=np.array([0.80]),
        apply_projection=True,
    )
    assert abs(float(ce_proj["p_up"][0]) - 0.10) < 1e-14
    assert abs(float(ce_proj["p_down"][0]) - 0.06) < 1e-14
    assert abs(float(ce_proj["p_surv"][0]) - 0.64) < 1e-14
    assert ce_proj["max_l1_minus_2delta"] < 1e-14
    # Log-barrier alignment (`expm1(±b)`) & continuous tail extrapolation on quantiles_9
    z9_t = np.asarray(W3C.GAUSSIAN_Z_9, dtype=np.float64)[None, :]
    q9_b = 0.05 * z9_t
    pi_u_l, pi_d_l, pi_i_l = W3C._interp_terminal_cdf_3regions(
        q9_b, np.array([0.10]), barrier_convention="log"
    )
    assert abs(float(pi_u_l[0] + pi_d_l[0] + pi_i_l[0]) - 1.0) < 1e-14
    # Asymmetric log barriers (`expm1(0.10)=+0.10517`, `expm1(-0.10)=-0.09516`) -> `pi_d > pi_u`!
    assert float(pi_d_l[0]) > float(pi_u_l[0])


def test_chb_cal_v2_crps_two_slope_guard_seal04_lag2_conformal_fz0_and_aurc() -> None:
    """Verify `CHB-CAL-V2`: `crps_issued`, `T58-NEON-01` guard, `SEAL-04`, `FZ0`, & `AURC`."""
    rng = np.random.default_rng(29)
    n_obs = 400
    z9 = np.asarray(W3C.GAUSSIAN_Z_9, dtype=np.float64)[None, :]
    mu = np.zeros((n_obs,), dtype=np.float64)
    sig = np.full((n_obs,), 0.02, dtype=np.float64)
    q_norm = mu[:, None] + sig[:, None] * z9

    # 1) Unified exact continuous piecewise-linear `crps_issued` vs Gaussian bridge (`W3C-REL-01`)
    n_mc = 50_000
    y_std = rng.normal(0.0, 1.0, size=(n_mc,))
    q_std = np.broadcast_to(z9, (n_mc, 9)).copy()
    c_std = W3C.compute_crps_issued_9q_fp64(y_std, q_std)
    g_std = W3C.compute_crps_gaussian_exact_fp64(y_std, np.zeros(n_mc), np.ones(n_mc))
    assert c_std["crps_mode"] == "quantiles_9_issued"
    assert c_std["crps_integration"] == "piecewise_linear_exact"
    assert g_std["crps_mode"] == "gaussian_exact_legacy_bridge"
    # Continuous piecewise-linear CRPS matches exact Gaussian `1/sqrt(pi) = 0.5642` within < 1.5%!
    assert (
        abs(c_std["crps_issued"] - g_std["crps_gaussian_exact"]) / g_std["crps_gaussian_exact"]
        < 0.015
    )

    # Exact `0.00 bps` continuous mean preservation `int_0^1 Q'(u) du == int_0^1 Q_0(u) du`!
    w_pl = W3C.compute_piecewise_linear_mean_weights_fp64(W3C.QUANTILE_LEVELS_9)
    assert abs(float(np.sum(w_pl)) - 1.0) < 1e-15
    res_mp = W3C.apply_guarded_two_slope_warp_fp64(
        q_norm[:10], mu[:10], a_slope=2.0, b_slope=0.7, enabled=True
    )
    assert res_mp["admitted"] is True
    assert float(np.max(np.abs((res_mp["quantiles_9"] - q_norm[:10]) @ w_pl))) < 1e-15

    # 2) `T58-NEON-01` Guard rejects Two-Slope median inversion on crash location-biased residuals!
    y_crash = rng.normal(-0.551 * 0.02, 1.374 * 0.02, size=(n_obs,))
    res_warp = W3C.apply_guarded_two_slope_warp_fp64(
        q_norm, mu, a_slope=2.02464, b_slope=0.72337, cal_y=y_crash, enabled=True
    )
    assert res_warp["admitted"] is False
    assert res_warp["reason"] == "T58_NEON_01_MEDIAN_INVERSION_OR_CRPS_REGRESSION"
    W3C.assert_bitwise_equal(res_warp["quantiles_9"], q_norm)

    # Support-floor breach rejection (`Q'(0.01) = -1.0665 < -1.0` after exact mean shift!)
    q_high_vol = mu[:, None] + 0.20 * z9
    res_floor = W3C.apply_guarded_two_slope_warp_fp64(
        q_high_vol, mu, a_slope=3.0, b_slope=0.5, enabled=True
    )
    assert (
        res_floor["admitted"] is False and res_floor["reason"] == "T58_NEON_01_SUPPORT_FLOOR_BREACH"
    )

    # 3) PAVA monotone projection eliminates crossings, satisfies KKT & pinball dominance
    q_cross = np.array([[0.05, -0.02, 0.01, -0.01, 0.02, 0.00, 0.03, 0.01, 0.04]], dtype=np.float64)
    q_mono = W3C.pava_project_quantiles_2d(q_cross)
    assert np.all(np.diff(q_mono, axis=1) >= -1e-15)
    taus = np.asarray(W3C.QUANTILE_LEVELS_9, dtype=np.float64)
    assert float(np.dot(q_cross[0] - q_mono[0], taus)) <= 1e-12
    for y_probe in (-0.10, 0.0, 0.015, 0.10):
        u_vec = (y_probe < q_mono[0]).astype(np.float64) - taus
        assert float(np.dot(q_cross[0] - q_mono[0], u_vec)) >= -1e-12
        e_cross = y_probe - q_cross[0]
        e_mono = y_probe - q_mono[0]
        pb_cross = float(np.sum(np.maximum(taus * e_cross, (taus - 1.0) * e_cross)))
        pb_mono = float(np.sum(np.maximum(taus * e_mono, (taus - 1.0) * e_mono)))
        assert pb_mono <= pb_cross + 1e-15

    # 4) `SEAL-04` Bit-Exact Core Isolation in `OnlineLag2QuantileConformalV2` (`T3-AUD-05`)!
    tr_core_only = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10, enabled=True)
    tr_core_tail = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10, enabled=True)
    realized_core: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    realized_both: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_c, n_t = 16, 48
    aids_c = np.arange(1, n_c + 1, dtype=np.int64)
    aids_t = np.arange(1001, 1001 + n_t, dtype=np.int64)
    aids_all = np.concatenate([aids_c, aids_t])
    g_c = aids_c % 4
    g_t = aids_t % 4
    g_all = np.concatenate([g_c, g_t])
    is_core_c = np.ones(n_c, dtype=bool)
    is_core_all = np.concatenate([np.ones(n_c, dtype=bool), np.zeros(n_t, dtype=bool)])

    # Real Mon–Fri weekday trading calendar for lag-2 conformal + `W3C-REL-04` weekend/monotonicity
    wd_days = [d for d in range(17550, 17590) if ((d + 3) % 7) < 5]
    for step in range(12):
        day = wd_days[step]
        mat_d = wd_days[step + 2]
        tr_core_only.update_matured(cur_day=day, realized_by_origin_day=realized_core)
        tr_core_tail.update_matured(cur_day=day, realized_by_origin_day=realized_both)
        q_c0 = 0.02 * z9.repeat(n_c, axis=0)
        q_t0 = 0.03 * z9.repeat(n_t, axis=0)
        out_a = tr_core_only.issue_and_register(
            cur_day=day,
            mat_day=mat_d,
            q_base_9=q_c0,
            mu_a=np.zeros(n_c),
            scale_s=np.full(n_c, 0.02),
            asset_ids=aids_c,
            is_core=is_core_c,
            group_ids=g_c,
        )
        out_b = tr_core_tail.issue_and_register(
            cur_day=day,
            mat_day=mat_d,
            q_base_9=np.vstack([q_c0, q_t0]),
            mu_a=np.zeros(n_c + n_t),
            scale_s=np.concatenate([np.full(n_c, 0.02), np.full(n_t, 0.03)]),
            asset_ids=aids_all,
            is_core=is_core_all,
            group_ids=g_all,
        )
        # SEAL-04: Adding 48 extreme-crash Tail stocks changes Core quantiles by LITERAL 0 BYTES!
        W3C.assert_bitwise_equal(
            out_a["quantiles_9"], out_b["quantiles_9"][:n_c], label=f"seal04_d{step}"
        )
        W3C.assert_bitwise_equal(tr_core_only.b_core, tr_core_tail.b_core, label=f"b_core_d{step}")
        yc = rng.normal(-0.005, 0.025, size=(n_c,))
        yt_crash = rng.normal(-0.15, 0.05, size=(n_t,))  # massive tail crash!
        realized_core[day] = (aids_c, yc)
        realized_both[day] = (aids_all, np.concatenate([yc, yt_crash]))

    assert tr_core_tail.n_updates_core >= 8 and tr_core_tail.n_updates_tail >= 8
    assert float(np.max(np.abs(tr_core_tail.delta_b_tail))) > 1e-4

    # `W3C-REL-04`: Conformal rejects Fri->Mon `lag=1` & non-monotonic `cur_day` in `update_matured`
    tr_chk = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10, enabled=True)
    with pytest.raises(W3C.CausalityViolationError, match="WEEKEND_LAG"):
        tr_chk.issue_and_register(
            cur_day=17144,
            mat_day=17147,
            q_base_9=0.02 * z9.repeat(2, axis=0),
            mu_a=np.zeros(2),
            scale_s=np.full(2, 0.02),
            asset_ids=np.array([1, 2]),
            is_core=np.array([True, True]),
        )
    with pytest.raises(W3C.CausalityViolationError, match="NON_MONOTONIC"):
        tr_core_only.update_matured(cur_day=wd_days[0], realized_by_origin_day=realized_core)

    # 5) Fissler–Ziegel `FZ0` strictly minimized at true Gaussian `(VaR_05, ES_05)` + `Z_2 ≈ 0`
    n_fz = 20_000
    y_g = rng.normal(0.0, 0.02, size=(n_fz,))
    v_true = np.full(n_fz, -1.6448536269514722 * 0.02)
    es_true = np.full(
        n_fz, -(W3C.INV_SQRT_2PI * math.exp(-0.5 * 1.6448536269514722**2) / 0.05) * 0.02
    )
    fz_true = W3C.compute_fissler_ziegel_fz0_fp64(y_g, v_true, es_true, alpha=0.05)
    fz_bad = W3C.compute_fissler_ziegel_fz0_fp64(y_g, v_true * 0.6, es_true * 0.6, alpha=0.05)
    assert fz_true["fz0_mean"] < fz_bad["fz0_mean"]
    assert abs(fz_true["acerbi_szekely_z2"]) < 0.08
    assert fz_bad["acerbi_szekely_z2"] < -0.30  # underestimated tail risk -> strictly negative Z_2
    # `W3C-REL-08`: FZ0 exposes `n_non_negative_es_dropped` & `n_es_gt_var` diagnostics
    es_mix = es_true[:20].copy()
    es_mix[0] = 0.01  # non-negative ES dropped
    es_mix[1] = v_true[1] + 0.01  # ES > VaR inversion
    fz_diag = W3C.compute_fissler_ziegel_fz0_fp64(y_g[:20], v_true[:20], es_mix, alpha=0.05)
    assert fz_diag["n_non_negative_es_dropped"] == 1 and fz_diag["n_es_gt_var"] == 1

    # 6) Proper-loss `AURC / E-AURC / AUGRC` + vol-conditioned control + `W3C-REL-08` tie invariance
    n_sel = 600
    vol_a = rng.uniform(0.01, 0.05, size=(n_sel,))
    epi_u = rng.uniform(0.0, 1.0, size=(n_sel,))
    # Proper loss increases strictly with epistemic uncertainty WITHIN every volatility stratum!
    p_loss = 0.2 * vol_a + 1.5 * (epi_u**2) + rng.normal(0.0, 0.05, size=(n_sel,))
    p_loss = np.maximum(p_loss, 0.0)
    aurc_res = W3C.evaluate_selective_prediction_aurc_v2(p_loss, epi_u, aleatoric_vol=vol_a)
    assert aurc_res["strict_proper_loss_monotone"] is True
    assert aurc_res["aurc"] < aurc_res["full_coverage_risk"]
    assert aurc_res["vol_conditioned_control"]["epistemic_beats_vol_only_aurc"] is True
    assert aurc_res["vol_conditioned_control"]["within_vol_strata_positive"] is True
    # Constant `u` cannot inherit input-order monotonicity (`W3C-REL-08`)!
    l_sorted = np.linspace(0.01, 1.0, 100)
    aurc_const_asc = W3C.evaluate_selective_prediction_aurc_v2(l_sorted, np.zeros(100))
    aurc_const_desc = W3C.evaluate_selective_prediction_aurc_v2(l_sorted[::-1], np.zeros(100))
    assert abs(aurc_const_asc["aurc"] - aurc_const_asc["full_coverage_risk"]) < 1e-13
    assert abs(aurc_const_asc["aurc"] - aurc_const_desc["aurc"]) < 1e-13
    assert aurc_const_asc["strict_proper_loss_monotone"] is False
    # Anti-cheating lock rejects sub-floor coverage grid
    with pytest.raises(ValueError, match="ANTI_CHEAT"):
        W3C.evaluate_selective_prediction_aurc_v2(p_loss, epi_u, coverage_grid=(0.01, 0.5, 1.0))


def test_3clock_dm_im_selector_dual_honest_dsr_embargoed_cscv_and_h_o2o_cal_rl() -> None:
    """Verify 3-clock DM/IM selector, dual `DSR` (`T3-AUD-01`), CSCV, & `H_O2O` `cal_rl`."""
    rng = np.random.default_rng(43)
    t_cal = 120
    cal_days = list(range(17160, 17160 + t_cal))
    base = rng.uniform(0.5, 1.5, size=(t_cal,))

    # Distinct genuine optimal epochs per clock: A -> ep8, B_dist -> ep3, B_fp -> ep2!
    loss_a = {
        1: base + 0.06,
        2: base + 0.04,
        3: base + 0.02,
        8: base + 0.00 + rng.normal(0.0, 0.003, size=(t_cal,)),
    }
    loss_bd = {
        1: base + 0.05,
        2: base + 0.03,
        3: base + 0.00 + rng.normal(0.0, 0.003, size=(t_cal,)),
        8: base + 0.02,
    }
    loss_fp = {
        1: base + 0.04,
        2: base + 0.00 + rng.normal(0.0, 0.003, size=(t_cal,)),
        3: base + 0.01,
        8: base + 0.03,
    }
    sel = W3C.select_decoupled_3clock_epochs_causal(
        cal_days=cal_days,
        loss_a_by_epoch=loss_a,
        loss_b_dist_by_epoch=loss_bd,
        loss_b_fp_by_epoch=loss_fp,
        cal_max_allowed_day=17335,
    )
    assert sel["epoch_A"] == 8 and sel["epoch_B_dist"] == 3 and sel["epoch_B_fp"] == 2
    # `W3C-REL-06`: conservative `max(SE_{L=5}, SE_{L=10})` HAC & strict length match + NaN safety!
    cmp0 = next(iter(sel["clock_A"]["paired_comparisons"].values()))
    assert abs(cmp0["se_hac"] - max(cmp0["se_hac_l5"], cmp0["se_hac_l10"])) < 1e-15
    with pytest.raises(W3C.SealViolationError):
        W3C.select_decoupled_3clock_epochs_causal(
            cal_days=[17500],
            loss_a_by_epoch={1: np.array([1.0])},
            loss_b_dist_by_epoch={1: np.array([1.0])},
            loss_b_fp_by_epoch={1: np.array([1.0])},
            cal_max_allowed_day=17335,
        )
    # Rejects length mismatch (`len(cal_days) != len(loss)`) so DEV losses cannot sneak past seal!
    with pytest.raises(ValueError, match="CAL_DAYS_LENGTH_MISMATCH"):
        W3C.select_decoupled_3clock_epochs_causal(
            cal_days=cal_days[:24],
            loss_a_by_epoch=loss_a,
            loss_b_dist_by_epoch=loss_bd,
            loss_b_fp_by_epoch=loss_fp,
            cal_max_allowed_day=17335,
        )
    # Single-epoch NaN on an evaluable day fails closed (`T03-R04`), while explicit `eligible_mask`
    # excluding day 0 selects cleanly across all remaining eligible sessions!
    loss_a_nan = {k_e: v.copy() for k_e, v in loss_a.items()}
    loss_a_nan[8][0] = np.nan
    with pytest.raises(ValueError, match="MISSING_ELIGIBLE_CAL_LOSS"):
        W3C.select_decoupled_3clock_epochs_causal(
            cal_days=cal_days,
            loss_a_by_epoch=loss_a_nan,
            loss_b_dist_by_epoch=loss_bd,
            loss_b_fp_by_epoch=loss_fp,
            cal_max_allowed_day=17335,
        )
    elig_cal = np.ones((t_cal,), dtype=bool)
    elig_cal[0] = False
    sel_nan = W3C.select_decoupled_3clock_epochs_causal(
        cal_days=cal_days,
        loss_a_by_epoch=loss_a_nan,
        loss_b_dist_by_epoch=loss_bd,
        loss_b_fp_by_epoch=loss_fp,
        cal_max_allowed_day=17335,
        eligible_mask=elig_cal,
    )
    assert sel_nan["epoch_A"] == 8

    # Dual Honest `DSR` Ledger (`T3-AUD-01` + `W3C-REL-07`): `dsr_global <= dsr_neff <= dsr_reg`!
    eps_r = rng.normal(0.0005, 0.008, size=(756,))
    ret_ar = np.zeros_like(eps_r)
    for t_i in range(1, 756):
        ret_ar[t_i] = 0.15 * ret_ar[t_i - 1] + eps_r[t_i]
    dsr = W3C.evaluate_dual_honest_dsr_ledger(
        ret_ar,
        family="F2",
        n_trials_family_register=1,
        n_eff_corr_within_run=8.0,
        n_trials_global_register=5,
        trial_sharpes_per_period=np.array([0.02, 0.04, 0.06, 0.08, 0.03]),
    )
    assert dsr["lo2002_lrv_ratio"] > 1.0 and dsr["t_eff_lo2002"] < 756.0
    assert abs(dsr["dsr_family_register"] - dsr["psr_vs_zero"]) < 1e-12
    assert dsr["dsr_family_within_run_neff"] < dsr["dsr_family_register"]
    assert dsr["dsr_global"] <= dsr["dsr_family_within_run_neff"] + 1e-15
    if dsr["min_trl_vs_zero_eff_periods"] is not None:
        assert (
            abs(
                dsr["min_trl_vs_zero_raw_calendar_periods"]
                - dsr["min_trl_vs_zero_eff_periods"] * dsr["lo2002_lrv_ratio"]
            )
            < 1e-10
        )

    # `GP-01`-filtered purged & embargoed CSCV (`horizon_bars >= 2, embargo_bars >= 2`)
    cand_r = rng.normal(0.0004, 0.01, size=(240, 6))
    names = [f"c{i}" for i in range(6)]
    with pytest.raises(W3C.CausalityViolationError, match="CSCV_PURGE_EMBARGO"):
        W3C.evaluate_gp01_filtered_embargoed_cscv(
            cand_r,
            candidate_names=names,
            gp01_eligible_mask=[True] * 6,
            horizon_bars=1,
            embargo_bars=0,
        )
    no_elig = W3C.evaluate_gp01_filtered_embargoed_cscv(
        cand_r,
        candidate_names=names,
        gp01_eligible_mask=[False] * 6,
        horizon_bars=2,
        embargo_bars=2,
    )
    assert no_elig["status"] == "NO_ELIGIBLE_GP" and len(no_elig["rejected_candidates"]) == 6

    cscv_ok = W3C.evaluate_gp01_filtered_embargoed_cscv(
        cand_r,
        candidate_names=names,
        gp01_eligible_mask=[True, True, True, True, False, False],
        n_splits_s=8,
        horizon_bars=2,
        embargo_bars=2,
    )
    assert cscv_ok["status"] == "OK" and cscv_ok["n_combinations"] == 70
    assert cscv_ok["n_eligible"] == 4 and 0.0 <= cscv_ok["pbo"] <= 1.0
    assert cscv_ok["n_eff_corr"] >= 1.0

    # Executable `H_O2O` `cal_rl` return extraction (`T58-NEON-02` + `W3C-REL-02`):
    # Live loader convention: s[t] stores o2c=(C_{t+1}-O_{t+1})/O_{t+1} & gap=(O_{t+1}-C_t)/C_t
    # -> H_O2O (O_{t+1}->O_{t+2}) = (1 + o2c[t]) * (1 + gap[t+1]) - 1, with `exit_gap` & tail NaN!
    sess_cal = []
    for k_i in range(5):
        # Asset 20 drops out of Top-N at t=1 -> recovered cleanly via `sim_real_exit_gap_by_uid`!
        if k_i == 1:
            sess_cal.append(
                {
                    "day_int": 17340 + k_i,
                    "asset_ids": np.array([10], dtype=np.int64),
                    "sim_real_c2c_ret": np.array([99.0], dtype=np.float64),
                    "sim_real_o2c_ret": np.array([0.02], dtype=np.float64),
                    "sim_real_gap_ret": np.array([0.002], dtype=np.float64),
                    "sim_real_exit_gap_by_uid": {20: 0.004},
                    "target_returns": np.array([0.777], dtype=np.float64),
                }
            )
        else:
            sess_cal.append(
                {
                    "day_int": 17340 + k_i,
                    "asset_ids": np.array([10, 20], dtype=np.int64),
                    "sim_real_c2c_ret": np.array([99.0, -99.0], dtype=np.float64),  # poisoned C2C!
                    "sim_real_o2c_ret": np.array([0.01 * (k_i + 1), -0.005], dtype=np.float64),
                    "sim_real_gap_ret": np.array([0.002, 0.003], dtype=np.float64),
                    "target_returns": np.array([0.777, -0.777], dtype=np.float64),  # tail decoy!
                }
            )
    h_o2o_rets = W3C.extract_executable_h_o2o_cal_rl_returns(sess_cal)
    # Day 0: (1 + o2c[0]) * (1 + gap[1]) - 1 = (1 + 0.01)*(1 + 0.002) - 1 (NOT shifted to o2c[1]!)
    assert abs(h_o2o_rets[0][0] - ((1.0 + 0.01) * (1.0 + 0.002) - 1.0)) < 1e-14
    # Asset 20 dropped at t=1 -> exact exit gap 0.004!
    assert abs(h_o2o_rets[0][1] - ((1.0 - 0.005) * (1.0 + 0.004) - 1.0)) < 1e-14
    # Unmatured tail sessions `t=3, 4` (`t+2 >= 5`) MUST emit `NaN` (NEVER leak `target_returns`!)
    assert np.all(np.isnan(h_o2o_rets[3])) and np.all(np.isnan(h_o2o_rets[4]))


# ---------------------------------------------------------------------------
# Round-3 Astra Team #3 Turn 02 + Neon Cross-Audit Regression Kill-Tests (#753)
# ---------------------------------------------------------------------------


def test_p0_01_seal_eval_reserve_lag2_and_dev_tail() -> None:
    """`AUD3-P0-01`: fail-closed EVAL/Reserve seals, monotonic labeler, lag>=2, & dev-tail."""
    # EVAL days (18628..19722) rejected even if max_allowed_day is relaxed!
    with pytest.raises(W3C.SealViolationError, match="INVALID_DISCOVERY_CAP"):
        W3C.assert_discovery_day_sealed(18628, max_allowed_day=18628)
    # Reserve 2006-2009 cannot be bypassed via forbid_reserve=False!
    with pytest.raises(W3C.SealViolationError, match="RESERVE_SEAL_CANNOT_BE_DISABLED"):
        W3C.assert_discovery_day_sealed(13149, forbid_reserve=False)

    # FP labeler rejects duplicate, decreasing, and Reserve days fail-closed!
    op = np.full((3, 2), 100.0, dtype=np.float64)
    hi = np.full((3, 2), 101.0, dtype=np.float64)
    lo = np.full((3, 2), 99.0, dtype=np.float64)
    act = np.ones((3, 2), dtype=bool)
    sig = np.full((3, 2), 0.02, dtype=np.float64)
    for bad_days in ([17144, 17144, 17147], [17148, 17147, 17144]):
        with pytest.raises(W3C.CausalityViolationError, match="NON_MONOTONIC"):
            W3C.build_h_o2o_2step_fp_labels_v2(op, hi, lo, act, sig, bad_days)
    with pytest.raises(W3C.SealViolationError, match="RESERVE_2006_2009"):
        W3C.build_h_o2o_2step_fp_labels_v2(op, hi, lo, act, sig, [13149, 13150, 13151])
    # Physically invalid OHLC bars (`H < L` or `H < O`) are masked invalid (NOT repaired!)
    hi_bad = hi.copy()
    lo_bad = lo.copy()
    hi_bad[1, 0] = 95.0
    lo_bad[1, 0] = 105.0
    hi_bad[1, 1] = 94.0
    lo_bad[1, 1] = 92.0
    lbl_bad = W3C.build_h_o2o_2step_fp_labels_v2(
        op, hi_bad, lo_bad, act, sig, [17144, 17147, 17148]
    )
    assert bool(lbl_bad["fp_valid"][0, 0]) is False and bool(lbl_bad["fp_valid"][0, 1]) is False

    # Both queues forbid `min_maturity_lag_sessions=1` / `min_maturity_lag_days=1`
    with pytest.raises(ValueError, match="H_O2O_REQUIRES_LAG_2"):
        W3C.MaturedOriginQueue(min_maturity_lag_sessions=1)
    with pytest.raises(ValueError, match="H_O2O_REQUIRES_LAG_2"):
        W3C.OnlineLag2QuantileConformalV2(min_maturity_lag_sessions=1)

    # Split-tail (`cur_day <= max_allowed_day < mat_day < MODE_B`):
    # MaturedOriginQueue skips registration (`queue_len == 0`) without leaking post-split label!
    q_tail = W3C.MaturedOriginQueue(max_allowed_day=17149)
    res_q = q_tail.enqueue(
        origin_day=17148,
        mat_day=17150,
        origin_x0=np.ones(2),
        origin_reg=np.zeros(2),
        matured_y=np.array([0.01, 0.02]),
    )
    assert res_q["enqueued"] is False and res_q["tail_unmatured_skipped"] is True
    assert len(q_tail) == 0

    # OnlineLag2QuantileConformalV2 on dev-tail (`cur_day=18627, mat_day=18631` Tue->Mon? Use Thu
    # `18627` -> Mon `18631` = 2 weekdays): issues causal quantiles & skips ring registration!
    z9 = np.asarray(W3C.GAUSSIAN_Z_9, dtype=np.float64)[None, :]
    conf = W3C.OnlineLag2QuantileConformalV2(n_groups=4, max_allowed_day=18627)
    res_c = conf.issue_and_register(
        cur_day=18627,
        mat_day=18631,
        q_base_9=0.02 * z9.repeat(2, axis=0),
        mu_a=np.zeros(2),
        scale_s=np.full(2, 0.02),
        asset_ids=np.array([1, 2]),
        is_core=np.array([True, True]),
        max_allowed_day=18627,
    )
    assert res_c["registered"] is False and res_c["tail_unmatured_skipped"] is True
    assert res_c["quantiles_9"].shape == (2, 9) and len(conf._ring) == 0


def test_p0_02_queue_immutability_dupes_and_mat_order() -> None:
    """`AUD3-P0-02`: deep-cloned queue snapshots, dupe-origin & decreasing mat_day rejection."""
    q = W3C.MaturedOriginQueue()
    x = np.array([1.0, 2.0], dtype=np.float64)
    r = np.array([0.25], dtype=np.float64)
    y = np.array([0.03, -0.02], dtype=np.float64)
    aids = np.array([41, 42], dtype=np.int64)
    vm = np.array([True, True], dtype=bool)
    q.enqueue(
        origin_day=17144,
        mat_day=17148,
        origin_x0=x,
        origin_reg=r,
        matured_y=y,
        asset_ids=aids,
        valid_mask=vm,
    )
    # In-place mutation of caller buffers MUST NOT mutate queued record!
    x[0] = 42.0
    r[0] = 9.0
    y[0] = -0.99
    aids[0] = 99
    vm[0] = False
    # Duplicate origin_day rejected fail-closed!
    with pytest.raises(W3C.CausalityViolationError, match="DUPLICATE_QUEUE_ORIGIN_DAY"):
        q.enqueue(
            origin_day=17144,
            mat_day=17148,
            origin_x0=x,
            origin_reg=r,
            matured_y=y,
        )
    # Decreasing mat_day rejected fail-closed!
    q_ord = W3C.MaturedOriginQueue()
    q_ord.enqueue(origin_day=17141, mat_day=17148, origin_x0=x, origin_reg=r, matured_y=y)
    with pytest.raises(W3C.CausalityViolationError, match="NON_MONOTONIC_MAT_DAY"):
        q_ord.enqueue(origin_day=17142, mat_day=17147, origin_x0=x, origin_reg=r, matured_y=y)
    assert q.pop_matured(17147) == []
    rec = q.pop_matured(17148)[0]
    assert rec.origin_x0[0] == 1.0 and rec.origin_reg[0] == 0.25
    assert rec.matured_y[0] == 0.03 and int(rec.asset_ids[0]) == 41 and bool(rec.valid_mask[0])


def test_p0_03_maturity_fail_closed_and_zero_session_calibrator() -> None:
    """`AUD3-P0-03`: fail-closed maturity metadata, MarketMode len mismatch, & 0-session reject."""
    out = np.array([[1], [3]], dtype=np.int64)
    hs = np.array([[0], [0]], dtype=np.int64)
    vm = np.ones((2, 1), dtype=bool)
    cr = np.zeros((2, 1), dtype=np.float64)
    # Missing or mismatched `fp_mat_day` / `actual_train_end_day` raises fail-closed!
    with pytest.raises(W3C.CausalityViolationError, match="MISSING_MATURITY_METADATA"):
        W3C.compute_jeffreys_step_prior_biases_fp64(out, hs, vm)
    with pytest.raises(ValueError, match="MATURITY_SHAPE_MISMATCH"):
        W3C.compute_jeffreys_step_prior_biases_fp64(
            out, hs, vm, fp_mat_day=np.array([17149]), actual_train_end_day=17149
        )
    with pytest.raises(W3C.CausalityViolationError, match="MISSING_MATURITY_METADATA"):
        W3C.EmpiricalVolStratumEtaTable().fit(cr, out, hs, vm)
    with pytest.raises(ValueError, match="MATURITY_SHAPE_MISMATCH"):
        W3C.EmpiricalVolStratumEtaTable().fit(
            cr, out, hs, vm, fp_mat_day=np.array([17149]), actual_train_end_day=17149
        )
    # MarketModeRidgeSubHead rejects session_days length mismatch!
    mm = W3C.MarketModeRidgeSubHead(feature_names=["cboe_vix"])
    with pytest.raises(ValueError, match="SESSION_DAYS_LENGTH_MISMATCH"):
        mm.fit(np.ones((6, 1)), np.zeros(6), session_days=[17000, 17001])
    # Ortho3LevelCalibrator rejects shape mismatch & 0-session empty fit (`fitted` stays False!)
    cal = W3C.Ortho3LevelCalibrator()
    with pytest.raises(ValueError, match="NO_VALID_CALIBRATION_SESSIONS"):
        cal.fit([], [], [])
    assert cal.fitted is False
    with pytest.raises(ValueError, match="ASSET_ALIGNMENT_MISMATCH"):
        cal.fit([np.ones(4)], [np.ones(3)], [np.ones((4, 2))])


def test_p0_04_ortho_origin_parity_r2_bound_and_zero_weight_support() -> None:
    """`AUD3-P0-04`: origin-only decomposition, `R^2 <= 1`, & zero-weight out-of-support guard."""
    # Single-anchor degenerate session with mkt_override_seq is skipped -> raises 0 valid sessions
    p_deg = np.array([0.01, 0.02])
    c_deg = W3C.Ortho3LevelCalibrator()
    with pytest.raises(ValueError, match="NO_VALID_CALIBRATION_SESSIONS"):
        c_deg.fit(
            [p_deg],
            [p_deg],
            [np.ones((2, 1))],
            weights_seq=[np.array([1.0, 0.0])],
            mkt_override_seq=[0.01],
            session_days=[17220],
        )

    # With >=2 anchors + mkt_override_seq + NaN in y_t: R^2 stays <= 1.0 & v_mkt matches origin!
    p_s = np.array([0.01, 0.01, -0.20], dtype=np.float64)
    y_s = np.array([0.01, 0.01, np.nan], dtype=np.float64)
    cl_s = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    cal = W3C.Ortho3LevelCalibrator()
    fm = cal.fit([p_s] * 10, [y_s] * 10, [cl_s] * 10, mkt_override_seq=[0.02] * 10)
    assert fm["cal_r2_zero_ortho_3l"] <= 1.0 + 1e-12
    assert fm["cal_r2_zero_id011"] <= 1.0 + 1e-12

    # Out-of-support `w == 0` tail asset (`eps = 1/1024`) MUST NOT blow up to +512%!
    eps = 1.0 / 1024.0
    p_anc1 = np.tile(np.array([[0.5, 0.5]]), (16, 1))
    p_anc2 = np.tile(np.array([[0.5 + eps, 0.5 - eps]]), (16, 1))
    p_tail = np.tile(np.array([[1.0, 0.0]]), (32, 1))
    p_all = np.vstack([p_anc1, p_anc2, p_tail])
    pred_all = np.concatenate([np.full(16, 0.01), np.full(16, -0.01), np.full(32, 0.03)])
    w_all = np.concatenate([np.ones(32), np.zeros(32)])
    cal2 = W3C.Ortho3LevelCalibrator()
    cal2.fit([pred_all] * 20, [pred_all] * 20, [p_all] * 20, weights_seq=[w_all] * 20)
    tr = cal2.transform_session(pred_all, p_all, weights_t=w_all)
    assert tr["n_out_of_support"] == 32
    # Out-of-support tail assets preserve exact raw prediction `0.03` (NO 512% explosion!)
    assert float(np.max(np.abs(tr["y_hat"][32:] - 0.03))) < 1e-15


def test_p0_05_fp_nan_feature_mask_shape_oom_detach_and_off_rng() -> None:
    """`AUD3-P0-05`: NaN-feature zero grad, 1D label shape guard, full `0-XOR`, & OFF zero RNG."""
    import torch  # noqa: PLC0415

    # 1) NaN-feature row contributes EXACTLY 0 to loss and grad!
    head = W3C.build_channel_b_first_passage_v2(
        dim_b=2, include_vol_clock_2=False, include_mu_a_snr=False
    )
    x = torch.tensor([[1.0, 2.0], [float("nan"), 1.0]], dtype=torch.float32)
    oc = torch.tensor([1, 0], dtype=torch.int64)
    hs = torch.tensor([0, 1], dtype=torch.int64)
    mixed = head.compute_censored_nll_v2(x, oc, hs)
    clean = head.compute_censored_nll_v2(x[:1], oc[:1], hs[:1])
    assert abs(float(mixed.detach().item()) - float(clean.detach().item())) < 1e-12

    # 2) `[N, 1]` shape rejected fail-closed (no `[N, N]` OOM broadcast!)
    with pytest.raises(ValueError, match="FP_LABEL_SHAPE_MISMATCH"):
        head.compute_censored_nll_v2(x, oc.unsqueeze(-1), hs)

    # 3) Asymmetric nonzero projection weights (`T1049` fix — avoids softmax cancellation!) +
    #    2 real decoupled optimizer steps: positive control on `proj.weight.grad`, negative
    #    `0-XOR` control proving `x_b`, `vol_clock_2`, and `mu_a` stay `grad is None`!
    head_full = W3C.build_channel_b_first_passage_v2(
        dim_b=2, include_vol_clock_2=True, include_mu_a_snr=True
    )
    with torch.no_grad():
        head_full.proj.weight.zero_()
        head_full.proj.weight[0, 0] = 0.3
        head_full.proj.weight[1, 0] = -0.2
    opt_fp = head_full.build_decoupled_optimizer(lr=1e-2)
    assert opt_fp is not None
    xb_g = torch.randn(4, 2, dtype=torch.float32, requires_grad=True)
    vc_g = torch.randn(4, 2, dtype=torch.float32, requires_grad=True)
    ma_g = torch.randn(4, dtype=torch.float32, requires_grad=True)
    sg_g = torch.full((4,), 0.02, dtype=torch.float32)
    w_before = head_full.proj.weight.detach().clone()
    for _step in range(2):
        opt_fp.zero_grad()
        loss_g = head_full.compute_censored_nll_v2(
            xb_g,
            torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            torch.tensor([1, 0, 0, 0], dtype=torch.int64),
            vol_clock_2=vc_g,
            mu_a=ma_g,
            sigma_dds=sg_g,
        )
        loss_g.backward()
        assert head_full.proj.weight.grad is not None
        assert float(head_full.proj.weight.grad.abs().sum().item()) > 1e-6
        assert xb_g.grad is None and vc_g.grad is None and ma_g.grad is None
        opt_fp.step()
    assert float((head_full.proj.weight.detach() - w_before).abs().sum().item()) > 1e-6

    # DetachedRankDirectionHeads detaches `y_target` too!
    rd = W3C.build_detached_rank_direction_heads(hidden_dim=4, enabled=True)
    h_in = torch.randn(6, 4, dtype=torch.float32, requires_grad=True)
    y_in = torch.randn(6, dtype=torch.float32, requires_grad=True)
    rd.compute_loss(h_in, y_in).backward()
    assert h_in.grad is None and y_in.grad is None

    # 4) `enabled=False` consumes ZERO PyTorch RNG state & returns consistent log-probs!
    torch.manual_seed(1234)
    rng_before = torch.get_rng_state().clone()
    fp_off = W3C.build_channel_b_first_passage_v2(dim_b=4, enabled=False)
    rd_off = W3C.build_detached_rank_direction_heads(hidden_dim=4, enabled=False)
    W3C.assert_bitwise_equal(torch.get_rng_state(), rng_before, label="off_zero_rng")
    assert fp_off.build_decoupled_optimizer() is None
    out_off = fp_off(torch.randn(3, 4, dtype=torch.float32))
    assert bool((torch.exp(out_off["log_p_up"]) == out_off["p_up_steps"]).all())
    assert rd_off.rank_head is None


def test_p0_06_warp_seal04_per_row_q0_and_conformal_fifo_integrity() -> None:
    """`AUD3-P0-06`: per-row `SEAL-04` warp, `Q'(0)` floor, conformal peek/NaN/dupes/gap-zero."""
    z = np.asarray(W3C.GAUSSIAN_Z_9, dtype=np.float64)
    core = 0.02 * z
    tail = 0.20 * z
    w_core = W3C.apply_guarded_two_slope_warp_fp64(
        core[None, :], np.zeros(1), a_slope=3.0, b_slope=0.5
    )["quantiles_9"]
    w_both = W3C.apply_guarded_two_slope_warp_fp64(
        np.stack([core, tail]), np.zeros(2), a_slope=3.0, b_slope=0.5
    )["quantiles_9"]
    # `SEAL-04`: Tail support breach has LITERAL 0-BYTE effect on Core quantiles!
    W3C.assert_bitwise_equal(w_core[0], w_both[0], label="warp_seal04_core")
    W3C.assert_bitwise_equal(w_both[1], tail, label="warp_tail_fallback")

    # Continuous extrapolated `Q'(0) = -1.01 < -1.0` rejected even when `Q'(0.01) = -0.9898`!
    q_lin = (np.asarray(W3C.QUANTILE_LEVELS_9, dtype=np.float64) - 0.5)[None, :]
    r_q0 = W3C.apply_guarded_two_slope_warp_fp64(q_lin, np.zeros(1), a_slope=2.02, b_slope=2.02)
    assert r_q0["admitted"] is False and r_q0["reason"] == "T58_NEON_01_SUPPORT_FLOOR_BREACH"

    # Strict Q50 coverage non-regression (no +0.02 slack!)
    y_cov = np.concatenate([np.full(49, -0.10), np.full(3, 0.012), np.full(48, 0.10)])
    r_cov = W3C.apply_guarded_two_slope_warp_fp64(
        np.repeat(q_lin, 100, axis=0), np.zeros(100), a_slope=0.5, b_slope=0.4, cal_y=y_cov
    )
    assert r_cov["admitted"] is False

    # Conformal FIFO peek (no drop on missing feedback), NaN q_issued exclusion, dupes, OOB group,
    # and gap reset zeroing `b_core`/`delta_b_tail`!
    tr = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10)
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_IDS"):
        tr.issue_and_register(
            cur_day=17144,
            mat_day=17148,
            q_base_9=0.02 * z[None, :].repeat(2, axis=0),
            mu_a=np.zeros(2),
            scale_s=np.full(2, 0.02),
            asset_ids=np.array([1, 1]),
            is_core=np.array([True, False]),
        )
    with pytest.raises(ValueError, match="GROUP_ID_OUT_OF_RANGE"):
        tr.issue_and_register(
            cur_day=17144,
            mat_day=17148,
            q_base_9=0.02 * z[None, :],
            mu_a=np.zeros(1),
            scale_s=np.full(1, 0.02),
            asset_ids=np.array([1]),
            is_core=np.array([True]),
            group_ids=np.array([-1]),
        )
    # All-NaN q_issued MUST NOT corrupt `b_core`!
    tr_nan = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10)
    tr_nan.issue_and_register(
        cur_day=17144,
        mat_day=17148,
        q_base_9=np.full((1, 9), np.nan),
        mu_a=np.zeros(1),
        scale_s=np.full(1, 0.02),
        asset_ids=np.array([1]),
        is_core=np.array([True]),
    )
    tr_nan.update_matured(cur_day=17147, realized_by_origin_day={})
    tr_nan.update_matured(
        cur_day=17148, realized_by_origin_day={17144: (np.array([1]), np.array([0.0]))}
    )
    assert float(np.max(np.abs(tr_nan.b_core))) == 0.0

    # Peek-before-pop: missing feedback on first call leaves record ready for retry!
    tr_pk = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10)
    tr_pk.issue_and_register(
        cur_day=17144,
        mat_day=17148,
        q_base_9=0.02 * z[None, :],
        mu_a=np.zeros(1),
        scale_s=np.full(1, 0.02),
        asset_ids=np.array([1]),
        is_core=np.array([True]),
    )
    tr_pk.update_matured(cur_day=17147, realized_by_origin_day={})
    u1 = tr_pk.update_matured(cur_day=17148, realized_by_origin_day={})
    assert u1["n_matured_popped"] == 0 and len(tr_pk._ring) == 1
    u2 = tr_pk.update_matured(
        cur_day=17148, realized_by_origin_day={17144: (np.array([1]), np.array([-0.05]))}
    )
    assert u2["n_matured_popped"] == 1 and tr_pk.n_updates_core == 1
    assert float(np.max(np.abs(tr_pk.b_core))) > 0.0
    # Gap reset zeros `b_core` and `delta_b_tail` completely!
    tr_pk.reset_ring_on_gap()
    assert float(np.max(np.abs(tr_pk.b_core))) == 0.0
    assert float(np.max(np.abs(tr_pk.delta_b_tail))) == 0.0


def test_p0_07_epoch_select_common_support_and_monotonic_days() -> None:
    """`AUD3-P0-07` + `T03-R04`: 50%-NaN epoch rejected fail-closed; eligible_mask & mono days."""
    losses = {
        1: np.concatenate([np.ones(18), np.full(18, np.nan)]),
        2: np.concatenate([np.full(18, 0.1), np.full(18, 100.0)]),
    }
    with pytest.raises(ValueError, match="MISSING_ELIGIBLE_CAL_LOSS"):
        W3C._select_single_clock_epoch(losses)
    elig = np.concatenate([np.ones(18, dtype=bool), np.zeros(18, dtype=bool)])
    res = W3C._select_single_clock_epoch(losses, eligible_mask=elig)
    assert res["selected_epoch"] == 2 and res["n_common_obs"] == 18
    with pytest.raises(W3C.CausalityViolationError, match="NON_MONOTONIC_CAL_DAYS"):
        W3C.select_decoupled_3clock_epochs_causal(
            cal_days=[17160, 17160] + list(range(17161, 17177)),
            loss_a_by_epoch={1: np.ones(18)},
            loss_b_dist_by_epoch={1: np.ones(18)},
            loss_b_fp_by_epoch={1: np.ones(18)},
        )


def test_p0_08_cal_rl_returns_mask_dupes_and_terminal_bounds() -> None:
    """`AUD3-P0-08`: explicit `o2o` mask/bounds, dup UID reject, & `exit_gap`-only fallback."""
    # Explicit `sim_real_o2o_ret` respects `sim_real_valid_mask` & `> -1.0`!
    sess_m = [
        {
            "day_int": d,
            "asset_ids": np.array([7, 8]),
            "sim_real_o2o_ret": np.array([0.10, -1.10]),
            "sim_real_valid_mask": np.array([False, True]),
        }
        for d in (17340, 17343, 17344)
    ]
    r_m = W3C.extract_executable_h_o2o_cal_rl_returns(sess_m, max_allowed_day=17521)
    assert np.all(np.isnan(r_m[0]))

    # Duplicate asset_ids rejected fail-closed!
    with pytest.raises(ValueError, match="DUPLICATE_ASSET_IDS"):
        W3C.extract_executable_h_o2o_cal_rl_returns(
            [{"day_int": 17340, "asset_ids": np.array([7, 7]), "sim_real_o2o_ret": np.zeros(2)}]
        )

    # `sim_real_exit_gap_by_uid`-only fallback works even when `sim_real_gap_ret` is absent!
    sess_ex = [
        {"day_int": 17340, "asset_ids": np.array([20]), "sim_real_o2c_ret": np.array([0.01])},
        {"day_int": 17343, "asset_ids": np.array([99]), "sim_real_exit_gap_by_uid": {20: 0.004}},
        {"day_int": 17344, "asset_ids": np.array([99]), "sim_real_o2c_ret": np.array([0.0])},
    ]
    r_ex = W3C.extract_executable_h_o2o_cal_rl_returns(sess_ex, max_allowed_day=17521)
    assert abs(float(r_ex[0][0]) - ((1.0 + 0.01) * (1.0 + 0.004) - 1.0)) < 1e-14


def test_p0_09_bailey_dsr_monotone_and_nonfinite_neff() -> None:
    """`AUD3-P0-09`: fractional `N_eff in (1, 1.3)` NEVER gives `DSR > PSR`; invalid N raises."""
    r = np.array([0.0015 + ((-1.0) ** i) * 0.01 for i in range(100)], dtype=np.float64)
    for n_eff in (1.001, 1.005, 1.10, 1.25, 1.50, 2.0, 8.0):
        s = W3C.evaluate_dual_honest_dsr_ledger(
            r, family="F1", n_trials_family_register=1, n_eff_corr_within_run=n_eff
        )
        assert s["dsr_family_within_run_neff"] <= s["psr_vs_zero"] + 1e-14
        assert s["sr_benchmark_family_within_run_neff"] > 0.0
    for bad_n in (float("nan"), float("inf"), 0.5):
        with pytest.raises(ValueError, match="INVALID_EFFECTIVE_TRIAL_COUNT"):
            W3C.evaluate_dual_honest_dsr_ledger(
                r, family="F1", n_trials_family_register=1, n_eff_corr_within_run=bad_n
            )


def test_p0_10_cscv_pbo_tie_perm_invariance_and_single_none() -> None:
    """`AUD3-P0-10`: column-permutation invariant tie-averaged PBO, single -> None, NaN reject."""
    t_idx = np.arange(754, dtype=np.float64)
    b = ((-1.0) ** t_idx) / 128.0
    a = b + (t_idx < 190).astype(np.float64) / 512.0
    x = np.column_stack([a, b])
    r_ab = W3C.evaluate_gp01_filtered_embargoed_cscv(
        x, candidate_names=["A", "B"], gp01_eligible_mask=[True, True]
    )
    r_ba = W3C.evaluate_gp01_filtered_embargoed_cscv(
        x[:, ::-1], candidate_names=["B", "A"], gp01_eligible_mask=[True, True]
    )
    assert abs(r_ab["pbo"] - r_ba["pbo"]) < 1e-14 and abs(r_ab["pbo"] - (22.5 / 70.0)) < 1e-12

    # Single eligible candidate returns `pbo=None` (NEVER `0.0`!)
    r_one = W3C.evaluate_gp01_filtered_embargoed_cscv(
        x, candidate_names=["A", "B"], gp01_eligible_mask=[True, False]
    )
    assert r_one["status"] == "SINGLE_ELIGIBLE_CANDIDATE" and r_one["pbo"] is None

    # Non-bool mask (`NaN`) and non-finite returns rejected fail-closed!
    with pytest.raises(TypeError, match="INVALID_GP01_MASK"):
        W3C.evaluate_gp01_filtered_embargoed_cscv(
            x,
            candidate_names=["A", "B"],
            gp01_eligible_mask=[float("nan"), False],  # type: ignore[list-item]
        )
    x_nan = x.copy()
    x_nan[5, 0] = np.nan
    with pytest.raises(ValueError, match="NON_FINITE_CANDIDATE_RETURNS"):
        W3C.evaluate_gp01_filtered_embargoed_cscv(
            x_nan, candidate_names=["A", "B"], gp01_eligible_mask=[True, True]
        )
    # Short T=32 triggers `PARTIAL_COMBINATION_COVERAGE` instead of falsely saying `OK`!
    r_short = W3C.evaluate_gp01_filtered_embargoed_cscv(
        x[:32], candidate_names=["A", "B"], gp01_eligible_mask=[True, True]
    )
    assert r_short["status"] == "PARTIAL_COMBINATION_COVERAGE"
    assert r_short["n_combinations"] < r_short["expected_combinations"]


def test_p0_11_selective_risk_nan_fail_closed_ceil_and_const_unc() -> None:
    """`AUD3-P0-11`: fail-closed NaN uncertainty, `ceil(0.10*64)=7`, & FP64 tol on constant u."""
    loss_h = np.concatenate([np.full(10, 0.01), np.ones(90)])
    unc_h = np.concatenate([np.arange(10.0), np.full(90, np.nan)])
    with pytest.raises(ValueError, match="MISSING_UNCERTAINTY"):
        W3C.evaluate_selective_prediction_aurc_v2(loss_h, unc_h)

    # Exact `ceil(0.10 * 64) == 7` (>= 10% floor) & constant `u=0` NOT monotone despite FP64 eps!
    loss_64 = np.array([4.8] + [0.0] * 63, dtype=np.float64)
    unc_64 = np.zeros(64, dtype=np.float64)
    res_c = W3C.evaluate_selective_prediction_aurc_v2(loss_64, unc_64)
    assert res_c["strict_proper_loss_monotone"] is False
    # Monotonicity checkpoints empty -> False (NOT `all([]) == True`!)
    res_empty_chk = W3C.evaluate_selective_prediction_aurc_v2(
        np.linspace(0.01, 1.0, 64), np.linspace(0.0, 1.0, 64), monotonicity_checkpoints=()
    )
    assert res_empty_chk["strict_proper_loss_monotone"] is False
    # Verify `ceil(0.10 * 64) == 7` (first 7 elements of ramp 1..64 have mean 4.0, vs 6 -> 3.5!)
    res_ceil = W3C.evaluate_selective_prediction_aurc_v2(np.arange(1.0, 65.0), np.arange(1.0, 65.0))
    assert abs(res_ceil["risk_coverage_curve"]["0.10"] - 4.0) < 1e-14


def test_p1_folded_ece_exact_pava_fast_fz0_and_bitwise_0d() -> None:
    """Folded `P1`s: sharp integer `ECE_lo`, atom CDF, fast PAVA, FZ0 `ES>VaR` drop, 0-D bitwise."""
    import torch  # noqa: PLC0415

    # 1) `P1-01` exact integer `ECE_lo` on single ambiguous with `p_D = 0.2` -> `[0.2, 0.8]`!
    ev = W3C.evaluate_first_passage_metrics_v2(
        np.array([[0.3, 0.0]]),
        np.array([[0.2, 0.0]]),
        np.array([0.5]),
        np.array([W3C.FP_OUTCOME_AMBIGUOUS]),
        np.array([0]),
        np.array([True]),
    )
    assert abs(ev["ece_down_lo"] - 0.2) < 1e-14 and abs(ev["ece_down_hi"] - 0.8) < 1e-14
    # `P1-02`: no hardcoded `0.4864` magic when `n_def == 0`!
    assert ev["emp_prior_brier3_sum"] is None and ev["bss_3way_lo"] is None

    # 2) `P1-07` atom-safe 3-region CDF: all 9 quantiles == +0.125 with simple barrier 0.125
    pi_u, pi_d, pi_i = W3C._interp_terminal_cdf_3regions(
        np.full((1, 9), 0.125), np.array([0.125]), barrier_convention="simple"
    )
    assert abs(float(pi_u[0]) - 1.0) < 1e-14 and float(pi_i[0]) == 0.0

    # 3) `P1-04` empty vol bin uses `global_eta` (NOT 0.5!)
    eta_t = W3C.EmpiricalVolStratumEtaTable(n_bins=4)
    cr_const = np.zeros((24, 1), dtype=np.float64)
    out_24 = np.full((24, 1), W3C.FP_OUTCOME_UP_HIT, dtype=np.int64)
    hs_24 = np.zeros((24, 1), dtype=np.int64)
    vm_24 = np.ones((24, 1), dtype=bool)
    md_24 = np.full((24,), 17149, dtype=np.int64)
    fit_e = eta_t.fit(cr_const, out_24, hs_24, vm_24, fp_mat_day=md_24, actual_train_end_day=17149)
    assert float(eta_t.lookup(np.array([-1.0]))[0]) == fit_e["global_eta"]
    assert fit_e["global_eta"] < 0.05

    # 4) `P1-10` FZ0 excludes incoherent `ES > VaR` rows from `n_obs`!
    fz = W3C.compute_fissler_ziegel_fz0_fp64(
        np.full(10, -0.05), np.full(10, -0.09), np.full(10, -0.04)
    )
    assert fz["n_es_gt_var"] == 10 and fz["n_obs"] == 0 and fz["fz0_mean"] is None

    # 5) `P1-13` 0-D scalar torch & numpy bitwise equality + shape distinction!
    W3C.assert_bitwise_equal(
        torch.tensor(1.5, dtype=torch.float64), torch.tensor(1.5, dtype=torch.float64)
    )
    W3C.assert_bitwise_equal(np.float64(1.5), np.float64(1.5))
    with pytest.raises(W3C.BitwiseParityError):
        W3C.assert_bitwise_equal(np.float64(1.5), np.array([1.5], dtype=np.float64))

    # 6) `P1-08` fast PAVA skips monotone rows identically & fixes crossed rows!
    q_mix = np.array(
        [
            [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04],
            [0.05, -0.02, 0.01, -0.01, 0.02, 0.00, 0.03, 0.01, 0.04],
        ],
        dtype=np.float64,
    )
    q_proj = W3C.pava_project_quantiles_2d(q_mix)
    W3C.assert_bitwise_equal(q_proj[0], q_mix[0], label="pava_fast_passthrough")
    assert np.all(np.diff(q_proj[1]) >= -1e-15)


# ---------------------------------------------------------------------------
# Round-4 Astra Team #3 Turn 03 + Neon Cross-Audit Regression Kill-Tests (#807)
# ---------------------------------------------------------------------------


def test_t03_r01_svd_tiny_weight_anchor_reanchor_ortho_and_core_invariance() -> None:
    """`T03-R01`: `w=2^-20` / `2^-12` Tail anchor cannot blow up OR distort Core `v_sec`/ortho."""
    eps = 2.0**-10
    p_core = np.vstack(
        [
            np.tile([0.5, 0.5], (16, 1)),
            np.tile([0.5 + eps, 0.5 - eps], (16, 1)),
        ]
    )
    p_tail = np.tile([1.0, 0.0], (32, 1))
    p_all = np.vstack([p_core, p_tail])
    pred_all = np.concatenate([np.full(16, 0.01), np.full(16, -0.01), np.full(32, 0.03)])

    w_zero = np.concatenate([np.ones(32), np.zeros(32)])
    dec_ref = W3C.decompose_3level_weighted_gram_fp64(pred_all, p_all, weights=w_zero)

    for tiny_w in (2.0**-20, 2.0**-12):
        w_tiny = w_zero.copy()
        w_tiny[32] = tiny_w
        dec_t = W3C.decompose_3level_weighted_gram_fp64(pred_all, p_all, weights=w_tiny)
        assert dec_t["orthogonality_max_abs"] < 1e-14
        assert dec_t["parseval_residual_abs"] < 1e-14
        assert bool(np.all(dec_t["out_of_support_mask"][32:]))
        assert not bool(np.any(dec_t["out_of_support_mask"][:32]))
        # Core `v_sec` has LITERAL `0.00 bps` drift vs clean Core-only decomposition!
        np.testing.assert_allclose(dec_t["v_sec"][:32], dec_ref["v_sec"][:32], rtol=0.0, atol=1e-14)
        np.testing.assert_allclose(dec_t["v_idio"][32:], 0.03, rtol=0.0, atol=1e-14)

        cal = W3C.Ortho3LevelCalibrator(enabled=True)
        fm = cal.fit([pred_all] * 20, [pred_all] * 20, [p_all] * 20, weights_seq=[w_tiny] * 20)
        assert fm["n_out_of_support_fit_excluded"] == 20 * 32
        tr = cal.transform_session(pred_all, p_all, weights_t=w_tiny)
        # Tail forecast `+3%` stays exact `+3%` (NEVER `+497.02%` or `+58.38%`!)
        np.testing.assert_allclose(tr["y_hat"][32:], 0.03, rtol=0.0, atol=1e-14)
        # Fit `R^2` matches `transform_session` `R^2` on in-support anchors!
        in_m = ~tr["out_of_support_mask"]
        wn_in = np.where(in_m, w_tiny, 0.0)
        wn_in = wn_in / float(np.sum(wn_in))
        r2_tr = 1.0 - float(np.dot(wn_in, (tr["y_hat"] - pred_all) ** 2)) / float(
            np.dot(wn_in, pred_all**2)
        )
        assert abs(fm["cal_r2_zero_ortho_3l"] - r2_tr) < 1e-12

    # `CARBON-M1-N15K-01`: at `N=15,000` (`K=16`), legitimate 40-stock micro-cap sector &
    # 4x 150-stock small-cap sectors (`lev > 4.0`, `amp <= 0.16 << 1.5`) -> 0 false ejections!
    rng = np.random.default_rng(820)
    n15k, k16 = 15_000, 16
    p15 = np.zeros((n15k, k16), dtype=np.float64)
    w15 = np.full((n15k,), 10.0, dtype=np.float64)
    # 1x 40-stock microcap sector (cluster 15) + 4x 150-stock small-cap sectors (clusters 11..14)
    p15[:40, 15] = 1.0
    w15[:40] = 0.8
    idx = 40
    for c_small in (11, 12, 13, 14):
        p15[idx : idx + 150, c_small] = 1.0
        w15[idx : idx + 150] = 0.8
        idx += 150
    rem = n15k - idx
    large_c = np.arange(rem) % 11
    p15[idx + np.arange(rem), large_c] = 1.0
    y15 = rng.normal(0.0, 0.02, size=(n15k,))
    dec15 = W3C.decompose_3level_weighted_gram_fp64(y15, p15, weights=w15)
    assert int(np.sum(dec15["out_of_support_mask"])) == 0
    assert dec15["orthogonality_max_abs"] < 1e-14
    assert dec15["parseval_residual_abs"] < 1e-14


def test_t03_r02_warp_seal04_cohort_isolated_with_cal_y_and_frozen_guards() -> None:
    """`T03-R02`: Core64+Tail192 `cal_y` has `0-byte` effect on Core warp (`SEAL-04`)!"""
    u = np.asarray(W3C.QUANTILE_LEVELS_9, dtype=np.float64)
    q_row = 0.04 * (u - 0.5)
    q_core = np.repeat(q_row[None, :], 64, axis=0)
    q_tail = np.repeat(q_row[None, :], 192, axis=0)
    y_core = np.array([0.002 if i % 2 == 0 else -0.002 for i in range(64)], dtype=np.float64)
    y_tail = np.array([0.04 if i % 2 == 0 else -0.04 for i in range(192)], dtype=np.float64)

    res_core_only = W3C.apply_guarded_two_slope_warp_fp64(
        q_core,
        np.zeros(64),
        a_slope=0.5,
        b_slope=0.5,
        cal_y=y_core,
        is_core=np.ones(64, dtype=bool),
    )
    q_both = np.vstack([q_core, q_tail])
    y_both = np.concatenate([y_core, y_tail])
    ic_both = np.concatenate([np.ones(64, dtype=bool), np.zeros(192, dtype=bool)])
    res_both = W3C.apply_guarded_two_slope_warp_fp64(
        q_both,
        np.zeros(256),
        a_slope=0.5,
        b_slope=0.5,
        cal_y=y_both,
        is_core=ic_both,
    )
    assert res_core_only["admitted_core"] is True
    assert res_both["admitted_core"] is True and res_both["admitted_tail"] is False
    # `SEAL-04`: Core quantiles are LITERALLY 0-byte identical with or without 192 Tail rows!
    W3C.assert_bitwise_equal(
        res_core_only["quantiles_9"], res_both["quantiles_9"][:64], label="t03_r02_seal04_core"
    )
    W3C.assert_bitwise_equal(q_tail, res_both["quantiles_9"][64:], label="t03_r02_tail_rejected")

    # Frozen cohort guard fit on `cal_stage2` -> DEV application without `cal_y`!
    guards = W3C.fit_cohort_two_slope_warp_guards_fp64(
        q_both, np.zeros(256), y_both, is_core=ic_both, a_slope=0.5, b_slope=0.5
    )
    assert guards["admitted_core"] is True and guards["admitted_tail"] is False
    dev_out = W3C.apply_guarded_two_slope_warp_fp64(
        q_both,
        np.zeros(256),
        a_slope=0.5,
        b_slope=0.5,
        is_core=ic_both,
        admitted_core=guards["admitted_core"],
        admitted_tail=guards["admitted_tail"],
    )
    W3C.assert_bitwise_equal(
        res_core_only["quantiles_9"], dev_out["quantiles_9"][:64], label="t03_r02_dev_core"
    )
    W3C.assert_bitwise_equal(q_tail, dev_out["quantiles_9"][64:], label="t03_r02_dev_tail")


def test_t03_r03_conformal_fifo_final_missing_retirement_exception_atomicity() -> None:
    """`T03-R03`: omitted origin #0 retires cleanly via `feedback_finalized_through` + no drop."""
    z = np.asarray(W3C.GAUSSIAN_Z_9, dtype=np.float64)
    # 1) Omitting origin #0 over 754 trading weekdays MUST NOT deadlock FIFO!
    days: list[int] = []
    d_cur = 17532  # 2018-01-01 (Mon)
    while len(days) < 756:
        if ((d_cur + 3) % 7) < 5:
            days.append(d_cur)
        d_cur += 1
    tr = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.05)
    realized: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    q0 = 0.02 * z[None, :]
    aids = np.array([1], dtype=np.int64)
    ic = np.array([True], dtype=bool)
    for t in range(754):
        cur_d = days[t]
        mat_d = days[t + 2]
        if t >= 2:
            orig_d = days[t - 2]
            if t - 2 != 0:  # omit origin #0 permanently!
                realized[orig_d] = (aids, np.array([-0.04], dtype=np.float64))
        tr.update_matured(
            cur_day=cur_d,
            realized_by_origin_day=realized,
            cur_session_idx=t,
            feedback_finalized_through=cur_d,
        )
        tr.issue_and_register(
            cur_day=cur_d,
            mat_day=mat_d,
            q_base_9=q0,
            mu_a=np.zeros(1),
            scale_s=np.full(1, 0.02),
            asset_ids=aids,
            is_core=ic,
            origin_session_idx=t,
            mat_session_idx=t + 2,
        )
    assert tr.n_registered == 754
    assert tr.n_final_missing == 1
    assert tr.n_updated == 751
    assert len(tr._ring) == 2
    assert tr.n_registered == tr.n_updated + tr.n_final_missing + tr.n_flushed + len(tr._ring)

    # 2) Exception on duplicate realized UID MUST NOT pop `_ring[0]`!
    tr2 = W3C.OnlineLag2QuantileConformalV2(n_groups=4, eta=0.10)
    tr2.issue_and_register(
        cur_day=17144,
        mat_day=17148,
        q_base_9=q0,
        mu_a=np.zeros(1),
        scale_s=np.full(1, 0.02),
        asset_ids=aids,
        is_core=ic,
    )
    tr2.update_matured(cur_day=17147, realized_by_origin_day={})
    with pytest.raises(ValueError, match="DUPLICATE_REALIZED_ASSET_IDS"):
        tr2.update_matured(
            cur_day=17148,
            realized_by_origin_day={17144: (np.array([1, 1]), np.array([0.0, 0.0]))},
        )
    assert len(tr2._ring) == 1
    u_ok = tr2.update_matured(
        cur_day=17148,
        realized_by_origin_day={17144: (np.array([1]), np.array([-0.05]))},
    )
    assert u_ok["n_updated"] == 1 and u_ok["n_pending"] == 0 and tr2.n_updates_core == 1


def test_t03_r04_epoch_select_rejects_95pct_nan_and_sub18_support() -> None:
    """`T03-R04`: `95.12%`-NaN epoch rejected fail-closed & `< 18` support rejected."""
    losses_95 = {
        1: np.ones(123, dtype=np.float64),
        8: np.concatenate([np.full(6, 0.01), np.full(117, np.nan)]),
    }
    with pytest.raises(ValueError, match="MISSING_ELIGIBLE_CAL_LOSS"):
        W3C._select_single_clock_epoch(losses_95)
    elig_6 = np.concatenate([np.ones(6, dtype=bool), np.zeros(117, dtype=bool)])
    with pytest.raises(ValueError, match="INSUFFICIENT_6BLOCK_SUPPORT"):
        W3C._select_single_clock_epoch(losses_95, eligible_mask=elig_6)
    # Common target-empty day (NaN for ALL epochs) with >= 18 remaining finite days still works!
    losses_common_gap = {
        1: np.concatenate([[np.nan], np.full(24, 1.0)]),
        2: np.concatenate([[np.nan], np.full(24, 0.5)]),
    }
    sel_ok = W3C._select_single_clock_epoch(losses_common_gap)
    assert sel_ok["selected_epoch"] == 2 and sel_ok["n_common_obs"] == 24


def test_t03_r05_cal_rl_second_leg_delist_strict_masks_and_2d_reject() -> None:
    """`T03-R05`: 2nd-leg terminal delist yields `-1.0`; invalid masks/2D shapes rejected."""
    # 1) Second-leg certified delisting: o2c=+0.01 (td_t=False) + gap=-1.0 (td_nx=True) -> -1.0!
    sess_dl = [
        {
            "day_int": 17340,
            "asset_ids": np.array([10, 20]),
            "sim_real_o2c_ret": np.array([0.01, 0.01]),
            "sim_real_terminal_delist_mask": np.array([False, False]),
        },
        {
            "day_int": 17341,
            "asset_ids": np.array([10, 20]),
            "sim_real_gap_ret": np.array([-1.0, 0.02]),
            "sim_real_valid_mask": np.array(
                [False, False]
            ),  # 10 is terminal delist, 20 is invalid!
            "sim_real_terminal_delist_mask": np.array([True, False]),
            "sim_real_o2c_ret": np.array([0.0, 0.0]),
        },
        {
            "day_int": 17342,
            "asset_ids": np.array([10, 20]),
            "sim_real_o2c_ret": np.array([0.0, 0.0]),
        },
    ]
    rets = W3C.extract_executable_h_o2o_cal_rl_returns(sess_dl, max_allowed_day=17521)
    assert abs(float(rets[0][0]) - (-1.0)) < 1e-14
    assert np.isnan(float(rets[0][1]))

    # 2) Length-1 terminal mask, float NaN valid_mask, and 2-D multi-col `sim_real_o2o_ret` fail!
    with pytest.raises(ValueError, match="TERMINAL_DELIST_t0_SHAPE_MISMATCH"):
        W3C.extract_executable_h_o2o_cal_rl_returns(
            [
                {
                    "day_int": 17340,
                    "asset_ids": np.array([1, 2]),
                    "sim_real_o2o_ret": np.zeros(2),
                    "sim_real_terminal_delist_mask": np.array([True]),
                }
            ]
        )
    with pytest.raises(TypeError, match="VALID_MASK_t0_DTYPE_ERROR"):
        W3C.extract_executable_h_o2o_cal_rl_returns(
            [
                {
                    "day_int": 17340,
                    "asset_ids": np.array([1, 2]),
                    "sim_real_o2o_ret": np.zeros(2),
                    "sim_real_valid_mask": np.array([float("nan"), 1.0]),
                }
            ]
        )
    with pytest.raises(ValueError, match="O2O_ASSET_t0_SHAPE_MISMATCH"):
        W3C.extract_executable_h_o2o_cal_rl_returns(
            [
                {
                    "day_int": 17340,
                    "asset_ids": np.array([1, 2]),
                    "sim_real_o2o_ret": np.zeros((2, 2)),
                }
            ]
        )


def test_t03_r06_smooth_matured_target_tanh_blocks_quadratic_broadcast() -> None:
    """`T03-R06`: `(N,)` + `(N, 1)` rejected fail-closed on BOTH NumPy & PyTorch (no `O(N^2)`!)."""
    import torch  # noqa: PLC0415

    z_np = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    vm_bad = np.array([[True], [False], [True]], dtype=bool)
    with pytest.raises(ValueError, match="MATURED_MASK_SHAPE_MISMATCH"):
        W3C.smooth_matured_target_tanh(z_np, valid_mask=vm_bad)
    with pytest.raises(ValueError, match="MATURED_MASK_SHAPE_MISMATCH"):
        W3C.smooth_matured_target_tanh(
            torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
            valid_mask=torch.tensor([[True], [False], [True]]),
        )
    # Valid `(N, D)` + `(N,)` 1D row mask works cleanly!
    out_2d = W3C.smooth_matured_target_tanh(
        np.ones((3, 2), dtype=np.float64), valid_mask=np.array([True, False, True])
    )
    assert out_2d.shape == (3, 2) and float(out_2d[1, 0]) == 0.0


def test_t03_g01_cscv_rejects_degenerate_cash_column_and_zero_var_splits() -> None:
    """`T03-G01`: degenerate cash/constant eligible candidate NEVER certifies `PBO = 0.0`!"""
    t_idx = np.arange(80, dtype=np.float64)
    a = ((-1.0) ** t_idx) / 128.0
    for col_b in (np.zeros(80, dtype=np.float64), np.full(80, 0.001, dtype=np.float64)):
        res = W3C.evaluate_gp01_filtered_embargoed_cscv(
            np.column_stack([a, col_b]),
            candidate_names=["A", "CASH"],
            gp01_eligible_mask=[True, True],
            n_splits_s=8,
            horizon_bars=2,
            embargo_bars=2,
        )
        assert res["status"] == "DEGENERATE_ELIGIBLE_CANDIDATE"
        assert res["pbo"] is None
        assert res["degenerate_eligible_candidates"] == ["CASH"]

    # Partial zero-variance splits are skipped (never substituted with `-1e9`)!
    b_sparse = np.zeros(80, dtype=np.float64)
    b_sparse[:10] = ((-1.0) ** np.arange(10)) * 0.01
    res_sp = W3C.evaluate_gp01_filtered_embargoed_cscv(
        np.column_stack([a, b_sparse]),
        candidate_names=["A", "SPARSE"],
        gp01_eligible_mask=[True, True],
        n_splits_s=8,
        horizon_bars=2,
        embargo_bars=2,
    )
    assert res_sp["status"] != "OK" and res_sp["n_degenerate_splits"] > 0


def test_t03_g02_dsr_fail_closed_on_nan_crash_day_and_counts() -> None:
    """`T03-G02`: marking a `-50%` crash day `NaN` fails closed instead of inflating DSR!"""
    r_base = np.array([0.003 + 0.01 * ((-1.0) ** i) for i in range(100)], dtype=np.float64)
    r_crash = np.concatenate([r_base, np.array([-0.50])])
    r_nan = np.concatenate([r_base, np.array([np.nan])])

    s_crash = W3C.evaluate_dual_honest_dsr_ledger(
        r_crash, family="F1", n_trials_family_register=2, n_eff_corr_within_run=2.0
    )
    assert s_crash["dsr_family_register"] < 0.20
    assert s_crash["n_calendar"] == 101 and s_crash["n_eligible"] == 101
    assert s_crash["n_missing"] == 0 and s_crash["n_scored"] == 101

    with pytest.raises(ValueError, match="MISSING_ELIGIBLE_DSR_RETURN"):
        W3C.evaluate_dual_honest_dsr_ledger(
            r_nan, family="F1", n_trials_family_register=2, n_eff_corr_within_run=2.0
        )
    # Explicit `eligible_mask` excluding non-eligible session works cleanly & reports ledger counts
    elig = np.ones(101, dtype=bool)
    elig[-1] = False
    s_el = W3C.evaluate_dual_honest_dsr_ledger(
        r_nan,
        family="F1",
        n_trials_family_register=2,
        n_eff_corr_within_run=2.0,
        eligible_mask=elig,
    )
    assert s_el["dsr_family_register"] > 0.99
    assert s_el["n_calendar"] == 101 and s_el["n_eligible"] == 100 and s_el["n_missing"] == 0


def test_t03_g03_aurc_const_u_false_at_n15000_and_vol_strata_tol() -> None:
    """`T03-G03`: constant `u=0` at `N=15,000` is NEVER `strict_monotone=True` or vol-positive!"""
    n = 15_000
    loss_bin = np.zeros(n, dtype=np.float64)
    loss_bin[:4635] = 1.0
    unc_zero = np.zeros(n, dtype=np.float64)
    vol_ramp = np.linspace(0.01, 0.05, n, dtype=np.float64)
    res = W3C.evaluate_selective_prediction_aurc_v2(loss_bin, unc_zero, aleatoric_vol=vol_ramp)
    assert res["strict_proper_loss_monotone"] is False
    assert res["vol_conditioned_control"]["within_vol_strata_positive"] is False
    assert abs(res["risk_coverage_curve"]["0.10"] - (4635.0 / n)) < 1e-14


def test_t04_p0_01_conformal_is_core_strict_bool_and_state_atomicity() -> None:
    """`T04-P0-01`: `is_core=[1.0, NaN]` raises `TypeError` before advancing clock or state!"""
    tr = W3C.OnlineLag2QuantileConformalV2(n_groups=1, eta=0.10)
    aids = np.array([7, 8], dtype=np.int64)
    q0 = np.zeros((2, 9), dtype=np.float64)
    mu = np.zeros((2,), dtype=np.float64)
    sc = np.array([0.02, 0.02], dtype=np.float64)

    b_core_before = tr.b_core.copy()
    delta_tail_before = tr.delta_b_tail.copy()
    last_day_before = tr._last_day
    sess_idx_before = tr._session_idx

    # Non-bool float/NaN and int masks MUST raise `TypeError` with zero state mutation
    for bad_core in (np.array([1.0, np.nan]), np.array([1, 0], dtype=np.int64)):
        with pytest.raises(TypeError, match="CONFORMAL_IS_CORE_DTYPE_ERROR"):
            tr.issue_and_register(
                cur_day=17340,
                mat_day=17344,
                q_base_9=q0,
                mu_a=mu,
                scale_s=sc,
                asset_ids=aids,
                is_core=bad_core,
            )
        assert np.array_equal(tr.b_core, b_core_before)
        assert np.array_equal(tr.delta_b_tail, delta_tail_before)
        assert len(tr._ring) == 0 and tr.n_registered == 0
        assert tr._last_day == last_day_before and tr._session_idx == sess_idx_before

    # Wrong-shape bool mask `(2, 1)` MUST raise `ValueError` with zero state mutation
    with pytest.raises(ValueError, match="CONFORMAL_IS_CORE_SHAPE_MISMATCH"):
        tr.issue_and_register(
            cur_day=17340,
            mat_day=17344,
            q_base_9=q0,
            mu_a=mu,
            scale_s=sc,
            asset_ids=aids,
            is_core=np.array([[True], [False]], dtype=bool),
        )
    assert len(tr._ring) == 0 and tr.n_registered == 0 and tr._session_idx == sess_idx_before

    # Follow-up valid bool mask succeeds cleanly with exact Core Q50 (-0.001, 0-bps Tail leak!)
    tr.issue_and_register(
        cur_day=17340,
        mat_day=17344,
        q_base_9=q0,
        mu_a=mu,
        scale_s=sc,
        asset_ids=aids,
        is_core=np.array([True, False], dtype=bool),
    )
    tr.update_matured(
        cur_day=17344,
        realized_by_origin_day={
            17340: (aids, np.array([-0.01, +0.01], dtype=np.float64)),
        },
        cur_session_idx=2,
    )
    out_next = tr.issue_and_register(
        cur_day=17344,
        mat_day=17348,
        q_base_9=q0,
        mu_a=mu,
        scale_s=sc,
        asset_ids=aids,
        is_core=np.array([True, False], dtype=bool),
        origin_session_idx=2,
        mat_session_idx=4,
    )
    assert abs(float(tr.b_core[0, 4]) - (-0.05)) < 1e-12
    assert abs(float(out_next["quantiles_9"][0, 4]) - (-0.001)) < 1e-12


def test_t04_p0_02_exit_uid_maps_strict_bool_terminal_and_order_invariance() -> None:
    """`T04-P0-02`: exit UID maps reject NaN/str terminal certs, dup UIDs, & non-canonical keys."""

    def _run_exit(exit_gap: Any, exit_td: Any) -> np.ndarray:
        sessions = [
            {
                "day_int": 17340,
                "asset_ids": np.array([7], dtype=np.int64),
                "sim_real_o2c_ret": np.array([0.01], dtype=np.float64),
            },
            {
                "day_int": 17341,
                "asset_ids": np.array([99], dtype=np.int64),
                "sim_real_exit_gap_by_uid": exit_gap,
                "sim_real_exit_terminal_delist_by_uid": exit_td,
            },
            {
                "day_int": 17342,
                "asset_ids": np.array([99], dtype=np.int64),
                "sim_real_o2c_ret": np.array([0.0], dtype=np.float64),
            },
        ]
        return W3C.extract_executable_h_o2o_cal_rl_returns(sessions)[0]

    # Exact valid terminal certifications (canonical int AND string `"7"`)
    assert float(_run_exit({7: -1.0}, {7: True})[0]) == -1.0
    assert float(_run_exit({"7": -1.0}, {"7": True})[0]) == -1.0
    assert np.isnan(float(_run_exit({7: -1.0}, {7: False})[0]))
    assert np.isnan(float(_run_exit({7: -1.0}, None)[0]))

    # Hostile non-bool terminal values (`NaN`, `"False"`, `1`, `None`) MUST raise `TypeError`
    for bad_td in ({7: float("nan")}, {7: "False"}, {7: 1}, {7: None}):
        with pytest.raises(TypeError, match="EXIT_TERMINAL_DTYPE_ERROR"):
            _run_exit({7: -1.0}, bad_td)
    # Even when `exit_gap` is `None`, malformed `exit_terminal` fails closed immediately
    with pytest.raises(TypeError, match="EXIT_TERMINAL_DTYPE_ERROR"):
        _run_exit(None, {7: "False"})

    # Duplicate normalized UIDs (`7` vs `"7"`) fail closed regardless of insertion order!
    for dup_gap in ({7: 0.04, "7": -1.0}, {"7": -1.0, 7: 0.04}):
        with pytest.raises(ValueError, match="DUPLICATE_NORMALIZED_UID"):
            _run_exit(dup_gap, {7: True})
    with pytest.raises(ValueError, match="DUPLICATE_NORMALIZED_UID"):
        _run_exit({7: -1.0}, {7: True, "7": False})

    # Isolated leading-zero / negative-zero non-canonical strings MUST raise `KEY_FORMAT_ERROR`
    # in BOTH `exit_gap` and `exit_terminal` (while canonical `"0"` remains accepted).
    for non_canon in ("07", "0007", "00", "-0", "-07", "-00"):
        with pytest.raises(ValueError, match="KEY_FORMAT_ERROR"):
            _run_exit({non_canon: -1.0}, {7: True})
        with pytest.raises(ValueError, match="KEY_FORMAT_ERROR"):
            _run_exit({7: -1.0}, {non_canon: True})
    assert np.isnan(float(_run_exit({"0": 0.02}, {"0": False})[0]))

    # Non-Mapping, float/bool/malformed keys, and bool gap values all fail closed!
    with pytest.raises(TypeError, match="INVALID_EXIT_MAP"):
        _run_exit([0.04], None)
    with pytest.raises(TypeError, match="INVALID_EXIT_MAP"):
        _run_exit({7: 0.04}, [True])
    with pytest.raises(TypeError, match="KEY_DTYPE_ERROR"):
        _run_exit({7.9: 0.04}, None)
    with pytest.raises(TypeError, match="KEY_DTYPE_ERROR"):
        _run_exit({True: 0.04}, None)
    with pytest.raises(ValueError, match="KEY_FORMAT_ERROR"):
        _run_exit({"7.0": 0.04}, None)
    with pytest.raises(TypeError, match="EXIT_GAP_DTYPE_ERROR"):
        _run_exit({7: True}, None)
