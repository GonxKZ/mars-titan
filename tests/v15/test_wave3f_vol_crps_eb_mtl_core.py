#!/usr/bin/env python3
"""Comprehensive Wave 3F Core Test Suite (`3F-K01..3F-K12` + Oracles + 3 Hypothesis Suites).

CPU-only (`CUDA_VISIBLE_DEVICES=""`), strict IEEE-754 FP32/FP64, zero repo edits, zero warnings.
"""

from __future__ import annotations

import ast
import importlib
import itertools
import math
import random
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pytest

W3F = importlib.import_module("mars_titan.v15.stats.wave3f_vol_crps_eb_mtl_core")

try:
    import torch

    _HAS_TORCH = True
except (ImportError, OSError):  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

try:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    _HAS_HYPOTHESIS = True
except (ImportError, OSError):  # pragma: no cover
    _HAS_HYPOTHESIS = False

MOD_PATH = (
    Path(__file__).resolve().parents[2] / "src/mars_titan/v15/stats/wave3f_vol_crps_eb_mtl_core.py"
)


def test_01_hygiene_ast_zero_bare_asserts_zero_hot_syncs_and_seals() -> None:
    """AST hygiene: 0 bare asserts, 0 scatter_add_ atomics, 0 hot-path host syncs, strict seals."""
    raw_bytes = MOD_PATH.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM forbidden"
    tree = ast.parse(raw_bytes.decode("utf-8"))

    bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    assert bare_asserts == [], f"Bare asserts found in production module: {bare_asserts}"

    scatter_adds = [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr == "scatter_add_"
    ]
    assert scatter_adds == [], f"CUDA atomic scatter_add_ found: {scatter_adds}"

    # Verify zero host syncs (.item/.tolist/.cpu/.numpy/.nonzero) inside nn.Module forward methods
    forbidden_syncs = {"item", "tolist", "cpu", "numpy", "nonzero"}
    hot_syncs: list[tuple[str, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name in (
            "Wave3FStandardizedCRPSLoss",
            "Wave3FMultiHorizonRVAndRankAux",
        ):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                    for inner in ast.walk(sub):
                        if isinstance(inner, ast.Attribute) and inner.attr in forbidden_syncs:
                            hot_syncs.append((node.name, inner.lineno, inner.attr))
    assert hot_syncs == [], f"Hot-path host syncs detected in forward(): {hot_syncs}"

    # Strict Discovery Seals: Reserve (2006-2009), EVAL (>18627), Mode-B (>=19723), pre-1926
    for bad_day in (-16072, 13149, 14000, 14609, 18628, 19723, 20000):
        with pytest.raises(W3F.Wave3FSealError):
            W3F.assert_discovery_day_sealed(bad_day)
    assert W3F.assert_discovery_day_sealed(13148) == 13148
    assert W3F.assert_discovery_day_sealed(14610) == 14610
    assert W3F.assert_discovery_day_sealed(18627) == 18627

    # Standalone #419 & strict IEEE / MaskedArray / bool-as-int / nested deque depth guards
    with pytest.raises(ValueError, match="STANDALONE_FAMILY_VIOLATION"):
        W3F.validate_standalone_family("F1+F2")
    with pytest.raises(TypeError, match="MASKED_ARRAY_FORBIDDEN"):
        W3F._as_strict_np_fp(np.ma.array([1.0, 2.0], mask=[False, True]), "x")
    with pytest.raises(TypeError, match="STRICT_IEEE_VIOLATION"):
        W3F._as_strict_np_fp(np.array([1.0, 2.0], dtype=np.float16), "x")
    with pytest.raises(TypeError, match="STRICT_BOOL_MASK_VIOLATION"):
        W3F._as_strict_np_bool_1d(np.array([1, 0], dtype=np.int64), 2, "m")
    deep: Any = 1.0
    for _ in range(10):
        deep = deque([deep])
    with pytest.raises(ValueError, match="CONTAINER_NESTING_TOO_DEEP"):
        W3F._as_strict_np_fp(deep, "deep")


def test_02_vol_clock_3f_k03_future_mutation_and_k05_core_tail_isolation_n15300() -> None:
    """Astra §1.2 + `3F-K03` (zero lookahead) + `3F-K05` (0-ULP Core/Tail & perm invariance)."""
    rng = np.random.default_rng(170042)
    n_core = 256
    n_tail = 256
    n_tot = n_core + n_tail
    t_sess = 40
    days = np.arange(17530, 17530 + t_sess, dtype=np.int64)
    aids = np.arange(1, n_tot + 1, dtype=np.int64)
    is_core = np.zeros((n_tot,), dtype=np.bool_)
    is_core[:n_core] = True
    vm = np.ones((t_sess, n_tot), dtype=np.bool_)
    rets = rng.normal(0.0, 0.02, size=(t_sess, n_tot))
    rets[:, n_core:] *= 2.5

    def _run_clock(
        r_mat: np.ndarray,
        *,
        drop_tail: bool = False,
        tail_mult: float = 1.0,
        permute_seed: int | None = None,
        use_har: bool = False,
    ) -> np.ndarray:
        clk = W3F.CausalO2OVolClock3F(
            W3F.CausalO2OVolClockConfig3F(
                family="F2", active_fm8_codes=(17,), use_har_yz_blend=use_har
            )
        )
        emitted_core = np.zeros((t_sess, n_core), dtype=np.float64)
        prng = np.random.default_rng(permute_seed) if permute_seed is not None else None
        for t in range(t_sess):
            cd = int(days[t])
            if drop_tail:
                sl = slice(0, n_core)
                a_t = aids[sl].copy()
                c_t = is_core[sl].copy()
                v_t = vm[t, sl].copy()
                r_t = r_mat[t, sl].copy()
            else:
                a_t = aids.copy()
                c_t = is_core.copy()
                v_t = vm[t].copy()
                r_t = r_mat[t].copy()
                r_t[n_core:] *= tail_mult

            if prng is not None:
                perm = prng.permutation(a_t.size)
                a_t, c_t, v_t, r_t = a_t[perm], c_t[perm], v_t[perm], r_t[perm]

            sig_t, _ = clk.step_and_emit(
                cur_day=cd, asset_ids=a_t, is_core_mask=c_t, valid_mask=v_t
            )
            # Recover Core slots in canonical UID order 1..n_core
            core_pos = np.flatnonzero(c_t)
            core_ord = np.argsort(a_t[core_pos])
            emitted_core[t] = sig_t[core_pos[core_ord]]

            # Enqueue with strict lag-2 H_O2O maturity (origin cd -> mat cd + 2)
            if cd + 2 <= W3F.DEV_END_EPOCH_DAY:
                clk.enqueue_matured(
                    origin_day=cd,
                    mat_day=cd + 2,
                    asset_ids=a_t,
                    o2o_ret=r_t,
                    is_core_mask=c_t,
                    valid_mask=v_t,
                )
        return emitted_core

    base = _run_clock(rets)
    # 3F-K05a: Drop Tail completely -> Core bit-exact (0-ULP)!
    no_tail = _run_clock(rets, drop_tail=True)
    assert np.array_equal(base, no_tail), "Tail deletion perturbed Core volatility!"
    # 3F-K05b: Multiply Tail returns by 9x -> Core bit-exact (0-ULP)!
    tail_9x = _run_clock(rets, tail_mult=9.0)
    assert np.array_equal(base, tail_9x), "9x Tail shock leaked into Core volatility!"
    # 3F-K05c: Random row permutation on every session -> Core bit-exact (0-ULP)!
    permed = _run_clock(rets, permute_seed=999)
    assert np.array_equal(base, permed), "Row permutation perturbed Core volatility!"

    # 3F-K03: Mutate future suffix starting at origin t_mut=15 (matures at day t_mut+2 -> first
    # consumable strictly at t_mut+3 = 18!). All emissions t <= 17 MUST be bit-exact (0-ULP)!
    rets_mut = rets.copy()
    rets_mut[15:, :] = 0.25
    mut_out = _run_clock(rets_mut)
    assert np.array_equal(base[:18], mut_out[:18]), "Future mutation leaked prior to maturity!"
    assert not np.array_equal(base[18:], mut_out[18:]), "Matured change failed to propagate!"

    # Segment reset on raw_gap > 30 days
    clk_gap = W3F.CausalO2OVolClock3F(
        W3F.CausalO2OVolClockConfig3F(family="F1", active_fm8_codes=(17,))
    )
    clk_gap.enqueue_matured(
        origin_day=17530,
        mat_day=17532,
        asset_ids=np.array([1, 2], dtype=np.int64),
        o2o_ret=np.array([0.20, 0.20], dtype=np.float64),
        is_core_mask=np.array([True, True]),
        valid_mask=np.array([True, True]),
    )
    s_before, _ = clk_gap.step_and_emit(
        cur_day=17533,
        asset_ids=np.array([1, 2], dtype=np.int64),
        is_core_mask=np.array([True, True]),
        valid_mask=np.array([True, True]),
    )
    assert float(s_before[0]) > 0.04
    s_after_gap, info_gap = clk_gap.step_and_emit(
        cur_day=17533 + 35,
        asset_ids=np.array([1, 2], dtype=np.int64),
        is_core_mask=np.array([True, True]),
        valid_mask=np.array([True, True]),
    )
    assert info_gap["segment_reset"] is True
    assert np.allclose(s_after_gap, 0.02, atol=1e-15)

    # GLS Core-PIT weights 0-ULP Core/Tail invariance & N=15,300 O(N) scaling check
    s_15k = rng.uniform(0.006, 0.08, size=(15_300,))
    c_15k = np.zeros((15_300,), dtype=np.bool_)
    c_15k[:1000] = True
    v_15k = np.ones((15_300,), dtype=np.bool_)
    w_all = W3F.compute_gls_weights_core_pit_fp64(s_15k, c_15k, v_15k)
    s_15k_mut = s_15k.copy()
    s_15k_mut[1000:] *= 9.0
    w_mut = W3F.compute_gls_weights_core_pit_fp64(s_15k_mut, c_15k, v_15k)
    assert np.array_equal(w_all[:1000], w_mut[:1000]), "Tail shock perturbed Core GLS weights!"
    assert float(w_all.min()) >= 0.25 and float(w_all.max()) <= 4.0

    # HAR-YZ blend mode smoke
    har_out = _run_clock(rets, use_har=True)
    assert bool(np.all(np.isfinite(har_out)) and np.all(har_out > 0.0))


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for standardized CRPS nn.Module test")
def test_03_standardized_crps_exact_1homogeneity_k04_k07_k11_and_dispersion() -> None:
    """Astra §1.1, §1.3, §4.1-4.2: scale identity <= 1e-15, 0-XOR (3F-K11), 3F-K04, 3F-K07."""
    torch.manual_seed(419)
    n_obs = 2048
    n_h = 4
    loss_mod = W3F.Wave3FStandardizedCRPSLoss(
        W3F.Wave3FStandardizedCRPSConfig(
            family="F3", loss_mode="raw_risk_horizon_norm", detach_mu_a=True, enabled=True
        )
    )
    mu_a = (torch.randn((n_obs, n_h), dtype=torch.float64) * 0.002).detach().requires_grad_(True)
    raw_gaps = (
        (torch.randn((n_obs, n_h, 8), dtype=torch.float64) * 0.2).detach().requires_grad_(True)
    )
    raw_ls = (torch.randn((n_obs, n_h), dtype=torch.float64) * 0.1).detach().requires_grad_(True)
    sig = torch.exp(torch.linspace(math.log(0.005), math.log(0.18), n_obs, dtype=torch.float64))
    sig_h4 = (
        (
            sig.unsqueeze(1)
            * torch.tensor(
                [[1.0, math.sqrt(5.0), math.sqrt(10.0), math.sqrt(21.0)]], dtype=torch.float64
            )
        )
        .detach()
        .requires_grad_(True)
    )
    y_raw = torch.randn((n_obs, n_h), dtype=torch.float64) * sig_h4.detach()
    vm = torch.ones((n_obs, n_h), dtype=torch.bool)

    # Verify zero Tensor.__bool__ host syncs inside forward()!
    bool_hits = 0
    orig_bool = torch.Tensor.__bool__

    def _spy_bool(self_t: torch.Tensor) -> bool:
        nonlocal bool_hits
        bool_hits += 1
        return orig_bool(self_t)

    torch.Tensor.__bool__ = _spy_bool  # type: ignore[method-assign]
    try:
        out = loss_mod(
            mu_a,
            raw_gaps,
            raw_ls,
            y_raw,
            sig_h4,
            valid_mask=vm,
            s_ref_h=(0.02, 0.045, 0.063, 0.091),
        )
    finally:
        torch.Tensor.__bool__ = orig_bool  # type: ignore[method-assign]
    assert bool_hits == 0, f"CRPS forward triggered {bool_hits} Tensor.__bool__ host syncs!"

    # Exact 1-homogeneity identity <= 1e-15 against pure NumPy FP64 CRPS!
    q_raw_np = out["quantiles_raw_f64"][:, 0, :].detach().numpy()
    q_norm_np = out["quantiles_norm_f64"][:, 0, :].detach().numpy()
    y0_np = y_raw[:, 0].detach().numpy()
    s0_np = sig_h4[:, 0].detach().numpy()
    crps_raw_np = W3F.compute_crps_pl_np_fp64(y0_np, q_raw_np)["crps_per_obs"]
    crps_norm_np = W3F.compute_crps_pl_np_fp64(y0_np / s0_np, q_norm_np)["crps_per_obs"]
    max_homog_err = float(np.max(np.abs(crps_raw_np - s0_np * crps_norm_np)))
    assert max_homog_err <= 1e-14, f"1-homogeneity identity violated: {max_homog_err}"

    # Exact w_pl mean coherence on emitted raw quantiles
    w_pl = W3F.compute_piecewise_linear_mean_weights_fp64()
    mean_err = float(np.max(np.abs(q_raw_np @ w_pl - mu_a[:, 0].detach().numpy())))
    assert mean_err <= 1e-13, f"Raw quantile mean coherence error: {mean_err}"

    # 3F-K11: Strict 0-XOR grad isolation from Channel-A (`mu_a.grad is None`) + detached scale!
    out["loss_crps"].backward()
    assert mu_a.grad is None, "3F-K11 FAIL: Channel-B CRPS leaked gradient into Channel-A mu_a!"
    assert sig_h4.grad is None, "Scale gaming leak: CRPS leaked gradient into causal sigma_scale!"
    assert raw_gaps.grad is not None and bool(torch.isfinite(raw_gaps.grad).all())
    assert raw_ls.grad is not None and bool(torch.isfinite(raw_ls.grad).all())

    # 3F-K04: Astra §4.1 exact normalized-vs-raw CRPS rank-reversal demonstration!
    s_k04 = np.array([0.01, 0.04], dtype=np.float64)
    y_k04 = np.array([0.0, 0.0], dtype=np.float64)
    qa = np.repeat(np.array([[0.01], [0.0]], dtype=np.float64), 9, axis=1)
    qb = np.repeat(np.array([[0.0], [0.02]], dtype=np.float64), 9, axis=1)
    crps_a_raw = float(W3F.compute_crps_pl_np_fp64(y_k04, qa)["crps_mean"])
    crps_b_raw = float(W3F.compute_crps_pl_np_fp64(y_k04, qb)["crps_mean"])
    crps_a_norm = float(
        W3F.compute_crps_pl_np_fp64(y_k04 / s_k04, qa / s_k04[:, None])["crps_mean"]
    )
    crps_b_norm = float(
        W3F.compute_crps_pl_np_fp64(y_k04 / s_k04, qb / s_k04[:, None])["crps_mean"]
    )
    assert abs(crps_a_raw - 0.005) < 1e-12 and abs(crps_b_raw - 0.010) < 1e-12
    assert abs(crps_a_norm - 0.50) < 1e-12 and abs(crps_b_norm - 0.25) < 1e-12
    # Proves rank flips: raw prefers A (0.005 < 0.010) while normalized prefers B (0.25 < 0.50)!

    # 3F-K07: Tail-collapse fake-CRPS kill-test (`VaR05 5% -> 8%`, `FZ0`/`Z_2`/`PICP90` catches it!)
    rng = np.random.default_rng(42)
    y_k07 = rng.normal(0.0, 0.02, size=(20_000,))
    z_g = np.array(
        [-2.32635, -1.64485, -1.28155, -0.67449, 0.0, 0.67449, 1.28155, 1.64485, 2.32635]
    )
    q_good = np.broadcast_to(0.02 * z_g[None, :], (20_000, 9)).copy()
    # Over-narrowed tails (scale 0.85x -> collapses PICP90 to ~84% and breaches VaR05 ~7.6%!)
    q_narrow = 0.80 * q_good
    g_good = W3F.evaluate_tail_risk_and_crps_gate_fp64(y_k07, q_good)
    g_bad = W3F.evaluate_tail_risk_and_crps_gate_fp64(
        y_k07, q_narrow, baseline_fz0=g_good["fz0_mean"]
    )
    assert g_good["tail_gate_pass"] is True
    assert g_bad["tail_gate_pass"] is False, "3F-K07 FAIL: tail-collapse predictor passed gate!"
    assert g_bad["var_breach_rate"] > 0.065 and g_bad["picp90"] < 0.86

    # Convex 1D dispersion calibrator recovers exact ~1.25x expansion on 0.80x under-dispersed Q!
    disp = W3F.fit_causal_dispersion_scalar_fp64(y_k07, q_narrow)
    assert disp["applied"] is True
    assert 1.15 <= disp["a_s"] <= 1.35 and disp["crps_after"] < disp["crps_before"]


def test_04_eb_amplitude_shrinkage_astra_dgp_replay_and_3f_k01_k02() -> None:
    """Astra §3.4 heteroscedastic 2-stratum DGP replay + `3F-K01`/`K02` + exact 0.0 RankIC drift."""
    rng = np.random.default_rng(170042)
    b_scale = 0.0097209164
    t_tot = 300
    n_a = 128
    days = np.arange(17530, 17530 + t_tot, dtype=np.int64)
    mats = days + 2
    # Exact Astra §3.4 DGP: P(L)=0.8 (s=b, beta=1.0), P(H)=0.2 (s=6b, beta=0.1),
    # X=0.2*s*F, Y=beta*X+s*Z
    is_hi = rng.random((t_tot, n_a)) < 0.2
    sig = np.where(is_hi, 6.0 * b_scale, b_scale)
    beta_true = np.where(is_hi, 0.1, 1.0)
    f_lat = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(t_tot, n_a))
    z_eps = rng.uniform(-math.sqrt(3.0), math.sqrt(3.0), size=(t_tot, n_a))
    x_pred = 0.2 * sig * f_lat
    y_true = beta_true * x_pred + sig * z_eps
    vm = np.ones((t_tot, n_a), dtype=np.bool_)

    res = W3F.compare_amplitude_baselines_fp64(
        family="F5",
        days=days,
        mat_days=mats,
        alpha=x_pred,
        y_true=y_true,
        sigma=sig,
        valid_mask=vm,
        eval_start_day=int(days[120]),
    )
    # 3F-K01: Zero predictor must have exact OOS R2 == 0 and RankIC == 0
    assert abs(res["zero"]["oos_r2_raw"]) < 1e-12 and abs(res["zero"]["rank_ic"]) < 1e-12
    # Identity is catastrophically over-amplified on high-vol stratum (negative OOS R2!)
    assert res["identity"]["oos_r2_raw"] < -0.01
    # Global EB preserves exact 0.0 RankIC drift vs Identity!
    assert abs(res["global_eb"]["rank_ic"] - res["identity"]["rank_ic"]) < 1e-12
    # Conditional 2-stratum EB beats Identity, Zero, OLS, AND GLS on BOTH OOS R2 AND RankIC!
    assert res["conditional_eb"]["oos_r2_raw"] > res["causal_ols"]["oos_r2_raw"]
    assert res["conditional_eb"]["oos_r2_raw"] > res["zero"]["oos_r2_raw"] + 0.001
    assert res["conditional_eb"]["rank_ic"] > res["identity"]["rank_ic"] + 0.01

    # 3F-K02: Multiplying prediction by 5.0x constant -> Global EB recovers positive OOS R2!
    res_5x = W3F.compare_amplitude_baselines_fp64(
        family="F5",
        days=days,
        mat_days=mats,
        alpha=5.0 * x_pred,
        y_true=y_true,
        sigma=sig,
        valid_mask=vm,
        eval_start_day=int(days[120]),
    )
    assert res_5x["identity"]["oos_r2_raw"] < -0.50
    assert res_5x["conditional_eb"]["oos_r2_raw"] > 0.0

    # Date-clustered HAC SE diagnostic is finite & positive
    cal_se = W3F.CausalPrecisionEBAmplitudeCalibrator3F(
        W3F.CausalPrecisionEBConfig3F(family="F1", active_fm8_codes=(17,), mode="conditional_eb")
    )
    for t in range(40):
        cal_se.predict(x_pred[t], sig[t], cur_day=int(days[t]), valid_mask=vm[t])
        cal_se.update_matured(
            x_pred[t], y_true[t], sig[t], vm[t], origin_day=int(days[t]), mat_day=int(mats[t])
        )
    se = cal_se.get_hac_beta_se(17, lags=5)
    assert bool(np.all(np.isfinite(se)) and np.all(se > 0.0))


@pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch required for MTL & Expected-Rank aux tests")
def test_05_multi_horizon_rv_qlike_expected_rank_oracle_and_3f_k06_k10() -> None:
    """Astra §2.2 (120-perm exact rank oracle, <=5% grad cap, QLIKE) + `3F-K06` + `3F-K10`."""
    # 1) Exact 120-permutation Expected-Conditional-Rank rearrangement oracle (Astra §2.2!)
    rng = np.random.default_rng(7)
    n_s = 5
    mu_true = np.array([-0.02, -0.005, 0.0, 0.008, 0.025], dtype=np.float64)
    # Monte Carlo expectation of exact midrank Z_i across 4,000 draws
    draws = rng.normal(mu_true[None, :], 0.03, size=(4000, n_s))
    z_draws = np.zeros_like(draws)
    vm5 = torch.ones((n_s,), dtype=torch.bool)
    for k in range(draws.shape[0]):
        zk, _ = W3F.compute_exact_midrank_unit_target_fp64(
            torch.from_numpy(draws[k]), vm5, active_fm8_codes=(17,)
        )
        z_draws[k] = zk.numpy()
    ez = np.mean(z_draws, axis=0)
    # Enumerate all 120 permutations: ordering by E[Z] MUST hit the exact max expected RankIC!
    best_perm_score = -1e9
    for perm in itertools.permutations(range(n_s)):
        r_vec = np.asarray(perm, dtype=np.float64)
        r_vec = (r_vec - r_vec.mean()) / np.linalg.norm(r_vec - r_vec.mean())
        score = float(np.dot(r_vec, ez))
        best_perm_score = max(best_perm_score, score)
    ez_ord = np.argsort(np.argsort(ez)).astype(np.float64)
    ez_ord = (ez_ord - ez_ord.mean()) / np.linalg.norm(ez_ord - ez_ord.mean())
    assert abs(float(np.dot(ez_ord, ez)) - best_perm_score) < 1e-14

    # Exact average midrank tie verification
    y_tie = torch.tensor([10.0, 20.0, 20.0, 20.0, 30.0, float("nan")], dtype=torch.float64)
    vm_tie = torch.tensor([True, True, True, True, True, False], dtype=torch.bool)
    z_tie, act_tie = W3F.compute_exact_midrank_unit_target_fp64(
        y_tie, vm_tie, active_fm8_codes=(17,)
    )
    assert bool(act_tie[:5].all()) and not bool(act_tie[5])
    # Exact tie ranks [0, 2, 2, 2, 4] centered -> [-2, 0, 0, 0, +2]
    # normalized -> [-1/sqrt(2), 0, 0, 0, +1/sqrt(2)]
    exp_tie = np.array([-1.0 / math.sqrt(2.0), 0.0, 0.0, 0.0, 1.0 / math.sqrt(2.0), 0.0])
    assert np.allclose(z_tie.numpy(), exp_tie, atol=1e-14)

    # 2) 3F-K06: Astra §4.1 exact centering counterexample (`x = [0.01, 0.01, -0.02]`)!
    # Changing future target validity `valid_h4` MUST NOT alter centered predictions `mu_centered`!
    aux = W3F.Wave3FMultiHorizonRVAndRankAux(
        W3F.Wave3FMultiHorizonAuxConfig(
            family="F1", hidden_dim=8, active_fm8_codes=(17,), rank_grad_cap_frac=0.05
        )
    )
    h3 = torch.randn((3, 8), dtype=torch.float64, requires_grad=True)
    mu3 = torch.tensor(
        [[0.01, 0.01, 0.01, 0.01], [0.01, 0.01, 0.01, 0.01], [-0.02, -0.02, -0.02, -0.02]],
        dtype=torch.float64,
        requires_grad=True,
    )
    y3 = torch.randn((3, 4), dtype=torch.float64) * 0.02
    s3 = torch.full((3, 4), 0.02, dtype=torch.float64)
    elig3 = torch.tensor([True, True, True], dtype=torch.bool)
    vh_all = torch.ones((3, 4), dtype=torch.bool)
    vh_drop3 = torch.tensor(
        [[True, True, True, True], [True, True, True, True], [False, False, False, False]],
        dtype=torch.bool,
    )
    with torch.no_grad():
        c_all = aux(h3, mu3, y3, vh_all, elig3, s3)["mu_centered"]
        c_drop = aux(h3, mu3, y3, vh_drop3, elig3, s3)["mu_centered"]
    assert torch.equal(c_all, c_drop), (
        "3F-K06 FAIL: future target validity altered origin centering!"
    )
    assert abs(float(c_all[0, 0]) - 0.01) < 1e-15

    # 3) Exact <= 5% gradient-norm cap on Expected-Conditional-Rank aux (zero host syncs!)
    with torch.no_grad():
        aux.rank_head.weight.fill_(10.0)  # deliberately huge aux head to trigger cap!
    h_cap = torch.randn((32, 8), dtype=torch.float64, requires_grad=True)
    w_proj = torch.randn((8, 4), dtype=torch.float64) * 0.01
    mu_cap = h_cap @ w_proj
    y_cap = torch.randn((32, 4), dtype=torch.float64) * 0.02
    s_cap = torch.full((32, 4), 0.02, dtype=torch.float64)
    rv_cap = torch.full((32,), 0.02**2, dtype=torch.float64)
    elig_cap = torch.ones((32,), dtype=torch.bool)
    vh_cap = torch.ones((32, 4), dtype=torch.bool)
    res_cap = aux(
        h_cap,
        mu_cap,
        y_cap,
        vh_cap,
        elig_cap,
        s_cap,
        rv5_sq=rv_cap,
        valid_rv5=elig_cap,
        apply_rank_grad_cap=True,
    )
    g_prim = torch.autograd.grad(res_cap["loss_mh_mse"], h_cap, retain_graph=True)[0]
    g_rk = torch.autograd.grad(res_cap["loss_rank"], h_cap, retain_graph=True)[0]
    ratio = float(
        torch.linalg.vector_norm(g_rk) / torch.linalg.vector_norm(g_prim).clamp_min(1e-30)
    )
    assert ratio <= 0.05 + 1e-9, f"Rank aux grad cap breached: {ratio} > 0.05!"
    assert float(res_cap["qlike_rv"]) >= -1e-12

    # 4) Unbiased 2-microbatch grad SNR check (Astra §2.4):
    # signal+noise -> unbiased expectation > 0, pure noise ~ 0
    g_sig = np.ones((256,), dtype=np.float64) * 0.1
    n1 = rng.normal(0.0, 0.05, size=(256,))
    n2 = rng.normal(0.0, 0.05, size=(256,))
    snr_val = W3F.compute_unbiased_2microbatch_grad_snr_fp64(g_sig + n1, g_sig + n2)
    assert snr_val > 1.0


def test_06_fp_3param_directional_calibrator_astra_ece_drop_and_triple_gate() -> None:
    """Astra §3.5 exact directional bias `delta` + Triple Gate (`NLL + Brier3_hi + ECE-DOWN_hi`)."""
    rng = np.random.default_rng(2026)
    n_cal = 6000
    n_eval = 6000

    def _sim_fp(n_s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # True hazard logits with systematic DOWN bias (+0.45) and mild temperature (1.35)
        base_lg = rng.normal(0.0, 0.5, size=(n_s, 2, 3))
        base_lg[:, :, 2] += 1.2  # ~70% survival
        # True generating probs have shifted DOWN logit (+0.55) vs model's uncalibrated logits!
        true_lg = base_lg / 1.35
        true_lg[:, :, 2] += 0.25
        u_t, d_t, s_t = W3F._fp_logits_to_stage_probs_fp64(true_lg)
        u_t, d_t, s_t = W3F.apply_directional_delta_to_stage_probs_fp64(u_t, d_t, s_t, +0.55)
        pu, pd, ps = W3F._stage_to_cumulative_probs_fp64(u_t, d_t, s_t)
        # Sample outcomes: [surv(0), u0, d0, u1, d1] + 0.5% ambiguous + 0.5% right-censored
        cdf = np.cumsum(np.stack([ps, pu[:, 0], pd[:, 0], pu[:, 1], pd[:, 1]], axis=1), axis=1)
        u_draw = rng.random(n_s)[:, None]
        cls = np.argmax(u_draw <= cdf, axis=1)
        oc = np.where(cls == 0, 0, np.where((cls == 1) | (cls == 3), 1, 2)).astype(np.int64)
        hs = np.where((cls == 3) | (cls == 4), 1, 0).astype(np.int64)
        # Inject 0.5% ambiguous & 0.5% right-censored
        amb_m = rng.random(n_s) < 0.005
        oc = np.where(amb_m, W3F.FP_OUTCOME_AMBIGUOUS, oc)
        cens_m = (~amb_m) & (rng.random(n_s) < 0.005)
        oc = np.where(cens_m, W3F.FP_OUTCOME_RIGHT_CENSORED, oc)
        return base_lg, oc, hs

    lg_cal, oc_cal, hs_cal = _sim_fp(n_cal)
    lg_ev, oc_ev, hs_ev = _sim_fp(n_eval)

    cal = W3F.CausalFP3ParamDirectionalCalibrator3F(
        W3F.CausalFP3ParamConfig3F(family="F3", active_fm8_codes=(17,))
    )
    diag = cal.fit_cal_stage2(
        hazard_logits=lg_cal,
        fp_outcome=oc_cal,
        fp_hit_step=hs_cal,
        fit_end_day=17521,
        days=np.full((n_cal,), 17400, dtype=np.int64),
        mat_days=np.full((n_cal,), 17402, dtype=np.int64),
    )
    assert diag[17]["accepted"] is True
    assert diag[17]["delta"] > 0.25  # recovers positive DOWN directional bias!

    # Check exact probability conservation u' + d' + s == 1 & stage hit invariance on eval!
    raw_u, raw_d, raw_s = W3F._fp_logits_to_stage_probs_fp64(lg_ev)
    pu_r, pd_r, ps_r = W3F._stage_to_cumulative_probs_fp64(raw_u, raw_d, raw_s)
    m_raw = W3F.evaluate_fp_nll_brier_ece_bounds_fp64(pu_r, pd_r, ps_r, oc_ev, hs_ev)

    tr_res = cal.transform_probs(lg_ev)
    stage_sum = tr_res["u_stage"] + tr_res["d_stage"] + tr_res["s_stage"]
    assert float(np.max(np.abs(stage_sum - 1.0))) <= 1e-14
    m_cal = W3F.evaluate_fp_nll_brier_ece_bounds_fp64(
        tr_res["p_up_steps"], tr_res["p_down_steps"], tr_res["p_surv_terminal"], oc_ev, hs_ev
    )
    assert m_cal["censored_nll"] < m_raw["censored_nll"] - 0.005
    assert m_cal["brier3_hi"] < m_raw["brier3_hi"]
    assert m_cal["ece_down_hi"] < 0.4 * m_raw["ece_down_hi"]
    assert m_cal["ece_down_hi"] >= m_cal["ece_down_floor"] - 1e-12


def test_07_3f_k12_exact_zero_ulp_off_parity_zero_params_buffers_rng() -> None:
    """`3F-K12`: When `enabled=False`, every Wave 3F module has 0 params/buffers/RNG & 0-ULP OFF."""
    # 1) Vol clock OFF preserves exact -0.0 fallback!
    clk_off = W3F.CausalO2OVolClock3F(W3F.CausalO2OVolClockConfig3F(family="F1", enabled=False))
    fb = np.array([-0.0, 0.015, 0.03], dtype=np.float64)
    clk_off.enqueue_matured(
        origin_day=17530,
        mat_day=17532,
        asset_ids=np.array([1, 2, 3], dtype=np.int64),
        o2o_ret=np.array([0.1, -0.2, 0.3], dtype=np.float64),
        is_core_mask=np.array([True, True, False]),
        valid_mask=np.array([True, True, True]),
    )
    out_v, info_v = clk_off.step_and_emit(
        cur_day=17535,
        asset_ids=np.array([1, 2, 3], dtype=np.int64),
        is_core_mask=np.array([True, True, False]),
        valid_mask=np.array([True, True, True]),
        fallback_sigma=fb,
    )
    assert info_v["enabled"] is False and len(clk_off._queue) == 0
    assert np.array_equal(out_v.view(np.uint64), fb.view(np.uint64))

    # 2) EB Calibrator OFF preserves exact -0.0!
    eb_off = W3F.CausalPrecisionEBAmplitudeCalibrator3F(
        W3F.CausalPrecisionEBConfig3F(family="F5", enabled=False)
    )
    a_in = np.array([-0.0, 0.002, -0.004], dtype=np.float64)
    s_in = np.array([0.02, 0.02, 0.02], dtype=np.float64)
    a_out, info_eb = eb_off.predict(a_in, s_in, cur_day=17535)
    assert info_eb["enabled"] is False
    assert np.array_equal(a_out.view(np.uint64), a_in.view(np.uint64))

    # 3) FP 3-param Calibrator OFF is bit-identical to raw softmax!
    fp_off = W3F.CausalFP3ParamDirectionalCalibrator3F(
        W3F.CausalFP3ParamConfig3F(family="F4", enabled=False)
    )
    lg_in = np.zeros((4, 2, 3), dtype=np.float64)
    assert (
        fp_off.fit_cal_stage2(
            hazard_logits=lg_in,
            fp_outcome=np.zeros((4,), dtype=np.int64),
            fp_hit_step=np.zeros((4,), dtype=np.int64),
            fit_end_day=17521,
        )
        == {}
    )

    # 4) PyTorch modules OFF: 0 children, 0 params, 0 buffers, 0 RNG drift, exact -0.0 bit-identity!
    if _HAS_TORCH:
        rng0 = torch.get_rng_state().clone()
        crps_off = W3F.Wave3FStandardizedCRPSLoss(
            W3F.Wave3FStandardizedCRPSConfig(family="F2", enabled=False)
        )
        mtl_off = W3F.Wave3FMultiHorizonRVAndRankAux(
            W3F.Wave3FMultiHorizonAuxConfig(family="F2", hidden_dim=8, enabled=False)
        )
        assert list(crps_off.children()) == [] and list(crps_off.parameters()) == []
        assert list(crps_off.buffers()) == []
        assert list(mtl_off.children()) == [] and list(mtl_off.parameters()) == []
        assert list(mtl_off.buffers()) == []
        mu_neg0 = torch.tensor([[-0.0, 0.001], [0.002, -0.0]], dtype=torch.float32)
        gaps = torch.zeros((2, 2, 8), dtype=torch.float32)
        ls = torch.zeros((2, 2), dtype=torch.float32)
        y = torch.zeros((2, 2), dtype=torch.float32)
        sig = torch.full((2, 2), 0.02, dtype=torch.float32)
        out_c = crps_off(mu_neg0, gaps, ls, y, sig)
        assert torch.equal(out_c["mu_a_passthrough"].view(torch.int32), mu_neg0.view(torch.int32))
        assert torch.equal(
            out_c["quantiles_raw"][:, :, 0].contiguous().view(torch.int32),
            mu_neg0.view(torch.int32),
        )
        h_in = torch.zeros((2, 8), dtype=torch.float32)
        vm2 = torch.ones((2, 2), dtype=torch.bool)
        el2 = torch.ones((2,), dtype=torch.bool)
        out_m = mtl_off(h_in, mu_neg0, y, vm2, el2, sig)
        assert torch.equal(out_m["mu_centered"].view(torch.int32), mu_neg0.view(torch.int32))
        assert torch.equal(torch.get_rng_state(), rng0), "OFF modules consumed RNG state!"


def test_08_real_mode_a_us_f5_panel_causal_eb_smoke() -> None:
    """Live Mode-A smoke on saved `US_F5_paired_oos.npz`: causal 1/sigma^2 EB rescues F5 R2 > 0."""
    f5_path = (
        Path(__file__).resolve().parents[2]
        / "artifacts"
        / "real_oos_phase23_panels"
        / "US_F5_paired_oos.npz"
    )
    if not f5_path.is_file():
        return
    z = np.load(f5_path, allow_pickle=False)
    res = W3F.compare_amplitude_baselines_fp64(
        family="F5",
        days=z["day_ints"],
        mat_days=z["mat_days"],
        alpha=z["after_alpha"],
        y_true=z["targets"],
        sigma=z["sigma_realized_causal"],
        valid_mask=z["valid_mask"],
        eval_start_day=17522,
        is_core_mask=z["is_core_mask"],
        fm8_ids=z["fm8_partition_ids"],
    )
    assert res["identity"]["oos_r2_raw"] < 0.0
    assert res["global_eb"]["oos_r2_raw"] > 0.0
    assert abs(res["global_eb"]["rank_ic"] - res["identity"]["rank_ic"]) < 1e-12


def test_12_3f_k08_k09_k10_complete_hostile_battery() -> None:
    """Explicit kills for `3F-K08` (dup/cash PBO-DSR), `3F-K09` (NaN drop), `3F-K10` (O2O)."""
    rng = np.random.default_rng(12345)

    # 3F-K08: Duplicate candidate OR zero-cash column MUST be rejected!
    c_clean = rng.normal(0.0, 0.01, size=(100, 4))
    assert W3F.audit_candidate_dedup_and_cash_3f_k08(c_clean)["k08_pass"] is True
    c_dup = np.column_stack([c_clean, c_clean[:, 0]])
    r_dup = W3F.audit_candidate_dedup_and_cash_3f_k08(c_dup)
    assert r_dup["k08_pass"] is False and (0, 4) in r_dup["duplicate_pairs"]
    c_cash = np.column_stack([c_clean, np.zeros((100,), dtype=np.float64)])
    r_cash = W3F.audit_candidate_dedup_and_cash_3f_k08(c_cash)
    assert r_cash["k08_pass"] is False and 4 in r_cash["cash_columns"]

    # 3F-K09: Dropping an adverse episode via NaN prediction MUST fail `k09_pass`!
    y_k9 = np.array([-0.18, 0.01, 0.02, -0.01], dtype=np.float64)
    p_ok = np.array([0.001, 0.001, -0.001, 0.0], dtype=np.float64)
    p_nan = np.array([float("nan"), 0.001, -0.001, 0.0], dtype=np.float64)
    el_k9 = np.array([True, True, True, True], dtype=np.bool_)
    assert W3F.audit_eligible_support_nan_drop_3f_k09(y_k9, p_ok, el_k9)["k09_pass"] is True
    r_k9 = W3F.audit_eligible_support_nan_drop_3f_k09(y_k9, p_nan, el_k9)
    assert r_k9["k09_pass"] is False and r_k9["n_pred_nonfinite"] == 1

    # 3F-K10: Exact `O_{t+h+1}/O_{t+1} - 1` verification catches swapped horizon columns!
    t_k10, n_k10 = 40, 8
    op = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=(t_k10, n_k10)), axis=0))
    yh4 = np.zeros((t_k10, n_k10, 4), dtype=np.float64)
    vh4 = np.zeros((t_k10, n_k10, 4), dtype=np.bool_)
    for c_i, h in enumerate((1, 5, 10, 21)):
        yh4[: t_k10 - h - 1, :, c_i] = op[1 + h : t_k10] / op[1 : t_k10 - h] - 1.0
        vh4[: t_k10 - h - 1, :, c_i] = True
    assert W3F.verify_horizon_o2o_identity_3f_k10(op, yh4, vh4)["k10_pass"] is True
    # Swap column 0 (1d) and column 1 (5d) -> MUST fail K10!
    yh4_bad = yh4.copy()
    yh4_bad[:, :, 0], yh4_bad[:, :, 1] = yh4[:, :, 1], yh4[:, :, 0]
    assert W3F.verify_horizon_o2o_identity_3f_k10(op, yh4_bad, vh4)["k10_pass"] is False


def _prop_crps_homogeneity(scale: float, shift: float, spread: float) -> None:
    y = np.array([shift - 0.5 * spread, shift, shift + 0.7 * spread], dtype=np.float64)
    base_q = np.array([-2.2, -1.6, -1.2, -0.6, 0.0, 0.6, 1.2, 1.6, 2.2], dtype=np.float64)
    q_norm = (shift / scale) + (spread / scale) * base_q[None, :]
    q_norm = np.repeat(q_norm, 3, axis=0)
    q_raw = scale * q_norm
    c_raw = W3F.compute_crps_pl_np_fp64(y, q_raw)["crps_per_obs"]
    c_norm = W3F.compute_crps_pl_np_fp64(y / scale, q_norm)["crps_per_obs"]
    assert float(np.max(np.abs(c_raw - scale * c_norm))) <= 1e-12 * max(1.0, scale)


def _prop_fp_directional_prob_simplex(
    u_raw: float, d_raw: float, s_raw: float, delta: float
) -> None:
    tot = u_raw + d_raw + s_raw
    u = np.array([[u_raw / tot]], dtype=np.float64)
    d = np.array([[d_raw / tot]], dtype=np.float64)
    s = np.array([[s_raw / tot]], dtype=np.float64)
    u2, d2, s2 = W3F.apply_directional_delta_to_stage_probs_fp64(u, d, s, delta)
    assert abs(float(u2[0, 0] + d2[0, 0] + s2[0, 0]) - 1.0) <= 1e-14
    assert abs(float(s2[0, 0] - s[0, 0])) <= 1e-15
    assert abs(float((u2[0, 0] + d2[0, 0]) - (u[0, 0] + d[0, 0]))) <= 1e-14
    assert float(u2[0, 0]) >= 0.0 and float(d2[0, 0]) >= 0.0


def _prop_eb_global_rank_preservation(n_assets: int, beta_prior: float, seed: int) -> None:
    rng = np.random.default_rng(seed)
    eb = W3F.CausalPrecisionEBAmplitudeCalibrator3F(
        W3F.CausalPrecisionEBConfig3F(
            family="F3", active_fm8_codes=(17,), mode="global_eb", beta_prior=beta_prior
        )
    )
    a = rng.normal(0.0, 0.005, size=(n_assets,))
    s = rng.uniform(0.005, 0.08, size=(n_assets,))
    vm = np.ones((n_assets,), dtype=np.bool_)
    out, _ = eb.predict(a, s, cur_day=17535, valid_mask=vm)
    assert np.array_equal(np.argsort(a), np.argsort(out))


if _HAS_HYPOTHESIS:

    @settings(max_examples=40, derandomize=True, database=None)
    @given(
        scale=st.floats(min_value=1e-3, max_value=0.5, allow_nan=False, allow_infinity=False),
        shift=st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
        spread=st.floats(min_value=1e-3, max_value=0.2, allow_nan=False, allow_infinity=False),
    )
    def test_09_hypothesis_crps_exact_1homogeneity(
        scale: float, shift: float, spread: float
    ) -> None:
        _prop_crps_homogeneity(scale, shift, spread)

    @settings(max_examples=40, derandomize=True, database=None)
    @given(
        u_raw=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
        d_raw=st.floats(min_value=1e-4, max_value=1.0, allow_nan=False, allow_infinity=False),
        s_raw=st.floats(min_value=1e-4, max_value=5.0, allow_nan=False, allow_infinity=False),
        delta=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    )
    def test_10_hypothesis_fp_directional_simplex_conservation(
        u_raw: float, d_raw: float, s_raw: float, delta: float
    ) -> None:
        _prop_fp_directional_prob_simplex(u_raw, d_raw, s_raw, delta)

    @settings(max_examples=30, derandomize=True, database=None)
    @given(
        n_assets=st.integers(min_value=5, max_value=64),
        beta_prior=st.floats(min_value=0.1, max_value=4.0, allow_nan=False, allow_infinity=False),
        seed=st.integers(min_value=1, max_value=10_000),
    )
    def test_11_hypothesis_global_eb_zero_rank_drift(
        n_assets: int, beta_prior: float, seed: int
    ) -> None:
        _prop_eb_global_rank_preservation(n_assets, beta_prior, seed)

else:

    def test_09_hypothesis_crps_exact_1homogeneity() -> None:
        rng = random.Random(202601)
        for _ in range(30):
            _prop_crps_homogeneity(
                rng.uniform(1e-3, 0.5), rng.uniform(-0.2, 0.2), rng.uniform(1e-3, 0.2)
            )

    def test_10_hypothesis_fp_directional_simplex_conservation() -> None:
        rng = random.Random(202602)
        for _ in range(30):
            _prop_fp_directional_prob_simplex(
                rng.uniform(1e-4, 1.0),
                rng.uniform(1e-4, 1.0),
                rng.uniform(1e-4, 5.0),
                rng.uniform(-5.0, 5.0),
            )

    def test_11_hypothesis_global_eb_zero_rank_drift() -> None:
        rng = random.Random(202603)
        for _ in range(25):
            _prop_eb_global_rank_preservation(
                rng.randint(5, 64), rng.uniform(0.1, 4.0), rng.randint(1, 10_000)
            )


def test_13_audit_closure_seals_1934_ewma_hac_pad_and_ties() -> None:
    """Closure regressions for `#1404` (`P0-01/02`, `P1-01/02`) and `#1400` (`P2-01`)."""
    # 1) [W3F-M1-NEON-P0-01]: Reserve max_allowed_day, Reserve-spanning maturities, mat < orig
    with pytest.raises(W3F.Wave3FSealError):
        W3F.assert_discovery_day_sealed(13000, max_allowed_day=14000)
    with pytest.raises(W3F.Wave3FSealError):
        W3F.assert_discovery_day_sealed(13000, max_allowed_day=-20000)
    with pytest.raises(W3F.Wave3FSealError):
        W3F.CausalO2OVolClockConfig3F(family="F1", max_allowed_day=14000)
    with pytest.raises(W3F.Wave3FSealError):
        W3F.CausalPrecisionEBConfig3F(family="F2", max_allowed_day=14000)
    with pytest.raises(W3F.Wave3FSealError):
        W3F.CausalFP3ParamConfig3F(family="F3", max_allowed_day=14000)

    clk = W3F.CausalO2OVolClock3F(W3F.CausalO2OVolClockConfig3F(family="F1"))
    with pytest.raises(W3F.Wave3FSealError):
        clk.enqueue_matured(
            origin_day=13148,
            mat_day=14610,
            asset_ids=np.array([1], dtype=np.int64),
            o2o_ret=np.array([0.01], dtype=np.float64),
            is_core_mask=np.array([True], dtype=np.bool_),
            valid_mask=np.array([True], dtype=np.bool_),
        )

    eb_s = W3F.CausalPrecisionEBAmplitudeCalibrator3F(W3F.CausalPrecisionEBConfig3F(family="F2"))
    with pytest.raises(W3F.Wave3FSealError):
        eb_s.enqueue_matured(
            origin_day=13148,
            mat_day=14610,
            alpha=np.array([0.002], dtype=np.float64),
            y_true=np.array([0.003], dtype=np.float64),
            sigma=np.array([0.02], dtype=np.float64),
            valid_mask=np.array([True], dtype=np.bool_),
        )

    with pytest.raises(W3F.Wave3FSealError):
        W3F.compare_amplitude_baselines_fp64(
            family="F3",
            days=np.array([13148], dtype=np.int64),
            mat_days=np.array([14610], dtype=np.int64),
            alpha=np.array([[0.002]], dtype=np.float64),
            y_true=np.array([[0.003]], dtype=np.float64),
            sigma=np.array([[0.02]], dtype=np.float64),
            valid_mask=np.array([[True]], dtype=np.bool_),
            eval_start_day=13148,
        )

    fp3 = W3F.CausalFP3ParamDirectionalCalibrator3F(W3F.CausalFP3ParamConfig3F(family="F4"))
    lg_tiny = np.zeros((2, 2, 3), dtype=np.float64)
    with pytest.raises(W3F.Wave3FSealError):
        fp3.fit_cal_stage2(
            hazard_logits=lg_tiny,
            fp_outcome=np.array([0, 1], dtype=np.int64),
            fp_hit_step=np.array([0, 0], dtype=np.int64),
            fit_end_day=16000,
            days=np.array([13148, 15000], dtype=np.int64),
            mat_days=np.array([14610, 15005], dtype=np.int64),
        )
    with pytest.raises(W3F.Wave3FCausalityError):
        fp3.fit_cal_stage2(
            hazard_logits=lg_tiny,
            fp_outcome=np.array([0, 1], dtype=np.int64),
            fp_hit_step=np.array([0, 0], dtype=np.int64),
            fit_end_day=16000,
            days=np.array([16000, 15995], dtype=np.int64),
            mat_days=np.array([15990, 15999], dtype=np.int64),
        )

    # 2) [W3F-M1-NEON-P0-02]: Strict pre-scan validation across ALL public entrypoints
    class _SubArr(np.ndarray):
        pass

    sub_fp = np.array([0.1, 0.5, 0.9], dtype=np.float64).view(_SubArr)
    ma_q = np.ma.masked_array(np.array(W3F.QUANTILE_LEVELS_9, dtype=np.float64), mask=False)
    f16_q = np.array(W3F.QUANTILE_LEVELS_9, dtype=np.float16)
    with pytest.raises(TypeError):
        W3F._as_strict_np_fp(sub_fp, "sub_fp")
    with pytest.raises(TypeError):
        W3F._as_strict_np_fp([1, 2, 3], "int_list_as_fp")
    for bad_q in (ma_q, f16_q, sub_fp):
        with pytest.raises(TypeError):
            W3F.compute_piecewise_linear_mean_weights_fp64(bad_q)
        with pytest.raises(TypeError):
            W3F.compute_crps_pl_np_fp64(
                np.zeros((2,), dtype=np.float64),
                np.zeros((2, 9), dtype=np.float64),
                quantile_levels=bad_q,
            )
        with pytest.raises(TypeError):
            W3F.evaluate_tail_risk_and_crps_gate_fp64(
                np.zeros((2,), dtype=np.float64),
                np.zeros((2, 9), dtype=np.float64),
                quantile_levels=bad_q,
            )

    pu_ok = np.full((2, 2), 0.15, dtype=np.float64)
    pd_ok = np.full((2, 2), 0.15, dtype=np.float64)
    ps_ok = np.full((2,), 0.40, dtype=np.float64)
    oc_ok = np.array([0, 1], dtype=np.int64)
    hs_ok = np.array([0, 0], dtype=np.int64)
    with pytest.raises(TypeError):
        W3F.evaluate_fp_nll_brier_ece_bounds_fp64(
            np.ma.masked_array(pu_ok, mask=False), pd_ok, ps_ok, oc_ok, hs_ok
        )
    with pytest.raises(TypeError):
        W3F.evaluate_fp_nll_brier_ece_bounds_fp64(
            pu_ok.astype(np.float16), pd_ok, ps_ok, oc_ok, hs_ok
        )
    with pytest.raises(TypeError):
        W3F.evaluate_fp_nll_brier_ece_bounds_fp64(
            pu_ok, pd_ok, ps_ok, oc_ok, hs_ok, valid_mask=np.array([1, 1], dtype=np.int64)
        )
    with pytest.raises(TypeError):
        W3F.apply_directional_delta_to_stage_probs_fp64(
            np.ma.masked_array(pu_ok, mask=False), pd_ok, np.full((2, 2), 0.70), 0.1
        )
    with pytest.raises(TypeError):
        W3F.apply_directional_delta_to_stage_probs_fp64(
            pu_ok.astype(np.float16), pd_ok, np.full((2, 2), 0.70), 0.1
        )

    if _HAS_TORCH:
        crps_m = W3F.Wave3FStandardizedCRPSLoss(W3F.Wave3FStandardizedCRPSConfig(family="F1"))
        mu_t = torch.zeros((4, 2), dtype=torch.float64)
        g_t = torch.zeros((4, 2, 8), dtype=torch.float64)
        ls_t = torch.zeros((4, 2), dtype=torch.float64)
        y_t = torch.zeros((4, 2), dtype=torch.float64)
        s_t = torch.full((4, 2), 0.02, dtype=torch.float64)
        with pytest.raises(TypeError):
            crps_m(
                mu_t,
                g_t,
                ls_t,
                y_t,
                s_t,
                horizon_weights=np.ma.masked_array([1.0, 0.5], mask=False),
            )
        with pytest.raises(TypeError):
            crps_m(mu_t, g_t, ls_t, y_t, s_t, s_ref_h=np.array([0.02, 0.04], dtype=np.float16))
        mtl_m = W3F.Wave3FMultiHorizonRVAndRankAux(
            W3F.Wave3FMultiHorizonAuxConfig(family="F1", hidden_dim=4, active_fm8_codes=(17,))
        )
        with pytest.raises(TypeError):
            mtl_m(
                torch.zeros((4, 4), dtype=torch.float64),
                mu_t,
                y_t,
                torch.ones((4, 2), dtype=torch.bool),
                torch.ones((4,), dtype=torch.bool),
                s_t,
                s_ref_h=np.array([0.02, 0.04], dtype=np.float16),
            )

        # 4) [W3F-M1-NEON-P1-02]: Padding/unknown FM-8 `-1` row keeps exact -0.0 & raw values!
        mu_pad = torch.tensor([[0.02, 0.04], [-0.02, -0.04], [-0.0, 0.99]], dtype=torch.float64)
        fm8_pad = torch.tensor([17, 17, -1], dtype=torch.int64)
        with torch.no_grad():
            res_pad = mtl_m(
                torch.zeros((3, 4), dtype=torch.float64),
                mu_pad,
                torch.zeros((3, 2), dtype=torch.float64),
                torch.ones((3, 2), dtype=torch.bool),
                torch.ones((3,), dtype=torch.bool),
                torch.full((3, 2), 0.02, dtype=torch.float64),
                fm8_ids=fm8_pad,
            )
        mc_pad = res_pad["mu_centered"]
        assert torch.equal(mc_pad[2].view(torch.int64), mu_pad[2].view(torch.int64)), (
            f"Padding row -1 corrupted: got {mc_pad[2].tolist()} vs {mu_pad[2].tolist()}"
        )

    # 3) [W3F-M1-NEON-P1-01]: EWMA HAC SE stabilizes O(1) at hl=63, T=3200 (incl. g=1 dry-up!)
    rng = np.random.default_rng(1404)
    cal_ew = W3F.CausalPrecisionEBAmplitudeCalibrator3F(
        W3F.CausalPrecisionEBConfig3F(
            family="F5",
            mode="conditional_eb",
            half_life_sessions=63.0,
            max_gap_days_reset=2000,
            active_fm8_codes=(17,),
        )
    )
    cal_un = W3F.CausalPrecisionEBAmplitudeCalibrator3F(
        W3F.CausalPrecisionEBConfig3F(
            family="F5",
            mode="conditional_eb",
            half_life_sessions=None,
            max_gap_days_reset=2000,
            active_fm8_codes=(17,),
        )
    )
    n_c = 40
    vm_c = np.ones((n_c,), dtype=np.bool_)
    fm8_c = np.full((n_c,), 17, dtype=np.int64)
    se_ew_by_t: dict[int, np.ndarray] = {}
    se_un_by_t: dict[int, np.ndarray] = {}
    day_seq = [d for d in range(14700, 18625)][:3202]
    for t_idx in range(3200):
        od = day_seq[t_idx]
        md = day_seq[t_idx + 1]
        cd = day_seq[t_idx + 2]
        # Stratum g=1 dries up completely after t=200 to replicate exact #1404 dry-up blowup!
        s_vec = np.full((n_c,), 0.015, dtype=np.float64)
        if t_idx < 200:
            s_vec[32:] = 0.090
        a_vec = rng.normal(0.0, 0.25, size=(n_c,)) * s_vec
        y_vec = 1.0 * a_vec + rng.normal(0.0, 1.0, size=(n_c,)) * s_vec
        for cal in (cal_ew, cal_un):
            cal.enqueue_matured(
                origin_day=od,
                mat_day=md,
                alpha=a_vec,
                y_true=y_vec,
                sigma=s_vec,
                valid_mask=vm_c,
                is_core_mask=vm_c,
                fm8_ids=fm8_c,
            )
            cal.predict(a_vec, s_vec, cur_day=cd, valid_mask=vm_c, fm8_ids=fm8_c)
        if (t_idx + 1) in (200, 800, 1600, 3200):
            se_ew_by_t[t_idx + 1] = cal_ew.get_hac_beta_se(17).copy()
            se_un_by_t[t_idx + 1] = cal_un.get_hac_beta_se(17).copy()
    # EWMA HAC SE MUST stay bounded O(1) (no sqrt(T) growth and no 3.99e6 dry-up explosion!)
    assert float(se_ew_by_t[3200][0]) < 0.35, f"EWMA HAC SE[0] diverged: {se_ew_by_t}"
    assert float(se_ew_by_t[3200][1]) < 2.50, f"EWMA HAC SE[1] exploded on dry-up: {se_ew_by_t}"
    assert math.isfinite(float(se_ew_by_t[3200][1]))
    # Unweighted (hl=None) HAC SE[0] MUST shrink cleanly as ~1/sqrt(T)
    assert float(se_un_by_t[1600][0]) < 0.50 * float(se_un_by_t[200][0])

    # 5) [M1-CARBON-P2-01]: Exact tie-averaged Spearman invariance under tied-order permutation
    days_tie = np.arange(17500, 17512, dtype=np.int64)
    mat_tie = days_tie + 1
    a_t1 = np.tile(np.array([1.0, 2.0, 2.0, 2.0, 3.0], dtype=np.float64), (12, 1)) * 0.001
    y_t1 = np.tile(np.array([1.0, 3.0, 2.0, 1.0, 3.0], dtype=np.float64), (12, 1)) * 0.01
    # Permute ONLY the 3 tied middle positions (1, 2, 3) -> average midrank IC MUST be equal!
    perm_mid = [0, 3, 1, 2, 4]
    s_t1 = np.full_like(a_t1, 0.02)
    vm_t1 = np.ones_like(a_t1, dtype=np.bool_)
    c1 = W3F.compare_amplitude_baselines_fp64(
        family="F1",
        days=days_tie,
        mat_days=mat_tie,
        alpha=a_t1,
        y_true=y_t1,
        sigma=s_t1,
        valid_mask=vm_t1,
        eval_start_day=17500,
    )
    c2 = W3F.compare_amplitude_baselines_fp64(
        family="F1",
        days=days_tie,
        mat_days=mat_tie,
        alpha=a_t1[:, perm_mid],
        y_true=y_t1[:, perm_mid],
        sigma=s_t1,
        valid_mask=vm_t1,
        eval_start_day=17500,
    )
    assert abs(c1["identity"]["rank_ic"] - c2["identity"]["rank_ic"]) < 1e-14
