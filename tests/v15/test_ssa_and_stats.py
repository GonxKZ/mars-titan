"""Exhaustive Tier A Unit, Differential FP64, Causality, and Property Tests for V15 SSA & Stats.

Covers:
1. ``exact_numerics.py``: Neumaier/Kahan/TwoSum/TwoProd/DD64, Welford mean/var/cov + Chan merge,
   stable LSE/softmax with all-``-inf`` guards, exact ``enabled=False => 0.00e+00`` drift checks.
2. ``TemporalSSA`` (``T-SSA``): FP64 differential parity ``<= 1e-6 * max(1, ||V||_inf)``,
   ``enabled=False => 0.000e+00``, Single-Zero ``W_out=0`` step-0 identity + step-1 live grads,
   strict ``block_end_avail_ts_ns <= decision_ts_ns`` causality (incl. partial-block & ancestor
   tree invariance vs ``56.25`` naive leak positive control), ``T=4096`` subquadratic execution.
3. ``CrossSectionalSSA`` (``CS-SSA``): FP64 parity ``<= 1e-6 * max(1, ||V||_inf)``,
   ``enabled=False => 0.000e+00``, Single-Zero step-0/1 grad flow, exact ``0.0`` permutation
   equivariance under tied scores, hard ``FM-8`` ``(market_id, instrument_type)`` isolation,
   systemic crash ``rho -> 1`` survival (``100%`` vs ``0%``), causal lead-lag ring buffer,
   and OOM-free ``N = 10,370`` CPU FP32 benchmark.
4. ``StatCertificationEngineV15``: zero-``arch``/zero-``statsmodels`` proof, Lo (2002) exact
   witness ``4.37594975`` & sign preservation, joint HAC Sharpe SE, ``DSR-EO`` discrete atom
   exactness vs Monte Carlo, ``DSR-LS`` Gumbel parameterization & effective trials, ``SPA``/
   ``RC``/``StepM`` null calibration & power, ``WWZ26`` martingale validity & Pass #3–#5 edge
   cases, ``FZ0`` strict positivity & consistency, ``CRPS_mix`` ruin atom propriety, and
   exact discrete-atom Euler CVaR ``{0,0,0,10} -> 5.0``.
5. ``RCPS`` / ``LTT`` / ``CA-OCRC``: Empirical-Bernstein UCB/p-value bijection, finite-sample
   embargoed-block risk control, ``>= 95%`` selective precision regime with abstention, and
   delayed-feedback maturity causality.
6. ``PurgedScalerV15``: zero-purge rejection, zero horizon-boundary leakage, ``FM-8`` 70/30
   single-market isolation, and QuantMind ``|z| >= 8`` saturation drop from ``> 45%`` to
   ``< 1%`` with ``mask_shape=[2]`` + ``asinh`` + non-tautological ``IQR_z`` & rank check.
"""

from __future__ import annotations

import ast
import math
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from mars_titan.v15.kernels.exact_numerics import (
    WelfordOnlineCovariance,
    WelfordOnlineStats,
    assert_fp64_parity,
    assert_zero_drift_disabled,
    dd64_add,
    dd64_add_dd,
    kahan_sum_fp64,
    neumaier_sum_fp64,
    stable_log_softmax_fp64,
    stable_logsumexp_fp64,
    stable_softmax_fp64,
    two_prod_f64,
    two_sum,
    two_sum_reduce_fp64,
    welford_cov_fp64,
    welford_mean_var_fp64,
)
from mars_titan.v15.kernels.ssa_cross_sectional import (
    CausalLeadLagRingBuffer,
    CrossSectionalSSA,
    cross_sectional_ssa_fp64_reference,
)
from mars_titan.v15.kernels.ssa_temporal import (
    TemporalSSA,
    _compute_hi_leaves_nlogn,
    dense_masked_attention_fp64_reference,
    sealed_branch_a_node_budget,
    temporal_ssa_fp64_reference,
    tiled_fp32_fp64_softmax_twosum_attn,
    tiled_fp32_fp64_softmax_twosum_gathered_attn,
)
from mars_titan.v15.stats.certification_v15 import (
    CANONICAL_19Q_GRID,
    CERT_MIN_BOOTSTRAP_REPLICATES,
    EULER_MASCHERONI,
    StatCertificationEngineV15,
    acerbi_tasche_es,
    crps_mix_with_ruin,
    dsr_dependent_bootstrap,
    dsr_eo,
    dsr_ls,
    effective_trials_from_correlation,
    euler_cvar_attribution,
    fz0_loss,
    hansen_spa_test,
    lo_2002_eta_from_acf,
    lo_2002_sharpe,
    politis_romano_variance,
    quantile_quadrature_weights,
    romano_wolf_stepm,
    sample_autocorrelations_fp64,
    sharpe_hac_se,
    shiryaev_roberts_e_detector,
    white_rc_test,
    wwz26_e_backtest,
    wwz26_e_backtest_raw_diagnostic,
    wwz26_e_value,
)
from mars_titan.v15.stats.purged_scaler_v15 import (
    CERT_MIN_EMBARGO_SESSIONS,
    GATE_QM3_MAX_SATURATION_RATE,
    MIN_VALID_TS_NS,
    FM8TierASplitSpec,
    PurgedScalerV15,
    build_single_market_purged_split,
)
from mars_titan.v15.stats.selective_conformal import (
    EMPIRICAL_DEPENDENCE_SCREEN_NOTE,
    CAOCRCController,
    DependenceAssumption,
    LTTCalibrator,
    RCPSCalibrator,
    clopper_pearson_pvalue,
    clopper_pearson_ucb,
    embargoed_block_means,
    embargoed_session_block_indices,
    empirical_bernstein_pvalue,
    empirical_bernstein_ucb,
    evaluate_selective_regime,
    hoeffding_pvalue,
    hoeffding_ucb,
)

# ===========================================================================
# 1. Exact Numerics Tests
# ===========================================================================


class TestExactNumerics:
    def test_compensated_sums_defeat_catastrophic_cancellation(self) -> None:
        arr = np.array([1.0, 1e16, 2.0, -1e16, 0.5], dtype=np.float64)
        # Naive left-to-right float64 addition loses 1.0 and 2.0!
        naive = float(np.sum(arr))
        assert naive != 3.5

        assert neumaier_sum_fp64(arr) == 3.5
        assert two_sum_reduce_fp64(arr) == 3.5

        # Kahan handles small terms after large running sum cleanly as well.
        arr_kahan = np.array([1e8] + [1e-4] * 10000 + [-1e8], dtype=np.float64)
        assert abs(float(kahan_sum_fp64(arr_kahan)) - 1.0) <= 1e-12
        assert abs(float(neumaier_sum_fp64(arr_kahan)) - 1.0) <= 1e-12
        hi, lo = two_sum_reduce_fp64(arr_kahan, return_pair=True)
        assert abs((hi + lo) - 1.0) <= 1e-15

    def test_two_sum_two_prod_and_dd64_exactness(self) -> None:
        a = math.pi
        b = 1e-12 * math.e
        s, e = two_sum(a, b)
        assert (s - a) + e == pytest.approx(b, rel=1e-15, abs=1e-28)

        p, pe = two_prod_f64(1.0 + 2.0**-26, 1.0 + 2.0**-27)
        # Exact product = 1 + 2^-26 + 2^-27 + 2^-53; p rounds off 2^-53 into pe!
        assert pe == pytest.approx(2.0**-53, rel=0.0, abs=1e-20)
        assert p == 1.0 + 2.0**-26 + 2.0**-27

        hi, lo = dd64_add(1e16, 0.0, 1.0)
        hi, lo = dd64_add(hi, lo, -1e16)
        assert hi + lo == 1.0

        hi2, lo2 = dd64_add_dd(1e16, 0.25, -1e16, 0.75)
        assert hi2 + lo2 == 1.0

    def test_welford_online_variance_covariance_and_chan_merge(self) -> None:
        rng = np.random.default_rng(7)
        # Huge constant offset 1e9 causes naive E[x^2] - E[x]^2 to collapse catastrophically!
        offset = 1e9
        base = rng.normal(0.0, 1.5, size=(500, 4))
        x = offset + base

        m_w, v_w = welford_mean_var_fp64(x, axis=0, ddof=1)
        m_ref = offset + np.mean(base, axis=0)
        v_ref_x = np.var(x, axis=0, ddof=1)
        v_ref_base = np.var(base, axis=0, ddof=1)
        # Demonstrate naive E[x^2] - E[x]^2 completely explodes due to catastrophic cancellation!
        naive_var = np.mean(x * x, axis=0) - np.mean(x, axis=0) ** 2
        assert float(np.max(np.abs(naive_var - v_ref_base))) > 10.0

        np.testing.assert_allclose(m_w, m_ref, rtol=1e-14, atol=1e-12)
        np.testing.assert_allclose(v_w, v_ref_x, rtol=1e-12, atol=1e-12)
        # Agrees with unshifted base up to IEEE-754 representation ulp(1e9) ~ 1e-7.
        np.testing.assert_allclose(v_w, v_ref_base, rtol=1e-7, atol=1e-7)

        # Parallel Chan merge across two splits: accurate to 1e-7 even at 1e9 offset,
        # and exact to 1e-12 at moderate offset (1e5).
        w1 = WelfordOnlineStats(shape=(4,))
        w2 = WelfordOnlineStats(shape=(4,))
        w1.update_batch(x[:173])
        w2.update_batch(x[173:])
        w1.merge(w2)
        np.testing.assert_allclose(w1.variance(ddof=1), v_ref_x, rtol=1e-7, atol=1e-7)

        x_mid = 1e5 + base
        wm1, wm2 = WelfordOnlineStats(shape=(4,)), WelfordOnlineStats(shape=(4,))
        wm1.update_batch(x_mid[:173])
        wm2.update_batch(x_mid[173:])
        wm1.merge(wm2)
        np.testing.assert_allclose(
            wm1.variance(ddof=1), np.var(x_mid, axis=0, ddof=1), rtol=1e-12, atol=1e-12
        )

        # N=1 Bessel guard (never NaN or ZeroDivisionError).
        w_one = WelfordOnlineStats()
        w_one.update(42.0)
        assert w_one.variance(ddof=1) == 0.0
        assert w_one.std(ddof=1) == 0.0

        # Multivariate covariance & parallel Pebay merge.
        cov_ref_x = np.cov(x, rowvar=False, ddof=1)
        _, cov_w = welford_cov_fp64(x, ddof=1)
        np.testing.assert_allclose(cov_w, cov_ref_x, rtol=1e-11, atol=1e-11)

        c1 = WelfordOnlineCovariance(dim=4)
        c2 = WelfordOnlineCovariance(dim=4)
        c1.update_batch(x_mid[:211])
        c2.update_batch(x_mid[211:])
        c1.merge(c2)
        np.testing.assert_allclose(
            c1.covariance(ddof=1), np.cov(x_mid, rowvar=False, ddof=1), rtol=1e-11, atol=1e-11
        )

    def test_stable_lse_softmax_adversarial_and_all_masked(self) -> None:
        logits = np.array(
            [
                [-1000.0, -999.0, 1000.0],  # max at last, extreme range
                [-np.inf, -np.inf, -np.inf],  # all-masked row -> 0.0 softmax, -inf LSE!
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        lse = np.asarray(stable_logsumexp_fp64(logits, axis=-1))
        sm = stable_softmax_fp64(logits, axis=-1)
        lsm = stable_log_softmax_fp64(logits, axis=-1)

        assert lse[0] == pytest.approx(1000.0, abs=1e-12)
        assert math.isinf(lse[1]) and lse[1] < 0.0
        assert lse[2] == pytest.approx(math.log(3.0), abs=1e-14)

        assert not np.isnan(sm).any()
        np.testing.assert_allclose(sm[0], [0.0, 0.0, 1.0], atol=1e-15)
        np.testing.assert_array_equal(sm[1], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(sm[2], [1.0 / 3.0] * 3, atol=1e-15)

        assert np.all(np.isneginf(lsm[1]))
        np.testing.assert_allclose(lsm[2], [-math.log(3.0)] * 3, atol=1e-14)

    def test_zero_drift_assertion_passes_and_catches_1ulp(self) -> None:
        t0 = torch.randn(16, 8, dtype=torch.float32)
        res = assert_zero_drift_disabled(t0.clone(), t0, label="exact_clone")
        assert res.max_abs_diff == 0.0
        assert res.exact_bytes_equal is True

        t_bad = t0.clone()
        t_bad[0, 0] = torch.nextafter(t_bad[0, 0], torch.tensor(float("inf")))
        with pytest.raises(AssertionError, match="non-zero disabled drift"):
            assert_zero_drift_disabled(t_bad, t0, label="1ulp_drift")

    def test_pass2b_2b_p0_1_compensated_sums_propagate_nan_and_inf(self) -> None:
        """Astra 2B-P0-1: compensated sums must NEVER silently drop NaN or +/-inf."""
        for fn in (neumaier_sum_fp64, kahan_sum_fp64, two_sum_reduce_fp64):
            assert math.isnan(float(fn(np.array([1.0, float("nan"), 2.0], dtype=np.float64))))
            assert math.isnan(float(fn(np.array([float("inf"), float("-inf")], dtype=np.float64))))
            assert math.isnan(float(fn(np.array([float("inf"), float("nan")], dtype=np.float64))))
            pos_inf = float(fn(np.array([1.0, float("inf"), -2.0], dtype=np.float64)))
            neg_inf = float(fn(np.array([1.0, float("-inf"), 2.0], dtype=np.float64)))
            assert math.isinf(pos_inf) and pos_inf > 0.0
            assert math.isinf(neg_inf) and neg_inf < 0.0


# ===========================================================================
# 2. TemporalSSA (T-SSA) Tests
# ===========================================================================


class TestTemporalSSA:
    def test_attention_core_fp64_parity_unit_and_100x_scale(self) -> None:
        torch.manual_seed(101)
        q = torch.randn(2, 4, 64, 32, dtype=torch.float32)
        k = torch.randn(2, 4, 192, 32, dtype=torch.float32)
        v = torch.randn(2, 4, 192, 32, dtype=torch.float32)
        # Put outlier at the very last key column (adversarial max-at-last).
        k[..., -1, :] *= 3.0
        v[..., -1, :] *= 4.0
        mask = torch.rand(2, 4, 64, 192) > 0.25
        # Make row 0 completely masked to verify zero-NaN all-masked guard!
        mask[:, :, 0, :] = False

        out_fp32 = tiled_fp32_fp64_softmax_twosum_attn(q, k, v, mask, softcap=30.0, block_n=32)
        ref_fp64 = dense_masked_attention_fp64_reference(q, k, v, mask, softcap=30.0)
        assert torch.all(out_fp32[:, :, 0, :] == 0.0)
        parity = assert_fp64_parity(out_fp32, ref_fp64, tol=1e-6, scale_ref=v, label="core_unit")
        assert parity.max_abs_err <= 1e-6 * max(1.0, float(v.abs().max()))

        # Adversarial 100x scale test (§18.4.2).
        v_100 = v * 100.0
        out_100 = tiled_fp32_fp64_softmax_twosum_attn(q, k, v_100, mask, softcap=30.0, block_n=32)
        ref_100 = dense_masked_attention_fp64_reference(q, k, v_100, mask, softcap=30.0)
        parity_100 = assert_fp64_parity(
            out_100, ref_100, tol=1e-6, scale_ref=v_100, label="core_100x"
        )
        assert parity_100.max_rel_err <= 1e-6

    @pytest.mark.parametrize(
        ("force_sparse", "force_dense", "expected_mode"),
        [
            (False, False, "dense"),  # Auto-dense for T=160 <= dense_threshold=1024 (3B-P1-3)
            (True, False, "sparse"),
            (False, True, "dense"),
        ],
    )
    def test_tssa_fp64_parity_nonzero_wout_and_disabled_drift(
        self, force_sparse: bool, force_dense: bool, expected_mode: str
    ) -> None:
        torch.manual_seed(202)
        t_len = 160
        d_model = 64
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=4,
            n_kv_heads=2,
            block_size=16,
            top_k_blocks=4,
            window_size=32,
            beam_width=8,
            dense_threshold=1024,
            enabled=True,
        )
        x = torch.randn(2, t_len, d_model, dtype=torch.float32)
        ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0).expand(2, -1) * 1000
        valid = torch.ones(2, t_len, dtype=torch.bool)
        valid[0, 5:10] = False  # Simulate [ERA_ABSENT] tokens.
        surp = torch.rand(2, t_len, dtype=torch.float32)

        # 1) Step 0 Single-Zero: W_out == 0 -> literal 0.000e+00 drift vs x!
        out_step0 = mod(
            x,
            ts_avail_ns=ts,
            token_valid=valid,
            surprise_psi=surp,
            force_sparse=force_sparse,
            force_dense=force_dense,
        )
        assert_zero_drift_disabled(
            out_step0, x, label=f"tssa_step0_{expected_mode}_fs={force_sparse}"
        )

        # 2) Non-zero W_out -> full FP64 parity <= 1e-6!
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.1)

        out_disabled = mod(
            x,
            ts_avail_ns=ts,
            token_valid=valid,
            surprise_psi=surp,
            enabled=False,
            force_sparse=force_sparse,
            force_dense=force_dense,
        )
        assert_zero_drift_disabled(
            out_disabled, x, label=f"tssa_disabled_{expected_mode}_fs={force_sparse}"
        )

        out_f32, trace = mod(
            x,
            ts_avail_ns=ts,
            token_valid=valid,
            surprise_psi=surp,
            force_sparse=force_sparse,
            force_dense=force_dense,
            return_trace=True,
        )
        assert trace.mode == expected_mode
        ref_f64 = temporal_ssa_fp64_reference(
            mod,
            x,
            ts_avail_ns=ts,
            token_valid=valid,
            surprise_psi=surp,
            force_sparse=force_sparse,
            force_dense=force_dense,
            fixed_trace=trace,
        )
        parity = assert_fp64_parity(
            out_f32,
            ref_f64,
            tol=1e-6,
            scale_ref=ref_f64,
            label=f"tssa_parity_{expected_mode}_fs={force_sparse}",
        )
        assert parity.passed

    def test_tssa_single_zero_step0_to_step1_gradient_wakeup(self) -> None:
        """Single-Zero eliminates FM-5 deadlock: step 0 wakes W_out, step 1 wakes internals."""
        torch.manual_seed(303)
        mod = TemporalSSA(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            block_size=16,
            top_k_blocks=4,
            window_size=16,
            enabled=True,
        )
        opt = torch.optim.SGD(mod.parameters(), lr=0.1)
        x = torch.randn(1, 96, 32, dtype=torch.float32)
        surp = torch.rand(1, 96, dtype=torch.float32) + 0.1
        target = torch.randn(1, 96, 32, dtype=torch.float32)

        # Step 0: W_out == 0 -> exact identity, non-zero grad on W_out!
        opt.zero_grad()
        out0 = mod(x, surprise_psi=surp, force_sparse=True)
        assert_zero_drift_disabled(out0, x, label="tssa_grad_step0_id")
        loss0 = ((out0 - target) ** 2).mean()
        loss0.backward()
        assert mod.w_out.weight.grad is not None
        assert float(mod.w_out.weight.grad.norm()) > 0.0
        opt.step()

        # Step 1: W_out is now non-zero -> ALL active internal params receive finite non-zero grads!
        opt.zero_grad()
        out1 = mod(x, surprise_psi=surp, force_sparse=True)
        loss1 = ((out1 - target) ** 2).mean()
        loss1.backward()
        for name, param in mod.named_parameters():
            assert param.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad on {name}"
            assert float(param.grad.abs().max()) > 0.0, f"Dead zero grad (FM-5!) on {name}"

    def test_tssa_strict_causality_partial_block_and_tree_ancestor(self) -> None:
        """Gate_SSA_1: mutating future tokens in SAME partial block & tree ancestor => 0.000e+00!

        Also verifies the §18.7 positive control: naive partial-block mean leaks 56.2500!
        """
        # Positive control (§18.7): t=45 in block [32..63], 18 future tokens +100 -> leak 56.25.
        naive_x = np.zeros(64, dtype=np.float64)
        naive_x_mut = naive_x.copy()
        naive_x_mut[46:64] += 100.0
        naive_leak = abs(float(np.mean(naive_x_mut[32:64])) - float(np.mean(naive_x[32:64])))
        assert naive_leak == pytest.approx(56.25, abs=1e-12)

        # Build deep enough sequence (T=576, block_size=32 -> 18 leaves -> 3-level radix-4 tree:
        # 18 leaves -> 5 level-1 nodes -> 2 level-2 nodes!) so t=45 shares BOTH partial leaf
        # block 1 ([32..63]) AND boundary internal ancestors at level 1 & level 2!
        torch.manual_seed(404)
        t_len = 576
        mod = TemporalSSA(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            block_size=32,
            top_k_blocks=4,
            window_size=32,
            beam_width=4,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        x_a = torch.randn(1, t_len, 32, dtype=torch.float32)
        x_b = x_a.clone()
        t_cut = 45
        # Mutate EVERY future token s > 45 by +100.0 (including 46..63 inside same partial block!).
        x_b[:, t_cut + 1 :, :] += 100.0

        ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0) * 10
        surp_a = torch.rand(1, t_len, dtype=torch.float32)
        surp_b = surp_a.clone()
        surp_b[:, t_cut + 1 :] += 50.0
        # Also mutate immature surprise on past tokens whose matured_ts > decision_ts[t_cut]!
        smat = ts.clone()
        smat[:, 10:20] = ts[:, t_cut] + 100  # Not yet matured at t_cut!
        surp_b[:, 10:20] += 999.0

        out_a, trace_a = mod(
            x_a,
            ts_avail_ns=ts,
            decision_ts_ns=ts,
            surprise_psi=surp_a,
            surprise_matured_ts_ns=smat,
            force_sparse=True,
            return_trace=True,
        )
        out_b, trace_b = mod(
            x_b,
            ts_avail_ns=ts,
            decision_ts_ns=ts,
            surprise_psi=surp_b,
            surprise_matured_ts_ns=smat,
            force_sparse=True,
            return_trace=True,
        )

        # Prefix 0..t_cut MUST be bit-exact 0.000e+00 identical!
        assert_zero_drift_disabled(
            out_b[:, : t_cut + 1, :], out_a[:, : t_cut + 1, :], label="tssa_causal_prefix"
        )
        assert trace_a.tree_levels >= 3
        assert trace_a.selected_blocks is not None and trace_b.selected_blocks is not None
        assert torch.equal(
            trace_a.selected_blocks[:, :, : t_cut + 1, :],
            trace_b.selected_blocks[:, :, : t_cut + 1, :],
        )

    def test_tssa_edge_lengths_and_long_4096_subquadratic(self) -> None:
        torch.manual_seed(505)
        mod = TemporalSSA(
            d_model=32,
            n_heads=4,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=8,
            window_size=256,
            beam_width=16,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.05)

        for t_edge in (1, 17, 65):
            x_e = torch.randn(t_edge, 32, dtype=torch.float32)
            out_e = mod(x_e, force_sparse=True)
            assert out_e.shape == (t_edge, 32)
            assert torch.isfinite(out_e).all()

        # Long sequence T = 4096 triggers automatic sparse O(T log T) mode!
        x_long = torch.randn(1, 4096, 32, dtype=torch.float32)
        out_long, trace_long = mod(x_long, return_trace=True)
        assert trace_long.mode == "sparse"
        assert trace_long.n_leaves == 64
        assert trace_long.tree_levels == 3
        assert out_long.shape == (1, 4096, 32)
        assert torch.isfinite(out_long).all()
        assert trace_long.branch_gates is not None
        assert float(trace_long.branch_gates[..., 0].min()) >= 0.10 - 1e-6

    def test_p0_9_suffix_extension_8192_to_8193_zero_drift_and_unavailable_query_mask(self) -> None:
        """Astra P0-9 regression: appending 1 unavailable token (8192 -> 8193) gives 0.000e+00
        drift on past output (t=63 and full prefix), and unavailable query rows never leak!
        """
        d_model = 8
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            dense_threshold=1024,
            enabled=True,
        )
        # Exact Astra P0-9 configuration: past inputs = 1, W_v_cmp = W_out = I, W_v = 0,
        # zero gate logits so branch A alone drives residual delta!
        with torch.no_grad():
            mod.w_v_cmp.weight.copy_(torch.eye(d_model))
            mod.w_out.weight.copy_(torch.eye(d_model))
            mod.w_v.weight.zero_()
            for m_lin in mod.gate_mlp:
                if isinstance(m_lin, torch.nn.Linear):
                    m_lin.weight.zero_()
                    m_lin.bias.zero_()

        x_8192 = torch.ones(1, 8192, d_model, dtype=torch.float32)
        ts_8192 = torch.arange(8192, dtype=torch.int64).unsqueeze(0)
        x_8193 = torch.cat([x_8192, torch.full((1, 1, d_model), 999.0)], dim=1)
        ts_8193 = torch.cat([ts_8192, torch.tensor([[100_000]], dtype=torch.int64)], dim=1)
        dec_8193 = torch.cat([ts_8192, torch.tensor([[8192]], dtype=torch.int64)], dim=1)

        with torch.no_grad():
            out_8192 = mod(x_8192, ts_avail_ns=ts_8192, decision_ts_ns=ts_8192)
            out_8193 = mod(x_8193, ts_avail_ns=ts_8193, decision_ts_ns=dec_8193)

        # Past t=63 AND ENTIRE 0..8191 prefix MUST be bit-exact 0.000e+00 identical!
        assert float((out_8193[:, 63, :] - out_8192[:, 63, :]).abs().max()) == 0.0
        assert_zero_drift_disabled(
            out_8193[:, :8192, :], out_8192, label="p0_9_suffix_8192_to_8193"
        )
        # Trailing unavailable query row (avail=100_000 > dec=8192) MUST be zeroed (never 999)!
        assert float(out_8193[:, 8192, :].abs().max()) == 0.0

        # Also test unavailable query row masking in BOTH dense and sparse paths + FP64 parity!
        torch.manual_seed(909)
        mod_live = TemporalSSA(
            d_model=16, n_heads=2, n_kv_heads=2, block_size=16, top_k_blocks=4, window_size=16
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod_live.w_out.weight, mean=0.0, std=0.2)
        x_u1 = torch.randn(1, 48, 16, dtype=torch.float32)
        x_u2 = x_u1.clone()
        ts_u = torch.arange(48, dtype=torch.int64).unsqueeze(0) * 10
        dec_u = ts_u.clone()
        ts_u[0, 20] = 9999  # Row 20 unavailable at dec_u[20] = 200!
        x_u2[0, 20, :] = 12345.0

        for fs in (False, True):
            with torch.no_grad():
                o1, tr1 = mod_live(
                    x_u1, ts_avail_ns=ts_u, decision_ts_ns=dec_u, force_sparse=fs, return_trace=True
                )
                o2 = mod_live(x_u2, ts_avail_ns=ts_u, decision_ts_ns=dec_u, force_sparse=fs)
                ref1 = temporal_ssa_fp64_reference(
                    mod_live,
                    x_u1,
                    ts_avail_ns=ts_u,
                    decision_ts_ns=dec_u,
                    force_sparse=fs,
                    fixed_trace=tr1,
                )
            assert float(o1[0, 20, :].abs().max()) == 0.0
            assert float(o2[0, 20, :].abs().max()) == 0.0
            assert_zero_drift_disabled(o2, o1, label=f"p0_9_unavail_query_sparse={fs}")
            parity = assert_fp64_parity(o1, ref1, tol=1e-6, scale_ref=ref1, label=f"p0_9_fp64_{fs}")
            assert parity.passed

    def test_p1_6_branch_a_per_query_frontier_budget_16384_and_65536(self) -> None:
        """Astra P1-6 regression: measured per-query Branch A node counts strictly satisfy
        N_cmp_eff <= 128 + 64 * ceil(log_4(T / 4096)) at T=16,384 (<=192) and T=65,536 (<=256)!
        """
        torch.manual_seed(616)
        mod = TemporalSSA(
            d_model=16,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            enabled=True,
        )
        with torch.no_grad():
            for t_len, expected_cap in ((16_384, 192), (65_536, 256)):
                assert sealed_branch_a_node_budget(t_len) == expected_cap
                x = torch.randn(1, t_len, 16, dtype=torch.float32)
                ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0)
                t_valid = torch.ones(1, t_len, dtype=torch.bool)
                q_h = mod.w_q(x).view(1, t_len, 2, 8).transpose(1, 2)
                pyr = mod._build_radix4_pyramid(x, ts, t_valid, None, None)
                o_cmp, max_nodes, total_scored = mod._branch_a_pyramid_attention(q_h, ts, pyr)
                assert o_cmp.shape == (1, 2, t_len, 8)
                assert torch.isfinite(o_cmp).all()
                assert 0 < max_nodes <= expected_cap, (
                    f"T={t_len}: measured max_nodes={max_nodes} > cap={expected_cap}"
                )
                assert total_scored <= t_len * expected_cap

    def test_p2_6_declared_complete_final_short_leaf_vs_open_block(self) -> None:
        """Astra P2-6 regression: declared-complete short final leaf uses real constituent max ts
        (eligible at Mode A ~1.7e18 dates), whereas open trailing leaf keeps 1<<62 exclusion.
        """
        torch.manual_seed(260)
        d_model = 16
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=16,
            dense_threshold=32,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        t_len = 100  # 1 full leaf [0..63] + 1 short leaf [64..99]!
        mode_a_base = 1_700_000_000_000_000_000  # ~2023-11-14 Mode A ns timestamp (< 1<<62)
        ts = mode_a_base + torch.arange(t_len, dtype=torch.int64).unsqueeze(0) * 60_000_000_000
        dec = ts.clone()
        x = torch.randn(1, t_len, d_model, dtype=torch.float32)
        t_valid = torch.ones(1, t_len, dtype=torch.bool)
        sess = torch.zeros(1, t_len, dtype=torch.int64)

        with torch.no_grad():
            pyr_open = mod._build_radix4_pyramid(
                x, ts, t_valid, None, None, final_block_complete=False, session_ids=sess
            )
            pyr_closed = mod._build_radix4_pyramid(
                x, ts, t_valid, None, None, final_block_complete=True, session_ids=sess
            )
            # Open short leaf stays blocked at 1<<62; declared-complete short leaf has real max ts!
            assert int(pyr_open["levels_end"][0][0, 1].item()) == (1 << 62)
            assert int(pyr_closed["levels_end"][0][0, 1].item()) == int(ts[0, t_len - 1].item())

            out_closed, tr_closed = mod(
                x,
                ts_avail_ns=ts,
                decision_ts_ns=dec,
                session_ids=sess,
                force_sparse=True,
                final_block_complete=True,
                return_trace=True,
            )
            ref_closed = temporal_ssa_fp64_reference(
                mod,
                x,
                ts_avail_ns=ts,
                decision_ts_ns=dec,
                session_ids=sess,
                force_sparse=True,
                final_block_complete=True,
                fixed_trace=tr_closed,
            )
            parity = assert_fp64_parity(
                out_closed, ref_closed, tol=1e-6, scale_ref=ref_closed, label="p2_6_short_leaf"
            )
            assert parity.passed
            # At t=99 (dec == ts[99]), declared-complete short leaf IS eligible in Branch A!
            assert tr_closed.branch_a_max_nodes_per_query == 2

    def test_pass2b_p0_9_default_mode_1024_to_1025_zero_drift(self) -> None:
        """Astra Pass 2B P0-9 + Pass 3B 3B-P1-3: sealed auto-dense runs for T<=1024 AND
        per-query prefix-causal dense keeps 0..1023 at literal 0.000e+00 drift on 1024 -> 1025!
        """
        d_model = 8
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_v_cmp.weight.copy_(torch.eye(d_model))
            mod.w_out.weight.copy_(torch.eye(d_model))
            mod.w_v.weight.zero_()
            for m_lin in mod.gate_mlp:
                if isinstance(m_lin, torch.nn.Linear):
                    m_lin.weight.zero_()
                    m_lin.bias.zero_()

        x_1024 = torch.ones(1, 1024, d_model, dtype=torch.float32)
        ts_1024 = torch.arange(1024, dtype=torch.int64).unsqueeze(0)
        x_1025 = torch.cat([x_1024, torch.full((1, 1, d_model), 777.0)], dim=1)
        ts_1025 = torch.cat([ts_1024, torch.tensor([[10_000]], dtype=torch.int64)], dim=1)
        dec_1025 = torch.cat([ts_1024, torch.tensor([[1024]], dtype=torch.int64)], dim=1)

        with torch.no_grad():
            out_1024, tr_1024 = mod(
                x_1024, ts_avail_ns=ts_1024, decision_ts_ns=ts_1024, return_trace=True
            )
            out_1025, tr_1025 = mod(
                x_1025, ts_avail_ns=ts_1025, decision_ts_ns=dec_1025, return_trace=True
            )

        assert tr_1024.mode == "dense" and tr_1025.mode == "sparse"
        assert float((out_1025[:, 63, :] - out_1024[:, 63, :]).abs().max()) == 0.0
        assert_zero_drift_disabled(
            out_1025[:, :1024, :], out_1024, label="pass2b_p0_9_1024_to_1025"
        )
        with pytest.raises(ValueError, match="force_sparse=True and force_dense=True"):
            mod(x_1024[:, :16, :], force_sparse=True, force_dense=True)

    def test_pass2b_p1_6_small_block_size_budget_and_nlogn_frontier(self) -> None:
        """Astra Pass 2B P1-6: block_size=2 at T=16,384 (<=192) and T=65,536 (<=256) strictly
        satisfies sealed N_cmp_eff budget, AND O(T log L) searchsorted matches brute force!
        """
        torch.manual_seed(626)
        mod = TemporalSSA(
            d_model=16,
            n_heads=2,
            n_kv_heads=2,
            block_size=2,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            enabled=True,
        )
        with torch.no_grad():
            for t_len, expected_cap in ((16_384, 192), (65_536, 256)):
                x = torch.randn(1, t_len, 16, dtype=torch.float32)
                ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0)
                t_valid = torch.ones(1, t_len, dtype=torch.bool)
                q_h = mod.w_q(x).view(1, t_len, 2, 8).transpose(1, 2)
                pyr = mod._build_radix4_pyramid(x, ts, t_valid, None, None)
                o_cmp, max_nodes, total_scored = mod._branch_a_pyramid_attention(q_h, ts, pyr)
                assert o_cmp.shape == (1, 2, t_len, 8)
                assert torch.isfinite(o_cmp).all()
                assert 0 < max_nodes <= expected_cap, (
                    f"block_size=2, T={t_len}: max_nodes={max_nodes} > cap={expected_cap}"
                )
                assert total_scored <= t_len * expected_cap

        # Exact parity of O(T log L) _compute_hi_leaves_nlogn vs brute force on non-monotonic ts!
        leaf_end = torch.tensor([10, 50, 20, 1 << 62, 30, 80, 1 << 62], dtype=torch.int64)
        leaf_val = torch.tensor([True, True, True, False, True, True, True], dtype=torch.bool)
        dec_ts = torch.tensor([5, 10, 19, 20, 25, 49, 50, 79, 80, 100], dtype=torch.int64)
        hi_fast = _compute_hi_leaves_nlogn(leaf_end, leaf_val, dec_ts)
        # Brute-force reference: largest valid leaf j with leaf_end[j] <= dec_ts[t], plus 1.
        hi_ref = torch.zeros_like(dec_ts)
        for ti in range(dec_ts.numel()):
            elig = torch.nonzero(leaf_val & (leaf_end <= dec_ts[ti]), as_tuple=False).squeeze(-1)
            hi_ref[ti] = int(elig[-1].item()) + 1 if elig.numel() > 0 else 0
        assert torch.equal(hi_fast, hi_ref)

    def test_pass2b_2b_p1_1_invalid_sibling_leaf_does_not_poison_parent_node(self) -> None:
        """Astra Pass 2B 2B-P1-1: wholly invalid leaf 0 MUST NOT poison parent (lv=1, idx=0)
        with 1<<62 and drop valid sibling leaves 1, 2, 3 when Branch A coarsens [0..3]!
        """
        torch.manual_seed(211)
        d_model = 16
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=4,
            top_k_blocks=2,
            window_size=8,
            beam_width=4,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.25)

        t_len = 129 * 4  # 129 leaves -> frontier coarsens leaves [0..3] into parent (lv=1, idx=0)!
        x_a = torch.randn(1, t_len, d_model, dtype=torch.float32)
        ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0) * 10
        valid = torch.ones(1, t_len, dtype=torch.bool)
        valid[0, 0:4] = False  # Wholly invalid leaf 0; leaves 1, 2, 3 ([4..15]) are VALID!

        with torch.no_grad():
            pyr = mod._build_radix4_pyramid(x_a, ts, valid, None, None)
            # Parent (lv=1, idx=0) MUST stay valid with 3 valid children & end == ts[15]!
            assert bool(pyr["levels_valid"][1][0, 0].item()) is True
            assert int(pyr["levels_valid_count"][1][0, 0].item()) == 3
            assert int(pyr["levels_end"][1][0, 0].item()) == int(ts[0, 15].item())

            out_a, tr_a = mod(
                x_a, ts_avail_ns=ts, decision_ts_ns=ts, token_valid=valid, return_trace=True
            )
            # Mutating invalid leaf 0 produces literal 0.000e+00 diff on ALL valid tokens 4..515!
            x_mut_inv = x_a.clone()
            x_mut_inv[:, 0:4, :] += 5000.0
            out_mut_inv = mod(x_mut_inv, ts_avail_ns=ts, decision_ts_ns=ts, token_valid=valid)
            assert_zero_drift_disabled(
                out_mut_inv[:, 4:, :], out_a[:, 4:, :], label="2b_p1_1_invalid_leaf_zero_leak"
            )

            # Mutating valid sibling leaves 1..3 MUST reach final query t=515 via parent (1, 0)!
            x_mut_sib = x_a.clone()
            x_mut_sib[:, 4:16, :] += 25.0
            out_mut_sib = mod(x_mut_sib, ts_avail_ns=ts, decision_ts_ns=ts, token_valid=valid)
            assert float((out_mut_sib[:, -1, :] - out_a[:, -1, :]).abs().max()) > 1e-4

            ref_a = temporal_ssa_fp64_reference(
                mod, x_a, ts_avail_ns=ts, decision_ts_ns=ts, token_valid=valid, fixed_trace=tr_a
            )
            parity = assert_fp64_parity(
                out_a, ref_a, tol=1e-6, scale_ref=ref_a, label="2b_p1_1_fp64_parity"
            )
            assert parity.passed

    def test_pass2b_p2_6_session_ids_prevent_short_leaf_regrouping(self) -> None:
        """Astra Pass 2B P2-6: appending Session 1 after a declared-complete short leaf in
        Session 0 (100 tokens, blk=64) does NOT regroup Session 0's leaf -> 0.000e+00 drift!
        """
        torch.manual_seed(262)
        d_model = 16
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=16,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        t0 = 100  # Session 0: 1 full leaf [0..63] + 1 short leaf [64..99].
        t1 = 64  # Session 1: appended session!
        x0 = torch.randn(1, t0, d_model, dtype=torch.float32)
        x1 = torch.randn(1, t1, d_model, dtype=torch.float32)
        x01 = torch.cat([x0, x1], dim=1)

        base_ts = 1_700_000_000_000_000_000
        ts0 = base_ts + torch.arange(t0, dtype=torch.int64).unsqueeze(0) * 60_000_000_000
        ts1 = (
            base_ts
            + 86_400_000_000_000
            + torch.arange(t1, dtype=torch.int64).unsqueeze(0) * 60_000_000_000
        )
        ts01 = torch.cat([ts0, ts1], dim=1)

        sess0 = torch.zeros(1, t0, dtype=torch.int64)
        sess01 = torch.cat([sess0, torch.ones(1, t1, dtype=torch.int64)], dim=1)

        with torch.no_grad():
            out0, tr0 = mod(
                x0,
                ts_avail_ns=ts0,
                decision_ts_ns=ts0,
                session_ids=sess0,
                force_sparse=True,
                final_block_complete=True,
                return_trace=True,
            )
            out01, tr01 = mod(
                x01,
                ts_avail_ns=ts01,
                decision_ts_ns=ts01,
                session_ids=sess01,
                force_sparse=True,
                final_block_complete=True,
                return_trace=True,
            )
            ref01 = temporal_ssa_fp64_reference(
                mod,
                x01,
                ts_avail_ns=ts01,
                decision_ts_ns=ts01,
                session_ids=sess01,
                force_sparse=True,
                final_block_complete=True,
                fixed_trace=tr01,
            )

        assert tr0.n_leaves == 2 and tr01.n_leaves == 3
        assert_zero_drift_disabled(
            out01[:, :t0, :], out0, label="pass2b_p2_6_session_short_leaf_prefix"
        )
        parity = assert_fp64_parity(
            out01, ref01, tol=1e-6, scale_ref=ref01, label="pass2b_p2_6_session_fp64"
        )
        assert parity.passed

    def test_pass3b_p0_9_open_session_short_leaf_not_backdated_and_p2_6_guard(self) -> None:
        """Astra Pass 3B P0-9 & P2-6:
        1. Short session leaf (final_block_complete=False) closed ONLY by appending a later
           session MUST NOT backdate leaf_end_avail_ts to its last constituent (0.000e+00 drift!).
        2. Calling final_block_complete=True without session_ids raises ValueError everywhere!
        """
        d_model = 8
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_v_cmp.weight.copy_(torch.eye(d_model))
            mod.w_out.weight.copy_(torch.eye(d_model))
            mod.w_v.weight.zero_()
            for m_lin in mod.gate_mlp:
                if isinstance(m_lin, torch.nn.Linear):
                    m_lin.weight.zero_()
                    m_lin.bias.zero_()

        # Exact Astra Max Pass 3B P0-9 witness:
        x0 = torch.ones(1, 1, d_model, dtype=torch.float32)
        ts0 = torch.tensor([[0]], dtype=torch.int64)
        dec0 = torch.tensor([[0]], dtype=torch.int64)
        sess0 = torch.tensor([[0]], dtype=torch.int64)

        x01 = torch.cat([x0, torch.full((1, 1, d_model), 999.0)], dim=1)
        ts01 = torch.tensor([[0, 100]], dtype=torch.int64)
        dec01 = torch.tensor([[0, 1]], dtype=torch.int64)
        sess01 = torch.tensor([[0, 1]], dtype=torch.int64)

        with torch.no_grad():
            out0 = mod(
                x0,
                ts_avail_ns=ts0,
                decision_ts_ns=dec0,
                session_ids=sess0,
                final_block_complete=False,
                force_sparse=True,
            )
            out01, tr01 = mod(
                x01,
                ts_avail_ns=ts01,
                decision_ts_ns=dec01,
                session_ids=sess01,
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            pyr01 = mod._build_radix4_pyramid(
                x01,
                ts01,
                torch.ones(1, 2, dtype=torch.bool),
                None,
                None,
                final_block_complete=False,
                session_ids=sess01,
            )
            ref01 = temporal_ssa_fp64_reference(
                mod,
                x01,
                ts_avail_ns=ts01,
                decision_ts_ns=dec01,
                session_ids=sess01,
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr01,
            )

        # Session 0 leaf completion clock MUST be 100 (next session arrival), NEVER backdated to 0!
        assert int(pyr01["levels_end"][0][0, 0].item()) == 100
        assert float(out0[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-7)
        assert float(out01[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-7)  # NOT 1.55!
        assert_zero_drift_disabled(out01[:, :1, :], out0, label="pass3b_p0_9_short_leaf_zero_drift")
        assert assert_fp64_parity(out01, ref01, tol=1e-6, scale_ref=ref01, label="p0_9_ref").passed

        # Session 1 query at dec=100 causally sees Session 0's leaf (2.0 + 0.55 * 1.0 = 2.55)!
        x_vis = torch.cat([x0, torch.full((1, 1, d_model), 2.0)], dim=1)
        dec_vis = torch.tensor([[0, 100]], dtype=torch.int64)
        with torch.no_grad():
            out_vis, tr_vis = mod(
                x_vis,
                ts_avail_ns=ts01,
                decision_ts_ns=dec_vis,
                session_ids=sess01,
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            ref_vis = temporal_ssa_fp64_reference(
                mod,
                x_vis,
                ts_avail_ns=ts01,
                decision_ts_ns=dec_vis,
                session_ids=sess01,
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr_vis,
            )
        assert float(out_vis[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-7)
        assert float(out_vis[0, 1, 0].item()) == pytest.approx(2.55, abs=1e-5)
        assert assert_fp64_parity(out_vis, ref_vis, tol=1e-6, scale_ref=ref_vis).passed

        # Explicit session_close_avail_ts_ns=[50, 150] allows causal closure at t=50 (< 100)!
        close_ts = torch.tensor([[50, 150]], dtype=torch.int64)
        with torch.no_grad():
            pyr_exp = mod._build_radix4_pyramid(
                x_vis,
                ts01,
                torch.ones(1, 2, dtype=torch.bool),
                None,
                None,
                final_block_complete=False,
                session_ids=sess01,
                session_close_avail_ts_ns=close_ts,
            )
        assert int(pyr_exp["levels_end"][0][0, 0].item()) == 50

        # P2-6: final_block_complete=True without session_ids MUST raise ValueError!
        with pytest.raises(ValueError, match="final_block_complete=True requires explicit session"):
            mod(x01, ts_avail_ns=ts01, decision_ts_ns=ts01, final_block_complete=True)
        with pytest.raises(ValueError, match="final_block_complete=True requires explicit session"):
            mod._build_radix4_pyramid(
                x01,
                ts01,
                torch.ones(1, 2, dtype=torch.bool),
                None,
                None,
                final_block_complete=True,
            )
        with pytest.raises(ValueError, match="final_block_complete=True requires explicit session"):
            temporal_ssa_fp64_reference(
                mod, x01, ts_avail_ns=ts01, decision_ts_ns=ts01, final_block_complete=True
            )

    def test_pass3b_p1_3_autodense_t512_prefix_invariance_1024_8192_and_hybrid_fp64(self) -> None:
        """Astra Pass 3B 3B-P1-3: auto-dense runs at T=512 (<=1024), hybrid prefix-dense +
        suffix-sparse matches FP64 reference <=1e-6 at T=1060, and 8192 -> 8193 has 0.000e+00 drift!
        """
        torch.manual_seed(313)
        d_model = 16
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.15)

        # 1) T=512 default runs sealed auto-dense + matches FP64 ref <= 1e-6!
        x512 = torch.randn(1, 512, d_model, dtype=torch.float32)
        ts512 = torch.arange(512, dtype=torch.int64).unsqueeze(0) * 100
        with torch.no_grad():
            out512, tr512 = mod(x512, ts_avail_ns=ts512, return_trace=True)
            ref512 = temporal_ssa_fp64_reference(mod, x512, ts_avail_ns=ts512, fixed_trace=tr512)
        assert tr512.mode == "dense"
        assert assert_fp64_parity(out512, ref512, tol=1e-6, scale_ref=ref512).passed

        # 2) T=1060 default hybrid (0..1023 causal dense + 1024..1059 sparse) matches FP64 <= 1e-6!
        x1060 = torch.randn(1, 1060, d_model, dtype=torch.float32)
        ts1060 = torch.arange(1060, dtype=torch.int64).unsqueeze(0) * 100
        with torch.no_grad():
            out1060, tr1060 = mod(x1060, ts_avail_ns=ts1060, return_trace=True)
            ref1060 = temporal_ssa_fp64_reference(
                mod, x1060, ts_avail_ns=ts1060, fixed_trace=tr1060
            )
        assert tr1060.mode == "sparse"
        assert assert_fp64_parity(out1060, ref1060, tol=1e-6, scale_ref=ref1060).passed

        # 3) T=8192 -> 8193 default has literal 0.000e+00 prefix drift across all 8,192 rows!
        x8192 = torch.randn(1, 8192, d_model, dtype=torch.float32)
        ts8192 = torch.arange(8192, dtype=torch.int64).unsqueeze(0) * 100
        x8193 = torch.cat([x8192, torch.full((1, 1, d_model), 500.0)], dim=1)
        ts8193 = torch.cat([ts8192, torch.tensor([[9_999_999]], dtype=torch.int64)], dim=1)
        with torch.no_grad():
            out8192 = mod(x8192, ts_avail_ns=ts8192)
            out8193 = mod(x8193, ts_avail_ns=ts8193)
        assert_zero_drift_disabled(out8193[:, :8192, :], out8192, label="pass3b_p1_3_8192_to_8193")

    def test_pass3b_p1_6_one_token_per_session_frontier_budget_and_low_copy_assembly(self) -> None:
        """Astra Pass 3B P1-6: 1-token-per-session inputs with block_size=64 strictly obey sealed
        node budgets at T=4,096 (<=128), T=16,384 (<=192), and T=65,536 (<=256), with O(T*D)
        single-copy Branch A assembly (never cloning [H, T, D_h] per frontier)!
        """
        torch.manual_seed(316)
        mod = TemporalSSA(
            d_model=16,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            beam_width=8,
            enabled=True,
        )
        with torch.no_grad():
            for t_len, expected_cap in ((4_096, 128), (16_384, 192), (65_536, 256)):
                x = torch.randn(1, t_len, 16, dtype=torch.float32)
                ts = torch.arange(t_len, dtype=torch.int64).unsqueeze(0)
                sess = torch.arange(t_len, dtype=torch.int64).unsqueeze(0)
                t_valid = torch.ones(1, t_len, dtype=torch.bool)
                q_h = mod.w_q(x).view(1, t_len, 2, 8).transpose(1, 2)
                pyr = mod._build_radix4_pyramid(x, ts, t_valid, None, None, session_ids=sess)
                assert pyr["n_leaves"] == t_len
                o_cmp, max_nodes, total_scored = mod._branch_a_pyramid_attention(q_h, ts, pyr)
                assert o_cmp.shape == (1, 2, t_len, 8)
                assert torch.isfinite(o_cmp).all()
                assert 0 < max_nodes <= expected_cap == sealed_branch_a_node_budget(t_len), (
                    f"1-tok/session T={t_len} max_nodes={max_nodes} > {expected_cap}"
                )
                assert total_scored <= t_len * expected_cap


# ===========================================================================
# 3. CrossSectionalSSA (CS-SSA) Tests
# ===========================================================================


class TestCrossSectionalSSA:
    def test_csssa_fp64_parity_disabled_and_single_zero_grads(self) -> None:
        torch.manual_seed(601)
        n_assets = 96
        d_model = 64
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=4,
            n_landmarks=24,
            n_struct_landmarks=8,
            k_peer=16,
            k_lead=8,
            d_idx=16,
            block_size=32,
            n_select_blocks=2,
            dense_threshold=64,
            enabled=True,
        )
        x = torch.randn(n_assets, d_model, dtype=torch.float32)
        uids = torch.arange(1000, 1000 + n_assets, dtype=torch.int64)
        mkts = torch.ones(n_assets, dtype=torch.int64)
        insts = torch.ones(n_assets, dtype=torch.int64)
        sectors = torch.arange(n_assets, dtype=torch.int64) % 6
        liq = torch.rand(n_assets, dtype=torch.float32) + 0.1

        ring = CausalLeadLagRingBuffer(lags=(1, 2, 5))
        ring.push_session(
            session_idx=9,
            states=torch.randn(n_assets, d_model, dtype=torch.float32),
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=torch.full((n_assets,), 900, dtype=torch.int64),
        )

        # Step 0 Single-Zero id & live W_out grad -> Step 1 live grads on indexer & landmarks.
        opt = torch.optim.SGD(mod.parameters(), lr=0.2)
        target = torch.randn_like(x)
        ts_avail = torch.full((n_assets,), 950, dtype=torch.int64)
        opt.zero_grad()
        out0 = mod(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_avail,
            sector_id=sectors,
            liquidity_weight=liq,
            lead_ring=ring,
            current_session_idx=10,
            decision_ts_ns=1000,
        )
        assert_zero_drift_disabled(out0, x, label="csssa_step0_id")
        ((out0 - target) ** 2).mean().backward()
        assert mod.w_out.weight.grad is not None and float(mod.w_out.weight.grad.norm()) > 0.0
        opt.step()

        # Step 1 live gradients through indexer W_q_idx, W_k_idx, W_q_lead_idx, W_k_lead_idx!
        opt.zero_grad()
        out1 = mod(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_avail,
            sector_id=sectors,
            liquidity_weight=liq,
            lead_ring=ring,
            current_session_idx=10,
            decision_ts_ns=1000,
        )
        ((out1 - target) ** 2).mean().backward()
        for pname in (
            "w_q.weight",
            "w_k.weight",
            "w_v.weight",
            "w_q_idx.weight",
            "w_k_idx.weight",
            "w_q_lead_idx.weight",
            "w_k_lead_idx.weight",
            "learn_landmark_queries",
        ):
            p = dict(mod.named_parameters())[pname]
            assert p.grad is not None and float(p.grad.abs().max()) > 0.0, f"Dead grad on {pname}"

        # Disabled parity == 0.000e+00!
        out_dis = mod(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            enabled=False,
        )
        assert_zero_drift_disabled(out_dis, x, label="csssa_disabled")

        # FP64 differential parity <= 1e-6 * max(1, ||ref||_inf)!
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.1)
        out_f32, trace = mod(
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_avail,
            sector_id=sectors,
            liquidity_weight=liq,
            lead_ring=ring,
            current_session_idx=10,
            decision_ts_ns=1000,
            return_trace=True,
        )
        ref_f64 = cross_sectional_ssa_fp64_reference(
            mod,
            x,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_avail,
            sector_id=sectors,
            liquidity_weight=liq,
            lead_ring=ring,
            current_session_idx=10,
            decision_ts_ns=1000,
            fixed_trace=trace,
        )
        parity = assert_fp64_parity(
            out_f32, ref_f64, tol=1e-6, scale_ref=ref_f64, label="csssa_fp64"
        )
        assert parity.passed

    def test_csssa_exact_zero_permutation_equivariance_under_tied_scores(self) -> None:
        """Gate_SSA_2: exact 0.000e+00 permutation equivariance EVEN with identical tied rows!"""
        torch.manual_seed(602)
        n = 140
        d = 32
        mod = CrossSectionalSSA(
            d_model=d,
            n_heads=4,
            n_landmarks=16,
            n_struct_landmarks=4,
            k_peer=12,
            k_lead=8,
            block_size=32,
            n_select_blocks=2,
            dense_threshold=64,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.15)

        x = torch.randn(n, d, dtype=torch.float32)
        # Inject multiple exact tied rows (identical feature vectors, distinct asset_uids)!
        x[17] = x[3].clone()
        x[29] = x[3].clone()
        x[55] = x[11].clone()
        x[100:110] = x[7].unsqueeze(0).expand(10, -1).clone()

        uids = torch.arange(5000, 5000 + n, dtype=torch.int64) * 17
        mkts = torch.ones(n, dtype=torch.int64)
        insts = torch.ones(n, dtype=torch.int64)
        sectors = torch.arange(n, dtype=torch.int64) % 5

        out_base = mod(x, asset_uid=uids, market_id=mkts, instrument_type=insts, sector_id=sectors)

        rng = np.random.default_rng(123)
        for trial in range(3):
            perm = torch.tensor(rng.permutation(n), dtype=torch.int64)
            out_perm = mod(
                x[perm],
                asset_uid=uids[perm],
                market_id=mkts[perm],
                instrument_type=insts[perm],
                sector_id=sectors[perm],
            )
            assert_zero_drift_disabled(
                out_perm, out_base[perm], label=f"csssa_perm_tied_trial_{trial}"
            )

    def test_csssa_hard_fm8_market_and_instrument_partition_isolation(self) -> None:
        """Gate_SSA_1 / FM-8: mutating CN, CRYPTO, CRSP_PORTFOLIO -> 0.000e+00 on US stocks."""
        torch.manual_seed(603)
        mod = CrossSectionalSSA(
            d_model=32,
            n_heads=4,
            n_landmarks=16,
            n_struct_landmarks=4,
            k_peer=8,
            k_lead=4,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        # 40 US single stocks (mkt=1, inst=1), 15 KF portfolios (mkt=1, inst=2),
        # 30 CN stocks (mkt=2, inst=3), 20 CRYPTO (mkt=3, inst=4).
        n_us, n_kf, n_cn, n_cr = 40, 15, 30, 20
        n = n_us + n_kf + n_cn + n_cr
        x_a = torch.randn(n, 32, dtype=torch.float32)
        uids = torch.arange(1, n + 1, dtype=torch.int64)
        mkts = torch.tensor([1] * n_us + [1] * n_kf + [2] * n_cn + [3] * n_cr, dtype=torch.int64)
        insts = torch.tensor([1] * n_us + [2] * n_kf + [3] * n_cn + [4] * n_cr, dtype=torch.int64)

        x_b = x_a.clone()
        # Aggressively mutate ALL non-(US, SINGLE_STOCK) rows!
        x_b[n_us:] = x_b[n_us:] * 500.0 + 1000.0

        out_a = mod(x_a, asset_uid=uids, market_id=mkts, instrument_type=insts)
        out_b = mod(x_b, asset_uid=uids, market_id=mkts, instrument_type=insts)

        assert_zero_drift_disabled(out_b[:n_us], out_a[:n_us], label="csssa_fm8_us_isolation")

    def test_csssa_systemic_contagion_survival_and_lead_ring_causality(self) -> None:
        """Gate_SSA_3: bank shock transmits to 100% of non-bank assets via Branch A landmarks."""
        torch.manual_seed(604)
        n = 100  # 10 sectors x 10 assets; sector 0 = banks
        d = 32
        mod = CrossSectionalSSA(
            d_model=d,
            n_heads=4,
            n_landmarks=20,
            n_struct_landmarks=12,
            k_peer=8,
            k_lead=4,
            g_land_floor=0.10,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        x_calm = torch.randn(n, d, dtype=torch.float32) * 0.5
        sectors = torch.arange(n, dtype=torch.int64) // 10
        uids = torch.arange(100, 100 + n, dtype=torch.int64)
        mkts = torch.ones(n, dtype=torch.int64)
        insts = torch.ones(n, dtype=torch.int64)

        x_shock = x_calm.clone()
        x_shock[sectors == 0] -= 10.0  # Sector 0 systemic banking crash!

        out_calm, trace_calm = mod(
            x_calm,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            sector_id=sectors,
            return_trace=True,
        )
        out_shock = mod(
            x_shock, asset_uid=uids, market_id=mkts, instrument_type=insts, sector_id=sectors
        )
        assert trace_calm.branch_gates is not None
        assert float(trace_calm.branch_gates[:, 0].min()) >= 0.10 - 1e-6

        non_bank_delta = (out_shock[sectors != 0] - out_calm[sectors != 0]).abs().max(dim=-1).values
        pct_received = float((non_bank_delta > 1e-5).float().mean().item())
        assert pct_received == 1.0, (
            f"Only {pct_received:.1%} of non-bank assets saw systemic shock!"
        )

        # Lead-lag ring causality & delisting purge check.
        ring = CausalLeadLagRingBuffer(lags=(1, 2, 5))
        ring.push_session(
            session_idx=4,
            states=torch.ones(n, d, dtype=torch.float32),
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            avail_ts_ns=torch.tensor([500] * 50 + [2000] * 50, dtype=torch.int64),
        )
        ring.mark_delisted([100, 101])
        bundle = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=5,
            decision_ts_ns_max=1000,
            device=torch.device("cpu"),
        )
        assert bundle is not None
        # Only avail_ts <= 1000 (first 50) minus 2 delisted = 48 leaders survive!
        assert bundle["asset_uid"].numel() == 48
        assert 100 not in bundle["asset_uid"].tolist()
        assert int(bundle["avail_ts_ns"].max()) <= 1000

    def test_csssa_n10370_peak_historical_panel_oom_free(self) -> None:
        """Handles N = 10,370 peak historical session cleanly on CPU FP32 without OOM!"""
        torch.manual_seed(605)
        n_peak = 10_370
        d_model = 256
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=4,
            n_landmarks=64,
            n_struct_landmarks=16,
            k_peer=32,
            k_lead=32,
            d_idx=16,
            block_size=64,
            n_select_blocks=8,
            dense_threshold=512,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.02)

        x = torch.randn(n_peak, d_model, dtype=torch.float32)
        uids = torch.arange(1, n_peak + 1, dtype=torch.int64)
        mkts = torch.ones(n_peak, dtype=torch.int64)
        insts = torch.ones(n_peak, dtype=torch.int64)
        sectors = torch.arange(n_peak, dtype=torch.int64) % 11

        tracemalloc.start()
        t0 = time.perf_counter()
        with torch.no_grad():
            out, trace = mod(
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                sector_id=sectors,
                return_trace=True,
            )
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert out.shape == (n_peak, d_model)
        assert torch.isfinite(out).all()
        # Exact Astra Pass #5 P0-10 candidate score count:
        # N * (ceil(N/64) + 512) = 10370 * (163 + 512) = 6,999,750!
        p_trace = trace.partitions[(1, 1)]
        assert p_trace.n_candidates_scored == 10_370 * (163 + 512) == 6_999_750
        # Sanity check performance & memory (CPU PyTorch should be way below 1 GiB Python peak;
        # allow 60s under single-thread xdist parallel load).
        assert peak_bytes < 512 * 1024 * 1024
        assert elapsed_s < 60.0

    @pytest.mark.parametrize("force_sparse", [False, True])
    def test_p0_10_unequal_clocks_zero_future_peer_and_landmark_leakage(
        self, force_sparse: bool
    ) -> None:
        """Astra P0-10 regression: row (avail=20, dec=20) MUST NOT leak into row (avail=10, dec=10)
        via structural landmarks, learned landmarks, centroids, or peer selection!
        """
        torch.manual_seed(610)
        d_model = 32
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=4,
            n_landmarks=12,
            n_struct_landmarks=4,
            k_peer=4,
            k_lead=4,
            block_size=4,
            n_select_blocks=2,
            dense_threshold=32,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.25)

        # 6 assets in the SAME (market_id=1, instrument_type=1) partition:
        # Rows 0, 1: (avail=10, dec=10)
        # Rows 2, 3, 4: (avail=20, dec=20) -- published AFTER dec=10!
        # Row 5: (avail=30, dec=10) -- unavailable query row!
        x_a = torch.randn(6, d_model, dtype=torch.float32)
        x_b = x_a.clone()
        x_b[2:5] += 1000.0  # Mutate future-published rows (avail=20)!
        x_b[5] += 5000.0  # Mutate unavailable query row (avail=30 > dec=10)!

        uids = torch.tensor([101, 102, 103, 104, 105, 106], dtype=torch.int64)
        mkts = torch.ones(6, dtype=torch.int64)
        insts = torch.ones(6, dtype=torch.int64)
        secs = torch.tensor([0, 0, 0, 1, 1, 0], dtype=torch.int64)
        ts_avail = torch.tensor([10, 10, 20, 20, 20, 30], dtype=torch.int64)
        dec_ts = torch.tensor([10, 10, 20, 20, 20, 10], dtype=torch.int64)

        with torch.no_grad():
            out_a, trace_a = mod(
                x_a,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                sector_id=secs,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                force_sparse=force_sparse,
                return_trace=True,
            )
            out_b = mod(
                x_b,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                sector_id=secs,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                force_sparse=force_sparse,
            )
            ref_a = cross_sectional_ssa_fp64_reference(
                mod,
                x_a,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                sector_id=secs,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                force_sparse=force_sparse,
                fixed_trace=trace_a,
            )

        # Rows 0, 1 (dec=10) MUST have literal 0.000e+00 drift when rows (avail=20/30) mutate!
        assert_zero_drift_disabled(
            out_b[:2], out_a[:2], label=f"p0_10_unequal_clocks_sparse={force_sparse}"
        )
        # Unavailable query row 5 (avail=30 > dec=10) MUST output exact 0.0!
        assert float(out_a[5].abs().max()) == 0.0
        assert float(out_b[5].abs().max()) == 0.0
        # FP32 vs FP64 reference parity on unequal-clock panel!
        parity = assert_fp64_parity(
            out_a, ref_a, tol=1e-6, scale_ref=ref_a, label=f"p0_10_fp64_sparse={force_sparse}"
        )
        assert parity.passed

    def test_pass2b_p0_10_single_clock_rejected_and_macro_tokens_clocked_per_dcut(self) -> None:
        """Astra Pass 2B P0-10: supplying only one of (ts_avail_ns, decision_ts_ns) fails closed,
        and macro_tokens_by_partition requires macro_avail_ts_by_partition filtered per d_cut!
        """
        torch.manual_seed(6102)
        d_model = 32
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=4,
            n_landmarks=20,
            n_struct_landmarks=16,
            k_peer=4,
            k_lead=4,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.25)

        x = torch.randn(4, d_model, dtype=torch.float32)
        uids = torch.tensor([1, 2, 3, 4], dtype=torch.int64)
        mkts = torch.ones(4, dtype=torch.int64)
        insts = torch.ones(4, dtype=torch.int64)
        ts_avail = torch.tensor([10, 10, 20, 20], dtype=torch.int64)
        dec_ts = torch.tensor([10, 10, 25, 25], dtype=torch.int64)

        # 1) Single-clock omission MUST raise ValueError in both forward() & FP64 reference!
        with pytest.raises(ValueError, match="must be provided together"):
            mod(x, asset_uid=uids, market_id=mkts, instrument_type=insts, ts_avail_ns=ts_avail)
        with pytest.raises(ValueError, match="must be provided together"):
            mod(x, asset_uid=uids, market_id=mkts, instrument_type=insts, decision_ts_ns=dec_ts)
        with pytest.raises(ValueError, match="must be provided together"):
            cross_sectional_ssa_fp64_reference(
                mod, x, asset_uid=uids, market_id=mkts, instrument_type=insts, ts_avail_ns=ts_avail
            )

        # 2) Macro tokens with clocks active WITHOUT macro_avail_ts_by_partition MUST raise!
        macro_a = {(1, 1): torch.randn(2, d_model, dtype=torch.float32)}
        macro_ts = {(1, 1): torch.tensor([5, 20], dtype=torch.int64)}
        with pytest.raises(ValueError, match="macro_avail_ts_by_partition"):
            mod(
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_a,
            )

        # 3) Mutating future macro token (ts=20) gives 0.000e+00 drift on d_cut=10 rows (0, 1)
        # while changing d_cut=25 rows (2, 3), AND matching FP64 reference <= 1e-6!
        macro_b = {(1, 1): macro_a[(1, 1)].clone()}
        macro_b[(1, 1)][1] += 10_000.0
        with torch.no_grad():
            out_a, tr_a = mod(
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_a,
                macro_avail_ts_by_partition=macro_ts,
                return_trace=True,
            )
            out_b = mod(
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_b,
                macro_avail_ts_by_partition=macro_ts,
            )
            ref_a = cross_sectional_ssa_fp64_reference(
                mod,
                x,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_a,
                macro_avail_ts_by_partition=macro_ts,
                fixed_trace=tr_a,
            )

        assert_zero_drift_disabled(out_b[:2], out_a[:2], label="pass2b_p0_10_macro_future_iso")
        assert float((out_b[2:] - out_a[2:]).abs().max()) > 1e-4
        parity = assert_fp64_parity(
            out_a, ref_a, tol=1e-6, scale_ref=ref_a, label="pass2b_p0_10_macro_fp64"
        )
        assert parity.passed

    @pytest.mark.parametrize("force_sparse", [False, True])
    def test_pass3b_p0_10_int64_min_nat_clocks_strictly_masked_and_excluded(
        self, force_sparse: bool
    ) -> None:
        """Astra Pass 3B P0-10: INT64_MIN / NumPy NaT timestamps in peer ts_avail_ns, macro
        avail timestamps, and CausalLeadLagRingBuffer are strictly excluded (NEVER pass <= d_cut!).
        """
        torch.manual_seed(310)
        d_model = 32
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=4,
            n_landmarks=16,
            n_struct_landmarks=8,
            k_peer=4,
            k_lead=4,
            block_size=4,
            n_select_blocks=2,
            dense_threshold=32,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.25)

        int64_min = -(1 << 63)
        x_a = torch.randn(5, d_model, dtype=torch.float32)
        x_b = x_a.clone()
        x_b[3] += 100_000.0  # Mutate INT64_MIN/NaT peer row (MUST NOT leak into rows 0..2)!

        uids = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int64)
        mkts = torch.ones(5, dtype=torch.int64)
        insts = torch.ones(5, dtype=torch.int64)
        ts_avail = torch.tensor([100, 100, 100, int64_min, 100], dtype=torch.int64)
        dec_ts = torch.tensor([100, 100, 100, 100, int64_min], dtype=torch.int64)

        macro_a = {(1, 1): torch.randn(2, d_model, dtype=torch.float32)}
        macro_b = {(1, 1): macro_a[(1, 1)].clone()}
        macro_b[(1, 1)][1] += 100_000.0  # Mutate INT64_MIN macro token!
        macro_ts = {(1, 1): torch.tensor([50, int64_min], dtype=torch.int64)}

        ring = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        ring.push_session(
            session_idx=0,
            states=torch.stack([torch.randn(d_model), torch.full((d_model,), 9999.0)], dim=0),
            asset_uid=torch.tensor([100, 101], dtype=torch.int64),
            market_id=torch.tensor([1, 1], dtype=torch.int64),
            instrument_type=torch.tensor([1, 1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50, int64_min], dtype=torch.int64),
        )
        gathered = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=1,
            decision_ts_ns_max=100,
            device=x_a.device,
        )
        assert gathered is not None
        assert gathered["states"].shape[0] == 1
        assert int(gathered["asset_uid"][0].item()) == 100
        assert int(gathered["avail_ts_ns"][0].item()) == 50

        with torch.no_grad():
            out_a, tr_a = mod(
                x_a,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_a,
                macro_avail_ts_by_partition=macro_ts,
                lead_ring=ring,
                current_session_idx=1,
                force_sparse=force_sparse,
                return_trace=True,
            )
            out_b = mod(
                x_b,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_b,
                macro_avail_ts_by_partition=macro_ts,
                lead_ring=ring,
                current_session_idx=1,
                force_sparse=force_sparse,
            )
            ref_a = cross_sectional_ssa_fp64_reference(
                mod,
                x_a,
                asset_uid=uids,
                market_id=mkts,
                instrument_type=insts,
                ts_avail_ns=ts_avail,
                decision_ts_ns=dec_ts,
                macro_tokens_by_partition=macro_a,
                macro_avail_ts_by_partition=macro_ts,
                lead_ring=ring,
                current_session_idx=1,
                force_sparse=force_sparse,
                fixed_trace=tr_a,
            )

        assert_zero_drift_disabled(
            out_b[:3], out_a[:3], label=f"pass3b_p0_10_int64_min_sparse={force_sparse}"
        )
        assert float(out_a[3].abs().max()) == 0.0
        assert float(out_a[4].abs().max()) == 0.0
        assert assert_fp64_parity(out_a, ref_a, tol=1e-6, scale_ref=ref_a).passed


# ===========================================================================
# 4. StatCertificationEngineV15 Tests (Zero-arch!)
# ===========================================================================


class TestStatCertificationEngineV15:
    def test_zero_arch_and_statsmodels_imports(self) -> None:
        """Prove zero runtime or AST import of ``arch`` or ``statsmodels`` in v15/stats."""
        repo_root = Path(__file__).resolve().parents[2]
        stats_dir = repo_root / "src" / "mars_titan" / "v15" / "stats"
        dev_verify_oracle_only = frozenset({"v15_external_math_oracles_and_z3.py"})
        prod_modules: list[str] = ["mars_titan.v15.stats"]
        for py_file in sorted(stats_dir.glob("*.py")):
            is_oracle = py_file.name in dev_verify_oracle_only
            if py_file.name != "__init__.py" and not is_oracle:
                prod_modules.append(f"mars_titan.v15.stats.{py_file.stem}")
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top != "statsmodels", f"Forbidden import {top} in {py_file}"
                        if not is_oracle:
                            assert top != "arch", f"Forbidden import {top} in {py_file}"
                            assert "v15_external_math_oracles_and_z3" not in alias.name, (
                                f"Production stats module {py_file.name} must not import dev oracle"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top != "statsmodels", f"Forbidden import {top} in {py_file}"
                    if not is_oracle:
                        assert top != "arch", f"Forbidden import {top} in {py_file}"
                        assert "v15_external_math_oracles_and_z3" not in node.module, (
                            f"Production stats module {py_file.name} must not import dev oracle"
                        )
        # Clean-room subprocess proof (immune to shared pytest-xdist worker sys.modules pollution)
        probe = (
            "import importlib, sys\n"
            f"for mod_name in {prod_modules!r}:\n"
            "    importlib.import_module(mod_name)\n"
            "assert 'arch' not in sys.modules, 'arch leaked into v15.stats runtime'\n"
            "assert 'statsmodels' not in sys.modules, 'statsmodels leaked into v15.stats runtime'\n"
            "assert 'mars_titan.v15.stats.v15_external_math_oracles_and_z3' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Clean-room import check failed:\n{proc.stderr}"

    def test_lo_2002_exact_ar1_witness_sign_preservation_and_degeneracy(self) -> None:
        # Exact Astra Pass #2 witness: AR(1) phi = -0.25, q = 12 => eta_Lo = 4.37594975!
        phi = -0.25
        q = 12
        acf_ar1 = np.array([phi**k for k in range(1, q)], dtype=np.float64)
        eta, denom, deg = lo_2002_eta_from_acf(acf_ar1, q)
        assert not deg
        assert eta == pytest.approx(4.37594975, abs=1e-8)
        assert eta > math.sqrt(q)  # Negative autocorrelation INCREASES Lo scaling!

        # Positive & negative Sharpe sign preservation under identical autocorrelation structure.
        rng = np.random.default_rng(701)
        t = 1200
        eps = rng.normal(0.0, 0.01, size=t)
        r_pos = np.empty(t, dtype=np.float64)
        r_pos[0] = eps[0]
        for i in range(1, t):
            r_pos[i] = 0.35 * r_pos[i - 1] + eps[i]
        r_pos += 0.0012
        r_neg = -r_pos  # Exact sign flip preserves ACF identically!

        res_pos = lo_2002_sharpe(r_pos, q=12)
        res_neg = lo_2002_sharpe(r_neg, q=12)
        assert res_pos.sharpe_lo > 0.0
        assert res_neg.sharpe_lo < 0.0
        assert res_pos.eta_lo == pytest.approx(res_neg.eta_lo, rel=1e-12)
        assert res_pos.sharpe_lo == pytest.approx(-res_neg.sharpe_lo, rel=1e-12)
        # Positive autocorrelation shrinks Lo Sharpe magnitude relative to naive sqrt(q)*SR!
        assert abs(res_pos.sharpe_lo) < abs(res_pos.sharpe_naive)

        # Degenerate denominator emits LO_DENOM_DEGENERATE (never silently clamped).
        bad_acf = np.full(11, -0.6, dtype=np.float64)
        eta_bad, denom_bad, deg_bad = lo_2002_eta_from_acf(bad_acf, 12)
        assert deg_bad and denom_bad <= 0.0 and math.isnan(eta_bad)

    def test_joint_hac_sharpe_se_matches_mertens_at_lag0_and_inflates_with_ar1(self) -> None:
        rng = np.random.default_rng(702)
        r = rng.standard_t(df=6, size=800) * 0.01 + 0.0005
        se_lag0 = sharpe_hac_se(r, lags=0, ddof=1)
        # Verify exact algebraic identity with Mertens (2002) non-normal SE!
        mu = float(np.mean(r))
        c = r - mu
        sd_mle = math.sqrt(float(np.mean(c * c)))
        sr_mle = mu / sd_mle
        skew = float(np.mean(c**3)) / (sd_mle**3)
        kurt = float(np.mean(c**4)) / (sd_mle**4)
        se_mertens = math.sqrt(
            (1.0 - skew * sr_mle + ((kurt - 1.0) / 4.0) * sr_mle**2) / (len(r) - 1)
        )
        assert se_lag0 == pytest.approx(se_mertens, rel=1e-12, abs=1e-14)

        # Positive AR(1) serial correlation inflates HAC SE vs lag-0 IID SE.
        r_ar = np.empty(1000, dtype=np.float64)
        e = rng.normal(0.0, 0.01, size=1000)
        r_ar[0] = e[0]
        for i in range(1, 1000):
            r_ar[i] = 0.5 * r_ar[i - 1] + e[i]
        r_ar += 0.001
        assert sharpe_hac_se(r_ar, lags=8) > sharpe_hac_se(r_ar, lags=0) * 1.3

    def test_dsr_eo_discrete_atom_exactness_vs_monte_carlo(self) -> None:
        """Verify DSR-EO = F_0(s^-)^M handles discrete probability atoms at ties/zero exactly!"""
        # Pure discrete PMF: S in {0, 1} with P(0)=0.5, P(1)=0.5, M=2 -> P(max >= 1) = 0.75!
        res_bin = dsr_eo(1.0, n_trials=2, discrete_atoms=[(0.0, 0.5), (1.0, 0.5)])
        assert res_bin.f0_left == pytest.approx(0.5, abs=1e-15)
        assert res_bin.dsr_eo == pytest.approx(0.25, abs=1e-15)
        assert res_bin.p_value == pytest.approx(0.75, abs=1e-15)

        # Mixed distribution: 30% atom at s=0.0 + 70% N(0, 0.5^2), M=5 trials.
        p_atom = 0.30
        sigma = 0.5
        m_trials = 5
        rng = np.random.default_rng(703)
        n_mc = 200_000
        is_atom = rng.random((n_mc, m_trials)) < p_atom
        draws = np.where(is_atom, 0.0, rng.normal(0.0, sigma, size=(n_mc, m_trials)))
        max_draws = np.max(draws, axis=1)

        # Evaluate RIGHT AT the atom s = 0.0 AND above s = 0.6!
        for s_test in (0.0, 0.6):
            eo = dsr_eo(s_test, n_trials=m_trials, sr_se=sigma, discrete_atoms=[(0.0, p_atom)])
            mc_p = float(np.mean(max_draws >= s_test))
            assert abs(eo.p_value - mc_p) < 4e-3, f"At s={s_test}: eo={eo.p_value}, mc={mc_p}"

        # M = 1 has zero multiple-testing penalty.
        eo_1 = dsr_eo(1.96, n_trials=1, sr_se=1.0)
        assert eo_1.p_value == pytest.approx(stats.norm.sf(1.96), abs=1e-12)

    def test_dsr_ls_gumbel_parameterization_and_effective_trials(self) -> None:
        res = dsr_ls(observed_sr=0.18, n_trials=50, n_obs=500, sr_std=0.05, skew=-0.5, kurtosis=5.0)
        assert res.is_approximation is True
        # Exact Gumbel parameterization check (§13.2 #4 L779)!
        assert res.gumbel_beta == pytest.approx(
            res.sigma_max_null * math.sqrt(6.0) / math.pi, rel=1e-12
        )
        assert res.gumbel_mu_loc == pytest.approx(
            res.mu_max_null - EULER_MASCHERONI * res.gumbel_beta, rel=1e-12
        )
        # Correlated strategies collapse effective trials cleanly.
        assert effective_trials_from_correlation(np.ones((10, 10))) == pytest.approx(1.0, abs=1e-12)
        assert effective_trials_from_correlation(np.eye(10)) == pytest.approx(10.0, abs=1e-12)
        corr_high = np.full((10, 10), 0.85)
        np.fill_diagonal(corr_high, 1.0)
        m_eff = effective_trials_from_correlation(corr_high)
        assert 1.0 < m_eff < 2.0

    def test_spa_rc_stepm_null_calibration_and_alternative_power(self) -> None:
        engine = StatCertificationEngineV15(
            default_block_length=4.0, default_n_bootstrap=800, seed=704
        )
        rng = np.random.default_rng(704)

        # 1) Null H0: zero-mean strategies + terrible decoy strategies (negative mean).
        d_null = rng.normal(0.0, 0.01, size=(250, 8))
        d_null[:, 4:] -= 0.008  # Irrelevant poor models
        spa_null = engine.hansen_spa(d_null)
        rc_null = engine.white_rc(d_null)
        rw_null = engine.romano_wolf_stepm(d_null, alpha=0.05)

        assert 0.0 <= spa_null.p_lower <= spa_null.p_consistent <= spa_null.p_upper <= 1.0
        assert spa_null.p_consistent > 0.05
        assert rc_null.p_value > 0.05
        assert not bool(rw_null.rejected.any())

        # 2) Alternative H1: model 0 & 1 have genuine alpha, models 2..7 are noise/poor decoys.
        d_alt = rng.normal(0.0, 0.01, size=(300, 8))
        d_alt[:, 0] += 0.0045
        d_alt[:, 1] += 0.0035
        d_alt[:, 4:] -= 0.006
        spa_alt = engine.hansen_spa(d_alt)
        rc_alt = engine.white_rc(d_alt)
        rw_alt = engine.romano_wolf_stepm(d_alt, alpha=0.05)

        assert 0.0 <= spa_alt.p_lower <= spa_alt.p_consistent <= spa_alt.p_upper <= 1.0
        assert spa_alt.p_consistent < 0.01
        assert rc_alt.p_value < 0.01
        assert bool(rw_alt.rejected[0]) and bool(rw_alt.rejected[1])
        assert not bool(rw_alt.rejected[4:].any())
        assert rw_alt.n_steps <= d_alt.shape[1]
        # Verify adjusted p-values are monotone non-decreasing along descending observed stats!
        ord_s = np.argsort(-rw_alt.statistics)
        assert np.all(np.diff(rw_alt.adjusted_p_values[ord_s]) >= -1e-15)

        # 3) Dependent multivariate DSR bootstrap rejects genuine alpha & retains null.
        dsr_n = engine.dsr_dependent(d_null)
        dsr_a = engine.dsr_dependent(d_alt)
        assert dsr_n.p_value > 0.05
        assert dsr_a.p_value < 0.01

    def test_wwz26_martingale_validity_counterexample_and_edge_precedence(self) -> None:
        # Edge rules (Astra Pass #4–#5):
        # 1) gamma == 0 precedence EVEN at boundary e == v!
        assert wwz26_e_value(loss=10.0, var_loss=1.0, es_loss=1.0, p_tail=0.05, gamma=0.0) == 1.0
        # 2) gamma > 0 and e < v -> fail-closed rejection!
        with pytest.raises(ValueError, match="INVALID_ES_BELOW_VAR_REJECTED"):
            wwz26_e_value(loss=0.5, var_loss=1.0, es_loss=0.9, p_tail=0.05, gamma=0.5)
        # 3) gamma > 0 and e == v -> 1.0 if L <= v else +inf!
        assert wwz26_e_value(loss=1.0, var_loss=1.0, es_loss=1.0, p_tail=0.05, gamma=0.5) == 1.0
        assert math.isinf(
            wwz26_e_value(loss=1.01, var_loss=1.0, es_loss=1.0, p_tail=0.05, gamma=0.5)
        )

        # Martingale validity E[E_t | H0] <= 1 under exact true (VaR, ES) for L ~ N(0, 1), p=0.05!
        p_tail = 0.05
        v_true = float(stats.norm.ppf(1.0 - p_tail))
        e_true = float(stats.norm.pdf(v_true) / p_tail)
        rng = np.random.default_rng(705)
        draws = rng.normal(0.0, 1.0, size=60_000)
        e_vals_h0 = np.array(
            [wwz26_e_value(float(x), v_true, e_true, p_tail=p_tail, gamma=0.5) for x in draws]
        )
        assert np.all(e_vals_h0 >= 0.0)
        assert abs(float(np.mean(e_vals_h0)) - 1.0) < 0.025

        # Astra Pass #3 counterexample: L ~ U[0, 1], p=0.05, v=0.96 > VaR(0.95), e=0.975 (exact ES):
        # E[(L - 0.96)_+] / (0.05 * (0.975 - 0.96)) = 0.0008 / 0.00075 = 1.0666667 > 1!
        u_draws = rng.uniform(0.0, 1.0, size=100_000)
        e_vals_bad = np.array(
            [wwz26_e_value(float(x), 0.96, 0.975, p_tail=0.05, gamma=1.0) for x in u_draws]
        )
        assert abs(float(np.mean(e_vals_bad)) - (0.0008 / 0.00075)) < 0.03

        # Sequential backtest with non-overlapping maturity clocks:
        # under H0 rarely rejects (<= delta); bad ES rejects rapidly!
        s_500 = np.arange(0, 500, dtype=np.int64) * 10
        m_500 = s_500 + 10
        bt_h0 = wwz26_e_backtest(
            draws[:500],
            np.full(500, v_true),
            np.full(500, e_true),
            start_ts_ns=s_500,
            matured_ts_ns=m_500,
            p_tail=p_tail,
            gammas=0.25,
            delta=0.05,
        )
        assert not bt_h0.rejected
        assert bt_h0.certification_valid is True and bt_h0.clock_enforced is True

        # Underestimated ES (model claims ES is 35% too small) -> rapid anytime-valid rejection
        # with realistic Kelly-scaled fixed gamma=0.08 AND with adaptive predictable GRAPA gamma!
        bt_bad = wwz26_e_backtest(
            draws[:500],
            np.full(500, v_true * 0.7),
            np.full(500, e_true * 0.65),
            start_ts_ns=s_500,
            matured_ts_ns=m_500,
            p_tail=p_tail,
            gammas=0.08,
            delta=0.05,
        )
        assert bt_bad.rejected and bt_bad.rejection_step is not None and bt_bad.max_wealth >= 20.0

        bt_bad_adapt = wwz26_e_backtest(
            draws[:500],
            np.full(500, v_true * 0.7),
            np.full(500, e_true * 0.65),
            start_ts_ns=s_500,
            matured_ts_ns=m_500,
            p_tail=p_tail,
            gammas=None,
            delta=0.05,
        )
        assert bt_bad_adapt.rejected and bt_bad_adapt.max_wealth >= 20.0

        # Non-overlapping maturity scheduling skips overlapping bets cleanly.
        s_ts = np.arange(0, 20, dtype=np.int64) * 10
        m_ts = s_ts + 25  # 2.5 steps to mature -> skips intermediate overlapping steps!
        bt_ov = wwz26_e_backtest(
            draws[:20],
            np.full(20, v_true),
            np.full(20, e_true),
            p_tail=p_tail,
            gammas=0.3,
            start_ts_ns=s_ts,
            matured_ts_ns=m_ts,
        )
        assert bt_ov.n_skipped_overlap > 0 and bt_ov.n_active_bets + bt_ov.n_skipped_overlap == 20

        # Shiryaev-Roberts multi-detector E-Detector joint thresholds.
        sr_det = shiryaev_roberts_e_detector(
            np.column_stack([bt_bad.e_values, bt_bad.e_values, np.ones_like(bt_bad.e_values)]),
            a_min=50.0,
            weights=(0.30, 0.35, 0.35),
        )
        assert sr_det["alarm_triggered"] is True

    def test_p1_7_wwz26_requires_clocks_and_blocks_repeated_unsettled_payoff(self) -> None:
        """Astra P1-7 regression: certified WWZ26 requires effective maturity clocks & rejects
        5x-repeated unsettled fair payoff (wealth <= 2.0, never 32.0!).
        """
        losses = np.full(5, 2.0, dtype=np.float64)
        var_l = np.zeros(5, dtype=np.float64)
        es_l = np.full(5, 2.0, dtype=np.float64)

        # Missing maturity clocks MUST fail closed in certification entry point!
        with pytest.raises(ValueError, match="requires explicit start_ts_ns and matured_ts_ns"):
            wwz26_e_backtest(
                losses,
                var_l,
                es_l,
                start_ts_ns=None,  # type: ignore[arg-type]
                matured_ts_ns=None,  # type: ignore[arg-type]
                p_tail=0.5,
                gammas=1.0,
            )

        # Zero-duration intervals (matured == start) MUST be rejected!
        with pytest.raises(ValueError, match="matured_ts_ns > start_ts_ns"):
            wwz26_e_backtest(
                losses,
                var_l,
                es_l,
                start_ts_ns=np.full(5, 100, dtype=np.int64),
                matured_ts_ns=np.full(5, 100, dtype=np.int64),
                p_tail=0.5,
                gammas=1.0,
            )

        # Non-predictable bet (decided AFTER start) MUST be rejected!
        with pytest.raises(ValueError, match="Non-predictable bet"):
            wwz26_e_backtest(
                losses,
                var_l,
                es_l,
                start_ts_ns=np.arange(0, 50, 10, dtype=np.int64),
                matured_ts_ns=np.arange(10, 60, 10, dtype=np.int64),
                p_tail=0.5,
                gammas=np.ones(5),
                gamma_decided_ts_ns=np.arange(1, 51, 10, dtype=np.int64),
            )

        # Exact Astra P1-7 counterexample: 5 overlapping copies of the same unsettled fair bet!
        bt_cert = wwz26_e_backtest(
            losses,
            var_l,
            es_l,
            start_ts_ns=np.array([100, 101, 102, 103, 104], dtype=np.int64),
            matured_ts_ns=np.full(5, 200, dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=0.05,
        )
        assert bt_cert.n_active_bets == 1
        assert bt_cert.n_skipped_overlap == 4
        assert bt_cert.max_wealth == pytest.approx(2.0, abs=1e-12)
        assert bt_cert.rejected is False
        assert bt_cert.certification_valid is True

        # Separate raw unclocked diagnostic NEVER sets rejected=True or certification_valid=True!
        bt_diag = wwz26_e_backtest_raw_diagnostic(
            losses, var_l, es_l, p_tail=0.5, gammas=1.0, delta=0.05
        )
        assert bt_diag.certification_valid is False
        assert bt_diag.clock_enforced is False
        assert bt_diag.rejected is False
        assert bt_diag.diagnostic_threshold_crossed is True
        assert bt_diag.max_wealth == pytest.approx(32.0, rel=1e-12)

    def test_p1_11_dsr_eo_9sigma_tail_dsr_ls_m1_exact_and_10k_bootstrap_default(self) -> None:
        """Astra P1-11 regression: 9-sigma EO tail precision, M=1 LS normal null p=0.5,
        and 10,000-replicate default bootstrap floor!
        """
        # 1) 9-sigma tail MUST NOT underflow to p == 0.0!
        sf_9 = float(stats.norm.sf(9.0))
        assert 1e-20 < sf_9 < 2e-19
        eo_1 = dsr_eo(observed_sr=9.0, n_trials=1, sr_se=1.0)
        assert eo_1.p_value == pytest.approx(sf_9, rel=1e-12)
        assert eo_1.p_value > 0.0
        eo_100 = dsr_eo(observed_sr=9.0, n_trials=100, sr_se=1.0)
        assert eo_100.p_value == pytest.approx(100.0 * sf_9, rel=1e-10)
        assert eo_100.p_value > 0.0

        # 2) M=1 DSR-LS MUST match exact single-trial Normal null (p = 0.5 at sr = 0, not 0.4296)!
        ls_1 = dsr_ls(observed_sr=0.0, n_trials=1, n_obs=252, family="gumbel")
        assert ls_1.p_value == pytest.approx(0.5, abs=1e-12)
        assert ls_1.dsr_ls == pytest.approx(0.5, abs=1e-12)

        # 3) Default bootstrap floor == 10,000 (§13.2 #4) and enforce_cert_floor blocks <10,000!
        eng_default = StatCertificationEngineV15()
        assert eng_default.default_n_bootstrap == CERT_MIN_BOOTSTRAP_REPLICATES == 10_000
        with pytest.raises(ValueError, match="default_n_bootstrap >= 10000"):
            StatCertificationEngineV15(default_n_bootstrap=2000, enforce_cert_floor=True)

    def test_pass2b_p1_7_wwz26_rejects_unclocked_external_gamma_lookahead(self) -> None:
        """Astra Pass 2B P1-7: 10 non-overlapping fair payoffs with external lookahead gammas
        (1 on wins, 0 on losses) WITHOUT gamma_decided_ts_ns MUST fail closed!
        """
        losses = np.array([4.0, 0.0, 4.0, 0.0, 4.0, 0.0, 4.0, 0.0, 4.0, 0.0], dtype=np.float64)
        var_l = np.zeros(10, dtype=np.float64)
        es_l = np.full(10, 2.0, dtype=np.float64)
        s_ts = np.arange(0, 100, 10, dtype=np.int64)
        m_ts = s_ts + 10
        lookahead_gammas = np.where(losses > 0.0, 1.0, 0.0)

        # Unclocked external time-varying gammas MUST raise ValueError!
        with pytest.raises(ValueError, match="gamma_decided_ts_ns"):
            wwz26_e_backtest(
                losses,
                var_l,
                es_l,
                start_ts_ns=s_ts,
                matured_ts_ns=m_ts,
                p_tail=0.5,
                gammas=lookahead_gammas,
                delta=0.05,
            )

        # Clocked predictable external gammas (decided_ts <= start_ts) succeed with explicit mode.
        bt_ext = wwz26_e_backtest(
            losses,
            var_l,
            es_l,
            start_ts_ns=s_ts,
            matured_ts_ns=m_ts,
            p_tail=0.5,
            gammas=np.full(10, 0.05, dtype=np.float64),
            gamma_decided_ts_ns=s_ts,
            delta=0.05,
        )
        assert bt_ext.gamma_mode == "external_clocked"
        assert bt_ext.certification_valid is True

        # Constant scalar & internal GRAPA record exact gamma_mode cleanly.
        bt_const = wwz26_e_backtest(
            losses, var_l, es_l, start_ts_ns=s_ts, matured_ts_ns=m_ts, p_tail=0.5, gammas=0.08
        )
        assert bt_const.gamma_mode == "constant_scalar"
        bt_grapa = wwz26_e_backtest(
            losses, var_l, es_l, start_ts_ns=s_ts, matured_ts_ns=m_ts, p_tail=0.5, gammas=None
        )
        assert bt_grapa.gamma_mode == "internal_causal_grapa"

    def test_pass2b_p1_11_dsr_eo_logspace_extreme_weighted_tail_no_underflow(self) -> None:
        """Astra Pass 2B P1-11: z=37.6 with w_cont=2^-53 and M=10^9 MUST NOT underflow to 0.0
        (exact log-space survival gives p ≈ 1.19e-316 > 0.0)!
        """
        res = dsr_eo(
            observed_sr=37.6,
            n_trials=10**9,
            sr_se=1.0,
            null_mean=0.0,
            discrete_atoms=[(0.0, 1.0 - 2.0**-53)],
        )
        expected = math.exp(math.log(10**9) + math.log(2.0**-53) + float(stats.norm.logsf(37.6)))
        assert res.p_value > 0.0
        assert res.p_value == pytest.approx(expected, rel=1e-6)
        assert res.p_value == pytest.approx(1.19e-316, rel=0.05)

        res_big = dsr_eo(
            observed_sr=37.6,
            n_trials=10**15,
            sr_se=1.0,
            null_mean=0.0,
            discrete_atoms=[(0.0, 1.0 - 2.0**-53)],
        )
        assert res_big.p_value > 0.0
        assert res_big.p_value == pytest.approx(expected * 1e6, rel=1e-6)

    def test_fz0_positivity_strict_consistency_and_crps_mix_ruin_calibration(self) -> None:
        # Astra Pass #5 P0-6: negative ES=-0.10 with c_0 = 1 - L_min => e_loss + c_0 >= 1.0 > 0!
        res_neg = fz0_loss(var_loss=-0.20, es_loss=-0.10, loss=-0.05, p_tail=0.05, l_min=-10.0)
        assert res_neg.shift_c0 == 11.0
        assert res_neg.min_shifted_es == pytest.approx(10.9, abs=1e-12)
        assert res_neg.mean_loss >= 0.0

        # Strict consistency: true (VaR, ES) of L ~ N(0, 1) uniquely minimizes E[FZ0]!
        p_tail = 0.05
        v_true = float(stats.norm.ppf(1.0 - p_tail))
        e_true = float(stats.norm.pdf(v_true) / p_tail)
        rng = np.random.default_rng(706)
        losses = rng.normal(0.0, 1.0, size=80_000)
        base_fz0 = fz0_loss(v_true, e_true, losses, p_tail=p_tail, l_min=-10.0).mean_loss
        for dv, de in ((-0.3, 0.0), (0.3, 0.0), (0.0, -0.2), (0.0, 0.4), (-0.2, 0.2)):
            alt_fz0 = fz0_loss(
                v_true + dv, e_true + de, losses, p_tail=p_tail, l_min=-10.0
            ).mean_loss
            assert alt_fz0 > base_fz0, f"Perturbation ({dv}, {de}) failed strict consistency!"

        # CRPS_mix exactness vs direct numerical integration of int (F_mix(x) - 1[x >= y])^2 dx!
        tau = np.array(CANONICAL_19Q_GRID, dtype=np.float64)
        omega = quantile_quadrature_weights(tau)
        assert float(np.sum(omega)) == pytest.approx(1.0, abs=1e-15)
        q_surv = stats.norm.ppf(tau, loc=0.02, scale=0.15)
        p_ruin_true = 0.08
        y_probe = -0.10

        crps_val = float(
            crps_mix_with_ruin(
                y_probe, q_surv, tau_grid=tau, p_ruin=p_ruin_true, ruin_recovery_factor=0.0
            )
        )

        def _f_mix(x: float) -> float:
            mass = p_ruin_true if x >= -1.0 else 0.0
            mass += (1.0 - p_ruin_true) * float(np.sum(omega[q_surv <= x]))
            return mass

        # Exact piecewise integration over sorted atom breakpoints + y_probe.
        pts = sorted({-1.5, -1.0, y_probe, 1.0, *q_surv.tolist()})
        num_int = 0.0
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            mid = 0.5 * (a + b)
            diff = _f_mix(mid) - (1.0 if mid >= y_probe else 0.0)
            num_int += (diff * diff) * (b - a)
        assert crps_val == pytest.approx(num_int, rel=1e-12, abs=1e-12)

        # Strict propriety for ruin mass calibration (true p_ruin=0.08 beats p_ruin=0.0 and 0.25!).
        n_samp = 40_000
        is_ruin = rng.random(n_samp) < p_ruin_true
        idx_q = rng.choice(len(q_surv), size=n_samp, p=omega)
        y_mix = np.where(is_ruin, -1.0, q_surv[idx_q])
        c_true = float(np.mean(crps_mix_with_ruin(y_mix, q_surv, tau_grid=tau, p_ruin=p_ruin_true)))
        c_zero = float(np.mean(crps_mix_with_ruin(y_mix, q_surv, tau_grid=tau, p_ruin=0.0)))
        c_high = float(np.mean(crps_mix_with_ruin(y_mix, q_surv, tau_grid=tau, p_ruin=0.25)))
        assert c_true < c_zero and c_true < c_high

        # Residual near-ruin recovery factor 0 < g_rec <= eps_ruin is distinct from G = 0!
        c_rec = float(
            crps_mix_with_ruin(
                -0.99995, q_surv, tau_grid=tau, p_ruin=1.0, ruin_recovery_factor=5e-5
            )
        )
        assert c_rec == pytest.approx(0.0, abs=1e-15)

        # Exact Acerbi-Tasche & Euler CVaR discrete-atom witness {0, 0, 0, 10}, p=0.5 -> ES=5.0!
        comp = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [6.0, 4.0]], dtype=np.float64)
        rc, var_v, es_v = euler_cvar_attribution(comp, p_tail=0.5)
        var_at, es_at = acerbi_tasche_es(comp.sum(axis=1), p_tail=0.5)
        assert var_v == var_at == 0.0
        assert es_v == es_at == pytest.approx(5.0, abs=1e-12)
        assert float(np.sum(rc)) == pytest.approx(5.0, abs=1e-12)
        np.testing.assert_allclose(rc, [3.0, 2.0], atol=1e-12)

    def test_pass3b_p1_11_dsr_eo_preserves_subnormal_tail_pvalue(self) -> None:
        """Astra Pass 3B P1-11: removing premature -745.0 cutoff preserves representable IEEE-754
        subnormal p-values (z=38.483 -> 5e-324 = 2^-1074 > 0.0 instead of hard 0.0)!
        """
        res = dsr_eo(observed_sr=38.483, n_trials=1, sr_se=1.0)
        assert res.p_value == 2.0**-1074
        assert res.p_value > 0.0
        assert res.dsr_eo == 1.0 - (2.0**-1074)
        # Also verify discrete-atom mixture near subnormal boundary does not prematurely zero-clip.
        res_mix = dsr_eo(observed_sr=38.45, n_trials=1, sr_se=1.0, discrete_atoms=[(0.0, 0.5)])
        expected_mix = math.exp(math.log(0.5) + float(stats.norm.logsf(38.45)))
        assert res_mix.p_value == pytest.approx(expected_mix, rel=1e-12) and res_mix.p_value > 0.0


# ===========================================================================
# 5. Selective Conformal Risk Control (RCPS / LTT / CA-OCRC) Tests
# ===========================================================================


class TestSelectiveConformal:
    def test_concentration_bounds_bijection_and_theorem5_witness(self) -> None:
        rng = np.random.default_rng(801)
        b_means = rng.uniform(0.0, 0.05, size=80)
        for delta in (0.01, 0.05, 0.10):
            ucb_eb = empirical_bernstein_ucb(b_means, delta=delta)
            p_eb = empirical_bernstein_pvalue(b_means, alpha=ucb_eb)
            assert p_eb == pytest.approx(delta, rel=1e-10, abs=1e-12)

            ucb_h = hoeffding_ucb(b_means, delta=delta)
            p_h = hoeffding_pvalue(b_means, alpha=ucb_h)
            assert p_h == pytest.approx(delta, rel=1e-10, abs=1e-12)

        # §11.1 Theorem 5 exact witnesses: alpha=0.05, delta=0.05 -> n=59 (0 errs), n=153 (3 errs).
        assert clopper_pearson_ucb(0, 59, delta=0.05) <= 0.05
        assert clopper_pearson_ucb(0, 58, delta=0.05) > 0.05
        assert clopper_pearson_pvalue(3, 153, alpha=0.05) < 0.05

        # Embargoed blocks leave exact gap between slices:
        # [0..9], [15..24], [30..39], [45..54], [60..69], [75..84], [90..99] -> 7 blocks.
        means = embargoed_block_means(
            np.arange(100, dtype=np.float64), block_size=10, embargo_gap=5
        )
        assert means.size == 7
        assert means[0] == pytest.approx(4.5)
        assert means[1] == pytest.approx(19.5)
        assert means[-1] == pytest.approx(94.5)

    def test_rcps_ltt_95pct_selective_precision_and_fail_closed_empty_selection(self) -> None:
        """Finite-sample risk control on embargoed blocks + >= 95% selective precision regime!"""
        rng = np.random.default_rng(802)

        # Heterogeneous regime: 75% noisy (~52% acc, score in [0, 0.7]),
        # 25% high-conviction signal (~98.5% acc, score in [0.8, 1.0]).
        def _sample_regime(n: int) -> tuple[np.ndarray, np.ndarray]:
            is_high = rng.random(n) < 0.25
            scores = np.where(
                is_high, rng.uniform(0.80, 1.00, size=n), rng.uniform(0.0, 0.70, size=n)
            )
            p_ok = np.where(is_high, 0.985, 0.52)
            correct = rng.random(n) < p_ok
            return scores, correct

        # Use 90,000 calibration points -> 2,000 embargoed blocks (block_size=40, embargo_gap=5),
        # so P(0 selections in block) = 0.75^40 ~ 1e-5 with real min_block_selections=1 enforcement!
        sc_cal, ok_cal = _sample_regime(90_000)
        err_cal = (~ok_cal).astype(np.float64)
        sess_cal = np.arange(sc_cal.size, dtype=np.int64)
        grid = np.linspace(0.50, 0.95, 10)

        # 1) RCPS controls monotone marginal risk on embargoed blocks with grid-wide Bonferroni.
        attest = "m-dependent embargoed blocks verified by independent out-of-sample protocol"
        rcps = RCPSCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=40,
            embargo_gap=5,
            max_horizon_sessions=5,
            independence_assumption_attestation=attest,
        )
        rcps_res = rcps.calibrate(
            sc_cal, err_cal, grid, session_ids=sess_cal, effective_horizon_sessions=5
        )
        assert rcps_res.feasible and rcps_res.achieved_ucb <= 0.05
        assert rcps_res.multiplicity_method == "bonferroni"
        assert rcps_res.delta_effective == pytest.approx(0.05 / 10.0)
        assert rcps_res.certification_valid is True
        assert rcps_res.independence_assumption_attested is True
        assert rcps_res.empirical_dependence_screen_note == EMPIRICAL_DEPENDENCE_SCREEN_NOTE

        # 2) LTT with Holm-Bonferroni FWER certifies >= 95% selective precision (risk <= 0.05)!
        ltt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=40,
            embargo_gap=5,
            max_horizon_sessions=5,
            fwer_method="holm",
            risk_mode="selective",
            min_coverage_lcb=0.10,
            max_block_rows=40,
            independence_assumption_attestation=attest,
        )
        ltt_res = ltt.calibrate(
            sc_cal, err_cal, grid, session_ids=sess_cal, effective_horizon_sessions=5
        )
        assert ltt_res.feasible and ltt_res.certification_valid is True
        assert ltt_res.selected_ucb_at_fwer <= 0.05 + 1e-9
        assert 0.70 <= ltt_res.threshold <= 0.90

        # Evaluate on independent held-out test regime!
        sc_test, ok_test = _sample_regime(6000)
        metrics = evaluate_selective_regime(
            sc_test, ok_test, ltt_res.threshold, payoff_win=1.0, payoff_loss=1.0
        )
        assert metrics.unconditional_accuracy < 0.70
        assert metrics.selective_precision >= 0.95  # >= 95% target selective precision!
        assert metrics.precision_gain > 0.30
        assert metrics.coverage > 0.15
        assert metrics.payoff_ratio == 1.0
        assert metrics.expected_value_selected > 0.90

        # 3) Fail-closed protection: pure noise (~50% acc) MUST NOT certify <= 5% selective risk
        # even at threshold = 0.9999 where blocks have 0 selections!
        sc_noise = rng.uniform(0.0, 1.0, size=2000)
        err_noise = (rng.random(2000) < 0.50).astype(np.float64)
        sess_noise = np.arange(2000, dtype=np.int64)
        ltt_noise = ltt.calibrate(
            sc_noise,
            err_noise,
            [0.5, 0.8, 0.99, 0.9999],
            session_ids=sess_noise,
            effective_horizon_sessions=5,
        )
        assert not ltt_noise.feasible and math.isinf(ltt_noise.threshold)

    def test_p0_11_ltt_rejects_astra_block_size_weighted_counterexample(self) -> None:
        """Astra P0-11 regression: 40 blocks x 100 errors + 1,960 blocks x 1 correct trade
        has true trade-weighted risk 4000 / 5960 = 67.114% and MUST be strictly rejected!
        """
        n_blocks = 2000
        blk = 100
        emb = 1
        stride = blk + emb
        n_total = n_blocks * stride
        scores = np.zeros(n_total, dtype=np.float64)
        errors = np.zeros(n_total, dtype=np.float64)
        for b in range(n_blocks):
            s0 = b * stride
            if b < 40:
                # 40 bad blocks: select ALL 100 observations, ALL errors!
                scores[s0 : s0 + blk] = 1.0
                errors[s0 : s0 + blk] = 1.0
            else:
                # 1,960 tiny blocks: select ONLY 1 observation, correct (error = 0)!
                scores[s0] = 1.0
                errors[s0] = 0.0

        ltt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=blk,
            embargo_gap=emb,
            max_horizon_sessions=1,
            fwer_method="holm",
            risk_mode="selective",
        )
        res = ltt.calibrate(
            scores,
            errors,
            [0.5],
            session_ids=np.arange(n_total, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res.n_blocks == 2000
        assert res.empirical_risks[0] == pytest.approx(4000.0 / 5960.0, rel=1e-12)
        assert res.raw_p_values[0] == 1.0
        assert res.feasible is False and math.isinf(res.threshold)

    def test_p1_8_rcps_ltt_enforce_horizon_embargo_and_rcps_grid_multiplicity(self) -> None:
        """Astra P1-8 regression: reject embargo_gap=0 or < max_horizon_sessions, and verify
        RCPS grid-wide Bonferroni delta' = delta / |Lambda| per §17.5.5 L1220!
        """
        with pytest.raises(ValueError, match="embargo_gap"):
            RCPSCalibrator(alpha=0.05, delta=0.05, block_size=10, embargo_gap=0)
        with pytest.raises(ValueError, match="embargo_gap"):
            RCPSCalibrator(
                alpha=0.05, delta=0.05, block_size=10, embargo_gap=2, max_horizon_sessions=5
            )
        with pytest.raises(ValueError, match="embargo_gap"):
            LTTCalibrator(alpha=0.05, delta=0.05, block_size=10, embargo_gap=0)
        with pytest.raises(ValueError, match="embargo_gap"):
            LTTCalibrator(
                alpha=0.05, delta=0.05, block_size=10, embargo_gap=3, max_horizon_sessions=5
            )

        rng = np.random.default_rng(818)
        sc = rng.uniform(0.0, 1.0, size=600)
        err = (rng.random(600) < 0.02).astype(np.float64)
        sess = np.arange(600, dtype=np.int64)
        grid = np.linspace(0.1, 0.9, 9)

        rcps_bonf = RCPSCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=10,
            embargo_gap=5,
            max_horizon_sessions=5,
            multiplicity_method="bonferroni",
        )
        # Runtime horizon exceeding embargo_gap MUST fail closed!
        with pytest.raises(ValueError, match="effective_horizon_sessions"):
            rcps_bonf.calibrate(sc, err, grid, session_ids=sess, effective_horizon_sessions=10)

        res_bonf = rcps_bonf.calibrate(
            sc, err, grid, session_ids=sess, effective_horizon_sessions=5
        )
        rcps_fs = RCPSCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=10,
            embargo_gap=5,
            max_horizon_sessions=5,
            multiplicity_method="fixed_sequence",
        )
        res_fs = rcps_fs.calibrate(sc, err, grid, session_ids=sess, effective_horizon_sessions=5)
        assert res_bonf.delta_effective == pytest.approx(0.05 / 9.0)
        assert res_fs.delta_effective == pytest.approx(0.05)
        assert res_bonf.achieved_ucb >= res_fs.achieved_ucb
        assert res_bonf.grid_size == 9 and res_bonf.max_horizon_sessions == 5
        assert res_bonf.dependence_assumption == "m_dependent_embargoed_blocks"

    def test_pass2b_p0_11_ltt_full_grid_fwer_ucb_exact_two_threshold_witness(self) -> None:
        """Astra Pass 2B P0-11: 2,000 blocks x 100 (high: 99 right/blk; low: +1/blk with 101
        wrong) under Hoeffding + Holm (alpha=delta=0.05) MUST report full-grid FWER UCB
        0.03067482 (NOT single-rank 0.02787164)!
        """
        n_blocks = 2000
        blk = 100
        emb = 1
        stride = blk + emb
        n_total = n_blocks * stride
        scores = np.zeros(n_total, dtype=np.float64)
        errors = np.zeros(n_total, dtype=np.float64)
        # Spread the 101 errors uniformly across the 2,000 blocks (independent across blocks!).
        bad_blocks = {(k * 19) % n_blocks for k in range(101)}
        assert len(bad_blocks) == 101
        for b in range(n_blocks):
            s0 = b * stride
            scores[s0 : s0 + 99] = 0.80  # Selected by BOTH high (0.75) and low (0.25); all right!
            scores[s0 + 99] = 0.40  # Selected ONLY by low (0.25); wrong in 101 blocks!
            if b in bad_blocks:
                errors[s0 + 99] = 1.0

        ltt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=blk,
            embargo_gap=emb,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="selective",
            max_block_rows=blk,
        )
        res = ltt.calibrate(
            scores,
            errors,
            [0.25, 0.75],
            session_ids=np.arange(n_total, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res.feasible is True
        assert res.threshold == pytest.approx(0.25)
        assert res.selected_ucb_at_fwer == pytest.approx(0.03067482, abs=1e-6)
        assert res.selected_ucb_at_fwer > 0.030

    def test_pass2b_2b_p0_1_nan_loss_and_score_rejected_fail_closed(self) -> None:
        """Astra Pass 2B 2B-P0-1: NaN losses/scores MUST fail closed (never produce p=0.0!)."""
        assert empirical_bernstein_pvalue(np.array([0.0, float("nan"), 0.0]), alpha=0.05) == 1.0
        assert hoeffding_pvalue(np.array([0.0, float("nan"), 0.0]), alpha=0.05) == 1.0

        n = 400
        sess = np.arange(n, dtype=np.int64)
        sc = np.ones(n, dtype=np.float64)
        err_nan = np.zeros(n, dtype=np.float64)
        err_nan[10] = float("nan")

        ltt = LTTCalibrator(alpha=0.05, delta=0.05, block_size=10, embargo_gap=1)
        rcps = RCPSCalibrator(alpha=0.05, delta=0.05, block_size=10, embargo_gap=1)
        with pytest.raises(ValueError, match="non-finite"):
            ltt.calibrate(sc, err_nan, [0.5], session_ids=sess, effective_horizon_sessions=1)
        with pytest.raises(ValueError, match="non-finite"):
            rcps.calibrate(sc, err_nan, [0.5], session_ids=sess, effective_horizon_sessions=1)

        sc_nan = sc.copy()
        sc_nan[0] = float("nan")
        with pytest.raises(ValueError, match="non-finite"):
            ltt.calibrate(
                sc_nan, np.zeros(n), [0.5], session_ids=sess, effective_horizon_sessions=1
            )

    def test_pass2b_p1_8_session_embargo_enum_and_repeated_common_loss_rejected(self) -> None:
        """Astra Pass 2B P1-8: closed DependenceAssumption enum, session-counted embargo on
        multi-asset panels, required session_ids + horizon, and repeated-common-loss rejection!
        """
        # 1) Unchecked dependence_assumption string rejected!
        with pytest.raises(ValueError, match="Unsupported dependence_assumption"):
            RCPSCalibrator(dependence_assumption="totally_arbitrary_string")
        with pytest.raises(ValueError, match="Unsupported dependence_assumption"):
            LTTCalibrator(dependence_assumption="totally_arbitrary_string")
        # Valid enum accepted cleanly.
        rcps_ok = RCPSCalibrator(
            dependence_assumption=DependenceAssumption.BETA_MIXING_EMBARGOED_BLOCKS
        )
        assert rcps_ok.dependence_assumption == DependenceAssumption.BETA_MIXING_EMBARGOED_BLOCKS

        # 2) Omitting session_ids OR effective_horizon_sessions raises in certification mode!
        sc_s = np.ones(200, dtype=np.float64)
        err_s = (np.arange(200) % 20 == 0).astype(np.float64)
        sess_s = np.arange(200, dtype=np.int64)
        ltt_c = LTTCalibrator(block_size=10, embargo_gap=5, max_horizon_sessions=5)
        with pytest.raises(ValueError, match="session_ids"):
            ltt_c.calibrate(sc_s, err_s, [0.5], effective_horizon_sessions=5)
        with pytest.raises(ValueError, match="effective_horizon_sessions"):
            ltt_c.calibrate(sc_s, err_s, [0.5], session_ids=sess_s)

        # 3) Multi-asset panel: 50 assets/session x 200 sessions, block_size=10, embargo_gap=5
        # MUST yield 13 blocks separated by >= 5 FULL sessions (never 5 rows)!
        panel_sessions = np.repeat(np.arange(200, dtype=np.int64), 50)
        blocks = embargoed_session_block_indices(panel_sessions, block_size=10, embargo_gap=5)
        assert len(blocks) == 13
        for b0, b1 in zip(blocks[:-1], blocks[1:], strict=True):
            gap_sessions = int(panel_sessions[b1].min()) - int(panel_sessions[b0].max()) - 1
            assert gap_sessions >= 5

        # 4) Astra P1-8 witness: single common loss Z=0.0 repeated across 2,000 blocks MUST fail!
        n_rep = 2000 * 101
        sess_rep = np.arange(n_rep, dtype=np.int64)
        ltt_rep = LTTCalibrator(
            alpha=0.05, delta=0.05, block_size=100, embargo_gap=1, max_horizon_sessions=1
        )
        res_rep = ltt_rep.calibrate(
            np.ones(n_rep, dtype=np.float64),
            np.zeros(n_rep, dtype=np.float64),
            [0.5],
            session_ids=sess_rep,
            effective_horizon_sessions=1,
        )
        assert res_rep.feasible is False
        assert res_rep.certification_valid is False
        assert res_rep.dependence_check_passed is False
        assert "ZERO_EMPIRICAL_ERROR_INNOVATION_ACROSS_BLOCKS" in res_rep.dependence_check_failures

        # 5) Persistent high lag-1 autocorrelated blocks MUST fail closed too!
        n_ar = 200 * 11
        err_ar = np.zeros(n_ar, dtype=np.float64)
        # First 10 blocks have 1 error each, remaining 190 blocks have 0 -> lag1 ≈ 0.90!
        for b in range(10):
            err_ar[b * 11] = 1.0
        ltt_ar = LTTCalibrator(
            alpha=0.10, delta=0.05, block_size=10, embargo_gap=1, max_horizon_sessions=1
        )
        res_ar = ltt_ar.calibrate(
            np.ones(n_ar, dtype=np.float64),
            err_ar,
            [0.5],
            session_ids=np.arange(n_ar, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res_ar.feasible is False
        assert res_ar.dependence_check_passed is False
        assert any("EXCESSIVE_BLOCK_AUTOCORR" in f for f in res_ar.dependence_check_failures)

    def test_pass2b_2b_p1_2_min_block_selections_enforced_fail_closed(self) -> None:
        """Astra Pass 2B 2B-P1-2: 10,000 blocks of 20 with 1 correct selection/block MUST be
        rejected when min_block_selections=10!
        """
        n_blocks = 10_000
        blk = 20
        emb = 1
        stride = blk + emb
        n_total = n_blocks * stride
        scores = np.zeros(n_total, dtype=np.float64)
        errors = np.zeros(n_total, dtype=np.float64)
        # 1 correct selection per block + background errors on unselected rows.
        scores[::stride] = 1.0
        errors[1 :: (stride * 5)] = 1.0

        ltt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=blk,
            embargo_gap=emb,
            max_horizon_sessions=1,
            min_block_selections=10,
            risk_mode="selective",
        )
        res = ltt.calibrate(
            scores,
            errors,
            [0.5],
            session_ids=np.arange(n_total, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res.n_blocks == 10_000
        assert res.min_block_selections == 10
        assert res.n_underpopulated_blocks == 10_000
        assert res.raw_p_values[0] == 1.0
        assert res.feasible is False and math.isinf(res.threshold)

    def test_ca_ocrc_online_tracking_and_delayed_maturity_causality(self) -> None:
        # 1) Delayed maturity causality: mutating immature outcomes changes threshold by 0.0!
        ctrl_a = CAOCRCController(
            alpha=0.05, init_threshold=0.50, step_size=0.10, exploration_prob=0.05
        )
        ctrl_b = CAOCRCController(
            alpha=0.05, init_threshold=0.50, step_size=0.10, exploration_prob=0.05
        )
        ctrl_a.record_outcome(
            emit_ts_ns=10, matured_ts_ns=50, selected=True, loss=0.0, include_prob=1.0
        )
        ctrl_b.record_outcome(
            emit_ts_ns=10, matured_ts_ns=50, selected=True, loss=1.0, include_prob=1.0
        )

        # At t=49 (before maturity at 50), BOTH controllers must emit identical thresholds!
        dec_a = ctrl_a.decide(0.6, current_ts_ns=49)
        dec_b = ctrl_b.decide(0.6, current_ts_ns=49)
        assert dec_a == dec_b and ctrl_a.threshold == ctrl_b.threshold == 0.50

        # At t=50 (matured!), ctrl_b raises its threshold due to observed loss=1.0!
        ctrl_a.decide(0.6, current_ts_ns=50)
        ctrl_b.decide(0.6, current_ts_ns=50)
        assert ctrl_b.threshold > ctrl_a.threshold

        # 2) Long-run online tracking using REAL pi_t returned by decide() (NO max(pi_t, 1.0)!)
        ctrl = CAOCRCController(
            alpha=0.05,
            init_threshold=0.30,
            step_size=0.02,
            target_min_coverage=0.10,
            exploration_prob=0.05,
            seed=803,
        )
        rng = np.random.default_rng(803)
        selected_errors: list[float] = []
        for t in range(600):
            s = float(rng.uniform(0.0, 1.0))
            p_err = 0.02 if s >= 0.85 else 0.45
            err = 1.0 if rng.random() < p_err else 0.0
            sel, pi_t, _ = ctrl.decide(s, current_ts_ns=t)
            ctrl.record_outcome(
                emit_ts_ns=t,
                matured_ts_ns=t + 3,
                selected=sel,
                loss=err,
                include_prob=pi_t,
            )
            if t >= 200 and sel and pi_t == 1.0:
                selected_errors.append(err)
        assert ctrl.n_explored > 0  # Actual randomized exploration fired!
        assert ctrl.threshold >= 0.70
        assert len(selected_errors) > 10
        assert float(np.mean(selected_errors)) <= 0.12

    def test_p1_9_ca_ocrc_positive_propensity_randomized_exploration_and_unbiased_ipw(self) -> None:
        """Astra P1-9 regression: certified CA-OCRC rejects exploration_prob=0, requires
        recorded positive propensities, and preserves exact unbiased IPW at pi=0.01!
        """
        with pytest.raises(ValueError, match="exploration_prob > 0"):
            CAOCRCController(alpha=0.05, exploration_prob=0.0)

        ctrl = CAOCRCController(
            alpha=0.05,
            init_threshold=0.90,
            step_size=1e-4,
            threshold_min=0.0,
            threshold_max=1.0,
            target_min_coverage=0.0,
            exploration_prob=0.01,
            seed=819,
        )
        assert ctrl.certification_valid is True and ctrl.min_propensity == 0.01

        # Sub-floor include_prob on a selected outcome MUST raise ValueError!
        with pytest.raises(ValueError, match="min_propensity"):
            ctrl.record_outcome(
                emit_ts_ns=0, matured_ts_ns=1, selected=True, loss=0.0, include_prob=0.005
            )

        # Run 30,000 trials strictly below threshold -> randomized exploration at pi=0.01!
        # Exact unbiased IPW weight MUST be 1 / 0.01 = 100.0 (NEVER clipped to 20.0 -> 0.2)!
        n_trials = 30_000
        for t in range(n_trials):
            sel, pi_t, _ = ctrl.decide(0.10, current_ts_ns=t)
            assert pi_t == pytest.approx(0.01)
            ctrl.record_outcome(
                emit_ts_ns=t,
                matured_ts_ns=t,
                selected=sel,
                loss=0.05,  # Neutral loss == alpha keeps threshold steady while accumulating IPW!
                include_prob=pi_t,
            )
        ctrl.drain_matured(n_trials)
        assert ctrl.n_explored > 150
        assert ctrl.last_ipw_weight == pytest.approx(100.0, rel=1e-12)
        mean_weighted_inclusion = ctrl.ipw_weight_sum / float(n_trials)
        assert abs(mean_weighted_inclusion - 1.0) < 0.15  # Unbiased ~1.0 (NOT 0.20!)

    def test_pass2b_p1_9_record_outcome_requires_propensity_or_decision_id(self) -> None:
        """Astra Pass 2B P1-9: omitting include_prob MUST raise ValueError (never default 1.0!),
        and decide_with_id + decision_id binds exact exploration propensity (0.01 -> weight 100)!
        """
        ctrl = CAOCRCController(
            alpha=0.05, init_threshold=0.90, step_size=1e-4, exploration_prob=0.01, seed=820
        )
        # Omitting both include_prob and decision_id MUST raise!
        with pytest.raises(ValueError, match="include_prob is required"):
            ctrl.record_outcome(emit_ts_ns=0, matured_ts_ns=1, selected=True, loss=0.0)

        # Find an explored decision via decide_with_id and bind it by decision_id alone!
        explored_id = None
        explored_t = -1
        for t in range(2000):
            dec_id, sel, pi_t, _ = ctrl.decide_with_id(0.10, current_ts_ns=t)
            if sel:
                assert pi_t == pytest.approx(0.01)
                explored_id = dec_id
                explored_t = t
                break
        assert explored_id is not None

        # Conflicting include_prob=1.0 against recorded pi=0.01 MUST raise!
        ctrl_bad = CAOCRCController(
            alpha=0.05, init_threshold=0.90, step_size=1e-4, exploration_prob=0.01, seed=820
        )
        bad_id, _, _, _ = ctrl_bad.decide_with_id(0.10, current_ts_ns=0)
        with pytest.raises(ValueError, match="contradicts recorded propensity"):
            ctrl_bad.record_outcome(
                emit_ts_ns=0,
                matured_ts_ns=1,
                selected=False,
                loss=0.0,
                include_prob=1.0,
                decision_id=bad_id,
            )

        # Recording via decision_id applies exact weight 1 / 0.01 == 100.0 and forbids reuse!
        ctrl.record_outcome(
            emit_ts_ns=explored_t,
            matured_ts_ns=explored_t + 1,
            selected=True,
            loss=0.05,
            decision_id=explored_id,
        )
        ctrl.drain_matured(explored_t + 1)
        assert ctrl.last_ipw_weight == pytest.approx(100.0, rel=1e-12)
        with pytest.raises(ValueError, match="Unknown or already-recorded decision_id"):
            ctrl.record_outcome(
                emit_ts_ns=explored_t,
                matured_ts_ns=explored_t + 1,
                selected=True,
                loss=0.05,
                decision_id=explored_id,
            )

    def test_pass3b_p0_1_ltt_variable_row_count_blocks_weighted_by_rows(self) -> None:
        """Astra Pass 3B 3B-P0-1: 2,000 retained 1-session blocks alternating 1 row and 5 rows
        (1 selected/block -> true row coverage = 1/3, NOT unweighted block-mean 0.60!) MUST NOT
        certify min_coverage_lcb=0.50!
        """
        n_blocks = 2_000
        scores_parts: list[np.ndarray] = []
        errors_parts: list[np.ndarray] = []
        sess_parts: list[np.ndarray] = []
        s_cursor = 0
        for b in range(n_blocks):
            n_rows = 1 if (b % 2 == 0) else 5
            sc_b = np.zeros(n_rows, dtype=np.float64)
            sc_b[0] = 1.0  # 1 selected row in this retained block
            err_b = np.zeros(n_rows, dtype=np.float64)
            if b % 100 == 0:
                err_b[0] = 1.0  # 1% selective error rate across blocks
            scores_parts.append(sc_b)
            errors_parts.append(err_b)
            sess_parts.append(np.full(n_rows, s_cursor, dtype=np.int64))
            s_cursor += 1
            # Embargo session with identical row & selection mix (1 selected per session)
            scores_parts.append(sc_b.copy())
            errors_parts.append(np.zeros(n_rows, dtype=np.float64))
            sess_parts.append(np.full(n_rows, s_cursor, dtype=np.int64))
            s_cursor += 1

        scores = np.concatenate(scores_parts)
        errors = np.concatenate(errors_parts)
        sessions = np.concatenate(sess_parts)

        # True row coverage across retained blocks = 2,000 / 6,000 = 1/3 < 0.50!
        ltt_hi = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.50,
            max_block_rows=5,
            independence_assumption_attestation="verified variable-row panel",
        )
        res_hi = ltt_hi.calibrate(
            scores, errors, [0.5], session_ids=sessions, effective_horizon_sessions=1
        )
        assert res_hi.n_blocks == n_blocks
        assert res_hi.dependence_check_passed is True
        assert res_hi.empirical_coverages[0] == pytest.approx(1.0 / 3.0, abs=1e-12)
        assert res_hi.feasible is False
        assert res_hi.raw_p_values[0] == 1.0

        # With min_coverage_lcb=0.20 (< 1/3) on realistic non-periodic errors, LTT certifies!
        rng = np.random.default_rng(301)
        errors_iid = np.zeros_like(errors)
        row_cursor = 0
        for b in range(n_blocks):
            n_rows = 1 if (b % 2 == 0) else 5
            if rng.random() < 0.02:
                errors_iid[row_cursor] = 1.0
            row_cursor += 2 * n_rows
        ltt_lo = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.20,
            max_block_rows=5,
            independence_assumption_attestation="verified variable-row panel",
        )
        res_lo = ltt_lo.calibrate(
            scores, errors_iid, [0.5], session_ids=sessions, effective_horizon_sessions=1
        )
        assert res_lo.feasible is True and res_lo.certification_valid is True
        assert res_lo.empirical_coverages[0] == pytest.approx(1.0 / 3.0, abs=1e-12)

    def test_pass3b_p1_8_alternating_blocks_zero_var_override_and_attestation(self) -> None:
        """Astra Pass 3B P1-8:
        1. Alternating [0.0, 0.01, 0.0, 0.01, ...] across 2,000 blocks is REJECTED by two-sided
           |acf(1..K)| + Wald-Wolfowitz runs screen!
        2. allow_zero_variance_errors=True ALWAYS forces certification_valid=False!
        3. Missing independence_assumption_attestation forces certification_valid=False, and
           empirical_dependence_screen_note explicitly discloses screen-only status!
        4. Two-half regime shift between first & second half of calibration blocks is REJECTED!
        """
        # 1) Exact Astra Max alternating [0, 0.01] witness (2,000 blocks of 100, embargo=1):
        n_blocks = 2_000
        blk = 100
        stride = blk + 1
        n_tot = n_blocks * stride
        scores = np.ones(n_tot, dtype=np.float64)
        errors = np.zeros(n_tot, dtype=np.float64)
        for b in range(n_blocks):
            if b % 2 == 1:
                errors[b * stride] = 1.0  # Block mean = 0.01 on odd blocks, 0.00 on even blocks!
        sess = np.arange(n_tot, dtype=np.int64)

        ltt_alt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=blk,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            max_block_rows=blk,
            independence_assumption_attestation="caller attestation still blocked by screen",
        )
        res_alt = ltt_alt.calibrate(
            scores, errors, [0.5], session_ids=sess, effective_horizon_sessions=1
        )
        assert res_alt.feasible is False
        assert res_alt.dependence_check_passed is False
        assert res_alt.certification_valid is False
        assert any("EXCESSIVE_BLOCK_AUTOCORR" in f for f in res_alt.dependence_check_failures)
        assert any(
            "EXCESSIVE_BLOCK_RUNS_NONRANDOMNESS" in f for f in res_alt.dependence_check_failures
        )
        assert res_alt.empirical_dependence_screen_note == EMPIRICAL_DEPENDENCE_SCREEN_NOTE

        # 2) allow_zero_variance_errors=True MUST force certification_valid=False in RCPS & LTT!
        n_z = 200 * 11
        sc_z = np.ones(n_z, dtype=np.float64)
        err_z = np.zeros(n_z, dtype=np.float64)
        sess_z = np.arange(n_z, dtype=np.int64)
        rcps_zv = RCPSCalibrator(
            alpha=0.10,
            delta=0.05,
            block_size=10,
            embargo_gap=1,
            max_horizon_sessions=1,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="attested",
        )
        res_rzv = rcps_zv.calibrate(
            sc_z, err_z, [0.5], session_ids=sess_z, effective_horizon_sessions=1
        )
        assert res_rzv.feasible is True
        assert res_rzv.certification_valid is False

        ltt_zv = LTTCalibrator(
            alpha=0.10,
            delta=0.05,
            block_size=10,
            embargo_gap=1,
            max_horizon_sessions=1,
            max_block_rows=10,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="attested",
        )
        res_lzv = ltt_zv.calibrate(
            sc_z, err_z, [0.5], session_ids=sess_z, effective_horizon_sessions=1
        )
        assert res_lzv.feasible is True
        assert res_lzv.certification_valid is False

        # 3) Missing attestation sets attested=False and certification_valid=False!
        rng = np.random.default_rng(318)
        n_ok = 400 * 11
        err_ok = (rng.random(n_ok) < 0.02).astype(np.float64)
        sc_ok = np.ones(n_ok, dtype=np.float64)
        sess_ok = np.arange(n_ok, dtype=np.int64)
        res_no_att = RCPSCalibrator(
            alpha=0.10, delta=0.05, block_size=10, embargo_gap=1, max_horizon_sessions=1
        ).calibrate(sc_ok, err_ok, [0.5], session_ids=sess_ok, effective_horizon_sessions=1)
        assert res_no_att.feasible is True
        assert res_no_att.dependence_check_passed is True
        assert res_no_att.independence_assumption_attested is False
        assert res_no_att.certification_valid is False

        # 4) Two-half regime shift (first 100 blocks ~1% err, second 100 blocks ~15% err) REJECTED!
        n_rs = 200 * 21
        err_rs = np.zeros(n_rs, dtype=np.float64)
        err_rs[: n_rs // 2] = (rng.random(n_rs // 2) < 0.01).astype(np.float64)
        err_rs[n_rs // 2 :] = (rng.random(n_rs - n_rs // 2) < 0.15).astype(np.float64)
        res_rs = LTTCalibrator(
            alpha=0.25,
            delta=0.05,
            block_size=20,
            embargo_gap=1,
            max_horizon_sessions=1,
            independence_assumption_attestation="attested",
        ).calibrate(
            np.ones(n_rs, dtype=np.float64),
            err_rs,
            [0.5],
            session_ids=np.arange(n_rs, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res_rs.feasible is False and res_rs.dependence_check_passed is False
        assert any(
            "BLOCK_SPLIT_REGIME_SHIFT_DETECTED" in f for f in res_rs.dependence_check_failures
        )

    def test_pass3b_p1_9_rejected_record_outcome_does_not_consume_decision_id(self) -> None:
        """Astra Pass 3B P1-9: a rejected record_outcome call MUST NOT pop/consume decision_id,
        so a corrected retry with the SAME decision_id succeeds cleanly!
        """
        ctrl = CAOCRCController(
            alpha=0.05, init_threshold=0.90, step_size=1e-4, exploration_prob=0.01, seed=319
        )
        explored_id = None
        explored_t = -1
        for t in range(2_000):
            dec_id, sel, pi_t, _ = ctrl.decide_with_id(0.10, current_ts_ns=t)
            if sel:
                assert pi_t == pytest.approx(0.01)
                explored_id = dec_id
                explored_t = t
                break
        assert explored_id is not None

        # 1) Invalid include_prob mismatch -> raises WITHOUT consuming decision_id!
        with pytest.raises(ValueError, match="contradicts recorded propensity"):
            ctrl.record_outcome(
                emit_ts_ns=explored_t,
                matured_ts_ns=explored_t + 1,
                selected=True,
                loss=0.05,
                include_prob=1.0,
                decision_id=explored_id,
            )
        # 2) Invalid NaN loss -> raises WITHOUT consuming decision_id!
        with pytest.raises(ValueError, match="loss must be finite and non-negative"):
            ctrl.record_outcome(
                emit_ts_ns=explored_t,
                matured_ts_ns=explored_t + 1,
                selected=True,
                loss=float("nan"),
                decision_id=explored_id,
            )
        # 3) Invalid matured_ts_ns < emit_ts_ns -> raises WITHOUT consuming decision_id!
        with pytest.raises(ValueError, match="matured_ts_ns"):
            ctrl.record_outcome(
                emit_ts_ns=explored_t,
                matured_ts_ns=explored_t - 1,
                selected=True,
                loss=0.05,
                decision_id=explored_id,
            )
        # 4) Corrected retry with the EXACT SAME decision_id succeeds with weight 100.0!
        ctrl.record_outcome(
            emit_ts_ns=explored_t,
            matured_ts_ns=explored_t + 1,
            selected=True,
            loss=0.05,
            decision_id=explored_id,
        )
        ctrl.drain_matured(explored_t + 1)
        assert ctrl.last_ipw_weight == pytest.approx(100.0, rel=1e-12)
        # 5) ONLY after successful acceptance does duplicate reuse raise!
        with pytest.raises(ValueError, match="Unknown or already-recorded decision_id"):
            ctrl.record_outcome(
                emit_ts_ns=explored_t,
                matured_ts_ns=explored_t + 1,
                selected=True,
                loss=0.05,
                decision_id=explored_id,
            )


# ===========================================================================
# 6. PurgedScalerV15 Tests (Zero-Purge Fix, FM-8, QuantMind Anti-Saturation!)
# ===========================================================================


class TestPurgedScalerV15:
    def test_rejects_zero_and_under_horizon_purge_gap(self) -> None:
        with pytest.raises(ValueError, match="Zero-purge scalers are forbidden"):
            PurgedScalerV15(
                market_id=1, max_horizon_sessions=5, purge_gap_sessions=0, embargo_sessions=5
            )

        with pytest.raises(ValueError, match="horizon boundary leakage"):
            PurgedScalerV15(
                market_id=1, max_horizon_sessions=21, purge_gap_sessions=5, embargo_sessions=5
            )

        with pytest.raises(ValueError, match="embargo_sessions"):
            PurgedScalerV15(
                market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=0
            )

        # Explicit ablation override allowed, but marked ineligible for V15 certification!
        abl = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=0,
            embargo_sessions=0,
            allow_zero_purge_ablation=True,
        )
        assert abl.eligible_for_v15_cert is False

    def test_zero_train_val_leakage_across_horizon_boundary_and_fm8_isolation(self) -> None:
        rng = np.random.default_rng(901)
        # 200 distinct sessions x 5 assets/session = 1000 rows in US (market_id=1).
        n_sess = 200
        n_assets = 5
        sessions = np.repeat(np.arange(1000, 1000 + n_sess, dtype=np.int64), n_assets)
        x_a = rng.normal(0.0, 2.0, size=(n_sess * n_assets, 6))

        split = build_single_market_purged_split(
            sessions,
            market_id=1,
            max_horizon_sessions=10,
            purge_gap_sessions=10,
            embargo_sessions=5,
            train_frac=0.70,
        )
        assert split.val_start_session == 1140
        assert int(split.train_sessions[-1]) == 1124  # Exact 10 purge + 5 embargo gap!
        assert split.purged_sessions.size == 10
        assert split.embargoed_sessions.size == 5
        assert split.val_sessions.size == 60

        # Verify Tier A FM-8 split contract (70% century + 30% modern, 0% cross-market).
        fm8 = FM8TierASplitSpec(market_id=1)
        assert (
            fm8.century_weight == 0.70
            and fm8.modern_weight == 0.30
            and fm8.cross_market_weight == 0.0
        )

        # Mutate EVERY row in purge (1125..1134), embargo (1135..1139), and val (1140..1199)!
        x_b = x_a.copy()
        boundary_and_future = sessions >= 1125
        x_b[boundary_and_future] += 1e6

        sc_a = PurgedScalerV15(
            market_id=1, max_horizon_sessions=10, purge_gap_sessions=10, embargo_sessions=5
        )
        sc_b = PurgedScalerV15(
            market_id=1, max_horizon_sessions=10, purge_gap_sessions=10, embargo_sessions=5
        )
        # Supply verified maturity & publication clocks for full V15 certification eligibility!
        day_ns = 86_400_000_000_000
        pub_ts = sessions * day_ns
        mat_ts = (sessions + 10) * day_ns
        val_start_ts = int(split.val_start_session) * day_ns
        train_cutoff_ts = int(split.train_sessions[-1]) * day_ns

        sc_a.fit(
            x_a,
            sessions,
            val_start_session=split.val_start_session,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=train_cutoff_ts,
        )
        sc_b.fit(
            x_b,
            sessions,
            val_start_session=split.val_start_session,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=train_cutoff_ts,
        )

        assert sc_a.eligible_for_v15_cert is True
        assert sc_a.cert_receipt_ is not None and sc_a.cert_receipt_.maturity_clock_verified
        assert sc_a.cert_receipt_.publication_clock_verified
        assert (
            sc_a.retained_train_days_sha256_
            == sc_b.retained_train_days_sha256_
            == split.retained_train_days_sha256
        )
        assert sc_a.center_ is not None and sc_b.center_ is not None
        assert sc_a.scale_ is not None and sc_b.scale_ is not None
        assert_zero_drift_disabled(sc_b.center_, sc_a.center_, label="purged_scaler_center_leak")
        assert_zero_drift_disabled(sc_b.scale_, sc_a.scale_, label="purged_scaler_scale_leak")

        # FM-8 cross-market contamination rejection & zero-drift isolation!
        mkts_mixed = np.concatenate(
            [np.ones(sessions.size, dtype=np.int64), np.full(200, 2, dtype=np.int64)]
        )
        sess_mixed = np.concatenate([sessions, np.repeat(np.arange(1000, 1040, dtype=np.int64), 5)])
        x_mixed_1 = np.vstack([x_a, rng.normal(0.0, 1.0, size=(200, 6))])
        x_mixed_2 = np.vstack([x_a, rng.normal(500.0, 100.0, size=(200, 6))])

        with pytest.raises(ValueError, match="FM-8 cross-market contamination"):
            PurgedScalerV15(market_id=1, strict_single_market=True).fit(
                x_mixed_1,
                sess_mixed,
                val_start_session=split.val_start_session,
                market_ids=mkts_mixed,
            )

        sc_iso1 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=10,
            purge_gap_sessions=10,
            embargo_sessions=5,
            strict_single_market=False,
        ).fit(
            x_mixed_1, sess_mixed, val_start_session=split.val_start_session, market_ids=mkts_mixed
        )
        sc_iso2 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=10,
            purge_gap_sessions=10,
            embargo_sessions=5,
            strict_single_market=False,
        ).fit(
            x_mixed_2, sess_mixed, val_start_session=split.val_start_session, market_ids=mkts_mixed
        )
        assert sc_iso1.center_ is not None and sc_iso2.center_ is not None
        assert sc_iso1.scale_ is not None and sc_iso2.scale_ is not None
        assert_zero_drift_disabled(sc_iso2.center_, sc_iso1.center_, label="fm8_scaler_center")
        assert_zero_drift_disabled(sc_iso2.scale_, sc_iso1.scale_, label="fm8_scaler_scale")

    def test_quantmind_saturation_drops_from_over_45pct_to_under_1pct_non_tautologically(
        self,
    ) -> None:
        """Reproduces CN ch19 >45% |z|>=8 saturation under legacy mask=[1] hard-clip scaler
        and proves PurgedScalerV15 (mask_shape=[2] + asinh) drops it to <1% while keeping
        IQR_z >= 0.25 and Spearman rank preservation > 0.999 (Gate_QM_3!).
        """
        rng = np.random.default_rng(902)
        n_sess = 160
        n_assets = 25
        n_rows = n_sess * n_assets
        sessions = np.repeat(np.arange(n_sess, dtype=np.int64), n_assets)

        # Build realistic 24-ch QuantMind panel with sparse news events + 21-session carry decay!
        x = np.zeros((n_rows, 24), dtype=np.float64)
        event_mask = np.zeros(n_rows, dtype=np.int8)
        carry_mask = np.zeros(n_rows, dtype=np.int8)

        # Simulate per-asset event & exponential decay carry (matching real CN quantmind_v2
        # where CSR rows stay observed across 21d carry + macro while ch19 decays to 1e-11 dust).
        for a in range(n_assets):
            decay_1d = 0.0
            decay_5d = 0.0
            days_since_ev = 999
            for s in range(n_sess):
                idx = s * n_assets + a
                # Macro ch18 present on active sessions.
                x[idx, 18] = float(rng.normal(0.0, 0.8))
                if rng.random() < 0.05:
                    # Event day!
                    event_mask[idx] = 1
                    carry_mask[idx] = 1
                    days_since_ev = 0
                    sent = float(rng.standard_t(df=4) * 0.6)
                    x[idx, :18] = rng.normal(0.0, 0.7, size=18)
                    decay_1d = sent
                    decay_5d = 0.7 * decay_5d + sent
                    x[idx, 19] = decay_1d
                    x[idx, 20] = decay_5d
                    x[idx, 21:24] = rng.normal(0.0, 0.5, size=3)
                else:
                    days_since_ev += 1
                    if days_since_ev <= 21:
                        carry_mask[idx] = 1
                        # Rapid 1d decay (0.08^k) puts >50% of CSR rows into <=1e-10 dust!
                        decay_1d *= 0.08
                        decay_5d *= 0.55
                        x[idx, 19] = decay_1d
                        x[idx, 20] = decay_5d
                        x[idx, 21:24] = rng.normal(0.0, 0.25, size=3) * (0.85**days_since_ev)
                    else:
                        # Row observed in legacy mask_1d due to macro ch18 with ch19 == 0.0!
                        x[idx, 19] = 0.0
                        x[idx, 20] = 0.0

        # Legacy mask_shape=[1] marks any CSR row with macro or carry present as observed!
        mask_1d = np.ones(n_rows, dtype=np.int8)
        mask_2d = np.column_stack([event_mask, carry_mask])

        val_start = 112
        train_legacy = (sessions < val_start) & (mask_1d == 1)

        # Legacy mask_shape=[1] IQR scaler (no floor, no dust exclusion, hard linear z):
        ch19_train_legacy = x[train_legacy, 19]
        c_leg = float(np.median(ch19_train_legacy))
        q25, q75 = np.quantile(ch19_train_legacy, [0.25, 0.75])
        s_leg = max(float(q75 - q25) / 1.349, 1e-12)
        eval_obs = (sessions >= val_start) & (mask_1d == 1)
        z_leg_ch19 = (x[eval_obs, 19] - c_leg) / s_leg
        legacy_sat_rate = float(np.mean(np.abs(z_leg_ch19) >= 8.0))
        assert legacy_sat_rate > 0.45, f"Expected legacy >45% saturation, got {legacy_sat_rate:.2%}"

        # V15 PurgedScalerV15 with mask_shape=[2] + scale_min=0.05 + smooth asinh + full clocks!
        epoch_base = 1_577_836_800_000_000_000  # 2020-01-01T00:00:00Z
        day_ns = 86_400_000_000_000
        pub_ts = epoch_base + sessions * day_ns
        mat_ts = epoch_base + (sessions + 5) * day_ns
        val_start_ts = epoch_base + val_start * day_ns
        train_cutoff_ts = epoch_base + (val_start - 10) * day_ns
        scaler = PurgedScalerV15(
            market_id=2,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            scale_min=0.05,
            clip_limit=8.0,
            carry_active_eps=1e-3,
        )
        scaler.fit(
            x,
            sessions,
            val_start_session=val_start,
            mask=mask_2d,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=train_cutoff_ts,
        )

        eval_rows = sessions >= val_start
        # Assign 2 distinct eras across eval window for per-era Gate_QM_3 verification!
        eval_eras = np.where(sessions[eval_rows] < val_start + 24, 1, 2)
        health = scaler.audit_transform_health(
            x[eval_rows], mask=mask_2d[eval_rows], era_ids=eval_eras
        )
        v15_ch19_sat = float(health.per_channel_saturation_ge_8[19])

        # Sealed Gate_QM_3 (§20.3.3 L1575): saturation <= 0.5%, fallback < 5%,
        # IQR_z >= 0.25, Spearman >= 0.99, per-era coverage & signal vs constant control!
        assert v15_ch19_sat <= GATE_QM3_MAX_SATURATION_RATE
        assert health.saturation_rate_ge_8 <= GATE_QM3_MAX_SATURATION_RATE
        assert health.fallback_rate < 0.05 and health.effective_fallback_rate < 0.05
        assert health.per_channel_iqr_z[19] >= 0.25
        assert health.min_active_iqr_z >= 0.25
        assert health.min_active_spearman > 0.999
        assert health.signal_beats_constant_control is True
        assert health.gate_qm3_passed is True and health.gate_qm3_failures == ()

        # Inverse transform round-trip & JSON serialization check.
        z_eval = scaler.transform(x[eval_rows], mask=mask_2d[eval_rows])
        active_eval = scaler._active_matrix_for_mask(x[eval_rows], mask_2d[eval_rows], None)
        x_rec = scaler.inverse_transform(z_eval)
        np.testing.assert_allclose(
            x_rec[active_eval], x[eval_rows][active_eval], rtol=1e-10, atol=1e-10
        )
        payload = scaler.to_dict()
        assert payload["scaler_version"] == "v15_purged_asinh"
        assert payload["eligible_for_v15_cert"] is True
        assert payload["cert_receipt"]["maturity_clock_verified"] is True
        assert payload["cert_receipt"]["publication_clock_verified"] is True
        assert len(payload["retained_train_days_sha256"]) == 64

    def test_p0_12_cert_eligibility_requires_post_fit_clocks_and_5_session_embargo(self) -> None:
        """Astra P0-12 regression: eligibility is derived strictly post-fit from verified
        retained rows, requiring embargo >= 5 AND both maturity & publication clocks!
        """
        rng = np.random.default_rng(912)
        n_sess = 100
        sessions = np.repeat(np.arange(n_sess, dtype=np.int64), 4)
        x = rng.normal(0.0, 1.0, size=(sessions.size, 4))
        epoch_base = 1_577_836_800_000_000_000  # 2020-01-01T00:00:00Z
        day_ns = 86_400_000_000_000
        pub_ts = epoch_base + sessions * day_ns
        mat_ts = epoch_base + (sessions + 5) * day_ns
        val_start = 70
        val_start_ts = epoch_base + val_start * day_ns
        train_cutoff_ts = epoch_base + (val_start - 10) * day_ns

        # 1) Pre-fit eligibility MUST be False!
        sc_prefit = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        )
        assert sc_prefit.eligible_for_v15_cert is False and sc_prefit.cert_receipt_ is None

        # 2) Astra counterexample: embargo=1 (< 5) MUST NOT qualify even with full clocks!
        sc_emb1 = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=1
        )
        sc_emb1.fit(
            x,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=train_cutoff_ts,
        )
        assert sc_emb1.eligible_for_v15_cert is False
        assert sc_emb1.cert_receipt_ is not None
        assert f"EMBARGO_BELOW_{CERT_MIN_EMBARGO_SESSIONS}_SESSIONS" in (
            sc_emb1.cert_receipt_.ineligible_reasons
        )

        # 3) Missing maturity/publication clocks MUST NOT qualify even with embargo=5!
        sc_noclock = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        )
        sc_noclock.fit(x, sessions, val_start_session=val_start)
        assert sc_noclock.eligible_for_v15_cert is False
        assert sc_noclock.cert_receipt_ is not None
        assert "MISSING_OR_UNVERIFIED_MATURITY_CLOCK" in sc_noclock.cert_receipt_.ineligible_reasons
        assert (
            "MISSING_OR_UNVERIFIED_PUBLICATION_CLOCK" in sc_noclock.cert_receipt_.ineligible_reasons
        )

        # 4) Old-session row whose terminal label matures inside val OR input arrives late is
        # filtered out by the mandatory clocks -> 0.000e+00 drift & certified receipt!
        mat_late = mat_ts.copy()
        pub_late = pub_ts.copy()
        mat_late[0] = val_start_ts + 100  # Old session 0 label matures inside validation!
        pub_late[1] = train_cutoff_ts + 100  # Old session 0 input published after cutoff!
        x_mut = x.copy()
        x_mut[0] = 1e6
        x_mut[1] = -1e6

        sc_c1 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
        ).fit(
            x,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_late,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_late,
            train_cutoff_ts_ns=train_cutoff_ts,
        )
        sc_c2 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
        ).fit(
            x_mut,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_late,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_late,
            train_cutoff_ts_ns=train_cutoff_ts,
        )
        assert sc_c1.eligible_for_v15_cert is True
        assert sc_c1.cert_receipt_ is not None
        assert sc_c1.cert_receipt_.max_retained_matured_ts_ns is not None
        assert sc_c1.cert_receipt_.max_retained_matured_ts_ns < val_start_ts
        assert sc_c1.cert_receipt_.max_retained_public_avail_ts_ns is not None
        assert sc_c1.cert_receipt_.max_retained_public_avail_ts_ns <= train_cutoff_ts
        assert sc_c1.center_ is not None and sc_c2.center_ is not None
        assert sc_c1.scale_ is not None and sc_c2.scale_ is not None
        assert_zero_drift_disabled(sc_c2.center_, sc_c1.center_, label="p0_12_late_row_center")
        assert_zero_drift_disabled(sc_c2.scale_, sc_c1.scale_, label="p0_12_late_row_scale")

    def test_p1_10_gate_qm3_enforces_0_5pct_saturation_5pct_fallback_no_omission_and_eras(
        self,
    ) -> None:
        """Astra P1-10 regression: 2/24 constant/degenerate channels (8.33% >= 5%), >0.5%
        saturation, constant control, and empty/saturated era MUST all fail Gate_QM_3!
        """
        rng = np.random.default_rng(910)
        n_sess = 120
        n_assets = 10
        sessions = np.repeat(np.arange(n_sess, dtype=np.int64), n_assets)
        x_24 = rng.normal(0.0, 1.0, size=(sessions.size, 24))
        # Astra counterexample: 2/24 constant channels => 8.33% fallback >= 5%!
        x_24[:, 0] = 0.0
        x_24[:, 1] = 3.14

        sc_deg = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        ).fit(x_24, sessions, val_start_session=84)
        eval_x = x_24[sessions >= 84]
        audit_deg = sc_deg.audit_transform_health(eval_x)
        assert audit_deg.fallback_rate == pytest.approx(2.0 / 24.0)
        assert audit_deg.effective_fallback_rate >= 2.0 / 24.0
        assert audit_deg.n_degenerate_channels == 2
        # Constant channels MUST NOT be omitted from min_active_iqr_z / min_active_spearman!
        assert audit_deg.min_active_iqr_z == 0.0
        assert audit_deg.min_active_spearman == 0.0
        assert audit_deg.gate_qm3_passed is False
        assert any("FALLBACK_RATE" in f for f in audit_deg.gate_qm3_failures)

        # > 0.5% saturation (extreme outliers hitting clip_limit=8.0) MUST fail Gate_QM_3!
        x_clean = rng.normal(0.0, 1.0, size=(sessions.size, 24))
        sc_ok = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        ).fit(x_clean, sessions, val_start_session=84)
        eval_sat = x_clean[sessions >= 84].copy()
        n_eval = eval_sat.shape[0]
        # Inject 2% huge values (>= sinh(8.5) ~ 2457) across all channels -> > 0.5% saturation!
        eval_sat[: max(1, int(0.02 * n_eval)), :] = 1e6
        audit_sat = sc_ok.audit_transform_health(eval_sat)
        assert audit_sat.saturation_rate_ge_8 > GATE_QM3_MAX_SATURATION_RATE
        assert audit_sat.gate_qm3_passed is False
        assert any("OVERALL_SATURATION" in f for f in audit_sat.gate_qm3_failures)

        # Constant-median control MUST fail signal preservation vs constant control!
        eval_const = np.tile(sc_ok.center_, (n_eval, 1))
        audit_const = sc_ok.audit_transform_health(eval_const)
        assert audit_const.signal_beats_constant_control is False
        assert audit_const.gate_qm3_passed is False

        # Per-era failure: era 2 has 0 active rows (masked out) -> Gate_QM_3 MUST fail!
        eval_ok = x_clean[sessions >= 84]
        eras = np.where(np.arange(n_eval) < n_eval // 2, 1, 2)
        mask_era = np.ones((n_eval, 24), dtype=np.bool_)
        mask_era[eras == 2] = False
        audit_era = sc_ok.audit_transform_health(eval_ok, mask=mask_era, era_ids=eras)
        assert audit_era.per_era_coverage[2] == 0.0
        assert audit_era.gate_qm3_passed is False
        assert any("ERA_2_ZERO_ACTIVE_COVERAGE" in f for f in audit_era.gate_qm3_failures)

    def test_pass2b_p0_12_rejects_int64_min_nat_and_nonpositive_sentinel_timestamps(self) -> None:
        """Astra Pass 2B P0-12: all-INT64_MIN / NumPy NaT / <= 0 / mat < pub timestamps MUST
        NOT receive an eligible certification receipt (and raise when require_cert_clocks=True)!
        """
        rng = np.random.default_rng(9122)
        n_sess = 80
        sessions = np.repeat(np.arange(n_sess, dtype=np.int64), 4)
        x = rng.normal(0.0, 1.0, size=(sessions.size, 4))
        epoch_base = 1_577_836_800_000_000_000
        day_ns = 86_400_000_000_000
        val_start = 56
        val_start_ts = epoch_base + val_start * day_ns
        train_cutoff_ts = epoch_base + (val_start - 10) * day_ns

        # 1) All-INT64_MIN (NumPy datetime64('NaT', 'ns') integer sentinel!) MUST be rejected!
        nat_ts = np.full(sessions.size, np.datetime64("NaT", "ns")).astype(np.int64)
        assert int(nat_ts[0]) == np.iinfo(np.int64).min
        sc_nat = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        )
        sc_nat.fit(
            x,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=nat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=nat_ts,
            train_cutoff_ts_ns=train_cutoff_ts,
        )
        assert sc_nat.eligible_for_v15_cert is False
        assert sc_nat.cert_receipt_ is not None
        assert sc_nat.cert_receipt_.maturity_clock_verified is False
        assert sc_nat.cert_receipt_.publication_clock_verified is False
        assert "INVALID_OR_SENTINEL_MATURITY_TIMESTAMP" in sc_nat.cert_receipt_.ineligible_reasons
        assert (
            "INVALID_OR_SENTINEL_PUBLICATION_TIMESTAMP" in sc_nat.cert_receipt_.ineligible_reasons
        )

        # With require_cert_clocks=True, NaT / INT64_MIN MUST raise ValueError!
        with pytest.raises(ValueError, match="INVALID_OR_SENTINEL_MATURITY_TIMESTAMP"):
            PurgedScalerV15(
                market_id=1,
                max_horizon_sessions=5,
                purge_gap_sessions=5,
                embargo_sessions=5,
                require_cert_clocks=True,
            ).fit(
                x,
                sessions,
                val_start_session=val_start,
                matured_at_ts_ns=nat_ts,
                val_start_ts_ns=val_start_ts,
                public_available_ts_ns=nat_ts,
                train_cutoff_ts_ns=train_cutoff_ts,
            )

        # 2) Maturity preceding publication (mat < pub) MUST fail certification!
        pub_ts = epoch_base + (sessions + 10) * day_ns
        mat_ts = epoch_base + (sessions + 5) * day_ns  # mat < pub!
        sc_inv = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        ).fit(
            x,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_start_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=epoch_base + (val_start - 1) * day_ns,
        )
        assert sc_inv.eligible_for_v15_cert is False
        assert sc_inv.cert_receipt_ is not None
        assert "MATURITY_PRECEDES_PUBLICATION_TIMESTAMP" in sc_inv.cert_receipt_.ineligible_reasons

    def test_pass2b_p1_10_strict_lt_0_5pct_mandatory_eras_and_per_era_channel_saturation(
        self,
    ) -> None:
        """Astra Pass 2B P1-10: exact 0.5% saturation FAILS sealed <0.5% Gate_QM_3, missing
        era_ids FAILS Gate_QM_3, and 1 failing channel inside an era is never hidden by era mean!
        """
        rng = np.random.default_rng(9102)
        n_sess = 100
        n_assets = 20
        sessions = np.repeat(np.arange(n_sess, dtype=np.int64), n_assets)
        x_clean = rng.normal(0.0, 1.0, size=(sessions.size, 24))
        sc = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        ).fit(x_clean, sessions, val_start_session=60)

        eval_base = x_clean[sessions >= 60].copy()  # 800 rows (400 in era 1, 400 in era 2)
        assert eval_base.shape[0] == 800
        eras = np.where(np.arange(800) < 400, 1, 2)

        # Clean eval WITH era_ids passes Gate_QM_3!
        audit_clean = sc.audit_transform_health(eval_base, era_ids=eras)
        assert audit_clean.gate_qm3_passed is True and audit_clean.gate_qm3_failures == ()

        # 1) Omitting era_ids MUST fail Gate_QM_3!
        audit_no_era = sc.audit_transform_health(eval_base)
        assert audit_no_era.gate_qm3_passed is False
        assert "MISSING_ERA_IDS_FOR_PER_ERA_AUDIT" in audit_no_era.gate_qm3_failures

        # 2) Exact 0.5% saturation (4 / 800 == 0.005 on every channel) MUST FAIL strict < 0.5%!
        eval_exact_half_pct = eval_base.copy()
        eval_exact_half_pct[[0, 1, 400, 401], :] = 1e6  # Exactly 2/400 = 0.005 per era & overall!
        audit_exact = sc.audit_transform_health(eval_exact_half_pct, era_ids=eras)
        assert audit_exact.saturation_rate_ge_8 == pytest.approx(0.005, abs=1e-12)
        assert audit_exact.gate_qm3_passed is False
        assert any("OVERALL_SATURATION_GE" in f for f in audit_exact.gate_qm3_failures)

        # 3) Single failing channel inside Era 2 (4 / 400 = 1.0% on ch 0 in Era 2, 0% elsewhere):
        #    - Overall saturation = 4 / (800 * 24) = 0.0208% < 0.5%
        #    - Per-channel overall ch 0 saturation = 4 / 800 = 0.5% (even if 3/400 = 0.75% in
        #      era 2 -> overall ch 0 = 3/800 = 0.375% < 0.5% AND aggregate era 2 = 3/9600 = 0.031%!)
        eval_one_era_ch = eval_base.copy()
        eval_one_era_ch[400:403, 0] = 1e6  # 3/400 = 0.75% in Era 2 ch 0; 3/800 = 0.375% overall!
        audit_one_ch = sc.audit_transform_health(eval_one_era_ch, era_ids=eras)
        assert audit_one_ch.saturation_rate_ge_8 < GATE_QM3_MAX_SATURATION_RATE
        assert float(audit_one_ch.per_channel_saturation_ge_8[0]) == pytest.approx(3.0 / 800.0)
        assert audit_one_ch.per_era_saturation_ge_8[2] < GATE_QM3_MAX_SATURATION_RATE
        assert audit_one_ch.per_era_max_channel_saturation_ge_8[2] == pytest.approx(3.0 / 400.0)
        assert audit_one_ch.gate_qm3_passed is False
        assert any(
            "ERA_2_CHANNEL_SATURATION_GE_0.0050(channels=[0])" in f
            for f in audit_one_ch.gate_qm3_failures
        )

    def test_pass3b_p1_1_pre1970_1926_to_1969_timestamps_certified_and_sentinels_rejected(
        self,
    ) -> None:
        """Astra Pass 3B 3B-P1-1: valid 1926-1969 negative UTC ns timestamps (e.g., 1960-01-01
        and 1926-01-01) certify cleanly under require_cert_clocks=True, while 0, INT64_MIN/NaT,
        and pre-1926 timestamps still fail closed!
        """
        rng = np.random.default_rng(311)
        day_ns = 86_400_000_000_000
        n_sess = 100
        sessions = np.arange(n_sess, dtype=np.int64)
        x = rng.normal(0.0, 1.0, size=(n_sess, 4))
        val_start = 60

        for base_ts in (-315_619_200_000_000_000, MIN_VALID_TS_NS):  # 1960-01-01 & 1926-01-01
            pub_ts = base_ts + sessions * day_ns
            mat_ts = base_ts + (sessions + 5) * day_ns
            val_start_ts = base_ts + val_start * day_ns
            train_cut_ts = base_ts + (val_start - 1) * day_ns
            sc = PurgedScalerV15(
                market_id=1,
                max_horizon_sessions=5,
                purge_gap_sessions=5,
                embargo_sessions=5,
                require_cert_clocks=True,
            ).fit(
                x,
                sessions,
                val_start_session=val_start,
                matured_at_ts_ns=mat_ts,
                val_start_ts_ns=val_start_ts,
                public_available_ts_ns=pub_ts,
                train_cutoff_ts_ns=train_cut_ts,
            )
            assert sc.eligible_for_v15_cert is True
            assert sc.cert_receipt_ is not None and sc.cert_receipt_.ineligible_reasons == ()

        # Sentinels (INT64_MIN/NaT, PADDING_TS_NS, pre-1926 1920-01-01) MUST fail closed!
        # Note: 0 ns (1970-01-01T00:00:00Z) is a valid UTC timestamp per P0-XSEAM-B1-SCALER.
        pub_ok = -315_619_200_000_000_000 + sessions * day_ns
        mat_ok = -315_619_200_000_000_000 + (sessions + 5) * day_ns
        val_ok = -315_619_200_000_000_000 + val_start * day_ns
        cut_ok = -315_619_200_000_000_000 + (val_start - 1) * day_ns
        for bad_ts in (
            -(1 << 63) + 1,
            -(1 << 63),
            -1_577_923_200_000_000_000,
        ):  # PADDING_TS_NS, NaT, 1920-01-01
            mat_bad = mat_ok.copy()
            mat_bad[0] = bad_ts
            with pytest.raises(ValueError, match="Scaler failed V15 certification boundary checks"):
                PurgedScalerV15(
                    market_id=1,
                    max_horizon_sessions=5,
                    purge_gap_sessions=5,
                    embargo_sessions=5,
                    require_cert_clocks=True,
                ).fit(
                    x,
                    sessions,
                    val_start_session=val_start,
                    matured_at_ts_ns=mat_bad,
                    val_start_ts_ns=val_ok,
                    public_available_ts_ns=pub_ok,
                    train_cutoff_ts_ns=cut_ok,
                )

    def test_pass3b_p1_10_audit_transform_health_rejects_relaxed_thresholds(self) -> None:
        """Astra Pass 3B P1-10: audit_transform_health MUST reject any caller threshold looser
        than sealed Gate_QM_3 constants while still accepting stricter thresholds!
        """
        rng = np.random.default_rng(3110)
        sessions = np.repeat(np.arange(100, dtype=np.int64), 10)
        x = rng.normal(0.0, 1.0, size=(sessions.size, 4))
        sc = PurgedScalerV15(
            market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
        ).fit(x, sessions, val_start_session=60)
        eval_x = x[sessions >= 60]
        eras = np.ones(eval_x.shape[0], dtype=np.int64)

        with pytest.raises(ValueError, match="Cannot relax sealed Gate_QM_3"):
            sc.audit_transform_health(eval_x, era_ids=eras, max_saturation_rate=0.05)
        with pytest.raises(ValueError, match="Cannot relax sealed Gate_QM_3"):
            sc.audit_transform_health(eval_x, era_ids=eras, max_fallback_rate=0.20)
        with pytest.raises(ValueError, match="Cannot relax sealed Gate_QM_3"):
            sc.audit_transform_health(eval_x, era_ids=eras, min_iqr_z=0.10)
        with pytest.raises(ValueError, match="Cannot relax sealed Gate_QM_3"):
            sc.audit_transform_health(eval_x, era_ids=eras, min_spearman=0.90)

        # Stricter thresholds remain accepted!
        strict = sc.audit_transform_health(
            eval_x,
            era_ids=eras,
            max_saturation_rate=0.002,
            max_fallback_rate=0.01,
            min_iqr_z=0.30,
            min_spearman=0.995,
        )
        assert strict.gate_qm3_passed is True


# ===========================================================================
# 7. Universal Bug-to-Property & Implicit-Invariant Suites (#1694 + #1708)
# ===========================================================================


class TestBugToPropertyAndImplicitInvariants:
    """Deterministic ``hypothesis`` (``derandomize=True``) Bug-to-Property & Implicit-Invariant
    suites generalizing EVERY fixed P0/P1/P2/formal-prover bug class across all 6 owned modules.
    """

    @settings(derandomize=True, max_examples=60, deadline=None, database=None)
    @given(
        v_base=st.floats(-10.0, 10.0, allow_nan=False, allow_infinity=False),
        spread_base=st.floats(1e-4, 10.0, allow_nan=False, allow_infinity=False),
        exc_ratio=st.floats(-2.0, 10.0, allow_nan=False, allow_infinity=False),
        p_tail=st.floats(1e-4, 0.99, allow_nan=False, allow_infinity=False),
        gamma=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False),
        scale_exp=st.integers(-1020, 980),
    )
    def test_prop_ce_ta_1_wwz26_exact_scale_invariance_and_bounds(
        self,
        v_base: float,
        spread_base: float,
        exc_ratio: float,
        p_tail: float,
        gamma: float,
        scale_exp: int,
    ) -> None:
        """CE-TA-1: Exact power-of-2 scale invariance across 2^-1074..DBL_MAX (zero ZeroDiv/NaN)."""
        e_base = v_base + spread_base
        l_base = v_base + exc_ratio * spread_base
        val_base = wwz26_e_value(l_base, v_base, e_base, p_tail, gamma)
        assert not math.isnan(val_base) and val_base >= (1.0 - gamma) - 1e-15

        l_s = math.ldexp(l_base, scale_exp)
        v_s = math.ldexp(v_base, scale_exp)
        e_s = math.ldexp(e_base, scale_exp)
        if not (math.isfinite(l_s) and math.isfinite(v_s) and math.isfinite(e_s)):
            return
        if e_s <= v_s:
            return
        val_scaled = wwz26_e_value(l_s, v_s, e_s, p_tail, gamma)
        assert not math.isnan(val_scaled) and val_scaled >= (1.0 - gamma) - 1e-15
        if gamma == 0.0:
            assert val_scaled == 1.0
        elif l_s <= v_s:
            assert val_scaled == pytest.approx(1.0 - gamma, abs=1e-15)
        elif abs(scale_exp) <= 950:
            # Away from subnormal quantization of (l_s, v_s, e_s), scale invariance holds tightly!
            assert val_scaled == pytest.approx(val_base, rel=1e-11, abs=1e-12)

    def test_ce_ta_1_exact_shrunk_subnormal_and_huge_witnesses(self) -> None:
        """Exact shrunk CE-TA-1 witnesses from v15-formal-prover (#1708)."""
        assert wwz26_e_value(2.0**-1074, 0.0, 2.0**-1074, 0.05, 1.0) == 20.0
        assert wwz26_e_value(1e308, -1e308, 1e308, 0.05, 1.0) == 20.0
        inf_val = wwz26_e_value(1e308, 0.0, 2.0**-1074, 0.05, 1.0)
        assert math.isinf(inf_val) and inf_val > 0.0

    @settings(derandomize=True, max_examples=50, deadline=None, database=None)
    @given(
        seq=st.lists(
            st.sampled_from([0.0, 2.0**-1000, 1e-300, 1e-195, 0.5, 1.0, 5.0, 1e250, float("inf")]),
            min_size=1,
            max_size=8,
        ),
        a_min=st.floats(1.0, 1e4, allow_nan=False, allow_infinity=False),
    )
    def test_prop_ce_ta_2_shiryaev_roberts_nonnegative_logspace_recurrence(
        self, seq: list[float], a_min: float
    ) -> None:
        """CE-TA-2: Uncapped log-space SR recurrence is always >= 0, never NaN on +inf * 0.0!"""
        mat = np.array(seq, dtype=np.float64)[:, None]
        res = shiryaev_roberts_e_detector(mat, a_min=a_min)
        r_traj = np.asarray(res["r_trajectories"], dtype=np.float64)[:, 0]
        log_r = np.asarray(res["log_r_trajectories"], dtype=np.float64)[:, 0]
        joint = np.asarray(res["joint_statistic"], dtype=np.float64)

        assert not np.isnan(r_traj).any()
        assert not np.isnan(log_r).any()
        assert not np.isnan(joint).any()
        assert bool(np.all(r_traj >= 0.0)) and bool(np.all(joint >= 0.0))

        # Verify exact step-by-step log-space recurrence & zero reset.
        prev_lr = float("-inf")
        first_alarm: int | None = None
        log_a = math.log(a_min)
        for t, ev in enumerate(seq):
            if ev == 0.0:
                exp_lr = float("-inf")
                assert r_traj[t] == 0.0
            elif math.isinf(ev):
                exp_lr = float("inf")
                assert math.isinf(r_traj[t]) and r_traj[t] > 0.0
            else:
                exp_lr = float(np.logaddexp(0.0, prev_lr)) + math.log(ev)
            assert log_r[t] == pytest.approx(exp_lr, rel=1e-12, abs=1e-12) or (
                math.isinf(log_r[t]) and log_r[t] == exp_lr
            )
            if first_alarm is None and exp_lr >= log_a:
                first_alarm = t
            prev_lr = exp_lr
        assert res["alarm_triggered"] is (first_alarm is not None)
        assert res["alarm_step"] == first_alarm

    def test_ce_ta_2_exact_shrunk_overflow_recovery_witnesses(self) -> None:
        """Exact shrunk CE-TA-2 witnesses from v15-formal-prover (#1708)."""
        res_zero = shiryaev_roberts_e_detector(np.array([[1e250], [1e250], [0.0]]), a_min=200.0)
        r_z = np.asarray(res_zero["r_trajectories"], dtype=np.float64)[:, 0]
        assert not np.isnan(r_z).any() and r_z[2] == 0.0

        res_rec = shiryaev_roberts_e_detector(
            np.array([[1e250], [1e250], [1e-300], [1e-195]]), a_min=200.0
        )
        r_r = np.asarray(res_rec["r_trajectories"], dtype=np.float64)[:, 0]
        assert r_r[2] == pytest.approx(1e200, rel=1e-12)
        assert r_r[3] == pytest.approx(1e5, rel=1e-12)

    @settings(derandomize=True, max_examples=50, deadline=None, database=None)
    @given(
        z1=st.floats(-3.0, 38.48, allow_nan=False, allow_infinity=False),
        dz=st.floats(1e-4, 5.0, allow_nan=False, allow_infinity=False),
        m1=st.integers(1, 200),
        dm=st.integers(1, 200),
        p_zero=st.floats(0.0, 0.85, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p1_11_dsr_eo_monotone_subnormal_and_atom_exactness(
        self, z1: float, dz: float, m1: int, dm: int, p_zero: float
    ) -> None:
        """P1-11: DSR-EO is monotone in (z, M), exact in log-tail, and preserves subnormals."""
        atoms = [(0.0, p_zero)] if p_zero > 0.0 else None
        r1 = dsr_eo(observed_sr=z1, n_trials=m1, sr_se=1.0, discrete_atoms=atoms)
        r2 = dsr_eo(observed_sr=z1 + dz, n_trials=m1, sr_se=1.0, discrete_atoms=atoms)
        r3 = dsr_eo(observed_sr=z1, n_trials=m1 + dm, sr_se=1.0, discrete_atoms=atoms)

        assert 0.0 <= r1.p_value <= 1.0 and 0.0 <= r1.dsr_eo <= 1.0
        assert r2.p_value <= r1.p_value + 1e-15
        assert r2.dsr_eo >= r1.dsr_eo - 1e-15
        assert r3.p_value >= r1.p_value - 1e-15
        assert r3.dsr_eo <= r1.dsr_eo + 1e-15
        if m1 == 1 and p_zero == 0.0:
            exact_p = math.exp(float(stats.norm.logsf(z1)))
            assert r1.p_value == pytest.approx(exact_p, rel=1e-12, abs=0.0)

    @settings(derandomize=True, max_examples=30, deadline=None, database=None)
    @given(
        t1=st.integers(2, 10),
        t2=st.integers(1, 6),
        blk=st.sampled_from([2, 4]),
        dense_th=st.sampled_from([2, 4, 8]),
        shock=st.floats(-500.0, 500.0, allow_nan=False, allow_infinity=False),
        use_sessions=st.booleans(),
    )
    def test_prop_p0_9_p1_6_p2_6_3b_p1_3_tssa_prefix_invariance_and_budget(
        self,
        t1: int,
        t2: int,
        blk: int,
        dense_th: int,
        shock: float,
        use_sessions: bool,
    ) -> None:
        """P0-9/P1-6/P2-6/3B-P1-3: Prefix invariance across open sessions and dense/sparse."""
        torch.manual_seed(7001)
        d_model = 8
        mod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=blk,
            top_k_blocks=2,
            window_size=4,
            beam_width=4,
            dense_threshold=dense_th,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        x1 = torch.randn(1, t1, d_model, dtype=torch.float32)
        ts1 = torch.arange(t1, dtype=torch.int64).unsqueeze(0) * 10
        x2 = torch.cat([x1, torch.full((1, t2, d_model), shock, dtype=torch.float32)], dim=1)
        ts2 = torch.cat(
            [ts1, (t1 * 10 + 100) + torch.arange(t2, dtype=torch.int64).unsqueeze(0) * 10], dim=1
        )
        sess1 = torch.zeros(1, t1, dtype=torch.int64) if use_sessions else None
        sess2 = (
            torch.cat([sess1, torch.ones(1, t2, dtype=torch.int64)], dim=1)
            if sess1 is not None
            else None
        )

        with torch.no_grad():
            out1 = mod(x1, ts_avail_ns=ts1, session_ids=sess1, final_block_complete=False)
            out2, tr2 = mod(
                x2,
                ts_avail_ns=ts2,
                session_ids=sess2,
                final_block_complete=False,
                return_trace=True,
            )
            out_dis = mod(x2, ts_avail_ns=ts2, session_ids=sess2, enabled=False)

        assert_zero_drift_disabled(out2[:, :t1, :], out1, label="prop_tssa_prefix")
        assert_zero_drift_disabled(out_dis, x2, label="prop_tssa_disabled")
        assert tr2.branch_a_max_nodes_per_query <= sealed_branch_a_node_budget(t1 + t2)

    @settings(derandomize=True, max_examples=25, deadline=None, database=None)
    @given(
        n_valid=st.integers(2, 5),
        perm_seed=st.integers(0, 10_000),
        force_sparse=st.booleans(),
        shock=st.floats(-1e4, 1e4, allow_nan=False, allow_infinity=False),
    )
    def test_prop_p0_10_csssa_perm_equivariance_fm8_fwd_bwd_and_nat_exclusion(
        self, n_valid: int, perm_seed: int, force_sparse: bool, shock: float
    ) -> None:
        """P0-10 + FM-8: Permutation equivariance (ties), fwd+bwd FM-8 isolation, NaT guard."""
        torch.manual_seed(7002)
        d_model = 8
        mod = CrossSectionalSSA(
            d_model=d_model,
            n_heads=2,
            n_landmarks=4,
            n_struct_landmarks=2,
            k_peer=2,
            k_lead=2,
            block_size=2,
            n_select_blocks=2,
            dense_threshold=16,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(mod.w_out.weight, mean=0.0, std=0.2)

        # Build panel: n_valid partition-(1,1) rows (with tied rows 0==1) + 1 foreign-(2,1) + 1 NaT!
        n_tot = n_valid + 2
        x_base = torch.randn(n_tot, d_model, dtype=torch.float32)
        x_base[1] = x_base[0].clone()  # Exact tied score row!
        uids = torch.arange(10, 10 + n_tot, dtype=torch.int64)
        mkts = torch.tensor([1] * n_valid + [2, 1], dtype=torch.int64)
        insts = torch.ones(n_tot, dtype=torch.int64)
        int64_min = -(1 << 63)
        ts_a = torch.tensor([100] * (n_valid + 1) + [int64_min], dtype=torch.int64)
        dec_t = torch.full((n_tot,), 100, dtype=torch.int64)

        # 1) Forward + Backward FM-8 & NaT zero-bleed!
        xa = x_base.clone().requires_grad_(True)
        xb = x_base.clone()
        xb[n_valid] += shock  # Foreign market shock
        xb[n_valid + 1] += shock  # INT64_MIN/NaT peer shock
        xb = xb.detach().requires_grad_(True)

        oa = mod(
            xa,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_a,
            decision_ts_ns=dec_t,
            force_sparse=force_sparse,
        )
        ob = mod(
            xb,
            asset_uid=uids,
            market_id=mkts,
            instrument_type=insts,
            ts_avail_ns=ts_a,
            decision_ts_ns=dec_t,
            force_sparse=force_sparse,
        )
        assert_zero_drift_disabled(
            ob[:n_valid].detach(), oa[:n_valid].detach(), label="prop_cs_fwd"
        )
        assert float(oa[n_valid + 1].detach().abs().max()) == 0.0

        oa[:n_valid].sum().backward()
        ob[:n_valid].sum().backward()
        assert xa.grad is not None and xb.grad is not None
        assert_zero_drift_disabled(xb.grad[:n_valid], xa.grad[:n_valid], label="prop_cs_bwd")
        assert float(xa.grad[n_valid:].abs().max()) == 0.0

        # 2) Exact 0.000e+00 permutation equivariance under arbitrary permutation!
        rng = np.random.default_rng(perm_seed)
        perm = torch.tensor(rng.permutation(n_tot), dtype=torch.int64)
        inv_perm = torch.argsort(perm)
        with torch.no_grad():
            op = mod(
                x_base[perm],
                asset_uid=uids[perm],
                market_id=mkts[perm],
                instrument_type=insts[perm],
                ts_avail_ns=ts_a[perm],
                decision_ts_ns=dec_t[perm],
                force_sparse=force_sparse,
            )
        assert_zero_drift_disabled(op[inv_perm], oa.detach(), label="prop_cs_perm")

    @settings(derandomize=True, max_examples=25, deadline=None, database=None)
    @given(
        n_small=st.integers(1, 2),
        n_large=st.integers(4, 7),
        allow_zv=st.booleans(),
    )
    def test_prop_3b_p0_1_and_p1_8_ltt_row_weighted_coverage_and_attestation(
        self, n_small: int, n_large: int, allow_zv: bool
    ) -> None:
        """3B-P0-1 & P1-8: Row-weighted coverage never inflated; zv/no-attest uncertified."""
        n_blocks = 200
        # 1 selected per block -> true row coverage = 2 / (n_small + n_large),
        # strictly below unweighted block mean = 0.5 * (1/n_small + 1/n_large)!
        true_cov = 2.0 / float(n_small + n_large)
        unweighted_mean = 0.5 * (1.0 / float(n_small) + 1.0 / float(n_large))
        mid_target = 0.5 * (true_cov + unweighted_mean)

        sc_parts: list[np.ndarray] = []
        er_parts: list[np.ndarray] = []
        se_parts: list[np.ndarray] = []
        s_cur = 0
        for b in range(n_blocks):
            nr = n_small if (b % 2 == 0) else n_large
            sc_b = np.zeros(nr, dtype=np.float64)
            sc_b[0] = 1.0
            er_b = np.zeros(nr, dtype=np.float64)
            if b % 25 == 0:
                er_b[0] = 1.0
            sc_parts.extend([sc_b, sc_b.copy()])
            er_parts.extend([er_b, np.zeros(nr, dtype=np.float64)])
            se_parts.extend(
                [np.full(nr, s_cur, dtype=np.int64), np.full(nr, s_cur + 1, dtype=np.int64)]
            )
            s_cur += 2

        scores = np.concatenate(sc_parts)
        errors = np.concatenate(er_parts)
        sessions = np.concatenate(se_parts)

        res = LTTCalibrator(
            alpha=0.25,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=mid_target,
            max_block_rows=n_large,
            allow_zero_variance_errors=allow_zv,
            independence_assumption_attestation="attested" if not allow_zv else None,
        ).calibrate(scores, errors, [0.5], session_ids=sessions, effective_horizon_sessions=1)
        assert res.empirical_coverages[0] == pytest.approx(true_cov, abs=1e-12)
        assert res.feasible is False and res.raw_p_values[0] == 1.0
        if allow_zv:
            assert res.certification_valid is False

    @settings(derandomize=True, max_examples=30, deadline=None, database=None)
    @given(
        pi_exp=st.floats(0.01, 0.5, allow_nan=False, allow_infinity=False),
        alpha=st.floats(0.02, 0.4, allow_nan=False, allow_infinity=False),
        bad_kind=st.sampled_from(["bad_pi", "nan_loss", "neg_loss", "bad_mat"]),
    )
    def test_prop_p1_9_ca_ocrc_transactional_decision_id_atomicity(
        self, pi_exp: float, alpha: float, bad_kind: str
    ) -> None:
        """P1-9: Rejected record_outcome preserves decision_id & state for valid retry."""
        ctrl = CAOCRCController(
            alpha=alpha,
            init_threshold=0.95,
            step_size=1e-3,
            exploration_prob=pi_exp,
            seed=7009,
        )
        dec_id, sel, pi_t, thr0 = ctrl.decide_with_id(0.10, current_ts_ns=10)
        assert pi_t == pytest.approx(pi_exp)

        with pytest.raises(ValueError):
            if bad_kind == "bad_pi":
                ctrl.record_outcome(
                    emit_ts_ns=10,
                    matured_ts_ns=11,
                    selected=sel,
                    loss=0.0,
                    include_prob=min(1.0, pi_exp + 0.25) if pi_exp < 0.7 else 0.05,
                    decision_id=dec_id,
                )
            elif bad_kind == "nan_loss":
                ctrl.record_outcome(
                    emit_ts_ns=10,
                    matured_ts_ns=11,
                    selected=sel,
                    loss=float("nan"),
                    decision_id=dec_id,
                )
            elif bad_kind == "neg_loss":
                ctrl.record_outcome(
                    emit_ts_ns=10, matured_ts_ns=11, selected=sel, loss=-0.1, decision_id=dec_id
                )
            else:
                ctrl.record_outcome(
                    emit_ts_ns=10, matured_ts_ns=9, selected=sel, loss=0.0, decision_id=dec_id
                )

        # State unchanged & decision_id still valid for corrected retry!
        assert ctrl.threshold == thr0
        ctrl.record_outcome(
            emit_ts_ns=10, matured_ts_ns=11, selected=sel, loss=0.0, decision_id=dec_id
        )
        # Duplicate reuse AFTER acceptance MUST fail!
        with pytest.raises(ValueError, match="Unknown or already-recorded decision_id"):
            ctrl.record_outcome(
                emit_ts_ns=10, matured_ts_ns=11, selected=sel, loss=0.0, decision_id=dec_id
            )

    @settings(derandomize=True, max_examples=30, deadline=None, database=None)
    @given(
        base_days_from_1926=st.integers(0, 35_000),
        shock=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        bad_sentinel=st.sampled_from([-(1 << 63) + 1, -(1 << 63), MIN_VALID_TS_NS - 1, 1 << 62]),
    )
    def test_prop_3b_p1_1_and_p1_10_purged_scaler_century_clocks_uint64_and_purge_iso(
        self, base_days_from_1926: int, shock: float, bad_sentinel: int
    ) -> None:
        """3B-P1-1 / P1-10: Century [1926..2023] clocks certify, sentinels/uint64 fail, 0 leak."""
        day_ns = 86_400_000_000_000
        n_sess = 40
        val_start = 25
        sessions = np.arange(n_sess, dtype=np.int64)
        base_ts = MIN_VALID_TS_NS + base_days_from_1926 * day_ns
        pub_ts = base_ts + sessions * day_ns
        mat_ts = base_ts + (sessions + 5) * day_ns
        val_ts = base_ts + val_start * day_ns
        cut_ts = base_ts + (val_start - 1) * day_ns
        # Skip the single exact 1970-01-01T00:00:00Z timestamp if hit on a candidate row.
        if (
            val_ts == 0
            or cut_ts == 0
            or bool(np.any(pub_ts[:15] == 0))
            or bool(np.any(mat_ts[:15] == 0))
        ):
            return

        rng = np.random.default_rng(7011)
        x_a = rng.normal(0.0, 1.0, size=(n_sess, 3))
        x_b = x_a.copy()
        x_b[15:] += shock  # Mutate purged + embargoed + val rows!

        sc_a = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
        ).fit(
            x_a,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=cut_ts,
        )
        sc_b = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            require_cert_clocks=True,
        ).fit(
            x_b,
            sessions,
            val_start_session=val_start,
            matured_at_ts_ns=mat_ts,
            val_start_ts_ns=val_ts,
            public_available_ts_ns=pub_ts,
            train_cutoff_ts_ns=cut_ts,
        )
        assert sc_a.eligible_for_v15_cert is True
        assert sc_a.center_ is not None and sc_b.center_ is not None
        assert sc_a.scale_ is not None and sc_b.scale_ is not None
        assert_zero_drift_disabled(sc_b.center_, sc_a.center_, label="prop_scaler_center")
        assert_zero_drift_disabled(sc_b.scale_, sc_a.scale_, label="prop_scaler_scale")

        # Sentinel on candidate row fails closed!
        mat_bad = mat_ts.copy()
        mat_bad[0] = bad_sentinel
        with pytest.raises(ValueError, match="Scaler failed V15 certification boundary checks"):
            PurgedScalerV15(
                market_id=1,
                max_horizon_sessions=5,
                purge_gap_sessions=5,
                embargo_sessions=5,
                require_cert_clocks=True,
            ).fit(
                x_a,
                sessions,
                val_start_session=val_start,
                matured_at_ts_ns=mat_bad,
                val_start_ts_ns=val_ts,
                public_available_ts_ns=pub_ts,
                train_cutoff_ts_ns=cut_ts,
            )

        # uint64 > INT64_MAX rejected pre-cast (never wraps to -1)!
        u64_bad = np.full(n_sess, np.uint64((1 << 64) - 1), dtype=np.uint64)
        with pytest.raises(OverflowError, match="INT64_MAX"):
            PurgedScalerV15(
                market_id=1, max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=5
            ).fit(
                x_a,
                sessions,
                val_start_session=val_start,
                matured_at_ts_ns=u64_bad,
                val_start_ts_ns=val_ts,
            )

    @settings(derandomize=True, max_examples=50, deadline=None, database=None)
    @given(
        x_val=st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        shift=st.floats(-1e3, 1e3, allow_nan=False, allow_infinity=False),
        vec=st.lists(
            st.floats(-50.0, 50.0, allow_nan=False, allow_infinity=False), min_size=4, max_size=12
        ),
        split_k=st.integers(1, 3),
    )
    def test_prop_exact_numerics_twosum_neumaier_welford_lse_invariants(
        self, x_val: float, shift: float, vec: list[float], split_k: int
    ) -> None:
        """Implicit algebraic invariants in exact_numerics: TwoSum, Neumaier, Welford merge, LSE."""
        # 1) Exact Neumaier cancellation immunity for [1e15, x_val, -1e15]!
        assert neumaier_sum_fp64([1e15, x_val, -1e15]) == pytest.approx(x_val, rel=1e-12, abs=1e-12)
        # 2) Stable LSE shift invariance & softmax simplex conservation!
        arr = np.array(vec, dtype=np.float64)
        lse0 = float(stable_logsumexp_fp64(arr))
        lse1 = float(stable_logsumexp_fp64(arr + shift))
        assert lse1 == pytest.approx(lse0 + shift, rel=1e-11, abs=1e-11)
        sm0 = stable_softmax_fp64(arr)
        sm1 = stable_softmax_fp64(arr + shift)
        assert float(np.sum(sm0)) == pytest.approx(1.0, abs=1e-13)
        np.testing.assert_allclose(sm1, sm0, rtol=1e-10, atol=1e-10)
        # 3) Welford split-merge associativity!
        w_all = WelfordOnlineStats()
        w_all.update_batch(arr)
        w_a = WelfordOnlineStats()
        w_b = WelfordOnlineStats()
        w_a.update_batch(arr[:split_k])
        w_b.update_batch(arr[split_k:])
        w_a.merge(w_b)
        assert w_a.count == w_all.count
        assert float(w_a.mean) == pytest.approx(float(w_all.mean), rel=1e-12, abs=1e-12)
        assert float(w_a.variance(ddof=1)) == pytest.approx(
            float(w_all.variance(ddof=1)), rel=1e-11, abs=1e-11
        )

    def test_prop_wwz26_backtest_wide_signed_clocks_uint64_and_absorbing_wealth(self) -> None:
        """Proactive hardening: wide int64 clock spans (no np.diff overflow), uint64 reject,
        and absorbing bankruptcy (0.0 stays 0.0 even if a later e_t == +inf!).
        """
        # 1) Span > 2^63 - 1 between s_ts[0] and s_ts[1] (np.diff would overflow to negative!).
        s_wide = np.array([-(1 << 62) + 100, (1 << 62) - 100], dtype=np.int64)
        m_wide = np.array([-(1 << 62) + 200, (1 << 62) - 50], dtype=np.int64)
        res = wwz26_e_backtest(
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
            np.array([2.0, 2.0]),
            start_ts_ns=s_wide,
            matured_ts_ns=m_wide,
            p_tail=0.05,
            gammas=0.5,
        )
        assert res.certification_valid is True and res.n_active_bets == 2

        # 2) uint64 > INT64_MAX rejected pre-cast!
        with pytest.raises(OverflowError, match="INT64_MAX"):
            wwz26_e_backtest(
                np.array([0.0]),
                np.array([1.0]),
                np.array([2.0]),
                start_ts_ns=np.array([np.uint64((1 << 64) - 1)], dtype=np.uint64),
                matured_ts_ns=np.array([10], dtype=np.int64),
                p_tail=0.05,
                gammas=0.5,
            )

        # 3) Absorbing bankruptcy: step 0 gives e=0.0 (gamma=1, loss <= var); step 1 gives e=+inf
        #    (e == v, loss > v) -> wealth MUST remain absorbed at 0.0 (NEVER flip to +inf)!
        res_abs = wwz26_e_backtest(
            np.array([0.0, 5.0]),
            np.array([1.0, 1.0]),
            np.array([2.0, 1.0]),
            start_ts_ns=np.array([10, 30], dtype=np.int64),
            matured_ts_ns=np.array([20, 40], dtype=np.int64),
            p_tail=0.05,
            gammas=1.0,
        )
        assert res_abs.e_values[0] == 0.0 and math.isinf(res_abs.e_values[1])
        assert res_abs.wealth[0] == 0.0 and res_abs.wealth[1] == 0.0
        assert res_abs.rejected is False

    def test_pass4b_all_7_astra_counterexamples(self) -> None:
        """Exact Codex Astra Max Pass 4B (#1713) regressions covering ALL 7 closures:
        4B-P0-1, 3B-P0-1 (embargoed cov), P0-9 (explicit close clock), P0-10 (NaT epoch guard),
        P1-8 (bool attestation & unscreened empty FWER), P1-9 (NaN matured_ts), 4B-P1-3 (usage).
        """
        # 1) 4B-P0-1: A-priori max_block_rows=10001 prevents 2000 1-row blocks from certifying 0.50!
        n_blk = 2_000
        sc_1 = np.ones(n_blk * 2, dtype=np.float64)
        rng = np.random.default_rng(4001)
        err_1 = (rng.random(n_blk * 2) < 0.02).astype(np.float64)
        sess_1 = np.arange(n_blk * 2, dtype=np.int64)
        res_m = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.50,
            max_block_rows=10_001,
            independence_assumption_attestation="verified population row bound",
        ).calibrate(sc_1, err_1, [0.5], session_ids=sess_1, effective_horizon_sessions=1)
        assert res_m.feasible is False and res_m.raw_p_values[0] > 0.999

        # Missing a-priori max_block_rows with min_coverage_lcb > 0 fails closed!
        res_no_m = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.50,
            independence_assumption_attestation="attested",
        ).calibrate(sc_1, err_1, [0.5], session_ids=sess_1, effective_horizon_sessions=1)
        assert res_no_m.feasible is False and res_no_m.certification_valid is False
        assert "MISSING_A_PRIORI_MAX_BLOCK_ROWS" in res_no_m.dependence_check_failures

        # Exceeding declared max_block_rows raises ValueError!
        with pytest.raises(ValueError, match="exceeding a-priori max_block_rows"):
            LTTCalibrator(
                alpha=0.20,
                delta=0.05,
                block_size=2,
                embargo_gap=1,
                max_horizon_sessions=1,
                min_coverage_lcb=0.10,
                max_block_rows=1,
                independence_assumption_attestation="attested",
            ).calibrate(sc_1, err_1, [0.5], session_ids=sess_1, effective_horizon_sessions=1)

        # 2) 3B-P0-1: Mutating embargoed-session scores causes 0.000e+00 drift on reported coverage!
        sc_emb_zero = sc_1.copy()
        sc_emb_zero[1::2] = 0.0  # Zero ALL embargoed session scores!
        ltt_cov = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.50,
            max_block_rows=1,
            independence_assumption_attestation="attested",
        )
        r_orig = ltt_cov.calibrate(
            sc_1, err_1, [0.5], session_ids=sess_1, effective_horizon_sessions=1
        )
        r_mut = ltt_cov.calibrate(
            sc_emb_zero, err_1, [0.5], session_ids=sess_1, effective_horizon_sessions=1
        )
        assert r_orig.feasible is True and r_mut.feasible is True
        assert r_orig.selected_empirical_coverage == 1.0
        assert r_mut.selected_empirical_coverage == 1.0  # NOT 0.50!
        assert_zero_drift_disabled(
            r_mut.empirical_coverages, r_orig.empirical_coverages, label="4b_embargo_cov_iso"
        )

        # 3) P0-9: Explicit session_close_avail_ts_ns=50 activates unconditionally (1 vs 2 sess)!
        d_model = 8
        tmod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            tmod.w_v_cmp.weight.copy_(torch.eye(d_model))
            tmod.w_out.weight.copy_(torch.eye(d_model))
            tmod.w_v.weight.zero_()
            for m_lin in tmod.gate_mlp:
                if isinstance(m_lin, torch.nn.Linear):
                    m_lin.weight.zero_()
                    m_lin.bias.zero_()
            x1 = torch.ones(1, 1, d_model)
            x2 = torch.cat([x1, torch.full((1, 1, d_model), 999.0)], dim=1)
            o1, tr1 = tmod(
                x1,
                ts_avail_ns=torch.tensor([[0]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                session_ids=torch.tensor([[0]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            o2, tr2 = tmod(
                x2,
                ts_avail_ns=torch.tensor([[0, 100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50, 50]], dtype=torch.int64),
                session_ids=torch.tensor([[0, 1]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50, 1 << 62]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            ref1 = temporal_ssa_fp64_reference(
                tmod,
                x1,
                ts_avail_ns=torch.tensor([[0]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                session_ids=torch.tensor([[0]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr1,
            )
            ref2 = temporal_ssa_fp64_reference(
                tmod,
                x2,
                ts_avail_ns=torch.tensor([[0, 100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50, 50]], dtype=torch.int64),
                session_ids=torch.tensor([[0, 1]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50, 1 << 62]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr2,
            )
        assert float(o1[0, 0, 0].item()) == pytest.approx(1.55, abs=1e-5)
        assert float(o2[0, 0, 0].item()) == pytest.approx(1.55, abs=1e-5)
        assert_zero_drift_disabled(o2[:, :1, :], o1, label="4b_p0_9_explicit_close_uncond")
        assert assert_fp64_parity(o1, ref1, tol=1e-6, scale_ref=ref1).passed
        assert assert_fp64_parity(o2, ref2, tol=1e-6, scale_ref=ref2).passed

        # 4) P0-10: NaT lead row MUST NOT overwrite _active_epoch[7]!
        ring = CausalLeadLagRingBuffer(lags=(1, 2), max_history=4)
        ring.push_session(
            session_idx=0,
            states=torch.full((1, 8), 3.25),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        ring.push_session(
            session_idx=1,
            states=torch.full((1, 8), 999.0),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([-(1 << 63)], dtype=torch.int64),
            listing_epoch_id=torch.tensor([2], dtype=torch.int64),
        )
        g = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=100,
            device=torch.device("cpu"),
        )
        assert g is not None and g["states"].shape == (1, 8)
        assert float(g["states"][0, 0].item()) == pytest.approx(3.25)

        # 5) P1-8: Reject bool attestation & screen alternating losses even when valid_idx empty!
        with pytest.raises(TypeError, match="must be a str or None"):
            RCPSCalibrator(independence_assumption_attestation=False)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="must be a str or None"):
            LTTCalibrator(independence_assumption_attestation=False)  # type: ignore[arg-type]
        err_alt_hi = np.zeros(400 * 11, dtype=np.float64)
        for b in range(400):
            if b % 2 == 1:
                err_alt_hi[b * 11 : b * 11 + 5] = 1.0  # 50% error on odd blocks -> FWER empty!
        res_empty_alt = LTTCalibrator(
            alpha=0.05,
            delta=0.05,
            block_size=10,
            embargo_gap=1,
            max_horizon_sessions=1,
            independence_assumption_attestation="attested",
        ).calibrate(
            np.ones(400 * 11),
            err_alt_hi,
            [0.5],
            session_ids=np.arange(400 * 11, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res_empty_alt.feasible is False
        assert res_empty_alt.dependence_check_passed is False  # NEVER unscreened True!
        assert any("EXCESSIVE_BLOCK_AUTOCORR" in f for f in res_empty_alt.dependence_check_failures)

        # 6) P1-9: matured_ts_ns=float('nan') or ANY float (even 11.0!) MUST NOT consume id!
        ctrl = CAOCRCController(
            alpha=0.05, init_threshold=0.95, step_size=1e-4, exploration_prob=0.01, seed=4009
        )
        d_id, sel_f, _, _ = ctrl.decide_with_id(0.10, current_ts_ns=10)
        with pytest.raises(TypeError, match="must be an integer"):
            ctrl.record_outcome(
                emit_ts_ns=10,
                matured_ts_ns=float("nan"),  # type: ignore[arg-type]
                selected=sel_f,
                loss=0.0,
                decision_id=d_id,
            )
        with pytest.raises(TypeError, match="must be an integer"):
            ctrl.record_outcome(
                emit_ts_ns=10,
                matured_ts_ns=11.0,  # type: ignore[arg-type]
                selected=sel_f,
                loss=0.0,
                decision_id=d_id,
            )
        with pytest.raises(TypeError, match="cannot be bool"):
            ctrl.record_outcome(
                emit_ts_ns=10,
                matured_ts_ns=True,
                selected=sel_f,
                loss=0.0,
                decision_id=d_id,
            )
        # Retry with the SAME decision_id succeeds cleanly!
        ctrl.record_outcome(
            emit_ts_ns=10, matured_ts_ns=11, selected=sel_f, loss=0.0, decision_id=d_id
        )

        # 7) 4B-P1-3: T=1025 dense-prefix queries 0..1023 do NOT pollute sparse block_usage_counts!
        tmod_u = TemporalSSA(
            d_model=8,
            n_heads=2,
            n_kv_heads=1,
            block_size=512,
            top_k_blocks=2,
            window_size=64,
            beam_width=4,
            dense_threshold=1024,
            use_init_anchor=True,
            enabled=True,
        )
        x1025 = torch.randn(1, 1025, 8)
        ts1025 = torch.arange(1025, dtype=torch.int64).unsqueeze(0)
        with torch.no_grad():
            _, tr_1025 = tmod_u(x1025, ts_avail_ns=ts1025, return_trace=True)
        # 2 completed leaves (0, 1); block 0 is anchor (excluded), ONLY query t=1024 runs sparse
        # across G=1 KV head -> exact usage [0.0, 1.0, 0.0] (NOT [0.0, ~500, 0.0])!
        assert tr_1025.block_usage_counts is not None
        assert tr_1025.block_usage_counts.tolist() == [0.0, 1.0, 0.0]

    def test_pass5b_all_7_astra_closures(self) -> None:
        """Exact Codex Astra Max Pass 5B-1 (#1750) regressions covering ALL 7 final closures:
        1. 4B-P0-1 selective requires max_block_rows even at min_coverage_lcb=0 + marginal cov.
        2. P0-9 last valid token for explicit session_close_avail_ts_ns (trailing pad immune).
        3. P0-10 atomic push_session shape check + as-of active epoch cutoff isolation.
        4. WWZ26 log-space threshold check (2**1023 vs delta=1e-308 -> rejected=False).
        5. P1-9 strict int-only timestamp rejection (11.0 float rejected without consuming id).
        6. Unavailable sparse query at T=1025 contributes [0.0, 0.0, 0.0] usage.
        7. Weighted Shiryaev-Roberts log threshold + logsumexp joint stat at weight=1e-310.
        """
        # 1a) 4B-P0-1: 9 small all-zero blocks with min_coverage_lcb=0 MUST fail closed when
        #     max_block_rows=None OR max_block_rows=10001!
        n_b = 9
        sc9 = np.ones(n_b * 2, dtype=np.float64)
        err9 = np.zeros(n_b * 2, dtype=np.float64)
        sess9 = np.arange(n_b * 2, dtype=np.int64)
        res9_none = LTTCalibrator(
            alpha=0.50,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.0,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="attested",
        ).calibrate(sc9, err9, [0.5], session_ids=sess9, effective_horizon_sessions=1)
        assert res9_none.feasible is False and res9_none.certification_valid is False
        assert "MISSING_A_PRIORI_MAX_BLOCK_ROWS" in res9_none.dependence_check_failures

        res9_m = LTTCalibrator(
            alpha=0.50,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="selective",
            min_coverage_lcb=0.0,
            max_block_rows=10_001,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="attested",
        ).calibrate(sc9, err9, [0.5], session_ids=sess9, effective_horizon_sessions=1)
        assert res9_m.feasible is False and res9_m.raw_p_values[0] > 0.99

        # 1b) Marginal branch enforces min_coverage_lcb (never ignores configured floor!).
        n_m = 200
        sc_m = np.zeros(n_m * 2, dtype=np.float64)  # 0% coverage!
        err_m = np.zeros(n_m * 2, dtype=np.float64)
        err_m[::10] = 1.0
        res_marg = LTTCalibrator(
            alpha=0.20,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            risk_mode="marginal",
            min_coverage_lcb=0.50,
            max_block_rows=1,
            independence_assumption_attestation="attested",
        ).calibrate(
            sc_m, err_m, [0.5], session_ids=np.arange(n_m * 2), effective_horizon_sessions=1
        )
        assert res_marg.feasible is False and res_marg.raw_p_values[0] == 1.0

        # 2) P0-9: Appending a trailing token_valid=False / INT64_MIN pad row to Session 0 keeps
        #    explicit session_close_avail_ts_ns=50 intact -> 1.55 with 0.000e+00 drift!
        d_model = 8
        tmod = TemporalSSA(
            d_model=d_model,
            n_heads=2,
            n_kv_heads=2,
            block_size=64,
            top_k_blocks=4,
            window_size=64,
            dense_threshold=1024,
            enabled=True,
        )
        with torch.no_grad():
            tmod.w_v_cmp.weight.copy_(torch.eye(d_model))
            tmod.w_out.weight.copy_(torch.eye(d_model))
            tmod.w_v.weight.zero_()
            for m_lin in tmod.gate_mlp:
                if isinstance(m_lin, torch.nn.Linear):
                    m_lin.weight.zero_()
                    m_lin.bias.zero_()
            x1 = torch.ones(1, 1, d_model)
            x2 = torch.cat([x1, torch.full((1, 1, d_model), 777.0)], dim=1)
            o1 = tmod(
                x1,
                ts_avail_ns=torch.tensor([[0]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                token_valid=torch.tensor([[True]]),
                session_ids=torch.tensor([[0]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
            )
            o2, tr2 = tmod(
                x2,
                ts_avail_ns=torch.tensor([[0, -(1 << 63)]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50, 50]], dtype=torch.int64),
                token_valid=torch.tensor([[True, False]]),
                session_ids=torch.tensor([[0, 0]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50, -(1 << 63)]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            ref2 = temporal_ssa_fp64_reference(
                tmod,
                x2,
                ts_avail_ns=torch.tensor([[0, -(1 << 63)]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[50, 50]], dtype=torch.int64),
                token_valid=torch.tensor([[True, False]]),
                session_ids=torch.tensor([[0, 0]], dtype=torch.int64),
                session_close_avail_ts_ns=torch.tensor([[50, -(1 << 63)]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr2,
            )
        assert float(o1[0, 0, 0].item()) == pytest.approx(1.55, abs=1e-5)
        assert_zero_drift_disabled(o2[:, :1, :], o1, label="5b_p0_9_pad_row_zero_drift")
        assert assert_fp64_parity(o2, ref2, tol=1e-6, scale_ref=ref2).passed

        # 3) P0-10: Atomic shape validation + as-of active epoch cutoff isolation!
        ring = CausalLeadLagRingBuffer(lags=(1, 2), max_history=4)
        ring.push_session(
            session_idx=0,
            states=torch.full((1, 8), 3.25),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        # Mismatched length push fails atomically without mutating ring!
        with pytest.raises(ValueError, match="must have shape"):
            ring.push_session(
                session_idx=1,
                states=torch.full((2, 8), 999.0),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1, 1], dtype=torch.int64),
                instrument_type=torch.tensor([1, 1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([60, 60], dtype=torch.int64),
                listing_epoch_id=torch.tensor([2, 2], dtype=torch.int64),
            )
        # Future epoch-2 push at avail=101 MUST NOT hide valid epoch-1 (avail=50) at cutoff=100!
        ring.push_session(
            session_idx=1,
            states=torch.full((1, 8), 999.0),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([101], dtype=torch.int64),
            listing_epoch_id=torch.tensor([2], dtype=torch.int64),
        )
        g100 = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=100,
            device=torch.device("cpu"),
        )
        assert g100 is not None and g100["states"].shape == (1, 8)
        assert float(g100["states"][0, 0].item()) == pytest.approx(3.25)
        # At cutoff=101, epoch-2 IS now active (hiding old epoch-1 and returning epoch-2)!
        g101 = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=101,
            device=torch.device("cpu"),
        )
        assert g101 is not None and g101["states"].shape == (1, 8)
        assert float(g101["states"][0, 0].item()) == pytest.approx(999.0)

        # 4) WWZ26 log-space threshold check: wealth 2**1023 (~8.988e307) < 1e308 -> NOT rejected!
        res_wwz = wwz26_e_backtest(
            np.array([float(2**1023)]),
            np.array([0.0]),
            np.array([2.0]),
            start_ts_ns=np.array([10], dtype=np.int64),
            matured_ts_ns=np.array([20], dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=1e-308,
        )
        assert res_wwz.rejected is False
        assert math.isfinite(res_wwz.wealth[0]) and res_wwz.wealth[0] == pytest.approx(
            float(2**1023), rel=1e-12
        )

        # 6) Unavailable sparse query at T=1025 contributes exact [0.0, 0.0, 0.0] usage!
        tmod_u = TemporalSSA(
            d_model=8,
            n_heads=2,
            n_kv_heads=1,
            block_size=512,
            top_k_blocks=2,
            window_size=64,
            beam_width=4,
            dense_threshold=1024,
            use_init_anchor=True,
            enabled=True,
        )
        x1025 = torch.randn(1, 1025, 8)
        ts1025 = torch.arange(1025, dtype=torch.int64).unsqueeze(0)
        ts1025[0, 1024] = 99_999  # Query t=1024 is UNAVAILABLE (avail > dec)!
        dec1025 = torch.arange(1025, dtype=torch.int64).unsqueeze(0)
        with torch.no_grad():
            _, tr_unavail = tmod_u(
                x1025, ts_avail_ns=ts1025, decision_ts_ns=dec1025, return_trace=True
            )
        assert tr_unavail.block_usage_counts is not None
        assert tr_unavail.block_usage_counts.tolist() == [0.0, 0.0, 0.0]

        # 7) Weighted Shiryaev-Roberts log threshold + logsumexp joint stat at w=1e-310!
        sr_w = shiryaev_roberts_e_detector(
            np.array([[1e200, 0.0], [1e200, 0.0]], dtype=np.float64),
            a_min=200.0,
            weights=[1e-310, math.nextafter(1.0, 0.0)],
        )
        # Step 1: log_r[1,0] = log(1e400) = 921.034 >= log(200) - log(1e-310) = 719.10 -> ALARM!
        # Joint stat = 1e-310 * 1e400 = 1e90 (FINITE, NOT +inf!)!
        assert sr_w["alarm_triggered"] is True and sr_w["alarm_step"] == 1
        assert sr_w["alarm_detector"] == 0
        joint_w = np.asarray(sr_w["joint_statistic"], dtype=np.float64)
        assert math.isfinite(joint_w[1]) and joint_w[1] == pytest.approx(1e90, rel=1e-11)

    def test_pass6b_all_6_astra_closures(self) -> None:
        """Exact Astra Pass 6B-1 witnesses for ALL 6 remaining closures (4 P0 + 2 P1)."""
        # 1) 4B-P0-1: Marginal selected_ucb_at_fwer MUST invert the EXACT joint FWER procedure
        # (including min_coverage_lcb coverage p-values!).
        # Exact Astra witness: 9 retained 1-row blocks, scores=1, losses=0.125, thresholds
        # [0.5, 1.5], cap=1, min_coverage_lcb=0.25, Hoeffding+Holm, alpha=0.8, delta=0.05.
        # True joint-Holm inverted UCB = 0.125 + sqrt(ln(40) / 18) = 0.577701 (NOT 0.532958!).
        n_b = 9
        sc_m = np.ones(n_b * 2, dtype=np.float64)
        err_m = np.full(n_b * 2, 0.125, dtype=np.float64)
        sess_m = np.arange(n_b * 2, dtype=np.int64)
        ltt_m = LTTCalibrator(
            alpha=0.8,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            min_coverage_lcb=0.25,
            max_block_rows=1,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="pass6b_4b_p0_1_marginal_joint_inversion",
        )
        res_m = ltt_m.calibrate(
            sc_m, err_m, [0.5, 1.5], session_ids=sess_m, effective_horizon_sessions=1
        )
        expected_ucb = 0.125 + math.sqrt(math.log(2.0 / 0.05) / (2.0 * 9.0))
        assert res_m.feasible is True
        assert res_m.threshold == pytest.approx(0.5)
        assert res_m.selected_ucb_at_fwer == pytest.approx(expected_ucb, abs=1e-6)
        assert res_m.selected_ucb_at_fwer > 0.577
        # Re-evaluating the configured joint Holm procedure at alpha = selected_ucb_at_fwer
        # MUST certify threshold 0.5 with adjusted p-value <= delta!
        ltt_verify = LTTCalibrator(
            alpha=float(res_m.selected_ucb_at_fwer),
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            min_coverage_lcb=0.25,
            max_block_rows=1,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="pass6b_verify",
        )
        res_v = ltt_verify.calibrate(
            sc_m, err_m, [0.5, 1.5], session_ids=sess_m, effective_horizon_sessions=1
        )
        assert res_v.feasible is True and float(res_v.adjusted_p_values[0]) <= 0.05 + 1e-12

        # 2) P0-10: Future relisting at avail=101 MUST NOT resurrect delisted epoch-1 leader
        # (3.25 at t=50) on repeated historical gather at cutoff=100!
        ring = CausalLeadLagRingBuffer(lags=(1, 2), max_history=4)
        ring.push_session(
            session_idx=0,
            states=torch.full((1, 4), 3.25, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        ring.mark_delisted([7])
        g_before = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=1,
            decision_ts_ns_max=100,
            device=torch.device("cpu"),
        )
        assert g_before is None
        # Now push future relisting (epoch 2 at avail=101):
        ring.push_session(
            session_idx=1,
            states=torch.full((1, 4), 999.0, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([101], dtype=torch.int64),
            listing_epoch_id=torch.tensor([2], dtype=torch.int64),
        )
        # Repeat the EXACT same historical gather at cutoff=100 -> STILL None (ZERO resurrection!)
        g_after_hist = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=1,
            decision_ts_ns_max=100,
            device=torch.device("cpu"),
        )
        assert g_after_hist is None
        # At cutoff=101 (sess=2), epoch-2 relisting IS cleanly visible (and epoch-1 stays purged!).
        g_after_relist = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=101,
            device=torch.device("cpu"),
        )
        assert g_after_relist is not None
        assert g_after_relist["states"].shape == (1, 4)
        assert float(g_after_relist["states"][0, 0].item()) == pytest.approx(999.0)

        # 3) WWZ26 P0: Direct log-space e-value factors (ZERO false hit_inf on factor=2**1025!).
        # Exact Astra witness: gamma=1, p_tail=0.5, VaR=[0,0], ES=[2,0.5],
        # losses=[2**-1022, 2**1023], delta=0.05 -> factors [2**-1022, 2**1025], wealth=8 < 20!
        res_w2 = wwz26_e_backtest(
            np.array([float(2**-1022), float(2**1023)], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([2.0, 0.5], dtype=np.float64),
            start_ts_ns=np.array([10, 30], dtype=np.int64),
            matured_ts_ns=np.array([20, 40], dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=0.05,
        )
        assert res_w2.rejected is False
        assert res_w2.rejection_step is None
        assert math.isfinite(res_w2.final_wealth)
        assert res_w2.final_wealth == pytest.approx(8.0, rel=1e-12)
        assert res_w2.max_wealth == pytest.approx(8.0, rel=1e-12)

        # 4) OPEN P0 (Implicit-Close Padding): Appending a token_valid=False, INT64_MIN pad row
        # with force_sparse=True, block_size=2, final_block_complete=False and NO explicit close
        # MUST NOT mark the leaf full (output stays exact 1.00, 0.000e+00 drift on BOTH session
        # AND non-session paths!).
        d_p = 4
        tmod_p = TemporalSSA(
            d_model=d_p,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            g_cmp_floor=0.10,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            eye_p = torch.eye(d_p, dtype=torch.float32)
            for lin in (tmod_p.w_q, tmod_p.w_k, tmod_p.w_k_cmp, tmod_p.w_v_cmp):
                lin.weight.copy_(eye_p)
            tmod_p.w_v.weight.zero_()
            tmod_p.w_out.weight.copy_(eye_p)
            for mod_g in tmod_p.gate_mlp:
                if isinstance(mod_g, torch.nn.Linear):
                    mod_g.weight.zero_()
                    mod_g.bias.zero_()
            tmod_p.cmp_pos_logits.zero_()

        i64_min = -(1 << 63)
        x_base = torch.ones(1, 1, d_p, dtype=torch.float32)
        ts_base = torch.tensor([[100]], dtype=torch.int64)
        dec_base = torch.tensor([[100]], dtype=torch.int64)
        sess_base = torch.tensor([[0]], dtype=torch.int64)
        val_base = torch.tensor([[True]], dtype=torch.bool)

        x_pad = torch.cat([x_base, torch.full((1, 1, d_p), 99.0)], dim=1)
        ts_pad = torch.tensor([[100, i64_min]], dtype=torch.int64)
        dec_pad = torch.tensor([[100, i64_min]], dtype=torch.int64)
        val_pad = torch.tensor([[True, False]], dtype=torch.bool)
        with torch.no_grad():
            # (a) Session path — same-session pad AND cross-session pad, NO explicit close:
            out_s1, tr_s1 = tmod_p(
                x_base,
                ts_avail_ns=ts_base,
                decision_ts_ns=dec_base,
                token_valid=val_base,
                session_ids=sess_base,
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            out_s2_same, tr_s2_same = tmod_p(
                x_pad,
                ts_avail_ns=ts_pad,
                decision_ts_ns=dec_pad,
                token_valid=val_pad,
                session_ids=torch.tensor([[0, 0]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            out_s2_cross = tmod_p(
                x_pad,
                ts_avail_ns=ts_pad,
                decision_ts_ns=dec_pad,
                token_valid=val_pad,
                session_ids=torch.tensor([[0, 1]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
            )
            assert float(out_s1[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
            assert float(out_s2_same[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
            assert_zero_drift_disabled(
                out_s2_same[:, :1, :], out_s1, label="pass6b_open_p0_same_sess_pad_zero_drift"
            )
            assert_zero_drift_disabled(
                out_s2_cross[:, :1, :], out_s1, label="pass6b_open_p0_cross_sess_pad_zero_drift"
            )
            ref_s1 = temporal_ssa_fp64_reference(
                tmod_p,
                x_base,
                ts_avail_ns=ts_base,
                decision_ts_ns=dec_base,
                token_valid=val_base,
                session_ids=sess_base,
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr_s1,
            )
            ref_s2 = temporal_ssa_fp64_reference(
                tmod_p,
                x_pad,
                ts_avail_ns=ts_pad,
                decision_ts_ns=dec_pad,
                token_valid=val_pad,
                session_ids=torch.tensor([[0, 0]], dtype=torch.int64),
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr_s2_same,
            )
            assert assert_fp64_parity(out_s1, ref_s1, tol=1e-6).passed
            assert assert_fp64_parity(out_s2_same[:, :1, :], ref_s2[:, :1, :], tol=1e-6).passed

            # (b) Non-session path (session_ids=None) — trailing pad row also 0.000e+00 drift!
            out_n1, tr_n1 = tmod_p(
                x_base,
                ts_avail_ns=ts_base,
                decision_ts_ns=dec_base,
                token_valid=val_base,
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            out_n2, tr_n2 = tmod_p(
                x_pad,
                ts_avail_ns=ts_pad,
                decision_ts_ns=dec_pad,
                token_valid=val_pad,
                final_block_complete=False,
                force_sparse=True,
                return_trace=True,
            )
            assert float(out_n1[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
            assert float(out_n2[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
            assert_zero_drift_disabled(
                out_n2[:, :1, :], out_n1, label="pass6b_open_p0_nosess_pad_zero_drift"
            )
            ref_n2 = temporal_ssa_fp64_reference(
                tmod_p,
                x_pad,
                ts_avail_ns=ts_pad,
                decision_ts_ns=dec_pad,
                token_valid=val_pad,
                final_block_complete=False,
                force_sparse=True,
                fixed_trace=tr_n2,
            )
            assert assert_fp64_parity(out_n2[:, :1, :], ref_n2[:, :1, :], tol=1e-6).passed

        # 5) Weighted SR P1: Single detector w=[1.0], e=[[DBL_MAX]] returns FINITE DBL_MAX!
        dbl_max = sys.float_info.max
        sr_max1 = shiryaev_roberts_e_detector(
            np.array([[dbl_max]], dtype=np.float64),
            a_min=200.0,
            weights=[1.0],
        )
        r_m1 = np.asarray(sr_max1["r_trajectories"], dtype=np.float64)
        j_m1 = np.asarray(sr_max1["joint_statistic"], dtype=np.float64)
        assert math.isfinite(r_m1[0, 0]) and r_m1[0, 0] == dbl_max
        assert math.isfinite(j_m1[0]) and j_m1[0] == dbl_max
        # Multi-detector symmetric DBL_MAX boundary stays finite too!
        sr_max2 = shiryaev_roberts_e_detector(
            np.array([[dbl_max, dbl_max]], dtype=np.float64),
            a_min=200.0,
            weights=[0.5, 0.5],
        )
        j_m2 = np.asarray(sr_max2["joint_statistic"], dtype=np.float64)
        assert math.isfinite(j_m2[0]) and j_m2[0] == pytest.approx(dbl_max, rel=1e-12)

        # 6) OPEN P1 (Live Decision Clock): decide() / decide_with_id() / drain_matured() MUST
        # reject float(2**53+3), np.float64, bool, np.timedelta64, np.datetime64 BEFORE draining!
        ctrl_clk = CAOCRCController(
            alpha=0.10, init_threshold=0.5, step_size=0.1, exploration_prob=0.05, seed=7
        )
        t_emit = (1 << 53) + 1
        t_mat = (1 << 53) + 4
        dec_id_c, sel_c, pi_c, _ = ctrl_clk.decide_with_id(0.9, current_ts_ns=t_emit)
        ctrl_clk.record_outcome(
            emit_ts_ns=t_emit,
            matured_ts_ns=t_mat,
            selected=sel_c,
            loss=1.0,
            include_prob=pi_c,
            decision_id=dec_id_c,
        )
        lam_before = ctrl_clk.threshold
        for bad_ts in (
            float((1 << 53) + 3),
            np.float64((1 << 53) + 3),
            True,
            np.bool_(True),
            np.timedelta64(t_mat, "ns"),
            np.datetime64(t_mat, "ns"),
        ):
            with pytest.raises(TypeError):
                ctrl_clk.decide(0.9, current_ts_ns=bad_ts)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                ctrl_clk.decide_with_id(0.9, current_ts_ns=bad_ts)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                ctrl_clk.drain_matured(bad_ts)  # type: ignore[arg-type]
        # No premature maturation occurred!
        assert ctrl_clk.n_matured_updates == 0
        assert ctrl_clk.threshold == lam_before
        # Strict int (1<<53)+3 STILL does not mature feedback at (1<<53)+4!
        assert ctrl_clk.drain_matured((1 << 53) + 3) == 0
        assert ctrl_clk.n_matured_updates == 0
        # Exact maturity tick (1<<53)+4 drains cleanly!
        assert ctrl_clk.drain_matured(t_mat) == 1
        assert ctrl_clk.n_matured_updates == 1


class TestPass6BBugToPropertySuites:
    """#1694 deterministic Hypothesis (derandomize=True) bug-to-property suites for Pass 6B-1."""

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        loss_val=st.floats(min_value=0.0, max_value=0.2, allow_nan=False, allow_infinity=False),
        cov_floor=st.floats(min_value=0.1, max_value=0.4, allow_nan=False, allow_infinity=False),
        n_blocks=st.integers(min_value=8, max_value=14),
    )
    def test_prop_pass6b_4b_p0_1_marginal_ucb_satisfies_joint_fwer(
        self, loss_val: float, cov_floor: float, n_blocks: int
    ) -> None:
        """Reported marginal selected_ucb_at_fwer ALWAYS satisfies the EXACT joint FWER test."""
        sc = np.ones(n_blocks * 2, dtype=np.float64)
        err = np.full(n_blocks * 2, loss_val, dtype=np.float64)
        sess = np.arange(n_blocks * 2, dtype=np.int64)
        cal = LTTCalibrator(
            alpha=0.85,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            min_coverage_lcb=cov_floor,
            max_block_rows=1,
            allow_zero_variance_errors=True,
            independence_assumption_attestation="prop_pass6b_4b_p0_1",
        )
        res = cal.calibrate(sc, err, [0.5, 1.5], session_ids=sess, effective_horizon_sessions=1)
        if res.feasible:
            ucb = float(res.selected_ucb_at_fwer)
            # Re-running the EXACT joint test at alpha = min(ucb + 1e-9, 0.999) MUST reject!
            cal_chk = LTTCalibrator(
                alpha=min(ucb + 1e-9, 0.999),
                delta=0.05,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="hoeffding",
                fwer_method="holm",
                risk_mode="marginal",
                min_coverage_lcb=cov_floor,
                max_block_rows=1,
                allow_zero_variance_errors=True,
                independence_assumption_attestation="prop_pass6b_4b_p0_1_chk",
            )
            res_chk = cal_chk.calibrate(
                sc, err, [0.5, 1.5], session_ids=sess, effective_horizon_sessions=1
            )
            assert res_chk.feasible is True
            assert float(res_chk.adjusted_p_values[0]) <= 0.05 + 1e-12

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        uid=st.integers(min_value=1, max_value=500),
        t1=st.integers(min_value=10, max_value=100),
        gap_cut=st.integers(min_value=1, max_value=50),
        gap_relist=st.integers(min_value=1, max_value=50),
    )
    def test_prop_pass6b_p0_10_future_relist_never_resurrects_delisted_epoch(
        self, uid: int, t1: int, gap_cut: int, gap_relist: int
    ) -> None:
        """Future relisting at avail > cutoff NEVER resurrects an earlier delisted epoch."""
        cutoff = t1 + gap_cut
        t2 = cutoff + gap_relist
        ring = CausalLeadLagRingBuffer(lags=(1, 2), max_history=4)
        ring.push_session(
            session_idx=0,
            states=torch.full((1, 4), 2.5, dtype=torch.float32),
            asset_uid=torch.tensor([uid], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([t1], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        ring.mark_delisted([uid])
        assert (
            ring.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=1,
                decision_ts_ns_max=cutoff,
                device=torch.device("cpu"),
            )
            is None
        )
        ring.push_session(
            session_idx=1,
            states=torch.full((1, 4), 77.0, dtype=torch.float32),
            asset_uid=torch.tensor([uid], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([t2], dtype=torch.int64),
            listing_epoch_id=torch.tensor([2], dtype=torch.int64),
        )
        assert (
            ring.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=1,
                decision_ts_ns_max=cutoff,
                device=torch.device("cpu"),
            )
            is None
        )
        g_new = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=t2,
            device=torch.device("cpu"),
        )
        assert g_new is not None and float(g_new["states"][0, 0].item()) == pytest.approx(77.0)

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        e1_exp=st.integers(min_value=-1022, max_value=-900),
        net_exp=st.integers(min_value=-5, max_value=3),
    )
    def test_prop_pass6b_wwz26_extreme_log_factor_cancellation(
        self, e1_exp: int, net_exp: int
    ) -> None:
        """Extreme cancelling WWZ26 factors (overflowing > DBL_MAX individually) stay exact!"""
        # Factor 1 = 2**e1_exp (via ES=2, p_tail=0.5, loss=2**e1_exp, gamma=1).
        # Factor 2 = 2**(net_exp - e1_exp) (via ES=0.5, p_tail=0.5 => mult=4, loss=2**(e2-2)).
        e2_exp = net_exp - e1_exp
        loss2_exp = e2_exp - 2
        if loss2_exp > 1023:
            return
        res = wwz26_e_backtest(
            np.array([math.ldexp(1.0, e1_exp), math.ldexp(1.0, loss2_exp)], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([2.0, 0.5], dtype=np.float64),
            start_ts_ns=np.array([10, 30], dtype=np.int64),
            matured_ts_ns=np.array([20, 40], dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=0.05,
        )
        expected_w = math.ldexp(1.0, net_exp)
        assert res.rejected is False
        assert math.isfinite(res.final_wealth)
        assert res.final_wealth == pytest.approx(expected_w, rel=1e-11)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_pad=st.integers(min_value=1, max_value=4),
        same_session=st.booleans(),
        use_session_ids=st.booleans(),
    )
    def test_prop_pass6b_temporal_trailing_invalid_pads_zero_drift(
        self, n_pad: int, same_session: bool, use_session_ids: bool
    ) -> None:
        """Appending any count of token_valid=False/INT64_MIN pads gives 0.000e+00 prefix drift!"""
        torch.manual_seed(660)
        mod = TemporalSSA(
            d_model=4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.eye(4, dtype=torch.float32))
        x1 = torch.ones(1, 1, 4, dtype=torch.float32)
        ts1 = torch.tensor([[100]], dtype=torch.int64)
        v1 = torch.tensor([[True]], dtype=torch.bool)
        s1 = torch.tensor([[0]], dtype=torch.int64) if use_session_ids else None

        i64_min = -(1 << 63)
        x2 = torch.cat([x1, torch.full((1, n_pad, 4), 42.0)], dim=1)
        ts2 = torch.cat([ts1, torch.full((1, n_pad), i64_min, dtype=torch.int64)], dim=1)
        v2 = torch.cat([v1, torch.zeros((1, n_pad), dtype=torch.bool)], dim=1)
        s2 = (
            torch.cat(
                [
                    torch.tensor([[0]], dtype=torch.int64),
                    torch.full((1, n_pad), 0 if same_session else 1, dtype=torch.int64),
                ],
                dim=1,
            )
            if use_session_ids
            else None
        )
        with torch.no_grad():
            o1 = mod(
                x1,
                ts_avail_ns=ts1,
                decision_ts_ns=ts1,
                token_valid=v1,
                session_ids=s1,
                final_block_complete=False,
                force_sparse=True,
            )
            o2 = mod(
                x2,
                ts_avail_ns=ts2,
                decision_ts_ns=ts2,
                token_valid=v2,
                session_ids=s2,
                final_block_complete=False,
                force_sparse=True,
            )
        assert_zero_drift_disabled(o2[:, :1, :], o1, label="prop_pass6b_trailing_pad_zero_drift")

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_det=st.integers(min_value=1, max_value=4),
        scale=st.sampled_from([1.0, 0.5, 0.25, 0.125]),
    )
    def test_prop_pass6b_weighted_sr_dbl_max_boundary_finite(
        self, n_det: int, scale: float
    ) -> None:
        """Weighted SR at exact representable <= DBL_MAX NEVER spuriously returns +inf!"""
        val = sys.float_info.max * scale
        mat = np.full((1, n_det), val, dtype=np.float64)
        w = [1.0 / float(n_det)] * n_det
        res = shiryaev_roberts_e_detector(mat, a_min=200.0, weights=w)
        r_t = np.asarray(res["r_trajectories"], dtype=np.float64)
        j_t = np.asarray(res["joint_statistic"], dtype=np.float64)
        assert np.isfinite(r_t).all()
        assert math.isfinite(j_t[0]) and j_t[0] == pytest.approx(val, rel=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        offset=st.integers(min_value=1, max_value=100),
    )
    def test_prop_pass6b_live_decision_clock_rejects_non_int_types(self, offset: int) -> None:
        """CAOCRCController.decide / decide_with_id / drain_matured reject all non-int clocks."""
        ctrl = CAOCRCController(alpha=0.1, init_threshold=0.5, exploration_prob=0.05, seed=11)
        base = (1 << 53) + 2 * offset + 1
        for bad in (float(base), np.float64(base), True, np.timedelta64(base, "ns")):
            with pytest.raises(TypeError):
                ctrl.decide(0.7, current_ts_ns=bad)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                ctrl.drain_matured(bad)  # type: ignore[arg-type]
        assert ctrl.n_decisions == 0 and ctrl.n_matured_updates == 0


class TestPass7BSSAClosures:
    """Exact Astra Pass 7B-SSA witnesses (all 11 P0 + 12 P1 + 1 P2) + #1694 Hypothesis suites."""

    def test_pass7b_p0_1_to_6_ssa_and_spa_closures(self) -> None:
        """Exact Pass 7B-SSA witnesses for P0 #1..#6."""
        # P0-1: SPA & Romano-Wolf exact scale invariance at +-2**-60 (zero false 1/10001 reject!).
        d_unit = np.array([1.0 if i < 51 else -1.0 for i in range(101)], dtype=np.float64)[:, None]
        d_tiny = d_unit * math.ldexp(1.0, -60)
        spa_u = hansen_spa_test(d_unit, block_length=1.0, n_bootstrap=2000, seed=77)
        spa_t = hansen_spa_test(d_tiny, block_length=1.0, n_bootstrap=2000, seed=77)
        assert math.isfinite(spa_t.statistic)
        assert spa_t.statistic == pytest.approx(spa_u.statistic, rel=1e-12)
        assert spa_t.p_consistent == pytest.approx(spa_u.p_consistent, abs=1e-12)
        assert spa_t.p_consistent > 0.25  # Mean +1/101 is tiny under null, NEVER 1/10001!
        rw_u = romano_wolf_stepm(d_unit, block_length=1.0, n_bootstrap=2000, seed=77)
        rw_t = romano_wolf_stepm(d_tiny, block_length=1.0, n_bootstrap=2000, seed=77)
        assert rw_t.adjusted_p_values[0] == pytest.approx(rw_u.adjusted_p_values[0], abs=1e-12)
        assert not bool(rw_t.rejected[0])

        # P0-2: Unsigned uint64 clocks rejected BEFORE int64 wrap in SSA & conformal!
        tmod_u = TemporalSSA(d_model=4, n_heads=1, n_kv_heads=1, block_size=2, enabled=True)
        x_u = torch.ones(1, 2, 4, dtype=torch.float32)
        ts_u64 = torch.tensor([[10, (1 << 64) - 1]], dtype=torch.uint64)
        dec_ok = torch.tensor([[100, 100]], dtype=torch.int64)
        with pytest.raises(TypeError, match="signed integer dtype"):
            tmod_u(x_u, ts_avail_ns=ts_u64, decision_ts_ns=dec_ok)
        with pytest.raises(TypeError, match="signed integer dtype"):
            temporal_ssa_fp64_reference(tmod_u, x_u, ts_avail_ns=ts_u64, decision_ts_ns=dec_ok)

        cmod_u = CrossSectionalSSA(d_model=4, n_heads=1, n_landmarks=4, enabled=True)
        with pytest.raises(TypeError, match="signed integer dtype"):
            cmod_u(
                torch.ones(2, 4),
                asset_uid=torch.tensor([1, 2], dtype=torch.int64),
                market_id=torch.tensor([1, 1], dtype=torch.int64),
                instrument_type=torch.tensor([1, 1], dtype=torch.int64),
                ts_avail_ns=torch.tensor([10, (1 << 64) - 1], dtype=torch.uint64),
                decision_ts_ns=100,
            )
        with pytest.raises(TypeError, match="signed integer dtype"):
            embargoed_session_block_indices(
                np.array([1, 2, (1 << 64) - 1], dtype=np.uint64),
                block_size=1,
                embargo_gap=1,
            )

        # P0-3: P0-10 retroactive delisting after eviction + CPU int64 epoch tensor aliasing!
        ring = CausalLeadLagRingBuffer(lags=(1,), max_history=2)
        ep1_t = torch.tensor([1], dtype=torch.int64)
        ring.push_session(
            session_idx=0,
            states=torch.full((1, 4), 3.25, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=ep1_t,
        )
        # Mutating caller-owned CPU int64 tensor MUST NOT alias stored snapshot!
        ep1_t[0] = 99
        assert int(ring._snapshots[0].listing_epoch_id[0].item()) == 1
        ring.push_session(
            session_idx=1,
            states=torch.full((1, 4), 5.0, dtype=torch.float32),
            asset_uid=torch.tensor([9], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([80], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        # Push UID 7 epoch 2 at avail=101 (evicts session 0 epoch 1 snapshot!).
        ring.push_session(
            session_idx=2,
            states=torch.full((1, 4), 999.0, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([101], dtype=torch.int64),
            listing_epoch_id=torch.tensor([2], dtype=torch.int64),
        )
        # Delayed epoch-1 delisting dated 75 MUST NOT delist epoch-2 (avail=101 > 75)!
        ring.mark_delisted([7], delisted_ts_ns=75)
        g_post = ring.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=3,
            decision_ts_ns_max=110,
            device=torch.device("cpu"),
        )
        assert g_post is not None and float(g_post["states"][0, 0].item()) == pytest.approx(999.0)

        # P0-4: No-session sparse padding pyramid collapse (32 -> 33 rows: 16->4 vs 17->5->2)!
        d4 = 4
        tmod4 = TemporalSSA(
            d_model=d4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            eye4 = torch.eye(d4, dtype=torch.float32)
            tmod4.w_v.weight.copy_(eye4)
            tmod4.w_out.weight.copy_(eye4)
            tmod4.w_v_cmp.weight.zero_()
            for mod_g in tmod4.gate_mlp:
                if isinstance(mod_g, torch.nn.Linear):
                    mod_g.weight.zero_()
                    mod_g.bias.zero_()
        i64_min = -(1 << 63)

        def _make_padded(n_pad: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x_v = torch.ones(1, 4, d4, dtype=torch.float32)
            x_p = torch.cat([x_v, torch.full((1, n_pad, d4), 50.0)], dim=1)
            ts_p = torch.cat(
                [
                    torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
                    torch.full((1, n_pad), i64_min, dtype=torch.int64),
                ],
                dim=1,
            )
            v_p = torch.cat(
                [torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, n_pad, dtype=torch.bool)], dim=1
            )
            return x_p, ts_p, v_p

        x32, ts32, v32 = _make_padded(28)
        x33, ts33, v33 = _make_padded(29)
        with torch.no_grad():
            o32, tr32 = tmod4(
                x32,
                ts_avail_ns=ts32,
                decision_ts_ns=ts32,
                token_valid=v32,
                force_sparse=True,
                final_block_complete=False,
                return_trace=True,
            )
            o33, tr33 = tmod4(
                x33,
                ts_avail_ns=ts33,
                decision_ts_ns=ts33,
                token_valid=v33,
                force_sparse=True,
                final_block_complete=False,
                return_trace=True,
            )
            ref33 = temporal_ssa_fp64_reference(
                tmod4,
                x33,
                ts_avail_ns=ts33,
                decision_ts_ns=ts33,
                token_valid=v33,
                force_sparse=True,
                final_block_complete=False,
                fixed_trace=tr33,
            )
        assert float(o32[0, 3, 0].item()) == pytest.approx(2.0, abs=1e-5)
        assert float(o33[0, 3, 0].item()) == pytest.approx(2.0, abs=1e-5)
        assert_zero_drift_disabled(o33[:, :4, :], o32[:, :4, :], label="pass7b_p0_4_pad32_vs_33")
        assert assert_fp64_parity(o33[:, :4, :], ref33[:, :4, :], tol=1e-6).passed

        # P0-5: Equal-timestamp positional prefix causality ([1] vs [1, 3] at clock 100)!
        tmod5 = TemporalSSA(
            d_model=d4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            g_cmp_floor=0.10,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            for lin in (tmod5.w_q, tmod5.w_k, tmod5.w_k_cmp, tmod5.w_v_cmp, tmod5.w_out):
                lin.weight.copy_(torch.eye(d4, dtype=torch.float32))
            tmod5.w_v.weight.zero_()
            for mod_g in tmod5.gate_mlp:
                if isinstance(mod_g, torch.nn.Linear):
                    mod_g.weight.zero_()
                    mod_g.bias.zero_()
            tmod5.cmp_pos_logits.zero_()
            x5_1 = torch.ones(1, 1, d4, dtype=torch.float32)
            x5_2 = torch.cat([x5_1, torch.full((1, 1, d4), 3.0)], dim=1)
            o5_1 = tmod5(
                x5_1,
                ts_avail_ns=torch.tensor([[100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[100]], dtype=torch.int64),
                force_sparse=True,
            )
            o5_2, tr5_2 = tmod5(
                x5_2,
                ts_avail_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                force_sparse=True,
                return_trace=True,
            )
            ref5_2 = temporal_ssa_fp64_reference(
                tmod5,
                x5_2,
                ts_avail_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                force_sparse=True,
                fixed_trace=tr5_2,
            )
        assert float(o5_1[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
        assert float(o5_2[0, 0, 0].item()) == pytest.approx(1.0, abs=1e-6)
        assert_zero_drift_disabled(o5_2[:, :1, :], o5_1, label="pass7b_p0_5_equal_ts_prefix")
        assert assert_fp64_parity(o5_2, ref5_2, tol=1e-6).passed

        # P0-6: Unknown-maturity INT64_MIN surprise MUST NOT select leaf 1 over leaf 0!
        tmod6 = TemporalSSA(
            d_model=d4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=4,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            x6 = torch.ones(1, 6, d4, dtype=torch.float32)  # Leaves 0, 1, 2 identical -> tied dots
            ts6 = torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.int64)
            surp_lo = torch.zeros(1, 6, dtype=torch.float32)
            surp_hi = torch.tensor([[0.0, 0.0, 100.0, 100.0, 0.0, 0.0]], dtype=torch.float32)
            smat_unk = torch.full((1, 6), i64_min, dtype=torch.int64)
            _, tr6_lo = tmod6(
                x6,
                ts_avail_ns=ts6,
                decision_ts_ns=ts6,
                surprise_psi=surp_lo,
                surprise_matured_ts_ns=smat_unk,
                force_sparse=True,
                return_trace=True,
            )
            _, tr6_hi = tmod6(
                x6,
                ts_avail_ns=ts6,
                decision_ts_ns=ts6,
                surprise_psi=surp_hi,
                surprise_matured_ts_ns=smat_unk,
                force_sparse=True,
                return_trace=True,
            )
        assert tr6_lo.selected_blocks is not None and tr6_hi.selected_blocks is not None
        # Leaf 0 wins tie-break in BOTH runs (unknown-maturity surprise NEVER switches to leaf 1!).
        assert int(tr6_lo.selected_blocks[0, 0, 5, 0].item()) == 0
        assert int(tr6_hi.selected_blocks[0, 0, 5, 0].item()) == 0

    def test_pass7b_p0_7_to_11_stats_and_scaler_closures(self) -> None:
        """Exact Pass 7B-SSA witnesses for P0 #7..#11."""
        # P0-7: Purged scaler float cutoff rounding (2**53+3 vs float(2**53+3) == 2**53+4)!
        x_sc = np.array([[0.0], [2.0], [100.0]] + [[1.0]] * 7, dtype=np.float64)
        sess_sc = np.arange(10, dtype=np.int64)
        base_ts = 1 << 53
        pub_sc = np.array(
            [base_ts, base_ts + 1, base_ts + 4] + [base_ts + 10 + i for i in range(7)],
            dtype=np.int64,
        )
        mat_sc = pub_sc + 1
        val_ts = base_ts + 100
        scaler_int = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=5,
            min_active_samples=2,
        )
        scaler_int.fit(
            x_sc,
            sess_sc,
            val_start_session=9,
            matured_at_ts_ns=mat_sc,
            val_start_ts_ns=val_ts,
            public_available_ts_ns=pub_sc,
            train_cutoff_ts_ns=base_ts + 3,
        )
        assert scaler_int.center_ is not None and float(scaler_int.center_[0]) == pytest.approx(1.0)
        scaler_flt = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=5,
            min_active_samples=2,
        )
        with pytest.raises(TypeError, match="must be an integer"):
            scaler_flt.fit(
                x_sc,
                sess_sc,
                val_start_session=9,
                matured_at_ts_ns=mat_sc,
                val_start_ts_ns=val_ts,
                public_available_ts_ns=pub_sc,
                train_cutoff_ts_ns=float(base_ts + 3),  # type: ignore[arg-type]
            )

        # P0-8: WWZ26 exact rational boundary crossings in BOTH directions!
        res_exact_hit = wwz26_e_backtest(
            np.array([math.ldexp(1.0, -1022), math.ldexp(1.0, 1023)], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([2.0, 0.5], dtype=np.float64),
            start_ts_ns=np.array([10, 30], dtype=np.int64),
            matured_ts_ns=np.array([20, 40], dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=0.125,
        )
        assert res_exact_hit.final_wealth == 8.0
        assert res_exact_hit.rejected is True and res_exact_hit.rejection_step == 1

        res_exact_miss = wwz26_e_backtest(
            np.array([math.ldexp(1.0, -1020), math.ldexp(1.0, 1021)], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([2.0, 0.5], dtype=np.float64),
            start_ts_ns=np.array([10, 30], dtype=np.int64),
            matured_ts_ns=np.array([20, 40], dtype=np.int64),
            p_tail=0.5,
            gammas=1.0,
            delta=math.nextafter(0.125, 0.0),
        )
        assert res_exact_miss.final_wealth == 8.0
        assert res_exact_miss.rejected is False and res_exact_miss.rejection_step is None

        # P0-9: WWZ26 adaptive warm-up cap respects adaptive_gamma_max=0.01!
        res_cap = wwz26_e_backtest(
            np.array([1000.0], dtype=np.float64),
            np.array([0.0], dtype=np.float64),
            np.array([2.0], dtype=np.float64),
            start_ts_ns=np.array([10], dtype=np.int64),
            matured_ts_ns=np.array([20], dtype=np.int64),
            p_tail=0.5,
            gammas=None,
            delta=0.05,
            adaptive_gamma_max=0.01,
        )
        assert res_cap.final_wealth == pytest.approx(10.99, rel=1e-12)
        assert res_cap.rejected is False

        # P0-10: Shiryaev-Roberts nextafter(200, 0) NEVER alarms below threshold 200!
        below_200 = math.nextafter(200.0, 0.0)
        sr_below = shiryaev_roberts_e_detector(
            np.array([[below_200]], dtype=np.float64), a_min=200.0, weights=[1.0]
        )
        assert sr_below["alarm_triggered"] is False
        assert float(np.asarray(sr_below["r_trajectories"])[0, 0]) == below_200

        # P0-11: Empirical-Bernstein LTT preserves subnormal p-value > 2**-1074 at x_star~740.1!
        n_eb = 2468
        sc_eb = np.ones(n_eb * 2, dtype=np.float64)
        err_eb = np.full(n_eb * 2, 0.1, dtype=np.float64)
        err_eb[0] = 0.100001
        sess_eb = np.arange(n_eb * 2, dtype=np.int64)
        delta_sub = math.ldexp(1.0, -1074)
        for mode in ("marginal", "selective"):
            cal_eb = LTTCalibrator(
                alpha=0.8,
                delta=delta_sub,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="empirical_bernstein",
                fwer_method="holm",
                risk_mode=mode,
                max_block_rows=1,
                independence_assumption_attestation="pass7b_p0_11_subnormal_eb",
            )
            res_eb = cal_eb.calibrate(
                sc_eb, err_eb, [0.5], session_ids=sess_eb, effective_horizon_sessions=1
            )
            assert float(res_eb.raw_p_values[0]) > delta_sub
            assert res_eb.feasible is False

    def test_pass7b_all_12_p1_and_1_p2_closures(self) -> None:
        """Exact Pass 7B-SSA witnesses for ALL 12 P1s (#12..#23) + 1 P2 (#24)."""
        dbl_max = sys.float_info.max

        # P1-1 (#12): Weighted SR multi-detector exact DBL_MAX joint statistic!
        sr_j = shiryaev_roberts_e_detector(
            np.array([[3.0, 0.0], [dbl_max / 2.0, 0.0]], dtype=np.float64),
            a_min=200.0,
            weights=[0.5, 0.5],
        )
        jt = np.asarray(sr_j["joint_statistic"], dtype=np.float64)
        assert math.isfinite(jt[1]) and jt[1] == dbl_max

        # P1-2 (#13): Backwards integer decision clock rejected fail-closed!
        ctrl_mono = CAOCRCController(
            alpha=0.1, init_threshold=0.5, step_size=0.1, exploration_prob=0.05, seed=3
        )
        dec_id, sel, pi, _ = ctrl_mono.decide_with_id(0.9, current_ts_ns=10)
        ctrl_mono.record_outcome(
            emit_ts_ns=10,
            matured_ts_ns=20,
            selected=sel,
            loss=1.0,
            include_prob=pi,
            decision_id=dec_id,
        )
        assert ctrl_mono.drain_matured(20) == 1
        with pytest.raises(ValueError, match="Non-monotonic decision clock"):
            ctrl_mono.decide(0.9, current_ts_ns=19)

        # P1-3 (#14): Certified propensity rejects subnormal 2**-1074 (zero 1e-15 slack!).
        ctrl_prop = CAOCRCController(
            alpha=0.1,
            init_threshold=0.5,
            step_size=0.1,
            exploration_prob=1e-16,
            min_propensity=1e-16,
            seed=5,
        )
        with pytest.raises(ValueError, match="finite 1 / include_prob|below certified"):
            ctrl_prop.record_outcome(
                emit_ts_ns=1,
                matured_ts_ns=2,
                selected=True,
                loss=0.1,
                include_prob=math.ldexp(1.0, -1074),
            )

        # P1-4 (#15): Sparse cross-sectional peer selection when selected < k_peer!
        torch.manual_seed(715)
        cs_k = CrossSectionalSSA(
            d_model=8,
            n_heads=2,
            n_landmarks=4,
            n_struct_landmarks=2,
            k_peer=4,
            block_size=2,
            n_select_blocks=1,
            dense_threshold=2,
            enabled=True,
        )
        with torch.no_grad():
            torch.nn.init.normal_(cs_k.w_out.weight, mean=0.0, std=0.1)
        x5 = torch.randn(5, 8)
        u5 = torch.arange(1, 6, dtype=torch.int64)
        m5 = torch.ones(5, dtype=torch.int64)
        i5 = torch.ones(5, dtype=torch.int64)
        with torch.no_grad():
            out5, tr5 = cs_k(
                x5,
                asset_uid=u5,
                market_id=m5,
                instrument_type=i5,
                force_sparse=True,
                return_trace=True,
            )
            ref5 = cross_sectional_ssa_fp64_reference(
                cs_k,
                x5,
                asset_uid=u5,
                market_id=m5,
                instrument_type=i5,
                force_sparse=True,
                fixed_trace=tr5,
            )
        assert out5.shape == (5, 8) and torch.isfinite(out5).all()
        assert assert_fp64_parity(out5, ref5, tol=1e-6).passed

        # P1-5 (#16): Both tiled attention kernels return finite FLT_MAX (never inf-inf=NaN)!
        flt_max = float(torch.finfo(torch.float32).max)
        q_f = torch.zeros(1, 1, 1, 2, dtype=torch.float32)
        k_f = torch.zeros(1, 1, 2, 2, dtype=torch.float32)
        v_f = torch.full((1, 1, 2, 2), flt_max, dtype=torch.float32)
        m_f = torch.ones(1, 1, 1, 2, dtype=torch.bool)
        o_dense_t = tiled_fp32_fp64_softmax_twosum_attn(q_f, k_f, v_f, m_f)
        o_gath_t = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q_f, k_f.unsqueeze(2), v_f.unsqueeze(2), m_f
        )
        assert torch.isfinite(o_dense_t).all() and float(o_dense_t[0, 0, 0, 0].item()) == flt_max
        assert torch.isfinite(o_gath_t).all() and float(o_gath_t[0, 0, 0, 0].item()) == flt_max

        # P1-6 (#17): Batch Welford & Covariance exact on [2**53, 2**53+2] -> variance 2.0!
        w_s = WelfordOnlineStats()
        w_s.update_batch(np.array([float(1 << 53), float((1 << 53) + 2)], dtype=np.float64))
        assert float(w_s.variance(ddof=1)) == 2.0
        w_c = WelfordOnlineCovariance(dim=2)
        w_c.update_batch(
            np.array(
                [[float(1 << 53), float(1 << 53)], [float((1 << 53) + 2), float((1 << 53) + 2)]],
                dtype=np.float64,
            )
        )
        assert np.allclose(w_c.covariance(ddof=1), np.full((2, 2), 2.0), atol=0.0)

        # P1-7 (#18): Log-softmax normalization exact at [2**53, 2**53]!
        lsm = stable_log_softmax_fp64(np.array([float(1 << 53), float(1 << 53)], dtype=np.float64))
        assert np.allclose(lsm, np.array([-math.log(2.0), -math.log(2.0)]), atol=1e-15)
        assert float(np.sum(np.exp(lsm))) == pytest.approx(1.0, abs=1e-15)

        # P1-8 (#19): Parity gate rejects non-finite scale_ref!
        with pytest.raises(AssertionError, match="non-finite values detected in scale_ref"):
            assert_fp64_parity(np.array([1.0]), np.array([0.0]), scale_ref=np.array([float("inf")]))

        # P1-9 (#20): FZ0 shift exact at v=e=L=l_min=-(2**53) -> e_s=1.0, score=0.0!
        neg_big = -float(1 << 53)
        fz = fz0_loss(neg_big, neg_big, neg_big, p_tail=0.05, l_min=neg_big)
        assert fz.min_shifted_es == 1.0 and fz.mean_loss == 0.0

        # P1-10 (#21): CRPS exact rare-ruin score p=2**-60 -> exact p**2 = 2**-120!
        p_rare = math.ldexp(1.0, -60)
        c_rare = float(
            crps_mix_with_ruin(
                0.0,
                np.array([0.0, 0.0]),
                tau_grid=[0.25, 0.75],
                p_ruin=p_rare,
                ruin_recovery_factor=0.0,
            )
        )
        assert c_rare == pytest.approx(math.ldexp(1.0, -120), rel=1e-14, abs=0.0)

        # P1-11 (#22): Discrete ES exact at [DBL_MAX]*4 -> (DBL_MAX, DBL_MAX)!
        v_dm, es_dm = acerbi_tasche_es(np.full(4, dbl_max, dtype=np.float64), p_tail=0.5)
        assert v_dm == dbl_max and math.isfinite(es_dm) and es_dm == dbl_max

        # P1-12 (#23): 2-feature scaler respects explicit event_channels=(1,), carry_channels=(0,)!
        x2 = np.array([[100.0, 1.0 + i] for i in range(12)], dtype=np.float64)
        m2 = np.tile(np.array([[1, 0]], dtype=np.int64), (12, 1))  # Event-only rows!
        s2 = np.arange(12, dtype=np.int64)
        sc2 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=1,
            min_active_samples=2,
            event_channels=(1,),
            carry_channels=(0,),
        )
        sc2.fit(x2, s2, val_start_session=11, mask=m2)
        assert sc2.active_counts_ is not None
        assert int(sc2.active_counts_[0]) == 0 and int(sc2.active_counts_[1]) > 0
        z2 = sc2.transform(x2, mask=m2)
        assert np.all(z2[:, 0] == 0.0) and float(np.max(np.abs(z2[:, 1]))) > 0.0

        # P2 (#24): build_single_market_purged_split rejects 2D (4, 5) calendar!
        with pytest.raises(ValueError, match="1-D"):
            build_single_market_purged_split(
                np.arange(20, dtype=np.int64).reshape(4, 5),
                market_id=1,
                max_horizon_sessions=1,
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.integers(min_value=-200, max_value=200),
    )
    def test_prop_pass7b_spa_and_rw_scale_invariant(self, scale_exp: int) -> None:
        """Studentized SPA, Romano-Wolf, and dependent DSR are invariant across 2**[-200..+200]."""
        from mars_titan.v15.stats.certification_v15 import dsr_dependent_bootstrap

        d_base = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(21)], dtype=np.float64)[
            :, None
        ]
        d_scaled = d_base * math.ldexp(1.0, scale_exp)
        s0 = hansen_spa_test(d_base, block_length=1.0, n_bootstrap=200, seed=19)
        s1 = hansen_spa_test(d_scaled, block_length=1.0, n_bootstrap=200, seed=19)
        assert math.isfinite(s1.statistic)
        assert s1.statistic == pytest.approx(s0.statistic, rel=1e-12, abs=0.0)
        assert s1.p_consistent == pytest.approx(s0.p_consistent, abs=1e-12)
        rw0 = romano_wolf_stepm(d_base, block_length=1.0, n_bootstrap=200, seed=19)
        rw1 = romano_wolf_stepm(d_scaled, block_length=1.0, n_bootstrap=200, seed=19)
        assert np.allclose(rw1.statistics, rw0.statistics, rtol=1e-12, atol=0.0)
        assert np.allclose(rw1.adjusted_p_values, rw0.adjusted_p_values, atol=1e-12)
        dsr0 = dsr_dependent_bootstrap(d_base, block_length=1.0, n_bootstrap=200, seed=19)
        dsr1 = dsr_dependent_bootstrap(d_scaled, block_length=1.0, n_bootstrap=200, seed=19)
        assert math.isfinite(dsr1.observed_max_sr)
        assert dsr1.observed_max_sr == pytest.approx(dsr0.observed_max_sr, rel=1e-12, abs=0.0)
        assert dsr1.p_value == pytest.approx(dsr0.p_value, abs=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        p_exp=st.integers(min_value=-200, max_value=-10),
    )
    def test_prop_pass7b_crps_rare_ruin_exact_quadratic(self, p_exp: int) -> None:
        """CRPS_mix at y=0, q=[0,0], rec=0 equals exact p_ruin^2 with zero cancellation."""
        p_r = math.ldexp(1.0, p_exp)
        val = float(
            crps_mix_with_ruin(
                0.0,
                np.array([0.0, 0.0]),
                tau_grid=[0.25, 0.75],
                p_ruin=p_r,
                ruin_recovery_factor=0.0,
            )
        )
        assert val == pytest.approx(math.ldexp(1.0, 2 * p_exp), rel=1e-14, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        shift_exp=st.integers(min_value=40, max_value=53),
    )
    def test_prop_pass7b_welford_logsoftmax_fz0_large_offset(self, shift_exp: int) -> None:
        """Batch Welford, log-softmax, and FZ0 stay exact across large offsets 2**[40..53]."""
        base = math.ldexp(1.0, shift_exp)
        w = WelfordOnlineStats()
        w.update_batch(np.array([base, base + 2.0], dtype=np.float64))
        assert float(w.variance(ddof=1)) == 2.0
        lsm = stable_log_softmax_fp64(np.array([base, base], dtype=np.float64))
        assert float(np.sum(np.exp(lsm))) == pytest.approx(1.0, abs=1e-14)
        fz = fz0_loss(-base, -base, -base, p_tail=0.05, l_min=-base)
        assert fz.min_shifted_es == 1.0 and fz.mean_loss == 0.0

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        v_future=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        n_pad=st.integers(min_value=28, max_value=36),
    )
    def test_prop_pass7b_temporal_equal_ts_and_deep_pad_invariance(
        self, v_future: float, n_pad: int
    ) -> None:
        """Equal-timestamp prefix causality AND deep pyramid padding stay 0.000e+00 invariant."""
        torch.manual_seed(774)
        mod = TemporalSSA(
            d_model=4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.eye(4, dtype=torch.float32))
            x1 = torch.ones(1, 1, 4, dtype=torch.float32)
            x2 = torch.cat([x1, torch.full((1, 1, 4), float(v_future))], dim=1)
            o1 = mod(
                x1,
                ts_avail_ns=torch.tensor([[100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[100]], dtype=torch.int64),
                force_sparse=True,
            )
            o2 = mod(
                x2,
                ts_avail_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[100, 100]], dtype=torch.int64),
                force_sparse=True,
            )
            assert_zero_drift_disabled(o2[:, :1, :], o1, label="prop_pass7b_equal_ts_prefix")

            # Deep trailing padding invariance across pyramid level transitions (16->4 vs 17->5->2)!
            i64_min = -(1 << 63)
            xb = torch.ones(1, 4, 4, dtype=torch.float32)
            tsb = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
            vb = torch.ones(1, 4, dtype=torch.bool)
            xp = torch.cat([xb, torch.full((1, n_pad, 4), 12.0)], dim=1)
            tsp = torch.cat([tsb, torch.full((1, n_pad), i64_min, dtype=torch.int64)], dim=1)
            vp = torch.cat([vb, torch.zeros(1, n_pad, dtype=torch.bool)], dim=1)
            ob = mod(xb, ts_avail_ns=tsb, decision_ts_ns=tsb, token_valid=vb, force_sparse=True)
            op = mod(xp, ts_avail_ns=tsp, decision_ts_ns=tsp, token_valid=vp, force_sparse=True)
            assert_zero_drift_disabled(op[:, :4, :], ob, label="prop_pass7b_deep_pad_invariance")


class TestPass8BSSAClosures:
    """Exact Astra Pass 8B-SSA regression witnesses & Hypothesis properties (all 29 items)."""

    def test_pass8b_all_7_p0_closures(self) -> None:
        """Verify ALL 7 Pass 8B-SSA P0 witnesses close cleanly."""
        from mars_titan.v15.stats.certification_v15 import (
            dsr_dependent_bootstrap,
            stationary_bootstrap_indices,
            white_rc_test,
        )
        from mars_titan.v15.stats.selective_conformal import empirical_bernstein_pvalue

        # P0 #2a: Ring gather rejects float (2^53+3) & uint64; int cutoff excludes future row!
        ring2 = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        big_ts = (1 << 53) + 4
        ring2.push_session(
            session_idx=0,
            states=torch.full((1, 4), 77.0, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([big_ts], dtype=torch.int64),
        )
        with pytest.raises(TypeError, match="signed integer"):
            ring2.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=1,
                decision_ts_ns_max=float((1 << 53) + 3),  # type: ignore[arg-type]
                device=torch.device("cpu"),
            )
        with pytest.raises(TypeError):
            ring2.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=1,
                decision_ts_ns_max=np.uint64(10),  # type: ignore[arg-type]
                device=torch.device("cpu"),
            )
        assert (
            ring2.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=1,
                decision_ts_ns_max=(1 << 53) + 3,
                device=torch.device("cpu"),
            )
            is None
        )

        # P0 #2b: CAOCRCController.drain_matured rejects np.uint64(2^64-1) without advancing clock!
        ctrl_u = CAOCRCController(alpha=0.1, exploration_prob=0.1, min_propensity=0.1)
        ctrl_u.drain_matured(10)
        with pytest.raises(TypeError):
            ctrl_u.drain_matured(np.uint64((1 << 64) - 1))  # type: ignore[arg-type]
        assert ctrl_u._last_clock_ts_ns == 10

        # P0 #3: Delivery-order-independent timestamped delisting!
        def _run_delist_order(delist_first: bool) -> dict[str, torch.Tensor] | None:
            rb = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
            rb.push_session(
                session_idx=0,
                states=torch.full((1, 2), 11.0, dtype=torch.float32),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([10], dtype=torch.int64),
                listing_epoch_id=torch.tensor([1], dtype=torch.int64),
            )
            if delist_first:
                rb.mark_delisted([7], delisted_ts_ns=75)
            rb.push_session(
                session_idx=1,
                states=torch.full((1, 2), 999.0, dtype=torch.float32),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([50], dtype=torch.int64),
                listing_epoch_id=torch.tensor([2], dtype=torch.int64),
            )
            if not delist_first:
                rb.mark_delisted([7], delisted_ts_ns=75)
            return rb.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=2,
                decision_ts_ns_max=100,
                device=torch.device("cpu"),
            )

        assert _run_delist_order(True) is None
        assert _run_delist_order(False) is None

        # Relisting strictly AFTER delisted_ts_ns (101 > 75) stays preserved in BOTH orders!
        for delist_first in (True, False):
            rb2 = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
            rb2.push_session(
                session_idx=0,
                states=torch.full((1, 2), 11.0, dtype=torch.float32),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([50], dtype=torch.int64),
                listing_epoch_id=torch.tensor([1], dtype=torch.int64),
            )
            if delist_first:
                rb2.mark_delisted([7], delisted_ts_ns=75)
            rb2.push_session(
                session_idx=1,
                states=torch.full((1, 2), 999.0, dtype=torch.float32),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([101], dtype=torch.int64),
                listing_epoch_id=torch.tensor([2], dtype=torch.int64),
            )
            if not delist_first:
                rb2.mark_delisted([7], delisted_ts_ns=75)
            g_rel = rb2.gather_for_partition(
                market_id=1,
                instrument_type=1,
                current_session_idx=2,
                decision_ts_ns_max=120,
                device=torch.device("cpu"),
            )
            assert g_rel is not None and float(g_rel["states"][0, 0]) == 999.0

        # P0 #5: Joint Branch A frontier hi — appending equal-clock token preserves output 2.0!
        mod5 = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=1,
            beam_width=1,
            dense_threshold=1,
            g_cmp_floor=1.0,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod5.parameters():
                p.zero_()
            mod5.w_v_cmp.weight.fill_(1.0)
            mod5.w_out.weight.fill_(1.0)
            x67 = torch.ones(1, 67, 1, dtype=torch.float32)
            ts67 = torch.tensor([[100] * 2 + [200] * 64 + [100]], dtype=torch.int64)
            dec67 = torch.full((1, 67), 100, dtype=torch.int64)
            out67, tr67 = mod5(
                x67, ts_avail_ns=ts67, decision_ts_ns=dec67, force_sparse=True, return_trace=True
            )
            x68 = torch.ones(1, 68, 1, dtype=torch.float32)
            ts68 = torch.tensor([[100] * 2 + [200] * 64 + [100, 100]], dtype=torch.int64)
            dec68 = torch.full((1, 68), 100, dtype=torch.int64)
            out68, tr68 = mod5(
                x68, ts_avail_ns=ts68, decision_ts_ns=dec68, force_sparse=True, return_trace=True
            )
            ref68 = temporal_ssa_fp64_reference(
                mod5,
                x68,
                ts_avail_ns=ts68,
                decision_ts_ns=dec68,
                fixed_trace=tr68,
                force_sparse=True,
            )
        assert float(out67[0, 66, 0]) == 2.0
        assert float(out68[0, 66, 0]) == 2.0
        assert_zero_drift_disabled(out68[:, :67, :], out67, label="pass8b_p0_5_joint_hi")
        assert float(ref68[0, 66, 0]) == 2.0

        # P0 #11: LTT log-space FWER & conservative p-value reject 2,482-block 2q witness!
        q_sub = math.ldexp(1.0, -1074)
        n_blk = 2482
        err_11 = np.full(2 * n_blk, 0.1, dtype=np.float64)
        err_11[0] = 0.100001
        sc_11 = np.ones(2 * n_blk, dtype=np.float64)
        sess_11 = np.arange(2 * n_blk, dtype=np.int64)
        # Direct EB p-value MUST strictly exceed 2*q (conservative upward subnormal rounding)!
        b_vals_11 = err_11[::2]
        p_eb_11 = empirical_bernstein_pvalue(b_vals_11, alpha=0.8, upper_bound=1.0)
        assert p_eb_11 > 2.0 * q_sub
        for rmode in ("marginal", "selective"):
            ltt_11 = LTTCalibrator(
                alpha=0.8,
                delta=2.0 * q_sub,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="empirical_bernstein",
                fwer_method="holm",
                risk_mode=rmode,
                max_block_rows=1,
                independence_assumption_attestation="PASS8B_P0_11",
            )
            res_11 = ltt_11.calibrate(
                sc_11,
                err_11,
                [0.5],
                session_ids=sess_11,
                effective_horizon_sessions=1,
            )
            assert res_11.feasible is False

        # New P0-5: Finite future FLT_MAX token NEVER turns earlier dense output into NaN!
        mod_f = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=1,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_f.parameters():
                p.zero_()
            mod_f.w_v.weight.fill_(2.0)
            mod_f.w_out.weight.fill_(1.0)
            flt_max = float(torch.finfo(torch.float32).max)
            x_pre = torch.tensor([[[1.0]]], dtype=torch.float32)
            x_ext = torch.tensor([[[1.0], [flt_max]]], dtype=torch.float32)
            o_pre = mod_f(
                x_pre,
                ts_avail_ns=torch.tensor([[10]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[10]], dtype=torch.int64),
            )
            o_ext, tr_ext = mod_f(
                x_ext,
                ts_avail_ns=torch.tensor([[10, 20]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[10, 20]], dtype=torch.int64),
                return_trace=True,
            )
            ref_ext = temporal_ssa_fp64_reference(
                mod_f,
                x_ext,
                ts_avail_ns=torch.tensor([[10, 20]], dtype=torch.int64),
                decision_ts_ns=torch.tensor([[10, 20]], dtype=torch.int64),
                fixed_trace=tr_ext,
            )
        assert float(o_pre[0, 0, 0]) == 3.0
        assert float(o_ext[0, 0, 0]) == 3.0
        assert float(ref_ext[0, 0, 0]) == 3.0

        # New P0-6: Bootstrap rejects degenerate block_length=4096 on n_obs=101!
        d_101 = np.array([1.0 if i < 51 else -1.0 for i in range(101)], dtype=np.float64)[:, None]
        with pytest.raises(ValueError, match="block_length"):
            stationary_bootstrap_indices(101, block_length=4096.0, n_bootstrap=10, seed=77)
        with pytest.raises(ValueError, match="block_length"):
            hansen_spa_test(d_101, block_length=4096.0, n_bootstrap=100, seed=77)
        with pytest.raises(ValueError, match="block_length"):
            white_rc_test(d_101, block_length=4096.0, n_bootstrap=100, seed=77)
        with pytest.raises(ValueError, match="block_length"):
            romano_wolf_stepm(d_101, block_length=4096.0, n_bootstrap=100, seed=77)
        with pytest.raises(ValueError, match="block_length"):
            dsr_dependent_bootstrap(d_101, block_length=4096.0, n_bootstrap=100, seed=77)

        # New P0-7: Shiryaev-Roberts rejects exact sum(w) > 1.0 (e.g. w=[1+2^-30])!
        e_sub = 200.0 - math.ldexp(1.0, -24)
        with pytest.raises(ValueError, match="exact sum"):
            shiryaev_roberts_e_detector(
                np.array([[e_sub]], dtype=np.float64),
                a_min=200.0,
                weights=[1.0 + math.ldexp(1.0, -30)],
            )
        sr_ok = shiryaev_roberts_e_detector(
            np.array([[e_sub]], dtype=np.float64), a_min=200.0, weights=[1.0]
        )
        assert sr_ok["alarm_triggered"] is False

    def test_pass8b_all_18_p1_and_4_p2_closures(self) -> None:
        """Verify ALL 18 Pass 8B-SSA P1 witnesses + P2 #14/#19 closures."""
        from mars_titan.v15.kernels.ssa_temporal import (
            tiled_fp32_fp64_softmax_twosum_attn,
            tiled_fp32_fp64_softmax_twosum_gathered_attn,
        )
        from mars_titan.v15.stats.certification_v15 import (
            politis_romano_variance,
            wwz26_e_backtest,
        )
        from mars_titan.v15.stats.selective_conformal import (
            _sample_exact_bernoulli,
            empirical_bernstein_ucb,
            hoeffding_ucb,
        )

        dbl_max = float(np.finfo(np.float64).max)

        # P1 #12: Multi-detector SR at DBL_MAX after 8,192-bit cutoff -> finite nextafter(M, 0)!
        prev_max = math.nextafter(dbl_max, 0.0)
        e_col = np.concatenate(
            [
                np.full(6144, math.ldexp(1.0, 900), dtype=np.float64),
                np.full(12288, math.ldexp(1.0, -450), dtype=np.float64),
                np.array([prev_max], dtype=np.float64),
            ]
        )
        e_mat = np.column_stack([e_col, np.zeros_like(e_col)])
        sr12 = shiryaev_roberts_e_detector(e_mat, a_min=200.0, weights=[0.5, 0.5])
        js12 = np.asarray(sr12["joint_statistic"], dtype=np.float64)
        assert math.isfinite(float(js12[-1])) and float(js12[-1]) == prev_max

        # P1 #16: Inter-tile FP64 TwoSum compensation on [2^60, 1, -2^60] with block_n=1!
        q16 = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
        k16 = torch.zeros(1, 1, 3, 1, dtype=torch.float32)
        v16 = torch.tensor([[[[float(1 << 60)], [1.0], [-float(1 << 60)]]]], dtype=torch.float32)
        m16 = torch.ones(1, 1, 1, 3, dtype=torch.bool)
        o16_d = tiled_fp32_fp64_softmax_twosum_attn(q16, k16, v16, m16, block_n=1)
        o16_g = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q16, k16.unsqueeze(-3), v16.unsqueeze(-3), m16, block_n=1
        )
        exp_third = float(torch.tensor(1.0 / 3.0, dtype=torch.float32).item())
        assert float(o16_d[0, 0, 0, 0]) == pytest.approx(exp_third, rel=1e-6, abs=0.0)
        assert float(o16_g[0, 0, 0, 0]) == pytest.approx(exp_third, rel=1e-6, abs=0.0)

        # P1 #17: Welford variance & covariance invariant across batch boundaries at 2^53!
        a53 = float(1 << 53)
        w17 = WelfordOnlineStats()
        w17.update_batch(np.array([a53, a53 + 2.0], dtype=np.float64))
        w17.update_batch(np.array([a53 + 2.0], dtype=np.float64))
        assert float(w17.variance(ddof=1)) == pytest.approx(4.0 / 3.0, rel=1e-14, abs=0.0)
        wc17 = WelfordOnlineCovariance(dim=2)
        wc17.update_batch(np.array([[a53, a53], [a53 + 2.0, a53 + 2.0]], dtype=np.float64))
        wc17.update_batch(np.array([[a53 + 2.0, a53 + 2.0]], dtype=np.float64))
        assert np.allclose(wc17.covariance(ddof=1), np.full((2, 2), 4.0 / 3.0), rtol=1e-14)

        # P1 #20: Finite FZ0 forecast v=e=L=M, l_min=-M gives finite log(2M+1) (ZERO NaN)!
        fz20 = fz0_loss(dbl_max, dbl_max, dbl_max, p_tail=0.05, l_min=-dbl_max)
        assert math.isfinite(fz20.mean_loss)
        assert fz20.mean_loss == pytest.approx(math.log(dbl_max) + math.log(2.0), rel=1e-14)

        # P1 #21: CRPS with p_ruin=2^-600, rec=1, y=q=2^300 -> exact 2^-900!
        c21 = float(
            crps_mix_with_ruin(
                math.ldexp(1.0, 300),
                np.array([math.ldexp(1.0, 300), math.ldexp(1.0, 300)]),
                tau_grid=[0.25, 0.75],
                p_ruin=math.ldexp(1.0, -600),
                ruin_recovery_factor=1.0,
            )
        )
        assert c21 == pytest.approx(math.ldexp(1.0, -900), rel=1e-14, abs=0.0)

        # P1 #22: Zero-weight VaR at -M NEVER erases positive tail ES 2^-60!
        v22, es22 = acerbi_tasche_es(
            np.array([-dbl_max, math.ldexp(1.0, -60)], dtype=np.float64), p_tail=0.5
        )
        assert v22 == -dbl_max and es22 == math.ldexp(1.0, -60)

        # P1 New: Public Politis-Romano variance on [0, 2^512, 0, 0] -> exact 3 * 2^1020!
        pr_var = politis_romano_variance(
            np.array([0.0, math.ldexp(1.0, 512), 0.0, 0.0], dtype=np.float64), block_length=1.0
        )
        assert math.isfinite(float(pr_var[0]))
        assert float(pr_var[0]) == pytest.approx(3.0 * math.ldexp(1.0, 1020), rel=1e-14, abs=0.0)

        # P1 New: Skipped overlapping WWZ26 bet after 4,096-bit cutoff preserves exact wealth 8.0!
        # With gamma=1, v=0, p_tail=0.5: factor = l / (0.5 * e), so (l=2^1022, e=0.25) => 2^1025!
        ww_steps = (
            [(math.ldexp(1.0, -1022), 2.0)] * 5
            + [(math.ldexp(1.0, 1022), 2.0)] * 5
            + [(math.ldexp(1.0, -1022), 2.0), (math.ldexp(1.0, 1022), 0.25)]
        )
        n_act_ww = len(ww_steps)
        losses_ww = np.array([lv for lv, _ in ww_steps] + [0.0], dtype=np.float64)
        vars_ww = np.zeros(n_act_ww + 1, dtype=np.float64)
        ess_ww = np.array([ev for _, ev in ww_steps] + [2.0], dtype=np.float64)
        start_ts = np.array([2 * i for i in range(n_act_ww)] + [2 * n_act_ww - 1], dtype=np.int64)
        mat_ts = np.array([2 * i + 2 for i in range(n_act_ww)] + [2 * n_act_ww + 1], dtype=np.int64)
        res_ww = wwz26_e_backtest(
            losses_ww,
            vars_ww,
            ess_ww,
            start_ts_ns=start_ts,
            matured_ts_ns=mat_ts,
            p_tail=0.5,
            gammas=1.0,
            delta=0.125,
        )
        assert res_ww.n_skipped_overlap == 1
        assert res_ww.wealth[-2] == 8.0
        assert res_ww.wealth[-1] == 8.0
        assert res_ww.final_wealth == 8.0

        # P1 New / Pass 9B P2 #3: Deterministic 2-draw boundary test for exact Bernoulli(2^-60)!
        class _SeqRNG:
            def __init__(self, seq: list[float]) -> None:
                self._it = iter(seq)

            def random(self) -> float:
                return next(self._it)

        p60 = math.ldexp(1.0, -60)
        # Old 53-bit `u < p` returned True unconditionally on first draw u=0.0; exact dyadic
        # refinement uses conditional p = 2^-7 = 1/128 on draw 2, so [0.0, 1/128] MUST be False
        # and [0.0, 1/256] MUST be True!
        assert _sample_exact_bernoulli(_SeqRNG([0.0, 1.0 / 128.0]), p60) is False  # type: ignore[arg-type]
        assert _sample_exact_bernoulli(_SeqRNG([0.0, 1.0 / 256.0]), p60) is True  # type: ignore[arg-type]
        rng_b = np.random.Generator(np.random.PCG64(12345))
        hits_q = sum(1 for _ in range(4000) if _sample_exact_bernoulli(rng_b, 0.25))
        assert 0.21 <= (hits_q / 4000.0) <= 0.29

        # P1 New: RCPS, EB, Hoeffding, and 2-threshold Bonferroni remain finite at delta = 2^-1074!
        q_min = math.ldexp(1.0, -1074)
        b3000 = np.full(3000, 0.1, dtype=np.float64)
        b3000[0] = 0.100001
        ucb_eb_sub = empirical_bernstein_ucb(b3000, delta=q_min, upper_bound=1.0)
        ucb_hf_sub = hoeffding_ucb(b3000, delta=q_min, upper_bound=1.0)
        assert math.isfinite(ucb_eb_sub) and 0.65 < ucb_eb_sub < 0.70
        assert math.isfinite(ucb_hf_sub) and ucb_hf_sub < 1.0
        rcps_sub = RCPSCalibrator(
            alpha=0.8,
            delta=q_min,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="empirical_bernstein",
            multiplicity_method="bonferroni",
            independence_assumption_attestation="PASS8B_SUBNORMAL_DELTA",
        )
        err_rcps = np.full(6000, 0.1, dtype=np.float64)
        err_rcps[0] = 0.100001
        res_rcps_sub = rcps_sub.calibrate(
            np.ones(6000, dtype=np.float64),
            err_rcps,
            [0.2, 0.5],
            session_ids=np.arange(6000, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res_rcps_sub.feasible is True and res_rcps_sub.achieved_ucb < 0.8

        # P1 New: Euler attribution on [M]*4 agrees with finite portfolio ES == M!
        rc_m, var_m, es_m = euler_cvar_attribution(
            np.full((4, 1), dbl_max, dtype=np.float64), p_tail=0.5
        )
        assert var_m == dbl_max and es_m == dbl_max
        assert math.isfinite(float(rc_m[0])) and float(rc_m[0]) == dbl_max

        # P1 New / Pass 9B P2 #6: PurgedScalerV15 fits finite parameters on [M, M] with a
        # clock-verified certification receipt (`eligible_for_v15_cert=True`) and transforms to 0.0!
        sc_m = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=10,
            min_active_samples=2,
            require_cert_clocks=True,
        )
        x_mm = np.array(
            [[dbl_max], [dbl_max]] + [[1.0]] * 12,
            dtype=np.float64,
        )
        s_mm = np.arange(14, dtype=np.int64)
        pub_mm = (s_mm + 1) * 1_000_000_000
        mat_mm = (s_mm + 2) * 1_000_000_000
        sc_m.fit(
            x_mm,
            s_mm,
            val_start_session=13,
            public_available_ts_ns=pub_mm,
            matured_at_ts_ns=mat_mm,
            train_cutoff_ts_ns=10_000_000_000,
            val_start_ts_ns=13_000_000_000,
        )
        assert sc_m.cert_receipt_ is not None and sc_m.cert_receipt_.eligible_for_v15_cert is True
        assert sc_m.center_ is not None and sc_m.scale_ is not None
        assert math.isfinite(float(sc_m.center_[0])) and float(sc_m.center_[0]) == dbl_max
        assert math.isfinite(float(sc_m.scale_[0])) and float(sc_m.scale_[0]) == 1.0
        z_mm = sc_m.transform(np.array([[dbl_max], [dbl_max]], dtype=np.float64))
        assert np.isfinite(z_mm).all() and float(np.max(np.abs(z_mm))) == 0.0

        # P1 New: Cross-sectional usage accumulates across ALL decision clock groups [10, 20, 20]!
        cs_u = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
        )
        with torch.no_grad():
            _, tr_u = cs_u(
                torch.randn(3, 4),
                asset_uid=torch.tensor([1, 2, 3], dtype=torch.int64),
                market_id=torch.ones(3, dtype=torch.int64),
                instrument_type=torch.ones(3, dtype=torch.int64),
                ts_avail_ns=torch.tensor([5, 5, 5], dtype=torch.int64),
                decision_ts_ns=torch.tensor([10, 20, 20], dtype=torch.int64),
                return_trace=True,
            )
        assert float(tr_u.block_usage_counts[(1, 1)].sum().item()) == 3.0

        # P1 New: Large-panel radix-8 path (N=16,385) honors aux_balance_bias on tied centroids!
        cs_big = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            block_size=64,
            n_select_blocks=1,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
        )
        n_big = 16385
        with torch.no_grad():
            q_idx_big = torch.ones(1, 4, dtype=torch.float32) * 0.5
            k_idx_big = torch.ones(n_big, 4, dtype=torch.float32) * 0.5
            uid_big = torch.arange(n_big, dtype=torch.int64)
            n_blks = (n_big + 63) // 64
            cent_big = torch.ones(n_blks, 4, dtype=torch.float32) * 0.5
            perm_big = torch.arange(n_big, dtype=torch.int64)
            # Pass 9B P2 #5: Favor block 200 (subtree 25 != subtree 0!) so unbiased parent
            # pruning would drop subtree 25 unless ancestor max-pool bias propagation works!
            cs_big.aux_balance_bias.zero_()
            cs_big.aux_balance_bias[200] = 10.0
            sel_big, _, _ = cs_big._select_peer_candidates_for_chunk(
                q_idx_big,
                k_idx_big,
                uid_big,
                cent_big,
                perm_big,
                torch.tensor([0], dtype=torch.int64),
                n_big,
                False,
            )
        # Selected peer must come from block 200 (indices 12800..12863), NOT subtree 0!
        assert 200 * 64 <= int(sel_big[0, 0].item()) < 201 * 64

        # P1 New: Finite cancelling Q@K^T at 2^64 matches FP64 reference (= 1.0)!
        c64 = float(1 << 64)
        q_c = torch.tensor([[[[c64, c64]]]], dtype=torch.float32)
        k_c = torch.tensor([[[[c64, -c64], [0.0, 0.0]]]], dtype=torch.float32)
        v_c = torch.tensor([[[[0.0, 0.0], [2.0, 2.0]]]], dtype=torch.float32)
        m_c = torch.ones(1, 1, 1, 2, dtype=torch.bool)
        o_cd = tiled_fp32_fp64_softmax_twosum_attn(q_c, k_c, v_c, m_c)
        o_cg = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q_c, k_c.unsqueeze(-3), v_c.unsqueeze(-3), m_c
        )
        assert float(o_cd[0, 0, 0, 0]) == pytest.approx(1.0, rel=1e-6, abs=0.0)
        assert float(o_cg[0, 0, 0, 0]) == pytest.approx(1.0, rel=1e-6, abs=0.0)

        # P1 New: Self-leader exclusion (j != i) — UID 7 cannot select itself as lagged leader!
        ring_s = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        ring_s.push_session(
            session_idx=0,
            states=torch.ones(1, 4, dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([10], dtype=torch.int64),
        )
        cs_s = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
        )
        with torch.no_grad():
            _, tr_s = cs_s(
                torch.ones(1, 4, dtype=torch.float32),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                ts_avail_ns=torch.tensor([20], dtype=torch.int64),
                decision_ts_ns=torch.tensor([20], dtype=torch.int64),
                lead_ring=ring_s,
                current_session_idx=1,
                return_trace=True,
            )
        lead_idx_s = tr_s.partitions[(1, 1)].lead_indices
        assert lead_idx_s is not None and int(lead_idx_s[0, 0].item()) == -1

        # P1 New: Initial anchor leaf 0 survives beam_width=1 top-down pruning on 16 leaves!
        mod_a = TemporalSSA(
            d_model=2,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            beam_width=1,
            dense_threshold=1,
            use_init_anchor=True,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_a.parameters():
                p.zero_()
            mod_a.w_q.weight.copy_(torch.eye(2, dtype=torch.float32))
            mod_a.w_k_cmp.weight.copy_(torch.eye(2, dtype=torch.float32))
            # Pass 9B P2 #4: 20 leaves = 5 parents (> beam_k=1+3=4!) so parent 0 WOULD be evicted
            # without structural ancestor anchor priority!
            x_a = torch.zeros(1, 40, 2, dtype=torch.float32)
            x_a[:, 8:, 0] = 1.0
            ts_a = torch.arange(40, dtype=torch.int64).unsqueeze(0)
            _, tr_a = mod_a(
                x_a, ts_avail_ns=ts_a, decision_ts_ns=ts_a, force_sparse=True, return_trace=True
            )
        assert tr_a.selected_blocks is not None
        assert int(tr_a.selected_blocks[0, 0, 39, 0].item()) == 0

        # P1 New: Exact discrete VaR order statistic at p_tail = nextafter(3/52, 0) -> 49!
        v_ord, _ = acerbi_tasche_es(
            np.arange(52, dtype=np.float64), p_tail=math.nextafter(3.0 / 52.0, 0.0)
        )
        assert v_ord == 49.0

        # P2 #14: Strict propensity match on ID-bound update (keeps ID) + unselected floor!
        ctrl14 = CAOCRCController(
            alpha=0.1, exploration_prob=1.0, min_propensity=1.0, init_threshold=0.5
        )
        did, sel14, pi14, _ = ctrl14.decide_with_id(0.9, current_ts_ns=10)
        assert sel14 is True and pi14 == 1.0
        with pytest.raises(ValueError, match="contradicts recorded propensity"):
            ctrl14.record_outcome(
                emit_ts_ns=10,
                matured_ts_ns=20,
                selected=True,
                loss=0.0,
                include_prob=math.nextafter(1.0, 0.0),
                decision_id=did,
            )
        # Decision ID MUST still be unconsumed after rejected contradictory submission!
        ctrl14.record_outcome(
            emit_ts_ns=10,
            matured_ts_ns=20,
            selected=True,
            loss=0.0,
            include_prob=1.0,
            decision_id=did,
        )
        # Unselected certified record below min_propensity rejected!
        with pytest.raises(ValueError, match="min_propensity"):
            ctrl14.record_outcome(
                emit_ts_ns=10,
                matured_ts_ns=20,
                selected=False,
                loss=0.0,
                include_prob=math.ldexp(1.0, -1074),
            )

        # P2 #19: assert_fp64_parity rejects finite overflow (DBL_MAX vs -DBL_MAX, tol=1.5)!
        with pytest.raises(AssertionError, match="FP64 parity FAILED"):
            assert_fp64_parity(
                np.array([dbl_max], dtype=np.float64),
                np.array([-dbl_max], dtype=np.float64),
                scale_ref=np.array([dbl_max], dtype=np.float64),
                tol=1.5,
                label="pass8b_p2_19_overflow",
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        shift_exp=st.integers(min_value=40, max_value=53),
        split_idx=st.integers(min_value=1, max_value=4),
    )
    def test_prop_pass8b_welford_batch_boundary_invariance(
        self, shift_exp: int, split_idx: int
    ) -> None:
        """Compensated Welford variance is invariant to arbitrary batch splits at 2**[40..53]."""
        base = math.ldexp(1.0, shift_exp)
        arr = np.array([base, base + 2.0, base + 2.0, base + 4.0, base], dtype=np.float64)
        w_one = WelfordOnlineStats()
        w_one.update_batch(arr)
        w_two = WelfordOnlineStats()
        w_two.update_batch(arr[:split_idx])
        w_two.update_batch(arr[split_idx:])
        assert float(w_two.variance(ddof=1)) == pytest.approx(
            float(w_one.variance(ddof=1)), rel=1e-13, abs=0.0
        )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        p_exp=st.integers(min_value=100, max_value=600),
        w_exp=st.integers(min_value=0, max_value=300),
    )
    def test_prop_pass8b_crps_extreme_rare_ruin_no_underflow(self, p_exp: int, w_exp: int) -> None:
        """CRPS_mix preserves width * p_ruin^2 without premature p_ruin^2 underflow."""
        exp_total = w_exp - 2 * p_exp
        if exp_total < -1000:
            return
        width = math.ldexp(1.0, w_exp)
        p_r = math.ldexp(1.0, -p_exp)
        val = float(
            crps_mix_with_ruin(
                width,
                np.array([width, width]),
                tau_grid=[0.25, 0.75],
                p_ruin=p_r,
                ruin_recovery_factor=1.0,
            )
        )
        assert val == pytest.approx(math.ldexp(1.0, exp_total), rel=1e-14, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        mag_exp=st.integers(min_value=100, max_value=1020),
    )
    def test_prop_pass8b_fz0_extreme_finite_never_nan(self, mag_exp: int) -> None:
        """FZ0 stays strictly finite and non-negative across extreme admissible magnitudes."""
        val = math.ldexp(1.0, mag_exp)
        fz = fz0_loss(val, val, val, p_tail=0.05, l_min=-val)
        assert math.isfinite(fz.mean_loss) and fz.mean_loss >= 0.0
        assert fz.mean_loss == pytest.approx(math.log(val) + math.log(2.0), rel=1e-12)


class TestPass9BSSAClosures:
    """Pass 9B-SSA exhaustive closure verification (8 P0 + 18 P1 + 7 P2 + #1694 properties)."""

    def test_pass9b_p0_5_temporal_prefix_invariance_on_append_at_q25(self) -> None:
        """P0 #5: Appending token 32 (at clock 100 or 200) MUST NOT change q=25 output (4 -> 3)."""
        mod = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=1,
            beam_width=1,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod.parameters():
                p.zero_()
            mod.w_v.weight.fill_(1.0)
            mod.w_out.weight.fill_(1.0)

        def _run(t_len: int, append_clock: int = 100) -> tuple[float, float, int]:
            x = torch.zeros(1, t_len, 1, dtype=torch.float32)
            x[:, 24:26, 0] = 2.0
            ts = torch.full((1, t_len), 100, dtype=torch.int64)
            valid = torch.zeros(1, t_len, dtype=torch.bool)
            valid[:, :26] = True
            surp = torch.zeros(1, t_len, dtype=torch.float32)
            surp[:, 24:26] = 1.0
            smat = torch.full((1, t_len), 100, dtype=torch.int64)
            if t_len > 32:
                valid[:, 32:] = True
                ts[:, 32:] = append_clock
                smat[:, 32:] = append_clock
            with torch.no_grad():
                out, tr = mod(
                    x,
                    ts_avail_ns=ts,
                    decision_ts_ns=ts,
                    token_valid=valid,
                    surprise_psi=surp,
                    surprise_matured_ts_ns=smat,
                    force_sparse=True,
                    return_trace=True,
                )
                ref = temporal_ssa_fp64_reference(
                    mod,
                    x,
                    ts_avail_ns=ts,
                    decision_ts_ns=ts,
                    token_valid=valid,
                    surprise_psi=surp,
                    surprise_matured_ts_ns=smat,
                    force_sparse=True,
                    fixed_trace=tr,
                )
            assert tr.selected_blocks is not None
            return (
                float(out[0, 25, 0].item()),
                float(ref[0, 25, 0].item()),
                int(tr.selected_blocks[0, 0, 25, 0].item()),
            )

        y26, r26, b26 = _run(26)
        y32, r32, b32 = _run(32)
        y33_100, r33_100, b33_100 = _run(33, append_clock=100)
        y33_200, r33_200, b33_200 = _run(33, append_clock=200)
        assert b26 == b32 == b33_100 == b33_200 == 12
        assert y26 == y32 == y33_100 == y33_200 == pytest.approx(4.0, abs=1e-6)
        assert r26 == r32 == r33_100 == r33_200 == pytest.approx(4.0, abs=1e-12)

    def test_pass9b_p0_11_ltt_exact_decimal_fwer_and_upward_pvalue(self) -> None:
        """P0 #11: exp(-4) rounds strictly UP above exact exp(-4); delta below exp(-4) rejects."""
        # 16 sequential sessions with block_size=1, embargo_gap=1 => 8 retained singleton blocks
        # at even indices 0, 2, ..., 14 with alternating losses [0.125, 0.375]*4 => exact log_p=-4.
        scores = np.ones(16, dtype=np.float64)
        errors = np.zeros(16, dtype=np.float64)
        errors[0::2] = np.array([0.125, 0.375] * 4, dtype=np.float64)
        sess = np.arange(16, dtype=np.int64)
        delta_below = 0.018315638888734175  # 1 ULP below nearest binary64 to exp(-4)
        delta_nearest_below = 0.01831563888873418  # still strictly < mathematical exp(-4)
        delta_ceil = math.nextafter(0.01831563888873418, 1.0)  # strictly > mathematical exp(-4)

        for rmode in ("marginal", "selective"):
            for fwer in ("holm", "bonferroni", "fixed_sequence"):
                cal_rej = LTTCalibrator(
                    alpha=0.75,
                    delta=delta_below,
                    block_size=1,
                    embargo_gap=1,
                    max_horizon_sessions=1,
                    bound_method="hoeffding",
                    fwer_method=fwer,
                    risk_mode=rmode,
                    max_block_rows=1,
                    independence_assumption_attestation="PASS9B_P0_11",
                )
                res_rej = cal_rej.calibrate(
                    scores, errors, [0.5], session_ids=sess, effective_horizon_sessions=1
                )
                assert res_rej.feasible is False
                assert float(res_rej.adjusted_p_values[0]) == delta_ceil
                assert float(res_rej.adjusted_p_values[0]) > delta_nearest_below

                cal_nb = LTTCalibrator(
                    alpha=0.75,
                    delta=delta_nearest_below,
                    block_size=1,
                    embargo_gap=1,
                    max_horizon_sessions=1,
                    bound_method="hoeffding",
                    fwer_method=fwer,
                    risk_mode=rmode,
                    max_block_rows=1,
                    independence_assumption_attestation="PASS9B_P0_11",
                )
                res_nb = cal_nb.calibrate(
                    scores, errors, [0.5], session_ids=sess, effective_horizon_sessions=1
                )
                assert res_nb.feasible is False

                cal_ok = LTTCalibrator(
                    alpha=0.75,
                    delta=delta_ceil,
                    block_size=1,
                    embargo_gap=1,
                    max_horizon_sessions=1,
                    bound_method="hoeffding",
                    fwer_method=fwer,
                    risk_mode=rmode,
                    max_block_rows=1,
                    independence_assumption_attestation="PASS9B_P0_11",
                )
                res_ok = cal_ok.calibrate(
                    scores, errors, [0.5], session_ids=sess, effective_horizon_sessions=1
                )
                assert res_ok.feasible is True
                assert float(res_ok.adjusted_p_values[0]) <= delta_ceil

    def test_pass9b_p0_6_bootstrap_and_white_rc_and_dsr_eo_and_ltt_cov(self) -> None:
        """P0-6 residual, New P0-6 (White RC), New P0-7 (DSR-EO), New P0-8 (LTT min_cov_lcb)."""
        dbl_max = sys.float_info.max

        # 1) P0-6 residual: 101-obs skewed witness & 5-obs 4-pos/1-neg symmetric witness
        r_101 = np.array([1.0] * 50 + [17.0 / 16.0] * 51, dtype=np.float64)[:, None]
        res_101 = dsr_dependent_bootstrap(r_101, block_length=50.5, n_bootstrap=10_000, seed=7)
        assert res_101.certification_valid is False

        r_5 = np.array([1.0, 1.0, 1.0, 1.0, -1.0], dtype=np.float64)[:, None]
        res_5 = dsr_dependent_bootstrap(r_5, block_length=1.0, n_bootstrap=10_000, seed=7)
        assert res_5.certification_valid is False
        # Constant-positive resamples occur with prob (4/5)^5 = 0.32768 -> p_value MUST be >> 0.05!
        assert res_5.p_value > 0.25

        # Genuine well-posed 260-obs two-sided null (studentized) passes certification_valid=True
        rng_null = np.random.default_rng(99)
        r_ok = rng_null.normal(0.0, 0.01, size=(260, 2))
        res_ok = dsr_dependent_bootstrap(
            r_ok, block_length=5.0, n_bootstrap=10_000, seed=11, studentized=True
        )
        assert res_ok.certification_valid is True and res_ok.is_asymptotic_only is True

        # 2) New P0-6: White's Reality Check on [-DBL_MAX/2]*4 -> stat=-DBL_MAX, p_value=1.0
        wrc_m = white_rc_test(
            np.full((4, 1), -0.5 * dbl_max, dtype=np.float64),
            block_length=1.0,
            n_bootstrap=2000,
            seed=17,
        )
        assert float(wrc_m.model_stats[0]) == -dbl_max
        assert float(wrc_m.statistic) == -dbl_max
        assert wrc_m.p_value == 1.0

        # 3) New P0-7: Exact DSR-EO preserves 2^-54 continuous mass on 0.5 + nextafter(0.5, 0)
        eo_res = dsr_eo(
            0.0,
            n_trials=1 << 52,
            discrete_atoms=[(-1.0, 0.5), (-2.0, math.nextafter(0.5, 0.0))],
        )
        assert eo_res.p_value == pytest.approx(0.1175030974, rel=1e-6, abs=0.0)
        assert eo_res.p_value > 0.1

        # 4) New P0-8: Positive min_coverage_lcb=2^-60 MUST NOT vanish to log_p=-inf!
        scores_c = np.zeros(16, dtype=np.float64)
        scores_c[0] = 1.0
        errors_c = np.full(16, 0.25, dtype=np.float64)
        sess_c = np.arange(16, dtype=np.int64)
        cal_cov = LTTCalibrator(
            alpha=0.75,
            delta=0.05,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            max_block_rows=1,
            min_coverage_lcb=math.ldexp(1.0, -60),
            independence_assumption_attestation="PASS9B_P0_8",
        )
        res_cov = cal_cov.calibrate(
            scores_c, errors_c, [0.5], session_ids=sess_c, effective_horizon_sessions=1
        )
        assert res_cov.feasible is False
        assert float(res_cov.raw_p_values[0]) == pytest.approx(math.exp(-0.25), rel=1e-5)

    def test_pass9b_p0_2_and_p0_5_cross_sectional_ring_safety(self) -> None:
        """P0 #2 (exact int session ordinals + INT64_MAX cutoff) & New P0-5 (cross-market UID)."""
        ring = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        s_big = (1 << 53) + 3
        with pytest.raises((TypeError, ValueError)):
            ring.push_session(
                session_idx=float(10),  # type: ignore[arg-type]
                states=torch.zeros(1, 2),
                asset_uid=torch.tensor([7], dtype=torch.int64),
                market_id=torch.tensor([1], dtype=torch.int64),
                instrument_type=torch.tensor([1], dtype=torch.int64),
                avail_ts_ns=torch.tensor([10], dtype=torch.int64),
            )

        ring.push_session(
            session_idx=s_big,
            states=torch.ones(1, 2),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([10], dtype=torch.int64),
        )
        cpu = torch.device("cpu")
        # Float current_session_idx (rounds 2^53+3 -> 2^53+4!) MUST raise!
        with pytest.raises((TypeError, ValueError)):
            ring.gather_for_partition(
                current_session_idx=float(s_big),  # type: ignore[arg-type]
                market_id=1,
                instrument_type=1,
                decision_ts_ns_max=20,
                device=cpu,
            )
        # INT64_MAX cutoff MUST raise!
        with pytest.raises(ValueError, match="clock"):
            ring.gather_for_partition(
                current_session_idx=s_big + 1,
                market_id=1,
                instrument_type=1,
                decision_ts_ns_max=(1 << 63) - 1,
                device=cpu,
            )
        # Exact int current_session_idx = s_big MUST NOT leak current session as lag 1!
        g_cur = ring.gather_for_partition(
            current_session_idx=s_big,
            market_id=1,
            instrument_type=1,
            decision_ts_ns_max=20,
            device=cpu,
        )
        assert g_cur is None

        # New P0-5: UID 7 epoch 2 in market B MUST NOT suppress UID 7 epoch 1 in market A!
        ring2 = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        ring2.push_session(
            session_idx=1,
            states=torch.tensor([[11.0, 22.0], [33.0, 44.0]], dtype=torch.float32),
            asset_uid=torch.tensor([7, 7], dtype=torch.int64),
            market_id=torch.tensor([1, 2], dtype=torch.int64),
            instrument_type=torch.tensor([1, 1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([10, 20], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1, 2], dtype=torch.int64),
        )
        bundle_a = ring2.gather_for_partition(
            current_session_idx=2,
            market_id=1,
            instrument_type=1,
            decision_ts_ns_max=20,
            device=cpu,
        )
        assert bundle_a is not None
        assert bundle_a["states"].shape[0] == 1
        assert int(bundle_a["asset_uid"][0].item()) == 7
        assert float(bundle_a["states"][0, 0].item()) == 11.0

    def test_pass9b_p1_and_p2_numeric_and_stats_closures(self) -> None:
        """All Pass 9B P1 & P2 numerics/stats witnesses."""
        dbl_max = sys.float_info.max
        q_min = math.ldexp(1.0, -1074)
        x60 = math.ldexp(1.0, -60)

        # P1 #12: SR binary64 midpoint display -> nextafter(1, +inf)
        sr_seq = np.array([2.0] + [0.5] * 4096 + [math.ldexp(1.0, -54), 1.0], dtype=np.float64)
        sr_res = shiryaev_roberts_e_detector(sr_seq[:, None], weights=[1.0], a_min=100.0)
        js_sr = np.asarray(sr_res["joint_statistic"], dtype=np.float64)
        assert float(js_sr[-1]) == math.nextafter(1.0, math.inf)

        # P1 #17: Welford merge [0] + [2^512] -> 2^1023 (no overflow)
        big512 = math.ldexp(1.0, 512)
        w1, w2 = WelfordOnlineStats(), WelfordOnlineStats()
        w1.update(0.0)
        w2.update(big512)
        w1.merge(w2)
        assert w1.variance(ddof=1) == pytest.approx(math.ldexp(1.0, 1023), rel=1e-14)
        c1, c2 = WelfordOnlineCovariance(dim=2), WelfordOnlineCovariance(dim=2)
        c1.update(np.array([0.0, 0.0], dtype=np.float64))
        c2.update(np.array([big512, big512], dtype=np.float64))
        c1.merge(c2)
        assert np.allclose(
            c1.covariance(ddof=1), np.full((2, 2), math.ldexp(1.0, 1023)), rtol=1e-14
        )

        # P1 #20: FZ0 zero loss with subnormal p_tail=q -> exact 0.0 (no 0/0 NaN)
        fz0 = fz0_loss(0.0, 0.0, 0.0, p_tail=q_min, l_min=0.0)
        assert fz0.mean_loss == 0.0

        # P1 #21: CRPS [-M, M] at y=M, p_ruin=0 -> M/2 (no endpoint overflow)
        crps_m = crps_mix_with_ruin(
            dbl_max,
            np.array([-dbl_max, dbl_max], dtype=np.float64),
            tau_grid=[0.25, 0.75],
            p_ruin=0.0,
            ruin_recovery_factor=dbl_max,
        )
        assert math.isfinite(float(crps_m))
        assert float(crps_m) == pytest.approx(0.5 * dbl_max, rel=1e-14)

        # P1 #22: Discrete ES [-M, -M, 2^-60, M], p_tail=0.75 -> 2^-60 / 3
        _, es_c = acerbi_tasche_es(
            np.array([-dbl_max, -dbl_max, x60, dbl_max], dtype=np.float64), p_tail=0.75
        )
        assert es_c == pytest.approx(x60 / 3.0, rel=1e-14, abs=0.0)

        # P1 Politis-Romano variance on [M, -M] -> +inf (NEVER 0.0!)
        v_pr = politis_romano_variance(
            np.array([[dbl_max], [-dbl_max]], dtype=np.float64), block_length=1.0
        )
        assert math.isinf(float(v_pr[0])) and float(v_pr[0]) > 0.0

        # P1 Euler attribution on (M,-M), (x,-x), (-M,M), p_tail=0.5 -> (+x/3, -x/3)
        rc_e, var_e, es_e = euler_cvar_attribution(
            np.array([[dbl_max, -dbl_max], [x60, -x60], [-dbl_max, dbl_max]], dtype=np.float64),
            p_tail=0.5,
        )
        assert var_e == 0.0 and es_e == 0.0
        assert float(rc_e[0]) == pytest.approx(x60 / 3.0, rel=1e-14, abs=0.0)
        assert float(rc_e[1]) == pytest.approx(-x60 / 3.0, rel=1e-14, abs=0.0)

        # P1 Purged scaler SD fallback [-M, 0*9] -> scale = 0.3*M, z(-M) ≈ -1.91890
        sc_sd = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=1,
            min_active_samples=10,
        )
        x_sd = np.array([[-dbl_max]] + [[0.0]] * 9 + [[0.0]] * 3, dtype=np.float64)
        sc_sd.fit(x_sd, np.arange(13, dtype=np.int64), val_start_session=12)
        assert sc_sd.scale_ is not None
        assert float(sc_sd.scale_[0]) == pytest.approx(0.3 * dbl_max, rel=1e-12)
        z_out = float(sc_sd.transform(np.array([[-dbl_max]], dtype=np.float64))[0, 0])
        assert z_out == pytest.approx(math.asinh(-1.0 / 0.3), rel=1e-6)

        # P1 Clopper-Pearson at (0, 1074, delta=q) -> exact 0.5!
        cp_half = clopper_pearson_ucb(0, 1074, delta=q_min)
        assert cp_half == pytest.approx(0.5, rel=1e-14)

        # P1 Public ACF & HAC scale invariance at 2^-600 * [1, -1, 1, -1]
        r_tiny = math.ldexp(1.0, -600) * np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        acf1 = sample_autocorrelations_fp64(r_tiny, max_lag=1)
        assert float(acf1[0]) == pytest.approx(-0.75, rel=1e-12)
        hac0 = sharpe_hac_se(r_tiny, lags=0)
        assert hac0 == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)

        # P1 Single-trial DSR-LS at 2^-60 -> z=1, p=0.15865525...
        dls = dsr_ls(observed_sr=x60, n_trials=1, sr_std=x60, n_obs=100)
        assert dls.p_value == pytest.approx(0.15865525393145707, rel=1e-8)
        assert dls.dsr_ls == pytest.approx(1.0 - 0.15865525393145707, rel=1e-8)

        # P1 Scaler health catches pre-clip saturation even when clip_limit=7 < 8!
        sc_sat = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=1,
            min_active_samples=20,
            clip_limit=7.0,
        )
        x_fit_sat = np.array(([-1.0, 1.0] * 10) + [0.0, 0.0, 0.0], dtype=np.float64)[:, None]
        sc_sat.fit(x_fit_sat, np.arange(23, dtype=np.int64), val_start_session=22)
        x_era = np.array(([-1.0] * 49) + ([1.0] * 49) + [1e8, 1e8], dtype=np.float64)[:, None]
        health = sc_sat.audit_transform_health(x_era, era_ids=np.zeros(100, dtype=np.int64))
        assert health.saturation_rate_ge_8 == pytest.approx(0.02, rel=1e-9)
        assert health.per_era_max_channel_saturation_ge_8[0] == pytest.approx(0.02, rel=1e-9)
        assert health.gate_qm3_passed is False

        # P2 #19: tol=0.0 rejects actual=q vs reference=0 even with scale_ref=DBL_MAX!
        with pytest.raises(AssertionError, match="FP64 parity FAILED"):
            assert_fp64_parity(
                np.array([q_min], dtype=np.float64),
                np.array([0.0], dtype=np.float64),
                scale_ref=np.array([dbl_max], dtype=np.float64),
                tol=0.0,
                label="pass9b_p2_19_zero_tol",
            )

        # P2 #2: RCPS 2-threshold Bonferroni at delta=q publishes finite log_delta_effective
        # and strictly positive exact Decimal delta!
        rcps_q = RCPSCalibrator(
            alpha=0.8,
            delta=q_min,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="empirical_bernstein",
            multiplicity_method="bonferroni",
            independence_assumption_attestation="PASS9B_P2_2",
        )
        err_q = np.full(6000, 0.1, dtype=np.float64)
        err_q[0] = 0.100001
        res_q = rcps_q.calibrate(
            np.ones(6000, dtype=np.float64),
            err_q,
            [0.2, 0.5],
            session_ids=np.arange(6000, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res_q.feasible is True
        assert res_q.log_delta_effective == pytest.approx(
            math.log(q_min) - math.log(2.0), rel=1e-12
        )
        assert res_q.delta_effective_exact > 0
        assert res_q.delta_effective_underflowed is True

    def test_pass9b_p1_temporal_and_cross_sectional_kernels(self) -> None:
        """Pass 9B P1 kernel closures: anchor > 1e30, intra-tile cancellation, active V overflow,
        FP64 routing dot, Branch B local-window exclusion, and sub-quadratic 16,385-asset panel."""
        # 1) P1 Initial anchor beats finite 2^104 > 1e30!
        mod_anc = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=1,
            beam_width=1,
            dense_threshold=1,
            use_init_anchor=True,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_anc.parameters():
                p.zero_()
            mod_anc.w_q.weight.fill_(1.0)
            mod_anc.w_k_cmp.weight.fill_(1.0)
            x_anc = torch.tensor(
                [[[0.0], [0.0], [float(1 << 52)], [float(1 << 52)]]], dtype=torch.float32
            )
            ts_anc = torch.arange(4, dtype=torch.int64).unsqueeze(0)
            _, tr_anc = mod_anc(
                x_anc,
                ts_avail_ns=ts_anc,
                decision_ts_ns=ts_anc,
                force_sparse=True,
                return_trace=True,
            )
        assert tr_anc.selected_blocks is not None
        assert int(tr_anc.selected_blocks[0, 0, 3, 0].item()) == 0

        # 2) P1 Intra-tile cancellation [2^60, 1, -2^60] at block_n=2 returns 1/3 (NOT 0.0)!
        big60 = float(1 << 60)
        q_it = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
        k_it = torch.zeros(1, 1, 3, 1, dtype=torch.float32)
        v_it = torch.tensor([[[[big60], [1.0], [-big60]]]], dtype=torch.float32)
        m_it = torch.ones(1, 1, 1, 3, dtype=torch.bool)
        o_d2 = tiled_fp32_fp64_softmax_twosum_attn(q_it, k_it, v_it, m_it, block_n=2)
        o_g2 = tiled_fp32_fp64_softmax_twosum_gathered_attn(
            q_it, k_it.unsqueeze(-3), v_it.unsqueeze(-3), m_it, block_n=2
        )
        assert float(o_d2[0, 0, 0, 0].item()) == pytest.approx(1.0 / 3.0, rel=1e-6, abs=0.0)
        assert float(o_g2[0, 0, 0, 0].item()) == pytest.approx(1.0 / 3.0, rel=1e-6, abs=0.0)

        # 3) P1 Active value overflow [FLT_MAX, 0], W_v=2, W_out=1 -> finite FLT_MAX!
        flt_max = float(torch.finfo(torch.float32).max)
        mod_ov = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_ov.parameters():
                p.zero_()
            mod_ov.w_v.weight.fill_(2.0)
            mod_ov.w_out.weight.fill_(1.0)
            x_ov = torch.tensor([[[flt_max], [0.0]]], dtype=torch.float32)
            ts_ov = torch.tensor([[10, 20]], dtype=torch.int64)
            y_ov = mod_ov(x_ov, ts_avail_ns=ts_ov, decision_ts_ns=ts_ov, force_dense=True)
            r_ov = temporal_ssa_fp64_reference(
                mod_ov, x_ov, ts_avail_ns=ts_ov, decision_ts_ns=ts_ov, force_dense=True
            )
        assert math.isfinite(float(y_ov[0, 1, 0].item()))
        assert float(y_ov[0, 1, 0].item()) == pytest.approx(flt_max, rel=1e-5)
        assert float(r_ov[0, 1, 0].item()) == pytest.approx(flt_max, rel=1e-12)

        # 4) P1 Sparse routing dot at 2^64 does NOT drop only eligible leaf to -1!
        mod_r64 = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=1,
            beam_width=1,
            dense_threshold=1,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_r64.parameters():
                p.zero_()
            mod_r64.w_q.weight.fill_(1.0)
            mod_r64.w_k_cmp.weight.fill_(1.0)
            c64 = float(1 << 64)
            x_r64 = torch.tensor([[[c64], [c64]]], dtype=torch.float32)
            ts_r64 = torch.tensor([[10, 20]], dtype=torch.int64)
            _, tr_r64 = mod_r64(
                x_r64,
                ts_avail_ns=ts_r64,
                decision_ts_ns=ts_r64,
                force_sparse=True,
                return_trace=True,
            )
        assert tr_r64.selected_blocks is not None
        assert int(tr_r64.selected_blocks[0, 0, 1, 0].item()) == 0

        # 5) P1 Branch B excludes leaf [2, 3] covered by Branch C window=2 at q=3!
        mod_win = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=2,
            window_size=2,
            beam_width=2,
            dense_threshold=1,
            use_init_anchor=True,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_win.parameters():
                p.zero_()
            mod_win.w_q.weight.fill_(1.0)
            mod_win.w_k_cmp.weight.fill_(1.0)
            x_win = torch.ones(1, 4, 1, dtype=torch.float32)
            ts_win = torch.arange(4, dtype=torch.int64).unsqueeze(0)
            _, tr_win = mod_win(
                x_win,
                ts_avail_ns=ts_win,
                decision_ts_ns=ts_win,
                force_sparse=True,
                return_trace=True,
            )
        assert tr_win.selected_blocks is not None
        sel_q3 = tr_win.selected_blocks[0, 0, 3].tolist()
        assert sel_q3[0] == 0 and 1 not in sel_q3

        # 6) P1 Sub-quadratic 16,385 distinct decision clocks + multilevel radix-8 lead tree!
        n_q = 16_385
        cs_sq = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            block_size=64,
            n_select_blocks=1,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            x_sq = torch.randn(n_q, 4, dtype=torch.float32)
            uid_sq = torch.arange(1, n_q + 1, dtype=torch.int64)
            mkt_sq = torch.ones(n_q, dtype=torch.int64)
            inst_sq = torch.ones(n_q, dtype=torch.int64)
            ts_av = torch.full((n_q,), 10, dtype=torch.int64)
            ts_dec = torch.arange(100, 100 + n_q, dtype=torch.int64)
            t0 = time.perf_counter()
            y_sq = cs_sq(
                x_sq,
                asset_uid=uid_sq,
                market_id=mkt_sq,
                instrument_type=inst_sq,
                ts_avail_ns=ts_av,
                decision_ts_ns=ts_dec,
            )
            dt_sq = time.perf_counter() - t0
        assert y_sq.shape == (n_q, 4) and torch.isfinite(y_sq).all()
        assert dt_sq < 25.0, (
            f"16,385 distinct-clock forward took {dt_sq:.2f}s (expected sub-quadratic!)"
        )

        # Also verify multilevel radix-8 lead routing on m_lead = 16,385 lagged leaders!
        with torch.no_grad():
            ring_big = CausalLeadLagRingBuffer(lags=(1,), max_history=2)
            lead_h = torch.zeros(n_q, 4, dtype=torch.float32)
            lead_h[12345, 0] = 10.0
            ring_big.push_session(
                session_idx=1,
                states=lead_h,
                asset_uid=torch.arange(1, n_q + 1, dtype=torch.int64),
                market_id=torch.ones(n_q, dtype=torch.int64),
                instrument_type=torch.ones(n_q, dtype=torch.int64),
                avail_ts_ns=torch.full((n_q,), 10, dtype=torch.int64),
            )
            bundle_big = ring_big.gather_for_partition(
                current_session_idx=2,
                market_id=1,
                instrument_type=1,
                decision_ts_ns_max=100,
                device=torch.device("cpu"),
            )
            assert bundle_big is not None
            x_q1 = torch.ones(1, 4, dtype=torch.float32)
            q_h1 = cs_sq.w_q(x_q1).view(1, 1, 4)
            o_lead, _ = cs_sq._branch_b_lead_attention(
                x_q1,
                q_h1,
                torch.tensor([999_999], dtype=torch.int64),
                torch.tensor([100], dtype=torch.int64),
                bundle_big,
            )
        assert o_lead.shape == (1, 4) and torch.isfinite(o_lead).all()

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.integers(min_value=-700, max_value=400),
    )
    def test_prop_pass9b_acf_and_hac_strict_unit_invariance(self, scale_exp: int) -> None:
        """#1694 property: Lag-1 ACF & lag-0 Sharpe HAC SE are unit-invariant over 2^[-700..400]."""
        r = math.ldexp(1.0, scale_exp) * np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)
        acf = sample_autocorrelations_fp64(r, max_lag=1)
        assert float(acf[0]) == pytest.approx(-0.75, rel=1e-12)
        assert sharpe_hac_se(r, lags=0) == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        n_trials_exp=st.integers(min_value=1, max_value=52),
    )
    def test_prop_pass9b_dsr_eo_exact_continuous_mass_preservation(self, n_trials_exp: int) -> None:
        """#1694 property: Exact rational atom sum preserves 2^-54 continuous mass for all M."""
        m_trials = 1 << n_trials_exp
        res = dsr_eo(
            0.0,
            n_trials=m_trials,
            discrete_atoms=[(-1.0, 0.5), (-2.0, math.nextafter(0.5, 0.0))],
        )
        p1 = math.ldexp(1.0, -55)
        expected_p = -math.expm1(float(m_trials) * math.log1p(-p1))
        assert res.p_value == pytest.approx(expected_p, rel=1e-6, abs=0.0)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        exp_k=st.integers(min_value=200, max_value=512),
    )
    def test_prop_pass9b_welford_merge_never_overflows_on_finite_variance(self, exp_k: int) -> None:
        """#1694 property: Merging [0] and [2^k] matches exact variance 2^(2k-1) for k<=512."""
        val = math.ldexp(1.0, exp_k)
        w_a, w_b = WelfordOnlineStats(), WelfordOnlineStats()
        w_a.update(0.0)
        w_b.update(val)
        w_a.merge(w_b)
        assert float(w_a.variance(ddof=1)) == pytest.approx(
            math.ldexp(1.0, 2 * exp_k - 1), rel=1e-13, abs=0.0
        )


class TestPass10BSSAClosures:
    """Pass 10B-SSA exhaustive closure verification (9 P0 + 8 P1 + 6 P2 + #1694 properties)."""

    def test_pass10b_p0_1_and_p0_2_and_p1_1_and_p2_5_temporal_causality_and_exactness(
        self,
    ) -> None:
        """P0-1 (no sequence-wide v_g promotion leak), P0-2 (no masked-key blk_vmax leak),
        P1-1 (Branch A w_v_cmp overflow), and P2-5 (3-tier cancellation exactness)."""
        flt_max = float(torch.finfo(torch.float32).max)

        # P0-1: Future FLT_MAX MUST cause literal 0.000e+00 drift at t=0 (dense & sparse)!
        mod1 = TemporalSSA(
            d_model=4,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod1.parameters():
                p.zero_()
            mod1.w_out.weight.copy_(torch.eye(4))
            mod1.w_v.weight[1] = torch.tensor([1.0, 2.0, 1.0, 1.0])
            x0 = [float(1 << 30), 0.0, 100.0, -float(1 << 30)]
            xa = torch.tensor([[x0, [0.0, 0.0, 0.0, 0.0]]], dtype=torch.float32)
            xb = torch.tensor([[x0, [0.0, flt_max, 0.0, 0.0]]], dtype=torch.float32)
            ts = torch.tensor([[10, 20]], dtype=torch.int64)
            oa = mod1(xa, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True)
            ob = mod1(xb, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True)
            o_pre = mod1(
                xa[:, :1, :], ts_avail_ns=ts[:, :1], decision_ts_ns=ts[:, :1], force_dense=True
            )
        assert float((oa[0, 0] - ob[0, 0]).abs().max().item()) == 0.0
        assert float((oa[0, 0] - o_pre[0, 0]).abs().max().item()) == 0.0
        assert float(oa[0, 0, 1].item()) == 100.0

        # P0-2: Masked future key x[8]=1e30 MUST cause literal 0.000e+00 drift at t=7!
        with torch.no_grad():
            f0 = float(torch.tensor(3.75e9, dtype=torch.float32).item())
            f0_i = torch.tensor(f0, dtype=torch.float32).view(torch.int32).item()
            if f0_i & 1:
                f0 = float(torch.tensor(f0_i + 1, dtype=torch.int32).view(torch.float32).item())
            f1 = float(
                torch.tensor(
                    torch.tensor(f0, dtype=torch.float32).view(torch.int32).item() + 1,
                    dtype=torch.int32,
                )
                .view(torch.float32)
                .item()
            )
            c1, c2, big55 = 4.0 * f0, 2.0 * (f1 - f0), float(1 << 55)
            mod2 = TemporalSSA(
                d_model=1,
                n_heads=1,
                n_kv_heads=1,
                block_size=2,
                top_k_blocks=1,
                window_size=8,
                dense_threshold=16,
                enabled=True,
            )
            for p in mod2.parameters():
                p.zero_()
            mod2.w_v.weight.fill_(1.0)
            mod2.w_out.weight.fill_(1.0)
            xa2 = torch.tensor(
                [[[big55], [1.0], [-big55], [c1], [c2], [c1], [c2], [0.0], [0.0]]],
                dtype=torch.float32,
            )
            xb2 = torch.tensor(
                [[[big55], [1.0], [-big55], [c1], [c2], [c1], [c2], [0.0], [1e30]]],
                dtype=torch.float32,
            )
            ts2 = torch.arange(9, dtype=torch.int64).unsqueeze(0)
            oa2 = mod2(xa2, ts_avail_ns=ts2, decision_ts_ns=ts2, force_dense=True)
            ob2 = mod2(xb2, ts_avail_ns=ts2, decision_ts_ns=ts2, force_dense=True)
            op2 = mod2(
                xa2[:, :8, :], ts_avail_ns=ts2[:, :8], decision_ts_ns=ts2[:, :8], force_dense=True
            )
            assert float((oa2[0, 7] - ob2[0, 7]).abs().max().item()) == 0.0
            assert float((oa2[0, 7] - op2[0, 7]).abs().max().item()) == 0.0

            # Also directly verify gathered kernel masked-key invariance!
            q_g = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
            k_g = torch.zeros(1, 1, 1, 9, 1, dtype=torch.float32)
            m_g = torch.tensor([[[[True] * 8 + [False]]]], dtype=torch.bool)
            og_a = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_g, k_g, xa2.view(1, 1, 1, 9, 1), m_g, block_n=64
            )
            og_b = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q_g, k_g, xb2.view(1, 1, 1, 9, 1), m_g, block_n=64
            )
            assert float((og_a - og_b).abs().max().item()) == 0.0

        # P1-1 (TemporalSSA Branch A w_v_cmp overflow): returns finite 1.7014117e+38 matching FP64!
        mod_ba = TemporalSSA(
            d_model=1,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=1,
            dense_threshold=1,
            g_cmp_floor=1.0,
            use_init_anchor=False,
            enabled=True,
        )
        with torch.no_grad():
            for p in mod_ba.parameters():
                p.zero_()
            mod_ba.w_v_cmp.weight.fill_(2.0)
            mod_ba.w_out.weight.fill_(1.0)
            x_ba = torch.tensor([[[flt_max], [0.0], [0.0], [0.0]]], dtype=torch.float32)
            ts_ba = torch.arange(4, dtype=torch.int64).unsqueeze(0)
            y_ba, tr_ba = mod_ba(
                x_ba, ts_avail_ns=ts_ba, decision_ts_ns=ts_ba, force_sparse=True, return_trace=True
            )
            r_ba = temporal_ssa_fp64_reference(
                mod_ba,
                x_ba,
                ts_avail_ns=ts_ba,
                decision_ts_ns=ts_ba,
                force_sparse=True,
                fixed_trace=tr_ba,
            )
        assert math.isfinite(float(y_ba[0, 3, 0].item()))
        assert float(y_ba[0, 3, 0].item()) == pytest.approx(float(r_ba[0, 3, 0].item()), rel=1e-6)

        # P2-5: 3-tier FP32-representable cancellation [2^110, 2^55, 1, -2^110, -2^55] -> 0.2!
        v3 = torch.tensor(
            [[[[float(1 << 110)], [float(1 << 55)], [1.0], [-float(1 << 110)], [-float(1 << 55)]]]],
            dtype=torch.float32,
        )
        q3 = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
        k3 = torch.zeros(1, 1, 5, 1, dtype=torch.float32)
        m3 = torch.ones(1, 1, 1, 5, dtype=torch.bool)
        for bn in (1, 2, 64):
            od3 = tiled_fp32_fp64_softmax_twosum_attn(q3, k3, v3, m3, block_n=bn)
            og3 = tiled_fp32_fp64_softmax_twosum_gathered_attn(
                q3, k3.unsqueeze(-3), v3.unsqueeze(-3), m3, block_n=bn
            )
            assert float(od3[0, 0, 0, 0].item()) == pytest.approx(0.2, rel=1e-6, abs=0.0)
            assert float(og3[0, 0, 0, 0].item()) == pytest.approx(0.2, rel=1e-6, abs=0.0)

    def test_pass10b_p0_3_p0_4_p1_1_p1_2_cross_sectional_isolation_and_numerics(self) -> None:
        """P0-3 (FM-8 partition-scoped bounds), P0-4 (mark_delisted strict UID/ts),
        P1-1 (CS-SSA w_v overflow), P1-2 (vector_norm 2^70 overflow)."""
        cpu = torch.device("cpu")

        # P0-3: Adding Market B (uid=7, ep=1, avail=10) MUST NOT cause mark_delisted([7], 20)
        # to suppress Market A (uid=7, ep=1, avail=50)!
        r_ctrl = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        r_ctrl.push_session(
            session_idx=1,
            states=torch.tensor([[11.0, 22.0]]),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        r_ctrl.mark_delisted([7], delisted_ts_ns=20)
        b_ctrl = r_ctrl.gather_for_partition(
            market_id=1, instrument_type=1, current_session_idx=2, decision_ts_ns_max=60, device=cpu
        )

        r_atk = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        r_atk.push_session(
            session_idx=1,
            states=torch.tensor([[11.0, 22.0], [99.0, 88.0]]),
            asset_uid=torch.tensor([7, 7], dtype=torch.int64),
            market_id=torch.tensor([1, 2], dtype=torch.int64),
            instrument_type=torch.tensor([1, 1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50, 10], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1, 1], dtype=torch.int64),
        )
        r_atk.mark_delisted([7], delisted_ts_ns=20)
        b_atk = r_atk.gather_for_partition(
            market_id=1, instrument_type=1, current_session_idx=2, decision_ts_ns_max=60, device=cpu
        )
        assert b_ctrl is not None and b_atk is not None
        assert b_ctrl["states"].tolist() == [[11.0, 22.0]]
        assert b_atk["states"].tolist() == [[11.0, 22.0]]

        # P0-4: mark_delisted rejects float UIDs and INT64_MIN (NaT) / INT64_MAX timestamps!
        r_v = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        with pytest.raises(ValueError, match="clock"):
            r_v.mark_delisted([7], delisted_ts_ns=-(1 << 63), listing_epoch_id=1)
        with pytest.raises(ValueError, match="clock"):
            r_v.mark_delisted([7], delisted_ts_ns=(1 << 63) - 1, listing_epoch_id=1)
        with pytest.raises((TypeError, ValueError)):
            r_v.mark_delisted([float((1 << 53) + 3)], delisted_ts_ns=20)  # type: ignore[list-item]

        # P1-1 (CrossSectionalSSA w_v overflow): [FLT_MAX, 0], W_v=2 -> finite [FLT_MAX, FLT_MAX]!
        flt_max = float(torch.finfo(torch.float32).max)
        cs_ov = CrossSectionalSSA(
            d_model=1,
            n_heads=1,
            d_idx=1,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            for p in cs_ov.parameters():
                p.zero_()
            cs_ov.w_v.weight.fill_(2.0)
            cs_ov.w_out.weight.fill_(1.0)
            x_cs_ov = torch.tensor([[flt_max], [0.0]], dtype=torch.float32)
            uids_2 = torch.tensor([1, 2], dtype=torch.int64)
            mkts_2 = torch.ones(2, dtype=torch.int64)
            y_cs_ov = cs_ov(x_cs_ov, asset_uid=uids_2, market_id=mkts_2, instrument_type=mkts_2)
            ref_cs_ov = cross_sectional_ssa_fp64_reference(
                cs_ov, x_cs_ov, asset_uid=uids_2, market_id=mkts_2, instrument_type=mkts_2
            )
        assert torch.isfinite(y_cs_ov).all()
        assert float(y_cs_ov[0, 0].item()) == pytest.approx(flt_max, rel=1e-6)
        assert float(y_cs_ov[1, 0].item()) == pytest.approx(flt_max, rel=1e-6)
        assert float(ref_cs_ov[1, 0].item()) == pytest.approx(flt_max, rel=1e-12)

        # P1-2: Scale 2^70 MUST select identical aligned peer [2] as scale 1.0!
        cs_n = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            cs_n.w_q_idx.weight.copy_(torch.eye(4))
            cs_n.w_k_idx.weight.copy_(torch.eye(4))
            xu = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
            uids3 = torch.tensor([1, 2, 3], dtype=torch.int64)
            mkts3 = torch.ones(3, dtype=torch.int64)
            _, tr_u = cs_n(
                xu, asset_uid=uids3, market_id=mkts3, instrument_type=mkts3, return_trace=True
            )
            _, tr_b = cs_n(
                xu * float(1 << 70),
                asset_uid=uids3,
                market_id=mkts3,
                instrument_type=mkts3,
                return_trace=True,
            )
        assert tr_u.partitions[(1, 1)].peer_indices[0].tolist() == [2]
        assert tr_b.partitions[(1, 1)].peer_indices[0].tolist() == [2]

    def test_pass10b_p0_5_p0_6_p0_7_p2_1_conformal_exact_decimal_and_cp_and_caocrc(self) -> None:
        """P0-5 (exact 80-digit Decimal Hoeffding/EB p-value & bijection), P0-6 (c_min=2^-54
        full-selection blocks), P0-7 (subnormal k>=1 Clopper-Pearson), P2-1 (CA-OCRC NaN/NaT)."""
        from decimal import Decimal, localcontext

        # P0-5: Non-dyadic b=5, err=0.1, alpha=0.7 -> exact_p > 0.027323722447292573!
        delta_below = 0.027323722447292573
        p_rep = hoeffding_pvalue(np.full(5, 0.1), alpha=0.7, upper_bound=1.0)
        assert p_rep > delta_below
        cal5 = LTTCalibrator(
            alpha=0.7,
            delta=delta_below,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            max_block_rows=1,
            independence_assumption_attestation="PASS10B_P0_5",
        )
        res5 = cal5.calibrate(
            np.ones(10),
            np.full(10, 0.1),
            [0.5],
            session_ids=np.arange(10, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res5.feasible is False

        # Verify 0/200 bijection violations across random EB and Hoeffding draws!
        rng_bij = np.random.default_rng(2026)
        for _ in range(200):
            b_n = int(rng_bij.integers(3, 25))
            bm = rng_bij.uniform(0.0, 0.5, size=b_n)
            al = float(rng_bij.uniform(float(np.mean(bm)) + 0.05, 0.99))
            p_eb = empirical_bernstein_pvalue(bm, alpha=al, upper_bound=1.0)
            if 0.0 < p_eb < 1.0:
                assert empirical_bernstein_ucb(bm, delta=p_eb, upper_bound=1.0) <= al
            p_hf = hoeffding_pvalue(bm, alpha=al, upper_bound=1.0)
            if 0.0 < p_hf < 1.0:
                assert hoeffding_ucb(bm, delta=p_hf, upper_bound=1.0) <= al

        # P0-6: 7-of-8 full-selection blocks with c_min = 2^-54 rejects delta 8 ULPs below exact!
        c54 = math.ldexp(1.0, -54)
        scores6 = np.zeros(16, dtype=np.float64)
        scores6[0:14:2] = 1.0
        with localcontext() as ctx:
            ctx.prec = 80
            delta_test6 = math.nextafter(float(Decimal("-12.25").exp()), 1.0)
        cal6 = LTTCalibrator(
            alpha=0.95,
            delta=delta_test6,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            max_block_rows=1,
            min_coverage_lcb=c54,
            independence_assumption_attestation="PASS10B_P0_6",
        )
        res6 = cal6.calibrate(
            scores6,
            np.zeros(16),
            [0.5],
            session_ids=np.arange(16, dtype=np.int64),
            effective_horizon_sessions=1,
        )
        assert res6.feasible is False

        # P0-7: Subnormal Clopper-Pearson for k >= 1 satisfies logsf <= log(delta) & monotonicity!
        q_min = math.ldexp(1.0, -1074)
        for k_c, n_c in [(1, 1074), (5, 2000), (10, 100)]:
            u_q = clopper_pearson_ucb(k_c, n_c, delta=q_min)
            assert float(stats.beta.logsf(u_q, k_c + 1, n_c - k_c)) <= math.log(q_min)
        u_1050 = clopper_pearson_ucb(5, 2000, delta=math.ldexp(1.0, -1050))
        u_1070 = clopper_pearson_ucb(5, 2000, delta=math.ldexp(1.0, -1070))
        u_1074 = clopper_pearson_ucb(5, 2000, delta=q_min)
        assert u_1050 <= u_1070 <= u_1074
        assert u_1074 == pytest.approx(0.320739128544665, rel=1e-9)

        # P2-1: CAOCRCController rejects NaN score and INT64_MIN (NaT) clock watermark!
        ctrl = CAOCRCController(alpha=0.1, exploration_prob=0.1, init_threshold=0.5)
        with pytest.raises(ValueError, match="finite"):
            ctrl.decide(float("nan"), current_ts_ns=10)
        with pytest.raises(ValueError, match="sentinel"):
            ctrl.drain_matured(-(1 << 63))

    def test_pass10b_p0_8_p0_9_p1_3_to_p1_8_p2_2_to_p2_4_stats_and_numerics(self) -> None:
        """P0-8/P2-2 (DSR bootstrap asymptotic/skew/neg-inf), P0-9 (per-col RW/RC/SPA),
        P1-3..P1-8, P2-3 (Welford [-1e308, 1e308]), P2-4 (PurgedScaler asinh overflow & era_ids)."""
        dbl_max = sys.float_info.max
        q_min = math.ldexp(1.0, -1074)
        x60 = math.ldexp(1.0, -60)

        # P0-8: Admitted n=252 extreme-skew null [1]*242 + [-1e-6]*10 MUST NOT certify!
        r_252 = np.array([1.0] * 242 + [-1e-6] * 10, dtype=np.float64)[:, None]
        res_252_u = dsr_dependent_bootstrap(r_252, block_length=1.0, n_bootstrap=10_000, seed=42)
        res_252_s = dsr_dependent_bootstrap(
            r_252, block_length=1.0, n_bootstrap=10_000, seed=42, studentized=True
        )
        assert res_252_u.certification_valid is False and res_252_u.is_asymptotic_only is True
        assert res_252_s.certification_valid is False and res_252_s.is_asymptotic_only is True

        # P2-2: Constant-negative resamples map to -inf (NOT 0.0!) when s_obs < 0!
        r_neg = np.array([-1.0, -1.0, -1.0, -1.0, 1.0], dtype=np.float64)[:, None]
        res_neg = dsr_dependent_bootstrap(r_neg, block_length=1.0, n_bootstrap=2000, seed=7)
        assert res_neg.observed_max_sr < 0.0 and res_neg.p_value < 0.99

        # P0-9: Per-column prescaling across RW, White RC, and Hansen SPA!
        rw_m = romano_wolf_stepm(
            np.full((4, 1), -0.5 * dbl_max, dtype=np.float64),
            block_length=1.0,
            n_bootstrap=2000,
            seed=7,
            studentized=False,
        )
        assert float(rw_m.adjusted_p_values[0]) == 1.0 and bool(rw_m.rejected[0]) is False

        unit = q_min * (0.5 * dbl_max)
        col1 = np.array([0.501 * unit] * 51 + [-0.499 * unit] * 49, dtype=np.float64)
        r_solo = white_rc_test(col1[:, None], block_length=1.0, n_bootstrap=2000, seed=7)
        r_pair = white_rc_test(
            np.column_stack([np.full(100, -0.5 * dbl_max), col1]),
            block_length=1.0,
            n_bootstrap=2000,
            seed=7,
        )
        assert r_pair.p_value == pytest.approx(r_solo.p_value, rel=1e-12)

        r_erase = white_rc_test(
            np.column_stack([np.full(4, -0.5 * dbl_max), np.full(4, 1e-20)]),
            block_length=1.0,
            n_bootstrap=1000,
            seed=7,
        )
        assert r_erase.best_model_idx == 1
        assert r_erase.statistic == pytest.approx(2e-20, rel=1e-12)
        assert r_erase.p_value == pytest.approx(1.0 / 1001.0, rel=1e-12)

        spa_mat = np.array([[0.5 * dbl_max], [0.5 * dbl_max], [0.5 * dbl_max], [-0.5 * dbl_max]])
        spa_ov = hansen_spa_test(
            spa_mat, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        spa_ok = hansen_spa_test(
            spa_mat * 0.1, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        assert spa_ov.p_consistent == pytest.approx(spa_ok.p_consistent, rel=1e-12)

        # P1-3: SR overflow midpoint M_over -> exact +inf!
        seq_ov = np.array(
            [2.0] + [0.5] * 4096 + [0.5 - math.ldexp(1.0, -54), math.ldexp(1.0, 1023)],
            dtype=np.float64,
        )
        sr_ov = shiryaev_roberts_e_detector(seq_ov[:, None], weights=[1.0], a_min=200.0)
        assert math.isinf(float(np.asarray(sr_ov["r_trajectories"])[-1, 0]))
        assert math.isinf(float(np.asarray(sr_ov["joint_statistic"])[-1]))

        # P1-4: FZ0 odd subnormal excesses q -> 1.0, 3*q -> 3.0!
        assert fz0_loss(0.0, 0.0, q_min, p_tail=q_min, l_min=0.0).mean_loss == pytest.approx(
            1.0, rel=1e-14
        )
        assert fz0_loss(0.0, 0.0, 3.0 * q_min, p_tail=q_min, l_min=0.0).mean_loss == pytest.approx(
            3.0, rel=1e-14
        )

        # P1-5: True exact Fraction sums in acerbi_tasche_es & euler_cvar_attribution!
        _, es_ex = acerbi_tasche_es(np.array([-2.0, -2.0, x60, 1.0]), p_tail=0.625)
        assert es_ex == pytest.approx(0.4 * x60, rel=1e-14, abs=0.0)
        comp_ex = np.array([[1.0, x60, 1e10, -1e10], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        rc_ex, _, _ = euler_cvar_attribution(comp_ex, p_tail=0.5)
        assert rc_ex.tolist() == pytest.approx([1.0, x60, 1e10, -1e10], rel=1e-14, abs=0.0)

        # P1-6: lo_2002_sharpe unit invariance at 2^-600 and 2^+600!
        r_lo = np.array([1.0, -1.0, 2.0, 1.0], dtype=np.float64)
        res_lo_1 = lo_2002_sharpe(r_lo, q=4)
        for s_exp in (-600, 600):
            res_lo_s = lo_2002_sharpe(r_lo * math.ldexp(1.0, s_exp), q=4)
            assert res_lo_s.flag == "OK"
            assert res_lo_s.sr_per_period == pytest.approx(res_lo_1.sr_per_period, rel=1e-12)
            assert res_lo_s.sharpe_lo == pytest.approx(res_lo_1.sharpe_lo, rel=1e-12)

        # P1-7: Multi-trial dsr_ls at subnormal sr_std=q returns finite result (no 0-division)!
        res_dls_q = dsr_ls(observed_sr=q_min, n_trials=1000, sr_std=q_min, n_obs=100)
        res_dls_1 = dsr_ls(observed_sr=1.0, n_trials=1000, sr_std=1.0, n_obs=100)
        assert res_dls_q.p_value == pytest.approx(res_dls_1.p_value, rel=1e-12)

        # P1-8: dsr_eo(1e308, n_trials=1, sr_se=1e308, null_mean=-1e308) -> norm.sf(2.0)!
        res_eo_ov = dsr_eo(1e308, n_trials=1, sr_se=1e308, null_mean=-1e308)
        assert res_eo_ov.p_value == pytest.approx(float(stats.norm.sf(2.0)), rel=1e-12)

        # P2-3: WelfordOnlineStats.update_batch([-1e308, 1e308]) -> mean=0.0, var=+inf (no NaN)!
        w_ov = WelfordOnlineStats()
        w_ov.update_batch(np.array([-1e308, 1e308], dtype=np.float64))
        assert w_ov.mean is not None and float(w_ov.mean) == 0.0
        assert math.isinf(float(w_ov.variance(ddof=1)))

        # P2-4: PurgedScalerV15 asinh(M/0.05) = 713.4716 at clip_limit=1000 + checked era_ids!
        sc_p24 = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=1,
            min_active_samples=2,
            clip_limit=1000.0,
        )
        sc_p24.fit(
            np.array([[-0.0337], [0.0337], [0.0], [0.0], [0.0]], dtype=np.float64),
            np.arange(5, dtype=np.int64),
            val_start_session=4,
        )
        sc_p24.center_ = np.array([0.0], dtype=np.float64)
        sc_p24.scale_ = np.array([0.05], dtype=np.float64)
        z_big = float(sc_p24.transform(np.array([[dbl_max]], dtype=np.float64))[0, 0])
        assert z_big == pytest.approx(math.log(2.0) + math.log(dbl_max) - math.log(0.05), rel=1e-12)
        with pytest.raises(TypeError):
            sc_p24.audit_transform_health(
                np.array([[1.0], [2.0]], dtype=np.float64),
                era_ids=np.array([0.5, 1.5], dtype=np.float64),  # type: ignore[arg-type]
            )

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        future_mag=st.sampled_from([0.0, 1e30, float(torch.finfo(torch.float32).max)]),
    )
    def test_prop_pass10b_temporal_prefix_zero_drift_under_future_extremes(
        self, future_mag: float
    ) -> None:
        """#1694 property: Future FLT_MAX/1e30 causes literal 0.000e+00 drift at earlier rows."""
        mod = TemporalSSA(
            d_model=2,
            n_heads=1,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.eye(2))
            mod.w_v.weight.fill_(2.0)
            x_base = torch.tensor([[[10.0, -5.0], [0.0, 0.0]]], dtype=torch.float32)
            x_fut = torch.tensor([[[10.0, -5.0], [future_mag, future_mag]]], dtype=torch.float32)
            ts = torch.tensor([[10, 20]], dtype=torch.int64)
            oa = mod(x_base, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True)
            ob = mod(x_fut, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True)
        assert float((oa[0, 0] - ob[0, 0]).abs().max().item()) == 0.0

    @settings(max_examples=25, derandomize=True, deadline=None, database=None)
    @given(
        k_err=st.integers(min_value=0, max_value=10),
        exp_d=st.integers(min_value=-1074, max_value=-1010),
    )
    def test_prop_pass10b_clopper_pearson_subnormal_conservative(
        self, k_err: int, exp_d: int
    ) -> None:
        """#1694 property: Subnormal Clopper-Pearson ALWAYS satisfies logsf(u) <= log(delta)."""
        d = math.ldexp(1.0, exp_d)
        n_tot = 1000
        u = clopper_pearson_ucb(k_err, n_tot, delta=d)
        assert 0.0 < u <= 1.0
        if k_err == 0:
            assert float(n_tot) * math.log1p(-u) <= math.log(d)
        else:
            assert float(stats.beta.logsf(u, k_err + 1, n_tot - k_err)) <= math.log(d)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.integers(min_value=-600, max_value=600),
    )
    def test_prop_pass10b_lo_2002_sharpe_unit_invariance(self, scale_exp: int) -> None:
        """#1694 property: lo_2002_sharpe is strictly unit-invariant over 2^[-600..600]."""
        r = np.array([1.0, -1.0, 2.0, 1.0], dtype=np.float64)
        base = lo_2002_sharpe(r, q=4)
        scaled = lo_2002_sharpe(r * math.ldexp(1.0, scale_exp), q=4)
        assert scaled.flag == "OK"
        assert scaled.sr_per_period == pytest.approx(base.sr_per_period, rel=1e-12)
        assert scaled.sharpe_lo == pytest.approx(base.sharpe_lo, rel=1e-12)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        mult=st.integers(min_value=1, max_value=15),
    )
    def test_prop_pass10b_fz0_odd_subnormal_exactness(self, mult: int) -> None:
        """#1694 property: fz0_loss(0, 0, mult*q, p_tail=q, l_min=0) == mult exactly."""
        q_min = math.ldexp(1.0, -1074)
        res = fz0_loss(0.0, 0.0, float(mult) * q_min, p_tail=q_min, l_min=0.0)
        assert res.mean_loss == pytest.approx(float(mult), rel=1e-14)


class TestPass11BSSAClosures:
    """Exact Pass 11B-SSA adversarial closure witnesses (4 P0 + 4 P1 + 4 P2) & #1694 properties."""

    def test_pass11b_p0_1_global_delist_fm8_isolation(self) -> None:
        """P0-1: Market B push before unscoped mark_delisted([7]) cannot un-delist Market A."""
        cpu = torch.device("cpu")
        r_ctrl = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        r_ctrl.mark_delisted([7])
        r_ctrl.push_session(
            session_idx=1,
            states=torch.tensor([[11.0, 22.0]], dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        b_ctrl = r_ctrl.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=60,
            device=cpu,
        )

        r_atk = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
        r_atk.push_session(
            session_idx=0,
            states=torch.tensor([[99.0, 88.0]], dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([2], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([10], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        r_atk.mark_delisted([7])
        r_atk.push_session(
            session_idx=1,
            states=torch.tensor([[11.0, 22.0]], dtype=torch.float32),
            asset_uid=torch.tensor([7], dtype=torch.int64),
            market_id=torch.tensor([1], dtype=torch.int64),
            instrument_type=torch.tensor([1], dtype=torch.int64),
            avail_ts_ns=torch.tensor([50], dtype=torch.int64),
            listing_epoch_id=torch.tensor([1], dtype=torch.int64),
        )
        b_atk = r_atk.gather_for_partition(
            market_id=1,
            instrument_type=1,
            current_session_idx=2,
            decision_ts_ns_max=60,
            device=cpu,
        )
        assert b_ctrl is None
        assert b_atk is None

    def test_pass11b_p0_2_exact_decimal_ltt_rcps_non_dyadic(self) -> None:
        """P0-2: Non-dyadic m_rows (3, 5) LTT marginal/selective/cov & RCPS never understate."""
        from decimal import Decimal, localcontext

        s_ids = np.repeat(np.arange(10, dtype=np.int64), 3)
        sc = np.ones(30, dtype=np.float64)
        err = np.zeros(30, dtype=np.float64)
        for blk in (0, 4, 8):
            err[blk * 3] = 1.0
        with localcontext() as ctx:
            ctx.prec = 80
            p_ex = (Decimal(-10) * (Decimal.from_float(0.7) - Decimal(1) / Decimal(5)) ** 2).exp()
        d_lo = float(p_ex)
        while Decimal.from_float(d_lo) >= p_ex:
            d_lo = math.nextafter(d_lo, 0.0)
        for rmode in ("marginal", "selective"):
            cal = LTTCalibrator(
                alpha=0.7,
                delta=d_lo,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="hoeffding",
                fwer_method="holm",
                risk_mode=rmode,
                max_block_rows=3,
                independence_assumption_attestation="P11B_P0_2",
            )
            res = cal.calibrate(sc, err, [0.5], session_ids=s_ids, effective_horizon_sessions=1)
            assert not res.feasible

        # Coverage m_rows=5, 7/8 blocks with 2/5 selected, c_min=0.1
        s5 = np.repeat(np.arange(16, dtype=np.int64), 5)
        sc5 = np.zeros(80, dtype=np.float64)
        err5 = np.zeros(80, dtype=np.float64)
        for blk in range(0, 14, 2):
            sc5[blk * 5 : blk * 5 + 2] = 1.0
        for blk in (0, 4, 8):
            err5[blk * 5] = 0.01
        with localcontext() as ctx:
            ctx.prec = 80
            p_cov_ex = (
                Decimal(-16) * (Decimal(7) / Decimal(20) - Decimal.from_float(0.1)) ** 2
            ).exp()
        d_cov = float(p_cov_ex)
        while Decimal.from_float(d_cov) >= p_cov_ex:
            d_cov = math.nextafter(d_cov, 0.0)
        cal_c = LTTCalibrator(
            alpha=0.95,
            delta=d_cov,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            fwer_method="holm",
            risk_mode="marginal",
            max_block_rows=5,
            min_coverage_lcb=0.1,
            independence_assumption_attestation="P11B_P0_2_COV",
        )
        res_c = cal_c.calibrate(sc5, err5, [0.5], session_ids=s5, effective_horizon_sessions=1)
        assert not res_c.feasible

        # RCPS m_rows=3 exact witness
        rcps = RCPSCalibrator(
            alpha=0.7262503046406018,
            delta=0.06269999999999999,
            block_size=1,
            embargo_gap=1,
            max_horizon_sessions=1,
            bound_method="hoeffding",
            multiplicity_method="fixed_sequence",
            independence_assumption_attestation="P11B_P0_2_RCPS",
        )
        res_r = rcps.calibrate(sc, err, [0.5], session_ids=s_ids, effective_horizon_sessions=1)
        assert not res_r.feasible

    def test_pass11b_p0_3_unstudentized_me_exact_overflow_and_subnormal(self) -> None:
        """P0-3: Exact (m, e) arithmetic eliminates overflow & subnormal underflow in RC/SPA/RW."""
        import sys

        dbl_max = sys.float_info.max
        q_min = math.ldexp(1.0, -1074)

        # Upper overflow witness: [DBL_MAX]*60 + [-DBL_MAX]*40
        d_ov = np.array([[dbl_max]] * 60 + [[-dbl_max]] * 40, dtype=np.float64)
        rc_big = white_rc_test(d_ov, block_length=1.0, n_bootstrap=2000, seed=7)
        rc_ref = white_rc_test(d_ov * 0.1, block_length=1.0, n_bootstrap=2000, seed=7)
        assert rc_big.p_value == rc_ref.p_value

        spa_big = hansen_spa_test(
            d_ov, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        spa_ref = hansen_spa_test(
            d_ov * 0.1, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        assert spa_big.p_lower == spa_ref.p_lower
        assert spa_big.p_consistent == spa_ref.p_consistent
        assert spa_big.p_upper == spa_ref.p_upper

        # 2-column Romano-Wolf StepM unstudentized witness
        d2 = np.column_stack(
            [
                np.array([dbl_max] * 56 + [-dbl_max] * 44, dtype=np.float64),
                np.array([dbl_max] * 70 + [-dbl_max] * 30, dtype=np.float64),
            ]
        )
        rw_big = romano_wolf_stepm(
            d2, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        rw_ref = romano_wolf_stepm(
            d2 * 0.1, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        assert np.array_equal(rw_big.adjusted_p_values, rw_ref.adjusted_p_values)
        assert np.array_equal(rw_big.rejected, rw_ref.rejected)
        assert bool(rw_big.rejected[1])

        # Subnormal underflow witness: [q]*51 + [-q]*49 & [-DBL_MAX/2, +-q]
        d_q = np.array([q_min] * 51 + [-q_min] * 49, dtype=np.float64)[:, None]
        assert (
            white_rc_test(d_q, block_length=1.0, n_bootstrap=2000, seed=7).p_value
            == white_rc_test(d_q * 1e10, block_length=1.0, n_bootstrap=2000, seed=7).p_value
        )
        assert (
            hansen_spa_test(
                d_q, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
            ).p_consistent
            == hansen_spa_test(
                d_q * 1e10, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
            ).p_consistent
        )
        rw_q = romano_wolf_stepm(d_q, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False)
        rw_q_ref = romano_wolf_stepm(
            d_q * 1e10, block_length=1.0, n_bootstrap=2000, seed=7, studentized=False
        )
        assert np.array_equal(rw_q.adjusted_p_values, rw_q_ref.adjusted_p_values)

        d_mq = np.column_stack([np.full(100, -0.5 * dbl_max, dtype=np.float64), d_q[:, 0]])
        d_mq_ref = np.column_stack([np.full(100, -0.5 * 1e10, dtype=np.float64), d_q[:, 0] * 1e10])
        assert (
            white_rc_test(d_mq, block_length=1.0, n_bootstrap=1000, seed=7).p_value
            == white_rc_test(d_mq_ref, block_length=1.0, n_bootstrap=1000, seed=7).p_value
        )

    def test_pass11b_p0_4_backward_future_flt_max_zero_grad_drift(self) -> None:
        """P0-4: Future finite FLT_MAX causes ZERO NaN & 0.000e+00 grad drift in T-SSA & CS-SSA."""
        flt_max = float(torch.finfo(torch.float32).max)
        torch.manual_seed(7)
        mod = TemporalSSA(
            d_model=4,
            n_heads=2,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=16,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.randn(4, 4) * 0.3)

        ts = torch.arange(8, dtype=torch.int64).unsqueeze(0) * 10
        x_base = torch.randn(1, 8, 4, dtype=torch.float32)
        for mode in ("dense", "sparse"):
            xa = x_base[:, :4, :].clone().detach().requires_grad_(True)
            mod.zero_grad()
            oa = mod(
                xa,
                ts_avail_ns=ts[:, :4],
                decision_ts_ns=ts[:, :4],
                force_dense=(mode == "dense"),
                force_sparse=(mode == "sparse"),
            )
            oa.sum().backward()
            assert xa.grad is not None
            ga = xa.grad.clone()
            ga_wq = mod.w_q.weight.grad.clone() if mod.w_q.weight.grad is not None else None
            ga_wk = mod.w_k.weight.grad.clone() if mod.w_k.weight.grad is not None else None

            xb = x_base.clone().detach()
            xb[:, 4:, :] = flt_max
            xb.requires_grad_(True)
            mod.zero_grad()
            ob = mod(
                xb,
                ts_avail_ns=ts,
                decision_ts_ns=ts,
                force_dense=(mode == "dense"),
                force_sparse=(mode == "sparse"),
            )
            ob[:, :4, :].sum().backward()
            assert xb.grad is not None
            assert bool(torch.isfinite(xb.grad[:, :4]).all())
            assert float((xb.grad[:, :4] - ga).abs().max().item()) == 0.0
            assert ga_wq is not None and mod.w_q.weight.grad is not None
            assert ga_wk is not None and mod.w_k.weight.grad is not None
            assert float((mod.w_q.weight.grad - ga_wq).abs().max().item()) == 0.0
            assert float((mod.w_k.weight.grad - ga_wk).abs().max().item()) == 0.0
            for p in mod.parameters():
                if p.grad is not None:
                    assert bool(torch.isfinite(p.grad).all())

        # CrossSectionalSSA backward causality witness
        cs = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
            enabled=True,
        )
        with torch.no_grad():
            cs.w_out.weight.copy_(torch.randn(4, 4) * 0.3)
        xc_raw = torch.randn(4, 4, dtype=torch.float32)
        xc_pre = xc_raw[:2].clone().detach().requires_grad_(True)
        cs.zero_grad()
        yp = cs(
            xc_pre,
            asset_uid=torch.tensor([1, 2], dtype=torch.int64),
            market_id=torch.ones(2, dtype=torch.int64),
            instrument_type=torch.ones(2, dtype=torch.int64),
            ts_avail_ns=torch.tensor([10, 10], dtype=torch.int64),
            decision_ts_ns=torch.tensor([20, 20], dtype=torch.int64),
        )
        yp.sum().backward()
        assert xc_pre.grad is not None
        gp = xc_pre.grad.clone()

        xc_full = xc_raw.clone().detach()
        xc_full[2:, :] = flt_max
        xc_full.requires_grad_(True)
        cs.zero_grad()
        yc = cs(
            xc_full,
            asset_uid=torch.tensor([1, 2, 3, 4], dtype=torch.int64),
            market_id=torch.ones(4, dtype=torch.int64),
            instrument_type=torch.ones(4, dtype=torch.int64),
            ts_avail_ns=torch.tensor([10, 10, 50, 50], dtype=torch.int64),
            decision_ts_ns=torch.tensor([20, 20, 60, 60], dtype=torch.int64),
        )
        yc[:2].sum().backward()
        assert xc_full.grad is not None
        assert bool(torch.isfinite(xc_full.grad[:2]).all())
        assert float((xc_full.grad[:2] - gp).abs().max().item()) == 0.0
        for p in cs.parameters():
            if p.grad is not None:
                assert bool(torch.isfinite(p.grad).all())

    def test_pass11b_p1_1_fp64_branch_fusion_and_w_out_no_premature_overflow(self) -> None:
        """P1-1: (W_v=4, W_out=0.25) and (1e30, 1e-30) match FP64 reference cleanly in FP32."""
        flt_max = float(torch.finfo(torch.float32).max)
        with torch.no_grad():
            for wv, wo in [(4.0, 0.25), (1e30, 1e-30)]:
                mt = TemporalSSA(
                    d_model=1,
                    n_heads=1,
                    n_kv_heads=1,
                    block_size=2,
                    top_k_blocks=1,
                    window_size=2,
                    dense_threshold=8,
                    enabled=True,
                )
                for p in mt.parameters():
                    p.zero_()
                mt.w_v.weight.fill_(wv)
                mt.w_v_cmp.weight.fill_(wv)
                mt.w_out.weight.fill_(wo)
                xt = torch.tensor([[[flt_max], [0.0], [0.0], [0.0]]], dtype=torch.float32)
                ts = torch.arange(4, dtype=torch.int64).unsqueeze(0)

                yd = mt(xt, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True)
                rd = temporal_ssa_fp64_reference(
                    mt, xt, ts_avail_ns=ts, decision_ts_ns=ts, force_dense=True
                )
                assert yd.dtype == torch.float32
                assert bool(torch.isfinite(yd[0, 1:, 0]).all())
                assert torch.allclose(yd[0, 1:, 0], rd[0, 1:, 0].to(torch.float32), rtol=1e-6)

                ys, tr = mt(
                    xt, ts_avail_ns=ts, decision_ts_ns=ts, force_sparse=True, return_trace=True
                )
                rs = temporal_ssa_fp64_reference(
                    mt,
                    xt,
                    ts_avail_ns=ts,
                    decision_ts_ns=ts,
                    force_sparse=True,
                    fixed_trace=tr,
                )
                assert ys.dtype == torch.float32
                assert bool(torch.isfinite(ys[0, 1:, 0]).all())
                assert torch.allclose(ys[0, 1:, 0], rs[0, 1:, 0].to(torch.float32), rtol=1e-6)

                cs = CrossSectionalSSA(
                    d_model=1,
                    n_heads=1,
                    d_idx=1,
                    k_peer=1,
                    k_lead=1,
                    n_landmarks=2,
                    n_struct_landmarks=1,
                    dense_threshold=8,
                    enabled=True,
                )
                for p in cs.parameters():
                    p.zero_()
                cs.w_v.weight.fill_(wv)
                cs.w_v_land_bcast.weight.fill_(1.0)
                cs.w_out.weight.fill_(wo)
                xc = torch.tensor([[flt_max], [0.0]], dtype=torch.float32)
                u2 = torch.tensor([1, 2], dtype=torch.int64)
                m2 = torch.ones(2, dtype=torch.int64)
                yc = cs(xc, asset_uid=u2, market_id=m2, instrument_type=m2)
                rc = cross_sectional_ssa_fp64_reference(
                    cs, xc, asset_uid=u2, market_id=m2, instrument_type=m2
                )
                assert yc.dtype == torch.float32
                assert bool(torch.isfinite(yc[1, 0]).all())
                assert torch.allclose(yc[1, 0], rc[1, 0].to(torch.float32), rtol=1e-6)

    def test_pass11b_p1_2_cross_sectional_strict_int64_uid_validation(self) -> None:
        """P1-2: CrossSectionalSSA.forward & reference reject float/bool/uint UID/market/sector."""
        cs = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
            enabled=True,
        )
        x2 = torch.ones(2, 4, dtype=torch.float32)
        ok_u = torch.tensor([1, 2], dtype=torch.int64)
        ok_m = torch.ones(2, dtype=torch.int64)

        bad_tensors = [
            torch.tensor([1.9, 2.1], dtype=torch.float32),
            torch.tensor([float((1 << 53) + 3), 1.0], dtype=torch.float64),
            torch.tensor([True, False], dtype=torch.bool),
            torch.tensor([1, 2], dtype=torch.uint8),
        ]
        for bad in bad_tensors:
            with pytest.raises(TypeError):
                cs(x2, asset_uid=bad, market_id=ok_m, instrument_type=ok_m)
            with pytest.raises(TypeError):
                cs(x2, asset_uid=ok_u, market_id=bad, instrument_type=ok_m)
            with pytest.raises(TypeError):
                cs(x2, asset_uid=ok_u, market_id=ok_m, instrument_type=bad)
            with pytest.raises(TypeError):
                cs(x2, asset_uid=ok_u, market_id=ok_m, instrument_type=ok_m, sector_id=bad)

        # Also rejected in cross_sectional_ssa_fp64_reference even with fixed_trace supplied!
        _, valid_trace = cs(
            x2, asset_uid=ok_u, market_id=ok_m, instrument_type=ok_m, return_trace=True
        )
        with pytest.raises(TypeError):
            cross_sectional_ssa_fp64_reference(
                cs,
                x2,
                asset_uid=torch.tensor([1.9, 2.1], dtype=torch.float32),
                market_id=ok_m,
                instrument_type=ok_m,
                fixed_trace=valid_trace,
            )
        with pytest.raises(TypeError):
            cross_sectional_ssa_fp64_reference(
                cs,
                x2,
                asset_uid=ok_u,
                market_id=ok_m,
                instrument_type=ok_m,
                sector_id=torch.tensor([0.5, 1.5], dtype=torch.float32),
                fixed_trace=valid_trace,
            )

    def test_pass11b_p1_3_and_p1_4_dsr_extreme_scales(self) -> None:
        """P1-3 & P1-4: dsr_ls at |s|>=1e155/DBL_MAX and dsr_eo with subnormal sr_se never fail."""
        import sys

        dbl_max = sys.float_info.max
        q_min = math.ldexp(1.0, -1074)

        r1 = dsr_ls(observed_sr=1e155, n_trials=10, n_obs=100)
        assert math.isfinite(r1.sr_se)
        assert r1.p_value < 1e-6
        assert r1.dsr_ls > 0.999999
        assert math.isfinite(r1.dsr_blp_classic) and r1.dsr_blp_classic > 0.999999

        r2 = dsr_ls(observed_sr=dbl_max, n_trials=1000, sr_std=dbl_max, n_obs=100)
        assert math.isfinite(r2.sr_se)
        assert math.isfinite(r2.dsr_blp_classic)
        assert not math.isnan(r2.gumbel_mu_loc)

        r3 = dsr_ls(observed_sr=-dbl_max, n_trials=10, sr_std=dbl_max, n_obs=100, kurtosis=1000.0)
        assert math.isfinite(r3.dsr_blp_classic) and 0.0 <= r3.dsr_blp_classic <= 1.0
        assert not math.isnan(r3.gumbel_mu_loc)

        # P1-4: dsr_eo overflow diff with subnormal sr_se=2^-1074 (no ZeroDivisionError!)
        e_hi = dsr_eo(1e308, n_trials=1, sr_se=q_min, null_mean=-1e308)
        e_lo = dsr_eo(-1e308, n_trials=1, sr_se=q_min, null_mean=1e308)
        e_mid = dsr_eo(1e308, n_trials=1, sr_se=1e308, null_mean=-1e308)
        assert (e_hi.dsr_eo, e_hi.p_value) == (1.0, 0.0)
        assert (e_lo.dsr_eo, e_lo.p_value) == (0.0, 1.0)
        assert e_mid.p_value == pytest.approx(float(stats.norm.sf(2.0)), rel=1e-12)

    def test_pass11b_p2_1_to_p2_4_closures(self) -> None:
        """P2-1..P2-4: CAOCRC sentinels, Welford update/merge, lo_2002 rf, zero RuntimeWarnings."""
        import sys
        import warnings

        dbl_max = sys.float_info.max

        # P2-1: record_outcome rejects INT64_MIN & INT64_MAX sentinels without mutating threshold.
        ctrl = CAOCRCController(alpha=0.1)
        t0 = ctrl.threshold
        for bad_ts in (-(1 << 63), (1 << 63) - 1):
            with pytest.raises(ValueError, match="sentinel"):
                ctrl.record_outcome(
                    emit_ts_ns=bad_ts,
                    matured_ts_ns=bad_ts,
                    selected=True,
                    loss=1.0,
                    include_prob=1.0,
                )
        ctrl.drain_matured(100)
        assert ctrl.threshold == t0

        # P2-2: WelfordOnlineStats.update, WelfordOnlineCovariance.update & merge on [-1e308, 1e308]
        ws = WelfordOnlineStats()
        ws.update(-1e308)
        ws.update(1e308)
        assert ws.mean == 0.0 and math.isinf(ws.variance(ddof=1))

        wc = WelfordOnlineCovariance(2)
        wc.update([-1e308, -1e308])
        wc.update([1e308, 1e308])
        assert np.all(wc.mean == 0.0) and np.all(np.isinf(wc.covariance(ddof=1)))

        wc1 = WelfordOnlineCovariance(2)
        wc1.update([-1e308, -1e308])
        wc2 = WelfordOnlineCovariance(2)
        wc2.update([1e308, 1e308])
        wc1.merge(wc2)
        assert np.all(wc1.mean == 0.0) and np.all(np.isinf(wc1.covariance(ddof=1)))

        # P2-3: lo_2002_sharpe & sharpe_hac_se reject NaN/inf rf and survive r - rf overflow.
        for bad_rf in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="rf_per_period"):
                lo_2002_sharpe([1.0, 2.0, 3.0], q=2, rf_per_period=bad_rf)
            with pytest.raises(ValueError, match="rf_per_period"):
                sharpe_hac_se([1.0, 2.0, 3.0], rf_per_period=bad_rf)
        lo_ov = lo_2002_sharpe([1e308, 0.5e308, 1e308], q=2, rf_per_period=-1e308)
        lo_ref = lo_2002_sharpe([1.0, 0.5, 1.0], q=2, rf_per_period=-1.0)
        assert lo_ov.flag == "OK"
        assert lo_ov.sr_per_period == pytest.approx(lo_ref.sr_per_period, rel=1e-12)
        assert lo_ov.sharpe_lo == pytest.approx(lo_ref.sharpe_lo, rel=1e-12)
        assert sharpe_hac_se([1e308, 0.5e308, 1e308], rf_per_period=-1e308) == pytest.approx(
            sharpe_hac_se([1.0, 0.5, 1.0], rf_per_period=-1.0), rel=1e-12
        )

        # P2-4: Zero RuntimeWarning on [DBL_MAX, -DBL_MAX] across bootstrap suite.
        arr_mm = np.array(
            [[dbl_max, -dbl_max], [-dbl_max, dbl_max], [dbl_max, -dbl_max], [-dbl_max, dbl_max]],
            dtype=np.float64,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            dsr_dependent_bootstrap(arr_mm, block_length=1.0, n_bootstrap=100, seed=7)
            hansen_spa_test(arr_mm, block_length=1.0, n_bootstrap=100, seed=7)
            white_rc_test(arr_mm, block_length=1.0, n_bootstrap=100, seed=7)
            romano_wolf_stepm(arr_mm, block_length=1.0, n_bootstrap=100, seed=7)

    @settings(max_examples=15, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.sampled_from([-1070, -600, -100, 0, 100, 600, 1020]),
    )
    def test_prop_pass11b_unstudentized_scale_invariance_me(self, scale_exp: int) -> None:
        """#1694 property: Unstudentized RC/SPA/RW are bit-invariant from 2^-1070 to 2^+1020."""
        base = np.column_stack(
            [
                np.array([1.0] * 14 + [-1.0] * 6, dtype=np.float64),
                np.array([1.0] * 11 + [-1.0] * 9, dtype=np.float64),
            ]
        )
        scaled = base * math.ldexp(1.0, scale_exp)
        rc0 = white_rc_test(base, block_length=1.0, n_bootstrap=200, seed=11)
        rc1 = white_rc_test(scaled, block_length=1.0, n_bootstrap=200, seed=11)
        assert rc1.p_value == rc0.p_value and rc1.best_model_idx == rc0.best_model_idx

        sp0 = hansen_spa_test(base, block_length=1.0, n_bootstrap=200, seed=11, studentized=False)
        sp1 = hansen_spa_test(scaled, block_length=1.0, n_bootstrap=200, seed=11, studentized=False)
        assert sp1.p_consistent == sp0.p_consistent and sp1.p_lower == sp0.p_lower

        rw0 = romano_wolf_stepm(base, block_length=1.0, n_bootstrap=200, seed=11, studentized=False)
        rw1 = romano_wolf_stepm(
            scaled, block_length=1.0, n_bootstrap=200, seed=11, studentized=False
        )
        assert np.array_equal(rw1.adjusted_p_values, rw0.adjusted_p_values)
        assert np.array_equal(rw1.rejected, rw0.rejected)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        m_rows=st.sampled_from([3, 5, 6, 7, 9, 10, 11]),
        k_err_blocks=st.integers(min_value=1, max_value=3),
    )
    def test_prop_pass11b_ltt_rcps_non_dyadic_conservatism(
        self, m_rows: int, k_err_blocks: int
    ) -> None:
        """#1694 property: Non-dyadic m_rows NEVER certifies strictly below exact 80-digit p/UCB."""
        from decimal import Decimal, localcontext

        n_blk = 6
        s_ids = np.repeat(np.arange(2 * n_blk, dtype=np.int64), m_rows)
        sc = np.ones(2 * n_blk * m_rows, dtype=np.float64)
        err = np.zeros(2 * n_blk * m_rows, dtype=np.float64)
        for bi in range(k_err_blocks):
            err[bi * 2 * m_rows] = 1.0
        alpha = 0.8
        with localcontext() as ctx:
            ctx.prec = 80
            r_hat = Decimal(k_err_blocks) / Decimal(n_blk * m_rows)
            p_ex = (Decimal(-2 * n_blk) * (Decimal.from_float(alpha) - r_hat) ** 2).exp()
            d_lo = float(p_ex)
            while Decimal.from_float(d_lo) >= p_ex and d_lo > 0.0:
                d_lo = math.nextafter(d_lo, 0.0)
            ucb_ex = min(
                Decimal(1),
                r_hat + ((-Decimal.from_float(0.05).ln()) / Decimal(2 * n_blk)).sqrt(),
            )
            a_lo = float(ucb_ex)
            while Decimal.from_float(a_lo) >= ucb_ex and a_lo > 0.0:
                a_lo = math.nextafter(a_lo, 0.0)
        if d_lo > 0.0:
            cal = LTTCalibrator(
                alpha=alpha,
                delta=d_lo,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="hoeffding",
                fwer_method="holm",
                risk_mode="marginal",
                max_block_rows=m_rows,
                independence_assumption_attestation="PROP_P11B",
            )
            assert not cal.calibrate(
                sc, err, [0.5], session_ids=s_ids, effective_horizon_sessions=1
            ).feasible
        if 0.0 < a_lo < 1.0:
            rc = RCPSCalibrator(
                alpha=a_lo,
                delta=0.05,
                block_size=1,
                embargo_gap=1,
                max_horizon_sessions=1,
                bound_method="hoeffding",
                multiplicity_method="fixed_sequence",
                independence_assumption_attestation="PROP_P11B",
            )
            assert not rc.calibrate(
                sc, err, [0.5], session_ids=s_ids, effective_horizon_sessions=1
            ).feasible

    @settings(max_examples=12, derandomize=True, deadline=None, database=None)
    @given(
        sign_fut=st.sampled_from([-1.0, 1.0]),
        use_sparse=st.booleans(),
    )
    def test_prop_pass11b_temporal_backward_future_flt_max_zero_drift(
        self, sign_fut: float, use_sparse: bool
    ) -> None:
        """#1694 property: Future ±FLT_MAX produces 0.000e+00 backward gradient drift in T-SSA."""
        flt_max = float(torch.finfo(torch.float32).max)
        torch.manual_seed(17)
        mod = TemporalSSA(
            d_model=4,
            n_heads=2,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=16,
            enabled=True,
        )
        with torch.no_grad():
            mod.w_out.weight.copy_(torch.randn(4, 4) * 0.25)
        x0 = torch.randn(1, 8, 4, dtype=torch.float32)
        ts = torch.arange(8, dtype=torch.int64).unsqueeze(0) * 10
        xa = x0[:, :4, :].clone().detach().requires_grad_(True)
        mod.zero_grad()
        mod(
            xa,
            ts_avail_ns=ts[:, :4],
            decision_ts_ns=ts[:, :4],
            force_dense=not use_sparse,
            force_sparse=use_sparse,
        ).sum().backward()
        assert xa.grad is not None
        ga = xa.grad.clone()
        xb = x0.clone().detach()
        xb[:, 4:, :] = sign_fut * flt_max
        xb.requires_grad_(True)
        mod.zero_grad()
        mod(
            xb,
            ts_avail_ns=ts,
            decision_ts_ns=ts,
            force_dense=not use_sparse,
            force_sparse=use_sparse,
        )[:, :4, :].sum().backward()
        assert xb.grad is not None
        assert bool(torch.isfinite(xb.grad[:, :4]).all())
        assert float((xb.grad[:, :4] - ga).abs().max().item()) == 0.0

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        s_exp=st.integers(min_value=100, max_value=308),
        s_sign=st.sampled_from([-1.0, 1.0]),
        kurt=st.sampled_from([1.0, 3.0, 20.0, 1000.0]),
    )
    def test_prop_pass11b_dsr_ls_extreme_finiteness(
        self, s_exp: int, s_sign: float, kurt: float
    ) -> None:
        """#1694 property: dsr_ls returns valid finite probabilities across |s| up to 1e308."""
        s_val = s_sign * (10.0**s_exp)
        res = dsr_ls(observed_sr=s_val, n_trials=25, n_obs=100, kurtosis=kurt)
        assert 0.0 <= res.dsr_ls <= 1.0
        assert 0.0 <= res.p_value <= 1.0
        assert math.isfinite(res.dsr_blp_classic) and 0.0 <= res.dsr_blp_classic <= 1.0
        assert not math.isnan(res.gumbel_mu_loc)


class TestPass12BSSAClosures:
    """Exact Pass 12B-SSA adversarial closure witnesses (3 P1 + 4 P2) & #1694 properties."""

    def test_pass12b_p1_1_strict_ieee_dtype_and_autocast_rejection(self) -> None:
        """P1-1 (#1934): Reject bf16/fp16/int/bool inputs, non-FP32 params, and active autocast."""
        mt = TemporalSSA(
            d_model=4,
            n_heads=2,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
            regime_dim=2,
            enabled=True,
        )
        cs = CrossSectionalSSA(
            d_model=8,
            n_heads=2,
            d_idx=4,
            k_peer=3,
            k_lead=2,
            n_landmarks=4,
            n_struct_landmarks=2,
            dense_threshold=16,
            enabled=True,
        )
        u = torch.arange(1, 13, dtype=torch.int64)
        m = torch.ones(12, dtype=torch.int64)

        for bad_dt in (torch.bfloat16, torch.float16, torch.int64, torch.bool):
            for en in (True, False):
                with pytest.raises(TypeError):
                    mt(torch.ones(1, 4, 4, dtype=bad_dt), enabled=en)
                with pytest.raises(TypeError):
                    cs(
                        torch.ones(12, 8, dtype=bad_dt),
                        asset_uid=u,
                        market_id=m,
                        instrument_type=m,
                        enabled=en,
                    )

        # Auxiliary floating inputs also rejected BEFORE enabled=False short-circuit
        for bad_dt in (torch.bfloat16, torch.float16):
            with pytest.raises(TypeError):
                mt(
                    torch.ones(1, 4, 4, dtype=torch.float32),
                    surprise_psi=torch.ones(1, 4, dtype=bad_dt),
                    enabled=False,
                )
            with pytest.raises(TypeError):
                mt(
                    torch.ones(1, 4, 4, dtype=torch.float32),
                    regime_ctx=torch.ones(1, 4, 2, dtype=bad_dt),
                    enabled=False,
                )
            with pytest.raises(TypeError):
                cs(
                    torch.ones(12, 8, dtype=torch.float32),
                    asset_uid=u,
                    market_id=m,
                    instrument_type=m,
                    liquidity_weight=torch.ones(12, dtype=bad_dt),
                    enabled=False,
                )
            with pytest.raises(TypeError):
                cs(
                    torch.ones(12, 8, dtype=torch.float32),
                    asset_uid=u,
                    market_id=m,
                    instrument_type=m,
                    macro_tokens_by_partition={(1, 1): torch.ones(1, 8, dtype=bad_dt)},
                    enabled=False,
                )
            rb = CausalLeadLagRingBuffer(lags=(1,), max_history=4)
            with pytest.raises(TypeError):
                rb.push_session(
                    session_idx=0,
                    states=torch.ones(2, 8, dtype=bad_dt),
                    asset_uid=torch.tensor([1, 2], dtype=torch.int64),
                    market_id=torch.ones(2, dtype=torch.int64),
                    instrument_type=torch.ones(2, dtype=torch.int64),
                    avail_ts_ns=torch.tensor([10, 10], dtype=torch.int64),
                )

        # Active autocast rejected with RuntimeError (even when enabled=False!)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            for en in (True, False):
                with pytest.raises(RuntimeError):
                    mt(torch.ones(1, 4, 4, dtype=torch.float32), enabled=en)
                with pytest.raises(RuntimeError):
                    cs(
                        torch.ones(12, 8, dtype=torch.float32),
                        asset_uid=u,
                        market_id=m,
                        instrument_type=m,
                        enabled=en,
                    )

        # Non-FP32 module parameters rejected with TypeError
        mt_bf = TemporalSSA(
            d_model=4,
            n_heads=2,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
        ).to(torch.bfloat16)
        with pytest.raises(TypeError):
            mt_bf(torch.ones(1, 4, 4, dtype=torch.float32))
        cs_fp16 = CrossSectionalSSA(
            d_model=8,
            n_heads=2,
            d_idx=4,
            k_peer=3,
            k_lead=2,
            n_landmarks=4,
            n_struct_landmarks=2,
            dense_threshold=16,
        ).to(torch.float16)
        with pytest.raises(TypeError):
            cs_fp16(
                torch.ones(12, 8, dtype=torch.float32),
                asset_uid=u,
                market_id=m,
                instrument_type=m,
            )

    def test_pass12b_p1_2_purged_scaler_rejects_int64_sentinels(self) -> None:
        """P1-2: PurgedScalerV15.fit & build_single_market_purged_split reject INT64_MIN/MAX."""
        rng = np.random.default_rng(7)
        x_tr = rng.standard_normal((50, 2))
        sess = np.arange(50, dtype=np.int64)
        t0 = 1_700_000_000_000_000_000
        pub = t0 + np.arange(50, dtype=np.int64) * 86_400_000_000_000
        mat = pub + 86_400_000_000_000
        val_ts = int(t0 + 40 * 86_400_000_000_000)

        for bad_s in (-(1 << 63), (1 << 63) - 1):
            s_bad = sess.copy()
            s_bad[45] = bad_s
            sc = PurgedScalerV15(
                market_id=1,
                max_horizon_sessions=1,
                purge_gap_sessions=1,
                embargo_sessions=5,
                min_active_samples=5,
            )
            with pytest.raises(ValueError, match="sentinel"):
                sc.fit(
                    x_tr,
                    session_ids=s_bad,
                    val_start_session=40,
                    matured_at_ts_ns=mat,
                    val_start_ts_ns=val_ts,
                    public_available_ts_ns=pub,
                    train_cutoff_ts_ns=val_ts,
                )
            with pytest.raises(ValueError, match="sentinel"):
                build_single_market_purged_split(
                    s_bad, market_id=1, max_horizon_sessions=1, embargo_sessions=5
                )
            with pytest.raises(ValueError, match="sentinel"):
                sc.fit(
                    x_tr,
                    session_ids=sess,
                    val_start_session=bad_s,
                    matured_at_ts_ns=mat,
                    val_start_ts_ns=val_ts,
                    public_available_ts_ns=pub,
                    train_cutoff_ts_ns=val_ts,
                )

    def test_pass12b_p1_3_dsr_ls_effective_trials_and_decimal_var_num(self) -> None:
        """P1-3: dsr_ls rejects NaN/inf/<1 effective_trials and evaluates var_num without NaN."""
        import sys

        dbl_max = sys.float_info.max
        for bad_et in (float("nan"), float("inf"), float("-inf"), 0.5, -2.0):
            with pytest.raises(ValueError, match="effective_trials"):
                dsr_ls(observed_sr=1.0, n_trials=10, n_obs=100, effective_trials=bad_et)

        # inf - inf negative var_num must raise ValueError (not return all-NaN!)
        with pytest.raises(ValueError, match="non-positive"):
            dsr_ls(observed_sr=1e100, n_trials=10, n_obs=100, skew=1e210, kurtosis=1e110)

        # Representable finite sr_se even when intermediate s^2 * kurt or skew * s > DBL_MAX
        r_a = dsr_ls(observed_sr=1e100, n_trials=10, n_obs=100, kurtosis=1e110)
        assert math.isfinite(r_a.sr_se)
        assert r_a.sr_se == pytest.approx(math.sqrt(0.25 * 1e110 / 99.0) * 1e100, rel=1e-12)
        assert math.isfinite(r_a.dsr_blp_classic) and 0.0 <= r_a.dsr_blp_classic <= 1.0

        r_b = dsr_ls(observed_sr=10.0, n_trials=10, n_obs=100, skew=-dbl_max, kurtosis=3.0)
        assert math.isfinite(r_b.sr_se)
        assert r_b.sr_se == pytest.approx(math.sqrt(10.0 / 99.0) * math.sqrt(dbl_max), rel=1e-12)
        assert math.isfinite(r_b.dsr_blp_classic) and 0.0 <= r_b.dsr_blp_classic <= 1.0

    def test_pass12b_p2_1_to_p2_4_warning_free_and_finiteness_closures(self) -> None:
        """P2-1..P2-4: Zero RuntimeWarnings under error filter + CAOCRC init + dsr_eo atom loc."""
        import sys
        import warnings

        dbl_max = sys.float_info.max
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)

            # P2-1: default block_length=5.0 on [DBL_MAX]*60 + [-DBL_MAX]*40
            d_ov = np.array([[dbl_max]] * 60 + [[-dbl_max]] * 40, dtype=np.float64)
            for st_flag in (True, False):
                hansen_spa_test(
                    d_ov, block_length=5.0, n_bootstrap=200, seed=7, studentized=st_flag
                )
                romano_wolf_stepm(
                    d_ov, block_length=5.0, n_bootstrap=200, seed=7, studentized=st_flag
                )

            # P2-2: Welford merge [0]+[1e200], stable_softmax_fp64([M,-M]), audit_transform_health
            ws1 = WelfordOnlineStats()
            ws1.update(0.0)
            ws2 = WelfordOnlineStats()
            ws2.update(1e200)
            ws1.merge(ws2)
            assert math.isfinite(ws1.mean) and math.isinf(ws1.variance(ddof=1))

            wc1 = WelfordOnlineCovariance(2)
            wc1.update([0.0, 0.0])
            wc2 = WelfordOnlineCovariance(2)
            wc2.update([1e200, 1e200])
            wc1.merge(wc2)
            assert np.all(np.isfinite(wc1.mean)) and np.all(np.isinf(wc1.covariance(ddof=1)))

            sm = stable_softmax_fp64(np.array([dbl_max, -dbl_max], dtype=np.float64))
            lsm = stable_log_softmax_fp64(np.array([dbl_max, -dbl_max], dtype=np.float64))
            assert np.allclose(sm, [1.0, 0.0]) and lsm[0] == 0.0

            rng = np.random.default_rng(7)
            sess = np.arange(50, dtype=np.int64)
            sc = PurgedScalerV15(
                market_id=1,
                max_horizon_sessions=1,
                purge_gap_sessions=1,
                embargo_sessions=5,
                min_active_samples=5,
                require_cert_clocks=False,
            )
            sc.fit(rng.standard_normal((50, 2)), session_ids=sess, val_start_session=40)
            sc.audit_transform_health(
                np.array(
                    [
                        [dbl_max, -dbl_max],
                        [-dbl_max, dbl_max],
                        [dbl_max, -dbl_max],
                        [-dbl_max, dbl_max],
                    ],
                    dtype=np.float64,
                )
            )

        # P2-3: CAOCRCController.__init__ rejects NaN/Inf on all float hyperparameters
        for bad_kw in [
            {"alpha": float("nan")},
            {"init_threshold": float("nan")},
            {"init_threshold": float("inf")},
            {"step_size": float("inf")},
            {"step_size": float("nan")},
            {"threshold_min": float("-inf")},
            {"threshold_max": float("inf")},
            {"target_min_coverage": float("nan")},
            {"coverage_relax_rate": float("inf")},
            {"exploration_prob": float("nan")},
        ]:
            kw = {"alpha": 0.1}
            kw.update(bad_kw)
            with pytest.raises(ValueError):
                CAOCRCController(**kw)

        # P2-4: dsr_eo rejects non-finite discrete atom locations
        for bad_loc in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="atom location"):
                dsr_eo(1.0, n_trials=1, sr_se=1.0, discrete_atoms=[(bad_loc, 0.5)])

    @settings(max_examples=12, derandomize=True, deadline=None, database=None)
    @given(
        bad_dt=st.sampled_from([torch.bfloat16, torch.float16, torch.int32, torch.bool]),
        enabled_flag=st.booleans(),
    )
    def test_prop_pass12b_strict_ieee_dtype_gate_both_axes(
        self, bad_dt: torch.dtype, enabled_flag: bool
    ) -> None:
        """#1694 property: T-SSA & CS-SSA always reject non-FP32/FP64 inputs regardless of flag."""
        mt = TemporalSSA(
            d_model=4,
            n_heads=2,
            n_kv_heads=1,
            block_size=2,
            top_k_blocks=1,
            window_size=2,
            dense_threshold=8,
        )
        cs = CrossSectionalSSA(
            d_model=4,
            n_heads=1,
            d_idx=4,
            k_peer=1,
            k_lead=1,
            n_landmarks=2,
            n_struct_landmarks=1,
            dense_threshold=8,
        )
        with pytest.raises(TypeError):
            mt(torch.ones(1, 4, 4, dtype=bad_dt), enabled=enabled_flag)
        with pytest.raises(TypeError):
            cs(
                torch.ones(4, 4, dtype=bad_dt),
                asset_uid=torch.arange(1, 5, dtype=torch.int64),
                market_id=torch.ones(4, dtype=torch.int64),
                instrument_type=torch.ones(4, dtype=torch.int64),
                enabled=enabled_flag,
            )

    @settings(max_examples=15, derandomize=True, deadline=None, database=None)
    @given(
        bad_idx=st.integers(min_value=0, max_value=29),
        sentinel=st.sampled_from([-(1 << 63), (1 << 63) - 1]),
    )
    def test_prop_pass12b_purged_scaler_sentinel_rejection(
        self, bad_idx: int, sentinel: int
    ) -> None:
        """#1694 property: Any INT64_MIN/INT64_MAX session_id always raises ValueError."""
        sess = np.arange(30, dtype=np.int64)
        sess[bad_idx] = sentinel
        with pytest.raises(ValueError, match="sentinel"):
            build_single_market_purged_split(
                sess, market_id=1, max_horizon_sessions=1, embargo_sessions=5
            )
        sc = PurgedScalerV15(
            market_id=1,
            max_horizon_sessions=1,
            purge_gap_sessions=1,
            embargo_sessions=5,
            min_active_samples=2,
            require_cert_clocks=False,
        )
        with pytest.raises(ValueError, match="sentinel"):
            sc.fit(np.ones((30, 2), dtype=np.float64), session_ids=sess, val_start_session=25)

    @settings(max_examples=20, derandomize=True, deadline=None, database=None)
    @given(
        s_exp=st.sampled_from([1, 50, 100, 200, 308]),
        k_exp=st.sampled_from([1, 50, 110, 200, 308]),
        sk_sign=st.sampled_from([-1.0, 0.0, 1.0]),
    )
    def test_prop_pass12b_dsr_ls_decimal_var_num_no_nan(
        self, s_exp: int, k_exp: int, sk_sign: float
    ) -> None:
        """#1694 property: dsr_ls never leaks NaN across extreme (s, skew, kurtosis) exponents."""
        s_val = min(10.0**s_exp, 1e308)
        k_val = max(1.0, min(10.0**k_exp, 1e308))
        sk_val = sk_sign * min(10.0**k_exp, 1e308)
        try:
            res = dsr_ls(observed_sr=s_val, n_trials=10, n_obs=100, skew=sk_val, kurtosis=k_val)
        except ValueError:
            return
        assert 0.0 <= res.dsr_ls <= 1.0 and 0.0 <= res.p_value <= 1.0
        assert math.isfinite(res.dsr_blp_classic) and 0.0 <= res.dsr_blp_classic <= 1.0
        assert not math.isnan(res.gumbel_mu_loc)

    @settings(max_examples=12, derandomize=True, deadline=None, database=None)
    @given(
        mag_exp=st.sampled_from([155, 200, 300, 308]),
    )
    def test_prop_pass12b_welford_and_softmax_zero_runtime_warnings(self, mag_exp: int) -> None:
        """#1694 property: Welford merge & stable_softmax emit zero RuntimeWarnings up to 1e308."""
        import warnings

        val = 10.0**mag_exp
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            ws1 = WelfordOnlineStats()
            ws1.update(0.0)
            ws2 = WelfordOnlineStats()
            ws2.update(val)
            ws1.merge(ws2)
            assert math.isfinite(ws1.mean) and not math.isnan(ws1.variance(ddof=1))
            sm = stable_softmax_fp64(np.array([val, -val], dtype=np.float64))
            assert np.all(np.isfinite(sm)) and sm[0] == pytest.approx(1.0)


class TestPass13BSSAClosures:
    """Exact Pass 13B-SSA adversarial closure witnesses (3 P1 + 4 P2) & #1694 properties."""

    def test_pass13b_p1_1_corr_matrix_validation_and_scaling(self) -> None:
        """P1-1: effective_trials_from_correlation rejects NaN/Inf, scales safely, clamps <= M."""
        import warnings

        from mars_titan.v15.stats.certification_v15 import effective_trials_from_correlation

        for bad_c in [
            np.array([[1.0, float("nan")], [float("nan"), float("nan")]]),
            np.diag([1.0, 1.0, 1.0, 1.0, float("nan")]),
            np.array([[1.0, float("inf")], [float("inf"), 1.0]]),
        ]:
            with pytest.raises(ValueError, match="non-finite"):
                effective_trials_from_correlation(bad_c)
            with pytest.raises(ValueError, match="non-finite"):
                dsr_ls(0.05, 5, n_obs=100, corr_matrix=bad_c)

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert effective_trials_from_correlation(1e200 * np.eye(4)) == pytest.approx(
                4.0, rel=1e-12
            )
            assert effective_trials_from_correlation(1e308 * np.eye(3)) == pytest.approx(
                3.0, rel=1e-12
            )
            # corr_matrix larger than n_trials must clamp m_eff <= n_trials!
            r_clamp = dsr_ls(1.0, n_trials=2, n_obs=100, corr_matrix=np.eye(5))
            assert r_clamp.effective_trials == pytest.approx(2.0)

    def test_pass13b_p1_2_dsr_ls_exact_fraction_var_num_cancellations(self) -> None:
        """P1-2: Exact Fraction var_num eliminates >80-digit binary64 cancellation errors."""
        # 1) s=20, sk=5*2^300, ku=2^300 -> exact var_num = -99.0 (MUST raise ValueError!)
        with pytest.raises(ValueError, match="non-positive"):
            dsr_ls(20.0, 10, n_obs=100, skew=5.0 * (2.0**300), kurtosis=2.0**300)

        # 2) var_num == 0.0 exactly (s=2.0, skew=1.0, kurtosis=2.0 -> 1 - 2 + 0.25*4 = 0)
        with pytest.raises(ValueError, match="non-positive"):
            dsr_ls(2.0, 10, n_obs=100, skew=1.0, kurtosis=2.0)

        # 3) s=1e40, sk=1e40, ku=5.0 -> exact var_num = +1.0 (MUST succeed with sr_se=1/sqrt(99)!)
        r_pos = dsr_ls(1e40, 10, n_obs=100, skew=1e40, kurtosis=5.0)
        assert r_pos.sr_se == pytest.approx(math.sqrt(1.0 / 99.0), rel=1e-12)

        # 4) s=0.5, sk=1.25e199, ku=1e200 -> exact binary64 Fraction difference!
        from fractions import Fraction

        s4, sk4, ku4 = 0.5, 1.25e199, 1e200
        f_ex = (
            Fraction(1) - Fraction(sk4) * Fraction(s4) + (Fraction(ku4) - 1) * Fraction(s4) ** 2 / 4
        )
        assert f_ex > 0
        r_ex = dsr_ls(s4, 10, n_obs=100, skew=sk4, kurtosis=ku4)
        assert r_ex.sr_se == pytest.approx(math.sqrt(float(f_ex) / 99.0), rel=1e-12)

    def test_pass13b_p1_3_dsr_eo_callable_validation(self) -> None:
        """P1-3: dsr_eo validates null_cdf_left & null_sf_inclusive finite & in [0, 1]."""
        for bad_v in (float("nan"), float("inf"), float("-inf"), -0.1, 1.1):
            with pytest.raises(ValueError, match="null_cdf_left"):
                dsr_eo(-10.0, 100, null_cdf_left=lambda _s, v=bad_v: v)
            with pytest.raises(ValueError, match="null_sf_inclusive"):
                dsr_eo(
                    -10.0,
                    100,
                    null_cdf_left=lambda _s: 0.5,
                    null_sf_inclusive=lambda _s, v=bad_v: v,
                )

    def test_pass13b_p2_1_to_p2_4_closures(self) -> None:
        """P2-1..P2-4: logsumexp warning, carry_active_eps, evaluate_selective_regime, sr_std/bl."""
        import sys
        import warnings

        from mars_titan.v15.kernels.exact_numerics import stable_logsumexp_fp64
        from mars_titan.v15.stats.selective_conformal import evaluate_selective_regime

        dbl_max = sys.float_info.max

        # P2-1: stable_logsumexp_fp64([M, -M]) zero RuntimeWarning
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            lse = stable_logsumexp_fp64(np.array([dbl_max, -dbl_max], dtype=np.float64))
            assert lse == dbl_max

        # P2-2: PurgedScalerV15 carry_active_eps rejects NaN/Inf/negative
        for bad_eps in (float("nan"), float("inf"), float("-inf"), -1e-6):
            with pytest.raises(ValueError, match="carry_active_eps"):
                PurgedScalerV15(
                    market_id=1,
                    max_horizon_sessions=1,
                    purge_gap_sessions=1,
                    carry_active_eps=bad_eps,
                )

        # P2-3: evaluate_selective_regime rejects non-finite threshold / payoffs
        sc_a = np.array([0.2, 0.8], dtype=np.float64)
        ok_a = np.array([False, True], dtype=np.bool_)
        for bad_t in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="threshold"):
                evaluate_selective_regime(sc_a, ok_a, bad_t)
            with pytest.raises(ValueError, match="payoff"):
                evaluate_selective_regime(sc_a, ok_a, 0.5, payoff_win=bad_t)
            with pytest.raises(ValueError, match="payoff"):
                evaluate_selective_regime(sc_a, ok_a, 0.5, payoff_loss=bad_t)

        # P2-4: dsr_ls rejects negative sr_std; StatCertificationEngineV15 rejects NaN/Inf bl
        with pytest.raises(ValueError, match="sr_std"):
            dsr_ls(1.0, 10, n_obs=100, sr_std=-1.0)
        for bad_bl in (float("nan"), float("inf"), float("-inf"), 0.5):
            with pytest.raises(ValueError, match="Invalid default bootstrap"):
                StatCertificationEngineV15(default_block_length=bad_bl)

    @settings(max_examples=15, derandomize=True, deadline=None, database=None)
    @given(
        pow_exp=st.integers(min_value=60, max_value=300),
    )
    def test_prop_pass13b_dsr_ls_exact_fraction_cancellation(self, pow_exp: int) -> None:
        """#1694 property: Exact Fraction var_num detects exact -99 and +1 at 2^[60..300]."""
        big = math.ldexp(1.0, pow_exp)
        with pytest.raises(ValueError, match="non-positive"):
            dsr_ls(20.0, 10, n_obs=100, skew=5.0 * big, kurtosis=big)
        # Exact +1: s = 2^e, skew = 2^e, kurtosis = 5.0 -> 1 - 2^(2e) + 2^(2e) = 1.0
        r_one = dsr_ls(big, 10, n_obs=100, skew=big, kurtosis=5.0)
        assert r_one.sr_se == pytest.approx(math.sqrt(1.0 / 99.0), rel=1e-12)

    @settings(max_examples=12, derandomize=True, deadline=None, database=None)
    @given(
        scale_exp=st.sampled_from([-300, -100, 0, 100, 200, 300]),
        dim=st.integers(min_value=1, max_value=6),
    )
    def test_prop_pass13b_effective_trials_scale_invariance(self, scale_exp: int, dim: int) -> None:
        """#1694 property: effective_trials_from_correlation(2^e * I_d) == d without warnings."""
        import warnings

        from mars_titan.v15.stats.certification_v15 import effective_trials_from_correlation

        mat = math.ldexp(1.0, scale_exp) * np.eye(dim, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            assert effective_trials_from_correlation(mat) == pytest.approx(float(dim), rel=1e-12)
