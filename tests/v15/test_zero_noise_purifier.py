"""Exhaustive test suite for V15 Zero-Noise Causal Signal Purification & Pattern Coverage Gate.

Covers:
1. Bit-exact ``0.000e+00`` future-mutation invariance across RMT MP denoiser, FFD fractional
   differentiation, purged min-d selection, one-sided Hampel/MAD, stale-quote detector,
   Roll bounce estimator, ``FeaturePurityGateV15``, and ``ZeroNoisePurifierPipelineV15``,
   PLUS positive-control proof that two-sided centered Hampel FAILS the exact same probe.
2. RMT Marchenko-Pastur spectral recovery (rank-3 factors, bulk shrinkage ``< lambda_+``,
   full ``N x N`` rank preservation, PSD, trace error ``<= 1e-12``, ``q > 1`` high-dim,
   pure-noise null, and large-offset stability).
3. FFD fractional differentiation & clean-room FP64 ADF/KPSS (zero ``statsmodels`` import,
   stationarity with ``d* in (0.2, 0.7)`` and ``corr(ffd, price) > 0.85`` vs ``~0`` for ``d=1``,
   cancellation-free large-offset invariance).
4. Causal Hampel/MAD bad-tick quarantine, stale-quote flatline detection, and Roll (1984)
   bid-ask bounce spread recovery.
5. ``FeaturePurityGateV15`` across BOTH ``dataset_1926`` (5 eras + honest ``[ERA_ABSENT]=-1``
   pre-1992) and ``dataset_2000``: 100% rejection of pure noise, constant, NaN/Inf, saturated
   ``|z|>=8``, redundant duplicates, era-unstable, target-leaking, and future-leaking channels;
   non-destructive ``mode="tag_only"`` default + ``mode="quarantine_corrupt"`` exclusion.
6. ``DualDatasetPatternCoverageMatrix`` 7 domains x 12 horizons x (1926 + 2000 US/CN/CRYPTO)
   completeness, orthogonality, pre-1992 honesty, Shiller ``+4M`` lag, and Mode A hard seal.
7. Connected ``ZeroNoisePurifierPipelineV15 -> PurgedScalerV15`` E2E causal chain verification.
"""

from __future__ import annotations

import ast
import datetime as dt
import inspect
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.horizon_labels import (
    CANONICAL_12_HORIZON_CODES,
    NS_PER_DAY,
    HorizonSlot12,
    is_intraday_horizon,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INTRADAY_ERA_START_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    HorizonId,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.zero_noise_purifier import (
    ALL_7_ALPHA_DOMAINS,
    MODERN_2000_START_TS_NS,
    SHILLER_CAPE_MIN_LAG_NS,
    AlphaDomain,
    CellEmpiricalEvidence,
    CoverageEvidenceStatus,
    DualDatasetPatternCoverageMatrix,
    FeaturePurityGateConfig,
    FeaturePurityGateV15,
    PatternCoverageEntry,
    ZeroNoisePurifierPipelineV15,
    _canonical_cell_min_start_ts_ns,
    _mp_theoretical_pdf_fp64,
    _normalize_canonical_horizon_code_12,
    adf_test_fp64,
    causal_hampel_mad_filter_fp64,
    centered_hampel_positive_control_leaky_fp64,
    compute_empirical_evidence_from_arrays,
    compute_ffd_weights_fp64,
    detect_stale_quotes_and_flatlines_causal_fp64,
    estimate_roll_bid_ask_bounce_causal_fp64,
    find_min_d_purged_fp64,
    fracdiff_ffd_causal_fp64,
    kpss_test_fp64,
    marchenko_pastur_support_fp64,
    newey_west_hac_mean_test_fp64,
    rmt_denoise_feature_matrix_causal_fp64,
    rmt_mp_denoise_causal_fp64,
    rmt_mp_denoise_rolling_causal_fp64,
    verify_empirical_coverage,
)
from mars_titan.v15.stats.purged_scaler_v15 import PurgedScalerV15


def _utc_ns(year: int, month: int, day: int) -> int:
    delta = dt.datetime(year, month, day, tzinfo=dt.UTC) - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return int(delta.days) * NS_PER_DAY


def _max_abs_diff_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Return exact max abs diff while strictly rejecting ANY NaN/Inf/finite mask mismatch."""
    assert np.array_equal(np.isnan(a), np.isnan(b)), "NaN pattern changed under future mutation!"
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), "Finite mask changed under mutation!"
    assert np.array_equal(np.isposinf(a), np.isposinf(b)), "+Inf mask changed under mutation!"
    assert np.array_equal(np.isneginf(a), np.isneginf(b)), "-Inf mask changed under mutation!"
    fin = np.isfinite(a)
    if not bool(np.any(fin)):
        return 0.0
    return float(np.max(np.abs(a[fin] - b[fin])))


# ---------------------------------------------------------------------------
# 1. Bit-Exact 0.000e+00 Future-Mutation Invariance & Positive Control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["constant_residual", "rie", "hybrid_rie"])
@pytest.mark.parametrize("exclude_current", [False, True])
def test_rmt_mp_denoise_zero_future_mutation_drift(method: str, exclude_current: bool) -> None:
    """Mutating any returns at ``t > split`` yields literal ``0.000e+00`` drift on RMT denoiser."""
    rng = np.random.default_rng(101)
    t_len, n_assets = 260, 20
    t_split = 180
    factors = rng.standard_normal((t_len, 3))
    loadings = rng.standard_normal((3, n_assets)) * np.array([[1.2], [0.8], [0.5]])
    base = factors @ loadings + rng.standard_normal((t_len, n_assets)) * 0.6

    mut = base.copy()
    mut[t_split + 1 :] = mut[t_split + 1 :] * (-23.7) + 9999.0

    r_base = rmt_mp_denoise_causal_fp64(
        base, end_idx=t_split, window=120, exclude_current=exclude_current, method=method
    )
    r_mut = rmt_mp_denoise_causal_fp64(
        mut, end_idx=t_split, window=120, exclude_current=exclude_current, method=method
    )

    assert _max_abs_diff_exact(r_base.cov_denoised, r_mut.cov_denoised) == 0.0
    assert _max_abs_diff_exact(r_base.corr_denoised, r_mut.corr_denoised) == 0.0
    assert _max_abs_diff_exact(r_base.denoised_eigenvalues, r_mut.denoised_eigenvalues) == 0.0
    assert r_base.lambda_plus == r_mut.lambda_plus
    assert r_base.n_signal_factors == r_mut.n_signal_factors

    # Also verify full-rank rolling causal feature matrix denoiser has 0.000e+00 future drift
    feat_base = rmt_denoise_feature_matrix_causal_fp64(base, window=80, min_obs=40, method=method)
    feat_mut = rmt_denoise_feature_matrix_causal_fp64(mut, window=80, min_obs=40, method=method)
    assert feat_base.shape == base.shape
    assert _max_abs_diff_exact(feat_base[: t_split + 1], feat_mut[: t_split + 1]) == 0.0


def test_ffd_and_min_d_purged_zero_future_mutation_drift() -> None:
    """Mutating prices at ``t > split`` yields literal ``0.000e+00`` drift on FFD & min-d."""
    rng = np.random.default_rng(202)
    t_len = 1800
    t_split = 1400
    base_px = np.cumsum(rng.standard_normal(t_len) * 0.015) + 4.5
    mut_px = base_px.copy()
    mut_px[t_split + 1 :] = mut_px[t_split + 1 :] * (-11.0) + 5000.0

    # Fixed-width FFD on 1D and 2D
    ffd_base = fracdiff_ffd_causal_fp64(base_px, 0.45, thresh=1e-4)
    ffd_mut = fracdiff_ffd_causal_fp64(mut_px, 0.45, thresh=1e-4)
    assert _max_abs_diff_exact(ffd_base[: t_split + 1], ffd_mut[: t_split + 1]) == 0.0

    base_2d = np.column_stack([base_px, base_px * 1.5 + 0.2])
    mut_2d = base_2d.copy()
    mut_2d[t_split + 1 :] += 12345.0
    ffd2_base = fracdiff_ffd_causal_fp64(base_2d, 0.40, thresh=1e-4)
    ffd2_mut = fracdiff_ffd_causal_fp64(mut_2d, 0.40, thresh=1e-4)
    assert _max_abs_diff_exact(ffd2_base[: t_split + 1], ffd2_mut[: t_split + 1]) == 0.0

    # Purged min-d selection: mutating inside purge+embargo AND validation gives 0.0 drift!
    mut_purge = base_px.copy()
    mut_purge[t_split - 25 :] = -99999.0
    sel_base = find_min_d_purged_fp64(
        base_px, train_end_idx=t_split, purge_gap=20, embargo=5, thresh=1e-4
    )
    sel_mut = find_min_d_purged_fp64(
        mut_purge, train_end_idx=t_split, purge_gap=20, embargo=5, thresh=1e-4
    )
    assert sel_base.d_star == sel_mut.d_star
    assert sel_base.adf_result.t_stat == sel_mut.adf_result.t_stat
    assert sel_base.corr_with_original == sel_mut.corr_with_original
    assert _max_abs_diff_exact(sel_base.weights, sel_mut.weights) == 0.0


@pytest.mark.parametrize("quarantine_mode", ["soft_clip", "median", "nan"])
@pytest.mark.parametrize("recursive_clean", [False, True])
def test_hampel_mad_causal_zero_drift_and_centered_positive_control_fails(
    quarantine_mode: str,
    recursive_clean: bool,
) -> None:
    """One-sided Hampel has literal ``0.000e+00`` future drift; centered Hampel MUST FAIL!"""
    rng = np.random.default_rng(303)
    t_len = 200
    t_split = 120
    base = rng.normal(0.0, 1.0, size=t_len)
    # Place a borderline value near t_split so centered window shift triggers clear leak!
    base[t_split - 2] = 6.5

    mut = base.copy()
    mut[t_split + 1 :] = 100.0  # massive future regime shift

    # Causal one-sided Hampel: literal 0.000e+00 drift on <= t_split
    c_base = causal_hampel_mad_filter_fp64(
        base,
        window=21,
        n_sigma=4.0,
        quarantine_mode=quarantine_mode,
        recursive_clean=recursive_clean,
    )
    c_mut = causal_hampel_mad_filter_fp64(
        mut,
        window=21,
        n_sigma=4.0,
        quarantine_mode=quarantine_mode,
        recursive_clean=recursive_clean,
    )
    assert _max_abs_diff_exact(c_base.filtered[: t_split + 1], c_mut.filtered[: t_split + 1]) == 0.0
    assert _max_abs_diff_exact(c_base.robust_z[: t_split + 1], c_mut.robust_z[: t_split + 1]) == 0.0
    assert np.array_equal(c_base.outlier_mask[: t_split + 1], c_mut.outlier_mask[: t_split + 1])

    # Positive control: two-sided centered Hampel MUST leak future shock into <= t_split!
    cent_base = centered_hampel_positive_control_leaky_fp64(base, half_window=10, n_sigma=4.0)
    cent_mut = centered_hampel_positive_control_leaky_fp64(mut, half_window=10, n_sigma=4.0)
    centered_past_drift = float(np.max(np.abs(cent_base[: t_split + 1] - cent_mut[: t_split + 1])))
    assert centered_past_drift > 1.0, (
        f"Positive control failed: centered Hampel drift was only {centered_past_drift:.3e}"
    )


def test_stale_quotes_and_roll_bounce_zero_future_mutation_drift() -> None:
    """Stale-quote detector and Roll bounce estimator have literal ``0.000e+00`` future drift."""
    rng = np.random.default_rng(404)
    t_len = 240
    t_split = 150
    mid = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=t_len)))
    bounce = rng.choice([-1.0, 1.0], size=t_len) * 0.005
    px = mid * np.exp(bounce)
    px[40:46] = px[40]  # 5-bar flatline

    px_mut = px.copy()
    px_mut[t_split + 1 :] = 5000.0

    sq_base = detect_stale_quotes_and_flatlines_causal_fp64(px, min_stale_run=3)
    sq_mut = detect_stale_quotes_and_flatlines_causal_fp64(px_mut, min_stale_run=3)
    assert np.array_equal(
        sq_base.flatline_run_length[: t_split + 1], sq_mut.flatline_run_length[: t_split + 1]
    )
    assert np.array_equal(sq_base.is_stale[: t_split + 1], sq_mut.is_stale[: t_split + 1])

    rb_base = estimate_roll_bid_ask_bounce_causal_fp64(px, window=42, min_obs=12)
    rb_mut = estimate_roll_bid_ask_bounce_causal_fp64(px_mut, window=42, min_obs=12)
    assert (
        _max_abs_diff_exact(
            rb_base.effective_spread[: t_split + 1], rb_mut.effective_spread[: t_split + 1]
        )
        == 0.0
    )
    assert (
        _max_abs_diff_exact(rb_base.lag1_autocov[: t_split + 1], rb_mut.lag1_autocov[: t_split + 1])
        == 0.0
    )


# ---------------------------------------------------------------------------
# 2. RMT Marchenko-Pastur Spectral Recovery, Full-Rank & PSD/Trace Invariants
# ---------------------------------------------------------------------------


def test_rmt_mp_rank3_spectral_recovery_psd_and_trace_preservation() -> None:
    """RMT MP recovers rank-3 factor eigenvalues, shrinks bulk < lam_+, preserves PSD & trace."""
    rng = np.random.default_rng(42)
    t_len, n_assets = 800, 40
    # Construct exact homoscedastic rank-3 factor model (equal R^2 = 0.60, noise sigma^2 = 0.40)
    u_mat, _ = np.linalg.qr(rng.standard_normal((n_assets, 3)))
    f_scales = np.sqrt(np.array([0.32, 0.18, 0.10]) * (n_assets / 3.0))
    loadings = u_mat * f_scales[None, :]
    row_r2 = np.sum(loadings * loadings, axis=1, keepdims=True)
    loadings = loadings * np.sqrt(0.60 / row_r2)
    rets = rng.standard_normal((t_len, 3)) @ loadings.T + rng.standard_normal(
        (t_len, n_assets)
    ) * np.sqrt(0.40)
    # Assign heterogeneous asset volatilities to test covariance trace preservation too
    asset_vols = np.linspace(0.01, 0.04, n_assets)
    rets = rets * asset_vols[None, :]

    for method in ("constant_residual", "rie", "hybrid_rie"):
        res = rmt_mp_denoise_causal_fp64(rets, method=method, preserve_unit_diagonal=True)
        # Exact rank-3 factor detection
        assert res.n_signal_factors == 3, (
            f"{method}: expected 3 factors, got {res.n_signal_factors}"
        )
        # Fitted sigma^2 accurately tracks true idiosyncratic variance 0.40
        assert 0.25 <= res.sigma_sq <= 0.60
        expected_lp = res.sigma_sq * ((1.0 + np.sqrt(n_assets / (t_len - 1))) ** 2)
        assert abs(res.lambda_plus - expected_lp) <= 1e-14

        # Top-3 factor eigenvalues recovered cleanly (> lambda_+) and bulk shrunk < lambda_+
        assert np.all(res.denoised_eigenvalues[:3] > res.lambda_plus)
        assert float(np.max(res.denoised_eigenvalues[3:])) < res.lambda_plus
        rel_spike_err = (
            np.abs(res.denoised_eigenvalues[:3] - res.raw_eigenvalues[:3])
            / (res.raw_eigenvalues[:3])
        )
        assert float(np.max(rel_spike_err)) < 0.08

        # Exact PSD, FULL N x N rank (SIN REDUCIR!), unit diagonal & trace preservation <= 1e-12
        assert res.is_psd
        assert res.min_corr_eigenvalue > 0.0
        assert res.min_cov_eigenvalue > 0.0
        assert np.linalg.matrix_rank(res.corr_denoised) == n_assets
        assert np.linalg.matrix_rank(res.cov_denoised) == n_assets
        assert float(np.max(np.abs(np.diag(res.corr_denoised) - 1.0))) <= 1e-12
        assert res.trace_corr_abs_error <= 1e-12
        assert res.trace_cov_abs_error <= 1e-12
        # Symmetry check
        assert float(np.max(np.abs(res.corr_denoised - res.corr_denoised.T))) <= 1e-14
        assert float(np.max(np.abs(res.cov_denoised - res.cov_denoised.T))) <= 1e-14

    # Without diagonal rescaling, constant_residual preserves top-3 spikes to <= 1e-12 verbatim!
    res_spec = rmt_mp_denoise_causal_fp64(
        rets, method="constant_residual", preserve_unit_diagonal=False
    )
    spike_diff = float(
        np.max(np.abs(res_spec.denoised_eigenvalues[:3] - res_spec.raw_eigenvalues[:3]))
    )
    assert spike_diff <= 1e-12
    # All 37 noise bulk eigenvalues collapse to exact constant average < lambda_+
    assert float(np.ptp(res_spec.denoised_eigenvalues[3:])) <= 1e-12
    assert float(res_spec.denoised_eigenvalues[3]) < res_spec.lambda_plus
    assert res_spec.trace_corr_abs_error <= 1e-12
    assert res_spec.trace_cov_abs_error <= 1e-12


def test_rmt_mp_highdim_q_gt_1_white_noise_and_adversarial_inputs() -> None:
    """Verify RMT handles q = N/T > 1, pure white noise, rolling mode, large offset & dead asset."""
    rng = np.random.default_rng(77)

    # Pure white noise -> 0 signal spikes
    noise = rng.standard_normal((700, 35))
    res_n = rmt_mp_denoise_causal_fp64(noise, method="constant_residual")
    assert res_n.n_signal_factors == 0
    assert res_n.trace_corr_abs_error <= 1e-12
    assert res_n.is_psd

    # High-dimensional q_eff = 60 / (41 - 1) = 1.5 > 1 (raw sample cov is rank-deficient!)
    u_hi, _ = np.linalg.qr(rng.standard_normal((60, 3)))
    l_hi = u_hi * np.sqrt(np.array([15.0, 9.0, 6.0]))[None, :]
    x_hi = rng.standard_normal((41, 3)) @ l_hi.T + rng.standard_normal((41, 60)) * 0.6
    res_hi = rmt_mp_denoise_causal_fp64(x_hi, method="constant_residual")
    assert res_hi.q_ratio == pytest.approx(1.5, abs=1e-15)
    assert res_hi.n_signal_factors == 3
    assert res_hi.is_psd
    assert res_hi.min_corr_eigenvalue > 0.0
    assert np.linalg.matrix_rank(res_hi.corr_denoised) == 60
    assert res_hi.trace_corr_abs_error <= 1e-12

    # Adversarial large constant offset (+1e7) + dead constant asset (col 0)
    x_adv = noise.copy() + 1e7
    x_adv[:, 0] = 42.0
    res_adv = rmt_mp_denoise_causal_fp64(x_adv, method="constant_residual")
    assert res_adv.n_active_assets == 34
    assert np.all(np.isfinite(res_adv.cov_denoised))
    assert np.all(np.isfinite(res_adv.corr_denoised))
    assert res_adv.trace_corr_abs_error <= 1e-12
    assert res_adv.trace_cov_abs_error <= 1e-12

    # Rolling helper
    roll_map = rmt_mp_denoise_rolling_causal_fp64(noise[:120, :10], window=50, step=25)
    assert set(roll_map.keys()) == {50, 75, 100}
    assert all(r.is_psd and r.trace_corr_abs_error <= 1e-12 for r in roll_map.values())


# ---------------------------------------------------------------------------
# 3. FFD Fractional Differentiation & Clean-Room FP64 ADF / KPSS
# ---------------------------------------------------------------------------


def test_ffd_weights_clean_room_adf_and_random_walk_min_d() -> None:
    """Clean-room ADF (zero statsmodels) selects d* in (0.2, 0.7) with corr > 0.85 vs ~0 for d=1."""
    # Exact recurrence checks
    w0 = compute_ffd_weights_fp64(0.0, thresh=1e-5)
    assert np.array_equal(w0, np.array([1.0]))
    w1 = compute_ffd_weights_fp64(1.0, thresh=1e-5)
    assert np.allclose(w1, np.array([1.0, -1.0]), atol=1e-15)
    w_half = compute_ffd_weights_fp64(0.5, thresh=1e-4)
    assert w_half[0] == 1.0
    assert abs(w_half[1] - (-0.5)) <= 1e-15
    assert abs(w_half[2] - (-0.125)) <= 1e-15
    assert abs(w_half[-1]) >= 1e-4

    # Clean-room ADF & KPSS on random walk vs white noise (no statsmodels imported!)
    rng = np.random.default_rng(1234)
    rw = np.cumsum(rng.standard_normal(3600) * 0.01) + 5.0
    wn = rng.standard_normal(1000)

    adf_rw = adf_test_fp64(rw[:3000])
    adf_wn = adf_test_fp64(wn)
    kpss_rw = kpss_test_fp64(rw[:3000])
    kpss_wn = kpss_test_fp64(wn)

    assert not adf_rw.is_stationary_5pct
    assert not kpss_rw.is_stationary_5pct
    assert adf_wn.is_stationary_1pct and adf_wn.t_stat < -15.0
    assert kpss_wn.is_stationary_5pct

    # Purged min-d selection on random walk with thresh=1e-5
    sel = find_min_d_purged_fp64(
        rw,
        train_end_idx=3100,
        purge_gap=20,
        embargo=5,
        thresh=1e-5,
    )
    assert sel.achieved_stationarity
    assert 0.2 < sel.d_star < 0.7, f"Expected d* in (0.2, 0.7), got {sel.d_star}"
    assert sel.adf_result.t_stat < sel.adf_result.critical_5pct
    assert sel.corr_with_original > 0.85, (
        f"Expected corr(ffd, price) > 0.85, got {sel.corr_with_original:.4f}"
    )

    # Compare memory loss against standard first difference d = 1.0
    train_eff = rw[: sel.train_effective_end_idx]
    ffd_d1 = fracdiff_ffd_causal_fp64(train_eff, 1.0, thresh=1e-5)
    ok1 = np.isfinite(ffd_d1)
    corr_d1 = float(np.corrcoef(ffd_d1[ok1], train_eff[ok1])[0, 1])
    assert abs(corr_d1) < 0.10, f"Expected ~0.0 corr for d=1, got {corr_d1:.4f}"

    # Verify ZERO statsmodels/arch dependency (both static AST and fresh clean-room subprocess,
    # immune to shared pytest-xdist worker sys.modules pollution from unrelated tests).
    znp_path = Path(inspect.getfile(adf_test_fp64))
    znp_mod = adf_test_fp64.__module__
    znp_tree = ast.parse(znp_path.read_text(encoding="utf-8"), filename=str(znp_path))
    for node in ast.walk(znp_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("statsmodels", "arch")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in ("statsmodels", "arch")
    probe = (
        "import sys, numpy as np\n"
        f"from {znp_mod} import (\n"
        "    adf_test_fp64, kpss_test_fp64, find_min_d_purged_fp64,\n"
        ")\n"
        "rng = np.random.default_rng(7)\n"
        "x = np.cumsum(rng.standard_normal(400) * 0.01) + 5.0\n"
        "adf_test_fp64(x); kpss_test_fp64(x)\n"
        "find_min_d_purged_fp64(x, train_end_idx=350, purge_gap=5, embargo=2, thresh=1e-4)\n"
        "assert 'statsmodels' not in sys.modules and 'arch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"Clean-room purifier check failed:\n{proc.stderr}"

    # Adversarial large-offset cancellation invariance (+1e8)
    offset = 1e8
    w_star = compute_ffd_weights_fp64(sel.d_star, thresh=1e-4)
    ffd_base = fracdiff_ffd_causal_fp64(rw[:1200], sel.d_star, thresh=1e-4)
    ffd_shift = fracdiff_ffd_causal_fp64(rw[:1200] + offset, sel.d_star, thresh=1e-4)
    ok_s = np.isfinite(ffd_base)
    expected_shift = float(np.sum(w_star)) * offset
    rel_err = float(np.max(np.abs((ffd_shift[ok_s] - ffd_base[ok_s]) - expected_shift))) / max(
        abs(expected_shift), 1.0
    )
    assert rel_err < 1e-11


# ---------------------------------------------------------------------------
# 4. Causal Hampel/MAD, Stale-Quote Flatline & Roll Bid-Ask Bounce
# ---------------------------------------------------------------------------


def test_causal_hampel_stale_quotes_and_roll_bounce_recovery() -> None:
    """Verify bad-tick detection, soft quarantine, flatline runs & Roll spread recovery."""
    rng = np.random.default_rng(505)
    clean = rng.normal(10.0, 0.5, size=300)
    corrupted = clean.copy()
    bad_idx = [50, 125, 220]
    corrupted[50] = 10.0 + 40.0  # +80 sigma
    corrupted[125] = 10.0 - 35.0  # -70 sigma
    corrupted[220] = 10.0 + 25.0  # +50 sigma

    res_soft = causal_hampel_mad_filter_fp64(
        corrupted, window=25, n_sigma=5.0, quarantine_mode="soft_clip", soft_slack=1.0
    )
    for idx in bad_idx:
        assert bool(res_soft.outlier_mask[idx]), f"Failed to detect bad tick at {idx}"
        # Soft quarantine bounds magnitude cleanly and preserves sign
        assert abs(res_soft.filtered[idx] - res_soft.rolling_median[idx]) <= (
            6.05 * res_soft.rolling_scale[idx]
        )
        assert np.sign(res_soft.filtered[idx] - res_soft.rolling_median[idx]) == np.sign(
            corrupted[idx] - res_soft.rolling_median[idx]
        )

    # Clean non-outlier entries stay bit-exact untouched
    clean_mask = ~res_soft.outlier_mask
    assert np.array_equal(res_soft.filtered[clean_mask], corrupted[clean_mask])

    res_nan = causal_hampel_mad_filter_fp64(
        corrupted, window=25, n_sigma=5.0, quarantine_mode="nan"
    )
    assert all(np.isnan(res_nan.filtered[i]) for i in bad_idx)

    # Stale-quote / flatline run detector
    px = 100.0 + np.cumsum(rng.normal(0.0, 0.5, size=100))
    px[30:36] = px[30]  # 5 unchanged consecutive bars (run_len = 1,2,3,4,5 at 31..35)
    sq = detect_stale_quotes_and_flatlines_causal_fp64(px, min_stale_run=3)
    assert sq.max_run_length == 5
    assert list(np.flatnonzero(sq.is_stale)) == [33, 34, 35]

    # Roll (1984) bid-ask bounce recovery: log-price = true_mid + c * q_t (c=0.005 => s=0.010)
    n_roll = 1200
    true_c = 0.005
    log_mid = np.cumsum(rng.normal(0.0, 0.002, size=n_roll))
    q_dir = rng.choice([-1.0, 1.0], size=n_roll)
    obs_px = 100.0 * np.exp(log_mid + true_c * q_dir)
    rb = estimate_roll_bid_ask_bounce_causal_fp64(obs_px, window=400, min_obs=100)
    est_spread = float(np.nanmedian(rb.effective_spread[450:]))
    assert abs(est_spread - 2.0 * true_c) < 0.002, (
        f"Expected Roll effective spread ~{2.0 * true_c:.4f}, got {est_spread:.4f}"
    )
    assert float(np.mean(rb.is_bounce_regime[450:])) > 0.95
    assert float(np.nanmedian(rb.noise_variance_share[450:])) > 0.70

    # Smooth positive-autocorrelation drift has zero Roll bounce spread
    trend_rets = np.full(120, 0.001) + rng.normal(0.0, 1e-5, size=120)
    # AR(1) with phi = +0.7 -> strictly positive lag-1 autocovariance
    ar_pos = np.zeros(200)
    for t in range(1, 200):
        ar_pos[t] = 0.7 * ar_pos[t - 1] + rng.normal(0.0, 0.01)
    rb_pos = estimate_roll_bid_ask_bounce_causal_fp64(
        ar_pos, is_returns=True, window=80, min_obs=20
    )
    assert float(np.nanmedian(rb_pos.effective_spread[90:])) == 0.0
    assert trend_rets.size == 120


# ---------------------------------------------------------------------------
# 5. FeaturePurityGateV15 (1926 & 2000, Anti-Noise, Redundancy, Leakage, Non-Destructive)
# ---------------------------------------------------------------------------


def _build_synthetic_panel(
    *,
    dataset_era: str,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], int]:
    """Build deterministic multi-era panel with clean alphas + all corrupt/noise/leak archetypes."""
    rng = np.random.default_rng(seed)
    n_assets = 24
    if dataset_era == "dataset_1926":
        # 50 sessions per era x 5 canonical eras = 250 sessions spanning 1926..2023 (< 2024!)
        era_anchors = [
            _utc_ns(1930, 1, 1),
            _utc_ns(1960, 1, 1),
            _utc_ns(1985, 1, 1),
            _utc_ns(2005, 1, 1),
            _utc_ns(2016, 1, 1),
        ]
        ts_list = [a + k * NS_PER_DAY for a in era_anchors for k in range(50)]
        ts_ns = np.asarray(ts_list, dtype=np.int64)
        t_len = ts_ns.shape[0]
        val_start = 225  # Last 25 sessions in 2012-2023 as validation
    else:
        # 240 sessions across 2000-2012 & 2012-2023 (< 2024!)
        era_anchors = [_utc_ns(2003, 1, 1), _utc_ns(2015, 1, 1)]
        ts_list = [a + k * NS_PER_DAY for a in era_anchors for k in range(120)]
        ts_ns = np.asarray(ts_list, dtype=np.int64)
        t_len = ts_ns.shape[0]
        val_start = 200

    sessions = np.arange(t_len, dtype=np.int64)

    # 3 orthogonal causal alpha drivers
    a0 = rng.standard_normal((t_len, n_assets))
    a1 = rng.standard_normal((t_len, n_assets))
    a2 = rng.standard_normal((t_len, n_assets))
    eps_y = rng.standard_normal((t_len, n_assets))
    # Targets have realistic moderate IC (~0.20..0.30) with each orthogonal alpha
    targets = 0.30 * a0 + 0.25 * a1 - 0.22 * a2 + 0.85 * eps_y

    # Construct 12 channels testing every purity gate rule:
    # 0: clean_alpha_0 (strongest orthogonal alpha, survives)
    ch_a0 = a0 + 0.10 * rng.standard_normal((t_len, n_assets))
    # 1: clean_alpha_1 (orthogonal alpha, survives)
    ch_a1 = a1 + 0.10 * rng.standard_normal((t_len, n_assets))
    # 2: clean_alpha_2 (orthogonal negative-IC alpha; on 1926 mark pre-1992 ERA_ABSENT=-1!)
    ch_a2 = a2 + 0.10 * rng.standard_normal((t_len, n_assets))
    # 3: redundant_dup_of_a0 (|rho| > 0.90 with a0 but strictly noisier / lower purged IC-IR)
    ch_dup = ch_a0 + 0.30 * rng.standard_normal((t_len, n_assets))
    # 4..6: 3 pure white-noise placebo channels
    ch_wn0 = rng.standard_normal((t_len, n_assets))
    ch_wn1 = rng.standard_normal((t_len, n_assets))
    ch_wn2 = rng.standard_normal((t_len, n_assets))
    # 7: constant zero-variance channel
    ch_const = np.full((t_len, n_assets), 3.14159, dtype=np.float64)
    # 8: excessive NaN (> 20%) channel
    ch_nan = a0.copy()
    ch_nan[::4, :] = np.nan
    # 9: Inf-contaminated channel
    ch_inf = a1.copy()
    ch_inf[10, 0] = np.inf
    # 10: hard-saturated |z| >= 8 channel (25% pinned at +9.0 / -9.0)
    ch_sat = a0.copy()
    ch_sat[::4, :12] = 9.0
    ch_sat[::4, 12:] = -9.0
    # 11: target-leaking channel (|IC| > 0.90)
    ch_target_leak = targets + 0.05 * rng.standard_normal((t_len, n_assets))
    # 12: era-unstable channel (positive IC in first half of eras, negative IC in second half!)
    ch_era_flip = a0.copy()
    half_ts = _utc_ns(1990, 1, 1) if dataset_era == "dataset_1926" else _utc_ns(2012, 1, 1)
    ch_era_flip[ts_ns >= half_ts] *= -1.0

    feats = np.stack(
        [
            ch_a0,
            ch_a1,
            ch_a2,
            ch_dup,
            ch_wn0,
            ch_wn1,
            ch_wn2,
            ch_const,
            ch_nan,
            ch_inf,
            ch_sat,
            ch_target_leak,
            ch_era_flip,
        ],
        axis=-1,
    )
    names = (
        "alpha_0",
        "alpha_1",
        "alpha_2_intraday",
        "dup_alpha_0_weaker",
        "white_noise_0",
        "white_noise_1",
        "white_noise_2",
        "const_dead",
        "excess_nan",
        "has_inf",
        "saturated_ge8",
        "target_leak_future",
        "era_flip_unstable",
    )

    presence = np.ones((t_len, n_assets, len(names)), dtype=np.int8)
    if dataset_era == "dataset_1926":
        # Honest [ERA_ABSENT]=-1 pre-1992 for intraday alpha_2_intraday (values NaN pre-1992!)
        pre92 = ts_ns < INTRADAY_ERA_START_TS_NS
        presence[pre92, :, 2] = -1
        feats[pre92, :, 2] = np.nan

    return feats, targets, sessions, ts_ns, presence, names, val_start


@pytest.mark.parametrize("dataset_era", ["dataset_1926", "dataset_2000"])
def test_feature_purity_gate_rejects_all_bad_channels_and_preserves_non_destructive_mode(
    dataset_era: str,
) -> None:
    """Gate flags 100% of noise/const/NaN/Inf/sat/dup/flip/leak & retains 100% genuine alphas."""
    feats, targets, sessions, ts_ns, presence, names, val_start = _build_synthetic_panel(
        dataset_era=dataset_era
    )

    # Default mode="tag_only" (100% non-destructive, SIN REDUCIR!)
    cfg = FeaturePurityGateConfig(
        dataset_era=dataset_era,
        data_mode=DataMode.MODE_A_PRE2024,
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_abs_ic=0.04,
        min_ic_ir=0.30,
        max_corr=0.70,
        placebo_permutations=25,
    )
    assert cfg.mode == "tag_only"

    gate = FeaturePurityGateV15(cfg)
    res = gate.evaluate(
        feats,
        targets,
        sessions,
        val_start_session=val_start,
        timestamps_ns=ts_ns,
        feature_names=names,
        presence_i8=presence,
    )

    # Exact retention of ONLY the 3 genuine orthogonal causal alpha channels!
    assert res.kept_names == ("alpha_0", "alpha_1", "alpha_2_intraday")
    assert set(res.rejected_names) == set(names) - {"alpha_0", "alpha_1", "alpha_2_intraday"}
    assert res.is_clean_mask.dtype == np.bool_
    assert res.is_clean_mask.tolist() == [i in (0, 1, 2) for i in range(len(names))]
    assert res.zero_downsampling_verified

    # Check exact rejection diagnostics per bad archetype
    by_name = {rep.channel_name: rep for rep in res.channel_reports}
    assert by_name["dup_alpha_0_weaker"].is_redundant_duplicate
    assert not by_name["dup_alpha_0_weaker"].is_corrupt_or_noise
    assert by_name["dup_alpha_0_weaker"].redundant_with == "alpha_0"
    assert abs(by_name["alpha_0"].ic_ir) > abs(by_name["dup_alpha_0_weaker"].ic_ir)
    assert any("REDUNDANT_CLUSTER" in r for r in by_name["dup_alpha_0_weaker"].rejection_reasons)

    for wn_name in ("white_noise_0", "white_noise_1", "white_noise_2"):
        assert by_name[wn_name].is_corrupt_or_noise
        assert by_name[wn_name].quality_weight == 0.0

    assert any("ZERO_VARIANCE" in r for r in by_name["const_dead"].rejection_reasons)
    assert any("EXCESS_NULL_RATE" in r for r in by_name["excess_nan"].rejection_reasons)
    assert any("INF_VALUES" in r for r in by_name["has_inf"].rejection_reasons)
    assert any("SATURATION_GE8" in r for r in by_name["saturated_ge8"].rejection_reasons)
    assert any(
        "TARGET_LEAKAGE_EXCESS_IC" in r for r in by_name["target_leak_future"].rejection_reasons
    )
    assert any("ERA_INSTABILITY" in r for r in by_name["era_flip_unstable"].rejection_reasons)

    # Multi-era check on 1926 (5 eras for daily alpha_0; modern eras for intraday alpha_2)
    if dataset_era == "dataset_1926":
        assert by_name["alpha_0"].era_n_observed == 5
        assert by_name["alpha_0"].era_sign_consistency == 1.0
        # Pre-1992 [ERA_ABSENT]=-1 did NOT trigger EXCESS_NULL_RATE on alpha_2_intraday!
        assert by_name["alpha_2_intraday"].null_rate == 0.0
    else:
        assert by_name["alpha_0"].era_n_observed == 2

    # Non-destructive default transform (mode="tag_only") preserves FULL (T, N, F) shape!
    tagged_out = gate.transform(feats)
    assert tagged_out.shape == feats.shape
    bundle = gate.tag_and_quarantine(feats)
    assert bundle["features"].shape == feats.shape
    assert np.all(bundle["quality_weight"][[0, 1, 2]] > 0.25)
    assert np.all(bundle["quality_weight"][[4, 5, 6, 7, 8, 9, 10, 11, 12]] == 0.0)
    # Non-destructive tag_only preserves redundant duplicate with shared cluster weight > 0
    assert bundle["quality_weight"][3] > 0.0

    # Explicit mode="quarantine_corrupt" drops flagged channels while preserving 100% rows/assets
    quar_out = gate.transform(feats, mode="quarantine_corrupt")
    assert quar_out.shape == (feats.shape[0], feats.shape[1], 3)

    # Purged-train isolation: mutating validation & purge/embargo rows gives 0.000e+00 drift!
    feats_mut = feats.copy()
    targets_mut = targets.copy()
    feats_mut[val_start - 10 :] = -7777.0
    targets_mut[val_start - 10 :] = 9999.0
    res_mut = FeaturePurityGateV15(cfg).evaluate(
        feats_mut,
        targets_mut,
        sessions,
        val_start_session=val_start,
        timestamps_ns=ts_ns,
        feature_names=names,
        presence_i8=presence,
    )
    assert res_mut.retained_train_sessions_sha256 == res.retained_train_sessions_sha256
    assert res_mut.kept_indices == res.kept_indices
    assert _max_abs_diff_exact(res_mut.quality_weight, res.quality_weight) == 0.0
    for r1, r2 in zip(res.channel_reports, res_mut.channel_reports, strict=True):
        if np.isfinite(r1.mean_rank_ic):
            assert r1.mean_rank_ic == r2.mean_rank_ic
            assert r1.ic_ir == r2.ic_ir
            assert r1.hac_p_value == r2.hac_p_value


def test_feature_purity_gate_catches_subtle_future_leaking_builder_and_enforces_seals() -> None:
    """Future-mutation probe catches a subtle lookahead builder even when |IC| is moderate."""
    rng = np.random.default_rng(606)
    t_len, n_assets = 200, 16
    raw = rng.standard_normal((t_len, n_assets))
    sessions = np.arange(t_len, dtype=np.int64)
    ts_ns = np.array([_utc_ns(2015, 1, 1) + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
    targets = 0.25 * raw + 0.90 * rng.standard_normal((t_len, n_assets))

    def mixed_builder(inp: np.ndarray) -> np.ndarray:
        # ch 0: strictly causal
        c0 = inp.copy()
        # ch 1: subtle lookahead leak (mixes 1% of t+1 into t -> moderate IC, MUST be caught!)
        c1 = inp.copy()
        c1[:-1] = 0.99 * inp[:-1] + 0.01 * inp[1:]
        return np.stack([c0, c1], axis=-1)

    built = mixed_builder(raw)
    cfg = FeaturePurityGateConfig(
        dataset_era="dataset_2000",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        max_corr=0.99,  # disable redundancy filter to isolate future-mutation probe
    )
    res = FeaturePurityGateV15(cfg).evaluate(
        built,
        targets,
        sessions,
        val_start_session=160,
        timestamps_ns=ts_ns,
        feature_names=("strict_causal", "subtle_future_leak"),
        feature_builder=mixed_builder,
        raw_inputs=raw,
    )
    assert res.kept_names == ("strict_causal",)
    assert res.channel_reports[0].future_mutation_max_drift == 0.0
    assert res.channel_reports[1].future_mutation_max_drift is not None
    assert res.channel_reports[1].future_mutation_max_drift > 0.0
    assert any("FUTURE_MUTATION_LEAKAGE" in r for r in res.channel_reports[1].rejection_reasons)

    # Fail-closed guardrails: zero purge, Mode A >= 2024, pre-2000 on dataset_2000
    with pytest.raises(ValueError, match="purge_gap_sessions"):
        FeaturePurityGateConfig(max_horizon_sessions=5, purge_gap_sessions=0)
    with pytest.raises(ValueError, match="embargo_sessions"):
        FeaturePurityGateConfig(max_horizon_sessions=5, purge_gap_sessions=5, embargo_sessions=0)

    ts_post2024 = ts_ns.copy()
    ts_post2024[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError):
        FeaturePurityGateV15(cfg).evaluate(
            built, targets, sessions, val_start_session=160, timestamps_ns=ts_post2024
        )

    ts_pre2000 = ts_ns.copy()
    ts_pre2000[0] = _utc_ns(1999, 12, 31)
    with pytest.raises(ValueError, match="dataset_2000 rejects pre-2000"):
        FeaturePurityGateV15(cfg).evaluate(
            built, targets, sessions, val_start_session=160, timestamps_ns=ts_pre2000
        )


def test_newey_west_hac_mean_test_autocorrelation_correction() -> None:
    """Newey-West HAC SE inflates properly under positive AR(1) autocorrelation."""
    rng = np.random.default_rng(707)
    n = 400
    x = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + rng.normal(0.0, 0.1)
    x = x + 0.05

    m0, sd0, se_lag0, _, _ = newey_west_hac_mean_test_fp64(x, maxlags=0)
    m5, _, se_lag5, t5, p5 = newey_west_hac_mean_test_fp64(x, maxlags=5)
    assert abs(m0 - m5) <= 1e-15
    assert se_lag5 > se_lag0 * 1.4
    assert abs(t5 - m5 / se_lag5) <= 1e-12
    assert 0.0 <= p5 <= 1.0
    assert sd0 > 0.0


# ---------------------------------------------------------------------------
# 6. DualDatasetPatternCoverageMatrix Completeness & Mode A Hard Rejection
# ---------------------------------------------------------------------------


def test_dual_dataset_pattern_coverage_matrix_complete_and_fail_closed(tmp_path: Path) -> None:
    """Schema-only vs authenticated empirical verification, Mode A seal, pre-1992 & Shiller +4M."""
    mat = DualDatasetPatternCoverageMatrix.build_canonical_v15(data_mode=DataMode.MODE_A_PRE2024)
    # Schema validation passes honestly as SCHEMA_ONLY (zero fabricated empirical claims!)
    rep_schema = mat.validate(require_empirical=False, raise_on_failure=True)

    assert rep_schema.passed
    assert rep_schema.schema_passed
    assert not rep_schema.empirical_passed
    assert rep_schema.evidence_status_summary == CoverageEvidenceStatus.SCHEMA_ONLY.value
    assert rep_schema.n_schema_only_cells == 336
    assert rep_schema.n_empirical_verified_cells == 0
    assert rep_schema.zero_downsampling_enforced is None
    assert rep_schema.full_rank_rmt_preserved is None
    assert rep_schema.n_domains == 7 == len(ALL_7_ALPHA_DOMAINS)
    assert rep_schema.n_horizons == 12 == len(CANONICAL_12_HORIZON_CODES)
    assert rep_schema.n_datasets == 2
    assert rep_schema.dataset_1926_cells_covered == 7 * 12  # 84
    assert rep_schema.dataset_2000_cells_covered == 3 * 7 * 12  # 252 (US + CN + CRYPTO)
    assert rep_schema.n_entries == 336
    assert rep_schema.dataset_2000_markets_covered == ("US_EQ", "CN_A", "CRYPTO_24X7")
    assert rep_schema.pre_1992_intraday_era_absent_honest
    assert rep_schema.shiller_4m_lag_verified
    assert rep_schema.orthogonal_domains_verified
    assert rep_schema.mode_a_seal_verified
    assert len(rep_schema.schema_sha256) == 64
    assert mat.to_dict(require_empirical=False)["schema_passed"] is True
    assert mat.to_dict(require_empirical=True)["passed"] is False

    # Requiring empirical evidence on SCHEMA_ONLY matrix MUST FAIL closed (P1-21)!
    rep_req_emp = mat.validate(require_empirical=True, raise_on_failure=False)
    assert not rep_req_emp.passed
    assert not rep_req_emp.empirical_passed
    assert len(rep_req_emp.empirical_violations) == 336

    # P1-21: Synthetic unauthenticated hashes (like "a"*64) MUST be rejected fail-closed!
    e_first = mat.entries[0]
    first_key = (e_first.dataset_era, e_first.market_id, e_first.domain, e_first.horizon_code)
    forged_ev = CellEmpiricalEvidence(
        n_observations=1000,
        n_source_rows=1000,
        n_retained_rows=1000,
        observed_min_ts_ns=e_first.min_ts_ns,
        observed_max_ts_ns=e_first.max_ts_ns,
        observed_max_label_avail_ts_ns=e_first.max_label_avail_ts_ns,
        measured_max_pairwise_corr=0.32,
        rmt_active_rank=4,
        rmt_active_assets=4,
        evidence_sha256="a" * 64,
    )
    assert not forged_ev.is_verifier_authenticated(expected_key=first_key)
    with pytest.raises(ValueError, match="Unauthenticated"):
        mat.with_empirical_evidence({first_key: forged_ev})
    with pytest.raises(ValueError, match="Unauthenticated"):
        verify_empirical_coverage(mat, {first_key: forged_ev})
    with pytest.raises(ValueError, match="MUST supply real"):
        verify_empirical_coverage(
            mat,
            {
                first_key: {
                    "n_observations": 1000,
                    "evidence_sha256": "a" * 64,
                }
            },
        )

    # P1-21 synthetic unit-fixture verifier-mechanics test (distinct from real full-disk census!):
    # Exercises authenticated array & on-disk .npz computation across all 336 cells with explicit
    # label_avail_ts_ns, explicit n_source_rows, and canonical per-cell [min_ts_ns, max_ts_ns].
    rng = np.random.default_rng(2121)
    n_rows_cell = 28
    cell_obs: dict[tuple[str, MarketId, AlphaDomain, str], dict[str, object]] = {}
    for idx_e, e in enumerate(mat.entries):
        key = (e.dataset_era, e.market_id, e.domain, e.horizon_code)
        n_f = len(e.feature_names)
        # Generate weakly correlated full-rank FP64 cell observations (synthetic unit fixture)
        z_mat = rng.standard_normal((n_rows_cell, n_f))
        ts_vec = np.linspace(e.min_ts_ns, e.max_ts_ns, n_rows_cell, dtype=np.int64)
        lbl_vec = np.minimum(ts_vec + NS_PER_DAY, e.max_label_avail_ts_ns)
        if idx_e == 0:
            npz_path = tmp_path / "cell_0_manifest.npz"
            np.savez(
                npz_path,
                features=z_mat,
                timestamps_ns=ts_vec,
                label_avail_ts_ns=lbl_vec,
                n_source_rows=np.int64(n_rows_cell),
            )
            cell_obs[key] = {"npz_path": str(npz_path)}
        else:
            cell_obs[key] = {
                "features": z_mat,
                "timestamps_ns": ts_vec,
                "label_avail_ts_ns": lbl_vec,
                "n_source_rows": n_rows_cell,
            }

    mat_emp, rep_emp = verify_empirical_coverage(mat, cell_obs, raise_on_failure=True)
    assert rep_emp.passed and rep_emp.schema_passed and rep_emp.empirical_passed
    assert rep_emp.evidence_status_summary == CoverageEvidenceStatus.EMPIRICAL_VERIFIED.value
    assert rep_emp.n_empirical_verified_cells == 336
    assert rep_emp.n_schema_only_cells == 0
    assert rep_emp.zero_downsampling_enforced is True
    assert rep_emp.full_rank_rmt_preserved is True
    # Every single cell has a unique, real computed SHA-256 digest & verifier auth!
    all_shas = [
        e.empirical_evidence.evidence_sha256
        for e in mat_emp.entries
        if e.empirical_evidence is not None
    ]
    assert len(set(all_shas)) == 336
    assert all(
        e.empirical_evidence is not None
        and e.empirical_evidence.is_verifier_authenticated(
            expected_key=(e.dataset_era, e.market_id, e.domain, e.horizon_code)
        )
        and e.empirical_evidence.rmt_active_rank_ratio == 1.0
        for e in mat_emp.entries
    )
    assert mat_emp.entries[0].empirical_evidence is not None
    assert mat_emp.entries[0].empirical_evidence.evidence_source == "verified_manifest"

    # Reusing cell 0's authentic receipt on cell 1 MUST fail closed (cell-key mismatch!)
    e_second = mat.entries[1]
    second_key = (e_second.dataset_era, e_second.market_id, e_second.domain, e_second.horizon_code)
    with pytest.raises(ValueError, match="Unauthenticated or cell-mismatched"):
        mat.with_empirical_evidence({second_key: mat_emp.entries[0].empirical_evidence})

    # P1-21 Pass 3B negative tests: missing label_avail_ts_ns, missing n_source_rows, and
    # pre-1992 (1980) observations on a 1992-start intraday cell MUST ALL fail closed!
    ts_first = np.linspace(e_first.min_ts_ns, e_first.max_ts_ns, n_rows_cell, dtype=np.int64)
    lbl_first = np.minimum(ts_first + NS_PER_DAY, e_first.max_label_avail_ts_ns)
    feats_first = rng.standard_normal((n_rows_cell, len(e_first.feature_names)))

    # (a) Missing label_avail_ts_ns MUST fail closed (never substitute observation ts!)
    with pytest.raises(ValueError, match="label_avail_ts_ns"):
        compute_empirical_evidence_from_arrays(
            dataset_era=e_first.dataset_era,
            market_id=e_first.market_id,
            domain=e_first.domain,
            horizon_code=e_first.horizon_code,
            features=feats_first,
            timestamps_ns=ts_first,
            n_source_rows=n_rows_cell,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    obs_no_lbl = dict(cell_obs)
    obs_no_lbl[first_key] = {
        "features": feats_first,
        "timestamps_ns": ts_first,
        "n_source_rows": n_rows_cell,
    }
    with pytest.raises(ValueError, match="label_avail_ts_ns"):
        verify_empirical_coverage(mat, obs_no_lbl, raise_on_failure=False)

    # (b) Missing n_source_rows / source_row_count MUST fail closed (never default to retained!)
    with pytest.raises(ValueError, match="n_source_rows"):
        compute_empirical_evidence_from_arrays(
            dataset_era=e_first.dataset_era,
            market_id=e_first.market_id,
            domain=e_first.domain,
            horizon_code=e_first.horizon_code,
            features=feats_first,
            timestamps_ns=ts_first,
            label_avail_ts_ns=lbl_first,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    obs_no_src = dict(cell_obs)
    obs_no_src[first_key] = {
        "features": feats_first,
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
    }
    with pytest.raises(ValueError, match="n_source_rows"):
        verify_empirical_coverage(mat, obs_no_src, raise_on_failure=False)

    # (b2) Exact Astra Pass 4B witness: NPZ with BOTH n_source_rows=28 AND conflicting
    # source_row_count=40 (or conflicting outer dict alias) MUST fail closed!
    npz_conflict = tmp_path / "cell_0_conflict.npz"
    np.savez(
        npz_conflict,
        features=feats_first,
        timestamps_ns=ts_first,
        label_avail_ts_ns=lbl_first,
        n_source_rows=np.int64(28),
        source_row_count=np.int64(40),
    )
    obs_npz_conflict = dict(cell_obs)
    obs_npz_conflict[first_key] = {"npz_path": str(npz_conflict)}
    with pytest.raises(ValueError, match="Conflicting n_source_rows vs source_row_count"):
        verify_empirical_coverage(mat, obs_npz_conflict, raise_on_failure=False)

    # NPZ single key n_source_rows=28 contradicting outer mapping source_row_count=40 MUST fail!
    obs_npz_outer_conflict = dict(cell_obs)
    obs_npz_outer_conflict[first_key] = {
        "npz_path": str(tmp_path / "cell_0_manifest.npz"),
        "source_row_count": 40,
    }
    with pytest.raises(ValueError, match="Conflicting n_source_rows vs source_row_count"):
        verify_empirical_coverage(mat, obs_npz_outer_conflict, raise_on_failure=False)

    # Dict observation with conflicting n_source_rows=28 vs source_row_count=40 MUST fail!
    obs_dict_conflict = dict(cell_obs)
    obs_dict_conflict[first_key] = {
        "features": feats_first,
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
        "n_source_rows": 28,
        "source_row_count": 40,
    }
    with pytest.raises(ValueError, match="Conflicting n_source_rows vs source_row_count"):
        verify_empirical_coverage(mat, obs_dict_conflict, raise_on_failure=False)

    # NPZ with BOTH agreeing keys (28 == 28) passes cleanly!
    npz_agree = tmp_path / "cell_0_agree.npz"
    np.savez(
        npz_agree,
        features=feats_first,
        timestamps_ns=ts_first,
        label_avail_ts_ns=lbl_first,
        n_source_rows=np.int64(n_rows_cell),
        source_row_count=np.int64(n_rows_cell),
    )
    obs_npz_agree = dict(cell_obs)
    obs_npz_agree[first_key] = {"npz_path": str(npz_agree)}
    _, rep_agree = verify_empirical_coverage(mat, obs_npz_agree, raise_on_failure=True)
    assert rep_agree.passed and rep_agree.empirical_passed

    # (b3) Exact Astra Pass 5B-1 witness: duplicate canonical cell alias overwrite ("1926" vs
    # "dataset_1926", and horizon aliases like "H_1M" vs "H_1MIN") MUST fail closed in BOTH orders!
    alias_era_key = ("1926", e_first.market_id, e_first.domain, e_first.horizon_code)
    obs_first_40 = {
        "features": feats_first,
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
        "n_source_rows": 40,
    }
    obs_first_28 = {
        "features": feats_first,
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
        "n_source_rows": n_rows_cell,
    }
    # Order 1: "1926" (n_source_rows=40) then "dataset_1926" (n_source_rows=28)
    with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
        verify_empirical_coverage(
            mat,
            {alias_era_key: obs_first_40, first_key: obs_first_28},
            raise_on_failure=False,
        )
    # Order 2: "dataset_1926" (n_source_rows=28) then "1926" (n_source_rows=40)
    with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
        verify_empirical_coverage(
            mat,
            {first_key: obs_first_28, alias_era_key: obs_first_40},
            raise_on_failure=False,
        )
    # Also fails closed in with_empirical_evidence (both insertion orders)
    ev_first = mat_emp.entries[0].empirical_evidence
    assert ev_first is not None
    with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
        mat.with_empirical_evidence({alias_era_key: ev_first, first_key: ev_first})
    with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
        mat.with_empirical_evidence({first_key: ev_first, alias_era_key: ev_first})

    # (c) Exact Astra Pass 3B witness: 1980 observations on a 1992-start intraday cell MUST fail!
    intraday_1926_key = (
        "dataset_1926",
        MarketId.US_EQ,
        AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
        "H_1M",
    )
    ts_1980 = np.linspace(_utc_ns(1980, 1, 2), _utc_ns(1995, 6, 1), n_rows_cell, dtype=np.int64)
    lbl_1980 = ts_1980 + NS_PER_DAY
    feats_1980 = rng.standard_normal((n_rows_cell, 4))
    with pytest.raises(ValueError, match="precedes canonical cell start"):
        compute_empirical_evidence_from_arrays(
            dataset_era="dataset_1926",
            market_id=MarketId.US_EQ,
            domain=AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
            horizon_code="H_1M",
            features=feats_1980,
            timestamps_ns=ts_1980,
            label_avail_ts_ns=lbl_1980,
            n_source_rows=n_rows_cell,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    obs_1980 = dict(cell_obs)
    obs_1980[intraday_1926_key] = {
        "features": feats_1980,
        "timestamps_ns": ts_1980,
        "label_avail_ts_ns": lbl_1980,
        "n_source_rows": n_rows_cell,
    }
    with pytest.raises(ValueError, match="precedes canonical cell start"):
        verify_empirical_coverage(mat, obs_1980, raise_on_failure=False)

    # Real downsampling in ANY single cell MUST fail empirical validation!
    ts_ds = np.linspace(e_first.min_ts_ns, e_first.max_ts_ns, 24, dtype=np.int64)
    lbl_ds = np.minimum(ts_ds + NS_PER_DAY, e_first.max_label_avail_ts_ns)
    obs_ds = dict(cell_obs)
    obs_ds[first_key] = {
        "features": rng.standard_normal((24, len(e_first.feature_names))),
        "timestamps_ns": ts_ds,
        "label_avail_ts_ns": lbl_ds,
        "n_source_rows": 30,  # real downsampling: retained 24 < source 30!
    }
    _, rep_ds = verify_empirical_coverage(mat, obs_ds, raise_on_failure=False)
    assert not rep_ds.passed
    assert rep_ds.zero_downsampling_enforced is False

    # Real dead/constant cell (RMT active rank = 0) MUST fail empirical validation!
    obs_dead = dict(cell_obs)
    obs_dead[first_key] = {
        "features": np.full((n_rows_cell, len(e_first.feature_names)), 7.0, dtype=np.float64),
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
        "n_source_rows": n_rows_cell,
    }
    _, rep_dead = verify_empirical_coverage(mat, obs_dead, raise_on_failure=False)
    assert not rep_dead.passed
    assert rep_dead.full_rank_rmt_preserved is False

    # Real collinear redundant cell (measured |corr| == 1.0 > 0.70) MUST fail empirical validation!
    base_col = rng.standard_normal(n_rows_cell)
    collinear_f = np.column_stack([base_col, 2.0 * base_col, rng.standard_normal(n_rows_cell)])
    obs_red = dict(cell_obs)
    obs_red[first_key] = {
        "features": collinear_f,
        "timestamps_ns": ts_first,
        "label_avail_ts_ns": lbl_first,
        "n_source_rows": n_rows_cell,
    }
    _, rep_red = verify_empirical_coverage(mat, obs_red, raise_on_failure=False)
    assert not rep_red.passed
    assert any("Redundancy exceeded" in v for v in rep_red.empirical_violations)

    # Real Mode A seal breach in observed arrays MUST fail closed with SealViolationError!
    ts_seal = np.linspace(MODERN_2000_START_TS_NS, SEAL_CUTOFF_TS_NS, 16, dtype=np.int64)
    with pytest.raises(SealViolationError):
        compute_empirical_evidence_from_arrays(
            dataset_era="dataset_2000",
            market_id=MarketId.US_EQ,
            domain=AlphaDomain.PRICE_MOMENTUM_REVERSION,
            horizon_code="H_1D",
            features=rng.standard_normal((16, 3)),
            timestamps_ns=ts_seal,
            label_avail_ts_ns=ts_seal,
            n_source_rows=16,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # SCHEMA_ONLY entry falsely claiming non_redundant_verified=True MUST fail closed!
    with pytest.raises(ValueError, match="SCHEMA_ONLY"):
        PatternCoverageEntry(
            dataset_era="dataset_2000",
            market_id=MarketId.US_EQ,
            domain=AlphaDomain.PRICE_MOMENTUM_REVERSION,
            horizon_code="H_1D",
            feature_names=("pmr_unverified",),
            min_ts_ns=MODERN_2000_START_TS_NS,
            max_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
            max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
            max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
            pre_1992_presence=EraTag.ERA_ABSENT,
            post_1992_presence=EraTag.FRESH,
            evidence_status=CoverageEvidenceStatus.SCHEMA_ONLY,
            non_redundant_verified=True,
        )

    # 1) Mode A hard rejection at exact 2024-01-01T00:00:00Z cutoff
    with pytest.raises(SealViolationError):
        DualDatasetPatternCoverageMatrix.build_canonical_v15(
            data_mode=DataMode.MODE_A_PRE2024, max_ts_ns=SEAL_CUTOFF_TS_NS
        )
    with pytest.raises(SealViolationError):
        PatternCoverageEntry(
            dataset_era="dataset_2000",
            market_id=MarketId.US_EQ,
            domain=AlphaDomain.PRICE_MOMENTUM_REVERSION,
            horizon_code="H_1D",
            feature_names=("pmr_test",),
            min_ts_ns=MODERN_2000_START_TS_NS,
            max_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
            max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
            max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS,  # matures ON 2024-01-01 -> SEAL VIOLATION!
            pre_1992_presence=EraTag.ERA_ABSENT,
            post_1992_presence=EraTag.FRESH,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # 2) Pre-1992 intraday honesty: "H_1M", "H_1MIN", HorizonId.H_1MIN & HorizonSlot12.H_1M!
    for bad_hcode in ("H_1M", "H_1MIN", "h_1min", HorizonId.H_1MIN, HorizonSlot12.H_1M):
        with pytest.raises(ValueError, match="ERA_ABSENT"):
            PatternCoverageEntry(
                dataset_era="dataset_1926",
                market_id=MarketId.US_EQ,
                domain=AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
                horizon_code=bad_hcode,  # type: ignore[arg-type]
                feature_names=("micro_1m_fake_pre1992",),
                min_ts_ns=EARLIEST_VALID_TS_NS,
                max_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
                max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
                max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
                pre_1992_presence=EraTag.FRESH,
                post_1992_presence=EraTag.FRESH,
            )
    # Valid "H_1MIN" with ERA_ABSENT normalizes cleanly to canonical "H_1M"
    norm_1m = PatternCoverageEntry(
        dataset_era="dataset_1926",
        market_id=MarketId.US_EQ,
        domain=AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
        horizon_code="H_1MIN",
        feature_names=("micro_1m_honest_pre1992",),
        min_ts_ns=INTRADAY_ERA_START_TS_NS,
        max_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
        max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
        max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
        pre_1992_presence=EraTag.ERA_ABSENT,
        post_1992_presence=EraTag.FRESH,
    )
    assert norm_1m.horizon_code == "H_1M"

    # 3) Shiller CAPE +4M lag enforcement (< 120 days MUST fail!)
    with pytest.raises(ValueError, match="Shiller/CAPE"):
        PatternCoverageEntry(
            dataset_era="dataset_1926",
            market_id=MarketId.US_EQ,
            domain=AlphaDomain.MACRO_PIT_ALFRED_CREDIT_SHILLER,
            horizon_code="H_1MTH",
            feature_names=("macro_shiller_cape_unlagged",),
            min_ts_ns=EARLIEST_VALID_TS_NS,
            max_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
            max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
            max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
            pre_1992_presence=EraTag.FRESH,
            post_1992_presence=EraTag.FRESH,
            min_publication_lag_ns=SHILLER_CAPE_MIN_LAG_NS - NS_PER_DAY,
        )

    # 4) Missing horizon/domain/market fails validation
    dropped_one = DualDatasetPatternCoverageMatrix(mat.entries[:-1])
    rep_gap = dropped_one.validate(require_empirical=False, raise_on_failure=False)
    assert not rep_gap.passed
    assert any("Missing dataset_2000 cell" in v for v in rep_gap.violations)

    # 5) Cross-domain duplicate feature name fails orthogonality check
    dup_entries = list(mat.entries)
    e0 = dup_entries[0]
    dup_entries[0] = PatternCoverageEntry(
        dataset_era=e0.dataset_era,
        market_id=e0.market_id,
        domain=e0.domain,
        horizon_code=e0.horizon_code,
        feature_names=(*e0.feature_names, "vol_yang_zhang_causal__h_1d"),  # collides w/ VOL domain
        min_ts_ns=e0.min_ts_ns,
        max_ts_ns=e0.max_ts_ns,
        max_public_avail_ts_ns=e0.max_public_avail_ts_ns,
        max_label_avail_ts_ns=e0.max_label_avail_ts_ns,
        pre_1992_presence=e0.pre_1992_presence,
        post_1992_presence=e0.post_1992_presence,
        data_mode=e0.data_mode,
        min_publication_lag_ns=e0.min_publication_lag_ns,
    )
    rep_ortho = DualDatasetPatternCoverageMatrix(dup_entries).validate(
        require_empirical=False, raise_on_failure=False
    )
    assert not rep_ortho.passed
    assert not rep_ortho.orthogonal_domains_verified

    # 6) Mode B live T-0 explicitly permits post-2024 timestamps while keeping schema invariants
    mat_b = DualDatasetPatternCoverageMatrix.build_canonical_v15(
        data_mode=DataMode.MODE_B_LIVE_T0, max_ts_ns=_utc_ns(2026, 12, 1)
    )
    assert mat_b.validate(require_empirical=False, raise_on_failure=True).schema_passed


# ---------------------------------------------------------------------------
# 7. Connected ZeroNoisePurifierPipelineV15 -> PurgedScalerV15 E2E Chain
# ---------------------------------------------------------------------------


def test_connected_zero_noise_purifier_to_purged_scaler_zero_lookahead_chain() -> None:
    """Full causal Hampel + FFD + full-rank RMT + PurityGate -> PurgedScalerV15 has 0.0 drift."""
    rng = np.random.default_rng(909)
    t_len = 320
    val_start = 240
    sessions = np.arange(t_len, dtype=np.int64)
    ts_ns = np.array([_utc_ns(2016, 1, 1) + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)

    # Channel 0: non-stationary price-level random walk (purified via FFD)
    # Channel 1 & 2: causal alpha factors with injected bad ticks
    # Channel 3: pure white noise (tagged quality_weight == 0.0, non-destructive in tag_only!)
    a0 = rng.standard_normal(t_len)
    a1 = rng.standard_normal(t_len)
    rw_lvl = np.cumsum(rng.normal(0.0, 0.02, size=t_len)) + 4.0
    wn = rng.standard_normal(t_len)
    x_raw = np.column_stack([rw_lvl, a0, a1, wn])
    # Inject extreme bad tick into training region of channel 1
    x_raw[80, 1] = 75.0
    targets = 0.35 * a0 - 0.30 * a1 + 0.70 * rng.standard_normal(t_len)

    pipe_cfg = FeaturePurityGateConfig(
        dataset_era="dataset_2000",
        data_mode=DataMode.MODE_A_PRE2024,
        mode="tag_only",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        min_abs_ic=0.05,
        min_ic_ir=0.25,
        block_size_1d=25,
    )
    asset_ids = np.full(t_len, 101, dtype=np.int64)
    pipe_base = ZeroNoisePurifierPipelineV15(
        gate_config=pipe_cfg,
        hampel_window=21,
        hampel_n_sigma=5.0,
        apply_rmt_denoise=True,
        rmt_window=60,
        ffd_channel_indices=(0,),
        ffd_thresh=1e-3,
        ffd_max_width=64,
    )
    res_base = pipe_base.fit_purged(
        x_raw,
        targets,
        sessions,
        val_start_session=val_start,
        timestamps_ns=ts_ns,
        asset_ids=asset_ids,
        feature_names=("rw_lvl", "alpha_0", "alpha_1", "white_noise"),
    )
    # Default tag_only preserves 100% of rows AND 100% of channels (SIN REDUCIR!)
    purified_base = pipe_base.transform_causal(
        x_raw,
        session_ids=sessions,
        timestamps_ns=ts_ns,
        asset_ids=asset_ids,
        zero_corrupt_in_tag_only=True,
    )
    assert purified_base.shape == x_raw.shape
    assert res_base.is_clean_mask[1] and res_base.is_clean_mask[2]
    assert not res_base.is_clean_mask[3] and res_base.quality_weight[3] == 0.0
    # Bad tick at t=80 was quarantined smoothly by causal Hampel
    assert abs(purified_base[80, 1]) < 15.0

    # Chain directly into PurgedScalerV15
    scaler_base = PurgedScalerV15(
        market_id=int(MarketId.US_EQ),
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
    )
    scaler_base.fit(purified_base, sessions, val_start_session=val_start)
    z_base = scaler_base.transform(purified_base)
    audit = scaler_base.audit_transform_health(purified_base)
    assert np.all(np.isfinite(z_base))
    assert audit.saturation_rate_ge_8 == 0.0

    # Adversarial future mutation >= val_start -> literal 0.000e+00 drift across ENTIRE chain!
    x_mut = x_raw.copy()
    y_mut = targets.copy()
    x_mut[val_start:] = -54321.0
    y_mut[val_start:] = 98765.0

    pipe_mut = ZeroNoisePurifierPipelineV15(
        gate_config=pipe_cfg,
        hampel_window=21,
        hampel_n_sigma=5.0,
        apply_rmt_denoise=True,
        rmt_window=60,
        ffd_channel_indices=(0,),
        ffd_thresh=1e-3,
        ffd_max_width=64,
    )
    res_mut = pipe_mut.fit_purged(
        x_mut,
        y_mut,
        sessions,
        val_start_session=val_start,
        timestamps_ns=ts_ns,
        asset_ids=asset_ids,
        feature_names=("rw_lvl", "alpha_0", "alpha_1", "white_noise"),
    )
    purified_mut = pipe_mut.transform_causal(
        x_mut,
        session_ids=sessions,
        timestamps_ns=ts_ns,
        asset_ids=asset_ids,
        zero_corrupt_in_tag_only=True,
    )
    scaler_mut = PurgedScalerV15(
        market_id=int(MarketId.US_EQ),
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
    )
    scaler_mut.fit(purified_mut, sessions, val_start_session=val_start)
    z_mut = scaler_mut.transform(purified_mut)

    assert pipe_base.ffd_orders_ == pipe_mut.ffd_orders_
    assert res_base.kept_indices == res_mut.kept_indices
    assert _max_abs_diff_exact(purified_base[:val_start], purified_mut[:val_start]) == 0.0
    assert _max_abs_diff_exact(z_base[:val_start], z_mut[:val_start]) == 0.0


# ---------------------------------------------------------------------------
# 8. Astra Max Pass 1A / 1B Regression Tests (P0-17, P1-19, P1-20, P1-22)
# ---------------------------------------------------------------------------


def test_p0_17_shuffled_validation_and_panel_identity_boundaries_fail_closed() -> None:
    """P0-17: Clock & identity fail-closed on BOTH fit_purged & transform + Hampel reset."""
    rng = np.random.default_rng(1700)
    t_train = 220
    val_start = 220
    # Astra counterexample: place 5 future validation rows BEFORE training session 0!
    val_sess = np.array([220, 221, 222, 223, 224], dtype=np.int64)
    train_sess = np.arange(t_train, dtype=np.int64)
    shuffled_sess = np.concatenate([val_sess, train_sess])

    x_shuf = rng.normal(0.0, 1.0, size=(shuffled_sess.size, 2))
    x_shuf[:5, 0] = 0.0  # 5 future validation zeros placed before training session 0
    x_shuf[5, 0] = 100.0  # training session 0 value = 100.0
    y_shuf = rng.normal(0.0, 1.0, size=shuffled_sess.size)
    aids_single = np.full(shuffled_sess.size, 7, dtype=np.int64)

    cfg = FeaturePurityGateConfig(
        dataset_era="dataset_2000",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
    )
    # Default Hampel-only pipeline (apply_rmt_denoise=False, ffd_channel_indices=()) MUST reject!
    pipe = ZeroNoisePurifierPipelineV15(gate_config=cfg)
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        pipe.fit_purged(
            x_shuf, y_shuf, shuffled_sess, val_start_session=val_start, asset_ids=aids_single
        )

    # Standalone causal_hampel_mad_filter_fp64 also fails closed on unsorted session_ids/timestamps
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        causal_hampel_mad_filter_fp64(x_shuf[:, 0], session_ids=shuffled_sess)

    # 2D panel WITHOUT asset_ids MUST fail closed by default (unless explicit single-asset opt-in!)
    sess_clean = np.arange(160, dtype=np.int64)
    x_single = rng.normal(0.0, 1.0, size=(160, 2))
    y_single = 0.35 * x_single[:, 0] + 0.70 * rng.normal(0.0, 1.0, size=160)
    with pytest.raises(ValueError, match="requires explicit asset_ids"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg).fit_purged(
            x_single, y_single, sess_clean, val_start_session=130
        )

    # Explicit opt-in allow_anonymous_single_asset=True allows single-track 2D WITH clock,
    # while STILL failing closed on missing clock at transform time!
    pipe_anon = ZeroNoisePurifierPipelineV15(
        gate_config=FeaturePurityGateConfig(
            dataset_era="dataset_2000",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            block_size_1d=20,
        ),
        allow_anonymous_single_asset=True,
    )
    pipe_anon.fit_purged(x_single, y_single, sess_clean, val_start_session=130)
    with pytest.raises(ValueError, match="requires explicit chronological"):
        pipe_anon.transform_causal(x_single)
    with pytest.raises(ValueError, match="requires explicit chronological"):
        pipe_anon.transform_causal_with_tags(x_single)
    out_anon = pipe_anon.transform_causal(x_single, session_ids=sess_clean)
    assert out_anon.shape == x_single.shape

    # 2D stacked multi-asset panel WITHOUT asset_ids MUST fail closed EVEN with opt-in!
    n_sess = 160
    stacked_sess = np.repeat(np.arange(n_sess, dtype=np.int64), 2)
    stacked_assets = np.tile(np.array([10, 20], dtype=np.int64), n_sess)
    stacked_x = np.column_stack(
        [
            np.where(stacked_assets == 10, 1.0, 1000.0)
            + rng.normal(0.0, 0.05, size=stacked_sess.size),
            rng.normal(0.0, 1.0, size=stacked_sess.size),
        ]
    )
    stacked_y = 0.35 * stacked_x[:, 1] + 0.70 * rng.normal(0.0, 1.0, size=stacked_sess.size)
    with pytest.raises(ValueError, match="requires explicit asset_ids"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg, allow_anonymous_single_asset=True).fit_purged(
            stacked_x, stacked_y, stacked_sess, val_start_session=130
        )

    # WITH asset_ids, asset 10 (~1.0) and asset 20 (~1000.0) are isolated with 0.0 cross-asset bleed
    pipe_2d = ZeroNoisePurifierPipelineV15(
        gate_config=FeaturePurityGateConfig(
            dataset_era="dataset_2000",
            max_horizon_sessions=5,
            purge_gap_sessions=5,
            embargo_sessions=5,
            block_size_1d=20,
        )
    )
    pipe_2d.fit_purged(
        stacked_x, stacked_y, stacked_sess, val_start_session=130, asset_ids=stacked_assets
    )
    # Missing clock or missing asset_ids at transform_causal MUST fail closed!
    with pytest.raises(ValueError, match="requires explicit chronological"):
        pipe_2d.transform_causal(stacked_x, asset_ids=stacked_assets)
    with pytest.raises(ValueError, match="requires explicit asset_ids"):
        pipe_2d.transform_causal(stacked_x, session_ids=stacked_sess)
    with pytest.raises(ValueError, match="INT64_MIN"):
        pipe_2d.transform_causal(
            stacked_x,
            timestamps_ns=np.full(stacked_sess.size, np.iinfo(np.int64).min, dtype=np.int64),
            asset_ids=stacked_assets,
        )

    out_2d_base = pipe_2d.transform_causal(
        stacked_x, session_ids=stacked_sess, asset_ids=stacked_assets
    )
    stacked_x_mut = stacked_x.copy()
    stacked_x_mut[stacked_assets == 20] *= -50.0  # shock asset 20 everywhere
    out_2d_mut = pipe_2d.transform_causal(
        stacked_x_mut, session_ids=stacked_sess, asset_ids=stacked_assets
    )
    assert (
        _max_abs_diff_exact(out_2d_base[stacked_assets == 10], out_2d_mut[stacked_assets == 10])
        == 0.0
    )

    # 3D multi-asset panel WITHOUT asset_ids MUST fail closed on BOTH fit_purged & transform!
    x_3d = rng.normal(0.0, 1.0, size=(80, 4, 2))
    y_3d = rng.normal(0.0, 1.0, size=(80, 4))
    sess_3d = np.arange(80, dtype=np.int64)
    aids_3d_ok = np.array([1, 2, 3, 4], dtype=np.int64)
    with pytest.raises(ValueError, match="requires explicit asset_ids"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg, allow_anonymous_single_asset=True).fit_purged(
            x_3d, y_3d, sess_3d, val_start_session=60
        )

    pipe_3d = ZeroNoisePurifierPipelineV15(gate_config=cfg)
    pipe_3d.fit_purged(x_3d, y_3d, sess_3d, val_start_session=60, asset_ids=aids_3d_ok)
    with pytest.raises(ValueError, match="requires explicit chronological"):
        pipe_3d.transform_causal(x_3d, asset_ids=aids_3d_ok)
    with pytest.raises(ValueError, match="requires explicit asset_ids"):
        pipe_3d.transform_causal(x_3d, session_ids=sess_3d)
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        pipe_3d.transform_causal(x_3d, session_ids=sess_3d[::-1], asset_ids=aids_3d_ok)

    # 3D panel with cross-time asset column swap MUST fail closed on BOTH fit & transform!
    aids_swap = np.tile(aids_3d_ok, (80, 1))
    aids_swap[40:, 0] = 999  # column 0 changed asset identity mid-history!
    with pytest.raises(ValueError, match="asset_ids changed across time"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg).fit_purged(
            x_3d, y_3d, sess_3d, val_start_session=60, asset_ids=aids_swap
        )
    with pytest.raises(ValueError, match="asset_ids changed across time"):
        pipe_3d.transform_causal(x_3d, session_ids=sess_3d, asset_ids=aids_swap)
    with pytest.raises(ValueError, match="asset_ids changed across time"):
        pipe_3d.transform_causal_with_tags(x_3d, session_ids=sess_3d, asset_ids=aids_swap)

    # With explicit on_3d_identity_change="reset", replacement asset 999 resets Hampel history
    # completely (0.000e+00 inheritance from previous occupant asset 1!)
    x_rep = x_3d.copy()
    x_rep[:40, 0, :] = 1.0 + rng.normal(0.0, 0.05, size=(40, 2))
    x_rep[40:, 0, :] = 1000.0 + rng.normal(0.0, 0.05, size=(40, 2))
    pipe_reset = ZeroNoisePurifierPipelineV15(gate_config=cfg, on_3d_identity_change="reset")
    pipe_reset.fit_purged(x_rep, y_3d, sess_3d, val_start_session=60, asset_ids=aids_swap)
    out_rep_base = pipe_reset.transform_causal(x_rep, session_ids=sess_3d, asset_ids=aids_swap)
    x_rep_mut = x_rep.copy()
    x_rep_mut[:40, 0, :] = -999999.0  # mutate previous occupant completely!
    out_rep_mut = pipe_reset.transform_causal(x_rep_mut, session_ids=sess_3d, asset_ids=aids_swap)
    assert _max_abs_diff_exact(out_rep_base[40:, 0, :], out_rep_mut[40:, 0, :]) == 0.0

    # Standalone causal_hampel_mad_filter_fp64 ALSO resets Hampel history on asset_ids change!
    h_base = causal_hampel_mad_filter_fp64(x_rep[:, :, 0], asset_ids=aids_swap).filtered
    h_mut = causal_hampel_mad_filter_fp64(x_rep_mut[:, :, 0], asset_ids=aids_swap).filtered
    assert _max_abs_diff_exact(h_base[40:, 0], h_mut[40:, 0]) == 0.0

    # P0-17 Pass 3B exact Astra witness: reserved PADDING_ASSET_UID (-1) in [-1, 7] MUST FAIL
    # CLOSED on fit_purged, transform_causal, transform_causal_with_tags, 2D panels, AND Hampel!
    x_pad = rng.normal(0.0, 1.0, size=(80, 2, 2))
    y_pad = rng.normal(0.0, 1.0, size=(80, 2))
    aids_pad_1d = np.array([-1, 7], dtype=np.int64)
    aids_pad_2d = np.tile(np.array([5, 7], dtype=np.int64), (80, 1))
    aids_pad_2d[40:, 0] = -1  # slot 0 transitions to PADDING_ASSET_UID mid-history!
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg).fit_purged(
            x_pad, y_pad, sess_3d, val_start_session=60, asset_ids=aids_pad_1d
        )
    pipe_pad_ok = ZeroNoisePurifierPipelineV15(gate_config=cfg, on_3d_identity_change="reset")
    pipe_pad_ok.fit_purged(
        x_pad, y_pad, sess_3d, val_start_session=60, asset_ids=np.array([5, 7], dtype=np.int64)
    )
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        pipe_pad_ok.transform_causal(x_pad, session_ids=sess_3d, asset_ids=aids_pad_1d)
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        pipe_pad_ok.transform_causal_with_tags(x_pad, session_ids=sess_3d, asset_ids=aids_pad_2d)
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        pipe_2d.transform_causal(
            stacked_x,
            session_ids=stacked_sess,
            asset_ids=np.where(stacked_assets == 10, -1, 20),
        )
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        causal_hampel_mad_filter_fp64(x_pad[:, :, 0], asset_ids=aids_pad_2d)


def test_p1_19_highdim_q4_mp_support_zero_atom_and_active_subspace_rank() -> None:
    """P1-19: Centered df=T-1 -> q_eff=N/(T-1), positive mass match, and q=4 with sigma2='fit'."""
    # Exact analytical check at q = 4, sigma^2 = 1 -> continuous bulk [1.0, 9.0], zero atom = 0.75
    lam_minus, lam_plus, zero_atom = marchenko_pastur_support_fp64(4.0, sigma_sq=1.0)
    assert lam_minus == pytest.approx(1.0, abs=1e-15)
    assert lam_plus == pytest.approx(9.0, abs=1e-15)
    assert zero_atom == pytest.approx(0.75, abs=1e-15)

    # Continuous PDF integrates to 1/q = 0.25 on [1.0, 9.0]; total probability mass == 1.0!
    x_grid, pdf_vals = _mp_theoretical_pdf_fp64(1.0, 4.0, n_grid=2000)
    assert x_grid[0] == pytest.approx(1.0, abs=1e-15)
    assert x_grid[-1] == pytest.approx(9.0, abs=1e-15)
    cont_mass = float(np.trapezoid(pdf_vals, x_grid))
    assert abs(cont_mass - 0.25) < 1e-3
    assert abs((cont_mass + zero_atom) - 1.0) < 1e-3

    # Exact Astra Pass 2B witness: N = 80, T = 20 centered observations -> df = T - 1 = 19!
    # Empirical positive eigenvalue mass is 19/80 = 0.2375 == 1 / q_eff (NEVER 20/80 = 0.25!)
    rng = np.random.default_rng(1919)
    x_n80_t20 = rng.standard_normal((20, 80))
    for s2_mode in ("fit", "fit_bulk", "unit"):
        res_20 = rmt_mp_denoise_causal_fp64(
            x_n80_t20, sigma2_mode=s2_mode, method="constant_residual"
        )
        assert res_20.q_ratio == pytest.approx(80.0 / 19.0, abs=1e-15)
        assert res_20.mp_zero_atom_mass == pytest.approx(61.0 / 80.0, abs=1e-15)
        assert (1.0 - res_20.mp_zero_atom_mass) == pytest.approx(19.0 / 80.0, abs=1e-15)
        assert int(np.sum(res_20.raw_eigenvalues > 1e-12)) == 19
        assert res_20.is_psd and res_20.is_full_active_rank
        assert res_20.active_subspace_rank == 80
        assert res_20.trace_corr_abs_error <= 1e-12

    # End-to-end exact q_eff = 4.0 (N = 80, T = 21 -> df = 20) with BOTH sigma2_mode="fit" & "unit"
    x_q4_noise = rng.standard_normal((21, 80))
    res_q4_unit = rmt_mp_denoise_causal_fp64(
        x_q4_noise, sigma2_mode="unit", method="constant_residual"
    )
    assert res_q4_unit.q_ratio == pytest.approx(4.0, abs=1e-15)
    assert res_q4_unit.lambda_minus == pytest.approx(1.0, abs=1e-15)
    assert res_q4_unit.lambda_plus == pytest.approx(9.0, abs=1e-15)
    assert res_q4_unit.mp_zero_atom_mass == pytest.approx(0.75, abs=1e-15)

    res_q4_fit = rmt_mp_denoise_causal_fp64(
        x_q4_noise, sigma2_mode="fit", method="constant_residual"
    )
    assert res_q4_fit.q_ratio == pytest.approx(4.0, abs=1e-15)
    assert res_q4_fit.mp_zero_atom_mass == pytest.approx(0.75, abs=1e-15)
    assert 0.85 <= res_q4_fit.sigma_sq <= 1.0
    assert res_q4_fit.n_signal_factors == 0
    assert res_q4_fit.is_psd and res_q4_fit.is_full_active_rank
    assert res_q4_fit.active_subspace_rank == 80
    assert res_q4_fit.trace_corr_abs_error <= 1e-12

    # End-to-end spiked rank-1 factor model at exact q_eff = 4.0 (N = 80, T = 21) w/ sigma2="fit"
    f1 = rng.standard_normal((21, 1))
    load1 = rng.uniform(0.6, 1.0, size=(1, 80))
    x_q4_spiked = f1 @ load1 + 0.5 * rng.standard_normal((21, 80))
    res_q4_sp = rmt_mp_denoise_causal_fp64(
        x_q4_spiked, sigma2_mode="fit", method="constant_residual"
    )
    assert res_q4_sp.q_ratio == pytest.approx(4.0, abs=1e-15)
    assert res_q4_sp.n_signal_factors == 1
    assert 0.15 <= res_q4_sp.sigma_sq <= 0.50
    assert res_q4_sp.is_psd and res_q4_sp.is_full_active_rank
    assert res_q4_sp.active_subspace_rank == 80
    assert res_q4_sp.trace_corr_abs_error <= 1e-12

    # Constant asset deliberately retains zero variance -> active_subspace_rank == n_active_assets!
    x_dead = rng.standard_normal((400, 35))
    x_dead[:, 0] = 7.0
    res_dead = rmt_mp_denoise_causal_fp64(x_dead, method="constant_residual")
    assert res_dead.n_active_assets == 34
    assert res_dead.active_subspace_rank == 34
    assert res_dead.is_full_active_rank is True
    assert np.linalg.matrix_rank(res_dead.corr_denoised) == 34


def test_p1_20_kpss_and_adf_scale_invariance_and_ffd_criterion_labeling() -> None:
    """P1-20: KPSS/ADF are exact under both unit rescaling & +2**53 shifts; FFD labels mode."""
    x_lin = np.arange(100, dtype=np.float64)
    k_unit = kpss_test_fp64(x_lin, regression="c", nlags=0)
    k_tiny = kpss_test_fp64(x_lin * 1e-12, regression="c", nlags=0)
    k_huge = kpss_test_fp64(x_lin * 1e12, regression="c", nlags=0)

    # Exact Astra Pass 1B witness: 0..99 gives ~10.001 at ALL scales (never flips to 0.0!)
    assert abs(k_unit.stat - 10.001) < 1e-2
    assert abs(k_tiny.stat - k_unit.stat) <= 1e-12
    assert abs(k_huge.stat - k_unit.stat) <= 1e-12
    assert not k_unit.is_stationary_5pct
    assert not k_tiny.is_stationary_5pct
    assert not k_huge.is_stationary_5pct

    # Exact Astra Pass 2B counterexample: (0, 2, ..., 126) vs + 2**53 (all 64 values distinct!)
    x_even = np.arange(0, 128, 2, dtype=np.float64)
    x_shift53 = x_even + float(2**53)
    assert np.unique(x_shift53).size == 64
    k_even = kpss_test_fp64(x_even, regression="c", nlags=0)
    k_shift53 = kpss_test_fp64(x_shift53, regression="c", nlags=0)
    assert k_even.stat == pytest.approx(6.4015625, abs=1e-12)
    assert k_shift53.stat == pytest.approx(6.4015625, abs=1e-12)
    assert not k_even.is_stationary_5pct
    assert not k_shift53.is_stationary_5pct

    # Exact Astra Pass 3B counterexample: subnormal (0, 2, ..., 126) * 2**-1074 MUST NOT overflow!
    x_subnormal = x_even * math.ldexp(1.0, -1074)
    assert np.all(np.isfinite(x_subnormal))
    assert np.unique(x_subnormal).size == 64
    assert float(np.max(x_subnormal)) < 1e-320
    k_sub = kpss_test_fp64(x_subnormal, regression="c", nlags=0)
    assert k_sub.stat == pytest.approx(6.4015625, abs=1e-12)
    assert not k_sub.is_stationary_5pct
    for reg_mode in ("c", "n"):
        adf_even = adf_test_fp64(x_even, fixed_lag=1, regression=reg_mode)
        adf_sub = adf_test_fp64(x_subnormal, fixed_lag=1, regression=reg_mode)
        assert abs(adf_even.t_stat - adf_sub.t_stat) <= 1e-12
    # Near-DBL_MAX extreme scale (2**1015) also preserves exact KPSS with ZERO overflow!
    x_huge_p2 = x_even * math.ldexp(1.0, 1005)
    assert np.all(np.isfinite(x_huge_p2))
    k_huge_p2 = kpss_test_fp64(x_huge_p2, regression="c", nlags=0)
    assert k_huge_p2.stat == pytest.approx(6.4015625, abs=1e-12)

    # Trend-stationary ("ct"): exact linear + 2**53 -> 0.0; quadratic + 2**53 -> non-stationary!
    k_ct_lin = kpss_test_fp64(x_shift53, regression="ct", nlags=0)
    assert k_ct_lin.stat == 0.0 and k_ct_lin.is_stationary_5pct
    x_quad = (np.arange(64, dtype=np.float64) ** 2) * 2.0
    k_ct_q = kpss_test_fp64(x_quad, regression="ct", nlags=0)
    k_ct_q_shift = kpss_test_fp64(x_quad + float(2**53), regression="ct", nlags=0)
    assert abs(k_ct_q.stat - k_ct_q_shift.stat) <= 1e-12
    assert not k_ct_q_shift.is_stationary_5pct

    # Genuinely constant zero-variance series (including at 2**53) cleanly returns stat == 0.0
    for c_val in (42.0, float(2**53)):
        k_const = kpss_test_fp64(np.full(100, c_val), regression="c", nlags=0)
        assert k_const.stat == 0.0 and k_const.is_stationary_5pct

    # ADF scale & +2**53 shift invariance (regression="c" & "ct")
    rng = np.random.default_rng(2020)
    rw = np.cumsum(rng.standard_normal(500))
    adf_1 = adf_test_fp64(rw, fixed_lag=1)
    adf_tiny = adf_test_fp64(rw * 1e-12, fixed_lag=1)
    assert abs(adf_1.t_stat - adf_tiny.t_stat) <= 1e-12

    # Integer-stepped random walk shifted by +2**53 retains all exact steps -> exact ADF match!
    rw_int = np.cumsum(rng.choice([-2.0, 2.0], size=200))
    adf_rw_base = adf_test_fp64(rw_int, fixed_lag=1, regression="c")
    adf_rw_s53 = adf_test_fp64(rw_int + float(2**53), fixed_lag=1, regression="c")
    assert abs(adf_rw_base.t_stat - adf_rw_s53.t_stat) <= 1e-12

    # Honest FFD criterion labeling: adf_only vs adf_and_kpss
    rw_long = np.cumsum(rng.standard_normal(1500) * 0.01) + 5.0
    sel_adf = find_min_d_purged_fp64(
        rw_long, train_end_idx=1200, thresh=1e-4, require_kpss_confirmation=False
    )
    sel_both = find_min_d_purged_fp64(
        rw_long, train_end_idx=1200, thresh=1e-4, require_kpss_confirmation=True
    )
    assert sel_adf.stationarity_criterion == "adf_only"
    assert sel_adf.achieved_stationarity == sel_adf.achieved_adf_stationarity
    assert sel_both.stationarity_criterion == "adf_and_kpss"
    assert sel_both.achieved_stationarity == (
        sel_both.achieved_adf_stationarity and sel_both.achieved_kpss_stationarity
    )
    assert sel_both.d_star >= sel_adf.d_star


def test_p1_22_future_mutation_probe_detects_finite_to_inf_and_opposite_inf_flips() -> None:
    """P1-22: Probe reports +inf drift and rejects finite->+inf and +inf<->-inf past leaks."""
    rng = np.random.default_rng(2222)
    t_len, n_assets = 180, 12
    raw = rng.standard_normal((t_len, n_assets))
    sessions = np.arange(t_len, dtype=np.int64)
    ts_ns = np.array([_utc_ns(2016, 1, 1) + k * NS_PER_DAY for k in range(t_len)], dtype=np.int64)
    targets = 0.30 * raw + 0.85 * rng.standard_normal((t_len, n_assets))

    def inf_leak_builder(inp: np.ndarray) -> np.ndarray:
        # ch 0: strictly causal clean alpha
        c0 = inp.copy()
        # ch 1: future change flips one past cell from finite -> +inf
        c1 = inp.copy()
        future_mean = float(np.mean(inp[150:]))
        if abs(future_mean) > 10.0:
            c1[10, 0] = float("inf")
        # ch 2: future change flips one past cell from +inf -> -inf
        c2 = inp.copy()
        c2[10, 0] = float("-inf") if abs(future_mean) > 10.0 else float("inf")
        return np.stack([c0, c1, c2], axis=-1)

    built = inf_leak_builder(raw)
    cfg = FeaturePurityGateConfig(
        dataset_era="dataset_2000",
        max_horizon_sessions=5,
        purge_gap_sessions=5,
        embargo_sessions=5,
        max_corr=0.99,
    )
    res = FeaturePurityGateV15(cfg).evaluate(
        built,
        targets,
        sessions,
        val_start_session=140,
        timestamps_ns=ts_ns,
        feature_names=("clean_causal", "finite_to_posinf_leak", "posinf_to_neginf_leak"),
        feature_builder=inf_leak_builder,
        raw_inputs=raw,
    )
    assert res.kept_names == ("clean_causal",)
    assert res.channel_reports[0].future_mutation_max_drift == 0.0
    assert res.channel_reports[1].future_mutation_max_drift == float("inf")
    assert res.channel_reports[2].future_mutation_max_drift == float("inf")
    assert any("FUTURE_MUTATION_LEAKAGE" in r for r in res.channel_reports[1].rejection_reasons)
    assert any("FUTURE_MUTATION_LEAKAGE" in r for r in res.channel_reports[2].rejection_reasons)


# ---------------------------------------------------------------------------
# 9. Permanent Bug-to-Property & Implicit-Invariant Hypothesis Suite (#1694)
# ---------------------------------------------------------------------------


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=6, max_value=18),
    inv_idx=st.integers(min_value=0, max_value=16),
    neg_aid=st.integers(min_value=-(2**60), max_value=-1),
    u64_hi=st.integers(min_value=2**63, max_value=2**64 - 1),
    start_ts=st.integers(
        min_value=EARLIEST_VALID_TS_NS,
        max_value=SEAL_CUTOFF_TS_NS - 30 * NS_PER_DAY,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_p0_17_clock_monotonicity_uint64_nat_and_padding_sentinel_rejection(
    t_len: int,
    inv_idx: int,
    neg_aid: int,
    u64_hi: int,
    start_ts: int,
    seed: int,
) -> None:
    """Property P0-17: ANY clock inversion, INT64_MIN, uint64>INT64_MAX, or asset_id<0 fails."""
    rng = np.random.default_rng(seed)
    x_2d = rng.standard_normal((t_len, 2))
    ts_ok = start_ts + np.arange(t_len, dtype=np.int64) * NS_PER_DAY

    # 1) ANY chronological inversion (including pre-1970 negative timestamps!) MUST raise
    pos = inv_idx % (t_len - 1)
    ts_inv = ts_ok.copy()
    ts_inv[pos], ts_inv[pos + 1] = ts_inv[pos + 1], ts_inv[pos]
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        causal_hampel_mad_filter_fp64(x_2d, timestamps_ns=ts_inv)

    # 2) INT64_MIN (NaT sentinel) at ANY position MUST raise
    ts_nat = ts_ok.copy()
    ts_nat[pos] = np.iinfo(np.int64).min
    with pytest.raises(ValueError, match="INT64_MIN"):
        causal_hampel_mad_filter_fp64(x_2d, timestamps_ns=ts_nat)

    # 3) uint64 > INT64_MAX (silent two's-complement wraparound) MUST raise
    u64_clk = np.arange(t_len, dtype=np.uint64)
    u64_clk[pos] = np.uint64(u64_hi)
    with pytest.raises(ValueError, match="uint64"):
        causal_hampel_mad_filter_fp64(x_2d, timestamps_ns=u64_clk)

    # 4) ANY negative asset_id (PADDING_ASSET_UID == -1 or any < 0) at ANY position MUST raise
    aids_neg = np.full(t_len, 7, dtype=np.int64)
    aids_neg[pos] = neg_aid
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        causal_hampel_mad_filter_fp64(x_2d, timestamps_ns=ts_ok, asset_ids=aids_neg)

    aids_3d_neg = np.array([neg_aid, 7], dtype=np.int64)
    x_3d = rng.standard_normal((t_len, 2, 2))
    y_3d = rng.standard_normal((t_len, 2))
    cfg = FeaturePurityGateConfig(
        dataset_era="dataset_2000", max_horizon_sessions=1, purge_gap_sessions=1, embargo_sessions=1
    )
    with pytest.raises(ValueError, match="PADDING_ASSET_UID"):
        ZeroNoisePurifierPipelineV15(gate_config=cfg).fit_purged(
            x_3d,
            y_3d,
            np.arange(t_len, dtype=np.int64),
            val_start_session=t_len - 1,
            asset_ids=aids_3d_neg,
        )


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=12, max_value=24),
    split_frac=st.floats(min_value=0.30, max_value=0.70),
    window=st.integers(min_value=3, max_value=8),
    exclude_current=st.booleans(),
    quarantine_mode=st.sampled_from(["soft_clip", "median", "nan"]),
    shock=st.floats(min_value=-1e7, max_value=1e7, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_p0_17_asset_identity_reset_and_causal_zero_bleed(
    t_len: int,
    split_frac: float,
    window: int,
    exclude_current: bool,
    quarantine_mode: str,
    shock: float,
    seed: int,
) -> None:
    """Property P0-17: Replacement asset inherits 0.000e+00 Hampel history & 0.000e+00 future."""
    rng = np.random.default_rng(seed)
    k = max(3, min(t_len - 3, int(round(t_len * split_frac))))
    x = rng.standard_normal((t_len, 2))
    aids = np.tile(np.array([10, 20], dtype=np.int64), (t_len, 1))
    aids[k:, 0] = 999

    # Mutate previous occupant (t < k) in slot 0 -> replacement asset (t >= k) MUST have 0.0 drift!
    x_mut_prev = x.copy()
    x_mut_prev[:k, 0] = shock
    res_base = causal_hampel_mad_filter_fp64(
        x,
        window=window,
        min_obs=2,
        exclude_current=exclude_current,
        quarantine_mode=quarantine_mode,
        asset_ids=aids,
    ).filtered
    res_prev = causal_hampel_mad_filter_fp64(
        x_mut_prev,
        window=window,
        min_obs=2,
        exclude_current=exclude_current,
        quarantine_mode=quarantine_mode,
        asset_ids=aids,
    ).filtered
    assert _max_abs_diff_exact(res_base[k:, 0], res_prev[k:, 0]) == 0.0

    # Mutate future rows (t > k) -> prefix (t <= k) MUST have 0.0 drift!
    x_mut_fut = x.copy()
    x_mut_fut[k + 1 :, :] = shock
    res_fut = causal_hampel_mad_filter_fp64(
        x_mut_fut,
        window=window,
        min_obs=2,
        exclude_current=exclude_current,
        quarantine_mode=quarantine_mode,
        asset_ids=aids,
    ).filtered
    assert _max_abs_diff_exact(res_base[: k + 1], res_fut[: k + 1]) == 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=5, max_value=14),
    n_assets=st.integers(min_value=2, max_value=16),
    method=st.sampled_from(["constant_residual", "rie", "hybrid_rie"]),
    sigma2_mode=st.sampled_from(["fit", "unit"]),
    shift=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_p1_19_rmt_centered_df_mass_psd_full_rank_trace_and_shift_scale_invariance(
    t_len: int,
    n_assets: int,
    method: str,
    sigma2_mode: str,
    shift: float,
    scale: float,
    seed: int,
) -> None:
    """Property P1-19: Exact df=T-1, MP mass, PSD, full active rank, trace, & affine invariance."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t_len, n_assets))
    res = rmt_mp_denoise_causal_fp64(x, method=method, sigma2_mode=sigma2_mode)

    expected_q = float(n_assets) / float(t_len - 1)
    assert res.q_ratio == pytest.approx(expected_q, abs=1e-15)
    assert res.mp_zero_atom_mass == pytest.approx(max(0.0, 1.0 - 1.0 / expected_q), abs=1e-15)
    assert int(np.sum(res.raw_eigenvalues > 1e-11)) <= min(n_assets, t_len - 1)
    assert res.is_psd
    assert res.min_corr_eigenvalue > 0.0
    assert res.is_full_active_rank
    assert res.active_subspace_rank == n_assets
    assert res.trace_corr_abs_error <= 1e-11
    assert float(np.max(np.abs(res.corr_denoised - res.corr_denoised.T))) <= 1e-13

    # Exact shift & positive scale invariance of denoised correlation matrix!
    x_aff = x * scale + shift
    res_aff = rmt_mp_denoise_causal_fp64(x_aff, method=method, sigma2_mode=sigma2_mode)
    assert float(np.max(np.abs(res.corr_denoised - res_aff.corr_denoised))) <= 1e-9


@settings(derandomize=True, max_examples=40, deadline=None, database=None)
@given(
    n_obs=st.integers(min_value=16, max_value=36),
    exp_pow2=st.integers(min_value=-1074, max_value=950),
    regression=st.sampled_from(["c", "ct"]),
    nlags=st.integers(min_value=0, max_value=3),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_p1_20_kpss_adf_full_ieee_scale_subnormal_to_huge_and_shift_invariance(
    n_obs: int,
    exp_pow2: int,
    regression: str,
    nlags: int,
    seed: int,
) -> None:
    """Property P1-20: KPSS/ADF exact scale invariance over [2^-1074..2^950] & +2^53 shifts."""
    rng = np.random.default_rng(seed)
    # Even-integer non-constant walk so BOTH *2^-1074 (subnormal) and +2^53 remain 100% exact!
    steps = rng.choice([-4.0, -2.0, 2.0, 4.0], size=n_obs)
    x_base = np.cumsum(steps)
    # Ensure genuinely non-linear for "ct" as well
    if float(np.ptp(x_base)) == 0.0:
        x_base[0] += 2.0

    x_scaled = np.ldexp(x_base, max(-512, min(512, exp_pow2)))
    rem = exp_pow2 - max(-512, min(512, exp_pow2))
    while rem != 0:
        step = max(-512, min(512, rem))
        x_scaled = np.ldexp(x_scaled, step)
        rem -= step
    assert np.all(np.isfinite(x_scaled))

    k_base = kpss_test_fp64(x_base, regression=regression, nlags=nlags)
    k_scaled = kpss_test_fp64(x_scaled, regression=regression, nlags=nlags)
    assert math.isfinite(k_scaled.stat)
    assert abs(k_base.stat - k_scaled.stat) <= 1e-11 * max(1.0, abs(k_base.stat))

    # Exact +2^53 shift invariance (all even integers remain exact & distinct at 2^53!)
    x_shift = x_base + float(2**53)
    k_shift = kpss_test_fp64(x_shift, regression=regression, nlags=nlags)
    assert abs(k_base.stat - k_shift.stat) <= 1e-11 * max(1.0, abs(k_base.stat))

    # ADF scale invariance over ALL [2^-1074..2^950] and +2^53 shift invariance
    adf_base = adf_test_fp64(x_base, fixed_lag=1, regression=regression)
    adf_scaled = adf_test_fp64(x_scaled, fixed_lag=1, regression=regression)
    adf_shift = adf_test_fp64(x_shift, fixed_lag=1, regression=regression)
    assert math.isfinite(adf_scaled.t_stat)
    assert abs(adf_base.t_stat - adf_scaled.t_stat) <= 1e-10 * max(1.0, abs(adf_base.t_stat))
    assert abs(adf_base.t_stat - adf_shift.t_stat) <= 1e-10 * max(1.0, abs(adf_base.t_stat))

    # Constant series at ANY binary64 scale (including subnormal 2^-1074) -> KPSS==0, ADF==0
    c_val = math.ldexp(1.0, max(-1074, min(950, exp_pow2)))
    assert kpss_test_fp64(np.full(n_obs, c_val), regression=regression, nlags=nlags).stat == 0.0
    assert adf_test_fp64(np.full(n_obs, c_val), fixed_lag=1, regression=regression).t_stat == 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    era_mkt_h=st.sampled_from(
        [
            ("dataset_1926", MarketId.US_EQ, AlphaDomain.MICROSTRUCTURE_HAWKES_BVC, "H_1M"),
            ("dataset_1926", MarketId.US_EQ, AlphaDomain.PRICE_MOMENTUM_REVERSION, "H_5M"),
            ("dataset_2000", MarketId.US_EQ, AlphaDomain.PRICE_MOMENTUM_REVERSION, "H_1D"),
            ("dataset_2000", MarketId.CN_A, AlphaDomain.MICROSTRUCTURE_HAWKES_BVC, "H_1M"),
            (
                "dataset_2000",
                MarketId.CRYPTO_24X7,
                AlphaDomain.VOLATILITY_ROUGHVOL_JUMPS_VRP,
                "H_1H",
            ),
        ]
    ),
    days_before_start=st.integers(min_value=1, max_value=3650),
    post_seal_days=st.integers(min_value=0, max_value=365),
    extra_source_rows=st.integers(min_value=0, max_value=10),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_p1_21_empirical_coverage_bounds_seal_tamper_and_downsampling(
    era_mkt_h: tuple[str, MarketId, AlphaDomain, str],
    days_before_start: int,
    post_seal_days: int,
    extra_source_rows: int,
    seed: int,
) -> None:
    """Property P1-21: Pre-start, post-seal, missing clocks/src, downsampling & tamper all fail."""
    era, mkt, dom, h_code = era_mkt_h
    rng = np.random.default_rng(seed)
    n_rows = 12
    feats = rng.standard_normal((n_rows, 3))
    canon_start = _canonical_cell_min_start_ts_ns(era, mkt, dom, h_code)

    # 1) ANY observation preceding canonical start MUST fail closed
    ts_early = np.linspace(
        max(EARLIEST_VALID_TS_NS, canon_start - days_before_start * NS_PER_DAY),
        canon_start + 30 * NS_PER_DAY,
        n_rows,
        dtype=np.int64,
    )
    if ts_early[0] < canon_start:
        with pytest.raises(ValueError, match="precedes canonical cell start"):
            compute_empirical_evidence_from_arrays(
                dataset_era=era,
                market_id=mkt,
                domain=dom,
                horizon_code=h_code,
                features=feats,
                timestamps_ns=ts_early,
                label_avail_ts_ns=ts_early + NS_PER_DAY,
                n_source_rows=n_rows,
                data_mode=DataMode.MODE_A_PRE2024,
            )

    # 2) ANY Mode A observation or label maturity >= SEAL_CUTOFF_TS_NS MUST raise SealViolationError
    ts_ok = np.linspace(canon_start, SEAL_CUTOFF_TS_NS - 5 * NS_PER_DAY, n_rows, dtype=np.int64)
    lbl_breach = ts_ok.copy()
    lbl_breach[-1] = SEAL_CUTOFF_TS_NS + post_seal_days * NS_PER_DAY
    with pytest.raises(SealViolationError):
        compute_empirical_evidence_from_arrays(
            dataset_era=era,
            market_id=mkt,
            domain=dom,
            horizon_code=h_code,
            features=feats,
            timestamps_ns=ts_ok,
            label_avail_ts_ns=lbl_breach,
            n_source_rows=n_rows,
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # 3) Valid computation: exact zero-downsampling truth & tamper rejection
    lbl_ok = ts_ok + NS_PER_DAY
    ev = compute_empirical_evidence_from_arrays(
        dataset_era=era,
        market_id=mkt,
        domain=dom,
        horizon_code=h_code,
        features=feats,
        timestamps_ns=ts_ok,
        label_avail_ts_ns=lbl_ok,
        n_source_rows=n_rows + extra_source_rows,
        data_mode=DataMode.MODE_A_PRE2024,
    )
    assert ev.is_verifier_authenticated(expected_key=(era, mkt, dom, h_code))
    assert ev.zero_downsampling_verified == (extra_source_rows == 0)
    assert ev.rmt_active_rank_ratio == 1.0

    # 4) Generalized P1-21 Pass 4B property: ANY conflicting (n_source_rows != source_row_count)
    # across direct arrays, dict observations, OR on-disk .npz archives MUST fail closed!
    src_a = n_rows + extra_source_rows
    src_b = src_a + 1 + (seed % 17)
    with pytest.raises(ValueError, match="Conflicting n_source_rows vs source_row_count"):
        compute_empirical_evidence_from_arrays(
            dataset_era=era,
            market_id=mkt,
            domain=dom,
            horizon_code=h_code,
            features=feats,
            timestamps_ns=ts_ok,
            label_avail_ts_ns=lbl_ok,
            n_source_rows=src_a,
            source_row_count=src_b,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    cell_key = (era, mkt, dom, h_code)
    mat_ref = DualDatasetPatternCoverageMatrix.build_canonical_v15(
        data_mode=DataMode.MODE_A_PRE2024
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        npz_bad = Path(tmp_dir) / "conflict.npz"
        np.savez(
            npz_bad,
            features=feats,
            timestamps_ns=ts_ok,
            label_avail_ts_ns=lbl_ok,
            n_source_rows=np.int64(src_a),
            source_row_count=np.int64(src_b),
        )
        with pytest.raises(ValueError, match="Conflicting n_source_rows vs source_row_count"):
            verify_empirical_coverage(
                mat_ref, {cell_key: {"npz_path": str(npz_bad)}}, raise_on_failure=False
            )

    # 5) Generalized Pass 5B-1 property: duplicate canonical cell aliases (era or horizon aliases)
    # MUST fail closed in BOTH insertion orders across verify_empirical_coverage & with_empirical!
    era_short = "1926" if era == "dataset_1926" else "2000"
    alias_key = (era_short, mkt, dom, h_code.lower())
    obs_a = {
        "features": feats,
        "timestamps_ns": ts_ok,
        "label_avail_ts_ns": lbl_ok,
        "n_source_rows": src_a,
    }
    obs_b = {
        "features": feats,
        "timestamps_ns": ts_ok,
        "label_avail_ts_ns": lbl_ok,
        "n_source_rows": src_b,
    }
    for pair in ({alias_key: obs_a, cell_key: obs_b}, {cell_key: obs_b, alias_key: obs_a}):
        with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
            verify_empirical_coverage(mat_ref, pair, raise_on_failure=False)
    for ev_pair in ({alias_key: ev, cell_key: ev}, {cell_key: ev, alias_key: ev}):
        with pytest.raises(ValueError, match="Duplicate canonical coverage cell key"):
            mat_ref.with_empirical_evidence(ev_pair)

    # Tampered receipt with identical canonical fields but caller-constructed MUST fail auth!
    tampered = CellEmpiricalEvidence(
        n_observations=ev.n_observations,
        n_source_rows=ev.n_source_rows,
        n_retained_rows=ev.n_retained_rows,
        observed_min_ts_ns=ev.observed_min_ts_ns,
        observed_max_ts_ns=ev.observed_max_ts_ns,
        observed_max_label_avail_ts_ns=ev.observed_max_label_avail_ts_ns,
        measured_max_pairwise_corr=ev.measured_max_pairwise_corr,
        rmt_active_rank=ev.rmt_active_rank,
        rmt_active_assets=ev.rmt_active_assets,
        evidence_sha256=ev.evidence_sha256,
        dataset_era=ev.dataset_era,
        market_id=ev.market_id,
        domain=ev.domain,
        horizon_code=ev.horizon_code,
        source_data_sha256=ev.source_data_sha256,
        evidence_source=ev.evidence_source,
    )
    assert not tampered.is_verifier_authenticated(expected_key=(era, mkt, dom, h_code))


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    token=st.sampled_from(
        [
            *CANONICAL_12_HORIZON_CODES,
            *list(HorizonSlot12),
            *list(HorizonId),
            "H_1MIN",
            "h_1min",
            "H_7D",
            "h_1mth",
            "h_3mth",
        ]
    )
)
def test_prop_pass1a_p1_1_horizon_alias_idempotence_and_pre1992_closure(token: object) -> None:
    """Property Pass 1A P1-1: Horizon normalization is idempotent & enforces pre-1992 absence."""
    is_intra, canon = _normalize_canonical_horizon_code_12(token)  # type: ignore[arg-type]
    assert canon in CANONICAL_12_HORIZON_CODES
    assert is_intra == is_intraday_horizon(canon, vocabulary="12_slot")
    is_intra2, canon2 = _normalize_canonical_horizon_code_12(canon)
    assert canon2 == canon and is_intra2 == is_intra
    # Unknown non-contract aliases MUST fail closed
    for unknown in ("H_1MO", "H_3MO", "H_2D"):
        with pytest.raises(ValueError, match="unknown horizon code"):
            _normalize_canonical_horizon_code_12(unknown)

    if is_intra:
        with pytest.raises(ValueError, match="ERA_ABSENT"):
            PatternCoverageEntry(
                dataset_era="dataset_1926",
                market_id=MarketId.US_EQ,
                domain=AlphaDomain.MICROSTRUCTURE_HAWKES_BVC,
                horizon_code=token,  # type: ignore[arg-type]
                feature_names=("micro_prop_test",),
                min_ts_ns=INTRADAY_ERA_START_TS_NS,
                max_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
                max_public_avail_ts_ns=SEAL_CUTOFF_TS_NS - 2 * NS_PER_DAY,
                max_label_avail_ts_ns=SEAL_CUTOFF_TS_NS - NS_PER_DAY,
                pre_1992_presence=EraTag.FRESH,
                post_1992_presence=EraTag.FRESH,
            )


@settings(derandomize=True, max_examples=32, deadline=None, database=None)
@given(
    cls_base=st.sampled_from(["finite", "nan", "posinf", "neginf"]),
    cls_mut=st.sampled_from(["finite", "nan", "posinf", "neginf"]),
    row_idx=st.integers(min_value=0, max_value=9),
)
def test_prop_p1_22_ieee_special_value_probe_all_16_class_pairs(
    cls_base: str,
    cls_mut: str,
    row_idx: int,
) -> None:
    """Property P1-22: All 12 off-diagonal IEEE class flips give drift==+inf; identical == 0.0."""
    val_map = {
        "finite": 1.25,
        "nan": float("nan"),
        "posinf": float("inf"),
        "neginf": float("-inf"),
    }
    raw = np.ones((16, 2), dtype=np.float64)

    def builder(inp: np.ndarray) -> np.ndarray:
        out = np.zeros((16, 2, 1), dtype=np.float64)
        is_mutated = float(np.max(np.abs(inp[11:]))) > 10.0
        out[row_idx, 0, 0] = val_map[cls_mut] if is_mutated else val_map[cls_base]
        return out

    gate = FeaturePurityGateV15(FeaturePurityGateConfig())
    drifts = gate._run_future_mutation_probe(
        feature_builder=builder, raw_inputs=raw, split_idx=9, n_features=1
    )
    if cls_base != cls_mut:
        assert math.isinf(drifts[0]) and drifts[0] > 0.0
    else:
        assert drifts[0] == 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    d_val=st.floats(min_value=0.0, max_value=1.0),
    t_len=st.integers(min_value=14, max_value=28),
    scale=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False),
    shift=st.floats(min_value=-1e5, max_value=1e5, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_ffd_homogeneity_d0_d1_and_causal_prefix_invariance(
    d_val: float,
    t_len: int,
    scale: float,
    shift: float,
    seed: int,
) -> None:
    """Implicit Invariant: FFD homogeneity, d=0 identity, d=1 diff+shift invariance & causality."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(t_len)
    f_base = fracdiff_ffd_causal_fp64(x, d_val, thresh=1e-3, max_width=10)
    f_scaled = fracdiff_ffd_causal_fp64(x * scale, d_val, thresh=1e-3, max_width=10)
    fin = np.isfinite(f_base)
    assert np.array_equal(fin, np.isfinite(f_scaled))
    if bool(np.any(fin)):
        assert float(np.max(np.abs(f_scaled[fin] - scale * f_base[fin]))) <= 1e-10 * scale * max(
            1.0, float(np.max(np.abs(f_base[fin])))
        )

    # d=0 identity & d=1 exact shift-invariant first difference
    assert _max_abs_diff_exact(fracdiff_ffd_causal_fp64(x, 0.0), x) == 0.0
    f_d1 = fracdiff_ffd_causal_fp64(x, 1.0)
    f_d1_shift = fracdiff_ffd_causal_fp64(x + shift, 1.0)
    assert np.isnan(f_d1[0])
    assert float(np.max(np.abs(f_d1[1:] - np.diff(x)))) <= 1e-13
    assert float(np.max(np.abs(f_d1[1:] - f_d1_shift[1:]))) <= 1e-10 * max(1.0, abs(shift) * 1e-12)

    # Strict 0.000e+00 causality on arbitrary cutoff
    t_cut = t_len // 2
    x_fut = x.copy()
    x_fut[t_cut + 1 :] = -99999.0
    f_fut = fracdiff_ffd_causal_fp64(x_fut, d_val, thresh=1e-3, max_width=10)
    assert _max_abs_diff_exact(f_base[: t_cut + 1], f_fut[: t_cut + 1]) == 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=14, max_value=24),
    window=st.integers(min_value=5, max_value=9),
    n_sigma=st.floats(min_value=2.5, max_value=5.0),
    soft_slack=st.floats(min_value=0.5, max_value=2.0),
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=1e2, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_hampel_affine_equivariance_and_soft_clip_bounds(
    t_len: int,
    window: int,
    n_sigma: float,
    soft_slack: float,
    shift: float,
    scale: float,
    seed: int,
) -> None:
    """Implicit Invariant: Causal Hampel affine equivariance & exact monotone soft-clip bounds."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(t_len)
    x[t_len - 2] = 50.0  # guaranteed outlier
    r1 = causal_hampel_mad_filter_fp64(
        x, window=window, n_sigma=n_sigma, soft_slack=soft_slack, scale_floor=1e-12
    )
    r2 = causal_hampel_mad_filter_fp64(
        x * scale + shift,
        window=window,
        n_sigma=n_sigma,
        soft_slack=soft_slack,
        scale_floor=1e-12,
    )
    assert np.array_equal(r1.outlier_mask, r2.outlier_mask)
    assert float(np.max(np.abs(r2.filtered - (r1.filtered * scale + shift)))) <= 1e-9 * max(
        1.0, abs(shift) + scale * 50.0
    )

    # Every flagged outlier strictly satisfies n_sigma*sig <= |f - med| < (n_sigma+slack)*sig
    for idx in np.flatnonzero(r1.outlier_mask):
        dev = abs(float(r1.filtered[idx]) - float(r1.rolling_median[idx]))
        sig = float(r1.rolling_scale[idx])
        assert dev >= n_sigma * sig - 1e-12
        assert dev < (n_sigma + soft_slack) * sig + 1e-12
        assert (float(r1.filtered[idx]) - float(r1.rolling_median[idx])) * (
            float(x[idx]) - float(r1.rolling_median[idx])
        ) > 0.0


@settings(derandomize=True, max_examples=30, deadline=None, database=None)
@given(
    t_len=st.integers(min_value=12, max_value=28),
    flat_pos=st.integers(min_value=2, max_value=20),
    flat_len=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_stale_quote_and_roll_bounce_algebraic_bounds_and_causality(
    t_len: int,
    flat_pos: int,
    flat_len: int,
    seed: int,
) -> None:
    """Implicit Invariant: Stale-quote run recurrence, Roll bounds, & 0.000e+00 causality."""
    rng = np.random.default_rng(seed)
    px = np.exp(np.cumsum(rng.normal(0.0, 0.02, size=t_len))) * 100.0
    p0 = flat_pos % (t_len - 2)
    p1 = min(t_len, p0 + flat_len)
    px[p0:p1] = px[p0]

    stale = detect_stale_quotes_and_flatlines_causal_fp64(px, min_stale_run=3)
    assert int(stale.flatline_run_length[p1 - 1]) >= (p1 - p0 - 1)
    assert np.array_equal(stale.is_stale, stale.flatline_run_length >= 3)
    for idx_f in range(p0 + 1, p1):
        cur_run = int(stale.flatline_run_length[idx_f])
        prev_run = int(stale.flatline_run_length[idx_f - 1])
        assert cur_run == prev_run + 1
    t_cut = t_len // 2
    px_fut = px.copy()
    px_fut[t_cut + 1 :] = 12345.0
    stale_fut = detect_stale_quotes_and_flatlines_causal_fp64(px_fut, min_stale_run=3)
    assert np.array_equal(
        stale.flatline_run_length[: t_cut + 1], stale_fut.flatline_run_length[: t_cut + 1]
    )

    roll = estimate_roll_bid_ask_bounce_causal_fp64(px, window=6, min_obs=4)
    fin_sp = np.isfinite(roll.effective_spread)
    if bool(np.any(fin_sp)):
        assert bool(np.all(roll.effective_spread[fin_sp] >= 0.0))
        assert (
            float(
                np.max(
                    np.abs(roll.bounce_half_spread[fin_sp] - 0.5 * roll.effective_spread[fin_sp])
                )
            )
            <= 1e-15
        )
    fin_sh = np.isfinite(roll.noise_variance_share)
    if bool(np.any(fin_sh)):
        assert bool(np.all(roll.noise_variance_share[fin_sh] >= 0.0))
        assert bool(np.all(roll.noise_variance_share[fin_sh] <= 1.0))
    roll_fut = estimate_roll_bid_ask_bounce_causal_fp64(px_fut, window=6, min_obs=4)
    assert (
        _max_abs_diff_exact(
            roll.effective_spread[: t_cut + 1], roll_fut.effective_spread[: t_cut + 1]
        )
        == 0.0
    )
