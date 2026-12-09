"""Comprehensive deterministic & Hypothesis tests for Unit W2-F causal denoising stack."""

from __future__ import annotations

import ast
import json
import math
import os
import subprocess
import sys
from collections import UserList, deque
from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from mars_titan.v15.contracts.types import (
    EARLIEST_PRE_1926_TS_NS,
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    PADDING_TS_NS,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    SealViolationError,
)
from mars_titan.v15.data_pipeline import causal_denoising_innovations_v2 as cdi
from mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 import (
    CANONICAL_FIVE_FAMILIES,
    LEGAL_FM8_PARTITION_IDS,
    WAVELET_SCALING_FILTERS_FP64,
    PITMaturityViolationError,
    V15CausalDenoisingConfig,
    V15CausalDenoisingPipeline,
    assert_canonical_family_id,
    assert_strict_ieee_fp32_runtime,
    causal_cross_modal_consensus_denoise_fp64,
    causal_huber_kalman_state_space_fp64,
    causal_inverse_noise_weights_fp32,
    causal_inverse_noise_weights_fp64,
    causal_james_stein_shrinkage_fp64,
    causal_modwt_bayes_shrink_fp64,
    causal_rmt_rie_cross_sectional_denoise_fp64,
    dyadic_safe_corr_1d_fp64,
    enforce_strict_ieee_fp32,
    get_modwt_filter_bank_fp64,
    purged_fdr_signal_gate_fp64,
)

_MODULE_PATH = Path(cdi.__file__).resolve()
_LEGAL_PARTS_LIST = sorted(LEGAL_FM8_PARTITION_IDS)
_NS_DAY = 86_400 * 1_000_000_000


class _ForeignEnum(IntEnum):
    ZERO = 0
    ONE = 1


class _ArraySub(np.ndarray):
    """Minimal ndarray subclass used to assert fail-closed subclass rejection."""


@pytest.fixture(autouse=True)
def _restore_ieee_fp32_knobs():
    """Ensure every test starts and ends with strict IEEE FP32 PyTorch backend settings."""
    enforce_strict_ieee_fp32()
    prev_dtype = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(prev_dtype)
        enforce_strict_ieee_fp32()


def _make_mode_a_ts(t_len: int, start_ns: int = 946_684_800_000_000_000) -> np.ndarray:
    return start_ns + np.arange(t_len, dtype=np.int64) * _NS_DAY


# ---------------------------------------------------------------------------
# 1. Static AST, Zero-Complex, Zero-hasattr, Zero-Assert & Import-Purity Tests
# ---------------------------------------------------------------------------


def test_static_ast_zero_assert_zero_hasattr_zero_complex():
    source = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MODULE_PATH))

    bare_asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert bare_asserts == [], f"Found bare ast.Assert at lines {bare_asserts}"

    hasattr_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hasattr"
    ]
    assert hasattr_calls == [], f"Found hasattr() calls at lines {hasattr_calls}"

    complex_calls = [
        node.lineno
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "complex"
        )
        or (isinstance(node, ast.Constant) and isinstance(node.value, complex))
        or (isinstance(node, ast.Attribute) and node.attr.startswith("complex"))
    ]
    assert complex_calls == [], f"Found complex* constructs at lines {complex_calls}"

    for bad_token in ("torch.bfloat16", "torch.float16", "np.float16", "float8_", "float4_"):
        assert bad_token not in source, f"Forbidden reduced-precision token {bad_token!r} found"


def test_clean_boot_zero_import_time_knob_mutation():
    probe = r"""
import json, torch
def snap():
    be = torch.backends
    def r(obj, attr):
        if obj is None:
            return None
        try:
            return getattr(obj, attr)
        except Exception as e:
            return f"ERR:{type(e).__name__}"
    cuda = getattr(be, "cuda", None)
    mm = getattr(cuda, "matmul", None)
    cd = getattr(be, "cudnn", None)
    mk = getattr(be, "mkldnn", None)
    return {
        "default_dtype": str(torch.get_default_dtype()),
        "matmul_prec": torch.get_float32_matmul_precision(),
        "be_fp32": r(be, "fp32_precision"),
        "cuda_mm_fp32": r(mm, "fp32_precision"),
        "cuda_mm_tf32": r(mm, "allow_tf32"),
        "cudnn_fp32": r(cd, "fp32_precision"),
        "cudnn_conv_fp32": r(getattr(cd, "conv", None), "fp32_precision"),
        "cudnn_rnn_fp32": r(getattr(cd, "rnn", None), "fp32_precision"),
        "cudnn_tf32": r(cd, "allow_tf32"),
        "mkldnn_fp32": r(mk, "fp32_precision"),
        "mkldnn_mm_fp32": r(getattr(mk, "matmul", None), "fp32_precision"),
        "mkldnn_conv_fp32": r(getattr(mk, "conv", None), "fp32_precision"),
        "mkldnn_rnn_fp32": r(getattr(mk, "rnn", None), "fp32_precision"),
    }
before = snap()
import mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 as m
after = snap()
print(json.dumps({"before": before, "after": after, "schema": m.SCHEMA_VERSION}))
"""
    repo_root = _MODULE_PATH.parents[4]
    src_dir = str(repo_root / "src")
    probe_with_path = f"import sys; sys.path.insert(0, {src_dir!r})\n" + probe
    proc = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", probe_with_path],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    data = json.loads(proc.stdout.strip())
    assert data["before"] == data["after"]
    assert data["schema"] == cdi.SCHEMA_VERSION


def test_legal_fm8_partitions_exact_nine_codes():
    assert LEGAL_FM8_PARTITION_IDS == frozenset({17, 18, 22, 23, 35, 38, 39, 52, 53})
    assert CANONICAL_FIVE_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    for fam in CANONICAL_FIVE_FAMILIES:
        assert assert_canonical_family_id(fam) == fam
    with pytest.raises(TypeError, match="family_id must be exact str"):
        assert_canonical_family_id(1)
    with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
        assert_canonical_family_id("F6")
    with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
        assert_canonical_family_id("f1")


# ---------------------------------------------------------------------------
# 2. Wavelet Filter Bank Orthonormality & Vanishing Moments
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("wavelet", "expected_len", "expected_moments"),
    [("haar", 2, 1), ("d4", 4, 2), ("db4", 8, 4), ("sym4", 8, 4)],
)
def test_wavelet_filter_bank_exact_identities(wavelet, expected_len, expected_moments):
    h_dwt = np.asarray(WAVELET_SCALING_FILTERS_FP64[wavelet], dtype=np.float64)
    assert h_dwt.size == expected_len
    assert abs(float(np.sum(h_dwt)) - math.sqrt(2.0)) < 1e-14
    assert abs(float(np.sum(h_dwt * h_dwt)) - 1.0) < 1e-14
    for m in range(1, expected_len // 2):
        assert abs(float(np.dot(h_dwt[: expected_len - 2 * m], h_dwt[2 * m :]))) < 1e-14

    g_tilde, h_tilde = get_modwt_filter_bank_fp64(wavelet)
    assert abs(float(np.sum(g_tilde)) - 1.0) < 1e-15
    assert abs(float(np.sum(h_tilde))) < 1e-14
    ks = np.arange(expected_len, dtype=np.float64)
    for p in range(expected_moments):
        assert abs(float(np.sum(h_tilde * (ks**p)))) < 1e-13

    with pytest.raises(ValueError, match="Unsupported wavelet"):
        get_modwt_filter_bank_fp64("coif99")


# ---------------------------------------------------------------------------
# 3. Innovation 1: RMT Marchenko-Pastur + Pure-Real BBP RIE
# ---------------------------------------------------------------------------


def test_real_bbp_rie_matches_complex_reference_to_machine_eps():
    rng = np.random.default_rng(11)
    eigvals = np.sort(rng.uniform(0.1, 2.5, size=14))[::-1]
    eigvals[0] = 6.2
    eigvals[1] = 3.4
    eigvals *= 14.0 / np.sum(eigvals)
    q_ratio = 14.0 / 60.0
    sigma_sq = 0.45
    real_out = cdi._real_bbp_rie_eigenvalues_fp64(eigvals, q_ratio, sigma_sq)

    # Analytical complex reference computed only inside test!
    eta = max(sigma_sq / math.sqrt(14.0), 1e-6)
    xi_ref = np.empty(14, dtype=np.float64)
    for k in range(14):
        lk = float(eigvals[k])
        zk = complex(lk, -eta)
        g_z = np.sum(1.0 / (zk - np.delete(eigvals, k))) / 14.0
        xi_ref[k] = lk / (abs(1.0 - q_ratio + q_ratio * zk * g_z) ** 2)
    xi_ref = cdi._pava_nonincreasing_fp64(xi_ref)
    xi_ref *= np.sum(eigvals) / np.sum(xi_ref)
    xi_ref = cdi._project_simplex_floor_fp64(xi_ref, 1e-10)

    assert np.max(np.abs(real_out - xi_ref)) < 1e-13
    assert abs(float(np.sum(real_out)) - float(np.sum(eigvals))) < 1e-12
    assert np.all(np.diff(real_out) <= 1e-15)


@pytest.mark.parametrize("method", ["bbp_rie", "hybrid_rie", "lw_oracle_clipped"])
def test_rmt_recovers_systemic_factors_causality_fm8_and_scale(method):
    rng = np.random.default_rng(7)
    t_len, n_a, n_b = 85, 8, 6
    f_a = rng.normal(0.0, 0.02, size=(t_len, 2))
    load_a = rng.normal(0.0, 1.0, size=(2, n_a))
    true_a = f_a @ load_a
    obs_a = true_a + rng.normal(0.0, 0.015, size=(t_len, n_a))

    f_b = rng.normal(0.0, 0.03, size=(t_len, 1))
    load_b = rng.normal(0.0, 1.0, size=(1, n_b))
    obs_b = f_b @ load_b + rng.normal(0.0, 0.02, size=(t_len, n_b))

    x = np.concatenate([obs_a, obs_b], axis=1)
    parts = np.array([17] * n_a + [52] * n_b, dtype=np.int64)
    ts = _make_mode_a_ts(t_len)

    res = causal_rmt_rie_cross_sectional_denoise_fp64(
        x, parts, timestamps_ns=ts, window=45, min_periods=18, method=method
    )
    assert res.enabled is True
    # Exact common + idio == raw decomposition on valid entries
    assert np.max(np.abs(res.common_factor_projection + res.idiosyncratic_residual - x)) < 1e-14
    # Detects planted spikes in partition 17 and cuts MSE vs true systemic factor
    mse_raw = float(np.mean((obs_a[45:] - true_a[45:]) ** 2))
    mse_clean = float(np.mean((res.common_factor_projection[45:, :n_a] - true_a[45:]) ** 2))
    assert mse_clean < 0.7 * mse_raw
    assert int(np.median(res.n_signal_spikes[45:, 0])) >= 1
    assert np.all((res.bulk_noise_energy_fraction >= 0.0) & (res.bulk_noise_energy_fraction <= 1.0))
    assert np.all(res.effective_rank[45:, 0] >= 1.0)
    assert np.all(res.effective_rank[45:, 0] <= n_a + 1e-9)
    # PSD cleaned correlation with unit diagonal
    for pid, cmat in res.last_corr_denoised_by_partition.items():
        assert pid in (17, 52)
        assert np.allclose(np.diag(cmat), 1.0, atol=1e-12)
        assert float(np.min(np.linalg.eigvalsh(cmat))) > 0.0

    # Strict 0.000e+00 prefix causality
    x_fut = x.copy()
    x_fut[56:, :] = 1e9
    x_fut[60, 0] = float("nan")
    res_fut = causal_rmt_rie_cross_sectional_denoise_fp64(
        x_fut, parts, timestamps_ns=ts, window=45, min_periods=18, method=method
    )
    assert float(np.max(np.abs(res.denoised_signal[:56] - res_fut.denoised_signal[:56]))) == 0.0
    assert float(np.max(np.abs(res.effective_rank[:56] - res_fut.effective_rank[:56]))) == 0.0

    # Strict 0.000e+00 FM-8 cross-market bleed
    x_bleed = x.copy()
    x_bleed[:, n_a:] = -1e12
    x_bleed[30, n_a] = float("nan")
    res_bleed = causal_rmt_rie_cross_sectional_denoise_fp64(
        x_bleed, parts, timestamps_ns=ts, window=45, min_periods=18, method=method
    )
    assert (
        float(np.max(np.abs(res.denoised_signal[:, :n_a] - res_bleed.denoised_signal[:, :n_a])))
        == 0.0
    )

    # Exact dyadic positive homogeneity at 1e-12 and 1e150
    for scale in (1e-12, 1e150):
        res_s = causal_rmt_rie_cross_sectional_denoise_fp64(
            x * scale, parts, window=45, min_periods=18, method=method
        )
        rel = np.max(np.abs(res_s.denoised_signal / scale - res.denoised_signal)) / np.max(
            np.abs(x)
        )
        assert rel < 1e-11

    # enabled=False exact 0.000e+00 identity
    res_off = causal_rmt_rie_cross_sectional_denoise_fp64(x, parts, enabled=False)
    assert res_off.enabled is False
    assert float(np.max(np.abs(res_off.denoised_signal - x))) == 0.0


def test_rmt_edge_cases_constant_absent_stride_and_exclude_current():
    rng = np.random.default_rng(19)
    x = rng.normal(0.0, 1.0, size=(30, 3))
    x[:, 2] = 5.0  # constant column
    parts = np.array([18, 18, 18], dtype=np.int64)
    tags = np.ones((30, 3), dtype=np.int8)
    tags[10, :] = EraTag.ERA_ABSENT
    tags[12, 0] = EraTag.STALE_PIT  # stays active!
    res = causal_rmt_rie_cross_sectional_denoise_fp64(
        x,
        parts,
        era_tags=tags,
        window=20,
        min_periods=8,
        exclude_current_from_cov=True,
        recompute_stride=3,
        bulk_residual_shrink=0.3,
    )
    assert res.valid_mask[10, 0] is np.False_
    assert res.valid_mask[12, 0] is np.True_
    assert np.all(np.isfinite(res.denoised_signal))
    # Single-asset partition & all-absent partition
    r1 = causal_rmt_rie_cross_sectional_denoise_fp64(
        x[:, :1], np.array([35], dtype=np.int64), window=10, min_periods=4
    )
    assert np.allclose(r1.denoised_signal, x[:, :1])
    # All-constant window -> m_act < 2 branch
    r_const = causal_rmt_rie_cross_sectional_denoise_fp64(
        np.full((15, 2), 3.0), np.array([38, 38], dtype=np.int64), window=10, min_periods=5
    )
    assert np.allclose(r_const.denoised_signal, 3.0)
    # Insufficient complete rows branch
    x_nan = np.full((15, 2), float("nan"))
    x_nan[0, 0] = 1.0
    x_nan[14, 1] = 2.0
    r_nan = causal_rmt_rie_cross_sectional_denoise_fp64(
        x_nan, np.array([39, 39], dtype=np.int64), window=10, min_periods=5
    )
    assert np.all(np.isfinite(r_nan.denoised_signal))


# ---------------------------------------------------------------------------
# 4. Innovation 2: Strictly Backward-Causal A-Trous / MODWT Wavelet Denoiser
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wavelet", ["haar", "d4", "db4", "sym4"])
@pytest.mark.parametrize("rule", ["bayes_shrink", "sure_shrink", "hybrid_sure"])
def test_modwt_reconstruction_denoising_jump_preservation_and_causality(wavelet, rule):
    rng = np.random.default_rng(23)
    t_len = 160
    grid = np.linspace(0.0, 4.0 * math.pi, t_len)
    latent = np.sin(grid)
    noise = rng.normal(0.0, 0.25, size=t_len)
    sig = latent + noise
    sig[110] -= 4.5  # genuine crash shock (-18 sigma!)

    res = causal_modwt_bayes_shrink_fp64(
        sig,
        wavelet=wavelet,
        n_levels=3,
        mad_window=32,
        threshold_rule=rule,
        preserve_jumps=True,
        jump_z_threshold=4.0,
    )
    assert res.enabled is True
    # Exact zero-lookahead reconstruction: approx + sum(details) == sig
    recon = res.approx_coarse + np.sum(res.detail_levels, axis=0)
    assert float(np.max(np.abs(recon - sig))) < 1e-13
    assert float(np.max(np.abs(res.denoised_signal + res.residual_noise - sig))) < 1e-13

    # Reduces noise on smooth non-jump region
    mask_smooth = np.ones(t_len, dtype=np.bool_)
    mask_smooth[:32] = False
    mask_smooth[105:130] = False
    raw_var_diff = float(np.var(np.diff(sig[mask_smooth])))
    den_var_diff = float(np.var(np.diff(res.smooth_denoised_signal[mask_smooth])))
    assert den_var_diff < 0.7 * raw_var_diff

    # Crash shock detected with negative signed z-score & genuine shock magnitude preserved
    assert bool(res.jump_shock_mask[110]) is True
    assert res.jump_shock_zscore[110] < -4.0
    assert abs(res.denoised_signal[110] - latent[110]) > 3.5
    assert abs(res.denoised_signal[110] - sig[110]) < 0.75

    # Literal 0.000e+00 future-mutation causality
    sig_fut = sig.copy()
    sig_fut[90:] = 1e120
    sig_fut[95] = float("nan")
    res_fut = causal_modwt_bayes_shrink_fp64(
        sig_fut, wavelet=wavelet, n_levels=3, mad_window=32, threshold_rule=rule
    )
    assert float(np.max(np.abs(res.denoised_signal[:90] - res_fut.denoised_signal[:90]))) == 0.0
    assert float(np.max(np.abs(res.jump_shock_zscore[:90] - res_fut.jump_shock_zscore[:90]))) == 0.0


def test_modwt_2d_scale_homogeneity_anchor_and_disabled():
    rng = np.random.default_rng(31)
    x = rng.normal(0.0, 1.0, size=(90, 2))
    tags = np.ones((90, 2), dtype=np.int8)
    tags[:3, 0] = EraTag.ERA_ABSENT
    tags[40, 1] = EraTag.STALE_PIT
    parts = np.array([17, 53], dtype=np.int64)
    base = causal_modwt_bayes_shrink_fp64(x, era_tags=tags, fm8_partition_ids=parts, wavelet="sym4")
    assert np.all(base.denoised_signal[:3, 0] == 0.0)
    assert base.valid_mask[40, 1] is np.True_

    for scale in (1e-12, 1e150):
        rs = causal_modwt_bayes_shrink_fp64(
            x * scale, era_tags=tags, fm8_partition_ids=parts, wavelet="sym4"
        )
        rel = float(np.max(np.abs(rs.denoised_signal / scale - base.denoised_signal))) / float(
            np.max(np.abs(x))
        )
        assert rel < 1e-11

    # Pure constant signal + all-absent signal
    rc = causal_modwt_bayes_shrink_fp64(np.full(20, 1e12), wavelet="d4")
    assert float(np.max(np.abs(rc.denoised_signal - 1e12))) == 0.0
    ra = causal_modwt_bayes_shrink_fp64(
        np.ones(10), era_tags=np.full(10, -1, dtype=np.int8), wavelet="haar"
    )
    assert np.all(ra.denoised_signal == 0.0)

    # Disabled => exact 0.000e+00
    ro = causal_modwt_bayes_shrink_fp64(x, enabled=False)
    assert float(np.max(np.abs(ro.denoised_signal - x))) == 0.0


# ---------------------------------------------------------------------------
# 5. Innovation 3: Heavy-Tail Student-t / Huber Robust Kalman Filter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("robust_mode", ["student_t", "huber", "yaad_hybrid"])
def test_kalman_heavy_tail_outlier_rejection_gaps_stale_and_spd(robust_mode):
    rng = np.random.default_rng(41)
    t_len = 140
    latent = 10.0 + 0.05 * np.arange(t_len, dtype=np.float64)
    obs = latent + rng.normal(0.0, 0.2, size=t_len)
    obs[70] += 8.0  # +40-sigma bad tick!
    obs[90:95] = float("nan")  # 5-bar holiday / halt gap
    tags = np.ones(t_len, dtype=np.int8)
    tags[100] = EraTag.ERA_ABSENT
    tags[110] = EraTag.STALE_PIT
    ages = np.zeros(t_len, dtype=np.float64)
    ages[110] = 10.0  # stale by 2 * tau

    res = causal_huber_kalman_state_space_fp64(
        obs,
        era_tags=tags,
        staleness_age=ages,
        robust_mode=robust_mode,
        stale_tau=5.0,
        shock_z_threshold=4.0,
    )
    assert res.enabled is True
    # Exact Joseph SPD covariance everywhere
    assert np.all(res.min_cov_eigenvalue >= -1e-15)
    assert np.all(res.state_cov_trace >= 0.0)
    # Outlier at t=70 flagged and heavily down-weighted without corrupting latent level
    assert bool(res.shock_flag[70]) is True
    assert res.robust_weight[70] < 0.25
    assert abs(res.filtered_level[70] - latent[70]) < 1.5
    # Covariance & pred_std expand strictly during missing gap [90..94]
    assert np.all(np.diff(res.pred_std[90:95]) > 0.0)
    assert np.all(res.robust_weight[90:95] == 0.0)
    assert res.robust_weight[100] == 0.0
    # STALE_PIT (0) stays ACTIVE with decayed weight > 0
    assert 0.0 < res.robust_weight[110] < math.exp(-1.5)
    # Cuts MSE on clean noisy interior dramatically
    clean_idx = np.arange(25, 68)
    assert float(np.mean((res.filtered_level[clean_idx] - latent[clean_idx]) ** 2)) < float(
        np.mean((obs[clean_idx] - latent[clean_idx]) ** 2)
    )

    # Strict 0.000e+00 prefix causality
    obs_fut = obs.copy()
    obs_fut[65:] = -1e140
    res_fut = causal_huber_kalman_state_space_fp64(
        obs_fut, era_tags=tags, staleness_age=ages, robust_mode=robust_mode
    )
    assert float(np.max(np.abs(res.filtered_level[:65] - res_fut.filtered_level[:65]))) == 0.0

    # Dyadic scale equivariance across 1e-12 and 1e150
    for scale in (1e-12, 1e150):
        rs = causal_huber_kalman_state_space_fp64(
            obs * scale, era_tags=tags, staleness_age=ages, robust_mode=robust_mode
        )
        rel = float(np.max(np.abs(rs.filtered_level / scale - res.filtered_level))) / float(
            np.nanmax(np.abs(obs))
        )
        assert rel < 1e-11


def test_kalman_2d_constant_prefix_huge_jump_and_disabled():
    y = np.zeros((25, 2), dtype=np.float64)
    y[:, 0] = 5.0
    y[10:, 0] = 5.0 + np.linspace(0.0, 1.0, 15)
    y[:4, 1] = float("nan")
    y[4:12, 1] = 1.0
    y[12:, 1] = 1e18  # forces dynamic online dyadic rescale!
    parts = np.array([22, 23], dtype=np.int64)
    res = causal_huber_kalman_state_space_fp64(y, fm8_partition_ids=parts)
    assert np.all(np.isfinite(res.filtered_level))
    # All-absent input
    r_empty = causal_huber_kalman_state_space_fp64(np.full(8, float("nan")))
    assert np.all(r_empty.filtered_level == 0.0)
    # Disabled identity
    r_off = causal_huber_kalman_state_space_fp64(y, enabled=False)
    assert np.array_equal(r_off.filtered_level, y, equal_nan=True)


# ---------------------------------------------------------------------------
# 6. Innovation 4: Heteroscedastic Microstructure Inverse-Noise Weights
# ---------------------------------------------------------------------------


def test_inverse_noise_weights_precision_ordering_conservation_fm8_and_fp32():
    rng = np.random.default_rng(53)
    t_len, n_assets = 50, 6
    # Asset 0: low vol, high ADV; Asset 1: medium; Asset 2: huge bid-ask bounce & low ADV (part 17)
    # Assets 3..5 in partition 35
    close = np.full((t_len, n_assets), 100.0, dtype=np.float64)
    bounce = np.where(np.arange(t_len) % 2 == 0, 1.0, -1.0)
    close[:, 0] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, t_len)))
    close[:, 1] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, t_len)))
    close[:, 2] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, t_len)) + 0.03 * bounce)
    close[:, 3:] = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, (t_len, 3)), axis=0))
    open_px = close * np.exp(rng.normal(0.0, 0.001, (t_len, n_assets)))
    spread = np.array([0.002, 0.015, 0.06, 0.01, 0.02, 0.03])[None, :]
    high_px = np.maximum(open_px, close) * (1.0 + spread)
    low_px = np.minimum(open_px, close) / (1.0 + spread)
    # Inject overnight gap to exercise Corwin-Schultz overnight adjustment
    open_px[25, 1] *= 1.08
    high_px[25, 1] *= 1.08
    low_px[25, 1] *= 1.08
    close[25, 1] *= 1.08
    adv = np.tile(np.array([1e8, 1e7, 1e5, 5e7, 5e6, 5e5]), (t_len, 1))
    adv[30, 1] = float("nan")
    parts = np.array([17, 17, 17, 35, 35, 35], dtype=np.int64)
    tags = np.ones((t_len, n_assets), dtype=np.int8)
    tags[40, 0] = EraTag.STALE_PIT
    tags[41, 2] = EraTag.ERA_ABSENT
    ages = np.zeros((t_len, n_assets), dtype=np.float64)
    ages[40, 0] = 12.0

    res = causal_inverse_noise_weights_fp64(
        close,
        parts,
        open_px=open_px,
        high_px=high_px,
        low_px=low_px,
        adv_usd=adv,
        era_tags=tags,
        staleness_age=ages,
        window=15,
        w_min=0.2,
        w_max=2.5,
        normalize_mode="mean_one",
    )
    # Clean liquid asset 0 strictly outweighs noisy illiquid bouncing asset 2
    assert float(np.mean(res.weights[20:40, 0])) > float(np.mean(res.weights[20:40, 2])) * 2.0
    assert float(np.mean(res.roll_bounce_var[20:40, 2])) > 0.0
    assert float(np.mean(res.corwin_schultz_var[20:40, 2])) > 0.0
    # ERA_ABSENT gets exact 0.0; STALE_PIT remains active (> 0)
    assert res.weights[41, 2] == 0.0
    assert res.weights[40, 0] >= 0.2
    # Exact bounds & per-partition sum conservation
    for pid in (17, 35):
        cols = np.flatnonzero(parts == pid)
        for t in range(t_len):
            act = res.valid_mask[t, cols]
            w_act = res.weights[t, cols[act]]
            assert np.all((w_act >= 0.2 - 1e-14) & (w_act <= 2.5 + 1e-14))
            assert abs(float(np.sum(w_act)) - float(np.sum(act))) < 1e-12

    # Price scale invariance (1e-12 and 1e150)
    for sc in (1e-12, 1e150):
        rs = causal_inverse_noise_weights_fp64(
            close * sc,
            parts,
            open_px=open_px * sc,
            high_px=high_px * sc,
            low_px=low_px * sc,
            adv_usd=adv * sc,
            era_tags=tags,
            staleness_age=ages,
            window=15,
            w_min=0.2,
            w_max=2.5,
        )
        assert float(np.max(np.abs(rs.weights - res.weights))) < 1e-11

    # Strict 0.000e+00 prefix causality & FM-8 isolation (maintaining valid OHLC envelope)
    c_fut = close.copy()
    o_fut = open_px.copy()
    h_fut = high_px.copy()
    l_fut = low_px.copy()
    c_fut[35:, :] *= 100.0
    o_fut[35:, :] *= 100.0
    h_fut[35:, :] *= 100.0
    l_fut[35:, :] *= 100.0
    rf = causal_inverse_noise_weights_fp64(
        c_fut, parts, open_px=o_fut, high_px=h_fut, low_px=l_fut, adv_usd=adv, window=15
    )
    rb = causal_inverse_noise_weights_fp64(
        close, parts, open_px=open_px, high_px=high_px, low_px=low_px, adv_usd=adv, window=15
    )
    assert float(np.max(np.abs(rb.weights[:35] - rf.weights[:35]))) == 0.0

    c_bl = close.copy()
    o_bl = open_px.copy()
    h_bl = high_px.copy()
    l_bl = low_px.copy()
    c_bl[:, 3:] *= 1000.0
    o_bl[:, 3:] *= 1000.0
    h_bl[:, 3:] *= 1000.0
    l_bl[:, 3:] *= 1000.0
    rbl = causal_inverse_noise_weights_fp64(
        c_bl, parts, open_px=o_bl, high_px=h_bl, low_px=l_bl, adv_usd=adv, window=15
    )
    assert float(np.max(np.abs(rb.weights[:, :3] - rbl.weights[:, :3]))) == 0.0

    # FP32 wrapper + sum_to_one + close-only era fallback + disabled
    r32 = causal_inverse_noise_weights_fp32(
        close, parts, w_min=0.05, w_max=0.9, normalize_mode="sum_to_one", window=10
    )
    assert r32.weights.dtype == np.float32
    assert abs(float(np.sum(r32.weights[20, :3])) - 1.0) < 1e-5
    r_off = causal_inverse_noise_weights_fp64(
        close, parts, normalize_mode="sum_to_one", enabled=False
    )
    assert abs(float(np.sum(r_off.weights[0, :3])) - 1.0) < 1e-14

    with pytest.raises(ValueError, match="Sum of noise estimator coefficients"):
        causal_inverse_noise_weights_fp64(
            close, parts, coeff_gk=0.0, coeff_parkinson=0.0, coeff_roll=0.0, coeff_cs=0.0
        )
    with pytest.raises(ValueError, match="Infeasible weight bounds"):
        causal_inverse_noise_weights_fp64(close, parts, w_min=1.5, w_max=2.0)


# ---------------------------------------------------------------------------
# 7. Innovation 5: Empirical-Bayes James-Stein / Heteroscedastic SURE Shrinkage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["sure_eb", "james_stein_pos", "tweedie_eb"])
def test_james_stein_reduces_mse_and_enforces_maturity_and_scale(method):
    rng = np.random.default_rng(67)
    t_len, n_a, n_b = 40, 24, 10
    theta_a = rng.normal(0.05, 0.25, size=(t_len, n_a))
    var_a = rng.uniform(0.15, 1.5, size=(t_len, n_a))
    y_a = theta_a + rng.normal(0.0, np.sqrt(var_a))
    y_b = rng.normal(-2.0, 3.0, size=(t_len, n_b))
    var_b = rng.uniform(0.2, 1.0, size=(t_len, n_b))

    y = np.concatenate([y_a, y_b], axis=1)
    v = np.concatenate([var_a, var_b], axis=1)
    parts = np.array([17] * n_a + [52] * n_b, dtype=np.int64)
    res = causal_james_stein_shrinkage_fp64(y, v, parts, method=method)

    mse_raw = float(np.mean((y_a - theta_a) ** 2))
    mse_eb = float(np.mean((res.shrunk_values[:, :n_a] - theta_a) ** 2))
    assert mse_eb < 0.65 * mse_raw
    assert np.all((res.shrinkage_factors >= 0.0) & (res.shrinkage_factors <= 1.0))

    # Exact FM-8 isolation
    y_bl = y.copy()
    y_bl[:, n_a:] = 1e9
    r_bl = causal_james_stein_shrinkage_fp64(y_bl, v, parts, method=method)
    assert float(np.max(np.abs(res.shrunk_values[:, :n_a] - r_bl.shrunk_values[:, :n_a]))) == 0.0

    # Exact dyadic scale equivariance (1e-12 and 1e140 -> v scaled by 1e280 < 1.8e308!)
    for sc in (1e-12, 1e140):
        rs = causal_james_stein_shrinkage_fp64(y * sc, v * (sc * sc), parts, method=method)
        rel = float(np.max(np.abs(rs.shrunk_values / sc - res.shrunk_values))) / float(
            np.max(np.abs(y))
        )
        assert rel < 1e-8

    # Maturity clock gate: strict raises, non-strict excludes unmatured from prior
    cutoff = 1_600_000_000_000_000_000
    mat = np.full(y.shape, cutoff - _NS_DAY, dtype=np.int64)
    mat[0, 0] = cutoff + 1  # 1 ns past decision cutoff!
    with pytest.raises(PITMaturityViolationError, match="PIT maturity violation"):
        causal_james_stein_shrinkage_fp64(
            y, v, parts, matured_at_ts_ns=mat, decision_cutoff_ts_ns=cutoff, method=method
        )
    r_soft = causal_james_stein_shrinkage_fp64(
        y,
        v,
        parts,
        matured_at_ts_ns=mat,
        decision_cutoff_ts_ns=cutoff,
        strict_maturity=False,
        method=method,
    )
    assert r_soft.valid_mask[0, 0] is np.False_
    assert r_soft.shrunk_values[0, 0] == 0.0

    # 1D input + enabled=False identity
    r1d = causal_james_stein_shrinkage_fp64(y[0], v[0], parts, method=method)
    assert np.allclose(r1d.shrunk_values, res.shrunk_values[0])
    roff = causal_james_stein_shrinkage_fp64(y[0], v[0], parts, enabled=False)
    assert float(np.max(np.abs(roff.shrunk_values - y[0]))) == 0.0


def test_james_stein_edge_cases_small_m_zero_var_and_errors():
    parts1 = np.array([17], dtype=np.int64)
    r1 = causal_james_stein_shrinkage_fp64(np.array([2.5]), np.array([0.5]), parts1)
    assert r1.shrunk_values[0] == 2.5
    parts3 = np.array([17, 17, 17], dtype=np.int64)
    r3 = causal_james_stein_shrinkage_fp64(
        np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3]), parts3, method="james_stein_pos"
    )
    assert np.allclose(r3.shrunk_values, [1.0, 2.0, 3.0])
    r0 = causal_james_stein_shrinkage_fp64(
        np.array([1.0, 2.0, 3.0]), np.zeros(3), parts3, method="sure_eb"
    )
    assert np.allclose(r0.shrunk_values, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="non-negative"):
        causal_james_stein_shrinkage_fp64(np.array([1.0]), np.array([-0.1]), parts1)
    with pytest.raises(ValueError, match="must both be supplied"):
        causal_james_stein_shrinkage_fp64(
            np.array([1.0]), np.array([0.1]), parts1, decision_cutoff_ts_ns=0
        )


# ---------------------------------------------------------------------------
# 8. Innovation 6: Mode-A Purged/Embargoed Knockoff / BH-BY FDR Signal Gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("null_method", ["stationary_bootstrap", "block_circular"])
@pytest.mark.parametrize("corr_method", ["pearson", "spearman"])
def test_purged_fdr_gate_separates_signals_from_noise(null_method, corr_method):
    rng = np.random.default_rng(79)
    t_len = 220
    y = rng.normal(0.0, 1.0, size=t_len)
    feats = rng.normal(0.0, 1.0, size=(t_len, 14))
    feats[:, 0] = 0.65 * y + rng.normal(0.0, 0.5, size=t_len)
    feats[:, 1] = -0.55 * y + rng.normal(0.0, 0.6, size=t_len)
    feats[:, 13] = 42.0  # constant feature -> NaN corr, never selected
    ts = _make_mode_a_ts(t_len)

    res_by = purged_fdr_signal_gate_fp64(
        feats,
        y,
        ts,
        purge_tail=5,
        embargo_tail=5,
        fdr_alpha=0.05,
        fdr_method="by",
        null_method=null_method,
        corr_method=corr_method,
        n_null_draws=600,
        seed=1234,
    )
    res_bh = purged_fdr_signal_gate_fp64(
        feats,
        y,
        ts,
        purge_tail=5,
        embargo_tail=5,
        fdr_alpha=0.05,
        fdr_method="bh",
        null_method=null_method,
        corr_method=corr_method,
        n_null_draws=600,
        seed=1234,
    )
    assert res_by.n_effective_samples == 210
    assert res_by.n_purged_samples == 10
    assert bool(res_by.selected_mask[0]) is True
    assert bool(res_by.selected_mask[1]) is True
    assert bool(res_by.selected_mask[13]) is False
    assert int(np.sum(res_by.selected_mask[2:])) <= 1
    assert np.all(res_by.p_values >= 1.0 / 601.0 - 1e-15)
    assert np.all(res_by.q_values >= res_bh.q_values - 1e-15)
    assert abs(res_by.by_harmonic_factor - sum(1.0 / k for k in range(1, 15))) < 1e-14
    assert res_bh.by_harmonic_factor == 1.0
    assert res_by.knockoff_w_stat[0] > 0.0

    # Strict Mode-A seal enforcement
    with pytest.raises(SealViolationError, match="STRICTLY Mode-A only"):
        purged_fdr_signal_gate_fp64(feats, y, ts, data_mode=DataMode.MODE_B_LIVE_T0)
    ts_leak = ts.copy()
    ts_leak[-1] = SEAL_CUTOFF_TS_NS
    with pytest.raises(SealViolationError, match="MODE_A_PRE2024 seal violation"):
        purged_fdr_signal_gate_fp64(feats, y, ts_leak)


def test_dyadic_safe_corr_extreme_scales_and_anchor_shift():
    rng = np.random.default_rng(83)
    x = rng.normal(0.0, 1.0, size=60)
    y = 0.7 * x + 0.3 * rng.normal(0.0, 1.0, size=60)
    r_ref = dyadic_safe_corr_1d_fp64(x, y, method="pearson")
    for sc in (1e-20, 1e-150, 1e160):
        r_s = dyadic_safe_corr_1d_fp64(x * sc, y * sc, method="pearson")
        assert abs(r_s - r_ref) < 1e-13
    r_shift = dyadic_safe_corr_1d_fp64(x + 1e12, y - 1e12, method="pearson")
    assert abs(r_shift - r_ref) < 1e-4
    # Spearman invariance & edge NaNs
    assert (
        abs(
            dyadic_safe_corr_1d_fp64(x * 1e160, y * 1e-20, method="spearman")
            - dyadic_safe_corr_1d_fp64(x, y, method="spearman")
        )
        < 1e-14
    )
    assert math.isnan(dyadic_safe_corr_1d_fp64(np.ones(10), y[:10]))
    assert math.isnan(dyadic_safe_corr_1d_fp64(x[:2], y[:2]))
    with pytest.raises(ValueError, match="x shape"):
        dyadic_safe_corr_1d_fp64(x[:5], y[:6])


def test_purged_fdr_empty_features_and_maturity_gate():
    ts = _make_mode_a_ts(20)
    y = np.linspace(-1.0, 1.0, 20)
    r_empty = purged_fdr_signal_gate_fp64(np.empty((20, 0)), y, ts)
    assert r_empty.n_selected == 0
    mat = ts + 5 * _NS_DAY
    r_mat = purged_fdr_signal_gate_fp64(
        np.column_stack([y, -y]),
        y,
        ts,
        matured_at_ts_ns=mat,
        decision_cutoff_ts_ns=int(ts[14]),
        n_null_draws=30,
    )
    assert r_mat.n_effective_samples == 10
    with pytest.raises(ValueError, match="Insufficient Mode-A post-purge samples"):
        purged_fdr_signal_gate_fp64(np.ones((10, 1)), np.ones(10), ts[:10], purge_tail=8)
    with pytest.raises(ValueError, match="must both be supplied"):
        purged_fdr_signal_gate_fp64(
            np.ones((10, 1)), np.ones(10), ts[:10], decision_cutoff_ts_ns=int(ts[5])
        )


# ---------------------------------------------------------------------------
# 9. Innovation 7 (#2670): EraTag-Aware Cross-Modal Inverse-Variance Consensus
# ---------------------------------------------------------------------------


def test_cross_modal_consensus_mse_coherence_eratag_fm8_causality_and_scale():
    rng = np.random.default_rng(97)
    t_len, n_assets, n_mod = 60, 4, 5
    latent = np.sin(np.linspace(0.0, 4.0, t_len))[:, None] + np.arange(n_assets)[None, :] * 0.2
    sigmas = np.array([0.08, 0.12, 0.15, 0.50, 0.90])
    streams = (
        latent[:, :, None] + rng.normal(0.0, 1.0, (t_len, n_assets, n_mod)) * sigmas[None, None, :]
    )
    # Inject corrupt outlier print in modality 0 at t=40 on asset 0!
    streams[40, 0, 0] += 15.0

    tags = np.ones((t_len, n_assets, n_mod), dtype=np.int8)
    tags[:, :, 4] = EraTag.ERA_ABSENT  # pre-modern absent modality
    tags[30:, 0, 1] = EraTag.STALE_PIT  # stale but ACTIVE!
    ages = np.zeros((t_len, n_assets, n_mod), dtype=np.float64)
    ages[30:, 0, 1] = 10.0
    # All modalities absent at (5, 1); only 1 active at (6, 1)
    tags[5, 1, :] = EraTag.ERA_ABSENT
    tags[6, 1, 1:] = EraTag.ERA_ABSENT
    parts = np.array([17, 17, 52, 52], dtype=np.int64)

    res = causal_cross_modal_consensus_denoise_fp64(
        streams,
        parts,
        era_tags=tags,
        staleness_age=ages,
        window=20,
        stale_tau=5.0,
        coherence_gate=True,
    )
    # Hard-masked ERA_ABSENT gets exact 0.0 weight
    assert np.all(res.modal_weights[:, :, 4] == 0.0)
    assert res.active_mask[5, 1] is np.False_
    assert res.effective_modal_count[5, 1] == 0.0
    assert res.reliability_score[5, 1] == 0.0
    assert res.effective_modal_count[6, 1] == 1.0
    # STALE_PIT (0) remains active with positive decayed weight
    assert float(np.mean(res.modal_weights[32:, 0, 1])) > 0.0
    # Low-noise modality 0 dominates noisy modality 3 on clean rows
    assert (
        float(np.mean(res.modal_weights[25:38, 0, 0]))
        > float(np.mean(res.modal_weights[25:38, 0, 3])) * 2.0
    )
    # Coherence gate protects (40, 0) from 15.0 single-modality glitch & flags disagreement
    assert abs(res.consensus_signal[40, 0] - latent[40, 0]) < 3.0
    assert (
        res.cross_modal_disagreement[40, 0]
        > float(np.median(res.cross_modal_disagreement[25:38, 0])) * 2.0
    )
    # Consensus beats average single-modality MSE
    mse_m2 = float(np.mean((streams[20:, 2, 2] - latent[20:, 2]) ** 2))
    mse_cons = float(np.mean((res.consensus_signal[20:, 2] - latent[20:, 2]) ** 2))
    assert mse_cons < mse_m2
    assert np.all((res.reliability_score >= 0.0) & (res.reliability_score <= 1.0))

    # Strict 0.000e+00 prefix causality & FM-8 isolation
    s_fut = streams.copy()
    s_fut[35:, :, :] = 1e9
    rf = causal_cross_modal_consensus_denoise_fp64(
        s_fut, parts, era_tags=tags, staleness_age=ages, window=20
    )
    assert float(np.max(np.abs(res.consensus_signal[:35] - rf.consensus_signal[:35]))) == 0.0

    s_bl = streams.copy()
    s_bl[:, 2:, :] = -1e12
    rbl = causal_cross_modal_consensus_denoise_fp64(
        s_bl, parts, era_tags=tags, staleness_age=ages, window=20
    )
    assert float(np.max(np.abs(res.consensus_signal[:, :2] - rbl.consensus_signal[:, :2]))) == 0.0

    # Dyadic scale equivariance (1e-12 and 1e150)
    for sc in (1e-12, 1e150):
        rs = causal_cross_modal_consensus_denoise_fp64(
            streams * sc, parts, era_tags=tags, staleness_age=ages, window=20
        )
        rel = float(np.max(np.abs(rs.consensus_signal / sc - res.consensus_signal))) / float(
            np.max(np.abs(streams))
        )
        assert rel < 1e-11

    # External noise variances + identical constant modalities + disabled identity
    ext_v = np.broadcast_to((sigmas**2)[None, None, :], streams.shape).copy()
    rext = causal_cross_modal_consensus_denoise_fp64(streams, parts, noise_variances=ext_v)
    assert np.all(np.isfinite(rext.consensus_signal))
    rc = causal_cross_modal_consensus_denoise_fp64(np.full((5, 2, 3), 7.0), np.array([17, 17]))
    assert np.allclose(rc.consensus_signal, 7.0)
    roff = causal_cross_modal_consensus_denoise_fp64(
        streams, parts, passthrough_modal_idx=2, enabled=False
    )
    assert float(np.max(np.abs(roff.consensus_signal - streams[:, :, 2]))) == 0.0


# ---------------------------------------------------------------------------
# 10. Unified Pipeline Facade, PyTorch FP32/FP64 & #1934 Fwd+Bwd Guards
# ---------------------------------------------------------------------------


def test_unified_pipeline_all_stages_single_zero_and_disabled():
    rng = np.random.default_rng(109)
    t_len, n_assets = 45, 6
    x = rng.normal(0.0, 0.02, size=(t_len, n_assets)).astype(np.float32)
    close = (100.0 * np.exp(np.cumsum(x.astype(np.float64), axis=0))).astype(np.float32)
    high = close * np.float32(1.01)
    low = close * np.float32(0.99)
    streams = np.stack([x, x + 0.005, x - 0.005], axis=-1).astype(np.float32)
    parts = np.array([17, 17, 17, 52, 52, 52], dtype=np.int64)
    ts = _make_mode_a_ts(t_len)

    cfg = V15CausalDenoisingConfig(
        enabled=True,
        family_id="F3",
        bridge_mode="purify",
        use_cross_modal_consensus=True,
        use_modwt=True,
        use_kalman=True,
        use_rmt=True,
        use_james_stein=True,
        use_precision_weights=True,
        rmt_window=20,
        rmt_min_periods=8,
        weight_window=10,
        consensus_window=10,
    )
    pipe = V15CausalDenoisingPipeline(cfg)
    xt = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    out = pipe(
        xt,
        parts,
        timestamps_ns=ts,
        streams=streams,
        close_px=close,
        high_px=high,
        low_px=low,
    )
    assert out.denoised_fp32.dtype == torch.float32
    assert out.loss_weights_fp32.dtype == torch.float32
    assert out.family_id == "F3"
    assert len(out.audit_sha256) == 64
    loss = (out.denoised_fp32 * out.loss_weights_fp32).pow(2).mean()
    loss.backward()
    assert xt.grad is not None and torch.all(torch.isfinite(xt.grad))

    # Single-Zero residual bridge starts at exact 0.000e+00 delta!
    cfg_sz = V15CausalDenoisingConfig(
        enabled=True, family_id="F5", bridge_mode="single_zero_residual"
    )
    pipe_sz = V15CausalDenoisingPipeline(cfg_sz)
    xt2 = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    out_sz = pipe_sz(xt2, parts, timestamps_ns=ts)
    assert float((out_sz.denoised_fp32 - xt2).abs().max().item()) == 0.0
    out_sz.denoised_fp32.sum().backward()
    assert pipe_sz.residual_gate.grad is not None

    # enabled=False => exact 0.000e+00 identity in both NumPy & PyTorch
    pipe_off = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(enabled=False))
    np_off = pipe_off.denoise_numpy_fp64(x, parts, timestamps_ns=ts)
    assert float(np.max(np.abs(np_off.denoised_fp64 - x.astype(np.float64)))) == 0.0
    xt3 = torch.tensor(x, dtype=torch.float32, requires_grad=True)
    pt_off = pipe_off(xt3, parts, timestamps_ns=ts)
    assert float((pt_off.denoised_fp32 - xt3).abs().max().item()) == 0.0
    pt_off.denoised_fp32.sum().backward()
    assert torch.all(xt3.grad == 1.0)

    # Individual stage selection branches (MODWT-only, Kalman-only, JS-only)
    for kw in (
        {"use_modwt": True, "use_kalman": False, "use_james_stein": True},
        {"use_modwt": False, "use_kalman": True},
        {
            "use_modwt": False,
            "use_kalman": False,
            "use_james_stein": True,
            "use_precision_weights": True,
        },
        {"use_modwt": False, "use_kalman": False, "use_james_stein": True},
    ):
        p = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(**kw))
        r = p.denoise_numpy_fp64(x, parts, close_px=close)
        assert np.all(np.isfinite(r.denoised_fp64))


def test_1934_precision_guards_forward_and_backward():
    pipe = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(enabled=True, family_id="F1"))
    parts = np.array([17, 17], dtype=np.int64)
    xt = torch.randn(12, 2, dtype=torch.float32, requires_grad=True)

    # Active CPU autocast(bf16) rejected in forward
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(
            RuntimeError, match="V15 #1934 precision violation: active mixed-precision"
        ):
            pipe(xt, parts)

    # Active CPU autocast(bf16) rejected in backward!
    out = pipe(xt, parts)
    loss = out.denoised_fp32.pow(2).sum()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(
            RuntimeError, match="V15 #1934 precision violation: active mixed-precision"
        ):
            loss.backward()

    # Forbidden matmul precision / default dtype / tensor dtypes rejected
    torch.set_float32_matmul_precision("high")
    with pytest.raises(RuntimeError, match="V15 #1934 precision violation: .*tf32.*forbidden"):
        assert_strict_ieee_fp32_runtime()
    enforce_strict_ieee_fp32()

    torch.set_default_dtype(torch.bfloat16)
    with pytest.raises(RuntimeError, match="default dtype must be IEEE FP32/FP64"):
        assert_strict_ieee_fp32_runtime()
    enforce_strict_ieee_fp32()

    for bad_dt in (torch.float16, torch.bfloat16, torch.complex64, torch.float64):
        bad_t = torch.ones(8, 2, dtype=bad_dt)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            pipe(bad_t, parts)

    # Mutated parameter dtype rejected
    pipe.residual_gate.data = pipe.residual_gate.data.to(dtype=torch.float64)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        pipe(torch.randn(8, 2, dtype=torch.float32), parts)


# ---------------------------------------------------------------------------
# 11. Fail-Closed Validation & Pre-1970 / 0 ns Timestamp Preservation
# ---------------------------------------------------------------------------


def test_preserves_zero_ns_and_pre_1970_timestamps_and_rejects_sentinels():
    # 1926-01-01Z, 1929-10-29Z, 1970-01-01T00:00:00Z (exact 0 ns!), 2023-12-31Z
    ts_valid = np.array(
        [
            EARLIEST_VALID_TS_NS,
            -1_267_833_600_000_000_000,
            0,
            1_000_000_000,
            SEAL_CUTOFF_TS_NS - 1,
        ],
        dtype=np.int64,
    )
    res = causal_modwt_bayes_shrink_fp64(
        np.array([1.0, 2.0, 1.5, 2.5, 2.0]), timestamps_ns=ts_valid, n_levels=1
    )
    assert np.all(np.isfinite(res.denoised_signal))

    # 1850-01-01Z allowed iff allow_pre_1926=True
    ts_1850 = np.array([EARLIEST_PRE_1926_TS_NS, 0], dtype=np.int64)
    with pytest.raises(ValueError, match="precedes floor"):
        causal_modwt_bayes_shrink_fp64(np.array([1.0, 2.0]), timestamps_ns=ts_1850, n_levels=1)
    r_pre = causal_modwt_bayes_shrink_fp64(
        np.array([1.0, 2.0]), timestamps_ns=ts_1850, allow_pre_1926=True, n_levels=1
    )
    assert np.all(np.isfinite(r_pre.denoised_signal))

    # Reject INT64_MIN and PADDING_TS_NS (INT64_MIN + 1)
    for sentinel in (INT64_MIN, PADDING_TS_NS):
        with pytest.raises(ValueError, match="forbidden sentinel INT64_MIN or PADDING_TS_NS"):
            causal_modwt_bayes_shrink_fp64(
                np.array([1.0, 2.0]), timestamps_ns=np.array([sentinel, 0], dtype=np.int64)
            )
    # Reject non-monotonic timestamps & >= 2**62
    with pytest.raises(ValueError, match="chronologically non-decreasing"):
        causal_modwt_bayes_shrink_fp64(
            np.array([1.0, 2.0]), timestamps_ns=np.array([10, 0], dtype=np.int64)
        )
    with pytest.raises(ValueError, match="exceeds exclusive upper bound"):
        causal_modwt_bayes_shrink_fp64(
            np.array([1.0, 2.0]),
            timestamps_ns=np.array([0, 1 << 62], dtype=np.int64),
            data_mode=DataMode.MODE_B_LIVE_T0,
        )


def test_fail_closed_adversarial_inputs_and_huge_int_dos():
    huge = 10**5000  # exceeds Python 3.12 default int_max_str_digits=4300!
    with pytest.raises(ValueError, match="INTEGER_MAGNITUDE_EXCEEDED"):
        V15CausalDenoisingConfig(modwt_levels=huge)
    with pytest.raises(ValueError, match="overflows IEEE FP64"):
        V15CausalDenoisingConfig(kalman_huber_delta=huge)
    with pytest.raises(ValueError, match="overflows IEEE FP64"):
        causal_modwt_bayes_shrink_fp64([1.0, huge, 2.0])
    with pytest.raises(OverflowError, match="exceeds signed int64 bounds"):
        causal_rmt_rie_cross_sectional_denoise_fp64(np.ones((4, 1)), [huge])

    # Non-strict bool rejection
    bad_bools: tuple[object, ...] = ("false", 0, 1, np.True_, None)
    for bad_bool in bad_bools:
        kw_bad_bool: dict[str, Any] = {"enabled": bad_bool}
        with pytest.raises(TypeError, match="must be strict bool"):
            V15CausalDenoisingConfig(**kw_bad_bool)

    # bool as int/float rejected
    kw_bool_int: dict[str, Any] = {"modwt_levels": True}
    with pytest.raises(TypeError, match="must be strict signed int"):
        V15CausalDenoisingConfig(**kw_bool_int)
    kw_bool_flt: dict[str, Any] = {"kalman_df_nu": True}
    with pytest.raises(TypeError, match="must be finite IEEE FP32/FP64 float"):
        V15CausalDenoisingConfig(**kw_bool_flt)
    with pytest.raises(TypeError, match="forbidden element type bool"):
        causal_modwt_bayes_shrink_fp64([True, False, True])
    with pytest.raises(TypeError, match="forbidden element type bool"):
        causal_rmt_rie_cross_sectional_denoise_fp64(np.ones((4, 1)), [True])

    # Forbidden dtypes: float16, longdouble, complex, timedelta, datetime, uint64, Masked, subclass
    for bad_arr in (
        np.ones(6, dtype=np.float16),
        np.ones(6, dtype=np.longdouble),
        np.ones(6, dtype=np.complex64),
        np.ones(6, dtype=np.complex128),
        np.array([1, 2, 3], dtype="timedelta64[ns]"),
        np.array([1, 2, 3], dtype="datetime64[ns]"),
        np.ones(6, dtype=np.uint64),
        np.ma.masked_array([1.0, 2.0, 3.0], mask=[False, True, False]),
        np.ones(6, dtype=np.float64).view(_ArraySub),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION|MaskedArray|subclasses"):
            causal_modwt_bayes_shrink_fp64(bad_arr)

    # Complex / float16 / longdouble scalars in config & lists
    bad_scs: tuple[object, ...] = (
        complex(1.0, 2.0),
        np.float16(1.0),
        np.longdouble(1.0),
        np.timedelta64(1, "s"),
    )
    for bad_sc in bad_scs:
        kw_bad_sc: dict[str, Any] = {"stale_tau": bad_sc}
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION|must be finite IEEE"):
            V15CausalDenoisingConfig(**kw_bad_sc)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION|forbidden element"):
            causal_modwt_bayes_shrink_fp64([1.0, bad_sc, 2.0])

    # Cyclic lists & cyclic object arrays rejected without RecursionError!
    cyc: list[object] = [1.0]
    cyc.append(cyc)
    with pytest.raises(ValueError, match="cyclic self-referential sequence"):
        causal_modwt_bayes_shrink_fp64(cyc)
    cyc_i: list[object] = [17]
    cyc_i.append(cyc_i)
    with pytest.raises(ValueError, match="cyclic self-referential sequence"):
        causal_rmt_rie_cross_sectional_denoise_fp64(np.ones((4, 2)), cyc_i)
    kw_cyc: dict[str, Any] = {"enabled": cyc}
    with pytest.raises(TypeError, match="must be strict bool"):
        V15CausalDenoisingConfig(**kw_cyc)

    # Foreign Enum, unsigned int partitions, illegal FM-8 partition ID, illegal EraTag
    kw_enum: dict[str, Any] = {"data_mode": _ForeignEnum.ZERO}
    with pytest.raises(TypeError, match="data_mode must be"):
        V15CausalDenoisingConfig(**kw_enum)
    with pytest.raises(TypeError, match="foreign Enum"):
        causal_modwt_bayes_shrink_fp64(np.ones(2), era_tags=[_ForeignEnum.ONE, _ForeignEnum.ZERO])
    with pytest.raises(TypeError, match="rejecting unsigned"):
        causal_rmt_rie_cross_sectional_denoise_fp64(
            np.ones((4, 2)), np.array([17, 17], dtype=np.uint64)
        )
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        causal_rmt_rie_cross_sectional_denoise_fp64(np.ones((4, 2)), [17, 99])
    with pytest.raises(ValueError, match="illegal EraTag codes"):
        causal_modwt_bayes_shrink_fp64(np.ones(3), era_tags=np.array([1, 2, -1], dtype=np.int8))
    bad_cfg: Any = {"enabled": True}
    with pytest.raises(TypeError, match="config must be V15CausalDenoisingConfig"):
        V15CausalDenoisingPipeline(config=bad_cfg)


# ---------------------------------------------------------------------------
# 12. Hypothesis Property-Based Tests (strictly derandomize=True, database=None)
# ---------------------------------------------------------------------------


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    wavelet=st.sampled_from(["haar", "d4", "db4", "sym4"]),
    n_levels=st.integers(min_value=1, max_value=4),
    exp_shift=st.integers(min_value=-40, max_value=450),
)
def test_prop_modwt_exact_reconstruction_causality_and_homogeneity(
    seed, wavelet, n_levels, exp_shift
):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=36)
    res = causal_modwt_bayes_shrink_fp64(x, wavelet=wavelet, n_levels=n_levels, mad_window=12)
    recon = res.approx_coarse + np.sum(res.detail_levels, axis=0)
    assert float(np.max(np.abs(recon - x))) < 1e-12

    cut = 20
    xf = x.copy()
    xf[cut:] = float("nan")
    rf = causal_modwt_bayes_shrink_fp64(xf, wavelet=wavelet, n_levels=n_levels, mad_window=12)
    assert float(np.max(np.abs(res.denoised_signal[:cut] - rf.denoised_signal[:cut]))) == 0.0

    # Exact power-of-two scaling is exact up to minimal rounding
    xs = np.ldexp(x, exp_shift)
    rs = causal_modwt_bayes_shrink_fp64(xs, wavelet=wavelet, n_levels=n_levels, mad_window=12)
    unscaled = np.ldexp(rs.denoised_signal, -exp_shift)
    assert float(np.max(np.abs(unscaled - res.denoised_signal))) <= 1e-12 * max(
        1.0, float(np.max(np.abs(x)))
    )


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    p_a=st.sampled_from(_LEGAL_PARTS_LIST),
    p_b=st.sampled_from(_LEGAL_PARTS_LIST),
)
def test_prop_all_9_fm8_partitions_zero_bleed(seed, p_a, p_b):
    if p_a == p_b:
        return
    rng = np.random.default_rng(seed)
    t_len = 22
    x = rng.normal(0.0, 0.05, size=(t_len, 6))
    v = rng.uniform(0.01, 0.2, size=(t_len, 6))
    parts = np.array([p_a, p_a, p_a, p_b, p_b, p_b], dtype=np.int64)
    xb = x.copy()
    xb[:, 3:] = 1e8

    r1 = causal_rmt_rie_cross_sectional_denoise_fp64(x, parts, window=14, min_periods=8)
    r2 = causal_rmt_rie_cross_sectional_denoise_fp64(xb, parts, window=14, min_periods=8)
    assert float(np.max(np.abs(r1.denoised_signal[:, :3] - r2.denoised_signal[:, :3]))) == 0.0

    j1 = causal_james_stein_shrinkage_fp64(x, v, parts, method="sure_eb")
    j2 = causal_james_stein_shrinkage_fp64(xb, v, parts, method="sure_eb")
    assert float(np.max(np.abs(j1.shrunk_values[:, :3] - j2.shrunk_values[:, :3]))) == 0.0


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    m_size=st.integers(min_value=2, max_value=15),
    w_min=st.floats(min_value=0.0, max_value=0.6, allow_nan=False, allow_infinity=False),
    w_max=st.floats(min_value=1.4, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_box_sum_projection_bounds_and_conservation(seed, m_size, w_min, w_max):
    rng = np.random.default_rng(seed)
    scores = rng.exponential(scale=2.0, size=m_size)
    w = cdi._project_box_sum_fp64(scores, w_min=w_min, w_max=w_max, target_sum=float(m_size))
    assert np.all(w >= w_min - 1e-13)
    assert np.all(w <= w_max + 1e-13)
    assert abs(float(np.sum(w)) - float(m_size)) < 1e-11


@settings(derandomize=True, database=None, deadline=None, max_examples=20)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    exp_x=st.integers(min_value=-65, max_value=520),
    exp_y=st.integers(min_value=-65, max_value=520),
)
def test_prop_dyadic_corr_bounded_and_scale_invariant(seed, exp_x, exp_y):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=25)
    y = rng.normal(0.0, 1.0, size=25)
    r0 = dyadic_safe_corr_1d_fp64(x, y)
    rs = dyadic_safe_corr_1d_fp64(np.ldexp(x, exp_x), np.ldexp(y, exp_y))
    assert -1.0 <= rs <= 1.0
    assert abs(rs - r0) < 1e-13


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    n_mod=st.integers(min_value=2, max_value=6),
    robust_coh=st.booleans(),
)
def test_prop_cross_modal_consensus_simplex_and_kish_bounds(seed, n_mod, robust_coh):
    rng = np.random.default_rng(seed)
    streams = rng.normal(0.0, 1.0, size=(12, 2, n_mod))
    parts = np.array([17, 52], dtype=np.int64)
    res = causal_cross_modal_consensus_denoise_fp64(
        streams, parts, window=6, coherence_gate=robust_coh
    )
    w_sums = np.sum(res.modal_weights, axis=2)
    assert np.allclose(w_sums, 1.0, atol=1e-13)
    assert np.all(res.modal_weights >= 0.0)
    assert np.all(
        (res.effective_modal_count >= 1.0 - 1e-12) & (res.effective_modal_count <= n_mod + 1e-12)
    )
    assert np.all((res.reliability_score >= 0.0) & (res.reliability_score <= 1.0))
    assert np.all(res.cross_modal_disagreement >= 0.0)


@settings(derandomize=True, database=None, deadline=None, max_examples=15)
@given(
    seed=st.integers(min_value=0, max_value=10_000),
    m_tests=st.integers(min_value=1, max_value=25),
)
def test_prop_fdr_by_dominates_bh_and_bounded(seed, m_tests):
    rng = np.random.default_rng(seed)
    pvals = rng.uniform(0.001, 1.0, size=m_tests)
    q_bh, h_bh = cdi._adjust_fdr_qvalues_fp64(pvals, method="bh")
    q_by, h_by = cdi._adjust_fdr_qvalues_fp64(pvals, method="by")
    assert h_bh == 1.0
    assert h_by >= 1.0
    assert np.all((q_bh >= pvals - 1e-15) & (q_bh <= 1.0))
    assert np.all((q_by >= q_bh - 1e-15) & (q_by <= 1.0))


# ---------------------------------------------------------------------------
# 13. Branch-Complete Edge-Case, >1e300 Dyadic & Coercion Coverage Tests
# ---------------------------------------------------------------------------


def test_data_mode_and_scalar_validators_all_branches():
    assert cdi._coerce_data_mode(0) is DataMode.MODE_A_PRE2024
    assert cdi._coerce_data_mode(1) is DataMode.MODE_B_LIVE_T0
    assert cdi._coerce_data_mode(np.int32(0)) is DataMode.MODE_A_PRE2024
    assert cdi._coerce_data_mode("mode_a") is DataMode.MODE_A_PRE2024
    assert cdi._coerce_data_mode("MODE_B_LIVE_T0") is DataMode.MODE_B_LIVE_T0
    with pytest.raises(ValueError, match="Invalid integer data_mode"):
        cdi._coerce_data_mode(9)
    with pytest.raises(ValueError, match="Unsupported data_mode string"):
        cdi._coerce_data_mode("mode_c")
    bad_mode: Any = 1.5
    with pytest.raises(TypeError, match="Unsupported data_mode type"):
        cdi._coerce_data_mode(bad_mode)

    # _require_strict_int bounds & numpy signed integer
    assert cdi._require_strict_int(np.int16(5), "x", min_value=1, max_value=10) == 5
    with pytest.raises(ValueError, match="must be >= 10"):
        cdi._require_strict_int(5, "x", min_value=10)
    with pytest.raises(ValueError, match="must be <= 3"):
        cdi._require_strict_int(5, "x", max_value=3)

    # _require_finite_float branches (int, np.signedinteger, np.float32, non-finite, bounds)
    assert cdi._require_finite_float(3, "f") == 3.0
    assert cdi._require_finite_float(np.int32(4), "f") == 4.0
    assert cdi._require_finite_float(np.float32(2.5), "f") == 2.5
    with pytest.raises(ValueError, match="overflows IEEE FP64"):
        cdi._require_finite_float(1 << 1024, "f")
    with pytest.raises(ValueError, match="must be finite"):
        cdi._require_finite_float(float("nan"), "f")
    with pytest.raises(ValueError, match="must be > 0"):
        cdi._require_finite_float(0.0, "f", strictly_positive=True)
    with pytest.raises(ValueError, match="must be >= 1.0"):
        cdi._require_finite_float(0.5, "f", min_value=1.0)
    with pytest.raises(ValueError, match="must be <= 1.0"):
        cdi._require_finite_float(1.5, "f", max_value=1.0)
    with pytest.raises(ValueError, match="must be < 1.0"):
        cdi._require_finite_float(1.0, "f", strictly_less_than=1.0)
    with pytest.raises(TypeError, match="must be finite IEEE"):
        cdi._require_finite_float("1.0", "f")
    with pytest.raises(TypeError, match="must be exact str"):
        cdi._require_str_choice(123, "m", ("a", "b"))

    # _safe_val_repr helpers
    assert cdi._safe_int_repr(-(1 << 200)).startswith("<int sign=-")
    assert cdi._safe_val_repr(np.zeros(2)).startswith("<ndarray")
    assert cdi._safe_val_repr(torch.zeros(2)).startswith("<Tensor")
    assert cdi._safe_val_repr(1 << 200).startswith("<int sign=+")


def test_array_coercion_object_tensor_and_errors():
    # Float object array, torch.Tensor, ragged list, unsupported type, ndim
    obj_f = np.array([1, np.int32(2), np.float32(3.0), 4.0], dtype=object)
    arr_f = cdi._as_strict_fp64_array(obj_f, "of", allowed_ndims=(1,))
    assert np.allclose(arr_f, [1.0, 2.0, 3.0, 4.0])
    assert np.allclose(
        cdi._as_strict_fp64_array(torch.tensor([1.0, 2.0], dtype=torch.float64), "tf"), [1.0, 2.0]
    )
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        cdi._as_strict_fp64_array(torch.tensor([1, 2], dtype=torch.int64), "ti")
    with pytest.raises(ValueError, match="cannot convert to rectangular float64"):
        cdi._as_strict_fp64_array([[1.0, 2.0], [3.0]], "rag")
    with pytest.raises(TypeError, match="must be numpy.ndarray"):
        cdi._as_strict_fp64_array("bad", "s")
    with pytest.raises(ValueError, match="must have ndim in"):
        cdi._as_strict_fp64_array(np.ones((2, 2, 2)), "d3", allowed_ndims=(1, 2))
    with pytest.raises(TypeError, match="unsupported element type"):
        cdi._as_strict_fp64_array(["x"], "ls")
    with pytest.raises(ValueError, match="overflows IEEE FP64"):
        cdi._as_strict_fp64_array([1 << 1024], "ov")

    # Int object array, EraTag enum list, torch int tensor, MaskedArray, subclass, ragged, bad type
    obj_i = np.array([EraTag.FRESH, EraTag.STALE_PIT, EraTag.ERA_ABSENT], dtype=object)
    arr_i = cdi._as_strict_int64_array(obj_i, "oi", allowed_enums=(EraTag,))
    assert arr_i.tolist() == [1, 0, -1]
    assert cdi._as_strict_int64_array(torch.tensor([17, 52], dtype=torch.int32), "ti").tolist() == [
        17,
        52,
    ]
    with pytest.raises(TypeError, match="cannot be a numpy.ma.MaskedArray"):
        cdi._as_strict_int64_array(np.ma.masked_array([1, 2]), "mi")
    with pytest.raises(TypeError, match="Tensor must have signed integer dtype"):
        cdi._as_strict_int64_array(torch.tensor([1.0, 2.0]), "tf")
    with pytest.raises(TypeError, match="subclasses rejected"):
        cdi._as_strict_int64_array(np.array([1, 2], dtype=np.int64).view(_ArraySub), "sub")
    with pytest.raises(TypeError, match="must have signed integer dtype"):
        cdi._as_strict_int64_array(np.array([1.0, 2.0]), "flt")
    with pytest.raises(TypeError, match="rejecting unsigned"):
        cdi._as_strict_int64_array([np.uint32(1)], "ui")
    with pytest.raises(TypeError, match="must contain signed integers"):
        cdi._as_strict_int64_array(["bad"], "si")
    with pytest.raises(ValueError, match="cannot convert to rectangular int64"):
        cdi._as_strict_int64_array([[1, 2], [3]], "ri")
    with pytest.raises(TypeError, match="must be numpy.ndarray"):
        cdi._as_strict_int64_array(17, "sc")
    with pytest.raises(ValueError, match="shape .* != expected"):
        cdi._as_strict_int64_array([17, 52], "sh", expected_shape=(3,))

    # Staleness age & scalar timestamp validation branches
    with pytest.raises(ValueError, match="shape .* != expected"):
        cdi._validate_staleness_ages(np.zeros(2), (3,))
    with pytest.raises(ValueError, match="only finite values"):
        cdi._validate_staleness_ages(np.array([float("nan")]), (1,))
    with pytest.raises(ValueError, match="non-negative"):
        cdi._validate_staleness_ages(np.array([-1.0]), (1,))
    assert cdi._validate_timestamps_ns(np.empty(0, dtype=np.int64)).size == 0
    for bad_ts, pat in (
        (INT64_MIN, "INT64_MIN or PADDING_TS_NS"),
        (PADDING_TS_NS, "INT64_MIN or PADDING_TS_NS"),
        (EARLIEST_VALID_TS_NS - 1, "precedes floor"),
        (1 << 62, "exceeds exclusive upper bound"),
        (SEAL_CUTOFF_TS_NS, "MODE_A_PRE2024 seal violation"),
    ):
        dm = DataMode.MODE_B_LIVE_T0 if bad_ts == (1 << 62) else DataMode.MODE_A_PRE2024
        with pytest.raises(ValueError, match=pat):
            cdi._validate_scalar_ts_ns(bad_ts, name="ts", data_mode=dm)


def test_extreme_over_1e300_dyadic_primitives_and_helpers():
    # _safe_ldexp saturation
    assert math.isinf(cdi._safe_ldexp(1.0, 2000))
    assert cdi._safe_ldexp(1.0, -2000) == 0.0
    assert math.isinf(cdi._safe_ldexp(1e300, 100))
    assert cdi._safe_ldexp(0.0, 2000) == 0.0

    # _dyadic_anchor_center_1d_fp64 empty, >1e300 varying, >1e300 constant
    c_e, _, _, _ = cdi._dyadic_anchor_center_1d_fp64(np.empty(0, dtype=np.float64))
    assert c_e.size == 0
    c_hi, _, _, _ = cdi._dyadic_anchor_center_1d_fp64(np.array([-1e304, 1e304, 0.5e304]))
    assert np.all(np.isfinite(c_hi))
    c_hc, _, _, _ = cdi._dyadic_anchor_center_1d_fp64(np.array([1e304, 1e304, 1e304]))
    assert np.all(c_hc == 0.0)

    # _project_simplex_floor_fp64 & _project_box_sum_fp64 & _effective_rank edge cases
    assert cdi._project_simplex_floor_fp64(np.empty(0), 1e-6).size == 0
    assert np.allclose(cdi._project_simplex_floor_fp64(np.array([1e-9, 1e-9]), 0.1), [0.1, 0.1])
    assert cdi._project_box_sum_fp64(np.empty(0), w_min=0.0, w_max=1.0, target_sum=0.0).size == 0
    assert (
        cdi._project_box_sum_fp64(np.array([5.0]), w_min=0.0, w_max=2.0, target_sum=1.0)[0] == 1.0
    )
    assert np.allclose(
        cdi._project_box_sum_fp64(np.array([1.0, 2.0]), w_min=1.0, w_max=1.0, target_sum=2.0),
        [1.0, 1.0],
    )
    assert np.allclose(
        cdi._project_box_sum_fp64(np.zeros(3), w_min=0.2, w_max=2.0, target_sum=3.0),
        [1.0, 1.0, 1.0],
    )
    assert cdi._effective_rank_roy_vetterli_fp64(np.zeros(3)) == 0.0
    assert cdi._robust_mad_sigma_1d_fp64(np.empty(0)) == 0.0
    assert cdi._robust_mad_sigma_1d_fp64(np.array([1.0])) == 0.0
    # Ties where MAD==0 but MeanAD > 0
    assert cdi._robust_mad_sigma_1d_fp64(np.array([0.0, 0.0, 0.0, 1.0])) > 0.0
    assert cdi._freshness_factor_fp64(-1, 0.0, 5.0) == 0.0
    assert cdi._adjust_fdr_qvalues_fp64(np.empty(0), method="by")[0].size == 0
    assert np.all(cdi._adjust_fdr_qvalues_fp64(np.array([float("nan")]), method="bh")[0] == 1.0)
    assert cdi._sureshrink_threshold_1d_fp64(np.array([1.0]), hybrid=True) == 0.0

    # James-Stein > 1e300 values + identical zero-var values + empty slice
    th0, *_ = cdi._shrink_cross_section_fp64(np.empty(0), np.empty(0), method="sure_eb")
    assert th0.size == 0
    r_eq0 = causal_james_stein_shrinkage_fp64(
        np.array([1e9, 1e9, 1e9]), np.zeros(3), np.array([17, 17, 17])
    )
    assert np.all(r_eq0.shrunk_values == 1e9)
    r_304 = causal_james_stein_shrinkage_fp64(
        np.array([-1e303, 1e303, 0.5e303, -0.5e303]),
        np.array([1e10, 1e10, 1e10, 1e10]),
        np.array([17, 17, 17, 17]),
    )
    assert np.all(np.isfinite(r_304.shrunk_values))

    # Cross-modal consensus > 1e300 + error branches + timestamps
    s304 = np.array([[[1e304, -1e304, 0.5e304]], [[0.8e304, -0.8e304, 0.2e304]]])
    rc304 = causal_cross_modal_consensus_denoise_fp64(
        s304, np.array([17]), timestamps_ns=_make_mode_a_ts(2)
    )
    assert np.all(np.isfinite(rc304.consensus_signal))
    with pytest.raises(ValueError, match="M >= 1 modalities"):
        causal_cross_modal_consensus_denoise_fp64(np.empty((2, 1, 0)), np.array([17]))
    with pytest.raises(ValueError, match="noise_variances shape"):
        causal_cross_modal_consensus_denoise_fp64(
            np.ones((2, 1, 2)), np.array([17]), noise_variances=np.ones((2, 1, 3))
        )
    with pytest.raises(ValueError, match="non-negative"):
        causal_cross_modal_consensus_denoise_fp64(
            np.ones((2, 1, 2)), np.array([17]), noise_variances=np.full((2, 1, 2), -1.0)
        )

    # _read_backend_flag / _assert_ieee_tensor / _assert_module_params / pipe shape errors
    class _BrokenProp:
        @property
        def fp32_precision(self):
            raise RuntimeError("mixed api")

    assert cdi._read_backend_flag(object(), "missing", "lbl") == (False, None)
    with pytest.raises(RuntimeError, match="V15 #1934 precision violation reading lbl"):
        cdi._read_backend_flag(_BrokenProp(), "fp32_precision", "lbl")
    with pytest.raises(TypeError, match="must be torch.Tensor"):
        cdi._assert_ieee_tensor([1.0], "x")
    pipe = V15CausalDenoisingPipeline()
    with pytest.raises(ValueError, match="must have shape"):
        pipe(torch.ones(4, dtype=torch.float32), [17])
    pipe.register_buffer("bad_buf", torch.ones(1, dtype=torch.float16))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        cdi._assert_module_params_strict_fp32(pipe)
    # Optional 2D shape mismatch in weights & target length mismatch in FDR
    with pytest.raises(ValueError, match="open_px shape"):
        causal_inverse_noise_weights_fp64(np.ones((3, 2)), [17, 17], open_px=np.ones((3, 1)))
    with pytest.raises(ValueError, match="target length"):
        purged_fdr_signal_gate_fp64(np.ones((10, 2)), np.ones(9), _make_mode_a_ts(10))
    # Sparse column (< 6 finite) inside FDR gate
    fx = np.full((12, 2), float("nan"))
    fx[:12, 0] = np.linspace(-1.0, 1.0, 12)
    fx[:3, 1] = [1.0, 2.0, 3.0]
    r_sp = purged_fdr_signal_gate_fp64(
        fx,
        np.linspace(-1.0, 1.0, 12),
        _make_mode_a_ts(12),
        n_null_draws=25,
        min_circular_shift=20,
        null_method="block_circular",
    )
    assert math.isnan(r_sp.observed_corr[1])


# ===========================================================================
# Pass-2 Hostile-Audit Regression Suite (#2697 Neon XHigh + #2698 Carbon High)
# ===========================================================================


def test_p1_1_consensus_immune_to_tied_and_extreme_outlier_hijack():
    """Verify P1-1: 50%-breakdown median anchor + pure MAD + Tukey biweight redescending gate."""
    # 1. Tied majority with noise_variances=None (MeanAD hijack previously corrupted all of these!)
    tied_cases = [
        np.array([1e9, 1.0, 1.0, 1.0, 1.0]),
        np.array([1e9, 1e9, 1.0, 1.0, 1.0]),
        np.array([1e9, 1.0, 1.0]),
        np.array([1e9, 1.0, 1.0, 1.0]),
        np.array([1e9, 0.0, 0.0, 0.0, 0.0]),
    ]
    for vals in tied_cases:
        s = vals[None, None, :]
        expected = float(vals[-1])
        res = causal_cross_modal_consensus_denoise_fp64(s, [17], coherence_gate=True)
        assert abs(float(res.consensus_signal[0, 0]) - expected) == 0.0
        assert float(res.modal_weights[0, 0, 0]) == 0.0
        assert float(res.cross_modal_disagreement[0, 0]) > 1e8
        assert float(res.reliability_score[0, 0]) < 1e-6

    # 2. Extreme low-variance hijacker (sigma=1e-12 vs 1.0, rel_var_floor=1e-12)
    s_hij = np.array([[[1e9, 1.0, 1.0, 1.0, 1.0]]], dtype=np.float64)
    nv_hij = np.array([[[1e-24, 1.0, 1.0, 1.0, 1.0]]], dtype=np.float64)
    res_hij = causal_cross_modal_consensus_denoise_fp64(
        s_hij, [17], noise_variances=nv_hij, rel_var_floor=1e-12, coherence_gate=True
    )
    assert float(res_hij.consensus_signal[0, 0]) == 1.0
    assert float(res_hij.modal_weights[0, 0, 0]) == 0.0
    assert np.allclose(res_hij.modal_weights[0, 0, 1:], 0.25, atol=1e-15)

    # 3. 2-of-5 low-variance hijackers (40% < 50% breakdown)
    s_hij2 = np.array([[[1e9, 1e9, 1.0, 1.0, 1.0]]], dtype=np.float64)
    nv_hij2 = np.array([[[1e-24, 1e-24, 1.0, 1.0, 1.0]]], dtype=np.float64)
    res_hij2 = causal_cross_modal_consensus_denoise_fp64(
        s_hij2, [17], noise_variances=nv_hij2, rel_var_floor=1e-12, coherence_gate=True
    )
    assert float(res_hij2.consensus_signal[0, 0]) == 1.0
    assert float(res_hij2.modal_weights[0, 0, 0]) == 0.0
    assert float(res_hij2.modal_weights[0, 0, 1]) == 0.0

    # 4. Anchor cancellation guard: mod-0 = 1e16 vs close inliers [1.0, 1.1, 0.9, 1.05]
    s_big = np.array([[[1e16, 1.0, 1.1, 0.9, 1.05]]], dtype=np.float64)
    res_big = causal_cross_modal_consensus_denoise_fp64(s_big, [17], coherence_gate=True)
    assert math.isclose(float(res_big.consensus_signal[0, 0]), 1.0125, rel_tol=1e-14, abs_tol=1e-14)
    assert float(res_big.modal_weights[0, 0, 0]) == 0.0

    # 5. Ultra-wide 200-decade separation (no loc_ref^2 underflow or warning!)
    s_200 = np.array([[[1e200, 1.0, 1.1, 0.9, 1.05]]], dtype=np.float64)
    res_200 = causal_cross_modal_consensus_denoise_fp64(s_200, [17], coherence_gate=True)
    assert math.isclose(float(res_200.consensus_signal[0, 0]), 1.0125, rel_tol=1e-14, abs_tol=1e-14)
    assert float(res_200.modal_weights[0, 0, 0]) == 0.0

    # 6. All-stale inliers (age=1e308, tau=1e-10 -> fresh=exp(-500)) with fresh outlier
    s_st = np.array([[[1e9, 1.0, 1.0, 1.0]]], dtype=np.float64)
    tags_st = np.array([[[1, 0, 0, 0]]], dtype=np.int8)
    ages_st = np.array([[[0.0, 1e308, 1e308, 1e308]]], dtype=np.float64)
    nv_st = np.array([[[1.0, 1.0, 1.0, 1.0]]], dtype=np.float64)
    res_st = causal_cross_modal_consensus_denoise_fp64(
        s_st,
        [17],
        era_tags=tags_st,
        staleness_age=ages_st,
        noise_variances=nv_st,
        stale_tau=1e-10,
        coherence_gate=True,
    )
    assert np.all(np.isfinite(res_st.consensus_signal))
    assert float(res_st.modal_weights[0, 0, 0]) == 0.0
    assert float(res_st.consensus_signal[0, 0]) == 1.0


def test_p1_2_and_yaad_kalman_extreme_jumps_and_subnormals():
    """Verify P1-2, W2F-P1-04 (Kalman), and continuous yaad_hybrid tail weight."""
    cases = [
        np.array([0.0, 1e-12, 1e150, 1e150 + 1e148], dtype=np.float64),
        np.array([0.0, 1e-170, 1.0, 2.0, 3.0], dtype=np.float64),
        np.array([1e-150, 2e-150, 1e150, 1.1e150], dtype=np.float64),
        np.array([1e-310, 2e-310, 3e-310, 2.5e-310, 3.5e-310], dtype=np.float64),
        np.array([1.5e308, -1.5e308, 1.5e308, float("nan"), -1.2e308], dtype=np.float64),
    ]
    for mode in ("student_t", "huber", "yaad_hybrid"):
        for arr in cases:
            res = causal_huber_kalman_state_space_fp64(arr, robust_mode=mode)
            assert np.all(np.isfinite(res.filtered_level))
            assert np.all(np.isfinite(res.filtered_drift))
            assert np.all(np.isfinite(res.standardized_innovation))
            assert np.all(np.isfinite(res.pred_std))
            assert np.all(np.isfinite(res.robust_weight))
            assert np.all(np.isfinite(res.residual_noise))
            assert np.all(res.min_cov_eigenvalue >= -1e-12)

    # Extreme staleness age=1e308, tau=1e-10 (no overflow warning)
    r_stale = causal_huber_kalman_state_space_fp64(
        np.array([1.0, 2.0, 3.0, 4.0]),
        era_tags=np.array([1, 0, 0, 1], dtype=np.int8),
        staleness_age=np.array([0.0, 1e308, 1e308, 0.0]),
        stale_tau=1e-10,
    )
    assert np.all(np.isfinite(r_stale.filtered_level))

    # yaad_hybrid continuity at |z| == huber_delta and extreme |z| > 1e150
    w_at = cdi._robust_kalman_weight(2.0, mode="yaad_hybrid", df_nu=4.0, huber_delta=2.0)
    w_just_above = cdi._robust_kalman_weight(
        2.0 + 1e-6, mode="yaad_hybrid", df_nu=4.0, huber_delta=2.0
    )
    assert w_at == 1.0
    assert 1.0 - 1e-10 < w_just_above < 1.0
    assert cdi._robust_kalman_weight(1e200, mode="yaad_hybrid", df_nu=4.0, huber_delta=2.0) == 0.0


def test_p1_3_modwt_hybrid_sure_universal_fallback_on_gaussian_noise():
    """Verify P1-3: Donoho-Johnstone Eq. (21) divides energy_excess by n."""
    rng = np.random.Generator(np.random.PCG64(20261207))
    n = 64
    univ = math.sqrt(2.0 * math.log(float(n)))
    n_trials = 500
    n_univ = 0
    for _ in range(n_trials):
        u = np.abs(rng.standard_normal(n))
        tau = cdi._sureshrink_threshold_1d_fp64(u, hybrid=True)
        if math.isclose(tau, univ, rel_tol=1e-15, abs_tol=1e-15):
            n_univ += 1
    assert n_univ / float(n_trials) >= 0.98

    # Strong non-sparse signal must still escape universal threshold
    dense_sig = np.linspace(0.5, 4.0, n, dtype=np.float64)
    assert cdi._sureshrink_threshold_1d_fp64(dense_sig, hybrid=True) < univ


def test_p1_4_modwt_centered_jump_zscore_no_ramp_false_alarms():
    """Verify P1-4: centered jump z-score eliminates ramp false alarms while catching crashes."""
    ramp = np.linspace(0.0, 100.0, 120, dtype=np.float64)
    for wav in ("haar", "d4", "sym4"):
        r_ramp = causal_modwt_bayes_shrink_fp64(
            ramp, wavelet=wav, n_levels=4, mad_window=32, jump_z_threshold=4.0
        )
        # Haar saturates by t=8; 8-tap sym4 at level 4 saturates by t=56 (post-transient window)
        start_t = 32 if wav in ("haar", "d4") else 60
        assert int(np.sum(r_ramp.jump_shock_mask[start_t:])) == 0

    # Noisy linear ramp has low FP rate, yet an explicit crash jump is 100% detected
    rng = np.random.Generator(np.random.PCG64(42))
    noisy_ramp = 0.5 * np.arange(160, dtype=np.float64) + rng.normal(0.0, 0.2, size=160)
    r_noisy = causal_modwt_bayes_shrink_fp64(
        noisy_ramp, wavelet="haar", n_levels=4, mad_window=32, jump_z_threshold=4.5
    )
    fp_rate = float(np.mean(r_noisy.jump_shock_mask[32:]))
    assert fp_rate < 0.05

    crashed = noisy_ramp.copy()
    crashed[100:] -= 12.0
    r_crash = causal_modwt_bayes_shrink_fp64(
        crashed, wavelet="haar", n_levels=4, mad_window=32, jump_z_threshold=4.5
    )
    assert bool(r_crash.jump_shock_mask[100])
    assert float(r_crash.jump_shock_zscore[100]) < -10.0


def test_p1_5_and_w2f_p1_03_pipeline_consensus_rescue_and_stale_pit_preservation():
    """Verify P1-5 & W2F-P1-03: rescued NaN/-1 retained; all-STALE_PIT stays tag=0 with age."""
    t_len, n_assets, n_mod = 20, 2, 3
    primary = np.ones((t_len, n_assets), dtype=np.float64) * 5.0
    primary[8, 0] = float("nan")
    p_tags = np.ones((t_len, n_assets), dtype=np.int8)
    p_tags[8, 0] = -1  # Primary absent, auxiliary streams active!

    streams = np.full((t_len, n_assets, n_mod), 5.0, dtype=np.float64)
    streams[10:, 0, :] = 10.0  # Step jump while all streams are STALE_PIT (0) with high age!
    s_tags_stale = np.zeros((t_len, n_assets, n_mod), dtype=np.int8)
    s_tags_stale[0, :, :] = 1  # Init fresh, rest all STALE_PIT
    s_ages_high = np.full((t_len, n_assets, n_mod), 25.0, dtype=np.float64)
    s_ages_high[0, :, :] = 0.0

    cfg = V15CausalDenoisingConfig(
        enabled=True,
        use_cross_modal_consensus=True,
        use_modwt=False,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=False,
        stale_tau=5.0,
    )
    pipe = V15CausalDenoisingPipeline(cfg)
    out_stale = pipe.denoise_numpy_fp64(
        primary,
        [17, 17],
        era_tags=p_tags,
        streams=streams,
        streams_era_tags=s_tags_stale,
        streams_staleness_age=s_ages_high,
    )
    # Bar (8, 0) rescued from NaN / ERA_ABSENT=-1 -> MUST NOT be zero-wiped!
    assert math.isclose(float(out_stale.denoised_fp64[8, 0]), 5.0, abs_tol=1e-9)
    assert float(out_stale.residual_noise_fp64[8, 0]) == 0.0

    # Compare Kalman robust weight at bar 10 against all-FRESH streams:
    # STALE_PIT with age=25, tau=5 => exp(-5) = 0.00674 << fresh weight (NO 322x overweighting!)
    s_tags_fresh = np.ones((t_len, n_assets, n_mod), dtype=np.int8)
    out_fresh = pipe.denoise_numpy_fp64(
        primary,
        [17, 17],
        era_tags=p_tags,
        streams=streams,
        streams_era_tags=s_tags_fresh,
        streams_staleness_age=np.zeros_like(s_ages_high),
    )
    assert out_stale.kalman_result is not None and out_fresh.kalman_result is not None
    assert float(out_stale.kalman_result.robust_weight[10, 0]) < 0.05 * float(
        out_fresh.kalman_result.robust_weight[10, 0]
    )
    # Mismatched streams / close_px leading T shape rejected
    with pytest.raises(ValueError, match="streams leading shape"):
        pipe.denoise_numpy_fp64(primary, [17, 17], streams=np.ones((t_len - 1, n_assets, n_mod)))
    with pytest.raises(ValueError, match="close_px shape"):
        pipe.denoise_numpy_fp64(primary, [17, 17], close_px=np.ones((t_len + 1, n_assets)))


def test_p1_6_and_w2f_p1_01_pipeline_forward_extremes_and_era_absent_grad_isolation():
    """Verify P1-6 (±3e38 no NaN, 1e7/1e-3 zero cancellation) & W2F-P1-01 (ERA_ABSENT grad==0)."""
    # 1. ±3e38 in BOTH bridge modes -> finite outputs & zero NaN gradients
    for bmode in ("single_zero_residual", "purify"):
        cfg = V15CausalDenoisingConfig(
            enabled=True,
            bridge_mode=bmode,
            use_modwt=True,
            use_kalman=True,
            use_rmt=False,
            use_james_stein=False,
            use_precision_weights=False,
        )
        pipe = V15CausalDenoisingPipeline(cfg)
        x = torch.tensor(
            [[3.0e38, -3.0e38], [-3.0e38, 3.0e38], [3.0e38, -3.0e38], [-3.0e38, 3.0e38]],
            dtype=torch.float32,
            requires_grad=True,
        )
        out = pipe(x, [17, 17])
        assert torch.all(torch.isfinite(out.denoised_fp32))
        loss = out.denoised_fp32.mean()
        loss.backward()
        assert x.grad is not None and torch.all(torch.isfinite(x.grad))
        assert pipe.residual_gate.grad is not None and torch.all(
            torch.isfinite(pipe.residual_gate.grad)
        )

    # 2. Exact denoised_fp32 in purify mode without (sig + (den - sig)) cancellation at 1e7 vs 1e-3
    cfg_p = V15CausalDenoisingConfig(
        enabled=True,
        bridge_mode="purify",
        use_modwt=False,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=False,
        kalman_process_to_obs_ratio=1e-4,
    )
    pipe_p = V15CausalDenoisingPipeline(cfg_p)
    x_cancel = torch.full((12, 2), 1e-3, dtype=torch.float32)
    x_cancel[11, 0] = 1e7
    x_cancel.requires_grad_(True)
    np_ref = pipe_p.denoise_numpy_fp64(x_cancel.detach().numpy(), [17, 17]).denoised_fp64
    out_p = pipe_p(x_cancel, [17, 17])
    expected_fp32 = np.float32(np_ref[11, 0])
    assert float(out_p.denoised_fp32[11, 0].item()) == float(expected_fp32)

    # 3. W2F-P1-01: ERA_ABSENT (-1) with NaN AND with finite sentinel in BOTH modes
    for bmode in ("single_zero_residual", "purify"):
        cfg_m = V15CausalDenoisingConfig(
            enabled=True,
            bridge_mode=bmode,
            use_modwt=True,
            use_kalman=True,
            use_rmt=False,
            use_james_stein=False,
            use_precision_weights=False,
        )
        pipe_m = V15CausalDenoisingPipeline(cfg_m)
        x_m = torch.tensor(
            [[1.0, float("nan")], [2.0, 9999.0], [3.0, 1.5], [4.0, 2.5]],
            dtype=torch.float32,
            requires_grad=True,
        )
        tags_m = np.array([[1, -1], [1, -1], [1, 1], [1, 1]], dtype=np.int8)
        out_m = pipe_m(x_m, [17, 17], era_tags=tags_m)
        assert torch.all(torch.isfinite(out_m.denoised_fp32))
        assert float(out_m.denoised_fp32[0, 1].item()) == 0.0
        assert float(out_m.denoised_fp32[1, 1].item()) == 0.0
        out_m.denoised_fp32.sum().backward()
        assert x_m.grad is not None and torch.all(torch.isfinite(x_m.grad))
        assert float(x_m.grad[0, 1].item()) == 0.0
        assert float(x_m.grad[1, 1].item()) == 0.0
        assert float(x_m.grad[2, 1].item()) == 1.0


def test_p2_1_james_stein_pos_exact_stein_sure_formula():
    """Verify P2-1: exact Stein (1981) divergence with (y_i - mu) * db/dy_i term."""
    # Construct m=4 homoscedastic v=1 with exact chi2 = 1.2 -> SURE = 1 - (1^2)/(4*1.2) = 3.8/4.8
    d = math.sqrt(1.2 / 4.0)
    y = np.array([-d, -d, d, d], dtype=np.float64)
    v = np.ones(4, dtype=np.float64)
    res = causal_james_stein_shrinkage_fp64(y, v, [17, 17, 17, 17], method="james_stein_pos")
    exact_sure = 1.0 - 1.0 / (4.0 * 1.2)
    assert math.isclose(float(res.sure_risk_estimate[0]), exact_sure, rel_tol=1e-13, abs_tol=1e-13)

    # Monte Carlo unbiasedness check (2000 draws, m=8, v=1, non-zero theta so b > 0 almost always)
    rng = np.random.Generator(np.random.PCG64(1981))
    theta_true = np.linspace(-2.0, 2.0, 8, dtype=np.float64)
    v8 = np.ones(8, dtype=np.float64)
    true_losses = np.empty(2000, dtype=np.float64)
    sure_ests = np.empty(2000, dtype=np.float64)
    for k in range(2000):
        yk = theta_true + rng.standard_normal(8)
        th_hat, _, _, _, sr, _ = cdi._shrink_cross_section_fp64(yk, v8, method="james_stein_pos")
        true_losses[k] = float(np.mean((th_hat - theta_true) ** 2))
        sure_ests[k] = sr
    assert abs(float(np.mean(sure_ests) - np.mean(true_losses))) < 0.04


def test_p2_2_and_w2f_p1_04_rmt_extreme_decade_jump_and_1e308():
    """Verify P2-2 (1e-200 -> 1e150 under exclude_current_from_cov & stride>1) & ±1.5e308."""
    rng = np.random.Generator(np.random.PCG64(77))
    x = rng.normal(0.0, 1e-200, size=(20, 4))
    x[15:, 0] = 1e150
    x[15:, 1] = -1e150
    for excl in (True, False):
        for stride in (1, 3):
            res = causal_rmt_rie_cross_sectional_denoise_fp64(
                x,
                [17, 17, 17, 17],
                window=12,
                min_periods=6,
                exclude_current_from_cov=excl,
                recompute_stride=stride,
                bulk_residual_shrink=0.25,
            )
            assert np.all(np.isfinite(res.denoised_signal))
            assert np.all(np.isfinite(res.common_factor_projection))
            assert np.all(np.isfinite(res.idiosyncratic_residual))

    # Opposite-sign ±1.5e308 across RMT, MODWT, James-Stein, Consensus
    x308 = np.where(rng.random((18, 4)) > 0.5, 1.5e308, -1.5e308)
    r_rmt = causal_rmt_rie_cross_sectional_denoise_fp64(
        x308, [17, 17, 17, 17], window=12, min_periods=6, bulk_residual_shrink=0.5
    )
    assert np.all(np.isfinite(r_rmt.denoised_signal))
    r_rmt_s1 = causal_rmt_rie_cross_sectional_denoise_fp64(
        x308, [17, 17, 17, 17], window=12, min_periods=6, bulk_residual_shrink=1.0
    )
    assert np.all(np.isfinite(r_rmt_s1.denoised_signal))
    r_mod = causal_modwt_bayes_shrink_fp64(x308[:, 0], wavelet="sym4", n_levels=3, mad_window=8)
    assert np.all(np.isfinite(r_mod.denoised_signal))
    assert np.all(np.isfinite(r_mod.residual_noise))
    r_js = causal_james_stein_shrinkage_fp64(
        x308[0], np.full(4, 1e200), [17, 17, 17, 17], method="sure_eb"
    )
    assert np.all(np.isfinite(r_js.shrunk_values))
    r_js0 = causal_james_stein_shrinkage_fp64(x308[0], np.zeros(4), [17, 17, 17, 17])
    assert np.all(np.isfinite(r_js0.prior_mean))


def test_p2_3_weights_adv_zero_monotonicity_ohlc_validation_and_extreme_ratios():
    """Verify P2-3: adv==0 max penalty, high<low/lone high_px/adv<0 raise, 1e200/1e-200 safe."""
    close = np.full((6, 3), 100.0, dtype=np.float64)
    high = np.full((6, 3), 102.0, dtype=np.float64)
    low = np.full((6, 3), 98.0, dtype=np.float64)
    adv = np.tile(np.array([[1e8, 100.0, 0.0]]), (6, 1))
    rw = causal_inverse_noise_weights_fp64(
        close,
        [17, 17, 17],
        high_px=high,
        low_px=low,
        adv_usd=adv,
        illiq_lambda=1.0,
        illiq_power=0.5,
    )
    # adv==0 must get AT LEAST as large a penalty as adv=100 (and exact 1 + lam * 1e6**0.5 = 1001.0)
    assert float(rw.illiquidity_penalty[-1, 2]) >= float(rw.illiquidity_penalty[-1, 1])
    assert math.isclose(float(rw.illiquidity_penalty[-1, 2]), 1001.0, rel_tol=1e-12)
    assert float(rw.weights[-1, 2]) <= float(rw.weights[-1, 1])

    # Lone high_px / lone low_px rejected
    with pytest.raises(ValueError, match="high_px and low_px must both be supplied"):
        causal_inverse_noise_weights_fp64(close, [17, 17, 17], high_px=high)
    with pytest.raises(ValueError, match="high_px and low_px must both be supplied"):
        causal_inverse_noise_weights_fp64(close, [17, 17, 17], low_px=low)

    # OHLC inversion rejected on active bars (ignored on ERA_ABSENT=-1)
    bad_low = low.copy()
    bad_low[2, 1] = 105.0
    with pytest.raises(ValueError, match="OHLC inversion detected"):
        causal_inverse_noise_weights_fp64(close, [17, 17, 17], high_px=high, low_px=bad_low)
    tags_abs = np.ones((6, 3), dtype=np.int8)
    tags_abs[2, 1] = -1
    causal_inverse_noise_weights_fp64(
        close, [17, 17, 17], high_px=high, low_px=bad_low, era_tags=tags_abs
    )

    # Negative adv_usd rejected
    bad_adv = adv.copy()
    bad_adv[1, 0] = -1.0
    with pytest.raises(ValueError, match="adv_usd must be non-negative"):
        causal_inverse_noise_weights_fp64(close, [17, 17, 17], adv_usd=bad_adv)

    # Extreme 400-decade ratio + Corwin-Schultz overnight gap (zero warning, finite!)
    c_ext = np.array([[1e-200, 1e200], [1e200, 1e-200], [1e-150, 1e150], [1e150, 1e-150]])
    h_ext = np.array([[1e200, 2e200], [2e200, 1e100], [1e150, 2e150], [2e150, 1e150]])
    l_ext = np.array([[1e-200, 1e-200], [1e-100, 1e-200], [1e-150, 1e-150], [1e-150, 1e-150]])
    o_ext = np.array([[1e-180, 1e180], [1e180, 1e-180], [1e-140, 1e140], [1e140, 1e-140]])
    r_ext = causal_inverse_noise_weights_fp64(
        c_ext,
        [17, 17],
        open_px=o_ext,
        high_px=h_ext,
        low_px=l_ext,
        era_tags=np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=np.int8),
        staleness_age=np.full((4, 2), 1e308),
        stale_tau=1e-10,
    )
    assert np.all(np.isfinite(r_ext.weights))
    assert np.all(np.isfinite(r_ext.corwin_schultz_var))


def test_p2_4_p2_5_p2_6_and_container_hardening():
    """Verify P2-4 (no int_max_str_digits DoS), P2-5 (allow_pre_1926 strict bool), P2-6, depth."""
    huge = 10**5000
    for bad_container in (deque([huge]), UserList([huge]), frozenset({huge})):
        r_str = cdi._safe_val_repr(bad_container)
        assert "len=1" in r_str
        with pytest.raises(TypeError, match="must be strict signed int"):
            cdi._require_strict_int(bad_container, "x")

    # Subclass of list & deep nesting (> 64) rejected cleanly without RecursionError
    class _ListSub(list):
        pass

    with pytest.raises(TypeError, match="got _ListSub"):
        cdi._as_strict_fp64_array(_ListSub([1.0, 2.0]), "x")
    with pytest.raises(TypeError, match="got _ListSub"):
        cdi._as_strict_int64_array(_ListSub([1, 2]), "x")
    with pytest.raises(TypeError, match="_ListSub"):
        cdi._as_strict_fp64_array([_ListSub([1.0])], "x")
    with pytest.raises(TypeError, match="_ListSub"):
        cdi._as_strict_int64_array([_ListSub([1])], "x")
    nested: object = 1.0
    nested_i: object = 1
    for _ in range(120):
        nested = [nested]
        nested_i = [nested_i]
    with pytest.raises(ValueError, match="nesting depth"):
        cdi._as_strict_fp64_array(nested, "x")
    with pytest.raises(ValueError, match="nesting depth"):
        cdi._as_strict_int64_array(nested_i, "x")

    # P2-5: allow_pre_1926="false" rejected unconditionally even when timestamps_ns is None!
    x2 = np.ones((4, 2), dtype=np.float64)
    for fn, args in (
        (causal_rmt_rie_cross_sectional_denoise_fp64, (x2, [17, 17])),
        (causal_modwt_bayes_shrink_fp64, (x2,)),
        (causal_huber_kalman_state_space_fp64, (x2,)),
        (causal_inverse_noise_weights_fp64, (x2, [17, 17])),
        (causal_james_stein_shrinkage_fp64, (x2, x2, [17, 17])),
        (causal_cross_modal_consensus_denoise_fp64, (np.ones((4, 2, 2)), [17, 17])),
        (purged_fdr_signal_gate_fp64, (np.ones((10, 2)), np.ones(10), _make_mode_a_ts(10))),
    ):
        with pytest.raises(TypeError, match="allow_pre_1926 must be strict bool"):
            fn(*args, allow_pre_1926="false")

    # P2-6a: exact O(m log m) KKT box-sum projection with w_max=1e100
    w_big = cdi._project_box_sum_fp64(
        np.array([1.0, 2.0, 10.0, 50.0]), w_min=0.1, w_max=1e100, target_sum=4.0
    )
    assert math.isclose(float(np.sum(w_big)), 4.0, rel_tol=1e-14, abs_tol=1e-14)
    assert np.all(w_big >= 0.1 - 1e-15) and np.all(w_big <= 1e100)

    # P2-6c: constant consensus effective_modal_count <= k_act for k in (19, 35)
    for k_mod in (19, 35):
        rc = causal_cross_modal_consensus_denoise_fp64(np.full((2, 1, k_mod), 7.0), [17])
        assert np.all(rc.effective_modal_count <= float(k_mod))

    # INFO: Spearman FDR on column with missing rows re-ranks per draw cleanly
    rng = np.random.Generator(np.random.PCG64(99))
    y_t = rng.standard_normal(40)
    f_x = np.column_stack([y_t + 0.2 * rng.standard_normal(40), rng.standard_normal(40)])
    f_x[:8, 0] = float("nan")
    rf = purged_fdr_signal_gate_fp64(
        f_x, y_t, _make_mode_a_ts(40), corr_method="spearman", n_null_draws=100
    )
    assert bool(rf.selected_mask[0]) and not bool(rf.selected_mask[1])

    # AST / source check: zero # type: ignore and zero # noqa in production module
    src_txt = _MODULE_PATH.read_text(encoding="utf-8")
    assert "# type: ignore" not in src_txt
    assert "# noqa" not in src_txt


def test_w2f_p1_02_pipeline_ipo_zero_var_imputation_and_large_std_saturation():
    """Verify W2F-P1-02: IPO bar (pred_std==0) does NOT hijack JS prior; std>1e150 -> 1e300."""
    # Direct helper check for std > 1e150 saturation
    nv_sat = cdi._std_to_var_saturated_fp64(np.array([2.0, 1e160, float("inf"), 0.0]))
    assert nv_sat[0] == 4.0
    assert nv_sat[1] == 1e300
    assert nv_sat[2] == 1e300
    assert nv_sat[3] == 0.0

    # 30 mature assets clustered near 1.0 + 1 IPO asset entering at t=15 with value 500.0
    rng = np.random.Generator(np.random.PCG64(102))
    t_len, n_assets = 20, 31
    sig = 1.0 + rng.normal(0.0, 0.2, size=(t_len, n_assets))
    tags = np.ones((t_len, n_assets), dtype=np.int8)
    tags[:15, -1] = -1
    sig[:15, -1] = float("nan")
    sig[15, -1] = 500.0  # IPO first valid bar => Kalman pred_std == 0.0!
    cfg = V15CausalDenoisingConfig(
        enabled=True,
        use_modwt=False,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=True,
        use_precision_weights=False,
        js_method="sure_eb",
    )
    pipe = V15CausalDenoisingPipeline(cfg)
    out = pipe.denoise_numpy_fp64(sig, [17] * n_assets, era_tags=tags)
    assert out.james_stein_result is not None
    # Mature assets' prior mean at t=15 must stay near 1.0 (NOT dragged to 500.0!)
    assert float(out.james_stein_result.prior_mean[15, 0]) < 25.0


def test_w2f_p2_01_pipeline_validates_optional_kwargs_when_disabled():
    """Verify W2F-P2-01: enabled=False & disabled stages still reject bad dtypes / Mode-A / PIT."""
    sig = np.ones((4, 2), dtype=np.float64)
    sig_t = torch.ones((4, 2), dtype=torch.float32)
    parts = [17, 17]
    pipe_off = V15CausalDenoisingPipeline(V15CausalDenoisingConfig(enabled=False))
    pipe_no_stages = V15CausalDenoisingPipeline(
        V15CausalDenoisingConfig(
            enabled=True,
            use_cross_modal_consensus=False,
            use_modwt=False,
            use_kalman=False,
            use_rmt=False,
            use_james_stein=False,
            use_precision_weights=False,
        )
    )
    bad_f16 = np.ones((4, 2), dtype=np.float16)
    bad_c64 = np.ones((4, 2, 2), dtype=np.complex64)
    mat_seal = np.full((4, 2), SEAL_CUTOFF_TS_NS, dtype=np.int64)
    ts_ok = _make_mode_a_ts(4)
    cutoff_ok = int(ts_ok[-1])
    mat_future = np.full((4, 2), cutoff_ok + _NS_DAY, dtype=np.int64)

    for pipe in (pipe_off, pipe_no_stages):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            pipe.denoise_numpy_fp64(sig, parts, close_px=bad_f16)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            pipe.denoise_numpy_fp64(sig, parts, streams=bad_c64)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            pipe(sig_t, parts, close_px=bad_f16)
        with pytest.raises(SealViolationError, match="MODE_A_PRE2024 seal violation"):
            pipe.denoise_numpy_fp64(
                sig, parts, matured_at_ts_ns=mat_seal, decision_cutoff_ts_ns=cutoff_ok
            )
        with pytest.raises(PITMaturityViolationError, match="PIT maturity violation"):
            pipe.denoise_numpy_fp64(
                sig, parts, matured_at_ts_ns=mat_future, decision_cutoff_ts_ns=cutoff_ok
            )
        with pytest.raises(ValueError, match="must both be supplied"):
            pipe.denoise_numpy_fp64(sig, parts, decision_cutoff_ts_ns=cutoff_ok)
        with pytest.raises(ValueError, match="high_px and low_px must both be supplied"):
            pipe.denoise_numpy_fp64(sig, parts, high_px=sig)
        with pytest.raises(ValueError, match="streams_era_tags shape"):
            pipe.denoise_numpy_fp64(sig, parts, streams_era_tags=np.ones((3, 2, 1), dtype=np.int8))
        with pytest.raises(ValueError, match="streams_staleness_age shape"):
            pipe.denoise_numpy_fp64(sig, parts, streams_staleness_age=np.zeros((3, 2, 1)))


@given(
    base=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    glitch_exp=st.integers(min_value=6, max_value=80),
    k_clean=st.integers(min_value=2, max_value=6),
    sign=st.sampled_from((-1.0, 1.0)),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_hypothesis_consensus_tied_hijack_immunity(
    base: float, glitch_exp: int, k_clean: int, sign: float
):
    """Property: 1 extreme glitched stream NEVER moves consensus of >= 2 identical clean streams."""
    outlier = base + sign * (10.0**glitch_exp)
    if not math.isfinite(outlier) or outlier == base:
        return
    vals = np.array([outlier, *([base] * k_clean)], dtype=np.float64)[None, None, :]
    res = causal_cross_modal_consensus_denoise_fp64(vals, [17], coherence_gate=True)
    assert float(res.modal_weights[0, 0, 0]) == 0.0
    assert float(res.consensus_signal[0, 0]) == base


@given(
    raw=st.lists(
        st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=12,
    ),
    w_max_exp=st.integers(min_value=2, max_value=120),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_hypothesis_box_sum_exact_kkt_extreme_w_max(raw: list[float], w_max_exp: int):
    """Property: exact KKT box-sum projection conserves target_sum even at w_max=1e120."""
    arr = np.asarray(raw, dtype=np.float64)
    m = arr.size
    w_min = 0.05
    w_max = float(10.0**w_max_exp)
    target = float(m)
    out = cdi._project_box_sum_fp64(arr, w_min=w_min, w_max=w_max, target_sum=target)
    assert np.all(np.isfinite(out))
    assert np.all(out >= w_min - 1e-13)
    assert np.all(out <= w_max)
    assert math.isclose(float(np.sum(out)), target, rel_tol=1e-13, abs_tol=1e-13)


# ---------------------------------------------------------------------------
# 15. Pass-3 Hostile Audit Closure Regressions (#2733 Neon + #2737 Carbon)
# ---------------------------------------------------------------------------


def test_pass3_consensus_multibar_variance_peer_and_coherence_k_floor():
    """Close Neon P1-1 & Carbon P2-01: 50%-breakdown consensus immune to multi-bar, high-var,
    same-FM-8 peer volatility, and low coherence_huber_k fallback hijacks."""
    # 1. Multi-bar flat streams + single glitched stream at t = T-1
    for t_len in (2, 3, 4, 5, 7):
        s = np.ones((t_len, 1, 5), dtype=np.float64)
        s[-1, 0, 0] = 1e9
        res = causal_cross_modal_consensus_denoise_fp64(s, [17], coherence_gate=True)
        assert float(res.consensus_signal[-1, 0]) == 1.0
        assert float(res.modal_weights[-1, 0, 0]) == 0.0
        assert float(res.cross_modal_disagreement[-1, 0]) > 1e8
        assert float(res.reliability_score[-1, 0]) < 1e-6

    # 2. 2-of-5 hijackers (< 50% breakdown) & 1-of-3 across multi-bar histories
    for t_len in (2, 5):
        s2 = np.ones((t_len, 1, 5), dtype=np.float64)
        s2[-1, 0, :2] = 1e9
        r2 = causal_cross_modal_consensus_denoise_fp64(s2, [17], coherence_gate=True)
        assert float(r2.consensus_signal[-1, 0]) == 1.0
        assert float(r2.modal_weights[-1, 0, 0]) == 0.0
        assert float(r2.modal_weights[-1, 0, 1]) == 0.0

    s3 = np.ones((2, 1, 3), dtype=np.float64)
    s3[-1, 0, 0] = 1e9
    r3 = causal_cross_modal_consensus_denoise_fp64(s3, [17], coherence_gate=True)
    assert float(r3.consensus_signal[-1, 0]) == 1.0
    assert float(r3.modal_weights[-1, 0, 0]) == 0.0

    # 3. External noise_variances with high-variance outlier + zero-variance clean majority
    for nv_row in ([1e18, 0.0, 0.0, 0.0, 0.0], [1e18, 1e-2, 0.0, 0.0, 0.0]):
        s_nv = np.array([[[1e9, 1.0, 1.0, 1.0, 1.0]]], dtype=np.float64)
        nv = np.array([[nv_row]], dtype=np.float64)
        r_nv = causal_cross_modal_consensus_denoise_fp64(
            s_nv, [17], noise_variances=nv, coherence_gate=True
        )
        assert float(r_nv.consensus_signal[0, 0]) == 1.0
        assert float(r_nv.modal_weights[0, 0, 0]) == 0.0

    # 4. High-vol peer asset in the SAME FM-8=17 partition causes exact 0.000e+00 bleed
    s_peer = np.ones((5, 2, 5), dtype=np.float64)
    s_peer[-1, 0, 0] = 1e9
    s_peer[:, 1, :] = np.linspace(0.0, 5e9, 5)[:, None]
    r_peer = causal_cross_modal_consensus_denoise_fp64(s_peer, [17, 17], coherence_gate=True)
    r_solo = causal_cross_modal_consensus_denoise_fp64(s_peer[:, :1, :], [17], coherence_gate=True)
    assert float(r_peer.consensus_signal[-1, 0]) == 1.0
    assert float(r_peer.modal_weights[-1, 0, 0]) == 0.0
    assert (
        float(np.max(np.abs(r_peer.consensus_signal[:, 0] - r_solo.consensus_signal[:, 0]))) == 0.0
    )

    # 5. coherence_huber_k < 0.25 rejected fail-closed; k=0.25 safe on even k_act=4
    s_even = np.array([[[1e9, -1.0, 1.0, 1.1]]], dtype=np.float64)
    for bad_k in (0.01, 0.1, 0.22):
        with pytest.raises(ValueError, match="coherence_huber_k must be >= 0.25"):
            causal_cross_modal_consensus_denoise_fp64(
                s_even, [17], coherence_gate=True, coherence_huber_k=bad_k
            )
    r_ev = causal_cross_modal_consensus_denoise_fp64(
        s_even, [17], coherence_gate=True, coherence_huber_k=0.25
    )
    assert float(r_ev.modal_weights[0, 0, 0]) == 0.0
    assert 0.9 <= float(r_ev.consensus_signal[0, 0]) <= 1.2

    # 6. Zero-freshness (exp(-age/tau) == 0) fallback with coherence_gate=True & False
    s_zf = np.array([[[1e9, 1.0, 1.0, 1.0]]], dtype=np.float64)
    st_zf = np.zeros((1, 1, 4), dtype=np.int8)
    sa_zf = np.full((1, 1, 4), 1e308, dtype=np.float64)
    r_zf_on = causal_cross_modal_consensus_denoise_fp64(
        s_zf, [17], era_tags=st_zf, staleness_age=sa_zf, stale_tau=1e-10, coherence_gate=True
    )
    assert float(r_zf_on.modal_weights[0, 0, 0]) == 0.0
    assert float(r_zf_on.consensus_signal[0, 0]) == 1.0
    r_zf_off = causal_cross_modal_consensus_denoise_fp64(
        s_zf, [17], era_tags=st_zf, staleness_age=sa_zf, stale_tau=1e-10, coherence_gate=False
    )
    assert np.all(np.isfinite(r_zf_off.consensus_signal))


def test_pass3_pipeline_missing_bar_isolation_precision_sync_and_gated_fresh_tag():
    """Close Carbon P1-01 & Neon P2-3: missing NaN/Inf bars never inject phantom 0.5*level_prev
    spikes or bleed across FM-8 peers; precision weights sync with cur_tags; gated-out FRESH
    outliers never upgrade 100%-STALE_PIT consensus bars to AVAIL_FRESH (+1)."""
    rng = np.random.default_rng(703)
    t_len, n_assets = 50, 6
    x_clean = 100.0 + rng.normal(0.0, 0.5, size=(t_len, n_assets))
    close_px = np.abs(x_clean)
    parts = [17] * n_assets

    x_nan = x_clean.copy()
    x_nan[25, 0] = np.nan
    x_inf = x_clean.copy()
    x_inf[25, 0] = np.inf
    tags_abs = np.ones((t_len, n_assets), dtype=np.int8)
    tags_abs[25, 0] = EraTag.ERA_ABSENT

    cfg = V15CausalDenoisingConfig(
        enabled=True,
        use_modwt=True,
        use_kalman=True,
        use_rmt=True,
        use_james_stein=True,
        use_precision_weights=True,
        rmt_window=20,
        rmt_min_periods=10,
        weight_window=10,
    )
    pipe = V15CausalDenoisingPipeline(cfg)
    out_nan = pipe.denoise_numpy_fp64(x_nan, parts, close_px=close_px)
    out_inf = pipe.denoise_numpy_fp64(x_inf, parts, close_px=close_px)
    out_abs = pipe.denoise_numpy_fp64(x_clean, parts, era_tags=tags_abs, close_px=close_px)

    # Exact 0.0 at missing bar & bit-identical (0.000e+00) vs explicit ERA_ABSENT across ALL peers
    assert float(out_nan.denoised_fp64[25, 0]) == 0.0
    assert float(out_nan.loss_weights_fp64[25, 0]) == 0.0
    assert float(np.max(np.abs(out_nan.denoised_fp64 - out_abs.denoised_fp64))) == 0.0
    assert float(np.max(np.abs(out_nan.loss_weights_fp64 - out_abs.loss_weights_fp64))) == 0.0
    assert float(np.max(np.abs(out_inf.denoised_fp64 - out_abs.denoised_fp64))) == 0.0
    # Kalman predict-only trajectory remains finite internally for callers inspecting kalman_result
    assert out_nan.kalman_result is not None
    assert math.isfinite(float(out_nan.kalman_result.filtered_level[25, 0]))
    assert abs(float(out_nan.kalman_result.filtered_level[25, 0]) - 100.0) < 5.0

    # PyTorch FP32 forward+backward in both bridge modes preserves exact 0.0 value & 0.0 grad
    for bmode in ("purify", "single_zero_residual"):
        cfg_b = V15CausalDenoisingConfig(
            enabled=True,
            bridge_mode=bmode,
            use_modwt=True,
            use_kalman=True,
            use_rmt=True,
            use_james_stein=True,
            use_precision_weights=True,
            rmt_window=20,
            rmt_min_periods=10,
            weight_window=10,
        )
        pipe_b = V15CausalDenoisingPipeline(cfg_b)
        xt = torch.tensor(x_nan, dtype=torch.float32, requires_grad=True)
        yt = pipe_b(xt, parts, close_px=close_px)
        assert float(yt.denoised_fp32[25, 0].item()) == 0.0
        assert float(yt.loss_weights_fp32[25, 0].item()) == 0.0
        yt.denoised_fp32.sum().backward()
        assert xt.grad is not None
        assert float(xt.grad[25, 0].item()) == 0.0
        assert bool(torch.isfinite(xt.grad).all().item())

    # Precision weights synchronize with consensus-rescued AND all-absent consensus bars
    streams = np.repeat(x_clean[:, :, None], 3, axis=2)
    s_tags = np.ones_like(streams, dtype=np.int8)
    s_tags[20, 1, :] = EraTag.ERA_ABSENT  # all consensus streams absent at (20, 1)
    tags_raw = np.ones((t_len, n_assets), dtype=np.int8)
    tags_raw[15, 0] = EraTag.ERA_ABSENT  # primary absent, rescued by valid consensus streams
    cfg_cw = V15CausalDenoisingConfig(
        enabled=True,
        use_cross_modal_consensus=True,
        use_modwt=True,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=True,
        weight_window=10,
    )
    pipe_cw = V15CausalDenoisingPipeline(cfg_cw)
    out_cw = pipe_cw.denoise_numpy_fp64(
        x_clean,
        parts,
        era_tags=tags_raw,
        streams=streams,
        streams_era_tags=s_tags,
        close_px=close_px,
    )
    assert float(out_cw.loss_weights_fp64[15, 0]) > 0.0
    assert float(out_cw.loss_weights_fp64[20, 1]) == 0.0
    assert float(out_cw.denoised_fp64[20, 1]) == 0.0

    # Neon P2-3: gated-out FRESH outlier (1e9) + STALE_PIT inliers must NOT upgrade tag to FRESH
    s_g = np.full((15, 1, 4), 10.0, dtype=np.float64)
    s_g[10, 0, 0] = 1e9
    s_g[10, 0, 1:] = 15.0
    st_g = np.zeros((15, 1, 4), dtype=np.int8)
    st_g[:10, 0, :] = EraTag.FRESH
    st_g[10:, 0, 0] = EraTag.FRESH
    st_g[10:, 0, 1:] = EraTag.STALE_PIT
    sa_g = np.zeros((15, 1, 4), dtype=np.float64)
    sa_g[10:, 0, 1:] = 25.0
    cfg_st = V15CausalDenoisingConfig(
        enabled=True,
        use_cross_modal_consensus=True,
        use_modwt=False,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=False,
        stale_tau=5.0,
    )
    pipe_st = V15CausalDenoisingPipeline(cfg_st)
    out_gated = pipe_st.denoise_numpy_fp64(
        np.full((15, 1), 10.0), [17], streams=s_g, streams_era_tags=st_g, streams_staleness_age=sa_g
    )
    st_ref = st_g.copy()
    st_ref[10, 0, 0] = EraTag.ERA_ABSENT
    out_ref = pipe_st.denoise_numpy_fp64(
        np.full((15, 1), 10.0),
        [17],
        streams=s_g,
        streams_era_tags=st_ref,
        streams_staleness_age=sa_g,
    )
    assert out_gated.kalman_result is not None and out_ref.kalman_result is not None
    assert (
        abs(
            float(out_gated.kalman_result.filtered_level[10, 0])
            - float(out_ref.kalman_result.filtered_level[10, 0])
        )
        == 0.0
    )

    # Extreme ±1.5e308 pipeline blend & residual overflow guards remain finite
    x_big = np.full((8, 2), 1.5e308, dtype=np.float64)
    x_big[4:, 1] = -1.5e308
    cfg_big = V15CausalDenoisingConfig(
        enabled=True,
        use_modwt=True,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=False,
    )
    out_big = V15CausalDenoisingPipeline(cfg_big).denoise_numpy_fp64(x_big, [17, 17])
    assert np.all(np.isfinite(out_big.denoised_fp64))
    assert np.all(np.isfinite(out_big.residual_noise_fp64))


def test_pass3_pytorch214_pure_new_api_ieee_and_tf32_rejection():
    """Close Neon P1-2 & Carbon P1-02: clean-boot PyTorch 2.14 new-API 'ieee' passes cleanly
    without mixed-API RuntimeError, while any 'tf32' knob still fails closed."""
    src_dir = str(Path(cdi.__file__).resolve().parents[3])
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    clean_env["CUDA_VISIBLE_DEVICES"] = ""
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"

    pass_setups = [
        'torch.backends.fp32_precision = "ieee"',
        (
            "for _o in (torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn, "
            "torch.backends.cudnn.conv, torch.backends.cudnn.rnn, torch.backends.mkldnn, "
            "torch.backends.mkldnn.matmul, torch.backends.mkldnn.conv, torch.backends.mkldnn.rnn): "
            '_o.fp32_precision = "ieee"'
        ),
        (
            'torch.backends.cudnn.conv.fp32_precision = "ieee"\n'
            'torch.backends.cudnn.rnn.fp32_precision = "ieee"\n'
            "torch.backends.cuda.matmul.allow_tf32 = False"
        ),
    ]
    for setup in pass_setups:
        code = (
            f"import sys, torch\n"
            f"sys.path.insert(0, {src_dir!r})\n"
            f"import mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 as cdi\n"
            f"{setup}\n"
            f"cdi.assert_strict_ieee_fp32_runtime()\n"
            f"pipe = cdi.V15CausalDenoisingPipeline(cdi.V15CausalDenoisingConfig(enabled=True))\n"
            f"x = torch.randn(16, 2, dtype=torch.float32, requires_grad=True)\n"
            f"out = pipe(x, [17, 17])\n"
            f"out.denoised_fp32.sum().backward()\n"
            f"assert x.grad is not None and bool(torch.isfinite(x.grad).all().item())\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-W", "error", "-c", code],
            capture_output=True,
            text=True,
            check=False,
            env=clean_env,
        )
        assert proc.returncode == 0, f"Pure new-API ieee failed:\n{proc.stderr}"

    # Any tf32 knob (even after setting global ieee) must still fail closed!
    fail_code = (
        f"import sys, torch\n"
        f"sys.path.insert(0, {src_dir!r})\n"
        f"import mars_titan.v15.data_pipeline.causal_denoising_innovations_v2 as cdi\n"
        f'torch.backends.fp32_precision = "ieee"\n'
        f'torch.backends.cudnn.conv.fp32_precision = "tf32"\n'
        f"try:\n"
        f"    cdi.assert_strict_ieee_fp32_runtime()\n"
        f"except RuntimeError as exc:\n"
        f'    assert "tf32" in str(exc).lower()\n'
        f"else:\n"
        f'    raise SystemExit("expected RuntimeError on tf32")\n'
    )
    proc_fail = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", fail_code],
        capture_output=True,
        text=True,
        check=False,
        env=clean_env,
    )
    assert proc_fail.returncode == 0, f"TF32 rejection failed:\n{proc_fail.stderr}"

    # In-process verification of BOTH legacy-API ("none" + allow_tf32=False) and pure new-API
    # ("ieee") runtime checks, plus check_cudnn_tf32=False
    try:
        for _lbl, _obj in cdi._iter_fp32_precision_nodes(include_cudnn=True):
            cdi._set_attr_no_get(_obj, "fp32_precision", "none")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        assert_strict_ieee_fp32_runtime(check_cudnn_tf32=True)
        assert_strict_ieee_fp32_runtime(check_cudnn_tf32=False)
        torch.backends.fp32_precision = "ieee"
        assert_strict_ieee_fp32_runtime(check_cudnn_tf32=True)
    finally:
        enforce_strict_ieee_fp32()


def test_pass3_modwt_subnormal_divide_and_inverse_noise_hardening():
    """Close Neon P2-1, Neon P2-2, & Carbon P2-02: zero RuntimeWarning on MODWT subnormal
    sure_shrink/hybrid_sure and illiq_lambda=1e300; reject all signed/zero OHLC inversions."""
    # Neon P2-1: subnormal noise transitioning to unit signal with rel_floor=0.0
    for sub_amp in (1e-309, 1e-320):
        x_sub = np.zeros(45, dtype=np.float64)
        x_sub[:38] = (np.arange(38) % 2) * sub_amp
        x_sub[38:] = 1.0
        for rule in ("sure_shrink", "hybrid_sure"):
            rm = causal_modwt_bayes_shrink_fp64(x_sub, threshold_rule=rule, rel_floor=0.0)
            assert np.all(np.isfinite(rm.denoised_signal))
            assert np.all(np.isfinite(rm.thresholds_levels))

    # Neon P2-2: extreme illiq_lambda=1e300, illiq_power=2.0 with zero-ADV & huge range variance
    close = np.full((10, 2), 100.0, dtype=np.float64)
    adv = np.tile(np.array([1e8, 0.0], dtype=np.float64), (10, 1))
    rw = causal_inverse_noise_weights_fp64(
        close, [17, 17], adv_usd=adv, illiq_lambda=1e300, illiq_power=2.0
    )
    assert np.all(np.isfinite(rw.weights))
    assert np.all(np.isfinite(rw.illiquidity_penalty))
    assert np.all(np.isfinite(rw.composite_noise_var))
    # Also exercise moderate-to-huge illiq_lambda with positive range variance (saturating product)
    close_hi = np.full((6, 2), 100.0, dtype=np.float64)
    high_hi = np.full((6, 2), 1e200, dtype=np.float64)
    low_hi = np.full((6, 2), 1e-200, dtype=np.float64)
    rw_sat = causal_inverse_noise_weights_fp64(
        close_hi,
        [17, 17],
        high_px=high_hi,
        low_px=low_hi,
        adv_usd=np.tile(np.array([1e8, 1e6], dtype=np.float64), (6, 1)),
        illiq_lambda=1e300,
        illiq_power=2.0,
    )
    assert np.all(np.isfinite(rw_sat.weights))
    assert np.all(np.isfinite(rw_sat.composite_noise_var))

    # Carbon P2-02 & Wave-3 CX-03: reject ALL finite OHLC inversions and non-positive active prices
    for h_val, l_val in ((0.0, 1.0), (-10.0, 98.0), (-2.0, -1.0)):
        with pytest.raises(ValueError, match="OHLC inversion detected"):
            causal_inverse_noise_weights_fp64(
                close,
                [17, 17],
                high_px=np.full((10, 2), h_val, dtype=np.float64),
                low_px=np.full((10, 2), l_val, dtype=np.float64),
            )
    with pytest.raises(ValueError, match="OHLC"):
        causal_inverse_noise_weights_fp64(
            close,
            [17, 17],
            high_px=np.zeros((10, 2), dtype=np.float64),
            low_px=np.zeros((10, 2), dtype=np.float64),
        )
    rw_zero_abs = causal_inverse_noise_weights_fp64(
        close,
        [17, 17],
        high_px=np.zeros((10, 2), dtype=np.float64),
        low_px=np.zeros((10, 2), dtype=np.float64),
        era_tags=np.full((10, 2), -1, dtype=np.int8),
    )
    assert np.all(np.isfinite(rw_zero_abs.weights))


@given(
    t_len=st.integers(min_value=2, max_value=8),
    k_clean=st.integers(min_value=2, max_value=5),
    base=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    glitch_exp=st.integers(min_value=6, max_value=40),
    peer_vol_exp=st.integers(min_value=2, max_value=12),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_hypothesis_pass3_consensus_multibar_peer_immunity(
    t_len: int, k_clean: int, base: float, glitch_exp: int, peer_vol_exp: int
):
    """Property: multi-bar flat clean streams with a high-vol peer in the same FM-8 partition
    give exact 0.0 weight to a single glitched stream at t = T-1."""
    outlier = base + float(10.0**glitch_exp)
    if not math.isfinite(outlier) or outlier == base:
        return
    n_mod = k_clean + 1
    s = np.full((t_len, 2, n_mod), base, dtype=np.float64)
    s[-1, 0, 0] = outlier
    s[:, 1, :] = np.linspace(0.0, float(10.0**peer_vol_exp), t_len)[:, None]
    res = causal_cross_modal_consensus_denoise_fp64(s, [17, 17], coherence_gate=True)
    assert float(res.modal_weights[-1, 0, 0]) == 0.0
    assert float(res.consensus_signal[-1, 0]) == base


# ---------------------------------------------------------------------------
# 16. Pass-4 Surgical Polish Regressions (#2782 Neon + #2783 Carbon + #2784)
# ---------------------------------------------------------------------------


def test_pass4_consensus_subnormal_extreme_exponent_span_no_warning():
    """Close Neon W2F-F3-P2-01: pre-capped masked divide in cross-modal consensus avoids
    binary64 overflow warnings across 1024-exponent spans (unit vs subnormal, ±1.5e308, huge k)."""
    vectors = (
        [1.5, 0.0, 1e-308, 1e-308],
        [1.99, 0.0, 1e-308, 1e-308],
        [1.5e308, 0.0, 1.0, 1.0],
        [-1.5e308, 0.0, 1.0, 1.0],
    )
    for vec in vectors:
        s = np.array([[vec]], dtype=np.float64)
        res = causal_cross_modal_consensus_denoise_fp64(s, [17], coherence_gate=True)
        assert np.all(np.isfinite(res.consensus_signal))
        assert float(res.modal_weights[0, 0, 0]) == 0.0
        # Extreme coherence_huber_k=1e308 must never overflow 2*coh_k or 6*coh_k
        res_bigk = causal_cross_modal_consensus_denoise_fp64(
            s, [17], coherence_gate=True, coherence_huber_k=1e308
        )
        assert np.all(np.isfinite(res_bigk.consensus_signal))

    # End-to-end through V15CausalDenoisingPipeline with use_cross_modal_consensus=True
    s_pipe = np.repeat(np.array([[[1.5, 0.0, 1e-308, 1e-308]]], dtype=np.float64), 6, axis=0)
    cfg = V15CausalDenoisingConfig(
        enabled=True,
        use_cross_modal_consensus=True,
        use_modwt=True,
        use_kalman=True,
        use_rmt=False,
        use_james_stein=False,
        use_precision_weights=False,
    )
    out = V15CausalDenoisingPipeline(cfg).denoise_numpy_fp64(
        np.ones((6, 1), dtype=np.float64), [17], streams=s_pipe
    )
    assert np.all(np.isfinite(out.denoised_fp64))


def test_pass4_consensus_rescued_validation_and_forward_all_absent_masking():
    """Close Carbon W2F-F3-P1-01 & W2F-F3-P2-01:
    1) Consensus-rescued bars validate PIT maturity & OHLC inversions unconditionally even when
       use_james_stein=False, use_precision_weights=False, or enabled=False.
    2) forward() masks all-absent consensus bars to exact 0.0 value & 0.0 grad in both bridge
       modes even when primary era_tags=None."""
    ts = _make_mode_a_ts(10)
    cutoff = int(ts[-1])
    sig = np.full((10, 2), 77.0, dtype=np.float64)
    sig_t = torch.full((10, 2), 77.0, dtype=torch.float32)
    tags_rescued = np.ones((10, 2), dtype=np.int8)
    tags_rescued[4, 0] = EraTag.ERA_ABSENT
    streams = np.full((10, 2, 3), 5.0, dtype=np.float64)
    s_tags_ok = np.ones((10, 2, 3), dtype=np.int8)
    mat_bad = np.full((10, 2), cutoff - 1, dtype=np.int64)
    mat_bad[4, 0] = cutoff + 1
    h_bad = np.full((10, 2), 102.0, dtype=np.float64)
    l_bad = np.full((10, 2), 98.0, dtype=np.float64)
    h_bad[4, 0] = -10.0

    # Carbon W2F-F3-P1-01: fail closed on rescued bar under enabled=True/False & JS/weights=False
    for en in (True, False):
        cfg_val = V15CausalDenoisingConfig(
            enabled=en,
            use_cross_modal_consensus=True,
            use_rmt=False,
            use_james_stein=False,
            use_precision_weights=False,
        )
        pipe_val = V15CausalDenoisingPipeline(cfg_val)
        with pytest.raises(PITMaturityViolationError, match="PIT maturity violation"):
            pipe_val.denoise_numpy_fp64(
                sig,
                [17, 17],
                era_tags=tags_rescued,
                streams=streams,
                streams_era_tags=s_tags_ok,
                matured_at_ts_ns=mat_bad,
                decision_cutoff_ts_ns=cutoff,
            )
        with pytest.raises(PITMaturityViolationError, match="PIT maturity violation"):
            pipe_val(
                sig_t,
                [17, 17],
                era_tags=tags_rescued,
                streams=streams,
                streams_era_tags=s_tags_ok,
                matured_at_ts_ns=mat_bad,
                decision_cutoff_ts_ns=cutoff,
            )
        with pytest.raises(ValueError, match="OHLC inversion detected"):
            pipe_val.denoise_numpy_fp64(
                sig,
                [17, 17],
                era_tags=tags_rescued,
                streams=streams,
                streams_era_tags=s_tags_ok,
                high_px=h_bad,
                low_px=l_bad,
            )

    # Carbon W2F-F3-P2-01: all-absent consensus bar (via -1 tags OR all-NaN streams) masks value
    # and grad to exact 0.0 in BOTH single_zero_residual and purify modes when era_tags=None!
    st_all_abs = np.ones((10, 2, 3), dtype=np.int8)
    st_all_abs[6, 0, :] = EraTag.ERA_ABSENT
    s_nan = streams.copy()
    s_nan[7, 1, :] = np.nan
    for bmode in ("single_zero_residual", "purify"):
        cfg_b = V15CausalDenoisingConfig(
            enabled=True,
            bridge_mode=bmode,
            use_cross_modal_consensus=True,
            use_modwt=True,
            use_kalman=True,
            use_rmt=False,
            use_james_stein=False,
            use_precision_weights=False,
        )
        pipe_b = V15CausalDenoisingPipeline(cfg_b)
        x_in = torch.full((10, 2), 77.0, dtype=torch.float32, requires_grad=True)
        out = pipe_b(x_in, [17, 17], streams=s_nan, streams_era_tags=st_all_abs)
        assert float(out.denoised_fp32[6, 0].item()) == 0.0
        assert float(out.loss_weights_fp32[6, 0].item()) == 0.0
        assert float(out.denoised_fp32[7, 1].item()) == 0.0
        assert float(out.loss_weights_fp32[7, 1].item()) == 0.0
        out.denoised_fp32.sum().backward()
        assert x_in.grad is not None
        assert float(x_in.grad[6, 0].item()) == 0.0
        assert float(x_in.grad[7, 1].item()) == 0.0
        assert bool(torch.isfinite(x_in.grad).all().item())


@given(
    outlier_exp=st.integers(min_value=0, max_value=307),
    sub_exp=st.integers(min_value=-320, max_value=-300),
    mant=st.floats(min_value=1.0, max_value=1.99, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from((-1.0, 1.0)),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_hypothesis_pass4_consensus_extreme_exponent_gap_finite_no_warning(
    outlier_exp: int, sub_exp: int, mant: float, sign: float
):
    """Property: cross-modal consensus stays warning-free and excludes the outlier across
    arbitrary subnormal-to-DBL_MAX exponent separations."""
    outlier = math.ldexp(sign * mant, outlier_exp)
    tiny = math.ldexp(1.0, sub_exp)
    if not (math.isfinite(outlier) and math.isfinite(tiny)):
        return
    s = np.array([[[outlier, 0.0, tiny, tiny]]], dtype=np.float64)
    res = causal_cross_modal_consensus_denoise_fp64(s, [17], coherence_gate=True)
    assert np.all(np.isfinite(res.consensus_signal))
    assert float(res.modal_weights[0, 0, 0]) == 0.0


# ---------------------------------------------------------------------------
# 17. Pass-5 Micro-Polish Regressions (#2814 Neon + #2818 Carbon + #2819)
# ---------------------------------------------------------------------------


def test_pass5_inverse_noise_weights_subnormal_and_extreme_rel_var_floor():
    """Close W2F-F4-P2-01: standalone inverse-noise weights (_fp64 & _fp32) stay warning-free
    under -W error and preserve exact relative weighting (never collapsing to uniform [1,1,1,1])
    even for subnormal rel_var_floor in {5e-324, 1e-310, 1e-305} and huge rel_var_floor=1e308."""
    rng = np.random.default_rng(2819)
    close = np.full((25, 4), 100.0, dtype=np.float64)
    close[:, :3] = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=(25, 3)), axis=0))
    parts = [17, 17, 17, 17]

    for rvf in (5e-324, 1e-320, 1e-310, 1e-305, 1e-300, 1e308):
        r64 = causal_inverse_noise_weights_fp64(
            close, parts, rel_var_floor=rvf, w_min=0.2, w_max=3.0
        )
        r32 = causal_inverse_noise_weights_fp32(
            close, parts, rel_var_floor=rvf, w_min=0.2, w_max=3.0
        )
        assert np.all(np.isfinite(r64.weights))
        assert np.all(np.isfinite(r32.weights))
        assert np.allclose(np.sum(r64.weights, axis=1), 4.0, rtol=1e-13, atol=1e-13)
        if rvf <= 1e-300:
            w_last = r64.weights[-1]
            assert math.isclose(float(w_last[3]), 3.0, rel_tol=1e-12, abs_tol=1e-12)
            assert np.allclose(w_last[:3], 1.0 / 3.0, atol=1e-3)
            assert math.isclose(float(r32.weights[-1, 3]), 3.0, rel_tol=1e-5, abs_tol=1e-5)

    # Also confirm extreme rel_var_floor=1.79e308 in cross-modal consensus is warning-free
    rc = causal_cross_modal_consensus_denoise_fp64(
        np.array([[[1.0, 1.1, 0.9, 1.05]]], dtype=np.float64),
        [17],
        rel_var_floor=1.79e308,
    )
    assert np.all(np.isfinite(rc.consensus_signal))


@given(
    rvf_exp=st.integers(min_value=-323, max_value=-295),
    n_moving=st.integers(min_value=2, max_value=5),
    vol=st.floats(min_value=1e-4, max_value=0.05, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_hypothesis_pass5_inverse_noise_subnormal_floor_preserves_zero_var_max_weight(
    rvf_exp: int, n_moving: int, vol: float
):
    """Property: mixing moving assets with a zero-variance/halted asset under subnormal
    rel_var_floor never raises RuntimeWarning and strictly preserves w_max on the zero-var bar."""
    rvf = 5e-324 if rvf_exp <= -323 else float(10.0**rvf_exp)
    n_tot = n_moving + 1
    close = np.full((12, n_tot), 100.0, dtype=np.float64)
    # Deterministic alternating returns on moving assets guarantee strictly positive variance
    steps = np.where((np.arange(12) % 2) == 0, vol, -vol)
    for col in range(n_moving):
        close[:, col] = 100.0 * np.exp(np.cumsum(steps * (1.0 + 0.1 * col)))
    res = causal_inverse_noise_weights_fp64(
        close, [17] * n_tot, window=10, rel_var_floor=rvf, w_min=0.2, w_max=3.0
    )
    w_last = res.weights[-1]
    assert np.all(np.isfinite(w_last))
    assert math.isclose(float(np.sum(w_last)), float(n_tot), rel_tol=1e-12, abs_tol=1e-12)
    # Zero-variance asset strictly reaches the exact KKT upper bound min(w_max, N - w_min*(N-1))!
    expected_top = min(3.0, float(n_tot) - 0.2 * float(n_moving))
    assert math.isclose(float(w_last[-1]), expected_top, rel_tol=1e-12, abs_tol=1e-12)
    assert float(np.max(w_last[:-1])) < 1.0
