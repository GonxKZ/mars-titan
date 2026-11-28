"""Offline unit tests for Master Multimodal Fusion v10 SOTA (Dataset A & Dataset B)."""

from __future__ import annotations

import numpy as np
import pytest

from mars_titan.data.master_multimodal_fusion_v10_sota import (
    causal_cross_sectional_zscore_2d,
    causal_expanding_zscore_1d,
    compute_causal_sector_policy_betas,
    smooth_bound_fp32,
)
from mars_titan.data.multimodal_gap_filler_v8_sota import (
    ALLOWED_MASTER_SCHEMA_VERSIONS,
    MASTER_V10_SCHEMA_VERSION,
)


def test_schema_v10_registered_in_fail_closed_loader() -> None:
    assert MASTER_V10_SCHEMA_VERSION == "master_multimodal_v10_sota_v1"
    assert MASTER_V10_SCHEMA_VERSION in ALLOWED_MASTER_SCHEMA_VERSIONS


def test_smooth_bound_and_causal_zscore_zero_wall_clips_and_strict_causality() -> None:
    x = np.array([1.0, 2.0, 3.0, 1e6, -1e6, np.nan, np.inf], dtype=np.float32)
    y = smooth_bound_fp32(x, limit=8.0)
    assert np.all(np.isfinite(y))
    assert float(np.max(np.abs(y))) <= 8.0

    # Strict causality test: mutating future values at t >= 50 MUST NOT change outputs for t < 50!
    rng = np.random.default_rng(42)
    s1 = rng.normal(0.0, 1.0, size=100)
    s2 = s1.copy()
    s2[50:] += 500.0
    z1 = causal_expanding_zscore_1d(s1, min_obs=10)
    z2 = causal_expanding_zscore_1d(s2, min_obs=10)
    assert np.allclose(z1[:50], z2[:50], atol=0.0, rtol=0.0)


def test_causal_sector_policy_beta_propagation_has_zero_lookahead() -> None:
    rng = np.random.default_rng(7)
    t_len = 160
    pol = rng.normal(0.0, 1.0, size=(t_len, 2))
    # Sector 0 positively sensitive to policy 0; Sector 1 negatively sensitive
    sec_ret = np.zeros((t_len, 2), dtype=np.float64)
    sec_ret[:, 0] = 0.02 * pol[:, 0] + 0.002 * rng.normal(size=t_len)
    sec_ret[:, 1] = -0.02 * pol[:, 0] + 0.002 * rng.normal(size=t_len)

    imp1 = compute_causal_sector_policy_betas(sec_ret, pol, window=60, min_obs=20)
    # Perturb future returns & shocks at t >= 100 -> outputs < 100 must be bit-identical!
    sec_ret2 = sec_ret.copy()
    pol2 = pol.copy()
    sec_ret2[100:] *= -50.0
    pol2[100:] += 99.0
    imp2 = compute_causal_sector_policy_betas(sec_ret2, pol2, window=60, min_obs=20)
    assert np.allclose(imp1[:100], imp2[:100], atol=0.0, rtol=0.0)
    assert np.all(np.isfinite(imp1))
    # Cross-sectional z-score respects unobserved mask strictly
    mat = np.array([[1.0, 2.0, 3.0, 999.0]], dtype=np.float32)
    obs = np.array([[True, True, True, False]])
    cs = causal_cross_sectional_zscore_2d(mat, obs)
    assert float(cs[0, 3]) == pytest.approx(0.0)
    assert float(cs[0, 2]) > 0.0 > float(cs[0, 0])
