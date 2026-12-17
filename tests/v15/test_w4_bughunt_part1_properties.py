"""Deterministic Hypothesis Property Tests for Wave-4 Deep Bug-Hunt Part-1 Closure.

Covers all 14 non-overlapping live-verified bugs from `#2904` (`W4-BUG-01..07`, `09b`, `11b`,
`12`, `13`, `15`, `16`, `17`, `18a`, `18b`):
  - ZERO mocks (`unittest.mock`, `monkeypatch`)
  - Deterministic `@given` with `@settings(derandomize=True, database=None, deadline=None)`
  - Tight literal `match=` on every `pytest.raises(...)`
  - Strict `#1934` IEEE `FP32` runtime enforcement, `0` bare `ast.Assert` in all 12 touched
    production modules, and `0` inner-loop host syncs.
"""

from __future__ import annotations

import ast
import io
import math
import pathlib
import tempfile
import tokenize
from fractions import Fraction

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.calibration import adaptive_conformal_pid as acp
from mars_titan.calibration import pareto_conformal_alignment_v12 as pca
from mars_titan.calibration import venn_abers_ltt as val
from mars_titan.environments.cohorts import FINAL_TEST_START_US
from mars_titan.models.mmarrs.cognitive_core import (
    ContextEngineerGPU,
    TitansCognitiveCore,
)
from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
    DecisionFocusedNetSharpeLoss,
    differentiable_asset_turnover,
    differentiable_factor_neutralize_fp32,
    differentiable_unit_l1_weights,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.models.mmarrs.hypergraph_hrr import HolographicBrain3L
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    AgenticToolConsensusBlock,
    MarsTitanF5ApexAgentic,
    MarsTitanF5Config,
)
from mars_titan.models.mmarrs.multimodal_sota import (
    CrossModalConflictFusion,
    SelfSupervisedMultimodalAlignmentLoss,
)
from mars_titan.models.mmarrs.telemetry import ResearchTelemetryMonitor, TelemetryConfig
from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
from mars_titan.ops.blackwell_fp32_profile import verify_lossless_fp32_parity
from mars_titan.v15.data_pipeline.causal_derived_indices import (
    compute_panel_causal_derived_indices,
)
from mars_titan.v15.tier_b import wave3_mathematical_innovations as w3
from mars_titan.v15.tier_b.wave3_mathematical_innovations import (
    LEGAL_FM8_PARTITION_IDS,
    CHHolonicRealHermitian,
    DualTRIEWoodburyEstimator,
    HSRNorm,
    HWtSSADenoiser,
    KMFPRContractiveLoop,
    MPMuonStep,
    OPTILOTORouter,
    TCLOOGRPOAdvantage,
    _cayley_orthogonal_schulz_fp64,
    _coupled_schulz_inverse_fp64,
    _ImplicitLogMScaleFn,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_FILE = pathlib.Path(__file__).resolve()

TOUCHED_PROD_FILES: tuple[pathlib.Path, ...] = (
    REPO_ROOT / "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py",
    REPO_ROOT / "src/mars_titan/calibration/venn_abers_ltt.py",
    REPO_ROOT / "src/mars_titan/calibration/adaptive_conformal_pid.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/multimodal_sota.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/hypergraph_hrr.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/cognitive_core.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/mars_titan_f5_apex_agentic.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/dfl_net_sharpe_loss_v12_7.py",
    REPO_ROOT / "src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
    REPO_ROOT / "src/mars_titan/calibration/pareto_conformal_alignment_v12.py",
    REPO_ROOT / "src/mars_titan/ops/blackwell_fp32_profile.py",
    REPO_ROOT / "src/mars_titan/models/mmarrs/telemetry.py",
)


class _ZeroHostSyncDispatchGuard(TorchDispatchMode):
    """Fail-closed live PyTorch dispatch guard for host-sync ops."""

    def __init__(self) -> None:
        super().__init__()
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if any(tok in name for tok in ("_local_scalar_dense", "aten.nonzero")):
            self.hits.append(name)
        return func(*args, **kwargs)


def _enforce_ieee() -> None:
    enforce_strict_ieee_fp32_knobs()
    torch.set_default_dtype(torch.float32)


# ---------------------------------------------------------------------------
# 1. W4-BUG-01 (P0): MPMuonStep.soft_polar_filter & compute_update
# ---------------------------------------------------------------------------


@given(
    scale=st.sampled_from([0.0, 1e-30, 1e-15, 1e-10, 1e-6, 1.0, 1e6]),
    c_mp=st.sampled_from([0.0, 0.25, 0.5, 1.0]),
    m=st.integers(min_value=2, max_value=8),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=50)
def test_w4_bug01_mpmuon_soft_polar_and_compute_update_finite_all_scales(
    scale: float, c_mp: float, m: int
) -> None:
    _enforce_ieee()
    step = MPMuonStep(d_model=m, beta=0.95, c_mp=c_mp, ns_iters=5)
    g = torch.eye(m, dtype=torch.float32) * scale
    dw, new_m, v_next = step.compute_update(g, prev_momentum=torch.zeros_like(g))
    assert torch.isfinite(dw).all()
    assert torch.isfinite(new_m).all()
    assert torch.isfinite(v_next).all()
    if scale == 0.0:
        assert torch.equal(dw, torch.zeros_like(dw))
    else:
        assert float(torch.linalg.matrix_norm(dw.to(torch.float64), ord=2).item()) <= 4.0 + 1e-4

    # Direct FP64 soft_polar_filter with theta=0.0 must never explode to NaN
    p64 = step.soft_polar_filter(torch.eye(m, dtype=torch.float64) * scale, theta=0.0)
    assert torch.isfinite(p64).all()
    assert float(torch.linalg.matrix_norm(p64, ord=2).item()) <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# 2. W4-BUG-02 (P0): DualTRIEWoodburyEstimator FM-8 Elliptical Invariance
# ---------------------------------------------------------------------------


@given(
    xi=st.floats(min_value=1e2, max_value=1e8, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_w4_bug02_dual_trie_fm8_elliptical_invariance_parity_and_1e160(
    xi: float, seed: int
) -> None:
    _enforce_ieee()
    est = DualTRIEWoodburyEstimator(d_model=6, tyler_iters=5, schulz_iters=14)
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((6, 8), generator=gen, dtype=torch.float64)
    pids = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35], dtype=torch.int64)

    z_shock = z.clone()
    z_shock[0, :] *= xi

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        _, out_base = est.estimate_tyler_scatter(z, fm8_partition_ids=pids)
        _, out_shock = est.estimate_tyler_scatter(z_shock, fm8_partition_ids=pids)
        _, out_huge = est.estimate_tyler_scatter(z * 1e160, fm8_partition_ids=pids)

    # 1. Exact elliptical invariance on unshocked rows (curing 2.18e10x blowup)
    assert torch.isfinite(out_shock).all()
    torch.testing.assert_close(out_shock[1:], out_base[1:], atol=1e-11, rtol=1e-11)

    # 2. Zero FP64 overflow at 1e160
    assert torch.isfinite(out_huge).all()

    # 3. Cross-bucket extreme scale isolation: bucket 35 * 1e160 has 0.000e+00 bleed to bucket 17
    z_cross = z.clone()
    z_cross[:, 4:] *= 1e160
    _, out_cross = est.estimate_tyler_scatter(z_cross, fm8_partition_ids=pids)
    assert torch.isfinite(out_cross).all()
    assert torch.equal(out_cross[:, :4], out_base[:, :4])

    # 4. Exact single-bucket parity vs non-FM-8 (Sigma_dual @ Z^T)^T
    z_b17 = z[:, :4]
    _, sigma_ref = est.estimate_tyler_scatter(z_b17, fm8_partition_ids=None)
    z_filt_ref = (sigma_ref @ z_b17.T).T
    torch.testing.assert_close(out_base[:, :4], z_filt_ref, atol=1e-11, rtol=1e-11)


# ---------------------------------------------------------------------------
# 3. W4-BUG-03 (P0): VennAbersCalibrator & SessionLTTGate
# ---------------------------------------------------------------------------


@given(
    n=st.integers(min_value=12, max_value=80),
    w_exp=st.integers(min_value=-200, max_value=200),
    age_ratio=st.floats(min_value=1080.0, max_value=2000.0, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_w4_bug03_venn_abers_nan_parity_decay_effective_n_and_ltt_all_nan(
    n: int, w_exp: int, age_ratio: float
) -> None:
    s = np.linspace(-2.0, 2.0, n, dtype=np.float64)
    y = (s > 0.0).astype(np.float64)

    # 1. Scale-invariant effective_n up to 1e+-200
    va_scaled = val.VennAbersCalibrator.fit(s, y, weights=np.full(n, 10.0**w_exp, dtype=np.float64))
    assert math.isfinite(va_scaled.effective_n)
    assert abs(va_scaled.effective_n - float(n)) < 1e-9

    # 2. NaN/+inf/-inf scores fail closed as NaN (matching C++ pareto_aligner_omp.cpp:3122)
    va = val.VennAbersCalibrator.fit(s, y)
    probe = np.array([np.nan, np.inf, -np.inf, -1.5, 0.0, 1.5], dtype=np.float64)
    out = va.predict(probe)
    for k in ("p0", "p1", "p_minimax", "uncertainty"):
        assert np.isnan(out[k][:3]).all(), f"{k} leaked non-NaN on non-finite input: {out[k][:3]}"
        assert np.isfinite(out[k][3:]).all()

    # Verify native C++ parity if native module is compiled
    from mars_titan.calibration._pareto_native import venn_abers_predict_minimax_native

    cpp_p = venn_abers_predict_minimax_native(
        unique_x=va.unique_x,
        gap_p0=va.gap_p0,
        gap_p1=va.gap_p1,
        tie_p0=va.tie_p0,
        tie_p1=va.tie_p1,
        scores=probe,
    )
    if cpp_p is not None:
        assert np.isnan(cpp_p[:3]).all()
        np.testing.assert_allclose(out["p_minimax"][3:], cpp_p[3:], atol=1e-12, rtol=1e-12)

    # 3. fit_with_decay must survive extreme age/half_life >= 1075 without underflow ValueError
    half_life = 10.0
    sessions = np.linspace(0.0, age_ratio * half_life, n, dtype=np.float64)
    va_dec = val.VennAbersCalibrator.fit_with_decay(
        s, y, session_order=sessions, half_life=half_life
    )
    p_dec = va_dec.predict(np.array([0.0], dtype=np.float64))["p_minimax"]
    assert np.isfinite(p_dec).all()

    # 4. SessionLTTGate.fit on all-NaN inputs must fail closed (chosen_threshold=None)
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    gate = val.SessionLTTGate.fit(nan_arr, nan_arr, target_reliability=0.90, delta=0.05)
    assert gate.chosen_threshold is None
    ev = gate.evaluate(nan_arr, nan_arr)
    assert ev["coverage"] == 0.0 and ev["active_sessions"] == 0


# ---------------------------------------------------------------------------
# 4. W4-BUG-04 (P1): _coupled_schulz_inverse_fp64 & _cayley_orthogonal_schulz_fp64
# ---------------------------------------------------------------------------


@given(
    d=st.sampled_from([16, 64, 256, 512]),
    scale=st.floats(min_value=0.05, max_value=0.15, allow_nan=False, allow_infinity=False),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_w4_bug04_schulz_inverse_and_cayley_width_invariant_d256_512(d: int, scale: float) -> None:
    _enforce_ieee()
    eye = torch.eye(d, dtype=torch.float64)
    gen = torch.Generator().manual_seed(d + 7)
    raw = torch.randn((d, d), generator=gen, dtype=torch.float64) * scale
    skew = 0.5 * (raw - raw.T)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        inv_eye = _coupled_schulz_inverse_fp64(eye, n_iters=10)
        q_mat = _cayley_orthogonal_schulz_fp64(skew, n_iters=12)

    assert float((inv_eye - eye).abs().max().item()) < 1e-12
    ortho_err = float(torch.linalg.matrix_norm(q_mat.T @ q_mat - eye, ord=2).item())
    assert ortho_err < 1e-6, f"Cayley({d}x{d}, scale={scale:.3f}) ortho_err={ortho_err:.3e}"


# ---------------------------------------------------------------------------
# 5. W4-BUG-05 (P1): Wave-3 PAD=-1 NaN Backward Gradient Poisoning
# ---------------------------------------------------------------------------


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=18)
def test_w4_bug05_wave3_pad_backward_zero_grad_poison(bad_val: float, seed: int) -> None:
    _enforce_ieee()
    pids = torch.tensor([17, 17, 35, -1], dtype=torch.int64)
    specs: list[tuple[torch.nn.Module, bool]] = [
        (KMFPRContractiveLoop(16, n_steps=2), False),
        (OPTILOTORouter(16, n_tools=4), True),
        (TCLOOGRPOAdvantage(16), False),
    ]
    for mod, need_tools in specs:
        gen = torch.Generator().manual_seed(seed)
        x_clean = torch.randn((4, 16), generator=gen, dtype=torch.float32)
        x_clean[3] = 0.0
        x_bad = x_clean.clone()
        x_bad[3] = bad_val
        x_bad.requires_grad_(True)

        kw_bad: dict[str, torch.Tensor] = {}
        kw_clean: dict[str, torch.Tensor] = {}
        if need_tools:
            t_clean = torch.randn((4, 4, 16), generator=gen, dtype=torch.float32)
            t_clean[3] = 0.0
            t_bad = t_clean.clone()
            t_bad[3] = bad_val
            kw_bad["tool_outputs"] = t_bad
            kw_clean["tool_outputs"] = t_clean

        mod.zero_grad(set_to_none=True)
        y_clean = mod(x_clean, fm8_partition_ids=pids, **kw_clean)
        y_clean.sum().backward()
        ref_grads = {n: p.grad.clone() for n, p in mod.named_parameters() if p.grad is not None}

        mod.zero_grad(set_to_none=True)
        y_bad = mod(x_bad, fm8_partition_ids=pids, **kw_bad)
        assert torch.isfinite(y_bad).all()
        assert torch.equal(y_bad[3], torch.zeros_like(y_bad[3]))
        y_bad.sum().backward()

        assert x_bad.grad is not None and torch.isfinite(x_bad.grad[:3]).all()
        for n, p in mod.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN/Inf grad on {type(mod).__name__}.{n}"
                if n in ref_grads:
                    torch.testing.assert_close(p.grad, ref_grads[n], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 6. W4-BUG-06 (P1): HWtSSADenoiser & HSRNorm Mask Isolation
# ---------------------------------------------------------------------------


@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e35]),
    seed=st.integers(min_value=0, max_value=5_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=16)
def test_w4_bug06_hwtssa_and_hsrnorm_mask_isolation(bad_val: float, seed: int) -> None:
    _enforce_ieee()
    gen = torch.Generator().manual_seed(seed)

    # 1. HWtSSADenoiser with BOTH fm8_partition_ids (-1 PAD) AND era_tags (all +1)
    den = HWtSSADenoiser(d_model=8, weiszfeld_iters=3)
    x_d = torch.randn((4, 8), generator=gen, dtype=torch.float32)
    x_d[3] = bad_val
    pids = torch.tensor([17, 17, 35, -1], dtype=torch.int64)
    era_all_fresh = torch.ones((4, 8), dtype=torch.int8)
    out_d = den(x_d, fm8_partition_ids=pids, era_tags=era_all_fresh)
    assert torch.isfinite(out_d).all()
    assert torch.equal(out_d[3], torch.zeros_like(out_d[3]))
    out_d.sum().backward()
    for n, p in den.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"HWtSSADenoiser NaN/Inf grad on {n}"

    # 2. HSRNorm(block_size=2) with per-block era_tags (*lead, n_blocks)
    hsr = HSRNorm(d_model=8, block_size=2)
    x_h = torch.randn((2, 8), generator=gen, dtype=torch.float32)
    x_h[0, 0:2] = bad_val
    era_blk = torch.tensor([[-1, 1, 0, 1], [1, 1, 1, 1]], dtype=torch.int8)
    out_h = hsr(x_h, era_tags=era_blk)
    assert torch.isfinite(out_h).all()
    assert torch.equal(out_h[0, 0:2], torch.zeros_like(out_h[0, 0:2]))
    out_h.sum().backward()
    for n, p in hsr.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"HSRNorm NaN/Inf grad on {n}"


# ---------------------------------------------------------------------------
# 7. W4-BUG-07 (P1): NormalizedConformalPID Median, NaN, Atomicity & Ceil
# ---------------------------------------------------------------------------


@given(
    med=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    wings=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    num_pct=st.sampled_from([55, 70, 80, 85, 90, 95]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_w4_bug07_adaptive_conformal_pid_median_nan_atomicity_and_exact_ceil(
    med: float, wings: list[float], num_pct: int
) -> None:
    # 1. Exact median preservation under arbitrary skewed wing crossings
    row = np.array([[wings[0], wings[1], med, wings[2], wings[3]]], dtype=np.float64)
    out = acp._enforce_monotone_quantiles(row)
    assert out[0, 2] == med
    assert np.all(np.diff(out[0]) >= 0.0)

    # 2. Exact rational finite-sample quantile ceil (no IEEE-754 overshoot on 100 * 0.55)
    nominal = num_pct / 100.0
    scores = np.arange(1.0, 100.0, dtype=np.float64)  # n = 99, n+1 = 100
    expected_rank = math.ceil(100 * Fraction(num_pct, 100))
    got = acp._finite_sample_quantile(scores, nominal)
    assert got == float(expected_rank)

    # 3. _canonical_json rejects NaN
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        acp._canonical_json({"q": float("nan")})

    # 4. emit_cohort rejects NaN target/quantiles AND is atomic on invalid matures_at
    raw_q = np.array([[-0.20, -0.10, 0.00, 0.10, 0.20]], dtype=np.float64)
    ctrl = acp.NormalizedConformalPID.start(
        np.zeros(20, dtype=np.float64),
        np.tile(raw_q, (20, 1)),
        np.array(["US"] * 20),
        kp=0.05,
        ki=0.02,
        kd=0.05,
    )
    ctrl.emit_cohort(raw_q, "US", 10, target=np.array([0.0]), matures_at=15)
    sha_before = ctrl.state_sha256()
    em_before = ctrl.emissions_count
    up_before = ctrl.updates_count
    lt_before = dict(ctrl.last_time_by_group)
    pend_before = len(ctrl.pending)

    # Invalid matures_at <= prediction_at must leave state 100% atomic (zero mutations!)
    with pytest.raises(ValueError, match="matures_at debe ser estrictamente posterior"):
        ctrl.emit_cohort(raw_q, "US", 20, target=np.array([0.0]), matures_at=19)
    assert ctrl.state_sha256() == sha_before
    assert ctrl.emissions_count == em_before
    assert ctrl.updates_count == up_before
    assert ctrl.last_time_by_group == lt_before
    assert len(ctrl.pending) == pend_before

    # Invalid matures_at >= FINAL_TEST_START_US must also be 100% atomic
    with pytest.raises(ValueError, match="Violación del sello de 2024 en matures_at"):
        ctrl.emit_cohort(raw_q, "US", 20, target=np.array([0.0]), matures_at=FINAL_TEST_START_US)
    assert ctrl.state_sha256() == sha_before

    # NaN target must be rejected atomically and NEVER poison current_q()
    with pytest.raises(ValueError, match="target debe contener solo valores finitos"):
        ctrl.emit_cohort(raw_q, "US", 20, target=np.array([np.nan]), matures_at=25)
    assert ctrl.state_sha256() == sha_before
    assert math.isfinite(ctrl.current_q("US", 0)) and math.isfinite(ctrl.current_q("US", 1))

    # NaN quantiles must be rejected atomically
    bad_q = raw_q.copy()
    bad_q[0, 0] = np.nan
    with pytest.raises(ValueError, match="quantiles debe contener solo valores finitos"):
        ctrl.emit_cohort(bad_q, "US", 20, target=np.array([0.0]), matures_at=25)
    assert ctrl.state_sha256() == sha_before


# ---------------------------------------------------------------------------
# 8. W4-BUG-09b (P1): EraTag.STALE_PIT == 0 Preservation Across 3 mmarrs Modules
# ---------------------------------------------------------------------------


@given(seed=st.integers(min_value=0, max_value=5_000))
@settings(derandomize=True, database=None, deadline=None, max_examples=15)
def test_w4_bug09b_stale_pit_zero_distinct_from_era_absent_preserving_legacy_binary(
    seed: int,
) -> None:
    _enforce_ieee()
    torch.manual_seed(seed)
    tokens = torch.randn((3, 5, 16), dtype=torch.float32)
    phys = torch.randn((3, 16), dtype=torch.float32)
    ctx = torch.randn((3, 8), dtype=torch.float32)

    # Signed int8 tri-state: -1=ERA_ABSENT, 0=STALE_PIT (ACTIVE!), +1=FRESH (ACTIVE!)
    m_tri = torch.tensor([[-1, 0, 1, 1, 1], [1, 0, 1, -1, 1], [1, 1, 0, 1, -1]], dtype=torch.int8)
    m_abs = torch.where(m_tri == 0, torch.full_like(m_tri, -1), m_tri)

    # NaN injected strictly into ERA_ABSENT (-1) slots must stay 100% isolated
    tok_nan_abs = tokens.clone()
    tok_nan_abs[m_tri == -1] = float("nan")

    # Legacy binary float32 {0.0, 1.0} with NaN in 0.0 slots must stay 100% isolated
    m_bin_f = torch.tensor(
        [[0.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0, 0.0]],
        dtype=torch.float32,
    )
    tok_nan_bin = tokens.clone()
    tok_nan_bin[m_bin_f < 0.5] = float("nan")

    cmf = CrossModalConflictFusion(16, n_modalities=5, n_heads=2).eval()
    ssl = SelfSupervisedMultimodalAlignmentLoss(16, n_modalities=5, n_heads=2).eval()
    hb = HolographicBrain3L(16, n_modalities=5).eval()
    ce = ContextEngineerGPU(16, context_dim=8, n_modalities=5, n_notes=4).eval()
    cog = TitansCognitiveCore(
        hidden_dim=16,
        context_dim=8,
        n_modalities=5,
        thinking_steps=2,
        use_context_engineer=True,
        toolbox_version="v2_10tools",
    ).eval()

    with torch.no_grad():
        # CrossModalConflictFusion
        c_tri, _, _ = cmf(tokens, m_tri, phys)
        c_abs, _, _ = cmf(tokens, m_abs, phys)
        c_nan, _, _ = cmf(tok_nan_abs, m_tri, phys)
        c_bin, _, _ = cmf(tok_nan_bin, m_bin_f, phys)
        assert float((c_tri - c_abs).abs().max().item()) > 1e-6
        assert torch.equal(c_nan, c_tri) and torch.isfinite(c_bin).all()

        # SelfSupervisedMultimodalAlignmentLoss
        s_tri = ssl(tokens, m_tri, phys)["reconstruction"]
        s_abs = ssl(tokens, m_abs, phys)["reconstruction"]
        s_nan = ssl(tok_nan_abs, m_tri, phys)["reconstruction"]
        s_bin = ssl(tok_nan_bin, m_bin_f, phys)["reconstruction"]
        assert abs(float(s_tri.item()) - float(s_abs.item())) > 1e-6
        assert torch.equal(s_nan, s_tri) and torch.isfinite(s_bin)

        # HolographicBrain3L
        h_tri, _ = hb(tokens, m_tri)
        h_abs, _ = hb(tokens, m_abs)
        h_nan, _ = hb(tok_nan_abs, m_tri)
        h_bin, _ = hb(tok_nan_bin, m_bin_f)
        assert float((h_tri - h_abs).abs().max().item()) > 1e-6
        assert torch.equal(h_nan, h_tri) and torch.isfinite(h_bin).all()

        # ContextEngineerGPU
        e_tri, _, _, _ = ce(tokens, m_tri, phys, ctx)
        e_abs, _, _, _ = ce(tokens, m_abs, phys, ctx)
        e_nan, _, _, _ = ce(tok_nan_abs, m_tri, phys, ctx)
        e_bin, _, _, _ = ce(tok_nan_bin, m_bin_f, phys, ctx)
        assert float((e_tri - e_abs).abs().max().item()) > 1e-6
        assert torch.equal(e_nan, e_tri) and torch.isfinite(e_bin).all()

        # TitansCognitiveCore (both forward and tool_suite prepare_modality_cache)
        k_tri, _, _ = cog(None, ctx, mod_tokens=tokens, modality_mask=m_tri, physics_emb=phys)
        k_abs, _, _ = cog(None, ctx, mod_tokens=tokens, modality_mask=m_abs, physics_emb=phys)
        k_nan, _, _ = cog(None, ctx, mod_tokens=tok_nan_abs, modality_mask=m_tri, physics_emb=phys)
        k_bin, _, _ = cog(
            None, ctx, mod_tokens=tok_nan_bin, modality_mask=m_bin_f, physics_emb=phys
        )
        assert float((k_tri - k_abs).abs().max().item()) > 1e-6
        assert torch.equal(k_nan, k_tri) and torch.isfinite(k_bin).all()

        mc_tri = cog.toolbox.prepare_modality_cache(tokens, m_tri)
        mc_abs = cog.toolbox.prepare_modality_cache(tokens, m_abs)
        mc_bin = cog.toolbox.prepare_modality_cache(tok_nan_bin, m_bin_f)
        assert float((mc_tri["coverage_ratio"] - mc_abs["coverage_ratio"]).abs().max().item()) > 0.1
        assert torch.isfinite(mc_bin["overall_conflict"]).all()


# ---------------------------------------------------------------------------
# 9. W4-BUG-11b (P1): MarsTitanF5ApexAgentic Zero FM-8 Bleed & Pure eval()
# ---------------------------------------------------------------------------


@given(
    perturb=st.floats(min_value=10.0, max_value=1e3, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=2_000),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_w4_bug11b_f5_apex_agentic_zero_fm8_bleed_and_pure_eval(perturb: float, seed: int) -> None:
    _enforce_ieee()
    torch.manual_seed(seed)
    n_assets = 6
    cfg = MarsTitanF5Config(
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=5,
        hidden_dim=16,
        n_heads=2,
        n_landmarks=4,
        tabm_k=4,
        num_experts=4,
        expert_top_k=2,
        horizons=(1, 2, 5),
        max_loops=2,
        use_fused_blackwell_kernels=False,
    )
    m5 = MarsTitanF5ApexAgentic(cfg).eval()
    pids = torch.tensor([17, 17, 17, 35, 35, -1], dtype=torch.int64)
    b1: dict[str, torch.Tensor] = dict(
        prices=torch.randn((n_assets, 8)),
        fundamentals=torch.randn((n_assets, 4)),
        macro=torch.randn((n_assets, 4)),
        news=torch.randn((n_assets, 4)),
        charts=torch.randn((n_assets, 4)),
        physics=torch.randn((n_assets, 4)),
        context=torch.randn((n_assets, 8)),
        high_snr_context=torch.randn((n_assets, 8)),
        exposures=torch.randn((n_assets, 4)),
        rmt_loadings=torch.randn((n_assets, 5)),
        modality_mask=torch.ones((n_assets, 5)),
        asset_ids=torch.arange(n_assets, dtype=torch.int64),
        fm8_partition_ids=pids,
    )
    b2 = {k: v.clone() for k, v in b1.items()}
    b2["context"][3:6] += perturb
    b2["high_snr_context"][3:6] += perturb
    b2["prices"][3:6] += perturb
    b2["exposures"][3:6] += perturb

    buf_before = {k: v.clone() for k, v in m5.named_buffers()}
    with torch.no_grad(), _ZeroHostSyncDispatchGuard() as guard:
        o1 = m5(b1)
        o2 = m5(b2)

    assert guard.hits == [], f"Host syncs detected in F5 FM-8 forward: {guard.hits}"

    # 1. eval() MUST mutate 0 persistent buffers (including all 6 t3_turbulence buffers)
    mutated = [k for k, v in m5.named_buffers() if not torch.equal(v, buf_before[k])]
    assert mutated == [], f"eval() mutated persistent buffers: {mutated}"

    # 2. Exact 0.000e+00 cross-bucket FM-8 bleed (bucket 35 & PAD -> bucket 17)
    assert float((o1["alpha"][:3] - o2["alpha"][:3]).abs().max().item()) == 0.0
    assert float((o1["final_hidden"][:3] - o2["final_hidden"][:3]).abs().max().item()) == 0.0
    # 3. PAD=-1 row neutralized to exact 0.0
    assert float(o1["alpha"][5].abs().max().item()) == 0.0
    assert torch.isfinite(o1["alpha"]).all() and torch.isfinite(o2["alpha"]).all()

    # 4. Standalone AgenticToolConsensusBlock pure eval() + exact 0.000e+00 FM-8 isolation
    ag = AgenticToolConsensusBlock(hidden_dim=16, context_dim=8, n_horizons=3).eval()
    ag_buf0 = {k: v.clone() for k, v in ag.named_buffers()}
    hc1 = torch.randn((n_assets, 16))
    hc2 = hc1.clone()
    hc2[3:6] += perturb
    la1 = torch.randn((n_assets, 2))
    la2 = la1.clone()
    la2[3:6] += perturb
    vp = torch.full((n_assets, 3), 0.02)
    ep = torch.full((n_assets, 3), 0.01)
    with torch.no_grad(), _ZeroHostSyncDispatchGuard() as ag_guard:
        ao1 = ag(
            h_core=hc1,
            loop_alphas=la1,
            vol_pred=vp,
            epist_err=ep,
            ctx=b1["context"],
            w_prev=None,
            adv_usd=None,
            mod_mask=b1["modality_mask"],
            mod_age=None,
            fm8_partition_ids=pids,
        )
        ao2 = ag(
            h_core=hc2,
            loop_alphas=la2,
            vol_pred=vp,
            epist_err=ep,
            ctx=b2["context"],
            w_prev=None,
            adv_usd=None,
            mod_mask=b2["modality_mask"],
            mod_age=None,
            fm8_partition_ids=pids,
        )
    assert ag_guard.hits == []
    assert [k for k, v in ag.named_buffers() if not torch.equal(v, ag_buf0[k])] == []
    assert float((ao1["delta_alpha"][:3] - ao2["delta_alpha"][:3]).abs().max().item()) == 0.0
    assert float(ao1["delta_alpha"][5].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 10. W4-BUG-12 (P1): dfl_net_sharpe_loss_v12_7.py
# ---------------------------------------------------------------------------


@given(
    exp_scale=st.sampled_from([1e-12, 1.0, 1e10, 1e20, 1e30]),
    big_val=st.sampled_from([1e10, 1e20, 2e38]),
    bad_dtype=st.sampled_from([torch.bfloat16, torch.float16, torch.complex64]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=25)
def test_w4_bug12_dfl_net_sharpe_empty_turnover_scale_neutralize_unit_l1_and_1934(
    exp_scale: float, big_val: float, bad_dtype: torch.dtype
) -> None:
    _enforce_ieee()

    # 1. Empty current session turnover returns exact exited weight sum (no IndexError)
    w_prev = torch.tensor([0.5, -0.5], dtype=torch.float32)
    aid_prev = torch.tensor([10, 20], dtype=torch.int64)
    to_empty = differentiable_asset_turnover(
        torch.empty(0, dtype=torch.float32),
        torch.empty(0, dtype=torch.int64),
        w_prev,
        aid_prev,
    )
    assert torch.isfinite(to_empty) and abs(float(to_empty.item()) - 1.0) < 1e-6

    # 2. Scale-invariant factor neutralization (fixed & requires_grad, unmasked & masked)
    a = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.2, -0.2, 0.8, -0.8], dtype=torch.float32)
    exp = a.unsqueeze(-1) * exp_scale
    out_fixed = differentiable_factor_neutralize_fp32(a, exp, ridge_lambda=1e-4)
    assert torch.isfinite(out_fixed).all() and float(out_fixed.abs().max().item()) < 1e-3

    exp_g = exp.clone().requires_grad_(True)
    a_g = a.clone().requires_grad_(True)
    out_grad = differentiable_factor_neutralize_fp32(a_g, exp_g, ridge_lambda=1e-4)
    assert torch.isfinite(out_grad).all() and float(out_grad.abs().max().item()) < 1e-3
    out_grad.square().sum().backward()
    assert a_g.grad is not None and torch.isfinite(a_g.grad).all()
    assert exp_g.grad is not None and torch.isfinite(exp_g.grad).all()

    mask_all = torch.ones(8, dtype=torch.bool)
    out_masked = differentiable_factor_neutralize_fp32(a, exp, ridge_lambda=1e-4, mask=mask_all)
    assert torch.isfinite(out_masked).all() and float(out_masked.abs().max().item()) < 1e-3

    # 3. Overflow-proof differentiable_unit_l1_weights up to [2e38, -2e38]
    v_big = torch.tensor([big_val, -big_val], dtype=torch.float32, requires_grad=True)
    w_big = differentiable_unit_l1_weights(v_big)
    torch.testing.assert_close(
        w_big, torch.tensor([0.5, -0.5], dtype=torch.float32), atol=1e-5, rtol=1e-5
    )
    w_big[0].backward()
    assert v_big.grad is not None and torch.isfinite(v_big.grad).all()

    # 4. #1934 strict FP32 enforcement rejects bfloat16/float16/complex*
    bad_t = torch.tensor([1.0, -1.0], dtype=torch.float32).to(dtype=bad_dtype)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        differentiable_unit_l1_weights(bad_t)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        differentiable_factor_neutralize_fp32(bad_t, None)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        differentiable_asset_turnover(bad_t, torch.tensor([1, 2], dtype=torch.int64), None, None)
    dfl = DecisionFocusedNetSharpeLoss()
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        dfl.forward_window(
            [bad_t, bad_t],
            [torch.zeros(2), torch.zeros(2)],
            [torch.tensor([1, 2]), torch.tensor([1, 2])],
            [None, None],
        )


# ---------------------------------------------------------------------------
# 11. W4-BUG-13 (P1): Corwin-Schultz Overflow & 21-Day Ring Recovery
# ---------------------------------------------------------------------------


@given(spike_t=st.integers(min_value=1, max_value=5))
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_w4_bug13_corwin_schultz_overflow_and_21d_ring_recovery(spike_t: int) -> None:
    def _run_panel(root: pathlib.Path, *, inject_bad_bar: bool) -> np.ndarray:
        t_len, n_assets = 60, 8
        close = np.full((t_len, n_assets), 100.0, dtype=np.float64) * (
            1.0005 ** np.arange(t_len, dtype=np.float64)[:, None]
        )
        high = close * 1.02
        low = close * 0.98
        if inject_bad_bar:
            high[spike_t, :] = 1e300
            low[spike_t, :] = 1e-300
        arrays = {
            "session_epochs": np.arange(18000, 18000 + t_len, dtype=np.int64),
            "close_adj": close,
            "open_adj": close,
            "high_adj": high,
            "low_adj": low,
            "traded_mask": np.ones((t_len, n_assets), dtype=bool),
            "dollar_vol_raw": np.full((t_len, n_assets), 1e7, dtype=np.float64),
            "adv_usd": np.full((t_len, n_assets), 1e7, dtype=np.float64),
        }
        for name, arr in arrays.items():
            np.save(root / f"{name}.npy", arr)
        df_out, _ = compute_panel_causal_derived_indices(root, "US")
        return df_out["mkt_cs_spread_median"].to_numpy(dtype=np.float64)

    with tempfile.TemporaryDirectory(prefix="w4_bug13_") as td:
        p_bad = pathlib.Path(td) / "bad"
        p_ok = pathlib.Path(td) / "ok"
        p_bad.mkdir()
        p_ok.mkdir()
        cs_bad = _run_panel(p_bad, inject_bad_bar=True)
        cs_ok = _run_panel(p_ok, inject_bad_bar=False)

    # Post-exit window (after spike_t + 22d ring eviction) must be 100% finite & match clean!
    post_slice = slice(spike_t + 25, None)
    assert np.isfinite(cs_bad[post_slice]).all()
    np.testing.assert_allclose(cs_bad[post_slice], cs_ok[post_slice], atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 12. W4-BUG-15 (P2): _ImplicitLogMScaleFn.backward Exact Even Symmetry
# ---------------------------------------------------------------------------


@given(gap=st.floats(min_value=1.0, max_value=300.0, allow_nan=False, allow_infinity=False))
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_w4_bug15_implicit_log_mscale_grad_exact_even_symmetry(gap: float) -> None:
    _enforce_ieee()
    ell = torch.tensor([[-gap, -gap, gap, gap]], dtype=torch.float64, requires_grad=True)
    weights = torch.ones((1, 4), dtype=torch.bool)
    t_star = _ImplicitLogMScaleFn.apply(ell, weights, 30)
    t_star.sum().backward()
    assert ell.grad is not None and torch.isfinite(ell.grad).all()
    torch.testing.assert_close(
        ell.grad[0], torch.full((4,), 0.25, dtype=torch.float64), atol=1e-12, rtol=1e-12
    )


# ---------------------------------------------------------------------------
# 13. W4-BUG-16 (P2): _chen_oas_and_cc_covariance Zero-Var & 1e160 Overflow
# ---------------------------------------------------------------------------


@given(scale=st.sampled_from([1e-100, 1.0, 1e100, 1e160]))
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_w4_bug16_chen_oas_cc_zero_var_unbiased_and_1e160_finite(scale: float) -> None:
    z1 = np.array([1.0, -1.0] * 25, dtype=np.float64)
    z2 = np.array([1.0, 1.0, -1.0, -1.0] * 12 + [1.0, 1.0], dtype=np.float64)
    z1 -= z1.mean()
    z2 -= z2.mean()
    z2 -= (np.dot(z1, z2) / np.dot(z1, z1)) * z1
    mat = np.column_stack([np.ones(50, dtype=np.float64), z1, z2]) * scale
    cov, rho = pca._chen_oas_and_cc_covariance(mat)
    assert np.isfinite(cov).all() and math.isfinite(rho)
    if scale <= 1e100:
        assert abs(float(cov[1, 2])) <= 1e-12 * (scale * scale)
    else:
        assert abs(float(cov[1, 2])) <= 1e-12 * max(float(cov[1, 1]), float(cov[2, 2]))

    # Random full-rank 1e160 returns must remain strictly finite SPD
    rng = np.random.default_rng(0)
    cov_big, rho_big = pca._chen_oas_and_cc_covariance(rng.standard_normal((50, 3)) * scale)
    assert np.isfinite(cov_big).all() and math.isfinite(rho_big)
    np.testing.assert_allclose(cov_big, cov_big.T, atol=0.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# 14. W4-BUG-17 (P2): verify_lossless_fp32_parity Scale Invariance & Zero Sync
# ---------------------------------------------------------------------------


@given(exp=st.integers(min_value=-30, max_value=35))
@settings(derandomize=True, database=None, deadline=None, max_examples=30)
def test_w4_bug17_verify_lossless_fp32_parity_scale_invariant_zero_sync(exp: int) -> None:
    _enforce_ieee()
    s = 10.0**exp
    a = torch.tensor([s, -s], dtype=torch.float32)
    b = torch.tensor([2.0 * s, -2.0 * s], dtype=torch.float32)
    if torch.isfinite(a).all() and torch.isfinite(b).all():
        with _ZeroHostSyncDispatchGuard() as guard:
            rep = verify_lossless_fp32_parity(a, b)
        assert guard.hits == []
        assert torch.isfinite(rep["rel_l2_err"])
        assert abs(float(rep["rel_l2_err"].item()) - 1.0) < 1e-4

    # Exact repro: [1e20, -1e20] vs [1e20 + 1e14, -1e20] must NOT return false 0.0!
    a20 = torch.tensor([1e20, -1e20], dtype=torch.float32)
    b20 = torch.tensor([1e20 + 1e14, -1e20], dtype=torch.float32)
    with _ZeroHostSyncDispatchGuard() as guard2:
        rep20 = verify_lossless_fp32_parity(a20, b20)
    assert guard2.hits == []
    expected_rel = float(
        torch.linalg.vector_norm(a20.double() - b20.double())
        / torch.linalg.vector_norm(a20.double())
    )
    assert abs(float(rep20["rel_l2_err"].item()) - expected_rel) < 1e-3 * expected_rel + 1e-10


# ---------------------------------------------------------------------------
# 15. W4-BUG-18 (P2): telemetry.py Variance Cancellation & CHHolonic Chimera Buckets
# ---------------------------------------------------------------------------


@given(
    offset=st.floats(min_value=1e2, max_value=1e5, allow_nan=False, allow_infinity=False),
    eps=st.floats(min_value=1e-3, max_value=1e-1, allow_nan=False, allow_infinity=False),
    bad_bid=st.sampled_from([0, 1, 16, 19, 33, 127]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=20)
def test_w4_bug18_telemetry_std_shift_invariant_and_chholonic_rejects_chimera(
    offset: float, eps: float, bad_bid: int
) -> None:
    _enforce_ieee()
    lin = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        lin.weight.copy_(
            torch.tensor([offset + eps, offset - eps] * 8, dtype=torch.float32).view(4, 4)
        )
    true_std = float(lin.weight.detach().to(torch.float64).std(unbiased=False).item())
    with tempfile.TemporaryDirectory(prefix="w4_bug18_") as td:
        mon = ResearchTelemetryMonitor(
            lin,
            TelemetryConfig(
                log_dir=td,
                log_every_steps=1,
                enable_tensorboard=False,
                enable_jsonl=False,
            ),
        )
        snap = next(iter(mon._collect_weight_and_update_stats()[0].values()))
    if true_std > 0.0:
        assert abs(snap.weight_std - true_std) <= 1e-4 * true_std + 1e-7

    # Illegal Chimera buckets in [0, 127] must be rejected; >= 128 retains legacy message
    ch = CHHolonicRealHermitian(d_model=16)
    carrier = torch.randn((8, 2), dtype=torch.float32)
    with pytest.raises(ValueError, match="not a canonical legal FM-8 partition ID"):
        ch.step_rotating_kuramoto_ema(carrier, bucket_id=bad_bid)
    with pytest.raises(ValueError, match="bucket_id must be < 128"):
        ch.step_rotating_kuramoto_ema(carrier, bucket_id=128)
    # Canonical legal buckets succeed cleanly
    legal_bid = sorted(LEGAL_FM8_PARTITION_IDS)[0]
    psi, r_ord = ch.step_rotating_kuramoto_ema(carrier, bucket_id=legal_bid)
    assert torch.isfinite(psi).all() and torch.isfinite(r_ord).all()


# ---------------------------------------------------------------------------
# 16. CE-1 (#2908): TPeRankLoss.barrier_loss Anti-Collapse & FP64 gradcheck
# ---------------------------------------------------------------------------


def _det_randn_fp64(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=g, dtype=torch.float64)


@given(
    d_model=st.sampled_from([8, 16, 64]),
    const_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    micro_scale=st.sampled_from([1e-10, 1e-8, 1e-5]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_ce1_tperank_anti_collapse_fm8_and_fp64_gradcheck(
    d_model: int, const_val: float, micro_scale: float
) -> None:
    _enforce_ieee()
    tpe = w3.TPeRankLoss(d_model, gamma_init=1.5, ns_iters=2).to(dtype=torch.float64)
    n_rows = 12
    pids = torch.full((n_rows,), 17, dtype=torch.int64)
    h_healthy = _det_randn_fp64((n_rows, d_model), seed=9101 + d_model)
    loss_healthy = float(tpe.barrier_loss(h_healthy, fm8_partition_ids=pids).item())
    assert math.isfinite(loss_healthy) and loss_healthy >= 0.0

    # 1. Rank-1 at unit scale approaches log(D)
    u = _det_randn_fp64((n_rows, 1), seed=9102 + d_model)
    v = _det_randn_fp64((1, d_model), seed=9103 + d_model)
    h_r1_unit = (u @ v) / (u @ v).std().clamp_min(1e-6)
    loss_r1_unit = float(tpe.barrier_loss(h_r1_unit, fm8_partition_ids=pids).item())
    assert loss_r1_unit >= math.log(float(d_model)) - 1e-3
    assert loss_r1_unit > loss_healthy

    # 2. Complete constant collapse H_i == const_val: NEVER 0.0! Must exceed log(D) & loss_r1_unit
    h_const = torch.full((n_rows, d_model), const_val, dtype=torch.float64, requires_grad=True)
    loss_const = tpe.barrier_loss(h_const, fm8_partition_ids=pids)
    loss_const.backward()
    assert float(loss_const.item()) > math.log(float(d_model)) + 1e-3
    assert float(loss_const.item()) > loss_r1_unit > loss_healthy
    assert h_const.grad is not None and torch.isfinite(h_const.grad).all()

    # 3. Micro-scaled rank-1 collapse: strictly > loss_r1_unit AND non-zero restorative grad!
    h_micro_r1 = (micro_scale * h_r1_unit).detach().clone().requires_grad_(True)
    loss_micro_r1 = tpe.barrier_loss(h_micro_r1, fm8_partition_ids=pids)
    loss_micro_r1.backward()
    assert float(loss_micro_r1.item()) > loss_r1_unit > loss_healthy
    assert h_micro_r1.grad is not None and torch.isfinite(h_micro_r1.grad).all()
    assert float(h_micro_r1.grad.norm().item()) > 1e-3

    # 4. Micro-scaled full-rank collapse: > loss_healthy with non-zero restorative grad
    h_micro_fr = (micro_scale * h_healthy).detach().clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        loss_micro_fr = tpe.barrier_loss(h_micro_fr, fm8_partition_ids=pids)
        loss_micro_fr.backward()
    assert float(loss_micro_fr.item()) > loss_healthy
    assert h_micro_fr.grad is not None and torch.isfinite(h_micro_fr.grad).all()
    assert float(h_micro_fr.grad.norm().item()) > 1e-3

    # 5. FM-8 isolation (bucket 35 collapsing to 0 must NOT alter bucket 17 grad!) & PAD=-1 immunity
    pids_mix = torch.tensor([17, 17, 17, 17, 35, 35, 35, 35, -1, -1], dtype=torch.int64)
    h_a = _det_randn_fp64((10, d_model), seed=9104 + d_model)
    h_a[8:] = float("nan")
    h_a.requires_grad_(True)
    h_b = h_a.detach().clone()
    h_b[4:8] = 0.0  # Bucket 35 suffers total constant collapse!
    h_b.requires_grad_(True)
    tpe.barrier_loss(h_a, fm8_partition_ids=pids_mix).backward()
    tpe.barrier_loss(h_b, fm8_partition_ids=pids_mix).backward()
    assert h_a.grad is not None and h_b.grad is not None
    assert torch.isfinite(h_a.grad).all() and torch.isfinite(h_b.grad).all()
    assert float(h_a.grad[8:].abs().max().item()) == 0.0
    assert float((h_a.grad[:4] - h_b.grad[:4]).abs().max().item()) == 0.0

    # 6. All-PAD and enabled=False return exact 0.0
    all_pad = torch.full((n_rows,), -1, dtype=torch.int64)
    assert float(tpe.barrier_loss(h_healthy, fm8_partition_ids=all_pad).item()) == 0.0
    tpe_off = w3.TPeRankLoss(d_model, enabled=False).to(dtype=torch.float64)
    assert float(tpe_off.barrier_loss(h_const.detach(), fm8_partition_ids=pids).item()) == 0.0


def test_ce1_tperank_barrier_fp64_gradcheck_healthy_and_low_rms() -> None:
    _enforce_ieee()
    tpe = w3.TPeRankLoss(6, gamma_init=1.5, ns_iters=2).to(dtype=torch.float64)
    pids = torch.tensor([17, 17, 17, 35, 35, 35, -1], dtype=torch.int64)
    # Healthy RMS (~1.0) + active variance-floor RMS (~0.08 < 0.25)
    for scale in (1.0, 0.08):
        x = (_det_randn_fp64((7, 6), seed=9201) * scale).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda t: tpe.barrier_loss(t, fm8_partition_ids=pids),
            (x,),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )


# ---------------------------------------------------------------------------
# 17. Pass-2 Hostile Regressions (Carbon P0-1, P1-1..3, P2-1..2 & Neon P1-1..4, P2-1..3)
# ---------------------------------------------------------------------------


@given(perturb=st.floats(min_value=2.0, max_value=50.0, allow_nan=False, allow_infinity=False))
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_pass2_f5_train_backward_state_aux_loss_and_v15_context_fm8(perturb: float) -> None:
    """Closes Carbon P0-1, P1-1a/b & Neon P1-1, P1-2, P1-3, P1-4 on MarsTitanF5ApexAgentic."""
    from mars_titan.v15.contracts.types import DataMode
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
    )

    _enforce_ieee()
    torch.manual_seed(2940)
    cfg = MarsTitanF5Config(
        hidden_dim=16,
        prices_dim=8,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=8,
        physics_dim=4,
        context_dim=8,
        exposures_dim=4,
        rmt_dim=2,
        max_loops=2,
        num_experts=4,
        expert_top_k=2,
        n_landmarks=4,
        n_heads=2,
        tabm_k=4,
        use_fused_blackwell_kernels=False,
    )

    # (a) Carbon P0-1: train() + .backward() on single-bucket [17]*4 and mixed [17,17,17,35,35,-1]
    for pids_list in ([17, 17, 17, 17], [17, 17, 17, 35, 35, -1]):
        n_a = len(pids_list)
        m_tr = MarsTitanF5ApexAgentic(cfg).train()
        g = torch.Generator(device="cpu").manual_seed(2941 + n_a)
        b_tr = {
            "prices": torch.randn((n_a, 8), generator=g, dtype=torch.float32).requires_grad_(True),
            "context": torch.randn((n_a, 8), generator=g, dtype=torch.float32),
            "asset_ids": torch.arange(100, 100 + n_a, dtype=torch.int64),
            "fm8_partition_ids": torch.tensor(pids_list, dtype=torch.int64),
        }
        cnt_before = float(m_tr.agentic_tools.market_tools.t3_turbulence._count.item())
        out_tr = m_tr(b_tr)
        # Must NOT raise in-place buffer version RuntimeError!
        total_loss = (
            out_tr["alpha"].sum()
            + out_tr["tool_aux_loss"]
            + out_tr["router_z_loss"]
            + out_tr["f5_ortho_loss"]
        )
        total_loss.backward()
        assert b_tr["prices"].grad is not None and torch.isfinite(b_tr["prices"].grad).all()
        # Buffer _count must advance by exactly +1.0 per session (NEVER +K active buckets!)
        cnt_after = float(m_tr.agentic_tools.market_tools.t3_turbulence._count.item())
        assert abs((cnt_after - cnt_before) - 1.0) < 1e-6

    # (b) Carbon P1-1b & Neon P1-3: train() mode 17 -> 35 AND 35 -> 17 same-session bleed == 0.0
    torch.manual_seed(2942)
    m_tr_a = MarsTitanF5ApexAgentic(cfg).train()
    torch.manual_seed(2942)
    m_tr_b = MarsTitanF5ApexAgentic(cfg).train()
    g2 = torch.Generator(device="cpu").manual_seed(2943)
    p_base = torch.randn((6, 8), generator=g2, dtype=torch.float32)
    c_base = torch.randn((6, 8), generator=g2, dtype=torch.float32)
    pids_mix = torch.tensor([17, 17, 17, 35, 35, -1], dtype=torch.int64)
    p_a = p_base.clone().requires_grad_(True)
    p_b = p_base.clone()
    p_b[:3] = p_b[:3] + perturb  # Perturb bucket 17 -> must NOT bleed into bucket 35!
    p_b.requires_grad_(True)
    c_b = c_base.clone()
    c_b[:3] = c_b[:3] + perturb
    out_a = m_tr_a({"prices": p_a, "context": c_base, "fm8_partition_ids": pids_mix})
    out_b = m_tr_b({"prices": p_b, "context": c_b, "fm8_partition_ids": pids_mix})
    assert float((out_a["alpha"][3:5] - out_b["alpha"][3:5]).abs().max().item()) == 0.0
    out_a["alpha"][3:5].sum().backward()
    out_b["alpha"][3:5].sum().backward()
    assert p_a.grad is not None and p_b.grad is not None
    assert float((p_a.grad[3:5] - p_b.grad[3:5]).abs().max().item()) == 0.0

    # (c) Neon P1-2: aux-loss grads NON-ZERO on BOTH bucket 17 & bucket 35 + all-PAD == 0.0
    torch.manual_seed(2944)
    m_aux = MarsTitanF5ApexAgentic(cfg).eval()
    p_aux = p_base.clone().requires_grad_(True)
    out_aux = m_aux({"prices": p_aux, "context": c_base, "fm8_partition_ids": pids_mix})
    (out_aux["tool_aux_loss"] + out_aux["router_z_loss"]).backward()
    assert p_aux.grad is not None
    assert float(p_aux.grad[:3].abs().max().item()) > 0.0
    assert float(p_aux.grad[3:5].abs().max().item()) > 0.0
    assert float(p_aux.grad[5:].abs().max().item()) == 0.0

    out_pad = m_aux(
        {
            "prices": p_base,
            "context": c_base,
            "fm8_partition_ids": torch.full((6,), -1, dtype=torch.int64),
        }
    )
    assert float(out_pad["tool_aux_loss"].item()) == 0.0
    assert float(out_pad["router_z_loss"].item()) == 0.0
    assert float(out_pad["f5_ortho_loss"].item()) == 0.0

    # (d) Carbon P1-1a & Neon P1-1: out["state"] properly merged (NEVER wiped by empty bucket 53!)
    torch.manual_seed(2945)
    m_st = MarsTitanF5ApexAgentic(cfg).eval()
    aids = torch.tensor([101, 102, 103, 201, 202, 999], dtype=torch.int64)
    out_s0 = m_st(
        {
            "prices": p_base,
            "context": c_base,
            "asset_ids": aids,
            "fm8_partition_ids": pids_mix,
        }
    )
    st0 = out_s0["state"]
    assert torch.equal(st0["last_fm8_ids"], pids_mix)
    assert torch.equal(st0["last_asset_ids"][:5], aids[:5])
    assert int(st0["last_asset_ids"][5].item()) == -1
    assert float(st0["last_tool_w_prev"][:5].abs().max().item()) > 0.0
    assert float(st0["last_f5_spec_alphas"][:5].abs().max().item()) > 0.0

    # Multi-session t=0..1 cross-session isolation WITHOUT asset_ids (bucket 35/53 -> 17 == 0.0!)
    pids_17_53 = torch.tensor([17, 17, 17, 53, 53, 53], dtype=torch.int64)
    p_s0_b = p_base.clone()
    p_s0_b[3:] = p_s0_b[3:] + perturb
    c_s0_b = c_base.clone()
    c_s0_b[3:] = c_s0_b[3:] + perturb
    o0_1 = m_st({"prices": p_base, "context": c_base, "fm8_partition_ids": pids_17_53})
    o1_1 = m_st(
        {"prices": p_base, "context": c_base, "fm8_partition_ids": pids_17_53},
        state=o0_1["state"],
    )
    o0_2 = m_st({"prices": p_s0_b, "context": c_s0_b, "fm8_partition_ids": pids_17_53})
    o1_2 = m_st(
        {"prices": p_base, "context": c_base, "fm8_partition_ids": pids_17_53},
        state=o0_2["state"],
    )
    assert float((o1_1["alpha"][:3] - o1_2["alpha"][:3]).abs().max().item()) == 0.0

    # (e) Neon P1-4: v15_context.fm8_partition_id alone (batch lacks fm8_partition_ids) == 0.0 bleed
    pids_ctx = torch.tensor([17, 17, 17, 35, 35, 35], dtype=torch.int64)
    ctx_v15 = V15CouplingContext(
        fm8_partition_id=pids_ctx,
        as_of_ts_ns=1_680_000_000_000_000_000,
    )
    oc_1 = m_st({"prices": p_base, "context": c_base}, v15_context=ctx_v15)
    oc_2 = m_st({"prices": p_s0_b, "context": c_s0_b}, v15_context=ctx_v15)
    assert float((oc_1["alpha"][:3] - oc_2["alpha"][:3]).abs().max().item()) == 0.0
    # Verify with active V15IntraFamilyCoupling too
    c5_act = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5", hidden_dim=16, enabled=True, data_mode=DataMode.MODE_A_PRE2024
        )
    )
    oc_3 = m_st({"prices": p_base, "context": c_base}, v15_coupling=c5_act, v15_context=ctx_v15)
    oc_4 = m_st({"prices": p_s0_b, "context": c_s0_b}, v15_coupling=c5_act, v15_context=ctx_v15)
    assert float((oc_3["alpha"][:3] - oc_4["alpha"][:3]).abs().max().item()) == 0.0


@given(
    sub_scale=st.sampled_from([1e-40, 1e-39, 1e-20, 1e-10, 1e-5]),
    d_model=st.sampled_from([8, 16]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=10)
def test_pass2_tperank_fp32_subnormal_and_smooth_angular_grad(
    sub_scale: float, d_model: int
) -> None:
    """Closes Carbon P1-2: FP32 subnormal 1e-40 finite grad & bounded O(1) angular grad."""
    _enforce_ieee()
    tpe = w3.TPeRankLoss(d_model, gamma_init=1.5, ns_iters=2)  # Default FP32!
    pids = torch.full((12,), 17, dtype=torch.int64)
    g = torch.Generator(device="cpu").manual_seed(2950 + d_model)
    base = torch.randn((12, d_model), generator=g, dtype=torch.float32)
    x = (base * sub_scale).detach().clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        loss = tpe.barrier_loss(x, fm8_partition_ids=pids)
        loss.backward()
    assert torch.isfinite(loss).all() and float(loss.item()) > math.log(float(d_model))
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert tpe.theta_gamma.grad is not None and torch.isfinite(tpe.theta_gamma.grad).all()
    # Must NOT explode as O(1/delta) (was 1.42e+09 at 1e-10 and 1.42e+38 at 1e-39!)
    g_norm = float(x.grad.to(torch.float64).norm().item())
    assert 1e-3 < g_norm < 1e3, f"Unbounded angular grad at scale={sub_scale}: ||g||={g_norm:.3e}"


@given(big_g=st.sampled_from([1e19, 1e20, 1e30, 1e35]))
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_pass2_mpmuon_2step_huge_grad_and_venn_abers_blackwell_dfl_p2s(big_g: float) -> None:
    """Closes Carbon P1-3, P2-1, P2-2 and Neon P2-1, P2-2, P2-3."""
    _enforce_ieee()

    # 1. Carbon P1-3 & Neon P2-1: MPMuonStep 2-step 1e20..1e35 -> I_4 stays finite (v_next FP64)
    step = MPMuonStep(d_model=4, beta=0.95, c_mp=0.5, ns_iters=5)
    g1 = torch.eye(4, dtype=torch.float32) * big_g
    dw1, m1, v1 = step.compute_update(g1, torch.zeros_like(g1))
    assert v1.dtype == torch.float64 and torch.isfinite(v1).all() and torch.isfinite(dw1).all()
    dw2, m2, v2 = step.compute_update(torch.eye(4, dtype=torch.float32), m1, prev_innov_var=v1)
    assert torch.isfinite(dw2).all() and torch.isfinite(m2).all() and torch.isfinite(v2).all()
    # Direct +inf theta guard in soft_polar_filter
    u_inf = step.soft_polar_filter(torch.eye(4, dtype=torch.float32), theta=float("inf"))
    assert torch.isfinite(u_inf).all() and float(u_inf.abs().max().item()) == 0.0

    # 2. Carbon P2-1: VennAbersCalibrator monotonicity under extreme 1e-180 mixed/decayed weights
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    outcomes = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float64)
    w_ext = np.array([1e-180, 1e-180, 1e-180, 1e-180, 1.0, 1.0], dtype=np.float64)
    cal = val.VennAbersCalibrator.fit(scores, outcomes, weights=w_ext, test_weight=1e-180)
    pred_m = cal.predict(np.linspace(-0.5, 5.5, 25))["p_minimax"]
    assert np.isfinite(pred_m).all()
    assert bool(np.all(np.diff(pred_m) >= -1e-12)), f"Non-monotone Venn-Abers: {pred_m}"

    cal_dec = val.VennAbersCalibrator.fit_with_decay(
        scores, outcomes, session_order=np.array([0, 1, 2, 3, 1200, 1201]), half_life=1.0
    )
    pred_dec = cal_dec.predict(np.linspace(-0.5, 5.5, 25))["p_minimax"]
    assert np.isfinite(pred_dec).all() and bool(np.all(np.diff(pred_dec) >= -1e-12))

    # 3. Carbon P2-2: verify_lossless_fp32_parity finite max_abs_err=4e38 on [2e38, -2e38] vs opp
    ref_ext = torch.tensor([2e38, -2e38], dtype=torch.float32)
    cand_ext = torch.tensor([-2e38, 2e38], dtype=torch.float32)
    rep = verify_lossless_fp32_parity(ref_ext, cand_ext)
    assert torch.isfinite(rep["max_abs_err"]) and abs(float(rep["max_abs_err"]) - 4e38) <= 1e32
    assert torch.isfinite(rep["rel_l2_err"]) and abs(float(rep["rel_l2_err"]) - 2.0) < 1e-5
    assert int(rep["inf_count"].item()) == 0

    # 4. Neon P2-2: differentiable_unit_l1_weights FP64 [1e305, 1e305] & [1e305, -1e305] fwd+bwd
    for vals in ([1e305, 1e305], [1e305, -1e305]):
        a64 = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        w64 = differentiable_unit_l1_weights(a64)
        assert torch.isfinite(w64).all()
        (w64 * torch.tensor([1.0, -0.5], dtype=torch.float64)).sum().backward()
        assert a64.grad is not None and torch.isfinite(a64.grad).all()

    # 5. Neon P2-3: differentiable_factor_neutralize_fp32 must NOT amplify 1e-25 roundoff column
    p_vec = torch.tensor([1.0, -0.5, 0.3, -0.8, 0.7, -0.2, 0.4, -0.9], dtype=torch.float32)
    exp_zero = torch.zeros((8, 1), dtype=torch.float32)
    exp_noise = torch.tensor(
        [[1e-25], [-1e-25], [2e-25], [-2e-25], [1e-25], [-1e-25], [0.0], [0.0]],
        dtype=torch.float32,
    )
    out_z = differentiable_factor_neutralize_fp32(p_vec, exp_zero, ridge_lambda=1e-4)
    out_n = differentiable_factor_neutralize_fp32(p_vec, exp_noise, ridge_lambda=1e-4)
    assert float((out_n - out_z).abs().max().item()) < 1e-6


# ---------------------------------------------------------------------------
# 17b. Pillar-1 Arbitrary-Width / Dimension Scaling Invariance & OOM Elimination
# ---------------------------------------------------------------------------


def _reference_tperank_primal_fp64(
    h_in: torch.Tensor,
    pids: torch.Tensor,
    gamma: float,
    ns_iters: int,
    min_partition_rows: int = 2,
    min_rms_floor: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent explicit per-bucket primal [D, D] reference for TPeRankLoss parity."""
    n_rows, d_dim = int(h_in.shape[0]), int(h_in.shape[1])
    h64 = h_in.to(dtype=torch.float64)
    e_out = torch.zeros_like(h64)
    losses: list[torch.Tensor] = []
    eye_d = torch.eye(d_dim, dtype=torch.float64)
    log_d = math.log(float(d_dim))

    for code in sorted(w3.LEGAL_FM8_PARTITION_IDS):
        idx = [i for i in range(n_rows) if int(pids[i].item()) == code]
        if not idx:
            continue
        hb = h64[idx]
        ht = hb - hb.mean(dim=0, keepdim=True)
        cnt = float(len(idx))
        s_g = torch.sqrt((ht * ht).sum() / (cnt * float(d_dim)) + 1e-24)
        hh = ht / s_g
        sigma_b = (hh.transpose(0, 1) @ hh) / cnt
        m_b = (eye_d + gamma * sigma_b) / (1.0 + gamma * float(d_dim))
        y_k = m_b
        z_k = eye_d.clone()
        for _ in range(ns_iters):
            t_k = 0.5 * (3.0 * eye_d - z_k @ y_k)
            y_k = y_k @ t_k
            z_k = t_k @ z_k
        e_raw = hh @ z_k
        e_rms = torch.sqrt((e_raw * e_raw).sum() / (cnt * float(d_dim)) + 1e-24)
        e_sc = s_g * (e_raw / e_rms)
        eb = e_sc if len(idx) >= min_partition_rows else ht
        e_out[idx] = eb

        if len(idx) >= min_partition_rows:
            e_amax = eb.detach().abs().amax().clamp_min(1e-150)
            eu = eb / e_amax
            cov_u = eu.transpose(0, 1) @ eu
            tr_u = cov_u.diagonal().sum()
            frob_u_sq = (cov_u * cov_u).sum()
            pr = (tr_u * tr_u + 1e-12) / (frob_u_sq + 1e-12)
            rank_def = -torch.log((pr / float(d_dim)).clamp(1e-8, 1.0))
            rms_b = e_amax * torch.sqrt(tr_u / (cnt * float(d_dim)) + 1e-24)
            u_rms = (rms_b / min_rms_floor).clamp(0.0, 1.0)
            g_rms = u_rms * u_rms * (3.0 - 2.0 * u_rms)
            eff_rank = g_rms * rank_def + (1.0 - g_rms) * log_d
            s_rel = torch.relu(1.0 - rms_b / min_rms_floor)
            s_abs = torch.relu(min_rms_floor - rms_b)
            losses.append(eff_rank + log_d * s_rel.square() + s_abs.square())

    loss_ref = (
        torch.stack(losses).mean()
        if losses
        else torch.zeros((), dtype=torch.float64, device=h_in.device)
    )
    return e_out, loss_ref


@given(
    n_rows=st.integers(min_value=5, max_value=10),
    d_model=st.integers(min_value=6, max_value=14),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_pillar1_tperank_gram_dual_exact_parity_and_4096_low_memory(
    n_rows: int, d_model: int
) -> None:
    """[F-01] TPeRankLoss Gram dual (N<=D) & 9-code BLAS (D<N) match primal <= 1e-12 & no OOM."""
    _enforce_ieee()
    tpe = w3.TPeRankLoss(d_model=d_model, gamma_init=1.7, ns_iters=3).to(dtype=torch.float64)
    gen = torch.Generator().manual_seed(9100 + n_rows * 31 + d_model)
    # Mix buckets 17, 35, 52 and PAD=-1 (with NaN poison!)
    raw_codes = [17, 17, 35, 35, -1, 52, 52, 17, 35, 52][:n_rows]
    pids = torch.tensor(raw_codes, dtype=torch.int64)
    x_base = torch.randn((n_rows, d_model), generator=gen, dtype=torch.float64)
    x_base[4] = float("nan")

    x_mod = x_base.clone().requires_grad_(True)
    x_ref = x_base.clone().requires_grad_(True)
    gam = float(tpe.effective_gamma().item())

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        e_mod, _, _ = tpe.disperse(x_mod, fm8_partition_ids=pids)
        l_mod = tpe.barrier_loss(x_mod, fm8_partition_ids=pids)
        (e_mod.square().sum() * 0.1 + l_mod).backward()
    assert guard.clean

    e_ref, l_ref = _reference_tperank_primal_fp64(x_ref, pids, gamma=gam, ns_iters=3)
    (e_ref.square().sum() * 0.1 + l_ref).backward()

    assert float((e_mod.detach() - e_ref.detach()).abs().max().item()) < 1e-12
    assert abs(float(l_mod.item()) - float(l_ref.item())) < 1e-12
    assert x_mod.grad is not None and x_ref.grad is not None
    assert torch.isfinite(x_mod.grad).all()
    assert float((x_mod.grad - x_ref.grad).abs().max().item()) < 1e-11
    assert float(x_mod.grad[4].abs().max().item()) == 0.0

    # Large-width D=4096, N=16 stress: previously allocated >17 GiB FP64 (instant OOM)!
    if n_rows == 5:
        tpe_big = w3.TPeRankLoss(d_model=4096, gamma_init=1.5, ns_iters=3)
        pids_big = torch.tensor(
            [17, 17, 17, 17, 17, 17, 35, 35, 35, 35, 35, 35, 52, 52, -1, -1],
            dtype=torch.int64,
        )
        g_big = torch.Generator().manual_seed(914096)
        h_a = torch.randn((16, 4096), generator=g_big, dtype=torch.float32)
        h_b = h_a.clone()
        h_b[6:12] = h_b[6:12] + 1e4
        h_b[14:16] = float("nan")
        ha_in = h_a.clone().requires_grad_(True)
        hb_in = h_b.clone().requires_grad_(True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_big:
            ea, _, _ = tpe_big.disperse(ha_in, fm8_partition_ids=pids_big)
            eb, _, _ = tpe_big.disperse(hb_in, fm8_partition_ids=pids_big)
            la = tpe_big.barrier_loss(ha_in, fm8_partition_ids=pids_big)
            lb = tpe_big.barrier_loss(hb_in, fm8_partition_ids=pids_big)
            (ea[:6].sum() + la).backward()
            (eb[:6].sum()).backward()
        assert guard_big.clean
        assert torch.isfinite(ea).all() and torch.isfinite(la) and torch.isfinite(lb)
        assert torch.equal(ea[:6].detach(), eb[:6].detach())
        assert float(eb[14:16].detach().abs().max().item()) == 0.0
        assert ha_in.grad is not None and hb_in.grad is not None
        assert torch.isfinite(ha_in.grad).all() and torch.isfinite(hb_in.grad).all()
        assert float(hb_in.grad[6:].abs().max().item()) == 0.0


@given(
    shape=st.sampled_from([(8, 4096), (4096, 8), (16, 64), (64, 16), (32, 32)]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=5)
def test_pillar1_mpmuon_modular_duality_rectangular_aspect_scaling(
    shape: tuple[int, int],
) -> None:
    """[F-06] MPMuonStep uses Modular Duality sqrt(d_out / d_in), curing 512x [8,4096] blowup."""
    _enforce_ieee()
    rows, cols = shape
    step = MPMuonStep(d_model=8, beta=0.0, c_mp=0.0, ns_iters=6, bh_stages=0, cautious=False)
    gen = torch.Generator().manual_seed(9200 + rows * 7 + cols)
    # Full-rank gradient well above tau_sz so activity gate rho_act * psi_sz ~= 1.0
    g_mat = torch.randn((rows, cols), generator=gen, dtype=torch.float64)
    m_prev = torch.zeros_like(g_mat)
    lr = 0.05

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        dw, _, _ = step.compute_update(g_mat, m_prev, lr=lr)
    assert guard.clean and torch.isfinite(dw).all()

    # For ||h||_RMS = 1 (||h||_2 = sqrt(cols)), Modular Duality guarantees
    # ||dw @ h||_RMS <= lr * ||U||_2 <= lr across ALL aspect ratios ([8,4096] AND [4096,8])!
    h_vec = torch.randn((cols,), generator=gen, dtype=torch.float64)
    h_vec = h_vec / torch.sqrt((h_vec * h_vec).mean())
    out_rms = float(torch.sqrt(((dw @ h_vec) ** 2).mean()).item())
    assert out_rms <= lr * 1.05, (
        f"Modular Duality RMS-to-RMS bound violated for {shape}: out_rms={out_rms:.6f} > {lr}"
    )

    # Check exact spectral scaling ratio sqrt(d_out / d_in) against singular norm of dw
    expected_aspect = math.sqrt(float(rows) / float(cols))
    # ||dw||_F = lr * expected_aspect * sqrt(min(rows, cols)) (up to tiny activity/polar tolerance)
    expected_frob = lr * expected_aspect * math.sqrt(float(min(rows, cols)))
    actual_frob = float(dw.norm().item())
    rel_err = abs(actual_frob - expected_frob) / max(expected_frob, 1e-12)
    assert rel_err < 0.05, (
        f"MPMuonStep aspect scaling mismatch on {shape}: actual_frob={actual_frob:.6f}, "
        f"expected_frob={expected_frob:.6f} (rel={rel_err:.4f})"
    )


@given(dim=st.sampled_from([1, 3, 17, 65, 257, 512, 1024]))
@settings(derandomize=True, database=None, deadline=None, max_examples=7)
def test_pillar1_schulz_init_and_inverse_large_width_convergence(dim: int) -> None:
    """[F-08] Pure-GEMM orthogonal init & Coupled Schulz inverse converge cleanly at D=1..1024."""
    _enforce_ieee()
    w_sq = torch.empty((dim, dim), dtype=torch.float64)
    w_wide = torch.empty((min(dim, 16), dim), dtype=torch.float64)
    w_tall = torch.empty((dim, min(dim, 16)), dtype=torch.float64)

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        w3._init_orthogonal_schulz_no_cusolver(w_sq, seed=9300 + dim)
        w3._init_orthogonal_schulz_no_cusolver(w_wide, seed=9301 + dim)
        w3._init_orthogonal_schulz_no_cusolver(w_tall, seed=9302 + dim)
    assert guard.clean

    eye_sq = torch.eye(dim, dtype=torch.float64)
    eye_s = torch.eye(min(dim, 16), dtype=torch.float64)
    err_sq = float(((w_sq @ w_sq.transpose(0, 1)) - eye_sq).abs().max().item())
    err_wide = float(((w_wide @ w_wide.transpose(0, 1)) - eye_s).abs().max().item())
    err_tall = float(((w_tall.transpose(0, 1) @ w_tall) - eye_s).abs().max().item())
    assert err_sq < 1e-10, f"Orthogonal init failed at D={dim}: err_sq={err_sq:.3e}"
    assert err_wide < 1e-10, f"Wide ortho init failed at D={dim}: err_wide={err_wide:.3e}"
    assert err_tall < 1e-10, f"Tall ortho init failed at D={dim}: err_tall={err_tall:.3e}"

    if dim in (65, 257, 512):
        # Verify SPD inverse and Cayley orthogonality on dense conditioned matrix at large D
        gen = torch.Generator().manual_seed(9350 + dim)
        r_mat = torch.randn((dim, min(dim, 32)), generator=gen, dtype=torch.float64) / math.sqrt(
            float(dim)
        )
        spd = torch.eye(dim, dtype=torch.float64) + r_mat @ r_mat.transpose(0, 1)
        skew = torch.zeros((dim, dim), dtype=torch.float64)
        idx = torch.arange(dim - 1)
        skew[idx, idx + 1] = 0.25
        skew[idx + 1, idx] = -0.25
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard2:
            inv_spd = w3._coupled_schulz_inverse_fp64(spd, n_iters=14)
            q_cay = w3._cayley_orthogonal_schulz_fp64(skew, n_iters=14)
        assert guard2.clean
        inv_err = float((spd @ inv_spd - eye_sq).abs().max().item())
        cay_err = float((q_cay.transpose(0, 1) @ q_cay - eye_sq).abs().max().item())
        assert inv_err < 1e-6, f"Coupled Schulz inverse error at D={dim}: {inv_err:.3e}"
        assert cay_err < 1e-6, f"Cayley Schulz orthogonality error at D={dim}: {cay_err:.3e}"


@given(d_large=st.sampled_from([65, 257, 512, 1024]))
@settings(derandomize=True, database=None, deadline=None, max_examples=4)
def test_pillar1_dualtrie_hwtssa_nsspg_large_width_and_o1_cagrad(d_large: int) -> None:
    """[F-02, F-03, F-22] Zero-OOM DualTRIE/HWtSSA, width-invariant Parseval & O(1) CAGrad."""
    _enforce_ieee()
    pids = torch.tensor([17, 17, 17, 35, 35, 35, -1, -1], dtype=torch.int64)
    gen = torch.Generator().manual_seed(9400 + d_large)
    x_a = torch.randn((8, d_large), generator=gen, dtype=torch.float32)
    x_b = x_a.clone()
    x_b[3:6] = x_b[3:6] + 1e4
    x_b[6:8] = float("nan")

    # 1. DualTRIEWoodburyEstimator at large D (blocked Tyler scatter -> <1 MiB vs 549 GiB!)
    dtrie = w3.DualTRIEWoodburyEstimator(d_large, tyler_iters=4, schulz_iters=10)
    with torch.no_grad():
        dtrie.w_out.weight.copy_(torch.eye(d_large, dtype=torch.float32) * 0.05)
    xa = x_a.clone().requires_grad_(True)
    xb = x_b.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_dt:
        ya = dtrie(xa, fm8_partition_ids=pids)
        yb = dtrie(xb, fm8_partition_ids=pids)
        ya[:3].sum().backward()
        yb[:3].sum().backward()
    assert guard_dt.clean
    assert torch.isfinite(ya).all() and torch.isfinite(yb).all()
    assert torch.equal(ya[:3].detach(), yb[:3].detach())
    assert float(yb[6:8].detach().abs().max().item()) == 0.0
    assert xa.grad is not None and xb.grad is not None
    assert torch.equal(xa.grad[:3], xb.grad[:3]) and float(xb.grad[3:].abs().max().item()) == 0.0

    # 2. HWtSSADenoiser at large D + chunked top-32 spatial median (N=128, D=512 > 2M elems)
    hw = w3.HWtSSADenoiser(d_large, weiszfeld_iters=2)
    with torch.no_grad():
        hw.w_out.weight.copy_(torch.eye(d_large, dtype=torch.float32) * 0.05)
    n_hw = 128 if d_large == 512 else 16
    pids_hw = torch.tensor(
        [17] * (n_hw // 2 - 2) + [35] * (n_hw // 2) + [-1, -1], dtype=torch.int64
    )
    xh_a = torch.randn((n_hw, d_large), generator=gen, dtype=torch.float32)
    xh_b = xh_a.clone()
    n_b17 = n_hw // 2 - 2
    xh_b[n_b17 : n_hw - 2] = xh_b[n_b17 : n_hw - 2] + 1e4
    xh_b[n_hw - 2 :] = float("nan")
    xha = xh_a.clone().requires_grad_(True)
    xhb = xh_b.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_hw:
        yha = hw(xha, fm8_partition_ids=pids_hw)
        yhb = hw(xhb, fm8_partition_ids=pids_hw)
        yha[:n_b17].sum().backward()
        yhb[:n_b17].sum().backward()
    assert guard_hw.clean
    assert torch.isfinite(yha).all() and torch.isfinite(yhb).all()
    assert torch.equal(yha[:n_b17].detach(), yhb[:n_b17].detach())
    assert float(yhb[n_hw - 2 :].detach().abs().max().item()) == 0.0
    assert xha.grad is not None and xhb.grad is not None
    assert torch.equal(xha.grad[:n_b17], xhb.grad[:n_b17])
    assert float(xhb.grad[n_b17:].abs().max().item()) == 0.0

    # 3. NSSPGRegenerator width-invariant Parseval retraction & O(1)-memory CAGrad
    nss_ref = w3.NSSPGRegenerator(16, lambda_parseval=0.25, target_scale=1.0)
    nss_big = w3.NSSPGRegenerator(d_large, lambda_parseval=0.25, target_scale=1.0)
    w_16 = 2.0 * torch.eye(16, dtype=torch.float64)
    w_big = 2.0 * torch.eye(d_large, dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_nss:
        r_16 = nss_ref.parseval_retract_weight(w_16)
        r_big = nss_big.parseval_retract_weight(w_big)
    assert guard_nss.clean
    # Diagonal entry of 2*I must contract strongly (O(1) Schatten-32 step, not O(1/D) Frobenius!)
    diag_16 = float(r_16[0, 0].item())
    diag_big = float(r_big[0, 0].item())
    assert diag_big < 1.85, f"Parseval retraction diluted at D={d_large}: diag={diag_big:.6f}"
    assert (2.0 - diag_big) >= 0.50 * (2.0 - diag_16), (
        f"Parseval contraction over-diluted: D=16 -> {diag_16:.6f}, D={d_large} -> {diag_big:.6f}"
    )

    g1 = torch.randn((d_large, d_large), generator=gen, dtype=torch.float32)
    g2 = -0.8 * g1 + 0.5 * torch.randn((d_large, d_large), generator=gen, dtype=torch.float32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_cg:
        (d_cg,) = w3.NSSPGRegenerator.solve_layerwise_cagrad([g1], [g2], c=0.20)
    assert guard_cg.clean and torch.isfinite(d_cg).all()
    lhs = float((d_cg.to(torch.float64) * g1.to(torch.float64)).sum().item())
    rhs = 0.80 * float((g1.to(torch.float64) * g1.to(torch.float64)).sum().item())
    assert lhs >= rhs - 1e-3, f"CAGrad CRPS anchor violated: {lhs} < {rhs}"


@given(
    fam=st.sampled_from(list(w3.CANONICAL_FIVE_FAMILIES)),
    d_model=st.sampled_from([1, 3, 7, 17, 65, 257, 1024, 2048]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=40)
def test_pillar1_wave3_suite_arbitrary_odd_prime_and_large_widths_f1_to_f5(
    fam: str, d_model: int
) -> None:
    """[F-11, F-19, F-21] V15Wave3ArchitectureSuite runs cleanly on d in {1..2048} across F1..F5."""
    _enforce_ieee()
    allow_odd = fam == "F2" and (d_model % 2 != 0 or d_model < 6)
    n_h = w3.resolve_safe_head_count(d_model)
    cfg = w3.V15Wave3Config(
        d_model=d_model,
        n_heads=n_h,
        n_streams=2,
        n_experts=2,
        top_k=1,
        n_tools=2,
        n_factors=min(4, d_model),
        latent_rank=min(4, d_model),
        loop_steps=1,
        allow_odd_f2=allow_odd,
    )
    suite_on = w3.V15Wave3ArchitectureSuite(fam, d_model=d_model, config=cfg, enabled=True)
    with torch.no_grad():
        suite_on.w_out.weight.fill_(0.02 / math.sqrt(float(d_model)))

    pids = torch.tensor([17, 17, 35, 35, -1], dtype=torch.int64)
    gen = torch.Generator().manual_seed(9500 + d_model + ord(fam[-1]))
    x_a = torch.randn((5, d_model), generator=gen, dtype=torch.float32) + 0.35
    x_b = x_a.clone()
    x_b[2:4] = x_b[2:4] + 1e4
    x_b[4] = float("nan")

    # 1. enabled=False => bit-exact torch.equal passthrough (both constructor & toggle)
    if d_model <= 257 or (fam == "F1" and d_model == 1024):
        suite_off = w3.V15Wave3ArchitectureSuite(fam, d_model=d_model, config=cfg, enabled=False)
        assert torch.equal(suite_off(x_a, fm8_partition_ids=pids), x_a)
    suite_on.enabled = False
    assert torch.equal(suite_on(x_a, fm8_partition_ids=pids), x_a)
    suite_on.enabled = True

    # 2. enabled=True => 0 NaN/Inf, 0 host syncs, 0 cuSOLVER, FM-8 = 0.000e+00, PAD = 0.000e+00
    xa = x_a.clone().requires_grad_(True)
    xb = x_b.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        ya = suite_on(xa, fm8_partition_ids=pids)
        yb = suite_on(xb, fm8_partition_ids=pids)
        ya[:2].sum().backward()
        yb[:2].sum().backward()
    assert guard.clean
    assert torch.isfinite(ya).all() and torch.isfinite(yb).all()
    assert torch.equal(ya[:2].detach(), yb[:2].detach())
    assert float(yb[4].detach().abs().max().item()) == 0.0
    assert xa.grad is not None and xb.grad is not None
    assert torch.isfinite(xa.grad).all() and torch.isfinite(xb.grad).all()
    assert torch.equal(xa.grad[:2], xb.grad[:2])
    assert float(xb.grad[2:].abs().max().item()) == 0.0

    # 3. F2 pairwise SO(2) radius conservation on all 2*(d_model // 2) paired coordinates
    if fam == "F2" and d_model >= 2:
        n_pairs = d_model // 2
        even_d = 2 * n_pairs
        r_in = x_a[:2, :even_d].reshape(2, n_pairs, 2).to(torch.float64).norm(dim=-1)
        r_out = ya[:2, :even_d].detach().reshape(2, n_pairs, 2).to(torch.float64).norm(dim=-1)
        assert float((r_out - r_in).abs().max().item()) < 1e-5

    # 4. Also lock odd-tail HSRNorm(block_size=2, allow_odd_tail=True) + EraTag=-1 NaN purity
    if fam == "F2" and d_model == 7:
        hsr_odd = w3.HSRNorm(7, block_size=2, allow_odd_tail=True)
        with torch.no_grad():
            hsr_odd.w_out.weight.copy_(torch.eye(7, dtype=torch.float32) * 0.05)
        tags_o = torch.tensor(
            [[1, 1, 0, -1, 1, 0, -1], [-1, -1, -1, -1, -1, -1, 1]], dtype=torch.long
        )
        xo = torch.tensor(
            [
                [1.0, 2.0, 3.0, float("nan"), -1.0, 0.5, float("nan")],
                [
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    float("nan"),
                    1e35,
                ],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_ho:
            yo = hsr_odd(xo, era_tags=tags_o)
            yo.sum().backward()
        assert guard_ho.clean and torch.isfinite(yo).all() and xo.grad is not None
        assert torch.isfinite(xo.grad).all()
        assert float(yo.detach()[tags_o < 0].abs().max().item()) == 0.0
        assert float(xo.grad[tags_o < 0].abs().max().item()) == 0.0


@given(hidden_dim=st.sampled_from([12, 30, 64]))
@settings(derandomize=True, database=None, deadline=None, max_examples=3)
def test_pillar1_f5_safe_head_resolution_and_loto_router_width_init(hidden_dim: int) -> None:
    """[F-14, F-20] MarsTitanF5ApexAgentic resolves safe n_heads & width-scales loto_router init."""
    _enforce_ieee()
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        AgenticToolConsensusBlock,
        MarsTitanF5ApexAgentic,
        MarsTitanF5Config,
    )

    # Default n_heads=4 would previously crash on hidden_dim=12 (<16 / odd head_dim=3) & 30 (%4!=0)!
    cfg = MarsTitanF5Config(
        hidden_dim=hidden_dim,
        use_fused_blackwell_kernels=False,
        use_mm3_frontier=True,
        use_agentic_tools=True,
        use_best_of_s_ttc=False,
    )
    model = MarsTitanF5ApexAgentic(cfg)
    assert model.core.config.hidden_dim == hidden_dim
    assert hidden_dim % (2 * model.core.config.n_heads) == 0
    assert (hidden_dim // model.core.config.n_heads) <= 128

    # F-20: loto_router weight std must scale as 0.02 / sqrt(in_features) so logit std stays O(1)!
    if hidden_dim == 64:
        torch.manual_seed(9600)
        blk_64 = AgenticToolConsensusBlock(hidden_dim=64, context_dim=12, n_horizons=6)
        torch.manual_seed(9601)
        blk_2048 = AgenticToolConsensusBlock(hidden_dim=2048, context_dim=12, n_horizons=6)
        std_64 = float(blk_64.loto_router.weight.detach().to(torch.float64).std().item())
        std_2048 = float(blk_2048.loto_router.weight.detach().to(torch.float64).std().item())
        # Ratio std_64 / std_2048 should be ~ sqrt(2060 / 76) ~= 5.21 (NOT ~1.0 unscaled!)
        assert std_64 > 2.5 * std_2048, (
            f"loto_router init not width-scaled: std_64={std_64:.5f}, std_2048={std_2048:.5f}"
        )


# ---------------------------------------------------------------------------
# 17c. Pass-3 Final Audit Closures (Neon P1-1..3, P2-1..4 + Carbon P1-1..3, P2-1..3)
# ---------------------------------------------------------------------------


@given(
    dim=st.sampled_from([8, 16, 64, 128]),
    kappa_exp=st.sampled_from([4, 5, 6]),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=8)
def test_pass3_schulz_inverse_ill_conditioned_gradcheck_and_1e_40_scale(
    dim: int, kappa_exp: int
) -> None:
    """[Neon P1-3 / Carbon P1-1] Schulz inverse converges & passes gradcheck at kappa=1e6."""
    _enforce_ieee()
    gen = torch.Generator().manual_seed(9700 + dim * 13 + kappa_exp)
    q_orth = torch.empty((dim, dim), dtype=torch.float64)
    w3._init_orthogonal_schulz_no_cusolver(q_orth, seed=9710 + dim)
    eigs = torch.logspace(0.0, -float(kappa_exp), dim, dtype=torch.float64)
    a_spd = (q_orth * eigs.unsqueeze(0)) @ q_orth.transpose(0, 1)
    a_spd = 0.5 * (a_spd + a_spd.transpose(0, 1))
    g_asym = torch.randn((dim, dim), generator=gen, dtype=torch.float64)

    a_in = a_spd.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        x_inv = w3._coupled_schulz_inverse_fp64(a_in, n_iters=12)
        (x_inv * g_asym).sum().backward()
    assert guard.clean
    eye = torch.eye(dim, dtype=torch.float64)
    fwd_res = float((a_spd @ x_inv.detach() - eye).abs().max().item())
    assert fwd_res < 1e-8, f"Schulz inverse unconverged at D={dim}, kappa=1e{kappa_exp}: {fwd_res}"

    # Verify analytical backward against exact finite-difference directional derivative
    a_ref_inv = (q_orth * (1.0 / eigs).unsqueeze(0)) @ q_orth.transpose(0, 1)
    exact_grad = -(a_ref_inv @ g_asym @ a_ref_inv)
    assert a_in.grad is not None
    bwd_rel = float((a_in.grad - exact_grad).norm() / exact_grad.norm().clamp_min(1e-30))
    assert bwd_rel < 1e-6, f"Schulz IFT backward err at D={dim}, kappa=1e{kappa_exp}: {bwd_rel}"

    # Full torch.autograd.gradcheck on D=8 kappa=1e5 AND default NSSPGRegenerator(D=16) rank-2 cov
    if dim == 8 and kappa_exp == 5:
        a_chk = a_spd.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda m: (w3._coupled_schulz_inverse_fp64(m, n_iters=12) * g_asym).sum(),
            (a_chk,),
            eps=1e-7,
            atol=1e-5,
            rtol=1e-4,
        )
        # Tiny 1e-40 * I_8 scale must invert cleanly with 0 underflow
        a_tiny = (1e-40 * torch.eye(8, dtype=torch.float64)).requires_grad_(True)
        x_tiny = w3._coupled_schulz_inverse_fp64(a_tiny, n_iters=12)
        assert float((a_tiny.detach() @ x_tiny.detach() - eye).abs().max().item()) < 1e-12
        x_tiny.sum().backward()
        assert a_tiny.grad is not None and torch.isfinite(a_tiny.grad).all()
    if dim == 16 and kappa_exp == 4:
        nss = w3.NSSPGRegenerator(16, eps_ratio=1e-4, schulz_iters=10)
        u_r2 = torch.randn((16, 2), generator=gen, dtype=torch.float64)
        sig_r2 = (u_r2 @ u_r2.transpose(0, 1)).requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda s: nss.null_space_projector(s).sum(),
            (sig_r2,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )


@given(seed=st.sampled_from([8, 107, 191, 281, 379, 521]))
@settings(derandomize=True, database=None, deadline=None, max_examples=6)
def test_pass3_ortho_init_cayley_zero_edelman_failure_all_prod_seeds(seed: int) -> None:
    """[Neon P1-2] _init_orthogonal_schulz_no_cusolver achieves < 1e-10 on KMFPR/CHHolonic seeds."""
    _enforce_ieee()
    for shape in ((64, 64), (512, 512), (512, 1024)):
        w = torch.empty(shape, dtype=torch.float64)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            w3._init_orthogonal_schulz_no_cusolver(w, seed=seed)
        assert guard.clean
        eye = torch.eye(shape[0], dtype=torch.float64)
        err = float(((w @ w.transpose(0, 1)) - eye).abs().max().item())
        assert err < 1e-10, f"Ortho init failed for seed={seed} shape={shape}: err={err:.3e}"


@given(d_odd=st.sampled_from([3, 5, 7, 17]))
@settings(derandomize=True, database=None, deadline=None, max_examples=4)
def test_pass3_hsrnorm_odd_tail_block_eratag_and_wave3_p2_guards(d_odd: int) -> None:
    """[Carbon P1-2, Neon P2-1/2/3, Carbon P2-3] Odd-tail EraTag, HWtSSA, DFL 0-col, CHHolonic."""
    _enforce_ieee()
    # 1. Carbon P1-2: HSRNorm(block_size=2, allow_odd_tail=True) with canonical block-shape era_tags
    hsr = w3.HSRNorm(d_odd, block_size=2, allow_odd_tail=True)
    with torch.no_grad():
        hsr.w_out.weight.copy_(torch.eye(d_odd, dtype=torch.float32) * 0.05)
    n_blk = d_odd // 2
    era_blk = torch.ones((4, n_blk), dtype=torch.long)
    era_blk[0, :] = -1  # Entire row 0 absent!
    gen = torch.Generator().manual_seed(9800 + d_odd)
    x_in = torch.randn((4, d_odd), generator=gen, dtype=torch.float32)
    x_in[0, :] = float("nan")
    x_req = x_in.clone().requires_grad_(True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        y_norm = hsr.normalize(x_req, era_tags=era_blk)
        y_fwd = hsr(x_req, era_tags=era_blk)
        y_fwd[1:].sum().backward()
    assert guard.clean
    assert torch.isfinite(y_norm).all() and torch.isfinite(y_fwd).all()
    assert float(y_norm[0].detach().abs().max().item()) == 0.0
    assert float(y_fwd[0].detach().abs().max().item()) == 0.0
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()
    assert float(x_req.grad[0].abs().max().item()) == 0.0
    assert hsr.w_out.weight.grad is not None and torch.isfinite(hsr.w_out.weight.grad).all()

    if d_odd == 7:
        # 2. Neon P2-1 / Carbon P2-3: HWtSSA direct small (<=2M) spatial_median_aggregate NaN mask
        hw = w3.HWtSSADenoiser(16, weiszfeld_iters=2)
        a_sm = torch.zeros((8, 8), dtype=torch.float32)
        a_sm[:, :4] = 0.25
        v_sm = torch.randn((8, 16), generator=gen, dtype=torch.float32)
        v_sm[4:, :] = float("nan")
        v_req = v_sm.clone().requires_grad_(True)
        out_sm = hw.spatial_median_aggregate(a_sm, v_req)
        out_sm.sum().backward()
        assert torch.isfinite(out_sm).all() and v_req.grad is not None
        assert torch.isfinite(v_req.grad).all() and float(v_req.grad[4:].abs().max().item()) == 0.0

        # 3. Neon P2-2: differentiable_factor_neutralize_fp32 with 0-column exposures (N, 0)
        p16 = torch.randn((16,), generator=gen, dtype=torch.float32, requires_grad=True)
        for req_g in (False, True):
            exp0 = torch.empty((16, 0), dtype=torch.float32, requires_grad=req_g)
            r0 = differentiable_factor_neutralize_fp32(p16, exp0)
            r0_m = differentiable_factor_neutralize_fp32(
                p16, exp0, mask=torch.ones((16,), dtype=torch.bool)
            )
            assert torch.isfinite(r0).all() and torch.isfinite(r0_m).all()

        # 4. Neon P2-3: CHHolonicRealHermitian(D=1, allow_odd_tail=True).step_rotating_kuramoto_ema
        ch1 = w3.CHHolonicRealHermitian(1, allow_odd_tail=True)
        psi1, r1 = ch1.step_rotating_kuramoto_ema(
            torch.empty((0, 2), dtype=torch.float32), bucket_id=17
        )
        assert psi1.shape == (0, 2) and torch.isfinite(r1) and float(r1.item()) == 0.0
        assert torch.isfinite(ch1.r_order_ema).all()


@given(dim=st.sampled_from([8, 64, 128]))
@settings(derandomize=True, database=None, deadline=None, max_examples=3)
def test_pass3_nsspg_parseval_schatten32_no_expansion_or_order_inversion(dim: int) -> None:
    """[Carbon P1-3 / Neon P2-4] Parseval retraction never expands ||W||_2 or inverts SV order."""
    _enforce_ieee()
    nss = w3.NSSPGRegenerator(dim, lambda_parseval=0.35, target_scale=1.0)
    # Construct unit vector strictly orthogonal to fixed probes (linspace & golden-cos)
    idx_k = torch.arange(dim, dtype=torch.float64)
    v0 = torch.linspace(1.0, 2.0, dim, dtype=torch.float64)
    v0 = v0 / v0.norm()
    v1 = torch.cos(idx_k * 1.618033988749895 + 0.35) + 0.25
    v1 = v1 - (v1 @ v0) * v0
    v1 = v1 / v1.norm()
    gen = torch.Generator().manual_seed(9850 + dim)
    u = torch.randn((dim,), generator=gen, dtype=torch.float64)
    u = u - (u @ v0) * v0 - (u @ v1) * v1
    u = u / u.norm()

    # Adversarial 2-mode matrix (10.0 on u perp span(v0,v1), 1.0 on v0)
    w_adv = 10.0 * torch.outer(u, u) + 1.0 * torch.outer(v0, v0)
    w_ret64 = nss.parseval_retract_weight(w_adv)
    s_ret64 = torch.linalg.svdvals(w_ret64)
    assert float(s_ret64[0].item()) < 10.0 and float(s_ret64[0].item()) > float(s_ret64[1].item())

    # FP32 adversarial (6.0, 1.5) must strictly contract (previously expanded to 9.11!)
    w_adv32 = (6.0 * torch.outer(u, u) + 1.5 * torch.outer(v0, v0)).to(dtype=torch.float32)
    w_ret32 = nss.parseval_retract_weight(w_adv32)
    s_ret32 = torch.linalg.svdvals(w_ret32.to(dtype=torch.float64))
    assert float(s_ret32[0].item()) < 6.0 and float(s_ret32[0].item()) > float(s_ret32[1].item())

    # Wide diagonal FP32 diag(7.0, 5.5, ..., 5.5) at D=512 must preserve SV ordering!
    if dim == 128:
        nss512 = w3.NSSPGRegenerator(512, lambda_parseval=0.35, target_scale=1.0)
        d_vec = torch.full((512,), 5.5, dtype=torch.float32)
        d_vec[0] = 7.0
        ret_diag = nss512.parseval_retract_weight(torch.diag(d_vec)).diagonal()
        assert float(ret_diag[0].item()) < 7.0
        assert float(ret_diag[0].item()) > float(ret_diag[1].item())


@given(n_assets=st.sampled_from([4, 5, 6]))
@settings(derandomize=True, database=None, deadline=None, max_examples=3)
def test_pass3_f5_v15_context_pad_minus1_step0_bridge_and_merge_tree(n_assets: int) -> None:
    """[Neon P1-1 / Carbon P2-1, P2-2] F5 v15_context PAD=-1, Step-0 parity, bridge, _merge_tree."""
    _enforce_ieee()
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15IntraFamilyCoupling,
    )

    d = 32
    m5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=d,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    )
    m5.eval()
    gen = torch.Generator().manual_seed(9900 + n_assets)
    base_b = {
        "prices": torch.randn((n_assets, 16), generator=gen),
        "fundamentals": torch.randn((n_assets, 8), generator=gen),
        "macro": torch.randn((n_assets, 8), generator=gen),
        "news": torch.randn((n_assets, 8), generator=gen),
        "charts": torch.randn((n_assets, 8), generator=gen),
        "physics": torch.randn((n_assets, 8), generator=gen),
        "context": torch.randn((n_assets, 12), generator=gen),
        "exposures": torch.randn((n_assets, 6), generator=gen),
        "rmt": torch.randn((n_assets, 5), generator=gen),
    }

    # 1. Neon P1-1 Case B & C: v15_context.fm8_partition_id containing PAD=-1 must NOT crash!
    pids_pad = torch.tensor(([17, 17, 35, 35, -1, -1])[:n_assets], dtype=torch.long)
    pids_pad[-1] = -1
    b_pad = dict(base_b)
    b_pad["prices"] = base_b["prices"].clone()
    b_pad["prices"][-1] = float("nan")
    coup_z = V15IntraFamilyCoupling(family_id="F5", hidden_dim=d, enabled=True)
    ctx_pad = V15CouplingContext(enabled=True, fm8_partition_id=pids_pad)
    m5.reset_memory()
    o_ctx_pad = m5(b_pad, v15_coupling=coup_z, v15_context=ctx_pad)
    m5.reset_memory()
    o_both_pad = m5(
        dict(b_pad, fm8_partition_ids=pids_pad), v15_coupling=coup_z, v15_context=ctx_pad
    )
    assert torch.isfinite(o_ctx_pad["alpha"]).all() and torch.isfinite(o_both_pad["alpha"]).all()
    assert float(o_ctx_pad["alpha"][-1].abs().max().item()) == 0.0
    assert torch.equal(o_ctx_pad["alpha"], o_both_pad["alpha"])

    # 2. Carbon P2-2: Non-asset simplex vectors (ttc_candidate_weights [5], last_tool_loads [4])
    #    must remain valid probability simplices (sum == 1.0) even at n_assets in {4, 5}, 0 syncs!
    pids_mix = torch.tensor(([17, 17, 35, 35, 17, 35])[:n_assets], dtype=torch.long)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_p:
        m5.reset_memory()
        o_plain = m5(dict(base_b, fm8_partition_ids=pids_mix))
        m5.reset_memory()
        o_pad_plain = m5(b_pad, v15_context=ctx_pad)
    assert guard_p.clean
    assert torch.isfinite(o_pad_plain["alpha"]).all()
    assert float(o_pad_plain["alpha"][-1].abs().max().item()) == 0.0
    assert "ttc_candidate_weights" in o_plain
    w_ttc = o_plain["ttc_candidate_weights"]
    assert abs(float(w_ttc.sum().item()) - 1.0) < 1e-5, (
        f"ttc_candidate_weights corrupted at N={n_assets}: sum={float(w_ttc.sum().item())}"
    )

    # 3. Neon P1-1 Step-0 parity: ctx_only == batch_only == plain_fm8 on mixed partitions!
    ctx_mix = V15CouplingContext(enabled=True, fm8_partition_id=pids_mix)
    ctx_none_fm8 = V15CouplingContext(enabled=True, fm8_partition_id=None)
    m5.reset_memory()
    o_ctx_only = m5(base_b, v15_coupling=coup_z, v15_context=ctx_mix)
    m5.reset_memory()
    o_batch_only = m5(
        dict(base_b, fm8_partition_ids=pids_mix), v15_coupling=coup_z, v15_context=ctx_none_fm8
    )
    assert torch.equal(o_ctx_only["alpha"], o_plain["alpha"])
    assert torch.equal(o_ctx_only["alpha"], o_batch_only["alpha"])

    # 4. Single-bucket [17]*N with ctx_only must STILL be bit-identical to plain no-FM-8!
    pids_s17 = torch.full((n_assets,), 17, dtype=torch.long)
    ctx_s17 = V15CouplingContext(enabled=True, fm8_partition_id=pids_s17)
    m5.reset_memory()
    o_no_fm8 = m5(base_b)
    m5.reset_memory()
    o_s17 = m5(base_b, v15_coupling=coup_z, v15_context=ctx_s17)
    assert torch.equal(o_s17["alpha"], o_no_fm8["alpha"])

    # 5. Carbon P2-1: coup_off+bridge_on -> 0.000e+00 bleed; coup_None+bridge_off -> 0.000e+00 drift
    if n_assets == 6:
        from mars_titan.v15.tier_b.factors_technical_indices_analytics import (
            FactorConditionedProjectionBridge,
            FactorProjectionBridgeConfig,
        )

        f_in = torch.randn((6, 6), generator=gen)
        coup_off = V15IntraFamilyCoupling(family_id="F5", hidden_dim=d, enabled=False)
        br_on = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(family_id="F5", hidden_dim=d, factor_dim=6, enabled=True)
        )
        with torch.no_grad():
            br_on.w_out.weight.fill_(0.05)
        br_off = FactorConditionedProjectionBridge(
            FactorProjectionBridgeConfig(family_id="F5", hidden_dim=d, factor_dim=6, enabled=False)
        )
        b_sh = dict(base_b)
        b_sh["prices"] = base_b["prices"].clone()
        b_sh["prices"][2:4] = b_sh["prices"][2:4] + 1e3
        m5.reset_memory()
        y_a = m5(
            base_b,
            v15_coupling=coup_off,
            v15_context=ctx_mix,
            v15_factor_bridge=br_on,
            v15_factors=f_in,
        )["alpha"]
        m5.reset_memory()
        y_b = m5(
            b_sh,
            v15_coupling=coup_off,
            v15_context=ctx_mix,
            v15_factor_bridge=br_on,
            v15_factors=f_in,
        )["alpha"]
        assert torch.equal(y_a[:2], y_b[:2])

        m5.reset_memory()
        y_br_off = m5(
            base_b,
            v15_coupling=None,
            v15_context=ctx_mix,
            v15_factor_bridge=br_off,
            v15_factors=f_in,
        )["alpha"]
        assert torch.equal(y_br_off, o_no_fm8["alpha"])


def test_final_patch_a_p1_1_f5_multisession_v15_context_fm8_zero_bleed() -> None:
    """[A-P1-1] Multi-session t=0 mixed [17,17,35,35] -> t=1 [17,17,17,17] via v15_context only."""
    enforce_strict_ieee_fp32_knobs()
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15IntraFamilyCoupling,
    )

    d = 32
    torch.manual_seed(77)
    m5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_arsenal32",
        market="US",
        hidden_dim=d,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    ).eval()
    gen = torch.Generator().manual_seed(78)

    def _mk_batch() -> dict[str, torch.Tensor]:
        return {
            "prices": torch.randn((4, 16), generator=gen),
            "fundamentals": torch.randn((4, 8), generator=gen),
            "macro": torch.randn((4, 8), generator=gen),
            "news": torch.randn((4, 8), generator=gen),
            "charts": torch.randn((4, 8), generator=gen),
            "physics": torch.randn((4, 8), generator=gen),
            "context": torch.randn((4, 12), generator=gen),
            "exposures": torch.randn((4, 6), generator=gen),
            "rmt": torch.randn((4, 5), generator=gen),
            "asset_ids": torch.arange(4, dtype=torch.int64),
        }

    b0_a = _mk_batch()
    b0_b = {k: v.clone() for k, v in b0_a.items()}
    b0_b["prices"][2] = b0_b["prices"][2] + 50.0
    b0_b["prices"][3] = b0_b["prices"][3] - 50.0
    b0_b["context"][2] = b0_b["context"][2] + 50.0
    b0_b["context"][3] = b0_b["context"][3] - 50.0
    b1 = _mk_batch()

    ctx_mix = V15CouplingContext(
        enabled=True, fm8_partition_id=torch.tensor([17, 17, 35, 35], dtype=torch.int64)
    )
    ctx_s17 = V15CouplingContext(
        enabled=True, fm8_partition_id=torch.tensor([17, 17, 17, 17], dtype=torch.int64)
    )

    # Single-bucket Step-0 parity on F5_apex_agentic remains bit-exact (torch.equal)
    m5_base = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=d,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    ).eval()
    coup_z = V15IntraFamilyCoupling(family_id="F5", hidden_dim=d, enabled=True)
    m5_base.reset_memory()
    o_no_fm8 = m5_base(b1)
    m5_base.reset_memory()
    o_s17_t0 = m5_base(b1, v15_coupling=coup_z, v15_context=ctx_s17)
    assert torch.equal(o_s17_t0["alpha"], o_no_fm8["alpha"])

    # Now activate non-zero agentic_tools / arsenal32 / coupling weights for live multi-session test
    with torch.no_grad():
        for name_p, p in m5.named_parameters():
            if ("agentic_tools" in name_p or "arsenal32" in name_p) and p.ndim >= 2:
                p.add_(0.05)
    coup_on = V15IntraFamilyCoupling(family_id="F5", hidden_dim=d, enabled=True)
    with torch.no_grad():
        for p in coup_on.parameters():
            if p.ndim >= 2:
                p.fill_(0.03)

    m5.reset_memory()
    o0_a = m5(b0_a, v15_coupling=coup_on, v15_context=ctx_mix)
    o1_a = m5(b1, state=o0_a["state"], v15_coupling=coup_on, v15_context=ctx_s17)

    m5.reset_memory()
    o0_b = m5(b0_b, v15_coupling=coup_on, v15_context=ctx_mix)
    o1_b = m5(b1, state=o0_b["state"], v15_coupling=coup_on, v15_context=ctx_s17)

    assert torch.equal(o1_a["alpha"], o1_b["alpha"])


# ---------------------------------------------------------------------------
# 17B. EXP-V3-BUG-01..05a Live Pillar-6 GPU/CPU Regression Tests (#3007)
# ---------------------------------------------------------------------------


class _CudaSyncErrorMode:
    """Enable PyTorch CUDA sync error mode cleanly under pytest `-W error`."""

    def __enter__(self) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype")
            torch.cuda.set_sync_debug_mode("error")

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Synchronization debug mode is a prototype")
            torch.cuda.set_sync_debug_mode("default")


def test_exp_v3_bug01_iso_mhc_zero_sync_and_cudagraph() -> None:
    """[EXP-V3-BUG-01] ISOmHCResidual.mixing_matrix() reuses buffer (0 syncs & CUDAGraph)."""
    enforce_strict_ieee_fp32_knobs()
    iso_cpu = w3.ISOmHCResidual(d_model=16, n_streams=4)
    with torch.no_grad():
        iso_cpu.w_out.weight.fill_(0.05)
    x_cpu = torch.randn((8, 16), dtype=torch.float32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        h_res = iso_cpu.mixing_matrix(dtype=torch.float64)
        y_cpu = iso_cpu(x_cpu)
        y_cpu.sum().backward()
    assert torch.allclose(h_res.sum(dim=0), torch.ones(4, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(h_res.sum(dim=1), torch.ones(4, dtype=torch.float64), atol=1e-13)
    assert torch.allclose(h_res.T @ h_res, torch.eye(4, dtype=torch.float64), atol=1e-13)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        iso_gpu = w3.ISOmHCResidual(d_model=16, n_streams=4).to(dev)
        with torch.no_grad():
            iso_gpu.w_out.weight.fill_(0.05)
        x_gpu = torch.randn((8, 16), device=dev, dtype=torch.float32)
        # Warmup outside capture, then strictly enforce 0 CUDA syncs + CUDAGraph capture
        _ = iso_gpu.mixing_matrix(dtype=torch.float64)
        _ = iso_gpu(x_gpu)
        torch.cuda.synchronize(dev)
        with _CudaSyncErrorMode():
            h_gpu = iso_gpu.mixing_matrix(dtype=torch.float64)
            y_eager = iso_gpu(x_gpu)
            g = torch.cuda.CUDAGraph()
            static_x = x_gpu.clone()
            with torch.cuda.graph(g):
                static_y = iso_gpu(static_x)
            g.replay()
        torch.cuda.synchronize(dev)
        assert torch.allclose(h_gpu.cpu(), h_res, atol=1e-12)
        assert torch.allclose(static_y.cpu(), y_eager.cpu(), atol=1e-6)


def test_exp_v3_bug02_efdd_rmsnorm_zero_sync_and_parity() -> None:
    """[EXP-V3-BUG-02] Branchless _efdd_sum_last_dim_keepdim & fp64_safe_rmsnorm have 0 syncs."""
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
        fp64_safe_rmsnorm,
    )

    enforce_strict_ieee_fp32_knobs()
    # 1) Exact adversarial cancellation parity & NaN-row isolation with 0 CPU syncs
    x_adv = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, float("nan"), 2.0]], dtype=torch.float64, requires_grad=True
    )
    w_adv = torch.ones((3,), dtype=torch.float64, requires_grad=True)
    g_adv = torch.tensor([[1e17, 1.0, -1e17], [0.0, 0.0, 0.0]], dtype=torch.float64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        y_adv = fp64_safe_rmsnorm(x_adv, w_adv, eps=0.0)
        y_adv.backward(g_adv)
    assert x_adv.grad is not None and w_adv.grad is not None
    # Exact analytical Jacobian for x=[1,1,1], w=[1,1,1], g=[1e17, 1, -1e17], eps=0:
    # dot(g, x) = 1.0, r = 1.0 => gx = g - (1/3)*1 = [1e17 - 1/3, 2/3, -1e17 - 1/3]
    assert abs(float(x_adv.grad[0, 1].item()) - (2.0 / 3.0)) <= 1e-14
    assert bool(torch.isnan(y_adv[1]).all().item())

    # 2) UnifiedHorizonHead forward + backward with check_finite=False -> 0 CPU & CUDA syncs
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    h_in = torch.randn((8, 16), dtype=torch.float32, requires_grad=True)
    err_cpu = torch.zeros((1,), dtype=torch.int32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_cpu = head(h_in, check_finite=False, out_err_flag=err_cpu)
        out_cpu.quantiles_log.sum().backward()
    assert int(err_cpu.item()) == 0

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        head_g = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16)).to(dev)
        h_g = torch.randn((8, 16), device=dev, dtype=torch.float32, requires_grad=True)
        err_g = torch.zeros((1,), device=dev, dtype=torch.int32)
        _ = head_g(h_g, check_finite=False, out_err_flag=err_g)
        torch.cuda.synchronize(dev)
        with _CudaSyncErrorMode():
            out_g = head_g(h_g, check_finite=False, out_err_flag=err_g)
            out_g.quantiles_log.sum().backward()
        torch.cuda.synchronize(dev)
        assert int(err_g.cpu().item()) == 0
        assert h_g.grad is not None and bool(torch.isfinite(h_g.grad).all().item())


def test_exp_v3_bug03_cuda_device_context_and_batched_d2048_init() -> None:
    """[EXP-V3-BUG-03] with torch.device('cuda:0') succeeds & D=2048 batched init < 3s (<1e-7)."""
    import resource
    import time

    enforce_strict_ieee_fp32_knobs()
    # 1) Batched 3D Coupled-Schulz init at D=2048: < 1e-6 ortho & fast user CPU init (< 3s).
    # Measure user-space CPU time (ru_utime) so WSL2 Hyper-V cold 971 MiB zero-page kernel sys time
    # never masks the exact O(D b^2 + D^2 r) vs O(D^3) algorithmic compute gate.
    w_big = torch.empty((2048, 2048), dtype=torch.float32)
    u0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    w3._init_orthogonal_schulz_no_cusolver(w_big, seed=1729)
    dt_mat_user = resource.getrusage(resource.RUSAGE_SELF).ru_utime - u0
    w64 = w_big.to(dtype=torch.float64)
    ortho_err = float((w64.T @ w64 - torch.eye(2048, dtype=torch.float64)).abs().max().item())
    assert ortho_err < 1e-6, f"Expected < 1e-6 FP32 orthogonality error, got {ortho_err:.3e}"
    assert dt_mat_user < 0.5, (
        f"Single 2048x2048 batched Schulz user CPU took {dt_mat_user:.3f}s (expected <0.5s)"
    )

    u1 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    t1 = time.perf_counter()
    suite_big = w3.V15Wave3ArchitectureSuite("F3", d_model=2048)
    dt_suite_user = resource.getrusage(resource.RUSAGE_SELF).ru_utime - u1
    dt_suite_wall = time.perf_counter() - t1
    assert suite_big.d_model == 2048
    assert dt_suite_user < 3.0, (
        f"D=2048 V15Wave3ArchitectureSuite user CPU init took {dt_suite_user:.2f}s (>=3s)"
    )
    assert dt_suite_wall < 60.0, f"D=2048 suite init stalled: wall={dt_suite_wall:.2f}s"

    # 2) with torch.device("cuda:0"): constructs full V15Wave3ArchitectureSuite cleanly!
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        with torch.device(dev):
            suite_ctx = w3.V15Wave3ArchitectureSuite("F5", d_model=16)
        for pname, p in suite_ctx.named_parameters():
            assert p.device == dev, f"Parameter {pname} on {p.device}, expected {dev}"
        for bname, b in suite_ctx.named_buffers():
            assert b.device == dev, f"Buffer {bname} on {b.device}, expected {dev}"
        x_ctx = torch.randn((4, 16), device=dev, dtype=torch.float32, requires_grad=True)
        y_ctx = suite_ctx(x_ctx)
        y_ctx.sum().backward()
        assert x_ctx.grad is not None and bool(torch.isfinite(x_ctx.grad).all().item())


def test_exp_v3_bug04_uhh_narrow_width_and_fm8_pad_zero_bias() -> None:
    """[EXP-V3-BUG-04] UHH accepts hidden_dim >= 1 and strictly zeros FM-8=-1 PAD outputs."""
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )

    enforce_strict_ieee_fp32_knobs()
    for bad_d in (0, -1, True):
        with pytest.raises(ValueError, match=r"hidden_dim must be int >= 1"):
            UnifiedHorizonHeadConfig(hidden_dim=bad_d)

    for d_narrow in (1, 2, 3):
        head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d_narrow))
        h = torch.randn((6, d_narrow), dtype=torch.float32, requires_grad=True)
        fm8 = torch.tensor([17, 17, -1, 35, -1, 17], dtype=torch.long)
        out = head(h, fm8_partition_id=fm8)
        assert tuple(out.quantiles_log.shape) == (6, 10, 19)
        pad_mask = fm8 < 0
        for field_name in (
            "quantiles_log",
            "mu_log_quadrature",
            "mu_log_telescoped",
            "branch_log_increments",
            "expected_simple_return",
            "p_ruin",
            "ruin_logits",
            "ruin_recovery_factor",
            "p_abstain",
            "abstain_logits",
            "confidence",
        ):
            val = getattr(out, field_name)
            pad_max = float(val[pad_mask].abs().max().item())
            assert pad_max == 0.0, f"d={d_narrow} {field_name} PAD leak={pad_max:.3e} != 0.0"
        # Active rows stay finite and strictly non-crossing
        act_q = out.quantiles_log[~pad_mask]
        assert bool(torch.isfinite(act_q).all().item())
        assert bool((torch.diff(act_q, dim=-1) > 0.0).all().item())
        # Backward from active rows yields exact 0.0 gradient on PAD rows
        out.quantiles_log.sum().backward()
        assert h.grad is not None
        assert float(h.grad[pad_mask].abs().max().item()) == 0.0


def test_exp_v3_bug05a_wave3_cuda_triton_dispatch_invariants() -> None:
    """[EXP-V3-BUG-05a] V15Wave3Config.use_triton_kernels routes CUDA FP32 with 0 syncs."""
    enforce_strict_ieee_fp32_knobs()
    with pytest.raises(TypeError, match=r"use_triton_kernels must be a strict bool"):
        w3.V15Wave3Config(d_model=16, use_triton_kernels=1)

    cfg_on = w3.V15Wave3Config(d_model=16, use_triton_kernels=True)
    cfg_off = w3.V15Wave3Config(d_model=16, use_triton_kernels=False)
    assert cfg_on.use_triton_kernels is True and cfg_off.use_triton_kernels is False

    # Disabled suite remains exact 0.000e+00 passthrough even with use_triton_kernels=True
    suite_dis = w3.V15Wave3ArchitectureSuite(
        "F5", d_model=16, enabled=False, use_triton_kernels=True
    )
    x_dis = torch.randn((4, 16), dtype=torch.float32)
    assert torch.equal(suite_dis(x_dis), x_dis)

    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        suite_tri = w3.V15Wave3ArchitectureSuite("F5", d_model=32, use_triton_kernels=True).to(dev)
        suite_ref = w3.V15Wave3ArchitectureSuite("F5", d_model=32, use_triton_kernels=False).to(dev)
        suite_ref.load_state_dict(suite_tri.state_dict())
        with torch.no_grad():
            for mod in (suite_tri, suite_ref):
                for name_p, p in mod.named_parameters():
                    if name_p.endswith("w_out.weight"):
                        p.fill_(0.02)

        x_g = torch.randn((12, 32), device=dev, dtype=torch.float32)
        fm8_g = torch.tensor([17, 17, 17, 35, 35, -1, 17, 35, -1, 17, 35, 17], device=dev)
        era_g = torch.ones((12, 32), device=dev, dtype=torch.int8)
        era_g[0, :4] = -1
        # Warmup LUTs / Triton cubins outside sync error mode, then sync state_dict before parity
        _ = suite_tri(x_g, fm8_partition_ids=fm8_g, era_tags=era_g)
        suite_tri.cks_moe.fm8_balance_bias.zero_()
        suite_ref.cks_moe.fm8_balance_bias.zero_()
        torch.cuda.synchronize(dev)

        x_tri = x_g.detach().clone().requires_grad_(True)
        with _CudaSyncErrorMode():
            y_tri = suite_tri(x_tri, fm8_partition_ids=fm8_g, era_tags=era_g)
            y_tri.sum().backward()
        torch.cuda.synchronize(dev)

        y_ref = suite_ref(x_g, fm8_partition_ids=fm8_g, era_tags=era_g)
        assert torch.allclose(y_tri.detach(), y_ref.detach(), atol=5e-4, rtol=5e-3)
        # Strict FM-8 PAD=-1 and EraTag=-1 exact 0.000e+00 isolation on CUDA Triton path
        assert float(y_tri[fm8_g < 0].abs().max().item()) == 0.0
        assert float(y_tri[0, :4].abs().max().item()) == 0.0

        # FM-8 cross-bucket shock isolation = 0.000e+00 (eval keeps balance bias fixed)
        suite_tri.eval()
        y_base = suite_tri(x_g, fm8_partition_ids=fm8_g, era_tags=era_g)
        x_shock = x_g.clone()
        x_shock[fm8_g == 35] = 1e4
        y_shock = suite_tri(x_shock, fm8_partition_ids=fm8_g, era_tags=era_g)
        assert float((y_shock[fm8_g == 17] - y_base[fm8_g == 17]).abs().max().item()) == 0.0


def test_pass2_uhh_pad_nan_quarantine_and_fm8_canonical_validation() -> None:
    """[Pass-2 P1-1 & P2-1] UHH quarantines PAD NaN/Inf before finite check & validates FM-8."""
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )

    enforce_strict_ieee_fp32_knobs()
    fm8 = torch.tensor([17, -1, 35, -1, 52, -1], dtype=torch.int64)
    pad_mask = fm8 == -1
    act_mask = ~pad_mask

    for d_narrow in (1, 3):
        head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d_narrow))
        torch.manual_seed(3016 + d_narrow)
        h_base = torch.randn((6, d_narrow), dtype=torch.float32)

        h_clean_zero = h_base.clone()
        h_clean_zero[pad_mask] = 0.0
        h_clean = h_clean_zero.clone().requires_grad_(True)
        out_clean = head(h_clean, fm8_partition_id=fm8)
        out_clean.quantiles_log.sum().backward()
        clean_param_grads = [
            p.grad.detach().clone() for p in head.parameters() if p.grad is not None
        ]
        head.zero_grad(set_to_none=True)

        # Inject NaN / +Inf / -Inf strictly into FM-8 == -1 PAD rows
        h_poison_data = h_base.clone()
        h_poison_data[1] = float("nan")
        h_poison_data[3] = float("inf")
        h_poison_data[5] = float("-inf")

        # 1) Default eager mode (check_finite=None) MUST NOT raise ValueError
        h_poison = h_poison_data.clone().requires_grad_(True)
        out_p = head(h_poison, fm8_partition_id=fm8)
        out_p.quantiles_log.sum().backward()
        for fld in (
            "quantiles_log",
            "mu_log_quadrature",
            "mu_log_telescoped",
            "branch_log_increments",
            "expected_simple_return",
            "p_ruin",
            "ruin_logits",
            "ruin_recovery_factor",
            "p_abstain",
            "abstain_logits",
            "confidence",
        ):
            t_p = getattr(out_p, fld)
            t_c = getattr(out_clean, fld)
            assert float(t_p[pad_mask].abs().max().item()) == 0.0, f"PAD leak in {fld}"
            assert float((t_p[act_mask] - t_c[act_mask]).abs().max().item()) == 0.0
        assert h_poison.grad is not None and bool(torch.isfinite(h_poison.grad).all().item())
        assert float(h_poison.grad[pad_mask].abs().max().item()) == 0.0
        assert h_clean.grad is not None
        assert float((h_poison.grad[act_mask] - h_clean.grad[act_mask]).abs().max().item()) == 0.0
        poison_param_grads = [
            p.grad.detach().clone() for p in head.parameters() if p.grad is not None
        ]
        for gp, gc in zip(poison_param_grads, clean_param_grads, strict=True):
            assert bool(torch.isfinite(gp).all().item())
            assert float((gp - gc).abs().max().item()) == 0.0
        head.zero_grad(set_to_none=True)

        # 2) Deferred zero-sync mode MUST leave out_err_flag == 0 with 0 host syncs
        h_def = h_poison_data.clone().requires_grad_(True)
        err_flag = torch.zeros((1,), dtype=torch.int32)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out_def = head(h_def, fm8_partition_id=fm8, check_finite=False, out_err_flag=err_flag)
            out_def.quantiles_log.sum().backward()
        assert int(err_flag.item()) == 0, f"Spurious err_flag={int(err_flag.item())} on PAD NaN/Inf"
        assert h_def.grad is not None and float(h_def.grad[pad_mask].abs().max().item()) == 0.0
        head.zero_grad(set_to_none=True)

        # 3) All-PAD tensor filled with NaN/Inf stays clean with err_flag == 0
        fm8_all_pad = torch.full((6,), -1, dtype=torch.int64)
        h_all_nan = torch.full((6, d_narrow), float("nan"), dtype=torch.float32, requires_grad=True)
        err_all = torch.zeros((1,), dtype=torch.int32)
        out_all = head(h_all_nan, fm8_partition_id=fm8_all_pad, out_err_flag=err_all)
        out_all.quantiles_log.sum().backward()
        assert int(err_all.item()) == 0
        assert float(out_all.quantiles_log.abs().max().item()) == 0.0
        assert h_all_nan.grad is not None and float(h_all_nan.grad.abs().max().item()) == 0.0

        # 4) Active-row NaN MUST STILL fail closed (ValueError eager, bit 1 in out_err_flag)
        h_bad_act = h_base.clone()
        h_bad_act[0, 0] = float("nan")
        with pytest.raises(ValueError, match=r"NON-FINITE hidden tensor"):
            head(h_bad_act, fm8_partition_id=fm8)
        err_act = torch.zeros((1,), dtype=torch.int32)
        _ = head(h_bad_act, fm8_partition_id=fm8, check_finite=False, out_err_flag=err_act)
        assert (int(err_act.item()) & 1) == 1

    # 5) P2-1: Reject bool, uint8, float32, and illegal Chimera/OOR fm8_partition_id codes
    head3 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=3))
    h3 = torch.randn((6, 3), dtype=torch.float32)
    for bad_dtype_fm8 in (
        torch.tensor([True, False, True, False, True, False], dtype=torch.bool),
        torch.tensor([17, 17, 35, 35, 52, 52], dtype=torch.uint8),
        torch.tensor([17.0, -1.0, 35.0, -1.0, 52.0, -1.0], dtype=torch.float32),
    ):
        with pytest.raises(TypeError, match=r"fm8_partition_id must have signed integer dtype"):
            head3(h3, fm8_partition_id=bad_dtype_fm8)

    for bad_code in (19, -2, 0, 999, -112):
        bad_fm8 = torch.tensor([17, bad_code, 35, -1, 52, -1], dtype=torch.int64)
        with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
            head3(h3, fm8_partition_id=bad_fm8)
        # Even check_finite=False on CPU without out_err_flag fails closed with 0 syncs
        with pytest.raises(ValueError, match=r"ILLEGAL_FM8_PARTITION_ID"):
            head3(h3, fm8_partition_id=bad_fm8, check_finite=False)
        # Deferred out_err_flag mode latches bit 4 with 0 syncs & quarantines illegal row to 0.0
        err_fm8 = torch.zeros((1,), dtype=torch.int32)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out_ill = head3(h3, fm8_partition_id=bad_fm8, check_finite=False, out_err_flag=err_fm8)
        assert (int(err_fm8.item()) & 4) == 4
        assert float(out_ill.quantiles_log[1].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 18. AST & Test Hygiene Gate (0 Bare ast.Assert, 0 Mocks, 0 Suppressions)
# ---------------------------------------------------------------------------


def test_w4_part1_ast_zero_bare_assert_and_hygiene() -> None:
    noqa_tag = "no" + "qa"
    type_ign_tag = "type:" + " ignore"
    test_src = TEST_FILE.read_text(encoding="utf-8")
    test_tree = ast.parse(test_src, filename=str(TEST_FILE))
    for node in ast.walk(test_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "unittest.mock" and not alias.name.startswith("unittest.mock.")
        elif isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            assert mod_name != "unittest.mock" and not mod_name.startswith("unittest.mock.")
        elif isinstance(node, ast.arg):
            assert node.arg != "monkeypatch"

    for tok in tokenize.generate_tokens(io.StringIO(test_src).readline):
        if tok.type == tokenize.COMMENT:
            low = tok.string.lower()
            assert noqa_tag not in low, f"Forbidden noqa comment in test: {tok.string}"
            assert type_ign_tag not in low, f"Forbidden type-ignore comment in test: {tok.string}"

    for prod_path in TOUCHED_PROD_FILES:
        src = prod_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(prod_path))
        bare_asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert bare_asserts == [], f"Bare ast.Assert in {prod_path.name} at lines {bare_asserts}"

    # Verify wave3_mathematical_innovations still passes zero-sync / zero-cuSOLVER AST check
    w3_src = (REPO_ROOT / "src/mars_titan/v15/tier_b/wave3_mathematical_innovations.py").read_text(
        encoding="utf-8"
    )
    w3_tree = ast.parse(w3_src)
    forbidden_sync = {"item", "tolist", "cpu", "numpy", "nonzero"}
    forbidden_linalg = {"svd", "eigh", "eigvalsh", "solve", "solve_ex", "cholesky", "inv", "qr"}
    for node in ast.walk(w3_tree):
        if isinstance(node, ast.Attribute):
            assert node.attr not in forbidden_sync, f"Sync attr {node.attr} at L{node.lineno}"
            if (
                isinstance(node.value, ast.Attribute)
                and node.value.attr == "linalg"
                and node.attr in forbidden_linalg
            ):
                raise AssertionError(f"Forbidden torch.linalg.{node.attr} at L{node.lineno}")
    assert w3 is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU for sync/CUDAGraph")
def test_exp_20ep_bug01_crps_mix_and_uhh_loss_zero_sync_cudagraph() -> None:
    """[EXP-20EP-BUG-01] crps_mix_loss_fp64 & UHH loss (use_fused_kernel=False): 0 syncs + Graph."""
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
        compute_unified_horizon_loss,
        crps_mix_loss_fp64,
    )

    enforce_strict_ieee_fp32_knobs()
    dev = torch.device("cuda:0")
    gen = torch.Generator(device="cpu").manual_seed(202601)
    head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=32)).to(device=dev)
    head_g = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=32)).to(device=dev)
    head_g.load_state_dict(head.state_dict())
    h_in = torch.randn((16, 32), generator=gen, dtype=torch.float32).to(device=dev)
    y_simp = (0.02 * torch.randn((16, 10), generator=gen, dtype=torch.float64)).to(device=dev)
    y_log = torch.log1p(y_simp.clamp(min=-0.9))
    is_ruin = torch.zeros((16, 10), dtype=torch.bool, device=dev)
    mask_v = torch.ones((16, 10), dtype=torch.bool, device=dev)
    fm8 = torch.tensor([17, 17, 35, 35] * 4, dtype=torch.int64, device=dev)

    import warnings

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Synchronization debug mode is a prototype feature",
                category=UserWarning,
            )
            torch.cuda.set_sync_debug_mode("error")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            h_req = h_in.detach().clone().requires_grad_(True)
            out = head(h_req, fm8_partition_id=fm8, check_finite=False)
            for mode in ("discrete_q2", "discrete_oq", "sqf_linear"):
                c_loss = crps_mix_loss_fp64(
                    out.quantiles_log,
                    out.p_ruin,
                    out.ruin_recovery_factor,
                    y_simp,
                    mask_valid=mask_v,
                    horizon_scales=(0.01,) * 10,
                    crps_mode=mode,
                    use_fused_kernel=False,
                    check_finite=False,
                )
                assert c_loss.dtype == torch.float64
            bd = compute_unified_horizon_loss(
                out,
                target_simple=y_simp,
                target_log=y_log,
                is_ruin_terminal=is_ruin,
                mask_valid=mask_v,
                horizon_scales=(0.01,) * 10,
                use_fused_kernel=False,
                check_finite=False,
            )
            bd.total_loss.backward()
        assert guard.clean and guard.total_syncs == 0
        eager_total = bd.total_loss.detach().clone()
        eager_grad = h_req.grad.detach().clone() if h_req.grad is not None else None
        assert eager_grad is not None
        del out, bd, c_loss, h_req

        # Full CUDAGraph capture & replay under strict sync-debug error mode
        static_h = h_in.detach().clone().requires_grad_(True)
        static_y = y_simp.detach().clone()
        static_ylog = y_log.detach().clone()
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            out_w = head_g(static_h, fm8_partition_id=fm8, check_finite=False)
            loss_w = compute_unified_horizon_loss(
                out_w,
                target_simple=static_y,
                target_log=static_ylog,
                is_ruin_terminal=is_ruin,
                mask_valid=mask_v,
                horizon_scales=(0.01,) * 10,
                use_fused_kernel=False,
                check_finite=False,
            ).total_loss
            loss_w.backward()
            del out_w, loss_w
        torch.cuda.current_stream(dev).wait_stream(s)
        head_g.zero_grad(set_to_none=True)
        static_h.grad = None

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out_g = head_g(static_h, fm8_partition_id=fm8, check_finite=False)
            loss_g = compute_unified_horizon_loss(
                out_g,
                target_simple=static_y,
                target_log=static_ylog,
                is_ruin_terminal=is_ruin,
                mask_valid=mask_v,
                horizon_scales=(0.01,) * 10,
                use_fused_kernel=False,
                check_finite=False,
            ).total_loss
            loss_g.backward()
        g.replay()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    torch.cuda.synchronize(dev)
    assert math.isfinite(float(loss_g.item()))
    assert abs(float(loss_g.item()) - float(eager_total.item())) <= 1e-12
    assert static_h.grad is not None
    assert torch.allclose(static_h.grad, eager_grad, rtol=1e-6, atol=1e-6)


def test_exp_20ep_bug01_audit_p1_inference_mode_cache_no_backward_poison() -> None:
    """[Audit #3051 P1-1] Caching under torch.inference_mode() must NOT poison training backward."""
    from mars_titan.v15.families import unified_horizon_head as uhh_mod

    enforce_strict_ieee_fp32_knobs()
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda:0"))

    for dev in devs:
        uhh_mod._UHH_DEVICE_FP64_VEC_CACHE.clear()
        uhh_mod._UHH_DEVICE_INT64_VEC_CACHE.clear()
        gen = torch.Generator(device="cpu").manual_seed(3051)
        head = uhh_mod.UnifiedHorizonHead(uhh_mod.UnifiedHorizonHeadConfig(hidden_dim=16)).to(dev)
        h_in = torch.randn((8, 16), generator=gen, dtype=torch.float32).to(dev)
        y_simp = (0.02 * torch.randn((8, 10), generator=gen, dtype=torch.float64)).to(dev)
        y_log = torch.log1p(y_simp.clamp(min=-0.9))
        is_ruin = torch.zeros((8, 10), dtype=torch.bool, device=dev)
        mask_v = torch.ones((8, 10), dtype=torch.bool, device=dev)
        fm8 = torch.tensor([17, 17, 35, 35] * 2, dtype=torch.int64, device=dev)

        # Populate caches inside torch.inference_mode()
        with torch.inference_mode():
            out_inf = head(h_in, fm8_partition_id=fm8, check_finite=False)
            _ = uhh_mod.extract_10_from_12_horizons(
                torch.zeros((8, 12), dtype=torch.float32, device=dev)
            )
            for mode in ("discrete_q2", "discrete_oq", "sqf_linear"):
                _ = uhh_mod.crps_mix_loss_fp64(
                    out_inf.quantiles_log,
                    out_inf.p_ruin,
                    out_inf.ruin_recovery_factor,
                    y_simp,
                    mask_valid=mask_v,
                    horizon_scales=(0.01,) * 10,
                    crps_mode=mode,
                    use_fused_kernel=False,
                    check_finite=False,
                )
            _ = uhh_mod.pinball_loss_fp64(
                out_inf.quantiles_log,
                y_log,
                mask_log=mask_v,
                horizon_scales=(0.01,) * 10,
                check_finite=False,
            )

        # Immediately run training backward reusing those cached tensors (MUST NOT raise!)
        h_tr = h_in.detach().clone().requires_grad_(True)
        out_tr = head(h_tr, fm8_partition_id=fm8, check_finite=False)
        loss_tr = uhh_mod.compute_unified_horizon_loss(
            out_tr,
            target_simple=y_simp,
            target_log=y_log,
            is_ruin_terminal=is_ruin,
            mask_valid=mask_v,
            horizon_scales=(0.01,) * 10,
            use_fused_kernel=False,
            check_finite=False,
        ).total_loss
        loss_tr.backward()
        assert bool(torch.isfinite(loss_tr))
        assert h_tr.grad is not None and bool(torch.isfinite(h_tr.grad).all())


def test_pass4_crps_mix_large_n_discrete_q2_zero_4d_memory_parity_and_cudagraph() -> None:
    """Verifies `#3075` large-N zero-4D `discrete_q2` exact parity, 0 syncs, CUDAGraph & VRAM."""
    import gc
    import warnings

    from mars_titan.v15.families import unified_horizon_head as uhh_mod

    enforce_strict_ieee_fp32_knobs()
    # 1) CPU FP64 exact parity at N=300 (300*10=3000 > 2560 threshold) vs discrete_oq & naive Q^2
    gen = torch.Generator(device="cpu").manual_seed(3075)
    n_cpu, h_dim, q_dim = 300, 10, 19
    q_c = (
        (
            torch.linspace(-0.25, 0.25, q_dim, dtype=torch.float64).view(1, 1, q_dim)
            + 0.01 * torch.randn((n_cpu, h_dim, q_dim), generator=gen, dtype=torch.float64)
        )
        .sort(dim=-1)
        .values
    )
    p_c = torch.full((n_cpu, h_dim), 0.04, dtype=torch.float64)
    r_c = torch.full((n_cpu, h_dim), 0.25, dtype=torch.float64)
    y_c = 0.05 * torch.randn((n_cpu, h_dim), generator=gen, dtype=torch.float64)

    qa, pa, ra = (
        q_c.clone().requires_grad_(True),
        p_c.clone().requires_grad_(True),
        r_c.clone().requires_grad_(True),
    )
    qb, pb, rb = (
        q_c.clone().requires_grad_(True),
        p_c.clone().requires_grad_(True),
        r_c.clone().requires_grad_(True),
    )
    la = uhh_mod.crps_mix_loss_fp64(
        qa, pa, ra, y_c, crps_mode="discrete_q2", use_fused_kernel=False
    )
    lb = uhh_mod.crps_mix_loss_fp64(
        qb, pb, rb, y_c, crps_mode="discrete_oq", use_fused_kernel=False
    )
    assert abs(float(la.detach()) - float(lb.detach())) < 1e-13
    la.backward()
    lb.backward()
    assert qa.grad is not None and qb.grad is not None
    assert float((qa.grad - qb.grad).abs().max()) < 1e-13
    assert pa.grad is not None and pb.grad is not None
    assert float((pa.grad - pb.grad).abs().max()) < 1e-13

    if not torch.cuda.is_available():
        return
    dev = torch.device("cuda:0")
    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)

    # 2) CUDA N=2048, H=10, Q=19: low VRAM (< 0.20 GiB vs 0.422 GiB), 0 syncs, CUDAGraph PASS!
    n_gpu = 2048
    qg = (
        torch.linspace(-0.2, 0.2, q_dim, device=dev, dtype=torch.float32)
        .view(1, 1, q_dim)
        .expand(n_gpu, h_dim, q_dim)
        .contiguous()
        .requires_grad_(True)
    )
    pg = torch.full((n_gpu, h_dim), 0.05, device=dev, dtype=torch.float32, requires_grad=True)
    rg = torch.full((n_gpu, h_dim), 0.25, device=dev, dtype=torch.float32, requires_grad=True)
    yg = torch.randn((n_gpu, h_dim), device=dev, dtype=torch.float32) * 0.05

    # Warmup cache once before strict sync check
    _ = uhh_mod.crps_mix_loss_fp64(
        qg.detach(), pg.detach(), rg.detach(), yg, crps_mode="discrete_q2", use_fused_kernel=False
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.cuda.set_sync_debug_mode("error")
    try:
        lg = uhh_mod.crps_mix_loss_fp64(
            qg, pg, rg, yg, crps_mode="discrete_q2", use_fused_kernel=False, check_finite=False
        )
        lg.backward()
    finally:
        torch.cuda.set_sync_debug_mode(0)
    delta_gib = (torch.cuda.max_memory_allocated(dev) - base_alloc) / (1024**3)
    assert bool(torch.isfinite(lg.detach()))
    assert qg.grad is not None and bool(torch.isfinite(qg.grad).all())
    assert delta_gib < 0.20, f"CRPS_q2(N=2048) delta alloc {delta_gib:.4f} GiB >= 0.20 GiB"

    # CUDAGraph capture + replay
    qg_cg = qg.detach().clone().requires_grad_(True)
    pg_cg = pg.detach().clone().requires_grad_(True)
    rg_cg = rg.detach().clone().requires_grad_(True)
    s = torch.cuda.Stream(device=dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        for _ in range(2):
            qg_cg.grad = None
            pg_cg.grad = None
            rg_cg.grad = None
            l_w = uhh_mod.crps_mix_loss_fp64(
                qg_cg,
                pg_cg,
                rg_cg,
                yg,
                crps_mode="discrete_q2",
                use_fused_kernel=False,
                check_finite=False,
            )
            l_w.backward()
            del l_w
    torch.cuda.current_stream(dev).wait_stream(s)
    g_cg = torch.cuda.CUDAGraph()
    qg_cg.grad = None
    pg_cg.grad = None
    rg_cg.grad = None
    with torch.cuda.graph(g_cg):
        l_cg = uhh_mod.crps_mix_loss_fp64(
            qg_cg,
            pg_cg,
            rg_cg,
            yg,
            crps_mode="discrete_q2",
            use_fused_kernel=False,
            check_finite=False,
        )
        l_cg.backward()
    g_cg.replay()
    torch.cuda.synchronize()
    assert abs(float(l_cg.detach()) - float(lg.detach())) < 1e-6


@given(
    offset_exp=st.floats(min_value=-4.0, max_value=4.3, allow_nan=False, allow_infinity=False),
    tie_mode=st.sampled_from(["none", "half_tied", "all_tied"]),
    seed=st.integers(min_value=1, max_value=9999),
)
@settings(derandomize=True, database=None, deadline=None, max_examples=12)
def test_pass5_crps_step_cdf_oq_shift_invariance_and_nan_safety_property(
    offset_exp: float, tie_mode: str, seed: int
) -> None:
    """[#3096/#3099 P0-1/P2-1] O(Q log Q) CRPS matches O(Q^2) <= 1e-14 at 10^4 offset + NaN-safe."""
    from mars_titan.v15.families import unified_horizon_head as uhh_mod

    enforce_strict_ieee_fp32_knobs()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    offset = 10.0**offset_exp
    base = offset + 1e-3 * torch.randn((4, 3, 20), generator=gen, dtype=torch.float64)
    if tie_mode == "half_tied":
        base[..., 5:15] = offset + 2.5e-4
    elif tie_mode == "all_tied":
        base[...] = offset + 1.0e-4
    raw_m = torch.rand((4, 3, 20), generator=gen, dtype=torch.float64) + 0.05
    masses_base = raw_m / raw_m.sum(dim=-1, keepdim=True)
    y_val = offset + 1e-3 * torch.randn((4, 3), generator=gen, dtype=torch.float64)

    a_oq = base.clone().requires_grad_(True)
    m_oq = masses_base.clone().requires_grad_(True)
    a_q2 = base.clone().requires_grad_(True)
    m_q2 = masses_base.clone().requires_grad_(True)

    c_oq = uhh_mod._crps_step_cdf_oq_fp64(a_oq, m_oq, y_val)
    t1 = (m_q2 * torch.abs(a_q2 - y_val.unsqueeze(-1))).sum(dim=-1)
    pair_d = torch.abs(a_q2.unsqueeze(-1) - a_q2.unsqueeze(-2))
    pair_m = m_q2.unsqueeze(-1) * m_q2.unsqueeze(-2)
    c_q2 = torch.clamp(t1 - 0.5 * (pair_m * pair_d).sum(dim=(-1, -2)), min=0.0)

    assert float((c_oq.detach() - c_q2.detach()).abs().max()) <= 1e-14
    c_oq.sum().backward()
    c_q2.sum().backward()
    assert a_oq.grad is not None and a_q2.grad is not None
    assert m_oq.grad is not None and m_q2.grad is not None
    assert float((a_oq.grad - a_q2.grad).abs().max()) <= 1e-14
    assert float((m_oq.grad - m_q2.grad).abs().max()) <= 1e-14

    # Single NaN atom must NEVER OOB gather on CPU; propagates NaN cleanly on active row
    a_nan = base.clone()
    a_nan[0, 0, 3] = float("nan")
    c_nan = uhh_mod._crps_step_cdf_oq_fp64(a_nan, masses_base, y_val)
    assert bool(torch.isnan(c_nan[0, 0]))
    assert bool(torch.isfinite(c_nan[1:]).all())


def test_pass5_crps_oq_nan_zero_device_assert_and_ce02_pad_quarantine() -> None:
    """Closes `#3096/#3099 [P0-1, P2-1]` & `#3093 [CE-02]` on CPU + CUDA (0 device-side asserts)."""
    import dataclasses
    import warnings

    from mars_titan.v15.families import unified_horizon_head as uhh_mod
    from mars_titan.v15.tier_b.wave4_geometry_loss_and_traces import HEDProperLoss

    enforce_strict_ieee_fp32_knobs()

    # 1) Exact large-offset expm1(10) shift precision (<= 1e-14 vs O(Q^2) ref)
    gen = torch.Generator(device="cpu").manual_seed(31001)
    c_off = math.expm1(10.0)
    atoms_hi = (c_off + 1e-3 * torch.randn((8, 4, 20), generator=gen, dtype=torch.float64)).sort(
        dim=-1
    )[0]
    m_hi = torch.full((8, 4, 20), 0.05, dtype=torch.float64)
    y_hi = c_off + 1e-3 * torch.randn((8, 4), generator=gen, dtype=torch.float64)
    val_oq = uhh_mod._crps_step_cdf_oq_fp64(atoms_hi, m_hi, y_hi)
    val_q2 = torch.clamp(
        (m_hi * torch.abs(atoms_hi - y_hi.unsqueeze(-1))).sum(dim=-1)
        - 0.5
        * (
            (m_hi.unsqueeze(-1) * m_hi.unsqueeze(-2))
            * torch.abs(atoms_hi.unsqueeze(-1) - atoms_hi.unsqueeze(-2))
        ).sum(dim=(-1, -2)),
        min=0.0,
    )
    assert float((val_oq - val_q2).abs().max()) <= 1e-14

    # 2) `#3093 [CE-02]`: PAD (mask_valid=False / mask_log=False) NaN quarantine + fail-closed args
    head = uhh_mod.UnifiedHorizonHead(uhh_mod.UnifiedHorizonHeadConfig(hidden_dim=16))
    h_in = torch.randn((8, 16), generator=gen, dtype=torch.float32)
    y_s = 0.02 * torch.randn((8, 10), generator=gen, dtype=torch.float64)
    y_l = torch.log1p(y_s.clamp(min=-0.9))
    is_ruin = torch.zeros((8, 10), dtype=torch.bool)
    mask_v = torch.ones((8, 10), dtype=torch.bool)
    mask_v[3, :] = False
    out_clean = head(h_in, check_finite=False)
    bd_clean = uhh_mod.compute_unified_horizon_loss(
        out_clean,
        target_simple=y_s,
        target_log=y_l,
        is_ruin_terminal=is_ruin,
        mask_valid=mask_v,
        use_fused_kernel=False,
        check_finite=False,
    )
    q_bad = out_clean.quantiles_log.detach().clone()
    q_bad[3] = float("nan")
    q_bad.requires_grad_(True)
    muq_bad = out_clean.mu_log_quadrature.detach().clone()
    muq_bad[3] = float("nan")
    muq_bad.requires_grad_(True)
    mut_bad = out_clean.mu_log_telescoped.detach().clone()
    mut_bad[3] = float("nan")
    mut_bad.requires_grad_(True)
    rl_bad = out_clean.ruin_logits.detach().clone()
    rl_bad[3] = float("nan")
    rl_bad.requires_grad_(True)
    pr_bad = out_clean.p_ruin.detach().clone()
    pr_bad[3] = float("nan")
    pr_bad.requires_grad_(True)
    rec_bad = out_clean.ruin_recovery_factor.detach().clone()
    rec_bad[3] = float("nan")
    rec_bad.requires_grad_(True)
    esr_bad = out_clean.expected_simple_return.detach().clone()
    esr_bad[3] = float("nan")
    al_bad = out_clean.abstain_logits.detach().clone()
    al_bad[3] = float("nan")
    al_bad.requires_grad_(True)

    out_bad = dataclasses.replace(
        out_clean,
        quantiles_log=q_bad,
        mu_log_quadrature=muq_bad,
        mu_log_telescoped=mut_bad,
        expected_simple_return=esr_bad,
        p_ruin=pr_bad,
        ruin_logits=rl_bad,
        ruin_recovery_factor=rec_bad,
        p_abstain=out_clean.p_abstain.detach().clone(),
        abstain_logits=al_bad,
    )
    bd_bad = uhh_mod.compute_unified_horizon_loss(
        out_bad,
        target_simple=y_s,
        target_log=y_l,
        is_ruin_terminal=is_ruin,
        mask_valid=mask_v,
        use_fused_kernel=False,
        check_finite=False,
    )
    for fld in (
        "total_loss",
        "crps_mix_loss",
        "pinball_loss",
        "telescoping_loss",
        "ruin_bce_loss",
        "ruin_recovery_loss",
        "abstain_calibration_loss",
    ):
        v_clean = float(getattr(bd_clean, fld).detach())
        v_bad = float(getattr(bd_bad, fld).detach())
        assert math.isfinite(v_bad), f"{fld} leaked NaN on masked-out PAD row"
        assert abs(v_bad - v_clean) <= 1e-14, f"{fld} mismatch: {v_bad} vs {v_clean}"
    bd_bad.total_loss.backward()
    for t_chk in (q_bad, muq_bad, mut_bad, rl_bad, pr_bad, rec_bad, al_bad):
        assert t_chk.grad is not None
        assert bool(torch.isfinite(t_chk.grad).all())
        assert float(t_chk.grad[3].abs().max()) == 0.0

    # Fail-closed validation in telescoping_consistency_loss_fp64
    with pytest.raises(ValueError, match="huber_delta must be finite and > 0"):
        uhh_mod.telescoping_consistency_loss_fp64(out_clean, huber_delta=-1.0)
    with pytest.raises(ValueError, match="huber_delta must be finite and > 0"):
        uhh_mod.telescoping_consistency_loss_fp64(out_clean, huber_delta=0.0)
    with pytest.raises(ValueError, match="vr_min .* must be <= vr_max"):
        uhh_mod.telescoping_consistency_loss_fp64(out_clean, vr_min=5.0, vr_max=0.1)
    with pytest.raises(ValueError, match="vr_min must be finite and > 0"):
        uhh_mod.telescoping_consistency_loss_fp64(out_clean, vr_min=0.0)
    with pytest.raises(ValueError, match="w_vr_barrier must be finite and >= 0"):
        uhh_mod.telescoping_consistency_loss_fp64(out_clean, w_vr_barrier=-0.1)

    # 3) `#3096/#3099 [P0-1]`: N=300 discrete_q2 & HEDProperLoss with NaN atoms on CPU & CUDA
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))
    for dev in devices:
        # (a) Masked-out NaN -> finite loss & 0.0 grad, 0 host syncs, 0 device-side assert
        q_m = torch.zeros((300, 10, 19), device=dev, dtype=torch.float32)
        q_m[0, 0, 3] = float("nan")
        q_m.requires_grad_(True)
        p_m = torch.full((300, 10), 0.02, device=dev, dtype=torch.float32, requires_grad=True)
        r_m = torch.full((300, 10), 0.40, device=dev, dtype=torch.float32, requires_grad=True)
        y_m = torch.zeros((300, 10), device=dev, dtype=torch.float32)
        m_v = torch.ones((300, 10), device=dev, dtype=torch.bool)
        m_v[0, 0] = False

        # Prepare all CUDA tensors & modules before enabling strict sync-debug error mode
        q_act = torch.zeros((300, 10, 19), device=dev, dtype=torch.float32)
        q_act[0, 0, 3] = float("nan")
        m_all_true = torch.ones((300, 10), device=dev, dtype=torch.bool)
        hed = HEDProperLoss(d_model=8, n_horizons=4, n_particles=8).to(device=dev)
        gen_hed = torch.Generator(device="cpu").manual_seed(31002)
        h_hed = torch.randn((8, 8), generator=gen_hed, dtype=torch.float32).to(device=dev)
        q_hed_pad = torch.zeros((8, 4, 19), device=dev, dtype=torch.float32)
        q_hed_pad[0, 0, 3] = float("nan")
        q_hed_pad.requires_grad_(True)
        p_hed = torch.full((8, 4), 0.02, device=dev, dtype=torch.float32)
        r_hed = torch.full((8, 4), 0.40, device=dev, dtype=torch.float32)
        y_hed = torch.zeros((8, 4), device=dev, dtype=torch.float32)
        fm8_pad = torch.tensor([-1, 17, 17, 17, 35, 35, 35, 35], device=dev, dtype=torch.int64)
        q_hed_act = torch.zeros((8, 4, 19), device=dev, dtype=torch.float32)
        q_hed_act[1, 0, 3] = float("nan")

        # Warmup cached omega vector once before strict sync debug check on CUDA
        if dev.type == "cuda":
            _ = uhh_mod._get_cached_device_fp64_vector(
                dev, uhh_mod.compute_canonical_quadrature_weights(uhh_mod.CANONICAL_QUANTILE_LEVELS)
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                torch.cuda.set_sync_debug_mode("error")
        try:
            l_masked = uhh_mod.crps_mix_loss_fp64(
                q_m,
                p_m,
                r_m,
                y_m,
                mask_valid=m_v,
                crps_mode="discrete_q2",
                use_fused_kernel=False,
                check_finite=False,
            )
            l_masked.backward()

            # (b) Active NaN -> propagates NaN cleanly WITHOUT CUDA device-side assert!
            l_active = uhh_mod.crps_mix_loss_fp64(
                q_act,
                p_m.detach(),
                r_m.detach(),
                y_m,
                mask_valid=m_all_true,
                crps_mode="discrete_q2",
                use_fused_kernel=False,
                check_finite=False,
            )

            # (c) HEDProperLoss active NaN & PAD (-1) NaN -> 0 OOB gather / 0 device-side assert!
            hed_pad_loss = hed(
                h_hed,
                q_hed_pad,
                p_hed,
                r_hed,
                y_hed,
                fm8_partition_ids=fm8_pad,
            )
            hed_pad_loss.backward()

            hed_act_loss = hed(
                h_hed,
                q_hed_act,
                p_hed,
                r_hed,
                y_hed,
                fm8_partition_ids=fm8_pad,
            )
        finally:
            if dev.type == "cuda":
                torch.cuda.set_sync_debug_mode(0)

        if dev.type == "cuda":
            torch.cuda.synchronize()
        assert bool(torch.isfinite(l_masked.detach()))
        assert q_m.grad is not None and bool(torch.isfinite(q_m.grad).all())
        assert float(q_m.grad[0, 0].abs().max()) == 0.0
        assert bool(torch.isnan(l_active.detach()))
        assert bool(torch.isfinite(hed_pad_loss.detach()))
        assert q_hed_pad.grad is not None and bool(torch.isfinite(q_hed_pad.grad).all())
        assert float(q_hed_pad.grad[0].abs().max()) == 0.0
        assert bool(torch.isnan(hed_act_loss.detach()))
