"""Deterministic Hypothesis property-based invariant suite for MARS-TITAN V14.

Verifies mathematical & safety invariants across randomized extreme inputs (`derandomize=True`,
`deadline=None`, zero flakiness, strict IEEE FP32, plain repo-root pytest with no extra PYTHONPATH):

  1. `HiddenRankFloorRegularizer`: exact scale invariance (`1e-30..1e30`), constant-row rank 0,
     finite forward/backward (`0` `Inf - Inf` / `NaN`).
  2. `vicreg_covariance_loss`: finite forward & backward across arbitrary mixed column scales
     (including zero columns next to `1e20` columns) and arbitrary `gamma in [0.25, 4.0]`.
  3. `CausalFisherMetricTransport`: finiteness, symmetry, and PSD invariants on `s_cov_traces`
     across extreme trace scales (`1e-12..2e38`) and `N in [1, 16]`.
  4. `DecisionFocusedNetSharpeLoss` & `v127._forward_dfl_window_with_carry`: bounded loss &
     bounded gradients across arbitrary prediction scales (`1e-12..1e4`) and all-positive windows.
  5. `v127._compute_v12_7_val_score_from_metrics`: universal two-tier invariant — ANY finite
     positive-IC epoch (`val_ic > 0`) strictly beats ANY non-positive-IC epoch (`val_ic <= 0`)
     in BOTH adaptive and fixed modes.
  6. `CausalWeightEMA` & `CrossSectionalJEPAPretrainer.update_target_ema`: bit-exact preservation
     on `found_inf=True` even at `±2e38`, plus exact SWA arithmetic mean of accepted iterates.
  7. `AdaptiveLearningConvergenceController`: never stops before `effective_min_epochs`, never
     triggers `erank_collapse_guard` on `is_best=True`, never increments `no_improve_epochs` on
     `steps_in_epoch=0`, and bit-exact mid-run `state_dict`/`load_state_dict` parity.
  8. `_assert_pre2024_and_fm8` & F5 asset-ID alignment: strict pre-2024 (`< 19723`) seal across
     Python int / Tensor / ndarray / list representations, and last-duplicate-wins permutation
     invariance on asset IDs without crashes.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import nn

from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import DecisionFocusedNetSharpeLoss
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    CausalWeightEMA,
    CrossSectionalJEPAPretrainer,
    HiddenRankFloorRegularizer,
)
from mars_titan.models.mmarrs.dl_training_sota import vicreg_covariance_loss
from mars_titan.models.mmarrs.riemannian_gauge_alpha_sota import (
    CausalFisherMetricTransport,
    RiemannianGaugeConfig,
)
from scripts.run_v12_7_dfl_sharpe_symplectic_gpu_fp32 import (
    _compute_v12_7_val_score_from_metrics,
    _forward_dfl_window_with_carry,
)
from scripts.train_and_certify_5families_fp32 import _assert_pre2024_and_fm8

_HYP_SETTINGS = settings(derandomize=True, deadline=None, max_examples=50)
_HYP_FAST = settings(derandomize=True, deadline=None, max_examples=35)


# =============================================================================
# 1. HiddenRankFloorRegularizer Scale Invariance & Overflow-Free Forward/Backward
# =============================================================================


@_HYP_SETTINGS
@given(
    log10_scale=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    k_rank=st.integers(min_value=1, max_value=4),
    dim=st.integers(min_value=4, max_value=12),
)
def test_prop_1_hidden_rank_floor_scale_invariance_and_finite_grads(
    log10_scale: float,
    k_rank: int,
    dim: int,
) -> None:
    """Orthogonal rank-`k` rows scaled by `10^log10_scale` yield exact PR=`k` and finite grads."""
    scale = 10.0**log10_scale
    probe = HiddenRankFloorRegularizer(std_floor=1.0, w_var=1.0, w_cov=0.04)
    # 2*k rows: +e_0, -e_0, ..., +e_{k-1}, -e_{k-1} -> exact diagonal covariance of rank k
    rows = []
    for j in range(k_rank):
        v = torch.zeros(dim, dtype=torch.float32)
        v[j] = 1.0
        rows.append(v)
        rows.append(-v)
    h = (torch.stack(rows, dim=0) * scale).detach().requires_grad_(True)
    out = probe(h)
    pr = float(out["participation_rank"].item())
    assert math.isfinite(pr)
    assert math.isclose(pr, float(k_rank), rel_tol=1e-3, abs_tol=1e-3)
    assert torch.isfinite(out["cov_loss"])
    assert float(out["cov_loss"].item()) <= 1e-5
    assert torch.isfinite(out["total"])
    out["total"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


@_HYP_FAST
@given(
    const_val=st.one_of(
        st.just(0.0),
        st.floats(min_value=-1e20, max_value=1e20, allow_nan=False, allow_infinity=False),
    ),
    n_rows=st.integers(min_value=2, max_value=16),
    dim=st.integers(min_value=2, max_value=12),
)
def test_prop_1b_hidden_rank_floor_constant_rows_always_rank_zero(
    const_val: float,
    n_rows: int,
    dim: int,
) -> None:
    """Identical rows at ANY finite constant value always produce exact participation_rank=0.0."""
    probe = HiddenRankFloorRegularizer()
    h = torch.full((n_rows, dim), float(const_val), dtype=torch.float32, requires_grad=True)
    out = probe(h)
    assert float(out["participation_rank"].item()) == 0.0
    assert torch.isfinite(out["total"])
    out["total"].backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


# =============================================================================
# 2. VICReg Covariance Loss Mixed-Scale Finite Forward & Backward
# =============================================================================


@_HYP_SETTINGS
@given(
    col_exps=st.lists(
        st.one_of(
            st.just(None),  # exact zero column!
            st.floats(min_value=-10.0, max_value=22.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=8,
    ),
    gamma=st.floats(min_value=0.25, max_value=4.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_2_vicreg_covariance_mixed_scales_and_gamma_finite_backward(
    col_exps: list[float | None],
    gamma: float,
    seed: int,
) -> None:
    """Mixed zero + extreme-scale columns never produce NaN forward or NaN backward."""
    gen = torch.Generator().manual_seed(seed)
    n_rows = 8
    cols = []
    for e in col_exps:
        if e is None:
            cols.append(torch.zeros(n_rows, 1, dtype=torch.float32))
        else:
            c = torch.randn(n_rows, 1, generator=gen, dtype=torch.float32) * (10.0**e)
            cols.append(c)
    h = torch.cat(cols, dim=1).detach().requires_grad_(True)
    loss = vicreg_covariance_loss(h, gamma=gamma)
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


# =============================================================================
# 3. CausalFisherMetricTransport PSD / Symmetry / Finite Persistence
# =============================================================================


@_HYP_FAST
@given(
    log10_s=st.floats(min_value=-12.0, max_value=38.2, allow_nan=False, allow_infinity=False),
    n_assets=st.integers(min_value=1, max_value=12),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_3_gauge_metric_transport_persisted_cov_is_finite_symmetric_psd(
    log10_s: float,
    n_assets: int,
    seed: int,
) -> None:
    """Persisted `s_cov_traces` stays finite, symmetric, and PSD up to `2e38 * I`."""
    scale = min(2.0e38, 10.0**log10_s)
    gen = torch.Generator().manual_seed(seed)
    cfg = RiemannianGaugeConfig(hidden_dim=16, metric_rank=4)
    transport = CausalFisherMetricTransport(cfg)
    with torch.no_grad():
        transport.s_cov_traces.copy_(torch.eye(4, dtype=torch.float32) * scale)
    h = torch.randn(n_assets, 16, generator=gen, dtype=torch.float32)
    out, _ = transport(h, update_traces=True)
    assert torch.isfinite(out).all()
    s_mat = transport.s_cov_traces.detach()
    assert torch.isfinite(s_mat).all()
    torch.testing.assert_close(s_mat, s_mat.T, atol=1e-4, rtol=1e-4)
    # Use FP64 eigvalsh so LAPACK ssyevd does not choke on rank-deficient 1e-40 subnormals.
    eigs = torch.linalg.eigvalsh(s_mat.double())
    assert float(eigs.min().item()) >= -1e-3


# =============================================================================
# 4. V12.7 DFL Net-Sharpe Loss & Straight-Through Gradient Bound
# =============================================================================


@_HYP_FAST
@given(
    log10_sig=st.floats(min_value=-12.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    cost_rate=st.floats(min_value=0.0, max_value=0.005, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_prop_4_dfl_loss_and_grad_bounded_across_signal_scales(
    log10_sig: float,
    cost_rate: float,
    seed: int,
) -> None:
    """Both module and trainer DFL produce bounded loss and bounded grads across 1e-12..1e4."""
    gen = torch.Generator().manual_seed(seed)
    scale = 10.0**log10_sig
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=cost_rate, neutralize_factors=False)
    n_a = 8
    n_s = 10
    base_p = torch.randn(n_a, generator=gen, dtype=torch.float32)
    base_p = base_p - base_p.mean()
    if float(base_p.abs().max()) < 1e-6:
        base_p = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    # All-positive returns aligned with predictions (hardest down==0 regime!)
    y_vec = 0.002 * torch.sign(base_p) + 0.005 * torch.randn(
        n_a, generator=gen, dtype=torch.float32
    )
    aids = [torch.arange(n_a, dtype=torch.int64) for _ in range(n_s)]
    exps: list[torch.Tensor | None] = [None] * n_s

    p_m = [(base_p * scale).clone().detach().requires_grad_(True) for _ in range(n_s)]
    om = dfl.forward_window(p_m, [y_vec] * n_s, aids, exps)
    assert torch.isfinite(om["loss"]) and -25.0 <= float(om["loss"].item()) <= 25.0
    om["loss"].backward()
    for p in p_m:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) < 500.0

    p_t = [(base_p * scale).clone().detach().requires_grad_(True) for _ in range(n_s)]
    ot, _ = _forward_dfl_window_with_carry(dfl, p_t, [y_vec] * n_s, aids, exps)
    assert torch.isfinite(ot["loss"]) and -25.0 <= float(ot["loss"].item()) <= 25.0
    ot["loss"].backward()
    for p in p_t:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max().item()) < 500.0


# =============================================================================
# 5. V12.7 Positive-IC Eligibility Tier Universal Dominance
# =============================================================================


@_HYP_SETTINGS
@given(
    pos_ic=st.floats(min_value=1e-6, max_value=0.5, allow_nan=False, allow_infinity=False),
    neg_ic=st.floats(min_value=-0.5, max_value=0.0, allow_nan=False, allow_infinity=False),
    pos_icir=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    neg_icir=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    pos_crps=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    neg_crps=st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
    pos_sr=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    neg_sr=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    use_wsd=st.booleans(),
)
def test_prop_5_v12_7_positive_ic_strictly_dominates_nonpositive_ic(
    pos_ic: float,
    neg_ic: float,
    pos_icir: float,
    neg_icir: float,
    pos_crps: float,
    neg_crps: float,
    pos_sr: float,
    neg_sr: float,
    use_wsd: bool,
) -> None:
    """ANY finite positive-IC epoch strictly beats ANY non-positive-IC epoch in both modes."""
    s_pos = _compute_v12_7_val_score_from_metrics(
        val_ic=pos_ic,
        val_icir=pos_icir,
        val_crps=pos_crps,
        val_sr=pos_sr,
        use_adaptive_wsd=use_wsd,
    )
    s_neg = _compute_v12_7_val_score_from_metrics(
        val_ic=neg_ic,
        val_icir=neg_icir,
        val_crps=neg_crps,
        val_sr=neg_sr,
        use_adaptive_wsd=use_wsd,
    )
    assert math.isfinite(s_pos) and math.isfinite(s_neg)
    assert s_pos > -100.0 > s_neg


# =============================================================================
# 6. CausalWeightEMA / SWA Exact Arithmetic Mean & Extreme-Endpoint Rollback
# =============================================================================


@_HYP_SETTINGS
@given(
    events=st.lists(
        st.tuples(
            st.booleans(),  # True = accepted, False = rejected (found_inf=True)
            st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=15,
    )
)
def test_prop_6_swa_interleaved_rejections_match_exact_mean_of_accepted(
    events: list[tuple[bool, float]],
) -> None:
    """Interleaving rejected (`found_inf=True`) steps produces exact mean of accepted iterates."""
    m = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(7.25)
    swa = CausalWeightEMA(m, decay=0.9, mode="swa", use_warmup_decay=False)
    accepted_vals: list[float] = []
    for ok, val in events:
        with torch.no_grad():
            m.weight.fill_(val)
        swa.update(found_inf=torch.tensor(not ok))
        if ok:
            accepted_vals.append(val)

    assert swa.swa_count == len(accepted_vals)
    assert swa.num_updates == len(accepted_vals)
    if accepted_vals:
        expected = float(np.mean(np.asarray(accepted_vals, dtype=np.float64)))
        torch.testing.assert_close(
            swa.shadow["weight"],
            torch.full_like(m.weight, expected),
            atol=1e-2,
            rtol=1e-4,
        )
    else:
        torch.testing.assert_close(swa.shadow["weight"], torch.full_like(m.weight, 7.25))


@_HYP_FAST
@given(
    init_v=st.sampled_from([-2e38, -1e38, 0.0, 1e38, 2e38]),
    new_v=st.sampled_from([-2e38, -1e38, 0.0, 1e38, 2e38]),
    reject=st.booleans(),
)
def test_prop_6b_ema_and_jepa_target_finite_at_extreme_endpoints(
    init_v: float,
    new_v: float,
    reject: bool,
) -> None:
    """EMA and JEPA target updates stay finite at ±2e38 and bit-exact on rejection."""
    m = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        m.weight.fill_(init_v)
    ema = CausalWeightEMA(m, decay=0.95, mode="ema", use_warmup_decay=False)
    with torch.no_grad():
        m.weight.fill_(new_v)
    ema.update(found_inf=torch.tensor(reject))
    assert torch.isfinite(ema.shadow["weight"]).all()
    if reject:
        assert torch.equal(ema.shadow["weight"], torch.full_like(m.weight, init_v))

    jepa = CrossSectionalJEPAPretrainer(modality_dims=(4,), hidden_dim=8, n_landmarks=4, n_heads=2)
    with torch.no_grad():
        for pt, pc in zip(
            jepa.target_encoder.parameters(), jepa.context_encoder.parameters(), strict=True
        ):
            pt.fill_(init_v)
            pc.fill_(new_v)
    jepa.update_target_ema(found_inf=torch.tensor(reject))
    for pt in jepa.target_encoder.parameters():
        assert torch.isfinite(pt).all()
        if reject:
            assert torch.equal(pt, torch.full_like(pt, init_v))


# =============================================================================
# 7. AdaptiveLearningConvergenceController Safety & Resume-Parity Invariants
# =============================================================================


@_HYP_SETTINGS
@given(
    min_ep=st.integers(min_value=2, max_value=6),
    patience=st.integers(min_value=1, max_value=4),
    wd_ep=st.integers(min_value=0, max_value=3),
    traj=st.lists(
        st.tuples(
            st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([0, 10]),  # 0 = all-rejected epoch, 10 = accepted epoch
        ),
        min_size=3,
        max_size=14,
    ),
    split_frac=st.floats(min_value=0.2, max_value=0.8),
)
def test_prop_7_convergence_controller_invariants_and_resume_parity(
    min_ep: int,
    patience: int,
    wd_ep: int,
    traj: list[tuple[float, float, int]],
    split_frac: float,
) -> None:
    """Controller never false-kills warmup/best/rejected epochs and roundtrips bit-exact."""
    cfg = AdaptiveConvergenceConfig(
        min_epochs=min_ep,
        max_epochs=25,
        patience=patience,
        warmdown_epochs=wd_ep,
        grokking_grace_epochs=0,
    )
    ctrl_full = AdaptiveLearningConvergenceController(cfg)
    ctrl_res = AdaptiveLearningConvergenceController(cfg)
    split_idx = max(1, min(len(traj) - 1, int(len(traj) * split_frac)))

    for i, (ic, er, steps_n) in enumerate(traj):
        no_imp_before = ctrl_full.no_improve_epochs
        out_f = ctrl_full.step_epoch(
            val_rank_ic=ic,
            erank=er,
            hidden_dim=256,
            steps_in_epoch=steps_n,
        )
        # Invariant A: NEVER stop before effective_min_epochs
        if ctrl_full.epochs_run < ctrl_full.effective_min_epochs:
            assert out_f["should_stop"] is False
            assert ctrl_full.erank_collapse_strikes == 0
        # Invariant B: NEVER trigger erank_collapse_guard on a new best epoch
        if out_f["is_best_epoch"]:
            assert out_f["stop_reason"] != "erank_collapse_guard"
            assert ctrl_full.erank_collapse_strikes == 0
        # Invariant C: All-rejected epoch NEVER increments no_improve_epochs
        if steps_n == 0:
            assert ctrl_full.no_improve_epochs <= no_imp_before

        if i + 1 == split_idx:
            ctrl_res.load_state_dict(copy.deepcopy(ctrl_full.state_dict()))
        elif i + 1 > split_idx:
            out_r = ctrl_res.step_epoch(
                val_rank_ic=ic,
                erank=er,
                hidden_dim=256,
                steps_in_epoch=steps_n,
            )
            assert out_f == out_r
        if out_f["should_stop"]:
            break

    if ctrl_full.epochs_run > split_idx:
        assert ctrl_full.state_dict() == ctrl_res.state_dict()


# =============================================================================
# 8. Strict Pre-2024 Holdout Seal Invariant Across Representations
# =============================================================================


@_HYP_SETTINGS
@given(
    day_val=st.integers(min_value=10_000, max_value=22_000),
    repr_kind=st.sampled_from(["py_int", "tensor_1d", "tensor_mixed_hi", "ndarray", "list"]),
)
def test_prop_8_pre2024_seal_universal_cutoff_19723(day_val: int, repr_kind: str) -> None:
    """Every representation admits strictly `< 19723` and rejects `>= 19723`."""
    if repr_kind == "py_int":
        d_obj: object = day_val
        expect_ok = day_val < 19723
    elif repr_kind == "tensor_1d":
        d_obj = torch.tensor([day_val, day_val], dtype=torch.int64)
        expect_ok = day_val < 19723
    elif repr_kind == "tensor_mixed_hi":
        d_obj = torch.tensor([19720, day_val], dtype=torch.int64)
        expect_ok = day_val == 19720
    elif repr_kind == "ndarray":
        d_obj = np.array([day_val], dtype=np.int64)
        expect_ok = day_val < 19723
    else:
        d_obj = [day_val]
        expect_ok = day_val < 19723

    base = min(day_val, 19720) - 10
    splits = {
        "market": "US",
        "train": [{"day_int": base - 30}],
        "val": [{"day_int": base - 20}],
        "cal": [{"day_int": base - 10}],
        "eval": [{"day_int": d_obj}],
    }
    if expect_ok:
        max_d = _assert_pre2024_and_fm8(splits, "US")
        assert max_d < 19723
    else:
        with pytest.raises(RuntimeError, match="SEAL VIOLATION"):
            _assert_pre2024_and_fm8(splits, "US")
