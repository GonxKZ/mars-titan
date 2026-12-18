"""Permanent CPU verification suite for Per-Stock Multi-Horizon Forecast Adapter & §16 Metrics.

Verifies:
  1. `PerStockInstantForecastAdapter` attaches cleanly to ANY of the 5 canonical families
     (`F1..F5`), rejects any non-canonical/6th family fail-closed, preserves literal `0-ULP`
     parity when `enabled=False`, enforces strict IEEE-754 FP32 I/O + FP64 internal math
     (autocast-immune, FP16/BF16 rejected), zero host syncs (`CUDAGraph`-safe), `0*NaN`
     backward safety, and `torch.autograd.gradcheck`.
  2. Exact nested multi-horizon coherence across `15m / 30m / 1h / 4h` and `15m..1d`,
     exact linear-factor additive conservation (`< 1e-15`), exact Law-of-Total-Variance
     epistemic vs aleatoric separation (`< 1e-15`), monotone MAE/MFE envelopes, and
     half-life-sensitive decision economics `(ev_act_now, ev_wait, ev_abstain)`.
  3. `audit_multihorizon_coherence` passes on coherent outputs and catches every violation:
     survival inversion, mass conservation breach, MAE/MFE inversion, illegal linear
     quantile-sum assumption, illegal `sqrt(h)` quantile fabrication, and covariance-ignoring
     variance-sum assumption.
  4. `compute_per_stock_instant_metrics` computes exact §16 complementary metrics and NEVER
     replaces undefined metrics with `0.0` (always returns `value=None, defined=False, reason=...`).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.v15.canonical_horizons_and_first_passage import (
    FirstPassageOutcome,
    HorizonConflationError,
)
from mars_titan.v15.per_stock_instant_forecast import (
    CANONICAL_FAMILY_IDS,
    DecisionAction,
    PerStockInstantForecastAdapter,
    audit_multihorizon_coherence,
    build_nested_horizon_plan,
    compute_per_stock_instant_metrics,
    per_stock_instant_forecast_loss,
)


class _ZeroHostSyncAuditMode(TorchDispatchMode):
    """Detects any host-synchronizing ATen op (forbidden inside CUDAGraph capture)."""

    _FORBIDDEN_OPS = frozenset(
        {
            "aten._local_scalar_dense.default",
            "aten.nonzero.default",
            "aten.nonzero.out",
            "aten.equal.default",
            "aten.allclose.default",
            "aten.item.default",
        }
    )

    def __init__(self) -> None:
        super().__init__()
        self.forbidden_hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        op_name = str(func)
        if (
            op_name in self._FORBIDDEN_OPS
            or "nonzero" in op_name
            or "_local_scalar_dense" in op_name
        ):
            self.forbidden_hits.append(op_name)
        return func(*args, **(kwargs or {}))


# ---------------------------------------------------------------------------
# 1. Unified 5-Family Attachment, Toggle-OFF 0-ULP Parity & Nested Plan Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", CANONICAL_FAMILY_IDS)
def test_unified_5family_attachment_and_toggle_off_zero_ulp(family_id: str) -> None:
    # Toggle-OFF default guarantees literal 0-ULP zero-touch pass-through
    adapter_off = PerStockInstantForecastAdapter(in_dim=16, family_id=family_id, hidden_dim=12)
    assert adapter_off.enabled is False

    x = torch.randn(5, 16, dtype=torch.float32)
    rng_before = torch.get_rng_state()
    assert adapter_off.maybe_forward(x) is None
    assert torch.equal(rng_before, torch.get_rng_state())

    # Toggle-ON works identically across every canonical family F1..F5
    adapter_on = PerStockInstantForecastAdapter(
        in_dim=16, family_id=family_id, horizons=("15m", "30m", "1h", "4h"), enabled=True
    )
    out = adapter_on.maybe_forward(x)
    assert out is not None
    assert out.family_id == family_id
    assert out.horizon_plan.codes == ("15m", "30m", "1h", "4h")
    assert out.horizon_plan.step_counts == (1, 2, 4, 16)
    assert out.horizon_survival.shape == (5, 4)

    fp32_views = out.to_fp32_dict()
    for k, v in fp32_views.items():
        if k == "recommended_action":
            assert v.dtype == torch.int64
        else:
            assert v.dtype == torch.float32, f"{k} expected float32, got {v.dtype}"


def test_rejects_sixth_family_and_o20_o2o_conflation_in_nested_plan() -> None:
    with pytest.raises(ValueError, match="canonical families"):
        PerStockInstantForecastAdapter(in_dim=8, family_id="F6")

    # Supports intraday + daily nested grids cleanly
    plan_5 = build_nested_horizon_plan(("15m", "30m", "1h", "4h", "1d"))
    assert plan_5.codes == ("15m", "30m", "1h", "4h", "1d")
    assert plan_5.step_counts == (1, 2, 4, 16, 26)

    # Rejects O20 <-> O2O typo & non-increasing order
    with pytest.raises(HorizonConflationError):
        build_nested_horizon_plan(("15m", "H_O20"))
    with pytest.raises(ValueError, match="strictly increasing"):
        build_nested_horizon_plan(("1h", "30m"))


# ---------------------------------------------------------------------------
# 2. Exact Mathematical Conservation, Factor Decomp, Uncertainty & Economics
# ---------------------------------------------------------------------------


def test_exact_factor_uncertainty_excursion_coherence_and_decision_economics() -> None:
    torch.manual_seed(2026)
    adapter = PerStockInstantForecastAdapter(
        in_dim=12,
        family_id="F3",
        horizons=("15m", "30m", "1h", "4h"),
        hidden_dim=16,
        n_ensemble=4,
        enabled=True,
        default_exec_cost_bps=2.0,
    )
    x = torch.randn(10, 12, dtype=torch.float32)
    f_exp = torch.randn(10, 2, dtype=torch.float32)
    f_ret = torch.randn(10, 2, 4, dtype=torch.float32) * 0.005

    # Rejects sub-32-bit float inputs fail-closed
    with pytest.raises(TypeError):
        adapter(x.to(torch.float16))
    with pytest.raises(TypeError):
        adapter(x.to(torch.bfloat16))

    # Immune to ambient CPU bfloat16 autocast
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        out = adapter(x, factor_exposures=f_exp, factor_expected_returns=f_ret)

    # 1) Exact multi-horizon temporal coherence audit PASSES (< 1e-15)
    audit = audit_multihorizon_coherence(
        out.horizon_plan.codes,
        survival_probs=out.horizon_survival,
        cum_p_up=out.horizon_cum_p_up,
        cum_p_down=out.horizon_cum_p_down,
        mae_bounds=out.adverse_excursion_upper_q90,
        mfe_bounds=out.favorable_excursion_upper_q90,
        variances=out.uncertainty.total_variance,
    )
    assert audit.passed, f"coherence audit failed: {audit.flags}"
    assert audit.max_mass_conservation_err < 1e-15
    assert audit.max_survival_monotonicity_violation == 0.0
    assert audit.max_cum_hit_monotonicity_violation == 0.0
    assert audit.max_mae_monotonicity_violation == 0.0
    assert audit.max_mfe_monotonicity_violation == 0.0

    # 2) Exact linear-factor additive conservation (< 1e-15)
    fd = out.factor_decomp
    assert fd.max_decomposition_residual.item() < 1e-15
    assert (fd.idiosyncratic_share >= 0.0).all() and (fd.idiosyncratic_share <= 1.0).all()
    assert torch.equal(fd.incremental_residual, fd.idiosyncratic_component)

    # 3) Exact Law of Total Variance: total_var == aleatoric_var + epistemic_var (< 1e-15)
    unc = out.uncertainty
    var_err = (
        (unc.total_variance - (unc.aleatoric_variance + unc.epistemic_variance)).abs().max().item()
    )
    assert var_err < 1e-15
    assert (unc.aleatoric_variance > 0.0).all()
    assert (unc.epistemic_variance >= 0.0).all()
    assert (unc.epistemic_variance > 0.0).any()

    # 4) Excursion & event bounds (q90 >= median >= 0; mean >= 0 decoupled for skewed tails)
    assert (out.adverse_excursion_expected >= 0.0).all()
    assert (out.adverse_excursion_median >= 0.0).all()
    assert (out.adverse_excursion_upper_q90 >= out.adverse_excursion_median).all()
    assert (out.favorable_excursion_expected >= 0.0).all()
    assert (out.favorable_excursion_median >= 0.0).all()
    assert (out.favorable_excursion_upper_q90 >= out.favorable_excursion_median).all()
    for p_ev in (
        out.structural_events.prob_reversal,
        out.structural_events.prob_continuation,
        out.structural_events.prob_false_breakout,
        out.structural_events.prob_extreme_vol,
    ):
        assert (p_ev > 0.0).all() and (p_ev < 1.0).all()

    # 5) Decision economics: shorter half-life reduces ev_wait relative to ev_act_now
    de = out.decision_economics
    assert (de.ev_abstain == 0.0).all()
    assert (de.signal_half_life_steps > 0.25).all()
    assert ((de.one_step_decay_factor > 0.0) & (de.one_step_decay_factor < 1.0)).all()
    assert ((de.recommended_action >= 0) & (de.recommended_action <= 2)).all()

    with torch.no_grad():
        adapter.half_life_head.bias.fill_(-10.0)  # Very short half-life (~0.25 steps)
        out_fast_decay = adapter(x, factor_exposures=f_exp, factor_expected_returns=f_ret)
        adapter.half_life_head.bias.fill_(10.0)  # Very long half-life (~10.25 steps)
        out_slow_decay = adapter(x, factor_exposures=f_exp, factor_expected_returns=f_ret)
    signed_e = (
        out.horizon_cum_p_up - out.horizon_cum_p_down
    ) * out.factor_decomp.expected_total_return
    pos_e = signed_e > 0.0
    assert pos_e.any()
    assert (
        out_slow_decay.decision_economics.ev_wait >= out_fast_decay.decision_economics.ev_wait
    ).all()
    assert (
        out_slow_decay.decision_economics.ev_wait[pos_e]
        > out_fast_decay.decision_economics.ev_wait[pos_e]
    ).all()


# ---------------------------------------------------------------------------
# 3. Multi-Horizon Coherence Auditor — Catches Every Illegal Shortcut
# ---------------------------------------------------------------------------


def test_coherence_auditor_catches_all_violations_and_illegal_shortcuts() -> None:
    horizons = ("15m", "30m", "1h", "4h")

    # 1) Survival monotonicity inversion (30m survival > 15m survival!)
    bad_surv = np.array([[0.70, 0.75, 0.50, 0.30]])
    bad_up = np.array([[0.15, 0.12, 0.25, 0.35]])
    bad_dn = np.array([[0.15, 0.13, 0.25, 0.35]])
    a1 = audit_multihorizon_coherence(
        horizons, survival_probs=bad_surv, cum_p_up=bad_up, cum_p_down=bad_dn
    )
    assert not a1.passed
    assert "SURVIVAL_MONOTONICITY_VIOLATION" in a1.flags
    assert a1.n_survival_violations == 1

    # 2) Mass conservation violation
    a2 = audit_multihorizon_coherence(
        horizons,
        survival_probs=np.array([[0.70, 0.60, 0.50, 0.40]]),
        cum_p_up=np.array([[0.20, 0.25, 0.30, 0.35]]),
        cum_p_down=np.array([[0.20, 0.25, 0.30, 0.35]]),  # sum = 1.10!
    )
    assert not a2.passed
    assert "MASS_CONSERVATION_VIOLATION" in a2.flags
    assert a2.n_mass_violations == 4

    # 3) Illegal linear quantile-sum assumption Q(h) == (h/h_0) * Q(h_0)
    ok_surv = np.array([[0.80, 0.65, 0.50, 0.25]])
    ok_up = np.array([[0.10, 0.18, 0.25, 0.38]])
    ok_dn = np.array([[0.10, 0.17, 0.25, 0.37]])
    q_base = np.array([[[-0.01, 0.0, 0.01]]])  # [1, 1, 3]
    ratios = np.array([1.0, 2.0, 4.0, 16.0]).reshape(1, 4, 1)
    a3 = audit_multihorizon_coherence(
        horizons,
        survival_probs=ok_surv,
        cum_p_up=ok_up,
        cum_p_down=ok_dn,
        quantiles=q_base * ratios,
    )
    assert not a3.passed
    assert a3.illegal_quantile_sum_flagged
    assert "ILLEGAL_QUANTILE_SUM_ASSUMPTION" in a3.flags

    # 4) Illegal sqrt(h) quantile fabrication Q(h) == sqrt(h/h_0) * Q(h_0)
    a4 = audit_multihorizon_coherence(
        horizons,
        survival_probs=ok_surv,
        cum_p_up=ok_up,
        cum_p_down=ok_dn,
        quantiles=q_base * np.sqrt(ratios),
    )
    assert not a4.passed
    assert a4.illegal_sqrt_h_quantile_flagged
    assert "ILLEGAL_SQRT_H_QUANTILE_FABRICATION" in a4.flags

    # 5) Illegal covariance-ignoring IID variance sum Var(h) == (h/h_0) * Var(h_0)
    v_iid = np.array([[1e-4, 2e-4, 4e-4, 16e-4]])
    a5 = audit_multihorizon_coherence(
        horizons,
        survival_probs=ok_surv,
        cum_p_up=ok_up,
        cum_p_down=ok_dn,
        variances=v_iid,
        empirical_lag1_autocorr=0.12,
    )
    assert not a5.passed
    assert a5.illegal_variance_sum_flagged
    assert "ILLEGAL_COVARIANCE_IGNORING_VARIANCE_SUM" in a5.flags

    # 6) Non-IID covariance-aware variances PASS cleanly
    v_cov = np.array([[1e-4, 2.24e-4, 4.9e-4, 19.8e-4]])
    a6 = audit_multihorizon_coherence(
        horizons,
        survival_probs=ok_surv,
        cum_p_up=ok_up,
        cum_p_down=ok_dn,
        variances=v_cov,
        empirical_lag1_autocorr=0.12,
    )
    assert a6.passed


# ---------------------------------------------------------------------------
# 4. §16 Per-Stock / Per-Instant Metrics (ZERO Undefined -> 0.0!)
# ---------------------------------------------------------------------------


def test_per_stock_instant_metrics_exact_and_never_fills_undefined_with_zero() -> None:
    n = 12
    syms = np.array(["BTCUSDT"] * 6 + ["ETHUSDT"] * 6, dtype=object)
    ts = np.concatenate([np.arange(6), np.arange(6)]) * 900_000_000_000 + 1_700_000_000_000_000_000
    # Zero alerts fired (all probabilities < 0.50) & 100% abstained & constant signal!
    p3_no_alerts = np.tile(np.array([[0.34, 0.33, 0.33]]), (n, 1))
    rec_all_abstain = np.full(n, int(DecisionAction.ABSTAIN), dtype=np.int64)
    out_all_surv = np.full(n, int(FirstPassageOutcome.SURVIVE), dtype=np.int64)

    m_undef = compute_per_stock_instant_metrics(
        symbols=syms,
        timestamps_ns=ts,
        probs_3way=p3_no_alerts,
        predicted_hit_time_steps=np.full(n, 4.5),
        predicted_mae_expected=np.full(n, 0.002),
        predicted_mae_q90=np.full(n, 0.004),
        predicted_mfe_expected=np.full(n, 0.002),
        predicted_mfe_q90=np.full(n, 0.004),
        ev_act_now=np.full(n, -0.001),
        recommended_action=rec_all_abstain,
        realized_outcome=out_all_surv,
        realized_hit_step=np.full(n, 3, dtype=np.int64),
        realized_mae=np.full(n, 0.001),
        realized_mfe=np.full(n, 0.001),
        realized_terminal_return=np.zeros(n),
        barrier_up_log=0.003,
        barrier_down_log=0.003,
        alert_prob_threshold=0.50,
    )
    # Every undefined metric MUST be None with explicit reason (NEVER 0.0!)
    assert m_undef["temporal_precision_bounds"]["defined"] is False
    assert m_undef["temporal_precision_bounds"]["value"] is None
    assert m_undef["temporal_precision_bounds"]["reason"] == "no_alerts_fired"

    assert m_undef["time_to_event_mae_hits_steps"]["defined"] is False
    assert m_undef["time_to_event_mae_hits_steps"]["value"] is None
    assert m_undef["time_to_event_mae_hits_steps"]["reason"] == "no_barrier_hits_observed"

    assert m_undef["abstention_quality"]["acted_utility_bps_bounds"]["defined"] is False
    assert m_undef["abstention_quality"]["acted_utility_bps_bounds"]["value"] is None
    assert (
        m_undef["abstention_quality"]["acted_utility_bps_bounds"]["reason"]
        == "all_instants_abstained"
    )

    assert m_undef["signal_decay"]["signal_duration_bars"]["defined"] is False
    assert m_undef["signal_decay"]["signal_duration_bars"]["value"] is None
    assert m_undef["signal_decay"]["empirical_signal_half_life_bars"]["defined"] is False
    assert m_undef["signal_decay"]["empirical_signal_half_life_bars"]["value"] is None

    # Now test active alerts, partial-ID AMBIGUOUS_BOTH_TOUCHED, mixed ACT/ABSTAIN & regimes
    p3_active = np.array(
        [
            [0.10, 0.80, 0.10],
            [0.10, 0.75, 0.15],
            [0.20, 0.60, 0.20],
            [0.30, 0.35, 0.35],
            [0.15, 0.15, 0.70],
            [0.25, 0.20, 0.55],
            [0.10, 0.70, 0.20],
            [0.20, 0.55, 0.25],
            [0.40, 0.30, 0.30],
            [0.20, 0.25, 0.55],
            [0.15, 0.15, 0.70],
            [0.35, 0.35, 0.30],
        ],
        dtype=np.float64,
    )
    real_out = np.array(
        [
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.UP_HIT),
            int(FirstPassageOutcome.SURVIVE),
            int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
            int(FirstPassageOutcome.DOWN_HIT),
            int(FirstPassageOutcome.SURVIVE),
        ],
        dtype=np.int64,
    )
    rec_mix = np.array([1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], dtype=np.int64)  # 7 ACT_NOW, 5 ABSTAIN
    regimes = np.array(["low_vol"] * 6 + ["high_vol"] * 6, dtype=object)

    m_ok = compute_per_stock_instant_metrics(
        symbols=syms,
        timestamps_ns=ts,
        probs_3way=p3_active,
        predicted_hit_time_steps=np.full(n, 2.5),
        predicted_mae_expected=np.full(n, 0.002),
        predicted_mae_q90=np.full(n, 0.004),
        predicted_mfe_expected=np.full(n, 0.003),
        predicted_mfe_q90=np.full(n, 0.005),
        ev_act_now=np.linspace(0.001, -0.001, n),
        recommended_action=rec_mix,
        realized_outcome=real_out,
        realized_hit_step=np.array([0, 1, 2, 3, 1, 3, 0, 2, 3, 1, 0, 3], dtype=np.int64),
        realized_mae=np.full(n, 0.003),
        realized_mfe=np.full(n, 0.004),
        realized_terminal_return=np.zeros(n),
        barrier_up_log=0.003,
        barrier_down_log=0.003,
        regime_labels=regimes,
        alert_prob_threshold=0.50,
    )
    prec = m_ok["temporal_precision_bounds"]
    assert prec["defined"] is True
    assert prec["n_alerts"] == 9
    assert prec["n_ambiguous_alerts"] == 2
    assert prec["lower"] < prec["upper"]
    assert abs(prec["lower"] - 5 / 9) < 1e-12
    assert abs(prec["upper"] - 7 / 9) < 1e-12
    assert m_ok["abstention_quality"]["abstention_value_added_bps_bounds"]["defined"] is True
    assert set(m_ok["regime_conditioned"].keys()) == {"low_vol", "high_vol"}
    assert set(m_ok["per_stock"].keys()) == {"BTCUSDT", "ETHUSDT"}


# ---------------------------------------------------------------------------
# 5. Gradcheck, 0*NaN Backward Safety & Zero Host Syncs (CUDAGraph Safety)
# ---------------------------------------------------------------------------


def test_gradcheck_zero_times_nan_and_zero_host_syncs() -> None:
    torch.manual_seed(321)
    # 1) FP64 gradcheck through entire adapter + joint loss
    adapter_64 = PerStockInstantForecastAdapter(
        in_dim=4,
        family_id="F2",
        horizons=("15m", "30m"),
        hidden_dim=4,
        n_ensemble=2,
        enabled=True,
    ).double()
    x64 = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    fp_out = torch.tensor([0, 1, 3], dtype=torch.int64)
    fp_hs = torch.tensor([1, 0, 1], dtype=torch.int64)
    y_ret = torch.randn(3, 2, dtype=torch.float64) * 0.01
    y_mae = torch.rand(3, 2, dtype=torch.float64) * 0.01
    y_mfe = torch.rand(3, 2, dtype=torch.float64) * 0.01
    y_evt = torch.randint(0, 2, (3, 4, 2), dtype=torch.float64)

    def fn(inp: torch.Tensor) -> torch.Tensor:
        o = adapter_64(inp)
        return per_stock_instant_forecast_loss(
            o,
            fp_outcome=fp_out,
            fp_hit_step=fp_hs,
            realized_returns=y_ret,
            realized_mae=y_mae,
            realized_mfe=y_mfe,
            realized_events=y_evt,
        )

    assert torch.autograd.gradcheck(fn, (x64,), eps=1e-6, atol=1e-5, rtol=1e-4)

    # 2) 0*NaN poisoned masked-row backward safety + zero host syncs
    adapter = PerStockInstantForecastAdapter(
        in_dim=8,
        family_id="F4",
        horizons=("15m", "30m", "1h", "4h"),
        hidden_dim=12,
        n_ensemble=3,
        enabled=True,
    )
    x = torch.randn(6, 8, dtype=torch.float32)
    vm = torch.tensor([True, False, True, False, True, True], dtype=torch.bool)
    x_p = x.clone()
    x_p[1] = float("nan")
    x_p[3] = float("inf")
    x_p.requires_grad_(True)

    f_exp = torch.randn(6, 2, dtype=torch.float32)
    f_exp[1] = float("nan")
    f_ret = torch.randn(6, 2, 4, dtype=torch.float32) * 0.01
    f_ret[3] = float("-inf")
    y_ret_p = torch.randn(6, 4, dtype=torch.float32) * 0.01
    y_ret_p[1] = float("nan")
    y_mae_p = torch.rand(6, 4, dtype=torch.float32) * 0.01
    y_mae_p[3] = float("nan")
    y_mfe_p = torch.rand(6, 4, dtype=torch.float32) * 0.01
    y_evt_p = torch.randint(0, 2, (6, 4, 4), dtype=torch.float32)
    y_evt_p[1] = float("nan")
    out_p = torch.tensor([1, -99, 2, 999, 3, 0], dtype=torch.int64)
    hs_p = torch.tensor([2, -5, 5, 500, 0, 15], dtype=torch.int64)

    with _ZeroHostSyncAuditMode() as auditor:
        res = adapter(x_p, valid_mask=vm, factor_exposures=f_exp, factor_expected_returns=f_ret)
        loss = per_stock_instant_forecast_loss(
            res,
            fp_outcome=out_p,
            fp_hit_step=hs_p,
            realized_returns=y_ret_p,
            realized_mae=y_mae_p,
            realized_mfe=y_mfe_p,
            realized_events=y_evt_p,
            valid_mask=vm,
        )
        loss.backward()

    assert auditor.forbidden_hits == [], f"host syncs detected: {auditor.forbidden_hits}"
    assert torch.isfinite(loss)
    assert x_p.grad is not None and torch.isfinite(x_p.grad).all()
    assert (x_p.grad[~vm] == 0.0).all()
    for name, param in adapter.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite grad in {name}"


# ---------------------------------------------------------------------------
# 6. Regression Suite for #366 Hostile Audit (PSIF-1..PSIF-8)
# ---------------------------------------------------------------------------


def test_audit_366_psif_1_to_8_fail_closed_hardening() -> None:
    """Close ALL 8 live-reproduced defects (PSIF-1..8) from #366 hostile audit."""
    import json
    from pathlib import Path

    from mars_titan.profiling import scan_file_for_hidden_syncs
    from mars_titan.v15.per_stock_instant_forecast import _horizon_comparable_minutes

    horizons = ("15m", "30m", "1h", "4h")
    ok_surv = np.array([[0.80, 0.65, 0.50, 0.25], [0.75, 0.60, 0.45, 0.20]])
    ok_up = np.array([[0.10, 0.18, 0.25, 0.38], [0.12, 0.20, 0.28, 0.40]])
    ok_dn = np.array([[0.10, 0.17, 0.25, 0.37], [0.13, 0.20, 0.27, 0.40]])

    # PSIF-1: NaN/negative mae/mfe/quantiles/vars, empty (0,4), zero vars, strict JSON
    for kw, expected_flag in (
        (
            {"mae_bounds": np.array([[0.01, np.nan, 0.02, 0.03], [0.01, 0.02, 0.03, 0.04]])},
            "NON_FINITE_MAE_BOUNDS",
        ),
        (
            {"mfe_bounds": np.array([[0.01, 0.02, np.nan, 0.03], [0.01, 0.02, 0.03, 0.04]])},
            "NON_FINITE_MFE_BOUNDS",
        ),
        (
            {"mae_bounds": np.array([[-0.05, -0.04, -0.03, -0.02], [0.01, 0.02, 0.03, 0.04]])},
            "NEGATIVE_MAE_BOUNDS",
        ),
        (
            {"mfe_bounds": np.array([[-0.01, 0.01, 0.02, 0.03], [0.01, 0.02, 0.03, 0.04]])},
            "NEGATIVE_MFE_BOUNDS",
        ),
        (
            {"quantiles": np.array([[[np.nan, 0.0, 0.01]] * 4, [[-0.01, 0.0, 0.01]] * 4])},
            "NON_FINITE_QUANTILES",
        ),
        (
            {"variances": np.array([[1e-4, np.nan, 4e-4, 9e-4], [1e-4, 2e-4, 4e-4, 9e-4]])},
            "NON_FINITE_VARIANCES",
        ),
    ):
        aud = audit_multihorizon_coherence(
            horizons, survival_probs=ok_surv, cum_p_up=ok_up, cum_p_down=ok_dn, **kw
        )
        assert not aud.passed, f"expected failure for {expected_flag}"
        assert expected_flag in aud.flags
        json.dumps(aud.as_dict(), allow_nan=False)

    # Empty (0, 4) raises ValueError cleanly (no numpy zero-size crash)
    with pytest.raises(ValueError, match="non-empty"):
        audit_multihorizon_coherence(
            horizons,
            survival_probs=np.zeros((0, 4)),
            cum_p_up=np.zeros((0, 4)),
            cum_p_down=np.zeros((0, 4)),
        )

    # All-zero variances MUST NOT false-positive ILLEGAL_COVARIANCE_IGNORING_VARIANCE_SUM
    aud_zero_v = audit_multihorizon_coherence(
        horizons,
        survival_probs=ok_surv,
        cum_p_up=ok_up,
        cum_p_down=ok_dn,
        variances=np.zeros((2, 4)),
    )
    assert aud_zero_v.passed and not aud_zero_v.illegal_variance_sum_flagged

    # NaN in survival_probs MUST still serialize strictly under RFC-8259 allow_nan=False
    bad_s = ok_surv.copy()
    bad_s[0, 1] = np.nan
    aud_nan_s = audit_multihorizon_coherence(
        horizons, survival_probs=bad_s, cum_p_up=ok_up, cum_p_down=ok_dn
    )
    assert not aud_nan_s.passed and "NON_FINITE_PROBABILITIES" in aud_nan_s.flags
    json.dumps(aud_nan_s.as_dict(), allow_nan=False)

    # PSIF-2: 0*NaN VJP immunity even when valid_mask is applied ONLY in loss (not in forward!)
    torch.manual_seed(366)
    adapter = PerStockInstantForecastAdapter(
        in_dim=6, family_id="F3", horizons=horizons, hidden_dim=8, n_ensemble=2, enabled=True
    )
    x_nan = torch.randn(3, 6, dtype=torch.float32)
    x_nan[1] = float("nan")
    x_nan.requires_grad_(True)
    vm_loss = torch.tensor([True, False, True], dtype=torch.bool)
    out_no_vm = adapter(x_nan)  # NO valid_mask passed to forward!
    loss_only_vm = per_stock_instant_forecast_loss(
        out_no_vm,
        fp_outcome=torch.tensor([1, 2, 0], dtype=torch.int64),
        fp_hit_step=torch.tensor([0, 1, 15], dtype=torch.int64),
        realized_returns=torch.zeros(3, 4, dtype=torch.float32),
        realized_mae=torch.full((3, 4), 0.005, dtype=torch.float32),
        realized_mfe=torch.full((3, 4), 0.005, dtype=torch.float32),
        realized_events=torch.zeros(3, 4, 4, dtype=torch.float32),
        valid_mask=vm_loss,
    )
    loss_only_vm.backward()
    assert torch.isfinite(loss_only_vm)
    assert x_nan.grad is not None and torch.isfinite(x_nan.grad).all()
    assert (x_nan.grad[1] == 0.0).all()
    n_grad_params = 0
    for pname, param in adapter.named_parameters():
        if param.grad is not None:
            n_grad_params += 1
            assert torch.isfinite(param.grad).all(), f"PSIF-2 non-finite grad in {pname}"
    assert n_grad_params >= 20

    # PSIF-3: negative / NaN execution_cost fail-closed & invalid valid_mask rows force ABSTAIN
    x_ok = torch.randn(3, 6, dtype=torch.float32)
    with pytest.raises(ValueError, match="execution_cost"):
        adapter(x_ok, execution_cost=-0.05)
    with pytest.raises(ValueError, match="execution_cost"):
        adapter(x_ok, execution_cost=float("nan"))
    with pytest.raises(TypeError, match="execution_cost"):
        adapter(x_ok, execution_cost=True)

    # Negative / NaN tensor execution_cost forces ABSTAIN without host syncs
    ec_bad = torch.tensor([-0.05, float("nan"), 0.0001], dtype=torch.float32)
    out_ec_bad = adapter(x_ok, execution_cost=ec_bad)
    assert (
        out_ec_bad.decision_economics.recommended_action[0] == int(DecisionAction.ABSTAIN)
    ).all()
    assert (
        out_ec_bad.decision_economics.recommended_action[1] == int(DecisionAction.ABSTAIN)
    ).all()

    # Masked row (valid_mask[1]=False) MUST zero beta/MAE/EV and force ABSTAIN even with huge edge
    with torch.no_grad():
        adapter.first_passage_head.proj.weight.zero_()
        _fp_b = adapter.first_passage_head.proj.bias.view(-1, 3)
        _fp_b.zero_()
        _fp_b[:, 0].fill_(2.5)
        _fp_b[:, 1].fill_(-2.5)
        adapter.idio_alpha_head.bias.fill_(50.0)
    out_masked = adapter(x_ok, valid_mask=vm_loss, execution_cost=0.0)
    assert (out_masked.factor_decomp.beta_market[1] == 0.0).all()
    assert (out_masked.factor_decomp.beta_sector[1] == 0.0).all()
    assert (out_masked.adverse_excursion_expected[1] == 0.0).all()
    assert (out_masked.decision_economics.ev_act_now[1] == 0.0).all()
    assert (
        out_masked.decision_economics.recommended_action[1] == int(DecisionAction.ABSTAIN)
    ).all()
    assert (
        out_masked.decision_economics.recommended_action[0] == int(DecisionAction.ACT_NOW)
    ).all()

    # PSIF-4: build_nested_horizon_plan gcd exactness, base_step_horizon > h[0] reject, 7d == 1950m
    plan_mix = build_nested_horizon_plan(("1h", "4h", "1d"))
    assert plan_mix.base_step_minutes == 30
    assert plan_mix.step_counts == (2, 8, 13)
    assert plan_mix.num_base_steps == 13
    with pytest.raises(ValueError, match="cannot exceed shortest"):
        build_nested_horizon_plan(("15m", "30m", "1h"), base_step_horizon="1h")
    with pytest.raises(ValueError, match="not exact integer multiples"):
        build_nested_horizon_plan(("1h", "4h", "1d"), base_step_horizon="1h")
    from mars_titan.v15.canonical_horizons_and_first_passage import resolve_canonical_horizon

    assert _horizon_comparable_minutes(resolve_canonical_horizon("7d")) == 1950

    # PSIF-5 & PSIF-6: separate WAIT vs ABSTAIN, NaN-safe RFC-8259 JSON, disjoint symbol hours
    h_ns = 3_600_000_000_000
    t0 = 1_700_000_000_000_000_000
    # SYM_A spans 3h on day 0; SYM_B spans 3h on day 5 -> true sum = 6.0h (NOT 246h!)
    syms_d = np.array(["SYM_A"] * 4 + ["SYM_B"] * 4, dtype=object)
    ts_d = np.array(
        [
            t0,
            t0 + h_ns,
            t0 + 2 * h_ns,
            t0 + 3 * h_ns,
            t0 + 120 * h_ns,
            t0 + 121 * h_ns,
            t0 + 122 * h_ns,
            t0 + 123 * h_ns,
        ],
        dtype=np.int64,
    )
    # 25% ABSTAIN (2), 50% WAIT (4), 25% ACT_NOW (2)
    rec_d = np.array([0, 0, 2, 2, 2, 2, 1, 1], dtype=np.int64)
    p3_d = np.tile(np.array([[0.15, 0.70, 0.15]]), (8, 1))
    out_d = np.array([1, 2, 1, 0, 2, 1, 1, 2], dtype=np.int64)
    hs_d = np.array([0, 1, 2, 3, 1, 0, 1, 2], dtype=np.int64)
    r_mae_d = np.array([0.002, np.nan, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002])
    pred_tau_d = np.array([np.nan, np.nan, np.nan, np.nan, 2.0, 2.0, 2.0, 2.0])
    reg_d = np.array(["low"] * 4 + ["high"] * 4, dtype=object)

    m_psif = compute_per_stock_instant_metrics(
        symbols=syms_d,
        timestamps_ns=ts_d,
        probs_3way=p3_d,
        predicted_hit_time_steps=pred_tau_d,
        predicted_mae_expected=np.full(8, 0.002),
        predicted_mae_q90=np.full(8, 0.004),
        predicted_mfe_expected=np.full(8, 0.002),
        predicted_mfe_q90=np.full(8, 0.004),
        ev_act_now=np.full(8, 0.001),
        recommended_action=rec_d,
        realized_outcome=out_d,
        realized_hit_step=hs_d,
        realized_mae=r_mae_d,
        realized_mfe=np.full(8, 0.002),
        realized_terminal_return=np.zeros(8),
        barrier_up_log=0.003,
        barrier_down_log=0.003,
        regime_labels=reg_d,
    )
    # Strict RFC-8259 JSON (zero raw NaN even when SYM_A/low have all-NaN pred_tau!)
    json.dumps(m_psif, allow_nan=False)
    assert abs(m_psif["false_alerts_per_hour_bounds"]["observed_hours"] - 6.0) < 1e-9
    assert abs(m_psif["abstention_quality"]["abstention_rate"]["value"] - 0.25) < 1e-12
    assert abs(m_psif["abstention_quality"]["wait_rate"]["value"] - 0.50) < 1e-12
    # NaN in r_mae filtered (7/7 finite covered = 1.0, NOT 7/8 = 0.875!)
    assert abs(m_psif["mae_q90_calibration_coverage"]["value"] - 1.0) < 1e-12
    assert m_psif["mae_q90_calibration_coverage"]["n_samples"] == 7
    assert m_psif["per_stock"]["SYM_A"]["time_to_event_mae_steps"]["defined"] is False
    assert m_psif["per_stock"]["SYM_A"]["time_to_event_mae_steps"]["value"] is None
    assert m_psif["regime_conditioned"]["low"]["time_to_event_mae_steps"]["defined"] is False

    # PSIF-7: zero static AST hidden-sync findings inside PerStockInstantForecastAdapter.forward
    src_path = Path("src/mars_titan/v15/per_stock_instant_forecast.py")
    findings = scan_file_for_hidden_syncs(src_path)
    forward_findings = [f for f in findings if "PerStockInstantForecastAdapter.forward" in str(f)]
    assert forward_findings == [], f"PSIF-7 static sync findings in forward: {forward_findings}"

    # PSIF-8: explicit parameter dtype guard even when hidden_dim=0 and .bfloat16()/.half()
    for bad_dt in (torch.bfloat16, torch.float16):
        adp_zero = PerStockInstantForecastAdapter(
            in_dim=6, family_id="F1", horizons=horizons, hidden_dim=0, enabled=True
        ).to(dtype=bad_dt)
        with pytest.raises(TypeError, match="strict IEEE-754"):
            adp_zero(x_ok)
