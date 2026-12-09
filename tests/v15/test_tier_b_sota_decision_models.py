"""MARS-TITAN V15 Tier B Part 5 (`v15-b5`) — 4-Pillar Obsessive Test Suite.

Verifies all 6 strictly-additive SOTA decision primitives inside canonical families ``F1``-``F5``:
- Cross-cutting invariants: 5-family-only enforcement, ``enabled=False => 0.000e+00`` pass-through,
  isolated RNG (`0`-byte drift), Single-Zero ``W_out=0`` residual bridge, FM-8 isolation,
  Mode A ``< 2024-01-01Z`` seal, foreign-enum & ``uint64`` wrap guards, deferred immature-payload
  validation, transactional rollback, uncapped log-space E-processes, permanent degradation latch,
  and all Astra Max Pass-1 projection/CVaR witnesses.
- Pillar 1: Native FP64 ``torch.autograd.gradcheck`` (``rtol <= 1e-4, atol <= 1e-6``).
- Pillar 2: Independent naive FP64 differential oracles (``<= 1e-10..1e-13``) including Tier A
  ``solve_fredholm_joint_kkt``, ``euler_cvar_attribution``, ``CCCA`` 4-channel sum identity,
  textbook AdaHedge loop, and ``scipy.optimize.linprog`` exact minimax Nash.
- Pillar 3: Deterministic ``hypothesis`` (``derandomize=True``) property fuzzing.
- Pillar 4: Explicit 10-mutant fault-injection kill matrix (10/10 killed, 0 survivors — every
  mutant runs the exact same invariant assertion that passes on clean production code) +
  Wang & Hasuike (2026) positive control proving no-trade inertia slashes turnover while
  preserving net-of-cost Sharpe.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import linprog
from torch.autograd.gradcheck import GradcheckError

from mars_titan.v15.contracts.fredholm_kkt import (
    FredholmProblem,
    FredholmStatus,
    solve_fredholm_joint_kkt,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    LiquidityOrigin,
    MarketId,
    SealViolationError,
    TradabilityBit,
)
from mars_titan.v15.families.unified_horizon_head import (
    CANONICAL_QUADRATURE_WEIGHTS,
    NUM_CANONICAL_QUANTILES,
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.stats.certification_v15 import euler_cvar_attribution
from mars_titan.v15.tier_b.capacity_niche_router import (
    CapacityAwareLiquidityRouter,
    CapacityCandidateAsset,
)
from mars_titan.v15.tier_b.multiagent_selfplay_env import (
    DifferentiableDFLPortfolioLayer,
    SelfPlayLeagueManager,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import KillSwitchConfig, RegimeShiftKillSwitch
from mars_titan.v15.tier_b.sota_decision_models import (
    CANONICAL_FAMILIES,
    MAX_VALID_TS_NS,
    AdaHedgeConfig,
    AdaHedgeFusionBridge,
    CapacityBridgeBounds,
    CausalAdaHedgeFixedShareAggregator,
    ConformalDecisionEValueGovernor,
    ConformalEValueConfig,
    DifferentiableEntropicNashLayer,
    DifferentiableMultiHorizonOWScheduler,
    DistributionalSpectralKellyHead,
    ExecutableTradeValidationResult,
    LeaguePayoffSnapshot,
    MultiHorizonOWConfig,
    PDCFRPlusConfig,
    PDCFRPlusPSROMetaSolver,
    ProximalDFLConfig,
    SmoothPreTradeStressScreener,
    SmoothProximalFactorNeutralDFLLayer,
    SpectralKellyConfig,
    V15SotaDecisionStack,
    V15SotaDecisionStackConfig,
    _adahedge_mixability_gap_fp64,
    _assert_sym_psd_fp64,
    _certify_ow_qp_kkt_independent_per_batch,
    _ImplicitEntropicNashFn,
    _project_box_neutral_gross_nosync,
    _project_ow_feasible_batch,
    build_ow_kernel_matrix,
    coerce_data_mode,
    coerce_instrument_type,
    coerce_market_id,
    compute_family_hrp_prior,
    decompose_ccca_four_channels,
    differentiable_factor_neutralize_fp64,
    envelope_smooth_cvar_cinf,
    extract_capacity_bridge_bounds,
    extract_capacity_weight_caps,
    fm8_partition_code,
    infer_canonical_family,
    project_box_neutral_gross_exact,
    project_to_simplex_with_floor,
    simplex_kkt_residual,
    smooth_prox_l1_impact32,
    stable_partition_seed,
    validate_executable_trade_quantities,
    validate_timestamp_array_ns,
    validate_timestamp_ns,
    verify_nash_conv_certificate,
)

# ---------------------------------------------------------------------------
# Deterministic Helpers
# ---------------------------------------------------------------------------

TS_2023_06_01: int = 1_685_577_600_000_000_000  # Strictly pre-2024 (Mode A safe)
TS_DAY_NS: int = 86_400_000_000_000
TS_1950_01_01: int = -631_152_000_000_000_000  # Valid pre-1970 negative signed int64

_ZERO_POLICY_STATE_BYTES: bytes = (1).to_bytes(4, "little")


def _zero_policy_factory(state_bytes: bytes) -> Any:
    """Reconstructible immutable frozen policy factory (B4 P1-B4-4 contract)."""
    n_dim = int.from_bytes(state_bytes[:4], "little") if len(state_bytes) >= 4 else 1

    def _policy(*_args: Any, **_kwargs: Any) -> np.ndarray:
        return np.zeros(n_dim, dtype=np.float64)

    return _policy


def _make_monotonic_19q(
    batch: int,
    n_assets: int,
    *,
    seed: int = 101,
    loc_scale: float = 0.02,
    spread_scale: float = 0.015,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    center = torch.randn((batch, n_assets, 1), generator=gen, dtype=torch.float64) * loc_scale
    steps = (
        torch.rand(
            (batch, n_assets, NUM_CANONICAL_QUANTILES - 1), generator=gen, dtype=torch.float64
        )
        * spread_scale
        + 0.002
    )
    cum = torch.cat(
        [torch.zeros((batch, n_assets, 1), dtype=torch.float64), torch.cumsum(steps, dim=-1)],
        dim=-1,
    )
    # Center around median (idx 9)
    return center + (cum - cum[..., 9:10])


# ---------------------------------------------------------------------------
# SECTION 0: Cross-Cutting Architectural Invariants & Astra Max Guardrails
# ---------------------------------------------------------------------------


def test_strict_5_family_boundary_enforcement() -> None:
    assert CANONICAL_FAMILIES == ("F1", "F2", "F3", "F4", "F5")
    assert infer_canonical_family("F1") == "F1"
    assert infer_canonical_family("F1_mac_var") == "F1"
    assert infer_canonical_family("F5-apex-v2") == "F5"
    assert infer_canonical_family("custom_sleeve", family_map={"custom_sleeve": "F3"}) == "F3"

    # Zero 6th family or external unmapped silos allowed
    for bad in ("F6", "F6_new", "3MEM", "OMNI", "V12_7", "GBDT_standalone", ""):
        with pytest.raises(ValueError):
            infer_canonical_family(bad)

    with pytest.raises(ValueError):
        infer_canonical_family("bad_map", family_map={"bad_map": "F6"})

    with pytest.raises(ValueError):
        AdaHedgeConfig(member_names=("F1", "F2", "F3", "F4", "F5", "F6"))

    with pytest.raises(ValueError):
        ConformalEValueConfig(sleeve_names=("F1", "F6"))

    # Family-HRP balances across families first, then internal variations within a family
    hrp = compute_family_hrp_prior(
        ("F1_a", "F1_b", "F1_c", "F2_main"),
        vols=[0.02, 0.02, 0.02, 0.02],
    )
    assert abs(float(np.sum(hrp[:3])) - 0.5) <= 1e-14
    assert abs(float(hrp[3]) - 0.5) <= 1e-14


def test_foreign_enum_and_signed_int64_clock_and_mode_a_seal() -> None:
    # P0-B1-5: Foreign Enum MUST be rejected BEFORE int coercion!
    with pytest.raises(TypeError):
        coerce_data_mode(MarketId.US_EQ)
    with pytest.raises(TypeError):
        coerce_data_mode(InstrumentType.SINGLE_STOCK_US)
    with pytest.raises(TypeError):
        coerce_market_id(DataMode.MODE_B_LIVE_T0)
    with pytest.raises(TypeError):
        coerce_instrument_type(MarketId.US_EQ)
    with pytest.raises(TypeError):
        coerce_data_mode(True)

    # Valid pre-1970 negative & exact Unix epoch 0 & pre-2024 boundary
    assert validate_timestamp_ns(TS_1950_01_01, data_mode=DataMode.MODE_A_PRE2024) == TS_1950_01_01
    assert validate_timestamp_ns(0, data_mode=DataMode.MODE_A_PRE2024) == 0
    assert (
        validate_timestamp_ns(SEAL_CUTOFF_TS_NS - 1, data_mode=DataMode.MODE_A_PRE2024)
        == SEAL_CUTOFF_TS_NS - 1
    )

    # Hard Mode A seal at >= 2024-01-01T00:00:00Z
    with pytest.raises(SealViolationError):
        validate_timestamp_ns(SEAL_CUTOFF_TS_NS, data_mode=DataMode.MODE_A_PRE2024)
    with pytest.raises(SealViolationError):
        validate_timestamp_array_ns(
            np.array([TS_2023_06_01, SEAL_CUTOFF_TS_NS], dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )

    # Reject uint64 overflow BEFORE int64 wrap (2^64-1 MUST NOT wrap to -1!)
    with pytest.raises(ValueError):
        validate_timestamp_ns(np.uint64((1 << 64) - 1))
    with pytest.raises(ValueError):
        validate_timestamp_array_ns(np.array([(1 << 64) - 1], dtype=np.uint64))
    with pytest.raises(ValueError):
        validate_timestamp_ns(INT64_MIN)
    with pytest.raises(ValueError):
        validate_timestamp_ns(EARLIEST_VALID_TS_NS - 1)
    with pytest.raises(ValueError):
        validate_timestamp_ns(MAX_VALID_TS_NS + 1)

    # Wide historical span monotonicity without signed np.diff overflow
    wide = np.array([EARLIEST_VALID_TS_NS, 0, SEAL_CUTOFF_TS_NS - 1], dtype=np.int64)
    out = validate_timestamp_array_ns(
        wide, data_mode=DataMode.MODE_A_PRE2024, require_non_decreasing=True
    )
    assert np.array_equal(out, wide)


def test_enabled_false_passthrough_and_zero_rng_drift() -> None:
    # Capture global RNG states BEFORE constructing & running all modules
    torch_state_before = torch.get_rng_state().clone()
    np_state_before = np.random.get_state()

    stack = V15SotaDecisionStack(V15SotaDecisionStackConfig(enabled=False))

    # 1. DistributionalSpectralKellyHead enabled=False -> 0.000e+00 vs base_score
    q19 = _make_monotonic_19q(2, 5, seed=11)
    base_sc = torch.linspace(-0.3, 0.4, 10, dtype=torch.float64).reshape(2, 5)
    sk_out = stack.spectral_kelly(q19, base_sc)
    assert float((sk_out.score_out - base_sc).abs().max()) == 0.0

    # 2. CausalAdaHedgeFixedShareAggregator & AdaHedgeFusionBridge enabled=False -> 0.000e+00
    stack.adahedge_aggregator.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01,
        losses=np.array([1.0, 0.0, 0.5, 0.2, 0.8]),
    )
    w_ah = stack.adahedge_aggregator.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=TS_2023_06_01 + 10
    )
    assert float(np.max(np.abs(w_ah - stack.adahedge_aggregator.prior_weights))) == 0.0

    m_scores = torch.randn(2, 4, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    w_t = torch.full((5,), 0.2, dtype=torch.float64)
    br_out = stack.adahedge_bridge(m_scores, w_t)
    assert float((br_out.fused_score - (m_scores * w_t).sum(dim=-1)).abs().max()) == 0.0

    # 3. SmoothProximalFactorNeutralDFLLayer enabled=False with real v15-b4 base_dfl -> 0.000e+00
    base_dfl = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.25, gross_cap=1.0)
    wrapped = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(enabled=False), base_dfl=base_dfl
    )
    gen = torch.Generator().manual_seed(17)
    sc = torch.randn(2, 6, 5, dtype=torch.float64, generator=gen) * 0.1
    ret = torch.randn(2, 6, 5, dtype=torch.float64, generator=gen) * 0.02
    ref_dfl = base_dfl(sc, ret)
    wrap_out = wrapped(sc, ret)
    assert float((wrap_out.weights - ref_dfl.weights).detach().abs().max()) == 0.0
    assert float((wrap_out.total_loss - ref_dfl.total_loss).detach().abs().max()) == 0.0

    # 4. DifferentiableMultiHorizonOWScheduler enabled=False -> 0.000e+00 vs baseline_weights
    mu_h = torch.randn(2, 4, 5, dtype=torch.float64, generator=gen) * 0.01
    w0 = torch.zeros(2, 5, dtype=torch.float64)
    b_w = torch.randn(2, 4, 5, dtype=torch.float64, generator=gen) * 0.05
    ow_out = stack.ow_scheduler(mu_h, w0, baseline_weights=b_w)
    assert float((ow_out.weights - b_w).abs().max()) == 0.0

    # 5. ConformalDecisionEValueGovernor enabled=False -> 0.000e+00 vs ks_cap
    gov_dec = stack.governor.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01,
        killswitch_gross_cap=0.63,
    )
    assert gov_dec.effective_gross_cap == 0.63

    # 6. PDCFRPlusPSROMetaSolver enabled=False -> exact PFSP pass-through
    league = SelfPlayLeagueManager(seed=99)
    league.register_agent("f5_learner", "F5", lambda obs: np.zeros(1), frozen=False)
    league.register_agent(
        "f1_opp",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league.register_agent(
        "f2_opp",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    pfsp_ref = league.pfsp_probabilities("f5_learner")
    probs_off, sol_off = stack.meta_solver.solve_league_meta_nash(league, learner_id="f5_learner")
    assert sol_off is None
    assert probs_off == pfsp_ref

    # 7. DifferentiableEntropicNashLayer enabled=False -> exact baseline_row / uniform
    M_t = torch.randn(3, 3, dtype=torch.float64, generator=gen)
    b_row = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    en_out = stack.entropic_nash(M_t, baseline_row=b_row)
    assert float((en_out.row_strategy - b_row).abs().max()) == 0.0

    # Verify ZERO global PyTorch / NumPy RNG drift!
    assert torch.equal(torch.get_rng_state(), torch_state_before)
    np_state_after = np.random.get_state()
    assert np_state_after[0] == np_state_before[0]
    assert np.array_equal(np_state_after[1], np_state_before[1])
    assert np_state_after[2:] == np_state_before[2:]


def test_single_zero_residual_bridge_step0_identity_and_step1_live_grads() -> None:
    """Verify Single-Zero W_out=0 gives 0.000e+00 step-0 delta, live step-0 W_out grad,
    and live finite step-1 upstream grads across all neural residual modules!"""
    # 1. DistributionalSpectralKellyHead
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=16, seed=71))
    q19 = _make_monotonic_19q(2, 4, seed=72)
    base_sc = torch.randn(2, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(73))
    out0 = head(q19, base_sc)
    assert float((out0.score_out - base_sc).detach().abs().max()) == 0.0
    loss0 = (out0.score_out * torch.linspace(1.0, 2.0, 8, dtype=torch.float64).reshape(2, 4)).sum()
    loss0.backward()
    assert head.out_proj.weight.grad is not None
    assert float(head.out_proj.weight.grad.abs().max()) > 1e-6
    assert torch.isfinite(head.out_proj.weight.grad).all()
    with torch.no_grad():
        head.out_proj.weight.sub_(0.1 * head.out_proj.weight.grad)
    head.zero_grad()
    out1 = head(q19, base_sc)
    loss1 = (out1.score_out.pow(2)).sum()
    loss1.backward()
    assert (
        head.in_proj.weight.grad is not None and float(head.in_proj.weight.grad.abs().max()) > 0.0
    )
    assert head.theta_gamma.grad is not None and float(head.theta_gamma.grad.abs()) > 0.0

    # 2. AdaHedgeFusionBridge
    bridge = AdaHedgeFusionBridge(hidden_dim=12, seed=74)
    ms = torch.randn(2, 4, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(75))
    wt = torch.tensor([0.25, 0.20, 0.20, 0.20, 0.15], dtype=torch.float64)
    b0 = bridge(ms, wt)
    assert float((b0.fused_score - b0.base_fused).detach().abs().max()) == 0.0
    (b0.fused_score * torch.arange(1, 9, dtype=torch.float64).reshape(2, 4)).sum().backward()
    assert bridge.out_proj.weight.grad is not None
    assert float(bridge.out_proj.weight.grad.abs().max()) > 1e-6
    with torch.no_grad():
        bridge.out_proj.weight.sub_(0.1 * bridge.out_proj.weight.grad)
    bridge.zero_grad()
    bridge(ms, wt).fused_score.pow(2).sum().backward()
    assert bridge.in_proj.weight.grad is not None
    assert float(bridge.in_proj.weight.grad.abs().max()) > 0.0

    # 3. SmoothProximalFactorNeutralDFLLayer stress_out_proj
    dfl = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(seed=76))
    gen = torch.Generator().manual_seed(77)
    sc = torch.randn(2, 4, 5, dtype=torch.float64, generator=gen) * 0.2
    ret = torch.randn(2, 4, 5, dtype=torch.float64, generator=gen) * 0.02
    d0 = dfl(sc, ret)
    d0.total_loss.backward()
    assert dfl.stress_out_proj.weight.grad is not None
    assert float(dfl.stress_out_proj.weight.grad.abs().max()) > 1e-8
    with torch.no_grad():
        dfl.stress_out_proj.weight.sub_(0.1 * dfl.stress_out_proj.weight.grad)
    dfl.zero_grad()
    dfl(sc, ret).total_loss.backward()
    assert dfl.stress_in_proj.weight.grad is not None
    assert float(dfl.stress_in_proj.weight.grad.abs().max()) > 0.0

    # 4. DifferentiableMultiHorizonOWScheduler res_out_proj
    sched = DifferentiableMultiHorizonOWScheduler(MultiHorizonOWConfig(seed=78))
    mu_h = torch.randn(2, 3, 5, dtype=torch.float64, generator=gen) * 0.05
    w0 = torch.zeros(2, 5, dtype=torch.float64)
    o0 = sched(mu_h, w0)
    o0.weights.pow(2).sum().backward()
    assert sched.res_out_proj.weight.grad is not None
    assert float(sched.res_out_proj.weight.grad.abs().max()) > 1e-8
    with torch.no_grad():
        sched.res_out_proj.weight.sub_(0.1 * sched.res_out_proj.weight.grad)
    sched.zero_grad()
    sched(mu_h, w0).weights.pow(2).sum().backward()
    assert sched.res_in_proj.weight.grad is not None
    assert float(sched.res_in_proj.weight.grad.abs().max()) > 0.0


def test_deferred_immature_payload_validation_and_transactional_rollback() -> None:
    """Astra Max P0-B2-2 & P1-B2-9: unmatured NaN payload causes 0.000e+00 drift today
    and rolls back cleanly at maturity without corrupting state."""
    t10 = TS_2023_06_01 + 10 * TS_DAY_NS
    t20 = TS_2023_06_01 + 20 * TS_DAY_NS

    # --- CausalAdaHedgeFixedShareAggregator ---
    agg_clean = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024)
    )
    agg_nan = CausalAdaHedgeFixedShareAggregator(AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024))

    for agg, bad_payload in (
        (agg_clean, np.array([0.1, 0.2, 0.3, 0.4, 0.5])),
        (agg_nan, np.array([np.nan, 0.2, 0.3, 0.4, 0.5])),
    ):
        agg.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t10,
            matured_ts_ns=t20,
            losses=bad_payload,
        )

    w_clean_t10 = agg_clean.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t10
    )
    w_nan_t10 = agg_nan.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t10
    )
    assert float(np.max(np.abs(w_clean_t10 - w_nan_t10))) == 0.0

    # At t20 maturity, NaN fails closed & rolls back atomically (state untouched!)
    snap_before = agg_nan.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    with pytest.raises(ValueError, match="non-finite"):
        agg_nan.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t20)
    snap_after = agg_nan.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert snap_after.n_updates == snap_before.n_updates == 0
    assert snap_after.n_pending_immature == snap_before.n_pending_immature == 1
    assert np.array_equal(snap_after.weights, snap_before.weights)

    # --- ConformalDecisionEValueGovernor ---
    gov_clean = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
    )
    gov_nan = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
    )
    gov_clean.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t10,
        matured_ts_ns=t20,
        decision_loss=0.05,
        net_return=0.01,
    )
    gov_nan.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t10,
        matured_ts_ns=t20,
        decision_loss=float("nan"),
        net_return=float("nan"),
    )
    d_clean_t10 = gov_clean.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t10,
        killswitch_gross_cap=1.0,
    )
    d_nan_t10 = gov_nan.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t10,
        killswitch_gross_cap=1.0,
    )
    assert d_clean_t10.effective_gross_cap == d_nan_t10.effective_gross_cap
    assert d_nan_t10.n_pending_immature == 1

    with pytest.raises(ValueError, match="finite"):
        gov_nan.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t20,
            killswitch_gross_cap=1.0,
        )
    # Transactional rollback: state at t10 still intact
    d_nan_retry = gov_nan.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t10,
        killswitch_gross_cap=1.0,
    )
    assert d_nan_retry.n_matured == 0
    assert d_nan_retry.n_pending_immature == 1


def test_uncapped_log_eprocess_and_permanent_degradation_latch() -> None:
    """Astra Max P0-B2-3 & P1-B4-15: uncapped log-space E-process (> 50) & permanent latch."""
    gov = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            alpha_promo_level=0.05,
            deg_alarm_level=0.05,
            e_return_lower_bound=0.05,
            e_return_upper_bound=0.05,
            e_nu_max=0.5,
            e_nu_init=0.4,
            deg_floor_scale=0.0,
        )
    )
    # 1. Strong positive stream drives uncapped log_m_alpha far past old cap 40.0!
    for step_i in range(250):
        ts = TS_2023_06_01 + step_i * TS_DAY_NS
        gov.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts + TS_DAY_NS,
            decision_loss=0.01,
            net_return=0.03,
        )
    dec_pos = gov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 260 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert dec_pos.alpha_promoted is True
    assert dec_pos.log_m_alpha > 50.0  # Uncapped in log space!
    assert math.isfinite(dec_pos.log_m_alpha)

    # 2. Degradation stream latches PERMANENTLY on CN partition (FM-8 isolated from US!)
    for step_i in range(30):
        ts = TS_2023_06_01 + step_i * TS_DAY_NS
        gov.submit_outcome(
            MarketId.CN_A,
            InstrumentType.SINGLE_STOCK_CN,
            emit_ts_ns=ts,
            matured_ts_ns=ts + TS_DAY_NS,
            decision_loss=0.40,
            net_return=-0.03,
        )
    dec_deg = gov.step(
        MarketId.CN_A,
        InstrumentType.SINGLE_STOCK_CN,
        decision_ts_ns=TS_2023_06_01 + 35 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert dec_deg.degradation_latched is True
    assert dec_deg.effective_gross_cap == 0.0

    # Feed 100 huge positive returns -> permanent latch MUST NOT reopen exposure!
    for step_i in range(40, 140):
        ts = TS_2023_06_01 + step_i * TS_DAY_NS
        gov.submit_outcome(
            MarketId.CN_A,
            InstrumentType.SINGLE_STOCK_CN,
            emit_ts_ns=ts,
            matured_ts_ns=ts + TS_DAY_NS,
            decision_loss=0.0,
            net_return=0.05,
        )
    dec_after_recovery = gov.step(
        MarketId.CN_A,
        InstrumentType.SINGLE_STOCK_CN,
        decision_ts_ns=TS_2023_06_01 + 145 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert dec_after_recovery.degradation_latched is True
    assert dec_after_recovery.effective_gross_cap == 0.0

    # Explicit audited reset clears latch
    gov.reset_partition(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
    dec_reset = gov.step(
        MarketId.CN_A,
        InstrumentType.SINGLE_STOCK_CN,
        decision_ts_ns=TS_2023_06_01 + 150 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert dec_reset.degradation_latched is False
    assert dec_reset.effective_gross_cap == 1.0


def test_astra_max_exact_projection_and_cvar_witnesses() -> None:
    """Directly reproduces Astra Max P0-B4-3, P1-B4-6, P1-B4-7, P1-B4-8 witnesses."""
    # P0-B4-3: [0, 1e20] with mask=[True, False] MUST return [0, 0] (NOT [-0.20, 0])!
    z_huge = torch.tensor([[0.0, 1e20]], dtype=torch.float64)
    lo_h = torch.tensor([[-0.20, 0.0]], dtype=torch.float64)
    hi_h = torch.tensor([[0.20, 0.0]], dtype=torch.float64)
    tm_h = torch.tensor([[True, False]])
    w_huge = project_box_neutral_gross_exact(
        z_huge, lo_h, hi_h, market_neutral=True, gross_cap=1.0, tradable_mask=tm_h
    )
    assert float(w_huge.abs().max()) <= 1e-14

    # P1-B4-6: [0.8, 0.2, -0.8, -0.2], gross_cap=1.0 -> exact [0.5, 0.0, -0.5, 0.0] (dist^2 = 0.26!)
    z_joint = torch.tensor([[0.8, 0.2, -0.8, -0.2]], dtype=torch.float64)
    w_joint = project_box_neutral_gross_exact(
        z_joint,
        torch.full_like(z_joint, -1.0),
        torch.full_like(z_joint, 1.0),
        market_neutral=True,
        gross_cap=1.0,
    )
    expected = torch.tensor([[0.5, 0.0, -0.5, 0.0]], dtype=torch.float64)
    assert float((w_joint - expected).abs().max()) <= 1e-12
    sq_dist = float((w_joint - z_joint).pow(2).sum())
    assert abs(sq_dist - 0.26) <= 1e-12

    # P1-B4-7: Two-step lock transition exact -0.5 derivative through locked holding
    w_lock_in = torch.tensor([[0.10, -0.05, -0.05]], dtype=torch.float64, requires_grad=True)

    def _two_step_lock(w_init: torch.Tensor) -> torch.Tensor:
        z_step = torch.tensor([[0.0, 0.02, -0.02]], dtype=torch.float64)
        tm = torch.tensor([[False, True, True]])
        lo = torch.where(tm, torch.full_like(z_step, -0.5), w_init)
        hi = torch.where(tm, torch.full_like(z_step, 0.5), w_init)
        return project_box_neutral_gross_exact(
            z_step, lo, hi, market_neutral=True, gross_cap=1.0, tradable_mask=tm
        )

    w_locked_out = _two_step_lock(w_lock_in)
    # Asset 1 & 2 split the -w_lock_in[0] neutrality offset equally -> dw_1 / dw_init_0 = -0.5!
    grad_w1 = torch.autograd.grad(w_locked_out[0, 1], w_lock_in, retain_graph=True)[0]
    assert abs(float(grad_w1[0, 0]) - (-0.5)) <= 1e-12
    assert torch.autograd.gradcheck(_two_step_lock, (w_lock_in,), eps=1e-6, atol=1e-6, rtol=1e-4)

    # P1-B4-8: Zero-kink smooth CVaR exact derivative on quantile ties!
    tied_losses = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: envelope_smooth_cvar_cinf(x, p_tail=0.5, tau=1e-2),
        (tied_losses,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    # Exact sum of CVaR gradients over all elements equals 1.0!
    cvar_tied = envelope_smooth_cvar_cinf(tied_losses, p_tail=0.5, tau=1e-2)
    g_tied = torch.autograd.grad(cvar_tied.sum(), tied_losses)[0]
    assert abs(float(g_tied.sum()) - 1.0) <= 1e-12


def test_stable_partition_seed_independent_of_other_markets() -> None:
    """P1-B1-1: CN partition seed depends strictly on (CN_A, SINGLE_STOCK_CN), never list index."""
    s_cn_alone = stable_partition_seed(
        42, MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, salt="PFYL"
    )
    s_cn_again = stable_partition_seed(42, "CN", "SINGLE_STOCK_CN", salt="PFYL")
    s_us = stable_partition_seed(42, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, salt="PFYL")
    assert s_cn_alone == s_cn_again
    assert s_cn_alone != s_us


# ---------------------------------------------------------------------------
# PILLAR 1: Native FP64 torch.autograd.gradcheck (rtol <= 1e-4, atol <= 1e-6)
# ---------------------------------------------------------------------------


def test_pillar1_gradcheck_spectral_kelly_head() -> None:
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=201)).double()
    # Give W_out non-zero weights so ALL upstream paths (19Q, p_ruin, p_abstain, jepa, va, theta)
    # carry live non-trivial analytical derivatives!
    with torch.no_grad():
        gen = torch.Generator().manual_seed(202)
        head.out_proj.weight.copy_(torch.randn_like(head.out_proj.weight, generator=gen) * 0.25)

    q19 = _make_monotonic_19q(2, 3, seed=203).requires_grad_(True)
    base_sc = torch.randn(2, 3, dtype=torch.float64, generator=gen).requires_grad_(True)
    p_ruin = torch.full((2, 3), 0.04, dtype=torch.float64).requires_grad_(True)
    rec = torch.full((2, 3), 0.20, dtype=torch.float64).requires_grad_(True)
    p_ab = torch.full((2, 3), 0.15, dtype=torch.float64).requires_grad_(True)
    jepa = torch.randn(2, 3, 4, dtype=torch.float64, generator=gen).requires_grad_(True)
    va = torch.full((2, 3), 0.08, dtype=torch.float64).requires_grad_(True)

    def _fn(
        q_: torch.Tensor,
        b_: torch.Tensor,
        pr_: torch.Tensor,
        rc_: torch.Tensor,
        pa_: torch.Tensor,
        jp_: torch.Tensor,
        va_: torch.Tensor,
        tg_: torch.Tensor,
        iw_: torch.Tensor,
        ib_: torch.Tensor,
        ow_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        head.theta_gamma.data.copy_(tg_.detach())
        # Functional check using direct parameter binding
        orig = (head.theta_gamma, head.in_proj.weight, head.in_proj.bias, head.out_proj.weight)
        head._parameters["theta_gamma"] = tg_
        head.in_proj._parameters["weight"] = iw_
        head.in_proj._parameters["bias"] = ib_
        head.out_proj._parameters["weight"] = ow_
        try:
            out = head(
                q_,
                b_,
                p_ruin=pr_,
                ruin_recovery_factor=rc_,
                p_abstain=pa_,
                jepa_tail_shape=jp_,
                va_width=va_,
            )
            return out.score_out, out.f_kelly, out.spectral_risk
        finally:
            head._parameters["theta_gamma"] = orig[0]
            head.in_proj._parameters["weight"] = orig[1]
            head.in_proj._parameters["bias"] = orig[2]
            head.out_proj._parameters["weight"] = orig[3]

    inputs = (
        q19,
        base_sc,
        p_ruin,
        rec,
        p_ab,
        jepa,
        va,
        head.theta_gamma.detach().clone().requires_grad_(True),
        head.in_proj.weight.detach().clone().requires_grad_(True),
        head.in_proj.bias.detach().clone().requires_grad_(True),
        head.out_proj.weight.detach().clone().requires_grad_(True),
    )
    assert torch.autograd.gradcheck(_fn, inputs, eps=1e-6, atol=1e-6, rtol=1e-4)


def test_pillar1_gradcheck_adahedge_fusion_bridge() -> None:
    bridge = AdaHedgeFusionBridge(hidden_dim=8, seed=211)
    gen = torch.Generator().manual_seed(212)
    with torch.no_grad():
        bridge.out_proj.weight.copy_(torch.randn_like(bridge.out_proj.weight, generator=gen) * 0.3)

    ms = torch.randn(2, 3, 5, dtype=torch.float64, generator=gen).requires_grad_(True)
    logits = torch.randn(5, dtype=torch.float64, generator=gen).requires_grad_(True)

    def _fn(m_: torch.Tensor, l_: torch.Tensor) -> torch.Tensor:
        w_ = torch.softmax(l_, dim=-1)
        return bridge(m_, w_).fused_score

    assert torch.autograd.gradcheck(_fn, (ms, logits), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_pillar1_gradcheck_proximal_factor_neutral_dfl_and_edge_cases() -> None:
    gen = torch.Generator().manual_seed(221)

    # 1. Overflow-proof factor neutralization w.r.t. BOTH scores AND factor exposures
    s_n = torch.randn(2, 6, dtype=torch.float64, generator=gen).requires_grad_(True)
    b_n = torch.randn(2, 6, 2, dtype=torch.float64, generator=gen).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s_, b_: differentiable_factor_neutralize_fp64(s_, b_, ridge_lambda=0.5),
        (s_n, b_n),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 2. Smooth L1 + 3/2 proximal inertia AT exact u == 0 (d == 0) AND deadband edge |d| == c_l1!
    w_p = torch.tensor([[0.10, -0.05, 0.02, -0.08]], dtype=torch.float64, requires_grad=True)
    c_l1 = 0.03
    # Asset 0: exact d == 0! Asset 1: exact |d| == c_l1! Asset 2: inside band! Asset 3: outside!
    z_edge = torch.tensor(
        [[0.10, -0.05 + c_l1, 0.02 + 0.01, -0.08 - 0.12]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda z_, wp_: smooth_prox_l1_impact32(z_, wp_, c_l1=c_l1, eta_impact32=0.05),
        (z_edge, w_p),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 3. Exact joint box + neutral + gross KKT projection (BOTH lam==0 and active lam>0!)
    z_lam0 = torch.tensor([[0.12, -0.07, 0.04, -0.09]], dtype=torch.float64, requires_grad=True)
    z_lampos = torch.tensor([[0.85, 0.35, -0.75, -0.45]], dtype=torch.float64, requires_grad=True)
    lo_b = torch.full((1, 4), -0.6, dtype=torch.float64)
    hi_b = torch.full((1, 4), 0.6, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda z_: project_box_neutral_gross_exact(
            z_, lo_b, hi_b, market_neutral=True, gross_cap=1.0
        ),
        (z_lam0,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda z_: project_box_neutral_gross_exact(
            z_, lo_b, hi_b, market_neutral=True, gross_cap=0.8
        ),
        (z_lampos,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 4. C^inf S=5 pre-trade stress screener at exact w == 0 and w == w_prev!
    screener = SmoothPreTradeStressScreener()
    wc0 = torch.tensor([[0.0, 0.05, -0.05, 0.0]], dtype=torch.float64, requires_grad=True)
    wp0 = torch.tensor([[0.0, 0.05, 0.01, -0.02]], dtype=torch.float64, requires_grad=True)
    al0 = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64, requires_grad=True)
    v0 = torch.full((1, 4), 0.02, dtype=torch.float64)
    adv0 = torch.full((1, 4), 5e7, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda wc_, wp_, al_: screener(wc_, wp_, al_, v0, adv0).expected_stress_cvar,
        (wc0, wp0, al0),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 5. Full SmoothProximalFactorNeutralDFLLayer (incl. factor neutralization, prox, S=5, PFYL!)
    dfl = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.45,
            gross_cap=1.2,
            prox_l1_inertia=0.01,
            prox_impact32_inertia=0.04,
            pfyl_weight=0.2,
            pfyl_num_samples=3,
            pfyl_sigma=0.05,
            seed=222,
        )
    )
    with torch.no_grad():
        dfl.stress_out_proj.weight.copy_(
            torch.randn_like(dfl.stress_out_proj.weight, generator=gen) * 0.15
        )
    sc = (torch.randn(1, 2, 4, dtype=torch.float64, generator=gen) * 0.15).requires_grad_(True)
    ret = torch.randn(1, 2, 4, dtype=torch.float64, generator=gen) * 0.02
    fexp = (torch.randn(1, 2, 4, 2, dtype=torch.float64, generator=gen) * 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s_, f_: dfl(s_, ret, factor_exposures=f_).total_loss,
        (sc, fexp),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


def test_pillar1_gradcheck_multihorizon_ow_scheduler() -> None:
    gen = torch.Generator().manual_seed(231)

    # 1. Diagonal + Schur neutrality + res_out_proj active
    sched_diag = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.5,
            enforce_neutrality=True,
            apply_box_projection=False,
            seed=232,
        )
    )
    with torch.no_grad():
        sched_diag.res_out_proj.weight.copy_(
            torch.randn_like(sched_diag.res_out_proj.weight, generator=gen) * 0.1
        )
    mu_h = (torch.randn(1, 3, 4, dtype=torch.float64, generator=gen) * 0.05).requires_grad_(True)
    w0 = (torch.randn(1, 4, dtype=torch.float64, generator=gen) * 0.02).requires_grad_(True)
    i0 = (torch.randn(1, 4, dtype=torch.float64, generator=gen) * 0.01).requires_grad_(True)
    rho_t = torch.tensor([[0.45, 0.55, 0.60, 0.40]], dtype=torch.float64, requires_grad=True)
    gam_t = torch.full((1, 3, 4), 0.02, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(
        lambda m_, w_, i_, r_, g_: sched_diag(m_, w_, i0=i_, rho=r_, gamma_temp=g_).weights,
        (mu_h, w0, i0, rho_t, gam_t),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 2. Coupled cross-asset covariance + symmetric PSD cross-impact
    sched_c = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.2,
            enforce_neutrality=True,
            cross_resilience=0.4,
            apply_box_projection=False,
            seed=233,
        )
    )
    raw_c = torch.randn(1, 4, 4, dtype=torch.float64, generator=gen) * 0.05
    cross_base = (
        (torch.bmm(raw_c, raw_c.transpose(-1, -2)) + 0.02 * torch.eye(4, dtype=torch.float64))
        .detach()
        .requires_grad_(True)
    )
    sig_raw = torch.randn(1, 4, 4, dtype=torch.float64, generator=gen) * 0.1
    sigma_spd = (
        torch.bmm(sig_raw, sig_raw.transpose(-1, -2)) + 0.05 * torch.eye(4, dtype=torch.float64)
    ).detach()
    assert torch.autograd.gradcheck(
        lambda m_, ci_: (
            sched_c(
                m_,
                w0.detach(),
                sigma=sigma_spd,
                cross_impact=0.5 * (ci_ + ci_.transpose(-1, -2)),
            ).weights
        ),
        (mu_h.detach().clone().requires_grad_(True), cross_base),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # 3. Binding-box Hessian-metric constrained OW QP gradcheck (P1-B5-15 implicit KKT adjoint!)
    sched_qp = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            max_weight=0.5,
            gross_cap=1.0,
            ridge_eps=0.0,
            apply_box_projection=True,
            seed=234,
        )
    )
    q_mat = torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64)
    mu_qp = torch.tensor([[[1.0, 0.5]]], dtype=torch.float64, requires_grad=True)
    cap_lo_qp = torch.tensor([[-0.20, -0.25]], dtype=torch.float64, requires_grad=True)
    cap_hi_qp = torch.tensor([[0.20, 0.25]], dtype=torch.float64, requires_grad=True)
    w0_qp = torch.zeros((1, 2), dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda m_, clo_, chi_: (
            sched_qp(
                m_,
                w0_qp,
                sigma=q_mat,
                sigma_is_full=True,
                ow_lambda=0.0,
                gamma_temp=0.0,
                capacity_lower_weights=clo_,
                capacity_upper_weights=chi_,
            ).weights
        ),
        (mu_qp, cap_lo_qp, cap_hi_qp),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


def test_pillar1_gradcheck_entropic_nash_layer() -> None:
    layer = DifferentiableEntropicNashLayer(tau=0.4)
    gen = torch.Generator().manual_seed(241)

    M_rect = torch.randn(2, 4, 5, dtype=torch.float64, generator=gen, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda m_: (layer(m_).row_strategy, layer(m_).col_strategy),
        (M_rect,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )

    # Symmetric & tied-row payoff matrix
    M_tied = torch.tensor(
        [
            [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
            [[0.4, 0.4, -0.4], [0.4, 0.4, -0.4], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(
        lambda m_: layer(m_).row_strategy,
        (M_tied,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


# ---------------------------------------------------------------------------
# PILLAR 2: Independent Naive FP64 Differential Reference Oracles
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enforce_neutrality", [False, True])
def test_pillar2_differential_ow_scheduler_vs_tier_a_fredholm_kkt(
    enforce_neutrality: bool,
) -> None:
    """Differential parity <= 1e-10 (actually <= 1e-12) against Tier A solve_fredholm_joint_kkt!"""
    rng = np.random.Generator(np.random.PCG64(301 + int(enforce_neutrality)))
    H, N = 4, 5
    mu_np = rng.normal(0.0, 0.03, size=(H, N))
    w0_np = rng.normal(0.0, 0.02, size=(N,))
    if enforce_neutrality:
        w0_np -= np.mean(w0_np)

    raw_s = rng.normal(0.0, 0.12, size=(N, N))
    sigma_np = raw_s @ raw_s.T + 0.04 * np.eye(N, dtype=np.float64)
    rho_val = 0.55
    ow_lam_val = 0.03
    gam_val = 0.02
    lam_risk = 1.5

    # Build exact G_sym [H*N, H*N] matching Tier A FredholmProblem ordering
    T_ow = np.array([[ow_lam_val * (rho_val ** abs(h - k)) for k in range(H)] for h in range(H)])
    G_sym_full = np.kron(T_ow, np.eye(N, dtype=np.float64))

    prob = FredholmProblem(
        mu_hat=mu_np,
        w0=w0_np,
        u_min=np.full((H, N), -10.0, dtype=np.float64),
        u_max=np.full((H, N), 10.0, dtype=np.float64),
        sigma=sigma_np,
        lambda_risk=lam_risk,
        G_sym=G_sym_full,
        gamma_l2=np.full((H, N), gam_val, dtype=np.float64),
        enforce_neutrality=enforce_neutrality,
    )
    sol_tier_a = solve_fredholm_joint_kkt(prob, tol=1e-12)
    assert sol_tier_a.status == FredholmStatus.OPTIMAL

    sched = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=lam_risk,
            enforce_neutrality=enforce_neutrality,
            max_weight=10.0,
            gross_cap=100.0,
            ridge_eps=0.0,
            apply_box_projection=True,
        )
    )
    out = sched(
        torch.as_tensor(mu_np, dtype=torch.float64),
        torch.as_tensor(w0_np, dtype=torch.float64),
        sigma=torch.as_tensor(sigma_np, dtype=torch.float64),
        rho=rho_val,
        ow_lambda=ow_lam_val,
        gamma_temp=gam_val,
    )
    w_diff = float(np.max(np.abs(out.weights.detach().numpy() - sol_tier_a.W)))
    u_diff = float(np.max(np.abs(out.trades.detach().numpy() - sol_tier_a.U)))
    obj_diff = abs(float(out.expected_objective.detach()) - sol_tier_a.objective_value)
    assert w_diff <= 1e-10
    assert u_diff <= 1e-10
    assert obj_diff <= 1e-10

    # Also verify Low-Rank Factor Woodbury matches dense coupled Cholesky <= 1e-12!
    K = 2
    B_np = rng.normal(0.0, 0.2, size=(N, K))
    F_raw = rng.normal(0.0, 0.2, size=(K, K))
    F_np = F_raw @ F_raw.T + 0.05 * np.eye(K)
    d_diag = rng.uniform(0.02, 0.08, size=(N,))
    sigma_lr = np.diag(d_diag) + B_np @ F_np @ B_np.T
    out_wood = sched(
        torch.as_tensor(mu_np, dtype=torch.float64),
        torch.as_tensor(w0_np, dtype=torch.float64),
        sigma=torch.as_tensor(d_diag, dtype=torch.float64),
        factor_B=torch.as_tensor(B_np, dtype=torch.float64),
        factor_F=torch.as_tensor(F_np, dtype=torch.float64),
        rho=rho_val,
        ow_lambda=ow_lam_val,
        gamma_temp=gam_val,
    )
    out_dense = sched(
        torch.as_tensor(mu_np, dtype=torch.float64),
        torch.as_tensor(w0_np, dtype=torch.float64),
        sigma=torch.as_tensor(sigma_lr, dtype=torch.float64),
        rho=rho_val,
        ow_lambda=ow_lam_val,
        gamma_temp=gam_val,
    )
    assert float((out_wood.weights - out_dense.weights).detach().abs().max()) <= 1e-12


def test_pillar2_differential_spectral_kelly_vs_explicit_trapezoidal_loop() -> None:
    """Differential parity <= 1e-13 against independent Tier A 20-atom mixture oracle (P1-B5-20)."""
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(init_gamma_spectral=2.75))
    q19 = _make_monotonic_19q(2, 4, seed=311)
    base_sc = torch.zeros((2, 4), dtype=torch.float64)
    p_ruin = torch.full((2, 4), 0.03, dtype=torch.float64)
    rec = torch.full((2, 4), 0.25, dtype=torch.float64)
    out = head(q19, base_sc, p_ruin=p_ruin, ruin_recovery_factor=rec)

    # Independent explicit Tier A 20-atom mixture oracle (zero copied production formula!):
    # Atom 0: x_0 = rec - 1 with mass p_ruin; Atoms 1..19: x_j = expm1(q_j) with mass (1-p_ruin)*w_j
    gamma = float(
        torch.nn.functional.softplus(
            head.theta_gamma.detach().to(dtype=torch.float64), threshold=40.0
        )
        + head.config.gamma_min
    )
    denom_exp = -math.expm1(-gamma)  # exact 1 - exp(-gamma)

    for b in range(2):
        for n in range(4):
            pr = float(p_ruin[b, n])
            rc = float(rec[b, n])
            atoms = [(rc - 1.0, pr)] + [
                (
                    math.expm1(float(q19[b, n, j])),
                    (1.0 - pr) * float(CANONICAL_QUADRATURE_WEIGHTS[j]),
                )
                for j in range(19)
            ]
            # Sort atoms ascending by return (exact CDF order!)
            atoms.sort(key=lambda pair: pair[0])
            mu_ref = math.fsum(m * x for x, m in atoms)
            var_ref = (
                math.fsum(m * ((x - mu_ref) ** 2) for x, m in atoms) + head.config.eps_sigma**2
            )

            # Integral of normalized exponential spectrum phi(u) = gamma*exp(-gamma*u)/(1-e^-g)
            # over each atom's CDF probability interval [F_k, F_{k+1}]:
            # W_k = (exp(-gamma * F_k) - exp(-gamma * F_{k+1})) / (1 - exp(-gamma))
            cdf = 0.0
            srm_terms: list[float] = []
            for x, m in atoms:
                cdf_next = min(1.0, cdf + m)
                w_spec = (math.exp(-gamma * cdf) - math.exp(-gamma * cdf_next)) / denom_exp
                srm_terms.append(w_spec * (-x))
                cdf = cdf_next
            srm_ref = math.fsum(srm_terms)

            assert abs(float(out.expected_return[b, n].detach()) - mu_ref) <= 1e-13
            assert abs(float(out.spectral_risk[b, n].detach()) - srm_ref) <= 1e-13
            assert abs(float(out.dist_variance[b, n].detach()) - var_ref) <= 1e-13
            # Positive-wealth Kelly invariant: 1 + f * x_k > 0 on EVERY positive-mass atom!
            f_val = float(out.f_kelly[b, n].detach())
            for x, m in atoms:
                if m > 0.0:
                    assert 1.0 + f_val * x > 0.0

    uh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16))
    x_h = torch.randn(2, 3, 16, dtype=torch.float32, generator=torch.Generator().manual_seed(312))
    uh_out = uh(x_h)
    base_h = torch.zeros((2, 3), dtype=torch.float32)
    sk_uh = head.forward_from_horizon_output(uh_out, base_h, horizon_idx=4)
    assert sk_uh.score_out.shape == (2, 3)
    assert torch.isfinite(sk_uh.score_out).all()
    # P1-B5-20 & P1-B5-4: Kelly expected_return matches Tier A clamped survival atoms EXACTLY!
    c_uh = float(uh_out.expm1_log_clamp)
    q_uh = uh_out.quantiles_log[..., 4, :].detach().to(torch.float64)
    pr_uh = uh_out.p_ruin[..., 4].detach().to(torch.float64)
    rc_uh = uh_out.ruin_recovery_factor[..., 4].detach().to(torch.float64)
    for bi in range(2):
        for ni in range(3):
            atoms_clamped = [(float(rc_uh[bi, ni]) - 1.0, float(pr_uh[bi, ni]))] + [
                (
                    math.expm1(max(-c_uh, min(c_uh, float(q_uh[bi, ni, j])))),
                    (1.0 - float(pr_uh[bi, ni])) * float(CANONICAL_QUADRATURE_WEIGHTS[j]),
                )
                for j in range(19)
            ]
            mu_clamped = math.fsum(m * x for x, m in atoms_clamped)
            assert abs(float(sk_uh.expected_return[bi, ni].detach()) - mu_clamped) <= 1e-6
            assert (
                abs(
                    float(sk_uh.expected_return[bi, ni].detach())
                    - float(uh_out.expected_simple_return[bi, ni, 4].detach())
                )
                <= 1e-6
            )


def test_pillar2_differential_adahedge_vs_textbook_loop_and_regret_bound() -> None:
    """Differential parity <= 1e-13 vs textbook de Rooij et al. (2014) + formal regret bound."""
    rng = np.random.Generator(np.random.PCG64(321))
    T, K = 120, 5
    losses_seq = rng.uniform(0.0, 1.0, size=(T, K))

    agg = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(
            member_names=CANONICAL_FAMILIES,
            alpha_share=0.0,
            floor_ratio=0.0,
            turnover_netting_lambda=0.0,
            data_mode=DataMode.MODE_A_PRE2024,
        )
    )

    # Independent textbook FP64 AdaHedge loop
    p_ref = np.full(K, 1.0 / K, dtype=np.float64)
    L_ref = np.zeros(K, dtype=np.float64)
    delta_ref = 0.0
    total_h_ref = 0.0
    log_k = math.log(float(K))

    for t in range(T):
        ts = TS_2023_06_01 + t * TS_DAY_NS
        w_prod = agg.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=ts)
        assert float(np.max(np.abs(w_prod - p_ref))) <= 1e-13

        ell = losses_seq[t]
        agg.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts + TS_DAY_NS,
            losses=ell,
        )

        # Reference step
        h_t = float(np.dot(p_ref, ell))
        if delta_ref <= 0.0:
            m_t = float(np.min(ell))
        else:
            eta = log_k / delta_ref
            l_min = float(np.min(ell))
            m_t = l_min - math.log(float(np.sum(p_ref * np.exp(-eta * (ell - l_min))))) / eta
        delta_ref += max(h_t - m_t, 0.0)
        L_ref += ell
        total_h_ref += h_t
        eta_next = log_k / delta_ref
        c_min = float(np.min(L_ref))
        raw = np.exp(-eta_next * (L_ref - c_min))
        p_ref = raw / float(np.sum(raw))

    agg.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, TS_2023_06_01 + T * TS_DAY_NS)
    snap = agg.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert abs(snap.delta_sum - delta_ref) <= 1e-13
    assert float(np.max(np.abs(snap.weights - p_ref))) <= 1e-13
    # Formal AdaHedge worst-case regret bound: R_T <= 2*sqrt(T*ln(K)) + ln(K)
    regret_bound = 2.0 * math.sqrt(T * log_k) + log_k
    assert snap.realized_regret <= regret_bound

    # Fixed-Share dynamic-regret regime switch test: F1 wins first 60 steps, F4 wins next 60!
    agg_fs = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(alpha_share=0.04, floor_ratio=0.05, turnover_netting_lambda=0.1)
    )
    omega = np.eye(5, dtype=np.float64) * 0.05
    for t in range(120):
        ts = TS_2023_06_01 + t * TS_DAY_NS
        ell = np.full(5, 0.8)
        ell[0 if t < 60 else 3] = 0.05
        ics = np.full(5, 0.01)
        ics[0 if t < 60 else 3] = 0.08
        agg_fs.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts,
            losses=ell,
            turnover_omega=omega,
            specialist_ics=ics,
        )
        agg_fs.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, ts)
    w_after_switch = agg_fs.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).weights
    assert int(np.argmax(w_after_switch)) == 3
    assert float(w_after_switch[3]) > 0.65


def test_pillar2_differential_pdcfr_plus_vs_scipy_linprog_and_league() -> None:
    """Differential check: pure PDCFR+ matches independent scipy.optimize.linprog minimax value."""
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(max_iter=2500, target_nash_conv=1e-6))
    rng = np.random.Generator(np.random.PCG64(331))

    test_matrices = [
        np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64),
        rng.normal(0.0, 1.0, size=(5, 5)),
        rng.normal(0.0, 1.0, size=(16, 16)),
        rng.normal(0.0, 1.0, size=(32, 32)),
    ]
    for M in test_matrices:
        sol = solver.solve(M)
        nc_verified = verify_nash_conv_certificate(
            M,
            sol.row_strategy,
            sol.col_strategy,
            max_nash_conv=1e-6,
            declared_nash_conv=sol.nash_conv,
        )
        assert nc_verified <= 1e-6
        assert sol.converged is True

        # Independent LP oracle: max v s.t. M^T x >= v*1, sum(x) = 1, x >= 0
        k1, k2 = M.shape
        c_lp = np.zeros(k1 + 1, dtype=np.float64)
        c_lp[-1] = -1.0  # maximize v
        A_ub = np.hstack([-M.T, np.ones((k2, 1), dtype=np.float64)])
        b_ub = np.zeros(k2, dtype=np.float64)
        A_eq = np.ones((1, k1 + 1), dtype=np.float64)
        A_eq[0, -1] = 0.0
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, None)] * k1 + [(None, None)]
        res = linprog(
            c_lp, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs"
        )
        assert res.success
        lp_game_value = float(res.x[-1])
        assert abs(sol.game_value - lp_game_value) <= 1e-6

    # Additive SelfPlayLeagueManager integration on cyclic RPS meta-game
    league = SelfPlayLeagueManager(seed=332)
    league.register_agent(
        "F1_rock",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league.register_agent(
        "F2_paper",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league.register_agent(
        "F3_scissors",
        "F3",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league._head_to_head[("F1_rock", "F3_scissors")] = [1.0]
    league._head_to_head[("F3_scissors", "F1_rock")] = [0.0]
    league._head_to_head[("F2_paper", "F1_rock")] = [1.0]
    league._head_to_head[("F1_rock", "F2_paper")] = [0.0]
    league._head_to_head[("F3_scissors", "F2_paper")] = [1.0]
    league._head_to_head[("F2_paper", "F3_scissors")] = [0.0]

    probs, meta_sol = solver.solve_league_meta_nash(league)
    assert meta_sol is not None and meta_sol.nash_conv <= 1e-12
    for sid in ("F1_rock", "F2_paper", "F3_scissors"):
        assert abs(probs[sid] - 1.0 / 3.0) <= 1e-9


def test_pillar2_differential_governor_euler_cvar_cdt_and_killswitch() -> None:
    """Exact 0.000e+00 parity with Tier A euler_cvar_attribution + CDT risk bound + KS min."""
    rng = np.random.Generator(np.random.PCG64(341))
    T = 150
    eps_target = 0.12
    gamma_cdt = 0.30
    lam_max = 4.0

    gov = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            target_risk_epsilon=eps_target,
            cdt_step_gamma=gamma_cdt,
            lambda_min=0.0,
            lambda_max=lam_max,
            cvar_p_tail=0.10,
            cvar_min_obs=20,
            sleeve_names=CANONICAL_FAMILIES,
        )
    )
    ks = RegimeShiftKillSwitch(KillSwitchConfig())
    ks_dec = ks.step(decision_ts_ns=TS_2023_06_01, router_probs=np.full(5, 0.2))

    # Construct adversarial shifting loss sequence where high lambda cuts realized loss below eps
    sleeve_rets = rng.normal(0.001, 0.015, size=(T, 5))
    sleeve_rets[:, 0] *= 4.0  # Make F1 dominate tail risk!
    sleeve_w = np.full(5, 0.2, dtype=np.float64)
    realized_losses: list[float] = []

    for t in range(T):
        ts = TS_2023_06_01 + t * TS_DAY_NS
        dec_pre = gov.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=ts,
            killswitch_decision=ks_dec,
        )
        # Downstream invariant: effective_gross_cap <= killswitch_gross_cap ALWAYS!
        assert dec_pre.effective_gross_cap <= ks_dec.gross_exposure_cap + 1e-15

        # Adversarial shock moderated by CDT scale: when cdt_scale drops, decision loss drops!
        base_shock = 0.35 if (40 <= t < 90) else 0.08
        loss_t = min(1.0, max(0.0, base_shock * dec_pre.cdt_scale))
        realized_losses.append(loss_t)
        gov.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts + TS_DAY_NS,
            decision_loss=loss_t,
            net_return=float(np.dot(sleeve_w, sleeve_rets[t])),
            sleeve_returns=sleeve_rets[t],
            sleeve_weights=sleeve_w,
        )

    final_dec = gov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + T * TS_DAY_NS,
        killswitch_decision=ks_dec,
    )

    # 1. Exact CDT long-run risk guarantee: mean(L_t) <= eps + (lam_max - lam_min)/(gamma * T)
    cdt_upper_bound = eps_target + (lam_max - 0.0) / (gamma_cdt * T)
    assert final_dec.empirical_risk_mean <= cdt_upper_bound + 1e-12

    # 2. Exact 0.000e+00 parity with locked Tier A euler_cvar_attribution on component losses
    rc_ref, var_ref, es_ref = euler_cvar_attribution(-(sleeve_rets * sleeve_w), p_tail=0.10)
    assert final_dec.euler_cvar_ready is True
    assert final_dec.euler_rc is not None and final_dec.euler_es is not None
    assert float(np.max(np.abs(final_dec.euler_rc - rc_ref))) == 0.0
    assert final_dec.euler_es == es_ref
    assert final_dec.euler_var == var_ref
    assert abs(float(np.sum(final_dec.euler_rc)) - final_dec.euler_es) <= 1e-12
    # F1 dominated tail risk -> its sleeve cap must be strictly throttled below 1.0!
    assert float(final_dec.sleeve_caps[0]) < 1.0


def test_pillar2_differential_ccca_factor_neutral_and_capacity_router() -> None:
    """Verify exact CCCA 4-ch sum, factor neutralization vs NumPy lstsq, & capacity caps."""
    rng = np.random.Generator(np.random.PCG64(351))
    B, T, N, K = 2, 5, 10, 3

    # 1. CCCA 4-channel sum identity <= 1e-14
    w = torch.as_tensor(rng.normal(0.0, 0.1, size=(B, T, N)), dtype=torch.float64)
    w_base = torch.full((B, T, N), 1.0 / N, dtype=torch.float64)
    r = torch.as_tensor(rng.normal(0.001, 0.02, size=(B, T, N)), dtype=torch.float64)
    c_imp = torch.as_tensor(rng.uniform(0.0, 0.002, size=(B, T)), dtype=torch.float64)
    c_sh = torch.as_tensor(rng.uniform(0.0, 0.001, size=(B, T)), dtype=torch.float64)
    ccca = decompose_ccca_four_channels(
        w, r, baseline_weights=w_base, impact_cost=c_imp, shadow_cash_cost=c_sh
    )
    assert float(ccca["decomp_residual"].max()) <= 1e-14
    # Independent explicit sum check
    rebuilt = ccca["r_alpha"] + ccca["r_beta"] + ccca["r_impact"] + ccca["r_shadow"]
    assert float((rebuilt - ccca["net_return"]).abs().max()) <= 1e-14

    # 2. Factor neutralization vs independent NumPy normal equations + 1e30 overflow immunity
    s_np = rng.normal(0.0, 1.0, size=(N,))
    B_np = rng.normal(0.0, 1.0, size=(N, K))
    ridge = 0.75
    X_aug = np.column_stack([np.ones(N), B_np])
    P = ridge * np.eye(K + 1)
    P[0, 0] = 0.0
    s_dm = s_np - np.mean(s_np)
    beta_ref = np.linalg.solve(X_aug.T @ X_aug + P, X_aug.T @ s_dm)
    r_ref = s_dm - X_aug @ beta_ref
    r_ref = r_ref - np.mean(r_ref)

    r_prod = differentiable_factor_neutralize_fp64(
        torch.as_tensor(s_np, dtype=torch.float64),
        torch.as_tensor(B_np, dtype=torch.float64),
        ridge_lambda=ridge,
    ).numpy()
    assert float(np.max(np.abs(r_prod - r_ref))) <= 1e-12

    # Overflow immunity at 1e30 scale (linear homogeneity!)
    r_big = differentiable_factor_neutralize_fp64(
        torch.as_tensor(s_np * 1e30, dtype=torch.float64),
        torch.as_tensor(B_np, dtype=torch.float64),
        ridge_lambda=ridge,
    ).numpy()
    assert bool(np.all(np.isfinite(r_big)))
    assert float(np.max(np.abs(r_big / 1e30 - r_ref))) <= 1e-11

    # 3. CapacityAwareLiquidityRouter -> extract_capacity_weight_caps -> OW scheduler
    router = CapacityAwareLiquidityRouter()
    cands = [
        CapacityCandidateAsset(
            asset_uid=101,
            symbol="GOOD_MID",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            p_mid_primary=50.0,
            r_hat_cons_long=0.015,
            r_hat_cons_short=-0.015,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
            adv_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            stock_borrow_rate_annual=0.005,
        ),
        CapacityCandidateAsset(
            asset_uid=102,
            symbol="MISSING_ADV",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            p_mid_primary=25.0,
            r_hat_cons_long=0.02,
            r_hat_cons_short=-0.02,
            adv_21d_nominal=None,
            sigma_daily=0.03,
            liquidity_origin=LiquidityOrigin.ABSENT,
        ),
    ]
    rr = router.route_capital(
        cands, target_aum_base=1_000_000.0, portfolio_decision_ts_ns=TS_2023_06_01
    )
    caps = extract_capacity_weight_caps(rr, [101, 102])
    assert caps[0] > 0.0
    assert caps[1] == 0.0  # Fail-closed SIZE_INDETERMINATE -> 0.0 weight cap!


# ---------------------------------------------------------------------------
# PILLAR 3: Deterministic Hypothesis Property Fuzzing (derandomize=True)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    shift=st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=1e-4, max_value=2.0, allow_nan=False, allow_infinity=False),
    perm_idx=st.integers(min_value=0, max_value=23),
)
def test_pillar3_hypothesis_permutation_equivariance_and_simplex(
    shift: float, scale: float, perm_idx: int
) -> None:
    perms = [
        [0, 1, 2, 3],
        [1, 0, 2, 3],
        [3, 2, 1, 0],
        [2, 0, 3, 1],
    ]
    perm = perms[perm_idx % len(perms)]
    inv_perm = [perm.index(i) for i in range(4)]

    # 1. DistributionalSpectralKellyHead exact 0.000e+00 permutation equivariance
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=401))
    with torch.no_grad():
        head.out_proj.weight.fill_(0.1)
    q19 = _make_monotonic_19q(1, 4, seed=402) * scale + shift
    base = torch.tensor([[0.1, -0.2, 0.3, -0.05]], dtype=torch.float64) * scale
    out_orig = head(q19, base).score_out.detach()
    out_perm = head(q19[:, perm, :], base[:, perm]).score_out.detach()[:, inv_perm]
    assert float((out_orig - out_perm).abs().max()) == 0.0

    # 2. Simplex projection with floor invariant under extreme shifts
    v = np.array([shift * 1e6, -shift * 1e6, scale, -scale], dtype=np.float64)
    fl = np.array([0.1, 0.05, 0.05, 0.0], dtype=np.float64)
    w = project_to_simplex_with_floor(v, fl)
    assert abs(math.fsum(float(x) for x in w) - 1.0) <= 1e-13
    assert bool(np.all(w >= fl - 1e-14))
    assert simplex_kkt_residual(w - v, w, fl) <= 1e-10


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    log_scale=st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=10000),
)
def test_pillar3_hypothesis_extreme_magnitudes_and_nash_simplex(
    log_scale: float, seed: int
) -> None:
    mag = 10.0**log_scale
    rng = np.random.Generator(np.random.PCG64(seed))
    M = rng.normal(0.0, 1.0, size=(4, 4)) * mag

    # PDCFR+ scale invariance across 1e-12 .. 1e12
    solver = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(max_iter=1200, target_nash_conv=1e-6 * max(mag, 1.0))
    )
    sol = solver.solve(M)
    assert bool(np.all(np.isfinite(sol.row_strategy))) and bool(
        np.all(np.isfinite(sol.col_strategy))
    )
    assert abs(float(np.sum(sol.row_strategy)) - 1.0) <= 1e-12
    assert abs(float(np.sum(sol.col_strategy)) - 1.0) <= 1e-12
    assert bool(np.all(sol.row_strategy >= -1e-14)) and bool(np.all(sol.col_strategy >= -1e-14))
    assert sol.nash_conv_rel <= 1e-5

    # P1-B5-19/20: Independent strict fixed-point residual bound (ZERO copied relaxation!)
    # Scale tau proportionally for extreme payoff scales so condition number stays well-posed,
    # verifying exact independent probability-space residual <= 1e-7 across 1e-12..1e12!
    tau_scaled = 0.5 * max(mag, 1.0)
    en = DifferentiableEntropicNashLayer(tau=tau_scaled, max_kkt_residual=1e-7)
    out = en(torch.as_tensor(M, dtype=torch.float64))
    assert torch.isfinite(out.row_strategy).all() and torch.isfinite(out.col_strategy).all()
    assert abs(float(out.row_strategy.sum()) - 1.0) <= 1e-12
    assert abs(float(out.col_strategy.sum()) - 1.0) <= 1e-12
    assert out.equilibrium_certified is True
    assert float(out.fixed_point_residual) <= 1e-7
    # Independent best-response fixed-point verification directly on M!
    m_t = torch.as_tensor(M, dtype=torch.float64)
    sm_x_ref = torch.softmax((m_t @ out.col_strategy) / tau_scaled, dim=-1)
    sm_y_ref = torch.softmax(-(m_t.T @ out.row_strategy) / tau_scaled, dim=-1)
    ind_fp = max(
        float((out.row_strategy - sm_x_ref).abs().max()),
        float((out.col_strategy - sm_y_ref).abs().max()),
    )
    assert ind_fp <= 1e-7


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    ts_offset=st.integers(min_value=-100_000_000, max_value=100_000_000),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_pillar3_hypothesis_timestamps_and_fail_closed_nonfinite(
    ts_offset: int, bad_val: float
) -> None:
    ts = SEAL_CUTOFF_TS_NS + ts_offset
    if ts >= SEAL_CUTOFF_TS_NS:
        with pytest.raises(SealViolationError):
            validate_timestamp_ns(ts, data_mode=DataMode.MODE_A_PRE2024)
    else:
        assert validate_timestamp_ns(ts, data_mode=DataMode.MODE_A_PRE2024) == ts

    # Fail-closed non-finite rejection on neural & solver primitives
    head = DistributionalSpectralKellyHead()
    q_bad = _make_monotonic_19q(1, 3, seed=411)
    q_bad[0, 0, 0] = bad_val
    with pytest.raises(ValueError):
        head(q_bad, torch.zeros((1, 3), dtype=torch.float64))

    en = DifferentiableEntropicNashLayer()
    M_bad = torch.zeros((3, 3), dtype=torch.float64)
    M_bad[1, 1] = bad_val
    with pytest.raises(ValueError):
        en(M_bad)


# ---------------------------------------------------------------------------
# PILLAR 4: Explicit 10-Mutant Fault-Injection Kill Matrix + Positive Control
# ---------------------------------------------------------------------------


def _assert_m1_delayed_maturity_no_premature_leak(
    agg: CausalAdaHedgeFixedShareAggregator, *, drain_fn: Any
) -> None:
    """Invariant: feedback maturing at t + 1 ns MUST NOT affect decision at t."""
    t_now = TS_2023_06_01
    w_before = agg.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_now)
    agg.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_now,
        matured_ts_ns=t_now + 1,  # 1 nanosecond in the future!
        losses=np.array([10.0, 0.0, 0.0, 0.0, 0.0]),
    )
    drain_fn(agg, MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_now)
    w_at_now = agg.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).weights
    assert float(np.max(np.abs(w_at_now - w_before))) == 0.0, "M1 premature +1ns maturity leak!"


def _assert_m2_no_contemporaneous_collider_leak(dfl: SmoothProximalFactorNeutralDFLLayer) -> None:
    """Invariant: mutating future realized returns r_{t+1} causes 0.000e+00 drift in w_t
    through the UNCHANGED production ``dfl.forward(scores, realized_returns)`` entry point."""
    gen = torch.Generator().manual_seed(502)
    s_pre = torch.randn(1, 3, 5, dtype=torch.float64, generator=gen) * 0.1
    r1 = torch.randn(1, 3, 5, dtype=torch.float64, generator=gen) * 0.02
    r2 = r1 + 5.0  # Extreme shock to future realized returns!
    w1 = dfl(s_pre, r1).weights.detach()
    w2 = dfl(s_pre, r2).weights.detach()
    assert float((w1 - w2).abs().max()) == 0.0, "M2 contemporaneous collider leak!"


def _assert_m3_fm8_cross_market_isolation(agg: CausalAdaHedgeFixedShareAggregator) -> None:
    """Invariant: +1e5 US loss shock causes 0.000e+00 drift on CN partition."""
    t0 = TS_2023_06_01
    w_cn_before = agg.get_weights(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, decision_ts_ns=t0)
    agg.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t0,
        matured_ts_ns=t0,
        losses=np.array([1e5, 0.0, 0.0, 0.0, 0.0]),
    )
    agg.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0)
    w_cn_after = agg.get_weights(
        MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, decision_ts_ns=t0 + 1
    )
    assert float(np.max(np.abs(w_cn_after - w_cn_before))) == 0.0, "M3 FM-8 cross-market bleed!"


def _assert_m4_mode_a_seal_blocks_2024(validator_fn: Any) -> None:
    """Invariant: Mode A MUST raise SealViolationError on timestamp == 2024-01-01T00:00:00Z."""
    blocked = False
    try:
        validator_fn(SEAL_CUTOFF_TS_NS, data_mode=DataMode.MODE_A_PRE2024)
    except SealViolationError:
        blocked = True
    assert blocked, "M4 Mode A >= 2024-01-01Z seal bypassed!"


def _assert_m5_dfl_gradient_descent_improves_sharpe(loss_sign: float) -> None:
    """Invariant: stepping along -grad(total_loss) MUST increase net_sharpe on clean signal."""
    dfl = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.4,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            cvar_weight=0.0,
            turnover_weight=0.0,
            score_l2_anchor=0.0,
            ow_lambda=0.0,
        )
    )
    gen = torch.Generator().manual_seed(505)
    ret = torch.randn(1, 20, 5, dtype=torch.float64, generator=gen) * 0.02
    scores = (torch.randn(1, 20, 5, dtype=torch.float64, generator=gen) * 0.05).requires_grad_(True)
    out0 = dfl(scores, ret, linear_cost_rate=0.0, impact_kappa=0.0)
    (loss_sign * out0.total_loss).backward()
    assert scores.grad is not None
    with torch.no_grad():
        s_next = scores - 0.1 * scores.grad
    out1 = dfl(s_next, ret, linear_cost_rate=0.0, impact_kappa=0.0)
    assert float(out1.net_sharpe.detach().mean()) > float(out0.net_sharpe.detach().mean()), (
        "M5 sign-flipped DFL grad!"
    )


def _assert_m6_disabled_passthrough_exact_zero(head: DistributionalSpectralKellyHead) -> None:
    """Invariant: enabled=False MUST yield exact 0.000e+00 delta from base_score."""
    q19 = _make_monotonic_19q(1, 4, seed=506)
    base = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64)
    out = head(q19, base)
    assert float((out.score_out - base).abs().max()) == 0.0, (
        "M6 enabled=False leaked nonzero delta!"
    )


def _assert_m7_single_zero_no_double_zero_deadlock(head: DistributionalSpectralKellyHead) -> None:
    """Invariant: step-0 W_out.grad MUST be non-zero (kills FM-5 Double-Zero W_in=0, W_out=0)."""
    q19 = _make_monotonic_19q(1, 4, seed=507)
    base = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64)
    head.zero_grad()
    out = head(q19, base)
    (out.score_out * torch.tensor([[1.0, -1.0, 2.0, -2.0]], dtype=torch.float64)).sum().backward()
    assert head.out_proj.weight.grad is not None
    assert float(head.out_proj.weight.grad.abs().max()) > 1e-6, "M7 FM-5 Double-Zero deadlock!"


def _assert_m8_smooth_stress_cvar_gradcheck_on_tie(cvar_fn: Any) -> None:
    """Invariant: S=5 stress CVaR MUST pass FP64 gradcheck on exact worst-2 scenario tie."""
    # Exact tie at the 40% (2-of-5) quantile boundary: two identical losses at 0.20!
    losses = torch.tensor([[0.50, 0.20, 0.20, 0.05, 0.01]], dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(cvar_fn, (losses,), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert ok, "M8 discontinuous torch.sort kink detected on scenario tie!"


def _assert_m9_cn_t1_locked_buy_cannot_be_sold(
    sched: DifferentiableMultiHorizonOWScheduler,
) -> None:
    """Invariant: CN T+1 MUST forbid selling today's locked-buy shares under unchanged call."""
    # Hold w0 = [0.10, 0.10, 0.10], where asset 0 had 0.08 bought today (only 0.02 sellable!).
    w0 = torch.tensor([[0.10, 0.10, 0.10]], dtype=torch.float64)
    locked_buy = torch.tensor([[0.08, 0.0, 0.0]], dtype=torch.float64)
    mu_sell = torch.tensor(
        [[[-1.0, 0.2, 0.2], [-1.0, 0.2, 0.2]]], dtype=torch.float64
    )  # Strong sell on asset 0!
    out = sched(
        mu_sell,
        w0,
        w_locked_buy_today=locked_buy,
        is_cn_t1=True,
    )
    # Today's step (h=0) MUST keep w[0, 0, 0] >= 0.08!
    assert float(out.weights[0, 0, 0].detach()) >= 0.08 - 1e-12, (
        "M9 CN T+1 locked-buy sell violation!"
    )


def _assert_m10_nash_conv_certificate_authentic(
    M: np.ndarray, row_s: np.ndarray, col_s: np.ndarray, declared_nc: float
) -> None:
    """Invariant: NashConv certificate MUST match exact exploitability <= 1e-6."""
    verify_nash_conv_certificate(
        M, row_s, col_s, max_nash_conv=1e-6, declared_nash_conv=declared_nc
    )


def test_pillar4_ten_mutant_fault_injection_kill_matrix() -> None:
    """ALL 10/10 mutants MUST pass clean code and FAIL the exact same invariant when mutated!"""
    killed: dict[str, bool] = {}

    # --- M1: +1ns premature maturity leak ---
    agg_clean = CausalAdaHedgeFixedShareAggregator()
    _assert_m1_delayed_maturity_no_premature_leak(
        agg_clean, drain_fn=lambda a, m, i, t: a.drain_matured(m, i, t)
    )
    agg_mut1 = CausalAdaHedgeFixedShareAggregator()
    try:
        _assert_m1_delayed_maturity_no_premature_leak(
            agg_mut1, drain_fn=lambda a, m, i, t: a.drain_matured(m, i, t + 1)
        )
        killed["M1"] = False
    except AssertionError:
        killed["M1"] = True

    # --- M2: Contemporaneous return collider leak (P1-B5-20: unchanged production forward!) ---
    dfl_m2_clean = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(seed=502))
    _assert_m2_no_contemporaneous_collider_leak(dfl_m2_clean)

    class _LeakyColliderDFL(SmoothProximalFactorNeutralDFLLayer):
        """Mutant injecting future realized_returns into pre-trade scores inside forward()."""

        def forward(self, scores: torch.Tensor, realized_returns: torch.Tensor, **kw: Any) -> Any:
            return super().forward(scores + 0.1 * realized_returns, realized_returns, **kw)

    try:
        _assert_m2_no_contemporaneous_collider_leak(_LeakyColliderDFL(ProximalDFLConfig(seed=502)))
        killed["M2"] = False
    except AssertionError:
        killed["M2"] = True

    # --- M3: FM-8 cross-market bleed ---
    agg_m3_clean = CausalAdaHedgeFixedShareAggregator()
    _assert_m3_fm8_cross_market_isolation(agg_m3_clean)

    class _LeakyFM8Aggregator(CausalAdaHedgeFixedShareAggregator):
        """Mutant collapsing all markets/instruments onto shared US_EQ partition."""

        def submit_feedback(self, market_id: Any, instrument_type: Any, **kw: Any) -> int:
            return super().submit_feedback(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, **kw)

        def drain_matured(self, market_id: Any, instrument_type: Any, decision_ts_ns: int) -> int:
            return super().drain_matured(
                MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns
            )

        def get_weights(self, market_id: Any, instrument_type: Any, **kw: Any) -> np.ndarray:
            return super().get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, **kw)

    try:
        _assert_m3_fm8_cross_market_isolation(_LeakyFM8Aggregator())
        killed["M3"] = False
    except AssertionError:
        killed["M3"] = True

    # --- M4: Mode A >= 2024-01-01Z seal bypass ---
    _assert_m4_mode_a_seal_blocks_2024(validate_timestamp_ns)
    try:
        _assert_m4_mode_a_seal_blocks_2024(
            lambda ts, data_mode: validate_timestamp_ns(ts, data_mode=DataMode.MODE_B_LIVE_T0)
        )
        killed["M4"] = False
    except AssertionError:
        killed["M4"] = True

    # --- M5: Sign-flipped DFL gradient ---
    _assert_m5_dfl_gradient_descent_improves_sharpe(loss_sign=+1.0)
    try:
        _assert_m5_dfl_gradient_descent_improves_sharpe(loss_sign=-1.0)
        killed["M5"] = False
    except AssertionError:
        killed["M5"] = True

    # --- M6: enabled=False leaking 1e-9 nonzero delta ---
    head_off = DistributionalSpectralKellyHead(SpectralKellyConfig(enabled=False))
    _assert_m6_disabled_passthrough_exact_zero(head_off)

    class _LeakyDisabledHead(DistributionalSpectralKellyHead):
        def forward(self, quantiles_log: torch.Tensor, base_score: torch.Tensor, **kw: Any) -> Any:
            out = super().forward(quantiles_log, base_score, **kw)
            return copy.copy(out).__class__(**{**out.__dict__, "score_out": out.score_out + 1e-9})

    try:
        _assert_m6_disabled_passthrough_exact_zero(
            _LeakyDisabledHead(SpectralKellyConfig(enabled=False))
        )
        killed["M6"] = False
    except AssertionError:
        killed["M6"] = True

    # --- M7: FM-5 Double-Zero (W_in=0, W_out=0) deadlock ---
    head_s0 = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=517))
    _assert_m7_single_zero_no_double_zero_deadlock(head_s0)
    head_double_zero = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=517))
    with torch.no_grad():
        head_double_zero.in_proj.weight.zero_()  # Mutant: Double-Zero FM-5!
    try:
        _assert_m7_single_zero_no_double_zero_deadlock(head_double_zero)
        killed["M7"] = False
    except AssertionError:
        killed["M7"] = True

    # --- M8: Re-injecting discontinuous torch.sort kink into T6 stress CVaR ---
    _assert_m8_smooth_stress_cvar_gradcheck_on_tie(
        lambda x: envelope_smooth_cvar_cinf(x, p_tail=0.40, tau=1e-2)
    )
    try:
        _assert_m8_smooth_stress_cvar_gradcheck_on_tie(
            lambda x: torch.sort(x, dim=-1, descending=True).values[:, :2].mean(dim=-1)
        )
        killed["M8"] = False
    except (AssertionError, GradcheckError):
        killed["M8"] = True

    # --- M9: CN T+1 locked-buy sell violation (P1-B5-20: unchanged is_cn_t1=True call!) ---
    ow_cn_cfg = MultiHorizonOWConfig(
        enforce_neutrality=False,
        long_only=True,
        max_weight=0.5,
        gross_cap=1.0,
        apply_box_projection=True,
    )
    sched_cn = DifferentiableMultiHorizonOWScheduler(ow_cn_cfg)
    _assert_m9_cn_t1_locked_buy_cannot_be_sold(sched_cn)

    class _BrokenCNT1Scheduler(DifferentiableMultiHorizonOWScheduler):
        """Mutant internally ignoring is_cn_t1 behind unchanged production caller signature."""

        def forward(self, mu_hat: torch.Tensor, w0: torch.Tensor, **kw: Any) -> Any:
            kw_mut = dict(kw)
            kw_mut["is_cn_t1"] = False
            return super().forward(mu_hat, w0, **kw_mut)

    try:
        _assert_m9_cn_t1_locked_buy_cannot_be_sold(_BrokenCNT1Scheduler(ow_cn_cfg))
        killed["M9"] = False
    except AssertionError:
        killed["M9"] = True

    # --- M10: Forged declared NashConv on a TRUE exact equilibrium (P3-P1-1) ---
    # Using a TRUE equilibrium (exact NashConv == 0.0) ensures deleting the declared_nash_conv
    # check CANNOT be masked by the independent max_nash_conv threshold!
    rps = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=np.float64)
    sol_clean = PDCFRPlusPSROMetaSolver().solve(rps)
    _assert_m10_nash_conv_certificate_authentic(
        rps, sol_clean.row_strategy, sol_clean.col_strategy, sol_clean.nash_conv
    )
    try:
        # Mutant: valid exact equilibrium [1/3, 1/3, 1/3] with forged declared_nc = 0.05!
        _assert_m10_nash_conv_certificate_authentic(
            rps, sol_clean.row_strategy, sol_clean.col_strategy, declared_nc=0.05
        )
        killed["M10"] = False
    except ValueError as exc:
        killed["M10"] = "FORGED_NASHCONV_CERTIFICATE" in str(exc)

    assert len(killed) == 10
    survivors = [k for k, v in killed.items() if not v]
    assert survivors == [], f"Surviving mutants detected: {survivors}"


def test_pillar4_positive_control_notrade_inertia_cuts_turnover_and_preserves_net_sharpe() -> None:
    """Wang & Hasuike (2026) positive control: smooth L1+3/2 no-trade inertia around w_prev
    dramatically cuts noisy turnover churn while improving net-of-cost Sharpe!"""
    gen = torch.Generator().manual_seed(601)
    T, N = 80, 10
    # Persistent underlying true alpha + high-frequency daily estimation jitter
    true_alpha = torch.linspace(-0.008, 0.008, N, dtype=torch.float64).view(1, 1, N).expand(1, T, N)
    ret = true_alpha + torch.randn((1, T, N), generator=gen, dtype=torch.float64) * 0.012
    # Noisy alpha forecast: true signal + zero-mean daily churn noise
    noisy_scores = (
        true_alpha * 12.0 + torch.randn((1, T, N), generator=gen, dtype=torch.float64) * 0.06
    )

    dfl_no_inertia = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.25,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            ow_lambda=0.004,
            seed=602,
        )
    )
    dfl_with_inertia = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.25,
            gross_cap=1.0,
            prox_l1_inertia=0.08,
            prox_impact32_inertia=0.15,
            ow_lambda=0.004,
            seed=602,
        )
    )

    out_raw = dfl_no_inertia(noisy_scores, ret, linear_cost_rate=0.0025, impact_kappa=0.015)
    out_inert = dfl_with_inertia(noisy_scores, ret, linear_cost_rate=0.0025, impact_kappa=0.015)

    turn_raw = float(out_raw.mean_turnover.detach().mean())
    turn_inert = float(out_inert.mean_turnover.detach().mean())
    sharpe_raw = float(out_raw.net_sharpe.detach().mean())
    sharpe_inert = float(out_inert.net_sharpe.detach().mean())

    # No-trade inertia must cut turnover by > 35% AND strictly improve net-of-cost Sharpe!
    assert turn_inert < 0.65 * turn_raw
    assert sharpe_inert > sharpe_raw


def test_extra_cn_halt_and_limit_locks_and_ow_kernel_psd() -> None:
    """Verify halted & limit-up/down tradability bits + OW kernel SPD property."""
    K_ow = build_ow_kernel_matrix(6, torch.tensor([0.3, 0.8], dtype=torch.float64), ow_lambda=0.05)
    eigs = torch.linalg.eigvalsh(K_ow)
    assert float(eigs.min()) > 0.0

    # Halted asset 0 stays strictly frozen at w0[0] while tradable assets rebalance!
    sched = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            enforce_neutrality=True,
            max_weight=0.5,
            gross_cap=1.0,
            apply_box_projection=True,
        )
    )
    w0 = torch.tensor([[0.12, -0.06, -0.06]], dtype=torch.float64)
    mu = torch.tensor([[[-0.5, 0.3, -0.2], [-0.5, 0.3, -0.2]]], dtype=torch.float64)
    bits = np.array([int(TradabilityBit.HALTED), 0, 0], dtype=np.uint32)
    out = sched(mu, w0, tradability_bits=bits)
    assert abs(float(out.weights[0, 0, 0].detach()) - 0.12) <= 1e-13
    assert abs(float(out.weights[0, 1, 0].detach()) - 0.12) <= 1e-13
    assert float(out.max_neutrality_residual) <= 1e-12


def test_self_audit_adversarial_edge_cases_and_amp_fail_closed() -> None:
    """Adversarial self-audit regressions: extreme active z=1e10 gross cap, degenerate games,
    AMP/BF16 fail-closed rejection, crossing quantiles, ambiguous B==N sigma, ruin monotonicity."""
    # 1. Extreme active-coordinate gross-cap projection: [1e4/-1e4] & [1e10/-1e10] -> [0.1, -0.1]
    expected_ext = torch.tensor([[0.1, -0.1, 0.0, 0.0]], dtype=torch.float64)
    z_mid = torch.tensor([[1e4, -1e4, 0.0, 0.0]], dtype=torch.float64)
    w_mid = project_box_neutral_gross_exact(
        z_mid,
        torch.full_like(z_mid, -0.2),
        torch.full_like(z_mid, 0.2),
        market_neutral=True,
        gross_cap=0.2,
    )
    assert float((w_mid - expected_ext).abs().max()) <= 1e-11

    z_ext = torch.tensor([[1e10, -1e10, 0.0, 0.0]], dtype=torch.float64)
    w_ext = project_box_neutral_gross_exact(
        z_ext,
        torch.full_like(z_ext, -0.2),
        torch.full_like(z_ext, 0.2),
        market_neutral=True,
        gross_cap=0.2,
    )
    # Exact 2-pass compensated O(N log N) projection achieves machine exactness even at 1e10..1e300!
    assert float((w_ext - expected_ext).abs().max()) <= 1e-14

    # 2. PDCFR+ on rectangular (3x7, 8x3), dominant, all-zero, and duplicate tied-row games
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(max_iter=2500, target_nash_conv=1e-6))
    rng = np.random.Generator(np.random.PCG64(701))
    degenerate_games = [
        rng.normal(0.0, 1.0, size=(3, 7)),
        rng.normal(0.0, 1.0, size=(8, 3)),
        np.zeros((4, 4), dtype=np.float64),
        np.array([[5.0, 4.0, 3.0], [1.0, 0.0, -1.0], [-2.0, -3.0, -4.0]], dtype=np.float64),
        # Duplicate Rock row in RPS (4x3 degenerate tied-row game!)
        np.array(
            [[0.0, -1.0, 1.0], [0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
            dtype=np.float64,
        ),
    ]
    for M in degenerate_games:
        sol = solver.solve(M)
        nc = verify_nash_conv_certificate(
            M,
            sol.row_strategy,
            sol.col_strategy,
            max_nash_conv=1e-6,
            declared_nash_conv=sol.nash_conv,
        )
        assert nc <= 1e-6

    # 3. Fail-closed AMP/BF16/FP16 rejection, crossing quantiles, p_abstain=1, ruin monotonicity
    head = DistributionalSpectralKellyHead()
    q19 = _make_monotonic_19q(1, 3, seed=702)
    base = torch.zeros((1, 3), dtype=torch.float64)
    with pytest.raises(TypeError, match="IEEE float32 or float64"):
        head(q19.to(dtype=torch.bfloat16), base.to(dtype=torch.bfloat16))

    q_cross = q19.clone()
    q_cross[0, 0, 5] = q_cross[0, 0, 4]  # non-strict crossing!
    with pytest.raises(ValueError, match="strictly monotonically increasing"):
        head(q_cross, base)

    out_abstain = head(q19, base, p_abstain=torch.ones((1, 3), dtype=torch.float64))
    assert float(out_abstain.f_kelly.detach().abs().max()) == 0.0

    out_low_ruin = head(q19, base, p_ruin=torch.full((1, 3), 0.01, dtype=torch.float64))
    out_high_ruin = head(q19, base, p_ruin=torch.full((1, 3), 0.25, dtype=torch.float64))
    assert bool((out_high_ruin.spectral_risk.detach() > out_low_ruin.spectral_risk.detach()).all())
    assert bool(
        (out_high_ruin.expected_return.detach() < out_low_ruin.expected_return.detach()).all()
    )

    # 4. Ambiguous B==N 2-D sigma & negative diagonal sigma rejected fail-closed
    sched = DifferentiableMultiHorizonOWScheduler()
    mu_bn = torch.zeros((3, 2, 3), dtype=torch.float64)
    w0_bn = torch.zeros((3, 3), dtype=torch.float64)
    with pytest.raises(ValueError, match="Ambiguous 2-D sigma"):
        sched(mu_bn, w0_bn, sigma=torch.eye(3, dtype=torch.float64))
    # Explicit sigma_is_full=True resolves cleanly!
    out_ok = sched(mu_bn, w0_bn, sigma=torch.eye(3, dtype=torch.float64), sigma_is_full=True)
    assert torch.isfinite(out_ok.weights).all()
    with pytest.raises(ValueError, match="non-negative"):
        sched(mu_bn, w0_bn, sigma=torch.tensor([-0.1, 0.2, 0.3], dtype=torch.float64))


# ---------------------------------------------------------------------------
# MANDATE #1694: Universal Bug-to-Property & Implicit-Invariant Hypothesis Suites
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    z_vals=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=4,
    ),
    locked_shock=st.floats(min_value=-1e14, max_value=1e14, allow_nan=False, allow_infinity=False),
    gross_cap=st.floats(min_value=0.3, max_value=1.2, allow_nan=False, allow_infinity=False),
    market_neutral=st.booleans(),
)
def test_prop_implicit_projection_idempotence_kkt_and_locked_invariance(
    z_vals: list[float],
    locked_shock: float,
    gross_cap: float,
    market_neutral: bool,
) -> None:
    """Universal property (#1694): exact idempotence P(P(z)) == P(z), primal KKT feasibility,
    Euclidean optimality over feasible interior, and 0.000e+00 locked-coordinate shock immunity."""
    z = torch.tensor([z_vals], dtype=torch.float64)
    lo = torch.tensor([[-0.5, -0.5, -0.5, 0.0]], dtype=torch.float64)
    hi = torch.tensor([[0.5, 0.5, 0.5, 0.0]], dtype=torch.float64)
    tm = torch.tensor([[True, True, True, False]])  # Asset 3 locked at 0.0

    w1 = project_box_neutral_gross_exact(
        z, lo, hi, market_neutral=market_neutral, gross_cap=gross_cap, tradable_mask=tm
    )
    # 1. Primal feasibility
    assert float(torch.clamp(w1 - hi, min=0.0).max()) <= 1e-12
    assert float(torch.clamp(lo - w1, min=0.0).max()) <= 1e-12
    assert float(w1.abs().sum()) <= gross_cap + 1e-12
    if market_neutral:
        assert abs(float(w1.sum())) <= 1e-12
    assert float(w1[0, 3]) == 0.0

    # 2. Implicit invariant: exact idempotence P(P(z)) == P(z)
    w2 = project_box_neutral_gross_exact(
        w1, lo, hi, market_neutral=market_neutral, gross_cap=gross_cap, tradable_mask=tm
    )
    assert float((w2 - w1).abs().max()) <= 1e-12

    # 3. Locked-coordinate extreme shock immunity (P0-B4-3 generalized across +-1e14!)
    z_shocked = z.clone()
    z_shocked[0, 3] = locked_shock
    w_shocked = project_box_neutral_gross_exact(
        z_shocked, lo, hi, market_neutral=market_neutral, gross_cap=gross_cap, tradable_mask=tm
    )
    assert float((w_shocked - w1).abs().max()) == 0.0

    # 4. Variational Euclidean optimality: <w1 - z, w_alt - w1> >= 0 for feasible 0 vector
    w_zero = torch.zeros_like(w1)
    assert float(((w1 - z) * (w_zero - w1)).sum()) >= -1e-10


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    s_vals=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=5,
    ),
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    log_scale=st.floats(min_value=-80.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    bad_pad=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_prop_implicit_factor_neutralize_shift_scale_and_masked_nan_grad(
    s_vals: list[float], shift: float, log_scale: float, bad_pad: float
) -> None:
    """Universal property (#1694): zero-mean conservation, shift invariance, 160-order scale
    homogeneity, and 0.000e+00 forward+backward immunity to NaN/Inf on masked-out rows."""
    s_t = torch.tensor([s_vals], dtype=torch.float64)
    B_t = torch.tensor(
        [[[1.0, -0.5], [-0.3, 0.8], [0.5, 0.2], [-1.1, -0.4], [0.2, 0.9]]],
        dtype=torch.float64,
    )
    r0 = differentiable_factor_neutralize_fp64(s_t, B_t, ridge_lambda=0.5)
    # 1. Exact zero-mean conservation
    assert abs(float(r0.mean())) <= 1e-13

    # 2. Exact shift invariance N(s + c*1, B) == N(s, B)
    r_shift = differentiable_factor_neutralize_fp64(s_t + shift, B_t, ridge_lambda=0.5)
    ref_tol = max(1e-11, 1e-11 * (abs(shift) + float(s_t.abs().max())))
    assert float((r_shift - r0).abs().max()) <= ref_tol

    # 3. 160-order positive scale homogeneity (10^-80 .. 10^+80)
    sc = 10.0**log_scale
    r_sc = differentiable_factor_neutralize_fp64(s_t * sc, B_t, ridge_lambda=0.5)
    assert torch.isfinite(r_sc).all()
    if float(r0.abs().max()) > 1e-12:
        assert float((r_sc / sc - r0).abs().max()) <= 1e-11 * max(1.0, float(r0.abs().max()))

    # 4. Masked-out NaN/Inf row yields 0.0 output AND 0.0 finite backward gradient!
    mask = torch.tensor([[True, True, True, True, False]])
    s_pad = s_t.clone()
    s_pad[0, 4] = bad_pad
    s_pad.requires_grad_(True)
    b_pad = B_t.clone()
    b_pad[0, 4, :] = bad_pad
    b_pad.requires_grad_(True)
    r_pad = differentiable_factor_neutralize_fp64(s_pad, b_pad, ridge_lambda=0.5, mask=mask)
    assert torch.isfinite(r_pad).all()
    assert float(r_pad[0, 4].detach()) == 0.0
    (r_pad.pow(2)).sum().backward()
    assert s_pad.grad is not None and torch.isfinite(s_pad.grad).all()
    assert float(s_pad.grad[0, 4]) == 0.0
    assert b_pad.grad is not None and torch.isfinite(b_pad.grad).all()
    assert float(b_pad.grad[0, 4].abs().max()) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    shock=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=5000),
)
def test_prop_implicit_pointwise_fwd_and_bwd_fm8_zero_bleed(shock: float, seed: int) -> None:
    """Universal property (#1694): shocking market slot 1 yields literal 0.000e+00 forward AND
    0.000e+00 backward input-gradient bleed on market slot 0 in SpectralKelly & AdaHedgeBridge."""
    # 1. DistributionalSpectralKellyHead
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=seed))
    with torch.no_grad():
        head.out_proj.weight.fill_(0.15)
    q_a = _make_monotonic_19q(1, 2, seed=seed + 1).requires_grad_(True)
    b_a = torch.tensor([[0.12, -0.08]], dtype=torch.float64, requires_grad=True)
    out_a = head(q_a, b_a).score_out
    ga_q, ga_b = torch.autograd.grad(out_a[0, 0], (q_a, b_a))

    q_b = q_a.detach().clone()
    b_b = b_a.detach().clone()
    # Shock market slot 1 (keep slot 1 quantiles strictly monotonic within log-domain!)
    b_b[0, 1] = b_b[0, 1] + shock
    q_b[0, 1, :] = q_b[0, 1, :] + max(min(shock * 1e-4, 2.0), -2.0)
    q_b.requires_grad_(True)
    b_b.requires_grad_(True)
    out_b = head(q_b, b_b).score_out
    gb_q, gb_b = torch.autograd.grad(out_b[0, 0], (q_b, b_b))

    assert float((out_b[0, 0] - out_a[0, 0]).detach().abs()) == 0.0
    assert float((gb_q[0, 0] - ga_q[0, 0]).abs().max()) == 0.0
    assert float((gb_b[0, 0] - ga_b[0, 0]).abs()) == 0.0
    assert float(gb_q[0, 1].abs().max()) == 0.0
    assert float(gb_b[0, 1].abs()) == 0.0

    # 2. AdaHedgeFusionBridge
    bridge = AdaHedgeFusionBridge(hidden_dim=8, seed=seed + 2)
    with torch.no_grad():
        bridge.out_proj.weight.fill_(0.2)
    gen = torch.Generator().manual_seed(seed + 3)
    ms_a = torch.randn((1, 2, 5), generator=gen, dtype=torch.float64, requires_grad=True)
    wt = torch.full((5,), 0.2, dtype=torch.float64)
    fa = bridge(ms_a, wt).fused_score
    gfa = torch.autograd.grad(fa[0, 0], ms_a)[0]

    ms_b = ms_a.detach().clone()
    ms_b[0, 1, :] = ms_b[0, 1, :] + shock
    ms_b.requires_grad_(True)
    fb = bridge(ms_b, wt).fused_score
    gfb = torch.autograd.grad(fb[0, 0], ms_b)[0]

    assert float((fb[0, 0] - fa[0, 0]).detach().abs()) == 0.0
    assert float((gfb[0, 0] - gfa[0, 0]).abs().max()) == 0.0
    assert float(gfb[0, 1].abs().max()) == 0.0


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    w0=st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    d=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    c_l1=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    eta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_prop_implicit_prox_contraction_odd_symmetry_and_fixed_point(
    w0: float, d: float, c_l1: float, eta: float
) -> None:
    """Universal property (#1694): smooth_prox_l1_impact32 is strictly contractive toward w0,
    exactly odd-symmetric in d = z - w0, and exact fixed point at d == 0."""
    wp = torch.tensor([w0], dtype=torch.float64)
    zp = torch.tensor([w0 + d], dtype=torch.float64)
    zm = torch.tensor([w0 - d], dtype=torch.float64)

    out_p = smooth_prox_l1_impact32(zp, wp, c_l1=c_l1, eta_impact32=eta)
    out_m = smooth_prox_l1_impact32(zm, wp, c_l1=c_l1, eta_impact32=eta)
    out_0 = smooth_prox_l1_impact32(wp, wp, c_l1=c_l1, eta_impact32=eta)

    # 1. Exact fixed point at d == 0
    assert float((out_0 - wp).abs()) == 0.0
    # 2. Strict contraction toward w0: |w_tilde - w0| <= |d|
    delta_p = float(out_p - wp)
    delta_m = float(out_m - wp)
    assert abs(delta_p) <= abs(d) + 1e-14
    # 3. Exact odd symmetry around w0
    assert abs(delta_p + delta_m) <= 1e-14


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    emit_ts=st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS - 10_000),
    delay_ns=st.integers(min_value=1, max_value=9_000),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    shock=st.floats(min_value=0.0, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_prop_implicit_immature_invariance_rollback_and_fm8_across_century(
    emit_ts: int, delay_ns: int, bad_val: float, shock: float
) -> None:
    """Universal property (#1694): across 1926-2023 (incl. pre-1970 negative clocks), unmatured
    NaN/Inf payloads cause 0.000e+00 pre-maturity drift, atomic rollback at maturity, and
    0.000e+00 FM-8 cross-market bleed in BOTH AdaHedge and ConformalDecisionEValueGovernor."""
    mat_ts = emit_ts + delay_ns
    query_before = mat_ts - 1

    # 1. AdaHedge
    agg_a = CausalAdaHedgeFixedShareAggregator(AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024))
    agg_b = CausalAdaHedgeFixedShareAggregator(AdaHedgeConfig(data_mode=DataMode.MODE_A_PRE2024))
    agg_a.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=emit_ts,
        matured_ts_ns=mat_ts,
        losses=np.zeros(5),
    )
    agg_b.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=emit_ts,
        matured_ts_ns=mat_ts,
        losses=np.array([bad_val, 0.0, 0.0, 0.0, 0.0]),
    )
    wa = agg_a.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=query_before
    )
    wb = agg_b.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=query_before
    )
    assert float(np.max(np.abs(wa - wb))) == 0.0
    with pytest.raises(ValueError):
        agg_b.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=mat_ts)
    assert agg_b.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).n_updates == 0

    # FM-8 isolation across CN_A vs US_EQ
    agg_a.submit_feedback(
        MarketId.CN_A,
        InstrumentType.SINGLE_STOCK_CN,
        emit_ts_ns=emit_ts,
        matured_ts_ns=emit_ts,
        losses=np.array([shock, 0.0, 0.0, 0.0, 0.0]),
    )
    agg_a.drain_matured(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN, emit_ts)
    wa_after = agg_a.get_weights(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=query_before
    )
    assert float(np.max(np.abs(wa_after - wa))) == 0.0

    # 2. ConformalDecisionEValueGovernor
    gov = ConformalDecisionEValueGovernor(ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024))
    gov.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=emit_ts,
        matured_ts_ns=mat_ts,
        decision_loss=bad_val,
        net_return=bad_val,
    )
    d_pre = gov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=query_before,
        killswitch_gross_cap=1.0,
    )
    assert d_pre.n_matured == 0 and d_pre.effective_gross_cap == 1.0
    with pytest.raises(ValueError):
        gov.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=mat_ts,
            killswitch_gross_cap=1.0,
        )
    d_rb = gov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=query_before,
        killswitch_gross_cap=1.0,
    )
    assert d_rb.n_matured == 0 and d_rb.n_pending_immature == 1


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    u64_bad=st.integers(min_value=MAX_VALID_TS_NS + 1, max_value=(1 << 64) - 1),
    bad_fam_num=st.integers(min_value=6, max_value=99),
)
def test_prop_implicit_uint64_clock_and_5family_closure(u64_bad: int, bad_fam_num: int) -> None:
    """Universal property (#1694): ALL uint64 >= 2^62 reject pre-narrowing & ALL F6..F99 reject."""
    with pytest.raises(ValueError):
        validate_timestamp_ns(np.uint64(u64_bad))
    with pytest.raises(ValueError):
        validate_timestamp_array_ns(np.array([u64_bad], dtype=np.uint64))
    with pytest.raises(ValueError):
        infer_canonical_family(f"F{bad_fam_num}_silo")


# ---------------------------------------------------------------------------
# FORMAL-PROVER #1706 CLOSURE: Exact CE-B5-1..5 Witnesses + Bug-to-Property Suites
# ---------------------------------------------------------------------------


def test_formal_prover_counterexamples_ce_b5_1_to_5_exact_witnesses() -> None:
    """Exact witness regressions for all 5 shrunk counterexamples CE-B5-1..CE-B5-5 (#1706)."""
    # CE-B5-1: exact neutrality at z=±1e20, z=±1e300, gross-binding, & ULP-collapsed clusters
    for z_vals, s_tgt, gcap in [
        ([[1e20, -1e20, 0.0, 1.0]], 0.0, 1.0),
        ([[1e300, -1e300, 0.0, 1.0]], 0.0, 1.0),
        ([[1e300, -1e300, 0.0, 1.0]], 0.0, 0.4),
        ([[1e20, 1e20, 1e20, 1e20]], 0.1, 1.0),
        ([[1e20, 1e20, 0.0, 0.1]], -0.3, 1.0),
    ]:
        z = torch.tensor(z_vals, dtype=torch.float64, requires_grad=True)
        lo = torch.full_like(z, -0.25)
        hi = torch.full_like(z, 0.25)
        w = project_box_neutral_gross_exact(
            z, lo, hi, market_neutral=True, target_sum=s_tgt, gross_cap=gcap
        )
        w.sum().backward()
        assert abs(float(w.detach().sum()) - s_tgt) <= 1e-14
        assert float(w.detach().abs().sum()) <= gcap + 1e-14
        assert float(torch.clamp(w.detach() - hi, min=0.0).max()) <= 1e-14
        assert float(torch.clamp(lo - w.detach(), min=0.0).max()) <= 1e-14
        assert z.grad is not None and torch.isfinite(z.grad).all()

    # Exact asymmetric box infeasibility detection (lo_0=0.2 => w_0+w_1=-0.2 needs |w| >= 0.6 > 0.4)
    with pytest.raises(ValueError, match="JOINT_CONSTRAINTS_INFEASIBLE"):
        project_box_neutral_gross_exact(
            torch.tensor([[0.5, -0.5]], dtype=torch.float64),
            torch.tensor([[0.2, -0.5]], dtype=torch.float64),
            torch.tensor([[0.5, 0.5]], dtype=torch.float64),
            market_neutral=True,
            target_sum=-0.2,
            gross_cap=0.4,
            strict_feasibility=True,
        )

    # CE-B5-2: smooth_prox_l1_impact32 overflow-free fwd+bwd at ±1e200 & ±1e300 + full DFL @ ±1e300
    for scale in (1e200, 1e300):
        z_p = torch.tensor([[scale, -scale]], dtype=torch.float64, requires_grad=True)
        wp = torch.zeros_like(z_p)
        out_p = smooth_prox_l1_impact32(z_p, wp, c_l1=0.005, eta_impact32=0.05)
        out_p.sum().backward()
        assert torch.isfinite(out_p).all()
        assert z_p.grad is not None and torch.isfinite(z_p.grad).all()

    dfl = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=True, max_weight=0.25, gross_cap=1.0)
    )
    sc_ext = torch.tensor([[[1e300, -1e300, 0.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    w_tr, _, _, neut_r, box_r, gross_r = dfl.project_trajectory(sc_ext)
    w_tr.sum().backward()
    assert torch.isfinite(w_tr).all()
    assert float(neut_r) <= 1e-14 and float(box_r) <= 1e-14 and float(gross_r) <= 1e-14
    assert sc_ext.grad is not None and torch.isfinite(sc_ext.grad).all()

    # Envelope smooth CVaR finite fwd+bwd at ±1e300
    e_big = torch.tensor([[1e300, -1e300, 0.0, 1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    cv_big = envelope_smooth_cvar_cinf(e_big, p_tail=0.4, tau=1e-3)
    cv_big.sum().backward()
    assert torch.isfinite(cv_big).all()
    assert e_big.grad is not None and torch.isfinite(e_big.grad).all()

    # CE-B5-3: CausalAdaHedgeFixedShareAggregator exact-integer +2^52 shift invariance
    agg_a = CausalAdaHedgeFixedShareAggregator(AdaHedgeConfig(alpha_share=0.0, floor_ratio=0.0))
    agg_b = CausalAdaHedgeFixedShareAggregator(AdaHedgeConfig(alpha_share=0.0, floor_ratio=0.0))
    ts0 = 1_700_000_000_000_000_000
    for step in range(3):
        ts = ts0 + step * 1_000_000_000
        la = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        lb = np.array([float((1 << 52) + k) for k in range(5)], dtype=np.float64)
        agg_a.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts,
            losses=la,
        )
        agg_b.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts,
            losses=lb,
        )
        wa = agg_a.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=ts)
        wb = agg_b.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=ts)
        assert float(np.max(np.abs(wa - wb))) == 0.0
    sa = agg_a.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    sb = agg_b.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sa.delta_sum == sb.delta_sum
    assert sa.realized_regret == sb.realized_regret
    assert float(np.max(np.abs(sa.cum_loss - sb.cum_loss))) == 0.0

    # CE-B5-4: DifferentiableEntropicNashLayer exact +2^50 constant shift invariance + gradcheck
    nash_layer = DifferentiableEntropicNashLayer(tau=0.5)
    A_t = torch.tensor([[1.0, -2.0], [-3.0, 4.0]], dtype=torch.float64)
    A_t_shift = A_t + float(1 << 50)
    out_1 = nash_layer(A_t)
    out_2 = nash_layer(A_t_shift)
    assert float((out_1.row_strategy - out_2.row_strategy).abs().max()) == 0.0
    assert float((out_1.col_strategy - out_2.col_strategy).abs().max()) == 0.0
    assert float(out_2.fixed_point_residual) <= 1e-14
    A_gc = A_t.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda m: (
            nash_layer(m).row_strategy,
            nash_layer(m).col_strategy,
            nash_layer(m).game_value,
        ),
        (A_gc,),
        rtol=1e-4,
        atol=1e-6,
    )

    # CE-B5-5: PDCFRPlusPSROMetaSolver exact scale (1e12, 1e-12) & shift (+2^50) invariance
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(target_nash_conv=1e-6))
    solver_rel = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(target_nash_conv=1e-6, allow_relative_only=True)
    )
    A_np = np.array([[1.0, -2.0], [-3.0, 4.0]], dtype=np.float64)
    sol_base = solver.solve(A_np)
    sol_big = solver_rel.solve(A_np * 1e12)
    sol_tiny = solver.solve(A_np * 1e-12)
    sol_shift = solver.solve(A_np + float(1 << 50))
    sol_const = solver.solve(np.full((3, 3), 42.0, dtype=np.float64))
    assert sol_base.converged and sol_big.converged and sol_tiny.converged
    assert sol_shift.converged and sol_const.converged
    assert sol_big.nash_conv_rel <= 1e-6 and sol_shift.nash_conv_rel <= 1e-6
    assert float(np.max(np.abs(sol_base.row_strategy - sol_shift.row_strategy))) == 0.0
    assert float(np.max(np.abs(sol_base.row_strategy - sol_big.row_strategy))) <= 1e-14
    assert sol_const.game_value == 42.0 and sol_const.nash_conv == 0.0
    verify_nash_conv_certificate(
        A_np + float(1 << 50),
        sol_shift.row_strategy,
        sol_shift.col_strategy,
        declared_nash_conv=sol_shift.nash_conv,
    )
    verify_nash_conv_certificate(
        A_np * 1e12,
        sol_big.row_strategy,
        sol_big.col_strategy,
        max_nash_conv=None,
        max_nash_conv_rel=1e-6,
        declared_nash_conv=sol_big.nash_conv,
    )


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    raw_z=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=5,
    ),
    exp_scale=st.integers(min_value=-8, max_value=295),
    gross_extra=st.floats(min_value=0.0, max_value=0.4, allow_nan=False, allow_infinity=False),
    market_neutral=st.booleans(),
)
def test_prop_ce_b5_1_projection_extreme_scales_and_asymmetric_boxes(
    raw_z: list[float],
    exp_scale: int,
    gross_extra: float,
    market_neutral: bool,
) -> None:
    """Bug-to-Property (#1694, CE-B5-1): exact box+neutral+gross projection across 1e-8..1e295."""
    sc = 10.0 ** float(exp_scale)
    z = torch.tensor([[v * sc for v in raw_z]], dtype=torch.float64, requires_grad=True)
    # Asymmetric box with CN T+1 positive floor, short-only negative cap, and locked holding
    lo = torch.tensor([[0.05, -0.35, -0.40, -0.30, 0.10]], dtype=torch.float64)
    hi = torch.tensor([[0.35, -0.05, 0.40, 0.30, 0.10]], dtype=torch.float64)
    tm = torch.tensor([[True, True, True, True, False]], dtype=torch.bool)
    # Feasible midpoint witness guarantees joint feasibility
    w_mid = torch.tensor([[0.15, -0.15, 0.0, -0.10, 0.10]], dtype=torch.float64)
    tgt = float(w_mid.sum())
    gcap = float(w_mid.abs().sum()) + gross_extra

    w = project_box_neutral_gross_exact(
        z, lo, hi, market_neutral=market_neutral, target_sum=tgt, gross_cap=gcap, tradable_mask=tm
    )
    w.sum().backward()
    assert torch.isfinite(w).all()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert float(torch.clamp(w.detach() - hi, min=0.0).max()) <= 1e-13
    assert float(torch.clamp(lo - w.detach(), min=0.0).max()) <= 1e-13
    assert abs(float(w.detach()[0, 4]) - 0.10) <= 1e-14
    assert float(w.detach().abs().sum()) <= gcap + 1e-12
    if market_neutral:
        assert abs(float(w.detach().sum()) - tgt) <= 1e-12


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    base_d=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    exp_scale=st.integers(min_value=-10, max_value=295),
    c_l1=st.floats(min_value=0.0, max_value=0.2, allow_nan=False, allow_infinity=False),
    eta=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_prop_ce_b5_2_smooth_prox_overflow_free_extreme_scales(
    base_d: float, exp_scale: int, c_l1: float, eta: float
) -> None:
    """Bug-to-Property (#1694, CE-B5-2): smooth_prox_l1_impact32 finite fwd+bwd up to ±1e295."""
    d_val = base_d * (10.0 ** float(exp_scale))
    wp = torch.tensor([[0.0, 0.0]], dtype=torch.float64)
    z = torch.tensor([[d_val, -d_val]], dtype=torch.float64, requires_grad=True)
    out = smooth_prox_l1_impact32(z, wp, c_l1=c_l1, eta_impact32=eta)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert z.grad is not None and torch.isfinite(z.grad).all()
    # Exact odd symmetry & contraction even at extreme scales
    assert abs(float(out.detach()[0, 0]) + float(out.detach()[0, 1])) <= 1e-12 * max(
        abs(d_val), 1.0
    )
    assert abs(float(out.detach()[0, 0])) <= abs(d_val) + 1e-12 * max(abs(d_val), 1.0)


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    int_losses=st.lists(
        st.lists(st.integers(min_value=0, max_value=100), min_size=5, max_size=5),
        min_size=2,
        max_size=5,
    ),
    shift_pow=st.integers(min_value=10, max_value=45),
    alpha_share=st.sampled_from([0.0, 0.05]),
)
def test_prop_ce_b5_3_adahedge_exact_integer_shift_invariance(
    int_losses: list[list[int]], shift_pow: int, alpha_share: float
) -> None:
    """Bug-to-Property (#1694, CE-B5-3): 0.000e+00 AdaHedge/Fixed-Share drift under exact shifts."""
    shift = float(1 << shift_pow)
    cfg = AdaHedgeConfig(alpha_share=alpha_share, floor_ratio=0.0)
    agg_a = CausalAdaHedgeFixedShareAggregator(cfg)
    agg_b = CausalAdaHedgeFixedShareAggregator(cfg)
    ts0 = 1_700_000_000_000_000_000
    for step, row in enumerate(int_losses):
        ts = ts0 + step * 1_000_000_000
        la = np.array([float(v) for v in row], dtype=np.float64)
        lb = np.array([shift + float(v) for v in row], dtype=np.float64)
        agg_a.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts,
            losses=la,
        )
        agg_b.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=ts,
            matured_ts_ns=ts,
            losses=lb,
        )
        wa = agg_a.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=ts)
        wb = agg_b.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=ts)
        assert float(np.max(np.abs(wa - wb))) == 0.0
    sa = agg_a.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    sb = agg_b.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert sa.delta_sum == sb.delta_sum
    assert sa.realized_regret == sb.realized_regret
    assert float(np.max(np.abs(sa.cum_loss - sb.cum_loss))) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    vals=st.lists(st.integers(min_value=-8, max_value=8), min_size=4, max_size=4),
    shift_pow=st.integers(min_value=10, max_value=48),
)
def test_prop_ce_b5_4_entropic_nash_constant_shift_invariance(
    vals: list[int], shift_pow: int
) -> None:
    """Bug-to-Property (#1694, CE-B5-4): exact shift invariance of Entropic Nash layer."""
    layer = DifferentiableEntropicNashLayer(tau=0.5)
    A = torch.tensor(vals, dtype=torch.float64).reshape(2, 2)
    shift = float(1 << shift_pow)
    out_a = layer(A)
    out_b = layer(A + shift)
    assert float((out_a.row_strategy - out_b.row_strategy).abs().max()) == 0.0
    assert float((out_a.col_strategy - out_b.col_strategy).abs().max()) == 0.0
    assert float(out_b.fixed_point_residual) <= 1e-13


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    vals=st.lists(st.integers(min_value=-10, max_value=10), min_size=9, max_size=9),
    scale_exp=st.integers(min_value=-12, max_value=12),
    shift_pow=st.integers(min_value=10, max_value=48),
)
def test_prop_ce_b5_5_pdcfr_plus_scale_and_shift_invariance(
    vals: list[int], scale_exp: int, shift_pow: int
) -> None:
    """Bug-to-Property (#1694, CE-B5-5): PDCFR+ scale (1e-12..1e12) & shift (+2^48) invariance."""
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(target_nash_conv=1e-6, max_iter=2000))
    solver_rel = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(target_nash_conv=1e-6, max_iter=2000, allow_relative_only=True)
    )
    M = np.asarray(vals, dtype=np.float64).reshape(3, 3)
    sc = 10.0 ** float(scale_exp)
    shift = float(1 << shift_pow)
    sol_base = solver.solve(M)
    sol_scaled = (solver_rel if scale_exp > 0 else solver).solve(M * sc)
    sol_shifted = solver.solve(M + shift)
    assert sol_base.converged and sol_scaled.converged and sol_shifted.converged
    assert sol_scaled.nash_conv_rel <= 1e-6 and sol_shifted.nash_conv_rel <= 1e-6
    assert float(np.max(np.abs(sol_base.row_strategy - sol_shifted.row_strategy))) == 0.0
    assert float(np.max(np.abs(sol_base.col_strategy - sol_shifted.col_strategy))) == 0.0
    verify_nash_conv_certificate(
        M * sc,
        sol_scaled.row_strategy,
        sol_scaled.col_strategy,
        max_nash_conv=(None if scale_exp > 0 else 1e-6),
        max_nash_conv_rel=1e-6,
        declared_nash_conv=sol_scaled.nash_conv,
    )
    verify_nash_conv_certificate(
        M + shift,
        sol_shifted.row_strategy,
        sol_shifted.col_strategy,
        max_nash_conv=1e-6,
        max_nash_conv_rel=1e-6,
        declared_nash_conv=sol_shifted.nash_conv,
    )


def test_formal_prover_wave2_ce_b5_6_and_ce_b5_7_exact_witnesses() -> None:
    """Exact shrunk witness regressions for Wave-2 CE-B5-6 & CE-B5-7 (#1720)."""
    # CE-B5-7: Coherent cash-translation axiom sum(dCVaR/dL)==1 under +2^40, +2^48, +2^52
    L0 = torch.tensor([[0.0, 2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    cv0 = envelope_smooth_cvar_cinf(L0, p_tail=0.25, tau=0.01)
    g0 = torch.autograd.grad(cv0.sum(), L0)[0]
    assert abs(float(g0.sum()) - 1.0) <= 1e-13
    for shift_pow in (40, 48, 52):
        sh = float(1 << shift_pow)
        Ls = torch.tensor([[sh, sh + 2.0, sh + 4.0]], dtype=torch.float64, requires_grad=True)
        cvs = envelope_smooth_cvar_cinf(Ls, p_tail=0.25, tau=0.01)
        gs = torch.autograd.grad(cvs.sum(), Ls)[0]
        assert abs(float(gs.sum()) - 1.0) <= 1e-13
        assert float((gs - g0).abs().max()) == 0.0
        assert abs(float(cvs.detach()) - (float(cv0.detach()) + sh)) <= float(np.spacing(sh))

    # Upper-tail & lower-tail extreme outliers keep exact sum(dCVaR/dL)==1 via quantile anchoring
    for L_vals, pt in (
        ([[0.0, 2.0, 4.0, 1e100]], 0.6),
        ([[-1e100, 0.0, 2.0, 4.0]], 0.6),
        ([[0.0, 2.0, 1e300]], 0.6),
        ([[-1e300, 0.0, 2.0]], 0.6),
    ):
        Lo = torch.tensor(L_vals, dtype=torch.float64, requires_grad=True)
        cvo = envelope_smooth_cvar_cinf(Lo, p_tail=pt, tau=0.01)
        go = torch.autograd.grad(cvo.sum(), Lo)[0]
        assert torch.isfinite(cvo).all() and torch.isfinite(go).all()
        assert abs(float(go.sum()) - 1.0) <= 1e-12

    # CE-B5-8 (#1733): extreme-tail p_tail < exp(-40) (1e-20, 1e-100, 1e-250, 1-1e-12)
    for pt in (1e-20, 1e-100, 1e-250, 1.0 - 1e-12):
        Lz = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        cvz = envelope_smooth_cvar_cinf(Lz, p_tail=pt, tau=0.01)
        gz = torch.autograd.grad(cvz.sum(), Lz)[0]
        # Exact analytical value for constant 0: tau * (log((1 - p) / p) + log1p(p / (1 - p)) / p)
        zeta_exact = 0.01 * (math.log1p(-pt) - math.log(pt))
        cvar_exact = zeta_exact + (0.01 * math.log1p(pt / (1.0 - pt))) / pt
        assert abs(float(cvz.detach()) - cvar_exact) <= 1e-11
        assert abs(float(gz.sum()) - 1.0) <= 1e-12

    # CE-B5-6: Multi-scale factor neutralization (col0=1e200, col1=1.0) + collinear/zero/subnormal
    scores = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64, requires_grad=True)
    B_ms = torch.tensor(
        [[[1e200, 1.0], [-1e200, 2.0], [1e200, -1.0], [-1e200, -2.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    out_r1 = differentiable_factor_neutralize_fp64(scores, B_ms, ridge_lambda=1.0)
    gs1, gb1 = torch.autograd.grad(out_r1.pow(2).sum(), (scores, B_ms))
    assert torch.isfinite(out_r1).all() and torch.isfinite(gs1).all() and torch.isfinite(gb1).all()
    assert abs(float(out_r1.detach().mean())) <= 1e-14
    assert abs(float((out_r1.detach() * (B_ms.detach()[:, :, 0] / 1e200)).sum())) <= 1e-13

    out_tiny = differentiable_factor_neutralize_fp64(scores, B_ms, ridge_lambda=1e-12)
    assert torch.isfinite(out_tiny).all()
    assert abs(float((out_tiny.detach() * (B_ms.detach()[:, :, 0] / 1e200)).sum())) <= 1e-13
    assert abs(float((out_tiny.detach() * B_ms.detach()[:, :, 1]).sum())) <= 1e-12

    B_adv = torch.tensor(
        [
            [
                [1e200, 1e200, 0.0, 2.0**-1074, 1.0],
                [-1e200, -1e200, 0.0, -(2.0**-1074), 2.0],
                [1e200, 1e200, 0.0, 2.0**-1074, -1.0],
                [-1e200, -1e200, 0.0, -(2.0**-1074), -2.0],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    out_adv = differentiable_factor_neutralize_fp64(scores, B_adv, ridge_lambda=1e-12)
    gsa, gba = torch.autograd.grad(out_adv.pow(2).sum(), (scores, B_adv))
    assert torch.isfinite(out_adv).all() and torch.isfinite(gsa).all() and torch.isfinite(gba).all()
    assert float((out_adv.detach() - out_tiny.detach()).abs().max()) <= 1e-13


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    int_vals=st.lists(st.integers(min_value=-20, max_value=20), min_size=3, max_size=8),
    shift_pow=st.integers(min_value=10, max_value=48),
    p_tail=st.sampled_from([1e-100, 1e-20, 0.15, 0.25, 0.4, 0.6, 1.0 - 1e-12]),
)
def test_prop_ce_b5_7_smooth_cvar_coherent_cash_translation(
    int_vals: list[int], shift_pow: int, p_tail: float
) -> None:
    """Bug-to-Property (#1694, CE-B5-7/8): coherent cash-translation & sum(dCVaR/dL)==1."""
    sh = float(1 << shift_pow)
    L0 = torch.tensor([[float(v) for v in int_vals]], dtype=torch.float64, requires_grad=True)
    Ls = torch.tensor([[sh + float(v) for v in int_vals]], dtype=torch.float64, requires_grad=True)
    cv0 = envelope_smooth_cvar_cinf(L0, p_tail=p_tail, tau=0.01)
    cvs = envelope_smooth_cvar_cinf(Ls, p_tail=p_tail, tau=0.01)
    g0 = torch.autograd.grad(cv0.sum(), L0)[0]
    gs = torch.autograd.grad(cvs.sum(), Ls)[0]
    assert abs(float(g0.sum()) - 1.0) <= 1e-11
    assert abs(float(gs.sum()) - 1.0) <= 1e-11
    assert float((gs - g0).abs().max()) == 0.0
    assert abs(float(cvs.detach()) - (float(cv0.detach()) + sh)) <= float(np.spacing(sh))


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    s_vals=st.lists(
        st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=5,
    ),
    exp0=st.integers(min_value=-250, max_value=250),
    exp1=st.integers(min_value=-250, max_value=250),
)
def test_prop_ce_b5_6_factor_neutralize_multiscale_columns(
    s_vals: list[float], exp0: int, exp1: int
) -> None:
    """Bug-to-Property (#1694, CE-B5-6): multi-scale column neutralization across 500 decades."""
    s_t = torch.tensor([s_vals], dtype=torch.float64, requires_grad=True)
    c0 = 10.0 ** float(exp0)
    c1 = 10.0 ** float(exp1)
    B_t = torch.tensor(
        [
            [
                [1.0 * c0, 0.5 * c1],
                [-1.0 * c0, 1.0 * c1],
                [0.5 * c0, -0.5 * c1],
                [-0.5 * c0, -1.0 * c1],
                [0.0, 0.0],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    out = differentiable_factor_neutralize_fp64(s_t, B_t, ridge_lambda=1e-12)
    gs, gb = torch.autograd.grad(out.pow(2).sum(), (s_t, B_t))
    assert torch.isfinite(out).all() and torch.isfinite(gs).all() and torch.isfinite(gb).all()
    assert abs(float(out.detach().mean())) <= 1e-13
    # Every active column with ridge shrinkage << 1 is accurately neutralized
    if exp0 >= 0:
        assert abs(float((out.detach() * (B_t.detach()[:, :, 0] / c0)).sum())) <= 1e-11
    if exp1 >= 0:
        assert abs(float((out.detach() * (B_t.detach()[:, :, 1] / c1)).sum())) <= 1e-11


# ---------------------------------------------------------------------------
# ASTRA MAX PASS 1 (B5, #1743) CLOSURE: ALL 35 FINDINGS (7 P0 + 20 P1 + 8 P2)
# ---------------------------------------------------------------------------


def test_astra_pass1_p0_b5_1_to_7_all_blockers_closed() -> None:
    """Exact Astra Max Pass 1 witness suite closing all 7 P0 blockers (P0-B5-1..P0-B5-7)."""
    # --- P0-B5-1: League member registry, F1-F5 enforcement, duplicates, frozen/learner rules ---
    empty_league = SelfPlayLeagueManager(seed=701)
    solver = PDCFRPlusPSROMetaSolver()
    with pytest.raises(ValueError, match="UNREGISTERED_LEAGUE_SNAPSHOT"):
        solver.solve_league_meta_nash(empty_league, snapshot_ids=["F6", "OMNI"])

    league = SelfPlayLeagueManager(seed=702)
    league.register_agent("f5_learn", "F5", lambda obs: np.zeros(1), frozen=False)
    league.register_agent(
        "f1_a",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league.register_agent(
        "f2_b",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league.register_agent("f3_unfrozen", "F3", lambda obs: np.zeros(1), frozen=False)
    with pytest.raises(ValueError, match="DUPLICATE_SNAPSHOT_IDS"):
        solver.solve_league_meta_nash(league, snapshot_ids=["f1_a", "f1_a"])
    with pytest.raises(ValueError, match="UNREGISTERED_LEAGUE_SNAPSHOT"):
        solver.solve_league_meta_nash(league, snapshot_ids=["f1_a", "ghost_agent"])
    with pytest.raises(ValueError, match="LEARNER_SELF_OPPONENT_REJECTED"):
        solver.solve_league_meta_nash(league, learner_id="f5_learn", snapshot_ids=["f5_learn"])
    with pytest.raises(ValueError, match="UNFROZEN_OPPONENT_REJECTED"):
        solver.solve_league_meta_nash(
            league, learner_id="f5_learn", snapshot_ids=["f1_a", "f3_unfrozen"]
        )
    # Valid learner solve automatically selects only frozen opponents != learner_id
    probs_ok, sol_ok = solver.solve_league_meta_nash(league, learner_id="f5_learn")
    assert set(probs_ok.keys()) == {"f1_a", "f2_b"}
    assert sol_ok is not None and sol_ok.converged

    # Spoofed non-canonical F6 family registered directly on internal map is rejected fail-closed!
    bad_snap = copy.copy(league._snapshots["f1_a"])
    object.__setattr__(bad_snap, "family_name", "F6")
    league._snapshots["spoof_f6"] = bad_snap
    with pytest.raises(ValueError, match="canonical family"):
        solver.solve_league_meta_nash(league, snapshot_ids=["f1_a", "spoof_f6"])

    # --- P0-B5-2: Governor NEVER reads/deepcopies immature payloads when draining matured item ---
    class _TrapFutureFloat(float):
        def __deepcopy__(self, memo: Any) -> Any:
            raise AssertionError("FUTURE_PAYLOAD_DEEPCOPIED")

        def __copy__(self) -> Any:
            raise AssertionError("FUTURE_PAYLOAD_COPIED")

    gov_p2 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
    )
    t_mat = TS_2023_06_01
    gov_p2.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_mat - TS_DAY_NS,
        matured_ts_ns=t_mat,
        decision_loss=0.05,
        net_return=0.01,
    )
    gov_p2.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_mat,
        matured_ts_ns=t_mat + 1,
        decision_loss=_TrapFutureFloat(0.2),
        net_return=_TrapFutureFloat(0.05),
    )
    dec_p2 = gov_p2.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t_mat,
        killswitch_gross_cap=0.8,
    )
    assert dec_p2.n_matured == 1 and dec_p2.n_pending_immature == 1

    # --- P0-B5-3: Mode A kill-switch seal, mandatory upstream cap & sealed league snapshot ---
    class _StubKSDecision:
        def __init__(self, ts_ns: int, cap: float) -> None:
            self.decision_ts_ns = ts_ns
            self.gross_exposure_cap = cap

    gov_a = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(data_mode=DataMode.MODE_A_PRE2024)
    )
    with pytest.raises(SealViolationError):
        gov_a.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=SEAL_CUTOFF_TS_NS - 1,
            killswitch_decision=_StubKSDecision(SEAL_CUTOFF_TS_NS, 0.5),
        )
    with pytest.raises(ValueError, match="CAUSALITY_VIOLATION"):
        gov_a.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            killswitch_decision=_StubKSDecision(TS_2023_06_01 + 1, 0.5),
        )
    with pytest.raises(ValueError, match="UPSTREAM_KILLSWITCH_CAP_REQUIRED"):
        gov_a.step(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=TS_2023_06_01)
    # Even when require_upstream_cap=False, omitting cap NEVER reopens a previous 0.0 upstream cap!
    gov_opt = ConformalDecisionEValueGovernor(ConformalEValueConfig(require_upstream_cap=False))
    d0 = gov_opt.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01,
        killswitch_gross_cap=0.0,
    )
    assert d0.effective_gross_cap == 0.0
    d1 = gov_opt.step(
        MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=TS_2023_06_01 + TS_DAY_NS
    )
    assert d1.effective_gross_cap == 0.0

    # Historical Mode A / as_of_ts_ns league solve rejects un-timestamped win_rate & accepts sealed!
    league_clean = SelfPlayLeagueManager(seed=703)
    league_clean.register_agent(
        "f1_a",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    league_clean.register_agent(
        "f2_b",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    solver_mode_a = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(data_mode=DataMode.MODE_A_PRE2024))
    with pytest.raises(ValueError, match="SEALED_PAYOFF_SNAPSHOT_REQUIRED"):
        solver_mode_a.solve_league_meta_nash(league_clean)
    with pytest.raises(SealViolationError):
        LeaguePayoffSnapshot(
            snapshot_ids=("f1_a", "f2_b"),
            win_rates=np.array([[0.5, 0.6], [0.4, 0.5]], dtype=np.float64),
            as_of_ts_ns=SEAL_CUTOFF_TS_NS,
            match_avail_ts_ns=np.array([TS_2023_06_01], dtype=np.int64),
            data_mode=DataMode.MODE_A_PRE2024,
        )
    snap_ok = LeaguePayoffSnapshot(
        snapshot_ids=("f1_a", "f2_b"),
        win_rates=np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64),
        as_of_ts_ns=TS_2023_06_01,
        match_avail_ts_ns=np.array([TS_2023_06_01 - TS_DAY_NS], dtype=np.int64),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    probs_a, sol_a = solver_mode_a.solve_league_meta_nash(
        league_clean, as_of_ts_ns=TS_2023_06_01, payoff_snapshot=snap_ok
    )
    assert sol_a is not None and sol_a.converged and abs(probs_a["f1_a"] - 0.5) <= 1e-12

    # --- P0-B5-4: Skewed zero-mean martingale exactness, domain guard & overlap barrier ---
    # Exact Astra witness: +1/16 w.p. 7/8, -7/16 w.p. 1/8 => E[r] == 0!
    gov_p4_pos = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    gov_p4_neg = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    gov_p4_pos.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.05,
        net_return=1.0 / 16.0,
    )
    gov_p4_neg.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.05,
        net_return=-7.0 / 16.0,
    )
    d_pos1 = gov_p4_pos.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    d_neg1 = gov_p4_neg.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    expected_e_alpha = (7.0 / 8.0) * math.exp(d_pos1.log_m_alpha) + (1.0 / 8.0) * math.exp(
        d_neg1.log_m_alpha
    )
    assert abs(expected_e_alpha - 1.0) <= 1e-15  # Exact martingale!
    # 9 consecutive non-overlapping +1/16 MUST stay far below 5% threshold log(20) ~ 2.996!
    gov_9 = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    for k_i in range(9):
        t_k = TS_2023_06_01 + k_i * TS_DAY_NS
        gov_9.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t_k,
            matured_ts_ns=t_k + TS_DAY_NS,
            decision_loss=0.05,
            net_return=1.0 / 16.0,
        )
        d9 = gov_9.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=t_k + TS_DAY_NS,
            killswitch_gross_cap=1.0,
        )
    assert d9.alpha_promoted is False and math.exp(d9.log_m_alpha) < 2.0
    # Out-of-domain return fails closed (NEVER clipped!)
    gov_oob = ConformalDecisionEValueGovernor(ConformalEValueConfig(e_return_lower_bound=0.5))
    gov_oob.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.1,
        net_return=-0.75,
    )
    with pytest.raises(ValueError, match="RETURN_OUT_OF_EPROCESS_DOMAIN"):
        gov_oob.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
            killswitch_gross_cap=1.0,
        )
    # Overlapping exposure [t0, t2] and [t1, t3] applies e=1.0 to the overlapping outcome
    gov_ov = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    gov_ov.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        decision_loss=0.05,
        net_return=0.20,
    )
    gov_ov.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        matured_ts_ns=TS_2023_06_01 + 3 * TS_DAY_NS,
        decision_loss=0.05,
        net_return=0.20,
    )
    d_ov1 = gov_ov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    d_ov2 = gov_ov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 3 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert d_ov2.log_m_alpha == d_ov1.log_m_alpha  # Overlapping exposure contributed exact e=1.0!

    # --- P0-B5-5: Portfolio-level FM-8 isolation (mixed markets & two instruments in US!) ---
    dfl_fm8 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.5,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
        )
    )
    # Astra witness: 2 US + 2 CN assets; changing CN score MUST cause 0.000e+00 US drift & 0 grad!
    sc_mix1 = torch.tensor([[[0.10, -0.04, 0.00, 0.00]]], dtype=torch.float64, requires_grad=True)
    sc_mix2 = torch.tensor([[[0.10, -0.04, 0.02, -0.08]]], dtype=torch.float64)
    mkts = [MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A]
    insts = [
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_CN,
        InstrumentType.SINGLE_STOCK_CN,
    ]
    w_m1 = dfl_fm8.project_trajectory(sc_mix1, asset_markets=mkts, asset_instruments=insts)[0]
    w_m2 = dfl_fm8.project_trajectory(sc_mix2, asset_markets=mkts, asset_instruments=insts)[0]
    assert float((w_m1[:, :, :2].detach() - w_m2[:, :, :2].detach()).abs().max()) == 0.0
    g_us = torch.autograd.grad(w_m1[0, 0, 0], sc_mix1)[0]
    assert float(g_us[0, 0, 2:].abs().max()) == 0.0  # Exact 0.000e+00 cross-market grad!

    # Two distinct instruments in SAME market (SINGLE_STOCK_US vs INDEX_ETF_US) in OW scheduler!
    ow_fm8 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=True, apply_box_projection=False)
    )
    mu_2i = torch.tensor([[[0.10, -0.05, 0.03, -0.01]]], dtype=torch.float64, requires_grad=True)
    mu_2i_sh = torch.tensor([[[0.10, -0.05, 0.50, -0.40]]], dtype=torch.float64)
    w0_4 = torch.zeros((1, 4), dtype=torch.float64)
    insts_same_mkt = [
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.INDEX_ETF_HEDGE,
        InstrumentType.INDEX_ETF_HEDGE,
    ]
    mkts_same = [MarketId.US_EQ] * 4
    ow1 = ow_fm8(mu_2i, w0_4, asset_markets=mkts_same, asset_instruments=insts_same_mkt).weights
    ow2 = ow_fm8(mu_2i_sh, w0_4, asset_markets=mkts_same, asset_instruments=insts_same_mkt).weights
    assert float((ow1[:, :, :2].detach() - ow2[:, :, :2].detach()).abs().max()) == 0.0
    g_ow_us = torch.autograd.grad(ow1[0, 0, 0], mu_2i)[0]
    assert float(g_ow_us[0, 0, 2:].abs().max()) == 0.0

    # --- P0-B5-6: OW vol_raw==0 bilateral hold, LIMIT_UP conflict rejection & hold_lawful ---
    ow_p6 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            enforce_neutrality=False, max_weight=0.25, gross_cap=1.0, apply_box_projection=True
        )
    )
    # Astra witness 1: vol_raw=[0] WITHOUT tradability_bits MUST hold w0=0.1 (trade == 0.0)!
    out_vol0 = ow_p6(
        torch.zeros((1, 1, 1), dtype=torch.float64),
        torch.tensor([[0.1]], dtype=torch.float64),
        sigma=torch.ones((1, 1, 1), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
        vol_raw=np.array([0.0], dtype=np.float64),
    )
    assert abs(float(out_vol0.weights[0, 0, 0].detach()) - 0.1) <= 1e-14
    assert abs(float(out_vol0.trades[0, 0, 0].detach())) <= 1e-14

    # Astra witness 2: w0=-0.40, max_weight=0.25, LIMIT_UP -> conflict fails closed (NEVER buys!)
    with pytest.raises(ValueError, match="HARD_EXECUTION_CONFLICT"):
        ow_p6(
            torch.tensor([[[0.5]]], dtype=torch.float64),
            torch.tensor([[-0.40]], dtype=torch.float64),
            tradability_bits=np.array([int(TradabilityBit.LIMIT_UP)], dtype=np.uint32),
        )
    # With conflict_policy="hold_lawful", holds strictly at w0=-0.40 (zero prohibited buy!)
    ow_hold = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            enforce_neutrality=False,
            max_weight=0.25,
            gross_cap=1.0,
            apply_box_projection=True,
            conflict_policy="hold_lawful",
        )
    )
    out_hold = ow_hold(
        torch.tensor([[[0.5]]], dtype=torch.float64),
        torch.tensor([[-0.40]], dtype=torch.float64),
        tradability_bits=np.array([int(TradabilityBit.LIMIT_UP)], dtype=np.uint32),
    )
    assert abs(float(out_hold.weights[0, 0, 0].detach()) - (-0.40)) <= 1e-14
    assert float(out_hold.trades[0, 0, 0].detach()) <= 1e-14

    # Hard execution inputs rejected when apply_box_projection=False!
    ow_noproj = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(apply_box_projection=False)
    )
    with pytest.raises(ValueError, match="HARD_EXECUTION_UNENFORCED"):
        ow_noproj(
            torch.zeros((1, 1, 1), dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            vol_raw=np.array([0.0]),
        )

    # --- P0-B5-7: Capacity bridge blocks BLOCKED_MICRO_ILLIQUID (0.0!) end-to-end into OW ---
    router = CapacityAwareLiquidityRouter(allow_micro_illiquid=False)
    cands_p7 = [
        CapacityCandidateAsset(
            asset_uid=201,
            symbol="MICRO_BLOCKED",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            p_mid_primary=10.0,
            r_hat_cons_long=0.05,
            r_hat_cons_short=-0.05,
            adv_21d_nominal=1_000_000.0,  # $1M < $5M micro threshold -> BLOCKED_MICRO_ILLIQUID!
            sigma_daily=0.02,
            adv_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            stock_borrow_rate_annual=0.005,
        ),
        CapacityCandidateAsset(
            asset_uid=202,
            symbol="ELIGIBLE_MID",
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            p_mid_primary=50.0,
            r_hat_cons_long=0.03,
            r_hat_cons_short=-0.03,
            adv_21d_nominal=20_000_000.0,
            sigma_daily=0.02,
            adv_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            cpi_as_of=310.0,
            cpi_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
            stock_borrow_rate_annual=0.005,
        ),
    ]
    rr_p7 = router.route_capital(
        cands_p7, target_aum_base=1_000_000.0, portfolio_decision_ts_ns=TS_2023_06_01
    )
    assert rr_p7.assessments[0].status == "BLOCKED_MICRO_ILLIQUID"
    assert rr_p7.assessments[0].q_max > 0.0  # Physical ceiling is positive ($50k)...
    bounds_p7 = extract_capacity_bridge_bounds(rr_p7, [201, 202])
    assert isinstance(bounds_p7, CapacityBridgeBounds)
    assert bounds_p7.authorized_max_weights[0] == 0.0  # ...yet authorized cap is STRICTLY 0.0!
    assert bounds_p7.physical_q_max_weights[0] > 0.0  # Physical ceiling exposed on distinct field!
    assert bounds_p7.authorized_max_weights[1] > 0.0
    assert extract_capacity_weight_caps(rr_p7, [201, 202])[0] == 0.0

    # End-to-end router -> OW enforces 0.0 weight on blocked micro asset & directional side!
    ow_cap = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, max_weight=0.5, gross_cap=1.0)
    )
    out_cap = ow_cap(
        torch.tensor([[[0.5, 0.5]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        capacity_bounds=bounds_p7,
    )
    assert abs(float(out_cap.weights[0, 0, 0].detach())) == 0.0
    assert 0.0 <= float(out_cap.weights[0, 0, 1].detach()) <= bounds_p7.upper_weights[1] + 1e-12


def test_astra_pass1_p1_b5_1_to_19_all_majors_closed() -> None:
    """Exact Astra Max Pass 1 witness suite closing all production P1 findings (P1-B5-1..19)."""
    # --- P1-B5-1: Step-0 exact identity with supplied baseline + live step-0/step-1 grads ---
    b4 = DifferentiableDFLPortfolioLayer()
    dfl_wrap = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(prox_l1_inertia=0.0, prox_impact32_inertia=0.0, seed=801),
        base_dfl=b4,
    )
    sc_b4 = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64)
    w_b4_ref = b4.project_weights(sc_b4, prev_weights=torch.zeros((1, 2), dtype=torch.float64))[0]
    w_b5_s0 = dfl_wrap.project_trajectory(
        sc_b4, prev_weights=torch.zeros((1, 2), dtype=torch.float64)
    )[0]
    assert float((w_b5_s0.detach() - w_b4_ref.detach()).abs().max()) == 0.0
    (w_b5_s0 * torch.tensor([[[1.0, -1.0]]], dtype=torch.float64)).sum().backward()
    assert dfl_wrap.base_blend_out.weight.grad is not None
    assert float(dfl_wrap.base_blend_out.weight.grad.abs().max()) > 1e-6

    ow_b1 = DifferentiableMultiHorizonOWScheduler(MultiHorizonOWConfig(seed=802))
    bw_ref = torch.tensor([[[0.05, -0.05]]], dtype=torch.float64)
    out_ow_b1 = ow_b1(
        torch.tensor([[[0.2, -0.1]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        baseline_weights=bw_ref,
    )
    assert float((out_ow_b1.weights.detach() - bw_ref).abs().max()) == 0.0
    (out_ow_b1.weights * torch.tensor([[[1.0, -1.0]]], dtype=torch.float64)).sum().backward()
    assert ow_b1.base_gate_out.weight.grad is not None
    assert float(ow_b1.base_gate_out.weight.grad.abs().max()) > 1e-6

    en_b1 = DifferentiableEntropicNashLayer(tau=0.5, seed=803)
    b_row_1 = torch.tensor([0.7, 0.3], dtype=torch.float64)
    b_col_1 = torch.tensor([0.2, 0.8], dtype=torch.float64)
    out_en_b1 = en_b1(
        torch.tensor([[1.0, -1.0], [-1.0, 2.0]], dtype=torch.float64),
        baseline_row=b_row_1,
        baseline_col=b_col_1,
    )
    assert float((out_en_b1.row_strategy.detach() - b_row_1).abs().max()) == 0.0
    assert float((out_en_b1.col_strategy.detach() - b_col_1).abs().max()) == 0.0
    (out_en_b1.row_strategy * torch.tensor([1.0, -1.0], dtype=torch.float64)).sum().backward()
    assert en_b1.base_gate_out.weight.grad is not None
    assert float(en_b1.base_gate_out.weight.grad.abs().max()) > 1e-6

    # --- P1-B5-2: Native FP32 off-switch on Fusion, DFL project_trajectory & StressScreener ---
    bridge_off = AdaHedgeFusionBridge(enabled=False)
    s32 = torch.tensor([[7.0, -3.0]], dtype=torch.float32)
    w32 = torch.tensor([0.3, 0.7], dtype=torch.float32)
    native_fp32 = (s32 * w32).sum(dim=-1)
    fused_off = bridge_off(s32, w32).fused_score
    assert fused_off.dtype == torch.float32
    assert float(fused_off[0]) == float(native_fp32[0])  # Exact 0-ULP FP32: 2.384185791015625e-7!

    dfl_off = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(enabled=False))
    pw_off = torch.tensor([[0.05, -0.05]], dtype=torch.float64)
    w_off = dfl_off.project_trajectory(
        torch.tensor([[[0.9, -0.9]]], dtype=torch.float64), prev_weights=pw_off
    )[0]
    assert float((w_off - pw_off.unsqueeze(1)).abs().max()) == 0.0

    scr_off = SmoothPreTradeStressScreener(enabled=False)
    scr_out_off = scr_off(
        torch.tensor([[0.2, -0.2]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        torch.tensor([[0.1, -0.1]], dtype=torch.float64),
        torch.full((1, 2), 0.02, dtype=torch.float64),
        torch.full((1, 2), 1e7, dtype=torch.float64),
    )
    assert float(scr_out_off.expected_stress_cvar.abs().max()) == 0.0
    assert float((scr_out_off.stress_pass_score - 1.0).abs().max()) == 0.0

    # --- P1-B5-3: Isolated CPU RNG state (zero CPU RNG mutation across init & PFYL) ---
    rng_before = torch.get_rng_state()
    dfl_pfyl = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(pfyl_weight=0.1, pfyl_num_samples=4, seed=804)
    )
    _ = dfl_pfyl(
        torch.tensor([[[0.1, -0.1, 0.05]]], dtype=torch.float64),
        torch.tensor([[[0.01, -0.01, 0.005]]], dtype=torch.float64),
    )
    assert torch.equal(torch.get_rng_state(), rng_before)

    # --- P1-B5-4 & P1-B5-5: 20-atom ruin SRM==1.0, positive-wealth Kelly, safe norm & abstain ---
    sk = DistributionalSpectralKellyHead(SpectralKellyConfig(hidden_dim=8, seed=805))
    q_ruin = _make_monotonic_19q(1, 1, seed=806)
    out_ruin = sk(
        q_ruin,
        torch.zeros((1, 1), dtype=torch.float64),
        p_ruin=torch.ones((1, 1), dtype=torch.float64),
        ruin_recovery_factor=torch.zeros((1, 1), dtype=torch.float64),
    )
    assert abs(float(out_ruin.spectral_risk[0, 0].detach()) - 1.0) <= 1e-14
    assert abs(float(out_ruin.expected_return[0, 0].detach()) - (-1.0)) <= 1e-14
    f_ruin = float(out_ruin.f_kelly[0, 0].detach())
    assert f_ruin <= 0.0 and (1.0 + f_ruin * (-1.0)) > 0.0

    # Astra bankrupting-Kelly witness: q[j]=log1p(0.1)+(j-9)*1e-5, p_ruin=0.001, rec=0 -> f < 1.0!
    q_bk = torch.tensor(
        [[[math.log1p(0.1) + (j - 9) * 1e-5 for j in range(19)]]], dtype=torch.float64
    )
    out_bk = sk(
        q_bk,
        torch.zeros((1, 1), dtype=torch.float64),
        p_ruin=torch.tensor([[0.001]], dtype=torch.float64),
        ruin_recovery_factor=torch.zeros((1, 1), dtype=torch.float64),
    )
    f_bk = float(out_bk.f_kelly[0, 0].detach())
    assert 0.0 <= f_bk < 1.0  # Strictly inside positive-wealth domain (1 + f * (-1) > 0)!

    # P1-B5-5: va=1e200 with c_va=0 -> finite sigma_epi (no 0*inf!); large gamma=200 normalized!
    sk_big_g = DistributionalSpectralKellyHead(
        SpectralKellyConfig(init_gamma_spectral=200.0, c_va=0.0, hidden_dim=8, seed=807)
    )
    phi_big, _ = sk_big_g.spectral_density_fp64()
    assert torch.isfinite(phi_big).all()
    out_va = sk_big_g(
        q_ruin,
        torch.zeros((1, 1), dtype=torch.float64),
        va_width=torch.tensor([[1e200]], dtype=torch.float64),
    )
    assert torch.isfinite(out_va.epistemic_std).all() and torch.isfinite(out_va.f_kelly).all()

    # P1-B5-5: p_abstain=1 gates the ENTIRE residual even with trained out_proj & huge JEPA tail!
    with torch.no_grad():
        sk.out_proj.weight.fill_(1.0)
    out_abs = sk(
        q_ruin,
        torch.tensor([[0.42]], dtype=torch.float64),
        p_abstain=torch.ones((1, 1), dtype=torch.float64),
        jepa_tail_shape=torch.tensor([[[4.0, 0.0, 0.0, 0.0]]], dtype=torch.float64),
    )
    assert float((out_abs.score_out.detach() - 0.42).abs().max()) == 0.0

    # --- P1-B5-6 & P1-B5-7: Emission-time delayed AdaHedge regret == 2.0, tiny/extreme gaps ---
    agg_del = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(member_names=("F1", "F2"), alpha_share=0.0, floor_ratio=0.0)
    )
    t_a = TS_2023_06_01
    # Issue TWO overlapping predictions before either matures (both emitted at (.5, .5)!)
    agg_del.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_a,
        matured_ts_ns=t_a + 10,
        losses=np.array([0.0, 2.0]),
    )
    agg_del.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_a + 5,
        matured_ts_ns=t_a + 20,
        losses=np.array([0.0, 2.0]),
    )
    agg_del.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_a + 20)
    snap_del = agg_del.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert abs(snap_del.realized_regret - 2.0) <= 1e-12  # Exact 2.0 (NOT 1.4!)

    # Tiny spread (0, 1e-17), w=(.8, .2), eta=log(2) -> exact gap ~ 5.545e-36!
    from mars_titan.v15.tier_b.sota_decision_models import _adahedge_mixability_gap_fp64

    h_tiny, gap_tiny = _adahedge_mixability_gap_fp64(
        np.array([0.8, 0.2]), np.array([0.0, 1e-17]), math.log(2.0), scale_factor=1.0
    )
    expected_tiny = 0.5 * math.log(2.0) * 0.8 * 0.2 * (1e-17**2)
    assert abs(gap_tiny - expected_tiny) / expected_tiny <= 1e-6
    assert abs(h_tiny - 0.2e-17) <= 1e-32

    # Extreme spread (-1e308, +1e308) -> finite gap 1e308, finite weights!
    agg_ext = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(member_names=("F1", "F2"), alpha_share=0.0, floor_ratio=0.0)
    )
    agg_ext.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_a,
        matured_ts_ns=t_a,
        losses=np.array([-1e308, 1e308]),
    )
    w_ext = agg_ext.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_a)
    assert bool(np.all(np.isfinite(w_ext))) and abs(float(np.sum(w_ext)) - 1.0) <= 1e-12
    snap_ext = agg_ext.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert math.isfinite(snap_ext.delta_sum) and abs(snap_ext.delta_sum - 1e308) <= 1e295

    # --- P1-B5-8: Rank-deficient constant 1e10 & B=1e200 ridge neutralization ---
    sc_n = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    for b_val in (1e10, 1e200):
        B_const = torch.full((1, 4, 1), b_val, dtype=torch.float64, requires_grad=True)
        out_n = differentiable_factor_neutralize_fp64(sc_n, B_const, ridge_lambda=1.0)
        g_sn, g_bn = torch.autograd.grad(out_n.pow(2).sum(), (sc_n, B_const))
        expected_dm = sc_n.detach() - sc_n.detach().mean(dim=-1, keepdim=True)
        assert float((out_n.detach() - expected_dm).abs().max()) <= 1e-13
        assert torch.isfinite(g_sn).all() and torch.isfinite(g_bn).all()

    # --- P1-B5-9: Mask immunity on inactive padding (NaN ignored & 0.0 masked vol grad!) ---
    dfl_m9 = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(market_neutral=True))
    sc_pad = torch.tensor([[[0.2, -0.2, float("nan")]]], dtype=torch.float64)
    act_mask = torch.tensor([[[True, True, False]]], dtype=torch.bool)
    w_pad = dfl_m9.project_trajectory(sc_pad, active_asset_mask=act_mask)[0]
    assert torch.isfinite(w_pad).all() and float(w_pad[0, 0, 2].detach()) == 0.0

    scr_m9 = SmoothPreTradeStressScreener()
    vol_m9 = torch.tensor([[0.02, 0.02, 0.05]], dtype=torch.float64, requires_grad=True)
    out_scr = scr_m9(
        torch.tensor([[0.1, -0.1, 0.0]], dtype=torch.float64),
        torch.zeros((1, 3), dtype=torch.float64),
        torch.tensor([[0.1, -0.1, 0.0]], dtype=torch.float64),
        vol_m9,
        torch.full((1, 3), 1e7, dtype=torch.float64),
        asset_mask=torch.tensor([[True, True, False]], dtype=torch.bool),
    )
    g_vol = torch.autograd.grad(out_scr.scenario_pnls.sum(), vol_m9)[0]
    assert float(g_vol[0, 2]) == 0.0  # Exact 0.0 masked vol gradient!

    # --- P1-B5-10: Binding one-sided box derivative (1, -1) + (1e308, 1e308) finite (0, 0) ---
    u_cap = torch.tensor([[0.1, 0.5]], dtype=torch.float64, requires_grad=True)
    w_bind = project_box_neutral_gross_exact(
        torch.tensor([[0.5, 0.0]], dtype=torch.float64),
        torch.tensor([[-0.5, -0.5]], dtype=torch.float64),
        u_cap,
        market_neutral=True,
        target_sum=0.0,
        gross_cap=1.0,
    )
    assert abs(float(w_bind[0, 0].detach()) - 0.1) <= 1e-14
    assert abs(float(w_bind[0, 1].detach()) - (-0.1)) <= 1e-14
    dw0_du = torch.autograd.grad(w_bind[0, 0], u_cap, retain_graph=True)[0]
    dw1_du = torch.autograd.grad(w_bind[0, 1], u_cap)[0]
    assert abs(float(dw0_du[0, 0]) - 1.0) <= 1e-13
    assert abs(float(dw1_du[0, 0]) - (-1.0)) <= 1e-13

    z_308 = torch.tensor([[1e308, 1e308]], dtype=torch.float64, requires_grad=True)
    w_308 = project_box_neutral_gross_exact(
        z_308,
        torch.tensor([[-1.0, -1.0]], dtype=torch.float64),
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        market_neutral=True,
        target_sum=0.0,
        gross_cap=2.0,
    )
    w_308.sum().backward()
    assert torch.isfinite(w_308).all() and float(w_308.detach().abs().max()) <= 1e-14
    assert z_308.grad is not None and torch.isfinite(z_308.grad).all()

    # --- P1-B5-11: Smooth CVaR shifted-tie exact sum(grad) == 1.0 at 1e200 ---
    L_tie = torch.full((1, 4), 1e200, dtype=torch.float64, requires_grad=True)
    cv_tie = envelope_smooth_cvar_cinf(L_tie, p_tail=0.05, tau=0.001)
    g_tie = torch.autograd.grad(cv_tie.sum(), L_tie)[0]
    assert abs(float(g_tie.sum()) - 1.0) <= 1e-12  # Exact 1.0 (NOT 10.0!)

    # --- P1-B5-12 & P1-B5-20: PFYL uses ACTUAL per-step w_shifted (NOT stale initial w0!) ---
    dfl_p12 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=False,
            max_weight=0.5,
            gross_cap=0.2,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            pfyl_weight=1.0,
            pfyl_num_samples=2,
            pfyl_sigma=1e-6,
            seed=812,
        )
    )
    # t=0 tradable buys asset 0 (~0.1); t=1 asset 0 halted -> w[1, 0] locks at w[0, 0] and
    # consumes half of gross_cap=0.2, directly binding free asset 1 (score=0.5, r=0.05)!
    sc_12 = torch.tensor([[[0.1, 0.0], [-0.5, 0.5]]], dtype=torch.float64)
    r_12 = torch.tensor([[[0.01, 0.0], [0.01, 0.05]]], dtype=torch.float64)
    tm_12 = torch.tensor([[[True, True], [False, True]]], dtype=torch.bool)
    out_12 = dfl_p12(
        sc_12, r_12, tradable_mask=tm_12, prev_weights=torch.zeros((1, 2), dtype=torch.float64)
    )
    w0_bought = float(out_12.weights[0, 0, 0].detach())
    assert abs(float(out_12.weights[0, 1, 0].detach()) - w0_bought) <= 1e-14
    assert w0_bought > 0.05

    # P3-P1-1: INDEPENDENT closed-form PFYL value & VJP oracle (ZERO call to _compute_pfyl_loss!)
    # Behind the unchanged public dfl_p12.forward() call, solve each 2-asset box-neutral-gross
    # quadratic subproblem max_{w in C} <u, w> - 0.5*rho*||w||^2 analytically!
    def _indep_solve_2asset_neutral(
        u_vec: np.ndarray,
        tm_vec: np.ndarray,
        w_prev_vec: np.ndarray,
        *,
        rho_v: float,
        max_w: float,
        g_cap: float,
    ) -> np.ndarray:
        # Maximize u^T w - 0.5*rho*||w||^2 s.t. w0 + w1 == 0, |w0|+|w1| <= g_cap, |wi| <= max_w,
        # and w_i == w_prev_i whenever tm_i is False.
        if tm_vec[0] and tm_vec[1]:
            # w = [a, -a], objective = (u0 - u1)*a - rho*a^2 -> a* = clip((u0-u1)/(2*rho), ±cap)
            cap_a = min(max_w, 0.5 * g_cap)
            a_star = float(np.clip((u_vec[0] - u_vec[1]) / (2.0 * rho_v), -cap_a, cap_a))
            return np.array([a_star, -a_star], dtype=np.float64)
        if (not tm_vec[0]) and tm_vec[1]:
            # w0 locked at w_prev[0], neutrality forces w1 = -w0 (feasible within max_w/g_cap)
            return np.array([w_prev_vec[0], -w_prev_vec[0]], dtype=np.float64)
        if tm_vec[0] and (not tm_vec[1]):
            return np.array([-w_prev_vec[1], w_prev_vec[1]], dtype=np.float64)
        return np.array([w_prev_vec[0], w_prev_vec[1]], dtype=np.float64)

    def _indep_pfyl_value_and_grad(
        scores_np: np.ndarray,
        ret_np: np.ndarray,
        tm_np: np.ndarray,
        w_shifted_np: np.ndarray,
        cfg_dfl: ProximalDFLConfig,
    ) -> tuple[float, np.ndarray]:
        seed_pfyl = stable_partition_seed(
            cfg_dfl.seed,
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            salt="PFYL_PERTURBATIONS",
        )
        gen_indep = torch.Generator(device="cpu").manual_seed(seed_pfyl)
        eps_np = torch.randn(
            (cfg_dfl.pfyl_num_samples, 1, 2, 2), generator=gen_indep, dtype=torch.float64
        ).numpy()
        rho_v = float(cfg_dfl.pfyl_rho)
        sig_v = float(cfg_dfl.pfyl_sigma)
        loss_steps: list[float] = []
        grad_s = np.zeros_like(scores_np)
        for t_i in range(2):
            tm_t = tm_np[0, t_i]
            wp_t = w_shifted_np[0, t_i]
            s_t = np.where(tm_t, scores_np[0, t_i], 0.0)
            r_t = np.where(tm_t, ret_np[0, t_i], 0.0)
            w_star = _indep_solve_2asset_neutral(
                r_t, tm_t, wp_t, rho_v=rho_v, max_w=cfg_dfl.max_weight, g_cap=cfg_dfl.gross_cap
            )
            f_sig_acc = 0.0
            w_eps_acc = np.zeros(2, dtype=np.float64)
            for m_i in range(cfg_dfl.pfyl_num_samples):
                s_pert = np.where(tm_t, s_t + sig_v * eps_np[m_i, 0, t_i], 0.0)
                w_m = _indep_solve_2asset_neutral(
                    s_pert,
                    tm_t,
                    wp_t,
                    rho_v=rho_v,
                    max_w=cfg_dfl.max_weight,
                    g_cap=cfg_dfl.gross_cap,
                )
                f_sig_acc += float(np.dot(s_pert, w_m) - 0.5 * rho_v * np.dot(w_m, w_m))
                w_eps_acc += w_m
            f_sig = f_sig_acc / float(cfg_dfl.pfyl_num_samples)
            w_eps_mean = w_eps_acc / float(cfg_dfl.pfyl_num_samples)
            fy_t = f_sig - float(np.dot(s_t, w_star)) + 0.5 * rho_v * float(np.dot(w_star, w_star))
            loss_steps.append(fy_t)
            # Exact Berthet et al. (2020) gradient dFY/ds = E[w(s + sigma*eps)] - w*(r)
            grad_s[0, t_i] = np.where(tm_t, (w_eps_mean - w_star) / 2.0, 0.0)
        return float(np.mean(loss_steps)), grad_s

    dfl_p12_pub = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.5,
            gross_cap=1.0,
            pfyl_weight=1.0,
            pfyl_num_samples=8,
            sharpe_weight=0.0,
            cvar_weight=0.0,
            turnover_weight=0.0,
            score_l2_anchor=0.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            seed=712,
        )
    )
    sc_12_pub = sc_12.clone().detach().requires_grad_(True)
    out_12_pub = dfl_p12_pub(
        sc_12_pub,
        r_12,
        tradable_mask=tm_12,
        prev_weights=torch.zeros((1, 2), dtype=torch.float64),
    )
    g_pub_pfyl = torch.autograd.grad(out_12_pub.pfyl_loss, sc_12_pub)[0]
    w_shifted_ref_np = np.concatenate(
        [np.zeros((1, 1, 2), dtype=np.float64), out_12_pub.weights.detach().numpy()[:, :-1, :]],
        axis=1,
    )
    oracle_val, oracle_grad = _indep_pfyl_value_and_grad(
        sc_12.numpy(), r_12.numpy(), tm_12.numpy(), w_shifted_ref_np, dfl_p12_pub.config
    )
    stale_val, stale_grad = _indep_pfyl_value_and_grad(
        sc_12.numpy(),
        r_12.numpy(),
        tm_12.numpy(),
        np.zeros((1, 2, 2), dtype=np.float64),
        dfl_p12_pub.config,
    )
    assert abs(float(out_12_pub.pfyl_loss.detach()) - oracle_val) <= 1e-13
    assert float(np.max(np.abs(g_pub_pfyl.numpy() - oracle_grad))) <= 1e-13
    assert (
        abs(oracle_val - stale_val) > 1e-4 or float(np.max(np.abs(oracle_grad - stale_grad))) > 1e-4
    )

    # --- P1-B5-13: Individual PD/PSD & symmetry admissibility guards on OW inputs ---
    ow_13 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, apply_box_projection=False)
    )
    mu_2 = torch.tensor([[[0.1, 0.1]]], dtype=torch.float64)
    w0_2 = torch.zeros((1, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="positive semidefinite"):
        ow_13(
            mu_2,
            w0_2,
            sigma=torch.eye(2, dtype=torch.float64),
            sigma_is_full=True,
            cross_impact=torch.diag(torch.tensor([-0.5, 0.5], dtype=torch.float64)),
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
    with pytest.raises(ValueError, match="strictly positive definite"):
        ow_13(
            mu_2,
            w0_2,
            sigma=torch.diag(torch.tensor([0.0, 1.0], dtype=torch.float64)),
            sigma_is_full=True,
            gamma_temp=1.0,
        )
    with pytest.raises(ValueError, match="symmetric"):
        ow_13(
            mu_2,
            w0_2,
            sigma=torch.tensor([[1.0, 0.5], [0.0, 1.0]], dtype=torch.float64),
            sigma_is_full=True,
        )

    # --- P1-B5-14: Coupled+factor == 0.04, Woodbury lam_r==0 neutrality, 3-D H==N dispatch ---
    ow_14 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=False, ridge_eps=0.0, apply_box_projection=False
        )
    )
    out_cf = ow_14(
        torch.tensor([[[0.12, 0.0]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
        sigma_is_full=False,
        cross_impact=torch.eye(2, dtype=torch.float64),
        factor_B=torch.tensor([[[1.0], [0.0]]], dtype=torch.float64),
        factor_F=torch.tensor([[[1.0]]], dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_cf.weights[0, 0, 0].detach()) - 0.04) <= 1e-14  # Exact 0.04 (NOT 0.06!)

    ow_lam0 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=0.0, enforce_neutrality=True, ridge_eps=0.0, apply_box_projection=False
        )
    )
    out_lam0 = ow_lam0(
        torch.tensor([[[0.1]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        factor_B=torch.tensor([[[1.0]]], dtype=torch.float64),
        factor_F=torch.tensor([[[1.0]]], dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=1.0,
    )
    assert abs(float(out_lam0.weights[0, 0, 0].detach())) <= 1e-14  # Exact 0.0 (NOT 0.1!)

    # 3-D [B, N, N] with H == N: honors sigma_is_full=True and rejects ambiguous sigma_is_full=None
    mu_hn = torch.tensor([[[0.1, 0.2], [0.1, 0.2]]], dtype=torch.float64)
    sig_bnn = torch.tensor([[[2.0, 0.5], [0.5, 2.0]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="Ambiguous 3-D sigma"):
        ow_14(mu_hn, torch.zeros((1, 2), dtype=torch.float64), sigma=sig_bnn)
    out_bnn = ow_14(
        mu_hn, torch.zeros((1, 2), dtype=torch.float64), sigma=sig_bnn, sigma_is_full=True
    )
    assert torch.isfinite(out_bnn.weights).all()
    with pytest.raises(ValueError, match="factor_B and factor_F"):
        ow_14(
            mu_2,
            w0_2,
            factor_B=torch.tensor([[[1.0], [0.0]]], dtype=torch.float64),
        )

    # --- P1-B5-15: Hessian-metric constrained OW QP witness -> exact (0.2, 0.15), obj -0.1825 ---
    ow_15 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            max_weight=0.2,
            gross_cap=1.0,
            ridge_eps=0.0,
            apply_box_projection=True,
        )
    )
    out_15 = ow_15(
        torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.tensor([[2.0, 1.0], [1.0, 2.0]], dtype=torch.float64),
        sigma_is_full=True,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_15.weights[0, 0, 0].detach()) - 0.20) <= 1e-13
    assert abs(float(out_15.weights[0, 0, 1].detach()) - 0.15) <= 1e-13
    assert abs(float(out_15.expected_objective[0].detach()) - (-0.1825)) <= 1e-13
    assert float(out_15.kkt_stationarity_residual) <= 1e-12

    # --- P1-B5-16: Subnormal scales (2**-1074), level=1e-320, negative deg_throttle_beta ---
    with pytest.raises(ValueError, match="deg_throttle_beta"):
        ConformalEValueConfig(deg_throttle_beta=-1e5)
    gov_16 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            alpha_promo_level=1e-320,
            deg_alarm_level=1e-320,
            e_return_scale=2.0**-1074,
            e_return_lower_bound=2.0**-1074,
            e_return_upper_bound=2.0**-1074,
        )
    )
    assert abs(gov_16._log_promo_thr - (-math.log(1e-320))) <= 1e-12
    assert math.isfinite(gov_16._log_promo_thr)
    gov_16.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.0,
        net_return=0.0,
    )
    d_16 = gov_16.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert d_16.log_m_alpha == 0.0 and d_16.log_m_deg == 0.0

    # --- P1-B5-17: Signed sleeve weights Euler-CVaR (ES==0, rc==(.01,-.01)) & reconciliation ---
    gov_17 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(sleeve_names=("F1", "F2"), cvar_min_obs=2, cvar_p_tail=0.5)
    )
    for k_i in range(2):
        tk = TS_2023_06_01 + k_i * TS_DAY_NS
        gov_17.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=tk,
            matured_ts_ns=tk + TS_DAY_NS,
            decision_loss=0.0,
            net_return=0.0,
            sleeve_returns=np.array([-0.02, -0.02]),
            sleeve_weights=np.array([0.5, -0.5]),
        )
    d_17 = gov_17.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert d_17.euler_cvar_ready is True
    assert d_17.euler_es is not None and abs(d_17.euler_es) <= 1e-15
    assert d_17.euler_rc is not None
    assert float(np.max(np.abs(d_17.euler_rc - np.array([0.01, -0.01])))) <= 1e-15

    # Mismatched sleeve P&L vs net_return rejected fail-closed!
    gov_17b = ConformalDecisionEValueGovernor(ConformalEValueConfig(sleeve_names=("F1", "F2")))
    gov_17b.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.0,
        net_return=0.10,
        sleeve_returns=np.array([-0.02, -0.02]),
        sleeve_weights=np.array([0.5, -0.5]),
    )
    with pytest.raises(ValueError, match="SLEEVE_PNL_RECONCILIATION_MISMATCH"):
        gov_17b.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
            killswitch_gross_cap=1.0,
        )

    # --- P1-B5-18: PDCFR+ 2^45 witness, tied 5x2 game, dual verifier tolerances, withhold ---
    A45 = float(1 << 45)
    M_45 = np.array([[A45, -A45], [-A45, A45 + 1.0]], dtype=np.float64)
    sol_45 = PDCFRPlusPSROMetaSolver().solve(M_45)
    assert sol_45.converged and sol_45.nash_conv <= 1e-12
    # Supplying max_nash_conv_rel MUST NOT skip max_nash_conv check on uniform strategy (nc=0.5)!
    with pytest.raises(ValueError, match="UNCONVERGED_NASH_EQUILIBRIUM"):
        verify_nash_conv_certificate(
            M_45,
            np.array([0.5, 0.5]),
            np.array([0.5, 0.5]),
            max_nash_conv=1e-6,
            max_nash_conv_rel=1e-6,
        )
    M_5x2 = np.array([[-3, 2], [-3, 2], [-3, 2], [-3, 2], [1, -1]], dtype=np.float64)
    sol_5x2 = PDCFRPlusPSROMetaSolver().solve(M_5x2)
    assert sol_5x2.converged and sol_5x2.nash_conv <= 1e-13
    # Withhold uncertified league mixture when solver fails to converge
    rps_league = SelfPlayLeagueManager(seed=818)
    rps_league.register_agent(
        "f1",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    rps_league.register_agent(
        "f2",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    rps_league.register_agent(
        "f3",
        "F3",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    rps_league._head_to_head[("f1", "f3")] = [0.9]
    rps_league._head_to_head[("f3", "f1")] = [0.1]
    rps_league._head_to_head[("f2", "f1")] = [0.7]
    rps_league._head_to_head[("f1", "f2")] = [0.3]
    rps_league._head_to_head[("f3", "f2")] = [0.6]
    rps_league._head_to_head[("f2", "f3")] = [0.4]
    unconv_solver = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(max_iter=1, enable_support_polish=False, target_nash_conv=1e-9)
    )
    with pytest.raises(ValueError, match="UNCERTIFIED_LEAGUE_NASH"):
        unconv_solver.solve_league_meta_nash(rps_league)

    # --- P1-B5-19: Entropic Nash continuation on stiff 1e6/tau=0.001 + unconverged gate ---
    en_stiff = DifferentiableEntropicNashLayer(tau=0.001)
    M_stiff = torch.tensor([[1e6, -1e6], [-1e6, 1e5]], dtype=torch.float64, requires_grad=True)
    out_stiff = en_stiff(M_stiff)
    assert abs(float(out_stiff.row_strategy[0].detach()) - 0.354838709870) <= 1e-9
    assert abs(float(out_stiff.col_strategy[0].detach()) - 0.354838709485) <= 1e-9
    assert float(out_stiff.fixed_point_residual) <= 1e-7
    out_stiff.game_value.backward()
    assert M_stiff.grad is not None and torch.isfinite(M_stiff.grad).all()

    en_bad = DifferentiableEntropicNashLayer(
        tau=0.001, n_extragrad=1, n_newton=1, use_continuation=False
    )
    with pytest.raises(RuntimeError, match="ENTROPIC_NASH_UNCONVERGED"):
        en_bad(M_stiff.detach())


def test_astra_pass1_p2_b5_1_to_8_all_minors_closed() -> None:
    """Exact Astra Max Pass 1 witness suite closing all 8 P2 findings (P2-B5-1..P2-B5-8)."""
    # P2-B5-1: Infeasible simplex floors (.6, .6) rejected & (0, -1e308, -1e308) overflow-free!
    with pytest.raises(ValueError, match="(?i)infeasible"):
        project_to_simplex_with_floor(np.array([0.5, 0.5]), np.array([0.6, 0.6]))
    w_ext = project_to_simplex_with_floor(np.array([0.0, -1e308, -1e308]), np.zeros(3))
    assert float(np.max(np.abs(w_ext - np.array([1.0, 0.0, 0.0])))) <= 1e-14

    # P2-B5-2: Family-HRP scale invariance at (1e40, 2e40) -> exact (2/3, 1/3)!
    hrp = compute_family_hrp_prior(("F1", "F2"), np.array([1e40, 2e40], dtype=np.float64))
    assert float(np.max(np.abs(hrp - np.array([2.0 / 3.0, 1.0 / 3.0])))) <= 1e-15

    # P2-B5-3: 2-D object array & 2-D empty array rejected when require_non_decreasing=True!
    obj_2d = np.array([[TS_2023_06_01, TS_2023_06_01 + 1]], dtype=object)
    with pytest.raises(ValueError, match="1-D"):
        validate_timestamp_array_ns(obj_2d, require_non_decreasing=True)
    with pytest.raises(ValueError, match="1-D"):
        validate_timestamp_array_ns(np.empty((0, 2), dtype=np.int64), require_non_decreasing=True)

    # P2-B5-4: Sole locked holding 5e-10 with target_sum=0 fails strict feasibility!
    with pytest.raises(ValueError, match="JOINT_CONSTRAINTS_INFEASIBLE"):
        project_box_neutral_gross_exact(
            torch.tensor([[5e-10]], dtype=torch.float64),
            torch.tensor([[5e-10]], dtype=torch.float64),
            torch.tensor([[5e-10]], dtype=torch.float64),
            market_neutral=True,
            target_sum=0.0,
            gross_cap=1.0,
            strict_feasibility=True,
        )

    # P2-B5-5: CCCA exact compensated reconstruction on (1, 2**54) -> decomp_residual == 0.0!
    ccca_54 = decompose_ccca_four_channels(
        torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[1.0, float(1 << 54)]]], dtype=torch.float64),
        baseline_weights=torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
    )
    assert float(ccca_54["net_return"][0, 0]) == 1.0
    assert float(ccca_54["decomp_residual"][0, 0]) == 0.0

    # P2-B5-6: Full DFL total_loss finite at scores ±1e155!
    dfl_155 = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(score_l2_anchor=1e-3))
    out_155 = dfl_155(
        torch.tensor([[[1e155, -1e155, 0.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[0.01, -0.01, 0.0, 0.0]]], dtype=torch.float64),
    )
    assert torch.isfinite(out_155.total_loss)

    # P2-B5-7 [promoted P1]: Mandatory OW midpoint charge 0.5*ow_lambda*||u||^2 + separate lag!
    dfl_lag = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            ow_lambda=0.5, ow_self_impact_lambda=0.0, prox_l1_inertia=0.0, prox_impact32_inertia=0.0
        )
    )
    dfl_inst = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            ow_lambda=0.5, ow_self_impact_lambda=0.5, prox_l1_inertia=0.0, prox_impact32_inertia=0.0
        )
    )
    sc_1t = torch.tensor([[[0.2, -0.2]]], dtype=torch.float64)
    r_1t = torch.tensor([[[0.01, -0.01]]], dtype=torch.float64)
    o_lag = dfl_lag(sc_1t, r_1t, linear_cost_rate=0.0, impact_kappa=0.0)
    o_inst = dfl_inst(sc_1t, r_1t, linear_cost_rate=0.0, impact_kappa=0.0)
    # Separately exposed t=0 lagged term is 0.0 while total OW cost includes 0.5*lam*||u||^2!
    assert o_lag.ow_lagged_cost is not None
    assert abs(float(o_lag.ow_lagged_cost[0, 0].detach())) == 0.0
    exp_mid = -0.25 * float((o_lag.trades[0, 0] ** 2).sum().detach())
    assert abs(float(o_lag.r_impact[0, 0].detach()) - exp_mid) <= 1e-15
    exp_inst = -0.75 * float((o_inst.trades[0, 0] ** 2).sum().detach())
    assert abs(float(o_inst.r_impact[0, 0].detach()) - exp_inst) <= 1e-15

    # P2-B5-8: Master set_enabled(False) -> set_enabled(True) preserves component opt-outs!
    stack_opt = V15SotaDecisionStack(
        V15SotaDecisionStackConfig(
            proximal_dfl=ProximalDFLConfig(enabled=False),
            entropic_nash_enabled=False,
            enabled=True,
        )
    )
    assert stack_opt.proximal_dfl.enabled is False and stack_opt.entropic_nash.enabled is False
    assert stack_opt.spectral_kelly.enabled is True
    stack_opt.set_enabled(False)
    assert stack_opt.spectral_kelly.enabled is False
    stack_opt.set_enabled(True)
    assert stack_opt.proximal_dfl.enabled is False and stack_opt.entropic_nash.enabled is False
    assert stack_opt.spectral_kelly.enabled is True


# ---------------------------------------------------------------------------
# BUG-TO-PROPERTY SUITES (#1694, derandomize=True) FOR PASS 1 FINDINGS
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    p_hi=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.01, max_value=0.45, allow_nan=False, allow_infinity=False),
)
def test_prop_pass1_p0_b5_4_governor_skewed_martingale_and_domain(
    p_hi: float, scale: float
) -> None:
    """Bug-to-Property (#1694, P0-B5-4): exact E[e]==1 on arbitrary skewed bounded 0-mean laws."""
    # Two-point 0-mean law: r_hi = scale*(1-p_hi) w.p. p_hi, r_lo = -scale*p_hi w.p. (1-p_hi)
    r_hi = scale * (1.0 - p_hi)
    r_lo = -scale * p_hi
    cfg = ConformalEValueConfig(e_return_lower_bound=1.0, e_return_upper_bound=1.0)
    g_hi = ConformalDecisionEValueGovernor(cfg)
    g_lo = ConformalDecisionEValueGovernor(cfg)
    for g_obj, rv in ((g_hi, r_hi), (g_lo, r_lo)):
        g_obj.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=TS_2023_06_01,
            matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
            decision_loss=0.05,
            net_return=rv,
        )
    d_hi = g_hi.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    d_lo = g_lo.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    mean_e_alpha = p_hi * math.exp(d_hi.log_m_alpha) + (1.0 - p_hi) * math.exp(d_lo.log_m_alpha)
    mean_e_deg = p_hi * math.exp(d_hi.log_m_deg) + (1.0 - p_hi) * math.exp(d_lo.log_m_deg)
    assert abs(mean_e_alpha - 1.0) <= 1e-14
    assert abs(mean_e_deg - 1.0) <= 1e-14


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    us_sc=st.lists(
        st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=2,
    ),
    peer_sc=st.lists(
        st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=2,
    ),
    peer_shock=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    same_market=st.booleans(),
)
def test_prop_pass1_p0_b5_5_portfolio_fm8_zero_cross_bleed(
    us_sc: list[float], peer_sc: list[float], peer_shock: float, same_market: bool
) -> None:
    """Bug-to-Property (#1694, P0-B5-5): 0.000e+00 forward & grad bleed across FM-8 partitions."""
    mkts = [MarketId.US_EQ, MarketId.US_EQ] + (
        [MarketId.US_EQ, MarketId.US_EQ] if same_market else [MarketId.CN_A, MarketId.CN_A]
    )
    insts = [InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US] + (
        [InstrumentType.INDEX_ETF_HEDGE, InstrumentType.INDEX_ETF_HEDGE]
        if same_market
        else [InstrumentType.SINGLE_STOCK_CN, InstrumentType.SINGLE_STOCK_CN]
    )
    s1 = torch.tensor([[us_sc + peer_sc]], dtype=torch.float64, requires_grad=True)
    s2 = torch.tensor(
        [[us_sc + [peer_sc[0] + peer_shock, peer_sc[1] - peer_shock]]], dtype=torch.float64
    )
    dfl = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig(market_neutral=True, seed=901))
    w1 = dfl.project_trajectory(s1, asset_markets=mkts, asset_instruments=insts)[0]
    w2 = dfl.project_trajectory(s2, asset_markets=mkts, asset_instruments=insts)[0]
    assert float((w1[:, :, :2].detach() - w2[:, :, :2].detach()).abs().max()) == 0.0
    g = torch.autograd.grad(w1[:, :, :2].pow(2).sum(), s1)[0]
    assert float(g[:, :, 2:].abs().max()) == 0.0

    ow = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=True, max_weight=0.4, gross_cap=1.0, seed=902)
    )
    w0 = torch.zeros((1, 4), dtype=torch.float64)
    o1 = ow(s1, w0, asset_markets=mkts, asset_instruments=insts).weights
    o2 = ow(s2, w0, asset_markets=mkts, asset_instruments=insts).weights
    assert float((o1[:, :, :2].detach() - o2[:, :, :2].detach()).abs().max()) == 0.0
    g_ow = torch.autograd.grad(o1[:, :, :2].pow(2).sum(), s1)[0]
    assert float(g_ow[:, :, 2:].abs().max()) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=100),
    neutral=st.booleans(),
    cap=st.floats(min_value=0.10, max_value=0.30, allow_nan=False, allow_infinity=False),
)
def test_prop_pass1_p1_b5_15_ow_hessian_qp_kkt_optimality(
    seed: int, neutral: bool, cap: float
) -> None:
    """Bug-to-Property (#1694, P1-B5-15): OW QP beats Euclidean projection & KKT <= 1e-10."""
    rng = np.random.Generator(np.random.PCG64(seed + 9100))
    n = 4
    A_raw = rng.standard_normal((n, n))
    sigma_spd = A_raw @ A_raw.T + 0.5 * np.eye(n)
    mu_np = rng.standard_normal((1, 1, n)) * 1.5
    sched = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=neutral,
            max_weight=cap,
            gross_cap=1.0,
            ridge_eps=0.0,
            apply_box_projection=True,
        )
    )
    out = sched(
        torch.as_tensor(mu_np, dtype=torch.float64),
        torch.zeros((1, n), dtype=torch.float64),
        sigma=torch.as_tensor(sigma_spd, dtype=torch.float64),
        sigma_is_full=True,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert float(out.kkt_stationarity_residual) <= 1e-10
    assert float(out.max_box_residual) <= 1e-12
    assert float(out.max_gross_residual) <= 1e-12
    if neutral:
        assert float(out.max_neutrality_residual) <= 1e-12
    # Compare objective against naive Euclidean projection of w_unc
    w_eucl = project_box_neutral_gross_exact(
        out.unconstrained_weights.detach()[0, 0:1, :],
        torch.full((1, n), -cap, dtype=torch.float64),
        torch.full((1, n), cap, dtype=torch.float64),
        market_neutral=neutral,
        target_sum=0.0,
        gross_cap=1.0,
    )[0].detach()
    sig_t = torch.as_tensor(sigma_spd, dtype=torch.float64)
    mu_t = torch.as_tensor(mu_np[0, 0], dtype=torch.float64)
    obj_eucl = float(0.5 * (w_eucl @ sig_t @ w_eucl) - (mu_t @ w_eucl))
    assert float(out.expected_objective[0].detach()) <= obj_eucl + 1e-12


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    p_ruin=st.floats(min_value=1e-4, max_value=0.99, allow_nan=False, allow_infinity=False),
    rec=st.floats(min_value=0.0, max_value=0.8, allow_nan=False, allow_infinity=False),
    gamma_s=st.floats(min_value=0.2, max_value=120.0, allow_nan=False, allow_infinity=False),
    exp_shift=st.integers(min_value=0, max_value=200),
)
def test_prop_pass1_p1_b5_4_11_kelly_positive_wealth_and_cvar_tie(
    p_ruin: float, rec: float, gamma_s: float, exp_shift: int
) -> None:
    """Bug-to-Property (#1694, P1-B5-4/5/11): 20-atom Kelly positive wealth & shifted-tie CVaR."""
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(init_gamma_spectral=gamma_s))
    q19 = torch.tensor(
        [[[math.log1p(0.08) + (j - 9) * 1e-4 for j in range(19)]]], dtype=torch.float64
    )
    out = head(
        q19,
        torch.zeros((1, 1), dtype=torch.float64),
        p_ruin=torch.tensor([[p_ruin]], dtype=torch.float64),
        ruin_recovery_factor=torch.tensor([[rec]], dtype=torch.float64),
    )
    f_val = float(out.f_kelly[0, 0].detach())
    assert math.isfinite(f_val)
    # Positive wealth strictly preserved on the ruin atom x_0 = rec - 1!
    assert 1.0 + f_val * (rec - 1.0) > 0.0
    # Shifted-tie CVaR sum(grad) == 1.0 across 1..1e200!
    L_t = torch.full((1, 4), 10.0 ** float(exp_shift), dtype=torch.float64, requires_grad=True)
    cv = envelope_smooth_cvar_cinf(L_t, p_tail=0.05, tau=1e-3)
    g = torch.autograd.grad(cv.sum(), L_t)[0]
    assert abs(float(g.sum()) - 1.0) <= 1e-12


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    n_dups=st.integers(min_value=1, max_value=4),
    a_val=st.integers(min_value=-5, max_value=-1),
    b_val=st.integers(min_value=1, max_value=5),
    stiff_exp=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass1_p1_b5_18_19_tied_pdcfr_and_stiff_entropic_nash(
    n_dups: int, a_val: int, b_val: int, stiff_exp: float
) -> None:
    """Bug-to-Property (#1694, P1-B5-18/19): tied-row PDCFR+ <= 1e-11 & stiff Entropic Nash."""
    rows = [[float(a_val), float(b_val)]] * n_dups + [[1.0, -1.0]]
    M_tied = np.asarray(rows, dtype=np.float64)
    sol = PDCFRPlusPSROMetaSolver().solve(M_tied)
    assert sol.converged and sol.nash_conv <= 1e-11
    verify_nash_conv_certificate(
        M_tied, sol.row_strategy, sol.col_strategy, max_nash_conv=1e-9, max_nash_conv_rel=1e-9
    )

    sc = 10.0 ** float(stiff_exp)
    M_st = torch.tensor([[sc, -sc], [-sc, 0.1 * sc]], dtype=torch.float64, requires_grad=True)
    en = DifferentiableEntropicNashLayer(tau=0.05)
    out = en(M_st)
    assert float(out.fixed_point_residual) <= 1e-7
    out.game_value.backward()
    assert M_st.grad is not None and torch.isfinite(M_st.grad).all()


def test_ce_b5_9_envelope_smooth_cvar_wide_gap_witnesses() -> None:
    """CE-B5-9 (#1772/#1776/#1804): exact wide-gap plateau & near-integer-split smooth CVaR."""
    exact_cases = [
        ("W_A", [-1e20, 0.0, 2.0, 4.0], 0.75, 1e-4, 2.0),
        ("W_B", [-1e20, -1e20, 2.0, 4.0], 0.50, 1e-4, 3.0),
        ("W_C", [0.0, 1.1e100], 0.49999999999999, 1.0, 1.1e100),
        ("W_C_exact", [0.0, 1.1e100], 0.50, 1.0, 1.1e100),
        ("W_D_max_plat", [-1e308, 0.0, 2.0, 4.0], 0.75, 1e-4, 2.0),
        ("W_E_dblmax_sym", [-1e308, 1e308], 0.50, 1.0, 1e308),
        ("W_F_dblmax_075", [-1e308, 1e308], 0.75, 1.0, 1e308 / 3.0),
        ("W_G_right_gap", [0.0, 2.0, 4.0, 1e20], 0.25, 1e-4, 1e20),
        ("W_H_neg_tail", [-1e20, -4.0, -2.0, 0.0], 0.75, 1e-4, -2.0),
        ("W_I_near_r", [-1e20, 0.0, 2.0, 4.0], 0.75 - 1e-13, 1e-4, 2.0),
        ("W_K_shift_plat", [-1e20, 1e10, 1e10 + 2.0, 1e10 + 4.0], 0.75, 1e-4, 1e10 + 2.0),
        ("W_L_tiny_tau", [-1e20, 0.0, 2.0, 4.0], 0.75, 1e-20, 2.0),
        ("W_O_dup_split", [-1e20, 0.0, 0.0, 2.0], 0.50, 1e-4, 1.0 + 1e-4 * math.log(2.0)),
    ]
    for name, vals, p_tail, tau, expected in exact_cases:
        L = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
        y = envelope_smooth_cvar_cinf(L, p_tail=p_tail, tau=tau)
        g = torch.autograd.grad(y, L)[0]
        yv = float(y.detach())
        assert math.isfinite(yv) and bool(torch.isfinite(g).all()), f"non-finite on {name}"
        assert abs(yv - expected) <= 1e-11 * max(1.0, abs(expected)), (
            f"{name}: got {yv}, expected {expected}"
        )
        assert abs(float(g.sum()) - 1.0) <= 1e-12, f"{name}: sum_g={float(g.sum())}"
        assert float(g.min()) >= -1e-15, f"{name}: negative grad {float(g.min())}"

    # Symmetric near-left witness: finite & sum_g == 1.0
    L_sym = torch.tensor([-1.1e100, 0.0], dtype=torch.float64, requires_grad=True)
    y_sym = envelope_smooth_cvar_cinf(L_sym, p_tail=0.50000000000001, tau=1.0)
    g_sym = torch.autograd.grad(y_sym, L_sym)[0]
    assert math.isfinite(float(y_sym.detach())) and bool(torch.isfinite(g_sym).all())
    assert abs(float(g_sym.sum()) - 1.0) <= 1e-12

    # Batched mixed-regime rows (wide-gap plateau + DBL_MAX plateau + normal + exact ties)
    B = torch.tensor(
        [
            [-1e20, 0.0, 2.0, 4.0],
            [-1e308, 0.0, 2.0, 4.0],
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 5.0, 5.0, 5.0],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    yb = envelope_smooth_cvar_cinf(B, p_tail=0.75, tau=1e-4)
    gb = torch.autograd.grad(yb.sum(), B)[0]
    assert torch.allclose(
        yb.detach(),
        torch.tensor([2.0, 2.0, 3.0, 5.0 + 1e-4 * math.log(4.0) / 3.0], dtype=torch.float64),
        rtol=1e-4,
        atol=1e-3,
    )
    assert torch.allclose(gb.sum(dim=-1), torch.ones(4, dtype=torch.float64), rtol=0.0, atol=1e-12)

    # FP64 gradcheck on wide-gap plateau
    vec_plat = torch.tensor([[-1e6, 0.0, 2.0, 4.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x: envelope_smooth_cvar_cinf(x, p_tail=0.75, tau=1e-2),
        (vec_plat,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    m_len=st.integers(min_value=2, max_value=8),
    k_tail_raw=st.integers(min_value=1, max_value=7),
    gap_exp=st.integers(min_value=10, max_value=308),
    tau_exp=st.integers(min_value=-6, max_value=0),
    split_mode=st.sampled_from(["exact_neg_gap", "exact_pos_gap", "near_right", "near_left"]),
)
def test_prop_ce_b5_9_smooth_cvar_wide_gap_plateaus_and_near_integer_splits(
    m_len: int,
    k_tail_raw: int,
    gap_exp: int,
    tau_exp: int,
    split_mode: str,
) -> None:
    """Bug-to-Property (#1694, CE-B5-9): exact plateau CVaR & unit grad sum across 1e10..1e308."""
    k_tail = (k_tail_raw % (m_len - 1)) + 1
    n_low = m_len - k_tail
    p_exact = float(k_tail) / float(m_len)
    tau = 10.0 ** float(tau_exp)
    big = 10.0 ** float(gap_exp)

    if split_mode == "exact_neg_gap":
        from fractions import Fraction

        low_atoms = [-big] * n_low
        tail_atoms = [float(2 * j) for j in range(k_tail)]
        vals = low_atoms + tail_atoms
        p_tail = p_exact
        # Exact rational CVaR at IEEE binary64 p_tail (e.g. 5*Fraction(0.4) == 2 + 1.11e-16 > 2!)
        fp = Fraction(p_tail)
        f_ex = Fraction(k_tail, m_len)
        f_tail_mean = Fraction(sum(int(x) for x in tail_atoms), k_tail)
        if fp > f_ex:
            expected = float(
                -((fp - f_ex) / fp) * Fraction(int(10**gap_exp)) + (f_ex / fp) * f_tail_mean
            )
        else:
            expected = float(f_tail_mean)
    elif split_mode == "exact_pos_gap":
        low_atoms = [float(j) for j in range(n_low)]
        tail_atoms = [big] * k_tail
        vals = low_atoms + tail_atoms
        p_tail = p_exact
        expected = big
    elif split_mode == "near_right":
        low_atoms = [0.0] * n_low
        tail_atoms = [big] * k_tail
        vals = low_atoms + tail_atoms
        p_tail = max(1e-15, p_exact - 1e-14)
        expected = big
    else:
        low_atoms = [-big] * n_low
        tail_atoms = [float(2 * j) for j in range(k_tail)]
        vals = low_atoms + tail_atoms
        p_tail = min(1.0 - 1e-15, p_exact + 1e-14)
        # P1-B5-11: Assert exact rational near-left value (no unchecked None or 1/3 FP64 drift!)
        from fractions import Fraction

        fp = Fraction(p_tail)
        f_ex = Fraction(k_tail, m_len)
        f_delta = fp - f_ex
        f_tail_mean = Fraction(sum(int(x) for x in tail_atoms), k_tail)
        expected = float(-(f_delta / fp) * Fraction(int(10**gap_exp)) + (f_ex / fp) * f_tail_mean)

    L = torch.tensor(vals, dtype=torch.float64, requires_grad=True)
    y = envelope_smooth_cvar_cinf(L, p_tail=p_tail, tau=tau)
    g = torch.autograd.grad(y, L)[0]
    yv = float(y.detach())
    assert math.isfinite(yv) and bool(torch.isfinite(g).all())
    assert abs(float(g.sum()) - 1.0) <= 1e-11
    assert float(g.min()) >= -1e-15
    assert abs(yv - expected) <= 1e-8 * max(1.0, abs(expected)) + 10.0 * tau


# ---------------------------------------------------------------------------
# ASTRA MAX PASS 2 (34 FINDINGS: 8 P0 + 20 P1 + 6 P2) EXACT WITNESSES & #1694
# ---------------------------------------------------------------------------


def test_astra_pass2_all_8_p0_blockers_closed() -> None:
    """Exact Astra Max Pass 2 witnesses closing ALL 8 P0 blockers (0 remaining)."""
    from types import SimpleNamespace

    from mars_titan.v15.contracts.fredholm_kkt import TradabilityBit
    from mars_titan.v15.tier_b.capacity_niche_router import (
        CapacityAwareLiquidityRouter,
        CapacityCandidateAsset,
    )
    from mars_titan.v15.tier_b.multiagent_selfplay_env import (
        DifferentiableDFLPortfolioLayer,
        SelfPlayLeagueManager,
    )
    from mars_titan.v15.tier_b.sota_decision_models import fm8_partition_code

    # --- P0-B5-1: Unfrozen opponent without learner_id & F1_extra prefix family rejected ---
    lg = SelfPlayLeagueManager(seed=9201)
    lg.register_agent("a", "F1", lambda *_: np.zeros(1), frozen=False)
    solver = PDCFRPlusPSROMetaSolver()
    with pytest.raises(ValueError, match="UNFROZEN_OPPONENT_REJECTED"):
        solver.solve_league_meta_nash(lg, snapshot_ids=["a"])
    with pytest.raises(ValueError, match="No eligible frozen"):
        solver.solve_league_meta_nash(lg)
    # Tampered non-exact family F1_extra rejected on both learner and opponent
    lg.register_agent(
        "b_f1",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    object.__setattr__(lg._snapshots["b_f1"], "family_name", "F1_extra")
    with pytest.raises(ValueError, match="INVALID_LEAGUE_FAMILY"):
        solver.solve_league_meta_nash(lg, snapshot_ids=["b_f1"])

    # --- P0-B5-3: Immutable snapshot win_rates, historical PFSP isolation & stale KS cap replay ---
    lg3 = SelfPlayLeagueManager(seed=9202)
    lg3.register_agent("learn", "F5", lambda *_: np.zeros(1), frozen=False)
    lg3.register_agent(
        "o1",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg3.register_agent(
        "o2",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    # Live win rates skewed (1.0, 0.0) AFTER historical snapshot date!
    lg3._head_to_head[("learn", "o1")] = [1.0]
    lg3._head_to_head[("learn", "o2")] = [0.0]
    snap3 = LeaguePayoffSnapshot(
        snapshot_ids=("learn", "o1", "o2"),
        win_rates=np.full((3, 3), 0.5, dtype=np.float64),
        as_of_ts_ns=TS_2023_06_01,
        match_avail_ts_ns=np.array([TS_2023_06_01 - TS_DAY_NS], dtype=np.int64),
        data_mode=DataMode.MODE_A_PRE2024,
    )
    # Snapshot win_rates MUST be read-only!
    with pytest.raises(ValueError):
        snap3.win_rates[0, 1] = 0.99
    # Disabled historical PFSP reads sealed equal rates -> (0.5, 0.5), NOT live (.15, .85)!
    solver_off = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(enabled=False, data_mode=DataMode.MODE_A_PRE2024)
    )
    p_hist, sol_hist = solver_off.solve_league_meta_nash(
        lg3,
        learner_id="learn",
        as_of_ts_ns=TS_2023_06_01,
        data_mode=DataMode.MODE_A_PRE2024,
        payoff_snapshot=snap3,
    )
    assert sol_hist is None
    assert abs(p_hist["o1"] - 0.5) <= 1e-12 and abs(p_hist["o2"] - 0.5) <= 1e-12

    # Governor rejects stale upstream cap replay (cap=1 dated t-1 AFTER halt cap=0 dated t!)
    gov3 = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    ks_halt = SimpleNamespace(
        partition_code=fm8_partition_code(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        decision_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        gross_exposure_cap=0.0,
    )
    ks_stale = SimpleNamespace(
        partition_code=fm8_partition_code(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US),
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        gross_exposure_cap=1.0,
    )
    d_halt = gov3.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        killswitch_decision=ks_halt,
    )
    assert d_halt.effective_gross_cap == 0.0
    with pytest.raises(ValueError, match="STALE_UPSTREAM_KILLSWITCH_REPLAY"):
        gov3.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01 + 3 * TS_DAY_NS,
            killswitch_decision=ks_stale,
        )

    # --- P0-B5-4: Zero-duration rejected & 22 simultaneous queued bets cannot multiply 1.15^22 ---
    gov4 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            e_return_lower_bound=1.0,
            e_return_upper_bound=1.0,
            e_nu_init=0.15,
            e_nu_max=0.5,
            alpha_promo_level=0.05,
        )
    )
    with pytest.raises(ValueError, match="strictly >"):
        gov4.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=TS_2023_06_01,
            matured_ts_ns=TS_2023_06_01,
            decision_loss=0.0,
            net_return=1.0,
        )
    for _ in range(22):
        gov4.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=TS_2023_06_01,
            matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
            decision_loss=0.0,
            net_return=1.0,
        )
    d4 = gov4.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    # Only the FIRST reserved bet multiplies wealth (1.15), NOT 1.15^22 = 21.64!
    assert abs(math.exp(d4.log_m_alpha) - 1.15) <= 1e-12
    assert d4.alpha_promoted is False

    # --- P0-B5-5: Trained DFL blend per-partition stress & PFYL fixed partition weights ---
    base_p5 = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.25, gross_cap=1.0)
    dfl_p5 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.25,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            pfyl_weight=1.0,
            pfyl_num_samples=2,
            stress_hidden_dim=1,
            seed=9205,
        ),
        base_dfl=base_p5,
    )
    with torch.no_grad():
        dfl_p5.base_blend_in.weight.copy_(torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64))
        dfl_p5.base_blend_in.bias.zero_()
        dfl_p5.base_blend_out.weight.fill_(1.0)
    mkts5 = [MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A]
    insts5 = [
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_CN,
        InstrumentType.SINGLE_STOCK_CN,
    ]
    sc5_a = torch.tensor([[[0.005, -0.005, 0.01, -0.01]]], dtype=torch.float64, requires_grad=True)
    sc5_b = torch.tensor([[[0.005, -0.005, 0.02, -0.02]]], dtype=torch.float64, requires_grad=True)
    w5_a = dfl_p5.project_trajectory(
        sc5_a,
        asset_vol=torch.ones((1, 1, 4), dtype=torch.float64),
        asset_markets=mkts5,
        asset_instruments=insts5,
    )[0]
    w5_b = dfl_p5.project_trajectory(
        sc5_b,
        asset_vol=torch.ones((1, 1, 4), dtype=torch.float64),
        asset_markets=mkts5,
        asset_instruments=insts5,
    )[0]
    assert float((w5_a[0, 0, :2].detach() - w5_b[0, 0, :2].detach()).abs().max()) == 0.0
    g_peer = torch.autograd.grad(w5_a[0, 0, 0], sc5_a)[0]
    assert float(g_peer[0, 0, 2:].abs().max()) == 0.0

    # PFYL gradient on partition 0 MUST NOT be halved when a zero-loss singleton joins!
    s_alone = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64, requires_grad=True)
    r_alone = torch.tensor([[[0.02, -0.02]]], dtype=torch.float64)
    pcode_us = fm8_partition_code(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    pcode_cn = fm8_partition_code(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
    l_alone = dfl_p5._compute_pfyl_loss(
        s_alone,
        r_alone,
        torch.ones((1, 1, 2), dtype=torch.bool),
        torch.zeros((1, 1, 2), dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
        partition_gross_budgets={pcode_us: 0.5},
    )
    g_alone = torch.autograd.grad(l_alone, s_alone)[0]
    s_join = torch.tensor([[[0.1, -0.1, 0.0]]], dtype=torch.float64, requires_grad=True)
    r_join = torch.tensor([[[0.02, -0.02, 0.0]]], dtype=torch.float64)
    l_join = dfl_p5._compute_pfyl_loss(
        s_join,
        r_join,
        torch.ones((1, 1, 3), dtype=torch.bool),
        torch.zeros((1, 1, 3), dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        partition_gross_budgets={pcode_us: 0.5, pcode_cn: 0.5},
    )
    g_join = torch.autograd.grad(l_join, s_join)[0]
    assert float((g_alone - g_join[:, :, :2]).abs().max()) <= 1e-14

    # --- P0-B5-6: OW rejects incompatible baseline on vol_raw=0 halt, strict LIMIT_UP, B==H 2-D ---
    ow6 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, max_weight=0.25, gross_cap=1.0)
    )
    with pytest.raises(ValueError, match="INCOMPATIBLE_BASELINE_WEIGHTS"):
        ow6(
            torch.tensor([[[0.0]]], dtype=torch.float64),
            torch.tensor([[0.1]], dtype=torch.float64),
            vol_raw=np.array([0.0]),
            baseline_weights=torch.tensor([[[0.0]]], dtype=torch.float64),
        )
    # w0 = -0.25 - 2^-42 under LIMIT_UP (cannot buy!) & cap 0.25 MUST conflict (never buy 2^-42!)
    with pytest.raises(ValueError, match="HARD_EXECUTION_CONFLICT"):
        ow6(
            torch.tensor([[[0.5]]], dtype=torch.float64),
            torch.tensor([[-0.25 - 2.0**-42]], dtype=torch.float64),
            tradability_bits=np.array([int(TradabilityBit.LIMIT_UP)], dtype=np.uint32),
        )
    # 2-D vol_raw when B == H == 2 MUST raise AMBIGUOUS_EXECUTION_AXIS!
    with pytest.raises(ValueError, match="AMBIGUOUS_EXECUTION_AXIS"):
        ow6(
            torch.zeros((2, 2, 1), dtype=torch.float64),
            torch.zeros((2, 1), dtype=torch.float64),
            vol_raw=np.ones((2, 1)),
        )

    # --- P0-B5-7: Signed capacity bridge, duplicate UID rejection, missing UID zero authority ---
    router = CapacityAwareLiquidityRouter()
    rr7 = router.route_capital(
        [
            CapacityCandidateAsset(
                asset_uid=701,
                symbol="LONG_ONLY",
                market_id=MarketId.US_EQ,
                instrument_type=InstrumentType.SINGLE_STOCK_US,
                decision_ts_ns=TS_2023_06_01,
                p_mid_primary=50.0,
                r_hat_cons_long=0.05,
                r_hat_cons_short=-0.05,
                adv_21d_nominal=50_000_000.0,
                sigma_daily=0.02,
                adv_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
                cpi_as_of=310.0,
                cpi_avail_ts_ns=TS_2023_06_01 - TS_DAY_NS,
                stock_borrow_rate_annual=0.005,
            )
        ],
        target_aum_base=1_000_000.0,
        portfolio_decision_ts_ns=TS_2023_06_01,
    )
    # Duplicate UID rejected!
    with pytest.raises(ValueError, match="DUPLICATE_REQUESTED_ASSET_UIDS"):
        extract_capacity_bridge_bounds(rr7, [701, 701])
    # Nonzero fallback_cap for missing UID rejected!
    with pytest.raises(ValueError, match="NONZERO_FALLBACK_CAP_FORBIDDEN"):
        extract_capacity_bridge_bounds(rr7, [701, 999], fallback_cap=0.05)
    # Missing UID gets zero executable authority!
    b7 = extract_capacity_bridge_bounds(rr7, [701, 999])
    assert b7.lower_weights[0] == 0.0 and b7.upper_weights[0] > 0.0
    assert b7.lower_weights[1] == 0.0 and b7.upper_weights[1] == 0.0
    # Passing unsigned extract_capacity_weight_caps to OW with long_only=False is rejected!
    caps7 = extract_capacity_weight_caps(rr7, [701])
    with pytest.raises(ValueError, match="UNSIGNED_ROUTER_CAPS_FORBIDDEN"):
        ow6(
            torch.tensor([[[-0.5]]], dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            capacity_max_weights=caps7,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="UNSIGNED_CAPACITY_MAX_WEIGHTS_FORBIDDEN"):
        ow6(
            torch.tensor([[[-0.5]]], dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            capacity_max_weights=torch.as_tensor(np.array(caps7), dtype=torch.float64),
        )
    # Passing signed capacity_bounds forbids unauthorized short on long-only routed asset!
    b7_single = extract_capacity_bridge_bounds(rr7, [701])
    out7 = ow6(
        torch.tensor([[[-float(b7_single.upper_weights[0])]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
        capacity_bounds=b7_single,
    )
    assert float(out7.weights[0, 0, 0].detach()) >= -1e-14

    # --- NEW-P0-1: Trained negative tanh DFL blend (-0.5) MUST stay within 0.2 box! ---
    base_n1 = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.2, gross_cap=1.0)
    with torch.no_grad():
        base_n1.w_out_gate.fill_(1.0)
    dfl_n1 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.2,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            stress_hidden_dim=1,
        ),
        base_dfl=base_n1,
    )
    with torch.no_grad():
        dfl_n1.base_blend_in.weight.zero_()
        dfl_n1.base_blend_in.bias.fill_(1.0)
        dfl_n1.base_blend_out.weight.fill_(-1.0)
    # Negative tanh blend cannot extrapolate past max_weight=0.2!
    w_n1, _, _, nr_n1, br_n1, gr_n1 = dfl_n1.project_trajectory(
        torch.tensor([[[10.0, -10.0]]], dtype=torch.float64),
        prev_weights=torch.tensor([[-0.2, 0.2]], dtype=torch.float64),
    )
    assert float(w_n1.detach().abs().max()) <= 0.2 + 1e-12
    assert float(br_n1) <= 1e-12 and float(nr_n1) <= 1e-12 and float(gr_n1) <= 1e-12

    # --- NEW-P0-2: Multi-partition DFL & OW spend <= portfolio gross_cap=0.5 TOTAL! ---
    dfl_n2 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.25,
            gross_cap=0.5,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
        )
    )
    sc_n2 = torch.tensor([[[5.0, -5.0, 5.0, -5.0]]], dtype=torch.float64)
    w_dfl_n2, _, _, _, _, gr_dfl_n2 = dfl_n2.project_trajectory(
        sc_n2, asset_markets=mkts5, asset_instruments=insts5
    )
    assert float(w_dfl_n2[0, 0].detach().abs().sum()) <= 0.5 + 1e-12
    assert float(gr_dfl_n2) <= 1e-12

    ow_n2 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            enforce_neutrality=True,
            max_weight=0.25,
            gross_cap=0.5,
            apply_box_projection=True,
        )
    )
    out_ow_n2 = ow_n2(
        sc_n2,
        torch.zeros((1, 4), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
        asset_markets=mkts5,
        asset_instruments=insts5,
    )
    assert float(out_ow_n2.weights[0, 0].detach().abs().sum()) <= 0.5 + 1e-12
    assert float(out_ow_n2.max_gross_residual) <= 1e-12


def test_astra_pass2_all_20_p1_and_6_p2_closed() -> None:
    """Exact Astra Max Pass 2 witnesses closing ALL 20 P1 + 6 P2 findings (0 remaining)."""
    from mars_titan.v15.families.unified_horizon_head import UnifiedHorizonOutput
    from mars_titan.v15.tier_b.multiagent_selfplay_env import DifferentiableDFLPortfolioLayer

    # --- P1-B5-1: Disabled vs enabled step-0 parity on 2 neutral singletons ---
    b4_p1 = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.25, gross_cap=1.0)
    with torch.no_grad():
        b4_p1.w_out_gate.fill_(1.0)
    dfl_on = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=True, max_weight=0.25, gross_cap=1.0, enabled=True),
        base_dfl=b4_p1,
    )
    dfl_off = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=True, max_weight=0.25, gross_cap=1.0, enabled=False),
        base_dfl=b4_p1,
    )
    sc_s = torch.tensor([[[0.10, 0.0]]], dtype=torch.float64)
    w_on = dfl_on.project_trajectory(
        sc_s,
        asset_markets=[MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_CN],
    )[0]
    w_off = dfl_off.project_trajectory(
        sc_s,
        asset_markets=[MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_CN],
    )[0]
    assert float((w_on.detach() - w_off.detach()).abs().max()) == 0.0
    assert float(w_off.detach().abs().max()) == 0.0

    # --- P1-B5-2: Native mixed FP32/FP64 & pure FP32 fusion step-0 == disabled bit-identically ---
    fb_on = AdaHedgeFusionBridge(enabled=True)
    fb_off = AdaHedgeFusionBridge(enabled=False)
    s_mix = torch.tensor([[float(1 << 25), -float(1 << 25)]], dtype=torch.float32)
    w_mix = torch.tensor([[0.5 + 2.0**-27, 0.5 - 2.0**-27]], dtype=torch.float64)
    o_mix_off = fb_off(s_mix, w_mix)
    o_mix_on = fb_on(s_mix, w_mix)
    assert float(o_mix_off.fused_score[0].detach()) == 0.5
    assert float(o_mix_on.fused_score[0].detach()) == 0.5
    s_32 = torch.tensor([[7.0, -3.0]], dtype=torch.float32)
    w_32 = torch.tensor([[0.3, 0.7]], dtype=torch.float32)
    assert (
        float(
            (fb_on(s_32, w_32).fused_score.detach() - fb_off(s_32, w_32).fused_score.detach())
            .abs()
            .max()
        )
        == 0.0
    )

    # --- P1-B5-4: Kelly matches Tier A expm1_log_clamp=0.5 (-0.17563936465) ---
    q_p4 = torch.tensor([[[1.0 + 0.001 * j for j in range(19)]]], dtype=torch.float64)
    uh_fake = UnifiedHorizonOutput(
        quantiles_log=q_p4.unsqueeze(-2),
        mu_log_quadrature=torch.zeros((1, 1, 1), dtype=torch.float64),
        mu_log_telescoped=torch.zeros((1, 1, 1), dtype=torch.float64),
        branch_log_increments=torch.zeros((1, 1, 1), dtype=torch.float64),
        expected_simple_return=torch.full((1, 1, 1), -0.17563936465, dtype=torch.float64),
        p_ruin=torch.full((1, 1, 1), 0.5, dtype=torch.float64),
        ruin_logits=torch.zeros((1, 1, 1), dtype=torch.float64),
        ruin_recovery_factor=torch.zeros((1, 1, 1), dtype=torch.float64),
        p_abstain=torch.zeros((1, 1, 1), dtype=torch.float64),
        abstain_logits=torch.zeros((1, 1, 1), dtype=torch.float64),
        confidence=torch.ones((1, 1, 1), dtype=torch.float64),
        horizon_names=("H_1D",),
        horizon_ids=(1,),
        horizon_slots_12=(0,),
        quantile_levels=tuple(0.05 * (j + 1) for j in range(19)),
        eps_ruin=0.1,
        expm1_log_clamp=0.5,
        vr_min=0.5,
        vr_max=2.0,
    )
    sk_p4 = DistributionalSpectralKellyHead().forward_from_horizon_output(
        uh_fake, torch.zeros((1, 1), dtype=torch.float64), horizon_idx=0
    )
    expected_clamped_mu = 0.5 * math.expm1(0.5) + 0.5 * (-1.0)
    assert abs(float(sk_p4.expected_return[0, 0].detach()) - expected_clamped_mu) <= 1e-12

    # --- P1-B5-5: Extreme gamma=2^60, p_ruin=2^-60 -> exact SRM = 0.8160602794 <= 1.0 ---
    head_p5 = DistributionalSpectralKellyHead()
    with torch.no_grad():
        head_p5.theta_gamma.fill_(float(1 << 60))
    q_s5 = torch.tensor([[[math.log(0.5) + 0.001 * j for j in range(19)]]], dtype=torch.float64)
    out_s5 = head_p5(
        q_s5,
        torch.zeros((1, 1), dtype=torch.float64),
        p_ruin=torch.tensor([[2.0**-60]], dtype=torch.float64),
        ruin_recovery_factor=torch.zeros((1, 1), dtype=torch.float64),
    )
    exp_srm5 = (1.0 - math.exp(-1.0)) * 1.0 + math.exp(-1.0) * 0.5
    assert abs(float(out_s5.spectral_risk[0, 0].detach()) - exp_srm5) <= 1e-10

    # --- P1-B5-6: AdaHedge emit==maturity tie uses issued (.5,.5) -> regret 2.0 (NOT 1.4) ---
    ah6 = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(member_names=("F1", "F2"), alpha_share=0.0, floor_ratio=0.0)
    )
    for _ in range(2):
        ah6.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=TS_2023_06_01,
            matured_ts_ns=TS_2023_06_01,
            losses=np.array([0.0, 2.0]),
        )
    ah6.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, TS_2023_06_01)
    assert (
        abs(ah6.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).realized_regret - 2.0)
        <= 1e-12
    )

    # --- P1-B5-7: AdaHedge A=2^1000 alternating losses -> exact regret 0.0 ---
    ah7 = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(member_names=("F1", "F2"), alpha_share=0.0, floor_ratio=0.0)
    )
    A1000 = float(1 << 1000)
    ah7.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01,
        losses=np.array([0.0, A1000]),
        issued_weights=np.array([0.5, 0.5]),
    )
    ah7.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + 1,
        losses=np.array([A1000, 0.0]),
        issued_weights=np.array([0.5, 0.5]),
    )
    ah7.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, TS_2023_06_01 + 1)
    assert (
        abs(ah7.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).realized_regret) <= 1e-12
    )

    # --- P1-B5-8: 16 rows x 2 identical ±1e10 columns (ridge=1) QR solve succeeds cleanly ---
    col16 = torch.tensor([1e10 if i % 2 == 0 else -1e10 for i in range(16)], dtype=torch.float64)
    B_dup16 = torch.stack((col16, col16), dim=-1).unsqueeze(0).requires_grad_(True)
    s_dup16 = torch.arange(16, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    r_dup16 = differentiable_factor_neutralize_fp64(s_dup16, B_dup16, ridge_lambda=1.0)
    assert torch.isfinite(r_dup16).all()
    gs_16, gb_16 = torch.autograd.grad(r_dup16.pow(2).sum(), (s_dup16, B_dup16))
    assert torch.isfinite(gs_16).all() and torch.isfinite(gb_16).all()

    # --- P1-B5-9: Masked NaN scores/returns sanitize cleanly & padded return ±1 zero PFYL flip ---
    b4_p9 = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.2, gross_cap=1.0)
    dfl_p9 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=True, max_weight=0.2, gross_cap=1.0, pfyl_weight=1.0),
        base_dfl=b4_p9,
    )
    am_p9 = torch.tensor([[[True, False]]], dtype=torch.bool)
    sc_nan = torch.tensor([[[0.1, float("nan")]]], dtype=torch.float64)
    r_nan = torch.tensor([[[0.02, float("nan")]]], dtype=torch.float64)
    o_p9 = dfl_p9(sc_nan, r_nan, active_asset_mask=am_p9)
    assert torch.isfinite(o_p9.weights).all() and torch.isfinite(o_p9.total_loss)
    s_pf9 = torch.tensor([[[0.1, 0.0]]], dtype=torch.float64)
    l_pad_p = dfl_p9._compute_pfyl_loss(
        s_pf9,
        torch.tensor([[[0.02, 1.0]]], dtype=torch.float64),
        torch.ones((1, 1, 2), dtype=torch.bool),
        torch.zeros((1, 1, 2), dtype=torch.float64),
        active_3d=am_p9,
    )
    l_pad_m = dfl_p9._compute_pfyl_loss(
        s_pf9,
        torch.tensor([[[0.02, -1.0]]], dtype=torch.float64),
        torch.ones((1, 1, 2), dtype=torch.bool),
        torch.zeros((1, 1, 2), dtype=torch.float64),
        active_3d=am_p9,
    )
    assert float((l_pad_p - l_pad_m).abs()) == 0.0

    # --- P1-B5-10: z=2^-42 in [0,1] -> dw/dz == 1.0; neutral cotangent (1e308,1e308) -> (0,0) ---
    z_tiny = torch.tensor([[2.0**-42]], dtype=torch.float64, requires_grad=True)
    w_tiny = project_box_neutral_gross_exact(
        z_tiny,
        torch.zeros_like(z_tiny),
        torch.ones_like(z_tiny),
        market_neutral=False,
        gross_cap=1.0,
    )
    assert abs(float(torch.autograd.grad(w_tiny.sum(), z_tiny)[0][0, 0]) - 1.0) <= 1e-15
    z_big_g = torch.tensor([[0.1, -0.1]], dtype=torch.float64, requires_grad=True)
    w_big_g = project_box_neutral_gross_exact(
        z_big_g,
        torch.full_like(z_big_g, -0.5),
        torch.full_like(z_big_g, 0.5),
        market_neutral=True,
        gross_cap=1.0,
    )
    g_big_out = torch.autograd.grad(
        w_big_g, z_big_g, grad_outputs=torch.tensor([[1e308, 1e308]], dtype=torch.float64)
    )[0]
    assert torch.isfinite(g_big_out).all() and float(g_big_out.abs().max()) == 0.0

    # --- P1-B5-11: (-1e20, 0), p=0.5+2^-53, tau=1 -> exact -22204.4604925 ---
    L11 = torch.tensor([-1e20, 0.0], dtype=torch.float64, requires_grad=True)
    y11 = envelope_smooth_cvar_cinf(L11, p_tail=0.5 + 2.0**-53, tau=1.0)
    g11 = torch.autograd.grad(y11, L11)[0]
    exp11 = -(2.0**-52 / (1.0 + 2.0**-52)) * 1e20
    assert abs(float(y11.detach()) - exp11) <= 1e-8 * abs(exp11)
    assert abs(float(g11.sum()) - 1.0) <= 1e-12

    # --- P1-B5-13: [-5e-13] negative cross-impact rejected! ---
    ow13 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, apply_box_projection=False)
    )
    with pytest.raises(ValueError, match="positive semidefinite"):
        ow13(
            torch.tensor([[[0.1]]], dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            sigma=torch.tensor([[1e-12]], dtype=torch.float64),
            sigma_is_full=True,
            cross_impact=torch.tensor([[-5e-13]], dtype=torch.float64),
            ow_lambda=0.0,
            gamma_temp=0.0,
        )

    # --- P1-B5-14: Woodbury cancellation B=2^30, mu=2^60 falls back to exact 1.0! ---
    ow14 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=False, ridge_eps=0.0, apply_box_projection=False
        )
    )
    out14 = ow14(
        torch.tensor([[[float(1 << 60)]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=torch.ones((1, 1, 1), dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.tensor([[[float(1 << 30)]]], dtype=torch.float64),
        factor_F=torch.ones((1, 1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out14.weights[0, 0, 0].detach()) - 1.0) <= 1e-12

    # --- P1-B5-15 & NEW-P1-1: 2-step halt adjoint (.5,.5), neutral grad 0, 8-step halt .025 ---
    ow15_a = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=False, max_weight=1.0, gross_cap=1.0, ridge_eps=0.0
        )
    )
    mu15_a = torch.tensor([[[0.1], [0.0]]], dtype=torch.float64, requires_grad=True)
    out15_a = ow15_a(
        mu15_a,
        torch.zeros((1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
        vol_raw=np.array([[1000.0], [0.0]]),
    )
    assert abs(float(out15_a.weights[0, 0, 0].detach()) - 0.05) <= 1e-12
    assert abs(float(out15_a.weights[0, 1, 0].detach()) - 0.05) <= 1e-12
    g15_a = torch.autograd.grad(out15_a.weights[0, 0, 0], mu15_a)[0]
    assert abs(float(g15_a[0, 0, 0]) - 0.5) <= 1e-10 and abs(float(g15_a[0, 1, 0]) - 0.5) <= 1e-10

    ow15_b = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=True, max_weight=0.2, gross_cap=1.0, ridge_eps=0.0
        )
    )
    mu15_b = torch.tensor([[[0.0, -1.0, -1.0]]], dtype=torch.float64, requires_grad=True)
    out15_b = ow15_b(
        mu15_b, torch.zeros((1, 3), dtype=torch.float64), ow_lambda=0.0, gamma_temp=0.0
    )
    assert torch.allclose(
        out15_b.weights[0, 0].detach(),
        torch.tensor([0.2, -0.1, -0.1], dtype=torch.float64),
        atol=1e-10,
    )
    g15_b = torch.autograd.grad(out15_b.weights[0, 0, 0], mu15_b)[0]
    assert abs(float(g15_b[0, 0, 0])) <= 1e-10

    # NEW-P1-1: Feasible 8-step halt converges cleanly to exact 0.025 (ZERO false conflict!)
    mu_8h = torch.zeros((1, 8, 1), dtype=torch.float64)
    mu_8h[0, 0, 0] = 0.2
    vol_8h = np.array([[1000.0]] + [[0.0]] * 7, dtype=np.float64)
    out_8h = ow15_a(
        mu_8h,
        torch.zeros((1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
        vol_raw=vol_8h,
    )
    assert float((out_8h.weights[0, :, 0].detach() - 0.025).abs().max()) <= 1e-12

    # --- P1-B5-16: L=U=1e308, hurdle=9e307 -> exact log1p & cvar_min_obs > window rejected ---
    with pytest.raises(ValueError, match="cvar_min_obs"):
        ConformalEValueConfig(cvar_window=5, cvar_min_obs=10)
    gov16 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            e_return_lower_bound=1e308,
            e_return_upper_bound=1e308,
            alpha_hurdle=9e307,
            e_nu_init=0.15,
            e_nu_max=0.5,
        )
    )
    gov16.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.0,
        net_return=0.0,
    )
    d16 = gov16.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert abs(d16.log_m_alpha - math.log1p(0.15 * (-0.9 / 1.9))) <= 1e-12

    # --- P1-B5-17: Mutating caller sleeve_weights array after submit MUST NOT alter Euler RC! ---
    gov17 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(sleeve_names=("F1", "F2"), cvar_min_obs=2, cvar_p_tail=0.5)
    )
    shared_w = np.array([0.5, -0.5], dtype=np.float64)
    for k_i in range(2):
        tk = TS_2023_06_01 + k_i * TS_DAY_NS
        gov17.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=tk,
            matured_ts_ns=tk + TS_DAY_NS,
            decision_loss=0.0,
            net_return=0.0,
            sleeve_returns=np.array([-0.02, -0.02]),
            sleeve_weights=shared_w,
        )
    shared_w[:] = [-0.5, 0.5]  # Mutate caller array BEFORE maturity!
    d17 = gov17.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + 2 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert d17.euler_rc is not None
    assert float(np.max(np.abs(d17.euler_rc - np.array([0.01, -0.01])))) <= 1e-15

    # --- P1-B5-18: 1-row [[2^54, 1, 0]] chooses col 2 & verifier catches col 1 (nc=1.0)! ---
    M_18 = np.array([[float(1 << 54), 1.0, 0.0]], dtype=np.float64)
    sol_18 = PDCFRPlusPSROMetaSolver().solve(M_18)
    assert sol_18.col_strategy[2] == 1.0 and sol_18.game_value == 0.0 and sol_18.nash_conv == 0.0
    with pytest.raises(ValueError, match="UNCONVERGED_NASH_EQUILIBRIUM"):
        verify_nash_conv_certificate(
            M_18, np.array([1.0]), np.array([0.0, 1.0, 0.0]), max_nash_conv=1e-6
        )

    # --- P1-B5-19: Strict Entropic Nash tolerance rejects fp_res==1 & baseline residual==0.5 ---
    en_bad = DifferentiableEntropicNashLayer(
        tau=0.001, n_extragrad=1, n_newton=1, use_continuation=False, max_kkt_residual=1e-7
    )
    M_19 = torch.tensor([[1.0, -1.0], [-1.0, 0.1]], dtype=torch.float64) * 1e16
    with pytest.raises(RuntimeError, match="ENTROPIC_NASH_UNCONVERGED"):
        en_bad(M_19)
    en_zero = DifferentiableEntropicNashLayer(tau=0.5)
    out_z0 = en_zero(
        torch.zeros((2, 2), dtype=torch.float64),
        baseline_row=torch.tensor([1.0, 0.0], dtype=torch.float64),
    )
    assert abs(float(out_z0.fixed_point_residual) - 0.5) <= 1e-12
    assert out_z0.is_baseline_decision is True and out_z0.equilibrium_certified is False

    # --- P2-B5-7 [promoted P1]: Flat-market round trip (+1/8, -1/8) charges +1/256 > 0! ---
    dfl_rt = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=False,
            max_weight=0.5,
            gross_cap=1.0,
            ow_lambda=0.5,
            ow_decay=0.5,
            ow_self_impact_lambda=0.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            vol_floor=1e-12,
        )
    )
    # Scores driving w_0 = +1/8, w_1 = 0 => trades (+1/8, -1/8)
    o_rt = dfl_rt(
        torch.tensor([[[0.125], [0.0]]], dtype=torch.float64),
        torch.zeros((1, 2, 1), dtype=torch.float64),
        asset_vol=torch.ones((1, 2, 1), dtype=torch.float64),
        linear_cost_rate=0.0,
        impact_kappa=0.0,
    )
    tot_ow_cost = float((-o_rt.r_impact[0]).sum().detach())
    assert abs(tot_ow_cost - (1.0 / 256.0)) <= 1e-12
    assert o_rt.ow_lagged_cost is not None
    assert abs(float(o_rt.ow_lagged_cost[0, 0].detach())) == 0.0

    # --- P2-B5-1..6 & NEW-P2-1 ---
    with pytest.raises(ValueError, match="Infeasible floor_vec"):
        project_to_simplex_with_floor(np.array([0.0, 0.0]), np.array([0.5, 0.5 + 2.0**-42]))
    hrp_ext = compute_family_hrp_prior(("F1", "F2"), vols=np.array([1e-6, 1e308]))
    assert abs(float(hrp_ext[0]) - 1.0) <= 1e-15 and float(hrp_ext[1]) < 1e-300
    # P2-B5-5: Genuine Knuth TwoDiff in BOTH directions & exposed r_alpha_comp on output
    ccca_a = decompose_ccca_four_channels(
        torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[1.0, float(1 << 54)]]], dtype=torch.float64),
        baseline_weights=torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
    )
    ccca_b = decompose_ccca_four_channels(
        torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[float(1 << 54), 1.0]]], dtype=torch.float64),
        baseline_weights=torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
    )
    assert float(ccca_a["r_alpha_comp"][0, 0]) == 1.0
    assert float(ccca_b["r_alpha_comp"][0, 0]) == -1.0
    dfl_c5 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=False, max_weight=1.0, gross_cap=1.0)
    )
    out_c5 = dfl_c5(
        torch.tensor([[[1.0, 0.0]]], dtype=torch.float64),
        torch.tensor([[[1.0, float(1 << 54)]]], dtype=torch.float64),
        baseline_weights=torch.tensor([[[0.0, 1.0]]], dtype=torch.float64),
        linear_cost_rate=0.0,
        impact_kappa=0.0,
    )
    assert out_c5.r_alpha_comp is not None
    assert float(out_c5.ccca_max_residual) <= 1e-12
    # P2-B5-6: score_l2_anchor=2^-1074 with two scores ±2^600 -> exact penalty 2^126 (NOT 0!)
    dfl_p6 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            sharpe_weight=0.0,
            cvar_weight=0.0,
            turnover_weight=0.0,
            pfyl_weight=0.0,
            score_l2_anchor=2.0**-1074,
        )
    )
    o_p6 = dfl_p6(
        torch.tensor([[[2.0**600, -(2.0**600)]]], dtype=torch.float64),
        torch.zeros((1, 1, 2), dtype=torch.float64),
    )
    assert abs(float(o_p6.total_loss.detach()) - (2.0**126)) <= 1e-10 * (2.0**126)
    # NEW-P2-1: Reject NaN loss weights & softmin_beta <= 0!
    with pytest.raises(ValueError):
        ProximalDFLConfig(score_l2_anchor=float("nan"))
    with pytest.raises(ValueError, match="softmin_beta"):
        SmoothPreTradeStressScreener(softmin_beta=0.0)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    g_cap=st.floats(min_value=0.2, max_value=1.0, allow_nan=False, allow_infinity=False),
    blend_w=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    scale_s=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass2_new_p0_1_2_partition_gross_and_blend_feasibility(
    g_cap: float, blend_w: float, scale_s: float
) -> None:
    """Bug-to-Property (#1694, NEW-P0-1/2): DFL/OW assembled gross & blend feasibility."""
    from mars_titan.v15.tier_b.multiagent_selfplay_env import DifferentiableDFLPortfolioLayer

    mkts = [MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A]
    insts = [
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_CN,
        InstrumentType.SINGLE_STOCK_CN,
    ]
    base_d = DifferentiableDFLPortfolioLayer(market_neutral=True, max_weight=0.25, gross_cap=g_cap)
    with torch.no_grad():
        base_d.w_out_gate.fill_(1.0)
    dfl = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.25,
            gross_cap=g_cap,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            stress_hidden_dim=1,
        ),
        base_dfl=base_d,
    )
    with torch.no_grad():
        dfl.base_blend_in.weight.zero_()
        dfl.base_blend_in.bias.fill_(1.0)
        dfl.base_blend_out.weight.fill_(blend_w)
    sc = torch.tensor([[[scale_s, -scale_s, 0.5 * scale_s, -0.5 * scale_s]]], dtype=torch.float64)
    w_d, _, _, nr, br, gr = dfl.project_trajectory(sc, asset_markets=mkts, asset_instruments=insts)
    assert float(w_d.detach().abs().max()) <= 0.25 + 1e-11
    assert float(w_d[0, 0].detach().abs().sum()) <= g_cap + 1e-11
    assert float(nr) <= 1e-11 and float(br) <= 1e-11 and float(gr) <= 1e-11

    # CE-B5-10 (#1848): Extreme tau/p_tail = 1e100/1e-250 stays finite (~5.766463e+102, grad==1)
    l_ce10 = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    y_ce10 = envelope_smooth_cvar_cinf(l_ce10, p_tail=1e-250, tau=1e100)
    g_ce10 = torch.autograd.grad(y_ce10.sum(), l_ce10)[0]
    expected_ce10 = 1e100 * (math.log1p(-1e-250) - math.log(1e-250) + 1.0)
    assert math.isfinite(float(y_ce10.detach()))
    assert abs(float(y_ce10.detach()) - expected_ce10) / expected_ce10 <= 1e-12
    assert abs(float(g_ce10.sum()) - 1.0) <= 1e-12

    ow = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=True, max_weight=0.25, gross_cap=g_cap)
    )
    o_ow = ow(
        sc,
        torch.zeros((1, 4), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
        asset_markets=mkts,
        asset_instruments=insts,
    )
    assert float(o_ow.weights[0, 0].detach().abs().sum()) <= g_cap + 1e-11
    assert float(o_ow.max_gross_residual) <= 1e-11


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    n_halts=st.integers(min_value=1, max_value=8),
    mu0=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    big_pow=st.integers(min_value=40, max_value=60),
)
def test_prop_pass2_new_p1_1_and_p1_b5_18_chained_halts_and_1row_nash(
    n_halts: int, mu0: float, big_pow: int
) -> None:
    """Bug-to-Property (#1694, NEW-P1-1 & P1-B5-18): H-step halt chains & 1-row Nash."""
    h_len = n_halts + 1
    ow = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=False, max_weight=1.0, gross_cap=1.0, ridge_eps=0.0
        )
    )
    mu = torch.zeros((1, h_len, 1), dtype=torch.float64)
    mu[0, 0, 0] = mu0
    vol = np.array([[1000.0]] + [[0.0]] * n_halts, dtype=np.float64)
    out = ow(
        mu, torch.zeros((1, 1), dtype=torch.float64), ow_lambda=0.0, gamma_temp=0.0, vol_raw=vol
    )
    exp_w = mu0 / float(h_len)
    assert float((out.weights[0, :, 0].detach() - exp_w).abs().max()) <= 1e-11

    M = np.array([[float(1 << big_pow), 1.0, 0.0]], dtype=np.float64)
    sol = PDCFRPlusPSROMetaSolver().solve(M)
    assert sol.converged and sol.col_strategy[2] == 1.0 and sol.nash_conv == 0.0
    verify_nash_conv_certificate(M, sol.row_strategy, sol.col_strategy, max_nash_conv=1e-12)


# ---------------------------------------------------------------------------
# Pass 3 Adversarial Closure Suite (ALL 8 P0 + 22 P1 + 4 P2 + CE-B5-11!)
# ---------------------------------------------------------------------------


def test_astra_pass3_all_8_p0_blockers_closed() -> None:
    """Exact counterexample closure for ALL 8 Pass 3 P0 blockers."""
    from types import SimpleNamespace

    # --- P0-B5-1: Live PFSP eligible-set validation (concurrent registration & rogue delegate) ---
    lg1 = SelfPlayLeagueManager(seed=9301)
    lg1.register_agent(
        "learn",
        "F5",
        frozen=False,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg1.register_agent(
        "a",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    solver_off_live = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(enabled=False))

    # Hook pfsp_probabilities to concurrently add frozen 'b' during call -> explicit snapshot_ids
    # ['a'] MUST NEVER call pfsp_probabilities or return unrequested 'b'!
    orig_pfsp = lg1.pfsp_probabilities

    def _race_pfsp(lid: str) -> dict[str, float]:
        if "b" not in lg1._snapshots:
            lg1.register_agent(
                "b",
                "F2",
                frozen=True,
                policy_factory=_zero_policy_factory,
                policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
            )
        return orig_pfsp(lid)

    lg1.pfsp_probabilities = _race_pfsp  # type: ignore[method-assign]
    probs_pinned, sol_pinned = solver_off_live.solve_league_meta_nash(
        lg1, learner_id="learn", snapshot_ids=["a"]
    )
    assert sol_pinned is None
    assert probs_pinned == {"a": 1.0} and "b" not in probs_pinned

    # Unpinned live delegate returning newly added 'b' or learner 'learn' MUST fail closed!
    with pytest.raises(ValueError, match="LEAGUE_PFSP_ELIGIBLE_SET_MISMATCH"):
        solver_off_live.solve_league_meta_nash(lg1, learner_id="learn")

    lg1b = SelfPlayLeagueManager(seed=9302)
    lg1b.register_agent(
        "learn",
        "F5",
        frozen=False,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg1b.register_agent(
        "a",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg1b.pfsp_probabilities = lambda _lid: {"learn": 0.5, "a": 0.5}  # type: ignore[method-assign]
    with pytest.raises(ValueError, match="LEAGUE_PFSP_ELIGIBLE_SET_MISMATCH"):
        solver_off_live.solve_league_meta_nash(lg1b, learner_id="learn")

    # --- P0-B5-3: Equal-clock KS conflict, truly immutable snapshot arrays, snapshot-bound PFSP ---
    gov3 = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    ks_zero = SimpleNamespace(decision_ts_ns=TS_2023_06_01, gross_exposure_cap=0.0)
    ks_one = SimpleNamespace(decision_ts_ns=TS_2023_06_01, gross_exposure_cap=1.0)
    d3_0 = gov3.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01,
        killswitch_decision=ks_zero,
    )
    assert d3_0.effective_gross_cap == 0.0
    # Equal-clock identical cap replay is allowed
    d3_same = gov3.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01,
        killswitch_decision=ks_zero,
    )
    assert d3_same.effective_gross_cap == 0.0
    # Equal-clock conflicting cap (0 -> 1 at same t without advancing step_index) MUST fail closed!
    with pytest.raises(ValueError, match="CONFLICTING_EQUAL_CLOCK_UPSTREAM_KILLSWITCH"):
        gov3.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            killswitch_decision=ks_one,
        )
    # Verified strictly advancing step_index at equal clock IS cleanly disambiguated
    gov3_seq = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    ks_s1 = SimpleNamespace(decision_ts_ns=TS_2023_06_01, step_index=1, gross_exposure_cap=0.0)
    ks_s2 = SimpleNamespace(decision_ts_ns=TS_2023_06_01, step_index=2, gross_exposure_cap=0.5)
    assert (
        gov3_seq.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            killswitch_decision=ks_s1,
        ).effective_gross_cap
        == 0.0
    )
    assert (
        gov3_seq.step(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            decision_ts_ns=TS_2023_06_01,
            killswitch_decision=ks_s2,
        ).effective_gross_cap
        == 0.5
    )

    # Immutable bytes-backed LeaguePayoffSnapshot + snapshot-bound PFSP power/eps
    lg3 = SelfPlayLeagueManager(seed=9303, pfsp_power=2.0, pfsp_eps=0.05)
    lg3.register_agent(
        "learn",
        "F5",
        frozen=False,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg3.register_agent(
        "opp1",
        "F1",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    lg3.register_agent(
        "opp2",
        "F2",
        frozen=True,
        policy_factory=_zero_policy_factory,
        policy_state_bytes=_ZERO_POLICY_STATE_BYTES,
    )
    snap3 = LeaguePayoffSnapshot(
        snapshot_ids=("learn", "opp1", "opp2"),
        win_rates=np.array([[0.5, 0.25, 0.75], [0.75, 0.5, 0.5], [0.25, 0.5, 0.5]]),
        as_of_ts_ns=TS_2023_06_01,
        match_avail_ts_ns=np.array([TS_2023_06_01 - TS_DAY_NS], dtype=np.int64),
        data_mode=DataMode.MODE_A_PRE2024,
        pfsp_power=2.0,
        pfsp_eps=0.05,
        frozen_snapshot_ids=("opp1", "opp2"),
    )
    with pytest.raises(ValueError):
        snap3.win_rates.setflags(write=True)
    with pytest.raises(ValueError):
        snap3.match_avail_ts_ns.setflags(write=True)
    # Mutate live league PFSP power 2.0 -> 0.0 and eps -> 10.0; historical solve MUST stay exact!
    lg3.pfsp_power = 0.0
    lg3.pfsp_eps = 10.0
    solver_hist_off = PDCFRPlusPSROMetaSolver(
        PDCFRPlusConfig(enabled=False, data_mode=DataMode.MODE_A_PRE2024)
    )
    p_hist3, _ = solver_hist_off.solve_league_meta_nash(
        lg3, learner_id="learn", as_of_ts_ns=TS_2023_06_01, payoff_snapshot=snap3
    )
    assert abs(p_hist3["opp1"] - 0.7636986301369864) <= 1e-12

    # --- P0-B5-5: Identical local parent normalization for K=1 and K>1 partitions ---
    class _FixedParentB4(torch.nn.Module):
        def project_weights(
            self,
            scores: torch.Tensor,
            *,
            asset_vol: torch.Tensor | None = None,
            prev_weights: torch.Tensor | None = None,
            tradable_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            b_sz, t_sz, n_sz = scores.shape
            w_out = torch.zeros((b_sz, t_sz, n_sz), dtype=torch.float64)
            if n_sz == 2:
                w_out[:, :, 0] = 0.25
                w_out[:, :, 1] = -0.25
            z0 = torch.zeros((), dtype=torch.float64)
            return w_out, z0, z0, z0

    pcode_us = fm8_partition_code(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    pcode_cn = fm8_partition_code(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)
    dfl_p5 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=True,
            max_weight=0.5,
            gross_cap=0.5,
            risk_aversion=1.0,
            vol_floor=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            seed=9305,
        ),
        base_dfl=_FixedParentB4(),
    ).double()
    with torch.no_grad():
        # Set blend gate constant = atanh(0.5) via bias-only channel -> exact g_blend == 0.5!
        dfl_p5.base_blend_in.weight.zero_()
        dfl_p5.base_blend_in.bias.fill_(math.atanh(0.5))
        dfl_p5.base_blend_out.weight.zero_()
        dfl_p5.base_blend_out.weight[0, 0] = math.atanh(0.5) / 0.5

    sc_alone = torch.tensor([[[-0.125, 0.125]]], dtype=torch.float64)
    sc_with_peer = torch.tensor([[[-0.125, 0.125, 0.0]]], dtype=torch.float64)
    w_alone = dfl_p5.project_trajectory(
        sc_alone,
        asset_vol=torch.zeros((1, 1, 2), dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
        partition_gross_budgets={pcode_us: 0.25},
    )[0]
    w_peer = dfl_p5.project_trajectory(
        sc_with_peer,
        asset_vol=torch.zeros((1, 1, 3), dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        partition_gross_budgets={pcode_us: 0.25, pcode_cn: 0.25},
    )[0]
    # Both alone and with peer emit exact 0.0 (preprojected parent [.125,-.125] + 0.5*[-.25,.25])
    assert float(w_alone.detach().abs().max()) <= 1e-14
    assert float((w_alone.detach() - w_peer[:, :, :2].detach()).abs().max()) == 0.0
    # Derivative w.r.t. blend weight MUST also match identically!
    g_alone_b = torch.autograd.grad(w_alone[0, 0, 0], dfl_p5.base_blend_out.weight)[0][0, 0]
    g_peer_b = torch.autograd.grad(w_peer[0, 0, 0], dfl_p5.base_blend_out.weight)[0][0, 0]
    assert abs(float(g_alone_b) - float(g_peer_b)) == 0.0

    # --- P0-B5-6: Horizon-varying baseline blend MUST NOT trade during step-1 halt ---
    ow6 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            max_weight=1.0,
            gross_cap=1.0,
            ridge_eps=0.0,
            apply_box_projection=True,
        )
    )
    with torch.no_grad():
        ow6.base_gate_in.weight.zero_()
        ow6.base_gate_in.weight[0, 0] = 1.0  # Selects only score mu!
        ow6.base_gate_in.bias.zero_()
        ow6.base_gate_out.weight.zero_()
        ow6.base_gate_out.weight[0, 0] = 1.0
    out_halt6 = ow6(
        torch.tensor([[[0.2], [0.0]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=torch.ones((1, 2, 1), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
        vol_raw=np.array([[[1000.0], [0.0]]], dtype=np.float64),
        baseline_weights=torch.zeros((1, 2, 1), dtype=torch.float64),
    )
    # Exact zero trade during step-1 halt (NEVER -0.0192422486348491!)
    assert abs(float(out_halt6.trades[0, 1, 0].detach())) <= 1e-14

    # --- P0-B5-7: One-sided bypass blocked, immutable bounds, int UIDs, q_max==0 honored ---
    ow7 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, long_only=False, max_weight=0.5)
    )
    with pytest.raises(ValueError, match="UNSIGNED_CAPACITY_MAX_WEIGHTS_FORBIDDEN"):
        ow7(
            torch.tensor([[[-0.5]]], dtype=torch.float64),
            torch.zeros((1, 1), dtype=torch.float64),
            capacity_max_weights=torch.tensor([0.1], dtype=torch.float64),
            capacity_upper_weights=torch.tensor([0.1], dtype=torch.float64),
        )
    # Passing BOTH explicit endpoints (lower=0.0, upper=0.1) blocks unauthorized shorting
    out_ow7 = ow7(
        torch.tensor([[[-0.5]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        capacity_max_weights=torch.tensor([0.1], dtype=torch.float64),
        capacity_lower_weights=torch.tensor([0.0], dtype=torch.float64),
        capacity_upper_weights=torch.tensor([0.1], dtype=torch.float64),
    )
    assert float(out_ow7.weights[0, 0, 0].detach()) >= -1e-15

    fake_router_res = SimpleNamespace(
        target_aum_base=1e6,
        assessments=[
            SimpleNamespace(
                asset_uid=701,
                size_indeterminate=False,
                status="ROUTED",
                routed_weight=0.1,
                side=1,
                q_max=0.0,
            )
        ],
    )
    with pytest.raises(TypeError, match="CANONICAL_INT_UID_REQUIRED"):
        extract_capacity_bridge_bounds(fake_router_res, [701.9])  # type: ignore[list-item]
    cb7 = extract_capacity_bridge_bounds(fake_router_res, [701])
    assert float(cb7.authorized_max_weights[0]) == 0.0
    assert float(cb7.lower_weights[0]) == 0.0 and float(cb7.upper_weights[0]) == 0.0
    assert int(cb7.sides[0]) == 0
    for arr_cb in (
        cb7.authorized_max_weights,
        cb7.lower_weights,
        cb7.upper_weights,
        cb7.sides,
        cb7.physical_q_max_weights,
    ):
        with pytest.raises(ValueError):
            arr_cb.setflags(write=True)

    # --- NEW-P0-1: Reject held inventory on inactive slot & promote mixed FP32/FP64 halt dtype ---
    dfl_np1 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=False, max_weight=0.5, gross_cap=1.0)
    )
    with pytest.raises(ValueError, match="HELD_INVENTORY_ON_INACTIVE_SLOT"):
        dfl_np1.project_trajectory(
            torch.tensor([[[1.0], [1.0]]], dtype=torch.float64),
            prev_weights=torch.tensor([[0.125]], dtype=torch.float64),
            active_asset_mask=torch.tensor([[[True], [False]]], dtype=torch.bool),
            tradable_mask=torch.tensor([[[True], [False]]], dtype=torch.bool),
        )
    # Mixed-dtype witness: FP64 prev_weights=0.2 held during halt with FP32 scores -> exact 0.2!
    out_mix = dfl_np1(
        torch.tensor([[[0.5]]], dtype=torch.float32),
        torch.tensor([[[0.01]]], dtype=torch.float32),
        prev_weights=torch.tensor([[0.2]], dtype=torch.float64),
        tradable_mask=torch.tensor([[[False]]], dtype=torch.bool),
    )
    assert out_mix.weights.dtype == torch.float64
    assert float(out_mix.weights[0, 0, 0].detach()) == 0.2
    assert float(out_mix.trades[0, 0, 0].detach()) == 0.0
    assert float(out_mix.max_box_residual) == 0.0

    # --- NEW-P0-2: Static default partition budgets & exact Fraction budget-sum check ---
    dfl_np2 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=True, max_weight=0.5, gross_cap=0.5)
    )
    w_np2_alone = dfl_np2.project_trajectory(
        torch.tensor([[[10.0, -10.0]]], dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_US],
    )[0]
    w_np2_peer = dfl_np2.project_trajectory(
        torch.tensor([[[10.0, -10.0, 0.0]]], dtype=torch.float64),
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
        ],
    )[0]
    assert float((w_np2_alone.detach() - w_np2_peer[:, :, :2].detach()).abs().max()) == 0.0
    # Sum above gross_cap by 2^-42 MUST fail closed (exact Fraction sum, zero 1e-12 slack!)
    with pytest.raises(ValueError, match="PARTITION_GROSS_BUDGETS_EXCEED_CAP"):
        dfl_np2.project_trajectory(
            torch.tensor([[[1.0, -1.0, 0.0]]], dtype=torch.float64),
            asset_markets=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A],
            asset_instruments=[
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_US,
                InstrumentType.SINGLE_STOCK_CN,
            ],
            partition_gross_budgets={pcode_us: 0.25, pcode_cn: 0.25 + (2.0**-42)},
        )

    # --- P3-P0-1: Backdated E-process issuance rejected; pre-committed issuance accepted ---
    gov_bd = ConformalDecisionEValueGovernor(ConformalEValueConfig())
    t_now = TS_2023_06_01 + 100 * TS_DAY_NS
    gov_bd.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t_now,
        killswitch_gross_cap=1.0,
    )
    # Submitting 22 past cherry-picked winners after advancing to t_now MUST be rejected!
    with pytest.raises(ValueError, match="BACKDATED_OUTCOME_SUBMISSION_REJECTED"):
        gov_bd.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t_now - 2 * TS_DAY_NS,
            matured_ts_ns=t_now - TS_DAY_NS,
            decision_loss=0.0,
            net_return=1.0,
        )
    # Pre-committing issuance strictly BEFORE maturity allows late feedback delivery!
    iid = gov_bd.register_issuance(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_now,
        matured_ts_ns=t_now + TS_DAY_NS,
    )
    gov_bd.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t_now + 2 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    gov_bd.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t_now,
        matured_ts_ns=t_now + TS_DAY_NS,
        decision_loss=0.0,
        net_return=0.5,
        issuance_id=iid,
    )
    d_late = gov_bd.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=t_now + 2 * TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    assert d_late.n_matured == 1 and d_late.log_m_alpha > 0.0
    # Reusing the same issuance_id fails closed!
    with pytest.raises(ValueError, match="INVALID_OR_CONSUMED_ISSUANCE_ID"):
        gov_bd.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t_now,
            matured_ts_ns=t_now + TS_DAY_NS,
            decision_loss=0.0,
            net_return=0.5,
            issuance_id=iid,
        )


def test_astra_pass3_all_22_p1_and_4_p2_closed() -> None:
    """Exact counterexample closure for ALL 22 Pass 3 P1s + 4 P2s + CE-B5-11."""
    from torch.utils._python_dispatch import TorchDispatchMode

    pcode_us = fm8_partition_code(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    pcode_cn = fm8_partition_code(MarketId.CN_A, InstrumentType.SINGLE_STOCK_CN)

    # --- P1-B5-1: Explicit budget disabled/enabled parity & real multi-partition economics ---
    class _FixedPairParent(torch.nn.Module):
        def project_weights(
            self,
            scores: torch.Tensor,
            *,
            asset_vol: torch.Tensor | None = None,
            prev_weights: torch.Tensor | None = None,
            tradable_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            b_sz, t_sz, n_sz = scores.shape
            w_out = torch.zeros((b_sz, t_sz, n_sz), dtype=torch.float64)
            if n_sz == 2:
                w_out[:, :, 0] = 0.25
                w_out[:, :, 1] = -0.25
            z0 = torch.zeros((), dtype=torch.float64)
            return w_out, z0, z0, z0

    dfl_off_b = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(enabled=False, market_neutral=True, max_weight=0.5, gross_cap=0.5),
        base_dfl=_FixedPairParent(),
    )
    dfl_on_b = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(enabled=True, market_neutral=True, max_weight=0.5, gross_cap=0.5),
        base_dfl=_FixedPairParent(),
    )
    sc2 = torch.tensor([[[0.1, -0.1]]], dtype=torch.float64)
    r2 = torch.tensor([[[0.02, -0.02]]], dtype=torch.float64)
    w_off_1 = dfl_off_b.project_trajectory(sc2, partition_gross_budgets={pcode_us: 0.25})[0]
    w_on_1 = dfl_on_b.project_trajectory(sc2, partition_gross_budgets={pcode_us: 0.25})[0]
    assert float((w_off_1.detach() - w_on_1.detach()).abs().max()) == 0.0
    assert abs(float(w_off_1[0, 0, 0]) - 0.125) <= 1e-14
    out_off_mp = dfl_off_b(
        torch.tensor([[[0.1, -0.1, 0.2, -0.2]]], dtype=torch.float64),
        torch.tensor([[[0.02, -0.02, 0.01, -0.01]]], dtype=torch.float64),
        linear_cost_rate=0.01,
        impact_kappa=0.0,
        asset_markets=[MarketId.US_EQ, MarketId.US_EQ, MarketId.CN_A, MarketId.CN_A],
        asset_instruments=[
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_US,
            InstrumentType.SINGLE_STOCK_CN,
            InstrumentType.SINGLE_STOCK_CN,
        ],
        partition_gross_budgets={pcode_us: 0.25, pcode_cn: 0.25},
    )
    gross_mp = float((out_off_mp.weights * torch.tensor([[[0.02, -0.02, 0.01, -0.01]]])).sum())
    assert float(out_off_mp.net_returns[0, 0]) < gross_mp - 1e-4
    assert float(out_off_mp.total_loss) != 0.0

    # --- P1-B5-2: AdaHedgeFusionBridge finite zero-weight 1e200 expert -> exact 0.0 (no NaN!) ---
    bridge_on = AdaHedgeFusionBridge(enabled=True)
    bridge_off = AdaHedgeFusionBridge(enabled=False)
    es_200 = torch.tensor([[1e200, 0.0]], dtype=torch.float64)
    ew_01 = torch.tensor([[0.0, 1.0]], dtype=torch.float64)
    bo_on = bridge_on(es_200, ew_01)
    bo_off = bridge_off(es_200, ew_01)
    assert torch.isfinite(bo_on.fused_score).all()
    assert float((bo_on.fused_score.detach() - bo_off.fused_score.detach()).abs().max()) == 0.0

    # --- P1-B5-6 & P3-P1-8: AdaHedge backdated issuance guard & positive-support mixability gap ---
    _h_supp, gap_supp = _adahedge_mixability_gap_fp64(
        np.array([0.0, 0.5, 0.5], dtype=np.float64),
        np.array([0.0, 1000.0, 1002.0], dtype=np.float64),
        1.0,
    )
    assert abs(gap_supp - math.log(math.cosh(1.0))) <= 1e-12

    ah6 = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(
            member_names=("F1", "F2"),
            alpha_share=0.0,
            floor_ratio=0.0,
        )
    )
    t0 = TS_2023_06_01
    w_t0 = ah6.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t0)
    assert np.allclose(w_t0, [0.5, 0.5], atol=1e-15)
    ah6.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t0,
        matured_ts_ns=t0 + TS_DAY_NS,
        losses=np.array([0.0, 2.0]),
    )
    ah6.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0 + TS_DAY_NS)
    # Backdated unissued submission at t0 + 1 (no get_weights recorded!) MUST fail closed!
    with pytest.raises(ValueError, match="BACKDATED_SUBMISSION_WITHOUT_ISSUANCE_RECORD"):
        ah6.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t0 + 1,
            matured_ts_ns=t0 + 2,
            losses=np.array([0.0, 2.0]),
        )
    # Submitting for previously issued t0 binds original (.5, .5) weights (NOT post-drain (.8, .2)!)
    ah6.submit_feedback(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=t0,
        matured_ts_ns=t0 + TS_DAY_NS,
        losses=np.array([0.0, 2.0]),
    )
    ah6.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t0 + TS_DAY_NS)
    snap_ah6 = ah6.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US)
    assert abs(float(snap_ah6.realized_regret) - 2.0) <= 1e-12

    # --- P1-B5-8: Exact per-direction ridge on near-collinear A(u ± dv) + tiny-column grad ---
    u_vec = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    v_vec = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    A_val = float(1 << 50)
    d_val = 2.0**-34
    B_nc = torch.stack([A_val * (u_vec + d_val * v_vec), A_val * (u_vec - d_val * v_vec)], dim=-1)
    B_nc = B_nc.unsqueeze(0).requires_grad_(True)
    s_nc = v_vec.unsqueeze(0).requires_grad_(True)
    r_nc = differentiable_factor_neutralize_fp64(s_nc, B_nc, ridge_lambda=1.0)
    exact_amp = 1.0 / (1.0 + 8.0 * (A_val * d_val) ** 2)  # 2.9103830456733704e-11
    obs_amp = float((r_nc[0].detach() * v_vec).sum() / (v_vec * v_vec).sum())
    assert abs(obs_amp - exact_amp) / exact_amp <= 1e-13
    # Tiny-column exposure derivative stays live & exact (no upper cutoff zeroing!)
    B_tiny = torch.tensor(
        [[[1e-10], [-1e-10], [1e-10], [-1e-10]]], dtype=torch.float64, requires_grad=True
    )
    r_tiny = differentiable_factor_neutralize_fp64(s_nc, B_tiny, ridge_lambda=1.0)
    gb_tiny = torch.autograd.grad((r_tiny * s_nc.detach()).sum(), B_tiny)[0]
    assert torch.isfinite(gb_tiny).all() and float(gb_tiny.abs().max()) > 0.0

    # --- P1-B5-9: Inactive padding slot leaves smooth_diff gate invariant & sanitizes NaN prev ---
    class _ZeroParentP9(torch.nn.Module):
        def project_weights(
            self,
            scores: torch.Tensor,
            *,
            asset_vol: torch.Tensor | None = None,
            prev_weights: torch.Tensor | None = None,
            tradable_mask: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            z0 = torch.zeros((), dtype=torch.float64)
            return torch.zeros_like(scores, dtype=torch.float64), z0, z0, z0

    dfl_p9 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(market_neutral=False, max_weight=0.5, gross_cap=1.0),
        base_dfl=_ZeroParentP9(),
    )
    with torch.no_grad():
        dfl_p9.base_blend_in.weight.zero_()
        dfl_p9.base_blend_in.weight[0, 0] = 1.0
        dfl_p9.base_blend_in.bias.zero_()
        dfl_p9.base_blend_out.weight.zero_()
        dfl_p9.base_blend_out.weight[0, 0] = 1.0
    w9_1 = dfl_p9.project_trajectory(
        torch.tensor([[[0.1]]], dtype=torch.float64),
        active_asset_mask=torch.tensor([[[True]]], dtype=torch.bool),
    )[0]
    w9_pad = dfl_p9.project_trajectory(
        torch.tensor([[[0.1, float("nan")]]], dtype=torch.float64),
        prev_weights=torch.tensor([[0.0, float("nan")]], dtype=torch.float64),
        active_asset_mask=torch.tensor([[[True, False]]], dtype=torch.bool),
    )[0]
    assert float((w9_1[0, 0, 0].detach() - w9_pad[0, 0, 0].detach()).abs()) == 0.0

    # --- P1-B5-10: Exact equality locks (box [0, 2^-51]) & scale-relative gross_cap=0 ---
    z_tiny = torch.tensor([[2.0**-52]], dtype=torch.float64, requires_grad=True)
    w_tiny = project_box_neutral_gross_exact(
        z_tiny,
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([[2.0**-51]], dtype=torch.float64),
        market_neutral=False,
        gross_cap=1.0,
    )
    assert float(w_tiny.detach()) == 2.0**-52
    assert float(torch.autograd.grad(w_tiny.sum(), z_tiny)[0]) == 1.0

    z_g0 = torch.tensor([[2.0**-44]], dtype=torch.float64, requires_grad=True)
    w_g0 = project_box_neutral_gross_exact(
        z_g0,
        torch.tensor([[0.0]], dtype=torch.float64),
        torch.tensor([[1.0]], dtype=torch.float64),
        market_neutral=False,
        gross_cap=0.0,
    )
    assert float(w_g0.detach()) == 0.0
    assert float(torch.autograd.grad(w_g0.sum(), z_g0)[0]) == 0.0

    # --- P1-B5-11 + CE-B5-11 + P3-P1-3: Opposing atoms, tau=1e308, Hessian & gradgradcheck ---
    L_opp = torch.tensor([[-1e20, 1e20]], dtype=torch.float64, requires_grad=True)
    cv_opp = envelope_smooth_cvar_cinf(L_opp, p_tail=1.0 - (2.0**-53), tau=1.0)
    assert abs(float(cv_opp.detach()) - 11102.230246251567) / 11102.230246251567 <= 1e-11
    L_ce11 = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    cv_ce11 = envelope_smooth_cvar_cinf(L_ce11, p_tail=0.5, tau=1e308)
    g_ce11 = torch.autograd.grad(cv_ce11.sum(), L_ce11)[0]
    exp_ce11 = 1e308 * (2.0 * math.log(2.0))  # 1.3862943611198905e308
    assert math.isfinite(float(cv_ce11.detach()))
    assert abs(float(cv_ce11.detach()) - exp_ce11) / exp_ce11 <= 1e-13
    assert abs(float(g_ce11.sum()) - 1.0) <= 1e-12
    # P3-P1-3: Exact Hessian [[1,-1],[-1,1]]/8 at tied (0,0), p=0.5, tau=1 + native gradgradcheck!
    L_tie = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    cv_tie = envelope_smooth_cvar_cinf(L_tie, p_tail=0.5, tau=1.0)
    g_tie = torch.autograd.grad(cv_tie.sum(), L_tie, create_graph=True)[0]
    h_row0 = torch.autograd.grad(g_tie[0, 0], L_tie, retain_graph=True)[0][0]
    h_row1 = torch.autograd.grad(g_tie[0, 1], L_tie)[0][0]
    H_obs = torch.stack([h_row0, h_row1], dim=0)
    H_exp = torch.tensor([[1.0, -1.0], [-1.0, 1.0]], dtype=torch.float64) / 8.0
    assert float((H_obs - H_exp).abs().max()) <= 1e-13
    assert torch.autograd.gradgradcheck(
        lambda x: envelope_smooth_cvar_cinf(x, p_tail=0.5, tau=1.0),
        (L_tie.detach().clone().requires_grad_(True),),
        eps=1e-5,
        rtol=1e-4,
        atol=1e-6,
    )

    # --- P1-B5-14 & P3-P1-2: Zero Schur fallback, per-batch residual check, [1e308] SPD ---
    m_big = torch.tensor([[1e308]], dtype=torch.float64)
    m_big_v = _assert_sym_psd_fp64(m_big, "m_big", strict_pd=True)
    assert torch.isfinite(m_big_v).all() and float(m_big_v[0, 0]) == 1e308

    ow_wb = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=True, apply_box_projection=False, ridge_eps=0.0)
    )
    out_wb_neut = ow_wb(
        torch.tensor([[[1.0, -1.0]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.ones((1, 1, 2), dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.full((1, 2, 1), float(1 << 30), dtype=torch.float64),
        factor_F=torch.ones((1, 1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert torch.isfinite(out_wb_neut.weights).all()
    assert abs(float(out_wb_neut.weights[0, 0, 0].detach()) - 1.0) <= 1e-12

    ow_wb_nn = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(enforce_neutrality=False, apply_box_projection=False, ridge_eps=0.0)
    )
    # Batch member 0: factor B=2^30 cancelling r=2^60; member 1: huge factor-free peer r=2^100!
    b_fac2 = torch.zeros((2, 1, 1), dtype=torch.float64)
    b_fac2[0, 0, 0] = float(1 << 30)
    mu_b2 = torch.tensor([[[float(1 << 60) + 1.0]], [[float(1 << 100)]]], dtype=torch.float64)
    out_b2 = ow_wb_nn(
        mu_b2,
        torch.zeros((2, 1), dtype=torch.float64),
        sigma=torch.ones((2, 1, 1), dtype=torch.float64),
        sigma_is_full=False,
        factor_B=b_fac2,
        factor_F=torch.ones((2, 1, 1), dtype=torch.float64),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_b2.weights[0, 0, 0].detach()) - 1.0) <= 1e-12

    # --- P1-B5-15 & NEW-P1-1: Coordinate-scale slackness, 1e308 adjoint, 8-step halt + box 0.25 ---
    ow15 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=True,
            max_weight=1.0,
            gross_cap=10.0,
            ridge_eps=0.0,
        )
    )
    mu_15 = torch.tensor([[[2.0**-34, -1.0]]], dtype=torch.float64, requires_grad=True)
    out_15 = ow15(
        mu_15,
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.ones((1, 1, 2), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    g15 = torch.autograd.grad(out_15.weights[0, 0, 0], mu_15)[0]
    assert abs(float(g15[0, 0, 0]) - 1.0) <= 1e-12 and float(g15[0, 0, 1]) == 0.0

    # Overflow-free grad_Q with free w=1 and adjoint 1e308 -> exact finite -1e308!
    sig_big = torch.ones((1, 1, 1), dtype=torch.float64, requires_grad=True)
    out_big_adj = ow15(
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=sig_big,
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    # Directly verify _ImplicitBoxNeutralGrossQPFn backward on w=1, cotangent=1e308!
    from mars_titan.v15.tier_b.sota_decision_models import _ImplicitBoxNeutralGrossQPFn

    Q_adj = torch.ones((1, 1, 1), dtype=torch.float64, requires_grad=True)
    r_adj = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
    w_adj, _ = _ImplicitBoxNeutralGrossQPFn.apply(
        Q_adj,
        r_adj,
        torch.tensor([[[-2.0]]], dtype=torch.float64),
        torch.tensor([[[2.0]]], dtype=torch.float64),
        torch.tensor([[[1.0]]], dtype=torch.float64),
        False,
        10.0,
        True,
        None,
        None,
    )
    gQ_adj = torch.autograd.grad(
        w_adj, Q_adj, grad_outputs=torch.tensor([[[1e308]]], dtype=torch.float64)
    )[0]
    assert torch.isfinite(gQ_adj).all() and abs(float(gQ_adj[0, 0, 0]) - (-1e308)) / 1e308 <= 1e-12
    assert torch.isfinite(out_big_adj.weights).all()

    # NEW-P1-1: 8 steps, Q=I, mu=(8, 0..0), box 0.25 + 7 halts -> exact 0.25 & KKT catches 0.164!
    ow_n1 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=True,
            max_weight=0.25,
            gross_cap=1.0,
            ridge_eps=0.0,
        )
    )
    mu_n1 = torch.zeros((1, 8, 1), dtype=torch.float64)
    mu_n1[0, 0, 0] = 8.0
    vol_n1 = np.array([[1000.0]] + [[0.0]] * 7, dtype=np.float64)
    out_n1 = ow_n1(
        mu_n1,
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=torch.ones((1, 8, 1), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
        vol_raw=vol_n1,
    )
    assert float((out_n1.weights[0, :, 0].detach() - 0.25).abs().max()) <= 1e-14
    assert float(out_n1.kkt_stationarity_residual) <= 1e-13
    # Independent KKT verifier MUST catch suboptimal w=0.1640977710!
    kkt_subopt = _certify_ow_qp_kkt_independent_per_batch(
        torch.eye(8, dtype=torch.float64).unsqueeze(0),
        mu_n1.reshape(1, 8),
        torch.zeros((1, 8, 1), dtype=torch.float64),
        torch.full((1, 8, 1), 0.25, dtype=torch.float64),
        torch.full((1, 8, 1), 0.1640977710, dtype=torch.float64),
        market_neutral=False,
        gross_cap=1.0,
        trade_lo_tail=torch.zeros((1, 7, 1), dtype=torch.float64),
        trade_hi_tail=torch.zeros((1, 7, 1), dtype=torch.float64),
    )
    assert float(kkt_subopt[0]) > 0.8

    # --- P1-B5-16: Separate numerator/denominator mantissa-exponent E-process log update ---
    gov16 = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            e_return_lower_bound=2.0**-1000,
            e_return_upper_bound=2.0**1000,
            alpha_hurdle=0.0,
            e_nu_init=0.15,
        )
    )
    gov16.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.0,
        net_return=2.0**1000,
    )
    d16 = gov16.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    exp_log_inc = math.log(0.15) + 2000.0 * math.log(2.0)
    assert abs(d16.log_m_alpha - exp_log_inc) <= 1e-9

    # --- P1-B5-18: 65x65 C=2^54 / C+4 exact NashConv==2.0 & [-1e308,+1e308] rel gap==0.5 ---
    C54 = float(1 << 54)
    M65 = np.full((65, 65), C54, dtype=np.float64)
    M65[:, 1] = C54 + 4.0
    x65 = np.zeros(65, dtype=np.float64)
    x65[0] = 1.0
    y65 = np.zeros(65, dtype=np.float64)
    y65[0] = 0.5
    y65[1] = 0.5
    nc65 = verify_nash_conv_certificate(M65, x65, y65, max_nash_conv=10.0)
    assert abs(nc65 - 2.0) <= 1e-12
    with pytest.raises(ValueError, match="UNCONVERGED_NASH_EQUILIBRIUM"):
        verify_nash_conv_certificate(M65, x65, y65, max_nash_conv=1e-6)

    M_ext = np.array([[-1e308, 1e308]], dtype=np.float64)
    with pytest.raises(ValueError, match="UNCONVERGED_NASH_EQUILIBRIUM"):
        verify_nash_conv_certificate(
            M_ext, np.array([1.0]), np.array([0.5, 0.5]), max_nash_conv=None, max_nash_conv_rel=0.4
        )
    nc_ext = verify_nash_conv_certificate(
        M_ext, np.array([1.0]), np.array([0.5, 0.5]), max_nash_conv=None, max_nash_conv_rel=0.6
    )
    assert abs(nc_ext - 1e308) / 1e308 <= 1e-12

    # --- P1-B5-19 & P3-P1-5: Original-entry [[2^54, 1, 0]] Entropic Nash & one-sided baseline ---
    nash_l = DifferentiableEntropicNashLayer(tau=1.0)
    M19 = torch.tensor([[float(1 << 54), 1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    out19 = nash_l(M19)
    exp_y1 = 1.0 / (1.0 + math.e)
    exp_y2 = math.e / (1.0 + math.e)
    assert out19.equilibrium_certified is True
    assert float(out19.fixed_point_residual) <= 1e-14
    assert abs(float(out19.col_strategy[0].detach())) <= 1e-15
    assert abs(float(out19.col_strategy[1].detach()) - exp_y1) <= 1e-13
    assert abs(float(out19.col_strategy[2].detach()) - exp_y2) <= 1e-13
    # Passing bogus (0, 0.5, 0.5) as baseline MUST report true original-game residual ~0.23105858!
    out19_bogus = nash_l(
        M19.detach(),
        baseline_row=torch.tensor([1.0], dtype=torch.float64),
        baseline_col=torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64),
    )
    assert abs(float(out19_bogus.fixed_point_residual) - abs(0.5 - exp_y2)) <= 1e-12
    # P3-P1-5: One-sided baseline_row ONLY -> fresh enabled matches disabled on BOTH row & col!
    M_p5 = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    br_only = torch.tensor([0.25, 0.75], dtype=torch.float64)
    n_on5 = DifferentiableEntropicNashLayer(tau=1.0, enabled=True)
    n_off5 = DifferentiableEntropicNashLayer(tau=1.0, enabled=False)
    o_on5 = n_on5(M_p5, baseline_row=br_only)
    o_off5 = n_off5(M_p5, baseline_row=br_only)
    assert float((o_on5.row_strategy.detach() - o_off5.row_strategy.detach()).abs().max()) == 0.0
    assert float((o_on5.col_strategy.detach() - o_off5.col_strategy.detach()).abs().max()) == 0.0
    assert float((o_on5.col_strategy.detach() - 0.5).abs().max()) == 0.0

    # --- P3-P1-4: Mixed US+CN settlement rules + Tier A board-lot ledger boundary validator ---
    ow_mix = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=False,
            max_weight=0.5,
            gross_cap=1.0,
            ridge_eps=0.0,
            partition_gross_budgets={pcode_us: 0.5, pcode_cn: 0.5},
        )
    )
    out_mix_mkt = ow_mix(
        torch.tensor([[[-0.125, -0.125]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.ones((1, 1, 2), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
        is_cn_t1=False,  # CN peer STILL enforces T+1 while US peer CAN short -0.125!
        asset_markets=[MarketId.US_EQ, MarketId.CN_A],
        asset_instruments=[InstrumentType.SINGLE_STOCK_US, InstrumentType.SINGLE_STOCK_CN],
    )
    assert abs(float(out_mix_mkt.weights[0, 0, 0].detach()) - (-0.125)) <= 1e-12
    assert float(out_mix_mkt.weights[0, 0, 1].detach()) == 0.0
    # Ledger boundary: 0.0125 buy at NAV 10,000 and price 10 == 12.5 shares -> rejected (< 100 lot!)
    with pytest.raises(ValueError, match="EXCHANGE_LAW_LOT_VIOLATION"):
        validate_executable_trade_quantities(
            [0.0125], nav=10_000.0, prices=[10.0], asset_markets=[MarketId.CN_A], strict=True
        )
    val_soft = validate_executable_trade_quantities(
        [0.0125], nav=10_000.0, prices=[10.0], asset_markets=[MarketId.CN_A], strict=False
    )
    assert isinstance(val_soft, ExecutableTradeValidationResult) and (not val_soft.all_valid)
    assert val_soft.rejected_indices == (0,) and int(val_soft.executable_qty_micro[0]) == 0
    val_ok = validate_executable_trade_quantities(
        [0.10], nav=10_000.0, prices=[10.0], asset_markets=[MarketId.CN_A], strict=True
    )
    assert val_ok.all_valid and int(val_ok.executable_qty_micro[0]) == 100_000_000

    # --- P3-P1-6: Zero-mass Kelly atoms (max_abs_log_quantile=500, p_ruin=1, rec=0 -> finite) ---
    sk_p6 = DistributionalSpectralKellyHead(
        SpectralKellyConfig(max_abs_log_quantile=500.0, enabled=True)
    )
    q_hi = torch.linspace(390.0, 410.0, NUM_CANONICAL_QUANTILES, dtype=torch.float64).view(1, 1, -1)
    base_s6 = torch.tensor([[0.25]], dtype=torch.float64)
    out_sk6 = sk_p6(
        q_hi,
        base_s6,
        p_ruin=torch.ones((1, 1), dtype=torch.float64),
        ruin_recovery_factor=torch.zeros((1, 1), dtype=torch.float64),
    )
    assert torch.isfinite(out_sk6.score_out).all()
    assert float((out_sk6.score_out.detach() - base_s6).abs().max()) == 0.0

    # --- P3-P1-7: Proximal fixed point at z=w_prev=0, eta_impact32=1.3e308 -> exact 0.0, grad 1 ---
    z_p7 = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    wp_p7 = torch.tensor([[0.0]], dtype=torch.float64)
    y_p7 = smooth_prox_l1_impact32(z_p7, wp_p7, c_l1=0.0, eta_impact32=1.3e308)
    g_p7 = torch.autograd.grad(y_p7.sum(), z_p7)[0]
    assert float(y_p7.detach()) == 0.0 and torch.isfinite(g_p7).all()

    # --- P3-P1-9: Reject negative trading friction rates ---
    dfl_neg = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig())
    with pytest.raises(ValueError, match="NONNEGATIVE_TRADING_COST_REQUIRED"):
        dfl_neg(sc2, r2, linear_cost_rate=-1.0, impact_kappa=0.0)
    with pytest.raises(ValueError, match="NONNEGATIVE_TRADING_COST_REQUIRED"):
        dfl_neg(sc2, r2, linear_cost_rate=0.0, impact_kappa=-0.05)

    # --- P2-B5-5: FP32 CCCA absorbs cast rounding error into r_alpha_comp (residual == 0.0!) ---
    dfl_f32 = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=False,
            max_weight=1.0,
            gross_cap=1.0,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
            ow_lambda=0.0,
            ow_self_impact_lambda=0.0,
        )
    )
    out_f32_ccca = dfl_f32(
        torch.tensor([[[2.0]]], dtype=torch.float32),
        torch.tensor([[[1.0]]], dtype=torch.float32),
        baseline_weights=torch.tensor([[[float(1 << 25)]]], dtype=torch.float32),
        linear_cost_rate=0.0,
        impact_kappa=0.0,
    )
    assert out_f32_ccca.r_alpha.dtype == torch.float32
    assert (
        out_f32_ccca.r_alpha_comp is not None and out_f32_ccca.r_alpha_comp.dtype == torch.float32
    )
    assert float(out_f32_ccca.net_returns[0, 0].detach()) == 1.0
    assert float(out_f32_ccca.r_beta[0, 0].detach()) == float(1 << 25)
    assert float(out_f32_ccca.r_alpha[0, 0].detach()) == -float(1 << 25)
    assert float(out_f32_ccca.r_alpha_comp[0, 0].detach()) == 1.0
    assert float(out_f32_ccca.ccca_max_residual.detach()) == 0.0

    # --- P2-B5-6: Subnormal score_l2_anchor=2^-1074 with 4 unit scores preserves 2^-1074! ---
    sub_min = 2.0**-1074
    dfl_sub = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(
            market_neutral=False,
            sharpe_weight=0.0,
            cvar_weight=0.0,
            turnover_weight=0.0,
            pfyl_weight=0.0,
            score_l2_anchor=sub_min,
            prox_l1_inertia=0.0,
            prox_impact32_inertia=0.0,
        )
    )
    out_sub = dfl_sub(
        torch.ones((1, 1, 4), dtype=torch.float64),
        torch.zeros((1, 1, 4), dtype=torch.float64),
        linear_cost_rate=0.0,
        impact_kappa=0.0,
    )
    assert float(out_sub.total_loss.detach()) == sub_min

    # --- NEW-P2-2: Real TorchDispatchMode zero-host-sync trace inside numerical inner loops! ---
    class _HostSyncTracer(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.sync_ops: list[str] = []

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            name = str(func)
            if "_local_scalar_dense" in name or "item" in name:
                self.sync_ops.append(name)
            return func(*args, **(kwargs or {}))

    z_tr = torch.tensor([[0.8, -0.2, 0.3, -0.9]], dtype=torch.float64)
    lo_tr = torch.full((1, 4), -0.3, dtype=torch.float64)
    hi_tr = torch.full((1, 4), 0.3, dtype=torch.float64)
    with _HostSyncTracer() as tr_proj:
        _ = _project_box_neutral_gross_nosync(
            z_tr,
            lo_tr,
            hi_tr,
            market_neutral=True,
            tgt64=torch.zeros((1, 1), dtype=torch.float64),
            gcap64=torch.full((1, 1), 0.5, dtype=torch.float64),
        )
    assert tr_proj.sync_ops == []

    # Precomputed hold-plan Dykstra sweep inside _project_ow_feasible_batch -> ZERO host syncs!
    avg_m = torch.full((1, 2, 3, 3), 1.0 / 3.0, dtype=torch.float64)
    lo_d3 = torch.full((1, 3, 2), -0.3, dtype=torch.float64)
    hi_d3 = torch.full((1, 3, 2), 0.3, dtype=torch.float64)
    with _HostSyncTracer() as tr_dyk:
        _ = _project_ow_feasible_batch(
            torch.tensor([[[0.5, -0.5], [0.1, -0.1], [0.0, 0.0]]], dtype=torch.float64),
            lo_d3,
            hi_d3,
            market_neutral=True,
            gross_cap=0.5,
            strict_feasibility=False,
            trade_lo_tail=torch.zeros((1, 2, 2), dtype=torch.float64),
            trade_hi_tail=torch.zeros((1, 2, 2), dtype=torch.float64),
            precomputed_hold_plan=(avg_m, lo_d3, hi_d3, False, False),
        )
    assert tr_dyk.sync_ops == []

    # Entropic Nash damped Newton stage -> ZERO host syncs!
    M_nt = torch.tensor(
        [[[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]], dtype=torch.float64
    )
    eye3 = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    with _HostSyncTracer() as tr_newt:
        _ = _ImplicitEntropicNashFn._damped_newton_stage(
            M_nt,
            M_nt.transpose(-1, -2).contiguous(),
            torch.zeros((1, 3), dtype=torch.float64),
            torch.zeros((1, 3), dtype=torch.float64),
            0.5,
            6,
            eye3,
            eye3,
        )
    assert tr_newt.sync_ops == []

    # --- P3-P2-1: OW expected_objective includes ridge (matches Q), economic_objective separate ---
    ow_r = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            apply_box_projection=False,
            ridge_eps=1.0,
        )
    )
    out_r = ow_r(
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=torch.ones((1, 1, 1), dtype=torch.float64),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_r.weights[0, 0, 0].detach()) - 0.5) <= 1e-14
    assert abs(float(out_r.expected_objective.detach()) - (-0.25)) <= 1e-14
    assert out_r.economic_objective is not None
    assert abs(float(out_r.economic_objective.detach()) - (-0.375)) <= 1e-14


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    shift=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
    tau_exp=st.integers(min_value=-2, max_value=200),
    p_tail=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    eta_exp=st.integers(min_value=0, max_value=307),
)
def test_prop_pass3_cvar_hessian_extreme_tau_and_prox_fixed_point(
    shift: float, tau_exp: int, p_tail: float, eta_exp: int
) -> None:
    """Bug-to-Property (#1694, P1-B5-11, CE-B5-11, P3-P1-3, P3-P1-7): extreme tau & Hessian."""
    tau = 10.0**tau_exp
    L_const = torch.tensor([[shift]], dtype=torch.float64, requires_grad=True)
    cv = envelope_smooth_cvar_cinf(L_const, p_tail=p_tail, tau=tau)
    g = torch.autograd.grad(cv.sum(), L_const)[0]
    assert torch.isfinite(cv).all() and torch.isfinite(g).all()
    assert abs(float(g.sum()) - 1.0) <= 1e-11

    # Tied 2-atom Hessian symmetry & positive semidefiniteness at arbitrary shift
    L_t = torch.tensor([[shift, shift]], dtype=torch.float64, requires_grad=True)
    cv_t = envelope_smooth_cvar_cinf(L_t, p_tail=p_tail, tau=1.0)
    g_t = torch.autograd.grad(cv_t.sum(), L_t, create_graph=True)[0]
    h0 = torch.autograd.grad(g_t[0, 0], L_t, retain_graph=True)[0][0]
    h1 = torch.autograd.grad(g_t[0, 1], L_t)[0][0]
    assert abs(float(h0[0] + h0[1])) <= 1e-12
    assert abs(float(h0[1] - h1[0])) <= 1e-12
    assert float(h0[0]) > 0.0

    # Proximal fixed point z == w_prev stays exact & finite up to eta = 1e307!
    z0 = torch.tensor([[0.0]], dtype=torch.float64, requires_grad=True)
    y0 = smooth_prox_l1_impact32(z0, torch.zeros_like(z0), c_l1=0.0, eta_impact32=10.0**eta_exp)
    g0 = torch.autograd.grad(y0.sum(), z0)[0]
    assert float(y0.detach()) == 0.0 and torch.isfinite(g0).all()


@settings(max_examples=15, derandomize=True, deadline=None, database=None)
@given(
    n_dim=st.integers(min_value=65, max_value=80),
    delta=st.floats(min_value=2.0, max_value=16.0, allow_nan=False, allow_infinity=False),
    c_val=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    br0=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
)
def test_prop_pass3_large_matrix_nash_conv_and_orig_entropic_nash(
    n_dim: int, delta: float, c_val: float, br0: float
) -> None:
    """Bug-to-Property (#1694, P1-B5-18, P1-B5-19, P3-P1-5): large DD NashConv & orig Nash."""
    C54 = float(1 << 54)
    # ULP at 2^54 is 4.0, so multiples of 4.0 are exact in binary64!
    d_int = float(int(delta) * 4)
    M = np.full((n_dim, n_dim), C54, dtype=np.float64)
    M[:, 1] = C54 + d_int
    x = np.zeros(n_dim, dtype=np.float64)
    x[0] = 1.0
    y = np.zeros(n_dim, dtype=np.float64)
    y[0] = 0.5
    y[1] = 0.5
    nc = verify_nash_conv_certificate(M, x, y, max_nash_conv=1e4)
    assert abs(nc - 0.5 * d_int) <= 1e-11

    # Original-entry 1-row entropic Nash preserves small difference next to 2^54!
    M1 = torch.tensor([[C54, c_val, 0.0]], dtype=torch.float64)
    out1 = DifferentiableEntropicNashLayer(tau=1.0)(M1)
    assert out1.equilibrium_certified and float(out1.fixed_point_residual) <= 1e-13
    ref_y = torch.softmax(torch.tensor([-c_val, 0.0], dtype=torch.float64), dim=0)
    assert float((out1.col_strategy[1:].detach() - ref_y).abs().max()) <= 1e-12

    # One-sided baseline step-0 parity for arbitrary baseline_row
    M2 = torch.tensor([[0.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    br = torch.tensor([br0, 1.0 - br0], dtype=torch.float64)
    on2 = DifferentiableEntropicNashLayer(tau=1.0, enabled=True)(M2, baseline_row=br)
    off2 = DifferentiableEntropicNashLayer(tau=1.0, enabled=False)(M2, baseline_row=br)
    assert float((on2.row_strategy.detach() - off2.row_strategy.detach()).abs().max()) == 0.0
    assert float((on2.col_strategy.detach() - off2.col_strategy.detach()).abs().max()) == 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    exp_lo=st.integers(min_value=-900, max_value=-100),
    exp_hi=st.integers(min_value=100, max_value=900),
    nu=st.floats(min_value=0.05, max_value=0.45, allow_nan=False, allow_infinity=False),
    loss_diff=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass3_governor_mant_exp_backdate_and_adahedge_support(
    exp_lo: int, exp_hi: int, nu: float, loss_diff: float
) -> None:
    """Bug-to-Property (#1694, P3-P0-1, P1-B5-16, P3-P1-8): mantissa-exp log E & support gap."""
    gov = ConformalDecisionEValueGovernor(
        ConformalEValueConfig(
            e_return_lower_bound=math.ldexp(1.0, exp_lo),
            e_return_upper_bound=math.ldexp(1.0, exp_hi),
            alpha_hurdle=0.0,
            e_nu_init=nu,
        )
    )
    gov.submit_outcome(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=TS_2023_06_01,
        matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        decision_loss=0.0,
        net_return=math.ldexp(1.0, exp_hi),
    )
    dec = gov.step(
        MarketId.US_EQ,
        InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=TS_2023_06_01 + TS_DAY_NS,
        killswitch_gross_cap=1.0,
    )
    exp_inc = math.log(nu) + float(exp_hi - exp_lo) * math.log(2.0)
    assert math.isfinite(dec.log_m_alpha) and abs(dec.log_m_alpha - exp_inc) <= 1e-8

    # Backdated unissued submission strictly rejected after advancing clock!
    with pytest.raises(ValueError, match="BACKDATED_OUTCOME_SUBMISSION_REJECTED"):
        gov.submit_outcome(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=TS_2023_06_01,
            matured_ts_ns=TS_2023_06_01 + TS_DAY_NS,
            decision_loss=0.0,
            net_return=0.0,
        )

    # AdaHedge mixability gap ignores zero-weight expert regardless of loss magnitude!
    _h_g, gap = _adahedge_mixability_gap_fp64(
        np.array([0.0, 0.5, 0.5], dtype=np.float64),
        np.array([-1e6, 1000.0, 1000.0 + loss_diff], dtype=np.float64),
        1.0,
    )
    exact_gap = math.log(math.cosh(0.5 * loss_diff))
    assert abs(gap - exact_gap) <= 1e-11


def test_astra_pass4_all_2_p0_8_p1_2_p2_closed() -> None:
    """Exact regression suite closing ALL 12 Pass 4 findings (2 P0 + 8 P1 + 2 P2)."""
    from torch.utils._python_dispatch import TorchDispatchMode

    from mars_titan.v15.tier_b.sota_decision_models import (
        _ExactWhitenedFactorSolveFn,
        _ImplicitBoxNeutralGrossQPFn,
        _solve_ow_qp_admm_nosync,
    )

    # --- 1. P0-B5-6 & NEW-P1-1: Asymmetric tail-halt / LIMIT_UP QPs (FP64+FP32) + FP32 box_res ---
    ow_h4 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=True,
            max_weight=0.5,
            gross_cap=0.3,
            ridge_eps=0.0,
        )
    )
    for dt in (torch.float64, torch.float32):
        tol_w = 1e-6 if dt == torch.float32 else 1e-13
        # H4-zero-opt
        o1 = ow_h4(
            torch.tensor([[[0.2, 0.15], [0.0, 0.5]]], dtype=dt),
            torch.zeros((1, 2), dtype=dt),
            sigma=torch.ones((1, 2, 2), dtype=dt),
            sigma_is_full=False,
            ow_lambda=0.0,
            gamma_temp=0.0,
            vol_raw=np.array([[[1000.0, 1000.0], [0.0, 1000.0]]]),
        )
        assert float(o1.trades[0, 1, 0].detach()) == 0.0
        assert float(o1.kkt_stationarity_residual) <= 1e-12
        # H4-interior (a* = 0.1)
        o2 = ow_h4(
            torch.tensor([[[0.5, 0.15], [0.0, 0.5]]], dtype=dt),
            torch.zeros((1, 2), dtype=dt),
            sigma=torch.ones((1, 2, 2), dtype=dt),
            sigma_is_full=False,
            ow_lambda=0.0,
            gamma_temp=0.0,
            vol_raw=np.array([[[1000.0, 1000.0], [0.0, 1000.0]]]),
        )
        assert float(o2.trades[0, 1, 0].detach()) == 0.0
        assert abs(float(o2.weights[0, 0, 0].detach()) - 0.1) <= tol_w
        assert float(o2.kkt_stationarity_residual) <= 1e-12
        # H4-3step (a* = 0.01)
        o3 = ow_h4(
            torch.tensor([[[0.35, 0.15], [0.0, 0.5], [0.0, 0.4]]], dtype=dt),
            torch.zeros((1, 2), dtype=dt),
            sigma=torch.ones((1, 3, 2), dtype=dt),
            sigma_is_full=False,
            ow_lambda=0.0,
            gamma_temp=0.0,
            vol_raw=np.array([[[1000.0, 1000.0], [0.0, 1000.0], [0.0, 1000.0]]]),
        )
        assert float(o3.trades[0, 1, 0].detach()) == 0.0
        assert float(o3.trades[0, 2, 0].detach()) == 0.0
        assert abs(float(o3.weights[0, 0, 0].detach()) - 0.01) <= tol_w
        assert float(o3.kkt_stationarity_residual) <= 1e-12
        # H4-LIMIT_UP (a* = 0.2375)
        tb_lu = np.zeros((1, 2, 2), dtype=np.uint32)
        tb_lu[0, 1, 0] = int(TradabilityBit.LIMIT_UP)
        o4 = ow_h4(
            torch.tensor([[[0.2, 0.15], [0.8, 0.5]]], dtype=dt),
            torch.zeros((1, 2), dtype=dt),
            sigma=torch.ones((1, 2, 2), dtype=dt),
            sigma_is_full=False,
            ow_lambda=0.0,
            gamma_temp=0.0,
            tradability_bits=tb_lu,
        )
        assert float(o4.trades[0, 1, 0].detach()) <= 0.0
        assert abs(float(o4.weights[0, 0, 0].detach()) - 0.2375) <= tol_w
        assert float(o4.kkt_stationarity_residual) <= 1e-12

    # FP32 truthful published max_box_residual certification
    ow_f32_box = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=True,
            max_weight=0.2,
            gross_cap=1.0,
            ridge_eps=0.0,
        )
    )
    ob = ow_f32_box(
        torch.tensor([[[10.0]]], dtype=torch.float32),
        torch.zeros((1, 1), dtype=torch.float32),
        sigma=torch.ones((1, 1, 1), dtype=torch.float32),
        sigma_is_full=False,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    true_bv = max(0.0, float(ob.weights.detach().to(torch.float64)[0, 0, 0]) - 0.2)
    assert abs(float(ob.max_box_residual) - true_bv) <= 1e-15 and float(ob.max_box_residual) > 2e-9

    # Direct gradcheck + zero-host-sync TorchDispatchMode on new ADMM tail-halt QP solver
    Q_t = torch.eye(4, dtype=torch.float64).unsqueeze(0)
    lo_t = torch.zeros((1, 2, 2), dtype=torch.float64)
    hi_t = torch.full((1, 2, 2), 0.5, dtype=torch.float64)
    tl_t = torch.tensor([[[0.0, -1e9]]], dtype=torch.float64)
    th_t = torch.tensor([[[0.0, 1e9]]], dtype=torch.float64)
    r_h4 = torch.tensor([[0.5, 0.15, 0.0, 0.5]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda rr: _ImplicitBoxNeutralGrossQPFn.apply(
            Q_t,
            rr,
            lo_t,
            hi_t,
            torch.zeros((1, 2, 2), dtype=torch.float64),
            False,
            0.3,
            True,
            tl_t,
            th_t,
        )[0],
        (r_h4,),
        rtol=1e-4,
        atol=1e-6,
    )

    class _SyncTracerP4(TorchDispatchMode):
        def __init__(self) -> None:
            super().__init__()
            self.syncs: list[str] = []

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            s = str(func)
            if "_local_scalar_dense" in s or "item" in s:
                self.syncs.append(s)
            return func(*args, **(kwargs or {}))

    with _SyncTracerP4() as tr_admm:
        _ = _solve_ow_qp_admm_nosync(
            Q_t,
            r_h4.detach(),
            lo_t,
            hi_t,
            market_neutral=False,
            gross_cap=0.3,
            trade_lo_tail=tl_t,
            trade_hi_tail=th_t,
            x_init=torch.zeros((1, 4), dtype=torch.float64),
            lam_min_b=torch.ones(1, dtype=torch.float64),
            lam_max_b=torch.ones(1, dtype=torch.float64),
            n_iters=100,
        )
    assert tr_admm.syncs == []

    # --- 2. NEW-P0-1: DFL enabled=False held-inventory rejection (t=0 & t>=1) & mixed-dtype ---
    base_lo = DifferentiableDFLPortfolioLayer(market_neutral=False, max_weight=0.5, gross_cap=1.0)
    dfl_off_wrap = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(enabled=False, market_neutral=False, max_weight=0.5, gross_cap=1.0),
        base_dfl=base_lo,
    )
    with pytest.raises(ValueError, match="HELD_INVENTORY_ON_INACTIVE_SLOT"):
        dfl_off_wrap(
            torch.tensor([[[0.5, 0.5]]], dtype=torch.float64),
            torch.tensor([[[0.01, 0.01]]], dtype=torch.float64),
            prev_weights=torch.tensor([[0.125, 0.0]], dtype=torch.float64),
            active_asset_mask=torch.tensor([[[False, True]]]),
        )
    out_mix_off = dfl_off_wrap(
        torch.tensor([[[0.5]]], dtype=torch.float32),
        torch.tensor([[[0.01]]], dtype=torch.float32),
        prev_weights=torch.tensor([[0.2]], dtype=torch.float64),
        tradable_mask=torch.tensor([[[False]]]),
    )
    assert out_mix_off.weights.dtype == torch.float64
    assert float(out_mix_off.weights[0, 0, 0].detach()) == 0.2
    assert float(out_mix_off.trades[0, 0, 0].detach()) == 0.0
    assert float(out_mix_off.max_box_residual) == 0.0

    dfl_off_solo = SmoothProximalFactorNeutralDFLLayer(
        ProximalDFLConfig(enabled=False, market_neutral=True, max_weight=0.5, gross_cap=1.0)
    )
    with pytest.raises(ValueError, match="HELD_INVENTORY_ON_INACTIVE_SLOT"):
        dfl_off_solo.project_trajectory(
            torch.tensor([[[0.1, -0.1], [0.2, -0.2]]], dtype=torch.float64),
            prev_weights=torch.tensor([[0.125, -0.125]], dtype=torch.float64),
            active_asset_mask=torch.tensor([[[True, True], [False, True]]]),
        )

    # --- 3. P1-B5-2: AdaHedgeFusionBridge smooth zero-variance finite gradients ---
    bridge = AdaHedgeFusionBridge(enabled=True)
    with torch.no_grad():
        bridge.out_proj.weight.fill_(0.1)
    for s_val, w_val in (
        ([[1.0, 1.0]], [[0.5, 0.5]]),
        ([[0.0, 0.0]], [[0.5, 0.5]]),
        ([[1e200, 0.0]], [[0.0, 1.0]]),
    ):
        s_t = torch.tensor(s_val, dtype=torch.float64, requires_grad=True)
        w_t = torch.tensor(w_val, dtype=torch.float64, requires_grad=True)
        out_b = bridge(s_t, w_t)
        (out_b.fused_score.sum() + out_b.disagreement_std.sum()).backward()
        assert s_t.grad is not None and torch.isfinite(s_t.grad).all()
        assert w_t.grad is not None and torch.isfinite(w_t.grad).all()

    # --- 4. P3-P1-6: DistributionalSpectralKellyHead finite grads at p_ruin=1.0 (fresh+trained) ---
    for trained in (False, True):
        sk = DistributionalSpectralKellyHead(
            SpectralKellyConfig(max_abs_log_quantile=500.0, enabled=True)
        )
        if trained:
            with torch.no_grad():
                sk.out_proj.weight.fill_(0.05)
        q_hi = (
            torch.linspace(390.0, 410.0, NUM_CANONICAL_QUANTILES, dtype=torch.float64)
            .view(1, 1, -1)
            .requires_grad_(True)
        )
        bs = torch.tensor([[0.1]], dtype=torch.float64, requires_grad=True)
        pr = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        rc = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
        o_sk = sk(q_hi, bs, p_ruin=pr, ruin_recovery_factor=rc)
        (o_sk.score_out.sum() + o_sk.dist_variance.sum()).backward()
        assert pr.grad is not None and torch.isfinite(pr.grad).all()
        assert rc.grad is not None and torch.isfinite(rc.grad).all()
        assert q_hi.grad is not None and torch.isfinite(q_hi.grad).all()

    # --- 5. P1-B5-6: AdaHedge partial-argument backdate bypass blocked ---
    agg = CausalAdaHedgeFixedShareAggregator(
        AdaHedgeConfig(alpha_share=0.0, member_names=("F1", "F2"))
    )
    agg.submit_feedback(
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        emit_ts_ns=150,
        matured_ts_ns=200,
        losses=[0.0, 2.0],
    )
    agg.drain_matured(
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        decision_ts_ns=200,
    )
    with pytest.raises(ValueError, match="BACKDATED_SUBMISSION_WITHOUT_ISSUANCE_RECORD"):
        agg.submit_feedback(
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=100,
            matured_ts_ns=200,
            losses=[0.0, 2.0],
            issued_eta=float("inf"),
        )
    with pytest.raises(ValueError, match="BACKDATED_SUBMISSION_WITHOUT_ISSUANCE_RECORD"):
        agg.submit_feedback(
            market_id=MarketId.US_EQ,
            instrument_type=InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=100,
            matured_ts_ns=200,
            losses=[0.0, 2.0],
            issued_weights=[0.5, 0.5],
        )

    # --- 6. P1-B5-8: Neutralize backward 1e200, 65 cols, & A=2^100 d=2^-45 non-pow2 ---
    s1 = torch.tensor([[1e200, -1e200, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    b1 = torch.tensor([[[1.0], [2.0], [3.0], [4.0]]], dtype=torch.float64, requires_grad=True)
    y1 = differentiable_factor_neutralize_fp64(s1, b1, ridge_lambda=1.0)
    _gs1, gb1 = torch.autograd.grad(y1, (s1, b1), grad_outputs=torch.full_like(y1, 1e200))
    assert torch.isfinite(gb1).all() and float(gb1.abs().max()) == 0.0

    s2 = torch.tensor([[1e200, -1e200]], dtype=torch.float64, requires_grad=True)
    b2 = torch.tensor([[[1e200], [-1e200]]], dtype=torch.float64, requires_grad=True)
    y2 = differentiable_factor_neutralize_fp64(s2, b2, ridge_lambda=1.0)
    _gs2, gb2 = torch.autograd.grad(
        y2, (s2, b2), grad_outputs=torch.tensor([[1e200, -1e200]], dtype=torch.float64)
    )
    assert torch.isfinite(gb2).all()

    a50 = float(1 << 50)
    d34 = 2.0**-34
    u_vec = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    v_vec = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    cols65 = [a50 * (u_vec + d34 * v_vec), a50 * (u_vec - d34 * v_vec)] + [
        a50 * u_vec for _ in range(63)
    ]
    r65 = differentiable_factor_neutralize_fp64(
        v_vec.unsqueeze(0), torch.stack(cols65, dim=-1).unsqueeze(0), ridge_lambda=1.0
    )
    exact65 = 1.0 / (1.0 + 8.0 * (a50 * d34) ** 2)
    assert abs(float(r65[0, 0]) - exact65) / exact65 <= 1e-13

    a100 = float(1 << 100)
    d45 = 2.0**-45
    u_np = torch.tensor([1.0, 2.0, -1.0, -2.0], dtype=torch.float64)
    v_np = torch.tensor([2.0, -1.0, -2.0, 1.0], dtype=torch.float64)
    b_np = torch.stack([a100 * (u_np + d45 * v_np), a100 * (u_np - d45 * v_np)], dim=-1)
    r_np = differentiable_factor_neutralize_fp64(
        v_np.unsqueeze(0), b_np.unsqueeze(0), ridge_lambda=1.0
    )
    exact_np = v_np / (1.0 + 2.0 * float((v_np * v_np).sum()) * (a100 * d45) ** 2)
    assert float((r_np[0] - exact_np).abs().max() / exact_np.abs().max()) <= 1e-14

    # --- 7. P1-B5-14 & P4-P2-2: OW Woodbury exact whitened factor solver + gradcheck ---
    ow_w1 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=False, apply_box_projection=False, ridge_eps=0.0
        )
    )
    fb_2 = torch.tensor(
        [[[float(1 << 30)], [float(1 << 30)]]], dtype=torch.float64, requires_grad=True
    )
    ff_1 = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
    o_w1 = ow_w1(
        torch.tensor([[[1.0, 1.0]]], dtype=torch.float64),
        torch.zeros((1, 2), dtype=torch.float64),
        sigma=torch.ones((1, 1, 2), dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_2,
        factor_F=ff_1,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    exact_w1 = 1.0 / (1.0 + 2.0 * float(1 << 60))
    exact_gb = -4.0 * float(1 << 30) * (exact_w1**2)
    exact_gf = -4.0 * float(1 << 60) * (exact_w1**2)
    assert abs(float(o_w1.weights[0, 0, 0].detach()) - exact_w1) / exact_w1 <= 1e-14
    o_w1.weights.sum().backward()
    assert (
        fb_2.grad is not None and abs(float(fb_2.grad[0, 0, 0]) - exact_gb) / abs(exact_gb) <= 1e-14
    )
    assert (
        ff_1.grad is not None and abs(float(ff_1.grad[0, 0, 0]) - exact_gf) / abs(exact_gf) <= 1e-14
    )

    ow_w2 = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0, enforce_neutrality=True, apply_box_projection=False, ridge_eps=0.0
        )
    )
    fb_1 = torch.tensor([[[float(1 << 30)]]], dtype=torch.float64, requires_grad=True)
    ff_1b = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
    o_w2 = ow_w2(
        torch.tensor([[[1.0]]], dtype=torch.float64),
        torch.zeros((1, 1), dtype=torch.float64),
        sigma=torch.ones((1, 1, 1), dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_1,
        factor_F=ff_1b,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert float(o_w2.weights[0, 0, 0].detach()) == 0.0
    o_w2.weights.sum().backward()
    assert (
        fb_1.grad is not None
        and torch.isfinite(fb_1.grad).all()
        and float(fb_1.grad.abs().max()) == 0.0
    )

    # Full multi-horizon gradcheck on _ExactWhitenedFactorSolveFn (neut=False & True)
    with torch.random.fork_rng():
        torch.manual_seed(1542)
        ma = torch.randn(3, 2, 2, dtype=torch.float64)
        a_gc = (ma @ ma.transpose(-1, -2) + 1.5 * torch.eye(2, dtype=torch.float64)).requires_grad_(
            True
        )
        r_gc = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
        fb_gc = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
        mf = torch.randn(2, 2, dtype=torch.float64)
        ff_gc = (mf @ mf.T + 1.2 * torch.eye(2, dtype=torch.float64)).requires_grad_(True)
    for neut_gc in (False, True):
        assert torch.autograd.gradcheck(
            lambda aa, rr, bb, ff, _n=neut_gc: _ExactWhitenedFactorSolveFn.apply(
                aa, rr, bb, ff, 1.3, _n
            ),
            (a_gc, r_gc, fb_gc, ff_gc),
            rtol=1e-4,
            atol=1e-6,
        )

    # --- 8. P1-B5-18: PDCFRPlusPSROMetaSolver unshifted 2x3 games at 2^55 & 2^100 ---
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(target_nash_conv=1e-6))
    for exp_p in (55, 100):
        big = float(1 << exp_p)
        s_sad = solver.solve(np.array([[big, 1.0, 0.0], [big, 1.0, 0.0]], dtype=np.float64))
        assert s_sad.converged and s_sad.nash_conv == 0.0 and float(s_sad.col_strategy[2]) == 1.0
        s_mix = solver.solve(np.array([[big, 1.0, 0.0], [big, 0.0, 1.0]], dtype=np.float64))
        assert s_mix.converged and s_mix.nash_conv <= 1e-12 and abs(s_mix.game_value - 0.5) <= 1e-12

    # --- 9. P3-P1-3: _ImplicitCVaRWeightsFn inactive-NaN isolation & p=1e-310 O(1) Hessian ---
    x_inact = torch.tensor([[0.0, 2000.0, 2000.0]], dtype=torch.float64, requires_grad=True)
    y_inact = envelope_smooth_cvar_cinf(x_inact, p_tail=0.5, tau=1.0)
    g_inact = torch.autograd.grad(y_inact.sum(), x_inact, create_graph=True)[0]
    h_inact = torch.autograd.grad(
        g_inact,
        x_inact,
        grad_outputs=torch.tensor([[float("nan"), 1.0, 0.0]], dtype=torch.float64),
        retain_graph=True,
    )[0]
    h_clean = torch.autograd.grad(
        g_inact,
        x_inact,
        grad_outputs=torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64),
    )[0]
    assert torch.isfinite(h_inact).all() and float((h_inact - h_clean).abs().max()) == 0.0

    x_p310 = torch.tensor([[0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    y_p310 = envelope_smooth_cvar_cinf(x_p310, p_tail=1e-310, tau=1.0)
    g_p310 = torch.autograd.grad(y_p310.sum(), x_p310, create_graph=True)[0]
    h_p310 = torch.autograd.grad(g_p310[0, 0], x_p310)[0]
    assert abs(float(h_p310[0, 0]) - 0.25) <= 1e-11 and abs(float(h_p310[0, 1]) + 0.25) <= 1e-11

    # --- 10. P4-P2-1: All 6 secondary optional Tensor args strictly reject bfloat16 (#1934) ---
    bf16 = torch.tensor([0.5], dtype=torch.bfloat16)
    dfl_chk = SmoothProximalFactorNeutralDFLLayer(ProximalDFLConfig())
    for fn_bf16 in (
        lambda: build_ow_kernel_matrix(2, bf16),
        lambda: validate_executable_trade_quantities(
            bf16, prices=[10.0], nav=1000.0, asset_markets=[MarketId.US_EQ]
        ),
        lambda: validate_executable_trade_quantities(
            [0.1], prices=bf16, nav=1000.0, asset_markets=[MarketId.US_EQ]
        ),
        lambda: smooth_prox_l1_impact32(torch.zeros((1, 1)), torch.zeros((1, 1)), c_l1=bf16),
        lambda: smooth_prox_l1_impact32(
            torch.zeros((1, 1)), torch.zeros((1, 1)), eta_impact32=bf16
        ),
        lambda: project_box_neutral_gross_exact(
            torch.zeros((1, 2)), -torch.ones((1, 2)), torch.ones((1, 2)), target_sum=bf16
        ),
        lambda: project_box_neutral_gross_exact(
            torch.zeros((1, 2)), -torch.ones((1, 2)), torch.ones((1, 2)), gross_cap=bf16
        ),
        lambda: decompose_ccca_four_channels(
            torch.zeros((1, 2)), torch.zeros((1, 2)), impact_cost=bf16
        ),
        lambda: decompose_ccca_four_channels(
            torch.zeros((1, 2)), torch.zeros((1, 2)), shadow_cash_cost=bf16
        ),
        lambda: dfl_chk(torch.zeros((1, 1, 2)), torch.zeros((1, 1, 2)), linear_cost_rate=bf16),
        lambda: dfl_chk(torch.zeros((1, 1, 2)), torch.zeros((1, 1, 2)), impact_kappa=bf16),
    ):
        with pytest.raises(TypeError):
            fn_bf16()


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    mu00=st.floats(min_value=0.05, max_value=0.8, allow_nan=False, allow_infinity=False),
    mu01=st.floats(min_value=0.05, max_value=0.4, allow_nan=False, allow_infinity=False),
    mu11=st.floats(min_value=0.25, max_value=0.9, allow_nan=False, allow_infinity=False),
    gcap=st.floats(min_value=0.2, max_value=0.45, allow_nan=False, allow_infinity=False),
    is_limit_up=st.booleans(),
)
def test_prop_pass4_asymmetric_tail_halt_and_limit_up_ow_qp(
    mu00: float,
    mu01: float,
    mu11: float,
    gcap: float,
    is_limit_up: bool,
) -> None:
    """Bug-to-Property (#1694, P0-B5-6, NEW-P1-1): asymmetric tail halts & LIMIT_UP QPs."""
    ow = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            long_only=True,
            max_weight=0.5,
            gross_cap=gcap,
            ridge_eps=0.0,
        )
    )
    mu = torch.tensor([[[mu00, mu01], [0.8 if is_limit_up else 0.0, mu11]]], dtype=torch.float64)
    w0 = torch.zeros((1, 2), dtype=torch.float64)
    sig = torch.ones((1, 2, 2), dtype=torch.float64)
    if is_limit_up:
        tb = np.zeros((1, 2, 2), dtype=np.uint32)
        tb[0, 1, 0] = int(TradabilityBit.LIMIT_UP)
        out = ow(
            mu,
            w0,
            sigma=sig,
            sigma_is_full=False,
            ow_lambda=0.0,
            gamma_temp=0.0,
            tradability_bits=tb,
        )
        assert float(out.trades[0, 1, 0].detach()) <= 0.0
    else:
        vr = np.array([[[1000.0, 1000.0], [0.0, 1000.0]]], dtype=np.float64)
        out = ow(mu, w0, sigma=sig, sigma_is_full=False, ow_lambda=0.0, gamma_temp=0.0, vol_raw=vr)
        assert float(out.trades[0, 1, 0].detach()) == 0.0
    assert float(out.kkt_stationarity_residual) <= 1e-11
    assert float(out.max_box_residual) <= 1e-13
    assert float(out.max_gross_residual) <= 1e-13


@settings(max_examples=12, deadline=None, derandomize=True, database=None)
@given(
    exp_a=st.integers(min_value=45, max_value=105),
    exp_d=st.integers(min_value=20, max_value=45),
    u_val=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pass4_factor_neutralize_and_pdcfr_extreme_scale(
    exp_a: int,
    exp_d: int,
    u_val: float,
) -> None:
    """Bug-to-Property (#1694, P1-B5-8, P1-B5-18, P1-B5-2): extreme-scale invariance."""
    a_big = math.ldexp(1.0, exp_a)
    d_small = math.ldexp(1.0, -exp_d)
    u_np = torch.tensor([1.0, 2.0, -1.0, -2.0], dtype=torch.float64)
    v_np = torch.tensor([2.0, -1.0, -2.0, 1.0], dtype=torch.float64)
    b_np = torch.stack([a_big * (u_np + d_small * v_np), a_big * (u_np - d_small * v_np)], dim=-1)
    r_np = differentiable_factor_neutralize_fp64(
        v_np.unsqueeze(0), b_np.unsqueeze(0), ridge_lambda=1.0
    )
    exact_np = v_np / (1.0 + 2.0 * float((v_np * v_np).sum()) * (a_big * d_small) ** 2)
    assert float((r_np[0] - exact_np).abs().max() / exact_np.abs().max()) <= 1e-13

    # PDCFR+ 2x3 dominance & saddle games at 2^exp_a (for exp_a >= 54)
    solver = PDCFRPlusPSROMetaSolver(PDCFRPlusConfig(target_nash_conv=1e-6))
    sol_m = solver.solve(np.array([[a_big, 1.0, 0.0], [a_big, 0.0, 1.0]], dtype=np.float64))
    assert sol_m.converged and sol_m.nash_conv <= 1e-12 and abs(sol_m.game_value - 0.5) <= 1e-12

    # AdaHedgeFusionBridge unanimous constant score -> strictly finite gradients
    br = AdaHedgeFusionBridge(enabled=True)
    with torch.no_grad():
        br.out_proj.weight.fill_(0.05)
    s_u = torch.tensor([[u_val, u_val]], dtype=torch.float64, requires_grad=True)
    w_u = torch.tensor([[0.5, 0.5]], dtype=torch.float64, requires_grad=True)
    ob = br(s_u, w_u)
    (ob.fused_score.sum() + ob.disagreement_std.sum()).backward()
    assert s_u.grad is not None and torch.isfinite(s_u.grad).all()
    assert w_u.grad is not None and torch.isfinite(w_u.grad).all()


def test_p0_seam_2a_kelly_horizon_o2o_resolution() -> None:
    """P0-SEAM-2A (CE-CARBON-2): forward_from_horizon_output auto-resolves H_O2O on 12H & 10H."""
    head = DistributionalSpectralKellyHead(SpectralKellyConfig(enabled=True))
    with torch.no_grad():
        head.out_proj.weight.fill_(0.05)

    with torch.random.fork_rng():
        torch.manual_seed(2092)
        h_feat = torch.randn(2, 3, 16, dtype=torch.float32)
        base_sc = torch.randn(2, 3, dtype=torch.float32)

    # 1. Real 12-horizon UnifiedHorizonHead -> H_O2O is slot 7 (NOT slot 4 H_1H!)
    uh12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
    out12 = uh12(h_feat)
    assert out12.horizon_names[7] == "H_O2O" and out12.horizon_names[4] != "H_O2O"
    sk12_auto = head.forward_from_horizon_output(out12, base_sc)
    sk12_slot7 = head.forward_from_horizon_output(out12, base_sc, horizon_idx=7)
    sk12_slot4 = head.forward_from_horizon_output(out12, base_sc, horizon_idx=4)
    assert float((sk12_auto.score_out.detach() - sk12_slot7.score_out.detach()).abs().max()) == 0.0
    assert (
        float(
            (sk12_auto.expected_return.detach() - sk12_slot7.expected_return.detach()).abs().max()
        )
        == 0.0
    )
    assert (
        float(
            (sk12_auto.expected_return.detach() - sk12_slot4.expected_return.detach()).abs().max()
        )
        > 0.0
    )

    # 2. Real 10-horizon UnifiedHorizonHead -> H_O2O is slot 5 (NOT slot 4 C2C H_1D!)
    uh10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
    out10 = uh10(h_feat)
    assert out10.horizon_names[5] == "H_O2O" and out10.horizon_names[4] != "H_O2O"
    sk10_auto = head.forward_from_horizon_output(out10, base_sc)
    sk10_slot5 = head.forward_from_horizon_output(out10, base_sc, horizon_idx=5)
    sk10_slot4 = head.forward_from_horizon_output(out10, base_sc, horizon_idx=4)
    assert float((sk10_auto.score_out.detach() - sk10_slot5.score_out.detach()).abs().max()) == 0.0
    assert (
        float(
            (sk10_auto.expected_return.detach() - sk10_slot5.expected_return.detach()).abs().max()
        )
        == 0.0
    )
    assert (
        float(
            (sk10_auto.expected_return.detach() - sk10_slot4.expected_return.detach()).abs().max()
        )
        > 0.0
    )

    # 3. Missing, typo ("H_O20"), or ambiguous duplicate "H_O2O" -> fail closed ValueError!
    import dataclasses

    uh_no_o2o = dataclasses.replace(
        out12,
        horizon_names=tuple("H_O20" if nm == "H_O2O" else nm for nm in out12.horizon_names),
    )
    with pytest.raises(ValueError, match="MISSING_H_O2O_HORIZON"):
        head.forward_from_horizon_output(uh_no_o2o, base_sc)
    uh_dup_o2o = dataclasses.replace(
        out12,
        horizon_names=("H_O2O",) + out12.horizon_names[1:],
    )
    with pytest.raises(ValueError, match="MISSING_H_O2O_HORIZON"):
        head.forward_from_horizon_output(uh_dup_o2o, base_sc)
    # Explicit integer override still works on custom horizon_names
    sk_explicit = head.forward_from_horizon_output(uh_no_o2o, base_sc, horizon_idx=1)
    assert torch.isfinite(sk_explicit.score_out).all()

    # 4. Reject bool / float / negative / out-of-bounds horizon_idx
    with pytest.raises(TypeError, match="horizon_idx must be an integer, HorizonId, or None"):
        head.forward_from_horizon_output(out12, base_sc, horizon_idx=True)
    with pytest.raises(TypeError, match="horizon_idx must be an integer, HorizonId, or None"):
        head.forward_from_horizon_output(out12, base_sc, horizon_idx=False)
    with pytest.raises(ValueError, match="out of bounds"):
        head.forward_from_horizon_output(out12, base_sc, horizon_idx=-1)
    with pytest.raises(ValueError, match="out of bounds"):
        head.forward_from_horizon_output(out12, base_sc, horizon_idx=12)


def test_p1_b5_1934_pure_ieee_fp32_params_and_gamma_guard() -> None:
    """P1-B5-1934 (#1934): FP32 nn.Parameters, FP32 I/O, bf16/fp16 reject, gamma<=1e38."""
    stack = V15SotaDecisionStack()
    stack_params = list(stack.named_parameters())
    assert len(stack_params) == 23
    assert all(p.dtype == torch.float32 for _, p in stack_params)

    # Also verify each standalone nn.Module registers 100% torch.float32 nn.Parameters
    sub_modules = (
        DistributionalSpectralKellyHead(),
        AdaHedgeFusionBridge(),
        SmoothProximalFactorNeutralDFLLayer(),
        DifferentiableMultiHorizonOWScheduler(),
        DifferentiableEntropicNashLayer(),
    )
    standalone_params = [p for m in sub_modules for p in m.parameters()]
    assert len(standalone_params) == 23
    assert all(p.dtype == torch.float32 for p in standalone_params)
    assert len(stack_params) + len(standalone_params) == 46
    # Quadrature buffers remain FP64 for exact Gauss-Legendre / Simpson accuracy
    assert stack.spectral_kelly.quantile_levels.dtype == torch.float64
    assert stack.spectral_kelly.quadrature_weights.dtype == torch.float64

    # FP32 inputs -> FP32 outputs + finite FP32 parameter gradients across all 5 neural modules
    q32 = _make_monotonic_19q(2, 3, seed=1934).to(dtype=torch.float32)
    b32 = torch.tensor([[0.1, -0.2, 0.3], [0.2, 0.0, -0.1]], dtype=torch.float32)
    sk = stack.spectral_kelly
    sk_out = sk(q32, b32)
    assert sk_out.score_out.dtype == torch.float32
    assert sk_out.f_kelly.dtype == torch.float32
    sk_out.score_out.sum().backward()
    assert sk.out_proj.weight.grad is not None
    assert sk.out_proj.weight.grad.dtype == torch.float32
    assert torch.isfinite(sk.out_proj.weight.grad).all()

    ah_scores = torch.tensor([[[0.2, -0.1, 0.4], [0.1, 0.3, -0.2]]], dtype=torch.float32)
    ah_w = torch.tensor([0.5, 0.25, 0.25], dtype=torch.float32)
    ah_out = stack.adahedge_bridge(ah_scores, ah_w)
    assert ah_out.fused_score.dtype == torch.float32

    dfl_s = torch.tensor([[[0.4, -0.2, 0.1, -0.3]]], dtype=torch.float32)
    dfl_r = torch.tensor([[[0.01, -0.01, 0.02, -0.02]]], dtype=torch.float32)
    dfl_out = stack.proximal_dfl(dfl_s, dfl_r)
    assert dfl_out.weights.dtype == torch.float32

    ow_a = torch.tensor([[[0.3, -0.2, 0.1], [0.2, -0.1, 0.05]]], dtype=torch.float32)
    ow_w0 = torch.zeros((1, 3), dtype=torch.float32)
    ow_out = stack.ow_scheduler(ow_a, ow_w0)
    assert ow_out.weights.dtype == torch.float32

    nash_m = torch.tensor([[[0.5, -0.3], [-0.2, 0.4]]], dtype=torch.float32)
    nash_out = stack.entropic_nash(nash_m)
    assert nash_out.row_strategy.dtype == torch.float32
    assert nash_out.col_strategy.dtype == torch.float32

    # Reject BF16 and FP16 fail-closed with TypeError across all 5 neural modules
    for bad_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="float32 or float64"):
            sk(q32.to(bad_dt), b32.to(bad_dt))
        with pytest.raises(TypeError, match="float32 or float64"):
            stack.adahedge_bridge(ah_scores.to(bad_dt), ah_w.to(bad_dt))
        with pytest.raises(TypeError, match="float32 or float64"):
            stack.proximal_dfl(dfl_s.to(bad_dt), dfl_r.to(bad_dt))
        with pytest.raises(TypeError, match="float32 or float64"):
            stack.ow_scheduler(ow_a.to(bad_dt), ow_w0.to(bad_dt))
        with pytest.raises(TypeError, match="float32 or float64"):
            stack.entropic_nash(nash_m.to(bad_dt))

    # FP32 range guard on SpectralKellyConfig.init_gamma_spectral & gamma_min (<= 1e38)
    with pytest.raises(ValueError, match="<= 1e38"):
        SpectralKellyConfig(init_gamma_spectral=1e100)
    with pytest.raises(ValueError, match="<= 1e38"):
        SpectralKellyConfig(init_gamma_spectral=1e39)
    with pytest.raises(ValueError, match="<= 1e38"):
        SpectralKellyConfig(gamma_min=1e39)
    sk_edge = DistributionalSpectralKellyHead(SpectralKellyConfig(init_gamma_spectral=1e38))
    assert sk_edge.theta_gamma.dtype == torch.float32
    assert bool(torch.isfinite(sk_edge.theta_gamma))

    # Explicit .double() upgrades params cleanly to FP64 and passes native gradcheck
    ah_dbl = AdaHedgeFusionBridge(hidden_dim=6, seed=1935).double()
    assert all(p.dtype == torch.float64 for p in ah_dbl.parameters())
    with torch.no_grad():
        ah_dbl.out_proj.weight.fill_(0.15)
    ms64 = torch.tensor(
        [[[0.2, -0.1, 0.3], [-0.1, 0.25, 0.1]]], dtype=torch.float64, requires_grad=True
    )
    logits64 = torch.tensor([0.2, 0.0, -0.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda m_, l_: ah_dbl(m_, torch.softmax(l_, dim=-1)).fused_score,
        (ms64, logits64),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-4,
    )


def test_p1_b5_14_pass5_whitened_cancellation_free_adjoints_and_woodbury_finiteness() -> None:
    """P1-B5-14 (Pass 5): cancellation-free theta adjoints, Helmert neutrality, Woodbury finite."""
    from mars_titan.v15.tier_b.sota_decision_models import _ExactWhitenedFactorSolveFn

    w0 = torch.zeros(1, 2, dtype=torch.float64)
    sig = torch.ones(1, 1, 2, dtype=torch.float64)
    gw = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)

    # 1. Exact gradient verification across B in {1e4..1e200} for BOTH neut=False and neut=True
    for neut in (False, True):
        ow = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=neut,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        for bval in (1e4, 1e6, 1e7, 1e8, 1e9, 1e10, 1e30, 1e100, 1e200):
            for mu_pair in ([1.0, -1.0 + 1e-10], [1.0, -1.0], [1.0, 2.0]):
                mu = torch.tensor([[mu_pair]], dtype=torch.float64)
                fb = torch.tensor([[[bval], [bval]]], dtype=torch.float64, requires_grad=True)
                ff = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
                out = ow(
                    mu,
                    w0,
                    sigma=sig,
                    sigma_is_full=False,
                    factor_B=fb,
                    factor_F=ff,
                    ow_lambda=0.0,
                    gamma_temp=0.0,
                )
                (out.weights * gw).sum().backward()
                assert torch.isfinite(out.weights).all()
                assert fb.grad is not None and torch.isfinite(fb.grad).all()
                assert ff.grad is not None and torch.isfinite(ff.grad).all()
                if neut:
                    assert float(fb.grad.abs().max()) == 0.0
                    assert float(ff.grad.abs().max()) == 0.0
                elif mu_pair == [1.0, -1.0 + 1e-10] and bval >= 1e8:
                    exact_fb0 = -((-0.5) * 0.5e-10 + (1.0 - 0.5e-10) * 1.5) / bval
                    assert abs(float(fb.grad[0, 0, 0]) - exact_fb0) / abs(exact_fb0) <= 1e-12
                    if bval <= 1e100:
                        exact_ff = -7.5e-11 / (bval * bval)
                        assert abs(float(ff.grad) - exact_ff) / abs(exact_ff) <= 5e-6

    # 2. Native torch.autograd.gradcheck at B = 1e9 ([b,b] & [b,2b], neut=False & True)
    for neut in (False, True):
        ow = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=neut,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        for b_vec in ([1e9, 1e9], [1e9, 2e9]):
            mu = torch.tensor([[[1.0, -1.0 + 1e-10]]], dtype=torch.float64, requires_grad=True)
            fb = torch.tensor([[[b_vec[0]], [b_vec[1]]]], dtype=torch.float64, requires_grad=True)
            ff = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
            assert torch.autograd.gradcheck(
                lambda m_, b_, f_, _ow=ow: (
                    _ow(
                        m_,
                        w0,
                        sigma=sig,
                        sigma_is_full=False,
                        factor_B=b_,
                        factor_F=f_,
                        ow_lambda=0.0,
                        gamma_temp=0.0,
                    ).weights
                ),
                (mu, fb, ff),
                eps=1e-6,
                atol=1e-6,
                rtol=1e-4,
            )

    # 3. Direct _ExactWhitenedFactorSolveFn at B = 1e200 (neut=False & True, zero _LinAlgError!)
    for b_pair in ([[1e200], [1e200]], [[1e200], [-1e200]]):
        for neut in (False, True):
            A = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone()
            A.requires_grad_(True)
            rhs = torch.tensor([[1.0], [-1.0]], dtype=torch.float64, requires_grad=True)
            fb = torch.tensor(b_pair, dtype=torch.float64, requires_grad=True)
            ff = torch.tensor([[1.0]], dtype=torch.float64, requires_grad=True)
            w = _ExactWhitenedFactorSolveFn.apply(A, rhs, fb, ff, 1.0, neut)
            (w * torch.tensor([[1.0, 2.0]], dtype=torch.float64)).sum().backward()
            assert torch.isfinite(w).all()
            assert all(
                t.grad is not None and torch.isfinite(t.grad).all() for t in (A, rhs, fb, ff)
            )
            if neut and b_pair == [[1e200], [1e200]]:
                assert float(fb.grad.abs().max()) == 0.0  # type: ignore[union-attr]
                assert float(ff.grad.abs().max()) == 0.0  # type: ignore[union-attr]

    # 4. Multi-horizon H=3, N=4, K=2 PD (B=1e9) & rank-deficient PSD F gradchecks (neut=False/True)
    for neut in (False, True):
        with torch.random.fork_rng():
            torch.manual_seed(1514)
            L_a = torch.randn(4, 3, 3, dtype=torch.float64) * 0.2 + torch.eye(
                3, dtype=torch.float64
            )
            A = (
                L_a @ L_a.transpose(-1, -2) + 0.5 * torch.eye(3, dtype=torch.float64)
            ).requires_grad_(True)
            rhs = torch.randn(4, 3, dtype=torch.float64).requires_grad_(True)
        fb = torch.tensor(
            [[1e9, 0.5], [1e9, -0.3], [1e9, 0.8], [1e9, -1.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        ff_pd = torch.tensor([[1.2, 0.3], [0.3, 0.8]], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda aa, rr, bb, ff_, _n=neut: _ExactWhitenedFactorSolveFn.apply(
                aa, rr, bb, ff_, 1.5, _n
            ),
            (A, rhs, fb, ff_pd),
            eps=2.0**-12,
            atol=1e-6,
            rtol=1e-4,
        )
        v_f = torch.tensor([[1.0, 0.0], [0.2, 0.0]], dtype=torch.float64, requires_grad=True)
        fb_m = torch.tensor(
            [[1e4, 0.5], [1e4, -0.3], [1e4, 0.8], [1e4, -1.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        assert torch.autograd.gradcheck(
            lambda aa, rr, bb, vf, _n=neut: _ExactWhitenedFactorSolveFn.apply(
                aa, rr, bb, vf @ vf.T, 1.5, _n
            ),
            (
                A.detach().clone().requires_grad_(True),
                rhs.detach().clone().requires_grad_(True),
                fb_m,
                v_f,
            ),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-4,
        )


def test_p1_b5_14_pass6_multiscale_cholesky_overflow_cotangent_and_collinear_buckets() -> None:
    """P1-B5-14A/B/C (Pass 6): per-asset Cholesky, V>1e308, NaN cotangents, collinear buckets."""
    from mars_titan.v15.tier_b.sota_decision_models import _ExactWhitenedFactorSolveFn

    ow_f = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    ow_t = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=True,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    w0_2 = torch.zeros(1, 2, dtype=torch.float64)
    gw_2 = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)

    # --- P1-B5-14A(1): Multi-scale sigma=[1e200, 1e-200], B=1e9, neut=False (exact 16 digits!) ---
    mu_a1 = torch.tensor([[[1.0, -1.0 + 1e-10]]], dtype=torch.float64, requires_grad=True)
    fb_a1 = torch.tensor([[[1e9], [1e9]]], dtype=torch.float64, requires_grad=True)
    ff_a1 = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
    out_a1 = ow_f(
        mu_a1,
        w0_2,
        sigma=torch.tensor([[[1e200, 1e-200]]], dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_a1,
        factor_F=ff_a1,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_a1.weights * gw_2).sum().backward()
    assert torch.isfinite(out_a1.weights).all()
    assert abs(float(out_a1.weights.detach()[0, 0, 0]) - 1.9999999999e-200) / 2e-200 <= 1e-12
    assert abs(float(out_a1.weights.detach()[0, 0, 1]) - (-9.999999999e-19)) / 1e-18 <= 1e-12
    assert fb_a1.grad is not None and abs(float(fb_a1.grad[0, 0, 0]) - (-5e-209)) / 5e-209 <= 1e-8
    assert abs(float(fb_a1.grad[0, 1, 0]) - 4e-27) / 4e-27 <= 1e-8
    assert ff_a1.grad is not None and torch.isfinite(ff_a1.grad).all()

    # --- P1-B5-14A(2): Overflowing ||V|| > 1e308 (sig=1e-20/1/1e-250, B=[1e200,2e200], F=1e200/250)
    for sig_v, f_v, neut, exp_w in (
        (1e-20, 1e200, False, [1.2e20, -0.6e20]),
        (1e-20, 1e200, True, [0.0, 0.0]),
        (1.0, 1e250, False, [1.2, -0.6]),
        (1.0, 1e250, True, [0.0, 0.0]),
        (1e-250, 1.0, False, [1.2e250, -0.6e250]),
        (1e-250, 1.0, True, [0.0, 0.0]),
    ):
        ow = ow_t if neut else ow_f
        mu = torch.tensor([[[1.0, -1.0]]], dtype=torch.float64, requires_grad=True)
        fb = torch.tensor([[[1e200], [2e200]]], dtype=torch.float64, requires_grad=True)
        ff = torch.tensor([[[f_v]]], dtype=torch.float64, requires_grad=True)
        out = ow(
            mu,
            w0_2,
            sigma=torch.tensor([[[sig_v, sig_v]]], dtype=torch.float64),
            sigma_is_full=False,
            factor_B=fb,
            factor_F=ff,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        (out.weights * gw_2).sum().backward()
        assert torch.isfinite(out.weights).all()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (mu, fb, ff))
        for gi, ei in zip(out.weights.detach()[0, 0].tolist(), exp_w, strict=True):
            if ei == 0.0:
                assert abs(gi) == 0.0
            else:
                assert abs(gi - ei) / abs(ei) <= 1e-12

    # --- P1-B5-14B: NaN / ±Inf upstream cotangents MUST propagate NaN (never silently zero!) ---
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        mu = torch.tensor([[[1.0, -1.0]]], dtype=torch.float64, requires_grad=True)
        fb = torch.tensor([[[1e9], [1e9]]], dtype=torch.float64, requires_grad=True)
        ff = torch.tensor([[[1.0]]], dtype=torch.float64, requires_grad=True)
        out = ow_t(
            mu,
            w0_2,
            sigma=torch.ones(1, 1, 2, dtype=torch.float64),
            sigma_is_full=False,
            factor_B=fb,
            factor_F=ff,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        out.weights.backward(torch.full_like(out.weights, bad_val))
        assert all(t.grad is not None and torch.isnan(t.grad).all() for t in (mu, fb, ff))

        A1 = torch.ones((1, 1, 1), dtype=torch.float64, requires_grad=True)
        r1 = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        b1 = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        f1 = torch.ones((1, 1), dtype=torch.float64, requires_grad=True)
        w1 = _ExactWhitenedFactorSolveFn.apply(A1, r1, b1, f1, 1.0, True)
        w1.backward(torch.full_like(w1, bad_val))
        assert all(t.grad is not None and torch.isnan(t.grad).all() for t in (A1, r1, b1, f1))

        A2 = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone()
        A2.requires_grad_(True)
        r2 = torch.tensor([[1.0], [-1.0]], dtype=torch.float64, requires_grad=True)
        b2 = torch.tensor([[1e9], [2e9]], dtype=torch.float64, requires_grad=True)
        f2 = torch.zeros((1, 1), dtype=torch.float64, requires_grad=True)
        w2 = _ExactWhitenedFactorSolveFn.apply(A2, r2, b2, f2, 1.0, False)
        w2.backward(torch.full_like(w2, bad_val))
        assert all(t.grad is not None and torch.isnan(t.grad).all() for t in (A2, r2, b2, f2))

    # --- P1-B5-14C(1): Multi-bucket collinear B on public OW (F=I_2, F=diag(1,1e-200)) & DFN ---
    out_c1 = ow_f(
        torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.tensor([[[1e22, 1e17], [2e22, 2e17]]], dtype=torch.float64),
        factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_c1.weights.detach()[0, 0, 0]) - 0.6) <= 1e-13
    assert abs(float(out_c1.weights.detach()[0, 0, 1]) - (-0.3)) <= 1e-13

    out_c1b = ow_f(
        torch.tensor([[[1.0, -0.5]]], dtype=torch.float64),
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.tensor([[[1e50, 1e30], [2e50, 2e30]]], dtype=torch.float64),
        factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_c1b.weights.detach()[0, 0, 0]) - 1.0) <= 1e-13
    assert abs(float(out_c1b.weights.detach()[0, 0, 1]) - (-0.5)) <= 1e-13

    r_dn = differentiable_factor_neutralize_fp64(
        torch.tensor([[1.0, -2.0, 1.0]], dtype=torch.float64),
        torch.tensor([[[0.0, 0.0], [1e22, 1e17], [2e22, 2e17]]], dtype=torch.float64),
        ridge_lambda=1.0,
    )
    assert (
        float((r_dn - torch.tensor([[1.0, -2.0, 1.0]], dtype=torch.float64)).abs().max()) <= 1e-12
    )

    fb_c2 = torch.tensor([[[1e100, 1e100], [2e100, 2e100]]], dtype=torch.float64)
    fb_c2.requires_grad_(True)
    ff_c2 = torch.diag(torch.tensor([1.0, 1e-200], dtype=torch.float64)).unsqueeze(0).clone()
    ff_c2.requires_grad_(True)
    out_c2 = ow_f(
        torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_c2,
        factor_F=ff_c2,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_c2.weights * gw_2).sum().backward()
    assert abs(float(out_c2.weights.detach()[0, 0, 0]) - 0.6) <= 1e-13
    assert abs(float(out_c2.weights.detach()[0, 0, 1]) - (-0.3)) <= 1e-13
    assert ff_c2.grad is not None and abs(float(ff_c2.grad[0, 1, 1]) - (-4e-201)) / 4e-201 <= 1e-12

    # --- P1-B5-14C(2): Direct rank-1 F nullspace cancellation-free adjoint at B=1e30 & 1e100 ---
    for bscale, exp_ff11 in ((1e30, -7.5e-71), (1e100, -7.5e-211)):
        A3 = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone()
        A3.requires_grad_(True)
        r3 = torch.tensor([[1.0], [-1.0 + 1e-10]], dtype=torch.float64, requires_grad=True)
        b3 = torch.tensor([[bscale, bscale], [bscale, bscale]], dtype=torch.float64)
        b3.requires_grad_(True)
        f3 = torch.tensor([[1.0, 0.0], [0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        w3 = _ExactWhitenedFactorSolveFn.apply(A3, r3, b3, f3, 1.0, False)
        (w3 * torch.tensor([[1.0, 2.0]], dtype=torch.float64)).sum().backward()
        assert f3.grad is not None
        assert abs(float(f3.grad[1, 1]) - exp_ff11) / abs(exp_ff11) <= 1e-6


def test_p1_b5_14c_pass7_symmetric_sweep_and_prewhitening_qr_compression() -> None:
    """P1-B5-14C1 & P1-B5-14C2 (Pass 7): symmetric multi-bucket sweep + 106-bit pre-QR."""
    from mars_titan.v15.tier_b.sota_decision_models import _ExactWhitenedFactorSolveFn

    ow_f = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    ow_t = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=True,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    w0_2 = torch.zeros(1, 2, dtype=torch.float64)
    gw_2 = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)

    # --- 1. P1-B5-14C1: Public OW orthogonal strong buckets B=diag(1e50,1e20) & diag(1e22,1e10) ---
    for b0, b1 in ((1e50, 1e20), (1e22, 1e10)):
        mu = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
        fb = torch.tensor([[[b0, 0.0], [0.0, b1]]], dtype=torch.float64, requires_grad=True)
        ff = torch.eye(2, dtype=torch.float64).unsqueeze(0).clone().requires_grad_(True)
        out = ow_f(
            mu,
            w0_2,
            sigma=torch.ones(1, 1, 2, dtype=torch.float64),
            sigma_is_full=False,
            factor_B=fb,
            factor_F=ff,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        (out.weights * gw_2).sum().backward()
        w_got = out.weights.detach()[0, 0]
        assert abs(float(w_got[0]) - 1.0 / (b0 * b0)) / (1.0 / (b0 * b0)) <= 1e-13
        assert abs(float(w_got[1]) - 1.0 / (b1 * b1)) / (1.0 / (b1 * b1)) <= 1e-13
        assert mu.grad is not None
        assert abs(float(mu.grad[0, 0, 1]) - 2.0 / (b1 * b1)) / (2.0 / (b1 * b1)) <= 1e-13
        assert fb.grad is not None
        exp_fb11 = -4.0 / (b1**3)
        assert abs(float(fb.grad[0, 1, 1]) - exp_fb11) / abs(exp_fb11) <= 1e-13

    # --- 2. P1-B5-14C1: DFN N=4 orthogonal 2-bucket (exact fwd & bwd) ---
    s4 = torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float64, requires_grad=True)
    b4 = torch.tensor([[[1e22, 0.0], [-1e22, 0.0], [0.0, 1e10], [0.0, -1e10]]], dtype=torch.float64)
    r4 = differentiable_factor_neutralize_fp64(s4, b4, ridge_lambda=1.0)
    (r4 * torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float64)).sum().backward()
    exp4 = (5e-45, -5e-45, 5e-21, -5e-21)
    assert s4.grad is not None
    for i, ev in enumerate(exp4):
        assert abs(float(r4.detach()[0, i]) - ev) / abs(ev) <= 1e-13
        assert abs(float(s4.grad[0, i]) - ev) / abs(ev) <= 1e-13

    # --- 3. P1-B5-14C1: Rotated orthogonal strong buckets 1e50*[1,1] & 1e20*[1,-1] ---
    mu_r = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    fb_r = torch.tensor([[[1e50, 1e20], [1e50, -1e20]]], dtype=torch.float64, requires_grad=True)
    ff_r = torch.eye(2, dtype=torch.float64).unsqueeze(0).clone().requires_grad_(True)
    out_r = ow_f(
        mu_r,
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_r,
        factor_F=ff_r,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_r.weights * gw_2).sum().backward()
    assert abs(float(out_r.weights.detach()[0, 0, 0]) - 2.5e-41) / 2.5e-41 <= 1e-13
    assert abs(float(out_r.weights.detach()[0, 0, 1]) - (-2.5e-41)) / 2.5e-41 <= 1e-13
    assert ff_r.grad is not None
    assert abs(float(ff_r.grad[0, 0, 0]) - (-0.75e-100)) / 0.75e-100 <= 1e-12
    assert abs(float(ff_r.grad[0, 1, 1]) - 0.25e-40) / 0.25e-40 <= 1e-12

    # --- 4. P1-B5-14C1: Direct rank-2 F=diag(1,1,0) nullspace in Bucket 1 ---
    A3 = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone()
    A3.requires_grad_(True)
    r3 = torch.tensor([[1.0], [1.0]], dtype=torch.float64, requires_grad=True)
    b3 = torch.tensor([[1e22, 0.0, 0.0], [0.0, 1e10, 1e10]], dtype=torch.float64)
    b3.requires_grad_(True)
    f3 = torch.diag(torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)).clone().requires_grad_(True)
    w3 = _ExactWhitenedFactorSolveFn.apply(A3, r3, b3, f3, 1.0, False)
    (w3 * torch.tensor([[1.0, 2.0]], dtype=torch.float64)).sum().backward()
    assert f3.grad is not None and abs(float(f3.grad[2, 2]) - (-2.0e-20)) / 2.0e-20 <= 1e-13

    # --- 5. P1-B5-14C2: N=3, neut=True, B=([0,0],[1e22,1e17],[2e22,2e17]) ---
    out_n3 = ow_t(
        torch.tensor([[[1.0, 0.5, -0.5]]], dtype=torch.float64),
        torch.zeros(1, 3, dtype=torch.float64),
        sigma=torch.ones(1, 1, 3, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.tensor([[[0.0, 0.0], [1e22, 1e17], [2e22, 2e17]]], dtype=torch.float64),
        factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    for gi, ei in zip(
        out_n3.weights.detach()[0, 0].tolist(), (-1.0 / 12.0, 1.0 / 6.0, -1.0 / 12.0), strict=True
    ):
        assert abs(gi - ei) <= 1e-13

    # --- 6. P1-B5-14C2: Identical-col B=[[1e22,1e22],[3e22,3e22]] + F=diag(1,1e-10) ---
    out_b13 = ow_f(
        torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=torch.tensor([[[1e22, 1e22], [3e22, 3e22]]], dtype=torch.float64),
        factor_F=torch.diag(torch.tensor([1.0, 1e-10], dtype=torch.float64)).unsqueeze(0),
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    assert abs(float(out_b13.weights.detach()[0, 0, 0]) - 0.75) <= 1e-13
    assert abs(float(out_b13.weights.detach()[0, 0, 1]) - (-0.25)) <= 1e-13

    # --- 7. P1-B5-14C2: Non-pow2 sigma=[1,2], [1,1.5], [1,3] with B=[[1e22,1e17],[2e22,2e17]] ---
    for s1, exp_w in (
        (2.0, (0.5, -0.25)),
        (1.5, (6.0 / 11.0, -3.0 / 11.0)),
        (3.0, (3.0 / 7.0, -1.5 / 7.0)),
    ):
        out_s = ow_f(
            torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
            w0_2,
            sigma=torch.tensor([[[1.0, s1]]], dtype=torch.float64),
            sigma_is_full=False,
            factor_B=torch.tensor([[[1e22, 1e17], [2e22, 2e17]]], dtype=torch.float64),
            factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        assert abs(float(out_s.weights.detach()[0, 0, 0]) - exp_w[0]) <= 1e-13
        assert abs(float(out_s.weights.detach()[0, 0, 1]) - exp_w[1]) <= 1e-13

    # --- 8. P1-B5-14C2: ill-PD F=[[1,1-1e-12],[1-1e-12,1]], B=[[1e22,1e22],[2e22,2e22]] ---
    fb_ill = torch.tensor([[[1e22, 1e22], [2e22, 2e22]]], dtype=torch.float64)
    fb_ill.requires_grad_(True)
    ff_ill = torch.tensor([[[1.0, 1.0 - 1e-12], [1.0 - 1e-12, 1.0]]], dtype=torch.float64)
    ff_ill.requires_grad_(True)
    out_ill = ow_f(
        torch.tensor([[[1.0, 0.5]]], dtype=torch.float64),
        w0_2,
        sigma=torch.ones(1, 1, 2, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_ill,
        factor_F=ff_ill,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_ill.weights * gw_2).sum().backward()
    assert ff_ill.grad is not None
    assert float((ff_ill.grad[0] - (-2.5e-46)).abs().max()) / 2.5e-46 <= 1e-11

    # --- 9. Oblique coupled multi-bucket & rank-2 3-col native gradchecks ---
    A_ob = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone()
    A_ob.requires_grad_(True)
    r_ob = torch.tensor([[1.0], [2.0]], dtype=torch.float64, requires_grad=True)
    b_ob = torch.tensor([[1e6, 1e1], [0.0, 1e1]], dtype=torch.float64, requires_grad=True)
    f_ob = torch.tensor([[1.1, 0.2], [0.2, 0.9]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda aa, rr, bb, ff_: _ExactWhitenedFactorSolveFn.apply(aa, rr, bb, ff_, 1.0, False),
        (A_ob, r_ob, b_ob, f_ob),
        eps=2.0**-18,
        atol=1e-6,
        rtol=1e-4,
    )


def test_p1_b5_14c_pass8_oblique_multiscale_exact_rational_and_dfn_repros() -> None:
    """P1-B5-14C1/C2 (Pass 9 closure): exact rational Woodbury-KKT LU & oblique DFN repros."""
    from fractions import Fraction

    from mars_titan.v15.tier_b.sota_decision_models import (
        _ExactWhitenedFactorSolveFn,
        _factor_neutralize_schur_factorize_single,
    )

    def _exact_solve_dense(A_m: list[list[Fraction]], b_v: list[Fraction]) -> list[Fraction]:
        n = len(b_v)
        M = [row[:] + [b_v[i]] for i, row in enumerate(A_m)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            M[col], M[piv] = M[piv], M[col]
            pv = M[col][col]
            for r in range(col + 1, n):
                if M[r][col] != 0:
                    fac = M[r][col] / pv
                    for c in range(col + 1, n + 1):
                        M[r][c] -= fac * M[col][c]
        x = [Fraction(0)] * n
        for r in range(n - 1, -1, -1):
            s = M[r][n] - sum((M[r][c] * x[c] for c in range(r + 1, n)), Fraction(0))
            x[r] = s / M[r][r]
        return x

    def _f2d(x: Fraction) -> float:
        if x == 0:
            return 0.0
        bd = abs(x.numerator).bit_length() - x.denominator.bit_length()
        if bd > 1025:
            return float("inf") if x.numerator > 0 else float("-inf")
        if bd < -1080:
            return 0.0
        return float(x)

    def _ow_exact_oracle(
        sigma: list[float],
        mu: list[float],
        B: list[list[float]],
        F: list[list[float]],
        gw: list[float],
        *,
        neut: bool = False,
        lam_r: float = 1.0,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        n_a = len(sigma)
        k_f = len(F)
        s_fr = [Fraction(float(v)) for v in sigma]
        mu_fr = [Fraction(float(v)) for v in mu]
        gw_fr = [Fraction(float(v)) for v in gw]
        b_fr = [[Fraction(float(v)) for v in row] for row in B]
        f_fr = [[Fraction(float(v)) for v in row] for row in F]
        lr = Fraction(float(lam_r))
        d_s = n_a + (1 if neut else 0)
        H_m = [[Fraction(0)] * d_s for _ in range(d_s)]
        for i in range(n_a):
            H_m[i][i] = s_fr[i]
            for j in range(n_a):
                acc = Fraction(0)
                for k1 in range(k_f):
                    for k2 in range(k_f):
                        acc += b_fr[i][k1] * f_fr[k1][k2] * b_fr[j][k2]
                H_m[i][j] += lr * acc
        if neut:
            for i in range(n_a):
                H_m[i][n_a] = Fraction(1)
                H_m[n_a][i] = Fraction(1)
        w_s = _exact_solve_dense(H_m, mu_fr + ([Fraction(0)] if neut else []))[:n_a]
        l_s = _exact_solve_dense(H_m, gw_fr + ([Fraction(0)] if neut else []))[:n_a]
        pw = [sum((b_fr[i][k] * w_s[i] for i in range(n_a)), Fraction(0)) for k in range(k_f)]
        pl = [sum((b_fr[i][k] * l_s[i] for i in range(n_a)), Fraction(0)) for k in range(k_f)]
        g_fb: list[float] = []
        for i in range(n_a):
            for k in range(k_f):
                fw = sum((f_fr[k][k2] * pw[k2] for k2 in range(k_f)), Fraction(0))
                fl = sum((f_fr[k][k2] * pl[k2] for k2 in range(k_f)), Fraction(0))
                g_fb.append(_f2d(-lr * (l_s[i] * fw + w_s[i] * fl)))
        g_ff: list[float] = []
        for k1 in range(k_f):
            for k2 in range(k_f):
                g_ff.append(_f2d(-lr * Fraction(1, 2) * (pl[k1] * pw[k2] + pw[k1] * pl[k2])))
        return [_f2d(v) for v in w_s], [_f2d(v) for v in l_s], g_fb, g_ff

    def _assert_all_rel_close(got: list[float], exp: list[float], rtol: float = 1e-13) -> None:
        for g, e in zip(got, exp, strict=True):
            if g == e:
                continue
            err = abs(g - e) / max(abs(e), 1e-320) if e != 0.0 else abs(g)
            assert err <= rtol, f"got={g!r}, exp={e!r}, rel_err={err:.3e}"

    ow_f = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    ow_t = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=True,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()

    # --- 1. P1-B5-14C2 Repros 1 & 3: Oblique multi-scale B & F=diag(1,1e-30) (fwd + all grads) ---
    for (b0, b1), f_list in (
        ((1e16, 1.0), [[1.0, 0.0], [0.0, 1.0]]),
        ((1e16, 1.0), [[1.1, 0.2], [0.2, 0.9]]),
        ((1e22, 1e7), [[1.0, 0.0], [0.0, 1.0]]),
        ((1e50, 1e20), [[1.0, 0.0], [0.0, 1.0]]),
        ((1e10, 1e2), [[1.0, 0.0], [0.0, 1.0]]),
        ((1e22, 1e22), [[1.0, 0.0], [0.0, 1e-30]]),
    ):
        b_list = [[b0, b1], [0.0, b1]]
        mu = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
        fb = torch.tensor([b_list], dtype=torch.float64, requires_grad=True)
        ff = torch.tensor([f_list], dtype=torch.float64, requires_grad=True)
        out = ow_f(
            mu,
            torch.zeros(1, 2, dtype=torch.float64),
            sigma=torch.ones(1, 1, 2, dtype=torch.float64),
            sigma_is_full=False,
            factor_B=fb,
            factor_F=ff,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        (out.weights * torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)).sum().backward()
        ew, el, efb, eff = _ow_exact_oracle([1.0, 1.0], [1.0, 1.0], b_list, f_list, [1.0, 2.0])
        _assert_all_rel_close(out.weights.detach()[0, 0].tolist(), ew)
        assert mu.grad is not None and fb.grad is not None and ff.grad is not None
        _assert_all_rel_close(mu.grad[0, 0].tolist(), el)
        _assert_all_rel_close(fb.grad[0].reshape(-1).tolist(), efb)
        _assert_all_rel_close(ff.grad[0].reshape(-1).tolist(), eff)

    # --- 2. P1-B5-14C2 Repro 2: N=3, neut=True, B=([0,0],[1e22,1e7],[2e22,0]) ---
    b_n3 = [[0.0, 0.0], [1e22, 1e7], [2e22, 0.0]]
    f_n3 = [[1.0, 0.0], [0.0, 1.0]]
    mu_n3 = torch.tensor([[[1.0, 0.5, -0.5]]], dtype=torch.float64, requires_grad=True)
    fb_n3 = torch.tensor([b_n3], dtype=torch.float64, requires_grad=True)
    ff_n3 = torch.tensor([f_n3], dtype=torch.float64, requires_grad=True)
    out_n3 = ow_t(
        mu_n3,
        torch.zeros(1, 3, dtype=torch.float64),
        sigma=torch.ones(1, 1, 3, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_n3,
        factor_F=ff_n3,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_n3.weights * torch.tensor([[[1.0, -2.0, 3.0]]], dtype=torch.float64)).sum().backward()
    ew, el, efb, eff = _ow_exact_oracle(
        [1.0, 1.0, 1.0], [1.0, 0.5, -0.5], b_n3, f_n3, [1.0, -2.0, 3.0], neut=True
    )
    _assert_all_rel_close(out_n3.weights.detach()[0, 0].tolist(), ew)
    assert mu_n3.grad is not None and fb_n3.grad is not None and ff_n3.grad is not None
    _assert_all_rel_close(mu_n3.grad[0, 0].tolist(), el)
    _assert_all_rel_close(fb_n3.grad[0].reshape(-1).tolist(), efb)
    _assert_all_rel_close(ff_n3.grad[0].reshape(-1).tolist(), eff)

    # --- 3. P1-B5-14C2 Repro 4: B=[[1e200,1e-150],[0,1e-150]], sigma=[1,1e-300] ---
    b_sig = [[1e200, 1e-150], [0.0, 1e-150]]
    f_sig = [[1.0, 0.0], [0.0, 1.0]]
    mu_sig = torch.tensor([[[1.0, 1.0]]], dtype=torch.float64, requires_grad=True)
    fb_sig = torch.tensor([b_sig], dtype=torch.float64, requires_grad=True)
    ff_sig = torch.tensor([f_sig], dtype=torch.float64, requires_grad=True)
    out_sig = ow_f(
        mu_sig,
        torch.zeros(1, 2, dtype=torch.float64),
        sigma=torch.tensor([[[1.0, 1e-300]]], dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb_sig,
        factor_F=ff_sig,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (out_sig.weights * torch.tensor([[[1.0, 2.0]]], dtype=torch.float64)).sum().backward()
    ew, el, efb, eff = _ow_exact_oracle([1.0, 1e-300], [1.0, 1.0], b_sig, f_sig, [1.0, 2.0])
    _assert_all_rel_close(out_sig.weights.detach()[0, 0].tolist(), ew)
    assert mu_sig.grad is not None and fb_sig.grad is not None and ff_sig.grad is not None
    _assert_all_rel_close(mu_sig.grad[0, 0].tolist(), el)
    _assert_all_rel_close(fb_sig.grad[0].reshape(-1).tolist(), efb)
    _assert_all_rel_close(ff_sig.grad[0].reshape(-1).tolist(), eff)

    # --- 4. P1-B5-14C2 Repro 5: Direct F=diag(1e-320,1e300), B=[[1e250,1e-100],[0,1e-100]] ---
    a5 = torch.eye(1, dtype=torch.float64).unsqueeze(0).expand(2, 1, 1).clone().requires_grad_(True)
    r5 = torch.tensor([[1.0], [1.0]], dtype=torch.float64, requires_grad=True)
    b5 = torch.tensor([[1e250, 1e-100], [0.0, 1e-100]], dtype=torch.float64, requires_grad=True)
    f5 = torch.diag(torch.tensor([1e-320, 1e300], dtype=torch.float64)).clone().requires_grad_(True)
    w5 = _ExactWhitenedFactorSolveFn.apply(a5, r5, b5, f5, 1.0, False)
    (w5 * torch.tensor([[1.0, 2.0]], dtype=torch.float64)).sum().backward()
    ew, el, efb, eff = _ow_exact_oracle(
        [1.0, 1.0],
        [1.0, 1.0],
        [[1e250, 1e-100], [0.0, 1e-100]],
        [[1e-320, 0.0], [0.0, 1e300]],
        [1.0, 2.0],
    )
    _assert_all_rel_close(w5.detach()[0].tolist(), ew)
    assert r5.grad is not None and b5.grad is not None and f5.grad is not None
    _assert_all_rel_close(r5.grad[:, 0].tolist(), el)
    _assert_all_rel_close(b5.grad.reshape(-1).tolist(), efb)
    _assert_all_rel_close(f5.grad.reshape(-1).tolist(), eff)

    # --- 5. P1-B5-14C1 Repro 1A: Public DFN N=4 oblique 1e50/1e20 (+ permuted order!) ---
    s4 = torch.tensor([[0.0, 0.0, 1.0, -1.0]], dtype=torch.float64, requires_grad=True)
    b4 = torch.tensor(
        [[[1e50, 1e20], [-1e50, -1e20], [0.0, 1e20], [0.0, -1e20]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r4 = differentiable_factor_neutralize_fp64(s4, b4, ridge_lambda=1.0)
    (r4 * torch.tensor([[1.0, -1.0, 1.0, -1.0]], dtype=torch.float64)).sum().backward()
    _assert_all_rel_close(r4.detach()[0].tolist(), [-5e-101, 5e-101, 5e-41, -5e-41])
    assert s4.grad is not None and b4.grad is not None
    _assert_all_rel_close(s4.grad[0].tolist(), [2.5e-141, -2.5e-141, 5e-41, -5e-41])
    _assert_all_rel_close(b4.grad[0, :, 0].tolist(), [5e-191, -5e-191, 5e-91, -5e-91])

    s4p = torch.tensor([[1.0, 0.0, -1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    b4p = torch.tensor(
        [[[0.0, 1e20], [1e50, 1e20], [0.0, -1e20], [-1e50, -1e20]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    r4p = differentiable_factor_neutralize_fp64(s4p, b4p, ridge_lambda=1.0)
    (r4p * torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)).sum().backward()
    _assert_all_rel_close(r4p.detach()[0].tolist(), [5e-41, -5e-101, -5e-41, 5e-101])
    assert s4p.grad is not None
    _assert_all_rel_close(s4p.grad[0].tolist(), [5e-41, 2.5e-141, -5e-41, -2.5e-141])

    # --- 6. P1-B5-14C1 Repro 1B: Public DFN & OW N=3 oblique 1e22/1e10 + non-zero-mean 1/3 ---
    s3 = torch.tensor([[1.0, -1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    b3 = torch.tensor(
        [[[1e22, 1e10], [-1e22, 0.0], [0.0, -1e10]]], dtype=torch.float64, requires_grad=True
    )
    r3 = differentiable_factor_neutralize_fp64(s3, b3, ridge_lambda=1.0)
    (r3 * torch.tensor([[1.0, -2.0, 1.0]], dtype=torch.float64)).sum().backward()
    _assert_all_rel_close(r3.detach()[0].tolist(), [1e-44 / 3.0, -2e-44 / 3.0, 1e-44 / 3.0])
    assert b3.grad is not None
    _assert_all_rel_close(b3.grad[0, :, 1].tolist(), [1e-54 / 3.0, -2e-54 / 3.0, 1e-54 / 3.0])

    mu3 = torch.tensor([[[1.0, -1.0, 0.0]]], dtype=torch.float64, requires_grad=True)
    fb3 = torch.tensor(
        [[[1e22, 1e10], [-1e22, 0.0], [0.0, -1e10]]], dtype=torch.float64, requires_grad=True
    )
    ff3 = torch.eye(2, dtype=torch.float64).unsqueeze(0).clone().requires_grad_(True)
    o3 = ow_f(
        mu3,
        torch.zeros(1, 3, dtype=torch.float64),
        sigma=torch.ones(1, 1, 3, dtype=torch.float64),
        sigma_is_full=False,
        factor_B=fb3,
        factor_F=ff3,
        ow_lambda=0.0,
        gamma_temp=0.0,
    )
    (o3.weights * torch.tensor([[[1.0, -2.0, 1.0]]], dtype=torch.float64)).sum().backward()
    _assert_all_rel_close(
        o3.weights.detach()[0, 0].tolist(), [1e-44 / 3.0, -2e-44 / 3.0, 1e-44 / 3.0]
    )
    assert fb3.grad is not None
    _assert_all_rel_close(fb3.grad[0, :, 1].tolist(), [1e-54 / 3.0, -2e-54 / 3.0, 1e-54 / 3.0])

    # Non-zero-mean N=3 oblique DFN (exact rational 1/3 demeaning + NaN cotangent propagation)
    s3_nz = torch.tensor([[0.0, 1.0, -1.0]], dtype=torch.float64, requires_grad=True)
    b3_nz = torch.tensor(
        [[[1e50, 1e20], [0.0, 1e20], [0.0, 0.0]]], dtype=torch.float64, requires_grad=True
    )
    r3_nz = differentiable_factor_neutralize_fp64(s3_nz, b3_nz, ridge_lambda=1.0)
    assert abs(float(r3_nz.detach().sum())) <= 1e-55
    r3_nz.backward(torch.tensor([[1.0, float("nan"), -1.0]], dtype=torch.float64))
    assert s3_nz.grad is not None and torch.isnan(s3_nz.grad).all()
    assert b3_nz.grad is not None and torch.isnan(b3_nz.grad).all()

    # --- 7. Large-scale (> 48) EXACT oracle check on F=diag(1e-320,1e300) + fixed orth_to ---
    n_lg, k_lg = 60, 50
    a_lg = (
        torch.eye(1, dtype=torch.float64)
        .unsqueeze(0)
        .expand(n_lg, 1, 1)
        .clone()
        .requires_grad_(True)
    )
    r_lg = torch.linspace(-1.0, 1.0, n_lg, dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
    b_lg = torch.zeros((n_lg, k_lg), dtype=torch.float64)
    b_lg[0, 0] = 1e250
    b_lg[0, 1] = 1e-100
    b_lg[1, 1] = 1e-100
    for k in range(2, k_lg):
        b_lg[k, k] = 1.0
    b_lg.requires_grad_(True)
    f_lg = torch.eye(k_lg, dtype=torch.float64)
    f_lg[0, 0] = 1e-320
    f_lg[1, 1] = 1e300
    f_lg.requires_grad_(True)
    w_lg = _ExactWhitenedFactorSolveFn.apply(a_lg, r_lg, b_lg, f_lg, 1.0, False)
    w_lg.sum().backward()
    assert torch.isfinite(w_lg.detach()).all()
    assert all(
        t.grad is not None and torch.isfinite(t.grad).all() for t in (a_lg, r_lg, b_lg, f_lg)
    )
    ew_lg, el_lg, efb_lg, eff_lg = _ow_exact_oracle(
        [1.0, 1.0],
        [float(r_lg[0, 0].detach()), float(r_lg[1, 0].detach())],
        [[1e250, 1e-100], [0.0, 1e-100]],
        [[1e-320, 0.0], [0.0, 1e300]],
        [1.0, 1.0],
    )
    _assert_all_rel_close(w_lg.detach()[0, :2].tolist(), ew_lg)
    assert r_lg.grad is not None and b_lg.grad is not None and f_lg.grad is not None
    _assert_all_rel_close(r_lg.grad[:2, 0].tolist(), el_lg)
    _assert_all_rel_close(b_lg.grad[:2, :2].reshape(-1).tolist(), efb_lg)
    _assert_all_rel_close(f_lg.grad[:2, :2].reshape(-1).tolist(), eff_lg)

    b_mb_lg = torch.zeros((60, 50), dtype=torch.float64)
    b_mb_lg[0, 0], b_mb_lg[1, 0] = 1e50, -1e50
    b_mb_lg[0, 1], b_mb_lg[1, 1], b_mb_lg[2, 1], b_mb_lg[3, 1] = 1e20, -1e20, 1e20, -1e20
    for k in range(2, 50):
        b_mb_lg[k + 4, k] = 1.0
    fb_lg = _factor_neutralize_schur_factorize_single(b_mb_lg, 1.0)
    assert 0 not in fb_lg[1]["orth_to"]


def test_p1_b5_14d_pass10_decimal_speed_large_scale_oracle_and_offset_demeaning() -> None:
    """P1-B5-14D/C2/C1 (Pass 10 closure): C _decimal speed, d>48 exact oracle, offset demean."""
    import time
    from fractions import Fraction

    from mars_titan.v15.tier_b.sota_decision_models import (
        _ExactWhitenedFactorSolveFn,
        _factor_neutralize_schur_factorize_single,
        _factorize_psd_scaled_fp64,
    )

    def _exact_solve(a_m: list[list[Fraction]], b_v: list[Fraction]) -> list[Fraction]:
        n = len(b_v)
        mat = [row[:] + [b_v[i]] for i, row in enumerate(a_m)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
            mat[col], mat[piv] = mat[piv], mat[col]
            pv = mat[col][col]
            for r in range(col + 1, n):
                if mat[r][col] != 0:
                    fac = mat[r][col] / pv
                    for c in range(col + 1, n + 1):
                        mat[r][c] -= fac * mat[col][c]
        x = [Fraction(0)] * n
        for r in range(n - 1, -1, -1):
            s = mat[r][n] - sum((mat[r][c] * x[c] for c in range(r + 1, n)), Fraction(0))
            x[r] = s / mat[r][r]
        return x

    def _f2d(x: Fraction) -> float:
        if x == 0:
            return 0.0
        bd = abs(x.numerator).bit_length() - x.denominator.bit_length()
        if bd > 1025:
            return float("inf") if x.numerator > 0 else float("-inf")
        if bd < -1080:
            return 0.0
        return float(x)

    def _ow_oracle(
        sigma: list[float],
        mu: list[float],
        b_m: list[list[float]],
        f_m: list[list[float]],
        gw: list[float],
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        n_a, k_f = len(sigma), len(f_m)
        s_fr = [Fraction(float(v)) for v in sigma]
        mu_fr = [Fraction(float(v)) for v in mu]
        gw_fr = [Fraction(float(v)) for v in gw]
        b_fr = [[Fraction(float(v)) for v in row] for row in b_m]
        f_fr = [[Fraction(float(v)) for v in row] for row in f_m]
        h_m = [[Fraction(0)] * n_a for _ in range(n_a)]
        for i in range(n_a):
            h_m[i][i] = s_fr[i]
            for j in range(n_a):
                acc = Fraction(0)
                for k1 in range(k_f):
                    for k2 in range(k_f):
                        acc += b_fr[i][k1] * f_fr[k1][k2] * b_fr[j][k2]
                h_m[i][j] += acc
        w_s = _exact_solve(h_m, mu_fr)
        l_s = _exact_solve(h_m, gw_fr)
        pw = [sum((b_fr[i][k] * w_s[i] for i in range(n_a)), Fraction(0)) for k in range(k_f)]
        pl = [sum((b_fr[i][k] * l_s[i] for i in range(n_a)), Fraction(0)) for k in range(k_f)]
        g_fb = [
            _f2d(
                -(
                    l_s[i] * sum((f_fr[k][k2] * pw[k2] for k2 in range(k_f)), Fraction(0))
                    + w_s[i] * sum((f_fr[k][k2] * pl[k2] for k2 in range(k_f)), Fraction(0))
                )
            )
            for i in range(n_a)
            for k in range(k_f)
        ]
        g_ff = [
            _f2d(-Fraction(1, 2) * (pl[k1] * pw[k2] + pw[k1] * pl[k2]))
            for k1 in range(k_f)
            for k2 in range(k_f)
        ]
        return [_f2d(v) for v in w_s], [_f2d(v) for v in l_s], g_fb, g_ff

    def _chk(got: list[float], exp: list[float], rtol: float = 1e-13) -> None:
        for g, e in zip(got, exp, strict=True):
            if g == e:
                continue
            err = abs(g - e) / max(abs(e), 1e-320) if e != 0.0 else abs(g)
            assert err <= rtol, f"got={g!r} exp={e!r} rel={err:.3e}"

    ow_f = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=False,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()
    ow_t = DifferentiableMultiHorizonOWScheduler(
        MultiHorizonOWConfig(
            lambda_risk=1.0,
            enforce_neutrality=True,
            apply_box_projection=False,
            ridge_eps=0.0,
        )
    ).double()

    # --- 1. P1-B5-14C2: ALL 10 embedded N=60, K=50 OW Pass 9 repros vs exact Fraction oracle ---
    cases_60x50 = (
        (
            [[1e250, 1e-100], [0.0, 1e-100]],
            [[1e-320, 0.0], [0.0, 1e300]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            True,
        ),
        (
            [[1e22, 1e7], [0.0, 1e7]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e22, 1e22], [0.0, 1e22]],
            [[1.0, 0.0], [0.0, 1e-30]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e50, 1e20], [0.0, 1e20]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e10, 1e2], [0.0, 1e2]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e16, 1.0], [0.0, 1.0]],
            [[1.1, 0.2], [0.2, 0.9]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e22, 1e10], [-1e22, 0.0], [0.0, -1e10]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 0.0],
            [1.0, -2.0, 1.0],
            False,
        ),
        (
            [[1e50, 1e20], [-1e50, -1e20], [0.0, 1e20], [0.0, -1e20]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            False,
        ),
        (
            [[1e200, 1e-150], [0.0, 1e-150]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, 1e-300],
            [1.0, 1.0],
            [1.0, 2.0],
            False,
        ),
        (
            [[1e22, 1e22], [0.0, 1e22]],
            [[1.0, 1.0], [1.0, 1.0]],
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 2.0],
            True,
        ),
    )
    for b_sub, f_sub, sig_sub, mu_sub, gw_sub, direct in cases_60x50:
        m_s = len(sig_sub)
        n_lg, k_lg = 60, 50
        sig = torch.ones(n_lg, dtype=torch.float64)
        sig[:m_s] = torch.tensor(sig_sub, dtype=torch.float64)
        mu_v = torch.zeros(n_lg, dtype=torch.float64)
        mu_v[:m_s] = torch.tensor(mu_sub, dtype=torch.float64)
        gw_v = torch.zeros(n_lg, dtype=torch.float64)
        gw_v[:m_s] = torch.tensor(gw_sub, dtype=torch.float64)
        b_mat = torch.zeros(n_lg, k_lg, dtype=torch.float64)
        b_mat[:m_s, :2] = torch.tensor(b_sub, dtype=torch.float64)
        for k in range(2, k_lg):
            b_mat[m_s + k - 2, k] = 1.0
        f_mat = torch.eye(k_lg, dtype=torch.float64)
        f_mat[:2, :2] = torch.tensor(f_sub, dtype=torch.float64)
        if direct:
            a_t = sig.view(n_lg, 1, 1).clone().requires_grad_(True)
            r_t = mu_v.view(n_lg, 1).clone().requires_grad_(True)
            b_t = b_mat.clone().requires_grad_(True)
            f_t = f_mat.clone().requires_grad_(True)
            w = _ExactWhitenedFactorSolveFn.apply(a_t, r_t, b_t, f_t, 1.0, False)
            (w * gw_v.view(1, n_lg)).sum().backward()
            assert r_t.grad is not None and b_t.grad is not None and f_t.grad is not None
            wg = w.detach()[0, :m_s].tolist()
            mg = r_t.grad[:m_s, 0].tolist()
            bg = b_t.grad[:m_s, :2].reshape(-1).tolist()
            fg = f_t.grad[:2, :2].reshape(-1).tolist()
        else:
            mu_t = mu_v.view(1, 1, n_lg).clone().requires_grad_(True)
            b_t = b_mat.view(1, n_lg, k_lg).clone().requires_grad_(True)
            f_t = f_mat.view(1, k_lg, k_lg).clone().requires_grad_(True)
            out = ow_f(
                mu_t,
                torch.zeros(1, n_lg, dtype=torch.float64),
                sigma=sig.view(1, 1, n_lg),
                sigma_is_full=False,
                factor_B=b_t,
                factor_F=f_t,
                ow_lambda=0.0,
                gamma_temp=0.0,
            )
            (out.weights * gw_v.view(1, 1, n_lg)).sum().backward()
            assert mu_t.grad is not None and b_t.grad is not None and f_t.grad is not None
            wg = out.weights.detach()[0, 0, :m_s].tolist()
            mg = mu_t.grad[0, 0, :m_s].tolist()
            bg = b_t.grad[0, :m_s, :2].reshape(-1).tolist()
            fg = f_t.grad[0, :2, :2].reshape(-1).tolist()
        ew, el, efb, eff = _ow_oracle(sig_sub, mu_sub, b_sub, f_sub, gw_sub)
        _chk(wg, ew)
        _chk(mg, el)
        _chk(bg, efb)
        _chk(fg, eff)

    # eigh numerical-noise zeroing for rank-deficient PSD F (even past _decimal envelope!)
    f_rk1 = torch.eye(50, dtype=torch.float64)
    f_rk1[:2, :2] = 1.0
    _, _, is_c, _, s_f = _factorize_psd_scaled_fp64(f_rk1)
    assert not is_c and s_f is not None and int((s_f == 0.0).sum().item()) == 1

    # Sparse N=300, K=260 (> 256) neut=False & neut=True Schur complement exact oracle!
    for neut_sp in (False, True):
        n3, k3 = 300, 260
        a3 = torch.ones(n3, 1, 1, dtype=torch.float64, requires_grad=True)
        r3 = torch.zeros(n3, 1, dtype=torch.float64)
        r3[0, 0], r3[1, 0] = 1.0, -1.0
        r3.requires_grad_(True)
        b3 = torch.zeros(n3, k3, dtype=torch.float64)
        b3[:4, :2] = torch.tensor(
            [[1e50, 1e20], [-1e50, -1e20], [0.0, 1e20], [0.0, -1e20]], dtype=torch.float64
        )
        for k in range(2, k3):
            b3[4 + k - 2, k] = 1.0
        b3.requires_grad_(True)
        f3 = torch.eye(k3, dtype=torch.float64, requires_grad=True)
        w3 = _ExactWhitenedFactorSolveFn.apply(a3, r3, b3, f3, 1.0, neut_sp)
        gw3 = torch.zeros(1, n3, dtype=torch.float64)
        gw3[0, :4] = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
        (w3 * gw3).sum().backward()
        ew, el, _, _ = _ow_oracle(
            [1.0, 1.0, 1.0, 1.0],
            [1.0, -1.0, 0.0, 0.0],
            [[1e50, 1e20], [-1e50, -1e20], [0.0, 1e20], [0.0, -1e20]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, -1.0, 1.0, -1.0],
        )
        _chk(w3.detach()[0, :4].tolist(), ew)
        assert r3.grad is not None
        _chk(r3.grad[:4, 0].tolist(), el)

    # 4-bucket oblique chain 1e50 / 1e35 / 1e20 / 1e5
    b4_ch = [
        [1e50, 1e35, 0.0, 0.0],
        [0.0, 1e35, 1e20, 0.0],
        [0.0, 0.0, 1e20, 1e5],
        [0.0, 0.0, 0.0, 1e5],
    ]
    w4_ch = _ExactWhitenedFactorSolveFn.apply(
        torch.ones(4, 1, 1, dtype=torch.float64),
        torch.ones(4, 1, dtype=torch.float64),
        torch.tensor(b4_ch, dtype=torch.float64),
        torch.eye(4, dtype=torch.float64),
        1.0,
        False,
    )
    ew4, _, _, _ = _ow_oracle(
        [1.0] * 4,
        [1.0] * 4,
        b4_ch,
        [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)],
        [1.0] * 4,
    )
    _chk(w4_ch.detach()[0].tolist(), ew4)

    # --- 2. P1-B5-14C1: Large-scale DFN N=100/99, K=50 exact oracle + constant-offset demean ---
    s100 = torch.zeros(1, 100, dtype=torch.float64)
    s100[0, 2], s100[0, 3] = 1.0, -1.0
    s100.requires_grad_(True)
    b100 = torch.zeros(1, 100, 50, dtype=torch.float64)
    b100[0, :4, :2] = torch.tensor(
        [[1e50, 1e20], [-1e50, -1e20], [0.0, 1e20], [0.0, -1e20]], dtype=torch.float64
    )
    for k in range(2, 50):
        b100[0, 4 + 2 * (k - 2), k] = 1.0
        b100[0, 5 + 2 * (k - 2), k] = -1.0
    b100.requires_grad_(True)
    r100 = differentiable_factor_neutralize_fp64(s100, b100, ridge_lambda=1.0)
    g100 = torch.zeros(1, 100, dtype=torch.float64)
    g100[0, :4] = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    (r100 * g100).sum().backward()
    _chk(r100.detach()[0, :4].tolist(), [-5e-101, 5e-101, 5e-41, -5e-41])
    assert s100.grad is not None and b100.grad is not None
    _chk(s100.grad[0, :4].tolist(), [2.5e-141, -2.5e-141, 5e-41, -5e-41])
    _chk(b100.grad[0, :4, 0].tolist(), [5e-191, -5e-191, 5e-91, -5e-91])

    for b_hi, b_lo in ((1e22, 1e10), (1e10, 1e2)):
        s99 = torch.zeros(1, 99, dtype=torch.float64)
        s99[0, 0], s99[0, 1] = 1.0, -1.0
        s99.requires_grad_(True)
        b99 = torch.zeros(1, 99, 50, dtype=torch.float64)
        b99[0, :3, :2] = torch.tensor(
            [[b_hi, b_lo], [-b_hi, 0.0], [0.0, -b_lo]], dtype=torch.float64
        )
        for k in range(2, 50):
            b99[0, 3 + 2 * (k - 2), k] = 1.0
            b99[0, 4 + 2 * (k - 2), k] = -1.0
        b99.requires_grad_(True)
        r99 = differentiable_factor_neutralize_fp64(s99, b99, ridge_lambda=1.0)
        g99 = torch.zeros(1, 99, dtype=torch.float64)
        g99[0, :3] = torch.tensor([1.0, -2.0, 1.0], dtype=torch.float64)
        (r99 * g99).sum().backward()
        ew99, el99, efb99, _ = _ow_oracle(
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 0.0],
            [[b_hi, b_lo], [-b_hi, 0.0], [0.0, -b_lo]],
            [[1.0, 0.0], [0.0, 1.0]],
            [1.0, -2.0, 1.0],
        )
        _chk(r99.detach()[0, :3].tolist(), ew99)
        assert s99.grad is not None and b99.grad is not None
        _chk(s99.grad[0, :3].tolist(), el99)
        _chk(b99.grad[0, :3, :2].reshape(-1).tolist(), efb99)

    # Constant-offset N=3, K=1 B, simultaneous offset s/B/g, masked offset, & exposures=None
    s_off = torch.tensor([[1.0, -1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    b_off = torch.tensor([[[1e16], [1e16 + 2.0], [1e16]]], dtype=torch.float64, requires_grad=True)
    r_off = differentiable_factor_neutralize_fp64(s_off, b_off, ridge_lambda=1.0)
    (r_off * torch.tensor([[1.0, -2.0, 1.0]], dtype=torch.float64)).sum().backward()
    _chk(r_off.detach()[0].tolist(), [7.0 / 11.0, -3.0 / 11.0, -4.0 / 11.0])
    assert s_off.grad is not None and b_off.grad is not None
    _chk(s_off.grad[0].tolist(), [3.0 / 11.0, -6.0 / 11.0, 3.0 / 11.0])
    _chk(b_off.grad[0, :, 0].tolist(), [102.0 / 121.0, -72.0 / 121.0, -30.0 / 121.0])

    for vals in ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [1e16, 1e16 + 2.0, 1e16], [1e308, -1e308, 0.0]):
        sx = torch.tensor([vals], dtype=torch.float64, requires_grad=True)
        rx = differentiable_factor_neutralize_fp64(sx, None, ridge_lambda=1.0)
        (rx * torch.tensor([[1.0, -2.0, 4.0]], dtype=torch.float64)).sum().backward()
        assert torch.isfinite(rx.detach()).all()
        assert sx.grad is not None and torch.allclose(
            sx.grad, torch.tensor([[0.0, -3.0, 3.0]], dtype=torch.float64), atol=1e-14
        )
    sx_o = torch.tensor([[1e16, 1e16 + 2.0, 1e16]], dtype=torch.float64, requires_grad=True)
    rx_o = differentiable_factor_neutralize_fp64(sx_o, None, ridge_lambda=1.0)
    _chk(rx_o.detach()[0].tolist(), [-2.0 / 3.0, 4.0 / 3.0, -2.0 / 3.0])
    assert abs(float(rx_o.detach().sum())) <= 1e-15
    (rx_o * torch.tensor([[1e16, 1e16 + 2.0, 1e16]], dtype=torch.float64)).sum().backward()
    assert sx_o.grad is not None
    _chk(sx_o.grad[0].tolist(), [-2.0 / 3.0, 4.0 / 3.0, -2.0 / 3.0])

    # OW neut=True constant B=1e200 + offset r & gw
    a_c = torch.ones(3, 1, 1, dtype=torch.float64, requires_grad=True)
    r_c = torch.tensor([[1e16], [1e16 + 2.0], [1e16]], dtype=torch.float64, requires_grad=True)
    b_c = torch.full((3, 1), 1e200, dtype=torch.float64, requires_grad=True)
    f_c = torch.ones(1, 1, dtype=torch.float64, requires_grad=True)
    w_c = _ExactWhitenedFactorSolveFn.apply(a_c, r_c, b_c, f_c, 1.0, True)
    (w_c * torch.tensor([[1e16, 1e16 + 2.0, 1e16]], dtype=torch.float64)).sum().backward()
    _chk(w_c.detach()[0].tolist(), [-2.0 / 3.0, 4.0 / 3.0, -2.0 / 3.0])
    assert b_c.grad is not None and f_c.grad is not None
    assert float(b_c.grad.abs().max()) == 0.0 and float(f_c.grad.abs().max()) == 0.0

    # --- 3. P1-B5-14D: K >= N well-cond DFN zero-SV exclusion & C _decimal wall-clock bounds ---
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        # Warm LAPACK once before timing
        _ = differentiable_factor_neutralize_fp64(
            torch.randn(1, 8, dtype=torch.float64), torch.randn(1, 8, 8, dtype=torch.float64)
        )
        for k_dim in (48, 64):
            s_w = torch.randn(1, 48, dtype=torch.float64, requires_grad=True)
            b_w = torch.randn(1, 48, k_dim, dtype=torch.float64, requires_grad=True)
            b_dm_w = b_w.detach()[0] - b_w.detach()[0].mean(dim=0, keepdim=True)
            fb_w = _factor_neutralize_schur_factorize_single(b_dm_w, 1.0)
            assert len(fb_w) == 1 and not fb_w[0]["near_collinear"] and fb_w[0]["q_dd_h"] is None
            t0 = time.perf_counter()
            r_w = differentiable_factor_neutralize_fp64(s_w, b_w, ridge_lambda=1.0)
            r_w.sum().backward()
            assert (time.perf_counter() - t0) < 0.5
            assert torch.isfinite(r_w.detach()).all()

        # Dense d=48 OW (H=4, N=32, K=11, neut=True): equity sigma=1e-4 B*1e3 & cond(F)=1e12 < 0.5s
        for mode_ow, limit_s in (("equity", 0.5), ("condF", 0.5), ("mixed", 1.5)):
            mu_d = torch.randn(1, 4, 32, dtype=torch.float64, requires_grad=True)
            w0_d = torch.zeros(1, 32, dtype=torch.float64)
            sig_d = torch.full(
                (1, 4, 32), 1e-4 if mode_ow == "equity" else 1.0, dtype=torch.float64
            )
            fb_d = torch.randn(1, 32, 11, dtype=torch.float64)
            if mode_ow == "equity":
                fb_d = fb_d * 1e3
            elif mode_ow == "mixed":
                fb_d[:, :, 0] *= 1e200
                fb_d[:, :, 1] *= 1e-200
            fb_d.requires_grad_(True)
            mf_d = torch.randn(11, 11, dtype=torch.float64)
            if mode_ow == "condF":
                qf_d, _ = torch.linalg.qr(mf_d)
                ev_d = torch.logspace(0, -12, 11, dtype=torch.float64)
                ff_d = (qf_d * ev_d.unsqueeze(0)) @ qf_d.T
            else:
                ff_d = mf_d @ mf_d.T + torch.eye(11, dtype=torch.float64)
            ff_d = ff_d.unsqueeze(0).clone().requires_grad_(True)
            t0 = time.perf_counter()
            out_d = ow_t(
                mu_d,
                w0_d,
                sigma=sig_d,
                sigma_is_full=False,
                factor_B=fb_d,
                factor_F=ff_d,
                ow_lambda=0.05,
                gamma_temp=0.02,
            )
            out_d.weights.sum().backward()
            assert (time.perf_counter() - t0) < limit_s
            assert torch.isfinite(out_d.weights.detach()).all()


def test_p1_b5_15_pass11_neutrality_sigma_span_escalation_and_extreme_bounds() -> None:
    """Close Pass 10 P1-B5-15A/B/C with exact Fraction-oracle fwd+bwd checks under -W error."""
    import decimal as _dec
    from decimal import Decimal as _Decimal
    from fractions import Fraction as _Frac

    from mars_titan.v15.tier_b.sota_decision_models import (
        _assert_sym_psd_fp64,
        _col_pivoted_dd_qr_scaled_fp64,
        _dec_snap_exact_zeros,
        _ExactCoupledNeutralSolveFn,
        _ow_whitened_dec_backward,
        _ow_whitened_dec_factor_and_solve,
    )

    def _frac_solve(a_mat: list[list[_Frac]], b_vec: list[_Frac]) -> list[_Frac]:
        n = len(b_vec)
        aug = [row[:] + [b_vec[i]] for i, row in enumerate(a_mat)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            assert aug[piv][col] != 0
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for r in range(col + 1, n):
                fac = aug[r][col]
                if fac:
                    mult = fac / pv
                    for c in range(col + 1, n + 1):
                        aug[r][c] -= mult * aug[col][c]
        sol = [_Frac(0)] * n
        for r in range(n - 1, -1, -1):
            sol[r] = (aug[r][n] - sum(aug[r][c] * sol[c] for c in range(r + 1, n))) / aug[r][r]
        return sol

    def _assert_oracle(name: str, got: torch.Tensor, ref: list[float], tol: float = 1e-13) -> None:
        flat = got.detach().reshape(-1).tolist()
        assert len(flat) == len(ref), f"{name}: len {len(flat)} != {len(ref)}"
        min_norm = 2.2250738585072014e-308
        min_sub = 4.9406564584124654e-324
        for idx, (gv, rv) in enumerate(zip(flat, ref, strict=True)):
            assert math.isfinite(gv), f"{name}[{idx}] non-finite: {gv}"
            if rv == 0.0:
                assert abs(gv) <= tol, f"{name}[{idx}] got={gv!r} ref=0.0"
            else:
                bound = min_sub if abs(rv) < min_norm else abs(rv) * tol
                assert abs(gv - rv) <= bound, (
                    f"{name}[{idx}] got={gv!r} ref={rv!r} rel={abs(gv - rv) / abs(rv):.3e}"
                )

    def _oracle_ow(
        sig_hn: list[list[float]],
        mu_hn: list[list[float]],
        gw_hn: list[list[float]],
        b_nk: list[list[float]] | None,
        f_kk: list[list[float]] | None,
        *,
        neut: bool,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
        h_len = len(mu_hn)
        n_assets = len(mu_hn[0])
        k_fac = len(b_nk[0]) if b_nk is not None else 0
        hn = h_len * n_assets
        dim = hn + (h_len if neut else 0)
        mat = [[_Frac(0)] * dim for _ in range(dim)]
        f_sym = (
            [
                [(_Frac(f_kk[k1][k2]) + _Frac(f_kk[k2][k1])) / 2 for k2 in range(k_fac)]
                for k1 in range(k_fac)
            ]
            if (k_fac > 0 and f_kk is not None)
            else []
        )
        for h in range(h_len):
            for i in range(n_assets):
                mat[h * n_assets + i][h * n_assets + i] += _Frac(sig_hn[h][i])
                if k_fac > 0 and b_nk is not None:
                    for j in range(n_assets):
                        acc = _Frac(0)
                        for k1 in range(k_fac):
                            b1 = _Frac(b_nk[i][k1])
                            if b1 == 0:
                                continue
                            for k2 in range(k_fac):
                                fv = f_sym[k1][k2]
                                if fv != 0 and b_nk[j][k2] != 0.0:
                                    acc += b1 * fv * _Frac(b_nk[j][k2])
                        mat[h * n_assets + i][h * n_assets + j] += acc
            if neut:
                for i in range(n_assets):
                    mat[h * n_assets + i][hn + h] = _Frac(1)
                    mat[hn + h][h * n_assets + i] = _Frac(1)
        pad = [_Frac(0)] * h_len if neut else []
        rhs_w = [_Frac(mu_hn[h][i]) for h in range(h_len) for i in range(n_assets)] + pad
        rhs_l = [_Frac(gw_hn[h][i]) for h in range(h_len) for i in range(n_assets)] + pad
        xw = _frac_solve(mat, rhs_w)[:hn]
        xl = _frac_solve(mat, rhs_l)[:hn]
        gb_ref: list[float] = []
        gf_ref: list[float] = []
        if k_fac > 0 and b_nk is not None:
            pw = [
                [
                    sum(_Frac(b_nk[n][k]) * xw[h * n_assets + n] for n in range(n_assets))
                    for k in range(k_fac)
                ]
                for h in range(h_len)
            ]
            pl = [
                [
                    sum(_Frac(b_nk[n][k]) * xl[h * n_assets + n] for n in range(n_assets))
                    for k in range(k_fac)
                ]
                for h in range(h_len)
            ]
            gwk = [
                [sum(f_sym[k][li] * pw[h][li] for li in range(k_fac)) for k in range(k_fac)]
                for h in range(h_len)
            ]
            glk = [
                [sum(f_sym[k][li] * pl[h][li] for li in range(k_fac)) for k in range(k_fac)]
                for h in range(h_len)
            ]
            for n in range(n_assets):
                for k in range(k_fac):
                    val = -sum(
                        xl[h * n_assets + n] * gwk[h][k] + xw[h * n_assets + n] * glk[h][k]
                        for h in range(h_len)
                    )
                    gb_ref.append(float(val))
            for k1 in range(k_fac):
                for k2 in range(k_fac):
                    val = -_Frac(1, 2) * sum(
                        pl[h][k1] * pw[h][k2] + pw[h][k1] * pl[h][k2] for h in range(h_len)
                    )
                    gf_ref.append(float(val))
        return (
            [float(v) for v in xw],
            [float(v) for v in xl],
            [float(-(xl[idx] * xw[idx])) for idx in range(hn)],
            gb_ref,
            gf_ref,
        )

    def _oracle_dfn(
        s_vals: list[float], b_nk: list[list[float]], g_vals: list[float], lam: float = 1.0
    ) -> tuple[list[float], list[float], list[float]]:
        n_assets = len(s_vals)
        k_fac = len(b_nk[0])
        sf = [_Frac(v) for v in s_vals]
        gf = [_Frac(v) for v in g_vals]
        sm, gm = sum(sf) / n_assets, sum(gf) / n_assets
        sd, gd = [v - sm for v in sf], [v - gm for v in gf]
        bd = []
        for k in range(k_fac):
            col = [_Frac(b_nk[n][k]) for n in range(n_assets)]
            cm = sum(col) / n_assets
            bd.append([v - cm for v in col])
        lf = _Frac(lam)
        gram = [
            [
                sum(bd[k1][n] * bd[k2][n] for n in range(n_assets)) + (lf if k1 == k2 else _Frac(0))
                for k2 in range(k_fac)
            ]
            for k1 in range(k_fac)
        ]
        ty = _frac_solve(
            gram, [sum(bd[k][n] * sd[n] for n in range(n_assets)) for k in range(k_fac)]
        )
        tg = _frac_solve(
            gram, [sum(bd[k][n] * gd[n] for n in range(n_assets)) for k in range(k_fac)]
        )
        r_ref = [sd[n] - sum(bd[k][n] * ty[k] for k in range(k_fac)) for n in range(n_assets)]
        q_ref = [gd[n] - sum(bd[k][n] * tg[k] for k in range(k_fac)) for n in range(n_assets)]
        gb_ref = [
            -(q_ref[n] * ty[k] + r_ref[n] * tg[k]) for n in range(n_assets) for k in range(k_fac)
        ]
        return [float(v) for v in r_ref], [float(v) for v in q_ref], [float(v) for v in gb_ref]

    def _check_ow_public(
        label: str,
        sig_hn: list[list[float]],
        mu_hn: list[list[float]],
        gw_hn: list[list[float]],
        b_nk: list[list[float]] | None = None,
        f_kk: list[list[float]] | None = None,
        *,
        neut: bool = True,
        full: bool = False,
    ) -> None:
        ow = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=neut,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        h_len, n_assets = len(mu_hn), len(mu_hn[0])
        mu_t = torch.tensor([mu_hn], dtype=torch.float64, requires_grad=True)
        gw_t = torch.tensor([gw_hn], dtype=torch.float64)
        w0_t = torch.zeros(1, n_assets, dtype=torch.float64)
        if full:
            sm_t = torch.zeros(1, h_len, n_assets, n_assets, dtype=torch.float64)
            for h in range(h_len):
                for i in range(n_assets):
                    sm_t[0, h, i, i] = sig_hn[h][i]
            sig_t = sm_t.detach().clone().requires_grad_(True)
        else:
            sig_t = torch.tensor([sig_hn], dtype=torch.float64, requires_grad=True)
        b_t = (
            torch.tensor([b_nk], dtype=torch.float64, requires_grad=True)
            if b_nk is not None
            else None
        )
        f_t = (
            torch.tensor([f_kk], dtype=torch.float64, requires_grad=True)
            if f_kk is not None
            else None
        )
        out = ow(
            mu_t,
            w0_t,
            sigma=sig_t,
            sigma_is_full=full,
            factor_B=b_t,
            factor_F=f_t,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        (out.weights * gw_t).sum().backward()
        wr, gmr, gsr, gbr, gfr = _oracle_ow(sig_hn, mu_hn, gw_hn, b_nk, f_kk, neut=neut)
        _assert_oracle(f"{label}.w", out.weights, wr)
        assert mu_t.grad is not None and sig_t.grad is not None
        _assert_oracle(f"{label}.gmu", mu_t.grad, gmr)
        sig_g = torch.diagonal(sig_t.grad, dim1=-2, dim2=-1) if full else sig_t.grad
        _assert_oracle(f"{label}.gsig", sig_g, gsr)
        if b_t is not None and f_t is not None:
            assert b_t.grad is not None and f_t.grad is not None
            _assert_oracle(f"{label}.gB", b_t.grad, gbr)
            _assert_oracle(f"{label}.gF", f_t.grad, gfr)
        if neut:
            wd = out.weights.detach()
            assert float(wd.sum(dim=-1).abs().amax()) <= 1e-13 * max(
                float(wd.abs().amax()), 4.9406564584124654e-324
            )

    # Isolate & assert caller decimal.getcontext() remains 100% unmutated
    saved_ctx = _dec.getcontext().copy()
    try:
        caller_ctx = _dec.getcontext()
        caller_ctx.prec = 19
        caller_ctx.Emax = 999
        caller_ctx.Emin = -999
        caller_ctx.traps[_dec.Inexact] = True
        caller_ctx.clear_flags()

        # --- P1-B5-15A: cross-asset sigma spread + neutrality + constant-offset mu & gw ---
        _check_ow_public(
            "15A_N3_1e200",
            [[1e200, 1e-200, 1.0]],
            [[1.0, 2.0, -3.0]],
            [[1.0, -1.0, 2.0]],
            [[1.0], [0.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_N3_1e-85",
            [[1.0, 1e-85, 1.0]],
            [[1.0, 2.0, -3.0]],
            [[1.0, -1.0, 2.0]],
            [[1.0], [0.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_N2_1e200",
            [[1e200, 1e-200]],
            [[1.0, 2.0]],
            [[1.0, -1.0]],
            [[1.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_N2_1e-85",
            [[1.0, 1e-85]],
            [[1.0, 2.0]],
            [[1.0, -1.0]],
            [[1.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_N3_1e-20_noB", [[1.0, 1e-20, 1.0]], [[1.0, 2.0, -3.0]], [[1.0, -1.0, 2.0]]
        )
        _check_ow_public(
            "15A_N3_1e-20_B",
            [[1.0, 1e-20, 1.0]],
            [[1.0, 2.0, -3.0]],
            [[1.0, -1.0, 2.0]],
            [[1.0], [0.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_N3_1e-20_full",
            [[1.0, 1e-20, 1.0]],
            [[1.0, 2.0, -3.0]],
            [[1.0, -1.0, 2.0]],
            full=True,
        )
        _check_ow_public(
            "15A_N3_1e308_sub_full",
            [[1e308, 5e-324, 1.0]],
            [[1.0, 2.0, -3.0]],
            [[1.0, -1.0, 2.0]],
            full=True,
        )
        _check_ow_public(
            "15A_offset_noB",
            [[1.0, 1.0, 1.0]],
            [[1e16, 1e16 + 2.0, 1e16]],
            [[1e16, 1e16 - 1.0, 1e16 + 2.0]],
        )
        _check_ow_public(
            "15A_offset_B",
            [[1.0, 1.0, 1.0]],
            [[1e16, 1e16 + 2.0, 1e16]],
            [[1e16, 1e16 - 1.0, 1e16 + 2.0]],
            [[1.0], [-1.0], [0.0]],
            [[1.0]],
        )
        _check_ow_public(
            "15A_offset_full",
            [[1.0, 1.0, 1.0]],
            [[1e16, 1e16 + 2.0, 1e16]],
            [[1e16, 1e16 - 1.0, 1e16 + 2.0]],
            full=True,
        )
        _check_ow_public(
            "15A_mu_1e308_noB", [[1.0, 1.0, 1.0]], [[1e308, -1e308, 0.0]], [[1.0, -1.0, 2.0]]
        )
        _check_ow_public(
            "15A_mu_1e308_full",
            [[1.0, 1.0, 1.0]],
            [[1e308, -1e308, 0.0]],
            [[1.0, -1.0, 2.0]],
            full=True,
        )

        # Sylvester dyadic congruence PD gate rejects indefinite extreme matrices!
        for bad_mat in (
            [[1e200, 1e10], [1e10, 1e-200]],
            [[1e300, 2.0], [2.0, 1e-300]],
            [[1.0, 0.0], [0.0, -5e-324]],
        ):
            with pytest.raises(ValueError, match="strictly positive definite"):
                _assert_sym_psd_fp64(
                    torch.tensor(bad_mat, dtype=torch.float64), "sigma", strict_pd=True
                )

        # D4 sparse N=80, K=70 (Schur vs non-Schur exact parity, w[1] == +91.0)
        n_d4, k_d4 = 80, 70
        a_d4 = torch.ones(n_d4, 1, 1, dtype=torch.float64)
        a_d4[0, 0, 0] = 1e200
        a_d4[1, 0, 0] = 1e-200
        fb_d4 = torch.zeros(n_d4, k_d4, dtype=torch.float64)
        fb_d4[0, 0] = 1e50
        for k_i in range(1, k_d4):
            fb_d4[k_i + 1, k_i] = 1.0
        r_d4 = torch.zeros(n_d4, 1, dtype=torch.float64)
        r_d4[2:15, 0] = -14.0
        ff_d4 = torch.eye(k_d4, dtype=torch.float64)
        gw_d4 = torch.linspace(-1.0, 2.0, n_d4, dtype=torch.float64).unsqueeze(0)
        w_sch, c_sch = _ow_whitened_dec_factor_and_solve(
            a_d4, r_d4, fb_d4, ff_d4, 1.0, True, is_sparse=True
        )
        ga_s, gr_s, gb_s, gf_s = _ow_whitened_dec_backward(gw_d4, c_sch)
        w_ns, c_ns = _ow_whitened_dec_factor_and_solve(
            a_d4, r_d4, fb_d4, ff_d4, 1.0, True, is_sparse=False
        )
        ga_n, gr_n, gb_n, gf_n = _ow_whitened_dec_backward(gw_d4, c_ns)
        assert abs(float(w_sch[0, 1]) - 91.0) <= 1e-13 * 91.0
        assert abs(float(w_sch.sum())) <= 1e-13 * float(w_sch.abs().amax())
        _assert_oracle("D4.w", w_sch, w_ns.reshape(-1).tolist())
        _assert_oracle("D4.gA", ga_s, ga_n.reshape(-1).tolist())
        _assert_oracle("D4.gr", gr_s, gr_n.reshape(-1).tolist())
        _assert_oracle("D4.gB", gb_s, gb_n.reshape(-1).tolist())
        _assert_oracle("D4.gF", gf_s, gf_n.reshape(-1).tolist())

        # Mixed batch (clean + overflowing subnormal 1e-320 sigma) without autograd poisoning
        ow_mix = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=True,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        for mode in ("diag", "woodbury", "full"):
            mu_mb = torch.tensor(
                [[[1.0, 2.0, -3.0]], [[1e16, 1e16 + 2.0, 1e16]]],
                dtype=torch.float64,
                requires_grad=True,
            )
            if mode == "full":
                sm_mb = torch.zeros(2, 1, 3, 3, dtype=torch.float64)
                sm_mb[0, 0] = torch.diag(torch.tensor([1.0, 1e-20, 1.0], dtype=torch.float64))
                sm_mb[1, 0] = torch.diag(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
                sig_mb = sm_mb.clone().requires_grad_(True)
                b_mb, f_mb = None, None
            else:
                sig_mb = torch.tensor(
                    [[[1.0, 1e-320, 1.0]], [[1.0, 2.0, 3.0]]],
                    dtype=torch.float64,
                    requires_grad=True,
                )
                b_mb = (
                    torch.tensor(
                        [[[1.0], [0.0], [0.0]], [[1.0], [-1.0], [0.0]]],
                        dtype=torch.float64,
                        requires_grad=True,
                    )
                    if mode == "woodbury"
                    else None
                )
                f_mb = (
                    torch.ones(2, 1, 1, dtype=torch.float64, requires_grad=True)
                    if mode == "woodbury"
                    else None
                )
            o_mb = ow_mix(
                mu_mb,
                torch.zeros(2, 3, dtype=torch.float64),
                sigma=sig_mb,
                sigma_is_full=(mode == "full"),
                factor_B=b_mb,
                factor_F=f_mb,
                ow_lambda=0.0,
                gamma_temp=0.0,
            )
            (
                o_mb.weights
                * torch.tensor(
                    [[[1.0, -1.0, 2.0]], [[1e16, 1e16 - 1.0, 1e16 + 2.0]]], dtype=torch.float64
                )
            ).sum().backward()
            assert mu_mb.grad is not None and sig_mb.grad is not None
            assert torch.isfinite(o_mb.weights.detach()).all()
            assert torch.isfinite(mu_mb.grad).all() and torch.isfinite(sig_mb.grad).all()
            if b_mb is not None and f_mb is not None:
                assert b_mb.grad is not None and f_mb.grad is not None
                assert torch.isfinite(b_mb.grad).all() and torch.isfinite(f_mb.grad).all()

        # Non-finite cotangent propagation across all modified neutral fast/exact paths
        for bad_c in (float("nan"), float("inf"), float("-inf")):
            for is_full, is_bad in ((False, False), (False, True), (True, False), (True, True)):
                mu_nc = torch.tensor([[[1.0, 2.0, -3.0]]], dtype=torch.float64, requires_grad=True)
                sv = [1.0, 1e-20, 1.0] if is_bad else [1.0, 2.0, 3.0]
                sig_nc = (
                    torch.diag(torch.tensor(sv, dtype=torch.float64))
                    .view(1, 1, 3, 3)
                    .clone()
                    .requires_grad_(True)
                    if is_full
                    else torch.tensor([[sv]], dtype=torch.float64, requires_grad=True)
                )
                o_nc = ow_mix(
                    mu_nc,
                    torch.zeros(1, 3, dtype=torch.float64),
                    sigma=sig_nc,
                    sigma_is_full=is_full,
                    ow_lambda=0.0,
                    gamma_temp=0.0,
                )
                o_nc.weights.backward(torch.tensor([[[bad_c, 1.0, -1.0]]], dtype=torch.float64))
                assert mu_nc.grad is not None and sig_nc.grad is not None
                assert not torch.isfinite(mu_nc.grad).all()
                assert not torch.isfinite(sig_nc.grad).all()

        # Native FP64 gradcheck on _ExactCoupledNeutralSolveFn (H=2, N=3 coupled)
        q_gc = torch.diag(torch.tensor([1.0, 0.5, 2.0, 1.5, 0.8, 1.2], dtype=torch.float64))
        q_gc[0, 3] = q_gc[3, 0] = 0.2
        q_gc[1, 2] = q_gc[2, 1] = -0.15
        q_gc = q_gc.clone().requires_grad_(True)
        r_gc = torch.tensor(
            [0.3, -0.7, 1.1, -0.2, 0.5, -0.9], dtype=torch.float64, requires_grad=True
        )
        assert torch.autograd.gradcheck(
            lambda q, r: _ExactCoupledNeutralSolveFn.apply(q, r, 2, 3),
            (q_gc, r_gc),
            rtol=1e-6,
            atol=1e-8,
        )

        # --- P1-B5-15B: zero-result cancellation, UT chains (incl. k=18 > 16), 2E, H=2 bwd ---
        for nm, sc in (
            ("15B_OW_UT6", [1e28, 1e25, 1e22, 1e19, 1e16, 1e13]),
            ("15B_OW_UT4", [1e45, 1e41, 1e37, 1e33]),
            ("15B_OW_UT4_1p3", [1.3e38, 1.3e35, 1.3e32, 1.3e29]),
            ("15B_OW_UT5_eq", [1e28, 1e28, 1e28, 1e28, 1e28]),
        ):
            m = len(sc)
            b_ut = [[sc[j] if i <= j else 0.0 for j in range(m)] for i in range(m)]
            f_ut = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
            _check_ow_public(nm, [[1.0] * m], [[1.0] * m], [[1.0] * m], b_ut, f_ut, neut=False)

        for nm, sc in (
            ("15B_DFN_UT5", [1e32, 1e29, 1e26, 1e23, 1e20]),
            ("15B_DFN_UT5_1p3", [1.3e30, 1.3e27, 1.3e24, 1.3e21, 1.3e18]),
            ("15B_DFN_UT18", [10.0 ** (8.0 - 0.1 * i) for i in range(18)]),
        ):
            m = len(sc)
            b_d = [[0.0] * m for _ in range(2 * m)]
            for i in range(m):
                for j in range(i, m):
                    b_d[2 * i][j] = sc[j]
                    b_d[2 * i + 1][j] = -sc[j]
            s_d = [1.0 if i % 2 == 0 else -1.0 for i in range(2 * m)]
            g_d = [1.0 if i == 0 else (-1.0 if i == 1 else 0.0) for i in range(2 * m)]
            s_t = torch.tensor([s_d], dtype=torch.float64, requires_grad=True)
            b_t = torch.tensor([b_d], dtype=torch.float64, requires_grad=True)
            out_d = differentiable_factor_neutralize_fp64(s_t, b_t, ridge_lambda=1.0)
            (out_d * torch.tensor([g_d], dtype=torch.float64)).sum().backward()
            rr, qr, gbr = _oracle_dfn(s_d, b_d, g_d, 1.0)
            _assert_oracle(f"{nm}.r", out_d, rr)
            assert s_t.grad is not None and b_t.grad is not None
            _assert_oracle(f"{nm}.gs", s_t.grad, qr)
            _assert_oracle(f"{nm}.gB", b_t.grad, gbr)

        # Direct _dec_snap_exact_zeros must NEVER false-snap above underflow_floor
        sn_out, sn_conv = _dec_snap_exact_zeros(
            [_Decimal("1.0"), _Decimal("5.0e-155")],
            [_Decimal("1.0"), _Decimal("3.7e-80")],
            80,
        )
        assert sn_conv is False and sn_out[1] == _Decimal("5.0e-155")

        # OW 2E (subnormal F[0,0]=1e-320 + ±1e308 B + neut=True) & H=2 backward cancellation
        _check_ow_public(
            "15B_OW_2E",
            [[1.0, 1.0, 1.0]],
            [[1.0, 1.0, 0.0]],
            [[1.0, 2.0, 0.0]],
            [[1e308, 1e20], [-1e308, 1e20], [10.0, 0.0]],
            [[1e-320, 0.0], [0.0, 1.0]],
            neut=True,
        )
        _check_ow_public(
            "15B_OW_H2_cancel",
            [[1.0, 1.0], [1.0, 1.0]],
            [[1.0, 1.0], [1.0, 0.0]],
            [[1.0, 0.0], [-1.0, 0.0]],
            [[1e10], [1e-140]],
            [[1.0]],
            neut=False,
        )

        # --- P1-B5-15C: finite ±1e308 anchor subtractions + subnormal B preservation ---
        for nm, b_col in (
            ("15C_DFN_1e308", [[1e308], [-1e308], [0.0]]),
            ("15C_DFN_1p5e308", [[1.5e308], [-1.5e308], [-1.5e308]]),
        ):
            s_t = torch.tensor([[1.0, -1.0, 0.0]], dtype=torch.float64, requires_grad=True)
            b_t = torch.tensor([b_col], dtype=torch.float64, requires_grad=True)
            out_e = differentiable_factor_neutralize_fp64(s_t, b_t, ridge_lambda=1.0)
            (out_e * torch.tensor([[1.0, -2.0, 1.0]], dtype=torch.float64)).sum().backward()
            rr, qr, gbr = _oracle_dfn([1.0, -1.0, 0.0], b_col, [1.0, -2.0, 1.0], 1.0)
            _assert_oracle(f"{nm}.r", out_e, rr)
            assert s_t.grad is not None and b_t.grad is not None
            _assert_oracle(f"{nm}.gs", s_t.grad, qr)
            _assert_oracle(f"{nm}.gB", b_t.grad, gbr)

        _check_ow_public(
            "15C_OW_1e308_collinear",
            [[1.0, 1.0, 1.0]],
            [[1.0, -1.0, 2.0]],
            [[1.0, 2.0, -1.0]],
            [[1e308, 1e308], [-1e308, -1e308], [1.0, 1.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            neut=True,
        )

        # DFN subnormal B=[5e-324, 1e-323, 5e-324] (plus masked mixed subnormal + 1e308)
        s_sub = [1e200, -1e200, 0.0]
        b_sub = [[5e-324], [1e-323], [5e-324]]
        g_sub = [1.0, -2.0, 1.0]
        s_st = torch.tensor([s_sub], dtype=torch.float64, requires_grad=True)
        b_st = torch.tensor([b_sub], dtype=torch.float64, requires_grad=True)
        o_st = differentiable_factor_neutralize_fp64(s_st, b_st, ridge_lambda=1.0)
        (o_st * torch.tensor([g_sub], dtype=torch.float64)).sum().backward()
        rr_s, qr_s, gbr_s = _oracle_dfn(s_sub, b_sub, g_sub, 1.0)
        _assert_oracle("15C_DFN_sub.r", o_st, rr_s)
        assert s_st.grad is not None and b_st.grad is not None
        _assert_oracle("15C_DFN_sub.gs", s_st.grad, qr_s)
        _assert_oracle("15C_DFN_sub.gB", b_st.grad, gbr_s)

        sm_t = torch.tensor(
            [[float("nan"), 1e200, -1e200, 0.0]], dtype=torch.float64, requires_grad=True
        )
        bm_t = torch.tensor(
            [[[1e308, float("nan")], [5e-324, 1e308], [1e-323, -1e308], [5e-324, 0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        mk_t = torch.tensor([[False, True, True, True]], dtype=torch.bool)
        om_t = differentiable_factor_neutralize_fp64(sm_t, bm_t, mask=mk_t, ridge_lambda=1.0)
        (om_t * torch.tensor([[0.0, 1.0, -2.0, 1.0]], dtype=torch.float64)).sum().backward()
        rr_m, qr_m, gbr_m = _oracle_dfn(
            s_sub, [[5e-324, 1e308], [1e-323, -1e308], [5e-324, 0.0]], g_sub, 1.0
        )
        assert float(om_t.detach()[0, 0]) == 0.0
        _assert_oracle("15C_DFN_mix_mask.r", om_t[0, 1:], rr_m)
        assert sm_t.grad is not None and bm_t.grad is not None
        _assert_oracle("15C_DFN_mix_mask.gs", sm_t.grad[0, 1:], qr_m)
        _assert_oracle("15C_DFN_mix_mask.gB", bm_t.grad[0, 1:, :], gbr_m)

        # Direct dyadic extra_col_exps pre-QR verification for ±1e308 fallback path
        fb_ovf = torch.tensor([[1e308, 1e20], [-1e308, -1e20], [1.0, 0.0]], dtype=torch.float64)
        b_sh = torch.empty_like(fb_ovf)
        exps = [0, 0]
        for ki in range(2):
            _, ek = math.frexp(float(fb_ovf[:, ki].abs().amax()))
            cp = torch.ldexp(fb_ovf[:, ki], torch.tensor(-ek, dtype=torch.int64))
            b_sh[:, ki] = cp - cp[0]
            exps[ki] = ek
        q_b, r_b, e_b = _col_pivoted_dd_qr_scaled_fp64(b_sh, extra_col_exps=exps)
        assert torch.isfinite(q_b).all() and torch.isfinite(r_b).all() and e_b[0] >= 1024

        end_ctx = _dec.getcontext()
        assert (
            end_ctx.prec,
            end_ctx.Emax,
            end_ctx.Emin,
            end_ctx.traps[_dec.Inexact],
            any(end_ctx.flags.values()),
        ) == (19, 999, -999, True, False)
    finally:
        _dec.setcontext(saved_ctx)


def test_p1_b5_16_pass12_unified_cross_seam_prover_and_decimal_closure() -> None:
    """Close CARBON-XSEAM-P0-1/4, CX-B5-1/2, P1-B5-16A/B/C/D, and P2-B5-16E under -W error."""
    import decimal as _dec
    import time
    from dataclasses import replace as _dc_replace
    from fractions import Fraction as _Frac

    from mars_titan.v15.contracts.types import HorizonId
    from mars_titan.v15.families.unified_horizon_head import (
        HorizonSlot,
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.regime_killswitch_ttt import LEGAL_FM8_PARTITION_IDS
    from mars_titan.v15.tier_b.sota_decision_models import (
        _CANONICAL_FM8_PARTITION_SLOTS,
        _anchored_demean_scaled_fp64,
        _assert_sym_psd_fp64,
        _ow_whitened_dec_backward,
        _ow_whitened_dec_estimate_prec,
        _ow_whitened_dec_factor_and_solve,
        _resolve_asset_partition_groups,
        _resolve_partition_gross_budgets,
    )

    def _fsolve(a_m: list[list[_Frac]], b_v: list[_Frac]) -> list[_Frac]:
        n = len(b_v)
        aug = [row[:] + [b_v[i]] for i, row in enumerate(a_m)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
            assert aug[piv][col] != 0
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            for r in range(col + 1, n):
                if aug[r][col]:
                    mult = aug[r][col] / pv
                    for c in range(col + 1, n + 1):
                        aug[r][c] -= mult * aug[col][c]
        sol = [_Frac(0)] * n
        for r in range(n - 1, -1, -1):
            sol[r] = (aug[r][n] - sum(aug[r][c] * sol[c] for c in range(r + 1, n))) / aug[r][r]
        return sol

    def _exact_pd(m_t: torch.Tensor) -> bool:
        n = int(m_t.shape[0])
        a_m = [
            [
                _Frac(float(m_t[i, i]))
                if i == j
                else (_Frac(float(m_t[i, j])) + _Frac(float(m_t[j, i]))) / 2
                for j in range(n)
            ]
            for i in range(n)
        ]
        for k in range(n):
            if a_m[k][k] <= 0:
                return False
            for i in range(k + 1, n):
                mult = a_m[k][i] / a_m[k][k]
                for j in range(i, n):
                    a_m[i][j] -= mult * a_m[k][j]
        return True

    saved_ctx = _dec.getcontext().copy()
    try:
        caller_ctx = _dec.getcontext()
        caller_ctx.prec = 19
        caller_ctx.Emax = 999
        caller_ctx.Emin = -999
        caller_ctx.traps[_dec.Inexact] = True
        caller_ctx.clear_flags()

        # 1. CARBON-XSEAM-P0-1: HorizonId/HorizonSlot resolve by horizon_names (never raw int!)
        uhead12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
        hout12 = uhead12(torch.zeros(1, 4, 16, dtype=torch.float32))
        q_mod = hout12.quantiles_log.clone()
        q_mod[:, 0, 5, :] = -0.45 + torch.linspace(-0.20, -0.05, 19)  # H_4H
        q_mod[:, 0, 7, :] = +0.15 + torch.linspace(+0.05, +0.25, 19)  # H_O2O
        q_mod[:, 0, 8, :] = +0.22 + torch.linspace(+0.01, +0.11, 19)  # H_1W
        q_mod[:, 0, 9, :] = +0.30 + torch.linspace(+0.02, +0.12, 19)  # H_1MTH
        q_mod[:, 0, 10, :] = +0.40 + torch.linspace(+0.03, +0.15, 19)  # H_3MTH
        hout12b = _dc_replace(hout12, quantiles_log=q_mod)
        kelly = DistributionalSpectralKellyHead()
        base_s = torch.full((1, 4), 0.2, dtype=torch.float32)
        k_none = kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=None)
        k_enum = kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=HorizonId.H_O2O)
        k_slot = kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=HorizonSlot.H_O2O)
        k_int7 = kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=7)
        k_int5 = kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=5)
        assert torch.equal(k_none.dist_variance, k_enum.dist_variance)
        assert torch.equal(k_none.dist_variance, k_slot.dist_variance)
        assert torch.equal(k_none.dist_variance, k_int7.dist_variance)
        assert not torch.equal(k_enum.dist_variance, k_int5.dist_variance)
        for h_enum, exp_slot in (
            (HorizonId.H_1W, 8),
            (HorizonId.H_1MTH, 9),
            (HorizonId.H_3MTH, 10),
        ):
            assert torch.equal(
                kelly.forward_from_horizon_output(
                    hout12b, base_s, horizon_idx=h_enum
                ).dist_variance,
                kelly.forward_from_horizon_output(
                    hout12b, base_s, horizon_idx=exp_slot
                ).dist_variance,
            )
        uhead10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10))
        hout10 = uhead10(torch.zeros(1, 4, 16, dtype=torch.float32))
        assert torch.equal(
            kelly.forward_from_horizon_output(
                hout10, base_s, horizon_idx=HorizonId.H_O2O
            ).dist_variance,
            kelly.forward_from_horizon_output(hout10, base_s, horizon_idx=5).dist_variance,
        )
        with pytest.raises(ValueError, match="MISSING_HORIZON"):
            kelly.forward_from_horizon_output(hout10, base_s, horizon_idx=HorizonId.H_1MIN)
        with pytest.raises(TypeError, match="Foreign Enum"):
            kelly.forward_from_horizon_output(hout12b, base_s, horizon_idx=MarketId.US_EQ)  # type: ignore[arg-type]

        # 2. CARBON-XSEAM-P0-4: 9 legal FM-8 partition slots + reject all 12 illegal Chimera pairs
        assert _CANONICAL_FM8_PARTITION_SLOTS == 9 == len(LEGAL_FM8_PARTITION_IDS)
        all9_pg = _resolve_asset_partition_groups(
            9, asset_partition_ids=sorted(LEGAL_FM8_PARTITION_IDS)
        )
        all9_budgets = _resolve_partition_gross_budgets(
            all9_pg, total_gross_cap=1.0, explicit_partitioning=True
        )
        assert sum(_Frac(v) for v in all9_budgets) <= _Frac(1)
        assert (1.0 - sum(all9_budgets)) < 1e-14
        legal_cnt = 0
        chimera_cnt = 0
        for mk in MarketId:
            for inst in InstrumentType:
                code = int(mk) * 16 + int(inst)
                if code in LEGAL_FM8_PARTITION_IDS:
                    assert fm8_partition_code(mk, inst) == code
                    legal_cnt += 1
                else:
                    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                        fm8_partition_code(mk, inst)
                    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
                        _resolve_asset_partition_groups(1, asset_partition_ids=[code])
                    chimera_cnt += 1
        assert legal_cnt == 9 and chimera_cnt == 12

        # 3. CX-B5-2: _anchored_demean_scaled_fp64 preserves exact VJP on constant high-scale rows
        for c_val in (0.0, 1.0, 1e16, -1e16, 1e30, 1e-30):
            x_c = torch.tensor([[c_val, c_val, c_val]], dtype=torch.float64, requires_grad=True)
            u_c, e_c = _anchored_demean_scaled_fp64(
                x_c,
                torch.ones((1, 3), dtype=torch.bool),
                torch.tensor([[3.0]], dtype=torch.float64),
                torch.tensor([[True]]),
            )
            assert torch.ldexp(u_c.detach(), e_c).tolist() == [[0.0, 0.0, 0.0]]
            (
                torch.ldexp(u_c, e_c) * torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
            ).sum().backward()
            assert x_c.grad is not None and x_c.grad.tolist() == [[-1.0, 0.0, 1.0]]
        # Masked NaN slot 0 + constant active [1e16, 1e16, 1e16]
        xm_c = torch.tensor(
            [[float("nan"), 1e16, 1e16, 1e16]], dtype=torch.float64, requires_grad=True
        )
        um_c, em_c = _anchored_demean_scaled_fp64(
            xm_c,
            torch.tensor([[False, True, True, True]], dtype=torch.bool),
            torch.tensor([[3.0]], dtype=torch.float64),
            torch.tensor([[True]]),
        )
        (
            torch.ldexp(um_c, em_c) * torch.tensor([[9.0, 1.0, 2.0, 3.0]], dtype=torch.float64)
        ).sum().backward()
        assert xm_c.grad is not None and xm_c.grad.tolist() == [[0.0, -1.0, 0.0, 1.0]]

        # 4. P1-B5-16A + CX-B5-1: strict PD cone rejects outer([1, 2.25]), outer([1e150, 1e-150]),
        # and 0/500 false accepts on random 4x4 rank-1 v v^T matrices vs exact Fraction!
        for uv in ([1.0, 2.25], [1e150, 2.25e-150], [1.0, 1e-160], [1e150, 1e-150]):
            u_t = torch.tensor(uv, dtype=torch.float64)
            m_r1 = torch.outer(u_t, u_t).unsqueeze(0)
            assert not _exact_pd(m_r1[0])
            with pytest.raises(ValueError, match="strictly positive definite"):
                _assert_sym_psd_fp64(m_r1, "sigma", strict_pd=True)
        with torch.random.fork_rng():
            torch.manual_seed(0)
            false_acc = 0
            for _ in range(500):
                vr = torch.randn(4, dtype=torch.float64)
                mr = torch.outer(vr, vr)
                mr = 0.5 * (mr + mr.T)
                try:
                    _assert_sym_psd_fp64(mr, "sigma", strict_pd=True)
                    if not _exact_pd(mr):
                        false_acc += 1
                except ValueError:
                    pass
            assert false_acc == 0
        for ok_m in (
            torch.tensor([[1.0, 1.0 - 1e-15], [1.0 - 1e-15, 1.0]], dtype=torch.float64),
            torch.diag(torch.tensor([1e308, 5e-324, 1.0], dtype=torch.float64)),
            torch.tensor([[1e308, 2e-8], [2e-8, 5e-324]], dtype=torch.float64),
        ):
            _assert_sym_psd_fp64(ok_m, "sigma", strict_pd=True)

        # 5. P1-B5-16B: odd-subnormal diagonal 5e-324 preserved across coupled Q & est_prec
        ow_nf = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=False,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        ow_nt = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(
                lambda_risk=1.0,
                enforce_neutrality=True,
                apply_box_projection=False,
                ridge_eps=0.0,
            )
        ).double()
        o_sub1 = ow_nf(
            torch.tensor([[[1.0, 1e-300, -3.0]]], dtype=torch.float64),
            torch.zeros(1, 3, dtype=torch.float64),
            sigma=torch.diag(torch.tensor([1e308, 5e-324, 1.0], dtype=torch.float64)).view(
                1, 1, 3, 3
            ),
            sigma_is_full=True,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        ref_sub = float(_Frac(1e-300) / _Frac(5e-324))
        assert float(o_sub1.weights.detach()[0, 0, 0]) == 1e-308
        assert abs(float(o_sub1.weights.detach()[0, 0, 1]) - ref_sub) <= 1e-14 * ref_sub
        assert float(o_sub1.weights.detach()[0, 0, 2]) == -3.0

        o_sub2 = ow_nt(
            torch.tensor([[[1e-300, -1e-300, 0.0]]], dtype=torch.float64),
            torch.zeros(1, 3, dtype=torch.float64),
            sigma=torch.diag(torch.tensor([5e-324, 5e-324, 1.0], dtype=torch.float64)).view(
                1, 1, 3, 3
            ),
            sigma_is_full=True,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        assert abs(float(o_sub2.weights.detach()[0, 0, 0]) - ref_sub) <= 1e-14 * ref_sub
        assert float(o_sub2.weights.detach()[0, 0, 1]) == -float(o_sub2.weights.detach()[0, 0, 0])

        for d0, d1 in ((1e-323, 5e-324), (1.5e-323, 1.5e-323), (2.5e-323, 5e-324)):
            md = torch.tensor([[[0.0, 1e-300]]], dtype=torch.float64, requires_grad=True)
            od = ow_nt(
                md,
                torch.zeros(1, 2, dtype=torch.float64),
                sigma=torch.diag(torch.tensor([d0, d1], dtype=torch.float64)).view(1, 1, 2, 2),
                sigma_is_full=True,
                ow_lambda=0.0,
                gamma_temp=0.0,
            )
            (od.weights * torch.tensor([[[0.0, 1e-300]]], dtype=torch.float64)).sum().backward()
            ref_w1 = float(_Frac(1e-300) / (_Frac(d0) + _Frac(d1)))
            assert abs(float(od.weights.detach()[0, 0, 1]) - ref_w1) <= 1e-14 * ref_w1
            assert md.grad is not None and abs(float(md.grad[0, 0, 1]) - ref_w1) <= 1e-14 * ref_w1

        p_est, _ps, _mb, mf_lg, _ma = _ow_whitened_dec_estimate_prec(
            torch.ones(3, 1, 1, dtype=torch.float64),
            torch.tensor([[1e308, 1e20], [-1e308, 1e20], [10.0, 0.0]], dtype=torch.float64),
            torch.diag(torch.tensor([5e-324, 1.0], dtype=torch.float64)),
            1.0,
            True,
        )
        assert p_est > 350 and mf_lg < -322.0

        # 6. P1-B5-16C: exact structural zeros must NEVER spin to prec=4096 (< 0.5s target)
        gen = torch.Generator().manual_seed(123)
        b_half = torch.randn(1, 24, 48, generator=gen, dtype=torch.float64) * 1e6
        b_dc = torch.empty(1, 48, 48, dtype=torch.float64)
        b_dc[:, 0::2, :] = b_half
        b_dc[:, 1::2, :] = b_half
        s_dc = torch.zeros(1, 48, dtype=torch.float64)
        s_dc[0, 0] = 1.0
        s_dc[0, 1] = -1.0
        s_dc.requires_grad_(True)
        b_dc.requires_grad_(True)
        t0 = time.perf_counter()
        o_dc = differentiable_factor_neutralize_fp64(s_dc, b_dc, ridge_lambda=1.0)
        dt_dfn_dc = time.perf_counter() - t0
        (o_dc * s_dc.detach()).sum().backward()
        assert dt_dfn_dc < 1.5, f"dual-class 48x48 DFN regression: {dt_dfn_dc:.3f}s"
        assert abs(float(o_dc.detach()[0, 0]) - 1.0) < 1e-14
        assert abs(float(o_dc.detach()[0, 1]) + 1.0) < 1e-14

        b_oh = torch.randn(16, 32, generator=gen, dtype=torch.float64) * 1e10
        b_os = torch.empty(32, 32, dtype=torch.float64)
        b_os[0::2] = b_oh
        b_os[1::2] = b_oh
        r_os = torch.zeros(32, 1, dtype=torch.float64)
        r_os[0, 0] = 1.0
        r_os[1, 0] = -1.0
        t0 = time.perf_counter()
        w_os, c_os = _ow_whitened_dec_factor_and_solve(
            torch.ones(32, 1, 1, dtype=torch.float64),
            r_os,
            b_os,
            torch.eye(32, dtype=torch.float64),
            1.0,
            False,
        )
        _ = _ow_whitened_dec_backward(r_os.T, c_os)
        dt_ow_bs = time.perf_counter() - t0
        assert dt_ow_bs < 0.5 and int(c_os["prec"]) < 512, (dt_ow_bs, c_os["prec"])
        assert abs(float(w_os[0, 0]) - 1.0) < 1e-14 and abs(float(w_os[0, 1]) + 1.0) < 1e-14

        # 7. P1-B5-16D: demeaning, rhs_dec, Gram G/G_B, & OW bwd pw/plam multi-scale exactness
        g1 = torch.tensor([[1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)
        for s_sc, exp_gb in (
            (1e170, [-2.0, -2.0, 2.0, 2.0]),
            (1.0, [-2e-170, -2e-170, 2e-170, 2e-170]),
        ):
            s1 = torch.tensor(
                [[s_sc, s_sc, s_sc, -3.0 * s_sc]], dtype=torch.float64, requires_grad=True
            )
            b1 = torch.tensor(
                [[[1e10], [-1e10], [1e-150], [-1e-150]]], dtype=torch.float64, requires_grad=True
            )
            (differentiable_factor_neutralize_fp64(s1, b1, ridge_lambda=1.0) * g1).sum().backward()
            assert b1.grad is not None
            assert torch.allclose(
                b1.grad.squeeze(), torch.tensor(exp_gb, dtype=torch.float64), rtol=1e-13, atol=0.0
            )

        s2 = torch.tensor(
            [[1e170, 1e170, 1e170, -3e170, 0.0]], dtype=torch.float64, requires_grad=True
        )
        b2 = torch.tensor(
            [[[1e10], [1e-150], [-1e10], [-1e-150], [0.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        g2 = torch.tensor([[1.0, -1.0, 1.0, -1.0, 0.0]], dtype=torch.float64)
        (differentiable_factor_neutralize_fp64(s2, b2, ridge_lambda=1.0) * g2).sum().backward()
        assert b2.grad is not None
        assert torch.allclose(
            b2.grad.squeeze(),
            torch.tensor([-2.0, 2.0, -2.0, 2.0, 0.0], dtype=torch.float64),
            rtol=1e-13,
            atol=1e-15,
        )

        b3 = torch.tensor(
            [
                [
                    [1e30, 1e30],
                    [1e-100, 1e-100],
                    [-1e30, 1e30],
                    [0.0, -1e30],
                    [0.0, -1e30],
                    [-1e-100, -1e-100],
                ]
            ],
            dtype=torch.float64,
        )
        r3_a = differentiable_factor_neutralize_fp64(
            torch.tensor([[1e261, 0.0, -1e261, 0.0, 0.0, 0.0]], dtype=torch.float64), b3
        )
        assert abs(float(r3_a[0, 3]) - (-5.0)) <= 1e-13 * 5.0
        r3_b = differentiable_factor_neutralize_fp64(
            torch.tensor([[1.0, 0.0, -1.0, 0.0, 0.0, 0.0]], dtype=torch.float64), b3
        )
        assert abs(float(r3_b[0, 3]) - (-5e-261)) <= 1e-13 * 5e-261

        for b_rows, mu_row, exp_w3 in (
            (
                [
                    [1e30, 1e30],
                    [1e-100, 1e-100],
                    [-1e30, 1e30],
                    [0.0, -1e30],
                    [-1e-100, -1e-100],
                    [1e30, 0.0],
                ],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1e260],
                -2.0 / 9.0,
            ),
            (
                [[1e30, 1e30], [1e-100, 1e-100], [-1e30, 1e30], [0.0, -1e30], [1e30, 0.0]],
                [0.0, 0.0, 0.0, 0.0, 1e260],
                -1.0 / 9.0,
            ),
        ):
            n_r = len(mu_row)
            bt_r = torch.tensor([b_rows], dtype=torch.float64)
            mt_r = torch.tensor([[mu_row]], dtype=torch.float64)
            o_r = ow_nf(
                mt_r,
                torch.zeros(1, n_r, dtype=torch.float64),
                sigma=torch.ones(1, 1, n_r, dtype=torch.float64),
                sigma_is_full=False,
                factor_B=bt_r,
                factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
                ow_lambda=0.0,
                gamma_temp=0.0,
            )
            assert abs(float(o_r.weights.detach()[0, 0, 3]) - exp_w3) <= 1e-14
            # Also verify neut=True exact parity against Fraction oracle
            o_rn = ow_nt(
                mt_r,
                torch.zeros(1, n_r, dtype=torch.float64),
                sigma=torch.ones(1, 1, n_r, dtype=torch.float64),
                sigma_is_full=False,
                factor_B=bt_r,
                factor_F=torch.eye(2, dtype=torch.float64).unsqueeze(0),
                ow_lambda=0.0,
                gamma_temp=0.0,
            )
            af_n = [[_Frac(0)] * (n_r + 1) for _ in range(n_r + 1)]
            for i in range(n_r):
                af_n[i][i] = _Frac(1)
                for j in range(n_r):
                    for k_i in range(2):
                        af_n[i][j] += _Frac(b_rows[i][k_i]) * _Frac(b_rows[j][k_i])
                af_n[i][n_r] = af_n[n_r][i] = _Frac(1)
            xr_n = [float(v) for v in _fsolve(af_n, [_Frac(v) for v in mu_row] + [_Frac(0)])[:n_r]]
            for i in range(n_r):
                assert abs(float(o_rn.weights.detach()[0, 0, i]) - xr_n[i]) <= 1e-13 * max(
                    4.9406564584124654e-324, abs(xr_n[i])
                )

        # OW neut=True multi-scale B=[1e10, 1e-150, -1e10, -1e-150] (no blind anchor swallowing!)
        bn_t = torch.tensor(
            [[[1e10], [1e-150], [-1e10], [-1e-150]]], dtype=torch.float64, requires_grad=True
        )
        fn_t = torch.ones(1, 1, 1, dtype=torch.float64, requires_grad=True)
        on_t = ow_nt(
            torch.tensor([[[1e170, 1e170, 1e170, -3e170]]], dtype=torch.float64),
            torch.zeros(1, 4, dtype=torch.float64),
            sigma=torch.ones(1, 1, 4, dtype=torch.float64),
            sigma_is_full=False,
            factor_B=bn_t,
            factor_F=fn_t,
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        (
            on_t.weights * torch.tensor([[[1.0, -1.0, 1.0, -1.0]]], dtype=torch.float64)
        ).sum().backward()
        assert bn_t.grad is not None and torch.allclose(
            bn_t.grad.squeeze(),
            torch.tensor([-2.0, 2.0, -2.0, 2.0], dtype=torch.float64),
            rtol=1e-13,
            atol=1e-15,
        )

        # 8. P2-B5-16E: K=260 dense ±1e308 RHS, DFN intra-col fast_dec, & PSD neg-diagonal check
        b260 = torch.randn(1, 10, 260, generator=gen, dtype=torch.float64) * 1e6
        mu260 = torch.zeros(1, 1, 10, dtype=torch.float64)
        mu260[0, 0, 0] = 1e308
        mu260[0, 0, 1] = -1e308
        o260 = ow_nt(
            mu260,
            torch.zeros(1, 10, dtype=torch.float64),
            sigma=torch.ones(1, 1, 10, dtype=torch.float64),
            sigma_is_full=False,
            factor_B=b260,
            factor_F=torch.eye(260, dtype=torch.float64).unsqueeze(0),
            ow_lambda=0.0,
            gamma_temp=0.0,
        )
        assert torch.isfinite(o260.weights.detach()).all()

        for lam_e, b_hi, b_lo, s_hi, exp_g0 in (
            (1.0, 1.0, 1e-100, 1e100, -4.0 / 3.0),
            (1e200, 1e100, 1e-50, 1.0, (-4.0 / 3.0) * 1e-250),
        ):
            se = torch.tensor(
                [[s_hi, s_hi, s_hi, -3.0 * s_hi]], dtype=torch.float64, requires_grad=True
            )
            be = torch.tensor(
                [[[b_hi], [-b_hi], [b_lo], [-b_lo]]], dtype=torch.float64, requires_grad=True
            )
            (
                differentiable_factor_neutralize_fp64(se, be, ridge_lambda=lam_e) * g1
            ).sum().backward()
            assert be.grad is not None
            assert abs(float(be.grad[0, 0, 0]) - exp_g0) <= 1e-13 * abs(exp_g0)

        for bad_psd in ([[1e200, 0.0], [0.0, -1.0]], [[1e200, 0.0], [0.0, -1e180]]):
            with pytest.raises(ValueError, match="positive semidefinite"):
                _assert_sym_psd_fp64(
                    torch.tensor(bad_psd, dtype=torch.float64), "cross_impact", strict_pd=False
                )

        end_ctx = _dec.getcontext()
        assert (
            end_ctx.prec,
            end_ctx.Emax,
            end_ctx.Emin,
            end_ctx.traps[_dec.Inexact],
            any(end_ctx.flags.values()),
        ) == (19, 999, -999, True, False)
    finally:
        _dec.setcontext(saved_ctx)


def test_p1_b5_17_pass13_pd_certifier_sym_subnormal_and_hardening_closure() -> None:
    """Close Pass 12 P1-B5-17A/B and P2-B5-17C/D (+ symmetric horizon alias) under -W error."""
    import decimal as _dec
    import time
    from dataclasses import replace as _dc_replace
    from fractions import Fraction as _Frac

    from mars_titan.v15.families.unified_horizon_head import (
        HorizonSlot,
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.sota_decision_models import (
        _anchored_demean_scaled_fp64,
        _assert_sym_psd_fp64,
        _dec_is_strictly_pd_2d,
        _ow_whitened_dec_factor_and_solve,
        _symmetrize_preserve_diag_fp64,
    )

    def _frac_pd(m_t: torch.Tensor) -> bool:
        n = int(m_t.shape[0])
        a_m = [
            [
                _Frac(float(m_t[i, j]))
                if (i == j or float(m_t[i, j]) == float(m_t[j, i]))
                else (_Frac(float(m_t[i, j])) + _Frac(float(m_t[j, i]))) / 2
                for j in range(n)
            ]
            for i in range(n)
        ]
        for k in range(n):
            if a_m[k][k] <= 0:
                return False
            for i in range(k + 1, n):
                mult = a_m[k][i] / a_m[k][k]
                for j in range(i, n):
                    a_m[i][j] -= mult * a_m[k][j]
        return True

    saved_ctx = _dec.getcontext().copy()
    try:
        caller_ctx = _dec.getcontext()
        caller_ctx.prec = 17
        caller_ctx.Emax = 999
        caller_ctx.Emin = -999
        caller_ctx.traps[_dec.Inexact] = True
        caller_ctx.clear_flags()

        # 1. P1-B5-17A: upper-triangle Schur read (row_k[i]), exact-zero fast reject, n > 64 guard
        m_spd_razor = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 2.0, 2.0], [1.0, 2.0, 2.0 + 1e-13]], dtype=torch.float64
        )
        assert _dec_is_strictly_pd_2d(m_spd_razor) is True
        _assert_sym_psd_fp64(m_spd_razor, "sigma", strict_pd=True)

        m_indef = torch.tensor(
            [[1.0, 1.0, 1.0], [1.0, 2.0, 0.0], [1.0, 0.0, 1.5]], dtype=torch.float64
        )
        assert _dec_is_strictly_pd_2d(m_indef) is False
        with pytest.raises(ValueError, match="strictly positive definite"):
            _assert_sym_psd_fp64(m_indef, "sigma", strict_pd=True)

        m_seed3 = torch.tensor(
            [
                [1.0, 0.6284737507154365, 0.8552157598941496],
                [0.6284737507154365, 2.0968909531479243, 0.0],
                [0.8552157598941496, 0.0, 0.9011357377194351],
            ],
            dtype=torch.float64,
        )
        assert _frac_pd(m_seed3) is False
        with pytest.raises(ValueError, match="strictly positive definite"):
            _assert_sym_psd_fp64(m_seed3, "sigma", strict_pd=True)

        # 50/50 random dense 5x5 orthogonal-eigenbasis SPD matrices (cond = 1e13) accepted!
        gen0 = torch.Generator().manual_seed(0)
        eigs5 = torch.tensor([1.0, 1e-3, 1e-6, 1e-9, 1e-13], dtype=torch.float64)
        for _ in range(50):
            q_mat, _ = torch.linalg.qr(torch.randn(5, 5, generator=gen0, dtype=torch.float64))
            m5 = q_mat @ torch.diag(eigs5) @ q_mat.T
            m5 = 0.5 * (m5 + m5.T)
            assert _frac_pd(m5) is True
            _assert_sym_psd_fp64(m5, "sigma", strict_pd=True)

        # Hilbert H_10/11/12 (exact FP64 PD -> accepted); H_14 (exact non-PD -> rejected)
        for n_h in (10, 11, 12, 14):
            idx_h = torch.arange(1, n_h + 1, dtype=torch.float64)
            hilb = 1.0 / (idx_h.unsqueeze(0) + idx_h.unsqueeze(1) - 1.0)
            is_pd_ref = _frac_pd(hilb)
            assert _dec_is_strictly_pd_2d(hilb) is is_pd_ref, f"H_{n_h}"
            if is_pd_ref:
                _assert_sym_psd_fp64(hilb, f"H_{n_h}", strict_pd=True)
            else:
                with pytest.raises(ValueError, match="strictly positive definite"):
                    _assert_sym_psd_fp64(hilb, f"H_{n_h}", strict_pd=True)

        # 500 random 3x3 rank-1 v v^T trials (seed=0): 0 false accepts vs exact Fraction oracle!
        gen_r1 = torch.Generator().manual_seed(0)
        for tr_i in range(500):
            v3 = torch.randn(3, generator=gen_r1, dtype=torch.float64)
            m3 = torch.outer(v3, v3)
            m3 = 0.5 * (m3 + m3.T)
            if not _frac_pd(m3):
                with pytest.raises(ValueError, match="strictly positive definite"):
                    _assert_sym_psd_fp64(m3, f"r1_{tr_i}", strict_pd=True)

        # Exact dyadic zero 64th minor returns False immediately without spinning to prec=2048
        l64 = torch.tril(torch.ones(64, 64, dtype=torch.float64))
        d64 = torch.ones(64, dtype=torch.float64)
        d64[-1] = 0.0
        m64_z = (l64 * d64) @ l64.T
        t0_64 = time.perf_counter()
        assert _dec_is_strictly_pd_2d(m64_z) is False
        assert (time.perf_counter() - t0_64) < 0.5

        # n > 64 razor-edge bypass closed: embedded 2x2 outer([1e150, 1e-150]) & 3x3 seed3 in I_70
        m70_2 = torch.eye(70, dtype=torch.float64)
        v_ext = torch.tensor([1e150, 1e-150], dtype=torch.float64)
        m70_2[:2, :2] = torch.outer(v_ext, v_ext)
        with pytest.raises(ValueError, match="strictly positive definite"):
            _assert_sym_psd_fp64(m70_2, "sigma70_2", strict_pd=True)

        m70_3 = torch.eye(70, dtype=torch.float64)
        m70_3[:3, :3] = m_seed3
        with pytest.raises(ValueError, match="strictly positive definite"):
            _assert_sym_psd_fp64(m70_3, "sigma70_3", strict_pd=True)

        # 2. P1-B5-17B: _symmetrize_preserve_diag_fp64 keeps odd-subnormal sym off-diags + STE
        m_sub_indef = torch.tensor(
            [[2e-323, 1.5e-323], [1.5e-323, 1.5e-323]], dtype=torch.float64, requires_grad=True
        )
        s_sub = _symmetrize_preserve_diag_fp64(m_sub_indef)
        assert float(s_sub.detach()[0, 1]) == 1.5e-323 and float(s_sub.detach()[1, 0]) == 1.5e-323
        (s_sub * torch.tensor([[1.0, 3.0], [7.0, 2.0]], dtype=torch.float64)).sum().backward()
        assert m_sub_indef.grad is not None
        assert float(m_sub_indef.grad[0, 1]) == 5.0 and float(m_sub_indef.grad[1, 0]) == 5.0

        mu_sub = torch.tensor([[[1e-300, -1e-300]]], dtype=torch.float64)
        w0_sub = torch.zeros(1, 2, dtype=torch.float64)
        for m_vals in (
            [[2e-323, 1.5e-323], [1.5e-323, 1.5e-323]],
            [[2e-323, 1.5e-323], [1.5e-323, 2e-323]],
        ):
            for neut_flag in (False, True):
                ow_s = DifferentiableMultiHorizonOWScheduler(
                    MultiHorizonOWConfig(
                        lambda_risk=1.0,
                        enforce_neutrality=neut_flag,
                        apply_box_projection=False,
                        ridge_eps=0.0,
                    )
                ).double()
                sig_s = torch.tensor([[m_vals]], dtype=torch.float64, requires_grad=True)
                out_s = ow_s(
                    mu_sub,
                    w0_sub,
                    sigma=sig_s,
                    sigma_is_full=True,
                    ow_lambda=0.0,
                    gamma_temp=0.0,
                )
                wd = out_s.weights.detach()[0, 0]
                assert torch.isfinite(wd).all()
                assert float(wd[0]) > 0.0 and float(wd[1]) < 0.0
                if neut_flag and m_vals[1][1] == 1.5e-323:
                    assert (
                        abs(float(wd[0]) - 4.0480450661462125e23) <= 1e-13 * 4.0480450661462125e23
                    )
                    assert (
                        abs(float(wd[1]) + 4.0480450661462125e23) <= 1e-13 * 4.0480450661462125e23
                    )

        # 3. P2-B5-17C: direct autograd of ldexp(*_anchored_demean_scaled_fp64(...)) at |e| >= 128
        m_all = torch.ones(1, 3, dtype=torch.bool)
        den3 = torch.full((1, 1), 3.0, dtype=torch.float64)
        has1 = torch.ones(1, 1, dtype=torch.bool)
        g_lin = torch.tensor([[0.0, 1.0, 2.0]], dtype=torch.float64)
        exp_grad = torch.tensor([[-1.0, 0.0, 1.0]], dtype=torch.float64)
        for c_val in (
            -1.7976931348623157e308,
            -1e308,
            -1e100,
            -1e39,
            0.0,
            5e-324,
            1e-300,
            1e-39,
            1e16,
            1e39,
            1e308,
        ):
            xc = torch.full((1, 3), c_val, dtype=torch.float64, requires_grad=True)
            uc, ec = _anchored_demean_scaled_fp64(xc, m_all, den3, has1)
            yc = torch.ldexp(uc, ec)
            assert torch.equal(yc.detach(), torch.zeros(1, 3, dtype=torch.float64))
            (yc * g_lin).sum().backward()
            assert xc.grad is not None and torch.equal(xc.grad, exp_grad), (c_val, xc.grad)

        # 4. P2-B5-17D: (a) strict_pd=False congruence rejects diag(1e200, [[1, 2], [2, 1]])
        ci_bad = torch.tensor(
            [[1e200, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 2.0, 1.0]], dtype=torch.float64
        )
        with pytest.raises(ValueError, match="positive semidefinite"):
            _assert_sym_psd_fp64(ci_bad, "cross_impact", strict_pd=False)
        ci_zero_row = torch.tensor([[0.0, 1e-16], [1e-16, 1.0]], dtype=torch.float64)
        with pytest.raises(ValueError, match="positive semidefinite"):
            _assert_sym_psd_fp64(ci_zero_row, "cross_impact", strict_pd=False)
        ow_ci = DifferentiableMultiHorizonOWScheduler(
            MultiHorizonOWConfig(lambda_risk=1.0, enforce_neutrality=False, ridge_eps=0.0)
        ).double()
        with pytest.raises(ValueError, match="positive semidefinite"):
            ow_ci(
                torch.tensor([[[1.0, 1.0, 1.0]]], dtype=torch.float64),
                torch.zeros(1, 3, dtype=torch.float64),
                sigma=torch.tensor([[[1.0, 0.5, 0.5]]], dtype=torch.float64),
                sigma_is_full=False,
                cross_impact=ci_bad.unsqueeze(0),
                ow_lambda=0.0,
                gamma_temp=0.0,
            )

        # (b) AdaHedge turnover_omega=diag(1e308, 0, ...) emits ZERO overflow warning (-W error)
        agg = CausalAdaHedgeFixedShareAggregator(
            AdaHedgeConfig(turnover_netting_lambda=1e-10, enabled=True)
        )
        t_emit = 1_600_000_000_000_000_000
        t_mat = t_emit + 86_400_000_000_000
        agg.get_weights(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, decision_ts_ns=t_emit)
        omega_big = np.diag([1e308, 0.0, 0.0, 0.0, 0.0])
        agg.submit_feedback(
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
            emit_ts_ns=t_emit,
            matured_ts_ns=t_mat,
            losses=np.zeros(5, dtype=np.float64),
            turnover_omega=omega_big,
        )
        agg.drain_matured(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, t_mat)
        w_after = agg.snapshot(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US).weights
        assert np.all(np.isfinite(w_after)) and abs(float(w_after.sum()) - 1.0) < 1e-12

        # (c) Helper S_A off-diagonal opposing-sign Y_n cancellation (1e-120 preserved exact!)
        z_fb = torch.zeros(4, 0, dtype=torch.float64)
        z_ff = torch.zeros(0, 0, dtype=torch.float64)
        a_sa = torch.tensor(
            [
                [[1.25, 0.75], [0.75, 1.25]],
                [[1.0, 1e-120], [1e-120, 1.0]],
                [[1.25, -0.75], [-0.75, 1.25]],
                [[1.0, 0.0], [0.0, 1.0]],
            ],
            dtype=torch.float64,
        )
        r_sa = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1e120, 0.0]], dtype=torch.float64)
        w_sa, _ = _ow_whitened_dec_factor_and_solve(
            a_sa, r_sa, z_fb, z_ff, 1.0, True, is_sparse=False
        )
        w_sa_hi, _ = _ow_whitened_dec_factor_and_solve(
            a_sa, r_sa, z_fb, z_ff, 1.0, True, is_sparse=False, min_prec=320
        )
        assert float(w_sa[1].abs().amax()) > 1e-2
        assert torch.allclose(w_sa, w_sa_hi, rtol=1e-14, atol=0.0)

        # (d) Symmetric horizon alias: HorizonSlot.H_1W/H_1MTH/H_3MTH against legacy names
        uhead12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12))
        hout12 = uhead12(torch.zeros(1, 2, 16, dtype=torch.float32))
        leg_map = {"H_1W": "H_7D", "H_1MTH": "H_1M", "H_3MTH": "H_3M"}
        hout_leg = _dc_replace(
            hout12, horizon_names=tuple(leg_map.get(nm, nm) for nm in hout12.horizon_names)
        )
        kelly = DistributionalSpectralKellyHead()
        base2 = torch.zeros(1, 2, dtype=torch.float32)
        for h_slot, exp_idx in (
            (HorizonSlot.H_1W, 8),
            (HorizonSlot.H_1MTH, 9),
            (HorizonSlot.H_3MTH, 10),
        ):
            o_sl = kelly.forward_from_horizon_output(hout_leg, base2, horizon_idx=h_slot)
            o_ix = kelly.forward_from_horizon_output(hout_leg, base2, horizon_idx=exp_idx)
            assert torch.equal(o_sl.expected_return.detach(), o_ix.expected_return.detach())

        end_ctx = _dec.getcontext()
        assert (
            end_ctx.prec,
            end_ctx.Emax,
            end_ctx.Emin,
            end_ctx.traps[_dec.Inexact],
            any(end_ctx.flags.values()),
        ) == (17, 999, -999, True, False)
    finally:
        _dec.setcontext(saved_ctx)
