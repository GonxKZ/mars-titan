"""V15 Tier B Part 6: 4-Pillar Test Suite for Deep Intra-Architecture Coupling (`F1`–`F5`).

Enforces ALL 4 mandatory testing pillars (`#1641`) + `#1694` Bug-to-Property Hypothesis suites
across ALL 29 Pass 1 findings (28 behavioral + 1 receipted ownership), ALL 26 Pass 2 findings,
ALL 24 Pass 3 findings (`5 P0 + 15 P1 + 4 P2`), ALL 20 Pass 4 findings, and ALL 9 Pass 5 findings
(`1 P0 + 5 P1 + 3 P2`) + tightened test assertions:
1. Pillar 1 — Native FP64 `torch.autograd.gradcheck` (`rtol=1e-4, atol=1e-6`) on EVERY
   differentiable primitive (incl. binding-bound + locked KKT, zero-cost/deadband prox,
   radial-epsilon RMSNorm, K=0 & collinear ridge) & ALL 6 intra-block hook methods (incl. BOTH
   equal-width & unequal-width MoE external routers and ALL 9 Single-Zero `W_out=0` bridges).
2. Pillar 2 — Independent FP64 Reference Oracles (`<= 1e-10..1e-14`) incl. PUBLIC 20-atom
   Spectral-Kelly (default + non-default clamps, ruin/recovery/abstention), KKT primal-dual
   stationarity, prox convex stationarity, ridge normal equations, MIRAS-Yaad, and CVaR.
3. Pillar 3 — Deterministic `hypothesis` (`derandomize=True`) property fuzzing across timestamps,
   permutations, componentwise CVaR shocks, extreme scales (`2^-1074..1e308`), FM-8 isolation,
   multi-partition FP32/FP64 gross caps, 20-atom positive-wealth Kelly, and fail-closed guards.
4. Pillar 4 — Explicit 14-Fault Production-Injected Mutation Kill Matrix (`14/14` killed,
   `0` survivors) where every defect is injected inside production code behind UNCHANGED callers
   and UNCHANGED configuration (incl. public-output-only `kelly_fraction` halving mutant M14).
"""

from __future__ import annotations

import copy
import math
from enum import Enum, StrEnum
from unittest.mock import patch

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

import mars_titan.v15.tier_b.intra_family_deep_coupling as b6_mod
from mars_titan.v15.contracts.horizon_labels import CANONICAL_19Q_WEIGHTS
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.families.unified_horizon_head import UnifiedHorizonOutput
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    LEGAL_FM8_PARTITION_IDS,
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15FamilyHookRegistry,
    V15FamilyHookSpec,
    V15IntraFamilyCoupling,
    V15KillSwitchSignal,
    _differentiable_factor_neutralize_fp64,
    _overflow_safe_softplus_tau_fp64,
    _safe_masked_softmax_fp64,
    assert_canonical_family_id,
    coerce_killswitch_signal,
    compute_fm8_partition_codes_torch,
    envelope_smooth_cvar_fp64,
    fp64_safe_rmsnorm,
    miras_yaad_clip_tensor_fp64,
    project_box_neutral_exact_fp64,
    scale_invariant_sphere_retract_fp64,
    smooth_prox_l1_impact32_fp64,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    KillSwitchDecision,
    RegimeAlertLevel,
    miras_yaad_pseudo_huber_scale,
)

# ---------------------------------------------------------------------------
# Helpers & Deterministic Fixtures
# ---------------------------------------------------------------------------

_TS_2022_01_03: int = 1_641_168_000_000_000_000  # 2022-01-03T00:00:00Z (Mode A valid)
_TS_2022_01_04: int = 1_641_254_400_000_000_000  # 2022-01-04T00:00:00Z
_TS_2022_01_05: int = 1_641_340_800_000_000_000  # 2022-01-05T00:00:00Z
_TS_2024_01_01: int = SEAL_CUTOFF_TS_NS  # 2024-01-01T00:00:00Z (Mode A forbidden!)
_TS_2POW62: int = 1 << 62  # Exclusive upper bound in ALL modes!


class _ForeignEnum(Enum):
    BAD = 1


class _StrSubclass(str):
    """Non-exact str subclass used to verify strict type(family_id) is str."""


def _make_coupling(
    family_id: str = "F1",
    *,
    hidden_dim: int = 8,
    enabled: bool = True,
    double: bool = False,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    init_seed: int = 150601,
    moe_top_k: int | None = 2,
    isolate_init_rng: bool = True,
) -> V15IntraFamilyCoupling:
    cfg = V15DeepCouplingConfig(
        family_id=family_id,
        hidden_dim=hidden_dim,
        e_law_dim=4,
        utc_ctx_dim=4,
        gbdt_leaf_dim=6,
        physics_latent_dim=6,
        macro_state_dim=4,
        moe_top_k=moe_top_k,
        moe_ffn_dim=8,
        graph_msg_dim=6,
        narrative_surprise_dim=6,
        n_attn_heads=2,
        adv_ctx_dim=4,
        enabled=enabled,
        data_mode=data_mode,
        init_seed=init_seed,
        isolate_init_rng=isolate_init_rng,
    )
    mod = V15IntraFamilyCoupling(cfg)
    return mod.double() if double else mod


def _make_monotonic_19q(
    shape_prefix: tuple[int, ...],
    *,
    seed: int = 7,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn((*shape_prefix, 1), generator=gen, dtype=dtype) * 0.01
    steps = (
        torch.nn.functional.softplus(
            torch.randn((*shape_prefix, 19), generator=gen, dtype=dtype) * 0.3
        )
        * 0.005
    )
    q = base + torch.cumsum(steps, dim=-1) - 0.03
    return q


def _unfreeze_single_zero(coupling: V15IntraFamilyCoupling, scale: float = 0.15) -> None:
    """Nudge ALL 9 Single-Zero W_out weights away from 0 for non-trivial gradcheck/coupling."""
    gen = torch.Generator().manual_seed(9991)
    with torch.no_grad():
        for lin in (
            coupling.trunk_w_out,
            coupling.jepa_w_out,
            coupling.moe_w_out,
            coupling.router_logit_w_out,
            coupling.router_scale_w_out,
            coupling.gn_w_out,
            coupling.decision_score_w_out,
            coupling.decision_q19_w_out,
            coupling.decision_adv_w_out,
        ):
            lin.weight.copy_(
                torch.randn(lin.weight.shape, generator=gen, dtype=lin.weight.dtype) * scale
            )


def _make_ks_decision(
    *,
    ttt_lr_scale: float = 0.5,
    ttt_momentum_scale: float = 0.75,
    gross_exposure_cap: float = 0.6,
    decision_ts_ns: int = _TS_2022_01_03,
) -> KillSwitchDecision:
    return KillSwitchDecision(
        decision_ts_ns=decision_ts_ns,
        step_index=1,
        ttt_lr_scale=ttt_lr_scale,
        gross_exposure_cap=gross_exposure_cap,
        regime_alert_level=RegimeAlertLevel.ELEVATED_UNCERTAINTY,
        combined_stress=0.4,
        s_edet=0.2,
        s_turb=0.3,
        s_entropy=0.2,
        s_conf=0.1,
        edet_sr_max_ratio=2.0,
        edet_last_e_value=1.1,
        edet_alarm_active=False,
        turbulence_d=1.5,
        turbulence_zscore=0.5,
        router_entropy_norm=0.4,
        conformal_risk_ucb=0.04,
        conformal_violation=False,
        flash_crash_triggered=False,
        dominant_channel="turbulence",
        n_pending_immature=0,
        conformal_online_threshold=0.05,
        ttt_momentum_scale=ttt_momentum_scale,
    )


# ---------------------------------------------------------------------------
# Core Architectural Contract Tests (5-Family Boundary, Single-Zero, FM-8, ERA, Seal)
# ---------------------------------------------------------------------------


def test_strict_5_family_closed_registry_and_immutability() -> None:
    """Strict 5-family boundary, exact str type, and deep registry immutability (P1-B6-1)."""
    assert V15FamilyHookRegistry.canonical_families() == ("F1", "F2", "F3", "F4", "F5")
    specs = V15FamilyHookRegistry.specs()
    assert tuple(specs.keys()) == CANONICAL_FIVE_FAMILIES

    # Immutable mapping & metaclass reject mutation or reassignment
    with pytest.raises(TypeError):
        specs["F6"] = specs["F1"]  # type: ignore[index]
    with pytest.raises(PermissionError, match="permanently immutable"):
        V15FamilyHookRegistry._SPECS = {}  # type: ignore[misc]
    with pytest.raises(PermissionError, match="STRICT_5_FAMILY_BOUNDARY"):
        V15FamilyHookRegistry.register_family("F6")

    # P1-B6-1: exact str only (no str subclass, no whitespace/case normalization!)
    with pytest.raises(TypeError):
        assert_canonical_family_id(_StrSubclass("F1"))
    with pytest.raises(TypeError):
        V15DeepCouplingConfig(family_id=_StrSubclass("F1"))
    for forbidden in (
        " f1 ",
        "f1",
        "F1 ",
        "F6",
        "F0",
        "V12.5",
        "V12.6",
        "V12.7",
        "3MEM",
        "OMNI",
        "standalone_gbdt",
        "",
    ):
        with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
            assert_canonical_family_id(forbidden)
        with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
            V15DeepCouplingConfig(family_id=forbidden)

    for bad_type in (True, 1, MarketId.US_EQ, _ForeignEnum.BAD):
        with pytest.raises(TypeError):
            assert_canonical_family_id(bad_type)

    # P1-B6-1: caller-supplied mutable list cannot mutate frozen V15FamilyHookSpec!
    hooks_list = ["apply_trunk_fusion", "apply_jepa_physics_conditioning"]
    custom_spec = V15FamilyHookSpec(
        family_id="F1",
        display_name="Custom F1",
        incorporated_mechanisms=["m1"],  # type: ignore[arg-type]
        canonical_model_classes=["TitansMAC"],  # type: ignore[arg-type]
        internal_variations=["F1_titans_mac"],  # type: ignore[arg-type]
        enabled_hooks=hooks_list,  # type: ignore[arg-type]
        preserve_phase_norm=False,
        agc_mode="all",
        supports_ttt_brake=True,
    )
    hooks_list.clear()
    assert custom_spec.enabled_hooks == ("apply_trunk_fusion", "apply_jepa_physics_conditioning")

    # P0-B6-1: assert_hook_permitted enforces per-family policy!
    assert V15FamilyHookRegistry.assert_hook_permitted("F1", "modulate_ttt_write").family_id == "F1"
    with pytest.raises(PermissionError, match="HOOK_NOT_PERMITTED_FOR_FAMILY"):
        V15FamilyHookRegistry.assert_hook_permitted("F1", "apply_moe_regime_coupling")
    with pytest.raises(PermissionError, match="HOOK_NOT_PERMITTED_FOR_FAMILY"):
        V15FamilyHookRegistry.assert_hook_permitted("F3", "modulate_ttt_write")
    with pytest.raises(ValueError, match="Unknown hook"):
        V15FamilyHookRegistry.assert_hook_permitted("F2", "nonexistent_hook")

    # All internal variations & model classes resolve cleanly strictly inside F1..F5
    expected_owners = {
        "TitansMAC": "F1",
        "NeuralMemory": "F1",
        "MarsTitanThreeMemoryV3": "F1",
        "CausalThreeMemoryBank": "F1",
        "F1_3mem_continuum": "F1",
        "StandaloneHolographicBrainModel": "F2",
        "MultiScaleHolonicPhaseTower": "F2",
        "OrthogonalDualPathSymplecticNet": "F3",
        "DualPathOrthogonalSymplecticNet": "F3",
        "F3_dual_path_symplectic": "F3",
        "MMARRSTitan": "F3",
        "LoopedCrossAssetTransformer": "F3",
        "MarsTitanScalableMoELoopNet": "F3",
        "F3_scalable_moe_jepa": "F3",
        "TitansCognitiveCore": "F4",
        "F4_arsenal32": "F4",
        "MarsTitanF5ApexAgentic": "F5",
        "MarsTitanOmni5FamilyApex": "F5",
        "_OmniContinuumMemoryBank": "F5",
        "F5_omni_grand_synthesis": "F5",
    }
    for cls_name, owner in expected_owners.items():
        assert V15FamilyHookRegistry.resolve_variation_owner(cls_name) == owner

    with pytest.raises(ValueError, match="STRICT_5_FAMILY_BOUNDARY"):
        V15FamilyHookRegistry.resolve_variation_owner("UnknownSixthFamilyModel")


@pytest.mark.parametrize("family_id", CANONICAL_FIVE_FAMILIES)
def test_isolated_init_rng_and_disabled_zero_drift_all_5_families(family_id: str) -> None:
    """Unconditional RNG isolation when disabled (P1-B6-14) + exact 0.000e+00 bypass."""
    torch.manual_seed(4242)
    rng_before = torch.get_rng_state().clone()
    # Even with isolate_init_rng=False, enabled=False MUST isolate global RNG!
    coupling = _make_coupling(family_id, hidden_dim=8, enabled=False, isolate_init_rng=False)
    rng_after = torch.get_rng_state().clone()
    assert torch.equal(rng_before, rng_after), "Disabled init mutated global CPU RNG state!"

    # Verify router_* naming exists for F4/F5 AGC exclude contract
    router_names = [n for n, _ in coupling.named_parameters() if n.startswith("router_")]
    assert len(router_names) >= 3

    gen = torch.Generator().manual_seed(11)
    h = torch.randn(4, 8, generator=gen, dtype=torch.float32)
    e_law = torch.randn(4, 4, generator=gen, dtype=torch.float32)
    utc_ctx = torch.randn(4, 4, generator=gen, dtype=torch.float32)
    gbdt = torch.randn(4, 6, generator=gen, dtype=torch.float32)
    phys = torch.randn(4, 6, generator=gen, dtype=torch.float32)
    macro = torch.randn(4, 4, generator=gen, dtype=torch.float32)
    r_logits = torch.randn(4, 4, generator=gen, dtype=torch.float32)
    g_msg = torch.randn(4, 6, generator=gen, dtype=torch.float32)
    narr = torch.randn(4, 6, generator=gen, dtype=torch.float32)
    lr = torch.tensor(0.1, dtype=torch.float32)
    mom = torch.tensor(0.9, dtype=torch.float32)
    grad = torch.randn(4, 8, generator=gen, dtype=torch.float32)
    ks = _make_ks_decision(ttt_lr_scale=0.0, ttt_momentum_scale=0.0, gross_exposure_cap=0.0)
    base_scores = torch.randn(4, generator=gen, dtype=torch.float32)
    w_prev = torch.tensor([0.125, -0.125, 0.05, -0.05], dtype=torch.float32)

    assert (
        coupling.apply_trunk_fusion(h, e_law=e_law, utc_ctx=utc_ctx, gbdt_leaf_emb=gbdt) - h
    ).abs().max().item() == 0.0
    lr_m, mom_m, g_m = coupling.modulate_ttt_write(
        lr, mom, grad, killswitch_signal=ks, as_of_ts_ns=_TS_2022_01_03
    )
    assert (lr_m - lr).abs().max().item() == 0.0
    assert (mom_m - mom).abs().max().item() == 0.0
    assert (g_m - grad).abs().max().item() == 0.0
    assert not coupling.is_ttt_frozen(ks, as_of_ts_ns=_TS_2022_01_03)
    assert (
        coupling.apply_jepa_physics_conditioning(h, physics_latent=phys) - h
    ).abs().max().item() == 0.0
    moe_out = coupling.apply_moe_regime_coupling(h, r_logits, macro_state=macro)
    assert (moe_out.hidden - h).abs().max().item() == 0.0
    assert moe_out.router_logits is r_logits
    assert moe_out.total_aux_loss.item() == 0.0
    # P2-B6-1: coherent disabled MoE diagnostics (uniform probs -> entropy=1.0, available=False)
    assert moe_out.router_diagnostics_available is False
    assert torch.allclose(moe_out.router_entropy_norm, torch.ones(4, dtype=torch.float64))
    assert (
        coupling.apply_graph_narrative_attention_coupling(
            h, graph_messages=g_msg, narrative_surprise=narr
        )
        - h
    ).abs().max().item() == 0.0
    # P1-B6-2: disabled decision head preserves w_prev with trades == 0 (weights == w_prev + trades)
    dec_out = coupling.compute_end_to_end_decision_head(h, base_scores=base_scores, w_prev=w_prev)
    assert dec_out.enabled is False
    assert (dec_out.scores - base_scores).abs().max().item() == 0.0
    assert (dec_out.weights - w_prev).abs().max().item() == 0.0
    assert dec_out.trades.abs().max().item() == 0.0
    assert torch.equal(dec_out.weights, w_prev + dec_out.trades)
    assert dec_out.total_loss.item() == 0.0

    # Composed forward also exact 0.000e+00 even when enabled=True is passed (P0-B6-1)!
    h_fwd, diag = coupling(
        h, context=V15CouplingContext(e_law=e_law, physics_latent=phys), enabled=True
    )
    assert diag["enabled"] is False
    assert (h_fwd - h).abs().max().item() == 0.0


@pytest.mark.parametrize("family_id", CANONICAL_FIVE_FAMILIES)
def test_single_zero_step0_identity_and_live_step1_gradients_all_9_bridges(family_id: str) -> None:
    """ALL 9 Single-Zero W_out=0 bridges: exact 0.0 step-0 identity, live step-0 & step-1 grads."""
    coupling = _make_coupling(family_id, hidden_dim=8, enabled=True, double=True)
    gen = torch.Generator().manual_seed(123)
    h = torch.randn(4, 8, generator=gen, dtype=torch.float64) + 0.5
    e_law = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    utc_ctx = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    gbdt = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    phys = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    macro = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    r_logits_eq = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    # Unequal-width router_logits initialized to EXACT ZERO (P1-B6-11 live bridge check!)
    r_logits_neq = torch.zeros(4, 6, dtype=torch.float64)
    g_msg = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    narr = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    q19 = _make_monotonic_19q((4,), seed=99, dtype=torch.float64)
    adv = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    base_scores = torch.zeros(4, dtype=torch.float64)
    pids = torch.full((4,), 17, dtype=torch.int64)

    has_moe = "apply_moe_regime_coupling" in coupling.family_spec.enabled_hooks

    # Step 0: exact 0.000e+00 residual delta across ALL permitted residual & decision bridges!
    h1 = coupling.apply_trunk_fusion(h, e_law=e_law, utc_ctx=utc_ctx, gbdt_leaf_emb=gbdt)
    h2 = coupling.apply_jepa_physics_conditioning(h, physics_latent=phys)
    h4 = coupling.apply_graph_narrative_attention_coupling(
        h, graph_messages=g_msg, narrative_surprise=narr
    )
    dec0 = coupling.compute_end_to_end_decision_head(
        h, quantiles_19=q19, adv_ctx=adv, base_scores=base_scores, fm8_partition_id=pids
    )
    assert (h1 - h).abs().max().item() == 0.0
    assert (h2 - h).abs().max().item() == 0.0
    assert (h4 - h).abs().max().item() == 0.0
    # P1-B6-2: step-0 decision score MUST equal base_scores (0.000e+00 residual)!
    assert (dec0.scores - base_scores).abs().max().item() == 0.0

    target = torch.randn(4, 8, generator=gen, dtype=torch.float64)
    target_sc = torch.tensor([1.0, -0.5, 0.7, -1.2], dtype=torch.float64)
    loss0 = (
        (h1 * target).sum()
        + (h2 * target).sum()
        + (h4 * target).sum()
        + (dec0.scores * target_sc).sum()
    )
    expected_zero_bridges: list[tuple[str, torch.nn.Linear]] = [
        ("trunk_w_out", coupling.trunk_w_out),
        ("jepa_w_out", coupling.jepa_w_out),
        ("gn_w_out", coupling.gn_w_out),
        ("decision_score_w_out", coupling.decision_score_w_out),
        ("decision_q19_w_out", coupling.decision_q19_w_out),
        ("decision_adv_w_out", coupling.decision_adv_w_out),
    ]
    if has_moe:
        moe0_eq = coupling.apply_moe_regime_coupling(
            h, r_logits_eq, macro_state=macro, fm8_partition_id=17
        )
        moe0_neq = coupling.apply_moe_regime_coupling(
            h, r_logits_neq, macro_state=macro, fm8_partition_id=17
        )
        assert (moe0_eq.hidden - h).abs().max().item() == 0.0
        assert moe0_eq.router_logits is not None and moe0_neq.router_logits is not None
        assert (moe0_eq.router_logits - r_logits_eq).abs().max().item() == 0.0
        assert (moe0_neq.router_logits - r_logits_neq).abs().max().item() == 0.0
        target_eq = torch.randn(4, 4, generator=gen, dtype=torch.float64)
        target_neq = torch.randn(4, 6, generator=gen, dtype=torch.float64)
        loss0 = (
            loss0
            + (moe0_eq.hidden * target).sum()
            + (moe0_eq.router_logits * target_eq).sum()
            + (moe0_neq.router_logits * target_neq).sum()
        )
        expected_zero_bridges.extend(
            [
                ("moe_w_out", coupling.moe_w_out),
                ("router_logit_w_out", coupling.router_logit_w_out),
                ("router_scale_w_out", coupling.router_scale_w_out),
            ]
        )

    loss0.backward()
    for w_name, lin in expected_zero_bridges:
        assert lin.weight.grad is not None, f"{family_id}.{w_name} got None grad at step 0"
        assert torch.isfinite(lin.weight.grad).all()
        assert lin.weight.grad.abs().max().item() > 1e-6, f"FM-5 deadlock on {family_id}.{w_name}!"

    # Step 1: update W_out -> live finite gradients MUST reach ALL upstream projections!
    with torch.no_grad():
        for _, lin in expected_zero_bridges:
            assert lin.weight.grad is not None
            lin.weight.sub_(0.1 * lin.weight.grad)
    coupling.zero_grad()

    h_in = h.detach().clone().requires_grad_(True)
    dec1 = coupling.compute_end_to_end_decision_head(
        h_in, quantiles_19=q19, adv_ctx=adv, base_scores=base_scores, fm8_partition_id=pids
    )
    loss1 = (
        (
            coupling.apply_trunk_fusion(h_in, e_law=e_law, utc_ctx=utc_ctx, gbdt_leaf_emb=gbdt)
            * target
        ).sum()
        + (coupling.apply_jepa_physics_conditioning(h_in, physics_latent=phys) * target).sum()
        + (
            coupling.apply_graph_narrative_attention_coupling(
                h_in, graph_messages=g_msg, narrative_surprise=narr
            )
            * target
        ).sum()
        + (dec1.scores * target_sc).sum()
    )
    upstream_checks: list[tuple[str, Tensor]] = [
        ("trunk_val_proj", coupling.trunk_val_proj.weight),
        ("jepa_fuse_proj", coupling.jepa_fuse_proj.weight),
        ("gn_graph_proj", coupling.gn_graph_proj.weight),
        ("gn_narr_proj", coupling.gn_narr_proj.weight),
        ("decision_score_mlp", coupling.decision_score_mlp.weight),
        ("decision_q19_mlp", coupling.decision_q19_mlp.weight),
        ("decision_adv_mlp", coupling.decision_adv_mlp.weight),
    ]
    if has_moe:
        loss1 = (
            loss1
            + (
                coupling.apply_moe_regime_coupling(
                    h_in, r_logits_eq, macro_state=macro, fm8_partition_id=17
                ).hidden
                * target
            ).sum()
        )
        upstream_checks.append(("router_regime_hidden", coupling.router_regime_hidden.weight))

    loss1.backward()
    for up_name, param in upstream_checks:
        assert param.grad is not None and torch.isfinite(param.grad).all()
        assert param.grad.abs().max().item() > 1e-8, f"Dead step-1 grad on {family_id}.{up_name}"
    assert h_in.grad is not None and torch.isfinite(h_in.grad).all()


def test_hard_fm8_cross_market_isolation_forward_and_gradients() -> None:
    """Shocking CN_A (+1e5 + returns) yields literal 0.0 drift in US_EQ fwd & grad."""
    coupling = _make_coupling("F3", hidden_dim=8, enabled=True, double=True)
    _unfreeze_single_zero(coupling, scale=0.2)

    n_us, n_cn = 3, 3
    n_tot = n_us + n_cn
    mkt_ids = torch.tensor(
        [int(MarketId.US_EQ)] * n_us + [int(MarketId.CN_A)] * n_cn, dtype=torch.int64
    )
    inst_types = torch.tensor(
        [int(InstrumentType.SINGLE_STOCK_US)] * n_us + [int(InstrumentType.SINGLE_STOCK_CN)] * n_cn,
        dtype=torch.int64,
    )
    part_codes = compute_fm8_partition_codes_torch(
        mkt_ids, inst_types, expected_prefix=(n_tot,), device=torch.device("cpu")
    )
    coupling.record_moe_partition_load(
        fm8_partition_id=int(part_codes[0].item()),
        as_of_ts_ns=_TS_2022_01_03,
        observed_load_frac=[0.7, 0.1, 0.1, 0.1],
    )
    coupling.record_moe_partition_load(
        fm8_partition_id=int(part_codes[n_us].item()),
        as_of_ts_ns=_TS_2022_01_03,
        observed_load_frac=[0.1, 0.1, 0.1, 0.7],
    )

    gen = torch.Generator().manual_seed(77)
    # 2 sessions x 6 assets (3 US, 3 CN) so nonlinear Sharpe & CVaR run across sessions!
    h_base = torch.randn(2, n_tot, 8, generator=gen, dtype=torch.float64)
    e_law = torch.randn(2, n_tot, 4, generator=gen, dtype=torch.float64)
    utc_ctx = torch.randn(2, n_tot, 4, generator=gen, dtype=torch.float64)
    gbdt = torch.randn(2, n_tot, 6, generator=gen, dtype=torch.float64)
    macro = torch.randn(2, n_tot, 4, generator=gen, dtype=torch.float64)
    r_logits = torch.randn(2, n_tot, 4, generator=gen, dtype=torch.float64)
    g_msg = torch.randn(2, n_tot, 6, generator=gen, dtype=torch.float64)
    narr = torch.randn(2, n_tot, 6, generator=gen, dtype=torch.float64)
    q19 = _make_monotonic_19q((2, n_tot), seed=88, dtype=torch.float64)
    w_prev = torch.zeros(2, n_tot, dtype=torch.float64)
    adv_ctx = torch.randn(2, n_tot, 4, generator=gen, dtype=torch.float64)
    fload = torch.randn(2, n_tot, 2, generator=gen, dtype=torch.float64)
    rets = torch.randn(2, n_tot, generator=gen, dtype=torch.float64) * 0.02
    pair_mask = torch.ones((n_tot, n_tot), dtype=torch.bool)

    def _run_all(shock_cn: float, shock_ret: float) -> tuple[list[Tensor], Tensor]:
        h_in = h_base.clone()
        e_in = e_law.clone()
        m_in = macro.clone()
        g_in = g_msg.clone()
        q_in = q19.clone()
        fl_in = fload.clone()
        r_in = rets.clone()
        if shock_cn != 0.0:
            h_in[:, n_us:] = h_in[:, n_us:] + shock_cn
            e_in[:, n_us:] = e_in[:, n_us:] + shock_cn
            m_in[:, n_us:] = m_in[:, n_us:] + shock_cn
            g_in[:, n_us:] = g_in[:, n_us:] + shock_cn
            q_in[:, n_us:] = q_in[:, n_us:] + 0.5
            fl_in[:, n_us:] = fl_in[:, n_us:] + shock_cn
            r_in[:, n_us:] = r_in[:, n_us:] + shock_ret
        h_in.requires_grad_(True)
        h_tr = coupling.apply_trunk_fusion(
            h_in,
            e_law=e_in,
            utc_ctx=utc_ctx,
            gbdt_leaf_emb=gbdt,
            market_ids=mkt_ids,
            instrument_types=inst_types,
        )
        moe = coupling.apply_moe_regime_coupling(
            h_tr,
            r_logits,
            macro_state=m_in,
            fm8_partition_id=part_codes,
            as_of_ts_ns=_TS_2022_01_04,
        )
        h_gn = coupling.apply_graph_narrative_attention_coupling(
            moe.hidden,
            graph_messages=g_in,
            narrative_surprise=narr,
            pair_attention_mask=pair_mask,
            market_ids=mkt_ids,
            instrument_types=inst_types,
        )
        dec = coupling.compute_end_to_end_decision_head(
            h_gn,
            quantiles_19=q_in,
            w_prev=w_prev,
            adv_ctx=adv_ctx,
            realized_returns=r_in,
            factor_loadings=fl_in,
            market_ids=mkt_ids,
            instrument_types=inst_types,
            partition_gross_budgets={17: 0.5, 35: 0.5},
        )
        # P0-B6-6: include FULL dec.total_loss (nonlinear Sharpe + CVaR) & moe.total_aux_loss!
        loss = (
            h_gn[:, :n_us].pow(2).sum()
            + dec.weights[:, :n_us].pow(2).sum()
            + dec.total_loss
            + moe.total_aux_loss
        )
        grad_h = torch.autograd.grad(loss, h_in)[0]
        return [
            h_tr[:, :n_us],
            moe.hidden[:, :n_us],
            h_gn[:, :n_us],
            dec.weights[:, :n_us],
        ], grad_h[:, :n_us]

    outs_clean, grad_clean = _run_all(0.0, 0.0)
    outs_shock, grad_shock = _run_all(1e5, 0.5)
    for o_c, o_s in zip(outs_clean, outs_shock, strict=True):
        assert (o_c - o_s).abs().max().item() == 0.0
    assert (grad_clean - grad_shock).abs().max().item() == 0.0


def test_era_absent_minus_one_honesty_zero_delta_zero_grad_even_with_nan() -> None:
    """[ERA_ABSENT]=-1 slots tolerate sentinel NaN with exact 0.000e+00 delta and 0.000e+00 grad."""
    coupling = _make_coupling("F1", hidden_dim=8, enabled=True, double=True)
    _unfreeze_single_zero(coupling, scale=0.25)

    gen = torch.Generator().manual_seed(31)
    h = torch.randn(4, 8, generator=gen, dtype=torch.float64, requires_grad=True)
    phys = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    phys[0] = float("nan")
    phys[2] = 1e9
    phys.requires_grad_(True)
    era_mask = torch.tensor(
        [ERA_ABSENT, int(EraTag.FRESH), ERA_ABSENT, int(EraTag.STALE_PIT)], dtype=torch.int8
    )

    out = coupling.apply_jepa_physics_conditioning(h, physics_latent=phys, era_mask=era_mask)
    assert torch.isfinite(out).all()
    assert (out[0] - h[0]).abs().max().item() == 0.0
    assert (out[2] - h[2]).abs().max().item() == 0.0
    assert (out[1] - h[1]).abs().max().item() > 1e-6

    loss = out.pow(2).sum()
    loss.backward()
    assert phys.grad is not None
    assert torch.isfinite(phys.grad).all()
    assert phys.grad[0].abs().max().item() == 0.0
    assert phys.grad[2].abs().max().item() == 0.0
    assert phys.grad[1].abs().max().item() > 1e-6
    assert phys.grad[3].abs().max().item() > 1e-6

    # Active NaN MUST fail closed!
    phys_bad = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    phys_bad[1, 0] = float("nan")
    with pytest.raises(ValueError, match="NON-FINITE"):
        coupling.apply_jepa_physics_conditioning(
            h.detach(), physics_latent=phys_bad, era_mask=era_mask
        )

    # Aux physics heads honor ERA_ABSENT with sentinel NaN targets AND targets=None (P1-B6-13)
    tgt_nan = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    tgt_nan[0] = float("nan")
    tgt_nan[2] = float("nan")
    aux = coupling.compute_jepa_aux_physics_heads(
        h.detach(),
        targets={"delta_rmt_top_k": tgt_nan},
        era_mask=era_mask,
        fm8_partition_id=17,
    )
    assert torch.isfinite(aux["aux_loss"])
    assert aux["delta_rmt_top_k"][0].abs().max().item() == 0.0
    assert aux["delta_rmt_top_k"][2].abs().max().item() == 0.0


def test_mode_a_seal_signed_int64_and_foreign_enum_guards() -> None:
    """Mode A seal, < 2**62 signed clock bounds, unsigned rejection, & foreign-enum guards."""
    coupling_moe = _make_coupling("F3", hidden_dim=8, data_mode=DataMode.MODE_A_PRE2024)
    coupling_ttt = _make_coupling("F1", hidden_dim=8, data_mode=DataMode.MODE_A_PRE2024)
    h = torch.randn(3, 8, dtype=torch.float32)

    # Mode A >= 2024-01-01Z fails closed with SealViolationError (even if fm8_partition_id omitted!)
    with pytest.raises(SealViolationError):
        coupling_moe.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=_TS_2024_01_01)
    with pytest.raises(SealViolationError):
        coupling_moe.apply_moe_regime_coupling(h, as_of_ts_ns=_TS_2024_01_01)
    with pytest.raises(SealViolationError):
        coupling_moe.record_moe_partition_load(
            fm8_partition_id=17,
            as_of_ts_ns=_TS_2024_01_01,
            observed_load_frac=[0.25, 0.25, 0.25, 0.25],
        )
    with pytest.raises(SealViolationError):
        coupling_ttt.modulate_ttt_write(
            0.1,
            0.9,
            h,
            killswitch_signal=V15KillSwitchSignal(decision_ts_ns=_TS_2024_01_01),
            as_of_ts_ns=_TS_2022_01_03,
        )
    # P0-B6-3: raw string data_mode="MODE_A_PRE2024" canonicalizes & triggers SealViolationError!
    with pytest.raises(SealViolationError):
        coerce_killswitch_signal(
            V15KillSwitchSignal(decision_ts_ns=_TS_2024_01_01),
            data_mode="MODE_A_PRE2024",
        )

    # Mode B allows valid signed clocks in [2024-01-01Z, 2**62), rejects 2**62! (P0-B6-4)
    coupling_b = _make_coupling("F3", hidden_dim=8, data_mode=DataMode.MODE_B_LIVE_T0)
    out_b = coupling_b.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=_TS_2024_01_01)
    assert out_b.enabled is True
    with pytest.raises(ValueError, match="2\\*\\*62"):
        coupling_b.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=_TS_2POW62)

    # Rejects INT64_MIN, pre-1926, ALL unsigned numpy/torch dtypes, bool, and foreign Enum
    with pytest.raises(ValueError, match="INT64_MIN"):
        coupling_moe.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=INT64_MIN)
    with pytest.raises(ValueError, match="EARLIEST_VALID_TS_NS"):
        coupling_moe.apply_moe_regime_coupling(
            h, fm8_partition_id=17, as_of_ts_ns=EARLIEST_VALID_TS_NS - 1
        )
    # P0-B6-4: even IN-RANGE NumPy uint64 fails consistently with Torch unsigned rejection!
    with pytest.raises(TypeError):
        coupling_moe.apply_moe_regime_coupling(
            h,
            fm8_partition_id=17,
            as_of_ts_ns=np.array([_TS_2022_01_03], dtype=np.uint64),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        coupling_moe.apply_moe_regime_coupling(
            h,
            fm8_partition_id=17,
            as_of_ts_ns=np.array([2**64 - 1], dtype=np.uint64),  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        coupling_moe.apply_moe_regime_coupling(
            h,
            fm8_partition_id=17,
            as_of_ts_ns=True,  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="Foreign Enum"):
        V15DeepCouplingConfig(family_id="F1", data_mode=_ForeignEnum.BAD)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign Enum"):
        V15DeepCouplingConfig(family_id="F1", data_mode=MarketId.US_EQ)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Foreign Enum"):
        compute_fm8_partition_codes_torch(
            _ForeignEnum.BAD,  # type: ignore[arg-type]
            InstrumentType.SINGLE_STOCK_US,
            expected_prefix=(3,),
            device=torch.device("cpu"),
        )


def test_causal_moe_partition_history_strict_lt_idempotency_and_checkpoint() -> None:
    """Upstream selection-only bias, strict < clock, replay conflict, & state_dict restore."""
    coupling = _make_coupling("F3", hidden_dim=8, double=True, moe_top_k=2)
    _unfreeze_single_zero(coupling, scale=0.2)
    # Zero router hidden weights so raw logits == 0 -> exact bias sensitivity on Top-2 selection!
    with torch.no_grad():
        coupling.router_regime_hidden.weight.zero_()
        coupling.router_regime_hidden.bias.zero_()
    h = torch.randn(3, 8, generator=torch.Generator().manual_seed(5), dtype=torch.float64)

    out_t1_before = coupling.apply_moe_regime_coupling(
        h, fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03
    )
    # Record heavy load on expert 0 at T2 -> pushes bias[0] < 0, bias[1..3] > 0
    coupling.record_moe_partition_load(
        fm8_partition_id=17,
        as_of_ts_ns=_TS_2022_01_04,
        observed_load_frac=[1.0, 0.0, 0.0, 0.0],
        bias_step=0.5,
    )
    # Query at T1 < T2 & T2 == T2: MUST be 0.000e+00 identical to before!
    out_t1_after = coupling.apply_moe_regime_coupling(
        h, fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03
    )
    out_t2_same = coupling.apply_moe_regime_coupling(
        h, fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_04
    )
    assert (out_t1_before.regime_probs - out_t1_after.regime_probs).abs().max().item() == 0.0
    assert (out_t1_before.regime_probs - out_t2_same.regime_probs).abs().max().item() == 0.0

    # Query at T3 > T2: Top-2 sparse selection MUST flip (dropping expert 0), while UNBIASED
    # full_regime_probs stays exact (0.25, 0.25, 0.25, 0.25) and entropy stays 1.0! (P1-B6-11)
    out_t3 = coupling.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_05)
    assert (out_t3.regime_probs - out_t1_before.regime_probs).abs().max().item() > 0.25
    assert out_t3.regime_probs[:, 0].abs().max().item() == 0.0
    assert out_t3.full_regime_probs is not None
    assert torch.allclose(
        out_t3.full_regime_probs, torch.full((3, 4), 0.25, dtype=torch.float64), atol=1e-15
    )
    assert torch.allclose(
        out_t3.router_entropy_norm, torch.ones(3, dtype=torch.float64), atol=1e-15
    )

    # Identical replay at T2 is idempotent; conflicting replay FAILS CLOSED (P1-B6-12)!
    coupling.record_moe_partition_load(
        fm8_partition_id=17,
        as_of_ts_ns=_TS_2022_01_04,
        observed_load_frac=[1.0, 0.0, 0.0, 0.0],
        bias_step=0.5,
    )
    with pytest.raises(ValueError, match="CONFLICTING_MOE_HISTORY_REPLAY"):
        coupling.record_moe_partition_load(
            fm8_partition_id=17,
            as_of_ts_ns=_TS_2022_01_04,
            observed_load_frac=[0.25, 0.25, 0.25, 0.25],
            bias_step=0.5,
        )

    # Checkpoint state_dict / load_state_dict preserves history cleanly (P1-B6-12)!
    fresh = _make_coupling("F3", hidden_dim=8, double=True, moe_top_k=2)
    fresh.load_state_dict(coupling.state_dict())
    out_t3_restored = fresh.apply_moe_regime_coupling(
        h, fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_05
    )
    assert (out_t3.regime_probs - out_t3_restored.regime_probs).abs().max().item() == 0.0

    # Non-monotonic timestamp fails closed
    with pytest.raises(ValueError, match="Non-monotonic"):
        coupling.record_moe_partition_load(
            fm8_partition_id=17,
            as_of_ts_ns=_TS_2022_01_03,
            observed_load_frac=[0.25, 0.25, 0.25, 0.25],
        )


# ---------------------------------------------------------------------------
# Dedicated Astra Max Pass 1 (28 behavioral + 1 receipted ownership = 29) & Pass 2 (26) Tests
# ---------------------------------------------------------------------------


def test_p0_b6_1_master_context_family_per_hook_logical_and_gating() -> None:
    """P0-B6-1: master/context/family/per-hook logical AND + preserved per-hook toggles."""
    c_f1 = _make_coupling("F1", hidden_dim=8, double=True)
    _unfreeze_single_zero(c_f1, scale=0.2)
    h = torch.randn(3, 8, generator=torch.Generator().manual_seed(10), dtype=torch.float64)
    ks_freeze = V15KillSwitchSignal(
        ttt_lr_scale=0.0, ttt_momentum_scale=0.0, decision_ts_ns=_TS_2022_01_03
    )

    # Master disable CANNOT be overridden by enabled=True!
    c_f1.set_enabled(False)
    lr_m, mom_m, _ = c_f1.modulate_ttt_write(
        0.5, 0.8, None, killswitch_signal=ks_freeze, as_of_ts_ns=_TS_2022_01_03, enabled=True
    )
    assert lr_m == 0.5 and mom_m == 0.8

    # Per-hook toggle preserved across master disable -> enable cycle!
    c_f1.set_enabled(True)
    c_f1.set_hook_enabled("apply_trunk_fusion", False)
    c_f1.set_enabled(False)
    c_f1.set_enabled(True)
    assert c_f1.is_hook_enabled("apply_trunk_fusion") is False
    assert (c_f1.apply_trunk_fusion(h, enabled=True) - h).abs().max().item() == 0.0

    # forward(enabled=True) CANNOT override context.enabled=False!
    ctx_off = V15CouplingContext(
        physics_latent=torch.randn(3, 6, dtype=torch.float64), enabled=False
    )
    out_off, diag_off = c_f1(h, context=ctx_off, enabled=True)
    assert diag_off["enabled"] is False
    assert (out_off - h).abs().max().item() == 0.0

    # F1 spec omits MoE: F1 composed forward & direct call skip MoE cleanly; cannot enable MoE!
    with pytest.raises(PermissionError, match="HOOK_NOT_PERMITTED_FOR_FAMILY"):
        c_f1.set_hook_enabled("apply_moe_regime_coupling", True)
    _, diag_f1 = c_f1(h, context=V15CouplingContext())
    assert diag_f1["moe_enabled"] is False
    assert diag_f1["moe_aux_loss"].item() == 0.0

    # Public history writer & ortho loss gated when master is off!
    c_f3 = _make_coupling("F3", hidden_dim=8, double=True)
    c_f3.set_enabled(False)
    c_f3.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=[1, 0, 0, 0]
    )
    assert len(c_f3._moe_partition_history) == 0
    o_l, s_l = c_f3.compute_moe_orthogonality_losses_fp64()
    assert o_l.item() == 0.0 and s_l.item() == 0.0


def test_p0_b6_2_legal_9_code_fm8_no_conflicts_no_lossy_casts_mandatory_cross_token() -> None:
    """P0-B6-2: strict 9-code legal allowlist, reject conflicts/lossy casts, mandatory cross-tok."""
    assert len(LEGAL_FM8_PARTITION_IDS) == 9
    dev = torch.device("cpu")

    # Illegal combo (US_EQ=1, CRYPTO_SPOT=4 -> code 20) rejected!
    with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
        compute_fm8_partition_codes_torch(
            MarketId.US_EQ, InstrumentType.CRYPTO_SPOT, expected_prefix=(2,), device=dev
        )
    # Mixed boolean/int sequence [True, 1] preserves provenance & raises TypeError!
    with pytest.raises(TypeError, match="boolean"):
        compute_fm8_partition_codes_torch(
            [True, 1],
            [1, 1],
            expected_prefix=(2,),
            device=dev,  # type: ignore[list-item]
        )

    c_f3 = _make_coupling("F3", hidden_dim=8, double=True)
    h = torch.randn(2, 8, dtype=torch.float64)

    # Raw MoE reader/writer reject illegal 0 and 127, AND reject complex tensor 17+1j!
    for bad_pid in (0, 127, 20):
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            c_f3.record_moe_partition_load(
                fm8_partition_id=bad_pid,
                as_of_ts_ns=_TS_2022_01_03,
                observed_load_frac=[0.25, 0.25, 0.25, 0.25],
            )
        with pytest.raises(ValueError, match="ILLEGAL_FM8_PARTITION_ID"):
            c_f3.apply_moe_regime_coupling(h, fm8_partition_id=bad_pid)

    with pytest.raises(TypeError):
        c_f3.apply_moe_regime_coupling(
            h, fm8_partition_id=torch.tensor([17 + 1j, 17 + 0j], dtype=torch.complex128)
        )

    # Conflicting (market_ids, instrument_types) -> (17, 18) vs fm8_partition_id=17 fails closed!
    ctx_conflict = V15CouplingContext(
        market_ids=[MarketId.US_EQ, MarketId.US_EQ],
        instrument_types=[InstrumentType.SINGLE_STOCK_US, InstrumentType.CRSP_PORTFOLIO_1926],
        fm8_partition_id=17,
    )
    with pytest.raises(ValueError, match="CONFLICTING_FM8_PARTITION_ID"):
        c_f3(h, context=ctx_conflict)

    # Cross-token pairwise attention & decision head require explicit FM-8 partition identity!
    gm = torch.randn(2, 6, dtype=torch.float64)
    pm = torch.ones((2, 2), dtype=torch.bool)
    with pytest.raises(ValueError, match="FM8_PARTITION_ID_REQUIRED"):
        c_f3.apply_graph_narrative_attention_coupling(h, graph_messages=gm, pair_attention_mask=pm)
    with pytest.raises(ValueError, match="FM8_PARTITION_ID_REQUIRED"):
        c_f3.compute_end_to_end_decision_head(h)


def test_p0_b6_3_killswitch_causal_clock_and_timeless_default() -> None:
    """P0-B6-3: reject future kill-switch controls, require clock on active signal, timeless id."""
    c_f1 = _make_coupling("F1", hidden_dim=8, double=True)
    h = torch.randn(2, 8, dtype=torch.float64)
    ks_future = _make_ks_decision(
        ttt_lr_scale=0.0, gross_exposure_cap=0.2, decision_ts_ns=_TS_2022_01_04
    )

    # Future signal (2022-01-04) rejected at earlier caller clock (2022-01-03) across ALL consumers!
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1.modulate_ttt_write(
            0.5, 0.9, h, killswitch_signal=ks_future, as_of_ts_ns=_TS_2022_01_03
        )
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1.is_ttt_frozen(ks_future, as_of_ts_ns=_TS_2022_01_03)
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1.compute_end_to_end_decision_head(
            h, fm8_partition_id=17, killswitch_signal=ks_future, as_of_ts_ns=_TS_2022_01_03
        )
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1(
            h,
            context=V15CouplingContext(
                fm8_partition_id=17,
                w_prev=torch.zeros(2, dtype=torch.float64),
                killswitch_signal=ks_future,
                as_of_ts_ns=_TS_2022_01_03,
            ),
        )

    # Active signal/mapping omitting decision_ts_ns fails closed!
    with pytest.raises(ValueError, match="KILLSWITCH_CLOCK_REQUIRED"):
        c_f1.modulate_ttt_write(
            0.5, 0.9, h, killswitch_signal={"ttt_lr_scale": 0.2}, as_of_ts_ns=_TS_2022_01_03
        )
    # Timed signal with caller as_of_ts_ns=None or EMPTY tensor fails closed!
    with pytest.raises(ValueError, match="CALLER_CLOCK_REQUIRED"):
        c_f1.modulate_ttt_write(0.5, 0.9, h, killswitch_signal=ks_future)
    with pytest.raises(ValueError, match="EMPTY_CALLER_CLOCK"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            h,
            killswitch_signal=ks_future,
            as_of_ts_ns=torch.empty(0, dtype=torch.int64),
        )

    # Explicit timeless neutral identity returns ALL 3 TTT inputs unchanged (incl. unclipped grad)!
    ks_id = V15KillSwitchSignal.timeless_identity()
    g_raw = torch.tensor([4.0], dtype=torch.float64)
    lr_o, mom_o, g_o = c_f1.modulate_ttt_write(0.5, 0.9, g_raw, killswitch_signal=ks_id)
    assert lr_o == 0.5 and mom_o == 0.9 and torch.equal(g_o, g_raw)


def test_p0_b6_4_moe_clock_required_shape_isolation_and_bounds() -> None:
    """P0-B6-4: no hist[-1] fallback, no mismatched-shape global min, exact per-token clocks."""
    c_f3 = _make_coupling("F3", hidden_dim=8, double=True, moe_top_k=2)
    with torch.no_grad():
        c_f3.router_regime_hidden.weight.zero_()
        c_f3.router_regime_hidden.bias.zero_()
    ts_9 = _TS_2022_01_03
    ts_10 = _TS_2022_01_03 + 1_000_000_000
    ts_11 = _TS_2022_01_03 + 2_000_000_000
    ts_12 = _TS_2022_01_03 + 3_000_000_000

    c_f3.record_moe_partition_load(
        fm8_partition_id=17,
        as_of_ts_ns=ts_10,
        observed_load_frac=[1.0, 0.0, 0.0, 0.0],
        bias_step=0.5,
    )

    h = torch.randn(2, 2, 8, dtype=torch.float64)
    pids = torch.tensor([17, 18], dtype=torch.int64)

    # as_of_ts_ns=None or empty or mismatched shape fails closed!
    with pytest.raises(ValueError, match="MOE_CLOCK_REQUIRED"):
        c_f3.apply_moe_regime_coupling(h, fm8_partition_id=pids, as_of_ts_ns=None)
    with pytest.raises(ValueError, match="empty shape"):
        c_f3.apply_moe_regime_coupling(
            h, fm8_partition_id=pids, as_of_ts_ns=torch.empty((0,), dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="AMBIGUOUS_CLOCK_SHAPE"):
        c_f3.apply_moe_regime_coupling(
            h,
            fm8_partition_id=pids,
            as_of_ts_ns=torch.tensor([ts_12, ts_9, ts_11], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="AMBIGUOUS_CLOCK_SHAPE"):
        c_f3.apply_moe_regime_coupling(
            h,
            fm8_partition_id=pids,
            as_of_ts_ns=torch.tensor([ts_9, ts_12], dtype=torch.int64),
        )

    # Per-token clock (2, 2): changing ONLY code-18's clock 9 -> 11 NEVER alters code-17 at ts_12!
    clk_a = torch.tensor([[ts_12, ts_9], [ts_12, ts_9]], dtype=torch.int64)
    clk_b = torch.tensor([[ts_12, ts_11], [ts_12, ts_11]], dtype=torch.int64)
    out_a = c_f3.apply_moe_regime_coupling(h, fm8_partition_id=pids, as_of_ts_ns=clk_a)
    out_b = c_f3.apply_moe_regime_coupling(h, fm8_partition_id=pids, as_of_ts_ns=clk_b)
    assert (out_a.regime_probs[:, 0] - out_b.regime_probs[:, 0]).abs().max().item() == 0.0
    assert out_a.regime_probs[:, 0, 0].abs().max().item() == 0.0  # saw ts_10 < ts_12!


def test_p0_b6_5_locked_asset_signal_isolation_and_held_return_validity() -> None:
    """P0-B6-5: locked asset signal/NaN NEVER moves tradable weights; held locked return checked."""
    c_f5 = _make_coupling("F5", hidden_dim=8, double=True)
    h = torch.zeros(3, 8, dtype=torch.float64)
    fl = torch.tensor([[1.0], [0.0], [-1.0]], dtype=torch.float64)
    trad = torch.tensor([True, True, False])
    w_prev = torch.zeros(3, dtype=torch.float64)

    # Astra exact witness: changing ONLY locked asset's base_score 0 -> 0.1 gives 0.0 drift!
    d0 = c_f5.compute_end_to_end_decision_head(
        h,
        base_scores=torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64),
        w_prev=w_prev,
        factor_loadings=fl,
        tradable_mask=trad,
        fm8_partition_id=17,
    )
    d1 = c_f5.compute_end_to_end_decision_head(
        h,
        base_scores=torch.tensor([0.0, 0.0, 0.1], dtype=torch.float64),
        w_prev=w_prev,
        factor_loadings=fl,
        tradable_mask=trad,
        fm8_partition_id=17,
    )
    assert (d0.weights[:2] - d1.weights[:2]).abs().max().item() == 0.0

    # Inactive NaN/Inf in locked asset's h, base_scores, quantiles, ADV, factors, & flat returns OK!
    h_nan = h.clone()
    h_nan[2] = float("nan")
    q_nan = _make_monotonic_19q((3,), dtype=torch.float64)
    q_nan[2] = float("nan")
    adv_nan = torch.zeros(3, 4, dtype=torch.float64)
    adv_nan[2] = float("inf")
    fl_nan = fl.clone()
    fl_nan[2] = float("nan")
    ret_nan = torch.tensor([0.01, -0.01, float("nan")], dtype=torch.float64)
    d_nan = c_f5.compute_end_to_end_decision_head(
        h_nan,
        base_scores=torch.tensor([0.05, -0.05, float("nan")], dtype=torch.float64),
        quantiles_19=q_nan,
        adv_ctx=adv_nan,
        w_prev=w_prev,
        factor_loadings=fl_nan,
        realized_returns=ret_nan,
        tradable_mask=trad,
        fm8_partition_id=17,
    )
    assert torch.isfinite(d_nan.weights).all() and torch.isfinite(d_nan.total_loss)

    # Held locked position (w_prev[2] != 0) WITH NaN realized return MUST FAIL CLOSED!
    w_held = torch.tensor([0.0, 0.0, 0.05], dtype=torch.float64)
    with pytest.raises(ValueError, match="NON-FINITE realized_returns"):
        c_f5.compute_end_to_end_decision_head(
            h,
            w_prev=w_held,
            realized_returns=ret_nan,
            tradable_mask=trad,
            fm8_partition_id=17,
        )


def test_p0_b6_6_per_partition_decision_loss_and_scale_safe_sharpe() -> None:
    """P0-B6-6: additive per-partition loss (0 cross-part grad) + scale-safe Sharpe on 1e200."""
    # Scale-safe Sharpe on (1e200, 0) returns ~1.0 (NOT 0.0!)
    sh = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(
        torch.tensor([1e200, 0.0], dtype=torch.float64), sharpe_eps=1e-4
    )
    assert math.isclose(float(sh.item()), 1.0, rel_tol=1e-12)

    # Independent return shock in partition 18 leaves partition 17's d(total_loss)/d(scores) exact!
    cfg = V15DeepCouplingConfig(
        family_id="F5",
        hidden_dim=8,
        dfl_linear_cost_rate=0.0,
        dfl_impact_kappa=0.0,
        dfl_turnover_weight=0.0,
        dfl_cvar_weight=0.5,
        dfl_sharpe_weight=1.0,
    )
    c_f5 = V15IntraFamilyCoupling(cfg).double()
    h = torch.zeros(2, 4, 8, dtype=torch.float64)
    pids = torch.tensor([17, 17, 18, 18], dtype=torch.int64)

    def _grad_p17(b_ret: float) -> Tensor:
        bs = torch.tensor([[0.2, -0.2, 0.2, -0.2], [0.1, -0.1, 0.1, -0.1]], dtype=torch.float64)
        bs.requires_grad_(True)
        rets = torch.tensor(
            [[0.01, -0.01, b_ret, -b_ret], [0.02, -0.02, 0.0, 0.0]], dtype=torch.float64
        )
        dec = c_f5.compute_end_to_end_decision_head(
            h,
            base_scores=bs,
            realized_returns=rets,
            fm8_partition_id=pids,
            partition_gross_budgets={17: 0.5, 18: 0.5},
        )
        return torch.autograd.grad(dec.total_loss, bs)[0][:, :2]

    g_a = _grad_p17(0.0)
    g_b = _grad_p17(0.05)
    assert (g_a - g_b).abs().max().item() == 0.0


def test_p0_b6_7_multi_partition_gross_cap_batched_axes_and_fp32_nextafter() -> None:
    """P0-B6-7: multi-partition budget sum <= cap, FP32 post-cast <= cap, batched axis alignment."""
    cfg = V15DeepCouplingConfig(
        family_id="F5",
        hidden_dim=8,
        dfl_max_weight=0.20,
        dfl_gross_cap=1.0,
    )
    c_f5 = V15IntraFamilyCoupling(cfg)  # FP32!
    h = torch.zeros(4, 8, dtype=torch.float32)
    bs = torch.tensor([2.0, -2.0, 2.0, -2.0], dtype=torch.float32)
    pids = torch.tensor([17, 17, 18, 18], dtype=torch.int64)
    ks = V15KillSwitchSignal(gross_exposure_cap=0.30, decision_ts_ns=_TS_2022_01_03)

    budgets_2p = {17: 0.5, 18: 0.5}
    dec = c_f5.compute_end_to_end_decision_head(
        h,
        base_scores=bs,
        killswitch_signal=ks,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=pids,
        partition_gross_budgets=budgets_2p,
    )
    # Total portfolio gross measured in FP64 on RETURNED FP32 weights MUST be <= 0.30 (NOT 0.60!)
    gross_ret_fp64 = float(dec.weights.to(dtype=torch.float64).abs().sum().item())
    assert gross_ret_fp64 <= 0.30, f"FP32 gross cap violated: {gross_ret_fp64}"
    assert dec.max_gross_residual == 0.0
    assert dec.max_neutrality_residual <= 1e-6

    # Single-partition FP32 witness: must NOT return 0.30000001192092896!
    dec1 = c_f5.compute_end_to_end_decision_head(
        h[:2],
        base_scores=bs[:2],
        killswitch_signal=ks,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=17,
    )
    assert float(dec1.weights.to(dtype=torch.float64).abs().sum().item()) <= 0.30
    assert dec1.max_gross_residual == 0.0

    # Batched cap shape (B=2,) aligns strictly per row; mismatched (3,) fails closed!
    # Both FP64 cap (exact 0.20, 0.40) and FP32 cap (<= exact float64(cap_32)) are certified!
    h_b = torch.zeros(2, 4, 8, dtype=torch.float32)
    bs_b = bs.unsqueeze(0).expand(2, 4)
    ks_b64 = V15KillSwitchSignal(
        gross_exposure_cap=torch.tensor([0.20, 0.40], dtype=torch.float64),
        decision_ts_ns=_TS_2022_01_03,
    )
    dec_b64 = c_f5.compute_end_to_end_decision_head(
        h_b,
        base_scores=bs_b,
        killswitch_signal=ks_b64,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=pids,
        partition_gross_budgets=budgets_2p,
    )
    assert math.fsum(dec_b64.weights[0].to(dtype=torch.float64).abs().tolist()) <= 0.20
    assert math.fsum(dec_b64.weights[1].to(dtype=torch.float64).abs().tolist()) <= 0.40
    assert dec_b64.max_gross_residual == 0.0

    cap32 = torch.tensor([0.20, 0.40], dtype=torch.float32)
    ks_b32 = V15KillSwitchSignal(gross_exposure_cap=cap32, decision_ts_ns=_TS_2022_01_03)
    dec_b32 = c_f5.compute_end_to_end_decision_head(
        h_b,
        base_scores=bs_b,
        killswitch_signal=ks_b32,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=pids,
        partition_gross_budgets=budgets_2p,
    )
    assert math.fsum(dec_b32.weights[0].to(dtype=torch.float64).abs().tolist()) <= float(
        cap32[0].double().item()
    )
    assert math.fsum(dec_b32.weights[1].to(dtype=torch.float64).abs().tolist()) <= float(
        cap32[1].double().item()
    )
    assert dec_b32.max_gross_residual == 0.0
    ks_bad = V15KillSwitchSignal(
        gross_exposure_cap=torch.tensor([0.2, 0.3, 0.4], dtype=torch.float32),
        decision_ts_ns=_TS_2022_01_03,
    )
    with pytest.raises(ValueError, match="incompatible with portfolio leading axes"):
        c_f5.compute_end_to_end_decision_head(
            h_b,
            base_scores=bs_b,
            killswitch_signal=ks_bad,
            as_of_ts_ns=_TS_2022_01_03,
            fm8_partition_id=pids,
        )


def test_p0_b6_8_and_p1_b6_3_translated_kkt_infeasibility_and_active_set_adjoints() -> None:
    """P0-B6-8 & P1-B6-3: z=1e308, z=1e200 tgt 0.2, infeasible locked, binding & tiny-box grads."""
    lo = torch.tensor([-1.0, -1.0], dtype=torch.float64)
    hi = torch.tensor([1.0, 1.0], dtype=torch.float64)

    # 1. z=(1e308, 1e308) target=0 -> (0, 0) AND finite backward (zero inf-inf NaN!)
    z_huge = torch.tensor([1e308, 1e308], dtype=torch.float64, requires_grad=True)
    w_huge = project_box_neutral_exact_fp64(z_huge, lo, hi, torch.tensor(0.0, dtype=torch.float64))
    assert torch.allclose(w_huge, torch.zeros(2, dtype=torch.float64), atol=1e-15)
    w_huge[0].backward()
    assert z_huge.grad is not None and torch.isfinite(z_huge.grad).all()
    assert torch.allclose(z_huge.grad, torch.tensor([0.5, -0.5], dtype=torch.float64))

    # 2. z=(1e200, 1e200) target=0.2 -> (0.1, 0.1) (NOT (0, 0)!)
    w_200 = project_box_neutral_exact_fp64(
        torch.tensor([1e200, 1e200], dtype=torch.float64),
        lo,
        hi,
        torch.tensor(0.2, dtype=torch.float64),
    )
    assert torch.allclose(w_200, torch.tensor([0.1, 0.1], dtype=torch.float64), atol=1e-15)

    # 3. Split extreme clusters (1e200, 1e200, -1e200, -1e200), target=0.5 -> (1, 1, -0.75, -0.75)
    w_split = project_box_neutral_exact_fp64(
        torch.tensor([1e200, 1e200, -1e200, -1e200], dtype=torch.float64),
        torch.full((4,), -1.0, dtype=torch.float64),
        torch.full((4,), 1.0, dtype=torch.float64),
        torch.tensor(0.5, dtype=torch.float64),
    )
    assert torch.allclose(
        w_split, torch.tensor([1.0, 1.0, -0.75, -0.75], dtype=torch.float64), atol=1e-14
    )

    # 4. Infeasible single locked holding 0.1 under target=0 / gross cap=0.05 FAILS CLOSED!
    c_f5 = _make_coupling("F5", hidden_dim=8, double=True)
    with pytest.raises(ValueError, match="INFEASIBLE"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(1, 8, dtype=torch.float64),
            w_prev=torch.tensor([0.1], dtype=torch.float64),
            tradable_mask=torch.tensor([False]),
            killswitch_signal=V15KillSwitchSignal(
                gross_exposure_cap=0.05, decision_ts_ns=_TS_2022_01_03
            ),
            as_of_ts_ns=_TS_2022_01_03,
            fm8_partition_id=17,
        )

    # 5. P1-B6-3: binding hi[0] grad is (1, -1); tiny box +-1e-13 interior grad is (0.5, -0.5)
    hi_b = torch.tensor([0.2, 1.0], dtype=torch.float64, requires_grad=True)
    w_b = project_box_neutral_exact_fp64(
        torch.tensor([2.0, 0.0], dtype=torch.float64),
        lo,
        hi_b,
        torch.tensor(0.0, dtype=torch.float64),
    )
    assert torch.allclose(w_b, torch.tensor([0.2, -0.2], dtype=torch.float64), atol=1e-15)
    g_w0 = torch.autograd.grad(w_b[0], hi_b, retain_graph=True)[0]
    g_w1 = torch.autograd.grad(w_b[1], hi_b)[0]
    assert math.isclose(float(g_w0[0].item()), 1.0, abs_tol=1e-15)
    assert math.isclose(float(g_w1[0].item()), -1.0, abs_tol=1e-15)

    z_tiny = torch.tensor([0.0, 0.0], dtype=torch.float64, requires_grad=True)
    w_tiny = project_box_neutral_exact_fp64(
        z_tiny,
        torch.tensor([-1e-13, -1e-13], dtype=torch.float64),
        torch.tensor([1e-13, 1e-13], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    w_tiny[0].backward()
    assert z_tiny.grad is not None
    assert torch.allclose(z_tiny.grad, torch.tensor([0.5, -0.5], dtype=torch.float64), atol=1e-15)


def test_p0_b6_9_twenty_atom_spectral_kelly_ruin_abstention_and_gamma6000() -> None:
    """P0-B6-9: 20-atom ruin+recovery, positive-wealth domain, p_abstain gate, gamma=6000."""
    c_f5 = _make_coupling("F5", hidden_dim=8, double=True)
    _unfreeze_single_zero(c_f5, scale=0.2)

    # Astra exact ruin witness: q=log(1.1), p_ruin=0.25, rec=0 -> true mean=-0.175, var=0.226875!
    q_ruin = torch.full((2, 19), math.log(1.1), dtype=torch.float64)
    p_ruin = torch.tensor([0.25, 0.0], dtype=torch.float64)
    rec = torch.tensor([0.0, 0.0], dtype=torch.float64)
    conf = torch.tensor([1.0, 1.0], dtype=torch.float64)
    _, srm, kelly = c_f5._compute_20atom_spectral_kelly_features_fp64(
        q_ruin,
        p_ruin=p_ruin,
        ruin_recovery_factor=rec,
        confidence=conf,
        active_mask=torch.ones(2, dtype=torch.bool),
    )
    assert float(kelly[0].item()) < 0.0, "Negative-mean ruin distribution got positive Kelly!"
    assert float(srm[0].item()) > 0.0
    # Strict positive wealth 1 + f * x_k > 0 on BOTH ruin atom (-1.0) and survival atom (+0.1)!
    assert (1.0 + float(kelly[0].item()) * (-1.0)) > 0.0
    assert (1.0 + float(kelly[0].item()) * 0.1) > 0.0

    # Astra gamma=6000 witness: SRM stays normalized (sum W == 1.0 -> const loss c => SRM == c!)
    with torch.no_grad():
        c_f5.decision_log_gamma.fill_(6000.0)
    _, srm_g6000, _ = c_f5._compute_20atom_spectral_kelly_features_fp64(
        torch.full((1, 19), math.log(1.1), dtype=torch.float64),
        p_ruin=torch.tensor([0.0], dtype=torch.float64),
        ruin_recovery_factor=torch.tensor([0.0], dtype=torch.float64),
        confidence=torch.tensor([1.0], dtype=torch.float64),
        active_mask=torch.tensor([True]),
    )
    assert math.isclose(float(srm_g6000[0].item()), -0.1, rel_tol=1e-12)

    # Full abstention (p_abstain = 1.0) gates hidden, quantile, AND ADV residuals to exact 0.0!
    h = torch.randn(3, 8, generator=torch.Generator().manual_seed(42), dtype=torch.float64)
    bs = torch.tensor([0.1, -0.05, -0.05], dtype=torch.float64)
    adv = torch.randn(3, 4, generator=torch.Generator().manual_seed(43), dtype=torch.float64)
    q19 = _make_monotonic_19q((3,), dtype=torch.float64)
    dec_abstain = c_f5.compute_end_to_end_decision_head(
        h,
        base_scores=bs,
        quantiles_19=q19,
        adv_ctx=adv,
        p_abstain=torch.ones(3, dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert (dec_abstain.scores - bs).abs().max().item() == 0.0
    assert dec_abstain.kelly_fraction is not None
    assert dec_abstain.kelly_fraction.abs().max().item() == 0.0

    # Direct Tier A UnifiedHorizonOutput consumption
    q_10 = _make_monotonic_19q((3, 10), dtype=torch.float64)
    z_10 = torch.zeros(3, 10, dtype=torch.float64)
    ho = UnifiedHorizonOutput(
        quantiles_log=q_10,
        mu_log_quadrature=z_10,
        mu_log_telescoped=z_10,
        branch_log_increments=z_10,
        expected_simple_return=z_10,
        p_ruin=torch.full((3, 10), 0.1, dtype=torch.float64),
        ruin_logits=z_10,
        ruin_recovery_factor=torch.full((3, 10), 0.05, dtype=torch.float64),
        p_abstain=torch.full((3, 10), 0.2, dtype=torch.float64),
        abstain_logits=z_10,
        confidence=torch.full((3, 10), 0.8, dtype=torch.float64),
        eps_ruin=0.10,
    )
    dec_ho = c_f5.compute_end_to_end_decision_head(
        h, horizon_output=ho, horizon_idx=4, fm8_partition_id=17
    )
    assert torch.isfinite(dec_ho.weights).all() and dec_ho.kelly_fraction is not None


def test_p1_b6_2_and_p1_b6_4_to_p1_b6_14_and_p2_all_exact_witnesses() -> None:
    """Direct regression proof for every Astra Pass 1 P1-B6-2..14 & P2-B6-1..4 witness."""
    # P1-B6-2: disabled decision head & JEPA aux bypass NaN hidden validation!
    c_off = _make_coupling("F5", hidden_dim=8, enabled=False)
    h_nan = torch.full((2, 8), float("nan"), dtype=torch.float32)
    w_p = torch.tensor([0.125, -0.125], dtype=torch.float32)
    d_off = c_off.compute_end_to_end_decision_head(h_nan, w_prev=w_p)
    assert torch.equal(d_off.weights, w_p) and d_off.trades.abs().max().item() == 0.0
    aux_off = c_off.compute_jepa_aux_physics_heads(h_nan)
    assert aux_off["aux_loss"].item() == 0.0

    # P1-B6-4: near-collinear ridge (1e10 v, 1e10 v + 1000 u), 16384x const 1e200, & K=0 intercept!
    v = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    u = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    b_col = torch.stack([1e10 * v, 1e10 * v + 1000.0 * u], dim=-1)
    r_col = _differentiable_factor_neutralize_fp64(u, b_col, ridge_lambda=1e-4)
    assert r_col.abs().max().item() < 1e-9
    b_big = torch.full((16384, 1), 1e200, dtype=torch.float64)
    s_big = torch.linspace(-1.0, 1.0, 16384, dtype=torch.float64)
    r_big = _differentiable_factor_neutralize_fp64(s_big, b_big, ridge_lambda=1e-4)
    assert torch.isfinite(r_big).all() and abs(float(r_big.mean().item())) < 1e-12
    r_k0 = _differentiable_factor_neutralize_fp64(
        torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        torch.empty((3, 0), dtype=torch.float64),
    )
    assert torch.allclose(r_k0, torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64), atol=1e-15)

    # P1-B6-5 & CE-B4-3: CVaR wide-gap exact plateaus & near-integer p=0.5+-1e-14 + z=-710 tail!
    for arr, p_w, tau_w, exp_y in [
        ([-1e20, 0.0, 2.0, 4.0], 0.75, 1e-4, 2.0),
        ([-1e20, -1e20, 2.0, 4.0], 0.50, 1e-4, 3.0),
        ([-1e100, 0.0, 2.0, 4.0], 0.75, 1e-4, 2.0),
    ]:
        x_pl = torch.tensor(arr, dtype=torch.float64, requires_grad=True)
        c_pl = envelope_smooth_cvar_fp64(x_pl, p_tail=p_w, tau=tau_w)
        c_pl.backward()
        assert x_pl.grad is not None and abs(float(x_pl.grad.sum().item()) - 1.0) <= 1e-12
        assert abs(float(c_pl.item()) - exp_y) <= 1e-12
    for arr in ([0.0, 1.1e100], [-1.1e100, 0.0]):
        x = torch.tensor(arr, dtype=torch.float64, requires_grad=True)
        c = envelope_smooth_cvar_fp64(x, p_tail=0.5 - 1e-14, tau=1.0)
        c.backward()
        assert x.grad is not None and abs(float(x.grad.sum().item()) - 1.0) <= 1e-12
        if arr[0] < 0.0:
            assert float(c.item()) < 0.69314718
    x_tail = torch.tensor([-710.0], dtype=torch.float64, requires_grad=True)
    sp_tail = _overflow_safe_softplus_tau_fp64(x_tail, 1.0)
    sp_tail.backward()
    assert math.isclose(float(sp_tail.item()), math.exp(-710.0), rel_tol=1e-12)
    assert x_tail.grad is not None
    assert math.isclose(float(x_tail.grad.item()), math.exp(-710.0), rel_tol=1e-12)

    # P1-B6-6: smooth prox zero-cost w==z (deriv==1 at 0, 0.001, 1e308) + deadband stationarity!
    zp = torch.tensor([0.0, 0.001, 1e308], dtype=torch.float64, requires_grad=True)
    wp = torch.zeros(3, dtype=torch.float64)
    op = smooth_prox_l1_impact32_fp64(zp, wp, c_l1=0.0, eta_impact=0.0)
    assert torch.allclose(op, zp, rtol=1e-15, atol=0.0)
    op.sum().backward()
    assert zp.grad is not None and torch.allclose(zp.grad, torch.ones(3, dtype=torch.float64))

    # P1-B6-7: F2 radial -1e200*h & (1,49)+2**900*h return h; orthogonal (1,0)+(1e20,1) rotates 45!
    hf2 = torch.tensor([1.0, 1.0], dtype=torch.float64)
    assert torch.allclose(scale_invariant_sphere_retract_fp64(hf2, -1e200 * hf2), hf2)
    h149 = torch.tensor([1.0, 49.0], dtype=torch.float64)
    assert torch.allclose(
        scale_invariant_sphere_retract_fp64(h149, (2.0**900) * h149), h149, atol=1e-13, rtol=1e-13
    )
    h10 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    d_orth = torch.tensor([1e20, 1.0], dtype=torch.float64)
    expected_45 = torch.tensor([math.sqrt(0.5), math.sqrt(0.5)], dtype=torch.float64)
    assert torch.allclose(scale_invariant_sphere_retract_fp64(h10, d_orth), expected_45, atol=1e-13)
    h4_big = torch.full((4,), 1e308, dtype=torch.float64)
    assert torch.equal(
        scale_invariant_sphere_retract_fp64(h4_big, torch.zeros(4, dtype=torch.float64)), h4_big
    )
    assert torch.equal(
        scale_invariant_sphere_retract_fp64(
            torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64)
        ),
        torch.zeros(4, dtype=torch.float64),
    )

    # Foreign StrEnum rejected fail-closed for data_mode (never bypasses Mode A seal!)
    class _ForeignMode(StrEnum):
        LIVE = "MODE_B_LIVE_T0"

    with pytest.raises(TypeError, match="Foreign Enum"):
        V15DeepCouplingConfig(family_id="F3", data_mode=_ForeignMode.LIVE)  # type: ignore[arg-type]

    # P1-B6-8: MIRAS g=1e308, delta=1e-100 -> 1e-100; token-prefix (B,) NEVER bleeds across rows!
    assert math.isclose(
        float(
            miras_yaad_clip_tensor_fp64(
                torch.tensor(1e308, dtype=torch.float64), delta=1e-100
            ).item()
        ),
        1e-100,
        rel_tol=1e-14,
    )
    g22 = torch.ones((2, 2), dtype=torch.float64)
    r_a = miras_yaad_clip_tensor_fp64(g22, delta=torch.tensor([1.0, 1.0], dtype=torch.float64))
    r_b = miras_yaad_clip_tensor_fp64(g22, delta=torch.tensor([1.0, 2.0], dtype=torch.float64))
    assert (r_a[0] - r_b[0]).abs().max().item() == 0.0
    # (B, 1) lr with (B,) scale MUST stay (B, 1), never expanding to (B, B)!
    c_f1 = _make_coupling("F1", hidden_dim=4, double=True)
    lr_b1 = torch.ones((2, 1), dtype=torch.float64)
    sig_b = V15KillSwitchSignal(
        ttt_lr_scale=torch.tensor([0.5, 0.25], dtype=torch.float64), decision_ts_ns=_TS_2022_01_03
    )
    lr_mod_b1, _, _ = c_f1.modulate_ttt_write(
        lr_b1, None, None, killswitch_signal=sig_b, as_of_ts_ns=_TS_2022_01_03
    )
    assert tuple(lr_mod_b1.shape) == (2, 1)

    # P1-B6-9: RMSNorm radial-eps deriv == 1.0 at x=1e8, w=1e30, eps=1e-6 & FP64 e_law=1e100!
    xr = torch.tensor([1e8], dtype=torch.float64, requires_grad=True)
    wr = torch.tensor([1e30], dtype=torch.float64)
    fp64_safe_rmsnorm(xr, wr, eps=1e-6).sum().backward()
    assert xr.grad is not None and math.isclose(float(xr.grad.item()), 1.0, rel_tol=1e-12)
    c_fp32 = _make_coupling("F1", hidden_dim=8)
    h32 = torch.randn(2, 8, dtype=torch.float32)
    el64_big = torch.full((2, 4), 1e100, dtype=torch.float64)
    out32 = c_fp32.apply_trunk_fusion(h32, e_law=el64_big)
    assert torch.isfinite(out32).all() and (out32 - h32).abs().max().item() == 0.0

    # P1-B6-10: ambiguous 2x2 causal_mask rejected on (B=2,L=2), explicit pair_attention_mask works,
    # and (-2e30, -3e30, masked) softmax sums to 1.0!
    c_f4 = _make_coupling("F4", hidden_dim=8, double=True)
    _unfreeze_single_zero(c_f4, scale=0.2)
    h22 = torch.randn(2, 2, 8, dtype=torch.float64)
    gm22 = torch.randn(2, 2, 6, dtype=torch.float64)
    m22 = torch.tensor([[False, False], [True, False]])
    with pytest.raises(ValueError, match="AMBIGUOUS_SQUARE_CAUSAL_MASK"):
        c_f4.apply_graph_narrative_attention_coupling(
            h22, graph_messages=gm22, causal_mask=m22, fm8_partition_id=17
        )
    out22 = c_f4.apply_graph_narrative_attention_coupling(
        h22, graph_messages=gm22, pair_attention_mask=m22, fm8_partition_id=17
    )
    # Row 0 of pair mask is [False, False] -> token 0 receives ZERO update in BOTH batches!
    assert (out22[:, 0] - h22[:, 0]).abs().max().item() == 0.0
    sm_big = _safe_masked_softmax_fp64(
        torch.tensor([-2e30, -3e30, 0.0], dtype=torch.float64),
        torch.tensor([True, True, False]),
    )
    assert math.isclose(float(sm_big.sum().item()), 1.0, rel_tol=1e-15)

    # P1-B6-11 & P1-B6-12: temp=1e-310 rejected, 1e200 expert Gram finite, raw-Gram router 2*I4,
    # (1e308,1e308,0,0) simplex, NaN rate!
    with pytest.raises(ValueError, match="moe_router_temperature"):
        V15DeepCouplingConfig(family_id="F3", moe_router_temperature=1e-310)
    c_g = _make_coupling("F3", hidden_dim=4, double=True)
    with torch.no_grad():
        c_g.moe_experts[0].w_up.weight.fill_(1e200)
        c_g.router_regime_hidden.weight.copy_(2.0 * torch.eye(4, dtype=torch.float64))
    ol, sl = c_g.compute_moe_orthogonality_losses_fp64()
    assert torch.isfinite(ol) and math.isclose(float(sl.item()), 3.0 - 1e-6, rel_tol=1e-5)
    c_g.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=[1e308, 1e308, 0.0, 0.0]
    )
    _, _, stored_frac, _ = c_g._moe_partition_history[17][-1]
    assert torch.allclose(stored_frac, torch.tensor([0.5, 0.5, 0.0, 0.0], dtype=torch.float64))
    with pytest.raises(ValueError, match="bias_step"):
        c_g.record_moe_partition_load(
            fm8_partition_id=18,
            as_of_ts_ns=_TS_2022_01_03,
            observed_load_frac=[0.25, 0.25, 0.25, 0.25],
            bias_step=float("nan"),
        )
    # Missing _extra_state fails closed pre-mutation under strict=True & clears stale under False!
    sd_no_extra = {k: v for k, v in c_g.state_dict().items() if k != "_extra_state"}
    c_restore = _make_coupling("F3", hidden_dim=4, double=True)
    c_restore.record_moe_partition_load(
        fm8_partition_id=18, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=[0.0, 1.0, 0.0, 0.0]
    )
    with pytest.raises(RuntimeError, match="_extra_state"):
        c_restore.load_state_dict(sd_no_extra, strict=True)
    assert list(c_restore._moe_partition_history.keys()) == [18]
    c_restore.load_state_dict(sd_no_extra, strict=False)
    assert c_restore._moe_partition_history == {}

    # P2-B6-1: empty (0, D) MoE batch returns finite differentiable zero load_balance_loss!
    # Both fresh instance (no history) AND history-populated instance (explicit clock+partition)
    c_empty = _make_coupling("F3", hidden_dim=4, double=True)
    out_empty0 = c_empty.apply_moe_regime_coupling(
        torch.empty((0, 4), dtype=torch.float64, requires_grad=True)
    )
    assert (
        torch.isfinite(out_empty0.load_balance_loss) and out_empty0.load_balance_loss.item() == 0.0
    )
    out_empty = c_g.apply_moe_regime_coupling(
        torch.empty((0, 4), dtype=torch.float64, requires_grad=True),
        fm8_partition_id=17,
        as_of_ts_ns=_TS_2022_01_03 + 1,
    )
    assert torch.isfinite(out_empty.load_balance_loss) and out_empty.load_balance_loss.item() == 0.0

    # P1-B6-13: JEPA aux masks predictions on ERA_ABSENT even when targets=None, exact mask shape,
    # partition-isolated denominator, & 1e200 pseudo-Huber!
    h_j = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
    aux_abs = c_g.compute_jepa_aux_physics_heads(
        h_j, era_mask=torch.tensor([ERA_ABSENT, ERA_ABSENT], dtype=torch.int8)
    )
    assert aux_abs["delta_rmt_top_k"].abs().max().item() == 0.0
    with pytest.raises(ValueError, match="era_mask shape"):
        c_g.compute_jepa_aux_physics_heads(h_j, era_mask=torch.tensor([True]))
    # Partition-isolated aux loss: enabling partition 18 does NOT halve partition 17's grad!
    tgt_j = {"delta_rmt_top_k": torch.full((2, 4), 1e200, dtype=torch.float64)}
    aux_1 = c_g.compute_jepa_aux_physics_heads(
        h_j,
        targets=tgt_j,
        era_mask=torch.tensor([True, False]),
        fm8_partition_id=torch.tensor([17, 18]),
    )
    aux_2 = c_g.compute_jepa_aux_physics_heads(
        h_j,
        targets=tgt_j,
        era_mask=torch.tensor([True, True]),
        fm8_partition_id=torch.tensor([17, 18]),
    )
    assert torch.isfinite(aux_2["aux_loss"])
    g1 = torch.autograd.grad(aux_1["aux_loss"], h_j, retain_graph=True)[0][0]
    g2 = torch.autograd.grad(aux_2["aux_loss"], h_j)[0][0]
    assert (g1 - g2).abs().max().item() == 0.0

    # P2-B6-2: primitive dtype/eps/domain guards!
    with pytest.raises(TypeError, match="IEEE FP32/FP64"):
        smooth_prox_l1_impact32_fp64(
            torch.tensor([1, 2], dtype=torch.int64),
            torch.tensor([0, 0], dtype=torch.int64),
            c_l1=0.01,
            eta_impact=0.01,
        )
    with pytest.raises(ValueError, match="eps"):
        fp64_safe_rmsnorm(
            torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64), eps=0.0
        )

    # P2-B6-4: retention decay 1e-20 preserved at s=1.0; miras_yaad_pseudo_huber_scale is damping!
    ks_neutral = V15KillSwitchSignal(ttt_lr_scale=1.0, decision_ts_ns=_TS_2022_01_03)
    assert (
        c_f1.scale_retention_decay(1e-20, killswitch_signal=ks_neutral, as_of_ts_ns=_TS_2022_01_03)
        == 1e-20
    )
    g_n4 = torch.tensor([3.0, math.sqrt(7.0)], dtype=torch.float64)  # norm == 4.0
    _, _, g_damped = c_f1.modulate_ttt_write(
        0.1,
        0.9,
        g_n4,
        killswitch_signal={
            "miras_yaad_pseudo_huber_scale": 0.6,
            "decision_ts_ns": _TS_2022_01_03,
        },
        as_of_ts_ns=_TS_2022_01_03,
    )
    assert math.isclose(float(g_damped.norm().item()), 2.4, rel_tol=1e-14)

    # P1-B6-14: verify CUDA seeding is called inside fork_rng when CUDA is available
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.device_count", return_value=0),
        patch("torch.cuda.manual_seed_all") as mock_cuda_seed,
    ):
        _make_coupling("F1", hidden_dim=8, init_seed=777)
        mock_cuda_seed.assert_called_once_with(777)


# ---------------------------------------------------------------------------
# PILLAR 1: Native FP64 torch.autograd.gradcheck (rtol=1e-4, atol=1e-6)
# ---------------------------------------------------------------------------


def test_pillar1_gradcheck_core_fp64_primitives() -> None:
    """Gradcheck ALL FP64 primitives: binding bounds, locked KKT, zero-cost prox, & K=0 ridge."""
    gen = torch.Generator().manual_seed(101)

    # 1. fp64_safe_rmsnorm (zero row + large-scale row)
    x_rms = torch.randn(3, 6, generator=gen, dtype=torch.float64)
    x_rms[0].zero_()
    x_rms[1] = x_rms[1] * 1e4
    x_rms.requires_grad_(True)
    w_rms = torch.ones(6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x, w: fp64_safe_rmsnorm(x, w), (x_rms, w_rms), rtol=1e-4, atol=1e-6
    )

    # 2. scale_invariant_sphere_retract_fp64 (INCLUDING exact delta == 0.0!)
    h_sph = torch.randn(3, 6, generator=gen, dtype=torch.float64) + 0.5
    h_sph.requires_grad_(True)
    d_sph = torch.randn(3, 6, generator=gen, dtype=torch.float64) * 0.2
    d_sph[0].zero_()
    d_sph.requires_grad_(True)
    assert torch.autograd.gradcheck(
        scale_invariant_sphere_retract_fp64, (h_sph, d_sph), rtol=1e-4, atol=1e-6
    )

    # 3. miras_yaad_clip_tensor_fp64 (g == 0, ||g|| < delta, AND ||g|| > delta!)
    g_yaad = torch.randn(3, 6, generator=gen, dtype=torch.float64) * 2.0
    g_yaad[0].zero_()
    g_yaad[1] = g_yaad[1] * 0.05
    g_yaad.requires_grad_(True)
    delta_t = torch.tensor(1.25, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda g, d: miras_yaad_clip_tensor_fp64(g, delta=d),
        (g_yaad, delta_t),
        rtol=1e-4,
        atol=1e-6,
    )

    # 4. smooth_prox_l1_impact32_fp64 (w.r.t. z, w_prev, c_l1, eta_impact incl. d=0 & deadband!)
    wp = torch.tensor([0.05, -0.02, 0.01, -0.04], dtype=torch.float64, requires_grad=True)
    z_prox = wp.detach().clone() + torch.tensor([0.0, 0.005, 0.08, -0.10], dtype=torch.float64)
    z_prox.requires_grad_(True)
    c_t = torch.tensor(0.005, dtype=torch.float64, requires_grad=True)
    e_t = torch.tensor(0.05, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z, w0, cl, et: smooth_prox_l1_impact32_fp64(z, w0, c_l1=cl, eta_impact=et),
        (z_prox, wp, c_t, e_t),
        rtol=1e-4,
        atol=1e-6,
    )

    # 5. _differentiable_factor_neutralize_fp64 (K=2 AND K=0 intercept-only!)
    s_fn = torch.randn(2, 5, generator=gen, dtype=torch.float64, requires_grad=True)
    b_fn = torch.randn(2, 5, 2, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        _differentiable_factor_neutralize_fp64, (s_fn, b_fn), rtol=1e-4, atol=1e-6
    )
    assert torch.autograd.gradcheck(
        lambda s: _differentiable_factor_neutralize_fp64(
            s, torch.empty((2, 5, 0), dtype=torch.float64)
        ),
        (s_fn,),
        rtol=1e-4,
        atol=1e-6,
    )

    # 6. P1-B6-15: project_box_neutral_exact_fp64 with INTERIOR + BINDING LO + BINDING HI + LOCKED!
    # Differentiate simultaneously w.r.t. (z, lo, hi, target_sum, locked_values)!
    z_kkt = torch.tensor([[1.5, -1.5, 0.04, -0.02, 0.01]], dtype=torch.float64, requires_grad=True)
    lo_kkt = torch.tensor(
        [[-0.20, -0.15, -0.20, -0.20, -0.20]], dtype=torch.float64, requires_grad=True
    )
    hi_kkt = torch.tensor([[0.18, 0.20, 0.20, 0.20, 0.20]], dtype=torch.float64, requires_grad=True)
    tgt_kkt = torch.tensor([[0.01]], dtype=torch.float64, requires_grad=True)
    lmask = torch.tensor([[False, False, False, False, True]])
    lvals = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.04]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda z, lo, hi, tgt, lv: project_box_neutral_exact_fp64(
            z, lo, hi, tgt, locked_mask=lmask, locked_values=lv
        ),
        (z_kkt, lo_kkt, hi_kkt, tgt_kkt, lvals),
        rtol=1e-4,
        atol=1e-6,
    )

    # 7. envelope_smooth_cvar_fp64 (INCLUDING exact tied losses!)
    losses_tied = torch.tensor(
        [[0.01, 0.05, 0.05, -0.02, 0.08, 0.08]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        lambda ls: envelope_smooth_cvar_fp64(ls, p_tail=0.25, tau=1e-2),
        (losses_tied,),
        rtol=1e-4,
        atol=1e-6,
    )


def test_pillar1_gradcheck_all_6_coupling_hooks_fp64() -> None:
    """Native FP64 gradcheck across ALL 6 hooks incl. BOTH MoE router widths & 20-atom Kelly."""
    gen = torch.Generator().manual_seed(202)

    for fam in ("F1", "F2"):
        coupling = _make_coupling(fam, hidden_dim=4, enabled=True, double=True)
        _unfreeze_single_zero(coupling, scale=0.2)

        h = (torch.randn(3, 4, generator=gen, dtype=torch.float64) + 0.4).requires_grad_(True)
        e_law = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
        utc = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
        gbdt = torch.randn(3, 6, generator=gen, dtype=torch.float64, requires_grad=True)
        mkt = torch.tensor([1, 1, 2], dtype=torch.int64)
        inst = torch.tensor([1, 1, 3], dtype=torch.int64)

        assert torch.autograd.gradcheck(
            lambda x, el, uc, gb, _c=coupling, _m=mkt, _i=inst: _c.apply_trunk_fusion(
                x, e_law=el, utc_ctx=uc, gbdt_leaf_emb=gb, market_ids=_m, instrument_types=_i
            ),
            (h, e_law, utc, gbdt),
            rtol=1e-4,
            atol=1e-6,
        )

        phys = torch.randn(3, 6, generator=gen, dtype=torch.float64, requires_grad=True)
        emask = torch.tensor([1, 0, -1], dtype=torch.int8)
        assert torch.autograd.gradcheck(
            lambda x, p, _c=coupling, _e=emask: _c.apply_jepa_physics_conditioning(
                x, physics_latent=p, era_mask=_e
            ),
            (h, phys),
            rtol=1e-4,
            atol=1e-6,
        )

    # Hook 2: modulate_ttt_write (with valid causal clock!)
    c_ttt = _make_coupling("F1", hidden_dim=4, enabled=True, double=True)
    lr_t = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    mom_t = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)
    g_t = torch.randn(2, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    ks_lr = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    ks_mom = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    ks_d = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)

    def _ttt_fn(
        lr_: Tensor, m_: Tensor, g_: Tensor, sl_: Tensor, sm_: Tensor, sd_: Tensor
    ) -> Tensor:
        sig = V15KillSwitchSignal(
            ttt_lr_scale=sl_,
            ttt_momentum_scale=sm_,
            miras_yaad_delta=sd_,
            decision_ts_ns=_TS_2022_01_03,
        )
        lr_o, m_o, g_o = c_ttt.modulate_ttt_write(
            lr_, m_, g_, killswitch_signal=sig, as_of_ts_ns=_TS_2022_01_03
        )
        return lr_o * g_o + m_o * g_o.mean()

    assert torch.autograd.gradcheck(
        _ttt_fn, (lr_t, mom_t, g_t, ks_lr, ks_mom, ks_d), rtol=1e-4, atol=1e-6
    )

    # Hook 4 (P1-B6-15): MoE gradcheck consuming hidden, router_logits, AND total_aux_loss
    # across BOTH equal-width (E=4) AND unequal-width (E=6) external router_logits!
    c_moe = _make_coupling("F3", hidden_dim=4, enabled=True, double=True)
    _unfreeze_single_zero(c_moe, scale=0.2)
    h_m = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    mac_m = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    pids = torch.tensor([17, 17, 35], dtype=torch.int64)
    for ext_w in (4, 6):
        rl_m = torch.randn(3, ext_w, generator=gen, dtype=torch.float64, requires_grad=True)
        w_rl = torch.linspace(0.5, 1.5, ext_w, dtype=torch.float64)

        def _moe_obj(x: Tensor, rl: Tensor, mc: Tensor, _w: Tensor = w_rl) -> Tensor:
            out = c_moe.apply_moe_regime_coupling(
                x, rl, macro_state=mc, fm8_partition_id=pids, as_of_ts_ns=_TS_2022_01_04
            )
            assert out.router_logits is not None
            return out.hidden.sum() + (out.router_logits * _w).sum() + out.total_aux_loss

        assert torch.autograd.gradcheck(_moe_obj, (h_m, rl_m, mac_m), rtol=1e-4, atol=1e-6)

    # Hook 5: pairwise causal attention with explicit pair_attention_mask & legal FM-8 ID!
    c_gn = _make_coupling("F4", hidden_dim=4, enabled=True, double=True)
    _unfreeze_single_zero(c_gn, scale=0.2)
    h_g = torch.randn(3, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    gm = torch.randn(3, 6, generator=gen, dtype=torch.float64, requires_grad=True)
    ns = torch.randn(3, 6, generator=gen, dtype=torch.float64, requires_grad=True)
    cmask = torch.tril(torch.ones((3, 3), dtype=torch.bool))
    assert torch.autograd.gradcheck(
        lambda x, g, n: c_gn.apply_graph_narrative_attention_coupling(
            x,
            graph_messages=g,
            narrative_surprise=n,
            pair_attention_mask=cmask,
            fm8_partition_id=17,
        ),
        (h_g, gm, ns),
        rtol=1e-4,
        atol=1e-6,
    )

    # Hook 6: full 20-atom (quantiles + ruin + recovery + abstain) + ADV + factor + KKT + CVaR!
    c_dec = _make_coupling("F5", hidden_dim=4, enabled=True, double=True)
    _unfreeze_single_zero(c_dec, scale=0.15)
    h_d = (torch.randn(2, 4, 4, generator=gen, dtype=torch.float64) * 0.3).requires_grad_(True)
    q19_d = _make_monotonic_19q((2, 4), seed=55, dtype=torch.float64).requires_grad_(True)
    pr_d = torch.full((2, 4), 0.08, dtype=torch.float64, requires_grad=True)
    rec_d = torch.full((2, 4), 0.10, dtype=torch.float64, requires_grad=True)
    pab_d = torch.full((2, 4), 0.15, dtype=torch.float64, requires_grad=True)
    wp_d = (torch.randn(2, 4, generator=gen, dtype=torch.float64) * 0.02).requires_grad_(True)
    adv_d = torch.randn(2, 4, 4, generator=gen, dtype=torch.float64, requires_grad=True)
    ret_d = torch.randn(2, 4, generator=gen, dtype=torch.float64) * 0.02
    fl_d = torch.randn(2, 4, 1, generator=gen, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda x, q, pr, rc, pa, wp, adv, fl: (
            c_dec.compute_end_to_end_decision_head(
                x,
                quantiles_19=q,
                p_ruin=pr,
                ruin_recovery_factor=rc,
                p_abstain=pa,
                w_prev=wp,
                adv_ctx=adv,
                realized_returns=ret_d,
                factor_loadings=fl,
                fm8_partition_id=17,
            ).total_loss
        ),
        (h_d, q19_d, pr_d, rec_d, pab_d, wp_d, adv_d, fl_d),
        rtol=1e-4,
        atol=1e-6,
    )


# ---------------------------------------------------------------------------
# PILLAR 2: Independent Exact FP64 Reference Oracles (<= 1e-10..1e-14)
# ---------------------------------------------------------------------------


def test_pillar2_differential_fp64_references() -> None:
    """Compare EVERY kernel against independent FP64 oracles (20-atom Kelly, KKT, prox, CVaR)."""
    rng = np.random.default_rng(2026)

    # 1. MIRAS-Yaad vs regime_killswitch_ttt.miras_yaad_pseudo_huber_scale (<= 1e-14)
    g_np = rng.normal(size=(7, 5)) * 10.0
    delta = 1.75
    g_out = miras_yaad_clip_tensor_fp64(
        torch.tensor(g_np, dtype=torch.float64), delta=delta
    ).numpy()
    ref_rows = [
        row * miras_yaad_pseudo_huber_scale(float(np.linalg.norm(row)), delta=delta) for row in g_np
    ]
    assert np.max(np.abs(g_out - np.stack(ref_rows, axis=0))) <= 1e-14

    # 2. Envelope smooth CVaR vs independent golden-section FP64 minimization (<= 1e-12)
    l_np = np.array([-0.03, 0.01, 0.02, 0.04, 0.09, 0.12, 0.02, -0.01], dtype=np.float64)
    p_tail, tau = 0.20, 5e-3
    cvar_prod = float(
        envelope_smooth_cvar_fp64(
            torch.tensor(l_np, dtype=torch.float64), p_tail=p_tail, tau=tau
        ).item()
    )

    def _ru_obj(alpha: float) -> float:
        vals = []
        for x in l_np:
            z = (float(x) - alpha) / tau
            sp = z + math.log1p(math.exp(-z)) if z > 0.0 else math.log1p(math.exp(z))
            vals.append(tau * sp)
        return alpha + (sum(vals) / len(vals)) / p_tail

    lo, hi = -1.0, 1.0
    phi_g = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(120):
        c1 = hi - phi_g * (hi - lo)
        c2 = lo + phi_g * (hi - lo)
        if _ru_obj(c1) < _ru_obj(c2):
            hi = c2
        else:
            lo = c1
    assert abs(cvar_prod - _ru_obj(0.5 * (lo + hi))) <= 1e-12

    # 3. Independent 20-atom Coherent Exponential SRM & Kelly oracle (P1-B6-15 & P0-B6-9!)
    coupling = _make_coupling("F5", hidden_dim=8, double=True)
    q19 = _make_monotonic_19q((4,), seed=44, dtype=torch.float64)
    pr_t = torch.tensor([0.0, 0.15, 0.25, 0.50], dtype=torch.float64)
    rec_t = torch.tensor([0.0, 0.10, 0.0, 0.20], dtype=torch.float64)
    conf_t = torch.tensor([1.0, 0.8, 0.5, 0.9], dtype=torch.float64)
    gamma = float(torch.nn.functional.softplus(coupling.decision_log_gamma.double()).item() + 1e-4)

    def _ref_softplus_tau(x_v: float, tau_v: float) -> float:
        z_v = x_v / tau_v
        return tau_v * (
            z_v + math.log1p(math.exp(-z_v)) if z_v > 0.0 else math.log1p(math.exp(z_v))
        )

    def _ref_20atom_srm_kelly(
        q_mat: Tensor, clamp_lim: float
    ) -> tuple[list[float], list[float], list[list[tuple[float, float]]]]:
        srm_out, kelly_out, atoms_all = [], [], []
        for i in range(q_mat.shape[0]):
            pr_i = float(pr_t[i].item())
            rec_i = float(rec_t[i].item())
            conf_i = float(conf_t[i].item())
            q_row = [float(v) for v in q_mat[i].tolist()]
            atoms_i = [(rec_i - 1.0, pr_i)] + [
                (
                    math.expm1(max(-clamp_lim, min(clamp_lim, q_v))),
                    (1.0 - pr_i) * float(w_v),
                )
                for q_v, w_v in zip(q_row, CANONICAL_19Q_WEIGHTS, strict=True)
            ]
            mu_i = math.fsum(m_v * a_v for a_v, m_v in atoms_i)
            var_i = math.fsum(m_v * (a_v - mu_i) ** 2 for a_v, m_v in atoms_i) + 1e-6
            atoms_sorted = sorted(atoms_i, key=lambda pair: pair[0])
            cum = 0.0
            denom_g = -math.expm1(-gamma)
            s_val = 0.0
            for a_val, m_val in atoms_sorted:
                if m_val > 0.0:
                    w_k = math.exp(-gamma * cum) * (-math.expm1(-gamma * m_val)) / denom_g
                    s_val += w_k * (-a_val)
                cum += m_val
            iqr_i = q_row[12] - q_row[6]
            shrunk_i = math.tanh(mu_i / 1e-2) * _ref_softplus_tau(
                math.hypot(mu_i, 1e-4) - 0.25 * iqr_i, 1e-3
            )
            srm_pos_i = _ref_softplus_tau(s_val, 1e-3)
            f_raw_i = shrunk_i / (var_i + 0.5 * srm_pos_i * srm_pos_i + pr_i + 1e-4)
            pos_a = [a_v for a_v, m_v in atoms_i if m_v > 0.0]
            f_cap_pos_i = (1.0 - 1e-6) / max(-min(pos_a), 1e-6)
            f_cap_neg_i = (1.0 - 1e-6) / max(max(pos_a), 1e-6)
            f_bound_i = (
                f_cap_pos_i * math.tanh(f_raw_i / f_cap_pos_i)
                if f_raw_i >= 0.0
                else f_cap_neg_i * math.tanh(f_raw_i / f_cap_neg_i)
            )
            srm_out.append(s_val)
            kelly_out.append(f_bound_i * conf_i)
            atoms_all.append(atoms_i)
        return srm_out, kelly_out, atoms_all

    # Default clamp=10.0 AND non-default Tier A clamp=11.0
    for q_case, clamp_case in (
        (q19, 10.0),
        (
            torch.linspace(10.5, 11.2, 19, dtype=torch.float64).unsqueeze(0).expand(4, 19).clone(),
            11.0,
        ),
    ):
        dec_pub = coupling.compute_end_to_end_decision_head(
            torch.zeros(4, 8, dtype=torch.float64),
            quantiles_19=q_case,
            p_ruin=pr_t,
            ruin_recovery_factor=rec_t,
            confidence=conf_t,
            expm1_log_clamp=clamp_case,
            fm8_partition_id=17,
        )
        assert dec_pub.spectral_risk is not None and dec_pub.kelly_fraction is not None
        srm_ref, kelly_ref, atoms_all = _ref_20atom_srm_kelly(q_case, clamp_case)
        assert np.allclose(
            dec_pub.spectral_risk.detach().numpy(), np.array(srm_ref), rtol=1e-13, atol=1e-13
        )
        assert np.allclose(
            dec_pub.kelly_fraction.detach().numpy(), np.array(kelly_ref), rtol=1e-13, atol=1e-13
        )
        for i, atoms_i in enumerate(atoms_all):
            fk = float(dec_pub.kelly_fraction[i].item())
            for a_val, m_val in atoms_i:
                if m_val > 0.0:
                    assert 1.0 + fk * a_val > 0.0

    # 4. Factor neutralization vs explicit centered normal equations (<= 1e-12)
    s_np = rng.normal(size=(8,)) * 1e6
    b_np = rng.normal(size=(8, 3))
    out_fn = _differentiable_factor_neutralize_fp64(
        torch.tensor(s_np, dtype=torch.float64),
        torch.tensor(b_np, dtype=torch.float64),
        ridge_lambda=1e-4,
    ).numpy()
    s_c = s_np - s_np.mean()
    b_c = b_np - b_np.mean(axis=0, keepdims=True)
    beta_ref = np.linalg.solve(b_c.T @ b_c + 1e-4 * np.eye(3), b_c.T @ s_c)
    ref_fn = s_c - b_c @ beta_ref
    assert np.max(np.abs(out_fn - ref_fn)) / np.max(np.abs(s_np)) <= 1e-12

    # 5. P1-B6-15: Independent KKT Primal-Dual Stationarity Oracle!
    z_np = rng.normal(size=(10,)) * 0.5
    lo_t = torch.full((10,), -0.15, dtype=torch.float64)
    hi_t = torch.full((10,), 0.15, dtype=torch.float64)
    lmask = torch.zeros((10,), dtype=torch.bool)
    lmask[0] = True
    lvals = torch.zeros((10,), dtype=torch.float64)
    lvals[0] = 0.07
    w_kkt = project_box_neutral_exact_fp64(
        torch.tensor(z_np, dtype=torch.float64),
        lo_t,
        hi_t,
        torch.zeros((1,), dtype=torch.float64),
        locked_mask=lmask,
        locked_values=lvals,
    )
    assert abs(float(w_kkt[0].item()) - 0.07) == 0.0
    assert abs(float(w_kkt.sum().item())) <= 1e-12
    # Verify exact dual stationarity & complementary slackness: mu = z_i - w_i on interior!
    free_w = w_kkt[1:].numpy()
    free_z = z_np[1:]
    interior = (free_w > -0.15 + 1e-11) & (free_w < 0.15 - 1e-11)
    assert interior.any()
    mu_est = float(np.mean(free_z[interior] - free_w[interior]))
    assert np.max(np.abs((free_z[interior] - free_w[interior]) - mu_est)) <= 1e-12
    at_hi = free_w >= 0.15 - 1e-11
    at_lo = free_w <= -0.15 + 1e-11
    if at_hi.any():
        assert np.all((free_z[at_hi] - free_w[at_hi]) >= mu_est - 1e-12)
    if at_lo.any():
        assert np.all((free_z[at_lo] - free_w[at_lo]) <= mu_est + 1e-12)

    # 6. Independent Proximal Convex Stationarity Oracle (d=0, deadband edge, large, 1e308!)
    for d_val in (0.0, 0.005, 0.05, -0.25, 1e308):
        z_t = torch.tensor([d_val], dtype=torch.float64)
        w0_t = torch.tensor([0.0], dtype=torch.float64)
        u_val = float(
            smooth_prox_l1_impact32_fp64(
                z_t, w0_t, c_l1=0.005, eta_impact=0.05, eps_abs=1e-4
            ).item()
        )
        s_val = abs(u_val)
        h_val = math.hypot(s_val, 1e-4)
        lhs = (
            u_val
            + 0.005 * (u_val / h_val)
            + 1.5 * 0.05 * math.copysign(math.sqrt(s_val) * math.sqrt(s_val / h_val), u_val)
        )
        assert abs(lhs - d_val) <= 1e-13 * (abs(d_val) + 1e-4)


# ---------------------------------------------------------------------------
# PILLAR 3: Deterministic Hypothesis Property Fuzzing (derandomize=True)
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    scale_exp=st.floats(min_value=-12.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    ttt_lr=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    ttt_mom=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    yaad_d=st.floats(min_value=1e-3, max_value=10.0, allow_nan=False, allow_infinity=False),
    family_idx=st.integers(min_value=0, max_value=4),
)
def test_pillar3_hypothesis_scales_ttt_and_f2_norm_invariants(
    scale_exp: float,
    ttt_lr: float,
    ttt_mom: float,
    yaad_d: float,
    family_idx: int,
) -> None:
    fid = CANONICAL_FIVE_FAMILIES[family_idx]
    coupling = _make_coupling(fid, hidden_dim=4, enabled=True, double=True)
    _unfreeze_single_zero(coupling, scale=0.1)

    mag = 10.0**scale_exp
    h = (
        torch.tensor(
            [[1.0, -0.5, 0.25, -0.75], [-0.4, 0.8, -0.2, 0.6], [0.3, 0.3, -0.9, 0.1]],
            dtype=torch.float64,
        )
        * mag
    )
    e_law = torch.tensor([[0.2, -0.1, 0.5, -0.3]] * 3, dtype=torch.float64) * mag

    assert (
        coupling.apply_trunk_fusion(h, e_law=e_law, enabled=False) - h
    ).abs().max().item() == 0.0

    h_out = coupling.apply_trunk_fusion(h, e_law=e_law, enabled=True)
    assert torch.isfinite(h_out).all()
    if fid == "F2":
        r_in = (h / mag).norm(dim=-1)
        r_out = (h_out / mag).norm(dim=-1)
        assert torch.allclose(r_in, r_out, rtol=1e-11, atol=1e-12)

    # TTT obeys immutable family policy: F1/F2/F5 modulate; F3/F4 pass through unchanged!
    sig = V15KillSwitchSignal(
        ttt_lr_scale=ttt_lr,
        ttt_momentum_scale=ttt_mom,
        miras_yaad_delta=yaad_d,
        decision_ts_ns=_TS_2022_01_03,
    )
    lr_m, mom_m, g_m = coupling.modulate_ttt_write(
        0.3, 0.9, h, killswitch_signal=sig, as_of_ts_ns=_TS_2022_01_03
    )
    if coupling.family_spec.supports_ttt_brake:
        assert math.isclose(float(lr_m), 0.3 * ttt_lr, rel_tol=1e-12, abs_tol=1e-15)
        assert math.isclose(float(mom_m), 0.9 * ttt_mom, rel_tol=1e-12, abs_tol=1e-15)
        assert torch.isfinite(g_m).all()
        assert float(g_m.norm(dim=-1).max().item()) <= yaad_d * (1.0 + 1e-12)
        assert coupling.is_ttt_frozen(sig, as_of_ts_ns=_TS_2022_01_03) == (ttt_lr == 0.0)
    else:
        assert lr_m == 0.3 and mom_m == 0.9 and torch.equal(g_m, h)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(perm=st.permutations([0, 1, 2, 3, 4]))
def test_pillar3_hypothesis_exact_permutation_equivariance(perm: list[int]) -> None:
    """Arbitrary asset permutations yield exact 0.000e+00 equivariance across hooks."""
    coupling = _make_coupling("F5", hidden_dim=4, enabled=True, double=True)
    _unfreeze_single_zero(coupling, scale=0.15)
    gen = torch.Generator().manual_seed(303)
    h = torch.randn(5, 4, generator=gen, dtype=torch.float64)
    e_law = torch.randn(5, 4, generator=gen, dtype=torch.float64)
    phys = torch.randn(5, 6, generator=gen, dtype=torch.float64)
    macro = torch.randn(5, 4, generator=gen, dtype=torch.float64)
    q19 = _make_monotonic_19q((5,), seed=66, dtype=torch.float64)
    mkt = torch.tensor([1, 1, 2, 2, 3], dtype=torch.int64)
    inst = torch.tensor([1, 1, 3, 3, 4], dtype=torch.int64)
    idx = torch.tensor(perm, dtype=torch.long)

    h1 = coupling.apply_trunk_fusion(h, e_law=e_law, market_ids=mkt, instrument_types=inst)
    h1_p = coupling.apply_trunk_fusion(
        h[idx], e_law=e_law[idx], market_ids=mkt[idx], instrument_types=inst[idx]
    )
    assert (h1[idx] - h1_p).abs().max().item() == 0.0

    h2 = coupling.apply_jepa_physics_conditioning(h, physics_latent=phys)
    h2_p = coupling.apply_jepa_physics_conditioning(h[idx], physics_latent=phys[idx])
    assert (h2[idx] - h2_p).abs().max().item() == 0.0

    m1 = coupling.apply_moe_regime_coupling(
        h, macro_state=macro, market_ids=mkt, instrument_types=inst
    )
    m1_p = coupling.apply_moe_regime_coupling(
        h[idx], macro_state=macro[idx], market_ids=mkt[idx], instrument_types=inst[idx]
    )
    assert (m1.hidden[idx] - m1_p.hidden).abs().max().item() == 0.0

    b_perm = {17: 0.25, 35: 0.375, 52: 0.375}
    d1 = coupling.compute_end_to_end_decision_head(
        h,
        quantiles_19=q19,
        market_ids=mkt,
        instrument_types=inst,
        partition_gross_budgets=b_perm,
    )
    d1_p = coupling.compute_end_to_end_decision_head(
        h[idx],
        quantiles_19=q19[idx],
        market_ids=mkt[idx],
        instrument_types=inst[idx],
        partition_gross_budgets=b_perm,
    )
    assert (d1.weights[idx] - d1_p.weights).abs().max().item() <= 1e-13


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    ts=st.one_of(
        st.just(INT64_MIN),
        st.integers(min_value=EARLIEST_VALID_TS_NS - 10**12, max_value=EARLIEST_VALID_TS_NS - 1),
        st.integers(min_value=EARLIEST_VALID_TS_NS, max_value=SEAL_CUTOFF_TS_NS - 1),
        st.integers(min_value=SEAL_CUTOFF_TS_NS, max_value=_TS_2POW62 - 1),
        st.integers(min_value=_TS_2POW62, max_value=_TS_2POW62 + 10**12),
    )
)
def test_pillar3_hypothesis_timestamp_and_mode_a_seal_boundaries(ts: int) -> None:
    coupling_a = _make_coupling("F3", hidden_dim=4, data_mode=DataMode.MODE_A_PRE2024)
    coupling_b = _make_coupling("F3", hidden_dim=4, data_mode=DataMode.MODE_B_LIVE_T0)
    h = torch.randn(2, 4, dtype=torch.float32)
    if ts == INT64_MIN or ts < EARLIEST_VALID_TS_NS or ts >= _TS_2POW62:
        with pytest.raises(ValueError):
            coupling_a.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=ts)
        with pytest.raises(ValueError):
            coupling_b.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=ts)
    elif ts >= SEAL_CUTOFF_TS_NS:
        with pytest.raises(SealViolationError):
            coupling_a.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=ts)
        assert coupling_b.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=ts).enabled
    else:
        assert coupling_a.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=ts).enabled


# ---------------------------------------------------------------------------
# PILLAR 4: Production-Injected 14-Fault Mutation Kill Matrix
# (14/14 Killed, 0 Survivors — Every Defect Injected Inside Production Code!)
# ---------------------------------------------------------------------------


def test_pillar4_fourteen_production_mutant_fault_injection_kill_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every defect is injected directly inside production code behind UNCHANGED callers."""
    gen = torch.Generator().manual_seed(404)
    h = torch.randn(4, 8, generator=gen, dtype=torch.float64)
    e_law = torch.randn(4, 4, generator=gen, dtype=torch.float64)
    phys = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    gm = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    mkt = torch.tensor([1, 1, 2, 2], dtype=torch.int64)
    inst = torch.tensor([1, 1, 3, 3], dtype=torch.int64)

    c_f1 = _make_coupling("F1", hidden_dim=8, double=True)
    c_f3 = _make_coupling("F3", hidden_dim=8, double=True)
    c_f5 = _make_coupling("F5", hidden_dim=8, double=True)
    _unfreeze_single_zero(c_f3, scale=0.2)
    _unfreeze_single_zero(c_f5, scale=0.2)

    killed = 0

    # M1: Production family allowlist admits 6th family 'F6' (unchanged assert_canonical_family_id)
    def _inv_m1() -> None:
        try:
            assert_canonical_family_id("F6")
        except ValueError:
            return
        raise AssertionError("M1 SURVIVED")

    _inv_m1()
    with monkeypatch.context() as mp:
        mp.setattr(b6_mod, "CANONICAL_FIVE_FAMILIES", ("F1", "F2", "F3", "F4", "F5", "F6"))
        with pytest.raises(AssertionError):
            _inv_m1()
    killed += 1

    # M2: Master disable bypass inside _hook_active (unchanged caller with enabled=True!)
    def _inv_m2() -> None:
        c = copy.deepcopy(c_f3)
        c.set_enabled(False)
        out = c.apply_trunk_fusion(h, e_law=e_law, enabled=True)
        assert (out - h).abs().max().item() == 0.0

    _inv_m2()
    with monkeypatch.context() as mp:
        mp.setattr(V15IntraFamilyCoupling, "_hook_active", lambda self, _hn, en=None, **kw: True)
        with pytest.raises(AssertionError):
            _inv_m2()
    killed += 1

    # M3: FM-5 Double-Zero (trunk_val_proj.weight = 0 AND trunk_w_out.weight = 0)
    def _inv_m3(c: V15IntraFamilyCoupling) -> None:
        c.zero_grad()
        out = c.apply_trunk_fusion(h, e_law=e_law)
        (out * torch.linspace(-1.0, 1.0, 8, dtype=torch.float64)).sum().backward()
        assert c.trunk_w_out.weight.grad is not None
        assert c.trunk_w_out.weight.grad.abs().max().item() > 1e-6

    _inv_m3(copy.deepcopy(c_f1))
    c_m3 = copy.deepcopy(c_f1)
    with torch.no_grad():
        c_m3.trunk_val_proj.weight.zero_()
    with pytest.raises(AssertionError):
        _inv_m3(c_m3)
    killed += 1

    # M4: FM-8 cross-market bleed by sabotaging _resolve_canonical_fm8_partitions to return all-17!
    def _inv_m4() -> None:
        pm = torch.ones((4, 4), dtype=torch.bool)
        o0 = c_f3.apply_graph_narrative_attention_coupling(
            h, graph_messages=gm, pair_attention_mask=pm, market_ids=mkt, instrument_types=inst
        )
        gm_sh = gm.clone()
        gm_sh[2:] = gm_sh[2:] + 1e5
        o1 = c_f3.apply_graph_narrative_attention_coupling(
            h, graph_messages=gm_sh, pair_attention_mask=pm, market_ids=mkt, instrument_types=inst
        )
        assert (o0[:2] - o1[:2]).abs().max().item() == 0.0

    _inv_m4()
    with monkeypatch.context() as mp:
        mp.setattr(
            b6_mod,
            "_resolve_canonical_fm8_partitions",
            lambda **kw: torch.full(kw["prefix"], 17, dtype=torch.int64, device=kw["device"]),
        )
        with pytest.raises(AssertionError):
            _inv_m4()
    killed += 1

    # M5: Mode A seal cutoff shifted past 2024 inside module while caller STILL passes Mode A!
    def _inv_m5() -> None:
        try:
            c_f3.apply_moe_regime_coupling(h, fm8_partition_id=17, as_of_ts_ns=_TS_2024_01_01)
        except SealViolationError:
            return
        raise AssertionError("M5 SURVIVED")

    _inv_m5()
    with monkeypatch.context() as mp:
        mp.setattr(b6_mod, "SEAL_CUTOFF_TS_NS", _TS_2024_01_01 + 10**12)
        with pytest.raises(AssertionError):
            _inv_m5()
    killed += 1

    # M6: ERA_ABSENT constant corrupted inside module -> inspects NaN on ERA_ABSENT row & crashes!
    def _inv_m6() -> None:
        em = torch.tensor([ERA_ABSENT, 1, ERA_ABSENT, 1], dtype=torch.int8)
        phys_nan = phys.clone()
        phys_nan[0] = float("nan")
        out = c_f3.apply_jepa_physics_conditioning(h, physics_latent=phys_nan, era_mask=em)
        assert (out[0] - h[0]).abs().max().item() == 0.0

    _inv_m6()
    with monkeypatch.context() as mp:
        mp.setattr(b6_mod, "ERA_ABSENT", -99)
        with pytest.raises((AssertionError, ValueError)):
            _inv_m6()
    killed += 1

    # M7: Future killswitch leak by disabling _assert_killswitch_causal_clock in production!
    def _inv_m7() -> None:
        ks_fut = _make_ks_decision(ttt_lr_scale=0.0, decision_ts_ns=_TS_2022_01_04)
        try:
            c_f1.modulate_ttt_write(
                0.5, 0.9, h, killswitch_signal=ks_fut, as_of_ts_ns=_TS_2022_01_03
            )
        except ValueError:
            return
        raise AssertionError("M7 SURVIVED")

    _inv_m7()
    with monkeypatch.context() as mp:
        mp.setattr(b6_mod, "_assert_killswitch_causal_clock", lambda *a, **kw: None)
        with pytest.raises(AssertionError):
            _inv_m7()
    killed += 1

    # M8: Broken FP32 post-cast gross certification (skipping nextafter allows 0.3000000119!)
    def _inv_m8() -> None:
        c32 = _make_coupling("F5", hidden_dim=8)
        ks30 = V15KillSwitchSignal(gross_exposure_cap=0.30, decision_ts_ns=_TS_2022_01_03)
        dec = c32.compute_end_to_end_decision_head(
            torch.zeros(2, 8, dtype=torch.float32),
            base_scores=torch.tensor([2.0, -2.0], dtype=torch.float32),
            killswitch_signal=ks30,
            as_of_ts_ns=_TS_2022_01_03,
            fm8_partition_id=17,
        )
        assert float(dec.weights.to(dtype=torch.float64).abs().sum().item()) <= 0.30

    _inv_m8()
    with monkeypatch.context() as mp:
        mp.setattr(
            V15IntraFamilyCoupling,
            "_certify_returned_dtype_gross_cap",
            classmethod(lambda cls, w_64, *a, orig_dtype, **kw: w_64.to(dtype=orig_dtype)),
        )
        with pytest.raises(AssertionError):
            _inv_m8()
    killed += 1

    # M9: Revert P0-B6-5 (neutralize ALL rows incl. locked row instead of tradable-only slice!)
    def _inv_m9() -> None:
        d3_only = c_f5.compute_end_to_end_decision_head(
            torch.zeros(3, 8, dtype=torch.float64),
            base_scores=torch.tensor([0.4, -0.1, 0.2], dtype=torch.float64),
            factor_loadings=torch.tensor([[1.0], [0.0], [-0.5]], dtype=torch.float64),
            tradable_mask=torch.tensor([True, True, True]),
            fm8_partition_id=17,
        )
        d4_locked = c_f5.compute_end_to_end_decision_head(
            torch.zeros(4, 8, dtype=torch.float64),
            base_scores=torch.tensor([0.4, -0.1, 0.2, float("nan")], dtype=torch.float64),
            factor_loadings=torch.tensor(
                [[1.0], [0.0], [-0.5], [float("nan")]], dtype=torch.float64
            ),
            tradable_mask=torch.tensor([True, True, True, False]),
            fm8_partition_id=17,
        )
        assert (d3_only.weights - d4_locked.weights[:3]).abs().max().item() <= 1e-14

    _inv_m9()
    orig_proj = V15IntraFamilyCoupling._project_single_partition_weights_fp64

    def _unmasked_neutralize_proj(
        self: V15IntraFamilyCoupling,
        sc: Tensor,
        wp: Tensor,
        lo: Tensor,
        hi: Tensor,
        cap: Tensor,
        tr: Tensor,
        *,
        eta_eff: Tensor,
        factor_loadings: Tensor | None,
        w_prev_ret64: Tensor | None = None,
    ) -> Tensor:
        # Exact Pass 1 bug: neutralize across ALL N rows (incl. locked rows) before projection!
        sc_bug = (
            _differentiable_factor_neutralize_fp64(sc, factor_loadings)
            if factor_loadings is not None
            else sc
        )
        return orig_proj(
            self,
            sc_bug,
            wp,
            lo,
            hi,
            cap,
            tr,
            eta_eff=eta_eff,
            factor_loadings=None,
            w_prev_ret64=w_prev_ret64,
        )

    with monkeypatch.context() as mp:
        mp.setattr(
            V15IntraFamilyCoupling,
            "_project_single_partition_weights_fp64",
            _unmasked_neutralize_proj,
        )
        with pytest.raises(AssertionError):
            _inv_m9()
    killed += 1

    # M10: Broken KKT binding-bound adjoint inside _ExactBoxNeutralKKTFn.backward
    def _inv_m10() -> None:
        hi_v = torch.tensor([0.2, 1.0], dtype=torch.float64, requires_grad=True)
        w = project_box_neutral_exact_fp64(
            torch.tensor([2.0, 0.0], dtype=torch.float64),
            torch.tensor([-1.0, -1.0], dtype=torch.float64),
            hi_v,
            torch.tensor(0.0, dtype=torch.float64),
        )
        g = torch.autograd.grad(w[0], hi_v)[0]
        assert math.isclose(float(g[0].item()), 1.0, abs_tol=1e-12)

    _inv_m10()
    orig_kkt_bwd = b6_mod._ExactBoxNeutralKKTFn.backward
    with monkeypatch.context() as mp:
        mp.setattr(
            b6_mod._ExactBoxNeutralKKTFn,
            "backward",
            staticmethod(
                lambda ctx, g_out: (
                    orig_kkt_bwd(ctx, g_out)[0],
                    orig_kkt_bwd(ctx, g_out)[1],
                    torch.zeros_like(g_out),
                    *orig_kkt_bwd(ctx, g_out)[3:],
                )
            ),
        )
        with pytest.raises(AssertionError):
            _inv_m10()
    killed += 1

    # M11: Broken 20-atom ruin handling (dropping p_ruin inside _compute_20atom_spectral_kelly)
    def _inv_m11() -> None:
        q_w = torch.full((1, 19), math.log(1.1), dtype=torch.float64)
        dec = c_f5.compute_end_to_end_decision_head(
            torch.zeros(1, 8, dtype=torch.float64),
            quantiles_19=q_w,
            p_ruin=torch.tensor([0.25], dtype=torch.float64),
            ruin_recovery_factor=torch.tensor([0.0], dtype=torch.float64),
            fm8_partition_id=17,
        )
        assert dec.kelly_fraction is not None and float(dec.kelly_fraction.item()) < 0.0

    _inv_m11()
    orig_20a = V15IntraFamilyCoupling._compute_20atom_spectral_kelly_features_fp64
    with monkeypatch.context() as mp:
        mp.setattr(
            V15IntraFamilyCoupling,
            "_compute_20atom_spectral_kelly_features_fp64",
            lambda self, q, *, p_ruin, ruin_recovery_factor, confidence, active_mask, **kw: (
                orig_20a(
                    self,
                    q,
                    p_ruin=torch.zeros_like(p_ruin),
                    ruin_recovery_factor=ruin_recovery_factor,
                    confidence=confidence,
                    active_mask=active_mask,
                    **kw,
                )
            ),
        )
        with pytest.raises(AssertionError):
            _inv_m11()
    killed += 1

    # M12: Broken scale-safe Sharpe on (1e200, 0) inside _scale_safe_sharpe_fp64
    def _inv_m12() -> None:
        sh = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(
            torch.tensor([1e200, 0.0], dtype=torch.float64), sharpe_eps=1e-4
        )
        assert math.isclose(float(sh.item()), 1.0, rel_tol=1e-12)

    _inv_m12()
    with monkeypatch.context() as mp:
        mp.setattr(
            V15IntraFamilyCoupling,
            "_scale_safe_sharpe_fp64",
            staticmethod(
                lambda r, sharpe_eps: (
                    r.mean(dim=-1)
                    / torch.sqrt(
                        ((r - r.mean(dim=-1, keepdim=True)) ** 2).mean(dim=-1) + sharpe_eps**2
                    )
                )
            ),
        )
        with pytest.raises(AssertionError):
            _inv_m12()
    killed += 1

    # M13 (P1-B6-15): 0.5 * kelly scaling mutant MUST be killed by numerical Kelly oracle!
    def _inv_m13() -> None:
        q_m13 = torch.full((1, 19), math.log(1.15), dtype=torch.float64)
        _, _, k_out = c_f5._compute_20atom_spectral_kelly_features_fp64(
            q_m13,
            p_ruin=torch.tensor([0.05], dtype=torch.float64),
            ruin_recovery_factor=torch.tensor([0.10], dtype=torch.float64),
            confidence=torch.tensor([0.85], dtype=torch.float64),
            active_mask=torch.tensor([True]),
        )
        # Exact pure-Python reference for constant q=log(1.15) (iqr=0)
        g_v = float(torch.nn.functional.softplus(c_f5.decision_log_gamma.double()).item() + 1e-4)
        mu_r = 0.05 * (-0.90) + 0.95 * 0.15
        var_r = 0.05 * (-0.90 - mu_r) ** 2 + 0.95 * (0.15 - mu_r) ** 2 + 1e-6
        w_ruin = (-math.expm1(-g_v * 0.05)) / (-math.expm1(-g_v))
        srm_r = w_ruin * 0.90 + (1.0 - w_ruin) * (-0.15)
        sp_m = 1e-3 * (
            (math.hypot(mu_r, 1e-4) / 1e-3) + math.log1p(math.exp(-math.hypot(mu_r, 1e-4) / 1e-3))
        )
        sp_s = 1e-3 * (
            (srm_r / 1e-3) + math.log1p(math.exp(-srm_r / 1e-3))
            if srm_r > 0.0
            else math.log1p(math.exp(srm_r / 1e-3))
        )
        f_raw_r = (math.tanh(mu_r / 1e-2) * sp_m) / (var_r + 0.5 * sp_s * sp_s + 0.05 + 1e-4)
        f_cap_r = (1.0 - 1e-6) / 0.90
        k_ref = f_cap_r * math.tanh(f_raw_r / f_cap_r) * 0.85
        assert abs(float(k_out.item()) - k_ref) <= 1e-13

    _inv_m13()
    with monkeypatch.context() as mp:
        mp.setattr(
            V15IntraFamilyCoupling,
            "_compute_20atom_spectral_kelly_features_fp64",
            lambda self, *a, **kw: (
                orig_20a(self, *a, **kw)[0],
                orig_20a(self, *a, **kw)[1],
                0.5 * orig_20a(self, *a, **kw)[2],
            ),
        )
        with pytest.raises(AssertionError):
            _inv_m13()
    killed += 1

    # M14 (P1-B6-15): Halving ONLY public V15DecisionHeadOutput.kelly_fraction (leaving internal
    # features, weights, & total_loss untouched!) MUST be killed by the public Kelly scalar oracle!
    def _inv_m14() -> None:
        q_m14 = torch.full((1, 19), math.log(1.15), dtype=torch.float64)
        dec_m14 = c_f5.compute_end_to_end_decision_head(
            torch.zeros(1, 8, dtype=torch.float64),
            quantiles_19=q_m14,
            p_ruin=torch.tensor([0.05], dtype=torch.float64),
            ruin_recovery_factor=torch.tensor([0.10], dtype=torch.float64),
            confidence=torch.tensor([0.85], dtype=torch.float64),
            fm8_partition_id=17,
        )
        assert dec_m14.kelly_fraction is not None
        g_v = float(torch.nn.functional.softplus(c_f5.decision_log_gamma.double()).item() + 1e-4)
        mu_r = 0.05 * (-0.90) + 0.95 * 0.15
        var_r = 0.05 * (-0.90 - mu_r) ** 2 + 0.95 * (0.15 - mu_r) ** 2 + 1e-6
        w_ruin = (-math.expm1(-g_v * 0.05)) / (-math.expm1(-g_v))
        srm_r = w_ruin * 0.90 + (1.0 - w_ruin) * (-0.15)
        sp_m = 1e-3 * (
            (math.hypot(mu_r, 1e-4) / 1e-3) + math.log1p(math.exp(-math.hypot(mu_r, 1e-4) / 1e-3))
        )
        sp_s = 1e-3 * (
            (srm_r / 1e-3) + math.log1p(math.exp(-srm_r / 1e-3))
            if srm_r > 0.0
            else math.log1p(math.exp(srm_r / 1e-3))
        )
        f_raw_r = (math.tanh(mu_r / 1e-2) * sp_m) / (var_r + 0.5 * sp_s * sp_s + 0.05 + 1e-4)
        f_cap_r = (1.0 - 1e-6) / 0.90
        k_ref = f_cap_r * math.tanh(f_raw_r / f_cap_r) * 0.85
        assert abs(float(dec_m14.kelly_fraction.item()) - k_ref) <= 1e-13

    _inv_m14()
    orig_out_cls = b6_mod.V15DecisionHeadOutput

    def _halved_public_kelly_ctor(*args: object, **kwargs: object) -> object:
        if "kelly_fraction" in kwargs and isinstance(kwargs["kelly_fraction"], Tensor):
            kwargs = dict(kwargs)
            kwargs["kelly_fraction"] = 0.5 * kwargs["kelly_fraction"]
        return orig_out_cls(*args, **kwargs)  # type: ignore[arg-type]

    with monkeypatch.context() as mp:
        mp.setattr(b6_mod, "V15DecisionHeadOutput", _halved_public_kelly_ctor)
        with pytest.raises(AssertionError):
            _inv_m14()
    killed += 1

    assert killed == 14


# ---------------------------------------------------------------------------
# PERMANENT MANDATE (#1694): Bug-to-Property & Implicit-Invariant Hypothesis Proofs
# ---------------------------------------------------------------------------


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    exp_h=st.sampled_from([-323, -300, -150, -12, 0, 12, 150, 290, 307]),
    exp_d=st.sampled_from([-323, -300, -12, 0, 12, 150, 307]),
    zero_delta=st.booleans(),
    radial_only=st.booleans(),
)
def test_bug_to_property_sphere_retraction_subnormal_huge_and_radial(
    exp_h: int,
    exp_d: int,
    zero_delta: bool,
    radial_only: bool,
) -> None:
    """Bug-to-property (#1694 / P1-B6-7): factored sphere retraction preserves norm & direction."""
    r_h = math.ldexp(1.0, -1074) if exp_h == -323 else float(10.0**exp_h)
    r_d = 0.0 if zero_delta else (math.ldexp(1.0, -1074) if exp_d == -323 else float(10.0**exp_d))
    h = torch.tensor([[r_h, 0.0, 0.0, 0.0]], dtype=torch.float64)
    d = (
        torch.tensor([[-r_d, 0.0, 0.0, 0.0]], dtype=torch.float64)
        if radial_only
        else torch.tensor([[0.0, r_d, 0.0, 0.0]], dtype=torch.float64)
    )
    out = scale_invariant_sphere_retract_fp64(h, d)
    assert torch.isfinite(out).all()
    if zero_delta or radial_only:
        assert torch.equal(out, h)
    else:
        ratio = float(torch.linalg.vector_norm(out / r_h).item())
        if exp_h == -323 and exp_d == -323:
            assert abs(ratio - math.sqrt(2.0)) <= 1e-13
        else:
            assert abs(ratio - 1.0) <= 1e-13
        # Direction check: positive inner product with h and non-negative along tangent d!
        assert float((out[0, 0] / r_h).item()) >= 0.0
        assert float((out[0, 1] / r_h).item()) >= 0.0


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    s_exp=st.floats(min_value=-6.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    b_exp=st.floats(min_value=-3.0, max_value=6.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=1, max_value=500),
)
def test_bug_to_property_factor_neutralize_exact_penalty_and_grad(
    s_exp: float,
    b_exp: float,
    seed: int,
) -> None:
    """Bug-to-property (#1694 / P1-B6-4): exact centered ridge penalty & finite analytical grad."""
    gen = torch.Generator().manual_seed(seed)
    s = (torch.randn(5, generator=gen, dtype=torch.float64) * (10.0**s_exp)).requires_grad_(True)
    b = (torch.randn(5, 2, generator=gen, dtype=torch.float64) * (10.0**b_exp)).requires_grad_(True)
    out = _differentiable_factor_neutralize_fp64(s, b, ridge_lambda=1e-4)
    assert torch.isfinite(out).all()
    assert abs(float(out.sum().item())) <= 1e-8 * max(float(s.abs().max().item()), 1.0)
    loss = (out * torch.linspace(-0.5, 0.5, 5, dtype=torch.float64)).sum()
    grad_b = torch.autograd.grad(loss, b)[0]
    assert torch.isfinite(grad_b).all()


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    d_vals=st.lists(
        st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=6,
    ),
    c_l1=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    eta=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_implicit_invariant_prox_l1_impact32_stationarity_and_zero_cost(
    d_vals: list[float],
    c_l1: float,
    eta: float,
) -> None:
    """Bug-to-property (#1694 / P1-B6-6): exact stationarity residual, odd symmetry, & zero-cost."""
    d = torch.tensor(d_vals, dtype=torch.float64)
    wp = torch.linspace(-0.1, 0.1, len(d_vals), dtype=torch.float64)
    eps_a = 1e-4

    # 1. Exact fixed point at z == w_prev
    fp = smooth_prox_l1_impact32_fp64(wp, wp, c_l1=c_l1, eta_impact=eta, eps_abs=eps_a)
    assert (fp - wp).abs().max().item() == 0.0

    # 2. Exact stationarity residual F(u*) == 0 to <= 1e-13!
    u_pos = smooth_prox_l1_impact32_fp64(wp + d, wp, c_l1=c_l1, eta_impact=eta, eps_abs=eps_a) - wp
    u_neg = smooth_prox_l1_impact32_fp64(wp - d, wp, c_l1=c_l1, eta_impact=eta, eps_abs=eps_a) - wp
    assert (u_pos + u_neg).abs().max().item() <= 1e-13
    s_abs = u_pos.abs()
    h = torch.hypot(s_abs, torch.full_like(s_abs, eps_a))
    resid = (
        u_pos
        + c_l1 * (u_pos / h)
        + 1.5 * eta * torch.sign(u_pos) * torch.sqrt(s_abs) * torch.sqrt(s_abs / h)
        - d
    )
    assert float(resid.abs().max().item()) <= 1e-13 * (float(d.abs().max().item()) + 1.0)
    assert bool((u_pos.abs() <= d.abs() + 1e-12).all().item())
    assert bool((u_pos * d >= -1e-15).all().item())


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    losses=st.lists(
        st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    shift=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
    p_tail=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    shock_idx=st.integers(min_value=0, max_value=7),
    delta_pos=st.floats(min_value=0.01, max_value=5.0, allow_nan=False, allow_infinity=False),
)
def test_implicit_invariant_envelope_cvar_coherence_and_componentwise_monotonicity(
    losses: list[float],
    shift: float,
    scale: float,
    p_tail: float,
    shock_idx: int,
    delta_pos: float,
) -> None:
    """Coherent risk axioms incl. TRUE componentwise monotonicity shock (P1-B6-15)."""
    l_t = torch.tensor(losses, dtype=torch.float64)
    tau = 1e-2
    c_base = float(envelope_smooth_cvar_fp64(l_t, p_tail=p_tail, tau=tau).item())

    # 1. Translation equivariance
    c_shift = float(envelope_smooth_cvar_fp64(l_t + shift, p_tail=p_tail, tau=tau).item())
    assert abs(c_shift - (c_base + shift)) <= 1e-10 * (1.0 + abs(shift) + abs(c_base))

    # 2. Joint positive homogeneity
    c_scale = float(envelope_smooth_cvar_fp64(l_t * scale, p_tail=p_tail, tau=tau * scale).item())
    assert abs(c_scale - scale * c_base) <= 1e-10 * (1.0 + abs(scale * c_base))

    # 3. Dominance over mean
    assert c_base >= float(l_t.mean().item()) - 1e-11

    # 4. P1-B6-15: TRUE componentwise monotonicity (shock ONE coordinate only!)
    l_up = l_t.clone()
    l_up[shock_idx % len(losses)] += delta_pos
    c_up = float(envelope_smooth_cvar_fp64(l_up, p_tail=p_tail, tau=tau).item())
    assert c_up >= c_base - 1e-11

    # 5. Permutation invariance
    c_rev = float(
        envelope_smooth_cvar_fp64(torch.flip(l_t, dims=[0]), p_tail=p_tail, tau=tau).item()
    )
    assert abs(c_rev - c_base) <= 1e-13


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    x_exp=st.sampled_from([-323, -200, -12, 0, 12, 200, 305]),
    ks_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    use_fp32=st.booleans(),
)
def test_implicit_invariant_rmsnorm_subnormal_308_and_multipartition_gross_cap(
    x_exp: int,
    ks_cap: float,
    use_fp32: bool,
) -> None:
    """Bug-to-property (#1694 / P0-B6-7): multi-partition gross cap <= cap on returned dtype!"""
    mag = math.ldexp(1.0, -1074) if x_exp == -323 else float(10.0**x_exp)
    x = torch.tensor([[mag, -0.5 * mag, 0.25 * mag, 0.0]], dtype=torch.float64)
    y = fp64_safe_rmsnorm(x, torch.ones(4, dtype=torch.float64), eps=1e-6)
    assert torch.isfinite(y).all()

    dtype = torch.float32 if use_fp32 else torch.float64
    coupling = _make_coupling("F5", hidden_dim=4, enabled=True, double=(not use_fp32))
    h = torch.zeros((4, 4), dtype=dtype)
    bs = torch.tensor([1.5, -1.5, 1.5, -1.5], dtype=dtype)
    pids = torch.tensor([17, 17, 18, 18], dtype=torch.int64)
    ks = V15KillSwitchSignal(gross_exposure_cap=ks_cap, decision_ts_ns=_TS_2022_01_03)
    dec = coupling.compute_end_to_end_decision_head(
        h,
        base_scores=bs,
        killswitch_signal=ks,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=pids,
        partition_gross_budgets={17: 0.5, 18: 0.5},
    )
    gross_l1 = float(dec.weights.to(dtype=torch.float64).abs().sum().item())
    eff_cap = min(coupling.config.dfl_gross_cap, ks_cap)
    assert gross_l1 <= eff_cap
    assert dec.max_gross_residual == 0.0
    if ks_cap == 0.0:
        assert gross_l1 == 0.0


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    extreme_exp=st.sampled_from([15, 25, 100, 200, 300, 307]),
    mid_a=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    mid_b=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    box_lim=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
    lock_last=st.booleans(),
)
def test_bug_to_property_ce_b6_1_kkt_neutrality_exact_to_1e307(
    extreme_exp: int,
    mid_a: float,
    mid_b: float,
    box_lim: float,
    lock_last: bool,
) -> None:
    """Bug-to-property (CE-B6-1 / P0-B6-8): translated KKT exact to +-1e307 with finite grad."""
    big = float(10.0**extreme_exp)
    z = torch.tensor([[big, -big, mid_a, mid_b, 0.0]], dtype=torch.float64, requires_grad=True)
    lo = torch.full_like(z, -box_lim)
    hi = torch.full_like(z, box_lim)
    tgt = torch.zeros((1, 1), dtype=torch.float64)
    lmask = torch.tensor([[False, False, False, False, lock_last]])
    lvals = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.5 * box_lim if lock_last else 0.0]], dtype=torch.float64
    )
    w = project_box_neutral_exact_fp64(z, lo, hi, tgt, locked_mask=lmask, locked_values=lvals)
    assert torch.isfinite(w).all()
    assert abs(float(w.sum().item())) <= 1e-14
    if lock_last:
        assert abs(float(w[0, 4].item()) - 0.5 * box_lim) == 0.0
    free_w = w[0, :4] if lock_last else w[0]
    assert float((free_w - box_lim).clamp(min=0.0).max().item()) <= 1e-15
    assert float((-box_lim - free_w).clamp(min=0.0).max().item()) <= 1e-15
    gz = torch.autograd.grad((w * torch.linspace(-1.0, 1.0, 5, dtype=torch.float64)).sum(), z)[0]
    assert torch.isfinite(gz).all()


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    mag_exp=st.sampled_from([-323, -150, -12, 0, 12, 150, 200, 300, 307]),
    c_l1=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    eta=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
)
def test_bug_to_property_ce_b6_2_smooth_prox_overflow_free_fwd_and_bwd(
    mag_exp: int,
    c_l1: float,
    eta: float,
) -> None:
    """Bug-to-property (CE-B6-2 / P1-B6-6): smooth_prox_l1_impact32_fp64 finite [2^-1074..1e307]."""
    mag = math.ldexp(1.0, -1074) if mag_exp == -323 else float(10.0**mag_exp)
    z = torch.tensor([[mag, -mag, 0.0]], dtype=torch.float64, requires_grad=True)
    w_prev = torch.zeros_like(z, requires_grad=True)
    out = smooth_prox_l1_impact32_fp64(z, w_prev, c_l1=c_l1, eta_impact=eta)
    assert torch.isfinite(out).all()
    assert float(out[0, 2].item()) == 0.0
    assert abs(float((out[0, 0] + out[0, 1]).item())) <= 1e-12 * max(mag, 1.0)
    loss = (out * torch.tensor([[1.0, -0.5, 0.25]], dtype=torch.float64)).sum()
    gz, gw = torch.autograd.grad(loss, (z, w_prev))
    assert torch.isfinite(gz).all() and torch.isfinite(gw).all()


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    col0_exp=st.sampled_from([-323, -150, -6, 0, 6, 150, 200, 300]),
    col1_exp=st.sampled_from([-6, 0, 6]),
)
def test_bug_to_property_ce_b6_3_multiscale_factor_neutralization(
    col0_exp: int,
    col1_exp: int,
) -> None:
    """Bug-to-property (CE-B6-3 / P1-B6-4): rank-aware scaled SVD keeps multi-scale cols exact."""
    s0 = math.ldexp(1.0, -1074) if col0_exp == -323 else float(10.0**col0_exp)
    s1 = float(10.0**col1_exp)
    scores = torch.tensor([[0.1, -0.2, 0.3, -0.1]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor(
        [
            [
                [1.0 * s0, 1.0 * s1],
                [-1.0 * s0, 2.0 * s1],
                [1.0 * s0, -1.0 * s1],
                [-1.0 * s0, -2.0 * s1],
            ]
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    out = _differentiable_factor_neutralize_fp64(scores, b, ridge_lambda=1e-4)
    assert torch.isfinite(out).all()
    dot_c1 = abs(float((out[0] * b[0, :, 1]).sum().item())) / max(s1, 1.0)
    if col1_exp >= 0:
        assert dot_c1 <= 1e-4
    gs, gb = torch.autograd.grad(out.pow(2).sum(), (scores, b))
    assert torch.isfinite(gs).all() and torch.isfinite(gb).all()


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    shift_pow=st.sampled_from([0, 20, 40, 48, 50, 52]),
    p_tail=st.floats(min_value=0.1, max_value=0.8, allow_nan=False, allow_infinity=False),
)
def test_bug_to_property_ce_b6_4_cvar_translation_gradient_axiom_to_2pow52(
    shift_pow: int,
    p_tail: float,
) -> None:
    """Bug-to-property (CE-B6-4): exact cash-translation invariance & sum(grad)==1 up to 2^52."""
    base = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64, requires_grad=True)
    shift = float(2**shift_pow) if shift_pow > 0 else 0.0
    shifted = (base.detach() + shift).requires_grad_(True)
    c0 = envelope_smooth_cvar_fp64(base, p_tail=p_tail, tau=0.01)
    c1 = envelope_smooth_cvar_fp64(shifted, p_tail=p_tail, tau=0.01)
    g0 = torch.autograd.grad(c0, base)[0]
    g1 = torch.autograd.grad(c1, shifted)[0]
    assert abs(float(g0.sum().item()) - 1.0) <= 1e-14
    assert abs(float(g1.sum().item()) - 1.0) <= 1e-14
    assert (g0 - g1).abs().max().item() <= 1e-14
    c1_val = float(c1.detach().item())
    c0_val = float(c0.detach().item())
    assert abs((c1_val - shift) - c0_val) <= math.ulp(max(abs(c1_val), 1.0)) + 1e-12


@settings(max_examples=30, derandomize=True, deadline=None, database=None)
@given(
    outlier_exp=st.sampled_from([20, 48, 100, 250]),
    upper_outlier=st.booleans(),
    p_tail=st.sampled_from([1e-20, 1e-10, 0.05, 0.25, 0.5 - 1e-14, 0.5, 0.5 + 1e-14, 0.75, 0.9]),
)
def test_bug_to_property_ce_b6_5_and_p1_b6_5_cvar_outliers_and_boundary_splits(
    outlier_exp: int,
    upper_outlier: bool,
    p_tail: float,
) -> None:
    """Bug-to-property (CE-B6-5 / P1-B6-5 / P1-B6-15): keeps generated outlier in ALL branches!"""
    out_val = float(10.0**outlier_exp) if upper_outlier else -float(10.0**outlier_exp)
    arr = [0.0, 2.0, 4.0, out_val] if upper_outlier else [out_val, 0.0, 2.0, 4.0]
    vec = torch.tensor(arr, dtype=torch.float64, requires_grad=True)
    c = envelope_smooth_cvar_fp64(vec, p_tail=p_tail, tau=0.01)
    g = torch.autograd.grad(c, vec)[0]
    assert torch.isfinite(c) and torch.isfinite(g).all()
    assert abs(float(g.sum().item()) - 1.0) <= 1e-12

    # 2-atom boundary split with +-1e100 outlier (exact P1-B6-5 family!)
    arr2 = [0.0, out_val] if upper_outlier else [out_val, 0.0]
    v2 = torch.tensor(arr2, dtype=torch.float64, requires_grad=True)
    c2 = envelope_smooth_cvar_fp64(v2, p_tail=p_tail, tau=1.0)
    g2 = torch.autograd.grad(c2, v2)[0]
    assert torch.isfinite(c2) and torch.isfinite(g2).all()
    assert abs(float(g2.sum().item()) - 1.0) <= 1e-12

    # Singleton at tau=1e-18
    s_in = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    c_s = envelope_smooth_cvar_fp64(s_in, p_tail=0.25, tau=1e-18)
    g_s = torch.autograd.grad(c_s, s_in)[0]
    assert abs(float(g_s.item()) - 1.0) <= 1e-12


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    p_ruin_v=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    rec_v=st.floats(min_value=0.0, max_value=0.95, allow_nan=False, allow_infinity=False),
    p_abs_v=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    log_gamma=st.floats(min_value=-5.0, max_value=6000.0, allow_nan=False, allow_infinity=False),
)
def test_bug_to_property_p0_b6_9_20atom_kelly_positive_wealth_and_srm_bounds(
    p_ruin_v: float,
    rec_v: float,
    p_abs_v: float,
    log_gamma: float,
) -> None:
    """Bug-to-property (#1694 / P0-B6-9): 20-atom Kelly ALWAYS preserves positive wealth on every
    positive-mass atom & coherent SRM stays inside [-max(atoms), -min(atoms)] up to gamma=6000!"""
    c_f5 = _make_coupling("F5", hidden_dim=4, double=True)
    with torch.no_grad():
        c_f5.decision_log_gamma.fill_(log_gamma)
    q = _make_monotonic_19q((1,), seed=17, dtype=torch.float64)
    _, srm, kelly = c_f5._compute_20atom_spectral_kelly_features_fp64(
        q,
        p_ruin=torch.tensor([p_ruin_v], dtype=torch.float64),
        ruin_recovery_factor=torch.tensor([rec_v], dtype=torch.float64),
        confidence=torch.tensor([1.0 - p_abs_v], dtype=torch.float64),
        active_mask=torch.tensor([True]),
    )
    assert torch.isfinite(srm).all() and torch.isfinite(kelly).all()
    fk = float(kelly.item())
    if p_abs_v == 1.0:
        assert fk == 0.0
    # Verify positive wealth on EVERY positive-mass atom & exact SRM support bounds!
    x_surv = torch.expm1(q[0].clamp(-10.0, 10.0)).tolist()
    pos_atoms = []
    if p_ruin_v > 0.0:
        pos_atoms.append(rec_v - 1.0)
    if p_ruin_v < 1.0:
        pos_atoms.extend(x_surv)
    for a in pos_atoms:
        assert 1.0 + fk * a > 0.0
    srm_v = float(srm.item())
    assert -max(pos_atoms) - 1e-12 <= srm_v <= -min(pos_atoms) + 1e-12


# ---------------------------------------------------------------------------
# PASS 2 EXHAUSTIVE REGRESSION & DETERMINISTIC PROPERTY SUITE (ALL 26 FINDINGS)
# ---------------------------------------------------------------------------


def test_p1_b6_14_real_cuda_default_device_rng_repeatability_and_state_restoration() -> None:
    """P1-B6-14: Real CUDA default-device init repeatability & exact CUDA RNG state restoration."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable in this environment")

    cuda_dev = torch.device("cuda", torch.cuda.current_device())
    cfg = V15DeepCouplingConfig(
        family_id="F3",
        hidden_dim=8,
        enabled=False,
        isolate_init_rng=False,
        init_seed=999,
    )

    torch.cuda.manual_seed_all(12345)
    state_a_before = torch.cuda.get_rng_state(cuda_dev).clone()
    with torch.device(cuda_dev):
        m_a = V15IntraFamilyCoupling(cfg)
    state_a_after = torch.cuda.get_rng_state(cuda_dev).clone()
    assert torch.equal(state_a_before, state_a_after)

    torch.cuda.manual_seed_all(67890)
    _ = torch.randn((32, 32), device=cuda_dev)
    state_b_before = torch.cuda.get_rng_state(cuda_dev).clone()
    assert not torch.equal(state_a_before, state_b_before)
    with torch.device(cuda_dev):
        m_b = V15IntraFamilyCoupling(cfg)
    state_b_after = torch.cuda.get_rng_state(cuda_dev).clone()
    assert torch.equal(state_b_before, state_b_after)

    params_a = dict(m_a.named_parameters())
    params_b = dict(m_b.named_parameters())
    assert set(params_a) == set(params_b)
    for name, pa in params_a.items():
        pb = params_b[name]
        assert pa.device.type == "cuda" and pb.device.type == "cuda"
        assert torch.equal(pa, pb), f"CUDA param mismatch on {name}"


def test_pass2_all_26_exact_astra_witnesses() -> None:
    """Exact reproduction witnesses for ALL 26 Astra Max Pass 2 findings (`7 P0 + 16 P1 + 3 P2`)."""
    # 1. P0-B6-2: Fresh multi-token MoE requires explicit legal FM-8 partition identity
    c_f3 = _make_coupling("F3", hidden_dim=4, double=True)
    h_2 = torch.randn(2, 4, dtype=torch.float64)
    logits_2 = torch.randn(2, 4, dtype=torch.float64)
    with pytest.raises(ValueError, match="FM8_PARTITION_ID_REQUIRED"):
        c_f3.apply_moe_regime_coupling(h_2, logits_2)
    moe_ok = c_f3.apply_moe_regime_coupling(h_2, logits_2, fm8_partition_id=17)
    assert torch.isfinite(moe_ok.hidden).all() and torch.isfinite(moe_ok.router_logits).all()

    # 2. P0-B6-3: Empty caller clock rejected on timed TTT & Decision Head; timeless_identity()
    #    leaves ALL 3 TTT inputs (lr, momentum, grad_or_delta) completely unchanged!
    c_f1 = _make_coupling("F1", hidden_dim=4, double=True)
    ks_timed = V15KillSwitchSignal(
        ttt_lr_scale=0.5, ttt_momentum_scale=0.5, decision_ts_ns=_TS_2022_01_03
    )
    with pytest.raises(ValueError, match="EMPTY_CALLER_CLOCK"):
        c_f1.modulate_ttt_write(
            0.1,
            0.9,
            torch.ones(2, 4, dtype=torch.float64),
            killswitch_signal=ks_timed,
            as_of_ts_ns=torch.empty((0,), dtype=torch.int64),
        )
    c_f5 = _make_coupling("F5", hidden_dim=4, double=True)
    with pytest.raises(ValueError, match="EMPTY_CALLER_CLOCK"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            killswitch_signal=ks_timed,
            as_of_ts_ns=torch.empty((0,), dtype=torch.int64),
            fm8_partition_id=17,
        )
    g_raw = torch.tensor([4.0, -3.0, 2.5, -1.5], dtype=torch.float64)
    lr_id, mom_id, g_id = c_f1.modulate_ttt_write(
        0.25, 0.85, g_raw, killswitch_signal=V15KillSwitchSignal.timeless_identity()
    )
    assert lr_id == 0.25 and mom_id == 0.85 and torch.equal(g_id, g_raw)

    # 3. P0-B6-4: Ambiguous lower-rank 1D multi-element clock rejected; explicit (B,1)/(1,L) work;
    #    supplied as_of_ts_ns validated even when killswitch_signal is None!
    ks_mat = V15KillSwitchSignal(
        ttt_lr_scale=0.5,
        decision_ts_ns=_TS_2022_01_03 + 10,
    )
    with pytest.raises(ValueError, match="AMBIGUOUS_CLOCK_SHAPE"):
        c_f1.modulate_ttt_write(
            0.1,
            0.9,
            torch.ones(2, 2, 4, dtype=torch.float64),
            killswitch_signal=ks_mat,
            as_of_ts_ns=torch.tensor([_TS_2022_01_03 + 11, _TS_2022_01_03 + 12], dtype=torch.int64),
        )
    # Explicit (1, 2) with causal timestamps >= decision_ts_ns succeeds; (2, 1) with 9 < 10 fails!
    _, _, g_bcast_ok = c_f1.modulate_ttt_write(
        0.1,
        0.9,
        torch.ones(2, 2, 4, dtype=torch.float64),
        killswitch_signal=ks_mat,
        as_of_ts_ns=torch.tensor([[_TS_2022_01_03 + 11, _TS_2022_01_03 + 12]], dtype=torch.int64),
    )
    assert torch.isfinite(g_bcast_ok).all()
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1.modulate_ttt_write(
            0.1,
            0.9,
            torch.ones(2, 2, 4, dtype=torch.float64),
            killswitch_signal=ks_mat,
            as_of_ts_ns=torch.tensor(
                [[_TS_2022_01_03 + 9], [_TS_2022_01_03 + 12]], dtype=torch.int64
            ),
        )
    with pytest.raises(SealViolationError):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            killswitch_signal=None,
            as_of_ts_ns=SEAL_CUTOFF_TS_NS,
            fm8_partition_id=17,
        )
    with pytest.raises(SealViolationError):
        c_f1.modulate_ttt_write(
            0.1,
            0.9,
            torch.ones(2, 4, dtype=torch.float64),
            killswitch_signal=None,
            as_of_ts_ns=SEAL_CUTOFF_TS_NS,
        )

    # 4. P0-B6-6: _scale_safe_sharpe_fp64 on [1e200, 1e200], eps=1e-4 -> exact 1e204 & grad 5000
    r_const = torch.tensor([1e200, 1e200], dtype=torch.float64, requires_grad=True)
    sh_const = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_const, 1e-4)
    assert math.isclose(float(sh_const.item()), 1e204, rel_tol=1e-13)
    g_sh = torch.autograd.grad(sh_const, r_const)[0]
    assert torch.isfinite(g_sh).all()
    assert torch.allclose(g_sh, torch.tensor([5000.0, 5000.0], dtype=torch.float64), rtol=1e-12)

    # 5. P0-B6-7: Locked FP32 rounding vs cap=0.30, FP64 +-5e-14 vs cap=0, declared budgets!
    c32 = _make_coupling("F5", hidden_dim=4, double=False)
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_GROSS_CAP"):
        c32.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float32),
            w_prev=torch.tensor([0.15, -0.15], dtype=torch.float64),
            tradable_mask=torch.tensor([False, False]),
            killswitch_signal=V15KillSwitchSignal(
                gross_exposure_cap=0.30, decision_ts_ns=_TS_2022_01_03
            ),
            as_of_ts_ns=_TS_2022_01_03,
            fm8_partition_id=17,
        )
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_GROSS_CAP"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            w_prev=torch.tensor([5e-14, -5e-14], dtype=torch.float64),
            tradable_mask=torch.tensor([False, False]),
            killswitch_signal=V15KillSwitchSignal(
                gross_exposure_cap=0.0, decision_ts_ns=_TS_2022_01_03
            ),
            as_of_ts_ns=_TS_2022_01_03,
            fm8_partition_id=17,
        )
    with pytest.raises(ValueError, match="PARTITION_GROSS_BUDGETS_REQUIRED"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(3, 4, dtype=torch.float64),
            base_scores=torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64),
            fm8_partition_id=torch.tensor([17, 17, 18], dtype=torch.int64),
        )
    # Declared BINDING budgets (0.25 < 0.40 box capacity!): adding/removing singleton partition 18
    # leaves partition 17 BIT-EXACT even when partition 17's budget strictly binds!
    budgets = {17: 0.25, 18: 0.75}
    dec_17 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([1.5, -1.5], dtype=torch.float64),
        fm8_partition_id=torch.tensor([17, 17], dtype=torch.int64),
        partition_gross_budgets=budgets,
    )
    assert math.isclose(float(dec_17.weights.abs().sum().item()), 0.25, rel_tol=1e-10)
    dec_17_18 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(3, 4, dtype=torch.float64),
        base_scores=torch.tensor([1.5, -1.5, 9.0], dtype=torch.float64),
        fm8_partition_id=torch.tensor([17, 17, 18], dtype=torch.int64),
        partition_gross_budgets=budgets,
    )
    assert torch.equal(dec_17.weights, dec_17_18.weights[:2])
    assert float(dec_17_18.weights[2].item()) == 0.0

    # 6. P0-B6-8 & P1-B6-3: KKT free-only tol, locked box check, FP32 box cert, 4-ULP tie guard
    w_kkt_big_lock = project_box_neutral_exact_fp64(
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([-1.0, -1e16], dtype=torch.float64),
        torch.tensor([1.0, 1e16], dtype=torch.float64),
        torch.tensor(0.2, dtype=torch.float64),
        locked_mask=torch.tensor([False, True]),
        locked_values=torch.tensor([0.0, 0.0], dtype=torch.float64),
    )
    assert math.isclose(float(w_kkt_big_lock[0].item()), 0.2, abs_tol=1e-15)
    assert float(w_kkt_big_lock[1].item()) == 0.0
    # Interior z=(1-5e-13, -1+5e-13) in [-1,1] has exact free gradient (0.5, -0.5)!
    z_int = torch.tensor([1.0 - 5e-13, -1.0 + 5e-13], dtype=torch.float64, requires_grad=True)
    w_int = project_box_neutral_exact_fp64(
        z_int,
        torch.tensor([-1.0, -1.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    gz_int = torch.autograd.grad(w_int[0], z_int)[0]
    assert torch.allclose(gz_int, torch.tensor([0.5, -0.5], dtype=torch.float64), atol=1e-14)
    # Locked holdings outside declared box bounds MUST fail closed!
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_BOX_BOUNDS"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            w_prev=torch.tensor([0.3, -0.3], dtype=torch.float64),
            tradable_mask=torch.tensor([False, False]),
            fm8_partition_id=17,
        )
    # FP32 tradable box certification against dfl_max_abs_weight=0.20 (no FP32 round-up!)
    dec_box32 = c32.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float32),
        base_scores=torch.tensor([5.0, -5.0], dtype=torch.float32),
        fm8_partition_id=17,
    )
    assert float(dec_box32.weights.to(torch.float64).abs().max().item()) <= 0.20
    assert dec_box32.max_box_residual == 0.0

    # 7. P0-B6-9: Tier A expm1_log_clamp=11.0, eps_ruin validation, exact abstention endpoints!
    q11 = torch.linspace(11.01, 11.019, 19, dtype=torch.float64).view(1, 1, 19)
    z11 = torch.zeros((1, 1), dtype=torch.float64)
    ho11 = UnifiedHorizonOutput(
        quantiles_log=q11,
        mu_log_quadrature=z11,
        mu_log_telescoped=z11,
        branch_log_increments=z11,
        expected_simple_return=z11,
        p_ruin=torch.tensor([[0.999999]], dtype=torch.float64),
        ruin_logits=z11,
        ruin_recovery_factor=torch.tensor([[0.0]], dtype=torch.float64),
        p_abstain=torch.tensor([[0.01]], dtype=torch.float64),
        abstain_logits=z11,
        confidence=torch.tensor([[0.99]], dtype=torch.float64),
        eps_ruin=0.10,
        expm1_log_clamp=11.0,
    )
    dec11 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(1, 4, dtype=torch.float64),
        horizon_output=ho11,
        horizon_idx=0,
        fm8_partition_id=17,
    )
    assert dec11.kelly_fraction is not None
    fk11 = float(dec11.kelly_fraction.item())
    assert 1.0 + fk11 * math.expm1(11.0) > 0.0
    assert 1.0 + fk11 * (-1.0) > 0.0
    # ruin_recovery_factor > eps_ruin MUST fail closed!
    with pytest.raises(ValueError, match="RUIN_RECOVERY_EXCEEDS_EPS_RUIN"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(1, 4, dtype=torch.float64),
            quantiles_19=q11[0],
            p_ruin=torch.tensor([0.1], dtype=torch.float64),
            ruin_recovery_factor=torch.tensor([0.2], dtype=torch.float64),
            eps_ruin=0.1,
            fm8_partition_id=17,
        )
    # p_abstain=1.0 with confidence=5e-6 MUST fail closed!
    with pytest.raises(ValueError, match="Conflicting p_abstain"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(1, 4, dtype=torch.float64),
            quantiles_19=q11[0],
            p_abstain=torch.tensor([1.0], dtype=torch.float64),
            confidence=torch.tensor([5e-6], dtype=torch.float64),
            fm8_partition_id=17,
        )

    # 8. P0-B6-1 [P1]: forward() with all hooks individually off ignores unused timed killswitch!
    c_f1_all_off = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F1", hidden_dim=4, enabled=True)
    ).double()
    for hk in c_f1_all_off.family_spec.enabled_hooks:
        c_f1_all_off.set_hook_enabled(hk, False)
    h_in = torch.randn(2, 4, dtype=torch.float64)
    ctx_off = V15CouplingContext(killswitch_signal=ks_timed, as_of_ts_ns=None)
    h_pass, aux_pass = c_f1_all_off.forward(h_in, context=ctx_off)
    assert torch.equal(h_pass, h_in) and aux_pass["enabled"] is False

    # 9. P1-B6-2: FP32 h + FP64 base_scores preserves exact FP64 scores (1+2^-30 and 1e100)!
    bs_hi_prec = torch.tensor([1.0 + 2.0**-30, -1.0], dtype=torch.float64)
    dec_prec = c32.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float32),
        base_scores=bs_hi_prec,
        fm8_partition_id=17,
    )
    assert dec_prec.scores.dtype == torch.float64
    assert torch.equal(dec_prec.scores, bs_hi_prec)
    bs_1e100 = torch.tensor([1e100, -1e100], dtype=torch.float64)
    dec_1e100 = c32.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float32),
        base_scores=bs_1e100,
        fm8_partition_id=17,
    )
    assert dec_1e100.scores.dtype == torch.float64 and torch.equal(dec_1e100.scores, bs_1e100)

    # 10. P1-B6-4: 106-bit DD-MGS ridge on [2^60 v, 2^60 v + 256 u], lam=1e-4 -> exact residual!
    v_vec = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    u_vec = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    s_dd = u_vec.clone().requires_grad_(True)
    b_dd = torch.stack([float(2**60) * v_vec, float(2**60) * v_vec + 256.0 * u_vec], dim=-1)
    b_dd = b_dd.clone().requires_grad_(True)
    res_dd = _differentiable_factor_neutralize_fp64(s_dd, b_dd, ridge_lambda=1e-4)
    # Exact closed form for orthogonal ||v||^2 = ||u||^2 = 4 with B = [a v, a v + c u]:
    # residual = (lam / (2*c^2 + lam)) * u  (x1 = -x2 = -x minimizes 4*(c*x-1)^2 + 2*lam*x^2)
    exact_factor = 1e-4 / (2.0 * 256.0 * 256.0 + 1e-4)
    assert torch.allclose(res_dd, exact_factor * u_vec, rtol=1e-10, atol=1e-15)
    gs_dd, gb_dd = torch.autograd.grad((res_dd * u_vec).sum(), (s_dd, b_dd))
    assert torch.isfinite(gs_dd).all() and torch.isfinite(gb_dd).all()

    # 11. P1-B6-5: Overflow-safe softplus_tau, CVaR (-1e308, +1e308), singleton p=1e-310!
    sp_tiny = _overflow_safe_softplus_tau_fp64(torch.tensor(-750e100, dtype=torch.float64), 1e100)
    assert math.isclose(float(sp_tiny.item()), math.exp(math.log(1e100) - 750.0), rel_tol=1e-12)
    cvar_308 = envelope_smooth_cvar_fp64(
        torch.tensor([-1e308, 1e308], dtype=torch.float64), p_tail=0.5, tau=1.0
    )
    assert math.isclose(float(cvar_308.item()), 1e308, rel_tol=1e-14)
    x_sing = torch.tensor([3.5], dtype=torch.float64, requires_grad=True)
    cvar_sing = envelope_smooth_cvar_fp64(x_sing, p_tail=1e-310, tau=1.0)
    g_sing = torch.autograd.grad(cvar_sing, x_sing)[0]
    assert math.isclose(float(g_sing.item()), 1.0, abs_tol=1e-14)

    # 12. P1-B6-6: Zero-cost w_prev=2^54, z=1 -> exact 1.0; tiny z=1e-22 matches backward slope!
    out_zc = smooth_prox_l1_impact32_fp64(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([float(2**54)], dtype=torch.float64),
        c_l1=0.0,
        eta_impact=0.0,
    )
    assert float(out_zc.item()) == 1.0
    z_tiny = torch.tensor([1e-22], dtype=torch.float64, requires_grad=True)
    w_zero = torch.tensor([0.0], dtype=torch.float64)
    u_tiny = smooth_prox_l1_impact32_fp64(z_tiny, w_zero, c_l1=0.005, eta_impact=0.05, eps_abs=1e-4)
    slope_tiny = float(torch.autograd.grad(u_tiny.sum(), z_tiny)[0].item())
    assert math.isclose(float(u_tiny.item()) / 1e-22, slope_tiny, rel_tol=1e-10)

    # 13. P1-B6-7: F2 106-bit DD tangent cancellation, zero-tangent safe beta_d, h=delta=0 grad=I!
    out_dd_f2 = scale_invariant_sphere_retract_fp64(
        torch.tensor([[1.0, 1.0]], dtype=torch.float64),
        torch.tensor([[1e16 + 2.0, 1e16 - 2.0]], dtype=torch.float64),
    )
    assert torch.allclose(
        out_dd_f2,
        torch.tensor([[3.0 / math.sqrt(5.0), -1.0 / math.sqrt(5.0)]], dtype=torch.float64),
        rtol=1e-13,
    )
    out_tiny_rad = scale_invariant_sphere_retract_fp64(
        torch.tensor([[1e-300, 0.0]], dtype=torch.float64),
        torch.tensor([[1e100, 0.0]], dtype=torch.float64),
    )
    assert torch.equal(out_tiny_rad, torch.tensor([[1e-300, 0.0]], dtype=torch.float64))
    h0_f2 = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    d0_f2 = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    y0_f2 = scale_invariant_sphere_retract_fp64(h0_f2, d0_f2)
    jac_h = torch.stack(
        [torch.autograd.grad(y0_f2[0, k], h0_f2, retain_graph=True)[0][0] for k in range(3)]
    )
    assert torch.equal(jac_h, torch.eye(3, dtype=torch.float64))

    # 14. P1-B6-8: Scalar 0D MIRAS grad == 1/(5*sqrt(5)); (1,2) radius rejected on (2,2) grad!
    g_0d = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    y_0d = miras_yaad_clip_tensor_fp64(g_0d, delta=1.0)
    g_0d_grad = torch.autograd.grad(y_0d, g_0d)[0]
    assert math.isclose(float(g_0d_grad.item()), 1.0 / (5.0 * math.sqrt(5.0)), rel_tol=1e-13)
    with pytest.raises(ValueError, match="incompatible with target shape"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(2, 2, dtype=torch.float64),
            killswitch_signal=V15KillSwitchSignal(
                miras_yaad_delta=torch.tensor([[1.0, 2.0]], dtype=torch.float64),
                decision_ts_ns=_TS_2022_01_03,
            ),
            as_of_ts_ns=_TS_2022_01_03,
        )

    # 15. P1-B6-9: Scalar RMSNorm x=1e200, w=1e300, eps=1 -> finite grad == 1e-300!
    x_rms = torch.tensor([1e200], dtype=torch.float64, requires_grad=True)
    w_rms = torch.tensor([1e300], dtype=torch.float64)
    y_rms = fp64_safe_rmsnorm(x_rms, w_rms, eps=1.0)
    g_rms = torch.autograd.grad(y_rms.sum(), x_rms)[0]
    assert math.isclose(float(g_rms.item()), 1e-300, rel_tol=1e-12)

    # 16. P1-B6-11: MoE load 1e-12 deadband + raw-Gram Charbonnier SIMBAL (2*I_4 -> ~3.0)!
    c_moe = _make_coupling("F3", hidden_dim=4, double=True)
    c_moe.record_moe_partition_load(
        fm8_partition_id=17,
        as_of_ts_ns=_TS_2022_01_03,
        observed_load_frac=torch.tensor(
            [0.25 + 5e-13, 0.25 - 5e-13, 0.25, 0.25], dtype=torch.float64
        ),
    )
    assert c_moe.get_extra_state()["moe_partition_history"][17][0]["bias"] == [0.0, 0.0, 0.0, 0.0]
    with torch.no_grad():
        c_moe.router_regime_hidden.weight.copy_(2.0 * torch.eye(4, dtype=torch.float64))
    _, l_simbal = c_moe.compute_moe_orthogonality_losses_fp64()
    expected_simbal = math.hypot(3.0, 1e-8) - 1e-8  # 2.9999999900000017 (upstream 1e-8 default!)
    assert math.isclose(float(l_simbal.item()), expected_simbal, rel_tol=0.0, abs_tol=1e-12)

    # 17. P1-B6-12: Idempotent retry after T2 (T1, T2, T1), corrupted first bias rejected,
    #     nested nn.Module strict load missing _extra_state refuses mutation!
    c_hist = _make_coupling("F3", hidden_dim=4, double=True)
    p1 = torch.tensor([0.4, 0.2, 0.2, 0.2], dtype=torch.float64)
    p2 = torch.tensor([0.1, 0.3, 0.3, 0.3], dtype=torch.float64)
    c_hist.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=p1
    )
    c_hist.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_04, observed_load_frac=p2
    )
    snap_after_t2 = copy.deepcopy(c_hist.get_extra_state())
    c_hist.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=p1
    )
    assert c_hist.get_extra_state() == snap_after_t2
    bad_extra = copy.deepcopy(c_hist.get_extra_state())
    bad_extra["moe_partition_history"][17][0]["bias"] = [0.0, 0.0, 1.0, 1.0]
    with pytest.raises(ValueError, match="CORRUPTED_MOE_BIAS_RECURRENCE"):
        c_hist.set_extra_state(bad_extra)

    class _NestedWrapper(torch.nn.Module):
        def __init__(self, inner: V15IntraFamilyCoupling) -> None:
            super().__init__()
            self.coupling = inner

    wrapper = _NestedWrapper(c_hist)
    snap_before = copy.deepcopy(c_hist.get_extra_state())
    sd_missing_extra = {k: v for k, v in wrapper.state_dict().items() if "_extra_state" not in k}
    with pytest.raises(RuntimeError, match="Missing key"):
        wrapper.load_state_dict(sd_missing_extra, strict=True)
    assert c_hist.get_extra_state() == snap_before

    # 18. P1-B6-13: Multi-token JEPA supervision needs FM-8; beta=1e200, err=1e100 -> 5e199!
    c_jepa = _make_coupling("F3", hidden_dim=4, double=True)
    with pytest.raises(ValueError, match="FM8_PARTITION_ID_REQUIRED"):
        c_jepa.compute_jepa_aux_physics_heads(
            torch.randn(2, 4, dtype=torch.float64),
            targets={"tail_shape_state": torch.zeros(2, 4, dtype=torch.float64)},
        )
    with torch.no_grad():
        c_jepa.jepa_aux_tail_head.bias.zero_()
    out_big_huber = c_jepa.compute_jepa_aux_physics_heads(
        torch.zeros(1, 4, dtype=torch.float64),
        targets={"tail_shape_state": torch.full((1, 4), 1e100, dtype=torch.float64)},
        fm8_partition_id=17,
        huber_beta=1e200,
    )
    assert math.isclose(float(out_big_huber["aux_loss"].item()), 5e199, rel_tol=1e-12)

    # 19. P1-B6-17: Live dw/d(gross_exposure_cap) == 0.5 on saturated single-partition ±0.15!
    cap_t = torch.tensor(0.30, dtype=torch.float64, requires_grad=True)
    dec_cap = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([2.0, -2.0], dtype=torch.float64),
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=cap_t, decision_ts_ns=_TS_2022_01_03
        ),
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=17,
    )
    g_cap = torch.autograd.grad(dec_cap.weights[0], cap_t)[0]
    assert math.isclose(float(g_cap.item()), 0.5, abs_tol=1e-12)

    # 20. P1-B6-18: FP32 realized net_returns matches certified returned w_out bit-exact!
    c32_zero_cost = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5",
            hidden_dim=4,
            dfl_l1_deadband=0.0,
            dfl_impact_eta=0.0,
            dfl_linear_cost_rate=0.0,
            dfl_impact_kappa=0.0,
        )
    )
    dec_ret32 = c32_zero_cost.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float32),
        base_scores=torch.tensor([2.0, -2.0], dtype=torch.float32),
        realized_returns=torch.tensor([1.0, -1.0], dtype=torch.float32),
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=0.30, decision_ts_ns=_TS_2022_01_03
        ),
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=17,
    )
    assert dec_ret32.net_returns is not None
    expected_net = float((dec_ret32.weights.double() * torch.tensor([1.0, -1.0])).sum().item())
    assert float(dec_ret32.net_returns.item()) == expected_net

    # 21. P2-B6-5: dfl_spectral_gamma=6000.0 constructs cleanly without exp overflow!
    c_g6000 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F5", hidden_dim=4, dfl_spectral_gamma=6000.0)
    )
    assert torch.isfinite(c_g6000.decision_log_gamma).all()
    assert math.isclose(float(c_g6000.decision_log_gamma.item()), 6000.0, rel_tol=1e-6)

    # 22. P2-B6-6: Empty leading batch (0, 2, 4) returns empty outputs + differentiable 0 loss!
    h_empty = torch.zeros((0, 2, 4), dtype=torch.float64, requires_grad=True)
    dec_empty = c_f5.compute_end_to_end_decision_head(h_empty, fm8_partition_id=17)
    assert dec_empty.weights.shape == (0, 2) and dec_empty.trades.shape == (0, 2)
    assert dec_empty.scores.shape == (0, 2)
    assert dec_empty.total_loss is not None and float(dec_empty.total_loss.item()) == 0.0
    g_empty = torch.autograd.grad(dec_empty.total_loss, h_empty)[0]
    assert g_empty.shape == (0, 2, 4)


@settings(max_examples=25, derandomize=True, deadline=None, database=None)
@given(
    mag_exp=st.sampled_from([-200, -50, -6, 0, 6, 50, 200, 250]),
    eps_v=st.sampled_from([1e-6, 1e-4, 1e-2]),
    p_tiny=st.sampled_from([1e-310, 1e-100, 1e-20, 0.25, 0.5]),
)
def test_pass2_property_scale_safe_sharpe_and_tiny_p_cvar(
    mag_exp: int,
    eps_v: float,
    p_tiny: float,
) -> None:
    """Bug-to-property (P0-B6-6 & P1-B6-5): Sharpe exact across 10^[-200..250]; CVaR tiny p."""
    m = float(10.0**mag_exp)
    r_c = torch.tensor([m, m], dtype=torch.float64, requires_grad=True)
    sh = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_c, eps_v)
    assert torch.isfinite(sh)
    assert math.isclose(float(sh.item()), m / eps_v, rel_tol=1e-12)
    g_r = torch.autograd.grad(sh, r_c)[0]
    assert torch.isfinite(g_r).all()
    assert torch.allclose(g_r, torch.full((2,), 0.5 / eps_v, dtype=torch.float64), rtol=1e-12)

    s_1 = torch.tensor([2.0], dtype=torch.float64, requires_grad=True)
    c_1 = envelope_smooth_cvar_fp64(s_1, p_tail=p_tiny, tau=1.0)
    g_1 = torch.autograd.grad(c_1, s_1)[0]
    one_m_p_ref = (
        (1.0 - p_tiny) * (1.0 + p_tiny * (0.5 + p_tiny * (1.0 / 3.0 + 0.25 * p_tiny)))
        if p_tiny < 1e-8
        else -((1.0 - p_tiny) / p_tiny) * math.log1p(-p_tiny)
    )
    c_1_ref = 2.0 + 1.0 * ((-math.log(p_tiny)) + one_m_p_ref)
    assert math.isclose(float(c_1.item()), c_1_ref, rel_tol=1e-12)
    assert math.isclose(float(g_1.item()), 1.0, abs_tol=1e-14)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    col_pow=st.sampled_from([20, 40, 60]),
    ulp_mult=st.sampled_from([1.0, 4.0, 16.0]),
    lam=st.sampled_from([1e-6, 1e-4, 1e-2]),
)
def test_pass2_property_106bit_dd_ridge_near_collinear(
    col_pow: int,
    ulp_mult: float,
    lam: float,
) -> None:
    """Bug-to-property (P1-B6-4): 106-bit DD ridge recovers exact orthogonal residual AND VJPs."""
    v = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float64)
    u = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float64)
    a = float(2**col_pow)
    # Keep c >= ulp(a) so a*v + c*u preserves c*u in IEEE-754 binary64 input representation
    c = ulp_mult * max(1.0, math.ldexp(1.0, col_pow - 52))
    s = u.clone().requires_grad_(True)
    b = torch.stack([a * v, a * v + c * u], dim=-1).clone().requires_grad_(True)
    r = _differentiable_factor_neutralize_fp64(s, b, ridge_lambda=lam)
    det = 16.0 * a * a * c * c + 8.0 * a * a * lam + 4.0 * c * c * lam + lam * lam
    u_coef = (8.0 * a * a * lam + lam * lam) / det
    v_coef = -(4.0 * a * c * lam) / det
    expected_r = u_coef * u + v_coef * v
    assert torch.isfinite(r).all()
    assert torch.allclose(r, expected_r, rtol=1e-11, atol=1e-15)
    gs, gb = torch.autograd.grad((r * u).sum(), (s, b))
    # Independent exact analytical VJP for L = u^T r(u, B): gs == expected_r, gb == -2 r beta^T!
    beta_ref = torch.tensor(
        [-(16.0 * a * a * c) / det, (4.0 * (4.0 * a * a + lam) * c) / det], dtype=torch.float64
    )
    expected_gb = -2.0 * expected_r.unsqueeze(-1) * beta_ref.unsqueeze(0)
    assert torch.allclose(gs, expected_r, rtol=1e-10, atol=1e-15)
    assert torch.allclose(gb, expected_gb, rtol=1e-10, atol=1e-15)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    lock_bound_exp=st.sampled_from([6, 16, 100, 200]),
    tgt_v=st.floats(min_value=-0.8, max_value=0.8, allow_nan=False, allow_infinity=False),
    interior_margin=st.sampled_from([1e-13, 5e-13, 1e-10, 1e-4]),
)
def test_pass2_property_kkt_locked_bound_isolation_and_interior_grad(
    lock_bound_exp: int,
    tgt_v: float,
    interior_margin: float,
) -> None:
    """Bug-to-property (P0-B6-8 & P1-B6-3): locked bounds isolate free solve and 4-ULP grads."""
    big_b = float(10.0**lock_bound_exp)
    w = project_box_neutral_exact_fp64(
        torch.tensor([0.0, 0.0], dtype=torch.float64),
        torch.tensor([-1.0, -big_b], dtype=torch.float64),
        torch.tensor([1.0, big_b], dtype=torch.float64),
        torch.tensor(tgt_v, dtype=torch.float64),
        locked_mask=torch.tensor([False, True]),
        locked_values=torch.tensor([0.0, 0.0], dtype=torch.float64),
    )
    assert abs(float(w[0].item()) - tgt_v) <= 1e-14
    assert float(w[1].item()) == 0.0

    z = torch.tensor([1.0 - interior_margin, -1.0 + interior_margin], dtype=torch.float64)
    z = z.requires_grad_(True)
    w_i = project_box_neutral_exact_fp64(
        z,
        torch.tensor([-1.0, -1.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    g_i = torch.autograd.grad(w_i[0], z)[0]
    assert torch.allclose(g_i, torch.tensor([0.5, -0.5], dtype=torch.float64), atol=1e-13)


# ---------------------------------------------------------------------------
# PASS 3 EXHAUSTIVE REGRESSION & DETERMINISTIC PROPERTY SUITE (ALL 24 FINDINGS)
# ---------------------------------------------------------------------------


def test_pass3_all_24_exact_astra_witnesses() -> None:
    """Exact reproduction witnesses for ALL 24 Astra Max Pass 3 findings (5 P0 + 15 P1 + 4 P2)."""
    c_f1 = _make_coupling("F1", hidden_dim=4, double=True)
    c_f3 = _make_coupling("F3", hidden_dim=4, double=True)
    c_f5 = _make_coupling("F5", hidden_dim=4, double=True)

    # 1. P0-B6-3: Future clock on empty grad (0, 4) with live scalar lr=0.5 MUST fail closed;
    #    timed freeze carrying is_timeless_default=True MUST fail closed!
    ks_fut_freeze = V15KillSwitchSignal(ttt_lr_scale=0.0, decision_ts_ns=_TS_2022_01_04)
    with pytest.raises(ValueError, match="FUTURE_KILLSWITCH_LEAK"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.empty((0, 4), dtype=torch.float64),
            killswitch_signal=ks_fut_freeze,
            as_of_ts_ns=_TS_2022_01_03,
        )
    ks_bad_timeless = V15KillSwitchSignal(
        ttt_lr_scale=0.0, decision_ts_ns=_TS_2022_01_03, is_timeless_default=True
    )
    with pytest.raises(ValueError, match="INVALID_TIMELESS_DEFAULT"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(2, 4, dtype=torch.float64),
            killswitch_signal=ks_bad_timeless,
            as_of_ts_ns=_TS_2022_01_03,
        )
    with pytest.raises(ValueError, match="INVALID_TIMELESS_DEFAULT"):
        c_f1.is_ttt_frozen(ks_bad_timeless, as_of_ts_ns=_TS_2022_01_03)

    # 2. P0-B6-4: Prefix (2, 2) rejects 1D (2,) clock in Decision Head; tuple/list grads & rate
    #    tensors reject non-broadcastable 3-element clocks!
    with pytest.raises(ValueError, match="AMBIGUOUS_CLOCK_SHAPE"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 2, 4, dtype=torch.float64),
            as_of_ts_ns=torch.tensor([_TS_2022_01_03, _TS_2022_01_04], dtype=torch.int64),
            fm8_partition_id=17,
        )
    # Explicit (2, 1) and (1, 2) work cleanly on (2, 2) prefix!
    dec_ok_21 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 2, 4, dtype=torch.float64),
        as_of_ts_ns=torch.tensor([[_TS_2022_01_03], [_TS_2022_01_04]], dtype=torch.int64),
        fm8_partition_id=17,
    )
    assert torch.isfinite(dec_ok_21.weights).all()
    ks_ok = V15KillSwitchSignal(ttt_lr_scale=0.5, decision_ts_ns=_TS_2022_01_03)
    ts_3 = torch.tensor([_TS_2022_01_03, _TS_2022_01_03, _TS_2022_01_03], dtype=torch.int64)
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            (torch.ones(4, 4, dtype=torch.float64),),
            killswitch_signal=ks_ok,
            as_of_ts_ns=ts_3,
        )
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.modulate_ttt_write(
            torch.full((4,), 0.5, dtype=torch.float64),
            0.9,
            None,
            killswitch_signal=ks_ok,
            as_of_ts_ns=ts_3,
        )
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.scale_forget_rate(
            torch.full((4,), 0.9, dtype=torch.float64),
            killswitch_signal=ks_ok,
            as_of_ts_ns=ts_3,
        )

    # 3. P0-B6-6: [DBL_MAX, DBL_MAX], eps=1 -> exact DBL_MAX & grad [0.5, 0.5];
    #    (2^60, 2^60 - 128), eps=1e-4 -> exact 1.8014398509481984e16!
    dbl_max = float(torch.finfo(torch.float64).max)
    r_dmax = torch.tensor([dbl_max, dbl_max], dtype=torch.float64, requires_grad=True)
    sh_dmax = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_dmax, 1.0)
    assert float(sh_dmax.item()) == dbl_max
    g_dmax = torch.autograd.grad(sh_dmax, r_dmax)[0]
    assert torch.allclose(g_dmax, torch.tensor([0.5, 0.5], dtype=torch.float64), atol=1e-15)

    r_2p60 = torch.tensor(
        [float(2**60), float(2**60 - 128)], dtype=torch.float64, requires_grad=True
    )
    sh_2p60 = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_2p60, 1e-4)
    expected_sh = (float(2**60) - 64.0) / math.hypot(64.0, 1e-4)
    assert math.isclose(float(sh_2p60.item()), expected_sh, rel_tol=1e-14)
    assert torch.isfinite(torch.autograd.grad(sh_2p60, r_2p60)[0]).all()

    # 4. P0-B6-7: Cap .11 + {17: 5/8, 18: 3/8} declared-universe rounding; 8*1/8 + +-2^-55 locked;
    #    FP32 long-only + cap + box + FP64 score 1e40 (NO inf-inf NaN from STE!)
    ks_11 = V15KillSwitchSignal(gross_exposure_cap=0.11, decision_ts_ns=_TS_2022_01_03)
    sh_58 = {17: 5.0 / 8.0, 18: 3.0 / 8.0}
    d_only17 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([2.0, -2.0], dtype=torch.float64),
        killswitch_signal=ks_11,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=torch.tensor([17, 17], dtype=torch.int64),
        partition_gross_budgets=sh_58,
    )
    d_17_plus_18 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(3, 4, dtype=torch.float64),
        base_scores=torch.tensor([2.0, -2.0, 5.0], dtype=torch.float64),
        killswitch_signal=ks_11,
        as_of_ts_ns=_TS_2022_01_03,
        fm8_partition_id=torch.tensor([17, 17, 18], dtype=torch.int64),
        partition_gross_budgets=sh_58,
    )
    assert torch.equal(d_only17.weights, d_17_plus_18.weights[:2])
    # Exact dyadic Fraction catches 8*1/8 + +-2^-55 = 1 + 2^-54 > 1.0!
    w_dyadic = torch.tensor(
        [0.125, -0.125, 0.125, -0.125, 0.125, -0.125, 0.125, -0.125, 2.0**-55, -(2.0**-55)],
        dtype=torch.float64,
    )
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_GROSS_CAP"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(10, 4, dtype=torch.float64),
            w_prev=w_dyadic,
            tradable_mask=torch.zeros(10, dtype=torch.bool),
            fm8_partition_id=17,
        )
    # FP32 long-only with huge box/cap & FP64 score 1e40 MUST return finite (zero STE inf-inf NaN!)
    c_lo32 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5",
            hidden_dim=4,
            dfl_market_neutral=False,
            dfl_max_weight=1e40,
            dfl_gross_cap=1e40,
            dfl_l1_deadband=0.0,
            dfl_impact_eta=0.0,
        )
    )
    dec_lo32 = c_lo32.compute_end_to_end_decision_head(
        torch.zeros(1, 4, dtype=torch.float32),
        base_scores=torch.tensor([1e40], dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert torch.isfinite(dec_lo32.weights).all()
    assert float(dec_lo32.weights.item()) == float(torch.finfo(torch.float32).max)

    # 5. P0-B6-8 & P1-B6-3: Free z=0, box [-1e16, 1], target 0.2 -> exact 0.2; public primitive
    #    rejects out-of-box locked values; box +-1, z=(1-6*2^-52, -1+6*2^-52) -> grad (0.5, -0.5)!
    w_asym = project_box_neutral_exact_fp64(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([-1e16], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor(0.2, dtype=torch.float64),
    )
    assert math.isclose(float(w_asym.item()), 0.2, rel_tol=0.0, abs_tol=1e-15)
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_BOX_BOUNDS"):
        project_box_neutral_exact_fp64(
            torch.tensor([0.0, 0.0], dtype=torch.float64),
            torch.tensor([-0.2, -0.2], dtype=torch.float64),
            torch.tensor([0.2, 0.2], dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
            locked_mask=torch.tensor([True, True]),
            locked_values=torch.tensor([0.3, -0.3], dtype=torch.float64),
        )
    z_6ulp = torch.tensor(
        [1.0 - 6.0 * (2.0**-52), -1.0 + 6.0 * (2.0**-52)],
        dtype=torch.float64,
        requires_grad=True,
    )
    w_6ulp = project_box_neutral_exact_fp64(
        z_6ulp,
        torch.tensor([-1.0, -1.0], dtype=torch.float64),
        torch.tensor([1.0, 1.0], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    g_6ulp = torch.autograd.grad(w_6ulp[0], z_6ulp)[0]
    assert torch.allclose(g_6ulp, torch.tensor([0.5, -0.5], dtype=torch.float64), atol=1e-14)

    # 6. P0-B6-9: clamp=250, all 19 quantiles=250, p_ruin=1, rec=0, p_abstain=1, conf=0 -> finite!
    dec_abs250 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(1, 4, dtype=torch.float64),
        quantiles_19=torch.full((1, 19), 250.0, dtype=torch.float64),
        p_ruin=torch.tensor([1.0], dtype=torch.float64),
        ruin_recovery_factor=torch.tensor([0.0], dtype=torch.float64),
        p_abstain=torch.tensor([1.0], dtype=torch.float64),
        confidence=torch.tensor([0.0], dtype=torch.float64),
        expm1_log_clamp=250.0,
        fm8_partition_id=17,
    )
    assert torch.isfinite(dec_abs250.scores).all() and torch.isfinite(dec_abs250.weights).all()
    assert dec_abs250.kelly_fraction is not None and float(dec_abs250.kelly_fraction.item()) == 0.0

    # 7. P1-B6-4: (a) B=2^53 v, s=2*2^106 v, lam=1 -> exact v; (b) B=[2^1000 v, u], s=u -> exact VJP
    v4 = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    u4 = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64)
    s_a = (2.0 * float(2**106) * v4).clone().requires_grad_(True)
    b_a = (float(2**53) * v4).unsqueeze(-1).clone().requires_grad_(True)
    r_a = _differentiable_factor_neutralize_fp64(s_a, b_a, ridge_lambda=1.0)
    assert torch.allclose(r_a, v4, rtol=1e-13, atol=1e-15)
    gs_a, gb_a = torch.autograd.grad((r_a * v4).sum(), (s_a, b_a))
    assert torch.allclose(gs_a, (1.0 / (2.0 * float(2**106) + 1.0)) * v4, rtol=1e-12)
    assert torch.isfinite(gb_a).all()

    s_b = u4.clone().requires_grad_(True)
    b_b = torch.stack([math.ldexp(1.0, 1000) * v4, u4], dim=-1).clone().requires_grad_(True)
    r_b = _differentiable_factor_neutralize_fp64(s_b, b_b, ridge_lambda=1e-4)
    exp_rb = (1e-4 / (2.0 + 1e-4)) * u4
    assert torch.allclose(r_b, exp_rb, rtol=1e-13, atol=1e-15)
    gs_b, gb_b = torch.autograd.grad((r_b * u4).sum(), (s_b, b_b))
    assert torch.allclose(gs_b, exp_rb, rtol=1e-12, atol=1e-15)
    exp_gb_b = torch.stack([torch.zeros_like(u4), -2.0 * (2.0 / (2.0 + 1e-4)) * exp_rb], dim=-1)
    assert torch.allclose(gb_b, exp_gb_b, rtol=1e-12, atol=1e-15)

    # 8. P1-B6-5: 7x -1e308 + 1x +1e308 (p=1/8, tau=1 -> 1e308); singleton 0 (p=0.5, tau=1e307 ->
    #    2*tau*log(2), grad 1); softplus x/tau=-750 with upstream 1e100 -> 1.901685e-226!
    l_8 = torch.tensor([-1e308] * 7 + [1e308], dtype=torch.float64, requires_grad=True)
    cv_8 = envelope_smooth_cvar_fp64(l_8, p_tail=0.125, tau=1.0)
    assert math.isclose(float(cv_8.item()), 1e308, rel_tol=1e-13)
    assert torch.isfinite(torch.autograd.grad(cv_8, l_8)[0]).all()

    l_s0 = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    cv_s0 = envelope_smooth_cvar_fp64(l_s0, p_tail=0.5, tau=1e307)
    assert math.isclose(float(cv_s0.item()), 2.0 * 1e307 * math.log(2.0), rel_tol=1e-14)
    assert math.isclose(float(torch.autograd.grad(cv_s0, l_s0)[0].item()), 1.0, abs_tol=1e-14)

    x_sp = torch.tensor([-750.0], dtype=torch.float64, requires_grad=True)
    y_sp = _overflow_safe_softplus_tau_fp64(x_sp, 1.0)
    g_sp = torch.autograd.grad(y_sp, x_sp, grad_outputs=torch.tensor([1e100], dtype=torch.float64))[
        0
    ]
    assert math.isclose(float(g_sp.item()), math.exp(math.log(1e100) - 750.0), rel_tol=1e-12)

    # 9. P1-B6-6: z=1, w_prev=2^54, c=1, eta=0, eps=1e-4 -> exact 2.0 & dw/dz == 1.0!
    z_p6 = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    wp_p6 = torch.tensor([float(2**54)], dtype=torch.float64)
    w_p6 = smooth_prox_l1_impact32_fp64(z_p6, wp_p6, c_l1=1.0, eta_impact=0.0, eps_abs=1e-4)
    assert math.isclose(float(w_p6.item()), 2.0, abs_tol=1e-14)
    assert math.isclose(float(torch.autograd.grad(w_p6.sum(), z_p6)[0].item()), 1.0, abs_tol=1e-12)

    # 10. P1-B6-7: h=(1,0), d=(1,0) -> d(out_2)/d(d_2)==1; h=(2^-200,0), d=(2^1000,2^-200) -> 45d
    h_rad = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d_rad = torch.tensor([[1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    y_rad = scale_invariant_sphere_retract_fp64(h_rad, d_rad)
    gh_rad, gd_rad = torch.autograd.grad(y_rad[0, 1], (h_rad, d_rad))
    assert math.isclose(float(gd_rad[0, 1].item()), 1.0, abs_tol=1e-14)
    assert math.isclose(float(gh_rad[0, 1].item()), 0.0, abs_tol=1e-14)
    t_small = math.ldexp(1.0, -200)
    y_rot45 = scale_invariant_sphere_retract_fp64(
        torch.tensor([[t_small, 0.0]], dtype=torch.float64),
        torch.tensor([[math.ldexp(1.0, 1000), t_small]], dtype=torch.float64),
    )
    exp_45 = t_small / math.sqrt(2.0)
    assert torch.allclose(
        y_rot45, torch.tensor([[exp_45, exp_45]], dtype=torch.float64), rtol=1e-13
    )

    # 11. P1-B6-8: MIRAS g=(1e200, 0), delta=1e-120 -> representable transverse VJP ~1e-320!
    g_m8 = torch.tensor([1e200, 0.0], dtype=torch.float64, requires_grad=True)
    y_m8 = miras_yaad_clip_tensor_fp64(g_m8, delta=1e-120)
    gg_m8 = torch.autograd.grad(y_m8[1], g_m8)[0]
    assert torch.isfinite(gg_m8).all()
    assert math.isclose(float(gg_m8[1].item()), 1e-320, rel_tol=1e-3)

    # 12. P1-B6-9: RMSNorm x=1e200, w=1e300, eps=1, upstream g=1e10 -> exact 1e-290!
    x_r9 = torch.tensor([1e200], dtype=torch.float64, requires_grad=True)
    y_r9 = fp64_safe_rmsnorm(x_r9, torch.tensor([1e300], dtype=torch.float64), eps=1.0)
    gx_r9 = torch.autograd.grad(y_r9, x_r9, grad_outputs=torch.tensor([1e10], dtype=torch.float64))[
        0
    ]
    assert math.isclose(float(gx_r9.item()), 1e-290, rel_tol=1e-12)

    # 13. P1-B6-11: SIMBAL scale-safe R=1e154*I_4 -> finite ~1e308!
    c_sim = _make_coupling("F3", hidden_dim=4, double=True)
    with torch.no_grad():
        c_sim.router_regime_hidden.weight.copy_(1e154 * torch.eye(4, dtype=torch.float64))
    _, sim_huge = c_sim.compute_moe_orthogonality_losses_fp64()
    assert torch.isfinite(sim_huge) and math.isclose(float(sim_huge.item()), 1e308, rel_tol=1e-12)

    # 14. P1-B6-12: Sub-tolerance 5e-10 bias corruption on uniform history MUST be rejected!
    c_m12 = _make_coupling("F3", hidden_dim=4, double=True)
    c_m12.record_moe_partition_load(
        fm8_partition_id=17,
        as_of_ts_ns=_TS_2022_01_03,
        observed_load_frac=torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64),
    )
    bad_5e10 = copy.deepcopy(c_m12.get_extra_state())
    bad_5e10["moe_partition_history"][17][0]["bias"] = [0.0, 0.0, 5e-10, 5e-10]
    with pytest.raises(ValueError, match="CORRUPTED_MOE_BIAS_RECURRENCE"):
        c_m12.set_extra_state(bad_5e10)

    # 15. P1-B6-13: Four unit errors + beta=1e308 -> exact aux_loss == 0.5 & finite grad!
    h_j13 = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        c_f3.jepa_aux_tail_head.bias.zero_()
    out_j13 = c_f3.compute_jepa_aux_physics_heads(
        h_j13,
        targets={"tail_shape_state": torch.ones(1, 4, dtype=torch.float64)},
        fm8_partition_id=17,
        huber_beta=1e308,
    )
    assert math.isclose(float(out_j13["aux_loss"].item()), 0.5, rel_tol=1e-14)
    assert torch.isfinite(torch.autograd.grad(out_j13["aux_loss"], h_j13)[0]).all()

    # 16. P2-B6-6 [P1]: (2, 0, D) zero-asset P&L is exact 0.0 (not empty!); detached (0, 2, D)
    #     has live parameter grad path!
    dec_20 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 0, 4, dtype=torch.float64),
        realized_returns=torch.zeros(2, 0, dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert dec_20.net_returns is not None
    assert torch.equal(dec_20.net_returns, torch.zeros(2, dtype=torch.float64))
    dec_02_det = c_f5.compute_end_to_end_decision_head(
        torch.zeros(0, 2, 4, dtype=torch.float64), fm8_partition_id=17
    )
    dec_02_det.total_loss.backward()
    assert c_f5.decision_score_w_out.weight.grad is not None

    # 17. P1-B6-19: FP32 h + locked (+0.125, -0.125) + FP64 returns (+1e40, -1e40) -> FP64 2.5e39!
    c32_f5 = _make_coupling("F5", hidden_dim=4, double=False)
    dec_p19 = c32_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float32),
        w_prev=torch.tensor([0.125, -0.125], dtype=torch.float32),
        tradable_mask=torch.tensor([False, False]),
        realized_returns=torch.tensor([1e40, -1e40], dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert dec_p19.net_returns is not None and dec_p19.net_returns.dtype == torch.float64
    assert math.isclose(float(dec_p19.net_returns.item()), 2.5e39, rel_tol=1e-13)

    # 18. P1-B6-20: Smooth turnover u=1e-13, eps=1e-4 -> exact 5e-23; eps=1e210 zero trade -> 0.0!
    c_t20 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5",
            hidden_dim=4,
            dfl_l1_deadband=0.0,
            dfl_impact_eta=0.0,
            dfl_smooth_eps=1e-4,
        )
    ).double()
    dec_t20 = c_t20.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([1e-13, -1e-13], dtype=torch.float64),
        w_prev=torch.zeros(2, dtype=torch.float64),
        realized_returns=torch.zeros(2, dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert dec_t20.mean_turnover is not None
    # Two trades of +-1e-13 each contribute 5e-23 -> portfolio sum = 1e-22!
    assert math.isclose(float(dec_t20.mean_turnover.item()), 1e-22, rel_tol=1e-10)
    c_e210 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F5", hidden_dim=4, dfl_smooth_eps=1e210)
    ).double()
    dec_e210 = c_e210.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        w_prev=torch.zeros(2, dtype=torch.float64),
        tradable_mask=torch.tensor([False, False]),
        realized_returns=torch.zeros(2, dtype=torch.float64),
        fm8_partition_id=17,
    )
    assert dec_e210.mean_turnover is not None and float(dec_e210.mean_turnover.item()) == 0.0
    assert torch.isfinite(dec_e210.total_loss)

    # 19. P1-B6-2 [P2]: Both mixed-dtype directions preserve caller's base_scores.dtype!
    bs_32 = torch.tensor([0.5, -0.5], dtype=torch.float32)
    dec_64_32 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64), base_scores=bs_32, fm8_partition_id=17
    )
    assert dec_64_32.scores.dtype == torch.float32 and torch.equal(dec_64_32.scores, bs_32)

    # 20. P2-B6-8 + P1-B6-7B (#1934): 100% pure IEEE FP32 nn.Parameters (incl. decision_log_gamma);
    #     dfl_spectral_gamma=1e38 constructs finite FP32, while >1e38 fails closed instead of inf!
    c_g38 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F5", hidden_dim=4, dfl_spectral_gamma=1e38)
    )
    assert c_g38.decision_log_gamma.dtype == torch.float32
    assert all(p.dtype == torch.float32 for p in c_g38.parameters())
    assert torch.isfinite(c_g38.decision_log_gamma).all()
    assert math.isclose(float(c_g38.decision_log_gamma.item()), 1e38, rel_tol=1e-6)
    with pytest.raises(ValueError, match="dfl_spectral_gamma must be <= 1e38"):
        V15DeepCouplingConfig(family_id="F5", hidden_dim=4, dfl_spectral_gamma=1e40)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    shift_pow=st.sampled_from([20, 40, 60]),
    delta_step=st.sampled_from([1.0, 16.0, 128.0]),
    eps_v=st.sampled_from([1e-6, 1e-4, 1.0]),
)
def test_pass3_property_anchor_centered_sharpe_and_asymmetric_kkt(
    shift_pow: int,
    delta_step: float,
    eps_v: float,
) -> None:
    """Bug-to-property (P0-B6-6 & P0-B6-8): anchor-centered Sharpe & huge-asymmetric-box KKT."""
    base = float(2**shift_pow)
    step = delta_step * max(1.0, math.ldexp(1.0, shift_pow - 52))
    r_pair = torch.tensor([base, base - step], dtype=torch.float64, requires_grad=True)
    sh = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_pair, eps_v)
    mu_ref = base - 0.5 * step
    den_ref = math.hypot(0.5 * step, eps_v)
    assert math.isclose(float(sh.item()), mu_ref / den_ref, rel_tol=1e-12)
    assert torch.isfinite(torch.autograd.grad(sh, r_pair)[0]).all()

    big_lo = -float(10.0 ** (shift_pow // 4))
    w_k = project_box_neutral_exact_fp64(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([big_lo], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor(0.2, dtype=torch.float64),
    )
    assert math.isclose(float(w_k.item()), 0.2, abs_tol=1e-14)


# ===========================================================================
# PASS 4 (20/20 CLOSURE): EXACT LIVE REPROS, FP64 GRADCHECKS & PROPERTIES
# ===========================================================================


def test_pass4_all_20_exact_live_repros_and_gradchecks() -> None:
    """Exact verification for ALL 20 Pass 4 findings (4 P0 + 10 P1 + 6 P2) + new gradchecks."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        _differentiable_factor_neutralize_fp64,
        _MirasYaadClipFn,
        _ScaleSafeSharpeFn,
        _ScaleSafeSimbalLossFn,
        _SmoothTurnoverImpactCostsFn,
        coerce_killswitch_signal,
    )

    c_f1 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F1", hidden_dim=4, data_mode=DataMode.MODE_A_PRE2024)
    ).double()
    c_f3 = _make_coupling("F3", hidden_dim=4, double=True)
    c_f5 = _make_coupling("F5", hidden_dim=4, double=True)

    # 1. P0-B6-3: Mode A seal enforced on ks.enabled=False (all 4 TTT hooks + coerce) AND
    #    active F1.forward(); ks=None rejects empty clock; timeless_identity() enforces clock
    #    shape AND preserves leveraged dfl_gross_cap=2.0 on both live & empty batches!
    ks_off = V15KillSwitchSignal(enabled=False)
    for call_seal in (
        lambda: c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(2, 4, dtype=torch.float64),
            killswitch_signal=ks_off,
            as_of_ts_ns=SEAL_CUTOFF_TS_NS,
        ),
        lambda: c_f1.scale_forget_rate(
            0.9, killswitch_signal=ks_off, as_of_ts_ns=SEAL_CUTOFF_TS_NS
        ),
        lambda: c_f1.scale_retention_decay(
            0.9, killswitch_signal=ks_off, as_of_ts_ns=SEAL_CUTOFF_TS_NS
        ),
        lambda: c_f1.is_ttt_frozen(ks_off, as_of_ts_ns=SEAL_CUTOFF_TS_NS),
        lambda: coerce_killswitch_signal(
            ks_off, data_mode=DataMode.MODE_A_PRE2024, caller_as_of_ts_ns=SEAL_CUTOFF_TS_NS
        ),
        lambda: coerce_killswitch_signal(
            None, data_mode=DataMode.MODE_A_PRE2024, caller_as_of_ts_ns=SEAL_CUTOFF_TS_NS
        ),
        lambda: c_f1(
            torch.randn(2, 4, dtype=torch.float64),
            context=V15CouplingContext(
                e_law=torch.randn(2, 8, dtype=torch.float64), as_of_ts_ns=SEAL_CUTOFF_TS_NS
            ),
        ),
    ):
        with pytest.raises(SealViolationError):
            call_seal()

    with pytest.raises(ValueError, match="EMPTY_CALLER_CLOCK"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(2, 4, dtype=torch.float64),
            killswitch_signal=None,
            as_of_ts_ns=torch.empty((0,), dtype=torch.int64),
        )
    ts3 = torch.tensor([_TS_2022_01_03] * 3, dtype=torch.int64)
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(4, 4, dtype=torch.float64),
            killswitch_signal=V15KillSwitchSignal.timeless_identity(),
            as_of_ts_ns=ts3,
        )
    c_lev = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(family_id="F5", hidden_dim=4, dfl_gross_cap=2.0, dfl_max_weight=1.0)
    ).double()
    d_lev = c_lev.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([5.0, -5.0], dtype=torch.float64),
        killswitch_signal=V15KillSwitchSignal.timeless_identity(),
        fm8_partition_id=17,
    )
    assert float(d_lev.effective_gross_cap.item()) == 2.0
    assert torch.allclose(d_lev.weights, torch.tensor([1.0, -1.0], dtype=torch.float64), atol=1e-14)
    d_lev_emp = c_lev.compute_end_to_end_decision_head(
        torch.zeros(2, 0, 4, dtype=torch.float64),
        killswitch_signal=V15KillSwitchSignal.timeless_identity(),
        fm8_partition_id=17,
    )
    assert torch.equal(d_lev_emp.effective_gross_cap, torch.full((2,), 2.0, dtype=torch.float64))

    # 2. P0-B6-4: scale_retention_decay & 1D/scalar TTT writes enforce clock-axis contract!
    ks_ok = V15KillSwitchSignal(ttt_lr_scale=0.5, decision_ts_ns=_TS_2022_01_03)
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.scale_retention_decay(
            torch.full((4,), 0.9, dtype=torch.float64),
            killswitch_signal=ks_ok,
            as_of_ts_ns=ts3,
        )
    with pytest.raises(ValueError, match="AMBIGUOUS_CLOCK_SHAPE"):
        c_f1.scale_retention_decay(
            torch.full((2, 2), 0.9, dtype=torch.float64),
            killswitch_signal=ks_ok,
            as_of_ts_ns=torch.tensor([_TS_2022_01_03, _TS_2022_01_03 + 1], dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.scale_retention_decay(0.9, killswitch_signal=ks_ok, as_of_ts_ns=ts3)
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.scale_forget_rate(0.9, killswitch_signal=ks_ok, as_of_ts_ns=ts3)
    with pytest.raises(ValueError, match="incompatible with token prefix"):
        c_f1.modulate_ttt_write(
            0.5,
            0.9,
            torch.ones(4, dtype=torch.float64),
            killswitch_signal=ks_ok,
            as_of_ts_ns=ts3,
        )

    # 3. P0-B6-8: Unit box [0, 1] at v=1e-25 & v=1e-317 (live [0.5, -0.5] grad!) + asymmetric
    #    boxes lo=-1e25..-1e300 -> exact 0.2!
    v_a = 1e-25
    z_a = torch.tensor([v_a, v_a], dtype=torch.float64, requires_grad=True)
    w_a = project_box_neutral_exact_fp64(
        z_a,
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.tensor(2.0 * v_a, dtype=torch.float64),
    )
    assert math.isclose(float(w_a[0].item()), v_a, rel_tol=1e-14)
    assert torch.autograd.grad(w_a[0], z_a)[0].tolist() == [0.5, -0.5]

    v_b = 1e-317
    z_b = torch.tensor([v_b, v_b], dtype=torch.float64, requires_grad=True)
    w_b = project_box_neutral_exact_fp64(
        z_b,
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.tensor(2.0 * v_b, dtype=torch.float64),
    )
    assert float(w_b[0].item()) == v_b and float(w_b[1].item()) == v_b
    assert torch.autograd.grad(w_b[0], z_b)[0].tolist() == [0.5, -0.5]

    for exp in (25, 100, 300):
        w_asym = project_box_neutral_exact_fp64(
            torch.tensor([0.0], dtype=torch.float64),
            torch.tensor([-(10.0**exp)], dtype=torch.float64),
            torch.tensor([1.0], dtype=torch.float64),
            torch.tensor(0.2, dtype=torch.float64),
        )
        assert math.isclose(float(w_asym.item()), 0.2, abs_tol=1e-15)

    # 4. P0-B6-9: Ordinary clamp=10 Step 0 & Step 1 backward on q=0, p_ruin=1+p_abstain=1,
    #    p_ruin=1+p_abstain=0, AND extreme clamp=250/300 -> ZERO NaN gradients!
    for w_fill in (0.0, 0.1):
        with torch.no_grad():
            c_f5.decision_q19_w_out.weight.fill_(w_fill)
        q0 = torch.zeros(2, 19, dtype=torch.float64, requires_grad=True)
        pr0 = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        rec0 = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        d_q0 = c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
            quantiles_19=q0,
            p_ruin=pr0,
            ruin_recovery_factor=rec0,
            realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
            fm8_partition_id=17,
        )
        gq0, gpr0, grec0 = torch.autograd.grad(d_q0.total_loss, (q0, pr0, rec0))
        assert (
            torch.isfinite(gq0).all() and torch.isfinite(gpr0).all() and torch.isfinite(grec0).all()
        )
        if w_fill == 0.0:
            assert float(gq0.abs().max().item()) == 0.0
            assert float(gpr0.abs().max().item()) == 0.0
            assert float(grec0.abs().max().item()) == 0.0

        q_r1 = (
            torch.linspace(-0.1, 0.1, 19, dtype=torch.float64)
            .unsqueeze(0)
            .expand(2, 19)
            .clone()
            .requires_grad_(True)
        )
        pr_r1 = torch.ones(2, dtype=torch.float64, requires_grad=True)
        rec_r1 = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        for p_abs_v in (1.0, 0.0):
            d_r1 = c_f5.compute_end_to_end_decision_head(
                torch.zeros(2, 4, dtype=torch.float64),
                base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
                quantiles_19=q_r1,
                p_ruin=pr_r1,
                ruin_recovery_factor=rec_r1,
                p_abstain=torch.full((2,), p_abs_v, dtype=torch.float64),
                realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
                fm8_partition_id=17,
            )
            gqr, gprr, grecr = torch.autograd.grad(d_r1.total_loss, (q_r1, pr_r1, rec_r1))
            assert (
                torch.isfinite(gqr).all()
                and torch.isfinite(gprr).all()
                and torch.isfinite(grecr).all()
            )
            if p_abs_v == 1.0:
                assert float(gqr.abs().max().item()) == 0.0
                assert float(gprr.abs().max().item()) == 0.0
                assert float(grecr.abs().max().item()) == 0.0

    # Extreme clamp=300, tiny ruin/survivor mass -> finite backward (no z_norm^3 overflow!)
    with torch.no_grad():
        c_f5.decision_q19_w_out.weight.fill_(0.1)
    q300 = torch.tensor([[0.0] * 18 + [300.0], [0.0] * 19], dtype=torch.float64, requires_grad=True)
    pr300 = torch.tensor([1e-250, 1.0 - 1e-16], dtype=torch.float64, requires_grad=True)
    d300 = c_f5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
        quantiles_19=q300,
        p_ruin=pr300,
        expm1_log_clamp=300.0,
        realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
        fm8_partition_id=17,
    )
    gq300, gpr300 = torch.autograd.grad(d300.total_loss, (q300, pr300))
    assert torch.isfinite(gq300).all() and torch.isfinite(gpr300).all()
    c_f5.reset_single_zero()

    # 5. P1-B6-11: SIMBAL scaled backward at s=1e100, 1e101, 1e154 + FP64 gradcheck!
    for s_val in (1e100, 1e101, 1e154):
        c_sim = _make_coupling("F3", hidden_dim=4, double=True)
        with torch.no_grad():
            c_sim.router_regime_hidden.weight.copy_(s_val * torch.eye(4, dtype=torch.float64))
        _, sim_l = c_sim.compute_moe_orthogonality_losses_fp64()
        g_sim = torch.autograd.grad(sim_l, c_sim.router_regime_hidden.weight)[0]
        assert torch.isfinite(g_sim).all()
        assert math.isclose(float(g_sim[0, 0].item()), 0.5 * s_val, rel_tol=1e-12)
        assert float(g_sim[0, 1].item()) == 0.0
    r_gc = torch.tensor(
        [
            [0.7, -0.2, 0.4, 0.1],
            [-0.3, 0.8, 0.2, -0.5],
            [0.1, 0.3, -0.9, 0.2],
            [0.5, 0.1, 0.2, 0.7],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(lambda r: _ScaleSafeSimbalLossFn.apply(r, 1e-4), (r_gc,))

    # 6. P1-B6-4: DD ridge disjoint-support B=[2^100 v, 2^100 v + u] + mean overflow at 1e308!
    v_r = torch.tensor([1.0, -1.0, 0.0, 0.0], dtype=torch.float64)
    u_r = torch.tensor([0.0, 0.0, 1.0, -1.0], dtype=torch.float64, requires_grad=True)
    b_dis = torch.stack([float(2**100) * v_r, float(2**100) * v_r + u_r.detach()], dim=-1).clone()
    b_dis.requires_grad_(True)
    r_dis = _differentiable_factor_neutralize_fp64(u_r, b_dis, ridge_lambda=1e-4)
    expected_u = (1e-4 / (1.0 + 1e-4)) * u_r.detach()
    assert torch.allclose(r_dis, expected_u, rtol=1e-11, atol=1e-15)
    gs_dis, gb_dis = torch.autograd.grad((r_dis * r_dis).sum(), (u_r, b_dis))
    assert torch.isfinite(gs_dis).all() and torch.isfinite(gb_dis).all()

    s308 = torch.tensor([1e308, 1e308, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    b1_308 = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.float64, requires_grad=True)
    r308 = _differentiable_factor_neutralize_fp64(s308, b1_308, ridge_lambda=1.0)
    expected_308 = torch.tensor([0.5e308, 0.5e308, -0.5e308, -0.5e308], dtype=torch.float64)
    assert torch.allclose(r308, expected_308, rtol=1e-14)
    gs308, gb308 = torch.autograd.grad(
        r308,
        (s308, b1_308),
        grad_outputs=torch.tensor([1e308, 1e308, 0.0, 0.0], dtype=torch.float64),
    )
    assert torch.isfinite(gs308).all() and torch.isfinite(gb308).all()
    b0_308 = torch.empty((4, 0), dtype=torch.float64)
    r308_k0 = _differentiable_factor_neutralize_fp64(s308, b0_308, ridge_lambda=1.0)
    assert torch.allclose(r308_k0, expected_308, rtol=1e-14)

    # 7. P1-B6-5: Subnormal tau=2^-1074 / 2^-1073 with max|l|>1e200 & singleton [-1.5e308]
    for tau_sub in (math.ldexp(1.0, -1074), math.ldexp(1.0, -1073)):
        x_mix = torch.tensor(
            [[0.0, 1e308], [1e308, 1e308], [-1e308, 1e308], [0.0, 1.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        cv_mix = envelope_smooth_cvar_fp64(x_mix, p_tail=0.5, tau=tau_sub)
        assert torch.allclose(
            cv_mix, torch.tensor([1e308, 1e308, 1e308, 1.0], dtype=torch.float64), rtol=1e-14
        )
        g_mix = torch.autograd.grad(cv_mix.sum(), x_mix)[0]
        assert torch.allclose(
            g_mix,
            torch.tensor([[0.0, 1.0], [0.5, 0.5], [0.0, 1.0], [0.0, 1.0]], dtype=torch.float64),
            atol=1e-14,
        )
    x_s1 = torch.tensor([-1.5e308], dtype=torch.float64, requires_grad=True)
    cv_s1 = envelope_smooth_cvar_fp64(x_s1, p_tail=0.1, tau=1e308)
    ent_01 = -math.log(0.1) - 9.0 * math.log(0.9)
    expected_s1 = (-1.5 + ent_01) * 1e308
    assert math.isclose(float(cv_s1.item()), expected_s1, rel_tol=1e-13)
    assert float(torch.autograd.grad(cv_s1, x_s1)[0].item()) == 1.0

    # 8. P1-B6-6: z=1e308, w_prev=-1e308 AND c_l1=1e308, eps=1e-4 exact convergence & VJP!
    z_ov = torch.tensor([1e308], dtype=torch.float64, requires_grad=True)
    wp_ov = torch.tensor([-1e308], dtype=torch.float64, requires_grad=True)
    for c_v, e_v in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)):
        w_ov = smooth_prox_l1_impact32_fp64(z_ov, wp_ov, c_l1=c_v, eta_impact=e_v)
        assert torch.isfinite(w_ov).all()
        gz_ov, gwp_ov = torch.autograd.grad(w_ov, (z_ov, wp_ov))
        assert torch.isfinite(gz_ov).all() and torch.isfinite(gwp_ov).all()
        if c_v == 0.0 and e_v == 0.0:
            assert float(w_ov.item()) == 1e308
            assert float(gz_ov.item()) == 1.0 and float(gwp_ov.item()) == 0.0
    z_hc = torch.tensor([1e300], dtype=torch.float64, requires_grad=True)
    w_hc = smooth_prox_l1_impact32_fp64(
        z_hc, torch.tensor([0.0], dtype=torch.float64), c_l1=1e308, eta_impact=0.0, eps_abs=1e-4
    )
    g_hc = float(torch.autograd.grad(w_hc, z_hc)[0].item())
    assert math.isclose(float(w_hc.item()), 1e-12, rel_tol=1e-12)
    assert math.isclose(g_hc, 1e-312, rel_tol=1e-6)
    z_pg = torch.tensor([0.4, -0.7], dtype=torch.float64, requires_grad=True)
    wp_pg = torch.tensor([-0.1, 0.2], dtype=torch.float64, requires_grad=True)
    c_pg = torch.tensor([0.05, 0.12], dtype=torch.float64, requires_grad=True)
    e_pg = torch.tensor([0.03, 0.08], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda zz, ww, cc, ee: smooth_prox_l1_impact32_fp64(
            zz, ww, c_l1=cc, eta_impact=ee, eps_abs=1e-3
        ),
        (z_pg, wp_pg, c_pg, e_pg),
    )

    # 9. P1-B6-7: Sphere retraction backward cancels r_h analytically in BOTH term_t & term_pw!
    h_sp = torch.tensor([[1e-200, 0.0]], dtype=torch.float64, requires_grad=True)
    d_sp = torch.tensor([[0.0, 1e200]], dtype=torch.float64, requires_grad=True)
    y_sp = scale_invariant_sphere_retract_fp64(h_sp, d_sp)
    gh_sp, gd_sp = torch.autograd.grad(y_sp[0, 0], (h_sp, d_sp))
    assert float(gh_sp[0, 1].item()) == -1.0 and torch.isfinite(gd_sp).all()
    h_sp3 = torch.tensor([[1e-200, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    d_sp3 = torch.tensor([[1e200, 1e200, 0.0]], dtype=torch.float64, requires_grad=True)
    y_sp3 = scale_invariant_sphere_retract_fp64(h_sp3, d_sp3)
    gh_sp3 = torch.autograd.grad(y_sp3[0, 2], h_sp3)[0]
    assert float(gh_sp3[0, 2].item()) == -1.0

    # 10. P1-B6-8: MIRAS-Yaad subnormal adjoints [2^-1074, 1e308] + FP64 gradcheck!
    for v_sub in (1e-315, math.ldexp(1.0, -1074)):
        g_m = torch.tensor([v_sub, 0.0], dtype=torch.float64, requires_grad=True)
        d_m = torch.tensor(v_sub, dtype=torch.float64, requires_grad=True)
        y_m = miras_yaad_clip_tensor_fp64(g_m, delta=d_m)
        gg_m, gd_m = torch.autograd.grad(y_m[0], (g_m, d_m))
        inv_2s2 = 1.0 / (2.0 * math.sqrt(2.0))
        assert math.isclose(float(gg_m[0].item()), inv_2s2, rel_tol=1e-12)
        assert math.isclose(float(gd_m.item()), inv_2s2, rel_tol=1e-12)
    g_ext = torch.tensor([1e200, 0.0], dtype=torch.float64, requires_grad=True)
    d_ext = torch.tensor(1e-120, dtype=torch.float64, requires_grad=True)
    y_ext = miras_yaad_clip_tensor_fp64(g_ext, delta=d_ext)
    gg_ext = torch.autograd.grad(y_ext[1], g_ext)[0]
    assert math.isclose(float(gg_ext[1].item()), 1e-320, rel_tol=1e-3)
    g_gc = torch.tensor(
        [[0.6, -1.2, 0.3], [-0.4, 0.5, 0.9]], dtype=torch.float64, requires_grad=True
    )
    d_gc = torch.tensor([[0.8], [1.3]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda gg, dd: _MirasYaadClipFn.apply(gg, dd), (g_gc, d_gc))

    # 11. P1-B6-9: RMSNorm mixed-scale g*w AND d_dim * eps overflow at eps=1e308!
    x_rm = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    y_rm = fp64_safe_rmsnorm(x_rm, torch.tensor([1e300, 1e-300], dtype=torch.float64), eps=1.0)
    gx_rm = torch.autograd.grad(
        y_rm, x_rm, grad_outputs=torch.tensor([1e-300, 1e300], dtype=torch.float64)
    )[0]
    assert math.isclose(float(gx_rm[0].item()), 0.305441419328485, rel_tol=1e-12)
    assert math.isclose(float(gx_rm[1].item()), 0.07636035483212122, rel_tol=1e-12)
    x_re = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float64, requires_grad=True)
    y_re = fp64_safe_rmsnorm(x_re, torch.ones(4, dtype=torch.float64), eps=1e308)
    gx_re = torch.autograd.grad(y_re.sum(), x_re)[0]
    assert all(math.isclose(val, 1e-154, rel_tol=1e-12) for val in gx_re.tolist())

    # 12. P1-B6-20: Smooth turnover/3/2-impact at dfl_smooth_eps=2^-1074 + FP64 gradcheck!
    c_sub = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5",
            hidden_dim=4,
            dfl_max_weight=5.0,
            dfl_gross_cap=10.0,
            dfl_l1_deadband=0.0,
            dfl_impact_eta=0.0,
            dfl_smooth_eps=math.ldexp(1.0, -1074),
        )
    ).double()
    bs_sub = torch.tensor([2.5, -2.5], dtype=torch.float64, requires_grad=True)
    d_sub = c_sub.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=bs_sub,
        w_prev=torch.zeros(2, dtype=torch.float64),
        realized_returns=torch.tensor([0.01, -0.01], dtype=torch.float64),
        fm8_partition_id=17,
    )
    g_sub = torch.autograd.grad(d_sub.total_loss, bs_sub)[0]
    assert torch.isfinite(g_sub).all()
    assert math.isclose(float(g_sub[0].item()), 23.68659152692706, rel_tol=1e-10)
    u_gc = torch.tensor([-0.4, 0.0, 0.25, 1.3], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda uu: sum(x.sum() for x in _SmoothTurnoverImpactCostsFn.apply(uu, 1e-3)), (u_gc,)
    )

    # 13. P1-B6-21: Public project_box_neutral_exact_fp64 certifies returned FP32 box bounds!
    w_f32 = project_box_neutral_exact_fp64(
        torch.tensor([2.0, -2.0], dtype=torch.float32),
        torch.tensor([-0.2, -0.2], dtype=torch.float64),
        torch.tensor([0.2, 0.2], dtype=torch.float64),
        torch.tensor(0.0, dtype=torch.float64),
    )
    assert w_f32.dtype == torch.float32
    assert float(w_f32.double().abs().max().item()) <= 0.2
    with pytest.raises(ValueError, match="INFEASIBLE_LOCKED_BOX_BOUNDS"):
        project_box_neutral_exact_fp64(
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            torch.tensor([-0.15, -0.15], dtype=torch.float64),
            torch.tensor([0.15, 0.15], dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
            locked_mask=torch.tensor([True, True]),
            locked_values=torch.tensor([0.15, -0.15], dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="KKT_BOX_CERT_FAILED"):
        project_box_neutral_exact_fp64(
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            torch.tensor([0.15, -0.15], dtype=torch.float64),
            torch.tensor([0.15, -0.15], dtype=torch.float64),
            torch.tensor(0.0, dtype=torch.float64),
        )

    # 14. P1-B6-22: Atomic load_state_dict (direct AND nested parent) -> 0 mutated params!
    c_f3.record_moe_partition_load(
        fm8_partition_id=17, as_of_ts_ns=_TS_2022_01_03, observed_load_frac=[0.25] * 4
    )
    before_p = {k: v.detach().clone() for k, v in c_f3.named_parameters()}
    sd_bad = copy.deepcopy(c_f3.state_dict())
    for k in before_p:
        sd_bad[k] = torch.full_like(before_p[k], 77.0)
    sd_bad["_extra_state"]["moe_partition_history"][17][0]["bias"] = [0.0, 0.0, 5e-10, 5e-10]
    with pytest.raises(ValueError, match="CORRUPTED_MOE_BIAS_RECURRENCE"):
        c_f3.load_state_dict(sd_bad, strict=True)
    assert (
        sum(1 for k, v in c_f3.named_parameters() if not torch.equal(v.detach(), before_p[k])) == 0
    )
    parent_m = torch.nn.Module()
    parent_m.coup = c_f3
    sd_parent = copy.deepcopy(parent_m.state_dict())
    for k in before_p:
        sd_parent[f"coup.{k}"] = torch.full_like(before_p[k], 99.0)
    sd_parent["coup._extra_state"]["moe_partition_history"][17][0]["bias"] = [
        0.0,
        0.0,
        5e-10,
        5e-10,
    ]
    with pytest.raises(ValueError, match="CORRUPTED_MOE_BIAS_RECURRENCE"):
        parent_m.load_state_dict(sd_parent, strict=True)
    assert (
        sum(1 for k, v in c_f3.named_parameters() if not torch.equal(v.detach(), before_p[k])) == 0
    )

    # 15. P2-B6-11: Sharpe constant-series backward at [1e308]*4, eps=1e308 + gradcheck!
    r_sh = torch.full((4,), 1e308, dtype=torch.float64, requires_grad=True)
    sh_c = V15IntraFamilyCoupling._scale_safe_sharpe_fp64(r_sh, 1e308)
    g_sh = torch.autograd.grad(sh_c, r_sh)[0]
    assert all(math.isclose(val, 2.5e-309, rel_tol=1e-12) for val in g_sh.tolist())
    r_gc = torch.tensor([0.05, -0.02, 0.08, 0.01], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda rr: _ScaleSafeSharpeFn.apply(rr, 1e-3), (r_gc,))

    # 16. P2-B6-12: JEPA aux loss pre-divides channels -> finite 0.5e308 on 4x 1e154!
    h_j = torch.zeros(1, 4, dtype=torch.float64, requires_grad=True)
    aux_j = c_f5.compute_jepa_aux_physics_heads(
        h_j,
        targets={"tail_shape_state": torch.full((1, 4), 1e154, dtype=torch.float64)},
        huber_beta=1e308,
    )["aux_loss"]
    assert math.isclose(float(aux_j.item()), 0.5e308, rel_tol=1e-12)
    assert torch.isfinite(torch.autograd.grad(aux_j, h_j)[0]).all()

    # 17. P2-B6-13: Empty-axis Decision Head validates optional tensor dtypes & shapes!
    with pytest.raises(TypeError):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 0, 4, dtype=torch.float64),
            base_scores=torch.zeros(2, 0, dtype=torch.int64),
            fm8_partition_id=17,
        )
    with pytest.raises(ValueError, match="realized_returns shape"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 0, 4, dtype=torch.float64),
            realized_returns=torch.zeros(99, 99, dtype=torch.float64),
            fm8_partition_id=17,
        )
    with pytest.raises(TypeError, match="tradable_mask"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 0, 4, dtype=torch.float64),
            tradable_mask=torch.zeros(2, 0, dtype=torch.int64),
            fm8_partition_id=17,
        )

    # 18. P2-B6-14: set_extra_state rejects bool format_version, str bias, & non-simplex load_frac!
    for bad_state in (
        {"format_version": True, "moe_partition_history": {}},
        {
            "format_version": 1,
            "moe_partition_history": {
                17: [
                    {
                        "as_of_ts_ns": _TS_2022_01_03,
                        "bias": "0000",
                        "load_frac": [0.25] * 4,
                        "bias_step": 0.05,
                    }
                ]
            },
        },
        {
            "format_version": 1,
            "moe_partition_history": {
                17: [
                    {
                        "as_of_ts_ns": _TS_2022_01_03,
                        "bias": [0.0] * 4,
                        "load_frac": [0.25 - 5e-7, 0.25, 0.25, 0.25],
                        "bias_step": 0.05,
                    }
                ]
            },
        },
        {
            "format_version": 1,
            "moe_partition_history": {
                17: [
                    {
                        "as_of_ts_ns": _TS_2022_01_03,
                        "bias": [0.0] * 4,
                        "load_frac": [-5e-13, 0.5, 0.25, 0.25],
                        "bias_step": 0.05,
                    }
                ]
            },
        },
    ):
        with pytest.raises(ValueError):
            c_f3.set_extra_state(bad_state)

    # 19. P2-B6-15: Exact Fraction <= 1 on partition_gross_budgets & numeric dfl_cvar_p_tail!
    over_frac = {
        17: 0.125,
        18: 0.125,
        22: 0.125,
        23: 0.125,
        35: 0.125,
        38: 0.125,
        39: 0.125,
        52: 0.125,
        53: 2.0**-54,
    }
    with pytest.raises(ValueError, match="exceeds 1.0"):
        V15DeepCouplingConfig(family_id="F5", partition_gross_budgets=over_frac)
    with pytest.raises(ValueError, match="exceeds 1.0"):
        c_f5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            fm8_partition_id=17,
            partition_gross_budgets=over_frac,
        )
    with pytest.raises(TypeError, match="dfl_cvar_p_tail"):
        V15DeepCouplingConfig(family_id="F5", dfl_cvar_p_tail="0.5")  # type: ignore[arg-type]

    # 20. P2-B6-16: Docstring accurately describes 4-nextafter spacing & returned-dtype bounds!
    doc_kkt = project_box_neutral_exact_fp64.__doc__ or ""
    assert "nextafter" in doc_kkt and "1e-12 * (hi_i - lo_i)" not in doc_kkt


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    simbal_exp=st.integers(min_value=101, max_value=153),
    miras_exp=st.sampled_from([-1074, -1050, -300, 0, 200]),
    rmsnorm_exp=st.sampled_from([50, 150, 290]),
)
def test_pass4_property_extreme_scale_backward_vjp_invariants(
    simbal_exp: int,
    miras_exp: int,
    rmsnorm_exp: int,
) -> None:
    """Bug-to-property (P1-B6-7/8/9/11): exact finite backward VJPs across extreme exponents."""
    s_val = float(10.0**simbal_exp)
    c3 = _make_coupling("F3", hidden_dim=4, double=True)
    with torch.no_grad():
        c3.router_regime_hidden.weight.copy_(s_val * torch.eye(4, dtype=torch.float64))
    _, sim_l = c3.compute_moe_orthogonality_losses_fp64()
    g_r = torch.autograd.grad(sim_l, c3.router_regime_hidden.weight)[0]
    assert torch.isfinite(g_r).all()
    assert math.isclose(float(g_r[0, 0].item()), 0.5 * s_val, rel_tol=1e-12)
    assert float(g_r[0, 1].item()) == 0.0

    v_m = math.ldexp(1.0, miras_exp)
    g_m = torch.tensor([v_m, 0.0], dtype=torch.float64, requires_grad=True)
    d_m = torch.tensor(v_m, dtype=torch.float64, requires_grad=True)
    y_m = miras_yaad_clip_tensor_fp64(g_m, delta=d_m)
    gg_m, gd_m = torch.autograd.grad(y_m[0], (g_m, d_m))
    inv_2s2 = 1.0 / (2.0 * math.sqrt(2.0))
    assert math.isclose(float(gg_m[0].item()), inv_2s2, rel_tol=1e-12)
    assert math.isclose(float(gd_m.item()), inv_2s2, rel_tol=1e-12)

    sc_r = float(10.0**rmsnorm_exp)
    x_r = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    y_r = fp64_safe_rmsnorm(x_r, torch.tensor([sc_r, 1.0 / sc_r], dtype=torch.float64), eps=1.0)
    gx_r = torch.autograd.grad(
        y_r, x_r, grad_outputs=torch.tensor([1.0 / sc_r, sc_r], dtype=torch.float64)
    )[0]
    assert math.isclose(float(gx_r[0].item()), 0.305441419328485, rel_tol=1e-11)
    assert math.isclose(float(gx_r[1].item()), 0.07636035483212122, rel_tol=1e-11)


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    tiny_exp=st.sampled_from([-317, -100, -25, -13]),
    box_exp=st.sampled_from([25, 100, 250]),
    p_tail=st.sampled_from([0.1, 0.25, 0.5, 0.75]),
)
def test_pass4_property_kkt_tiny_asymmetric_and_cvar_subnormal_invariants(
    tiny_exp: int,
    box_exp: int,
    p_tail: float,
) -> None:
    """Bug-to-property (P0-B6-8, P1-B6-5, P1-B6-21): exact unit/asymmetric KKT & subnormal CVaR."""
    v = float(10.0**tiny_exp)
    z = torch.tensor([v, v], dtype=torch.float64, requires_grad=True)
    w = project_box_neutral_exact_fp64(
        z,
        torch.zeros(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
        torch.tensor(2.0 * v, dtype=torch.float64),
    )
    assert math.isclose(float(w[0].item()), v, rel_tol=1e-12, abs_tol=2.0**-1072)
    assert torch.autograd.grad(w[0], z)[0].tolist() == [0.5, -0.5]

    w_a = project_box_neutral_exact_fp64(
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([-(10.0**box_exp)], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor(0.2, dtype=torch.float64),
    )
    assert math.isclose(float(w_a.item()), 0.2, abs_tol=1e-14)

    x_cv = torch.tensor([0.0, 1e308], dtype=torch.float64, requires_grad=True)
    cv = envelope_smooth_cvar_fp64(x_cv, p_tail=p_tail, tau=math.ldexp(1.0, -1074))
    g_cv = torch.autograd.grad(cv, x_cv)[0]
    assert torch.isfinite(cv).all() and torch.isfinite(g_cv).all()
    assert math.isclose(float(g_cv.sum().item()), 1.0, rel_tol=1e-13)


def test_pass5_all_9_exact_live_repros() -> None:
    """Verify 100% closure of ALL 9 Pass 5 audit findings (`1 P0 + 5 P1 + 3 P2`)."""
    # 1. P0-B6-9: Witness A (default clamp=10, Step 0 W_out=0, p_abstain=1.0, tiny quantiles)
    #    & Witness B (Step 1 W_out=0.1, clamp=250/300/700 positive/bimodal/tiny-p_ruin) + gradcheck!
    c5 = _make_coupling("F5", hidden_dim=4, double=True)
    for tiny_q in (0.0, math.ldexp(1.0, -1074), 1e-312, 1e-300, 1e-200, 1e-160, 1e-155, 1e-5):
        q_a = torch.tensor([[0.0] * 18 + [tiny_q]] * 2, dtype=torch.float64, requires_grad=True)
        pr_a = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        rec_a = torch.zeros(2, dtype=torch.float64, requires_grad=True)
        d_a = c5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
            quantiles_19=q_a,
            p_ruin=pr_a,
            ruin_recovery_factor=rec_a,
            p_abstain=torch.ones(2, dtype=torch.float64),
            realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
            fm8_partition_id=17,
        )
        gq_a, gpr_a, grec_a = torch.autograd.grad(d_a.total_loss, (q_a, pr_a, rec_a))
        assert torch.isfinite(gq_a).all() and (gq_a == 0.0).all()
        assert torch.isfinite(gpr_a).all() and (gpr_a == 0.0).all()
        assert torch.isfinite(grec_a).all() and (grec_a == 0.0).all()

    with torch.no_grad():
        c5.decision_q19_w_out.weight.fill_(0.1)
    for cl, q_row, pr_v, rec_v in (
        (250.0, [249.0] * 19, 0.0, 0.0),
        (300.0, [299.0] * 19, 0.0, 0.0),
        (700.0, [700.0] * 19, 0.0, 0.0),
        (700.0, [699.0] * 19, 0.0, 0.0),
        (700.0, [700.0] * 19, 1e-300, 0.0),
        (700.0, [699.0] * 19, math.ldexp(1.0, -1009), 0.0),
        (700.0, [699.0] * 19, math.ldexp(1.0, -1074), 0.0),
        (700.0, [-700.0] + [700.0] * 18, 0.0, 0.0),
        (700.0, [0.0] * 18 + [700.0], 1e-300, 0.0),
        (700.0, [-700.0] * 19, 0.0, 0.0),
    ):
        q_b = torch.tensor([q_row, q_row], dtype=torch.float64, requires_grad=True)
        pr_b = torch.full((2,), pr_v, dtype=torch.float64, requires_grad=True)
        rec_b = torch.full((2,), rec_v, dtype=torch.float64, requires_grad=True)
        d_b = c5.compute_end_to_end_decision_head(
            torch.zeros(2, 4, dtype=torch.float64),
            base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
            quantiles_19=q_b,
            p_ruin=pr_b,
            ruin_recovery_factor=rec_b,
            expm1_log_clamp=cl,
            realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
            fm8_partition_id=17,
        )
        gq_b, gpr_b, grec_b = torch.autograd.grad(d_b.total_loss, (q_b, pr_b, rec_b))
        assert torch.isfinite(d_b.total_loss).all()
        assert torch.isfinite(gq_b).all()
        assert torch.isfinite(gpr_b).all()
        assert torch.isfinite(grec_b).all()

    q_gc = torch.linspace(-0.2, 2.5, 19, dtype=torch.float64).unsqueeze(0).requires_grad_(True)
    pr_gc = torch.tensor([0.05], dtype=torch.float64, requires_grad=True)
    rec_gc = torch.tensor([0.2], dtype=torch.float64, requires_grad=True)
    conf_gc = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
    act_gc = torch.tensor([True])
    assert torch.autograd.gradcheck(
        lambda qq, pp, rr, cc: c5._compute_20atom_spectral_kelly_features_fp64(
            qq,
            p_ruin=pp,
            ruin_recovery_factor=rr,
            confidence=cc,
            active_mask=act_gc,
            expm1_log_clamp=12.0,
        ),
        (q_gc, pr_gc, rec_gc, conf_gc),
        eps=1e-7,
        atol=1e-5,
        rtol=1e-4,
    )

    # 2. P1-B6-7: Reverse-scale sphere retraction preserves transverse d matching gd[0,1] == 1.0!
    for hx, dy in ((1e200, 1e-200), (1e200, 1e-124), (1e160, 1e-170), (1e300, 1e-30)):
        h_s = torch.tensor([[hx, 0.0]], dtype=torch.float64, requires_grad=True)
        d_s = torch.tensor([[0.0, dy]], dtype=torch.float64, requires_grad=True)
        y_s = scale_invariant_sphere_retract_fp64(h_s, d_s)
        gd_s = torch.autograd.grad(y_s[0, 1], d_s)[0]
        assert math.isclose(float(y_s[0, 0].item()), hx, rel_tol=1e-14, abs_tol=0.0)
        assert math.isclose(float(y_s[0, 1].item()), dy, rel_tol=1e-14, abs_tol=0.0)
        assert math.isclose(float(gd_s[0, 1].item()), 1.0, rel_tol=1e-14)

    # 3. P1-B6-6: SmoothProxL1 exact nearest-zero lock when u* < 2^-1074 & factored s/h!
    for zv, cv, ev, epsv in (
        (1e-12, 1e308, 0.0, 1e-4),
        (1.0, 1e308, 0.0, 1e-30),
        (1e-20, 0.0, 1e308, 1e-4),
        (1e-100, 1.0, 0.0, 1e-250),
        (1e-200, 1e308, 0.0, 1e100),
    ):
        z_p = torch.tensor([zv], dtype=torch.float64, requires_grad=True)
        wp_p = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        w_p = smooth_prox_l1_impact32_fp64(z_p, wp_p, c_l1=cv, eta_impact=ev, eps_abs=epsv)
        assert float(w_p.item()) == 0.0
        gz_p, gwp_p = torch.autograd.grad(w_p.sum(), (z_p, wp_p))
        assert torch.isfinite(gz_p).all() and torch.isfinite(gwp_p).all()
    # Non-underflow extreme s/h regime: z=1e-42, c=1e308, eps=1e100 => exact u* = 1e-250!
    w_mid = smooth_prox_l1_impact32_fp64(
        torch.tensor([1e-42], dtype=torch.float64),
        torch.zeros(1, dtype=torch.float64),
        c_l1=1e308,
        eta_impact=0.0,
        eps_abs=1e100,
    )
    assert math.isclose(float(w_mid.item()), 1e-250, rel_tol=1e-12, abs_tol=0.0)

    # 4. P1-B6-22: Nested parent.load_state_dict(sd_missing_extra) mutates 0/71 params!
    for strict_flag in (True, False):
        pm = torch.nn.Module()
        pm.coup = _make_coupling("F3", hidden_dim=4, double=True)
        pm.coup.record_moe_partition_load(
            fm8_partition_id=17,
            as_of_ts_ns=_TS_2022_01_03,
            observed_load_frac=[0.25] * 4,
        )
        bef = {k: v.detach().clone() for k, v in pm.named_parameters()}
        sd = copy.deepcopy(pm.state_dict())
        for k in bef:
            sd[k] = torch.full_like(bef[k], 88.0)
        del sd["coup._extra_state"]
        with pytest.raises(RuntimeError, match="live MoE"):
            pm.load_state_dict(sd, strict=strict_flag)
        mut = sum(1 for k, v in pm.named_parameters() if not torch.equal(v.detach(), bef[k]))
        assert mut == 0
    # Empty-history nested strict=False remains cleanly compatible for stateless loads
    pm_empty = torch.nn.Module()
    pm_empty.coup = _make_coupling("F3", hidden_dim=4, double=True)
    sd_empty = copy.deepcopy(pm_empty.state_dict())
    del sd_empty["coup._extra_state"]
    incomp = pm_empty.load_state_dict(sd_empty, strict=False)
    assert "coup._extra_state" in incomp.missing_keys

    # 5. P1-B6-23: KKT backward isolates inactive inf/nan cotangents & avoids active 1e308 overflow!
    z_k = torch.tensor([0.1, -0.1, 10.0], dtype=torch.float64, requires_grad=True)
    lo_k = torch.tensor([-1.0] * 3, dtype=torch.float64, requires_grad=True)
    hi_k = torch.tensor([1.0] * 3, dtype=torch.float64, requires_grad=True)
    tgt_k = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    w_k = project_box_neutral_exact_fp64(z_k, lo_k, hi_k, tgt_k)
    gz1, ghi1, gt1 = torch.autograd.grad(
        w_k,
        (z_k, hi_k, tgt_k),
        grad_outputs=torch.tensor([1.0, 0.0, float("inf")], dtype=torch.float64),
        retain_graph=True,
    )
    assert gz1.tolist() == [0.5, -0.5, 0.0]
    assert math.isinf(float(ghi1[2].item())) and float(gt1.item()) == 0.5
    gz_n, ghi_n, gt_n = torch.autograd.grad(
        w_k,
        (z_k, hi_k, tgt_k),
        grad_outputs=torch.tensor([1.0, 0.0, float("nan")], dtype=torch.float64),
        retain_graph=True,
    )
    assert gz_n.tolist() == [0.5, -0.5, 0.0]
    assert math.isnan(float(ghi_n[2].item())) and float(gt_n.item()) == 0.5
    gz2, ghi2, gt2 = torch.autograd.grad(
        w_k,
        (z_k, hi_k, tgt_k),
        grad_outputs=torch.tensor([1e308, 1e308, 0.0], dtype=torch.float64),
    )
    assert gz2.tolist() == [0.0, 0.0, 0.0]
    assert ghi2.tolist() == [0.0, 0.0, -1e308] and float(gt2.item()) == 1e308

    # 6. P1-B6-24: Ridge backward propagates NaN on non-finite cotangents (keeps finite rows clean)
    s_r = torch.tensor([[1.0, -1.0, 2.0, -2.0]] * 3, dtype=torch.float64, requires_grad=True)
    b_r = torch.tensor([[[1.0], [-1.0], [0.0], [0.0]]] * 3, dtype=torch.float64, requires_grad=True)
    r_r = _differentiable_factor_neutralize_fp64(s_r, b_r, ridge_lambda=1e-2)
    cot_r = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [float("nan"), 1.0, 2.0, 3.0],
            [float("inf"), 1.0, 2.0, 3.0],
        ],
        dtype=torch.float64,
    )
    gs_r, gb_r = torch.autograd.grad(r_r, (s_r, b_r), grad_outputs=cot_r)
    assert torch.isfinite(gs_r[0]).all() and torch.isfinite(gb_r[0]).all()
    assert torch.isnan(gs_r[1]).all() and torch.isnan(gb_r[1]).all()
    assert torch.isnan(gs_r[2]).all() and torch.isnan(gb_r[2]).all()

    # 7. P2-B6-17: Mode A F1..F5.forward() rejects post-2024 ctx.killswitch_signal without decision
    for fam in CANONICAL_FIVE_FAMILIES:
        mod_f = _make_coupling(fam, hidden_dim=4)
        for ks_en in (True, False):
            with pytest.raises(SealViolationError):
                mod_f(
                    torch.zeros(2, 4),
                    context=V15CouplingContext(
                        e_law=torch.zeros(2, 8),
                        killswitch_signal=V15KillSwitchSignal(
                            enabled=ks_en, decision_ts_ns=SEAL_CUTOFF_TS_NS
                        ),
                    ),
                )

    # 8. P2-B6-18: EnvelopeSmoothCVaR m==1 per-row scaling has zero cross-row contamination!
    for small_v, tau_v in ((1e-320, 1e-320), (1e-305, 1e-308)):
        y_b = envelope_smooth_cvar_fp64(
            torch.tensor([[-1.5e308], [small_v]], dtype=torch.float64),
            p_tail=0.1,
            tau=tau_v,
        )
        y_s = envelope_smooth_cvar_fp64(
            torch.tensor([[small_v]], dtype=torch.float64),
            p_tail=0.1,
            tau=tau_v,
        )
        assert float(y_b[1].item()) == float(y_s[0].item())

    # 9. P2-B6-19: OverflowSafeSoftplusTau deep tail propagates +-inf/nan cotangents faithfully!
    for cot_v, check in (
        (float("inf"), lambda v: math.isinf(v) and v > 0.0),
        (float("-inf"), lambda v: math.isinf(v) and v < 0.0),
        (float("nan"), math.isnan),
    ):
        xs = torch.tensor([-50.0], dtype=torch.float64, requires_grad=True)
        ys = _overflow_safe_softplus_tau_fp64(xs, 1.0)
        gx = torch.autograd.grad(ys, xs, grad_outputs=torch.tensor([cot_v], dtype=torch.float64))[0]
        assert check(float(gx.item()))


@settings(max_examples=20, derandomize=True, deadline=None, database=None)
@given(
    tiny_q_exp=st.sampled_from([-312, -300, -200, -155]),
    hi_clamp=st.sampled_from([250.0, 300.0, 700.0]),
    p_ruin_val=st.sampled_from([0.0, math.ldexp(1.0, -1074), 1e-300, 1.0]),
    h_exp=st.sampled_from([160, 200, 280]),
    d_exp=st.sampled_from([-280, -200, -160]),
    small_cvar_exp=st.sampled_from([-320, -310, -305, -100]),
)
def test_pass5_property_kelly_sphere_prox_kkt_cvar_edge_invariants(
    tiny_q_exp: int,
    hi_clamp: float,
    p_ruin_val: float,
    h_exp: int,
    d_exp: int,
    small_cvar_exp: int,
) -> None:
    """Bug-to-property (P0-B6-9, P1-B6-6/7/23, P2-B6-18): extreme scale fwd/bwd invariants."""
    c5 = _make_coupling("F5", hidden_dim=4, double=True)
    with torch.no_grad():
        c5.decision_q19_w_out.weight.fill_(0.1)

    # P0-B6-9 tiny quantiles at default clamp=10 + high-clamp positive quantiles
    q_tiny = torch.tensor(
        [[0.0] * 18 + [10.0**tiny_q_exp]] * 2, dtype=torch.float64, requires_grad=True
    )
    pr_t = torch.full((2,), p_ruin_val, dtype=torch.float64, requires_grad=True)
    d_t = c5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
        quantiles_19=q_tiny,
        p_ruin=pr_t,
        realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
        fm8_partition_id=17,
    )
    gq_t, gpr_t = torch.autograd.grad(d_t.total_loss, (q_tiny, pr_t))
    assert torch.isfinite(gq_t).all() and torch.isfinite(gpr_t).all()

    q_hi = torch.full((2, 19), hi_clamp - 1.0, dtype=torch.float64, requires_grad=True)
    pr_h = torch.full((2,), p_ruin_val, dtype=torch.float64, requires_grad=True)
    d_h = c5.compute_end_to_end_decision_head(
        torch.zeros(2, 4, dtype=torch.float64),
        base_scores=torch.tensor([0.1, -0.1], dtype=torch.float64),
        quantiles_19=q_hi,
        p_ruin=pr_h,
        expm1_log_clamp=hi_clamp,
        realized_returns=torch.tensor([0.02, -0.02], dtype=torch.float64),
        fm8_partition_id=17,
    )
    gq_h, gpr_h = torch.autograd.grad(d_h.total_loss, (q_hi, pr_h))
    assert torch.isfinite(gq_h).all() and torch.isfinite(gpr_h).all()

    # P1-B6-7 reverse-scale sphere retraction matches gd[0,1] == 1.0
    hx = float(10.0**h_exp)
    dy = float(10.0**d_exp)
    h_s = torch.tensor([[hx, 0.0]], dtype=torch.float64, requires_grad=True)
    d_s = torch.tensor([[0.0, dy]], dtype=torch.float64, requires_grad=True)
    y_s = scale_invariant_sphere_retract_fp64(h_s, d_s)
    gd_s = torch.autograd.grad(y_s[0, 1], d_s)[0]
    assert math.isclose(float(y_s[0, 1].item()), dy, rel_tol=1e-13, abs_tol=0.0)
    assert math.isclose(float(gd_s[0, 1].item()), 1.0, rel_tol=1e-13)

    # P2-B6-18 m==1 CVaR bitwise row isolation against -1.5e308 batch neighbor
    sv = float(10.0**small_cvar_exp)
    y_bat = envelope_smooth_cvar_fp64(
        torch.tensor([[-1.5e308], [sv]], dtype=torch.float64), p_tail=0.1, tau=max(sv, 1e-320)
    )
    y_one = envelope_smooth_cvar_fp64(
        torch.tensor([[sv]], dtype=torch.float64), p_tail=0.1, tau=max(sv, 1e-320)
    )
    assert float(y_bat[1].item()) == float(y_one[0].item())


def test_pass6_carbon_addendum_p0_seam_2a_and_p1_b6_7b() -> None:
    """Verify #2066/#2068 Pass 6 Addendum: P0-SEAM-2A (H_O2O auto-resolve) & P1-B6-7B (#1934)."""
    # 1. P1-B6-7B (#1934): 100% of nn.Parameters across all 5 families F1..F5 are strict FP32!
    for fam in CANONICAL_FIVE_FAMILIES:
        mod = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id=fam, hidden_dim=4))
        assert mod.decision_log_gamma.dtype == torch.float32
        assert all(p.dtype == torch.float32 for p in mod.parameters())
    # Default V15CouplingContext.horizon_idx is None (auto-resolves H_O2O)
    assert V15CouplingContext().horizon_idx is None

    # 2. P0-SEAM-2A (CE-CARBON-2): Auto-resolve executable "H_O2O" on 12H (slot 7) & 10H (slot 5)!
    names_12 = (
        "H_1MIN",
        "H_5M",
        "H_15M",
        "H_30M",
        "H_1H",
        "H_4H",
        "H_1D",
        "H_O2O",
        "H_5D",
        "H_20D",
        "H_60D",
        "H_252D",
    )
    names_10 = (
        "H_5M",
        "H_15M",
        "H_30M",
        "H_1H",
        "H_1D",
        "H_O2O",
        "H_5D",
        "H_20D",
        "H_60D",
        "H_252D",
    )
    c5 = _make_coupling("F5", hidden_dim=4, double=False)
    h = torch.zeros(2, 4, dtype=torch.float32)

    def _make_ho(names: tuple[str, ...], o2o_slot: int) -> UnifiedHorizonOutput:
        nh = len(names)
        q = torch.zeros(2, nh, 19, dtype=torch.float32)
        # Put strongly positive quantiles in slot 4 (H_1H/H_1D) and strongly negative in H_O2O!
        q[0, 4, :] = torch.linspace(0.05, 0.25, 19, dtype=torch.float32)
        q[1, 4, :] = torch.linspace(-0.20, -0.02, 19, dtype=torch.float32)
        q[0, o2o_slot, :] = torch.linspace(-0.30, -0.05, 19, dtype=torch.float32)
        q[1, o2o_slot, :] = torch.linspace(0.08, 0.30, 19, dtype=torch.float32)
        z = torch.zeros(2, nh, dtype=torch.float32)
        pr = torch.zeros(2, nh, dtype=torch.float32)
        pr[0, o2o_slot] = 0.20
        rec = torch.zeros(2, nh, dtype=torch.float32)
        pab = torch.zeros(2, nh, dtype=torch.float32)
        conf = torch.ones(2, nh, dtype=torch.float32)
        return UnifiedHorizonOutput(
            quantiles_log=q,
            mu_log_quadrature=z,
            mu_log_telescoped=z,
            branch_log_increments=z,
            expected_simple_return=z,
            p_ruin=pr,
            ruin_logits=z,
            ruin_recovery_factor=rec,
            p_abstain=pab,
            abstain_logits=z,
            confidence=conf,
            horizon_names=names,
        )

    for names, o2o_slot in ((names_12, 7), (names_10, 5)):
        ho = _make_ho(names, o2o_slot)
        out_default = c5.compute_end_to_end_decision_head(h, horizon_output=ho, fm8_partition_id=17)
        out_o2o = c5.compute_end_to_end_decision_head(
            h, horizon_output=ho, horizon_idx=o2o_slot, fm8_partition_id=17
        )
        out_slot4 = c5.compute_end_to_end_decision_head(
            h, horizon_output=ho, horizon_idx=4, fm8_partition_id=17
        )
        assert out_default.kelly_fraction is not None and out_o2o.kelly_fraction is not None
        assert out_slot4.kelly_fraction is not None
        assert torch.equal(out_default.kelly_fraction, out_o2o.kelly_fraction)
        assert torch.equal(out_default.weights, out_o2o.weights)
        assert not torch.allclose(out_default.kelly_fraction, out_slot4.kelly_fraction)
        # Also verify via V15CouplingContext + forward()
        _, diag = c5(
            h,
            context=V15CouplingContext(horizon_output=ho, fm8_partition_id=17),
        )
        assert torch.equal(diag["decision"].kelly_fraction, out_o2o.kelly_fraction)
        # Empty-axis path also resolves H_O2O cleanly!
        z_e = torch.zeros(0, 2, len(names), dtype=torch.float32)
        ho_empty = UnifiedHorizonOutput(
            quantiles_log=torch.zeros(0, 2, len(names), 19, dtype=torch.float32),
            mu_log_quadrature=z_e,
            mu_log_telescoped=z_e,
            branch_log_increments=z_e,
            expected_simple_return=z_e,
            p_ruin=z_e,
            ruin_logits=z_e,
            ruin_recovery_factor=z_e,
            p_abstain=z_e,
            abstain_logits=z_e,
            confidence=torch.ones(0, 2, len(names), dtype=torch.float32),
            horizon_names=names,
        )
        dec_e = c5.compute_end_to_end_decision_head(
            torch.zeros(0, 2, 4, dtype=torch.float32),
            horizon_output=ho_empty,
            fm8_partition_id=17,
        )
        assert dec_e.weights.shape == (0, 2)

    # Missing "H_O2O" with horizon_idx=None fails closed; bool horizon_idx raises TypeError!
    ho_no_o2o = _make_ho(("H_1H", "H_4H", "H_1D", "H_5D", "H_20D"), 0)
    with pytest.raises(ValueError, match="H_O2O"):
        c5.compute_end_to_end_decision_head(h, horizon_output=ho_no_o2o, fm8_partition_id=17)
    with pytest.raises(TypeError, match="horizon_idx must be int or None"):
        c5.compute_end_to_end_decision_head(
            h, horizon_output=_make_ho(names_12, 7), horizon_idx=True, fm8_partition_id=17
        )
