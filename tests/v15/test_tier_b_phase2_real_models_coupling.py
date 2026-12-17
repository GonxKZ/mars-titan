"""V15 Tier B Part 6 — Phase 2 Real-Model Deep Intra-Architecture Coupling Verification Suite.

Verifies every Phase 2 requirement across ALL 5 canonical families (``F1``–``F5``) and internal
variations (``3MEM_M8``, ``OMNI_5FAM``, ``Holonic``, ``MoR-LOOM``, ``CognitiveCore``):
  1. Literal ``0.000e+00`` bit-identical forward, backward, AND RNG stream for
     ``v15_coupling=None`` AND ``v15_coupling(enabled=False)`` across ALL 10 real model classes.
  2. Single-Zero ``W_out=0`` step-0 exact identity + live finite end-to-end gradients flowing
     straight into internal backbone weights of ALL 5 families (``F1``–``F5``).
  3. Direct intra-forward TTT braking (``ttt_lr_scale=0.0, ttt_momentum_scale=0.0`` => exact
     ``0.000e+00`` fast-weight freeze) inside ``NeuralMemory._write``,
     ``CausalThreeMemoryBank`` (Axis-1 ``M_3`` + Axis-2 ``B_fast/B_med/B_slow``), and
     ``_OmniContinuumMemoryBank``.
  4. ``F1`` fixes: ``TitansMAC`` ``P1-MAC-7C`` auto-differentiable preservation +
     ``MemoryConfig.for_v15_cross_section`` supporting ``N >= 4,213`` (up to ``16,384``).
  5. ``F2`` fixes: pairwise ``(re, im)`` ``SO(2)`` ``preserve_phase_norm=True`` retraction
     preserving every ``||z_k||_2 == 1.0`` + FP64 ``gradcheck`` + Euclidean ``shrink_and_perturb``
     and ``guard_v15_euclidean_soup_not_f2`` fail-closed blocking on ``F2``.
  6. ``F3`` fixes: ``SEAM-VAR-1`` (``OrthogonalDualPathSymplecticNet`` under ``F3``,
     ``preserve_phase_norm=False``) + direct intra-MoE router logit modulation.
  7. ``F4`` & ``[ROI #4]`` & ``SEAM-VAR-3``: exact ``id(param)`` ``exclude_f4`` AGC protection
     across ``TitansCognitiveCore``, ``MarsTitanF5ApexAgentic``, and ``MarsTitanOmni5FamilyApex`` +
     Step-0 Single-Zero ``W_out=0`` AGC exemption + ``use_bf16_ns=False`` Muon lock.
  8. ``F5`` & ``OMNI_5FAM`` fixes:
     - ``[ROI #1]`` ``UnifiedHorizonHead(10H x 19Q + ruin)`` replacing dead ``torch.cummax``
       (live gradients on all 19 quantiles + ``H_O2O`` decision bridge + ``"CRYPTO"`` market);
     - ``[ROI #2]`` Dr. GRPO ``adv_std.clamp_min(0.005)`` + strict matured ``< t`` OOF gate;
     - ``[ROI #3]`` ``effective_gross_floor = min(0.65, killswitch_sig.gross_exposure_cap)``;
     - ``_ctx_box`` / ``_z_losses`` / ``_holonic_diags`` zero leak on normal, exception, AND
       ``torch.utils.checkpoint`` backward recomputation!
  9. Optional B8 ``FactorConditionedProjectionBridge`` across ALL 5 families (``enabled=False =>
     0.000e+00``, Single-Zero ``W_out=0``, live gradients, and ``F2`` pairwise ``SO(2)`` norm).
 10. ``#1934`` pure IEEE ``FP32``/``FP64`` fail-closed rejection of ``bf16``/``fp16``/``autocast``,
     deterministic Hypothesis properties (``derandomize=True``), and untouched legacy files check.
"""

from __future__ import annotations

import pathlib
from typing import Any

import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from mars_titan.models.mmarrs.apex_synthesis_sota import APEX_SYNTHESIS_PRESETS
from mars_titan.models.mmarrs.autotuner_sota import (
    BlackwellRuntimeConfig,
    MuonHybridOptimizer,
    build_sota_optimizer,
    shrink_and_perturb,
)
from mars_titan.models.mmarrs.cognitive_core import TitansCognitiveCore
from mars_titan.models.mmarrs.config import MMARRSConfig
from mars_titan.models.mmarrs.dl_training_sota import v15_adaptive_gradient_clip_
from mars_titan.models.mmarrs.holonic_multiscale_holographic_sota import (
    HolonicMultiScaleConfig,
    MultiScaleHolonicPhaseTower,
    preset_f2_holonic_apex,
)
from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
    MarsTitan3MemConfig,
    MarsTitanThreeMemoryV3,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    VALID_MARKETS as F5_VALID_MARKETS,
)
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    AgenticToolConsensusBlock,
    MarsTitanF5Config,
    build_mars_titan_f5_apex_agentic,
)
from mars_titan.models.mmarrs.model import MMARRSTitan
from mars_titan.models.mmarrs.mor_loom_pc import (
    FinancialEnergyVerifier,
    HighSNRMoELayer,
    LoopedCrossAssetTransformer,
)
from mars_titan.models.mmarrs.neuro_brain_sota import (
    NeuroBrainConfig,
    StandaloneHolographicBrainModel,
)
from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
    HARD_GROSS_FLOOR_MIN,
    build_omni_5family_apex,
)
from mars_titan.models.titans.config import MACConfig, MemoryConfig
from mars_titan.models.titans.mac import TitansMAC
from mars_titan.models.titans.neural_memory import NeuralMemory
from mars_titan.v15.contracts.types import DataMode
from mars_titan.v15.families.unified_horizon_head import (
    UnifiedHorizonHead,
    UnifiedHorizonHeadConfig,
)
from mars_titan.v15.tier_b.factors_technical_indices_analytics import (
    FactorConditionedProjectionBridge,
    FactorProjectionBridgeConfig,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    V15CouplingContext,
    V15DeepCouplingConfig,
    V15FamilyHookRegistry,
    V15IntraFamilyCoupling,
    V15KillSwitchSignal,
    apply_v15_optional_factor_bridge,
    collect_v15_agc_excluded_param_ids,
    guard_v15_euclidean_soup_not_f2,
    pairwise_phase_sphere_retract_fp64,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TS_PRE_2024_NS = 1_680_000_000_000_000_000  # 2023-03-28Z (< 2024-01-01Z Mode A safe)


def _make_coupling(
    family_id: str,
    hidden_dim: int,
    *,
    enabled: bool = True,
    perturb_w_out: float = 0.0,
    preserve_phase_norm: bool | None = None,
) -> V15IntraFamilyCoupling:
    p_norm = (family_id == "F2") if preserve_phase_norm is None else bool(preserve_phase_norm)
    cfg = V15DeepCouplingConfig(
        family_id=family_id,
        hidden_dim=hidden_dim,
        e_law_dim=4,
        utc_ctx_dim=4,
        gbdt_leaf_dim=4,
        physics_latent_dim=8,
        macro_state_dim=4,
        n_moe_experts=4,
        moe_top_k=2,
        moe_ffn_dim=8,
        graph_msg_dim=hidden_dim,
        narrative_surprise_dim=4,
        n_attn_heads=2,
        adv_ctx_dim=4,
        preserve_phase_norm=p_norm,
        enabled=enabled,
        data_mode=DataMode.MODE_A_PRE2024,
        init_seed=15061,
    )
    coupling = V15IntraFamilyCoupling(cfg)
    if perturb_w_out != 0.0:
        with torch.no_grad():
            g = torch.Generator().manual_seed(777)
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
                    torch.randn(
                        lin.weight.shape,
                        generator=g,
                        dtype=lin.weight.dtype,
                        device=lin.weight.device,
                    )
                    * float(perturb_w_out)
                )
    return coupling


def _make_context(
    n_assets: int,
    hidden_dim: int,
    *,
    seed: int = 101,
    include_decision: bool = True,
    ks_signal: V15KillSwitchSignal | None = None,
    enabled: bool = True,
) -> V15CouplingContext:
    g = torch.Generator().manual_seed(seed)
    q19 = None
    w_prev = None
    realized = None
    if include_decision:
        base_q = torch.linspace(-0.04, 0.04, 19, dtype=torch.float32).view(1, 19)
        q19 = base_q + 0.005 * torch.randn((n_assets, 19), generator=g, dtype=torch.float32)
        q19 = torch.sort(q19, dim=-1).values
        w_prev = torch.zeros(n_assets, dtype=torch.float32)
        realized = 0.01 * torch.randn(n_assets, generator=g, dtype=torch.float32)
    return V15CouplingContext(
        e_law=torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        utc_ctx=torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        gbdt_leaf_emb=torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        physics_latent=torch.randn((n_assets, 8), generator=g, dtype=torch.float32),
        era_mask=torch.ones(n_assets, dtype=torch.int8),
        macro_state=torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        graph_messages=torch.randn((n_assets, hidden_dim), generator=g, dtype=torch.float32),
        narrative_surprise=torch.randn((n_assets, 4), generator=g, dtype=torch.float32),
        fm8_partition_id=torch.full((n_assets,), 17, dtype=torch.int64),
        as_of_ts_ns=TS_PRE_2024_NS,
        killswitch_signal=ks_signal,
        quantiles_19=q19,
        w_prev=w_prev,
        realized_returns=realized,
        enabled=enabled,
    )


def _make_mmarrs_batch(
    n_assets: int = 8,
    *,
    prices_dim: int = 16,
    fundamentals_dim: int = 8,
    macro_dim: int = 8,
    news_dim: int = 8,
    charts_dim: int = 8,
    physics_dim: int = 8,
    context_dim: int = 12,
    exposures_dim: int = 6,
    rmt_dim: int = 5,
    seed: int = 202,
) -> dict[str, Tensor]:
    g = torch.Generator().manual_seed(seed)
    return {
        "prices": torch.randn((n_assets, prices_dim), generator=g, dtype=torch.float32),
        "fundamentals": torch.randn((n_assets, fundamentals_dim), generator=g, dtype=torch.float32),
        "macro": torch.randn((n_assets, macro_dim), generator=g, dtype=torch.float32),
        "news": torch.randn((n_assets, news_dim), generator=g, dtype=torch.float32),
        "charts": torch.randn((n_assets, charts_dim), generator=g, dtype=torch.float32),
        "physics_v4": torch.randn((n_assets, physics_dim), generator=g, dtype=torch.float32),
        "high_snr_context": torch.randn((n_assets, context_dim), generator=g, dtype=torch.float32),
        "exposures": torch.randn((n_assets, exposures_dim), generator=g, dtype=torch.float32),
        "rmt_loadings": torch.randn((n_assets, rmt_dim), generator=g, dtype=torch.float32),
        "modality_mask": torch.ones((n_assets, 5), dtype=torch.float32),
        "asset_ids": torch.arange(100, 100 + n_assets, dtype=torch.int64),
        "adv_usd": torch.full((n_assets,), 1e7, dtype=torch.float32),
        "target_returns": 0.01 * torch.randn((n_assets, 6), generator=g, dtype=torch.float32),
    }


def _make_factor_bridge(
    family_id: str,
    hidden_dim: int,
    factor_dim: int = 6,
    *,
    enabled: bool = True,
    perturb_w_out: float = 0.0,
) -> FactorConditionedProjectionBridge:
    bridge = FactorConditionedProjectionBridge(
        FactorProjectionBridgeConfig(
            family_id=family_id,
            hidden_dim=hidden_dim,
            factor_dim=factor_dim,
            bottleneck_dim=max(8, hidden_dim // 2),
            enabled=enabled,
            init_seed=15088,
        )
    )
    if perturb_w_out != 0.0:
        with torch.no_grad():
            g = torch.Generator().manual_seed(888)
            bridge.w_out.weight.copy_(
                torch.randn(bridge.w_out.weight.shape, generator=g, dtype=torch.float32)
                * float(perturb_w_out)
            )
    return bridge


def _assert_zero_drift_pair(
    run_fn,
    *,
    model: nn.Module,
    coupling_disabled: V15IntraFamilyCoupling,
    ctx: V15CouplingContext,
) -> None:
    """Prove literal 0.000e+00 forward, backward, AND RNG equivalence for None vs disabled."""
    model.eval()
    torch.manual_seed(9001)
    y_none = run_fn(None, None)
    rng_none = torch.get_rng_state().clone()
    g_none: list[Tensor] = []
    model.zero_grad(set_to_none=True)
    y_none.sum().backward()
    for p in model.parameters():
        if p.grad is not None:
            g_none.append(p.grad.detach().clone())

    torch.manual_seed(9001)
    y_off = run_fn(coupling_disabled, ctx)
    rng_off = torch.get_rng_state().clone()
    g_off: list[Tensor] = []
    model.zero_grad(set_to_none=True)
    y_off.sum().backward()
    for p in model.parameters():
        if p.grad is not None:
            g_off.append(p.grad.detach().clone())

    assert torch.equal(rng_none, rng_off), "Disabled coupling mutated global CPU RNG!"
    assert torch.equal(y_none, y_off), (
        f"Disabled coupling forward drift: {(y_none - y_off).abs().max().item():.3e}"
    )
    assert len(g_none) == len(g_off) and len(g_none) > 0
    for gn, go in zip(g_none, g_off, strict=True):
        assert torch.equal(gn, go), (
            f"Disabled coupling backward drift: {(gn - go).abs().max().item():.3e}"
        )


# =============================================================================
# 1. Bit-Exact Zero Drift (0.000e+00 fwd/bwd/RNG) Across ALL 5 Families & Variations
# =============================================================================


def test_phase2_zero_drift_bit_identical_all_5_families_and_variations() -> None:
    """None vs enabled=False yields literal 0.000e+00 fwd/bwd/RNG across all 10 model classes."""
    n_assets, d = 6, 32

    # --- F1a: TitansMAC + NeuralMemory ---
    mem_cfg = MemoryConfig(dim=16, depth=1, max_batch=32)
    mac = TitansMAC(MACConfig(memory=mem_cfg, heads=2, persistent_tokens=2, max_segment=8))
    x_mac = torch.randn((n_assets, 2, 16), generator=torch.Generator().manual_seed(1))
    c_f1_16_off = _make_coupling("F1", 16, enabled=False)
    ctx_f1_16 = _make_context(n_assets, 16, seed=11, include_decision=False)

    def _run_mac(c, cx):
        st = mac.initial_state(n_assets, differentiable=True)
        out, _ = mac(x_mac, st, differentiable=True, v15_coupling=c, v15_context=cx)
        return out

    _assert_zero_drift_pair(_run_mac, model=mac, coupling_disabled=c_f1_16_off, ctx=ctx_f1_16)

    # --- F1b: MarsTitanThreeMemoryV3 (3MEM_M8) ---
    b3 = _make_mmarrs_batch(n_assets, seed=12)
    m3 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    )
    c_f1_off = _make_coupling("F1", d, enabled=False)
    ctx_f1 = _make_context(n_assets, d, seed=13)

    def _run_3mem(c, cx):
        m3.reset_memory()
        return m3(b3, v15_coupling=c, v15_context=cx)["alpha"]

    _assert_zero_drift_pair(_run_3mem, model=m3, coupling_disabled=c_f1_off, ctx=ctx_f1)

    # --- F2a: MultiScaleHolonicPhaseTower ---
    tower = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=d, n_galaxies=6))
    h_f2 = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(21))
    c_f2_off = _make_coupling("F2", d, enabled=False, preserve_phase_norm=True)
    ctx_f2 = _make_context(n_assets, d, seed=22)

    def _run_tower(c, cx):
        tower.reset_memory()
        y, _ = tower(h_f2, update_persistence=False, v15_coupling=c, v15_context=cx)
        return y

    _assert_zero_drift_pair(_run_tower, model=tower, coupling_disabled=c_f2_off, ctx=ctx_f2)

    # --- F2b: StandaloneHolographicBrainModel ---
    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    )

    def _run_nb(c, cx):
        return nb(b3, v15_coupling=c, v15_context=cx)["alpha"]

    _assert_zero_drift_pair(_run_nb, model=nb, coupling_disabled=c_f2_off, ctx=ctx_f2)

    # --- F3: MMARRSTitan (+ LoopedCrossAssetTransformer + HighSNRMoELayer) ---
    m_f3 = MMARRSTitan(
        MMARRSConfig(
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
            max_loops=2,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    )
    c_f3_off = _make_coupling("F3", d, enabled=False)
    ctx_f3 = _make_context(n_assets, d, seed=31)

    def _run_f3(c, cx):
        return m_f3(b3, v15_coupling=c, v15_context=cx)["alpha"]

    _assert_zero_drift_pair(_run_f3, model=m_f3, coupling_disabled=c_f3_off, ctx=ctx_f3)

    # --- F4: TitansCognitiveCore ---
    cog = TitansCognitiveCore(
        hidden_dim=d, context_dim=12, core_dim=16, thinking_steps=2, use_context_engineer=False
    )
    h_f4 = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(41))
    ctx_in = torch.randn((n_assets, 12), generator=torch.Generator().manual_seed(42))
    c_f4_off = _make_coupling("F4", d, enabled=False)
    ctx_f4 = _make_context(n_assets, d, seed=43)

    def _run_f4(c, cx):
        y, _, _ = cog(h_f4, ctx_in, v15_coupling=c, v15_context=cx)
        return y

    _assert_zero_drift_pair(_run_f4, model=cog, coupling_disabled=c_f4_off, ctx=ctx_f4)

    # --- F5a: MarsTitanF5ApexAgentic ---
    f5 = build_mars_titan_f5_apex_agentic(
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
    c_f5_off = _make_coupling("F5", d, enabled=False)
    ctx_f5 = _make_context(n_assets, d, seed=51)

    def _run_f5(c, cx):
        f5.reset_memory()
        return f5(b3, v15_coupling=c, v15_context=cx)["alpha"]

    _assert_zero_drift_pair(_run_f5, model=f5, coupling_disabled=c_f5_off, ctx=ctx_f5)

    # --- F5b: MarsTitanOmni5FamilyApex (OMNI_5FAM) ---
    omni = build_omni_5family_apex(
        market="US", hidden_dim=d, n_horizons=6, n_quantiles=9, max_loops=2, seed=55
    )
    h_omni = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(56))

    def _run_omni(c, cx):
        omni.reset_memory()
        return omni.forward_latent(h_omni, update_traces=False, v15_coupling=c, v15_context=cx)[
            "alpha"
        ]

    _assert_zero_drift_pair(_run_omni, model=omni, coupling_disabled=c_f5_off, ctx=ctx_f5)


# =============================================================================
# 2. Single-Zero W_out=0 Step-0 Exact Identity + Active End-to-End Gradients (F1..F5)
# =============================================================================


def test_phase2_single_zero_step0_identity_and_live_backbone_gradients_all_5_families() -> None:
    """Step-0 W_out=0 gives exact 0.000e+00 delta; perturbed W_out backprops into ALL F1..F5."""
    n_assets, d = 6, 32
    b = _make_mmarrs_batch(n_assets, seed=303)

    # --- F1: MarsTitanThreeMemoryV3 ---
    m1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    )
    m1.eval()
    c1_z = _make_coupling("F1", d, enabled=True, perturb_w_out=0.0)
    ctx1 = _make_context(n_assets, d, seed=311)
    m1.reset_memory()
    y1_ref = m1(b)["alpha"]
    m1.reset_memory()
    o1_z = m1(b, v15_coupling=c1_z, v15_context=ctx1)
    assert torch.equal(o1_z["alpha"], y1_ref), "F1 Step-0 Single-Zero W_out=0 broke exact identity!"
    # Live dL/dW_out even at Step-0 (never Double-Zero FM-5!)
    o1_z["alpha"].square().mean().backward()
    assert c1_z.trunk_w_out.weight.grad is not None and c1_z.trunk_w_out.weight.grad.abs().sum() > 0

    c1_act = _make_coupling("F1", d, enabled=True, perturb_w_out=0.2)
    m1.zero_grad(set_to_none=True)
    c1_act.zero_grad(set_to_none=True)
    m1.reset_memory()
    o1_act = m1(b, v15_coupling=c1_act, v15_context=ctx1)
    dec1 = o1_act["v15_coupling"]["decision"]
    loss1 = o1_act["alpha"].square().mean() + dec1.total_loss + dec1.weights.square().sum()
    loss1.backward()
    assert not torch.equal(o1_act["alpha"], y1_ref)
    assert (
        m1.enc_prices.proj.weight.grad is not None
        and torch.isfinite(m1.enc_prices.proj.weight.grad).all()
        and m1.enc_prices.proj.weight.grad.abs().sum() > 0
    )

    # --- F2: StandaloneHolographicBrainModel ---
    m2 = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    )
    m2.eval()
    c2_z = _make_coupling("F2", d, enabled=True, perturb_w_out=0.0, preserve_phase_norm=True)
    ctx2 = _make_context(n_assets, d, seed=312)
    y2_ref = m2(b)["alpha"]
    o2_z = m2(b, v15_coupling=c2_z, v15_context=ctx2)
    assert torch.equal(o2_z["alpha"], y2_ref), "F2 Step-0 Single-Zero broke exact identity!"
    c2_z.zero_grad(set_to_none=True)
    o2_z["alpha"].square().mean().backward()
    assert (
        c2_z.trunk_w_out.weight.grad is not None
        and torch.isfinite(c2_z.trunk_w_out.weight.grad).all()
        and c2_z.trunk_w_out.weight.grad.abs().sum() > 0
    )
    c2_act = _make_coupling("F2", d, enabled=True, perturb_w_out=0.2, preserve_phase_norm=True)
    m2.zero_grad(set_to_none=True)
    o2_act = m2(b, v15_coupling=c2_act, v15_context=ctx2)
    assert not torch.equal(o2_act["alpha"], y2_ref), "F2 active W_out had zero output effect!"
    dec2 = o2_act["v15_coupling"]["decision"]
    (o2_act["alpha"].square().mean() + dec2.total_loss).backward()
    assert (
        m2.enc_prices.net[1].weight.grad is not None
        and torch.isfinite(m2.enc_prices.net[1].weight.grad).all()
        and m2.enc_prices.net[1].weight.grad.abs().sum() > 0
    )

    # --- F2 variation: MultiScaleHolonicPhaseTower ---
    holo_m2 = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=d, preserve_phase_norm=True)
    ).eval()
    h_holo = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(3121))
    ch_z = _make_coupling("F2", d, enabled=True, perturb_w_out=0.0, preserve_phase_norm=True)
    yh_ref, _ = holo_m2(h_holo, update_persistence=False)
    yh_z, _ = holo_m2(h_holo, update_persistence=False, v15_coupling=ch_z, v15_context=ctx2)
    assert torch.equal(yh_z, yh_ref), "Holonic Step-0 Single-Zero broke exact identity!"
    ch_z.zero_grad(set_to_none=True)
    yh_z.square().mean().backward()
    assert ch_z.trunk_w_out.weight.grad is not None and ch_z.trunk_w_out.weight.grad.abs().sum() > 0
    ch_act = _make_coupling("F2", d, enabled=True, perturb_w_out=0.2, preserve_phase_norm=True)
    yh_act, _ = holo_m2(h_holo, update_persistence=False, v15_coupling=ch_act, v15_context=ctx2)
    assert not torch.equal(yh_act, yh_ref), "Holonic active W_out had zero output effect!"

    # --- F3: MMARRSTitan (LoopedCrossAssetTransformer + HighSNRMoELayer) ---
    m3 = MMARRSTitan(
        MMARRSConfig(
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
            max_loops=2,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    )
    m3.eval()
    c3_z = _make_coupling("F3", d, enabled=True, perturb_w_out=0.0)
    ctx3 = _make_context(n_assets, d, seed=313)
    y3_ref = m3(b)["alpha"]
    o3_z = m3(b, v15_coupling=c3_z, v15_context=ctx3)
    assert torch.equal(o3_z["alpha"], y3_ref), "F3 Step-0 Single-Zero broke exact identity!"
    c3_z.zero_grad(set_to_none=True)
    o3_z["alpha"].square().mean().backward()
    assert (
        c3_z.trunk_w_out.weight.grad is not None
        and torch.isfinite(c3_z.trunk_w_out.weight.grad).all()
        and c3_z.trunk_w_out.weight.grad.abs().sum() > 0
    )
    c3_act = _make_coupling("F3", d, enabled=True, perturb_w_out=0.2)
    m3.zero_grad(set_to_none=True)
    o3_act = m3(b, v15_coupling=c3_act, v15_context=ctx3)
    assert not torch.equal(o3_act["alpha"], y3_ref), "F3 active W_out had zero output effect!"
    dec3 = o3_act["v15_coupling"]["decision"]
    (o3_act["alpha"].square().mean() + dec3.total_loss).backward()
    assert (
        m3.enc_prices.net[1].weight.grad is not None
        and torch.isfinite(m3.enc_prices.net[1].weight.grad).all()
        and m3.enc_prices.net[1].weight.grad.abs().sum() > 0
    )

    # --- F4: TitansCognitiveCore ---
    m4 = TitansCognitiveCore(
        hidden_dim=d, context_dim=12, core_dim=16, thinking_steps=2, use_context_engineer=False
    )
    m4.eval()
    h4 = torch.randn(
        (n_assets, d), generator=torch.Generator().manual_seed(314), requires_grad=True
    )
    ctx4_in = torch.randn((n_assets, 12), generator=torch.Generator().manual_seed(315))
    c4_z = _make_coupling("F4", d, enabled=True, perturb_w_out=0.0)
    ctx4 = _make_context(n_assets, d, seed=316)
    y4_ref, _, _ = m4(h4.detach(), ctx4_in)
    y4_z, _, _ = m4(h4.detach(), ctx4_in, v15_coupling=c4_z, v15_context=ctx4)
    assert torch.equal(y4_z, y4_ref), "F4 Step-0 Single-Zero broke exact identity!"
    c4_z.zero_grad(set_to_none=True)
    y4_z.square().mean().backward()
    assert (
        c4_z.trunk_w_out.weight.grad is not None
        and torch.isfinite(c4_z.trunk_w_out.weight.grad).all()
        and c4_z.trunk_w_out.weight.grad.abs().sum() > 0
    )
    c4_act = _make_coupling("F4", d, enabled=True, perturb_w_out=0.2)
    m4.zero_grad(set_to_none=True)
    y4_act, _, d4 = m4(h4, ctx4_in, v15_coupling=c4_act, v15_context=ctx4)
    assert not torch.equal(y4_act, y4_ref), "F4 active W_out had zero output effect!"
    dec4 = d4["v15_coupling"]["decision"]
    (y4_act.square().mean() + dec4.total_loss).backward()
    assert h4.grad is not None and torch.isfinite(h4.grad).all() and h4.grad.abs().sum() > 0
    assert (
        m4.tool_router.ctx_proj.weight.grad is not None
        and torch.isfinite(m4.tool_router.ctx_proj.weight.grad).all()
    )

    # --- F5: MarsTitanF5ApexAgentic ---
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
    c5_z = _make_coupling("F5", d, enabled=True, perturb_w_out=0.0)
    ctx5 = _make_context(n_assets, d, seed=317)
    m5.reset_memory()
    y5_ref = m5(b)["alpha"]
    m5.reset_memory()
    o5_z = m5(b, v15_coupling=c5_z, v15_context=ctx5)
    assert torch.equal(o5_z["alpha"], y5_ref), "F5 Step-0 Single-Zero broke exact identity!"
    c5_z.zero_grad(set_to_none=True)
    o5_z["alpha"].square().mean().backward()
    assert (
        c5_z.trunk_w_out.weight.grad is not None
        and torch.isfinite(c5_z.trunk_w_out.weight.grad).all()
        and c5_z.trunk_w_out.weight.grad.abs().sum() > 0
    )
    c5_act = _make_coupling("F5", d, enabled=True, perturb_w_out=0.2)
    m5.zero_grad(set_to_none=True)
    m5.reset_memory()
    o5_act = m5(b, v15_coupling=c5_act, v15_context=ctx5)
    assert not torch.equal(o5_act["alpha"], y5_ref), "F5 active W_out had zero output effect!"
    dec5 = o5_act["v15_coupling"]["decision"]
    (o5_act["alpha"].square().mean() + dec5.total_loss).backward()
    assert (
        m5.core.enc_prices.proj.weight.grad is not None
        and torch.isfinite(m5.core.enc_prices.proj.weight.grad).all()
        and m5.core.enc_prices.proj.weight.grad.abs().sum() > 0
    )


# =============================================================================
# 3. Direct Intra-Forward TTT Braking (Exact 0.000e+00 Fast-Weight Freeze)
# =============================================================================


def test_phase2_direct_intra_forward_ttt_braking_all_3_memory_engines() -> None:
    """ttt_lr_scale=0, ttt_momentum_scale=0 freezes fast weights to exact 0.000e+00."""
    ks_freeze = V15KillSwitchSignal(
        ttt_lr_scale=0.0,
        ttt_momentum_scale=0.0,
        gross_exposure_cap=0.0,
        decision_ts_ns=TS_PRE_2024_NS,
    )
    ks_calm = V15KillSwitchSignal(
        ttt_lr_scale=1.0,
        ttt_momentum_scale=1.0,
        gross_exposure_cap=1.0,
        decision_ts_ns=TS_PRE_2024_NS,
    )
    ks_brake = V15KillSwitchSignal(
        ttt_lr_scale=0.25,
        ttt_momentum_scale=0.25,
        gross_exposure_cap=0.5,
        decision_ts_ns=TS_PRE_2024_NS,
    )

    # --- Engine 1: NeuralMemory._write (F1) ---
    nm = NeuralMemory(MemoryConfig(dim=8, depth=1, max_batch=16))
    st0 = nm.initial_state(4)
    obs = torch.randn((4, 1, 8), generator=torch.Generator().manual_seed(401))
    c_f1 = _make_coupling("F1", 8, enabled=True)
    ctx_freeze = V15CouplingContext(killswitch_signal=ks_freeze, as_of_ts_ns=TS_PRE_2024_NS)
    ctx_calm = V15CouplingContext(killswitch_signal=ks_calm, as_of_ts_ns=TS_PRE_2024_NS)
    ctx_brake = V15CouplingContext(killswitch_signal=ks_brake, as_of_ts_ns=TS_PRE_2024_NS)

    st_frozen = nm.update(obs, st0, v15_coupling=c_f1, v15_context=ctx_freeze)
    st_calm = nm.update(obs, st0, v15_coupling=c_f1, v15_context=ctx_calm)
    st_braked = nm.update(obs, st0, v15_coupling=c_f1, v15_context=ctx_brake)
    delta_frozen = (st_frozen.weights[0] - st0.weights[0]).abs().max().item()
    delta_calm = (st_calm.weights[0] - st0.weights[0]).abs().max().item()
    delta_braked = (st_braked.weights[0] - st0.weights[0]).abs().max().item()
    assert delta_frozen == 0.0, f"NeuralMemory freeze leaked {delta_frozen:.3e}"
    assert delta_calm > 0.0
    assert 0.0 < delta_braked < delta_calm

    # --- Engine 2: CausalThreeMemoryBank (F1 / 3MEM_M8 — BOTH Axis-1 M_3 & Axis-2 Banks) ---
    m3 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            hidden_dim=32,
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
            use_fused_blackwell_kernels=False,
        )
    )
    b = _make_mmarrs_batch(8, seed=402)
    c_f1_32 = _make_coupling("F1", 32, enabled=True)
    m3.eval()
    m3.reset_memory()
    # Warm up one calm step so M_3 and B_fast/B_med/B_slow are non-zero before testing freeze!
    o_warm = m3(b)
    st_warm = m3.step_matured(
        o_warm["state"],
        matured_batch=b,
        matured_targets=b["target_returns"],
        v15_coupling=c_f1_32,
        v15_context=ctx_calm,
    )
    mb_before = {k: v.clone() for k, v in st_warm["mem_3_state"].items() if isinstance(v, Tensor)}
    assert mb_before["M_fast"].abs().max().item() > 0.0
    assert mb_before["B_fast"].abs().max().item() > 0.0

    # Frozen step_matured: ALL 3MEM memory tensors MUST have 0.000e+00 delta!
    st_f = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=b["target_returns"] * 3.0,
        v15_coupling=c_f1_32,
        v15_context=ctx_freeze,
    )
    for k in ("M_fast", "M_med", "M_slow", "B_fast", "B_fast_mom", "B_med", "B_slow"):
        diff = (st_f["mem_3_state"][k] - mb_before[k]).abs().max().item()
        assert diff == 0.0, f"3MEM {k} not frozen under KillSwitch: max diff={diff:.3e}"

    # Calm step_matured MUST update!
    st_c = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=b["target_returns"] * 3.0,
        v15_coupling=c_f1_32,
        v15_context=ctx_calm,
    )
    assert (st_c["mem_3_state"]["M_fast"] - mb_before["M_fast"]).abs().max().item() > 0.0
    n_cur = mb_before["B_fast"].shape[0]
    assert (st_c["mem_3_state"]["B_fast"][:n_cur] - mb_before["B_fast"]).abs().max().item() > 0.0

    # --- Engine 3: _OmniContinuumMemoryBank.forward (F5 / OMNI_5FAM) ---
    omni = build_omni_5family_apex(
        market="US", hidden_dim=32, n_horizons=6, n_quantiles=9, max_loops=2, seed=403
    )
    c_f5_32 = _make_coupling("F5", 32, enabled=True)
    h_in = torch.randn((8, 32), generator=torch.Generator().manual_seed(404))
    fm8_omni = torch.full((8,), 17, dtype=torch.int64)
    ctx_calm_omni = V15CouplingContext(
        killswitch_signal=ks_calm, fm8_partition_id=fm8_omni, as_of_ts_ns=TS_PRE_2024_NS
    )
    ctx_freeze_omni = V15CouplingContext(
        killswitch_signal=ks_freeze, fm8_partition_id=fm8_omni, as_of_ts_ns=TS_PRE_2024_NS
    )
    # Warm up one calm step so trace buffers are non-zero
    omni.forward_latent(h_in, update_traces=True, v15_coupling=c_f5_32, v15_context=ctx_calm_omni)
    bank = omni.f1_3mem_continuum
    before_omni = (
        bank.mem_fast_traces.clone(),
        bank.mem_med_traces.clone(),
        bank.mem_slow_traces.clone(),
        bank.mem_step_traces.clone(),
    )
    assert before_omni[0].abs().max().item() > 0.0
    # Frozen step MUST preserve exact 0.000e+00 across ALL 3 traces + step counter!
    omni.forward_latent(
        h_in * 2.5, update_traces=True, v15_coupling=c_f5_32, v15_context=ctx_freeze_omni
    )
    assert torch.equal(bank.mem_fast_traces, before_omni[0])
    assert torch.equal(bank.mem_med_traces, before_omni[1])
    assert torch.equal(bank.mem_slow_traces, before_omni[2])
    assert torch.equal(bank.mem_step_traces, before_omni[3])
    # Calm step MUST advance traces!
    omni.forward_latent(
        h_in * 2.5, update_traces=True, v15_coupling=c_f5_32, v15_context=ctx_calm_omni
    )
    assert not torch.equal(bank.mem_fast_traces, before_omni[0])


# =============================================================================
# 4. F1 Fixes: TitansMAC P1-MAC-7C + MemoryConfig N >= 4,213 Cross-Section Scale
# =============================================================================


def test_phase2_f1_mac_p1_7c_autodiff_and_memory_config_n4213() -> None:
    """F1 TitansMAC auto-preserves diff when state requires grad; MemoryConfig handles N=4213."""
    # P1-MAC-7C: legacy default remains non-differentiable; diff state auto-preserves grads!
    mac = TitansMAC(
        MACConfig(memory=MemoryConfig(dim=8, depth=1, max_batch=32), heads=2, persistent_tokens=2)
    )
    x = torch.randn((4, 2, 8), generator=torch.Generator().manual_seed(501), requires_grad=True)
    st_legacy = mac.initial_state(4)
    out_legacy, st_legacy_next = mac(x, st_legacy)
    assert not out_legacy.requires_grad and not st_legacy_next.memory.weights[0].requires_grad

    st_diff = mac.initial_state(4, differentiable=True)
    # Without passing explicit differentiable=True to mac(), P1-MAC-7C auto-preserves grads!
    out_diff, st_diff_next = mac(x, st_diff)
    assert out_diff.requires_grad and st_diff_next.memory.weights[0].requires_grad
    (out_diff.square().mean() + st_diff_next.memory.weights[0].square().mean()).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

    # N >= 4,213 cross-section scaling via MemoryConfig.for_v15_cross_section
    cfg_large = MemoryConfig.for_v15_cross_section(dim=8, max_batch=16384)
    assert cfg_large.max_batch == 16384
    nm_large = NeuralMemory(cfg_large)
    st_4213 = nm_large.initial_state(4213)
    obs_4213 = torch.randn((4213, 1, 8), generator=torch.Generator().manual_seed(502))
    out_4213 = nm_large.read(obs_4213, st_4213)
    assert out_4213.shape == (4213, 1, 8) and torch.isfinite(out_4213).all()
    # Fail closed above MAX_MEMORY_BATCH_ROWS (16384)
    with pytest.raises(ValueError):
        MemoryConfig.for_v15_cross_section(dim=8, max_batch=16385)


# =============================================================================
# 5. F2 Fixes: Pairwise (re, im) SO(2) Retraction + FP64 Gradcheck + ShrinkPerturb/Soup Block
# =============================================================================


def test_phase2_f2_pairwise_so2_norm_gradcheck_and_euclidean_blocks() -> None:
    """F2 preserves exact ||z_k||_2 == 1.0 pairwise, passes FP64 gradcheck, blocks Euclidean ops."""
    n_assets, n_pairs = 6, 8
    d = 2 * n_pairs
    g = torch.Generator().manual_seed(601)
    angles = torch.randn((n_assets, n_pairs), generator=g, dtype=torch.float64) * 3.0
    z_unit64 = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(n_assets, d)
    delta64 = torch.randn((n_assets, d), generator=g, dtype=torch.float64) * 0.4

    # 1) Exact pairwise ||z_k||_2 == 1.0 in FP64 + FP64 torch.autograd.gradcheck!
    z_ret64 = pairwise_phase_sphere_retract_fp64(z_unit64, delta64)
    pair_norms64 = z_ret64.reshape(n_assets, n_pairs, 2).norm(dim=-1)
    assert torch.allclose(pair_norms64, torch.ones_like(pair_norms64), atol=1e-13, rtol=0.0)
    z_gc = z_unit64[:2, :4].clone().requires_grad_(True)
    d_gc = delta64[:2, :4].clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        pairwise_phase_sphere_retract_fp64, (z_gc, d_gc), eps=1e-6, atol=1e-5
    )

    # 2) V15IntraFamilyCoupling(family_id="F2", preserve_phase_norm=True) preserves ||z_k||_2 == 1
    z_unit32 = z_unit64.to(dtype=torch.float32)
    c_f2 = _make_coupling("F2", d, enabled=True, perturb_w_out=0.35, preserve_phase_norm=True)
    ctx_f2 = _make_context(n_assets, d, seed=602)
    h_out, _ = c_f2.apply_f2_phase_coupling(z_unit32, context=ctx_f2)
    pair_norms32 = h_out.reshape(n_assets, n_pairs, 2).norm(dim=-1)
    assert torch.allclose(pair_norms32, torch.ones_like(pair_norms32), atol=1e-5, rtol=0.0)

    # 3) MultiScaleHolonicPhaseTower rejects preserve_phase_norm=False coupling fail-closed!
    tower = MultiScaleHolonicPhaseTower(preset_f2_holonic_apex(hidden_dim=d, n_galaxies=6))
    c_bad = _make_coupling("F3", d, enabled=True, preserve_phase_norm=False)
    with pytest.raises(ValueError, match="F2_PHASE_COUPLING_REQUIRES_PRESERVE_PHASE_NORM"):
        tower(z_unit32, update_persistence=False, v15_coupling=c_bad, v15_context=ctx_f2)

    # 4) Euclidean shrink_and_perturb AND Euclidean soup MUST fail closed on F2 & OMNI!
    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    )
    omni = build_omni_5family_apex(market="US", hidden_dim=32, max_loops=1, seed=603)
    for f2_mod in (tower, nb, omni):
        with pytest.raises(ValueError, match="F2_SPHERE_MANIFOLD_VIOLATION"):
            shrink_and_perturb(f2_mod, shrink=0.9, perturb=0.01)
        with pytest.raises(ValueError, match="F2_SPHERE_MANIFOLD_VIOLATION"):
            guard_v15_euclidean_soup_not_f2(f2_mod)

    # Plain non-F2 module still works cleanly under shrink_and_perturb & soup guard!
    plain = nn.Sequential(nn.Linear(8, 8), nn.SiLU(), nn.Linear(8, 4))
    guard_v15_euclidean_soup_not_f2(plain)
    rep = shrink_and_perturb(plain, shrink=0.85, perturb=0.01, seed=604)
    assert rep["all_finite"] is True


# =============================================================================
# 6. F3 Fixes: SEAM-VAR-1 + Direct Intra-MoE Router Coupling
# =============================================================================


def test_phase2_f3_seam_var_1_and_direct_moe_router_coupling() -> None:
    """SEAM-VAR-1 places OrthogonalDualPathSymplecticNet under F3; MoE router couples live."""
    assert V15FamilyHookRegistry.resolve_variation_owner("OrthogonalDualPathSymplecticNet") == "F3"
    assert V15FamilyHookRegistry.resolve_variation_owner("DualPathOrthogonalSymplecticNet") == "F3"
    assert V15FamilyHookRegistry.resolve_variation_owner("F3_dual_path_symplectic") == "F3"
    assert V15FamilyHookRegistry.get_spec("F3").preserve_phase_norm is False
    assert (
        "OrthogonalDualPathSymplecticNet"
        not in V15FamilyHookRegistry.get_spec("F2").canonical_model_classes
    )

    # Direct intra-MoE router logit modulation inside HighSNRMoELayer & LoopedCrossAssetTransformer
    n_assets, d, c_dim = 6, 32, 12
    moe = HighSNRMoELayer(
        d, c_dim, n_shared_experts=1, n_routed_experts=4, use_fused_blackwell_kernels=False
    )
    x = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(701), requires_grad=True)
    ctx_t = torch.randn((n_assets, c_dim), generator=torch.Generator().manual_seed(702))
    c_f3 = _make_coupling("F3", d, enabled=True, perturb_w_out=0.25)
    ctx_f3 = _make_context(n_assets, d, seed=703, include_decision=False)

    y_base, _ = moe(x.detach(), ctx_t)
    y_v15, diag_v15 = moe(x, ctx_t, v15_coupling=c_f3, v15_context=ctx_f3)
    assert "v15_moe" in diag_v15
    assert not torch.equal(y_v15, y_base)
    y_v15.square().mean().backward()
    assert (
        c_f3.router_regime_hidden.weight.grad is not None
        and torch.isfinite(c_f3.router_regime_hidden.weight.grad).all()
        and c_f3.router_regime_hidden.weight.grad.abs().sum() > 0
    )

    # Also test LoopedCrossAssetTransformer direct call
    loop_mod = LoopedCrossAssetTransformer(
        d, c_dim, max_loops=2, n_routed_experts=4, use_fused_blackwell_kernels=False
    )
    verifier = FinancialEnergyVerifier(horizons=(1, 2, 5, 10, 21, 63))
    head = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=d,
            prices_dim=16,
            fundamentals_dim=8,
            macro_dim=8,
            news_dim=8,
            charts_dim=8,
            physics_dim=8,
            context_dim=c_dim,
            exposures_dim=6,
            rmt_dim=5,
            max_loops=1,
            use_fused_blackwell_kernels=False,
        )
    ).head
    loop_mod.eval()
    out_loop_ref = loop_mod(x.detach(), ctx_t, head=head, verifier=verifier)
    moe_calls = [0]
    orig_moe_fn = c_f3.apply_moe_regime_coupling

    def _spy_moe(*args: Any, **kwargs: Any) -> Any:
        moe_calls[0] += 1
        return orig_moe_fn(*args, **kwargs)

    c_f3.apply_moe_regime_coupling = _spy_moe  # type: ignore[method-assign]
    x_loop = x.detach().clone().requires_grad_(True)
    try:
        out_loop = loop_mod(
            x_loop,
            ctx_t,
            head=head,
            verifier=verifier,
            v15_coupling=c_f3,
            v15_context=ctx_f3,
        )
    finally:
        c_f3.apply_moe_regime_coupling = orig_moe_fn  # type: ignore[method-assign]
    assert "v15_coupling" in out_loop and torch.isfinite(out_loop["final_hidden"]).all()
    assert not torch.equal(out_loop["final_hidden"], out_loop_ref["final_hidden"])
    # P1-P2A-8: called strictly `max_loops` (2) times, NOT `1 + max_loops` (3), & aux aggregated!
    assert moe_calls[0] == 2, f"Expected max_loops=2 MoE calls, got {moe_calls[0]}"
    assert len(out_loop["v15_coupling"].get("v15_moe_steps", [])) == 2
    assert "moe_aux_loss" in out_loop["v15_coupling"]
    assert torch.isfinite(out_loop["v15_coupling"]["moe_aux_loss"])
    (out_loop["final_hidden"].square().mean() + out_loop["v15_coupling"]["moe_aux_loss"]).backward()
    assert (
        x_loop.grad is not None
        and torch.isfinite(x_loop.grad).all()
        and x_loop.grad.abs().sum() > 0
    )


# =============================================================================
# 7. F4 & [ROI #4] & SEAM-VAR-3: Exact id(param) AGC + W_out=0 Exemption + Muon FP32
# =============================================================================


def test_phase2_roi4_seam_var_3_exact_id_agc_wout_exemption_and_muon_fp32() -> None:
    """Verify SEAM-VAR-3 presets, exact id(param) exclude_f4 AGC, W_out=0 exemption, Muon FP32."""
    # SEAM-VAR-3 presets
    assert APEX_SYNTHESIS_PRESETS["F4_apex_synthesis"]["agc_mode"] == "exclude_f4"
    assert APEX_SYNTHESIS_PRESETS["F5_apex_synthesis"]["agc_mode"] == "exclude_f4"
    assert APEX_SYNTHESIS_PRESETS["3MEM_M8_apex_synthesis"]["agc_mode"] == "exclude_f4"

    # 1) Exact id(param) AGC exclusion on TitansCognitiveCore (F4)
    cog = TitansCognitiveCore(
        hidden_dim=32, context_dim=12, core_dim=16, thinking_steps=2, use_context_engineer=False
    )
    excl_f4 = collect_v15_agc_excluded_param_ids(cog, agc_mode="exclude_f4")
    router_ids = {id(p) for p in cog.tool_router.parameters()}
    assert router_ids.issubset(excl_f4) and len(router_ids) > 0
    for p in cog.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 50.0)
    v15_adaptive_gradient_clip_(cog, agc_mode="exclude_f4", clip_factor=0.01, eps=1e-3)
    # ToolRouter gradients stay 100% UNCLIPPED (exact 50.0), while core_cell huge grads ARE clipped!
    for p in cog.tool_router.parameters():
        assert torch.allclose(p.grad, torch.full_like(p, 50.0), atol=0.0, rtol=0.0)
    assert cog.core_cell.sn_core.weight.grad.abs().max().item() < 1.0

    # 2) Exact id(param) AGC exclusion on OMNI_5FAM (ALL 6 f4_cognitive_router.* params!)
    omni = build_omni_5family_apex(market="US", hidden_dim=32, max_loops=1, seed=801)
    f4_omni_params = list(omni.f4_cognitive_router.parameters())
    assert len(f4_omni_params) == 6
    excl_omni = collect_v15_agc_excluded_param_ids(omni, agc_mode="exclude_f4")
    assert all(id(p) in excl_omni for p in f4_omni_params)
    for p in omni.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 40.0)
    v15_adaptive_gradient_clip_(omni, agc_mode="exclude_f4", clip_factor=0.01, eps=1e-3)
    for p in f4_omni_params:
        assert torch.allclose(p.grad, torch.full_like(p, 40.0), atol=0.0, rtol=0.0)
    assert omni.out_norm.weight.grad.abs().max().item() < 1.0

    # 3) Exact id(param) AGC exclusion on F5 (agentic_tools.* + moe_trunk.moe router)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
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
    excl_f5 = f5.agc_excluded_param_ids()
    assert f5.agentic_tools is not None
    assert all(id(p) in excl_f5 for p in f5.agentic_tools.parameters())

    # 4) Step-0 Single-Zero W_out=0 AGC exemption (NEVER crushed 100,000x at Step-0!)
    coupling = _make_coupling("F3", 32, enabled=True, perturb_w_out=0.0)
    assert torch.equal(coupling.trunk_w_out.weight, torch.zeros_like(coupling.trunk_w_out.weight))
    g_step0 = torch.full_like(coupling.trunk_w_out.weight, 1.0)
    coupling.trunk_w_out.weight.grad = g_step0.clone()
    v15_adaptive_gradient_clip_(
        coupling, agc_mode="all", clip_factor=0.01, eps=1e-3, exempt_single_zero_rows=True
    )
    assert torch.equal(coupling.trunk_w_out.weight.grad, g_step0), (
        "Step-0 Single-Zero W_out=0 gradient was crushed by AGC!"
    )

    # 5) Muon FP32 hard-lock (`use_bf16_ns=False` even if cfg.precision_mode=="bf16_amp")
    m_small = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 8))
    opt = build_sota_optimizer(
        m_small,
        optimizer_type="muon_hybrid",
        cfg=BlackwellRuntimeConfig(precision_mode="bf16_amp"),
    )
    assert isinstance(opt, MuonHybridOptimizer)
    assert all(group["use_bf16_ns"] is False for group in opt.param_groups)
    with pytest.raises(ValueError, match="V15_STRICT_FP32_VIOLATION"):
        MuonHybridOptimizer(m_small, use_bf16_ns=True, strict_v15_fp32=True)


# =============================================================================
# 8. F5 & OMNI_5FAM Fixes: [ROI #1], [ROI #2], [ROI #3], & _ctx_box Checkpoint Leak Fix
# =============================================================================


def test_phase2_f5_and_omni_roi1_unified_horizon_head_and_crypto_market() -> None:
    """[ROI #1]: UnifiedHorizonHead replaces dead cummax with live 19Q grads + CRYPTO F5."""
    n_assets, d = 6, 32
    assert "CRYPTO" in F5_VALID_MARKETS

    # 1) CRYPTO market natively supported in F5; invalid markets still fail closed!
    f5_crypto = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="CRYPTO",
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
    with pytest.raises(ValueError):
        MarsTitanF5Config(market="EU")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MarsTitanF5Config(market="US+CN")  # type: ignore[arg-type]

    # 2) UnifiedHorizonHead(10H x 19Q + ruin) on BOTH F5 and OMNI_5FAM + H_O2O decision bridge
    uh_head = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d))
    b = _make_mmarrs_batch(n_assets, seed=901)
    c_f5 = _make_coupling("F5", d, enabled=True, perturb_w_out=0.2)
    ctx_no_q = _make_context(n_assets, d, seed=902, include_decision=False)

    f5_crypto.zero_grad(set_to_none=True)
    uh_head.zero_grad(set_to_none=True)
    o_f5 = f5_crypto(
        b,
        v15_coupling=c_f5,
        v15_context=ctx_no_q,
        v15_unified_horizon_head=uh_head,
    )
    ho_f5 = o_f5["v15_horizon_output"]
    q_f5 = o_f5["quantiles"]
    assert q_f5.shape[-1] == 19
    assert (q_f5[..., 1:] > q_f5[..., :-1]).all(), "UnifiedHorizonHead quantiles crossed!"
    dec_f5 = o_f5["v15_coupling"]["decision"]
    assert dec_f5.weights.shape == (n_assets,)
    # Check live gradients on ALL 19 quantiles + H_O2O decision backprop into F5 backbone!
    q_f5.retain_grad()
    loss_f5 = (q_f5 * torch.linspace(-1.0, 1.0, 19)).sum() + dec_f5.total_loss + ho_f5.p_ruin.mean()
    loss_f5.backward()
    assert q_f5.grad is not None and (q_f5.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert (
        f5_crypto.core.enc_prices.proj.weight.grad is not None
        and f5_crypto.core.enc_prices.proj.weight.grad.abs().sum() > 0
    )

    # OMNI_5FAM replacing dead torch.cummax at L1040!
    omni = build_omni_5family_apex(market="CRYPTO", hidden_dim=d, max_loops=2, seed=903)
    uh_omni = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d))
    h_omni = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(904))
    o_omni = omni.forward_latent(
        h_omni,
        update_traces=False,
        v15_coupling=c_f5,
        v15_context=ctx_no_q,
        v15_unified_horizon_head=uh_omni,
    )
    q_omni = o_omni["quantiles"]
    ho_omni = o_omni["v15_horizon_output"]
    assert q_omni.shape == (n_assets, len(ho_omni.horizon_names), 19)
    assert (q_omni[..., 1:] > q_omni[..., :-1]).all()
    o2o_pos = ho_omni.slot_index("H_O2O")
    assert ho_omni.horizon_names[o2o_pos] == "H_O2O"
    assert int(ho_omni.horizon_slots_12[o2o_pos].value) == 7
    dec_omni = o_omni["v15_coupling"]["decision"]
    q_omni.retain_grad()
    (q_omni.square().sum() + dec_omni.total_loss).backward()
    assert q_omni.grad is not None and (q_omni.grad.abs().sum(dim=(0, 1)) > 0).all()
    assert (
        omni.f4_cognitive_router.router_gate.weight.grad is not None
        and omni.f4_cognitive_router.router_gate.weight.grad.abs().sum() > 0
    )


def test_phase2_f5_roi2_dr_grpo_variance_floor_and_strict_oof_gate() -> None:
    """[ROI #2]: Dr. GRPO adv_std.clamp_min(0.005) prevents 1e-6 explosion + strict < t OOF."""
    block = AgenticToolConsensusBlock(hidden_dim=16, context_dim=12, n_horizons=6, market="CRYPTO")
    block.train()
    g = torch.Generator().manual_seed(1001)
    base = torch.randn((32, 1), generator=g, dtype=torch.float32)
    # Near-identical specialists (tiny 1e-6 perturbation -> raw_adv std ~ 1e-7 << 0.005)
    sa = base.expand(32, 6) + 1e-6 * torch.randn((32, 6), generator=g, dtype=torch.float32)
    y = torch.randn(32, generator=g, dtype=torch.float32)

    # Strict OOF & < t causality gates MUST fail closed!
    with pytest.raises(ValueError, match="GRPO_LOTO_OOF_VIOLATION"):
        block.update_grpo_loto_prior(sa, y, is_oof=False)
    with pytest.raises(ValueError, match="GRPO_LOTO_CAUSALITY_VIOLATION"):
        block.update_grpo_loto_prior(
            sa, y, matured_at_ts_ns=TS_PRE_2024_NS, decision_ts_ns=TS_PRE_2024_NS, is_oof=True
        )
    with pytest.raises(ValueError, match="GRPO_LOTO_CAUSALITY_VIOLATION"):
        block.update_grpo_loto_prior(
            sa, y, matured_at_ts_ns=TS_PRE_2024_NS + 1, decision_ts_ns=TS_PRE_2024_NS, is_oof=True
        )

    # Valid strictly matured (< t) OOF update: Dr. GRPO 0.005 floor prevents clip explosion!
    bias = block.update_grpo_loto_prior(
        sa,
        y,
        adv_std_floor=0.005,
        matured_at_ts_ns=TS_PRE_2024_NS - 1,
        decision_ts_ns=TS_PRE_2024_NS,
        is_oof=True,
    )
    assert bias.abs().max().item() < 0.01, (
        f"Dr. GRPO floor failed to prevent noise amplification: max |bias|={bias.abs().max():.4f}"
    )


def test_phase2_omni_roi3_killswitch_gross_floor_reconciliation() -> None:
    """[ROI #3]: effective_gross_floor = min(0.65, killswitch_sig.gross_exposure_cap)."""
    n_assets, d = 8, 32
    omni = build_omni_5family_apex(market="US", hidden_dim=d, max_loops=2, seed=1101)
    omni.eval()
    c_f5 = _make_coupling("F5", d, enabled=True)
    h_in = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(1102))

    fm8_us = torch.full((n_assets,), 17, dtype=torch.int64)
    # 1) Calm KillSwitch (cap=1.0) -> preserves HARD_GROSS_FLOOR_MIN=0.65
    ctx_calm = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=1.0, decision_ts_ns=TS_PRE_2024_NS
        ),
        fm8_partition_id=fm8_us,
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    o_calm = omni.forward_latent(h_in, update_traces=False, v15_coupling=c_f5, v15_context=ctx_calm)
    assert o_calm["diagnostics"]["omni_gross_floor"] == pytest.approx(HARD_GROSS_FLOOR_MIN)
    assert o_calm["apex_gross_exposure"].item() >= HARD_GROSS_FLOOR_MIN - 1e-6

    # 2) Half-cap KillSwitch (cap=0.30) -> effective_gross_floor=0.30, exposure <= 0.30
    ctx_half = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=0.30, decision_ts_ns=TS_PRE_2024_NS
        ),
        fm8_partition_id=fm8_us,
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    o_half = omni.forward_latent(h_in, update_traces=False, v15_coupling=c_f5, v15_context=ctx_half)
    assert o_half["diagnostics"]["omni_gross_floor"] == pytest.approx(0.30)
    assert o_half["apex_gross_exposure"].item() <= 0.30 + 1e-6

    # 3) Crisis KillSwitch halt (cap=0.0) -> literal 0.0 gross exposure!
    ctx_zero = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=0.0, decision_ts_ns=TS_PRE_2024_NS
        ),
        fm8_partition_id=fm8_us,
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    o_zero = omni.forward_latent(h_in, update_traces=False, v15_coupling=c_f5, v15_context=ctx_zero)
    assert o_zero["diagnostics"]["omni_gross_floor"] == 0.0
    assert o_zero["apex_gross_exposure"].item() == 0.0


def test_phase2_f5_ctx_box_zero_leak_normal_exception_and_checkpoint() -> None:
    """F5 _ctx_box/_z_losses/_holonic_diags retain 0 live tensors on normal/error/checkpoint."""
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_holonic",
        market="US",
        hidden_dim=32,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=2,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        use_fused_blackwell_kernels=False,
    )
    f5.train()
    b = _make_mmarrs_batch(8, seed=1201)

    def _assert_clean() -> None:
        assert len(f5.moe_trunk._ctx_box) == 0
        assert len(f5.moe_trunk._z_losses) == 0
        assert len(f5.moe_trunk._load_ratios) == 0
        assert len(f5.f5_head._last_coherence) == 0
        assert len(f5.f5_head._holonic_diags) == 0
        assert len(f5.f5_head._step_mod_mask) == 0

    # 1) Normal forward + backward
    o = f5(b)
    _assert_clean()
    (o["alpha"].square().mean() + o["router_z_loss"] + o["holonic_loss"]).backward()
    _assert_clean()

    # 2) Forced exception inside core.forward_session -> finally MUST leave 0 retained tensors!
    orig_core_fwd = f5.core.forward_session

    def _boom(*args, **kwargs):
        raise RuntimeError("synthetic_boom")

    f5.core.forward_session = _boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="synthetic_boom"):
            f5(b)
    finally:
        f5.core.forward_session = orig_core_fwd  # type: ignore[method-assign]
    _assert_clean()

    # 3) torch.utils.checkpoint around F5 forward AND direct moe_trunk checkpoint recomputation!
    p_req = b["prices"].clone().requires_grad_(True)

    def _ckpt_fn(p_in: Tensor) -> Tensor:
        b_loc = dict(b)
        b_loc["prices"] = p_in
        return f5(b_loc)["alpha"]

    y_ckpt = torch_checkpoint(_ckpt_fn, p_req, use_reentrant=False)
    _assert_clean()
    y_ckpt.square().mean().backward()
    _assert_clean()
    assert p_req.grad is not None and torch.isfinite(p_req.grad).all()

    # P1-B6P2B-1: copy.deepcopy & pickle round-trip must succeed cleanly!
    import copy
    import gc
    import pickle
    import weakref

    f5.eval()
    f5_dc = copy.deepcopy(f5)
    assert set(f5_dc.state_dict().keys()) == set(f5.state_dict().keys())
    for _sk, _sv in f5.state_dict().items():
        assert torch.equal(f5_dc.state_dict()[_sk], _sv)
    assert torch.isfinite(f5_dc(b)["alpha"]).all()
    moe_dc = copy.deepcopy(f5.moe_trunk)
    head_dc = copy.deepcopy(f5.f5_head)
    moe_pk = pickle.loads(pickle.dumps(f5.moe_trunk))
    head_pk = pickle.loads(pickle.dumps(f5.f5_head))
    u_pk = torch.randn((8, 32), generator=torch.Generator().manual_seed(12011))
    assert torch.equal(moe_dc(u_pk), f5.moe_trunk(u_pk))
    assert torch.equal(moe_pk(u_pk), f5.moe_trunk(u_pk))
    ref_h_alpha = f5.f5_head(u_pk)["alpha"]
    assert torch.equal(head_dc(u_pk)["alpha"], ref_h_alpha)
    assert torch.equal(head_pk(u_pk)["alpha"], ref_h_alpha)

    # Also test inner checkpoint INSIDE step_scope (recomputation runs AFTER step_scope exits!)
    # across BOTH use_reentrant=False and True with freshly allocated tensor `u + 0.1`!
    f5.eval()
    g_ck = torch.Generator().manual_seed(1202)
    u_base = torch.randn((8, 32), generator=g_ck)
    ctx_base = torch.randn((8, 12), generator=g_ck) * 2.5 + 1.0
    exp_base = torch.randn((8, 6), generator=g_ck)
    rmt_base = torch.randn((8, 5), generator=g_ck)

    u_ref = u_base.clone().requires_grad_(True)
    with f5.moe_trunk.step_scope(ctx_base, exp_base, rmt_base):
        y_ref_m = f5.moe_trunk(u_ref + 0.1)
    y_ref_m.square().mean().backward()
    assert u_ref.grad is not None

    for ur in (False, True):
        u_ck = u_base.clone().requires_grad_(True)
        ctx_live = ctx_base.clone()
        wr_ctx = weakref.ref(ctx_live)
        with f5.moe_trunk.step_scope(ctx_live, exp_base, rmt_base):
            y_ck_m = torch_checkpoint(lambda a: f5.moe_trunk(a + 0.1), u_ck, use_reentrant=ur)
        del ctx_live
        _assert_clean()
        assert torch.equal(y_ck_m, y_ref_m), f"use_reentrant={ur} fwd drift!"
        y_ck_m.square().mean().backward()
        _assert_clean()
        assert u_ck.grad is not None
        assert torch.equal(u_ck.grad, u_ref.grad), (
            f"use_reentrant={ur} inner-checkpoint grad drift: "
            f"{(u_ck.grad - u_ref.grad).abs().max().item():.3e}"
        )
        del y_ck_m
        gc.collect()
        assert wr_ctx() is None, f"use_reentrant={ur} leaked ctx tensor after backward!"

    # Same inner-checkpoint parity & GC verification on f5_head (holonic modality_mask scope)
    mm_base = torch.tensor(
        [[1.0, 0.0, 1.0, 0.0, 1.0]] * 4 + [[0.0, 1.0, 0.0, 1.0, 0.0]] * 4, dtype=torch.float32
    )
    h_ref = u_base.clone().requires_grad_(True)
    assert f5.f5_head.holonic_tower is not None
    f5.f5_head.holonic_tower.reset_memory()
    with f5.f5_head.step_scope(mm_base):
        yh_ref = f5.f5_head(h_ref + 0.05)["alpha"]
    yh_ref.square().mean().backward()
    assert h_ref.grad is not None
    for ur in (False, True):
        h_ck = u_base.clone().requires_grad_(True)
        mm_live = mm_base.clone()
        wr_mm = weakref.ref(mm_live)
        f5.f5_head.holonic_tower.reset_memory()
        with f5.f5_head.step_scope(mm_live):
            yh_ck = torch_checkpoint(
                lambda a: f5.f5_head(a + 0.05)["alpha"], h_ck, use_reentrant=ur
            )
        del mm_live
        yh_ck.square().mean().backward()
        assert h_ck.grad is not None and torch.equal(h_ck.grad, h_ref.grad)
        del yh_ck
        gc.collect()
        assert wr_mm() is None, f"f5_head use_reentrant={ur} leaked mod_mask after backward!"

    # Exception mid-forward inside step_scope must immediately release ctx_live
    ctx_err = ctx_base.clone()
    wr_err = weakref.ref(ctx_err)
    with pytest.raises(RuntimeError, match="inner_scope_boom"):
        with f5.moe_trunk.step_scope(ctx_err, exp_base, rmt_base):
            _ = torch_checkpoint(
                f5.moe_trunk, u_base.clone().requires_grad_(True), use_reentrant=False
            )
            raise RuntimeError("inner_scope_boom")
    del ctx_err
    gc.collect()
    assert wr_err() is None, "Leaked ctx tensor after exception inside step_scope!"


# =============================================================================
# 9. Optional B8 FactorConditionedProjectionBridge Across ALL 5 Families (F1..F5)
# =============================================================================


def test_phase2_b8_factor_bridge_integration_all_5_families() -> None:
    """B8 FactorConditionedProjectionBridge: enabled=False=>0, W_out=0=>0, live grads + F2 SO(2)."""
    n_assets, d, f_dim = 6, 32, 6
    factors = torch.randn((n_assets, f_dim), generator=torch.Generator().manual_seed(1301))
    f_mask = torch.ones((n_assets, f_dim), dtype=torch.int8)
    b = _make_mmarrs_batch(n_assets, seed=1302)

    # F2 pairwise SO(2) preservation through apply_v15_optional_factor_bridge
    angles = torch.randn((n_assets, d // 2), generator=torch.Generator().manual_seed(1303))
    z_unit = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(n_assets, d)
    br_f2_off = _make_factor_bridge("F2", d, f_dim, enabled=False, perturb_w_out=0.3)
    br_f2_z = _make_factor_bridge("F2", d, f_dim, enabled=True, perturb_w_out=0.0)
    br_f2_act = _make_factor_bridge("F2", d, f_dim, enabled=True, perturb_w_out=0.3)
    assert torch.equal(
        apply_v15_optional_factor_bridge(z_unit, br_f2_off, factors, preserve_phase_norm=True),
        z_unit,
    )
    assert torch.allclose(
        apply_v15_optional_factor_bridge(z_unit, br_f2_z, factors, preserve_phase_norm=True),
        z_unit,
        atol=1e-6,
        rtol=0.0,
    )
    z_br = apply_v15_optional_factor_bridge(
        z_unit, br_f2_act, factors, factor_mask=f_mask, preserve_phase_norm=True
    )
    assert torch.allclose(
        z_br.reshape(n_assets, d // 2, 2).norm(dim=-1),
        torch.ones((n_assets, d // 2)),
        atol=1e-5,
        rtol=0.0,
    )

    # Live end-to-end B8 bridge inside real F1, F2 (Holonic + NeuroBrain), F3, F4, F5 (OMNI)
    m_f1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    )
    m_f2_holo = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=d, preserve_phase_norm=True)
    ).eval()
    m_f2_nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    ).eval()
    m_f3 = MMARRSTitan(
        MMARRSConfig(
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
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    )
    m_f4 = TitansCognitiveCore(
        hidden_dim=d, context_dim=12, core_dim=16, thinking_steps=1, use_context_engineer=False
    )
    m_f5 = build_omni_5family_apex(market="US", hidden_dim=d, max_loops=1, seed=1304)

    for fid, fn in (
        (
            "F1",
            lambda br: m_f1(b, v15_factor_bridge=br, v15_factors=factors, v15_factor_mask=f_mask)[
                "alpha"
            ],
        ),
        (
            "F2",
            lambda br: m_f2_holo(
                z_unit,
                update_persistence=False,
                v15_factor_bridge=br,
                v15_factors=factors,
                v15_factor_mask=f_mask,
            )[0],
        ),
        (
            "F2",
            lambda br: m_f2_nb(
                b, v15_factor_bridge=br, v15_factors=factors, v15_factor_mask=f_mask
            )["alpha"],
        ),
        (
            "F3",
            lambda br: m_f3(b, v15_factor_bridge=br, v15_factors=factors, v15_factor_mask=f_mask)[
                "alpha"
            ],
        ),
        (
            "F4",
            lambda br: m_f4(
                z_unit,
                b["high_snr_context"],
                v15_factor_bridge=br,
                v15_factors=factors,
                v15_factor_mask=f_mask,
            )[0],
        ),
        (
            "F5",
            lambda br: m_f5.forward_latent(
                z_unit,
                update_traces=False,
                v15_factor_bridge=br,
                v15_factors=factors,
                v15_factor_mask=f_mask,
            )["alpha"],
        ),
    ):
        br_off = _make_factor_bridge(fid, d, f_dim, enabled=False, perturb_w_out=0.25)
        br_act = _make_factor_bridge(fid, d, f_dim, enabled=True, perturb_w_out=0.25)
        m_f1.reset_memory()
        m_f5.reset_memory()
        y_none = fn(None)
        m_f1.reset_memory()
        m_f5.reset_memory()
        y_off = fn(br_off)
        assert torch.equal(y_none, y_off), f"{fid} disabled B8 bridge drifted!"
        m_f1.reset_memory()
        m_f5.reset_memory()
        y_act = fn(br_act)
        assert not torch.equal(y_none, y_act)
        br_act.zero_grad(set_to_none=True)
        y_act.square().mean().backward()
        assert (
            br_act.fc1.weight.grad is not None
            and torch.isfinite(br_act.fc1.weight.grad).all()
            and br_act.fc1.weight.grad.abs().sum() > 0
        )


# =============================================================================
# 10. #1934 Strict FP32/FP64 Rejection + Deterministic Hypothesis + Untouched Legacy Files
# =============================================================================


def test_phase2_1934_strict_fp32_rejects_bf16_fp16_autocast_across_all_5_families() -> None:
    """#1934: Active V15 hooks reject BF16, FP16, and active autocast across F1..F5."""
    n_assets, d = 4, 32
    b32 = _make_mmarrs_batch(n_assets, seed=1401)
    b_bf16 = {
        k: (v.to(dtype=torch.bfloat16) if v.is_floating_point() else v) for k, v in b32.items()
    }
    h_fp16 = torch.randn((n_assets, d), dtype=torch.float16)
    h_fp32 = torch.randn((n_assets, d), dtype=torch.float32)

    m_f1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    )
    m_f2 = MultiScaleHolonicPhaseTower(HolonicMultiScaleConfig(hidden_dim=d, n_galaxies=6))
    m_f3 = MMARRSTitan(
        MMARRSConfig(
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
            use_fused_blackwell_kernels=False,
        )
    )
    m_f4 = TitansCognitiveCore(
        hidden_dim=d, context_dim=12, core_dim=16, thinking_steps=1, use_context_engineer=False
    )
    m_f5 = build_omni_5family_apex(market="US", hidden_dim=d, max_loops=1, seed=1402)

    c1 = _make_coupling("F1", d, enabled=True)
    c2 = _make_coupling("F2", d, enabled=True, preserve_phase_norm=True)
    c3 = _make_coupling("F3", d, enabled=True)
    c4 = _make_coupling("F4", d, enabled=True)
    c5 = _make_coupling("F5", d, enabled=True)

    # Reject BF16/FP16 inputs
    with pytest.raises((TypeError, RuntimeError)):
        m_f1(b_bf16, v15_coupling=c1)
    with pytest.raises((TypeError, RuntimeError)):
        m_f2(h_fp16, update_persistence=False, v15_coupling=c2)
    with pytest.raises((TypeError, RuntimeError)):
        m_f3(b_bf16, v15_coupling=c3)
    with pytest.raises((TypeError, RuntimeError)):
        m_f4(h_fp16, b32["high_snr_context"], v15_coupling=c4)
    with pytest.raises((TypeError, RuntimeError)):
        m_f5.forward_latent(h_fp16, update_traces=False, v15_coupling=c5)

    # Reject active torch.amp.autocast
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises((TypeError, RuntimeError)):
            m_f1(b32, v15_coupling=c1)
        with pytest.raises((TypeError, RuntimeError)):
            m_f2(h_fp32, update_persistence=False, v15_coupling=c2)
        with pytest.raises((TypeError, RuntimeError)):
            m_f3(b32, v15_coupling=c3)
        with pytest.raises((TypeError, RuntimeError)):
            m_f4(h_fp32, b32["high_snr_context"], v15_coupling=c4)
        with pytest.raises((TypeError, RuntimeError)):
            m_f5.forward_latent(h_fp32, update_traces=False, v15_coupling=c5)


@settings(derandomize=True, max_examples=15, deadline=None, database=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    n_assets=st.integers(min_value=2, max_value=6),
    ks_cap=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_phase2_hypothesis_f2_so2_exact_norm_and_omni_ks_floor_law(
    seed: int, n_assets: int, ks_cap: float
) -> None:
    """Deterministic Hypothesis: exact pairwise SO(2) norm & live OMNI KillSwitch gross-floor."""
    g = torch.Generator().manual_seed(seed)
    n_pairs = 6
    angles = torch.randn((n_assets, n_pairs), generator=g, dtype=torch.float64) * 4.0
    z_unit = torch.stack((torch.cos(angles), torch.sin(angles)), dim=-1).reshape(
        n_assets, 2 * n_pairs
    )
    delta = torch.randn((n_assets, 2 * n_pairs), generator=g, dtype=torch.float64) * 2.0
    out = pairwise_phase_sphere_retract_fp64(z_unit, delta)
    norms = out.reshape(n_assets, n_pairs, 2).norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-13, rtol=0.0)

    # Live OMNI KillSwitch gross-floor law: effective_gross_floor == min(0.65, ks_cap)
    omni = build_omni_5family_apex(market="US", hidden_dim=32, max_loops=1, seed=seed % 997 + 1)
    omni.eval()
    c_f5 = _make_coupling("F5", 32, enabled=True)
    h_in = torch.randn((n_assets, 32), generator=g, dtype=torch.float32)
    ctx_ks = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            gross_exposure_cap=ks_cap, decision_ts_ns=TS_PRE_2024_NS
        ),
        fm8_partition_id=torch.full((n_assets,), 17, dtype=torch.int64),
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    o = omni.forward_latent(h_in, update_traces=False, v15_coupling=c_f5, v15_context=ctx_ks)
    expected_gf = min(HARD_GROSS_FLOOR_MIN, float(ks_cap))
    assert o["diagnostics"]["omni_gross_floor"] == pytest.approx(expected_gf, abs=1e-12)
    exp_val = float(o["apex_gross_exposure"].item())
    if ks_cap == 0.0:
        assert exp_val == 0.0
    else:
        assert expected_gf - 1e-5 <= exp_val <= ks_cap + 1e-5


def test_phase2_fm8_cross_market_isolation_on_coupled_real_models() -> None:
    """Shocking Partition B (CN) produces literal 0.000e+00 bleed on Partition A (US)."""
    n_a, n_b, d = 3, 3, 32
    n_tot = n_a + n_b
    g = torch.Generator().manual_seed(1501)
    h = torch.randn((n_tot, d), generator=g, dtype=torch.float32)
    part_ids = torch.tensor([17] * n_a + [35] * n_b, dtype=torch.int64)
    e_law_1 = torch.randn((n_tot, 4), generator=g, dtype=torch.float32)
    e_law_2 = e_law_1.clone()
    e_law_2[n_a:] = e_law_2[n_a:] * 7.5 + 3.0  # Huge shock ONLY on Partition B!
    g_msg_1 = torch.randn((n_tot, d), generator=g, dtype=torch.float32)
    g_msg_2 = g_msg_1.clone()
    g_msg_2[n_a:] = g_msg_2[n_a:] * -5.0 + 2.0

    for family_id in ("F1", "F2", "F3", "F4", "F5"):
        c = _make_coupling(family_id, d, enabled=True, perturb_w_out=0.25)
        ctx1 = V15CouplingContext(
            e_law=e_law_1,
            graph_messages=g_msg_1,
            fm8_partition_id=part_ids,
            as_of_ts_ns=TS_PRE_2024_NS,
        )
        ctx2 = V15CouplingContext(
            e_law=e_law_2,
            graph_messages=g_msg_2,
            fm8_partition_id=part_ids,
            as_of_ts_ns=TS_PRE_2024_NS,
        )
        h1, _ = c(h, context=ctx1)
        h2, _ = c(h, context=ctx2)
        assert torch.equal(h1[:n_a], h2[:n_a]), f"{family_id} leaked Partition B shock into A!"
        assert not torch.equal(h1[n_a:], h2[n_a:]), f"{family_id} Partition B shock was inert!"

    # REAL-MODEL FM-8 cross-market isolation (P0-P2A-3, P2-P2A-14, P2-B6P2B-2):
    # Shocking Partition B (CRYPTO=52) yields literal 0.000e+00 bleed on Partition A (US=17)!
    from mars_titan.models.mmarrs.multimodal_frontier_sota import (
        attach_multimodal_frontier_to_model,
    )

    p_mix = torch.tensor([17] * n_a + [52] * n_b, dtype=torch.int64)
    b_a = _make_mmarrs_batch(n_tot, seed=1509)
    b_b = {k: (v.clone() if isinstance(v, Tensor) else v) for k, v in b_a.items()}
    for k_sh in ("prices", "fundamentals", "physics_v4", "exposures"):
        if k_sh in b_b and isinstance(b_b[k_sh], Tensor):
            b_b[k_sh][n_a:] = b_b[k_sh][n_a:] * 19.0 + 42.0

    # F1 3MEM: _preprocess_cross_section(zscore), _encode_pre_memory, CompactQuantToolAdapter
    m3_iso = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_f4_quant_tool_adapter=True,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    za_f1 = m3_iso._preprocess_cross_section(
        b_a["prices"], apply_gaussian_rank=False, fm8_partition_ids=p_mix
    )
    zb_f1 = m3_iso._preprocess_cross_section(
        b_b["prices"], apply_gaussian_rank=False, fm8_partition_ids=p_mix
    )
    assert torch.equal(za_f1[:n_a], zb_f1[:n_a]), "3MEM zscore fallback leaked CRYPTO->US!"
    ea_f1, *_ = m3_iso._encode_pre_memory(b_a, fm8_partition_ids=p_mix)
    eb_f1, *_ = m3_iso._encode_pre_memory(b_b, fm8_partition_ids=p_mix)
    assert torch.equal(ea_f1[:n_a], eb_f1[:n_a]), "3MEM _encode_pre_memory leaked CRYPTO->US!"
    assert not torch.equal(ea_f1[n_a:], eb_f1[n_a:])
    assert m3_iso.quant_tool_adapter is not None
    ta_f1, _ = m3_iso.quant_tool_adapter(
        ea_f1,
        ctx=b_a["high_snr_context"],
        exposures=b_a["exposures"],
        fm8_partition_ids=p_mix,
    )
    tb_f1, _ = m3_iso.quant_tool_adapter(
        eb_f1,
        ctx=b_b["high_snr_context"],
        exposures=b_b["exposures"],
        fm8_partition_ids=p_mix,
    )
    assert torch.equal(ta_f1[:n_a], tb_f1[:n_a]), "CompactQuantToolAdapter leaked CRYPTO->US!"
    assert not torch.equal(ta_f1[n_a:], tb_f1[n_a:])

    # P2-B6P2B-2: attached multimodal_frontier _wrapped_encode_pre_memory zscore clip
    mm_handle = attach_multimodal_frontier_to_model(m3_iso, family="F1")
    try:
        m3_iso.eval()
        ma_f1, *_ = m3_iso._encode_pre_memory(b_a, fm8_partition_ids=p_mix)
        mb_f1, *_ = m3_iso._encode_pre_memory(b_b, fm8_partition_ids=p_mix)
        assert torch.equal(ma_f1[:n_a], mb_f1[:n_a]), (
            "multimodal_frontier _wrapped_encode_pre_memory leaked CRYPTO->US!"
        )
        assert not torch.equal(ma_f1[n_a:], mb_f1[n_a:])
    finally:
        mm_handle.detach()

    # F3 MMARRSTitan: zscore fallback + batch["fm8_partition_ids"] forwarded into cognitive_core
    m_f3_iso = MMARRSTitan(
        MMARRSConfig(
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
            use_looped_transformer=True,
            use_fused_blackwell_kernels=True,
        )
    ).eval()
    z3a = m_f3_iso._preprocess_cross_section(
        b_a["prices"], apply_gaussian_rank=False, fm8_partition_ids=p_mix
    )
    z3b = m_f3_iso._preprocess_cross_section(
        b_b["prices"], apply_gaussian_rank=False, fm8_partition_ids=p_mix
    )
    assert torch.equal(z3a[:n_a], z3b[:n_a]), "MMARRSTitan zscore fallback leaked CRYPTO->US!"
    b_with_fm8 = dict(b_a)
    b_with_fm8["fm8_partition_ids"] = p_mix
    c3_iso = _make_coupling("F3", d, enabled=True, perturb_w_out=0.1)
    ctx_no_fm8 = V15CouplingContext(as_of_ts_ns=TS_PRE_2024_NS)
    seen_rec_fm8: list[Tensor | None] = []
    orig_rec = m_f3_iso.recursive_core.forward

    def _spy_rec(*args: Any, **kwargs: Any) -> Any:
        _vc = kwargs.get("v15_context")
        seen_rec_fm8.append(getattr(_vc, "fm8_partition_id", None) if _vc is not None else None)
        return orig_rec(*args, **kwargs)

    m_f3_iso.recursive_core.forward = _spy_rec  # type: ignore[method-assign]
    try:
        m_f3_iso(b_with_fm8, v15_coupling=c3_iso, v15_context=ctx_no_fm8)
    finally:
        m_f3_iso.recursive_core.forward = orig_rec  # type: ignore[method-assign]
    assert len(seen_rec_fm8) == 1 and seen_rec_fm8[0] is not None
    assert torch.equal(seen_rec_fm8[0], p_mix)

    # F2 StandaloneHolographicBrainModel: LGN dual rank transform zero bleed
    m_f2_iso = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    ).eval()
    la_f2, _ = m_f2_iso._encode_modalities(b_a, fm8_partition_ids=p_mix)
    lb_f2, _ = m_f2_iso._encode_modalities(b_b, fm8_partition_ids=p_mix)
    assert torch.equal(la_f2[:n_a], lb_f2[:n_a]), "NeuroBrain _encode_modalities leaked CRYPTO->US!"
    assert not torch.equal(la_f2[n_a:], lb_f2[n_a:])


def test_phase2_f1_titans_mac_active_coupling_and_b8_bridge() -> None:
    """TitansMAC active v15_coupling (Step-0 W_out=0 + live grads) + B8 factor bridge."""
    n_assets, d = 6, 16
    mac = TitansMAC(
        MACConfig(memory=MemoryConfig(dim=d, depth=1, max_batch=32), heads=2, persistent_tokens=2)
    )
    x = torch.randn((n_assets, 2, d), generator=torch.Generator().manual_seed(1601))
    st0 = mac.initial_state(n_assets, differentiable=True)
    y_ref, _ = mac(x, st0, differentiable=True)
    y_ref_qk, _ = mac(x, st0, differentiable=True, v15_qk_norm=True)

    c_z = _make_coupling("F1", d, enabled=True, perturb_w_out=0.0)
    c_act = _make_coupling("F1", d, enabled=True, perturb_w_out=0.25)
    ctx = _make_context(n_assets, d, seed=1602, include_decision=False)

    # With active v15_coupling, QK-Norm (#2243) engages by default and W_out=0 gives exact identity
    y_z_qk, _ = mac(
        x, mac.initial_state(n_assets, v15_coupling=c_z), v15_coupling=c_z, v15_context=ctx
    )
    assert torch.equal(y_z_qk, y_ref_qk), "TitansMAC QK-Norm Step-0 W_out=0 broke exact identity!"
    # With v15_qk_norm=False, W_out=0 matches legacy V14 un-normalized attention bit-for-bit
    y_z_raw, _ = mac(
        x,
        mac.initial_state(n_assets, v15_coupling=c_z),
        v15_coupling=c_z,
        v15_context=ctx,
        v15_qk_norm=False,
    )
    assert torch.equal(y_z_raw, y_ref), "TitansMAC raw Step-0 W_out=0 broke exact identity!"

    mac.zero_grad(set_to_none=True)
    c_act.zero_grad(set_to_none=True)
    y_act, st_act = mac(
        x, mac.initial_state(n_assets, v15_coupling=c_act), v15_coupling=c_act, v15_context=ctx
    )
    assert not torch.equal(y_act, y_ref)
    assert y_act.requires_grad and st_act.memory.weights[0].requires_grad
    y_act.square().mean().backward()
    assert (
        mac.query_projection.weight.grad is not None
        and torch.isfinite(mac.query_projection.weight.grad).all()
        and mac.query_projection.weight.grad.abs().sum() > 0
    )
    assert (
        mac.memory.key_projection.weight.grad is not None
        and torch.isfinite(mac.memory.key_projection.weight.grad).all()
        and mac.memory.key_projection.weight.grad.abs().sum() > 0
    )

    # B8 factor bridge on TitansMAC
    factors = torch.randn((n_assets, 6), generator=torch.Generator().manual_seed(1603))
    br_off = _make_factor_bridge("F1", d, 6, enabled=False, perturb_w_out=0.25)
    br_act = _make_factor_bridge("F1", d, 6, enabled=True, perturb_w_out=0.25)
    y_br_off, _ = mac(
        x,
        mac.initial_state(n_assets, differentiable=True),
        differentiable=True,
        v15_factor_bridge=br_off,
        v15_factors=factors,
    )
    assert torch.equal(y_br_off, y_ref)
    br_act.zero_grad(set_to_none=True)
    y_br_act, _ = mac(x, mac.initial_state(n_assets), v15_factor_bridge=br_act, v15_factors=factors)
    assert not torch.equal(y_br_act, y_ref)
    y_br_act.square().mean().backward()
    assert br_act.fc1.weight.grad is not None and br_act.fc1.weight.grad.abs().sum() > 0


def test_phase2_f5_step_matured_ttt_freeze_oof_and_omni_dict_forward() -> None:
    """F5.step_matured KillSwitch freeze + OOF gate AND OMNI dict-batch forward path."""
    n_assets, d = 8, 32
    b = _make_mmarrs_batch(n_assets, seed=1701)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="CRYPTO",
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
    f5.train()
    f5.reset_memory()
    c_f5 = _make_coupling("F5", d, enabled=True, perturb_w_out=0.2)
    ks_calm = V15KillSwitchSignal(
        ttt_lr_scale=1.0,
        ttt_momentum_scale=1.0,
        gross_exposure_cap=1.0,
        decision_ts_ns=TS_PRE_2024_NS,
    )
    ks_freeze = V15KillSwitchSignal(
        ttt_lr_scale=0.0,
        ttt_momentum_scale=0.0,
        gross_exposure_cap=0.0,
        decision_ts_ns=TS_PRE_2024_NS,
    )
    ctx_calm = V15CouplingContext(killswitch_signal=ks_calm, as_of_ts_ns=TS_PRE_2024_NS)
    ctx_freeze = V15CouplingContext(killswitch_signal=ks_freeze, as_of_ts_ns=TS_PRE_2024_NS)

    o0 = f5(b)
    st1 = f5.step_matured(
        o0["state"],
        matured_batch=b,
        matured_targets=b["target_returns"],
        v15_coupling=c_f5,
        v15_context=ctx_calm,
        matured_at_ts_ns=TS_PRE_2024_NS - 10,
        decision_ts_ns=TS_PRE_2024_NS,
        is_oof=True,
    )
    mb1 = {k: v.clone() for k, v in st1["mem_3_state"].items() if isinstance(v, Tensor)}
    # Frozen F5.step_matured preserves exact 0.000e+00 on all 3MEM memory tensors
    st_frz = f5.step_matured(
        st1,
        matured_batch=b,
        matured_targets=b["target_returns"] * 4.0,
        v15_coupling=c_f5,
        v15_context=ctx_freeze,
        matured_at_ts_ns=TS_PRE_2024_NS - 10,
        decision_ts_ns=TS_PRE_2024_NS,
        is_oof=True,
    )
    for k in ("M_fast", "M_med", "M_slow", "B_fast", "B_fast_mom", "B_med", "B_slow"):
        assert torch.equal(st_frz["mem_3_state"][k], mb1[k])

    # Non-OOF rejected via F5.step_matured
    with pytest.raises(ValueError, match="GRPO_LOTO_OOF_VIOLATION"):
        f5.step_matured(st1, matured_batch=b, matured_targets=b["target_returns"], is_oof=False)

    # OMNI_5FAM dict-batch forward() path with v15_coupling + UnifiedHorizonHead + B8 bridge
    omni = build_omni_5family_apex(
        market="CRYPTO",
        hidden_dim=d,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=8,
        physics_dim=8,
        max_loops=1,
        seed=1702,
    )
    uh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=d))
    br = _make_factor_bridge("F5", d, 6, enabled=True, perturb_w_out=0.2)
    factors = torch.randn((n_assets, 6), generator=torch.Generator().manual_seed(1703))
    ctx_dict = _make_context(n_assets, d, seed=1704, include_decision=False)
    o_dict = omni(
        b,
        update_traces=False,
        v15_coupling=c_f5,
        v15_context=ctx_dict,
        v15_unified_horizon_head=uh,
        v15_factor_bridge=br,
        v15_factors=factors,
    )
    assert "v15_horizon_output" in o_dict and "v15_coupling" in o_dict
    assert o_dict["quantiles"].shape[-1] == 19
    assert torch.isfinite(o_dict["alpha"]).all()


# =============================================================================
# 18-21. Coordinator Addenda (#2243 QK-Norm + FM-8 Rank-Gauss; #2245 CE-DENOISE-4 T27)
# =============================================================================


def test_phase2_addendum_2243_titans_mac_qknorm_18sigma_crash_and_zero_drift() -> None:
    """#2243 #1: Opt-in fp64_safe_rmsnorm QK-Norm inside TitansMAC bounds 18σ crash logits."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fp64_safe_rmsnorm,
        titans_mac_qknorm_attention,
    )

    dim, heads, seg_len, batch_sz = 64, 1, 8, 2
    mac = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=dim, depth=1, max_batch=8, max_tokens=seg_len),
            heads=heads,
            persistent_tokens=4,
            max_segment=seg_len,
        )
    )
    keys_before = set(mac.state_dict().keys())

    g = torch.Generator().manual_seed(22431)
    # 18σ tail shock segment (reproducing #2242 crash logit explosion)
    seg = torch.randn((batch_sz, seg_len, dim), generator=g, dtype=torch.float32) * 18.0
    st = mac.initial_state(batch_sz)

    # 1) Literal 0.000e+00 fwd/bwd/RNG identity when v15_coupling=None vs enabled=False
    c_off = _make_coupling("F1", dim, enabled=False)
    ctx_off = _make_context(batch_sz, dim, seed=22432, include_decision=False)
    _assert_zero_drift_pair(
        lambda c, ctx: mac(seg, st, differentiable=True, v15_coupling=c, v15_context=ctx)[0],
        model=mac,
        coupling_disabled=c_off,
        ctx=ctx_off,
    )

    # 2) Quantify raw vs fp64_safe_rmsnorm QK-Norm logits & entropy under 18σ shock
    with torch.no_grad():
        qkv = torch.nn.functional.linear(
            seg, mac.attention.in_proj_weight, mac.attention.in_proj_bias
        )
        q, k, _ = qkv.chunk(3, dim=-1)
        scale = dim**-0.5
        causal_mask = torch.ones((seg_len, seg_len), dtype=torch.bool).triu(1)
        raw_logits = (q @ k.transpose(-2, -1)) * scale
        raw_max = raw_logits.masked_fill(causal_mask, 0.0).abs().max().item()
        raw_probs = torch.softmax(raw_logits.masked_fill(causal_mask, float("-inf")), dim=-1)
        raw_ent = (
            -(raw_probs[:, -1] * raw_probs[:, -1].clamp_min(1e-30).log()).sum(dim=-1).mean().item()
        )

        unit_w = torch.ones(dim, dtype=torch.float32)
        q_n = fp64_safe_rmsnorm(q, unit_w, eps=1e-6)
        k_n = fp64_safe_rmsnorm(k, unit_w, eps=1e-6)
        norm_logits = (q_n @ k_n.transpose(-2, -1)) * scale
        norm_max = norm_logits.masked_fill(causal_mask, 0.0).abs().max().item()
        norm_probs = torch.softmax(norm_logits.masked_fill(causal_mask, float("-inf")), dim=-1)
        norm_ent = (
            -(norm_probs[:, -1] * norm_probs[:, -1].clamp_min(1e-30).log())
            .sum(dim=-1)
            .mean()
            .item()
        )

    assert raw_max > 50.0, f"Expected raw 18σ logit explosion > 50, got {raw_max:.2f}"
    assert raw_ent < 0.25, f"Expected raw 18σ entropy collapse < 0.25, got {raw_ent:.4f}"
    assert norm_max <= (dim**0.5) + 1e-4, f"QK-Norm max logit exceeded sqrt(D): {norm_max:.4f}"
    assert norm_ent > 1.2, f"Expected healthy QK-Norm entropy > 1.2, got {norm_ent:.4f}"

    # 3) Active v15_coupling runs QK-Norm inside TitansMAC without mutating state_dict keys
    c_on = _make_coupling("F1", dim, enabled=True, perturb_w_out=0.0)
    ctx_on = _make_context(batch_sz, dim, seed=22433, include_decision=False)
    out_raw, _ = mac(seg, st, differentiable=True)
    out_qk, st_qk = mac(seg, st, differentiable=True, v15_coupling=c_on, v15_context=ctx_on)
    assert set(mac.state_dict().keys()) == keys_before
    assert torch.isfinite(out_qk).all()
    assert not torch.equal(out_qk, out_raw), "Expected QK-Norm path to alter 18σ attention output"
    mac.zero_grad(set_to_none=True)
    (out_qk.square().mean() + st_qk.memory.weights[0].square().mean()).backward()
    assert mac.attention.in_proj_weight.grad is not None
    assert torch.isfinite(mac.attention.in_proj_weight.grad).all()
    assert mac.attention.in_proj_weight.grad.abs().sum() > 0.0

    # 4) FP64 autograd gradcheck on titans_mac_qknorm_attention
    mha64 = torch.nn.MultiheadAttention(4, 2, dropout=0.0, bias=False, batch_first=True).double()
    x64 = torch.randn(
        (1, 3, 4),
        generator=torch.Generator().manual_seed(22434),
        dtype=torch.float64,
        requires_grad=True,
    )
    cm64 = torch.ones((3, 3), dtype=torch.bool).triu(1)
    assert torch.autograd.gradcheck(
        lambda t: titans_mac_qknorm_attention(t, mha64, heads=2, attn_mask=cm64),
        (x64,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )

    # 5) #1934 strict FP32 enforcement fails closed on active autocast & bf16 input
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
            mac(seg, st, v15_coupling=c_on, v15_context=ctx_on)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        mac(seg.to(torch.bfloat16), st, v15_qk_norm=True)


def test_phase2_addendum_2243_fm8_partitioned_gaussian_rank_zero_crypto_bleed() -> None:
    """#2243 #2: Zero-sync FM-8 partitioned gaussian_rank_features eliminates Crypto->US bleed."""
    from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
    from mars_titan.models.mmarrs.neuro_brain_sota import _lgn_dual_transform
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fm8_partitioned_gaussian_rank_features,
    )

    g = torch.Generator().manual_seed(22435)
    n_us, n_cn, n_crypto, f_dim = 12, 8, 10, 6
    n_tot = n_us + n_cn + n_crypto
    part_ids = torch.tensor([17] * n_us + [35] * n_cn + [52] * n_crypto, dtype=torch.int64)
    # Interleave deterministically to prove unsorted partition order is handled identically
    perm = torch.randperm(n_tot, generator=g)
    part_ids = part_ids[perm]
    is_us = part_ids == 17
    is_cn = part_ids == 35
    is_cr = part_ids == 52

    x_base = torch.randn((n_tot, f_dim), generator=g, dtype=torch.float32)
    x_shock = x_base.clone()
    x_shock[is_cr] = x_shock[is_cr] + 100.0

    # Non-vacuous control: unpartitioned gaussian_rank_features DOES bleed Crypto shock into US!
    legacy_base = gaussian_rank_features(x_base, clip_val=8.0)
    legacy_shock = gaussian_rank_features(x_shock, clip_val=8.0)
    legacy_bleed = (legacy_shock[is_us] - legacy_base[is_us]).abs().max().item()
    assert legacy_bleed > 0.30, f"Expected large legacy bleed > 0.30σ, got {legacy_bleed:.4f}"

    # FM-8 partitioned ranks: literal 0.000e+00 drift on US & CN under extreme Crypto shocks!
    r_base = fm8_partitioned_gaussian_rank_features(x_base, fm8_partition_ids=part_ids)
    for shock_name, x_mut in (
        ("plus_100", x_shock),
        ("extreme_1e30", torch.where(is_cr.unsqueeze(-1), torch.full_like(x_base, 1e30), x_base)),
        ("neg_1e30", torch.where(is_cr.unsqueeze(-1), torch.full_like(x_base, -1e30), x_base)),
        ("nan", torch.where(is_cr.unsqueeze(-1), torch.full_like(x_base, float("nan")), x_base)),
        ("inf", torch.where(is_cr.unsqueeze(-1), torch.full_like(x_base, float("inf")), x_base)),
        ("exact_ties", x_base.clone()),
    ):
        if shock_name == "exact_ties":
            x_mut[is_cr] = x_base[is_us][:n_crypto]
        r_mut = fm8_partitioned_gaussian_rank_features(x_mut, fm8_partition_ids=part_ids)
        assert torch.equal(r_mut[is_us], r_base[is_us]), f"US bleed on {shock_name}"
        assert torch.equal(r_mut[is_cn], r_base[is_cn]), f"CN bleed on {shock_name}"

    # Exact bit parity vs standalone per-market gaussian_rank_features
    us_solo = gaussian_rank_features(x_base[is_us], clip_val=8.0)
    cn_solo = gaussian_rank_features(x_base[is_cn], clip_val=8.0)
    cr_solo = gaussian_rank_features(x_base[is_cr], clip_val=8.0)
    assert torch.equal(r_base[is_us], us_solo)
    assert torch.equal(r_base[is_cn], cn_solo)
    assert torch.equal(r_base[is_cr], cr_solo)

    # Single-partition input matches legacy gaussian_rank_features bit-for-bit
    single_p = torch.full((n_tot,), 17, dtype=torch.int64)
    assert torch.equal(
        fm8_partitioned_gaussian_rank_features(x_base, fm8_partition_ids=single_p, clip_val=8.0),
        legacy_base,
    )

    # Single-asset partition -> exact 0.0; active_cols subset; 3D [T, N, F] + FP64 + negative IDs
    x3 = torch.randn((3, 5, 4), generator=g, dtype=torch.float64)
    p_neg = torch.tensor([-999, 17, 17, 52, 52], dtype=torch.int64)
    r3 = fm8_partitioned_gaussian_rank_features(
        x3, fm8_partition_ids=p_neg, active_cols=torch.tensor([1, 3])
    )
    assert (r3[:, 0, :] == 0.0).all()
    assert (r3[:, :, 0] == 0.0).all() and (r3[:, :, 2] == 0.0).all()

    # Model-level preprocessing isolation across F1 (3MEM), F2 (LGN), F3 (MMARRSTitan), F4 (Tool 6)
    lgn_a = _lgn_dual_transform(x_base, fm8_partition_ids=part_ids)
    lgn_b = _lgn_dual_transform(x_shock, fm8_partition_ids=part_ids)
    assert torch.equal(lgn_a[is_us], lgn_b[is_us])
    assert torch.equal(lgn_a[is_cn], lgn_b[is_cn])

    m3 = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
            prices_dim=f_dim,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_fused_blackwell_kernels=False,
        )
    )
    assert torch.equal(
        m3._preprocess_cross_section(x_base, apply_gaussian_rank=True, fm8_partition_ids=part_ids)[
            is_us
        ],
        m3._preprocess_cross_section(x_shock, apply_gaussian_rank=True, fm8_partition_ids=part_ids)[
            is_us
        ],
    )

    m1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            hidden_dim=16,
            prices_dim=f_dim,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_fused_blackwell_kernels=False,
        )
    )
    assert torch.equal(
        m1._preprocess_cross_section(x_base, apply_gaussian_rank=True, fm8_partition_ids=part_ids)[
            is_us
        ],
        m1._preprocess_cross_section(x_shock, apply_gaussian_rank=True, fm8_partition_ids=part_ids)[
            is_us
        ],
    )

    # F4 Tool 6 ALL 10 rank/calibrated columns + outlier_mag exact 0.000e+00 bleed (P0-P2A-3)
    cc = TitansCognitiveCore(
        hidden_dim=16,
        context_dim=12,
        core_dim=16,
        thinking_steps=1,
        use_context_engineer=False,
    )
    vol_a = torch.full((n_tot,), 0.02, dtype=torch.float32)
    vol_b = vol_a.clone()
    vol_b[~is_us] = 0.85
    rf_a, om_a = cc.toolbox.calibrate_cross_sectional_ranks(
        x_base[:, 0], vol_a, fm8_partition_ids=part_ids
    )
    rf_b, om_b = cc.toolbox.calibrate_cross_sectional_ranks(
        x_shock[:, 0], vol_b, fm8_partition_ids=part_ids
    )
    assert rf_a.shape[-1] == 10
    assert torch.equal(rf_a[is_us], rf_b[is_us]), "Tool 6 leaked across FM-8 in cols 0..9!"
    assert torch.equal(om_a[is_us], om_b[is_us]), "Tool 6 outlier_mag leaked across FM-8!"

    # Fail closed on sub-FP32 dtype and float/bool partition IDs
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        fm8_partitioned_gaussian_rank_features(
            x_base.to(torch.bfloat16), fm8_partition_ids=part_ids
        )
    with pytest.raises(TypeError):
        fm8_partitioned_gaussian_rank_features(x_base, fm8_partition_ids=part_ids.float())
    with pytest.raises(TypeError):
        fm8_partitioned_gaussian_rank_features(x_base, fm8_partition_ids=is_us)


@given(
    n_assets=st.integers(min_value=2, max_value=24),
    n_cols=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=1, max_value=10_000),
    shock_mag=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None, derandomize=True, database=None)
def test_phase2_hypothesis_fm8_rank_gauss_exact_isolation(
    n_assets: int, n_cols: int, seed: int, shock_mag: float
) -> None:
    """Property (#1694 derandomize=True): arbitrary partition shocks cause 0.000e+00 bleed."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fm8_partitioned_gaussian_rank_features,
    )

    g = torch.Generator().manual_seed(seed)
    legal = torch.tensor([17, 35, 52], dtype=torch.int64)
    part_ids = legal[torch.randint(0, 3, (n_assets,), generator=g)]
    x = torch.randn((n_assets, n_cols), generator=g, dtype=torch.float32)
    mask = torch.rand((n_assets, n_cols), generator=g) > 0.15
    x_mut = x.clone()
    is_target = part_ids == 52
    x_mut[is_target] = float(shock_mag)

    r_a = fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=part_ids, mask=mask)
    r_b = fm8_partitioned_gaussian_rank_features(x_mut, fm8_partition_ids=part_ids, mask=mask)
    keep = ~is_target
    assert torch.equal(r_a[keep], r_b[keep])
    assert torch.isfinite(r_a).all() and torch.isfinite(r_b).all()


def test_phase2_addendum_2245_ce_denoise_4_arsenal32_t27_today_bar() -> None:
    """#2245 #1: Opt-in CE-DENOISE-4 fix reads today's bar [-8:] - [-16:-8] in Arsenal32 T27."""
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        MassiveArsenal32Config,
        MassiveQuantToolArsenal32,
        VectorizedMarketSignalBank32,
    )

    n_assets, d, charts_dim = 6, 32, 512
    g = torch.Generator().manual_seed(22451)
    h = torch.randn((n_assets, d), generator=g, dtype=torch.float32)
    charts_base = torch.randn((n_assets, charts_dim), generator=g, dtype=torch.float32) * 0.1
    # Inject a +15% wick shock strictly on today's bar (t=63: cols 504:512)
    charts_today_shock = charts_base.clone()
    charts_today_shock[:, 504:512] += 1.5
    # Inject a shock strictly on obsolete oldest bar (t-63: cols 0:8)
    charts_old_shock = charts_base.clone()
    charts_old_shock[:, 0:8] += 1.5

    bank = VectorizedMarketSignalBank32(hidden_dim=d, market="CRYPTO")
    sig_legacy_def = bank(h, batch={"charts": charts_base})
    sig_legacy_off = bank(h, batch={"charts": charts_base}, v15_coupling_enabled=False)
    assert torch.equal(sig_legacy_def, sig_legacy_off), "enabled=False must be 0.000e+00 identical"

    # Legacy mode (CE-DENOISE-4 preserved for V14 compatibility): 0.0 sensitivity to t=63
    sig_legacy_today = bank(h, batch={"charts": charts_today_shock}, v15_coupling_enabled=False)
    assert torch.equal(sig_legacy_def[:, 26], sig_legacy_today[:, 26])

    # V15 mode: T27 (index 26) reacts strictly to today's bar [-8:] and ignores obsolete [0:8]!
    sig_v15_base = bank(h, batch={"charts": charts_base}, v15_coupling_enabled=True)
    sig_v15_today = bank(h, batch={"charts": charts_today_shock}, v15_coupling_enabled=True)
    sig_v15_old = bank(h, batch={"charts": charts_old_shock}, v15_coupling_enabled=True)
    # Shock only row 0 on today's bar so cross-sectional z-score exposes sensitivity cleanly
    charts_row0 = charts_base.clone()
    charts_row0[0, 504:512] += 2.0
    sig_v15_row0 = bank(h, batch={"charts": charts_row0}, v15_coupling_enabled=True)
    t27_delta = (sig_v15_row0[0, 26] - sig_v15_base[0, 26]).abs().item()
    assert t27_delta > 0.5, f"V15 T27 must react to today's bar t=63, got delta={t27_delta:.4e}"
    assert torch.equal(sig_v15_base[:, 26], sig_v15_old[:, 26]), (
        "V15 T27 must ignore obsolete t-63 bar [0:8]"
    )
    assert torch.isfinite(sig_v15_today).all()

    # Short / zero-width charts handled safely without overlap/sign flip (P2-B6P2B-1)
    for w_short in (0, 1, 4, 8, 12, 16):
        ch_s = torch.randn((n_assets, w_short), generator=g, dtype=torch.float32)
        out_s = bank(h, batch={"charts": ch_s}, v15_coupling_enabled=True)
        assert out_s.shape == (n_assets, 32) and torch.isfinite(out_s).all()
    ch8_base = torch.zeros((n_assets, 8), dtype=torch.float32)
    ch8_c0 = ch8_base.clone()
    ch8_c0[0, 0] = 10.0
    ch8_c1 = ch8_base.clone()
    ch8_c1[0, 1] = 10.0
    s8_c0 = bank(h, batch={"charts": ch8_c0}, v15_coupling_enabled=True)[0, 26]
    s8_c1 = bank(h, batch={"charts": ch8_c1}, v15_coupling_enabled=True)[0, 26]
    assert torch.equal(s8_c0, s8_c1) and float(s8_c0.item()) > 0.0, (
        f"ch_c==8 overlap regression: ch0={s8_c0.item()} vs ch1={s8_c1.item()}"
    )
    ch1 = torch.arange(n_assets, dtype=torch.float32).unsqueeze(-1)
    s1 = bank(h, batch={"charts": ch1}, v15_coupling_enabled=True)[:, 26]
    assert float(s1.abs().max().item()) > 0.5, "ch_c==1 should have c_wick=0, not c_body==c_wick!"

    # MassiveQuantToolArsenal32 wrapper respects v15_coupling_enabled=False vs True
    ars = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=d, market="CRYPTO", top_k=4, tool_rank=8)
    ).eval()
    ao_def = ars(
        h, batch={"charts": charts_base}, update_balance_bias=False, update_domain_inertia=False
    )
    ao_off = ars(
        h,
        batch={"charts": charts_base},
        update_balance_bias=False,
        update_domain_inertia=False,
        v15_coupling_enabled=False,
    )
    assert torch.equal(ao_def["delta_alpha"], ao_off["delta_alpha"])
    ao_v15_a = ars(
        h,
        batch={"charts": charts_base},
        update_balance_bias=False,
        update_domain_inertia=False,
        v15_coupling_enabled=True,
    )
    ao_v15_b = ars(
        h,
        batch={"charts": charts_row0},
        update_balance_bias=False,
        update_domain_inertia=False,
        v15_coupling_enabled=True,
    )
    assert not torch.equal(ao_v15_a["tool_signals_32"][:, 26], ao_v15_b["tool_signals_32"][:, 26])

    # End-to-end F5_apex_arsenal32 propagation (zero drift when disabled, live T27 when enabled)
    b_f5 = _make_mmarrs_batch(n_assets=n_assets, charts_dim=512, seed=22452)
    f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_arsenal32",
        market="CRYPTO",
        hidden_dim=d,
        prices_dim=16,
        fundamentals_dim=8,
        macro_dim=8,
        news_dim=8,
        charts_dim=512,
        physics_dim=8,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        max_loops=1,
        num_experts=4,
        tabm_k=4,
        n_landmarks=8,
        arsenal32_top_k=4,
        use_fused_blackwell_kernels=False,
    ).eval()
    c_off = _make_coupling("F5", d, enabled=False)
    c_on = _make_coupling("F5", d, enabled=True, perturb_w_out=0.0)
    ctx = _make_context(n_assets, d, seed=22453, include_decision=False)
    f5.reset_memory()
    y_none = f5(b_f5)["alpha"]
    f5.reset_memory()
    y_off = f5(b_f5, v15_coupling=c_off, v15_context=ctx)["alpha"]
    assert torch.equal(y_none, y_off)
    f5.reset_memory()
    y_on = f5(b_f5, v15_coupling=c_on, v15_context=ctx)["alpha"]
    assert torch.isfinite(y_on).all()
    assert not torch.equal(y_on, y_none), "Expected F5 arsenal32 T27 V15 path to engage"

    # attach_massive_tool_arsenal_32_to_f4 (CRYPTO market + V15CouplingContext(enabled=False))
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        attach_massive_tool_arsenal_32_to_f4,
    )

    f4_host = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=d,
            prices_dim=16,
            fundamentals_dim=8,
            macro_dim=8,
            news_dim=8,
            charts_dim=512,
            physics_dim=8,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            max_loops=1,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    h_ars = attach_massive_tool_arsenal_32_to_f4(f4_host, market="CRYPTO", top_k=4, tool_rank=8)
    try:
        f4_host.eval()
        c4_off = _make_coupling("F3", d, enabled=False)
        c4_on = _make_coupling("F3", d, enabled=True, perturb_w_out=0.0)
        ctx_off = V15CouplingContext(enabled=False, as_of_ts_ns=TS_PRE_2024_NS)
        f4_host.reset_memory()
        a_none = f4_host(b_f5)["alpha"]
        f4_host.reset_memory()
        a_off = f4_host(b_f5, v15_coupling=c4_off, v15_context=ctx)["alpha"]
        f4_host.reset_memory()
        a_ctx_off = f4_host(b_f5, v15_coupling=c4_on, v15_context=ctx_off)["alpha"]
        assert torch.equal(a_none, a_off)
        assert torch.equal(a_none, a_ctx_off), "ctx.enabled=False must disable arsenal32 T27!"
        f4_host.reset_memory()
        a_on = f4_host(b_f5, v15_coupling=c4_on, v15_context=ctx)["alpha"]
        assert not torch.equal(a_on, a_none)
    finally:
        h_ars.detach()


# =============================================================================
# 12. Pass 2 Comprehensive Regression Suite (Closing ALL 6 P0 + 11 P1 + 11 P2)
# =============================================================================


def test_pass2_p0_p2a_1_strict_fp32_runtime_and_backward_guard() -> None:
    """P0-P2A-1: reject TF32, cuDNN TF32, matmul prec, default_dtype, bf16 buf, bwd autocast."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        assert_v15_strict_fp32_runtime,
    )

    x = torch.randn((4, 16), dtype=torch.float32)
    orig_mm_prec = torch.get_float32_matmul_precision()
    orig_cuda_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    orig_def_dt = torch.get_default_dtype()
    try:
        torch.set_float32_matmul_precision("high")
        with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32_POLICY_VIOLATION"):
            assert_v15_strict_fp32_runtime(x)
        torch.set_float32_matmul_precision("highest")

        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32_POLICY_VIOLATION"):
            assert_v15_strict_fp32_runtime(x)
        torch.backends.cuda.matmul.allow_tf32 = False

        torch.backends.cudnn.allow_tf32 = True
        with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32_POLICY_VIOLATION"):
            assert_v15_strict_fp32_runtime(x)
        torch.backends.cudnn.allow_tf32 = False

        torch.set_default_dtype(torch.float16)
        with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32_POLICY_VIOLATION"):
            assert_v15_strict_fp32_runtime(x)
        torch.set_default_dtype(torch.float32)
    finally:
        torch.set_default_dtype(orig_def_dt)
        torch.set_float32_matmul_precision(orig_mm_prec)
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32

    # Non-FP32 module buffer rejected
    m_buf = torch.nn.Linear(4, 4)
    m_buf.register_buffer("bad_buf", torch.zeros(4, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        assert_v15_strict_fp32_runtime(module=m_buf)

    # Non-prices bf16 batch key rejected on real F1 model
    b_bad = _make_mmarrs_batch(4, seed=2401)
    b_bad["fundamentals"] = b_bad["fundamentals"].to(torch.bfloat16)
    m3 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            hidden_dim=16,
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
            use_fused_blackwell_kernels=False,
        )
    )
    c1 = _make_coupling("F1", 16, enabled=True, perturb_w_out=0.1)
    ctx1 = _make_context(4, 16, seed=2402, include_decision=False)
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        m3(b_bad, v15_coupling=c1, v15_context=ctx1)

    # Backward under autocast rejected by attached autograd guard
    h_req = torch.randn((4, 16), dtype=torch.float32, requires_grad=True)
    y_out, _ = c1(h_req, context=ctx1)
    with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32_POLICY_VIOLATION"):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            y_out.square().mean().backward()

    # complex32 rejected if exposed by PyTorch build
    c32 = getattr(torch, "complex32", None)
    if c32 is not None:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            zc = torch.zeros(2, dtype=c32)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            assert_v15_strict_fp32_runtime(zc)


def test_pass2_p0_p2a_2_neural_memory_ttt_freeze_all_variants() -> None:
    """P0-P2A-2: NeuralMemory._write freezes weights, warm momentum, levels, plasticity, qkv."""
    from mars_titan.models.titans.config import (
        BankReadoutConfig,
        MemoryMultiscale,
        MemoryPlasticity,
    )

    bsz, d = 3, 8
    c_f1 = _make_coupling("F1", d, enabled=True)
    ks_warm = V15KillSwitchSignal(
        ttt_lr_scale=1.0, ttt_momentum_scale=0.9, decision_ts_ns=TS_PRE_2024_NS
    )
    ks_frz = V15KillSwitchSignal(
        ttt_lr_scale=0.0, ttt_momentum_scale=0.5, decision_ts_ns=TS_PRE_2024_NS
    )
    ctx_warm = V15CouplingContext(killswitch_signal=ks_warm, as_of_ts_ns=TS_PRE_2024_NS)
    ctx_frz = V15CouplingContext(killswitch_signal=ks_frz, as_of_ts_ns=TS_PRE_2024_NS)
    g = torch.Generator().manual_seed(2403)
    x1 = torch.randn((bsz, 2, d), generator=g, dtype=torch.float32)
    x2 = torch.randn((bsz, 2, d), generator=g, dtype=torch.float32) * 3.0

    configs = [
        (
            "momentum_copies_3",
            MemoryConfig(
                dim=d,
                depth=1,
                multiscale=MemoryMultiscale(form="ema_bank"),
                bank_readout=BankReadoutConfig(write_gradient="per_bank"),
            ),
        ),
        ("cascade", MemoryConfig(dim=d, depth=1, multiscale=MemoryMultiscale(form="cascade"))),
        ("ema_bank", MemoryConfig(dim=d, depth=1, multiscale=MemoryMultiscale(form="ema_bank"))),
        ("plasticity", MemoryConfig(dim=d, depth=1, plasticity=MemoryPlasticity())),
        ("qkv_conv", MemoryConfig(dim=d, depth=1, qkv_convolution=4)),
    ]
    for label, cfg in configs:
        nm = NeuralMemory(cfg).eval()
        st0 = nm.initial_state(bsz)
        st1 = nm.update(x1, st0, v15_coupling=c_f1, v15_context=ctx_warm)
        st_f = nm.update(x2, st1, v15_coupling=c_f1, v15_context=ctx_frz)
        assert torch.equal(st_f.steps, st1.steps), f"{label}: steps mutated under freeze!"
        for w_f, w_1 in zip(st_f.weights, st1.weights, strict=True):
            assert torch.equal(w_f, w_1), f"{label}: weights mutated under freeze!"
        for m_f, m_1 in zip(st_f.momentum, st1.momentum, strict=True):
            assert torch.equal(m_f, m_1), f"{label}: warm momentum decayed under lr=0&mom=0.5!"
        if st1.levels is not None and st_f.levels is not None:
            for l_f, l_1 in zip(st_f.levels, st1.levels, strict=True):
                assert torch.equal(l_f, l_1), f"{label}: levels mutated under freeze!"
        if st1.modulation is not None and st_f.modulation is not None:
            for mod_f, mod_1 in zip(st_f.modulation, st1.modulation, strict=True):
                assert torch.equal(mod_f, mod_1), f"{label}: plasticity modulation mutated!"
        for conv_f, conv_1 in zip(st_f.convolution, st1.convolution, strict=True):
            assert torch.equal(conv_f, conv_1), f"{label}: qkv convolution window mutated!"

    # 1D (B,) mixed per-batch freeze + 1D (B,) caller clock
    nm_1d = NeuralMemory(MemoryConfig(dim=d, depth=1)).eval()
    st0 = nm_1d.initial_state(bsz)
    st1 = nm_1d.update(x1, st0, v15_coupling=c_f1, v15_context=ctx_warm)
    ks_mix = V15KillSwitchSignal(
        ttt_lr_scale=torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
        ttt_momentum_scale=torch.tensor([0.5, 0.9, 0.5], dtype=torch.float32),
        decision_ts_ns=TS_PRE_2024_NS,
    )
    ts_1d = torch.full((bsz,), TS_PRE_2024_NS, dtype=torch.int64)
    st_m = nm_1d.update(
        x2,
        st1,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(killswitch_signal=ks_mix, as_of_ts_ns=ts_1d),
    )
    assert torch.equal(st_m.weights[0][0], st1.weights[0][0])
    assert torch.equal(st_m.weights[0][2], st1.weights[0][2])
    assert not torch.equal(st_m.weights[0][1], st1.weights[0][1])


def test_pass2_p1_p2a_4_5_3mem_b_med_continuity_and_ks_variants() -> None:
    """P1-P2A-4/5: 3MEM B_med continuous at 1e-6; hook/sig off, dict, 0D/1D tensor, state=None."""
    n_assets, d = 6, 32
    b = _make_mmarrs_batch(n_assets, seed=2405)
    m3 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    c_f1 = _make_coupling("F1", d, enabled=True)
    o0 = m3(b)
    ctx_calm = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(ttt_lr_scale=1.0, decision_ts_ns=TS_PRE_2024_NS),
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    st_warm = m3.step_matured(
        o0["state"],
        matured_batch=b,
        matured_targets=b["target_returns"],
        v15_coupling=c_f1,
        v15_context=ctx_calm,
    )
    y_big = b["target_returns"] * 5.0
    st_zero = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(
                ttt_lr_scale=0.0, ttt_momentum_scale=0.5, decision_ts_ns=TS_PRE_2024_NS
            ),
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    st_tiny = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(
                ttt_lr_scale=1e-6, ttt_momentum_scale=0.5, decision_ts_ns=TS_PRE_2024_NS
            ),
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    mw, mz, mt = st_warm["mem_3_state"], st_zero["mem_3_state"], st_tiny["mem_3_state"]
    assert isinstance(mw, dict) and isinstance(mz, dict) and isinstance(mt, dict)
    for k_ex in (
        "M_fast",
        "M_med",
        "M_slow",
        "B_fast",
        "B_med",
        "B_slow",
        "table_step",
        "err_steps",
        "err_ema",
        "err_var",
    ):
        if k_ex in mw and k_ex in mz:
            assert torch.equal(mz[k_ex], mw[k_ex]), f"3MEM {k_ex} drifted under lr=0 freeze!"
    b_med_jump = (mt["B_med"][:n_assets] - mw["B_med"][:n_assets]).abs().max().item()
    assert b_med_jump < 1e-4, f"P1-P2A-4 B_med discontinuity at lr=1e-6: {b_med_jump:.3e}"
    assert torch.equal(mt["asset_ids"][:n_assets], mw["asset_ids"][:n_assets])

    # dict signal + 0D tensor signal freeze (compare real asset prefix; padded sentinel rows are 0)
    st_dict = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(
            killswitch_signal={
                "ttt_lr_scale": torch.tensor(0.0, dtype=torch.float32),
                "ttt_momentum_scale": torch.tensor(0.0, dtype=torch.float32),
                "decision_ts_ns": TS_PRE_2024_NS,
            },
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    md = st_dict["mem_3_state"]
    assert isinstance(md, dict)
    assert torch.equal(md["B_fast"][:n_assets], mw["B_fast"][:n_assets])
    if md["B_fast"].shape[0] > n_assets:
        assert torch.all(md["B_fast"][n_assets:] == 0.0)

    # state=None freeze does NOT bump table_step or err_steps
    st_cold = m3.step_matured(
        None,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(ttt_lr_scale=0.0, decision_ts_ns=TS_PRE_2024_NS),
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    mc_st = st_cold["mem_3_state"]
    assert isinstance(mc_st, dict)
    assert int(mc_st["table_step"].item()) == 0
    assert float(mc_st["err_steps"].item()) == 0.0

    # sig.enabled=False and set_hook_enabled("modulate_ttt_write", False) are unbraked pass-through
    st_ref = m3.step_matured(st_warm, matured_batch=b, matured_targets=y_big)
    st_sig_off = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_f1,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(
                ttt_lr_scale=0.0, enabled=False, decision_ts_ns=TS_PRE_2024_NS
            ),
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    assert torch.equal(st_sig_off["mem_3_state"]["B_fast"], st_ref["mem_3_state"]["B_fast"])  # type: ignore[index]
    c_hook_off = _make_coupling("F1", d, enabled=True)
    c_hook_off.set_hook_enabled("modulate_ttt_write", False)
    st_hook_off = m3.step_matured(
        st_warm,
        matured_batch=b,
        matured_targets=y_big,
        v15_coupling=c_hook_off,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(ttt_lr_scale=0.0, decision_ts_ns=TS_PRE_2024_NS),
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    assert torch.equal(st_hook_off["mem_3_state"]["B_fast"], st_ref["mem_3_state"]["B_fast"])  # type: ignore[index]


def test_pass2_p1_p2a_6_context_and_bridge_disabled_passthrough() -> None:
    """P1-P2A-6 / P1-B6P2B-4: ctx.enabled=False yields literal 0.000e+00 across ALL families."""
    n_assets, d = 6, 32
    b = _make_mmarrs_batch(n_assets, seed=2406)
    h = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(2407))
    ctx_off = V15CouplingContext(enabled=False, as_of_ts_ns=TS_PRE_2024_NS)

    m1 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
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
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    c1 = _make_coupling("F1", d, enabled=True, perturb_w_out=0.3)
    m1.reset_memory()
    r1 = m1(b)["alpha"]
    m1.reset_memory()
    assert torch.equal(m1(b, v15_coupling=c1, v15_context=ctx_off)["alpha"], r1)

    holo = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=d, preserve_phase_norm=True)
    ).eval()
    c2 = _make_coupling("F2", d, enabled=True, perturb_w_out=0.3, preserve_phase_norm=True)
    assert torch.equal(
        holo(h, update_persistence=False, v15_coupling=c2, v15_context=ctx_off)[0],
        holo(h, update_persistence=False)[0],
    )

    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    ).eval()
    assert torch.equal(nb(b, v15_coupling=c2, v15_context=ctx_off)["alpha"], nb(b)["alpha"])

    m3 = MMARRSTitan(
        MMARRSConfig(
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
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    c3 = _make_coupling("F3", d, enabled=True, perturb_w_out=0.3)
    assert torch.equal(m3(b, v15_coupling=c3, v15_context=ctx_off)["alpha"], m3(b)["alpha"])

    cc = TitansCognitiveCore(
        hidden_dim=d, context_dim=12, core_dim=16, thinking_steps=1, use_context_engineer=False
    ).eval()
    c4 = _make_coupling("F4", d, enabled=True, perturb_w_out=0.3)
    assert torch.equal(
        cc(h, b["high_snr_context"], v15_coupling=c4, v15_context=ctx_off)[0],
        cc(h, b["high_snr_context"])[0],
    )

    f5 = build_mars_titan_f5_apex_agentic(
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
    c5 = _make_coupling("F5", d, enabled=True, perturb_w_out=0.3)
    f5.reset_memory()
    r5 = f5(b)["alpha"]
    f5.reset_memory()
    assert torch.equal(f5(b, v15_coupling=c5, v15_context=ctx_off)["alpha"], r5)

    omni = build_omni_5family_apex(market="US", hidden_dim=d, max_loops=1, seed=2408).eval()
    omni.reset_memory()
    ro = omni.forward_latent(h, update_traces=False)["alpha"]
    omni.reset_memory()
    assert torch.equal(
        omni.forward_latent(h, update_traces=False, v15_coupling=c5, v15_context=ctx_off)["alpha"],
        ro,
    )


def test_pass2_p1_p2a_7_step_matured_fm8_and_ttt_guards() -> None:
    """P1-P2A-7: NeuroBrain & MMARRSTitan step_matured guard shared buffers under FM-8 / KS."""
    n_assets, d = 6, 32
    b = _make_mmarrs_batch(n_assets, seed=2409)
    p_mix = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.int64)
    b_fm8 = dict(b)
    b_fm8["fm8_partition_ids"] = p_mix
    ctx_fm8 = V15CouplingContext(
        fm8_partition_id=p_mix,
        killswitch_signal=V15KillSwitchSignal(ttt_lr_scale=0.0, decision_ts_ns=TS_PRE_2024_NS),
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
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
            max_cycles=1,
            use_unitary_fhrr=True,
        )
    ).train()
    c2 = _make_coupling("F2", d, enabled=True, preserve_phase_norm=True)
    o_nb = nb(b_fm8, v15_coupling=c2, v15_context=ctx_fm8)
    buf_before = {k: v.detach().clone() for k, v in nb.named_buffers()}
    nb.step_matured(
        o_nb["state"],
        matured_targets=b["target_returns"],
        matured_preds=o_nb["alpha"].detach(),
        v15_coupling=c2,
        v15_context=ctx_fm8,
    )
    for k, prev in buf_before.items():
        if any(
            tok in k for tok in ("balance_bias", "layer_precision", "pc_err_var", "proto_latent")
        ):
            assert torch.equal(nb.get_buffer(k), prev), f"NeuroBrain {k} mutated under FM-8/freeze!"

    m3 = MMARRSTitan(
        MMARRSConfig(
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
            max_loops=2,
            use_looped_transformer=True,
            use_fused_blackwell_kernels=False,
        )
    ).train()
    c3 = _make_coupling("F3", d, enabled=True)
    o_m3 = m3(b_fm8, v15_coupling=c3, v15_context=ctx_fm8)
    m3_before = {k: v.detach().clone() for k, v in m3.named_buffers()}
    m3.step_matured(
        o_m3["state"],
        matured_batch=b_fm8,
        matured_targets=b["target_returns"],
        matured_preds=o_m3["alpha"].detach(),
        v15_coupling=c3,
        v15_context=ctx_fm8,
    )
    for k, prev in m3_before.items():
        if any(tok in k for tok in ("balance_bias", "layer_precision", "proto_latent")):
            assert torch.equal(m3.get_buffer(k), prev), f"MMARRSTitan {k} mutated under FM-8!"


def test_pass2_p1_p2a_9_f2_sphere_manifold_policy_and_tagging() -> None:
    """P1-P2A-9: F2 pnorm=False rejected; lead_lag_phi_* & standalone HRR/Holographic protected."""
    from mars_titan.models.mmarrs.hypergraph_hrr import (
        HolographicBrain3L,
        HRRModernHopfieldMemory,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        collect_v15_sphere_manifold_param_ids,
        guard_v15_euclidean_soup_not_f2,
    )

    with pytest.raises(ValueError, match="F2_SPHERE_MANIFOLD_VIOLATION"):
        V15DeepCouplingConfig(family_id="F2", hidden_dim=16, preserve_phase_norm=False)

    holo_off = MultiScaleHolonicPhaseTower(
        HolonicMultiScaleConfig(hidden_dim=16, preserve_phase_norm=False)
    )
    ids_h = collect_v15_sphere_manifold_param_ids(holo_off)
    assert id(holo_off.cell_phase_theta) in ids_h
    assert id(holo_off.galaxy_proto_re) in ids_h
    assert id(holo_off.hemi_proto_im) in ids_h
    if holo_off.resonance_gate.lead_lag_phi_gal is not None:
        assert id(holo_off.resonance_gate.lead_lag_phi_gal) in ids_h
        assert id(holo_off.resonance_gate.lead_lag_phi_hemi) in ids_h
    with pytest.raises(ValueError, match="F2_SPHERE_MANIFOLD_VIOLATION"):
        guard_v15_euclidean_soup_not_f2(holo_off)

    for standalone_mod in (HolographicBrain3L(16), HRRModernHopfieldMemory(16)):
        assert len(collect_v15_sphere_manifold_param_ids(standalone_mod)) > 0
        with pytest.raises(ValueError, match="F2_SPHERE_MANIFOLD_VIOLATION"):
            guard_v15_euclidean_soup_not_f2(standalone_mod)


def test_pass2_p0_b6p2b_1_omni_ks_off_clock_mapping_1d_and_ema_freeze() -> None:
    """P0-B6P2B-1 / P2-B6P2B-3: OMNI KS off-switches, strict clock, dict, 1D tensor, EMA freeze."""
    n_assets, d = 6, 32
    omni = build_omni_5family_apex(market="US", hidden_dim=d, max_loops=1, seed=2410).eval()
    c5 = _make_coupling("F5", d, enabled=True)
    h = torch.randn((n_assets, d), generator=torch.Generator().manual_seed(2411))

    # Missing caller clock fails closed EVEN when update_traces=False!
    ctx_noclock = V15CouplingContext(
        killswitch_signal=V15KillSwitchSignal(
            ttt_lr_scale=0.5, gross_exposure_cap=0.4, decision_ts_ns=TS_PRE_2024_NS
        ),
        as_of_ts_ns=None,
    )
    with pytest.raises(ValueError):
        omni.forward_latent(h, update_traces=False, v15_coupling=c5, v15_context=ctx_noclock)

    # sig.enabled=False must NOT clamp gross_floor or freeze traces
    fm8_us = torch.full((n_assets,), 17, dtype=torch.int64)
    omni.reset_memory()
    o_ref = omni.forward_latent(h, update_traces=False)
    o_sig_off = omni.forward_latent(
        h,
        update_traces=False,
        v15_coupling=c5,
        v15_context=V15CouplingContext(
            killswitch_signal=V15KillSwitchSignal(
                ttt_lr_scale=0.0,
                gross_exposure_cap=0.0,
                enabled=False,
                decision_ts_ns=TS_PRE_2024_NS,
            ),
            fm8_partition_id=fm8_us,
            as_of_ts_ns=TS_PRE_2024_NS,
        ),
    )
    assert o_sig_off["diagnostics"]["omni_gross_floor"] == pytest.approx(HARD_GROSS_FLOOR_MIN)
    assert torch.equal(o_sig_off["alpha"], o_ref["alpha"])

    # Warm traces once, then verify lr=0 freezes continuum + f2_holonic_tower + f3_gauge_transport!
    omni.reset_memory()
    omni.forward_latent(h, update_traces=True)
    snap = {k: v.detach().clone() for k, v in omni.named_buffers()}
    ctx_frz_dict = V15CouplingContext(
        killswitch_signal={
            "ttt_lr_scale": torch.zeros((n_assets,), dtype=torch.float32),
            "ttt_momentum_scale": torch.zeros((n_assets,), dtype=torch.float32),
            "gross_exposure_cap": torch.full((n_assets,), 0.25, dtype=torch.float32),
            "decision_ts_ns": TS_PRE_2024_NS,
        },
        fm8_partition_id=fm8_us,
        as_of_ts_ns=torch.full((n_assets,), TS_PRE_2024_NS, dtype=torch.int64),
    )
    o_frz = omni.forward_latent(
        h * 3.0, update_traces=True, v15_coupling=c5, v15_context=ctx_frz_dict
    )
    assert float(o_frz["apex_gross_exposure"].item()) <= 0.25 + 1e-5
    for k, prev in snap.items():
        if any(
            k.startswith(pfx)
            for pfx in ("f1_3mem_continuum.", "f2_holonic_tower.", "f3_gauge_transport.")
        ):
            assert torch.equal(omni.get_buffer(k), prev), f"OMNI buffer {k} drifted under freeze!"

    # forward_sequence forwards v15_coupling & v15_context cleanly
    h_seq = torch.stack([h, h * 0.5], dim=0)
    seq_outs = omni.forward_sequence(
        h_seq, update_traces=False, v15_coupling=c5, v15_context=ctx_frz_dict
    )
    assert len(seq_outs) == 2 and all("v15_coupling" in o for o in seq_outs)


def test_pass2_p0_b6p2b_2_f5_and_arsenal32_atomic_dr_grpo_gate() -> None:
    """P0-B6P2B-2: F5.step_matured atomic entry validation + Arsenal32 adv_std_floor=0.005."""
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        MassiveArsenal32Config,
        MassiveQuantToolArsenal32,
    )

    n_assets, d = 6, 32
    b = _make_mmarrs_batch(n_assets, seed=2412)
    f5 = build_mars_titan_f5_apex_agentic(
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
    ).eval()  # Even in eval() mode, invalid OOF/maturity MUST raise atomically!
    o0 = f5(b)
    c5 = _make_coupling("F5", d, enabled=True)
    ctx_ok = V15CouplingContext(as_of_ts_ns=TS_PRE_2024_NS)

    for bad_kw in (
        {"is_oof": False},
        {"matured_at_ts_ns": TS_PRE_2024_NS, "decision_ts_ns": TS_PRE_2024_NS},
        {"matured_at_ts_ns": TS_PRE_2024_NS + 1, "decision_ts_ns": TS_PRE_2024_NS},
        {"matured_at_ts_ns": TS_PRE_2024_NS - 1},
        {"matured_at_ts_ns": True, "decision_ts_ns": 10},
        {"adv_std_floor": float("nan")},
        {"adv_std_floor": 0.0},
        {"v15_coupling": c5, "v15_context": ctx_ok},  # missing timestamps when v15_active=True
    ):
        with pytest.raises((ValueError, TypeError)):
            f5.step_matured(
                o0["state"], matured_batch=b, matured_targets=b["target_returns"], **bad_kw
            )

    # Arsenal32 enforces adv_std_floor=0.005 & rejects non-OOF/future/bool/NaN
    ars = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=d, market="CRYPTO", top_k=4, tool_rank=8)
    ).train()
    sa = torch.randn((n_assets, 32), generator=torch.Generator().manual_seed(2413))
    y = torch.randn((n_assets,), generator=torch.Generator().manual_seed(2414))
    with pytest.raises(ValueError, match="GRPO_LOTO_OOF_VIOLATION"):
        ars.update_grpo_loto_prior(sa, y, is_oof=False)
    with pytest.raises(TypeError, match="GRPO_LOTO_CAUSALITY_VIOLATION"):
        ars.update_grpo_loto_prior(sa, y, matured_at_ts_ns=False, decision_ts_ns=10)
    with pytest.raises(ValueError, match="adv_std_floor"):
        ars.update_grpo_loto_prior(sa, y, adv_std_floor=float("nan"))
    # Near-tied advantages damped cleanly by 0.005 floor (not amplified 50x by old 1e-4 floor)
    sa_tied = sa[:, 0:1].expand(n_assets, 32) + 1e-5 * sa
    bias_out = ars.update_grpo_loto_prior(
        sa_tied,
        y,
        matured_at_ts_ns=TS_PRE_2024_NS - 1,
        decision_ts_ns=TS_PRE_2024_NS,
        is_oof=True,
        require_matured=True,
    )
    assert torch.isfinite(bias_out).all() and float(bias_out.abs().max().item()) < 0.05


def test_pass2_p0_b6p2b_3_opt_agc_router_excl_and_f5_empty() -> None:
    """P0-B6P2B-3, P1-B6P2B-2/3/5, P2-P2A-13, P2-B6P2B-4."""
    from mars_titan.models.mmarrs.autotuner_sota import MuonHybridOptimizer
    from mars_titan.models.mmarrs.dl_training_sota import (
        adaptive_gradient_clip_,
        v15_adaptive_gradient_clip_,
    )
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        attach_massive_tool_arsenal_32_to_f4,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        collect_v15_agc_excluded_param_ids,
    )

    # MuonHybridOptimizer & build_sota_optimizer(..., "muon_hybrid") strict_v15_fp32 checks
    lin_bf = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="STRICT_FP32"):
        MuonHybridOptimizer(lin_bf, strict_v15_fp32=True)
    with pytest.raises(TypeError, match="STRICT_FP32"):
        build_sota_optimizer(lin_bf, optimizer_type="muon_hybrid")
    lin_fp = torch.nn.Linear(8, 8, dtype=torch.float32)
    with pytest.raises(ValueError):
        MuonHybridOptimizer(lin_fp, lr=float("nan"), strict_v15_fp32=True)
    with pytest.raises(ValueError):
        MuonHybridOptimizer(lin_fp, lr=True, strict_v15_fp32=True)  # type: ignore[arg-type]
    opt = MuonHybridOptimizer(lin_fp, lr=1e-3, strict_v15_fp32=True)
    opt.param_groups[0]["use_bf16_ns"] = True
    lin_fp.weight.grad = torch.ones_like(lin_fp.weight)
    with pytest.raises(ValueError, match="STRICT_FP32"):
        opt.step()
    opt.param_groups[0]["use_bf16_ns"] = False
    with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32"):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            opt.step()

    # adaptive_gradient_clip_ param-list autocast, excluded bf16/fp8, bias clipping, inf->inf
    p_bf = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="STRICT_FP32"):
        adaptive_gradient_clip_([p_bf], exclude_param_ids={id(p_bf)}, strict_v15_fp32=True)
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is not None:
        p_fp8 = torch.nn.Parameter(
            torch.zeros((4, 4), dtype=torch.float32).to(fp8_dt), requires_grad=False
        )
        with pytest.raises(TypeError, match="STRICT_FP32"):
            adaptive_gradient_clip_([p_fp8], strict_v15_fp32=True)
    p_fp = torch.nn.Parameter(torch.ones((4, 4), dtype=torch.float32))
    p_fp.grad = torch.ones_like(p_fp)
    with pytest.raises((RuntimeError, TypeError), match="STRICT_FP32"):
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            adaptive_gradient_clip_([p_fp], strict_v15_fp32=True)
    with pytest.raises(ValueError):
        adaptive_gradient_clip_([p_fp], clip_factor=float("nan"))
    with pytest.raises(ValueError):
        adaptive_gradient_clip_([p_fp], eps=float("inf"))

    # Ordinary zero-init bias MUST be clipped even when exempt_single_zero_rows=True!
    mod_sz = torch.nn.Module()
    mod_sz.lin = torch.nn.Linear(4, 4, bias=True)
    torch.nn.init.zeros_(mod_sz.lin.bias)
    mod_sz.trunk_w_out = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.zeros_(mod_sz.trunk_w_out.weight)
    mod_sz.lin.weight.grad = torch.zeros_like(mod_sz.lin.weight)
    mod_sz.lin.bias.grad = torch.full_like(mod_sz.lin.bias, 10.0)
    mod_sz.trunk_w_out.weight.grad = torch.full_like(mod_sz.trunk_w_out.weight, 10.0)
    v15_adaptive_gradient_clip_(
        mod_sz, agc_mode="all", clip_factor=0.01, eps=1e-3, exempt_single_zero_rows=True
    )
    assert float(mod_sz.lin.bias.grad.abs().max().item()) < 0.01, "Ordinary zero bias unclipped!"
    assert torch.equal(
        mod_sz.trunk_w_out.weight.grad, torch.full_like(mod_sz.trunk_w_out.weight, 10.0)
    ), "Registered Single-Zero W_out=0 was crushed!"

    # Non-finite +inf grad MUST stay +inf (NEVER inf * 0.0 -> NaN!)
    p_inf = torch.nn.Parameter(torch.ones((2, 2), dtype=torch.float32))
    p_inf.grad = torch.full((2, 2), float("inf"), dtype=torch.float32)
    adaptive_gradient_clip_([p_inf], clip_factor=0.01, eps=1e-3, strict_v15_fp32=True)
    assert not torch.isnan(p_inf.grad).any() and torch.isinf(p_inf.grad).all()

    # agc_mode="none" supported by v15_adaptive_gradient_clip_ (P2-B6P2B-4)
    mod_sz.lin.bias.grad = torch.full_like(mod_sz.lin.bias, 10.0)
    frac_none = v15_adaptive_gradient_clip_(mod_sz, agc_mode="none")
    assert float(frac_none.item()) == 0.0 and float(mod_sz.lin.bias.grad[0].item()) == 10.0

    # P1-B6P2B-2 & P2-P2A-13: 100% arsenal32 + F5 core routers + CogCore halt/tool_gate
    m_host = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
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
            use_fused_blackwell_kernels=False,
        )
    )
    ah = attach_massive_tool_arsenal_32_to_f4(m_host, market="US", top_k=4, tool_rank=8)
    try:
        ex_ids = collect_v15_agc_excluded_param_ids(m_host, agc_mode="exclude_f4")
        ars_mod = m_host.massive_tool_arsenal_32
        ars_pids = [id(p) for p in ars_mod.parameters()]
        assert len(ars_pids) > 0 and all(pid in ex_ids for pid in ars_pids)
    finally:
        ah.detach()

    cc = TitansCognitiveCore(
        hidden_dim=16, context_dim=12, core_dim=16, thinking_steps=1, use_context_engineer=False
    )
    cc_ex = cc.agc_excluded_param_ids()
    for p in cc.halt_gate.parameters():
        assert id(p) in cc_ex
    for p in cc.core_cell.tool_gate_proj.parameters():
        assert id(p) in cc_ex

    f5_e = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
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
    f5_ex = f5_e.agc_excluded_param_ids()
    if f5_e.core.quant_tool_adapter is not None:
        for p in f5_e.core.quant_tool_adapter.parameters():
            assert id(p) in f5_ex
    for pname, p in f5_e.core.named_parameters():
        if "router" in pname.lower():
            assert id(p) in f5_ex, f"F5.core.{pname} missing from agc_excluded_param_ids!"

    # P1-B6P2B-5: F5 n_assets == 0 with UnifiedHorizonHead returns (0, H, 19) quantiles!
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )

    uh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=32))
    b_empty = _make_mmarrs_batch(0, seed=2415)
    o_empty = f5_e(b_empty, v15_unified_horizon_head=uh)
    assert "v15_horizon_output" in o_empty
    assert tuple(o_empty["quantiles"].shape) == (0, uh.n_horizons, 19)


def test_pass2_p2_p2a_10_11_12_rank_mask_qknorm_u1_and_mem_cap() -> None:
    """P2-P2A-10/11/12: ERA_ABSENT=-1, 1D mask rejected, attn_mask=None, U1 QK-Norm, 16GiB cap."""
    from mars_titan.models.titans.config import DIFFERENTIAL_ATTENTION
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fm8_partitioned_gaussian_rank_features,
        titans_mac_qknorm_attention,
    )

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [100.0, -100.0]], dtype=torch.float32)
    p = torch.full((4,), 17, dtype=torch.int64)
    # Integer ERA_ABSENT = -1 MUST be treated as absent (not True via bool(-1)!)
    m_era = torch.tensor([[1, 1], [1, 1], [1, 1], [-1, -1]], dtype=torch.int8)
    r_era = fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=p, mask=m_era)
    r_bool = fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=p, mask=(m_era > 0))
    assert torch.equal(r_era, r_bool) and torch.equal(r_era[3], torch.zeros(2))
    with pytest.raises(ValueError):
        fm8_partitioned_gaussian_rank_features(
            x, fm8_partition_ids=p, mask=torch.ones(4, dtype=torch.bool)
        )
    with pytest.raises(ValueError):
        fm8_partitioned_gaussian_rank_features(x, fm8_partition_ids=p, clip_val=-1.0)

    # titans_mac_qknorm_attention with attn_mask=None and invalid heads rejected
    mha = torch.nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=True)
    pk = torch.randn((2, 4, 8), dtype=torch.float32)
    y_qkn = titans_mac_qknorm_attention(pk, mha, heads=2, attn_mask=None)
    assert y_qkn.shape == pk.shape and torch.isfinite(y_qkn).all()
    with pytest.raises(ValueError):
        titans_mac_qknorm_attention(pk, mha, heads=3, attn_mask=None)

    # TitansMAC U1 DifferentialMap QK-Norm stays finite under 1e8 tail shock
    mac_u1 = TitansMAC(
        MACConfig(
            memory=MemoryConfig(dim=16, depth=1, max_batch=32),
            heads=2,
            persistent_tokens=2,
            differential_attention=DIFFERENTIAL_ATTENTION,
        )
    ).eval()
    c_f1 = _make_coupling("F1", 16, enabled=True, perturb_w_out=0.0)
    ctx_f1 = V15CouplingContext(
        fm8_partition_id=torch.full((2,), 17, dtype=torch.int64),
        as_of_ts_ns=TS_PRE_2024_NS,
    )
    seq_shock = torch.randn((2, 4, 16), generator=torch.Generator().manual_seed(2416))
    seq_shock[0, 1, :] = 1e8
    out_u1, _ = mac_u1(seq_shock, mac_u1.initial_state(2), v15_coupling=c_f1, v15_context=ctx_f1)
    assert torch.isfinite(out_u1).all()

    # P2-P2A-12: MemoryConfig.for_v15_cross_section supports dim=256, N=10,370 budget
    mc_big = MemoryConfig.for_v15_cross_section(dim=256, depth=1)
    assert mc_big.max_batch >= 10370
    assert mc_big.max_state_bytes >= 10_370 * (2 * 256 * 256 * 4)


def test_pass2_carbon_xseam_p0_1_p0_3_and_cx_b6_1a() -> None:
    """#2352 CARBON-XSEAM-P0-1 (HorizonId), CARBON-XSEAM-P0-3 (tri-state mask), #2351 CX-B6-1a."""
    from mars_titan.v15.contracts.types import HorizonId
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15IntraFamilyCoupling,
        apply_v15_optional_factor_bridge,
        fm8_partitioned_gaussian_rank_features,
    )

    # 1) CARBON-XSEAM-P0-1: HorizonId.H_O2O (IntEnum == 5) resolves by name -> slot 7 on 12H head!
    h_in = torch.randn((4, 16), generator=torch.Generator().manual_seed(23521), dtype=torch.float32)
    uh_12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12)).eval()
    ho_12 = uh_12(h_in)
    assert len(ho_12.horizon_names) == 12
    assert int(HorizonId.H_O2O) == 5 and ho_12.horizon_names[5] != "H_O2O"
    assert ho_12.horizon_names[7] == "H_O2O"
    idx_enum = V15IntraFamilyCoupling._resolve_horizon_output_index(ho_12, HorizonId.H_O2O)
    idx_none = V15IntraFamilyCoupling._resolve_horizon_output_index(ho_12, None)
    assert idx_enum == 7 and idx_none == 7
    # Raw int 5 still explicitly selects slot 5 (backwards-compatible explicit index)
    assert V15IntraFamilyCoupling._resolve_horizon_output_index(ho_12, 5) == 5
    # Absent HorizonId fails closed with ValueError on 10H head (no intraday H_4H)
    uh_10 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=10)).eval()
    ho_10 = uh_10(h_in)
    assert V15IntraFamilyCoupling._resolve_horizon_output_index(ho_10, HorizonId.H_O2O) == (
        tuple(ho_10.horizon_names).index("H_O2O")
    )
    _canon_10_aliases = {
        HorizonId.H_7D: ("H_1W", "H_7D"),
        HorizonId.H_1M: ("H_1MTH", "H_1M"),
        HorizonId.H_3M: ("H_3MTH", "H_3M"),
    }
    ho_10_names = tuple(ho_10.horizon_names)
    absent_h = [
        hid
        for hid in HorizonId
        if not any(nm in ho_10_names for nm in _canon_10_aliases.get(hid, (hid.name,)))
    ]
    assert absent_h, f"Expected genuinely absent 12H-only horizons on 10H head {ho_10_names!r}"
    for hid_abs in absent_h:
        with pytest.raises(ValueError, match="not present"):
            V15IntraFamilyCoupling._resolve_horizon_output_index(ho_10, hid_abs)

    # 2) CARBON-XSEAM-P0-3: preserve signed tri-state {-1, 0, +1} in optional factor bridge
    seen_masks: list[Tensor] = []

    class _SpyBridge(nn.Module):
        enabled: bool = True

        def forward(
            self,
            h: Tensor,
            factors: Tensor,
            *,
            factor_presence_i8: Tensor | None = None,
            fm8_partition_ids: Tensor | None = None,
        ) -> Tensor:
            _ = (factors, fm8_partition_ids)
            assert factor_presence_i8 is not None
            seen_masks.append(factor_presence_i8.detach().clone())
            return h

    spy = _SpyBridge()
    fac = torch.randn((4, 3), dtype=torch.float32)
    tri_vals = [[-1, 0, 1], [0, 1, -1], [1, -1, 0], [0, 0, 0]]
    expected_i8 = torch.tensor(tri_vals, dtype=torch.int8)
    for dt_i in (torch.int8, torch.int16, torch.int32, torch.int64):
        seen_masks.clear()
        apply_v15_optional_factor_bridge(
            h_in, spy, fac, factor_mask=torch.tensor(tri_vals, dtype=dt_i)
        )
        assert len(seen_masks) == 1 and seen_masks[0].dtype == torch.int8
        assert torch.equal(seen_masks[0], expected_i8), f"Tri-state corrupted for {dt_i}!"

    seen_masks.clear()
    b_mask = torch.tensor(
        [[True, False, True], [False, True, False], [True, True, False], [False, False, True]],
        dtype=torch.bool,
    )
    apply_v15_optional_factor_bridge(h_in, spy, fac, factor_mask=b_mask)
    assert torch.equal(
        seen_masks[0],
        torch.where(b_mask, torch.tensor(1, dtype=torch.int8), torch.tensor(-1, dtype=torch.int8)),
    )
    for bad_val in (2, -2):
        bad_m = expected_i8.to(torch.int64).clone()
        bad_m[0, 0] = bad_val
        with pytest.raises(ValueError, match="INVALID_FACTOR_MASK"):
            apply_v15_optional_factor_bridge(h_in, spy, fac, factor_mask=bad_m)
    for bad_dt in (torch.uint8, torch.float32):
        with pytest.raises(TypeError, match="INVALID_FACTOR_MASK"):
            apply_v15_optional_factor_bridge(
                h_in, spy, fac, factor_mask=torch.ones((4, 3), dtype=bad_dt)
            )

    # 3) #2351 CX-B6-1a: fm8_partitioned_gaussian_rank_features rejects bf16/fp16 with part_ids=None
    for low_dt in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_gaussian_rank_features(h_in.to(low_dt), fm8_partition_ids=None)
    with pytest.raises(ValueError):
        fm8_partitioned_gaussian_rank_features(h_in, fm8_partition_ids=None, clip_val=0.0)


def test_pass3_slice_a_p0_r1_p1_r2_r3_and_p2_r5_r6_r7() -> None:
    """Pass 3 Slice A (#2405): P0-P2A-R1, P1-P2A-R2/R3, P2-P2A-R5/R6/R7."""
    import os
    import subprocess
    import sys
    from enum import IntEnum

    from mars_titan.models.mmarrs.cognitive_core import TitansCognitiveCore
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CompactQuantToolAdapter
    from mars_titan.models.mmarrs.model import MMARRSConfig, MMARRSTitan
    from mars_titan.models.mmarrs.mor_loom_pc import (
        FinancialEnergyVerifier,
        HighSNRMoELayer,
        LoopedCrossAssetTransformer,
    )
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.factors_technical_indices_analytics import (
        FactorConditionedProjectionBridge,
        FactorProjectionBridgeConfig,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
        assert_v15_strict_fp32_runtime,
        fm8_partitioned_factor_decompose,
        fm8_partitioned_gaussian_rank_features,
        fm8_partitioned_median_and_mad,
        fm8_partitioned_order_stats_1d,
        fm8_partitioned_weighted_mean,
        fm8_partitioned_zscore_clip,
    )

    g = torch.Generator().manual_seed(24051)
    ts = 1_680_000_000_000_000_000
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)

    # P0-P2A-R1: TitansCognitiveCore + MMARRSTitan(F4) with coupling + bridge + fm8 (N>=2)
    cc = TitansCognitiveCore(
        hidden_dim=16, context_dim=8, core_dim=16, thinking_steps=1, use_context_engineer=False
    ).eval()
    c4 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F4", hidden_dim=16))
    fb = FactorConditionedProjectionBridge(
        FactorProjectionBridgeConfig(family_id="F4", hidden_dim=16, factor_dim=4, bottleneck_dim=8)
    ).eval()
    h4 = torch.randn((4, 16), generator=g, dtype=torch.float32)
    ctx4 = torch.randn((4, 8), generator=g, dtype=torch.float32)
    fac4 = torch.randn((4, 4), generator=g, dtype=torch.float32)
    vctx4 = V15CouplingContext(fm8_partition_id=pids, as_of_ts_ns=ts)
    cc_out = cc(
        h4, ctx4, v15_coupling=c4, v15_context=vctx4, v15_factor_bridge=fb, v15_factors=fac4
    )
    assert isinstance(cc_out, tuple) and torch.isfinite(cc_out[0]).all()

    m4 = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    b4 = _make_mmarrs_batch(
        4,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        seed=24052,
    )
    b4["fm8_partition_ids"] = pids
    o4 = m4.forward_session(
        b4, v15_coupling=c4, v15_context=vctx4, v15_factor_bridge=fb, v15_factors=fac4
    )
    assert torch.isfinite(o4["alpha"]).all()

    # P2-P2A-R7: model.py bridge-only mode forwards batch["fm8_partition_ids"] to cores
    seen_pids: list[Tensor | None] = []

    class _Fm8SpyBridge(nn.Module):
        enabled: bool = True

        def forward(
            self,
            h: Tensor,
            factors: Tensor,
            *,
            factor_presence_i8: Tensor | None = None,
            fm8_partition_ids: Tensor | None = None,
        ) -> Tensor:
            _ = (factors, factor_presence_i8)
            seen_pids.append(fm8_partition_ids)
            return h

    m4.forward_session(b4, v15_coupling=None, v15_factor_bridge=_Fm8SpyBridge(), v15_factors=fac4)
    assert len(seen_pids) >= 1 and all(p is not None and torch.equal(p, pids) for p in seen_pids), (
        f"Bridge-only MMARRSTitan dropped fm8_partition_ids: {seen_pids}"
    )

    # P1-P2A-R2: fresh-process pre-import new-API TF32 never crashes import & guard fails closed
    env_sub = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    pre_knobs = [
        "torch.backends.fp32_precision = 'tf32'",
        "torch.backends.cuda.matmul.fp32_precision = 'tf32'",
        "torch.backends.cudnn.fp32_precision = 'tf32'",
        "torch.backends.mkldnn.fp32_precision = 'tf32'",
        "torch.backends.mkldnn.matmul.fp32_precision = 'tf32'",
        (
            "torch.backends.cudnn.fp32_precision = 'ieee'; "
            "torch.backends.cudnn.conv.fp32_precision = 'tf32'"
        ),
    ]
    for stmt in pre_knobs:
        code = (
            "import sys, torch; sys.path.insert(0, 'src'); "
            f"{stmt}; "
            "from mars_titan.v15.tier_b.intra_family_deep_coupling import "
            "assert_v15_strict_fp32_runtime\n"
            "try:\n"
            "  assert_v15_strict_fp32_runtime()\n"
            "  raise SystemExit(2)\n"
            "except RuntimeError as e:\n"
            "  assert 'STRICT_FP32_POLICY_VIOLATION' in str(e), str(e)\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-W", "error", "-c", code],
            env=env_sub,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0 and proc.stdout.strip() == "OK", (
            f"Pre-import check failed for `{stmt}`: rc={proc.returncode} "
            f"out={proc.stdout!r} err={proc.stderr!r}"
        )
    # Fresh subprocess is knob-pure on import and passes after explicit runtime enforcement
    proc_clean = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            "import sys, torch; sys.path.insert(0, 'src'); "
            "b = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.conv.fp32_precision, "
            "torch.backends.cudnn.rnn.fp32_precision); "
            "from mars_titan.v15.tier_b.intra_family_deep_coupling import "
            "assert_v15_strict_fp32_runtime, configure_v15_strict_fp32_runtime; "
            "a = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.conv.fp32_precision, "
            "torch.backends.cudnn.rnn.fp32_precision); "
            "assert a == b, f'import mutated cudnn: {b!r} -> {a!r}'; "
            "configure_v15_strict_fp32_runtime(); "
            "assert_v15_strict_fp32_runtime(); print('CLEAN')",
        ],
        env=env_sub,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_clean.returncode == 0 and proc_clean.stdout.strip() == "CLEAN", proc_clean.stderr
    proc_cfg = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-c",
            "import sys, torch; sys.path.insert(0, 'src'); "
            "torch.backends.cuda.matmul.fp32_precision = 'tf32'; "
            "from mars_titan.v15.tier_b.intra_family_deep_coupling import "
            "assert_v15_strict_fp32_runtime, configure_v15_strict_fp32_runtime; "
            "configure_v15_strict_fp32_runtime(); "
            "assert_v15_strict_fp32_runtime(); print('CFG_OK')",
        ],
        env=env_sub,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cfg.returncode == 0 and proc_cfg.stdout.strip() == "CFG_OK", proc_cfg.stderr
    assert_v15_strict_fp32_runtime()

    # P1-P2A-R3: CompactQuantToolAdapter Tool 3 non-zero tool_out_proj US(N=4) vs US+Crypto(N=8)
    rng_snap = torch.random.get_rng_state()
    torch.manual_seed(24052)
    try:
        qta = CompactQuantToolAdapter(hidden_dim=16, context_dim=8).eval()
    finally:
        torch.random.set_rng_state(rng_snap)
    with torch.no_grad():
        qta.tool_out_proj.weight.copy_(
            torch.randn(qta.tool_out_proj.weight.shape, generator=g, dtype=torch.float32) * 0.2
        )
    h_us = torch.randn((4, 16), generator=g, dtype=torch.float32)
    c_us = torch.randn((4, 8), generator=g, dtype=torch.float32)
    wp_us = torch.randn((4,), generator=g, dtype=torch.float32) * 0.05
    h_cr = torch.randn((4, 16), generator=g, dtype=torch.float32) * 50.0
    c_cr = torch.randn((4, 8), generator=g, dtype=torch.float32) * 50.0
    wp_cr = torch.randn((4,), generator=g, dtype=torch.float32) * 0.5
    h_mix = torch.cat([h_us, h_cr], dim=0)
    c_mix = torch.cat([c_us, c_cr], dim=0)
    wp_mix = torch.cat([wp_us, wp_cr], dim=0)
    p_us = torch.full((4,), 17, dtype=torch.int64)
    p_mix = torch.tensor([17, 17, 17, 17, 52, 52, 52, 52], dtype=torch.int64)
    # Non-vacuous control: unpartitioned bleeds across N=4 vs N=8
    o_u4, d_u4 = qta(h_us, ctx=c_us, w_prev=wp_us)
    o_u8, d_u8 = qta(h_mix, ctx=c_mix, w_prev=wp_mix)
    assert float((o_u8[:4] - o_u4).abs().max().item()) > 1e-3
    assert (
        float((d_u8["portfolio_weights"][:4] - d_u4["portfolio_weights"]).abs().max().item()) > 1e-3
    )
    # FM-8 partitioned: exact 0.000e+00 parity between US-only N=4 and US+Crypto N=8!
    o_p4, d_p4 = qta(h_us, ctx=c_us, w_prev=wp_us, fm8_partition_ids=p_us)
    o_p8, d_p8 = qta(h_mix, ctx=c_mix, w_prev=wp_mix, fm8_partition_ids=p_mix)
    assert torch.equal(o_p8[:4], o_p4), (
        f"Tool 3 cardinality bleed on h_out: {(o_p8[:4] - o_p4).abs().max().item():.3e}"
    )
    assert torch.equal(d_p8["portfolio_weights"][:4], d_p4["portfolio_weights"]), (
        "Tool 3 cardinality bleed on portfolio_weights"
    )

    # P2-P2A-R5: 4 FM-8 helpers reject bf16/fp16; weighted_mean 1D/2D ok, 3D ValueError
    x_f = torch.randn((4, 4), generator=g, dtype=torch.float32)
    w_f = torch.rand((4,), generator=g, dtype=torch.float32) + 0.1
    assert fm8_partitioned_weighted_mean(x_f, w_f, fm8_partition_ids=pids).shape == (4, 4)
    assert fm8_partitioned_weighted_mean(x_f[:, 0], w_f, fm8_partition_ids=pids).shape == (4,)
    with pytest.raises(ValueError):
        fm8_partitioned_weighted_mean(x_f.unsqueeze(0), w_f, fm8_partition_ids=pids)
    for dt_bad in (torch.bfloat16, torch.float16):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_weighted_mean(x_f.to(dt_bad), w_f, fm8_partition_ids=pids)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_weighted_mean(x_f, w_f.to(dt_bad), fm8_partition_ids=pids)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_median_and_mad(x_f.to(dt_bad), fm8_partition_ids=pids)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_order_stats_1d(x_f[:, 0].to(dt_bad), fm8_partition_ids=pids)
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            fm8_partitioned_factor_decompose(
                x_f.to(dt_bad), exposures=x_f[:, :2], fm8_partition_ids=pids
            )

    # HighSNRMoELayer backward guard under CPU bf16 autocast
    c3 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F3", hidden_dim=16))
    moe_l = HighSNRMoELayer(
        hidden_dim=16, context_dim=8, n_routed_experts=4, use_fused_blackwell_kernels=False
    ).eval()
    xm = torch.randn((4, 16), requires_grad=True)
    ym, _ = moe_l(xm, context=ctx4, v15_coupling=c3, v15_context=vctx4)
    with pytest.raises(RuntimeError, match="STRICT_FP32_POLICY_VIOLATION"):
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            ym.square().sum().backward()

    # LoopedCrossAssetTransformer placebo_context bf16 rejection + moe_mode="uniform"
    lcat_ver = FinancialEnergyVerifier(horizons=(1, 2, 5, 10, 21, 63))
    lcat_nomoe = LoopedCrossAssetTransformer(
        hidden_dim=16, context_dim=8, max_loops=2, use_moe=False, use_fused_blackwell_kernels=False
    ).eval()
    with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
        lcat_nomoe(
            h4,
            ctx4,
            head=m4.head,
            verifier=lcat_ver,
            placebo_context=ctx4.to(torch.bfloat16),
            v15_coupling=c3,
            v15_context=vctx4,
        )
    lcat_uni = LoopedCrossAssetTransformer(
        hidden_dim=16,
        context_dim=8,
        max_loops=2,
        use_moe=True,
        moe_mode="uniform",
        use_fused_blackwell_kernels=False,
    ).eval()
    moe_calls = 0
    orig_moe_hook = c3.apply_moe_regime_coupling

    def _spy_moe(*args: Any, **kwargs: Any) -> Any:
        nonlocal moe_calls
        moe_calls += 1
        return orig_moe_hook(*args, **kwargs)

    c3.apply_moe_regime_coupling = _spy_moe  # type: ignore[method-assign]
    lcat_uni(h4, ctx4, head=m4.head, verifier=lcat_ver, v15_coupling=c3, v15_context=vctx4)
    assert moe_calls >= 1, "moe_mode='uniform' skipped apply_moe_regime_coupling!"

    # P2-P2A-R6: ERA_ABSENT=-1 & 1D mask checks (pids=None/zscore/median) + foreign IntEnum
    m_era = torch.ones((4, 4), dtype=torch.int8)
    m_era[1, :] = -1
    rg_none = fm8_partitioned_gaussian_rank_features(x_f, fm8_partition_ids=None, mask=m_era)
    assert torch.all(rg_none[1] == 0.0), f"ERA_ABSENT=-1 row leaked: {rg_none[1]}"
    m_1d = torch.tensor([True, True, False, True], dtype=torch.bool)
    with pytest.raises(ValueError):
        fm8_partitioned_gaussian_rank_features(x_f, fm8_partition_ids=None, mask=m_1d)
    with pytest.raises(ValueError):
        fm8_partitioned_zscore_clip(x_f, fm8_partition_ids=pids, mask=m_1d)
    with pytest.raises(ValueError):
        fm8_partitioned_median_and_mad(x_f, fm8_partition_ids=pids, mask=m_1d)
    assert fm8_partitioned_zscore_clip(
        x_f, fm8_partition_ids=pids, mask=m_1d.unsqueeze(-1)
    ).shape == (4, 4)
    assert fm8_partitioned_median_and_mad(x_f, fm8_partition_ids=pids, mask=m_1d.unsqueeze(-1))[
        0
    ].shape == (4, 4)

    class _ForeignH(IntEnum):
        H_O2O = 5

    ho_12 = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=16, n_horizons=12)).eval()(h4)
    with pytest.raises(TypeError):
        V15IntraFamilyCoupling._resolve_horizon_output_index(ho_12, _ForeignH.H_O2O)


def test_pass3_p1_p2a_r4_step_matured_single_market_freeze_and_state_none_fm8() -> None:
    """Pass 3 P1-P2A-R4: single-market KS(lr=0, fm8=None) + MMARRS(state=None) FM-8."""
    import copy

    from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
        MarsTitan3MemConfig,
        MarsTitanThreeMemoryV3,
    )
    from mars_titan.models.mmarrs.model import MMARRSConfig, MMARRSTitan
    from mars_titan.models.mmarrs.neuro_brain_sota import (
        NeuroBrainConfig,
        StandaloneHolographicBrainModel,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
        V15KillSwitchSignal,
    )

    ts = 1_680_000_000_000_000_000
    ks_freeze = V15KillSwitchSignal(
        enabled=True,
        ttt_lr_scale=0.0,
        ttt_momentum_scale=0.0,
        decision_ts_ns=ts,
    )
    ctx_freeze_no_fm8 = V15CouplingContext(killswitch_signal=ks_freeze, as_of_ts_ns=ts)
    pids = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
    b4 = _make_mmarrs_batch(
        4,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        seed=24053,
    )
    y4 = (
        torch.randn((4, 1), generator=torch.Generator().manual_seed(24054), dtype=torch.float32)
        * 0.05
    )

    # 1) MMARRSTitan.step_matured(state=None) + FM-8: 0.000e+00 Crypto->US bleed in titans_state
    mm_a = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    mm_b = copy.deepcopy(mm_a).eval()
    c4 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F4", hidden_dim=16))
    ctx_fm8 = V15CouplingContext(fm8_partition_id=pids, as_of_ts_ns=ts)
    b4_shock = {k: v.clone() if isinstance(v, Tensor) else v for k, v in b4.items()}
    b4_shock["prices"][2:] = 1e6
    b4_shock["fundamentals"][2:] = -1e6
    y4_shock = y4.clone()
    y4_shock[2:] = 5.0
    st_a = mm_a.step_matured(
        None, matured_batch=b4, matured_targets=y4, v15_coupling=c4, v15_context=ctx_fm8
    )
    st_b = mm_b.step_matured(
        None,
        matured_batch=b4_shock,
        matured_targets=y4_shock,
        v15_coupling=c4,
        v15_context=ctx_fm8,
    )
    ts_a, ts_b = st_a["titans_state"], st_b["titans_state"]
    if "asset_keys" in ts_a:
        assert torch.equal(ts_a["asset_keys"], ts_b["asset_keys"])
    for k in ("fast", "fast_mom", "medium", "slow"):
        assert torch.equal(ts_a[k][:2], ts_b[k][:2]), f"state=None FM-8 leak on {k}"

    # 2) MMARRSTitan.step_matured single-market KS(lr=0, fm8=None) under F1 coupling (train())
    c1 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F1", hidden_dim=16))
    mm_f = copy.deepcopy(mm_a).train()
    with torch.no_grad():
        st_warm = mm_f.forward_session(b4)["state"]
        st_init = mm_f.step_matured(st_warm, matured_batch=b4, matured_targets=y4)
        st_init = mm_f.forward_session(b4, state=st_init)["state"]
    buf_before = {k: v.detach().clone() for k, v in mm_f.named_buffers()}
    ts_before = {
        k: v.detach().clone() if isinstance(v, Tensor) else copy.deepcopy(v)
        for k, v in st_init["titans_state"].items()
    }
    st_after = mm_f.step_matured(
        st_init,
        matured_batch=b4,
        matured_targets=y4,
        v15_coupling=c1,
        v15_context=ctx_freeze_no_fm8,
    )
    mut_mm = [k for k, v in mm_f.named_buffers() if not torch.equal(v, buf_before[k])]
    assert mut_mm == [], f"MMARRSTitan buffers mutated under single-market KS(lr=0): {mut_mm}"
    for k, prev_v in ts_before.items():
        cur_v = st_after["titans_state"][k]
        if isinstance(prev_v, Tensor):
            assert cur_v.shape == prev_v.shape and torch.equal(cur_v, prev_v), (
                f"MMARRSTitan titans_state[{k}] drifted under KS(lr=0)"
            )

    # 3) StandaloneHolographicBrainModel (F2) single-market KS(lr=0, fm8=None) (train())
    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
        )
    ).train()
    c2 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F2", hidden_dim=16))
    with torch.no_grad():
        nb_st = nb.forward_session(b4)["state"]
    nb_buf_before = {k: v.detach().clone() for k, v in nb.named_buffers()}
    nb.step_matured(
        nb_st,
        matured_targets=y4,
        v15_coupling=c2,
        v15_context=ctx_freeze_no_fm8,
    )
    mut_nb = [k for k, v in nb.named_buffers() if not torch.equal(v, nb_buf_before[k])]
    assert mut_nb == [], f"NeuroBrain buffers mutated under single-market KS(lr=0): {mut_nb}"

    # 4) 3MEM (F1) train() single-market KS(lr=0, fm8=None) freezes tool_balance_bias
    m3 = MarsTitanThreeMemoryV3(
        MarsTitan3MemConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_f4_quant_tool_adapter=True,
            use_fused_blackwell_kernels=False,
        )
    ).train()
    with torch.no_grad():
        m3_st = m3.forward_session(b4)["state"]
    m3_buf_before = {k: v.detach().clone() for k, v in m3.named_buffers()}
    m3.step_matured(
        m3_st,
        matured_batch=b4,
        matured_targets=y4,
        v15_coupling=c1,
        v15_context=ctx_freeze_no_fm8,
    )
    mut_m3 = [k for k, v in m3.named_buffers() if not torch.equal(v, m3_buf_before[k])]
    assert mut_m3 == [], f"3MEM buffers mutated under single-market KS(lr=0): {mut_m3}"
    # Non-vacuous control: lr=1.0 DOES mutate tool_balance_bias on 3MEM
    ks_live = V15KillSwitchSignal(
        enabled=True, ttt_lr_scale=1.0, ttt_momentum_scale=1.0, decision_ts_ns=ts
    )
    m3.step_matured(
        m3_st,
        matured_batch=b4,
        matured_targets=y4,
        v15_coupling=c1,
        v15_context=V15CouplingContext(killswitch_signal=ks_live, as_of_ts_ns=ts),
    )
    assert not torch.equal(
        m3.quant_tool_adapter.tool_balance_bias,
        m3_buf_before["quant_tool_adapter.tool_balance_bias"],
    )


def test_pass3_slice_b_all_p1_and_p2_remediations() -> None:
    """Pass 3 Slice B (#2405): P1-B6P2B-P2-1..4 and P2-B6P2B-P2-1..3."""
    import copy
    import gc

    from torch.utils.checkpoint import checkpoint

    from mars_titan.models.mmarrs.dl_training_sota import adaptive_gradient_clip_
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import (
        MarsTitan3MemConfig,
        MarsTitanThreeMemoryV3,
    )
    from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
        _F5_CKPT_RECOMP_SCOPES,
        MarsTitanF5Config,
        build_mars_titan_f5_apex_agentic,
    )
    from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
        attach_massive_tool_arsenal_32_to_f4,
    )
    from mars_titan.models.mmarrs.model import MMARRSConfig, MMARRSTitan
    from mars_titan.models.mmarrs.omni_5family_grand_synthesis_sota import (
        MarsTitanOmni5FamilyApex,
        Omni5FamilyConfig,
    )
    from mars_titan.v15.contracts.types import DataMode
    from mars_titan.v15.families.unified_horizon_head import (
        UnifiedHorizonHead,
        UnifiedHorizonHeadConfig,
    )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
        V15KillSwitchSignal,
    )

    ts = 1_680_000_000_000_000_000
    g = torch.Generator().manual_seed(24055)

    # P1-B6P2B-P2-1 + P2-B6P2B-P2-3: F5 batch["fm8_partition_ids"] on N>0 & N==0 decision
    f5 = build_mars_titan_f5_apex_agentic(
        MarsTitanF5Config(
            hidden_dim=32,
            prices_dim=16,
            fundamentals_dim=8,
            macro_dim=8,
            news_dim=8,
            charts_dim=16,
            physics_dim=8,
            max_loops=2,
            use_holonic_multiscale=True,
        )
    ).eval()
    c5 = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F5", hidden_dim=32, enabled=True, data_mode=DataMode.MODE_A_PRE2024
        )
    )
    uh = UnifiedHorizonHead(UnifiedHorizonHeadConfig(hidden_dim=32)).eval()
    b8 = {
        "prices": torch.randn((8, 16), generator=g, dtype=torch.float32),
        "fm8_partition_ids": torch.full((8,), 17, dtype=torch.int64),
    }
    o_f5_none = f5(b8, v15_coupling=c5, v15_context=None, v15_unified_horizon_head=uh)
    o_f5_ctx = f5(
        b8,
        v15_coupling=c5,
        v15_context=V15CouplingContext(as_of_ts_ns=ts),
        v15_unified_horizon_head=uh,
    )
    assert "decision" in o_f5_none.get("v15_coupling", {})
    assert "decision" in o_f5_ctx.get("v15_coupling", {})
    b0 = {
        "prices": torch.zeros((0, 16), dtype=torch.float32),
        "fm8_partition_ids": torch.empty((0,), dtype=torch.int64),
    }
    o_f5_empty = f5(b0, v15_coupling=c5, v15_context=None, v15_unified_horizon_head=uh)
    assert "decision" in o_f5_empty.get("v15_coupling", {})

    # P1-B6P2B-P2-2: F5 inner ckpt train() + bwd in 2nd step_scope + repeated calls
    ctx1 = torch.randn((8, 12), generator=g, dtype=torch.float32) * 3.0
    ctx2 = torch.randn((8, 12), generator=g, dtype=torch.float32) * 3.0
    mm1 = torch.ones((8, 5), dtype=torch.float32)
    mm2 = torch.zeros((8, 5), dtype=torch.float32)
    for reent in (False, True):
        # (a) moe_trunk single & double call in train(), backward inside unrelated step_scope(ctx2)
        mt_ref = copy.deepcopy(f5.moe_trunk).train()
        mt_ck = copy.deepcopy(f5.moe_trunk).train()
        u_r = torch.randn((8, 32), generator=g, dtype=torch.float32).requires_grad_(True)
        u_c = u_r.detach().clone().requires_grad_(True)
        with mt_ref.step_scope(ctx1, None, None):
            yr = mt_ref(mt_ref(u_r))
        yr.square().sum().backward()
        with mt_ck.step_scope(ctx1, None, None):
            yc = checkpoint(lambda x, _m=mt_ck: _m(_m(x)), u_c, use_reentrant=reent)
        with mt_ck.step_scope(ctx2, None, None) as scope2:
            yc.square().sum().backward()
        assert torch.equal(yr, yc), f"moe_trunk fwd diff reent={reent}"
        assert torch.equal(u_r.grad, u_c.grad), (
            f"moe_trunk train() grad diff reent={reent}: "
            f"{(u_r.grad - u_c.grad).abs().max().item():.3e}"
        )
        assert scope2["z_losses"] == [] and scope2["load_ratios"] == []
        for (kn, br), (_, bc) in zip(mt_ref.named_buffers(), mt_ck.named_buffers(), strict=True):
            assert torch.equal(br, bc), f"moe_trunk buffer {kn} drift reent={reent}"

        # (b) f5_head (holonic_tower) repeated 2 calls in one checkpoint in train() + outer scope2
        hd_ref = copy.deepcopy(f5.f5_head).train()
        hd_ck = copy.deepcopy(f5.f5_head).train()
        h_r = torch.randn((8, 32), generator=g, dtype=torch.float32).requires_grad_(True)
        h_c = h_r.detach().clone().requires_grad_(True)
        with hd_ref.step_scope(mm1):
            dr1 = hd_ref(h_r)["alpha"]
            dr2 = hd_ref(h_r * 0.9)["alpha"]
        (dr1 + dr2).square().sum().backward()
        with hd_ck.step_scope(mm1):
            dc = checkpoint(
                lambda x, _h=hd_ck: _h(x)["alpha"] + _h(x * 0.9)["alpha"],
                h_c,
                use_reentrant=reent,
            )
        with hd_ck.step_scope(mm2) as hscope2:
            dc.square().sum().backward()
        assert torch.equal(dr1 + dr2, dc), f"f5_head fwd diff reent={reent}"
        assert torch.equal(h_r.grad, h_c.grad), (
            f"f5_head repeated train() grad diff reent={reent}: "
            f"{(h_r.grad - h_c.grad).abs().max().item():.3e}"
        )
        assert hscope2["holonic_diags"] == [] and hscope2["last_coherence"] == []
        for (kn, br), (_, bc) in zip(hd_ref.named_buffers(), hd_ck.named_buffers(), strict=True):
            assert torch.equal(br, bc), f"f5_head buffer {kn} drift reent={reent}"

        # (c) step_scope entered INSIDE checkpoint with ctx depending on u (requires_grad=True)
        mt_ir = copy.deepcopy(f5.moe_trunk).train()
        mt_ic = copy.deepcopy(f5.moe_trunk).train()
        ui_r = torch.randn((8, 32), generator=g, dtype=torch.float32).requires_grad_(True)
        ui_c = ui_r.detach().clone().requires_grad_(True)

        def _inner_fn(mod: nn.Module, x: Tensor) -> Tensor:
            with mod.step_scope(x[:, :12] * 2.0, None, None):
                return mod(x)

        _inner_fn(mt_ir, ui_r).square().sum().backward()
        checkpoint(
            lambda x, _m=mt_ic: _inner_fn(_m, x), ui_c, use_reentrant=reent
        ).square().sum().backward()
        assert torch.equal(ui_r.grad, ui_c.grad), f"inner step_scope grad diff reent={reent}"

    del yr, yc, dr1, dr2, dc
    gc.collect()
    assert len(_F5_CKPT_RECOMP_SCOPES) == 0

    # P1-B6P2B-P2-3: attach_massive_tool_arsenal_32_to_f4 default require_matured=v15_active
    for host_kind in ("3mem", "mmarrs"):
        if host_kind == "3mem":
            host: nn.Module = MarsTitanThreeMemoryV3(
                MarsTitan3MemConfig(
                    hidden_dim=16,
                    prices_dim=16,
                    fundamentals_dim=4,
                    macro_dim=4,
                    news_dim=4,
                    charts_dim=4,
                    physics_dim=4,
                    max_loops=1,
                    use_fused_blackwell_kernels=False,
                )
            ).eval()
        else:
            host = MMARRSTitan(
                MMARRSConfig(
                    hidden_dim=16,
                    prices_dim=16,
                    fundamentals_dim=4,
                    macro_dim=4,
                    news_dim=4,
                    charts_dim=4,
                    physics_dim=4,
                    max_loops=1,
                    use_fused_blackwell_kernels=False,
                )
            ).eval()
        host.train()
        attach_massive_tool_arsenal_32_to_f4(
            host,
            market="CRYPTO",
            top_k=4,
            tool_rank=4,
        )
        ars = host.massive_tool_arsenal_32
        c_on = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F4", hidden_dim=16))
        bh = _make_mmarrs_batch(
            4,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            seed=24056,
        )
        bh["fm8_partition_ids"] = torch.tensor([17, 17, 52, 52], dtype=torch.int64)
        yh = torch.randn((4, 1), generator=g, dtype=torch.float32) * 0.05
        with torch.no_grad():
            st_h = host.forward_session(bh, v15_coupling=c_on)["state"]
        buf_snap = {k: v.detach().clone() for k, v in host.named_buffers()}
        with pytest.raises(ValueError):
            host.step_matured(st_h, matured_batch=bh, matured_targets=yh, v15_coupling=c_on)
        assert float(ars.grpo_loto_updates.item()) == 0.0
        assert all(torch.equal(v, buf_snap[k]) for k, v in host.named_buffers())
        # Valid matured (< t) timestamp succeeds in train() mode
        host.step_matured(
            st_h,
            matured_batch=bh,
            matured_targets=yh,
            v15_coupling=c_on,
            matured_at_ts_ns=ts - 1,
            decision_ts_ns=ts,
            is_oof=True,
        )
        assert float(ars.grpo_loto_updates.item()) == 1.0

    # P1-B6P2B-P2-4 + P2-B6P2B-P2-1 + P2-B6P2B-P2-3 (OMNI)
    omni_a = MarsTitanOmni5FamilyApex(Omni5FamilyConfig(hidden_dim=16, max_loops=2)).eval()
    omni_b = copy.deepcopy(omni_a).eval()
    c_om = V15IntraFamilyCoupling(
        V15DeepCouplingConfig(
            family_id="F1",
            hidden_dim=16,
            yaad_huber_delta=0.1,
        )
    )
    h_om = torch.randn((8, 16), generator=g, dtype=torch.float32)
    ks_sc = V15KillSwitchSignal(
        enabled=True,
        ttt_lr_scale=0.5,
        ttt_momentum_scale=0.5,
        miras_yaad_damping_scale=0.7,
        decision_ts_ns=ts,
    )
    ks_1d1 = V15KillSwitchSignal(
        enabled=True,
        ttt_lr_scale=torch.tensor([0.5], dtype=torch.float32),
        ttt_momentum_scale=torch.tensor([0.5], dtype=torch.float32),
        miras_yaad_damping_scale=torch.tensor([0.7], dtype=torch.float32),
        decision_ts_ns=ts,
    )
    oa = omni_a.forward_latent(
        h_om,
        update_traces=True,
        v15_coupling=c_om,
        v15_context=V15CouplingContext(killswitch_signal=ks_sc, as_of_ts_ns=ts),
    )
    ob = omni_b.forward_latent(
        h_om,
        update_traces=True,
        v15_coupling=c_om,
        v15_context=V15CouplingContext(
            killswitch_signal=ks_1d1, as_of_ts_ns=torch.full((8,), ts, dtype=torch.int64)
        ),
    )
    assert float((oa["alpha"] - ob["alpha"]).abs().max().item()) <= 1e-6
    for (kn, ba), (_, bb) in zip(omni_a.named_buffers(), omni_b.named_buffers(), strict=True):
        assert float((ba.float() - bb.float()).abs().max().item()) <= 1e-6, f"OMNI buf {kn} diff"
    # Default delta=None (config.yaad_huber_delta) & explicit delta=0.05 parity vs scalar clock
    for yd_val in (None, 0.05):
        omni_c = copy.deepcopy(omni_a).eval()
        omni_d = copy.deepcopy(omni_a).eval()
        ks_d_sc = V15KillSwitchSignal(
            enabled=True,
            ttt_lr_scale=0.5,
            ttt_momentum_scale=0.5,
            miras_yaad_delta=yd_val,
            decision_ts_ns=ts,
        )
        oc = omni_c.forward_latent(
            h_om,
            update_traces=True,
            v15_coupling=c_om,
            v15_context=V15CouplingContext(killswitch_signal=ks_d_sc, as_of_ts_ns=ts),
        )
        od = omni_d.forward_latent(
            h_om,
            update_traces=True,
            v15_coupling=c_om,
            v15_context=V15CouplingContext(
                killswitch_signal=ks_d_sc, as_of_ts_ns=torch.full((8,), ts, dtype=torch.int64)
            ),
        )
        assert float((oc["alpha"] - od["alpha"]).abs().max().item()) <= 1e-6
        for (kn, bc), (_, bd) in zip(omni_c.named_buffers(), omni_d.named_buffers(), strict=True):
            assert float((bc.float() - bd.float()).abs().max().item()) <= 1e-6, (
                f"OMNI yd={yd_val} buf {kn} diff"
            )
    # Invalid miras_yaad_delta / miras_yaad_damping_scale shape rejected
    ks_bad_delta = V15KillSwitchSignal(
        enabled=True,
        ttt_lr_scale=0.5,
        miras_yaad_delta=torch.full((2, 4), 0.1, dtype=torch.float32),
        decision_ts_ns=ts,
    )
    with pytest.raises(ValueError):
        omni_a.forward_latent(
            h_om,
            update_traces=True,
            v15_coupling=c_om,
            v15_context=V15CouplingContext(
                killswitch_signal=ks_bad_delta,
                as_of_ts_ns=torch.full((8,), ts, dtype=torch.int64),
            ),
        )
    ks_bad_dmp = V15KillSwitchSignal(
        enabled=True,
        ttt_lr_scale=0.5,
        miras_yaad_damping_scale=torch.full((3,), 0.5, dtype=torch.float32),
        decision_ts_ns=ts,
    )
    with pytest.raises(ValueError):
        omni_a.forward_latent(
            h_om,
            update_traces=True,
            v15_coupling=c_om,
            v15_context=V15CouplingContext(
                killswitch_signal=ks_bad_dmp,
                as_of_ts_ns=torch.full((8,), ts, dtype=torch.int64),
            ),
        )
    # OMNI forward_sequence wrong-len list v15_context -> ValueError
    with pytest.raises(ValueError):
        omni_a.forward_sequence(
            torch.stack([h_om, h_om, h_om], dim=0),
            v15_coupling=c_om,
            v15_context=[V15CouplingContext(as_of_ts_ns=ts)],
        )
    # OMNI B8-only dict forward forwards batch["fm8_partition_ids"]
    omni_seen: list[Tensor | None] = []

    class _OmniSpyBridge(nn.Module):
        enabled: bool = True

        def forward(
            self,
            h: Tensor,
            factors: Tensor,
            *,
            factor_presence_i8: Tensor | None = None,
            fm8_partition_ids: Tensor | None = None,
        ) -> Tensor:
            _ = (factors, factor_presence_i8)
            omni_seen.append(fm8_partition_ids)
            return h

    p_om = torch.tensor([17, 17, 17, 17, 52, 52, 52, 52], dtype=torch.int64)
    omni_a(
        {"prices": h_om, "fm8_partition_ids": p_om},
        update_traces=False,
        v15_coupling=None,
        v15_factor_bridge=_OmniSpyBridge(),
        v15_factors=torch.randn((8, 4), dtype=torch.float32),
    )
    assert len(omni_seen) == 1 and omni_seen[0] is not None and torch.equal(omni_seen[0], p_om)

    # P2-B6P2B-P2-2: AGC clips finite 1e20/3e38 FP32 & 1e200 FP64 while keeping +-Inf
    for mag in (1e20, 3.0e38):
        p_exp = nn.Parameter(torch.ones((2, 4), dtype=torch.float32))
        p_exp.grad = torch.tensor(
            [[mag, -mag, 0.0, 0.0], [float("inf"), float("-inf"), 1.0, 0.0]],
            dtype=torch.float32,
        )
        adaptive_gradient_clip_([p_exp], clip_factor=0.01, eps=1e-3, strict_v15_fp32=True)
        assert torch.isfinite(p_exp.grad[0]).all()
        assert 0.0 < float(p_exp.grad[0].abs().max().item()) <= 0.02
        assert torch.isposinf(p_exp.grad[1, 0]) and torch.isneginf(p_exp.grad[1, 1])
        assert float(p_exp.grad[1, 2].item()) == 1.0 and not torch.isnan(p_exp.grad).any()
    p64 = nn.Parameter(torch.ones((1, 4), dtype=torch.float64))
    p64.grad = torch.full((1, 4), 1e200, dtype=torch.float64)
    adaptive_gradient_clip_([p64], clip_factor=0.01, eps=1e-3, strict_v15_fp32=True)
    assert torch.isfinite(p64.grad).all() and 0.0 < float(p64.grad.abs().max().item()) <= 0.02


def test_pass4_slice_a_p0_sentinel_p1_ne_ema_dual_axis_and_p2_counters() -> None:
    """Pass 4 Slice A (#2459): P0-P2A-P3-1, P1-P2A-P3-2/3, P2-P2A-P3-4/5."""
    import copy

    import mars_titan.v15.tier_b.intra_family_deep_coupling as dc_mod
    from mars_titan.models.mmarrs.mars_titan_3mem_sota import CompactQuantToolAdapter
    from mars_titan.models.mmarrs.model import MMARRSConfig, MMARRSTitan
    from mars_titan.models.mmarrs.mor_loom_pc import (
        FinancialEnergyVerifier,
        LoopedCrossAssetTransformer,
    )
    from mars_titan.models.mmarrs.neuro_brain_sota import (
        NeuroBrainConfig,
        StandaloneHolographicBrainModel,
    )
    from mars_titan.models.mmarrs.neuromod_memory import _ASSET_ID_SENTINEL
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        V15CouplingContext,
        V15DeepCouplingConfig,
        V15IntraFamilyCoupling,
        V15KillSwitchSignal,
    )

    ts = 1_680_000_000_000_000_000
    g = torch.Generator().manual_seed(24591)
    c1 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F1", hidden_dim=16))
    c2 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F2", hidden_dim=16))
    c3 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F3", hidden_dim=16))
    c4 = V15IntraFamilyCoupling(V15DeepCouplingConfig(family_id="F4", hidden_dim=16))

    b6 = _make_mmarrs_batch(
        6,
        fundamentals_dim=4,
        macro_dim=4,
        news_dim=4,
        charts_dim=4,
        physics_dim=4,
        seed=24592,
    )
    b6["asset_ids"] = torch.arange(100, 106, dtype=torch.int64)
    y6 = torch.randn((6, 1), generator=g, dtype=torch.float32) * 0.2
    y6_shock = torch.full((6, 1), 100.0, dtype=torch.float32)
    y6_next = torch.randn((6, 1), generator=g, dtype=torch.float32) * 0.15
    q_zero = torch.zeros((6, 16), dtype=torch.float32)

    # 1) P0-P2A-P3-1 + P1-P2A-P3-2 + P2-P2A-P3-4: scalar / 0-D / 1-D KS(lr=0) on both Titans types
    for use_dual in (False, True):
        mm_base = MMARRSTitan(
            MMARRSConfig(
                hidden_dim=16,
                prices_dim=16,
                fundamentals_dim=4,
                macro_dim=4,
                news_dim=4,
                charts_dim=4,
                physics_dim=4,
                max_loops=1,
                use_dual_axis_titans=use_dual,
                use_fused_blackwell_kernels=False,
            )
        ).eval()
        with torch.no_grad():
            st0 = mm_base.forward_session(b6)["state"]
            st_warm = mm_base.step_matured(st0, matured_batch=b6, matured_targets=y6)
            out_pre = mm_base.forward_session(b6, state=copy.deepcopy(st_warm))
            st_warm = out_pre["state"]
            read_pre, diag_pre = mm_base.neuromod_memory.read(
                q_zero, st_warm["titans_state"], asset_ids=b6["asset_ids"]
            )
            assert float(diag_pre["mem_norm"].item()) > 0.0, "Non-vacuous warm memory required"

            # Clean reference next live step (never saw frozen shock)
            mm_ref = copy.deepcopy(mm_base).eval()
            st_ref_live = mm_ref.step_matured(
                copy.deepcopy(st_warm), matured_batch=b6, matured_targets=y6_next
            )
            read_ref_live, _ = mm_ref.neuromod_memory.read(
                q_zero, st_ref_live["titans_state"], asset_ids=b6["asset_ids"]
            )

            # Non-vacuous positive control: live shock (lr=1.0) DOES mutate ne_ema / hrr_slots_used
            mm_live = copy.deepcopy(mm_base).eval()
            ks_live = V15KillSwitchSignal(
                enabled=True, ttt_lr_scale=1.0, ttt_momentum_scale=1.0, decision_ts_ns=ts
            )
            st_live = mm_live.step_matured(
                copy.deepcopy(st_warm),
                matured_batch=b6,
                matured_targets=y6_shock,
                v15_coupling=c1,
                v15_context=V15CouplingContext(killswitch_signal=ks_live, as_of_ts_ns=ts),
            )
            if not use_dual:
                assert float(st_live["ne_ema_mean"].item()) > 1.0
            else:
                assert float(st_live["titans_state"]["ne_ema_mean"].item()) > 1.0
            if "hrr_slots_used" in st_warm:
                assert not torch.equal(st_live["hrr_slots_used"], st_warm["hrr_slots_used"])

            for kind, lr_val, mom_val, as_of_v in (
                ("scalar", 0.0, 0.0, ts),
                ("0d", torch.tensor(0.0), torch.tensor(0.0), ts),
                (
                    "1d",
                    torch.zeros(6, dtype=torch.float32),
                    torch.zeros(6, dtype=torch.float32),
                    torch.full((6,), ts, dtype=torch.int64),
                ),
            ):
                ks0 = V15KillSwitchSignal(
                    enabled=True,
                    ttt_lr_scale=lr_val,
                    ttt_momentum_scale=mom_val,
                    decision_ts_ns=ts,
                )
                ctx0 = V15CouplingContext(killswitch_signal=ks0, as_of_ts_ns=as_of_v)

                # (a) Warm frozen step with 100.0 target shock
                mm_f = copy.deepcopy(mm_base).eval()
                buf_snap = {k: v.detach().clone() for k, v in mm_f.named_buffers()}
                st_f = mm_f.step_matured(
                    copy.deepcopy(st_warm),
                    matured_batch=b6,
                    matured_targets=y6_shock,
                    v15_coupling=c1,
                    v15_context=ctx0,
                )
                assert all(torch.equal(v, buf_snap[k]) for k, v in mm_f.named_buffers()), (
                    f"Buffer drifted use_dual={use_dual} kind={kind}"
                )
                ids_f = st_f["titans_state"]["asset_ids"]
                assert bool((ids_f[1:] >= ids_f[:-1]).all().item()), (
                    f"Unsorted asset_ids use_dual={use_dual} kind={kind}: {ids_f.tolist()}"
                )
                assert not bool((ids_f == -1).any().item())
                if int(ids_f.shape[0]) > 6:
                    assert bool((ids_f[6:] == _ASSET_ID_SENTINEL).all().item())
                read_f, diag_f = mm_f.neuromod_memory.read(
                    q_zero, st_f["titans_state"], asset_ids=b6["asset_ids"]
                )
                assert torch.equal(read_f, read_pre), (
                    f"Read drift use_dual={use_dual} kind={kind}: "
                    f"{(read_f - read_pre).abs().max().item():.3e}"
                )
                assert torch.equal(diag_f["mem_norm"], diag_pre["mem_norm"])
                out_post = mm_f.forward_session(b6, state=copy.deepcopy(st_f))
                assert torch.equal(out_post["alpha"], out_pre["alpha"]), (
                    f"Alpha drift post-freeze use_dual={use_dual} kind={kind}"
                )
                # ne_ema_* / last_ne_signal preserved on BOTH scalar and tensor freeze!
                for nk in ("ne_ema_mean", "ne_ema_var", "ne_ema_steps", "last_ne_signal"):
                    if nk in st_warm:
                        assert torch.equal(st_f[nk], st_warm[nk]), (
                            f"st[{nk}] mutated use_dual={use_dual} kind={kind}"
                        )
                    if nk in st_warm["titans_state"]:
                        assert torch.equal(st_f["titans_state"][nk], st_warm["titans_state"][nk]), (
                            f"titans_state[{nk}] mutated use_dual={use_dual} kind={kind}"
                        )
                # State counters preserved (P2-P2A-P3-4)
                if "hrr_slots_used" in st_warm:
                    assert torch.equal(st_f["hrr_slots_used"], st_warm["hrr_slots_used"])
                if "last_specialist_ics" in st_warm:
                    assert torch.equal(st_f["last_specialist_ics"], st_warm["last_specialist_ics"])

                # Next live step has NO -1, NO duplicate real IDs, exact read parity vs ref!
                st_next = mm_f.step_matured(st_f, matured_batch=b6, matured_targets=y6_next)
                ids_next = st_next["titans_state"]["asset_ids"]
                real_ids = ids_next[ids_next < _ASSET_ID_SENTINEL]
                assert torch.equal(real_ids, torch.arange(100, 106, dtype=torch.int64)), (
                    f"Corrupted next-step IDs use_dual={use_dual} kind={kind}: {real_ids.tolist()}"
                )
                read_next, _ = mm_f.neuromod_memory.read(
                    q_zero, st_next["titans_state"], asset_ids=b6["asset_ids"]
                )
                assert torch.equal(read_next, read_ref_live), (
                    f"Next-live-step read drift use_dual={use_dual} kind={kind}: "
                    f"{(read_next - read_ref_live).abs().max().item():.3e}"
                )

                # (b) Cold-start state=None freeze zeroes asset_lru_step (P2-P2A-P3-4)
                mm_cold = copy.deepcopy(mm_base).eval()
                st_cold = mm_cold.step_matured(
                    None,
                    matured_batch=b6,
                    matured_targets=y6_shock,
                    v15_coupling=c1,
                    v15_context=ctx0,
                )
                ts_cold = st_cold["titans_state"]
                for ck in ("asset_lru_step", "table_step", "steps", "asset_last_seen"):
                    if ck in ts_cold and isinstance(ts_cold[ck], Tensor):
                        assert bool((ts_cold[ck] == 0).all().item()), (
                            f"Cold {ck} not zeroed use_dual={use_dual} kind={kind}: {ts_cold[ck]}"
                        )

    # 2) P1-P2A-P3-3: DualAxisTitansMemory FM-8 cross-market isolation (state=None & cached)
    pids6 = torch.tensor([17, 17, 17, 52, 52, 52], dtype=torch.int64)
    ctx_fm8 = V15CouplingContext(fm8_partition_id=pids6, as_of_ts_ns=ts)
    b6_sh = {k: v.clone() if isinstance(v, Tensor) else v for k, v in b6.items()}
    b6_sh["prices"][3:] = 1e6
    b6_sh["fundamentals"][3:] = -1e6
    y6_sh = y6.clone()
    y6_sh[3:] = 1e6
    da_a = MMARRSTitan(
        MMARRSConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
            max_loops=1,
            use_dual_axis_titans=True,
            use_fused_blackwell_kernels=False,
        )
    ).eval()
    da_b = copy.deepcopy(da_a).eval()
    with torch.no_grad():
        # Non-vacuous control: without FM-8, DualAxis bleeds Crypto +1e6 into US fast[:3] & M_mkt
        da_u1, da_u2 = copy.deepcopy(da_a).eval(), copy.deepcopy(da_a).eval()
        su1 = da_u1.step_matured(None, matured_batch=b6, matured_targets=y6)
        su2 = da_u2.step_matured(None, matured_batch=b6_sh, matured_targets=y6_sh)
        assert (
            float((su1["titans_state"]["fast"][:3] - su2["titans_state"]["fast"][:3]).abs().max())
            > 1e-4
        )

        # state=None + FM-8 -> literal 0.000e+00 bleed across every DualAxis key
        sd_a = da_a.step_matured(
            None, matured_batch=b6, matured_targets=y6, v15_coupling=c4, v15_context=ctx_fm8
        )
        sd_b = da_b.step_matured(
            None, matured_batch=b6_sh, matured_targets=y6_sh, v15_coupling=c4, v15_context=ctx_fm8
        )
        for k, va in sd_a["titans_state"].items():
            vb = sd_b["titans_state"][k]
            if isinstance(va, Tensor):
                assert torch.equal(va, vb), f"DualAxis state=None FM-8 bleed on {k}"

        # cached warm state + FM-8 -> literal 0.000e+00 bleed & zero mutation
        warm_da = da_a.step_matured(
            da_a.forward_session(b6)["state"], matured_batch=b6, matured_targets=y6
        )
        sc_a = da_a.step_matured(
            copy.deepcopy(warm_da),
            matured_batch=b6,
            matured_targets=y6,
            v15_coupling=c4,
            v15_context=ctx_fm8,
        )
        sc_b = da_b.step_matured(
            copy.deepcopy(warm_da),
            matured_batch=b6_sh,
            matured_targets=y6_sh,
            v15_coupling=c4,
            v15_context=ctx_fm8,
        )
        for k, vw in warm_da["titans_state"].items():
            if isinstance(vw, Tensor):
                assert torch.equal(sc_a["titans_state"][k], vw)
                assert torch.equal(sc_b["titans_state"][k], vw)

    # 3) P2-P2A-P3-4: NeuroBrain hrr_slots_used & replay_slots_used preserved on KS(lr=0)
    nb = StandaloneHolographicBrainModel(
        NeuroBrainConfig(
            hidden_dim=16,
            prices_dim=16,
            fundamentals_dim=4,
            macro_dim=4,
            news_dim=4,
            charts_dim=4,
            physics_dim=4,
        )
    ).eval()
    with torch.no_grad():
        nb_st0 = nb.forward_session(b6)["state"]
        nb_warm = nb.step_matured(nb_st0, matured_targets=y6)
        nb_warm = nb.forward_session(b6, state=nb_warm)["state"]
        hrr_prev_nb = nb_warm["hrr_slots_used"].detach().clone()
        rep_prev_nb = nb_warm["replay_slots_used"].detach().clone()
        ks_0d = V15KillSwitchSignal(
            enabled=True, ttt_lr_scale=torch.tensor(0.0), ttt_momentum_scale=0.0, decision_ts_ns=ts
        )
        nb_frz = nb.step_matured(
            copy.deepcopy(nb_warm),
            matured_targets=y6_shock,
            v15_coupling=c2,
            v15_context=V15CouplingContext(killswitch_signal=ks_0d, as_of_ts_ns=ts),
        )
        assert torch.equal(nb_frz["hrr_slots_used"], hrr_prev_nb)
        assert torch.equal(nb_frz["replay_slots_used"], rep_prev_nb)
        nb_adv = nb.step_matured(copy.deepcopy(nb_warm), matured_targets=y6)
        assert not torch.equal(nb_adv["hrr_slots_used"], hrr_prev_nb)
        assert not torch.equal(nb_adv["replay_slots_used"], rep_prev_nb)

    # 4) P2-P2A-P3-5: __all__ export, Tool 3 singleton w_prev parity, LCAT optional kwargs bf16
    assert "configure_v15_strict_fp32_runtime" in dc_mod.__all__
    qta = CompactQuantToolAdapter(hidden_dim=16, context_dim=8).eval()
    with torch.no_grad():
        qta.tool_out_proj.weight.copy_(
            torch.randn(qta.tool_out_proj.weight.shape, generator=g, dtype=torch.float32) * 0.2
        )
    h1 = torch.randn((1, 16), generator=g, dtype=torch.float32)
    c_1 = torch.randn((1, 8), generator=g, dtype=torch.float32)
    wp1 = torch.tensor([0.04], dtype=torch.float32)
    h5 = torch.cat([h1, torch.randn((4, 16), generator=g, dtype=torch.float32) * 20.0], dim=0)
    c_5 = torch.cat([c_1, torch.randn((4, 8), generator=g, dtype=torch.float32) * 20.0], dim=0)
    wp5 = torch.cat([wp1, torch.randn((4,), generator=g, dtype=torch.float32) * 0.1], dim=0)
    p1 = torch.tensor([17], dtype=torch.int64)
    p5 = torch.tensor([17, 52, 52, 52, 52], dtype=torch.int64)
    o1, d1 = qta(h1, ctx=c_1, w_prev=wp1, fm8_partition_ids=p1)
    o5, d5 = qta(h5, ctx=c_5, w_prev=wp5, fm8_partition_ids=p5)
    h5_sh = h5.clone()
    h5_sh[1:] = -1e5
    c5_sh = c_5.clone()
    c5_sh[1:] = 1e5
    wp5_sh = wp5.clone()
    wp5_sh[1:] = 5.0
    o5_sh, d5_sh = qta(h5_sh, ctx=c5_sh, w_prev=wp5_sh, fm8_partition_ids=p5)
    # 1-2 ULP FP32 BLAS gemv(N=1) vs gemm(N=5); was 7.403e-3 before singleton dw alignment!
    assert float((o5[:1] - o1).abs().max().item()) <= 1e-6
    assert torch.equal(o5[:1], o5_sh[:1])
    assert torch.equal(d5["portfolio_weights"][:1], d1["portfolio_weights"])
    assert torch.equal(d5["portfolio_weights"][:1], d5_sh["portfolio_weights"][:1])

    lcat = LoopedCrossAssetTransformer(
        hidden_dim=16, context_dim=8, max_loops=1, use_moe=False, use_fused_blackwell_kernels=False
    ).eval()
    ver = FinancialEnergyVerifier(horizons=(1, 2, 5, 10, 21, 63))
    hx = torch.randn((4, 16), generator=g, dtype=torch.float32)
    cx = torch.randn((4, 8), generator=g, dtype=torch.float32)
    vctx = V15CouplingContext(
        fm8_partition_id=torch.tensor([17, 17, 52, 52], dtype=torch.int64), as_of_ts_ns=ts
    )
    for kw_name, bad_t in (
        ("conflict", torch.zeros((4, 1), dtype=torch.bfloat16)),
        ("w_opt", torch.zeros((4,), dtype=torch.bfloat16)),
        ("regime_vec", torch.zeros((8,), dtype=torch.bfloat16)),
    ):
        with pytest.raises(TypeError, match="STRICT_FP32_POLICY_VIOLATION"):
            lcat(
                hx,
                cx,
                head=da_a.head,
                verifier=ver,
                v15_coupling=c3,
                v15_context=vctx,
                **{kw_name: bad_t},
            )
