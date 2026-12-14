"""Comprehensive CPU invariant suite for Family 4 (TitansCognitiveCore + Massive 32-Tool Arsenal).

Verifies (strictly CPU-only, CUDA_VISIBLE_DEVICES="", zero Mode B reads):
  1. All 32 tools (`T01..T32`) individually under full inputs, zero-vol/zero-ADV, NaN/Inf,
     missing/late/stale-PIT (`ERA_ABSENT=-1`, `STALE_PIT=0`, `FRESH=1`), and contradictory
     multi-tool market regimes (trend vs reversion, fresh price vs hostile news/fundamentals).
  2. Strict causality (`0-ULP` future-session `t' > t` perturbation invariance) and
     `reset_memory()` bit-exact reproducibility across multi-session rollouts.
  3. FM-8 `0-ULP` cross-market isolation on:
     - `MassiveQuantToolArsenal32` with BOTH `use_causal_mad_tool_norm=False` and `True`,
     - `attach_massive_tool_arsenal_32_to_f4.step_matured` (`grpo_loto_prior_bias_fm8` live,
       global `grpo_loto_prior_bias == 0.0`, `0-ULP` isolation across US vs CN/CRYPTO),
     - `DifferentiableQuantToolbox` Tools 0, 1, 3, 6, 7 + `verify_structure` +
       `estimate_hypothesis`.
  4. Contractive dynamical core (`_WeightTiedContractiveCore` & `TitansCognitiveCore`):
     - Certified `lipschitz_upper_bound < 1.0` & empirical Jacobian `||J_h||_2 < UB < 1.0`,
     - 12-step rollout monotonic contraction/stability without blowup,
     - Single-NaN-row isolation (`24/24` finite rows, finite `ponder_kl_loss` & `tool_aux_loss`,
       `0*NaN` backward immunity with `row0.grad == 0.0` and 100% finite parameter gradients).
  5. Toggleable `EXP-NEXT-4` (`use_causal_mad_tool_norm: bool = False`):
     - Exact `0.000e+00 / 0-ULP` forward, buffer, and backward parity when OFF (`30` exact params),
     - Single-outlier immunity when ON (healthy assets preserved under a `50.0` spike where
       legacy z-score collapses healthy std by `>5x`), 3-tier scale fallback (`MAD -> IQR -> RMS`),
       `0-ULP` cached vs uncached parity, `0*NaN` backward immunity, `0` Dynamo graph breaks,
       and `0` hidden host syncs (`audit_zero_host_syncs`, `scan_file_for_hidden_syncs`,
       `ZeroSyncAndCuSolverDispatchGuard`).
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.cognitive_core import (
    DifferentiableQuantToolbox,
    LiquidNeuralODECore,
    TitansCognitiveCore,
)
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    CANONICAL_FM8_PART_IDS_9,
    MASSIVE_TOOL_CATALOG_32,
    NUM_ARSENAL_TOOLS,
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
    NamedMarketFeatureBundle,
    VectorizedMarketSignalBank32,
    _align_prev_alpha_by_uid,
    _causal_rolling_macro_t29,
    attach_massive_tool_arsenal_32_to_f4,
)
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
ARSENAL_SRC = (
    REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "massive_tool_arsenal_32_sota.py"
)
COGCORE_SRC = REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "cognitive_core.py"


def _make_full_batch(
    n: int,
    *,
    seed: int = 101,
    fm8_ids: torch.Tensor | None = None,
    include_cs_hl2: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    b: dict[str, torch.Tensor] = dict(
        prices=torch.randn((n, 19), generator=g) * 0.05,
        fundamentals=torch.randn((n, 16), generator=g),
        macro=torch.randn((n, 12), generator=g),
        news=torch.randn((n, 16), generator=g),
        charts=torch.randn((n, 16), generator=g),
        physics=torch.randn((n, 24), generator=g),
        context=torch.randn((n, 12), generator=g),
        exposures=torch.randn((n, 6), generator=g),
        rmt_loadings=torch.randn((n, 5), generator=g),
        asset_ids=torch.arange(n, dtype=torch.int64),
        modality_mask=torch.ones((n, 5), dtype=torch.float32),
        modality_present=torch.ones((n, 5), dtype=torch.float32),
        modality_age=torch.rand((n, 5), generator=g) * 40.0,
        realized_vol=torch.rand((n,), generator=g) * 0.04 + 0.005,
        adv_usd=torch.exp(torch.randn((n,), generator=g) + 16.0),
        target_returns=torch.randn((n, 6), generator=g) * 0.01,
    )
    if include_cs_hl2:
        spr = 0.01 + 0.0015 * torch.arange(n, dtype=torch.float32)
        b["corwin_schultz_hl2"] = torch.stack(
            [
                100.0 * (1.0 + spr),
                100.0 * (1.0 - spr),
                100.0 * (1.0 + spr),
                100.0 * (1.0 - spr),
            ],
            dim=-1,
        )
    if fm8_ids is not None:
        b["fm8_partition_id"] = fm8_ids
    return b


# ---------------------------------------------------------------------------
# 1. All 32 Tools Individual + Stress + Contradictory Multi-Tool Regimes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_mad", [False, True])
def test_all_32_tools_active_finite_and_stress_immune(use_mad: bool) -> None:
    """All 32 tools T01..T32 produce live finite signals and survive extreme edge stresses."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        n = 32
        pids = torch.tensor([17] * 16 + [35] * 16, dtype=torch.int64)
        bank = VectorizedMarketSignalBank32(
            hidden_dim=32, market="US", use_causal_mad_tool_norm=use_mad
        ).eval()
        h = torch.randn((n, 32), generator=torch.Generator().manual_seed(8))
        b = _make_full_batch(n, seed=9, fm8_ids=pids, include_cs_hl2=True)
        prev_alpha = torch.randn((n,), generator=torch.Generator().manual_seed(10)) * 0.02

        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            sig = bank(h, batch=b, prev_alpha=prev_alpha)

        assert sig.shape == (n, NUM_ARSENAL_TOOLS)
        assert torch.isfinite(sig).all()
        # Every single one of the 32 canonical tools T01..T32 MUST be live (std > 1e-4)
        for spec in MASSIVE_TOOL_CATALOG_32:
            col_std = float(sig[:, spec.index].std())
            assert col_std > 1e-4, f"{spec.code} ({spec.name}) dead under use_mad={use_mad}"

        # Edge 1: Zero volume, zero realized_vol, zero ADV, and invalid negative H/L pairs
        b_zero = {k: v.clone() for k, v in b.items()}
        b_zero["realized_vol"].zero_()
        b_zero["adv_usd"].zero_()
        b_zero["prices"][:, 7].zero_()
        b_zero["corwin_schultz_hl2"][:, 0] = -5.0  # invalid negative high
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            s_zero = bank(h, batch=b_zero)
        assert torch.isfinite(s_zero).all()
        assert float(s_zero[:, 11].abs().max()) == 0.0  # T12 cleanly zeros invalid H/L

        # Edge 2: 100% NaN / +/-Inf batch tensors + stale PIT & ERA_ABSENT (-1)
        b_poison = {k: v.clone() for k, v in b.items()}
        for k in (
            "prices",
            "fundamentals",
            "macro",
            "news",
            "charts",
            "physics",
            "context",
            "exposures",
            "rmt_loadings",
            "realized_vol",
            "adv_usd",
            "corwin_schultz_hl2",
            "modality_age",
        ):
            t_v = b_poison[k]
            alt = (torch.arange(n) % 2 == 0).reshape(n, *([1] * (t_v.ndim - 1)))
            b_poison[k] = torch.where(alt, float("nan"), float("inf"))
        b_poison["modality_era_tags"] = torch.full((n, 5), -1, dtype=torch.int8)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            s_poison = bank(h, batch=b_poison)
        assert torch.isfinite(s_poison).all()

        # Edge 3: Singleton partition (count == 1) yields exact 0.0 without NaN
        pids_s = pids.clone()
        pids_s[-1] = 38
        b_s = {k: v.clone() for k, v in b.items()}
        b_s["fm8_partition_id"] = pids_s
        with torch.no_grad():
            s_single = bank(h, batch=b_s)
        assert torch.isfinite(s_single).all()
        assert float(s_single[-1].abs().max()) == 0.0
    finally:
        torch.set_num_threads(prev_t)


def test_contradictory_multi_tool_compositions_and_epistemic_veto() -> None:
    """Contradictory signals (bullish momentum vs bearish news/trap/stale PIT) stay coherent."""
    torch.manual_seed(21)
    n = 24
    b = _make_full_batch(n, seed=22)
    # Asset 0..11: strong positive momentum (p0,p1>0) BUT hostile intraday reversal (p3<0),
    # negative news sentiment, high missingness & extreme volatility -> T01 > 0, T06 > 0, T26 < 0!
    b["prices"][:12, 0] = 0.08
    b["prices"][:12, 1] = 0.12
    b["prices"][:12, 3] = -0.07
    b["news"][:12, :] = -2.5
    b["realized_vol"][:12] = 0.25
    b["modality_age"][:12, 1] = 240.0  # stale fundamentals

    # Asset 12..23: mild clean positive trend, confirming news, low vol, fresh filings
    b["prices"][12:, 0] = 0.02
    b["prices"][12:, 1] = 0.03
    b["prices"][12:, 3] = 0.02
    b["news"][12:, :] = 2.0
    b["realized_vol"][12:] = 0.01
    b["modality_age"][12:, 1] = 2.0

    h = torch.randn((n, 32), generator=torch.Generator().manual_seed(23))
    for use_mad in (False, True):
        ars = MassiveQuantToolArsenal32(
            MassiveArsenal32Config(
                hidden_dim=32,
                market="US",
                top_k=8,
                tool_rank=12,
                use_causal_mad_tool_norm=use_mad,
            )
        ).eval()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out = ars(h, batch=b)
        sig = out["tool_signals_32"]
        assert torch.isfinite(out["h_arsenal"]).all()
        assert torch.isfinite(out["delta_alpha"]).all()
        assert torch.isfinite(out["epistemic_logvar_delta"]).all()
        # T01 momentum higher for group 0..11, T06 bull-trap higher for 0..11,
        # T26 price-vs-news confirmation strictly lower (contradicted!) for 0..11,
        # T24 filing freshness strictly lower for stale 0..11, T32 veto strictly worse for 0..11!
        assert float(sig[:12, 0].mean()) > float(sig[12:, 0].mean())
        assert float(sig[:12, 5].mean()) > float(sig[12:, 5].mean())
        assert float(sig[:12, 25].mean()) < float(sig[12:, 25].mean())
        assert float(sig[:12, 23].mean()) < float(sig[12:, 23].mean())
        assert float(sig[:12, 31].mean()) < float(sig[12:, 31].mean())


# ---------------------------------------------------------------------------
# 2. EXP-NEXT-4 Toggleable Causal MAD Tool Norm (0-ULP OFF + Outlier Resistance ON)
# ---------------------------------------------------------------------------


def test_exp_next_4_mad_norm_zero_ulp_off_and_outlier_immunity_on() -> None:
    """use_causal_mad_tool_norm=False is 0-ULP identical; True resists 1000-sigma spikes."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(303)
        n = 32
        pids = torch.tensor([17] * 16 + [35] * 16, dtype=torch.int64)
        b_base = _make_full_batch(n, seed=304, fm8_ids=pids)
        h_base = torch.randn((n, 32), generator=torch.Generator().manual_seed(305))

        # 1) Toggle OFF default contract: 30 exact params, 0-ULP identical fwd+bwd+buffers
        cfg_default = MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
        assert cfg_default.use_causal_mad_tool_norm is False
        cfg_explicit_off = MassiveArsenal32Config(
            hidden_dim=32,
            market="US",
            top_k=8,
            tool_rank=12,
            use_causal_mad_tool_norm=False,
        )
        ars_def = MassiveQuantToolArsenal32(cfg_default)
        ars_off = MassiveQuantToolArsenal32(cfg_explicit_off)
        ars_off.load_state_dict(ars_def.state_dict())
        assert len(list(ars_def.named_parameters())) == 30

        h1 = h_base.clone().requires_grad_(True)
        h2 = h_base.clone().requires_grad_(True)
        o_def = ars_def(h1, batch=b_base)
        (
            o_def["h_arsenal"].square().mean()
            + o_def["delta_alpha"].square().mean()
            + o_def["router_z_loss"]
        ).backward()
        o_off = ars_off(h2, batch=b_base)
        (
            o_off["h_arsenal"].square().mean()
            + o_off["delta_alpha"].square().mean()
            + o_off["router_z_loss"]
        ).backward()
        for k in ("h_arsenal", "delta_alpha", "tool_signals_32", "domain_weights", "tool_weights"):
            assert torch.equal(o_def[k].detach(), o_off[k].detach()), f"OFF 0-ULP diff on {k}"
        assert h1.grad is not None and h2.grad is not None
        assert torch.equal(h1.grad, h2.grad)

        # 2) Outlier immunity: single +50.0 spike in US row 0 collapses Z-score std >5x,
        #    while MAD norm keeps healthy US rows [1:16] virtually untouched!
        bank_z = VectorizedMarketSignalBank32(
            hidden_dim=32, market="US", use_causal_mad_tool_norm=False
        ).eval()
        bank_m = VectorizedMarketSignalBank32(
            hidden_dim=32, market="US", use_causal_mad_tool_norm=True
        ).eval()
        bank_m.load_state_dict(bank_z.state_dict())
        b_spike = {k: v.clone() for k, v in b_base.items()}
        b_spike["prices"][0, 0] = 50.0  # single extreme volatility/return outlier in US bucket
        with torch.no_grad():
            sz_clean = bank_z(h_base, batch=b_base)
            sz_spike = bank_z(h_base, batch=b_spike)
            sm_clean = bank_m(h_base, batch=b_base)
            sm_spike = bank_m(h_base, batch=b_spike)
        z_std_clean = float(sz_clean[1:16, 0].std())
        z_std_spike = float(sz_spike[1:16, 0].std())
        m_std_clean = float(sm_clean[1:16, 0].std())
        m_std_spike = float(sm_spike[1:16, 0].std())
        assert z_std_spike < 0.20 * z_std_clean  # Z-score suffers >5x signal collapse
        assert m_std_spike > 0.65 * m_std_clean  # MAD norm preserves healthy cross-section!
        assert m_std_spike > 10.0 * z_std_spike  # >10x more healthy signal preserved vs Z-score!

        # 3) 0-ULP FM-8 isolation + 0-ULP cached vs uncached + 0*NaN backward + 0 Dynamo breaks
        ars_mad = MassiveQuantToolArsenal32(
            MassiveArsenal32Config(
                hidden_dim=32,
                market="US",
                top_k=8,
                tool_rank=12,
                use_causal_mad_tool_norm=True,
            )
        )
        assert len(list(ars_mad.named_parameters())) == 30
        b_cn_mut = {k: v.clone() for k, v in b_base.items()}
        for k in ("prices", "fundamentals", "macro", "news", "charts", "physics", "context"):
            b_cn_mut[k][16:] = b_cn_mut[k][16:] * 40.0 + 300.0
        b_cn_mut["prices"][16, 0] = float("nan")
        b_cn_mut["adv_usd"][16] = float("inf")
        h_cn_mut = h_base.clone()
        h_cn_mut[16:] = h_cn_mut[16:] * 20.0 - 100.0
        h_cn_mut[17, 0] = float("nan")

        ars_mad.eval()
        ars_mad.reset_memory()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            om1 = ars_mad(h_base, batch=b_base)
            ars_mad.reset_memory()
            om2 = ars_mad(h_cn_mut, batch=b_cn_mut)
            ars_mad.reset_memory()
            sc: dict[str, object] = {}
            om_c1 = ars_mad(h_base, batch=b_base, session_cache=sc)
            ars_mad.reset_memory()
            om_c2 = ars_mad(h_base, batch=b_base, session_cache=sc)
        for k in ("tool_signals_32", "h_arsenal", "delta_alpha", "domain_weights", "tool_weights"):
            assert torch.equal(om1[k][:16], om2[k][:16]), f"MAD FM-8 bleed on {k}"
            assert torch.equal(om1[k], om_c1[k]), f"MAD cache-miss mismatch on {k}"
            assert torch.equal(om1[k], om_c2[k]), f"MAD cache-hit mismatch on {k}"

        # 0*NaN backward immunity with MAD norm ON
        ars_mad.train()
        ars_mad.zero_grad(set_to_none=True)
        h_nan = h_base.clone()
        h_nan[0, 0] = float("nan")
        h_nan.requires_grad_(True)
        om_g = ars_mad(h_nan, batch=b_base)
        (
            om_g["h_arsenal"].square().mean()
            + om_g["delta_alpha"].square().mean()
            + om_g["router_z_loss"]
        ).backward()
        assert h_nan.grad is not None and torch.isfinite(h_nan.grad).all()
        assert float(h_nan.grad[0].abs().max()) == 0.0
        for name, p in ars_mad.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"

        # Zero torch._dynamo graph breaks under MAD norm ON + FM-8
        ars_mad.eval()
        exp_mad = torch._dynamo.explain(ars_mad)(h_base, batch=b_base)
        assert exp_mad.graph_break_count == 0, f"MAD Dynamo breaks: {exp_mad.break_reasons}"
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 3. Attached F4 + Arsenal32: FM-8 GRPO-LOTO Fix, Causality & Toggle-OFF Parity
# ---------------------------------------------------------------------------


def test_attached_f4_step_matured_fm8_grpo_loto_isolation_and_causality() -> None:
    """Attached F4 propagates FM-8 into step_matured GRPO-LOTO (0-ULP) and keeps 0-ULP causality."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(404)
        n = 24
        pids = torch.tensor([17] * 12 + [35] * 12, dtype=torch.int64)
        b1 = _make_full_batch(n, seed=405, fm8_ids=pids)
        b2 = _make_full_batch(n, seed=406, fm8_ids=pids)

        m_f4 = build_family_model(
            "cog_v2_10tools_soft_k3",
            hidden_dim=32,
            prices_dim=19,
            fundamentals_dim=16,
            macro_dim=12,
            news_dim=16,
            charts_dim=16,
            physics_dim=24,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            use_fused_blackwell_kernels=False,
        )
        m_f4_mad = copy.deepcopy(m_f4)
        h_z = attach_massive_tool_arsenal_32_to_f4(
            m_f4, market="US", top_k=8, tool_rank=8, use_causal_mad_tool_norm=False
        )
        h_m = attach_massive_tool_arsenal_32_to_f4(
            m_f4_mad, market="US", top_k=8, tool_rank=8, use_causal_mad_tool_norm=True
        )
        assert h_z.extra_params == h_m.extra_params

        # 1) step_matured updates grpo_loto_prior_bias_fm8 (NOT global!) with 0-ULP FM-8 isolation
        m_f4.train()
        out_a = m_f4.forward_session(b1, None)
        st_a = out_a["state"]
        assert isinstance(st_a.get("last_arsenal32_fm8_partition_id"), torch.Tensor)
        y_a = torch.randn((n, 6), generator=torch.Generator().manual_seed(407))
        y_b = y_a.clone()
        y_b[12:] = float("nan")  # poison CN targets; US bucket 0 (pid=17) MUST be 0-ULP invariant!

        ars = m_f4.massive_tool_arsenal_32
        ars.reset_grpo_loto_prior()  # type: ignore[union-attr]
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            m_f4.step_matured(st_a, matured_batch=b1, matured_targets=y_a)
        assert float(ars.grpo_loto_prior_bias.abs().max()) == 0.0  # type: ignore[union-attr]
        us_loto_a = ars.grpo_loto_prior_bias_fm8[0].clone()  # type: ignore[union-attr]
        assert float(us_loto_a.abs().max()) > 0.0

        ars.reset_grpo_loto_prior()  # type: ignore[union-attr]
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            m_f4.step_matured(st_a, matured_batch=b1, matured_targets=y_b)
        us_loto_b = ars.grpo_loto_prior_bias_fm8[0].clone()  # type: ignore[union-attr]
        assert torch.equal(us_loto_a, us_loto_b)

        # 2) Multi-session 0-ULP future-perturbation causality under MAD norm ON
        m_f4_mad.eval()
        m_f4_mad.reset_memory()
        b2_mut = {k: (v * 15.0 + 10.0 if k == "prices" else v) for k, v in b2.items()}
        with torch.no_grad():
            s0_a = m_f4_mad.forward_session(b1, None)
            _ = m_f4_mad.forward_session(b2, s0_a["state"])
        m_f4_mad.reset_memory()
        with torch.no_grad():
            s0_b = m_f4_mad.forward_session(b1, None)
            _ = m_f4_mad.forward_session(b2_mut, s0_b["state"])
        assert torch.equal(s0_a["alpha"], s0_b["alpha"])
        h_z.detach()
        h_m.detach()
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 4. F4 Contractive Dynamical Core (Lipschitz, Multi-Step, 0*NaN, FM-8 Tools)
# ---------------------------------------------------------------------------


def test_f4_contractive_core_lipschitz_multistep_nan_and_toolbox_fm8() -> None:
    """Verify _WeightTiedContractiveCore contraction, 0*NaN immunity, and Toolbox FM-8 fixes."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(505)
        n, d = 24, 32
        cog = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="soft",
            thinking_steps=3,
            use_context_engineer=True,
        ).eval()

        # 1) Empirical Jacobian spectral norm ||d h_{k+1} / d h_k||_2 < certified UB < 1.0
        x0_1 = torch.randn(1, d)
        h_1 = torch.randn(1, d)
        t_1 = torch.randn(1, d)
        ub = float(cog.core_cell.lipschitz_upper_bound().detach())
        assert 0.0 < ub < 0.90
        jac = torch.autograd.functional.jacobian(
            lambda hv: cog.core_cell(x0_1, hv.unsqueeze(0), t_1).squeeze(0),
            h_1.squeeze(0),
        )
        emp_lip = float(torch.linalg.svdvals(jac).max())
        assert emp_lip < ub < 1.0

        # 2) 12-step unrolled contraction stability (monotone bounded trajectory, zero blowup)
        with torch.no_grad():
            h_roll = torch.randn(8, d) * 4.0
            x_fix = torch.randn(8, d) * 0.5
            t_fix = torch.randn(8, d) * 0.5
            norms: list[float] = []
            for _ in range(12):
                h_roll = cog.core_cell(x_fix, h_roll, t_fix)
                norms.append(float(h_roll.norm(dim=-1).mean()))
        assert all(torch.isfinite(torch.tensor(norms)))
        assert norms[-1] < norms[0]
        assert abs(norms[-1] - norms[-2]) < 0.05

        # 3) Single-NaN-row isolation & 0*NaN backward immunity on TitansCognitiveCore
        g = torch.Generator().manual_seed(506)
        x_clean = torch.randn((n, d), generator=g)
        ctx = torch.randn((n, 12), generator=g)
        exp = torch.randn((n, 6), generator=g)
        rmt = torch.randn((n, 5), generator=g)
        x_nan = x_clean.clone()
        x_nan[0, 0] = float("nan")
        x_nan.requires_grad_(True)
        cog.train()
        cog.zero_grad(set_to_none=True)
        fh, _, diag = cog(x_nan, ctx, exposures=exp, rmt_loadings=rmt, enable_early_exit=False)
        assert torch.isfinite(fh).all()
        assert float(fh[0].detach().abs().max()) == 0.0
        assert torch.isfinite(diag["ponder_kl_loss"]).all()  # type: ignore[arg-type]
        assert torch.isfinite(diag["tool_aux_loss"]).all()  # type: ignore[arg-type]
        loss = fh.square().mean() + diag["weighted_ponder_loss"] + diag["tool_aux_loss"]  # type: ignore[operator]
        loss.backward()
        assert x_nan.grad is not None and torch.isfinite(x_nan.grad).all()
        assert float(x_nan.grad[0].abs().max()) == 0.0
        for name, p in cog.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"NaN grad in CognitiveCore param {name}"

        # 4) DifferentiableQuantToolbox FM-8 isolation fixes: Tools 0, 1, 3, 6, 7 == 0-ULP!
        tb = DifferentiableQuantToolbox(d, toolbox_version="v2_10tools").eval()
        pids = torch.tensor([17] * 12 + [35] * 12, dtype=torch.int64)
        mt1 = torch.randn((n, 5, d), generator=g)
        mm1 = torch.ones((n, 5))
        age1 = torch.rand((n, 5), generator=g) * 10.0

        x2 = x_clean.clone()
        x2[12:] = x2[12:] * 20.0 + 100.0
        ctx2 = ctx.clone()
        ctx2[12:] = ctx2[12:] * 20.0 + 100.0
        exp2 = exp.clone()
        exp2[12:] = exp2[12:] * 20.0 + 100.0
        rmt2 = rmt.clone()
        rmt2[12:] = rmt2[12:] * 20.0 + 100.0
        mt2 = mt1.clone()
        mt2[12:] = mt2[12:] * 20.0 + 100.0

        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o1, _ = tb(
                x_clean,
                exposures=exp,
                rmt_loadings=rmt,
                high_snr_context=ctx,
                mod_tokens=mt1,
                modality_mask=mm1,
                modality_age=age1,
                fm8_partition_ids=pids,
            )
            o2, _ = tb(
                x2,
                exposures=exp2,
                rmt_loadings=rmt2,
                high_snr_context=ctx2,
                mod_tokens=mt2,
                modality_mask=mm1,
                modality_age=age1,
                fm8_partition_ids=pids,
            )
        for tool_idx in (0, 1, 3, 6, 7):
            diff = float((o1[:12, tool_idx] - o2[:12, tool_idx]).abs().max())
            assert diff == 0.0, f"FM-8 bleed on Toolbox tool {tool_idx}: {diff:.3e}"
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 5. Static Zero-Sync & All 9 Canonical FM-8 Buckets Verification
# ---------------------------------------------------------------------------


def test_static_zero_host_syncs_and_all_9_fm8_buckets_mad_norm() -> None:
    """Both F4 source files have 0 hidden syncs, and MAD norm isolates all 9 FM-8 buckets."""
    for src in (ARSENAL_SRC, COGCORE_SRC):
        rep = audit_zero_host_syncs(src)
        assert rep["clean"] and rep["total_findings"] == 0, f"Syncs in {src.name}: {rep}"

    # Verify all 9 canonical FM-8 buckets simultaneously under MAD norm
    torch.manual_seed(606)
    per_b = 4
    pids_all9 = torch.tensor(
        [pid for pid in CANONICAL_FM8_PART_IDS_9 for _ in range(per_b)],
        dtype=torch.int64,
    )
    n9 = int(pids_all9.numel())
    b1 = _make_full_batch(n9, seed=607, fm8_ids=pids_all9)
    b2 = {k: v.clone() for k, v in b1.items()}
    # Violently perturb buckets 1..8; bucket 0 (first 4 rows) must be literal 0-ULP identical!
    b2["prices"][per_b:] = b2["prices"][per_b:] * 50.0 + 200.0
    h9 = torch.randn((n9, 32), generator=torch.Generator().manual_seed(608))
    bank = VectorizedMarketSignalBank32(
        hidden_dim=32, market="US", use_causal_mad_tool_norm=True
    ).eval()
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        s1 = bank(h9, batch=b1)
        s2 = bank(h9, batch=b2)
    assert torch.isfinite(s1).all() and torch.isfinite(s2).all()
    assert torch.equal(s1[:per_b], s2[:per_b])


def test_audit_31_detect_anomaly_does_not_suppress_arsenal32_state_updates() -> None:
    """AUDIT-31: torch.autograd.detect_anomaly() must NOT suppress inertia or balance bias."""
    torch.manual_seed(707)
    n = 16
    b = _make_full_batch(n, seed=708)
    h = torch.randn((n, 32), generator=torch.Generator().manual_seed(709))
    ars = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
    )
    ars.train()
    ars.reset_memory()
    ars.reset_grpo_loto_prior()
    bal0 = ars.router_balance_bias.clone()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Anomaly Detection has been enabled",
            category=UserWarning,
        )
        with torch.autograd.detect_anomaly():
            _ = ars(h, batch=b)
    assert float(ars.domain_logit_init_traces.max()) == 1.0
    assert float((ars.router_balance_bias - bal0).abs().max()) > 0.0


def test_section10_t29_broadcast_dead_and_t31_permanent_asset_uid_alignment() -> None:
    """§10: Confirm T29 broadcast-macro erasure + T31 permanent asset_uid rollover alignment."""
    # 1) Quantify §10 T29 erasure when session-level macro & context are broadcast identically
    n = 16
    b_bc = _make_full_batch(n, seed=801)
    b_bc["macro"][:] = b_bc["macro"][0:1]
    b_bc["context"][:] = b_bc["context"][0:1]
    h = torch.randn((n, 32), generator=torch.Generator().manual_seed(802))
    bank = VectorizedMarketSignalBank32(hidden_dim=32, market="US").eval()
    bank_mad = VectorizedMarketSignalBank32(
        hidden_dim=32, market="US", use_causal_mad_tool_norm=True
    ).eval()
    with torch.no_grad():
        s_bc = bank(h, batch=b_bc)
        s_bc_mad = bank_mad(h, batch=b_bc)
    # T29 cross-sectional variance is wiped to literal 0.0 (Z-score leaves only 1-ULP/eps noise)
    assert float(s_bc[:, 28].std()) == 0.0 and float(s_bc[:, 28].abs().max()) < 1e-3
    assert float(s_bc_mad[:, 28].abs().max()) == 0.0

    # 2) T31 permanent asset_uid alignment across permutations, monthly PIT rollovers & N change
    prev_a = torch.tensor([0.10, -0.20, 0.30, -0.40], dtype=torch.float32)
    prev_u = torch.tensor([101, 202, 303, 999], dtype=torch.int64)
    # Permuted surviving UIDs + brand-new entrant 555 + padded -1 (evicted 999 dropped!)
    curr_u = torch.tensor([303, 555, 101, -1, 202], dtype=torch.int64)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        aligned = _align_prev_alpha_by_uid(prev_a, prev_u, curr_u)
    assert aligned is not None
    expected = torch.tensor([0.30, 0.0, 0.10, 0.0, -0.20], dtype=torch.float32)
    assert torch.equal(aligned, expected)

    # Identical order (incl. 0-based torch.arange) -> literal 0-ULP identical
    ids0 = torch.arange(4, dtype=torch.int64)
    aligned_same = _align_prev_alpha_by_uid(prev_a, ids0, ids0)
    assert aligned_same is not None and torch.equal(aligned_same, prev_a)

    # End-to-end attached F4 persists last_arsenal32_prev_asset_ids & survives N_t != N_{t-1}!
    m_f4 = build_family_model(
        "cog_v2_10tools_soft_k3",
        hidden_dim=32,
        prices_dim=19,
        fundamentals_dim=16,
        macro_dim=12,
        news_dim=16,
        charts_dim=16,
        physics_dim=24,
        context_dim=12,
        exposures_dim=6,
        rmt_dim=5,
        use_fused_blackwell_kernels=False,
    )
    h_att = attach_massive_tool_arsenal_32_to_f4(m_f4, market="US", top_k=8, tool_rank=8)
    m_f4.eval()
    b_t0 = _make_full_batch(16, seed=803)
    b_t0["asset_ids"] = torch.arange(100, 116, dtype=torch.int64)
    b_t1 = _make_full_batch(12, seed=804)
    # Mix of surviving UIDs (permuted) and newly entered UIDs (200..205)
    b_t1["asset_ids"] = torch.tensor(
        [115, 102, 200, 108, 201, 100, 202, 203, 110, 204, 104, 205], dtype=torch.int64
    )
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o0 = m_f4.forward_session(b_t0, None)
        assert isinstance(o0["state"].get("last_arsenal32_prev_asset_ids"), torch.Tensor)
        o1 = m_f4.forward_session(b_t1, o0["state"])
    assert torch.isfinite(o1["alpha"]).all()
    h_att.detach()


# ---------------------------------------------------------------------------
# 6. §10 Explicit Named Feature Contracts (`NamedMarketFeatureBundle`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_mad", [False, True])
def test_named_market_feature_bundle_zero_ulp_omitted_and_fixes_t05_t08_t10_t12_t24_t29_t31(
    use_mad: bool,
) -> None:
    """NamedMarketFeatureBundle is 0-ULP when omitted and fixes T05/T08/T10/T12/T24/T29/T31."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(901)
        n = 24
        pids = torch.tensor([17] * 12 + [35] * 12, dtype=torch.int64)
        b_base = _make_full_batch(n, seed=902, fm8_ids=pids, include_cs_hl2=True)
        h_base = torch.randn((n, 32), generator=torch.Generator().manual_seed(903))
        ars = MassiveQuantToolArsenal32(
            MassiveArsenal32Config(
                hidden_dim=32,
                market="US",
                top_k=8,
                tool_rank=12,
                use_causal_mad_tool_norm=use_mad,
            )
        ).eval()

        # 1) Omitted (None) -> literal 0-ULP identical to explicit None (cached & uncached)
        ars.reset_memory()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_leg = ars(h_base, batch=b_base)
            ars.reset_memory()
            o_none = ars(h_base, batch=b_base, named_features=None)
            ars.reset_memory()
            sc0: dict[str, object] = {}
            o_c = ars(h_base, batch=b_base, session_cache=sc0)
        for k in ("tool_signals_32", "h_arsenal", "delta_alpha", "tool_weights"):
            assert torch.equal(o_leg[k], o_none[k])
            assert torch.equal(o_leg[k], o_c[k])

        # 2) Build batch with zeroed fragile positional prices[:, 5..7], NO corwin_schultz_hl2,
        #    NO modality_age, and broadcast constant macro/context (legacy kills T12, T24, T29!)
        b_frag = {
            k: v.clone()
            for k, v in b_base.items()
            if k not in ("corwin_schultz_hl2", "modality_age", "adv_usd")
        }
        b_frag["prices"][:, 0] = torch.linspace(0.01, 0.08, n)
        b_frag["prices"][:, 1] = torch.linspace(0.02, 0.10, n)
        b_frag["prices"][:, 2] = -torch.linspace(0.01, 0.05, n)
        b_frag["prices"][:, 5] = 0.0
        b_frag["prices"][:, 6] = 0.0
        b_frag["prices"][:, 7] = 0.0
        b_frag["macro"][:] = b_frag["macro"][0:1]
        b_frag["context"][:] = b_frag["context"][0:1]

        # Explicit named contract fields
        liq = torch.linspace(-2.5, 2.5, n)
        hl_rng = torch.linspace(0.01, 0.25, n)
        dv = torch.exp(torch.linspace(11.0, 22.0, n))  # $60k .. $3.6B
        spr = torch.linspace(0.005, 0.06, n).unsqueeze(-1)
        hist_h = torch.cat(
            [torch.full((n, 3), 999.0), 100.0 * (1.0 + spr), 100.0 * (1.0 + spr)], dim=-1
        )
        hist_l = torch.cat(
            [torch.full((n, 3), 1.0), 100.0 * (1.0 - spr), 100.0 * (1.0 - spr)], dim=-1
        )
        age_1d = torch.linspace(1.0, 240.0, n)
        # Broadcast session-level macro history [20]: quiet then +3.0 risk-off spike at t
        mac_spike_hi = torch.zeros(20, dtype=torch.float32)
        mac_spike_hi[-1] = 3.0
        mac_spike_lo = torch.zeros(20, dtype=torch.float32)
        mac_spike_lo[-1] = -3.0

        nf_hi = NamedMarketFeatureBundle(
            liquidity=liq,
            high_low_range=hl_rng,
            dollar_volume=dv,
            hist_high=hist_h,
            hist_low=hist_l,
            modality_age=age_1d,
            macro_regime_series=mac_spike_hi,
            asset_uid=torch.arange(1000, 1000 + n, dtype=torch.int64),
            asof_valid_mask=torch.ones(n, dtype=torch.bool),
        )
        nf_lo = NamedMarketFeatureBundle(
            liquidity=liq,
            high_low_range=hl_rng,
            dollar_volume=dv,
            hist_high=hist_h,
            hist_low=hist_l,
            modality_age=age_1d,
            macro_regime_series=mac_spike_lo,
            asset_uid=torch.arange(1000, 1000 + n, dtype=torch.int64),
            asof_valid_mask=torch.ones(n, dtype=torch.bool),
        )

        # Wildly corrupt positional prices[:, 5..7] AND hist[:, :-2] -> MUST be 0-ULP invariant!
        b_frag_pos_poison = {k: v.clone() for k, v in b_frag.items()}
        b_frag_pos_poison["prices"][:, 5] = 42.0
        b_frag_pos_poison["prices"][:, 6] = -37.0
        b_frag_pos_poison["prices"][:, 7] = 19.0
        nf_hi_past_mut = NamedMarketFeatureBundle(
            liquidity=liq,
            high_low_range=hl_rng,
            dollar_volume=dv,
            hist_high=torch.cat([torch.full((n, 3), 50.0), hist_h[:, -2:]], dim=-1),
            hist_low=torch.cat([torch.full((n, 3), 40.0), hist_l[:, -2:]], dim=-1),
            modality_age=age_1d,
            macro_regime_series=mac_spike_hi,
            asset_uid=nf_hi.asset_uid,
            asof_valid_mask=nf_hi.asof_valid_mask,
        )

        ars.reset_memory()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_hi = ars(h_base, batch=b_frag, named_features=nf_hi)
            ars.reset_memory()
            o_pos = ars(h_base, batch=b_frag_pos_poison, named_features=nf_hi_past_mut)
            ars.reset_memory()
            o_lo = ars(h_base, batch=b_frag, named_features=nf_lo)
            ars.reset_memory()
            sc_nf: dict[str, object] = {}
            o_nf_c1 = ars(h_base, batch=b_frag, named_features=nf_hi, session_cache=sc_nf)
            ars.reset_memory()
            o_nf_c2 = ars(h_base, batch=b_frag, named_features=nf_hi, session_cache=sc_nf)

        sig_hi = o_hi["tool_signals_32"]
        sig_lo = o_lo["tool_signals_32"]
        assert torch.isfinite(sig_hi).all() and torch.isfinite(sig_lo).all()
        # 0-ULP invariance to poisoning positional prices[:, 5..7] and older hist bars!
        assert torch.equal(sig_hi, o_pos["tool_signals_32"])
        # 0-ULP cached vs uncached parity with NamedMarketFeatureBundle!
        assert torch.equal(sig_hi, o_nf_c1["tool_signals_32"])
        assert torch.equal(sig_hi, o_nf_c2["tool_signals_32"])
        # T05, T08, T10, T12, T24 all live (std > 1e-3) with positional cols & legacy keys absent!
        for col_idx, name in ((4, "T05"), (7, "T08"), (9, "T10"), (11, "T12"), (23, "T24")):
            assert float(sig_hi[:, col_idx].std()) > 1e-3, (
                f"{name} dead under NamedMarketFeatureBundle"
            )
        # T10 strictly higher for high dollar_volume rows (6..11) vs low (0..5) within US bucket
        assert float(sig_hi[6:12, 9].mean()) > float(sig_hi[:6, 9].mean())
        # T24 strictly higher for fresher filings (0..5) vs staler filings (6..11) within US bucket
        assert float(sig_hi[:6, 23].mean()) > float(sig_hi[6:12, 23].mean())
        # T29 broadcast session macro SURVIVES (strongly positive on +3.0 spike, negative on -3.0!)
        assert float(sig_hi[:, 28].min()) > 0.8
        assert float(sig_lo[:, 28].max()) < -0.8

        # 3) Per-partition [N, T] macro_regime_series + asof_valid_mask -> 0-ULP FM-8 & NaN!
        mac_nt = torch.zeros((n, 20), dtype=torch.float32)
        mac_nt[:12, -1] = 2.5
        mac_nt[12:, -1] = -2.0
        mac_nt_cn_poison = mac_nt.clone()
        mac_nt_cn_poison[12:] = float("nan")
        mask_a = torch.ones(n, dtype=torch.bool)
        mask_a[0] = False  # invalidate US row 0 as-of!
        b_row0_poison = {k: v.clone() for k, v in b_frag.items()}
        b_row0_poison["prices"][0] = float("nan")
        h_row0_poison = h_base.clone()
        h_row0_poison[0] = float("nan")
        liq_p = liq.clone()
        liq_p[0] = float("inf")
        dv_p = dv.clone()
        dv_p[0] = float("nan")

        nf_m1 = NamedMarketFeatureBundle(
            liquidity=liq,
            high_low_range=hl_rng,
            dollar_volume=dv,
            hist_high=hist_h,
            hist_low=hist_l,
            modality_age=age_1d,
            macro_regime_series=mac_nt,
            asof_valid_mask=mask_a,
        )
        nf_m2 = NamedMarketFeatureBundle(
            liquidity=liq_p,
            high_low_range=hl_rng,
            dollar_volume=dv_p,
            hist_high=hist_h,
            hist_low=hist_l,
            modality_age=age_1d,
            macro_regime_series=mac_nt_cn_poison,
            asof_valid_mask=mask_a,
        )
        ars.reset_memory()
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            om1 = ars(h_base, batch=b_frag, named_features=nf_m1)
            ars.reset_memory()
            om2 = ars(h_row0_poison, batch=b_row0_poison, named_features=nf_m2)
        assert bool(om2["all_tools_abstained"][0].item()) is True
        assert float(om2["tool_signals_32"][0].abs().max()) == 0.0
        # Valid US rows [1:12] are literal 0-ULP invariant to row 0 NaN/Inf AND CN NaN macro!
        assert torch.equal(om1["tool_signals_32"][1:12], om2["tool_signals_32"][1:12])
        assert torch.equal(om1["h_arsenal"][1:12], om2["h_arsenal"][1:12])

        # 4) In-place mutation of a named field invalidates session_cache cleanly!
        liq_mut = liq.clone()
        nf_mut = NamedMarketFeatureBundle(liquidity=liq_mut, macro_regime_series=mac_spike_hi)
        sc_inv: dict[str, object] = {}
        with torch.no_grad():
            s_before = ars(h_base, batch=b_frag, named_features=nf_mut, session_cache=sc_inv)[
                "tool_signals_32"
            ].clone()
            liq_mut.mul_(-1.0)  # in-place version bump!
            s_after = ars(h_base, batch=b_frag, named_features=nf_mut, session_cache=sc_inv)[
                "tool_signals_32"
            ]
        assert not torch.equal(s_before[:, 4], s_after[:, 4])

        # 5) Zero Dynamo graph breaks with NamedMarketFeatureBundle
        exp_nf = torch._dynamo.explain(ars)(h_base, batch=b_frag, named_features=nf_hi)
        assert exp_nf.graph_break_count == 0, f"NamedFeatures Dynamo breaks: {exp_nf.break_reasons}"

        # 6) Attached F4 reads NamedMarketFeatureBundle.asset_uid for T31 alignment across N change!
        m_f4 = build_family_model(
            "cog_v2_10tools_soft_k3",
            hidden_dim=32,
            prices_dim=19,
            fundamentals_dim=16,
            macro_dim=12,
            news_dim=16,
            charts_dim=16,
            physics_dim=24,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            use_fused_blackwell_kernels=False,
        )
        h_att = attach_massive_tool_arsenal_32_to_f4(
            m_f4, market="US", top_k=8, tool_rank=8, use_causal_mad_tool_norm=use_mad
        )
        m_f4.eval()
        b_s0 = {k: v for k, v in _make_full_batch(16, seed=910).items() if k != "asset_ids"}
        b_s0["named_features"] = NamedMarketFeatureBundle(  # type: ignore[assignment]
            asset_uid=torch.arange(500, 516, dtype=torch.int64),
            macro_regime_series=mac_spike_hi,
        )
        b_s1 = {k: v for k, v in _make_full_batch(10, seed=911).items() if k != "asset_ids"}
        b_s1["named_features"] = NamedMarketFeatureBundle(  # type: ignore[assignment]
            asset_uid=torch.tensor([515, 502, 700, 500, 701, 510, 702, 505, 703, 501]),
            macro_regime_series=mac_spike_lo,
        )
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            out_s0 = m_f4.forward_session(b_s0, None)
            assert torch.equal(
                out_s0["state"]["last_arsenal32_prev_asset_ids"],
                torch.arange(500, 516, dtype=torch.int64),
            )
            out_s1 = m_f4.forward_session(b_s1, out_s0["state"])
        assert torch.isfinite(out_s1["alpha"]).all()
        h_att.detach()
    finally:
        torch.set_num_threads(prev_t)


# ---------------------------------------------------------------------------
# 7. §10 Toggleable Continuous-Time Liquid Neural ODE Core (F4)
# ---------------------------------------------------------------------------


def test_f4_liquid_neural_ode_off_zero_ulp_and_strict_checkpoint_compat() -> None:
    """use_f4_continuous_liquid_ode=False is literal 0-ULP identical & strict=True ckpt compat."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        n, d = 16, 32
        torch.manual_seed(1001)
        cog_leg = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="soft",
            thinking_steps=3,
            use_context_engineer=True,
        )
        assert cog_leg.use_f4_continuous_liquid_ode is False

        torch.manual_seed(1001)
        cog_off = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="soft",
            thinking_steps=3,
            use_context_engineer=True,
            use_f4_continuous_liquid_ode=False,
        )
        assert list(cog_leg.state_dict().keys()) == list(cog_off.state_dict().keys())
        cog_off.load_state_dict(cog_leg.state_dict(), strict=True)

        g = torch.Generator().manual_seed(1002)
        x0 = torch.randn((n, d), generator=g)
        ctx = torch.randn((n, 12), generator=g)
        exp = torch.randn((n, 6), generator=g)
        rmt = torch.randn((n, 5), generator=g)

        x1 = x0.clone().requires_grad_(True)
        x2 = x0.clone().requires_grad_(True)
        h1, s1, d1 = cog_leg(x1, ctx, exposures=exp, rmt_loadings=rmt, enable_early_exit=False)
        (h1.square().mean() + d1["weighted_ponder_loss"] + d1["tool_aux_loss"]).backward()  # type: ignore[operator]
        h2, s2, d2 = cog_off(
            x2, ctx, exposures=exp, rmt_loadings=rmt, enable_early_exit=False, dt=3.0
        )
        (h2.square().mean() + d2["weighted_ponder_loss"] + d2["tool_aux_loss"]).backward()  # type: ignore[operator]

        assert torch.equal(h1.detach(), h2.detach())
        for a, b in zip(s1, s2, strict=True):
            assert torch.equal(a.detach(), b.detach())
        assert torch.equal(
            d1["lipschitz_upper_bound"].detach(), d2["lipschitz_upper_bound"].detach()
        )  # type: ignore[union-attr]
        assert x1.grad is not None and x2.grad is not None and torch.equal(x1.grad, x2.grad)
        for (n1, p1), (n2, p2) in zip(
            cog_leg.named_parameters(), cog_off.named_parameters(), strict=True
        ):
            assert n1 == n2
            if p1.grad is None:
                assert p2.grad is None
            else:
                assert p2.grad is not None and torch.equal(p1.grad, p2.grad)
    finally:
        torch.set_num_threads(prev_t)


def test_f4_liquid_neural_ode_contraction_boundedness_and_fp64_oracle_convergence() -> None:
    """LiquidNeuralODECore contracts on dt in {0,1e-4,1,3,10} & matches FP64 oracle < 1e-5."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(1101)
        n, d = 6, 16
        cell = (
            LiquidNeuralODECore(
                hidden_dim=d,
                core_dim=8,
                lipschitz_bound=0.90,
                tau_min=1.0,
                tau_max=5.0,
                n_substeps=8,
                solver="etdrk4",
            )
            .double()
            .eval()
        )

        g = torch.Generator().manual_seed(1102)
        x0 = torch.randn((n, d), generator=g, dtype=torch.float64)
        h0 = torch.randn((n, d), generator=g, dtype=torch.float64) * 2.5
        h0_alt = h0 + torch.randn((n, d), generator=g, dtype=torch.float64) * 0.8
        tm = torch.randn((n, d), generator=g, dtype=torch.float64)
        weights = cell.compute_spectral_weights(update_buffers=False)

        # 1) Strict tau >= tau_min, bounded |phi| <= L < 1, and state-dependent liquid tau(h, x)
        with torch.no_grad():
            tau_a, phi_a = cell.tau_and_phi(x0, h0, tm, cached_weights=weights)
            tau_b, _ = cell.tau_and_phi(x0, h0_alt, tm, cached_weights=weights)
            tau_c, _ = cell.tau_and_phi(x0 * 2.0 + 1.0, h0, tm, cached_weights=weights)
        assert float(tau_a.min()) >= cell.tau_min
        assert float(tau_a.max()) <= cell.tau_max * (1.0 + cell.tau_channel_spread) + 1e-9
        assert float(phi_a.abs().max()) <= cell.lipschitz_bound + 1e-12
        assert float((tau_a - tau_b).abs().max()) > 1e-4  # liquid dependence on h
        assert float((tau_a - tau_c).abs().max()) > 1e-3  # liquid dependence on x0

        # 2) Independent fine-step FP64 RK4 oracle across dt in {0.0, 1e-4, 1.0, 3.0, 10.0}
        def _fp64_oracle(h_init: torch.Tensor, dt_val: float) -> torch.Tensor:
            if dt_val == 0.0:
                return h_init.clone()
            steps = max(1000, int(dt_val * 250))
            ds = dt_val / float(steps)
            hc = h_init.clone()
            for _ in range(steps):
                k1 = cell.ode_rhs(x0, hc, tm, cached_weights=weights)
                k2 = cell.ode_rhs(x0, hc + 0.5 * ds * k1, tm, cached_weights=weights)
                k3 = cell.ode_rhs(x0, hc + 0.5 * ds * k2, tm, cached_weights=weights)
                k4 = cell.ode_rhs(x0, hc + ds * k3, tm, cached_weights=weights)
                hc = hc + (ds / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            return hc

        h_box = torch.randn((n, d), generator=g, dtype=torch.float64).clamp(-0.85, 0.85)
        h_big = torch.randn((n, d), generator=g, dtype=torch.float64) * 6.0
        prev_big_max = float(h_big.abs().max())
        init_pair_dist = float((h0 - h0_alt).norm(dim=-1).max())

        with torch.no_grad():
            for dt_val in (0.0, 1e-4, 1.0, 3.0, 10.0):
                h_ref = _fp64_oracle(h0, dt_val)
                with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                    h_pred = cell(x0, h0, tm, dt=dt_val, cached_weights=weights)
                    h_pred_alt = cell(x0, h0_alt, tm, dt=dt_val, cached_weights=weights)
                    h_box_out = cell(x0, h_box, tm, dt=dt_val, cached_weights=weights)
                    h_big_out = cell(x0, h_big, tm, dt=dt_val, cached_weights=weights)
                err = float((h_pred - h_ref).abs().max())
                if dt_val == 0.0:
                    assert err == 0.0 and torch.equal(h_pred, h0)
                else:
                    assert err < 1e-5, f"Oracle error too large at dt={dt_val}: {err:.3e}"
                    ub_dt = float(cell.lipschitz_upper_bound(dt=dt_val))
                    assert ub_dt < 1.0
                    pair_dist = float((h_pred - h_pred_alt).norm(dim=-1).max())
                    assert pair_dist < init_pair_dist
                    # Invariant box [-L, L]^D preserved & large states strictly decay!
                    assert float(h_box_out.abs().max()) <= cell.lipschitz_bound + 1e-6
                    cur_big_max = float(h_big_out.abs().max())
                    assert cur_big_max <= prev_big_max + 1e-9
                    prev_big_max = cur_big_max

            # 4th-order step-refinement convergence at dt=3.0 (substeps=4 vs 8 -> >10x drop!)
            h_ref3 = _fp64_oracle(h0, 3.0)
            err_s4 = float((cell(x0, h0, tm, dt=3.0, n_substeps=4) - h_ref3).abs().max())
            err_s8 = float((cell(x0, h0, tm, dt=3.0, n_substeps=8) - h_ref3).abs().max())
            assert err_s8 < err_s4 / 10.0

            # Also check exp_euler & rk4 solvers remain finite and contractive at dt=1.0
            for alt_solver in ("exp_euler", "rk4"):
                h_alt = cell(x0, h0, tm, dt=1.0, solver=alt_solver)
                assert torch.isfinite(h_alt).all()
                assert float((h_alt - h_ref3).abs().max()) < 10.0

            # Heterogeneous per-asset dt matches uniform-batch scalar dt to literal 0-ULP
            # (and single-row GEMV to FP64 precision < 1e-14)!
            dt_vec = torch.tensor([0.0, 1e-4, 1.0, 3.0, 10.0, 30.0], dtype=torch.float64)
            h_vec = cell(x0, h0, tm, dt=dt_vec, cached_weights=weights)
            assert torch.isfinite(h_vec).all()
            for idx_r, dv_i in enumerate(dt_vec.tolist()):
                h_batch_ref = cell(x0, h0, tm, dt=dv_i, cached_weights=weights)
                assert torch.equal(h_vec[idx_r], h_batch_ref[idx_r])
                h_row_ref = cell(
                    x0[idx_r : idx_r + 1],
                    h0[idx_r : idx_r + 1],
                    tm[idx_r : idx_r + 1],
                    dt=dv_i,
                    cached_weights=weights,
                )
                assert torch.allclose(h_vec[idx_r : idx_r + 1], h_row_ref, atol=1e-14, rtol=1e-13)

        # Empirical Jacobian spectral norm ||d Phi_dt / d h||_2 <= certified UB < 1.0
        for dt_j in (1e-4, 1.0, 3.0, 10.0):
            jac = torch.autograd.functional.jacobian(
                lambda hv, _dt=dt_j: cell(x0[:1], hv.unsqueeze(0), tm[:1], dt=_dt).squeeze(0),
                h0[0],
            )
            emp_lip = float(torch.linalg.svdvals(jac).max())
            ub_j = float(cell.lipschitz_upper_bound(dt=dt_j))
            assert emp_lip <= ub_j + 1e-6 and emp_lip < 1.0

        # Invalid dt shape rejected (prevents silent [N, N] broadcast!) & negative/NaN dt safe
        with pytest.raises(ValueError, match="must be scalar"):
            _ = cell(x0, h0, tm, dt=torch.ones((n, 2), dtype=torch.float64))
        with torch.no_grad():
            dt_bad = torch.tensor([-5.0, float("nan"), 0.0, 1.0, 3.0, 10.0], dtype=torch.float64)
            h_bad_dt = cell(x0, h0, tm, dt=dt_bad, cached_weights=weights)
            assert torch.isfinite(h_bad_dt).all()
            assert torch.equal(h_bad_dt[0], h0[0]) and torch.equal(h_bad_dt[1], h0[1])
    finally:
        torch.set_num_threads(prev_t)


def test_f4_liquid_neural_ode_gradcheck_nan_immunity_fm8_and_zero_sync() -> None:
    """LiquidNeuralODECore passes FP64 gradcheck, 0*NaN immunity, 0-ULP FM-8 & 0 Dynamo/syncs."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # 1) Exact FP64 torch.autograd.gradcheck across z < 0.35, z == 0.35, and z > 0.35
        torch.manual_seed(1201)
        cell_gc = LiquidNeuralODECore(
            hidden_dim=8,
            core_dim=4,
            lipschitz_bound=0.85,
            tau_min=1.0,
            tau_max=4.0,
            n_substeps=4,
            solver="etdrk4",
        ).double()
        x_gc = torch.randn((5, 8), dtype=torch.float64, requires_grad=True)
        h_gc = torch.randn((5, 8), dtype=torch.float64, requires_grad=True)
        tm_gc = torch.randn((5, 8), dtype=torch.float64, requires_grad=True)
        dt_gc = torch.tensor([0.05, 0.35, 1.0, 3.0, 10.0], dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda a, b, c, d_t: cell_gc(a, b, c, dt=d_t),
            (x_gc, h_gc, tm_gc, dt_gc),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

        # 2) Full TitansCognitiveCore(use_f4_continuous_liquid_ode=True) 0*NaN + finite grads
        torch.manual_seed(1202)
        n, d = 24, 32
        cog_ode = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="soft",
            thinking_steps=3,
            use_context_engineer=True,
            use_f4_continuous_liquid_ode=True,
        )
        assert isinstance(cog_ode.core_cell, LiquidNeuralODECore)
        g = torch.Generator().manual_seed(1203)
        x_c = torch.randn((n, d), generator=g)
        ctx = torch.randn((n, 12), generator=g)
        exp = torch.randn((n, 6), generator=g)
        rmt = torch.randn((n, 5), generator=g)
        dt_irr = torch.tensor([0.0, 1e-4, 1.0, 3.0, 10.0, 1.0] * 4, dtype=torch.float32)

        x_nan = x_c.clone()
        x_nan[0, 0] = float("nan")
        x_nan.requires_grad_(True)
        cog_ode.train()
        cog_ode.zero_grad(set_to_none=True)
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            fh, _, diag = cog_ode(
                x_nan, ctx, exposures=exp, rmt_loadings=rmt, enable_early_exit=False, dt=dt_irr
            )
        assert torch.isfinite(fh).all()
        assert float(fh[0].detach().abs().max()) == 0.0
        assert float(diag["lipschitz_upper_bound"].detach()) < 1.0  # type: ignore[union-attr]
        loss = fh.square().mean() + diag["weighted_ponder_loss"] + diag["tool_aux_loss"]  # type: ignore[operator]
        loss.backward()
        assert x_nan.grad is not None and torch.isfinite(x_nan.grad).all()
        assert float(x_nan.grad[0].abs().max()) == 0.0
        for name, p in cog_ode.named_parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), f"Bad grad in Liquid ODE param {name}"

        # 3) 0-ULP FM-8 isolation on LiquidNeuralODECore & TitansCognitiveCore(no_tools)
        cog_nt = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="no_tools",
            thinking_steps=3,
            use_f4_continuous_liquid_ode=True,
        ).eval()
        x_cn_mut = x_c.clone()
        x_cn_mut[12:] = x_cn_mut[12:] * 40.0 + 200.0
        x_cn_mut[13, 0] = float("nan")
        ctx_cn_mut = ctx.clone()
        ctx_cn_mut[12:] = ctx_cn_mut[12:] * 25.0 - 100.0
        dt_cn_mut = dt_irr.clone()
        dt_cn_mut[12:] = 10.0

        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            h_nt_1, sh_1, _ = cog_nt(x_c, ctx, dt=dt_irr, enable_early_exit=False)
            h_nt_2, sh_2, _ = cog_nt(x_cn_mut, ctx_cn_mut, dt=dt_cn_mut, enable_early_exit=False)
        assert torch.equal(h_nt_1[:12], h_nt_2[:12])
        for s_a, s_b in zip(sh_1, sh_2, strict=True):
            assert torch.equal(s_a[:12], s_b[:12])

        # Also verify exact dt=0.0 identity on TitansCognitiveCore(liquid ODE ON)
        with torch.no_grad():
            h_zero_dt, sh_zero_dt, _ = cog_nt(x_c, ctx, dt=0.0, enable_early_exit=False)
        for sk_z in sh_zero_dt:
            assert torch.equal(sk_z, x_c)
        assert torch.allclose(h_zero_dt, x_c, atol=1e-6, rtol=1e-6)

        # 4) Zero Dynamo graph breaks on LiquidNeuralODECore & 0 static host syncs on COGCORE_SRC
        cell_dyn = cog_nt.core_cell.eval()
        exp_ode = torch._dynamo.explain(cell_dyn)(x_c, x_c, x_c, dt=dt_irr)
        assert exp_ode.graph_break_count == 0, f"LiquidODE Dynamo breaks: {exp_ode.break_reasons}"
        rep_cog = audit_zero_host_syncs(COGCORE_SRC)
        assert rep_cog["clean"] and rep_cog["total_findings"] == 0, f"Syncs in cogcore: {rep_cog}"
    finally:
        torch.set_num_threads(prev_t)


def test_f4_aud1_to_6_and_m7_m8_regression_gates() -> None:
    """Permanent Round-2 regression suite closing ALL 6 `#377` defects (`F4-AUD-1..6`) & `M7/M8`."""
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        d = 24
        n_a, n_b = 6, 6
        n = n_a + n_b
        pids_plural = torch.tensor([17] * n_a + [35] * n_b, dtype=torch.long)

        # ------------------------------------------------------------------
        # F4-AUD-1: Canonical plural `batch["fm8_partition_ids"]` on standalone & attached F4
        # ------------------------------------------------------------------
        torch.manual_seed(3771)
        ars = MassiveQuantToolArsenal32(
            hidden_dim=d, context_dim=12, use_causal_mad_tool_norm=True
        ).eval()
        h0 = torch.randn(n, d)
        b_clean = _make_full_batch(n, seed=3772)
        b_clean["fm8_partition_ids"] = pids_plural
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            ars.reset_memory()
            o_base = ars(h0, batch=b_clean)
            o_base_t1 = ars(h0, batch=b_clean)
            for p_mode in ("+500", "nan"):
                b_p = {k: v.clone() for k, v in b_clean.items()}
                h_p = h0.clone()
                val = 500.0 if p_mode == "+500" else float("nan")
                h_p[n_a:] = val
                b_p["prices"][n_a:] = val
                b_p["context"][n_a:] = val
                ars.reset_memory()
                o_p = ars(h_p, batch=b_p)
                o_p_t1 = ars(h_p, batch=b_p)
                assert torch.equal(o_base["h_arsenal"][:n_a], o_p["h_arsenal"][:n_a]), (
                    f"F4-AUD-1 standalone plural fm8_partition_ids bleed on {p_mode}"
                )
                assert torch.equal(o_base_t1["h_arsenal"][:n_a], o_p_t1["h_arsenal"][:n_a]), (
                    f"F4-AUD-1 standalone plural fm8_partition_ids t=1 inertia bleed on {p_mode}"
                )
                assert torch.equal(o_base["tool_signals_32"][:n_a], o_p["tool_signals_32"][:n_a]), (
                    f"F4-AUD-1 standalone plural tool_signals_32 bleed on {p_mode}"
                )

        # Attached F4 t=0 -> step_matured -> t=1 with ONLY plural `fm8_partition_ids`
        m_f4_a = build_family_model(
            "cog_v2_10tools_soft_k3",
            hidden_dim=32,
            prices_dim=19,
            fundamentals_dim=16,
            macro_dim=12,
            news_dim=16,
            charts_dim=16,
            physics_dim=24,
            context_dim=12,
            exposures_dim=6,
            rmt_dim=5,
            use_neuromod_memory=False,
            use_hrr_hopfield=False,
            use_fused_blackwell_kernels=False,
        )
        m_f4_b = copy.deepcopy(m_f4_a)
        h_att_a = attach_massive_tool_arsenal_32_to_f4(
            m_f4_a, market="US", top_k=8, tool_rank=8, use_causal_mad_tool_norm=True
        )
        h_att_b = attach_massive_tool_arsenal_32_to_f4(
            m_f4_b, market="US", top_k=8, tool_rank=8, use_causal_mad_tool_norm=True
        )
        m_f4_b.massive_tool_arsenal_32.load_state_dict(  # type: ignore[union-attr]
            m_f4_a.massive_tool_arsenal_32.state_dict()  # type: ignore[union-attr]
        )
        m_f4_a.train()
        m_f4_b.train()
        b_poison_f4 = {k: v.clone() for k, v in b_clean.items()}
        b_poison_f4["prices"][n_a:] = 500.0
        b_poison_f4["context"][n_a:] = 500.0
        b_poison_f4["exposures"][n_a:] = 500.0
        b_poison_f4["rmt_loadings"][n_a:] = 500.0
        y_m_a = torch.randn((n, 6), generator=torch.Generator().manual_seed(3776))
        y_m_b = y_m_a.clone()
        y_m_b[n_a:] = 500.0
        with torch.no_grad():
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                o0_a = m_f4_a.forward_session(b_clean, None)
                o0_b = m_f4_b.forward_session(b_poison_f4, None)
            assert torch.equal(o0_a["final_hidden"][:n_a], o0_b["final_hidden"][:n_a]), (
                "F4-AUD-1/2 attached F4 t=0 plural fm8_partition_ids bleed"
            )
            assert torch.equal(o0_a["alpha"][:n_a], o0_b["alpha"][:n_a]), (
                "F4-AUD-1/2 attached F4 t=0 alpha plural fm8_partition_ids bleed"
            )
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                st_a = m_f4_a.step_matured(
                    o0_a["state"],
                    matured_batch=b_clean,
                    matured_targets=y_m_a,
                    matured_preds=o0_a["alpha"],
                    keep_grad=False,
                )
                st_b = m_f4_b.step_matured(
                    o0_b["state"],
                    matured_batch=b_poison_f4,
                    matured_targets=y_m_b,
                    matured_preds=o0_b["alpha"],
                    keep_grad=False,
                )
            ars_a = m_f4_a.massive_tool_arsenal_32
            ars_b = m_f4_b.massive_tool_arsenal_32
            assert float(ars_a.grpo_loto_prior_bias.abs().max()) == 0.0  # type: ignore[union-attr]
            assert float(ars_b.grpo_loto_prior_bias.abs().max()) == 0.0  # type: ignore[union-attr]
            assert float(ars_a.grpo_loto_prior_bias_fm8[0].abs().max()) > 0.0  # type: ignore[union-attr]
            assert torch.equal(
                ars_a.grpo_loto_prior_bias_fm8[0],
                ars_b.grpo_loto_prior_bias_fm8[0],  # type: ignore[union-attr]
            ), "F4-AUD-1 step_matured GRPO-LOTO US bucket bleed under plural fm8_partition_ids"
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                o1_a = m_f4_a.forward_session(b_clean, st_a)
                o1_b = m_f4_b.forward_session(b_poison_f4, st_b)
            assert torch.equal(o1_a["final_hidden"][:n_a], o1_b["final_hidden"][:n_a]), (
                "F4-AUD-1/2 attached F4 t=1 plural fm8_partition_ids bleed"
            )
            assert torch.equal(o1_a["alpha"][:n_a], o1_b["alpha"][:n_a]), (
                "F4-AUD-1/2 attached F4 t=1 alpha plural fm8_partition_ids bleed"
            )
        h_att_a.detach()
        h_att_b.detach()

        # ------------------------------------------------------------------
        # F4-AUD-2 + M8 kill: Full-toolbox TitansCognitiveCore (discrete + ODE) FM-8 fwd & bwd!
        # ------------------------------------------------------------------
        for use_ode in (False, True):
            torch.manual_seed(3772 + int(use_ode))
            cog = TitansCognitiveCore(
                hidden_dim=d,
                context_dim=12,
                toolbox_version="v2_10tools",
                tool_mode="soft",
                thinking_steps=2,
                use_f4_continuous_liquid_ode=use_ode,
            )
            x_base = torch.randn(n, d)
            ctx_b = torch.randn(n, 12)
            exp_b = torch.randn(n, 6)
            rmt_b = torch.randn(n, 5)
            cog.eval()
            with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                h_ref, _, _ = cog(
                    x_base,
                    ctx_b,
                    exposures=exp_b,
                    rmt_loadings=rmt_b,
                    fm8_partition_ids=pids_plural,
                    enable_early_exit=False,
                )
                for p_val in (500.0, float("nan")):
                    xp, cp, ep, rp = x_base.clone(), ctx_b.clone(), exp_b.clone(), rmt_b.clone()
                    xp[n_a:] = p_val
                    cp[n_a:] = p_val
                    ep[n_a:] = p_val
                    rp[n_a:] = p_val
                    h_mut, _, _ = cog(
                        xp,
                        cp,
                        exposures=ep,
                        rmt_loadings=rp,
                        fm8_partition_ids=pids_plural,
                        enable_early_exit=False,
                    )
                    assert torch.equal(h_ref[:n_a], h_mut[:n_a]), (
                        f"F4-AUD-2/M8 eval bleed (use_ode={use_ode}, poison={p_val})"
                    )

            # Backward NaN containment on p0 when p1 is NaN (all tool_router & h_p0 grads finite!)
            cog.train()
            cog.zero_grad(set_to_none=True)
            xp_g = x_base.clone()
            cp_g = ctx_b.clone()
            ep_g = exp_b.clone()
            rp_g = rmt_b.clone()
            xp_g[n_a:] = float("nan")
            cp_g[n_a:] = float("nan")
            ep_g[n_a:] = float("nan")
            rp_g[n_a:] = float("nan")
            xp_g.requires_grad_(True)
            h_tr, _, _ = cog(
                xp_g,
                cp_g,
                exposures=ep_g,
                rmt_loadings=rp_g,
                fm8_partition_ids=pids_plural,
                enable_early_exit=False,
            )
            assert torch.isfinite(h_tr[:n_a]).all()
            h_tr[:n_a].square().sum().backward()
            assert xp_g.grad is not None and torch.isfinite(xp_g.grad[:n_a]).all()
            for pname, param in cog.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), (
                        f"F4-AUD-2/M8 NaN param grad in {pname} (use_ode={use_ode})"
                    )

        # ------------------------------------------------------------------
        # F4-AUD-3: CPU BF16 autocast 0-ULP immunity on LiquidNeuralODECore & TitansCognitiveCore
        # ------------------------------------------------------------------
        torch.manual_seed(3773)
        cell_ac = LiquidNeuralODECore(hidden_dim=16, core_dim=16).eval()
        xa_c = torch.randn(6, 16)
        ha_c = torch.randn(6, 16)
        ta_c = torch.randn(6, 16)
        with torch.no_grad():
            y_fp32 = cell_ac(xa_c, ha_c, ta_c, dt=1.5)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                y_ac = cell_ac(xa_c, ha_c, ta_c, dt=1.5)
            assert torch.equal(y_fp32, y_ac), "F4-AUD-3 LiquidNeuralODECore leaked into BF16"

        cog_ac = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="soft",
            thinking_steps=2,
            use_f4_continuous_liquid_ode=True,
        ).eval()
        with torch.no_grad():
            hc_fp32, _, _ = cog_ac(x_base, ctx_b, exposures=exp_b, rmt_loadings=rmt_b)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                hc_ac, _, _ = cog_ac(x_base, ctx_b, exposures=exp_b, rmt_loadings=rmt_b)
            assert torch.equal(hc_fp32, hc_ac), "F4-AUD-3 TitansCognitiveCore leaked into BF16"

        # ------------------------------------------------------------------
        # F4-AUD-4 + M7 kill: Direct LiquidNeuralODECore h=1e20 VJP & direct NaN fwd+bwd!
        # ------------------------------------------------------------------
        cell_ext = LiquidNeuralODECore(hidden_dim=16, core_dim=16).train()
        cell_ext.zero_grad(set_to_none=True)
        x_e = torch.randn(4, 16, requires_grad=True)
        h_e = torch.full((4, 16), 1e20, dtype=torch.float32, requires_grad=True)
        t_e = torch.randn(4, 16, requires_grad=True)
        y_e = cell_ext(x_e, h_e, t_e, dt=1.0)
        assert torch.isfinite(y_e).all(), "F4-AUD-4 non-finite output at h=1e20"
        y_e.sum().backward()
        assert x_e.grad is not None and torch.isfinite(x_e.grad).all()
        assert h_e.grad is not None and torch.isfinite(h_e.grad).all()
        for pname, param in cell_ext.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"F4-AUD-4 NaN grad at h=1e20 in {pname}"

        # M7 direct NaN call into LiquidNeuralODECore (bypasses TitansCognitiveCore pre-mask!)
        cell_ext.zero_grad(set_to_none=True)
        x_mn = torch.randn(4, 16)
        h_mn = torch.randn(4, 16)
        x_mn[0, 1] = float("nan")
        h_mn[1, 2] = float("nan")
        x_mn.requires_grad_(True)
        h_mn.requires_grad_(True)
        y_mn = cell_ext(x_mn, h_mn, torch.randn(4, 16), dt=1.0)
        assert torch.isfinite(y_mn).all()
        assert float(y_mn[:2].detach().abs().max()) == 0.0
        y_mn.square().sum().backward()
        assert x_mn.grad is not None and torch.isfinite(x_mn.grad).all()
        assert h_mn.grad is not None and torch.isfinite(h_mn.grad).all()
        assert float(x_mn.grad[:2].abs().max()) == 0.0
        assert float(h_mn.grad[:2].abs().max()) == 0.0
        for pname, param in cell_ext.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"M7 NaN grad in {pname}"

        # ------------------------------------------------------------------
        # F4-AUD-5: T29 unambiguous layout when N == T == 12 (no [T, C] vs [N, T] flip!)
        # ------------------------------------------------------------------
        mac_tc = torch.zeros(12, 4, dtype=torch.float32)
        mac_tc[-1, :] = 3.5
        z_3d = _causal_rolling_macro_t29(
            mac_tc.unsqueeze(0), 12, torch.device("cpu"), torch.float32, use_mad=True
        )
        z_tc = _causal_rolling_macro_t29(
            mac_tc, 12, torch.device("cpu"), torch.float32, use_mad=True, layout="tc"
        )
        assert torch.equal(z_3d, z_tc)
        assert float(z_tc.mean()) > 1.5 and float(z_tc.std()) == 0.0, (
            f"F4-AUD-5 T29 broadcast broken at N==T==12: mean={float(z_tc.mean())}"
        )
        with pytest.raises(ValueError, match="Ambiguous 2D macro_regime_series"):
            _causal_rolling_macro_t29(
                torch.zeros(13, 4), 12, torch.device("cpu"), torch.float32, layout="nt"
            )

        # ------------------------------------------------------------------
        # F4-AUD-6(a) & (b): T31 sentinel `1 << 62` + NaN guard & ODE total `max_dt` clamp!
        # ------------------------------------------------------------------
        sent = 1 << 62
        prev_a = torch.tensor([99.0, 0.5, float("nan")], dtype=torch.float32)
        prev_u = torch.tensor([sent, 42, 77], dtype=torch.int64)
        curr_u = torch.tensor([sent, 42, 77], dtype=torch.int64)
        aligned = _align_prev_alpha_by_uid(prev_a, prev_u, curr_u)
        assert aligned is not None and torch.equal(
            aligned, torch.tensor([0.0, 0.5, 0.0], dtype=torch.float32)
        ), f"F4-AUD-6(a) sentinel/NaN leak: {aligned}"

        cog_dt = TitansCognitiveCore(
            hidden_dim=d,
            context_dim=12,
            toolbox_version="v2_10tools",
            tool_mode="no_tools",
            thinking_steps=4,
            use_f4_continuous_liquid_ode=True,
        ).eval()
        with torch.no_grad():
            h_dt30, _, _ = cog_dt(x_base, ctx_b, dt=30.0, enable_early_exit=False)
            h_dt100, _, _ = cog_dt(x_base, ctx_b, dt=100.0, enable_early_exit=False)
        assert torch.equal(h_dt30, h_dt100), "F4-AUD-6(b) total dt exceeded max_dt=30.0"
    finally:
        torch.set_num_threads(prev_t)
