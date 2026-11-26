"""Strict verification suite for Massive 32-Tool Market-Casuistry Arsenal (`#567`).

Verifies every hard invariant on strict IEEE `FP32` (CPU-only, `0` host/`cuSOLVER` syncs):
  1. Static `audit_zero_host_syncs == 0`, ZERO runtime `torch.tensor(...)`, exact `32` unique
     tools across `8` domains × `4` tools, FM-8 US/CN isolation.
  2. 2-Stage Sparse Hierarchical Router (`8 -> 32`, `top_k=6..8`), DeepSeek-V3 aux-loss-free
     `router_balance_bias` updates, online train-only `GRPO-LOTO` prior (`0.0` mutation in eval),
     `PrecisionWeightedToolConsensus`, and live step-0 gradients on **100%** of parameters.
  3. Edge immunity from Step 0: `N=0` autograd-connected `.backward()`, `N=1`, odd `D=17`,
     `100%` missingness / `NaN`/`Inf` poison (`0` NaNs), `0.00e+00` causality, and uncapped
     `N=6,000` `ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True)` `0` host + `0` `cuSOLVER`
     syncs.
  4. Controlled official variations `F4_arsenal32` (`attach_massive_tool_arsenal_32_to_f4`,
     reversible `.detach()` bit-exact restoration, base `F4_super_champ` untouched) and
     `F5_VARIANTS["F5_apex_arsenal32"]` (base `F5_apex_agentic` untouched).
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest
import torch

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import ZeroSyncAndCuSolverDispatchGuard
from mars_titan.models.mmarrs.full_history_train import reset_episodic_buffers
from mars_titan.models.mmarrs.granular_heads import MMARRSMultiTaskLoss
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    F5_VARIANTS,
    build_mars_titan_f5_apex_agentic,
    compute_f5_composite_loss,
)
from mars_titan.models.mmarrs.massive_tool_arsenal_32_sota import (
    MASSIVE_TOOL_CATALOG_32,
    NUM_ARSENAL_DOMAINS,
    NUM_ARSENAL_TOOLS,
    TOOL_DOMAINS_8,
    TOOL_NAMES_32,
    MassiveArsenal32Config,
    MassiveQuantToolArsenal32,
    attach_massive_tool_arsenal_32_to_f4,
)
from mars_titan.models.mmarrs.model import build_family_model

REPO_ROOT = Path(__file__).resolve().parents[2]
ARSENAL_SRC = (
    REPO_ROOT / "src" / "mars_titan" / "models" / "mmarrs" / "massive_tool_arsenal_32_sota.py"
)


def _make_batch(n: int, *, seed: int = 11, drop_frac: float = 0.0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    mm = (torch.rand((n, 5), generator=g) >= float(drop_frac)).float()
    if drop_frac >= 1.0:
        mm.zero_()
    elif drop_frac <= 0.0:
        mm.fill_(1.0)
    return dict(
        prices=torch.randn((n, 46), generator=g) * 0.1,
        fundamentals=torch.randn((n, 32), generator=g) * 0.1,
        macro=torch.randn((n, 24), generator=g) * 0.1,
        news=torch.randn((n, 32), generator=g) * 0.1,
        charts=torch.randn((n, 32), generator=g) * 0.1,
        physics=torch.randn((n, 24), generator=g) * 0.1,
        context=torch.randn((n, 12), generator=g) * 0.1,
        exposures=torch.randn((n, 9), generator=g) * 0.1,
        rmt_loadings=torch.randn((n, 5), generator=g) * 0.1,
        asset_ids=torch.arange(n, dtype=torch.int64),
        modality_mask=mm,
        modality_present=mm,
        modality_age=torch.rand((n, 5), generator=g) * 30.0,
        realized_vol=torch.full((n,), 0.02, dtype=torch.float32),
        adv_usd=torch.full((n,), 1e7, dtype=torch.float32),
        target_returns=torch.randn((n, 6), generator=g) * 0.01,
    )


def test_static_zero_sync_catalog_32_and_fm8_isolation() -> None:
    """Verify 0 host-sync patterns, 0 AST torch.tensor(), 8x4=32 unique catalog, FM-8 guard."""
    rep = audit_zero_host_syncs(ARSENAL_SRC)
    assert rep["clean"] and rep["total_findings"] == 0, f"Host-sync findings: {rep}"

    tree = ast.parse(ARSENAL_SRC.read_text(encoding="utf-8"))
    bad_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and node.func.attr == "tensor"
            ):
                bad_calls.append(int(node.lineno))
    assert bad_calls == [], f"Runtime torch.tensor(...) calls at lines: {bad_calls}"

    assert NUM_ARSENAL_DOMAINS == 8
    assert NUM_ARSENAL_TOOLS == 32
    assert len(MASSIVE_TOOL_CATALOG_32) == 32
    assert len(set(TOOL_NAMES_32)) == 32
    assert len({t.code for t in MASSIVE_TOOL_CATALOG_32}) == 32
    dom_counts = Counter(t.domain for t in MASSIVE_TOOL_CATALOG_32)
    assert set(dom_counts.keys()) == set(TOOL_DOMAINS_8)
    assert all(c == 4 for c in dom_counts.values())

    with pytest.raises(ValueError, match="FM-8"):
        MassiveArsenal32Config(market="EU")  # type: ignore[arg-type]


def test_arsenal32_hierarchical_router_grpo_loto_balance_bias_and_100pct_grads() -> None:
    """Verify 8->32 top_k routing, DeepSeek-V3 balance bias, GRPO-LOTO, and 100% step-0 grads."""
    torch.manual_seed(42)
    cfg = MassiveArsenal32Config(hidden_dim=32, market="US", top_k=8, tool_rank=12)
    ars = MassiveQuantToolArsenal32(cfg)
    b = _make_batch(48, seed=101)
    h = torch.randn(48, 32, requires_grad=True)

    bias_before = ars.router_balance_bias.clone()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out = ars(h, batch=b, prev_alpha=torch.randn(48) * 0.01)
        loss = (
            out["h_arsenal"].square().mean()
            + out["delta_alpha"].square().mean()
            + out["router_z_loss"]
        )
        loss.backward()

    assert out["tool_signals_32"].shape == (48, 32)
    assert out["domain_weights"].shape == (48, 8)
    assert out["tool_weights"].shape == (48, 32)
    assert out["topk_indices"].shape == (48, 8)
    assert torch.isfinite(out["h_arsenal"]).all()
    assert torch.isfinite(out["delta_alpha"]).all()
    # Exact sparsity: each row selects at most top_k=8 tools & weights sum to 1.0
    nz_per_row = (out["tool_weights"].detach() > 0.0).sum(dim=-1)
    assert int(nz_per_row.max()) == 8 and int(nz_per_row.min()) == 8
    assert float((out["tool_weights"].detach().sum(dim=-1) - 1.0).abs().max()) < 1e-5
    # DeepSeek-V3 balance bias updated in training mode
    assert float((ars.router_balance_bias - bias_before).abs().max()) > 0.0

    # 100% of learnable parameters MUST receive live non-zero finite gradients on step 0!
    for name, p in ars.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad on {name}"

    # Online GRPO-LOTO updates strictly in train() and is exact 0.0 no-op in eval()
    p0 = ars.grpo_loto_prior_bias.clone()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        ars.update_grpo_loto_prior(out["spec_alphas"].detach(), b["target_returns"][:, 0])
    assert float((ars.grpo_loto_prior_bias - p0).abs().max()) > 0.0
    ars.eval()
    p1 = ars.grpo_loto_prior_bias.clone()
    ars.update_grpo_loto_prior(out["spec_alphas"].detach(), b["target_returns"][:, 0])
    assert float((ars.grpo_loto_prior_bias - p1).abs().max()) == 0.0


@pytest.mark.parametrize("drop_frac", [0.0, 0.5, 0.9, 1.0])
def test_edge_immunity_n0_backward_odd_d_missingness_and_n6000_zero_sync(drop_frac: float) -> None:
    """Verify N=0 .backward(), N=1, odd D=17, 100% NaN/blackout, and N=6,000 0-sync scaling."""
    torch.manual_seed(19)
    ars = MassiveQuantToolArsenal32(
        MassiveArsenal32Config(hidden_dim=32, market="CN", top_k=6, tool_rank=12)
    )
    b = _make_batch(40, seed=202, drop_frac=drop_frac)
    h = torch.randn(40, 32)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out = ars(h, batch=b)
    assert torch.isfinite(out["h_arsenal"]).all()
    assert torch.isfinite(out["delta_alpha"]).all()
    assert torch.isfinite(out["router_z_loss"].detach()).all()

    if drop_frac == 0.0:
        # N=0 and N=1 autograd-connected .backward() under ZeroSyncGuard
        for n_edge in (0, 1):
            h_e = torch.randn(n_edge, 32)
            if n_edge == 1:
                h_e[0, 0] = float("nan")
            h_e.requires_grad_(True)
            b_e = _make_batch(n_edge, seed=205)
            ars.zero_grad(set_to_none=True)
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
                o_e = ars(h_e, batch=b_e)
                (
                    o_e["h_arsenal"].sum() + o_e["delta_alpha"].sum() + o_e["router_z_loss"]
                ).backward()
            assert o_e["h_arsenal"].shape == (n_edge, 32)
            assert torch.isfinite(o_e["h_arsenal"].detach()).all()
            assert h_e.grad is not None and torch.isfinite(h_e.grad).all()
            assert ars.blend_gamma.grad is not None

        # Odd hidden_dim D=17 + poisoned NaN/Inf inputs
        ars_odd = MassiveQuantToolArsenal32(
            MassiveArsenal32Config(hidden_dim=17, market="US", top_k=6, tool_rank=8)
        )
        h_odd = torch.randn(16, 17)
        h_odd[0, 0] = float("nan")
        h_odd[1, 5] = float("inf")
        b_odd = _make_batch(16, seed=209, drop_frac=1.0)
        b_odd["prices"][2, 0] = float("nan")
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_odd = ars_odd(h_odd, batch=b_odd)
        assert o_odd["h_arsenal"].shape == (16, 17)
        assert torch.isfinite(o_odd["h_arsenal"].detach()).all()
        assert float(o_odd["h_arsenal"][:2].detach().abs().max()) == 0.0

        # Uncapped N=6,000 strict FP32 zero-sync forward pass
        ars.eval()
        h_big = torch.randn(6000, 32, dtype=torch.float32)
        b_big = _make_batch(6000, seed=300)
        with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
            o_big = ars(h_big, batch=b_big)
        assert o_big["h_arsenal"].shape == (6000, 32)
        assert o_big["h_arsenal"].dtype == torch.float32
        assert torch.isfinite(o_big["h_arsenal"]).all()
        assert torch.isfinite(o_big["delta_alpha"]).all()


def test_f4_arsenal32_and_f5_apex_arsenal32_preserve_base_and_causality() -> None:
    """Verify F4_arsenal32 & F5_apex_arsenal32: base untouched, 0.0 causality, 0 syncs."""
    torch.manual_seed(66)
    f4 = build_family_model(
        "cog_v2_10tools_soft_k3",
        market="US",
        family="titans_cognitive_core",
        hidden_dim=32,
        max_loops=2,
        prices_dim=46,
        fundamentals_dim=32,
        macro_dim=24,
        news_dim=32,
        charts_dim=32,
        physics_dim=24,
        context_dim=12,
        exposures_dim=9,
        rmt_dim=5,
        use_fused_blackwell_kernels=False,
    )
    b1 = _make_batch(24, seed=401)
    b2 = _make_batch(24, seed=402)
    f4.eval()
    with torch.no_grad():
        base_f4_res = f4(b1)
        base_out = base_f4_res["alpha"].clone()
        base_last_loop = base_f4_res["loop_outputs"][-1]["alpha"].clone()

    handle = attach_massive_tool_arsenal_32_to_f4(f4, market="US", top_k=8, gamma_init=0.20)
    assert handle.extra_params > 0
    with pytest.raises(RuntimeError, match="already attached"):
        attach_massive_tool_arsenal_32_to_f4(f4)

    f4.train()
    f4.zero_grad(set_to_none=True)
    mt_loss_fn = MMARRSMultiTaskLoss(use_fused_blackwell_kernels=False)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        out_f4 = f4(b1)
        mt_res = mt_loss_fn(
            step_outputs=out_f4["loop_outputs"],
            targets=dict(returns=b1["target_returns"]),
            exposures=b1["exposures"],
        )
        loss_f4 = mt_res["total"] + out_f4["arsenal32_router_z_loss"]
        loss_f4.backward()
    assert "arsenal32_router_z_loss" in out_f4
    assert "arsenal32_active_tools_eff" in out_f4
    assert torch.isfinite(out_f4["alpha"]).all()
    assert float((out_f4["alpha"].detach() - base_out).abs().max()) > 1e-6
    # Regression (#569 P1): loop_outputs[-1] gets delta_alpha & 29/29 live grads via MultiTaskLoss
    assert float((out_f4["loop_outputs"][-1]["alpha"].detach() - base_last_loop).abs().max()) > 1e-6
    ars_f4 = f4.massive_tool_arsenal_32
    dead_f4 = [
        name
        for name, p in ars_f4.named_parameters()
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().max()) == 0.0
    ]
    assert dead_f4 == [], f"Dead arsenal32 params on F4 via MMARRSMultiTaskLoss: {dead_f4}"
    assert len(list(ars_f4.named_parameters())) == 30

    # Strict 0.00e+00 causality across sessions
    f4.eval()
    reset_episodic_buffers(f4)
    with torch.no_grad():
        s1_a = f4(b1)["alpha"].clone()
    reset_episodic_buffers(f4)
    b2_mut = {k: (v * 5.0 if k == "prices" else v) for k, v in b2.items()}
    with torch.no_grad():
        s1_b = f4(b1)["alpha"].clone()
        _ = f4(b2_mut)
    assert float((s1_a - s1_b).abs().max()) == 0.0

    # Detach restores base F4 bit-exact (0.0)
    handle.detach()
    reset_episodic_buffers(f4)
    with torch.no_grad():
        restored = f4(b1)["alpha"].clone()
    assert float((restored - base_out).abs().max()) == 0.0

    # Official F5_VARIANTS["F5_apex_arsenal32"] vs untouched F5_apex_agentic
    assert "F5_apex_arsenal32" in F5_VARIANTS
    m_base = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic", market="US", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    m_ars = build_mars_titan_f5_apex_agentic(
        "F5_apex_arsenal32", market="CN", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    assert m_base.arsenal32 is None
    assert m_ars.arsenal32 is not None

    m_ars.train()
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_f5 = m_ars(b1)
        l_f5 = compute_f5_composite_loss(
            o_f5, targets=dict(returns=b1["target_returns"]), exposures=b1["exposures"]
        )
        l_f5["total"].backward()
        _ = m_ars.step_matured(
            o_f5["state"],
            matured_batch=b1,
            matured_targets=b1["target_returns"],
            matured_preds=o_f5["alpha"].detach(),
            keep_grad=False,
        )
    assert "arsenal32_router_z_loss" in o_f5
    assert "arsenal32_active_tools_eff" in o_f5
    assert torch.isfinite(o_f5["alpha"]).all()
    assert m_ars.arsenal32.tool_basis_in.grad is not None
    assert float(m_ars.arsenal32.tool_basis_in.grad.abs().max()) > 0.0
    assert float(m_ars.arsenal32.grpo_loto_prior_bias.abs().max()) > 0.0


def test_wave7g_causal_domain_inertia_churn_reg_reset_memory_and_dynamo() -> None:
    """Verify Wave-7G causal 8-domain inertia, churn reg, reset_memory, causality & 0 breaks."""
    torch.manual_seed(88)
    cfg_on = MassiveArsenal32Config(
        hidden_dim=32,
        market="US",
        top_k=8,
        tool_rank=12,
        use_domain_inertia=True,
        domain_inertia_decay=0.85,
        domain_inertia_gate_init=0.30,
        domain_churn_weight=0.02,
    )
    cfg_off = MassiveArsenal32Config(
        hidden_dim=32,
        market="US",
        top_k=8,
        tool_rank=12,
        use_domain_inertia=False,
    )
    ars_on = MassiveQuantToolArsenal32(cfg_on)
    ars_off = MassiveQuantToolArsenal32(cfg_off)
    # Mirror shared parameters for exact A/B inertia comparison
    off_sd = ars_off.state_dict()
    for k, v in ars_on.state_dict().items():
        if k in off_sd:
            off_sd[k].copy_(v)

    # 1. Ablation opt-out: exact 29 params, 0 buffer mutation, 100% live grads
    assert len(list(ars_off.named_parameters())) == 29
    assert len(list(ars_on.named_parameters())) == 30
    b0 = _make_batch(40, seed=601)
    h0 = torch.randn(40, 32, requires_grad=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_off = ars_off(h0, batch=b0)
        (
            o_off["h_arsenal"].square().mean()
            + o_off["delta_alpha"].square().mean()
            + o_off["router_z_loss"]
        ).backward()
    assert float(o_off["domain_churn_reg"].detach()) == 0.0
    assert float(ars_off.domain_logit_init_traces.abs().max()) == 0.0
    for name, p in ars_off.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().max()) > 0.0, f"Zero grad in opt-out mode on {name}"

    # 2. Causal inertia damps noisy 1-day 8-domain flipping vs stateless router & exposes churn_reg
    # Make domain_router strongly sensitive so regime shocks visibly move raw domain probabilities
    with torch.no_grad():
        ars_on.domain_router.weight.mul_(8.0)
        ars_off.domain_router.weight.copy_(ars_on.domain_router.weight)
    ars_on.eval()
    ars_off.eval()
    ars_on.reset_memory()
    g = torch.Generator().manual_seed(707)
    h_reg = torch.randn((48, 32), generator=g) + 1.2
    b_reg = _make_batch(48, seed=708)
    with torch.no_grad(), ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_on_0 = ars_on(h_reg, batch=b_reg)
        _ = ars_off(h_reg, batch=b_reg)
        for _s in range(5):
            hs = h_reg + 0.1 * torch.randn((48, 32), generator=g)
            o_on_prev = ars_on(hs, batch=b_reg)
            o_off_prev = ars_off(hs, batch=b_reg)
        # Inject 1-day opposite-regime shock
        h_shock = -h_reg + 0.2 * torch.randn((48, 32), generator=g)
        b_shock = _make_batch(48, seed=799)
        o_on_shock = ars_on(h_shock, batch=b_shock)
        o_off_shock = ars_off(h_shock, batch=b_shock)
    assert 0.25 <= float(o_on_0["domain_inertia_gate_mean"]) <= 0.35
    assert float(o_on_0["domain_churn_reg"]) == 0.0  # Cold-start Day 0 has no prior session
    p_on_prev = o_on_prev["domain_weights"].mean(dim=0)
    p_on_shock = o_on_shock["domain_weights"].mean(dim=0)
    p_off_prev = o_off_prev["domain_weights"].mean(dim=0)
    p_off_shock = o_off_shock["domain_weights"].mean(dim=0)
    churn_on = float((p_on_shock - p_on_prev).abs().sum())
    churn_off = float((p_off_shock - p_off_prev).abs().sum())
    assert churn_on < churn_off
    assert float(o_on_shock["domain_churn_reg"]) > 0.0

    # Verify domain_churn_reg carries live gradient into domain_inertia_gate_logit on step >= 1
    ars_on.train()
    ars_on.zero_grad(set_to_none=True)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True):
        o_tr = ars_on(h_shock, batch=b_shock)
        o_tr["router_z_loss"].backward()
    assert ars_on.domain_inertia_gate_logit is not None
    assert ars_on.domain_inertia_gate_logit.grad is not None
    assert float(ars_on.domain_inertia_gate_logit.grad.abs().max()) > 0.0

    # 3. Exact 0.00e+00 multi-session future-mutation causality & reset_memory() reproducibility
    ars_on.eval()
    seq_h = [torch.randn((32, 32), generator=g) for _ in range(4)]
    seq_b = [_make_batch(32, seed=810 + i) for i in range(4)]
    seq_h_mut = [*seq_h[:3], seq_h[3] * 20.0 - 5.0]
    ars_on.reset_grpo_loto_prior()
    ars_on.reset_memory()
    with torch.no_grad():
        outs_a = [
            ars_on(h_i, batch=b_i)["delta_alpha"].clone()
            for h_i, b_i in zip(seq_h, seq_b, strict=True)
        ]
    ars_on.reset_memory()
    with torch.no_grad():
        outs_b = [
            ars_on(h_i, batch=b_i)["delta_alpha"].clone()
            for h_i, b_i in zip(seq_h_mut, seq_b, strict=True)
        ]
    for t in range(3):
        assert float((outs_a[t] - outs_b[t]).abs().max()) == 0.0
    # Preserves GRPO-LOTO prior while zeroing domain inertia traces
    ars_on.grpo_loto_prior_bias.fill_(0.25)
    ars_on.reset_memory()
    assert float(ars_on.domain_logit_ema_traces.abs().max()) == 0.0
    assert float(ars_on.domain_logit_init_traces.abs().max()) == 0.0
    assert float(ars_on.grpo_loto_prior_bias.min()) == pytest.approx(0.25)
    ars_on.grpo_loto_prior_bias.zero_()
    ars_on.reset_memory()
    with torch.no_grad():
        outs_c = [
            ars_on(h_i, batch=b_i)["delta_alpha"].clone()
            for h_i, b_i in zip(seq_h, seq_b, strict=True)
        ]
    for t in range(4):
        assert float((outs_a[t] - outs_c[t]).abs().max()) == 0.0

    # 4. reset_memory() delegation & epoch reproducibility on F4_arsenal32 and F5_apex_arsenal32
    f4 = build_family_model(
        "cog_v2_10tools_soft_k3",
        market="US",
        family="titans_cognitive_core",
        hidden_dim=32,
        max_loops=2,
        prices_dim=46,
        fundamentals_dim=32,
        macro_dim=24,
        news_dim=32,
        charts_dim=32,
        physics_dim=24,
        context_dim=12,
        exposures_dim=9,
        rmt_dim=5,
        use_fused_blackwell_kernels=False,
    )
    had_rm_f4 = hasattr(f4, "reset_memory")
    handle = attach_massive_tool_arsenal_32_to_f4(f4, market="US", top_k=8, gamma_init=0.20)
    assert hasattr(f4, "reset_memory")
    b1 = _make_batch(24, seed=901)
    b2 = _make_batch(24, seed=902)
    f4.eval()
    f4.reset_memory()
    reset_episodic_buffers(f4)
    with torch.no_grad():
        f4_1 = f4(b1)
        f4_2 = f4(b2, state=f4_1["state"])
    assert "arsenal32_domain_churn_reg" in f4_2
    assert float(f4.massive_tool_arsenal_32.domain_logit_init_traces.max()) == 1.0
    f4.reset_memory()
    reset_episodic_buffers(f4)
    assert float(f4.massive_tool_arsenal_32.domain_logit_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        f4_1_rep = f4(b1)
        f4_2_rep = f4(b2, state=f4_1_rep["state"])
    assert float((f4_1["alpha"] - f4_1_rep["alpha"]).abs().max()) == 0.0
    assert float((f4_2["alpha"] - f4_2_rep["alpha"]).abs().max()) == 0.0
    handle.detach()
    assert hasattr(f4, "reset_memory") == had_rm_f4

    m_f5 = build_mars_titan_f5_apex_agentic(
        "F5_apex_arsenal32", market="CN", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    m_f5.eval()
    m_f5.reset_memory()
    with torch.no_grad():
        o5_1 = m_f5(b1)
        o5_2 = m_f5(b2, state=o5_1["state"])
    assert m_f5.arsenal32 is not None
    assert float(m_f5.arsenal32.domain_logit_init_traces.max()) == 1.0
    m_f5.reset_memory()
    assert float(m_f5.arsenal32.domain_logit_ema_traces.abs().max()) == 0.0
    assert float(m_f5.arsenal32.domain_logit_init_traces.abs().max()) == 0.0
    with torch.no_grad():
        o5_1_rep = m_f5(b1)
        o5_2_rep = m_f5(b2, state=o5_1_rep["state"])
    assert float((o5_1["alpha"] - o5_1_rep["alpha"]).abs().max()) == 0.0
    assert float((o5_2["alpha"] - o5_2_rep["alpha"]).abs().max()) == 0.0

    # 5. Zero torch.compile / Dynamo graph breaks on MassiveQuantToolArsenal32
    ars_dyn = MassiveQuantToolArsenal32(cfg_on)
    ars_dyn.eval()
    h_dyn = torch.randn(32, 32)
    b_dyn = _make_batch(32, seed=950)
    explanation = torch._dynamo.explain(ars_dyn)(h_dyn, batch=b_dyn)
    assert explanation.graph_break_count == 0, (
        f"Unexpected Dynamo graph breaks ({explanation.graph_break_count}): "
        f"{explanation.break_reasons}"
    )
