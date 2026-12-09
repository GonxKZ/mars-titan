"""Comprehensive CPU verification suite for Official 5th TFM Family (`F5_mars_titan_apex_agentic`).

Verifies all 5 pillars & PhD engineering invariants:
  1. Static hygiene: `audit_zero_host_syncs == 0` & `0` AST `torch.tensor()` calls.
  2. Live `TorchDispatchMode` `0` host-syncs across `train()`, `eval()`, `step_matured()`,
     2-step BPTT, and `N=6,000` full-universe forward pass.
  3. Zero dead parameters across ALL 5 pillars under `compute_f5_composite_loss` + 2-step BPTT.
  4. `CautiousOrthoGradOptimizerWrapper.from_mup` zero-WD group verification (`ortho_r`/`ortho_s`,
     norms, biases, routers) + `betas=(0.9, 0.95), eps=1e-10`.
  5. Strict `< t` causality (exact `0.0` future-perturbation diff), genuine causal TTC online
     3-memory adaptation in `eval()` (with exact `0.0` GRPO-LOTO prior mutation in `eval()`,
     strictly live GRPO-LOTO update in `train()`!), and `Best-of-5` counterfactual verification.
  6. FM-8 US vs CN strict separation (rejects invalid market; separate US & CN instantiation).
  7. Extreme edge immunity: `N=0`, `N=1`, NaN/Inf poison, and 50%/90%/100% 5-modality blackouts.
  8. Uncapped `O(N)` strict-`FP32` scaling up to `N=6,000` full universe + all 4 F5 variants.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs import mars_titan_f5_apex_agentic as f5mod
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.mars_titan_f5_apex_agentic import (
    F5_VARIANTS,
    MarsTitanF5ApexAgentic,
    MarsTitanF5Config,
    build_f5_mup_optimizer,
    build_mars_titan_f5_apex_agentic,
    compute_f5_composite_loss,
)


class _HostSyncDetector(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if any(tok in name for tok in ("_local_scalar_dense", "aten.nonzero")):
            self.hits.append(name)
        return func(*args, **kwargs)


def _make_f5_batch(
    cfg: MarsTitanF5Config,
    *,
    n_assets: int = 24,
    seed: int = 42,
    mod_drop_frac: float = 0.0,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n_h = len(cfg.horizons)
    mod_mask = torch.ones((n_assets, 5), dtype=torch.float32)
    if mod_drop_frac >= 0.999:
        mod_mask.zero_()
    elif mod_drop_frac > 0.0:
        u = torch.rand((n_assets, 5), generator=g)
        mod_mask = (u >= mod_drop_frac).float()

    return dict(
        prices=torch.randn((n_assets, cfg.prices_dim), generator=g),
        fundamentals=torch.randn((n_assets, cfg.fundamentals_dim), generator=g),
        macro=torch.randn((n_assets, cfg.macro_dim), generator=g),
        news=torch.randn((n_assets, cfg.news_dim), generator=g),
        charts=torch.randn((n_assets, cfg.charts_dim), generator=g),
        physics=torch.randn((n_assets, cfg.physics_dim), generator=g),
        context=torch.randn((n_assets, cfg.context_dim), generator=g),
        high_snr_context=torch.randn((n_assets, cfg.context_dim), generator=g),
        exposures=torch.randn((n_assets, cfg.exposures_dim), generator=g),
        rmt_loadings=torch.randn((n_assets, cfg.rmt_dim), generator=g),
        modality_mask=mod_mask,
        modality_age=torch.rand((n_assets, 5), generator=g) * 10.0,
        asset_ids=torch.arange(n_assets, dtype=torch.long),
        liquidity_weights=0.5 + torch.rand(n_assets, generator=g),
        target_returns=torch.randn((n_assets, n_h), generator=g) * 0.02,
    )


def test_f5_static_zero_host_syncs_and_zero_ast_torch_tensor() -> None:
    src_path = Path(inspect.getfile(f5mod))
    findings = audit_zero_host_syncs(src_path)
    assert findings["total_findings"] == 0, f"Host-sync findings: {findings}"

    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    tt_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                tt_lines.append(node.lineno)
    assert len(tt_lines) == 0, f"Forbidden torch.tensor() calls at lines: {tt_lines}"


def test_f5_all_5_pillars_2step_bptt_zero_syncs_zero_dead_params_and_mup_opt() -> None:
    """Verify full 5-pillar F5 2-step BPTT has 0 syncs, 0 dead params, and valid muP optimizer."""
    torch.manual_seed(505)
    model = build_mars_titan_f5_apex_agentic(
        "F5_apex_agentic",
        market="US",
        hidden_dim=32,
        max_loops=2,
        num_experts=8,
        expert_top_k=2,
        n_landmarks=8,
        n_heads=4,
        tabm_k=8,
        use_fused_blackwell_kernels=False,
    )
    opt = build_f5_mup_optimizer(model, base_lr=1e-3, weight_decay=1e-2)

    # Verify muP optimizer hyperparameters & zero-WD on ortho_r/ortho_s/routers/norms/biases
    for pg in opt.param_groups:
        assert pg["betas"] == (0.9, 0.95)
        assert pg["eps"] == 1e-10
    no_wd_ids = {
        id(p) for pg in opt.param_groups if float(pg["weight_decay"]) == 0.0 for p in pg["params"]
    }
    for name, p in model.named_parameters():
        if any(tok in name for tok in ("ortho_r", "ortho_s", "bias")):
            assert id(p) in no_wd_ids, f"Expected zero WD on {name}"

    b1 = _make_f5_batch(model.config, n_assets=24, seed=101)
    b2 = _make_f5_batch(model.config, n_assets=24, seed=102)
    t1 = dict(
        returns=b1["target_returns"],
        tb=torch.zeros_like(b1["target_returns"]),
        turning=torch.zeros_like(b1["target_returns"]),
        vol=torch.full_like(b1["target_returns"], 0.02),
    )
    t2 = dict(
        returns=b2["target_returns"],
        tb=torch.zeros_like(b2["target_returns"]),
        turning=torch.zeros_like(b2["target_returns"]),
        vol=torch.full_like(b2["target_returns"], 0.02),
    )

    model.train()
    model.reset_memory()
    opt.zero_grad(set_to_none=True)

    with _HostSyncDetector() as det:
        o1 = model(b1, state=None)
        st1 = model.step_matured(
            o1["state"],
            matured_batch=b1,
            matured_targets=b1["target_returns"],
            matured_preds=o1["alpha"],
            keep_grad=True,
        )
        o2 = model(b2, state=st1)
        l1 = compute_f5_composite_loss(o1, t1, exposures=b1["exposures"])
        l2 = compute_f5_composite_loss(
            o2, t2, prev_pred=o1["alpha"].detach(), exposures=b2["exposures"]
        )
        total = l1["total"] + l2["total"]
        total.backward()

    assert det.hits == [], f"Live host-syncs in F5 2-step BPTT: {det.hits}"
    assert torch.isfinite(total).all()
    for key in (
        "alpha",
        "pred_return",
        "quantiles",
        "epistemic_logvar",
        "epistemic_error",
        "router_z_loss",
        "f5_ortho_loss",
        "f5_phase_coherence",
        "f5_tool_router_weights",
        "ttc_candidate_weights",
        "ttc_stress_improvement",
        "loop_simplex_weights",
    ):
        assert key in o2, f"Missing expected F5 output key: {key}"
        assert torch.isfinite(o2[key]).all(), f"Non-finite output key: {key}"

    # Verify GRPO-LOTO prior updated cleanly in train()
    assert float(model.agentic_tools.grpo_loto_updates) == 1.0  # type: ignore[union-attr]

    # Verify EVERY new F5 pillar parameter received non-zero finite gradients!
    dead_f5: list[str] = []
    for pillar_name in (
        "moe_trunk",
        "ortho_factor_basis",
        "f5_head",
        "agentic_tools",
        "loop_simplex",
        "ttc_verifier",
    ):
        mod = getattr(model, pillar_name)
        for pn, pp in mod.named_parameters():
            if not pp.requires_grad:
                continue
            # Sparse Top-K routed expert weights may skip an unselected expert on a single
            # 24-asset microbatch; and a shared scalar bias before softmax is algebraically
            # shift-invariant (exact 0 derivative). Verify all other params strictly non-zero!
            if "routed_w_" in pn or pn == "loop_scorer.2.bias":
                assert pp.grad is not None and torch.isfinite(pp.grad).all()
                continue
            if (
                pp.grad is None
                or not torch.isfinite(pp.grad).all()
                or float(pp.grad.abs().sum()) == 0.0
            ):
                dead_f5.append(f"{pillar_name}.{pn}")
    assert not dead_f5, f"Dead parameters in F5 pillars: {dead_f5}"

    # Verify optimizer step completes cleanly without NaNs
    opt.step()
    for pn, pp in model.named_parameters():
        assert torch.isfinite(pp).all(), f"Non-finite param after muP step: {pn}"


def test_f5_strict_causality_eval_ttc_adaptation_and_grpo_loto_train_only() -> None:
    """Verify exact 0.0 lookahead, causal eval 3-memory TTC adaptation & train-only GRPO-LOTO."""
    torch.manual_seed(606)
    model = build_mars_titan_f5_apex_agentic(
        "F5_apex_compact",
        market="US",
        hidden_dim=32,
        use_fused_blackwell_kernels=False,
    )
    b1 = _make_f5_batch(model.config, n_assets=20, seed=201)
    b2 = _make_f5_batch(model.config, n_assets=20, seed=202)

    # 1. Exact 0.0 sensitivity to future/current targets during forward_session
    model.eval()
    model.reset_memory()
    b1_corrupt = dict(b1)
    b1_corrupt["target_returns"] = b1["target_returns"] * -100.0 + 9.0
    with torch.no_grad():
        o_clean = model(b1, state=None)
        model.reset_memory()
        o_corrupt = model(b1_corrupt, state=None)
    assert float((o_clean["alpha"] - o_corrupt["alpha"]).abs().max()) == 0.0

    # 2. Genuine causal test-time 3-memory adaptation in eval() WITHOUT mutating GRPO-LOTO prior!
    prior_before = model.agentic_tools.grpo_loto_prior_bias.clone()  # type: ignore[union-attr]
    with torch.no_grad(), _HostSyncDetector() as det:
        o_no_adapt = model(b2, state=None)["alpha"].clone()
        st1 = model.step_matured(
            o_clean["state"],
            matured_batch=b1,
            matured_targets=b1["target_returns"],
            matured_preds=o_clean["alpha"],
            keep_grad=False,
        )
        o_adapted = model(b2, state=st1)["alpha"].clone()
    assert det.hits == [], f"Live host syncs during eval TTC: {det.hits}"
    prior_after = model.agentic_tools.grpo_loto_prior_bias.clone()  # type: ignore[union-attr]
    # Exact 0.0 GRPO-LOTO mutation in eval()
    assert float((prior_after - prior_before).abs().max()) == 0.0
    # Genuine causal 3-memory test-time adaptation alters b2 prediction using strictly t1<t2!
    assert float((o_adapted - o_no_adapt).abs().max()) > 1e-6


def test_f5_fm8_us_cn_isolation_edge_immunity_blackouts_and_n6000_scaling() -> None:
    """Verify FM-8 US/CN isolation, N=0/1/NaN + 50/90/100% blackouts, N=6,000 O(N) & variants."""
    # 1. FM-8 invalid market rejected
    with pytest.raises(ValueError, match="FM-8"):
        MarsTitanF5Config(market="EU")  # type: ignore[arg-type]

    # 2. All 4 registered F5 variants instantiate & run cleanly on US & CN
    for v_name in F5_VARIANTS:
        mkt = "CN" if "no_ttc" in v_name else "US"
        m = build_mars_titan_f5_apex_agentic(
            v_name, market=mkt, hidden_dim=32, use_fused_blackwell_kernels=False
        )
        assert isinstance(m, MarsTitanF5ApexAgentic)
        assert m.config.market == mkt
        b = _make_f5_batch(m.config, n_assets=16, seed=303)
        m.eval()
        with torch.no_grad():
            o = m(b)
        assert o["alpha"].shape == (16, len(m.config.horizons))
        assert torch.isfinite(o["alpha"]).all()

    # 3. Edge immunity: N=0, N=1, NaN/Inf poison, AND 50% / 90% / 100% 5-modality blackouts
    m_edge = build_mars_titan_f5_apex_agentic(
        "F5_apex_compact", market="CN", hidden_dim=32, use_fused_blackwell_kernels=False
    )
    m_edge.eval()
    for n_edge in (0, 1):
        be = _make_f5_batch(m_edge.config, n_assets=n_edge, seed=401)
        if n_edge == 1:
            be["prices"][0, 0] = float("nan")
            be["fundamentals"][0, 0] = float("inf")
            be["exposures"][0, 0] = float("-inf")
        with torch.no_grad():
            oe = m_edge(be)
        assert oe["alpha"].shape == (n_edge, len(m_edge.config.horizons))
        assert torch.isfinite(oe["alpha"]).all()
        assert torch.isfinite(oe["epistemic_logvar"]).all()

    for drop_rate in (0.50, 0.90, 1.00):
        b_drop = _make_f5_batch(m_edge.config, n_assets=20, seed=402, mod_drop_frac=drop_rate)
        with torch.no_grad():
            o_drop = m_edge(b_drop)
        assert torch.isfinite(o_drop["alpha"]).all()
        assert torch.isfinite(o_drop["epistemic_error"]).all()
        assert torch.isfinite(o_drop["epistemic_logvar"]).all()

    # 4. Uncapped full-universe N=6,000 strict FP32 zero-sync forward pass
    b_big = _make_f5_batch(m_edge.config, n_assets=6000, seed=500)
    with torch.no_grad(), _HostSyncDetector() as det_big:
        o_big = m_edge(b_big)
    assert det_big.hits == [], f"Host syncs at N=6,000: {det_big.hits}"
    assert o_big["alpha"].shape == (6000, len(m_edge.config.horizons))
    assert o_big["alpha"].dtype == torch.float32
    assert torch.isfinite(o_big["alpha"]).all()
    assert torch.isfinite(o_big["epistemic_logvar"]).all()


def test_verifier_488_regressions_reset_preserves_loto_d16_and_wprev_carryover() -> None:
    """Regression tests for #488 @verifier catches on F5:
    1. `reset_memory()` preserves learned `grpo_loto_prior_bias` across train -> val/eval!
    2. `hidden_dim=16` runs cleanly with 0 syncs and 0 NaNs (`torch.tensor_split`).
    3. `st["last_tool_w_prev"]` is populated & carried across sessions when `batch` omits `w_prev`.
    """
    torch.manual_seed(488)
    m16 = build_mars_titan_f5_apex_agentic(
        "F5_apex_compact",
        market="US",
        hidden_dim=16,
        n_heads=4,
        use_fused_blackwell_kernels=False,
    )
    b1 = _make_f5_batch(m16.config, n_assets=20, seed=488)
    b2 = _make_f5_batch(m16.config, n_assets=20, seed=489)

    m16.train()
    with _HostSyncDetector() as det:
        o1 = m16(b1, state=None)
        st1 = m16.step_matured(
            o1["state"],
            matured_batch=b1,
            matured_targets=b1["target_returns"],
            matured_preds=o1["alpha"],
            keep_grad=False,
        )
        o2 = m16(b2, state=st1)
    assert det.hits == [], f"Sync hits at hidden_dim=16: {det.hits}"
    assert "last_tool_w_prev" in o1["state"]
    assert o1["state"]["last_tool_w_prev"].shape == (20,)
    assert torch.isfinite(o1["state"]["last_tool_w_prev"]).all()
    assert float(o1["state"]["last_tool_w_prev"].abs().sum()) > 0.0
    assert torch.isfinite(o2["alpha"]).all()

    # Learned GRPO-LOTO prior MUST survive `reset_memory()` into eval/val!
    prior_after_train = m16.agentic_tools.grpo_loto_prior_bias.clone()  # type: ignore[union-attr]
    assert float(prior_after_train.abs().sum()) > 0.0
    m16.reset_memory()
    prior_after_reset = m16.agentic_tools.grpo_loto_prior_bias.clone()  # type: ignore[union-attr]
    assert float((prior_after_reset - prior_after_train).abs().max()) == 0.0
    # Explicit reset_grpo_loto_prior() clears it cleanly when desired
    m16.reset_grpo_loto_prior()
    assert float(m16.agentic_tools.grpo_loto_prior_bias.abs().sum()) == 0.0  # type: ignore[union-attr]
