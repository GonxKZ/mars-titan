"""Adversarial verification suite for Wave-6B Sandbox, 6-Tool Suite & Frontier RL."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
import torch
from torch.autograd import gradcheck
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs import wave6_rl_innovations_sota as w6rl
from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.rl_frontier_sota import (
    PRE_2024_DAY_LIMIT,
    MarketTrajectoryTensorPack,
    RLAuditConfig,
    SafeProjectorConfig,
    build_synthetic_regime_market_pack,
)
from mars_titan.models.mmarrs.wave6_rl_innovations_sota import (
    FAMILY_PROFILES,
    NUM_SCENARIOS,
    TOOL_ASSET_DIM,
    TOOL_GLOBAL_DIM,
    AdversarialRegimeCurriculum,
    EpistemicConformalMarginTool,
    EpistemicConformalRLMetaRouter,
    FactorDispersionRMTTool,
    LiquidityACShortfallTool,
    MarketAnalysisToolSuite,
    MetaRouterConfig,
    ModalityDivergenceAuditorTool,
    OrthogonalGradientProjector,
    PerFamilyMicrostructureRLAdapter,
    PreTradeCounterfactualStressTool,
    RectifiedFlowPolicyConfig,
    RectifiedFlowSafePolicy,
    SandboxStressConfig,
    VectorizedMarketSandboxEnv,
    compute_extended_observability_tensors,
    run_sandbox_rollout,
)


class _HostSyncDetector(TorchDispatchMode):
    """Live TorchDispatchMode detector for host-device sync ops."""

    _FORBIDDEN_OPS = (
        "aten._local_scalar_dense",
        "aten.nonzero",
        "aten._to_copy",
    )

    def __init__(self) -> None:
        super().__init__()
        self.sync_ops: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = str(func)
        if any(tok in name for tok in ("_local_scalar_dense", "aten.nonzero")):
            self.sync_ops.append(name)
        return func(*args, **kwargs)


def _assert_all_params_have_nonzero_grad(module: torch.nn.Module, prefix: str = "") -> None:
    dead: list[str] = []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all() or float(p.grad.abs().sum()) == 0.0:
            dead.append(f"{prefix}{name}")
    assert not dead, f"Dead or non-finite parameter gradients detected: {dead}"


def test_static_zero_host_syncs_and_zero_ast_torch_tensor() -> None:
    """Verify audit_zero_host_syncs == 0 AND 0 AST torch.tensor() calls in module."""
    src_path = Path(inspect.getfile(w6rl))
    findings = audit_zero_host_syncs(src_path)
    assert findings["total_findings"] == 0, f"Host-sync findings detected: {findings}"

    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    torch_tensor_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr == "tensor"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                torch_tensor_calls.append(node.lineno)
    assert len(torch_tensor_calls) == 0, f"Forbidden torch.tensor() lines: {torch_tensor_calls}"


def test_fp64_gradcheck_tools_and_rectified_flow() -> None:
    """Exact FP64 analytical vs numerical gradcheck on differentiable tools & flow policy."""
    torch.manual_seed(7)
    bsz, n_assets, k_dim = 2, 6, 3
    mask = torch.ones((bsz, n_assets), dtype=torch.float64)

    # T1: FactorDispersionRMTTool
    t1 = FactorDispersionRMTTool().double()
    x_fac = torch.randn((bsz, n_assets, k_dim), dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda x: t1(x, mask)["global_vec"].sum() + t1(x, mask)["asset_vec"].sum(),
        (x_fac,),
        eps=1e-6,
        atol=1e-4,
    )

    # T2: LiquidityACShortfallTool
    t2 = LiquidityACShortfallTool(market="US").double()
    wc = (torch.randn((bsz, n_assets), dtype=torch.float64) * 0.04).requires_grad_(True)
    wp = torch.randn((bsz, n_assets), dtype=torch.float64) * 0.02
    vol = torch.full((bsz, n_assets), 0.02, dtype=torch.float64)
    adv = torch.full((bsz, n_assets), 2e7, dtype=torch.float64)
    assert gradcheck(
        lambda w: t2(w, wp, vol, adv, mask)["expected_shortfall_bps"].sum(),
        (wc,),
        eps=1e-6,
        atol=1e-4,
    )

    # T4: ModalityDivergenceAuditorTool
    t4 = ModalityDivergenceAuditorTool().double()
    mod_s = torch.randn((bsz, n_assets, 5), dtype=torch.float64, requires_grad=True)
    mod_m = torch.ones((bsz, n_assets, 5), dtype=torch.float64)
    assert gradcheck(
        lambda ms: t4(ms, mod_m, mask)["global_vec"].sum() + t4(ms, mod_m, mask)["asset_vec"].sum(),
        (mod_s,),
        eps=1e-6,
        atol=1e-4,
    )

    # T5: EpistemicConformalMarginTool
    t5 = EpistemicConformalMarginTool().double()
    unc = torch.full((bsz, n_assets), 0.5, dtype=torch.float64)
    fs = torch.randn((bsz, n_assets, 4), dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda f: t5(f, unc, mask)["global_vec"].sum(),
        (fs,),
        eps=1e-6,
        atol=1e-4,
    )

    # T6: PreTradeCounterfactualStressTool
    t6 = PreTradeCounterfactualStressTool().double()
    alpha = torch.randn((bsz, n_assets), dtype=torch.float64)
    wc6 = (torch.randn((bsz, n_assets), dtype=torch.float64) * 0.03 + 0.01).requires_grad_(True)
    assert gradcheck(
        lambda w: t6(w, wp, alpha, vol, adv, mask)["worst_case_pnl"].sum(),
        (wc6,),
        eps=1e-6,
        atol=1e-4,
    )

    # RectifiedFlowSafePolicy ODE trajectory gradcheck
    rf = RectifiedFlowSafePolicy(
        RectifiedFlowPolicyConfig(
            state_dim=6, action_dim=5, tool_global_dim=4, hidden_dim=8, num_flow_steps=2
        )
    ).double()
    s_in = torch.randn((2, 6), dtype=torch.float64, requires_grad=True)
    tg_in = torch.randn((2, 4), dtype=torch.float64, requires_grad=True)
    assert gradcheck(
        lambda s, tg: rf.sample_action(s, tg, deterministic=True).sum(),
        (s_in, tg_in),
        eps=1e-6,
        atol=1e-4,
    )


def test_pre2024_seal_fm8_isolation_and_exact_zero_lookahead() -> None:
    """Verify <2024 seal, FM-8 US/CN isolation, CN 10bps stamp tax, and exact 0.0 lookahead."""
    pack_us = build_synthetic_regime_market_pack(t_steps=40, n_assets=24, n_families=4, market="US")
    pack_cn = build_synthetic_regime_market_pack(t_steps=40, n_assets=24, n_families=4, market="CN")

    # 1. Sealed 2024+ day rejection
    bad_days = pack_us.day_int.clone()
    bad_days[-1] = PRE_2024_DAY_LIMIT
    with pytest.raises(ValueError, match="2024"):
        MarketTrajectoryTensorPack(
            family_scores=pack_us.family_scores,
            realized_returns=pack_us.realized_returns,
            realized_vol=pack_us.realized_vol,
            adv_usd=pack_us.adv_usd,
            asset_mask=pack_us.asset_mask,
            asset_uncertainty=pack_us.asset_uncertainty,
            regime_features=pack_us.regime_features,
            day_int=bad_days,
            market="US",
        )

    # 2. FM-8 cross-market mismatch rejection
    with pytest.raises(ValueError, match="FM-8"):
        VectorizedMarketSandboxEnv(pack_cn, SandboxStressConfig(market="US"))

    # 3. Exact CN 10bps stamp tax only on CN, exact 0.0 on US
    env_us = VectorizedMarketSandboxEnv(pack_us, SandboxStressConfig(market="US", episode_len=10))
    env_cn = VectorizedMarketSandboxEnv(pack_cn, SandboxStressConfig(market="CN", episode_len=10))
    starts = torch.zeros(2, dtype=torch.long)
    norm_sc = torch.zeros(2, dtype=torch.long)
    env_us.reset(batch_size=2, start_indices=starts, scenario_ids=norm_sc, use_curriculum=False)
    env_cn.reset(batch_size=2, start_indices=starts, scenario_ids=norm_sc, use_curriculum=False)

    w_pos = torch.randn((2, 24)) * 0.05
    _, _, _, info_us1 = env_us.step_weights(w_pos)
    _, _, _, info_cn1 = env_cn.step_weights(w_pos)
    # Flip sign to trigger heavy selling -> CN stamp tax must be strictly > 0, US == 0.0
    _, _, _, info_us2 = env_us.step_weights(-w_pos)
    _, _, _, info_cn2 = env_cn.step_weights(-w_pos)
    assert float(info_us1["c_stamp"].abs().max()) == 0.0
    assert float(info_us2["c_stamp"].abs().max()) == 0.0
    assert float(info_cn2["c_stamp"].min()) > 0.0

    # 4. Exact 0.0 future-perturbation causality check!
    pack_pert = MarketTrajectoryTensorPack(
        family_scores=pack_us.family_scores.clone(),
        realized_returns=pack_us.realized_returns.clone(),
        realized_vol=pack_us.realized_vol.clone(),
        adv_usd=pack_us.adv_usd.clone(),
        asset_mask=pack_us.asset_mask.clone(),
        asset_uncertainty=pack_us.asset_uncertainty.clone(),
        regime_features=pack_us.regime_features.clone(),
        day_int=pack_us.day_int.clone(),
        market="US",
    )
    t_cut = 5
    # Heavily corrupt realized_returns[t_cut:] AND all observables strictly > t_cut
    pack_pert.realized_returns[t_cut:] = 0.14
    pack_pert.family_scores[t_cut + 1 :] = -9.0
    pack_pert.realized_vol[t_cut + 1 :] = 0.11
    pack_pert.adv_usd[t_cut + 1 :] = 1e5
    pack_pert.regime_features[t_cut + 1 :] = 7.5

    env_a = VectorizedMarketSandboxEnv(pack_us, SandboxStressConfig(market="US", episode_len=12))
    env_b = VectorizedMarketSandboxEnv(pack_pert, SandboxStressConfig(market="US", episode_len=12))
    router = EpistemicConformalRLMetaRouter(
        MetaRouterConfig(state_dim=env_a.state_dim, n_families=4, regime_dim=env_a.regime_dim)
    )
    st = torch.full((2,), t_cut, dtype=torch.long)
    obs_a = env_a.reset(batch_size=2, start_indices=st, scenario_ids=norm_sc, use_curriculum=False)
    obs_b = env_b.reset(batch_size=2, start_indices=st, scenario_ids=norm_sc, use_curriculum=False)

    out_a = router(obs_a, deterministic=True)
    out_b = router(obs_b, deterministic=True)
    assert float((obs_a["state_vec"] - obs_b["state_vec"]).abs().max()) == 0.0
    assert float((out_a["weights"] - out_b["weights"]).detach().abs().max()) == 0.0


def test_all_7_stress_regimes_blackout_immunity_and_curriculum_adaptation() -> None:
    """Verify all 7 stress regimes (incl. 50/90/100% blackout) have 0.0000 violations & 0 NaNs."""
    pack = build_synthetic_regime_market_pack(t_steps=45, n_assets=32, n_families=4, market="CN")
    curr = AdversarialRegimeCurriculum()
    env = VectorizedMarketSandboxEnv(
        pack, SandboxStressConfig(market="CN", episode_len=8), curriculum=curr
    )
    router = EpistemicConformalRLMetaRouter(
        MetaRouterConfig(
            state_dim=env.state_dim, n_families=4, regime_dim=env.regime_dim, market="CN"
        )
    )

    sc_all = torch.arange(NUM_SCENARIOS, dtype=torch.long)
    starts = torch.full((NUM_SCENARIOS,), 4, dtype=torch.long)
    obs = env.reset(
        batch_size=NUM_SCENARIOS,
        start_indices=starts,
        scenario_ids=sc_all,
        use_curriculum=False,
    )
    with _HostSyncDetector() as det:
        for _ in range(6):
            out = router(obs, deterministic=True)
            obs, reward, _, info = env.step_weights(
                out["weights"], epistemic_uncertainty=out["epistemic_uncertainty"]
            )
    assert len(det.sync_ops) == 0, (
        f"Live host syncs detected during 7-regime stress: {det.sync_ops}"
    )
    assert torch.isfinite(out["weights"]).all()
    assert torch.isfinite(reward).all()
    assert float(info["constraint_violation"].max()) <= 1e-4
    assert float(info["any_violation_rate"]) == 0.0

    # Explicit 50%, 90%, 100% modality blackout check in T4
    for rate in (0.50, 0.90, 1.00):
        obs_bl = env.reset(
            batch_size=2,
            start_indices=torch.full((2,), 3, dtype=torch.long),
            scenario_ids=torch.full((2,), 6, dtype=torch.long),
            blackout_rate=torch.full((2,), rate),
            use_curriculum=False,
        )
        t4_out = router.tool_suite.t4_modality(
            obs_bl["mod_scores"], obs_bl["mod_mask"], obs_bl["asset_mask"], obs_bl["mod_age"]
        )
        assert torch.isfinite(t4_out["global_vec"]).all()
        assert torch.isfinite(t4_out["asset_vec"]).all()
        if rate == 1.00:
            assert float(t4_out["active_mod_frac"].max()) == 0.0
            assert float(t4_out["cross_mod_divergence"].max()) == 0.0

    # Curriculum shifts mass toward highest-pain regime (scenario 3 = flash_crash)
    p_before = float(curr.scenario_probs[3])
    for _ in range(5):
        pain_dd = torch.zeros(NUM_SCENARIOS)
        pain_cvar = torch.zeros(NUM_SCENARIOS)
        pain_dd[3] = 0.65
        pain_cvar[3] = 0.12
        curr.update_from_episode(sc_all, pain_dd, pain_cvar)
    p_after = float(curr.scenario_probs[3])
    assert p_after > p_before + 0.05


def test_cal_only_conformal_calibration_and_t6_stress_discrimination() -> None:
    """Verify T5 split conformal coverage on held-out data & T6 stress ranking."""
    torch.manual_seed(123)
    t5 = EpistemicConformalMarginTool()
    n_cal, n_eval = 500, 500
    cal_std = 0.5 + torch.rand(n_cal)
    cal_res = (torch.randn(n_cal) * cal_std).abs()
    t5.calibrate_from_cal_scores(cal_res, cal_std, alpha_primary=0.10, alpha_secondary=0.20)
    assert float(t5.is_calibrated) == 1.0

    eval_std = 0.5 + torch.rand(n_eval)
    y_pred = torch.randn(n_eval)
    y_true = y_pred + torch.randn(n_eval) * eval_std
    metrics = t5.evaluate_conformal_metrics(y_true, y_pred, eval_std)
    assert 0.84 <= float(metrics["coverage_90"]) <= 0.96
    assert 0.73 <= float(metrics["coverage_80"]) <= 0.88
    assert float(metrics["sharpness_90"]) > float(metrics["sharpness_80"]) > 0.0

    # Monotonic abstention increase when family disagreement explodes
    mask = torch.ones((2, 16))
    unc = torch.full((2, 16), 0.3)
    base = torch.randn((2, 16, 1))
    calm_scores = base.expand(2, 16, 4) + 0.05 * torch.randn((2, 16, 4))
    wild_scores = base.expand(2, 16, 4) + 3.50 * torch.randn((2, 16, 4))
    out_calm = t5(calm_scores, unc, mask)
    out_wild = t5(wild_scores, unc, mask)
    assert float(out_wild["conformal_abstain_score"].mean()) > float(
        out_calm["conformal_abstain_score"].mean()
    )

    # T6 discriminates concentrated fragile portfolio from diversified liquid portfolio
    t6 = PreTradeCounterfactualStressTool()
    w_div = torch.full((1, 20), 0.05)
    w_div[:, 10:] = -0.05
    w_conc = torch.zeros((1, 20))
    w_conc[:, 0] = 0.50
    w_conc[:, 1] = -0.50
    w_prev = torch.zeros((1, 20))
    alpha = torch.sign(w_div)
    vol = torch.full((1, 20), 0.03)
    adv = torch.full((1, 20), 1e7)
    m20 = torch.ones((1, 20))
    res_div = t6(w_div, w_prev, alpha, vol, adv, m20)
    res_conc = t6(w_conc, w_prev, alpha, vol, adv, m20)
    assert float(res_conc["worst_case_pnl"]) < float(res_div["worst_case_pnl"])
    assert float(res_conc["expected_stress_cvar"]) > float(res_div["expected_stress_cvar"])


def test_rectified_flow_ogp_family_adapters_and_zero_dead_params() -> None:
    """Verify Rectified Flow learning, OGP exact orthogonality, F2 throttling & 0 dead params."""
    torch.manual_seed(42)
    pack = build_synthetic_regime_market_pack(t_steps=40, n_assets=24, n_families=4, market="US")
    env = VectorizedMarketSandboxEnv(pack, SandboxStressConfig(market="US", episode_len=12))
    obs = env.reset(
        batch_size=4,
        start_indices=torch.arange(4, dtype=torch.long),
        scenario_ids=torch.zeros(4, dtype=torch.long),
        use_curriculum=False,
    )
    router = EpistemicConformalRLMetaRouter(
        MetaRouterConfig(
            state_dim=env.state_dim,
            n_families=4,
            regime_dim=env.regime_dim,
            family_names=("F1_titans", "F2_holographic", "F3_mor_loom", "F4_cognitive"),
            hidden_dim=32,
        )
    )

    # 1. Verify all 6 PerFamilyMicrostructureRLAdapter profiles + F2 lower initial trade_rate
    tools = router.tool_suite(
        family_scores=obs["z_fam"],
        w_cand=obs["w_prev"],
        w_prev=obs["w_prev"],
        vol=obs["vol"],
        adv_usd=obs["adv_usd"],
        asset_mask=obs["asset_mask"],
        asset_uncertainty=obs["asset_uncertainty"],
        regime_features=obs["regime_features"],
    )
    trade_rates: dict[str, float] = {}
    for fname in FAMILY_PROFILES:
        ad = PerFamilyMicrostructureRLAdapter(fname, hidden_dim=32)
        ad_out = ad(
            family_score=obs["z_fam"][:, :, 0],
            w_prev=obs["w_prev"],
            vol=obs["vol"],
            adv_usd=obs["adv_usd"],
            asset_mask=obs["asset_mask"],
            asset_uncertainty=obs["asset_uncertainty"],
            tool_global_vec=tools["tool_global_vec"],
            tool_asset_vec=tools["tool_asset_vec"],
        )
        trade_rates[fname] = float(ad_out["controls"][:, 1].detach().mean())
        loss_ad = ad_out["weights"].square().sum() + ad_out["controls"].sum()
        loss_ad.backward()
        _assert_all_params_have_nonzero_grad(ad, prefix=f"{fname}.")
    assert trade_rates["F2_holographic"] < trade_rates["F1_titans"]

    # 2. Verify zero dead params on full EpistemicConformalRLMetaRouter forward + flow loss
    router.zero_grad()
    out = router(obs, deterministic=True)
    x1_tgt = out["prior_action"] + 0.35 * torch.randn_like(out["prior_action"])
    fm = router.flow_policy.compute_flow_matching_loss(
        obs["state_vec"],
        out["tools_pre"]["tool_global_vec"],
        out["prior_action"],
        x1_tgt,
        advantage_weights=torch.ones(4) + 0.5 * torch.rand(4),
    )
    # Combined differentiable loss touching router gates, adapters, and rectified flow
    total_loss = (
        fm["flow_loss"]
        + (out["weights"] * obs["z_fam"].mean(dim=-1)).sum(dim=-1).mean()
        + out["abstain_scale"].square().mean()
    )
    total_loss.backward()
    _assert_all_params_have_nonzero_grad(router, prefix="router.")

    # 3. Verify Rectified Flow matching loss decreases cleanly over 12 Adam steps
    opt = torch.optim.Adam(router.flow_policy.parameters(), lr=5e-3)
    x0_fix = out["prior_action"].detach()
    x1_fix = x1_tgt.detach()
    s_fix = obs["state_vec"].detach()
    tg_fix = out["tools_pre"]["tool_global_vec"].detach()
    g_tr = torch.Generator().manual_seed(99)
    init_loss = float(
        router.flow_policy.compute_flow_matching_loss(
            s_fix, tg_fix, x0_fix, x1_fix, generator=torch.Generator().manual_seed(99)
        )["flow_loss"].detach()
    )
    for _ in range(25):
        opt.zero_grad()
        fl = router.flow_policy.compute_flow_matching_loss(
            s_fix, tg_fix, x0_fix, x1_fix, generator=g_tr
        )["flow_loss"]
        fl.backward()
        opt.step()
    final_loss = float(
        router.flow_policy.compute_flow_matching_loss(
            s_fix, tg_fix, x0_fix, x1_fix, generator=torch.Generator().manual_seed(99)
        )["flow_loss"].detach()
    )
    assert final_loss < init_loss * 0.45

    # 4. Verify OGP (OrthogonalGradientProjector) exact orthogonality (< 1e-5) with 0 syncs
    ogp = OrthogonalGradientProjector(max_rank=4)
    params = list(router.flow_policy.parameters())
    for k in range(3):
        router.flow_policy.zero_grad()
        g_k = torch.Generator().manual_seed(200 + k)
        tgt_k = x0_fix + torch.randn(x0_fix.shape, generator=g_k)
        router.flow_policy.compute_flow_matching_loss(s_fix, tg_fix, x0_fix, tgt_k, generator=g_k)[
            "flow_loss"
        ].backward()
        ogp.record_regime_gradient(params)
    assert ogp.active_rank == 3

    # New regime gradient that overlaps strongly with past crisis gradient
    router.flow_policy.zero_grad()
    tgt_new = x0_fix + torch.randn(x0_fix.shape, generator=torch.Generator().manual_seed(200))
    router.flow_policy.compute_flow_matching_loss(
        s_fix, tg_fix, x0_fix, tgt_new, generator=torch.Generator().manual_seed(200)
    )["flow_loss"].backward()
    with _HostSyncDetector() as det:
        stats = ogp.project_gradients_(params, proj_strength=1.0)
        res_post = ogp.orthogonality_residual(params)
    assert len(det.sync_ops) == 0, f"Host syncs in OGP: {det.sync_ops}"
    assert float(stats["pre_orth_residual"]) > 0.3
    assert float(stats["post_orth_residual"]) < 1e-5
    assert float(res_post) < 1e-5


def test_end_to_end_sandbox_rollout_audit_no_reward_hacking_and_observability() -> None:
    """Verify full rollout passes RLVerificationAuditor (0 reward hacking) + #482 telemetry."""
    for market in ("US", "CN"):
        pack = build_synthetic_regime_market_pack(
            t_steps=70, n_assets=32, n_families=4, market=market, seed=11
        )
        env = VectorizedMarketSandboxEnv(pack, SandboxStressConfig(market=market, episode_len=36))
        router = EpistemicConformalRLMetaRouter(
            MetaRouterConfig(
                state_dim=env.state_dim,
                n_families=4,
                regime_dim=env.regime_dim,
                market=market,
                hidden_dim=64,
            )
        )
        # Calibrate T5 strictly on cal-like scores
        router.calibrate_conformal(
            torch.randn(200).abs() * 0.5, torch.full((200,), 0.5), alpha_primary=0.10
        )
        res = run_sandbox_rollout(
            env,
            router,
            batch_size=3,
            start_indices=torch.arange(3, dtype=torch.long) * 4,
            scenario_ids=torch.zeros(3, dtype=torch.long),
            use_curriculum=False,
            deterministic=True,
            update_curriculum=True,
            run_audit=True,
            audit_cfg=RLAuditConfig(),
        )
        audit = res["audit"]
        assert audit is not None
        assert audit["passed_all_gates"] is True, f"Audit failed for {market}: {audit['flags']}"
        assert float(res["constraint_violations_batch"].max()) <= 1e-4

        ext = res["extended_metrics"]
        expected_keys = (
            "sharpe_1x",
            "sharpe_2x",
            "sharpe_3x",
            "sortino_exact_t",
            "calmar",
            "max_dd",
            "max_dd_duration",
            "ulcer_index",
            "var_95",
            "cvar_95",
            "var_99",
            "cvar_99",
            "omega_ratio",
            "tail_ratio_p95_p05",
            "mean_turnover",
            "mean_hhi",
            "eff_n",
            "mean_ac_shortfall_bps",
            "max_constraint_violation",
        )
        for k in expected_keys:
            assert k in ext, f"Missing observability metric {k}"
            assert torch.isfinite(ext[k]).all(), f"Non-finite metric {k}: {ext[k]}"
        assert float(ext["eff_n"]) >= 1.0
        assert float(ext["cvar_99"]) >= float(ext["cvar_95"]) - 1e-6


def test_uncapped_n6000_on_scaling_and_edge_immunity_n0_n1_nan() -> None:
    """Verify O(N) scaling at N=6,000 in strict FP32 (0 syncs) + N=0/1/NaN immunity."""
    torch.manual_seed(17)
    bsz, n_big, nf = 1, 6000, 4
    suite = MarketAnalysisToolSuite(market="US", regime_dim=6)
    adapter = PerFamilyMicrostructureRLAdapter("F2_holographic", hidden_dim=32)
    router = EpistemicConformalRLMetaRouter(
        MetaRouterConfig(
            state_dim=30,
            n_families=nf,
            regime_dim=6,
            hidden_dim=32,
            use_per_family_adapters=True,
            projector=SafeProjectorConfig(),
        )
    )
    obs_big = dict(
        state_vec=torch.randn((bsz, 30)),
        z_fam=torch.randn((bsz, n_big, nf)),
        vol=torch.full((bsz, n_big), 0.02),
        adv_usd=torch.full((bsz, n_big), 2e7),
        asset_mask=torch.ones((bsz, n_big)),
        asset_uncertainty=torch.full((bsz, n_big), 0.4),
        regime_features=torch.randn((bsz, 6)),
        w_prev=torch.zeros((bsz, n_big)),
        dd_velocity=torch.zeros(bsz),
        mod_scores=torch.randn((bsz, n_big, 5)),
        mod_mask=torch.ones((bsz, n_big, 5)),
        mod_age=torch.zeros((bsz, n_big, 5)),
    )
    with _HostSyncDetector() as det:
        out_big = router(obs_big, deterministic=True)
        viol_big = router.projector.measure_violations(
            out_big["weights"],
            w_prev=obs_big["w_prev"],
            asset_mask=obs_big["asset_mask"],
            adv_usd=obs_big["adv_usd"],
            epistemic_uncertainty=out_big["epistemic_uncertainty"],
        )
        ad_big = adapter(
            family_score=obs_big["z_fam"][:, :, 0],
            w_prev=obs_big["w_prev"],
            vol=obs_big["vol"],
            adv_usd=obs_big["adv_usd"],
            asset_mask=obs_big["asset_mask"],
            asset_uncertainty=obs_big["asset_uncertainty"],
            tool_global_vec=out_big["tools_pre"]["tool_global_vec"],
            tool_asset_vec=out_big["tools_pre"]["tool_asset_vec"],
        )
    assert len(det.sync_ops) == 0, f"Host syncs at N=6,000: {det.sync_ops}"
    assert out_big["weights"].shape == (bsz, n_big)
    assert out_big["weights"].dtype == torch.float32
    assert out_big["tools_pre"]["tool_global_vec"].shape == (bsz, TOOL_GLOBAL_DIM)
    assert out_big["tools_pre"]["tool_asset_vec"].shape == (bsz, n_big, TOOL_ASSET_DIM)
    assert torch.isfinite(out_big["weights"]).all()
    assert torch.isfinite(ad_big["weights"]).all()
    assert float(viol_big["row_violation_max"].max()) <= 1e-4

    # Edge immunity: N=0, N=1, and NaN/Inf poisoned inputs
    for n_edge in (0, 1):
        fs = torch.randn((2, n_edge, nf))
        wp = torch.zeros((2, n_edge))
        vol = torch.full((2, n_edge), 0.02)
        adv = torch.full((2, n_edge), 1e7)
        mask = torch.ones((2, n_edge))
        unc = torch.full((2, n_edge), 0.5)
        reg = torch.randn((2, 6))
        if n_edge == 1:
            fs[0, 0, 0] = float("nan")
            vol[0, 0] = float("inf")
            reg[0, 0] = float("nan")
        t_out = suite(
            family_scores=fs,
            w_cand=wp,
            w_prev=wp,
            vol=vol,
            adv_usd=adv,
            asset_mask=mask,
            asset_uncertainty=unc,
            regime_features=reg,
        )
        assert torch.isfinite(t_out["tool_global_vec"]).all()
        assert torch.isfinite(t_out["tool_asset_vec"]).all()
        ad_edge = adapter(
            family_score=fs[:, :, 0] if n_edge > 0 else torch.zeros((2, 0)),
            w_prev=wp,
            vol=vol,
            adv_usd=adv,
            asset_mask=mask,
            asset_uncertainty=unc,
            tool_global_vec=t_out["tool_global_vec"],
            tool_asset_vec=t_out["tool_asset_vec"],
        )
        assert torch.isfinite(ad_edge["weights"]).all()

    # compute_extended_observability_tensors zero-sync check
    fake_trace = dict(
        weights=torch.randn((20, 16)) * 0.03,
        net_returns_1x=torch.randn(20) * 0.01,
        net_returns_2x=torch.randn(20) * 0.01 - 0.0005,
        net_returns_3x=torch.randn(20) * 0.01 - 0.001,
        turnover=torch.rand(20) * 0.3,
        constraint_violations=torch.zeros(20),
    )
    with _HostSyncDetector() as det2:
        obs_m = compute_extended_observability_tensors(fake_trace)
    assert len(det2.sync_ops) == 0, f"Host syncs in extended observability: {det2.sync_ops}"
    assert all(torch.isfinite(v).all() for v in obs_m.values())


def test_verifier_485_regressions_curriculum_zero_sync_and_ogp_ring_buffer() -> None:
    """Regression tests for both #485 @verifier catches on Wave-6B:
    1. AdversarialRegimeCurriculum.update_from_episode has 0 live host syncs (no F.one_hot).
    2. OrthogonalGradientProjector preserves unit basis norms under full ring-buffer overwrite
       with a recurring parallel crisis gradient AND reports 0.0 post_orth_residual for exact
       g in span(U).
    """
    # 1. Zero live host syncs in curriculum update_from_episode
    curr = AdversarialRegimeCurriculum()
    sc = torch.arange(NUM_SCENARIOS, dtype=torch.long)
    dd = torch.linspace(0.05, 0.40, NUM_SCENARIOS)
    cv = torch.linspace(0.01, 0.08, NUM_SCENARIOS)
    with _HostSyncDetector() as det:
        curr.update_from_episode(sc, dd, cv)
    assert len(det.sync_ops) == 0, f"Live host syncs in curriculum update: {det.sync_ops}"

    # 2. OGP ring-buffer overwrite preserves unit norm on slot 0 even on recurring crisis grad!
    ogp = OrthogonalGradientProjector(max_rank=3)
    p = torch.nn.Parameter(torch.zeros(12))
    g_vecs = torch.eye(12)[:3]  # 3 orthogonal unit crisis gradients
    for idx in range(3):
        p.grad = g_vecs[idx].clone()
        ogp.record_regime_gradient([p])
    assert ogp.active_rank == 3
    # Feed recurring crisis gradient identical to evicted slot 0!
    p.grad = g_vecs[0].clone() * 2.5
    ogp.record_regime_gradient([p])
    assert ogp._basis is not None
    col_norms = ogp._basis.norm(dim=0)
    assert torch.allclose(col_norms, torch.ones(3), atol=1e-5), f"Slot erased: {col_norms}"

    # Exact g in span(U) -> g_proj == 0 and post_orth_residual == 0.0 (not 0.999!)
    p.grad = 0.7 * g_vecs[0] - 0.3 * g_vecs[1]
    stats = ogp.project_gradients_([p], proj_strength=1.0)
    assert float(stats["post_orth_residual"]) == 0.0
    assert float(ogp.orthogonality_residual([p])) == 0.0
