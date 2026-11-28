"""Wave-11 CPU FP32 Verification Suite for `CGWM-CFRL v2`, SafeFQL & Entregable-2 RL Baselines.

Hermetic, deterministic, CPU-only (`CUDA_VISIBLE_DEVICES=""`) strict IEEE FP32 tests verifying:
  1. Static AST `audit_zero_host_syncs == 0` on both Wave-8C/11 env and arena modules + fail-closed
     validation on `CausalDROFlowConfig` and `CGWMCFRLv2Config`.
  2. `CausalDROFlowExecutionPolicy` SafeFQL 1-step distillation (`2502.02538` + `2603.15136`):
     - CFM-only behavioral velocity teacher (STRICTLY ZERO iterative ODE BPTT!),
     - Signed Hamilton-Jacobi institutional hazard `ell(x)` (DD cap + CN T+1 lock + ADV stress),
     - One-step policy distillation, dual multiplier update, 0 syncs, 0 Dynamo breaks, `0.00%`
       constraint violations, `gross_floor >= 0.65`, and 100% backward compatibility.
  3. `MonotonicQuantileValueFlowCritic` (`Value Flows`, `2510.07650`, 16 monotonic quantiles):
     - Exact structural monotonicity (`q_0 <= ... <= q_15`) on normal, NaN, and `+/-1e20` inputs,
     - Exact CVaR-95 (`cvar95_return <= mean`), positive finite `sigma_ret`, FP64-gradcheck safe.
  4. Adaptive Multi-Day Action Chunking (`Q-Chunking`, `chunk_horizon=3`, abort `h=3 -> 1`):
     - Calm low-uncertainty execution reuses planned `h=3` chunk actions across steps,
     - Reactive abort shrinks `h=3 -> 1` immediately under CN `T+1` lock shock, halt/limit-down
       shock, or elevated `AFG-WM` epistemic uncertainty,
     - Unbiased variable-horizon `h`-step TD backups (`gamma ** eff_h`) in `_ZeroSyncReplayBuffer`.
  5. Shortcut-Forcing `AFG-WM` (`wm_shortcut_steps=2`, `Dreamer 4`) + `WSRL` warm-start critic
     recalibration (`2412.07762`) verifying stale replay discard, EWC decay, bit-exact frozen
     actor during warmup rollouts, and critic adaptation.
  6. Fair Head-to-Head Verification of `CGWM_CFRL_v2`, `CGWM_CFRL`, `PPO_SafeLagrange`,
     `PPO_Entregable2_Ref`, and `DoubleDQN_Entregable2_Ref` on BOTH US (`dollar_neutral`) and CN
     (`long_only`, HARD T+1, stamp duty, board limits): `0.00%` constraint violations,
     `gross_floor >= 0.65`, `9/9 PASS` anti-reward-hacking audit, `0.0` causality leak, `0` live
     host/cuSOLVER syncs, `0` Dynamo breaks, `100%` live grads, `N=0/1/NaN/1e20` immunity, and
     `O(N)` scaling to `N=6,000`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.dl_holistic_frontier_guards import (
    ForeachCautiousOrthoAdamW,
    ZeroSyncAndCuSolverDispatchGuard,
)
from mars_titan.simulation import institutional_backtest_rl_env_v8_sota as env_mod
from mars_titan.simulation import rl_paradigm_frontier_arena_v8_sota as arena
from mars_titan.simulation.institutional_backtest_rl_env_v8_sota import (
    HARD_GROSS_FLOOR_MIN,
    SCENARIO_NAMES_V8,
    CausalDROFlowConfig,
    CausalDROFlowExecutionPolicy,
    InstitutionalEnvConfig,
    InstitutionalMarketRules,
    InstitutionalMultiRegimeRLEnv,
    build_synthetic_institutional_tape,
)
from mars_titan.simulation.rl_paradigm_frontier_arena_v8_sota import (
    ALL_WAVE11_ARENA_PARADIGMS,
    WAVE11_PARADIGMS,
    ArenaTrainConfig,
    CGWMCFRLv2Agent,
    CGWMCFRLv2Config,
    DoubleDQNEntregable2RefAgent,
    MonotonicQuantileValueFlowCritic,
    PPOEntregable2RefAgent,
    RLArenaAgentConfig,
    _ZeroSyncReplayBuffer,
    build_arena_agent,
    build_causal_oracle_benchmark,
    build_entregable2_discrete_action_table,
    compute_arena_16_metrics,
    compute_continual_regime_retention,
    evaluate_agent_on_env,
    evaluate_ood_10_scenarios,
    run_anti_reward_hacking_9check_audit,
    train_arena_agent,
)


def _make_env(
    market: str, *, t_steps: int = 44, n_assets: int = 20, ep_len: int = 12, seed: int = 42
) -> tuple[InstitutionalMultiRegimeRLEnv, InstitutionalMarketRules]:
    tape = build_synthetic_institutional_tape(
        market=market, t_steps=t_steps, n_assets=n_assets, n_families=5, seed=seed
    )
    rules = (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
        if market == "US"
        else InstitutionalMarketRules.for_cn(
            cn_mode="long_only", gross_floor=0.65, gross_limit=1.0, pos_cap=0.10
        )
    )
    env = InstitutionalMultiRegimeRLEnv(
        tape, InstitutionalEnvConfig(rules=rules, episode_len=ep_len)
    )
    return env, rules


# ---------------------------------------------------------------------------
# 1. Static AST Zero-Host-Sync Audit & Fail-Closed Config Guards
# ---------------------------------------------------------------------------


def test_wave11_static_ast_zero_host_syncs_and_fail_closed_configs() -> None:
    rep_arena = audit_zero_host_syncs(Path(arena.__file__).resolve())
    assert rep_arena["clean"] is True, f"AST host syncs in arena: {rep_arena['findings']}"
    assert rep_arena["total_findings"] == 0
    assert rep_arena["forward_findings"] == 0

    rep_env = audit_zero_host_syncs(Path(env_mod.__file__).resolve())
    assert rep_env["forward_findings"] == 0, f"Forward host syncs in env: {rep_env['findings']}"
    policy_findings = [
        f
        for f in rep_env["findings"]
        if str(f.get("function", "")).startswith("CausalDROFlowExecutionPolicy")
    ]
    assert policy_findings == [], f"Host syncs in CausalDROFlowExecutionPolicy: {policy_findings}"

    assert set(WAVE11_PARADIGMS) == {
        "CGWM_CFRL_v2",
        "PPO_Entregable2_Ref",
        "DoubleDQN_Entregable2_Ref",
    }
    assert set(WAVE11_PARADIGMS).issubset(set(ALL_WAVE11_ARENA_PARADIGMS))

    nan, inf = float("nan"), float("inf")
    for bad_flow in (
        dict(safefql_alpha_distill=nan),
        dict(safefql_lambda_safe_init=-0.1),
        dict(safefql_iql_expectile=1.0),
        dict(safefql_hj_gamma=inf),
        dict(safefql_dd_cap=0.0),
        dict(safefql_t1_lock_cap=True),
    ):
        with pytest.raises(ValueError):
            CausalDROFlowConfig(state_dim=16, asset_feat_dim=12, **bad_flow)

    for bad_v2 in (
        dict(chunk_horizon=0),
        dict(chunk_horizon=True),
        dict(wm_shortcut_steps=0),
        dict(wsrl_warmup_rollouts=-1),
        dict(wsrl_warmup_rollouts=False),
        dict(abort_epi_threshold=nan),
        dict(cvar_weight=1.5),
        dict(wsrl_ewc_decay=inf),
        dict(n_value_quantiles=2),
    ):
        with pytest.raises(ValueError):
            CGWMCFRLv2Config(state_dim=20, asset_feat_dim=18, **bad_v2)


# ---------------------------------------------------------------------------
# 2. SafeFQL One-Step Flow Distillation (ZERO ODE BPTT + HJ Reachability)
# ---------------------------------------------------------------------------


def test_safefql_onestep_zero_ode_bptt_hj_hazard_and_distillation() -> None:
    env, rules = _make_env("CN", t_steps=32, n_assets=20, ep_len=10, seed=101)
    cfg = CausalDROFlowConfig(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        rules=rules,
        hidden_dim=48,
        asset_hidden_dim=24,
        flow_control_dim=12,
        use_safefql_onestep=True,
    )
    policy = CausalDROFlowExecutionPolicy(cfg)

    # 1) Signed institutional HJ hazard ell(x): <= 0 in safe interior, > 0 on breach!
    ell_safe = CausalDROFlowExecutionPolicy.compute_institutional_hj_hazard(
        dd_cur=torch.tensor([0.02, 0.04]),
        t1_lock_ratio=torch.tensor([0.10, 0.30]),
        adv_stress=torch.tensor([0.20, 0.50]),
        dd_cap=0.08,
        t1_lock_cap=0.50,
        adv_stress_cap=1.00,
    )
    assert bool((ell_safe < 0.0).all())
    ell_breach = CausalDROFlowExecutionPolicy.compute_institutional_hj_hazard(
        dd_cur=torch.tensor([0.12, 0.02, 0.01]),
        t1_lock_ratio=torch.tensor([0.10, 0.75, 0.10]),
        adv_stress=torch.tensor([0.10, 0.20, 1.40]),
        dd_cap=0.08,
        t1_lock_cap=0.50,
        adv_stress_cap=1.00,
    )
    assert bool((ell_breach > 0.0).all())
    assert float(ell_breach[0]) == pytest.approx(0.04, abs=1e-6)
    assert float(ell_breach[1]) == pytest.approx(0.25, abs=1e-6)
    assert float(ell_breach[2]) == pytest.approx(0.40, abs=1e-6)

    # 2) ZERO iterative ODE BPTT check: forward() MUST NOT backprop into vel_in/vel_mid/vel_out!
    obs = env.reset(batch_size=4, generator=torch.Generator().manual_seed(7))
    policy.zero_grad(set_to_none=True)
    out = policy(
        obs["state_vec"],
        obs["asset_features"],
        asset_mask=obs["asset_mask"],
        adv_usd=obs["adv_phys"],
        sigma_phys=obs["sigma_phys"],
    )
    (out["flow_controls"].square().sum() + out["target_weights"].square().sum()).backward()
    assert policy.vel_in.weight.grad is None, "Iterative ODE BPTT leaked into velocity teacher!"
    assert policy.vel_out.weight.grad is None, "Iterative ODE BPTT leaked into velocity teacher!"
    assert policy.onestep_actor is not None
    onestep_grads = [p.grad for p in policy.onestep_actor.parameters()]
    assert all(g is not None and float(g.abs().max()) > 0.0 for g in onestep_grads)

    # 3) Pure SafeFQL distillation step under ZeroSyncAndCuSolverDispatchGuard (0 syncs!)
    opt = ForeachCautiousOrthoAdamW(
        policy.parameters(), lr=2e-3, use_orthograd=False, use_cautious=False
    )
    beh_ctrl = out["flow_controls"].detach() + 0.30
    r_net = torch.tensor([0.012, -0.005, 0.008, -0.020])
    hj_h = torch.tensor([-0.04, 0.15, -0.02, 0.30])

    calib_hist: list[torch.Tensor] = []
    tot_hist: list[torch.Tensor] = []
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        for _ in range(12):
            out_s = policy(
                obs["state_vec"],
                obs["asset_features"],
                asset_mask=obs["asset_mask"],
                adv_usd=obs["adv_phys"],
                sigma_phys=obs["sigma_phys"],
            )
            res = policy.compute_safefql_distillation_loss(
                out_s,
                behavior_controls=beh_ctrl,
                realized_net_return=r_net,
                hj_hazard=hj_h,
                next_cond_h=out_s["cond_h"].detach() * 0.95,
                done=torch.zeros(4),
                generator=torch.Generator().manual_seed(17),
            )
            opt.zero_grad(set_to_none=True)
            res["total_loss"].backward()
            opt.step()
            policy.update_dual_multiplier(out_s["dro_cvar_est"], res["hj_excess_mean"])
            calib_hist.append(
                (res["loss_cfm"] + res["loss_qr"] + res["loss_hj_q"] + res["loss_distill"]).detach()
            )
            tot_hist.append(res["total_loss"].detach())

    calib_first = float(calib_hist[0])
    calib_last = float(calib_hist[-1])

    assert guard.clean
    assert all(bool(torch.isfinite(x)) for x in tot_hist)
    assert calib_last < calib_first, (
        f"SafeFQL CFM/critic/distill calibration loss failed to drop: "
        f"{calib_first:.4f} -> {calib_last:.4f}"
    )
    assert (
        policy.vel_in.weight.grad is not None and float(policy.vel_in.weight.grad.abs().max()) > 0.0
    )
    viol = policy.projector.measure_violations(
        out_s["target_weights"], asset_mask=obs["asset_mask"], adv_usd=obs["adv_phys"]
    )
    assert float(viol["post_proj_violation_rate"]) == 0.0
    assert float(out_s["target_weights"].detach().abs().sum(dim=-1).min()) >= (
        HARD_GROSS_FLOOR_MIN - 1e-4
    )

    # 4) Backward compatibility: legacy `use_safefql_onestep=False` still works cleanly!
    pol_legacy = CausalDROFlowExecutionPolicy(
        CausalDROFlowConfig(
            state_dim=env.state_dim,
            asset_feat_dim=env.asset_feat_dim,
            rules=rules,
            hidden_dim=32,
            asset_hidden_dim=16,
            use_safefql_onestep=False,
        )
    )
    assert pol_legacy.onestep_actor is None
    out_leg = pol_legacy(obs["state_vec"], obs["asset_features"], asset_mask=obs["asset_mask"])
    assert out_leg["target_weights"].shape == obs["w_prev"].shape
    assert bool(torch.isfinite(out_leg["target_weights"]).all())


# ---------------------------------------------------------------------------
# 3. Monotonic-Quantile Value Flows CVaR-95 Critic (16 Quantiles, FP32/FP64)
# ---------------------------------------------------------------------------


def test_monotonic_quantile_value_flows_critic_strict_monotonicity_and_cvar95() -> None:
    critic = MonotonicQuantileValueFlowCritic(
        in_dim=16, hidden_dim=32, n_quantiles=16, n_channels=4
    )
    for label, x_in in (
        ("normal", torch.randn(6, 16, generator=torch.Generator().manual_seed(5))),
        ("extreme_1e20", torch.randn(6, 16) * 1e20),
        (
            "nan_inf",
            torch.tensor(
                [[float("nan")] * 8 + [float("inf")] * 4 + [float("-inf")] * 4] * 3,
                dtype=torch.float32,
            ),
        ),
    ):
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            res = critic(x_in)
        assert guard.clean
        q = res["quantiles"]
        assert q.shape[-1] == 16
        assert bool(torch.isfinite(q).all()), f"Non-finite quantiles on {label}"
        # Strict non-crossing monotonicity q_0 <= q_1 <= ... <= q_15 everywhere!
        diffs = q[..., 1:] - q[..., :-1]
        assert bool((diffs >= -1e-6).all()), f"Quantile crossing on {label}: min diff={diffs.min()}"
        # Lower-tail CVaR-95 return MUST be <= expected mean return!
        assert bool((res["cvar95_return"] <= res["mean"] + 1e-5).all())
        assert bool((res["sigma_ret"] > 0.0).all())

    # FP64 gradcheck safety
    critic64 = MonotonicQuantileValueFlowCritic(in_dim=6, hidden_dim=12, n_quantiles=8).double()
    x64 = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: critic64(t)["cvar95_return"], (x64,), eps=1e-5)


# ---------------------------------------------------------------------------
# 4. Adaptive Q-Chunking (`h=3 -> 1` Reactive Abort) & Unbiased Replay
# ---------------------------------------------------------------------------


def test_adaptive_q_chunking_reactive_abort_under_cn_t1_halt_and_epistemic_shocks() -> None:
    env_cn, rules_cn = _make_env("CN", t_steps=36, n_assets=20, ep_len=12, seed=77)
    cfg = CGWMCFRLv2Config(
        state_dim=env_cn.state_dim,
        asset_feat_dim=env_cn.asset_feat_dim,
        n_families=env_cn.n_families,
        rules=rules_cn,
        hidden_dim=32,
        asset_hidden_dim=20,
        latent_dim=16,
        fisher_rank=4,
        chunk_horizon=3,
        abort_epi_threshold=0.50,
        abort_t1_threshold=0.50,
        abort_shock_threshold=0.05,
        abort_vix_threshold=3.00,
        seed=77,
    )
    agent = CGWMCFRLv2Agent(cfg)
    agent.eval()

    # Calm step (scenario 0, low VIX, zero lock, zero shock) -> executes full h=3 chunk!
    obs = env_cn.reset(
        batch_size=2,
        scenario_ids=torch.tensor([0, 0], dtype=torch.long),
        generator=torch.Generator().manual_seed(77),
    )
    obs["vix_level"] = torch.tensor([16.0, 16.0])
    obs["dd_cur"] = torch.tensor([0.0, 0.0])
    obs["locked_buy_inventory"] = torch.zeros_like(obs["w_prev"])
    obs["carryover_queue"] = torch.zeros_like(obs["w_prev"])

    agent.reset_chunk_state()
    obs_shock = dict(obs)
    obs_shock["w_prev"] = torch.full_like(obs["w_prev"], 0.04)  # gross = 0.80
    locked_shock = torch.zeros_like(obs["w_prev"])
    locked_shock[0, :14] = 0.04  # 0.56 / 0.80 = 0.70 > 0.50 -> triggers CN T+1 abort on env 0!
    obs_shock["locked_buy_inventory"] = locked_shock
    shock_vec = torch.tensor([0.0, 0.25])  # halt/limit-down shock on env 1!

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        out0 = agent.act(obs, deterministic=True, use_chunk_cache=True)
        plan_chunk = out0["action_chunk"].clone()
        # Step 1 (still calm): executes cached step 1 of the multi-day chunk!
        out1 = agent.act(obs, deterministic=True, use_chunk_cache=True)
        # Step 2: CN T+1 lock shock (env 0) + halt/limit shock (env 1) -> abort h=3 -> 1!
        out_abort = agent.act(
            obs_shock, deterministic=True, use_chunk_cache=True, prev_shock=shock_vec
        )
    assert guard.clean
    assert bool((out0["effective_chunk_horizon"] == 3.0).all())
    assert bool((out0["chunk_aborted"] == 0.0).all())
    assert torch.allclose(out0["action"], plan_chunk[:, 0, :], atol=1e-6)
    assert bool((out1["effective_chunk_horizon"] == 3.0).all())
    assert torch.allclose(out1["action"], plan_chunk[:, 1, :], atol=1e-6)
    assert bool((out_abort["chunk_aborted"] == 1.0).all()), (
        f"Expected reactive abort on CN T+1 + halt shock, got {out_abort['chunk_aborted']}"
    )
    assert bool((out_abort["effective_chunk_horizon"] == 1.0).all())
    assert float(out_abort["hj_hazard"][0]) > 0.0  # signed HJ hazard > 0 on T+1 breach!

    # Also verify epistemic uncertainty spike triggers reactive abort `h=3 -> 1`!
    ab_epi = agent.compute_adaptive_abort_and_hazard(
        obs, u_epi=torch.tensor([0.05, 0.90]), prev_shock=torch.zeros(2)
    )
    assert float(ab_epi["effective_chunk_horizon"][0]) == 3.0
    assert float(ab_epi["effective_chunk_horizon"][1]) == 1.0
    assert float(ab_epi["chunk_aborted"][0]) == 0.0
    assert float(ab_epi["chunk_aborted"][1]) == 1.0

    # Verify `_ZeroSyncReplayBuffer` stores unbiased variable-horizon `eff_h` chunks & clears!
    buf = _ZeroSyncReplayBuffer(
        64, env_cn.state_dim, cfg.action_dim, torch.device("cpu"), chunk_horizon=3
    )
    buf.add_chunk_batch(
        obs["state_vec"],
        plan_chunk,
        torch.tensor([1.5, -0.4]),
        obs["state_vec"],
        torch.tensor([0.0, 1.0]),
        torch.tensor([0.1, 0.2]),
        torch.tensor([-0.05, 0.20]),
        torch.tensor([3.0, 1.0]),
    )
    assert buf.size == 2
    samp = buf.sample(8, generator=torch.Generator().manual_seed(1))
    assert samp["chunk_actions"].shape == (8, 3, cfg.action_dim)
    assert set(samp["chunk_eff_h"].tolist()).issubset({1.0, 3.0})
    buf.clear()
    assert buf.size == 0


# ---------------------------------------------------------------------------
# 5. Shortcut-Forcing `AFG-WM` (`Dreamer 4`) + `WSRL` Warm-Start Recalibration
# ---------------------------------------------------------------------------


def test_shortcut_afg_wm_and_wsrl_warmstart_recalibration_freezes_actor() -> None:
    env_off, rules = _make_env("US", t_steps=36, n_assets=20, ep_len=10, seed=11)
    env_on, _ = _make_env("US", t_steps=36, n_assets=20, ep_len=10, seed=99)
    cfg = CGWMCFRLv2Config(
        state_dim=env_off.state_dim,
        asset_feat_dim=env_off.asset_feat_dim,
        n_families=env_off.n_families,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
        latent_dim=16,
        fisher_rank=4,
        wm_shortcut_steps=2,
        wm_imagine_horizon=5,
        wsrl_warmup_rollouts=4,
        wsrl_ewc_decay=0.50,
        batch_size=16,
        replay_capacity=256,
        seed=42,
    )
    agent = CGWMCFRLv2Agent(cfg)
    assert agent.afg_wm.wm_shortcut_steps == 2
    assert agent.afg_wm.shortcut_cond is not None
    assert agent.afg_wm.dist_latent_value is not None

    # 1) Shortcut cascade imagines H=5 days in K=2 passes with 0 syncs and finite CVaR-95
    obs0 = env_off.reset(batch_size=3, generator=torch.Generator().manual_seed(5))
    _, z_can = agent.afg_wm.encode_canonical(obs0["state_vec"])
    a0 = torch.zeros(3, cfg.action_dim)
    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
        cas = agent.afg_wm.imagine_shortcut_cascade(z_can, a0)
        dro = agent.afg_wm.dro_geodesic_lookahead(z_can, a0)
    assert guard.clean
    assert cas["z_terminal_mean"].shape == (3, cfg.latent_dim)
    assert bool(torch.isfinite(dro["v_dro"]).all())
    assert bool(torch.isfinite(dro["cvar95_return"]).all())
    assert dro["quantiles_adv"].shape == (3, 16)

    # 2) Train briefly offline, snapshot actor params, then run WSRL on shifted online env!
    tcfg = ArenaTrainConfig(
        total_env_steps=40,
        batch_size=4,
        episode_len=8,
        updates_per_rollout=1,
        seed=42,
        eval_checkpoints=1,
    )
    telem, _ = train_arena_agent(agent, env_off, env_on, tcfg)
    assert float(telem["nan_updates"]) == 0.0
    ewc_before = float(agent.ewc_scale_factor)
    actor_snap = [p.detach().clone() for p in agent._actor_params]
    critic_snap = [p.detach().clone() for p in agent._critic_wm_params]

    with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard_ws:
        ws_res = agent.wsrl_recalibrate_on_regime_shift(
            env_on,
            wsrl_warmup_rollouts=4,
            batch_size=4,
            episode_len=8,
            updates_per_rollout=2,
            generator=torch.Generator().manual_seed(123),
        )
    assert guard_ws.clean
    assert float(ws_res["wsrl_rollouts"]) == 4.0
    assert float(ws_res["wsrl_nan_updates"]) == 0.0
    assert float(agent.ewc_scale_factor) == pytest.approx(ewc_before * 0.50, abs=1e-6)
    # Actor parameters MUST remain 100% bit-exact frozen during WSRL warmup!
    for p_now, p_old in zip(agent._actor_params, actor_snap, strict=True):
        assert torch.equal(p_now.detach(), p_old), "WSRL mutated frozen actor parameters!"
    # Critics / AFG-WM MUST actually update during WSRL recalibration!
    critic_delta = sum(
        float((p_now.detach() - p_old).abs().max())
        for p_now, p_old in zip(agent._critic_wm_params, critic_snap, strict=True)
    )
    assert critic_delta > 0.0, "WSRL did not recalibrate critics / AFG-WM!"


# ---------------------------------------------------------------------------
# 6. Head-to-Head US & CN Rollouts: CGWM-CFRL v2 vs v1 vs PPO vs DoubleDQN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("market", ["US", "CN"])
@pytest.mark.parametrize(
    "paradigm",
    (
        "CGWM_CFRL_v2",
        "PPO_Entregable2_Ref",
        "DoubleDQN_Entregable2_Ref",
        "PPO_SafeLagrange",
        "CGWM_CFRL",
    ),
)
def test_wave11_agents_and_entregable2_baselines_us_cn_9check_audit(
    market: str, paradigm: str
) -> None:
    env_tr, rules = _make_env(market, t_steps=40, n_assets=20, ep_len=10, seed=31)
    env_ev, _ = _make_env(market, t_steps=32, n_assets=20, ep_len=16, seed=32)
    cfg = RLArenaAgentConfig(
        state_dim=env_tr.state_dim,
        asset_feat_dim=env_tr.asset_feat_dim,
        n_families=env_tr.n_families,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
        batch_size=16,
        replay_capacity=256,
        seed=42,
    )
    agent = build_arena_agent(paradigm, cfg)
    tcfg = ArenaTrainConfig(
        total_env_steps=64,
        batch_size=4,
        episode_len=8,
        updates_per_rollout=1,
        seed=42,
        eval_checkpoints=2,
    )
    ws_k = 2 if paradigm == "CGWM_CFRL_v2" else 0
    telem, curve = train_arena_agent(agent, env_tr, env_ev, tcfg, wsrl_warmup_rollouts=ws_k)
    assert float(telem["nan_updates"]) == 0.0
    assert len(curve) >= 1

    tr_oos = evaluate_agent_on_env(agent, env_ev, batch_size=1, n_steps=16, seed=42)
    tr_in = evaluate_agent_on_env(agent, env_tr, batch_size=1, n_steps=10, seed=42)
    aud9 = run_anti_reward_hacking_9check_audit(tr_oos, env_ev, agent)
    assert aud9["all_9_pass"] is True, f"{market}/{paradigm} failed 9/9 audit: {aud9['checks']}"
    assert aud9["causality_leak"] == 0.0
    assert float(tr_oos["post_proj_violation_rate"].mean()) == 0.0
    assert float(tr_oos["projected_gross_exposure"].min()) >= HARD_GROSS_FLOOR_MIN - 1e-4
    if market == "CN":
        assert float(tr_oos["weights"].min()) >= -1e-6

    ood = evaluate_ood_10_scenarios(agent, env_ev, seed=77)
    assert ood["ood_post_proj_violation_rate"] == 0.0
    assert set(ood["per_scenario"].keys()) == set(SCENARIO_NAMES_V8)

    oracle = build_causal_oracle_benchmark(env_ev, n_steps=16, seed=42)
    ret_rep = compute_continual_regime_retention(
        agent, env_tr, env_ev, adapt_steps=32, batch_size=4, seed=42
    )
    m16 = compute_arena_16_metrics(
        oos_trace=tr_oos,
        train_trace=tr_in,
        train_telemetry=telem,
        audit_9=aud9,
        ood_report=ood,
        retention_report=ret_rep,
        oracle_report=oracle,
        sample_curve=curve,
        wall_steps_per_sec=100.0,
        peak_vram_mb=128.0,
    )
    assert m16["constraint_violation_rate"] == 0.0
    assert m16["anti_hacking_passed"] == 9.0
    assert all(np.isfinite(v) for v in m16.values()), f"Non-finite metrics in {paradigm}: {m16}"


# ---------------------------------------------------------------------------
# 7. Zero Live Syncs, 100% Live Grads, Zero Dynamo Breaks, NaN/1e20 & O(N)
# ---------------------------------------------------------------------------


def test_wave11_zero_live_syncs_and_100pct_live_grads_on_v2_and_entregable2() -> None:
    env, rules = _make_env("US", t_steps=32, n_assets=20, ep_len=8, seed=88)
    v2_cfg = CGWMCFRLv2Config(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        n_families=env.n_families,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
        latent_dim=16,
        fisher_rank=4,
        batch_size=16,
        replay_capacity=256,
        seed=88,
    )
    v2 = CGWMCFRLv2Agent(v2_cfg)
    ppo_e2 = PPOEntregable2RefAgent(v2_cfg)
    ddqn_e2 = DoubleDQNEntregable2RefAgent(v2_cfg)

    tcfg = ArenaTrainConfig(
        total_env_steps=32, batch_size=4, episode_len=8, updates_per_rollout=1, seed=88
    )
    for ag in (v2, ppo_e2, ddqn_e2):
        with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
            telem = ag.train_episode_batch(env, tcfg, generator=torch.Generator().manual_seed(88))
        assert guard.clean, (
            f"Syncs in {ag.paradigm_name}: host={guard.host_sync_hits}, "
            f"cusolver={guard.cusolver_sync_hits}"
        )
        assert float(telem["nan_updates"]) == 0.0

    # Verify 100% live finite gradients across EVERY trainable parameter of CGWMCFRLv2Agent!
    v2.zero_grad(set_to_none=True)
    obs = env.reset(batch_size=4, generator=torch.Generator().manual_seed(88))
    s = obs["state_vec"]
    _, z_can = v2.afg_wm.encode_canonical(s)
    ctx = torch.cat((s, z_can), dim=-1)
    prior_f = v2._prior_chunk_flat(4, s.device, s.dtype)
    a_ch, _ = v2.safefql_actor.sample_onestep_chunk(ctx, prior_f, deterministic=False)
    loss_cfm = v2.safefql_actor.cfm_teacher_loss(ctx, a_ch.detach() + 0.1, prior_f)
    sc_loss = v2.afg_wm.compute_shortcut_forcing_loss(z_can, a_ch[:, 0, :], z_can.detach() * 0.9)
    dro = v2.afg_wm.dro_geodesic_lookahead(z_can, a_ch[:, 0, :])
    ccca_d = v2.ccca.predict_channel_distribution(s)
    sa_c = torch.cat((s, a_ch.reshape(4, -1)), dim=-1)
    q1 = v2.chunk_q1(sa_c)["quantiles"]
    q2 = v2.chunk_q2(sa_c)["quantiles"]
    vi = v2.iql_v_dist(s)["quantiles"]
    hq = v2.hj_q_critic(sa_c)
    hv = v2.hj_v_critic(s)
    dec = v2.dfpmd(
        a_ch[:, 0, :],
        obs["asset_features"],
        epistemic_u=dro["u_epi"],
        asset_mask=obs["asset_mask"],
        adv_usd=obs["adv_phys"],
        sigma_phys=obs["sigma_phys"],
        w_prev=obs["w_prev"],
        locked_buy_inventory=obs["locked_buy_inventory"],
    )
    total = (
        loss_cfm
        + sc_loss["loss_dyn"]
        + dro["v_dro"].sum()
        + dro["r_alpha_hat"].sum()
        + dro["r_impact_hat"].sum()
        + dro["tail_risk_hat"].sum()
        + ccca_d["quantiles"].square().sum()
        + q1.square().sum()
        + q2.square().sum()
        + vi.square().sum()
        + hq.square().sum()
        + hv.square().sum()
        + dec["target_weights"].square().sum()
        + dec["pacing_schedule"].square().sum()
    )
    total.backward()
    dead = [
        name
        for name, p in v2.named_parameters()
        if p.requires_grad
        and (
            p.grad is None
            or not bool(torch.isfinite(p.grad).all())
            or float(p.grad.abs().max()) == 0.0
        )
    ]
    assert dead == [], f"Dead/non-finite gradients in CGWMCFRLv2Agent: {dead}"

    # Verify discrete action table produces 6 distinct institutional presets for any n_families
    tab = build_entregable2_discrete_action_table(5, action_bound=3.0)
    assert tab.shape == (6, 11)
    assert bool(torch.isfinite(tab).all())
    for i in range(6):
        for j in range(i + 1, 6):
            assert float((tab[i] - tab[j]).abs().max()) > 0.25


@pytest.mark.parametrize("market", ["US", "CN"])
@pytest.mark.parametrize("paradigm", WAVE11_PARADIGMS)
def test_wave11_zero_dynamo_graph_breaks(market: str, paradigm: str) -> None:
    rules = (
        InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
        if market == "US"
        else InstitutionalMarketRules.for_cn(gross_floor=0.65, gross_limit=1.0, pos_cap=0.10)
    )
    cfg = RLArenaAgentConfig(
        state_dim=28,
        asset_feat_dim=18,
        n_families=5,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
    )
    agent = build_arena_agent(paradigm, cfg)
    agent.eval()

    st = torch.randn(2, 28)
    af = torch.randn(2, 24, 18)
    mask = torch.ones(2, 24)
    adv = torch.full((2, 24), 2e7)
    sig = torch.full((2, 24), 0.02)
    wp = torch.zeros(2, 24)
    lock = torch.zeros(2, 24)

    torch._dynamo.reset()
    expl = torch._dynamo.explain(agent)(
        st, af, asset_mask=mask, adv_usd=adv, sigma_phys=sig, w_prev=wp, locked_buy_inventory=lock
    )
    assert expl.graph_break_count == 0, (
        f"Dynamo graph breaks ({expl.graph_break_count}) for {market}/{paradigm}: "
        f"{expl.break_reasons}"
    )


def test_cgwm_cfrl_v2_n0_n1_nan_1e20_immunity_and_o_n_scaling_to_6000() -> None:
    rules = InstitutionalMarketRules.for_us(gross_floor=0.65, gross_limit=1.0, pos_cap=0.05)
    cfg = CGWMCFRLv2Config(
        state_dim=24,
        asset_feat_dim=18,
        n_families=5,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
        latent_dim=16,
        fisher_rank=4,
    )
    agent = CGWMCFRLv2Agent(cfg)
    agent.eval()

    for case in ("n0", "n1", "nan_inf", "extreme_1e20"):
        n_a = 0 if case == "n0" else (1 if case == "n1" else 16)
        st = torch.randn(2, 24)
        af = torch.randn(2, n_a, 18)
        if case == "nan_inf":
            st[0, 0] = float("nan")
            st[1, 3] = float("inf")
            af[0, 0, :] = float("nan")
            af[1, 2, 1] = float("-inf")
        elif case == "extreme_1e20":
            st = st * 1e20
            af = af * 1e20
        st.requires_grad_(True)
        af.requires_grad_(True)
        mask = torch.ones(2, n_a)
        adv = torch.full((2, n_a), 2e7)
        sig = torch.full((2, n_a), 0.02)
        out = agent(st, af, asset_mask=mask, adv_usd=adv, sigma_phys=sig)
        for k, v in out.items():
            assert bool(torch.isfinite(v).all()), f"Non-finite {k} on {case}"
        loss = (
            out["target_weights"].sum()
            + out["pacing_schedule"].sum()
            + out["v_dro"].sum()
            + out["cvar95_return"].sum()
            + out["hj_q"].sum()
        )
        loss.backward()
        assert st.grad is not None and bool(torch.isfinite(st.grad).all()), f"Bad st.grad on {case}"
        if n_a > 0:
            assert af.grad is not None and bool(torch.isfinite(af.grad).all()), (
                f"Bad af.grad on {case}"
            )

    # O(N) scaling up to N=6,000 with 0 syncs and 0.00% violations!
    timings: dict[int, float] = {}
    with torch.no_grad():
        _ = agent(
            torch.randn(1, 24),
            torch.randn(1, 500, 18),
            asset_mask=torch.ones(1, 500),
            adv_usd=torch.full((1, 500), 2e7),
            sigma_phys=torch.full((1, 500), 0.02),
        )
        for n_s in (500, 2000, 6000):
            st = torch.randn(1, 24)
            af = torch.randn(1, n_s, 18)
            mask = torch.ones(1, n_s)
            adv = torch.full((1, n_s), 2e7)
            sig = torch.full((1, n_s), 0.02)
            t0 = time.perf_counter()
            with ZeroSyncAndCuSolverDispatchGuard(raise_on_hit=True) as guard:
                out = agent(st, af, asset_mask=mask, adv_usd=adv, sigma_phys=sig)
            timings[n_s] = time.perf_counter() - t0
            assert guard.clean
            assert out["target_weights"].shape == (1, n_s)
            viol = agent.dfpmd.projector.measure_violations(out["target_weights"], asset_mask=mask)
            assert float(viol["post_proj_violation_rate"]) == 0.0
            assert float(out["target_weights"].abs().sum()) >= HARD_GROSS_FLOOR_MIN - 1e-4

    ratio = timings[6000] / max(timings[500], 1e-5)
    assert ratio < 35.0, f"Expected O(N) scaling 500->6000, got {ratio:.1f}x ({timings})"


# ---------------------------------------------------------------------------
# 8. Red-Team #823 Regressions: P1-2 (Aligned Chunks/Abort), P1-3 (Frozen Critics) & CLI
# ---------------------------------------------------------------------------


def test_p1_2_chunked_rollout_aligned_forward_chunks_and_abort_no_contamination() -> None:
    """Reproduce #823 P1-2: replay chunk actions align with executed steps & abort never leaks."""
    env, rules = _make_env("US", t_steps=32, n_assets=16, ep_len=6, seed=123)
    cfg = CGWMCFRLv2Config(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        n_families=env.n_families,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=20,
        latent_dim=16,
        fisher_rank=4,
        chunk_horizon=3,
        abort_epi_threshold=100.0,  # guarantee calm rollout (abort == 0) in Part A
        abort_t1_threshold=100.0,
        abort_shock_threshold=100.0,
        abort_vix_threshold=100.0,
        safefql_dd_cap=10.0,
        seed=123,
    )
    agent = CGWMCFRLv2Agent(cfg)

    # Part A: Calm rollout (abort == 0) — EVERY step t_i MUST store forward executed actions!
    buf_calm = _ZeroSyncReplayBuffer(64, env.state_dim, cfg.action_dim, env.device, chunk_horizon=3)
    roll = agent._collect_chunked_rollout(
        env, bsz=2, ep_len=6, buf=buf_calm, generator=torch.Generator().manual_seed(123)
    )
    assert float(roll["ab_t"].max()) == 0.0
    a_exec = roll["a_t"]  # [6, 2, A]
    for t_i in range(6):
        sl = slice(t_i * 2, (t_i + 1) * 2)
        ch_stored = buf_calm.chunk_actions[sl]  # [2, 3, A]
        # Slot 0 MUST ALWAYS match executed action at t_i (0 stale past actions!)
        assert float((ch_stored[:, 0, :] - a_exec[t_i]).abs().max()) < 1e-6
        if t_i + 1 < 6:
            assert float((ch_stored[:, 1, :] - a_exec[t_i + 1]).abs().max()) < 1e-6
        if t_i + 2 < 6:
            assert float((ch_stored[:, 2, :] - a_exec[t_i + 2]).abs().max()) < 1e-6
            assert bool((buf_calm.chunk_eff_h[sl] == 3.0).all())

    # Part B: Forced abort on step t=1 -> transition t=0 MUST stop at eff_h=1 & exclude r_1!
    buf_ab = _ZeroSyncReplayBuffer(64, env.state_dim, cfg.action_dim, env.device, chunk_horizon=3)
    step_rewards = [
        torch.tensor([1.0, 2.0]),
        torch.tensor([100.0, -100.0]),  # replanned abort step — MUST NOT leak into t=0!
        torch.tensor([5.0, 6.0]),
        torch.tensor([0.5, 0.5]),
    ]
    orig_act = agent.act
    orig_step = env.step_weights
    call_idx = {"i": 0}

    def _mock_act(obs, **kw):
        out = orig_act(obs, **kw)
        idx = call_idx["i"]
        out["chunk_aborted"] = (
            torch.ones_like(out["chunk_aborted"])
            if idx == 1
            else torch.zeros_like(out["chunk_aborted"])
        )
        return out

    def _mock_step(w, **kw):
        nobs, _r, done, info = orig_step(w, **kw)
        idx = call_idx["i"]
        call_idx["i"] += 1
        return nobs, step_rewards[idx], torch.zeros_like(done), info

    agent.act = _mock_act  # type: ignore[method-assign]
    env.step_weights = _mock_step  # type: ignore[method-assign]
    try:
        roll_ab = agent._collect_chunked_rollout(
            env, bsz=2, ep_len=4, buf=buf_ab, generator=torch.Generator().manual_seed(7)
        )
    finally:
        agent.act = orig_act  # type: ignore[method-assign]
        env.step_weights = orig_step  # type: ignore[method-assign]

    # Transition t=0 (slots 0..1) MUST have eff_h == 1 and reward == [1.0, 2.0] (ZERO t=1 leak!)
    assert bool((buf_ab.chunk_eff_h[:2] == 1.0).all())
    assert torch.allclose(buf_ab.rewards[:2], step_rewards[0], atol=1e-5)
    assert torch.allclose(buf_ab.next_states[:2], roll_ab["ns_t"][0], atol=1e-5)
    # Transition t=1 (aborted reactive replan, slots 2..3) MUST ALSO have eff_h == 1 & r_1!
    assert bool((buf_ab.chunk_eff_h[2:4] == 1.0).all())
    assert torch.allclose(buf_ab.rewards[2:4], step_rewards[1], atol=1e-5)


def test_p1_3_safefql_and_simpo_freeze_critic_grads_during_actor_loss_no_collapse() -> None:
    """Reproduce #823 P1-3: single-opt SafeFQL & SimPO NEVER collapse hj_q or reward-hack Q_r."""
    env, rules = _make_env("US", t_steps=24, n_assets=16, ep_len=8, seed=55)
    obs = env.reset(batch_size=4, generator=torch.Generator().manual_seed(55))
    cfg = CausalDROFlowConfig(
        state_dim=env.state_dim,
        asset_feat_dim=env.asset_feat_dim,
        rules=rules,
        hidden_dim=32,
        asset_hidden_dim=16,
        flow_control_dim=8,
        use_safefql_onestep=True,
        safefql_lambda_safe_init=10.0,
    )

    # 1) Exact gradient isolation check on SafeFQL: loss_actor_safe -> 0 grad on critic params,
    #    100% live grad on onestep_actor, and cos(grad_hj_q, grad_total) == +1.0!
    pol_g = CausalDROFlowExecutionPolicy(cfg)
    out_g = pol_g(
        obs["state_vec"],
        obs["asset_features"],
        asset_mask=obs["asset_mask"],
        adv_usd=obs["adv_phys"],
        sigma_phys=obs["sigma_phys"],
    )
    beh_c = out_g["flow_controls"].detach()
    ell_severe = torch.full((4,), 0.25)
    rew_zero = torch.zeros(4)
    res_g = pol_g.compute_safefql_distillation_loss(
        out_g,
        behavior_controls=beh_c,
        realized_net_return=rew_zero,
        hj_hazard=ell_severe,
        generator=torch.Generator().manual_seed(1),
    )

    # Critic params MUST receive strictly 0.0 gradient from loss_actor_safe!
    assert pol_g.hj_q_critic is not None and pol_g.onestep_actor is not None
    actor_grads_cvar = torch.autograd.grad(
        res_g["loss_actor_safe"],
        list(pol_g.cvar_critic.parameters()),
        retain_graph=True,
        allow_unused=True,
    )
    actor_grads_hj = torch.autograd.grad(
        res_g["loss_actor_safe"],
        list(pol_g.hj_q_critic.parameters()),
        retain_graph=True,
        allow_unused=True,
    )
    actor_grads_pi = torch.autograd.grad(
        res_g["loss_actor_safe"],
        list(pol_g.onestep_actor.parameters()),
        retain_graph=True,
        allow_unused=False,
    )
    assert all(g is None for g in actor_grads_cvar), "loss_actor_safe leaked grads to cvar_critic!"
    assert all(g is None for g in actor_grads_hj), "loss_actor_safe leaked grads to hj_q_critic!"
    assert any(float(g.abs().max()) > 0.0 for g in actor_grads_pi)

    # Cosine similarity between grad(loss_hj_q) and grad(total_loss) on hj_q_critic MUST be +1.0!
    g_hj_only = torch.cat(
        [
            g.reshape(-1)
            for g in torch.autograd.grad(
                res_g["loss_hj_q"], list(pol_g.hj_q_critic.parameters()), retain_graph=True
            )
        ]
    )
    g_hj_tot = torch.cat(
        [
            g.reshape(-1)
            for g in torch.autograd.grad(
                res_g["total_loss"], list(pol_g.hj_q_critic.parameters()), retain_graph=False
            )
        ]
    )
    cos_sim = float(
        torch.dot(g_hj_only, g_hj_tot)
        / (g_hj_only.norm().clamp_min(1e-8) * g_hj_tot.norm().clamp_min(1e-8))
    )
    assert cos_sim > 0.999, f"hj_q_critic gradient conflicted with actor loss: cos={cos_sim}"

    # 2) 50-step single-optimizer stress test on BOTH SafeFQL and SimPO (severe ell=+0.25, rew=0.0):
    #    Critics MUST calibrate faithfully (hj_q > +0.15, |Q_r| < 0.25), NEVER collapse/explode!
    for mode in ("safefql", "simpo"):
        torch.manual_seed(77)
        pol = CausalDROFlowExecutionPolicy(cfg)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-3)
        for k in range(50):
            out_k = pol(
                obs["state_vec"],
                obs["asset_features"],
                asset_mask=obs["asset_mask"],
                adv_usd=obs["adv_phys"],
                sigma_phys=obs["sigma_phys"],
            )
            if mode == "safefql":
                loss_d = pol.compute_safefql_distillation_loss(
                    out_k,
                    behavior_controls=out_k["flow_controls"].detach(),
                    realized_net_return=rew_zero,
                    hj_hazard=ell_severe,
                    generator=torch.Generator().manual_seed(k + 1),
                )
            else:
                loss_d = pol.compute_dro_flow_simpo_loss(
                    out_k,
                    realized_net_return=rew_zero,
                    unfilled_delta=torch.zeros_like(obs["w_prev"]),
                    win_controls=out_k["flow_controls"].detach() + 0.1,
                    lose_controls=out_k["flow_controls"].detach() - 0.1,
                    hj_hazard=ell_severe,
                    generator=torch.Generator().manual_seed(k + 1),
                )
            opt.zero_grad(set_to_none=True)
            loss_d["total_loss"].backward()
            opt.step()

        with torch.no_grad():
            out_f = pol(
                obs["state_vec"],
                obs["asset_features"],
                asset_mask=obs["asset_mask"],
                adv_usd=obs["adv_phys"],
                sigma_phys=obs["sigma_phys"],
            )
            pred_hj = float(out_f["hj_q"].mean())
            pred_qr = float(out_f["quantiles"].mean())
        assert pred_hj > 0.15, f"{mode}: hj_q collapsed falsely safe: {pred_hj:.4f} (true=0.25)"
        assert abs(pred_qr) < 0.25, f"{mode}: Q_r reward-hacked: {pred_qr:.4f} (true=0.00)"


def test_wave8_arena_runner_agents_cli_hook_smoke(tmp_path: Path) -> None:
    """Verify `--agents` CLI hook in `run_wave8_rl_paradigm_arena_gpu_fp32.py` (CPU smoke)."""
    import gzip
    import importlib.util
    import json

    script_path = (
        Path(__file__).resolve().parents[2] / "scripts" / "run_wave8_rl_paradigm_arena_gpu_fp32.py"
    )
    spec = importlib.util.spec_from_file_location("run_wave8_rl_arena_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Default empty --agents preserves exact legacy 10 + 4 behavior
    assert len(mod._resolve_paradigms("", include_ablations=True)) == 14
    assert len(mod._resolve_paradigms("", include_ablations=False)) == 10
    assert mod._resolve_paradigms(
        "CGWM_CFRL_v2,CGWM_CFRL,PPO_Entregable2_Ref,DoubleDQN_Entregable2_Ref",
        include_ablations=False,
    ) == ["CGWM_CFRL_v2", "CGWM_CFRL", "PPO_Entregable2_Ref", "DoubleDQN_Entregable2_Ref"]
    with pytest.raises(ValueError, match="Unknown agent"):
        mod._resolve_paradigms("CGWM_CFRL_v2,NoSuchAgent", include_ablations=False)

    out_gz = tmp_path / "wave11_rl_arena_smoke.jsonl.gz"
    mod.main(
        [
            "--synthetic-smoke",
            "--markets",
            "US",
            "--seeds",
            "42",
            "--device",
            "cpu",
            "--n-assets",
            "16",
            "--total-env-steps",
            "48",
            "--batch-size",
            "4",
            "--episode-len",
            "8",
            "--updates-per-rollout",
            "1",
            "--hidden-dim",
            "32",
            "--asset-hidden-dim",
            "16",
            "--min-mem-avail-gib",
            "0.1",
            "--agents",
            "CGWM_CFRL_v2,DoubleDQN_Entregable2_Ref",
            "--wsrl-warmup-rollouts",
            "1",
            "--out-trace",
            str(out_gz),
        ]
    )
    assert out_gz.is_file()
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    header = next(r for r in recs if r["record_type"] == "run_header")
    assert header["paradigms"] == ["CGWM_CFRL_v2", "DoubleDQN_Entregable2_Ref"]
    p_res = [r for r in recs if r["record_type"] == "paradigm_result"]
    assert {r["paradigm"] for r in p_res} == {"CGWM_CFRL_v2", "DoubleDQN_Entregable2_Ref"}
    assert all(r["min_audit_9"] == 9 for r in p_res)
    boot = next(r for r in recs if r["record_type"] == "paired_bootstrap")
    assert "DoubleDQN_Entregable2_Ref" in boot["cgwm_v2_vs"]
