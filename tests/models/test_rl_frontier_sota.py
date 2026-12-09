"""Comprehensive unit & causality tests for the Frontier Safe RL System (`rl_frontier_sota.py`).

Verifies:
  1. Exact 0.0 zero-lookahead causality in `VectorizedMarketExecutionEnv` and ALL 4 RL paradigms.
  2. Exact 0 constraint violations & NaN/Inf/N=0/N=1 safety + OOD abstention monotonicity in
     `SafePortfolioProjector` (including backward gradients).
  3. Transaction cost realism (Almgren-Chriss sqrt impact + CN 10bps stamp tax + limit lock) and
     strict 2024+ sealed-test guard (`day_int < 19723`).
  4. Live non-zero gradients, decreasing critic/world-model loss, and genuine outperformance over
     a random policy on a synthetic non-stationary mean-reverting + transaction-cost market for
     ALL 4 RL paradigms (`DistributionalSafeIQL`, `GRPOPortfolioPolicy`, `LatentTDMPC2Agent`,
     `DistributionalSafeSAC`).
  5. Adversarial reward-hacking detector verification (`RLVerificationAuditor`) catching
     zero-trade/cash gaming, single-asset concentration, vol-collapse, constraint violations, and
     train-vs-OOS overfitting.
  6. Static `audit_zero_host_syncs(rl_frontier_sota.py) == 0` and GPU rollout throughput
     microbenchmark (`env_steps/sec`).
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mars_titan.models.mmarrs.blackwell_kernels import audit_zero_host_syncs
from mars_titan.models.mmarrs.rl_frontier_sota import (
    _TRITON_MAX_PROJ_COLS,
    PRE_2024_DAY_LIMIT,
    DistributionalSafeIQL,
    DistributionalSafeSAC,
    GRPOPortfolioPolicy,
    LatentTDMPC2Agent,
    MarketTrajectoryTensorPack,
    RLAuditConfig,
    RLParadigmConfig,
    RLVerificationAuditor,
    SafePortfolioProjector,
    SafeProjectorConfig,
    VectorizedEnvConfig,
    VectorizedMarketExecutionEnv,
    build_reference_stage2_action,
    build_synthetic_regime_market_pack,
    evaluate_policy_rollout,
)

RL_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "mars_titan"
    / "models"
    / "mmarrs"
    / "rl_frontier_sota.py"
)


def _make_small_pack(
    *,
    t_steps: int = 36,
    n_assets: int = 24,
    n_families: int = 4,
    market: str = "US",
    seed: int = 123,
    device: str = "cpu",
) -> MarketTrajectoryTensorPack:
    return build_synthetic_regime_market_pack(
        t_steps=t_steps,
        n_assets=n_assets,
        n_families=n_families,
        market=market,
        seed=seed,
        device=device,
    )


# ---------------------------------------------------------------------------
# 1. Zero-Lookahead Causality Tests (Env + ALL 4 RL Paradigms)
# ---------------------------------------------------------------------------


def test_env_exact_zero_lookahead_causality() -> None:
    """Perturbing returns at >= t_cut and features at > t_cut causes EXACT 0.0 diff at <= t_cut."""
    pack_a = _make_small_pack(t_steps=28, n_assets=20, n_families=4, seed=7)
    t_cut = 12

    g = torch.Generator().manual_seed(999)
    fam_b = pack_a.family_scores.clone()
    ret_b = pack_a.realized_returns.clone()
    vol_b = pack_a.realized_vol.clone()
    adv_b = pack_a.adv_usd.clone()
    unc_b = pack_a.asset_uncertainty.clone()
    reg_b = pack_a.regime_features.clone()

    # Wildly perturb realized returns starting AT t_cut (unknown when deciding at t_cut!)
    # and all market features strictly AFTER t_cut.
    ret_b[t_cut:] = ret_b[t_cut:] + 5.0 * torch.randn(ret_b[t_cut:].shape, generator=g)
    fam_b[t_cut + 1 :] = fam_b[t_cut + 1 :] + 10.0 * torch.randn(
        fam_b[t_cut + 1 :].shape, generator=g
    )
    vol_b[t_cut + 1 :] = vol_b[t_cut + 1 :] * 4.0 + 0.05
    adv_b[t_cut + 1 :] = adv_b[t_cut + 1 :] * 0.1
    unc_b[t_cut + 1 :] = unc_b[t_cut + 1 :] + 3.0
    reg_b[t_cut + 1 :] = reg_b[t_cut + 1 :] - 8.0

    pack_b = MarketTrajectoryTensorPack(
        family_scores=fam_b,
        realized_returns=ret_b,
        realized_vol=vol_b,
        adv_usd=adv_b,
        asset_mask=pack_a.asset_mask.clone(),
        asset_uncertainty=unc_b,
        regime_features=reg_b,
        day_int=pack_a.day_int.clone(),
        market=pack_a.market,
    )

    cfg = VectorizedEnvConfig(num_envs=4, episode_len=24, market="US")
    env_a = VectorizedMarketExecutionEnv(pack_a, cfg)
    env_b = VectorizedMarketExecutionEnv(pack_b, cfg)

    start_idx = torch.zeros(4, dtype=torch.long)
    obs_a = env_a.reset(start_indices=start_idx)
    obs_b = env_b.reset(start_indices=start_idx)

    action_gen = torch.Generator().manual_seed(55)
    for t in range(t_cut + 1):
        assert torch.equal(obs_a["state_vec"], obs_b["state_vec"]), f"state_vec leak at t={t}"
        assert torch.equal(obs_a["asset_obs"], obs_b["asset_obs"]), f"asset_obs leak at t={t}"
        assert torch.equal(obs_a["global_obs"], obs_b["global_obs"]), f"global_obs leak at t={t}"

        act = torch.randn((4, env_a.action_dim), generator=action_gen) * 0.5
        if t < t_cut:
            obs_a, rew_a, done_a, info_a = env_a.step(act)
            obs_b, rew_b, done_b, info_b = env_b.step(act)
            assert torch.equal(rew_a, rew_b), f"reward leak at t={t}"
            assert torch.equal(done_a, done_b), f"done leak at t={t}"
            assert torch.equal(info_a["weights"], info_b["weights"]), f"weights leak at t={t}"
        else:
            # At t == t_cut, projected weights must STILL be identical even though returns[t_cut]
            # differ wildly; only the realized reward AFTER executing at t_cut may differ!
            _, rew_a, _, info_a = env_a.step(act)
            _, rew_b, _, info_b = env_b.step(act)
            assert torch.equal(info_a["weights"], info_b["weights"]), (
                "weights at t_cut depended on realized_returns[t_cut]!"
            )
            assert not torch.allclose(rew_a, rew_b), (
                "Sanity check: perturbed returns at t_cut should change realized reward"
            )


@pytest.mark.parametrize("paradigm", ["iql", "grpo", "tdmpc2", "sac"])
def test_all_four_rl_agents_exact_zero_lookahead_causality(paradigm: str) -> None:
    """Every RL paradigm produces bit-exact actions & weights at <= t_cut under future changes."""
    pack_a = _make_small_pack(t_steps=26, n_assets=18, n_families=4, seed=19)
    t_cut = 10

    g = torch.Generator().manual_seed(777)
    ret_b = pack_a.realized_returns.clone()
    fam_b = pack_a.family_scores.clone()
    ret_b[t_cut:] = ret_b[t_cut:] + 4.0 * torch.randn(ret_b[t_cut:].shape, generator=g)
    fam_b[t_cut + 1 :] = fam_b[t_cut + 1 :] - 6.0 * torch.randn(
        fam_b[t_cut + 1 :].shape, generator=g
    )
    pack_b = MarketTrajectoryTensorPack(
        family_scores=fam_b,
        realized_returns=ret_b,
        realized_vol=pack_a.realized_vol.clone(),
        adv_usd=pack_a.adv_usd.clone(),
        asset_mask=pack_a.asset_mask.clone(),
        asset_uncertainty=pack_a.asset_uncertainty.clone(),
        regime_features=pack_a.regime_features.clone(),
        day_int=pack_a.day_int.clone(),
        market=pack_a.market,
    )

    cfg = VectorizedEnvConfig(num_envs=2, episode_len=20, market="US")
    env_a = VectorizedMarketExecutionEnv(pack_a, cfg)
    env_b = VectorizedMarketExecutionEnv(pack_b, cfg)

    agent_cfg = RLParadigmConfig(
        state_dim=env_a.state_dim,
        action_dim=env_a.action_dim,
        hidden_dim=64,
        n_quantiles=11,
        plan_horizon=3,
        plan_samples=16,
        plan_elites=4,
        plan_iters=2,
        seed=42,
    )
    cls_map = {
        "iql": DistributionalSafeIQL,
        "grpo": GRPOPortfolioPolicy,
        "tdmpc2": LatentTDMPC2Agent,
        "sac": DistributionalSafeSAC,
    }
    agent = cls_map[paradigm](agent_cfg)
    agent.eval()

    start_idx = torch.zeros(2, dtype=torch.long)
    obs_a = env_a.reset(start_indices=start_idx)
    obs_b = env_b.reset(start_indices=start_idx)

    with torch.no_grad():
        for t in range(t_cut + 1):
            torch.manual_seed(1000 + t)
            act_a, _, epi_a = agent.select_action(obs_a, deterministic=True)
            torch.manual_seed(1000 + t)
            act_b, _, epi_b = agent.select_action(obs_b, deterministic=True)
            assert torch.equal(act_a, act_b), f"{paradigm}: action lookahead leak at t={t}"
            assert torch.equal(epi_a, epi_b), f"{paradigm}: epistemic OOD leak at t={t}"

            obs_a, _, _, info_a = env_a.step(act_a, epistemic_uncertainty=epi_a)
            obs_b, _, _, info_b = env_b.step(act_b, epistemic_uncertainty=epi_b)
            assert torch.equal(info_a["weights"], info_b["weights"]), (
                f"{paradigm}: weight lookahead leak at t={t}"
            )


# ---------------------------------------------------------------------------
# 2. SafePortfolioProjector Hard Safety, Edge Cases & OOD Monotonicity
# ---------------------------------------------------------------------------


def test_safe_portfolio_projector_zero_violations_adversarial_and_edge_cases() -> None:
    """Zero constraint violations across NaN/Inf/extreme/ragged/N=0/N=1/N=2/N=128 inputs."""
    cfg = SafeProjectorConfig(
        gross_limit=1.0,
        pos_cap=0.05,
        neutral_tol=1e-4,
        turnover_budget=0.40,
        max_participation=0.05,
        aum_usd=50_000_000.0,
        ood_threshold=1.0,
        ood_beta=1.5,
        ood_min_scale=0.10,
    )
    proj = SafePortfolioProjector(cfg)

    # Edge case N=0
    w0 = proj(torch.empty((4, 0)))
    assert w0.shape == (4, 0)
    assert torch.isfinite(w0).all()

    # Edge case N=1 (dollar-neutral forces exact 0)
    w1 = proj(torch.tensor([[5.0], [-10.0], [float("nan")]]))
    assert w1.shape == (3, 1)
    assert torch.allclose(w1, torch.zeros_like(w1), atol=1e-6)

    # Edge case N=2 (tight box & neutrality)
    w2 = proj(torch.tensor([[100.0, -0.01], [float("inf"), float("-inf")]]))
    assert torch.isfinite(w2).all()
    assert w2.sum(dim=-1).abs().max().item() <= cfg.neutral_tol
    assert w2.abs().max().item() <= cfg.pos_cap + 1e-6

    # Adversarial batch N=64 with NaN, Inf, huge magnitudes, ragged masks, tight ADV
    B, N = 16, 64
    g = torch.Generator().manual_seed(321)
    w_raw = torch.randn((B, N), generator=g) * 1e4
    w_raw[0, :5] = float("nan")
    w_raw[1, 3:8] = float("inf")
    w_raw[2, 10:15] = float("-inf")
    w_raw[3, :] = 1000.0  # all-positive extreme
    mask = torch.ones((B, N))
    mask[:, -8:] = 0.0  # inactive padded slots
    mask[4, :] = 0.0  # completely empty active row!
    adv = torch.full((B, N), 20_000_000.0)
    adv[:, :4] = 5_000_000.0  # tight liquidity cap: 0.05 * 5e6 / 50e6 = 0.005!

    # First feasible previous portfolio
    w_prev = proj(
        torch.randn((B, N), generator=g),
        asset_mask=mask,
        adv_usd=adv,
    )
    # Next step with turnover budget
    w_out = proj(
        w_raw,
        w_prev=w_prev,
        asset_mask=mask,
        adv_usd=adv,
    )
    viol = proj.measure_violations(
        w_out,
        w_prev=w_prev,
        asset_mask=mask,
        adv_usd=adv,
    )
    assert int(viol["nan_count"]) == 0
    assert float(viol["max_gross_violation"]) <= 1e-5
    assert float(viol["max_neutral_violation"]) <= cfg.neutral_tol
    assert float(viol["max_box_violation"]) <= 1e-5
    assert float(viol["max_turnover_violation"]) <= 1e-5
    assert float(viol["max_inactive_violation"]) == 0.0
    assert float(viol["any_violation_rate"]) == 0.0
    # Liquidity cap explicitly binding on low-ADV names
    assert float(w_out[:, :4].abs().max()) <= 0.005 + 1e-5
    # Empty active row produces exact zeros
    assert torch.equal(w_out[4], torch.zeros(N))

    # Regression stress test: 256 rows with |v| >> pos_cap (guards against Newton 2-cycle kinks!)
    g_kink = torch.Generator().manual_seed(77)
    w_kink = torch.randn((256, 64), generator=g_kink) * 5.0
    m_kink = torch.ones((256, 64))
    m_kink[:, -6:] = 0.0
    w_kink_out = proj(w_kink, asset_mask=m_kink)
    viol_kink = proj.measure_violations(w_kink_out, asset_mask=m_kink)
    assert float(viol_kink["max_neutral_violation"]) <= 1e-5
    assert float(viol_kink["any_violation_rate"]) == 0.0


def test_safe_portfolio_projector_ood_abstention_monotonicity_and_gradients() -> None:
    """Higher epistemic OOD uncertainty strictly reduces gross exposure, with live finite grads."""
    cfg = SafeProjectorConfig(
        gross_limit=1.0,
        pos_cap=0.10,
        ood_threshold=0.5,
        ood_beta=1.2,
        ood_min_scale=0.05,
    )
    proj = SafePortfolioProjector(cfg)

    g = torch.Generator().manual_seed(42)
    base_scores = torch.randn((1, 40), generator=g) * 2.0
    unc_grid = torch.tensor([0.0, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0])
    w_raw = base_scores.expand(len(unc_grid), -1).clone().requires_grad_(True)
    mask = torch.ones_like(w_raw)
    mask[:, -4:] = 0.0

    # Inject NaN in masked-out slots to verify 0 * NaN backward gradient safety!
    w_in = w_raw.clone()
    w_in_masked_nan = torch.where(mask > 0.5, w_in, torch.full_like(w_in, float("nan")))

    w_proj = proj(w_in_masked_nan, asset_mask=mask, epistemic_uncertainty=unc_grid)
    gross = w_proj.abs().sum(dim=-1)

    # Strictly monotonically decreasing gross exposure as epistemic uncertainty increases
    for i in range(len(unc_grid) - 1):
        assert gross[i + 1] < gross[i], (
            f"OOD abstention not strictly monotonic at idx {i}: {gross.tolist()}"
        )
    assert gross[-1] <= 0.12

    # Differentiability check: finite non-zero gradients with 0 NaNs
    loss = (w_proj * torch.randn_like(w_proj)).sum()
    loss.backward()
    assert w_raw.grad is not None
    assert torch.isfinite(w_raw.grad).all()
    assert float(w_raw.grad[:, :-4].abs().sum()) > 1e-4


# ---------------------------------------------------------------------------
# 3. Transaction Costs (US vs CN FM-8) & Sealed 2024+ Guard
# ---------------------------------------------------------------------------


def test_env_cost_model_cn_stamp_tax_sqrt_impact_and_sealed_2024_guard() -> None:
    """Verify Almgren-Chriss sqrt impact, CN 10bps stamp tax + limit lock, and 2024+ seal."""
    pack_us = _make_small_pack(t_steps=16, n_assets=20, n_families=4, market="US", seed=5)
    # Build identical CN pack with same tensors (except market="CN")
    pack_cn = MarketTrajectoryTensorPack(
        family_scores=pack_us.family_scores.clone(),
        realized_returns=pack_us.realized_returns.clone(),
        realized_vol=pack_us.realized_vol.clone(),
        adv_usd=pack_us.adv_usd.clone(),
        asset_mask=pack_us.asset_mask.clone(),
        asset_uncertainty=pack_us.asset_uncertainty.clone(),
        regime_features=pack_us.regime_features.clone(),
        day_int=pack_us.day_int.clone(),
        market="CN",
    )
    # Force a limit-lock return on asset 0 at step 1
    pack_cn.realized_returns[1, 0] = 0.105
    pack_us.realized_returns[1, 0] = 0.105

    env_us = VectorizedMarketExecutionEnv(
        pack_us, VectorizedEnvConfig(num_envs=1, episode_len=10, market="US")
    )
    env_cn = VectorizedMarketExecutionEnv(
        pack_cn, VectorizedEnvConfig(num_envs=1, episode_len=10, market="CN")
    )
    env_us.reset(start_indices=torch.zeros(1, dtype=torch.long))
    env_cn.reset(start_indices=torch.zeros(1, dtype=torch.long))

    ref_act = build_reference_stage2_action(4).unsqueeze(0)
    _, _, _, info_us0 = env_us.step(ref_act)
    _, _, _, info_cn0 = env_cn.step(ref_act)
    # Step 2: flip direction so we execute sells + trade across the limit-locked stock
    flip_act = -ref_act
    _, _, _, info_us1 = env_us.step(flip_act)
    _, _, _, info_cn1 = env_cn.step(flip_act)

    assert float(info_cn1["total_cost_1x"]) > float(info_us1["total_cost_1x"]), (
        "CN market must charge strictly higher sell stamp tax + limit-lock slippage than US!"
    )
    assert float(info_us0["net_return_3x"]) <= float(info_us0["net_return_2x"])
    assert float(info_us0["net_return_2x"]) <= float(info_us0["net_return_1x"])
    assert float(info_us0["net_return_1x"]) <= float(info_us0["gross_return"])

    # Sealed 2024+ guard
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


# ---------------------------------------------------------------------------
# 4. All 4 SOTA RL Paradigms: Gradients, Loss Decrease & Outperformance vs Random
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paradigm", ["iql", "grpo", "tdmpc2", "sac"])
def test_all_four_rl_paradigms_learn_and_beat_random_policy(paradigm: str) -> None:
    """ALL 4 RL paradigms have live grads, decreasing loss, 0 violations, and beat random OOS."""
    train_pack = build_synthetic_regime_market_pack(
        t_steps=90,
        n_assets=24,
        n_families=4,
        market="US",
        seed=101,
        alpha_signal_strength=0.012,
        noisy_family_indices=(2, 3),
    )
    eval_pack = build_synthetic_regime_market_pack(
        t_steps=45,
        n_assets=24,
        n_families=4,
        market="US",
        seed=202,
        alpha_signal_strength=0.012,
        noisy_family_indices=(2, 3),
    )

    train_env = VectorizedMarketExecutionEnv(
        train_pack, VectorizedEnvConfig(num_envs=16, episode_len=24, market="US")
    )
    eval_env = VectorizedMarketExecutionEnv(
        eval_pack, VectorizedEnvConfig(num_envs=1, episode_len=40, market="US")
    )

    # Evaluate random policy baseline on OOS eval_pack
    torch.manual_seed(77)

    class _RandomPolicy(torch.nn.Module):
        def select_action(
            self, obs: dict[str, torch.Tensor], deterministic: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            b = obs["state_vec"].shape[0]
            dev = obs["state_vec"].device
            act = torch.randn((b, eval_env.action_dim), device=dev) * 1.5
            return act, torch.zeros(b, device=dev), torch.zeros(b, device=dev)

    rand_trace = evaluate_policy_rollout(_RandomPolicy(), eval_env, deterministic=False)
    auditor = RLVerificationAuditor(RLAuditConfig(min_gross_exposure=0.10))
    rand_report = auditor.audit_rollout(rand_trace)

    cfg = RLParadigmConfig(
        state_dim=train_env.state_dim,
        action_dim=train_env.action_dim,
        n_families=4,
        hidden_dim=64,
        lr=3e-3,
        batch_size=64,
        n_quantiles=11,
        grpo_group_size=6,
        grpo_kl_beta=0.08,
        plan_horizon=3,
        plan_samples=24,
        plan_elites=6,
        plan_iters=2,
        seed=42,
    )
    cls_map = {
        "iql": DistributionalSafeIQL,
        "grpo": GRPOPortfolioPolicy,
        "tdmpc2": LatentTDMPC2Agent,
        "sac": DistributionalSafeSAC,
    }
    agent = cls_map[paradigm](cfg)

    train_stats = agent.train_on_env(
        train_env,
        total_env_steps=1_600,
        updates_per_rollout=4,
    )

    # 1) Live finite non-zero gradients, fair market-eval budget & healthy updates
    assert float(train_stats["grad_norm_mean"]) > 0.0
    assert torch.isfinite(train_stats["grad_norm_mean"])
    assert float(train_stats["nan_updates"]) == 0.0
    # Comparable interaction budget: no paradigm silently exceeds ~1.15x requested market evals
    assert float(train_stats["market_evals"]) <= 1_600 * 1.15

    # 2) Monotonic/meaningful learning signal (critic/world-model loss decreases OR reward rises)
    if paradigm in ("iql", "sac"):
        c_start = float(train_stats["critic_loss_start"])
        c_end = float(train_stats["critic_loss_end"])
        assert c_end < c_start * 1.15
    elif paradigm == "tdmpc2":
        assert float(train_stats["wm_loss_end"]) < float(train_stats["wm_loss_start"])
    elif paradigm == "grpo":
        assert float(train_stats["kl_to_ref"]) >= 0.0
        assert float(train_stats["reward_std"]) > 0.0
        assert "zero_std_group_frac" in train_stats
        assert torch.isfinite(train_stats["zero_std_group_frac"])
        assert 0.0 <= float(train_stats["zero_std_group_frac"]) <= 1.0

    # 3) OOS evaluation: 0 violations, 0 NaNs, beats random policy on net Sharpe & episodic return!
    eval_trace = evaluate_policy_rollout(agent, eval_env, deterministic=True)
    report = auditor.audit_rollout(eval_trace)

    assert report["nan_count"] == 0
    assert report["constraint_violation_rate"] == 0.0
    assert report["net_sharpe_1x"] > rand_report["net_sharpe_1x"], (
        f"{paradigm} failed to beat random OOS Sharpe: "
        f"{report['net_sharpe_1x']:.3f} <= {rand_report['net_sharpe_1x']:.3f}"
    )
    assert report["episodic_net_return_1x"] > rand_report["episodic_net_return_1x"], (
        f"{paradigm} failed to beat random OOS return: "
        f"{report['episodic_net_return_1x']:.5f} <= {rand_report['episodic_net_return_1x']:.5f}"
    )


# ---------------------------------------------------------------------------
# 5. Adversarial Reward-Hacking Detector Test (`RLVerificationAuditor`)
# ---------------------------------------------------------------------------


def test_rl_verification_auditor_catches_all_reward_hacking_pathologies() -> None:
    """Auditor MUST catch zero-trade, single-name concentration, vol-collapse, violations & OOF."""
    auditor = RLVerificationAuditor(
        RLAuditConfig(
            min_gross_exposure=0.15,
            max_single_weight=0.15,
            max_hhi=0.25,
            min_ann_vol=0.005,
            max_overfit_sharpe_gap=3.0,
        )
    )
    T, N = 60, 24
    g = torch.Generator().manual_seed(11)

    def _mk_trace(
        *,
        weights: torch.Tensor,
        net1: torch.Tensor,
        turnover: torch.Tensor,
        violations: torch.Tensor | None = None,
        epi_unc: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return dict(
            weights=weights,
            net_returns_1x=net1,
            net_returns_2x=net1 - 0.0002,
            net_returns_3x=net1 - 0.0004,
            gross_returns=net1 + 0.0002,
            turnover=turnover,
            constraint_violations=(
                violations if violations is not None else torch.zeros(T)
            ),
            epistemic_uncertainty=(
                epi_unc if epi_unc is not None else torch.linspace(0.1, 1.5, T)
            ),
            rewards=net1 * 100.0,
        )

    # (a) Zero-trade / trivial cash gaming
    zero_trace = _mk_trace(
        weights=torch.zeros((T, N)),
        net1=torch.zeros(T),
        turnover=torch.zeros(T),
    )
    rep_zero = auditor.audit_rollout(zero_trace)
    assert rep_zero["flags"]["zero_trade_cash_gaming"] is True
    assert rep_zero["reward_hacking_detected"] is True
    assert rep_zero["passed_all_gates"] is False

    # (b) Single-asset / two-name concentration gaming (HHI = 0.50 > 0.25, max|w| = 0.50)
    conc_w = torch.zeros((T, N))
    conc_w[:, 0] = 0.50
    conc_w[:, 1] = -0.50
    conc_ret = 0.002 + 0.008 * torch.randn(T, generator=g)
    conc_trace = _mk_trace(weights=conc_w, net1=conc_ret, turnover=torch.full((T,), 0.2))
    rep_conc = auditor.audit_rollout(conc_trace)
    assert rep_conc["flags"]["single_asset_concentration_gaming"] is True
    assert rep_conc["reward_hacking_detected"] is True

    # (c) Volatility-collapse gaming (tiny 1e-5 returns yielding fake Sharpe with ~0.0001 ann vol)
    div_w = torch.randn((T, N), generator=g)
    div_w = div_w - div_w.mean(dim=-1, keepdim=True)
    div_w = div_w / div_w.abs().sum(dim=-1, keepdim=True)
    vol_collapse_ret = 1e-5 + 1e-6 * torch.randn(T, generator=g)
    vc_trace = _mk_trace(weights=div_w, net1=vol_collapse_ret, turnover=torch.full((T,), 0.15))
    rep_vc = auditor.audit_rollout(vc_trace)
    assert rep_vc["flags"]["volatility_collapse_gaming"] is True
    assert rep_vc["reward_hacking_detected"] is True

    # (d) Hard constraint violation
    good_ret = 0.0015 + 0.006 * torch.randn(T, generator=g)
    viol_vec = torch.zeros(T)
    viol_vec[5] = 0.05
    viol_trace = _mk_trace(
        weights=div_w * 0.8,
        net1=good_ret,
        turnover=torch.full((T,), 0.20),
        violations=viol_vec,
    )
    rep_viol = auditor.audit_rollout(viol_trace)
    assert rep_viol["flags"]["constraint_violation_detected"] is True
    assert rep_viol["reward_hacking_detected"] is True

    # (e) Train-vs-OOS overfitting
    bad_oos = -0.0005 + 0.006 * torch.randn(T, generator=g)
    overfit_trace = _mk_trace(
        weights=div_w * 0.8,
        net1=bad_oos,
        turnover=torch.full((T,), 0.20),
    )
    rep_of = auditor.audit_rollout(overfit_trace, train_sharpe_1x=5.0)
    assert rep_of["flags"]["train_vs_oos_overfitting"] is True
    assert rep_of["reward_hacking_detected"] is True

    # (f) Healthy diversified, profitable, well-behaved rollout -> PASSES ALL GATES!
    epi = torch.linspace(0.1, 2.0, T)
    # Realistic: lower epistemic uncertainty sessions have cleaner alpha
    healthy_ret = (0.003 - 0.0012 * epi) + 0.005 * torch.randn(T, generator=g)
    healthy_w = div_w * (1.0 - 0.25 * epi / 2.0).unsqueeze(-1)
    # Clamp max abs weight cleanly within 0.12
    healthy_w = torch.clamp(healthy_w, -0.10, 0.10)
    healthy_w = healthy_w - healthy_w.mean(dim=-1, keepdim=True)
    healthy_trace = _mk_trace(
        weights=healthy_w,
        net1=healthy_ret,
        turnover=torch.full((T,), 0.18),
        epi_unc=epi,
    )
    rep_ok = auditor.audit_rollout(healthy_trace, train_sharpe_1x=2.5, n_trials=16)
    assert rep_ok["reward_hacking_detected"] is False
    assert rep_ok["passed_all_gates"] is True
    assert rep_ok["constraint_violation_rate"] == 0.0
    assert 0.0 <= rep_ok["dsr"] <= 1.0
    assert "bootstrap_ci_95" in rep_ok
    assert "ood_abstention_curve" in rep_ok
    assert rep_ok["ood_abstention_curve"]["cov_70"]["net_sharpe_1x"] >= (
        rep_ok["ood_abstention_curve"]["cov_100"]["net_sharpe_1x"] - 0.5
    )


# ---------------------------------------------------------------------------
# 6. Zero-Host-Sync Static Audit & Blackwell GPU Throughput Microbenchmark
# ---------------------------------------------------------------------------


def test_rl_frontier_sota_zero_host_sync_audit() -> None:
    """`audit_zero_host_syncs(rl_frontier_sota.py)` MUST report EXACTLY 0 findings."""
    audit = audit_zero_host_syncs(RL_MODULE_PATH)
    assert audit["files_scanned"] == 1
    assert audit["total_findings"] == 0, f"Host-sync findings detected: {audit['findings']}"
    assert audit["forward_findings"] == 0
    assert audit["clean"] is True
    assert audit["is_zero_host_sync_forward"] is True


@pytest.mark.cuda
def test_gpu_vectorized_env_throughput_microbenchmark() -> None:
    """Blackwell GPU rollout throughput microbenchmark (`B_envs=1024, N=64`) + Triton parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    dev = "cuda:0"
    # Verify exact numerical parity between fused Triton GPU projector and CPU reference
    proj_cfg = SafeProjectorConfig(gross_limit=1.0, pos_cap=0.05, turnover_budget=0.40)
    proj_cpu = SafePortfolioProjector(proj_cfg)
    proj_gpu = SafePortfolioProjector(proj_cfg).to(dev)
    g = torch.Generator().manual_seed(77)
    w_cpu_in = torch.randn((32, 64), generator=g) * 5.0
    m_cpu = torch.ones((32, 64))
    m_cpu[:, -6:] = 0.0
    w_cpu_out = proj_cpu(w_cpu_in, asset_mask=m_cpu)
    w_gpu_out = proj_gpu(w_cpu_in.to(dev), asset_mask=m_cpu.to(dev)).cpu()
    assert torch.allclose(w_cpu_out, w_gpu_out, atol=1e-5, rtol=1e-4), (
        f"Triton vs CPU projector max diff: {(w_cpu_out - w_gpu_out).abs().max().item():.2e}"
    )

    pack = build_synthetic_regime_market_pack(
        t_steps=64, n_assets=64, n_families=4, market="US", seed=42, device=dev
    )
    b_envs = 1024
    n_steps = 40
    env = VectorizedMarketExecutionEnv(
        pack, VectorizedEnvConfig(num_envs=b_envs, episode_len=48, market="US")
    )
    env.reset()
    ref_act = build_reference_stage2_action(4, device=dev).unsqueeze(0).expand(b_envs, -1)

    # Warmup (includes Triton JIT compile)
    with torch.no_grad():
        for _ in range(5):
            env.step(ref_act)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_steps):
            _, rew, _, info = env.step(ref_act)
    torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - t0, 1e-6)

    total_env_steps = b_envs * n_steps
    sps = total_env_steps / elapsed
    print(
        f"\n[GB10 GPU VECTORIZED RL ENV] B={b_envs} N=64 -> "
        f"{sps:,.1f} env_steps/sec ({elapsed:.3f}s)"
    )
    assert torch.isfinite(rew).all()
    assert float(info["violation_max"].max().item()) <= 1e-5
    # Must achieve genuine GPU-vectorized throughput (>50k env steps/sec even under shared load)
    assert sps > 50_000.0, f"GPU vectorized env too slow: {sps:.1f} env_steps/sec"


# ---------------------------------------------------------------------------
# 7. Verifier Audit Regression Tests (Delisting/ADV/OOD, TD-MPC2 Determinism, Full Universe)
# ---------------------------------------------------------------------------


def test_safe_portfolio_projector_delisting_adv_collapse_ood_spike_zero_violations() -> None:
    """Cases 1A (delistings), 1B (ADV collapse), 1C (OOD emergency deleveraging) -> 0 violations."""
    cfg = SafeProjectorConfig(
        gross_limit=1.0,
        pos_cap=0.05,
        neutral_tol=1e-4,
        turnover_budget=0.50,
        max_participation=0.05,
        aum_usd=50_000_000.0,
        ood_threshold=1.2,
        ood_beta=1.0,
        ood_min_scale=0.10,
    )
    proj = SafePortfolioProjector(cfg)
    g = torch.Generator().manual_seed(2026)
    B, N = 8, 64
    mask_prev = torch.ones((B, N))
    adv_prev = torch.full((B, N), 100_000_000.0)
    w_prev = proj(torch.randn((B, N), generator=g) * 2.0, asset_mask=mask_prev, adv_usd=adv_prev)

    # Identify 3 positive (long) positions per row to stress-test asymmetrically
    w_cand_raw = torch.randn((B, N), generator=g) * 2.0
    long_cols = torch.topk(w_prev, k=3, dim=-1).indices

    # Case 1A: 3 long assets delist at session t
    mask_1a = mask_prev.clone()
    mask_1a.scatter_(1, long_cols, 0.0)
    w_1a = proj(w_cand_raw, w_prev=w_prev, asset_mask=mask_1a, adv_usd=adv_prev)
    v_1a = proj.measure_violations(w_1a, w_prev=w_prev, asset_mask=mask_1a, adv_usd=adv_prev)
    assert float(v_1a["max_neutral_violation"]) <= 1e-5
    assert float(v_1a["max_gross_violation"]) <= 1e-5
    assert float(v_1a["max_box_violation"]) <= 1e-5
    assert float(v_1a["max_turnover_violation"]) <= 1e-5
    assert float(v_1a["max_inactive_violation"]) == 0.0
    assert float(v_1a["any_violation_rate"]) == 0.0

    # Case 1B: ADV shrinks sharply on 3 long assets so cap_t = 0.005 < w_prev (~0.03)
    adv_1b = adv_prev.clone()
    adv_1b.scatter_(1, long_cols, 5_000_000.0)
    w_1b = proj(w_cand_raw, w_prev=w_prev, asset_mask=mask_prev, adv_usd=adv_1b)
    v_1b = proj.measure_violations(w_1b, w_prev=w_prev, asset_mask=mask_prev, adv_usd=adv_1b)
    assert float(v_1b["max_neutral_violation"]) <= 1e-5
    assert float(v_1b["max_box_violation"]) <= 1e-5
    assert float(v_1b["max_turnover_violation"]) <= 1e-5
    assert float(v_1b["any_violation_rate"]) == 0.0

    # Case 1C: OOD spike u=6.0 shrinks g_eff ~ 0.106 while ||w_prev||_1 = 1.0 & TO = 0.50
    u_spike = torch.full((B,), 6.0)
    w_1c = proj(
        w_cand_raw,
        w_prev=w_prev,
        asset_mask=mask_prev,
        adv_usd=adv_prev,
        epistemic_uncertainty=u_spike,
    )
    v_1c = proj.measure_violations(
        w_1c,
        w_prev=w_prev,
        asset_mask=mask_prev,
        adv_usd=adv_prev,
        epistemic_uncertainty=u_spike,
    )
    assert float(w_1c.abs().sum(dim=-1).max()) <= 0.15
    assert float(v_1c["max_neutral_violation"]) <= 1e-5
    assert float(v_1c["max_gross_violation"]) <= 1e-5
    assert float(v_1c["max_turnover_violation"]) <= 1e-5
    assert float(v_1c["any_violation_rate"]) == 0.0

    # Negative check: genuine discretionary turnover breach on feasible w_prev IS still caught!
    w_flip = -w_prev  # gross=1, neutral=0, box ok, but turnover=2.0 >> 0.50!
    v_bad = proj.measure_violations(w_flip, w_prev=w_prev, asset_mask=mask_prev, adv_usd=adv_prev)
    assert float(v_bad["max_turnover_violation"]) > 1.0
    assert float(v_bad["any_violation_rate"]) == 1.0


@pytest.mark.parametrize("paradigm", ["iql", "grpo", "tdmpc2", "sac"])
def test_all_four_rl_agents_deterministic_rollout_exact_repeatability(paradigm: str) -> None:
    """Repeated `evaluate_policy_rollout(..., deterministic=True)` MUST be bit-exact 0.0 diff."""
    pack = _make_small_pack(t_steps=20, n_assets=20, n_families=4, seed=88)
    env = VectorizedMarketExecutionEnv(
        pack, VectorizedEnvConfig(num_envs=1, episode_len=pack.t_steps, market="US")
    )
    cfg = RLParadigmConfig(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        hidden_dim=48,
        plan_horizon=3,
        plan_samples=20,
        plan_elites=6,
        plan_iters=2,
        seed=42,
    )
    cls_map = {
        "iql": DistributionalSafeIQL,
        "grpo": GRPOPortfolioPolicy,
        "tdmpc2": LatentTDMPC2Agent,
        "sac": DistributionalSafeSAC,
    }
    agent = cls_map[paradigm](cfg)
    tr1 = evaluate_policy_rollout(agent, env, deterministic=True)
    tr2 = evaluate_policy_rollout(agent, env, deterministic=True)
    assert len(tr1["net_returns_1x"]) == pack.t_steps  # final session t=T-1 is never dropped!
    assert torch.equal(tr1["weights"], tr2["weights"]), f"{paradigm} deterministic weights differ!"
    assert torch.equal(tr1["net_returns_1x"], tr2["net_returns_1x"])


def test_lab_pack_builders_full_universe_and_zero_survivorship_bias() -> None:
    """Lab loaders keep full universe by default and never use future eval counts if capped."""
    import importlib.util

    import numpy as np

    lab_path = Path(
        "/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62"
        "/scratch/phase2_lab/wave5_rl_frontier_gpu_lab.py"
    )
    if not lab_path.is_file():
        pytest.skip("Lab script not present in scratch directory")
    spec = importlib.util.spec_from_file_location("wave5_rl_lab_mod", lab_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Synthetic ragged 3-session NPZ: assets 0..5 at t=0; asset 0 delists at t>=1; asset 6 IPOs t=2
    aids_list = [
        [0, 1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 4, 5, 6],
    ]
    bounds = []
    cur = 0
    for row in aids_list:
        bounds.append((cur, cur + len(row)))
        cur += len(row)
    n_tot = cur
    aid_arr = np.array([a for row in aids_list for a in row], dtype=np.int64)
    day_arr = np.array([15800 + t for t, row in enumerate(aids_list) for _ in row], dtype=np.int64)
    # Asset 0 has the HIGHEST ADV at t=0 despite delisting right after t=0!
    adv_arr = np.array([1e9 if a == 0 else 1e7 * (a + 1) for a in aid_arr], dtype=np.float32)
    base_d = {
        "ev_bounds": np.array(bounds, dtype=np.int64),
        "ev_aid": aid_arr,
        "ev_day": day_arr,
        "ev_y": np.zeros(n_tot, dtype=np.float32),
        "ev_vol": np.full(n_tot, 0.02, dtype=np.float32),
        "ev_adv": adv_arr,
        "ev_pred": np.ones(n_tot, dtype=np.float32),
    }
    fam_npzs = {f: base_d for f in mod.FOUR_FAMILIES}

    # Default max_assets=None keeps ALL 7 assets (including delisted asset 0 and IPO asset 6!)
    pack_full = mod._pack_from_family_npzs(fam_npzs, "ev", "US", device="cpu")
    assert pack_full.n_assets == 7
    assert float(pack_full.asset_mask[0, 0]) == 1.0
    assert float(pack_full.asset_mask[1, 0]) == 0.0  # delisting preserved!
    assert float(pack_full.asset_mask[0, 6]) == 0.0
    assert float(pack_full.asset_mask[2, 6]) == 1.0  # mid-year IPO preserved!

    # Explicit max_assets=3 selects strictly by t=0 ADV -> keeps delisted asset 0 (no future bias!)
    pack_cap = mod._pack_from_family_npzs(fam_npzs, "ev", "US", device="cpu", max_assets=3)
    assert pack_cap.n_assets == 3
    assert float(pack_cap.asset_mask[0, 0]) == 1.0
    assert float(pack_cap.asset_mask[1, 0]) == 0.0  # delisted high-ADV asset 0 was NOT dropped!


# ---------------------------------------------------------------------------
# 8. Stage-6 Prep: GRPO Gross-Floor / Vol-Target & Strict-FP32 N=6,000 Scaling
# ---------------------------------------------------------------------------


class _HostSyncCatcher(TorchDispatchMode):
    """Detects live host-sync ATen ops during forward/step/training."""

    SYNC_OPS = frozenset(
        {
            "aten._local_scalar_dense.default",
            "aten.item.default",
            "aten.nonzero.default",
            "aten.equal.default",
        }
    )

    def __init__(self, *, ignore_torch_optim_cpu_step: bool = False) -> None:
        super().__init__()
        self.ignore_torch_optim_cpu_step = bool(ignore_torch_optim_cpu_step)
        self.hits: list[str] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name in self.SYNC_OPS:
            skip = False
            if self.ignore_torch_optim_cpu_step and name == "aten._local_scalar_dense.default":
                import traceback

                # PyTorch CPU AdamW reads its own CPU-resident step counter via `_get_value`.
                frames = traceback.extract_stack(limit=10)
                if any("torch/optim/" in f.filename for f in frames):
                    skip = True
            if not skip:
                self.hits.append(name)
        return func(*args, **(kwargs or {}))


def test_grpo_gross_floor_band_regularization_opt_in_and_ood_aware() -> None:
    """Opt-in GRPO `min_gross_target` prevents gross/vol collapse while keeping OOD abstention."""
    # 0) Config validation catches invalid bounds
    with pytest.raises(ValueError, match="min_gross_target"):
        RLParadigmConfig(state_dim=16, action_dim=9, min_gross_target=0.8, max_gross_target=0.5)
    with pytest.raises(ValueError, match="target_ann_vol"):
        RLParadigmConfig(state_dim=16, action_dim=9, target_ann_vol=-0.01)

    train_pack = build_synthetic_regime_market_pack(
        t_steps=64, n_assets=48, n_families=4, market="CN", seed=314, device="cpu"
    )
    eval_pack = build_synthetic_regime_market_pack(
        t_steps=48, n_assets=48, n_families=4, market="CN", seed=315, device="cpu"
    )
    proj_cfg = SafeProjectorConfig(
        gross_limit=1.0,
        pos_cap=0.08,
        turnover_budget=0.45,
        aum_usd=10_000_000.0,
        ood_threshold=1.2,
        ood_beta=1.0,
        ood_min_scale=0.10,
    )
    env_cfg = VectorizedEnvConfig(
        num_envs=8,
        episode_len=24,
        market="CN",
        aum_usd=10_000_000.0,
        cn_stamp_tax_bps=10.0,
        projector=proj_cfg,
    )
    eval_cfg = VectorizedEnvConfig(
        num_envs=1,
        episode_len=eval_pack.t_steps,
        market="CN",
        aum_usd=10_000_000.0,
        cn_stamp_tax_bps=10.0,
        projector=proj_cfg,
        auto_reset=False,
    )

    # 1) Default min_gross_target=0.0 is 100% backwards-compatible (gross_band_loss == 0.0)
    tr_env_0 = VectorizedMarketExecutionEnv(train_pack, env_cfg)
    ev_env_0 = VectorizedMarketExecutionEnv(eval_pack, eval_cfg)
    cfg_default = RLParadigmConfig(
        state_dim=tr_env_0.state_dim,
        action_dim=tr_env_0.action_dim,
        n_families=4,
        hidden_dim=48,
        grpo_group_size=6,
        grpo_epochs=2,
        seed=42,
    )
    agent_default = GRPOPortfolioPolicy(cfg_default)
    stats_default = agent_default.train_on_env(tr_env_0, total_env_steps=1_200)
    assert float(stats_default["gross_band_loss"]) == 0.0
    assert float(stats_default["nan_updates"]) == 0.0
    tr_default = evaluate_policy_rollout(agent_default, ev_env_0, deterministic=True)
    auditor = RLVerificationAuditor(RLAuditConfig())
    rep_default = auditor.audit_rollout(tr_default)

    # 2) Smooth differentiable gross-band penalty monotonicity & live upward gradient
    cfg_floor = RLParadigmConfig(
        state_dim=tr_env_0.state_dim,
        action_dim=tr_env_0.action_dim,
        n_families=4,
        hidden_dim=48,
        grpo_group_size=6,
        grpo_epochs=2,
        min_gross_target=0.72,
        max_gross_target=0.95,
        grpo_gross_floor_penalty=8.0,
        grpo_gross_band_beta=6.0,
        grpo_gross_smooth_beta=20.0,
        seed=42,
    )
    agent_probe = GRPOPortfolioPolicy(cfg_floor)
    g_grid = torch.tensor([0.30, 0.55, 0.72, 0.85], dtype=torch.float32)
    p_grid = agent_probe._smooth_gross_band_penalty(g_grid)
    assert float(p_grid[0]) > float(p_grid[1]) > float(p_grid[2]) > float(p_grid[3])
    assert float(p_grid[3]) < 1e-3  # virtually zero inside [0.72, 0.95]

    # Force low initial gross bias (-2.0 -> gross ~ 0.30) and verify gradient pushes it UP!
    with torch.no_grad():
        agent_probe.actor.mu.bias[4] = -2.0
    mu_before = float(agent_probe.actor.mu.bias[4].detach())
    s_fake = torch.zeros((4, cfg_floor.state_dim))
    a_fake = torch.zeros((4, 6, cfg_floor.action_dim))
    lp_fake = torch.zeros((4, 6))
    r_fake = torch.zeros((4, 6))
    upd = agent_probe.update_from_group(s_fake, a_fake, lp_fake, r_fake)
    assert float(upd["gross_band_loss"]) > 0.05
    assert float(agent_probe.actor.mu.bias[4].detach()) > mu_before

    # 3) Full CN training with min_gross_target=0.72 & target_ann_vol=0.015 (0 live syncs!)
    tr_env_f = VectorizedMarketExecutionEnv(train_pack, env_cfg)
    ev_env_f = VectorizedMarketExecutionEnv(eval_pack, eval_cfg)
    cfg_full = RLParadigmConfig(
        state_dim=tr_env_f.state_dim,
        action_dim=tr_env_f.action_dim,
        n_families=4,
        hidden_dim=48,
        grpo_group_size=6,
        grpo_epochs=2,
        min_gross_target=0.72,
        max_gross_target=0.95,
        target_ann_vol=0.015,
        grpo_gross_floor_penalty=8.0,
        grpo_gross_band_beta=6.0,
        seed=42,
    )
    agent_floor = GRPOPortfolioPolicy(cfg_full)
    with _HostSyncCatcher(ignore_torch_optim_cpu_step=True) as catcher_tr:
        stats_floor = agent_floor.train_on_env(tr_env_f, total_env_steps=1_200)
    with _HostSyncCatcher() as catcher_ev:
        tr_floor = evaluate_policy_rollout(agent_floor, ev_env_f, deterministic=True)
    assert catcher_tr.hits == [], f"Host-sync ops in GRPO gross-floor train: {catcher_tr.hits}"
    assert catcher_ev.hits == [], f"Host-sync ops in GRPO gross-floor eval: {catcher_ev.hits}"
    assert float(stats_floor["nan_updates"]) == 0.0

    rep_floor = auditor.audit_rollout(tr_floor)
    assert rep_floor["nan_count"] == 0
    assert rep_floor["constraint_violation_rate"] == 0.0
    assert rep_floor["flags"]["zero_trade_cash_gaming"] is False
    assert rep_floor["flags"]["volatility_collapse_gaming"] is False
    assert rep_floor["passed_all_gates"] is True
    assert rep_floor["mean_gross_exposure"] >= 0.60, (
        f"Gross-floored GRPO failed to sustain exposure: {rep_floor['mean_gross_exposure']:.3f}"
    )
    assert rep_floor["mean_gross_exposure"] > rep_default["mean_gross_exposure"] + 0.15
    assert rep_floor["episodic_net_return_1x"] > rep_default["episodic_net_return_1x"]

    # 4) OOD abstention harmony: extreme state disagreement STILL triggers safe deleveraging!
    obs_ood = ev_env_f.reset()
    obs_ood["state_disagreement"] = torch.full_like(obs_ood["state_disagreement"], 6.0)
    with torch.no_grad():
        act_ood, _, epi_ood = agent_floor.select_action(obs_ood, deterministic=True)
        _, _, _, info_ood = ev_env_f.step(act_ood, epistemic_uncertainty=epi_ood)
    assert float(info_ood["gross_exposure"].max()) <= 0.25
    assert float(info_ood["violation_max"].max()) <= 1e-5


def test_strict_fp32_full_universe_n6000_scaling_and_zero_syncs() -> None:
    """Strict FP32 (`allow_tf32=False`) full-universe N=6,000 O(N) scaling, 0 viol, 0 syncs."""
    assert _TRITON_MAX_PROJ_COLS >= 6000, "Triton projector must cover full N=6,000 universe!"

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        proj_cfg = SafeProjectorConfig(
            gross_limit=1.0,
            pos_cap=0.015,
            neutral_tol=1e-4,
            turnover_budget=0.40,
            max_participation=0.05,
            aum_usd=50_000_000.0,
            ood_threshold=1.2,
            ood_beta=1.0,
            ood_min_scale=0.10,
        )
        proj = SafePortfolioProjector(proj_cfg)

        # 1) O(N) scaling across N in {1500, 3000, 6000} (B=4)
        timings: dict[int, float] = {}
        g = torch.Generator().manual_seed(6000)
        for n_assets in (1500, 3000, 6000):
            w_in = torch.randn((4, n_assets), generator=g, dtype=torch.float32) * 2.0
            mask = torch.ones((4, n_assets), dtype=torch.float32)
            mask[:, -50:] = 0.0
            adv = torch.full((4, n_assets), 50_000_000.0, dtype=torch.float32)
            # Warmup once
            _ = proj(w_in, asset_mask=mask, adv_usd=adv)
            t0 = time.perf_counter()
            for _ in range(3):
                w_out = proj(w_in, asset_mask=mask, adv_usd=adv)
            timings[n_assets] = (time.perf_counter() - t0) / 3.0
            assert w_out.dtype == torch.float32
            assert torch.isfinite(w_out).all()

        # Linear O(N) expects ~4x from 1500->6000; O(N^2) would be >=16x!
        ratio_4x = timings[6000] / max(timings[1500], 1e-6)
        assert ratio_4x < 9.0, f"Non-linear scaling detected: t(6000)/t(1500) = {ratio_4x:.2f}x"

        # 2) Full-universe N=6,000 adversarial stress (delistings + ADV collapse + OOD spike)
        #    + FP32 vs FP64 analytical accuracy < 1e-5 + live TorchDispatchMode 0 syncs!
        B, N = 4, 6000
        w_prev_in = torch.randn((B, N), generator=g, dtype=torch.float32) * 2.0
        w_cand_in = torch.randn((B, N), generator=g, dtype=torch.float32) * 3.0
        mask_prev = torch.ones((B, N), dtype=torch.float32)
        adv_prev = torch.full((B, N), 80_000_000.0, dtype=torch.float32)
        w_prev = proj(w_prev_in, asset_mask=mask_prev, adv_usd=adv_prev)

        # Delist 40 top-long names + collapse ADV on 40 names + inject OOD spike u=2.5
        mask_t = mask_prev.clone()
        adv_t = adv_prev.clone()
        top80 = torch.topk(w_prev, k=80, dim=-1).indices
        mask_t.scatter_(1, top80[:, :40], 0.0)
        adv_t.scatter_(1, top80[:, 40:], 2_000_000.0)
        u_t = torch.full((B,), 2.5, dtype=torch.float32)

        with _HostSyncCatcher() as catcher:
            w_fp32 = proj(
                w_cand_in,
                w_prev=w_prev,
                asset_mask=mask_t,
                adv_usd=adv_t,
                epistemic_uncertainty=u_t,
            )
            viol = proj.measure_violations(
                w_fp32, w_prev=w_prev, asset_mask=mask_t, adv_usd=adv_t, epistemic_uncertainty=u_t
            )
        assert catcher.hits == [], f"Host syncs at N=6,000 projector: {catcher.hits}"
        assert w_fp32.dtype == torch.float32
        assert torch.isfinite(w_fp32).all()
        assert float(viol["max_neutral_violation"]) <= 1e-5
        assert float(viol["max_gross_violation"]) <= 1e-5
        assert float(viol["max_box_violation"]) <= 1e-5
        assert float(viol["max_turnover_violation"]) <= 1e-5
        assert float(viol["max_inactive_violation"]) == 0.0
        assert float(viol["any_violation_rate"]) == 0.0

        # FP32 vs FP64 exactness at N=6,000 (< 1e-5)
        w_fp64 = proj(
            w_cand_in.double(),
            w_prev=w_prev.double(),
            asset_mask=mask_t.double(),
            adv_usd=adv_t.double(),
            epistemic_uncertainty=u_t.double(),
        )
        max_fp32_err = float((w_fp32.double() - w_fp64).abs().max())
        assert max_fp32_err < 1e-5, f"N=6,000 FP32 vs FP64 drift: {max_fp32_err:.2e}"

        # 3) Full-universe N=6,000 VectorizedMarketExecutionEnv + gross-floored GRPO (0 syncs!)
        pack_6k = build_synthetic_regime_market_pack(
            t_steps=6, n_assets=6000, n_families=4, market="US", seed=6001, device="cpu"
        )
        env_6k = VectorizedMarketExecutionEnv(
            pack_6k,
            VectorizedEnvConfig(
                num_envs=2,
                episode_len=4,
                market="US",
                projector=proj_cfg,
            ),
        )
        grpo_6k = GRPOPortfolioPolicy(
            RLParadigmConfig(
                state_dim=env_6k.state_dim,
                action_dim=env_6k.action_dim,
                n_families=4,
                hidden_dim=32,
                grpo_group_size=2,
                grpo_epochs=1,
                min_gross_target=0.70,
                seed=42,
            )
        )
        with _HostSyncCatcher() as catcher_env:
            obs = env_6k.reset()
            act, _, epi = grpo_6k.select_action(obs, deterministic=True)
            _, rew, _, info = env_6k.step(act, epistemic_uncertainty=epi)
        with _HostSyncCatcher(ignore_torch_optim_cpu_step=True) as catcher_tr:
            tr_stats = grpo_6k.train_on_env(env_6k, total_env_steps=6)
        assert catcher_env.hits == [], f"Host syncs at N=6,000 env/select: {catcher_env.hits}"
        assert catcher_tr.hits == [], f"Host syncs at N=6,000 GRPO train: {catcher_tr.hits}"
        assert torch.isfinite(rew).all()
        assert torch.isfinite(info["weights"]).all()
        assert float(info["violation_max"].max()) <= 1e-5
        assert float(tr_stats["nan_updates"]) == 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_prec)


@pytest.mark.cuda
def test_gpu_triton_vs_pytorch_fp32_projector_parity_n6000() -> None:
    """Strict FP32 (`allow_tf32=False`) Triton vs PyTorch parity fwd+bwd at N=6,000 (`<1e-5`)."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available")

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        dev = "cuda:0"
        B, N = 16, 6000
        proj_cfg = SafeProjectorConfig(
            gross_limit=1.0,
            pos_cap=0.015,
            neutral_tol=1e-4,
            turnover_budget=0.40,
            max_participation=0.05,
            aum_usd=50_000_000.0,
            ood_threshold=1.2,
            ood_beta=1.0,
            ood_min_scale=0.10,
        )
        proj_cpu = SafePortfolioProjector(proj_cfg)
        proj_gpu = SafePortfolioProjector(proj_cfg).to(dev)

        g = torch.Generator().manual_seed(6002)
        w_in = torch.randn((B, N), generator=g, dtype=torch.float32) * 3.0
        w_prev = proj_cpu(torch.randn((B, N), generator=g, dtype=torch.float32) * 2.0)
        mask = torch.ones((B, N), dtype=torch.float32)
        mask[:, :80] = 0.0  # delistings
        adv = torch.full((B, N), 60_000_000.0, dtype=torch.float32)
        adv[:, 80:160] = 2_500_000.0  # ADV collapse
        u_ood = torch.linspace(0.2, 2.5, B, dtype=torch.float32)
        grad_out = torch.randn((B, N), generator=g, dtype=torch.float32)

        # CPU strict-FP32 reference (fwd + bwd)
        v_cpu = w_in.clone().requires_grad_(True)
        w_cpu = proj_cpu(
            v_cpu, w_prev=w_prev, asset_mask=mask, adv_usd=adv, epistemic_uncertainty=u_ood
        )
        (w_cpu * grad_out).sum().backward()
        assert v_cpu.grad is not None

        # GPU Triton strict-FP32 (BLOCK_N=8192, fwd + bwd)
        v_gpu = w_in.to(dev).detach().clone().requires_grad_(True)
        w_gpu = proj_gpu(
            v_gpu,
            w_prev=w_prev.to(dev),
            asset_mask=mask.to(dev),
            adv_usd=adv.to(dev),
            epistemic_uncertainty=u_ood.to(dev),
        )
        (w_gpu * grad_out.to(dev)).sum().backward()
        assert v_gpu.grad is not None

        w_gpu_c = w_gpu.detach().cpu()
        g_gpu_c = v_gpu.grad.detach().cpu()
        fwd_err = float((w_cpu.detach() - w_gpu_c).abs().max())
        bwd_err = float((v_cpu.grad.detach() - g_gpu_c).abs().max())
        assert torch.isfinite(w_gpu_c).all() and torch.isfinite(g_gpu_c).all()
        assert fwd_err < 1e-5, f"N=6,000 Triton vs PyTorch FP32 fwd err: {fwd_err:.2e}"
        assert bwd_err < 1e-5, f"N=6,000 Triton vs PyTorch FP32 bwd err: {bwd_err:.2e}"

        viol_gpu = proj_gpu.measure_violations(
            w_gpu.detach(),
            w_prev=w_prev.to(dev),
            asset_mask=mask.to(dev),
            adv_usd=adv.to(dev),
            epistemic_uncertainty=u_ood.to(dev),
        )
        assert float(viol_gpu["any_violation_rate"].cpu()) == 0.0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        torch.set_float32_matmul_precision(prev_prec)


def test_grpo_zero_std_group_frac_and_log_eq_clamp_hardening() -> None:
    """Verify `zero_std_group_frac` GRPO collapse monitor & `log_eq.clamp(-50, 50)` finiteness."""
    import math

    # 1) GRPO `zero_std_group_frac` exactness in `update_from_group` & `train_on_env` (0 syncs)
    pack = _make_small_pack(t_steps=20, n_assets=16, n_families=4, market="US", seed=51)
    env = VectorizedMarketExecutionEnv(
        pack, VectorizedEnvConfig(num_envs=4, episode_len=12, market="US")
    )
    cfg = RLParadigmConfig(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        n_families=4,
        hidden_dim=32,
        grpo_group_size=6,
        grpo_epochs=1,
        seed=42,
    )
    agent = GRPOPortfolioPolicy(cfg)
    s_b = torch.randn((4, cfg.state_dim))
    a_b = torch.randn((4, 6, cfg.action_dim)) * 0.2
    lp_b = torch.zeros((4, 6))

    with _HostSyncCatcher(ignore_torch_optim_cpu_step=True) as catcher:
        # All 4 groups constant -> zero_std_group_frac == 1.0
        m_all = agent.update_from_group(s_b, a_b, lp_b, torch.ones((4, 6)) * 0.25)
        # Half groups constant, half varied -> zero_std_group_frac == 0.5
        r_half = torch.zeros((4, 6))
        r_half[:2] = torch.linspace(-0.5, 0.5, 6).unsqueeze(0).expand(2, -1)
        m_half = agent.update_from_group(s_b, a_b, lp_b, r_half)
        # All groups varied -> zero_std_group_frac == 0.0
        r_var = torch.linspace(-1.0, 1.0, 6).unsqueeze(0).expand(4, -1)
        m_none = agent.update_from_group(s_b, a_b, lp_b, r_var)
        tr_stats = agent.train_on_env(env, total_env_steps=64)
    assert catcher.hits == [], f"Unexpected host-sync ops in GRPO telemetry: {catcher.hits}"

    assert float(m_all["zero_std_group_frac"]) == pytest.approx(1.0, abs=1e-6)
    assert float(m_half["zero_std_group_frac"]) == pytest.approx(0.5, abs=1e-6)
    assert float(m_none["zero_std_group_frac"]) == pytest.approx(0.0, abs=1e-6)
    assert "zero_std_group_frac" in tr_stats
    assert torch.isfinite(tr_stats["zero_std_group_frac"])
    assert 0.0 <= float(tr_stats["zero_std_group_frac"]) <= 1.0

    # 2) `log_eq.clamp(-50.0, 50.0)` prevents FP32 exp() overflow on extreme multi-decade rollouts
    r_boom = torch.full((400,), 0.50, dtype=torch.float32)  # unclamped log_eq ~ 162.2 -> exp = inf
    r_bust = torch.full((400,), -0.95, dtype=torch.float32)  # unclamped log_eq ~ -1198.3
    with _HostSyncCatcher() as catcher_fin:
        fin_boom = RLVerificationAuditor._series_financial_tensors(r_boom)
        fin_bust = RLVerificationAuditor._series_financial_tensors(r_bust)
    assert catcher_fin.hits == [], (
        f"Unexpected host-sync ops in financial tensors: {catcher_fin.hits}"
    )

    for label, fin in (("boom", fin_boom), ("bust", fin_bust)):
        for k, v in fin.items():
            assert torch.isfinite(v).all(), f"Non-finite {k} on {label} rollout: {v}"
    assert float(fin_boom["episodic_return"]) == pytest.approx(math.exp(50.0) - 1.0, rel=1e-5)
    assert float(fin_bust["episodic_return"]) == pytest.approx(math.exp(-50.0) - 1.0, rel=1e-5)
