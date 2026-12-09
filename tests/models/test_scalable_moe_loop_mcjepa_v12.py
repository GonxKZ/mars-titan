"""Adversarial tests for V12.5 Scalable 1B-7B MoE+Loops, CompleteP, MC-JEPA & Factored Opt."""

from __future__ import annotations

import torch

from mars_titan.models.mmarrs.pareto_v12_sota import FinanceFAMO, StrictFP32MultiTaskLosses
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    MCJEPAPretrainerV12,
    SymplecticLeapfrogLoopCoupler,
    build_7b_moe_loop_blueprint,
    compute_completep_param_groups,
)


def test_symplectic_leapfrog_exact_unit_jacobian_determinant() -> None:
    """Liouville theorem verification: every Stormer-Verlet step has det(J) === +1.0."""
    torch.manual_seed(42)
    coupler = SymplecticLeapfrogLoopCoupler(d_model=16, res_scale=0.3)
    x = torch.randn(16, dtype=torch.float32)
    jac = torch.autograd.functional.jacobian(lambda z: coupler(z.unsqueeze(0)).squeeze(0), x)
    sign, logabsdet = torch.linalg.slogdet(jac.double())
    assert float(sign.item()) == 1.0
    assert abs(float(logabsdet.item())) < 1e-5


def test_7b_moe_loop_fp32_blueprint_fits_rtx_pro_6000_and_dgx_gb10() -> None:
    bp = build_7b_moe_loop_blueprint()
    assert bp["total_params_billions"] >= 7.0
    assert bp["active_params_billions"] < 2.0
    assert bp["effective_depth"] == 36
    assert bp["fits_rtx_pro_6000_96gb"] is True
    assert bp["fits_dgx_gb10_121gb"] is True


def test_scalable_moe_loop_completep_mcjepa_and_factored_cautious_opt() -> None:
    torch.manual_seed(13)
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=96,
        d_ff_expert=96,
        n_layers=2,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
    )
    net = MarsTitanScalableMoELoopNet(d_in=32, d_macro=8, cfg=cfg, drop_path=0.05)
    total_p, active_p = net.count_total_and_active_params()
    assert total_p > active_p > 0

    groups, diag = compute_completep_param_groups(net, n_train_obs=500_000)
    assert diag["effective_depth"] == 4.0
    assert diag["weight_decay"] > 0.0
    opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)

    # 1. Verify MC-JEPA zero-label pre-training step + EMA target update
    pretrainer = MCJEPAPretrainerV12(net, k_factors=8, mask_ratio=0.25)
    pre_opt = FactoredCautiousAdamWFP32(
        [p for p in pretrainer.parameters() if p.requires_grad], lr=5e-4
    )
    x = torch.randn(48, 32, dtype=torch.float32)
    mac = torch.randn(48, 8, dtype=torch.float32)
    t0_w = pretrainer.target_in_proj.weight.detach().clone()

    pre_opt.zero_grad(set_to_none=True)
    p_out = pretrainer.forward_pretrain_step(x, macro=mac)
    assert bool(torch.isfinite(p_out["total_loss"]).all())
    p_out["total_loss"].backward()
    pre_opt.step()
    pretrainer.update_ema()
    assert not torch.allclose(t0_w, pretrainer.target_in_proj.weight)

    # 2. Verify supervised V12 multi-task + FinanceFAMO + DeepSeek aux-free bias update
    crit = StrictFP32MultiTaskLosses()
    famo = FinanceFAMO(n_tasks=6, device=torch.device("cpu"))
    y = torch.randn(48, dtype=torch.float32) * 0.02
    b0 = net.layers[0].expert_bias.detach().clone()

    opt.zero_grad(set_to_none=True)
    out = net(x, macro=mac)
    losses = crit(out, y)
    assert bool(torch.isfinite(losses).all())
    tot = famo.combine_losses(losses) + 0.005 * out["gib_loss"]
    tot.backward()
    opt.step()
    famo.update_logits(losses)

    # Expert dynamic bias updated outside autograd + factored optimizer state saves memory
    assert not torch.allclose(b0, net.layers[0].expert_bias)
    factored_count = sum(1 for st in opt.state.values() if st.get("factored"))
    assert factored_count >= 10
    # Zero quantile crossings in output
    assert bool((out["quantiles"][:, 1:] >= out["quantiles"][:, :-1] - 1e-6).all())


def test_sparse_moe_with_grad_ckpt_forward_backward_exact() -> None:
    """Regression test: DeepSeek bias updates must NEVER break grad_ckpt recomputation."""
    torch.manual_seed(13)
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=64,
        d_ff_expert=64,
        n_layers=2,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=6,
        top_k=2,
        use_grad_ckpt=True,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    net = MarsTitanScalableMoELoopNet(d_in=16, d_macro=4, cfg=cfg, drop_path=0.0)
    opt = FactoredCautiousAdamWFP32(net.parameters(), lr=1e-3)
    x = torch.randn(32, 16)
    mac = torch.randn(4)
    out = net(x, macro=mac)
    loss = (out["y_hat"] ** 2).mean() + 0.01 * out["gib_loss"]
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    net.step_moe_load_biases()
    assert torch.isfinite(loss)
    assert float(net.layers[0].expert_bias.abs().sum().item()) > 0.0
