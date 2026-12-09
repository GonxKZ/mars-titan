"""Adversarial unit tests for MARS-TITAN V12.6 Orthogonal Dual-Path Symplectic MoE Net."""

from __future__ import annotations

import torch

from mars_titan.models.mmarrs.dual_path_orthogonal_symplectic_v12_6 import (
    OrthogonalDualPathSymplecticNet,
    dualpath_linear_aux_loss,
    get_dualpath_param_groups,
)
from mars_titan.models.mmarrs.pareto_v12_sota import StrictFP32MultiTaskLosses
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import CompletePScalingLawConfig


def test_exact_gram_schmidt_orthogonality_and_causal_prefix_invariance() -> None:
    torch.manual_seed(42)
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=64,
        d_ff_expert=64,
        n_layers=2,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
        use_symplectic_loop=True,
        use_fisher_shrinkage=True,
    )
    net = OrthogonalDualPathSymplecticNet(d_in=20, d_macro=6, cfg=cfg, d_mem_proj=16, drop_path=0.0)
    net.eval()

    # Modify session 5 drastically in run B and verify sessions 0..4 match BIT-EXACT!
    sessions_a = [
        (torch.randn(32, 20), torch.randn(6), torch.arange(32, dtype=torch.int64)) for _ in range(6)
    ]
    sessions_b = list(sessions_a[:5]) + [
        (torch.randn(32, 20) * 50.0, torch.randn(6) * 50.0, torch.arange(32, dtype=torch.int64))
    ]

    bank_a = net.init_memory_bank()
    outs_a = []
    with torch.no_grad():
        for x, mac, aid in sessions_a:
            out = net(x, macro=mac, asset_ids=aid, mem_bank=bank_a)
            outs_a.append(out["y_hat"].clone())
            # Exact Gram-Schmidt orthogonality check: <y_lin, alpha_perp> == 0!
            dot = float(torch.dot(out["y_lin"], out["alpha_perp"]).item())
            assert abs(dot) < 1e-5, f"Non-orthogonal dual path: dot={dot}"
            # Quantile monotonicity check
            diffs = out["quantiles"][:, 1:] - out["quantiles"][:, :-1]
            assert bool((diffs >= -1e-6).all().item())

    bank_b = net.init_memory_bank()
    with torch.no_grad():
        for idx in range(5):
            x, mac, aid = sessions_b[idx]
            out_b = net(x, macro=mac, asset_ids=aid, mem_bank=bank_b)
            torch.testing.assert_close(out_b["y_hat"], outs_a[idx], atol=0.0, rtol=0.0)


def test_dualpath_training_step_finite_strict_fp32() -> None:
    torch.manual_seed(7)
    cfg = CompletePScalingLawConfig(
        d_model=64,
        d_ff_shared=64,
        d_ff_expert=64,
        n_layers=2,
        n_loops=2,
        n_shared_experts=1,
        n_routed_experts=4,
        top_k=2,
    )
    net = OrthogonalDualPathSymplecticNet(d_in=16, d_macro=4, cfg=cfg, d_mem_proj=8)
    groups = get_dualpath_param_groups(net)
    opt = torch.optim.AdamW(groups)
    crit = StrictFP32MultiTaskLosses()
    bank = net.init_memory_bank()

    x = torch.randn(40, 16)
    mac = torch.randn(4)
    aid = torch.arange(40, dtype=torch.int64)
    y = 0.01 * x[:, 0] + 0.01 * torch.randn(40)

    out = net(x, macro=mac, asset_ids=aid, mem_bank=bank)
    loss = (
        crit(out, y).mean()
        + 0.5 * dualpath_linear_aux_loss(out["y_lin"], y)
        + 0.005 * out["gib_loss"]
    )
    assert torch.isfinite(loss)
    loss.backward()
    opt.step()
    tot, act = net.count_total_and_active_params()
    assert tot > act > 0
