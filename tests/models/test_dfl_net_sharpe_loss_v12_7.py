"""Unit tests for MARS-TITAN V12.7 Decision-Focused Differentiable Net-Sharpe Loss."""

from __future__ import annotations

import torch

from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (
    DecisionFocusedNetSharpeLoss,
    differentiable_asset_turnover,
    differentiable_factor_neutralize_fp32,
)


def test_dfl_factor_neutralize_shift_invariant_and_orthogonal() -> None:
    torch.manual_seed(42)
    p = torch.randn(64, dtype=torch.float32)
    exp = torch.randn(64, 4, dtype=torch.float32)
    r1 = differentiable_factor_neutralize_fp32(p, exp, ridge_lambda=0.0)
    r2 = differentiable_factor_neutralize_fp32(p + 123.45, exp, ridge_lambda=0.0)
    torch.testing.assert_close(r1, r2, atol=1e-5, rtol=1e-5)
    assert abs(float(r1.mean().item())) < 1e-5
    # With ridge_lambda=0, residuals are exact orthogonal to exposures!
    assert float((exp.T @ r1).abs().max().item()) < 1e-4


def test_dfl_net_sharpe_loss_backpropagates_cleanly_through_turnover() -> None:
    torch.manual_seed(7)
    lin = torch.nn.Linear(12, 1)
    dfl = DecisionFocusedNetSharpeLoss(cost_rate=0.0020, neutralize_factors=True)
    preds, ys, aids, exps = [], [], [], []
    for t in range(8):
        x = torch.randn(40, 12)
        y = 0.015 * x[:, 0] + 0.01 * torch.randn(40)
        aid = torch.arange(t, t + 40, dtype=torch.int64)  # shifting asset universe!
        exp = torch.randn(40, 4)
        preds.append(lin(x).squeeze(-1))
        ys.append(y)
        aids.append(aid)
        exps.append(exp)

    out = dfl.forward_window(preds, ys, aids, exps)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    assert lin.weight.grad is not None
    assert bool(torch.isfinite(lin.weight.grad).all().item())
    assert float(lin.weight.grad.abs().sum().item()) > 0.0

    # Verify exact turnover on identical weights = 0.0
    w = torch.tensor([0.25, -0.25, 0.25, -0.25])
    a = torch.tensor([10, 20, 30, 40])
    assert abs(float(differentiable_asset_turnover(w, a, w, a).item())) < 1e-6
