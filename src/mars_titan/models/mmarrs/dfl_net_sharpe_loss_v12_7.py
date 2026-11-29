"""Decision-Focused End-to-End Differentiable Net-Sharpe & Turnover Loss (MARS-TITAN V12.7).

Bridges the classic Loss-Metric Mismatch between pure ranking/MSE objectives and live institutional
portfolio performance (`Net Sharpe 1x/2x/3x`, `CAGR`, `Sortino`, `Profit Factor`, `Calmar`,
`MaxDD`, `Win Rate`, `Expectancy`, `Jensen's Alpha`, `Turnover`):

Given a chronological window of consecutive training sessions `t = 1..W`:
  1. Applies differentiable time-t cross-sectional factor neutralization to alpha predictions
     `a_t = Neutralize_t(y_hat_t, exp_t)` (unpenalized intercept ridge projection, zero lookahead).
  2. Maps neutralized alpha to exact unit-L1 dollar-neutral portfolio weights:
       `w_t = (a_t - mean(a_t)) / (sum(|a_t - mean(a_t)|) + eps)`.
  3. Computes exact asset-aligned differentiable turnover between consecutive sessions `t-1 -> t`
     using `asset_ids` overlap + exited/entered asset legs (`TO_t = sum |w_{i,t} - w_{i,t-1}|`).
  4. Computes exact differentiable net portfolio return `r_t = <w_t, y_t> - c_cost * TO_t`.
  5. Minimizes:
       L_DFL = -Sharpe(r_{1..W}) - sortino_w * Sortino(r_{1..W}) - ret_w * mean(r_{1..W})
     backpropagating directly through transaction costs, turnover inertia, and portfolio variance!

Strict IEEE FP32 (zero autocast, zero lookahead across sessions).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


def differentiable_factor_neutralize_fp32(
    pred: torch.Tensor,
    exposures: torch.Tensor | None,
    *,
    ridge_lambda: float = 1.0,
) -> torch.Tensor:
    """Differentiable time-t ridge factor neutralization with unpenalized intercept (FP32)."""
    p = pred.float()
    p = p - p.mean()
    n = int(p.shape[0])
    if exposures is None or exposures.ndim != 2 or int(exposures.shape[0]) != n or n < 8:
        return p
    x = torch.nan_to_num(exposures.float(), nan=0.0, posinf=0.0, neginf=0.0)
    ones = torch.ones((n, 1), device=p.device, dtype=torch.float32)
    x_aug = torch.cat([ones, x], dim=-1)  # [N, K+1]
    k = int(x_aug.shape[1])
    pen = ridge_lambda * torch.eye(k, device=p.device, dtype=torch.float32)
    pen[0, 0] = 0.0  # Unpenalized intercept guarantees exact shift invariance
    gram = x_aug.T @ x_aug + pen
    rhs = x_aug.T @ p
    beta = torch.linalg.solve(gram, rhs)
    resid = p - x_aug @ beta
    return resid - resid.mean()


def differentiable_unit_l1_weights(alpha: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Exact differentiable dollar-neutral unit-L1 portfolio weights."""
    a = alpha.float()
    a_dm = a - a.mean()
    l1 = a_dm.abs().sum().clamp_min(eps)
    return a_dm / l1


def differentiable_asset_turnover(
    w_curr: torch.Tensor,
    aid_curr: torch.Tensor,
    w_prev: torch.Tensor | None,
    aid_prev: torch.Tensor | None,
) -> torch.Tensor:
    """Exact differentiable asset-aligned two-way turnover between consecutive sessions."""
    if w_prev is None or aid_prev is None or w_prev.numel() == 0:
        return w_curr.abs().sum()

    # Align on exact integer asset_ids (sorted searchsorted on GPU/CPU with zero Python loops!)
    order_p = torch.argsort(aid_prev)
    aid_p_s = aid_prev[order_p]
    w_p_s = w_prev[order_p]

    idx = torch.searchsorted(aid_p_s, aid_curr)
    idx_c = idx.clamp(max=max(int(aid_p_s.numel()) - 1, 0))
    matched = aid_p_s[idx_c] == aid_curr
    w_prev_aligned = torch.where(matched, w_p_s[idx_c], torch.zeros_like(w_curr))
    active_to = (w_curr - w_prev_aligned).abs().sum()

    # Exited assets present in prev but absent in curr
    order_c = torch.argsort(aid_curr)
    aid_c_s = aid_curr[order_c]
    idx_ex = torch.searchsorted(aid_c_s, aid_prev)
    idx_ex_c = idx_ex.clamp(max=max(int(aid_c_s.numel()) - 1, 0))
    still_in = aid_c_s[idx_ex_c] == aid_prev
    exited_to = torch.where(still_in, torch.zeros_like(w_prev), w_prev.abs()).sum()
    return active_to + exited_to


class DecisionFocusedNetSharpeLoss(nn.Module):
    """End-to-end differentiable portfolio Net-Sharpe + Sortino + Mean-Return DFL loss."""

    def __init__(
        self,
        *,
        cost_rate: float = 0.0018,
        sortino_weight: float = 0.35,
        return_weight: float = 25.0,
        neutralize_factors: bool = True,
    ) -> None:
        super().__init__()
        self.cost_rate = float(cost_rate)
        self.sortino_weight = float(sortino_weight)
        self.return_weight = float(return_weight)
        self.neutralize_factors = bool(neutralize_factors)

    def forward_window(
        self,
        preds: Sequence[torch.Tensor],
        targets: Sequence[torch.Tensor],
        asset_ids: Sequence[torch.Tensor],
        exposures: Sequence[torch.Tensor | None],
        masks: Sequence[torch.Tensor | None] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute differentiable net-return trajectory & Sharpe/Sortino loss over a window."""
        net_rets: list[torch.Tensor] = []
        turnovers: list[torch.Tensor] = []
        w_prev: torch.Tensor | None = None
        aid_prev: torch.Tensor | None = None

        for i in range(len(preds)):
            p = preds[i].float()
            y = targets[i].float()
            aid = asset_ids[i]
            exp = exposures[i]
            if masks is not None and masks[i] is not None:
                m = masks[i]
                assert m is not None
                if int(m.sum().item()) < 8:
                    continue
                p = p[m]
                y = y[m]
                aid = aid[m]
                exp = exp[m] if exp is not None else None

            alpha = (
                differentiable_factor_neutralize_fp32(p, exp)
                if self.neutralize_factors
                else (p - p.mean())
            )
            w_t = differentiable_unit_l1_weights(alpha)
            gross_t = (w_t * y).sum()
            to_t = differentiable_asset_turnover(w_t, aid, w_prev, aid_prev)
            net_t = gross_t - self.cost_rate * to_t
            net_rets.append(net_t)
            turnovers.append(to_t)
            # Detach previous session weight ONLY after gradient flows through current step?
            # Keeping full window graph lets session t-1 learn to anticipate session t turnover!
            w_prev = w_t
            aid_prev = aid

        if len(net_rets) < 2:
            zero = preds[0].new_tensor(0.0)
            return {
                "loss": zero,
                "window_sharpe": zero,
                "mean_net_bps": zero,
                "mean_turnover": zero,
            }

        r_vec = torch.stack(net_rets)  # [W]
        mu = r_vec.mean()
        sd = torch.sqrt(r_vec.var(unbiased=False) + 1e-8)
        sharpe = mu / sd

        down = torch.clamp(-r_vec, min=0.0)
        down_sd = torch.sqrt((down * down).mean() + 1e-8)
        sortino = mu / down_sd

        loss = -sharpe - self.sortino_weight * sortino - self.return_weight * mu
        return {
            "loss": loss,
            "window_sharpe": sharpe.detach(),
            "mean_net_bps": (mu * 1e4).detach(),
            "mean_turnover": torch.stack(turnovers).mean().detach(),
        }
