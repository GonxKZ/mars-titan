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
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable time-t ridge factor neutralization with unpenalized intercept (0-sync)."""
    p = pred.float()
    n = int(p.shape[0])
    if mask is None:
        p_dm = p - p.mean()
        if exposures is None or exposures.ndim != 2 or int(exposures.shape[0]) != n or n < 8:
            return p_dm
        x = torch.nan_to_num(exposures.float(), nan=0.0, posinf=0.0, neginf=0.0)
        ones = torch.ones((n, 1), device=p.device, dtype=torch.float32)
        x_aug = torch.cat([ones, x], dim=-1)  # [N, K+1]
        k = int(x_aug.shape[1])
        pen = ridge_lambda * torch.eye(k, device=p.device, dtype=torch.float32)
        pen[0, 0] = 0.0  # Unpenalized intercept guarantees exact shift invariance
        gram = x_aug.T @ x_aug + pen
        rhs = x_aug.T @ p_dm
        beta = torch.linalg.solve(gram, rhs)
        resid = p_dm - x_aug @ beta
        return resid - resid.mean()

    m_b = mask.to(device=p.device, dtype=torch.bool).reshape(-1)
    m_f = m_b.to(dtype=torch.float32)
    cnt = m_f.sum()
    denom = cnt.clamp_min(1.0)
    p_clean = torch.where(m_b, p, 0.0)
    p_mean = p_clean.sum() / denom
    p_dm = torch.where(m_b, p_clean - p_mean, 0.0)
    if exposures is None or exposures.ndim != 2 or int(exposures.shape[0]) != n or n < 8:
        return p_dm
    x = torch.nan_to_num(exposures.float(), nan=0.0, posinf=0.0, neginf=0.0)
    m_col = m_f.unsqueeze(-1)
    x_aug = torch.cat([m_col, x * m_col], dim=-1)  # [N, K+1]; masked rows are identically 0
    k = int(x_aug.shape[1])
    pen = ridge_lambda * torch.eye(k, device=p.device, dtype=torch.float32)
    # Unpenalized intercept for cnt >= 8; unit diagonal only when degenerate so solve never NaNs
    has_enough = cnt >= 8.0
    pen[0, 0] = torch.where(has_enough, pen.new_zeros(()), pen.new_ones(()))
    gram = x_aug.T @ x_aug + pen
    rhs = x_aug.T @ p_dm
    beta = torch.linalg.solve(gram, rhs)
    resid = torch.where(m_b, p_dm - x_aug @ beta, 0.0)
    r_mean = resid.sum() / denom
    resid_dm = torch.where(m_b, resid - r_mean, 0.0)
    return torch.where(has_enough, resid_dm, p_dm)


def differentiable_unit_l1_weights(
    alpha: torch.Tensor,
    *,
    eps: float = 1e-6,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact differentiable dollar-neutral unit-L1 portfolio weights (0-sync masked support)."""
    a = alpha.float()
    if mask is None:
        a_dm = a - a.mean()
        l1 = a_dm.abs().sum().clamp_min(eps)
        return a_dm / l1
    m_b = mask.to(device=a.device, dtype=torch.bool).reshape(-1)
    m_f = m_b.to(dtype=torch.float32)
    a_clean = torch.where(m_b, a, 0.0)
    a_mean = a_clean.sum() / m_f.sum().clamp_min(1.0)
    a_dm = torch.where(m_b, a_clean - a_mean, 0.0)
    l1 = a_dm.abs().sum().clamp_min(eps)
    return a_dm / l1


def _turnover_with_sorted(
    w_curr: torch.Tensor,
    aid_curr: torch.Tensor,
    aid_curr_s: torch.Tensor,
    w_prev: torch.Tensor | None,
    aid_prev: torch.Tensor | None,
    aid_prev_s: torch.Tensor | None,
    w_prev_s: torch.Tensor | None,
) -> torch.Tensor:
    """Exact asset-aligned two-way turnover reusing pre-sorted previous/current IDs (0-sync)."""
    if (
        w_prev is None
        or aid_prev is None
        or aid_prev_s is None
        or w_prev_s is None
        or w_prev.numel() == 0
    ):
        return w_curr.abs().sum()

    idx = torch.searchsorted(aid_prev_s, aid_curr)
    idx_c = idx.clamp(max=max(int(aid_prev_s.numel()) - 1, 0))
    matched = aid_prev_s[idx_c] == aid_curr
    w_prev_aligned = torch.where(matched, w_prev_s[idx_c], 0.0)
    active_to = (w_curr - w_prev_aligned).abs().sum()

    idx_ex = torch.searchsorted(aid_curr_s, aid_prev)
    idx_ex_c = idx_ex.clamp(max=max(int(aid_curr_s.numel()) - 1, 0))
    still_in = aid_curr_s[idx_ex_c] == aid_prev
    exited_to = torch.where(still_in, 0.0, w_prev.abs()).sum()
    return active_to + exited_to


def differentiable_asset_turnover(
    w_curr: torch.Tensor,
    aid_curr: torch.Tensor,
    w_prev: torch.Tensor | None,
    aid_prev: torch.Tensor | None,
) -> torch.Tensor:
    """Exact differentiable asset-aligned two-way turnover between consecutive sessions."""
    if w_prev is None or aid_prev is None or w_prev.numel() == 0:
        return w_curr.abs().sum()

    order_p = torch.argsort(aid_prev)
    aid_p_s = aid_prev[order_p]
    w_p_s = w_prev[order_p]
    order_c = torch.argsort(aid_curr)
    aid_c_s = aid_curr[order_c]
    return _turnover_with_sorted(w_curr, aid_curr, aid_c_s, w_prev, aid_prev, aid_p_s, w_p_s)


def _pad_portfolio_state(
    w_u: torch.Tensor,
    aid_u: torch.Tensor,
    aid_s: torch.Tensor,
    w_s: torch.Tensor,
    target_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a portfolio state to `target_len` with 0-weight unique negative sentinels (0-sync).

    By induction, an existing state of length `cur_len` has sentinels >= `-cur_len`, so
    prepending `[-target_len, ..., -cur_len - 1]` to `aid_s` preserves strict ascending order
    without an extra `argsort` and never collides with valid non-negative asset IDs.
    """
    cur_len = int(w_u.shape[0])
    if cur_len == target_len:
        return w_u, aid_u, aid_s, w_s
    pad_len = target_len - cur_len
    pad_w = w_u.new_zeros((pad_len,))
    pad_a = torch.arange(-target_len, -cur_len, device=aid_u.device, dtype=aid_u.dtype)
    return (
        torch.cat([w_u, pad_w], dim=0),
        torch.cat([aid_u, pad_a], dim=0),
        torch.cat([pad_a, aid_s], dim=0),
        torch.cat([pad_w, w_s], dim=0),
    )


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
        """Compute differentiable net-return trajectory & Sharpe/Sortino loss (zero host syncs)."""
        w_len = len(preds)
        if w_len < 2:
            zero = preds[0].new_tensor(0.0) if w_len > 0 else torch.tensor(0.0)
            return {
                "loss": zero,
                "window_sharpe": zero,
                "mean_net_bps": zero,
                "mean_turnover": zero,
            }

        net_rets: list[torch.Tensor] = []
        turnovers: list[torch.Tensor] = []
        valid_sessions: list[torch.Tensor] = []
        w_prev: torch.Tensor | None = None
        aid_prev: torch.Tensor | None = None
        aid_prev_s: torch.Tensor | None = None
        w_prev_s: torch.Tensor | None = None
        has_prev: torch.Tensor | None = None

        for i in range(w_len):
            p = preds[i].float()
            y = targets[i].float()
            aid = asset_ids[i]
            exp = exposures[i]
            m_i = masks[i] if (masks is not None and masks[i] is not None) else None

            if m_i is not None:
                m_b = m_i.to(device=p.device, dtype=torch.bool).reshape(-1)
                m_f = m_b.to(dtype=torch.float32)
                cnt = m_f.sum()
                sess_ok = cnt >= 8.0
                # Remap masked-out IDs to unique negative sentinels so padded aid=0 never
                # collides with real asset_id == 0 inside searchsorted.
                sentinels = -(torch.arange(aid.shape[0], device=aid.device, dtype=aid.dtype) + 1)
                aid_eff = torch.where(m_b, aid, sentinels)
                y_eff = torch.where(m_b, y, 0.0)
                if self.neutralize_factors:
                    alpha = differentiable_factor_neutralize_fp32(p, exp, mask=m_b)
                else:
                    p_clean = torch.where(m_b, p, 0.0)
                    p_mean = p_clean.sum() / cnt.clamp_min(1.0)
                    alpha = torch.where(m_b, p_clean - p_mean, 0.0)
                # `alpha` is already strictly zero-mean on `m_b` and 0.0 outside `m_b`
                w_t_raw = alpha / alpha.abs().sum().clamp_min(1e-6)
                w_t = torch.where(sess_ok, w_t_raw, 0.0)
            else:
                sess_ok = p.new_ones((), dtype=torch.bool)
                aid_eff = aid
                y_eff = y
                alpha = (
                    differentiable_factor_neutralize_fp32(p, exp)
                    if self.neutralize_factors
                    else (p - p.mean())
                )
                w_t = alpha / alpha.abs().sum().clamp_min(1e-6)

            order_c = torch.argsort(aid_eff)
            aid_c_s = aid_eff[order_c]
            w_c_s = w_t[order_c]
            gross_t = (w_t * y_eff).sum()
            to_first = w_t.abs().sum()
            if w_prev is None:
                to_t = to_first
            else:
                to_vs_prev = _turnover_with_sorted(
                    w_t, aid_eff, aid_c_s, w_prev, aid_prev, aid_prev_s, w_prev_s
                )
                to_t = (
                    torch.where(has_prev, to_vs_prev, to_first)
                    if has_prev is not None
                    else to_vs_prev
                )
            net_t = gross_t - self.cost_rate * to_t
            net_rets.append(net_t)
            turnovers.append(to_t)
            valid_sessions.append(sess_ok)

            # Reuse sorted current IDs & weights as next step's previous state (halves argsorts!).
            # When `~sess_ok`, preserve prior valid portfolio state without zeroing `w_prev`.
            if m_i is None:
                w_prev, aid_prev, aid_prev_s, w_prev_s = w_t, aid_eff, aid_c_s, w_c_s
                has_prev = None
            elif w_prev is None:
                w_prev, aid_prev, aid_prev_s, w_prev_s = w_t, aid_eff, aid_c_s, w_c_s
                has_prev = sess_ok
            else:
                assert aid_prev is not None and aid_prev_s is not None and w_prev_s is not None
                n_max = max(int(w_t.shape[0]), int(w_prev.shape[0]))
                wc_p, ac_p, acs_p, wcs_p = _pad_portfolio_state(w_t, aid_eff, aid_c_s, w_c_s, n_max)
                wp_p, ap_p, aps_p, wps_p = _pad_portfolio_state(
                    w_prev, aid_prev, aid_prev_s, w_prev_s, n_max
                )
                w_prev = torch.where(sess_ok, wc_p, wp_p)
                aid_prev = torch.where(sess_ok, ac_p, ap_p)
                aid_prev_s = torch.where(sess_ok, acs_p, aps_p)
                w_prev_s = torch.where(sess_ok, wcs_p, wps_p)
                has_prev = (has_prev | sess_ok) if has_prev is not None else None

        r_vec = torch.stack(net_rets)  # [W]
        to_vec = torch.stack(turnovers)  # [W]
        v_mask = torch.stack(valid_sessions)  # [W] bool
        v_f = v_mask.to(dtype=torch.float32)
        n_valid = v_f.sum()
        enough = n_valid >= 2.0
        denom = n_valid.clamp_min(1.0)

        r_eff = torch.where(v_mask, r_vec, 0.0)
        mu = r_eff.sum() / denom
        diff = torch.where(v_mask, r_eff - mu, 0.0)
        var = (diff * diff).sum() / denom
        sd = torch.sqrt(var + 1e-8)
        sharpe = mu / sd

        down = torch.where(v_mask, torch.clamp(-r_eff, min=0.0), 0.0)
        down_sd = torch.sqrt((down * down).sum() / denom + 1e-8)
        sortino = mu / down_sd

        raw_loss = -sharpe - self.sortino_weight * sortino - self.return_weight * mu
        zero = r_vec.new_zeros(())
        loss = torch.where(enough, raw_loss, zero)
        mean_to = torch.where(v_mask, to_vec, 0.0).sum() / denom
        return {
            "loss": loss,
            "window_sharpe": torch.where(enough, sharpe, zero).detach(),
            "mean_net_bps": torch.where(enough, mu * 1e4, zero).detach(),
            "mean_turnover": torch.where(enough, mean_to, zero).detach(),
        }
