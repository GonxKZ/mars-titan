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
from typing import Any

import torch
import torch.nn as nn


def _assert_strict_fp32_or_fp64(t: torch.Tensor | None, name: str) -> None:
    """Enforce `#1934` strict IEEE FP32/FP64 policy (forbids bfloat16/float16/complex*)."""
    if t is None:
        return
    if t.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} forbids dtype {t.dtype}; "
            "expected torch.float32 or torch.float64"
        )


def _apply_linear_neutralize_scaled(
    vec: torch.Tensor,
    *,
    x_aug: torch.Tensor | None,
    gram: torch.Tensor | None,
    mask_b: torch.Tensor | None,
    denom: torch.Tensor | None,
    has_enough: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-normalized FP64 ridge factor neutralization (exact up to `0.95 * FLT_MAX`)."""
    v = vec.float()
    flt_lim = 0.95 * float(torch.finfo(torch.float32).max)
    if mask_b is None:
        v_max = v.detach().abs().amax()
        v_has = torch.isfinite(v_max) & (v_max > 0.0)
        v_scale = torch.where(v_has, v_max.clamp_min(1e-20), torch.ones_like(v_max))
        v_s = v / v_scale
        v_dm_s = v_s - v_s.mean()
        if x_aug is None or gram is None:
            r_s = v_dm_s
        else:
            v_dm64 = v_dm_s.to(dtype=torch.float64)
            beta = torch.linalg.solve(gram, x_aug.T @ v_dm64)
            r_raw = v_dm64 - x_aug @ beta
            r_s = (r_raw - r_raw.mean()).to(dtype=torch.float32)
    else:
        if denom is None:
            raise RuntimeError("Invariant violation: denom must be provided when mask_b is set")
        v_clean = torch.where(mask_b, v, 0.0)
        v_max = v_clean.detach().abs().amax()
        v_has = torch.isfinite(v_max) & (v_max > 0.0)
        v_scale = torch.where(v_has, v_max.clamp_min(1e-20), torch.ones_like(v_max))
        v_s = v_clean / v_scale
        v_dm_s = torch.where(mask_b, v_s - (v_s.sum() / denom), 0.0)
        if x_aug is None or gram is None or has_enough is None:
            r_s = v_dm_s
        else:
            v_dm64 = v_dm_s.to(dtype=torch.float64)
            denom64 = denom.to(dtype=torch.float64)
            beta = torch.linalg.solve(gram, x_aug.T @ v_dm64)
            r_raw = torch.where(mask_b, v_dm64 - x_aug @ beta, torch.zeros_like(v_dm64))
            r_dm = torch.where(mask_b, r_raw - (r_raw.sum() / denom64), torch.zeros_like(r_raw))
            r_s = torch.where(has_enough, r_dm.to(dtype=torch.float32), v_dm_s)

    r_max = r_s.detach().abs().amax()
    out_scale = torch.where(
        r_max > (flt_lim / v_scale.clamp_min(1.0)),
        flt_lim / r_max.clamp_min(1e-20),
        v_scale,
    )
    return r_s * out_scale, out_scale, v_scale


class _SelfAdjointNeutralizeFn(torch.autograd.Function):
    """Exact self-adjoint linear factor neutralization: overflow-proof forward & backward."""

    @staticmethod
    def forward(
        ctx: Any,
        p: torch.Tensor,
        x_aug: torch.Tensor | None,
        gram: torch.Tensor | None,
        mask_b: torch.Tensor | None,
        denom: torch.Tensor | None,
        has_enough: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            out, out_scale, v_scale = _apply_linear_neutralize_scaled(
                p,
                x_aug=x_aug,
                gram=gram,
                mask_b=mask_b,
                denom=denom,
                has_enough=has_enough,
            )
            ratio = out_scale / v_scale.clamp_min(1e-20)
            capped = (v_scale > 0.0) & (out_scale < v_scale * (1.0 - 1e-6))
            out_max = out.abs().amax().clamp_min(1e-20)
            out_unit = out / out_max
        ctx.has_x = x_aug is not None
        ctx.has_m = mask_b is not None
        to_save: list[torch.Tensor] = [ratio, capped, out_unit]
        if x_aug is not None and gram is not None:
            to_save.extend([x_aug, gram])
        if mask_b is not None and denom is not None:
            to_save.extend([mask_b, denom])
            if has_enough is not None:
                to_save.append(has_enough)
        ctx.save_for_backward(*to_save)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        saved = ctx.saved_tensors
        ratio, capped, out_unit = saved[0], saved[1], saved[2]
        pos = 3
        x_aug = gram = mask_b = denom = has_enough = None
        if ctx.has_x:
            x_aug = saved[pos]
            gram = saved[pos + 1]
            pos += 2
        if ctx.has_m:
            mask_b = saved[pos]
            denom = saved[pos + 1]
            pos += 2
            if pos < len(saved):
                has_enough = saved[pos]
        g_raw = grad_out.float()
        g_clean = torch.where(torch.isfinite(g_raw), g_raw, torch.zeros_like(g_raw))
        if mask_b is not None:
            g_clean = torch.where(mask_b, g_clean, torch.zeros_like(g_clean))
        g_max = g_clean.abs().amax()
        g_has = torch.isfinite(g_max) & (g_max > 0.0)
        g_scale = torch.where(g_has, g_max.clamp_min(1e-20), torch.ones_like(g_max))
        g_u = g_clean / g_scale
        peak_mask = out_unit.abs() >= (1.0 - 1e-6)
        if mask_b is not None:
            peak_mask = peak_mask & mask_b
        peak_sign = torch.where(peak_mask, torch.sign(out_unit), torch.zeros_like(out_unit))
        peak_w = peak_sign / peak_mask.float().sum().clamp_min(1.0)
        dot_u = (g_u * out_unit).sum()
        g_u_eff = torch.where(capped, g_u - dot_u * peak_w, g_u)
        grad_p_u, _, _ = _apply_linear_neutralize_scaled(
            g_u_eff,
            x_aug=x_aug,
            gram=gram,
            mask_b=mask_b,
            denom=denom,
            has_enough=has_enough,
        )
        grad_p = grad_p_u * (ratio * g_scale)
        return grad_p.to(dtype=grad_out.dtype), None, None, None, None, None


def _unit_neutralize_with_exposures(
    v_s: torch.Tensor,
    exposures_f: torch.Tensor,
    *,
    ridge_lambda: float,
    mask_b: torch.Tensor | None,
) -> torch.Tensor:
    """Unit-scale FP64 differentiable ridge neutralization w.r.t. BOTH `v_s` and `exposures`."""
    n = int(v_s.shape[0])
    v64 = v_s.to(dtype=torch.float64)
    x64 = torch.nan_to_num(exposures_f.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if mask_b is None:
        v_dm_s = v64 - v64.mean()
        if x64.ndim == 2 and int(x64.shape[0]) == n and int(x64.shape[1]) > 0 and n >= 8:
            col_max = x64.detach().abs().amax(dim=0, keepdim=True)
            col_floor = torch.maximum(col_max.amax() * 1e-14, col_max.new_full((), 1e-15))
            col_scale = torch.maximum(col_max, col_floor)
            x_u = x64 / col_scale
            ones = torch.ones((n, 1), device=v_s.device, dtype=torch.float64)
            x_aug = torch.cat([ones, x_u], dim=-1)
            k = int(x_aug.shape[1])
            pen = float(ridge_lambda) * torch.eye(k, device=v_s.device, dtype=torch.float64)
            pen[0, 0] = 0.0
            gram = x_aug.T @ x_aug + pen
            beta = torch.linalg.solve(gram, x_aug.T @ v_dm_s)
            r_raw = v_dm_s - x_aug @ beta
            return (r_raw - r_raw.mean()).to(dtype=torch.float32)
        return v_dm_s.to(dtype=torch.float32)
    m_f = mask_b.to(dtype=torch.float64)
    cnt = m_f.sum()
    denom = cnt.clamp_min(1.0)
    v_clean = torch.where(mask_b, v64, torch.zeros_like(v64))
    v_dm_s = torch.where(mask_b, v_clean - (v_clean.sum() / denom), torch.zeros_like(v64))
    if x64.ndim == 2 and int(x64.shape[0]) == n and int(x64.shape[1]) > 0 and n >= 8:
        m_col = m_f.unsqueeze(-1)
        x_masked = x64 * m_col
        col_max = x_masked.detach().abs().amax(dim=0, keepdim=True)
        col_floor = torch.maximum(col_max.amax() * 1e-14, col_max.new_full((), 1e-15))
        col_scale = torch.maximum(col_max, col_floor)
        x_u = x_masked / col_scale
        x_aug = torch.cat([m_col, x_u], dim=-1)
        k = int(x_aug.shape[1])
        pen = float(ridge_lambda) * torch.eye(k, device=v_s.device, dtype=torch.float64)
        has_enough = cnt >= 8.0
        pen[0, 0] = torch.where(has_enough, pen.new_zeros(()), pen.new_ones(()))
        gram = x_aug.T @ x_aug + pen
        beta = torch.linalg.solve(gram, x_aug.T @ v_dm_s)
        r_raw = torch.where(mask_b, v_dm_s - x_aug @ beta, torch.zeros_like(v_dm_s))
        r_dm = torch.where(mask_b, r_raw - (r_raw.sum() / denom), torch.zeros_like(r_raw))
        return torch.where(has_enough, r_dm, v_dm_s).to(dtype=torch.float32)
    return v_dm_s.to(dtype=torch.float32)


class _ScaledNeutralizeWithExpGradFn(torch.autograd.Function):
    """Overflow-proof unit-scale forward & backward when `exposures.requires_grad=True`."""

    @staticmethod
    def forward(
        ctx: Any,
        p: torch.Tensor,
        exposures: torch.Tensor,
        ridge_lambda: float,
        mask_b: torch.Tensor | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            p_raw = p.float()
            p_f = torch.where(torch.isfinite(p_raw), p_raw, torch.zeros_like(p_raw))
            flt_lim = 0.95 * float(torch.finfo(torch.float32).max)
            p_eff = torch.where(mask_b, p_f, 0.0) if mask_b is not None else p_f
            v_max = p_eff.abs().amax()
            v_has = torch.isfinite(v_max) & (v_max > 0.0)
            v_scale = torch.where(v_has, v_max.clamp_min(1e-20), torch.ones_like(v_max))
            v_s = p_f / v_scale
            r_s = _unit_neutralize_with_exposures(
                v_s,
                exposures.float(),
                ridge_lambda=float(ridge_lambda),
                mask_b=mask_b,
            )
            r_max = r_s.abs().amax()
            capped = r_max > (flt_lim / v_scale.clamp_min(1.0))
            out_scale = torch.where(
                capped,
                flt_lim / r_max.clamp_min(1e-20),
                v_scale,
            )
            out = r_s * out_scale
            r_unit = r_s / r_max.clamp_min(1e-20)
        ctx.ridge_lambda = float(ridge_lambda)
        ctx.exp_dtype = exposures.dtype
        ctx.has_m = mask_b is not None
        to_save: list[torch.Tensor] = [v_s, exposures.detach(), v_scale, out_scale, capped, r_unit]
        if mask_b is not None:
            to_save.append(mask_b)
        ctx.save_for_backward(*to_save)
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        grad_out = grad_outputs[0]
        saved = ctx.saved_tensors
        v_s_saved, exp_saved, v_scale, out_scale, capped, r_unit = (
            saved[0],
            saved[1],
            saved[2],
            saved[3],
            saved[4],
            saved[5],
        )
        mask_b = saved[6] if ctx.has_m else None

        g_raw = grad_out.float()
        g_clean = torch.where(torch.isfinite(g_raw), g_raw, torch.zeros_like(g_raw))
        if mask_b is not None:
            g_clean = torch.where(mask_b, g_clean, torch.zeros_like(g_clean))
        g_max = g_clean.abs().amax()
        g_has = torch.isfinite(g_max) & (g_max > 0.0)
        g_scale = torch.where(g_has, g_max.clamp_min(1e-20), torch.ones_like(g_max))
        g_u = g_clean / g_scale
        peak_mask = r_unit.abs() >= (1.0 - 1e-6)
        if mask_b is not None:
            peak_mask = peak_mask & mask_b
        peak_sign = torch.where(peak_mask, torch.sign(r_unit), torch.zeros_like(r_unit))
        peak_w = peak_sign / peak_mask.float().sum().clamp_min(1.0)
        dot_u = (g_u * r_unit).sum()
        g_u_eff = torch.where(capped, g_u - dot_u * peak_w, g_u)

        with torch.enable_grad():
            v_s_leaf = v_s_saved.detach().requires_grad_(True)
            exp_leaf = exp_saved.detach().float().requires_grad_(True)
            r_s = _unit_neutralize_with_exposures(
                v_s_leaf,
                exp_leaf,
                ridge_lambda=float(ctx.ridge_lambda),
                mask_b=mask_b,
            )
            gp_u, gx_u = torch.autograd.grad(
                r_s,
                (v_s_leaf, exp_leaf),
                grad_outputs=g_u_eff,
                allow_unused=True,
            )

        ratio = out_scale / v_scale.clamp_min(1e-20)
        grad_p: torch.Tensor | None = None
        if gp_u is not None:
            grad_p = (gp_u * (ratio * g_scale)).to(dtype=grad_out.dtype)
        grad_exp: torch.Tensor | None = None
        if gx_u is not None:
            prod_og = out_scale * g_scale
            safe_og = torch.where(torch.isfinite(prod_og), prod_og, torch.ones_like(prod_og))
            grad_exp_f = torch.where(
                torch.isfinite(prod_og),
                gx_u * safe_og,
                (gx_u * out_scale) * g_scale,
            )
            grad_exp = grad_exp_f.to(dtype=ctx.exp_dtype)
        return grad_p, grad_exp, None, None


def differentiable_factor_neutralize_fp32(
    pred: torch.Tensor,
    exposures: torch.Tensor | None,
    *,
    ridge_lambda: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable time-t ridge factor neutralization with unpenalized intercept (0-sync).

    Factors out `p_max` BEFORE demeaning and BEFORE `X^T p` and uses exact unit-scale VJP for
    BOTH fixed-exposure (`_SelfAdjointNeutralizeFn`) and differentiable-exposure
    (`_ScaledNeutralizeWithExpGradFn`) paths, preserving exact FP32 residuals & gradients up
    to `0.95 * FLT_MAX` (e.g. `2e38 * x -> 6.667e37`) with ZERO intermediate overflow!
    """
    _assert_strict_fp32_or_fp64(pred, "pred")
    _assert_strict_fp32_or_fp64(exposures, "exposures")
    p = pred.float()
    n = int(p.shape[0])
    exp_needs_grad = bool(exposures is not None and exposures.requires_grad)

    mask_b: torch.Tensor | None = (
        mask.to(device=p.device, dtype=torch.bool).reshape(-1) if mask is not None else None
    )
    if exp_needs_grad and exposures is not None:
        return _ScaledNeutralizeWithExpGradFn.apply(p, exposures, float(ridge_lambda), mask_b)

    denom: torch.Tensor | None = None
    has_enough: torch.Tensor | None = None
    x_aug: torch.Tensor | None = None
    gram: torch.Tensor | None = None

    if mask_b is None:
        if (
            exposures is not None
            and exposures.ndim == 2
            and int(exposures.shape[0]) == n
            and int(exposures.shape[1]) > 0
            and n >= 8
        ):
            x64 = torch.nan_to_num(
                exposures.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            col_max = x64.detach().abs().amax(dim=0, keepdim=True)
            col_floor = torch.maximum(col_max.amax() * 1e-14, col_max.new_full((), 1e-15))
            col_scale = torch.maximum(col_max, col_floor)
            x_u = x64 / col_scale
            ones = torch.ones((n, 1), device=p.device, dtype=torch.float64)
            x_aug = torch.cat([ones, x_u], dim=-1)  # [N, K+1] in FP64
            k = int(x_aug.shape[1])
            pen = float(ridge_lambda) * torch.eye(k, device=p.device, dtype=torch.float64)
            pen[0, 0] = 0.0  # Unpenalized intercept guarantees exact shift invariance
            gram = x_aug.T @ x_aug + pen
    else:
        m_f = mask_b.to(dtype=torch.float32)
        cnt = m_f.sum()
        denom = cnt.clamp_min(1.0)
        if (
            exposures is not None
            and exposures.ndim == 2
            and int(exposures.shape[0]) == n
            and int(exposures.shape[1]) > 0
            and n >= 8
        ):
            x64 = torch.nan_to_num(
                exposures.to(dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
            )
            m_col64 = mask_b.to(dtype=torch.float64).unsqueeze(-1)
            x_masked = x64 * m_col64
            col_max = x_masked.detach().abs().amax(dim=0, keepdim=True)
            col_floor = torch.maximum(col_max.amax() * 1e-14, col_max.new_full((), 1e-15))
            col_scale = torch.maximum(col_max, col_floor)
            x_u = x_masked / col_scale
            x_aug = torch.cat([m_col64, x_u], dim=-1)  # [N, K+1] in FP64; masked rows are 0
            k = int(x_aug.shape[1])
            pen = float(ridge_lambda) * torch.eye(k, device=p.device, dtype=torch.float64)
            has_enough = cnt >= 8.0
            pen[0, 0] = torch.where(has_enough, pen.new_zeros(()), pen.new_ones(()))
            gram = x_aug.T @ x_aug + pen

    return _SelfAdjointNeutralizeFn.apply(
        p,
        x_aug.detach() if x_aug is not None else None,
        gram.detach() if gram is not None else None,
        mask_b,
        denom,
        has_enough,
    )


def differentiable_unit_l1_weights(
    alpha: torch.Tensor,
    *,
    eps: float = 1e-6,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact differentiable dollar-neutral unit-L1 portfolio weights (0-sync, overflow-proof)."""
    _assert_strict_fp32_or_fp64(alpha, "alpha")
    orig_dtype = alpha.dtype
    a64 = alpha.to(dtype=torch.float64)
    if a64.numel() == 0:
        return torch.zeros_like(alpha)
    eps_f = float(eps)
    if mask is None:
        a_max = a64.detach().abs().amax()
        has_a = torch.isfinite(a_max) & (a_max > 0.0)
        a_scale = torch.where(has_a, a_max.clamp_min(1e-150), torch.ones_like(a_max))
        a_u = a64 / a_scale
        a_dm_u = a_u - a_u.mean()
        l1_u = a_dm_u.abs().sum()
        # Overflow-proof comparison l1_u * a_scale >= eps_f without multiplying a_scale into bwd!
        use_l1 = has_a & (l1_u > 0.0) & (l1_u >= (eps_f / a_scale))
        w_norm = a_dm_u / l1_u.clamp_min(1e-30)
        n_f = float(a64.numel())
        a_dm_raw = a64 - (a64 / n_f).sum()
        a_dm_raw_safe = torch.where(use_l1, torch.zeros_like(a_dm_raw), a_dm_raw)
        w_eps = a_dm_raw_safe / eps_f
        return torch.where(use_l1, w_norm, w_eps).to(dtype=orig_dtype)
    m_b = mask.to(device=a64.device, dtype=torch.bool).reshape(-1)
    m_f = m_b.to(dtype=torch.float64)
    cnt_f = m_f.sum().clamp_min(1.0)
    a_clean = torch.where(m_b, a64, torch.zeros_like(a64))
    a_max = a_clean.detach().abs().amax()
    has_a = torch.isfinite(a_max) & (a_max > 0.0)
    a_scale = torch.where(has_a, a_max.clamp_min(1e-150), torch.ones_like(a_max))
    a_u = a_clean / a_scale
    a_mean_u = a_u.sum() / cnt_f
    a_dm_u = torch.where(m_b, a_u - a_mean_u, torch.zeros_like(a64))
    l1_u = a_dm_u.abs().sum()
    use_l1 = has_a & (l1_u > 0.0) & (l1_u >= (eps_f / a_scale))
    w_norm = a_dm_u / l1_u.clamp_min(1e-30)
    a_mean_raw = (a_clean / cnt_f).sum()
    a_dm_raw = torch.where(m_b, a_clean - a_mean_raw, torch.zeros_like(a64))
    a_dm_raw_safe = torch.where(use_l1, torch.zeros_like(a_dm_raw), a_dm_raw)
    w_eps = a_dm_raw_safe / eps_f
    return torch.where(use_l1, w_norm, w_eps).to(dtype=orig_dtype)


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
    if w_curr.numel() == 0 or aid_curr.numel() == 0 or aid_curr_s.numel() == 0:
        return w_prev.abs().sum()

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
    _assert_strict_fp32_or_fp64(w_curr, "w_curr")
    _assert_strict_fp32_or_fp64(w_prev, "w_prev")
    if w_prev is None or aid_prev is None or w_prev.numel() == 0:
        return w_curr.abs().sum()
    if w_curr.numel() == 0 or aid_curr.numel() == 0:
        return w_prev.abs().sum()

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
            if w_len == 1:
                _assert_strict_fp32_or_fp64(preds[0], "preds[0]")
                _assert_strict_fp32_or_fp64(targets[0], "targets[0]")
                _assert_strict_fp32_or_fp64(exposures[0], "exposures[0]")
                p0 = preds[0].float()
                m0 = masks[0] if (masks is not None and masks[0] is not None) else None
                if m0 is not None:
                    m0_b = m0.to(device=p0.device, dtype=torch.bool).reshape(-1)
                    p0 = torch.where(m0_b, p0, torch.zeros_like(p0))
                p0_safe = torch.where(torch.isfinite(p0), p0, torch.zeros_like(p0))
                loss_zero = p0_safe.sum() * 0.0
                zero_det = loss_zero.detach()
                return {
                    "loss": loss_zero,
                    "window_sharpe": zero_det,
                    "mean_net_bps": zero_det,
                    "mean_turnover": zero_det,
                }
            zero = torch.tensor(0.0, dtype=torch.float32)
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
            _assert_strict_fp32_or_fp64(preds[i], f"preds[{i}]")
            _assert_strict_fp32_or_fp64(targets[i], f"targets[{i}]")
            _assert_strict_fp32_or_fp64(exposures[i], f"exposures[{i}]")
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
                    p_max = p_clean.detach().abs().amax()
                    p_max_safe = torch.where(
                        torch.isfinite(p_max) & (p_max > 0.0), p_max.clamp_min(1e-20), 1.0
                    )
                    p_mean = ((p_clean / p_max_safe).sum() / cnt.clamp_min(1.0)) * p_max_safe
                    alpha = torch.where(m_b, p_clean - p_mean, 0.0)
                # `alpha` is already strictly zero-mean on `m_b` and 0.0 outside `m_b`.
                # Overflow-proof scale-invariant unit-L1 forward + straight-through grad floor
                # (0.05): factors out `a_max` BEFORE L1 sum so `[2e38, -2e38, 0, ...]` stays exact.
                a_max = alpha.detach().abs().amax()
                has_a = torch.isfinite(a_max) & (a_max > 0.0)
                a_max_safe = torch.where(has_a, a_max.clamp_min(1e-20), torch.ones_like(a_max))
                alpha_s = alpha / a_max_safe
                l1_s = alpha_s.abs().sum()
                a_l1 = l1_s * a_max_safe
                denom_s = torch.where(
                    has_a & (a_l1 >= 1e-6), l1_s.clamp_min(1e-12), 1e-6 / a_max_safe
                )
                w_unit = alpha_s / denom_s
                g_damp = torch.where(
                    a_l1 >= 0.05,
                    torch.ones_like(a_l1),
                    (a_l1 / 0.05).clamp(0.0, 1.0),
                ).detach()
                w_t_raw = w_unit.detach() + g_damp * (w_unit - w_unit.detach())
                w_t = torch.where(sess_ok, w_t_raw, 0.0)
            else:
                sess_ok = p.new_ones((), dtype=torch.bool)
                aid_eff = aid
                y_eff = y
                if self.neutralize_factors:
                    alpha = differentiable_factor_neutralize_fp32(p, exp)
                else:
                    p_max = p.detach().abs().amax()
                    p_max_safe = torch.where(
                        torch.isfinite(p_max) & (p_max > 0.0), p_max.clamp_min(1e-20), 1.0
                    )
                    alpha = p - (p / p_max_safe).mean() * p_max_safe
                a_max = alpha.detach().abs().amax()
                has_a = torch.isfinite(a_max) & (a_max > 0.0)
                a_max_safe = torch.where(has_a, a_max.clamp_min(1e-20), torch.ones_like(a_max))
                alpha_s = alpha / a_max_safe
                l1_s = alpha_s.abs().sum()
                a_l1 = l1_s * a_max_safe
                denom_s = torch.where(
                    has_a & (a_l1 >= 1e-6), l1_s.clamp_min(1e-12), 1e-6 / a_max_safe
                )
                w_unit = alpha_s / denom_s
                g_damp = torch.where(
                    a_l1 >= 0.05,
                    torch.ones_like(a_l1),
                    (a_l1 / 0.05).clamp(0.0, 1.0),
                ).detach()
                w_t = w_unit.detach() + g_damp * (w_unit - w_unit.detach())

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
                if aid_prev is None or aid_prev_s is None or w_prev_s is None:
                    raise RuntimeError(
                        "Invariant violation: aid_prev, aid_prev_s, and w_prev_s must be set"
                    )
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
        # Realistic 20 bps/day downside & vol floor + smooth tanh(x/10)*10 cap prevent 200x grad
        # explosions on all-positive windows where down == 0.
        sd = torch.sqrt(var + (2e-3) ** 2)
        sharpe = 10.0 * torch.tanh((mu / sd) / 10.0)

        down = torch.where(v_mask, torch.clamp(-r_eff, min=0.0), 0.0)
        down_sd = torch.sqrt((down * down).sum() / denom + (2e-3) ** 2)
        sortino = 10.0 * torch.tanh((mu / down_sd) / 10.0)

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
