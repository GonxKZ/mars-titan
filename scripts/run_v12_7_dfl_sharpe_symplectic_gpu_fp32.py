#!/usr/bin/env python3
"""MARS-TITAN V12.7 Decision-Focused Differentiable Net-Sharpe Symplectic Trainer (Strict FP32).

Trains `MarsTitanV12ParetoApexNet` AND `MarsTitanScalableMoELoopNet` (with Symplectic Leapfrog
+ Exact Student-t Fisher EB) jointly with our V12.7 **Decision-Focused End-to-End Differentiable
Portfolio Net-Sharpe & Turnover Loss (`DecisionFocusedNetSharpeLoss`)** + `Huber + RankIC +
SoftMCC + SoftF1 + 9-Q Pinball + Student-t NLL` on chronological 12-session windows!

Directly bridges the Loss-Metric Mismatch on CN (`v10_modern_2000`, `v10_continuo_1926`) and US
(`v10_modern_2000`), saving canonical NPZs into `v12_7_dfl_sharpe_fp32/npz/{CN,US}`!
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import gc
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
_ORIG_SYS_PATH = list(sys.path)
try:
    for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    from run_dgx_10h_full_dataset_large_models_fp32 import (  # noqa: E402
        _audit_full_metrics,
        _load_full_unreduced_splits,
        _run_aligned_posttraining_from_parent_npz,
        _sha256_file,
        _snapshot_gpu_vram,
    )
    from run_dgx_500m_1b_all_sessions_fp32 import _extract_session_x  # noqa: E402
    from run_v12_pareto_arena_and_gpu_train_fp32 import (  # noqa: E402
        MarsTitanV12ParetoApexNet,
        _eval_v12_split,
        _extract_macro,
    )

    from mars_titan.models.mmarrs.dfl_net_sharpe_loss_v12_7 import (  # noqa: E402
        DecisionFocusedNetSharpeLoss,
        _pad_portfolio_state,
        _turnover_with_sorted,
    )
finally:
    sys.path[:] = _ORIG_SYS_PATH
    del _ORIG_SYS_PATH
from mars_titan.models.mmarrs.dl_lifecycle_masterpiece_sota import (  # noqa: E402
    AdaptiveConvergenceConfig,
    AdaptiveLearningConvergenceController,
    HiddenRankFloorRegularizer,
    _cross_sectional_rank_ic_tensor,
    compute_val_composite_score,
)
from mars_titan.models.mmarrs.pareto_v12_sota import (  # noqa: E402
    FinanceFAMO,
    MoELoadBiasAccumulator,
    StrictFP32MultiTaskLosses,
    assert_npz_strictly_pre_2024,
    assert_splits_strictly_pre_2024,
    build_v14_swa_tracker,
    clip_grad_norm_decoupled,
    deployed_cross_sectional_alpha,
    differentiable_deployed_direction,
    extract_realized_vol_tensor,
    load_state_dict_inplace_cpu,
    split_pre_calibration_param_group,
    swa_state_dict_cpu,
)
from mars_titan.models.mmarrs.scalable_moe_loop_mcjepa_v12 import (  # noqa: E402
    CompletePScalingLawConfig,
    FactoredCautiousAdamWFP32,
    MarsTitanScalableMoELoopNet,
    compute_completep_param_groups,
)
from mars_titan.ops.blackwell_fp32_profile import (  # noqa: E402
    apply_blackwell_fp32_profile,
    build_blackwell_profile,
)

_V13_ARM = {
    "v10_modern_2000": "v13_moderno_2000",
    "v10_continuo_1926": "v13_continuo_1926",
    "v14_window_2020_2023": "v14_window_2020_2023",
    "window_2020_2023": "v14_window_2020_2023",
}
_DEFAULT_TRIALS: tuple[tuple[str, str, str], ...] = (
    ("PARETO_APEX", "CN", "v10_modern_2000"),
    ("SYMP_MOE", "CN", "v10_modern_2000"),
    ("PARETO_APEX", "CN", "v10_continuo_1926"),
    ("PARETO_APEX", "US", "v10_modern_2000"),
)
_PARETO_NO_DECAY_SUBSTRS: tuple[str, ...] = (
    "bias",
    "norm",
    "gamma",
    "snr_gain",
    "dir_bias",
    "log_fisher_prior",
    "exo_logit",
    "g_cal",
    "a_cal",
    "b_cal",
)


def _build_pareto_apex_param_groups(
    model: torch.nn.Module,
    *,
    lr: float = 2.5e-4,
    weight_decay: float = 3e-4,
) -> list[dict[str, Any]]:
    """Split PARETO_APEX params so 1D norms/biases/scalar priors receive `weight_decay=0.0`."""
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(sub in name for sub in _PARETO_NO_DECAY_SUBSTRS):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": float(lr), "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0})
    return groups


def _compute_dfl_epoch_schedule(
    epoch: int,
    *,
    base_w_dfl: float = 0.45,
    base_cost_rate: float = 0.0010,
    dfl_warmup_epochs: int = 2,
    dfl_cost_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Delayed-warmup DFL ramp (`ep1 -> 0.0x`, `ep2 -> 0.5x`, `ep3+ -> 1.0x`) on outer `w_dfl` only.

    The inner economic cost `c_eff = base_cost_rate * dfl_cost_scale` is NEVER multiplied by
    `mult`, preventing double-ramping of turnover penalties during warmup epochs.
    """
    wu = max(0, int(dfl_warmup_epochs))
    mult = 1.0 if wu == 0 else min(1.0, max(0.0, float(int(epoch) - 1) / float(wu)))
    w_dfl_eff = float(base_w_dfl) * mult
    c_eff = float(base_cost_rate) * float(dfl_cost_scale)
    return float(mult), float(w_dfl_eff), float(c_eff)


def _update_dfl_antifreeze(
    mean_turnover: float | None,
    *,
    w_dfl_eff: float,
    c_eff: float,
    dfl_cost_scale: float,
    turnover_floor: float = 0.15,
) -> tuple[float, bool]:
    """Anti-freeze turnover guard: halves next-epoch `c_eff` if active DFL turnover `< 0.15`."""
    if (
        float(w_dfl_eff) > 0.0
        and float(c_eff) > 0.0
        and mean_turnover is not None
        and math.isfinite(float(mean_turnover))
        and float(mean_turnover) < float(turnover_floor)
    ):
        return max(float(dfl_cost_scale) * 0.5, 1.0 / 32.0), True
    return float(dfl_cost_scale), False


_DFLCarryState = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]


def _factor_neutralize_fp64_torch(
    p_clean: torch.Tensor,
    exposures: torch.Tensor | None,
    *,
    mask_b: torch.Tensor | None = None,
    ridge_lambda: float = 1.0,
) -> torch.Tensor:
    """Exact FP64 ridge factor neutralization with unpenalized intercept (0-sync, autograd-safe)."""
    n = int(p_clean.shape[0])
    if mask_b is None:
        p_dm = p_clean - p_clean.mean()
        if (
            exposures is None
            or exposures.ndim != 2
            or int(exposures.shape[0]) != n
            or int(exposures.shape[1]) == 0
            or n < 8
        ):
            return p_dm
        x = torch.nan_to_num(
            exposures.to(device=p_clean.device, dtype=torch.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        ones = torch.ones((n, 1), device=p_clean.device, dtype=torch.float64)
        x_aug = torch.cat([ones, x], dim=-1)
        k = int(x_aug.shape[1])
        pen = float(ridge_lambda) * torch.eye(k, device=p_clean.device, dtype=torch.float64)
        pen[0, 0] = 0.0
        beta = torch.linalg.solve(x_aug.T @ x_aug + pen, x_aug.T @ p_dm)
        resid = p_dm - x_aug @ beta
        return resid - resid.mean()

    m_f = mask_b.to(dtype=torch.float64)
    cnt = m_f.sum()
    denom = cnt.clamp_min(1.0)
    p_mean = p_clean.sum() / denom
    p_dm = torch.where(mask_b, p_clean - p_mean, 0.0)
    if (
        exposures is None
        or exposures.ndim != 2
        or int(exposures.shape[0]) != n
        or int(exposures.shape[1]) == 0
        or n < 8
    ):
        return p_dm
    x = torch.nan_to_num(
        exposures.to(device=p_clean.device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
    )
    m_col = m_f.unsqueeze(-1)
    x_aug = torch.cat([m_col, x * m_col], dim=-1)
    k = int(x_aug.shape[1])
    pen = float(ridge_lambda) * torch.eye(k, device=p_clean.device, dtype=torch.float64)
    has_enough = cnt >= 8.0
    pen[0, 0] = torch.where(has_enough, pen.new_zeros(()), pen.new_ones(()))
    beta = torch.linalg.solve(x_aug.T @ x_aug + pen, x_aug.T @ p_dm)
    resid = torch.where(mask_b, p_dm - x_aug @ beta, 0.0)
    resid_mean = resid.sum() / denom
    return torch.where(mask_b, resid - resid_mean, 0.0)


def _forward_dfl_window_with_carry(
    dfl: DecisionFocusedNetSharpeLoss,
    preds: list[torch.Tensor],
    targets: list[torch.Tensor],
    asset_ids: list[torch.Tensor],
    exposures: list[torch.Tensor | None],
    masks: list[torch.Tensor | None] | None = None,
    *,
    target_masks: list[torch.Tensor | None] | None = None,
    prev_state: _DFLCarryState | None = None,
) -> tuple[dict[str, torch.Tensor], _DFLCarryState | None]:
    """Differentiable FP64 DFL window carrying detached pre-window holdings across windows (0-sync).

    `masks` is the strictly decision-time investable mask (ZERO future target availability!).
    `target_masks` (defaulting to `masks` when omitted) is applied strictly to realized returns
    `y_eff` after decision-time portfolio weights `w_t` are already formed.
    """
    w_len = len(preds)
    if w_len < 2:
        zero = preds[0].new_zeros((), dtype=torch.float32) if w_len > 0 else torch.tensor(0.0)
        return (
            {
                "loss": zero,
                "window_sharpe": zero,
                "mean_net_bps": zero,
                "mean_turnover": zero,
            },
            prev_state,
        )

    net_rets: list[torch.Tensor] = []
    turnovers: list[torch.Tensor] = []
    valid_sessions: list[torch.Tensor] = []
    if prev_state is not None:
        w_prev: torch.Tensor | None = prev_state[0].detach().to(dtype=torch.float64)
        aid_prev: torch.Tensor | None = prev_state[1].detach()
        aid_prev_s: torch.Tensor | None = prev_state[2].detach()
        w_prev_s: torch.Tensor | None = prev_state[3].detach().to(dtype=torch.float64)
        has_prev: torch.Tensor | None = (
            prev_state[4].detach() if prev_state[4] is not None else None
        )
    else:
        w_prev = None
        aid_prev = None
        aid_prev_s = None
        w_prev_s = None
        has_prev = None

    for i in range(w_len):
        p = preds[i].to(dtype=torch.float64)
        y = targets[i].to(dtype=torch.float64)
        aid = asset_ids[i]
        exp = exposures[i]
        m_i = masks[i] if (masks is not None and masks[i] is not None) else None
        tm_i = (
            target_masks[i] if (target_masks is not None and target_masks[i] is not None) else m_i
        )

        if m_i is not None:
            m_b = m_i.to(device=p.device, dtype=torch.bool).reshape(-1) & torch.isfinite(p)
            m_f = m_b.to(dtype=torch.float64)
            cnt = m_f.sum()
            sess_ok = cnt >= 8.0
            sentinels = -(torch.arange(aid.shape[0], device=aid.device, dtype=aid.dtype) + 1)
            aid_eff = torch.where(m_b, aid, sentinels)
            p_clean = torch.where(m_b, p, 0.0)
            if dfl.neutralize_factors:
                alpha = _factor_neutralize_fp64_torch(p_clean, exp, mask_b=m_b)
            else:
                p_mean = p_clean.sum() / cnt.clamp_min(1.0)
                alpha = torch.where(m_b, p_clean - p_mean, 0.0)
            # Strictly scale-invariant FP64 unit-L1 normalization matching validation forward,
            # with straight-through gradient damping below L1 floor `0.05` so tiny near-constant
            # signals (`1e-6 * (+-+-+-+-)`) cannot explode backward derivatives (`O(1/0.05)`).
            a_abs_max = alpha.abs().amax()
            p_abs_max = p_clean.abs().amax()
            has_sig = (a_abs_max > 0.0) & (a_abs_max > 1e-12 * p_abs_max)
            scale_det = torch.where(a_abs_max > 0.0, a_abs_max.detach(), p.new_ones(()))
            alpha_s = alpha / scale_det
            l1_s = alpha_s.abs().sum()
            w_unit = torch.where(has_sig & (l1_s > 0.0), alpha_s / l1_s.clamp_min(1e-300), 0.0)
            a_l1 = (l1_s * scale_det).detach()
            g_damp = (a_l1 / a_l1.clamp_min(0.05)).clamp(0.0, 1.0)
            w_t_raw = w_unit.detach() + g_damp * (w_unit - w_unit.detach())
            w_t = torch.where(sess_ok, w_t_raw, 0.0)
        else:
            sess_ok = p.new_ones((), dtype=torch.bool)
            aid_eff = aid
            p_clean = torch.where(torch.isfinite(p), p, 0.0)
            alpha = (
                _factor_neutralize_fp64_torch(p_clean, exp)
                if dfl.neutralize_factors
                else (p_clean - p_clean.mean())
            )
            a_abs_max = alpha.abs().amax()
            p_abs_max = p_clean.abs().amax()
            has_sig = (a_abs_max > 0.0) & (a_abs_max > 1e-12 * p_abs_max)
            scale_det = torch.where(a_abs_max > 0.0, a_abs_max.detach(), p.new_ones(()))
            alpha_s = alpha / scale_det
            l1_s = alpha_s.abs().sum()
            w_unit = torch.where(has_sig & (l1_s > 0.0), alpha_s / l1_s.clamp_min(1e-300), 0.0)
            a_l1 = (l1_s * scale_det).detach()
            g_damp = (a_l1 / a_l1.clamp_min(0.05)).clamp(0.0, 1.0)
            w_t = w_unit.detach() + g_damp * (w_unit - w_unit.detach())

        if tm_i is not None:
            tv_b = tm_i.to(device=y.device, dtype=torch.bool).reshape(-1) & torch.isfinite(y)
            y_eff = torch.where(tv_b, y, 0.0)
        else:
            y_eff = torch.where(torch.isfinite(y), y, 0.0)

        order_c = torch.argsort(aid_eff)
        aid_c_s = aid_eff[order_c]
        gross_t = (w_t * y_eff).sum()
        to_first = w_t.abs().sum()
        if w_prev is None:
            to_t = to_first
        else:
            to_vs_prev = _turnover_with_sorted(
                w_t, aid_eff, aid_c_s, w_prev, aid_prev, aid_prev_s, w_prev_s
            )
            to_t = (
                torch.where(has_prev, to_vs_prev, to_first) if has_prev is not None else to_vs_prev
            )
        net_t = gross_t - float(dfl.cost_rate) * to_t
        net_rets.append(net_t)
        turnovers.append(to_t)
        valid_sessions.append(sess_ok)

        # Exact FP64 mark-to-market net-equity drift matching validation divisor `eq_mult > 1e-6`!
        eq_mult = 1.0 + net_t
        eq_ok = eq_mult > 1e-6
        w_drift = torch.where(eq_ok, (w_t * (1.0 + y_eff)) / eq_mult.clamp_min(1e-6), 0.0)
        w_drift_s = w_drift[order_c]

        if m_i is None:
            w_prev, aid_prev, aid_prev_s, w_prev_s = w_drift, aid_eff, aid_c_s, w_drift_s
            has_prev = None
        elif w_prev is None:
            w_prev, aid_prev, aid_prev_s, w_prev_s = w_drift, aid_eff, aid_c_s, w_drift_s
            has_prev = sess_ok
        else:
            if not (aid_prev is not None and aid_prev_s is not None and w_prev_s is not None):
                raise RuntimeError(
                    "Invariant violation: aid_prev is not None and aid_prev_s is not None and "
                    "w_prev_s is not None"
                )
            n_max = max(int(w_drift.shape[0]), int(w_prev.shape[0]))
            wc_p, ac_p, acs_p, wcs_p = _pad_portfolio_state(
                w_drift, aid_eff, aid_c_s, w_drift_s, n_max
            )
            wp_p, ap_p, aps_p, wps_p = _pad_portfolio_state(
                w_prev, aid_prev, aid_prev_s, w_prev_s, n_max
            )
            w_prev = torch.where(sess_ok, wc_p, wp_p)
            aid_prev = torch.where(sess_ok, ac_p, ap_p)
            aid_prev_s = torch.where(sess_ok, acs_p, aps_p)
            w_prev_s = torch.where(sess_ok, wcs_p, wps_p)
            has_prev = (has_prev | sess_ok) if has_prev is not None else None

    r_vec = torch.stack(net_rets)
    to_vec = torch.stack(turnovers)
    v_mask = torch.stack(valid_sessions)
    v_f = v_mask.to(dtype=torch.float64)
    n_valid = v_f.sum()
    enough = n_valid >= 2.0
    denom = n_valid.clamp_min(1.0)

    r_eff = torch.where(v_mask, r_vec, 0.0)
    mu = r_eff.sum() / denom
    diff = torch.where(v_mask, r_eff - mu, 0.0)
    var = (diff * diff).sum() / denom
    # Realistic 20 bps/day downside & vol floor + smooth tanh(x/10)*10 cap prevent 200x grad
    # explosions on all-positive 12-session windows (where down==0 made down_sd=1e-4 -> +100!).
    sd = torch.sqrt(var + (2e-3) ** 2)
    sharpe = 10.0 * torch.tanh((mu / sd) / 10.0)

    down = torch.where(v_mask, torch.clamp(-r_eff, min=0.0), 0.0)
    down_sd = torch.sqrt((down * down).sum() / denom + (2e-3) ** 2)
    sortino = 10.0 * torch.tanh((mu / down_sd) / 10.0)

    raw_loss = -sharpe - float(dfl.sortino_weight) * sortino - float(dfl.return_weight) * mu
    zero64 = r_vec.new_zeros(())
    loss = torch.where(enough, raw_loss, zero64).to(dtype=torch.float32)
    mean_to = torch.where(v_mask, to_vec, 0.0).sum() / denom

    next_state: _DFLCarryState | None = None
    if (
        w_prev is not None
        and aid_prev is not None
        and aid_prev_s is not None
        and w_prev_s is not None
    ):
        next_state = (
            w_prev.detach(),
            aid_prev.detach(),
            aid_prev_s.detach(),
            w_prev_s.detach(),
            has_prev.detach() if has_prev is not None else None,
        )
    return (
        {
            "loss": loss,
            "window_sharpe": torch.where(enough, sharpe, zero64).detach().to(dtype=torch.float32),
            "mean_net_bps": torch.where(enough, mu * 1e4, zero64).detach().to(dtype=torch.float32),
            "mean_turnover": torch.where(enough, mean_to, zero64).detach().to(dtype=torch.float32),
        },
        next_state,
    )


_FALLBACK_EXEC_PROFILES: dict[str, dict[str, float]] = {
    "US": {"spread_bps": 5.0, "impact_eta": 0.15, "aum_musd": 50.0, "stamp_bps": 0.0},
    "CN": {"spread_bps": 5.0, "impact_eta": 0.15, "aum_musd": 50.0, "stamp_bps": 10.0},
    "CRYPTO": {"spread_bps": 8.0, "impact_eta": 0.18, "aum_musd": 10.0, "stamp_bps": 0.0},
}


def _compute_v12_7_val_net_sharpe(
    va: dict[str, Any],
    *,
    market: str = "US",
    base_cost_rate: float = 0.0010,
    neutralize_factors: bool = True,
    ridge_lambda: float = 1.0,
) -> dict[str, float]:
    """Institutional val accounting: decision-time weights, factor-neut, drift, exits & calendar."""
    try:
        from mars_titan.evaluation.master_38metrics_robustness_audit_v12 import MARKET_EXEC_PARAMS

        exec_table = MARKET_EXEC_PARAMS
    except Exception:
        exec_table = _FALLBACK_EXEC_PROFILES

    mkt_u = str(market).upper()
    # Use centered `alpha_cs` when present to avoid FP32 `mu_m` mantissa cancellation!
    p_src = va["alpha_cs"] if "alpha_cs" in va else va["pred"]
    p_v = np.asarray(p_src, dtype=np.float64)
    y_v = np.asarray(va["y"], dtype=np.float64)
    aid_v = np.asarray(va["aid"], dtype=np.int64)
    bd_v = np.asarray(va["bounds"], dtype=np.int64)
    n_rows = int(p_v.shape[0])
    if n_rows == 0 or bd_v.size == 0:
        ppy0 = 365.0 if mkt_u == "CRYPTO" else 252.0
        return {"val_sr": 0.0, "periods_per_year": ppy0, "mean_turnover": 0.0, "mean_cost": 0.0}

    exp_raw = va.get("exp")
    exp_arr: np.ndarray | None = None
    if neutralize_factors and exp_raw is not None:
        exp_cand = np.asarray(exp_raw, dtype=np.float64)
        if exp_cand.ndim == 2 and int(exp_cand.shape[0]) == n_rows and int(exp_cand.shape[1]) > 0:
            exp_arr = exp_cand

    tv_raw = va.get("target_valid")
    tv_v = (
        np.asarray(tv_raw, dtype=bool).reshape(-1)
        if tv_raw is not None and int(np.asarray(tv_raw).size) == n_rows
        else np.isfinite(y_v)
    )
    inv_raw = va.get("investable")
    inv_v = (
        np.asarray(inv_raw, dtype=bool).reshape(-1)
        if inv_raw is not None and int(np.asarray(inv_raw).size) == n_rows
        else np.ones(n_rows, dtype=bool)
    )
    ic_raw = va.get("is_crypto")
    ic_v = (
        np.asarray(ic_raw, dtype=bool).reshape(-1)
        if ic_raw is not None and int(np.asarray(ic_raw).size) == n_rows
        else None
    )
    all_crypto = bool(ic_v is not None and n_rows > 0 and ic_v.all())
    ppy = 365.0 if (mkt_u == "CRYPTO" or all_crypto) else 252.0

    vol_raw = va.get("vol")
    adv_raw = va.get("adv")
    has_exec_inputs = (
        mkt_u in exec_table
        and vol_raw is not None
        and adv_raw is not None
        and int(np.asarray(vol_raw).size) == n_rows
        and int(np.asarray(adv_raw).size) == n_rows
    )
    vol_arr = np.asarray(vol_raw, dtype=np.float64).reshape(-1) if has_exec_inputs else None
    adv_arr = np.asarray(adv_raw, dtype=np.float64).reshape(-1) if has_exec_inputs else None
    cfg = exec_table.get(mkt_u, _FALLBACK_EXEC_PROFILES["US"])
    cr_cfg = exec_table.get("CRYPTO", _FALLBACK_EXEC_PROFILES["CRYPTO"])
    eq_sp = float(cfg["spread_bps"]) * 1e-4
    eq_eta = float(cfg["impact_eta"])
    eq_st = float(cfg["stamp_bps"]) * 1e-4
    aum_usd = float(cr_cfg["aum_musd"] if all_crypto else cfg["aum_musd"]) * 1e6
    cr_sp = float(cr_cfg["spread_bps"]) * 1e-4
    cr_eta = float(cr_cfg["impact_eta"])

    rets_v: list[float] = []
    tos_v: list[float] = []
    costs_v: list[float] = []
    # Pre-trade marked-to-market drifted holdings from the end of the previous session
    prev_w: dict[int, float] = {}
    prev_v: dict[int, float] = {}
    prev_a: dict[int, float] = {}
    prev_ic: dict[int, bool] = {}

    for lo, hi in bd_v:
        lo_i, hi_i = int(lo), int(hi)
        if hi_i <= lo_i:
            continue
        ps = p_v[lo_i:hi_i]
        ys = y_v[lo_i:hi_i]
        ids = aid_v[lo_i:hi_i].tolist()
        inv_s = inv_v[lo_i:hi_i] & np.isfinite(ps)
        tv_s = tv_v[lo_i:hi_i] & np.isfinite(ys)

        # Form holdings strictly on decision-time investable universe (scale-invariant, 0 lookahead)
        w = np.zeros_like(ps, dtype=np.float64)
        n_inv = int(inv_s.sum())
        if n_inv >= 2:
            p_inv = ps[inv_s]
            z = p_inv - float(np.mean(p_inv))
            if exp_arr is not None and n_inv >= 8:
                x_s = np.nan_to_num(exp_arr[lo_i:hi_i][inv_s], nan=0.0, posinf=0.0, neginf=0.0)
                x_aug = np.concatenate([np.ones((n_inv, 1), dtype=np.float64), x_s], axis=-1)
                k_f = int(x_aug.shape[1])
                pen = float(ridge_lambda) * np.eye(k_f, dtype=np.float64)
                pen[0, 0] = 0.0
                beta = np.linalg.solve(x_aug.T @ x_aug + pen, x_aug.T @ z)
                resid = z - x_aug @ beta
                z = resid - float(np.mean(resid))
            a_abs_max = float(np.max(np.abs(z)))
            p_abs_max = float(np.max(np.abs(p_inv)))
            if a_abs_max > 0.0 and a_abs_max > 1e-12 * p_abs_max:
                z_s = z / a_abs_max
                l1_s = float(np.sum(np.abs(z_s)))
                if l1_s > 0.0:
                    w[inv_s] = z_s / l1_s

        w_prev_al = np.array([prev_w.get(int(k), 0.0) for k in ids], dtype=np.float64)
        dw_act = np.abs(w - w_prev_al)
        sell_act = np.maximum(w_prev_al - w, 0.0)

        curr_set = {int(k) for k in ids}
        ex_ids = [k for k in prev_w if k not in curr_set]
        ex_w = np.array([prev_w[k] for k in ex_ids], dtype=np.float64) if ex_ids else np.zeros(0)
        ex_dw = np.abs(ex_w)
        ex_sell = np.maximum(ex_w, 0.0)
        to_t = float(np.sum(dw_act)) + float(np.sum(ex_dw))

        if has_exec_inputs and vol_arr is not None and adv_arr is not None:
            vs_raw = np.where(np.isfinite(vol_arr[lo_i:hi_i]), np.abs(vol_arr[lo_i:hi_i]), 0.02)
            ic_s = ic_v[lo_i:hi_i] if ic_v is not None else None
            # Strictly causal per-session vol unit conversion using exact asset calendar
            # (sqrt(365) for CRYPTO 24/7 vs sqrt(252) for US/CN equities!).
            med_v = float(np.median(vs_raw)) if vs_raw.size > 0 else 0.02
            if med_v > 0.35:
                if ic_s is not None:
                    ann_div: np.ndarray | float = np.where(ic_s, np.sqrt(365.0), np.sqrt(252.0))
                else:
                    ann_div = np.sqrt(ppy)
                vs = np.clip(vs_raw / ann_div, 1e-4, 0.35)
            else:
                vs = np.clip(vs_raw, 1e-4, 0.35)
            adv_s = np.maximum(
                np.where(np.isfinite(adv_arr[lo_i:hi_i]), adv_arr[lo_i:hi_i], 1e7), 1e4
            )
            if ic_s is not None:
                sp_vec: np.ndarray | float = np.where(ic_s, cr_sp, eq_sp)
                eta_vec: np.ndarray | float = np.where(ic_s, cr_eta, eq_eta)
                st_vec: np.ndarray | float = np.where(ic_s, 0.0, eq_st)
            else:
                sp_vec, eta_vec, st_vec = eq_sp, eq_eta, eq_st
            part = np.clip((dw_act * aum_usd) / adv_s, 0.0, 1.0)
            cost_act = (
                float(np.sum(dw_act * sp_vec))
                + float(np.sum(sell_act * st_vec))
                + float(np.sum(dw_act * eta_vec * vs * np.sqrt(part)))
            )
            if ex_ids:
                ex_v = np.array([prev_v.get(k, 0.02) for k in ex_ids], dtype=np.float64)
                ex_adv = np.maximum(
                    np.array([prev_a.get(k, 1e7) for k in ex_ids], dtype=np.float64), 1e4
                )
                ex_part = np.clip((ex_dw * aum_usd) / ex_adv, 0.0, 1.0)
                if ic_v is not None:
                    ex_ic = np.array([prev_ic.get(k, False) for k in ex_ids], dtype=bool)
                    ex_sp: np.ndarray | float = np.where(ex_ic, cr_sp, eq_sp)
                    ex_eta: np.ndarray | float = np.where(ex_ic, cr_eta, eq_eta)
                    ex_st: np.ndarray | float = np.where(ex_ic, 0.0, eq_st)
                else:
                    ex_sp, ex_eta, ex_st = eq_sp, eq_eta, eq_st
                cost_ex = (
                    float(np.sum(ex_dw * ex_sp))
                    + float(np.sum(ex_sell * ex_st))
                    + float(np.sum(ex_dw * ex_eta * ex_v * np.sqrt(ex_part)))
                )
            else:
                cost_ex = 0.0
            cost_t = cost_act + cost_ex
        else:
            vs = np.full(len(ids), 0.02, dtype=np.float64)
            adv_s = np.full(len(ids), 1e7, dtype=np.float64)
            ic_s = ic_v[lo_i:hi_i] if ic_v is not None else None
            cost_t = float(base_cost_rate) * to_t

        y_eff = np.where(tv_s, ys, 0.0)
        gross_t = float(np.dot(w, y_eff))
        net_t = gross_t - cost_t
        rets_v.append(net_t)
        tos_v.append(to_t)
        costs_v.append(cost_t)

        # Mark holdings to market divided by NET equity (`1 + gross - cost`), matching DFL carry!
        eq_mult = 1.0 + net_t
        if eq_mult > 1e-6:
            w_post = w * (1.0 + y_eff) / eq_mult
        else:
            w_post = np.zeros_like(w)
        prev_w = {int(k): float(wv) for k, wv in zip(ids, w_post, strict=True) if abs(wv) > 1e-15}
        prev_v = {int(k): float(vv) for k, vv in zip(ids, vs, strict=True)}
        prev_a = {int(k): float(av) for k, av in zip(ids, adv_s, strict=True)}
        if ic_s is not None:
            prev_ic = {int(k): bool(cv) for k, cv in zip(ids, ic_s.tolist(), strict=True)}

    rv = np.asarray(rets_v, dtype=np.float64)
    sd = float(np.std(rv, ddof=1)) if len(rv) >= 5 else 0.0
    val_sr = float(np.mean(rv) / sd * np.sqrt(ppy)) if (len(rv) >= 5 and sd > 1e-12) else 0.0
    return {
        "val_sr": val_sr,
        "periods_per_year": ppy,
        "mean_turnover": float(np.mean(tos_v)) if tos_v else 0.0,
        "mean_cost": float(np.mean(costs_v)) if costs_v else 0.0,
    }


_V12_7_VAL_SCORE_FORMULA_VERSION: int = 2


def _compute_v12_7_val_score_from_metrics(
    *,
    val_ic: float,
    val_icir: float,
    val_crps: float | None,
    val_sr: float,
    use_adaptive_wsd: bool,
) -> float:
    """Two-tier positive-IC-eligible V12.7 composite validation score (`formula_version=2`).

    Tier invariant (BOTH adaptive & fixed modes):
      - Every finite positive-IC epoch (`val_ic > 0`) scores strictly `> -100.0` (exact composite
        score for all normal `raw_score > -50.0`).
      - Every finite non-positive-IC epoch (`val_ic <= 0`) scores strictly `< -100.0`, preserving
        monotone ordering within the ineligible tier.
    """
    if not math.isfinite(val_ic):
        return float("nan")
    sr_fin = float(val_sr) if math.isfinite(val_sr) else 0.0
    sr_capped = max(-6.0, min(6.0, sr_fin))
    ic_pos_gate = min(1.0, max(0.0, float(val_ic) / 0.02))
    sr_gated = sr_capped * ic_pos_gate if sr_capped > 0.0 else sr_capped
    if use_adaptive_wsd:
        base_comp = compute_val_composite_score(val_ic, val_icir=val_icir, val_crps=val_crps)
        if not math.isfinite(base_comp):
            return float("nan")
        raw_score = float(base_comp + 0.0167 * sr_gated)
    else:
        raw_score = float(30.0 * val_ic + 0.5 * sr_gated)
    if not math.isfinite(raw_score):
        return float("nan")
    if val_ic > 0.0:
        if raw_score > -99.0:
            return raw_score
        return float(max(-99.9999, -99.0 + math.tanh(raw_score + 99.0)))
    return float(-200.0 + 50.0 * math.tanh(raw_score / 50.0))


def _eval_v12_7_val_metrics(
    model: torch.nn.Module,
    val_sessions: Any,
    *,
    device: torch.device,
    base_cost_rate: float,
    use_adaptive_wsd: bool,
    market: str = "US",
    neutralize_factors: bool = True,
) -> dict[str, Any]:
    """Evaluate strictly on `val` returning RankIC, Net-Sharpe, ICIR, CRPS & composite score."""
    val_r = _eval_v12_split(model, val_sessions, device=device, market=market)  # type: ignore[arg-type]
    val_has_nan = (
        int(val_r.get("raw_nan_count", 0)) > 0
        or int(val_r.get("raw_q_nan_count", 0)) > 0
        or int(val_r.get("raw_prob_nan_count", 0)) > 0
    )
    val_crps_raw = float("nan") if val_has_nan else float(val_r.get("crps", float("nan")))
    val_invalid = (
        val_has_nan or int(val_r.get("n_scored_obs", 0)) <= 0 or (not math.isfinite(val_crps_raw))
    )
    val_ic = float("nan") if val_invalid else float(val_r["rank_ic"])
    val_icir = 0.0 if val_invalid else float(val_r.get("icir", 0.0))
    val_crps = val_crps_raw if (not val_invalid) else None
    port_m = _compute_v12_7_val_net_sharpe(
        val_r["arr"],
        market=market,
        base_cost_rate=base_cost_rate,
        neutralize_factors=neutralize_factors,
    )
    val_sr = float("nan") if val_invalid else float(port_m["val_sr"])
    val_score = (
        float("nan")
        if val_invalid
        else _compute_v12_7_val_score_from_metrics(
            val_ic=val_ic,
            val_icir=val_icir,
            val_crps=val_crps,
            val_sr=val_sr,
            use_adaptive_wsd=bool(use_adaptive_wsd),
        )
    )
    return {
        "val_ic": val_ic,
        "val_sr": val_sr,
        "val_icir": val_icir,
        "val_crps": val_crps,
        "val_score": val_score,
        "val_has_nan": bool(val_invalid),
        "val_mean_turnover": float(port_m["mean_turnover"]),
        "periods_per_year": float(port_m["periods_per_year"]),
    }


def _iter_v12_7_epoch_windows_h2d(
    sessions: Any,
    device: torch.device,
    *,
    window_sessions: int,
    keys: tuple[str, ...],
    min_investable: int = 16,
    max_abs_y: float | None = None,
) -> Any:
    """Epoch-lifetime persistent H2D streamer grouping sessions into exact raw windows.

    Maintains a single reader thread, single CUDA copy stream, single pair of events and pinned
    host slabs across the entire epoch (1x instead of N/window_sessions per epoch). Attaches the
    raw window index BEFORE `min_investable` filtering and enforces the exact `< 4` raw-tail rule.
    """
    n_total = len(sessions)
    win_sz = int(window_sessions)
    if win_sz < 4:
        return
    tail = n_total % win_sz
    raw_limit = n_total - tail if tail < 4 else n_total
    if raw_limit <= 0:
        return

    def _raw_tagged() -> Any:
        raw_it = iter(sessions)
        try:
            for raw_idx in range(raw_limit):
                try:
                    sess = next(raw_it)
                except StopIteration:
                    return
                tagged = dict(sess)
                tagged["_v127_win_id"] = raw_idx // win_sz
                yield tagged
        finally:
            close_fn = getattr(raw_it, "close", None)
            if callable(close_fn):
                close_fn()

    from run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import _iter_v12_sessions_h2d

    stream_keys = (*keys, "_v127_win_id")
    h2d_it = _iter_v12_sessions_h2d(
        _raw_tagged(),
        device,
        keys=stream_keys,
        min_valid=0,
        min_investable=min_investable,
        max_abs_y=max_abs_y,
    )
    try:
        sentinel = object()
        lookahead: list[Any] = [next(h2d_it, sentinel)]
        while lookahead[0] is not sentinel:
            cur_wid = int(lookahead[0]["_v127_win_id"])

            def _one_window(_wid: int = cur_wid) -> Any:
                while lookahead[0] is not sentinel and int(lookahead[0]["_v127_win_id"]) == _wid:
                    item = lookahead[0]
                    lookahead[0] = next(h2d_it, sentinel)
                    yield item

            yield cur_wid, _one_window()
            while lookahead[0] is not sentinel and int(lookahead[0]["_v127_win_id"]) == cur_wid:
                lookahead[0] = next(h2d_it, sentinel)
    finally:
        close_h2d = getattr(h2d_it, "close", None)
        if callable(close_h2d):
            close_h2d()


def _train_dfl_model(
    *,
    arch: str,
    market: str,
    dataset_arm: str,
    phase2_dir: Path,
    out_dir: Path,
    device: torch.device,
    window_sessions: int = 12,
    max_epochs: int = 10,
    seed: int = 42,
    data_root: Path | None = None,
    blocks: str = "verified",
    min_epochs: int = 4,
    patience: int = 3,
    splits: dict[str, Any] | None = None,
    hooks: Any | None = None,
    use_adaptive_wsd: bool = True,
    warmdown_epochs: int = 3,
    overfit_gap_patience: int = 3,
    min_abs_erank: float = 1.005,
    min_erank_ratio: float = 0.0,
    vol_equivariant_tail: bool = True,
    pre_scale_align: bool = True,
    pre_proper_prob_head: bool = True,
    dfl_warmup_epochs: int = 2,
    dfl_turnover_floor: float = 0.15,
    gpu_ema_max_params: int = 250_000_000,
) -> dict[str, Any]:
    import train_and_certify_5families_fp32 as s6

    # v13: every session of the full history, read lazily from the session store; the arm names
    # of the reference loader map one to one onto the v13 arms.
    arm_tag = _V13_ARM.get(dataset_arm, dataset_arm)
    if splits is not None:
        supplied_arm = str(splits.get("dataset_arm", arm_tag))
        supplied_arm = _V13_ARM.get(supplied_arm, supplied_arm)
        if arm_tag == "v14_window_2020_2023" and supplied_arm != "v14_window_2020_2023":
            raise ValueError(
                f"V12.7 split arm mismatch: requested {arm_tag!r}, supplied {supplied_arm!r}"
            )
        arm_tag = supplied_arm
    elif arm_tag == "v14_window_2020_2023" and data_root is None:
        raise ValueError(
            "V12.7 fail-closed: v14_window_2020_2023 requires --data-root (v13 calendar store); "
            "refusing legacy modern 120/120/252 fallback"
        )
    rid = f"v12_7__DFL_SHARPE_{arch}__{market}__{arm_tag}__s{seed}"
    pre_npz = out_dir / "npz" / market / f"{rid}.npz"
    post_npz = out_dir / "npz" / market / f"{rid}__posttrain_aligned.npz"
    ckpt_p = out_dir / "checkpoints" / f"{rid}__w{int(window_sessions)}.best.pt"
    cfg_p = out_dir / "checkpoints" / f"{rid}.config.json"
    rec_p = out_dir / "records" / f"{rid}.json"
    tel_p = out_dir / "telemetry" / f"{rid}.jsonl"
    for d_mk in (ckpt_p.parent, rec_p.parent, tel_p.parent):
        d_mk.mkdir(parents=True, exist_ok=True)

    # F-18: Seal caller-supplied splits first (fast in-memory check), then enforce pre-2024
    # holdout firewall on any pre-existing NPZ (canonical arm_tag AND raw dataset_arm alias)
    # BEFORE triggering disk split loading (`load_v13_splits` / `_load_full_unreduced_splits`).
    if splits is not None:
        assert_splits_strictly_pre_2024(splits)
    for _cand_arm in dict.fromkeys((arm_tag, str(dataset_arm))):
        _cand_rid = f"v12_7__DFL_SHARPE_{arch}__{market}__{_cand_arm}__s{seed}"
        for _cand_npz in (
            out_dir / "npz" / market / f"{_cand_rid}.npz",
            out_dir / "npz" / market / f"{_cand_rid}__posttrain_aligned.npz",
        ):
            if _cand_npz.is_file():
                assert_npz_strictly_pre_2024(_cand_npz)

    # Load and seal splits BEFORE checking cached receipt so split + scaler fingerprints match!
    if splits is not None:
        pass
    elif data_root is not None:
        from mars_titan.data.dataset_v13 import build_block_transforms, load_v13_splits

        if blocks == "none":
            transforms: list[Any] = []
        elif blocks == "verified":
            transforms = list(build_block_transforms(market, data_root, dataset_arm=arm_tag))
        else:
            names = [b.strip() for b in blocks.split(",") if b.strip()]
            transforms = list(build_block_transforms(market, data_root, names, dataset_arm=arm_tag))
        splits = load_v13_splits(market, arm_tag, data_root, transforms=transforms)
        assert_splits_strictly_pre_2024(splits)
    else:
        splits = _load_full_unreduced_splits(
            market=market, dataset_arm=dataset_arm, phase2_dir=phase2_dir
        )
        assert_splits_strictly_pre_2024(splits)

    if arm_tag == "v14_window_2020_2023":
        from mars_titan.data.dataset_v13 import (
            WINDOW_2020_TRAIN_START_DAY,
            WINDOW_2020_VAL_START_DAY,
        )

        tr_d_attr = getattr(splits["train"], "day_ints", None)
        tr_days_chk = (
            np.asarray(tr_d_attr() if callable(tr_d_attr) else tr_d_attr, dtype=np.int64)
            if tr_d_attr is not None
            else np.asarray([int(s["day_int"]) for s in splits["train"]], dtype=np.int64)
        )
        if (
            tr_days_chk.size == 0
            or int(tr_days_chk.min()) < WINDOW_2020_TRAIN_START_DAY
            or int(tr_days_chk.max()) >= WINDOW_2020_VAL_START_DAY
        ):
            raise ValueError(
                "V12.7 fail-closed: supplied v14_window_2020_2023 train split violates "
                f"calendar bounds [{WINDOW_2020_TRAIN_START_DAY}, {WINDOW_2020_VAL_START_DAY})"
            )

    if hooks is None and rec_p.is_file() and pre_npz.is_file() and post_npz.is_file():
        assert_npz_strictly_pre_2024(pre_npz)
        assert_npz_strictly_pre_2024(post_npz)
        cached_rec = json.loads(rec_p.read_text(encoding="utf-8"))
        cached_fv = int(
            cached_rec.get(
                "val_score_formula_version",
                (cached_rec.get("v14_pre_upgrades") or {}).get("val_score_formula_version", 1),
            )
            or 1
        )
        cur_ds_sha = str(splits.get("dataset_sha256", "")).strip()
        cur_sc_sha = str(splits.get("scaler_sha256", "")).strip()
        rec_ds_sha = str(cached_rec.get("dataset_sha256", "")).strip()
        rec_sc_sha = str(cached_rec.get("scaler_sha256", "")).strip()
        rec_pre_sha = str(cached_rec.get("pre_npz_sha256", "")).strip()
        rec_post_sha = str(cached_rec.get("post_npz_sha256", "")).strip()
        cached_arm = _V13_ARM.get(
            str(cached_rec.get("dataset_arm", "")), str(cached_rec.get("dataset_arm", ""))
        )
        cur_blocks = sorted((splits.get("block_layout") or {}).keys())
        need_scaler_sha = bool(cur_blocks) or (
            arm_tag == "v14_window_2020_2023" and str(blocks).strip().lower() != "none"
        )
        ds_ok = bool(cur_ds_sha) and (rec_ds_sha == cur_ds_sha)
        sc_ok = (rec_sc_sha == cur_sc_sha) and (bool(cur_sc_sha) if need_scaler_sha else True)
        arm_ok = cached_arm == arm_tag
        npz_sha_ok = (
            bool(rec_pre_sha)
            and bool(rec_post_sha)
            and (_sha256_file(pre_npz) == rec_pre_sha)
            and (_sha256_file(post_npz) == rec_post_sha)
        )
        if (
            cached_fv == int(_V12_7_VAL_SCORE_FORMULA_VERSION)
            and ds_ok
            and sc_ok
            and arm_ok
            and npz_sha_ok
        ):
            print(f"[V12.7-DFL][SKIP] {rid} already complete (resume)", flush=True)
            return cached_rec
        print(
            f"[V12.7-DFL][RESCORE] {rid} cached mismatch (fv={cached_fv}, ds_ok={ds_ok}, "
            f"sc_ok={sc_ok}, arm_ok={arm_ok}, npz_sha_ok={npz_sha_ok}); "
            "refusing stale/mismatched cached receipt",
            flush=True,
        )
    s0 = splits["train"][0]
    d_in = int(_extract_session_x(s0, torch.device("cpu")).shape[-1])
    mac0 = _extract_macro(s0, torch.device("cpu"))
    d_macro = int(mac0.shape[-1]) if mac0 is not None else 0
    if hasattr(splits["train"], "n_rows"):
        n_obs = int(splits["train"].n_rows())
    else:
        n_obs = sum(int(s["target_returns"].shape[0]) for s in splits["train"])

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if arch == "PARETO_APEX":
        model: torch.nn.Module = MarsTitanV12ParetoApexNet(
            d_in=d_in,
            d_macro=d_macro,
            d_model=384,
            d_ff=1152,
            n_layers=4,
            pre_scale_align=bool(pre_scale_align),
            pre_proper_prob_head=bool(pre_proper_prob_head),
        ).to(device=device, dtype=torch.float32)
        # Bugfix #2: split 1D norms/biases/scalar priors to weight_decay=0.0!
        groups = _build_pareto_apex_param_groups(model, lr=2.5e-4, weight_decay=3e-4)
        if pre_scale_align or pre_proper_prob_head:
            groups = split_pre_calibration_param_group(model, groups, cal_lr=5e-3)
        opt = FactoredCautiousAdamWFP32(groups, lr=2.5e-4)
        hidden_dim_val = 384
        model_cfg: dict[str, Any] = {
            "arch": "PARETO_APEX",
            "d_in": int(d_in),
            "d_macro": int(d_macro),
            "d_model": 384,
            "d_ff": 1152,
            "n_layers": 4,
            "lr": 2.5e-4,
            "weight_decay": 3e-4,
            "pareto_apex_1d_no_decay": True,
        }
    else:
        cfg = CompletePScalingLawConfig(
            d_model=384,
            d_ff_shared=512,
            d_ff_expert=512,
            n_layers=3,
            n_loops=2,
            n_shared_experts=1,
            n_routed_experts=8,
            top_k=2,
            use_symplectic_loop=True,
            use_fisher_shrinkage=True,
        )
        model = MarsTitanScalableMoELoopNet(d_in=d_in, d_macro=d_macro, cfg=cfg, drop_path=0.03).to(
            device=device, dtype=torch.float32
        )
        if pre_scale_align or pre_proper_prob_head:
            model.head.enable_pre_calibration(
                pre_scale_align=bool(pre_scale_align),
                pre_proper_prob_head=bool(pre_proper_prob_head),
            )
        groups, _ = compute_completep_param_groups(model, n_train_obs=n_obs)
        if pre_scale_align or pre_proper_prob_head:
            groups = split_pre_calibration_param_group(model, groups, cal_lr=5e-3)
        opt = FactoredCautiousAdamWFP32(groups, lr=cfg.base_lr)
        hidden_dim_val = int(cfg.d_model)
        model_cfg = {
            "arch": arch,
            "d_in": int(d_in),
            "d_macro": int(d_macro),
            **dataclasses.asdict(cfg),
            "drop_path": 0.03,
        }

    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 3)
    crit = StrictFP32MultiTaskLosses(vol_equivariant_tail=bool(vol_equivariant_tail)).to(device)
    famo = FinanceFAMO(n_tasks=6, device=device, lr=0.015, ema_decay=0.90)
    # Realistic market-specific differentiable turnover cost rate (CN includes stamp duty!)
    base_cost_rate = 0.0020 if market == "CN" else 0.0010
    base_w_dfl = 0.45
    dfl = DecisionFocusedNetSharpeLoss(
        cost_rate=base_cost_rate,
        sortino_weight=0.35,
        return_weight=25.0,
        neutralize_factors=True,
    ).to(device)

    from run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 import (
        _V12_H2D_KEYS,
        _count_investable_train_sessions,
    )

    train_s = splits["train"]
    n_tr = len(train_s)
    max_abs_y = 5.0 if vol_equivariant_tail else None
    # Decision-time investable step planning ONLY (zero future-label leakage into warmup LR!)
    valid_flags = _count_investable_train_sessions(train_s, min_investable=16)
    steps_per_epoch = max(
        1,
        sum(
            1
            for st_i in range(0, n_tr, max(1, int(window_sessions)))
            if min(n_tr - st_i, int(window_sessions)) >= 4
            and sum(valid_flags[st_i : st_i + int(window_sessions)]) >= 3
        ),
    )
    warmup_steps_ep1 = max(1, int(round(0.25 * float(steps_per_epoch))))
    ep_cap = int(max_epochs) if int(max_epochs) > 0 else (200 if use_adaptive_wsd else 1_000_000)

    conv_ctrl: AdaptiveLearningConvergenceController | None = None
    weight_ema: Any = None
    swa_mode = "disabled"
    rank_probe: HiddenRankFloorRegularizer | None = None
    if use_adaptive_wsd:
        conv_ctrl = AdaptiveLearningConvergenceController(
            AdaptiveConvergenceConfig(
                min_epochs=max(1, int(min_epochs)),
                max_epochs=max(1, int(ep_cap)),
                patience=max(1, int(patience)),
                warmdown_epochs=max(0, int(warmdown_epochs)),
                overfit_gap_patience=max(1, int(overfit_gap_patience)),
                min_abs_erank=float(min_abs_erank),
                min_erank_ratio=float(min_erank_ratio),
            ),
            optimizer=opt,
        )
        weight_ema, swa_mode = build_v14_swa_tracker(
            model, gpu_ema_max_params=gpu_ema_max_params, decay=0.99
        )
    if use_adaptive_wsd or hooks is not None:
        rank_probe = HiddenRankFloorRegularizer(w_var=0.0, w_cov=0.0).to(device)
    is_cpu_swa = swa_mode == "cpu_epoch_boundary_swa"

    v14_flags: dict[str, Any] = {
        "use_adaptive_wsd": bool(use_adaptive_wsd),
        "warmdown_epochs": int(warmdown_epochs),
        "overfit_gap_patience": int(overfit_gap_patience),
        "min_abs_erank": float(min_abs_erank),
        "min_erank_ratio": float(min_erank_ratio),
        "warmup_epoch_frac": 0.25 if use_adaptive_wsd else 0.0,
        "vol_equivariant_tail": bool(vol_equivariant_tail),
        "pre_scale_align": bool(pre_scale_align),
        "pre_proper_prob_head": bool(pre_proper_prob_head),
        "dfl_warmup_epochs": int(dfl_warmup_epochs),
        "dfl_turnover_floor": float(dfl_turnover_floor),
        "pareto_apex_1d_no_decay": True,
        "swa_mode": swa_mode,
    }

    cfg_payload = {
        "trainer": "v12_7",
        "record_id": rid,
        "arch": arch,
        "market": market,
        "dataset_arm": arm_tag,
        "seed": int(seed),
        "d_in": int(d_in),
        "d_macro": int(d_macro),
        "window_sessions": int(window_sessions),
        "min_epochs": int(min_epochs),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "dfl_cost_rate": float(base_cost_rate),
        "dfl_sortino_weight": 0.35,
        "dfl_return_weight": 25.0,
        "dfl_neutralize_factors": True,
        "model_config": model_cfg,
        "precision": "fp32_strict",
        **v14_flags,
    }
    cfg_text = json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n"
    cfg_tmp = cfg_p.with_name(cfg_p.name + ".tmp")
    cfg_tmp.write_text(cfg_text, encoding="utf-8")
    os.replace(cfg_tmp, cfg_p)
    if hooks is not None and getattr(hooks, "ckpt_dir", None) is not None:
        hook_cfg = Path(hooks.ckpt_dir) / "config.json"
        hook_cfg.parent.mkdir(parents=True, exist_ok=True)
        hook_tmp = hook_cfg.with_name(hook_cfg.name + ".tmp")
        hook_tmp.write_text(cfg_text, encoding="utf-8")
        os.replace(hook_tmp, hook_cfg)

    print(
        f"[V12.7-DFL][START] {rid} | params={n_params_m}M train_sess={n_tr} "
        f"window={window_sessions} valid_windows={steps_per_epoch} cost_rate={base_cost_rate} "
        f"dfl_wu={dfl_warmup_epochs} wsd={use_adaptive_wsd} "
        f"pre_cal=({pre_scale_align},{pre_proper_prob_head}) vol_tail={vol_equivariant_tail}",
        flush=True,
    )
    t0 = time.monotonic()
    best_val_score = float("-inf")
    best_val_ic = -1e9
    best_ep = 0
    has_valid_best_ckpt = False
    best_ckpt_sha256 = ""
    no_imp = 0
    start_ep = 1
    epochs_ran = 0
    stop_reason = "max_epochs"
    opt_steps_done = 0
    wd_step_cur = 0
    actual_steps_per_epoch = steps_per_epoch
    wd_total_steps = max(1, max(1, int(warmdown_epochs)) * actual_steps_per_epoch)
    dfl_cost_scale = 1.0
    dfl_to_floor_triggered_any = False
    if hooks is not None:
        hooks.on_model(model, rid=rid, diag={"total_params_m": n_params_m})
        resumed = hooks.on_train_start(model, opt, famo)
        if resumed:
            start_ep = int(resumed["next_epoch"])
            best_val_ic = float(resumed["best_val_ic"])
            best_val_score = float(resumed.get("best_val_score", best_val_ic))
            best_ep = int(resumed["best_epoch"])
            no_imp = int(resumed["no_improve"])
            epochs_ran = start_ep - 1
            if conv_ctrl is not None and isinstance(resumed.get("conv_ctrl_state"), dict):
                conv_ctrl.load_state_dict(resumed["conv_ctrl_state"], optimizer=opt)
                if not conv_ctrl.in_warmdown and (
                    getattr(conv_ctrl, "_stale_warmdown_cleared", False)
                    or conv_ctrl.epochs_run < conv_ctrl.effective_min_epochs
                ):
                    conv_ctrl.restore_base_optimizer_hyperparams(opt)
                if conv_ctrl.should_stop:
                    start_ep = ep_cap + 1
                    stop_reason = str(conv_ctrl.stop_reason or "converged_after_wsd_warmdown")
            w_st = resumed.get("weight_ema_state")
            if weight_ema is not None and isinstance(w_st, dict):
                w_kind = w_st.get("kind")
                if w_kind is None or str(w_kind) == swa_mode:
                    if not (
                        swa_mode == "cpu_epoch_boundary_swa"
                        and int(w_st.get("swa_count", 0) or 0) == 0
                        and int(w_st.get("num_updates", 0) or 0) > 0
                    ):
                        weight_ema.load_state_dict(w_st)
            saved_sha = ""
            resumed_score_ver = 1
            saved_has_valid_best: bool | None = None
            if isinstance(resumed.get("extra_state"), dict):
                ex = resumed["extra_state"]
                opt_steps_done = int(ex.get("opt_steps_done", 0))
                wd_step_cur = int(ex.get("wd_step_cur", 0))
                actual_steps_per_epoch = max(
                    1, int(ex.get("actual_steps_per_epoch", actual_steps_per_epoch))
                )
                wd_total_steps = max(1, int(ex.get("wd_total_steps", wd_total_steps)))
                dfl_cost_scale = float(ex.get("dfl_cost_scale", 1.0))
                dfl_to_floor_triggered_any = bool(ex.get("dfl_to_floor_triggered", False))
                saved_sha = str(ex.get("best_ckpt_sha256", "") or "")
                resumed_score_ver = int(ex.get("val_score_formula_version", 1))
                if "has_valid_best_ckpt" in ex and ex["has_valid_best_ckpt"] is not None:
                    saved_has_valid_best = bool(ex["has_valid_best_ckpt"])
            import stat as _stat

            def _is_reg_file_strict(p: Path) -> bool:
                try:
                    return _stat.S_ISREG(os.stat(p).st_mode)
                except (FileNotFoundError, NotADirectoryError):
                    return False

            best_ckpt_sha256 = saved_sha
            has_valid_best_ckpt = bool(
                (saved_has_valid_best is not False)
                and best_ep > 0
                and _is_reg_file_strict(ckpt_p)
                and ((not saved_sha) or _sha256_file(ckpt_p) == saved_sha)
            )
            # Rescore legacy (`formula_version < 2`) best checkpoint on sealed `val` before
            # comparing new epochs so historical uncapped-Sharpe scores never distort selection!
            if resumed_score_ver < _V12_7_VAL_SCORE_FORMULA_VERSION:
                if has_valid_best_ckpt:
                    import pickle
                    import zipfile

                    live_sd_backup = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    try:
                        loaded_ok = True
                        try:
                            best_sd_loaded = torch.load(
                                ckpt_p, map_location="cpu", weights_only=True
                            )
                            load_state_dict_inplace_cpu(
                                model, best_sd_loaded, allow_missing_pre_cal=True
                            )
                        except (
                            RuntimeError,
                            ValueError,
                            KeyError,
                            TypeError,
                            EOFError,
                            OSError,
                            pickle.UnpicklingError,
                            zipfile.BadZipFile,
                        ) as _ck_err:
                            import errno as _errno

                            if isinstance(_ck_err, (torch.OutOfMemoryError, MemoryError)) or (
                                isinstance(_ck_err, OSError)
                                and getattr(_ck_err, "errno", None)
                                in (
                                    _errno.ENOMEM,
                                    _errno.EAGAIN,
                                    _errno.EINTR,
                                    _errno.EIO,
                                    _errno.ENFILE,
                                    _errno.EMFILE,
                                )
                            ):
                                raise
                            # Corrupt, mismatched, or wrong-shaped legacy `best.pt`: invalidate!
                            loaded_ok = False
                            best_val_score = float("-inf")
                            best_val_ic = float("-inf")
                            best_ep = 0
                            best_ckpt_sha256 = ""
                            has_valid_best_ckpt = False
                        if loaded_ok:
                            # Do NOT swallow transient OOM / runtime errors during validation eval:
                            # propagate cleanly without persisting `has_valid_best_ckpt=False`!
                            re_val = _eval_v12_7_val_metrics(
                                model,
                                splits["val"],
                                device=device,
                                base_cost_rate=base_cost_rate,
                                use_adaptive_wsd=bool(use_adaptive_wsd),
                                market=market,
                                neutralize_factors=bool(dfl.neutralize_factors),
                            )
                            re_score = float(re_val["val_score"])
                            re_ic = float(re_val["val_ic"])
                            if (not re_val.get("val_has_nan", False)) and math.isfinite(re_score):
                                best_val_score = re_score
                                best_val_ic = re_ic
                            else:
                                best_val_score = float("-inf")
                                best_val_ic = float("-inf")
                                best_ep = 0
                                best_ckpt_sha256 = ""
                                has_valid_best_ckpt = False
                    finally:
                        load_state_dict_inplace_cpu(model, live_sd_backup)
                        del live_sd_backup
                else:
                    best_val_score = float("-inf")
                    best_val_ic = float("-inf")
                    best_ep = 0
                    best_ckpt_sha256 = ""
                    has_valid_best_ckpt = False
                if conv_ctrl is not None:
                    conv_ctrl.best_val_score = best_val_score
                    conv_ctrl._last_significant_score = best_val_score
                    if not has_valid_best_ckpt:
                        conv_ctrl.best_val_epoch = 0
                # Persist upgraded `val_score_formula_version` & invalidation state immediately
                # so terminal (`start_ep > ep_cap`) or mid-epoch resumes never repeat rescoring!
                persist_fn = getattr(hooks, "persist_resumed_state", None)
                if callable(persist_fn):
                    persist_fn(
                        epoch=epochs_ran,
                        best_val_ic=best_val_ic,
                        best_val_score=best_val_score,
                        best_epoch=best_ep,
                        no_improve=no_imp,
                        model=model,
                        optimizer=opt,
                        famo=famo,
                        conv_ctrl_state=conv_ctrl.state_dict() if conv_ctrl is not None else None,
                        weight_ema_state=swa_state_dict_cpu(weight_ema),
                        extra_state=dict(
                            opt_steps_done=int(opt_steps_done),
                            wd_step_cur=int(wd_step_cur),
                            wd_total_steps=int(wd_total_steps),
                            actual_steps_per_epoch=int(actual_steps_per_epoch),
                            dfl_cost_scale=float(dfl_cost_scale),
                            dfl_to_floor_triggered=bool(dfl_to_floor_triggered_any),
                            best_ckpt_sha256=best_ckpt_sha256,
                            has_valid_best_ckpt=bool(has_valid_best_ckpt),
                            val_score_formula_version=_V12_7_VAL_SCORE_FORMULA_VERSION,
                        ),
                    )

    v127_keys = (*_V12_H2D_KEYS, "asset_ids", "exposures", "realized_vol", "is_investable_liq")
    use_pre_cal = bool(pre_scale_align or pre_proper_prob_head)
    moe_acc = MoELoadBiasAccumulator(model)

    try:
        for ep in range(start_ep, ep_cap + 1):
            model.train()
            ep_t0 = time.monotonic()
            ep_started_in_warmdown = bool(conv_ctrl is not None and conv_ctrl.in_warmdown)
            if conv_ctrl is not None and ep >= 2 and not conv_ctrl.in_warmdown:
                conv_ctrl.restore_base_optimizer_hyperparams(opt)

            dfl_mult, w_dfl_eff, c_eff = _compute_dfl_epoch_schedule(
                ep,
                base_w_dfl=base_w_dfl,
                base_cost_rate=base_cost_rate,
                dfl_warmup_epochs=dfl_warmup_epochs,
                dfl_cost_scale=dfl_cost_scale,
            )
            dfl.cost_rate = float(c_eff)

            ep_loss_t: list[torch.Tensor] = []
            ep_dfl_t: list[torch.Tensor] = []
            ep_gnorm_t: list[torch.Tensor] = []
            ep_to_t: list[torch.Tensor] = []
            ep_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_sum = torch.zeros((), device=device, dtype=torch.float32)
            ep_er_cnt = torch.zeros((), device=device, dtype=torch.float32)
            ep_skipped = 0
            step_in_ep = 0
            dfl_prev_state: _DFLCarryState | None = None

            # Strictly chronological contiguous windows streamed via 1 epoch-lifetime H2D pipeline!
            with contextlib.closing(
                _iter_v12_7_epoch_windows_h2d(
                    train_s,
                    device,
                    window_sessions=window_sessions,
                    keys=v127_keys,
                    min_investable=16,
                    max_abs_y=max_abs_y,
                )
            ) as epoch_windows:
                for _win_id, window_iter in epoch_windows:
                    opt.zero_grad(set_to_none=True)
                    moe_acc.reset()
                    w_preds, w_ys, w_aids, w_exps, w_inv_masks, w_target_masks = (
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    tl_acc = []
                    gib_acc = []
                    huber_acc = []
                    scale_acc = []
                    prob_acc = []
                    win_ic_sum = torch.zeros((), device=device, dtype=torch.float32)
                    win_ic_cnt = torch.zeros((), device=device, dtype=torch.float32)
                    win_er_sum = torch.zeros((), device=device, dtype=torch.float32)
                    win_er_cnt = torch.zeros((), device=device, dtype=torch.float32)

                    # Decision-time `min_investable=16` filter ONLY (zero future-label dropping!)
                    for sess in window_iter:
                        x = _extract_session_x(sess, device)
                        mac = _extract_macro(sess, device)
                        y1 = sess["target_returns"][:, 0].to(
                            device=device, dtype=torch.float32, non_blocking=True
                        )
                        hm = sess.get("horizon_mask")
                        y_ok = torch.isfinite(y1)
                        if max_abs_y is not None:
                            y_ok = y_ok & (y1.abs() <= max_abs_y)
                        if isinstance(hm, torch.Tensor) and int(hm.shape[0]) == int(y1.shape[0]):
                            y_ok = y_ok & (hm[:, 0].to(device=device, non_blocking=True) > 0.5)
                        tv_m = sess.get("target_valid_mask")
                        if isinstance(tv_m, torch.Tensor) and int(tv_m.numel()) == int(y1.shape[0]):
                            y_ok = y_ok & tv_m.to(
                                device=device, dtype=torch.bool, non_blocking=True
                            ).reshape(-1)
                        inv_s = sess.get("is_investable_liq")
                        if isinstance(inv_s, torch.Tensor) and int(inv_s.numel()) == int(
                            y1.shape[0]
                        ):
                            inv_ok = inv_s.to(
                                device=device, dtype=torch.bool, non_blocking=True
                            ).reshape(-1)
                        else:
                            inv_ok = torch.ones_like(y_ok, dtype=torch.bool)
                        y1_tr = (
                            torch.where(y_ok, y1, 0.0)
                            if vol_equivariant_tail
                            else torch.where(y_ok, y1.clamp(-0.50, 0.50), 0.0)
                        )
                        sv = (
                            extract_realized_vol_tensor(sess, device, expected_len=int(y1.shape[0]))
                            if vol_equivariant_tail
                            else None
                        )
                        with (
                            torch.amp.autocast(device_type=device.type, enabled=False),
                            moe_acc.capture_forward(),
                        ):
                            out = model(x, macro=mac)
                        tl = crit(out, y1_tr, mask=y_ok, sigma_vol=sv)
                        tl_acc.append(tl)
                        gib_acc.append(out["gib_loss"])
                        if use_pre_cal:
                            pcal = crit.pre_calibration_losses(out, y1_tr, mask=y_ok, sigma_vol=sv)
                            scale_acc.append(pcal["scale_loss"])
                            prob_acc.append(pcal["prob_loss"])
                        # Zero-sync masked Huber anchor (standardized when enabled)
                        y_ok_f = y_ok.to(dtype=torch.float32)
                        huber_el = crit.point_huber_loss_per_row(out["y_hat"], y1_tr, sv)
                        huber_acc.append((huber_el * y_ok_f).sum() / y_ok_f.sum().clamp_min(1.0))
                        if use_adaptive_wsd or hooks is not None:
                            with torch.no_grad():
                                p_det = deployed_cross_sectional_alpha(out).detach().float()
                                ic_v, act_v = _cross_sectional_rank_ic_tensor(
                                    p_det.unsqueeze(0),
                                    y1_tr.detach().float().unsqueeze(0),
                                    valid_mask=y_ok.unsqueeze(0),
                                )
                                act_f = act_v.to(dtype=torch.float32).sum()
                                win_ic_sum = (
                                    win_ic_sum + (ic_v * act_v.to(dtype=torch.float32)).sum()
                                )
                                win_ic_cnt = win_ic_cnt + act_f
                                lat_h = out.get("latent_h")
                                if (
                                    rank_probe is not None
                                    and isinstance(lat_h, torch.Tensor)
                                    and lat_h.ndim >= 2
                                    and int(lat_h.shape[0]) >= 4
                                ):
                                    rp_out = rank_probe(
                                        lat_h.detach(), valid_mask=inv_ok, rank_only=True
                                    )
                                    er_v = rp_out["participation_rank"]
                                    er_ok = (
                                        torch.isfinite(er_v)
                                        & (er_v >= 0.0)
                                        & (rp_out["active_rows"] >= 4.0)
                                    )
                                    win_er_sum = win_er_sum + torch.where(er_ok, er_v, 0.0)
                                    win_er_cnt = win_er_cnt + er_ok.to(dtype=torch.float32)
                        w_preds.append(differentiable_deployed_direction(out))
                        w_ys.append(y1_tr)
                        w_aids.append(sess["asset_ids"].to(device=device, non_blocking=True))
                        w_exps.append(
                            sess["exposures"].to(
                                device=device, dtype=torch.float32, non_blocking=True
                            )
                        )
                        # Decision-time `inv_ok` forms holdings; future `y_ok` scores returns!
                        w_inv_masks.append(inv_ok)
                        w_target_masks.append(y_ok)

                    if len(w_preds) < 3:
                        moe_acc.reset()
                        continue
                    if w_dfl_eff > 0.0:
                        dfl_out, next_dfl_state = _forward_dfl_window_with_carry(
                            dfl,
                            w_preds,
                            w_ys,
                            w_aids,
                            w_exps,
                            w_inv_masks,
                            target_masks=w_target_masks,
                            prev_state=dfl_prev_state,
                        )
                    else:
                        with torch.no_grad():
                            dfl_out, next_dfl_state = _forward_dfl_window_with_carry(
                                dfl,
                                w_preds,
                                w_ys,
                                w_aids,
                                w_exps,
                                w_inv_masks,
                                target_masks=w_target_masks,
                                prev_state=dfl_prev_state,
                            )
                    mean_tl = torch.stack(tl_acc).mean(dim=0)
                    loss_mt = famo.combine_losses(mean_tl)
                    huber_mean = torch.stack(huber_acc).mean()
                    gib_mean = torch.stack(gib_acc).mean()
                    loss_tot = loss_mt + 2.0 * huber_mean + 0.005 * gib_mean
                    if w_dfl_eff > 0.0:
                        loss_tot = loss_tot + w_dfl_eff * dfl_out["loss"]
                    loss_comps: dict[str, Any] = {
                        "task_losses": mean_tl,
                        "dfl_loss": dfl_out["loss"],
                        "huber_anchor": huber_mean,
                        "gib_loss": gib_mean,
                    }
                    if use_pre_cal and scale_acc:
                        sc_mean = torch.stack(scale_acc).mean()
                        pr_mean = torch.stack(prob_acc).mean()
                        loss_tot = loss_tot + sc_mean + pr_mean
                        if pre_scale_align:
                            loss_comps["scale_align"] = sc_mean
                        if pre_proper_prob_head:
                            loss_comps["proper_prob"] = pr_mean
                    if hooks is not None:
                        hooks.on_loss("train", loss_tot, loss_comps)
                    loss_tot.backward()
                    g_norm = clip_grad_norm_decoupled(model, 1.0)
                    loss_ok_t = (
                        torch.isfinite(loss_tot.detach()).all()
                        & torch.isfinite(mean_tl.detach()).all()
                        & torch.isfinite(huber_mean.detach()).all()
                        & torch.isfinite(gib_mean.detach()).all()
                    )
                    if w_dfl_eff > 0.0:
                        loss_ok_t = loss_ok_t & torch.isfinite(dfl_out["loss"].detach()).all()
                    g_ok_t = (
                        torch.isfinite(g_norm.detach()).all()
                        if isinstance(g_norm, torch.Tensor)
                        else torch.full(
                            (), math.isfinite(float(g_norm)), device=device, dtype=torch.bool
                        )
                    )
                    step_ok = bool((loss_ok_t & g_ok_t).item())
                    if step_ok:
                        if conv_ctrl is not None:
                            if conv_ctrl.in_warmdown:
                                conv_ctrl.step_warmdown_optimizer(
                                    opt,
                                    step_in_warmdown=wd_step_cur,
                                    total_warmdown_steps=wd_total_steps,
                                )
                                wd_step_cur += 1
                            elif ep == 1:
                                conv_ctrl.apply_linear_warmup_to_optimizer(
                                    opt,
                                    step_in_warmup=step_in_ep,
                                    total_warmup_steps=warmup_steps_ep1,
                                )
                        opt.step()
                        dfl_prev_state = next_dfl_state
                        if moe_acc.has_moe_layers:
                            moe_acc.step_and_reset(step_ok=True)
                        if weight_ema is not None and not is_cpu_swa:
                            weight_ema.update(step_idx=opt_steps_done)
                        opt_steps_done += 1
                        step_in_ep += 1
                        if use_adaptive_wsd or hooks is not None:
                            ep_ic_sum = ep_ic_sum + win_ic_sum
                            ep_ic_cnt = ep_ic_cnt + win_ic_cnt
                            ep_er_sum = ep_er_sum + win_er_sum
                            ep_er_cnt = ep_er_cnt + win_er_cnt
                        ep_loss_t.append(loss_tot.detach().float())
                        ep_dfl_t.append(dfl_out["loss"].detach().float())
                        ep_gnorm_t.append(g_norm.detach().float())
                        ep_to_t.append(dfl_out["mean_turnover"].detach().float())
                        mean_tl_det = mean_tl.detach()
                        if bool(torch.isfinite(mean_tl_det).all()):
                            famo.update_logits(mean_tl_det)
                    else:
                        opt.zero_grad(set_to_none=True)
                        if moe_acc.has_moe_layers:
                            moe_acc.reset()
                        ep_skipped += 1

            if step_in_ep > 0:
                actual_steps_per_epoch = int(step_in_ep)
            if is_cpu_swa and ep_started_in_warmdown and step_in_ep > 0 and weight_ema is not None:
                weight_ema.update()

            # Single epoch-end transfer for telemetry lists + scalar stats (ZERO inner-loop syncs!)
            if ep_loss_t:
                l_vals = torch.stack(ep_loss_t).cpu().tolist()
                d_vals = torch.stack(ep_dfl_t).cpu().tolist()
                g_vals = torch.stack(ep_gnorm_t).cpu().tolist()
                to_vals = torch.stack(ep_to_t).cpu().tolist()
                ep_loss = [v for v in l_vals if np.isfinite(v)]
                ep_dfl = [v for v in d_vals if np.isfinite(v)]
                ep_gnorm = [v for v in g_vals if np.isfinite(v)]
                ep_to = [v for v in to_vals if np.isfinite(v)]
                ep_skipped += len(l_vals) - len(ep_loss)
            else:
                ep_loss, ep_dfl, ep_gnorm, ep_to = [], [], [], []
            mean_to = float(np.mean(ep_to)) if ep_to else None
            dfl_cost_scale, dfl_to_floor_ep = _update_dfl_antifreeze(
                mean_to,
                w_dfl_eff=w_dfl_eff,
                c_eff=c_eff,
                dfl_cost_scale=dfl_cost_scale,
                turnover_floor=dfl_turnover_floor,
            )
            if dfl_to_floor_ep:
                dfl_to_floor_triggered_any = True

            # Evaluate strictly on `val` using institutional accounting & market calendar!
            val_m = _eval_v12_7_val_metrics(
                model,
                splits["val"],
                device=device,
                base_cost_rate=base_cost_rate,
                use_adaptive_wsd=bool(use_adaptive_wsd),
                market=market,
                neutralize_factors=bool(dfl.neutralize_factors),
            )
            val_has_nan = bool(val_m.get("val_has_nan", False))
            val_ic = float(val_m["val_ic"])
            val_sr = float(val_m["val_sr"])
            val_icir = float(val_m["val_icir"])
            val_crps = val_m["val_crps"]
            val_score = float(val_m["val_score"])
            vs = _snapshot_gpu_vram(device)
            epochs_ran = ep

            ep_train_loss: float | None = float(np.mean(ep_loss)) if ep_loss else None
            ep_gnorm_mean: float | None = float(np.mean(ep_gnorm)) if ep_gnorm else None
            ep_train_ic: float | None = None
            ep_erank: float | None = None
            if conv_ctrl is not None or hooks is not None:
                ic_er = torch.stack([ep_ic_sum, ep_ic_cnt, ep_er_sum, ep_er_cnt]).cpu().tolist()
                ep_train_ic = ic_er[0] / ic_er[1] if ic_er[1] > 0.0 else None
                ep_erank = ic_er[2] / ic_er[3] if ic_er[3] > 0.0 else None
            if conv_ctrl is not None:
                ctrl_out = conv_ctrl.step_epoch(
                    val_rank_ic=val_ic,
                    val_icir=val_icir,
                    val_crps=val_crps,
                    train_rank_ic=ep_train_ic,
                    train_loss=ep_train_loss,
                    grad_norm=ep_gnorm_mean,
                    erank=ep_erank,
                    hidden_dim=hidden_dim_val,
                    val_score_override=val_score,
                    steps_in_epoch=step_in_ep,
                )
                improved = bool(
                    (not val_has_nan)
                    and (step_in_ep > 0)
                    and (ctrl_out["is_best_epoch"] or not has_valid_best_ckpt)
                )
                no_imp = int(conv_ctrl.no_improve_epochs)
                if improved:
                    best_val_score = val_score
                    best_val_ic = val_ic
                    best_ep = ep
                    tmp = ckpt_p.with_suffix(".pt.tmp")
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, ckpt_p)
                    best_ckpt_sha256 = _sha256_file(ckpt_p)
                    has_valid_best_ckpt = True
                if ctrl_out["warmdown_just_started"]:
                    if weight_ema is not None and not is_cpu_swa:
                        weight_ema.swa_start_step = opt_steps_done
                    wd_total_steps = max(
                        1, max(1, int(warmdown_epochs)) * max(1, actual_steps_per_epoch)
                    )
                    wd_step_cur = 0
                converged = bool(ctrl_out["should_stop"])
                print(
                    f"[V12.7-DFL][EP {ep}] {rid} | val_IC={val_ic:.5f} val_SR={val_sr:+.2f} "
                    f"score={val_score:.5f} phase={conv_ctrl.phase} dfl_m={dfl_mult:.2f} "
                    f"to={mean_to if mean_to is not None else -1.0:.3f} "
                    f"wall={time.monotonic() - ep_t0:.1f}s "
                    f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
                    flush=True,
                )
            else:
                improved = bool(
                    (not val_has_nan)
                    and (step_in_ep > 0)
                    and math.isfinite(val_score)
                    and val_score > best_val_score
                )
                if improved:
                    best_val_score = val_score
                    best_val_ic = val_ic
                    best_ep = ep
                    no_imp = 0
                    tmp = ckpt_p.with_suffix(".pt.tmp")
                    torch.save(model.state_dict(), tmp)
                    os.replace(tmp, ckpt_p)
                    best_ckpt_sha256 = _sha256_file(ckpt_p)
                    has_valid_best_ckpt = True
                else:
                    no_imp += 1
                converged = ep >= int(min_epochs) and no_imp >= int(patience)
                print(
                    f"[V12.7-DFL][EP {ep}] {rid} | val_IC={val_ic:.5f} val_SR={val_sr:+.2f} "
                    f"wall={time.monotonic() - ep_t0:.1f}s "
                    f"VRAM={vs['vram_peak_alloc_mb']:.0f}MB/{vs['vram_peak_reserved_mb']:.0f}MB",
                    flush=True,
                )

            with tel_p.open("a", encoding="utf-8") as tel_fh:
                tel_fh.write(
                    json.dumps(
                        {
                            "record_id": rid,
                            "epoch": ep,
                            "steps": int(step_in_ep),
                            "steps_skipped_nonfinite": ep_skipped,
                            "train_loss_mean": float(np.mean(ep_loss)) if ep_loss else None,
                            "train_dfl_loss_mean": float(np.mean(ep_dfl)) if ep_dfl else None,
                            "train_mean_turnover": mean_to,
                            "dfl_warmup_mult": float(dfl_mult),
                            "dfl_w_eff": float(w_dfl_eff),
                            "dfl_cost_rate_eff": float(c_eff),
                            "dfl_cost_scale_next": float(dfl_cost_scale),
                            "dfl_to_floor_triggered": bool(dfl_to_floor_ep),
                            "grad_norm_mean": float(np.mean(ep_gnorm)) if ep_gnorm else None,
                            "grad_norm_p95": float(np.quantile(ep_gnorm, 0.95))
                            if ep_gnorm
                            else None,
                            "grad_norm_max": float(np.max(ep_gnorm)) if ep_gnorm else None,
                            "val_rank_ic": val_ic if math.isfinite(val_ic) else None,
                            "val_icir": val_icir,
                            "val_crps": val_crps,
                            "val_net_sharpe": val_sr if math.isfinite(val_sr) else None,
                            "val_score": val_score if math.isfinite(val_score) else None,
                            "train_rank_ic": ep_train_ic,
                            "erank": ep_erank,
                            "phase": str(conv_ctrl.phase) if conv_ctrl is not None else "fixed",
                            "lr_mult": float(conv_ctrl._last_lr_mult)
                            if conv_ctrl is not None
                            else 1.0,
                            "overfit_gap_strikes": int(conv_ctrl.overfit_gap_strikes)
                            if conv_ctrl is not None
                            else 0,
                            "erank_collapse_strikes": int(conv_ctrl.erank_collapse_strikes)
                            if conv_ctrl is not None
                            else 0,
                            "improved": bool(improved),
                            "epochs_without_improvement": no_imp,
                            "epoch_wall_sec": round(time.monotonic() - ep_t0, 2),
                            "vram_peak_alloc_mb": vs["vram_peak_alloc_mb"],
                            "vram_peak_reserved_mb": vs["vram_peak_reserved_mb"],
                        }
                    )
                    + "\n"
                )
            pause = hooks is not None and hooks.on_epoch_end(
                epoch=ep,
                val_ic=val_ic,
                best_val_ic=best_val_ic,
                best_epoch=best_ep,
                no_improve=no_imp,
                converged=converged,
                model=model,
                optimizer=opt,
                famo=famo,
                val_score=val_score,
                best_val_score=best_val_score,
                train_loss=ep_train_loss,
                grad_norm=ep_gnorm_mean,
                erank=ep_erank,
                val_crps=val_crps,
                lr_mult=float(conv_ctrl._last_lr_mult) if conv_ctrl is not None else 1.0,
                conv_ctrl_state=conv_ctrl.state_dict() if conv_ctrl is not None else None,
                weight_ema_state=swa_state_dict_cpu(weight_ema),
                extra_state=dict(
                    opt_steps_done=int(opt_steps_done),
                    wd_step_cur=int(wd_step_cur),
                    wd_total_steps=int(wd_total_steps),
                    actual_steps_per_epoch=int(actual_steps_per_epoch),
                    dfl_cost_scale=float(dfl_cost_scale),
                    dfl_to_floor_triggered=bool(dfl_to_floor_triggered_any),
                    best_ckpt_sha256=best_ckpt_sha256,
                    has_valid_best_ckpt=bool(has_valid_best_ckpt),
                    val_score_formula_version=_V12_7_VAL_SCORE_FORMULA_VERSION,
                ),
                epoch_extra=dict(
                    val_icir=val_icir,
                    val_net_sharpe=val_sr,
                    train_rank_ic=ep_train_ic,
                    steps_executed=int(step_in_ep),
                    dfl_to_floor_triggered=bool(dfl_to_floor_ep),
                    phase=str(conv_ctrl.phase) if conv_ctrl is not None else "fixed",
                    in_warmdown=bool(conv_ctrl.in_warmdown) if conv_ctrl is not None else False,
                    wd_mult=float(conv_ctrl._last_wd_mult) if conv_ctrl is not None else 1.0,
                    overfit_gap_strikes=int(conv_ctrl.overfit_gap_strikes)
                    if conv_ctrl is not None
                    else 0,
                    erank_collapse_strikes=int(conv_ctrl.erank_collapse_strikes)
                    if conv_ctrl is not None
                    else 0,
                ),
            )
            if converged:
                stop_reason = (
                    str(conv_ctrl.stop_reason or "converged_after_wsd_warmdown")
                    if conv_ctrl is not None
                    else "patience"
                )
                break
            if pause:
                stop_reason = "paused"
                break
    finally:
        moe_acc.close()

    if has_valid_best_ckpt and ckpt_p.is_file():
        load_state_dict_inplace_cpu(
            model, ckpt_p, allow_missing_pre_cal=bool(pre_scale_align or pre_proper_prob_head)
        )

    selected_weights_source = "best_val"
    has_swa_candidate = weight_ema is not None and (
        weight_ema.swa_count > 0
        if swa_mode == "cpu_epoch_boundary_swa"
        else weight_ema.num_updates > 0
    )
    if use_adaptive_wsd and stop_reason != "paused" and has_swa_candidate:
        with weight_ema.average_parameters():
            ema_val_m = _eval_v12_7_val_metrics(
                model,
                splits["val"],
                device=device,
                base_cost_rate=base_cost_rate,
                use_adaptive_wsd=True,
                market=market,
                neutralize_factors=bool(dfl.neutralize_factors),
            )
        ema_score = float(ema_val_m["val_score"])
        if (
            (not bool(ema_val_m.get("val_has_nan", False)))
            and math.isfinite(ema_score)
            and (ema_score >= best_val_score or not has_valid_best_ckpt)
        ):
            weight_ema.swap_to_ema()
            best_val_score = ema_score
            best_val_ic = float(ema_val_m["val_ic"])
            selected_weights_source = swa_mode
            tmp = ckpt_p.with_suffix(".pt.tmp")
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, ckpt_p)
            has_valid_best_ckpt = True

    if not has_valid_best_ckpt or not ckpt_p.is_file():
        raise RuntimeError(
            f"Zero valid finite validation checkpoints saved for {rid}; "
            "refusing to export unvalidated live weights."
        )

    cal_r = _eval_v12_split(model, splits["cal"], device=device, market=market)
    ev_r = _eval_v12_split(model, splits["eval"], device=device, market=market)
    regime = "CN_2013" if market == "CN" else ("CRYPTO_2017" if market == "CRYPTO" else "US_2013")
    s6.save_canonical_20key_npz(
        pre_npz,
        cal_arr=cal_r["arr"],
        ev_arr=ev_r["arr"],
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_7_DFL_{arch}",
        record_id=rid,
        precision="fp32_strict",
    )
    pre_m = _audit_full_metrics(pre_npz, market=market)
    post_res = _run_aligned_posttraining_from_parent_npz(
        pre_npz,
        post_npz,
        market=market,
        regime=regime,
        champion_id=f"MARS_TITAN_V12_7_DFL_{arch}",
        record_id=f"{rid}__posttrain_aligned",
    )
    pm = post_res["metrics"]
    print(
        f"[V12.7-DFL][DONE] {rid} | PRE: IC={pre_m['oos_rank_ic']} SR1={pre_m['oos_sr_1x']} "
        f"| POST: IC={pm['oos_rank_ic']} F1={pm['oos_f1_pos']} MCC={pm['oos_mcc']} "
        f"ECE={pm['oos_ece']} CRPS={pm['oos_crps']} SR1={pm['oos_sr_1x']} "
        f"SR2={pm['oos_sr_2x']} DD1={pm['oos_max_dd_1x']} SessMAE={pm['oos_session_mae']}",
        flush=True,
    )
    rec: dict[str, Any] = {
        "record_id": rid,
        "val_score_formula_version": int(_V12_7_VAL_SCORE_FORMULA_VERSION),
        "arch": arch,
        "market": market,
        "dataset_arm": arm_tag,
        "params_m": n_params_m,
        "best_val_ic": round(best_val_ic, 5),
        "best_val_score": round(
            best_val_score if math.isfinite(best_val_score) else best_val_ic, 5
        ),
        "selected_val_score": float(
            best_val_score if math.isfinite(best_val_score) else best_val_ic
        ),
        "best_val_epoch": int(best_ep),
        "epochs_run": int(epochs_ran),
        "stop_reason": stop_reason,
        "selected_weights_source": selected_weights_source,
        "dfl_to_floor_triggered": bool(dfl_to_floor_triggered_any),
        "dfl_final_cost_scale": float(dfl_cost_scale),
        "train_sessions": int(n_tr),
        "train_rows": int(n_obs),
        "input_dim": int(d_in),
        "dataset_sha256": str(splits.get("dataset_sha256", "")),
        "scaler_sha256": str(splits.get("scaler_sha256", "")),
        "enrichment_mode": str(splits.get("enrichment_mode", "")),
        "blocks": sorted((splits.get("block_layout") or {}).keys()),
        "purge_sessions": splits.get("purge_sessions"),
        "wall_sec": round(time.monotonic() - t0, 2),
        "pretrain_metrics": pre_m,
        "posttrain_metrics": pm,
        "pre_npz_sha256": _sha256_file(pre_npz),
        "post_npz_sha256": post_res["npz_sha256"],
        "config": model_cfg,
        "config_path": str(cfg_p),
        "v14_pre_upgrades": {
            **v14_flags,
            "val_score_formula_version": int(_V12_7_VAL_SCORE_FORMULA_VERSION),
            "selected_weights_source": selected_weights_source,
            "dfl_to_floor_triggered": bool(dfl_to_floor_triggered_any),
            "dfl_final_cost_scale": float(dfl_cost_scale),
        },
    }
    if conv_ctrl is not None:
        rec["convergence_telemetry"] = conv_ctrl.telemetry()
    if hooks is not None:
        rec["seed"] = seed
        rec["pre_npz_path"] = str(pre_npz)
        rec["post_npz_path"] = str(post_res["npz_path"])
        rec["ckpt_path"] = str(ckpt_p)
    tmp_rec = rec_p.with_suffix(".json.tmp")
    tmp_rec.write_text(json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_rec, rec_p)
    del model, opt, splits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="MARS-TITAN V12.7 DFL Net-Sharpe Symplectic GPU")
    p.add_argument(
        "--phase2-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab",
    )
    p.add_argument(
        "--out-dir",
        default="/home/gpic/.gemini/antigravity-cli/brain/3882526e-a6ad-45d5-9f09-259264c1db62/scratch/phase2_lab/v12_7_dfl_sharpe_fp32",
    )
    p.add_argument(
        "--data-root",
        default="",
        help="v13 dataset root (store/, blocks/, grid/); empty = reference 2.100-session panels",
    )
    p.add_argument("--blocks", default="verified", help="verified | none | comma list")
    p.add_argument(
        "--trials",
        default="",
        help="comma list ARCH:MARKET:ARM (default: the four trials of the original script)",
    )
    p.add_argument("--max-epochs", type=int, default=10, help="<= 0: no cap, patience decides")
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--hardware", default="auto", choices=("auto", "dgx_gb10", "rtx_pro_6000", "cpu")
    )
    ns = p.parse_args(argv)
    phase2_dir = Path(ns.phase2_dir)
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(ns.data_root) if ns.data_root else None
    trials = (
        tuple(tuple(t.strip().split(":")) for t in ns.trials.split(",") if t.strip())
        if ns.trials
        else _DEFAULT_TRIALS
    )
    for t in trials:
        if len(t) != 3 or t[0] not in ("PARETO_APEX", "SYMP_MOE") or t[1] not in ("CN", "US"):
            raise SystemExit(f"invalid trial {t!r}; expected ARCH:MARKET:ARM")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if ns.hardware != "auto":
        hw = ns.hardware
    elif dev.type != "cuda":
        hw = "cpu"
    else:
        hw = "rtx_pro_6000" if "RTX" in torch.cuda.get_device_name(0).upper() else "dgx_gb10"
    bw = build_blackwell_profile(hw, precision="fp32_strict")
    apply_blackwell_fp32_profile(bw)

    recs = []
    for arch, mkt, arm in trials:
        recs.append(
            _train_dfl_model(
                arch=arch,
                market=mkt,
                dataset_arm=arm,
                phase2_dir=phase2_dir,
                out_dir=out_dir,
                device=dev,
                window_sessions=12,
                max_epochs=ns.max_epochs,
                seed=ns.seed,
                data_root=data_root,
                blocks=ns.blocks,
                min_epochs=ns.min_epochs,
                patience=ns.patience,
            )
        )

    out_gz = out_dir / "v12_7_dfl_sharpe_results_fp32.json.gz"
    tmp_gz = out_dir / "v12_7_dfl_sharpe_results_fp32.json.gz.tmp"
    with gzip.open(tmp_gz, "wt", encoding="utf-8") as fh:
        json.dump(
            {
                "ts_utc": datetime.datetime.now(datetime.UTC).isoformat(),
                "hardware": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
                "runs": recs,
            },
            fh,
            indent=2,
            sort_keys=True,
        )
    os.replace(tmp_gz, out_gz)
    print(f"[V12.7-DFL][COMPLETE] saved={out_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
