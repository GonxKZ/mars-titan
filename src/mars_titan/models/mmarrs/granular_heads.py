"""Cabezas Granulares Multi-Horizonte y Pérdida Multi-Tarea Consciente de Cartera (`MMARRS`).

Emite en todos los horizontes `h in (1, 2, 5, 10, 21, 63)` de una sola pasada (cero host-syncs):
  1. Retorno descompuesto en Factor Sistemático + Alfa Idiosincrático puro.
  2. 9 cuantiles estrictamente crecientes sin cruces (`0.01..0.99`) por construcción (`softplus`).
  3. Probabilidades Triple-Barrier triclase `(bajista, lateral, alcista)` + Probabilidad de Giro.
  4. Log-volatilidad rugosa predicha y auto-estimación de error epistémico esperado.

Entrenado con:
  - Supervisión Profunda sobre los pasos del doble bucle (`k = 1..K`).
  - `horizon_mask` estricto: cuando `y_ret.ndim == 1`, entrena SOLO `h=0` (jamás replica `y_1`
    sobre `h=63`, P0-4).
  - CRPS/Pinball fusionado vía `fused_pinball_crps_loss` (autograd Triton `sm_120`, P0-7) y modo
    gemelo FM-7 `noic_pinball_twin` (`w_ic = 0`).
  - Sharpe-Turnover normalizado por volatilidad `-net_ret / (port_vol + 1e-4)` (P0-3).
  - Decorrelación Bi-Hemisférica de residuos y pérdidas auxiliares (SSL / Skew-t / Ponder KL).
"""

from __future__ import annotations

import math
import statistics

import torch
from torch import nn
from torch.nn import functional as F

from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.evaluation.metacognitive_agent import DifferentiablePortfolioLayer

from .blackwell_kernels import fused_pinball_crps_loss
from .config import DEFAULT_HORIZONS, DEFAULT_QUANTILES
from .dl_training_sota import (
    build_norm_layer,
    cross_sectional_rank_contrastive_loss,
    tail_listnet_loss,
    vicreg_covariance_loss,
)
from .frontier_modules_sota import (
    polar_alpha_calibration_loss,
    polar_alpha_persistence_loss,
)

_FM8_NUM_BUCKETS: int = 128  # Covers canonical codes {17,18,22,23,35,38,39,52,53}
_FM8_CANONICAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
# CX-06: Separate sentinel (1 << 62) strictly above MAX_VALID_ASSET_UID = (1 << 62) - 1
_FM8_ASSET_ID_SENTINEL: int = 1 << 62
_FM8_INT_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_FM8_LEGAL_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_fm8_legal_lut(device: torch.device) -> torch.Tensor:
    """Return cached 128-entry bool LUT populated ONLY at canonical FM-8 codes (0 syncs)."""
    lut = _FM8_LEGAL_LUT_CACHE.get(device)
    if lut is None:
        buf = torch.zeros((_FM8_NUM_BUCKETS,), dtype=torch.bool, device=device)
        for code in _FM8_CANONICAL_CODES:
            buf[code] = True
        _FM8_LEGAL_LUT_CACHE[device] = buf
        lut = buf
    return lut


def _prepare_fm8_buckets(
    fm8_partition_ids: torch.Tensor,
    n_assets: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Validate signed 1D int `fm8_partition_ids [N]` -> `(part, valid_p, p_safe)` (0 syncs).

    Rejects `uint8`, `bool`, and floating-point dtypes (`#1934`) and masks any non-canonical
    Chimera code or out-of-range value (`-1`, `16`, `>= 128`) strictly to `valid_p = False`
    via the 128-entry canonical LUT without issuing a host sync.
    """
    if not isinstance(fm8_partition_ids, torch.Tensor) or fm8_partition_ids.dtype not in (
        _FM8_INT_DTYPES
    ):
        raise TypeError(
            "fm8_partition_ids must be a signed integer torch.Tensor (no uint8/bool/float), "
            f"got {type(fm8_partition_ids).__name__}"
            + (
                f" dtype={fm8_partition_ids.dtype}"
                if isinstance(fm8_partition_ids, torch.Tensor)
                else ""
            )
        )
    if fm8_partition_ids.ndim != 1 or int(fm8_partition_ids.shape[0]) != int(n_assets):
        raise ValueError(
            f"fm8_partition_ids must have shape ({n_assets},), got {tuple(fm8_partition_ids.shape)}"
        )
    part = fm8_partition_ids.to(device=device, dtype=torch.long)
    in_range = (part >= 0) & (part < _FM8_NUM_BUCKETS)
    p_idx = torch.where(in_range, part, torch.zeros_like(part))
    valid_p = in_range & _get_fm8_legal_lut(device)[p_idx]
    p_safe = torch.where(valid_p, part, torch.zeros_like(part))
    return part, valid_p, p_safe


def _fm8_demean_zero_sync(
    x: torch.Tensor,
    fm8_partition_ids: torch.Tensor | None,
    *,
    single_part_legacy_parity: bool = False,
) -> torch.Tensor:
    """Zero-sync FM-8 cross-sectional demeaning via 128-bucket `scatter_add_` (`C4-LEARN-P1-3`).

    When `fm8_partition_ids is None`, executes the exact legacy `x - x.mean(dim=0, keepdim=True)`
    with literal `0.000e+00` drift. When provided, supports `[N, H]` and `[N, K, H]` with FP64
    bucket accumulation and `torch.where` invalid masking (immune to `NaN * 0.0 -> NaN`).
    """
    if not isinstance(single_part_legacy_parity, bool):
        raise TypeError(
            "single_part_legacy_parity must be bool, "
            f"got {type(single_part_legacy_parity).__name__}"
        )
    if fm8_partition_ids is None:
        return x - x.mean(dim=0, keepdim=True)
    n_assets = int(x.shape[0])
    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, x.device)
    if n_assets == 0:
        return torch.zeros_like(x)
    orig_shape = x.shape
    x2 = x.reshape(n_assets, -1)
    n_cols = int(x2.shape[1])
    valid_col = valid_p.unsqueeze(-1)
    x64 = torch.where(
        valid_col,
        x2.to(dtype=torch.float64),
        torch.zeros((n_assets, n_cols), device=x.device, dtype=torch.float64),
    )
    sum_buf = torch.zeros((_FM8_NUM_BUCKETS, n_cols), device=x.device, dtype=torch.float64)
    cnt_buf = torch.zeros((_FM8_NUM_BUCKETS, 1), device=x.device, dtype=torch.float64)
    idx_2d = p_safe.unsqueeze(-1).expand(n_assets, n_cols)
    sum_buf.scatter_add_(0, idx_2d, x64)
    cnt_buf.scatter_add_(0, p_safe.unsqueeze(-1), valid_col.to(dtype=torch.float64))
    part_mean = (sum_buf / cnt_buf.clamp_min(1.0))[p_safe]
    centered = torch.where(valid_col, (x64 - part_mean).to(dtype=x.dtype), torch.zeros_like(x2))
    if single_part_legacy_parity:
        p_single = valid_p.all() & (p_safe == p_safe[0]).all()
        x2_s = torch.where(p_single, x2, torch.zeros_like(x2))
        centered_s = x2_s - x2_s.mean(dim=0, keepdim=True)
        centered = torch.where(p_single, centered_s, centered)
    return centered.reshape(orig_shape)


def _fm8_sum_of_partition_means(
    elem_nh: torch.Tensor,
    valid_nh: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
) -> torch.Tensor:
    """Zero-sync sum of per-partition mean losses over active FM-8 buckets (`0.000e+00` bleed)."""
    v_eff = valid_nh & valid_p.unsqueeze(-1)
    el64 = torch.where(
        v_eff,
        elem_nh.to(dtype=torch.float64),
        torch.zeros_like(elem_nh, dtype=torch.float64),
    )
    row_sum = el64.sum(dim=-1)
    row_cnt = v_eff.to(dtype=torch.float64).sum(dim=-1)
    b_sum = torch.zeros((_FM8_NUM_BUCKETS,), device=elem_nh.device, dtype=torch.float64)
    b_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=elem_nh.device, dtype=torch.float64)
    b_sum.scatter_add_(0, p_safe, row_sum)
    b_cnt.scatter_add_(0, p_safe, row_cnt)
    b_mean = torch.where(b_cnt > 0.0, b_sum / b_cnt.clamp_min(1.0), torch.zeros_like(b_sum))
    return b_mean.sum().to(dtype=elem_nh.dtype)


def _fm8_polar_cal_loss_zero_sync(
    alpha_cal: torch.Tensor,
    y_ret: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    delta: float = 0.03,
    horizon_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync 128-bucket FM-8 Huber calibration loss (`polar_alpha_calibration_loss`)."""
    device = alpha_cal.device
    n_assets, n_h = alpha_cal.shape[0], min(alpha_cal.shape[-1], y_ret.shape[-1])
    p_c = alpha_cal[:, :n_h].to(dtype=torch.float64)
    y_c = y_ret[:, :n_h].to(device=device, dtype=torch.float64)
    valid = torch.isfinite(p_c) & torch.isfinite(y_c) & valid_p.unsqueeze(-1)
    if horizon_mask is not None:
        hm_b = (horizon_mask.to(device=device).reshape(-1)[:n_h] > 0.5).unsqueeze(0)
        valid = valid & hm_b
    zeros = torch.zeros_like(p_c)
    p_s = torch.where(valid, p_c, zeros)
    y_s = torch.where(valid, y_c, zeros)
    wf = valid.to(dtype=torch.float64)
    idx_nh = p_safe.unsqueeze(-1).expand(n_assets, n_h)
    cnt_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    ysum_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    cnt_bh.scatter_add_(0, idx_nh, wf)
    ysum_bh.scatter_add_(0, idx_nh, y_s)
    y_eff = torch.where(valid, y_s - (ysum_bh / cnt_bh.clamp_min(1.0))[p_safe], zeros)
    elem = torch.where(valid, F.huber_loss(p_s, y_eff, delta=float(delta), reduction="none"), zeros)
    esum_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    esum_bh.scatter_add_(0, idx_nh, elem)
    h_act = (cnt_bh > 0.5).to(dtype=torch.float64)
    h_mean = esum_bh / cnt_bh.clamp_min(1.0)
    act_sum = h_act.sum(dim=-1)
    part_loss = torch.where(
        act_sum > 0.5,
        (h_mean * h_act).sum(dim=-1) / act_sum.clamp_min(1.0),
        torch.zeros_like(act_sum),
    )
    return part_loss.sum().to(dtype=alpha_cal.dtype)


def _fm8_tail_listnet_loss_zero_sync(
    pred: torch.Tensor,
    target: torch.Tensor,
    cell_valid: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    liquidity_weights: torch.Tensor | None = None,
    tau: float = 0.5,
    eps: float = 1e-6,
    rank_clip: float = 6.0,
) -> torch.Tensor:
    """Zero-sync 128-bucket FM-8-isolated symmetric Tail-ListNet KL loss."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fm8_partitioned_gaussian_rank_features,
    )

    device = pred.device
    n_assets, n_h = pred.shape
    v = cell_valid & valid_p.unsqueeze(-1) & torch.isfinite(pred) & torch.isfinite(target)
    idx_nh = p_safe.unsqueeze(-1).expand(n_assets, n_h)
    vf = v.to(dtype=torch.float64)
    cnt_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    cnt_bh.scatter_add_(0, idx_nh, vf)
    p64 = torch.where(v, pred.to(dtype=torch.float64), 0.0)
    psum_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    psum_bh.scatter_add_(0, idx_nh, p64)
    pmean_bh = psum_bh / cnt_bh.clamp_min(1.0)
    pdev = torch.where(v, p64 - pmean_bh[p_safe], 0.0)
    pss_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    pss_bh.scatter_add_(0, idx_nh, pdev.pow(2))
    pstd_bh = torch.sqrt(pss_bh / (cnt_bh - 1.0).clamp_min(1.0) + eps)
    z_p = torch.where(v, pdev / pstd_bh[p_safe], 0.0)

    g_y = fm8_partitioned_gaussian_rank_features(
        torch.where(v, target, torch.zeros_like(target)),
        fm8_partition_ids=p_safe,
        mask=v,
        clip_val=rank_clip,
    ).to(dtype=torch.float64)
    log_lw = torch.zeros((n_assets, 1), device=device, dtype=torch.float64)
    if liquidity_weights is not None:
        lw_c = liquidity_weights.to(device=device, dtype=torch.float64).reshape(n_assets, 1)
        lw_c = torch.nan_to_num(lw_c, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1e-6)
        log_lw = torch.log(lw_c)

    def _seg_kl(sign: float) -> torch.Tensor:
        neg_inf = torch.full(
            (_FM8_NUM_BUCKETS, n_h), float("-inf"), device=device, dtype=torch.float64
        )
        ly = torch.where(v, sign * g_y / tau + log_lw, float("-inf"))
        lp = torch.where(v, sign * z_p / tau + log_lw, float("-inf"))
        my = neg_inf.clone().scatter_reduce_(0, idx_nh, ly, reduce="amax", include_self=True)
        mp = neg_inf.clone().scatter_reduce_(0, idx_nh, lp, reduce="amax", include_self=True)
        my_s = torch.where(torch.isfinite(my), my, 0.0)
        mp_s = torch.where(torch.isfinite(mp), mp, 0.0)
        ey = torch.where(v, torch.exp(ly - my_s[p_safe]), 0.0)
        ep = torch.where(v, torch.exp(lp - mp_s[p_safe]), 0.0)
        sy = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
        sp = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
        sy.scatter_add_(0, idx_nh, ey)
        sp.scatter_add_(0, idx_nh, ep)
        log_qy = torch.where(v, ly - my_s[p_safe] - torch.log(sy[p_safe].clamp_min(1e-30)), 0.0)
        log_qp = torch.where(v, lp - mp_s[p_safe] - torch.log(sp[p_safe].clamp_min(1e-30)), 0.0)
        qy = torch.where(v, ey / sy[p_safe].clamp_min(1e-30), 0.0)
        kl_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
        kl_bh.scatter_add_(0, idx_nh, torch.where(v, qy * (log_qy - log_qp), 0.0))
        return kl_bh

    kl_bh = 0.5 * (_seg_kl(1.0) + _seg_kl(-1.0))
    ok_bh = ((cnt_bh >= 2.0) & (pstd_bh > math.sqrt(eps) * 1.01)).to(dtype=torch.float64)
    ok_sum = ok_bh.sum(dim=-1)
    part_kl = torch.where(
        ok_sum > 0.5,
        (kl_bh * ok_bh).sum(dim=-1) / ok_sum.clamp_min(1.0),
        torch.zeros_like(ok_sum),
    )
    return part_kl.sum().to(dtype=pred.dtype)


def _fm8_factor_neutralize_zero_sync(
    alpha: torch.Tensor,
    exposures: torch.Tensor,
    fm8_partition_ids: torch.Tensor,
    *,
    ridge_scale: float = 1e-3,
    ridge_floor: float = 1e-4,
) -> torch.Tensor:
    """Zero-sync 128-bucket FP64 differentiable cross-sectional factor neutralization (`FIX-03`).

    Supports `alpha [N, C]` (or `[N, K, H]` reshaped internally). Guarantees `0.000e+00`
    cross-market bleed, zero `.item()` / `.nonzero()` / `torch.unique` host-syncs, and exact
    zero output/gradient on invalid/padding FM-8 rows.
    """
    n_assets = int(alpha.shape[0])
    device = alpha.device
    orig_shape = alpha.shape
    orig_dtype = alpha.dtype
    if n_assets == 0:
        return torch.zeros_like(alpha)
    _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
    a2 = alpha.reshape(n_assets, -1)
    n_cols = int(a2.shape[1])
    k_fac = int(exposures.shape[-1])
    v_col = valid_p.unsqueeze(-1)
    a64 = torch.where(
        v_col,
        a2.to(dtype=torch.float64),
        torch.zeros((n_assets, n_cols), device=device, dtype=torch.float64),
    )
    e_raw = exposures.detach().to(device=device, dtype=torch.float64)
    e_fin = torch.where(torch.isfinite(e_raw), e_raw, torch.zeros_like(e_raw))
    b64 = torch.where(
        v_col, e_fin, torch.zeros((n_assets, k_fac), device=device, dtype=torch.float64)
    )

    cnt_b = torch.zeros((_FM8_NUM_BUCKETS, 1), device=device, dtype=torch.float64)
    cnt_b.scatter_add_(0, p_safe.unsqueeze(-1), v_col.to(dtype=torch.float64))
    cnt_safe = cnt_b.clamp_min(1.0)

    idx_c = p_safe.unsqueeze(-1).expand(n_assets, n_cols)
    asum_b = torch.zeros((_FM8_NUM_BUCKETS, n_cols), device=device, dtype=torch.float64)
    asum_b.scatter_add_(0, idx_c, a64)
    a_cent = torch.where(v_col, a64 - (asum_b / cnt_safe)[p_safe], torch.zeros_like(a64))

    if k_fac == 0:
        return a_cent.to(dtype=orig_dtype).reshape(orig_shape)

    idx_k = p_safe.unsqueeze(-1).expand(n_assets, k_fac)
    bsum_b = torch.zeros((_FM8_NUM_BUCKETS, k_fac), device=device, dtype=torch.float64)
    bsum_b.scatter_add_(0, idx_k, b64)
    b_cent = torch.where(v_col, b64 - (bsum_b / cnt_safe)[p_safe], torch.zeros_like(b64))

    gram_flat = torch.zeros((_FM8_NUM_BUCKETS, k_fac * k_fac), device=device, dtype=torch.float64)
    outer_b = (b_cent.unsqueeze(2) * b_cent.unsqueeze(1)).reshape(n_assets, k_fac * k_fac)
    gram_flat.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_assets, k_fac * k_fac), outer_b)
    gram_b = gram_flat.view(_FM8_NUM_BUCKETS, k_fac, k_fac)
    tr_b = gram_b.diagonal(dim1=-2, dim2=-1).sum(dim=-1).view(_FM8_NUM_BUCKETS, 1, 1)
    ridge_b = (float(ridge_scale) * tr_b / float(k_fac)).clamp_min(float(ridge_floor))
    eye_k = torch.eye(k_fac, device=device, dtype=torch.float64).unsqueeze(0)
    gram_reg = gram_b + ridge_b * eye_k

    rhs_b = torch.zeros((_FM8_NUM_BUCKETS, k_fac, n_cols), device=device, dtype=torch.float64)
    for ki in range(k_fac):
        rk = torch.zeros((_FM8_NUM_BUCKETS, n_cols), device=device, dtype=torch.float64)
        rk.scatter_add_(0, idx_c, b_cent[:, ki : ki + 1] * a_cent)
        rhs_b[:, ki, :] = rk
    coef_b, _ = torch.linalg.solve_ex(gram_reg, rhs_b, check_errors=False)
    coef_b = torch.where(torch.isfinite(coef_b), coef_b, torch.zeros_like(coef_b))
    fit = torch.zeros_like(a_cent)
    for ki in range(k_fac):
        fit = fit + b_cent[:, ki : ki + 1] * coef_b[p_safe, ki, :]
    has_enough = (cnt_b > 2.5)[p_safe]
    res = torch.where(v_col & has_enough, a_cent - fit, a_cent)
    rsum_b = torch.zeros((_FM8_NUM_BUCKETS, n_cols), device=device, dtype=torch.float64)
    rsum_b.scatter_add_(0, idx_c, res)
    res_c = torch.where(v_col, res - (rsum_b / cnt_safe)[p_safe], torch.zeros_like(res))
    return res_c.to(dtype=orig_dtype).reshape(orig_shape)


def _fm8_project_neutral_box_zero_sync(
    w_raw: torch.Tensor,
    p_safe: torch.Tensor,
    active_row: torch.Tensor,
    *,
    pos_cap: float,
    gross_limit: float,
    use_k4_kernel: bool = True,
) -> torch.Tensor:
    """Zero-sync 128-bucket dollar-neutral box projection with `K4-KKT-VAL` Triton fast path.

    Routes FP32/FP64 inputs (outside CUDA Graph capture, when `_FM8_NUM_BUCKETS * N <= 65536`,
    i.e. `N <= 512`, with strict IEEE-754 knobs active) to certified
    `fused_box_neutral_kkt_proj_fp32` (`K4`, exact internal FP64 KKT + implicit backward) using
    fixed 128-bucket out-of-place scatter (`0` `torch.unique`/`.item()`/`.nonzero()` syncs!).
    Falls back cleanly to exact zero-sync 128-bucket FP64 bisection for `N > 512`, CUDA graph
    capture, `use_k4_kernel=False`, or virgin-CPU default cuDNN TF32 knobs, always returning
    `w_raw.dtype`.
    """
    device = w_raw.device
    orig_dtype = w_raw.dtype
    if orig_dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"STRICT_FP32_POLICY_VIOLATION (#1934): forbidden dtype {orig_dtype} "
            "in _fm8_project_neutral_box_zero_sync (only float32/float64 allowed)"
        )
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        assert_v15_strict_fp32_runtime,
    )

    assert_v15_strict_fp32_runtime(w_raw)
    cap = float(pos_cap)
    glim = float(gross_limit)
    n_assets = int(w_raw.shape[0])
    is_capturing = device.type == "cuda" and torch.cuda.is_current_stream_capturing()
    is_virgin_cpu_tf32 = (device.type == "cpu") and (
        torch.backends.cudnn.conv.fp32_precision == "tf32"
        or torch.backends.cudnn.rnn.fp32_precision == "tf32"
    )
    k4_size_ok = (_FM8_NUM_BUCKETS * n_assets) <= 65536 if device.type == "cuda" else n_assets <= 64
    if (
        use_k4_kernel
        and n_assets > 0
        and k4_size_ok
        and not is_capturing
        and not is_virgin_cpu_tf32
    ):
        from mars_titan.v15.kernels.triton_v15_decision_kernels import (
            fused_box_neutral_kkt_proj_fp32,
        )

        p_row = p_safe.unsqueeze(0)
        w32 = w_raw.to(dtype=torch.float32)
        w_safe = torch.where(active_row, w32, torch.zeros_like(w32))
        z_pad = torch.zeros(
            (_FM8_NUM_BUCKETS, n_assets), device=device, dtype=torch.float32
        ).scatter(0, p_row, w_safe.unsqueeze(0))
        t_mask = torch.zeros((_FM8_NUM_BUCKETS, n_assets), device=device, dtype=torch.bool).scatter(
            0, p_row, active_row.unsqueeze(0)
        )
        lo_pad = torch.where(t_mask, torch.full_like(z_pad, -cap), torch.zeros_like(z_pad))
        hi_pad = torch.where(t_mask, torch.full_like(z_pad, cap), torch.zeros_like(z_pad))
        err_flag = torch.zeros((1,), device=device, dtype=torch.int32)
        # Solve pure Euclidean box+neutral projection via K4 (unconstrained L1 inside K4),
        # then apply exact per-bucket radial L1 scaling below so K4 and >512 FP64 bisection
        # compute the identical mathematical operator and VJP across all n_assets.
        box_only_gcap = max(2.0 * float(n_assets) * max(cap, 0.0) + 1.0, max(glim, 0.0) + 1.0)
        w_pad = fused_box_neutral_kkt_proj_fp32(
            z_pad,
            lo_pad,
            hi_pad,
            market_neutral=True,
            target_sum=0.0,
            gross_cap=box_only_gcap,
            tradable_mask=t_mask,
            check_finite=False,
            strict_feasibility=False,
            out_err_flag=err_flag,
        )
        w_box_k4 = torch.where(
            active_row,
            w_pad.gather(0, p_row).squeeze(0).to(dtype=torch.float64),
            torch.zeros((n_assets,), device=device, dtype=torch.float64),
        )
        gross_k4 = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
        gross_k4.scatter_add_(0, p_safe, w_box_k4.abs())
        scale_k4 = torch.where(
            gross_k4 > glim, glim / gross_k4.clamp_min(1e-12), torch.ones_like(gross_k4)
        )
        return (w_box_k4 * scale_k4[p_safe]).to(dtype=orig_dtype)

    w64 = w_raw.to(dtype=torch.float64)
    with torch.no_grad():
        wd = w64.detach()
        pos_inf = torch.full((_FM8_NUM_BUCKETS,), float("inf"), device=device, dtype=torch.float64)
        neg_inf = torch.full((_FM8_NUM_BUCKETS,), float("-inf"), device=device, dtype=torch.float64)
        lo_b = pos_inf.scatter_reduce(
            0, p_safe, torch.where(active_row, wd, float("inf")), reduce="amin", include_self=True
        )
        hi_b = neg_inf.scatter_reduce(
            0, p_safe, torch.where(active_row, wd, float("-inf")), reduce="amax", include_self=True
        )
        lo_b = torch.where(torch.isfinite(lo_b), lo_b - cap - 1e-6, 0.0)
        hi_b = torch.where(torch.isfinite(hi_b), hi_b + cap + 1e-6, 0.0)
        s_buf = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
        for _ in range(44):
            mid = 0.5 * (lo_b + hi_b)
            s_buf.zero_()
            cl = torch.where(active_row, torch.clamp(wd - mid[p_safe], min=-cap, max=cap), 0.0)
            s_buf.scatter_add_(0, p_safe, cl)
            lo_b = torch.where(s_buf > 0.0, mid, lo_b)
            hi_b = torch.where(s_buf > 0.0, hi_b, mid)
        lam_b = 0.5 * (lo_b + hi_b)

    free = active_row & ((w64.detach() - lam_b[p_safe]).abs() < (cap - 1e-12))
    f_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    f_sum = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    f_cnt.scatter_add_(0, p_safe, free.to(dtype=torch.float64))
    f_sum.scatter_add_(0, p_safe, torch.where(free, w64 - w64.detach(), 0.0))
    lam_eff = lam_b[p_safe] + (f_sum / f_cnt.clamp_min(1.0))[p_safe]
    w_box = torch.where(
        active_row,
        torch.clamp(w64 - lam_eff, min=-cap, max=cap),
        torch.zeros_like(w64),
    )
    gross_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    gross_b.scatter_add_(0, p_safe, w_box.abs())
    scale_b = torch.where(gross_b > glim, glim / gross_b.clamp_min(1e-12), torch.ones_like(gross_b))
    return (w_box * scale_b[p_safe]).to(dtype=orig_dtype)


def _fm8_portfolio_and_sharpe_zero_sync(
    portfolio_layer: DifferentiablePortfolioLayer,
    mu: torch.Tensor,
    asset_vol: torch.Tensor,
    y1: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    exposures: torch.Tensor | None,
    w_prev: torch.Tensor | None,
    l1_cost: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync 128-bucket FISTA portfolio layer + additive per-partition Sharpe loss."""
    device = mu.device
    n_assets = mu.shape[0]
    mu_64 = mu.to(dtype=torch.float64)
    vol_64 = asset_vol.to(device=device, dtype=torch.float64)
    row_fin = valid_p & torch.isfinite(mu_64) & torch.isfinite(vol_64)
    cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    cnt_b.scatter_add_(0, p_safe, row_fin.to(dtype=torch.float64))
    active_row = row_fin & (cnt_b[p_safe] >= 2.0)

    mu_c = torch.where(active_row, mu_64, 0.0)
    vol_safe = torch.where(row_fin, vol_64, torch.full_like(vol_64, 0.02))
    vol_raw = torch.clamp(vol_safe, min=1e-4)
    var_diag = torch.where(active_row, vol_raw.pow(2), 0.0)
    w = (
        torch.zeros(n_assets, device=device, dtype=torch.float64)
        if w_prev is None
        else torch.where(
            active_row,
            torch.nan_to_num(
                w_prev.to(device=device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
            ),
            0.0,
        )
    )
    w0 = w.detach()

    vmax_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    vmax_b.scatter_reduce_(0, p_safe, var_diag.detach(), reduce="amax", include_self=True)
    risk_av = float(portfolio_layer.risk_aversion)
    fac_pen = float(portfolio_layer.factor_penalty)
    lip_b = risk_av * vmax_b.clamp_min(1e-8)

    b_mat: torch.Tensor | None = None
    idx_nk: torch.Tensor | None = None
    if exposures is not None and fac_pen > 0.0 and exposures.shape[-1] > 0:
        exp_c = torch.nan_to_num(
            exposures.to(device=device, dtype=torch.float64), nan=0.0, posinf=0.0, neginf=0.0
        )
        if exp_c.ndim == 1:
            exp_c = exp_c.unsqueeze(-1)
        n_k = exp_c.shape[-1]
        idx_nk = p_safe.unsqueeze(-1).expand(n_assets, n_k)
        esum_b = torch.zeros((_FM8_NUM_BUCKETS, n_k), device=device, dtype=torch.float64)
        esum_b.scatter_add_(0, idx_nk, torch.where(active_row.unsqueeze(-1), exp_c, 0.0))
        b_c = torch.where(
            active_row.unsqueeze(-1),
            exp_c - (esum_b / cnt_b.unsqueeze(-1).clamp_min(1.0))[p_safe],
            0.0,
        )
        bss_b = torch.zeros((_FM8_NUM_BUCKETS, n_k), device=device, dtype=torch.float64)
        bss_b.scatter_add_(0, idx_nk, b_c.pow(2))
        cnorm = torch.sqrt(bss_b + 1e-12)[p_safe]
        b_mat = torch.where(cnorm > 1e-6, b_c / cnorm, torch.zeros_like(b_c))
        with torch.no_grad():
            bd = b_mat.detach()
            outer = (bd.unsqueeze(2) * bd.unsqueeze(1)).reshape(n_assets, n_k * n_k)
            gram_b = torch.zeros((_FM8_NUM_BUCKETS, n_k * n_k), device=device, dtype=torch.float64)
            gram_b.scatter_add_(0, p_safe.unsqueeze(-1).expand(n_assets, n_k * n_k), outer)
            gram_3d = gram_b.view(_FM8_NUM_BUCKETS, n_k, n_k)
            vec = torch.full(
                (_FM8_NUM_BUCKETS, n_k, 1),
                1.0 / math.sqrt(max(n_k, 1)),
                device=device,
                dtype=torch.float64,
            )
            for _ in range(5):
                nxt = torch.bmm(gram_3d, vec)
                nrm = torch.linalg.vector_norm(nxt, dim=1, keepdim=True).clamp_min(1e-12)
                vec = nxt / nrm
            gv = torch.bmm(gram_3d, vec)
            s_max2_b = (vec * gv).sum(dim=(1, 2)).clamp_min(0.0)
            lip_b = lip_b + fac_pen * s_max2_b

    step_row = (1.0 / lip_b.clamp_min(1e-4))[p_safe]
    eff_l1 = float(portfolio_layer.l1_cost) / max(float(portfolio_layer.holding_days), 1.0)
    thr_row = step_row * eff_l1
    y_acc = w
    t_fista = 1.0
    for _ in range(int(portfolio_layer.steps)):
        grad = -mu_c + risk_av * (var_diag * y_acc)
        if b_mat is not None and idx_nk is not None:
            bt_y = torch.zeros(
                (_FM8_NUM_BUCKETS, b_mat.shape[-1]), device=device, dtype=torch.float64
            )
            bt_y.scatter_add_(0, idx_nk, b_mat * y_acc.unsqueeze(-1))
            grad = grad + fac_pen * (b_mat * bt_y[p_safe]).sum(dim=-1)
        v_step = y_acc - step_row * grad
        diff_w = v_step - w0
        w_raw = w0 + torch.sign(diff_w) * torch.relu(diff_w.abs() - thr_row)
        w_next = _fm8_project_neutral_box_zero_sync(
            w_raw,
            p_safe,
            active_row,
            pos_cap=float(portfolio_layer.pos_cap),
            gross_limit=float(portfolio_layer.gross_limit),
        )
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_fista * t_fista))
        y_acc = w_next + ((t_fista - 1.0) / t_next) * (w_next - w)
        w = w_next
        t_fista = t_next

    y1_c = y1.to(device=device, dtype=torch.float64)
    y1_fin = torch.isfinite(y1_c) & row_fin
    y1_safe = torch.where(y1_fin, y1_c, 0.0)
    w_fin = torch.where(y1_fin, w, 0.0)
    gross_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    turn_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    pvar_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    yfin_cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    gross_b.scatter_add_(0, p_safe, w_fin * y1_safe)
    turn_elem = (w - w0).abs() if w_prev is not None else w.abs()
    turn_b.scatter_add_(0, p_safe, torch.where(row_fin, turn_elem, 0.0))
    pvar_b.scatter_add_(
        0, p_safe, torch.where(row_fin, (w * vol_raw.detach().clamp_min(1e-2)).pow(2), 0.0)
    )
    yfin_cnt_b.scatter_add_(0, p_safe, y1_fin.to(dtype=torch.float64))
    net_b = gross_b - float(l1_cost) * turn_b
    pvol_b = torch.sqrt(pvar_b + 1e-8)
    raw_sp_b = -net_b / (pvol_b + 1e-4)
    loss_sharpe = torch.where(yfin_cnt_b > 0.0, raw_sp_b, 0.0).sum().to(dtype=out_dtype)
    return w.to(dtype=out_dtype), loss_sharpe


def _fm8_vicreg_cov_loss_zero_sync(
    hidden: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Zero-sync 128-bucket VICReg variance + exact Frobenius off-diagonal covariance loss."""
    device = hidden.device
    n_assets, n_d = hidden.shape[0], hidden.shape[-1]
    h64 = hidden.reshape(n_assets, n_d).to(dtype=torch.float64)
    v = valid_p & torch.isfinite(h64).all(dim=-1)
    hs = torch.where(v.unsqueeze(-1), h64, 0.0)
    idx_nd = p_safe.unsqueeze(-1).expand(n_assets, n_d)
    cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    sum_bd = torch.zeros((_FM8_NUM_BUCKETS, n_d), device=device, dtype=torch.float64)
    cnt_b.scatter_add_(0, p_safe, v.to(dtype=torch.float64))
    sum_bd.scatter_add_(0, idx_nd, hs)
    hc = torch.where(
        v.unsqueeze(-1), hs - (sum_bd / cnt_b.unsqueeze(-1).clamp_min(1.0))[p_safe], 0.0
    )
    ss_bd = torch.zeros((_FM8_NUM_BUCKETS, n_d), device=device, dtype=torch.float64)
    ss_bd.scatter_add_(0, idx_nd, hc.pow(2))
    denom = (cnt_b - 1.0).clamp_min(1.0).unsqueeze(-1)
    var_bd = ss_bd / denom
    std_bd = torch.sqrt(var_bd + eps)
    var_loss_b = F.relu(gamma - std_bd).mean(dim=-1)
    if n_d > 1:
        same_p = (p_safe.unsqueeze(1) == p_safe.unsqueeze(0)) & v.unsqueeze(1) & v.unsqueeze(0)
        gram_sq_row = torch.where(same_p, (hc @ hc.T).pow(2), 0.0).sum(dim=-1)
        frob_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
        frob_b.scatter_add_(0, p_safe, gram_sq_row)
        denom_1d = (cnt_b - 1.0).clamp_min(1.0)
        off_sq_b = (frob_b / denom_1d.pow(2) - var_bd.pow(2).sum(dim=-1)).clamp_min(0.0)
        cov_loss_b = off_sq_b / float(n_d * (n_d - 1))
    else:
        cov_loss_b = torch.zeros_like(var_loss_b)
    return torch.where(cnt_b >= 2.0, var_loss_b + cov_loss_b, 0.0).sum().to(dtype=hidden.dtype)


def _fm8_supcon_loss_zero_sync(
    hidden: torch.Tensor,
    target: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    top_frac: float = 0.2,
    temp: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Zero-sync 128-bucket leave-one-out tail-prototype contrastive loss."""
    from mars_titan.v15.tier_b.intra_family_deep_coupling import (
        fm8_partitioned_gaussian_rank_features,
    )

    device = hidden.device
    n_assets, n_d = hidden.shape
    y1 = target.reshape(n_assets, 1)
    v = valid_p & torch.isfinite(y1.squeeze(-1)) & torch.isfinite(hidden).all(dim=-1)
    h64 = torch.where(v.unsqueeze(-1), hidden.to(dtype=torch.float64), 0.0)
    hn = h64 / torch.linalg.vector_norm(h64, dim=-1, keepdim=True).clamp_min(eps)
    gy = fm8_partitioned_gaussian_rank_features(
        torch.where(v.unsqueeze(-1), y1, torch.zeros_like(y1)),
        fm8_partition_ids=p_safe,
        mask=v.unsqueeze(-1),
        clip_val=6.0,
    ).squeeze(-1)
    z_thr = statistics.NormalDist().inv_cdf(1.0 - float(top_frac))
    is_top = v & (gy >= z_thr)
    is_bot = v & (gy <= -z_thr)
    idx_nd = p_safe.unsqueeze(-1).expand(n_assets, n_d)
    top_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    bot_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
    top_sum = torch.zeros((_FM8_NUM_BUCKETS, n_d), device=device, dtype=torch.float64)
    bot_sum = torch.zeros((_FM8_NUM_BUCKETS, n_d), device=device, dtype=torch.float64)
    top_cnt.scatter_add_(0, p_safe, is_top.to(dtype=torch.float64))
    bot_cnt.scatter_add_(0, p_safe, is_bot.to(dtype=torch.float64))
    top_sum.scatter_add_(0, idx_nd, torch.where(is_top.unsqueeze(-1), hn, 0.0))
    bot_sum.scatter_add_(0, idx_nd, torch.where(is_bot.unsqueeze(-1), hn, 0.0))

    both_ok = (top_cnt >= 2.0) & (bot_cnt >= 2.0)
    top_loo = (top_sum[p_safe] - hn) / (top_cnt[p_safe] - 1.0).clamp_min(1.0).unsqueeze(-1)
    bot_loo = (bot_sum[p_safe] - hn) / (bot_cnt[p_safe] - 1.0).clamp_min(1.0).unsqueeze(-1)
    top_all = top_sum[p_safe] / top_cnt[p_safe].clamp_min(1.0).unsqueeze(-1)
    bot_all = bot_sum[p_safe] / bot_cnt[p_safe].clamp_min(1.0).unsqueeze(-1)
    pos_c = torch.where(is_top.unsqueeze(-1), top_loo, bot_loo)
    neg_c = torch.where(is_top.unsqueeze(-1), bot_all, top_all)
    pos_c = pos_c / torch.linalg.vector_norm(pos_c, dim=-1, keepdim=True).clamp_min(eps)
    neg_c = neg_c / torch.linalg.vector_norm(neg_c, dim=-1, keepdim=True).clamp_min(eps)
    s_pos = (hn * pos_c).sum(dim=-1)
    s_neg = (hn * neg_c).sum(dim=-1)
    anchor = (is_top | is_bot) & both_ok[p_safe]
    el = torch.where(anchor, F.softplus((s_neg - s_pos) / temp), 0.0)
    return _fm8_sum_of_partition_means(el.unsqueeze(-1), anchor.unsqueeze(-1), p_safe, valid_p).to(
        dtype=hidden.dtype
    )


def _align_unique_asset_ids_zero_sync(
    c_ids: torch.Tensor,
    c_ok: torch.Tensor,
    p_ids: torch.Tensor,
    p_ok: torch.Tensor,
    u_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync deterministic (`stable=True`) unique ID join masking sentinels & duplicates."""
    dev = u_p.device
    if c_ids.dtype not in _FM8_INT_DTYPES:
        raise TypeError(
            f"c_ids must be a signed integer torch.Tensor (int8/16/32/64), got {c_ids.dtype}"
        )
    if p_ids.dtype not in _FM8_INT_DTYPES:
        raise TypeError(
            f"p_ids must be a signed integer torch.Tensor (int8/16/32/64), got {p_ids.dtype}"
        )
    n_cur = int(c_ids.shape[0])
    m_prev = int(p_ids.shape[0])
    n_h = int(u_p.shape[-1])
    if n_cur == 0 or m_prev == 0:
        return (
            torch.zeros((n_cur, n_h), device=dev, dtype=u_p.dtype),
            torch.zeros((n_cur,), device=dev, dtype=torch.bool),
        )
    # CX-06a/b/c: Upcast int8/16/32 safely to int64 BEFORE full_like(_FM8_ASSET_ID_SENTINEL),
    # accept full 62-bit valid UID domain [0, (1 << 62) - 1], and require p_ok_sorted[pos_safe]
    # so padded (-1, p_ok=False) prev rows can NEVER match even if caller passed c_ok=True.
    c_i64 = c_ids.to(device=dev, dtype=torch.int64)
    p_i64 = p_ids.to(device=dev, dtype=torch.int64)
    c_ok_b = c_ok.to(device=dev, dtype=torch.bool) & (c_i64 >= 0) & (c_i64 < _FM8_ASSET_ID_SENTINEL)
    p_ok_b = p_ok.to(device=dev, dtype=torch.bool) & (p_i64 >= 0) & (p_i64 < _FM8_ASSET_ID_SENTINEL)
    p_sent = torch.full_like(p_i64, _FM8_ASSET_ID_SENTINEL)
    c_sent = torch.full_like(c_i64, _FM8_ASSET_ID_SENTINEL)
    p_key = torch.where(p_ok_b, p_i64, p_sent)
    c_key = torch.where(c_ok_b, c_i64, c_sent)
    order = torch.argsort(p_key, stable=True)
    p_sorted = p_key[order]
    p_ok_sorted = p_ok_b[order]
    pos = torch.searchsorted(p_sorted, c_key, right=False)
    in_b = pos < m_prev
    pos_safe = pos.clamp_max(m_prev - 1)
    hit = c_ok_b & in_b & p_ok_sorted[pos_safe] & (p_sorted[pos_safe] == c_key)
    has_next = (pos_safe + 1) < m_prev
    next_pos = (pos_safe + 1).clamp_max(m_prev - 1)
    is_dup_prev = has_next & p_ok_sorted[next_pos] & (p_sorted[next_pos] == c_key)
    c_order = torch.argsort(c_key, stable=True)
    c_sorted = c_key[c_order]
    c_ok_s = c_ok_b[c_order]
    c_dup_s = torch.zeros_like(c_ok_b)
    if n_cur > 1:
        eq_adj = (c_sorted[1:] == c_sorted[:-1]) & c_ok_s[1:] & c_ok_s[:-1]
        c_dup_s[1:] = c_dup_s[1:] | eq_adj
        c_dup_s[:-1] = c_dup_s[:-1] | eq_adj
    c_dup = torch.zeros_like(c_ok_b)
    c_dup.scatter_(0, c_order, c_dup_s)
    matched = hit & (~is_dup_prev) & (~c_dup)
    src_idx = order[pos_safe]
    aligned = torch.where(
        matched.unsqueeze(-1),
        u_p[src_idx],
        torch.zeros((n_cur, n_h), device=dev, dtype=u_p.dtype),
    )
    return aligned, matched


def _fm8_polar_persistence_loss_zero_sync(
    u_cur: torch.Tensor,
    u_prev: torch.Tensor,
    p_safe: torch.Tensor,
    valid_p: torch.Tensor,
    *,
    cur_asset_ids: torch.Tensor | None = None,
    prev_asset_ids: torch.Tensor | None = None,
    prev_fm8_partition_ids: torch.Tensor | None = None,
    horizon_mask: torch.Tensor | None = None,
    w_churn: float = 0.1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-sync 128-bucket FM-8 cosine persistence loss (`C4-AUDIT-P1-2`, `R2-P1-4`)."""
    device = u_cur.device
    if (cur_asset_ids is None) != (prev_asset_ids is None):
        raise ValueError(
            "BOTH_ASSET_IDS_REQUIRED: cur_asset_ids and prev_asset_ids must both be "
            "provided or both be None"
        )
    if cur_asset_ids is not None and prev_asset_ids is not None:
        if not isinstance(cur_asset_ids, torch.Tensor) or cur_asset_ids.dtype not in (
            _FM8_INT_DTYPES
        ):
            raise TypeError(
                "cur_asset_ids must be a signed integer torch.Tensor (no uint8/bool/float), "
                f"got {type(cur_asset_ids).__name__}"
                + (
                    f" dtype={cur_asset_ids.dtype}"
                    if isinstance(cur_asset_ids, torch.Tensor)
                    else ""
                )
            )
        if not isinstance(prev_asset_ids, torch.Tensor) or prev_asset_ids.dtype not in (
            _FM8_INT_DTYPES
        ):
            raise TypeError(
                "prev_asset_ids must be a signed integer torch.Tensor (no uint8/bool/float), "
                f"got {type(prev_asset_ids).__name__}"
                + (
                    f" dtype={prev_asset_ids.dtype}"
                    if isinstance(prev_asset_ids, torch.Tensor)
                    else ""
                )
            )
        if cur_asset_ids.ndim != 1 or int(cur_asset_ids.shape[0]) != int(u_cur.shape[0]):
            raise ValueError(
                f"cur_asset_ids must have shape ({int(u_cur.shape[0])},), "
                f"got {tuple(cur_asset_ids.shape)}"
            )
        if prev_asset_ids.ndim != 1 or int(prev_asset_ids.shape[0]) != int(u_prev.shape[0]):
            raise ValueError(
                f"prev_asset_ids must have shape ({int(u_prev.shape[0])},), "
                f"got {tuple(prev_asset_ids.shape)}"
            )
    prev_valid_p: torch.Tensor | None = None
    prev_p_safe: torch.Tensor | None = None
    if prev_fm8_partition_ids is not None:
        _, prev_valid_p, prev_p_safe = _prepare_fm8_buckets(
            prev_fm8_partition_ids, int(u_prev.shape[0]), device
        )
    if w_churn == 0.0 or u_cur.shape[0] == 0:
        return torch.zeros((), device=device, dtype=u_cur.dtype)
    _, vp_cur_l, ps_cur_l = _prepare_fm8_buckets(p_safe, int(u_cur.shape[0]), device)
    valid_p = valid_p.to(device=device, dtype=torch.bool) & vp_cur_l
    p_safe = torch.where(valid_p, ps_cur_l, torch.zeros_like(ps_cur_l))
    u_t2 = (u_cur.unsqueeze(-1) if u_cur.ndim == 1 else u_cur).to(dtype=torch.float64)
    u_p2 = (
        (u_prev.unsqueeze(-1) if u_prev.ndim == 1 else u_prev)
        .detach()
        .to(device=device, dtype=torch.float64)
    )
    n_h = min(u_t2.shape[-1], u_p2.shape[-1])
    u_t = u_t2[:, :n_h]
    u_p = u_p2[:, :n_h]
    if cur_asset_ids is not None and prev_asset_ids is not None:
        c_ids = cur_asset_ids.to(device=device, dtype=torch.int64)
        p_ids = prev_asset_ids.to(device=device, dtype=torch.int64)
        c_id_ok = valid_p & (c_ids >= 0) & (c_ids < _FM8_ASSET_ID_SENTINEL)
        p_id_ok = (p_ids >= 0) & (p_ids < _FM8_ASSET_ID_SENTINEL)
        if prev_valid_p is not None and prev_p_safe is not None:
            p_id_ok = p_id_ok & prev_valid_p
            u_p_aligned = torch.zeros_like(u_t)
            matched = torch.zeros((u_t.shape[0],), device=device, dtype=torch.bool)
            for code in _FM8_CANONICAL_CODES:
                a_c, m_c = _align_unique_asset_ids_zero_sync(
                    c_ids,
                    c_id_ok & (p_safe == code),
                    p_ids,
                    p_id_ok & (prev_p_safe == code),
                    u_p,
                )
                u_p_aligned = torch.where(m_c.unsqueeze(-1), a_c, u_p_aligned)
                matched = matched | m_c
        elif int(u_p.shape[0]) == int(u_t.shape[0]):
            # CX-06d: When shapes match and prev_fm8_partition_ids is omitted, scope matches
            # within current per-row FM-8 partitions AND invalidate cross-partition duplicates.
            p_id_ok_same = p_id_ok & valid_p
            u_p_aligned = torch.zeros_like(u_t)
            matched = torch.zeros((u_t.shape[0],), device=device, dtype=torch.bool)
            for code in _FM8_CANONICAL_CODES:
                a_c, m_c = _align_unique_asset_ids_zero_sync(
                    c_ids,
                    c_id_ok & (p_safe == code),
                    p_ids,
                    p_id_ok_same & (p_safe == code),
                    u_p,
                )
                u_p_aligned = torch.where(m_c.unsqueeze(-1), a_c, u_p_aligned)
                matched = matched | m_c
            _, global_m = _align_unique_asset_ids_zero_sync(c_ids, c_id_ok, p_ids, p_id_ok, u_p)
            matched = matched & global_m
            u_p_aligned = torch.where(
                matched.unsqueeze(-1), u_p_aligned, torch.zeros_like(u_p_aligned)
            )
        else:
            # CX-06d: Variable-length prev without prev_fm8_partition_ids is only unambiguous
            # when current active rows belong to <= 1 active FM-8 partition (0 host syncs!).
            b_cnt = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.int64)
            b_cnt.scatter_add_(0, p_safe, valid_p.to(dtype=torch.int64))
            single_active_part = (b_cnt > 0).sum() <= 1
            u_p_raw, m_raw = _align_unique_asset_ids_zero_sync(c_ids, c_id_ok, p_ids, p_id_ok, u_p)
            matched = m_raw & single_active_part
            u_p_aligned = torch.where(matched.unsqueeze(-1), u_p_raw, torch.zeros_like(u_p_raw))
    else:
        if u_p.shape[0] != u_t.shape[0]:
            raise ValueError(
                f"u_prev length ({u_p.shape[0]}) != u_cur length ({u_t.shape[0]}) "
                "without cur_asset_ids/prev_asset_ids"
            )
        u_p_aligned = u_p
        matched = torch.ones((u_t.shape[0],), device=device, dtype=torch.bool)
        if prev_valid_p is not None and prev_p_safe is not None:
            matched = matched & prev_valid_p & (prev_p_safe == p_safe)
    valid = (valid_p & matched).unsqueeze(-1) & torch.isfinite(u_t) & torch.isfinite(u_p_aligned)
    if horizon_mask is not None:
        hm_b = (horizon_mask.to(device=device).reshape(-1)[:n_h] > 0.5).unsqueeze(0)
        valid = valid & hm_b
    a = torch.where(valid, u_t, 0.0)
    b = torch.where(valid, u_p_aligned, 0.0)
    idx_nh = p_safe.unsqueeze(-1).expand(u_t.shape[0], n_h)
    cnt_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    a2_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    b2_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    dot_bh = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
    cnt_bh.scatter_add_(0, idx_nh, valid.to(dtype=torch.float64))
    a2_bh.scatter_add_(0, idx_nh, a * a)
    b2_bh.scatter_add_(0, idx_nh, b * b)
    dot_bh.scatter_add_(0, idx_nh, a * b)
    eps_sq = float(eps) * float(eps)
    h_ok = (cnt_bh >= 2.0) & (a2_bh > eps_sq) & (b2_bh > eps_sq)
    denom = torch.sqrt(a2_bh.clamp_min(eps_sq)) * torch.sqrt(b2_bh.clamp_min(eps_sq))
    cos_bh = torch.where(h_ok, dot_bh / denom, torch.ones_like(dot_bh)).clamp(-1.0, 1.0)
    churn_bh = torch.where(h_ok, 1.0 - cos_bh, 0.0)
    ok_sum_b = h_ok.to(dtype=torch.float64).sum(dim=-1)
    part_churn = torch.where(ok_sum_b > 0.5, churn_bh.sum(dim=-1) / ok_sum_b.clamp_min(1.0), 0.0)
    return (float(w_churn) * part_churn.sum()).to(dtype=u_cur.dtype)


def infer_horizon_mask(
    y_ret: torch.Tensor,
    n_horizons: int,
) -> torch.Tensor:
    """Construye máscara `[H]` (1.0 en horizontes activos, 0.0 en inactivos; P0-4)."""
    active = 1 if y_ret.ndim == 1 else min(int(y_ret.shape[-1]), int(n_horizons))
    idx = torch.arange(n_horizons, device=y_ret.device)
    return (idx < active).to(dtype=y_ret.dtype if y_ret.is_floating_point() else torch.float32)


class MultiHorizonGranularHead(nn.Module):
    """Decodificador multi-cabeza y multi-horizonte con 9 cuantiles garantizados sin cruces."""

    def __init__(
        self,
        hidden_dim: int,
        *,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        quantile_levels: tuple[float, ...] = DEFAULT_QUANTILES,
        exposures_dim: int = 9,
        tabm_k: int = 1,
        norm_kind: str = "layernorm",
        neutralize_alpha_in_forward: bool = False,
        pre_head_demean_alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if tabm_k < 1:
            raise ValueError(f"tabm_k debe ser >= 1; recibido {tabm_k}")
        if not (0.0 <= float(pre_head_demean_alpha) <= 1.0):
            raise ValueError(
                f"pre_head_demean_alpha debe estar en [0, 1]; recibido {pre_head_demean_alpha}"
            )
        self.hidden_dim = hidden_dim
        self.horizons = horizons
        self.quantile_levels = quantile_levels
        self.n_h = len(horizons)
        self.n_q = len(quantile_levels)
        self.exposures_dim = exposures_dim
        self.tabm_k = int(tabm_k)
        self.norm_kind = str(norm_kind)
        self.neutralize_alpha_in_forward = bool(neutralize_alpha_in_forward)
        self.pre_head_demean_alpha = float(pre_head_demean_alpha)

        self.norm: nn.Module = (
            nn.LayerNorm(hidden_dim)
            if self.norm_kind == "layernorm"
            else build_norm_layer(self.norm_kind, hidden_dim)  # type: ignore[arg-type]
        )
        # 1) Alfa idiosincrático + factor sistemático
        self.alpha_head = nn.Linear(hidden_dim, self.n_h)
        self.factor_load = (
            nn.Linear(exposures_dim, self.n_h, bias=False) if exposures_dim > 0 else None
        )
        # 2) 9 cuantiles estrictamente crecientes: mediana + saltos positivos (softplus)
        self.q_median = nn.Linear(hidden_dim, self.n_h)
        self.q_deltas_lo = nn.Linear(hidden_dim, self.n_h * (self.n_q // 2))
        self.q_deltas_hi = nn.Linear(hidden_dim, self.n_h * (self.n_q - 1 - self.n_q // 2))
        # 3) Triple-Barrier (3 clases) + Turning-Point (1 logit)
        self.tb_head = nn.Linear(hidden_dim, self.n_h * 3)
        self.turn_head = nn.Linear(hidden_dim, self.n_h)
        # 4) Volatilidad rugosa y error epistémico esperado
        self.vol_head = nn.Linear(hidden_dim, self.n_h)
        self.epistemic_head = nn.Linear(hidden_dim, self.n_h)

        # Escala inicial financiera realista (retornos diarios ~1-2 %)
        nn.init.normal_(self.alpha_head.weight, std=0.01)
        nn.init.zeros_(self.alpha_head.bias)
        nn.init.normal_(self.q_median.weight, std=0.01)
        nn.init.zeros_(self.q_median.bias)
        nn.init.constant_(self.vol_head.bias, -3.9)  # exp(-3.9) ~ 0.02 vol diaria

        # Adaptadores TabM BatchEnsemble rango-1 SOLO sobre `alpha_head` (P0-6; 0 extras si K=1)
        # Inicialización ortogonal QR alrededor de 1.0 para máxima diversidad entre los K miembros
        if self.tabm_k > 1:
            self.tabm_r: nn.Parameter | None = nn.Parameter(torch.empty(self.tabm_k, hidden_dim))
            self.tabm_s: nn.Parameter | None = nn.Parameter(torch.empty(self.tabm_k, self.n_h))
            for _p_tabm in (self.tabm_r, self.tabm_s):
                _k_m, _d_m = int(_p_tabm.shape[0]), int(_p_tabm.shape[1])
                with torch.no_grad():
                    _raw = torch.randn((_k_m, _d_m), dtype=torch.float32)
                    if _k_m <= _d_m:
                        _q, _ = torch.linalg.qr(_raw.T, mode="reduced")
                        _basis = _q.T * math.sqrt(float(_d_m))
                    else:
                        _q, _ = torch.linalg.qr(_raw, mode="reduced")
                        _basis = _q * math.sqrt(float(_k_m))
                    _p_tabm.copy_((1.0 + 0.05 * _basis).to(dtype=_p_tabm.dtype))
        else:
            self.register_parameter("tabm_r", None)
            self.register_parameter("tabm_s", None)

    def forward(
        self,
        h: torch.Tensor,
        *,
        exposures: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        single_part_legacy_parity: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Decodifica todas las cabezas granulares desde `h [N, D]` (FM-8 aislado si se indica)."""
        if not isinstance(single_part_legacy_parity, bool):
            raise TypeError(
                "single_part_legacy_parity must be bool, "
                f"got {type(single_part_legacy_parity).__name__}"
            )
        n_assets = h.shape[0]
        valid_p_mask: torch.Tensor | None = None
        if fm8_partition_ids is not None:
            _, valid_p_mask, _ = _prepare_fm8_buckets(fm8_partition_ids, n_assets, h.device)
            # Sanitize `-1`/illegal rows BEFORE `self.norm(h)` so `NaN` features never produce
            # `0.0 * NaN = NaN` in `nn.Linear` weight gradients (`CARBON-C4B-P0-2`)!
            v_h = valid_p_mask.view(n_assets, *([1] * (h.ndim - 1)))
            h = torch.where(v_h, h, torch.zeros_like(h))
            if exposures is not None:
                v_e = valid_p_mask.view(n_assets, *([1] * (exposures.ndim - 1)))
                exposures = torch.where(v_e, exposures, torch.zeros_like(exposures))
        # FIX-08: Optional FM-8-isolated pre-head cross-sectional demeaning (default 0.0 ->
        # 0.000e+00 diff)
        demean_w = float(getattr(self, "pre_head_demean_alpha", 0.0))
        if demean_w > 0.0 and n_assets > 1:
            h_cent = _fm8_demean_zero_sync(
                h, fm8_partition_ids, single_part_legacy_parity=single_part_legacy_parity
            )
            h = (1.0 - demean_w) * h + demean_w * h_cent
        hn = self.norm(h)
        if self.tabm_k > 1 and self.tabm_r is not None and self.tabm_s is not None:
            r_k = self.tabm_r.to(device=hn.device, dtype=hn.dtype)
            s_k = self.tabm_s.to(device=hn.device, dtype=hn.dtype)
            hn_k = hn.unsqueeze(1) * r_k.unsqueeze(0)  # [N, K, D]
            raw_k = F.linear(hn_k, self.alpha_head.weight, None) * s_k.unsqueeze(0)
            if self.alpha_head.bias is not None:
                raw_k = raw_k + self.alpha_head.bias.view(1, 1, -1)
            # Centrar cada miembro transversalmente (aislado por partición FM-8 si se provee)
            alpha_members = _fm8_demean_zero_sync(
                raw_k,
                fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )  # [N, K, H]
            alpha_c = alpha_members.mean(dim=1)  # [N, H]
        else:
            alpha = self.alpha_head(hn)  # [N, H]
            # Centrar alfa transversalmente (aislado por partición FM-8 si se provee)
            alpha_c = _fm8_demean_zero_sync(
                alpha,
                fm8_partition_ids,
                single_part_legacy_parity=single_part_legacy_parity,
            )
            alpha_members = alpha_c.unsqueeze(1)  # [N, 1, H]

        # FIX-03: Optional differentiable forward factor neutralization (default False for legacy
        # parity)
        if (
            bool(getattr(self, "neutralize_alpha_in_forward", False))
            and exposures is not None
            and exposures.ndim == 2
            and int(exposures.shape[0]) == n_assets
            and int(exposures.shape[-1]) > 0
            and n_assets > 2
        ):
            from .dfl_net_sharpe_loss_v12_7 import differentiable_factor_neutralize_fp32

            exp_n = torch.where(
                torch.isfinite(exposures), exposures, torch.zeros_like(exposures)
            ).to(device=h.device, dtype=torch.float32)
            k_m = int(alpha_members.shape[1])
            if fm8_partition_ids is not None and valid_p_mask is not None:
                alpha_members = _fm8_factor_neutralize_zero_sync(
                    alpha_members, exp_n, fm8_partition_ids
                )
            else:
                am_flat = differentiable_factor_neutralize_fp32(
                    alpha_members.reshape(n_assets, -1).float(), exp_n
                ).to(dtype=alpha_members.dtype)
                alpha_members = am_flat.reshape(n_assets, k_m, self.n_h)
            alpha_c = alpha_members.mean(dim=1)

        if (
            self.factor_load is not None
            and exposures is not None
            and exposures.shape[-1] == self.exposures_dim
        ):
            factor_ret = self.factor_load(exposures.to(device=h.device, dtype=h.dtype)) * 0.01
        else:
            factor_ret = torch.zeros_like(alpha_c)
        pred_return = factor_ret + alpha_c

        # Construcción de cuantiles estrictamente ordenados sin cruces posibles
        med = self.q_median(hn)  # [N, H]
        n_lo = self.n_q // 2
        n_hi = self.n_q - 1 - n_lo
        d_lo = F.softplus(self.q_deltas_lo(hn).view(n_assets, self.n_h, n_lo)) * 0.01 + 1e-4
        d_hi = F.softplus(self.q_deltas_hi(hn).view(n_assets, self.n_h, n_hi)) * 0.01 + 1e-4
        lo_cum = torch.cumsum(d_lo, dim=-1).flip(dims=[-1])
        hi_cum = torch.cumsum(d_hi, dim=-1)
        q_lo = med.unsqueeze(-1) - lo_cum
        q_hi = med.unsqueeze(-1) + hi_cum
        quantiles = torch.cat([q_lo, med.unsqueeze(-1), q_hi], dim=-1)  # [N, H, Q]

        tb_logits = self.tb_head(hn).view(n_assets, self.n_h, 3)
        tb_probs = torch.softmax(tb_logits, dim=-1)
        turn_logits = self.turn_head(hn)
        turning_prob = torch.sigmoid(turn_logits)
        log_vol = torch.clamp(self.vol_head(hn), min=-6.0, max=0.5)
        vol_pred = torch.exp(log_vol)
        epistemic_error = F.softplus(self.epistemic_head(hn)) * 0.02

        out_dict = dict(
            pred_return=pred_return,
            alpha=alpha_c,
            alpha_members=alpha_members,
            factor_return=factor_ret,
            quantiles=quantiles,
            tb_logits=tb_logits,
            tb_probs=tb_probs,
            turn_logits=turn_logits,
            turning_prob=turning_prob,
            log_vol=log_vol,
            vol_pred=vol_pred,
            epistemic_error=epistemic_error,
        )
        if valid_p_mask is not None:
            out_dict = {
                k: torch.where(
                    valid_p_mask.view(n_assets, *([1] * (v.ndim - 1))),
                    v,
                    torch.zeros_like(v),
                )
                for k, v in out_dict.items()
            }
        return out_dict


class MMARRSMultiTaskLoss(nn.Module):
    """Pérdida compuesta: Deep Supervision + IC neut (Gaussian/TabM) + CRPS + Sharpe + stab05."""

    def __init__(
        self,
        *,
        horizons: tuple[int, ...] = DEFAULT_HORIZONS,
        quantile_levels: tuple[float, ...] = DEFAULT_QUANTILES,
        w_ic: float = 1.0,
        w_crps: float = 15.0,
        w_tb: float = 0.25,
        w_turn: float = 0.15,
        w_vol: float = 0.20,
        w_epist: float = 5.0,
        w_energy: float = 0.25,
        w_sharpe: float = 0.20,
        w_decor: float = 0.15,
        l1_cost: float = 0.001,
        noic_pinball_twin: bool = False,
        use_fused_blackwell_kernels: bool = True,
        use_gaussian_rank_targets: bool = False,
        w_stab_downside: float = 0.0,
        stab_ema_decay: float = 0.90,
        w_listnet_tail: float = 0.0,
        w_latent_cov: float = 0.0,
        w_supcon: float = 0.0,
        w_polar_cal: float = 1.0,
        w_churn: float = 0.0,
        w_cq_brier: float = 0.0,
        w_cq_bce: float = 0.0,
        w_cq_winkler: float = 0.0,
        w_kurt_guard: float = 0.0,
        w_gp_stf: float = 0.0,
        w_fwd_inc: float = 0.0,
    ) -> None:
        super().__init__()
        self.horizons = horizons
        self._quantile_levels_tuple = tuple(float(t) for t in quantile_levels)
        self.register_buffer(
            "taus", torch.tensor(quantile_levels, dtype=torch.float32).view(1, 1, -1)
        )
        self.register_buffer(
            "_horizon_sqrt_buf",
            torch.tensor(
                [math.sqrt(max(float(hv), 1.0)) for hv in horizons], dtype=torch.float32
            ).view(1, -1),
            persistent=False,
        )
        self.register_buffer("_ema_ic", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_ema_ic_initialized", torch.zeros((), dtype=torch.float32))
        self.register_buffer("_ema_ic_fm8", torch.zeros((_FM8_NUM_BUCKETS,), dtype=torch.float32))
        self.register_buffer(
            "_ema_ic_fm8_initialized", torch.zeros((_FM8_NUM_BUCKETS,), dtype=torch.float32)
        )
        self.noic_pinball_twin = bool(noic_pinball_twin)
        self.w_ic = 0.0 if self.noic_pinball_twin else float(w_ic)
        self.w_crps = float(w_crps)
        self.w_tb = float(w_tb)
        self.w_turn = float(w_turn)
        self.w_vol = float(w_vol)
        self.w_epist = float(w_epist)
        self.w_energy = float(w_energy)
        self.w_sharpe = 0.0 if self.noic_pinball_twin else float(w_sharpe)
        self.w_decor = float(w_decor)
        self.l1_cost = float(l1_cost)
        self.use_fused_blackwell_kernels = bool(use_fused_blackwell_kernels)
        self.use_gaussian_rank_targets = bool(use_gaussian_rank_targets)
        self.w_stab_downside = 0.0 if self.noic_pinball_twin else float(w_stab_downside)
        self.stab_ema_decay = float(stab_ema_decay)
        self.w_listnet_tail = 0.0 if self.noic_pinball_twin else float(w_listnet_tail)
        self.w_latent_cov = float(w_latent_cov)
        self.w_supcon = float(w_supcon)
        self.w_polar_cal = float(w_polar_cal)
        self.w_churn = float(w_churn)
        self.w_cq_brier = float(w_cq_brier)
        self.w_cq_bce = float(w_cq_bce)
        self.w_cq_winkler = float(w_cq_winkler)
        self.w_kurt_guard = 0.0 if self.noic_pinball_twin else float(w_kurt_guard)
        self.w_gp_stf = 0.0 if self.noic_pinball_twin else float(w_gp_stf)
        self.w_fwd_inc = float(w_fwd_inc)
        self._cq_dual_state: nn.Module | None = None
        if (
            self.w_cq_brier > 0.0
            or self.w_cq_bce > 0.0
            or self.w_cq_winkler > 0.0
            or self.w_kurt_guard > 0.0
        ):
            from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import CausalPrimalDualWinklerState

            self._cq_dual_state = CausalPrimalDualWinklerState()
        self.portfolio_layer = DifferentiablePortfolioLayer(
            steps=6, risk_aversion=2.0, factor_penalty=8.0, l1_cost=l1_cost, gross_limit=1.0
        )

    @torch.no_grad()
    def reset_stab_ema(self) -> None:
        """Reinicia los buffers causales de EMA de IC (legacy y 128-bucket FM-8, sin host-sync)."""
        self._ema_ic.zero_()
        self._ema_ic_initialized.zero_()
        self._ema_ic_fm8.zero_()
        self._ema_ic_fm8_initialized.zero_()

    @staticmethod
    def _neutralized_ic_loss_fm8_zero_sync(
        p3_in: torch.Tensor,
        y2_in: torch.Tensor,
        fm8_partition_ids: torch.Tensor,
        *,
        exposures: torch.Tensor | None,
        liquidity_weights: torch.Tensor | None,
        horizon_mask: torch.Tensor | None,
        use_gaussian_rank_targets: bool,
        orig_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-sync 128-bucket FM-8 IC -> `(sum_loss, n_active, rho_b[128], part_active[128])`."""
        device = p3_in.device
        n_assets, k_mem, n_h = p3_in.shape
        _, valid_p, p_safe = _prepare_fm8_buckets(fm8_partition_ids, n_assets, device)
        if n_assets == 0 or k_mem == 0 or n_h == 0:
            zero_s = (p3_in.sum() * 0.0).to(dtype=orig_dtype)
            return (
                zero_s,
                torch.zeros((), device=device, dtype=orig_dtype),
                torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64),
                torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.bool),
            )

        m_ch = k_mem * n_h
        p3 = p3_in.to(dtype=torch.float64)
        y2 = y2_in[:, :n_h].to(dtype=torch.float64)
        valid_y = torch.isfinite(y2) & valid_p.unsqueeze(-1)
        valid_p3 = torch.isfinite(p3) & valid_p.view(n_assets, 1, 1)
        valid_3 = valid_y.unsqueeze(1) & valid_p3  # [N, K, H]
        v_m = valid_3.reshape(n_assets, m_ch)
        idx_nm = p_safe.unsqueeze(-1).expand(n_assets, m_ch)

        row_cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
        row_cnt_b.scatter_add_(0, p_safe, valid_p.to(dtype=torch.float64))
        part_active = row_cnt_b > 0.0  # [128]

        v_cnt_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        v_cnt_b.scatter_add_(0, idx_nm, v_m.to(dtype=torch.float64))
        v_cnt_b_safe = v_cnt_b.clamp_min(1.0)

        p_flat_raw = torch.where(v_m, p3.reshape(n_assets, m_ch), 0.0)
        p_det = p_flat_raw.detach()
        pos_inf = torch.full(
            (_FM8_NUM_BUCKETS, m_ch), float("inf"), device=device, dtype=torch.float64
        )
        neg_inf = torch.full(
            (_FM8_NUM_BUCKETS, m_ch), float("-inf"), device=device, dtype=torch.float64
        )
        p_min_b = pos_inf.clone().scatter_reduce_(
            0, idx_nm, torch.where(v_m, p_det, float("inf")), reduce="amin", include_self=True
        )
        p_max_b = neg_inf.clone().scatter_reduce_(
            0, idx_nm, torch.where(v_m, p_det, float("-inf")), reduce="amax", include_self=True
        )
        p_mid_b = torch.where(
            torch.isfinite(p_min_b) & torch.isfinite(p_max_b),
            0.5 * p_min_b + 0.5 * p_max_b,
            0.0,
        )
        p_sh = torch.where(v_m, p_flat_raw - p_mid_b[p_safe], 0.0)
        p_abs_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        p_abs_b.scatter_reduce_(0, idx_nm, p_sh.detach().abs(), reduce="amax", include_self=True)
        p_s0_b = torch.where(p_abs_b > 1e4, p_abs_b, 1.0)
        p_sc = p_sh / p_s0_b[p_safe]
        p_sum_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        p_sum_b.scatter_add_(0, idx_nm, p_sc)
        p_flat = torch.where(v_m, p_sc - (p_sum_b / v_cnt_b_safe)[p_safe], 0.0)

        if use_gaussian_rank_targets:
            from mars_titan.v15.tier_b.intra_family_deep_coupling import (
                fm8_partitioned_gaussian_rank_features,
            )

            y_rank = fm8_partitioned_gaussian_rank_features(
                y2, fm8_partition_ids=fm8_partition_ids, mask=valid_y
            )
            y_flat_raw = torch.where(
                v_m, y_rank.unsqueeze(1).expand(n_assets, k_mem, n_h).reshape(n_assets, m_ch), 0.0
            )
            y_s0_b = torch.ones((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            y_sum_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            y_sum_b.scatter_add_(0, idx_nm, y_flat_raw)
            y_flat = torch.where(v_m, y_flat_raw - (y_sum_b / v_cnt_b_safe)[p_safe], 0.0)
        else:
            y_flat_raw = torch.where(
                v_m, y2.unsqueeze(1).expand(n_assets, k_mem, n_h).reshape(n_assets, m_ch), 0.0
            )
            y_det = y_flat_raw.detach()
            y_min_b = pos_inf.clone().scatter_reduce_(
                0, idx_nm, torch.where(v_m, y_det, float("inf")), reduce="amin", include_self=True
            )
            y_max_b = neg_inf.clone().scatter_reduce_(
                0, idx_nm, torch.where(v_m, y_det, float("-inf")), reduce="amax", include_self=True
            )
            y_mid_b = torch.where(
                torch.isfinite(y_min_b) & torch.isfinite(y_max_b),
                0.5 * y_min_b + 0.5 * y_max_b,
                0.0,
            )
            y_sh = torch.where(v_m, y_flat_raw - y_mid_b[p_safe], 0.0)
            y_abs_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            y_abs_b.scatter_reduce_(
                0, idx_nm, y_sh.detach().abs(), reduce="amax", include_self=True
            )
            y_s0_b = torch.where(y_abs_b > 1e4, y_abs_b, 1.0)
            y_sc = y_sh / y_s0_b[p_safe]
            y_sum_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            y_sum_b.scatter_add_(0, idx_nm, y_sc)
            y_flat = torch.where(v_m, y_sc - (y_sum_b / v_cnt_b_safe)[p_safe], 0.0)

        if exposures is not None and exposures.shape[-1] > 0:
            n_exp = int(exposures.shape[-1])
            b_raw = exposures.to(device=device, dtype=torch.float64)
            b_clean = torch.where(torch.isfinite(b_raw), b_raw, 0.0)
            b_valid = torch.where(v_m.unsqueeze(-1), b_clean.unsqueeze(1), 0.0)  # [N, M, E]
            idx_nme = p_safe.view(n_assets, 1, 1).expand(n_assets, m_ch, n_exp)
            b_abs_b = torch.zeros(
                (_FM8_NUM_BUCKETS, m_ch, n_exp), device=device, dtype=torch.float64
            )
            b_abs_b.scatter_reduce_(
                0, idx_nme, b_valid.detach().abs(), reduce="amax", include_self=True
            )
            b_s0_b = torch.where(b_abs_b > 1e4, b_abs_b, 1.0)
            b_sc = b_valid / b_s0_b[p_safe]
            b_sum_b = torch.zeros(
                (_FM8_NUM_BUCKETS, m_ch, n_exp), device=device, dtype=torch.float64
            )
            b_sum_b.scatter_add_(0, idx_nme, b_sc)
            b_mean_b = b_sum_b / v_cnt_b_safe.unsqueeze(-1)
            b_sc = torch.where(v_m.unsqueeze(-1), b_sc - b_mean_b[p_safe], 0.0)

            b_gram = torch.zeros(
                (_FM8_NUM_BUCKETS, m_ch, n_exp, n_exp), device=device, dtype=torch.float64
            )
            for e_i in range(n_exp):
                col_i = b_sc[:, :, e_i : e_i + 1]
                g_row = torch.zeros(
                    (_FM8_NUM_BUCKETS, m_ch, n_exp), device=device, dtype=torch.float64
                )
                g_row.scatter_add_(0, idx_nme, b_sc * col_i)
                b_gram[:, :, e_i, :] = g_row
            ridge_diag = (1.0 / (b_s0_b * b_s0_b)).clamp_min(1e-6)
            b_gram = b_gram + torch.diag_embed(ridge_diag)
            rhs = torch.zeros((_FM8_NUM_BUCKETS, m_ch, n_exp), device=device, dtype=torch.float64)
            rhs.scatter_add_(0, idx_nme, b_sc * p_flat.unsqueeze(-1))
            proj_w, info_s = torch.linalg.solve_ex(
                b_gram.reshape(_FM8_NUM_BUCKETS * m_ch, n_exp, n_exp),
                rhs.reshape(_FM8_NUM_BUCKETS * m_ch, n_exp, 1),
                check_errors=False,
            )
            proj_w_b = proj_w.reshape(_FM8_NUM_BUCKETS, m_ch, n_exp)
            info_b = info_s.reshape(_FM8_NUM_BUCKETS, m_ch)
            enough_b = v_cnt_b > float(n_exp)
            solve_ok_b = enough_b & (info_b == 0) & torch.isfinite(proj_w_b).all(dim=-1)
            pw_safe_b = torch.where(solve_ok_b.unsqueeze(-1), proj_w_b, 0.0)
            p_proj_raw = p_flat - (b_sc * pw_safe_b[p_safe]).sum(dim=-1)
            proj_bad_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            proj_bad_b.scatter_add_(
                0, idx_nm, (v_m & (~torch.isfinite(p_proj_raw))).to(dtype=torch.float64)
            )
            proj_ok_b = solve_ok_b & (proj_bad_b == 0.0)
            p_flat = torch.where(v_m, torch.where(proj_ok_b[p_safe], p_proj_raw, p_flat), 0.0)
            p_sum2_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
            p_sum2_b.scatter_add_(0, idx_nm, p_flat)
            p_flat = torch.where(v_m, p_flat - (p_sum2_b / v_cnt_b_safe)[p_safe], 0.0)

        if liquidity_weights is not None:
            lw = liquidity_weights.to(device=device, dtype=torch.float64).reshape(n_assets)
            lw = torch.where(valid_p & torch.isfinite(lw), lw, 0.0)
            lw = torch.where(valid_p, lw.clamp_min(1e-4), 0.0)
            lw_max_b = torch.ones((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            lw_max_b.scatter_reduce_(0, p_safe, lw.detach().abs(), reduce="amax", include_self=True)
            lw = torch.where(valid_p, lw / lw_max_b[p_safe], 0.0)
            lw_sum_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            lw_sum_b.scatter_add_(0, p_safe, lw)
            lw_mean_b = (lw_sum_b / row_cnt_b.clamp_min(1.0)).clamp_min(1e-6)
            lw = torch.where(valid_p, lw / lw_mean_b[p_safe], 0.0)
            sqrt_lw = torch.sqrt(lw).unsqueeze(-1)
            p_w = p_flat * sqrt_lw
            y_w = y_flat * sqrt_lw
        else:
            p_w = p_flat
            y_w = y_flat

        p_sc2_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        p_sc2_b.scatter_reduce_(0, idx_nm, p_w.detach().abs(), reduce="amax", include_self=True)
        p_s_b = torch.where(p_sc2_b > 1e4, p_sc2_b, 1.0)
        p_u = p_w / p_s_b[p_safe]
        p_u2_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        p_u2_b.scatter_add_(0, idx_nm, p_u * p_u)
        var_p_u = p_u2_b / v_cnt_b_safe
        p_tot_s = p_s0_b * p_s_b
        eps_p_u = (1e-6 / p_tot_s).clamp_min(1e-18)
        tau_p_u = (5e-6 / p_tot_s).clamp_min(1e-17)
        p_norm_u = torch.sqrt(v_cnt_b_safe * (var_p_u + eps_p_u * eps_p_u))
        var_gate_p = (var_p_u / (var_p_u + tau_p_u * tau_p_u)).detach()

        y_sc2_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        y_sc2_b.scatter_reduce_(0, idx_nm, y_w.detach().abs(), reduce="amax", include_self=True)
        y_s_b = torch.where(y_sc2_b > 1e4, y_sc2_b, 1.0)
        y_u = y_w / y_s_b[p_safe]
        y_u2_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        y_u2_b.scatter_add_(0, idx_nm, y_u * y_u)
        y_tot_s = y_s0_b * y_s_b
        eps_y_u = (1e-6 / y_tot_s).clamp_min(1e-18)
        y_norm_u = torch.sqrt(y_u2_b + v_cnt_b_safe * (eps_y_u * eps_y_u))

        dot_b = torch.zeros((_FM8_NUM_BUCKETS, m_ch), device=device, dtype=torch.float64)
        dot_b.scatter_add_(0, idx_nm, p_u * y_u)
        corr_bkh = ((dot_b / (p_norm_u * y_norm_u)) * var_gate_p).reshape(
            _FM8_NUM_BUCKETS, k_mem, n_h
        )
        per_h_b = (1.0 - corr_bkh).mean(dim=1)  # [128, H]
        v_cnt_bkh = v_cnt_b.reshape(_FM8_NUM_BUCKETS, k_mem, n_h)
        has_obs_bh = (v_cnt_bkh >= 2.0).any(dim=1)  # [128, H]
        if horizon_mask is not None:
            hm_bool = horizon_mask.to(device=device).reshape(-1)[:n_h] > 0.5
            hm_c = hm_bool.to(dtype=torch.float64)
            per_p = (per_h_b * hm_c.unsqueeze(0)).sum(dim=-1) / hm_c.sum().clamp_min(1.0)
            has_obs_b = (has_obs_bh & hm_bool.unsqueeze(0)).any(dim=-1)
        else:
            per_p = per_h_b.mean(dim=-1)
            has_obs_b = has_obs_bh.any(dim=-1)
        loss_sum = torch.where(part_active, per_p, 0.0).sum()
        n_act_parts = part_active.to(dtype=torch.float64).sum()
        stab_active = part_active & has_obs_b
        rho_b = torch.where(stab_active, 1.0 - per_p, 0.0)
        return (
            loss_sum.to(dtype=orig_dtype),
            n_act_parts.to(dtype=orig_dtype),
            rho_b,
            stab_active,
        )

    @staticmethod
    def _neutralized_ic_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        exposures: torch.Tensor | None = None,
        liquidity_weights: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        use_gaussian_rank_targets: bool = False,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pérdida `1 - corr` en FP32 maestro (soporta `[N, H]`, TabM `[N, K, H]`, FM-8 y NaNs)."""
        orig_dtype = pred.dtype
        calc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=pred.device.type, enabled=False):
            p_raw = pred.to(dtype=calc_dtype)
            y_raw = target.to(device=pred.device, dtype=calc_dtype)
            if p_raw.ndim == 1:
                p3 = p_raw.view(-1, 1, 1)
            elif p_raw.ndim == 2:
                p3 = p_raw.unsqueeze(1)  # [N, 1, H]
            elif p_raw.ndim == 3:
                p3 = p_raw  # [N, K, H]
            else:
                raise ValueError(f"pred debe tener 1, 2 o 3 dims; recibido ndim={p_raw.ndim}")

            y2 = y_raw.unsqueeze(-1) if y_raw.ndim == 1 else y_raw  # [N, H]
            if fm8_partition_ids is not None:
                ic_sum, _, _, _ = MMARRSMultiTaskLoss._neutralized_ic_loss_fm8_zero_sync(
                    p3,
                    y2,
                    fm8_partition_ids,
                    exposures=exposures,
                    liquidity_weights=liquidity_weights,
                    horizon_mask=horizon_mask,
                    use_gaussian_rank_targets=use_gaussian_rank_targets,
                    orig_dtype=orig_dtype,
                )
                return ic_sum
            n_assets, k_mem, n_h = p3.shape
            if n_assets == 0 or k_mem == 0 or n_h == 0:
                return (p_raw.sum() * 0.0 + 1.0).to(dtype=orig_dtype)
            y2 = y2[:, :n_h]

            # Joint validity over BOTH target AND prediction so NaN/Inf pred never poisons a horizon
            valid_y = torch.isfinite(y2)  # [N, H]
            valid_p = torch.isfinite(p3)  # [N, K, H]
            valid_3 = valid_y.unsqueeze(1) & valid_p  # [N, K, H]
            v_cnt_3 = valid_3.to(dtype=calc_dtype).sum(dim=0, keepdim=True).clamp_min(1.0)

            # Isolate nonfinite rows, midpoint-shift (exact 0.0 on constant preds & no DC cancel!),
            # and pre-scale if |x| > 1e4 to prevent overflow in sum/OLS.
            p3_raw = torch.where(valid_3, p3, torch.zeros_like(p3))
            p_pos_inf = torch.full_like(p3_raw, float("inf"))
            p_neg_inf = torch.full_like(p3_raw, float("-inf"))
            p_min = torch.where(valid_3, p3_raw.detach(), p_pos_inf).amin(dim=0, keepdim=True)
            p_max = torch.where(valid_3, p3_raw.detach(), p_neg_inf).amax(dim=0, keepdim=True)
            p_mid = torch.where(
                torch.isfinite(p_min) & torch.isfinite(p_max),
                0.5 * p_min + 0.5 * p_max,
                torch.zeros_like(p_min),
            )
            p3_sh = torch.where(valid_3, p3_raw - p_mid, torch.zeros_like(p3_raw))
            p_pre_scale = p3_sh.detach().abs().amax(dim=0, keepdim=True)
            p_s0 = torch.where(p_pre_scale > 1e4, p_pre_scale, torch.ones_like(p_pre_scale))
            p3 = p3_sh / p_s0
            p3 = torch.where(
                valid_3, p3 - p3.sum(dim=0, keepdim=True) / v_cnt_3, torch.zeros_like(p3)
            )

            # Target gaussiano promediado en empates SOLO dentro de `_neutralized_ic_loss` (P0-6)
            if use_gaussian_rank_targets:
                y_rank = gaussian_rank_features(y2, mask=valid_y)
                y_3_raw = torch.where(
                    valid_3, y_rank.unsqueeze(1).expand_as(p3), torch.zeros_like(p3)
                )
                y_s0 = torch.ones((1, k_mem, n_h), device=pred.device, dtype=calc_dtype)
                y_clean_3 = torch.where(
                    valid_3,
                    y_3_raw - y_3_raw.sum(dim=0, keepdim=True) / v_cnt_3,
                    torch.zeros_like(y_3_raw),
                )
            else:
                y_3_raw = torch.where(valid_3, y2.unsqueeze(1).expand_as(p3), torch.zeros_like(p3))
                y_min = torch.where(valid_3, y_3_raw.detach(), p_pos_inf).amin(dim=0, keepdim=True)
                y_max = torch.where(valid_3, y_3_raw.detach(), p_neg_inf).amax(dim=0, keepdim=True)
                y_mid = torch.where(
                    torch.isfinite(y_min) & torch.isfinite(y_max),
                    0.5 * y_min + 0.5 * y_max,
                    torch.zeros_like(y_min),
                )
                y_3_sh = torch.where(valid_3, y_3_raw - y_mid, torch.zeros_like(y_3_raw))
                y_pre_scale = y_3_sh.detach().abs().amax(dim=0, keepdim=True)
                y_s0 = torch.where(y_pre_scale > 1e4, y_pre_scale, torch.ones_like(y_pre_scale))
                y_sc = y_3_sh / y_s0
                y_clean_3 = torch.where(
                    valid_3,
                    y_sc - y_sc.sum(dim=0, keepdim=True) / v_cnt_3,
                    torch.zeros_like(y_sc),
                )

            has_exp = (
                exposures is not None and exposures.shape[-1] > 0 and n_assets > exposures.shape[-1]
            )
            if has_exp:
                b_raw = exposures.to(device=pred.device, dtype=calc_dtype)
                b_clean = torch.where(torch.isfinite(b_raw), b_raw, torch.zeros_like(b_raw))
                # Mask invalid `p` & `y` rows (`valid_3`) BEFORE forming each channel's exposure
                # Gram matrix `B^T B` and `B^T p` so a `p=NaN` row with large exposure NEVER
                # distorts neutralized IC!
                m_ch = k_mem * n_h
                v_m = valid_3.reshape(n_assets, m_ch)
                v_cnt_m = v_m.to(dtype=calc_dtype).sum(dim=0).clamp_min(1.0)
                b_valid = torch.where(
                    v_m.unsqueeze(-1), b_clean.unsqueeze(1), torch.zeros_like(b_clean.unsqueeze(1))
                )
                # Pre-scale extreme exposures (>1e4) and transform ridge consistently:
                # `B (B^T B + I)^{-1} B^T p == B_sc (B_sc^T B_sc + diag(1/s^2))^{-1} B_sc^T p`.
                b_s0_raw = b_valid.detach().abs().amax(dim=0)  # [M, E]
                b_s0 = torch.where(b_s0_raw > 1e4, b_s0_raw, torch.ones_like(b_s0_raw))
                b_sc = b_valid / b_s0.unsqueeze(0)  # [N, M, E]
                b_mean = b_sc.sum(dim=0, keepdim=True) / v_cnt_m.view(1, m_ch, 1)
                b_sc = torch.where(v_m.unsqueeze(-1), b_sc - b_mean, torch.zeros_like(b_sc))
                bm = b_sc.permute(1, 0, 2)  # [M, N, E]
                ridge_diag = (1.0 / (b_s0 * b_s0)).clamp_min(1e-6)  # [M, E]
                b_gram = torch.bmm(bm.transpose(1, 2), bm) + torch.diag_embed(ridge_diag)
                p_flat = p3.reshape(n_assets, m_ch)
                p_m = p_flat.transpose(0, 1).unsqueeze(-1)  # [M, N, 1]
                rhs = torch.bmm(bm.transpose(1, 2), p_m)  # [M, E, 1]
                proj_w, info_s = torch.linalg.solve_ex(b_gram, rhs, check_errors=False)
                enough_m = v_cnt_m > float(b_clean.shape[-1])
                solve_ok = enough_m & (info_s == 0) & torch.isfinite(proj_w).all(dim=(1, 2))
                proj_w_safe = torch.where(
                    solve_ok.view(m_ch, 1, 1), proj_w, torch.zeros_like(proj_w)
                )
                p_proj_raw = (p_m - torch.bmm(bm, proj_w_safe)).squeeze(-1).transpose(0, 1)
                p_proj_ok = solve_ok & torch.isfinite(p_proj_raw).all(dim=0)
                p3 = torch.where(p_proj_ok.unsqueeze(0), p_proj_raw, p_flat).reshape(
                    n_assets, k_mem, n_h
                )
                p3 = torch.where(valid_3, p3, torch.zeros_like(p3))
                p3 = torch.where(
                    valid_3, p3 - p3.sum(dim=0, keepdim=True) / v_cnt_3, torch.zeros_like(p3)
                )

            if liquidity_weights is not None:
                lw = liquidity_weights.to(device=pred.device, dtype=calc_dtype).reshape(-1, 1)
                lw = torch.where(torch.isfinite(lw), lw, torch.zeros_like(lw)).clamp_min(1e-4)
                lw_s = lw.detach().abs().amax().clamp_min(1.0)
                lw = lw / lw_s
                lw = lw / lw.mean().clamp_min(1e-6)
                sqrt_lw = torch.sqrt(lw).unsqueeze(-1)  # [N, 1, 1]
                p_w = p3 * sqrt_lw
                y_w = y_clean_3 * sqrt_lw
            else:
                p_w = p3
                y_w = y_clean_3

            # Scale-safe normalization + detached smooth variance gate:
            # Preserves exact scale-invariant IC & gradients down to 1 bps (<0.25% at 1 bps,
            # <0.01% at 5 bps) while cleanly zeroing degenerate constant-pred grad spikes!
            p_scale = p_w.detach().abs().amax(dim=0, keepdim=True)
            p_s = torch.where(p_scale > 1e4, p_scale, torch.ones_like(p_scale))
            p_u = p_w / p_s
            v_cnt_kh = v_cnt_3.squeeze(0)  # [K, H]
            var_p_u = (p_u * p_u).sum(dim=0) / v_cnt_kh
            p_tot_s = (p_s0 * p_s).squeeze(0)  # [K, H]
            eps_p_u = (1e-6 / p_tot_s).clamp_min(1e-18)
            tau_p_u = (5e-6 / p_tot_s).clamp_min(1e-17)
            p_norm_u = torch.sqrt(v_cnt_kh * (var_p_u + eps_p_u * eps_p_u))  # [K, H]
            var_gate_p = (var_p_u / (var_p_u + tau_p_u * tau_p_u)).detach()  # [K, H]

            y_scale = y_w.detach().abs().amax(dim=0, keepdim=True)
            y_s = torch.where(y_scale > 1e4, y_scale, torch.ones_like(y_scale))
            y_u = y_w / y_s
            y_tot_s = (y_s0 * y_s).squeeze(0)  # [K, H]
            eps_y_u = (1e-6 / y_tot_s).clamp_min(1e-18)
            y_norm_u = torch.sqrt((y_u * y_u).sum(dim=0) + v_cnt_kh * (eps_y_u * eps_y_u))  # [K, H]

            corr_kh = ((p_u * y_u).sum(dim=0) / (p_norm_u * y_norm_u)) * var_gate_p  # [K, H]
            per_h = (1.0 - corr_kh).mean(dim=0)  # [H]
            if horizon_mask is not None:
                hm_c = (
                    horizon_mask.to(device=pred.device, dtype=calc_dtype).reshape(-1)[
                        : per_h.shape[0]
                    ]
                    > 0.5
                ).to(dtype=calc_dtype)
                return ((per_h * hm_c).sum() / hm_c.sum().clamp_min(1.0)).to(dtype=orig_dtype)
            return per_h.mean().to(dtype=orig_dtype)

    def _step_loss(
        self,
        pred: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
        exposures: torch.Tensor | None,
        horizon_mask: torch.Tensor | None = None,
        liquidity_weights: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        pr = pred["pred_return"]
        device, dtype = pr.device, pr.dtype
        calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        y_ret = targets["returns"].to(device=device, dtype=dtype)
        # P0-4: JAMÁS replicar `y_1` 1D sobre `h=63`; recortar estrictamente a `n_h = 1`
        if y_ret.ndim == 1:
            y_ret = y_ret.unsqueeze(-1)
        n_h = min(y_ret.shape[-1], pr.shape[-1])
        y_h = y_ret[:, :n_h]
        p_h = pr[:, :n_h]
        q_h = pred["quantiles"][:, :n_h, :]

        fm8_part: torch.Tensor | None = None
        fm8_valid_p: torch.Tensor | None = None
        fm8_p_safe: torch.Tensor | None = None
        fm8_n_parts: torch.Tensor | None = None
        if fm8_partition_ids is not None:
            fm8_part, fm8_valid_p, fm8_p_safe = _prepare_fm8_buckets(
                fm8_partition_ids, int(pr.shape[0]), device
            )
            _rc = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
            _rc.scatter_add_(0, fm8_p_safe, fm8_valid_p.to(dtype=torch.float64))
            fm8_n_parts = (_rc > 0.0).to(dtype=dtype).sum().clamp_min(1.0)

        def _reduce_elem(elem_nh: torch.Tensor, v_nh: torch.Tensor) -> torch.Tensor:
            if fm8_p_safe is not None and fm8_valid_p is not None:
                return _fm8_sum_of_partition_means(elem_nh, v_nh, fm8_p_safe, fm8_valid_p)
            denom = v_nh.to(dtype=dtype).sum().clamp_min(1.0)
            return torch.where(v_nh, elem_nh, torch.zeros_like(elem_nh)).sum() / denom

        if horizon_mask is not None:
            hm_bool = horizon_mask.to(device=device).reshape(-1)[:n_h] > 0.5
            hm = hm_bool.to(dtype=dtype)
        else:
            hm_bool = None
            hm = None

        # #187: máscara exacta por celda finita (cero 0*NaN, cero host-syncs!)
        fin_y = torch.isfinite(y_h)  # [N, H]
        cell_valid = (fin_y & hm_bool.unsqueeze(0)) if hm_bool is not None else fin_y
        if fm8_valid_p is not None:
            cell_valid = cell_valid & fm8_valid_p.unsqueeze(-1)
        y_h_safe = torch.where(cell_valid, y_h, torch.zeros_like(y_h))
        p_h_safe = torch.where(cell_valid, p_h, torch.zeros_like(p_h))

        # Detectar PolarAlphaHead (#195 P0-1a/b/c: ranking sobre `alpha_u`, cal sobre `gamma_h`)
        is_polar = (
            "alpha_cal_for_cal" in pred and "alpha_cal_for_pplus" in pred and "alpha_u" in pred
        )

        # 1) IC neutralizado multi-horizonte (+ Polar P0-1a/b/c o TabM K miembros + Huber crudo)
        rho_ic_fm8: torch.Tensor | None = None
        rho_ic_fm8_active: torch.Tensor | None = None
        if is_polar:
            u_h = pred["alpha_u"][:, :n_h]
            u_eff = torch.where(cell_valid, u_h, torch.zeros_like(u_h))
            if fm8_partition_ids is not None:
                ic_term, _, rho_ic_fm8, rho_ic_fm8_active = self._neutralized_ic_loss_fm8_zero_sync(
                    u_eff.unsqueeze(1),
                    y_h,
                    fm8_partition_ids,
                    exposures=exposures,
                    liquidity_weights=liquidity_weights,
                    horizon_mask=hm,
                    use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                    orig_dtype=dtype,
                )
            else:
                ic_term = self._neutralized_ic_loss(
                    u_eff,
                    y_h,
                    exposures,
                    liquidity_weights=liquidity_weights,
                    horizon_mask=hm,
                    use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                )
            # P0-1a: ranking puro sobre `alpha_u` sin 5.0 * Huber distorsionando la dirección
            loss_ic = ic_term
            if fm8_p_safe is not None and fm8_valid_p is not None:
                loss_polar_cal = _fm8_polar_cal_loss_zero_sync(
                    pred["alpha_cal_for_cal"][:, :n_h],
                    y_h,
                    fm8_p_safe,
                    fm8_valid_p,
                    delta=0.03,
                    horizon_mask=hm,
                ).to(dtype=dtype)
            else:
                loss_polar_cal = polar_alpha_calibration_loss(
                    pred["alpha_cal_for_cal"][:, :n_h],
                    y_h,
                    delta=0.03,
                    demean_target=True,
                    horizon_mask=hm,
                ).to(dtype=dtype)
        else:
            loss_polar_cal = torch.zeros((), device=device, dtype=dtype)
            alpha_members = pred.get("alpha_members")
            use_tabm = (
                isinstance(alpha_members, torch.Tensor)
                and alpha_members.ndim == 3
                and alpha_members.shape[1] > 1
            )
            if use_tabm:
                if not (alpha_members is not None):
                    raise RuntimeError("Invariant violation: alpha_members is not None")
                am_h = alpha_members[:, :, :n_h]
                f_ret = pred.get("factor_return")
                p_members = (
                    am_h + f_ret[:, :n_h].unsqueeze(1) if isinstance(f_ret, torch.Tensor) else am_h
                )
                cell_v3 = cell_valid.unsqueeze(1)  # [N, 1, H]
                pm_safe = torch.where(cell_v3, p_members, torch.zeros_like(p_members))
                y3_safe = y_h_safe.unsqueeze(1).expand_as(p_members)
                if fm8_partition_ids is not None:
                    ic_term, _, rho_ic_fm8, rho_ic_fm8_active = (
                        self._neutralized_ic_loss_fm8_zero_sync(
                            pm_safe,
                            y_h,
                            fm8_partition_ids,
                            exposures=exposures,
                            liquidity_weights=liquidity_weights,
                            horizon_mask=hm,
                            use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                            orig_dtype=dtype,
                        )
                    )
                else:
                    ic_term = self._neutralized_ic_loss(
                        pm_safe,
                        y_h,
                        exposures,
                        liquidity_weights=liquidity_weights,
                        horizon_mask=hm,
                        use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                    )
                huber_elem = F.huber_loss(pm_safe, y3_safe, delta=0.03, reduction="none")
                huber_nh = torch.where(cell_v3, huber_elem, torch.zeros_like(huber_elem)).mean(
                    dim=1
                )
                huber_term = _reduce_elem(huber_nh, cell_valid)
                loss_ic = ic_term + 5.0 * huber_term
            else:
                if fm8_partition_ids is not None:
                    ic_term, _, rho_ic_fm8, rho_ic_fm8_active = (
                        self._neutralized_ic_loss_fm8_zero_sync(
                            p_h_safe.unsqueeze(1),
                            y_h,
                            fm8_partition_ids,
                            exposures=exposures,
                            liquidity_weights=liquidity_weights,
                            horizon_mask=hm,
                            use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                            orig_dtype=dtype,
                        )
                    )
                else:
                    ic_term = self._neutralized_ic_loss(
                        p_h_safe,
                        y_h,
                        exposures,
                        liquidity_weights=liquidity_weights,
                        horizon_mask=hm,
                        use_gaussian_rank_targets=self.use_gaussian_rank_targets,
                    )
                huber_elem = F.huber_loss(p_h_safe, y_h_safe, delta=0.03, reduction="none")
                huber_term = _reduce_elem(huber_elem, cell_valid)
                loss_ic = ic_term + 5.0 * huber_term
        rho_ic = 1.0 - (ic_term / fm8_n_parts if fm8_n_parts is not None else ic_term)

        # 1b) Tail-ListNet simétrico opt-in (`dl_training_sota.py`, sobre `alpha_u` si Polar)
        if self.w_listnet_tail > 0.0:
            rank_in = pred["alpha_u"][:, :n_h] if is_polar else pred["alpha"][:, :n_h]
            if fm8_p_safe is not None and fm8_valid_p is not None:
                loss_listnet_tail = _fm8_tail_listnet_loss_zero_sync(
                    rank_in,
                    y_h,
                    cell_valid,
                    fm8_p_safe,
                    fm8_valid_p,
                    liquidity_weights=liquidity_weights,
                ).to(dtype=dtype)
            else:
                loss_listnet_tail = tail_listnet_loss(
                    rank_in,
                    y_h,
                    mask=cell_valid,
                    liquidity_weights=liquidity_weights,
                ).to(dtype=dtype)
        else:
            loss_listnet_tail = torch.zeros((), device=device, dtype=dtype)

        # 2) Pinball / CRPS discreto sobre los 9 cuantiles (kernel Blackwell fusionado P0-7 + #187)
        # Note: `q_h_safe`, `y_h_safe`, and `_reduce_elem(..., cell_valid)` already apply
        # `horizon_mask` (`hm_bool`) exactly, so fused Triton K3-CRPS runs even when `hm` is set!
        q_h_safe = torch.where(cell_valid.unsqueeze(-1), q_h, torch.zeros_like(q_h))
        if self.use_fused_blackwell_kernels:
            crps_el = fused_pinball_crps_loss(
                q_h_safe,
                y_h_safe,
                self.taus.reshape(-1),
                crps_scale=2.0,
                reduction="none",
                use_triton=True,
            )
            loss_crps = _reduce_elem(crps_el, cell_valid)
        else:
            taus = self.taus.to(device=device, dtype=dtype)
            diff = y_h_safe.unsqueeze(-1) - q_h_safe
            pinball_nh = torch.maximum(taus * diff, (taus - 1.0) * diff).mean(dim=-1)  # [N, H]
            loss_crps = 2.0 * _reduce_elem(pinball_nh, cell_valid)

        # 3) Triple-Barrier CE y Turning-Point BCE (enmascarado exacto por celda finita + horizonte)
        if "tb_class" in targets and targets["tb_class"] is not None:
            y_tb_raw = targets["tb_class"]
            if y_tb_raw.ndim == 1:
                y_tb_raw = y_tb_raw.unsqueeze(-1)
            y_tb = y_tb_raw[:, :n_h].to(device=device, dtype=torch.long)
            tb_valid = (
                (hm_bool.unsqueeze(0).expand_as(y_tb))
                if hm_bool is not None
                else torch.ones_like(y_tb, dtype=torch.bool)
            )
            if fm8_valid_p is not None:
                tb_valid = tb_valid & fm8_valid_p.unsqueeze(-1)
        else:
            # Varianza centrada dos pasadas sobre celdas finitas (aislada por FM-8 si se provee!)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                if fm8_p_safe is not None and fm8_valid_p is not None:
                    fin_eff = fin_y & fm8_valid_p.unsqueeze(-1)
                    y_c64 = torch.where(fin_eff, y_h_safe.to(dtype=torch.float64), 0.0)
                    idx_nh = fm8_p_safe.unsqueeze(-1).expand_as(y_c64)
                    vcnt_b = torch.zeros(
                        (_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64
                    )
                    ysum_b = torch.zeros(
                        (_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64
                    )
                    vcnt_b.scatter_add_(0, idx_nh, fin_eff.to(dtype=torch.float64))
                    ysum_b.scatter_add_(0, idx_nh, y_c64)
                    ym_b = ysum_b / vcnt_b.clamp_min(1.0)
                    y_dev = torch.where(fin_eff, y_c64 - ym_b[fm8_p_safe], 0.0)
                    yss_b = torch.zeros((_FM8_NUM_BUCKETS, n_h), device=device, dtype=torch.float64)
                    yss_b.scatter_add_(0, idx_nh, y_dev.pow(2))
                    y_var_b = yss_b / (vcnt_b - 1.0).clamp_min(1.0)
                    thr = (
                        torch.sqrt(y_var_b[fm8_p_safe] + 1e-12).clamp_min(1e-4).to(dtype=dtype)
                        * 0.5
                    )
                else:
                    y_c = y_h_safe.to(dtype=calc_dtype)
                    vf = fin_y.to(dtype=calc_dtype)
                    vcnt = vf.sum(dim=0, keepdim=True).clamp_min(1.0)
                    ym = y_c.sum(dim=0, keepdim=True) / vcnt
                    y_dev = torch.where(fin_y, y_c - ym, torch.zeros_like(y_c))
                    y_var = y_dev.pow(2).sum(dim=0, keepdim=True) / (vcnt - 1.0).clamp_min(1.0)
                    thr = torch.sqrt(y_var + 1e-12).clamp_min(1e-4).to(dtype=dtype) * 0.5
            y_tb = torch.where(y_h_safe > thr, 2, torch.where(y_h_safe < -thr, 0, 1)).long()
            tb_valid = cell_valid
        tb_logits_safe = torch.where(
            tb_valid.unsqueeze(-1),
            pred["tb_logits"][:, :n_h, :],
            torch.zeros_like(pred["tb_logits"][:, :n_h, :]),
        )
        tb_el = F.cross_entropy(
            tb_logits_safe.reshape(-1, 3),
            y_tb.reshape(-1).clamp(0, 2),
            reduction="none",
        ).view(p_h.shape[0], n_h)
        loss_tb = _reduce_elem(tb_el, tb_valid)

        if "turning" in targets and targets["turning"] is not None:
            y_turn_raw = targets["turning"]
            if y_turn_raw.ndim == 1:
                y_turn_raw = y_turn_raw.unsqueeze(-1)
            y_turn = y_turn_raw[:, :n_h].to(device=device, dtype=dtype)
            turn_fin = torch.isfinite(y_turn)
            turn_valid = (turn_fin & hm_bool.unsqueeze(0)) if hm_bool is not None else turn_fin
            if fm8_valid_p is not None:
                turn_valid = turn_valid & fm8_valid_p.unsqueeze(-1)
            y_turn_safe = torch.where(turn_valid, y_turn, torch.zeros_like(y_turn))
            t_logits_safe = torch.where(
                turn_valid, pred["turn_logits"][:, :n_h], torch.zeros_like(y_turn)
            )
            turn_el = F.binary_cross_entropy_with_logits(
                t_logits_safe, y_turn_safe, reduction="none"
            )
            loss_turn = _reduce_elem(turn_el, turn_valid)
        else:
            loss_turn = torch.zeros((), device=device, dtype=dtype)

        # 4) Volatilidad y calibración de auto-error epistémico (enmascarado exacto por celda)
        if "vol" in targets and targets["vol"] is not None:
            y_vol_raw = targets["vol"]
            is_single_vol = (y_vol_raw.ndim == 1) or (
                y_vol_raw.ndim == 2 and int(y_vol_raw.shape[-1]) == 1
            )
            if y_vol_raw.ndim == 1:
                y_vol_raw = y_vol_raw.unsqueeze(-1)
            y_vol_t = y_vol_raw[:, :n_h].to(device=device, dtype=dtype)
            # FIX-02 / P0-4: Scale daily realized_vol ([N] or [N, 1]) by sqrt(horizons)
            # across multi-horizon targets (0-ULP unchanged at n_h=1; zero runtime alloc).
            if is_single_vol and n_h > 1:
                h_buf = getattr(self, "_horizon_sqrt_buf", None)
                if isinstance(h_buf, torch.Tensor) and int(h_buf.shape[-1]) >= n_h:
                    h_sqrt = h_buf[:, :n_h].to(device=device, dtype=dtype)
                else:
                    h_vals = getattr(self, "horizons", DEFAULT_HORIZONS)[:n_h]
                    h_sqrt = torch.stack(
                        [
                            torch.full(
                                (), math.sqrt(max(float(hv), 1.0)), device=device, dtype=dtype
                            )
                            for hv in h_vals
                        ],
                        dim=0,
                    ).view(1, -1)
                y_vol_t = y_vol_t * h_sqrt
            vol_fin = torch.isfinite(y_vol_t) & (y_vol_t > 0.0)
            vol_valid = (vol_fin & hm_bool.unsqueeze(0)) if hm_bool is not None else vol_fin
            if fm8_valid_p is not None:
                vol_valid = vol_valid & fm8_valid_p.unsqueeze(-1)
            y_vol_safe = torch.where(vol_valid, y_vol_t.clamp_min(1e-4), torch.ones_like(y_vol_t))
            log_vol_safe = torch.where(
                vol_valid, pred["log_vol"][:, :n_h], torch.zeros_like(y_vol_t)
            )
            vol_el = F.huber_loss(log_vol_safe, torch.log(y_vol_safe), delta=0.5, reduction="none")
            loss_vol = _reduce_elem(vol_el, vol_valid)
        else:
            loss_vol = torch.zeros((), device=device, dtype=dtype)

        real_abs_err = torch.where(
            cell_valid, (y_h_safe - p_h.detach()).abs(), torch.zeros_like(y_h_safe)
        )
        ep_pred_safe = torch.where(
            cell_valid, pred["epistemic_error"][:, :n_h], torch.zeros_like(y_h_safe)
        )
        epist_el = F.huber_loss(ep_pred_safe, real_abs_err, delta=0.02, reduction="none")
        loss_epist = _reduce_elem(epist_el, cell_valid)

        total = (
            self.w_ic * loss_ic
            + self.w_listnet_tail * loss_listnet_tail
            + (self.w_polar_cal * loss_polar_cal if is_polar else 0.0)
            + self.w_crps * loss_crps
            + self.w_tb * loss_tb
            + self.w_turn * loss_turn
            + self.w_vol * loss_vol
            + self.w_epist * loss_epist
        )
        out_parts: dict[str, torch.Tensor] = dict(
            total=total,
            ic=loss_ic,
            listnet_tail=loss_listnet_tail,
            polar_cal=loss_polar_cal,
            rho_ic=rho_ic,
            crps=loss_crps,
            tb=loss_tb,
            turn=loss_turn,
            vol=loss_vol,
            epist=loss_epist,
        )
        if rho_ic_fm8 is not None and rho_ic_fm8_active is not None:
            out_parts["rho_ic_fm8"] = rho_ic_fm8
            out_parts["rho_ic_fm8_active"] = rho_ic_fm8_active
        return out_parts

    def forward(
        self,
        *,
        step_outputs: list[dict[str, torch.Tensor]],
        targets: dict[str, torch.Tensor],
        exposures: torch.Tensor | None = None,
        energy_total: torch.Tensor | None = None,
        w_prev: torch.Tensor | None = None,
        companion_pred: torch.Tensor | None = None,
        horizon_mask: torch.Tensor | None = None,
        liquidity_weights: torch.Tensor | None = None,
        aux_losses: dict[str, torch.Tensor] | None = None,
        ema_ic_ref: torch.Tensor | None = None,
        final_hidden: torch.Tensor | None = None,
        prev_alpha_u: torch.Tensor | None = None,
        cur_asset_ids: torch.Tensor | None = None,
        prev_asset_ids: torch.Tensor | None = None,
        fm8_partition_ids: torch.Tensor | None = None,
        prev_fm8_partition_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Calcula la pérdida multi-tarea completa con Deep Supervision sobre los `K` pasos."""
        n_steps = len(step_outputs)
        weights = [float(k + 1) for k in range(n_steps)]
        w_sum = sum(weights)

        ref = step_outputs[0]["pred_return"]
        device, dtype = ref.device, ref.dtype
        fm8_part: torch.Tensor | None = None
        fm8_valid_p: torch.Tensor | None = None
        fm8_p_safe: torch.Tensor | None = None
        if fm8_partition_ids is not None:
            fm8_part, fm8_valid_p, fm8_p_safe = _prepare_fm8_buckets(
                fm8_partition_ids, int(ref.shape[0]), device
            )
        last_parts: dict[str, torch.Tensor] = {}
        deep_total = torch.zeros((), device=device, dtype=dtype)
        deep_crps = torch.zeros((), device=device, dtype=dtype)
        for wk, pred_k in zip(weights, step_outputs, strict=True):
            parts = self._step_loss(
                pred_k,
                targets,
                exposures,
                horizon_mask=horizon_mask,
                liquidity_weights=liquidity_weights,
                fm8_partition_ids=fm8_partition_ids,
            )
            w_frac = wk / w_sum
            deep_total = deep_total + w_frac * parts["total"]
            deep_crps = deep_crps + w_frac * parts["crps"]
            last_parts = parts

        final_pred = step_outputs[-1]
        y_ret = targets["returns"].to(device=device, dtype=dtype)
        y1 = y_ret[:, 0] if y_ret.ndim == 2 else y_ret

        # Volatilidad para P+ y normalización de Sharpe (realizada si provista, sanitizada #187)
        if "vol" in targets and targets["vol"] is not None:
            v_raw = targets["vol"].to(device=device, dtype=dtype)
            v_sel = v_raw[:, 0] if v_raw.ndim == 2 else v_raw
            v_fin = torch.isfinite(v_sel) & (v_sel > 0.0)
            asset_vol = (
                torch.where(v_fin, v_sel, torch.full_like(v_sel, 0.02)).detach().clamp_min(1e-4)
            )
        else:
            v_sel = final_pred["vol_pred"][:, 0].detach()
            v_fin = torch.isfinite(v_sel) & (v_sel > 0.0)
            asset_vol = torch.where(v_fin, v_sel, torch.full_like(v_sel, 0.02)).clamp_min(1e-4)

        # Cartera convexa diferenciable P+: usa `alpha_cal_for_pplus` cuando Polar (#195 P0-1c!)
        pplus_alpha = (
            final_pred["alpha_cal_for_pplus"][:, 0]
            if "alpha_cal_for_pplus" in final_pred
            else final_pred["alpha"][:, 0]
        )
        calc_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        if fm8_p_safe is not None and fm8_valid_p is not None:
            w_t, loss_sharpe = _fm8_portfolio_and_sharpe_zero_sync(
                self.portfolio_layer,
                pplus_alpha,
                asset_vol,
                y1,
                fm8_p_safe,
                fm8_valid_p,
                exposures=exposures,
                w_prev=w_prev,
                l1_cost=float(self.l1_cost),
                out_dtype=dtype,
            )
        else:
            w_t = self.portfolio_layer(
                pplus_alpha,
                vol=asset_vol,
                exposures=exposures,
                w_prev=w_prev,
            )
            w_c = w_t.to(dtype=calc_dtype)
            y1_c = y1.to(dtype=calc_dtype)
            y1_fin = torch.isfinite(y1_c)
            y1_safe = torch.where(y1_fin, y1_c, torch.zeros_like(y1_c))
            w_fin_c = torch.where(y1_fin, w_c, torch.zeros_like(w_c))
            # FIX-02: Detach & floor vol_c so loss_sharpe cannot Goodhart-hack vol_pred -> exp(-6)
            vol_c = asset_vol.detach().to(dtype=calc_dtype).clamp_min(1e-2)
            gross = (w_fin_c * y1_safe).sum()
            if w_prev is not None:
                w_prev_c = torch.nan_to_num(
                    w_prev.to(device=device, dtype=calc_dtype), nan=0.0, posinf=0.0, neginf=0.0
                )
                turnover = (w_c - w_prev_c).abs().sum()
            else:
                turnover = w_c.abs().sum()
            net_ret = gross - self.l1_cost * turnover
            # P0-3: denominador de volatilidad de cartera (impide trampas por apalancamiento)
            port_vol = torch.sqrt((w_c * vol_c).pow(2).sum() + 1e-8)
            raw_sharpe = -net_ret / (port_vol + 1e-4)
            loss_sharpe = torch.where(y1_fin.any(), raw_sharpe, torch.zeros_like(raw_sharpe)).to(
                dtype=dtype
            )

        # Semivarianza bajista `stab05` (P0-6, aislada en 128 buckets FM-8 `C4-AUDIT-P1-2`)
        rho_s = last_parts["rho_ic"]
        if self.w_stab_downside > 0.0:
            with torch.amp.autocast(device_type=device.type, enabled=False):
                if (
                    fm8_p_safe is not None
                    and "rho_ic_fm8" in last_parts
                    and "rho_ic_fm8_active" in last_parts
                ):
                    rho_b = last_parts["rho_ic_fm8"].to(device=device, dtype=torch.float64)
                    act_b = last_parts["rho_ic_fm8_active"].to(device=device, dtype=torch.bool)
                    ema_prior_b = (
                        self._ema_ic_fm8.detach().clone().to(device=device, dtype=torch.float64)
                    )
                    init_b = (
                        self._ema_ic_fm8_initialized.detach()
                        .clone()
                        .to(device=device, dtype=torch.float64)
                    )
                    rho_fin_b = torch.isfinite(rho_b)
                    rho_safe_b = torch.where(rho_fin_b, rho_b, 0.0)
                    ema_prior_fin_b = torch.isfinite(ema_prior_b)
                    if ema_ic_ref is not None:
                        ref_t = ema_ic_ref.detach().to(device=device, dtype=torch.float64)
                        if ref_t.numel() == 1:
                            ema_b_det = ref_t.reshape(1).expand(_FM8_NUM_BUCKETS)
                        elif tuple(ref_t.shape) == (_FM8_NUM_BUCKETS,):
                            ema_b_det = ref_t
                        else:
                            raise ValueError(
                                f"ema_ic_ref must be scalar or ({_FM8_NUM_BUCKETS},), "
                                f"got {tuple(ref_t.shape)}"
                            )
                        ema_ok_b = torch.isfinite(ema_b_det)
                    else:
                        init_active_b = init_b > 0.5
                        ema_b_det = torch.where(
                            init_active_b & ema_prior_fin_b, ema_prior_b, rho_safe_b.detach()
                        )
                        ema_ok_b = (~init_active_b) | ema_prior_fin_b
                    act_b_ok = act_b & rho_fin_b & ema_ok_b
                    ema_safe_b = torch.where(act_b_ok, ema_b_det, 0.0)
                    hinge_b = 0.5 * F.relu(ema_safe_b - rho_safe_b).pow(2)
                    loss_stab_downside = torch.where(act_b_ok, hinge_b, 0.0).sum().to(dtype=dtype)
                    act_cnt = act_b_ok.to(dtype=torch.float64).sum().clamp_min(1.0)
                    ema_ic_det = (torch.where(act_b_ok, ema_safe_b, 0.0).sum() / act_cnt).to(
                        dtype=dtype
                    )
                    if self.training and ema_ic_ref is None:
                        with torch.no_grad():
                            rho_b_det = rho_b.detach().to(
                                device=self._ema_ic_fm8.device, dtype=self._ema_ic_fm8.dtype
                            )
                            upd_mask = act_b.to(device=self._ema_ic_fm8.device) & torch.isfinite(
                                rho_b_det
                            )
                            prior_fin = torch.isfinite(self._ema_ic_fm8)
                            prior_safe = torch.where(prior_fin, self._ema_ic_fm8, 0.0)
                            rho_b_safe = torch.where(upd_mask, rho_b_det, prior_safe)
                            is_init_b = (self._ema_ic_fm8_initialized > 0.5) & prior_fin
                            d_ema = float(self.stab_ema_decay)
                            upd_b = torch.where(
                                is_init_b,
                                d_ema * prior_safe + (1.0 - d_ema) * rho_b_safe,
                                rho_b_safe,
                            )
                            self._ema_ic_fm8.copy_(torch.where(upd_mask, upd_b, self._ema_ic_fm8))
                            self._ema_ic_fm8_initialized.copy_(
                                torch.where(
                                    upd_mask,
                                    torch.ones_like(self._ema_ic_fm8_initialized),
                                    self._ema_ic_fm8_initialized,
                                )
                            )
                else:
                    rho_c = rho_s.to(dtype=calc_dtype)
                    ema_prior = self._ema_ic.detach().clone().to(device=device, dtype=calc_dtype)
                    init_flag = (
                        self._ema_ic_initialized.detach()
                        .clone()
                        .to(device=device, dtype=calc_dtype)
                    )
                    if ema_ic_ref is not None:
                        ema_ic_det = (
                            ema_ic_ref.detach().to(device=device, dtype=calc_dtype).reshape(())
                        )
                    else:
                        ema_ic_det = torch.where(init_flag > 0.5, ema_prior, rho_c.detach())
                    loss_stab_downside = (0.5 * F.relu(ema_ic_det - rho_c).pow(2)).to(dtype=dtype)
                    if self.training and ema_ic_ref is None:
                        with torch.no_grad():
                            rho_det = rho_c.detach().to(
                                device=self._ema_ic.device, dtype=self._ema_ic.dtype
                            )
                            rho_fin = torch.isfinite(rho_det)
                            rho_safe = torch.where(rho_fin, rho_det, self._ema_ic)
                            is_init = self._ema_ic_initialized > 0.5
                            d_ema = float(self.stab_ema_decay)
                            upd = torch.where(
                                is_init,
                                d_ema * self._ema_ic + (1.0 - d_ema) * rho_safe,
                                rho_safe,
                            )
                            self._ema_ic.copy_(torch.where(rho_fin, upd, self._ema_ic))
                            self._ema_ic_initialized.copy_(
                                torch.where(
                                    rho_fin,
                                    torch.ones_like(self._ema_ic_initialized),
                                    self._ema_ic_initialized,
                                )
                            )
        else:
            ema_ic_det = self._ema_ic.detach().to(device=device, dtype=dtype)
            loss_stab_downside = torch.zeros_like(deep_total)

        # Regularizadores latentes SOTA opt-in (`dl_training_sota.py`: VICReg cov + Rank SupCon)
        if self.w_latent_cov > 0.0 and final_hidden is not None:
            if fm8_p_safe is not None and fm8_valid_p is not None:
                loss_latent_cov = _fm8_vicreg_cov_loss_zero_sync(
                    final_hidden, fm8_p_safe, fm8_valid_p
                ).to(dtype=dtype)
            else:
                loss_latent_cov = vicreg_covariance_loss(final_hidden).to(dtype=dtype)
        else:
            loss_latent_cov = torch.zeros_like(deep_total)

        if self.w_supcon > 0.0 and final_hidden is not None:
            if fm8_p_safe is not None and fm8_valid_p is not None:
                loss_supcon = _fm8_supcon_loss_zero_sync(
                    final_hidden, y1, fm8_p_safe, fm8_valid_p
                ).to(dtype=dtype)
            else:
                loss_supcon = cross_sectional_rank_contrastive_loss(final_hidden, y1).to(
                    dtype=dtype
                )
        else:
            loss_supcon = torch.zeros_like(deep_total)

        # Persistencia anti-churn en `alpha_u` alineada por `asset_ids` (FM-8 `C4-AUDIT-P1-2`)
        if self.w_churn > 0.0 and prev_alpha_u is not None:
            cur_u = final_pred["alpha_u"] if "alpha_u" in final_pred else final_pred["alpha"]
            if fm8_p_safe is not None and fm8_valid_p is not None:
                loss_churn = _fm8_polar_persistence_loss_zero_sync(
                    cur_u,
                    prev_alpha_u.to(device=device, dtype=cur_u.dtype),
                    fm8_p_safe,
                    fm8_valid_p,
                    cur_asset_ids=cur_asset_ids,
                    prev_asset_ids=prev_asset_ids,
                    prev_fm8_partition_ids=prev_fm8_partition_ids,
                    horizon_mask=horizon_mask,
                    w_churn=self.w_churn,
                ).to(dtype=dtype)
            else:
                loss_churn = polar_alpha_persistence_loss(
                    cur_u,
                    prev_alpha_u.to(device=device, dtype=cur_u.dtype),
                    cur_asset_ids=cur_asset_ids,
                    prev_asset_ids=prev_asset_ids,
                    horizon_mask=horizon_mask,
                    w_churn=self.w_churn,
                ).to(dtype=dtype)
        else:
            loss_churn = torch.zeros_like(deep_total)

        # Energía estructural E_fin
        loss_energy = (
            energy_total.to(device=device, dtype=dtype)
            if energy_total is not None
            else torch.zeros_like(deep_total)
        )

        # Decorrelación Bi-Hemisférica de residuos (enmascarada ante NaN/Inf #187, FM-8 zero-sync)
        if companion_pred is not None:
            comp = companion_pred.to(device=device, dtype=dtype).detach()
            dec_valid = torch.isfinite(y1) & torch.isfinite(comp)
            if fm8_p_safe is not None and fm8_valid_p is not None:
                p0_raw = final_pred["pred_return"][:, 0]
                dec_v = dec_valid & fm8_valid_p & torch.isfinite(p0_raw)
                y1_d = torch.where(dec_v, y1.to(dtype=torch.float64), 0.0)
                comp_d = torch.where(dec_v, comp.to(dtype=torch.float64), 0.0)
                p0_d = torch.where(dec_v, p0_raw.to(dtype=torch.float64), 0.0)
                rs_raw = torch.where(dec_v, y1_d - p0_d, 0.0)
                rc_raw = torch.where(dec_v, y1_d - comp_d, 0.0)
                cnt_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                rs_sum = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                rc_sum = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                cnt_b.scatter_add_(0, fm8_p_safe, dec_v.to(dtype=torch.float64))
                rs_sum.scatter_add_(0, fm8_p_safe, rs_raw)
                rc_sum.scatter_add_(0, fm8_p_safe, rc_raw)
                rs = torch.where(dec_v, rs_raw - (rs_sum / cnt_b.clamp_min(1.0))[fm8_p_safe], 0.0)
                rc = torch.where(dec_v, rc_raw - (rc_sum / cnt_b.clamp_min(1.0))[fm8_p_safe], 0.0)
                dot_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                rs2_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                rc2_b = torch.zeros((_FM8_NUM_BUCKETS,), device=device, dtype=torch.float64)
                dot_b.scatter_add_(0, fm8_p_safe, rs * rc)
                rs2_b.scatter_add_(0, fm8_p_safe, rs * rs)
                rc2_b.scatter_add_(0, fm8_p_safe, rc * rc)
                corr_b = dot_b / (
                    torch.sqrt(rs2_b.clamp_min(1e-12)) * torch.sqrt(rc2_b.clamp_min(1e-12))
                )
                loss_decor = (
                    torch.where(cnt_b >= 2.0, F.relu(corr_b) ** 2, torch.zeros_like(corr_b))
                    .sum()
                    .to(dtype=dtype)
                )
            else:
                dec_cnt = dec_valid.to(dtype=dtype).sum().clamp_min(1.0)
                y1_d = torch.where(dec_valid, y1, torch.zeros_like(y1))
                comp_d = torch.where(dec_valid, comp, torch.zeros_like(comp))
                p0_d = torch.where(dec_valid, final_pred["pred_return"][:, 0], torch.zeros_like(y1))
                res_self = torch.where(dec_valid, y1_d - p0_d, torch.zeros_like(y1))
                res_comp = torch.where(dec_valid, y1_d - comp_d, torch.zeros_like(y1))
                rs = torch.where(
                    dec_valid, res_self - res_self.sum() / dec_cnt, torch.zeros_like(res_self)
                )
                rc = torch.where(
                    dec_valid, res_comp - res_comp.sum() / dec_cnt, torch.zeros_like(res_comp)
                )
                corr_res = (rs * rc).sum() / (rs.norm().clamp_min(1e-6) * rc.norm().clamp_min(1e-6))
                loss_decor = torch.where(
                    dec_valid.sum() >= 2, F.relu(corr_res) ** 2, torch.zeros_like(deep_total)
                )
        else:
            loss_decor = torch.zeros_like(deep_total)

        # Pérdidas auxiliares (SSL multimodal, Skew-t NLL, PonderNet KL de Cognitive Core)
        loss_aux = torch.zeros_like(deep_total)
        if aux_losses:
            for aux_val in aux_losses.values():
                if aux_val is not None:
                    loss_aux = loss_aux + aux_val.to(device=device, dtype=dtype)

        # Own Innovation #1: `CQ-TWC` (strictly proper Dirac-0 Brier/BCE + Causal Primal-Dual
        # Winkler Barrier + `STRATA` one-sided excess-kurtosis guard, pure IEEE FP64)
        loss_cq_twc = torch.zeros_like(deep_total)
        cq_prob_up: torch.Tensor | None = None
        if (
            self.w_cq_brier > 0.0
            or self.w_cq_bce > 0.0
            or self.w_cq_winkler > 0.0
            or self.w_kurt_guard > 0.0
        ):
            from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import cq_twc_proper_loss_fp64

            y_cq = y_ret if y_ret.ndim == 2 else y_ret.unsqueeze(-1)
            n_h_cq = min(int(y_cq.shape[-1]), int(final_pred["quantiles"].shape[1]))
            hm_cq = (
                (horizon_mask.to(device=device).reshape(-1)[:n_h_cq] > 0.5).unsqueeze(0)
                if horizon_mask is not None
                else None
            )
            a_cq = (
                final_pred["alpha_u"][:, :n_h_cq]
                if "alpha_u" in final_pred
                else final_pred["alpha"][:, :n_h_cq]
            )
            cq_res = cq_twc_proper_loss_fp64(
                final_pred["quantiles"][:, :n_h_cq, :],
                y_cq[:, :n_h_cq],
                self._quantile_levels_tuple,
                valid_mask=hm_cq,
                w_brier=self.w_cq_brier,
                w_bce=self.w_cq_bce,
                w_winkler=self.w_cq_winkler,
                w_kurt_guard=self.w_kurt_guard,
                alpha_pred=a_cq,
                dual_state=self._cq_dual_state,  # type: ignore[arg-type]
                update_dual_state=bool(self.training),
                fm8_p_safe=fm8_p_safe,
                fm8_valid_p=fm8_valid_p,
                out_dtype=dtype,
            )
            loss_cq_twc = cq_res["total"]
            cq_prob_up = cq_res["prob_up"]

        # Own Innovation #2: `GP-STF` (Gârleanu–Pedersen Infinite-Horizon Riccati Term-Structure
        # Aim 2x-Cost Net Sharpe + Observed Forward-Increment Huber, pure IEEE FP64)
        loss_gp_stf = torch.zeros_like(deep_total)
        loss_fwd_inc = torch.zeros_like(deep_total)
        if self.w_gp_stf > 0.0 or self.w_fwd_inc > 0.0:
            from mars_titan.v15.tier_b.v15_cq_twc_and_gp_stf import (
                gp_stf_riccati_portfolio_and_loss_fp64,
            )

            y_gp = y_ret if y_ret.ndim == 2 else y_ret.unsqueeze(-1)
            a_gp = (
                final_pred["alpha_cal_for_pplus"]
                if "alpha_cal_for_pplus" in final_pred
                else final_pred["alpha"]
            )
            gp_res = gp_stf_riccati_portfolio_and_loss_fp64(
                a_gp,
                asset_vol,
                y_gp,
                horizons=self.horizons,
                pred_return_mh=final_pred["pred_return"],
                w_prev=w_prev,
                l1_cost=float(self.l1_cost),
                horizon_mask=horizon_mask,
                fm8_p_safe=fm8_p_safe,
                fm8_valid_p=fm8_valid_p,
                out_dtype=dtype,
            )
            loss_gp_stf = gp_res["loss_gp_sharpe_2x"]
            loss_fwd_inc = gp_res["loss_fwd_inc"]

        total = (
            deep_total
            + self.w_energy * loss_energy
            + self.w_sharpe * loss_sharpe
            + self.w_decor * loss_decor
            + self.w_stab_downside * loss_stab_downside
            + self.w_latent_cov * loss_latent_cov
            + self.w_supcon * loss_supcon
            + loss_churn
            + loss_cq_twc
            + self.w_gp_stf * loss_gp_stf
            + self.w_fwd_inc * loss_fwd_inc
            + loss_aux
        )
        out_dict = dict(
            total=total,
            deep_supervision=deep_total,
            ic=last_parts["ic"],
            listnet_tail=last_parts["listnet_tail"],
            polar_cal=last_parts["polar_cal"],
            latent_cov=loss_latent_cov,
            supcon=loss_supcon,
            churn=loss_churn,
            rho_ic=rho_s.detach(),
            ema_ic=ema_ic_det.detach(),
            stab_downside=loss_stab_downside,
            crps=last_parts["crps"],
            crps_deep=deep_crps,
            cq_twc=loss_cq_twc,
            gp_stf=loss_gp_stf,
            fwd_inc=loss_fwd_inc,
            tb=last_parts["tb"],
            energy=loss_energy,
            sharpe_turnover=loss_sharpe,
            decor=loss_decor,
            aux=loss_aux,
            portfolio_weights=w_t.detach(),
        )
        if cq_prob_up is not None:
            out_dict["cq_prob_up"] = cq_prob_up.detach()
        return out_dict
