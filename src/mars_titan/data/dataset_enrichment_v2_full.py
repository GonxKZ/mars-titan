"""Full-History (`2000–2023` US & `2006–2023` CN) Next-Gen Causal Feature Enrichment (`D3`).

Empirically validated & orthogonally pruned across multi-decade pre-2024 market regimes
(`US: 2003–2007, 2008–2012, 2013–2017, 2018–2023`; `CN: 2008–2014, 2015–2023`; strictly
`< 2024-01-01`, FM-8 `US`/`CN` strictly separate) against ALL 49 existing `D2` features
(`24 ENRICHED_SOTA_NAMES + 7 KEEP_ASSET_INDEX_MACRO_NAMES + 18 MARKET_REGIME_INDEX_NAMES`).

Five orthogonal, zero-lookahead, zero-host-sync feature families (`ENRICHED_V2_FULL_DIM = 33`):
  1. **Overnight vs Intraday Return & Volatility Decomposition (7 features):**
     `ret_overnight_1d`, `ret_overnight_5d`, `ret_overnight_21d`, `ret_intraday_1d`,
     `ret_intraday_5d`, `overnight_minus_intraday_21d`, `overnight_vol_share_21`.
  2. **Causal Fractional Differentiation (`d in {0.35, 0.50}`, fixed-width causal window, 3):**
     `ffd_price_d050`, `ffd_price_mem_slope` (`ffd(d=0.35) - ffd(d=0.50)`), `ffd_dvol_d050`.
  3. **Causal Rolling 5-Mode RMT Residualized Idiosyncratic Signals (`<= t-1` basis, 5):**
     `rmt_idio_rev_1d`, `rmt_idio_mom_21_5`, `rmt_idio_sharpe_63`, `rmt_idio_r2_21`,
     `rmt_factor_ret_5d`.
  4. **Microstructure, Liquidity, Range-Efficiency, Downside-Skew, Tail-Beta & Breakout (11):**
     `amihud_chg_5_63`, `dvol_cv_21`, `pk_to_cc_ratio_21`, `downside_semivol_ratio_63`,
     `coskew_63`, `tail_crash_beta_spread_63`, `max_ret_21`, `max_plus_min_21`,
     `close_pos_63d`, `hl_breakout_intensity_21`, `intraday_clv_5`.
  5. **Cross-Modal Data Features (strictly `0.0` when modality absent, 7):**
     `news_vs_overnight_div`, `news_intensity_burst_21`, `fund_val_vs_mom_spread`,
     `fund_filing_recency`, `chart_vs_ret21_div`, `chart_x_intraday`, `chart_x_vol_comp`.

Hardware & Safety Invariants:
  - **Zero host-device syncs**: `audit_zero_host_syncs == 0`, zero `.nonzero()`, zero
    `linalg.solve(` (strictly `torch.linalg.solve_ex(..., check_errors=False)`), zero runtime
    `torch.tensor(`.
  - **Master-precision FP32/FP64 inside `_autocast_disabled`**: bit-exact FP32/BF16 autocast
    parity on CPU and Blackwell (`sm_120`/`sm_121`) GPUs.
  - **Bit-exact causality (`max_abs_diff == 0.0`)** under arbitrary future mutation (`t > t_cut`).
  - **Missingness & CN-halt immunity**: pre-mask `torch.where` isolation guarantees `0` NaNs/Infs
    under `50/90/100%` modality drop and `100%`-halted sessions (`volume <= 0`).
  - **Bounded `< 4 GB` RAM Full-Dataset Streaming Materializer**
    (`StreamingFullHistoryMaterializer`, `materialize_panel_v2_memmap`) + `ZeroCopySessionStore`
    adapter (`enrich_session_store_v2_full`) with strict `< 2024-01-01` seal (sessions &
    `target_available_at`) and FM-8 `US`/`CN` isolation.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from .dataset_enrichment_sota import (
    ENCODED_TO_MODEL_MODALITY_INDEX,
    LIMIT,
    _causal_embedding_drift,
    _compute_pit_fundamental_composites,
    _cross_sectional_rank_ic_series,
    _newey_west_tstat_tensor,
    _rolling_mean_cnt_2d,
    _rolling_sum_2d,
    _rolling_var_anchored_2d,
)
from .market_physics_v4 import _ffd_weights
from .market_physics_v4_gpu import (
    ZeroCopySessionStore,
    _to_numpy_contiguous,
    gaussian_rank_features,
)

__all__ = [
    "DROPPED_CANDIDATE_AUDIT_REASONS",
    "ENRICHED_V2_FULL_DIM",
    "ENRICHED_V2_FULL_NAMES",
    "ENRICHED_V2_GROUPS",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "VALID_MARKETS",
    "StreamingFullHistoryMaterializer",
    "audit_enrichment_v2_multidecade",
    "enrich_session_store_v2_full",
    "enrich_v2_full_torch",
    "materialize_panel_v2_memmap",
]

VALID_MARKETS: tuple[str, ...] = ("US", "CN")
PRE_2024_EPOCH_DAY_LIMIT: int = 19723  # 2024-01-01 strictly sealed
PRE_2024_DATE_LIMIT: str = "2024-01-01"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)

ENRICHED_V2_GROUPS: dict[str, tuple[str, ...]] = {
    "overnight_intraday": (
        "ret_overnight_1d",
        "ret_overnight_5d",
        "ret_overnight_21d",
        "ret_intraday_1d",
        "ret_intraday_5d",
        "overnight_minus_intraday_21d",
        "overnight_vol_share_21",
    ),
    "causal_ffd": (
        "ffd_price_d050",
        "ffd_price_mem_slope",
        "ffd_dvol_d050",
    ),
    "causal_rmt_idio": (
        "rmt_idio_rev_1d",
        "rmt_idio_mom_21_5",
        "rmt_idio_sharpe_63",
        "rmt_idio_r2_21",
        "rmt_factor_ret_5d",
    ),
    "microstructure_tail": (
        "amihud_chg_5_63",
        "dvol_cv_21",
        "pk_to_cc_ratio_21",
        "downside_semivol_ratio_63",
        "coskew_63",
        "tail_crash_beta_spread_63",
        "max_ret_21",
        "max_plus_min_21",
        "close_pos_63d",
        "hl_breakout_intensity_21",
        "intraday_clv_5",
    ),
    "cross_modal": (
        "news_vs_overnight_div",
        "news_intensity_burst_21",
        "fund_val_vs_mom_spread",
        "fund_filing_recency",
        "chart_vs_ret21_div",
        "chart_x_intraday",
        "chart_x_vol_comp",
    ),
}

ENRICHED_V2_FULL_NAMES: tuple[str, ...] = tuple(
    name for group_names in ENRICHED_V2_GROUPS.values() for name in group_names
)
ENRICHED_V2_FULL_DIM: int = len(ENRICHED_V2_FULL_NAMES)

# Brutal multi-decade pruning log (all 14 candidates tested on real US 2000-2023 & CN 2006-2023
# data and dropped for collinearity |r| >= 0.85 or unstable/weak multi-decade Rank-IC)
DROPPED_CANDIDATE_AUDIT_REASONS: dict[str, str] = {
    "rmt_idio_vol_21": (
        "DROP_COLLIN_D2: |r|=0.966 US / 0.963 CN vs bv_21 (replaced by rmt_idio_r2_21)"
    ),
    "rmt_idio_rev_5d": "DROP_COLLIN_D2: |r|=0.909 US / 0.896 CN vs peer_resid_mom_5",
    "rmt_idio_mom_63_5": (
        "DROP_COLLIN_D2: |r|=0.854 US vs peer_resid_mom_63 & 0.864 CN vs rmt_idio_sharpe_63"
    ),
    "gk_to_cc_ratio_21": (
        "DROP_COLLIN_INTERNAL: |r|=0.982 US & CN vs pk_to_cc_ratio_21 (weaker |t_NW|)"
    ),
    "ffd_price_d035": (
        "DROP_COLLIN_INTERNAL: |r|=0.952 US / 0.889 CN vs ffd_price_d050 "
        "(captured via ffd_price_mem_slope)"
    ),
    "ffd_dvol_d035": "DROP_COLLIN_INTERNAL: |r|=0.931 US / 0.900 CN vs ffd_dvol_d050",
    "overnight_minus_intraday_1d": (
        "DROP_COLLIN_INTERNAL: |r|=0.905 CN / 0.824 US vs ret_intraday_1d"
    ),
    "overnight_minus_intraday_5d": (
        "DROP_COLLIN_INTERNAL: |r|=0.885 CN / 0.879 US vs ret_intraday_5d"
    ),
    "ret_intraday_21d": (
        "DROP_COLLIN_INTERNAL: |r|=0.902 US / 0.877 CN vs overnight_minus_intraday_21d"
    ),
    "on_id_corr_21": "DROP_WEAK_IC: US t_NW=+1.28, CN t_NW=+2.26 (low effect size across decades)",
    "range_compression_5_63": (
        "DROP_WEAK_IC: US t_NW=-2.14, CN t_NW=-1.63 with 1/2 CN sign flip "
        "(retained only in chart_x_vol_comp)"
    ),
    "intraday_clv_21": (
        "DROP_WEAK_IC: US t_NW=+0.21 (2/4), CN 1/2 sign flip (dominated by intraday_clv_5)"
    ),
    "fund_freshness_shock": "DROP_WEAK_IC: US t_NW=+1.47, CN t_NW=-0.86",
    "mod_fresh_score": (
        "DROP_UNSTABLE_DECADE: US sign flip (+0.0286/+0.0194 in 2003-12 vs "
        "-0.0067/-0.0102 in 2013-23, 2/4)"
    ),
}

_FFD_V2_WEIGHT_CACHE: dict[tuple[float, int, torch.dtype, torch.device], torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Internal Zero-Sync Master-Precision Utilities
# ---------------------------------------------------------------------------


def _autocast_disabled(device: torch.device) -> contextlib.AbstractContextManager[Any]:
    dev_type = device.type if device.type in ("cuda", "cpu") else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def _as_float_2d(
    x: torch.Tensor | np.ndarray,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, bool]:
    if isinstance(x, torch.Tensor):
        t = x.to(device=x.device if device is None else device, dtype=dtype)
    else:
        np_dt = np.float64 if dtype == torch.float64 else np.float32
        t = torch.as_tensor(np.asarray(x, dtype=np_dt), dtype=dtype)
        if device is not None:
            t = t.to(device=device)
    if t.ndim not in (1, 2):
        raise ValueError(f"Expected 1D [T] or 2D [T, N] tensor; got ndim={t.ndim}")
    is_1d = t.ndim == 1
    return (t.unsqueeze(1) if is_1d else t), is_1d


def _as_optional_tensor(
    x: torch.Tensor | np.ndarray | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor | None:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    if dtype == torch.bool:
        return torch.as_tensor(np.asarray(x, dtype=bool), dtype=torch.bool).to(device=device)
    np_dt = np.float64 if dtype == torch.float64 else np.float32
    return torch.as_tensor(np.asarray(x, dtype=np_dt), dtype=dtype).to(device=device)


def _normalize_mask_2d(
    mask: torch.Tensor | np.ndarray | None,
    *,
    shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    if mask is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    m = _as_optional_tensor(mask, dtype=torch.bool, device=device)
    assert m is not None
    if m.ndim == 1 and shape[1] == 1 and m.shape[0] == shape[0]:
        return m.unsqueeze(1)
    if m.ndim == 1 and m.shape[0] == shape[0]:
        return m.unsqueeze(1).expand(shape)
    if tuple(m.shape) != shape:
        raise ValueError(f"Mask shape {tuple(m.shape)} incompatible with target {shape}")
    return m


def _get_ffd_kernel(
    d: float,
    *,
    max_k: int = 64,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    key = (float(d), int(max_k), dtype, device)
    cached = _FFD_V2_WEIGHT_CACHE.get(key)
    if cached is not None:
        return cached
    # Exact zero-sum fixed-width FFD: absorb truncated infinite tail mass -(sum w_k)
    # onto the oldest boundary tap so sum(w) == 0.0 identically (exact FX & split invariance!)
    w_np = np.asarray(
        _ffd_weights(float(d), thresh=1e-4, max_k=int(max_k)), dtype=np.float64
    ).copy()
    if w_np.size >= 2:
        w_np[-1] -= float(w_np.sum())
    w_rev = torch.from_numpy(np.ascontiguousarray(w_np[::-1])).to(device=device, dtype=dtype)
    w_rev = w_rev.view(1, 1, int(w_np.shape[0])).contiguous()
    _FFD_V2_WEIGHT_CACHE[key] = w_rev
    return w_rev


def _causal_ffill_2d(vals: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Strictly causal forward-fill along dim 0 with 0 host-syncs."""
    t_len, n_a = vals.shape
    t_idx = (
        torch.arange(t_len, device=vals.device, dtype=torch.int64).unsqueeze(1).expand(t_len, n_a)
    )
    src_idx = torch.where(valid, t_idx, torch.full_like(t_idx, -1))
    last_idx = torch.cummax(src_idx, dim=0).values
    gathered = vals.gather(0, last_idx.clamp_min(0))
    return torch.where(last_idx >= 0, gathered, float("nan"))


def _causal_ffd_panel(
    series: torch.Tensor,
    valid: torch.Tensor,
    d: float,
    *,
    std_window: int = 63,
    max_k: int = 64,
) -> torch.Tensor:
    """Fixed-width causal fractional differentiation (`d in {0.35, 0.50}`) standardized causally.

    Uses bounded window validity (`_rolling_sum_2d(valid, k) >= min_obs`) so time-slabbed
    streaming with `overlap >= k + std_window` matches full-panel execution bit-for-bit.
    """
    t_len, n_a = series.shape
    w_rev = _get_ffd_kernel(d, max_k=max_k, dtype=series.dtype, device=series.device)
    k = int(w_rev.shape[-1])
    if t_len < k or n_a == 0:
        return torch.zeros_like(series)

    ff = _causal_ffill_2d(torch.where(valid, series, 0.0), valid)
    win_valid_cnt = _rolling_sum_2d(valid.to(dtype=series.dtype), k, assume_finite=True)
    min_req = float(max(min(k, 16), k // 2))
    win_ok = valid & torch.isfinite(ff) & (win_valid_cnt >= min_req)

    x_in = (
        torch.where(torch.isfinite(ff), ff, 0.0)
        .to(torch.float64)
        .transpose(0, 1)
        .unsqueeze(1)
        .contiguous()
    )
    w_rev_64 = _get_ffd_kernel(d, max_k=max_k, dtype=torch.float64, device=series.device)
    conv = F.conv1d(x_in, w_rev_64).squeeze(1).transpose(0, 1).to(series.dtype)  # [T - k + 1, N]
    raw = torch.full_like(series, float("nan"))
    raw[k - 1 :] = torch.where(win_ok[k - 1 :], conv, float("nan"))

    var_r, cnt_r = _rolling_var_anchored_2d(raw, std_window)
    std_r = torch.sqrt(var_r.clamp_min(0.0))
    return torch.where(
        torch.isfinite(raw) & (cnt_r >= 10.0) & (std_r > 1e-8),
        (raw / std_r.clamp_min(1e-8)).clamp(-LIMIT, LIMIT),
        0.0,
    )


def _causal_rmt_residual_returns(
    ret_cc: torch.Tensor,
    traded: torch.Tensor,
    *,
    window: int = 63,
    n_modes: int = 5,
    stride_rmt: int = 5,
    power_iters: int = 8,
    chunk_anchors: int = 32,
    global_t_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal rolling top-k RMT eigenmode residualizer (`<= t-1` basis, 0 host-syncs).

    Re-estimates the top-`n_modes` dual-Gram (`W x W`) eigenmodes at global-time-aligned
    anchors `a_glob % stride_rmt == 0` strictly over `[a - window : a]` (never touching `>= a`),
    then runs exact daily cross-sectional ridge regression via `torch.linalg.solve_ex(...,
    check_errors=False)` for every session `t in [a, a + stride_rmt)`.
    """
    t_len, n_a = ret_cc.shape
    dev, dtype = ret_cc.device, ret_cc.dtype
    idio = torch.full((t_len, n_a), float("nan"), dtype=dtype, device=dev)
    sys_r = torch.full((t_len, n_a), float("nan"), dtype=dtype, device=dev)
    if t_len <= window or n_a < n_modes + 2:
        return idio, sys_r

    r_fin = torch.isfinite(ret_cc) & traded
    r_clean = torch.where(r_fin, ret_cc.clamp(-0.35, 0.35), 0.0).to(torch.float32)

    # Deterministic orthonormal DCT initialization [W, k]
    idx_w = torch.arange(window, device=dev, dtype=torch.float32).unsqueeze(1)
    idx_k = torch.arange(1, n_modes + 1, device=dev, dtype=torch.float32).unsqueeze(0)
    u_init = torch.cos(math.pi * (idx_w + 0.5) * idx_k / float(window))
    q_cols: list[torch.Tensor] = []
    for j in range(n_modes):
        v = u_init[:, j].clone()
        for q_prev in q_cols:
            v = v - (v @ q_prev) * q_prev
        q_cols.append(v / v.norm().clamp_min(1e-12))
    u0 = torch.stack(q_cols, dim=1)  # [W, k]

    # Global-aligned anchors a_loc >= window such that (a_loc + global_t_offset) % stride_rmt == 0
    rem = (int(window) + int(global_t_offset)) % int(stride_rmt)
    first_anchor = int(window) if rem == 0 else int(window) + (int(stride_rmt) - rem)
    anchors = list(range(first_anchor, t_len, int(stride_rmt)))
    if not anchors:
        return idio, sys_r

    eye_kp1 = torch.eye(n_modes + 1, device=dev, dtype=torch.float32).unsqueeze(0)
    # r_win_all[i] = rows [i .. i + window - 1] (strictly < anchor = i + window)
    r_win_all = r_clean[:-1].unfold(0, window, 1)
    m_win_all = r_fin[:-1].unfold(0, window, 1)
    min_active = float(max(20, window // 2))
    inv_wm1 = 1.0 / float(max(window - 1, 1))
    inv_sqrt_wm1 = math.sqrt(inv_wm1)

    for c0 in range(0, len(anchors), chunk_anchors):
        anc_blk = anchors[c0 : c0 + chunk_anchors]
        bsz = len(anc_blk)
        win_idx = torch.as_tensor([a - window for a in anc_blk], device=dev, dtype=torch.long)
        xw = r_win_all[win_idx].transpose(1, 2).contiguous()  # [B, W, N]
        mw = m_win_all[win_idx].transpose(1, 2).contiguous()  # [B, W, N]

        cnt_a = mw.to(torch.float32).sum(dim=1, keepdim=True)
        active = cnt_a >= min_active
        mu_a = xw.sum(dim=1, keepdim=True) / cnt_a.clamp_min(1.0)
        dx = torch.where(mw & active, xw - mu_a, 0.0)
        var_a = (dx * dx).sum(dim=1, keepdim=True) / (cnt_a - 1.0).clamp_min(1.0)
        sd_a = torch.sqrt(var_a.clamp_min(0.0))
        z = torch.where(mw & active & (sd_a > 1e-6), dx / sd_a.clamp_min(1e-6), 0.0)

        gram = torch.bmm(z, z.transpose(1, 2)) * inv_wm1  # [B, W, W]
        gram = 0.5 * (gram + gram.transpose(1, 2))

        u = u0.unsqueeze(0).expand(bsz, window, n_modes).clone()
        for _ in range(power_iters):
            u_next = torch.bmm(gram, u)
            cols: list[torch.Tensor] = []
            for k_i in range(n_modes):
                vk = u_next[:, :, k_i]
                for qc in cols:
                    vk = vk - (vk * qc).sum(dim=-1, keepdim=True) * qc
                cols.append(
                    vk / torch.linalg.vector_norm(vk, dim=-1, keepdim=True).clamp_min(1e-12)
                )
            u = torch.stack(cols, dim=-1)

        loadings = torch.bmm(z.transpose(1, 2), u) * inv_sqrt_wm1  # [B, N, k]

        # Daily exact cross-sectional ridge OLS for t in [t_start .. t_end)
        t_start = anc_blk[0]
        t_end = min(anc_blk[-1] + int(stride_rmt), t_len)
        t_span = t_end - t_start
        a_local = torch.arange(t_span, device=dev, dtype=torch.long) // int(stride_rmt)
        b_sess = loadings[a_local]  # [t_span, N, k]

        r_cur = ret_cc[t_start:t_end].to(torch.float32)
        ok_cur = r_fin[t_start:t_end]
        ok_f = ok_cur.to(torch.float32)
        b_clean = torch.where(ok_cur.unsqueeze(-1) & torch.isfinite(b_sess), b_sess, 0.0)
        b_aug = torch.cat([ok_f.unsqueeze(-1), b_clean], dim=-1)  # [t_span, N, k+1]
        y_col = torch.where(ok_cur, r_cur, 0.0).unsqueeze(-1)

        btb = torch.bmm(b_aug.transpose(1, 2), b_aug)
        cnt_t = ok_f.sum(dim=1).clamp_min(1.0).view(t_span, 1, 1)
        ridge = (1e-2 * (cnt_t / 100.0) + 1e-3) * eye_kp1
        rhs = torch.bmm(b_aug.transpose(1, 2), y_col)
        coef = torch.linalg.solve_ex(btb + ridge, rhs, check_errors=False)[0]
        pred = torch.bmm(b_aug, coef).squeeze(-1)

        has_cs = ok_f.sum(dim=1, keepdim=True) >= float(n_modes + 4)
        idio[t_start:t_end] = torch.where(ok_cur & has_cs, r_cur - pred, float("nan")).to(dtype)
        sys_r[t_start:t_end] = torch.where(ok_cur & has_cs, pred, float("nan")).to(dtype)

    return idio, sys_r


def _precompute_modality_scalar_signal(
    emb_or_scalar: torch.Tensor | np.ndarray | None,
    mask: torch.Tensor | np.ndarray | None,
    *,
    halflife: float,
    signed_direction: bool,
    device: torch.device,
    dtype: torch.dtype,
    target_shape: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce optional 2D scalar `[T, N]` or 3D embedding `[T, N, D]` strictly causally."""
    t_len, n_a = target_shape
    zeros = torch.zeros(target_shape, dtype=dtype, device=device)
    false_m = torch.zeros(target_shape, dtype=torch.bool, device=device)
    if emb_or_scalar is None or t_len == 0 or n_a == 0:
        return zeros, false_m

    x = _as_optional_tensor(emb_or_scalar, dtype=dtype, device=device)
    assert x is not None
    if x.ndim == 1 and n_a == 1:
        x = x.unsqueeze(1)
    base_m = _normalize_mask_2d(mask, shape=target_shape, device=device)

    if x.ndim == 2:
        if tuple(x.shape) != target_shape:
            raise ValueError(f"2D modality shape {tuple(x.shape)} != {target_shape}")
        valid = base_m & torch.isfinite(x)
        return torch.where(valid, x, 0.0), valid

    if x.ndim == 3:
        if tuple(x.shape[:2]) != target_shape:
            raise ValueError(f"3D modality leading shape {tuple(x.shape[:2])} != {target_shape}")
        if x.shape[-1] == 0:
            return zeros, false_m
        fin = torch.isfinite(x)
        valid = base_m & fin.any(dim=-1)
        x_clean = torch.where(fin & valid.unsqueeze(-1), x, 0.0)
        drift = _causal_embedding_drift(x_clean, valid, halflife=halflife)
        if signed_direction:
            mean_dir = x_clean.mean(dim=-1)
            sig = torch.where(valid, torch.sign(mean_dir) * drift, 0.0)
        else:
            sig = torch.where(valid, drift, 0.0)
        return sig, valid

    raise ValueError(f"Expected 2D [T, N] or 3D [T, N, D] modality tensor; got ndim={x.ndim}")


# ---------------------------------------------------------------------------
# Core Zero-Sync, Bit-Exact Causal Feature Engine (`D3`: 33 Orthogonal Signals)
# ---------------------------------------------------------------------------


def enrich_v2_full_torch(
    open_: torch.Tensor | np.ndarray,
    high: torch.Tensor | np.ndarray,
    low: torch.Tensor | np.ndarray,
    close: torch.Tensor | np.ndarray,
    volume: torch.Tensor | np.ndarray,
    *,
    news: torch.Tensor | np.ndarray | None = None,
    news_count: torch.Tensor | np.ndarray | None = None,
    news_mask: torch.Tensor | np.ndarray | None = None,
    fundamentals: torch.Tensor | np.ndarray | None = None,
    fundamentals_mask: torch.Tensor | np.ndarray | None = None,
    fundamentals_age: torch.Tensor | np.ndarray | None = None,
    fundamental_layout: Literal["auto", "encoded_v31_78", "raw"] = "auto",
    charts: torch.Tensor | np.ndarray | None = None,
    charts_mask: torch.Tensor | np.ndarray | None = None,
    staleness_halflife_days: float = 63.0,
    rmt_window: int = 63,
    rmt_modes: int = 5,
    rmt_stride: int = 5,
    global_t_offset: int = 0,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute the 33 empirically pruned, orthogonal `D3` causal signals (`[T, N, 33]` FP32).

    Strict invariants:
      - Zero host-device syncs (`audit_zero_host_syncs == 0`).
      - Executes all math in master FP32/FP64 inside `_autocast_disabled` for exact BF16 parity.
      - Accepts 1D `[T]` (returns `[T, 33]`) or 2D `[T, N]` (returns `[T, N, 33]`), plus empty
        `T == 0` / `N == 0` panels.
      - Cross-modal inputs (`news`, `charts`) accept either raw 3D embeddings `[T, N, D]` OR
        pre-computed 2D causal scalar signals `[T, N]` (used by `<4 GB` RAM streaming writer).
      - Strictly `0.0` in all cross-modal features whenever a modality is absent, and strictly
        `0.0` across all price-derived features on halted sessions (`volume <= 0`).
      - `global_t_offset` aligns RMT anchors globally so time-slabbed streaming matches full-panel
        execution without boundary drift.
    """
    calc_dt = torch.float64 if compute_dtype == torch.float64 else torch.float32
    o_raw, is_1d = _as_float_2d(open_, dtype=calc_dt)
    dev = o_raw.device
    h_raw, h_1d = _as_float_2d(high, dtype=calc_dt, device=dev)
    l_raw, l_1d = _as_float_2d(low, dtype=calc_dt, device=dev)
    c_raw, c_1d = _as_float_2d(close, dtype=calc_dt, device=dev)
    v_raw, v_1d = _as_float_2d(volume, dtype=calc_dt, device=dev)
    if not (
        o_raw.shape == h_raw.shape == l_raw.shape == c_raw.shape == v_raw.shape
        and is_1d == h_1d == l_1d == c_1d == v_1d
    ):
        raise ValueError("open_, high, low, close, and volume must share identical shapes")

    t_len, n_a = o_raw.shape
    if t_len == 0 or n_a == 0:
        out_shape = (t_len, ENRICHED_V2_FULL_DIM) if is_1d else (t_len, n_a, ENRICHED_V2_FULL_DIM)
        return torch.empty(out_shape, dtype=torch.float32, device=dev)

    with _autocast_disabled(dev):
        px_ok = torch.isfinite(c_raw) & (c_raw > 0.0) & torch.isfinite(o_raw) & (o_raw > 0.0)
        traded = px_ok & torch.isfinite(v_raw) & (v_raw > 0.0)

        o_s = torch.where(px_ok, o_raw, 1e-12).clamp_min(1e-12)
        c_s = torch.where(px_ok, c_raw, 1e-12).clamp_min(1e-12)
        h_s = torch.maximum(
            torch.where(torch.isfinite(h_raw), h_raw, o_s),
            torch.maximum(o_s, c_s),
        )
        l_s = torch.minimum(
            torch.where(torch.isfinite(l_raw) & (l_raw > 0.0), l_raw, o_s).clamp_min(1e-12),
            torch.minimum(o_s, c_s),
        )
        v_s = torch.where(traded, v_raw, 0.0).clamp_min(0.0)

        log_o = torch.log(o_s)
        log_h = torch.log(h_s)
        log_l = torch.log(l_s)
        log_c = torch.log(c_s)
        hl = (log_h - log_l).clamp_min(0.0)
        dvol = (c_s * v_s).clamp_min(0.0)
        log_dvol = torch.where(traded, torch.log1p(dvol), float("nan"))

        ret_cc = torch.full((t_len, n_a), float("nan"), dtype=calc_dt, device=dev)
        ret_on = torch.full((t_len, n_a), float("nan"), dtype=calc_dt, device=dev)
        ret_21 = torch.full((t_len, n_a), float("nan"), dtype=calc_dt, device=dev)
        if t_len > 1:
            pair_ok = traded[1:] & traded[:-1]
            ret_cc[1:] = torch.where(
                pair_ok, (log_c[1:] - log_c[:-1]).clamp(-0.5, 0.5), float("nan")
            )
            ret_on[1:] = torch.where(
                pair_ok, (log_o[1:] - log_c[:-1]).clamp(-0.5, 0.5), float("nan")
            )
        if t_len > 21:
            ret_21[21:] = torch.where(
                traded[21:] & traded[:-21],
                (log_c[21:] - log_c[:-21]).clamp(-1.0, 1.0),
                float("nan"),
            )
        ret_id = torch.where(traded, (log_c - log_o).clamp(-0.5, 0.5), float("nan"))

        # ------------------------------------------------------------------
        # Group 1: Overnight vs Intraday Return & Volatility Decomposition (7)
        # ------------------------------------------------------------------
        on_fin = torch.isfinite(ret_on)
        id_fin = torch.isfinite(ret_id)
        on_safe = torch.where(on_fin, ret_on, 0.0)
        id_safe = torch.where(id_fin, ret_id, 0.0)

        ret_overnight_1d = torch.where(traded & on_fin, on_safe, 0.0)
        on_cnt_5 = _rolling_sum_2d(on_fin.to(calc_dt), 5, assume_finite=True)
        on_cnt_21 = _rolling_sum_2d(on_fin.to(calc_dt), 21, assume_finite=True)
        ret_overnight_5d = torch.where(
            traded & (on_cnt_5 >= 3.0), _rolling_sum_2d(on_safe, 5, assume_finite=True), 0.0
        )
        ret_overnight_21d = torch.where(
            traded & (on_cnt_21 >= 10.0), _rolling_sum_2d(on_safe, 21, assume_finite=True), 0.0
        )

        ret_intraday_1d = torch.where(traded & id_fin, id_safe, 0.0)
        id_cnt_5 = _rolling_sum_2d(id_fin.to(calc_dt), 5, assume_finite=True)
        id_cnt_21 = _rolling_sum_2d(id_fin.to(calc_dt), 21, assume_finite=True)
        ret_intraday_5d = torch.where(
            traded & (id_cnt_5 >= 3.0), _rolling_sum_2d(id_safe, 5, assume_finite=True), 0.0
        )
        ret_intraday_21d_tmp = torch.where(
            traded & (id_cnt_21 >= 10.0), _rolling_sum_2d(id_safe, 21, assume_finite=True), 0.0
        )
        overnight_minus_intraday_21d = torch.where(
            traded & (on_cnt_21 >= 10.0) & (id_cnt_21 >= 10.0),
            ret_overnight_21d - ret_intraday_21d_tmp,
            0.0,
        )

        var_on_21, cnt_on_21 = _rolling_var_anchored_2d(ret_on, 21)
        var_id_21, cnt_id_21 = _rolling_var_anchored_2d(ret_id, 21)
        overnight_vol_share_21 = torch.where(
            traded & (cnt_on_21 >= 10.0) & (cnt_id_21 >= 10.0) & ((var_on_21 + var_id_21) > 1e-10),
            var_on_21 / (var_on_21 + var_id_21 + 1e-10),
            0.0,
        )

        # ------------------------------------------------------------------
        # Group 2: Causal Fractional Differentiation (d in {0.35, 0.50}) (3)
        # ------------------------------------------------------------------
        ffd_price_d035 = _causal_ffd_panel(log_c, traded, 0.35, std_window=63)
        ffd_price_d050 = _causal_ffd_panel(log_c, traded, 0.50, std_window=63)
        ffd_price_mem_slope = torch.where(traded, ffd_price_d035 - ffd_price_d050, 0.0)
        ffd_dvol_d050 = _causal_ffd_panel(
            torch.where(traded, torch.log1p(dvol), 0.0), traded, 0.50, std_window=63
        )

        # ------------------------------------------------------------------
        # Group 3: Causal Rolling 5-Mode RMT Residualized Idiosyncratic (5)
        # ------------------------------------------------------------------
        idio_ret, sys_ret = _causal_rmt_residual_returns(
            ret_cc,
            traded,
            window=int(rmt_window),
            n_modes=int(rmt_modes),
            stride_rmt=int(rmt_stride),
            global_t_offset=int(global_t_offset),
        )
        idio_fin = torch.isfinite(idio_ret)
        idio_safe = torch.where(idio_fin, idio_ret, 0.0)
        rmt_idio_rev_1d = torch.where(traded & idio_fin, -idio_safe, 0.0)

        idio_cnt_5 = _rolling_sum_2d(idio_fin.to(calc_dt), 5, assume_finite=True)
        idio_sum_5 = _rolling_sum_2d(idio_safe, 5, assume_finite=True)
        idio_cnt_21 = _rolling_sum_2d(idio_fin.to(calc_dt), 21, assume_finite=True)
        idio_sum_21 = _rolling_sum_2d(idio_safe, 21, assume_finite=True)
        rmt_idio_mom_21_5 = torch.where(
            traded & (idio_cnt_21 >= 12.0) & (idio_cnt_5 >= 3.0),
            idio_sum_21 - idio_sum_5,
            0.0,
        )

        idio_cnt_63 = _rolling_sum_2d(idio_fin.to(calc_dt), 63, assume_finite=True)
        idio_sum_63 = _rolling_sum_2d(idio_safe, 63, assume_finite=True)
        idio_var_21, _ = _rolling_var_anchored_2d(idio_ret, 21)
        idio_var_63, _ = _rolling_var_anchored_2d(idio_ret, 63)
        idio_sd_63 = torch.sqrt(idio_var_63.clamp_min(0.0))
        rmt_idio_sharpe_63 = torch.where(
            traded & (idio_cnt_63 >= 30.0) & (idio_sd_63 > 1e-6),
            ((idio_sum_63 / idio_cnt_63.clamp_min(1.0)) / idio_sd_63.clamp_min(1e-6)).clamp(
                -5.0, 5.0
            ),
            0.0,
        )

        tot_var_21, tot_cnt_21 = _rolling_var_anchored_2d(ret_cc, 21)
        rmt_idio_r2_21 = torch.where(
            traded & (idio_cnt_21 >= 10.0) & (tot_cnt_21 >= 10.0) & (tot_var_21 > 1e-10),
            (idio_var_21 / (tot_var_21 + 1e-10)).clamp(0.0, 2.0),
            0.0,
        )

        sys_fin = torch.isfinite(sys_ret)
        sys_cnt_5 = _rolling_sum_2d(sys_fin.to(calc_dt), 5, assume_finite=True)
        rmt_factor_ret_5d = torch.where(
            traded & (sys_cnt_5 >= 3.0),
            _rolling_sum_2d(torch.where(sys_fin, sys_ret, 0.0), 5, assume_finite=True),
            0.0,
        )

        # ------------------------------------------------------------------
        # Group 4: Microstructure, Liquidity, Range, Downside-Skew, Tail, MAX (11)
        # ------------------------------------------------------------------
        r_fin = torch.isfinite(ret_cc)
        abs_r = torch.where(r_fin, ret_cc.abs(), 0.0)
        # Compute Amihud 5d-vs-63d change in FP64 with 1bp (1e-4) flat-close floor so large DC
        # log(dvol) offsets and flat-return log singularities cancel cleanly (exact FX invariance!)
        log_amihud_f64 = torch.where(
            traded & r_fin,
            torch.log(abs_r.to(torch.float64) + 1e-4)
            - torch.log(dvol.to(torch.float64).clamp_min(1e-12)),
            float("nan"),
        )
        am_m5, am_c5 = _rolling_mean_cnt_2d(log_amihud_f64, 5)
        am_m63, am_c63 = _rolling_mean_cnt_2d(log_amihud_f64, 63)
        amihud_chg_5_63 = torch.where(
            traded & (am_c5 >= 3.0) & (am_c63 >= 20.0), (am_m5 - am_m63).to(calc_dt), 0.0
        )

        dvol_var_21, dvol_cnt_21 = _rolling_var_anchored_2d(log_dvol, 21)
        dvol_cv_21 = torch.where(
            traded & (dvol_cnt_21 >= 10.0), torch.sqrt(dvol_var_21.clamp_min(0.0)), 0.0
        )

        pk_var_d = torch.where(traded, (hl * hl) / (4.0 * math.log(2.0)), float("nan"))
        pk_m21, pk_c21 = _rolling_mean_cnt_2d(pk_var_d, 21)
        pk_to_cc_ratio_21 = torch.where(
            traded & (pk_c21 >= 10.0) & (tot_cnt_21 >= 10.0) & (tot_var_21 > 1e-10),
            0.5 * torch.log(pk_m21.clamp_min(1e-10) / tot_var_21.clamp_min(1e-10)),
            0.0,
        )

        r_sq = torch.where(r_fin, ret_cc * ret_cc, 0.0)
        rs_pos_63 = _rolling_sum_2d(
            torch.where(r_fin & (ret_cc > 0.0), r_sq, 0.0), 63, assume_finite=True
        )
        rs_neg_63 = _rolling_sum_2d(
            torch.where(r_fin & (ret_cc < 0.0), r_sq, 0.0), 63, assume_finite=True
        )
        cnt_63 = _rolling_sum_2d(r_fin.to(calc_dt), 63, assume_finite=True)
        downside_semivol_ratio_63 = torch.where(
            traded & (cnt_63 >= 20.0) & (rs_pos_63 > 1e-10) & (rs_neg_63 > 1e-10),
            0.5 * torch.log(rs_neg_63.clamp_min(1e-10) / rs_pos_63.clamp_min(1e-10)),
            0.0,
        )

        r_mkt = torch.where(r_fin, ret_cc, 0.0).sum(dim=1, keepdim=True) / r_fin.to(calc_dt).sum(
            dim=1, keepdim=True
        ).clamp_min(1.0)
        mkt_ok = r_fin.sum(dim=1, keepdim=True) >= 5
        r_mkt_nan = torch.where(mkt_ok, r_mkt, float("nan"))
        mkt_m63, mkt_c63 = _rolling_mean_cnt_2d(r_mkt_nan, 63)
        mkt_v63, _ = _rolling_var_anchored_2d(r_mkt_nan, 63)
        mkt_sd63 = torch.sqrt(mkt_v63.clamp_min(0.0))

        # Single-window exact 63-day Harvey-Siddique coskewness in FP64 (strict 63d lookback!)
        both_im = r_fin & mkt_ok
        ri_64 = torch.where(both_im, ret_cc.to(torch.float64), float("nan"))
        rm_64 = torch.where(both_im, r_mkt.expand(t_len, n_a).to(torch.float64), float("nan"))
        m_ri_64, c_im_64 = _rolling_mean_cnt_2d(ri_64, 63)
        m_rm_64, _ = _rolling_mean_cnt_2d(rm_64, 63)
        m_rm2_64, _ = _rolling_mean_cnt_2d(rm_64 * rm_64, 63)
        m_rirm_64, _ = _rolling_mean_cnt_2d(ri_64 * rm_64, 63)
        m_rirm2_64, _ = _rolling_mean_cnt_2d(ri_64 * rm_64 * rm_64, 63)
        ri_v63, _ = _rolling_var_anchored_2d(ret_cc, 63)
        ri_sd63 = torch.sqrt(ri_v63.clamp_min(0.0)).to(torch.float64)
        mkt_v63_64 = mkt_v63.to(torch.float64)
        # Harvey-Siddique coskew numerator: E[(r_i - mu_i)(r_m - mu_m)^2]
        coskew_num_64 = (
            m_rirm2_64
            - 2.0 * m_rm_64 * m_rirm_64
            - m_ri_64 * m_rm2_64
            + 2.0 * m_ri_64 * m_rm_64 * m_rm_64
        )
        coskew_63 = torch.where(
            traded & (c_im_64 >= 25.0) & (ri_sd63 > 1e-6) & (mkt_v63_64 > 1e-8),
            (coskew_num_64 / (ri_sd63 * mkt_v63_64).clamp_min(1e-12)).clamp(-5.0, 5.0).to(calc_dt),
            0.0,
        )

        is_crash = mkt_ok & (mkt_c63 >= 15.0) & (r_mkt < mkt_m63 - mkt_sd63) & (r_mkt < -0.005)
        crash_ratio = torch.where(
            r_fin & is_crash, (ret_cc / r_mkt.clamp_max(-1e-4)).clamp(-6.0, 6.0), float("nan")
        )
        cb_m63, cb_c63 = _rolling_mean_cnt_2d(crash_ratio, 63)
        cov_beta_64 = m_rirm_64 - m_ri_64 * m_rm_64
        norm_beta = torch.where(
            mkt_v63_64 > 1e-8,
            (cov_beta_64 / mkt_v63_64.clamp_min(1e-8)).clamp(-4.0, 4.0).to(calc_dt),
            1.0,
        )
        tail_crash_beta_spread_63 = torch.where(
            traded & (cb_c63 >= 4.0) & (cnt_63 >= 25.0), (cb_m63 - norm_beta).clamp(-5.0, 5.0), 0.0
        )

        r_for_max = torch.where(r_fin, ret_cc, -1e9).transpose(0, 1).unsqueeze(1).contiguous()
        r_for_min = torch.where(r_fin, -ret_cc, -1e9).transpose(0, 1).unsqueeze(1).contiguous()
        max_21 = (
            F.max_pool1d(F.pad(r_for_max, (20, 0), value=-1e9), kernel_size=21, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        min_21 = (
            -F.max_pool1d(F.pad(r_for_min, (20, 0), value=-1e9), kernel_size=21, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        max_ret_21 = torch.where(traded & (tot_cnt_21 >= 10.0) & (max_21 > -1e8), max_21, 0.0)
        max_plus_min_21 = torch.where(
            traded & (tot_cnt_21 >= 10.0) & (max_21 > -1e8) & (min_21 < 1e8),
            max_21 + min_21,
            0.0,
        )

        hl_nan = torch.where(traded, hl, float("nan"))
        hl_m5, hl_c5 = _rolling_mean_cnt_2d(hl_nan, 5)
        hl_m21, hl_c21 = _rolling_mean_cnt_2d(hl_nan, 21)
        hl_m63, hl_c63 = _rolling_mean_cnt_2d(hl_nan, 63)
        range_comp_5_63 = torch.where(
            traded & (hl_c5 >= 3.0) & (hl_c63 >= 20.0) & (hl_m63 > 1e-6),
            torch.log((hl_m5 + 1e-4) / (hl_m63 + 1e-4)),
            0.0,
        )

        h_in = torch.where(traded, log_h, -1e9).transpose(0, 1).unsqueeze(1).contiguous()
        l_in = torch.where(traded, -log_l, -1e9).transpose(0, 1).unsqueeze(1).contiguous()
        hi_21 = (
            F.max_pool1d(F.pad(h_in, (20, 0), value=-1e9), kernel_size=21, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        lo_21 = (
            -F.max_pool1d(F.pad(l_in, (20, 0), value=-1e9), kernel_size=21, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        hi_63 = (
            F.max_pool1d(F.pad(h_in, (62, 0), value=-1e9), kernel_size=63, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        lo_63 = (
            -F.max_pool1d(F.pad(l_in, (62, 0), value=-1e9), kernel_size=63, stride=1)
            .squeeze(1)
            .transpose(0, 1)
        )
        close_pos_63d = torch.where(
            traded & (hl_c63 >= 20.0) & ((hi_63 - lo_63) > 1e-5),
            ((log_c - lo_63) / (hi_63 - lo_63).clamp_min(1e-5)).clamp(0.0, 1.0) * 2.0 - 1.0,
            0.0,
        )
        hl_breakout_intensity_21 = torch.where(
            traded & (hl_c21 >= 10.0) & (hl_m21 > 1e-5) & (hi_21 > -1e8) & (lo_21 < 1e8),
            ((log_c - 0.5 * (hi_21 + lo_21)) / (hl_m21 + 1e-4)).clamp(-6.0, 6.0),
            0.0,
        )

        clv_d = torch.where(
            traded & ((h_s - l_s) > 1e-12),
            ((c_s - l_s) - (h_s - c_s)) / (h_s - l_s).clamp_min(1e-12),
            float("nan"),
        )
        clv_m5, clv_c5 = _rolling_mean_cnt_2d(clv_d, 5)
        intraday_clv_5 = torch.where(traded & (clv_c5 >= 3.0), clv_m5, 0.0)

        # ------------------------------------------------------------------
        # Group 5 (#396 Addendum): Cross-Modal Features (strictly 0.0 if absent) (7)
        # ------------------------------------------------------------------
        n_sig, n_valid = _precompute_modality_scalar_signal(
            news,
            news_mask,
            halflife=5.0,
            signed_direction=True,
            device=dev,
            dtype=calc_dt,
            target_shape=(t_len, n_a),
        )
        both_no = traded & on_fin & n_valid
        g_on = gaussian_rank_features(
            torch.where(both_no, ret_on, 0.0).unsqueeze(-1),
            mask=both_no.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        g_ns = gaussian_rank_features(
            torch.where(both_no, n_sig, 0.0).unsqueeze(-1),
            mask=both_no.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        news_vs_overnight_div = torch.where(both_no, g_on - g_ns, 0.0)

        if news_count is not None:
            nc_t, _ = _as_float_2d(news_count, dtype=calc_dt, device=dev)
            if tuple(nc_t.shape) != (t_len, n_a):
                raise ValueError(f"news_count shape {tuple(nc_t.shape)} != {(t_len, n_a)}")
            nc_ok = n_valid & torch.isfinite(nc_t)
            log_nc = torch.where(nc_ok, torch.log1p(nc_t.clamp_min(0.0)), 0.0)
        else:
            # Fallback to news presence intensity burst when explicit count is unavailable
            nc_ok = n_valid
            log_nc = n_valid.to(calc_dt)
        nc_m21, nc_c21 = _rolling_mean_cnt_2d(torch.where(traded, log_nc, float("nan")), 21)
        news_intensity_burst_21 = torch.where(
            traded & nc_ok & (nc_c21 >= 5.0), log_nc - nc_m21, 0.0
        )

        f_tensor = _as_optional_tensor(fundamentals, dtype=calc_dt, device=dev)
        f_mask_t = (
            _normalize_mask_2d(fundamentals_mask, shape=(t_len, n_a), device=dev)
            if fundamentals_mask is not None
            else None
        )
        f_age_t = _as_optional_tensor(fundamentals_age, dtype=calc_dt, device=dev)
        staleness_scale = math.log1p(max(float(staleness_halflife_days), 1.0)) / math.log(2.0)
        _, pit_v, _, f_valid, f_fresh = _compute_pit_fundamental_composites(
            f_tensor,
            fundamentals_mask=f_mask_t,
            fundamentals_age=f_age_t,
            log_close=log_c,
            fundamental_layout=fundamental_layout,
            staleness_scale=staleness_scale,
            compute_dtype=calc_dt,
        )
        both_fm = traded & torch.isfinite(ret_21) & f_valid
        g_r21_f = gaussian_rank_features(
            torch.where(both_fm, ret_21, 0.0).unsqueeze(-1),
            mask=both_fm.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        fund_val_vs_mom_spread = torch.where(both_fm, pit_v - g_r21_f, 0.0)
        fund_filing_recency = torch.where(traded & f_valid, f_fresh, 0.0)

        c_dr, c_valid = _precompute_modality_scalar_signal(
            charts,
            charts_mask,
            halflife=10.0,
            signed_direction=False,
            device=dev,
            dtype=calc_dt,
            target_shape=(t_len, n_a),
        )
        both_cr = traded & c_valid & torch.isfinite(ret_21)
        g_cd_r = gaussian_rank_features(
            torch.where(both_cr, c_dr, 0.0).unsqueeze(-1),
            mask=both_cr.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        g_r21_c = gaussian_rank_features(
            torch.where(both_cr, ret_21, 0.0).unsqueeze(-1),
            mask=both_cr.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        chart_vs_ret21_div = torch.where(both_cr, g_cd_r - g_r21_c, 0.0)

        both_ci = traded & c_valid & id_fin
        g_cd_i = gaussian_rank_features(
            torch.where(both_ci, c_dr, 0.0).unsqueeze(-1),
            mask=both_ci.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        chart_x_intraday = torch.where(both_ci, g_cd_i * torch.sign(id_safe), 0.0)

        both_cv = traded & c_valid & (hl_c63 >= 20.0)
        g_cd_v = gaussian_rank_features(
            torch.where(both_cv, c_dr, 0.0).unsqueeze(-1),
            mask=both_cv.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        g_vc = gaussian_rank_features(
            torch.where(both_cv, range_comp_5_63, 0.0).unsqueeze(-1),
            mask=both_cv.unsqueeze(-1),
            clip_val=LIMIT,
        ).squeeze(-1)
        chart_x_vol_comp = torch.where(both_cv, g_cd_v * g_vc, 0.0)

        stacked = torch.stack(
            (
                # Group 1: overnight_intraday (7)
                ret_overnight_1d,
                ret_overnight_5d,
                ret_overnight_21d,
                ret_intraday_1d,
                ret_intraday_5d,
                overnight_minus_intraday_21d,
                overnight_vol_share_21,
                # Group 2: causal_ffd (3)
                ffd_price_d050,
                ffd_price_mem_slope,
                ffd_dvol_d050,
                # Group 3: causal_rmt_idio (5)
                rmt_idio_rev_1d,
                rmt_idio_mom_21_5,
                rmt_idio_sharpe_63,
                rmt_idio_r2_21,
                rmt_factor_ret_5d,
                # Group 4: microstructure_tail (11)
                amihud_chg_5_63,
                dvol_cv_21,
                pk_to_cc_ratio_21,
                downside_semivol_ratio_63,
                coskew_63,
                tail_crash_beta_spread_63,
                max_ret_21,
                max_plus_min_21,
                close_pos_63d,
                hl_breakout_intensity_21,
                intraday_clv_5,
                # Group 5: cross_modal (7)
                news_vs_overnight_div,
                news_intensity_burst_21,
                fund_val_vs_mom_spread,
                fund_filing_recency,
                chart_vs_ret21_div,
                chart_x_intraday,
                chart_x_vol_comp,
            ),
            dim=-1,
        )
        out = torch.nan_to_num(stacked, nan=0.0, posinf=LIMIT, neginf=-LIMIT).clamp(-LIMIT, LIMIT)
        out_f32 = out.to(dtype=torch.float32)

    return out_f32.squeeze(1) if is_1d else out_f32


# ---------------------------------------------------------------------------
# Full-Dataset Streaming Materializer (<4 GB RAM Time-Slab Memmap Writer)
# ---------------------------------------------------------------------------


def _assert_pre2024_dates(
    dates: Sequence[str],
    *,
    label: str = "session_dates",
    sealed_date_limit: str = PRE_2024_DATE_LIMIT,
) -> None:
    for d in dates:
        if d is None:
            continue
        s10 = str(d)[:10]
        if s10 >= sealed_date_limit:
            raise ValueError(
                f"SEAL VIOLATION ({label}): date {s10!r} >= {sealed_date_limit!r} "
                f"(2024+ holdout strictly sealed!)"
            )


def _iso_to_epoch_day(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _precompute_3d_modality_chunked_cpu(
    arr: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor | None,
    *,
    halflife: float,
    signed_direction: bool,
    asset_chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a 3D `[T, N, D]` modality array into compact 2D `[T, N]` in small asset chunks."""
    t_len, n_a = int(arr.shape[0]), int(arr.shape[1])
    out_sig = np.zeros((t_len, n_a), dtype=np.float32)
    out_mask = np.zeros((t_len, n_a), dtype=bool)
    for j0 in range(0, n_a, max(1, int(asset_chunk))):
        j1 = min(j0 + int(asset_chunk), n_a)
        sub_x = arr[:, j0:j1]
        sub_m = mask[:, j0:j1] if mask is not None else None
        sig_t, val_t = _precompute_modality_scalar_signal(
            sub_x,
            sub_m,
            halflife=halflife,
            signed_direction=signed_direction,
            device=torch.device("cpu"),
            dtype=torch.float32,
            target_shape=(t_len, j1 - j0),
        )
        out_sig[:, j0:j1] = _to_numpy_contiguous(sig_t)
        out_mask[:, j0:j1] = _to_numpy_contiguous(val_t).astype(bool, copy=False)
    return out_sig, out_mask


class StreamingFullHistoryMaterializer:
    """Bounded-RAM (`<4 GB`) time-slab memmap materializer for full-history US/CN `D3` features.

    Enforces:
      - FM-8 strict market isolation (`US` or `CN` only, never combined).
      - Strict `< 2024-01-01` temporal seal on BOTH `session_dates` and `target_available_at`.
      - Global RMT anchor alignment (`global_t_offset`) + causal overlap (`>= 160` sessions) so
        multi-slab disk memmap output achieves tight parity with single-pass computation.
      - Read-only source directory protection + atomic `manifest.json` + SHA-256 contract.
    """

    def __init__(
        self,
        *,
        market: Literal["US", "CN"],
        slab_sessions: int = 256,
        overlap_sessions: int = 160,
        max_ram_gb: float = 4.0,
        rmt_stride: int = 5,
        device: str | torch.device = "cpu",
    ) -> None:
        if str(market) not in VALID_MARKETS:
            raise ValueError(
                f"FM-8 violation: market must be strictly separate in {VALID_MARKETS}; "
                f"got {market!r}"
            )
        if int(overlap_sessions) < 135:
            raise ValueError(
                f"overlap_sessions must be >= 135 (>= RMT 63 + stride 5 + rolling 63); "
                f"got {overlap_sessions}"
            )
        if float(max_ram_gb) <= 0.0:
            raise ValueError(f"max_ram_gb must be > 0; got {max_ram_gb}")
        self.market: Literal["US", "CN"] = market
        self.slab_sessions = max(16, int(slab_sessions))
        self.overlap_sessions = int(overlap_sessions)
        self.max_ram_gb = float(max_ram_gb)
        self.rmt_stride = max(1, int(rmt_stride))
        self.device = torch.device(device)

    def estimate_slab_ram_gb(self, n_assets: int, slab_t: int, fund_dim: int = 78) -> float:
        """Conservative upper bound on live RAM for one `[slab_t + overlap, N]` compute slab."""
        eff_t = int(slab_t) + int(self.overlap_sessions)
        # 5 OHLCV + ~25 intermediate FP32 buffers + output[33] + optional fundamentals slice
        n_planes_f32 = 5 + 25 + ENRICHED_V2_FULL_DIM + int(fund_dim)
        return float(eff_t * int(n_assets) * n_planes_f32 * 4) / (1024.0**3)

    def _auto_slab_sessions(self, n_assets: int, fund_dim: int = 78) -> int:
        slab_t = self.slab_sessions
        while slab_t > 32 and self.estimate_slab_ram_gb(n_assets, slab_t, fund_dim) > (
            0.85 * self.max_ram_gb
        ):
            slab_t = max(32, slab_t // 2)
        return slab_t

    def materialize_panel(
        self,
        *,
        output_dir: str | Path,
        session_dates: Sequence[str],
        tickers: Sequence[str],
        open_: np.ndarray | torch.Tensor,
        high: np.ndarray | torch.Tensor,
        low: np.ndarray | torch.Tensor,
        close: np.ndarray | torch.Tensor,
        volume: np.ndarray | torch.Tensor,
        news: np.ndarray | torch.Tensor | None = None,
        news_count: np.ndarray | torch.Tensor | None = None,
        news_mask: np.ndarray | torch.Tensor | None = None,
        fundamentals: np.ndarray | torch.Tensor | None = None,
        fundamentals_mask: np.ndarray | torch.Tensor | None = None,
        fundamentals_age: np.ndarray | torch.Tensor | None = None,
        fundamental_layout: Literal["auto", "encoded_v31_78", "raw"] = "auto",
        charts: np.ndarray | torch.Tensor | None = None,
        charts_mask: np.ndarray | torch.Tensor | None = None,
        target_available_at: Sequence[str] | None = None,
        output_dtype: np.dtype | type = np.float32,
        export_npz: bool = False,
        sealed_date_limit: str = PRE_2024_DATE_LIMIT,
    ) -> dict[str, Any]:
        """Stream `[T, N, 33]` features time-slab by time-slab directly into a disk memmap."""
        _assert_pre2024_dates(
            session_dates, label="session_dates", sealed_date_limit=sealed_date_limit
        )
        if target_available_at is not None:
            _assert_pre2024_dates(
                target_available_at,
                label="target_available_at",
                sealed_date_limit=sealed_date_limit,
            )

        o_np = _to_numpy_contiguous(open_) if isinstance(open_, torch.Tensor) else np.asarray(open_)
        h_np = _to_numpy_contiguous(high) if isinstance(high, torch.Tensor) else np.asarray(high)
        l_np = _to_numpy_contiguous(low) if isinstance(low, torch.Tensor) else np.asarray(low)
        c_np = _to_numpy_contiguous(close) if isinstance(close, torch.Tensor) else np.asarray(close)
        v_np = (
            _to_numpy_contiguous(volume) if isinstance(volume, torch.Tensor) else np.asarray(volume)
        )

        t_len, n_a = int(o_np.shape[0]), int(o_np.shape[1])
        if len(session_dates) != t_len:
            raise ValueError(f"len(session_dates)={len(session_dates)} != T={t_len}")
        if len(tickers) != n_a:
            raise ValueError(f"len(tickers)={len(tickers)} != N={n_a}")

        # Pre-reduce 3D embeddings into compact 2D causal drift signals in small asset chunks
        # so multi-slab EWMA parity is exact and RAM stays strictly bounded!
        news_2d: np.ndarray | None = None
        news_m_2d: np.ndarray | None = (
            _to_numpy_contiguous(news_mask).astype(bool, copy=False)
            if news_mask is not None
            else None
        )
        if news is not None:
            if news.ndim == 3:
                news_2d, news_m_2d = _precompute_3d_modality_chunked_cpu(
                    news, news_mask, halflife=5.0, signed_direction=True
                )
            else:
                news_2d = _to_numpy_contiguous(news).astype(np.float32, copy=False)

        charts_2d: np.ndarray | None = None
        charts_m_2d: np.ndarray | None = (
            _to_numpy_contiguous(charts_mask).astype(bool, copy=False)
            if charts_mask is not None
            else None
        )
        if charts is not None:
            if charts.ndim == 3:
                charts_2d, charts_m_2d = _precompute_3d_modality_chunked_cpu(
                    charts, charts_mask, halflife=10.0, signed_direction=False
                )
            else:
                charts_2d = _to_numpy_contiguous(charts).astype(np.float32, copy=False)

        nc_np = (
            _to_numpy_contiguous(news_count).astype(np.float32, copy=False)
            if news_count is not None
            else None
        )
        f_np = (
            _to_numpy_contiguous(fundamentals)
            if isinstance(fundamentals, torch.Tensor)
            else (np.asarray(fundamentals) if fundamentals is not None else None)
        )
        fm_np = (
            _to_numpy_contiguous(fundamentals_mask).astype(bool, copy=False)
            if fundamentals_mask is not None
            else None
        )
        fa_np = (
            _to_numpy_contiguous(fundamentals_age).astype(np.float32, copy=False)
            if fundamentals_age is not None
            else None
        )

        fund_dim = int(f_np.shape[-1]) if (f_np is not None and f_np.ndim == 3) else 0
        eff_slab_t = self._auto_slab_sessions(n_a, fund_dim=fund_dim)
        est_ram_gb = self.estimate_slab_ram_gb(n_a, eff_slab_t, fund_dim=fund_dim)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_np_dt = np.dtype(output_dtype)
        mm_path = out_dir / "enriched_v2_full.npy"
        out_mm = np.lib.format.open_memmap(
            mm_path,
            mode="w+",
            dtype=out_np_dt,
            shape=(t_len, n_a, ENRICHED_V2_FULL_DIM),
        )

        h_ctx = hashlib.sha256()
        h_ctx.update(json.dumps(list(ENRICHED_V2_FULL_NAMES)).encode("utf-8"))
        h_ctx.update(json.dumps(list(session_dates)).encode("utf-8"))
        n_slabs = 0

        with torch.no_grad():
            for t0 in range(0, t_len, eff_slab_t):
                t1 = min(t0 + eff_slab_t, t_len)
                s0 = max(0, t0 - self.overlap_sessions)
                # Align s0 to stride_rmt boundary for crisp global anchor alignment
                if s0 > 0:
                    s0 = (s0 // self.rmt_stride) * self.rmt_stride
                sl = slice(s0, t1)

                o_t = torch.from_numpy(np.ascontiguousarray(o_np[sl], dtype=np.float32)).to(
                    self.device
                )
                h_t = torch.from_numpy(np.ascontiguousarray(h_np[sl], dtype=np.float32)).to(
                    self.device
                )
                l_t = torch.from_numpy(np.ascontiguousarray(l_np[sl], dtype=np.float32)).to(
                    self.device
                )
                c_t = torch.from_numpy(np.ascontiguousarray(c_np[sl], dtype=np.float32)).to(
                    self.device
                )
                v_t = torch.from_numpy(np.ascontiguousarray(v_np[sl], dtype=np.float32)).to(
                    self.device
                )

                kw_sl: dict[str, Any] = dict(
                    fundamental_layout=fundamental_layout,
                    rmt_stride=self.rmt_stride,
                    global_t_offset=int(s0),
                )
                if news_2d is not None:
                    kw_sl["news"] = torch.from_numpy(
                        np.ascontiguousarray(news_2d[sl], dtype=np.float32)
                    ).to(self.device)
                if news_m_2d is not None:
                    kw_sl["news_mask"] = torch.from_numpy(
                        np.ascontiguousarray(news_m_2d[sl], dtype=bool)
                    ).to(self.device)
                if nc_np is not None:
                    kw_sl["news_count"] = torch.from_numpy(
                        np.ascontiguousarray(nc_np[sl], dtype=np.float32)
                    ).to(self.device)
                if f_np is not None:
                    kw_sl["fundamentals"] = torch.from_numpy(
                        np.ascontiguousarray(f_np[sl], dtype=np.float32)
                    ).to(self.device)
                if fm_np is not None:
                    kw_sl["fundamentals_mask"] = torch.from_numpy(
                        np.ascontiguousarray(fm_np[sl], dtype=bool)
                    ).to(self.device)
                if fa_np is not None:
                    kw_sl["fundamentals_age"] = torch.from_numpy(
                        np.ascontiguousarray(fa_np[sl], dtype=np.float32)
                    ).to(self.device)
                if charts_2d is not None:
                    kw_sl["charts"] = torch.from_numpy(
                        np.ascontiguousarray(charts_2d[sl], dtype=np.float32)
                    ).to(self.device)
                if charts_m_2d is not None:
                    kw_sl["charts_mask"] = torch.from_numpy(
                        np.ascontiguousarray(charts_m_2d[sl], dtype=bool)
                    ).to(self.device)

                slab_feats = enrich_v2_full_torch(o_t, h_t, l_t, c_t, v_t, **kw_sl)
                keep_local = slice(t0 - s0, t1 - s0)
                slab_np = _to_numpy_contiguous(slab_feats[keep_local]).astype(out_np_dt, copy=False)
                out_mm[t0:t1] = slab_np
                h_ctx.update(slab_np.tobytes())
                n_slabs += 1

        out_mm.flush()
        del out_mm

        sha256_contract = h_ctx.hexdigest()
        sess_epochs = np.asarray([_iso_to_epoch_day(d) for d in session_dates], dtype=np.int32)
        if sess_epochs.size > 0 and int(np.max(sess_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
            max_ep = int(np.max(sess_epochs))
            raise ValueError(
                f"SEAL VIOLATION: max epoch day {max_ep} >= {PRE_2024_EPOCH_DAY_LIMIT}"
            )

        npz_path: Path | None = None
        if export_npz:
            dtype_tag = "fp16" if out_np_dt == np.float16 else "fp32"
            npz_path = out_dir / f"enriched_v2_full_{self.market}_{dtype_tag}.npz"
            mm_ro = np.load(mm_path, mmap_mode="r")
            np.savez(
                npz_path,
                enriched_v2_full=np.asarray(mm_ro),
                feature_names=np.asarray(ENRICHED_V2_FULL_NAMES, dtype="U64"),
                session_epochs=sess_epochs,
                session_dates=np.asarray(session_dates, dtype="U10"),
                tickers=np.asarray(tickers, dtype="U32"),
                market=np.asarray(self.market, dtype="U4"),
            )

        manifest = dict(
            schema_version="mars_titan_v2_full_memmap_1",
            market=self.market,
            strictly_pre_2024=True,
            sealed_date_limit=sealed_date_limit,
            n_sessions=t_len,
            n_assets=n_a,
            n_features=ENRICHED_V2_FULL_DIM,
            feature_names=list(ENRICHED_V2_FULL_NAMES),
            feature_groups={k: list(v) for k, v in ENRICHED_V2_GROUPS.items()},
            dropped_candidates=dict(DROPPED_CANDIDATE_AUDIT_REASONS),
            output_dtype=str(out_np_dt),
            slab_sessions=int(eff_slab_t),
            overlap_sessions=int(self.overlap_sessions),
            n_slabs=int(n_slabs),
            estimated_peak_ram_gb=round(est_ram_gb, 4),
            max_ram_gb=float(self.max_ram_gb),
            memmap_file=str(mm_path.name),
            npz_file=str(npz_path.name) if npz_path is not None else None,
            min_date=str(session_dates[0]) if t_len > 0 else "",
            max_date=str(session_dates[-1]) if t_len > 0 else "",
            sha256_contract=sha256_contract,
        )
        m_path = out_dir / "manifest.json"
        m_tmp = out_dir / "manifest.json.tmp"
        m_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        m_tmp.replace(m_path)
        return manifest

    def materialize_from_disk_readonly(
        self,
        *,
        materialization_root: str | Path,
        output_dir: str | Path,
        max_assets: int = 0,
        max_workers: int = 8,
        output_dtype: np.dtype | type = np.float16,
        export_npz: bool = False,
        sealed_date_limit: str = PRE_2024_DATE_LIMIT,
    ) -> dict[str, Any]:
        """Stream directly from READ-ONLY `prepared-v3.1` + `encoded-history-v3.1` + `targets-v3.1`.

        Strictly protects `materialization_root` (read-only), rejects `>= 2024-01-01` sessions &
        targets, uses per-ticker streaming embedding drift (`<50 MB` RAM), and writes a disk-backed
        memmap without mutating any source files.
        """
        import pyarrow.parquet as pq

        mat_root = Path(materialization_root).resolve()
        out_res = Path(output_dir).resolve()
        if out_res == mat_root or mat_root in out_res.parents:
            raise ValueError(
                f"Directorio fuente de solo lectura protegido: output_dir={out_res} "
                f"no puede coincidir ni estar dentro de {mat_root}"
            )

        prep_dir = mat_root / "prepared-v3.1" / "prepared" / self.market
        enc_dir = mat_root / "encoded-history-v3.1" / "samples" / self.market
        all_tickers = sorted(p.name for p in prep_dir.iterdir() if p.is_dir())
        if max_assets > 0 and len(all_tickers) > max_assets:
            stride = max(1, len(all_tickers) // int(max_assets))
            tickers = all_tickers[::stride][: int(max_assets)]
        else:
            tickers = all_tickers

        def _scan_dates(tkr: str) -> set[str]:
            pf = prep_dir / tkr / "prices.parquet"
            if not pf.is_file():
                return set()
            return {
                str(s)[:10]
                for s in pq.read_table(pf, columns=["session"])["session"].to_pylist()
                if s is not None and str(s)[:10] < sealed_date_limit
            }

        date_set: set[str] = set()
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            for ds in ex.map(_scan_dates, tickers[:: max(1, len(tickers) // 80)]):
                date_set.update(ds)
        session_dates = sorted(date_set)
        d2t = {d: i for i, d in enumerate(session_dates)}
        t_len, n_a = len(session_dates), len(tickers)

        open_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
        high_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
        low_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
        close_p = np.full((t_len, n_a), np.nan, dtype=np.float32)
        vol_p = np.zeros((t_len, n_a), dtype=np.float32)
        news_sig_p = np.zeros((t_len, n_a), dtype=np.float32)
        news_cnt_p = np.zeros((t_len, n_a), dtype=np.float32)
        news_mask_p = np.zeros((t_len, n_a), dtype=bool)
        chart_dr_p = np.zeros((t_len, n_a), dtype=np.float32)
        chart_mask_p = np.zeros((t_len, n_a), dtype=bool)
        fund_mask_p = np.zeros((t_len, n_a), dtype=bool)

        # Fundamentals FP32 memmap in output_dir if > 512 MB (keeps RAM strictly <4 GB!)
        out_res.mkdir(parents=True, exist_ok=True)
        fund_bytes = t_len * n_a * 78 * 4
        fund_tmp_path = out_res / "_tmp_fundamentals_f32.mmap"
        if fund_bytes > 512 * 1024 * 1024:
            fund_p: np.ndarray = np.memmap(
                fund_tmp_path, dtype=np.float32, mode="w+", shape=(t_len, n_a, 78)
            )
            fund_p[:] = 0.0
        else:
            fund_p = np.zeros((t_len, n_a, 78), dtype=np.float32)

        def _ingest_one(args: tuple[int, str]) -> int:
            j, tk = args
            pf = prep_dir / tk / "prices.parquet"
            if pf.is_file():
                pt = pq.read_table(
                    pf, columns=["session", "open", "high", "low", "close", "volume"]
                )
                sv = pt["session"].to_pylist()
                si, di = [], []
                for i, sr in enumerate(sv):
                    if sr is None:
                        continue
                    s10 = str(sr)[:10]
                    if s10 >= sealed_date_limit:
                        continue
                    ti = d2t.get(s10)
                    if ti is not None:
                        si.append(i)
                        di.append(ti)
                if si:
                    sia = np.asarray(si, dtype=np.int64)
                    dia = np.asarray(di, dtype=np.int64)
                    open_p[dia, j] = pt["open"].to_numpy(zero_copy_only=False)[sia]
                    high_p[dia, j] = pt["high"].to_numpy(zero_copy_only=False)[sia]
                    low_p[dia, j] = pt["low"].to_numpy(zero_copy_only=False)[sia]
                    close_p[dia, j] = pt["close"].to_numpy(zero_copy_only=False)[sia]
                    vol_p[dia, j] = np.nan_to_num(
                        pt["volume"].to_numpy(zero_copy_only=False)[sia], nan=0.0
                    )

            ef = enc_dir / tk / "samples.parquet"
            if ef.is_file():
                et = pq.read_table(
                    ef,
                    columns=["session", "presence", "news_count", "fundamentals", "news", "charts"],
                )
                esv = et["session"].to_pylist()
                esi, edi = [], []
                for i, sr in enumerate(esv):
                    if sr is None:
                        continue
                    s10 = str(sr)[:10]
                    if s10 >= sealed_date_limit:
                        continue
                    ti = d2t.get(s10)
                    if ti is not None:
                        esi.append(i)
                        edi.append(ti)
                if esi:
                    sia = np.asarray(esi, dtype=np.int64)
                    dia = np.asarray(edi, dtype=np.int64)
                    pres_e = np.asarray(
                        et["presence"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=bool,
                    ).reshape(-1, 5)[sia]
                    pres_m = pres_e[:, list(ENCODED_TO_MODEL_MODALITY_INDEX)]
                    fund_mask_p[dia, j] = pres_m[:, 1]
                    n_ok = pres_m[:, 3]
                    c_ok = pres_m[:, 4]
                    news_cnt_p[dia, j] = np.nan_to_num(
                        et["news_count"].to_numpy(zero_copy_only=False)[sia].astype(np.float32),
                        nan=0.0,
                    )
                    fund_p[dia, j] = np.asarray(
                        et["fundamentals"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(-1, 78)[sia]

                    if n_ok.any():
                        n_arr = np.asarray(
                            et["news"].combine_chunks().values.to_numpy(zero_copy_only=False),
                            dtype=np.float32,
                        ).reshape(-1, 384)[sia]
                        n_full = np.zeros((t_len, 1, 384), dtype=np.float32)
                        nm_full = np.zeros((t_len, 1), dtype=bool)
                        n_full[dia, 0] = n_arr
                        nm_full[dia, 0] = n_ok
                        sig_t, val_t = _precompute_modality_scalar_signal(
                            n_full,
                            nm_full,
                            halflife=5.0,
                            signed_direction=True,
                            device=torch.device("cpu"),
                            dtype=torch.float32,
                            target_shape=(t_len, 1),
                        )
                        news_sig_p[:, j] = _to_numpy_contiguous(sig_t)[:, 0]
                        news_mask_p[:, j] = _to_numpy_contiguous(val_t)[:, 0].astype(bool)

                    if c_ok.any():
                        c_arr = np.asarray(
                            et["charts"].combine_chunks().values.to_numpy(zero_copy_only=False),
                            dtype=np.float32,
                        ).reshape(-1, 512)[sia]
                        c_full = np.zeros((t_len, 1, 512), dtype=np.float32)
                        cm_full = np.zeros((t_len, 1), dtype=bool)
                        c_full[dia, 0] = c_arr
                        cm_full[dia, 0] = c_ok
                        dr_t, val_t = _precompute_modality_scalar_signal(
                            c_full,
                            cm_full,
                            halflife=10.0,
                            signed_direction=False,
                            device=torch.device("cpu"),
                            dtype=torch.float32,
                            target_shape=(t_len, 1),
                        )
                        chart_dr_p[:, j] = _to_numpy_contiguous(dr_t)[:, 0]
                        chart_mask_p[:, j] = _to_numpy_contiguous(val_t)[:, 0].astype(bool)
            return j

        try:
            with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
                for _ in ex.map(_ingest_one, enumerate(tickers)):
                    pass

            return self.materialize_panel(
                output_dir=out_res,
                session_dates=session_dates,
                tickers=tickers,
                open_=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=vol_p,
                news=news_sig_p,
                news_count=news_cnt_p,
                news_mask=news_mask_p,
                fundamentals=fund_p,
                fundamentals_mask=fund_mask_p,
                fundamental_layout="encoded_v31_78",
                charts=chart_dr_p,
                charts_mask=chart_mask_p,
                output_dtype=output_dtype,
                export_npz=export_npz,
                sealed_date_limit=sealed_date_limit,
            )
        finally:
            if fund_tmp_path.is_file():
                fund_tmp_path.unlink(missing_ok=True)


def materialize_panel_v2_memmap(
    *,
    output_dir: str | Path,
    market: Literal["US", "CN"],
    session_dates: Sequence[str],
    tickers: Sequence[str],
    open_: np.ndarray | torch.Tensor,
    high: np.ndarray | torch.Tensor,
    low: np.ndarray | torch.Tensor,
    close: np.ndarray | torch.Tensor,
    volume: np.ndarray | torch.Tensor,
    news: np.ndarray | torch.Tensor | None = None,
    news_count: np.ndarray | torch.Tensor | None = None,
    news_mask: np.ndarray | torch.Tensor | None = None,
    fundamentals: np.ndarray | torch.Tensor | None = None,
    fundamentals_mask: np.ndarray | torch.Tensor | None = None,
    fundamentals_age: np.ndarray | torch.Tensor | None = None,
    fundamental_layout: Literal["auto", "encoded_v31_78", "raw"] = "auto",
    charts: np.ndarray | torch.Tensor | None = None,
    charts_mask: np.ndarray | torch.Tensor | None = None,
    target_available_at: Sequence[str] | None = None,
    slab_sessions: int = 256,
    overlap_sessions: int = 160,
    max_ram_gb: float = 4.0,
    device: str | torch.device = "cpu",
    output_dtype: np.dtype | type = np.float32,
    export_npz: bool = False,
) -> dict[str, Any]:
    """Functional wrapper around `StreamingFullHistoryMaterializer.materialize_panel`."""
    mat = StreamingFullHistoryMaterializer(
        market=market,
        slab_sessions=slab_sessions,
        overlap_sessions=overlap_sessions,
        max_ram_gb=max_ram_gb,
        device=device,
    )
    return mat.materialize_panel(
        output_dir=output_dir,
        session_dates=session_dates,
        tickers=tickers,
        open_=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        news=news,
        news_count=news_count,
        news_mask=news_mask,
        fundamentals=fundamentals,
        fundamentals_mask=fundamentals_mask,
        fundamentals_age=fundamentals_age,
        fundamental_layout=fundamental_layout,
        charts=charts,
        charts_mask=charts_mask,
        target_available_at=target_available_at,
        output_dtype=output_dtype,
        export_npz=export_npz,
    )


# ---------------------------------------------------------------------------
# ZeroCopySessionStore Adapter (`D3` Compatible, Dense & Ragged, Strictly <2024)
# ---------------------------------------------------------------------------


def _scatter_to_panel(
    arr: np.ndarray,
    row_t: np.ndarray,
    row_col: np.ndarray,
    t_len: int,
    n_uniq: int,
    *,
    fill_value: float = float("nan"),
) -> np.ndarray:
    tail = arr.shape[1:]
    dtype = np.float32 if np.issubdtype(arr.dtype, np.floating) else arr.dtype
    out = np.full((t_len, n_uniq, *tail), fill_value, dtype=dtype)
    out[row_t, row_col] = arr.astype(dtype, copy=False)
    return out


def enrich_session_store_v2_full(
    store: ZeroCopySessionStore,
    output_dir: str | Path,
    *,
    market: Literal["US", "CN"],
    ohlcv: Mapping[str, np.ndarray | torch.Tensor] | None = None,
    ohlcv_layout: Literal["store", "canonical"] = "store",
    append_to_physics_v4: bool = True,
    store_enriched_key: str = "enriched_v2_full",
    modality_mask_layout: str | None = None,
    fundamental_layout: Literal["auto", "encoded_v31_78", "raw"] = "auto",
    device: str | torch.device = "cpu",
    output_dtype: np.dtype | type = np.float32,
    sealed_test_start_year: int = 2024,
    allow_sealed_test: bool = False,
) -> tuple[ZeroCopySessionStore, dict[str, Any]]:
    """Enrich a `ZeroCopySessionStore` (dense or ragged) with the 33 `D3` v2_full features.

    Never mutates the source store; enforces `< 2024` seal and FM-8 `US`/`CN` isolation;
    attaches `enriched_v2_full` and optionally appends to `physics_v4`.
    """
    if str(market) not in VALID_MARKETS:
        raise ValueError(
            f"FM-8 violation: market must be strictly separate in {VALID_MARKETS}; got {market!r}"
        )
    years = np.asarray(store.session_years, dtype=np.int64)
    max_year = int(np.max(years)) if years.size else 0
    if max_year >= int(sealed_test_start_year) and not allow_sealed_test:
        raise ValueError(
            f"Acceso denegado: bloque {sealed_test_start_year}+ sellado en store "
            f"(max_year={max_year}); pase allow_sealed_test=True únicamente en evaluación final"
        )

    out_path = Path(output_dir)
    out_res = out_path.resolve()
    src_res = store.store_dir.resolve()
    if out_res == src_res or src_res in out_res.parents:
        raise ValueError(
            f"Directorio fuente de solo lectura protegido: output_dir={out_res} "
            f"no puede coincidir ni estar dentro de store_dir={src_res}"
        )

    eff_mod_layout = str(
        modality_mask_layout if modality_mask_layout is not None else store.modality_mask_layout
    )
    if eff_mod_layout not in ("model", "encoded_v31"):
        raise ValueError(f"modality_mask_layout inválido: {eff_mod_layout!r}")

    dev = torch.device(device)
    t_len = len(store)
    raw_ids = np.asarray(store.raw_array("asset_ids"), dtype=np.int64)

    if store.layout == "dense" and bool(np.all(raw_ids == raw_ids[0:1])):
        needs_scatter = False
        n_panel = int(raw_ids.shape[1])
        row_t = np.empty(0, dtype=np.int64)
        row_col = np.empty(0, dtype=np.int64)
    else:
        needs_scatter = True
        if store.layout == "dense":
            n_row_t = int(raw_ids.shape[1])
            flat_ids = raw_ids.reshape(-1)
            row_t = np.repeat(np.arange(t_len, dtype=np.int64), n_row_t)
        else:
            assert store.session_offsets is not None
            offs = np.asarray(store.session_offsets, dtype=np.int64)
            counts = np.diff(offs)
            flat_ids = raw_ids
            row_t = np.repeat(np.arange(t_len, dtype=np.int64), counts)
        uniq_ids = np.unique(flat_ids)
        n_panel = int(len(uniq_ids))
        row_col = np.searchsorted(uniq_ids, flat_ids).astype(np.int64)

    def _to_panel(key: str, *, fill: float = float("nan")) -> np.ndarray | None:
        if key not in store.keys():
            return None
        raw_a = store.raw_array(key)
        arr = np.array(raw_a, copy=True) if not raw_a.flags.writeable else np.asarray(raw_a)
        if not needs_scatter:
            return arr
        flat = arr.reshape(-1, *arr.shape[2:]) if store.layout == "dense" else arr
        return _scatter_to_panel(flat, row_t, row_col, t_len, n_panel, fill_value=fill)

    if ohlcv is not None:
        o_p, h_p, l_p, c_p, v_p = (
            _to_numpy_contiguous(ohlcv[k]).astype(np.float32, copy=False)
            for k in ("open", "high", "low", "close", "volume")
        )
        if needs_scatter and ohlcv_layout == "store":
            if store.layout == "ragged":
                o_p = _scatter_to_panel(o_p, row_t, row_col, t_len, n_panel)
                h_p = _scatter_to_panel(h_p, row_t, row_col, t_len, n_panel)
                l_p = _scatter_to_panel(l_p, row_t, row_col, t_len, n_panel)
                c_p = _scatter_to_panel(c_p, row_t, row_col, t_len, n_panel)
                v_p = _scatter_to_panel(v_p, row_t, row_col, t_len, n_panel, fill_value=0.0)
            else:
                o_p = _scatter_to_panel(o_p.reshape(-1), row_t, row_col, t_len, n_panel)
                h_p = _scatter_to_panel(h_p.reshape(-1), row_t, row_col, t_len, n_panel)
                l_p = _scatter_to_panel(l_p.reshape(-1), row_t, row_col, t_len, n_panel)
                c_p = _scatter_to_panel(c_p.reshape(-1), row_t, row_col, t_len, n_panel)
                v_p = _scatter_to_panel(
                    v_p.reshape(-1), row_t, row_col, t_len, n_panel, fill_value=0.0
                )
    elif all(k in store.keys() for k in ("open", "high", "low", "close", "volume")):
        o_p = _to_panel("open")
        h_p = _to_panel("high")
        l_p = _to_panel("low")
        c_p = _to_panel("close")
        v_p = _to_panel("volume", fill=0.0)
        assert (
            o_p is not None
            and h_p is not None
            and l_p is not None
            and c_p is not None
            and v_p is not None
        )
    else:
        pr = _to_panel("prices")
        if pr is None or pr.ndim != 3 or pr.shape[-1] < 5:
            raise ValueError("Store lacks explicit ohlcv or 5-column OHLCV prices array")
        o_p, h_p, l_p, c_p, v_p = (
            pr[..., 0],
            pr[..., 1],
            pr[..., 2],
            pr[..., 3],
            np.nan_to_num(pr[..., 4], nan=0.0),
        )

    mod_mask_p = _to_panel("modality_mask", fill=0.0)
    if mod_mask_p is not None and mod_mask_p.shape[-1] == 5 and eff_mod_layout == "encoded_v31":
        mod_mask_p = mod_mask_p[..., list(ENCODED_TO_MODEL_MODALITY_INDEX)]
    mod_age_p = _to_panel("modality_age", fill=0.0)
    if mod_age_p is not None and mod_age_p.shape[-1] == 5 and eff_mod_layout == "encoded_v31":
        mod_age_p = mod_age_p[..., list(ENCODED_TO_MODEL_MODALITY_INDEX)]

    with torch.no_grad(), _autocast_disabled(dev):
        v2_t = enrich_v2_full_torch(
            torch.from_numpy(np.ascontiguousarray(o_p, dtype=np.float32)).to(dev),
            torch.from_numpy(np.ascontiguousarray(h_p, dtype=np.float32)).to(dev),
            torch.from_numpy(np.ascontiguousarray(l_p, dtype=np.float32)).to(dev),
            torch.from_numpy(np.ascontiguousarray(c_p, dtype=np.float32)).to(dev),
            torch.from_numpy(np.ascontiguousarray(v_p, dtype=np.float32)).to(dev),
            news=_to_panel("news"),
            news_mask=(mod_mask_p[..., 3] > 0.5) if mod_mask_p is not None else None,
            fundamentals=_to_panel("fundamentals"),
            fundamentals_mask=(mod_mask_p[..., 1] > 0.5) if mod_mask_p is not None else None,
            fundamentals_age=mod_age_p[..., 1] if mod_age_p is not None else None,
            fundamental_layout=fundamental_layout,
            charts=_to_panel("charts"),
            charts_mask=(mod_mask_p[..., 4] > 0.5) if mod_mask_p is not None else None,
        )
        v2_panel = _to_numpy_contiguous(v2_t).astype(np.float32, copy=False)

    if not needs_scatter:
        v2_layout = v2_panel
    elif store.layout == "dense":
        v2_layout = v2_panel[row_t, row_col].reshape(
            t_len, int(raw_ids.shape[1]), ENRICHED_V2_FULL_DIM
        )
    else:
        v2_layout = v2_panel[row_t, row_col]

    out_np_dt = np.dtype(output_dtype)
    out_arrays: dict[str, np.ndarray] = {
        k: np.asarray(store.raw_array(k)).copy() for k in store.keys()
    }
    if (
        "modality_mask" in out_arrays
        and out_arrays["modality_mask"].shape[-1] == 5
        and eff_mod_layout == "encoded_v31"
    ):
        out_arrays["modality_mask"] = np.ascontiguousarray(
            out_arrays["modality_mask"][..., list(ENCODED_TO_MODEL_MODALITY_INDEX)]
        )
    if (
        "modality_age" in out_arrays
        and out_arrays["modality_age"].shape[-1] == 5
        and eff_mod_layout == "encoded_v31"
    ):
        out_arrays["modality_age"] = np.ascontiguousarray(
            out_arrays["modality_age"][..., list(ENCODED_TO_MODEL_MODALITY_INDEX)]
        )
    out_arrays[store_enriched_key] = np.ascontiguousarray(v2_layout.astype(out_np_dt, copy=False))
    if append_to_physics_v4:
        if "physics_v4" in out_arrays:
            base_phys = out_arrays["physics_v4"].astype(np.float32, copy=False)
            out_arrays["physics_v4"] = np.ascontiguousarray(
                np.concatenate([base_phys, v2_layout], axis=-1).astype(out_np_dt, copy=False)
            )
        else:
            out_arrays["physics_v4"] = out_arrays[store_enriched_key].copy()

    offsets_arg = (
        np.asarray(store.session_offsets, dtype=np.int64)
        if store.session_offsets is not None
        else None
    )
    ZeroCopySessionStore.save(
        out_path,
        session_years=years,
        arrays=out_arrays,
        session_offsets=offsets_arg,
        modality_mask_layout="model",
    )

    h_ctx = hashlib.sha256()
    h_ctx.update(json.dumps(list(ENRICHED_V2_FULL_NAMES)).encode("utf-8"))
    h_ctx.update(years.tobytes())
    h_ctx.update(out_arrays[store_enriched_key].tobytes())
    sha256_contract = h_ctx.hexdigest()

    manifest_path = out_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["v2_full_enrichment"] = dict(
        market=market,
        feature_names=list(ENRICHED_V2_FULL_NAMES),
        n_v2_features=ENRICHED_V2_FULL_DIM,
        store_enriched_key=store_enriched_key,
        append_to_physics_v4=bool(append_to_physics_v4),
        strictly_pre_2024=bool(max_year < int(sealed_test_start_year)),
        sha256_contract=sha256_contract,
    )
    m_tmp = out_path / "manifest.json.tmp"
    m_tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    m_tmp.replace(manifest_path)

    report = dict(
        output_dir=str(out_path),
        market=market,
        layout=store.layout,
        n_sessions=t_len,
        n_panel_assets=n_panel,
        n_v2_features=ENRICHED_V2_FULL_DIM,
        feature_names=list(ENRICHED_V2_FULL_NAMES),
        strictly_pre_2024=bool(max_year < int(sealed_test_start_year)),
        sha256_contract=sha256_contract,
    )
    loaded = ZeroCopySessionStore.load(out_path, mmap_mode="r", modality_mask_layout="model")
    return loaded, report


# ---------------------------------------------------------------------------
# Multi-Decade Empirical Factor Quality, Stationarity, PIT & Orthogonality Audit
# ---------------------------------------------------------------------------


def assert_pit_fundamental_lag(
    session_days: np.ndarray | Sequence[int],
    fundamental_filing_days: np.ndarray,
    *,
    fundamental_mask: np.ndarray | None = None,
    min_lag_days: int = 1,
) -> dict[str, Any]:
    """Enforce strict point-in-time (PIT) fundamental lag: `filing_day + min_lag <= session_day`.

    Rejects same-day (`lag < 1`) or future-filing (`filing_day > session_day`) lookahead
    on any observed fundamental cell (`ml4t-point-in-time`).
    """
    lag_req = max(1, int(min_lag_days))
    s_days = np.asarray(session_days, dtype=np.int64)
    f_days = np.asarray(fundamental_filing_days, dtype=np.int64)
    if s_days.ndim != 1:
        raise ValueError(f"session_days must be 1-D [T]; got shape {s_days.shape}")
    if f_days.shape[0] != s_days.shape[0]:
        raise ValueError(
            f"PIT shape mismatch: filing_days.shape[0]={f_days.shape[0]} != T={s_days.shape[0]}"
        )
    s_bcast = s_days.reshape((-1,) + (1,) * (f_days.ndim - 1))
    if fundamental_mask is not None:
        active = np.asarray(fundamental_mask, dtype=bool)
        if active.shape != f_days.shape:
            raise ValueError(
                f"fundamental_mask shape {active.shape} != filing_days shape {f_days.shape}"
            )
    else:
        active = f_days > 0

    lag_arr = s_bcast - f_days
    violations = active & (lag_arr < lag_req)
    n_viol = int(violations.sum())
    n_active = int(active.sum())
    min_obs_lag = int(lag_arr[active].min()) if n_active > 0 else lag_req
    if n_viol > 0:
        raise ValueError(
            f"PIT VIOLATION: {n_viol}/{n_active} active fundamental cells violate "
            f"filing_available_at + {lag_req}d <= session_date (min_lag_days={min_obs_lag})"
        )
    return dict(
        pit_lag_passed=True,
        min_required_lag_days=lag_req,
        min_observed_lag_days=min_obs_lag,
        n_active_cells=n_active,
        n_violations=0,
    )


def _causal_stationarity_stats(series_1d: torch.Tensor | np.ndarray) -> dict[str, float | bool]:
    """Compute zero-sync pure-PyTorch ADF(1) t-stat & KPSS level statistic on a 1-D series."""
    raw = (
        series_1d.detach().to(dtype=torch.float64)
        if isinstance(series_1d, torch.Tensor)
        else torch.as_tensor(np.asarray(series_1d, dtype=np.float64), dtype=torch.float64)
    )
    x = raw[torch.isfinite(raw)]
    t_len = int(x.numel())
    if t_len < 20:
        return dict(
            adf_t_stat=-10.0,
            kpss_stat=0.0,
            half_split_mean_shift_z=0.0,
            adf_stationary=True,
            kpss_stationary=True,
            stationary_passed=True,
        )
    std_all = float(x.std(unbiased=False))
    # Cross-sectionally centered/normalized series with ~0 fluctuation is trivially level-stationary
    if std_all < 1e-4:
        return dict(
            adf_t_stat=-10.0,
            kpss_stat=0.0,
            half_split_mean_shift_z=0.0,
            adf_stationary=True,
            kpss_stationary=True,
            stationary_passed=True,
        )

    # 1. Augmented Dickey-Fuller (lag 1): dx_t = c + gamma * x_{t-1} + phi * dx_{t-1} + eps_t
    dx = x[1:] - x[:-1]
    y_reg = dx[1:]
    x_lag = x[1:-1]
    dx_lag = dx[:-1]
    design = torch.stack((torch.ones_like(x_lag), x_lag, dx_lag), dim=-1)
    n_reg = int(y_reg.numel())
    xtx = design.T @ design
    eye3 = torch.eye(3, device=xtx.device, dtype=xtx.dtype)
    xtx_inv, _ = torch.linalg.solve_ex(xtx + 1e-10 * eye3, eye3, check_errors=False)
    xtx_inv = torch.where(torch.isfinite(xtx_inv), xtx_inv, torch.zeros_like(xtx_inv))
    beta = xtx_inv @ (design.T @ y_reg)
    resid = y_reg - design @ beta
    dof = max(1, n_reg - 3)
    sigma2 = float((resid * resid).sum()) / float(dof)
    se_gamma = math.sqrt(max(sigma2 * float(xtx_inv[1, 1]), 1e-24))
    adf_t = float(beta[1]) / se_gamma

    # 2. KPSS level stationarity with Newey-West Bartlett long-run variance
    e = x - x.mean()
    s_cum = torch.cumsum(e, dim=0)
    n_lags = max(1, min(int(round(4.0 * ((t_len / 100.0) ** 0.25))), t_len // 4))
    lrv = float((e * e).sum()) / float(t_len)
    for lag in range(1, n_lags + 1):
        w_b = 1.0 - float(lag) / float(n_lags + 1)
        cov_l = float((e[lag:] * e[:-lag]).sum()) / float(t_len)
        lrv += 2.0 * w_b * cov_l
    lrv = max(lrv, 1e-18)
    kpss_stat = float((s_cum * s_cum).sum()) / (float(t_len * t_len) * lrv)

    mid = t_len // 2
    shift_z = abs(float(x[mid:].mean()) - float(x[:mid].mean())) / max(std_all, 1e-12)
    adf_ok = bool(adf_t < -2.86)
    kpss_ok = bool(kpss_stat < 0.463)
    return dict(
        adf_t_stat=round(float(adf_t), 3),
        kpss_stat=round(float(kpss_stat), 4),
        half_split_mean_shift_z=round(float(shift_z), 4),
        adf_stationary=adf_ok,
        kpss_stationary=kpss_ok,
        stationary_passed=bool(adf_ok and kpss_ok),
    )


def audit_enrichment_v2_multidecade(
    features: torch.Tensor | np.ndarray,
    targets: torch.Tensor | np.ndarray,
    *,
    years: np.ndarray | Sequence[int],
    decade_slices: Sequence[tuple[str, int, int]],
    market: Literal["US", "CN"],
    d2_baseline_features: torch.Tensor | np.ndarray | None = None,
    d2_feature_names: Sequence[str] | None = None,
    feature_names: Sequence[str] = ENRICHED_V2_FULL_NAMES,
    decay_horizons: Sequence[int] = (1, 5, 10, 21),
    warmup_sessions: int = 70,
    leakage_ic_threshold: float = 0.10,
    collinearity_threshold: float = 0.85,
    session_days: np.ndarray | Sequence[int] | None = None,
    fundamental_filing_days: np.ndarray | None = None,
    fundamental_mask: np.ndarray | None = None,
    min_pit_lag_days: int = 1,
) -> dict[str, Any]:
    """Audit multi-decade Rank-IC, t_NW, sign consistency, IC decay, stationarity, PIT & r."""
    if str(market) not in VALID_MARKETS:
        raise ValueError(f"FM-8 violation: invalid market {market!r}; expected {VALID_MARKETS}")

    pit_audit: dict[str, Any] | None = None
    if session_days is not None and fundamental_filing_days is not None:
        pit_audit = assert_pit_fundamental_lag(
            session_days,
            fundamental_filing_days,
            fundamental_mask=fundamental_mask,
            min_lag_days=min_pit_lag_days,
        )

    f_t = (
        features.detach().to(dtype=torch.float32)
        if isinstance(features, torch.Tensor)
        else torch.as_tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32)
    )
    y_t = (
        targets.detach().to(device=f_t.device, dtype=torch.float32)
        if isinstance(targets, torch.Tensor)
        else torch.as_tensor(np.asarray(targets, dtype=np.float32), dtype=torch.float32).to(
            device=f_t.device
        )
    )
    t_len, _n_a, n_f = int(f_t.shape[0]), int(f_t.shape[1]), int(f_t.shape[2])
    names = tuple(feature_names)
    if len(names) != n_f:
        raise ValueError(f"len(feature_names)={len(names)} != F={n_f}")

    yr_arr = np.asarray(years, dtype=np.int64)
    if yr_arr.shape[0] != t_len:
        raise ValueError(f"len(years)={yr_arr.shape[0]} != T={t_len}")
    if yr_arr.size > 0 and int(np.max(yr_arr)) >= 2024:
        raise ValueError(f"SEAL VIOLATION: years contains >= 2024 (max={int(np.max(yr_arr))})")

    nan_cnt = int((~torch.isfinite(f_t)).sum())
    ic_tf = _cross_sectional_rank_ic_series(f_t, y_t)  # [T, F]

    # IC Decay across forward target shifts h in decay_horizons (h=1 is base aligned target)
    decay_ic: dict[int, torch.Tensor] = {}
    for h in decay_horizons:
        h_int = max(1, int(h))
        if h_int == 1:
            decay_ic[h_int] = ic_tf
        elif t_len > h_int + warmup_sessions:
            decay_ic[h_int] = _cross_sectional_rank_ic_series(f_t[: -(h_int - 1)], y_t[h_int - 1 :])
        else:
            decay_ic[h_int] = torch.full(
                (0, n_f), float("nan"), dtype=torch.float32, device=f_t.device
            )

    # Pooled orthogonality: internal pairwise |r| & vs D2 baseline (stride-4 for fast full-history)
    w0 = min(int(warmup_sessions), max(t_len - 1, 0))
    a_s = f_t[w0::4].reshape(-1, n_f).to(torch.float64)
    da = a_s - a_s.mean(dim=0, keepdim=True)
    va = (da * da).sum(dim=0).clamp_min(0.0)
    s_denom = torch.sqrt((va[:, None] * va[None, :]).clamp_min(0.0))
    self_corr = torch.where(s_denom > 1e-12, (da.T @ da) / s_denom.clamp_min(1e-12), 0.0).clamp(
        -1.0, 1.0
    )
    eye_mask = torch.eye(n_f, dtype=torch.bool, device=f_t.device)
    self_off = torch.where(eye_mask, torch.zeros_like(self_corr), self_corr.abs())

    corr_d2: torch.Tensor | None = None
    d2_names_t: tuple[str, ...] = tuple(d2_feature_names or ())
    if d2_baseline_features is not None:
        d2_t = (
            d2_baseline_features.detach().to(device=f_t.device, dtype=torch.float64)
            if isinstance(d2_baseline_features, torch.Tensor)
            else torch.as_tensor(
                np.asarray(d2_baseline_features, dtype=np.float32), dtype=torch.float64
            ).to(device=f_t.device)
        )
        b_s = d2_t[w0::4].reshape(-1, int(d2_t.shape[-1]))
        db = b_s - b_s.mean(dim=0, keepdim=True)
        vb = (db * db).sum(dim=0).clamp_min(0.0)
        c_denom = torch.sqrt((va[:, None] * vb[None, :]).clamp_min(0.0))
        corr_d2 = torch.where(c_denom > 1e-12, (da.T @ db) / c_denom.clamp_min(1e-12), 0.0).clamp(
            -1.0, 1.0
        )
        if not d2_names_t:
            d2_names_t = tuple(f"d2_{k}" for k in range(int(d2_t.shape[-1])))

    per_feature: list[dict[str, Any]] = []
    max_abs_ic = 0.0
    max_d2_corr = 0.0
    max_self_corr = 0.0
    n_stationary = 0
    yr_t = torch.as_tensor(yr_arr, dtype=torch.int64, device=f_t.device)
    xsec_means_t = f_t[w0:].mean(dim=1)  # [T-w0, F] pure torch, zero host-sync

    for i, nm in enumerate(names):
        col = ic_tf[w0:, i]
        ok = torch.isfinite(col)
        fic = float(col[ok].mean()) if bool(ok.any()) else 0.0
        tnw = float(_newey_west_tstat_tensor(col, max_lag=5))
        max_abs_ic = max(max_abs_ic, abs(fic))
        stat_d = _causal_stationarity_stats(xsec_means_t[:, i])
        if bool(stat_d["stationary_passed"]):
            n_stationary += 1

        sl_dict: dict[str, dict[str, float | int]] = {}
        sgn = 1.0 if fic >= 0.0 else -1.0
        n_active = 0
        n_same = 0
        for sl_lbl, y0, y1 in decade_slices:
            sm = (yr_t >= int(y0)) & (yr_t <= int(y1)) & torch.isfinite(ic_tf[:, i])
            if w0 > 0:
                sm[:w0] = False
            cnt_sl = int(sm.sum())
            val_sl = float(ic_tf[:, i][sm].mean()) if cnt_sl > 0 else 0.0
            sl_dict[str(sl_lbl)] = dict(rank_ic=round(val_sl, 5), n_sessions=cnt_sl)
            if cnt_sl >= 20:
                n_active += 1
                if (val_sl * sgn) > 0.0:
                    n_same += 1

        decay_map: dict[str, float] = {}
        for h in decay_horizons:
            h_int = max(1, int(h))
            dc = decay_ic[h_int]
            if dc.shape[0] > w0:
                d_col = dc[w0:, i]
                d_ok = torch.isfinite(d_col)
                decay_map[f"h{h_int}"] = round(
                    float(d_col[d_ok].mean()) if bool(d_ok.any()) else 0.0, 5
                )
            else:
                decay_map[f"h{h_int}"] = 0.0

        j_self = int(self_off[i].argmax())
        mr_self = float(self_off[i, j_self])
        max_self_corr = max(max_self_corr, mr_self)

        rec: dict[str, Any] = dict(
            name=nm,
            full_rank_ic=round(fic, 5),
            t_nw=round(tnw, 2),
            sign_consistent_decades=n_same,
            active_decades=n_active,
            decade_slices=sl_dict,
            ic_decay=decay_map,
            stationarity=stat_d,
            max_abs_self_corr=round(mr_self, 4),
            most_collinear_self=names[j_self],
        )
        if corr_d2 is not None:
            j_d2 = int(corr_d2[i].abs().argmax())
            mr_d2 = float(corr_d2[i, j_d2].abs())
            max_d2_corr = max(max_d2_corr, mr_d2)
            rec["max_abs_d2_corr"] = round(mr_d2, 4)
            rec["most_collinear_d2"] = d2_names_t[j_d2]
        per_feature.append(rec)

    frac_stat = float(n_stationary) / float(max(n_f, 1))
    return dict(
        market=market,
        n_sessions=t_len,
        n_features=n_f,
        nan_count=nan_cnt,
        max_abs_rank_ic=round(max_abs_ic, 5),
        leakage_screen_passed=bool(max_abs_ic < float(leakage_ic_threshold) and nan_cnt == 0),
        max_abs_self_corr=round(max_self_corr, 4),
        max_abs_d2_corr=round(max_d2_corr, 4) if corr_d2 is not None else None,
        orthogonality_passed=bool(
            max_self_corr < float(collinearity_threshold)
            and (corr_d2 is None or max_d2_corr < float(collinearity_threshold))
        ),
        stationarity_summary=dict(
            n_stationary=n_stationary,
            n_features=n_f,
            frac_stationary=round(frac_stat, 4),
            stationarity_passed=bool(frac_stat >= 0.85),
        ),
        pit_fundamental_lag_audit=pit_audit,
        per_feature=per_feature,
    )
