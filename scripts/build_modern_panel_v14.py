#!/usr/bin/env python3
"""Complete Zero-Gap, Zero-Defect Modern Panel Builder (Dataset V14).

Closes Defects #1, #2, #3 and survivorship bias at panel construction time:
  - Strict causal `active_mask = traded_mask` (NEVER intersects future `isfinite(target_y)`!).
  - Separate `target_valid_mask = traded_mask & isfinite(target_y) & (~quarantine_mask)`.
  - True unfloored causal 21d median `adv_usd` + 5 causal microcap/investability arrays
    (`price_raw`, `vol_raw`, `dollar_vol_raw`, `is_investable_liq`, `is_microcap_spike_flag`).
  - Zero dead columns in `fund_compact` (CN 19/19 populated via BaoStock PIT daily multiples;
    US col 5 populated via strictly causal trailing 12m dividend yield) and `noise_purity_16`
    (US col 7 populated via `np_us_luld_gap_shock_noise_21d`).
  - Full survivorship-free universe integration (`us_delisted` WIKI+Dolt+Boris with TRAP #3 guards
    and `corr >= 0.995` gate; CN BaoStock `5,333` incl. `2019-04-26..30` with `corr >= 0.999`).
  - Strict `< 2024-01-01` (`day_int < 19723`) seal and bounded-RAM `.npy` memmap output.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mars_titan.data.crypto_context_v13 import (  # noqa: E402
    PRE_2024_EPOCH_DAY,
    assert_pre2024_days,
    refuse_sealed_path,
)
from mars_titan.data.dataset_enrichment_sota import (  # noqa: E402
    ENCODED_TO_MODEL_MODALITY_INDEX,
    _causal_embedding_drift,
    enrich_full_dataset_sota_torch,
)
from mars_titan.data.dataset_enrichment_v2_full import (  # noqa: E402
    enrich_v2_full_torch,
)
from mars_titan.data.market_indices_macro_sota import (  # noqa: E402
    compute_market_indices_and_macro_sota_torch,
    select_keep_asset_index_macro_features,
)
from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features  # noqa: E402
from mars_titan.data.noise_purity_features_sota import (  # noqa: E402
    NOISE_PURITY_NAMES,
    NOISE_PURITY_NAMES_V14_US,
    StreamingNoisePurityMaterializer,
    compute_noise_purity_features_torch,
)
from mars_titan.data.us_delisted_parity_v14 import (  # noqa: E402
    PRE_2024_DATE_LIMIT,
    compute_causal_microcap_flags,
    compute_causal_residual_targets_v14,
    load_baostock_cn_panel,
    load_baostock_trade_dates,
    load_dolt_corporate_actions,
    normalize_cn_ticker,
    stitch_us_delisted_panel,
    verify_return_parity_gate,
)

PANEL_V14_SCHEMA: str = "multiyear_panel_v14_complete"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)

CN_PIT_FUND19_NAMES: tuple[str, ...] = (
    "cn_pit_ep_ttm",
    "cn_pit_bp_mrq",
    "cn_pit_sp_ttm",
    "cn_pit_cfp_ttm",
    "cn_pit_log_turn",
    "cn_pit_is_st",
    "cn_pit_roe_proxy",
    "cn_pit_net_margin_proxy",
    "cn_pit_asset_turn_proxy",
    "cn_pit_cfo_to_earnings",
    "cn_pit_ep_cs_z",
    "cn_pit_bp_cs_z",
    "cn_pit_sp_cs_z",
    "cn_pit_cfp_cs_z",
    "cn_pit_turn_cs_z",
    "cn_pit_ep_chg_63d",
    "cn_pit_bp_chg_63d",
    "cn_pit_sp_chg_63d",
    "cn_pit_turn_z_63d",
)


def _iso_to_epoch(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _cs_zscore(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Strictly causal session-t cross-sectional z-score clipped to [-5, 5]."""
    x = np.where(mask, arr, 0.0).astype(np.float64)
    cnt = mask.sum(axis=1, keepdims=True).astype(np.float64)
    mu = np.where(cnt >= 2.0, x.sum(axis=1, keepdims=True) / np.maximum(cnt, 1.0), 0.0)
    dx = np.where(mask, x - mu, 0.0)
    var = np.where(
        cnt >= 2.0, (dx * dx).sum(axis=1, keepdims=True) / np.maximum(cnt - 1.0, 1.0), 1.0
    )
    sd = np.sqrt(np.maximum(var, 1e-8))
    z = np.where(mask & (cnt >= 2.0), np.clip(dx / sd, -5.0, 5.0), 0.0)
    return z.astype(np.float32)


def build_cn_pit_fund19(
    baostock_pit6: np.ndarray,
    traded_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 19 strictly PIT CN fundamental channels from BaoStock `[pe,pb,ps,pcf,turn,isST]`."""
    pit = np.asarray(baostock_pit6, dtype=np.float64)
    tr = np.asarray(traded_mask, dtype=bool)
    t_len, n_a, _ = pit.shape
    pe, pb, ps, pcf, turn, is_st = (pit[:, :, k] for k in range(6))

    def _inv_yield(mult: np.ndarray, lim: float) -> tuple[np.ndarray, np.ndarray]:
        ok = tr & np.isfinite(mult) & (np.abs(mult) > 1e-3)
        y = np.where(ok, np.clip(1.0 / np.where(ok, mult, 1.0), -lim, lim), 0.0)
        return y, ok

    ep, ok_ep = _inv_yield(pe, 1.0)
    bp, ok_bp = _inv_yield(pb, 5.0)
    sp, ok_sp = _inv_yield(ps, 10.0)
    cfp, ok_cfp = _inv_yield(pcf, 2.0)

    ok_turn = tr & np.isfinite(turn) & (turn >= 0.0)
    log_turn = np.where(ok_turn, np.log1p(np.clip(turn, 0.0, 100.0)), 0.0)
    ok_st = tr & np.isfinite(is_st)
    st_f = np.where(ok_st, np.clip(is_st, 0.0, 1.0), 0.0)

    # Derived PIT profitability & cash-flow ratios (strictly from day-t PIT multiples)
    ok_roe = ok_ep & ok_bp & (bp > 1e-3)
    roe_proxy = np.where(ok_roe, np.clip(ep / np.where(ok_roe, bp, 1.0), -2.0, 2.0), 0.0)
    ok_mgn = ok_ep & ok_sp & (sp > 1e-3)
    mgn_proxy = np.where(ok_mgn, np.clip(ep / np.where(ok_mgn, sp, 1.0), -2.0, 2.0), 0.0)
    ok_at = ok_sp & ok_bp & (bp > 1e-3)
    at_proxy = np.where(ok_at, np.clip(sp / np.where(ok_at, bp, 1.0), 0.0, 10.0), 0.0)
    ok_cfo = ok_cfp & ok_ep & (np.abs(ep) > 1e-3)
    cfo_ratio = np.where(ok_cfo, np.clip(cfp / np.where(ok_cfo, ep, 1.0), -5.0, 5.0), 0.0)

    # Causal 63-session changes (strictly <= t)
    def _chg63(arr: np.ndarray, ok: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr)
        if t_len > 63:
            both = ok[63:] & ok[:-63]
            out[63:] = np.where(both, np.clip(arr[63:] - arr[:-63], -5.0, 5.0), 0.0)
        return out

    # Causal 63-session rolling z-score of log_turn
    cs1 = np.cumsum(np.where(ok_turn, log_turn, 0.0), axis=0)
    cs2 = np.cumsum(np.where(ok_turn, log_turn * log_turn, 0.0), axis=0)
    csc = np.cumsum(ok_turn.astype(np.float64), axis=0)
    s1, s2, sc = cs1.copy(), cs2.copy(), csc.copy()
    if t_len > 63:
        s1[63:] -= cs1[:-63]
        s2[63:] -= cs2[:-63]
        sc[63:] -= csc[:-63]
    mu_t = s1 / np.maximum(sc, 1.0)
    var_t = np.maximum(s2 / np.maximum(sc, 1.0) - mu_t * mu_t, 1e-6)
    turn_z63 = np.where(
        ok_turn & (sc >= 10.0), np.clip((log_turn - mu_t) / np.sqrt(var_t), -5.0, 5.0), 0.0
    )

    f19 = np.zeros((t_len, n_a, 19), dtype=np.float32)
    f19[:, :, 0] = ep.astype(np.float32)
    f19[:, :, 1] = bp.astype(np.float32)
    f19[:, :, 2] = sp.astype(np.float32)
    f19[:, :, 3] = cfp.astype(np.float32)
    f19[:, :, 4] = log_turn.astype(np.float32)
    f19[:, :, 5] = st_f.astype(np.float32)
    f19[:, :, 6] = roe_proxy.astype(np.float32)
    f19[:, :, 7] = mgn_proxy.astype(np.float32)
    f19[:, :, 8] = at_proxy.astype(np.float32)
    f19[:, :, 9] = cfo_ratio.astype(np.float32)
    f19[:, :, 10] = _cs_zscore(ep, ok_ep)
    f19[:, :, 11] = _cs_zscore(bp, ok_bp)
    f19[:, :, 12] = _cs_zscore(sp, ok_sp)
    f19[:, :, 13] = _cs_zscore(cfp, ok_cfp)
    f19[:, :, 14] = _cs_zscore(log_turn, ok_turn)
    f19[:, :, 15] = _chg63(ep, ok_ep).astype(np.float32)
    f19[:, :, 16] = _chg63(bp, ok_bp).astype(np.float32)
    f19[:, :, 17] = _chg63(sp, ok_sp).astype(np.float32)
    f19[:, :, 18] = turn_z63.astype(np.float32)

    fund_obs = ok_ep | ok_bp | ok_sp | ok_cfp | ok_turn
    return np.nan_to_num(f19, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), fund_obs


def extract_cn_pit_carry_and_roe(
    baostock_pit6: np.ndarray,
    traded_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract strictly PIT CN valuation yields & ROE from BaoStock `[pe,pb,ps,pcf,turn,isST]`.

    Unobserved cells or zero-sentinel BaoStock multiples (`|mult| <= 1e-3`) are emitted as
    exact `NaN` (NEVER synthetic price proxies) so downstream `ta_stat_factor_v14` masks them
    cleanly to `0.0` with `mask == 0`.
    """
    pit = np.asarray(baostock_pit6, dtype=np.float64)
    tr = np.asarray(traded_mask, dtype=bool)
    pe, pb, ps, pcf = pit[:, :, 0], pit[:, :, 1], pit[:, :, 2], pit[:, :, 3]

    def _inv_nan(
        mult: np.ndarray, lo: float, hi: float, *, pos_only: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        ok = tr & np.isfinite(mult) & (mult > 1e-3 if pos_only else (np.abs(mult) > 1e-3))
        val = np.where(ok, np.clip(1.0 / np.where(ok, mult, 1.0), lo, hi), np.nan)
        return val, ok

    ep, ok_ep = _inv_nan(pe, -2.0, 2.0)
    bp, ok_bp = _inv_nan(pb, -2.0, 10.0)
    sp, ok_sp = _inv_nan(ps, 0.0, 20.0, pos_only=True)
    cfp, ok_cfp = _inv_nan(pcf, -2.0, 2.0)

    ok_roe = ok_ep & ok_bp & (bp > 1e-3)
    roe = np.where(
        ok_roe,
        np.clip(
            np.where(ok_roe, ep, 0.0) / np.where(ok_roe, bp, 1.0),
            -2.0,
            2.0,
        ),
        np.nan,
    )
    del ok_sp, ok_cfp
    return {
        "pit_earnings_yield_ep": ep.astype(np.float32),
        "pit_book_to_market_bp": bp.astype(np.float32),
        "pit_sales_to_price_sp": sp.astype(np.float32),
        "pit_cashflow_yield_cfp": cfp.astype(np.float32),
        "pit_roe": roe.astype(np.float32),
    }


def compute_causal_trailing_div_yield(
    div_cash: np.ndarray,
    price_raw: np.ndarray,
    traded_mask: np.ndarray,
    *,
    window_sessions: int = 252,
) -> np.ndarray:
    """Strictly causal trailing 12m dividend yield (`sum_{t-251..t} div / price_raw[t]`)."""
    div = np.nan_to_num(np.asarray(div_cash, dtype=np.float64), nan=0.0)
    div = np.maximum(div, 0.0)
    px = np.asarray(price_raw, dtype=np.float64)
    tr = np.asarray(traded_mask, dtype=bool)
    cs = np.cumsum(div, axis=0)
    roll = cs.copy()
    if div.shape[0] > window_sessions:
        roll[window_sessions:] = cs[window_sessions:] - cs[:-window_sessions]
    ok = tr & np.isfinite(px) & (px > 1e-4)
    yld = np.where(ok, np.clip(roll / np.where(ok, px, 1.0), 0.0, 0.50), 0.0)
    return yld.astype(np.float32)


def build_modern_panel_v14_from_arrays(
    *,
    market: Literal["US", "CN"],
    out_dir: Path | str,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    vol_adj: np.ndarray,
    price_raw: np.ndarray,
    vol_raw: np.ndarray,
    dollar_vol_override: np.ndarray | None = None,
    target_y: np.ndarray | None = None,
    quarantine_mask: np.ndarray | None = None,
    dlret_valid_mask: np.ndarray | None = None,
    dlret_returns: np.ndarray | None = None,
    fund_78: np.ndarray | None = None,
    fund_mask: np.ndarray | None = None,
    baostock_pit6: np.ndarray | None = None,
    div_cash: np.ndarray | None = None,
    macro_420: np.ndarray | None = None,
    macro_mask: np.ndarray | None = None,
    news_sig: np.ndarray | None = None,
    news_cnt: np.ndarray | None = None,
    news_mask: np.ndarray | None = None,
    news_compact: np.ndarray | None = None,
    chart_dr: np.ndarray | None = None,
    chart_mask: np.ndarray | None = None,
    charts_compact: np.ndarray | None = None,
    device: str = "cpu",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and persist a complete V14 memmap panel from aligned strictly pre-2024 arrays."""
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    out_p = refuse_sealed_path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    dates = [str(d)[:10] for d in session_dates]
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    if epochs.size == 0 or (epochs.size > 1 and bool(np.any(epochs[1:] <= epochs[:-1]))):
        raise ValueError("session_dates must be non-empty and strictly increasing")
    assert_pre2024_days(epochs, f"modern panel v14 {mkt}")
    t_len, n_a = len(dates), len(tickers)

    o_adj = np.asarray(open_adj, dtype=np.float32)
    h_adj = np.asarray(high_adj, dtype=np.float32)
    l_adj = np.asarray(low_adj, dtype=np.float32)
    c_adj = np.asarray(close_adj, dtype=np.float32)
    v_adj = np.nan_to_num(
        np.asarray(vol_adj, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    p_raw = np.asarray(price_raw, dtype=np.float32)
    # 8A-P0-2: Preserve ±inf in v_raw_in BEFORE compute_causal_microcap_flags so +inf volume
    # is NEVER clamped to FLT_MAX (~3.4e38) by np.nan_to_num and misclassified as traded!
    v_raw_in = np.asarray(vol_raw, dtype=np.float32)
    for arr in (o_adj, h_adj, l_adj, c_adj, v_adj, p_raw, v_raw_in):
        if arr.shape != (t_len, n_a):
            raise ValueError(f"array shape {arr.shape} != {(t_len, n_a)}")

    # 1. Strictly causal microcap & investability flags (active_mask = traded_mask!)
    flags = compute_causal_microcap_flags(
        p_raw,
        v_raw_in,
        c_adj,
        market=mkt,
        dollar_vol_override=dollar_vol_override,
    )
    traded_mask = flags["traded_mask"]
    v_raw = np.where(traded_mask, v_raw_in, 0.0).astype(np.float32)
    active_mask = traded_mask.copy()  # Defect #1 FIX: strictly causal!

    # 2. Causal OLS residual targets (preserving baseline targets where supplied, computing for new)
    # P0-3: Validate BOTH decision-day tradability (`traded_mask[t]`) AND exit-day tradability
    # (`traded_mask[t+1]`, or finite evidenced `dlret` on exit day `t+1`; never last day `T-1`!)
    if dlret_valid_mask is not None and dlret_returns is None:
        raise ValueError("dlret_valid_mask requires finite evidenced dlret_returns")
    exit_tradable = np.zeros((t_len, n_a), dtype=bool)
    # 8A-P1-7: Persist decision-session-aligned observed DLRET evidence (`has_observed_dlret[t]`
    # == True iff `dlret_valid_mask[t+1]` carries finite valid `dlret_returns[t+1] >= -1.0`)!
    has_observed_dlret = np.zeros((t_len, n_a), dtype=bool)
    if t_len > 1:
        exit_tradable[:-1] = traded_mask[1:]
        if dlret_valid_mask is not None and dlret_returns is not None:
            dl_m = np.asarray(dlret_valid_mask, dtype=bool)
            dl_r = np.asarray(dlret_returns, dtype=np.float64)
            if dl_m.shape != (t_len, n_a) or dl_r.shape != (t_len, n_a):
                raise ValueError(
                    f"dlret_valid_mask/dlret_returns shape must match {(t_len, n_a)}"
                )
            dl_good = dl_m[1:] & np.isfinite(dl_r[1:]) & (dl_r[1:] >= -1.0)
            has_observed_dlret[:-1] = dl_good
            # 6A-P0-2: Flagged delisting with NaN/inf/<-1 DLRET MUST invalidate exit_tradable
            # even when both dates traded and caller supplied target_y!
            dl_corrupt = dl_m[1:] & (~dl_good)
            exit_tradable[:-1] = (exit_tradable[:-1] | dl_good) & (~dl_corrupt)

    if target_y is None:
        tgt_res = compute_causal_residual_targets_v14(
            o_adj,
            c_adj,
            quarantine_mask=quarantine_mask,
            traded_mask=traded_mask,
            volume=v_raw,
            dlret_valid_mask=dlret_valid_mask,
            dlret_returns=dlret_returns,
            device=device,
        )
        tgt_y = tgt_res["target_y"]
    else:
        tgt_y = np.asarray(target_y, dtype=np.float32).copy()
        invalid_cell = ~(traded_mask & exit_tradable)
        if quarantine_mask is not None:
            invalid_cell |= np.asarray(quarantine_mask, dtype=bool)
        tgt_y[invalid_cell] = np.nan
    target_valid_mask = traded_mask & exit_tradable & np.isfinite(tgt_y)
    if quarantine_mask is not None:
        target_valid_mask &= ~np.asarray(quarantine_mask, dtype=bool)

    # 3. Fundamentals (19/19 live in BOTH US & CN!) — bounded-RAM slab-friendly helper!
    f_mask = (
        np.asarray(fund_mask, dtype=bool).copy()
        if fund_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )
    cn_f19: np.ndarray | None = None
    cn_fobs: np.ndarray | None = None
    div_y: np.ndarray | None = None
    if mkt == "CN" and baostock_pit6 is not None:
        cn_f19, cn_fobs = build_cn_pit_fund19(baostock_pit6, traded_mask)
        f_mask |= cn_fobs
    elif mkt == "US" and div_cash is not None:
        div_y = compute_causal_trailing_div_yield(div_cash, p_raw, traded_mask)
        f_mask |= div_y > 0.0

    def _build_f78_slab(s0: int, s1: int) -> np.ndarray:
        slab = np.zeros((s1 - s0, n_a, 78), dtype=np.float32)
        if fund_78 is not None:
            n_src = min(int(fund_78.shape[1]), n_a)
            slab[:, :n_src, :] = np.asarray(fund_78[s0:s1, :n_src, :], dtype=np.float32)
        if cn_f19 is not None and cn_fobs is not None:
            obs_sl = cn_fobs[s0:s1]
            slab[:, :, :19] = np.where(obs_sl[:, :, None], cn_f19[s0:s1], slab[:, :, :19])
        elif div_y is not None:
            col5_dead = np.abs(np.nan_to_num(slab[:, :, 5], nan=0.0)) < 1e-12
            slab[:, :, 5] = np.where(col5_dead, div_y[s0:s1], slab[:, :, 5])
        return slab

    m420 = (
        np.asarray(macro_420, dtype=np.float32)
        if macro_420 is not None
        else np.full((t_len, 420), np.nan, dtype=np.float32)
    )
    m_mask = (
        np.asarray(macro_mask, dtype=bool)
        if macro_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )
    n_sig = (
        np.asarray(news_sig, dtype=np.float32)
        if news_sig is not None
        else np.zeros((t_len, n_a), dtype=np.float32)
    )
    n_cnt = (
        np.asarray(news_cnt, dtype=np.float32)
        if news_cnt is not None
        else np.zeros((t_len, n_a), dtype=np.float32)
    )
    n_mask = (
        np.asarray(news_mask, dtype=bool)
        if news_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )
    c_dr = (
        np.asarray(chart_dr, dtype=np.float32)
        if chart_dr is not None
        else np.zeros((t_len, n_a), dtype=np.float32)
    )
    c_mask = (
        np.asarray(chart_mask, dtype=bool)
        if chart_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )

    # Stream fund_compact, news_compact, charts_compact directly to disk memmaps (0 GiB pad RAM!)
    fc_mm = np.lib.format.open_memmap(
        out_p / "fund_compact.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 19)
    )
    nc_mm = np.lib.format.open_memmap(
        out_p / "news_compact.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 8)
    )
    cc_mm = np.lib.format.open_memmap(
        out_p / "charts_compact.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 16)
    )
    for t0 in range(0, t_len, 256):
        t1 = min(t0 + 256, t_len)
        f_sl = _build_f78_slab(t0, t1)
        fc_mm[t0:t1] = np.nan_to_num(f_sl[:, :, :19], nan=0.0).astype(np.float16)
        del f_sl
        nc_sl = np.zeros((t1 - t0, n_a, 8), dtype=np.float16)
        if news_compact is not None:
            n_ns = min(int(news_compact.shape[1]), n_a)
            nc_sl[:, :n_ns, :] = np.asarray(news_compact[t0:t1, :n_ns, :], dtype=np.float16)
        nc_mm[t0:t1] = nc_sl
        cc_sl = np.zeros((t1 - t0, n_a, 16), dtype=np.float16)
        if charts_compact is not None:
            n_cs = min(int(charts_compact.shape[1]), n_a)
            cc_sl[:, :n_cs, :] = np.asarray(charts_compact[t0:t1, :n_cs, :], dtype=np.float16)
        cc_mm[t0:t1] = cc_sl
    fc_mm.flush()
    nc_mm.flush()
    cc_mm.flush()
    del fc_mm, nc_mm, cc_mm
    gc.collect()

    # 4. Compute D2 (31 + 18), D3 (33), and Wave-7B Noise Purity (16, US LULD active!) causally
    use_streaming = t_len * n_a > 2_000_000
    dev = torch.device(device)
    d2_mm = np.lib.format.open_memmap(
        out_p / "d2_asset_31.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 31)
    )
    d2_regime_18 = np.zeros((t_len, 18), dtype=np.float32)

    with torch.no_grad():
        if use_streaming:
            t_d2 = time.time()
            d2_slab = 256
            d2_ov = 260
            for t0 in range(0, t_len, d2_slab):
                t1 = min(t0 + d2_slab, t_len)
                s0 = max(0, t0 - d2_ov)
                sl = slice(s0, t1)
                o_t = torch.from_numpy(np.ascontiguousarray(o_adj[sl], dtype=np.float32)).to(dev)
                h_t = torch.from_numpy(np.ascontiguousarray(h_adj[sl], dtype=np.float32)).to(dev)
                l_t = torch.from_numpy(np.ascontiguousarray(l_adj[sl], dtype=np.float32)).to(dev)
                c_t = torch.from_numpy(np.ascontiguousarray(c_adj[sl], dtype=np.float32)).to(dev)
                v_t = torch.from_numpy(np.ascontiguousarray(v_adj[sl], dtype=np.float32)).to(dev)
                f_t = torch.from_numpy(_build_f78_slab(s0, t1)).to(dev)
                fm_t = torch.from_numpy(np.ascontiguousarray(f_mask[sl], dtype=bool)).to(dev)
                ns_t = torch.from_numpy(np.ascontiguousarray(n_sig[sl], dtype=np.float32)).to(dev)
                nm_t = torch.from_numpy(np.ascontiguousarray(n_mask[sl], dtype=bool)).to(dev)
                cd_t = torch.from_numpy(np.ascontiguousarray(c_dr[sl], dtype=np.float32)).to(dev)
                cm_t = torch.from_numpy(np.ascontiguousarray(c_mask[sl], dtype=bool)).to(dev)
                mc_t = torch.from_numpy(np.ascontiguousarray(m420[sl], dtype=np.float32)).to(dev)
                mm_t = torch.from_numpy(np.ascontiguousarray(m_mask[sl], dtype=bool)).to(dev)
                enr_24 = enrich_full_dataset_sota_torch(
                    o_t,
                    h_t,
                    l_t,
                    c_t,
                    v_t,
                    fundamentals=f_t,
                    fundamentals_mask=fm_t,
                    news=ns_t,
                    news_mask=nm_t,
                    charts=cd_t,
                    charts_mask=cm_t,
                    macro=mc_t,
                    macro_mask=mm_t,
                )
                del f_t, fm_t, ns_t, nm_t, cd_t, cm_t
                mims = compute_market_indices_and_macro_sota_torch(
                    o_t,
                    h_t,
                    l_t,
                    c_t,
                    v_t,
                    macro=mc_t,
                    macro_mask=mm_t,
                    macro_layout="encoded_v31_420",
                )
                keep_7 = select_keep_asset_index_macro_features(mims["asset_index_macro_features"])
                kl = slice(t0 - s0, t1 - s0)
                d2_mm[t0:t1] = (
                    torch.cat([enr_24[kl], keep_7[kl]], dim=-1).to(torch.float16).cpu().numpy()
                )
                d2_regime_18[t0:t1] = (
                    mims["market_regime_indices"][kl].to(torch.float32).cpu().numpy()
                )
                del o_t, h_t, l_t, c_t, v_t, mc_t, mm_t, enr_24, mims, keep_7
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"[panel-v14][{mkt}] D2 streamed in {time.time() - t_d2:.1f}s", flush=True)
        else:
            o_t = torch.from_numpy(np.ascontiguousarray(o_adj, dtype=np.float32)).to(dev)
            h_t = torch.from_numpy(np.ascontiguousarray(h_adj, dtype=np.float32)).to(dev)
            l_t = torch.from_numpy(np.ascontiguousarray(l_adj, dtype=np.float32)).to(dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c_adj, dtype=np.float32)).to(dev)
            v_t = torch.from_numpy(np.ascontiguousarray(v_adj, dtype=np.float32)).to(dev)
            f_t = torch.from_numpy(_build_f78_slab(0, t_len)).to(dev)
            fm_t = torch.from_numpy(np.ascontiguousarray(f_mask, dtype=bool)).to(dev)
            ns_t = torch.from_numpy(np.ascontiguousarray(n_sig, dtype=np.float32)).to(dev)
            nm_t = torch.from_numpy(np.ascontiguousarray(n_mask, dtype=bool)).to(dev)
            cd_t = torch.from_numpy(np.ascontiguousarray(c_dr, dtype=np.float32)).to(dev)
            cm_t = torch.from_numpy(np.ascontiguousarray(c_mask, dtype=bool)).to(dev)
            mc_t = torch.from_numpy(np.ascontiguousarray(m420, dtype=np.float32)).to(dev)
            mm_t = torch.from_numpy(np.ascontiguousarray(m_mask, dtype=bool)).to(dev)
            enr_24 = enrich_full_dataset_sota_torch(
                o_t,
                h_t,
                l_t,
                c_t,
                v_t,
                fundamentals=f_t,
                fundamentals_mask=fm_t,
                news=ns_t,
                news_mask=nm_t,
                charts=cd_t,
                charts_mask=cm_t,
                macro=mc_t,
                macro_mask=mm_t,
            )
            del f_t, fm_t, ns_t, nm_t, cd_t, cm_t
            mims = compute_market_indices_and_macro_sota_torch(
                o_t,
                h_t,
                l_t,
                c_t,
                v_t,
                macro=mc_t,
                macro_mask=mm_t,
                macro_layout="encoded_v31_420",
            )
            keep_7 = select_keep_asset_index_macro_features(mims["asset_index_macro_features"])
            d2_mm[:] = torch.cat([enr_24, keep_7], dim=-1).to(torch.float16).cpu().numpy()
            d2_regime_18[:] = mims["market_regime_indices"].to(torch.float32).cpu().numpy()
            del o_t, h_t, l_t, c_t, v_t, mc_t, mm_t, enr_24, mims, keep_7
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        d2_mm.flush()
        gc.collect()

        v2_mm = np.lib.format.open_memmap(
            out_p / "v2_full_33.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 33)
        )
        if use_streaming:
            t_d3 = time.time()
            d3_slab = 256
            d3_ov = 160
            rmt_stride = 5
            for t0 in range(0, t_len, d3_slab):
                t1 = min(t0 + d3_slab, t_len)
                s0 = max(0, t0 - d3_ov)
                if s0 > 0:
                    s0 = (s0 // rmt_stride) * rmt_stride
                sl = slice(s0, t1)
                o_t = torch.from_numpy(np.ascontiguousarray(o_adj[sl], dtype=np.float32)).to(dev)
                h_t = torch.from_numpy(np.ascontiguousarray(h_adj[sl], dtype=np.float32)).to(dev)
                l_t = torch.from_numpy(np.ascontiguousarray(l_adj[sl], dtype=np.float32)).to(dev)
                c_t = torch.from_numpy(np.ascontiguousarray(c_adj[sl], dtype=np.float32)).to(dev)
                v_t = torch.from_numpy(np.ascontiguousarray(v_adj[sl], dtype=np.float32)).to(dev)
                f_t = torch.from_numpy(_build_f78_slab(s0, t1)).to(dev)
                fm_t = torch.from_numpy(np.ascontiguousarray(f_mask[sl], dtype=bool)).to(dev)
                ns_t = torch.from_numpy(np.ascontiguousarray(n_sig[sl], dtype=np.float32)).to(dev)
                nc_t = torch.from_numpy(np.ascontiguousarray(n_cnt[sl], dtype=np.float32)).to(dev)
                nm_t = torch.from_numpy(np.ascontiguousarray(n_mask[sl], dtype=bool)).to(dev)
                cd_t = torch.from_numpy(np.ascontiguousarray(c_dr[sl], dtype=np.float32)).to(dev)
                cm_t = torch.from_numpy(np.ascontiguousarray(c_mask[sl], dtype=bool)).to(dev)
                slab_v2 = enrich_v2_full_torch(
                    o_t,
                    h_t,
                    l_t,
                    c_t,
                    v_t,
                    news=ns_t,
                    news_count=nc_t,
                    news_mask=nm_t,
                    fundamentals=f_t,
                    fundamentals_mask=fm_t,
                    fundamental_layout="encoded_v31_78",
                    charts=cd_t,
                    charts_mask=cm_t,
                    rmt_stride=rmt_stride,
                    global_t_offset=int(s0),
                )
                kl = slice(t0 - s0, t1 - s0)
                v2_mm[t0:t1] = slab_v2[kl].to(torch.float16).cpu().numpy()
                del o_t, h_t, l_t, c_t, v_t, f_t, fm_t, ns_t, nc_t, nm_t, cd_t, cm_t, slab_v2
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            print(f"[panel-v14][{mkt}] D3 streamed in {time.time() - t_d3:.1f}s", flush=True)
        else:
            o_t = torch.from_numpy(np.ascontiguousarray(o_adj, dtype=np.float32)).to(dev)
            h_t = torch.from_numpy(np.ascontiguousarray(h_adj, dtype=np.float32)).to(dev)
            l_t = torch.from_numpy(np.ascontiguousarray(l_adj, dtype=np.float32)).to(dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c_adj, dtype=np.float32)).to(dev)
            v_t = torch.from_numpy(np.ascontiguousarray(v_adj, dtype=np.float32)).to(dev)
            f_t = torch.from_numpy(_build_f78_slab(0, t_len)).to(dev)
            fm_t = torch.from_numpy(np.ascontiguousarray(f_mask, dtype=bool)).to(dev)
            ns_t = torch.from_numpy(np.ascontiguousarray(n_sig, dtype=np.float32)).to(dev)
            nc_t = torch.from_numpy(np.ascontiguousarray(n_cnt, dtype=np.float32)).to(dev)
            nm_t = torch.from_numpy(np.ascontiguousarray(n_mask, dtype=bool)).to(dev)
            cd_t = torch.from_numpy(np.ascontiguousarray(c_dr, dtype=np.float32)).to(dev)
            cm_t = torch.from_numpy(np.ascontiguousarray(c_mask, dtype=bool)).to(dev)
            v2_mm[:] = (
                enrich_v2_full_torch(
                    o_t,
                    h_t,
                    l_t,
                    c_t,
                    v_t,
                    news=ns_t,
                    news_count=nc_t,
                    news_mask=nm_t,
                    fundamentals=f_t,
                    fundamentals_mask=fm_t,
                    fundamental_layout="encoded_v31_78",
                    charts=cd_t,
                    charts_mask=cm_t,
                )
                .to(torch.float16)
                .cpu()
                .numpy()
            )
            del o_t, h_t, l_t, c_t, v_t, f_t, fm_t, ns_t, nc_t, nm_t, cd_t, cm_t
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        v2_mm.flush()
        del v2_mm
        gc.collect()

        us_luld = mkt == "US"
        if use_streaming:
            t_np = time.time()
            mat_np = StreamingNoisePurityMaterializer(
                market=mkt,
                slab_sessions=256,
                overlap_sessions=160,
                max_ram_gb=4.0,
                device=device,
                us_luld_gap_noise=us_luld,
            )
            mat_np.materialize_panel(
                output_dir=out_p,
                session_dates=dates,
                tickers=tickers,
                open_=o_adj,
                high=h_adj,
                low=l_adj,
                close=c_adj,
                volume=v_adj,
                output_dtype=np.float32,
                memmap_filename="noise_purity_16.npy",
                write_manifest=False,
            )
            np_written_streaming = True
            print(f"[panel-v14][{mkt}] NP16 streamed in {time.time() - t_np:.1f}s", flush=True)
        else:
            o_t = torch.from_numpy(np.ascontiguousarray(o_adj, dtype=np.float32)).to(dev)
            h_t = torch.from_numpy(np.ascontiguousarray(h_adj, dtype=np.float32)).to(dev)
            l_t = torch.from_numpy(np.ascontiguousarray(l_adj, dtype=np.float32)).to(dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c_adj, dtype=np.float32)).to(dev)
            v_t = torch.from_numpy(np.ascontiguousarray(v_adj, dtype=np.float32)).to(dev)
            np16 = (
                compute_noise_purity_features_torch(
                    o_t,
                    h_t,
                    l_t,
                    c_t,
                    v_t,
                    market=mkt,
                    us_luld_gap_noise=us_luld,
                )
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            del o_t, h_t, l_t, c_t, v_t
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            np.save(out_p / "noise_purity_16.npy", np16)
            np_written_streaming = False

    # 5. Base prices [T, N, 24] ranked strictly on causal traded_mask + unfloored ADV (streamed!)
    c_safe = np.where(np.isfinite(c_adj) & (c_adj > 1e-6), c_adj, np.nan)
    log_c = np.log(c_safe)
    r1 = np.zeros((t_len, n_a), dtype=np.float32)
    r5 = np.zeros((t_len, n_a), dtype=np.float32)
    r21 = np.zeros((t_len, n_a), dtype=np.float32)
    r63 = np.zeros((t_len, n_a), dtype=np.float32)
    if t_len > 1:
        r1[1:] = np.nan_to_num(np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5), nan=0.0)
    if t_len > 5:
        r5[5:] = np.nan_to_num(np.clip(log_c[5:] - log_c[:-5], -1.0, 1.0), nan=0.0)
    if t_len > 21:
        r21[21:] = np.nan_to_num(np.clip(log_c[21:] - log_c[:-21], -1.0, 1.0), nan=0.0)
    if t_len > 63:
        r63[63:] = np.nan_to_num(np.clip(log_c[63:] - log_c[:-63], -1.5, 1.5), nan=0.0)
    del c_safe, log_c

    dvol_raw = flags["dollar_vol_raw"]
    log_dvol = np.log1p(np.maximum(dvol_raw, 0.0)).astype(np.float32)
    cs_r2 = np.cumsum((r1 * r1).astype(np.float64), axis=0)
    s2_21 = cs_r2.copy()
    if t_len > 21:
        s2_21[21:] = cs_r2[21:] - cs_r2[:-21]
    cnt_21 = np.minimum(np.arange(1, t_len + 1), 21)[:, None].astype(np.float64)
    vol21 = np.sqrt(np.maximum(s2_21 / cnt_21, 1e-8)).astype(np.float32)
    del cs_r2, s2_21
    # Defect #2 FIX: true unfloored causal 21d median ADV (no artificial $50k floor!)
    adv_usd = np.where(traded_mask, np.clip(flags["adv_usd_true"], 1.0, 1e12), 0.0).astype(
        np.float32
    )

    bp_mm = np.lib.format.open_memmap(
        out_p / "base_prices.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 24)
    )
    exp_mm = np.lib.format.open_memmap(
        out_p / "exposures.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 4)
    )
    rmt_mm = np.lib.format.open_memmap(
        out_p / "rmt_loadings.npy", mode="w+", dtype=np.float16, shape=(t_len, n_a, 5)
    )
    with torch.no_grad():
        for t0 in range(0, t_len, 256):
            t1 = min(t0 + 256, t_len)
            b_sl = np.zeros((t1 - t0, n_a, 24), dtype=np.float32)
            b_sl[:, :, 0] = r1[t0:t1]
            b_sl[:, :, 1] = r5[t0:t1]
            b_sl[:, :, 2] = r21[t0:t1]
            b_sl[:, :, 3] = r63[t0:t1]
            b_sl[:, :, 4] = vol21[t0:t1]
            b_sl[:, :, 5] = log_dvol[t0:t1]
            b_sl[:, :, 6:12] = np.asarray(d2_mm[t0:t1, :, :6], dtype=np.float32)
            b_sl[:, :, 12:24] = np.asarray(d2_mm[t0:t1, :, 6:18], dtype=np.float32)
            rk_sl = (
                gaussian_rank_features(
                    torch.from_numpy(b_sl).to(dev),
                    mask=torch.from_numpy(np.ascontiguousarray(traded_mask[t0:t1]))
                    .to(dev)
                    .unsqueeze(-1),
                )
                .to(torch.float16)
                .cpu()
                .numpy()
            )
            bp_mm[t0:t1] = rk_sl
            exp_mm[t0:t1] = rk_sl[:, :, :4]
            rmt_mm[t0:t1] = rk_sl[:, :, :5]
            del b_sl, rk_sl
    bp_mm.flush()
    exp_mm.flush()
    rmt_mm.flush()
    del bp_mm, exp_mm, rmt_mm, d2_mm, r1, r5, r21, r63, log_dvol
    gc.collect()

    mod_mask = np.zeros((t_len, n_a, 5), dtype=np.uint8)
    mod_mask[:, :, 0] = traded_mask.astype(np.uint8)
    mod_mask[:, :, 1] = f_mask.astype(np.uint8)
    mod_mask[:, :, 2] = m_mask.astype(np.uint8)
    mod_mask[:, :, 3] = n_mask.astype(np.uint8)
    mod_mask[:, :, 4] = c_mask.astype(np.uint8)

    arrays_to_save: dict[str, np.ndarray] = {
        "active_mask": active_mask,
        "traded_mask": traded_mask,
        "target_valid_mask": target_valid_mask,
        "has_observed_dlret": has_observed_dlret,
        "mod_mask": mod_mask,
        "d2_regime_18": d2_regime_18,
        "target_y": tgt_y.astype(np.float32),
        "realized_vol": np.clip(vol21, 0.005, 0.25).astype(np.float32),
        "adv_usd": adv_usd,
        # V14 causal raw OHLCV + adjusted OHLCV + microcap investability tensors
        "open_adj": o_adj,
        "high_adj": h_adj,
        "low_adj": l_adj,
        "close_adj": c_adj,
        "vol_adj": v_adj,
        "price_raw": flags["price_raw"],
        "vol_raw": flags["vol_raw"],
        "dollar_vol_raw": dvol_raw,
        "is_investable_liq": flags["is_investable_liq"],
        "is_microcap_spike_flag": flags["is_microcap_spike_flag"],
        "session_epochs": epochs.astype(np.int32),
    }
    cn_pit_cov: dict[str, float] | None = None
    if mkt == "CN" and baostock_pit6 is not None:
        cn_pit_arrays = extract_cn_pit_carry_and_roe(baostock_pit6, traded_mask)
        tr_cnt = max(int(traded_mask.sum()), 1)
        cn_pit_cov = {
            k: round(float(np.isfinite(arr).sum()) / float(tr_cnt), 6)
            for k, arr in cn_pit_arrays.items()
        }
        arrays_to_save.update(cn_pit_arrays)
    for key, arr in arrays_to_save.items():
        np.save(out_p / f"{key}.npy", arr)
    (out_p / "tickers.json").write_text(json.dumps([str(t) for t in tickers]), encoding="utf-8")

    streamed_keys = (
        "base_prices",
        "fund_compact",
        "news_compact",
        "charts_compact",
        "d2_asset_31",
        "v2_full_33",
        "exposures",
        "rmt_loadings",
        "noise_purity_16",
    )
    tracked = [*arrays_to_save.keys(), *streamed_keys]
    sha_map = {f"{k}.npy": _sha256_file(out_p / f"{k}.npy") for k in tracked}
    meta: dict[str, Any] = {
        "schema": PANEL_V14_SCHEMA,
        "market": mkt,
        "strictly_pre_2024": True,
        "pre2024_epoch_day_limit": PRE_2024_EPOCH_DAY,
        "n_sessions": t_len,
        "n_assets": n_a,
        "first_date": dates[0],
        "last_date": dates[-1],
        "first_day": int(epochs[0]),
        "last_day": int(epochs[-1]),
        "n_traded_rows": int(traded_mask.sum()),
        "n_target_valid_rows": int(target_valid_mask.sum()),
        "n_investable_rows": int(flags["is_investable_liq"].sum()),
        "n_microcap_spike_rows": int(flags["is_microcap_spike_flag"].sum()),
        "universe_rule": "causal: active_mask == traded_mask; target_valid_mask decoupled",
        "noise_purity_names": list(NOISE_PURITY_NAMES_V14_US if us_luld else NOISE_PURITY_NAMES),
        "noise_purity_streaming": bool(np_written_streaming),
        "sha256": sha_map,
    }
    if cn_pit_cov is not None:
        meta["cn_pit_carry_coverage"] = cn_pit_cov
    if extra_meta:
        meta.update(extra_meta)
    tmp = out_p / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out_p / "meta.json")
    return meta


def splice_baostock_gaps_causal(
    o_base: np.ndarray,
    h_base: np.ndarray,
    l_base: np.ndarray,
    c_base: np.ndarray,
    v_base: np.ndarray,
    o_bs: np.ndarray,
    h_bs: np.ndarray,
    l_bs: np.ndarray,
    c_bs: np.ndarray,
    v_bs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """P0-4: causally scale-align BaoStock gap fills (`2019-04-26..30`) to baseline price scale.

    For each missing baseline session `t`, multiplies BaoStock adjusted OHLC by
    `scale = c_base[t_prev] / c_bs[t_prev]` (and divides volume by `scale`) using ONLY the
    last strictly prior overlapping session `t_prev < t`, preventing 6x+ backAdjustFactor jumps
    with 0.0 future leakage.
    """
    o_out = np.asarray(o_base, dtype=np.float32).copy()
    h_out = np.asarray(h_base, dtype=np.float32).copy()
    l_out = np.asarray(l_base, dtype=np.float32).copy()
    c_out = np.asarray(c_base, dtype=np.float32).copy()
    v_out = np.asarray(v_base, dtype=np.float32).copy()
    t_len = int(c_out.shape[0])
    last_scale = 1.0
    seen_overlap = False
    for t in range(t_len):
        cb = float(c_out[t])
        cs = float(c_bs[t])
        has_b = math.isfinite(cb) and cb > 0.0
        has_s = math.isfinite(cs) and cs > 0.0
        if has_b and has_s:
            last_scale = cb / cs
            seen_overlap = True
        elif (not has_b) and has_s and seen_overlap:
            o_out[t] = np.float32(float(o_bs[t]) * last_scale)
            h_out[t] = np.float32(float(h_bs[t]) * last_scale)
            l_out[t] = np.float32(float(l_bs[t]) * last_scale)
            c_out[t] = np.float32(cs * last_scale)
            v_out[t] = np.float32(float(v_bs[t]) / max(last_scale, 1e-12))
    return o_out, h_out, l_out, c_out, v_out


def apply_baostock_cn_prices_causal(
    o_base: np.ndarray,
    h_base: np.ndarray,
    l_base: np.ndarray,
    c_base: np.ndarray,
    v_base: np.ndarray,
    o_bs: np.ndarray,
    h_bs: np.ndarray,
    l_bs: np.ndarray,
    c_bs: np.ndarray,
    v_bs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use BaoStock forward-cumulative `backAdjustFactor` OHLCV across full CN 2000-2023.

    For CN baseline tickers present in BaoStock, `prepared-v3.1/CN` only begins on 2006-01-04
    while BaoStock covers 2000-01-04..2023-12-29 continuously on one strictly causal
    forward-cumulative `backAdjustFactor` scale (verified `corr >= 0.999` vs baseline returns).
    Writing BaoStock OHLCV directly eliminates BOTH the 2000-2005 NaN gap AND any 2006-01-04
    HFQ/QFQ scale jump with 0.0 future leakage. Rare post-overlap BaoStock gaps are filled
    causally from baseline using strictly prior `c_bs[t_prev] / c_base[t_prev]`; tickers absent
    from BaoStock retain baseline OHLCV unchanged.
    """
    has_bs = np.isfinite(c_bs) & (c_bs > 0.0)
    if not bool(has_bs.any()):
        return (
            np.asarray(o_base, dtype=np.float32).copy(),
            np.asarray(h_base, dtype=np.float32).copy(),
            np.asarray(l_base, dtype=np.float32).copy(),
            np.asarray(c_base, dtype=np.float32).copy(),
            np.asarray(v_base, dtype=np.float32).copy(),
        )
    o_out = np.asarray(o_bs, dtype=np.float32).copy()
    h_out = np.asarray(h_bs, dtype=np.float32).copy()
    l_out = np.asarray(l_bs, dtype=np.float32).copy()
    c_out = np.asarray(c_bs, dtype=np.float32).copy()
    v_out = np.asarray(v_bs, dtype=np.float32).copy()
    t_len = int(c_out.shape[0])
    last_scale = 1.0
    seen_overlap = False
    for t in range(t_len):
        cs = float(c_out[t])
        cb = float(c_base[t])
        ok_s = math.isfinite(cs) and cs > 0.0
        ok_b = math.isfinite(cb) and cb > 0.0
        if ok_s and ok_b:
            last_scale = cs / cb
            seen_overlap = True
        elif (not ok_s) and ok_b and seen_overlap:
            o_out[t] = np.float32(float(o_base[t]) * last_scale)
            h_out[t] = np.float32(float(h_base[t]) * last_scale)
            l_out[t] = np.float32(float(l_base[t]) * last_scale)
            c_out[t] = np.float32(cb * last_scale)
            v_out[t] = np.float32(float(v_base[t]) / max(last_scale, 1e-12))
    return o_out, h_out, l_out, c_out, v_out


def build_modern_panel_v14_from_disk(
    market: Literal["US", "CN"],
    *,
    mat_root: Path,
    out_dir: Path,
    us_delisted_root: Path | None = None,
    baostock_root: Path | None = None,
    cn_start_date: str = "2000-01-01",
    max_workers: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Build full survivorship-free V14 panel from canonical materialized lake + external_v13."""
    import pyarrow.parquet as pq

    t0 = time.time()
    mkt = str(market).strip().upper()
    prep_dir = refuse_sealed_path(mat_root) / "prepared-v3.1" / "prepared" / mkt
    enc_dir = refuse_sealed_path(mat_root) / "encoded-history-v3.1" / "samples" / mkt

    base_tickers = sorted(p.name for p in prep_dir.iterdir() if p.is_dir())

    # Build zero-gap official calendar strictly < 2024-01-01 (symmetric 2000-01-01 for US & CN)
    if mkt == "CN" and baostock_root is not None and baostock_root.is_dir():
        dates, _ = load_baostock_trade_dates(baostock_root, start_date=str(cn_start_date))
    else:
        date_set: set[str] = set()

        def _scan(tkr: str) -> set[str]:
            pf = prep_dir / tkr / "prices.parquet"
            if not pf.is_file():
                return set()
            return {
                str(s)[:10]
                for s in pq.read_table(pf, columns=["session"])["session"].to_pylist()
                if s is not None and str(s)[:10] < PRE_2024_DATE_LIMIT
            }

        # 9A-P0-3: Build disk calendar from the FULL union of ALL tickers (never sampled subset!)
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
            for ds in ex.map(_scan, base_tickers):
                date_set.update(ds)
        dates = sorted(date_set)

    d2t = {d: i for i, d in enumerate(dates)}
    t_len, n_base = len(dates), len(base_tickers)
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    assert_pre2024_days(epochs, f"disk panel {mkt}")

    o_b = np.full((t_len, n_base), np.nan, dtype=np.float32)
    h_b = np.full((t_len, n_base), np.nan, dtype=np.float32)
    l_b = np.full((t_len, n_base), np.nan, dtype=np.float32)
    c_b = np.full((t_len, n_base), np.nan, dtype=np.float32)
    v_b = np.zeros((t_len, n_base), dtype=np.float32)
    tmp_mm_dir = tempfile.TemporaryDirectory(prefix=f"v14_f78_{mkt}_")
    f78_b = np.lib.format.open_memmap(
        Path(tmp_mm_dir.name) / "f78_base.npy",
        mode="w+",
        dtype=np.float32,
        shape=(t_len, n_base, 78),
    )
    f_mask_b = np.zeros((t_len, n_base), dtype=bool)
    m420_b = np.full((t_len, 420), np.nan, dtype=np.float32)
    m_mask_b = np.zeros((t_len, n_base), dtype=bool)
    m_filled = np.zeros(t_len, dtype=bool)
    m_lock = threading.Lock()
    n_sig_b = np.zeros((t_len, n_base), dtype=np.float32)
    n_cnt_b = np.zeros((t_len, n_base), dtype=np.float32)
    n_mask_b = np.zeros((t_len, n_base), dtype=bool)
    c_dr_b = np.zeros((t_len, n_base), dtype=np.float32)
    c_mask_b = np.zeros((t_len, n_base), dtype=bool)
    rng_proj = np.random.default_rng(2023)
    proj_news = (rng_proj.standard_normal((384, 8)) / math.sqrt(384.0)).astype(np.float32)
    proj_chart = (rng_proj.standard_normal((512, 16)) / math.sqrt(512.0)).astype(np.float32)
    n_comp_b = np.zeros((t_len, n_base, 8), dtype=np.float16)
    c_comp_b = np.zeros((t_len, n_base, 16), dtype=np.float16)

    def _map_sessions(col_vals: list[Any]) -> tuple[np.ndarray, np.ndarray]:
        n_r = len(col_vals)
        if n_r == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty
        mapped = np.fromiter(
            (
                -1
                if sr is None or (s10 := str(sr)[:10]) >= PRE_2024_DATE_LIMIT
                else d2t.get(s10, -1)
                for sr in col_vals
            ),
            dtype=np.int64,
            count=n_r,
        )
        sia = np.nonzero(mapped >= 0)[0]
        return sia, mapped[sia]

    def _read_base(args: tuple[int, str]) -> int:
        j, tk = args
        pf = prep_dir / tk / "prices.parquet"
        if pf.is_file():
            pt = pq.read_table(pf, columns=["session", "open", "high", "low", "close", "volume"])
            sia, dia = _map_sessions(pt["session"].to_pylist())
            if sia.size:
                o_b[dia, j] = pt["open"].to_numpy(zero_copy_only=False)[sia]
                h_b[dia, j] = pt["high"].to_numpy(zero_copy_only=False)[sia]
                l_b[dia, j] = pt["low"].to_numpy(zero_copy_only=False)[sia]
                c_b[dia, j] = pt["close"].to_numpy(zero_copy_only=False)[sia]
                v_b[dia, j] = np.nan_to_num(
                    pt["volume"].to_numpy(zero_copy_only=False)[sia].astype(np.float32, copy=False),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )

        ef = enc_dir / tk / "samples.parquet"
        if ef.is_file():
            et = pq.read_table(
                ef,
                columns=[
                    "session",
                    "presence",
                    "news_count",
                    "fundamentals",
                    "macro",
                    "news",
                    "charts",
                ],
            )
            n_enc_rows = int(et.num_rows)
            sia, dia = _map_sessions(et["session"].to_pylist())
            if sia.size:
                row_to_t = np.full(n_enc_rows, -1, dtype=np.int64)
                row_to_t[sia] = dia
                pres_e = np.asarray(
                    et["presence"].combine_chunks().values.to_numpy(zero_copy_only=False),
                    dtype=bool,
                ).reshape(-1, 5)[sia]
                pres_m = pres_e[:, list(ENCODED_TO_MODEL_MODALITY_INDEX)]
                f_mask_b[dia, j] = pres_m[:, 1]
                m_mask_b[dia, j] = pres_m[:, 2]
                n_ok = pres_m[:, 3]
                c_ok = pres_m[:, 4]
                n_cnt_b[dia, j] = np.nan_to_num(
                    et["news_count"].to_numpy(zero_copy_only=False)[sia].astype(np.float32), nan=0.0
                )
                f78_b[dia, j] = np.asarray(
                    et["fundamentals"].combine_chunks().values.to_numpy(zero_copy_only=False),
                    dtype=np.float32,
                ).reshape(-1, 78)[sia]
                with m_lock:
                    need_m = pres_m[:, 2] & (~m_filled[dia])
                    if need_m.any():
                        m_raw = np.asarray(
                            et["macro"].combine_chunks().values.to_numpy(zero_copy_only=False),
                            dtype=np.float32,
                        ).reshape(-1, 420)[sia]
                        m420_b[dia[need_m]] = m_raw[need_m]
                        m_filled[dia[need_m]] = True
                if n_ok.any():
                    n_arr = np.asarray(
                        et["news"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(-1, 384)[sia]
                    n_comp_b[dia, j] = (np.nan_to_num(n_arr, nan=0.0) @ proj_news).astype(
                        np.float16
                    )
                    nf = np.zeros((t_len, 1, 384), dtype=np.float32)
                    nm = np.zeros((t_len, 1), dtype=bool)
                    nf[dia, 0], nm[dia, 0] = n_arr, n_ok
                    nt, nmt = torch.from_numpy(nf), torch.from_numpy(nm)
                    fin_n = torch.isfinite(nt)
                    nv = nmt & fin_n.any(dim=-1)
                    nd = _causal_embedding_drift(nt, nv, halflife=5.0)
                    ndir = torch.where(fin_n, nt, 0.0).mean(dim=-1)
                    n_sig_b[:, j] = torch.where(nv, torch.sign(ndir) * nd, 0.0)[:, 0].numpy()
                    n_mask_b[:, j] = nv[:, 0].numpy()
                if c_ok.any():
                    c_arr = np.asarray(
                        et["charts"].combine_chunks().values.to_numpy(zero_copy_only=False),
                        dtype=np.float32,
                    ).reshape(-1, 512)[sia]
                    c_comp_b[dia, j] = (np.nan_to_num(c_arr, nan=0.0) @ proj_chart).astype(
                        np.float16
                    )
                    cf = np.zeros((t_len, 1, 512), dtype=np.float32)
                    cm = np.zeros((t_len, 1), dtype=bool)
                    cf[dia, 0], cm[dia, 0] = c_arr, c_ok
                    ct, cmt = torch.from_numpy(cf), torch.from_numpy(cm)
                    cv = cmt & torch.isfinite(ct).any(dim=-1)
                    c_dr_b[:, j] = torch.where(
                        cv, _causal_embedding_drift(ct, cv, halflife=10.0), 0.0
                    )[:, 0].numpy()
                    c_mask_b[:, j] = cv[:, 0].numpy()
        return j

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        for _ in ex.map(_read_base, enumerate(base_tickers)):
            pass

    extra_meta: dict[str, Any] = {"base_tickers": n_base}
    tickers = list(base_tickers)
    o_all, h_all, l_all, c_all, v_all = o_b, h_b, l_b, c_b, v_b
    p_raw_all, v_raw_all = c_b.copy(), v_b.copy()
    dvol_override: np.ndarray | None = None
    quarantine_all = np.zeros((t_len, n_base), dtype=bool)
    div_cash_all = np.zeros((t_len, n_base), dtype=np.float32)
    baostock_pit6_all: np.ndarray | None = None

    # Merge survivorship-free external universe!
    if mkt == "US" and us_delisted_root is not None and us_delisted_root.is_dir():
        # Populate dividend cash for base tickers from DoltHub dividends too (fixes US fund col 5!)
        _sp, dolt_divs = load_dolt_corporate_actions(us_delisted_root / "raw" / "dolt_stocks")
        for j, tk in enumerate(base_tickers):
            for ex_d, amt in dolt_divs.get(tk.upper(), ()):
                pos = int(np.searchsorted(epochs, int(ex_d), side="left"))
                if 0 <= pos < t_len and int(epochs[pos]) == int(ex_d):
                    div_cash_all[pos, j] = float(amt)

        stitched = stitch_us_delisted_panel(
            us_delisted_root,
            session_dates=dates,
            existing_tickers=base_tickers,
            existing_close_adj=c_b,
        )
        new_tks = stitched["tickers"]
        n_new = len(new_tks)
        extra_meta["us_delisted_added"] = n_new
        extra_meta["us_parity_stats"] = stitched["parity_stats"]
        if n_new > 0:
            tickers = base_tickers + new_tks
            o_all = np.concatenate([o_b, stitched["open_adj"]], axis=1)
            h_all = np.concatenate([h_b, stitched["high_adj"]], axis=1)
            l_all = np.concatenate([l_b, stitched["low_adj"]], axis=1)
            c_all = np.concatenate([c_b, stitched["close_adj"]], axis=1)
            v_all = np.concatenate([v_b, stitched["vol_adj"]], axis=1)
            p_raw_all = np.concatenate([p_raw_all, stitched["close_raw"]], axis=1)
            v_raw_all = np.concatenate([v_raw_all, stitched["vol_raw"]], axis=1)
            quarantine_all = np.concatenate([quarantine_all, stitched["quarantine_mask"]], axis=1)
            div_cash_all = np.concatenate([div_cash_all, stitched["div_cash"]], axis=1)
            del stitched, o_b, h_b, l_b, c_b, v_b
            # Zero-pad lightweight 2D masks/signals cleanly (f78/n_comp/c_comp stay unpadded!)
            f_mask_b = np.pad(f_mask_b, ((0, 0), (0, n_new)))
            m_mask_b = np.pad(m_mask_b, ((0, 0), (0, n_new)))
            n_sig_b = np.pad(n_sig_b, ((0, 0), (0, n_new)))
            n_cnt_b = np.pad(n_cnt_b, ((0, 0), (0, n_new)))
            n_mask_b = np.pad(n_mask_b, ((0, 0), (0, n_new)))
            c_dr_b = np.pad(c_dr_b, ((0, 0), (0, n_new)))
            c_mask_b = np.pad(c_mask_b, ((0, 0), (0, n_new)))
            gc.collect()
            print(
                f"[panel-v14][{mkt}] stitched total={len(tickers)} tickers "
                f"(base={n_base} + delisted={n_new}) in {time.time() - t0:.1f}s",
                flush=True,
            )

    elif mkt == "CN" and baostock_root is not None and baostock_root.is_dir():
        bs = load_baostock_cn_panel(
            baostock_root, session_dates=dates, max_workers=max(12, int(max_workers))
        )
        bs_map = {tk: j for j, tk in enumerate(bs["tickers"])}
        base_norm = [normalize_cn_ticker(t) for t in base_tickers]
        base_norm_set = set(base_norm)

        # Verify CN BaoStock return parity gate on overlapping baseline tickers!
        # Enforces BOTH per-ticker median_corr >= 0.999 AND pooled corr >= 0.995 (matching US
        # DoltHub parity, robust against isolated upstream corrupt prints in prepared-v3.1/CN).
        ov_s, ov_r, tk_corrs = [], [], []
        for j_b, ntk in enumerate(base_norm):
            j_bs = bs_map.get(ntk)
            if j_bs is None or len(ov_s) >= 64:
                continue
            cs_b = c_b[:, j_b].astype(np.float64)
            cs_bs = bs["close_adj"][:, j_bs].astype(np.float64)
            ok = (
                np.isfinite(cs_b[1:])
                & np.isfinite(cs_b[:-1])
                & (cs_b[:-1] > 0)
                & np.isfinite(cs_bs[1:])
                & np.isfinite(cs_bs[:-1])
                & (cs_bs[:-1] > 0)
            )
            if int(ok.sum()) >= 50:
                rs = cs_bs[1:][ok] / cs_bs[:-1][ok] - 1.0
                rb = cs_b[1:][ok] / cs_b[:-1][ok] - 1.0
                ov_s.append(rs)
                ov_r.append(rb)
                ok_c = np.isfinite(rs) & np.isfinite(rb) & (np.abs(rs) < 1.0) & (np.abs(rb) < 1.0)
                if int(ok_c.sum()) >= 50:
                    xa, xb = rs[ok_c], rb[ok_c]
                    da, db = xa - xa.mean(), xb - xb.mean()
                    den = float(math.sqrt(max(float(da @ da) * float(db @ db), 1e-30)))
                    if den > 1e-15:
                        tk_corrs.append(float((da @ db) / den))
        if ov_s:
            med_tk_corr = float(np.median(tk_corrs)) if tk_corrs else 0.0
            if med_tk_corr < 0.999:
                raise ValueError(
                    f"cn_baostock_vs_baseline: per-ticker median parity gate FAILED "
                    f"(median_corr={med_tk_corr:.6f} < 0.9990, n_tickers={len(tk_corrs)})"
                )
            gate = verify_return_parity_gate(
                np.concatenate(ov_s),
                np.concatenate(ov_r),
                min_corr=0.995,
                label="cn_baostock_vs_baseline",
            )
            gate["median_ticker_corr"] = med_tk_corr
            gate["n_tickers_checked"] = len(tk_corrs)
            extra_meta["cn_baostock_parity"] = gate

        # Fill calendar gap dates (2019-04-26..30) & raw prices/PIT6 for base tickers + append new
        new_cn = [tk for tk in bs["tickers"] if tk not in base_norm_set]
        n_new = len(new_cn)
        n_tot = n_base + n_new
        tickers = base_tickers + new_cn
        extra_meta["cn_baostock_added"] = n_new

        o_all = np.full((t_len, n_tot), np.nan, dtype=np.float32)
        h_all = np.full((t_len, n_tot), np.nan, dtype=np.float32)
        l_all = np.full((t_len, n_tot), np.nan, dtype=np.float32)
        c_all = np.full((t_len, n_tot), np.nan, dtype=np.float32)
        v_all = np.zeros((t_len, n_tot), dtype=np.float32)
        p_raw_all = np.full((t_len, n_tot), np.nan, dtype=np.float32)
        v_raw_all = np.zeros((t_len, n_tot), dtype=np.float32)
        dvol_override = np.zeros((t_len, n_tot), dtype=np.float32)
        baostock_pit6_all = np.full((t_len, n_tot, 6), np.nan, dtype=np.float32)
        quarantine_all = np.zeros((t_len, n_tot), dtype=bool)

        o_all[:, :n_base], h_all[:, :n_base], l_all[:, :n_base] = o_b, h_b, l_b
        c_all[:, :n_base], v_all[:, :n_base] = c_b, v_b
        p_raw_all[:, :n_base], v_raw_all[:, :n_base] = c_b, v_b
        for j_b, ntk in enumerate(base_norm):
            j_bs = bs_map.get(ntk)
            if j_bs is None:
                continue
            baostock_pit6_all[:, j_b] = bs["baostock_pit6"][:, j_bs]
            has_bs = np.isfinite(bs["close_raw"][:, j_bs]) & (bs["close_raw"][:, j_bs] > 0)
            p_raw_all[has_bs, j_b] = bs["close_raw"][has_bs, j_bs]
            v_raw_all[has_bs, j_b] = bs["vol_raw"][has_bs, j_bs]
            dvol_override[has_bs, j_b] = bs["amount_raw"][has_bs, j_bs]
            # Symmetric CN 2000-2023: write BaoStock's strictly-causal forward-cumulative
            # `backAdjustFactor` OHLCV directly across 2000-2023 for every baseline ticker
            # present in BaoStock (zero 2000-2005 NaN gap, zero 2006-01-04 scale jump, 0 leak).
            (
                o_all[:, j_b],
                h_all[:, j_b],
                l_all[:, j_b],
                c_all[:, j_b],
                v_all[:, j_b],
            ) = apply_baostock_cn_prices_causal(
                o_all[:, j_b],
                h_all[:, j_b],
                l_all[:, j_b],
                c_all[:, j_b],
                v_all[:, j_b],
                bs["open_adj"][:, j_bs],
                bs["high_adj"][:, j_bs],
                bs["low_adj"][:, j_bs],
                bs["close_adj"][:, j_bs],
                bs["vol_adj"][:, j_bs],
            )

        for k_n, tk in enumerate(new_cn):
            j_dst = n_base + k_n
            j_bs = bs_map[tk]
            o_all[:, j_dst] = bs["open_adj"][:, j_bs]
            h_all[:, j_dst] = bs["high_adj"][:, j_bs]
            l_all[:, j_dst] = bs["low_adj"][:, j_bs]
            c_all[:, j_dst] = bs["close_adj"][:, j_bs]
            v_all[:, j_dst] = bs["vol_adj"][:, j_bs]
            p_raw_all[:, j_dst] = bs["close_raw"][:, j_bs]
            v_raw_all[:, j_dst] = bs["vol_raw"][:, j_bs]
            dvol_override[:, j_dst] = bs["amount_raw"][:, j_bs]
            baostock_pit6_all[:, j_dst] = bs["baostock_pit6"][:, j_bs]

        if n_new > 0:
            del bs, o_b, h_b, l_b, c_b, v_b
            f_mask_b = np.pad(f_mask_b, ((0, 0), (0, n_new)))
            m_mask_b = np.pad(m_mask_b, ((0, 0), (0, n_new)))
            n_sig_b = np.pad(n_sig_b, ((0, 0), (0, n_new)))
            n_cnt_b = np.pad(n_cnt_b, ((0, 0), (0, n_new)))
            n_mask_b = np.pad(n_mask_b, ((0, 0), (0, n_new)))
            c_dr_b = np.pad(c_dr_b, ((0, 0), (0, n_new)))
            c_mask_b = np.pad(c_mask_b, ((0, 0), (0, n_new)))
            gc.collect()

    # P0-1 & P0-3 FIX: ALWAYS compute unified zero-phantom-alpha tradable targets with explicit
    # `traded_mask` & `volume` (`r_cc[t+1] - beta_t * f_cc[t+1]`, NO stale carried-close targets!).
    flags_all = compute_causal_microcap_flags(
        p_raw_all,
        v_raw_all,
        c_all,
        market=mkt,
        dollar_vol_override=dvol_override,
    )
    tgt_all = compute_causal_residual_targets_v14(
        o_all,
        c_all,
        quarantine_mask=quarantine_all,
        traded_mask=flags_all["traded_mask"],
        volume=v_raw_all,
        device=device,
    )["target_y"]
    extra_meta["target_formula"] = "r_cc_next_minus_causal_beta_f_cc_no_alpha"

    f78_b.flush()
    extra_meta["seconds_total"] = round(time.time() - t0, 1)
    try:
        return build_modern_panel_v14_from_arrays(
            market=mkt,
            out_dir=out_dir,
            session_dates=dates,
            tickers=tickers,
            open_adj=o_all,
            high_adj=h_all,
            low_adj=l_all,
            close_adj=c_all,
            vol_adj=v_all,
            price_raw=p_raw_all,
            vol_raw=v_raw_all,
            dollar_vol_override=dvol_override,
            target_y=tgt_all,
            quarantine_mask=quarantine_all,
            fund_78=f78_b,
            fund_mask=f_mask_b,
            baostock_pit6=baostock_pit6_all,
            div_cash=div_cash_all if mkt == "US" else None,
            macro_420=m420_b,
            macro_mask=m_mask_b,
            news_sig=n_sig_b,
            news_cnt=n_cnt_b,
            news_mask=n_mask_b,
            news_compact=n_comp_b,
            chart_dr=c_dr_b,
            chart_mask=c_mask_b,
            charts_compact=c_comp_b,
            device=device,
            extra_meta=extra_meta,
        )
    finally:
        tmp_mm_dir.cleanup()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build V14 complete zero-gap modern panel")
    ap.add_argument("--market", required=True, choices=("US", "CN"))
    ap.add_argument("--mat-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--us-delisted-root", default="")
    ap.add_argument("--baostock-root", default="")
    ap.add_argument("--cn-start-date", default="2000-01-01")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ns = ap.parse_args(argv)
    meta = build_modern_panel_v14_from_disk(
        ns.market,
        mat_root=Path(ns.mat_root),
        out_dir=Path(ns.out_dir),
        us_delisted_root=Path(ns.us_delisted_root) if ns.us_delisted_root else None,
        baostock_root=Path(ns.baostock_root) if ns.baostock_root else None,
        cn_start_date=str(ns.cn_start_date),
        max_workers=ns.max_workers,
        device=ns.device,
    )
    print(json.dumps({k: v for k, v in meta.items() if k != "sha256"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
