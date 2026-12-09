"""Unified Full-Crypto Integration Library for Dataset V14 (US, CN, and 24/7 CRYPTO).

Adds the complete survivorship-free cryptocurrency universe (~431 unique non-leveraged,
non-USD-stablecoin coins: 416 spot incl. delisted & UST/USTC + 15 distinct UM-perp-only,
with 7 ``1000*`` perp aliases mapped cleanly to their underlying spot coins) as first-class
tagged assets (``is_crypto=True``) across:

  * ``US/modern`` (and automatically ``US/continuo = US/century + US/modern``):
    hourly bars strictly cut at NYSE close (``16:00 America/New_York`` DST-aware, ``13:00 ET``
    on NYSE early-close days).
  * ``CN/modern`` (and automatically ``CN/continuo = CN/century + CN/modern``):
    hourly bars strictly cut at Shanghai close (``15:00 Asia/Shanghai`` == ``07:00 UTC``).
  * ``CRYPTO/modern`` (dedicated 24/7 calendar including Sat-Sun, ``2014-09-17..2023-12-31``):
    daily bars strictly cut at ``00:00 UTC`` of ``d + 1`` (``periods_per_year=365``).

Hard invariants (fail-closed):
  1. Strict ``< 2024-01-01`` (``day_int < 19723``, ``ts_ms < 1704067200000``) holdout seal;
     any ``holdout_2024`` path is refused immediately.
  2. Exact ``0.0`` future-mutation causality diff: every bar, funding print, premium index,
     and derivatives metric satisfies ``bar_end_ts_ms < cutoff_ms(market, d)`` (funding:
     ``funding_ts_ms <= cutoff_ms(market, d)``). Pre-Binance v11 daily bars (2014-09-17..
     2017-08-16, ending ``23:59:59.999 UTC``) map strictly to ``d`` with ``bar_end < cutoff(d)``;
     all ``v11 -> binance_1h`` clock-stitch transition rows are quarantined via
     ``quarantine_mask[t - 1] = True`` -> ``target_valid_mask = False``.
  3. Strict IEEE FP32 outputs (FP64 internal rolling accumulation inside ``autocast=False``),
     0 NaN/Inf, exact ``0.0`` wherever ``mask == 0``.
  4. Unit-price-invariant crypto investability: ``is_investable_liq = traded & (adv_usd >= 100k)``
     (never drops sub-$1 liquid coins like XRP/DOGE/ADA/SHIB/PEPE or high-price/low-unit coins
     like MKR/YFI).
  5. Per-coin derivatives CSR block ``crypto_asset_derivs_v14`` (8 orthogonal channels,
     bit-packed ``uint8`` mask, ``tickers_subset.json`` = crypto coins only, 0 dead/constant cols).
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pyarrow as pa
import torch

from mars_titan.data.crypto_context_v2_v14 import (
    LEVERAGED_TOKEN_SUFFIXES,
    MS_PER_DAY,
    MS_PER_HOUR,
    SEAL_UTC_MS,
    is_leveraged_token,
    session_close_cutoff_utc_ms,
)
from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    assert_pre2024_days,
    refuse_sealed_path,
)
from mars_titan.data.csr_block_v14 import write_csr_feature_block
from mars_titan.data.dataset_enrichment_sota import enrich_full_dataset_sota_torch
from mars_titan.data.dataset_enrichment_v2_full import enrich_v2_full_torch
from mars_titan.data.market_indices_macro_sota import (
    compute_market_indices_and_macro_sota_torch,
    select_keep_asset_index_macro_features,
)
from mars_titan.data.market_physics_v4_gpu import gaussian_rank_features
from mars_titan.data.multires_10tf_vectorized_v13 import (
    FEATURES_PER_TF_10,
    IDX_1D,
    IDX_COHERENCE,
    IDX_VR_HURST,
    MACRO_TIMEFRAMES,
    TIMEFRAMES_10,
    TRAJ_FEATURES_6,
    _microstructure_block,
    _safe_clip,
    aggregate_intraday_groups,
    apply_cross_scale,
    trajectory_slices,
)
from mars_titan.data.noise_purity_features_sota import compute_noise_purity_features_torch
from mars_titan.data.quant34_and_10tf_v14 import (
    EXPECTED_BARS_PER_TF_BY_MARKET,
    IDX_AMIHUD,
    IDX_COMP_ENTROPY,
    IDX_PARKINSON,
    IDX_SIGNED_JUMP,
    INTRADAY_10TF_V2_FLAT_NAMES,
    QUANT34_FEATURE_NAMES,
    _trailing_relative_volume,
    compute_causal_rolling_vr_q4,
    compute_causal_session_completeness,
    compute_causal_volume_entropy,
    compute_quant34_v2,
    compute_unadjusted_amihud,
    dense_panel_to_csr,
)
from mars_titan.data.ta_stat_factor_v14 import (
    TA_STAT_FACTOR_NAMES,
    build_causal_panel_factors_6,
    compute_ta_stat_factor_v14,
)
from mars_titan.data.us_delisted_parity_v14 import compute_causal_residual_targets_v14

__all__ = [
    "CRYPTO_ASSET_DERIVS_BLOCK_NAME",
    "CRYPTO_ASSET_DERIVS_FEATURE_NAMES",
    "CRYPTO_ASSET_DERIVS_NUM_FEATURES",
    "CRYPTO_EXPECTED_BARS_PER_TF",
    "CRYPTO_INTRADAY_6TF_FLAT_NAMES",
    "CRYPTO_LIVE_TF_INDICES_6",
    "CRYPTO_LIVE_TIMEFRAMES_6",
    "CRYPTO_QUANT34_EQUITY_ONLY_COLS",
    "CRYPTO_TA_STAT_EQUITY_ONLY_COLS",
    "CRYPTO_TRAJ_SLICES_BY_MARKET",
    "LEVERAGED_TOKEN_SUFFIXES",
    "PRE_2024_EPOCH_DAY",
    "SEAL_UTC_MS",
    "USD_PEGGED_STABLECOINS",
    "UnifiedCryptoPanel",
    "build_unified_crypto_panel_from_arrays",
    "compute_crypto_asset_derivs_v14",
    "compute_crypto_base_tensors",
    "compute_crypto_causal_flags",
    "compute_crypto_causal_targets",
    "compute_crypto_intraday_10tf_v2",
    "compute_crypto_intraday_traj_v2",
    "compute_crypto_per_asset_blocks",
    "is_tradable_crypto_symbol",
    "is_usd_pegged_stablecoin",
    "load_unified_crypto_panel",
    "resolve_perp_to_spot_alias",
    "session_close_cutoff_utc_ms_unified",
    "summarize_three_way_slices",
    "write_crypto_asset_derivs_csr",
]

# Standalone CRYPTO/modern (24/7) structural schema subsets: drop strictly unobserved
# sub-1h timeframes & equity-GAAP/equity-macro channels on standalone CRYPTO ONLY
# (unified US/CN panels keep full schemas so equity & crypto rows share one tensor layout!).
CRYPTO_LIVE_TIMEFRAMES_6: tuple[str, ...] = ("1h", "4h", "1d", "1w", "1mo", "1y")
CRYPTO_LIVE_TF_INDICES_6: tuple[int, ...] = tuple(
    TIMEFRAMES_10.index(tf) for tf in CRYPTO_LIVE_TIMEFRAMES_6
)
assert CRYPTO_LIVE_TF_INDICES_6 == (4, 5, 6, 7, 8, 9)
CRYPTO_INTRADAY_6TF_FLAT_NAMES: tuple[str, ...] = tuple(
    INTRADAY_10TF_V2_FLAT_NAMES[tf_i * 16 + ch_i]
    for tf_i in CRYPTO_LIVE_TF_INDICES_6
    for ch_i in range(16)
)
assert len(CRYPTO_INTRADAY_6TF_FLAT_NAMES) == 96
CRYPTO_QUANT34_EQUITY_ONLY_COLS: tuple[str, ...] = (
    "macro_yield_credit_regime",
    "macro_m2_liquidity_vix_regime",
)
assert all(c in QUANT34_FEATURE_NAMES for c in CRYPTO_QUANT34_EQUITY_ONLY_COLS)
CRYPTO_TA_STAT_EQUITY_ONLY_COLS: tuple[str, ...] = (
    "fac_div_yield_12m",
    "fac_shareholder_yield_12m",
    "fac_earnings_yield_ep",
    "fac_book_to_market_bp",
    "fac_sales_to_price_sp",
    "fac_cashflow_yield_cfp",
    "fac_q_investment_pit",
)
assert all(c in TA_STAT_FACTOR_NAMES for c in CRYPTO_TA_STAT_EQUITY_ONLY_COLS)

# 10 pure USD-pegged stablecoins (std ~0.0007..0.0047, pegged to $1.00).
# Explicitly KEEPS USTUSDT & USTCUSDT so historical depeg crashes remain survivorship-free!
USD_PEGGED_STABLECOINS: frozenset[str] = frozenset(
    {
        "BUSDUSDT",
        "FDUSDUSDT",
        "USDPUSDT",
        "USDCUSDT",
        "TUSDUSDT",
        "PAXUSDT",
        "USDSUSDT",
        "USDSBUSDT",
        "SUSDUSDT",
        "DAIUSDT",
    }
)

CRYPTO_ASSET_DERIVS_BLOCK_NAME: str = "crypto_asset_derivs_v14"
CRYPTO_ASSET_DERIVS_FEATURE_NAMES: tuple[str, ...] = (
    "crypto_funding_carry_z21",
    "crypto_funding_crowding_flag",
    "crypto_oi_momentum_21d",
    "crypto_perp_spot_basis_pct",
    "crypto_prem_index_z30",
    "crypto_toptrader_ls_log",
    "crypto_taker_ls_vol_ratio_log",
    "crypto_rv_1h_jump_ratio",
)
CRYPTO_ASSET_DERIVS_NUM_FEATURES: int = len(CRYPTO_ASSET_DERIVS_FEATURE_NAMES)
assert CRYPTO_ASSET_DERIVS_NUM_FEATURES == 8

CRYPTO_TRAJ_SLICES_BY_MARKET: dict[str, int] = {
    "US": 13,
    "CN": 8,
    "CRYPTO": 12,
}

CRYPTO_EXPECTED_BARS_PER_TF: dict[str, float] = {
    "1m": 1440.0,
    "5m": 288.0,
    "15m": 96.0,
    "30m": 48.0,
    "1h": 24.0,
    "4h": 6.0,
    "1d": 1.0,
    "1w": 7.0,
    "1mo": 30.0,
    "1y": 365.0,
}

_SQRT_4LN2: float = math.sqrt(4.0 * math.log(2.0))
_HALF_PI: float = 0.5 * math.pi
_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)


def is_usd_pegged_stablecoin(symbol: str) -> bool:
    """Return True for pure USD-pegged stablecoins (excluding depegged UST/USTC)."""
    return str(symbol).strip().upper() in USD_PEGGED_STABLECOINS


def is_tradable_crypto_symbol(symbol: str, *, exclude_usd_stables: bool = True) -> bool:
    """Return True iff symbol is a real non-leveraged (and optionally non-USD-stable) coin."""
    sym = str(symbol).strip().upper()
    if not sym:
        return False
    if is_leveraged_token(sym):
        return False
    if exclude_usd_stables and is_usd_pegged_stablecoin(sym):
        return False
    return True


def resolve_perp_to_spot_alias(perp_symbol: str, spot_symbols: set[str] | frozenset[str]) -> str:
    """Map Binance ``1000<COIN>USDT`` perpetuals onto ``<COIN>USDT`` when the spot pair exists.

    Prevents double-counting coins like ``1000SHIBUSDT``/``SHIBUSDT`` or ``1000PEPEUSDT``/
    ``PEPEUSDT`` while letting their perpetual funding/OI/basis/L-S attach cleanly to the spot
    asset row. Truly distinct UM-perp-only contracts (e.g., ``1000RATSUSDT``, ``BSVUSDT``,
    ``KASUSDT``) retain their own canonical ticker.
    """
    sym = str(perp_symbol).strip().upper()
    if sym in spot_symbols:
        return sym
    if sym.startswith("1000") and len(sym) > 4:
        base = sym[4:]
        if base in spot_symbols:
            return base
    return sym


def session_close_cutoff_utc_ms_unified(
    market: Literal["US", "CN", "CRYPTO"] | str,
    epoch_days: np.ndarray | Sequence[int],
    *,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> np.ndarray:
    """Return exact strictly-causal UTC close cutoff (epoch ms) for ``US``, ``CN``, or ``CRYPTO``.

    * ``US``: ``16:00 America/New_York`` (DST-aware, ``13:00 ET`` on NYSE early closes).
    * ``CN``: ``15:00 Asia/Shanghai`` == ``07:00:00.000 UTC`` year-round.
    * ``CRYPTO``: ``00:00:00.000 UTC`` of ``d + 1`` (so all bars of UTC day ``d`` with
      ``bar_end_ts_ms <= d*86400000 + 86399999 < cutoff(d)`` belong strictly to session ``d``).
    """
    mkt = str(market).strip().upper()
    days = np.asarray(epoch_days, dtype=np.int64)
    if days.ndim != 1:
        raise ValueError(f"epoch_days must be 1-D; got shape {days.shape}")
    assert_pre2024_days(days, f"{mkt} unified cutoff epoch_days")
    if mkt in ("US", "CN"):
        return session_close_cutoff_utc_ms(
            mkt,
            days,
            dst_aware=dst_aware,
            respect_us_early_close=respect_us_early_close,
        )
    if mkt == "CRYPTO":
        return (days + 1) * MS_PER_DAY
    raise ValueError(f"unsupported market {market!r}; expected 'US', 'CN', or 'CRYPTO'")


@dataclass(frozen=True)
class UnifiedCryptoPanel:
    """Strictly causal per-coin crypto panel aligned to a target market's ``session_epochs``.

    Every array has leading shape ``[T, N_c]`` (with ``T = len(session_epochs)``,
    ``N_c = len(symbols)``) and aggregates ONLY observations strictly before
    ``session_close_cutoff_utc_ms_unified(market, session_epochs[t])`` inside each trailing 24h
    bucket ``[cutoff(t) - 24h, cutoff(t))``.
    """

    market: str
    session_epochs: np.ndarray  # int64 [T]
    symbols: tuple[str, ...]  # length N_c
    # Primary OHLCV + microstructure [T, N_c] float64 (NaN where unobserved)
    open_p: np.ndarray
    high_p: np.ndarray
    low_p: np.ndarray
    close_p: np.ndarray
    base_vol: np.ndarray
    quote_vol: np.ndarray  # USD dollar volume
    taker_buy_qv: np.ndarray
    rv_1h: np.ndarray  # sqrt(sum(lr_1h^2)) inside 24h bucket
    bpv_1h: np.ndarray  # (pi/2) * sum(|lr_k| * |lr_{k-1}|) inside 24h bucket
    n_1h_bars: np.ndarray  # int16 [T, N_c]
    source_code: np.ndarray  # int8: -1 missing, 0 v11_daily, 1 spot_1h, 2 um_perp_1h
    # Per-coin perpetual & derivatives [T, N_c] float64 (NaN where unobserved)
    perp_close: np.ndarray
    perp_funding_24h: np.ndarray  # unscaled 24h funding sum
    prem_index_close: np.ndarray  # UM premium index close
    oi_value: np.ndarray  # USD open interest value
    toptrader_ls_pos: np.ndarray  # top-trader long/short position ratio
    taker_ls_vol_ratio: np.ndarray  # perp taker buy/sell volume ratio
    # Hourly bar stream strictly inside [cutoff(t) - 24h, cutoff(t)) for 10TF & Traj
    hourly_bars: Mapping[str, np.ndarray]  # keys: si, ti, ts_ms, o, h, l, c, v, qv
    metadata: Mapping[str, Any]

    @property
    def n_sessions(self) -> int:
        return int(self.session_epochs.size)

    @property
    def n_assets(self) -> int:
        return len(self.symbols)


def _assign_session_24h_buckets(
    ts_ms: np.ndarray,
    cutoffs_ms: np.ndarray,
    *,
    strict_less: bool = True,
) -> np.ndarray:
    """Map each timestamp to session index ``t`` iff ``cutoff(t) - 24h <= ts < cutoff(t)``.

    For ``strict_less=False`` (funding prints), allows ``cutoff(t) - 24h < ts <= cutoff(t)``.
    Returns ``-1`` for timestamps outside any session's 24h window.
    """
    if ts_ms.size == 0 or cutoffs_ms.size == 0:
        return np.zeros(ts_ms.size, dtype=np.int64) - 1
    side = "right" if strict_less else "left"
    idx = np.searchsorted(cutoffs_ms, ts_ms, side=side)
    in_rng = (idx >= 0) & (idx < cutoffs_ms.size)
    out = np.full(ts_ms.size, -1, dtype=np.int64)
    if not bool(in_rng.any()):
        return out
    sel = np.nonzero(in_rng)[0]
    hi = cutoffs_ms[idx[sel]]
    lo = hi - MS_PER_DAY
    t_s = ts_ms[sel]
    ok = (t_s >= lo) & (t_s < hi) if strict_less else (t_s > lo) & (t_s <= hi)
    out[sel[ok]] = idx[sel[ok]]
    return out


def _pivot_ohlcv_arrays_to_sessions(
    *,
    symbols_arr: np.ndarray,
    bar_start_ms: np.ndarray,
    bar_end_ms: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    base_vol: np.ndarray,
    quote_vol: np.ndarray,
    taker_buy_qv: np.ndarray | None,
    sym_to_col: Mapping[str, int],
    n_cols: int | None = None,
    cutoffs_ms: np.ndarray,
    is_hourly: bool,
    collect_hourly: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
    """Aggregate bars strictly into ``[cutoff(t) - 24h, cutoff(t))`` session buckets."""
    n_t = int(cutoffs_ms.size)
    n_s = int(n_cols) if n_cols is not None else (max(sym_to_col.values()) + 1 if sym_to_col else 0)
    shape = (n_t, n_s)
    res: dict[str, np.ndarray] = {
        "open": np.full(shape, np.nan, dtype=np.float64),
        "high": np.full(shape, np.nan, dtype=np.float64),
        "low": np.full(shape, np.nan, dtype=np.float64),
        "close": np.full(shape, np.nan, dtype=np.float64),
        "base_vol": np.full(shape, np.nan, dtype=np.float64),
        "quote_vol": np.full(shape, np.nan, dtype=np.float64),
        "taker_buy_qv": np.full(shape, np.nan, dtype=np.float64),
        "rv_1h": np.full(shape, np.nan, dtype=np.float64),
        "bpv_1h": np.full(shape, np.nan, dtype=np.float64),
        "n_bars": np.zeros(shape, dtype=np.int16),
    }
    empty_hb: dict[str, np.ndarray] | None = (
        {
            "si": np.zeros(0, dtype=np.int32),
            "ti": np.zeros(0, dtype=np.int32),
            "ts_ms": np.zeros(0, dtype=np.int64),
            "o": np.zeros(0, dtype=np.float64),
            "h": np.zeros(0, dtype=np.float64),
            "l": np.zeros(0, dtype=np.float64),
            "c": np.zeros(0, dtype=np.float64),
            "v": np.zeros(0, dtype=np.float64),
            "qv": np.zeros(0, dtype=np.float64),
        }
        if collect_hourly
        else None
    )
    if symbols_arr.size == 0 or n_t == 0 or n_s == 0:
        return res, empty_hb

    if int(bar_end_ms.max()) >= SEAL_UTC_MS or int(bar_start_ms.max()) >= SEAL_UTC_MS:
        raise SealViolationError("2024 seal violation in crypto OHLCV bars")

    b_idx = _assign_session_24h_buckets(bar_end_ms, cutoffs_ms, strict_less=True)
    keep = (
        (b_idx >= 0)
        & np.isfinite(close_p)
        & (close_p > 0.0)
        & np.isfinite(high_p)
        & (high_p > 0.0)
        & np.isfinite(low_p)
        & (low_p > 0.0)
    )
    if not bool(keep.any()):
        return res, empty_hb

    cols_all = np.fromiter(
        (sym_to_col.get(str(s).strip().upper(), -1) for s in symbols_arr[keep]),
        dtype=np.int64,
        count=int(keep.sum()),
    )
    in_u = cols_all >= 0
    if not bool(in_u.any()):
        return res, empty_hb

    sel = np.nonzero(keep)[0][in_u]
    rows = b_idx[sel]
    cols = cols_all[in_u]
    ts = bar_end_ms[sel]
    op = np.where(np.isfinite(open_p[sel]) & (open_p[sel] > 0.0), open_p[sel], close_p[sel]).astype(
        np.float64
    )
    hi = high_p[sel].astype(np.float64, copy=False)
    lo = low_p[sel].astype(np.float64, copy=False)
    cl = close_p[sel].astype(np.float64, copy=False)
    bv = np.where(np.isfinite(base_vol[sel]) & (base_vol[sel] >= 0.0), base_vol[sel], 0.0).astype(
        np.float64
    )
    qv = np.where(
        np.isfinite(quote_vol[sel]) & (quote_vol[sel] >= 0.0), quote_vol[sel], bv * cl
    ).astype(np.float64)
    tb = (
        np.where(
            np.isfinite(taker_buy_qv[sel]) & (taker_buy_qv[sel] >= 0.0),
            taker_buy_qv[sel],
            np.nan,
        )
        if taker_buy_qv is not None
        else np.full(sel.size, np.nan, dtype=np.float64)
    )

    order = np.lexsort((ts, rows, cols))
    rows, cols, ts = rows[order], cols[order], ts[order]
    op, hi, lo, cl, bv, qv, tb = (
        op[order],
        hi[order],
        lo[order],
        cl[order],
        bv[order],
        qv[order],
        tb[order],
    )

    key = cols * n_t + rows
    starts = np.concatenate(([0], np.flatnonzero(key[1:] != key[:-1]) + 1))
    ends = np.concatenate((starts[1:], [key.size]))
    u_rows = rows[starts]
    u_cols = cols[starts]

    res["open"][u_rows, u_cols] = op[starts]
    res["close"][u_rows, u_cols] = cl[ends - 1]
    res["high"][u_rows, u_cols] = np.maximum.reduceat(hi, starts)
    res["low"][u_rows, u_cols] = np.minimum.reduceat(lo, starts)
    res["base_vol"][u_rows, u_cols] = np.add.reduceat(bv, starts)
    res["quote_vol"][u_rows, u_cols] = np.add.reduceat(qv, starts)
    res["n_bars"][u_rows, u_cols] = np.minimum(ends - starts, 32767).astype(np.int16)

    tb_ok = np.isfinite(tb)
    tb_cnt = np.add.reduceat(tb_ok.astype(np.int64), starts)
    tb_sum = np.add.reduceat(np.where(tb_ok, tb, 0.0), starts)
    has_tb = tb_cnt > 0
    res["taker_buy_qv"][u_rows[has_tb], u_cols[has_tb]] = tb_sum[has_tb]

    if is_hourly:
        # 9A-P1-6: Apply symmetric _MIN_VALID_CRYPTO_PX floor (1e-30) on both numerator &
        # denominator so valid low-priced coins (1e-15..2e-15) never hit artificial 1e-12 clamps!
        cl_safe = np.maximum(cl, _MIN_VALID_CRYPTO_PX)
        op_safe = np.maximum(op, _MIN_VALID_CRYPTO_PX)
        bar_lr = np.clip(np.log(cl_safe / op_safe), -1.0, 1.0)
        same_g = np.zeros(key.size, dtype=bool)
        same_g[1:] = key[1:] == key[:-1]
        cc_lr = np.zeros(key.size, dtype=np.float64)
        cc_lr[1:] = np.where(
            same_g[1:], np.clip(np.log(cl_safe[1:] / cl_safe[:-1]), -1.0, 1.0), 0.0
        )
        n_in = ends - starts
        rv_sq_cc = np.add.reduceat(cc_lr * cc_lr, starts)
        rv_sq_co = np.add.reduceat(bar_lr * bar_lr, starts)
        rv_sq = np.where(n_in >= 2, np.maximum(rv_sq_cc, 0.0), np.maximum(rv_sq_co, 0.0))
        res["rv_1h"][u_rows, u_cols] = np.sqrt(rv_sq)

        # Intraday 1h Bipower Variation: (pi/2) * sum(|r_k| * |r_{k-1}|) inside same bucket
        abs_co = np.abs(bar_lr)
        bpv_pair = np.zeros(key.size, dtype=np.float64)
        bpv_pair[1:] = np.where(same_g[1:], abs_co[1:] * abs_co[:-1], 0.0)
        bpv_sum = _HALF_PI * np.add.reduceat(bpv_pair, starts)
        res["bpv_1h"][u_rows, u_cols] = np.where(n_in >= 3, bpv_sum, rv_sq)

    hb_out: dict[str, np.ndarray] | None = None
    if collect_hourly:
        hb_out = {
            "si": rows.astype(np.int32),
            "ti": cols.astype(np.int32),
            "ts_ms": ts.astype(np.int64),
            "o": op,
            "h": hi,
            "l": lo,
            "c": cl,
            "v": bv,
            "qv": qv,
        }
    return res, hb_out


def build_unified_crypto_panel_from_arrays(
    *,
    market: Literal["US", "CN", "CRYPTO"] | str,
    session_epochs: np.ndarray | Sequence[int],
    spot_1h: Mapping[str, np.ndarray] | None = None,
    spot_v11_1d: Mapping[str, np.ndarray] | None = None,
    perp_1h: Mapping[str, np.ndarray] | None = None,
    funding: Mapping[str, np.ndarray] | None = None,
    derivs_prem: Mapping[str, np.ndarray] | None = None,
    derivs_metrics: Mapping[str, np.ndarray] | None = None,
    exclude_usd_stables: bool = True,
    include_um_perp_only: bool = True,
    existing_equity_tickers: Sequence[str] | None = None,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> UnifiedCryptoPanel:
    """Build a strictly causal ``UnifiedCryptoPanel`` from in-memory arrays (0% synthetic).

    Enforces:
      * Strict ``< 2024-01-01`` seal on ``session_epochs`` and every bar/funding/metric timestamp.
      * Exact ``431``-style universe hygiene (excludes leveraged tokens + optional 10 USD-pegged
        stablecoins; maps ``1000*`` perp aliases to their underlying spot coins; keeps truly
        distinct UM-perp-only coins when ``include_um_perp_only=True``).
      * Zero ticker collisions with ``existing_equity_tickers``.
    """
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    assert_pre2024_days(se, f"unified crypto panel {mkt}")
    cutoffs_ms = session_close_cutoff_utc_ms_unified(
        mkt, se, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )

    # 1. Discover survivorship-free non-leveraged (and non-USD-stable) spot symbols
    spot_set: set[str] = set()
    lev_dropped: set[str] = set()
    stable_dropped: set[str] = set()
    for src in (spot_1h, spot_v11_1d):
        if src is not None and len(src["symbol"]):
            for raw_s in np.unique(np.asarray(src["symbol"]).astype(str)).tolist():
                su = raw_s.strip().upper()
                if is_leveraged_token(su):
                    lev_dropped.add(su)
                elif exclude_usd_stables and is_usd_pegged_stablecoin(su):
                    stable_dropped.add(su)
                elif su:
                    spot_set.add(su)

    # 2. Discover UM perp symbols; resolve 1000* aliases to spot without duplicating assets
    perp_only_set: set[str] = set()
    perp_alias_map: dict[str, str] = {}
    for src in (perp_1h, funding, derivs_prem, derivs_metrics):
        if src is not None and len(src["symbol"]):
            for raw_s in np.unique(np.asarray(src["symbol"]).astype(str)).tolist():
                su = raw_s.strip().upper()
                if not is_tradable_crypto_symbol(su, exclude_usd_stables=exclude_usd_stables):
                    continue
                target = resolve_perp_to_spot_alias(su, spot_set)
                if target in spot_set:
                    perp_alias_map[su] = target
                elif include_um_perp_only and src is perp_1h:
                    perp_only_set.add(su)
                    perp_alias_map[su] = su
    # Map funding/derivs for UM-perp-only symbols too
    for src in (funding, derivs_prem, derivs_metrics):
        if src is not None and len(src["symbol"]):
            for raw_s in np.unique(np.asarray(src["symbol"]).astype(str)).tolist():
                su = raw_s.strip().upper()
                if su in perp_only_set:
                    perp_alias_map[su] = su

    symbols = tuple(sorted(spot_set | perp_only_set))
    if existing_equity_tickers is not None:
        eq_set = {str(t).strip().upper() for t in existing_equity_tickers}
        collisions = sorted(set(symbols) & eq_set)
        if collisions:
            raise ValueError(f"crypto/equity ticker collision detected: {collisions[:10]}")

    sym_to_col = {s: i for i, s in enumerate(symbols)}
    n_t, n_c = int(se.size), len(symbols)
    shape = (n_t, n_c)

    open_p = np.full(shape, np.nan, dtype=np.float64)
    high_p = np.full(shape, np.nan, dtype=np.float64)
    low_p = np.full(shape, np.nan, dtype=np.float64)
    close_p = np.full(shape, np.nan, dtype=np.float64)
    base_vol = np.full(shape, np.nan, dtype=np.float64)
    quote_vol = np.full(shape, np.nan, dtype=np.float64)
    taker_buy_qv = np.full(shape, np.nan, dtype=np.float64)
    rv_1h = np.full(shape, np.nan, dtype=np.float64)
    bpv_1h = np.full(shape, np.nan, dtype=np.float64)
    n_1h_bars = np.zeros(shape, dtype=np.int16)
    source_code = np.full(shape, -1, dtype=np.int8)

    # Layer 0: Pre-Binance v11 daily baseline (source_code = 0)
    if spot_v11_1d is not None and len(spot_v11_1d["symbol"]) and n_c > 0:
        r0, _ = _pivot_ohlcv_arrays_to_sessions(
            symbols_arr=np.asarray(spot_v11_1d["symbol"]),
            bar_start_ms=np.asarray(spot_v11_1d["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(spot_v11_1d["bar_end_ts_ms"], dtype=np.int64),
            open_p=np.asarray(spot_v11_1d["open"], dtype=np.float64),
            high_p=np.asarray(spot_v11_1d["high"], dtype=np.float64),
            low_p=np.asarray(spot_v11_1d["low"], dtype=np.float64),
            close_p=np.asarray(spot_v11_1d["close"], dtype=np.float64),
            base_vol=np.asarray(spot_v11_1d["volume"], dtype=np.float64),
            quote_vol=np.asarray(spot_v11_1d["quote_volume"], dtype=np.float64),
            taker_buy_qv=(
                np.asarray(spot_v11_1d["taker_buy_quote_volume"], dtype=np.float64)
                if "taker_buy_quote_volume" in spot_v11_1d
                else None
            ),
            sym_to_col=sym_to_col,
            cutoffs_ms=cutoffs_ms,
            is_hourly=False,
            collect_hourly=False,
        )
        ok0 = np.isfinite(r0["close"])
        open_p[ok0] = r0["open"][ok0]
        high_p[ok0] = r0["high"][ok0]
        low_p[ok0] = r0["low"][ok0]
        close_p[ok0] = r0["close"][ok0]
        base_vol[ok0] = r0["base_vol"][ok0]
        quote_vol[ok0] = r0["quote_vol"][ok0]
        taker_buy_qv[ok0] = r0["taker_buy_qv"][ok0]
        source_code[ok0] = 0

    # Layer 1: Survivorship-free Binance spot 1h (source_code = 1; overrides v11 where observed)
    hb_parts: list[dict[str, np.ndarray]] = []
    if spot_1h is not None and len(spot_1h["symbol"]) and n_c > 0:
        r1, hb1 = _pivot_ohlcv_arrays_to_sessions(
            symbols_arr=np.asarray(spot_1h["symbol"]),
            bar_start_ms=np.asarray(spot_1h["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(spot_1h["bar_end_ts_ms"], dtype=np.int64),
            open_p=np.asarray(spot_1h["open"], dtype=np.float64),
            high_p=np.asarray(spot_1h["high"], dtype=np.float64),
            low_p=np.asarray(spot_1h["low"], dtype=np.float64),
            close_p=np.asarray(spot_1h["close"], dtype=np.float64),
            base_vol=np.asarray(spot_1h["volume"], dtype=np.float64),
            quote_vol=np.asarray(spot_1h["quote_volume"], dtype=np.float64),
            taker_buy_qv=(
                np.asarray(spot_1h["taker_buy_quote_volume"], dtype=np.float64)
                if "taker_buy_quote_volume" in spot_1h
                else None
            ),
            sym_to_col=sym_to_col,
            cutoffs_ms=cutoffs_ms,
            is_hourly=True,
            collect_hourly=True,
        )
        ok1 = np.isfinite(r1["close"])
        open_p[ok1] = r1["open"][ok1]
        high_p[ok1] = r1["high"][ok1]
        low_p[ok1] = r1["low"][ok1]
        close_p[ok1] = r1["close"][ok1]
        base_vol[ok1] = r1["base_vol"][ok1]
        quote_vol[ok1] = r1["quote_vol"][ok1]
        taker_buy_qv[ok1] = r1["taker_buy_qv"][ok1]
        rv_1h[ok1] = r1["rv_1h"][ok1]
        bpv_1h[ok1] = r1["bpv_1h"][ok1]
        n_1h_bars[ok1] = r1["n_bars"][ok1]
        source_code[ok1] = 1
        if hb1 is not None and hb1["si"].size:
            hb_parts.append(hb1)

    # Layer 2: UM perpetual 1h (populates perp_close for all matched coins + OHLCV for UM-perp-only)
    perp_close = np.full(shape, np.nan, dtype=np.float64)
    if perp_1h is not None and len(perp_1h["symbol"]) and n_c > 0:
        perp_sym_to_col = {
            ps: sym_to_col[dst] for ps, dst in perp_alias_map.items() if dst in sym_to_col
        }
        # Scale 1000* perp prices by 1e-3 when attaching perp_close onto spot (exact spot basis)
        raw_p_syms = np.asarray(perp_1h["symbol"]).astype(str)
        is_1000_alias = np.array(
            [
                s.strip().upper().startswith("1000")
                and perp_alias_map.get(s.strip().upper(), "") != s.strip().upper()
                for s in raw_p_syms
            ],
            dtype=bool,
        )
        px_scale = np.where(is_1000_alias, 1e-3, 1.0)
        p_o = np.asarray(perp_1h["open"], dtype=np.float64) * px_scale
        p_h = np.asarray(perp_1h["high"], dtype=np.float64) * px_scale
        p_l = np.asarray(perp_1h["low"], dtype=np.float64) * px_scale
        p_c = np.asarray(perp_1h["close"], dtype=np.float64) * px_scale
        p_v = np.asarray(perp_1h["volume"], dtype=np.float64) / px_scale
        p_qv = np.asarray(perp_1h["quote_volume"], dtype=np.float64)
        p_tb = (
            np.asarray(perp_1h["taker_buy_quote_volume"], dtype=np.float64)
            if "taker_buy_quote_volume" in perp_1h
            else None
        )
        rp, hbp = _pivot_ohlcv_arrays_to_sessions(
            symbols_arr=raw_p_syms,
            bar_start_ms=np.asarray(perp_1h["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(perp_1h["bar_end_ts_ms"], dtype=np.int64),
            open_p=p_o,
            high_p=p_h,
            low_p=p_l,
            close_p=p_c,
            base_vol=p_v,
            quote_vol=p_qv,
            taker_buy_qv=p_tb,
            sym_to_col=perp_sym_to_col,
            n_cols=n_c,
            cutoffs_ms=cutoffs_ms,
            is_hourly=True,
            collect_hourly=bool(perp_only_set),
        )
        perp_close = rp["close"]
        if perp_only_set:
            po_cols = np.array([sym_to_col[s] for s in sorted(perp_only_set)], dtype=np.int64)
            po_mask = np.zeros(n_c, dtype=bool)
            po_mask[po_cols] = True
            ok_po = np.isfinite(rp["close"]) & po_mask[None, :] & (source_code < 0)
            open_p[ok_po] = rp["open"][ok_po]
            high_p[ok_po] = rp["high"][ok_po]
            low_p[ok_po] = rp["low"][ok_po]
            close_p[ok_po] = rp["close"][ok_po]
            base_vol[ok_po] = rp["base_vol"][ok_po]
            quote_vol[ok_po] = rp["quote_vol"][ok_po]
            taker_buy_qv[ok_po] = rp["taker_buy_qv"][ok_po]
            rv_1h[ok_po] = rp["rv_1h"][ok_po]
            bpv_1h[ok_po] = rp["bpv_1h"][ok_po]
            n_1h_bars[ok_po] = rp["n_bars"][ok_po]
            source_code[ok_po] = 2
            if hbp is not None and hbp["si"].size:
                keep_po = po_mask[hbp["ti"]]
                if bool(keep_po.any()):
                    hb_parts.append({k: v[keep_po] for k, v in hbp.items()})

    if hb_parts:
        hourly_bars = {k: np.concatenate([p[k] for p in hb_parts], axis=0) for k in hb_parts[0]}
        ord_hb = np.lexsort((hourly_bars["ts_ms"], hourly_bars["si"], hourly_bars["ti"]))
        hourly_bars = {k: v[ord_hb] for k, v in hourly_bars.items()}
    else:
        hourly_bars = {
            "si": np.zeros(0, dtype=np.int32),
            "ti": np.zeros(0, dtype=np.int32),
            "ts_ms": np.zeros(0, dtype=np.int64),
            "o": np.zeros(0, dtype=np.float64),
            "h": np.zeros(0, dtype=np.float64),
            "l": np.zeros(0, dtype=np.float64),
            "c": np.zeros(0, dtype=np.float64),
            "v": np.zeros(0, dtype=np.float64),
            "qv": np.zeros(0, dtype=np.float64),
        }

    # Layer 3: Per-coin 24h cumulative funding prints (funding_ts_ms <= cutoff_ms)
    perp_funding_24h = np.full(shape, np.nan, dtype=np.float64)
    if funding is not None and len(funding["symbol"]) and n_c > 0:
        f_ts = np.asarray(funding["funding_ts_ms"], dtype=np.int64)
        if f_ts.size and int(f_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in crypto funding prints")
        f_sym = np.asarray(funding["symbol"]).astype(str)
        f_rate = np.asarray(funding["funding_rate"], dtype=np.float64)
        f_b = _assign_session_24h_buckets(f_ts, cutoffs_ms, strict_less=False)
        f_ok = (f_b >= 0) & np.isfinite(f_rate)
        if bool(f_ok.any()):
            f_cols = np.fromiter(
                (
                    sym_to_col.get(perp_alias_map.get(s.strip().upper(), ""), -1)
                    for s in f_sym[f_ok]
                ),
                dtype=np.int64,
                count=int(f_ok.sum()),
            )
            in_p = f_cols >= 0
            if bool(in_p.any()):
                rs = f_b[f_ok][in_p]
                cs = f_cols[in_p]
                vs = f_rate[f_ok][in_p]
                f_sum = np.zeros(shape, dtype=np.float64)
                f_cnt = np.zeros(shape, dtype=np.int64)
                np.add.at(f_sum, (rs, cs), vs)
                np.add.at(f_cnt, (rs, cs), 1)
                perp_funding_24h = np.where(f_cnt > 0, f_sum, np.nan)

    # Layer 4: Per-coin UM premium index close (close_time_ms < cutoff_ms)
    prem_index_close = np.full(shape, np.nan, dtype=np.float64)
    if derivs_prem is not None and len(derivs_prem["symbol"]) and n_c > 0:
        p_ts = np.asarray(derivs_prem["close_time_ms"], dtype=np.int64)
        if p_ts.size and int(p_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in binance_derivs premiumIndex")
        p_sym = np.asarray(derivs_prem["symbol"]).astype(str)
        p_cls = np.asarray(derivs_prem["close"], dtype=np.float64)
        p_b = _assign_session_24h_buckets(p_ts, cutoffs_ms, strict_less=True)
        p_ok = (p_b >= 0) & np.isfinite(p_cls)
        if bool(p_ok.any()):
            p_cols = np.fromiter(
                (
                    sym_to_col.get(perp_alias_map.get(s.strip().upper(), ""), -1)
                    for s in p_sym[p_ok]
                ),
                dtype=np.int64,
                count=int(p_ok.sum()),
            )
            in_p = p_cols >= 0
            if bool(in_p.any()):
                sel = np.nonzero(p_ok)[0][in_p]
                sb, sc, st, sv = p_b[sel], p_cols[in_p], p_ts[sel], p_cls[sel]
                ord_p = np.lexsort((st, sb, sc))
                sb, sc, sv = sb[ord_p], sc[ord_p], sv[ord_p]
                kp = sc * n_t + sb
                ends_p = np.concatenate((np.flatnonzero(kp[1:] != kp[:-1]), [kp.size - 1]))
                prem_index_close[sb[ends_p], sc[ends_p]] = sv[ends_p]

    # Layer 5: Per-coin UM metrics (OI value, top-trader L/S pos, taker L/S vol ratio)
    oi_value = np.full(shape, np.nan, dtype=np.float64)
    toptrader_ls_pos = np.full(shape, np.nan, dtype=np.float64)
    taker_ls_vol_ratio = np.full(shape, np.nan, dtype=np.float64)
    if derivs_metrics is not None and len(derivs_metrics["symbol"]) and n_c > 0:
        m_ts = np.asarray(derivs_metrics["ts_end_ms"], dtype=np.int64)
        if m_ts.size and int(m_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in binance_derivs metrics")
        m_sym = np.asarray(derivs_metrics["symbol"]).astype(str)
        m_oi = np.asarray(derivs_metrics["open_interest_value"], dtype=np.float64)
        m_tt = np.asarray(derivs_metrics["toptrader_ls_pos"], dtype=np.float64)
        m_tk = np.asarray(derivs_metrics["taker_ls_vol_ratio"], dtype=np.float64)
        m_b = _assign_session_24h_buckets(m_ts, cutoffs_ms, strict_less=True)
        m_ok = m_b >= 0
        if bool(m_ok.any()):
            m_cols = np.fromiter(
                (
                    sym_to_col.get(perp_alias_map.get(s.strip().upper(), ""), -1)
                    for s in m_sym[m_ok]
                ),
                dtype=np.int64,
                count=int(m_ok.sum()),
            )
            in_m = m_cols >= 0
            if bool(in_m.any()):
                sel = np.nonzero(m_ok)[0][in_m]
                sb, sc, st = m_b[sel], m_cols[in_m], m_ts[sel]
                ord_m = np.lexsort((st, sb, sc))
                sel, sb, sc = sel[ord_m], sb[ord_m], sc[ord_m]
                km = sc * n_t + sb
                ends_m = np.concatenate((np.flatnonzero(km[1:] != km[:-1]), [km.size - 1]))
                e_sel = sel[ends_m]
                oi_value[sb[ends_m], sc[ends_m]] = m_oi[e_sel]
                toptrader_ls_pos[sb[ends_m], sc[ends_m]] = m_tt[e_sel]
                taker_ls_vol_ratio[sb[ends_m], sc[ends_m]] = m_tk[e_sel]

    return UnifiedCryptoPanel(
        market=mkt,
        session_epochs=se.copy(),
        symbols=symbols,
        open_p=open_p,
        high_p=high_p,
        low_p=low_p,
        close_p=close_p,
        base_vol=base_vol,
        quote_vol=quote_vol,
        taker_buy_qv=taker_buy_qv,
        rv_1h=rv_1h,
        bpv_1h=bpv_1h,
        n_1h_bars=n_1h_bars,
        source_code=source_code,
        perp_close=perp_close,
        perp_funding_24h=perp_funding_24h,
        prem_index_close=prem_index_close,
        oi_value=oi_value,
        toptrader_ls_pos=toptrader_ls_pos,
        taker_ls_vol_ratio=taker_ls_vol_ratio,
        hourly_bars=hourly_bars,
        metadata={
            "market": mkt,
            "n_symbols": n_c,
            "n_spot_symbols": len(spot_set),
            "n_um_perp_only_symbols": len(perp_only_set),
            "um_perp_only_symbols": sorted(perp_only_set),
            "n_1000x_aliases": sum(1 for k, v in perp_alias_map.items() if k != v),
            "leveraged_tokens_excluded": sorted(lev_dropped),
            "usd_stables_excluded": sorted(stable_dropped),
            "exclude_usd_stables": bool(exclude_usd_stables),
            "include_um_perp_only": bool(include_um_perp_only),
            "dst_aware": bool(dst_aware),
            "respect_us_early_close": bool(respect_us_early_close),
        },
    )


def _sql_str(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def load_unified_crypto_panel(
    market: Literal["US", "CN", "CRYPTO"] | str,
    session_epochs: np.ndarray | Sequence[int],
    *,
    binance_vision_dir: Path | str,
    v11_crypto_daily_path: Path | str | None = None,
    v11_manifest_path: Path | str | None = None,
    v11_crypto_funding_path: Path | str | None = None,
    binance_derivs_dir: Path | str | None = None,
    exclude_usd_stables: bool = True,
    include_um_perp_only: bool = True,
    existing_equity_tickers: Sequence[str] | None = None,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
    threads: int = 8,
) -> UnifiedCryptoPanel:
    """Fast DuckDB loader aligning all on-disk pre-2024 crypto sources to ``session_epochs``."""
    mkt = str(market).strip().upper()
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, f"load_unified_crypto_panel {mkt}")
    cutoffs_ms = session_close_cutoff_utc_ms_unified(
        mkt, se, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )

    bv_root = refuse_sealed_path(binance_vision_dir)
    derived = bv_root / "derived" if (bv_root / "derived").is_dir() else bv_root
    spot_1h_p = derived / "spot_klines_1h_pre2024.parquet"
    spot_1d_p = derived / "spot_klines_1d_pre2024.parquet"
    perp_1h_p = derived / "um_klines_1h_pre2024.parquet"
    fund_bv_p = derived / "um_funding_pre2024.parquet"
    if not spot_1h_p.is_file():
        raise FileNotFoundError(f"missing survivorship-free spot 1h parquet: {spot_1h_p}")

    v11_d_p = refuse_sealed_path(v11_crypto_daily_path) if v11_crypto_daily_path else None
    v11_m_p = refuse_sealed_path(v11_manifest_path) if v11_manifest_path else None
    v11_f_p = refuse_sealed_path(v11_crypto_funding_path) if v11_crypto_funding_path else None
    derivs_root = refuse_sealed_path(binance_derivs_dir) if binance_derivs_dir else None

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute("SET enable_progress_bar=false")
    try:
        # 1. Discover exact survivorship-free universe (P0-1 + 5A-P0-2: union spot 1h + spot 1d +
        #    shared canonical resolve_v11_spot_symbols BEFORE fixing perp_only_set, matching
        #    discover_binance_um_perp_only_symbols 1:1 so zero spot/V11/UM symbols ever diverge!)
        from mars_titan.v15.contracts.asset_uid import (
            discover_binance_um_perp_only_symbols,
            resolve_v11_spot_symbols,
        )

        spot_raw = [
            str(r[0]).strip().upper()
            for r in con.execute(
                f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(spot_1h_p)})"
            ).fetchall()
        ]
        if spot_1d_p.is_file():
            spot_1d_raw = [
                str(r[0]).strip().upper()
                for r in con.execute(
                    f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(spot_1d_p)})"
                ).fetchall()
            ]
            spot_raw = sorted(set(spot_raw) | set(spot_1d_raw))
        v11_spot_syms, v11_eff_p = resolve_v11_spot_symbols(
            v11_crypto_daily_path=v11_d_p,
            v11_manifest_path=v11_m_p,
        )
        if v11_eff_p is not None:
            v11_d_p = refuse_sealed_path(v11_eff_p)
        if v11_spot_syms:
            spot_raw = sorted(set(spot_raw) | set(v11_spot_syms))
        spot_set = {
            s
            for s in spot_raw
            if is_tradable_crypto_symbol(s, exclude_usd_stables=exclude_usd_stables)
        }
        lev_dropped = sorted(s for s in spot_raw if is_leveraged_token(s))
        stable_dropped = sorted(
            s for s in spot_raw if exclude_usd_stables and is_usd_pegged_stablecoin(s)
        )
        perp_only_set: set[str] = set()
        perp_alias_map: dict[str, str] = {}
        if perp_1h_p.is_file():
            perp_raw = [
                str(r[0]).strip().upper()
                for r in con.execute(
                    f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(perp_1h_p)})"
                ).fetchall()
            ]
            tradable_perps = [
                s
                for s in perp_raw
                if is_tradable_crypto_symbol(s, exclude_usd_stables=exclude_usd_stables)
            ]
            # 5A-P0-2: Share canonical spot+V11+UM perp-only classification with asset_uid.py!
            canonical_perp_only = discover_binance_um_perp_only_symbols(
                tradable_perps,
                binance_vision_dir=bv_root,
                v11_manifest_path=(
                    v11_m_p if (v11_m_p is not None and v11_m_p.is_file()) else None
                ),
                v11_crypto_daily_path=(
                    v11_d_p if (v11_d_p is not None and v11_d_p.is_file()) else None
                ),
                fail_if_no_sources=True,
            )
            for s in tradable_perps:
                target = resolve_perp_to_spot_alias(s, spot_set)
                if target in spot_set:
                    perp_alias_map[s] = target
                elif include_um_perp_only and s in canonical_perp_only:
                    perp_only_set.add(s)
                    perp_alias_map[s] = s

        symbols = tuple(sorted(spot_set | perp_only_set))
        if existing_equity_tickers is not None:
            eq_set = {str(t).strip().upper() for t in existing_equity_tickers}
            collisions = sorted(set(symbols) & eq_set)
            if collisions:
                raise ValueError(f"crypto/equity ticker collision: {collisions[:10]}")
        sym_to_col = {s: i for i, s in enumerate(symbols)}
        n_t, n_c = int(se.size), len(symbols)
        shape = (n_t, n_c)

        # Register session 24h calendar buckets strictly < SEAL_UTC_MS
        cal_tbl = pa.table(  # noqa: F841
            {
                "day_idx": np.arange(n_t, dtype=np.int32),
                "lo_ms": (cutoffs_ms - MS_PER_DAY).astype(np.int64),
                "hi_ms": cutoffs_ms.astype(np.int64),
            }
        )
        con.execute("CREATE OR REPLACE TEMP TABLE cal_buckets AS SELECT * FROM cal_tbl")

        def _register_sym_map(mapping: Mapping[str, tuple[int, float]]) -> None:
            s_tbl = pa.table(  # noqa: F841
                {
                    "symbol": pa.array(list(mapping.keys()), pa.string()),
                    "col_idx": np.array([v[0] for v in mapping.values()], dtype=np.int32),
                    "px_scale": np.array([v[1] for v in mapping.values()], dtype=np.float64),
                }
            )
            con.execute("CREATE OR REPLACE TEMP TABLE sym_map AS SELECT * FROM s_tbl")

        def _duckdb_bucket_1h(
            pq_path: Path,
            mapping: Mapping[str, tuple[int, float]],
            *,
            collect_col_set: set[int] | None = None,
        ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
            max_ts = con.execute(
                f"SELECT MAX(GREATEST(bar_start_ts_ms, bar_end_ts_ms)) "
                f"FROM read_parquet({_sql_str(pq_path)})"
            ).fetchone()[0]
            if max_ts is not None and int(max_ts) >= SEAL_UTC_MS:
                raise SealViolationError(f"2024 seal violation in {pq_path}: max_ts={max_ts}")
            _register_sym_map(mapping)
            con.execute(
                f"""
                CREATE OR REPLACE TEMP TABLE _b1h AS
                SELECT
                    c.day_idx AS si,
                    s.col_idx AS ti,
                    b.bar_end_ts_ms AS ts_ms,
                    CAST(b.open AS DOUBLE) * s.px_scale AS o,
                    CAST(b.high AS DOUBLE) * s.px_scale AS h,
                    CAST(b.low AS DOUBLE) * s.px_scale AS l,
                    CAST(b.close AS DOUBLE) * s.px_scale AS c,
                    CASE WHEN isfinite(b.volume) AND b.volume > 0
                         THEN CAST(b.volume AS DOUBLE) / s.px_scale ELSE NULL END AS v,
                    CASE WHEN isfinite(b.quote_volume) AND b.quote_volume >= 0
                         THEN CAST(b.quote_volume AS DOUBLE) ELSE 0.0 END AS qv,
                    CASE WHEN isfinite(b.taker_buy_quote_volume) AND b.taker_buy_quote_volume >= 0
                         THEN CAST(b.taker_buy_quote_volume AS DOUBLE) ELSE NULL END AS tb
                FROM read_parquet({_sql_str(pq_path)}) b
                JOIN sym_map s ON UPPER(TRIM(b.symbol)) = s.symbol
                ASOF JOIN cal_buckets c ON b.bar_end_ts_ms < c.hi_ms
                WHERE b.bar_end_ts_ms >= c.lo_ms
                  AND b.bar_end_ts_ms < {SEAL_UTC_MS}
                  AND b.close > 0 AND b.high > 0 AND b.low > 0
                  AND isfinite(b.close) AND isfinite(b.high) AND isfinite(b.low)
                  AND isfinite(b.volume) AND b.volume > 0
                """
            )
            agg = con.execute(
                """
                WITH w AS (
                    SELECT *,
                           LAG(c) OVER (PARTITION BY ti, si ORDER BY ts_ms) AS prev_c,
                           CASE WHEN o > 0 AND isfinite(o)
                                THEN LEAST(GREATEST(LN(c / o), -1.0), 1.0)
                                ELSE 0.0 END AS co_lr
                    FROM _b1h
                ),
                w2 AS (
                    SELECT *,
                           LAG(ABS(co_lr)) OVER (PARTITION BY ti, si ORDER BY ts_ms) AS prev_abs_co
                    FROM w
                )
                SELECT
                    si, ti,
                    arg_min(o, ts_ms) AS open_p,
                    MAX(h) AS high_p,
                    MIN(l) AS low_p,
                    arg_max(c, ts_ms) AS close_p,
                    SUM(v) AS bv_sum,
                    SUM(qv) AS qv_sum,
                    SUM(tb) AS tb_sum,
                    COUNT(tb) AS tb_cnt,
                    COUNT(*) AS n_bars,
                    SUM(CASE WHEN prev_c IS NOT NULL AND prev_c > 0
                             THEN POW(LEAST(GREATEST(LN(c / prev_c), -1.0), 1.0), 2)
                             ELSE 0.0 END) AS rv_cc_sq,
                    SUM(POW(co_lr, 2)) AS rv_co_sq,
                    SUM(CASE WHEN prev_abs_co IS NOT NULL
                             THEN ABS(co_lr) * prev_abs_co ELSE 0.0 END) AS bpv_raw
                FROM w2
                GROUP BY si, ti
                """
            ).fetchnumpy()
            out_g: dict[str, np.ndarray] = {
                "open": np.full(shape, np.nan, dtype=np.float64),
                "high": np.full(shape, np.nan, dtype=np.float64),
                "low": np.full(shape, np.nan, dtype=np.float64),
                "close": np.full(shape, np.nan, dtype=np.float64),
                "base_vol": np.full(shape, np.nan, dtype=np.float64),
                "quote_vol": np.full(shape, np.nan, dtype=np.float64),
                "taker_buy_qv": np.full(shape, np.nan, dtype=np.float64),
                "rv_1h": np.full(shape, np.nan, dtype=np.float64),
                "bpv_1h": np.full(shape, np.nan, dtype=np.float64),
                "n_bars": np.zeros(shape, dtype=np.int16),
            }
            di = np.asarray(agg["si"], dtype=np.int64)
            ci = np.asarray(agg["ti"], dtype=np.int64)
            if di.size:
                out_g["open"][di, ci] = np.asarray(agg["open_p"], dtype=np.float64)
                out_g["high"][di, ci] = np.asarray(agg["high_p"], dtype=np.float64)
                out_g["low"][di, ci] = np.asarray(agg["low_p"], dtype=np.float64)
                out_g["close"][di, ci] = np.asarray(agg["close_p"], dtype=np.float64)
                out_g["base_vol"][di, ci] = np.asarray(agg["bv_sum"], dtype=np.float64)
                out_g["quote_vol"][di, ci] = np.asarray(agg["qv_sum"], dtype=np.float64)
                tb_cnt = np.asarray(agg["tb_cnt"], dtype=np.int64)
                tb_sum = (
                    np.ma.filled(agg["tb_sum"], np.nan)
                    if isinstance(agg["tb_sum"], np.ma.MaskedArray)
                    else np.asarray(agg["tb_sum"], dtype=np.float64)
                )
                has_tb = tb_cnt > 0
                out_g["taker_buy_qv"][di[has_tb], ci[has_tb]] = tb_sum[has_tb]
                nb = np.asarray(agg["n_bars"], dtype=np.int64)
                rv_cc = np.asarray(agg["rv_cc_sq"], dtype=np.float64)
                rv_co = np.asarray(agg["rv_co_sq"], dtype=np.float64)
                rv_sq = np.where(nb >= 2, np.maximum(rv_cc, 0.0), np.maximum(rv_co, 0.0))
                out_g["rv_1h"][di, ci] = np.sqrt(rv_sq)
                bpv = _HALF_PI * np.asarray(agg["bpv_raw"], dtype=np.float64)
                out_g["bpv_1h"][di, ci] = np.where(nb >= 3, bpv, rv_sq)
                out_g["n_bars"][di, ci] = np.minimum(nb, 32767).astype(np.int16)

            if collect_col_set is None:
                hb_q = "SELECT si, ti, ts_ms, o, h, l, c, v, qv FROM _b1h ORDER BY ti, si, ts_ms"
            elif collect_col_set:
                col_csv = ",".join(str(x) for x in sorted(collect_col_set))
                hb_q = (
                    f"SELECT si, ti, ts_ms, o, h, l, c, v, qv FROM _b1h "
                    f"WHERE ti IN ({col_csv}) ORDER BY ti, si, ts_ms"
                )
            else:
                hb_q = ""
            if hb_q:
                hb_raw = con.execute(hb_q).fetchnumpy()
                hb_d = {
                    "si": np.asarray(hb_raw["si"], dtype=np.int32),
                    "ti": np.asarray(hb_raw["ti"], dtype=np.int32),
                    "ts_ms": np.asarray(hb_raw["ts_ms"], dtype=np.int64),
                    "o": np.asarray(hb_raw["o"], dtype=np.float64),
                    "h": np.asarray(hb_raw["h"], dtype=np.float64),
                    "l": np.asarray(hb_raw["l"], dtype=np.float64),
                    "c": np.asarray(hb_raw["c"], dtype=np.float64),
                    "v": np.asarray(hb_raw["v"], dtype=np.float64),
                    "qv": np.asarray(hb_raw["qv"], dtype=np.float64),
                }
            else:
                hb_d = {
                    "si": np.zeros(0, dtype=np.int32),
                    "ti": np.zeros(0, dtype=np.int32),
                    "ts_ms": np.zeros(0, dtype=np.int64),
                    "o": np.zeros(0, dtype=np.float64),
                    "h": np.zeros(0, dtype=np.float64),
                    "l": np.zeros(0, dtype=np.float64),
                    "c": np.zeros(0, dtype=np.float64),
                    "v": np.zeros(0, dtype=np.float64),
                    "qv": np.zeros(0, dtype=np.float64),
                }
            return out_g, hb_d

        open_p = np.full(shape, np.nan, dtype=np.float64)
        high_p = np.full(shape, np.nan, dtype=np.float64)
        low_p = np.full(shape, np.nan, dtype=np.float64)
        close_p = np.full(shape, np.nan, dtype=np.float64)
        base_vol = np.full(shape, np.nan, dtype=np.float64)
        quote_vol = np.full(shape, np.nan, dtype=np.float64)
        taker_buy_qv = np.full(shape, np.nan, dtype=np.float64)
        rv_1h = np.full(shape, np.nan, dtype=np.float64)
        bpv_1h = np.full(shape, np.nan, dtype=np.float64)
        n_1h_bars = np.zeros(shape, dtype=np.int16)
        source_code = np.full(shape, -1, dtype=np.int8)

        # Layer 0: v11 daily baseline
        if v11_d_p is not None and v11_d_p.is_file():
            v11_max = con.execute(
                f"SELECT MAX(bar_end_ts_ms) FROM read_parquet({_sql_str(v11_d_p)})"
            ).fetchone()[0]
            if v11_max is not None and int(v11_max) >= SEAL_UTC_MS:
                raise SealViolationError(f"2024 seal violation in {v11_d_p}")
            v11_raw = con.execute(
                f"SELECT symbol, bar_start_ts_ms, bar_end_ts_ms, open, high, low, close, "
                f"volume, quote_volume, taker_buy_quote_volume "
                f"FROM read_parquet({_sql_str(v11_d_p)})"
            ).fetchnumpy()
            r0, _ = _pivot_ohlcv_arrays_to_sessions(
                symbols_arr=np.asarray(v11_raw["symbol"]),
                bar_start_ms=np.asarray(v11_raw["bar_start_ts_ms"], dtype=np.int64),
                bar_end_ms=np.asarray(v11_raw["bar_end_ts_ms"], dtype=np.int64),
                open_p=np.asarray(v11_raw["open"], dtype=np.float64),
                high_p=np.asarray(v11_raw["high"], dtype=np.float64),
                low_p=np.asarray(v11_raw["low"], dtype=np.float64),
                close_p=np.asarray(v11_raw["close"], dtype=np.float64),
                base_vol=np.asarray(v11_raw["volume"], dtype=np.float64),
                quote_vol=np.asarray(v11_raw["quote_volume"], dtype=np.float64),
                taker_buy_qv=np.asarray(v11_raw["taker_buy_quote_volume"], dtype=np.float64),
                sym_to_col=sym_to_col,
                cutoffs_ms=cutoffs_ms,
                is_hourly=False,
                collect_hourly=False,
            )
            ok0 = np.isfinite(r0["close"])
            open_p[ok0] = r0["open"][ok0]
            high_p[ok0] = r0["high"][ok0]
            low_p[ok0] = r0["low"][ok0]
            close_p[ok0] = r0["close"][ok0]
            base_vol[ok0] = r0["base_vol"][ok0]
            quote_vol[ok0] = r0["quote_vol"][ok0]
            taker_buy_qv[ok0] = r0["taker_buy_qv"][ok0]
            source_code[ok0] = 0

        # Layer 0b: Binance spot 1d fallback (5A-P0-2: symbols with daily spot bars but absent
        # from hourly spot stay covered as CRYPTO_SPOT instead of dropping out of both sets!)
        if spot_1d_p.is_file():
            s1d_cols = {
                str(r[0])
                for r in con.execute(
                    f"DESCRIBE SELECT * FROM read_parquet({_sql_str(spot_1d_p)})"
                ).fetchall()
            }
            if {"symbol", "bar_start_ts_ms", "bar_end_ts_ms", "open", "high", "low", "close"} <= (
                s1d_cols
            ):
                s1d_max = con.execute(
                    f"SELECT MAX(bar_end_ts_ms) FROM read_parquet({_sql_str(spot_1d_p)})"
                ).fetchone()[0]
                if s1d_max is not None and int(s1d_max) >= SEAL_UTC_MS:
                    raise SealViolationError(f"2024 seal violation in {spot_1d_p}")
                tb_expr = (
                    "taker_buy_quote_volume"
                    if "taker_buy_quote_volume" in s1d_cols
                    else "CAST(NULL AS DOUBLE) AS taker_buy_quote_volume"
                )
                v_expr = "volume" if "volume" in s1d_cols else "CAST(0.0 AS DOUBLE) AS volume"
                qv_expr = (
                    "quote_volume"
                    if "quote_volume" in s1d_cols
                    else "CAST(0.0 AS DOUBLE) AS quote_volume"
                )
                s1d_raw = con.execute(
                    f"SELECT symbol, bar_start_ts_ms, bar_end_ts_ms, open, high, low, close, "
                    f"{v_expr}, {qv_expr}, {tb_expr} "
                    f"FROM read_parquet({_sql_str(spot_1d_p)})"
                ).fetchnumpy()
                r0b, _ = _pivot_ohlcv_arrays_to_sessions(
                    symbols_arr=np.asarray(s1d_raw["symbol"]),
                    bar_start_ms=np.asarray(s1d_raw["bar_start_ts_ms"], dtype=np.int64),
                    bar_end_ms=np.asarray(s1d_raw["bar_end_ts_ms"], dtype=np.int64),
                    open_p=np.asarray(s1d_raw["open"], dtype=np.float64),
                    high_p=np.asarray(s1d_raw["high"], dtype=np.float64),
                    low_p=np.asarray(s1d_raw["low"], dtype=np.float64),
                    close_p=np.asarray(s1d_raw["close"], dtype=np.float64),
                    base_vol=np.asarray(s1d_raw["volume"], dtype=np.float64),
                    quote_vol=np.asarray(s1d_raw["quote_volume"], dtype=np.float64),
                    taker_buy_qv=np.asarray(s1d_raw["taker_buy_quote_volume"], dtype=np.float64),
                    sym_to_col=sym_to_col,
                    cutoffs_ms=cutoffs_ms,
                    is_hourly=False,
                    collect_hourly=False,
                )
                ok0b = np.isfinite(r0b["close"])
                open_p[ok0b] = r0b["open"][ok0b]
                high_p[ok0b] = r0b["high"][ok0b]
                low_p[ok0b] = r0b["low"][ok0b]
                close_p[ok0b] = r0b["close"][ok0b]
                base_vol[ok0b] = r0b["base_vol"][ok0b]
                quote_vol[ok0b] = r0b["quote_vol"][ok0b]
                taker_buy_qv[ok0b] = r0b["taker_buy_qv"][ok0b]
                source_code[ok0b] = 0

        # Layer 1: Binance spot 1h
        spot_map = {s: (sym_to_col[s], 1.0) for s in spot_set}
        r1, hb_spot = _duckdb_bucket_1h(spot_1h_p, spot_map, collect_col_set=None)
        ok1 = np.isfinite(r1["close"])
        open_p[ok1] = r1["open"][ok1]
        high_p[ok1] = r1["high"][ok1]
        low_p[ok1] = r1["low"][ok1]
        close_p[ok1] = r1["close"][ok1]
        base_vol[ok1] = r1["base_vol"][ok1]
        quote_vol[ok1] = r1["quote_vol"][ok1]
        taker_buy_qv[ok1] = r1["taker_buy_qv"][ok1]
        rv_1h[ok1] = r1["rv_1h"][ok1]
        bpv_1h[ok1] = r1["bpv_1h"][ok1]
        n_1h_bars[ok1] = r1["n_bars"][ok1]
        source_code[ok1] = 1

        # Layer 2: Binance UM perp 1h
        perp_close = np.full(shape, np.nan, dtype=np.float64)
        hb_parts = [hb_spot] if hb_spot["si"].size else []
        if perp_1h_p.is_file() and perp_alias_map:
            perp_map = {
                ps: (
                    sym_to_col[dst],
                    1e-3 if (ps.startswith("1000") and dst != ps) else 1.0,
                )
                for ps, dst in perp_alias_map.items()
                if dst in sym_to_col
            }
            po_col_set = {sym_to_col[s] for s in perp_only_set}
            rp, hb_po = _duckdb_bucket_1h(perp_1h_p, perp_map, collect_col_set=po_col_set)
            perp_close = rp["close"]
            if po_col_set:
                po_mask = np.zeros(n_c, dtype=bool)
                po_mask[sorted(po_col_set)] = True
                ok_po = np.isfinite(rp["close"]) & po_mask[None, :] & (source_code < 0)
                open_p[ok_po] = rp["open"][ok_po]
                high_p[ok_po] = rp["high"][ok_po]
                low_p[ok_po] = rp["low"][ok_po]
                close_p[ok_po] = rp["close"][ok_po]
                base_vol[ok_po] = rp["base_vol"][ok_po]
                quote_vol[ok_po] = rp["quote_vol"][ok_po]
                taker_buy_qv[ok_po] = rp["taker_buy_qv"][ok_po]
                rv_1h[ok_po] = rp["rv_1h"][ok_po]
                bpv_1h[ok_po] = rp["bpv_1h"][ok_po]
                n_1h_bars[ok_po] = rp["n_bars"][ok_po]
                source_code[ok_po] = 2
                if hb_po["si"].size:
                    hb_parts.append(hb_po)

        if len(hb_parts) == 1:
            hourly_bars = hb_parts[0]
        elif hb_parts:
            hourly_bars = {k: np.concatenate([p[k] for p in hb_parts], axis=0) for k in hb_parts[0]}
            ord_hb = np.lexsort((hourly_bars["ts_ms"], hourly_bars["si"], hourly_bars["ti"]))
            hourly_bars = {k: v[ord_hb] for k, v in hourly_bars.items()}
        else:
            hourly_bars = hb_spot

        # Layer 3: Funding (um_funding + v11 pre-2020 extension, deduplicated by (symbol, ts))
        perp_funding_24h = np.full(shape, np.nan, dtype=np.float64)
        fund_sources: list[str] = []
        for fp in (fund_bv_p, v11_f_p):
            if fp is not None and fp.is_file():
                fmax = con.execute(
                    f"SELECT MAX(funding_ts_ms) FROM read_parquet({_sql_str(fp)})"
                ).fetchone()[0]
                if fmax is not None and int(fmax) >= SEAL_UTC_MS:
                    raise SealViolationError(f"2024 seal violation in funding {fp}")
                fund_sources.append(
                    f"SELECT UPPER(TRIM(symbol)) AS symbol, "
                    f"CAST(funding_ts_ms AS BIGINT) AS ts_ms, "
                    f"CAST(funding_rate AS DOUBLE) AS rate FROM read_parquet({_sql_str(fp)}) "
                    f"WHERE funding_rate IS NOT NULL AND isfinite(funding_rate)"
                )
        if fund_sources and perp_alias_map:
            perp_id_map = {ps: (sym_to_col[dst], 1.0) for ps, dst in perp_alias_map.items()}
            _register_sym_map(perp_id_map)
            union_q = " UNION ALL ".join(fund_sources)
            f_agg = con.execute(
                f"""
                WITH dedup AS (
                    SELECT s.col_idx AS ti, u.ts_ms, AVG(u.rate) AS rate
                    FROM ({union_q}) u
                    JOIN sym_map s ON u.symbol = s.symbol
                    WHERE u.ts_ms < {SEAL_UTC_MS}
                    GROUP BY s.col_idx, u.ts_ms
                )
                SELECT c.day_idx AS si, d.ti, SUM(d.rate) AS f_sum
                FROM dedup d
                ASOF JOIN cal_buckets c ON d.ts_ms <= c.hi_ms
                WHERE d.ts_ms > c.lo_ms
                GROUP BY c.day_idx, d.ti
                """
            ).fetchnumpy()
            di = np.asarray(f_agg["si"], dtype=np.int64)
            ci = np.asarray(f_agg["ti"], dtype=np.int64)
            if di.size:
                perp_funding_24h[di, ci] = np.asarray(f_agg["f_sum"], dtype=np.float64)

        # Layer 4 & 5: external_v14/binance_derivs (premium index 1h + metrics 1h)
        prem_index_close = np.full(shape, np.nan, dtype=np.float64)
        oi_value = np.full(shape, np.nan, dtype=np.float64)
        toptrader_ls_pos = np.full(shape, np.nan, dtype=np.float64)
        taker_ls_vol_ratio = np.full(shape, np.nan, dtype=np.float64)
        if derivs_root is not None and derivs_root.is_dir() and perp_alias_map:
            perp_id_map = {ps: (sym_to_col[dst], 1.0) for ps, dst in perp_alias_map.items()}
            _register_sym_map(perp_id_map)

            prem_p = derivs_root / "um_premium_index_1h_pre2024.parquet"
            if prem_p.is_file():
                pmax = con.execute(
                    f"SELECT MAX(close_time_ms) FROM read_parquet({_sql_str(prem_p)})"
                ).fetchone()[0]
                if pmax is not None and int(pmax) >= SEAL_UTC_MS:
                    raise SealViolationError(f"2024 seal violation in {prem_p}")
                pa_res = con.execute(
                    f"""
                    SELECT c.day_idx AS si, s.col_idx AS ti,
                           arg_max(CAST(b.close AS DOUBLE), b.close_time_ms) AS prem_c
                    FROM read_parquet({_sql_str(prem_p)}) b
                    JOIN sym_map s ON UPPER(TRIM(b.symbol)) = s.symbol
                    ASOF JOIN cal_buckets c ON b.close_time_ms < c.hi_ms
                    WHERE b.close_time_ms >= c.lo_ms
                      AND b.close_time_ms < {SEAL_UTC_MS}
                      AND b.close IS NOT NULL AND isfinite(b.close)
                    GROUP BY c.day_idx, s.col_idx
                    """
                ).fetchnumpy()
                di = np.asarray(pa_res["si"], dtype=np.int64)
                ci = np.asarray(pa_res["ti"], dtype=np.int64)
                if di.size:
                    prem_index_close[di, ci] = np.asarray(pa_res["prem_c"], dtype=np.float64)

            met_p = derivs_root / "um_metrics_1h_pre2024.parquet"
            if met_p.is_file():
                # timestamp_utc is bar start UTC timestamp -> bar end is timestamp_utc + 1h - 1ms
                mmax = con.execute(
                    f"SELECT MAX(epoch_ms(CAST(timestamp_utc AS TIMESTAMP)) + {MS_PER_HOUR - 1}) "
                    f"FROM read_parquet({_sql_str(met_p)})"
                ).fetchone()[0]
                if mmax is not None and int(mmax) >= SEAL_UTC_MS:
                    raise SealViolationError(f"2024 seal violation in {met_p}")
                m_res = con.execute(
                    f"""
                    WITH m AS (
                        SELECT
                            s.col_idx AS ti,
                            epoch_ms(CAST(b.timestamp_utc AS TIMESTAMP))
                                + {MS_PER_HOUR - 1} AS ts_ms,
                            CAST(b.open_interest_value_last AS DOUBLE) AS oi_v,
                            CAST(b.toptrader_ls_pos_last AS DOUBLE) AS tt_ls,
                            CAST(b.taker_ls_vol_ratio_mean AS DOUBLE) AS tk_ls
                        FROM read_parquet({_sql_str(met_p)}) b
                        JOIN sym_map s ON UPPER(TRIM(b.symbol)) = s.symbol
                    )
                    SELECT c.day_idx AS si, m.ti,
                           arg_max(m.oi_v, m.ts_ms) AS oi_v,
                           arg_max(m.tt_ls, m.ts_ms) AS tt_ls,
                           arg_max(m.tk_ls, m.ts_ms) AS tk_ls
                    FROM m
                    ASOF JOIN cal_buckets c ON m.ts_ms < c.hi_ms
                    WHERE m.ts_ms >= c.lo_ms AND m.ts_ms < {SEAL_UTC_MS}
                    GROUP BY c.day_idx, m.ti
                    """
                ).fetchnumpy()
                di = np.asarray(m_res["si"], dtype=np.int64)
                ci = np.asarray(m_res["ti"], dtype=np.int64)
                if di.size:
                    oi_value[di, ci] = np.asarray(m_res["oi_v"], dtype=np.float64)
                    toptrader_ls_pos[di, ci] = np.asarray(m_res["tt_ls"], dtype=np.float64)
                    taker_ls_vol_ratio[di, ci] = np.asarray(m_res["tk_ls"], dtype=np.float64)

        return UnifiedCryptoPanel(
            market=mkt,
            session_epochs=se.copy(),
            symbols=symbols,
            open_p=open_p,
            high_p=high_p,
            low_p=low_p,
            close_p=close_p,
            base_vol=base_vol,
            quote_vol=quote_vol,
            taker_buy_qv=taker_buy_qv,
            rv_1h=rv_1h,
            bpv_1h=bpv_1h,
            n_1h_bars=n_1h_bars,
            source_code=source_code,
            perp_close=perp_close,
            perp_funding_24h=perp_funding_24h,
            prem_index_close=prem_index_close,
            oi_value=oi_value,
            toptrader_ls_pos=toptrader_ls_pos,
            taker_ls_vol_ratio=taker_ls_vol_ratio,
            hourly_bars=hourly_bars,
            metadata={
                "market": mkt,
                "n_symbols": n_c,
                "n_spot_symbols": len(spot_set),
                "n_um_perp_only_symbols": len(perp_only_set),
                "um_perp_only_symbols": sorted(perp_only_set),
                "n_1000x_aliases": sum(1 for k, v in perp_alias_map.items() if k != v),
                "leveraged_tokens_excluded": lev_dropped,
                "usd_stables_excluded": stable_dropped,
                "exclude_usd_stables": bool(exclude_usd_stables),
                "include_um_perp_only": bool(include_um_perp_only),
                "dst_aware": bool(dst_aware),
                "respect_us_early_close": bool(respect_us_early_close),
            },
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Strictly causal crypto investability flags & OLS residual targets
# ---------------------------------------------------------------------------


_MIN_VALID_CRYPTO_PX = 1e-30
_MAX_VALID_CRYPTO_PX = 1e30


def _compute_crypto_traded_mask(
    c: np.ndarray,
    bv: np.ndarray,
    qv: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical crypto traded/validity mask shared by flags & targets (8A-P0-1 + 8A-P1-2).

    Enforces finite FP32-representable close price `[1e-30, 1e30]`, finite positive quote volume
    `(0, 1e30]`, and finite FP32-representable effective base volume `[0, 1e30]` so `vol_raw`
    NEVER overflows to `+inf` in FP32 and flags/targets agree bit-for-bit on `traded_mask`.
    """
    # 9A-P0-4: Require strictly positive finite base volume `bv_eff > 0` matching the V15
    # Fredholm execution contract (`vol_raw > 0`, fredholm_kkt.py:338)!
    px_valid = np.isfinite(c) & (c >= _MIN_VALID_CRYPTO_PX) & (c <= _MAX_VALID_CRYPTO_PX)
    qv_valid = np.isfinite(qv) & (qv > 0.0) & (qv <= _MAX_VALID_CRYPTO_PX)
    bv_use_explicit = np.isfinite(bv) & (bv > 0.0) & (bv <= _MAX_VALID_CRYPTO_PX)
    bv_use_fallback = np.isnan(bv)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        bv_fb = np.where(px_valid & qv_valid, qv / np.where(px_valid, c, 1.0), np.nan)
    bv_eff = np.where(bv_use_explicit, bv, np.where(bv_use_fallback, bv_fb, np.nan))
    bv_valid = np.isfinite(bv_eff) & (bv_eff > 0.0) & (bv_eff <= _MAX_VALID_CRYPTO_PX)
    traded = px_valid & qv_valid & bv_valid
    return traded, px_valid, bv_eff


def compute_crypto_causal_flags(
    panel: UnifiedCryptoPanel,
    *,
    min_adv_usd: float = 100_000.0,
    spike_dvol_usd: float = 50_000.0,
    spike_abs_ret: float = 0.60,
    adv_window: int = 21,
) -> dict[str, np.ndarray]:
    """Compute strictly causal unit-price-invariant investability & spike flags for crypto.

    Unlike equity penny-stock rules (``price_raw >= 1.0 & vol_raw >= 1000``), cryptocurrency
    token unit price is arbitrary supply denomination (XRP/DOGE/ADA/SHIB/PEPE trade < $1 with
    $50M-$1B+/day volume, while MKR/YFI trade < 1,000 tokens/day with $20M+/day volume).
    Investability is therefore gated strictly on causal 21-session median USD quote volume.
    """
    c = np.asarray(panel.close_p, dtype=np.float64)
    bv_raw = getattr(panel, "base_vol", None)
    bv = np.full_like(c, np.nan) if bv_raw is None else np.asarray(bv_raw, dtype=np.float64)
    qv = np.asarray(panel.quote_vol, dtype=np.float64)
    n_t, n_c = c.shape

    # 7A-P0-3 + 8A-P0-1 + 8A-P1-2: Shared canonical traded mask guaranteeing finite FP32
    # `price_raw`, `vol_raw`, and `dollar_vol_raw` with identical validity in flags & targets!
    traded, _, bv_eff = _compute_crypto_traded_mask(c, bv, qv)
    p_raw = np.where(traded, c, 0.0).astype(np.float32)
    v_raw = np.where(traded, bv_eff, 0.0).astype(np.float32)
    dvol_raw = np.where(traded, qv, 0.0).astype(np.float32)

    # Strictly causal 21-session rolling median USD quote volume over traded sessions
    w = max(1, int(adv_window))
    adv_med = np.zeros((n_t, n_c), dtype=np.float32)
    dv_nan = np.where(traded, dvol_raw.astype(np.float64), np.nan)
    for t in range(n_t):
        has_t = traded[t]
        if bool(has_t.any()):
            lo = max(0, t - w + 1)
            adv_med[t, has_t] = np.nanmedian(dv_nan[lo : t + 1, has_t], axis=0).astype(np.float32)

    r_cc = np.zeros((n_t, n_c), dtype=np.float32)
    if n_t > 1:
        pair = traded[1:] & traded[:-1]
        c0 = np.where(pair, c[:-1], 1.0)
        c1 = np.where(pair, c[1:], 1.0)
        r_cc[1:] = np.where(pair, (c1 / c0) - 1.0, 0.0).astype(np.float32)

    is_investable = (traded & (adv_med >= float(min_adv_usd))).astype(bool)
    is_spike = (
        traded & ((dvol_raw < float(spike_dvol_usd)) | (np.abs(r_cc) > float(spike_abs_ret)))
    ).astype(bool)

    return {
        "traded_mask": traded,
        "price_raw": p_raw,
        "vol_raw": v_raw,
        "dollar_vol_raw": dvol_raw,
        "adv_usd_true": adv_med,
        "is_investable_liq": is_investable,
        "is_microcap_spike_flag": is_spike,
    }


def compute_crypto_causal_targets(
    panel: UnifiedCryptoPanel,
    *,
    history: int = 252,
    minimum: int = 63,
    clip_factor_ret: float = 0.50,
    max_raw_abs_ret: float = 3.0,
    reference_session_epochs: np.ndarray | Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal OLS-residualized next-session close-to-close crypto targets.

    * Uses continuous next-session close-to-close return ``r_cc[t + 1] = C[t + 1] / C[t] - 1``
      (true 24/7 PnL across overnights & weekends).
    * Quarantines every ``v11 -> binance_1h`` clock-stitch transition (``source[t] == 0`` &
      ``source[t + 1] != 0``) and extreme corrupt prints (``|r_cc| > max_raw_abs_ret``).
    * Residualizes non-BTC coins via strictly tradable ``r_cc[t + 1] - beta_t * f_crypto[t + 1]``
      against ``f_crypto = 0.5 * r_BTC + 0.5 * r_EW_crypto`` (``r_BTC`` fallback when ``< 5``
      coins active; no ``-alpha_t`` intercept subtraction), and residualizes ``BTCUSDT`` itself
      against leave-one-out ``r_EW_ex_BTC`` when ``>= 5`` coins are active (no self-regression;
      unmodified tradable ``r_cc[t + 1]`` when ``< 5`` coins active so zero phantom ``-mu_b``
      alpha is ever injected).
    """
    c = np.asarray(panel.close_p, dtype=np.float64)
    bv_raw = getattr(panel, "base_vol", None)
    bv = np.full_like(c, np.nan) if bv_raw is None else np.asarray(bv_raw, dtype=np.float64)
    qv = np.asarray(panel.quote_vol, dtype=np.float64)
    src = np.asarray(panel.source_code, dtype=np.int8)
    n_t, n_c = c.shape

    # 7A-P0-3 + 8A-P0-1 + 8A-P1-2: Share exact traded mask with compute_crypto_causal_flags AND
    # explicitly quarantine intervals touching out-of-range positive finite corrupt prints!
    traded, px_valid, _ = _compute_crypto_traded_mask(c, bv, qv)
    corrupt_px = np.isfinite(c) & (c > 0.0) & (~px_valid)
    c_prev = np.full_like(c, np.nan)
    entry_traded = np.zeros_like(traded)
    if n_t > 1:
        c_prev[1:] = c[:-1]
        entry_traded[1:] = traded[:-1]

    ok_cc = traded & entry_traded & np.isfinite(c_prev) & (c_prev > 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r_cc = np.where(ok_cc, (c / np.where(ok_cc, c_prev, 1.0)) - 1.0, np.nan)

    # Quarantine v11->1h clock-stitch transitions, >300% glitches, -99.9%+ crash prints,
    # overflowing/underflowing positive corrupt prints, and propagating corrupt bar `t+1`!
    quarantine = np.zeros((n_t, n_c), dtype=bool)
    bad_cc = np.zeros((n_t, n_c), dtype=bool)
    if n_t > 1:
        stitch = (src[:-1] == 0) & (src[1:] > 0)
        glitch = ok_cc[1:] & (
            (~np.isfinite(r_cc[1:]))
            | (np.abs(r_cc[1:]) > float(max_raw_abs_ret))
            | (r_cc[1:] <= -0.999)
        )
        corrupt_touch = corrupt_px[:-1] | corrupt_px[1:]
        # 8A-P0-3: Quarantine multi-session calendar gaps BEFORE factor construction, OLS, and
        # BTC 63-obs warm-up so a gapped Mon->Wed return NEVER enters factor/OLS/warm-up history!
        gap_step = np.zeros(n_t - 1, dtype=bool)
        ep_raw = getattr(panel, "session_epochs", None)
        if ep_raw is not None:
            se = np.asarray(ep_raw, dtype=np.int64).reshape(-1)
            if se.size == n_t:
                if reference_session_epochs is not None:
                    ref_ep = np.asarray(reference_session_epochs, dtype=np.int64).reshape(-1)
                    ref_pos = {int(d): i for i, d in enumerate(ref_ep.tolist())}
                    for t_i in range(n_t - 1):
                        p0 = ref_pos.get(int(se[t_i]), -1)
                        p1 = ref_pos.get(int(se[t_i + 1]), -1)
                        if p0 < 0 or p1 != p0 + 1:
                            gap_step[t_i] = True
                else:
                    mkt_p = str(getattr(panel, "market", "CRYPTO")).strip().upper()
                    if mkt_p == "CRYPTO":
                        gap_step = se[1:] != (se[:-1] + 1)
                    else:
                        from mars_titan.v15.contracts.horizon_labels import (
                            is_cn_a_share_holiday_date,
                            is_us_nyse_holiday_date,
                        )

                        ep0 = dt.date(1970, 1, 1)
                        hol_fn = (
                            is_us_nyse_holiday_date
                            if mkt_p == "US"
                            else is_cn_a_share_holiday_date
                        )
                        for t_i in range(n_t - 1):
                            d0 = int(se[t_i])
                            d1 = int(se[t_i + 1])
                            if d1 <= d0:
                                gap_step[t_i] = True
                            elif d1 - d0 > 1:
                                for d_mid in range(d0 + 1, d1):
                                    dt_mid = ep0 + dt.timedelta(days=d_mid)
                                    if dt_mid.weekday() < 5 and not hol_fn(dt_mid):
                                        gap_step[t_i] = True
                                        break
        quarantine[:-1] |= stitch | glitch | corrupt_touch | gap_step[:, None]
        bad_cc[1:] |= stitch | glitch | corrupt_touch | gap_step[:, None]
        # Propagate corrupt glitch bar `t+1` so it cannot be reused as entry for `t+1 -> t+2`
        if n_t > 2:
            quarantine[1:-1] |= glitch[:-1]
            bad_cc[2:] |= glitch[:-1]

    # Build strictly causal crypto market factor f_crypto[t]
    # 4A-P0-2 + 5A-P0-4: Exclude quarantined/overflowing glitches & clock stitches BEFORE clipping!
    ok_factor = ok_cc & np.isfinite(r_cc) & (~bad_cc)
    r_cl = np.where(
        ok_factor, np.clip(r_cc, -float(clip_factor_ret), float(clip_factor_ret)), 0.0
    )
    cnt = ok_factor.sum(axis=1)
    ew_all = np.where(cnt > 0, r_cl.sum(axis=1) / np.maximum(cnt, 1), np.nan)

    btc_idx = panel.symbols.index("BTCUSDT") if "BTCUSDT" in panel.symbols else -1
    if btc_idx >= 0:
        btc_ok = ok_factor[:, btc_idx]
        btc_r = np.where(btc_ok, r_cl[:, btc_idx], np.nan)
        f_non_btc = np.where(
            cnt >= 5,
            0.5 * np.where(btc_ok, btc_r, ew_all) + 0.5 * ew_all,
            np.where(btc_ok, btc_r, ew_all),
        )
        # Leave-one-out EW factor for BTCUSDT so BTC is never regressed on itself!
        cnt_ex_btc = cnt - btc_ok.astype(np.int64)
        sum_ex_btc = r_cl.sum(axis=1) - np.where(btc_ok, r_cl[:, btc_idx], 0.0)
        ew_ex_btc = np.where(cnt_ex_btc > 0, sum_ex_btc / np.maximum(cnt_ex_btc, 1), np.nan)
    else:
        f_non_btc = ew_all
        ew_ex_btc = ew_all

    # Vectorized causal OLS for all coins against f_non_btc (P0-3: pass explicit traded_mask!)
    res_all = compute_causal_residual_targets_v14(
        c_prev,
        c,
        market_open_close_ret=f_non_btc,
        history=history,
        minimum=minimum,
        quarantine_mask=quarantine,
        traded_mask=traded,
        max_raw_abs_ret=max_raw_abs_ret,
    )
    target_y = res_all["target_y"].copy()

    # Override BTCUSDT with leave-one-out EW residual (>= 5 active coins) or unmodified raw
    # tradable return (< 5 active coins, 4A-P0-1)!
    if btc_idx >= 0 and n_t > 1:
        res_btc_loo = compute_causal_residual_targets_v14(
            c_prev[:, btc_idx : btc_idx + 1],
            c[:, btc_idx : btc_idx + 1],
            market_open_close_ret=ew_ex_btc,
            history=history,
            minimum=minimum,
            quarantine_mask=quarantine[:, btc_idx : btc_idx + 1],
            traded_mask=traded[:, btc_idx : btc_idx + 1],
            max_raw_abs_ret=max_raw_abs_ret,
        )["target_y"][:, 0]
        # Strictly tradable pre-Binance <5-coin fallback (2014-2017): NO trailing-mean (-mu_b)
        # subtraction, which would inject phantom alpha into future returns!
        r_b = r_cc[:, btc_idx]
        b_fin = np.isfinite(r_b) & (~bad_cc[:, btc_idx])
        cs_c = np.cumsum(b_fin.astype(np.float64))
        w_c = cs_c.copy()
        if n_t > history:
            w_c[history:] -= cs_c[:-history]
        btc_early = np.full(n_t, np.nan, dtype=np.float32)
        ok_early = (
            (cnt[:-1] < 5)
            & (w_c[:-1] >= float(minimum))
            & traded[:-1, btc_idx]
            & traded[1:, btc_idx]
            & np.isfinite(r_b[1:])
            & (~quarantine[:-1, btc_idx])
        )
        btc_early[:-1] = np.where(ok_early, r_b[1:], np.nan).astype(np.float32)
        use_btc_loo = np.zeros(n_t, dtype=bool)
        use_btc_loo[:-1] = (cnt[:-1] >= 5) & np.isfinite(res_btc_loo[:-1])
        target_y[:, btc_idx] = np.where(use_btc_loo, res_btc_loo, btc_early)

    # P0-3: Require BOTH decision-day tradability (`traded[t]`) AND exit-day (`traded[t+1]`)
    exit_traded = np.zeros_like(traded)
    if n_t > 1:
        exit_traded[:-1] = traded[1:]
    target_valid_mask = traded & exit_traded & np.isfinite(target_y) & (~quarantine)
    target_y = np.where(target_valid_mask, target_y, np.nan).astype(np.float32)
    return {
        "target_y": target_y.astype(np.float32),
        "target_valid_mask": target_valid_mask.astype(bool),
        "quarantine_mask": quarantine.astype(bool),
        "f_crypto": f_non_btc.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Per-coin crypto derivatives CSR block (`crypto_asset_derivs_v14`, 8 channels)
# ---------------------------------------------------------------------------


def _causal_rolling_zscore_2d(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int = 3,
    clip_abs: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal O(T*N) FP64 masked rolling z-score returning (float32, uint8 mask)."""
    x = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(x) & (np.abs(x) < 1e15)
    xc = np.where(ok, x, 0.0)
    m = ok.astype(np.int64)
    cs1 = np.cumsum(xc, axis=0)
    cs2 = np.cumsum(xc * xc, axis=0)
    csc = np.cumsum(m, axis=0)
    w = max(2, int(window))
    s1, s2, sc = cs1.copy(), cs2.copy(), csc.copy()
    if x.shape[0] > w:
        s1[w:] -= cs1[:-w]
        s2[w:] -= cs2[:-w]
        sc[w:] -= csc[:-w]
    valid = ok & (sc >= int(min_periods))
    mu = s1 / np.maximum(sc, 1)
    var = np.maximum(s2 / np.maximum(sc, 1) - mu * mu, 0.0)
    sd = np.sqrt(var)
    z = np.where(valid, np.clip((xc - mu) / (sd + 1e-8), -float(clip_abs), float(clip_abs)), 0.0)
    fin = valid & np.isfinite(z)
    return np.where(fin, z, 0.0).astype(np.float32), fin.astype(np.uint8)


def compute_crypto_asset_derivs_v14(
    panel: UnifiedCryptoPanel,
    *,
    funding_z_win: int = 21,
    prem_z_win: int = 30,
    oi_mom_lag: int = 21,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the 8-channel per-coin ``crypto_asset_derivs_v14`` block strictly causally.

    Channels (exact order of ``CRYPTO_ASSET_DERIVS_FEATURE_NAMES``):
      0. ``crypto_funding_carry_z21``       (21d causal z-score of 24h cumulative funding)
      1. ``crypto_funding_crowding_flag``   (``sign(z) * sigmoid(2 * (|z| - 2))``)
      2. ``crypto_oi_momentum_21d``         (``log(OI_val(t) / OI_val(t - 21))``)
      3. ``crypto_perp_spot_basis_pct``     (``100 * log(perp / spot)`` or ``100 * prem_idx``)
      4. ``crypto_prem_index_z30``          (30d causal z-score of UM premium index close)
      5. ``crypto_toptrader_ls_log``        (``log(toptrader_ls_pos)``)
      6. ``crypto_taker_ls_vol_ratio_log``  (``log(taker_ls_vol_ratio)``)
      7. ``crypto_rv_1h_jump_ratio``        (``sign(r_1d) * max(RV^2 - BPV, 0) / (RV^2 + eps)``)

    Returns ``(features [T, N_c, 8] float32, mask [T, N_c, 8] uint8)``.
    """
    n_t, n_c = panel.n_sessions, panel.n_assets
    feats = np.zeros((n_t, n_c, CRYPTO_ASSET_DERIVS_NUM_FEATURES), dtype=np.float32)
    mask = np.zeros((n_t, n_c, CRYPTO_ASSET_DERIVS_NUM_FEATURES), dtype=np.uint8)
    if n_t == 0 or n_c == 0:
        return feats, mask

    # 10A-P1-2: Use shared _compute_crypto_traded_mask across all per-asset crypto blocks!
    traded, _, _ = _compute_crypto_traded_mask(panel.close_p, panel.base_vol, panel.quote_vol)

    # 0. Funding carry z-score (21d causal)
    z_f, m_f = _causal_rolling_zscore_2d(
        panel.perp_funding_24h * 1e3, window=funding_z_win, min_periods=2, clip_abs=10.0
    )
    m_f &= traded.astype(np.uint8)
    z_f = np.where(m_f > 0, z_f, 0.0).astype(np.float32)
    feats[:, :, 0] = z_f
    mask[:, :, 0] = m_f

    # 1. Funding crowding flag: sign(z) * sigmoid(2 * (|z| - 2))
    z64 = z_f.astype(np.float64)
    sig = 1.0 / (1.0 + np.exp(-np.clip(2.0 * (np.abs(z64) - 2.0), -20.0, 20.0)))
    crowd = np.where(m_f > 0, np.sign(z64) * sig, 0.0)
    feats[:, :, 1] = np.clip(crowd, -1.0, 1.0).astype(np.float32)
    mask[:, :, 1] = m_f

    # 2. Open Interest 21-session log momentum
    oi = np.asarray(panel.oi_value, dtype=np.float64)
    ok_oi = traded & np.isfinite(oi) & (oi > 1e-6)
    if n_t > oi_mom_lag:
        both_oi = ok_oi[oi_mom_lag:] & ok_oi[:-oi_mom_lag]
        oi_lr = np.where(
            both_oi,
            np.clip(
                np.log(
                    np.where(both_oi, oi[oi_mom_lag:], 1.0)
                    / np.where(both_oi, oi[:-oi_mom_lag], 1.0)
                ),
                -5.0,
                5.0,
            ),
            0.0,
        )
        feats[oi_mom_lag:, :, 2] = oi_lr.astype(np.float32)
        mask[oi_mom_lag:, :, 2] = both_oi.astype(np.uint8)

    # 3. Perp-spot basis pct: 100 * ln(perp/spot) or 100 * prem_index fallback on perp-only
    sp_c = np.asarray(panel.close_p, dtype=np.float64)
    pp_c = np.asarray(panel.perp_close, dtype=np.float64)
    prem = np.asarray(panel.prem_index_close, dtype=np.float64)
    has_sp_pp = traded & (panel.source_code != 2) & np.isfinite(pp_c) & (pp_c > 0.0)
    has_prem_fb = traded & (~has_sp_pp) & np.isfinite(prem)
    basis_val = np.zeros((n_t, n_c), dtype=np.float64)
    basis_val[has_sp_pp] = np.clip(np.log(pp_c[has_sp_pp] / sp_c[has_sp_pp]) * 100.0, -20.0, 20.0)
    basis_val[has_prem_fb] = np.clip(prem[has_prem_fb] * 100.0, -20.0, 20.0)
    m_bas = has_sp_pp | has_prem_fb
    feats[:, :, 3] = np.where(m_bas, basis_val, 0.0).astype(np.float32)
    mask[:, :, 3] = m_bas.astype(np.uint8)

    # 4. Premium index 30d causal z-score
    z_p, m_p = _causal_rolling_zscore_2d(
        prem * 1e3, window=prem_z_win, min_periods=3, clip_abs=10.0
    )
    m_p &= traded.astype(np.uint8)
    feats[:, :, 4] = np.where(m_p > 0, z_p, 0.0).astype(np.float32)
    mask[:, :, 4] = m_p

    # 5. Top-trader L/S position log ratio
    tt = np.asarray(panel.toptrader_ls_pos, dtype=np.float64)
    ok_tt = traded & np.isfinite(tt) & (tt > 1e-6)
    feats[:, :, 5] = np.where(
        ok_tt, np.clip(np.log(np.where(ok_tt, tt, 1.0)), -5.0, 5.0), 0.0
    ).astype(np.float32)
    mask[:, :, 5] = ok_tt.astype(np.uint8)

    # 6. Perp taker L/S volume log ratio
    tk = np.asarray(panel.taker_ls_vol_ratio, dtype=np.float64)
    ok_tk = traded & np.isfinite(tk) & (tk > 1e-6)
    feats[:, :, 6] = np.where(
        ok_tk, np.clip(np.log(np.where(ok_tk, tk, 1.0)), -5.0, 5.0), 0.0
    ).astype(np.float32)
    mask[:, :, 6] = ok_tk.astype(np.uint8)

    # 7. Intraday 1h signed jump ratio (from 24h hourly RV^2 vs BPV_1h; active for ALL 431 coins!)
    rv = np.asarray(panel.rv_1h, dtype=np.float64)
    bpv = np.asarray(panel.bpv_1h, dtype=np.float64)
    op = np.asarray(panel.open_p, dtype=np.float64)
    ok_j = (
        traded
        & (panel.n_1h_bars >= 2)
        & np.isfinite(rv)
        & np.isfinite(bpv)
        & np.isfinite(op)
        & (op > 0.0)
    )
    rv_sq = np.where(ok_j, rv * rv, 0.0)
    j_frac = np.where(ok_j, np.clip((rv_sq - bpv) / (rv_sq + 1e-10), 0.0, 1.0), 0.0)
    sgn = np.where(sp_c >= op, 1.0, -1.0)
    feats[:, :, 7] = np.where(ok_j, sgn * j_frac, 0.0).astype(np.float32)
    mask[:, :, 7] = ok_j.astype(np.uint8)

    # Strict final sanity enforcement: zero NaN/Inf and exact 0.0 where mask == 0
    fin = np.isfinite(feats) & (mask > 0)
    feats = np.where(fin, feats, np.float32(0.0)).astype(np.float32)
    mask = fin.astype(np.uint8)
    return feats, mask


def write_crypto_asset_derivs_csr(
    out_dir: Path | str,
    *,
    features: np.ndarray,
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    crypto_symbols: Sequence[str],
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write ``crypto_asset_derivs_v14`` as bit-packed CSR with ``tickers_subset.json``."""
    indptr, aids, f_csr, m_csr = dense_panel_to_csr(features, mask)
    return write_csr_feature_block(
        out_dir,
        indptr=indptr,
        asset_ids=aids,
        features=f_csr,
        mask=m_csr,
        feature_names=CRYPTO_ASSET_DERIVS_FEATURE_NAMES,
        session_epochs=session_epochs,
        n_assets=len(crypto_symbols),
        bitpack_mask=True,
        tickers_subset=crypto_symbols,
        extra={"block": CRYPTO_ASSET_DERIVS_BLOCK_NAME, **(dict(extra) if extra else {})},
        allow_dead_columns=allow_dead_columns,
    )


# ---------------------------------------------------------------------------
# Crypto Base Session Tensors (exact V14 SessionStore parity, within-crypto ranks)
# ---------------------------------------------------------------------------


def _resolve_torch_device(device: str) -> torch.device:
    """Resolve ``'auto'`` to CUDA if available else CPU, enforcing IEEE FP32 precision."""
    if str(device).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def compute_crypto_base_tensors(
    panel: UnifiedCryptoPanel,
    *,
    device: str = "cpu",
    min_adv_usd: float = 100_000.0,
    target_history: int = 252,
    target_minimum: int = 63,
    reference_session_epochs: np.ndarray | Sequence[int] | None = None,
) -> dict[str, np.ndarray]:
    """Compute all V14 base panel arrays for the crypto asset slice strictly causally (FP32).

    Produces ``base_prices [T, N_c, 24]`` (Gaussian-ranked within crypto so equity rows remain
    bit-identical during merge and crypto vol never pins tails), ``d2_asset_31``, ``d2_regime_18``,
    ``v2_full_33``, ``noise_purity_16``, ``exposures [4]``, ``rmt_loadings [5]``, ``realized_vol``,
    ``adv_usd``, causal targets, and unit-price-invariant investability flags.
    """
    n_t, n_c = panel.n_sessions, panel.n_assets
    o = np.asarray(panel.open_p, dtype=np.float32)
    h = np.asarray(panel.high_p, dtype=np.float32)
    lo = np.asarray(panel.low_p, dtype=np.float32)
    c = np.asarray(panel.close_p, dtype=np.float32)

    flags = compute_crypto_causal_flags(panel, min_adv_usd=min_adv_usd)
    traded_mask = flags["traded_mask"]
    v = np.where(traded_mask, flags["vol_raw"], np.float32(0.0)).astype(np.float32)
    targets = compute_crypto_causal_targets(
        panel,
        history=target_history,
        minimum=target_minimum,
        reference_session_epochs=reference_session_epochs,
    )

    d2_asset_31 = np.zeros((n_t, n_c, 31), dtype=np.float32)
    d2_regime_18 = np.zeros((n_t, 18), dtype=np.float32)
    v2_full_33 = np.zeros((n_t, n_c, 33), dtype=np.float32)
    noise_purity_16 = np.zeros((n_t, n_c, 16), dtype=np.float32)
    base_prices = np.zeros((n_t, n_c, 24), dtype=np.float32)

    active_days = np.flatnonzero(traded_mask.any(axis=1))
    dev = _resolve_torch_device(device)
    autocast_dev = "cuda" if dev.type == "cuda" else "cpu"

    if active_days.size > 0 and n_c > 0:
        first_active = int(active_days[0])
        # 320-session leading NaN/zero pad preserves every <=252d rolling window bit-identically
        t_pad = max(0, first_active - 320)
        off = first_active - t_pad
        m_t = n_t - t_pad

        z_f78 = np.zeros((m_t, n_c, 78), dtype=np.float32)
        z_bool = np.zeros((m_t, n_c), dtype=bool)
        z_m420 = np.full((m_t, 420), np.nan, dtype=np.float32)
        z_2d = np.zeros((m_t, n_c), dtype=np.float32)

        with torch.no_grad(), torch.amp.autocast(device_type=autocast_dev, enabled=False):
            o_t = torch.from_numpy(np.ascontiguousarray(o[t_pad:], dtype=np.float32)).to(dev)
            h_t = torch.from_numpy(np.ascontiguousarray(h[t_pad:], dtype=np.float32)).to(dev)
            l_t = torch.from_numpy(np.ascontiguousarray(lo[t_pad:], dtype=np.float32)).to(dev)
            c_t = torch.from_numpy(np.ascontiguousarray(c[t_pad:], dtype=np.float32)).to(dev)
            v_t = torch.from_numpy(np.ascontiguousarray(v[t_pad:], dtype=np.float32)).to(dev)
            f_t = torch.from_numpy(z_f78).to(dev)
            zb_t = torch.from_numpy(z_bool).to(dev)
            z2_t = torch.from_numpy(z_2d).to(dev)
            m420_t = torch.from_numpy(z_m420).to(dev)

            enr_24 = enrich_full_dataset_sota_torch(
                o_t,
                h_t,
                l_t,
                c_t,
                v_t,
                fundamentals=f_t,
                fundamentals_mask=zb_t,
                news=z2_t,
                news_mask=zb_t,
                charts=z2_t,
                charts_mask=zb_t,
                macro=m420_t,
                macro_mask=zb_t,
            )
            mims = compute_market_indices_and_macro_sota_torch(
                o_t,
                h_t,
                l_t,
                c_t,
                v_t,
                macro=m420_t,
                macro_mask=zb_t,
                macro_layout="encoded_v31_420",
            )
            keep_7 = select_keep_asset_index_macro_features(mims["asset_index_macro_features"])
            d2_sub = (
                torch.nan_to_num(
                    torch.cat([enr_24, keep_7], dim=-1), nan=0.0, posinf=0.0, neginf=0.0
                )
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            d2_asset_31[first_active:] = d2_sub[off:]
            reg_sub = (
                torch.nan_to_num(mims["market_regime_indices"], nan=0.0, posinf=0.0, neginf=0.0)
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            d2_regime_18[first_active:] = reg_sub[off:]
            v2_sub = (
                torch.nan_to_num(
                    enrich_v2_full_torch(
                        o_t,
                        h_t,
                        l_t,
                        c_t,
                        v_t,
                        news=z2_t,
                        news_count=z2_t,
                        news_mask=zb_t,
                        fundamentals=f_t,
                        fundamentals_mask=zb_t,
                        fundamental_layout="encoded_v31_78",
                        charts=z2_t,
                        charts_mask=zb_t,
                    ),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            v2_full_33[first_active:] = v2_sub[off:]
            np_mkt = "US" if panel.market == "CRYPTO" else panel.market
            np_sub = (
                torch.nan_to_num(
                    compute_noise_purity_features_torch(
                        o_t,
                        h_t,
                        l_t,
                        c_t,
                        v_t,
                        market=np_mkt,
                        us_luld_gap_noise=(panel.market == "US"),
                    ),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            noise_purity_16[first_active:] = np_sub[off:]

    # Causal log returns & 21d realized volatility (9A-P1-6: align price floor to 1e-30!)
    c_safe = np.where(
        traded_mask
        & np.isfinite(c)
        & (c >= _MIN_VALID_CRYPTO_PX)
        & (c <= _MAX_VALID_CRYPTO_PX),
        c.astype(np.float64),
        np.nan,
    )
    log_c = np.log(c_safe)
    r1 = np.zeros((n_t, n_c), dtype=np.float32)
    r5 = np.zeros((n_t, n_c), dtype=np.float32)
    r21 = np.zeros((n_t, n_c), dtype=np.float32)
    r63 = np.zeros((n_t, n_c), dtype=np.float32)
    if n_t > 1:
        r1[1:] = np.nan_to_num(np.clip(log_c[1:] - log_c[:-1], -0.5, 0.5), nan=0.0)
    if n_t > 5:
        r5[5:] = np.nan_to_num(np.clip(log_c[5:] - log_c[:-5], -1.0, 1.0), nan=0.0)
    if n_t > 21:
        r21[21:] = np.nan_to_num(np.clip(log_c[21:] - log_c[:-21], -1.0, 1.0), nan=0.0)
    if n_t > 63:
        r63[63:] = np.nan_to_num(np.clip(log_c[63:] - log_c[:-63], -1.5, 1.5), nan=0.0)

    dvol_raw = flags["dollar_vol_raw"]
    log_dvol = np.log1p(np.maximum(dvol_raw, 0.0)).astype(np.float32)
    cs_r2 = np.cumsum((r1 * r1).astype(np.float64), axis=0)
    s2_21 = cs_r2.copy()
    if n_t > 21:
        s2_21[21:] = cs_r2[21:] - cs_r2[:-21]
    cnt_21 = np.minimum(np.arange(1, n_t + 1), 21)[:, None].astype(np.float64)
    vol21 = np.sqrt(np.maximum(s2_21 / cnt_21, 1e-8)).astype(np.float32)
    realized_vol = np.clip(vol21, 0.005, 0.25).astype(np.float32)
    adv_usd = np.where(traded_mask, np.clip(flags["adv_usd_true"], 1.0, 1e12), 0.0).astype(
        np.float32
    )

    # Within-crypto Gaussian rank for base_prices [T, N_c, 24] -> exact N(0, 1) marginals!
    if active_days.size > 0 and n_c > 0:
        first_active = int(active_days[0])
        m_act = n_t - first_active
        b_raw = np.zeros((m_act, n_c, 24), dtype=np.float32)
        b_raw[:, :, 0] = r1[first_active:]
        b_raw[:, :, 1] = r5[first_active:]
        b_raw[:, :, 2] = r21[first_active:]
        b_raw[:, :, 3] = r63[first_active:]
        b_raw[:, :, 4] = vol21[first_active:]
        b_raw[:, :, 5] = log_dvol[first_active:]
        b_raw[:, :, 6:12] = d2_asset_31[first_active:, :, :6]
        b_raw[:, :, 12:24] = d2_asset_31[first_active:, :, 6:18]
        with torch.no_grad(), torch.amp.autocast(device_type=autocast_dev, enabled=False):
            bp_t = gaussian_rank_features(
                torch.from_numpy(b_raw).to(dev),
                mask=torch.from_numpy(np.ascontiguousarray(traded_mask[first_active:]))
                .to(dev)
                .unsqueeze(-1),
            )
            base_prices[first_active:] = (
                torch.nan_to_num(bp_t, nan=0.0, posinf=0.0, neginf=0.0)
                .to(torch.float32)
                .cpu()
                .numpy()
            )

    mod_mask = np.zeros((n_t, n_c, 5), dtype=bool)
    mod_mask[:, :, 0] = traded_mask

    return {
        "traded_mask": traded_mask,
        "target_valid_mask": targets["target_valid_mask"],
        "quarantine_mask": targets["quarantine_mask"],
        "target_y": targets["target_y"],
        "base_prices": base_prices,
        "d2_asset_31": d2_asset_31,
        "d2_regime_18": d2_regime_18,
        "v2_full_33": v2_full_33,
        "noise_purity_16": noise_purity_16,
        "exposures": base_prices[:, :, :4].copy(),
        "rmt_loadings": base_prices[:, :, :5].copy(),
        "mod_mask": mod_mask,
        "realized_vol": realized_vol,
        "adv_usd": adv_usd,
        "price_raw": flags["price_raw"],
        "vol_raw": flags["vol_raw"],
        "dollar_vol_raw": dvol_raw,
        "is_investable_liq": flags["is_investable_liq"],
        "is_microcap_spike_flag": flags["is_microcap_spike_flag"],
    }


# ---------------------------------------------------------------------------
# Per-Asset CSR Feature Blocks for Crypto (quant34, ta_stat_factor, 10tf, traj)
# ---------------------------------------------------------------------------


def _rollup_hourly_to_4h_bars(
    hb: Mapping[str, np.ndarray],
    cutoffs_ms: np.ndarray,
) -> dict[str, np.ndarray]:
    """Causally aggregate hourly bars inside ``[cutoff(t) - 24h, cutoff(t))`` into 4h bars."""
    si = np.asarray(hb["si"], dtype=np.int64)
    if si.size == 0:
        return {
            "si": np.zeros(0, dtype=np.int64),
            "ti": np.zeros(0, dtype=np.int64),
            "o": np.zeros(0, dtype=np.float64),
            "h": np.zeros(0, dtype=np.float64),
            "l": np.zeros(0, dtype=np.float64),
            "c": np.zeros(0, dtype=np.float64),
            "v": np.zeros(0, dtype=np.float64),
            "vw": np.zeros(0, dtype=np.float64),
        }
    ti = np.asarray(hb["ti"], dtype=np.int64)
    ts = np.asarray(hb["ts_ms"], dtype=np.int64)
    o = np.asarray(hb["o"], dtype=np.float64)
    h = np.asarray(hb["h"], dtype=np.float64)
    lo = np.asarray(hb["l"], dtype=np.float64)
    c = np.asarray(hb["c"], dtype=np.float64)
    v = np.asarray(hb["v"], dtype=np.float64)
    qv = np.asarray(hb["qv"], dtype=np.float64)

    # 4h bucket index 0..5 relative to lo_ms = cutoff(si) - 24h
    rel_hr = np.clip((ts - (cutoffs_ms[si] - MS_PER_DAY)) // MS_PER_HOUR, 0, 23)
    b4 = rel_hr // 4
    ord_4 = np.lexsort((ts, b4, si, ti))
    si, ti, b4 = si[ord_4], ti[ord_4], b4[ord_4]
    o, h, lo, c, v, qv = o[ord_4], h[ord_4], lo[ord_4], c[ord_4], v[ord_4], qv[ord_4]

    new_g = np.ones(si.size, dtype=bool)
    new_g[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1]) | (b4[1:] != b4[:-1])
    starts = np.flatnonzero(new_g)
    ends = np.concatenate((starts[1:], [si.size]))
    v_sum = np.add.reduceat(np.maximum(v, 0.0), starts)
    qv_sum = np.add.reduceat(np.maximum(qv, 0.0), starts)
    c_end = c[ends - 1]
    vw = np.where(
        v_sum > _MIN_VALID_CRYPTO_PX,
        qv_sum / np.maximum(v_sum, _MIN_VALID_CRYPTO_PX),
        c_end,
    )
    return {
        "si": si[starts],
        "ti": ti[starts],
        "o": o[starts],
        "h": np.maximum.reduceat(h, starts),
        "l": np.minimum.reduceat(lo, starts),
        "c": c_end,
        "v": v_sum,
        "vw": vw,
    }


def _period_available_epoch_unified(
    tf: str,
    session_epochs: np.ndarray,
    *,
    is_24x7: bool,
) -> np.ndarray:
    """Strictly causal closed-period availability day for both 5-day equity & 7-day 24/7 grids."""
    d = np.asarray(session_epochs, dtype=np.int64)
    if not is_24x7:
        from mars_titan.data.multires_10tf_vectorized_v13 import period_available_epoch

        return period_available_epoch(tf, d)
    if tf == "1w":
        # ISO week ends Sunday (wd == 6, where 1970-01-01 was Thu -> wd = (d + 3) % 7)
        wd = (d + 3) % 7
        return d + (6 - wd)
    out = np.empty_like(d)
    for i, dv in enumerate(d.tolist()):
        cal = _EPOCH_DATE + dt.timedelta(days=int(dv))
        if tf == "1mo":
            nxt = (
                dt.date(cal.year + 1, 1, 1)
                if cal.month == 12
                else dt.date(cal.year, cal.month + 1, 1)
            )
            end_d = nxt - dt.timedelta(days=1)
        elif tf == "1y":
            end_d = dt.date(cal.year, 12, 31)
        else:
            raise ValueError(f"unsupported macro tf {tf!r}")
        out[i] = (end_d - _EPOCH_DATE).days
    return out


def _scale_prices_power_of_2(
    o: np.ndarray,
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    vw: np.ndarray | None = None,
    *,
    v: np.ndarray | None = None,
    group_counts: np.ndarray | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Scale tiny positive OHLCV/VWAP prices (`< 1e-4`) up by exact power-of-2 `ldexp` (9A-P1-6).

    Preserves every mantissa bit, all homogeneous ratios (`c/o`, `h/l`, `(c-vw)/span`,
    and cross-bar `c[k]/c[k-1]` inside each group when `group_counts` is provided), AND
    exact dollar volume `c_s * v_s == c * v` by scaling `v` inversely (`-shift`) when provided!
    """
    o64 = np.asarray(o, dtype=np.float64)
    h64 = np.asarray(h, dtype=np.float64)
    l64 = np.asarray(lo, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)
    vw64 = None if vw is None else np.asarray(vw, dtype=np.float64)
    v64 = None if v is None else np.asarray(v, dtype=np.float64)
    if c64.size == 0:
        return o64, h64, l64, c64, vw64, v64
    # 11A P1-4: Use inclusive >= _MIN_VALID_CRYPTO_PX matching _compute_crypto_traded_mask!
    c_pos = np.where(np.isfinite(c64) & (c64 >= _MIN_VALID_CRYPTO_PX), c64, np.nan)
    o_pos = np.where(np.isfinite(o64) & (o64 >= _MIN_VALID_CRYPTO_PX), o64, np.nan)
    ref = np.where(np.isfinite(c_pos), c_pos, np.where(np.isfinite(o_pos), o_pos, 1.0))
    if group_counts is not None and group_counts.size > 0:
        starts_g = np.concatenate(([0], np.cumsum(group_counts)[:-1]))
        ref_g = np.minimum.reduceat(ref, starts_g)
        need_g = ref_g < 1e-4
        if not bool(np.any(need_g)):
            return o64, h64, l64, c64, vw64, v64
        _, exp_g = np.frexp(np.where(need_g, ref_g, 1.0))
        shift_g = np.where(need_g, np.maximum(0, -exp_g + 1), 0).astype(np.int32)
        shift = np.repeat(shift_g, group_counts)
    else:
        need = ref < 1e-4
        if not bool(np.any(need)):
            return o64, h64, l64, c64, vw64, v64
        _, exp_r = np.frexp(np.where(need, ref, 1.0))
        shift = np.where(need, np.maximum(0, -exp_r + 1), 0).astype(np.int32)
    return (
        np.ldexp(o64, shift),
        np.ldexp(h64, shift),
        np.ldexp(l64, shift),
        np.ldexp(c64, shift),
        None if vw64 is None else np.ldexp(vw64, shift),
        None if v64 is None else np.ldexp(v64, -shift),
    )


def _aggregate_crypto_period_bars(
    tf: str,
    session_epochs: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    raw_dollar_vol: np.ndarray,
    rel_vol: np.ndarray,
    market: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal closed-period ``1w``/``1mo``/``1y`` aggregator supporting 24/7 & US/CN."""
    n_t, n_a = close_p.shape
    out_f = np.zeros((n_t, n_a, len(FEATURES_PER_TF_10)), dtype=np.float32)
    out_m = np.zeros((n_t, n_a), dtype=np.uint8)
    if n_t == 0 or n_a == 0:
        return out_f, out_m

    is_24x7 = market == "CRYPTO" or bool(np.any(((session_epochs + 3) % 7) > 4))
    avail_per_day = _period_available_epoch_unified(tf, session_epochs, is_24x7=is_24x7)
    uniq_avail, inv = np.unique(avail_per_day, return_inverse=True)
    n_per = uniq_avail.size
    ent_win = {"1w": 5, "1mo": 21, "1y": 63}[tf]
    exp_days = (
        CRYPTO_EXPECTED_BARS_PER_TF[tf] if is_24x7 else EXPECTED_BARS_PER_TF_BY_MARKET[market][tf]
    )
    valid_d = np.isfinite(close_p) & (close_p > 0.0) & np.isfinite(open_p) & (open_p > 0.0)
    vol_ent_d = compute_causal_volume_entropy(volume, valid_d, window=ent_win, min_obs=2)
    # Precompute active period row indices ONCE (O(T) instead of O(N_a * n_per * T))
    period_rows: list[tuple[int, np.ndarray]] = []
    any_valid_day = valid_d.any(axis=1)
    for pid in range(n_per):
        rows_p = np.flatnonzero(inv == pid)
        if rows_p.size and bool(any_valid_day[rows_p].any()):
            period_rows.append((pid, rows_p))

    for a in range(n_a):
        p_avail: list[int] = []
        p_o, p_h, p_l, p_c, p_v = [], [], [], [], []
        p_rdv, p_relv, p_ntd, p_rv, p_rvar, p_bvar, p_ent = [], [], [], [], [], [], []
        for pid, sel_all in period_rows:
            sel = sel_all[valid_d[sel_all, a]]
            if sel.size == 0:
                continue
            c_s = close_p[sel, a]
            o_s = open_p[sel, a]
            h_s = high_p[sel, a]
            l_s = low_p[sel, a]
            v_s = np.where(
                np.isfinite(volume[sel, a]) & (volume[sel, a] >= 0.0), volume[sel, a], 0.0
            )
            rdv_s = raw_dollar_vol[sel, a]
            has_rdv = np.isfinite(rdv_s) & (rdv_s > 0.0)
            rdv_tot = float(rdv_s[has_rdv].sum()) if bool(has_rdv.any()) else math.nan
            relv_s = rel_vol[sel, a]
            has_relv = np.isfinite(relv_s) & (relv_s > 0.0)
            relv_tot = float(relv_s[has_relv].sum()) if bool(has_relv.any()) else math.nan
            if sel.size >= 2:
                c_s_safe = np.maximum(c_s, _MIN_VALID_CRYPTO_PX)
                lr = np.clip(np.log(c_s_safe[1:] / c_s_safe[:-1]), -2.0, 2.0)
                rvar = float(np.sum(lr * lr))
                rv = math.sqrt(max(rvar, 0.0))
                bvar = (
                    _HALF_PI * float(np.sum(np.abs(lr[1:]) * np.abs(lr[:-1])))
                    if lr.size >= 2
                    else rvar
                )
            else:
                rvar = rv = bvar = math.nan
            v_pos = v_s[v_s > 0.0]
            if v_pos.size >= 2:
                pv = v_pos / float(v_pos.sum())
                h_in = float(
                    -np.sum(pv * np.log(np.maximum(pv, 1e-15))) / math.log(float(v_pos.size))
                )
                ent_val = float(np.clip(0.5 * h_in + 0.5 * float(vol_ent_d[sel[-1], a]), 0.0, 1.0))
            else:
                ent_val = float(np.clip(vol_ent_d[sel[-1], a], 0.0, 1.0))

            p_avail.append(int(uniq_avail[pid]))
            p_o.append(float(o_s[0]))
            p_h.append(float(np.max(h_s)))
            p_l.append(float(np.min(l_s)))
            p_c.append(float(c_s[-1]))
            p_v.append(float(np.sum(v_s)))
            p_rdv.append(rdv_tot)
            p_relv.append(relv_tot)
            p_ntd.append(float(sel.size))
            p_rv.append(rv)
            p_rvar.append(rvar)
            p_bvar.append(bvar)
            p_ent.append(ent_val)

        if not p_avail:
            continue
        m_p = len(p_avail)
        arr_o = np.asarray(p_o, dtype=np.float64)
        arr_h = np.asarray(p_h, dtype=np.float64)
        arr_l = np.asarray(p_l, dtype=np.float64)
        arr_c = np.asarray(p_c, dtype=np.float64)
        arr_v = np.asarray(p_v, dtype=np.float64)
        arr_rdv = np.asarray(p_rdv, dtype=np.float64)
        arr_relv = np.asarray(p_relv, dtype=np.float64)
        arr_ntd = np.asarray(p_ntd, dtype=np.float64)
        arr_rv = np.asarray(p_rv, dtype=np.float64)
        arr_rvar = np.asarray(p_rvar, dtype=np.float64)
        arr_bvar = np.asarray(p_bvar, dtype=np.float64)
        arr_ent = np.asarray(p_ent, dtype=np.float64)

        dd_arr = np.empty(m_p, dtype=np.float64)
        for k in range(m_p):
            pk = float(arr_h[max(0, k - 3) : k + 1].max())
            dd_arr[k] = max((pk - arr_c[k]) / max(pk, _MIN_VALID_CRYPTO_PX), 0.0)
        arr_c_safe = np.maximum(arr_c, _MIN_VALID_CRYPTO_PX)
        arr_o_safe = np.maximum(arr_o, _MIN_VALID_CRYPTO_PX)
        p_rets = np.full(m_p, np.nan, dtype=np.float64)
        p_rets[0] = math.log(arr_c_safe[0] / arr_o_safe[0])
        if m_p > 1:
            p_rets[1:] = np.clip(np.log(arr_c_safe[1:] / arr_c_safe[:-1]), -2.0, 2.0)
        vr_p = compute_causal_rolling_vr_q4(p_rets, window=16, q=4, min_obs=6)

        arr_vw = np.where(
            np.isfinite(arr_rdv) & (arr_rdv > 0.0) & (arr_v > _MIN_VALID_CRYPTO_PX),
            arr_rdv / np.maximum(arr_v, _MIN_VALID_CRYPTO_PX),
            np.nan,
        )
        so_p, sh_p, sl_p, sc_p, svw_p, sv_p = _scale_prices_power_of_2(
            arr_o, arr_h, arr_l, arr_c, arr_vw, v=arr_v
        )
        feats_p = _microstructure_block(
            tf,
            so_p,
            sh_p,
            sl_p,
            sc_p,
            sv_p if sv_p is not None else arr_v,
            arr_rv,
            n_bars=arr_ntd,
            bipower_var=arr_bvar,
            realized_var=arr_rvar,
            vwap=svw_p,
            vr_hurst=vr_p,
            trailing_dd=dd_arr,
            sub_entropy=arr_ent,
        )
        lr_p = _safe_clip(np.log(arr_c_safe / arr_o_safe), -5.0, 5.0)
        ami_val, _ = compute_unadjusted_amihud(
            lr_p, arr_rdv, fallback_rel_vol=arr_relv, clip_hi=12.0
        )
        feats_p[:, IDX_AMIHUD] = ami_val.astype(np.float32)
        comp_p = np.clip(arr_ntd / max(exp_days, 1.0), 0.0, 1.0)
        feats_p[:, IDX_COMP_ENTROPY] = np.clip(0.5 * comp_p + 0.5 * arr_ent, 0.0, 1.0).astype(
            np.float32
        )

        avail_arr = np.asarray(p_avail, dtype=np.int64)
        pos = np.searchsorted(avail_arr, session_epochs, side="right") - 1
        ok_s = np.flatnonzero(pos >= 0)
        if ok_s.size:
            out_f[ok_s, a, :] = feats_p[pos[ok_s]]
            out_m[ok_s, a] = 1

    return out_f, out_m


def compute_crypto_intraday_10tf_v2(
    panel: UnifiedCryptoPanel,
    *,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal ``intraday_10tf_v2`` for crypto (6/10 live TFs: ``1h..1y``).

    Populates ``1h, 4h, 1d, 1w, 1mo, 1y`` with 100% real data from Binance 1h + v11 daily bars,
    and leaves ``1m, 5m, 15m, 30m`` explicitly masked (``0.0``, ``mask = 0``).
    Returns ``(features [T, N_c, 10, 16] float32, mask [T, N_c, 10] uint8)``.
    """
    mkt = panel.market
    se = panel.session_epochs
    n_t, n_c = panel.n_sessions, panel.n_assets
    feats = np.zeros((n_t, n_c, len(TIMEFRAMES_10), len(FEATURES_PER_TF_10)), dtype=np.float32)
    mask = np.zeros((n_t, n_c, len(TIMEFRAMES_10)), dtype=np.uint8)
    if n_t == 0 or n_c == 0:
        return feats, mask

    cutoffs_ms = session_close_cutoff_utc_ms_unified(
        mkt, se, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )
    o_d = np.asarray(panel.open_p, dtype=np.float64)
    h_d = np.asarray(panel.high_p, dtype=np.float64)
    l_d = np.asarray(panel.low_p, dtype=np.float64)
    c_d = np.asarray(panel.close_p, dtype=np.float64)
    v_d = np.nan_to_num(np.asarray(panel.base_vol, dtype=np.float64), nan=0.0)
    rdv = np.asarray(panel.quote_vol, dtype=np.float64)
    rel_vol = _trailing_relative_volume(v_d)
    # 10A-P1-2: Enforce shared _compute_crypto_traded_mask (base_vol > 0 & qv <= 1e30)
    traded_d, _, _ = _compute_crypto_traded_mask(c_d, v_d, rdv)
    valid_d = traded_d & np.isfinite(o_d) & (o_d > 0.0)
    # Mask untraded sessions to NaN/0.0 so macro TFs (1w/1mo/1y) never aggregate untraded bars!
    o_d_tr = np.where(valid_d, o_d, np.nan)
    h_d_tr = np.where(valid_d, h_d, np.nan)
    l_d_tr = np.where(valid_d, l_d, np.nan)
    c_d_tr = np.where(valid_d, c_d, np.nan)
    v_d_tr = np.where(valid_d, v_d, 0.0)
    rdv_tr = np.where(valid_d, rdv, 0.0)
    exp_map = (
        CRYPTO_EXPECTED_BARS_PER_TF if mkt == "CRYPTO" else EXPECTED_BARS_PER_TF_BY_MARKET[mkt]
    )

    # 1. Daily 1d TF (with causal VR, volume entropy, unadjusted Amihud, and 5d coherence)
    prev_c = np.ones_like(c_d)
    if n_t > 1:
        prev_c[1:] = np.where(valid_d[:-1], c_d[:-1], 1.0)
    has_cc = valid_d & np.vstack((np.zeros((1, n_c), dtype=bool), valid_d[:-1]))
    cc_ret = np.where(
        has_cc, np.clip(np.log(np.where(valid_d, c_d, 1.0) / prev_c), -2.0, 2.0), np.nan
    )
    vr_1d = compute_causal_rolling_vr_q4(cc_ret, window=16, q=4, min_obs=6)
    ent_1d = compute_causal_volume_entropy(v_d, valid_d, window=21, min_obs=2)
    comp_1d = compute_causal_session_completeness(valid_d, window=21)
    comp_ent_1d = np.clip(0.5 * comp_1d + 0.5 * ent_1d, 0.0, 1.0)

    r5d_ref = np.zeros((n_t, n_c), dtype=np.float64)
    v5d_ref = np.zeros((n_t, n_c), dtype=np.float64)
    obs_5d = np.zeros((n_t, n_c), dtype=bool)

    si_d, ti_d = np.nonzero(valid_d)
    if si_d.size:
        vw_d = np.where(
            v_d[si_d, ti_d] > _MIN_VALID_CRYPTO_PX,
            rdv[si_d, ti_d] / np.maximum(v_d[si_d, ti_d], _MIN_VALID_CRYPTO_PX),
            c_d[si_d, ti_d],
        )
        rv_in = panel.rv_1h[si_d, ti_d]
        so_1d, sh_1d, sl_1d, sc_1d, svw_1d, sv_1d = _scale_prices_power_of_2(
            o_d[si_d, ti_d],
            h_d[si_d, ti_d],
            l_d[si_d, ti_d],
            c_d[si_d, ti_d],
            vw_d,
            v=v_d[si_d, ti_d],
        )
        f1d = _microstructure_block(
            "1d",
            so_1d,
            sh_1d,
            sl_1d,
            sc_1d,
            sv_1d if sv_1d is not None else v_d[si_d, ti_d],
            rv_in,
            n_bars=1.0,
            vwap=svw_1d,
            vr_hurst=vr_1d[si_d, ti_d],
            sub_entropy=ent_1d[si_d, ti_d],
        )
        co_lr_1d = _safe_clip(
            np.log(
                np.maximum(c_d[si_d, ti_d], _MIN_VALID_CRYPTO_PX)
                / np.maximum(o_d[si_d, ti_d], _MIN_VALID_CRYPTO_PX)
            ),
            -5.0,
            5.0,
        )
        ami_1d, _ = compute_unadjusted_amihud(
            co_lr_1d, rdv[si_d, ti_d], fallback_rel_vol=rel_vol[si_d, ti_d], clip_hi=12.0
        )
        f1d[:, IDX_AMIHUD] = ami_1d.astype(np.float32)
        f1d[:, IDX_COMP_ENTROPY] = comp_ent_1d[si_d, ti_d].astype(np.float32)
        feats[si_d, ti_d, IDX_1D, :] = f1d
        mask[si_d, ti_d, IDX_1D] = 1

        # Causal 5-session coherence reference (reused by 1d, 1h & 4h so 1h/4h never compare
        # against the identical 24h bar open-to-close return & rv_1h -> eliminates 99.2% == 1.0!)
        r1d_mat = feats[:, :, IDX_1D, 0].astype(np.float64)
        v1d_mat = feats[:, :, IDX_1D, 1].astype(np.float64)
        m1d_mat = mask[:, :, IDX_1D] > 0
        for t in range(1, n_t):
            lo_w = max(0, t - 5)
            cnt_v = m1d_mat[lo_w:t].sum(axis=0)
            has_ref = m1d_mat[t] & (cnt_v >= 1)
            if bool(has_ref.any()):
                r_sum = np.where(m1d_mat[lo_w : t + 1], r1d_mat[lo_w : t + 1], 0.0).sum(axis=0)
                v_mean = np.where(m1d_mat[lo_w:t], v1d_mat[lo_w:t], 0.0).sum(axis=0) / np.maximum(
                    cnt_v, 1
                )
                r5d_ref[t, has_ref] = r_sum[has_ref]
                v5d_ref[t, has_ref] = np.maximum(v_mean[has_ref], 1e-4)
                obs_5d[t, has_ref] = True
        f1d_coh = feats[si_d, ti_d, IDX_1D, :].copy()
        apply_cross_scale(
            "1d", f1d_coh, r5d_ref[si_d, ti_d], v5d_ref[si_d, ti_d], obs_5d[si_d, ti_d]
        )
        feats[si_d, ti_d, IDX_1D, IDX_COHERENCE] = f1d_coh[:, IDX_COHERENCE]

    # 2. Macro closed-period TFs (1w, 1mo, 1y)
    r1d_grid = feats[:, :, IDX_1D, 0]
    v1d_grid = feats[:, :, IDX_1D, 1]
    obs1d_grid = mask[:, :, IDX_1D] > 0
    for tf in MACRO_TIMEFRAMES:
        tf_idx = TIMEFRAMES_10.index(tf)
        fm, mm = _aggregate_crypto_period_bars(
            tf, se, o_d_tr, h_d_tr, l_d_tr, c_d_tr, v_d_tr, rdv_tr, rel_vol, mkt
        )
        # 10A-P1-2: Gate macro TF publication strictly on traded_d so untraded rows stay mask=0!
        mm &= traded_d.astype(np.uint8)
        sel_s, sel_a = np.nonzero(mm > 0)
        if sel_s.size:
            f_cells = fm[sel_s, sel_a].copy()
            apply_cross_scale(
                tf,
                f_cells,
                r1d_grid[sel_s, sel_a],
                v1d_grid[sel_s, sel_a],
                obs1d_grid[sel_s, sel_a],
            )
            feats[sel_s, sel_a, tf_idx, :] = f_cells
            mask[sel_s, sel_a, tf_idx] = 1

    # 3. Intraday 1h and 4h TFs from causal Binance hourly bars
    hb = panel.hourly_bars
    if len(hb["si"]) > 0:
        b1h_v = np.asarray(hb["v"], dtype=np.float64)
        b1h_qv = np.asarray(hb["qv"], dtype=np.float64)
        b1h_c = np.asarray(hb["c"], dtype=np.float64)
        bars_by_tf = {
            "1h": {
                "si": np.asarray(hb["si"], dtype=np.int64),
                "ti": np.asarray(hb["ti"], dtype=np.int64),
                "o": np.asarray(hb["o"], dtype=np.float64),
                "h": np.asarray(hb["h"], dtype=np.float64),
                "l": np.asarray(hb["l"], dtype=np.float64),
                "c": b1h_c,
                "v": b1h_v,
                "vw": np.where(
                    b1h_v > _MIN_VALID_CRYPTO_PX,
                    b1h_qv / np.maximum(b1h_v, _MIN_VALID_CRYPTO_PX),
                    b1h_c,
                ),
            },
            "4h": _rollup_hourly_to_4h_bars(hb, cutoffs_ms),
        }
        for tf in ("1h", "4h"):
            tf_idx = TIMEFRAMES_10.index(tf)
            bars = bars_by_tf[tf]
            b_si, b_ti = bars["si"], bars["ti"]
            if b_si.size == 0:
                continue
            # 10A-P1-2: Filter hourly/4h bars strictly to traded_d sessions!
            keep_tr = traded_d[b_si, b_ti]
            if not bool(keep_tr.all()):
                if not bool(keep_tr.any()):
                    continue
                bars = {k_b: v_b[keep_tr] for k_b, v_b in bars.items()}
                b_si, b_ti = bars["si"], bars["ti"]
            new_g = np.ones(b_si.size, dtype=bool)
            new_g[1:] = (b_ti[1:] != b_ti[:-1]) | (b_si[1:] != b_si[:-1])
            starts = np.flatnonzero(new_g)
            ends = np.concatenate((starts[1:], [b_si.size]))
            counts = ends - starts
            g_si, g_ti = b_si[starts], b_ti[starts]
            so_g, sh_g, sl_g, sc_g, svw_g, sv_g = _scale_prices_power_of_2(
                bars["o"],
                bars["h"],
                bars["l"],
                bars["c"],
                bars["vw"],
                v=bars["v"],
                group_counts=counts,
            )
            f_tf = aggregate_intraday_groups(
                tf,
                counts,
                so_g,
                sh_g,
                sl_g,
                sc_g,
                sv_g if sv_g is not None else bars["v"],
                svw_g,
            )
            # Fix n==2 jump proxy
            need_j2 = counts == 2
            if bool(need_j2.any()):
                lr_g = f_tf[need_j2, 0].astype(np.float64)
                hl_g = np.maximum(
                    f_tf[need_j2, IDX_PARKINSON].astype(np.float64) * _SQRT_4LN2, 1e-6
                )
                j_alt = np.clip(1.0 - np.abs(lr_g) / hl_g, 0.0, 1.0)
                f_tf[need_j2, IDX_SIGNED_JUMP] = (np.where(lr_g >= 0.0, 1.0, -1.0) * j_alt).astype(
                    np.float32
                )

            # Multi-session causal rolling VR & completeness+entropy
            sess_vol = np.zeros((n_t, n_c), dtype=np.float64)
            sess_nb = np.zeros((n_t, n_c), dtype=np.float64)
            sess_obs = np.zeros((n_t, n_c), dtype=bool)
            sess_vol[g_si, g_ti] = np.add.reduceat(np.maximum(bars["v"], 0.0), starts)
            sess_nb[g_si, g_ti] = counts.astype(np.float64)
            sess_obs[g_si, g_ti] = True

            vr_roll = np.zeros((n_t, n_c), dtype=np.float64)
            for a in np.unique(g_ti).tolist():
                ba = np.flatnonzero(b_ti == a)
                if ba.size < 6:
                    continue
                r_a = np.clip(
                    np.log(
                        np.maximum(bars["c"][ba], _MIN_VALID_CRYPTO_PX)
                        / np.maximum(bars["o"][ba], _MIN_VALID_CRYPTO_PX)
                    ),
                    -2.0,
                    2.0,
                )
                vr_a = compute_causal_rolling_vr_q4(r_a, window=16, q=4, min_obs=6)
                si_a = b_si[ba]
                s_end = np.concatenate((np.flatnonzero(si_a[1:] != si_a[:-1]), [si_a.size - 1]))
                vr_roll[si_a[s_end], a] = vr_a[s_end]

            need_vr = (tf == "4h") | (counts < 5)
            f_tf[need_vr, IDX_VR_HURST] = vr_roll[g_si[need_vr], g_ti[need_vr]].astype(np.float32)

            ent_roll = compute_causal_volume_entropy(sess_vol, sess_obs, window=16, min_obs=2)
            exp_tf = max(float(exp_map[tf]), 1.0)
            comp_tf = np.clip(
                np.log1p(np.maximum(sess_nb[g_si, g_ti], 1.0)) / max(math.log1p(exp_tf), 1e-6),
                0.0,
                1.0,
            )
            f_tf[:, IDX_COMP_ENTROPY] = np.clip(
                0.5 * comp_tf + 0.5 * ent_roll[g_si, g_ti], 0.0, 1.0
            ).astype(np.float32)

            apply_cross_scale(
                tf,
                f_tf,
                r5d_ref[g_si, g_ti],
                v5d_ref[g_si, g_ti],
                obs_5d[g_si, g_ti],
            )
            feats[g_si, g_ti, tf_idx, :] = np.nan_to_num(f_tf, nan=0.0, posinf=0.0, neginf=0.0)
            mask[g_si, g_ti, tf_idx] = 1

    # Enforce strict zero where masked
    obs_exp = mask[:, :, :, None] > 0
    feats = np.where(obs_exp & np.isfinite(feats), feats, np.float32(0.0)).astype(np.float32)
    return feats, mask


def compute_crypto_intraday_traj_v2(
    panel: UnifiedCryptoPanel,
    *,
    n_slices: int | None = None,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal ``intraday_traj_v2`` ``[T, N_c, S, 6]`` from trailing 24h 1h bars.

    Partitions the 24 hourly slots of ``[cutoff(t) - 24h, cutoff(t))`` into ``S`` chronological
    slices (``S = 13`` US, ``S = 8`` CN, ``S = 12`` CRYPTO) and computes the exact 6 trajectory
    channels via :func:`trajectory_slices`.
    """
    mkt = panel.market
    s_cnt = int(n_slices) if n_slices is not None else int(CRYPTO_TRAJ_SLICES_BY_MARKET[mkt])
    n_t, n_c = panel.n_sessions, panel.n_assets
    feats = np.zeros((n_t, n_c, s_cnt, len(TRAJ_FEATURES_6)), dtype=np.float32)
    mask = np.zeros((n_t, n_c, s_cnt), dtype=np.uint8)
    hb = panel.hourly_bars
    if n_t == 0 or n_c == 0 or len(hb["si"]) == 0:
        return feats, mask

    cutoffs_ms = session_close_cutoff_utc_ms_unified(
        mkt,
        panel.session_epochs,
        dst_aware=dst_aware,
        respect_us_early_close=respect_us_early_close,
    )
    si = np.asarray(hb["si"], dtype=np.int64)
    ti = np.asarray(hb["ti"], dtype=np.int64)
    ts = np.asarray(hb["ts_ms"], dtype=np.int64)
    o = np.asarray(hb["o"], dtype=np.float64)
    h = np.asarray(hb["h"], dtype=np.float64)
    lo = np.asarray(hb["l"], dtype=np.float64)
    c = np.asarray(hb["c"], dtype=np.float64)
    v = np.asarray(hb["v"], dtype=np.float64)
    qv = np.asarray(hb["qv"], dtype=np.float64)

    # 10A-P1-2: Gate trajectory slices strictly to traded sessions!
    traded_d, _, _ = _compute_crypto_traded_mask(panel.close_p, panel.base_vol, panel.quote_vol)
    keep_tr = traded_d[si, ti]
    if not bool(keep_tr.any()):
        return feats, mask
    if not bool(keep_tr.all()):
        si, ti, ts = si[keep_tr], ti[keep_tr], ts[keep_tr]
        o, h, lo, c, v, qv = (
            o[keep_tr],
            h[keep_tr],
            lo[keep_tr],
            c[keep_tr],
            v[keep_tr],
            qv[keep_tr],
        )

    rel_hr = np.clip((ts - (cutoffs_ms[si] - MS_PER_DAY)) // MS_PER_HOUR, 0, 23)
    sl_idx = np.clip((rel_hr * s_cnt) // 24, 0, s_cnt - 1).astype(np.int64)

    ord_s = np.lexsort((ts, sl_idx, si, ti))
    si, ti, sl_idx = si[ord_s], ti[ord_s], sl_idx[ord_s]
    o, h, lo, c, v, qv = o[ord_s], h[ord_s], lo[ord_s], c[ord_s], v[ord_s], qv[ord_s]

    # Collapse multiple 1h bars that fall into the same (ti, si, sl_idx) slice
    new_sl = np.ones(si.size, dtype=bool)
    new_sl[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1]) | (sl_idx[1:] != sl_idx[:-1])
    st_sl = np.flatnonzero(new_sl)
    en_sl = np.concatenate((st_sl[1:], [si.size]))

    s_si = si[st_sl]
    s_ti = ti[st_sl]
    s_slot = sl_idx[st_sl]
    s_o = o[st_sl]
    s_h = np.maximum.reduceat(h, st_sl)
    s_l = np.minimum.reduceat(lo, st_sl)
    s_c = c[en_sl - 1]
    s_v = np.add.reduceat(np.maximum(v, 0.0), st_sl)
    s_qv = np.add.reduceat(np.maximum(qv, 0.0), st_sl)
    s_vw = np.where(
        s_v > _MIN_VALID_CRYPTO_PX,
        s_qv / np.maximum(s_v, _MIN_VALID_CRYPTO_PX),
        s_c,
    )

    # Group consecutive slices per (ti, si) session
    new_sess = np.ones(s_si.size, dtype=bool)
    new_sess[1:] = (s_ti[1:] != s_ti[:-1]) | (s_si[1:] != s_si[:-1])
    st_sess = np.flatnonzero(new_sess)
    en_sess = np.concatenate((st_sess[1:], [s_si.size]))
    counts = en_sess - st_sess

    # 9A-P1-6: Power-of-2 per-session scaling preserves exact slice ratios for 1e-15..2e-15 coins!
    so_t, sh_t, sl_t, sc_t, svw_t, sv_t = _scale_prices_power_of_2(
        s_o, s_h, s_l, s_c, s_vw, v=s_v, group_counts=counts
    )
    traj_rows = trajectory_slices(
        s_cnt, counts, so_t, sh_t, sl_t, sc_t, sv_t if sv_t is not None else s_v, svw_t
    )
    traj_rows = np.nan_to_num(traj_rows, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    feats[s_si, s_ti, s_slot, :] = traj_rows
    mask[s_si, s_ti, s_slot] = 1
    return feats, mask


def compute_crypto_per_asset_blocks(
    panel: UnifiedCryptoPanel,
    *,
    device: str = "cpu",
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute all 5 per-asset crypto feature blocks strictly causally (FP32 + uint8 masks).

    Returns a dict keyed by canonical block name:
      * ``quant34_v2``             -> ``([T, N_c, 34], [T, N_c, 34])``
      * ``ta_stat_factor_v14``     -> ``([T, N_c, 74], [T, N_c, 74])``
      * ``intraday_10tf_v2``       -> ``([T, N_c, 10, 16], [T, N_c, 10])``
      * ``intraday_traj_v2``       -> ``([T, N_c, S, 6], [T, N_c, S])``
      * ``crypto_asset_derivs_v14`` -> ``([T, N_c, 8], [T, N_c, 8])``
    """
    mkt_q = "US" if panel.market == "CRYPTO" else panel.market
    n_t, n_c = panel.n_sessions, panel.n_assets
    dev_str = str(_resolve_torch_device(device))
    # 10A-P1-2: Shared traded predicate across all 5 crypto per-asset feature blocks!
    traded, _, _ = _compute_crypto_traded_mask(panel.close_p, panel.base_vol, panel.quote_vol)
    active_days = np.flatnonzero(traded.any(axis=1))
    q34_f = np.zeros((n_t, n_c, len(QUANT34_FEATURE_NAMES)), dtype=np.float32)
    q34_m = np.zeros((n_t, n_c, len(QUANT34_FEATURE_NAMES)), dtype=np.uint8)
    ta_f = np.zeros((n_t, n_c, len(TA_STAT_FACTOR_NAMES)), dtype=np.float32)
    ta_m = np.zeros((n_t, n_c, len(TA_STAT_FACTOR_NAMES)), dtype=np.uint8)

    if active_days.size > 0 and n_c > 0:
        first_active = int(active_days[0])
        # 320-session leading NaN/zero pad keeps all <=252d rolling windows bit-identical
        t_pad = max(0, first_active - 320)
        off = first_active - t_pad
        tr_pad = traded[t_pad:]
        o_pad = np.where(tr_pad, panel.open_p[t_pad:], np.nan)
        h_pad = np.where(tr_pad, panel.high_p[t_pad:], np.nan)
        l_pad = np.where(tr_pad, panel.low_p[t_pad:], np.nan)
        c_pad = np.where(tr_pad, panel.close_p[t_pad:], np.nan)
        v_pad = np.where(tr_pad, np.nan_to_num(panel.base_vol[t_pad:], nan=0.0), 0.0)
        qv_pad = np.where(tr_pad, np.nan_to_num(panel.quote_vol[t_pad:], nan=0.0), 0.0)
        # 11A P1-4: Strictly causal per-asset power-of-2 OHLC + volume conditioning for quant34_v2
        # using ONLY each asset's first valid bar (ZERO lookahead, exact mantissa preservation,
        # raw_dollar_vol=qv_pad untouched!). Prevents low-price/extreme-vol clamps in quant34_v2
        # across [1e-30, 1e30] for BOTH moderate base_vol (e.g. 1e3) and physical base_vol (1e28).
        o_q34 = o_pad.copy()
        h_q34 = h_pad.copy()
        l_q34 = l_pad.copy()
        c_q34 = c_pad.copy()
        v_q34 = v_pad.copy()
        for a_idx in range(n_c):
            vc_a = np.isfinite(c_pad[:, a_idx]) & (c_pad[:, a_idx] >= _MIN_VALID_CRYPTO_PX)
            if not bool(vc_a.any()):
                continue
            c0_a = float(c_pad[int(np.argmax(vc_a)), a_idx])
            if c0_a < 1e-4 or c0_a > 1e8:
                p_sh = int(-np.frexp(c0_a)[1] + 1)
                o_q34[:, a_idx] = np.ldexp(o_q34[:, a_idx], p_sh)
                h_q34[:, a_idx] = np.ldexp(h_q34[:, a_idx], p_sh)
                l_q34[:, a_idx] = np.ldexp(l_q34[:, a_idx], p_sh)
                c_q34[:, a_idx] = np.ldexp(c_q34[:, a_idx], p_sh)
                c0_s = float(np.ldexp(c0_a, p_sh))
            else:
                c0_s = c0_a
            vv_a = np.isfinite(v_pad[:, a_idx]) & (v_pad[:, a_idx] > 0.0)
            if bool(vv_a.any()):
                v0_a = float(v_pad[int(np.argmax(vv_a)), a_idx])
                eff_v0 = v0_a * (c0_s / 100.0)
                if math.isfinite(eff_v0) and eff_v0 > 0.0 and (eff_v0 < 1e2 or eff_v0 > 1e10):
                    v_sh = int(18 - np.frexp(eff_v0)[1])
                    v_q34[:, a_idx] = np.ldexp(v_q34[:, a_idx], v_sh)
        panel_dict = {
            "open": o_q34,
            "high": h_q34,
            "low": l_q34,
            "close": c_q34,
            "volume": v_q34,
        }
        q34_sub_f, q34_sub_m = compute_quant34_v2(
            panel_dict,
            market=mkt_q,
            raw_dollar_vol=qv_pad,
            asset_chunk=128,
        )
        q34_f[first_active:] = q34_sub_f[off:]
        q34_m[first_active:] = q34_sub_m[off:]
        q34_m &= traded[:, :, None].astype(np.uint8)
        q34_f = np.where(q34_m > 0, q34_f, np.float32(0.0)).astype(np.float32)

        # Causal 6-factor returns constructed strictly from the crypto cross-section
        crypto_fac6 = build_causal_panel_factors_6(
            c_pad,
            qv_pad,
        )
        ta_sub_f, ta_sub_m = compute_ta_stat_factor_v14(
            o_pad,
            h_pad,
            l_pad,
            c_pad,
            v_pad,
            dollar_vol=qv_pad,
            raw_close=c_pad,
            session_epochs=panel.session_epochs[t_pad:],
            factor_returns=crypto_fac6,
            device=dev_str,
            asset_chunk_size=128,
            allow_causal_proxy_fallback=False,
        )
        ta_f[first_active:] = ta_sub_f[off:]
        ta_m[first_active:] = ta_sub_m[off:]
        ta_m &= traded[:, :, None].astype(np.uint8)
        ta_f = np.where(ta_m > 0, ta_f, np.float32(0.0)).astype(np.float32)

    tf10_f, tf10_m = compute_crypto_intraday_10tf_v2(
        panel, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )
    traj_f, traj_m = compute_crypto_intraday_traj_v2(
        panel, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )
    deriv_f, deriv_m = compute_crypto_asset_derivs_v14(panel)

    return {
        "quant34_v2": (q34_f, q34_m),
        "ta_stat_factor_v14": (ta_f, ta_m),
        "intraday_10tf_v2": (tf10_f, tf10_m),
        "intraday_traj_v2": (traj_f, traj_m),
        CRYPTO_ASSET_DERIVS_BLOCK_NAME: (deriv_f, deriv_m),
    }


def write_crypto_overlay_csr_blocks(
    blocks_market_root: Path | str,
    *,
    panel: UnifiedCryptoPanel,
    block_tensors: Mapping[str, tuple[np.ndarray, np.ndarray]],
    overlay_subdir: str = "crypto_overlay",
    derivs_subdir: str = CRYPTO_ASSET_DERIVS_BLOCK_NAME,
    allow_dead_on_crypto_overlay: bool = True,
    allow_dead_on_derivs: bool = False,
) -> dict[str, dict[str, Any]]:
    """Write the 4 Option-1 CSR crypto overlays + standalone ``crypto_asset_derivs_v14``.

    Each overlay is a self-contained, SHA-256-verified ``v14_csr_block_1`` directory under
    ``<blocks_market_root>/<block_name>/<overlay_subdir>/`` keyed by ``tickers_subset.json``
    (crypto symbols only). Peak transient disk is ``~416 MiB`` total (0 bytes rewritten on
    existing multi-GB equity blocks!).
    """
    b_root = refuse_sealed_path(blocks_market_root)
    se = panel.session_epochs
    syms = panel.symbols
    s_cnt = CRYPTO_TRAJ_SLICES_BY_MARKET[panel.market]
    traj_names = tuple(f"s{s:02d}:{ch}" for s in range(s_cnt) for ch in TRAJ_FEATURES_6)

    specs: list[tuple[str, tuple[str, ...], bool, bool]] = [
        ("quant34_v2", QUANT34_FEATURE_NAMES, True, allow_dead_on_crypto_overlay),
        ("ta_stat_factor_v14", TA_STAT_FACTOR_NAMES, True, allow_dead_on_crypto_overlay),
        ("intraday_10tf_v2", INTRADAY_10TF_V2_FLAT_NAMES, True, allow_dead_on_crypto_overlay),
        ("intraday_traj_v2", traj_names, True, allow_dead_on_crypto_overlay),
    ]
    manifests: dict[str, dict[str, Any]] = {}
    for bname, fnames, bitpack, allow_dead in specs:
        if bname not in block_tensors:
            continue
        f_arr, m_arr = block_tensors[bname]
        indptr, aids, f_csr, m_csr = dense_panel_to_csr(f_arr, m_arr)
        out_p = b_root / bname / overlay_subdir
        man = write_csr_feature_block(
            out_p,
            indptr=indptr,
            asset_ids=aids,
            features=f_csr,
            mask=m_csr,
            feature_names=fnames,
            session_epochs=se,
            n_assets=len(syms),
            bitpack_mask=bitpack,
            tickers_subset=syms,
            extra={
                "block": bname,
                "overlay_role": "crypto_unified_v14",
                "market": panel.market,
            },
            allow_dead_columns=allow_dead,
        )
        manifests[bname] = man

    if CRYPTO_ASSET_DERIVS_BLOCK_NAME in block_tensors:
        df, dm = block_tensors[CRYPTO_ASSET_DERIVS_BLOCK_NAME]
        manifests[CRYPTO_ASSET_DERIVS_BLOCK_NAME] = write_crypto_asset_derivs_csr(
            b_root / derivs_subdir,
            features=df,
            mask=dm,
            session_epochs=se,
            crypto_symbols=syms,
            extra={"market": panel.market, "crypto_meta": dict(panel.metadata)},
            allow_dead_columns=allow_dead_on_derivs,
        )
    return manifests


# ---------------------------------------------------------------------------
# 3-Way Fairness Evaluation Slice Helper (Unified / Equities-only / Crypto-only)
# ---------------------------------------------------------------------------


def _slice_npz_dict_by_row_mask(
    arr: Mapping[str, np.ndarray],
    row_mask: np.ndarray,
    *,
    min_assets_per_session: int = 2,
) -> dict[str, np.ndarray]:
    """Slice a canonical NPZ split dict strictly by boolean ``row_mask``, rebuilding ``bounds``."""
    bounds = np.asarray(arr["bounds"], dtype=np.int64)
    n_tot = int(arr["pred"].shape[0])
    rm = np.asarray(row_mask, dtype=bool).reshape(-1)
    if rm.shape[0] != n_tot:
        raise ValueError(f"row_mask len {rm.shape[0]} != n_tot {n_tot}")

    parts: list[np.ndarray] = []
    new_b: list[tuple[int, int]] = []
    off = 0
    for lo, hi in bounds:
        idx_s = np.nonzero(rm[int(lo) : int(hi)])[0] + int(lo)
        if idx_s.size >= int(min_assets_per_session):
            parts.append(idx_s)
            new_b.append((off, off + int(idx_s.size)))
            off += int(idx_s.size)

    idx = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
    out: dict[str, np.ndarray] = {}
    for k, v in arr.items():
        if k == "bounds":
            out[k] = np.asarray(new_b, dtype=np.int64).reshape(-1, 2)
        elif isinstance(v, np.ndarray) and v.ndim >= 1 and int(v.shape[0]) == n_tot:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def summarize_three_way_slices(
    arr: Mapping[str, np.ndarray],
    *,
    min_assets_per_session: int = 2,
) -> dict[str, dict[str, Any]]:
    """Partition a canonical NPZ split into Unified, Equities-only, and Crypto-only slices.

    Backward-compatible with legacy equity-only NPZs (missing ``is_crypto`` defaults to all-False).
    """
    n_tot = int(arr["pred"].shape[0])
    is_crypto = (
        np.asarray(arr["is_crypto"], dtype=bool).reshape(-1)
        if "is_crypto" in arr
        else np.zeros(n_tot, dtype=bool)
    )
    tv = (
        np.asarray(arr["target_valid"], dtype=bool).reshape(-1)
        if "target_valid" in arr
        else np.ones(n_tot, dtype=bool)
    )
    slices = {
        "unified": _slice_npz_dict_by_row_mask(
            arr, tv, min_assets_per_session=min_assets_per_session
        ),
        "equities_only": _slice_npz_dict_by_row_mask(
            arr, tv & (~is_crypto), min_assets_per_session=min_assets_per_session
        ),
        "crypto_only": _slice_npz_dict_by_row_mask(
            arr, tv & is_crypto, min_assets_per_session=min_assets_per_session
        ),
    }
    out: dict[str, dict[str, Any]] = {}
    for name, sub in slices.items():
        b = np.asarray(sub["bounds"], dtype=np.int64)
        out[name] = {
            "n_rows": int(sub["pred"].shape[0]),
            "n_sessions": int(b.shape[0]),
            "n_crypto_rows": (
                int(np.asarray(sub["is_crypto"], dtype=bool).sum()) if "is_crypto" in sub else 0
            ),
            "slice": sub,
        }
    return out
