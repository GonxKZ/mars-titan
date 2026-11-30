"""Survivorship-free causal crypto 24/7 context block v2 for Dataset V14.

Joins market-wide crypto spot, perpetual futures, funding, 1h microstructure, and optional
Binance derivatives (premium index basis, open interest, top-trader L/S, taker vol ratio)
onto BOTH modern (2000+/2006+) and continuous century (1926+/1993+) equity session calendars.

Hard invariants (fail-closed):
  * Strict survivorship-free universe: excludes leveraged tokens
    (``*UPUSDT``, ``*DOWNUSDT``, ``*BULLUSDT``, ``*BEARUSDT``) while keeping ALL real spot
    pairs (including 106 delisted) and ALL UM perpetual pairs (including 12 delisted).
  * Strict market-close UTC cutoff (EXACT 0.0 future-mutation diff):
      - US: hourly bars strictly ending before NYSE close (``16:00 America/New_York``, i.e.
        ``20:00 UTC`` EDT / ``21:00 UTC`` EST, or ``13:00 ET`` on early-close dates; never
        midnight UTC of ``d + 1``!).
      - CN: hourly bars strictly ending before Shanghai close (``15:00 Asia/Shanghai`` ==
        exact ``07:00 UTC`` of date ``d``).
      - Pre-Binance daily bars (2014-09-17..2017-08-17): only UTC days whose close
        ``23:59:59.999 UTC`` is strictly before ``cutoff_utc(market, d)`` (i.e. ``<= d - 1``).
  * Strict ``< 2024-01-01`` (``day_int < 19723``) seal; ``holdout_2024`` paths refused.
  * Strict IEEE FP32 features with explicit ``uint8`` 0/1 mask, 0 NaN/Inf, 0 nonzero where
    masked, and fail-closed zero-dead/constant-column verification.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    assert_pre2024_days,
    iso_dates_to_epoch_days,
    refuse_sealed_path,
    sha256_file,
    write_feature_block,
)
from mars_titan.data.multires_10tf_vectorized_v13 import US_EARLY_CLOSE_DATES

__all__ = [
    "BLOCK_NAME",
    "CORE_CRYPTO_V2_FEATURE_NAMES",
    "LEVERAGED_TOKEN_SUFFIXES",
    "OPTIONAL_DERIVS_FEATURE_NAMES",
    "PRE_2024_EPOCH_DAY",
    "WEEKEND_GAP_CONTEXT_CHANNELS",
    "CryptoV2AlignedPanel",
    "assert_no_dead_or_constant_columns",
    "build_aligned_panel_from_arrays",
    "compute_crypto_context_v2",
    "is_leveraged_token",
    "load_crypto_v2_aligned_panel",
    "session_close_cutoff_utc_ms",
    "write_crypto_context_v2_block",
]

BLOCK_NAME: str = "crypto_context_v2"
MS_PER_HOUR: int = 3_600_000
MS_PER_DAY: int = 86_400_000
SEAL_UTC_MS: int = PRE_2024_EPOCH_DAY * MS_PER_DAY  # 2024-01-01T00:00:00Z
_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)
_US_TZ = ZoneInfo("America/New_York")
_US_EARLY_CLOSE_EPOCH_SET: frozenset[int] = frozenset(
    (dt.date.fromisoformat(d) - _EPOCH_DATE).days for d in US_EARLY_CLOSE_DATES
)

LEVERAGED_TOKEN_SUFFIXES: tuple[str, ...] = (
    "UPUSDT",
    "DOWNUSDT",
    "BULLUSDT",
    "BEARUSDT",
)

CORE_CRYPTO_V2_FEATURE_NAMES: tuple[str, ...] = (
    # Group 1: Core BTC/ETH spot (18 channels)
    "btc_ret_1d",
    "btc_ret_5d",
    "btc_ret_21d",
    "btc_ret_63d",
    "btc_rv_5d",
    "btc_rv_21d",
    "btc_parkinson_range_1d",
    "btc_dvol_zscore_30d",
    "eth_ret_1d",
    "eth_ret_5d",
    "eth_ret_21d",
    "eth_ret_63d",
    "eth_rv_5d",
    "eth_rv_21d",
    "eth_parkinson_range_1d",
    "eth_dvol_zscore_30d",
    "eth_btc_ratio_zscore_63d",
    "eth_btc_mom_21d",
    # Group 2: Survivorship-free spot cross-section (12 channels)
    "spot_cs_ret_ew_1d",
    "spot_cs_ret_vw_1d",
    "spot_cs_breadth_1d",
    "spot_cs_dispersion_1d",
    "spot_cs_skew_1d",
    "spot_cs_tail_crash_frac_1d",
    "spot_cs_top10_vol_conc_1d",
    "spot_active_count_log_chg_21d",
    "btc_vol_dominance_share",
    "btc_dominance_shift_21d",
    "btc_weekend_gap_ret",
    "spot_cs_weekend_gap_ret_ew",
    # Group 3: Perpetual futures, funding dynamics & 1h orderflow (14 channels)
    "btc_funding_24h",
    "eth_funding_24h",
    "mkt_funding_median_24h",
    "mkt_funding_cum_7d",
    "mkt_funding_disp_24h",
    "mkt_funding_extreme_pos_frac",
    "mkt_funding_extreme_neg_frac",
    "funding_carry_zscore_30d",
    "btc_perp_spot_ret_spread_1d",
    "btc_perp_spot_basis_proxy",
    "mkt_perp_spot_basis_median",
    "perp_vol_share",
    "btc_taker_buy_imb_1d",
    "mkt_taker_buy_imb_1d",
)
assert len(CORE_CRYPTO_V2_FEATURE_NAMES) == 44

OPTIONAL_DERIVS_FEATURE_NAMES: tuple[str, ...] = (
    "derivs_prem_index_basis_btc",
    "derivs_prem_index_basis_z30",
    "derivs_oi_log_chg_1d",
    "derivs_oi_to_vol_ratio",
    "derivs_toptrader_ls_ratio_med",
    "derivs_taker_ls_vol_ratio_med",
)
WEEKEND_GAP_CONTEXT_CHANNELS: tuple[str, ...] = (
    "btc_weekend_gap_ret",
    "spot_cs_weekend_gap_ret_ew",
)

_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_LOG_RET_CLIP: float = 2.0
_SIMPLE_RET_CLIP: tuple[float, float] = (-0.85, 3.0)
_FUNDING_SCALE: float = 1.0e3


def is_leveraged_token(symbol: str) -> bool:
    """Return True for Binance leveraged tokens (*UPUSDT, *DOWNUSDT, *BULLUSDT, *BEARUSDT)."""
    sym = str(symbol).strip().upper()
    return any(sym.endswith(suf) for suf in LEVERAGED_TOKEN_SUFFIXES)


def session_close_cutoff_utc_ms(
    market: str,
    epoch_days: np.ndarray | Sequence[int],
    *,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> np.ndarray:
    """Return exact UTC close cutoff in epoch milliseconds for each calendar/session day.

    * **CN:** always ``07:00:00.000 UTC`` (``15:00 Asia/Shanghai`` — China has no DST).
    * **US:** when ``dst_aware=True`` (default), exact ``16:00 America/New_York``
      (``20:00 UTC`` EDT / ``21:00 UTC`` EST, or ``13:00 ET`` on NYSE early-close dates when
      ``respect_us_early_close=True``); when ``dst_aware=False``, fixed ``21:00:00.000 UTC``.

    A crypto bar is causally observable for day ``d`` iff ``bar_end_ts_ms < cutoff_ms(d)``.
    """
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}; expected 'US' or 'CN'")
    days = np.asarray(epoch_days, dtype=np.int64)
    if days.ndim != 1:
        raise ValueError(f"epoch_days must be 1-D; got shape {days.shape}")
    assert_pre2024_days(days, f"{mkt} cutoff epoch_days")
    if days.size == 0:
        return np.zeros(0, dtype=np.int64)
    if mkt == "CN":
        return days * MS_PER_DAY + 7 * MS_PER_HOUR
    if not dst_aware:
        return days * MS_PER_DAY + 21 * MS_PER_HOUR
    out = np.empty(days.size, dtype=np.int64)
    for i, d_val in enumerate(days.tolist()):
        cal = _EPOCH_DATE + dt.timedelta(days=int(d_val))
        close_hr = (
            13 if (respect_us_early_close and int(d_val) in _US_EARLY_CLOSE_EPOCH_SET) else 16
        )
        local_close = dt.datetime(cal.year, cal.month, cal.day, close_hr, 0, 0, tzinfo=_US_TZ)
        out[i] = int(local_close.astimezone(dt.UTC).timestamp() * 1000.0)
    return out


@dataclass(frozen=True)
class CryptoV2AlignedPanel:
    """Dense daily calendar grid aligned strictly to ``market``'s close UTC cutoff.

    Row ``i`` corresponds to calendar day ``first_day + i`` and aggregates ONLY crypto
    observations strictly before ``session_close_cutoff_utc_ms(market, first_day + i)``.
    """

    market: str
    first_day: int
    spot_symbols: tuple[str, ...]
    perp_symbols: tuple[str, ...]
    # Spot [D, S_spot] float64 (NaN where unobserved)
    spot_close: np.ndarray
    spot_high: np.ndarray
    spot_low: np.ndarray
    spot_quote_vol: np.ndarray
    spot_taker_buy_qv: np.ndarray
    spot_rv_1h: np.ndarray  # intraday 1h realized vol inside the 24h window (NaN if daily-only)
    spot_source_code: np.ndarray  # int8: -1 missing, 0 v11_daily, 1 binance_1h
    # Perp [D, S_perp] float64 (NaN where unobserved)
    perp_close: np.ndarray
    perp_quote_vol: np.ndarray
    perp_funding_24h: np.ndarray  # sum of funding prints inside the 24h window (unscaled)
    # Optional Binance derivatives [D] market aggregates (None when absent)
    derivs_prem_btc: np.ndarray | None = None
    derivs_prem_med: np.ndarray | None = None
    derivs_oi_val_total: np.ndarray | None = None
    derivs_toptrader_ls_med: np.ndarray | None = None
    derivs_taker_ls_vol_med: np.ndarray | None = None
    metadata: Mapping[str, Any] = None  # type: ignore[assignment]

    @property
    def n_days(self) -> int:
        return int(self.spot_close.shape[0])

    @property
    def last_day(self) -> int:
        return self.first_day + self.n_days - 1


def _assign_bucket_days(
    ts_ms: np.ndarray,
    market: str,
    first_day: int,
    n_days: int,
    cutoffs_ms: np.ndarray,
    *,
    strict_less: bool = True,
) -> np.ndarray:
    """Map each observation timestamp to the earliest calendar day index whose cutoff >= ts.

    Returns ``-1`` for timestamps outside ``[first_day, first_day + n_days - 1]`` or on/after
    the 2024 seal. When ``strict_less=True`` (for OHLC bars), ``bar_end_ts_ms < cutoff(d)``;
    when ``strict_less=False`` (for funding / instantaneous prints), ``ts_ms <= cutoff(d)``.
    """
    side = "right" if strict_less else "left"
    # cutoffs_ms is strictly increasing [D]
    idx = np.searchsorted(cutoffs_ms, ts_ms, side=side)
    lo_bound = int(cutoffs_ms[0]) - MS_PER_DAY if cutoffs_ms.size else 0
    above_lo = (ts_ms >= lo_bound) if strict_less else (ts_ms > lo_bound)
    out = np.where((idx >= 0) & (idx < n_days) & above_lo, idx, -1).astype(np.int64)
    return out


def _pivot_ohlc_bars_to_buckets(
    *,
    symbols_arr: np.ndarray,
    bar_start_ms: np.ndarray,
    bar_end_ms: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    quote_vol: np.ndarray,
    taker_buy_qv: np.ndarray | None,
    sym_to_col: Mapping[str, int],
    n_days: int,
    cutoffs_ms: np.ndarray,
    is_hourly: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate bars strictly into market-close-aligned daily buckets ``[D, S]``."""
    n_sym = len(sym_to_col)
    close_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    high_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    low_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    qv_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    tb_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    rv_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)

    if symbols_arr.size == 0:
        return close_g, high_g, low_g, qv_g, tb_g, rv_g

    if int(bar_end_ms.max()) >= SEAL_UTC_MS or int(bar_start_ms.max()) >= SEAL_UTC_MS:
        raise SealViolationError("2024 seal violation in crypto OHLC bars")

    b_idx = _assign_bucket_days(bar_end_ms, "US", 0, n_days, cutoffs_ms, strict_less=True)
    # Keep bars whose end falls inside the (cutoff(d-1), cutoff(d)) 24h window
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
        return close_g, high_g, low_g, qv_g, tb_g, rv_g

    cols_all = np.fromiter(
        (sym_to_col.get(str(s).strip().upper(), -1) for s in symbols_arr[keep]),
        dtype=np.int64,
        count=int(keep.sum()),
    )
    in_u = cols_all >= 0
    if not bool(in_u.any()):
        return close_g, high_g, low_g, qv_g, tb_g, rv_g

    sel = np.nonzero(keep)[0][in_u]
    rows = b_idx[sel]
    cols = cols_all[in_u]
    ts = bar_end_ms[sel]
    hi = high_p[sel].astype(np.float64, copy=False)
    lo = low_p[sel].astype(np.float64, copy=False)
    cl = close_p[sel].astype(np.float64, copy=False)
    op = open_p[sel].astype(np.float64, copy=False)
    qv = np.where(np.isfinite(quote_vol[sel]) & (quote_vol[sel] >= 0.0), quote_vol[sel], 0.0)
    tb = (
        np.where(
            np.isfinite(taker_buy_qv[sel]) & (taker_buy_qv[sel] >= 0.0), taker_buy_qv[sel], np.nan
        )
        if taker_buy_qv is not None
        else np.full(sel.size, np.nan, dtype=np.float64)
    )

    # Sort by (col, row, ts) so last bar in each (row, col) bucket is exact closing price
    order = np.lexsort((ts, rows, cols))
    rows, cols, ts = rows[order], cols[order], ts[order]
    hi, lo, cl, op, qv, tb = hi[order], lo[order], cl[order], op[order], qv[order], tb[order]

    key = cols * n_days + rows
    starts = np.concatenate(([0], np.flatnonzero(key[1:] != key[:-1]) + 1))
    ends = np.concatenate((starts[1:], [key.size]))
    u_rows = rows[starts]
    u_cols = cols[starts]

    close_g[u_rows, u_cols] = cl[ends - 1]
    high_g[u_rows, u_cols] = np.maximum.reduceat(hi, starts)
    low_g[u_rows, u_cols] = np.minimum.reduceat(lo, starts)
    qv_g[u_rows, u_cols] = np.add.reduceat(qv, starts)

    tb_valid = np.isfinite(tb)
    tb_cnt = np.add.reduceat(tb_valid.astype(np.int64), starts)
    tb_sum = np.add.reduceat(np.where(tb_valid, tb, 0.0), starts)
    has_tb = tb_cnt > 0
    tb_g[u_rows[has_tb], u_cols[has_tb]] = tb_sum[has_tb]

    if is_hourly:
        # Intraday 1h realized vol: sqrt(sum(log(c_h / o_h)^2)) within bucket
        op_ok = np.isfinite(op) & (op > 0.0)
        bar_lr = np.where(op_ok, np.log(cl / np.where(op_ok, op, 1.0)), 0.0)
        bar_lr = np.clip(bar_lr, -1.0, 1.0)
        # Also include inter-hour close-to-close inside same bucket
        same_grp = np.zeros(key.size, dtype=bool)
        same_grp[1:] = key[1:] == key[:-1]
        cc_lr = np.zeros(key.size, dtype=np.float64)
        cc_lr[1:] = np.where(
            same_grp[1:], np.clip(np.log(cl[1:] / np.maximum(cl[:-1], 1e-12)), -1.0, 1.0), 0.0
        )
        n_in = ends - starts
        rv_sq_cc = np.add.reduceat(cc_lr * cc_lr, starts)
        rv_sq_co = np.add.reduceat(bar_lr * bar_lr, starts)
        rv_vals = np.where(
            n_in >= 2, np.sqrt(np.maximum(rv_sq_cc, 0.0)), np.sqrt(np.maximum(rv_sq_co, 0.0))
        )
        rv_g[u_rows, u_cols] = rv_vals

    return close_g, high_g, low_g, qv_g, tb_g, rv_g


def build_aligned_panel_from_arrays(
    *,
    market: str,
    first_day: int,
    last_day: int,
    spot_1h: Mapping[str, np.ndarray] | None = None,
    spot_v11_1d: Mapping[str, np.ndarray] | None = None,
    perp_1h: Mapping[str, np.ndarray] | None = None,
    funding: Mapping[str, np.ndarray] | None = None,
    derivs_prem: Mapping[str, np.ndarray] | None = None,
    derivs_metrics: Mapping[str, np.ndarray] | None = None,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
) -> CryptoV2AlignedPanel:
    """Build a strictly market-close-aligned ``CryptoV2AlignedPanel`` from in-memory arrays.

    Filters out leveraged tokens automatically, enforces ``< 2024-01-01`` on every timestamp,
    and stitches pre-Binance v11 daily bars cleanly with Binance 1h bars.
    """
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    if int(last_day) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(f"last_day={last_day} >= {PRE_2024_EPOCH_DAY}")
    if int(last_day) < int(first_day):
        raise ValueError("last_day must be >= first_day")
    n_days = int(last_day) - int(first_day) + 1
    cal_days = np.arange(int(first_day), int(last_day) + 1, dtype=np.int64)
    cutoffs_ms = session_close_cutoff_utc_ms(
        mkt, cal_days, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
    )

    # Collect survivorship-free non-leveraged symbol sets
    spot_set: set[str] = set()
    lev_dropped_spot: set[str] = set()
    for src in (spot_1h, spot_v11_1d):
        if src is not None and len(src["symbol"]):
            for s in np.unique(np.asarray(src["symbol"]).astype(str)).tolist():
                su = s.strip().upper()
                if is_leveraged_token(su):
                    lev_dropped_spot.add(su)
                else:
                    spot_set.add(su)
    spot_symbols = tuple(sorted(spot_set))
    spot_to_col = {s: i for i, s in enumerate(spot_symbols)}

    perp_set: set[str] = set()
    lev_dropped_perp: set[str] = set()
    for src in (perp_1h, funding):
        if src is not None and len(src["symbol"]):
            for s in np.unique(np.asarray(src["symbol"]).astype(str)).tolist():
                su = s.strip().upper()
                if is_leveraged_token(su):
                    lev_dropped_perp.add(su)
                else:
                    perp_set.add(su)
    perp_symbols = tuple(sorted(perp_set))
    perp_to_col = {s: i for i, s in enumerate(perp_symbols)}

    n_spot = len(spot_symbols)
    n_perp = len(perp_symbols)

    spot_close = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_high = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_low = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_qv = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_tb = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_rv = np.full((n_days, n_spot), np.nan, dtype=np.float64)
    spot_src = np.full((n_days, n_spot), -1, dtype=np.int8)

    # 1. Pre-Binance v11 daily baseline (source_code = 0)
    if spot_v11_1d is not None and len(spot_v11_1d["symbol"]) and n_spot > 0:
        c0, h0, l0, q0, tb0, _ = _pivot_ohlc_bars_to_buckets(
            symbols_arr=np.asarray(spot_v11_1d["symbol"]),
            bar_start_ms=np.asarray(spot_v11_1d["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(spot_v11_1d["bar_end_ts_ms"], dtype=np.int64),
            open_p=np.asarray(spot_v11_1d["open"], dtype=np.float64),
            high_p=np.asarray(spot_v11_1d["high"], dtype=np.float64),
            low_p=np.asarray(spot_v11_1d["low"], dtype=np.float64),
            close_p=np.asarray(spot_v11_1d["close"], dtype=np.float64),
            quote_vol=np.asarray(spot_v11_1d["quote_volume"], dtype=np.float64),
            taker_buy_qv=(
                np.asarray(spot_v11_1d["taker_buy_quote_volume"], dtype=np.float64)
                if "taker_buy_quote_volume" in spot_v11_1d
                else None
            ),
            sym_to_col=spot_to_col,
            n_days=n_days,
            cutoffs_ms=cutoffs_ms,
            is_hourly=False,
        )
        ok0 = np.isfinite(c0)
        spot_close[ok0] = c0[ok0]
        spot_high[ok0] = h0[ok0]
        spot_low[ok0] = l0[ok0]
        spot_qv[ok0] = q0[ok0]
        spot_tb[ok0] = tb0[ok0]
        spot_src[ok0] = 0

    # 2. Survivorship-free Binance 1h spot (source_code = 1; overrides v11 where observed)
    if spot_1h is not None and len(spot_1h["symbol"]) and n_spot > 0:
        c1, h1, l1, q1, tb1, rv1 = _pivot_ohlc_bars_to_buckets(
            symbols_arr=np.asarray(spot_1h["symbol"]),
            bar_start_ms=np.asarray(spot_1h["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(spot_1h["bar_end_ts_ms"], dtype=np.int64),
            open_p=np.asarray(spot_1h["open"], dtype=np.float64),
            high_p=np.asarray(spot_1h["high"], dtype=np.float64),
            low_p=np.asarray(spot_1h["low"], dtype=np.float64),
            close_p=np.asarray(spot_1h["close"], dtype=np.float64),
            quote_vol=np.asarray(spot_1h["quote_volume"], dtype=np.float64),
            taker_buy_qv=(
                np.asarray(spot_1h["taker_buy_quote_volume"], dtype=np.float64)
                if "taker_buy_quote_volume" in spot_1h
                else None
            ),
            sym_to_col=spot_to_col,
            n_days=n_days,
            cutoffs_ms=cutoffs_ms,
            is_hourly=True,
        )
        ok1 = np.isfinite(c1)
        spot_close[ok1] = c1[ok1]
        spot_high[ok1] = h1[ok1]
        spot_low[ok1] = l1[ok1]
        spot_qv[ok1] = q1[ok1]
        spot_tb[ok1] = tb1[ok1]
        spot_rv[ok1] = rv1[ok1]
        spot_src[ok1] = 1

    # 3. Survivorship-free Binance UM perp 1h
    perp_close = np.full((n_days, n_perp), np.nan, dtype=np.float64)
    perp_qv = np.full((n_days, n_perp), np.nan, dtype=np.float64)
    if perp_1h is not None and len(perp_1h["symbol"]) and n_perp > 0:
        pc1, _, _, pq1, _, _ = _pivot_ohlc_bars_to_buckets(
            symbols_arr=np.asarray(perp_1h["symbol"]),
            bar_start_ms=np.asarray(perp_1h["bar_start_ts_ms"], dtype=np.int64),
            bar_end_ms=np.asarray(perp_1h["bar_end_ts_ms"], dtype=np.int64),
            open_p=np.asarray(perp_1h["open"], dtype=np.float64),
            high_p=np.asarray(perp_1h["high"], dtype=np.float64),
            low_p=np.asarray(perp_1h["low"], dtype=np.float64),
            close_p=np.asarray(perp_1h["close"], dtype=np.float64),
            quote_vol=np.asarray(perp_1h["quote_volume"], dtype=np.float64),
            taker_buy_qv=None,
            sym_to_col=perp_to_col,
            n_days=n_days,
            cutoffs_ms=cutoffs_ms,
            is_hourly=True,
        )
        perp_close = pc1
        perp_qv = pq1

    # 4. Funding prints (sum of prints settled <= cutoff_utc(d) inside the 24h bucket)
    perp_funding = np.full((n_days, n_perp), np.nan, dtype=np.float64)
    if funding is not None and len(funding["symbol"]) and n_perp > 0:
        f_sym = np.asarray(funding["symbol"]).astype(str)
        f_ts = np.asarray(funding["funding_ts_ms"], dtype=np.int64)
        f_rate = np.asarray(funding["funding_rate"], dtype=np.float64)
        if f_ts.size and int(f_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in crypto funding prints")
        f_b = _assign_bucket_days(f_ts, mkt, int(first_day), n_days, cutoffs_ms, strict_less=False)
        f_ok = (f_b >= 0) & np.isfinite(f_rate)
        if bool(f_ok.any()):
            f_cols = np.fromiter(
                (perp_to_col.get(s.strip().upper(), -1) for s in f_sym[f_ok]),
                dtype=np.int64,
                count=int(f_ok.sum()),
            )
            in_p = f_cols >= 0
            if bool(in_p.any()):
                r_sel = f_b[f_ok][in_p]
                c_sel = f_cols[in_p]
                v_sel = f_rate[f_ok][in_p]
                f_sum = np.zeros((n_days, n_perp), dtype=np.float64)
                f_cnt = np.zeros((n_days, n_perp), dtype=np.int64)
                np.add.at(f_sum, (r_sel, c_sel), v_sel)
                np.add.at(f_cnt, (r_sel, c_sel), 1)
                perp_funding = np.where(f_cnt > 0, f_sum, np.nan)

    # 5. Optional Binance derivatives (premiumIndexKlines + metrics)
    derivs_prem_btc: np.ndarray | None = None
    derivs_prem_med: np.ndarray | None = None
    if derivs_prem is not None and len(derivs_prem["symbol"]):
        p_ts = np.asarray(derivs_prem["close_time_ms"], dtype=np.int64)
        if p_ts.size and int(p_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in binance_derivs premiumIndex")
        p_sym = np.asarray(derivs_prem["symbol"]).astype(str)
        p_cls = np.asarray(derivs_prem["close"], dtype=np.float64)
        p_b = _assign_bucket_days(p_ts, mkt, int(first_day), n_days, cutoffs_ms, strict_less=True)
        p_ok = (p_b >= 0) & np.isfinite(p_cls)
        if bool(p_ok.any()):
            # Keep last observation per (symbol, bucket_day)
            sub_sym = np.array([s.strip().upper() for s in p_sym[p_ok]])
            sub_b = p_b[p_ok]
            sub_ts = p_ts[p_ok]
            sub_c = p_cls[p_ok]
            non_lev = np.array([not is_leveraged_token(s) for s in sub_sym], dtype=bool)
            sub_sym, sub_b, sub_ts, sub_c = (
                sub_sym[non_lev],
                sub_b[non_lev],
                sub_ts[non_lev],
                sub_c[non_lev],
            )
            if sub_sym.size:
                u_syms = sorted(set(sub_sym.tolist()))
                s_map = {s: i for i, s in enumerate(u_syms)}
                s_idx = np.array([s_map[s] for s in sub_sym], dtype=np.int64)
                ord_p = np.lexsort((sub_ts, sub_b, s_idx))
                s_idx, sub_b, sub_c = s_idx[ord_p], sub_b[ord_p], sub_c[ord_p]
                k_p = s_idx * n_days + sub_b
                ends_p = np.concatenate((np.flatnonzero(k_p[1:] != k_p[:-1]), [k_p.size - 1]))
                prem_grid = np.full((n_days, len(u_syms)), np.nan, dtype=np.float64)
                prem_grid[sub_b[ends_p], s_idx[ends_p]] = sub_c[ends_p]
                derivs_prem_btc = (
                    prem_grid[:, s_map["BTCUSDT"]].copy()
                    if "BTCUSDT" in s_map
                    else np.full(n_days, np.nan, dtype=np.float64)
                )
                cnt_p = np.isfinite(prem_grid).sum(axis=1)
                derivs_prem_med = _row_median(prem_grid, cnt_p)

    derivs_oi_val_total: np.ndarray | None = None
    derivs_toptrader_ls_med: np.ndarray | None = None
    derivs_taker_ls_vol_med: np.ndarray | None = None
    if derivs_metrics is not None and len(derivs_metrics["symbol"]):
        m_ts = np.asarray(derivs_metrics["ts_end_ms"], dtype=np.int64)
        if m_ts.size and int(m_ts.max()) >= SEAL_UTC_MS:
            raise SealViolationError("2024 seal violation in binance_derivs metrics")
        m_sym = np.asarray(derivs_metrics["symbol"]).astype(str)
        m_oi = np.asarray(derivs_metrics["open_interest_value"], dtype=np.float64)
        m_tt = np.asarray(derivs_metrics["toptrader_ls_pos"], dtype=np.float64)
        m_tk = np.asarray(derivs_metrics["taker_ls_vol_ratio"], dtype=np.float64)
        m_b = _assign_bucket_days(m_ts, mkt, int(first_day), n_days, cutoffs_ms, strict_less=True)
        m_ok = m_b >= 0
        if bool(m_ok.any()):
            sub_sym = np.array([s.strip().upper() for s in m_sym[m_ok]])
            non_lev = np.array([not is_leveraged_token(s) for s in sub_sym], dtype=bool)
            idx_m = np.nonzero(m_ok)[0][non_lev]
            if idx_m.size:
                sub_sym = sub_sym[non_lev]
                sub_b = m_b[idx_m]
                sub_ts = m_ts[idx_m]
                u_syms = sorted(set(sub_sym.tolist()))
                s_map = {s: i for i, s in enumerate(u_syms)}
                s_idx = np.array([s_map[s] for s in sub_sym], dtype=np.int64)
                ord_m = np.lexsort((sub_ts, sub_b, s_idx))
                idx_m, s_idx, sub_b = idx_m[ord_m], s_idx[ord_m], sub_b[ord_m]
                k_m = s_idx * n_days + sub_b
                ends_m = np.concatenate((np.flatnonzero(k_m[1:] != k_m[:-1]), [k_m.size - 1]))
                oi_g = np.full((n_days, len(u_syms)), np.nan, dtype=np.float64)
                tt_g = np.full((n_days, len(u_syms)), np.nan, dtype=np.float64)
                tk_g = np.full((n_days, len(u_syms)), np.nan, dtype=np.float64)
                oi_g[sub_b[ends_m], s_idx[ends_m]] = m_oi[idx_m[ends_m]]
                tt_g[sub_b[ends_m], s_idx[ends_m]] = m_tt[idx_m[ends_m]]
                tk_g[sub_b[ends_m], s_idx[ends_m]] = m_tk[idx_m[ends_m]]
                oi_pos = np.isfinite(oi_g) & (oi_g > 0.0)
                oi_cnt = oi_pos.sum(axis=1)
                derivs_oi_val_total = np.where(
                    oi_cnt > 0, np.where(oi_pos, oi_g, 0.0).sum(axis=1), np.nan
                )
                tt_pos = np.where(
                    np.isfinite(tt_g) & (tt_g > 0.0), np.log(np.maximum(tt_g, 1e-6)), np.nan
                )
                tk_pos = np.where(
                    np.isfinite(tk_g) & (tk_g > 0.0), np.log(np.maximum(tk_g, 1e-6)), np.nan
                )
                derivs_toptrader_ls_med = _row_median(tt_pos, np.isfinite(tt_pos).sum(axis=1))
                derivs_taker_ls_vol_med = _row_median(tk_pos, np.isfinite(tk_pos).sum(axis=1))

    return CryptoV2AlignedPanel(
        market=mkt,
        first_day=int(first_day),
        spot_symbols=spot_symbols,
        perp_symbols=perp_symbols,
        spot_close=spot_close,
        spot_high=spot_high,
        spot_low=spot_low,
        spot_quote_vol=spot_qv,
        spot_taker_buy_qv=spot_tb,
        spot_rv_1h=spot_rv,
        spot_source_code=spot_src,
        perp_close=perp_close,
        perp_quote_vol=perp_qv,
        perp_funding_24h=perp_funding,
        derivs_prem_btc=derivs_prem_btc,
        derivs_prem_med=derivs_prem_med,
        derivs_oi_val_total=derivs_oi_val_total,
        derivs_toptrader_ls_med=derivs_toptrader_ls_med,
        derivs_taker_ls_vol_med=derivs_taker_ls_vol_med,
        metadata={
            "n_spot_symbols": n_spot,
            "n_perp_symbols": n_perp,
            "leveraged_tokens_excluded_spot": sorted(lev_dropped_spot),
            "leveraged_tokens_excluded_perp": sorted(lev_dropped_perp),
            "dst_aware": bool(dst_aware),
            "respect_us_early_close": bool(respect_us_early_close),
        },
    )


def _sql_str(p: Path | str) -> str:
    return "'" + str(p).replace("'", "''") + "'"


def _duckdb_aggregate_hourly_klines(
    con: duckdb.DuckDBPyConnection,
    parquet_path: Path,
    market: str,
    first_day: int,
    n_days: int,
    cutoffs_ms: np.ndarray,
    sym_to_col: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast DuckDB aggregation of Binance 1h parquets into close-aligned buckets."""
    refuse_sealed_path(parquet_path)
    max_ts = con.execute(
        f"SELECT MAX(GREATEST(bar_start_ts_ms, bar_end_ts_ms)) "
        f"FROM read_parquet({_sql_str(parquet_path)})"
    ).fetchone()[0]
    if max_ts is not None and int(max_ts) >= SEAL_UTC_MS:
        raise SealViolationError(f"2024 seal violation in {parquet_path}: max_ts={max_ts}")

    # Register calendar bucket edges in DuckDB (strictly bar_end_ts_ms < cutoff(d))
    import pyarrow as pa

    prev_cut = np.empty_like(cutoffs_ms)
    prev_cut[0] = cutoffs_ms[0] - MS_PER_DAY
    prev_cut[1:] = cutoffs_ms[:-1]
    cal_tbl = pa.table(  # noqa: F841
        {
            "day_idx": np.arange(n_days, dtype=np.int32),
            "lo_ms": prev_cut.astype(np.int64),
            "hi_ms": cutoffs_ms.astype(np.int64),
        }
    )
    con.execute("CREATE OR REPLACE TEMP TABLE cal_buckets AS SELECT * FROM cal_tbl")
    sym_tbl = pa.table(  # noqa: F841
        {
            "symbol": pa.array(list(sym_to_col.keys()), pa.string()),
            "col_idx": np.array(list(sym_to_col.values()), dtype=np.int32),
        }
    )
    con.execute("CREATE OR REPLACE TEMP TABLE sym_map AS SELECT * FROM sym_tbl")

    # Join each hourly bar strictly into (lo_ms <= bar_end_ts_ms < hi_ms) via ASOF / range join
    sql = f"""
    WITH filtered AS (
        SELECT
            s.col_idx AS col_idx,
            b.bar_end_ts_ms AS ts_ms,
            CAST(b.open AS DOUBLE) AS o,
            CAST(b.high AS DOUBLE) AS h,
            CAST(b.low AS DOUBLE) AS l,
            CAST(b.close AS DOUBLE) AS c,
            CAST(b.quote_volume AS DOUBLE) AS qv,
            CAST(b.taker_buy_quote_volume AS DOUBLE) AS tb
        FROM read_parquet({_sql_str(parquet_path)}) b
        JOIN sym_map s ON UPPER(TRIM(b.symbol)) = s.symbol
        WHERE b.bar_end_ts_ms < {SEAL_UTC_MS}
          AND b.close > 0 AND b.high > 0 AND b.low > 0
          AND isfinite(b.close) AND isfinite(b.high) AND isfinite(b.low)
    ),
    bucketed AS (
        SELECT
            f.col_idx,
            c.day_idx,
            f.ts_ms,
            f.o,
            f.h,
            f.l,
            f.c,
            CASE WHEN isfinite(f.qv) AND f.qv >= 0 THEN f.qv ELSE 0.0 END AS qv,
            CASE WHEN isfinite(f.tb) AND f.tb >= 0 THEN f.tb ELSE NULL END AS tb,
            LAG(f.c) OVER (PARTITION BY f.col_idx, c.day_idx ORDER BY f.ts_ms) AS prev_c
        FROM filtered f
        ASOF JOIN cal_buckets c ON f.ts_ms < c.hi_ms
        WHERE f.ts_ms >= c.lo_ms
    )
    SELECT
        day_idx,
        col_idx,
        arg_max(c, ts_ms) AS close_p,
        MAX(h) AS high_p,
        MIN(l) AS low_p,
        SUM(qv) AS qv_sum,
        SUM(tb) AS tb_sum,
        COUNT(tb) AS tb_cnt,
        COUNT(*) AS n_bars,
        SUM(
            CASE WHEN prev_c IS NOT NULL AND prev_c > 0
                 THEN POW(LEAST(GREATEST(LN(c / prev_c), -1.0), 1.0), 2)
                 ELSE 0.0 END
        ) AS rv_cc_sq,
        SUM(
            CASE WHEN o > 0 AND isfinite(o)
                 THEN POW(LEAST(GREATEST(LN(c / o), -1.0), 1.0), 2)
                 ELSE 0.0 END
        ) AS rv_co_sq
    FROM bucketed
    GROUP BY day_idx, col_idx
    """
    res = con.execute(sql).fetchnumpy()
    n_sym = len(sym_to_col)
    close_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    high_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    low_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    qv_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    tb_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)
    rv_g = np.full((n_days, n_sym), np.nan, dtype=np.float64)

    d_i = np.asarray(res["day_idx"], dtype=np.int64)
    c_i = np.asarray(res["col_idx"], dtype=np.int64)
    if d_i.size == 0:
        return close_g, high_g, low_g, qv_g, tb_g, rv_g
    close_g[d_i, c_i] = np.asarray(res["close_p"], dtype=np.float64)
    high_g[d_i, c_i] = np.asarray(res["high_p"], dtype=np.float64)
    low_g[d_i, c_i] = np.asarray(res["low_p"], dtype=np.float64)
    qv_g[d_i, c_i] = np.asarray(res["qv_sum"], dtype=np.float64)
    tb_cnt = np.asarray(res["tb_cnt"], dtype=np.int64)
    tb_sum = (
        np.ma.filled(res["tb_sum"], np.nan)
        if isinstance(res["tb_sum"], np.ma.MaskedArray)
        else np.asarray(res["tb_sum"], dtype=np.float64)
    )
    has_tb = tb_cnt > 0
    tb_g[d_i[has_tb], c_i[has_tb]] = tb_sum[has_tb]
    n_bars = np.asarray(res["n_bars"], dtype=np.int64)
    rv_cc = np.asarray(res["rv_cc_sq"], dtype=np.float64)
    rv_co = np.asarray(res["rv_co_sq"], dtype=np.float64)
    rv_g[d_i, c_i] = np.where(
        n_bars >= 2, np.sqrt(np.maximum(rv_cc, 0.0)), np.sqrt(np.maximum(rv_co, 0.0))
    )
    return close_g, high_g, low_g, qv_g, tb_g, rv_g


def load_crypto_v2_aligned_panel(
    market: str,
    *,
    binance_vision_dir: Path | str,
    v11_crypto_daily_path: Path | str | None = None,
    v11_crypto_funding_path: Path | str | None = None,
    binance_derivs_dir: Path | str | None = None,
    first_day: int | None = None,
    last_day: int = PRE_2024_EPOCH_DAY - 1,
    dst_aware: bool = True,
    respect_us_early_close: bool = True,
    threads: int = 8,
) -> CryptoV2AlignedPanel:
    """Load survivorship-free Binance Vision + v11 (+ optional derivs) aligned to market close."""
    mkt = str(market).strip().upper()
    bv_root = refuse_sealed_path(binance_vision_dir)
    derived = bv_root / "derived" if (bv_root / "derived").is_dir() else bv_root

    spot_1h_p = derived / "spot_klines_1h_pre2024.parquet"
    perp_1h_p = derived / "um_klines_1h_pre2024.parquet"
    fund_bv_p = derived / "um_funding_pre2024.parquet"
    if not spot_1h_p.is_file():
        raise FileNotFoundError(f"missing survivorship-free spot 1h parquet: {spot_1h_p}")

    v11_d_p = refuse_sealed_path(v11_crypto_daily_path) if v11_crypto_daily_path else None
    v11_f_p = refuse_sealed_path(v11_crypto_funding_path) if v11_crypto_funding_path else None
    derivs_root = refuse_sealed_path(binance_derivs_dir) if binance_derivs_dir else None

    if int(last_day) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(f"last_day={last_day} >= {PRE_2024_EPOCH_DAY}")

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={max(1, int(threads))}")
    con.execute("SET enable_progress_bar=false")
    try:
        # Discover full symbol sets (excluding leveraged tokens) and earliest date
        spot_syms_raw = [
            str(r[0]).strip().upper()
            for r in con.execute(
                f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(spot_1h_p)})"
            ).fetchall()
        ]
        min_ms = int(
            con.execute(
                f"SELECT MIN(bar_start_ts_ms) FROM read_parquet({_sql_str(spot_1h_p)})"
            ).fetchone()[0]
        )

        v11_daily_dict: dict[str, np.ndarray] | None = None
        if v11_d_p is not None and v11_d_p.is_file():
            tbl_v11 = pq.read_table(
                v11_d_p,
                columns=[
                    "symbol",
                    "session_date",
                    "bar_start_ts_ms",
                    "bar_end_ts_ms",
                    "open",
                    "high",
                    "low",
                    "close",
                    "quote_volume",
                    "source",
                ],
            )
            # Only pre-Binance v11 rows (Yahoo 2014-09-17..2017-08-16) needed for seamless stitch
            d_v11 = iso_dates_to_epoch_days(np.asarray(tbl_v11.column("session_date").to_pylist()))
            assert_pre2024_days(d_v11, f"v11 daily {v11_d_p.name}")
            src_v11 = np.asarray(tbl_v11.column("source").to_pylist()).astype(str)
            pre_bin = src_v11 != "binance_spot_rest_real"
            if not bool(pre_bin.any()):
                pre_bin = d_v11 < (min_ms // MS_PER_DAY)
            if bool(pre_bin.any()):
                v11_daily_dict = {
                    "symbol": np.asarray(tbl_v11.column("symbol").to_pylist())[pre_bin],
                    "bar_start_ts_ms": tbl_v11.column("bar_start_ts_ms").to_numpy()[pre_bin],
                    "bar_end_ts_ms": tbl_v11.column("bar_end_ts_ms").to_numpy()[pre_bin],
                    "open": tbl_v11.column("open").to_numpy(zero_copy_only=False)[pre_bin],
                    "high": tbl_v11.column("high").to_numpy(zero_copy_only=False)[pre_bin],
                    "low": tbl_v11.column("low").to_numpy(zero_copy_only=False)[pre_bin],
                    "close": tbl_v11.column("close").to_numpy(zero_copy_only=False)[pre_bin],
                    "quote_volume": tbl_v11.column("quote_volume").to_numpy(zero_copy_only=False)[
                        pre_bin
                    ],
                }
                spot_syms_raw.extend(
                    str(s).strip().upper() for s in set(v11_daily_dict["symbol"].tolist())
                )
                min_ms = min(min_ms, int(v11_daily_dict["bar_start_ts_ms"].min()))

        eff_first_day = int(first_day) if first_day is not None else int(min_ms // MS_PER_DAY)
        n_days = int(last_day) - eff_first_day + 1
        cal_days = np.arange(eff_first_day, int(last_day) + 1, dtype=np.int64)
        cutoffs_ms = session_close_cutoff_utc_ms(
            mkt, cal_days, dst_aware=dst_aware, respect_us_early_close=respect_us_early_close
        )

        lev_spot = sorted({s for s in spot_syms_raw if is_leveraged_token(s)})
        spot_symbols = tuple(sorted({s for s in spot_syms_raw if not is_leveraged_token(s)}))
        spot_to_col = {s: i for i, s in enumerate(spot_symbols)}

        # Aggregate spot 1h via DuckDB
        c1, h1, l1, q1, tb1, rv1 = _duckdb_aggregate_hourly_klines(
            con, spot_1h_p, mkt, eff_first_day, n_days, cutoffs_ms, spot_to_col
        )
        spot_close = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_high = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_low = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_qv = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_tb = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_rv = np.full((n_days, len(spot_symbols)), np.nan, dtype=np.float64)
        spot_src = np.full((n_days, len(spot_symbols)), -1, dtype=np.int8)

        if v11_daily_dict is not None:
            c0, h0, l0, q0, tb0, _ = _pivot_ohlc_bars_to_buckets(
                symbols_arr=v11_daily_dict["symbol"],
                bar_start_ms=v11_daily_dict["bar_start_ts_ms"],
                bar_end_ms=v11_daily_dict["bar_end_ts_ms"],
                open_p=v11_daily_dict["open"],
                high_p=v11_daily_dict["high"],
                low_p=v11_daily_dict["low"],
                close_p=v11_daily_dict["close"],
                quote_vol=v11_daily_dict["quote_volume"],
                taker_buy_qv=None,
                sym_to_col=spot_to_col,
                n_days=n_days,
                cutoffs_ms=cutoffs_ms,
                is_hourly=False,
            )
            ok0 = np.isfinite(c0)
            spot_close[ok0], spot_high[ok0], spot_low[ok0], spot_qv[ok0], spot_tb[ok0] = (
                c0[ok0],
                h0[ok0],
                l0[ok0],
                q0[ok0],
                tb0[ok0],
            )
            spot_src[ok0] = 0

        ok1 = np.isfinite(c1)
        spot_close[ok1], spot_high[ok1], spot_low[ok1], spot_qv[ok1], spot_tb[ok1], spot_rv[ok1] = (
            c1[ok1],
            h1[ok1],
            l1[ok1],
            q1[ok1],
            tb1[ok1],
            rv1[ok1],
        )
        spot_src[ok1] = 1

        # UM perpetual 1h
        perp_syms_raw: list[str] = []
        if perp_1h_p.is_file():
            perp_syms_raw.extend(
                str(r[0]).strip().upper()
                for r in con.execute(
                    f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(perp_1h_p)})"
                ).fetchall()
            )
        if fund_bv_p.is_file():
            perp_syms_raw.extend(
                str(r[0]).strip().upper()
                for r in con.execute(
                    f"SELECT DISTINCT UPPER(TRIM(symbol)) FROM read_parquet({_sql_str(fund_bv_p)})"
                ).fetchall()
            )
        lev_perp = sorted({s for s in perp_syms_raw if is_leveraged_token(s)})
        perp_symbols = tuple(sorted({s for s in perp_syms_raw if not is_leveraged_token(s)}))
        perp_to_col = {s: i for i, s in enumerate(perp_symbols)}

        if perp_1h_p.is_file() and perp_symbols:
            perp_close, _, _, perp_qv, _, _ = _duckdb_aggregate_hourly_klines(
                con, perp_1h_p, mkt, eff_first_day, n_days, cutoffs_ms, perp_to_col
            )
        else:
            perp_close = np.full((n_days, len(perp_symbols)), np.nan, dtype=np.float64)
            perp_qv = np.full((n_days, len(perp_symbols)), np.nan, dtype=np.float64)

        # Funding: Binance Vision UM funding + optional pre-2020 v11 funding (2019-09..2019-12)
        perp_funding = np.full((n_days, len(perp_symbols)), np.nan, dtype=np.float64)
        f_syms_l: list[np.ndarray] = []
        f_ts_l: list[np.ndarray] = []
        f_rate_l: list[np.ndarray] = []
        seen_min_bv_ts: int | None = None
        if fund_bv_p.is_file():
            ftbl = pq.read_table(
                fund_bv_p, columns=["symbol", "funding_ts_ms", "funding_rate", "funding_observed"]
            )
            obs = ftbl.column("funding_observed").to_numpy(zero_copy_only=False).astype(bool)
            fts = ftbl.column("funding_ts_ms").to_numpy()[obs].astype(np.int64)
            if fts.size:
                if int(fts.max()) >= SEAL_UTC_MS:
                    raise SealViolationError(f"2024 seal violation in {fund_bv_p}")
                seen_min_bv_ts = int(fts.min())
                f_syms_l.append(np.asarray(ftbl.column("symbol").to_pylist())[obs])
                f_ts_l.append(fts)
                f_rate_l.append(
                    ftbl.column("funding_rate")
                    .to_numpy(zero_copy_only=False)[obs]
                    .astype(np.float64)
                )
        if v11_f_p is not None and v11_f_p.is_file():
            ftbl0 = pq.read_table(
                v11_f_p, columns=["symbol", "funding_ts_ms", "funding_rate", "funding_observed"]
            )
            obs0 = ftbl0.column("funding_observed").to_numpy(zero_copy_only=False).astype(bool)
            fts0 = ftbl0.column("funding_ts_ms").to_numpy()[obs0].astype(np.int64)
            if fts0.size and int(fts0.max()) >= SEAL_UTC_MS:
                raise SealViolationError(f"2024 seal violation in {v11_f_p}")
            keep0 = (
                fts0 < seen_min_bv_ts
                if seen_min_bv_ts is not None
                else np.ones(fts0.size, dtype=bool)
            )
            if bool(keep0.any()):
                f_syms_l.append(np.asarray(ftbl0.column("symbol").to_pylist())[obs0][keep0])
                f_ts_l.append(fts0[keep0])
                f_rate_l.append(
                    ftbl0.column("funding_rate")
                    .to_numpy(zero_copy_only=False)[obs0][keep0]
                    .astype(np.float64)
                )
        if f_syms_l and perp_symbols:
            f_sym_all = np.concatenate(f_syms_l).astype(str)
            f_ts_all = np.concatenate(f_ts_l)
            f_rate_all = np.concatenate(f_rate_l)
            f_b = _assign_bucket_days(
                f_ts_all, mkt, eff_first_day, n_days, cutoffs_ms, strict_less=False
            )
            ok_f = (f_b >= 0) & np.isfinite(f_rate_all)
            if bool(ok_f.any()):
                f_cols = np.fromiter(
                    (perp_to_col.get(s.strip().upper(), -1) for s in f_sym_all[ok_f]),
                    dtype=np.int64,
                    count=int(ok_f.sum()),
                )
                in_p = f_cols >= 0
                if bool(in_p.any()):
                    r_sel = f_b[ok_f][in_p]
                    c_sel = f_cols[in_p]
                    v_sel = f_rate_all[ok_f][in_p]
                    f_sum = np.zeros((n_days, len(perp_symbols)), dtype=np.float64)
                    f_cnt = np.zeros((n_days, len(perp_symbols)), dtype=np.int64)
                    np.add.at(f_sum, (r_sel, c_sel), v_sel)
                    np.add.at(f_cnt, (r_sel, c_sel), 1)
                    perp_funding = np.where(f_cnt > 0, f_sum, np.nan)

        # Optional external_v14/binance_derivs (premiumIndex + metrics)
        derivs_prem_btc: np.ndarray | None = None
        derivs_prem_med: np.ndarray | None = None
        derivs_oi_val_total: np.ndarray | None = None
        derivs_toptrader_ls_med: np.ndarray | None = None
        derivs_taker_ls_vol_med: np.ndarray | None = None
        derivs_loaded: list[str] = []

        if derivs_root is not None and derivs_root.is_dir():
            prem_1h = derivs_root / "um_premium_index_1h_pre2024.parquet"
            prem_1d = derivs_root / "um_premium_index_1d_pre2024.parquet"
            prem_path = prem_1h if prem_1h.is_file() else (prem_1d if prem_1d.is_file() else None)
            if prem_path is not None:
                ptbl = pq.read_table(prem_path, columns=["symbol", "close_time_ms", "close"])
                if ptbl.num_rows > 0:
                    p_ts = ptbl.column("close_time_ms").to_numpy().astype(np.int64)
                    p_sym = np.asarray(ptbl.column("symbol").to_pylist()).astype(str)
                    p_cls = ptbl.column("close").to_numpy(zero_copy_only=False).astype(np.float64)
                    tmp_panel = build_aligned_panel_from_arrays(
                        market=mkt,
                        first_day=eff_first_day,
                        last_day=int(last_day),
                        derivs_prem={"symbol": p_sym, "close_time_ms": p_ts, "close": p_cls},
                        dst_aware=dst_aware,
                        respect_us_early_close=respect_us_early_close,
                    )
                    derivs_prem_btc = tmp_panel.derivs_prem_btc
                    derivs_prem_med = tmp_panel.derivs_prem_med
                    derivs_loaded.append(prem_path.name)

            met_1h = derivs_root / "um_metrics_1h_pre2024.parquet"
            met_1d = derivs_root / "um_metrics_1d_pre2024.parquet"
            met_path = met_1h if met_1h.is_file() else (met_1d if met_1d.is_file() else None)
            if met_path is not None:
                mtbl = pq.read_table(met_path)
                if mtbl.num_rows > 0:
                    m_names = set(mtbl.schema.names)
                    m_sym = np.asarray(mtbl.column("symbol").to_pylist()).astype(str)
                    if "timestamp_utc" in m_names:
                        ts_s = np.asarray(mtbl.column("timestamp_utc").to_pylist()).astype(str)
                        # End of hourly metrics bucket: hour_start + 3599_999 ms
                        ts_start_ms = ts_s.astype("datetime64[s]").astype(np.int64) * 1000
                        m_ts_end = ts_start_ms + MS_PER_HOUR - 1
                    else:
                        d_iso = np.asarray(mtbl.column("date").to_pylist()).astype(str)
                        m_ts_end = (iso_dates_to_epoch_days(d_iso) + 1) * MS_PER_DAY - 1
                    oi_col = (
                        "open_interest_value_last"
                        if "open_interest_value_last" in m_names
                        else "open_interest_value_mean"
                    )
                    tt_col = (
                        "toptrader_ls_pos_last"
                        if "toptrader_ls_pos_last" in m_names
                        else "toptrader_ls_count_last"
                    )
                    tk_col = (
                        "taker_ls_vol_ratio_mean"
                        if "taker_ls_vol_ratio_mean" in m_names
                        else "taker_ls_vol_ratio_last"
                    )
                    tmp_m = build_aligned_panel_from_arrays(
                        market=mkt,
                        first_day=eff_first_day,
                        last_day=int(last_day),
                        derivs_metrics={
                            "symbol": m_sym,
                            "ts_end_ms": m_ts_end,
                            "open_interest_value": mtbl.column(oi_col).to_numpy(
                                zero_copy_only=False
                            ),
                            "toptrader_ls_pos": mtbl.column(tt_col).to_numpy(zero_copy_only=False),
                            "taker_ls_vol_ratio": mtbl.column(tk_col).to_numpy(
                                zero_copy_only=False
                            ),
                        },
                        dst_aware=dst_aware,
                        respect_us_early_close=respect_us_early_close,
                    )
                    derivs_oi_val_total = tmp_m.derivs_oi_val_total
                    derivs_toptrader_ls_med = tmp_m.derivs_toptrader_ls_med
                    derivs_taker_ls_vol_med = tmp_m.derivs_taker_ls_vol_med
                    derivs_loaded.append(met_path.name)

        return CryptoV2AlignedPanel(
            market=mkt,
            first_day=eff_first_day,
            spot_symbols=spot_symbols,
            perp_symbols=perp_symbols,
            spot_close=spot_close,
            spot_high=spot_high,
            spot_low=spot_low,
            spot_quote_vol=spot_qv,
            spot_taker_buy_qv=spot_tb,
            spot_rv_1h=spot_rv,
            spot_source_code=spot_src,
            perp_close=perp_close,
            perp_quote_vol=perp_qv,
            perp_funding_24h=perp_funding,
            derivs_prem_btc=derivs_prem_btc,
            derivs_prem_med=derivs_prem_med,
            derivs_oi_val_total=derivs_oi_val_total,
            derivs_toptrader_ls_med=derivs_toptrader_ls_med,
            derivs_taker_ls_vol_med=derivs_taker_ls_vol_med,
            metadata={
                "spot_1h_path": str(spot_1h_p),
                "spot_1h_sha256": sha256_file(spot_1h_p),
                "perp_1h_path": str(perp_1h_p) if perp_1h_p.is_file() else None,
                "funding_path": str(fund_bv_p) if fund_bv_p.is_file() else None,
                "v11_daily_path": str(v11_d_p) if v11_d_p and v11_d_p.is_file() else None,
                "v11_funding_path": str(v11_f_p) if v11_f_p and v11_f_p.is_file() else None,
                "derivs_files_loaded": derivs_loaded,
                "n_spot_symbols": len(spot_symbols),
                "n_perp_symbols": len(perp_symbols),
                "leveraged_tokens_excluded_spot": lev_spot,
                "leveraged_tokens_excluded_perp": lev_perp,
                "dst_aware": bool(dst_aware),
                "respect_us_early_close": bool(respect_us_early_close),
            },
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Vectorized strictly-causal feature operators
# ---------------------------------------------------------------------------


def _row_median(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Row-wise median over finite entries (NaN when count == 0)."""
    if values.shape[1] == 0:
        return np.full(values.shape[0], np.nan, dtype=np.float64)
    ordered = np.sort(values, axis=1)  # NaN sorts last
    n_cols = int(values.shape[1])
    lo = np.clip((counts - 1) // 2, 0, n_cols - 1)
    hi = np.clip(counts // 2, 0, n_cols - 1)
    med = 0.5 * (
        np.take_along_axis(ordered, lo[:, None], axis=1)[:, 0]
        + np.take_along_axis(ordered, hi[:, None], axis=1)[:, 0]
    )
    return np.where(counts > 0, med, np.nan)


def _masked_moments_skew(
    values: np.ndarray, on: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise count, mean, std, and skewness over ``values`` where ``on`` is True."""
    count = on.sum(axis=1)
    denom = np.maximum(count, 1)
    clean = np.where(on, values, 0.0)
    mean = clean.sum(axis=1) / denom
    dev = np.where(on, values - mean[:, None], 0.0)
    var = (dev * dev).sum(axis=1) / denom
    std = np.sqrt(np.maximum(var, 0.0))
    m3 = (dev * dev * dev).sum(axis=1) / denom
    skew = np.where((count >= 3) & (std > 1e-8), m3 / np.maximum(std**3, 1e-12), np.nan)
    return count, mean, std, np.clip(skew, -5.0, 5.0)


def _rolling_log_return(close: np.ndarray, lag: int) -> np.ndarray:
    n = close.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if lag >= n:
        return out
    c_now = close[lag:]
    c_old = close[:-lag]
    ok = np.isfinite(c_now) & np.isfinite(c_old) & (c_now > 0.0) & (c_old > 0.0)
    out[lag:] = np.where(
        ok,
        np.clip(
            np.log(np.where(ok, c_now, 1.0) / np.where(ok, c_old, 1.0)),
            -_LOG_RET_CLIP,
            _LOG_RET_CLIP,
        ),
        np.nan,
    )
    return out


def _rolling_rv(ret1: np.ndarray, rv_1h: np.ndarray, window: int) -> np.ndarray:
    """Causal trailing realized vol: RMS of daily 1h RV when available, else daily log-ret RMS."""
    n = ret1.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    # Daily proxy variance = rv_1h^2 when hourly bars exist, else ret1^2
    has_1h = np.isfinite(rv_1h) & (rv_1h >= 0.0)
    has_r = np.isfinite(ret1)
    inst_var = np.where(has_1h, rv_1h * rv_1h, np.where(has_r, ret1 * ret1, np.nan))
    if n < window:
        return out
    win = sliding_window_view(inst_var, window)
    ok = np.isfinite(win)
    cnt = ok.sum(axis=-1)
    enough = cnt >= max(2, window // 2)
    mean_v = np.where(ok, win, 0.0).sum(axis=-1) / np.maximum(cnt, 1)
    out[window - 1 :] = np.where(
        enough, np.clip(np.sqrt(np.maximum(mean_v, 0.0)), 0.0, 2.0), np.nan
    )
    return out


def _rolling_zscore_1d(
    values: np.ndarray,
    window: int,
    *,
    min_periods: int | None = None,
    source_code: np.ndarray | None = None,
    clip: float = 5.0,
) -> np.ndarray:
    """Causal trailing z-score; optionally requires homogeneous ``source_code`` inside window."""
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    mp = max(3, window // 2) if min_periods is None else int(min_periods)
    if n < mp:
        return out
    for i in range(mp - 1, n):
        if not np.isfinite(values[i]):
            continue
        lo = max(0, i - window + 1)
        win = values[lo : i + 1]
        ok = np.isfinite(win)
        if source_code is not None:
            s_win = source_code[lo : i + 1]
            ok = ok & (s_win == source_code[i])
        if int(ok.sum()) < mp:
            continue
        valid = win[ok]
        mu = float(valid.mean())
        sd = float(valid.std())
        out[i] = (
            float(np.clip((float(values[i]) - mu) / max(sd, 1e-4), -clip, clip))
            if sd > 1e-8
            else 0.0
        )
    return out


def _rolling_sum_1d(values: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    mp = max(1, window // 2) if min_periods is None else int(min_periods)
    if n < mp:
        return out
    for i in range(mp - 1, n):
        lo = max(0, i - window + 1)
        win = values[lo : i + 1]
        ok = np.isfinite(win)
        if int(ok.sum()) >= mp:
            out[i] = float(win[ok].sum())
    return out


def _rolling_mean_1d(values: np.ndarray, window: int, min_periods: int | None = None) -> np.ndarray:
    n = values.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    mp = max(1, window // 2) if min_periods is None else int(min_periods)
    if n < mp:
        return out
    for i in range(mp - 1, n):
        lo = max(0, i - window + 1)
        win = values[lo : i + 1]
        ok = np.isfinite(win)
        if int(ok.sum()) >= mp:
            out[i] = float(win[ok].mean())
    return out


def compute_crypto_context_v2(
    session_epochs: np.ndarray | Sequence[int],
    panel: CryptoV2AlignedPanel,
    *,
    min_spot_pairs: int = 3,
    min_perp_pairs: int = 2,
    include_optional_derivs: bool = True,
    allow_dead_columns: bool = False,
    drop_weekend_gap_on_24x7: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], dict[str, Any]]:
    """Compute ``[T, K]`` float32 crypto context v2 and ``[T, K]`` uint8 mask on ``session_epochs``.

    Works seamlessly for BOTH modern (2000+/2006+) and continuous century (1926+/1993+)
    session calendars: sessions before ``panel.first_day`` receive exact ``0.0`` with ``mask=0``.
    Optional ``binance_derivs`` channels are appended when ``include_optional_derivs=True`` AND
    non-dead/non-constant on ``session_epochs``; absent/dead optional channels are cleanly omitted
    and logged in metadata so the zero-dead-column gate always passes.
    """
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    assert_pre2024_days(se, f"crypto_context_v2 {panel.market} session_epochs")

    d_len = panel.n_days
    n_t = int(se.size)
    row_idx = se - int(panel.first_day)
    in_grid = (row_idx >= 0) & (row_idx < d_len)
    safe_idx = np.where(in_grid, row_idx, 0)

    def _align(series_d: np.ndarray) -> np.ndarray:
        return np.where(in_grid, series_d[safe_idx], np.nan)

    # ------------------------------------------------------------------
    # Group 1: Core BTC / ETH Spot (18 channels)
    # ------------------------------------------------------------------
    def _spot_col(
        sym: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if sym in panel.spot_symbols:
            j = panel.spot_symbols.index(sym)
            return (
                panel.spot_close[:, j],
                panel.spot_high[:, j],
                panel.spot_low[:, j],
                panel.spot_quote_vol[:, j],
                panel.spot_taker_buy_qv[:, j],
                panel.spot_rv_1h[:, j],
                panel.spot_source_code[:, j],
            )
        nan = np.full(d_len, np.nan, dtype=np.float64)
        return nan, nan, nan, nan, nan, nan, np.full(d_len, -1, dtype=np.int8)

    btc_c, btc_h, btc_l, btc_qv, btc_tb, btc_rv1h, btc_src = _spot_col("BTCUSDT")
    eth_c, eth_h, eth_l, eth_qv, _, eth_rv1h, eth_src = _spot_col("ETHUSDT")

    def _parkinson(h: np.ndarray, lo: np.ndarray) -> np.ndarray:
        ok = np.isfinite(h) & np.isfinite(lo) & (h > 0.0) & (lo > 0.0) & (h >= lo)
        hl = np.where(ok, np.log(np.where(ok, h, 1.0) / np.where(ok, lo, 1.0)), np.nan)
        return np.where(
            ok, np.clip(np.sqrt(np.maximum(hl * hl / _PARKINSON_DENOM, 0.0)), 0.0, 2.0), np.nan
        )

    btc_r1 = _rolling_log_return(btc_c, 1)
    btc_r5 = _rolling_log_return(btc_c, 5)
    btc_r21 = _rolling_log_return(btc_c, 21)
    btc_r63 = _rolling_log_return(btc_c, 63)
    btc_rv5 = _rolling_rv(btc_r1, btc_rv1h, 5)
    btc_rv21 = _rolling_rv(btc_r1, btc_rv1h, 21)
    btc_pk = _parkinson(btc_h, btc_l)
    btc_log_qv = np.where(
        np.isfinite(btc_qv) & (btc_qv >= 0.0), np.log1p(np.maximum(btc_qv, 0.0)), np.nan
    )
    btc_dvz = _rolling_zscore_1d(btc_log_qv, 30, min_periods=10, source_code=btc_src)

    eth_r1 = _rolling_log_return(eth_c, 1)
    eth_r5 = _rolling_log_return(eth_c, 5)
    eth_r21 = _rolling_log_return(eth_c, 21)
    eth_r63 = _rolling_log_return(eth_c, 63)
    eth_rv5 = _rolling_rv(eth_r1, eth_rv1h, 5)
    eth_rv21 = _rolling_rv(eth_r1, eth_rv1h, 21)
    eth_pk = _parkinson(eth_h, eth_l)
    eth_log_qv = np.where(
        np.isfinite(eth_qv) & (eth_qv >= 0.0), np.log1p(np.maximum(eth_qv, 0.0)), np.nan
    )
    eth_dvz = _rolling_zscore_1d(eth_log_qv, 30, min_periods=10, source_code=eth_src)

    both_be = np.isfinite(btc_c) & (btc_c > 0.0) & np.isfinite(eth_c) & (eth_c > 0.0)
    eth_btc_log = np.where(
        both_be, np.log(np.where(both_be, eth_c, 1.0) / np.where(both_be, btc_c, 1.0)), np.nan
    )
    eth_btc_z63 = _rolling_zscore_1d(eth_btc_log, 63, min_periods=15)
    eth_btc_mom21 = np.where(
        np.isfinite(eth_r21) & np.isfinite(btc_r21), np.clip(eth_r21 - btc_r21, -2.0, 2.0), np.nan
    )

    # ------------------------------------------------------------------
    # Group 2: Survivorship-Free Spot Cross-Section (12 channels)
    # ------------------------------------------------------------------
    sc = panel.spot_close
    sqv = panel.spot_quote_vol
    valid_s = np.isfinite(sc) & (sc > 0.0)
    prev_valid_s = np.zeros_like(valid_s)
    prev_valid_s[1:] = valid_s[:-1]
    prev_sc = np.ones_like(sc)
    prev_sc[1:] = np.where(valid_s[:-1], sc[:-1], 1.0)
    has_ret_s = valid_s & prev_valid_s
    ret_s = np.where(
        has_ret_s,
        np.clip(np.where(valid_s, sc, 1.0) / prev_sc - 1.0, *_SIMPLE_RET_CLIP),
        np.nan,
    )
    n_ret_s, cs_ew, cs_disp, cs_skew = _masked_moments_skew(ret_s, has_ret_s)
    enough_s = n_ret_s >= int(min_spot_pairs)

    # Lag-1d quote-volume weighted return (strictly causal weights!)
    prev_qv = np.zeros_like(sqv)
    prev_qv[1:] = np.where(np.isfinite(sqv[:-1]) & (sqv[:-1] > 0.0), sqv[:-1], 0.0)
    w_vw = np.where(has_ret_s, prev_qv, 0.0)
    w_sum = w_vw.sum(axis=1)
    cs_vw = np.where(
        enough_s & (w_sum > 0.0),
        (np.where(has_ret_s, ret_s, 0.0) * w_vw).sum(axis=1) / np.maximum(w_sum, 1e-12),
        np.where(enough_s, cs_ew, np.nan),
    )
    cs_breadth = np.where(
        enough_s, (has_ret_s & (ret_s > 0.0)).sum(axis=1) / np.maximum(n_ret_s, 1) - 0.5, np.nan
    )
    cs_tail_crash = np.where(
        enough_s, (has_ret_s & (ret_s < -0.10)).sum(axis=1) / np.maximum(n_ret_s, 1), np.nan
    )

    # Top-10 quote-volume concentration & BTC dominance proxy
    # Mask-honest: top-10 concentration is only meaningful (not identically 1.0) when > 10 coins.
    qv_clean = np.where(valid_s & np.isfinite(sqv) & (sqv > 0.0), sqv, 0.0)
    tot_spot_qv = qv_clean.sum(axis=1)
    n_active_s = valid_s.sum(axis=1).astype(np.float64)
    has_qv = (n_active_s >= int(min_spot_pairs)) & (tot_spot_qv > 0.0)
    has_top10 = has_qv & (n_active_s > 10.0)
    if qv_clean.shape[1] > 10:
        qv_sorted = np.sort(qv_clean, axis=1)
        top10_sum = qv_sorted[:, -10:].sum(axis=1)
        top10_conc = np.where(
            has_top10, np.clip(top10_sum / np.maximum(tot_spot_qv, 1e-12), 0.0, 1.0), np.nan
        )
    else:
        top10_conc = np.full(d_len, np.nan, dtype=np.float64)

    active_log_chg = np.full(d_len, np.nan, dtype=np.float64)
    if d_len > 21:
        ok_ac = (n_active_s[21:] >= 1.0) & (n_active_s[:-21] >= 1.0)
        active_log_chg[21:] = np.where(
            ok_ac,
            np.clip(np.log((n_active_s[21:] + 1.0) / (n_active_s[:-21] + 1.0)), -2.0, 2.0),
            np.nan,
        )

    btc_dom = np.where(
        has_qv & np.isfinite(btc_qv) & (btc_qv > 0.0),
        np.clip(btc_qv / np.maximum(tot_spot_qv, 1e-12), 0.0, 1.0),
        np.nan,
    )
    btc_dom_ma21 = _rolling_mean_1d(btc_dom, 21, min_periods=5)
    btc_dom_shift = np.where(
        np.isfinite(btc_dom) & np.isfinite(btc_dom_ma21), btc_dom - btc_dom_ma21, np.nan
    )

    # Weekend / inter-session gap returns (since previous equity session's crypto cutoff!)
    prev_safe = np.zeros(n_t, dtype=np.int64)
    prev_safe[1:] = safe_idx[:-1]
    has_prev_sess = in_grid.copy()
    has_prev_sess[0] = False
    has_prev_sess[1:] &= in_grid[:-1]

    btc_gap = np.full(n_t, np.nan, dtype=np.float64)
    for t in np.nonzero(has_prev_sess)[0].tolist():
        c_now, c_old = float(btc_c[safe_idx[t]]), float(btc_c[prev_safe[t]])
        if math.isfinite(c_now) and math.isfinite(c_old) and c_now > 0.0 and c_old > 0.0:
            btc_gap[t] = float(np.clip(math.log(c_now / c_old), -_LOG_RET_CLIP, _LOG_RET_CLIP))

    both_gap = has_prev_sess[:, None] & valid_s[safe_idx] & valid_s[prev_safe]
    gap_now = np.where(both_gap, sc[safe_idx], 1.0)
    gap_old = np.where(both_gap, sc[prev_safe], 1.0)
    gap_r = np.where(both_gap, np.clip(gap_now / gap_old - 1.0, *_SIMPLE_RET_CLIP), np.nan)
    n_gap, gap_ew, _, _ = _masked_moments_skew(gap_r, both_gap)
    cs_gap_ew = np.where(n_gap >= int(min_spot_pairs), gap_ew, np.nan)

    # ------------------------------------------------------------------
    # Group 3: Perpetual Futures, Funding Dynamics & 1h Orderflow (14 channels)
    # ------------------------------------------------------------------
    pf_scaled = panel.perp_funding_24h * _FUNDING_SCALE
    f_on = np.isfinite(pf_scaled)
    n_f, _, f_disp_raw, _ = _masked_moments_skew(pf_scaled, f_on)
    f_enough = n_f >= int(min_perp_pairs)
    f_med = np.where(f_enough, _row_median(pf_scaled, n_f), np.nan)
    f_disp = np.where(f_enough & (n_f >= 2), f_disp_raw, np.nan)
    f_cum7 = _rolling_sum_1d(f_med, 7, min_periods=3)
    f_carry_z30 = _rolling_zscore_1d(f_med, 30, min_periods=10)
    # Thresholds in scaled units (1e3 * funding_24h): 0.6 => 0.06%/24h (2bp/8h), -0.3 => -0.03%/24h
    f_ext_pos = np.where(
        f_enough, (f_on & (pf_scaled > 0.6)).sum(axis=1) / np.maximum(n_f, 1), np.nan
    )
    f_ext_neg = np.where(
        f_enough, (f_on & (pf_scaled < -0.3)).sum(axis=1) / np.maximum(n_f, 1), np.nan
    )

    btc_fund = (
        pf_scaled[:, panel.perp_symbols.index("BTCUSDT")]
        if "BTCUSDT" in panel.perp_symbols
        else np.full(d_len, np.nan, dtype=np.float64)
    )
    eth_fund = (
        pf_scaled[:, panel.perp_symbols.index("ETHUSDT")]
        if "ETHUSDT" in panel.perp_symbols
        else np.full(d_len, np.nan, dtype=np.float64)
    )

    # Perp-vs-spot return spread & basis proxy
    btc_pc = (
        panel.perp_close[:, panel.perp_symbols.index("BTCUSDT")]
        if "BTCUSDT" in panel.perp_symbols
        else np.full(d_len, np.nan, dtype=np.float64)
    )
    btc_pr1 = _rolling_log_return(btc_pc, 1)
    btc_ps_spread = np.where(
        np.isfinite(btc_pr1) & np.isfinite(btc_r1),
        np.clip(btc_pr1 - btc_r1, -0.25, 0.25),
        np.nan,
    )
    ok_bps = np.isfinite(btc_pc) & (btc_pc > 0.0) & np.isfinite(btc_c) & (btc_c > 0.0)
    btc_basis = np.where(
        ok_bps,
        np.clip(np.log(np.where(ok_bps, btc_pc, 1.0) / np.where(ok_bps, btc_c, 1.0)), -0.1, 0.1),
        np.nan,
    )

    # Matched perp-spot cross-sectional median basis
    shared_syms = [s for s in panel.perp_symbols if s in panel.spot_symbols]
    if shared_syms:
        s_idx_sh = [panel.spot_symbols.index(s) for s in shared_syms]
        p_idx_sh = [panel.perp_symbols.index(s) for s in shared_syms]
        sc_sh = panel.spot_close[:, s_idx_sh]
        pc_sh = panel.perp_close[:, p_idx_sh]
        ok_sh = np.isfinite(sc_sh) & (sc_sh > 0.0) & np.isfinite(pc_sh) & (pc_sh > 0.0)
        basis_sh = np.where(
            ok_sh,
            np.clip(np.log(np.where(ok_sh, pc_sh, 1.0) / np.where(ok_sh, sc_sh, 1.0)), -0.1, 0.1),
            np.nan,
        )
        n_sh = ok_sh.sum(axis=1)
        mkt_basis_med = np.where(n_sh >= int(min_perp_pairs), _row_median(basis_sh, n_sh), np.nan)
    else:
        mkt_basis_med = np.full(d_len, np.nan, dtype=np.float64)

    # Perp volume share
    pqv_clean = np.where(
        np.isfinite(panel.perp_quote_vol) & (panel.perp_quote_vol > 0.0), panel.perp_quote_vol, 0.0
    )
    tot_perp_qv = pqv_clean.sum(axis=1)
    has_pvol = (tot_perp_qv > 0.0) & (tot_spot_qv > 0.0)
    perp_vol_share = np.where(
        has_pvol,
        np.clip(tot_perp_qv / np.maximum(tot_perp_qv + tot_spot_qv, 1e-12), 0.0, 1.0),
        np.nan,
    )

    # 1h taker buy imbalance (BTC & market equal-weight across spot pairs with taker flow)
    ok_btc_tb = np.isfinite(btc_tb) & np.isfinite(btc_qv) & (btc_qv > 0.0)
    btc_taker_imb = np.where(
        ok_btc_tb,
        np.clip(2.0 * (btc_tb / np.maximum(btc_qv, 1e-12)) - 1.0, -1.0, 1.0),
        np.nan,
    )
    ok_s_tb = np.isfinite(panel.spot_taker_buy_qv) & np.isfinite(sqv) & (sqv > 0.0)
    s_imb = np.where(
        ok_s_tb,
        np.clip(2.0 * (panel.spot_taker_buy_qv / np.maximum(sqv, 1e-12)) - 1.0, -1.0, 1.0),
        np.nan,
    )
    n_tb, mkt_tb_mean, _, _ = _masked_moments_skew(s_imb, ok_s_tb)
    mkt_taker_imb = np.where(n_tb >= int(min_spot_pairs), mkt_tb_mean, np.nan)

    # Parameter-free, strictly causal asinh compression for zero-inflated / point-mass
    # heavy-tailed channels (prevents >15% +-8 sigma clipping under train-only robust scaling;
    # linear f_med is preserved upstream for f_cum7 and f_carry_z30).
    cs_tail_crash_comp = np.where(
        np.isfinite(cs_tail_crash), np.arcsinh(cs_tail_crash / 0.005), np.nan
    )
    f_med_comp = np.where(np.isfinite(f_med), np.arcsinh((f_med - 0.3) / 0.05), np.nan)
    f_ext_pos_comp = np.where(np.isfinite(f_ext_pos), np.arcsinh(f_ext_pos / 0.02), np.nan)

    # Assemble 44 core aligned channels
    core_map: dict[str, np.ndarray] = {
        "btc_ret_1d": _align(btc_r1),
        "btc_ret_5d": _align(btc_r5),
        "btc_ret_21d": _align(btc_r21),
        "btc_ret_63d": _align(btc_r63),
        "btc_rv_5d": _align(btc_rv5),
        "btc_rv_21d": _align(btc_rv21),
        "btc_parkinson_range_1d": _align(btc_pk),
        "btc_dvol_zscore_30d": _align(btc_dvz),
        "eth_ret_1d": _align(eth_r1),
        "eth_ret_5d": _align(eth_r5),
        "eth_ret_21d": _align(eth_r21),
        "eth_ret_63d": _align(eth_r63),
        "eth_rv_5d": _align(eth_rv5),
        "eth_rv_21d": _align(eth_rv21),
        "eth_parkinson_range_1d": _align(eth_pk),
        "eth_dvol_zscore_30d": _align(eth_dvz),
        "eth_btc_ratio_zscore_63d": _align(eth_btc_z63),
        "eth_btc_mom_21d": _align(eth_btc_mom21),
        "spot_cs_ret_ew_1d": _align(np.where(enough_s, cs_ew, np.nan)),
        "spot_cs_ret_vw_1d": _align(cs_vw),
        "spot_cs_breadth_1d": _align(cs_breadth),
        "spot_cs_dispersion_1d": _align(np.where(enough_s, cs_disp, np.nan)),
        "spot_cs_skew_1d": _align(np.where(enough_s, cs_skew, np.nan)),
        "spot_cs_tail_crash_frac_1d": _align(cs_tail_crash_comp),
        "spot_cs_top10_vol_conc_1d": _align(top10_conc),
        "spot_active_count_log_chg_21d": _align(active_log_chg),
        "btc_vol_dominance_share": _align(btc_dom),
        "btc_dominance_shift_21d": _align(btc_dom_shift),
        "btc_weekend_gap_ret": btc_gap,
        "spot_cs_weekend_gap_ret_ew": cs_gap_ew,
        "btc_funding_24h": _align(btc_fund),
        "eth_funding_24h": _align(eth_fund),
        "mkt_funding_median_24h": _align(f_med_comp),
        "mkt_funding_cum_7d": _align(f_cum7),
        "mkt_funding_disp_24h": _align(f_disp),
        "mkt_funding_extreme_pos_frac": _align(f_ext_pos_comp),
        "mkt_funding_extreme_neg_frac": _align(f_ext_neg),
        "funding_carry_zscore_30d": _align(f_carry_z30),
        "btc_perp_spot_ret_spread_1d": _align(btc_ps_spread),
        "btc_perp_spot_basis_proxy": _align(btc_basis),
        "mkt_perp_spot_basis_median": _align(mkt_basis_med),
        "perp_vol_share": _align(perp_vol_share),
        "btc_taker_buy_imb_1d": _align(btc_taker_imb),
        "mkt_taker_buy_imb_1d": _align(mkt_taker_imb),
    }

    # Optional Group 4: Binance Derivatives OI & Positioning
    included_opt: list[str] = []
    omitted_opt: list[str] = []
    opt_candidates: dict[str, np.ndarray] = {}
    if include_optional_derivs:
        if panel.derivs_prem_btc is not None:
            opt_candidates["derivs_prem_index_basis_btc"] = _align(
                np.clip(panel.derivs_prem_btc, -0.1, 0.1)
            )
        if panel.derivs_prem_med is not None:
            opt_candidates["derivs_prem_index_basis_z30"] = _align(
                _rolling_zscore_1d(panel.derivs_prem_med, 30, min_periods=10)
            )
        if panel.derivs_oi_val_total is not None:
            oi_v = panel.derivs_oi_val_total
            opt_candidates["derivs_oi_log_chg_1d"] = _align(_rolling_log_return(oi_v, 1))
            ok_oiv = np.isfinite(oi_v) & (oi_v > 0.0) & (tot_perp_qv > 0.0)
            # Scale-invariant log-ratio (unlike log1p which stays linear for ratios << 1 and
            # clips >15% across bull/bear volume regime shifts).
            oi_ratio = np.where(
                ok_oiv,
                np.clip(np.log(np.maximum(oi_v / np.maximum(tot_perp_qv, 1.0), 1e-6)), -10.0, 5.0),
                np.nan,
            )
            opt_candidates["derivs_oi_to_vol_ratio"] = _align(oi_ratio)
        if panel.derivs_toptrader_ls_med is not None:
            opt_candidates["derivs_toptrader_ls_ratio_med"] = _align(
                np.clip(panel.derivs_toptrader_ls_med, -3.0, 3.0)
            )
        if panel.derivs_taker_ls_vol_med is not None:
            opt_candidates["derivs_taker_ls_vol_ratio_med"] = _align(
                np.clip(panel.derivs_taker_ls_vol_med, -3.0, 3.0)
            )

        for name in OPTIONAL_DERIVS_FEATURE_NAMES:
            arr = opt_candidates.get(name)
            if arr is None:
                omitted_opt.append(name)
                continue
            fin = np.isfinite(arr)
            if int(fin.sum()) >= 5 and float(arr[fin].max() - arr[fin].min()) > 1e-12:
                core_map[name] = arr
                included_opt.append(name)
            else:
                omitted_opt.append(name)
    else:
        omitted_opt = list(OPTIONAL_DERIVS_FEATURE_NAMES)

    # On 24/7 crypto calendars (Sat-Sun active inside the crypto grid), inter-session weekend-gap
    # returns are exact 1.0 duplicates of 1d returns; drop them cleanly while keeping all 50
    # channels on Mon-Fri US/CN equity calendars (immune to pre-2014 1926-1952 NYSE Saturdays!).
    is_24x7_calendar = panel.market.strip().upper() == "CRYPTO" or (
        bool(in_grid.any()) and bool(np.any(((se[in_grid] + 3) % 7) > 4))
    )
    if drop_weekend_gap_on_24x7 and is_24x7_calendar:
        core_names = tuple(
            n for n in CORE_CRYPTO_V2_FEATURE_NAMES if n not in WEEKEND_GAP_CONTEXT_CHANNELS
        )
        pruned_weekend = list(WEEKEND_GAP_CONTEXT_CHANNELS)
    else:
        core_names = tuple(CORE_CRYPTO_V2_FEATURE_NAMES)
        pruned_weekend = []

    feature_names = core_names + tuple(included_opt)
    vals = np.column_stack([core_map[name] for name in feature_names])
    mask_bool = np.isfinite(vals)
    features = np.where(mask_bool, vals, 0.0).astype(np.float32)
    mask = mask_bool.astype(np.uint8)

    if not allow_dead_columns:
        assert_no_dead_or_constant_columns(
            features, mask, feature_names, context=f"crypto_context_v2:{panel.market}"
        )

    meta = {
        "market": panel.market,
        "n_core_channels": len(core_names),
        "pruned_weekend_gap_channels": pruned_weekend,
        "asinh_compressed_channels": [
            "spot_cs_tail_crash_frac_1d",
            "mkt_funding_median_24h",
            "mkt_funding_extreme_pos_frac",
        ],
        "optional_derivs_included": included_opt,
        "optional_derivs_omitted": omitted_opt,
        "n_total_channels": len(feature_names),
        "panel_metadata": dict(panel.metadata or {}),
    }
    return features, mask, feature_names, meta


def assert_no_dead_or_constant_columns(
    features: np.ndarray,
    mask: np.ndarray,
    feature_names: Sequence[str],
    *,
    context: str = "block",
) -> None:
    """Fail closed if any column has 0 observed entries or zero observed variance."""
    f = np.asarray(features, dtype=np.float32)
    m = np.asarray(mask, dtype=np.uint8) > 0
    if not bool(np.isfinite(f).all()):
        raise ValueError(f"{context}: non-finite values detected")
    if bool(np.any(f[~m] != 0.0)):
        raise ValueError(f"{context}: non-zero values where mask == 0")
    dead: list[str] = []
    const: list[str] = []
    for j, name in enumerate(feature_names):
        mj = m[:, j]
        if not bool(mj.any()):
            dead.append(str(name))
        else:
            vj = f[mj, j]
            if float(vj.max()) - float(vj.min()) <= 1e-12:
                const.append(str(name))
    if dead or const:
        raise ValueError(
            f"{context} failed zero-dead-column gate: dead={dead[:10]} (n={len(dead)}), "
            f"constant={const[:10]} (n={len(const)})"
        )


def write_crypto_context_v2_block(
    out_dir: Path | str,
    *,
    features: np.ndarray,
    mask: np.ndarray,
    feature_names: Sequence[str],
    session_epochs: np.ndarray | Sequence[int],
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Validate zero dead/const columns and write ``crypto_context_v2`` via write_feature_block."""
    if not allow_dead_columns:
        assert_no_dead_or_constant_columns(
            features, mask, feature_names, context=f"write:{Path(out_dir).name}"
        )
    return write_feature_block(
        out_dir,
        features=np.ascontiguousarray(features, dtype=np.float32),
        mask=np.ascontiguousarray(mask, dtype=np.uint8),
        feature_names=feature_names,
        session_epochs=session_epochs,
        extra=extra,
    )
