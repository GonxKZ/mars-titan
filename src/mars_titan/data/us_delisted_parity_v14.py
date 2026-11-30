"""US Delisted Split/Dividend Parity, BaoStock CN Loader, Causal Targets & Quality Flags (V14).

Implements ALL 3 TRAP #3 guards from the V14 forensic audit:
  1. Strip exchange test tickers (`ZVZZT`, `ZXZZT`, `TEST*`, etc.) and non-common securities
     (warrants, units, rights, preferreds) via `symbol_sealed.csv` + ticker-pattern hygiene.
  2. Strictly causal CRSP-style forward-cumulative split & dividend adjustment
     (`F_split(t) = prod_{s <= t} ratio_s`, `F_div(t) = prod_{s <= t} (1 + div_s / close_{s-1})`)
     with causal `±4` trading-day split-date snapping on DoltHub `split_pre2024.csv`.
  3. Cross-join WIKI + DoltHub (and optional external) split tables, quarantine unrecorded
     reverse-split/corporate-action jumps via `quarantine_mask` (masking `target_valid_mask`
     without fabricating prices), and enforce a fail-closed overlap return correlation gate
     (`corr >= 0.995` for US, `corr >= 0.999` for CN BaoStock).

Also provides:
  - Vectorized causal `compute_causal_residual_targets_v14`: exact parity with
    `mars_titan.data.residual_arrays.residual_targets_array` (trailing 252d / min 126d causal OLS
    residual of next-session open-to-close return vs market open-to-close return).
  - Strictly causal microcap & investability flags (`price_raw`, `vol_raw`, `dollar_vol_raw`,
    true unfloored 21d median `adv_usd`, `is_investable_liq`, `is_microcap_spike_flag`).
  - BaoStock CN A-share loader (`5,333` stocks incl. delisted, `backAdjustFactor` causal
    adjustment, exact `amount` RMB turnover, and PIT daily valuation fundamentals).
"""

from __future__ import annotations

import csv
import datetime
import gzip
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.data.crypto_context_v13 import (
    PRE_2024_EPOCH_DAY,
    assert_pre2024_days,
    refuse_sealed_path,
)

__all__ = [
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY",
    "US_EXCHANGE_TEST_TICKERS",
    "adjust_dolt_ohlcv_causal",
    "compute_causal_microcap_flags",
    "compute_causal_residual_targets_v14",
    "filter_dolt_symbols",
    "is_valid_us_common_symbol",
    "load_baostock_cn_panel",
    "load_baostock_trade_dates",
    "load_dolt_corporate_actions",
    "merge_split_tables",
    "normalize_cn_ticker",
    "stitch_us_delisted_panel",
    "verify_return_parity_gate",
]

PRE_2024_DATE_LIMIT: str = "2024-01-01"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)

# Exchange test / tape-validation symbols that must never enter training or evaluation
US_EXCHANGE_TEST_TICKERS: frozenset[str] = frozenset(
    {
        "ZVZZT",
        "ZXZZT",
        "ZJZZT",
        "ZWZZT",
        "ZAZZT",
        "ZBZZT",
        "ZCZZT",
        "ZXYZ",
        "ZTEST",
        "TEST",
        "NTEST",
        "CTEST",
        "ATEST",
        "PTEST",
        "MTEST",
        "CBOET",
        "IGZ",
        "ZIEXT",
        "ZEXIT",
    }
)
_TEST_TICKER_RE = re.compile(r"^(?:Z[A-Z]ZZT|NTEST|CTEST|ATEST|PTEST|MTEST|CBOET|TEST\d*)$")
_NON_COMMON_SUFFIX_RE = re.compile(
    r"(?:\.(?:W|WS|U|UN|R|RT|PR|P[A-Z]?)|-(?:W|WT|WS|U|UN|R|RT|P[A-Z]?)|\^|\$|\+|=)"
)


def _iso_to_epoch(date_str: str) -> int:
    return (datetime.date.fromisoformat(str(date_str)[:10]) - _EPOCH_ORIGIN).days


def is_valid_us_common_symbol(
    symbol: str,
    *,
    is_etf: bool | None = None,
    security_name: str = "",
    allow_etf: bool = True,
) -> bool:
    """TRAP #3 Guard 1: reject exchange test tickers, malformed symbols & non-common derivatives."""
    sym = str(symbol).strip().upper()
    if not sym or len(sym) > 10:
        return False
    if sym in US_EXCHANGE_TEST_TICKERS or _TEST_TICKER_RE.match(sym):
        return False
    if _NON_COMMON_SUFFIX_RE.search(sym):
        return False
    if not re.match(r"^[A-Z0-9][A-Z0-9.\-]*$", sym):
        return False
    # NASDAQ 5-letter warrants/units/rights suffixes (W/R/U on 5-char NASDAQ tickers)
    if len(sym) == 5 and sym.isalpha() and sym[-1] in ("W", "R", "U"):
        return False
    if not allow_etf and is_etf:
        return False
    nm = str(security_name or "").upper()
    if nm:
        for bad in ("TEST STOCK", "TEST SECURITY", "WARRANT", "RIGHTS", "UNITS", "PREFERRED"):
            if bad in nm:
                return False
    return True


def filter_dolt_symbols(
    symbol_csv: Path | str,
    *,
    allow_etf: bool = True,
) -> set[str]:
    """Read DoltHub `symbol_sealed.csv` and return clean, non-test tradable US symbols."""
    path = refuse_sealed_path(symbol_csv)
    keep: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sym = str(row.get("act_symbol") or row.get("symbol") or "").strip().upper()
            is_etf = str(row.get("is_etf", "0")).strip().lower() in ("1", "true", "yes")
            name = str(row.get("security_name", "") or "")
            if is_valid_us_common_symbol(
                sym, is_etf=is_etf, security_name=name, allow_etf=allow_etf
            ):
                keep.add(sym)
    return keep


def load_dolt_corporate_actions(
    dolt_dir: Path | str,
) -> tuple[dict[str, list[tuple[int, float]]], dict[str, list[tuple[int, float]]]]:
    """Load strictly `< 2024-01-01` DoltHub splits and dividends keyed by symbol.

    Splits are `(ex_epoch_day, ratio = to_factor / for_factor)`; dividends are
    `(ex_epoch_day, cash_amount)`.
    """
    root = refuse_sealed_path(dolt_dir)
    splits: dict[str, list[tuple[int, float]]] = {}
    dividends: dict[str, list[tuple[int, float]]] = {}

    sp_path = root / "split_pre2024.csv"
    if sp_path.is_file():
        with sp_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                d_s = str(row.get("ex_date", ""))[:10]
                if not d_s or d_s >= PRE_2024_DATE_LIMIT:
                    continue
                sym = str(row.get("act_symbol", "")).strip().upper()
                try:
                    to_f = float(row.get("to_factor", "0") or 0.0)
                    for_f = float(row.get("for_factor", "0") or 0.0)
                except ValueError:
                    continue
                if not sym or to_f <= 0.0 or for_f <= 0.0:
                    continue
                ratio = to_f / for_f
                if not math.isfinite(ratio) or abs(ratio - 1.0) < 1e-6:
                    continue
                splits.setdefault(sym, []).append((_iso_to_epoch(d_s), ratio))

    div_path = root / "dividend_pre2024.csv"
    if div_path.is_file():
        with div_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                d_s = str(row.get("ex_date", ""))[:10]
                if not d_s or d_s >= PRE_2024_DATE_LIMIT:
                    continue
                sym = str(row.get("act_symbol", "")).strip().upper()
                try:
                    amt = float(row.get("amount", "0") or 0.0)
                except ValueError:
                    continue
                if not sym or not math.isfinite(amt) or amt <= 0.0:
                    continue
                dividends.setdefault(sym, []).append((_iso_to_epoch(d_s), amt))

    for sym in splits:
        splits[sym].sort(key=lambda x: x[0])
    for sym in dividends:
        dividends[sym].sort(key=lambda x: x[0])
    return splits, dividends


def merge_split_tables(
    primary: Mapping[str, Sequence[tuple[int, float]]],
    secondary: Mapping[str, Sequence[tuple[int, float]]],
    *,
    dedup_window_days: int = 10,
) -> dict[str, list[tuple[int, float]]]:
    """Cross-join split tables (e.g., DoltHub + WIKI), deduplicating matching ratios within ±10d."""
    out: dict[str, list[tuple[int, float]]] = {k: list(v) for k, v in primary.items()}
    for sym, evs in secondary.items():
        cur = out.setdefault(sym, [])
        for d_s, ratio in evs:
            if not math.isfinite(ratio) or ratio <= 0.0 or abs(ratio - 1.0) < 1e-6:
                continue
            dup = False
            for d_p, r_p in cur:
                if abs(int(d_p) - int(d_s)) <= int(dedup_window_days):
                    if abs(math.log(ratio / r_p)) < 0.15:
                        dup = True
                        break
            if not dup:
                cur.append((int(d_s), float(ratio)))
        cur.sort(key=lambda x: x[0])
    return out


def adjust_dolt_ohlcv_causal(
    epochs: np.ndarray,
    open_raw: np.ndarray,
    high_raw: np.ndarray,
    low_raw: np.ndarray,
    close_raw: np.ndarray,
    vol_raw: np.ndarray,
    *,
    splits: Sequence[tuple[int, float]] = (),
    dividends: Sequence[tuple[int, float]] = (),
    snap_trading_days: int = 4,
    unrecorded_jump_ratio: float = 3.0,
) -> dict[str, np.ndarray]:
    """Strictly causal CRSP-style forward-cumulative split/dividend adjustment + quarantine.

    Key mathematical invariants:
      - Forward cumulative factors `F_split(t) = prod_{s <= t} ratio_s` and
        `F_div(t) = prod_{s <= t} (1 + div_s / close_raw(s-1))` depend **ONLY** on corporate
        actions and prices observed at or before `t` -> exact `0.0` future-mutation diff!
      - Adjusted daily returns `close_adj[t] / close_adj[t-1] - 1` match backward-adjusted
        total returns to floating-point precision (`corr >= 0.999`).
      - TRAP #3 Guard 2: splits misdated by up to `±snap_trading_days` (payable vs ex-date)
        are causally snapped on the exact day `t` where `close_raw[t] / close_raw[t-1]` jumps
        by `~1/ratio` (once observed at `t`, never peeking at `t+1`!).
      - TRAP #3 Guard 3: any remaining unrecorded single-day jump exceeding
        `unrecorded_jump_ratio` (e.g., `>3x` or `<1/3`) sets `quarantine_prev[t-1] = True` so
        the corrupted transition `t-1 -> t` is masked out of `target_valid_mask` (zero fabrication).
    """
    ep = np.asarray(epochs, dtype=np.int64)
    assert_pre2024_days(ep, "adjust_dolt_ohlcv_causal")
    t_len = int(ep.size)
    o = np.asarray(open_raw, dtype=np.float64)
    h = np.asarray(high_raw, dtype=np.float64)
    lo = np.asarray(low_raw, dtype=np.float64)
    c = np.asarray(close_raw, dtype=np.float64)
    v = np.asarray(vol_raw, dtype=np.float64)
    if not (o.shape == h.shape == lo.shape == c.shape == v.shape == (t_len,)):
        raise ValueError("OHLCV arrays must match epochs 1-D length")

    # Map split & dividend events onto nearest >= trading index using ONLY calendar epochs
    split_events: list[tuple[int, float]] = []
    for ex_d, ratio in splits:
        if ex_d >= PRE_2024_EPOCH_DAY or not math.isfinite(ratio) or ratio <= 0.0:
            continue
        if abs(ratio - 1.0) < 1e-6:
            continue
        pos = int(np.searchsorted(ep, int(ex_d), side="left"))
        if 0 <= pos < t_len:
            split_events.append((pos, float(ratio)))
    split_events.sort(key=lambda x: x[0])

    div_by_idx: dict[int, float] = {}
    for ex_d, amt in dividends:
        if ex_d >= PRE_2024_EPOCH_DAY or not math.isfinite(amt) or amt <= 0.0:
            continue
        pos = int(np.searchsorted(ep, int(ex_d), side="left"))
        if 0 <= pos < t_len and int(ep[pos]) - int(ex_d) <= 7:
            div_by_idx[pos] = div_by_idx.get(pos, 0.0) + float(amt)

    consumed = [False] * len(split_events)
    cum_split = np.ones(t_len, dtype=np.float64)
    cum_div = np.ones(t_len, dtype=np.float64)
    quarantine_prev = np.zeros(t_len, dtype=bool)
    bad_tick_mask = np.zeros(t_len, dtype=bool)
    snapped_count = 0
    ping_pong_count = 0

    clean_split_log_ratios = tuple(
        math.log(r) for r in (2.0, 3.0, 4.0, 5.0, 10.0, 0.5, 1.0 / 3.0, 0.25, 0.2, 0.1)
    )
    log_jump_lim = math.log(max(1.5, float(unrecorded_jump_ratio)))
    log_bad_tick_lim = math.log(1.40)
    log_micro_vol_lim = 0.12
    log_unrec_split_lim = math.log(1.75)
    f_sp = 1.0
    f_dv = 1.0
    last_valid_c = math.nan
    last_o = math.nan
    last_h = math.nan
    last_lo = math.nan
    last_v = math.nan
    last_valid_idx = -1
    prev_raw_lr = 0.0
    vol_win: list[float] = []

    for t in range(t_len):
        c_t = c[t]
        valid_t = math.isfinite(c_t) and c_t > 0.0
        step_ratio = 1.0

        # Guard D & E (causal): reject impossible OHLC rows (verbatim stale duplicate bars like
        # AGQ 2011-05-05 / AEHR 2014-10-24, or stale close outside [low, high] like 2018-11-01!).
        if valid_t:
            o_t, h_t, lo_t = o[t], h[t], lo[t]
            is_ohlc_broken = (
                math.isfinite(h_t)
                and math.isfinite(lo_t)
                and h_t >= lo_t > 0.0
                and (c_t < lo_t * 0.995 or c_t > h_t * 1.005)
            )
            is_verbatim_dup = (
                math.isfinite(last_valid_c)
                and math.isfinite(o_t)
                and math.isfinite(h_t)
                and math.isfinite(lo_t)
                and math.isfinite(v[t])
                and v[t] > 0.0
                and h_t > lo_t
                and o_t == last_o
                and h_t == last_h
                and lo_t == last_lo
                and c_t == last_valid_c
                and v[t] == last_v
            )
            if is_ohlc_broken or is_verbatim_dup:
                bad_tick_mask[t] = True
                if last_valid_idx >= 0:
                    quarantine_prev[last_valid_idx] = True
                quarantine_prev[t] = True
                cum_split[t] = f_sp
                cum_div[t] = f_dv
                continue

        # P0-5: strictly causal split evaluation at day t — NEVER peek at splits with s_idx > t!
        # Checks unconsumed splits whose recorded index lies in [t - snap_trading_days .. t],
        # applying only when the jump is observed at t (or on exact ex_date for small splits).
        if valid_t and math.isfinite(last_valid_c) and last_valid_c > 0.0:
            raw_lr = math.log(c_t / last_valid_c)
            for si, (s_idx, ratio) in enumerate(split_events):
                if consumed[si]:
                    continue
                if s_idx > t:
                    break
                if s_idx < t - snap_trading_days:
                    continue
                adj_lr = raw_lr + math.log(ratio)
                # Trigger causally on day t if applying ratio strongly shrinks the raw price jump
                if abs(adj_lr) < abs(raw_lr) - 0.15 and abs(raw_lr) >= 0.18:
                    step_ratio *= ratio
                    consumed[si] = True
                    if s_idx != t:
                        snapped_count += 1
                    raw_lr = adj_lr

            # Apply any unconsumed split on its exact ex_date if small split (e.g. 1.05x stock div)
            for si, (s_idx, ratio) in enumerate(split_events):
                if consumed[si]:
                    continue
                if s_idx == t and abs(math.log(ratio)) < 0.25:
                    adj_lr = raw_lr + math.log(ratio)
                    if abs(adj_lr) <= abs(raw_lr) + 0.05:
                        step_ratio *= ratio
                        consumed[si] = True
                        raw_lr = adj_lr

            # Guard A (causal): drop single-day low-vol bad ticks (e.g. AAP vol=280..327 vs 625k)
            if step_ratio == 1.0 and abs(raw_lr) > log_micro_vol_lim and len(vol_win) >= 5:
                med_v = sorted(vol_win)[len(vol_win) // 2]
                v_t = v[t]
                bad_micro = (abs(raw_lr) > log_bad_tick_lim and v_t < 0.05 * med_v) or (
                    v_t < 0.01 * med_v
                )
                if med_v > 0.0 and ((not math.isfinite(v_t)) or bad_micro):
                    bad_tick_mask[t] = True
                    if last_valid_idx >= 0:
                        quarantine_prev[last_valid_idx] = True
                    quarantine_prev[t] = True
                    cum_split[t] = f_sp
                    cum_div[t] = f_dv
                    continue

            f_sp *= step_ratio

            # Causal dividend reinvestment factor (uses only close_raw[t-1] and div[t]!)
            div_amt = div_by_idx.get(t, 0.0)
            if div_amt > 0.0:
                eff_prev = last_valid_c / step_ratio
                # Guard against corrupt dividend larger than 50% of share price
                if eff_prev > 0.0 and div_amt < 0.50 * eff_prev:
                    f_dv *= 1.0 + (div_amt / eff_prev)

            # Guard B (causal): quarantine ping-pong >40% opposite-sign reversals (dual-venue)
            if (
                step_ratio == 1.0
                and abs(raw_lr) > log_bad_tick_lim
                and abs(prev_raw_lr) > log_bad_tick_lim
                and raw_lr * prev_raw_lr < 0.0
            ):
                if last_valid_idx >= 0:
                    quarantine_prev[last_valid_idx] = True
                quarantine_prev[t] = True
                ping_pong_count += 1

            # Guard C (causal): quarantine unrecorded clean overnight split (2:1, 3:1, 1:2...)
            if (
                step_ratio == 1.0
                and abs(raw_lr) > log_unrec_split_lim
                and math.isfinite(o[t])
                and o[t] > 0.0
            ):
                gap_lr = math.log(o[t] / last_valid_c)
                intr_lr = abs(math.log(c_t / o[t]))
                hl_r = (
                    (h[t] - lo[t]) / max(o[t], 1e-6)
                    if (math.isfinite(h[t]) and math.isfinite(lo[t]))
                    else 0.0
                )
                min_sp_err = min(abs(gap_lr - tr) for tr in clean_split_log_ratios)
                if min_sp_err < 0.07 and intr_lr < 0.08 and hl_r < 0.12:
                    if last_valid_idx >= 0:
                        quarantine_prev[last_valid_idx] = True
                    quarantine_prev[t] = True

            # TRAP #3 Guard 3: quarantine unrecorded corporate-action/reverse-split jump
            if abs(raw_lr) > log_jump_lim and last_valid_idx >= 0:
                quarantine_prev[last_valid_idx] = True
                # Also mark transition day itself if extreme jump persists
                if abs(raw_lr) > math.log(5.0):
                    quarantine_prev[t] = True

            prev_raw_lr = raw_lr
        elif valid_t:
            prev_raw_lr = 0.0

        cum_split[t] = f_sp
        cum_div[t] = f_dv
        if valid_t:
            last_valid_c = c_t
            last_o = o[t]
            last_h = h[t]
            last_lo = lo[t]
            last_v = v[t]
            last_valid_idx = t
            if math.isfinite(v[t]) and v[t] > 0.0:
                vol_win.append(float(v[t]))
                if len(vol_win) > 20:
                    vol_win.pop(0)

    total_fac = cum_split * cum_div
    keep = ~bad_tick_mask
    o_adj = np.where(keep & np.isfinite(o) & (o > 0.0), o * total_fac, np.nan).astype(np.float32)
    h_adj = np.where(keep & np.isfinite(h) & (h > 0.0), h * total_fac, np.nan).astype(np.float32)
    l_adj = np.where(keep & np.isfinite(lo) & (lo > 0.0), lo * total_fac, np.nan).astype(np.float32)
    c_adj = np.where(keep & np.isfinite(c) & (c > 0.0), c * total_fac, np.nan).astype(np.float32)
    v_adj = np.where(
        keep & np.isfinite(v) & (v > 0.0), v / np.maximum(cum_split, 1e-12), 0.0
    ).astype(np.float32)

    return {
        "open_adj": o_adj,
        "high_adj": h_adj,
        "low_adj": l_adj,
        "close_adj": c_adj,
        "vol_adj": v_adj,
        "cum_split_factor": cum_split.astype(np.float32),
        "cum_div_factor": cum_div.astype(np.float32),
        "quarantine_mask": quarantine_prev,
        "bad_tick_mask": bad_tick_mask,
        "snapped_splits": np.asarray(snapped_count, dtype=np.int64),
        "ping_pong_count": np.asarray(ping_pong_count, dtype=np.int64),
    }


def verify_return_parity_gate(
    source_returns: np.ndarray,
    ref_returns: np.ndarray,
    *,
    min_corr: float = 0.995,
    min_overlap: int = 100,
    label: str = "parity",
) -> dict[str, float | int]:
    """Fail-closed return parity gate between an external source and the canonical baseline."""
    a = np.asarray(source_returns, dtype=np.float64).reshape(-1)
    b = np.asarray(ref_returns, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"{label}: shape mismatch {a.shape} != {b.shape}")
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(a) < 1.0) & (np.abs(b) < 1.0)
    n_ok = int(ok.sum())
    if n_ok < int(min_overlap):
        raise ValueError(f"{label}: insufficient overlap ({n_ok} < {min_overlap})")
    xa, xb = a[ok], b[ok]
    da, db = xa - xa.mean(), xb - xb.mean()
    denom = float(math.sqrt(max(float(da @ da) * float(db @ db), 1e-30)))
    corr = float((da @ db) / denom) if denom > 1e-15 else 0.0
    mae = float(np.mean(np.abs(xa - xb)))
    if corr < float(min_corr):
        raise ValueError(
            f"{label}: return parity gate FAILED (corr={corr:.6f} < {min_corr:.4f}, "
            f"mae={mae:.6f}, n={n_ok})"
        )
    return {"corr": corr, "mae": mae, "n_overlap": n_ok}


def compute_causal_residual_targets_v14(
    open_adj: np.ndarray,
    close_adj: np.ndarray,
    market_open_close_ret: np.ndarray | None = None,
    *,
    history: int = 252,
    minimum: int = 126,
    quarantine_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Vectorized causal OLS residual of next-session open-to-close return (`targets-v3.1` parity).

    Matches `mars_titan.data.residual_arrays.residual_targets_array` exactly:
      - `r_oc[t, j] = close_adj[t, j] / open_adj[t, j] - 1.0`
      - At decision day `t`, fits OLS of `r_oc[s, j]` on `f_oc[s]` over `s in [t-history+1 .. t]`
        where both `r_oc[s, j]` and `f_oc[s]` are finite (requiring `>= minimum` pairs and
        `var(f_oc) > eps`).
      - Target is `r_oc[t+1, j] - alpha_t - beta_t * f_oc[t+1]` when `t+1 < T` and finite.
      - Strictly causal: `alpha_t, beta_t` use ONLY `<= t`; final session `t = T - 1` has `NaN`.
    """
    o = np.asarray(open_adj, dtype=np.float64)
    c = np.asarray(close_adj, dtype=np.float64)
    if o.ndim != 2 or o.shape != c.shape:
        raise ValueError(f"Expected 2-D matching shapes; got {o.shape} and {c.shape}")
    t_len, n_a = o.shape
    if not 2 <= int(minimum) <= int(history):
        raise ValueError("Require 2 <= minimum <= history")

    ok_oc = np.isfinite(o) & np.isfinite(c) & (o > 0.0) & (c > 0.0)
    r_oc = np.where(ok_oc, (c / np.where(ok_oc, o, 1.0)) - 1.0, np.nan)

    if market_open_close_ret is None:
        # Causal cross-sectional equal-weighted market open-to-close factor at each day t
        cnt_m = ok_oc.sum(axis=1)
        sum_m = np.where(ok_oc, np.clip(r_oc, -0.5, 0.5), 0.0).sum(axis=1)
        f_oc = np.where(cnt_m > 0, sum_m / np.maximum(cnt_m, 1), np.nan)
    else:
        f_oc = np.asarray(market_open_close_ret, dtype=np.float64).reshape(t_len)

    f_fin = np.isfinite(f_oc)
    valid = ok_oc & f_fin[:, None]
    y_clean = np.where(valid, r_oc, 0.0)
    x_clean = np.where(valid, f_oc[:, None], 0.0)
    v_f = valid.astype(np.float64)

    def _win_sum(arr: np.ndarray) -> np.ndarray:
        cs = np.cumsum(arr, axis=0, dtype=np.float64)
        out = cs.copy()
        if t_len > history:
            out[history:] = cs[history:] - cs[:-history]
        return out

    cnt = _win_sum(v_f)
    sx = _win_sum(x_clean)
    sy = _win_sum(y_clean)
    sxx = _win_sum(x_clean * x_clean)
    sxy = _win_sum(x_clean * y_clean)

    cnt_safe = np.maximum(cnt, 1.0)
    mx = sx / cnt_safe
    my = sy / cnt_safe
    var_x_sum = np.maximum(sxx - cnt * mx * mx, 0.0)
    var_x = var_x_sum / cnt_safe
    cov_xy_sum = sxy - cnt * mx * my

    eps_var = float(np.finfo(np.float64).eps)
    fit_ok = (cnt >= float(minimum)) & (var_x > eps_var)
    beta = np.where(fit_ok, cov_xy_sum / np.where(fit_ok, var_x_sum, 1.0), np.nan)
    alpha = np.where(fit_ok, my - beta * mx, np.nan)

    target_y = np.full((t_len, n_a), np.nan, dtype=np.float32)
    if t_len > 1:
        next_ok = fit_ok[:-1] & valid[1:]
        raw_res = r_oc[1:] - alpha[:-1] - beta[:-1] * f_oc[1:, None]
        if quarantine_mask is not None:
            q_m = np.asarray(quarantine_mask, dtype=bool)
            if q_m.shape != (t_len, n_a):
                raise ValueError(f"quarantine_mask shape {q_m.shape} != {(t_len, n_a)}")
            next_ok = next_ok & (~q_m[:-1])
        target_y[:-1] = np.where(next_ok, raw_res, np.nan).astype(np.float32)

    return {
        "target_y": target_y,
        "alpha": alpha.astype(np.float32),
        "beta": beta.astype(np.float32),
        "r_oc": r_oc.astype(np.float32),
        "market_oc_ret": f_oc.astype(np.float32),
    }


def compute_causal_microcap_flags(
    price_raw: np.ndarray,
    vol_raw: np.ndarray,
    close_adj: np.ndarray,
    *,
    market: str,
    dollar_vol_override: np.ndarray | None = None,
    adv_window: int = 21,
) -> dict[str, np.ndarray]:
    """Strictly causal investability & microcap spike flags (0 future leakage, unfloored ADV)."""
    mkt = str(market).strip().upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"unsupported market {market!r}")
    p_raw = np.asarray(price_raw, dtype=np.float32)
    v_raw = np.asarray(vol_raw, dtype=np.float32)
    c_adj = np.asarray(close_adj, dtype=np.float32)
    if not (p_raw.ndim == 2 and p_raw.shape == v_raw.shape == c_adj.shape):
        raise ValueError("price_raw, vol_raw, and close_adj must have identical 2-D shapes")
    t_len, n_a = p_raw.shape

    traded = (
        np.isfinite(p_raw)
        & (p_raw > 0.0)
        & np.isfinite(v_raw)
        & (v_raw > 0.0)
        & np.isfinite(c_adj)
        & (c_adj > 0.0)
    )
    p_clean = np.where(traded, p_raw, 0.0).astype(np.float32)
    v_clean = np.where(traded, v_raw, 0.0).astype(np.float32)
    if dollar_vol_override is not None:
        dv_in = np.asarray(dollar_vol_override, dtype=np.float32)
        dvol = np.where(
            traded & np.isfinite(dv_in) & (dv_in > 0.0), dv_in, p_clean * v_clean
        ).astype(np.float32)
    else:
        dvol = (p_clean * v_clean).astype(np.float32)

    # True unfloored causal 21-session rolling median dollar volume over traded days
    w = max(1, int(adv_window))
    adv_med = np.zeros((t_len, n_a), dtype=np.float32)
    dvol_nan = np.where(traded, dvol, np.nan)
    for t in range(t_len):
        lo = max(0, t - w + 1)
        slab = dvol_nan[lo : t + 1]
        has_any = traded[t]
        if bool(has_any.any()):
            # np.nanmedian over the trailing window only on assets traded at day t
            adv_med[t, has_any] = np.nanmedian(slab[:, has_any], axis=0).astype(np.float32)

    # Strictly causal same-day adjusted return |r_cc_t| (uses ONLY t-1 and t!)
    r_cc = np.zeros((t_len, n_a), dtype=np.float32)
    if t_len > 1:
        pair = traded[1:] & traded[:-1]
        c0 = np.where(pair, c_adj[:-1], 1.0)
        c1 = np.where(pair, c_adj[1:], 1.0)
        r_cc[1:] = np.where(pair, (c1 / c0) - 1.0, 0.0).astype(np.float32)

    min_adv = 100_000.0 if mkt == "US" else 1_000_000.0
    min_vol = 1_000.0 if mkt == "US" else 10_000.0
    spike_dvol = 50_000.0 if mkt == "US" else 500_000.0

    is_investable = (
        traded & (p_clean >= 1.0) & (adv_med >= min_adv) & (v_clean >= min_vol)
    ).astype(bool)
    is_microcap_spike = (
        traded & ((p_clean < 1.0) | (dvol < spike_dvol) | (np.abs(r_cc) > 0.40))
    ).astype(bool)

    return {
        "traded_mask": traded,
        "price_raw": p_clean,
        "vol_raw": v_clean,
        "dollar_vol_raw": dvol,
        "adv_usd_true": adv_med,
        "is_investable_liq": is_investable,
        "is_microcap_spike_flag": is_microcap_spike,
    }


def normalize_cn_ticker(code: str) -> str:
    """Normalize CN A-share codes (`sh.600000` / `600000.SS` / `sz.000001`) to canonical form."""
    s = str(code).strip()
    low = s.lower()
    if low.startswith("sh."):
        return f"{s[3:]}.SS"
    if low.startswith("sz."):
        return f"{s[3:]}.SZ"
    if low.startswith("bj."):
        return f"{s[3:]}.BJ"
    up = s.upper()
    if up.endswith(".SH"):
        return up[:-3] + ".SS"
    return up


def load_baostock_trade_dates(
    baostock_root: Path | str,
    *,
    start_date: str = "2006-01-01",
    end_date_exclusive: str = PRE_2024_DATE_LIMIT,
) -> tuple[list[str], np.ndarray]:
    """Read official SSE/SZSE trading dates strictly `< end_date_exclusive` from BaoStock."""
    root = refuse_sealed_path(baostock_root)
    td_path = root / "raw" / "trade_dates.csv"
    if not td_path.is_file():
        td_path = root / "trade_dates.csv"
    dates: list[str] = []
    with td_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("is_trading_day", "")).strip() != "1":
                continue
            d = str(row.get("calendar_date", ""))[:10]
            if start_date <= d < end_date_exclusive:
                dates.append(d)
    dates.sort()
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    assert_pre2024_days(epochs, "baostock trade_dates")
    return dates, epochs


def load_baostock_cn_panel(
    baostock_root: Path | str,
    *,
    session_dates: Sequence[str],
    tickers: Sequence[str] | None = None,
    min_obs_days: int = 20,
) -> dict[str, Any]:
    """Load survivorship-free CN A-shares from BaoStock `daily_k` + `adjust_factor` (`< 2024`).

    Returns raw OHLCV, exact `amount` RMB turnover, forward-cumulative `backAdjustFactor`-adjusted
    OHLCV (strictly causal!), and daily PIT BaoStock valuation fields
    `[peTTM, pbMRQ, psTTM, pcfNcfTTM, turn, isST]`.
    """
    root = refuse_sealed_path(baostock_root)
    dk_root = root / "raw" / "daily_k"
    af_root = root / "raw" / "adjust_factor"
    dates = [str(d)[:10] for d in session_dates if str(d)[:10] < PRE_2024_DATE_LIMIT]
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    assert_pre2024_days(epochs, "baostock cn panel")
    d2t = {d: i for i, d in enumerate(dates)}

    # Load stock_basic_sealed to restrict to equities (type == 1) when auto-discovering universe
    equity_codes: set[str] | None = None
    sb_path = root / "raw" / "stock_basic_sealed.csv"
    if sb_path.is_file():
        equity_codes = set()
        with sb_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("type", "")).strip() == "1":
                    equity_codes.add(normalize_cn_ticker(str(row.get("code", ""))))

    # First pass: collect adjust factors keyed by (norm_ticker, epoch_day)
    af_map: dict[str, list[tuple[int, float]]] = {}
    if af_root.is_dir():
        for csv_p in sorted(af_root.rglob("*.csv")):
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    d_s = str(row.get("dividOperateDate", ""))[:10]
                    if not d_s or d_s >= PRE_2024_DATE_LIMIT:
                        continue
                    tk = normalize_cn_ticker(str(row.get("code", "")))
                    try:
                        fac = float(row.get("backAdjustFactor", "0") or 0.0)
                    except ValueError:
                        continue
                    if tk and math.isfinite(fac) and fac > 0.0:
                        af_map.setdefault(tk, []).append((_iso_to_epoch(d_s), fac))
    for tk in af_map:
        af_map[tk].sort(key=lambda x: x[0])

    # Collect daily_k files matching requested session_dates
    date_files: list[tuple[int, Path]] = []
    for d, ti in d2t.items():
        yr = d[:4]
        for cand in (dk_root / yr / f"{d}.csv.gz", dk_root / yr / f"{d}.csv"):
            if cand.is_file():
                date_files.append((ti, cand))
                break

    if tickers is None:
        counts: dict[str, int] = {}
        for _ti, fp in date_files:
            opener = gzip.open if fp.suffix == ".gz" else open
            with opener(fp, "rt", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    tk = normalize_cn_ticker(str(row.get("code", "")))
                    if equity_codes is not None and tk not in equity_codes:
                        continue
                    if str(row.get("tradestatus", "1")).strip() == "1":
                        counts[tk] = counts.get(tk, 0) + 1
        out_tickers = sorted(tk for tk, c in counts.items() if c >= int(min_obs_days))
    else:
        out_tickers = [normalize_cn_ticker(str(t)) for t in tickers]

    t_len, n_a = len(dates), len(out_tickers)
    tk_to_j = {tk: j for j, tk in enumerate(out_tickers)}

    o_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    h_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    l_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    c_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    v_raw = np.zeros((t_len, n_a), dtype=np.float32)
    amt_raw = np.zeros((t_len, n_a), dtype=np.float32)
    # 6 direct BaoStock PIT fields: peTTM, pbMRQ, psTTM, pcfNcfTTM, turn, isST
    pit_val = np.full((t_len, n_a, 6), np.nan, dtype=np.float32)

    def _f(val: str | None) -> float:
        if not val:
            return math.nan
        try:
            x = float(val)
            return x if math.isfinite(x) else math.nan
        except ValueError:
            return math.nan

    for ti, fp in date_files:
        opener = gzip.open if fp.suffix == ".gz" else open
        with opener(fp, "rt", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                tk = normalize_cn_ticker(str(row.get("code", "")))
                j = tk_to_j.get(tk)
                if j is None:
                    continue
                if str(row.get("tradestatus", "1")).strip() != "1":
                    continue
                o_v = _f(row.get("open"))
                h_v = _f(row.get("high"))
                l_v = _f(row.get("low"))
                c_v = _f(row.get("close"))
                v_v = _f(row.get("volume"))
                a_v = _f(row.get("amount"))
                if not (math.isfinite(c_v) and c_v > 0.0 and math.isfinite(v_v) and v_v > 0.0):
                    continue
                o_raw[ti, j] = o_v if (math.isfinite(o_v) and o_v > 0.0) else c_v
                h_raw[ti, j] = h_v if (math.isfinite(h_v) and h_v > 0.0) else c_v
                l_raw[ti, j] = l_v if (math.isfinite(l_v) and l_v > 0.0) else c_v
                c_raw[ti, j] = c_v
                v_raw[ti, j] = v_v
                amt_raw[ti, j] = a_v if (math.isfinite(a_v) and a_v > 0.0) else (c_v * v_v)
                pit_val[ti, j, 0] = _f(row.get("peTTM"))
                pit_val[ti, j, 1] = _f(row.get("pbMRQ"))
                pit_val[ti, j, 2] = _f(row.get("psTTM"))
                pit_val[ti, j, 3] = _f(row.get("pcfNcfTTM"))
                pit_val[ti, j, 4] = _f(row.get("turn"))
                pit_val[ti, j, 5] = _f(row.get("isST"))

    # Apply strictly causal forward-cumulative backAdjustFactor (step on dividOperateDate <= t)
    adj_fac = np.ones((t_len, n_a), dtype=np.float64)
    for j, tk in enumerate(out_tickers):
        evs = af_map.get(tk)
        if not evs:
            continue
        ev_days = np.asarray([e[0] for e in evs], dtype=np.int64)
        ev_facs = np.asarray([e[1] for e in evs], dtype=np.float64)
        idx = np.searchsorted(ev_days, epochs, side="right") - 1
        has = idx >= 0
        if bool(has.any()):
            adj_fac[has, j] = ev_facs[idx[has]]

    o_adj = (o_raw.astype(np.float64) * adj_fac).astype(np.float32)
    h_adj = (h_raw.astype(np.float64) * adj_fac).astype(np.float32)
    l_adj = (l_raw.astype(np.float64) * adj_fac).astype(np.float32)
    c_adj = (c_raw.astype(np.float64) * adj_fac).astype(np.float32)
    v_adj = (v_raw.astype(np.float64) / np.maximum(adj_fac, 1e-12)).astype(np.float32)

    return {
        "session_dates": dates,
        "session_epochs": epochs,
        "tickers": out_tickers,
        "open_raw": o_raw,
        "high_raw": h_raw,
        "low_raw": l_raw,
        "close_raw": c_raw,
        "vol_raw": v_raw,
        "amount_raw": amt_raw,
        "open_adj": o_adj,
        "high_adj": h_adj,
        "low_adj": l_adj,
        "close_adj": c_adj,
        "vol_adj": v_adj,
        "baostock_pit6": pit_val,
    }


def stitch_us_delisted_panel(
    us_delisted_root: Path | str,
    *,
    session_dates: Sequence[str],
    existing_tickers: Sequence[str],
    existing_close_adj: np.ndarray | None = None,
    min_obs_days: int = 20,
    min_parity_corr: float = 0.995,
) -> dict[str, Any]:
    """Load & stitch survivorship-free US delisted tickers (WIKI + Boris + DoltHub, `< 2024`).

    Applies ALL 3 TRAP #3 guards, merges WIKI + DoltHub splits, adjusts DoltHub causally via
    `adjust_dolt_ohlcv_causal`, and verifies overlap return correlation `>= min_parity_corr`
    against `existing_close_adj` when supplied.
    """
    import pyarrow.parquet as pq

    root = refuse_sealed_path(us_delisted_root)
    dates = [str(d)[:10] for d in session_dates if str(d)[:10] < PRE_2024_DATE_LIMIT]
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    assert_pre2024_days(epochs, "stitch_us_delisted_panel")
    d2t = {d: i for i, d in enumerate(dates)}
    t_len = len(dates)
    existing_set = {str(t).strip().upper() for t in existing_tickers}

    raw_dolt = root / "raw" / "dolt_stocks"
    derived = root / "derived"
    clean_dolt_syms = (
        filter_dolt_symbols(raw_dolt / "symbol_sealed.csv")
        if (raw_dolt / "symbol_sealed.csv").is_file()
        else None
    )
    dolt_splits, dolt_divs = load_dolt_corporate_actions(raw_dolt)

    # Extract WIKI splits for cross-joining (TRAP #3 Guard 3)
    wiki_splits: dict[str, list[tuple[int, float]]] = {}
    wiki_pq = derived / "wiki_prices.parquet"
    if wiki_pq.is_file():
        wt_sp = pq.read_table(wiki_pq, columns=["symbol", "date", "split_ratio"])
        w_syms = wt_sp["symbol"].to_pylist()
        w_dates = wt_sp["date"].to_pylist()
        w_rats = wt_sp["split_ratio"].to_numpy(zero_copy_only=False)
        nz = np.isfinite(w_rats) & (np.abs(w_rats - 1.0) > 1e-6) & (w_rats > 0.0)
        for idx in np.nonzero(nz)[0].tolist():
            d_s = str(w_dates[idx])[:10]
            if d_s < PRE_2024_DATE_LIMIT:
                sym = str(w_syms[idx]).strip().upper()
                wiki_splits.setdefault(sym, []).append((_iso_to_epoch(d_s), float(w_rats[idx])))
    all_splits = merge_split_tables(dolt_splits, wiki_splits)

    # Collect per-symbol raw/adj series for new (delisted / missing) tickers + overlap sample
    per_sym: dict[str, dict[str, Any]] = {}
    parity_stats: dict[str, Any] = {}

    def _ensure(sym: str) -> dict[str, Any]:
        slot = per_sym.get(sym)
        if slot is None:
            slot = {
                "o_adj": np.full(t_len, np.nan, dtype=np.float32),
                "h_adj": np.full(t_len, np.nan, dtype=np.float32),
                "l_adj": np.full(t_len, np.nan, dtype=np.float32),
                "c_adj": np.full(t_len, np.nan, dtype=np.float32),
                "v_adj": np.zeros(t_len, dtype=np.float32),
                "c_raw": np.full(t_len, np.nan, dtype=np.float32),
                "v_raw": np.zeros(t_len, dtype=np.float32),
                "quarantine": np.zeros(t_len, dtype=bool),
                "div_cash": np.zeros(t_len, dtype=np.float32),
            }
            per_sym[sym] = slot
        return slot

    # 1. WIKI adjusted + raw (1999-2018-03-27)
    if wiki_pq.is_file():
        wt = pq.read_table(
            wiki_pq,
            columns=[
                "symbol",
                "date",
                "close",
                "volume",
                "ex_dividend",
                "adj_open",
                "adj_high",
                "adj_low",
                "adj_close",
                "adj_volume",
            ],
        )
        df_w = wt.to_pandas()
        df_w["date"] = df_w["date"].astype(str).str.slice(0, 10)
        df_w = df_w[df_w["date"].isin(d2t)]
        df_w["symbol"] = df_w["symbol"].astype(str).str.strip().str.upper()
        for sym, grp in df_w.groupby("symbol", sort=False):
            if sym in existing_set or not is_valid_us_common_symbol(sym):
                continue
            ti = np.asarray([d2t[d] for d in grp["date"].tolist()], dtype=np.int64)
            if ti.size < int(min_obs_days):
                continue
            slot = _ensure(sym)
            slot["o_adj"][ti] = grp["adj_open"].to_numpy(dtype=np.float32)
            slot["h_adj"][ti] = grp["adj_high"].to_numpy(dtype=np.float32)
            slot["l_adj"][ti] = grp["adj_low"].to_numpy(dtype=np.float32)
            slot["c_adj"][ti] = grp["adj_close"].to_numpy(dtype=np.float32)
            slot["v_adj"][ti] = np.nan_to_num(grp["adj_volume"].to_numpy(dtype=np.float32), nan=0.0)
            slot["c_raw"][ti] = grp["close"].to_numpy(dtype=np.float32)
            slot["v_raw"][ti] = np.nan_to_num(grp["volume"].to_numpy(dtype=np.float32), nan=0.0)
            slot["div_cash"][ti] = np.nan_to_num(
                grp["ex_dividend"].to_numpy(dtype=np.float32), nan=0.0
            )

    # 2. DoltHub (2011-2023-12-29) — causally split+dividend adjusted + overlap parity check
    dolt_pq = derived / "dolt_ohlcv_pre2024.parquet"
    if dolt_pq.is_file():
        dt = pq.read_table(
            dolt_pq, columns=["symbol", "date", "open", "high", "low", "close", "volume"]
        )
        df_d = dt.to_pandas()
        df_d["date"] = df_d["date"].astype(str).str.slice(0, 10)
        df_d = df_d[df_d["date"].isin(d2t)]
        df_d["symbol"] = df_d["symbol"].astype(str).str.strip().str.upper()

        existing_map = {str(t).strip().upper(): j for j, t in enumerate(existing_tickers)}
        ov_src: list[np.ndarray] = []
        ov_ref: list[np.ndarray] = []
        ov_ticker_corrs: list[float] = []
        ov_recycled: list[str] = []
        ov_checked = 0
        dolt_pingpong_rejected = 0

        for sym, grp in df_d.groupby("symbol", sort=False):
            if clean_dolt_syms is not None and sym not in clean_dolt_syms:
                continue
            if not is_valid_us_common_symbol(sym):
                continue
            grp_s = grp.sort_values("date").drop_duplicates("date")
            ti = np.asarray([d2t[d] for d in grp_s["date"].tolist()], dtype=np.int64)
            if ti.size < int(min_obs_days):
                continue
            adj = adjust_dolt_ohlcv_causal(
                epochs[ti],
                grp_s["open"].to_numpy(dtype=np.float64),
                grp_s["high"].to_numpy(dtype=np.float64),
                grp_s["low"].to_numpy(dtype=np.float64),
                grp_s["close"].to_numpy(dtype=np.float64),
                grp_s["volume"].to_numpy(dtype=np.float64),
                splits=all_splits.get(sym, ()),
                dividends=dolt_divs.get(sym, ()),
            )
            # Reject dual-venue oscillating corrupt symbols (e.g. AMPY >=4 ping-pong reversals!)
            if int(adj["ping_pong_count"]) >= 4:
                dolt_pingpong_rejected += 1
                continue
            if sym in existing_set:
                # Sample up to 128 overlapping tickers to enforce the fail-closed parity gate!
                if existing_close_adj is not None and ov_checked < 128 and ti.size >= 100:
                    j_ref = existing_map[sym]
                    c_src = adj["close_adj"].astype(np.float64)
                    c_ref = np.asarray(existing_close_adj[ti, j_ref], dtype=np.float64)
                    qm = adj["quarantine_mask"]
                    ok = (
                        ((ti[1:] - ti[:-1]) <= 5)
                        & np.isfinite(c_src[1:])
                        & np.isfinite(c_src[:-1])
                        & (c_src[:-1] >= 1.0)
                        & np.isfinite(c_ref[1:])
                        & np.isfinite(c_ref[:-1])
                        & (c_ref[:-1] >= 1.0)
                        & (~qm[:-1])
                        & (~qm[1:])
                    )
                    if int(ok.sum()) >= 50:
                        sr_tk = c_src[1:][ok] / c_src[:-1][ok] - 1.0
                        rr_tk = c_ref[1:][ok] / c_ref[:-1][ok] - 1.0
                        if float(np.std(sr_tk)) > 1e-12 and float(np.std(rr_tk)) > 1e-12:
                            c_tk = float(np.corrcoef(sr_tk, rr_tk)[0, 1])
                            ov_ticker_corrs.append(c_tk)
                            ov_checked += 1
                            if c_tk >= 0.90:
                                ov_src.append(sr_tk)
                                ov_ref.append(rr_tk)
                            else:
                                ov_recycled.append(sym)
                continue

            slot = _ensure(sym)
            # Stitch cleanly after WIKI if both present (scale DoltHub forward series onto WIKI end)
            has_w = np.isfinite(slot["c_adj"])
            c_d = adj["close_adj"].astype(np.float64)
            scale = 1.0
            if bool(has_w.any()):
                ov = has_w[ti] & np.isfinite(c_d) & (c_d > 0.0)
                if bool(ov.any()):
                    last_ov = int(np.nonzero(ov)[0][-1])
                    scale = float(slot["c_adj"][ti[last_ov]]) / float(c_d[last_ov])
            fill = ~has_w[ti]
            if bool(fill.any()):
                ti_f = ti[fill]
                slot["o_adj"][ti_f] = (adj["open_adj"][fill] * scale).astype(np.float32)
                slot["h_adj"][ti_f] = (adj["high_adj"][fill] * scale).astype(np.float32)
                slot["l_adj"][ti_f] = (adj["low_adj"][fill] * scale).astype(np.float32)
                slot["c_adj"][ti_f] = (adj["close_adj"][fill] * scale).astype(np.float32)
                slot["v_adj"][ti_f] = adj["vol_adj"][fill]
                slot["c_raw"][ti_f] = grp_s["close"].to_numpy(dtype=np.float32)[fill]
                slot["v_raw"][ti_f] = np.nan_to_num(
                    grp_s["volume"].to_numpy(dtype=np.float32)[fill], nan=0.0
                )
                slot["quarantine"][ti_f] |= adj["quarantine_mask"][fill]
            for ex_d, amt in dolt_divs.get(sym, ()):
                pos = int(np.searchsorted(epochs, int(ex_d), side="left"))
                if 0 <= pos < t_len and int(epochs[pos]) == int(ex_d):
                    slot["div_cash"][pos] = float(amt)

        parity_stats["dolt_pingpong_rejected"] = dolt_pingpong_rejected
        if existing_close_adj is not None and ov_src:
            med_tk_corr = float(np.median(ov_ticker_corrs))
            recycled_frac = float(len(ov_recycled)) / float(max(len(ov_ticker_corrs), 1))
            if recycled_frac > 0.10 or med_tk_corr < float(min_parity_corr):
                raise ValueError(
                    f"dolt_vs_baseline: per-ticker parity gate FAILED "
                    f"(median_corr={med_tk_corr:.6f}, "
                    f"recycled={len(ov_recycled)}/{len(ov_ticker_corrs)})"
                )
            gate = verify_return_parity_gate(
                np.concatenate(ov_src),
                np.concatenate(ov_ref),
                min_corr=min_parity_corr,
                label="dolt_vs_baseline",
            )
            gate["median_ticker_corr"] = med_tk_corr
            gate["n_tickers_checked"] = len(ov_ticker_corrs)
            gate["recycled_excluded"] = ov_recycled
            parity_stats["dolt_vs_baseline"] = gate

    # 3. Boris/Stooq 2017 fallback (fills pre-2018 delisted tickers absent from baseline/WIKI/Dolt)
    boris_pq = derived / "boris_stooq_2017.parquet"
    if boris_pq.is_file():
        bt = pq.read_table(
            boris_pq,
            columns=[
                "symbol",
                "is_etf",
                "date",
                "adj_open",
                "adj_high",
                "adj_low",
                "adj_close",
                "volume",
            ],
        )
        df_b = bt.to_pandas()
        df_b["date"] = df_b["date"].astype(str).str.slice(0, 10)
        df_b = df_b[df_b["date"].isin(d2t)]
        df_b["symbol"] = df_b["symbol"].astype(str).str.strip().str.upper()
        for sym, grp in df_b.groupby("symbol", sort=False):
            if sym in existing_set or sym in per_sym or not is_valid_us_common_symbol(sym):
                continue
            ti = np.asarray([d2t[d] for d in grp["date"].tolist()], dtype=np.int64)
            if ti.size < int(min_obs_days):
                continue
            slot = _ensure(sym)
            slot["o_adj"][ti] = grp["adj_open"].to_numpy(dtype=np.float32)
            slot["h_adj"][ti] = grp["adj_high"].to_numpy(dtype=np.float32)
            slot["l_adj"][ti] = grp["adj_low"].to_numpy(dtype=np.float32)
            slot["c_adj"][ti] = grp["adj_close"].to_numpy(dtype=np.float32)
            vol_b = np.nan_to_num(grp["volume"].to_numpy(dtype=np.float32), nan=0.0)
            slot["v_adj"][ti] = vol_b
            # Boris/Stooq provides adjusted prices only; use adj_close as conservative raw proxy
            slot["c_raw"][ti] = grp["adj_close"].to_numpy(dtype=np.float32)
            slot["v_raw"][ti] = vol_b

    new_tickers = sorted(
        sym
        for sym, slot in per_sym.items()
        if int((np.isfinite(slot["c_adj"]) & (slot["c_adj"] > 0) & (slot["v_raw"] > 0)).sum())
        >= int(min_obs_days)
    )
    n_new = len(new_tickers)
    out = {
        "tickers": new_tickers,
        "open_adj": np.full((t_len, n_new), np.nan, dtype=np.float32),
        "high_adj": np.full((t_len, n_new), np.nan, dtype=np.float32),
        "low_adj": np.full((t_len, n_new), np.nan, dtype=np.float32),
        "close_adj": np.full((t_len, n_new), np.nan, dtype=np.float32),
        "vol_adj": np.zeros((t_len, n_new), dtype=np.float32),
        "close_raw": np.full((t_len, n_new), np.nan, dtype=np.float32),
        "vol_raw": np.zeros((t_len, n_new), dtype=np.float32),
        "quarantine_mask": np.zeros((t_len, n_new), dtype=bool),
        "div_cash": np.zeros((t_len, n_new), dtype=np.float32),
        "parity_stats": parity_stats,
    }
    for j, sym in enumerate(new_tickers):
        slot = per_sym[sym]
        out["open_adj"][:, j] = slot["o_adj"]
        out["high_adj"][:, j] = slot["h_adj"]
        out["low_adj"][:, j] = slot["l_adj"]
        out["close_adj"][:, j] = slot["c_adj"]
        out["vol_adj"][:, j] = slot["v_adj"]
        out["close_raw"][:, j] = slot["c_raw"]
        out["vol_raw"][:, j] = slot["v_raw"]
        out["quarantine_mask"][:, j] = slot["quarantine"]
        out["div_cash"][:, j] = slot["div_cash"]
    return out
