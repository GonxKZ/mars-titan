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
import gc
import gzip
import math
import re
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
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
    "build_baostock_preclose_causal_factor",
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
    max_div_to_prev_close: float = 0.95,
) -> dict[str, np.ndarray]:
    """Strictly causal CRSP-style forward-cumulative split/dividend adjustment + quarantine.

    Key mathematical invariants (V15 Tier A exact corporate-action closure):
      - Forward cumulative factors `F_split(t) = prod_{s <= t} k_s` and
        `F_div(t) = prod_{s <= t} (1 + d_s / P_s)` (reinvested at ex-date price `P_s`,
        NEVER `P_{s-1}`!) depend **ONLY** on corporate actions and prices observed at or
        before `t` -> exact `0.0` future-mutation diff, AND yield exact holding-period
        wealth conservation `close_adj[t] / close_adj[t-1] == k_t * (P_t + d_t) / P_{t-1}`
        (0.00e+00 error on `100 -> 90 + 10`, fixing the legacy V14 `-1%` dividend bug!).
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

            # Exact causal ex-date dividend reinvestment factor (V15 Tier A P0-1 fix):
            #   F_div(t) = F_div(t-1) * (1 + d_t / P_t)
            # so close_adj[t] / close_adj[t-1] == k_t * (P_t + d_t) / P_{t-1} exactly
            # (fixes legacy 1 + d_t / P_{t-1} -1% error on 100 -> 90 + 10!).
            div_amt = div_by_idx.get(t, 0.0)
            if div_amt > 0.0:
                eff_prev = last_valid_c / step_ratio
                max_div_amt = float(max_div_to_prev_close) * eff_prev
                if eff_prev > 0.0 and c_t > 0.0 and div_amt < max_div_amt:
                    f_dv *= 1.0 + (div_amt / c_t)
                elif eff_prev > 0.0 and last_valid_idx >= 0:
                    # Quarantine corrupt dividend exceeding max_div_to_prev_close * eff_prev
                    quarantine_prev[last_valid_idx] = True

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


def _compute_causal_residual_targets_torch(
    c: np.ndarray,
    tr_m: np.ndarray,
    q_m: np.ndarray | None,
    dl_m: np.ndarray | None,
    dl_r: np.ndarray | None,
    market_open_close_ret: np.ndarray | None,
    *,
    history: int,
    minimum: int,
    max_abs_r: float,
    dev: Any,
) -> dict[str, np.ndarray]:
    """Device-agnostic Torch implementation (CUDA & CPU parity) of causal residual OLS targets."""
    import torch

    t_len, n_a = c.shape
    with torch.no_grad():
        c_t = torch.from_numpy(np.ascontiguousarray(c)).to(dev)
        nan_t = torch.tensor(float("nan"), dtype=torch.float64, device=dev)
        c_prev_t = torch.full_like(c_t, float("nan"))
        if t_len > 1:
            c_prev_t[1:] = c_t[:-1]
        ok_raw_t = (
            torch.isfinite(c_prev_t) & torch.isfinite(c_t) & (c_prev_t > 0.0) & (c_t > 0.0)
        )
        r_raw_t = torch.where(
            ok_raw_t, (c_t / torch.where(ok_raw_t, c_prev_t, 1.0)) - 1.0, nan_t
        )
        tr_t = torch.from_numpy(np.ascontiguousarray(tr_m)).to(dev)
        entry_tr_t = torch.zeros_like(tr_t)
        if t_len > 1:
            entry_tr_t[1:] = tr_t[:-1]
        if dl_m is not None:
            assert dl_r is not None
            dl_mt = torch.from_numpy(np.ascontiguousarray(dl_m)).to(dev)
            dl_rt = torch.from_numpy(np.ascontiguousarray(dl_r)).to(dev)
            dl_fin = dl_mt & torch.isfinite(dl_rt) & (dl_rt >= -1.0)
            # 6A-P0-2: Flagged delisting with missing/invalid DLRET MUST invalidate interval!
            dl_corrupt = dl_mt & (~dl_fin)
            both_tr_dl = ok_raw_t & entry_tr_t & tr_t & dl_fin
            only_dl = entry_tr_t & (~tr_t) & dl_fin
            r_raw_t = torch.where(
                dl_corrupt,
                nan_t,
                torch.where(
                    both_tr_dl,
                    (1.0 + r_raw_t) * (1.0 + dl_rt) - 1.0,
                    torch.where(only_dl, dl_rt, r_raw_t),
                ),
            )
            ok_raw_t = ((ok_raw_t & entry_tr_t & tr_t) | only_dl) & (~dl_corrupt)
            del dl_mt, dl_rt, dl_fin, dl_corrupt, both_tr_dl, only_dl
        else:
            ok_raw_t = ok_raw_t & entry_tr_t & tr_t
        del tr_t, entry_tr_t
        ok_raw_t = ok_raw_t & torch.isfinite(r_raw_t)
        if max_abs_r > 0.0:
            ok_cc_t = ok_raw_t & (torch.abs(r_raw_t) <= max_abs_r)
        else:
            ok_cc_t = ok_raw_t
        # 5A-P0-5: Exclude quarantined intervals BEFORE factor & rolling OLS accumulation!
        if q_m is not None and t_len > 1:
            q_ret_np = np.zeros_like(q_m)
            q_ret_np[1:] = q_m[:-1]
            q_ret_t = torch.from_numpy(np.ascontiguousarray(q_ret_np)).to(dev)
            ok_cc_t = ok_cc_t & (~q_ret_t)
            del q_ret_t
        r_cc_t = torch.where(ok_cc_t, r_raw_t, nan_t)
        del c_t, c_prev_t, ok_raw_t, r_raw_t

        if market_open_close_ret is None:
            cnt_m_t = ok_cc_t.sum(dim=1)
            sum_m_t = torch.where(ok_cc_t, r_cc_t.clamp(-0.5, 0.5), 0.0).sum(dim=1)
            f_cc_t = torch.where(
                cnt_m_t > 0, sum_m_t / cnt_m_t.clamp(min=1).to(torch.float64), nan_t
            )
        else:
            f_cc_t = torch.from_numpy(
                np.ascontiguousarray(
                    np.asarray(market_open_close_ret, dtype=np.float64).reshape(t_len)
                )
            ).to(dev)

        valid_t = ok_cc_t & torch.isfinite(f_cc_t).unsqueeze(1)
        y_cl_t = torch.where(valid_t, r_cc_t, 0.0)
        x_cl_t = torch.where(valid_t, f_cc_t.unsqueeze(1), 0.0)
        v_f_t = valid_t.to(torch.float64)

        def _win_sum_t(arr: torch.Tensor) -> torch.Tensor:
            cs = torch.cumsum(arr, dim=0)
            if t_len > history:
                out = cs.clone()
                out[history:] = cs[history:] - cs[:-history]
                return out
            return cs

        cnt_t = _win_sum_t(v_f_t)
        sx_t = _win_sum_t(x_cl_t)
        sy_t = _win_sum_t(y_cl_t)
        sxx_t = _win_sum_t(x_cl_t * x_cl_t)
        sxy_t = _win_sum_t(x_cl_t * y_cl_t)
        del x_cl_t, y_cl_t, v_f_t, ok_cc_t

        cnt_safe_t = cnt_t.clamp(min=1.0)
        mx_t = sx_t / cnt_safe_t
        my_t = sy_t / cnt_safe_t
        var_x_sum_t = (sxx_t - cnt_t * mx_t * mx_t).clamp(min=0.0)
        var_x_t = var_x_sum_t / cnt_safe_t
        cov_xy_sum_t = sxy_t - cnt_t * mx_t * my_t
        del sx_t, sy_t, sxx_t, sxy_t

        eps_var = float(np.finfo(np.float64).eps)
        fit_ok_t = (cnt_t >= float(minimum)) & (var_x_t > eps_var)
        beta_t = torch.where(
            fit_ok_t, cov_xy_sum_t / torch.where(fit_ok_t, var_x_sum_t, 1.0), nan_t
        )
        alpha_t = torch.where(fit_ok_t, my_t - beta_t * mx_t, nan_t)

        target_t = torch.full((t_len, n_a), float("nan"), dtype=torch.float32, device=dev)
        if t_len > 1:
            next_ok_t = fit_ok_t[:-1] & valid_t[1:]
            # P0-1 FIX: tradable beta-hedged return ONLY (NO `-alpha_t` subtraction!)
            raw_res_t = r_cc_t[1:] - beta_t[:-1] * f_cc_t[1:].unsqueeze(1)
            if q_m is not None:
                q_t = torch.from_numpy(np.ascontiguousarray(q_m[:-1])).to(dev)
                next_ok_t = next_ok_t & (~q_t)
                del q_t
            target_t[:-1] = torch.where(next_ok_t, raw_res_t, nan_t).to(torch.float32)

        r_cc_f32 = r_cc_t.to(torch.float32).cpu().numpy()
        f_cc_f32 = f_cc_t.to(torch.float32).cpu().numpy()
        res = {
            "target_y": target_t.cpu().numpy(),
            "alpha": alpha_t.to(torch.float32).cpu().numpy(),
            "beta": beta_t.to(torch.float32).cpu().numpy(),
            "r_cc": r_cc_f32,
            "r_oc": r_cc_f32,
            "market_cc_ret": f_cc_f32,
            "market_oc_ret": f_cc_f32,
        }
        del target_t, alpha_t, beta_t, r_cc_t, f_cc_t, valid_t, fit_ok_t
        return res


def compute_causal_residual_targets_v14(
    open_adj: np.ndarray | None,
    close_adj: np.ndarray,
    market_open_close_ret: np.ndarray | None = None,
    *,
    history: int = 252,
    minimum: int = 126,
    quarantine_mask: np.ndarray | None = None,
    traded_mask: np.ndarray | None = None,
    volume: np.ndarray | None = None,
    dlret_valid_mask: np.ndarray | None = None,
    dlret_returns: np.ndarray | None = None,
    max_raw_abs_ret: float = 2.0,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Vectorized strictly causal beta-hedged close-to-close return target (zero `-alpha_t`).

    V14/V15 unified tradable convention across US/CN/CRYPTO (`close_to_close` incremental turnover):
      - `r_cc[t, j] = close_adj[t, j] / close_adj[t-1, j] - 1.0` (`r_cc[0, :] = NaN`),
        quarantining corrupt prints `|r_cc| > max_raw_abs_ret` (`2.0` equities / `3.0` crypto)
        from both the rolling OLS fit and the emitted target.
      - V15 fail-closed stale-close anti-fabrication guard (Witness #2 `218 -> 0`, P0-3):
        - When `traded_mask` is supplied, every return `t-1 -> t` requires `traded_mask[t-1]`
          AND (`traded_mask[t]` OR finite evidenced `dlret_returns[t]` with `dlret_valid_mask[t]`).
        - When `traded_mask` is omitted (e.g. legacy callers), infers causal tradability from
          `volume > 0` (when provided) and/or rejects carried-forward stale closes
          (`O_t <= 0 / NaN` or `O_t == C_t == C_{t-1}` when `open_adj` is given, or exact
          repeated `C_t == C_{t-1}` when `open_adj` is None), excluding them from `f_cc`,
          rolling OLS `beta_t`, AND `target_y`.
        - `dlret_valid_mask` ALWAYS requires finite, evidenced `dlret_returns >= -1.0`;
          never retains stale price return when `dlret_returns` is missing or NaN!
      - At decision day `t`, fits centered rolling OLS of `r_cc[s, j]` on `f_cc[s]` over
        `s in [t-history+1 .. t]` where both are finite (`>= minimum` pairs, `var(f_cc) > eps`)
        to obtain unbiased slope `beta_t` (`alpha_t` is returned strictly as a diagnostic and is
        NEVER subtracted from `target_y` so zero `-alpha_t` phantom-alpha drift is injected!).
      - Tradable target is `target_y[t, j] = r_cc[t+1, j] - beta_t * f_cc[t+1]` when `t+1 < T`
        and finite. Strictly causal: `beta_t` uses ONLY `<= t`; final session `t = T - 1` is `NaN`.
    """
    c = np.asarray(close_adj, dtype=np.float64)
    if c.ndim != 2:
        raise ValueError(f"Expected 2-D close_adj; got {c.shape}")
    if open_adj is not None:
        o_arr = np.asarray(open_adj, dtype=np.float64)
        if o_arr.shape != c.shape:
            raise ValueError(f"Expected 2-D matching shapes; got {o_arr.shape} and {c.shape}")
    else:
        o_arr = None
    t_len, n_a = c.shape
    if not 2 <= int(minimum) <= int(history):
        raise ValueError("Require 2 <= minimum <= history")
    max_abs_r = float(max_raw_abs_ret)
    if quarantine_mask is not None:
        q_m = np.asarray(quarantine_mask, dtype=bool)
        if q_m.shape != (t_len, n_a):
            raise ValueError(f"quarantine_mask shape {q_m.shape} != {(t_len, n_a)}")
    else:
        q_m = None
    if traded_mask is not None:
        tr_m = np.asarray(traded_mask, dtype=bool)
        if tr_m.shape != (t_len, n_a):
            raise ValueError(f"traded_mask shape {tr_m.shape} != {(t_len, n_a)}")
    else:
        # P0-3 fail-closed causal tradability inference when caller omits `traded_mask`:
        # - When `volume` is supplied, positive finite volume proves genuine trading (so genuine
        #   positive-volume flat bars are PRESERVED while zero-volume carried closes are rejected!).
        # - When BOTH `traded_mask` and `volume` are omitted, reject unchanged carried closes
        #   (`c[t] == c[t-1]`, even if open differs from close!) fail-closed.
        tr_m = np.isfinite(c) & (c > 0.0)
        if volume is not None:
            v_arr = np.asarray(volume, dtype=np.float64)
            if v_arr.shape != (t_len, n_a):
                raise ValueError(f"volume shape {v_arr.shape} != {(t_len, n_a)}")
            tr_m &= np.isfinite(v_arr) & (v_arr > 0.0)
            if o_arr is not None:
                tr_m &= np.isfinite(o_arr) & (o_arr > 0.0)
        else:
            if o_arr is not None:
                tr_m &= np.isfinite(o_arr) & (o_arr > 0.0)
            if t_len > 1:
                tr_m[1:] &= ~(c[1:] == c[:-1])
    if dlret_valid_mask is not None:
        dl_m = np.asarray(dlret_valid_mask, dtype=bool)
        if dl_m.shape != (t_len, n_a):
            raise ValueError(f"dlret_valid_mask shape {dl_m.shape} != {(t_len, n_a)}")
        if dlret_returns is None:
            raise ValueError(
                "dlret_valid_mask requires finite evidenced dlret_returns "
                "(cannot retain stale close without observed DLRET!)"
            )
    else:
        dl_m = None
    if dlret_returns is not None:
        dl_r = np.asarray(dlret_returns, dtype=np.float64)
        if dl_r.shape != (t_len, n_a):
            raise ValueError(f"dlret_returns shape {dl_r.shape} != {(t_len, n_a)}")
    else:
        dl_r = None

    use_gpu = str(device).strip().lower() != "cpu"
    if use_gpu:
        import torch

        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            return _compute_causal_residual_targets_torch(
                c,
                tr_m,
                q_m,
                dl_m,
                dl_r,
                market_open_close_ret,
                history=history,
                minimum=minimum,
                max_abs_r=max_abs_r,
                dev=dev,
            )

    c_prev = np.full_like(c, np.nan)
    if t_len > 1:
        c_prev[1:] = c[:-1]
    ok_raw = np.isfinite(c_prev) & np.isfinite(c) & (c_prev > 0.0) & (c > 0.0)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r_raw = np.where(ok_raw, (c / np.where(ok_raw, c_prev, 1.0)) - 1.0, np.nan)
    entry_tr = np.zeros_like(tr_m)
    if t_len > 1:
        entry_tr[1:] = tr_m[:-1]
    if dl_m is not None:
        assert dl_r is not None
        dl_fin = dl_m & np.isfinite(dl_r) & (dl_r >= -1.0)
        # 6A-P0-2: Flagged delisting with missing/invalid DLRET MUST invalidate interval!
        dl_corrupt = dl_m & (~dl_fin)
        both_tr_dl = ok_raw & entry_tr & tr_m & dl_fin
        only_dl = entry_tr & (~tr_m) & dl_fin
        r_raw = np.where(
            dl_corrupt,
            np.nan,
            np.where(
                both_tr_dl,
                (1.0 + r_raw) * (1.0 + dl_r) - 1.0,
                np.where(only_dl, dl_r, r_raw),
            ),
        )
        ok_raw = ((ok_raw & entry_tr & tr_m) | only_dl) & (~dl_corrupt)
    else:
        ok_raw = ok_raw & entry_tr & tr_m
    ok_raw = ok_raw & np.isfinite(r_raw)
    if max_abs_r > 0.0:
        ok_cc = ok_raw & (np.abs(r_raw) <= max_abs_r)
    else:
        ok_cc = ok_raw
    # 5A-P0-5: Exclude quarantined intervals (q_m[t] covers return t -> t+1 stored at index t+1)
    # BEFORE rolling OLS sample accumulation & min_obs counting so quarantined clock transitions
    # or glitch bars NEVER train rolling hedge beta!
    if q_m is not None and t_len > 1:
        q_ret = np.zeros_like(q_m)
        q_ret[1:] = q_m[:-1]
        ok_cc = ok_cc & (~q_ret)
    r_cc = np.where(ok_cc, r_raw, np.nan)

    if market_open_close_ret is None:
        # Causal cross-sectional equal-weighted market close-to-close factor at each day t
        cnt_m = ok_cc.sum(axis=1)
        sum_m = np.where(ok_cc, np.clip(r_cc, -0.5, 0.5), 0.0).sum(axis=1)
        f_cc = np.where(cnt_m > 0, sum_m / np.maximum(cnt_m, 1), np.nan)
    else:
        f_cc = np.asarray(market_open_close_ret, dtype=np.float64).reshape(t_len)

    f_fin = np.isfinite(f_cc)
    valid = ok_cc & f_fin[:, None]
    y_clean = np.where(valid, r_cc, 0.0)
    x_clean = np.where(valid, f_cc[:, None], 0.0)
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
        # P0-1 FIX: tradable beta-hedged return ONLY (NO `-alpha_t` subtraction!)
        raw_res = r_cc[1:] - beta[:-1] * f_cc[1:, None]
        if q_m is not None:
            next_ok = next_ok & (~q_m[:-1])
        target_y[:-1] = np.where(next_ok, raw_res, np.nan).astype(np.float32)

    r_cc_f32 = r_cc.astype(np.float32)
    f_cc_f32 = f_cc.astype(np.float32)
    return {
        "target_y": target_y,
        "alpha": alpha.astype(np.float32),
        "beta": beta.astype(np.float32),
        "r_cc": r_cc_f32,
        "r_oc": r_cc_f32,
        "market_cc_ret": f_cc_f32,
        "market_oc_ret": f_cc_f32,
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

    with np.errstate(over="ignore", invalid="ignore"):
        dvol_prod_ok = np.isfinite(p_raw * v_raw)
    traded = (
        np.isfinite(p_raw)
        & (p_raw > 0.0)
        & np.isfinite(v_raw)
        & (v_raw > 0.0)
        & np.isfinite(c_adj)
        & (c_adj > 0.0)
        & dvol_prod_ok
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

    stale_close_mask = ((~traded) & np.isfinite(c_adj) & (c_adj > 0.0)).astype(bool)

    return {
        "traded_mask": traded,
        "price_raw": p_clean,
        "vol_raw": v_clean,
        "dollar_vol_raw": dvol,
        "adv_usd_true": adv_med,
        "is_investable_liq": is_investable,
        "is_microcap_spike_flag": is_microcap_spike,
        "stale_close_mask": stale_close_mask,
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
    start_date: str = "2000-01-01",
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


def build_baostock_preclose_causal_factor(
    close_raw: np.ndarray,
    preclose_raw: np.ndarray,
    pct_chg_raw: np.ndarray | None = None,
    *,
    min_rel_diff: float = 1e-5,
    min_ratio: float = 0.05,
    max_ratio: float = 20.0,
    max_pct_discrepancy: float = 0.02,
    large_ratio_tol: float = 0.25,
    min_large_event_day_ratio: float = 0.40,
    max_large_event_day_ratio: float = 2.50,
) -> np.ndarray:
    """Compute strictly causal SSE/SZSE forward-cumulative factor from exchange `preclose`.

    For each asset `j`, across its traded sessions `tr = {t : close_raw[t, j] > 0}`:
        `ratio[k] = close_raw[tr[k - 1], j] / preclose_raw[tr[k], j]`
        `F_causal[t, j] = prod_{tr[k] <= t} step_mult[k]`
    where `step_mult[k] = ratio[k]` ONLY when `|ratio[k] - 1| > min_rel_diff`,
    `min_ratio <= ratio[k] <= max_ratio`, (for large shifts `|ratio[k] - 1| > large_ratio_tol`,
    the same-day ratio `close_raw[tr[k]] / preclose_raw[tr[k]]` lies in
    `[min_large_event_day_ratio, max_large_event_day_ratio]`, rejecting `preclose`-only 10x
    decimal glitches such as `600601.SS 1991-12-09/16` while keeping every genuine split/ex-div),
    and (when `pct_chg_raw` is finite)
    `|(close_raw / preclose_raw - 1) - pct_chg_raw / 100| <= max_pct_discrepancy`.

    Immune to upstream BaoStock `adjust_factor` rebase drops (e.g. `000001.SZ 2020-12-31`
    `-16.21%` where `preclose == prev_close`), naturally bridges multi-day suspensions via
    `prev_traded`, and uses ONLY observations `<= t` (0.0 future leakage).
    """
    c_arr = np.asarray(close_raw, dtype=np.float64)
    p_arr = np.asarray(preclose_raw, dtype=np.float64)
    if c_arr.shape != p_arr.shape:
        raise ValueError(f"close_raw shape {c_arr.shape} != preclose_raw shape {p_arr.shape}")
    pct_arr = None if pct_chg_raw is None else np.asarray(pct_chg_raw, dtype=np.float64)
    if pct_arr is not None and pct_arr.shape != c_arr.shape:
        raise ValueError(f"pct_chg_raw shape {pct_arr.shape} != close_raw shape {c_arr.shape}")

    squeeze_1d = c_arr.ndim == 1
    if squeeze_1d:
        c_2d = c_arr[:, None]
        p_2d = p_arr[:, None]
        pct_2d = None if pct_arr is None else pct_arr[:, None]
    elif c_arr.ndim == 2:
        c_2d, p_2d, pct_2d = c_arr, p_arr, pct_arr
    else:
        raise ValueError(f"expected 1D or 2D close_raw, got shape {c_arr.shape}")

    t_len, n_a = c_2d.shape
    adj_fac = np.ones((t_len, n_a), dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return adj_fac[:, 0] if squeeze_1d else adj_fac

    t_grid = np.arange(t_len, dtype=np.int64)
    for j in range(n_a):
        c_col = c_2d[:, j]
        tr = np.flatnonzero(np.isfinite(c_col) & (c_col > 0.0))
        if tr.size <= 1:
            continue
        c_tr = c_col[tr]
        pc_tr = p_2d[tr, j]
        prev_c = c_tr[:-1]
        pc_cur = pc_tr[1:]
        c_cur = c_tr[1:]
        ok_pc = np.isfinite(pc_cur) & (pc_cur > 0.0)
        safe_pc = np.where(ok_pc, pc_cur, 1.0)
        ratio = np.where(ok_pc, prev_c / safe_pc, 1.0)
        day_ratio = np.where(ok_pc, c_cur / safe_pc, 1.0)
        plausible_large = (np.abs(ratio - 1.0) <= float(large_ratio_tol)) | (
            (day_ratio >= float(min_large_event_day_ratio))
            & (day_ratio <= float(max_large_event_day_ratio))
        )
        apply_step = (
            ok_pc
            & (np.abs(ratio - 1.0) > float(min_rel_diff))
            & (ratio >= float(min_ratio))
            & (ratio <= float(max_ratio))
            & plausible_large
        )
        if pct_2d is not None:
            pct_cur = pct_2d[tr[1:], j]
            pct_ok = np.isfinite(pct_cur)
            disc = np.abs((day_ratio - 1.0) - pct_cur / 100.0)
            apply_step &= (~pct_ok) | (disc <= float(max_pct_discrepancy))
        if not bool(apply_step.any()):
            continue
        step_m = np.ones(tr.size, dtype=np.float64)
        step_m[1:] = np.where(apply_step, ratio, 1.0)
        fac_tr = np.cumprod(step_m)
        pos = np.searchsorted(tr, t_grid, side="right") - 1
        adj_fac[:, j] = np.where(pos >= 0, fac_tr[np.maximum(pos, 0)], 1.0)

    return adj_fac[:, 0] if squeeze_1d else adj_fac


def load_baostock_cn_panel(
    baostock_root: Path | str,
    *,
    session_dates: Sequence[str],
    tickers: Sequence[str] | None = None,
    min_obs_days: int = 20,
    max_workers: int = 12,
) -> dict[str, Any]:
    """Load survivorship-free CN A-shares from BaoStock `daily_k` (`< 2024`).

    Uses a single-pass parallel `pyarrow.csv` + `ThreadPoolExecutor` reader (with per-file
    `csv.DictReader` fallback for malformed rows) for 12x-15x faster CN materialization while
    maintaining exact bit-for-bit parity with sequential parsing.

    Computes strictly causal forward-cumulative adjusted OHLCV directly from official SSE/SZSE
    `preclose` (`F_causal[t] = prod_{s <= t} close_raw[prev_traded] / preclose[s]`), avoiding
    upstream BaoStock `adjust_factor` rebase corruption. Falls back to `adjust_factor/*.csv`
    ONLY for tickers lacking any valid `preclose` column (e.g. minimal fixtures).

    Returns raw OHLCV, exact `amount` RMB turnover, strictly causal adjusted OHLCV, and daily
    PIT BaoStock valuation fields `[peTTM, pbMRQ, psTTM, pcfNcfTTM, turn, isST]`.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv

    root = refuse_sealed_path(baostock_root)
    dk_root = root / "raw" / "daily_k"
    af_root = root / "raw" / "adjust_factor"
    dates = [str(d)[:10] for d in session_dates if str(d)[:10] < PRE_2024_DATE_LIMIT]
    epochs = np.asarray([_iso_to_epoch(d) for d in dates], dtype=np.int64)
    assert_pre2024_days(epochs, "baostock cn panel")
    d2t = {d: i for i, d in enumerate(dates)}
    n_workers = max(1, int(max_workers))

    # Load stock_basic_sealed to restrict to equities (type == 1) when auto-discovering universe
    equity_codes: set[str] | None = None
    sb_path = root / "raw" / "stock_basic_sealed.csv"
    if sb_path.is_file():
        equity_codes = set()
        with sb_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("type", "")).strip() == "1":
                    equity_codes.add(normalize_cn_ticker(str(row.get("code", ""))))

    # Collect daily_k files matching requested session_dates
    date_files: list[tuple[int, Path]] = []
    for d, ti in d2t.items():
        yr = d[:4]
        for cand in (dk_root / yr / f"{d}.csv.gz", dk_root / yr / f"{d}.csv"):
            if cand.is_file():
                date_files.append((ti, cand))
                break

    fixed_tickers = tickers is not None
    sym_to_id: dict[str, int] = {}
    raw_to_sid: dict[str, int] = {}
    id_to_sym: list[str] = []
    sym_lock = threading.Lock()
    if fixed_tickers:
        out_tickers = [normalize_cn_ticker(str(t)) for t in tickers]
        for j, tk in enumerate(out_tickers):
            sym_to_id[tk] = j
            raw_to_sid[tk] = j
            id_to_sym.append(tk)

    def _intern_sym(tk: str) -> int:
        sid = sym_to_id.get(tk)
        if sid is not None:
            return sid
        with sym_lock:
            sid = sym_to_id.get(tk)
            if sid is None:
                sid = len(id_to_sym)
                sym_to_id[tk] = sid
                id_to_sym.append(tk)
            return sid

    def _resolve_raw_code(raw_c: str | None) -> int:
        if raw_c is None:
            return -1
        sid = raw_to_sid.get(raw_c)
        if sid is not None:
            return sid
        tk = normalize_cn_ticker(raw_c)
        if fixed_tickers:
            sid = sym_to_id.get(tk, -1)
        elif equity_codes is not None and tk not in equity_codes:
            sid = -1
        else:
            sid = _intern_sym(tk)
        with sym_lock:
            raw_to_sid[raw_c] = sid
        return sid

    pit_cols = ("peTTM", "pbMRQ", "psTTM", "pcfNcfTTM", "turn", "isST")
    pa_ro = pacsv.ReadOptions(use_threads=False)
    pa_conv = pacsv.ConvertOptions(
        column_types={
            "code": pa.string(),
            "tradestatus": pa.string(),
            "open": pa.float64(),
            "high": pa.float64(),
            "low": pa.float64(),
            "close": pa.float64(),
            "preclose": pa.float64(),
            "pctChg": pa.float64(),
            "volume": pa.float64(),
            "amount": pa.float64(),
            "peTTM": pa.float64(),
            "pbMRQ": pa.float64(),
            "psTTM": pa.float64(),
            "pcfNcfTTM": pa.float64(),
            "turn": pa.float64(),
            "isST": pa.float64(),
        },
        null_values=["", "NA", "NaN", "nan", "null", "None", "--", "N/A"],
        strings_can_be_null=True,
    )

    def _f(val: str | None) -> float:
        if not val:
            return math.nan
        try:
            x = float(val)
            return x if math.isfinite(x) else math.nan
        except ValueError:
            return math.nan

    def _parse_daily_fallback(ti: int, fp: Path) -> tuple[Any, ...] | None:
        c_ids: list[int] = []
        v_ids: list[int] = []
        o_l: list[float] = []
        h_l: list[float] = []
        l_l: list[float] = []
        c_l: list[float] = []
        pre_l: list[float] = []
        pct_l: list[float] = []
        v_l: list[float] = []
        a_l: list[float] = []
        p_l: list[tuple[float, float, float, float, float, float]] = []
        opener = gzip.open if fp.suffix == ".gz" else open
        with opener(fp, "rt", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("tradestatus", "1")).strip() != "1":
                    continue
                tk = normalize_cn_ticker(str(row.get("code", "")))
                if fixed_tickers:
                    sid = sym_to_id.get(tk)
                    if sid is None:
                        continue
                else:
                    if equity_codes is not None and tk not in equity_codes:
                        continue
                    sid = _intern_sym(tk)
                    c_ids.append(sid)
                o_v = _f(row.get("open"))
                h_v = _f(row.get("high"))
                l_v = _f(row.get("low"))
                c_v = _f(row.get("close"))
                pre_v = _f(row.get("preclose"))
                pct_v = _f(row.get("pctChg"))
                v_v = _f(row.get("volume"))
                a_v = _f(row.get("amount"))
                if not (math.isfinite(c_v) and c_v > 0.0 and math.isfinite(v_v) and v_v > 0.0):
                    continue
                v_ids.append(sid)
                o_l.append(o_v if (math.isfinite(o_v) and o_v > 0.0) else c_v)
                h_l.append(h_v if (math.isfinite(h_v) and h_v > 0.0) else c_v)
                l_l.append(l_v if (math.isfinite(l_v) and l_v > 0.0) else c_v)
                c_l.append(c_v)
                pre_l.append(pre_v if (math.isfinite(pre_v) and pre_v > 0.0) else math.nan)
                pct_l.append(pct_v if math.isfinite(pct_v) else math.nan)
                v_l.append(v_v)
                a_l.append(a_v if (math.isfinite(a_v) and a_v > 0.0) else (c_v * v_v))
                p_l.append(tuple(_f(row.get(k)) for k in pit_cols))
        if not c_ids and not v_ids:
            return None
        return (
            ti,
            np.asarray(c_ids, dtype=np.int32),
            np.asarray(v_ids, dtype=np.int32),
            np.asarray(o_l, dtype=np.float32),
            np.asarray(h_l, dtype=np.float32),
            np.asarray(l_l, dtype=np.float32),
            np.asarray(c_l, dtype=np.float32),
            np.asarray(pre_l, dtype=np.float32),
            np.asarray(pct_l, dtype=np.float32),
            np.asarray(v_l, dtype=np.float32),
            np.asarray(a_l, dtype=np.float32),
            np.asarray(p_l, dtype=np.float32).reshape(-1, 6)
            if p_l
            else np.empty((0, 6), dtype=np.float32),
        )

    def _parse_daily_file(item: tuple[int, Path]) -> tuple[Any, ...] | None:
        ti, fp = item
        try:
            tbl = pacsv.read_csv(fp, read_options=pa_ro, convert_options=pa_conv)
        except Exception:
            return _parse_daily_fallback(ti, fp)
        n_rows = int(tbl.num_rows)
        if n_rows == 0 or "code" not in tbl.column_names:
            return None

        names_set = set(tbl.column_names)
        if "tradestatus" in names_set:
            ts_eq = pc.equal(pc.utf8_trim_whitespace(tbl["tradestatus"]), "1")
            ts_mask = pc.fill_null(ts_eq, False).to_numpy(zero_copy_only=False)
            if not bool(ts_mask.any()):
                return None
            if not bool(ts_mask.all()):
                tbl = tbl.filter(ts_eq)
                n_rows = int(tbl.num_rows)
                if n_rows == 0:
                    return None

        codes_raw = tbl["code"].to_pylist()
        row_sids = np.fromiter(
            (_resolve_raw_code(c) for c in codes_raw),
            dtype=np.int32,
            count=n_rows,
        )
        sel_k = row_sids >= 0
        if not bool(sel_k.any()):
            return None
        all_sel = bool(sel_k.all())
        sel_sids = row_sids if all_sel else row_sids[sel_k]
        count_ids = sel_sids if not fixed_tickers else np.empty(0, dtype=np.int32)

        def _col_f64(col_name: str) -> np.ndarray:
            if col_name not in names_set:
                return np.full(sel_sids.size, np.nan, dtype=np.float64)
            arr = np.asarray(tbl[col_name].to_numpy(zero_copy_only=False), dtype=np.float64)
            return arr if all_sel else arr[sel_k]

        c_v = _col_f64("close")
        v_v = _col_f64("volume")
        good = np.isfinite(c_v) & (c_v > 0.0) & np.isfinite(v_v) & (v_v > 0.0)
        if not bool(good.any()):
            if count_ids.size == 0:
                return None
            empty_f = np.empty(0, dtype=np.float32)
            return (
                ti,
                count_ids,
                np.empty(0, dtype=np.int32),
                empty_f,
                empty_f,
                empty_f,
                empty_f,
                empty_f,
                empty_f,
                empty_f,
                empty_f,
                np.empty((0, 6), dtype=np.float32),
            )

        o_v = _col_f64("open")[good]
        h_v = _col_f64("high")[good]
        l_v = _col_f64("low")[good]
        c_g = c_v[good]
        pre_v = _col_f64("preclose")[good]
        pct_v = _col_f64("pctChg")[good]
        v_g = v_v[good]
        a_v = _col_f64("amount")[good]

        o_f = np.where(np.isfinite(o_v) & (o_v > 0.0), o_v, c_g).astype(np.float32)
        h_f = np.where(np.isfinite(h_v) & (h_v > 0.0), h_v, c_g).astype(np.float32)
        l_f = np.where(np.isfinite(l_v) & (l_v > 0.0), l_v, c_g).astype(np.float32)
        c_f = c_g.astype(np.float32)
        pre_f = np.where(np.isfinite(pre_v) & (pre_v > 0.0), pre_v, np.nan).astype(np.float32)
        pct_f = np.where(np.isfinite(pct_v), pct_v, np.nan).astype(np.float32)
        v_f = v_g.astype(np.float32)
        amt_f = np.where(np.isfinite(a_v) & (a_v > 0.0), a_v, c_g * v_g).astype(np.float32)

        pit_f = np.empty((c_g.size, 6), dtype=np.float32)
        for p_k, cname in enumerate(pit_cols):
            pv = _col_f64(cname)[good]
            pit_f[:, p_k] = np.where(np.isfinite(pv), pv, np.nan).astype(np.float32)

        return (ti, count_ids, sel_sids[good], o_f, h_f, l_f, c_f, pre_f, pct_f, v_f, amt_f, pit_f)

    # Single parallel pass over all daily_k files
    if len(date_files) > 1 and n_workers > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(date_files))) as ex:
            day_results = [r for r in ex.map(_parse_daily_file, date_files) if r is not None]
    else:
        day_results = [r for item in date_files if (r := _parse_daily_file(item)) is not None]

    n_seen = len(id_to_sym)
    if not fixed_tickers:
        counts_arr = np.zeros(n_seen, dtype=np.int64)
        for rec in day_results:
            c_ids = rec[1]
            if c_ids.size > 0:
                counts_arr += np.bincount(c_ids, minlength=n_seen)
        out_tickers = sorted(
            id_to_sym[sid] for sid in range(n_seen) if int(counts_arr[sid]) >= int(min_obs_days)
        )
        tk_to_j = {tk: j for j, tk in enumerate(out_tickers)}
        id_to_j = np.full(n_seen, -1, dtype=np.int32)
        for sid, tk in enumerate(id_to_sym):
            j_dst = tk_to_j.get(tk)
            if j_dst is not None:
                id_to_j[sid] = j_dst
    else:
        id_to_j = np.arange(len(out_tickers), dtype=np.int32)

    t_len, n_a = len(dates), len(out_tickers)
    o_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    h_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    l_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    c_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    pre_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    pct_raw = np.full((t_len, n_a), np.nan, dtype=np.float32)
    v_raw = np.zeros((t_len, n_a), dtype=np.float32)
    amt_raw = np.zeros((t_len, n_a), dtype=np.float32)
    # 6 direct BaoStock PIT fields: peTTM, pbMRQ, psTTM, pcfNcfTTM, turn, isST
    pit_val = np.full((t_len, n_a, 6), np.nan, dtype=np.float32)

    if n_a > 0:
        for (
            ti,
            _c_ids,
            v_ids,
            o_f,
            h_f,
            l_f,
            c_f,
            pre_f,
            pct_f,
            v_f,
            amt_f,
            pit_f,
        ) in day_results:
            if v_ids.size == 0:
                continue
            if fixed_tickers:
                j_arr = v_ids
                o_raw[ti, j_arr] = o_f
                h_raw[ti, j_arr] = h_f
                l_raw[ti, j_arr] = l_f
                c_raw[ti, j_arr] = c_f
                pre_raw[ti, j_arr] = pre_f
                pct_raw[ti, j_arr] = pct_f
                v_raw[ti, j_arr] = v_f
                amt_raw[ti, j_arr] = amt_f
                pit_val[ti, j_arr] = pit_f
            else:
                j_all = id_to_j[v_ids]
                keep = j_all >= 0
                if not bool(keep.any()):
                    continue
                j_arr = j_all[keep]
                o_raw[ti, j_arr] = o_f[keep]
                h_raw[ti, j_arr] = h_f[keep]
                l_raw[ti, j_arr] = l_f[keep]
                c_raw[ti, j_arr] = c_f[keep]
                pre_raw[ti, j_arr] = pre_f[keep]
                pct_raw[ti, j_arr] = pct_f[keep]
                v_raw[ti, j_arr] = v_f[keep]
                amt_raw[ti, j_arr] = amt_f[keep]
                pit_val[ti, j_arr] = pit_f[keep]
    del day_results

    # Primary: strictly causal forward-cumulative adjustment from official SSE/SZSE `preclose`.
    # Immune to upstream BaoStock `adjust_factor` rebase drops (e.g. `000001.SZ 2020-12-31`).
    adj_fac = np.ones((t_len, n_a), dtype=np.float64)
    has_pre_ticker = (
        np.any(np.isfinite(pre_raw) & (pre_raw > 0.0), axis=0)
        if (t_len > 0 and n_a > 0)
        else np.zeros(n_a, dtype=bool)
    )
    if bool(has_pre_ticker.any()):
        pre_idx = np.flatnonzero(has_pre_ticker)
        adj_fac[:, pre_idx] = build_baostock_preclose_causal_factor(
            c_raw[:, pre_idx],
            pre_raw[:, pre_idx],
            pct_raw[:, pre_idx],
        )

    # Fallback ONLY for tickers lacking any `preclose` column (e.g. minimal CSV fixtures)
    if n_a > 0 and (not bool(has_pre_ticker.all())) and af_root.is_dir():
        af_files = sorted(af_root.rglob("*.csv"))
        af_map: dict[str, list[tuple[int, float]]] = {}

        def _read_af_file(csv_p: Path) -> list[tuple[str, int, float]]:
            out_af: list[tuple[str, int, float]] = []
            with csv_p.open("r", encoding="utf-8", newline="") as fh:
                rdr = csv.reader(fh)
                hdr = next(rdr, None)
                if not hdr:
                    return out_af
                try:
                    i_date = hdr.index("dividOperateDate")
                    i_code = hdr.index("code")
                    i_fac = hdr.index("backAdjustFactor")
                except ValueError:
                    return out_af
                need = max(i_date, i_code, i_fac)
                for row in rdr:
                    if len(row) <= need:
                        continue
                    d_s = row[i_date][:10]
                    if not d_s or d_s >= PRE_2024_DATE_LIMIT:
                        continue
                    fac_s = row[i_fac]
                    if not fac_s:
                        continue
                    try:
                        fac = float(fac_s)
                    except ValueError:
                        continue
                    tk = normalize_cn_ticker(row[i_code])
                    if tk and math.isfinite(fac) and fac > 0.0:
                        out_af.append((tk, _iso_to_epoch(d_s), fac))
            return out_af

        if len(af_files) > 1 and n_workers > 1:
            with ThreadPoolExecutor(max_workers=min(n_workers, len(af_files))) as ex:
                for recs in ex.map(_read_af_file, af_files):
                    for tk, ep_d, fac in recs:
                        af_map.setdefault(tk, []).append((ep_d, fac))
        else:
            for csv_p in af_files:
                for tk, ep_d, fac in _read_af_file(csv_p):
                    af_map.setdefault(tk, []).append((ep_d, fac))
        for tk in af_map:
            af_map[tk].sort(key=lambda x: x[0])

        for j in np.flatnonzero(~has_pre_ticker):
            evs = af_map.get(out_tickers[int(j)])
            if not evs:
                continue
            ev_days = np.asarray([e[0] for e in evs], dtype=np.int64)
            ev_facs = np.asarray([e[1] for e in evs], dtype=np.float64)
            idx = np.searchsorted(ev_days, epochs, side="right") - 1
            has = idx >= 0
            if bool(has.any()):
                adj_fac[has, int(j)] = ev_facs[idx[has]]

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
            slot["v_adj"][ti] = np.nan_to_num(
                grp["adj_volume"].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            slot["c_raw"][ti] = grp["close"].to_numpy(dtype=np.float32)
            # 8A-P0-2: NEVER let nan_to_num clamp +inf volume to FLT_MAX (~3.4e38)!
            slot["v_raw"][ti] = np.nan_to_num(
                grp["volume"].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            slot["div_cash"][ti] = np.nan_to_num(
                grp["ex_dividend"].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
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
            # 9A-P0-2 + 10A-P0-3: Strictly CAUSAL gap stitching — scale missing rows ONLY using
            # the most recent PRIOR strictly-positive WIKI/Dolt overlap (`c_adj > 0`, `c_d > 0`).
            has_w = np.isfinite(slot["c_adj"])
            c_d = adj["close_adj"].astype(np.float64)
            ov_idx = np.nonzero(
                has_w[ti] & (slot["c_adj"][ti] > 0.0) & np.isfinite(c_d) & (c_d > 0.0)
            )[0]
            ov_scales = (
                slot["c_adj"][ti[ov_idx]].astype(np.float64) / c_d[ov_idx]
                if ov_idx.size > 0
                else np.empty(0, dtype=np.float64)
            )
            if ov_idx.size > 0:
                valid_sc = np.isfinite(ov_scales) & (ov_scales > 0.0)
                ov_idx = ov_idx[valid_sc]
                ov_scales = ov_scales[valid_sc]
            fill = ~has_w[ti]
            if bool(fill.any()):
                fill_idx = np.nonzero(fill)[0]
                if ov_idx.size > 0:
                    prior_pos = np.searchsorted(ov_idx, fill_idx, side="right") - 1
                    row_scale = np.where(prior_pos >= 0, ov_scales[np.maximum(prior_pos, 0)], 1.0)
                else:
                    row_scale = np.ones(fill_idx.size, dtype=np.float64)
                ti_f = ti[fill_idx]
                slot["o_adj"][ti_f] = (adj["open_adj"][fill_idx] * row_scale).astype(np.float32)
                slot["h_adj"][ti_f] = (adj["high_adj"][fill_idx] * row_scale).astype(np.float32)
                slot["l_adj"][ti_f] = (adj["low_adj"][fill_idx] * row_scale).astype(np.float32)
                slot["c_adj"][ti_f] = (adj["close_adj"][fill_idx] * row_scale).astype(np.float32)
                slot["v_adj"][ti_f] = adj["vol_adj"][fill_idx]
                slot["c_raw"][ti_f] = grp_s["close"].to_numpy(dtype=np.float32)[fill_idx]
                # 8A-P0-2: NEVER clamp +inf volume to FLT_MAX!
                slot["v_raw"][ti_f] = np.nan_to_num(
                    grp_s["volume"].to_numpy(dtype=np.float32)[fill_idx],
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                slot["quarantine"][ti_f] |= adj["quarantine_mask"][fill_idx]
            for ex_d, amt in dolt_divs.get(sym, ()):
                pos = int(np.searchsorted(epochs, int(ex_d), side="left"))
                if 0 <= pos < t_len and int(epochs[pos]) == int(ex_d):
                    slot["div_cash"][pos] = float(amt)

        parity_stats["dolt_pingpong_rejected"] = dolt_pingpong_rejected
        # 9A-P1-5: Gate on ALL measured overlaps (`ov_ticker_corrs`), NEVER only passing `ov_src`!
        if existing_close_adj is not None and ov_ticker_corrs:
            med_tk_corr = float(np.median(ov_ticker_corrs))
            recycled_frac = float(len(ov_recycled)) / float(max(len(ov_ticker_corrs), 1))
            if recycled_frac > 0.10 or med_tk_corr < float(min_parity_corr) or not ov_src:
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
        del df_d, dt
        gc.collect()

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
            # 8A-P0-2: NEVER clamp +inf volume to FLT_MAX in Boris/Stooq loader!
            vol_b = np.nan_to_num(
                grp["volume"].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
            )
            slot["v_adj"][ti] = vol_b
            # Boris/Stooq provides adjusted prices only; use adj_close as conservative raw proxy
            slot["c_raw"][ti] = grp["adj_close"].to_numpy(dtype=np.float32)
            slot["v_raw"][ti] = vol_b

    new_tickers = sorted(
        sym
        for sym, slot in per_sym.items()
        if int(
            (
                np.isfinite(slot["c_adj"])
                & (slot["c_adj"] > 0)
                & np.isfinite(slot["v_raw"])
                & (slot["v_raw"] > 0)
            ).sum()
        )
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
