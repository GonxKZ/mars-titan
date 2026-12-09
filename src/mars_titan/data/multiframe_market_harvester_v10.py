"""Zero-synthetic multi-resolution market data lake harvester (v10).

Builds an audited, deduplicated, exchange-aligned multi-timeframe market data lake
covering BOTH markets (US 4,213 stocks & CN 810 A-shares) across all resolutions:
    1m, 5m, 15m, 30m, 1h, 4h, 1d, 1mo, 1y (+ official Kenneth French factors).

Hard integrity invariants:
- ZERO synthetic or forward-filled bars: every intraday bar comes from real
  observed exchange tape prints; higher intraday timeframes are deterministic
  OHLCV rollups emitted ONLY when n_bars_1m >= 1.
- ZERO modification of read-only raw materialization (`prepared-v3.1`).
- Exact corporate-action separation: intraday bars store true unadjusted exchange
  tape prices (restoring pre-adjusted q1232990 CN prices via `price / factor` and
  dropping `paused=True` halts), while daily bars anchor on audited `prepared-v3.1`
  adjusted OHLCV with explicit `adj_factor = adj_close / raw_rth_close`.
- Strict pre-2024 boundary marker (`is_post_2023_extension`) so pre-2024 model
  evaluations can filter `session_date < "2024-01-01"` cleanly without leakage.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "multiframe_market_lake_v10_0"
USER_AGENT = "MARS-TITAN-Research/10.0 (+https://huggingface.co)"

# Verified public, ungated, $0 historical sources
US_MITO_REPO = "mito0o852/OHLCV-1m"  # 1992-01 .. 2026-03 monthly parquets
US_SYNCSTER_REPO = "syncster-data/historical-market-data"  # 2016-01 .. 2026-10 per-ticker parquets
CN_NEIGEZHU_REPO = "neigezhu/china-a-share-1min-ohlcv"  # 2010-01 .. 2026-08 all 810/810 CN A-shares
CN_Q123_REPO = "q1232990/StockChina-Minute-Parquet"  # 2005-01 .. 2023 SZ early-era 1m

KENNETH_FRENCH_URLS: dict[str, str] = {
    "ff5_daily": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "ff5_monthly": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom_daily": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
    "mom_monthly": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
    "ind49_daily": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip",
    "ind49_monthly": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip",
}

INTRADAY_TIMEFRAMES = ("5m", "15m", "30m", "1h", "4h")


def _http_get_bytes(url: str, timeout: int = 60, retries: int = 3) -> bytes | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only https:// URLs with a valid host are allowed, got: {url!r}")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                final_parsed = urllib.parse.urlparse(str(resp.geturl()))
                if final_parsed.scheme != "https" or not final_parsed.netloc:
                    raise ValueError(f"Redirected to disallowed non-https URL: {resp.geturl()!r}")
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            last_err = exc
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt + 1 < retries:
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed after {retries} attempts for {url}: {last_err}")


def _atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    os.replace(tmp, dst)


def _atomic_write_json(obj: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, dst)


def load_universe_tickers(prepared_root: Path, market: str) -> list[str]:
    mkt_dir = prepared_root / market.upper()
    if not mkt_dir.is_dir():
        raise FileNotFoundError(f"Prepared market directory not found: {mkt_dir}")
    return sorted(p.name for p in mkt_dir.iterdir() if p.is_dir())


def build_us_alias_map(canonical_tickers: list[str]) -> dict[str, str]:
    """Map canonical US tickers and SIP dot-class variants (AGM.A -> AGM-A)."""
    alias_to_canon: dict[str, str] = {}
    for sym in canonical_tickers:
        s = sym.strip().upper()
        alias_to_canon[s] = s
        if "-" in s:
            alias_to_canon[s.replace("-", ".")] = s
            alias_to_canon[s.replace("-", "")] = s
        if "." in s:
            alias_to_canon[s.replace(".", "-")] = s
    return alias_to_canon


def build_cn_code_map(canonical_tickers: list[str]) -> dict[str, str]:
    """Map 6-digit China A-share code (600519) -> canonical symbol (600519.SS)."""
    return {sym.split(".")[0]: sym for sym in canonical_tickers}


def sanitize_and_dedupe_1m(df: pd.DataFrame) -> pd.DataFrame:
    """Validate OHLCV invariants and deduplicate strictly on (ticker, timestamp_utc).

    When duplicate (ticker, timestamp_utc) rows exist across sources, lower
    `source_priority` wins (e.g. primary=0 > secondary=1).
    """
    if df.empty:
        return df
    out = df.copy()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    valid = (
        out["open"].gt(0)
        & out["high"].gt(0)
        & out["low"].gt(0)
        & out["close"].gt(0)
        & np.isfinite(out["open"])
        & np.isfinite(out["high"])
        & np.isfinite(out["low"])
        & np.isfinite(out["close"])
        & out["volume"].ge(0)
        & np.isfinite(out["volume"])
        & (out["high"] >= out["low"])
    )
    out = out.loc[valid].copy()
    if out.empty:
        return out
    # Enforce exact OHLC envelope against minor vendor rounding glitches
    oc_max = np.maximum(out["open"].to_numpy(), out["close"].to_numpy())
    oc_min = np.minimum(out["open"].to_numpy(), out["close"].to_numpy())
    out["high"] = np.maximum(out["high"].to_numpy(), oc_max)
    out["low"] = np.minimum(out["low"].to_numpy(), oc_min)

    sort_cols = ["ticker", "timestamp_utc"]
    if "source_priority" in out.columns:
        sort_cols.append("source_priority")
    out = out.sort_values(sort_cols, kind="mergesort")
    out = out.drop_duplicates(subset=["ticker", "timestamp_utc"], keep="first")
    return out.reset_index(drop=True)


def classify_sessions_and_buckets(df_1m: pd.DataFrame, market: str) -> pd.DataFrame:
    """Attach exchange-local `session_date`, `session_type` (0=RTH,1=PRE,2=POST),
    and `rth_minute_idx` for deterministic exchange-session aggregation.
    """
    if df_1m.empty:
        return df_1m
    out = df_1m.copy()
    ts_utc = pd.to_datetime(out["timestamp_utc"], utc=True)
    out["timestamp_utc"] = ts_utc

    mkt = market.upper()
    if mkt == "US":
        ts_loc = ts_utc.dt.tz_convert("America/New_York")
        mins = ts_loc.dt.hour.to_numpy(dtype=np.int32) * 60 + ts_loc.dt.minute.to_numpy(
            dtype=np.int32
        )
        rth_mask = (mins >= 570) & (mins < 960)  # 09:30 .. 15:59 ET
        pre_mask = mins < 570
        sess_type = np.where(rth_mask, 0, np.where(pre_mask, 1, 2)).astype(np.int8)
        rth_idx = np.where(rth_mask, mins - 570, -1).astype(np.int16)
        out["session_date"] = ts_loc.dt.strftime("%Y-%m-%d")
        out["session_type"] = sess_type
        out["rth_minute_idx"] = rth_idx
    elif mkt == "CN":
        ts_loc = ts_utc.dt.tz_convert("Asia/Shanghai")
        mins = ts_loc.dt.hour.to_numpy(dtype=np.int32) * 60 + ts_loc.dt.minute.to_numpy(
            dtype=np.int32
        )
        # Morning: 09:30 auction (idx 0) + 09:31..11:30 (idx 0..119)
        # Afternoon: 13:00 (idx 120) + 13:01..15:00 (idx 120..239)
        am_mask = (mins >= 570) & (mins <= 690)
        pm_mask = (mins >= 780) & (mins <= 900)
        rth_mask = am_mask | pm_mask
        am_idx = np.clip(mins - 571, 0, 119)
        pm_idx = 120 + np.clip(mins - 781, 0, 119)
        rth_idx = np.where(am_mask, am_idx, np.where(pm_mask, pm_idx, -1)).astype(np.int16)
        sess_type = np.where(rth_mask, 0, np.where(mins < 570, 1, 2)).astype(np.int8)
        out["session_date"] = ts_loc.dt.strftime("%Y-%m-%d")
        out["session_type"] = sess_type
        out["rth_minute_idx"] = rth_idx
    else:
        raise ValueError(f"Unsupported market: {market}")
    return out


def aggregate_intraday_timeframes(
    df_1m_classified: pd.DataFrame,
    market: str,
) -> dict[str, pd.DataFrame]:
    """Deterministically roll up real RTH 1m bars into 5m, 15m, 30m, 1h, 4h.

    ZERO synthetic bars are ever emitted: a bucket exists if and only if at least
    one real 1m print occurred inside that bucket (`n_bars_1m >= 1`).
    """
    rth = df_1m_classified.loc[df_1m_classified["session_type"] == 0].copy()
    empty_cols = [
        "ticker",
        "session_date",
        "bar_idx",
        "bar_start_utc",
        "bar_end_utc",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "vwap",
        "n_bars_1m",
    ]
    if rth.empty:
        return {tf: pd.DataFrame(columns=empty_cols) for tf in INTRADAY_TIMEFRAMES}

    rth = rth.sort_values(["ticker", "session_date", "timestamp_utc"], kind="mergesort")
    typ_price = (
        rth["high"].to_numpy(dtype=np.float64)
        + rth["low"].to_numpy(dtype=np.float64)
        + rth["close"].to_numpy(dtype=np.float64)
    ) / 3.0
    vol = rth["volume"].to_numpy(dtype=np.float64)
    rth["_pv"] = typ_price * vol
    rth_idx = rth["rth_minute_idx"].to_numpy(dtype=np.int32)

    tf_steps = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}
    results: dict[str, pd.DataFrame] = {}
    for tf, step in tf_steps.items():
        if market.upper() == "CN" and tf == "4h":
            bucket = np.zeros_like(rth_idx, dtype=np.int16)
        else:
            bucket = (rth_idx // step).astype(np.int16)
        rth["_bucket"] = bucket
        g = rth.groupby(["ticker", "session_date", "_bucket"], sort=False, observed=True)
        agg = g.agg(
            bar_start_utc=("timestamp_utc", "first"),
            bar_end_utc=("timestamp_utc", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            _pv_sum=("_pv", "sum"),
            n_bars_1m=("close", "size"),
        ).reset_index()
        agg = agg.rename(columns={"_bucket": "bar_idx"})
        v_sum = agg["volume"].to_numpy(dtype=np.float64)
        pv_sum = agg["_pv_sum"].to_numpy(dtype=np.float64)
        fallback_tp = (
            agg["high"].to_numpy(dtype=np.float64)
            + agg["low"].to_numpy(dtype=np.float64)
            + agg["close"].to_numpy(dtype=np.float64)
        ) / 3.0
        agg["vwap"] = np.where(v_sum > 0.0, pv_sum / np.where(v_sum > 0.0, v_sum, 1.0), fallback_tp)
        agg = agg.drop(columns=["_pv_sum"])
        agg["n_bars_1m"] = agg["n_bars_1m"].astype(np.int32)
        agg["bar_idx"] = agg["bar_idx"].astype(np.int16)
        for c in ("open", "high", "low", "close", "volume", "vwap"):
            agg[c] = agg[c].astype(np.float64)
        results[tf] = agg[empty_cols]
    return results


def compute_daily_intraday_microstructure(
    df_1m_classified: pd.DataFrame,
    df_5m: pd.DataFrame,
) -> pd.DataFrame:
    """Extract real daily microstructure statistics from observed 1m & 5m bars."""
    cols = [
        "ticker",
        "session_date",
        "raw_rth_open",
        "raw_rth_high",
        "raw_rth_low",
        "raw_rth_close",
        "raw_rth_volume",
        "raw_rth_vwap",
        "n_bars_1m_rth",
        "n_bars_1m_ext",
        "ext_volume_share",
        "rv_5m",
        "intraday_skew_5m",
        "open_30m_ret",
        "close_30m_ret",
        "midday_ret",
        "intraday_hl_log_range",
        "vwap_close_spread",
    ]
    if df_1m_classified.empty:
        return pd.DataFrame(columns=cols)

    rth = df_1m_classified.loc[df_1m_classified["session_type"] == 0].copy()
    if rth.empty:
        return pd.DataFrame(columns=cols)
    rth = rth.sort_values(["ticker", "session_date", "timestamp_utc"], kind="mergesort")
    tp = (rth["high"] + rth["low"] + rth["close"]) / 3.0
    rth["_pv"] = tp * rth["volume"]

    day_rth = (
        rth.groupby(["ticker", "session_date"], sort=False, observed=True)
        .agg(
            raw_rth_open=("open", "first"),
            raw_rth_high=("high", "max"),
            raw_rth_low=("low", "min"),
            raw_rth_close=("close", "last"),
            raw_rth_volume=("volume", "sum"),
            _pv=("_pv", "sum"),
            n_bars_1m_rth=("close", "size"),
        )
        .reset_index()
    )
    v_rth = day_rth["raw_rth_volume"].to_numpy(dtype=np.float64)
    day_rth["raw_rth_vwap"] = np.where(
        v_rth > 0.0,
        day_rth["_pv"].to_numpy(dtype=np.float64) / np.where(v_rth > 0.0, v_rth, 1.0),
        (day_rth["raw_rth_high"] + day_rth["raw_rth_low"] + day_rth["raw_rth_close"]) / 3.0,
    )
    day_rth = day_rth.drop(columns=["_pv"])

    # Extended hours volume / bar count (real pre+post prints)
    ext = df_1m_classified.loc[df_1m_classified["session_type"] != 0]
    if not ext.empty:
        day_ext = (
            ext.groupby(["ticker", "session_date"], sort=False, observed=True)
            .agg(n_bars_1m_ext=("close", "size"), _ext_vol=("volume", "sum"))
            .reset_index()
        )
        day_rth = day_rth.merge(day_ext, on=["ticker", "session_date"], how="left")
        day_rth["n_bars_1m_ext"] = day_rth["n_bars_1m_ext"].fillna(0).astype(np.int32)
        ext_vol = day_rth["_ext_vol"].fillna(0.0).to_numpy(dtype=np.float64)
        tot_vol = day_rth["raw_rth_volume"].to_numpy(dtype=np.float64) + ext_vol
        day_rth["ext_volume_share"] = np.where(
            tot_vol > 0.0, ext_vol / np.where(tot_vol > 0.0, tot_vol, 1.0), 0.0
        )
        day_rth = day_rth.drop(columns=["_ext_vol"])
    else:
        day_rth["n_bars_1m_ext"] = np.int32(0)
        day_rth["ext_volume_share"] = 0.0

    # 5-minute realized volatility, skewness, and open/mid/close 30m returns
    if not df_5m.empty:
        f5 = df_5m.sort_values(["ticker", "session_date", "bar_idx"], kind="mergesort").copy()
        f5["_log_c"] = np.log(f5["close"].to_numpy(dtype=np.float64))
        f5["_r"] = f5.groupby(["ticker", "session_date"], sort=False, observed=True)[
            "_log_c"
        ].diff()
        f5["_r2"] = f5["_r"] ** 2
        f5["_r3"] = f5["_r"] ** 3
        rv = (
            f5.groupby(["ticker", "session_date"], sort=False, observed=True)
            .agg(_sum_r2=("_r2", "sum"), _sum_r3=("_r3", "sum"), _n_r=("_r", "count"))
            .reset_index()
        )
        rv_val = np.sqrt(np.maximum(rv["_sum_r2"].to_numpy(dtype=np.float64), 0.0))
        denom = np.power(rv_val, 3)
        skew = np.where(
            (rv["_n_r"].to_numpy() >= 3) & (denom > 1e-12),
            rv["_sum_r3"].to_numpy(dtype=np.float64) / np.where(denom > 1e-12, denom, 1.0),
            0.0,
        )
        rv["rv_5m"] = np.where(rv["_n_r"].to_numpy() >= 1, rv_val, np.nan)
        rv["intraday_skew_5m"] = np.where(
            rv["_n_r"].to_numpy() >= 3, np.clip(skew, -10.0, 10.0), np.nan
        )
        day_rth = day_rth.merge(
            rv[["ticker", "session_date", "rv_5m", "intraday_skew_5m"]],
            on=["ticker", "session_date"],
            how="left",
        )
    else:
        day_rth["rv_5m"] = np.nan
        day_rth["intraday_skew_5m"] = np.nan

    # Opening 30m (idx < 30), closing 30m (last 30m of session), midday return
    max_idx = int(rth["rth_minute_idx"].max())
    close_cut = max(30, max_idx - 29)
    open30 = rth.loc[rth["rth_minute_idx"] < 30]
    close30 = rth.loc[rth["rth_minute_idx"] >= close_cut]
    mid = rth.loc[(rth["rth_minute_idx"] >= 30) & (rth["rth_minute_idx"] < close_cut)]

    for sub, name in ((open30, "open_30m_ret"), (mid, "midday_ret"), (close30, "close_30m_ret")):
        if sub.empty:
            day_rth[name] = np.nan
            continue
        s_agg = (
            sub.groupby(["ticker", "session_date"], sort=False, observed=True)
            .agg(_o=("open", "first"), _c=("close", "last"))
            .reset_index()
        )
        s_agg[name] = np.log(s_agg["_c"] / s_agg["_o"])
        day_rth = day_rth.merge(
            s_agg[["ticker", "session_date", name]], on=["ticker", "session_date"], how="left"
        )

    day_rth["intraday_hl_log_range"] = np.log(
        day_rth["raw_rth_high"].to_numpy(dtype=np.float64)
        / day_rth["raw_rth_low"].to_numpy(dtype=np.float64)
    )
    vw = day_rth["raw_rth_vwap"].to_numpy(dtype=np.float64)
    day_rth["vwap_close_spread"] = np.where(
        vw > 0.0,
        (day_rth["raw_rth_close"].to_numpy(dtype=np.float64) - vw) / np.where(vw > 0.0, vw, 1.0),
        np.nan,
    )
    day_rth["n_bars_1m_rth"] = day_rth["n_bars_1m_rth"].astype(np.int32)
    return day_rth[cols]


def build_daily_monthly_yearly(
    prepared_root: Path,
    market: str,
    tickers: list[str],
    micro_df: pd.DataFrame,
    out_market_dir: Path,
) -> dict[str, Any]:
    """Merge audited `prepared-v3.1` daily truth with real intraday microstructure
    and real post-2023 daily extensions, then build exact `1d`, `1mo`, and `1y` tables.
    """
    mkt_dir = prepared_root / market.upper()
    daily_frames: list[pd.DataFrame] = []
    for sym in tickers:
        pp = mkt_dir / sym / "prices.parquet"
        if not pp.exists():
            continue
        df = pq.read_table(
            pp, columns=["session", "open", "high", "low", "close", "volume"]
        ).to_pandas()
        if df.empty:
            continue
        df = df.rename(columns={"session": "session_date"})
        df["session_date"] = pd.to_datetime(df["session_date"]).dt.strftime("%Y-%m-%d")
        df["ticker"] = sym
        df["is_post_2023_extension"] = False
        df["daily_source"] = "prepared_v3.1_audited"
        daily_frames.append(df)

    audited_df = (
        pd.concat(daily_frames, ignore_index=True)
        if daily_frames
        else pd.DataFrame(
            columns=[
                "ticker",
                "session_date",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "is_post_2023_extension",
                "daily_source",
            ]
        )
    )
    audited_df = audited_df.drop_duplicates(subset=["ticker", "session_date"], keep="first")

    if not micro_df.empty:
        micro_clean = micro_df.drop_duplicates(subset=["ticker", "session_date"], keep="first")
        merged = audited_df.merge(micro_clean, on=["ticker", "session_date"], how="left")
        merged["has_intraday"] = merged["n_bars_1m_rth"].notna()
        raw_c = merged["raw_rth_close"].to_numpy(dtype=np.float64)
        adj_c = merged["close"].to_numpy(dtype=np.float64)
        merged["adj_factor"] = np.where(
            np.isfinite(raw_c) & (raw_c > 0.0) & np.isfinite(adj_c) & (adj_c > 0.0),
            adj_c / np.where(raw_c > 0.0, raw_c, 1.0),
            np.nan,
        )

        # Append real post-2023 daily extensions from observed RTH intraday bars
        ext_rows = micro_clean.loc[micro_clean["session_date"] >= "2024-01-01"].copy()
        if not ext_rows.empty:
            # Chain adjustment factor from last audited 2023 day (1.0 if unsplit)
            last_2023 = (
                merged.loc[merged["adj_factor"].notna()]
                .sort_values(["ticker", "session_date"])
                .groupby("ticker", as_index=False)
                .last()[["ticker", "adj_factor"]]
                .rename(columns={"adj_factor": "_last_af"})
            )
            ext_rows = ext_rows.merge(last_2023, on="ticker", how="left")
            af = ext_rows["_last_af"].fillna(1.0).to_numpy(dtype=np.float64)
            ext_rows["open"] = ext_rows["raw_rth_open"].to_numpy(dtype=np.float64) * af
            ext_rows["high"] = ext_rows["raw_rth_high"].to_numpy(dtype=np.float64) * af
            ext_rows["low"] = ext_rows["raw_rth_low"].to_numpy(dtype=np.float64) * af
            ext_rows["close"] = ext_rows["raw_rth_close"].to_numpy(dtype=np.float64) * af
            ext_rows["volume"] = ext_rows["raw_rth_volume"].to_numpy(dtype=np.float64)
            ext_rows["adj_factor"] = af
            ext_rows["has_intraday"] = True
            ext_rows["is_post_2023_extension"] = True
            ext_rows["daily_source"] = "intraday_rth_extension_post2023"
            ext_rows = ext_rows.drop(columns=["_last_af"])
            merged = pd.concat([merged, ext_rows[merged.columns]], ignore_index=True)
    else:
        merged = audited_df.copy()
        merged["has_intraday"] = False
        merged["adj_factor"] = np.nan

    merged = merged.sort_values(["ticker", "session_date"], kind="mergesort")
    merged = merged.drop_duplicates(subset=["ticker", "session_date"], keep="first").reset_index(
        drop=True
    )
    merged["year"] = merged["session_date"].str.slice(0, 4).astype(np.int16)
    merged["year_month"] = merged["session_date"].str.slice(0, 7)

    # Save 1d partitioned by year + unified file
    d1_dir = out_market_dir / "1d"
    for yr, grp in merged.groupby("year", sort=True):
        _atomic_write_parquet(
            grp.drop(columns=["year", "year_month"]), d1_dir / f"{int(yr)}.parquet"
        )

    # Compute exact daily log returns for monthly & yearly rollups
    merged["_log_ret"] = np.log(
        merged["close"].to_numpy(dtype=np.float64)
        / merged.groupby("ticker", sort=False)["close"].shift(1).to_numpy(dtype=np.float64)
    )
    merged["_log_ret"] = np.where(np.isfinite(merged["_log_ret"]), merged["_log_ret"], np.nan)

    def _rollup_period(group_col: str, period_col: str) -> pd.DataFrame:
        g = merged.groupby(["ticker", group_col], sort=True, observed=True)
        out = g.agg(
            first_date=("session_date", "first"),
            last_date=("session_date", "last"),
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            n_trading_days=("close", "size"),
            realized_vol_daily=("_log_ret", "std"),
            intraday_days=("has_intraday", "sum"),
            mean_rv_5m=("rv_5m", "mean")
            if "rv_5m" in merged.columns
            else ("close", lambda _: np.nan),
        ).reset_index()
        out = out.rename(columns={group_col: period_col})
        out["period_return"] = (out["close"] / out["open"]) - 1.0
        out["intraday_coverage_pct"] = (
            100.0
            * out["intraday_days"].to_numpy(dtype=np.float64)
            / np.maximum(out["n_trading_days"].to_numpy(dtype=np.float64), 1.0)
        )
        out["is_post_2023_extension"] = out["first_date"] >= "2024-01-01"
        return out

    df_1mo = _rollup_period("year_month", "year_month")
    df_1y = _rollup_period("year", "year")
    _atomic_write_parquet(df_1mo, out_market_dir / "1mo" / "all_months.parquet")
    _atomic_write_parquet(df_1y, out_market_dir / "1y" / "all_years.parquet")

    pre24 = merged.loc[~merged["is_post_2023_extension"]]
    return {
        "daily_rows_total": int(len(merged)),
        "daily_rows_pre2024": int(len(pre24)),
        "daily_rows_post2023": int(len(merged) - len(pre24)),
        "daily_intraday_coverage_pre2024_pct": round(
            100.0 * float(pre24["has_intraday"].mean()) if len(pre24) else 0.0, 2
        ),
        "daily_intraday_coverage_total_pct": round(
            100.0 * float(merged["has_intraday"].mean()) if len(merged) else 0.0, 2
        ),
        "monthly_rows": int(len(df_1mo)),
        "yearly_rows": int(len(df_1y)),
        "min_date": str(merged["session_date"].min()) if len(merged) else "",
        "max_date": str(merged["session_date"].max()) if len(merged) else "",
        "unique_tickers": int(merged["ticker"].nunique()),
    }


def harvest_fama_french_official(out_dir: Path) -> dict[str, Any]:
    """Download official Kenneth French Fama-French 5-Factor, Momentum & 49-Industry
    daily and monthly factor tables (1926-2026) directly from Dartmouth FTP.
    """
    ff_dir = out_dir / "US" / "macro_factors"
    ff_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name, url in KENNETH_FRENCH_URLS.items():
        dst = ff_dir / f"{name}.parquet"
        raw = _http_get_bytes(url, timeout=30)
        if not raw:
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            csv_name = zf.namelist()[0]
            text = zf.read(csv_name).decode("latin-1", errors="ignore")
        lines = text.splitlines()
        header_idx = -1
        for i, line in enumerate(lines):
            parts = [c.strip() for c in line.split(",")]
            if len(parts) >= 2 and parts[0] == "" and any(p for p in parts[1:]):
                if i + 1 < len(lines):
                    nxt = lines[i + 1].split(",")[0].strip()
                    if nxt.isdigit() and len(nxt) in (6, 8):
                        header_idx = i
                        break
        if header_idx < 0:
            continue
        headers = ["date"] + [c.strip() for c in lines[header_idx].split(",")[1:]]
        rows = []
        for line in lines[header_idx + 1 :]:
            s = line.strip()
            if not s:
                break
            parts = [c.strip() for c in s.split(",")]
            if not parts[0].isdigit() or len(parts[0]) not in (6, 8):
                break
            if len(parts) == len(headers):
                rows.append(parts)
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=headers)
        for c in headers[1:]:
            vals = pd.to_numeric(df[c], errors="coerce")
            vals = vals.where(vals > -99.0, np.nan)
            df[c] = vals / 100.0  # Convert percentage points to decimal returns
        if len(str(df["date"].iloc[0])) == 8:
            df["date"] = (
                df["date"].str.slice(0, 4)
                + "-"
                + df["date"].str.slice(4, 6)
                + "-"
                + df["date"].str.slice(6, 8)
            )
        else:
            df["date"] = df["date"].str.slice(0, 4) + "-" + df["date"].str.slice(4, 6)
        _atomic_write_parquet(df, dst)
        summary[name] = {
            "rows": int(len(df)),
            "cols": len(df.columns),
            "min_date": str(df["date"].min()),
            "max_date": str(df["date"].max()),
        }
    return summary


def harvest_us_multiframe_lake(
    prepared_root: Path,
    out_dir: Path,
    years: list[int] | None = None,
    skip_existing: bool = True,
    max_workers: int = 3,
    skip_final_rollup: bool = False,
) -> dict[str, Any]:
    """Stream US 1m bars (2000-2026) from mito0o852/OHLCV-1m + Syncster gap-fill,
    filtered strictly to our 4,213 canonical US symbols (+ dot/hyphen aliases),
    writing per-year 1m/5m/15m/30m/1h/4h Parquet and unified 1d/1mo/1y tables.
    """
    us_tickers = load_universe_tickers(prepared_root, "US")
    alias_map = build_us_alias_map(us_tickers)
    valid_aliases = set(alias_map.keys())
    out_us = out_dir / "US"

    # Discover available monthly parquets in mito0o852/OHLCV-1m
    api_raw = _http_get_bytes(f"https://huggingface.co/api/datasets/{US_MITO_REPO}", timeout=30)
    if not api_raw:
        raise RuntimeError(f"Unable to reach {US_MITO_REPO}")
    meta = json.loads(api_raw.decode("utf-8"))
    by_year: dict[int, list[str]] = {}
    for sib in meta.get("siblings", []):
        rf = sib.get("rfilename", "")
        if rf.startswith("data/ohlcv_") and rf.endswith(".parquet"):
            ym = rf.replace("data/ohlcv_", "").replace(".parquet", "")
            yr = int(ym.split("-")[0])
            if yr >= 2000:
                by_year.setdefault(yr, []).append(rf)
    for yr in by_year:
        by_year[yr].sort()

    target_years = sorted(y for y in by_year if years is None or y in years)
    micro_parts: list[pd.DataFrame] = []
    year_stats: dict[str, Any] = {}
    micro_cache_dir = out_us / "_micro_by_year"
    micro_cache_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_month(rf: str) -> pd.DataFrame:
        url = f"https://huggingface.co/datasets/{US_MITO_REPO}/resolve/main/{rf}"
        raw = _http_get_bytes(url, timeout=90, retries=3)
        if not raw:
            return pd.DataFrame()
        tbl = pq.read_table(
            io.BytesIO(raw),
            columns=["timestamp", "ticker", "open", "high", "low", "close", "volume"],
        )
        t_series = tbl.column("ticker").to_pandas()
        t_upper = t_series.astype(str).str.upper()
        mask = t_upper.isin(valid_aliases).to_numpy()
        if not mask.any():
            return pd.DataFrame()
        sub = tbl.filter(pa.array(mask)).to_pandas()
        sub["ticker"] = sub["ticker"].astype(str).str.upper().map(alias_map)
        sub = sub.rename(columns={"timestamp": "timestamp_utc"})
        sub["source_priority"] = np.int8(0)
        return sub

    for yr in target_years:
        done_marker = out_us / "1m" / f"{yr}.parquet"
        micro_path = micro_cache_dir / f"{yr}.parquet"
        all_tfs_exist = (
            done_marker.exists()
            and micro_path.exists()
            and all((out_us / tf / f"{yr}.parquet").exists() for tf in INTRADAY_TIMEFRAMES)
        )
        if skip_existing and all_tfs_exist:
            print(f"[US][SKIP-DONE] year={yr}", flush=True)
            micro_parts.append(pq.read_table(micro_path).to_pandas())
            continue

        t0 = time.time()
        month_files = by_year[yr]
        cols_1m = [
            "ticker",
            "timestamp_utc",
            "session_date",
            "session_type",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
        # Stream month-by-month into atomic ParquetWriters (~2 GiB peak RAM vs ~35 GiB full-year
        # concat): US RTH (09:30-16:00 ET = 13:30-21:00 UTC) never crosses UTC month boundaries.
        tmp_paths: dict[str, Path] = {}
        writers: dict[str, pq.ParquetWriter] = {}
        row_counts: dict[str, int] = {"1m": 0, **{tf: 0 for tf in INTRADAY_TIMEFRAMES}}
        seen_yr_tickers: set[str] = set()
        yr_micro_parts: list[pd.DataFrame] = []

        def _write_chunk(
            key: str,
            dst_path: Path,
            frame: pd.DataFrame,
            *,
            _writers: dict[str, pq.ParquetWriter] = writers,
            _tmp_paths: dict[str, Path] = tmp_paths,
            _row_counts: dict[str, int] = row_counts,
        ) -> None:
            if frame.empty:
                return
            tbl_c = pa.Table.from_pandas(frame, preserve_index=False)
            if key not in _writers:
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                tp = dst_path.with_suffix(f".{os.getpid()}.tmp.parquet")
                _tmp_paths[key] = tp
                _writers[key] = pq.ParquetWriter(
                    tp, tbl_c.schema, compression="zstd", compression_level=3
                )
            else:
                if tbl_c.schema != _writers[key].schema:
                    tbl_c = tbl_c.cast(_writers[key].schema)
            _writers[key].write_table(tbl_c)
            _row_counts[key] += int(len(frame))

        try:
            # Prefetch at most 2 months at a time to bound peak RAM strictly under ~3 GiB
            batch_sz = max(1, min(2, int(max_workers)))
            for b0 in range(0, len(month_files), batch_sz):
                batch_rfs = month_files[b0 : b0 + batch_sz]
                fetched: dict[str, pd.DataFrame] = {}
                with ThreadPoolExecutor(max_workers=len(batch_rfs)) as pool:
                    futs = {pool.submit(_fetch_month, rf): rf for rf in batch_rfs}
                    for fut in as_completed(futs):
                        rf = futs[fut]
                        mdf = fut.result()
                        if not mdf.empty:
                            fetched[rf] = mdf
                for rf in batch_rfs:
                    mdf = fetched.pop(rf, None)
                    if mdf is None or mdf.empty:
                        continue
                    df_m = sanitize_and_dedupe_1m(mdf)
                    del mdf
                    df_m = classify_sessions_and_buckets(df_m, "US")
                    if df_m.empty:
                        continue
                    seen_yr_tickers.update(df_m["ticker"].unique().tolist())
                    _write_chunk("1m", done_marker, df_m[cols_1m])
                    tfs_m = aggregate_intraday_timeframes(df_m, "US")
                    for tf, tdf in tfs_m.items():
                        _write_chunk(tf, out_us / tf / f"{yr}.parquet", tdf)
                    micro_m = compute_daily_intraday_microstructure(df_m, tfs_m["5m"])
                    if not micro_m.empty:
                        yr_micro_parts.append(micro_m)
                    del df_m, tfs_m, micro_m
        except Exception:
            for w in writers.values():
                w.close()
            for tp in tmp_paths.values():
                if tp.exists():
                    tp.unlink()
            raise
        else:
            for w in writers.values():
                w.close()

        if row_counts["1m"] == 0:
            for tp in tmp_paths.values():
                if tp.exists():
                    tp.unlink()
            print(f"[US][EMPTY] year={yr}", flush=True)
            continue

        # Atomically promote all streamed timeframe parquets (ensuring empty schema if any tf had 0)
        if "1m" in tmp_paths:
            os.replace(tmp_paths["1m"], done_marker)
        for tf in INTRADAY_TIMEFRAMES:
            dst_tf = out_us / tf / f"{yr}.parquet"
            if tf in tmp_paths:
                os.replace(tmp_paths[tf], dst_tf)
            else:
                empty_tf = aggregate_intraday_timeframes(pd.DataFrame(), "US")[tf]
                _atomic_write_parquet(empty_tf, dst_tf)

        if yr_micro_parts:
            micro_y = pd.concat(yr_micro_parts, ignore_index=True)
            micro_y = (
                micro_y.sort_values(
                    ["ticker", "session_date", "n_bars_1m_rth"],
                    ascending=[True, True, False],
                    kind="mergesort",
                )
                .drop_duplicates(subset=["ticker", "session_date"], keep="first")
                .reset_index(drop=True)
            )
        else:
            micro_y = compute_daily_intraday_microstructure(pd.DataFrame(), pd.DataFrame())
        _atomic_write_parquet(micro_y, micro_path)
        micro_parts.append(micro_y)

        n_syms = len(seen_yr_tickers)
        n_rows = row_counts["1m"]
        wall = time.time() - t0
        year_stats[str(yr)] = {
            "rows_1m": n_rows,
            "unique_tickers": n_syms,
            "rows_5m": row_counts["5m"],
            "rows_1h": row_counts["1h"],
            "daily_micro_rows": int(len(micro_y)),
            "wall_s": round(wall, 1),
        }
        print(
            f"[US][DONE] year={yr} tickers={n_syms:,} 1m={n_rows:,} 5m={row_counts['5m']:,} "
            f"1h={row_counts['1h']:,} micro_days={len(micro_y):,} wall={wall:.1f}s",
            flush=True,
        )
        del yr_micro_parts

    if skip_final_rollup:
        return {
            "market": "US",
            "universe_tickers": len(us_tickers),
            "years": year_stats,
            "skipped_final_rollup": True,
        }

    # Gap-fill any US tickers absent from mito0o852 via syncster (2016-2026)
    # Check BOTH RTH micro_parts AND all existing 1m year files so extended-hours-only tickers
    # are never duplicated during disjoint streaming append.
    seen_tickers: set[str] = set()
    for mp in micro_parts:
        if not mp.empty:
            seen_tickers.update(mp["ticker"].unique())
    for yr in target_years:
        p1m_chk = out_us / "1m" / f"{yr}.parquet"
        if p1m_chk.exists():
            t_col = pq.read_table(p1m_chk, columns=["ticker"]).column("ticker")
            seen_tickers.update(str(v) for v in t_col.unique().to_pylist())
    missing_us = sorted(set(us_tickers) - seen_tickers)
    syncster_filled: list[str] = []
    if missing_us:
        print(
            f"[US][SYNCSTER-GAPFILL] checking {len(missing_us)} tickers missing from mito0o852...",
            flush=True,
        )
        extra_by_year: dict[int, list[pd.DataFrame]] = {}
        for sym in missing_us:
            first = sym[0].upper()
            surl = (
                f"https://huggingface.co/datasets/{US_SYNCSTER_REPO}/resolve/main/"
                f"data/stocks/1m/{first}/{sym}.parquet"
            )
            raw = _http_get_bytes(surl, timeout=45, retries=2)
            if not raw:
                continue
            sdf = pq.read_table(
                io.BytesIO(raw), columns=["ts", "open", "high", "low", "close", "volume"]
            ).to_pandas()
            if sdf.empty:
                continue
            sdf = sdf.rename(columns={"ts": "timestamp_utc"})
            sdf["ticker"] = sym
            sdf["source_priority"] = np.int8(1)
            sdf = sanitize_and_dedupe_1m(sdf)
            sdf = classify_sessions_and_buckets(sdf, "US")
            if sdf.empty:
                continue
            # Partition strictly by exchange session_date year (never UTC year!)
            sdf["_yr"] = sdf["session_date"].astype(str).str.slice(0, 4).astype(int)
            for yr, g in sdf.groupby("_yr"):
                if years is None or int(yr) in years:
                    extra_by_year.setdefault(int(yr), []).append(g.drop(columns=["_yr"]))
            syncster_filled.append(sym)
        if extra_by_year:
            for yr, parts in sorted(extra_by_year.items()):
                ext_df = pd.concat(parts, ignore_index=True)
                tfs_e = aggregate_intraday_timeframes(ext_df, "US")
                micro_e = compute_daily_intraday_microstructure(ext_df, tfs_e["5m"])
                # Append cleanly to year parquets with strict dedupe
                p1m = out_us / "1m" / f"{yr}.parquet"
                cols_1m = [
                    "ticker",
                    "timestamp_utc",
                    "session_date",
                    "session_type",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                ]
                if p1m.exists():
                    # Disjoint-ticker streaming append (~0.2 GiB RAM vs ~30 GiB full concat):
                    # syncster tickers are strictly in missing_us (disjoint from year parquets).
                    pf_old = pq.ParquetFile(p1m)
                    tp_1m = p1m.with_suffix(f".{os.getpid()}.tmp.parquet")
                    ext_tbl = pa.Table.from_pandas(ext_df[cols_1m], preserve_index=False)
                    with pq.ParquetWriter(
                        tp_1m, pf_old.schema_arrow, compression="zstd", compression_level=3
                    ) as wr:
                        for rg_idx in range(pf_old.num_row_groups):
                            wr.write_table(pf_old.read_row_group(rg_idx))
                        if ext_tbl.schema != pf_old.schema_arrow:
                            ext_tbl = ext_tbl.cast(pf_old.schema_arrow)
                        wr.write_table(ext_tbl)
                    os.replace(tp_1m, p1m)
                else:
                    _atomic_write_parquet(ext_df[cols_1m], p1m)
                for tf, tdf in tfs_e.items():
                    ptf = out_us / tf / f"{yr}.parquet"
                    if ptf.exists():
                        pf_tf = pq.ParquetFile(ptf)
                        tp_tf = ptf.with_suffix(f".{os.getpid()}.tmp.parquet")
                        tf_tbl = pa.Table.from_pandas(tdf, preserve_index=False)
                        with pq.ParquetWriter(
                            tp_tf, pf_tf.schema_arrow, compression="zstd", compression_level=3
                        ) as wr:
                            for rg_idx in range(pf_tf.num_row_groups):
                                wr.write_table(pf_tf.read_row_group(rg_idx))
                            if tf_tbl.schema != pf_tf.schema_arrow:
                                tf_tbl = tf_tbl.cast(pf_tf.schema_arrow)
                            wr.write_table(tf_tbl)
                        os.replace(tp_tf, ptf)
                    else:
                        _atomic_write_parquet(tdf, ptf)
                pmic = micro_cache_dir / f"{yr}.parquet"
                if pmic.exists():
                    old_m = pq.read_table(pmic).to_pandas()
                    comb_m = pd.concat([old_m, micro_e], ignore_index=True).drop_duplicates(
                        subset=["ticker", "session_date"], keep="first"
                    )
                    _atomic_write_parquet(comb_m, pmic)
                else:
                    _atomic_write_parquet(micro_e, pmic)
                micro_parts.append(micro_e)
            print(
                f"[US][SYNCSTER-GAPFILL] filled {len(syncster_filled)} tickers: "
                f"{syncster_filled[:15]}",
                flush=True,
            )

    # Build unified 1d / 1mo / 1y anchored on audited prepared-v3.1
    micro_all = pd.concat(micro_parts, ignore_index=True) if micro_parts else pd.DataFrame()
    dmy_stats = build_daily_monthly_yearly(prepared_root, "US", us_tickers, micro_all, out_us)
    return {
        "market": "US",
        "universe_tickers": len(us_tickers),
        "syncster_gapfilled_tickers": syncster_filled,
        "years": year_stats,
        "daily_monthly_yearly": dmy_stats,
    }


def harvest_cn_multiframe_lake(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Stream CN 1m bars for ALL 810/810 China A-shares:
    - Primary (2010-01 .. 2026-08): neigezhu/china-a-share-1min-ohlcv (810/810 = 100%)
    - Early-era supplement (2006-01 .. 2009-12): q1232990/StockChina-Minute-Parquet
      (restored to true unadjusted CNY via `price / factor` and filtering `paused == False`).
    Partitions cleanly by year across 1m, 5m, 15m, 30m, 1h, 4h, 1d, 1mo, 1y.
    """
    cn_tickers = load_universe_tickers(prepared_root, "CN")
    code_to_canon = build_cn_code_map(cn_tickers)
    out_cn = out_dir / "CN"
    raw_cache = out_cn / "_per_stock_cache"
    raw_cache.mkdir(parents=True, exist_ok=True)

    # 1. Discover exact paths in neigezhu (810/810) and q1232990 (274/810 SZ 2005-2009)
    n_meta = json.loads(
        (
            _http_get_bytes(f"https://huggingface.co/api/datasets/{CN_NEIGEZHU_REPO}", timeout=30)
            or b"{}"
        ).decode()
    )
    neige_map: dict[str, str] = {}
    for s in n_meta.get("siblings", []):
        rf = s.get("rfilename", "")
        if rf.endswith(".parquet"):
            code = Path(rf).stem
            if code in code_to_canon:
                neige_map[code] = rf

    q_meta = json.loads(
        (
            _http_get_bytes(f"https://huggingface.co/api/datasets/{CN_Q123_REPO}", timeout=30)
            or b"{}"
        ).decode()
    )
    q123_map: dict[str, str] = {}
    for s in q_meta.get("siblings", []):
        rf = s.get("rfilename", "")
        if rf.endswith(".parquet"):
            code = Path(rf).name.split(".")[0]
            if code in code_to_canon:
                q123_map[code] = rf

    print(
        f"[CN][DISCOVER] universe={len(cn_tickers)} neigezhu={len(neige_map)}/810 "
        f"q1232990_early={len(q123_map)}/810",
        flush=True,
    )

    # 2. Download & normalize per stock cleanly (small footprint, resumable per stock!)
    def _fetch_cn_stock(code: str) -> tuple[str, int]:
        canon = code_to_canon[code]
        dst = raw_cache / f"{canon}.parquet"
        if skip_existing and dst.exists():
            return canon, -1
        parts: list[pd.DataFrame] = []

        # Primary: neigezhu (2010-2026, unadjusted CNY, naive Asia/Shanghai time)
        if code in neige_map:
            url = (
                f"https://huggingface.co/datasets/{CN_NEIGEZHU_REPO}/resolve/main/{neige_map[code]}"
            )
            raw = _http_get_bytes(url, timeout=60, retries=3)
            if raw:
                df = pq.read_table(
                    io.BytesIO(raw), columns=["timestamp", "open", "high", "low", "close", "volume"]
                ).to_pandas()
                if not df.empty:
                    ts = pd.to_datetime(df["timestamp"]).dt.tz_localize(
                        "Asia/Shanghai", ambiguous="NaT", nonexistent="NaT"
                    )
                    df = df.loc[ts.notna()].copy()
                    df["timestamp_utc"] = ts.loc[ts.notna()].dt.tz_convert("UTC")
                    df["ticker"] = canon
                    df["source_priority"] = np.int8(0)
                    parts.append(
                        df[
                            [
                                "ticker",
                                "timestamp_utc",
                                "open",
                                "high",
                                "low",
                                "close",
                                "volume",
                                "source_priority",
                            ]
                        ]
                    )

        # Early-era supplement (< 2010-01-01): q1232990 (divide by factor, drop paused)
        if code in q123_map:
            url_q = f"https://huggingface.co/datasets/{CN_Q123_REPO}/resolve/main/{q123_map[code]}"
            raw_q = _http_get_bytes(url_q, timeout=60, retries=3)
            if raw_q:
                dfq = pq.read_table(
                    io.BytesIO(raw_q),
                    columns=[
                        "datetime",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "paused",
                        "factor",
                    ],
                ).to_pandas()
                if not dfq.empty:
                    dt_str = dfq["datetime"].astype(str)
                    early_mask = (dt_str >= "2006-01-01") & (dt_str < "2010-01-01")
                    if "paused" in dfq.columns:
                        early_mask &= ~dfq["paused"].fillna(False).astype(bool)
                    dfq = dfq.loc[early_mask].copy()
                    if not dfq.empty:
                        fac = pd.to_numeric(dfq["factor"], errors="coerce").to_numpy(
                            dtype=np.float64
                        )
                        ok_f = np.isfinite(fac) & (fac > 0.0)
                        dfq = dfq.loc[ok_f].copy()
                        fac = fac[ok_f]
                        if not dfq.empty:
                            for c in ("open", "high", "low", "close"):
                                dfq[c] = (
                                    pd.to_numeric(dfq[c], errors="coerce").to_numpy(
                                        dtype=np.float64
                                    )
                                    / fac
                                )
                            dfq["volume"] = (
                                pd.to_numeric(dfq["volume"], errors="coerce").to_numpy(
                                    dtype=np.float64
                                )
                                * fac
                            )
                            ts_q = pd.to_datetime(dfq["datetime"]).dt.tz_localize(
                                "Asia/Shanghai", ambiguous="NaT", nonexistent="NaT"
                            )
                            dfq = dfq.loc[ts_q.notna()].copy()
                            dfq["timestamp_utc"] = ts_q.loc[ts_q.notna()].dt.tz_convert("UTC")
                            dfq["ticker"] = canon
                            dfq["source_priority"] = np.int8(1)
                            parts.append(
                                dfq[
                                    [
                                        "ticker",
                                        "timestamp_utc",
                                        "open",
                                        "high",
                                        "low",
                                        "close",
                                        "volume",
                                        "source_priority",
                                    ]
                                ]
                            )

        if not parts:
            return canon, 0
        comb = sanitize_and_dedupe_1m(pd.concat(parts, ignore_index=True))
        comb = classify_sessions_and_buckets(comb, "CN")
        cols_1m = [
            "ticker",
            "timestamp_utc",
            "session_date",
            "session_type",
            "rth_minute_idx",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
        _atomic_write_parquet(comb[cols_1m], dst)
        return canon, int(len(comb))

    t0_dl = time.time()
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_cn_stock, code): code for code in sorted(code_to_canon)}
        for fut in as_completed(futs):
            _canon, nrows = fut.result()
            done_cnt += 1
            if done_cnt % 100 == 0 or done_cnt == len(code_to_canon):
                print(
                    f"[CN][FETCH] {done_cnt}/{len(code_to_canon)} stocks cached "
                    f"(elapsed={time.time() - t0_dl:.1f}s)",
                    flush=True,
                )

    # 3. Partition cleanly by year (2006..2026) and aggregate 5m..4h + daily micro
    stock_files = sorted(raw_cache.glob("*.parquet"))
    year_stats: dict[str, Any] = {}
    micro_parts: list[pd.DataFrame] = []
    micro_cache_dir = out_cn / "_micro_by_year"
    micro_cache_dir.mkdir(parents=True, exist_ok=True)

    for yr in range(2006, 2027):
        done_marker = out_cn / "1m" / f"{yr}.parquet"
        micro_path = micro_cache_dir / f"{yr}.parquet"
        if (
            skip_existing
            and done_marker.exists()
            and micro_path.exists()
            and all((out_cn / tf / f"{yr}.parquet").exists() for tf in INTRADAY_TIMEFRAMES)
        ):
            micro_parts.append(pq.read_table(micro_path).to_pandas())
            continue

        t_yr = time.time()
        y_lo = f"{yr}-01-01"
        y_hi = f"{yr}-12-31"
        yr_frames: list[pd.DataFrame] = []
        for sf in stock_files:
            tbl = pq.read_table(
                sf,
                filters=[("session_date", ">=", y_lo), ("session_date", "<=", y_hi)],
            )
            if tbl.num_rows > 0:
                yr_frames.append(tbl.to_pandas())
        if not yr_frames:
            continue
        df_y = pd.concat(yr_frames, ignore_index=True)
        del yr_frames
        cols_1m_out = [
            "ticker",
            "timestamp_utc",
            "session_date",
            "session_type",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]
        _atomic_write_parquet(df_y[cols_1m_out], done_marker)
        tfs = aggregate_intraday_timeframes(df_y, "CN")
        for tf, tdf in tfs.items():
            _atomic_write_parquet(tdf, out_cn / tf / f"{yr}.parquet")
        micro_y = compute_daily_intraday_microstructure(df_y, tfs["5m"])
        _atomic_write_parquet(micro_y, micro_path)
        micro_parts.append(micro_y)
        year_stats[str(yr)] = {
            "rows_1m": int(len(df_y)),
            "unique_tickers": int(df_y["ticker"].nunique()),
            "rows_5m": int(len(tfs["5m"])),
            "rows_1h": int(len(tfs["1h"])),
            "daily_micro_rows": int(len(micro_y)),
            "wall_s": round(time.time() - t_yr, 1),
        }
        print(
            f"[CN][YEAR-DONE] year={yr} tickers={df_y['ticker'].nunique():,} 1m={len(df_y):,} "
            f"5m={len(tfs['5m']):,} 1h={len(tfs['1h']):,} wall={time.time() - t_yr:.1f}s",
            flush=True,
        )
        del df_y, tfs

    micro_all = pd.concat(micro_parts, ignore_index=True) if micro_parts else pd.DataFrame()
    dmy_stats = build_daily_monthly_yearly(prepared_root, "CN", cn_tickers, micro_all, out_cn)
    return {
        "market": "CN",
        "universe_tickers": len(cn_tickers),
        "neigezhu_matched": len(neige_map),
        "q1232990_early_matched": len(q123_map),
        "years": year_stats,
        "daily_monthly_yearly": dmy_stats,
    }


def write_lake_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "zero_synthetic_policy": True,
        "sources": {
            "US_1m_primary": US_MITO_REPO,
            "US_1m_gapfill": US_SYNCSTER_REPO,
            "CN_1m_primary": CN_NEIGEZHU_REPO,
            "CN_1m_early_2006_2009": CN_Q123_REPO,
            "US_macro_factors": "Kenneth French Official Data Library (Dartmouth)",
            "audited_daily_anchor": "prepared-v3.1 (read-only)",
        },
        "timeframes": ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1mo", "1y"],
        **payload,
    }
    raw_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    dst = out_dir / "manifest.json"
    _atomic_write_json(manifest, dst)
    return dst
