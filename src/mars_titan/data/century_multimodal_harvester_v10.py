"""Century Multimodal Historical Harvester (1926-1999 US & 1990-2005 CN, v10).

Downloads and organizes 100% real, zero-synthetic pre-2000 historical data across
all available modalities with STRICT era separation at the 2000-01-01 (US) and
2006-01-01 (CN) boundaries:

1. US Zero-Survivorship-Bias CRSP Portfolios & Factors (1926-2026, Kenneth French):
   - FF3 daily & monthly (1926-07-01+), FF5 (1963+), Momentum (1926-11+),
     ST Reversal (1926-01-26+), LT Reversal (1930-03-20+),
     49 Industry Portfolios daily & monthly (1926-07-01+),
     25 Size x Book-to-Market Portfolios daily & monthly (1926-07-01+),
     10 Size / 10 B/M / 10 E/P / 10 D/P decile portfolios (1926-1927+).
2. US Century Valuation & Macro (1871-2026 Shiller + 1854-2026 FRED):
   - Shiller ie_data.xls (S&P Composite, Dividends, Earnings, CPI, GS10, CAPE, ECY).
   - FRED century series (USREC 1854, INDPRO 1919, AAA/BAA 1919, TB3MS 1934,
     WTISPLC 1946, CPIAUCSL 1947, UNRATE 1948, GS10 1953, FEDFUNDS 1954, HOUST 1959).
3. Historical News / Geopolitical / Policy Text Indices (1900-2026):
   - Caldara & Iacoviello Geopolitical Risk (GPR) monthly (1900+) & daily (1985+).
   - Baker-Bloom-Davis Economic Policy Uncertainty (EPU) daily & monthly (1985+).
4. Market Indices Pre-2000 (1927-1999 US & 1990-2005 CN):
   - S&P 500 (^GSPC 1927-12-30+), NASDAQ (^IXIC 1971+), 10Y/30Y (^TNX/^TYX 1962+),
     VIX (^VIX 1990+), SSE Composite (000001.SS 1990-12-19+), SZSE Component (399001.SZ).
5. Individual Equities Pre-2000 (explicitly tagged `era="century_pre2000"`):
   - US 1m/5m/15m/30m/1h/4h real exchange tape (1992-01 .. 1999-12 via mito0o852/OHLCV-1m,
     including delisted stocks!).
   - US Daily individual stocks (1962-01-02 .. 1999-12-31 via Yahoo Finance, anchored
     with exact splice ratio at 2000-01-03, honestly marked `survivorship_audited=False`).
   - CN Daily individual stocks (1990-12-19 .. 2005-12-31 via Eastmoney `fqt=0` raw +
     `fqt=2` backward multiplicative adjusted — NEVER `fqt=1` additive negative prices! —
     anchored cleanly to `prepared-v3.1` at 2006-01-04).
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

from mars_titan.data.multiframe_market_harvester_v10 import (
    INTRADAY_TIMEFRAMES,
    US_MITO_REPO,
    aggregate_intraday_timeframes,
    build_us_alias_map,
    classify_sessions_and_buckets,
    compute_daily_intraday_microstructure,
    load_universe_tickers,
    sanitize_and_dedupe_1m,
)

SCHEMA_VERSION = "century_multimodal_lake_v10_0"
USER_AGENT = "MARS-TITAN-Century-Research/10.0 (+https://mba.tuck.dartmouth.edu)"

CENTURY_KF_URLS: dict[str, str] = {
    "ff3_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
    "ff3_monthly_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip",
    "ff5_daily_1963": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "ff5_monthly_1963": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
    "mom_monthly_1927": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
    "st_rev_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_ST_Reversal_Factor_daily_CSV.zip",
    "lt_rev_daily_1930": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_LT_Reversal_Factor_daily_CSV.zip",
    "ind49_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip",
    "ind49_monthly_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip",
    "port25_5x5_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_daily_CSV.zip",
    "port25_5x5_monthly_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/25_Portfolios_5x5_CSV.zip",
    "port_size_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Portfolios_Formed_on_ME_daily_CSV.zip",
    "port_bm_daily_1926": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Portfolios_Formed_on_BE-ME_daily_CSV.zip",
    "port_ep_monthly_1951": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Portfolios_Formed_on_E-P_CSV.zip",
    "port_dp_monthly_1927": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Portfolios_Formed_on_D-P_CSV.zip",
}

CENTURY_FRED_SERIES: tuple[str, ...] = (
    "USREC",  # NBER Recession indicator (1854+)
    "INDPRO",  # Industrial Production (1919+)
    "AAA",  # Moody's Seasoned AAA Corporate Bond Yield (1919+)
    "BAA",  # Moody's Seasoned BAA Corporate Bond Yield (1919+)
    "TB3MS",  # 3-Month Treasury Bill Secondary Market Rate (1934+)
    "WTISPLC",  # Spot Crude Oil Price WTI (1946+)
    "CPIAUCSL",  # Consumer Price Index All Urban (1947+)
    "UNRATE",  # Unemployment Rate (1948+)
    "GS10",  # 10-Year Treasury Constant Maturity (1953+)
    "FEDFUNDS",  # Effective Federal Funds Rate (1954+)
    "HOUST",  # Housing Starts (1959+)
    "DGS10",  # Daily 10-Year Treasury (1962+)
    "DGS2",  # Daily 2-Year Treasury (1976+)
    "DFF",  # Daily Effective Fed Funds (1954+)
    "M2SL",  # M2 Money Stock (1959+)
    "GDP",  # Nominal GDP (1947+)
)

CENTURY_NEWS_INDICES: dict[str, str] = {
    "gpr_daily_1985": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    "gpr_monthly_1900": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
    "epu_daily_1985": "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
    "epu_monthly_1985": "https://www.policyuncertainty.com/media/US_Policy_Uncertainty_Data.xlsx",
}

SHILLER_IE_URL = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls"
)

CENTURY_US_INDICES: dict[str, str] = {
    "SP500": "^GSPC",  # 1927-12-30+
    "NASDAQ": "^IXIC",  # 1971+
    "TNX_10Y": "^TNX",  # 1962+
    "TYX_30Y": "^TYX",  # 1977+
    "IRX_13W": "^IRX",  # 1960+
    "VIX": "^VIX",  # 1990+
    "RUT_2000": "^RUT",  # 1987+
}

CENTURY_CN_INDICES: dict[str, str] = {
    "SSE_COMP": "1.000001",  # 1990-12-19+
    "SZSE_COMP": "0.399001",  # 1991-04-03+
}


def _http_get(url: str, timeout: int = 45, retries: int = 3) -> bytes | None:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 410):
                return None
            last_err = exc
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        if attempt + 1 < retries:
            time.sleep(1.5 * (attempt + 1))
    print(f"[CENTURY][WARN] HTTP failed for {url}: {last_err}", flush=True)
    return None


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, dst)


def parse_kenneth_french_csv_text(text: str) -> pd.DataFrame:
    """Parse first (Value-Weighted) numeric table from a Kenneth French CSV file."""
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
        return pd.DataFrame()
    raw_headers = [c.strip() for c in lines[header_idx].split(",")[1:]]
    # Deduplicate column names cleanly if vendor repeats any
    seen: dict[str, int] = {}
    headers = ["date"]
    for h in raw_headers:
        key = h or "col"
        cnt = seen.get(key, 0)
        seen[key] = cnt + 1
        headers.append(key if cnt == 0 else f"{key}_{cnt}")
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
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=headers)
    for col in headers[1:]:
        vals = pd.to_numeric(df[col], errors="coerce")
        vals = vals.where(vals > -99.0, np.nan)
        df[col] = vals / 100.0
    d0 = str(df["date"].iloc[0])
    if len(d0) == 8:
        df["date"] = (
            df["date"].str.slice(0, 4)
            + "-"
            + df["date"].str.slice(4, 6)
            + "-"
            + df["date"].str.slice(6, 8)
        )
    else:
        df["date"] = df["date"].str.slice(0, 4) + "-" + df["date"].str.slice(4, 6)
    df["era"] = np.where(
        df["date"] < "2000-01-01",
        "century_pre2000",
        np.where(df["date"] < "2024-01-01", "modern_2000_2023", "post2023_holdout"),
    )
    return df


def harvest_century_kenneth_french(out_dir: Path, skip_existing: bool = True) -> dict[str, Any]:
    """Download all 16 official CRSP-backed Kenneth French 1926-2026 datasets."""
    dst_dir = out_dir / "US" / "crsp_portfolios_1926"
    dst_dir.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {}
    for name, url in CENTURY_KF_URLS.items():
        dst = dst_dir / f"{name}.parquet"
        if skip_existing and dst.exists():
            df = pq.read_table(dst).to_pandas()
            stats[name] = {
                "rows": int(len(df)),
                "cols": len(df.columns),
                "min_date": str(df["date"].min()),
                "max_date": str(df["date"].max()),
                "cached": True,
            }
            continue
        raw = _http_get(url, timeout=40)
        if not raw:
            continue
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            text = zf.read(zf.namelist()[0]).decode("latin-1", errors="ignore")
        df = parse_kenneth_french_csv_text(text)
        if df.empty:
            continue
        _atomic_parquet(df, dst)
        stats[name] = {
            "rows": int(len(df)),
            "cols": len(df.columns),
            "min_date": str(df["date"].min()),
            "max_date": str(df["date"].max()),
        }
        print(
            f"[CENTURY][KF] {name}: rows={len(df):,} cols={len(df.columns)} "
            f"{df['date'].min()}..{df['date'].max()}",
            flush=True,
        )
    return stats


def harvest_century_macro_and_news(
    out_dir: Path,
    local_raw_cache: Path | None = None,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Harvest Shiller (1871+), FRED century macro (1854+), GPR (1900+) & EPU (1985+)."""
    macro_dir = out_dir / "US" / "century_macro_1871"
    news_dir = out_dir / "US" / "century_news_1900"
    macro_dir.mkdir(parents=True, exist_ok=True)
    news_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"shiller": {}, "fred": {}, "news_indices": {}}

    # 1. Shiller 1871-2026 official workbook
    shiller_dst = macro_dir / "shiller_ie_data_1871.parquet"
    if skip_existing and shiller_dst.exists():
        sdf = pq.read_table(shiller_dst).to_pandas()
        summary["shiller"] = {
            "rows": int(len(sdf)),
            "min_date": str(sdf["date"].min()),
            "max_date": str(sdf["date"].max()),
            "cached": True,
        }
    else:
        raw_sh = _http_get(SHILLER_IE_URL, timeout=45)
        if raw_sh:
            (macro_dir / "ie_data_raw.xls").write_bytes(raw_sh)
            try:
                raw_df = pd.read_excel(io.BytesIO(raw_sh), sheet_name="Data", skiprows=7)
                raw_df = raw_df.iloc[:, :13].copy()
                raw_df.columns = [
                    "ym_float",
                    "sp_price",
                    "dividend",
                    "earnings",
                    "cpi",
                    "date_fraction",
                    "gs10_rate",
                    "real_price",
                    "real_dividend",
                    "real_tr_price",
                    "real_earnings",
                    "real_tr_scaled_earnings",
                    "cape",
                ]
                ym = pd.to_numeric(raw_df["ym_float"], errors="coerce")
                ok = ym.notna() & (ym >= 1871.0) & (ym < 2100.0)
                sdf = raw_df.loc[ok].copy()
                yr = np.floor(ym.loc[ok].to_numpy()).astype(int)
                mo = np.clip(np.rint((ym.loc[ok].to_numpy() - yr) * 100.0).astype(int), 1, 12)
                sdf["date"] = [f"{y:04d}-{m:02d}" for y, m in zip(yr, mo, strict=False)]
                for col in sdf.columns:
                    if col != "date":
                        sdf[col] = pd.to_numeric(sdf[col], errors="coerce")
                sdf["era"] = np.where(
                    sdf["date"] < "2000-01",
                    "century_pre2000",
                    np.where(sdf["date"] < "2024-01", "modern_2000_2023", "post2023_holdout"),
                )
                _atomic_parquet(sdf, shiller_dst)
                summary["shiller"] = {
                    "rows": int(len(sdf)),
                    "min_date": str(sdf["date"].min()),
                    "max_date": str(sdf["date"].max()),
                }
                print(
                    f"[CENTURY][SHILLER] rows={len(sdf):,} "
                    f"{sdf['date'].min()}..{sdf['date'].max()}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                summary["shiller"] = {"raw_saved": True, "parse_warn": str(exc)}

    # 2. FRED century series (reuse local_raw_cache first if available, then HTTP)
    cached_fred_by_sid: dict[str, Path] = {}
    if local_raw_cache and local_raw_cache.is_dir():
        for mf in local_raw_cache.glob("*.meta.json"):
            try:
                url = json.loads(mf.read_text(encoding="utf-8")).get("url", "")
                if "fredgraph.csv?id=" in url:
                    sid = url.split("fredgraph.csv?id=", 1)[1].split("&")[0].strip()
                    raw_p = mf.with_name(mf.name.replace(".meta.json", ".raw"))
                    if raw_p.exists():
                        cached_fred_by_sid[sid] = raw_p
            except Exception:  # noqa: BLE001
                continue

    for sid in CENTURY_FRED_SERIES:
        dst = macro_dir / f"fred_{sid}.parquet"
        if skip_existing and dst.exists():
            fdf = pq.read_table(dst).to_pandas()
            summary["fred"][sid] = {
                "rows": int(len(fdf)),
                "min_date": str(fdf["date"].min()),
                "max_date": str(fdf["date"].max()),
                "cached": True,
            }
            continue
        raw_bytes: bytes | None = None
        if sid in cached_fred_by_sid:
            raw_bytes = cached_fred_by_sid[sid].read_bytes()
        else:
            raw_bytes = _http_get(
                f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=25, retries=2
            )
        if not raw_bytes:
            continue
        try:
            fdf = pd.read_csv(io.BytesIO(raw_bytes))
            if fdf.shape[1] < 2:
                continue
            fdf.columns = ["date", "value"]
            fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
            fdf["value"] = pd.to_numeric(fdf["value"], errors="coerce")
            fdf = fdf.dropna(subset=["value"]).reset_index(drop=True)
            if fdf.empty:
                continue
            fdf["era"] = np.where(
                fdf["date"] < "2000-01-01",
                "century_pre2000",
                np.where(fdf["date"] < "2024-01-01", "modern_2000_2023", "post2023_holdout"),
            )
            _atomic_parquet(fdf, dst)
            summary["fred"][sid] = {
                "rows": int(len(fdf)),
                "min_date": str(fdf["date"].min()),
                "max_date": str(fdf["date"].max()),
            }
        except Exception as exc:  # noqa: BLE001
            print(f"[CENTURY][FRED] parse warn {sid}: {exc}", flush=True)

    # 3. Historical newspaper-based GPR (1900+) & EPU (1985+)
    for name, url in CENTURY_NEWS_INDICES.items():
        dst = news_dir / f"{name}.parquet"
        if skip_existing and dst.exists():
            ndf = pq.read_table(dst).to_pandas()
            summary["news_indices"][name] = {"rows": int(len(ndf)), "cached": True}
            continue
        raw = _http_get(url, timeout=45, retries=3)
        if not raw:
            continue
        ext = Path(urllib.parse.urlparse(url).path).suffix or ".bin"
        (news_dir / f"{name}_raw{ext}").write_bytes(raw)
        try:
            if ext.lower() == ".csv":
                ndf = pd.read_csv(io.BytesIO(raw))
            else:
                ndf = pd.read_excel(io.BytesIO(raw))
            # Convert mixed object columns safely to string/numeric for clean Parquet
            for col in ndf.columns:
                if ndf[col].dtype == object:
                    num = pd.to_numeric(ndf[col], errors="coerce")
                    if num.notna().sum() >= 0.8 * ndf[col].notna().sum():
                        ndf[col] = num
                    else:
                        ndf[col] = ndf[col].astype(str)
            _atomic_parquet(ndf, dst)
            summary["news_indices"][name] = {"rows": int(len(ndf)), "cols": len(ndf.columns)}
            print(f"[CENTURY][NEWS] {name}: rows={len(ndf):,} cols={len(ndf.columns)}", flush=True)
        except Exception as exc:  # noqa: BLE001
            summary["news_indices"][name] = {"raw_saved": True, "parse_warn": str(exc)}
    return summary


def _fetch_yahoo_pre2000_daily(sym: str) -> pd.DataFrame:
    """Fetch real pre-2000 daily OHLCV + adjclose from Yahoo Finance chart API."""
    enc = urllib.parse.quote(sym, safe="")
    # 1926-01-01 (-1388534400) to 2000-01-15 (947894400) so we get splice overlap in Jan 2000
    yahoo_headers = {"User-Agent": "Mozilla/5.0"}
    raw: bytes | None = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = (
            f"https://{host}/v8/finance/chart/{enc}"
            "?period1=-1388534400&period2=947894400&interval=1d&events=div%2Csplits"
        )
        try:
            req = urllib.request.Request(url, headers=yahoo_headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            if raw:
                break
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
    if not raw:
        return pd.DataFrame()
    try:
        j = json.loads(raw.decode("utf-8"))
        res_list = (j.get("chart") or {}).get("result") or []
        if not res_list:
            return pd.DataFrame()
        res = res_list[0]
        ts = res.get("timestamp") or []
        if not ts:
            return pd.DataFrame()
        q = (res.get("indicators") or {}).get("quote", [{}])[0]
        adj_l = (res.get("indicators") or {}).get("adjclose", [{}])
        adj = adj_l[0].get("adjclose") if adj_l else None
        dates = [datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%d") for t in ts]
        df = pd.DataFrame(
            {
                "ticker": sym,
                "session_date": dates,
                "open": pd.to_numeric(pd.Series(q.get("open")), errors="coerce"),
                "high": pd.to_numeric(pd.Series(q.get("high")), errors="coerce"),
                "low": pd.to_numeric(pd.Series(q.get("low")), errors="coerce"),
                "close": pd.to_numeric(pd.Series(q.get("close")), errors="coerce"),
                "adj_close": pd.to_numeric(pd.Series(adj), errors="coerce")
                if adj is not None
                else pd.to_numeric(pd.Series(q.get("close")), errors="coerce"),
                "volume": pd.to_numeric(pd.Series(q.get("volume")), errors="coerce").fillna(0.0),
            }
        )
        df = df.dropna(subset=["close"])
        df = df.loc[df["close"] > 0.0].copy()
        df = df.drop_duplicates(subset=["session_date"], keep="last").sort_values("session_date")
        return df.reset_index(drop=True)
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _fetch_eastmoney_cn_pre2006_daily(secid: str, canon: str) -> pd.DataFrame:
    """Fetch CN 1990-12-19 .. 2006-01-20 daily OHLCV using fqt=0 (raw) + fqt=2 (bwd adj).

    NEVER uses fqt=1 (Eastmoney additive forward adjustment produces negative prices!).
    """
    base = (
        f"https://push2his.eastmoney.com/api/qt/stock/kline/get?secid={secid}"
        "&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57"
        "&klt=101&beg=19900101&end=20060120&lmt=10000"
    )
    r0 = _http_get(base + "&fqt=0", timeout=20, retries=2)
    r2 = _http_get(base + "&fqt=2", timeout=20, retries=2)
    if not r0 or not r2:
        return pd.DataFrame()
    try:
        k0 = (json.loads(r0.decode()).get("data") or {}).get("klines") or []
        k2 = (json.loads(r2.decode()).get("data") or {}).get("klines") or []
        if not k0 or not k2:
            return pd.DataFrame()
        rows0 = [x.split(",") for x in k0]
        rows2 = [x.split(",") for x in k2]
        df0 = pd.DataFrame(
            rows0,
            columns=[
                "session_date",
                "raw_open",
                "raw_close",
                "raw_high",
                "raw_low",
                "volume",
                "amount",
            ],
        )
        df2 = pd.DataFrame(
            rows2,
            columns=["session_date", "bwd_open", "bwd_close", "bwd_high", "bwd_low", "_v2", "_a2"],
        )
        m = df0.merge(
            df2[["session_date", "bwd_open", "bwd_high", "bwd_low", "bwd_close"]],
            on="session_date",
            how="inner",
        )
        for c in (
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "bwd_open",
            "bwd_high",
            "bwd_low",
            "bwd_close",
            "volume",
            "amount",
        ):
            m[c] = pd.to_numeric(m[c], errors="coerce")
        ok = (m["raw_close"] > 0.0) & (m["bwd_close"] > 0.0) & (m["raw_high"] >= m["raw_low"])
        m = m.loc[ok].copy()
        if m.empty:
            return pd.DataFrame()
        m["ticker"] = canon
        m["era"] = np.where(m["session_date"] < "2006-01-01", "century_pre2006", "modern_overlap")
        return (
            m.sort_values("session_date")
            .drop_duplicates(subset=["session_date"])
            .reset_index(drop=True)
        )
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def harvest_century_indices(out_dir: Path, skip_existing: bool = True) -> dict[str, Any]:
    """Harvest US indices back to 1927-12-30 (^GSPC) and CN indices back to 1990-12-19."""
    idx_us = out_dir / "US" / "century_indices_1927"
    idx_cn = out_dir / "CN" / "century_indices_1990"
    idx_us.mkdir(parents=True, exist_ok=True)
    idx_cn.mkdir(parents=True, exist_ok=True)
    stats: dict[str, Any] = {"US": {}, "CN": {}}

    for label, sym in CENTURY_US_INDICES.items():
        dst = idx_us / f"{label}.parquet"
        if skip_existing and dst.exists():
            df = pq.read_table(dst).to_pandas()
            stats["US"][label] = {
                "rows": int(len(df)),
                "min_date": str(df["session_date"].min()),
                "cached": True,
            }
            continue
        df = _fetch_yahoo_pre2000_daily(sym)
        if not df.empty:
            df = df.loc[df["session_date"] < "2000-01-01"].copy()
            df["era"] = "century_pre2000"
            _atomic_parquet(df, dst)
            stats["US"][label] = {
                "rows": int(len(df)),
                "min_date": str(df["session_date"].min()),
                "max_date": str(df["session_date"].max()),
            }
            print(
                f"[CENTURY][IDX-US] {label} ({sym}): rows={len(df):,} "
                f"{df['session_date'].min()}..{df['session_date'].max()}",
                flush=True,
            )

    for label, secid in CENTURY_CN_INDICES.items():
        dst = idx_cn / f"{label}.parquet"
        if skip_existing and dst.exists():
            df = pq.read_table(dst).to_pandas()
            stats["CN"][label] = {
                "rows": int(len(df)),
                "min_date": str(df["session_date"].min()),
                "cached": True,
            }
            continue
        df = _fetch_eastmoney_cn_pre2006_daily(secid, label)
        if not df.empty:
            df = df.loc[df["session_date"] < "2006-01-01"].copy()
            _atomic_parquet(df, dst)
            stats["CN"][label] = {
                "rows": int(len(df)),
                "min_date": str(df["session_date"].min()),
                "max_date": str(df["session_date"].max()),
            }
            print(
                f"[CENTURY][IDX-CN] {label}: rows={len(df):,} "
                f"{df['session_date'].min()}..{df['session_date'].max()}",
                flush=True,
            )
    return stats


def harvest_us_intraday_1992_1999(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 3,
) -> dict[str, Any]:
    """Harvest ALL 1992-1999 real US 1m/5m/15m/30m/1h/4h bars from mito0o852/OHLCV-1m.

    Stores ALL real tape tickers present in 1992-1999 (NOT limited to 2000+ survivors!)
    so delisted 1990s stocks are preserved cleanly for survivorship-free pre-2000 training,
    and flags `in_modern_us_universe` for seamless alignment at the 2000-01-01 cut!
    """
    us_tickers = load_universe_tickers(prepared_root, "US")
    alias_map = build_us_alias_map(us_tickers)
    out_pre = out_dir / "US" / "intraday_1992_1999"
    api_raw = _http_get(f"https://huggingface.co/api/datasets/{US_MITO_REPO}", timeout=30)
    if not api_raw:
        return {"error": "unreachable"}
    meta = json.loads(api_raw.decode("utf-8"))
    by_year: dict[int, list[str]] = {}
    for sib in meta.get("siblings", []):
        rf = sib.get("rfilename", "")
        if rf.startswith("data/ohlcv_") and rf.endswith(".parquet"):
            ym = rf.replace("data/ohlcv_", "").replace(".parquet", "")
            yr = int(ym.split("-")[0])
            if 1992 <= yr <= 1999:
                by_year.setdefault(yr, []).append(rf)

    year_stats: dict[str, Any] = {}
    for yr in sorted(by_year):
        p1m = out_pre / "1m" / f"{yr}.parquet"
        pmic = out_pre / "1d_micro" / f"{yr}.parquet"
        if (
            skip_existing
            and p1m.exists()
            and pmic.exists()
            and all((out_pre / tf / f"{yr}.parquet").exists() for tf in INTRADAY_TIMEFRAMES)
        ):
            print(f"[CENTURY][US-1M][SKIP-DONE] year={yr}", flush=True)
            continue
        t0 = time.time()

        def _fetch_m(rf: str) -> pd.DataFrame:
            url = f"https://huggingface.co/datasets/{US_MITO_REPO}/resolve/main/{rf}"
            raw = _http_get(url, timeout=90, retries=3)
            if not raw:
                return pd.DataFrame()
            df = pq.read_table(
                io.BytesIO(raw),
                columns=["timestamp", "ticker", "open", "high", "low", "close", "volume"],
            ).to_pandas()
            if df.empty:
                return df
            t_up = df["ticker"].astype(str).str.upper()
            df["ticker"] = t_up.map(lambda s: alias_map.get(s, s))
            df["in_modern_us_universe"] = t_up.isin(alias_map)
            df = df.rename(columns={"timestamp": "timestamp_utc"})
            df["source_priority"] = np.int8(0)
            return df

        parts: list[pd.DataFrame] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_fetch_m, rf): rf for rf in sorted(by_year[yr])}
            for fut in as_completed(futs):
                mdf = fut.result()
                if not mdf.empty:
                    parts.append(mdf)
        if not parts:
            continue
        df_y = sanitize_and_dedupe_1m(pd.concat(parts, ignore_index=True))
        del parts
        df_y = classify_sessions_and_buckets(df_y, "US")
        df_y = df_y.loc[df_y["session_date"] < "2000-01-01"].copy()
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
        _atomic_parquet(df_y[cols_1m], p1m)
        tfs = aggregate_intraday_timeframes(df_y, "US")
        for tf, tdf in tfs.items():
            _atomic_parquet(tdf, out_pre / tf / f"{yr}.parquet")
        mic = compute_daily_intraday_microstructure(df_y, tfs["5m"])
        mic["era"] = "century_pre2000"
        _atomic_parquet(mic, pmic)
        year_stats[str(yr)] = {
            "rows_1m": int(len(df_y)),
            "unique_tickers_all_tape": int(df_y["ticker"].nunique()),
            "rows_5m": int(len(tfs["5m"])),
            "daily_micro_rows": int(len(mic)),
            "wall_s": round(time.time() - t0, 1),
        }
        print(
            f"[CENTURY][US-1M][DONE] year={yr} all_tickers={df_y['ticker'].nunique():,} "
            f"1m={len(df_y):,} 5m={len(tfs['5m']):,} wall={time.time() - t0:.1f}s",
            flush=True,
        )
        del df_y, tfs
    return year_stats


def harvest_cn_daily_1990_2005(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Download real CN 1990-12-19 .. 2005-12-31 daily OHLCV for ALL 810 CN A-shares
    that were listed prior to 2006, using strictly positive fqt=0 + fqt=2 and exact
    multiplicative splice alignment to `prepared-v3.1` on the first 2006 trading day.
    """
    cn_tickers = load_universe_tickers(prepared_root, "CN")
    dst_all = out_dir / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_daily.parquet"
    if skip_existing and dst_all.exists():
        df = pq.read_table(dst_all).to_pandas()
        return {
            "rows": int(len(df)),
            "unique_tickers": int(df["ticker"].nunique()),
            "min_date": str(df["session_date"].min()),
            "max_date": str(df["session_date"].max()),
            "cached": True,
        }

    def _one_cn(canon: str) -> pd.DataFrame:
        code, exch = canon.split(".")
        mkt_id = "1" if exch == "SS" else "0"
        df = _fetch_eastmoney_cn_pre2006_daily(f"{mkt_id}.{code}", canon)
        if df.empty:
            return df
        # Compute exact splice ratio against prepared-v3.1 first 2006 close if overlap exists
        pp = prepared_root / "CN" / canon / "prices.parquet"
        splice_ratio = np.nan
        if pp.exists():
            p0 = pq.read_table(pp, columns=["session", "close"]).to_pandas().head(10)
            p0["session_date"] = pd.to_datetime(p0["session"]).dt.strftime("%Y-%m-%d")
            ov = df.merge(p0[["session_date", "close"]], on="session_date", how="inner")
            if not ov.empty and float(ov["bwd_close"].iloc[0]) > 0.0:
                splice_ratio = float(ov["close"].iloc[0]) / float(ov["bwd_close"].iloc[0])
        pre = df.loc[df["session_date"] < "2006-01-01"].copy()
        if pre.empty:
            return pre
        pre["splice_to_v31_factor"] = splice_ratio
        if np.isfinite(splice_ratio) and splice_ratio > 0.0:
            for c in ("open", "high", "low", "close"):
                pre[f"adj_{c}"] = pre[f"bwd_{c}"] * splice_ratio
        else:
            for c in ("open", "high", "low", "close"):
                pre[f"adj_{c}"] = pre[f"bwd_{c}"]
        pre["era"] = "century_pre2006"
        pre["survivorship_audited"] = False
        return pre

    frames: list[pd.DataFrame] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one_cn, sym): sym for sym in cn_tickers}
        for fut in as_completed(futs):
            res = fut.result()
            if not res.empty:
                frames.append(res)
            done += 1
            if done % 200 == 0 or done == len(cn_tickers):
                print(
                    f"[CENTURY][CN-1990] {done}/{len(cn_tickers)} queried, "
                    f"pre2006_found={len(frames)}",
                    flush=True,
                )
    if not frames:
        return {"rows": 0, "unique_tickers": 0}
    comb = pd.concat(frames, ignore_index=True).sort_values(["ticker", "session_date"])
    _atomic_parquet(comb, dst_all)
    # Also write monthly & yearly pre-2006 rollups
    comb["year_month"] = comb["session_date"].str.slice(0, 7)
    comb["year"] = comb["session_date"].str.slice(0, 4).astype(np.int16)
    m_df = (
        comb.groupby(["ticker", "year_month"], sort=True)
        .agg(
            open=("adj_open", "first"),
            high=("adj_high", "max"),
            low=("adj_low", "min"),
            close=("adj_close", "last"),
            volume=("volume", "sum"),
            n_days=("adj_close", "size"),
        )
        .reset_index()
    )
    y_df = (
        comb.groupby(["ticker", "year"], sort=True)
        .agg(
            open=("adj_open", "first"),
            high=("adj_high", "max"),
            low=("adj_low", "min"),
            close=("adj_close", "last"),
            volume=("volume", "sum"),
            n_days=("adj_close", "size"),
        )
        .reset_index()
    )
    _atomic_parquet(
        m_df, out_dir / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_monthly.parquet"
    )
    _atomic_parquet(
        y_df, out_dir / "CN" / "century_daily_1990_2005" / "all_cn_pre2006_yearly.parquet"
    )
    return {
        "rows": int(len(comb)),
        "unique_tickers": int(comb["ticker"].nunique()),
        "min_date": str(comb["session_date"].min()),
        "max_date": str(comb["session_date"].max()),
        "monthly_rows": int(len(m_df)),
        "yearly_rows": int(len(y_df)),
    }


def harvest_us_daily_1962_1999(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Download real pre-2000 (1962-1999) daily OHLCV for every US stock in our
    universe that already existed in Jan 2000 (explicitly tagged `era="century_pre2000"`
    and `survivorship_audited=False`), spliced cleanly to `prepared-v3.1` at 2000-01-03.
    """
    dst_all = out_dir / "US" / "century_daily_1962_1999" / "all_us_pre2000_daily.parquet"
    if skip_existing and dst_all.exists():
        df = pq.read_table(dst_all).to_pandas()
        return {
            "rows": int(len(df)),
            "unique_tickers": int(df["ticker"].nunique()),
            "min_date": str(df["session_date"].min()),
            "max_date": str(df["session_date"].max()),
            "cached": True,
        }

    us_tickers = load_universe_tickers(prepared_root, "US")
    # Identify stocks already active in Jan 2000 so we don't waste requests on post-2000 IPOs
    early_us: list[str] = []
    for sym in us_tickers:
        pp = prepared_root / "US" / sym / "prices.parquet"
        if not pp.exists():
            continue
        tbl = pq.read_table(pp, columns=["session"])
        if tbl.num_rows > 0 and str(tbl.column("session")[0].as_py()) <= "2000-02-01":
            early_us.append(sym)
    print(
        f"[CENTURY][US-1962] querying {len(early_us)} US stocks active in Jan 2000...", flush=True
    )

    def _one_us(sym: str) -> pd.DataFrame:
        df = _fetch_yahoo_pre2000_daily(sym)
        if df.empty:
            return df
        pp = prepared_root / "US" / sym / "prices.parquet"
        splice_ratio = np.nan
        if pp.exists():
            p0 = pq.read_table(pp, columns=["session", "close"]).to_pandas().head(10)
            p0["session_date"] = pd.to_datetime(p0["session"]).dt.strftime("%Y-%m-%d")
            ov = df.merge(
                p0[["session_date", "close"]].rename(columns={"close": "v31_close"}),
                on="session_date",
                how="inner",
            )
            if not ov.empty and float(ov["adj_close"].iloc[0]) > 0.0:
                splice_ratio = float(ov["v31_close"].iloc[0]) / float(ov["adj_close"].iloc[0])
        pre = df.loc[df["session_date"] < "2000-01-01"].copy()
        if pre.empty:
            return pre
        scale = pre["adj_close"] / pre["close"]
        pre["splice_to_v31_factor"] = splice_ratio
        mult = splice_ratio if (np.isfinite(splice_ratio) and splice_ratio > 0.0) else 1.0
        for c in ("open", "high", "low", "close"):
            pre[f"adj_{c}"] = pre[c] * scale * mult
        pre["era"] = "century_pre2000"
        pre["survivorship_audited"] = False
        return pre

    frames: list[pd.DataFrame] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_one_us, sym): sym for sym in early_us}
        for fut in as_completed(futs):
            res = fut.result()
            if not res.empty:
                frames.append(res)
            done += 1
            if done % 200 == 0 or done == len(early_us):
                print(
                    f"[CENTURY][US-1962] {done}/{len(early_us)} queried, "
                    f"pre2000_found={len(frames)}",
                    flush=True,
                )
    if not frames:
        return {"rows": 0, "unique_tickers": 0}
    comb = pd.concat(frames, ignore_index=True).sort_values(["ticker", "session_date"])
    _atomic_parquet(comb, dst_all)
    comb["year_month"] = comb["session_date"].str.slice(0, 7)
    comb["year"] = comb["session_date"].str.slice(0, 4).astype(np.int16)
    m_df = (
        comb.groupby(["ticker", "year_month"], sort=True)
        .agg(
            open=("adj_open", "first"),
            high=("adj_high", "max"),
            low=("adj_low", "min"),
            close=("adj_close", "last"),
            volume=("volume", "sum"),
            n_days=("adj_close", "size"),
        )
        .reset_index()
    )
    y_df = (
        comb.groupby(["ticker", "year"], sort=True)
        .agg(
            open=("adj_open", "first"),
            high=("adj_high", "max"),
            low=("adj_low", "min"),
            close=("adj_close", "last"),
            volume=("volume", "sum"),
            n_days=("adj_close", "size"),
        )
        .reset_index()
    )
    _atomic_parquet(
        m_df, out_dir / "US" / "century_daily_1962_1999" / "all_us_pre2000_monthly.parquet"
    )
    _atomic_parquet(
        y_df, out_dir / "US" / "century_daily_1962_1999" / "all_us_pre2000_yearly.parquet"
    )
    return {
        "rows": int(len(comb)),
        "unique_tickers": int(comb["ticker"].nunique()),
        "min_date": str(comb["session_date"].min()),
        "max_date": str(comb["session_date"].max()),
        "monthly_rows": int(len(m_df)),
        "yearly_rows": int(len(y_df)),
    }


def write_century_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "zero_synthetic_policy": True,
        "era_cut_policy": {
            "US_century_pre2000": "1926-01-01 .. 1999-12-31",
            "US_modern_audited": "2000-01-01 .. 2023-12-31",
            "CN_century_pre2006": "1990-12-19 .. 2005-12-31",
            "CN_modern_audited": "2006-01-01 .. 2023-12-31",
            "holdout_post2023": ">= 2024-01-01 (quarantined)",
        },
        **payload,
    }
    raw = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    dst = out_dir / "century_manifest.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, dst)
    return dst
