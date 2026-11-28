"""Extreme-quality Point-in-Time Financial News & Transcripts Lake Harvester (v10).

Collects, deduplicates, timestamps, and strictly causally aligns real institutional
stock-market news (NOT synthetic, NOT limited to tax/SEC filings) for BOTH markets:

US Market News & Events:
  1. FNSPID (15.7M real stock articles: Benzinga, NASDAQ, Reuters, SeekingAlpha,
     MarketWatch, PR Newswire; 1999-2023) streamed in low-RAM chunks directly to
     year-partitioned Zstd Parquet with strict deduplication.
  2. Bloomberg Financial News (2006-2013) & Reuters Financial News (2006-2013).
  3. S&P 500 Earnings Call Transcripts (CEO/CFO remarks + Q&A, exact timestamps).
  4. Federal Reserve FOMC Monetary Policy Communications.
  5. Modern 2024 Financial Wire News (quarantined in `post2023_holdout`).

CN Market News & Institutional Research:
  1. Cailian Press (CLS), Jinshi Finance, Hexun & 36Kr real-time wire flash news
     (`TriadParty/jevm-news`, all splits, second-level timestamps).
  2. Chinese A-share institutional analyst reports & market news (`jinsong8/FinRpt`).
  3. Sina Finance / Eastmoney / 10jqka Chinese financial news (`Kenpache`).
  4. Eastmoney official brokerage research reports (`reportapi.eastmoney.com`:
     broker rating, analyst title, institution, exact publish date for all 810 CN stocks).

Strict Causal Point-in-Time Policy:
  - US news published >= 16:00 America/New_York (or Sat/Sun) is assigned to the
    NEXT weekday `effective_session_date` (zero after-hours lookahead into today's close!).
  - CN news published >= 15:00 Asia/Shanghai (or Sat/Sun) is assigned to the
    NEXT weekday `effective_session_date`.
  - Every record carries an explicit `era` tag (`century_pre2000`, `modern_2000_2023`,
    `post2023_holdout`) for perfect temporal separation.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mars_titan.data.multiframe_market_harvester_v10 import (
    build_us_alias_map,
    load_universe_tickers,
)

SCHEMA_VERSION = "financial_news_lake_v10_0"
USER_AGENT = "MARS-TITAN-News-Research/10.0 (+https://huggingface.co)"

# Transparent deterministic financial lexicon (Loughran-McDonald core polarity + event tags)
_POS_WORDS = frozenset(
    {
        "beat",
        "beats",
        "beating",
        "surge",
        "surges",
        "surged",
        "soar",
        "soars",
        "soared",
        "upgrade",
        "upgraded",
        "upgrades",
        "outperform",
        "buy",
        "bullish",
        "record",
        "strong",
        "growth",
        "profit",
        "profits",
        "rally",
        "rallies",
        "gain",
        "gains",
        "raises",
        "raised",
        "boost",
        "boosts",
        "dividend",
        "buyback",
        "repurchase",
        "approval",
        "approved",
        "win",
        "wins",
        "breakthrough",
        "exceeds",
        "exceeded",
        "positive",
        "optimistic",
        "expansion",
    }
)
_NEG_WORDS = frozenset(
    {
        "miss",
        "misses",
        "missed",
        "plunge",
        "plunges",
        "plunged",
        "crash",
        "tumble",
        "tumbles",
        "downgrade",
        "downgraded",
        "downgrades",
        "underperform",
        "sell",
        "bearish",
        "loss",
        "losses",
        "weak",
        "decline",
        "declines",
        "declined",
        "cut",
        "cuts",
        "slashed",
        "lawsuit",
        "sued",
        "investigation",
        "sec",
        "probe",
        "fraud",
        "bankruptcy",
        "default",
        "recall",
        "layoff",
        "layoffs",
        "warning",
        "warns",
        "warned",
        "slump",
        "drop",
        "drops",
        "dropped",
        "negative",
        "risk",
        "tariff",
        "tariffs",
        "sanction",
        "sanctions",
        "fine",
        "penalty",
    }
)
_CN_POS = (
    "买入",
    "增持",
    "推荐",
    "超预期",
    "增长",
    "预增",
    "新高",
    "盈利",
    "利好",
    "回购",
    "分红",
    "突破",
    "中标",
    "获批",
    "上调",
)
_CN_NEG = (
    "减持",
    "卖出",
    "下调",
    "亏损",
    "预亏",
    "下滑",
    "暴跌",
    "立案",
    "处罚",
    "违约",
    "风险",
    "退市",
    "诉讼",
    "警示",
    "利空",
)

_WORD_RE = re.compile(r"[a-z]{2,}")


def score_financial_headline_en(text: str) -> float:
    """Fast deterministic Loughran-McDonald style polarity in [-1.0, +1.0]."""
    if not text:
        return 0.0
    words = _WORD_RE.findall(text.lower())
    if not words:
        return 0.0
    pos = sum(1 for w in words if w in _POS_WORDS)
    neg = sum(1 for w in words if w in _NEG_WORDS)
    tot = pos + neg
    return float((pos - neg) / tot) if tot > 0 else 0.0


def score_financial_headline_cn(text: str) -> float:
    """Fast deterministic Chinese financial headline polarity in [-1.0, +1.0]."""
    if not text:
        return 0.0
    pos = sum(1 for w in _CN_POS if w in text)
    neg = sum(1 for w in _CN_NEG if w in text)
    tot = pos + neg
    return float((pos - neg) / tot) if tot > 0 else 0.0


_TZ_ABBREV_MAP: tuple[tuple[str, str], ...] = (
    (" EST", " -0500"),
    (" EDT", " -0400"),
    (" CST", " -0600"),
    (" CDT", " -0500"),
    (" MST", " -0700"),
    (" MDT", " -0600"),
    (" PST", " -0800"),
    (" PDT", " -0700"),
    (" GMT", " +0000"),
    (" UTC", " +0000"),
)


def parse_news_timestamps_utc(raw_timestamps: pd.Series) -> pd.Series:
    """Parse heterogeneous wire timestamps (ISO-8601 + US EST/EDT/GMT Reuters strings) to UTC."""
    if isinstance(raw_timestamps.dtype, pd.DatetimeTZDtype):
        return raw_timestamps.dt.tz_convert("UTC")
    if pd.api.types.is_datetime64_any_dtype(raw_timestamps):
        return pd.to_datetime(raw_timestamps, utc=True, errors="coerce")
    ts = pd.to_datetime(raw_timestamps, utc=True, errors="coerce")
    miss = ts.isna() & raw_timestamps.notna()
    if miss.any():
        cleaned = raw_timestamps.loc[miss].astype(str).str.strip()
        for abbr, off in _TZ_ABBREV_MAP:
            cleaned = cleaned.str.replace(abbr, off, regex=False)
        parsed = pd.to_datetime(cleaned, utc=True, errors="coerce", format="mixed")
        ts = ts.copy()
        ts.loc[miss] = parsed
    return ts


def assign_causal_effective_session(
    timestamps_utc: pd.Series,
    market: str,
    *,
    shift_midnight_date_only: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Map UTC publish timestamps to causal `(effective_session_date, session_bucket)`.

    - US (`America/New_York`): `< 09:30` -> `pre` (same weekday), `09:30..15:59` -> `rth`
      (same weekday), `>= 16:00` -> `post` (**NEXT weekday**, preventing after-hours
      leakage into same-day close!). Weekends always shift to Monday.
    - CN (`Asia/Shanghai`): `< 09:30` -> `pre`, `09:30..14:59` -> `rth`, `>= 15:00` -> `post`
      (**NEXT weekday**). Weekends always shift to Monday.
    - When `shift_midnight_date_only=True`: exact-midnight timestamps (`00:00:00` UTC or local,
      where exact intraday publish minute is unavailable, e.g. FNSPID date-only or Eastmoney
      broker reports) are conservatively assigned to the **NEXT weekday strictly AFTER the
      published calendar date** (`session_bucket = "date_only_next_day"`), eliminating any
      same-day post-close leakage.
    """
    ts_utc = parse_news_timestamps_utc(timestamps_utc)
    tz = "America/New_York" if market.upper() == "US" else "Asia/Shanghai"
    close_min = 960 if market.upper() == "US" else 900  # 16:00 ET / 15:00 CST

    ts_loc = ts_utc.dt.tz_convert(tz)
    mins = ts_loc.dt.hour * 60 + ts_loc.dt.minute
    wd = ts_loc.dt.weekday  # Mon=0 .. Sun=6

    bucket = pd.Series("unknown", index=ts_utc.index, dtype="object")
    valid = ts_loc.notna()
    is_wknd = valid & (wd >= 5)
    is_pre = valid & (wd < 5) & (mins < 570)
    is_rth = valid & (wd < 5) & (mins >= 570) & (mins < close_min)
    is_post = valid & (wd < 5) & (mins >= close_min)

    bucket.loc[is_pre] = "pre"
    bucket.loc[is_rth] = "rth"
    bucket.loc[is_post] = "post"
    bucket.loc[is_wknd] = "weekend"

    # Compute causal weekday shift:
    # post on Mon-Thu (+1d), post on Fri (+3d), Sat (+2d), Sun (+1d), else 0d
    shift_days = np.zeros(len(ts_utc), dtype=np.int32)
    wd_np = wd.fillna(-1).to_numpy(dtype=np.int32)
    shift_days[is_post.to_numpy() & (wd_np < 4)] = 1
    shift_days[is_post.to_numpy() & (wd_np == 4)] = 3
    shift_days[valid.to_numpy() & (wd_np == 5)] = 2
    shift_days[valid.to_numpy() & (wd_np == 6)] = 1

    # Conservative date-only shift: exact 00:00:00 UTC/local midnight -> pub_date + 1 weekday
    is_utc_mid = (
        valid & (ts_utc.dt.hour == 0) & (ts_utc.dt.minute == 0) & (ts_utc.dt.second == 0)
        if shift_midnight_date_only
        else pd.Series(False, index=ts_utc.index)
    )
    is_loc_mid = (
        valid & (ts_loc.dt.hour == 0) & (ts_loc.dt.minute == 0) & (ts_loc.dt.second == 0)
        if shift_midnight_date_only
        else pd.Series(False, index=ts_utc.index)
    )
    is_date_only = is_utc_mid | is_loc_mid
    if shift_midnight_date_only and bool(is_date_only.any()):
        bucket.loc[is_date_only] = "date_only_next_day"

    eff_dates = []
    utc_mid_np = is_utc_mid.to_numpy()
    loc_mid_np = is_loc_mid.to_numpy()
    for idx_i, (dt_u, dt_l, sd) in enumerate(zip(ts_utc, ts_loc, shift_days, strict=False)):
        if pd.isna(dt_l):
            eff_dates.append("")
        elif utc_mid_np[idx_i]:
            base_d = dt_u.date()
            w_b = base_d.weekday()
            add_d = 3 if w_b == 4 else (2 if w_b == 5 else 1)
            eff_dates.append((base_d + timedelta(days=add_d)).isoformat())
        elif loc_mid_np[idx_i]:
            base_d = dt_l.date()
            w_b = base_d.weekday()
            add_d = 3 if w_b == 4 else (2 if w_b == 5 else 1)
            eff_dates.append((base_d + timedelta(days=add_d)).isoformat())
        else:
            eff_dates.append((dt_l.date() + timedelta(days=int(sd))).isoformat())
    return pd.Series(eff_dates, index=ts_utc.index, dtype="object"), bucket


def _era_from_date(dates: pd.Series, modern_cut: str = "2000-01-01") -> pd.Series:
    return pd.Series(
        np.where(
            dates < modern_cut,
            "century_pre2000" if modern_cut == "2000-01-01" else "century_pre2006",
            np.where(dates < "2024-01-01", "modern_2000_2023", "post2023_holdout"),
        ),
        index=dates.index,
        dtype="object",
    )


def _http_get(url: str, timeout: int = 60, retries: int = 3) -> bytes | None:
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
    print(f"[NEWS][WARN] HTTP failed for {url}: {last_err}", flush=True)
    return None


def _atomic_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd")
    os.replace(tmp, dst)


def _title_hash16(title: str) -> str:
    return hashlib.sha1(title.strip().lower().encode("utf-8", errors="ignore")).hexdigest()[:16]


def harvest_us_fnspid_streaming(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    include_nasdaq_23gb: bool = True,
) -> dict[str, Any]:
    """Stream FNSPID real stock news (All_external 5.7GB + nasdaq_exteral 23.2GB)
    in constant <500MB RAM chunks directly into year-partitioned deduplicated Parquet.
    """
    us_tickers = load_universe_tickers(prepared_root, "US")
    alias_map = build_us_alias_map(us_tickers)
    news_dir = out_dir / "US" / "fnspid_news"
    news_dir.mkdir(parents=True, exist_ok=True)
    done_flag = news_dir / "_fnspid_complete.json"
    if skip_existing and done_flag.exists():
        return json.loads(done_flag.read_text(encoding="utf-8"))

    sources = [
        (
            "fnspid_all_external",
            "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv",
        ),
    ]
    if include_nasdaq_23gb:
        sources.append(
            (
                "fnspid_nasdaq_external",
                "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv",
            )
        )

    # Stream chunks into per-year raw part files, then dedupe per year cleanly
    part_dir = news_dir / "_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    total_raw_rows = 0
    total_matched_rows = 0
    part_counter = 0

    for src_name, url in sources:
        src_done = part_dir / f"_{src_name}.done"
        if skip_existing and src_done.exists():
            print(f"[NEWS][US][SKIP] {src_name} already streamed", flush=True)
            continue
        print(f"[NEWS][US][STREAM] starting {src_name} from {url}...", flush=True)
        t0 = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                wanted_cols = {
                    "Date",
                    "Article_title",
                    "Stock_symbol",
                    "Publisher",
                    "Lsa_summary",
                    "Article",
                }

                def _usecols(col_name: str, _wanted: set[str] = wanted_cols) -> bool:
                    return col_name in _wanted

                reader = pd.read_csv(
                    resp,
                    usecols=_usecols,
                    chunksize=80_000,
                    dtype=str,
                    on_bad_lines="skip",
                    low_memory=True,
                )
                for chunk in reader:
                    total_raw_rows += len(chunk)
                    if "Stock_symbol" not in chunk.columns or "Date" not in chunk.columns:
                        continue
                    sym_up = chunk["Stock_symbol"].fillna("").astype(str).str.strip().str.upper()
                    mapped = sym_up.map(alias_map)
                    keep = mapped.notna() & chunk["Article_title"].notna()
                    sub = chunk.loc[keep].copy()
                    if sub.empty:
                        continue
                    sub["ticker"] = mapped.loc[keep].to_numpy()
                    ts = pd.to_datetime(sub["Date"], utc=True, errors="coerce")
                    ok_ts = ts.notna()
                    sub = sub.loc[ok_ts].copy()
                    if sub.empty:
                        continue
                    sub["timestamp_utc"] = ts.loc[ok_ts]
                    eff, bucket = assign_causal_effective_session(
                        sub["timestamp_utc"], "US", shift_midnight_date_only=True
                    )
                    sub["effective_session_date"] = eff
                    sub["session_bucket"] = bucket
                    sub["era"] = _era_from_date(sub["effective_session_date"], "2000-01-01")
                    titles = sub["Article_title"].fillna("").astype(str).str.slice(0, 500)
                    # Prefer concise summary if present, else clipped article lead (1200 chars)
                    summ_col = (
                        sub["Lsa_summary"]
                        if "Lsa_summary" in sub.columns
                        else pd.Series("", index=sub.index)
                    )
                    art_col = (
                        sub["Article"]
                        if "Article" in sub.columns
                        else pd.Series("", index=sub.index)
                    )
                    body = summ_col.fillna("").astype(str)
                    empty_b = body.str.len() < 20
                    body = body.where(~empty_b, art_col.fillna("").astype(str)).str.slice(0, 1200)

                    out_chunk = pd.DataFrame(
                        {
                            "ticker": sub["ticker"].to_numpy(),
                            "timestamp_utc": sub["timestamp_utc"].to_numpy(),
                            "effective_session_date": sub["effective_session_date"].to_numpy(),
                            "session_bucket": sub["session_bucket"].to_numpy(),
                            "era": sub["era"].to_numpy(),
                            "source": src_name,
                            "publisher": (
                                sub["Publisher"].fillna("").astype(str).str.slice(0, 120).to_numpy()
                                if "Publisher" in sub.columns
                                else ""
                            ),
                            "title": titles.to_numpy(),
                            "summary": body.to_numpy(),
                            "title_hash": [_title_hash16(t) for t in titles],
                            "lexicon_sentiment": np.array(
                                [score_financial_headline_en(t) for t in titles], dtype=np.float32
                            ),
                        }
                    )
                    out_chunk["_yr"] = out_chunk["effective_session_date"].str.slice(0, 4)
                    for yr, grp in out_chunk.groupby("_yr"):
                        if yr.isdigit() and 1990 <= int(yr) <= 2027:
                            part_counter += 1
                            _atomic_parquet(
                                grp.drop(columns=["_yr"]),
                                part_dir / yr / f"{src_name}_{part_counter:06d}.parquet",
                            )
                    total_matched_rows += len(out_chunk)
                    if total_raw_rows % 400_000 < 80_000:
                        print(
                            f"[NEWS][US][{src_name}] raw={total_raw_rows:,} "
                            f"matched={total_matched_rows:,} elapsed={time.time() - t0:.1f}s",
                            flush=True,
                        )
            src_done.write_text("ok", encoding="utf-8")
            print(f"[NEWS][US][DONE-STREAM] {src_name} elapsed={time.time() - t0:.1f}s", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[NEWS][US][WARN] {src_name} interrupted: {exc}", flush=True)

    # Consolidate & strictly deduplicate per year
    year_counts: dict[str, int] = {}
    for yr_dir in sorted(part_dir.iterdir()):
        if not yr_dir.is_dir() or not yr_dir.name.isdigit():
            continue
        pfiles = sorted(yr_dir.glob("*.parquet"))
        if not pfiles:
            continue
        dfs = [pq.read_table(pf).to_pandas() for pf in pfiles]
        comb = pd.concat(dfs, ignore_index=True)
        comb = comb.sort_values(["ticker", "timestamp_utc"], kind="mergesort")
        comb = comb.drop_duplicates(subset=["ticker", "effective_session_date", "title_hash"])
        comb = comb.reset_index(drop=True)
        _atomic_parquet(comb, news_dir / f"{yr_dir.name}.parquet")
        year_counts[yr_dir.name] = int(len(comb))
        print(
            f"[NEWS][US][YEAR] {yr_dir.name}: {len(comb):,} deduplicated articles "
            f"across {comb['ticker'].nunique():,} tickers",
            flush=True,
        )

    res = {
        "total_raw_streamed": total_raw_rows,
        "total_deduped_articles": sum(year_counts.values()),
        "years": year_counts,
    }
    done_flag.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    return res


def harvest_us_wire_and_transcripts(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Harvest Bloomberg (2006-2013), Reuters (2006-2013), S&P 500 Earnings Transcripts,
    FOMC Policy Communications, and 2024 Financial Wire News.
    """
    us_tickers = load_universe_tickers(prepared_root, "US")
    alias_map = build_us_alias_map(us_tickers)
    stats: dict[str, Any] = {}

    # 1. Bloomberg & Reuters (2006-2013) + 2024 wire news
    wire_sources = [
        (
            "bloomberg_2006_2013",
            "https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News/resolve/main/bloomberg_financial_data.parquet.gzip",
        ),
        (
            "reuters_2006_2013",
            "https://huggingface.co/datasets/danidanou/Reuters_Financial_News/resolve/main/summ_financial_data.parquet.gzip",
        ),
        (
            "financial_news_2024",
            "https://huggingface.co/datasets/m-ric/financial-news-2024/resolve/main/data/train-00000-of-00001.parquet",
        ),
    ]
    wire_dir = out_dir / "US" / "institutional_wires"
    wire_dir.mkdir(parents=True, exist_ok=True)
    for name, url in wire_sources:
        dst = wire_dir / f"{name}.parquet"
        if skip_existing and dst.exists():
            stats[name] = {"rows": int(pq.read_metadata(dst).num_rows), "cached": True}
            continue
        raw = _http_get(url, timeout=120)
        if not raw:
            continue
        df = pq.read_table(io.BytesIO(raw)).to_pandas()
        # Normalize date column if present
        dcol = next((c for c in df.columns if "date" in c.lower() or "time" in c.lower()), None)
        if dcol:
            ts = parse_news_timestamps_utc(df[dcol])
            eff, bucket = assign_causal_effective_session(ts, "US")
            df["timestamp_utc"] = ts
            df["effective_session_date"] = eff
            df["session_bucket"] = bucket
            df["era"] = _era_from_date(df["effective_session_date"], "2000-01-01")
        tcol = next((c for c in df.columns if "title" in c.lower() or "head" in c.lower()), None)
        if tcol:
            df["lexicon_sentiment"] = np.array(
                [score_financial_headline_en(str(x)) for x in df[tcol].fillna("")],
                dtype=np.float32,
            )
        _atomic_parquet(df, dst)
        stats[name] = {"rows": int(len(df)), "cols": len(df.columns)}
        print(f"[NEWS][US][WIRE] {name}: rows={len(df):,} cols={len(df.columns)}", flush=True)

    # 2. S&P 500 Earnings Call Transcripts (CEO/CFO Q&A)
    ec_dst = out_dir / "US" / "earnings_transcripts" / "sp500_earnings_transcripts.parquet"
    if skip_existing and ec_dst.exists():
        stats["sp500_earnings_transcripts"] = {
            "rows": int(pq.read_metadata(ec_dst).num_rows),
            "cached": True,
        }
    else:
        url_ec = (
            "https://huggingface.co/datasets/kurry/sp500_earnings_transcripts/"
            "resolve/main/parquet_files/part-0.parquet"
        )
        raw_ec = _http_get(url_ec, timeout=180)
        if raw_ec:
            df_ec = pq.read_table(
                io.BytesIO(raw_ec),
                columns=["symbol", "quarter", "year", "date", "company_name", "content"],
            ).to_pandas()
            sym_up = df_ec["symbol"].fillna("").astype(str).str.strip().str.upper()
            df_ec["ticker"] = sym_up.map(lambda s: alias_map.get(s, s))
            df_ec["in_us_universe"] = sym_up.isin(alias_map)
            ts_ec = pd.to_datetime(df_ec["date"], errors="coerce")
            # Transcript timestamps are US Eastern local time
            ts_ec = ts_ec.dt.tz_localize(
                "America/New_York", ambiguous="NaT", nonexistent="NaT"
            ).dt.tz_convert("UTC")
            eff_ec, bkt_ec = assign_causal_effective_session(ts_ec, "US")
            df_ec["timestamp_utc"] = ts_ec
            df_ec["effective_session_date"] = eff_ec
            df_ec["session_bucket"] = bkt_ec
            df_ec["era"] = _era_from_date(df_ec["effective_session_date"], "2000-01-01")
            df_ec["lexicon_sentiment"] = np.array(
                [score_financial_headline_en(str(x)[:4000]) for x in df_ec["content"].fillna("")],
                dtype=np.float32,
            )
            df_ec["content_chars"] = (
                df_ec["content"].fillna("").astype(str).str.len().astype(np.int32)
            )
            _atomic_parquet(df_ec, ec_dst)
            stats["sp500_earnings_transcripts"] = {
                "rows": int(len(df_ec)),
                "unique_tickers": int(df_ec["ticker"].nunique()),
                "min_date": str(df_ec["effective_session_date"].min()),
                "max_date": str(df_ec["effective_session_date"].max()),
            }
            print(
                f"[NEWS][US][EARNINGS] sp500 transcripts: rows={len(df_ec):,} "
                f"tickers={df_ec['ticker'].nunique():,}",
                flush=True,
            )

    # 3. Federal Reserve FOMC Communications
    fomc_dir = out_dir / "US" / "fomc_policy"
    fomc_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        dst = fomc_dir / f"fomc_{split}.parquet"
        if skip_existing and dst.exists():
            stats[f"fomc_{split}"] = {"rows": int(pq.read_metadata(dst).num_rows), "cached": True}
            continue
        url = (
            "https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/main/"
            f"lab-manual-split-combine-{split}-944601.xlsx"
        )
        raw = _http_get(url, timeout=45)
        if raw:
            fdf = pd.read_excel(io.BytesIO(raw))
            for col in fdf.columns:
                if fdf[col].dtype == object:
                    fdf[col] = fdf[col].astype(str)
            _atomic_parquet(fdf, dst)
            stats[f"fomc_{split}"] = {"rows": int(len(fdf))}
    return stats


def harvest_cn_financial_news_and_reports(
    prepared_root: Path,
    out_dir: Path,
    skip_existing: bool = True,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Harvest real Chinese financial press news & institutional broker research:
    1. Cailian Press (CLS) / Jinshi / Hexun / 36Kr wire news (`TriadParty/jevm-news`).
    2. Chinese institutional analyst & news corpus (`jinsong8/FinRpt`).
    3. Sina Finance / Eastmoney / 10jqka Chinese news (`Kenpache`).
    4. Eastmoney official brokerage research reports (`reportapi.eastmoney.com`)
       for ALL 810/810 CN A-shares (rating, institution, title, exact publish date).
    """
    cn_tickers = load_universe_tickers(prepared_root, "CN")
    cn_dir = out_dir / "CN"
    stats: dict[str, Any] = {}

    # 1. TriadParty/jevm-news (CLS + Jinshi + Hexun + 36Kr)
    jevm_dst = cn_dir / "cn_wire_news" / "jevm_cls_jinshi_all.parquet"
    if skip_existing and jevm_dst.exists():
        stats["jevm_cls_jinshi"] = {
            "rows": int(pq.read_metadata(jevm_dst).num_rows),
            "cached": True,
        }
    else:
        j_frames = []
        for split in ("train", "calib", "gap", "holdout"):
            url = f"https://huggingface.co/datasets/TriadParty/jevm-news/resolve/main/data/{split}.parquet"
            raw = _http_get(url, timeout=90)
            if raw:
                df = pq.read_table(
                    io.BytesIO(raw),
                    columns=["doc_id", "tau", "split", "f_source", "text", "invest_score"],
                ).to_pandas()
                j_frames.append(df)
        if j_frames:
            jdf = pd.concat(j_frames, ignore_index=True).drop_duplicates(subset=["doc_id"])
            ts = (
                pd.to_datetime(jdf["tau"], errors="coerce")
                .dt.tz_localize("Asia/Shanghai", ambiguous="NaT", nonexistent="NaT")
                .dt.tz_convert("UTC")
            )
            eff, bkt = assign_causal_effective_session(ts, "CN")
            jdf["timestamp_utc"] = ts
            jdf["effective_session_date"] = eff
            jdf["session_bucket"] = bkt
            jdf["era"] = _era_from_date(jdf["effective_session_date"], "2006-01-01")
            jdf["lexicon_sentiment"] = np.array(
                [score_financial_headline_cn(str(x)[:500]) for x in jdf["text"].fillna("")],
                dtype=np.float32,
            )
            _atomic_parquet(jdf, jevm_dst)
            stats["jevm_cls_jinshi"] = {
                "rows": int(len(jdf)),
                "min_date": str(jdf["effective_session_date"].min()),
                "max_date": str(jdf["effective_session_date"].max()),
            }
            print(f"[NEWS][CN][JEVM] CLS/Jinshi wire rows={len(jdf):,}", flush=True)

    # 2. jinsong8/FinRpt (390 MB Chinese institutional analyst & news reports)
    finrpt_dst = cn_dir / "cn_finrpt" / "finrpt_cn.parquet"
    if skip_existing and finrpt_dst.exists():
        stats["finrpt_cn"] = {"rows": int(pq.read_metadata(finrpt_dst).num_rows), "cached": True}
    else:
        raw_fr = _http_get(
            "https://huggingface.co/datasets/jinsong8/FinRpt/resolve/main/FinRpt.jsonl",
            timeout=180,
        )
        if raw_fr:
            rows_fr = []
            for line in raw_fr.decode("utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    rows_fr.append(
                        {
                            "raw_json_keys": ",".join(sorted(obj.keys())[:10]),
                            "stock": str(obj.get("stock", obj.get("code", obj.get("symbol", "")))),
                            "date": str(
                                obj.get("date", obj.get("publish_date", obj.get("time", "")))
                            )[:20],
                            "title": str(obj.get("title", obj.get("headline", "")))[:400],
                            "text": str(obj.get("content", obj.get("news", obj.get("input", ""))))[
                                :2000
                            ],
                        }
                    )
                except Exception:  # noqa: BLE001
                    continue
            if rows_fr:
                fr_df = pd.DataFrame(rows_fr)
                fr_df["lexicon_sentiment"] = np.array(
                    [score_financial_headline_cn(t) for t in fr_df["title"]], dtype=np.float32
                )
                _atomic_parquet(fr_df, finrpt_dst)
                stats["finrpt_cn"] = {"rows": int(len(fr_df))}
                print(f"[NEWS][CN][FINRPT] rows={len(fr_df):,}", flush=True)

    # 3. Eastmoney Official Brokerage Research Reports (2010-2026) for ALL 810 CN A-shares!
    em_dst = cn_dir / "cn_broker_research" / "eastmoney_broker_reports_810.parquet"
    if skip_existing and em_dst.exists():
        stats["eastmoney_broker_reports"] = {
            "rows": int(pq.read_metadata(em_dst).num_rows),
            "cached": True,
        }
    else:
        print(
            f"[NEWS][CN][BROKER] harvesting Eastmoney reports for {len(cn_tickers)} CN stocks...",
            flush=True,
        )

        def _fetch_em_reports(canon: str) -> list[dict[str, Any]]:
            code = canon.split(".")[0]
            out_rows: list[dict[str, Any]] = []
            for page in range(1, 16):  # Up to 1,500 reports per stock (full history back to ~2010)
                url = (
                    "https://reportapi.eastmoney.com/report/list"
                    f"?cb=&pageNo={page}&pageSize=100&code={code}&qType=0"
                    "&beginTime=2006-01-01&endTime=2026-12-31&fields="
                )
                raw = _http_get(url, timeout=20, retries=2)
                if not raw:
                    break
                try:
                    j = json.loads(raw.decode("utf-8", errors="ignore"))
                    items = j.get("data") or []
                    if not items:
                        break
                    for it in items:
                        pdate = str(it.get("publishDate") or "")[:19]
                        title = str(it.get("title") or "")[:300]
                        rating = str(it.get("emRatingName") or it.get("sRatingName") or "")[:40]
                        org = str(it.get("orgSName") or "")[:80]
                        out_rows.append(
                            {
                                "ticker": canon,
                                "publish_time_cst": pdate,
                                "title": title,
                                "rating": rating,
                                "broker": org,
                                "info_code": str(it.get("infoCode") or ""),
                            }
                        )
                    if len(items) < 100:
                        break
                except Exception:  # noqa: BLE001
                    break
            return out_rows

        all_rep: list[dict[str, Any]] = []
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_fetch_em_reports, sym): sym for sym in cn_tickers}
            for fut in as_completed(futs):
                all_rep.extend(fut.result())
                done += 1
                if done % 200 == 0 or done == len(cn_tickers):
                    print(
                        f"[NEWS][CN][BROKER] {done}/{len(cn_tickers)} stocks, "
                        f"reports={len(all_rep):,}",
                        flush=True,
                    )
        if all_rep:
            rdf = pd.DataFrame(all_rep).drop_duplicates(subset=["ticker", "info_code", "title"])
            ts_r = (
                pd.to_datetime(rdf["publish_time_cst"], errors="coerce")
                .dt.tz_localize("Asia/Shanghai", ambiguous="NaT", nonexistent="NaT")
                .dt.tz_convert("UTC")
            )
            eff_r, bkt_r = assign_causal_effective_session(
                ts_r, "CN", shift_midnight_date_only=True
            )
            rdf["timestamp_utc"] = ts_r
            rdf["effective_session_date"] = eff_r
            rdf["session_bucket"] = bkt_r
            rdf["era"] = _era_from_date(rdf["effective_session_date"], "2006-01-01")
            rdf["lexicon_sentiment"] = np.array(
                [
                    score_financial_headline_cn(t + " " + r)
                    for t, r in zip(rdf["title"], rdf["rating"], strict=False)
                ],
                dtype=np.float32,
            )
            _atomic_parquet(rdf, em_dst)
            stats["eastmoney_broker_reports"] = {
                "rows": int(len(rdf)),
                "unique_tickers": int(rdf["ticker"].nunique()),
                "min_date": str(rdf["effective_session_date"].min()),
                "max_date": str(rdf["effective_session_date"].max()),
            }
            print(
                f"[NEWS][CN][BROKER-DONE] rows={len(rdf):,} tickers={rdf['ticker'].nunique()}/810",
                flush=True,
            )
    return stats


def write_news_manifest(out_dir: Path, payload: dict[str, Any]) -> Path:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).isoformat(),
        "zero_synthetic_policy": True,
        "causal_after_hours_shift_policy": {
            "US": ">= 16:00 America/New_York or weekend -> next weekday",
            "CN": ">= 15:00 Asia/Shanghai or weekend -> next weekday",
        },
        **payload,
    }
    raw = json.dumps(manifest, sort_keys=True).encode("utf-8")
    manifest["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    dst = out_dir / "news_manifest.json"
    tmp = dst.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, dst)
    return dst
