#!/usr/bin/env python3
"""Fail-Closed, Resumable Sealed 2024 Holdout Extension Builder (Wave-11).

Packages strictly verified ``2024-01-01 .. 2024-12-31`` real market data into
**separate** sealed extension directories (``--out-modern-dir`` and
``--out-continuo-dir``) WITHOUT EVER mutating ``< 2024`` development/selection
datasets (Dataset A 2000-2023 and Dataset B 1926-2023).

Three composable stages (100% real data, 0% synthetic, strict ``as_of`` PIT):
  1. ``--audit-and-package-local``: Extracts strictly ``2024`` rows from the
     existing raw market lake (``CN 1m..1d``, Kenneth French, FRED, Shiller,
     GPR, EPU/EMV, US/CN 2024 news/research) into sealed 2024 extension trees
     with ``sha256`` checksums and zero pre-2024 / post-2024 leakage.
  2. ``--smoke-us-tickers N`` (or ``--fetch-all-us``): Resumably fetches real
     ``2024`` US daily OHLCV for tickers from ``universe_index_US.npz`` via the
     public Yahoo Finance Chart v8 JSON endpoint, recording exact fetched vs
     missing/delisted ticker counts (zero synthetic imputation).
  3. ``--smoke-pit-tickers N`` (or ``--fetch-all-pit``): Resumably fetches real
     ``2024`` PIT fundamentals via official SEC EDGAR CompanyFacts JSON API
     (US, ``filed`` as-of date) and Eastmoney Datacenter JSON API (CN,
     ``NOTICE_DATE`` as-of date).

All paths are passed strictly via CLI arguments (zero hardcoded local paths).
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATE_2024_START = "2024-01-01"
DATE_2024_END = "2024-12-31"
DATE_2025_START = "2025-01-01"
TS_2024_START = int(datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC).timestamp())
TS_2025_START = int(datetime.datetime(2025, 1, 1, tzinfo=datetime.UTC).timestamp())
EPOCH_ORIGIN = datetime.date(1970, 1, 1)

YEAR_FILE_RE = re.compile(r"^(19\d{2}|20\d{2})$")
DEFAULT_HTTP_UA = "MarsTitanResearch/1.1 (academic-quant-audit; contact@mars-titan.local)"

DATE_COL_PRIORITY: tuple[str, ...] = (
    "effective_session_date",
    "session_date",
    "trade_date",
    "date",
    "notice_date",
    "filing_date",
    "published_at",
    "publish_date",
    "timestamp",
    "datetime",
    "ym",
    "month",
    "year",
)

SEC_CORE_TAGS: tuple[str, ...] = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "NetIncomeLoss",
    "Assets",
    "Liabilities",
    "StockholdersEquity",
    "OperatingIncomeLoss",
    "EarningsPerShareDiluted",
    "CashAndCashEquivalentsAtCarryingValue",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_disjoint_output(out_dir: Path, protected_dirs: Sequence[Path]) -> None:
    """Fail-closed guard: output extension must NEVER overlap protected <2024 roots."""
    out_r = out_dir.expanduser().resolve()
    for p in protected_dirs:
        pr = p.expanduser().resolve()
        if out_r == pr or pr in out_r.parents or out_r in pr.parents:
            raise RuntimeError(
                f"IMMUTABILITY GUARD VIOLATION: output {out_r.name!r} overlaps protected "
                f"directory {pr.name!r}. Sealed 2024 extensions must live in separate folders."
            )


def _pick_date_column(schema: pa.Schema) -> str | None:
    names_low = {f.name.lower(): f.name for f in schema}
    for cand in DATE_COL_PRIORITY:
        if cand in names_low:
            return names_low[cand]
    for f in schema:
        if pa.types.is_date(f.type) or pa.types.is_timestamp(f.type):
            return f.name
    return None


def _mask_strictly_2024(arr: pa.Array | pa.ChunkedArray, col_name: str) -> pa.ChunkedArray | None:
    """Return Arrow boolean mask for rows strictly inside 2024-01-01..2024-12-31."""
    t = arr.type
    low = col_name.lower()
    if pa.types.is_date(t):
        s0 = pa.scalar(datetime.date(2024, 1, 1), type=t)
        s1 = pa.scalar(datetime.date(2025, 1, 1), type=t)
        return pc.and_(pc.greater_equal(arr, s0), pc.less(arr, s1))
    if pa.types.is_timestamp(t):
        tz = datetime.UTC if t.tz else None
        s0 = pa.scalar(datetime.datetime(2024, 1, 1, tzinfo=tz), type=t)
        s1 = pa.scalar(datetime.datetime(2025, 1, 1, tzinfo=tz), type=t)
        return pc.and_(pc.greater_equal(arr, s0), pc.less(arr, s1))
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_dictionary(t):
        s_arr = pc.cast(arr, pa.string()) if pa.types.is_dictionary(t) else arr
        pref = pc.utf8_slice_codeunits(s_arr, 0, 10)
        # Matches YYYY-MM-DD, YYYYMMDD, YYYY-MM, YYYYMM, YYYY starting with 2024
        y4 = pc.utf8_slice_codeunits(pref, 0, 4)
        return pc.equal(y4, pa.scalar("2024"))
    if pa.types.is_integer(t) or pa.types.is_floating(t):
        mm = pc.min_max(pc.drop_null(arr)).as_py()
        if not mm or mm["max"] is None:
            return None
        vmax = float(mm["max"])
        vmin = float(mm["min"])
        if low == "year" and 1800 <= vmin and vmax <= 2100:
            return pc.equal(pc.cast(arr, pa.int64()), pa.scalar(2024, type=pa.int64()))
        if vmin >= 18000101 and vmax <= 21001231:
            iv = pc.cast(arr, pa.int64())
            return pc.and_(pc.greater_equal(iv, 20240101), pc.less(iv, 20250101))
        if vmin >= 180001 and vmax <= 210012:
            iv = pc.cast(arr, pa.int64())
            return pc.and_(pc.greater_equal(iv, 202401), pc.less(iv, 202501))
        if "epoch_day" in low and 0 <= vmax <= 30000:
            iv = pc.cast(arr, pa.int64())
            return pc.and_(pc.greater_equal(iv, 19723), pc.less(iv, 20089))
    return None


def _extract_2024_parquet(src: Path, dst: Path) -> dict[str, Any] | None:
    """Slice strictly 2024-01-01..2024-12-31 rows from ``src`` into ``dst``.

    Uses zero-copy hardlink if ``src`` is a pure-2024 file (verified via row-group
    stats), otherwise writes a strictly filtered 2024-only parquet. Returns None
    if 0 rows fall in 2024.
    """
    pf = pq.ParquetFile(str(src))
    col = _pick_date_column(pf.schema_arrow)
    if col is None or pf.metadata is None or pf.metadata.num_rows == 0:
        return None

    # Fast hardlink path for pure-2024 annual lake parquets (e.g. CN/1m/2024.parquet)
    if YEAR_FILE_RE.match(src.stem) and int(src.stem) == 2024:
        col_tbl = pf.read(columns=[col])
        mask = _mask_strictly_2024(col_tbl.column(0), col)
        if mask is None:
            return None
        n_ok = int(pc.sum(mask).as_py() or 0)
        if n_ok == 0:
            return None
        dst.parent.mkdir(parents=True, exist_ok=True)
        if n_ok == pf.metadata.num_rows:
            if dst.exists():
                dst.unlink()
            try:
                os.link(src, dst)
                mode = "hardlink_verified_pure_2024"
            except OSError:
                pq.write_table(pf.read(), str(dst), compression="zstd")
                mode = "copy_verified_pure_2024"
            return dict(
                rows_2024=n_ok,
                mode=mode,
                date_col=col,
                size_bytes=int(dst.stat().st_size),
                sha256=_sha256_file(dst),
            )

    # Filtered slice for multi-year or boundary files (strictly 2024 rows only)
    tbl = pf.read()
    mask = _mask_strictly_2024(tbl.column(col), col)
    if mask is None:
        return None
    filtered = tbl.filter(mask)
    if filtered.num_rows == 0:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(filtered, str(dst), compression="zstd")
    return dict(
        rows_2024=int(filtered.num_rows),
        mode="filtered_slice_2024",
        date_col=col,
        size_bytes=int(dst.stat().st_size),
        sha256=_sha256_file(dst),
    )


def package_local_2024_from_lake(
    raw_lake_dir: Path,
    out_dirs: Sequence[Path],
) -> dict[str, Any]:
    """Package all strictly verified 2024 slices from the raw market lake."""
    packaged_entries: list[dict[str, Any]] = []
    primary_out = out_dirs[0]
    secondary_outs = out_dirs[1:]

    for root, dirs, files in os.walk(raw_lake_dir):
        dirs[:] = [d for d in sorted(dirs) if d != "_per_stock_cache"]
        for fname in sorted(files):
            if not fname.endswith(".parquet"):
                continue
            src = Path(root) / fname
            if not src.exists():
                continue
            stem = src.stem
            # Skip strictly pre-2023 or post-2024 pure-year files
            if YEAR_FILE_RE.match(stem) and int(stem) not in (2023, 2024):
                continue
            rel = src.relative_to(raw_lake_dir)
            dst_rel = Path("lake_2024_sealed") / rel
            dst_primary = primary_out / dst_rel
            meta = _extract_2024_parquet(src, dst_primary)
            if meta is None:
                continue

            # Mirror zero-copy hardlink into secondary extension directory (e.g. continuo)
            for sec_out in secondary_outs:
                dst_sec = sec_out / dst_rel
                dst_sec.parent.mkdir(parents=True, exist_ok=True)
                if dst_sec.exists():
                    dst_sec.unlink()
                try:
                    os.link(dst_primary, dst_sec)
                except OSError:
                    pq.write_table(
                        pq.read_table(str(dst_primary)), str(dst_sec), compression="zstd"
                    )

            packaged_entries.append(dict(relpath=str(dst_rel), **meta))

    return dict(
        n_files_packaged=len(packaged_entries),
        total_rows_2024=sum(int(e["rows_2024"]) for e in packaged_entries),
        files=packaged_entries,
    )


# ---------------------------------------------------------------------------
# Public API Harvesters (100% Real, Resumable, Zero Synthetic Data)
# ---------------------------------------------------------------------------


def _http_get_json(url: str, *, user_agent: str = DEFAULT_HTTP_UA, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(
        url, headers={"User-Agent": user_agent, "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_single_us_ticker_yahoo_2024(ticker: str) -> tuple[list[dict[str, Any]], str]:
    """Fetch real 2024 daily OHLCV for one US ticker from Yahoo Finance Chart v8 JSON."""
    yahoo_sym = ticker.replace(".", "-")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(yahoo_sym)}"
        f"?period1={TS_2024_START}&period2={TS_2025_START}&interval=1d"
        "&events=div,splits&includeAdjustedClose=true"
    )
    try:
        payload = _http_get_json(url, user_agent="Mozilla/5.0", timeout=12.0)
    except urllib.error.HTTPError as exc:
        return [], f"http_{exc.code}"
    except Exception as exc:
        return [], f"err_{type(exc).__name__}"

    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        err = chart.get("error") or {}
        return [], f"empty_{err.get('code', 'no_result')}"

    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    ind = res0.get("indicators") or {}
    quotes = (ind.get("quote") or [{}])[0]
    adj_list = ((ind.get("adjclose") or [{}])[0]).get("adjclose") or []
    opens = quotes.get("open") or []
    highs = quotes.get("high") or []
    lows = quotes.get("low") or []
    closes = quotes.get("close") or []
    vols = quotes.get("volume") or []

    rows: list[dict[str, Any]] = []
    for i, ts in enumerate(timestamps):
        if ts is None:
            continue
        iso = datetime.datetime.fromtimestamp(int(ts), tz=datetime.UTC).date().isoformat()
        if not (DATE_2024_START <= iso <= DATE_2024_END):
            continue
        c = closes[i] if i < len(closes) else None
        o = opens[i] if i < len(opens) else None
        h = highs[i] if i < len(highs) else None
        lo = lows[i] if i < len(lows) else None
        v = vols[i] if i < len(vols) else None
        adj_c = adj_list[i] if i < len(adj_list) else None
        if c is None or o is None or h is None or lo is None or not math.isfinite(float(c)):
            continue
        c_f = float(c)
        adj_f = float(adj_c) / c_f if (adj_c is not None and c_f > 0.0) else 1.0
        rows.append(
            dict(
                session_date=iso,
                open=float(o) * adj_f,
                high=float(h) * adj_f,
                low=float(lo) * adj_f,
                close=c_f * adj_f,
                volume=float(v) if v is not None else 0.0,
                ticker=str(ticker),
                is_post_2023_extension=True,
                daily_source="yahoo_chart_v8_real",
                raw_rth_open=float(o),
                raw_rth_high=float(h),
                raw_rth_low=float(lo),
                raw_rth_close=c_f,
                raw_rth_volume=float(v) if v is not None else 0.0,
                has_intraday=False,
                adj_factor=float(adj_f),
            )
        )
    if not rows:
        return [], "no_2024_bars"
    return rows, "ok"


def harvest_us_2024_ohlcv(
    universe_us_npz: Path,
    out_dirs: Sequence[Path],
    *,
    max_tickers: int,
    sleep_s: float = 0.05,
) -> dict[str, Any]:
    """Resumably harvest real 2024 US daily OHLCV and write sealed parquet + coverage audit."""
    with np.load(str(universe_us_npz), allow_pickle=False) as z:
        all_tickers = [str(x) for x in z["tickers"].tolist()]

    target_tickers = all_tickers if max_tickers < 0 else all_tickers[:max_tickers]
    primary_out = out_dirs[0]
    ckpt_path = primary_out / "US" / "precios_multiresolucion" / "1d" / "_us_2024_progress.jsonl"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    # Load resumable checkpoint
    done_status: dict[str, str] = {}
    all_rows: list[dict[str, Any]] = []
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            done_status[rec["ticker"]] = rec["status"]
            if rec.get("rows"):
                all_rows.extend(rec["rows"])

    with ckpt_path.open("a", encoding="utf-8") as log_fh:
        for idx, tkr in enumerate(target_tickers):
            if tkr in done_status:
                continue
            rows, status = _fetch_single_us_ticker_yahoo_2024(tkr)
            done_status[tkr] = status
            if rows:
                all_rows.extend(rows)
            log_fh.write(json.dumps({"ticker": tkr, "status": status, "rows": rows}) + "\n")
            log_fh.flush()
            if sleep_s > 0.0 and idx + 1 < len(target_tickers):
                time.sleep(sleep_s)

    fetched = sorted(t for t in target_tickers if done_status.get(t) == "ok")
    missing = {
        t: done_status.get(t, "unprocessed") for t in target_tickers if done_status.get(t) != "ok"
    }

    parquet_meta: dict[str, Any] | None = None
    if all_rows:
        # Filter strictly to requested target set & sort deterministically
        target_set = set(target_tickers)
        clean_rows = [r for r in all_rows if r["ticker"] in target_set]
        clean_rows.sort(key=lambda r: (r["session_date"], r["ticker"]))
        tbl = pa.Table.from_pylist(clean_rows)
        dst_rel = Path("US/precios_multiresolucion/1d/2024.parquet")
        dst_primary = primary_out / dst_rel
        dst_primary.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl, str(dst_primary), compression="zstd")
        sha = _sha256_file(dst_primary)
        for sec in out_dirs[1:]:
            dst_sec = sec / dst_rel
            dst_sec.parent.mkdir(parents=True, exist_ok=True)
            if dst_sec.exists():
                dst_sec.unlink()
            try:
                os.link(dst_primary, dst_sec)
            except OSError:
                pq.write_table(tbl, str(dst_sec), compression="zstd")
        parquet_meta = dict(
            relpath=str(dst_rel),
            rows_2024=int(tbl.num_rows),
            min_date=clean_rows[0]["session_date"],
            max_date=clean_rows[-1]["session_date"],
            sha256=sha,
        )

    return dict(
        universe_total_tickers=len(all_tickers),
        attempted_tickers=len(target_tickers),
        fetched_tickers_count=len(fetched),
        missing_or_delisted_count=len(missing),
        coverage_pct=round(100.0 * len(fetched) / max(len(target_tickers), 1), 2),
        missing_breakdown=missing,
        parquet=parquet_meta,
    )


def harvest_pit_fundamentals_2024(
    universe_us_npz: Path,
    universe_cn_npz: Path,
    out_dirs: Sequence[Path],
    *,
    max_tickers_per_market: int,
    sec_user_agent: str = DEFAULT_HTTP_UA,
    sleep_s: float = 0.15,
) -> dict[str, Any]:
    """Resumably fetch real 2024 PIT fundamentals from SEC EDGAR (US) and Eastmoney (CN)."""
    primary_out = out_dirs[0]

    # --- US SEC EDGAR CompanyFacts (strict filing_date as_of in 2024) ---
    with np.load(str(universe_us_npz), allow_pickle=False) as z:
        us_tickers = [str(x) for x in z["tickers"].tolist()]
    us_targets = us_tickers if max_tickers_per_market < 0 else us_tickers[:max_tickers_per_market]

    cik_map: dict[str, int] = {}
    sec_rows: list[dict[str, Any]] = []
    sec_ok: list[str] = []
    sec_missing: dict[str, str] = {}

    if us_targets:
        try:
            raw_map = _http_get_json(
                "https://www.sec.gov/files/company_tickers.json",
                user_agent=sec_user_agent,
                timeout=15.0,
            )
            for item in raw_map.values():
                t = str(item.get("ticker", "")).upper()
                if t:
                    cik_map[t] = int(item["cik_str"])
        except Exception as exc:
            sec_missing["__sec_ticker_map__"] = f"err_{type(exc).__name__}"

        for idx, tkr in enumerate(us_targets):
            cik = cik_map.get(tkr.upper()) or cik_map.get(tkr.upper().replace(".", "-"))
            if cik is None:
                sec_missing[tkr] = "no_sec_cik"
                continue
            url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
            try:
                facts = _http_get_json(url, user_agent=sec_user_agent, timeout=15.0)
            except Exception as exc:
                sec_missing[tkr] = f"err_{type(exc).__name__}"
                continue
            us_gaap = (facts.get("facts") or {}).get("us-gaap") or {}
            t_rows = 0
            for tag in SEC_CORE_TAGS:
                units = (us_gaap.get(tag) or {}).get("units") or {}
                for unit_name, entries in units.items():
                    for ent in entries:
                        filed = str(ent.get("filed") or "")[:10]
                        if not (DATE_2024_START <= filed <= DATE_2024_END):
                            continue
                        val = ent.get("val")
                        if val is None or not math.isfinite(float(val)):
                            continue
                        sec_rows.append(
                            dict(
                                ticker=tkr,
                                cik=cik,
                                as_of_date=filed,
                                period_end=str(ent.get("end") or "")[:10],
                                form=str(ent.get("form") or ""),
                                tag=tag,
                                unit=str(unit_name),
                                value=float(val),
                                source="sec_edgar_companyfacts_real",
                            )
                        )
                        t_rows += 1
            if t_rows > 0:
                sec_ok.append(tkr)
            else:
                sec_missing[tkr] = "no_2024_filings"
            if sleep_s > 0.0 and idx + 1 < len(us_targets):
                time.sleep(sleep_s)

    us_pit_meta = None
    if sec_rows:
        sec_rows.sort(key=lambda r: (r["as_of_date"], r["ticker"], r["tag"]))
        tbl_us = pa.Table.from_pylist(sec_rows)
        dst_rel = Path("US/fundamentales/sec_edgar_pit_2024.parquet")
        dst_p = primary_out / dst_rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl_us, str(dst_p), compression="zstd")
        sha_us = _sha256_file(dst_p)
        for sec in out_dirs[1:]:
            dst_s = sec / dst_rel
            dst_s.parent.mkdir(parents=True, exist_ok=True)
            if dst_s.exists():
                dst_s.unlink()
            try:
                os.link(dst_p, dst_s)
            except OSError:
                pq.write_table(tbl_us, str(dst_s), compression="zstd")
        us_pit_meta = dict(
            relpath=str(dst_rel),
            rows_2024=int(tbl_us.num_rows),
            sha256=sha_us,
        )

    # --- CN Eastmoney Datacenter PIT (strict NOTICE_DATE as_of in 2024) ---
    with np.load(str(universe_cn_npz), allow_pickle=False) as z:
        cn_tickers = [str(x) for x in z["tickers"].tolist()]
    cn_targets = cn_tickers if max_tickers_per_market < 0 else cn_tickers[:max_tickers_per_market]

    em_rows: list[dict[str, Any]] = []
    em_ok: list[str] = []
    em_missing: dict[str, str] = {}

    for idx, tkr in enumerate(cn_targets):
        code6 = tkr.split(".", 1)[0]
        flt = urllib.parse.quote(
            f"(SECURITY_CODE=\"{code6}\")(NOTICE_DATE>='2024-01-01')(NOTICE_DATE<='2024-12-31')"
        )
        url = (
            "https://datacenter-web.eastmoney.com/api/data/v1/get"
            "?reportName=RPT_LICO_FN_CPD"
            "&columns=SECURITY_CODE,NOTICE_DATE,REPORTDATE,BASIC_EPS,WEIGHTAVG_ROE,"
            "TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,BPS"
            f"&pageSize=50&filter={flt}"
        )
        try:
            payload = _http_get_json(url, user_agent="Mozilla/5.0", timeout=12.0)
        except Exception as exc:
            em_missing[tkr] = f"err_{type(exc).__name__}"
            continue
        data_list = ((payload.get("result") or {}).get("data")) or []
        cnt = 0
        for row in data_list:
            nd = str(row.get("NOTICE_DATE") or "")[:10]
            if not (DATE_2024_START <= nd <= DATE_2024_END):
                continue
            em_rows.append(
                dict(
                    ticker=tkr,
                    security_code=code6,
                    as_of_date=nd,
                    report_date=str(row.get("REPORTDATE") or "")[:10],
                    basic_eps=float(row["BASIC_EPS"]) if row.get("BASIC_EPS") is not None else None,
                    weightavg_roe=float(row["WEIGHTAVG_ROE"])
                    if row.get("WEIGHTAVG_ROE") is not None
                    else None,
                    total_operate_income=float(row["TOTAL_OPERATE_INCOME"])
                    if row.get("TOTAL_OPERATE_INCOME") is not None
                    else None,
                    parent_netprofit=float(row["PARENT_NETPROFIT"])
                    if row.get("PARENT_NETPROFIT") is not None
                    else None,
                    bps=float(row["BPS"]) if row.get("BPS") is not None else None,
                    source="eastmoney_datacenter_pit_real",
                )
            )
            cnt += 1
        if cnt > 0:
            em_ok.append(tkr)
        else:
            em_missing[tkr] = "no_2024_notices"
        if sleep_s > 0.0 and idx + 1 < len(cn_targets):
            time.sleep(sleep_s)

    cn_pit_meta = None
    if em_rows:
        em_rows.sort(key=lambda r: (r["as_of_date"], r["ticker"], r["report_date"]))
        tbl_cn = pa.Table.from_pylist(em_rows)
        dst_rel = Path("CN/fundamentales/eastmoney_pit_2024.parquet")
        dst_p = primary_out / dst_rel
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(tbl_cn, str(dst_p), compression="zstd")
        sha_cn = _sha256_file(dst_p)
        for sec in out_dirs[1:]:
            dst_s = sec / dst_rel
            dst_s.parent.mkdir(parents=True, exist_ok=True)
            if dst_s.exists():
                dst_s.unlink()
            try:
                os.link(dst_p, dst_s)
            except OSError:
                pq.write_table(tbl_cn, str(dst_s), compression="zstd")
        cn_pit_meta = dict(
            relpath=str(dst_rel),
            rows_2024=int(tbl_cn.num_rows),
            sha256=sha_cn,
        )

    return dict(
        us_sec_edgar=dict(
            attempted=len(us_targets),
            fetched=len(sec_ok),
            missing_count=len(sec_missing),
            missing=sec_missing,
            parquet=us_pit_meta,
        ),
        cn_eastmoney=dict(
            attempted=len(cn_targets),
            fetched=len(em_ok),
            missing_count=len(em_missing),
            missing=em_missing,
            parquet=cn_pit_meta,
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build strictly separate, fail-closed, sha256-verified 2024 holdout extensions."
    )
    ap.add_argument("--raw-lake-dir", required=True, help="Raw multiframe market lake root.")
    ap.add_argument(
        "--dataset-a-dir", required=True, help="Protected Dataset A (<2024) root (read-only)."
    )
    ap.add_argument(
        "--dataset-b-dir", required=True, help="Protected Dataset B (<2024) root (read-only)."
    )
    ap.add_argument(
        "--out-modern-dir",
        required=True,
        help="Separate output directory for dataset_v11_holdout_2024_moderno.",
    )
    ap.add_argument(
        "--out-continuo-dir",
        required=True,
        help="Separate output directory for dataset_v11_holdout_2024_continuo.",
    )
    ap.add_argument(
        "--audit-and-package-local",
        action="store_true",
        help="Extract strictly 2024 slices from on-disk raw lake into sealed extensions.",
    )
    ap.add_argument(
        "--smoke-us-tickers",
        type=int,
        default=0,
        help="Fetch real 2024 US daily OHLCV for first N tickers (0=skip, -1=all 4,213).",
    )
    ap.add_argument(
        "--smoke-pit-tickers",
        type=int,
        default=0,
        help="Fetch real 2024 SEC/Eastmoney PIT fundamentals for N tickers/mkt (0=skip, -1=all).",
    )
    ap.add_argument("--sec-user-agent", type=str, default=DEFAULT_HTTP_UA)
    ap.add_argument("--http-sleep-s", type=float, default=0.05)
    ns = ap.parse_args(argv)

    raw_lake = Path(ns.raw_lake_dir).expanduser().resolve()
    ds_a = Path(ns.dataset_a_dir).expanduser().resolve()
    ds_b = Path(ns.dataset_b_dir).expanduser().resolve()
    out_mod = Path(ns.out_modern_dir).expanduser().resolve()
    out_cont = Path(ns.out_continuo_dir).expanduser().resolve()

    # Fail-closed immutability guard
    _assert_disjoint_output(out_mod, (ds_a, ds_b, raw_lake))
    _assert_disjoint_output(out_cont, (ds_a, ds_b, raw_lake))
    if out_mod == out_cont:
        raise RuntimeError("out-modern-dir and out-continuo-dir must be distinct directories.")

    out_mod.mkdir(parents=True, exist_ok=True)
    out_cont.mkdir(parents=True, exist_ok=True)

    us_uni = ds_a / "US" / "matriz_entrenamiento" / "universe_index_US.npz"
    cn_uni = ds_a / "CN" / "matriz_entrenamiento" / "universe_index_CN.npz"

    manifest: dict[str, Any] = dict(
        schema_version="sealed_holdout_2024_v11_1",
        sealed_holdout_only=True,
        strict_date_window=[DATE_2024_START, DATE_2024_END],
        synthetic_data_pct=0.0,
        as_of_causality_enforced=True,
        protected_pre2024_untouched=True,
        built_utc=datetime.datetime.now(tz=datetime.UTC).isoformat(),
        local_lake_2024=None,
        us_ohlcv_2024=None,
        pit_fundamentals_2024=None,
    )

    if ns.audit_and_package_local:
        manifest["local_lake_2024"] = package_local_2024_from_lake(raw_lake, (out_mod, out_cont))

    if ns.smoke_us_tickers != 0:
        manifest["us_ohlcv_2024"] = harvest_us_2024_ohlcv(
            us_uni,
            (out_mod, out_cont),
            max_tickers=int(ns.smoke_us_tickers),
            sleep_s=float(ns.http_sleep_s),
        )

    if ns.smoke_pit_tickers != 0:
        manifest["pit_fundamentals_2024"] = harvest_pit_fundamentals_2024(
            us_uni,
            cn_uni,
            (out_mod, out_cont),
            max_tickers_per_market=int(ns.smoke_pit_tickers),
            sec_user_agent=str(ns.sec_user_agent),
            sleep_s=max(float(ns.http_sleep_s), 0.12),
        )

    for variant_name, out_dir in (
        ("dataset_v11_holdout_2024_moderno", out_mod),
        ("dataset_v11_holdout_2024_continuo", out_cont),
    ):
        m_copy = dict(manifest, extension_target=variant_name)
        (out_dir / "HOLDOUT_2024_MANIFEST.json").write_text(
            json.dumps(m_copy, indent=2, sort_keys=True), encoding="utf-8"
        )

    compact_summary = dict(
        schema_version=manifest["schema_version"],
        strict_date_window=manifest["strict_date_window"],
        local_files_packaged=(manifest["local_lake_2024"] or {}).get("n_files_packaged", 0),
        local_rows_2024=(manifest["local_lake_2024"] or {}).get("total_rows_2024", 0),
        us_ohlcv_summary=(
            {k: v for k, v in manifest["us_ohlcv_2024"].items() if k != "missing_breakdown"}
            if manifest["us_ohlcv_2024"]
            else None
        ),
        pit_summary=(
            {
                "us_sec_fetched": manifest["pit_fundamentals_2024"]["us_sec_edgar"]["fetched"],
                "us_sec_attempted": manifest["pit_fundamentals_2024"]["us_sec_edgar"]["attempted"],
                "us_sec_rows": (
                    manifest["pit_fundamentals_2024"]["us_sec_edgar"]["parquet"] or {}
                ).get("rows_2024", 0),
                "cn_em_fetched": manifest["pit_fundamentals_2024"]["cn_eastmoney"]["fetched"],
                "cn_em_attempted": manifest["pit_fundamentals_2024"]["cn_eastmoney"]["attempted"],
                "cn_em_rows": (
                    manifest["pit_fundamentals_2024"]["cn_eastmoney"]["parquet"] or {}
                ).get("rows_2024", 0),
            }
            if manifest["pit_fundamentals_2024"]
            else None
        ),
    )
    print(json.dumps(compact_summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
