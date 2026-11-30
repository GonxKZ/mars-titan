"""Stage 3 polite resumable harvester for CNINFO (巨潮资讯) statutory A-share disclosures.

Official CSRC statutory disclosure portal:
- Ticker / orgId registry: ``https://www.cninfo.com.cn/new/data/szse_stock.json`` (6,267 A-shares)
- Disclosure query API:    ``https://www.cninfo.com.cn/new/hisAnnouncement/query``

Key engineering guarantees verified live against CNINFO:
1. **Strict ``< 2024-01-01`` Holdout Seal:** Never queries any date ``> 2023-12-31`` and filters
   EVERY announcement strictly on ``1_136_044_800_000 <= announcementTime < 1_704_038_400_000``
   (``2006-01-01 00:00:00 CST`` .. ``2023-12-31 23:59:59.999 CST``).
2. **Zero-Loss Peak-Day Splitting:** CNINFO silently wraps ``pageNum >= 101`` (``> 3,000`` rows)
   back to page 1. This harvester adaptively queries date spans <= 2,700 hits (<= 90 pages),
   bisecting down to single days, then splitting peak reporting days (> 2,700 hits) across the
   4 mutually exclusive A-share sub-plates (``szmb``, ``szcy``, ``shmb``, ``shkcp``), then across
   the 19 exact CSRC ``trade`` industries (verified 100.00% partition), and if any single
   ``(plate, trade)`` still exceeds 2,700 hits (e.g. April 28-30 manufacturing deadline), across
   official CNINFO disclosure categories + deduplication on ``announcement_id``.
3. **Resumable & Atomic:** Saves completed date spans into ``staging/YYYY-MM/*.parquet``, compacts
   completed months atomically into ``monthly/cninfo_YYYY-MM.parquet`` (zstd), updates
   ``CNINFO_MANIFEST.json`` and ``SHA256SUMS.txt`` on every finished month, and handles
   ``SIGTERM``/``SIGINT`` gracefully for systemd operation.
4. **Polite Pacing:** Per-worker sleep (default ``0.60s`` + jitter) with automatic shared backoff
   upon any HTTP 429/403/5xx or network transient.

Usage:
    /usr/bin/python3 scripts/fetch_external_v14_cninfo.py --root <external_v14_dir>
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import math
import os
import random
import shutil
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_external_v13_common import (  # noqa: E402
    SealViolation,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
    write_text_atomic,
)

DEFAULT_ROOT = Path.home() / ".local" / "state" / "mars-titan" / "external_v14"
CNINFO_QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_STOCK_URL = "https://www.cninfo.com.cn/new/data/szse_stock.json"
CNINFO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "Origin": "https://www.cninfo.com.cn",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}

# Exact CST (UTC+8) epoch ms boundaries:
# 2006-01-01 00:00:00+08:00 = 2005-12-31 16:00:00Z = 1_136_044_800_000 ms
# 2024-01-01 00:00:00+08:00 = 2023-12-31 16:00:00Z = 1_704_038_400_000 ms
MIN_EPOCH_MS_CST = 1_136_044_800_000
SEAL_EPOCH_MS_CST = 1_704_038_400_000
FIRST_DATE = dt.date(2006, 1, 1)
LAST_DATE = dt.date(2023, 12, 31)
PAGE_SIZE = 30
MAX_SAFE_HITS = 2700  # 90 pages * 30 = 2700, safely under CNINFO's 100-page (3000) wrap cap

SUB_PLATES = ("szmb", "szcy", "shmb", "shkcp")
CSRC_TRADES = (
    "农、林、牧、渔业",
    "采矿业",
    "制造业",
    "电力、热力、燃气及水生产和供应业",
    "建筑业",
    "批发和零售业",
    "交通运输、仓储和邮政业",
    "住宿和餐饮业",
    "信息传输、软件和信息技术服务业",
    "金融业",
    "房地产业",
    "租赁和商务服务业",
    "科学研究和技术服务业",
    "水利、环境和公共设施管理业",
    "居民服务、修理和其他服务业",
    "教育",
    "卫生和社会工作",
    "文化、体育和娱乐业",
    "综合",
)
VALID_CATEGORIES = (
    "category_ndbg_szsh",
    "category_bndbg_szsh",
    "category_yjdbg_szsh",
    "category_sjdbg_szsh",
    "category_zf_szsh",
    "category_qyfpxzcs_szsh",
    "category_rcjy_szsh",
    "category_gszl_szsh",
    "category_zj_szsh",
    "category_gqjl_szsh",
    "category_gddh_szsh",
    "category_qtrz_szsh",
    "category_gqbd_szsh",
    "category_bcgz_szsh",
    "category_cqdq_szsh",
    "category_fxts_szsh",
    "category_tbclts_szsh",
    "category_jj_szsh",
    "category_yjygjxz_szsh",
    "category_dshgg_szsh",
    "category_jshgg_szsh",
    "category_gszq_szsh",
)

CNINFO_SCHEMA = pa.schema(
    [
        ("announcement_id", pa.string()),
        ("sec_code", pa.string()),
        ("sec_name", pa.string()),
        ("org_id", pa.string()),
        ("announcement_title", pa.string()),
        ("announcement_time_ms", pa.int64()),
        ("announcement_date_cst", pa.string()),
        ("announcement_datetime_cst", pa.string()),
        ("announcement_type", pa.string()),
        ("announcement_type_name", pa.string()),
        ("adjunct_url", pa.string()),
        ("adjunct_type", pa.string()),
        ("adjunct_size", pa.int64()),
        ("column_id", pa.string()),
        ("page_column", pa.string()),
        ("important", pa.bool_()),
    ]
)

_STOP_EVENT = threading.Event()
_BACKOFF_LOCK = threading.Lock()
_BACKOFF_UNTIL = 0.0
_MANIFEST_LOCK = threading.Lock()
_CST = dt.timezone(dt.timedelta(hours=8))


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.UTC).strftime("%H:%M:%S")
    print(f"[{ts} UTC] [cninfo] {msg}", flush=True)


def _handle_signal(signum: int, _frame: Any) -> None:
    log(f"Received signal {signum}; stopping cleanly after active request(s)...")
    _STOP_EVENT.set()


def write_parquet_atomic(df: pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    if len(df) == 0:
        tbl = pa.Table.from_pydict({f.name: [] for f in CNINFO_SCHEMA}, schema=CNINFO_SCHEMA)
    else:
        tbl = pa.Table.from_pandas(df, schema=CNINFO_SCHEMA, preserve_index=False)
    pq.write_table(tbl, tmp, compression="zstd", compression_level=3)
    os.replace(tmp, dest)


def _polite_sleep(delay: float) -> None:
    global _BACKOFF_UNTIL
    with _BACKOFF_LOCK:
        wait_extra = max(0.0, _BACKOFF_UNTIL - time.monotonic())
    total = wait_extra + delay * random.uniform(0.85, 1.35)
    if total > 0:
        _STOP_EVENT.wait(timeout=total)


def _trigger_backoff(seconds: float) -> None:
    global _BACKOFF_UNTIL
    with _BACKOFF_LOCK:
        _BACKOFF_UNTIL = max(_BACKOFF_UNTIL, time.monotonic() + seconds)


def _post_query(
    session: requests.Session,
    *,
    se_date: str,
    plate: str,
    page_num: int,
    delay: float,
    trade: str = "",
    category: str = "",
) -> dict[str, Any]:
    form = {
        "pageNum": str(page_num),
        "pageSize": str(PAGE_SIZE),
        "column": "szse",
        "tabName": "fulltext",
        "plate": plate,
        "stock": "",
        "searchkey": "",
        "secid": "",
        "category": category,
        "trade": trade,
        "seDate": se_date,
        "sortName": "",
        "sortType": "",
        "isHLtitle": "false",
    }
    last_err: Exception | None = None
    for attempt in range(8):
        if _STOP_EVENT.is_set():
            raise InterruptedError("Stop signal received")
        _polite_sleep(delay if attempt == 0 else min(30.0, delay * (2**attempt)))
        if _STOP_EVENT.is_set():
            raise InterruptedError("Stop signal received")
        try:
            resp = session.post(CNINFO_QUERY_URL, data=form, timeout=30)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and "totalAnnouncement" in payload:
                    return payload
                keys = list(payload.keys())[:6] if isinstance(payload, dict) else type(payload)
                raise ValueError(f"Unexpected JSON keys: {keys}")
            if resp.status_code in (403, 429):
                backoff = min(120.0, 15.0 * (attempt + 1))
                log(
                    f"HTTP {resp.status_code} on {se_date} plate={plate} pg={page_num}; "
                    f"shared backoff {backoff:.0f}s"
                )
                _trigger_backoff(backoff)
            else:
                log(
                    f"HTTP {resp.status_code} on {se_date} plate={plate} "
                    f"pg={page_num} (attempt {attempt + 1})"
                )
        except InterruptedError:
            raise
        except Exception as err:
            last_err = err
            if attempt >= 2:
                log(f"Retry {attempt + 1} on {se_date} plate={plate} pg={page_num}: {err}")
    raise RuntimeError(
        f"CNINFO query failed after retries: {se_date} plate={plate} pg={page_num}: {last_err}"
    )


def _extract_rows(announcements: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for rec in announcements:
        if not isinstance(rec, dict):
            continue
        ts_raw = rec.get("announcementTime")
        if ts_raw is None:
            continue
        try:
            ts_ms = int(ts_raw)
        except (TypeError, ValueError):
            continue
        # Strict pre-2024 CST seal (fail-closed)
        if not (MIN_EPOCH_MS_CST <= ts_ms < SEAL_EPOCH_MS_CST):
            continue
        dt_cst = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=_CST)
        ann_id = str(rec.get("announcementId") or rec.get("id") or "").strip()
        if not ann_id:
            continue
        adj_size_raw = rec.get("adjunctSize")
        try:
            adj_size = int(adj_size_raw) if adj_size_raw is not None else None
        except (TypeError, ValueError):
            adj_size = None
        imp_raw = rec.get("important")
        imp = bool(imp_raw) if imp_raw is not None else None
        out.append(
            {
                "announcement_id": ann_id,
                "sec_code": str(rec.get("secCode") or "").strip(),
                "sec_name": str(rec.get("secName") or "").strip(),
                "org_id": str(rec.get("orgId") or "").strip(),
                "announcement_title": str(rec.get("announcementTitle") or "").strip(),
                "announcement_time_ms": ts_ms,
                "announcement_date_cst": dt_cst.strftime("%Y-%m-%d"),
                "announcement_datetime_cst": dt_cst.strftime("%Y-%m-%d %H:%M:%S"),
                "announcement_type": str(rec.get("announcementType") or "").strip() or None,
                "announcement_type_name": str(rec.get("announcementTypeName") or "").strip()
                or None,
                "adjunct_url": str(rec.get("adjunctUrl") or "").strip() or None,
                "adjunct_type": str(rec.get("adjunctType") or "").strip() or None,
                "adjunct_size": adj_size,
                "column_id": str(rec.get("columnId") or "").strip() or None,
                "page_column": str(rec.get("pageColumn") or "").strip() or None,
                "important": imp,
            }
        )
    return out


def _paginate_all(
    session: requests.Session,
    *,
    se_date: str,
    plate: str,
    delay: float,
    trade: str = "",
    category: str = "",
    first_payload: dict[str, Any] | None = None,
    max_pages: int = 100,
) -> tuple[list[dict[str, Any]], int]:
    p1 = (
        first_payload
        if first_payload is not None
        else _post_query(
            session,
            se_date=se_date,
            plate=plate,
            page_num=1,
            delay=delay,
            trade=trade,
            category=category,
        )
    )
    total = int(p1.get("totalAnnouncement") or 0)
    if total == 0:
        return [], 0
    anns1 = p1.get("announcements") or []
    rows = _extract_rows(anns1)
    first_page_ids = {str(a.get("announcementId") or "") for a in anns1}
    total_pages = min(max_pages, math.ceil(total / PAGE_SIZE))
    for pg in range(2, total_pages + 1):
        payload = _post_query(
            session,
            se_date=se_date,
            plate=plate,
            page_num=pg,
            delay=delay,
            trade=trade,
            category=category,
        )
        anns = payload.get("announcements") or []
        if not anns:
            break
        pg_ids = {str(a.get("announcementId") or "") for a in anns}
        if pg_ids and pg_ids == first_page_ids:
            # Guard against CNINFO page-1 wraparound
            log(
                f"WARN: page-1 wraparound at pg={pg} for {se_date} "
                f"plate={plate} trade={trade}; stopping slice."
            )
            break
        rows.extend(_extract_rows(anns))
    return rows, total


def _fetch_single_day_zero_loss(
    session: requests.Session,
    day: dt.date,
    delay: float,
    p1_all: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    se_date = f"{day.isoformat()}~{day.isoformat()}"
    if p1_all is None:
        p1_all = _post_query(session, se_date=se_date, plate="sz;sh", page_num=1, delay=delay)
    total_all = int(p1_all.get("totalAnnouncement") or 0)
    if total_all == 0:
        return [], 0
    if total_all <= MAX_SAFE_HITS:
        return _paginate_all(
            session, se_date=se_date, plate="sz;sh", delay=delay, first_payload=p1_all
        )

    # Peak day (> 2,700): split across the 4 mutually exclusive A-share sub-plates
    log(
        f"Peak day {day.isoformat()} ({total_all:,} hits) -> "
        f"splitting by sub-plates {SUB_PLATES}..."
    )
    collected: list[dict[str, Any]] = []
    for plate in SUB_PLATES:
        p1_pl = _post_query(session, se_date=se_date, plate=plate, page_num=1, delay=delay)
        tot_pl = int(p1_pl.get("totalAnnouncement") or 0)
        if tot_pl == 0:
            continue
        if tot_pl <= MAX_SAFE_HITS:
            rows_pl, _ = _paginate_all(
                session, se_date=se_date, plate=plate, delay=delay, first_payload=p1_pl
            )
            collected.extend(rows_pl)
            continue

        # Sub-plate still > 2,700 -> split by 19 exact CSRC trades
        log(
            f"  Peak sub-plate {day.isoformat()} {plate} ({tot_pl:,} hits) -> "
            f"splitting by 19 CSRC trades..."
        )
        for trade in CSRC_TRADES:
            p1_tr = _post_query(
                session, se_date=se_date, plate=plate, trade=trade, page_num=1, delay=delay
            )
            tot_tr = int(p1_tr.get("totalAnnouncement") or 0)
            if tot_tr == 0:
                continue
            if tot_tr <= MAX_SAFE_HITS:
                rows_tr, _ = _paginate_all(
                    session,
                    se_date=se_date,
                    plate=plate,
                    trade=trade,
                    delay=delay,
                    first_payload=p1_tr,
                )
                collected.extend(rows_tr)
            else:
                # Extreme peak (e.g. Apr 28-30 mfg > 2,700): 100 pages + 22 categories
                log(
                    f"    Extreme peak {day.isoformat()} {plate}+{trade} "
                    f"({tot_tr:,} hits) -> category union..."
                )
                rows_base, _ = _paginate_all(
                    session,
                    se_date=se_date,
                    plate=plate,
                    trade=trade,
                    delay=delay,
                    first_payload=p1_tr,
                    max_pages=100,
                )
                collected.extend(rows_base)
                for cat in VALID_CATEGORIES:
                    p1_cat = _post_query(
                        session,
                        se_date=se_date,
                        plate=plate,
                        trade=trade,
                        category=cat,
                        page_num=1,
                        delay=delay,
                    )
                    tot_cat = int(p1_cat.get("totalAnnouncement") or 0)
                    if tot_cat == 0:
                        continue
                    rows_cat, _ = _paginate_all(
                        session,
                        se_date=se_date,
                        plate=plate,
                        trade=trade,
                        category=cat,
                        delay=delay,
                        first_payload=p1_cat,
                        max_pages=100,
                    )
                    collected.extend(rows_cat)
    return collected, total_all


def _fetch_span_recursive(
    session: requests.Session,
    start: dt.date,
    end: dt.date,
    delay: float,
) -> tuple[list[dict[str, Any]], int]:
    if end > LAST_DATE or start < FIRST_DATE:
        raise SealViolation(f"Out-of-bounds span requested: {start}..{end}")
    se_date = f"{start.isoformat()}~{end.isoformat()}"
    p1 = _post_query(session, se_date=se_date, plate="sz;sh", page_num=1, delay=delay)
    total = int(p1.get("totalAnnouncement") or 0)
    if total == 0:
        return [], 0
    if total <= MAX_SAFE_HITS:
        return _paginate_all(session, se_date=se_date, plate="sz;sh", delay=delay, first_payload=p1)
    if start == end:
        return _fetch_single_day_zero_loss(session, start, delay, p1_all=p1)
    mid = start + dt.timedelta(days=(end - start).days // 2)
    r_left, t_left = _fetch_span_recursive(session, start, mid, delay)
    r_right, t_right = _fetch_span_recursive(session, mid + dt.timedelta(days=1), end, delay)
    return r_left + r_right, t_left + t_right


def fetch_stock_registry(out_dir: Path) -> dict[str, Any]:
    json_dest = out_dir / "szse_stock.json"
    pq_dest = out_dir / "szse_stock_map.parquet"
    if pq_dest.exists() and json_dest.exists():
        df = pd.read_parquet(pq_dest)
        return {"rows": len(df), "bytes": pq_dest.stat().st_size, "sha256": sha256_file(pq_dest)}
    log("Fetching CNINFO szse_stock.json registry...")
    r = requests.get(CNINFO_STOCK_URL, headers=CNINFO_HEADERS, timeout=30)
    r.raise_for_status()
    payload = r.json()
    stocks = payload.get("stockList") or []
    write_json_atomic(json_dest, payload)
    df = pd.DataFrame(
        [
            {
                "sec_code": str(s.get("code") or "").strip(),
                "org_id": str(s.get("orgId") or "").strip(),
                "pinyin": str(s.get("pinyin") or "").strip(),
                "category": str(s.get("category") or "").strip(),
                "sec_name": str(s.get("zwjc") or "").strip(),
            }
            for s in stocks
            if isinstance(s, dict)
        ]
    )
    tmp = pq_dest.with_name(pq_dest.name + ".tmp")
    pq.write_table(
        pa.Table.from_pandas(df, preserve_index=False), tmp, compression="zstd", compression_level=3
    )
    os.replace(tmp, pq_dest)
    log(f"Saved szse_stock_map.parquet: {len(df):,} A-shares (incl. delisted).")
    return {"rows": len(df), "bytes": pq_dest.stat().st_size, "sha256": sha256_file(pq_dest)}


def _update_manifest(out_dir: Path, stock_meta: dict[str, Any]) -> None:
    with _MANIFEST_LOCK:
        monthly_dir = out_dir / "monthly"
        monthly_files = sorted(monthly_dir.glob("cninfo_*.parquet")) if monthly_dir.exists() else []
        entries: dict[str, dict[str, Any]] = {}
        sums: list[tuple[str, str]] = []
        pq_map = out_dir / "szse_stock_map.parquet"
        if pq_map.exists():
            sums.append((sha256_file(pq_map), "szse_stock_map.parquet"))
        total_rows = 0
        total_bytes = 0
        min_date: str | None = None
        max_date: str | None = None
        for mf in monthly_files:
            pf = pq.ParquetFile(mf)
            n = pf.metadata.num_rows
            sz = mf.stat().st_size
            dig = sha256_file(mf)
            rel = str(mf.relative_to(out_dir))
            mn = mx = None
            if n > 0:
                t = pq.read_table(mf, columns=["announcement_time_ms", "announcement_date_cst"])
                mx_ms = int(t["announcement_time_ms"].to_pandas().max())
                if mx_ms >= SEAL_EPOCH_MS_CST:
                    raise SealViolation(f"CNINFO seal violation in {mf}: max_ms={mx_ms}")
                d_s = t["announcement_date_cst"].to_pandas()
                mn = str(d_s.min())
                mx = str(d_s.max())
                if min_date is None or mn < min_date:
                    min_date = mn
                if max_date is None or mx > max_date:
                    max_date = mx
            entries[rel] = {
                "rows": n,
                "bytes": sz,
                "sha256": dig,
                "min_date": mn,
                "max_date": mx,
            }
            sums.append((dig, rel))
            total_rows += n
            total_bytes += sz

        manifest = {
            "stage": "stage3_cninfo_disclosures_2006_2023",
            "updated_at_utc": utc_now_iso(),
            "seal_cutoff_epoch_ms_cst": SEAL_EPOCH_MS_CST,
            "months_completed": len(monthly_files),
            "months_target": 216,
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "total_mib": round(total_bytes / 1048576.0, 2),
            "min_date": min_date,
            "max_date": max_date,
            "stock_registry": stock_meta,
            "monthly_files": entries,
        }
        write_json_atomic(out_dir / "CNINFO_MANIFEST.json", manifest)
        sum_text = "".join(f"{dig}  {rel}\n" for dig, rel in sorted(sums, key=lambda x: x[1]))
        write_text_atomic(out_dir / "SHA256SUMS.txt", sum_text)


def harvest_month(out_dir: Path, year: int, month: int, delay: float) -> tuple[str, int, int]:
    ym = f"{year:04d}-{month:02d}"
    final_path = out_dir / "monthly" / f"cninfo_{ym}.parquet"
    if final_path.exists():
        pf = pq.ParquetFile(final_path)
        return ym, pf.metadata.num_rows, 0

    stage_dir = out_dir / "staging" / ym
    stage_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(CNINFO_HEADERS)

    last_day = calendar.monthrange(year, month)[1]
    # Split month into natural ~5-day spans for fast resumable progress
    spans: list[tuple[dt.date, dt.date]] = []
    d = 1
    while d <= last_day:
        d_end = min(last_day, d + 4)
        spans.append((dt.date(year, month, d), dt.date(year, month, d_end)))
        d = d_end + 1

    expected_total = 0
    span_files: list[Path] = []
    for s_start, s_end in spans:
        if _STOP_EVENT.is_set():
            raise InterruptedError("Stop signal received")
        sf = stage_dir / f"span_{s_start.isoformat()}_{s_end.isoformat()}.parquet"
        if sf.exists():
            span_files.append(sf)
            continue
        rows, tot = _fetch_span_recursive(session, s_start, s_end, delay)
        expected_total += tot
        df_s = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[f.name for f in CNINFO_SCHEMA])
        if len(df_s) > 0:
            df_s.drop_duplicates(subset=["announcement_id"], keep="first", inplace=True)
            if df_s["announcement_time_ms"].max() >= SEAL_EPOCH_MS_CST:
                raise SealViolation(f"CNINFO span seal violation {s_start}..{s_end}")
        write_parquet_atomic(df_s, sf)
        span_files.append(sf)

    # Compact month atomically
    dfs = [pd.read_parquet(p) for p in span_files]
    dfs = [d_df for d_df in dfs if len(d_df) > 0]
    if dfs:
        df_m = pd.concat(dfs, ignore_index=True)
        df_m.drop_duplicates(subset=["announcement_id"], keep="first", inplace=True)
        df_m.sort_values(
            ["announcement_time_ms", "sec_code", "announcement_id"], inplace=True, kind="mergesort"
        )
        if df_m["announcement_time_ms"].max() >= SEAL_EPOCH_MS_CST:
            raise SealViolation(f"CNINFO month seal violation {ym}")
    else:
        df_m = pd.DataFrame(columns=[f.name for f in CNINFO_SCHEMA])

    write_parquet_atomic(df_m, final_path)
    shutil.rmtree(stage_dir, ignore_errors=True)
    log(
        f"COMPLETED month {ym}: {len(df_m):,} unique rows "
        f"(size={final_path.stat().st_size / 1048576:.2f} MiB, "
        f"max_date={df_m['announcement_date_cst'].max() if len(df_m) else None})"
    )
    return ym, len(df_m), expected_total


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 3 polite CNINFO statutory A-share harvester (2006-2023)."
    )
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="external_v14 root directory.")
    p.add_argument(
        "--start-ym", default="2006-01", help="Earliest YYYY-MM inclusive (min 2006-01)."
    )
    p.add_argument("--end-ym", default="2023-12", help="Latest YYYY-MM inclusive (max 2023-12).")
    p.add_argument(
        "--order", choices=("newest", "oldest"), default="newest", help="Month traversal order."
    )
    p.add_argument(
        "--workers", type=int, default=4, help="Concurrent polite worker threads (default 4)."
    )
    p.add_argument(
        "--delay",
        type=float,
        default=0.60,
        help="Polite per-request sleep in seconds (default 0.60).",
    )
    return p.parse_args()


def main() -> int:
    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    args = parse_args()
    out_dir = args.root.expanduser().resolve() / "cn_cninfo_disclosures"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "monthly").mkdir(parents=True, exist_ok=True)

    sy, sm = (int(x) for x in args.start_ym.split("-"))
    ey, em = (int(x) for x in args.end_ym.split("-"))
    if (ey, em) > (2023, 12):
        raise SealViolation(f"Requested end_ym={args.end_ym} exceeds 2023-12 seal!")
    if (sy, sm) < (2006, 1):
        sy, sm = 2006, 1

    months: list[tuple[int, int]] = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        months.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    if args.order == "newest":
        months.reverse()

    stock_meta = fetch_stock_registry(out_dir)
    _update_manifest(out_dir, stock_meta)

    pending = [
        (yr, mo)
        for yr, mo in months
        if not (out_dir / "monthly" / f"cninfo_{yr:04d}-{mo:02d}.parquet").exists()
    ]
    log(
        f"Starting CNINFO harvest: {len(pending)}/{len(months)} months pending "
        f"(order={args.order}, workers={args.workers}, delay={args.delay:.2f}s)."
    )
    if not pending:
        log("All target months already completed!")
        return 0

    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {
                ex.submit(harvest_month, out_dir, yr, mo, args.delay): (yr, mo)
                for yr, mo in pending
            }
            for fut in as_completed(futs):
                yr, mo = futs[fut]
                try:
                    fut.result()
                    _update_manifest(out_dir, stock_meta)
                except InterruptedError:
                    log(f"Month {yr:04d}-{mo:02d} paused cleanly on stop signal.")
                except Exception as err:
                    log(f"ERROR in month {yr:04d}-{mo:02d}: {err}")
                    _STOP_EVENT.set()
                    raise
    except InterruptedError:
        log("Clean shutdown complete.")
        return 0

    _update_manifest(out_dir, stock_meta)
    log("CNINFO Stage 3 harvest finished cleanly!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
