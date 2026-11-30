#!/usr/bin/env python3
"""Stage 1 Real Data Harvester for MARS-TITAN v14 (`external_v14`).

100% REAL DATA ONLY — zero placeholders, zero synthetic data, zero paid APIs,
zero CAPTCHA/PoW bypass (Stooq strictly excluded), zero leaked proprietary dumps.

STRICT < 2024-01-01 HOLDOUT SEAL:
Every saved Parquet file is filtered strictly < '2024-01-01' on ALL event,
observation, publication, notice, vintage, and update date columns before
atomic write. Raw files containing post-2023 dates are parsed in temporary
buffers/directories and never persisted unsealed.

Operational rules enforced:
- Uses `curl -4` (IPv4 + HTTP/2) for ALL FRED and ALFRED requests (avoids
  Python urllib/IPv6 timeouts).
- Never overwrites or touches any cached `BAML*` FRED files anywhere on disk.
- Uses polite pacing (`0.3s` sleep) on Eastmoney `push2his` and polite
  concurrency on Eastmoney DataCenter, ChinaBond, ALFRED, and Binance Vision.
- Gracefully skips rate-limited optional endpoints (e.g., Yahoo `^MOVE` 429)
  or discontinued FRED IDs (404) and records exact status in `STAGE1_MANIFEST.json`.

Usage:
    python3 scripts/fetch_external_v14_stage1_macros_factors.py [--root DIR]
        [--groups all|cboe,fred,eastmoney,philfed,alfred,cn_macro,
                  jkp,oap,aqr,kf,cn_pit_carry,binance_derivs]
        [--verify-only]
"""

from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import hashlib
import http.client
import io
import json
import math
import os
import re
import subprocess
import tempfile
import time
import urllib.parse
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree
from lxml import html as lxml_html

# ---------------------------------------------------------------------------
# Constants & Strict Holdout Seal
# ---------------------------------------------------------------------------

DEFAULT_OUT_ROOT = Path.home() / ".local" / "state" / "mars-titan" / "external_v14"
DEFAULT_V13_BINANCE_PAIRS = (
    Path.home()
    / ".local"
    / "state"
    / "mars-titan"
    / "external_v13"
    / "binance_vision"
    / "inventory"
    / "pairs.csv"
)

SEAL_DATE = dt.date(2024, 1, 1)
SEAL_ISO = "2024-01-01"
SEAL_EPOCH_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z
USER_AGENT = "Mozilla/5.0 (compatible; mars-titan-research-fetch/1.0)"
EXCEL_EPOCH = dt.date(1899, 12, 30)

ALL_GROUPS = (
    "cboe",
    "fred",
    "eastmoney",
    "philfed",
    "alfred",
    "cn_macro",
    "jkp",
    "oap",
    "aqr",
    "kf",
    "cn_pit_carry",
    "binance_derivs",
)

STAGE1_SUBDIRS = (
    "macros_cboe",
    "macros_fred",
    "macros_eastmoney",
    "macros_philfed_rtdsm",
    "macros_alfred_pit",
    "macros_cn",
    "factors_jkp",
    "factors_oap",
    "factors_aqr",
    "factors_kf",
    "cn_pit_carry",
    "binance_derivs",
)

# ---------------------------------------------------------------------------
# Generic Helpers: Atomic IO, SHA-256, curl -4, Date Parsing, Parquet Seal
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.UTC).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json_atomic(path: Path, payload: Any) -> None:
    write_text_atomic(
        path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
    )


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    os.replace(tmp, path)


def curl_fetch(
    url: str,
    *,
    timeout: int = 45,
    retries: int = 4,
    post_empty: bool = False,
    follow_redirects: bool = True,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, bytes, str]:
    """Fetch URL strictly via `curl -4` (IPv4 + HTTP/2) returning (http_code, body, err)."""
    cmd = ["curl", "-4", "-sS", "-m", str(timeout), "-A", USER_AGENT]
    if follow_redirects:
        cmd.append("-L")
    if post_empty:
        cmd += ["-X", "POST", "-H", "Content-Length: 0"]
    for k, v in (extra_headers or {}).items():
        cmd += ["-H", f"{k}: {v}"]
    marker = b"\n__CURL_HTTP_CODE__:"
    cmd += ["-w", "\n__CURL_HTTP_CODE__:%{http_code}", url]

    last_code = 0
    last_err = ""
    for attempt in range(retries + 1):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
        except subprocess.TimeoutExpired:
            last_code = 0
            last_err = "subprocess timeout"
            time.sleep(min(2.0 * (2**attempt), 20.0))
            continue

        raw = proc.stdout
        if marker in raw:
            body, code_raw = raw.rsplit(marker, 1)
            try:
                code = int(code_raw.strip())
            except ValueError:
                code = 0
        else:
            body = raw
            code = 0

        if code == 200 and proc.returncode == 0:
            return 200, body, ""
        if code in (400, 401, 403, 404, 410):
            return code, body, proc.stderr.decode("utf-8", "replace").strip()

        last_code = code
        last_err = (
            proc.stderr.decode("utf-8", "replace").strip() or f"http={code} rc={proc.returncode}"
        )
        if attempt < retries:
            time.sleep(min(1.5 * (2**attempt), 20.0))
    return last_code, b"", last_err


def curl_download_file(
    url: str, dest: Path, *, timeout: int = 180, retries: int = 4
) -> tuple[int, str]:
    """Download larger file via `curl -4 -L` to `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    for attempt in range(retries + 1):
        cmd = [
            "curl",
            "-4",
            "-sSL",
            "-m",
            str(timeout),
            "-A",
            USER_AGENT,
            "-o",
            str(tmp),
            "-w",
            "%{http_code}",
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
            code = int(proc.stdout.strip()) if proc.stdout.strip().isdigit() else 0
        except subprocess.TimeoutExpired:
            code = 0
            proc = None
        if code == 200 and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dest)
            return 200, ""
        if code in (400, 401, 403, 404):
            tmp.unlink(missing_ok=True)
            return code, f"HTTP {code}"
        if attempt < retries:
            time.sleep(min(2.0 * (2**attempt), 25.0))
    tmp.unlink(missing_ok=True)
    return 0, f"download failed for {url}"


def parse_any_date(val: Any) -> dt.date | None:
    """Parse ISO, US/DMY, YYYYMMDD, YYYYMM, Chinese YYYY年MM月DD日, or Excel serial date."""
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.date()
    if isinstance(val, dt.datetime):
        return val.date()
    if isinstance(val, dt.date):
        return val
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null", "nat", "."):
        return None

    # ISO YYYY-MM-DD[...]
    m = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None

    # Slash MM/DD/YYYY or YYYY/MM/DD
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4})$", s)
    if m:
        try:
            return dt.date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
        except ValueError:
            return None
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None

    # Chinese YYYY年MM月DD日 or YYYY年MM月
    m = re.match(r"^(\d{4})年(\d{1,2})月(\d{1,2})日", s)
    if m:
        try:
            return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"^(\d{4})年(\d{1,2})月$", s)
    if m:
        try:
            y, mo = int(m.group(1)), int(m.group(2))
            return dt.date(y, mo, calendar.monthrange(y, mo)[1])
        except ValueError:
            return None

    # DD-Mon-YYYY (e.g. 31-Jan-1998 in GSCPI)
    m = re.match(r"^(\d{1,2})-([A-Za-z]{3})-(\d{4})$", s)
    if m:
        try:
            return dt.datetime.strptime(s, "%d-%b-%Y").date()
        except ValueError:
            return None

    # YYYYMMDD
    if re.fullmatch(r"\d{8}", s):
        try:
            return dt.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        except ValueError:
            return None

    # YYYYMM -> month-end date
    if re.fullmatch(r"\d{6}", s):
        y, mo = int(s[:4]), int(s[4:6])
        if 1900 <= y <= 2100 and 1 <= mo <= 12:
            return dt.date(y, mo, calendar.monthrange(y, mo)[1])

    # Excel serial date (roughly 1900..2100 -> 1..73050; restrict >= 366 to avoid small ints)
    if re.fullmatch(r"\d{4,5}(?:\.0+)?", s):
        serial = int(float(s))
        if 366 <= serial <= 73050:
            return EXCEL_EPOCH + dt.timedelta(days=serial)

    return None


def record_skip(
    skips: list[dict[str, Any]], group: str, item: str, reason: str, url: str = ""
) -> None:
    skips.append({"group": group, "item": item, "reason": reason, "url": url})
    log(f"  [SKIP] {group}/{item}: {reason}")


def save_group_skips(root: Path, group: str, skips: list[dict[str, Any]]) -> None:
    meta_dir = root / "_stage1_meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(
        meta_dir / f"skips_{group}.json",
        {"group": group, "updated_utc": utc_now_iso(), "skips": skips},
    )


# ---------------------------------------------------------------------------
# Fast Pure-Python + lxml OOXML (.xlsx) Reader (Zero openpyxl dependency!)
# ---------------------------------------------------------------------------

_XL_NS = {
    "s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
_COL_REF_RE = re.compile(r"^([A-Z]+)")


def _col_letters_to_idx(col: str) -> int:
    idx = 0
    for ch in col:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def xlsx_list_sheets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return list of (sheet_name, zip_member_path) from an OOXML workbook."""
    wb = etree.fromstring(zf.read("xl/workbook.xml"))
    rels = etree.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rmap = {el.attrib["Id"]: el.attrib["Target"] for el in rels}
    sheets: list[tuple[str, str]] = []
    for el in wb.findall(".//s:sheet", _XL_NS):
        name = el.attrib.get("name", "")
        rid = el.attrib.get(
            "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", ""
        )
        target = rmap.get(rid, "")
        if not target:
            continue
        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        if target in zf.namelist():
            sheets.append((name, target))
    return sheets


def xlsx_load_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    ss: list[str] = []
    with zf.open("xl/sharedStrings.xml") as fh:
        for _, elem in etree.iterparse(
            fh, events=("end",), tag="{http://schemas.openxmlformats.org/spreadsheetml/2006/main}si"
        ):
            ss.append("".join(elem.itertext()))
            elem.clear()
    return ss


def xlsx_iter_rows(
    zf: zipfile.ZipFile, member: str, shared_strings: list[str]
) -> list[tuple[int, dict[int, str]]]:
    """Stream-parse an OOXML worksheet into [(excel_row_num, {col_idx: str_value}), ...]."""
    ns_main = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    tag_row = ns_main + "row"
    tag_c = ns_main + "c"
    tag_v = ns_main + "v"
    tag_is = ns_main + "is"
    rows: list[tuple[int, dict[int, str]]] = []
    with zf.open(member) as fh:
        for _, row_el in etree.iterparse(fh, events=("end",), tag=tag_row):
            rnum = int(row_el.attrib.get("r", "0") or "0")
            cells: dict[int, str] = {}
            next_col = 0
            for c_el in row_el:
                if c_el.tag != tag_c:
                    continue
                ref = c_el.attrib.get("r", "")
                if ref:
                    m = _COL_REF_RE.match(ref)
                    col_idx = _col_letters_to_idx(m.group(1)) if m else next_col
                else:
                    col_idx = next_col
                next_col = col_idx + 1
                ctype = c_el.attrib.get("t")
                val = ""
                if ctype == "inlineStr":
                    is_el = c_el.find(tag_is)
                    if is_el is not None:
                        val = "".join(is_el.itertext())
                else:
                    v_el = c_el.find(tag_v)
                    if v_el is not None and v_el.text is not None:
                        raw = v_el.text
                        if ctype == "s" and raw.isdigit():
                            idx = int(raw)
                            val = shared_strings[idx] if 0 <= idx < len(shared_strings) else ""
                        else:
                            val = raw
                if val != "":
                    cells[col_idx] = val
            if cells:
                rows.append((rnum, cells))
            row_el.clear()
    return rows


# ---------------------------------------------------------------------------
# GROUP 1: CBOE Vol Surface & Bond Vol (+ Polite Yahoo ^MOVE Check)
# ---------------------------------------------------------------------------

CBOE_SERIES = ("VXTLT", "VIX9D", "VIX1D", "COR1M", "COR3M")


def harvest_cboe(root: Path) -> None:
    out_dir = root / "macros_cboe"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log("=== [1/12] Harvesting CBOE Vol Surface & Bond Vol ===")

    for sym in CBOE_SERIES:
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv"
        code, body, err = curl_fetch(url, timeout=30)
        if code != 200 or not body:
            record_skip(skips, "cboe", sym, f"HTTP {code}: {err}", url)
            continue
        text = body.decode("utf-8", "replace")
        df = pd.read_csv(io.StringIO(text))
        date_col = df.columns[0]
        parsed_dates = df[date_col].map(parse_any_date)
        df = df.loc[parsed_dates.notna()].copy()
        df["date"] = [d.isoformat() for d in parsed_dates.loc[parsed_dates.notna()]]
        # Strictly seal < 2024-01-01
        df = df.loc[df["date"] < SEAL_ISO].copy()
        # Normalize columns: keep date + numeric columns
        rename_cols = {}
        for c in df.columns:
            if c == "date" or c == date_col:
                continue
            clean = re.sub(r"[^A-Za-z0-9_]+", "_", c.strip()).strip("_").lower()
            rename_cols[c] = clean
            df[c] = pd.to_numeric(df[c], errors="coerce")
        keep = ["date"] + list(rename_cols.keys())
        df = (
            df[keep]
            .rename(columns=rename_cols)
            .drop_duplicates(subset=["date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_dir / f"{sym}.parquet")
        log(f"  CBOE {sym}: {len(df)} rows ({df['date'].min()} .. {df['date'].max()})")

    # Single polite check for Yahoo ^MOVE (gracefully skip if 429)
    move_url = "https://query1.finance.yahoo.com/v8/finance/chart/%5EMOVE?period1=946684800&period2=1704067200&interval=1d"
    code, body, err = curl_fetch(move_url, timeout=15, retries=0)
    if code == 200 and body:
        try:
            j = json.loads(body.decode("utf-8", "replace"))
            res = j["chart"]["result"][0]
            ts = res["timestamp"]
            q = res["indicators"]["quote"][0]
            rows = []
            for i, t in enumerate(ts):
                d = dt.datetime.fromtimestamp(t, tz=dt.UTC).date()
                if d < SEAL_DATE:
                    rows.append(
                        {
                            "date": d.isoformat(),
                            "open": q.get("open", [None])[i],
                            "high": q.get("high", [None])[i],
                            "low": q.get("low", [None])[i],
                            "close": q.get("close", [None])[i],
                        }
                    )
            mdf = (
                pd.DataFrame(rows)
                .drop_duplicates(subset=["date"])
                .sort_values("date")
                .reset_index(drop=True)
            )
            if len(mdf) > 0:
                write_parquet_atomic(mdf, out_dir / "MOVE_yahoo.parquet")
                log(f"  Yahoo ^MOVE: {len(mdf)} rows ({mdf['date'].min()} .. {mdf['date'].max()})")
            else:
                record_skip(skips, "cboe", "^MOVE", "empty result from Yahoo", move_url)
        except Exception as exc:
            record_skip(skips, "cboe", "^MOVE", f"parse error: {exc}", move_url)
    else:
        record_skip(
            skips,
            "cboe",
            "^MOVE",
            f"Yahoo HTTP {code} (gracefully skipped; VXTLT is primary bond vol)",
            move_url,
        )

    save_group_skips(root, "cboe", skips)


# ---------------------------------------------------------------------------
# GROUP 2: FRED via `curl -4` (NEVER touches BAML*)
# ---------------------------------------------------------------------------

FRED_SERIES: tuple[str, ...] = (
    # Funding, TIPS, Full Curve, Fin Conditions, Credit, Benchmarks
    "SOFR",
    "EFFR",
    "OBFR",
    "DFII5",
    "DFII10",
    "DFII20",
    "DFII30",
    "DGS1MO",
    "DGS6MO",
    "DGS1",
    "DGS5",
    "DGS20",
    "T5YIE",
    "ANFCI",
    "DBAA",
    "DAAA",
    "BAA10Y",
    "AAA10Y",
    "NASDAQCOM",
    "DTWEXBGS",
    "DCOILWTICO",
    "DCOILBRENTEU",
    "NFCI",
    "STLFSI4",
    "T10Y3M",
    # 17 Global FX (14 from #950 + 3 from #945)
    "DEXUSUK",
    "DEXCAUS",
    "DEXUSAL",
    "DEXSZUS",
    "DEXKOUS",
    "DEXHKUS",
    "DEXTAUS",
    "DTWEXAFEGS",
    "DTWEXEMEGS",
    "DEXCHUS",
    "DEXJPUS",
    "DEXUSEU",
    "DEXINUS",
    "DEXBZUS",
    "DEXMXUS",
    "DEXSDUS",
    "DEXNOUS",
    # 16 Commodities (13 from #950 + 3 from #945; any 404 logged gracefully)
    "DHHNGSP",
    "GASREGW",
    "WPU101707",
    "PCOPPUSDM",
    "PIORECRUSDM",
    "PSOYBUSDM",
    "PWHEAMTUSDM",
    "PMAIZMTUSDM",
    "PBARLUSDM",
    "PALUMUSDM",
    "PNICKUSDM",
    "PZINCUSDM",
    "PGOLDUSDM",
    "PCOALAUUSDM",
    "PRUBBUSDM",
    "PSUGAISAUSDM",
    # 6 CN FRED Supplements
    "CPALTT01CNM657N",
    "INTDSRCNM193N",
    "IRSTCI01CNM156N",
    "BSCICP03CNM665S",
    "CSCICP03CNM665S",
    "CCUSMA02CNM618N",
)


def _fetch_one_fred(series_id: str, out_dir: Path) -> tuple[str, str, int, str, str]:
    assert not series_id.upper().startswith("BAML"), (
        f"FORBIDDEN BAML overwrite attempt: {series_id}"
    )
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&coed=2023-12-31"
    code, body, err = curl_fetch(url, timeout=30, retries=3)
    if code != 200 or not body:
        return series_id, f"HTTP {code}: {err}", 0, "", ""
    text = body.decode("utf-8", "replace")
    if "<html" in text[:400].lower():
        return series_id, "HTML error response (likely 404)", 0, "", ""
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        return series_id, "malformed CSV (<2 cols)", 0, "", ""
    dcol, vcol = df.columns[0], df.columns[1]
    parsed = df[dcol].map(parse_any_date)
    mask = parsed.notna()
    df = df.loc[mask].copy()
    df["date"] = [d.isoformat() for d in parsed.loc[mask]]
    df["value"] = pd.to_numeric(df[vcol], errors="coerce")
    df = (
        df.loc[df["date"] < SEAL_ISO, ["date", "value"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(df) == 0:
        return series_id, "0 pre-2024 rows", 0, "", ""
    write_parquet_atomic(df, out_dir / f"{series_id}.parquet")
    return series_id, "ok", len(df), str(df["date"].iloc[0]), str(df["date"].iloc[-1])


def harvest_fred(root: Path) -> None:
    out_dir = root / "macros_fred"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(f"=== [2/12] Harvesting {len(FRED_SERIES)} FRED series via curl -4 (4 workers) ===")
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(_fetch_one_fred, sid, out_dir): sid for sid in FRED_SERIES}
        for fut in as_completed(futs):
            sid, status, n, dmin, dmax = fut.result()
            if status == "ok":
                ok_cnt += 1
            else:
                record_skip(
                    skips,
                    "fred",
                    sid,
                    status,
                    f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&coed=2023-12-31",
                )
    log(f"  FRED complete: {ok_cnt}/{len(FRED_SERIES)} saved, {len(skips)} skipped")
    save_group_skips(root, "fred", skips)


# ---------------------------------------------------------------------------
# GROUP 3: Eastmoney push2his (0.3s polite sleep)
# ---------------------------------------------------------------------------

EASTMONEY_KLINE_TARGETS: tuple[tuple[str, str, int], ...] = (
    # 6 CN Indices (fqt=0)
    ("CN_CSI300", "1.000300", 0),
    ("CN_CSI500", "1.000905", 0),
    ("CN_CSI1000", "1.000852", 0),
    ("CN_ChiNext", "0.399006", 0),
    ("CN_STAR50", "1.000688", 0),
    ("CN_SSE50", "1.000016", 0),
    # 4 Missing US GICS SPDRs (fqt=1) + Benchmarks
    ("US_XLY", "107.XLY", 1),
    ("US_XLB", "107.XLB", 1),
    ("US_XLRE", "107.XLRE", 1),
    ("US_XLC", "107.XLC", 1),
    ("US_IWM", "107.IWM", 1),
    ("US_TIP", "107.TIP", 1),
    ("GLOBAL_SPX", "100.SPX", 0),
    ("GLOBAL_NDX", "100.NDX", 0),
    ("GLOBAL_SX5E", "100.SX5E", 0),
    # Baltic Dry & Daily Commodity Futures + ETFs
    ("GLOBAL_BDI", "100.BDI", 0),
    ("US_BDRY", "107.BDRY", 1),
    ("FUT_GC00Y", "101.GC00Y", 0),
    ("FUT_CL00Y", "102.CL00Y", 0),
    ("FUT_SI00Y", "101.SI00Y", 0),
    ("FUT_NG00Y", "102.NG00Y", 0),
    ("FUT_HG00Y", "101.HG00Y", 0),
    ("FUT_ZW00Y", "103.ZW00Y", 0),
    ("FUT_ZC00Y", "103.ZC00Y", 0),
    ("FUT_ZS00Y", "103.ZS00Y", 0),
    ("US_SLV", "107.SLV", 1),
    ("US_UNG", "107.UNG", 1),
)


def harvest_eastmoney(root: Path) -> None:
    out_dir = root / "macros_eastmoney"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        f"=== [3/12] Harvesting {len(EASTMONEY_KLINE_TARGETS)} Eastmoney push2his daily "
        "series (0.3s polite sleep) ==="
    )
    for name, secid, fqt in EASTMONEY_KLINE_TARGETS:
        url = (
            "https://push2his.eastmoney.com/api/qt/stock/kline/get"
            f"?secid={urllib.parse.quote(secid)}&fields1=f1,f2,f3"
            f"&fields2=f51,f52,f53,f54,f55,f56,f57&klt=101&fqt={fqt}&beg=19900101&end=20231231"
        )
        code, body, err = curl_fetch(url, timeout=30, retries=3)
        time.sleep(0.3)
        if code != 200 or not body:
            record_skip(skips, "eastmoney", name, f"HTTP {code}: {err}", url)
            continue
        try:
            j = json.loads(body.decode("utf-8", "replace"))
            data = j.get("data") or {}
            klines = data.get("klines") or []
            if not klines:
                record_skip(skips, "eastmoney", name, "empty klines", url)
                continue
            recs = []
            for line in klines:
                parts = line.split(",")
                if len(parts) < 7:
                    continue
                d = parse_any_date(parts[0])
                if d is None or d >= SEAL_DATE:
                    continue
                recs.append(
                    {
                        "date": d.isoformat(),
                        "open": float(parts[1]),
                        "close": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "volume": float(parts[5]),
                        "amount": float(parts[6]),
                        "secid": secid,
                        "fqt": fqt,
                    }
                )
            df = (
                pd.DataFrame(recs)
                .drop_duplicates(subset=["date"])
                .sort_values("date")
                .reset_index(drop=True)
            )
            write_parquet_atomic(df, out_dir / f"{name}.parquet")
            log(f"  EM {name} ({secid}): {len(df)} rows ({df['date'].min()} .. {df['date'].max()})")
        except Exception as exc:
            record_skip(skips, "eastmoney", name, f"parse error: {exc}", url)

    save_group_skips(root, "eastmoney", skips)


# ---------------------------------------------------------------------------
# GROUP 4: Philadelphia Fed RTDSM Vintage Triangles + NY Fed GSCPI
# ---------------------------------------------------------------------------

PHILFED_FILES: tuple[str, ...] = (
    "routputQvQd.xlsx",
    "noutputQvQd.xlsx",
    "pQvQd.xlsx",
    "pconQvQd.xlsx",
    "RCONSQvQd.xlsx",
    "rconsMvQd.xlsx",
    "employMvMd.xlsx",
    "iptMvMd.xlsx",
    "rucQvMd.xlsx",
    "hstartsMvMd.xlsx",
    "cpiQvMd.xlsx",
    "m2QvMd.xlsx",
)

_PHILFED_Q_VINTAGE_RE = re.compile(r"(\d{2})Q([1-4])$", re.I)
_PHILFED_M_VINTAGE_RE = re.compile(r"(\d{2})M(\d{1,2})$", re.I)
_PHILFED_Q_OBS_RE = re.compile(r"^(\d{4}):Q([1-4])$", re.I)
_PHILFED_M_OBS_RE = re.compile(r"^(\d{4}):(\d{1,2})$")


def _parse_philfed_vintage_date(col_name: str) -> dt.date | None:
    """Convert PhilFed vintage header (e.g. ROUTPUT65Q4, EMPLOY23M12) to strict PIT vintage date."""
    s = col_name.strip()
    m = _PHILFED_Q_VINTAGE_RE.search(s)
    if m:
        yy, q = int(m.group(1)), int(m.group(2))
        year = 1900 + yy if yy >= 50 else 2000 + yy
        # PhilFed RTDSM quarterly vintages are released mid-quarter (Feb/May/Aug/Nov 15)
        month = {1: 2, 2: 5, 3: 8, 4: 11}[q]
        return dt.date(year, month, 15)
    m = _PHILFED_M_VINTAGE_RE.search(s)
    if m:
        yy, mo = int(m.group(1)), int(m.group(2))
        if not 1 <= mo <= 12:
            return None
        year = 1900 + yy if yy >= 50 else 2000 + yy
        return dt.date(year, mo, 15)
    return None


def _parse_philfed_obs_date(obs_str: str) -> dt.date | None:
    s = obs_str.strip()
    m = _PHILFED_Q_OBS_RE.match(s)
    if m:
        y, q = int(m.group(1)), int(m.group(2))
        mo = q * 3
        return dt.date(y, mo, calendar.monthrange(y, mo)[1])
    m = _PHILFED_M_OBS_RE.match(s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12:
            return dt.date(y, mo, calendar.monthrange(y, mo)[1])
    return parse_any_date(s)


def harvest_philfed(root: Path) -> None:
    out_dir = root / "macros_philfed_rtdsm"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        f"=== [4/12] Harvesting {len(PHILFED_FILES)} PhilFed RTDSM vintage triangles "
        "+ NY Fed GSCPI ==="
    )

    base = "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/real-time-data/data-files/xlsx/"
    for fn in PHILFED_FILES:
        url = base + fn
        code, body, err = curl_fetch(url, timeout=60, retries=3)
        if code != 200 or not body or body[:2] != b"PK":
            record_skip(skips, "philfed", fn, f"HTTP {code} len={len(body)} {err}", url)
            continue
        try:
            zf = zipfile.ZipFile(io.BytesIO(body))
            sheets = xlsx_list_sheets(zf)
            ss = xlsx_load_shared_strings(zf)
            rows = xlsx_iter_rows(zf, sheets[0][1], ss)
            if not rows:
                record_skip(skips, "philfed", fn, "empty sheet", url)
                continue
            header_cells = rows[0][1]
            # Identify valid pre-2024 vintage columns strictly
            valid_vintages: list[tuple[int, str, str]] = []
            for cidx, label in sorted(header_cells.items()):
                if cidx == 0:
                    continue
                vdate = _parse_philfed_vintage_date(label)
                if vdate is not None and vdate < SEAL_DATE:
                    valid_vintages.append((cidx, label.strip(), vdate.isoformat()))
            obs_dates: list[str] = []
            obs_periods: list[str] = []
            v_dates: list[str] = []
            v_labels: list[str] = []
            values: list[float] = []
            for _, cells in rows[1:]:
                obs_raw = cells.get(0, "").strip()
                obs_d = _parse_philfed_obs_date(obs_raw)
                if obs_d is None or obs_d >= SEAL_DATE:
                    continue
                obs_iso = obs_d.isoformat()
                for cidx, vlabel, viso in valid_vintages:
                    raw_v = cells.get(cidx)
                    if raw_v is None:
                        continue
                    sval = raw_v.strip()
                    if not sval or sval.upper() in ("#N/A", "NA", "N/A", "NAN", "."):
                        continue
                    try:
                        fval = float(sval)
                    except ValueError:
                        continue
                    if math.isnan(fval):
                        continue
                    obs_dates.append(obs_iso)
                    obs_periods.append(obs_raw)
                    v_dates.append(viso)
                    v_labels.append(vlabel)
                    values.append(fval)
            df = pd.DataFrame(
                {
                    "obs_date": obs_dates,
                    "obs_period": obs_periods,
                    "vintage_date": v_dates,
                    "vintage_label": v_labels,
                    "value": values,
                }
            )
            df = df.sort_values(["obs_date", "vintage_date"]).reset_index(drop=True)
            stem = fn.removesuffix(".xlsx")
            write_parquet_atomic(df, out_dir / f"{stem}.parquet")
            log(
                f"  PhilFed {stem}: {len(df):,} cells, {len(valid_vintages)} vintages "
                f"(obs {df['obs_date'].min()}..{df['obs_date'].max()}, "
                f"vint <= {df['vintage_date'].max()})"
            )
        except Exception as exc:
            record_skip(skips, "philfed", fn, f"parse error: {exc}", url)

    # NY Fed GSCPI (OLE2 .xls misnamed .xlsx -> convert via headless soffice in temp dir)
    gscpi_url = "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx"
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        raw_xls = td_path / "gscpi_data.xls"
        code, err = curl_download_file(gscpi_url, raw_xls, timeout=45)
        if code != 200:
            record_skip(skips, "philfed", "nyfed_gscpi", f"HTTP {code}: {err}", gscpi_url)
        else:
            try:
                conv_xlsx = raw_xls
                if raw_xls.read_bytes()[:2] != b"PK":
                    r = subprocess.run(
                        [
                            "soffice",
                            "--headless",
                            f"-env:UserInstallation=file://{td_path / 'lo_profile'}",
                            "--convert-to",
                            "xlsx",
                            "--outdir",
                            str(td_path),
                            str(raw_xls),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=45,
                    )
                    if r.returncode != 0:
                        raise RuntimeError(f"soffice failed rc={r.returncode}: {r.stderr}")
                    conv_xlsx = td_path / "gscpi_data.xlsx"
                zf = zipfile.ZipFile(conv_xlsx)
                sheets = xlsx_list_sheets(zf)
                ss = xlsx_load_shared_strings(zf)
                rows = xlsx_iter_rows(zf, sheets[0][1], ss)
                recs = []
                for _, cells in rows:
                    d = parse_any_date(cells.get(0, ""))
                    v_str = cells.get(1, "")
                    if d is None or d >= SEAL_DATE or not v_str:
                        continue
                    try:
                        val = float(v_str)
                    except ValueError:
                        continue
                    recs.append({"date": d.isoformat(), "gscpi": val})
                gdf = (
                    pd.DataFrame(recs)
                    .drop_duplicates(subset=["date"])
                    .sort_values("date")
                    .reset_index(drop=True)
                )
                write_parquet_atomic(gdf, out_dir / "nyfed_gscpi.parquet")
                log(f"  NYFed GSCPI: {len(gdf)} rows ({gdf['date'].min()} .. {gdf['date'].max()})")
            except Exception as exc:
                record_skip(skips, "philfed", "nyfed_gscpi", f"parse error: {exc}", gscpi_url)

    save_group_skips(root, "philfed", skips)


# ---------------------------------------------------------------------------
# GROUP 5: ALFRED Direct CSV Monthly Vintages via `curl -4`
# ---------------------------------------------------------------------------

ALFRED_SERIES: tuple[str, ...] = (
    "CPILFESL",
    "PCEPILFE",
    "PPIACO",
    "RSXFS",
    "CPIAUCSL",
    "GDPC1",
)


def _monthly_vintages(start_year: int = 1999, end_year: int = 2023) -> list[str]:
    vdates: list[str] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            last_day = calendar.monthrange(y, m)[1]
            vdates.append(f"{y:04d}-{m:02d}-{last_day:02d}")
    return vdates


def _fetch_alfred_vintage(
    series_id: str, vdate: str
) -> tuple[str, list[tuple[str, str, float]], str]:
    url = f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={series_id}&vintage_date={vdate}"
    code, body, err = curl_fetch(url, timeout=25, retries=3)
    if code != 200 or not body:
        return vdate, [], f"HTTP {code}: {err}"
    text = body.decode("utf-8", "replace")
    if "<html" in text[:300].lower():
        return vdate, [], "HTML error response"
    rows: list[tuple[str, str, float]] = []
    lines = text.splitlines()
    for line in lines[1:]:
        if not line or "," not in line:
            continue
        d_raw, v_raw = line.split(",", 1)
        d = parse_any_date(d_raw)
        if d is None or d >= SEAL_DATE:
            continue
        v_raw = v_raw.strip()
        if not v_raw or v_raw == ".":
            continue
        try:
            fval = float(v_raw)
        except ValueError:
            continue
        if not math.isnan(fval):
            rows.append((d.isoformat(), vdate, fval))
    return vdate, rows, ""


def harvest_alfred(root: Path) -> None:
    out_dir = root / "macros_alfred_pit"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    vintages = _monthly_vintages(1999, 2023)  # 300 monthly vintages <= 2023-12-31
    log(
        f"=== [5/12] Harvesting {len(ALFRED_SERIES)} ALFRED PIT series × "
        f"{len(vintages)} monthly vintages via curl -4 (4 workers) ==="
    )

    for sid in ALFRED_SERIES:
        out_path = out_dir / f"{sid}_pit_vintages.parquet"
        all_rows: list[tuple[str, str, float]] = []
        failed_v: list[str] = []
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(_fetch_alfred_vintage, sid, vd) for vd in vintages]
            for fut in as_completed(futs):
                vd, rows, err = fut.result()
                if err:
                    failed_v.append(f"{vd}:{err}")
                else:
                    all_rows.extend(rows)
        if not all_rows:
            record_skip(skips, "alfred", sid, f"0 rows fetched ({len(failed_v)} errors)")
            continue
        df = pd.DataFrame(all_rows, columns=["obs_date", "vintage_date", "value"])
        df = df.loc[(df["obs_date"] < SEAL_ISO) & (df["vintage_date"] < SEAL_ISO)]
        df = (
            df.drop_duplicates(subset=["obs_date", "vintage_date"])
            .sort_values(["obs_date", "vintage_date"])
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_path)
        dt_s = time.monotonic() - t0
        log(
            f"  ALFRED {sid}: {len(df):,} obs-vintage rows in {dt_s:.1f}s "
            f"(obs {df['obs_date'].min()}..{df['obs_date'].max()}, "
            f"vint {df['vintage_date'].min()}..{df['vintage_date'].max()}, failed={len(failed_v)})"
        )
        if failed_v:
            record_skip(
                skips,
                "alfred",
                f"{sid}_partial_vintages",
                f"{len(failed_v)}/300 vintages failed: {failed_v[:3]}",
            )

    save_group_skips(root, "alfred", skips)


# ---------------------------------------------------------------------------
# Eastmoney DataCenter Paginated Fetcher (Shared by Groups 6 & 11)
# ---------------------------------------------------------------------------


def fetch_eastmoney_datacenter(
    report_name: str,
    *,
    base_url: str = "https://datacenter-web.eastmoney.com/api/data/v1/get",
    filter_expr: str | None = None,
    sort_columns: str | None = None,
    sort_types: int | str = 1,
    page_size: int = 500,
    workers: int = 4,
) -> list[dict[str, Any]]:
    """Fetch all pages of an Eastmoney DataCenter report cleanly with retries."""

    def _build_url(page_num: int) -> str:
        params: dict[str, Any] = {
            "reportName": report_name,
            "columns": "ALL",
            "pageSize": page_size,
            "pageNumber": page_num,
        }
        if filter_expr:
            params["filter"] = filter_expr
        if sort_columns:
            params["sortColumns"] = sort_columns
            if isinstance(sort_types, int):
                ncols = len([c for c in sort_columns.split(",") if c.strip()])
                params["sortTypes"] = ",".join([str(sort_types)] * ncols)
            else:
                params["sortTypes"] = sort_types
        return f"{base_url}?{urllib.parse.urlencode(params)}"

    def _get_page(page_num: int) -> tuple[int, list[dict[str, Any]], int]:
        url = _build_url(page_num)
        for attempt in range(5):
            code, body, _ = curl_fetch(url, timeout=45, retries=2)
            if code == 200 and body:
                try:
                    j = json.loads(body.decode("utf-8", "replace"))
                    res = j.get("result") or {}
                    data = res.get("data") or []
                    pages = int(res.get("pages") or 0)
                    if j.get("success") or data:
                        return page_num, data, pages
                except Exception:
                    pass
            time.sleep(min(1.5 * (2**attempt), 15.0))
        raise RuntimeError(f"Eastmoney {report_name} page {page_num} failed after retries")

    _, page1, total_pages = _get_page(1)
    if total_pages <= 1:
        return page1
    all_pages: dict[int, list[dict[str, Any]]] = {1: page1}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_get_page, p): p for p in range(2, total_pages + 1)}
        for fut in as_completed(futs):
            pnum, rows, _ = fut.result()
            all_pages[pnum] = rows
    out: list[dict[str, Any]] = []
    for p in range(1, total_pages + 1):
        out.extend(all_pages.get(p, []))
    return out


def _vectorized_iso_dates(series: pd.Series) -> pd.Series:
    """Fast vectorized conversion of date/datetime/ISO strings to YYYY-MM-DD (None on fail)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        s = pd.to_datetime(series, utc=False, errors="coerce")
        return s.dt.strftime("%Y-%m-%d").where(s.notna(), None)
    # Check if PyArrow date32/date64 or Python dt.date objects
    non_null = series.dropna()
    if len(non_null) == 0:
        return pd.Series([None] * len(series), index=series.index, dtype=object)
    sample = non_null.iloc[0]
    if isinstance(sample, (dt.date, dt.datetime, pd.Timestamp)):
        return series.map(lambda x: x.strftime("%Y-%m-%d") if pd.notna(x) else None)
    # Fast path for already-ISO strings (e.g. '2023-12-29' or '2023-12-29 00:00:00')
    s_str = series.astype(str).str.strip()
    iso_mask = s_str.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
    if iso_mask.sum() == len(non_null):
        return s_str.str.slice(0, 10).where(series.notna() & iso_mask, None)
    return series.map(lambda x: d.isoformat() if (d := parse_any_date(x)) is not None else None)


def seal_dataframe_date_columns(
    df: pd.DataFrame,
    required_date_cols: tuple[str, ...],
    optional_date_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Strictly seal a DataFrame < 2024-01-01 across required and optional date columns.

    - Required date columns MUST parse and MUST be strictly < 2024-01-01.
    - Optional date columns, whenever non-null and parseable, MUST also be strictly < 2024-01-01.
    """
    if df.empty:
        return df
    mask = pd.Series(True, index=df.index)
    for col in required_date_cols:
        if col not in df.columns:
            continue
        iso = _vectorized_iso_dates(df[col])
        mask &= iso.notna() & (iso < SEAL_ISO)
        df[col] = iso
    for col in optional_date_cols:
        if col not in df.columns:
            continue
        raw = df[col]
        iso = _vectorized_iso_dates(raw)
        bad = iso.notna() & (iso >= SEAL_ISO)
        mask &= ~bad
        # Keep ISO string where parsed, None where null, original string if non-date text
        non_parsed_text = raw.where(
            raw.notna() & ~raw.astype(str).str.strip().isin(["", "None", "nan"]), None
        )
        df[col] = iso.where(iso.notna(), non_parsed_text)
    return df.loc[mask].reset_index(drop=True)


# ---------------------------------------------------------------------------
# GROUP 6: China Macro & CGB Yield Curve
# ---------------------------------------------------------------------------

EM_NBS_TABLES: tuple[tuple[str, str], ...] = (
    ("em_nbs_pmi", "RPT_ECONOMY_PMI"),
    ("em_nbs_ppi", "RPT_ECONOMY_PPI"),
    ("em_nbs_cpi", "RPT_ECONOMY_CPI"),
    ("em_nbs_gdp", "RPT_ECONOMY_GDP"),
    ("em_nbs_total_retail", "RPT_ECONOMY_TOTAL_RETAIL"),
    ("em_nbs_indus_grow", "RPT_ECONOMY_INDUS_GROW"),
    ("em_nbs_currency_supply", "RPT_ECONOMY_CURRENCY_SUPPLY"),
    ("em_nbs_rmb_loan", "RPT_ECONOMY_RMB_LOAN"),
    ("em_nbs_gold_currency", "RPT_ECONOMY_GOLD_CURRENCY"),
    ("em_nbs_customs", "RPT_ECONOMY_CUSTOMS"),
    ("em_nbs_asset_invest", "RPT_ECONOMY_ASSET_INVEST"),
    ("em_nbs_deposit_reserve", "RPT_ECONOMY_DEPOSIT_RESERVE"),
    ("em_nbs_house_price", "RPT_ECONOMY_HOUSE_PRICE"),
)


def harvest_cn_macro(root: Path) -> None:
    out_dir = root / "macros_cn"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        "=== [6/12] Harvesting China Macro, CGB Curve (ChinaBond + EM), "
        "MOFCOM TSF, LPR, SHIBOR & 13 NBS Tables ==="
    )

    # 6.1 Official ChinaBond CGB Yield Curve (2006..2023)
    cb_rows: list[dict[str, Any]] = []
    for year in range(2006, 2024):
        url = (
            f"https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/historyQuery"
            f"?startDate={year}-01-01&endDate={year}-12-31&gjqx=0&qxId=ycqx&locale=cn_ZH"
        )
        code, body, err = curl_fetch(url, timeout=45, retries=3)
        time.sleep(0.25)
        if code != 200 or not body:
            record_skip(skips, "cn_macro", f"chinabond_{year}", f"HTTP {code}: {err}", url)
            continue
        try:
            doc = lxml_html.fromstring(body.decode("utf-8", "replace"))
            tables = doc.xpath("//table")
            for tbl in tables:
                trs = tbl.xpath(".//tr")
                if len(trs) < 2:
                    continue
                hdr = [c.text_content().strip() for c in trs[0].xpath("./th|./td")]
                if "日期" not in hdr:
                    continue
                for tr in trs[1:]:
                    vals = [c.text_content().strip() for c in tr.xpath("./th|./td")]
                    if len(vals) < 10:
                        continue
                    d = parse_any_date(vals[1])
                    if d is None or d >= SEAL_DATE:
                        continue
                    rec: dict[str, Any] = {"curve_name": vals[0], "date": d.isoformat()}
                    for k, raw_v in zip(
                        ("y_3m", "y_6m", "y_1y", "y_3y", "y_5y", "y_7y", "y_10y", "y_30y"),
                        vals[2:10],
                        strict=True,
                    ):
                        try:
                            rec[k] = float(raw_v) if raw_v and raw_v != "--" else math.nan
                        except ValueError:
                            rec[k] = math.nan
                    cb_rows.append(rec)
        except Exception as exc:
            record_skip(skips, "cn_macro", f"chinabond_{year}", f"parse error: {exc}", url)
    if cb_rows:
        cb_df = (
            pd.DataFrame(cb_rows)
            .drop_duplicates(subset=["curve_name", "date"])
            .sort_values(["date", "curve_name"])
            .reset_index(drop=True)
        )
        write_parquet_atomic(cb_df, out_dir / "chinabond_cgb_curve.parquet")
        log(
            f"  ChinaBond CGB curve: {len(cb_df):,} rows "
            f"({cb_df['date'].min()} .. {cb_df['date'].max()})"
        )

    # 6.2 Eastmoney RPTA_WEB_TREASURYYIELD (CN+US 2Y/5Y/10Y/30Y mirror, 1990..2023)
    try:
        rows = fetch_eastmoney_datacenter(
            "RPTA_WEB_TREASURYYIELD",
            filter_expr="(SOLAR_DATE<'2024-01-01')",
            sort_columns="SOLAR_DATE",
            sort_types=1,
            workers=4,
        )
        df = pd.DataFrame(rows)
        df = seal_dataframe_date_columns(df, required_date_cols=("SOLAR_DATE",))
        df = (
            df.rename(columns={"SOLAR_DATE": "date"})
            .drop_duplicates(subset=["date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_dir / "em_treasury_yield.parquet")
        log(f"  EM TreasuryYield: {len(df):,} rows ({df['date'].min()} .. {df['date'].max()})")
    except Exception as exc:
        record_skip(skips, "cn_macro", "em_treasury_yield", str(exc))

    # 6.3 MOFCOM CN TSF (社融增量)
    tsf_url = "https://data.mofcom.gov.cn/datamofcom/front/gnmy/shrzgmQuery"
    code, body, err = curl_fetch(tsf_url, timeout=30, retries=3, post_empty=True)
    if code == 200 and body:
        try:
            items = json.loads(body.decode("utf-8", "replace"))
            df = pd.DataFrame(items)
            df = seal_dataframe_date_columns(df, required_date_cols=("date",))
            df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
            write_parquet_atomic(df, out_dir / "mofcom_cn_tsf.parquet")
            log(f"  MOFCOM CN TSF: {len(df)} rows ({df['date'].min()} .. {df['date'].max()})")
        except Exception as exc:
            record_skip(skips, "cn_macro", "mofcom_cn_tsf", f"parse error: {exc}", tsf_url)
    else:
        record_skip(skips, "cn_macro", "mofcom_cn_tsf", f"HTTP {code}: {err}", tsf_url)

    # 6.4 Eastmoney LPR & PBOC Benchmark Rates (RPTA_WEB_RATE)
    try:
        rows = fetch_eastmoney_datacenter(
            "RPTA_WEB_RATE",
            filter_expr="(TRADE_DATE<'2024-01-01')",
            sort_columns="TRADE_DATE",
            sort_types=1,
            workers=2,
        )
        df = pd.DataFrame(rows)
        df = seal_dataframe_date_columns(df, required_date_cols=("TRADE_DATE",))
        df = (
            df.rename(columns={"TRADE_DATE": "date"})
            .drop_duplicates(subset=["date"])
            .sort_values("date")
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_dir / "em_lpr_pboc_rate.parquet")
        log(f"  EM LPR/PBOC Rate: {len(df)} rows ({df['date'].min()} .. {df['date'].max()})")
    except Exception as exc:
        record_skip(skips, "cn_macro", "em_lpr_pboc_rate", str(exc))

    # 6.5 Eastmoney SHIBOR / CHIBOR (RPT_IMP_INTRESTRATEN)
    try:
        rows = fetch_eastmoney_datacenter(
            "RPT_IMP_INTRESTRATEN",
            filter_expr="(REPORT_DATE<'2024-01-01')",
            sort_columns="REPORT_DATE,INDICATOR_ID",
            sort_types=1,
            workers=6,
        )
        df = pd.DataFrame(rows)
        df = seal_dataframe_date_columns(df, required_date_cols=("REPORT_DATE",))
        df = (
            df.rename(columns={"REPORT_DATE": "date"})
            .sort_values(["date", "INDICATOR_ID"])
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_dir / "em_shibor_chibor.parquet")
        log(f"  EM SHIBOR/CHIBOR: {len(df):,} rows ({df['date'].min()} .. {df['date'].max()})")
    except Exception as exc:
        record_skip(skips, "cn_macro", "em_shibor_chibor", str(exc))

    # 6.6 All 13 Eastmoney NBS Macro Tables
    for fname, rpt in EM_NBS_TABLES:
        try:
            # Use server-side REPORT_DATE<'2024-01-01' where supported, fallback unfiltered if empty
            try:
                rows = fetch_eastmoney_datacenter(
                    rpt,
                    filter_expr="(REPORT_DATE<'2024-01-01')",
                    sort_columns="REPORT_DATE",
                    sort_types=1,
                    workers=4,
                )
            except Exception:
                rows = []
            if not rows:
                rows = fetch_eastmoney_datacenter(
                    rpt,
                    filter_expr=None,
                    sort_columns="REPORT_DATE",
                    sort_types=1,
                    workers=4,
                )
            df = pd.DataFrame(rows)
            # Detect ALL date-like columns and seal strictly < 2024-01-01!
            opt_dates = tuple(
                c
                for c in df.columns
                if c != "REPORT_DATE"
                and any(tok in c.upper() for tok in ("DATE", "TIME", "UPD", "DAY"))
            )
            df = seal_dataframe_date_columns(
                df, required_date_cols=("REPORT_DATE",), optional_date_cols=opt_dates
            )
            df = (
                df.rename(columns={"REPORT_DATE": "date"})
                .sort_values("date")
                .reset_index(drop=True)
            )
            write_parquet_atomic(df, out_dir / f"{fname}.parquet")
            log(
                f"  EM NBS {fname} ({rpt}): {len(df):,} rows "
                f"({df['date'].min()} .. {df['date'].max()})"
            )
        except Exception as exc:
            record_skip(skips, "cn_macro", f"{fname}:{rpt}", str(exc))

    save_group_skips(root, "cn_macro", skips)


# ---------------------------------------------------------------------------
# GROUP 7: JKP Global Factor Data (US + CN + All-Countries, Direct S3 Parquet)
# ---------------------------------------------------------------------------

JKP_TARGETS: tuple[tuple[str, str], ...] = (
    ("usa_all_factors_daily_vw_cap.parquet", "[usa]_[all_factors]_[daily]_[vw_cap].parquet"),
    ("usa_all_themes_daily_vw_cap.parquet", "[usa]_[all_themes]_[daily]_[vw_cap].parquet"),
    ("chn_all_factors_daily_vw_cap.parquet", "[chn]_[all_factors]_[daily]_[vw_cap].parquet"),
    ("chn_all_factors_monthly_vw_cap.parquet", "[chn]_[all_factors]_[monthly]_[vw_cap].parquet"),
    ("chn_all_themes_daily_vw_cap.parquet", "[chn]_[all_themes]_[daily]_[vw_cap].parquet"),
    (
        "all_countries_all_themes_daily_vw_cap.parquet",
        "[all_countries]_[all_themes]_[daily]_[vw_cap].parquet",
    ),
    (
        "all_countries_all_factors_monthly_vw_cap.parquet",
        "[all_countries]_[all_factors]_[monthly]_[vw_cap].parquet",
    ),
    (
        "portfolios_usa_all_factors_monthly_vw_cap.parquet",
        "portfolios/[usa]_[all_factors]_[monthly]_[vw_cap].parquet",
    ),
    (
        "portfolios_chn_all_factors_monthly_vw_cap.parquet",
        "portfolios/[chn]_[all_factors]_[monthly]_[vw_cap].parquet",
    ),
    (
        "industry_usa_gics_monthly_vw_cap.parquet",
        "industry/[usa]_[gics]_[monthly]_[vw_cap].parquet",
    ),
    (
        "industry_chn_gics_monthly_vw_cap.parquet",
        "industry/[chn]_[gics]_[monthly]_[vw_cap].parquet",
    ),
)


def harvest_jkp(root: Path) -> None:
    out_dir = root / "factors_jkp"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        f"=== [7/12] Harvesting {len(JKP_TARGETS)} JKP Global Factor Parquet "
        "tables (US + CN + All-Countries) ==="
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for local_name, remote_rel in JKP_TARGETS:
            encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in remote_rel.split("/"))
            url = f"https://data.jkpfactors.com/public/{encoded}"
            tmp_file = td_path / local_name
            code, err = curl_download_file(url, tmp_file, timeout=180)
            if code != 200:
                record_skip(skips, "jkp", local_name, f"HTTP {code}: {err}", url)
                continue
            try:
                df = pd.read_parquet(tmp_file)
                dcol = (
                    "date"
                    if "date" in df.columns
                    else [c for c in df.columns if "date" in c.lower()][0]
                )
                df = seal_dataframe_date_columns(df, required_date_cols=(dcol,))
                if dcol != "date":
                    df = df.rename(columns={dcol: "date"})
                df = df.sort_values("date").reset_index(drop=True)
                write_parquet_atomic(df, out_dir / local_name)
                tmp_file.unlink(missing_ok=True)
                log(
                    f"  JKP {local_name}: {len(df):,} rows "
                    f"({df['date'].min()} .. {df['date'].max()})"
                )
            except Exception as exc:
                record_skip(skips, "jkp", local_name, f"parse/seal error: {exc}", url)

    save_group_skips(root, "jkp", skips)


# ---------------------------------------------------------------------------
# GROUP 8: OpenAssetPricing (`OpenSourceAP/CrossSection` on HuggingFace)
# ---------------------------------------------------------------------------

OAP_TARGETS: tuple[tuple[str, str, str | None], ...] = (
    ("SignalDoc.parquet", "SignalDoc.parquet", None),
    ("PredictorLSretWide.parquet", "Portfolios/Full Sets OP/PredictorLSretWide.parquet", "date"),
    ("PredictorPortsFull.parquet", "Portfolios/Full Sets OP/PredictorPortsFull.parquet", "date"),
    ("PlaceboPortsFull.parquet", "Portfolios/Full Sets OP/PlaceboPortsFull.parquet", "date"),
    (
        "PredictorAltPorts_DecilesVW.parquet",
        "Portfolios/Full Sets Alt/PredictorAltPorts_DecilesVW.parquet",
        "date",
    ),
    ("DailyPortfolios_PredictorVW.parquet", "DailyPortfolios/PredictorVW.parquet", "date"),
)


def harvest_oap(root: Path) -> None:
    out_dir = root / "factors_oap"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        f"=== [8/12] Harvesting {len(OAP_TARGETS)} OpenAssetPricing "
        "(Chen & Zimmermann) core Parquet tables ==="
    )

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for local_name, hf_rel, expected_dcol in OAP_TARGETS:
            encoded = "/".join(urllib.parse.quote(seg, safe="") for seg in hf_rel.split("/"))
            url = (
                f"https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/{encoded}"
            )
            tmp_file = td_path / local_name
            code, err = curl_download_file(url, tmp_file, timeout=300)
            if code != 200:
                record_skip(skips, "oap", local_name, f"HTTP {code}: {err}", url)
                continue
            try:
                df = pd.read_parquet(tmp_file)
                if expected_dcol is None:
                    # SignalDoc metadata table (no time-series observations)
                    write_parquet_atomic(df, out_dir / local_name)
                    log(f"  OAP {local_name}: {len(df):,} metadata rows (cols={len(df.columns)})")
                else:
                    dcol = (
                        expected_dcol
                        if expected_dcol in df.columns
                        else (
                            "yyyymm"
                            if "yyyymm" in df.columns
                            else [c for c in df.columns if "date" in c.lower()][0]
                        )
                    )
                    if dcol == "yyyymm":
                        df = df.loc[pd.to_numeric(df["yyyymm"], errors="coerce") <= 202312].copy()
                        df["date"] = df["yyyymm"].map(
                            lambda x: (
                                parse_any_date(str(int(x))).isoformat() if pd.notna(x) else None
                            )
                        )
                        df = df.loc[df["date"].notna() & (df["date"] < SEAL_ISO)].reset_index(
                            drop=True
                        )
                    else:
                        df = seal_dataframe_date_columns(df, required_date_cols=(dcol,))
                        if dcol != "date":
                            df = df.rename(columns={dcol: "date"})
                    df = df.sort_values("date").reset_index(drop=True)
                    write_parquet_atomic(df, out_dir / local_name)
                    log(
                        f"  OAP {local_name}: {len(df):,} rows "
                        f"({df['date'].min()} .. {df['date'].max()})"
                    )
                tmp_file.unlink(missing_ok=True)
            except Exception as exc:
                record_skip(skips, "oap", local_name, f"parse/seal error: {exc}", url)

    save_group_skips(root, "oap", skips)


# ---------------------------------------------------------------------------
# GROUP 9: AQR Data Sets (All 9 .xlsx Workbooks -> Sealed Parquets)
# ---------------------------------------------------------------------------

AQR_WORKBOOKS: tuple[tuple[str, str], ...] = (
    ("bab_daily", "Betting-Against-Beta-Equity-Factors-Daily.xlsx"),
    ("bab_monthly", "Betting-Against-Beta-Equity-Factors-Monthly.xlsx"),
    ("qmj_daily", "Quality-Minus-Junk-Factors-Daily.xlsx"),
    ("qmj_monthly", "Quality-Minus-Junk-Factors-Monthly.xlsx"),
    ("hml_devil_daily", "The-Devil-in-HMLs-Details-Factors-Daily.xlsx"),
    ("hml_devil_monthly", "The-Devil-in-HMLs-Details-Factors-Monthly.xlsx"),
    ("vme_monthly", "Value-and-Momentum-Everywhere-Factors-Monthly.xlsx"),
    ("tsmom_monthly", "Time-Series-Momentum-Factors-Monthly.xlsx"),
    ("century_factor_premia_monthly", "Century-of-Factor-Premia-Monthly.xlsx"),
)

AQR_SKIP_SHEET_TOKENS = (
    "definition",
    "data source",
    "sources and",
    "disclosure",
    "additional global",
)


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _parse_aqr_sheet(rows: list[tuple[int, dict[int, str]]]) -> pd.DataFrame | None:
    """Detect header & first date row in an AQR sheet, parse numerics, seal < 2024-01-01."""
    first_data_idx: int | None = None
    for i, (_, cells) in enumerate(rows[:60]):
        c0 = cells.get(0, "").strip()
        d = parse_any_date(c0)
        if d is not None and 1900 <= d.year <= 2030:
            # Verify next row also starts with a date
            if i + 1 < len(rows):
                d2 = parse_any_date(rows[i + 1][1].get(0, "").strip())
                if d2 is not None and 1900 <= d2.year <= 2030:
                    first_data_idx = i
                    break
    if first_data_idx is None or first_data_idx == 0:
        return None

    # Header row is the last row before first_data_idx with >= 1 non-empty column in col >= 1
    hdr_cells: dict[int, str] = {}
    for j in range(first_data_idx - 1, max(-1, first_data_idx - 6), -1):
        cand = rows[j][1]
        if any(k >= 1 and v.strip() for k, v in cand.items()):
            hdr_cells = cand
            break
    if not hdr_cells:
        return None

    col_indices = sorted(k for k in hdr_cells.keys() if k >= 1 and hdr_cells[k].strip())
    raw_names = [hdr_cells[k].strip() for k in col_indices]
    # Deduplicate column names cleanly
    seen: dict[str, int] = {}
    col_names: list[str] = []
    for nm in raw_names:
        clean = re.sub(r"\s+", " ", nm).strip()
        if clean in seen:
            seen[clean] += 1
            col_names.append(f"{clean}_{seen[clean]}")
        else:
            seen[clean] = 0
            col_names.append(clean)

    dates: list[str] = []
    col_data: list[list[float]] = [[] for _ in col_indices]
    for _, cells in rows[first_data_idx:]:
        d = parse_any_date(cells.get(0, "").strip())
        if d is None:
            continue
        if d >= SEAL_DATE:
            continue
        dates.append(d.isoformat())
        for pos, cidx in enumerate(col_indices):
            raw_v = cells.get(cidx, "").strip()
            if not raw_v:
                col_data[pos].append(math.nan)
            else:
                try:
                    col_data[pos].append(float(raw_v))
                except ValueError:
                    col_data[pos].append(math.nan)

    if not dates:
        return None
    out: dict[str, Any] = {"date": dates}
    for nm, vals in zip(col_names, col_data, strict=True):
        out[nm] = vals
    df = pd.DataFrame(out)
    # Drop rows that are completely NaN across all factor columns
    val_cols = [c for c in df.columns if c != "date"]
    df = (
        df.dropna(subset=val_cols, how="all")
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    return df if len(df) > 0 else None


def harvest_aqr(root: Path) -> None:
    out_dir = root / "factors_aqr"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        f"=== [9/12] Harvesting {len(AQR_WORKBOOKS)} AQR workbooks "
        "(streaming OOXML -> sealed Parquet) ==="
    )

    # Keep primary factor sheet per workbook + one canonical copy of shared
    # global control factors (MKT, SMB, HML FF, UMD, ME(t-1), RF) per frequency.
    shared_written: set[tuple[str, str]] = set()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for prefix, fn in AQR_WORKBOOKS:
            url = f"https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/{fn}"
            tmp_xlsx = td_path / fn
            code, err = curl_download_file(url, tmp_xlsx, timeout=180)
            if code != 200:
                record_skip(skips, "aqr", prefix, f"HTTP {code}: {err}", url)
                continue
            freq = "daily" if "daily" in prefix else "monthly"
            try:
                zf = zipfile.ZipFile(tmp_xlsx)
                sheets = xlsx_list_sheets(zf)
                ss = xlsx_load_shared_strings(zf)
                saved_sheets = 0
                for sh_name, member in sheets:
                    low = sh_name.lower()
                    if any(tok in low for tok in AQR_SKIP_SHEET_TOKENS):
                        continue
                    slug = _slugify(sh_name)
                    # Deduplicate identical companion sheets across BAB/QMJ/HML-Devil workbooks
                    if slug in (
                        "mkt",
                        "smb",
                        "hml_ff",
                        "hml_devil",
                        "umd",
                        "me_t_1",
                        "rf",
                    ) and prefix.startswith(("qmj_", "hml_devil_")):
                        if slug == "hml_devil" and prefix.startswith("hml_devil_"):
                            pass  # Always keep HML Devil primary sheet from its own workbook
                        elif (freq, slug) in shared_written:
                            continue
                    rows = xlsx_iter_rows(zf, member, ss)
                    df = _parse_aqr_sheet(rows)
                    if df is None:
                        continue
                    out_name = f"aqr_{prefix}__{slug}.parquet"
                    write_parquet_atomic(df, out_dir / out_name)
                    shared_written.add((freq, slug))
                    saved_sheets += 1
                    log(
                        f"  AQR {out_name}: {len(df):,} rows × "
                        f"{len(df.columns) - 1} cols ({df['date'].min()} .. {df['date'].max()})"
                    )
                if saved_sheets == 0:
                    record_skip(skips, "aqr", prefix, "no data sheets parsed", url)
            except Exception as exc:
                record_skip(skips, "aqr", prefix, f"parse error: {exc}", url)
            finally:
                tmp_xlsx.unlink(missing_ok=True)

    save_group_skips(root, "aqr", skips)


# ---------------------------------------------------------------------------
# GROUP 10: Kenneth French Data Library Extras
# ---------------------------------------------------------------------------

KF_ZIPS: tuple[str, ...] = (
    # Daily US ST/LT Reversal
    "F-F_ST_Reversal_Factor_daily_CSV.zip",
    "F-F_LT_Reversal_Factor_daily_CSV.zip",
    # Monthly US Univariate Carry/Val/Risk/Accruals
    "Portfolios_Formed_on_D-P_CSV.zip",
    "Portfolios_Formed_on_NI_CSV.zip",
    "Portfolios_Formed_on_E-P_CSV.zip",
    "Portfolios_Formed_on_CF-P_CSV.zip",
    "Portfolios_Formed_on_BETA_CSV.zip",
    "Portfolios_Formed_on_VAR_CSV.zip",
    "Portfolios_Formed_on_RESVAR_CSV.zip",
    "Portfolios_Formed_on_AC_CSV.zip",
    # Daily International 5F + Mom
    "Developed_5_Factors_Daily_CSV.zip",
    "Developed_Mom_Factor_Daily_CSV.zip",
    "Developed_ex_US_5_Factors_Daily_CSV.zip",
    "Developed_ex_US_Mom_Factor_Daily_CSV.zip",
    "Europe_5_Factors_Daily_CSV.zip",
    "Europe_Mom_Factor_Daily_CSV.zip",
    "Japan_5_Factors_Daily_CSV.zip",
    "Japan_Mom_Factor_Daily_CSV.zip",
    "Asia_Pacific_ex_Japan_5_Factors_Daily_CSV.zip",
    "Asia_Pacific_ex_Japan_MOM_Factor_Daily_CSV.zip",
    "North_America_5_Factors_Daily_CSV.zip",
    "North_America_Mom_Factor_Daily_CSV.zip",
    # Monthly Emerging Markets 5F + Mom
    "Emerging_5_Factors_CSV.zip",
    "Emerging_MOM_Factor_CSV.zip",
)


def _parse_kf_first_table(csv_text: str) -> pd.DataFrame | None:
    """Parse primary (VW Monthly/Daily) table from a Ken French CSV, sealed < 2024-01-01."""
    lines = csv_text.splitlines()
    header: list[str] | None = None
    rows: list[list[str]] = []
    started = False
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not started:
            # First data row starts with 6-digit YYYYMM or 8-digit YYYYMMDD followed by comma
            m = re.match(r"^(\d{6}|\d{8})\s*,", stripped)
            if m:
                # Header is previous non-empty comma-separated line
                for j in range(i - 1, max(-1, i - 4), -1):
                    if "," in lines[j]:
                        header = [c.strip() for c in lines[j].split(",")]
                        break
                if header is None:
                    return None
                started = True
                rows.append([c.strip() for c in stripped.split(",")])
        else:
            m = re.match(r"^(\d{6}|\d{8})\s*,", stripped)
            if not m:
                # End of first (primary VW) table; stop before EW/Annual sections
                break
            rows.append([c.strip() for c in stripped.split(",")])

    if not header or not rows:
        return None
    ncol = len(rows[0])
    if len(header) < ncol:
        header = ["date"] + header[1:] + [f"col_{k}" for k in range(len(header), ncol)]
    else:
        header = ["date"] + [h if h else f"col_{k}" for k, h in enumerate(header[1:ncol], start=1)]

    # Deduplicate header names
    seen: dict[str, int] = {}
    clean_hdr: list[str] = []
    for h in header:
        nm = re.sub(r"\s+", "_", h.strip())
        if nm in seen:
            seen[nm] += 1
            clean_hdr.append(f"{nm}_{seen[nm]}")
        else:
            seen[nm] = 0
            clean_hdr.append(nm)

    recs: list[dict[str, Any]] = []
    for r in rows:
        if len(r) != ncol:
            continue
        d = parse_any_date(r[0])
        if d is None or d >= SEAL_DATE:
            continue
        rec: dict[str, Any] = {"date": d.isoformat()}
        for col, raw_v in zip(clean_hdr[1:], r[1:], strict=True):
            try:
                v = float(raw_v)
                # Ken French sentinel missing values: -99.99 or -999
                rec[col] = math.nan if v <= -99.0 else v
            except ValueError:
                rec[col] = math.nan
        recs.append(rec)
    if not recs:
        return None
    return (
        pd.DataFrame(recs)
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )


def harvest_kf(root: Path) -> None:
    out_dir = root / "factors_kf"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(f"=== [10/12] Harvesting {len(KF_ZIPS)} Kenneth French extra factor/portfolio tables ===")

    for zname in KF_ZIPS:
        url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{zname}"
        code, body, err = curl_fetch(url, timeout=30, retries=3)
        if code != 200 or not body or body[:2] != b"PK":
            record_skip(skips, "kf", zname, f"HTTP {code}: {err}", url)
            continue
        try:
            zf = zipfile.ZipFile(io.BytesIO(body))
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            text = zf.read(csv_names[0]).decode("latin-1", "replace")
            df = _parse_kf_first_table(text)
            if df is None or len(df) == 0:
                record_skip(skips, "kf", zname, "0 pre-2024 rows parsed", url)
                continue
            stem = zname.removesuffix("_CSV.zip")
            write_parquet_atomic(df, out_dir / f"{stem}.parquet")
            log(
                f"  KF {stem}: {len(df):,} rows × {len(df.columns) - 1} cols "
                f"({df['date'].min()} .. {df['date'].max()})"
            )
        except Exception as exc:
            record_skip(skips, "kf", zname, f"parse error: {exc}", url)

    save_group_skips(root, "kf", skips)


# ---------------------------------------------------------------------------
# GROUP 11: CN PIT Equity Carry (Share Capital incl. Delisted, Dividends, Buybacks)
# ---------------------------------------------------------------------------


def harvest_cn_pit_carry(root: Path) -> None:
    out_dir = root / "cn_pit_carry"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    log(
        "=== [11/12] Harvesting CN PIT Equity Carry (Share Capital incl. delisted, "
        "Dividends, Buybacks) ==="
    )

    # 11.1 CN Share Capital (RPT_F10_EH_EQUITY — verified includes delisted!)
    # STRICT PIT SEAL: END_DATE < 2024-01-01 AND optional NOTICE_DATE/LISTING_DATE < 2024-01-01!
    try:
        t0 = time.monotonic()
        rows = fetch_eastmoney_datacenter(
            "RPT_F10_EH_EQUITY",
            base_url="https://datacenter.eastmoney.com/securities/api/data/v1/get",
            filter_expr="(END_DATE<'2024-01-01')",
            sort_columns="END_DATE,SECUCODE",
            sort_types=1,
            workers=8,
        )
        df = pd.DataFrame(rows)
        n_raw = len(df)
        df = seal_dataframe_date_columns(
            df,
            required_date_cols=("END_DATE",),
            optional_date_cols=("NOTICE_DATE", "LISTING_DATE"),
        )
        df = df.sort_values(["END_DATE", "SECUCODE"]).reset_index(drop=True)
        write_parquet_atomic(df, out_dir / "em_cn_share_capital.parquet")
        log(
            f"  CN Share Capital (RPT_F10_EH_EQUITY): {len(df):,}/{n_raw:,} rows sealed "
            f"in {time.monotonic() - t0:.1f}s (END_DATE {df['END_DATE'].min()}.."
            f"{df['END_DATE'].max()}, tickers={df['SECUCODE'].nunique()})"
        )
    except Exception as exc:
        record_skip(skips, "cn_pit_carry", "em_cn_share_capital", str(exc))

    # 11.2 CN Dividends (RPT_SHAREBONUS_DET)
    # STRICT PIT SEAL: PLAN_NOTICE_DATE < 2024-01-01 AND all non-null EX_DIVIDEND_DATE /
    # EQUITY_RECORD_DATE / NOTICE_DATE / REPORT_DATE / PUBLISH_DATE < 2024-01-01!
    try:
        t0 = time.monotonic()
        rows = fetch_eastmoney_datacenter(
            "RPT_SHAREBONUS_DET",
            base_url="https://datacenter-web.eastmoney.com/api/data/v1/get",
            filter_expr="(PLAN_NOTICE_DATE<'2024-01-01')",
            sort_columns="PLAN_NOTICE_DATE,SECUCODE",
            sort_types=1,
            workers=6,
        )
        df = pd.DataFrame(rows)
        n_raw = len(df)
        df = seal_dataframe_date_columns(
            df,
            required_date_cols=("PLAN_NOTICE_DATE",),
            optional_date_cols=(
                "EX_DIVIDEND_DATE",
                "EQUITY_RECORD_DATE",
                "NOTICE_DATE",
                "REPORT_DATE",
                "PUBLISH_DATE",
            ),
        )
        df = df.sort_values(["PLAN_NOTICE_DATE", "SECUCODE"]).reset_index(drop=True)
        write_parquet_atomic(df, out_dir / "em_cn_dividends.parquet")
        ex_max = df["EX_DIVIDEND_DATE"].dropna().max() if "EX_DIVIDEND_DATE" in df.columns else ""
        log(
            f"  CN Dividends (RPT_SHAREBONUS_DET): {len(df):,}/{n_raw:,} rows sealed "
            f"in {time.monotonic() - t0:.1f}s (PLAN {df['PLAN_NOTICE_DATE'].min()}.."
            f"{df['PLAN_NOTICE_DATE'].max()}, EX_DIV max={ex_max})"
        )
    except Exception as exc:
        record_skip(skips, "cn_pit_carry", "em_cn_dividends", str(exc))

    # 11.3 CN Share Buybacks (RPTA_WEB_GETHGLIST_NEW) — TRAP #2 STRICT SEAL!
    # MUST seal strictly on BOTH DIM_DATE < '2024-01-01' AND UPD < '2024-01-01'
    # PLUS all other non-null execution/notice/update dates!
    try:
        t0 = time.monotonic()
        rows = fetch_eastmoney_datacenter(
            "RPTA_WEB_GETHGLIST_NEW",
            base_url="https://datacenter-web.eastmoney.com/api/data/v1/get",
            filter_expr="(DIM_DATE<'2024-01-01')",
            sort_columns="DIM_DATE,DIM_SCODE",
            sort_types=1,
            workers=4,
        )
        df = pd.DataFrame(rows)
        n_raw = len(df)
        df = seal_dataframe_date_columns(
            df,
            required_date_cols=("DIM_DATE", "UPD"),
            optional_date_cols=(
                "UPDATEDATE",
                "NOTICEDATE",
                "FINISHDATE",
                "DIM_DATE3",
                "EDATE",
                "REPURSTARTDATE",
                "REPURENDDATE",
                "REPURADVANCEDATE",
                "SHMRSLTNOTICEDATE",
                "DIM_TRADEDATE",
                "REPORTDATE",
            ),
        )
        df = df.sort_values(["DIM_DATE", "DIM_SCODE"]).reset_index(drop=True)
        write_parquet_atomic(df, out_dir / "em_cn_buybacks.parquet")
        log(
            f"  CN Buybacks (RPTA_WEB_GETHGLIST_NEW): {len(df):,}/{n_raw:,} rows sealed "
            f"in {time.monotonic() - t0:.1f}s "
            f"(DIM_DATE {df['DIM_DATE'].min()}..{df['DIM_DATE'].max()}, UPD max={df['UPD'].max()})"
        )
    except Exception as exc:
        record_skip(skips, "cn_pit_carry", "em_cn_buybacks", str(exc))

    save_group_skips(root, "cn_pit_carry", skips)


# ---------------------------------------------------------------------------
# GROUP 12: Binance Vision Extra UM Crypto Derivatives (OI + L/S + Basis)
# ---------------------------------------------------------------------------

S3_BINANCE_LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
_S3_KEY_RE = re.compile(r"<Key>([^<]+)</Key>")
_S3_TRUNC_RE = re.compile(r"<IsTruncated>true</IsTruncated>")
_S3_NEXT_RE = re.compile(r"<NextMarker>([^<]+)</NextMarker>")
_MONTHLY_RE = re.compile(r"-(\d{4})-(\d{2})\.zip$")
_DAILY_RE = re.compile(r"-(\d{4})-(\d{2})-(\d{2})\.zip$")


def _load_um_symbols() -> list[str]:
    if DEFAULT_V13_BINANCE_PAIRS.exists():
        with DEFAULT_V13_BINANCE_PAIRS.open(encoding="utf-8") as fh:
            syms = sorted(
                {row["symbol"] for row in csv.DictReader(fh) if row.get("family") == "um_klines_1d"}
            )
        if syms:
            return syms
    # Fallback: query S3 prefix directly
    raise FileNotFoundError(f"Expected v13 Binance pairs inventory at {DEFAULT_V13_BINANCE_PAIRS}")


def _s3_list_pre24_zips(prefix: str, *, daily: bool) -> list[str]:
    """List all pre-2024 .zip keys under a Binance Vision S3 prefix using keep-alive HTTPS."""
    keys_out: list[str] = []
    marker = ""
    conn = http.client.HTTPSConnection("s3-ap-northeast-1.amazonaws.com", timeout=30)
    try:
        while True:
            q = {"delimiter": "/", "prefix": prefix}
            if marker:
                q["marker"] = marker
            path = "/data.binance.vision?" + urllib.parse.urlencode(q)
            for attempt in range(4):
                try:
                    conn.request("GET", path, headers={"User-Agent": USER_AGENT})
                    resp = conn.getresponse()
                    xml = resp.read().decode("utf-8", "replace")
                    if resp.status == 200:
                        break
                except Exception:
                    conn.close()
                    conn = http.client.HTTPSConnection(
                        "s3-ap-northeast-1.amazonaws.com", timeout=30
                    )
                    xml = ""
                time.sleep(0.5 * (2**attempt))
            else:
                break

            page_keys = _S3_KEY_RE.findall(xml)
            for k in page_keys:
                if not k.endswith(".zip"):
                    continue
                if daily:
                    m = _DAILY_RE.search(k)
                    if m and int(m.group(1)) < 2024:
                        keys_out.append(k)
                else:
                    m = _MONTHLY_RE.search(k)
                    if m and int(m.group(1)) < 2024:
                        keys_out.append(k)

            if _S3_TRUNC_RE.search(xml):
                nm = _S3_NEXT_RE.search(xml)
                marker = nm.group(1) if nm else (page_keys[-1] if page_keys else "")
                # Early terminate once lexicographical marker reaches 2024
                m_early = re.search(r"-(\d{4})-\d{2}", marker)
                if m_early and int(m_early.group(1)) >= 2024:
                    break
            else:
                break
    finally:
        conn.close()
    return keys_out


def _curl_batch_download_zips(
    keys: list[str], tmp_dir: Path, parallel_max: int = 96
) -> list[tuple[str, Path]]:
    """High-throughput HTTP/2 multiplexed download of Binance Vision zips via `curl -Z`."""
    if not keys:
        return []
    cfg_lines: list[str] = []
    mapping: list[tuple[str, Path]] = []
    for idx, key in enumerate(keys):
        dest = tmp_dir / f"f_{idx:06d}.zip"
        url = f"https://data.binance.vision/{key}"
        cfg_lines.append(f'url = "{url}"\noutput = "{dest}"\n')
        mapping.append((key, dest))
    cfg_path = tmp_dir / "curl_batch.cfg"
    cfg_path.write_text("".join(cfg_lines), encoding="utf-8")
    subprocess.run(
        [
            "curl",
            "-4",
            "-sS",
            "--http2",
            "--retry",
            "3",
            "--retry-delay",
            "1",
            "--connect-timeout",
            "15",
            "--max-time",
            "45",
            "-Z",
            "--parallel-max",
            str(parallel_max),
            "-A",
            USER_AGENT,
            "-K",
            str(cfg_path),
        ],
        capture_output=True,
        check=False,
    )
    # Retry any missing/corrupt zips once sequentially/smaller batch
    missing = [(k, p) for k, p in mapping if not p.exists() or p.stat().st_size < 30]
    if missing:
        retry_lines = [
            f'url = "https://data.binance.vision/{k}"\noutput = "{p}"\n' for k, p in missing
        ]
        retry_cfg = tmp_dir / "curl_retry.cfg"
        retry_cfg.write_text("".join(retry_lines), encoding="utf-8")
        subprocess.run(
            [
                "curl",
                "-4",
                "-sS",
                "--http2",
                "--retry",
                "3",
                "-Z",
                "--parallel-max",
                "24",
                "-A",
                USER_AGENT,
                "-K",
                str(retry_cfg),
            ],
            capture_output=True,
            check=False,
        )
    return mapping


def _parse_premium_zip(key: str, zip_path: Path) -> list[tuple[Any, ...]]:
    """Parse one premiumIndexKlines monthly zip into sealed pre-2024 tuples."""
    if not zip_path.exists() or zip_path.stat().st_size < 30:
        return []
    sym = key.split("/")[5]
    rows: list[tuple[Any, ...]] = []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("utf-8", "replace")
    except zipfile.BadZipFile:
        return []
    for line in text.splitlines():
        if not line or line.startswith("open_time"):
            continue
        p = line.split(",")
        if len(p) < 7:
            continue
        try:
            ot = int(p[0])
            ct = int(p[6])
        except ValueError:
            continue
        if ot < 0 or ot >= SEAL_EPOCH_MS:
            continue
        d = dt.datetime.fromtimestamp(ot / 1000.0, tz=dt.UTC)
        rows.append(
            (
                sym,
                d.strftime("%Y-%m-%d"),
                d.strftime("%Y-%m-%d %H:%M:%S"),
                ot,
                ct,
                float(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
            )
        )
    return rows


def _parse_metrics_zip_to_1d_and_1h(
    key: str, zip_path: Path
) -> tuple[tuple[Any, ...] | None, list[tuple[Any, ...]]]:
    """Aggregate one 5-min metrics zip into 1 daily row + <=24 hourly rows (< 2024-01-01)."""
    if not zip_path.exists() or zip_path.stat().st_size < 30:
        return None, []
    try:
        with zipfile.ZipFile(zip_path) as zf:
            name = zf.namelist()[0]
            text = zf.read(name).decode("utf-8", "replace")
    except zipfile.BadZipFile:
        return None, []

    sym_fallback = key.split("/")[5]
    # Collect per-hour and full-day arrays of the 6 float metrics
    # Columns: create_time,symbol,sum_open_interest,sum_open_interest_value,
    #          count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,
    #          count_long_short_ratio,sum_taker_long_short_vol_ratio
    day_vals: list[tuple[str, float, float, float, float, float, float]] = []
    by_hour: dict[str, list[tuple[float, float, float, float, float, float]]] = {}
    day_date: str | None = None
    sym_out = sym_fallback

    def _f(s: str) -> float:
        if not s:
            return math.nan
        try:
            return float(s)
        except ValueError:
            return math.nan

    for line in text.splitlines():
        if not line or line.startswith("create_time"):
            continue
        p = line.split(",")
        if len(p) < 8:
            continue
        ts_str = p[0].strip()
        if len(ts_str) < 13 or ts_str[:10] >= SEAL_ISO:
            continue
        day_date = ts_str[:10]
        hour_key = ts_str[:13] + ":00:00"
        if p[1].strip():
            sym_out = p[1].strip()
        vals = (_f(p[2]), _f(p[3]), _f(p[4]), _f(p[5]), _f(p[6]), _f(p[7]))
        day_vals.append((ts_str, *vals))
        by_hour.setdefault(hour_key, []).append(vals)

    if not day_vals or day_date is None:
        return None, []

    # Sort by timestamp so `last` is strictly closing observation of the day/hour
    day_vals.sort(key=lambda x: x[0])

    def _nanmean(arr: list[float]) -> float:
        valid = [v for v in arr if not math.isnan(v)]
        return sum(valid) / len(valid) if valid else math.nan

    def _last_valid(arr: list[float]) -> float:
        for v in reversed(arr):
            if not math.isnan(v):
                return v
        return math.nan

    oi_list = [r[1] for r in day_vals]
    oiv_list = [r[2] for r in day_vals]
    tt_cnt = [r[3] for r in day_vals]
    tt_sum = [r[4] for r in day_vals]
    gl_cnt = [r[5] for r in day_vals]
    tk_vol = [r[6] for r in day_vals]

    valid_oiv = [v for v in oiv_list if not math.isnan(v)]
    day_row = (
        sym_out,
        day_date,
        len(day_vals),
        _last_valid(oi_list),
        _nanmean(oi_list),
        _last_valid(oiv_list),
        _nanmean(oiv_list),
        min(valid_oiv) if valid_oiv else math.nan,
        max(valid_oiv) if valid_oiv else math.nan,
        _last_valid(tt_cnt),
        _nanmean(tt_cnt),
        _last_valid(tt_sum),
        _nanmean(tt_sum),
        _last_valid(gl_cnt),
        _nanmean(gl_cnt),
        _last_valid(tk_vol),
        _nanmean(tk_vol),
    )

    hour_rows: list[tuple[Any, ...]] = []
    for hkey in sorted(by_hour.keys()):
        hvals = by_hour[hkey]
        h_oi = [v[0] for v in hvals]
        h_oiv = [v[1] for v in hvals]
        h_ttc = [v[2] for v in hvals]
        h_tts = [v[3] for v in hvals]
        h_glc = [v[4] for v in hvals]
        h_tkv = [v[5] for v in hvals]
        hour_rows.append(
            (
                sym_out,
                day_date,
                hkey,
                len(hvals),
                _last_valid(h_oi),
                _last_valid(h_oiv),
                _nanmean(h_oiv),
                _last_valid(h_ttc),
                _last_valid(h_tts),
                _last_valid(h_glc),
                _nanmean(h_tkv),
            )
        )
    return day_row, hour_rows


def harvest_binance_derivs(root: Path) -> None:
    out_dir = root / "binance_derivs"
    out_dir.mkdir(parents=True, exist_ok=True)
    skips: list[dict[str, Any]] = []
    um_syms = _load_um_symbols()
    log(
        f"=== [12/12] Harvesting Binance Vision UM Extra Derivatives across "
        f"{len(um_syms)} UM perp pairs ==="
    )

    # 12.1 premiumIndexKlines 1d & 1h (2020-01 .. 2023-12)
    for interval in ("1d", "1h"):
        t0 = time.monotonic()
        with ThreadPoolExecutor(max_workers=16) as ex:
            lists = list(
                ex.map(
                    lambda s, iv=interval: _s3_list_pre24_zips(
                        f"data/futures/um/monthly/premiumIndexKlines/{s}/{iv}/",
                        daily=False,
                    ),
                    um_syms,
                )
            )
        all_keys = [k for sub in lists for k in sub]
        log(
            f"  Binance premiumIndexKlines {interval}: listed {len(all_keys):,} "
            f"pre-2024 monthly zips in {time.monotonic() - t0:.1f}s"
        )

        rows: list[tuple[Any, ...]] = []
        bad_zips = 0
        batch_size = 1200
        for start in range(0, len(all_keys), batch_size):
            batch = all_keys[start : start + batch_size]
            with tempfile.TemporaryDirectory() as td:
                mapping = _curl_batch_download_zips(batch, Path(td), parallel_max=96)
                with ThreadPoolExecutor(max_workers=8) as ex:
                    for parsed in ex.map(lambda kp: _parse_premium_zip(kp[0], kp[1]), mapping):
                        if parsed:
                            rows.extend(parsed)
                        else:
                            bad_zips += 1
        df = pd.DataFrame(
            rows,
            columns=[
                "symbol",
                "date",
                "timestamp_utc",
                "open_time_ms",
                "close_time_ms",
                "open",
                "high",
                "low",
                "close",
            ],
        )
        df = df.loc[(df["date"] < SEAL_ISO) & (df["open_time_ms"] < SEAL_EPOCH_MS)]
        df = (
            df.drop_duplicates(subset=["symbol", "open_time_ms"])
            .sort_values(["symbol", "open_time_ms"])
            .reset_index(drop=True)
        )
        write_parquet_atomic(df, out_dir / f"um_premium_index_{interval}_pre2024.parquet")
        log(
            f"  Binance premiumIndexKlines {interval}: {len(df):,} rows, "
            f"{df['symbol'].nunique()} pairs ({df['date'].min()} .. {df['date'].max()}) "
            f"in {time.monotonic() - t0:.1f}s (empty/bad={bad_zips})"
        )
        if bad_zips > 0:
            record_skip(
                skips,
                "binance_derivs",
                f"premiumIndexKlines_{interval}_empty",
                f"{bad_zips}/{len(all_keys)} empty/failed zips",
            )

    # 12.2 daily/metrics (OI + Top/Global L/S + Taker Vol Ratio, 265 UM perp pairs, < 2024)
    # Stream-download chunks of 4,000 daily zips via HTTP/2 `curl -Z --parallel-max 128` and
    # aggregate into daily (`um_metrics_1d_pre2024.parquet`) & hourly (`um_metrics_1h_pre2024`).
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=16) as ex:
        lists = list(
            ex.map(
                lambda s: _s3_list_pre24_zips(f"data/futures/um/daily/metrics/{s}/", daily=True),
                um_syms,
            )
        )
    metric_keys = [k for sub in lists for k in sub]
    n_active_pairs = sum(1 for sub in lists if sub)
    log(
        f"  Binance daily/metrics: listed {len(metric_keys):,} pre-2024 daily zips "
        f"across {n_active_pairs} pairs in {time.monotonic() - t0:.1f}s"
    )

    day_schema = pa.schema(
        [
            ("symbol", pa.string()),
            ("date", pa.string()),
            ("n_5m_obs", pa.int32()),
            ("open_interest_last", pa.float64()),
            ("open_interest_mean", pa.float64()),
            ("open_interest_value_last", pa.float64()),
            ("open_interest_value_mean", pa.float64()),
            ("open_interest_value_min", pa.float64()),
            ("open_interest_value_max", pa.float64()),
            ("toptrader_ls_count_last", pa.float64()),
            ("toptrader_ls_count_mean", pa.float64()),
            ("toptrader_ls_pos_last", pa.float64()),
            ("toptrader_ls_pos_mean", pa.float64()),
            ("global_ls_count_last", pa.float64()),
            ("global_ls_count_mean", pa.float64()),
            ("taker_ls_vol_ratio_last", pa.float64()),
            ("taker_ls_vol_ratio_mean", pa.float64()),
        ]
    )
    hour_schema = pa.schema(
        [
            ("symbol", pa.string()),
            ("date", pa.string()),
            ("timestamp_utc", pa.string()),
            ("n_5m_obs", pa.int32()),
            ("open_interest_last", pa.float64()),
            ("open_interest_value_last", pa.float64()),
            ("open_interest_value_mean", pa.float64()),
            ("toptrader_ls_count_last", pa.float64()),
            ("toptrader_ls_pos_last", pa.float64()),
            ("global_ls_count_last", pa.float64()),
            ("taker_ls_vol_ratio_mean", pa.float64()),
        ]
    )

    all_day_rows: list[tuple[Any, ...]] = []
    hour_tmp = out_dir / f".um_metrics_1h_pre2024.{os.getpid()}.tmp"
    hour_writer = pq.ParquetWriter(hour_tmp, hour_schema, compression="zstd")
    bad_metrics = 0
    total_hour_rows = 0
    batch_size = 4000
    t_dl = time.monotonic()

    try:
        for start in range(0, len(metric_keys), batch_size):
            batch = metric_keys[start : start + batch_size]
            batch_hour_rows: list[tuple[Any, ...]] = []
            with tempfile.TemporaryDirectory() as td:
                mapping = _curl_batch_download_zips(batch, Path(td), parallel_max=128)
                with ThreadPoolExecutor(max_workers=12) as ex:
                    for drow, hrows in ex.map(
                        lambda kp: _parse_metrics_zip_to_1d_and_1h(kp[0], kp[1]), mapping
                    ):
                        if drow is None:
                            bad_metrics += 1
                        else:
                            all_day_rows.append(drow)
                            batch_hour_rows.extend(hrows)
            if batch_hour_rows:
                hdf = pd.DataFrame(batch_hour_rows, columns=[f.name for f in hour_schema])
                hdf = hdf.loc[hdf["date"] < SEAL_ISO]
                hour_writer.write_table(
                    pa.Table.from_pandas(hdf, schema=hour_schema, preserve_index=False)
                )
                total_hour_rows += len(hdf)
            done = min(start + batch_size, len(metric_keys))
            rate = done / max(time.monotonic() - t_dl, 1e-3)
            eta = (len(metric_keys) - done) / max(rate, 1e-3)
            log(
                f"    metrics progress: {done:,}/{len(metric_keys):,} zips "
                f"({100 * done / len(metric_keys):.1f}%) | {rate:.1f} zips/s | "
                f"ETA {eta:.0f}s | bad={bad_metrics}"
            )
    finally:
        hour_writer.close()

    os.replace(hour_tmp, out_dir / "um_metrics_1h_pre2024.parquet")
    ddf = pd.DataFrame(all_day_rows, columns=[f.name for f in day_schema])
    ddf = (
        ddf.loc[ddf["date"] < SEAL_ISO]
        .drop_duplicates(subset=["symbol", "date"])
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    write_parquet_atomic(ddf, out_dir / "um_metrics_1d_pre2024.parquet")
    log(
        f"  Binance daily/metrics COMPLETE in {time.monotonic() - t0:.1f}s: "
        f"1d={len(ddf):,} rows ({ddf['symbol'].nunique()} pairs, "
        f"{ddf['date'].min()}..{ddf['date'].max()}), "
        f"1h={total_hour_rows:,} rows, bad_zips={bad_metrics}"
    )
    if bad_metrics > 0:
        record_skip(
            skips,
            "binance_derivs",
            "daily_metrics_bad_zips",
            f"{bad_metrics}/{len(metric_keys)} empty/failed zips",
        )

    save_group_skips(root, "binance_derivs", skips)


# ---------------------------------------------------------------------------
# Strict Verification, Manifest & SHA256SUMS Generator
# ---------------------------------------------------------------------------

_DATE_COL_CANDIDATES = (
    "date",
    "obs_date",
    "vintage_date",
    "timestamp_utc",
    "END_DATE",
    "NOTICE_DATE",
    "LISTING_DATE",
    "PLAN_NOTICE_DATE",
    "EX_DIVIDEND_DATE",
    "EQUITY_RECORD_DATE",
    "REPORT_DATE",
    "PUBLISH_DATE",
    "DIM_DATE",
    "UPD",
    "UPDATEDATE",
    "NOTICEDATE",
    "FINISHDATE",
    "DIM_DATE3",
    "EDATE",
    "REPURSTARTDATE",
    "REPURENDDATE",
    "DIM_TRADEDATE",
    "REPORTDATE",
    "TRADE_DATE",
    "TRADE_DATE_NEW",
)


def verify_and_build_manifest(root: Path) -> dict[str, Any]:
    log(
        "=== Verifying ALL Stage 1 Parquet files (strict < 2024-01-01 seal, 0 corrupt, SHA-256) ==="
    )
    files_manifest: list[dict[str, Any]] = []
    sha_lines: list[str] = []
    subdir_summary: dict[str, dict[str, Any]] = {}
    violations: list[str] = []
    corrupt_files: list[str] = []

    for subdir in STAGE1_SUBDIRS:
        sdir = root / subdir
        pfiles = sorted(sdir.glob("*.parquet")) if sdir.exists() else []
        s_rows = 0
        s_bytes = 0
        s_min_date: str | None = None
        s_max_date: str | None = None

        for pf in pfiles:
            rel = str(pf.relative_to(root))
            size_b = pf.stat().st_size
            try:
                pq_file = pq.ParquetFile(pf)
                nrows = pq_file.metadata.num_rows
                schema_names = pq_file.schema_arrow.names
                digest = sha256_file(pf)
            except Exception as exc:
                corrupt_files.append(f"{rel}: {exc}")
                continue

            # Inspect every date-like column for strict < 2024-01-01 seal
            date_cols_present = [
                c
                for c in schema_names
                if c in _DATE_COL_CANDIDATES
                or (
                    any(tok in c.lower() for tok in ("date", "vintage", "timestamp"))
                    and c != "obs_period"
                )
            ]
            col_ranges: dict[str, dict[str, str | None]] = {}
            file_min: str | None = None
            file_max: str | None = None

            if date_cols_present and nrows > 0:
                import pyarrow.compute as pc

                t = pq.read_table(pf, columns=date_cols_present)
                for col in date_cols_present:
                    arr = t[col]
                    if arr.null_count == len(arr):
                        col_ranges[col] = {"min": None, "max": None}
                        continue
                    # Fast Arrow min_max for ISO string columns
                    if pa.types.is_string(arr.type) or pa.types.is_large_string(arr.type):
                        valid = pc.drop_null(arr)
                        pref = pc.utf8_slice_codeunits(valid, 0, 10)
                        is_iso = pc.match_substring_regex(pref, r"^\d{4}-\d{2}-\d{2}$")
                        iso_only = pc.filter(pref, is_iso)
                        if len(iso_only) > 0:
                            mm = pc.min_max(iso_only).as_py()
                            cmin, cmax = mm["min"], mm["max"]
                            col_ranges[col] = {"min": cmin, "max": cmax}
                            if cmax >= SEAL_ISO:
                                violations.append(f"{rel}::{col} max_date={cmax} >= {SEAL_ISO}")
                            if file_min is None or cmin < file_min:
                                file_min = cmin
                            if file_max is None or cmax > file_max:
                                file_max = cmax
                        else:
                            col_ranges[col] = {"min": None, "max": None}
                    else:
                        ser = arr.to_pandas().dropna()
                        s_str = ser.astype(str).str.strip()
                        date_like = s_str[s_str.str.match(r"^\d{4}-\d{2}-\d{2}")]
                        if len(date_like) > 0:
                            cmin = str(date_like.min())[:10]
                            cmax = str(date_like.max())[:10]
                            col_ranges[col] = {"min": cmin, "max": cmax}
                            if cmax >= SEAL_ISO:
                                violations.append(f"{rel}::{col} max_date={cmax} >= {SEAL_ISO}")
                            if file_min is None or cmin < file_min:
                                file_min = cmin
                            if file_max is None or cmax > file_max:
                                file_max = cmax
                        else:
                            col_ranges[col] = {"min": None, "max": None}

            # Also verify epoch ms columns if present
            if "open_time_ms" in schema_names and nrows > 0:
                ot_col = pq.read_table(pf, columns=["open_time_ms"])["open_time_ms"].to_numpy()
                if len(ot_col) > 0 and int(np.max(ot_col)) >= SEAL_EPOCH_MS:
                    violations.append(
                        f"{rel}::open_time_ms max={int(np.max(ot_col))} >= {SEAL_EPOCH_MS}"
                    )

            s_rows += nrows
            s_bytes += size_b
            if file_min and (s_min_date is None or file_min < s_min_date):
                s_min_date = file_min
            if file_max and (s_max_date is None or file_max > s_max_date):
                s_max_date = file_max

            files_manifest.append(
                {
                    "path": rel,
                    "subdir": subdir,
                    "rows": nrows,
                    "cols": len(schema_names),
                    "bytes": size_b,
                    "sha256": digest,
                    "min_date": file_min,
                    "max_date": file_max,
                    "date_columns": col_ranges,
                    "sealed_pre2024": (file_max is None or file_max < SEAL_ISO),
                }
            )
            sha_lines.append(f"{digest}  {rel}")

        subdir_summary[subdir] = {
            "files": len(pfiles),
            "rows": s_rows,
            "bytes": s_bytes,
            "mib": round(s_bytes / (1024 * 1024), 3),
            "min_date": s_min_date,
            "max_date": s_max_date,
            "sealed_pre2024": (s_max_date is None or s_max_date < SEAL_ISO),
        }

    # Aggregate skipped/unavailable records across all groups
    all_skips: list[dict[str, Any]] = []
    meta_dir = root / "_stage1_meta"
    if meta_dir.exists():
        for sp in sorted(meta_dir.glob("skips_*.json")):
            try:
                all_skips.extend(json.loads(sp.read_text(encoding="utf-8")).get("skips", []))
            except Exception:
                pass

    total_bytes = sum(f["bytes"] for f in files_manifest)
    total_rows = sum(f["rows"] for f in files_manifest)
    global_max_date = max((f["max_date"] for f in files_manifest if f["max_date"]), default=None)

    manifest = {
        "stage": "stage1_macros_factors_cn_carry_binance_derivs",
        "generated_utc": utc_now_iso(),
        "root": str(root),
        "seal_cutoff_exclusive": SEAL_ISO,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "seal_violations_count": len(violations),
        "seal_violations": violations,
        "total_files": len(files_manifest),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 3),
        "global_max_date": global_max_date,
        "all_sealed_pre2024": (
            len(violations) == 0
            and len(corrupt_files) == 0
            and (global_max_date is None or global_max_date < SEAL_ISO)
        ),
        "subdir_summary": subdir_summary,
        "skipped_or_unavailable": all_skips,
        "files": files_manifest,
    }

    write_json_atomic(root / "STAGE1_MANIFEST.json", manifest)
    write_text_atomic(
        root / "STAGE1_SHA256SUMS.txt", "\n".join(sorted(sha_lines)) + ("\n" if sha_lines else "")
    )

    # Merge cleanly into root SHA256SUMS.txt without clobbering Stage 2 entries if present
    merged: dict[str, str] = {}
    root_sha = root / "SHA256SUMS.txt"
    if root_sha.exists():
        for line in root_sha.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                merged[parts[1].strip()] = parts[0].strip()
    for line in sha_lines:
        digest, rel = line.split("  ", 1)
        merged[rel] = digest
    merged_lines = [f"{merged[k]}  {k}" for k in sorted(merged.keys())]
    write_text_atomic(root_sha, "\n".join(merged_lines) + ("\n" if merged_lines else ""))

    log(
        f"=== VERIFICATION SUMMARY: files={len(files_manifest)}, rows={total_rows:,}, "
        f"total={total_bytes / (1024 * 1024):.2f} MiB, corrupt={len(corrupt_files)}, "
        f"seal_violations={len(violations)}, global_max_date={global_max_date} ==="
    )
    if corrupt_files or violations:
        raise SystemExit(
            f"STAGE 1 VERIFICATION FAILED: corrupt={corrupt_files} violations={violations}"
        )
    return manifest


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

GROUP_HANDLERS = {
    "cboe": harvest_cboe,
    "fred": harvest_fred,
    "eastmoney": harvest_eastmoney,
    "philfed": harvest_philfed,
    "alfred": harvest_alfred,
    "cn_macro": harvest_cn_macro,
    "jkp": harvest_jkp,
    "oap": harvest_oap,
    "aqr": harvest_aqr,
    "kf": harvest_kf,
    "cn_pit_carry": harvest_cn_pit_carry,
    "binance_derivs": harvest_binance_derivs,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Real Data Harvester for MARS-TITAN v14")
    parser.add_argument("--root", type=Path, default=DEFAULT_OUT_ROOT, help="Output root directory")
    parser.add_argument(
        "--groups",
        type=str,
        default="all",
        help="Comma-separated list of groups to fetch, or 'all'",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify files & rebuild STAGE1_MANIFEST.json",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip final manifest verification (for parallel worker shards)",
    )
    args = parser.parse_args(argv)

    args.root.mkdir(parents=True, exist_ok=True)
    if not args.verify_only:
        if args.groups.strip().lower() == "all":
            selected = list(ALL_GROUPS)
        else:
            selected = [g.strip() for g in args.groups.split(",") if g.strip()]
            unknown = [g for g in selected if g not in GROUP_HANDLERS]
            if unknown:
                raise ValueError(f"Unknown groups: {unknown}. Valid: {list(ALL_GROUPS)}")
        for g in selected:
            t0 = time.monotonic()
            GROUP_HANDLERS[g](args.root)
            log(f"--- Group '{g}' finished in {time.monotonic() - t0:.1f}s ---")

    if not args.no_verify or args.verify_only:
        verify_and_build_manifest(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
