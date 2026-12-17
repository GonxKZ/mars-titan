#!/usr/bin/env python3
"""V15 Wave-2 Data Bible, Reversible 1-by-1 Repair Layer & Multi-Modal Feature Builder.

Strictly additive extension to
``/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/``:
  - Stages outputs atomically in ``/home/gpic/.local/state/mars-titan/v15_wave2_staging/``
    and promotes ONLY into ``dataset_v15_purified_sealed/wave2_overlays/`` with full file +
    parent-directory ``os.fsync``.
  - Touches ZERO existing files in ``dataset_v15_purified_sealed/`` (original DS1/DS2 and
    Mode A/B manifests remain bit-identical).
  - Hard Mode A (``avail_ts_ns < 2024-01-01T00:00:00Z``) vs Mode B (``>= 2024-01-01T00:00:00Z``)
    isolation; anti-noise & collinearity gate checks BOTH intra-Wave-2 and Wave-2 x Wave-1 (all
    330 baseline features) strictly on Mode A.
  - Pure IEEE ``FP64`` numerical computation with dyadic ``frexp``/``ldexp`` shifted-anchor
    centering (overflow-proof to ``1e308``, underflow-proof to ``1e-300``, cancellation-free at
    ``1e12 + 1e-4``; zero ``ast.Assert``, zero ``hasattr``, rejects ``float16``/``longdouble``).
  - Strict two-sided bijective ``EraTag`` contract: ``(feat__era_i8 == -1) <=> ~isfinite(feat)``
    with fail-closed hint validation, propagated ``STALE_PIT (0)`` on derived transforms, and
    Arrow metadata ``v15_feature_presence_map_json``.
  - Polite verified ``HTTP 200`` public feed harvesting only (``>= 1.5s`` per-host spacing,
    TLS 1.2+, ``-g/--globoff``, manual hop-by-hop redirect host allowlist with ZERO wildcards,
    zero CAPTCHA/403/401/429 bypasses).
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import io
import ipaddress
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.parse
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _resolve_wave2_default_roots() -> tuple[Path, Path]:
    src_root = Path(__file__).resolve().parents[1] / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from mars_titan.v15.contracts.paths import (
        resolve_sealed_dataset_root,
        resolve_state_root,
    )

    return resolve_state_root(), resolve_sealed_dataset_root()


WAVE2_SCHEMA_VERSION = "v15.wave2_encyclopedia.5.0"
SEAL_CUTOFF_TS_NS = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
NS_PER_DAY = 86_400_000_000_000
INT64_MIN = int(np.iinfo(np.int64).min)
INT64_MIN_PLUS_1 = INT64_MIN + 1
# Global sentinels strictly exclude valid UTC -1 ns (1969-12-31T23:59:59.999999999Z) — W2A3-P2-02b!
MISSING_TS_SENTINELS: frozenset[int] = frozenset({INT64_MIN, INT64_MIN_PLUS_1})
# Legacy Wave-1 P2-17 close_window_avail_ts_ns uses -1 alongside INT64_MIN/INT64_MIN+1
CLOSE_WINDOW_MISSING_TS_SENTINELS: frozenset[int] = frozenset({-1, INT64_MIN, INT64_MIN_PLUS_1})
EPOCH_1970 = dt.date(1970, 1, 1)
ERA_SUFFIX = "__era_i8"

PRESENCE_FRESH = np.int8(1)
PRESENCE_STALE_PIT = np.int8(0)
PRESENCE_ERA_ABSENT = np.int8(-1)

DEFAULT_BASE_DIR, DEFAULT_SEALED_ROOT = _resolve_wave2_default_roots()
DEFAULT_STAGING_ROOT = DEFAULT_BASE_DIR / "v15_wave2_staging"
DEFAULT_V14_DIR = DEFAULT_BASE_DIR / "external_v14"
DEFAULT_V13_DIR = DEFAULT_BASE_DIR / "external_v13"
DEFAULT_LAKE_DIR = DEFAULT_BASE_DIR / "multiframe_market_lake_v10"

ORIGINAL_DS1_MANIFEST_NAME = "V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
ORIGINAL_DS2_MANIFEST_NAME = "V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json"
ORIGINAL_DS1_SHA256 = "54105045085101f6a1ffa9198af21d0dd1b0eb828a3474150f9b169713c6c275"
ORIGINAL_DS2_SHA256 = "1e3b42ccdffc6c759364dce787fc3a4783e87b0e1e7d6735caed06dee379193b"

DS1_WAVE2_MANIFEST_NAME = "V15_DATASET_1_CENTURY_1926_HOY_wave2_manifest_sha256.json"
DS2_WAVE2_MANIFEST_NAME = "V15_DATASET_2_MODERN_2000_HOY_wave2_manifest_sha256.json"

MAX_WAVE2_NET_BYTES = 4 * 1024 * 1024 * 1024  # 4.0 GiB hard budget
MAX_ZIP_MEMBER_BYTES = 128 * 1024 * 1024  # 128 MiB zip-bomb decompression cap
MAX_JSON_INT_DIGITS = 100
MAX_DATE_STR_LEN = 64
DEFAULT_HTTP_TIMEOUT_S = 30
DEFAULT_HTTP_MAX_FILESIZE = 67_108_864  # 64 MiB
DEFAULT_MIN_HOST_DELAY_S = 1.5
MAX_REDIRECT_HOPS = 5
COLLINEARITY_DROP_THRESH = 0.999
COLLINEARITY_DIAG_THRESH = 0.92
COLLINEARITY_MIN_OBS = 30
REL_VAR_FLOOR = 1e-12
RET_CLIP_LO = -0.99
RET_CLIP_HI = 5.0

# Exact strict Gregorian calendar regex (leap-year validated via datetime.date)
_STRICT_ISO_DATE_RE = re.compile(
    r"^(?:1[89]\d{2}|20\d{2}|2100)-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])\Z"
)
_SAFE_URL_CHARS_RE = re.compile(r"^https://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+\Z")

# Exact pinned official HTTPS hostnames (ZERO multi-tenant wildcards!)
ALLOWED_HARVEST_HOSTS: frozenset[str] = frozenset(
    {
        "www.federalreserve.gov",
        "www.newyorkfed.org",
        "markets.newyorkfed.org",
        "home.treasury.gov",
        "api.fiscaldata.treasury.gov",
        "www.financialresearch.gov",
        "www.policyuncertainty.com",
        "www.matteoiacoviello.com",
        "img1.wsimg.com",
        "data-api.ecb.europa.eu",
        "data.bis.org",
        "thedocs.worldbank.org",
        "raw.githubusercontent.com",
        "cdn.cboe.com",
        "mba.tuck.dartmouth.edu",
        "www.aqr.com",
        "www.cftc.gov",
        "www.deribit.com",
        "api.llama.fi",
        "stablecoins.llama.fi",
        "api.blockchain.info",
        "api.alternative.me",
        "api.binance.com",
        "data.binance.vision",
        "huggingface.co",
        "fred.stlouisfed.org",
        "api.bls.gov",
        "www.nasdaqtrader.com",
    }
)
ALLOWED_REDIRECT_HOSTS: frozenset[str] = ALLOWED_HARVEST_HOSTS | frozenset(
    {
        "cdn-api.cboe.com",
        "cas-bridge.xethub.hf.co",
    }
)

# Exact curated macro CFTC contract codes matching sealed Wave-1 pack2_cftc_cot (P1-6)
CFTC_TFF_MACRO_CODES: frozenset[str] = frozenset(
    {"020601", "043602", "097741", "098662", "099741", "133741", "13874A", "209742"}
)
CFTC_DISAGG_MACRO_CODES: frozenset[str] = frozenset({"067651", "085692", "088691"})
# Verified mid-year US Mode B merger ticker-reuse seam (PEAK -> DOC 2024-03-04, ratio=1.5040)
KNOWN_US_MODEB_TICKER_REUSE_SEAMS: frozenset[tuple[str, str]] = frozenset({("DOC", "2024-03-04")})

_STRICT_NP_SINT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.longlong)
_STRICT_NP_FLOAT_TYPES = (np.float32, np.float64)
_PLAIN_ARRAY_TYPES = (np.ndarray, np.memmap)

REPAIR_LEDGER_SCHEMA = pa.schema(
    [
        ("defect_id", pa.large_string()),
        ("severity", pa.large_string()),
        ("target", pa.large_string()),
        ("market", pa.large_string()),
        ("symbol", pa.large_string()),
        ("session_date", pa.large_string()),
        ("row_idx", pa.int64()),
        ("col_idx", pa.int64()),
        ("field", pa.large_string()),
        ("old_f64", pa.float64()),
        ("old_u64_bits", pa.uint64()),
        ("new_f64", pa.float64()),
        ("new_u64_bits", pa.uint64()),
        ("flag_code", pa.large_string()),
        ("source_proof", pa.large_string()),
        ("reversible", pa.bool_()),
    ]
)

# ---------------------------------------------------------------------------
# 1. Strict JSON, DuckDB, Zip, Type, Date, Path, Fsync & Hardened Curl Guards
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> Any:
    """Reject non-RFC-8259 JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _parse_bounded_json_int(raw: str) -> int:
    """Reject oversized JSON integer literals (blocks int_max_str_digits DoS)."""
    if len(raw) > MAX_JSON_INT_DIGITS:
        raise ValueError(f"JSON integer literal exceeds {MAX_JSON_INT_DIGITS} digits")
    return int(raw)


def loads_strict_json(text: str) -> Any:
    """Parse strict RFC-8259 JSON rejecting NaN/Infinity and oversized ints."""
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_int=_parse_bounded_json_int,
    )


def _json_sanitize(obj: Any) -> Any:
    """Convert non-finite floats to None recursively for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def dumps_strict_json_str(obj: Any, *, indent: int | None = None) -> str:
    """Serialize strict RFC-8259 JSON string with ``allow_nan=False``."""
    return json.dumps(_json_sanitize(obj), indent=indent, allow_nan=False, default=str)


def dumps_strict_json_bytes(obj: Any, *, indent: int | None = 2) -> bytes:
    """Serialize strict RFC-8259 UTF-8 JSON bytes with ``allow_nan=False``."""
    return dumps_strict_json_str(obj, indent=indent).encode("utf-8")


def _new_duckdb_conn() -> duckdb.DuckDBPyConnection:
    """Create isolated DuckDB connection pinned strictly to UTC (1 thread)."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET threads = 1")
    return con


def safe_zip_read_bytes(
    zf: zipfile.ZipFile, member_name: str, *, max_bytes: int = MAX_ZIP_MEMBER_BYTES
) -> bytes:
    """Read zip member bounded by ``max_bytes`` (checks header + stream against zip-bombs)."""
    cap = require_strict_int(max_bytes, "max_bytes", min_value=1)
    info = zf.getinfo(member_name)
    if info.file_size > cap:
        raise ValueError(
            f"Zip member {member_name!r} uncompressed size {info.file_size} exceeds limit {cap}"
        )
    with zf.open(info, "r") as fh:
        data = fh.read(cap + 1)
    if len(data) > cap:
        raise ValueError(f"Zip member {member_name!r} stream exceeds decompression limit {cap}")
    return data


def _is_missing_ts_sentinel_arr(ts: np.ndarray) -> np.ndarray:
    """Return True strictly on global sentinel values ``{INT64_MIN, INT64_MIN+1}``."""
    a = np.asarray(ts, dtype=np.int64)
    return (a == INT64_MIN) | (a == INT64_MIN_PLUS_1)


def _is_close_window_missing_ts_sentinel_arr(ts: np.ndarray) -> np.ndarray:
    """Return True strictly on legacy Wave-1 P2-17 ``close_window_avail_ts_ns`` sentinels."""
    a = np.asarray(ts, dtype=np.int64)
    return (a == -1) | (a == INT64_MIN) | (a == INT64_MIN_PLUS_1)


def _fsync_file(path: Path) -> None:
    """Fsync a regular file descriptor durably to disk."""
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(dir_path: Path) -> None:
    """Fsync parent directory so ``os.replace`` rename is crash-durable."""
    flags = os.O_RDONLY
    if hasattr_os_dir := getattr(os, "O_DIRECTORY", 0):
        flags |= hasattr_os_dir
    fd = os.open(str(dir_path), flags)
    try:
        os.fsync(fd)
    except OSError:
        # Some virtual filesystems (e.g. tmpfs) disallow dir fsync
        pass
    finally:
        os.close(fd)


def _f64_to_u64_bits(val: float) -> int:
    """Return exact IEEE-754 binary64 bit pattern as unsigned Python int."""
    return int(np.array(float(val), dtype=np.float64).view(np.uint64).item())


def _u64_bits_to_f64(bits: int) -> float:
    """Reconstruct exact IEEE-754 binary64 float from unsigned 64-bit pattern."""
    return float(np.array(int(bits), dtype=np.uint64).view(np.float64).item())


def _is_strict_signed_int_scalar(val: Any) -> bool:
    """Return True iff ``val`` is exact Python ``int`` or exact NumPy signed int scalar."""
    tv = type(val)
    return tv is int or (tv in _STRICT_NP_SINT_TYPES and val.dtype.kind == "i")


def require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate strict signed integer scalar (rejects bool, float, uint, IntEnum)."""
    if not _is_strict_signed_int_scalar(val):
        raise TypeError(f"{name} must be a strict signed integer, got {type(val).__name__}")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def require_strict_signed_int_1d(arr: Any, name: str) -> np.ndarray:
    """Validate strict 1D signed-int array (``dtype.kind == 'i'``; no MaskedArray/subclasses)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name}: np.ma.MaskedArray is forbidden")
    ta = type(arr)
    if ta in _PLAIN_ARRAY_TYPES:
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected 1D array, got shape {arr.shape}")
        if arr.dtype.kind != "i":
            raise TypeError(
                f"{name}: expected strict signed integer dtype (kind=='i'), got {arr.dtype!r}"
            )
        return arr.astype(np.int64, copy=False)
    if ta in (list, tuple):
        lo_i64 = -(1 << 63)
        hi_i64 = (1 << 63) - 1
        out: list[int] = []
        for elem in arr:
            if not _is_strict_signed_int_scalar(elem):
                raise TypeError(
                    f"{name}: expected strict signed integer elements, got {type(elem).__name__}"
                )
            iv = int(elem)
            if iv < lo_i64 or iv > hi_i64:
                raise OverflowError(f"{name}: element out of int64 range")
            out.append(iv)
        return np.array(out, dtype=np.int64)
    raise TypeError(
        f"{name}: expected plain np.ndarray/np.memmap/list/tuple of strict signed int, "
        f"got {ta.__name__}"
    )


def require_strict_numeric_1d(arr: Any, name: str) -> np.ndarray:
    """Validate strict 1D ``float32``/``float64`` or signed-int container (no f16/f128/bool)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name}: np.ma.MaskedArray is forbidden")
    ta = type(arr)
    if ta in _PLAIN_ARRAY_TYPES:
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected 1D array, got shape {arr.shape}")
        dt_obj = arr.dtype
        is_ok_float = dt_obj == np.dtype(np.float32) or dt_obj == np.dtype(np.float64)
        is_ok_int = dt_obj.kind == "i"
        if not (is_ok_float or is_ok_int):
            raise TypeError(
                f"{name}: expected strict float32/float64 or signed int dtype, got {dt_obj!r}"
            )
        return arr.astype(np.float64, copy=False)
    if ta in (list, tuple):
        vals: list[float] = []
        for elem in arr:
            te = type(elem)
            if te is float or te in _STRICT_NP_FLOAT_TYPES or _is_strict_signed_int_scalar(elem):
                vals.append(float(elem))
            else:
                raise TypeError(
                    f"{name}: expected strict float32/float64 or signed int elements, "
                    f"got {te.__name__}"
                )
        return np.array(vals, dtype=np.float64)
    raise TypeError(
        f"{name}: expected plain np.ndarray/np.memmap/list/tuple of strict float or signed int, "
        f"got {ta.__name__}"
    )


def parse_strict_iso_date(text: str) -> dt.date:
    """Validate strict ``YYYY-MM-DD`` Gregorian calendar date with zero trailing chars."""
    if type(text) is not str or len(text) != 10 or _STRICT_ISO_DATE_RE.fullmatch(text) is None:
        raise ValueError(f"Invalid Gregorian ISO date: {text!r}")
    y, m, d = int(text[0:4]), int(text[5:7]), int(text[8:10])
    try:
        return dt.date(y, m, d)
    except ValueError as exc:
        raise ValueError(f"Invalid Gregorian ISO date: {text!r}") from exc


def date_to_utc_ns(d: dt.date, hour: int = 0, minute: int = 0, second: int = 0) -> int:
    """Convert Gregorian date + UTC clock directly to signed ``int64`` nanoseconds."""
    epoch_days = (d - EPOCH_1970).days
    secs = epoch_days * 86_400 + hour * 3600 + minute * 60 + second
    return int(secs * 1_000_000_000)


def iso_to_epoch_day(text: str) -> int:
    """Convert strict ISO date string to days since 1970-01-01."""
    return (parse_strict_iso_date(text) - EPOCH_1970).days


def epoch_day_to_iso(day: int) -> str:
    """Convert integer days since 1970-01-01 to strict ISO date string."""
    iv = require_strict_int(day, "day")
    return (EPOCH_1970 + dt.timedelta(days=iv)).isoformat()


def add_business_days(d: dt.date, n: int) -> dt.date:
    """Advance ``d`` by ``n`` weekday business days (Mon-Fri)."""
    cur = d
    rem = require_strict_int(n, "n", min_value=0)
    while rem > 0:
        cur += dt.timedelta(days=1)
        if cur.weekday() < 5:
            rem -= 1
    return cur


def month_end_date(year: int, month: int) -> dt.date:
    """Return exact Gregorian month-end date."""
    return dt.date(year, month, calendar.monthrange(year, month)[1])


def normalize_us_ticker(sym: str) -> str:
    """Normalize US share-class ticker dot separator to hyphen (``BRK.B`` -> ``BRK-B``)."""
    return str(sym).strip().upper().replace(".", "-")


def require_safe_path(target: Path, allowed_root: Path) -> Path:
    """Normalize ``target`` and enforce it stays inside ``allowed_root`` with 0 symlinks."""
    root_res = allowed_root.resolve()
    raw_str = str(target)
    if "\x00" in raw_str:
        raise ValueError(f"NUL byte forbidden in path: {raw_str!r}")
    check = Path(os.path.normpath(os.path.abspath(raw_str)))
    if check != root_res and not str(check).startswith(str(root_res) + os.sep):
        raise ValueError(f"Path escapes allowed root {root_res}: {target}")
    cur = target
    while True:
        if cur.is_symlink():
            raise ValueError(f"Symlink forbidden at path: {cur}")
        if cur == allowed_root or cur == cur.parent:
            break
        cur = cur.parent
    resolved = target.resolve()
    if resolved != root_res and not str(resolved).startswith(str(root_res) + os.sep):
        raise ValueError(f"Path escapes allowed root {root_res}: {resolved}")
    return resolved


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Stream SHA-256 hex digest of a regular file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes, *, allowed_root: Path) -> Path:
    """Atomically write bytes via PID-scoped temp file + file fsync + os.replace + dir fsync."""
    safe = require_safe_path(path, allowed_root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.parent / f".{safe.name}.{os.getpid()}.w2part"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, safe)
        _fsync_dir(safe.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return safe


def atomic_write_parquet(
    path: Path,
    table: pa.Table,
    *,
    allowed_root: Path,
    compression: str = "zstd",
    compression_level: int = 6,
) -> Path:
    """Atomically write ZSTD Parquet with durable file + parent-directory ``os.fsync``."""
    safe = require_safe_path(path, allowed_root)
    safe.parent.mkdir(parents=True, exist_ok=True)
    tmp = safe.parent / f".{safe.name}.{os.getpid()}.w2part"
    try:
        pq.write_table(
            table,
            tmp,
            compression=compression,
            compression_level=compression_level,
            use_dictionary=True,
            write_statistics=True,
        )
        _fsync_file(tmp)
        os.replace(tmp, safe)
        _fsync_dir(safe.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return safe


def _is_ip_literal(host: str) -> bool:
    """Return True iff ``host`` parses as an IPv4/IPv6 literal."""
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def validate_harvest_url(url: str, *, allow_redirect_hosts: bool = False) -> str:
    """Validate strict HTTPS URL against exact pinned hostnames (NO wildcards/userinfo/ports)."""
    if type(url) is not str or not url or len(url) > 2048 or url.startswith("-"):
        raise ValueError(f"Unsafe or disallowed harvest URL: {url!r}")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError(f"Unsafe or disallowed harvest URL: {url!r}")
    if _SAFE_URL_CHARS_RE.fullmatch(url) is None:
        raise ValueError(f"Unsafe or disallowed harvest URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "https":
        raise ValueError(f"Unsafe or disallowed harvest URL (scheme): {url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Unsafe or disallowed harvest URL (userinfo): {url!r}")
    host = (parsed.hostname or "").lower()
    if not host or host in ("localhost", "localhost.localdomain") or _is_ip_literal(host):
        raise ValueError(f"Unsafe or disallowed harvest URL (host): {url!r}")
    allowed = ALLOWED_REDIRECT_HOSTS if allow_redirect_hosts else ALLOWED_HARVEST_HOSTS
    if host not in allowed:
        raise ValueError(f"Unsafe or disallowed harvest URL (not allowlisted): {host!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Unsafe or disallowed harvest URL (bad port): {url!r}") from exc
    if port is not None and port != 443:
        raise ValueError(f"Unsafe or disallowed harvest URL (port): {port!r}")
    return host


def build_hardened_curl_argv(
    curl_bin: str,
    url: str,
    out_path: Path,
    *,
    timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
    max_filesize_bytes: int = DEFAULT_HTTP_MAX_FILESIZE,
    allow_redirect_hosts: bool = False,
    user_agent: str = "MARS-TITAN-V15-AcademicResearch/2.0 (polite; rate-limited)",
) -> list[str]:
    """Construct hardened single-hop HTTPS-only ``curl`` argv (no shell, no ``-L``, ``-g``)."""
    validate_harvest_url(url, allow_redirect_hosts=allow_redirect_hosts)
    if not isinstance(curl_bin, str) or not curl_bin or curl_bin.startswith("-"):
        raise ValueError(f"Invalid curl binary path: {curl_bin!r}")
    t_s = require_strict_int(timeout_s, "timeout_s", min_value=1, max_value=120)
    max_b = require_strict_int(max_filesize_bytes, "max_filesize_bytes", min_value=1)
    out_s = str(out_path)
    if out_s.startswith("-") or "\x00" in out_s:
        raise ValueError(f"Unsafe curl output path: {out_s!r}")
    return [
        curl_bin,
        "-sS",
        "-g",
        "--proto",
        "=https",
        "--tlsv1.2",
        "--connect-timeout",
        "10",
        "--max-time",
        str(t_s),
        "--max-filesize",
        str(max_b),
        "-A",
        user_agent,
        "-o",
        out_s,
        "-w",
        "%{http_code}\t%{size_download}\t%{redirect_url}\t%{content_type}",
        "--",
        url,
    ]


# ---------------------------------------------------------------------------
# 2. Pure IEEE FP64 Dyadic-Scaled Strictly-Causal Primitives (0.000e+00 leak)
# ---------------------------------------------------------------------------


def _clean_f64_1d(arr: Any, name: str = "x") -> np.ndarray:
    """Validate 1D numeric input and sanitize ``±Inf`` to ``NaN`` in a fresh FP64 copy."""
    raw = require_strict_numeric_1d(arr, name)
    return np.where(np.isfinite(raw), raw, np.nan).astype(np.float64, copy=True)


def _dyadic_centered_fp64(fin: np.ndarray) -> tuple[np.ndarray, int, float, int]:
    """Exact dyadic ``frexp``/``ldexp`` shifted-anchor centering with zero overflow/cancellation.

    Returns ``(dx_scaled, exp_dx, mu_shift_u, exp_in)`` such that:
      - ``fin[i] = ldexp(u[i], exp_in)`` with ``max(|u|) in [0.5, 1.0)`` (exact bit shift!)
      - ``d0 = u - u[0]`` (zero overflow even on ``[-1e308, +1e308]``; exact subtraction!)
      - ``mu_shift_u = mean(d0)`` (true mean is ``ldexp(u[0] + mu_shift_u, exp_in)``)
      - ``dx = d0 - mu_shift_u = ldexp(dx_scaled, exp_dx)`` with ``max(|dx_scaled|) in [0.5, 1)``
      - Total exponent of ``fin - mean(fin)`` relative to ``dx_scaled`` is ``exp_in + exp_dx``.
    """
    mx = float(np.max(np.abs(fin)))
    if not math.isfinite(mx) or mx == 0.0:
        return np.zeros_like(fin, dtype=np.float64), 0, 0.0, 0
    _, exp_in = math.frexp(mx)
    # Use 1 extra bit of headroom so u[i] - u[0] stays in [-1.0, +1.0] (never overflows!)
    exp_in += 1
    u = np.ldexp(fin, -exp_in)
    d0 = u - u[0]
    mu_d0 = float(np.mean(d0, dtype=np.float64))
    dx = d0 - mu_d0
    mx_dx = float(np.max(np.abs(dx)))
    if not math.isfinite(mx_dx) or mx_dx == 0.0:
        return np.zeros_like(fin, dtype=np.float64), 0, mu_d0, exp_in
    _, exp_dx = math.frexp(mx_dx)
    dx_scaled = np.ldexp(dx, -exp_dx)
    return dx_scaled, exp_dx, mu_d0, exp_in


def _dyadic_sample_std_fp64(fin: np.ndarray) -> tuple[float, int, float, float, int]:
    """Return ``(sd_scaled, total_exp, u0, mu_d0, exp_in)`` with ``sd = ldexp(sd_s, tot_e)``."""
    cnt = fin.size
    if cnt < 2:
        return 0.0, 0, 0.0, 0.0, 0
    dx_s, exp_dx, mu_d0, exp_in = _dyadic_centered_fp64(fin)
    ss = float(np.dot(dx_s, dx_s))
    if not math.isfinite(ss) or ss <= 0.0:
        return 0.0, exp_in, float(np.ldexp(fin[0], -exp_in)), mu_d0, exp_in
    sd_s = math.sqrt(ss / float(cnt - 1))
    u0 = float(np.ldexp(fin[0], -exp_in))
    return sd_s, exp_in + exp_dx, u0, mu_d0, exp_in


def _safe_ldexp(val: float, exp: int) -> float:
    """Compute ``math.ldexp(val, exp)`` returning ``NaN`` on IEEE binary64 overflow."""
    if val == 0.0 or not math.isfinite(val):
        return val
    try:
        out = math.ldexp(val, exp)
    except OverflowError:
        return math.nan
    return out if math.isfinite(out) else math.nan


def _scaled_pearson_abs(a: np.ndarray, b: np.ndarray) -> float | None:
    """Dyadic scale-safe ``|Pearson r|`` in FP64 (exact at ``±1e308``, ``1e-300``)."""
    if a.size < 2 or a.size != b.size:
        return None
    da_s, _, _, _ = _dyadic_centered_fp64(a)
    db_s, _, _, _ = _dyadic_centered_fp64(b)
    na = float(np.dot(da_s, da_s))
    nb = float(np.dot(db_s, db_s))
    if not (math.isfinite(na) and math.isfinite(nb) and na > 0.0 and nb > 0.0):
        return None
    den = math.sqrt(na) * math.sqrt(nb)
    if den <= 0.0 or not math.isfinite(den):
        return None
    val = abs(float(np.dot(da_s, db_s)) / den)
    return min(1.0, val) if math.isfinite(val) else None


def _scaled_pearson_signed(a: np.ndarray, b: np.ndarray) -> float | None:
    """Dyadic scale-safe signed Pearson ``r`` in ``[-1, 1]``."""
    if a.size < 2 or a.size != b.size:
        return None
    da_s, _, _, _ = _dyadic_centered_fp64(a)
    db_s, _, _, _ = _dyadic_centered_fp64(b)
    na = float(np.dot(da_s, da_s))
    nb = float(np.dot(db_s, db_s))
    if not (math.isfinite(na) and math.isfinite(nb) and na > 0.0 and nb > 0.0):
        return None
    den = math.sqrt(na) * math.sqrt(nb)
    if den <= 0.0 or not math.isfinite(den):
        return None
    val = float(np.dot(da_s, db_s)) / den
    return max(-1.0, min(1.0, val)) if math.isfinite(val) else None


def causal_diff(arr: Any, lag: int = 1) -> np.ndarray:
    """Causal difference ``x[t] - x[t - lag]`` in pure FP64."""
    k = require_strict_int(lag, "lag", min_value=1)
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n > k:
        a, b = x[k:], x[:-k]
        ok = np.isfinite(a) & np.isfinite(b)
        with np.errstate(over="ignore", invalid="ignore"):
            d = np.where(ok, a - b, np.nan)
        out[k:] = np.where(np.isfinite(d), d, np.nan)
    return out


def causal_log_return(arr: Any, lag: int = 1) -> np.ndarray:
    """Causal log-return ``log(x[t] / x[t - lag])`` guarding strictly positive finite levels."""
    k = require_strict_int(lag, "lag", min_value=1)
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n > k:
        a, b = x[k:], x[:-k]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            lr = np.where(ok, np.log(np.where(ok, a, 1.0)) - np.log(np.where(ok, b, 1.0)), np.nan)
        out[k:] = np.where(np.isfinite(lr), lr, np.nan)
    return out


def causal_pct_return(arr: Any, lag: int = 1) -> np.ndarray:
    """Causal simple return ``x[t] / x[t - lag] - 1`` guarding strictly positive denominator."""
    k = require_strict_int(lag, "lag", min_value=1)
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if n > k:
        a, b = x[k:], x[:-k]
        ok = np.isfinite(a) & np.isfinite(b) & (b > 0.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            r = np.where(ok, (a / np.where(ok, b, 1.0)) - 1.0, np.nan)
        out[k:] = np.where(np.isfinite(r), r, np.nan)
    return out


def safe_div_f64(num: np.ndarray, den: np.ndarray, *, eps: float = 1e-300) -> np.ndarray:
    """Elementwise IEEE FP64 division returning NaN where invalid or ``|den| <= eps``."""
    a = np.asarray(num, dtype=np.float64)
    b = np.asarray(den, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b) & (np.abs(b) > eps)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        q = np.where(ok, a / np.where(ok, b, 1.0), np.nan)
    return np.where(np.isfinite(q), q, np.nan)


def causal_rolling_mean(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Strictly causal dyadic-safe rolling mean over ``[t - window + 1, t]`` in FP64."""
    w = require_strict_int(window, "window", min_value=1)
    mp = (
        max(2, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=1)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        seg = x[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= mp:
            mx = float(np.max(np.abs(fin)))
            if mx == 0.0:
                out[t] = 0.0
            else:
                _, e_in = math.frexp(mx)
                u = np.ldexp(fin, -(e_in + 1))
                m_u = u[0] + float(np.mean(u - u[0], dtype=np.float64))
                out[t] = _safe_ldexp(m_u, e_in + 1)
    return out


def causal_rolling_median(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Strictly causal rolling median over ``[t - window + 1, t]`` in IEEE FP64."""
    w = require_strict_int(window, "window", min_value=1)
    mp = (
        max(1, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=1)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        seg = x[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= mp:
            out[t] = float(np.median(fin))
    return out


def _causal_rolling_active_median(arr: Any, window: int) -> np.ndarray:
    """Strictly causal rolling median over the last ``window`` active (``> 0``) finite bars.

    Matches sealed ``panels/US/adv_usd.npy`` (which retains ``0.0`` / ``NaN`` on untraded
    sessions and medians the last 20 active traded ``dollar_vol_raw > 0`` observations).
    """
    w = require_strict_int(window, "window", min_value=1)
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    buf: list[float] = []
    for t in range(n):
        v = float(x[t])
        if math.isfinite(v) and v > 0.0:
            buf.append(v)
            if len(buf) > w:
                buf = buf[-w:]
            out[t] = float(np.median(buf))
    return out


def _mask_to_active_parent(derived: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Mask grid-level rolling output to ``NaN`` wherever its base ``parent`` is non-finite.

    Prevents partial-window ghost ``FRESH (+1)`` bleed after a feed stops or on ``NaN`` gaps.
    """
    d_arr = np.asarray(derived, dtype=np.float64)
    p_arr = np.asarray(parent, dtype=np.float64)
    if d_arr.shape != p_arr.shape:
        raise ValueError(f"derived shape {d_arr.shape} != parent shape {p_arr.shape}")
    return np.where(np.isfinite(p_arr), d_arr, np.nan).astype(np.float64)


def causal_rolling_sum(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Strictly causal rolling sum over ``[t - window + 1, t]`` in FP64."""
    w = require_strict_int(window, "window", min_value=1)
    mp = (
        max(2, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=1)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        seg = x[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= mp:
            s = math.fsum(fin.tolist())
            if math.isfinite(s):
                out[t] = s
    return out


def causal_rolling_std(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Dyadic shifted-anchor FP64 rolling sample std (zero overflow/cancellation)."""
    w = require_strict_int(window, "window", min_value=2)
    mp = (
        max(3, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=2)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        seg = x[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= mp:
            sd_s, tot_exp, _, _, _ = _dyadic_sample_std_fp64(fin)
            out[t] = 0.0 if sd_s == 0.0 else _safe_ldexp(sd_s, tot_exp)
    return out


def causal_rolling_zscore(
    arr: Any, window: int, *, min_periods: int | None = None, rel_eps: float = REL_VAR_FLOOR
) -> np.ndarray:
    """Dyadic shifted-anchor causal z-score using strictly trailing ``[t - W, t - 1]``."""
    w = require_strict_int(window, "window", min_value=3)
    mp = (
        max(5, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=3)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(1, n):
        xt = x[t]
        if not math.isfinite(xt):
            continue
        seg = x[max(0, t - w) : t]  # strictly excludes t (.shift(1)!)
        fin = seg[np.isfinite(seg)]
        if fin.size < mp:
            continue
        mx_all = max(abs(xt), float(np.max(np.abs(fin))))
        if mx_all == 0.0 or not math.isfinite(mx_all):
            continue
        _, e_in = math.frexp(mx_all)
        e_in += 1
        u = np.ldexp(fin, -e_in)
        ut = math.ldexp(xt, -e_in)
        d0 = u - u[0]
        mu_d0 = float(np.mean(d0, dtype=np.float64))
        dx = d0 - mu_d0
        mx_dx = float(np.max(np.abs(dx)))
        if mx_dx <= 0.0:
            continue
        _, e_dx = math.frexp(mx_dx)
        dx_s = np.ldexp(dx, -e_dx)
        sd_s = math.sqrt(max(0.0, float(np.dot(dx_s, dx_s)) / float(fin.size - 1)))
        if sd_s <= rel_eps:
            continue
        num_s = _safe_ldexp((ut - u[0]) - mu_d0, -e_dx)
        if math.isfinite(num_s):
            z = num_s / sd_s
            if math.isfinite(z):
                out[t] = z
    return out


def causal_rolling_pct_rank(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Strictly causal percentile rank of ``x[t]`` against trailing ``[t - W, t - 1]``."""
    w = require_strict_int(window, "window", min_value=3)
    mp = (
        max(5, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=3)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(1, n):
        xt = x[t]
        if not math.isfinite(xt):
            continue
        fin = x[max(0, t - w) : t]
        fin = fin[np.isfinite(fin)]
        if fin.size >= mp:
            out[t] = (float(np.sum(fin < xt)) + 0.5 * float(np.sum(fin == xt))) / float(fin.size)
    return out


def causal_rolling_skew(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Dyadic shifted-anchor FP64 rolling skewness over ``[t - W + 1, t]``."""
    w = require_strict_int(window, "window", min_value=5)
    mp = (
        max(6, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=5)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        fin = x[max(0, t - w + 1) : t + 1]
        fin = fin[np.isfinite(fin)]
        if fin.size >= mp:
            dx_s, _, _, _ = _dyadic_centered_fp64(fin)
            m2 = float(np.mean(dx_s * dx_s, dtype=np.float64))
            if m2 > 1e-24:
                m3 = float(np.mean(dx_s * dx_s * dx_s, dtype=np.float64))
                sk = m3 / (m2 * math.sqrt(m2))
                if math.isfinite(sk):
                    out[t] = sk
    return out


def causal_rolling_sharpe(
    arr: Any, window: int, *, ann: float = 252.0, min_periods: int | None = None
) -> np.ndarray:
    """Positive-homogeneous dyadic-scaled causal rolling Sharpe ratio (exact at 1e±300)."""
    w = require_strict_int(window, "window", min_value=5)
    mp = (
        max(5, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=5)
    )
    x = _clean_f64_1d(arr, "arr")
    scale = math.sqrt(float(ann))
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        fin = x[max(0, t - w + 1) : t + 1]
        fin = fin[np.isfinite(fin)]
        if fin.size >= mp:
            sd_s, tot_exp, u0, mu_d0, exp_in = _dyadic_sample_std_fp64(fin)
            if sd_s <= REL_VAR_FLOOR:
                continue
            mu_u = u0 + mu_d0
            exp_diff = exp_in - tot_exp
            ratio = _safe_ldexp(mu_u / sd_s, exp_diff)
            if math.isfinite(ratio):
                val = ratio * scale
                if math.isfinite(val):
                    out[t] = val
    return out


def causal_rolling_downside_vol(
    arr: Any, window: int, *, ann: float = 252.0, min_periods: int | None = None
) -> np.ndarray:
    """Dyadic-scaled annualized causal downside semivolatility."""
    w = require_strict_int(window, "window", min_value=5)
    mp = (
        max(5, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=5)
    )
    x = _clean_f64_1d(arr, "arr")
    scale = math.sqrt(float(ann))
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        fin = x[max(0, t - w + 1) : t + 1]
        fin = fin[np.isfinite(fin)]
        if fin.size >= mp:
            neg = np.minimum(fin, 0.0)
            mx = float(np.max(np.abs(neg)))
            if mx == 0.0:
                out[t] = 0.0
            else:
                _, e_in = math.frexp(mx)
                u = np.ldexp(neg, -e_in)
                rms_u = math.sqrt(float(np.mean(u * u, dtype=np.float64)))
                dv = _safe_ldexp(rms_u * scale, e_in)
                if math.isfinite(dv):
                    out[t] = dv
    return out


def causal_rolling_drawdown(level: Any, window: int) -> np.ndarray:
    """Causal rolling drawdown ``x[t] / max(x[t-W+1:t+1]) - 1`` for positive levels."""
    w = require_strict_int(window, "window", min_value=2)
    x = _clean_f64_1d(level, "level")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        xt = x[t]
        if not math.isfinite(xt) or xt <= 0.0:
            continue
        seg = x[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg) & (seg > 0.0)]
        if fin.size >= 2:
            pk = float(np.max(fin))
            if pk > 0.0:
                out[t] = (xt / pk) - 1.0
    return out


def causal_rolling_ar1(arr: Any, window: int, *, min_periods: int | None = None) -> np.ndarray:
    """Dyadic shifted-anchor causal rolling lag-1 autocorrelation."""
    w = require_strict_int(window, "window", min_value=6)
    mp = (
        max(6, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=6)
    )
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(1, n):
        lo = max(0, t - w + 1)
        a, b = x[lo + 1 : t + 1], x[lo:t]
        ok = np.isfinite(a) & np.isfinite(b)
        if int(np.sum(ok)) >= mp:
            r = _scaled_pearson_signed(a[ok], b[ok])
            if r is not None:
                out[t] = r
    return out


def causal_rolling_corr(
    a_in: Any, b_in: Any, window: int, *, min_periods: int | None = None
) -> np.ndarray:
    """Dyadic shifted-anchor causal rolling Pearson correlation in FP64."""
    w = require_strict_int(window, "window", min_value=5)
    mp = (
        max(6, w // 3)
        if min_periods is None
        else require_strict_int(min_periods, "min_periods", min_value=5)
    )
    a = _clean_f64_1d(a_in, "a_in")
    b = _clean_f64_1d(b_in, "b_in")
    if a.size != b.size:
        raise ValueError(f"Length mismatch: {a.size} vs {b.size}")
    n = a.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        lo = max(0, t - w + 1)
        sa, sb = a[lo : t + 1], b[lo : t + 1]
        ok = np.isfinite(sa) & np.isfinite(sb)
        if int(np.sum(ok)) >= mp:
            r = _scaled_pearson_signed(sa[ok], sb[ok])
            if r is not None:
                out[t] = r
    return out


def causal_variance_ratio(arr: Any, q: int, window: int) -> np.ndarray:
    """Dyadic-scaled causal Lo-MacKinlay variance ratio without splicing across NaN gaps."""
    qv = require_strict_int(q, "q", min_value=2)
    w = require_strict_int(window, "window", min_value=qv + 5)
    x = _clean_f64_1d(arr, "arr")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(w - 1, n):
        seg = x[t - w + 1 : t + 1]
        fin_mask = np.isfinite(seg)
        if int(np.sum(fin_mask)) < max(qv + 4, w // 2):
            continue
        fin = seg[fin_mask]
        sd1_s, exp1, _, _, exp_in = _dyadic_sample_std_fp64(fin)
        if sd1_s <= REL_VAR_FLOOR:
            continue
        # Only form q-period overlapping sums over contiguous finite runs (never splice NaNs!)
        u_seg = np.where(fin_mask, np.ldexp(np.where(fin_mask, seg, 0.0), -exp_in), np.nan)
        rq_list: list[float] = []
        for i in range(w - qv + 1):
            blk = u_seg[i : i + qv]
            if bool(np.all(np.isfinite(blk))):
                rq_list.append(math.fsum(blk.tolist()))
        if len(rq_list) < 3:
            continue
        rq = np.array(rq_list, dtype=np.float64)
        sdq_s, expq, _, _, _ = _dyadic_sample_std_fp64(rq)
        ratio_sd = _safe_ldexp(sdq_s / sd1_s, (expq + exp_in) - exp1)
        if math.isfinite(ratio_sd):
            vr = (ratio_sd * ratio_sd) / float(qv)
            if math.isfinite(vr):
                out[t] = vr
    return out


def causal_consec_true(cond: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Count consecutive True sessions causally; returns NaN where ``valid`` is False."""
    c = np.asarray(cond, dtype=np.bool_)
    v = np.asarray(valid, dtype=np.bool_)
    out = np.full(c.size, np.nan, dtype=np.float64)
    run = 0.0
    for t in range(c.size):
        if not v[t]:
            run = 0.0
            continue
        run = run + 1.0 if c[t] else 0.0
        out[t] = run
    return out


def causal_rough_vol_hurst(rv: Any, window: int = 63, *, q: float = 1.0) -> np.ndarray:
    """Gatheral-Jaisson-Rosenbaum rough-volatility Hurst exponent ``H`` of ``log(RV)``."""
    w = require_strict_int(window, "window", min_value=20)
    x = _clean_f64_1d(rv, "rv")
    lags = np.array([1, 2, 3, 5, 8, 13], dtype=np.int64)
    lags = lags[lags < w // 2]
    log_l = np.log(lags.astype(np.float64))
    dl = log_l - float(np.mean(log_l))
    dl_ss = float(np.dot(dl, dl))
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    if dl_ss <= 0.0:
        return out
    pos = np.isfinite(x) & (x > 0.0)
    lx = np.where(pos, np.log(np.where(pos, x, 1.0)), np.nan)
    for t in range(w - 1, n):
        seg = lx[t - w + 1 : t + 1]
        if int(np.sum(np.isfinite(seg))) < max(16, (w * 2) // 3):
            continue
        vals = np.empty(lags.size, dtype=np.float64)
        ok_all = True
        for i, lag in enumerate(lags):
            diff = np.abs(seg[int(lag) :] - seg[: -int(lag)])
            fin = diff[np.isfinite(diff)]
            if fin.size < 5:
                ok_all = False
                break
            m = float(np.mean(fin**q))
            if not math.isfinite(m) or m <= 1e-24:
                ok_all = False
                break
            vals[i] = math.log(m)
        if ok_all:
            dv = vals - float(np.mean(vals))
            h_est = (float(np.dot(dl, dv)) / dl_ss) / float(q)
            if math.isfinite(h_est):
                out[t] = max(-0.5, min(1.5, h_est))
    return out


def causal_rs_hurst(ret: Any, window: int = 63) -> np.ndarray:
    """Dyadic shifted-anchor causal Rescaled-Range (R/S) Hurst exponent."""
    w = require_strict_int(window, "window", min_value=20)
    x = _clean_f64_1d(ret, "ret")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(w - 1, n):
        fin = x[t - w + 1 : t + 1]
        fin = fin[np.isfinite(fin)]
        m = fin.size
        if m < max(16, (w * 2) // 3):
            continue
        dx_s, _, _, _ = _dyadic_centered_fp64(fin)
        sd_s = math.sqrt(max(0.0, float(np.dot(dx_s, dx_s)) / float(m - 1)))
        if sd_s <= REL_VAR_FLOOR:
            continue
        y = np.cumsum(dx_s)
        rng_val = float(np.max(y) - np.min(y))
        if rng_val > 0.0:
            h_val = math.log(rng_val / sd_s) / math.log(float(m))
            if math.isfinite(h_val):
                out[t] = max(0.0, min(1.5, h_val))
    return out


def causal_spectral_entropy(ret: Any, window: int = 64) -> np.ndarray:
    """Normalized causal FFT Shannon spectral entropy in ``[0, 1]`` (zero NaN dropping!)."""
    w = require_strict_int(window, "window", min_value=16)
    x = _clean_f64_1d(ret, "ret")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(w - 1, n):
        seg = x[t - w + 1 : t + 1]
        fin_m = np.isfinite(seg)
        # Preserve uniform sampling grid: fill isolated interior missing gaps with window mean
        # only when >= 90% of slots are finite; never drop samples (preserves DFT spacing!).
        n_fin = int(np.sum(fin_m))
        if n_fin < max(14, int(math.ceil(0.90 * w))):
            continue
        dx_s, _, _, _ = _dyadic_centered_fp64(seg[fin_m])
        if n_fin == w:
            grid_dx = dx_s
        else:
            grid_dx = np.zeros(w, dtype=np.float64)
            grid_dx[fin_m] = dx_s
        spec = np.abs(np.fft.rfft(grid_dx)) ** 2
        if spec.size <= 2:
            continue
        psd = spec[1:]
        tot = float(np.sum(psd))
        if tot <= 0.0 or not math.isfinite(tot):
            continue
        p = psd / tot
        pos = p[p > 0.0]
        ent = -float(np.sum(pos * np.log(pos))) / math.log(float(psd.size))
        if math.isfinite(ent):
            out[t] = max(0.0, min(1.0, ent))
    return out


def causal_permutation_entropy(ret: Any, window: int = 63, *, order: int = 3) -> np.ndarray:
    """Normalized Bandt-Pompe ordinal permutation entropy (fast vectorized order=3)."""
    w = require_strict_int(window, "window", min_value=12)
    ord_v = require_strict_int(order, "order", min_value=3, max_value=4)
    x = _clean_f64_1d(ret, "ret")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    max_ent = math.log(float(math.factorial(ord_v)))
    for t in range(w - 1, n):
        fin = x[t - w + 1 : t + 1]
        fin = fin[np.isfinite(fin)]
        m = fin.size
        if m < max(ord_v + 6, w // 2):
            continue
        total = m - ord_v + 1
        if ord_v == 3:
            a0, a1, a2 = fin[:-2], fin[1:-1], fin[2:]
            codes = (
                ((a0 > a1).astype(np.int64) << 2)
                | ((a0 > a2).astype(np.int64) << 1)
                | (a1 > a2).astype(np.int64)
            )
            bc = np.bincount(codes, minlength=8)
            pos = bc[bc > 0].astype(np.float64) / float(total)
            ent = -float(np.sum(pos * np.log(pos)))
        else:
            counts: dict[tuple[int, ...], int] = {}
            for i in range(total):
                pat = tuple(int(k) for k in np.argsort(fin[i : i + ord_v], kind="mergesort"))
                counts[pat] = counts.get(pat, 0) + 1
            ent = -math.fsum((c / total) * math.log(c / total) for c in counts.values())
        val = ent / max_ent
        if math.isfinite(val):
            out[t] = max(0.0, min(1.0, val))
    return out


def causal_lempel_ziv_complexity(ret: Any, window: int = 63) -> np.ndarray:
    """Normalized Kaspar-Schuster (1987) LZ76 binary sign complexity (standard ``c=0`` init)."""
    w = require_strict_int(window, "window", min_value=16)
    x = _clean_f64_1d(ret, "ret")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(w - 1, n):
        fin = x[t - w + 1 : t + 1]
        fin = fin[np.isfinite(fin)]
        m = fin.size
        if m < max(14, w // 2):
            continue
        bits = "".join("1" if v >= 0.0 else "0" for v in fin)
        i = 0
        c = 0
        l_sub = 1
        while i + l_sub <= m:
            if bits[i : i + l_sub] in bits[: i + l_sub - 1]:
                l_sub += 1
            else:
                c += 1
                i += l_sub
                l_sub = 1
        if i < m:
            c += 1
        norm = float(c) * math.log2(float(m)) / float(m)
        if math.isfinite(norm):
            out[t] = norm
    return out


def causal_hill_tail_index(
    ret: Any, window: int = 63, *, side: str = "left", tail_frac: float = 0.15
) -> np.ndarray:
    """Causal Hill tail-index estimator ``alpha = k / sum(log(x_(i) / x_(k)))``."""
    w = require_strict_int(window, "window", min_value=20)
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    x = _clean_f64_1d(ret, "ret")
    n = x.size
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(w - 1, n):
        fin = x[t - w + 1 : t + 1]
        fin = fin[np.isfinite(fin)]
        if fin.size < max(16, w // 2):
            continue
        mag = -fin[fin < 0.0] if side == "left" else fin[fin > 0.0]
        k = max(3, int(round(fin.size * tail_frac)))
        if mag.size <= k:
            continue
        mag_s = np.sort(mag)[::-1]
        thresh = float(mag_s[k])
        if thresh <= 1e-300:
            continue
        denom = float(np.sum(np.log(mag_s[:k]) - math.log(thresh)))
        if denom > 1e-12:
            alpha = float(k) / denom
            if math.isfinite(alpha):
                out[t] = min(alpha, 50.0)
    return out


def causal_mahalanobis_turbulence(
    mat: np.ndarray, window: int = 63, *, min_shrink: float = 0.05
) -> np.ndarray:
    """Kritzman-Li turbulence strictly using trailing ``[t - W, t - 1]`` (excludes ``t``!)."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    n, p = arr.shape
    w = require_strict_int(window, "window", min_value=max(6, p + 2))
    out = np.full(n, np.nan, dtype=np.float64)
    if p < 2:
        return out
    clean = np.where(np.isfinite(arr), arr, np.nan)
    eye = np.eye(p, dtype=np.float64)
    for t in range(w, n):
        rt = clean[t]
        if not bool(np.all(np.isfinite(rt))):
            continue
        hist = clean[t - w : t]
        h = hist[np.all(np.isfinite(hist), axis=1)]
        m = h.shape[0]
        if m < max(p + 3, w // 2):
            continue
        mx = max(float(np.max(np.abs(h))), float(np.max(np.abs(rt))))
        if mx == 0.0 or not math.isfinite(mx):
            continue
        _, e_in = math.frexp(mx)
        e_in += 1
        hs = np.ldexp(h, -e_in)
        rs = np.ldexp(rt, -e_in)
        mu = hs[0] + np.mean(hs - hs[0], axis=0, dtype=np.float64)
        xc = hs - mu
        s = (xc.T @ xc) / float(m - 1)
        tr_avg = float(np.trace(s)) / float(p)
        if not math.isfinite(tr_avg) or tr_avg <= 0.0:
            continue
        s_sh = (1.0 - min_shrink) * s + (min_shrink * tr_avg) * eye
        diff = rs - mu
        try:
            sol = np.linalg.solve(s_sh, diff)
        except np.linalg.LinAlgError:
            continue
        quad = float(np.dot(diff, sol)) / float(p)
        if math.isfinite(quad) and quad >= 0.0:
            out[t] = quad
    return out


def causal_absorption_ratio(
    mat: np.ndarray, window: int = 63, *, k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Causal eigenvalue absorption ratio ``sum(top_k lambda)/sum(lambda)`` & effective rank."""
    arr = np.asarray(mat, dtype=np.float64)
    n, p = arr.shape
    w = require_strict_int(window, "window", min_value=10)
    kv = min(require_strict_int(k, "k", min_value=1), p)
    ar = np.full(n, np.nan, dtype=np.float64)
    eff_r = np.full(n, np.nan, dtype=np.float64)
    clean = np.where(np.isfinite(arr), arr, np.nan)
    for t in range(w - 1, n):
        hist = clean[t - w + 1 : t + 1]
        ok_cols = np.sum(np.isfinite(hist), axis=0) >= max(8, (w * 2) // 3)
        sub = hist[:, ok_cols]
        if sub.shape[1] < max(3, kv):
            continue
        h = sub[np.all(np.isfinite(sub), axis=1)]
        if h.shape[0] < max(8, w // 2):
            continue
        mx = float(np.max(np.abs(h)))
        if mx == 0.0 or not math.isfinite(mx):
            continue
        _, e_in = math.frexp(mx)
        hs = np.ldexp(h, -(e_in + 1))
        xc = hs - (hs[0] + np.mean(hs - hs[0], axis=0, dtype=np.float64))
        cov = (xc.T @ xc) / float(hs.shape[0] - 1)
        try:
            eigs = np.linalg.eigvalsh(cov)
        except np.linalg.LinAlgError:
            continue
        eigs = np.maximum(eigs, 0.0)[::-1]
        tot = float(np.sum(eigs))
        if tot <= 0.0 or not math.isfinite(tot):
            continue
        ar[t] = float(np.sum(eigs[:kv])) / tot
        probs = eigs / tot
        pos = probs[probs > 0.0]
        eff_r[t] = math.exp(-float(np.sum(pos * np.log(pos)))) / float(sub.shape[1])
    return ar, eff_r


def compute_cs_return_moments_fp64(rets: np.ndarray) -> dict[str, float]:
    """Dyadic shifted-anchor FP64 cross-sectional mean, std, skew, excess kurtosis."""
    r = np.asarray(rets, dtype=np.float64)
    fin = r[np.isfinite(r)]
    cnt = int(fin.size)
    if cnt == 0:
        return {
            "n": 0.0,
            "mean": math.nan,
            "std": math.nan,
            "skew": math.nan,
            "kurt_excess": math.nan,
        }
    mx = float(np.max(np.abs(fin)))
    if mx == 0.0:
        return {"n": float(cnt), "mean": 0.0, "std": 0.0, "skew": math.nan, "kurt_excess": math.nan}
    sd_s, tot_exp, u0, mu_d0, exp_in = _dyadic_sample_std_fp64(fin)
    mu = _safe_ldexp(u0 + mu_d0, exp_in)
    if cnt < 2:
        return {
            "n": float(cnt),
            "mean": mu,
            "std": math.nan,
            "skew": math.nan,
            "kurt_excess": math.nan,
        }
    sd = 0.0 if sd_s == 0.0 else _safe_ldexp(sd_s, tot_exp)
    if cnt < 4 or sd_s <= REL_VAR_FLOOR:
        return {"n": float(cnt), "mean": mu, "std": sd, "skew": math.nan, "kurt_excess": math.nan}
    dx_s, _, _, _ = _dyadic_centered_fp64(fin)
    m2 = float(np.mean(dx_s * dx_s, dtype=np.float64))
    if m2 <= 1e-24:
        return {"n": float(cnt), "mean": mu, "std": sd, "skew": math.nan, "kurt_excess": math.nan}
    m3 = float(np.mean(dx_s * dx_s * dx_s, dtype=np.float64))
    m4 = float(np.mean((dx_s * dx_s) ** 2, dtype=np.float64))
    return {
        "n": float(cnt),
        "mean": mu,
        "std": sd,
        "skew": m3 / (m2 * math.sqrt(m2)),
        "kurt_excess": (m4 / (m2 * m2)) - 3.0,
    }


def compute_fixed_k_core_breadth(
    rets: np.ndarray, dvol: np.ndarray, *, k: int = 500, top_m: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant liquid-core breadth using top-``K`` assets strictly by ``T-1`` dollar vol."""
    r = np.asarray(rets, dtype=np.float64)
    dv = np.asarray(dvol, dtype=np.float64)
    if r.shape != dv.shape or r.ndim != 2:
        raise ValueError(f"Expected matching 2D shapes, got {r.shape} vs {dv.shape}")
    t_len = r.shape[0]
    kv = require_strict_int(k, "k", min_value=2)
    tm = require_strict_int(top_m, "top_m", min_value=1)
    hhi = np.full(t_len, np.nan, dtype=np.float64)
    top_share = np.full(t_len, np.nan, dtype=np.float64)
    cs_std = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        prev_dv = dv[t - 1]
        idx_ok = np.where(np.isfinite(prev_dv) & (prev_dv > 0.0))[0]
        if idx_ok.size < 2:
            continue
        use_k = min(kv, idx_ok.size)
        core_idx = (
            np.sort(idx_ok[np.argpartition(prev_dv[idx_ok], -use_k)[-use_k:]])
            if idx_ok.size > use_k
            else idx_ok
        )
        cur_dv = dv[t, core_idx]
        fin_dv = cur_dv[np.isfinite(cur_dv) & (cur_dv > 0.0)]
        if fin_dv.size >= 2:
            tot = float(np.sum(fin_dv))
            if tot > 0.0:
                w = fin_dv / tot
                hhi[t] = float(np.dot(w, w))
                top_share[t] = float(np.sum(np.sort(w)[-min(tm, fin_dv.size) :]))
        cur_r = r[t, core_idx]
        fin_r = cur_r[np.isfinite(cur_r)]
        if fin_r.size >= 3:
            cs_std[t] = compute_cs_return_moments_fp64(np.clip(fin_r, RET_CLIP_LO, RET_CLIP_HI))[
                "std"
            ]
    return hhi, top_share, cs_std


def _safe_row_mean(mat: np.ndarray, min_cnt: int = 1) -> np.ndarray:
    """Row-wise FP64 mean without RuntimeWarning on all-NaN rows."""
    m = np.asarray(mat, dtype=np.float64)
    fin = np.isfinite(m)
    cnt = np.sum(fin, axis=1)
    s = np.sum(np.where(fin, m, 0.0), axis=1, dtype=np.float64)
    return np.where(cnt >= min_cnt, s / np.where(cnt >= min_cnt, cnt, 1), np.nan)


def _safe_row_std(mat: np.ndarray, min_cnt: int = 2) -> np.ndarray:
    """Two-pass mean-centered row-wise FP64 sample std without RuntimeWarning."""
    m = np.asarray(mat, dtype=np.float64)
    fin = np.isfinite(m)
    cnt = np.sum(fin, axis=1)
    mu = _safe_row_mean(m, min_cnt=min_cnt)
    dx = np.where(fin, m - np.where(np.isfinite(mu), mu, 0.0)[:, None], 0.0)
    ss = np.sum(dx * dx, axis=1, dtype=np.float64)
    return np.where(
        cnt >= min_cnt, np.sqrt(np.maximum(0.0, ss / np.where(cnt >= min_cnt, cnt - 1, 1))), np.nan
    )


def _safe_row_iqr(mat: np.ndarray, min_cnt: int = 4) -> np.ndarray:
    """Row-wise IQR (p75 - p25) in FP64 without RuntimeWarning."""
    m = np.asarray(mat, dtype=np.float64)
    out = np.full(m.shape[0], np.nan, dtype=np.float64)
    for i in range(m.shape[0]):
        fin = m[i][np.isfinite(m[i])]
        if fin.size >= min_cnt:
            q25, q75 = np.percentile(fin, [25.0, 75.0])
            out[i] = float(q75 - q25)
    return out


def pit_asof_align_fp64(
    grid_ts_ns: Any,
    obs_avail_ts_ns: Any,
    obs_vals: Any,
    *,
    max_staleness_days: int | None = None,
    fresh_max_age_days: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict backward PIT as-of alignment guaranteeing ``obs_avail_ts_ns <= grid_ts_ns``.

    Hardening:
      - Ignores ``INT64_MIN`` and ``INT64_MIN + 1`` sentinel timestamps (never leaks bogus age).
      - Coalesces tied ``obs_avail_ts_ns`` timestamps (e.g. weekend releases mapping to Monday
        ``12:00Z``) by retaining the last finite observation in each equal-timestamp group, while
        preserving standalone explicit ``NaN`` timestamps so explicit missing releases mask
        subsequent forward-fill to ``NaN`` / ``era_i8 = -1`` (``CX-04b``).
      - Enforces non-decreasing non-sentinel ``grid_ts_ns`` and checks initial staleness age
        against ``fresh_max_age_days`` at the first valid grid slot so pre-existing stale carry
        (e.g. ``30.375`` days old at ``grid[0]``) is tagged ``STALE_PIT (0)`` (``CX-04c``).
      - Uses Python arbitrary-precision ``int`` subtraction to avoid signed ``int64`` overflow.
    """
    g_ts = require_strict_signed_int_1d(grid_ts_ns, "grid_ts_ns")
    o_ts = require_strict_signed_int_1d(obs_avail_ts_ns, "obs_avail_ts_ns")
    o_v = _clean_f64_1d(obs_vals, "obs_vals")
    if o_ts.size != o_v.size:
        raise ValueError(f"obs_avail_ts_ns ({o_ts.size}) != obs_vals ({o_v.size})")
    if (
        isinstance(fresh_max_age_days, bool)
        or not isinstance(fresh_max_age_days, (int, float))
        or not math.isfinite(float(fresh_max_age_days))
        or float(fresh_max_age_days) < 0.0
    ):
        raise ValueError(
            f"fresh_max_age_days must be finite and >= 0.0, got {fresh_max_age_days!r}"
        )
    fresh_max_age_ns = int(round(float(fresh_max_age_days) * float(NS_PER_DAY)))
    max_age_ns: int | None = None
    if max_staleness_days is not None:
        max_age_ns = (
            require_strict_int(max_staleness_days, "max_staleness_days", min_value=0) * NS_PER_DAY
        )

    valid_g = (g_ts != INT64_MIN) & (g_ts != INT64_MIN_PLUS_1)
    g_non_sent = g_ts[valid_g]
    if g_non_sent.size >= 2 and bool(np.any(g_non_sent[1:] < g_non_sent[:-1])):
        raise ValueError("grid_ts_ns must be monotonically non-decreasing on non-sentinel entries")

    n = g_ts.size
    vals = np.full(n, np.nan, dtype=np.float64)
    era = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    age_days = np.full(n, np.nan, dtype=np.float64)
    if o_ts.size == 0 or n == 0:
        return vals, era, age_days

    valid_ts = (o_ts != INT64_MIN) & (o_ts != INT64_MIN_PLUS_1)
    if not bool(np.any(valid_ts)):
        return vals, era, age_days
    o_ts_v = o_ts[valid_ts]
    o_v_v = o_v[valid_ts]
    order = np.argsort(o_ts_v, kind="mergesort")
    o_ts_raw = o_ts_v[order]
    o_v_raw = o_v_v[order]

    # Coalesce duplicate avail_ts_ns groups (keeping last finite value, or NaN if all non-finite)
    if o_ts_raw.size > 1 and bool(np.any(o_ts_raw[1:] == o_ts_raw[:-1])):
        c_ts_list: list[int] = []
        c_v_list: list[float] = []
        m_raw = int(o_ts_raw.size)
        k = 0
        while k < m_raw:
            t_cur = int(o_ts_raw[k])
            chosen_v = math.nan
            while k < m_raw and int(o_ts_raw[k]) == t_cur:
                vk = float(o_v_raw[k])
                if math.isfinite(vk):
                    chosen_v = vk
                k += 1
            c_ts_list.append(t_cur)
            c_v_list.append(chosen_v)
        o_ts_s = np.array(c_ts_list, dtype=np.int64)
        o_v_s = np.array(c_v_list, dtype=np.float64)
    else:
        o_ts_s = o_ts_raw
        o_v_s = o_v_raw

    idx = np.searchsorted(o_ts_s, g_ts, side="right") - 1
    prev_j = -1
    prev_gi: int | None = None
    for i in range(n):
        gi = int(g_ts[i])
        if gi == INT64_MIN or gi == INT64_MIN_PLUS_1:
            continue
        j = int(idx[i])
        if j < 0:
            prev_gi = gi
            continue
        v = float(o_v_s[j])
        if not math.isfinite(v):
            prev_j = j
            prev_gi = gi
            continue
        obs_t = int(o_ts_s[j])
        dt_ns = gi - obs_t
        if dt_ns < 0:
            prev_gi = gi
            continue
        if max_age_ns is not None and dt_ns > max_age_ns:
            prev_gi = gi
            continue
        vals[i] = v
        age_days[i] = float(dt_ns) / float(NS_PER_DAY)
        if prev_gi is None:
            is_fresh = dt_ns <= fresh_max_age_ns
        else:
            is_fresh = (j != prev_j) and (obs_t > prev_gi or dt_ns <= fresh_max_age_ns)
        era[i] = PRESENCE_FRESH if is_fresh else PRESENCE_STALE_PIT
        prev_j = j
        prev_gi = gi
    return vals, era, age_days


def combine_era_hints(*hints: np.ndarray) -> np.ndarray:
    """Propagate ``STALE_PIT (0)`` accurately across multi-input derived features (P1-8).

    Returns ``+1`` iff all inputs are active (``>= 0``) AND at least one is ``FRESH (+1)``;
    ``0`` iff all inputs are active and ALL are ``STALE_PIT (0)``; ``-1`` if any is ``-1``.
    """
    if not hints:
        raise ValueError("combine_era_hints requires at least one array")
    arrs = [np.asarray(h, dtype=np.int8) for h in hints]
    out_any_abs = np.zeros_like(arrs[0], dtype=np.bool_)
    out_any_fresh = np.zeros_like(arrs[0], dtype=np.bool_)
    for a in arrs:
        out_any_abs |= a == PRESENCE_ERA_ABSENT
        out_any_fresh |= a == PRESENCE_FRESH
    return np.where(
        out_any_abs,
        PRESENCE_ERA_ABSENT,
        np.where(out_any_fresh, PRESENCE_FRESH, PRESENCE_STALE_PIT),
    ).astype(np.int8)


def combine_era_hints_any_active(*hints: np.ndarray) -> np.ndarray:
    """Propagate ``EraTag`` for row-mean/std baskets where subset of inputs may be absent."""
    if not hints:
        raise ValueError("combine_era_hints_any_active requires at least one array")
    arrs = [np.asarray(h, dtype=np.int8) for h in hints]
    any_act = np.zeros_like(arrs[0], dtype=np.bool_)
    any_fresh = np.zeros_like(arrs[0], dtype=np.bool_)
    for a in arrs:
        any_act |= a >= 0
        any_fresh |= a == PRESENCE_FRESH
    return np.where(
        ~any_act,
        PRESENCE_ERA_ABSENT,
        np.where(any_fresh, PRESENCE_FRESH, PRESENCE_STALE_PIT),
    ).astype(np.int8)


# ---------------------------------------------------------------------------
# 3. Fail-Closed Bijective EraTag Table Builder, Loader & Mode-A Gate
# ---------------------------------------------------------------------------


def per_feature_era_col(name: str) -> str:
    """Return canonical per-feature ``EraTag`` column name ``<feat>__era_i8``."""
    return f"{name}{ERA_SUFFIX}"


def build_bijective_wave2_table(
    *,
    meta_cols: Mapping[str, pa.Array],
    features: Mapping[str, np.ndarray],
    era_hints: Mapping[str, np.ndarray] | None = None,
    data_mode: str,
    extra_metadata: Mapping[str, str] | None = None,
    strict_hints: bool = True,
) -> pa.Table:
    """Build PyArrow table enforcing exact bijection ``(era_i8 == -1) <=> ~isfinite(x)``.

    When ``strict_hints=True`` (default), fails closed on any hint outside ``{-1, 0, 1}``
    OR ``hint == -1`` paired with a finite feature value (P1-8).
    """
    arrays: list[pa.Array] = []
    fields: list[pa.Field] = []
    n_rows: int | None = None
    for mk, ma in meta_cols.items():
        if n_rows is None:
            n_rows = len(ma)
        elif len(ma) != n_rows:
            raise ValueError(f"Meta column {mk!r} length {len(ma)} != {n_rows}")
        arrays.append(ma)
        fields.append(pa.field(mk, ma.type))
    if n_rows is None:
        raise ValueError("meta_cols must contain at least one column")

    feat_cols: list[str] = []
    pmap: dict[str, str] = {}
    for fname, raw_arr in features.items():
        x = np.asarray(raw_arr, dtype=np.float64)
        if x.shape != (n_rows,):
            raise ValueError(f"Feature {fname!r} shape {x.shape} != ({n_rows},)")
        fin = np.isfinite(x)
        x_clean = np.where(fin, x, np.nan).astype(np.float64)
        if era_hints is not None and fname in era_hints:
            h_raw = np.asarray(era_hints[fname])
            if h_raw.shape != (n_rows,):
                raise ValueError(f"Era hint {fname!r} shape {h_raw.shape} != ({n_rows},)")
            if h_raw.dtype.kind != "i":
                raise TypeError(
                    f"Era hint {fname!r} must have signed int dtype, got {h_raw.dtype!r}"
                )
            bad_code = (h_raw != -1) & (h_raw != 0) & (h_raw != 1)
            if bool(np.any(bad_code)):
                bad_v = int(h_raw[bad_code][0])
                raise ValueError(
                    f"Invalid era_i8 hint code for {fname!r}: {bad_v} not in {{-1,0,1}}"
                )
            hint = h_raw.astype(np.int8, copy=False)
            inact_fin = (hint == PRESENCE_ERA_ABSENT) & fin
            if strict_hints and bool(np.any(inact_fin)):
                raise ValueError(
                    f"Era hint for {fname!r} has {int(np.sum(inact_fin))} inactive_finite cells "
                    "(hint == -1 while value is finite)"
                )
            act_nf = (hint >= PRESENCE_STALE_PIT) & ~fin
            if strict_hints and bool(np.any(act_nf)):
                raise ValueError(
                    f"Era hint for {fname!r} has {int(np.sum(act_nf))} active_nonfinite cells "
                    "(hint >= 0 while value is non-finite)"
                )
            active_tag = np.where(hint == PRESENCE_FRESH, PRESENCE_FRESH, PRESENCE_STALE_PIT)
        else:
            active_tag = np.full(n_rows, PRESENCE_FRESH, dtype=np.int8)
        era = np.where(fin, active_tag, PRESENCE_ERA_ABSENT).astype(np.int8)
        ec = per_feature_era_col(fname)
        arrays.append(pa.array(x_clean, type=pa.float64()))
        fields.append(pa.field(fname, pa.float64()))
        arrays.append(pa.array(era, type=pa.int8()))
        fields.append(pa.field(ec, pa.int8()))
        feat_cols.append(fname)
        pmap[fname] = ec

    meta: dict[bytes, bytes] = {
        b"v15_schema_version": WAVE2_SCHEMA_VERSION.encode("utf-8"),
        b"v15_data_mode": str(data_mode).encode("utf-8"),
        b"v15_feature_cols_json": dumps_strict_json_str(feat_cols).encode("utf-8"),
        b"v15_feature_presence_map_json": dumps_strict_json_str(pmap).encode("utf-8"),
    }
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[k.encode("utf-8")] = v.encode("utf-8")
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=meta))


def audit_wave2_overlay_bijection(table: pa.Table) -> dict[str, Any]:
    """Audit bijection ``(era_i8 == -1) <=> ~isfinite(x)`` and valid ``{-1, 0, 1}`` codes."""
    meta = table.schema.metadata or {}
    if b"v15_feature_presence_map_json" not in meta:
        raise ValueError("Overlay table missing v15_feature_presence_map_json Arrow metadata")
    pmap: dict[str, str] = loads_strict_json(meta[b"v15_feature_presence_map_json"].decode("utf-8"))
    act_nf = 0
    inact_f = 0
    bad_era = 0
    act_nf_cols: list[str] = []
    inact_f_cols: list[str] = []
    bad_era_cols: list[str] = []
    for fc, ec in pmap.items():
        if table[ec].null_count > 0:
            bad_era += int(table[ec].null_count)
            bad_era_cols.append(f"{ec}:null={table[ec].null_count}")
            continue
        xv = table[fc].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        ev = table[ec].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        fin = np.isfinite(xv)
        c_inv = int(np.sum((ev != -1) & (ev != 0) & (ev != 1)))
        c_anf = int(np.sum((ev >= 0) & (~fin)))
        c_if = int(np.sum((ev == -1) & fin))
        if c_inv > 0:
            bad_era += c_inv
            bad_era_cols.append(f"{ec}:{c_inv}")
        if c_anf > 0:
            act_nf += c_anf
            act_nf_cols.append(f"{fc}:{c_anf}")
        if c_if > 0:
            inact_f += c_if
            inact_f_cols.append(f"{fc}:{c_if}")
    return {
        "n_rows": table.num_rows,
        "n_features": len(pmap),
        "total_active_nonfinite": act_nf,
        "total_inactive_finite": inact_f,
        "total_invalid_era_codes": bad_era,
        "active_nonfinite_cols": act_nf_cols,
        "inactive_finite_cols": inact_f_cols,
        "invalid_era_cols": bad_era_cols,
    }


def load_wave2_multimodal_overlay(
    table_or_path: pa.Table | Path | str,
    feature_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load ``(x_f64, era_i8, cols)`` enforcing ``v15_feature_presence_map_json`` & bijection."""
    tbl = table_or_path if isinstance(table_or_path, pa.Table) else pq.read_table(table_or_path)
    meta = tbl.schema.metadata or {}
    if b"v15_feature_presence_map_json" not in meta:
        raise ValueError("Overlay table missing v15_feature_presence_map_json Arrow metadata")
    pmap: dict[str, str] = loads_strict_json(meta[b"v15_feature_presence_map_json"].decode("utf-8"))
    rep = audit_wave2_overlay_bijection(tbl)
    if rep["total_active_nonfinite"] != 0:
        raise ValueError(
            f"Active non-finite cells detected in overlay: {rep['active_nonfinite_cols'][:5]}"
        )
    if rep["total_inactive_finite"] != 0:
        raise ValueError(
            f"Inactive finite cells detected in overlay: {rep['inactive_finite_cols'][:5]}"
        )
    if rep["total_invalid_era_codes"] != 0:
        raise ValueError(f"Invalid era_i8 codes detected in overlay: {rep['invalid_era_cols'][:5]}")
    if feature_cols is None:
        cols = (
            loads_strict_json(meta[b"v15_feature_cols_json"].decode("utf-8"))
            if b"v15_feature_cols_json" in meta
            else list(pmap.keys())
        )
    else:
        cols = list(feature_cols)
        missing = [c for c in cols if c not in pmap]
        if missing:
            raise KeyError(f"Requested unknown overlay feature columns: {missing[:5]}")
    n, d = tbl.num_rows, len(cols)
    x = np.empty((n, d), dtype=np.float64)
    e = np.empty((n, d), dtype=np.int8)
    for j, c in enumerate(cols):
        x[:, j] = tbl[c].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        e[:, j] = tbl[pmap[c]].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
    return x, e, cols


def split_table_mode_a_b(
    table: pa.Table, *, ts_col: str = "avail_ts_ns"
) -> tuple[pa.Table, pa.Table]:
    """Partition table strictly into Mode A (``< 2024-01-01Z``) and Mode B (``>= 2024-01-01Z``)."""
    col = table[ts_col]
    if col.null_count > 0:
        raise ValueError(f"{ts_col} contains {col.null_count} NULL timestamps")
    ts = require_strict_signed_int_1d(col.to_numpy(zero_copy_only=False), ts_col)
    if bool(np.any(_is_missing_ts_sentinel_arr(ts))):
        raise ValueError(f"{ts_col} contains sentinel timestamp in {{INT64_MIN, INT64_MIN+1}}")
    mask_a = ts < SEAL_CUTOFF_TS_NS
    ta = table.take(pa.array(np.where(mask_a)[0], type=pa.int64()))
    tb = table.take(pa.array(np.where(~mask_a)[0], type=pa.int64()))
    if ta.schema.metadata:
        ma = dict(ta.schema.metadata)
        ma[b"v15_data_mode"] = b"MODE_A_PRE2024"
        ta = ta.replace_schema_metadata(ma)
    if tb.schema.metadata:
        mb = dict(tb.schema.metadata)
        mb[b"v15_data_mode"] = b"MODE_B_2024PLUS"
        tb = tb.replace_schema_metadata(mb)
    return ta, tb


def run_wave2_mode_a_anti_noise_gate(
    table_mode_a: pa.Table,
    table_mode_b: pa.Table,
    *,
    table_name: str,
    corr_thresh: float = COLLINEARITY_DROP_THRESH,
    min_obs: int = COLLINEARITY_MIN_OBS,
    existing_names: frozenset[str] = frozenset(),
    ref_mode_a_date_series: Mapping[str, Mapping[str, float]] | None = None,
    ref_mode_a_aligned_vecs: Mapping[str, np.ndarray] | None = None,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Run anti-noise & collinearity gate **strictly on Mode A** (intra-W2 + vs all 330 W1!)."""
    if table_mode_a["avail_ts_ns"].null_count > 0:
        raise ValueError(f"{table_name}: Mode A avail_ts_ns contains NULLs")
    ts_a = require_strict_signed_int_1d(
        table_mode_a["avail_ts_ns"].to_numpy(zero_copy_only=False), "modeA.avail_ts_ns"
    )
    if ts_a.size > 0 and int(np.max(ts_a)) >= SEAL_CUTOFF_TS_NS:
        raise ValueError(f"{table_name}: Mode A input contains avail_ts_ns >= SEAL_CUTOFF_TS_NS")

    meta_a = dict(table_mode_a.schema.metadata or {})
    meta_b = dict(table_mode_b.schema.metadata or {})
    pmap: dict[str, str] = loads_strict_json(
        meta_a[b"v15_feature_presence_map_json"].decode("utf-8")
    )
    cand_cols: list[str] = loads_strict_json(meta_a[b"v15_feature_cols_json"].decode("utf-8"))

    # Align optional date-keyed reference dict onto table_mode_a rows once
    w1_vecs: dict[str, np.ndarray] = {}
    if ref_mode_a_aligned_vecs:
        for rk, rv in ref_mode_a_aligned_vecs.items():
            if rv.shape == (table_mode_a.num_rows,):
                w1_vecs[rk] = rv
    if ref_mode_a_date_series:
        dc = (
            "decision_date"
            if "decision_date" in table_mode_a.schema.names
            else ("session_date" if "session_date" in table_mode_a.schema.names else None)
        )
        if dc is not None:
            d_list = [str(d) for d in table_mode_a[dc].to_pylist()]
            for rk, dmap in ref_mode_a_date_series.items():
                arr_r = np.array([dmap.get(d, math.nan) for d in d_list], dtype=np.float64)
                if int(np.sum(np.isfinite(arr_r))) >= min_obs:
                    w1_vecs[rk] = arr_r

    dropped_reasons: dict[str, str] = {}
    survivors: list[str] = []
    vecs: dict[str, np.ndarray] = {}
    stats_a: dict[str, dict[str, float]] = {}

    for fc in cand_cols:
        if fc in existing_names:
            dropped_reasons[fc] = "collision_with_existing_330"
            continue
        xv = table_mode_a[fc].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        ev = table_mode_a[pmap[fc]].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
        fin = np.isfinite(xv)
        n_fin = int(np.sum(fin))
        if n_fin == 0:
            dropped_reasons[fc] = "all_nan_mode_a"
            continue
        if n_fin < min_obs:
            dropped_reasons[fc] = f"insufficient_obs_mode_a:{n_fin}<{min_obs}"
            continue
        fv = xv[fin]
        sd_s, tot_exp, u0, mu_d0, exp_in = _dyadic_sample_std_fp64(fv)
        # Positive-homogeneous variance test: immune to 1e±200 scaling (W2A-P1-05!)
        if sd_s <= REL_VAR_FLOOR:
            dropped_reasons[fc] = "zero_variance_mode_a"
            continue
        survivors.append(fc)
        vecs[fc] = xv
        mu_val = _safe_ldexp(u0 + mu_d0, exp_in)
        sd_val = _safe_ldexp(sd_s, tot_exp)
        stats_a[fc] = {
            "n_finite": float(n_fin),
            "pct_fresh": float(np.mean(ev == PRESENCE_FRESH)) * 100.0,
            "pct_stale": float(np.mean(ev == PRESENCE_STALE_PIT)) * 100.0,
            "pct_absent": float(np.mean(ev == PRESENCE_ERA_ABSENT)) * 100.0,
            "mean": mu_val if math.isfinite(mu_val) else 0.0,
            "std": sd_val if math.isfinite(sd_val) else 0.0,
        }

    kept: list[str] = []
    high_corr_diag_92 = 0
    for fc in survivors:
        vf = vecs[fc]
        mf = np.isfinite(vf)
        drop_hit: str | None = None
        # 1) Cross-wave check against ALL date-aligned Wave-1 features (W2A-P1-03!)
        for w1_name, w1_v in w1_vecs.items():
            both = mf & np.isfinite(w1_v)
            if int(np.sum(both)) < min_obs:
                continue
            r = _scaled_pearson_abs(vf[both], w1_v[both])
            if r is not None and r > corr_thresh:
                drop_hit = f"collinear_with_wave1:{w1_name}:r={r:.6f}"
                break
        # 2) Intra-table check against already-kept Wave-2 features
        if drop_hit is None:
            for kc in kept:
                vk = vecs[kc]
                both = mf & np.isfinite(vk)
                if int(np.sum(both)) < min_obs:
                    continue
                r = _scaled_pearson_abs(vf[both], vk[both])
                if r is None:
                    continue
                if r > COLLINEARITY_DIAG_THRESH:
                    high_corr_diag_92 += 1
                if r > corr_thresh:
                    drop_hit = f"collinear_with:{kc}:r={r:.6f}"
                    break
        if drop_hit is not None:
            dropped_reasons[fc] = drop_hit
        else:
            kept.append(fc)

    drop_set = set(dropped_reasons.keys())
    drop_all = drop_set | {pmap[c] for c in drop_set if c in pmap}
    keep_a = [c for c in table_mode_a.schema.names if c not in drop_all]
    keep_b = [c for c in table_mode_b.schema.names if c not in drop_all]
    kept_pmap = {c: pmap[c] for c in kept}

    for md, mode_lbl in ((meta_a, "MODE_A_PRE2024"), (meta_b, "MODE_B_2024PLUS")):
        md[b"v15_feature_cols_json"] = dumps_strict_json_str(kept).encode("utf-8")
        md[b"v15_feature_presence_map_json"] = dumps_strict_json_str(kept_pmap).encode("utf-8")
        md[b"v15_data_mode"] = mode_lbl.encode("utf-8")

    out_a = table_mode_a.select(keep_a).replace_schema_metadata(meta_a)
    out_b = table_mode_b.select(keep_b).replace_schema_metadata(meta_b)
    report = {
        "table_name": table_name,
        "fit_split": "MODE_A_PRE2024_ONLY",
        "corr_thresh": corr_thresh,
        "min_obs": min_obs,
        "w1_ref_features_checked": len(w1_vecs),
        "n_candidates": len(cand_cols),
        "n_kept": len(kept),
        "n_dropped": len(dropped_reasons),
        "diag_pairs_gt_092": high_corr_diag_92,
        "kept_features": kept,
        "dropped_reasons": dropped_reasons,
        "mode_a_feature_stats": {c: stats_a[c] for c in kept},
    }
    return out_a, out_b, report


# ---------------------------------------------------------------------------
# 4. Strictly-Causal Reversible Repair Primitives (ZERO t+1 Peek!)
# ---------------------------------------------------------------------------


def _ledger_entry(
    *,
    defect_id: str,
    severity: str,
    target: str,
    market: str,
    symbol: str,
    session_date: str,
    row_idx: int,
    col_idx: int,
    field: str,
    old_f64: float,
    new_f64: float,
    flag_code: str,
    source_proof: str,
) -> dict[str, Any]:
    """Create canonical IEEE-754 binary64 bit-exact repair ledger record."""
    return {
        "defect_id": defect_id,
        "severity": severity,
        "target": target,
        "market": market,
        "symbol": symbol,
        "session_date": session_date,
        "row_idx": int(row_idx),
        "col_idx": int(col_idx),
        "field": field,
        "old_f64": float(old_f64),
        "old_u64_bits": _f64_to_u64_bits(float(old_f64)),
        "new_f64": float(new_f64),
        "new_u64_bits": _f64_to_u64_bits(float(new_f64)),
        "flag_code": flag_code,
        "source_proof": source_proof,
        "reversible": True,
    }


def revert_scalar_series_from_ledger(
    repaired: np.ndarray, ledger_rows: Sequence[Mapping[str, Any]]
) -> np.ndarray:
    """Restore exact IEEE-754 binary64 original values from repair ledger rows."""
    out = np.array(repaired, dtype=np.float64, copy=True)
    for row in ledger_rows:
        out[int(row["row_idx"])] = _u64_bits_to_f64(int(row["old_u64_bits"]))
    return out


def quarantine_isolated_dvol_spikes(
    vol_raw: np.ndarray,
    price_raw: np.ndarray,
    adv_usd: np.ndarray,
    *,
    dvol_threshold_usd: float = 5.0e9,
    trailing_mult: float = 50.0,
    trailing_window: int = 20,
    symbol: str = "FEP",
    col_idx: int = 7585,
    dates: Sequence[str] | None = None,
    vol_adj: np.ndarray | None = None,
    dollar_vol_raw: np.ndarray | None = None,
    defect_id: str = "P0-2",
    flag_code: str = "FLAG_BAD_VOLUME_QUARANTINED",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Strictly causal dollar-volume spike quarantine (ZERO ``t+1`` peek! — fixes P2-9).

    Flags bar ``t`` when ``dvol[t] > dvol_threshold_usd`` AND either:
      (a) zero active bars exist in trailing ``[t - trailing_window, t - 1]`` (cold/isolated print),
      (b) ``dvol[t] > trailing_mult * median(active dvol in [t - trailing_window, t - 1])``.
    """
    v = np.array(vol_raw, dtype=np.float64, copy=True)
    p = np.asarray(price_raw, dtype=np.float64)
    a = np.array(adv_usd, dtype=np.float64, copy=True)
    n = v.size
    mask = np.zeros(n, dtype=np.bool_)
    ledger: list[dict[str, Any]] = []
    hist_clean_dvol = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        if not (math.isfinite(v[t]) and math.isfinite(p[t]) and v[t] > 0.0 and p[t] > 0.0):
            continue
        dvol = v[t] * p[t]
        prev_seg = hist_clean_dvol[max(0, t - trailing_window) : t]
        prev_fin = prev_seg[np.isfinite(prev_seg) & (prev_seg > 0.0)]
        is_bad = False
        if dvol > dvol_threshold_usd:
            if prev_fin.size == 0:
                is_bad = True
            elif dvol > trailing_mult * float(np.median(prev_fin)):
                is_bad = True
        if is_bad:
            mask[t] = True
            d_str = dates[t] if dates is not None else str(t)
            proof = f"causal_dvol={dvol:.2f}_usd_prev_n={prev_fin.size}"
            pairs = [("vol_raw", float(v[t])), ("adv_usd", float(a[t]))]
            if vol_adj is not None:
                pairs.append(("vol_adj", float(vol_adj[t])))
            if dollar_vol_raw is not None:
                pairs.append(("dollar_vol_raw", float(dollar_vol_raw[t])))
            for fname, old_val in pairs:
                ledger.append(
                    _ledger_entry(
                        defect_id=defect_id,
                        severity="P0",
                        target="panels/US",
                        market="US",
                        symbol=symbol,
                        session_date=d_str,
                        row_idx=t,
                        col_idx=col_idx,
                        field=fname,
                        old_f64=old_val,
                        new_f64=math.nan,
                        flag_code=flag_code,
                        source_proof=proof,
                    )
                )
            v[t] = math.nan
            a[t] = math.nan
        else:
            hist_clean_dvol[t] = dvol
    return v, a, mask, ledger


def repair_brk_a_roundlot_volume(
    vol_raw: np.ndarray,
    session_epochs: np.ndarray,
    *,
    cutoff_epoch_inclusive: int,
    scale_divisor: float = 100.0,
    col_idx: int = 5507,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Divide Quandl WIKI round-lot ``BRK-A`` share volume by 100 through ``2013-07-26``."""
    ep = require_strict_signed_int_1d(session_epochs, "session_epochs")
    cut = require_strict_int(cutoff_epoch_inclusive, "cutoff_epoch_inclusive")
    v = np.array(vol_raw, dtype=np.float64, copy=True)
    if v.size != ep.size:
        raise ValueError(f"vol_raw length {v.size} != session_epochs {ep.size}")
    ledger: list[dict[str, Any]] = []
    for t in range(v.size):
        if int(ep[t]) <= cut and math.isfinite(v[t]) and v[t] > 0.0:
            old_v = float(v[t])
            new_v = old_v / float(scale_divisor)
            v[t] = new_v
            ledger.append(
                _ledger_entry(
                    defect_id="P0-3a",
                    severity="P0",
                    target="panels/US",
                    market="US",
                    symbol="BRK-A",
                    session_date=epoch_day_to_iso(int(ep[t])),
                    row_idx=t,
                    col_idx=col_idx,
                    field="vol_raw",
                    old_f64=old_v,
                    new_f64=new_v,
                    flag_code="FLAG_WIKI_ROUNDLOT_DIV100",
                    source_proof="verified_100x_vs_stooq_and_dolt_pre_2013_07_29",
                )
            )
    return v, ledger


def reconcile_seam_open_split_ratio(
    close_prev: np.ndarray,
    open_curr: np.ndarray,
    *,
    ratio_hi: float = 2.0,
    ratio_lo: float = 0.5,
) -> tuple[np.ndarray, list[int]]:
    """Causally reconcile day-``t`` ``open_curr / close_prev`` split jumps (zero lookahead)."""
    cp = np.array(close_prev, dtype=np.float64, copy=True)
    oc = np.asarray(open_curr, dtype=np.float64)
    if cp.shape != oc.shape:
        raise ValueError(f"Shape mismatch: {cp.shape} vs {oc.shape}")
    adjusted: list[int] = []
    for i in range(cp.size):
        if math.isfinite(cp[i]) and math.isfinite(oc[i]) and cp[i] > 0.0 and oc[i] > 0.0:
            ratio = oc[i] / cp[i]
            if ratio >= ratio_hi or ratio <= ratio_lo:
                cp[i] = oc[i]
                adjusted.append(int(i))
    return cp, adjusted


def convert_cn_adv_cny_to_usd_fp64(adv_cny: np.ndarray, dexchus_pit: np.ndarray) -> np.ndarray:
    """Convert CN ``adv_usd.npy`` (CNY) to true USD in FP64 via lagged PIT ``DEXCHUS``."""
    cny = np.asarray(adv_cny, dtype=np.float64)
    fx = np.asarray(dexchus_pit, dtype=np.float64)
    if cny.ndim == 2:
        if fx.ndim != 1 or fx.size != cny.shape[0]:
            raise ValueError(f"FX length {fx.shape} incompatible with 2D panel {cny.shape}")
        fx_b = fx[:, None]
    elif cny.ndim == 1:
        if fx.shape != cny.shape:
            raise ValueError(f"FX shape {fx.shape} != 1D array {cny.shape}")
        fx_b = fx
    else:
        raise ValueError(f"Expected 1D or 2D adv_cny, got {cny.ndim}D")
    ok = np.isfinite(cny) & np.isfinite(fx_b) & (fx_b > 0.0)
    out = np.where(ok, cny / np.where(ok, fx_b, 1.0), np.nan)
    return np.where(np.isfinite(out), out, np.nan).astype(np.float64)


def cn_board_limit_band(ticker: str, session_date: str) -> float:
    """Return legal CN A-share daily price-limit threshold minus 20 bps rounding cushion (P2-10)."""
    code = str(ticker).split(".")[0]
    if code.startswith(("688", "689")):
        return 0.198  # STAR Market: ±20%
    if code.startswith(("300", "301")) and session_date >= "2020-08-24":
        return 0.198  # ChiNext post-reform (2020-08-24): ±20%
    if code.startswith(("8", "4")):
        return 0.298  # Beijing Stock Exchange: ±30%
    return 0.098  # Main / SME board: ±10%


# ---------------------------------------------------------------------------
# 5. Polite Verified HTTP 200 Live Public Feed Harvester (Manual Redirects)
# ---------------------------------------------------------------------------

BINANCE_CORE_20_SYMBOLS: tuple[str, ...] = (
    "ADAUSDT",
    "APTUSDT",
    "ATOMUSDT",
    "AVAXUSDT",
    "BCHUSDT",
    "BNBUSDT",
    "BTCUSDT",
    "DOGEUSDT",
    "DOTUSDT",
    "ETCUSDT",
    "ETHUSDT",
    "FILUSDT",
    "LINKUSDT",
    "LTCUSDT",
    "NEARUSDT",
    "SOLUSDT",
    "TRXUSDT",
    "UNIUSDT",
    "XLMUSDT",
    "XRPUSDT",
)

CBOE_VOL_INDICES: tuple[str, ...] = (
    "BXM",
    "CLL",
    "COR1M",
    "COR1Y",
    "COR3M",
    "COR9M",
    "DSPX",
    "EVZ",
    "GVZ",
    "LOVOL",
    "OVX",
    "PUT",
    "RVX",
    "SKEW",
    "VIX",
    "VIX1D",
    "VIX1Y",
    "VIX3M",
    "VIX6M",
    "VIX9D",
    "VVIX",
    "VXD",
    "VXEEM",
    "VXEFA",
    "VXFXI",
    "VXN",
    "VXSLV",
    "VXTLT",
)

KEN_FRENCH_DATASETS: tuple[str, ...] = (
    "10_Industry_Portfolios_daily",
    "25_Portfolios_5x5_daily",
    "49_Industry_Portfolios_daily",
    "Asia_Pacific_ex_Japan_5_Factors_daily",
    "Developed_5_Factors_daily",
    "Developed_MOM_Factor_daily",
    "Developed_ex_US_5_Factors_daily",
    "Emerging_5_Factors",
    "Emerging_MOM_Factor",
    "Europe_5_Factors_daily",
    "F-F_LT_Reversal_Factor_daily",
    "F-F_Momentum_Factor_daily",
    "F-F_Research_Data_5_Factors_2x3_daily",
    "F-F_Research_Data_Factors_daily",
    "F-F_ST_Reversal_Factor_daily",
    "Japan_5_Factors_daily",
    "North_America_5_Factors_daily",
    "Portfolios_Formed_on_BETA",
    "Portfolios_Formed_on_INV",
    "Portfolios_Formed_on_OP",
    "Portfolios_Formed_on_VAR",
)

_NON_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 410, 429, 451})
_REDIRECT_HTTP_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})


def build_harvest_catalog() -> list[dict[str, str]]:
    """Build deterministic catalog of official public HTTPS feeds (incl. TGA page 2)."""
    cat: list[dict[str, str]] = [
        {
            "id": "altme_crypto_fng",
            "category": "crypto_sentiment",
            "rel_file": "crypto/altme_fng.json",
            "pit_rule": "date + 1d UTC",
            "url": "https://api.alternative.me/fng/?limit=0&format=json",
        },
        {
            "id": "aqr_bab_daily",
            "category": "academic_factors",
            "rel_file": "aqr/Betting-Against-Beta-Equity-Factors-Daily.xlsx",
            "pit_rule": "obs_date + 95 cal days 12:00Z (AQR monthly full-month batch, ~87-91d lag)",
            "url": "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Betting-Against-Beta-Equity-Factors-Daily.xlsx",
        },
        {
            "id": "aqr_qmj_daily",
            "category": "academic_factors",
            "rel_file": "aqr/Quality-Minus-Junk-Factors-Daily.xlsx",
            "pit_rule": "obs_date + 95 cal days 12:00Z (AQR monthly full-month batch, ~87-91d lag)",
            "url": "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/Quality-Minus-Junk-Factors-Daily.xlsx",
        },
        {
            "id": "bbd_daily_us_epu",
            "category": "policy_text",
            "rel_file": "macro/All_Daily_Policy_Data.csv",
            "pit_rule": "obs_date + 1 bday 12:00Z",
            "url": "https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv",
        },
        {
            "id": "bis_ws_tc",
            "category": "macro_credit",
            "rel_file": "macro/WS_TC_csv_col.zip",
            "pit_rule": "quarter_end + 180d (empirical BIS WS_TC 163d server lag)",
            "url": "https://data.bis.org/static/bulk/WS_TC_csv_col.zip",
        },
        {
            "id": "blockchain_hash_rate",
            "category": "crypto_onchain",
            "rel_file": "crypto/btc_hash_rate.json",
            "pit_rule": "date + 1d UTC (4d native cadence: 8/15/63 steps = 32d/60d/252d)",
            "url": "https://api.blockchain.info/charts/hash-rate?timespan=all&sampled=true&format=json",
        },
        {
            "id": "blockchain_miners_rev",
            "category": "crypto_onchain",
            "rel_file": "crypto/btc_miners_revenue.json",
            "pit_rule": "date + 1d UTC (4d native cadence: 8/63 steps = 32d/252d)",
            "url": "https://api.blockchain.info/charts/miners-revenue?timespan=all&sampled=true&format=json",
        },
        {
            "id": "blockchain_n_tx",
            "category": "crypto_onchain",
            "rel_file": "crypto/btc_n_transactions.json",
            "pit_rule": "date + 1d UTC (4d native cadence: 8/63 steps = 32d/252d)",
            "url": "https://api.blockchain.info/charts/n-transactions?timespan=all&sampled=true&format=json",
        },
        {
            "id": "datahub_gold_monthly",
            "category": "macro_commodities",
            "rel_file": "macro/datahub_gold_monthly.csv",
            "pit_rule": "month_end + 10d",
            "url": "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv",
        },
        {
            "id": "defillama_stablecoins",
            "category": "crypto_defi",
            "rel_file": "crypto/defillama_stablecoins.json",
            "pit_rule": "date + 1d UTC",
            "url": "https://stablecoins.llama.fi/stablecoincharts/all",
        },
        {
            "id": "defillama_tvl",
            "category": "crypto_defi",
            "rel_file": "crypto/defillama_tvl.json",
            "pit_rule": "date + 1d UTC",
            "url": "https://api.llama.fi/v2/historicalChainTvl",
        },
        {
            "id": "deribit_dvol_btc",
            "category": "crypto_vol",
            "rel_file": "crypto/deribit_dvol_btc.json",
            "pit_rule": "bar_end_ts_ns + 60s",
            "url": "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&start_timestamp=1709683200000&end_timestamp=1800000000000&resolution=1D",
        },
        {
            "id": "deribit_dvol_btc_hist",
            "category": "crypto_vol",
            "rel_file": "crypto/deribit_dvol_btc_hist.json",
            "pit_rule": "bar_end_ts_ns + 60s",
            "url": "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=BTC&start_timestamp=1609459200000&end_timestamp=1710547200000&resolution=1D",
        },
        {
            "id": "deribit_dvol_eth",
            "category": "crypto_vol",
            "rel_file": "crypto/deribit_dvol_eth.json",
            "pit_rule": "bar_end_ts_ns + 60s",
            "url": "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=ETH&start_timestamp=1709683200000&end_timestamp=1800000000000&resolution=1D",
        },
        {
            "id": "deribit_dvol_eth_hist",
            "category": "crypto_vol",
            "rel_file": "crypto/deribit_dvol_eth_hist.json",
            "pit_rule": "bar_end_ts_ns + 60s",
            "url": "https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=ETH&start_timestamp=1609459200000&end_timestamp=1710547200000&resolution=1D",
        },
        {
            "id": "ecb_estr",
            "category": "macro_global",
            "rel_file": "macro/ecb_estr.csv",
            "pit_rule": "obs_date + 1 bday 12:00Z",
            "url": "https://data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT?startPeriod=2019-10-01&format=csvdata",
        },
        {
            "id": "ecb_exr_fx",
            "category": "macro_global",
            "rel_file": "macro/ecb_exr_fx.csv",
            "pit_rule": "obs_date + 1 bday 12:00Z",
            "url": "https://data-api.ecb.europa.eu/service/data/EXR/D.USD+CNY+JPY+GBP+CHF.EUR.SP00.A?startPeriod=2018-01-01&format=csvdata",
        },
        {
            "id": "fed_feds200628_nominal_nss",
            "category": "macro_curves",
            "rel_file": "macro/feds200628.csv",
            "pit_rule": "obs_date + 7 bdays 12:00Z (weekly research batch)",
            "url": "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
        },
        {
            "id": "fed_feds200805_tips_nss",
            "category": "macro_curves",
            "rel_file": "macro/feds200805.csv",
            "pit_rule": "obs_date + 7 bdays 12:00Z (weekly research batch)",
            "url": "https://www.federalreserve.gov/data/yield-curve-tables/feds200805.csv",
        },
        {
            "id": "fed_h15_recent",
            "category": "macro_curves",
            "rel_file": "macro/fed_h15_recent.csv",
            "pit_rule": "obs_date + 2 bdays 12:00Z (H.15 publishes T+1 16:15 ET)",
            "url": "https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series=bf17364827e38702b42a58cf8eaa3f78&lastobs=800&from=&to=&filetype=csv&label=include&layout=seriescolumn",
        },
        {
            "id": "fred_cooldown_probe_DGS30",
            "category": "macro_probe",
            "rel_file": "macro/fred_DGS30_probe.csv",
            "pit_rule": "obs_date + 2 bdays 12:00Z",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS30&cosd=2023-12-01",
        },
        {
            "id": "gpr_daily_recent",
            "category": "policy_text",
            "rel_file": "macro/data_gpr_daily_recent.xls",
            "pit_rule": "obs_date + 4 bdays 12:00Z",
            "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
        },
        {
            "id": "gpr_monthly_export",
            "category": "policy_text",
            "rel_file": "macro/data_gpr_export.xls",
            "pit_rule": "month_end + 10d",
            "url": "https://www.matteoiacoviello.com/gpr_files/data_gpr_export.xls",
        },
        {
            "id": "hf_sp500_daily_2024",
            "category": "us_modeB_only",
            "rel_file": "us_modeB/sp500-daily-2024.csv",
            "pit_rule": (
                "session_close_utc (MODE_B_ONLY; survivorship_caveat=SP500_CONSTITUENTS_MIT_HF)"
            ),
            "url": "https://huggingface.co/datasets/mospira/sp500-daily-candles-2024/resolve/main/sp500-daily-2024.csv",
        },
        {
            "id": "hf_sp500_daily_2025",
            "category": "us_modeB_only",
            "rel_file": "us_modeB/sp500-daily-tickers-2025.csv",
            "pit_rule": (
                "session_close_utc (MODE_B_ONLY; survivorship_caveat=SP500_CONSTITUENTS_MIT_HF)"
            ),
            "url": "https://huggingface.co/datasets/mospira/sp500-daily-candles-2025/resolve/main/sp500-daily-tickers-2025.csv",
        },
        {
            "id": "nyfed_acm_term_premia",
            "category": "macro_curves",
            "rel_file": "macro/ACMTermPremium.xls",
            "pit_rule": "obs_date + 2 bdays 12:00Z",
            "url": "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls",
        },
        {
            "id": "nyfed_effr",
            "category": "macro_liquidity",
            "rel_file": "macro/nyfed_effr.json",
            "pit_rule": "obs_date + 1 bday 13:00Z (08:00 ET EST)",
            "url": "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json?startDate=2020-01-01",
        },
        {
            "id": "nyfed_gscpi",
            "category": "macro_supply",
            "rel_file": "macro/gscpi_data.xlsx",
            "pit_rule": "month_end + 10 bdays",
            "url": "https://www.newyorkfed.org/medialibrary/research/interactives/gscpi/downloads/gscpi_data.xlsx",
        },
        {
            "id": "nyfed_obfr",
            "category": "macro_liquidity",
            "rel_file": "macro/nyfed_obfr.json",
            "pit_rule": "obs_date + 1 bday 13:00Z (08:00 ET EST)",
            "url": "https://markets.newyorkfed.org/api/rates/unsecured/obfr/search.json?startDate=2020-01-01",
        },
        {
            "id": "nyfed_rrp",
            "category": "macro_liquidity",
            "rel_file": "macro/nyfed_rrp.json",
            "pit_rule": "obs_date + 1 bday 12:00Z",
            "url": "https://markets.newyorkfed.org/api/rp/reverserepo/all/results/last/500.json",
        },
        {
            "id": "nyfed_sofr",
            "category": "macro_liquidity",
            "rel_file": "macro/nyfed_sofr.json",
            "pit_rule": "obs_date + 1 bday 13:00Z (08:00 ET EST)",
            "url": "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json?startDate=2020-01-01",
        },
        {
            "id": "nyfed_soma",
            "category": "macro_liquidity",
            "rel_file": "macro/nyfed_soma.json",
            "pit_rule": "obs_date + 2 bdays 12:00Z",
            "url": "https://markets.newyorkfed.org/api/soma/summary.json",
        },
        {
            "id": "ofr_fsi",
            "category": "macro_stress",
            "rel_file": "macro/ofr_fsi.csv",
            "pit_rule": "obs_date + 3 bdays 12:00Z",
            "url": "https://www.financialresearch.gov/financial-stress-index/data/fsi.csv",
        },
        {
            "id": "shiller_ie_data",
            "category": "macro_valuation",
            "rel_file": "macro/ie_data.xls",
            "pit_rule": "month_end + 120d",
            "url": "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
        },
        {
            "id": "treasury_debt_to_penny",
            "category": "macro_liquidity",
            "rel_file": "macro/treasury_debt.json",
            "pit_rule": "record_date + 2 bdays 12:00Z",
            "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/debt_to_penny?filter=record_date:gte:2010-01-01&page[size]=5000",
        },
        {
            "id": "treasury_tga_dts",
            "category": "macro_liquidity",
            "rel_file": "macro/treasury_tga.json",
            "pit_rule": "record_date + 2 bdays 12:00Z",
            "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance?filter=record_date:gte:2018-01-01&page[size]=5000",
        },
        {
            "id": "treasury_tga_dts_p2",
            "category": "macro_liquidity",
            "rel_file": "macro/treasury_tga_p2.json",
            "pit_rule": "record_date + 2 bdays 12:00Z",
            "url": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/operating_cash_balance?filter=record_date:gte:2018-01-01&page[number]=2&page[size]=5000",
        },
        {
            "id": "wb_cmo_pink_sheet",
            "category": "macro_commodities",
            "rel_file": "macro/CMO-Historical-Data-Monthly.xlsx",
            "pit_rule": "month_end + 10d",
            "url": "https://thedocs.worldbank.org/en/doc/5d903e848db1d1b83e0ec8f744e55570-0350012021/related/CMO-Historical-Data-Monthly.xlsx",
        },
    ]

    for sym in CBOE_VOL_INDICES:
        cat.append(
            {
                "id": f"cboe_{sym}",
                "category": "vol_surface",
                "rel_file": f"cboe/{sym}_History.csv",
                "pit_rule": "obs_date + 1 bday 12:00Z",
                "url": f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym}_History.csv",
            }
        )

    for yr in (2024, 2025, 2026):
        cat.append(
            {
                "id": f"cftc_disagg_{yr}",
                "category": "positioning",
                "rel_file": f"cftc/fut_disagg_txt_{yr}.zip",
                "pit_rule": "Friday 20:30Z -> next bday 12:00Z",
                "url": f"https://www.cftc.gov/files/dea/history/fut_disagg_txt_{yr}.zip",
            }
        )
        cat.append(
            {
                "id": f"cftc_tff_{yr}",
                "category": "positioning",
                "rel_file": f"cftc/fut_fin_txt_{yr}.zip",
                "pit_rule": "Friday 20:30Z -> next bday 12:00Z",
                "url": f"https://www.cftc.gov/files/dea/history/fut_fin_txt_{yr}.zip",
            }
        )
        cat.append(
            {
                "id": f"treasury_par_curve_{yr}",
                "category": "macro_curves",
                "rel_file": f"macro/treasury_par_{yr}.csv",
                "pit_rule": "obs_date + 2 bdays 12:00Z (diagnostic concordance only)",
                "url": f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{yr}/all?type=daily_treasury_yield_curve&field_tdr_date_value={yr}&page&_format=csv",
            }
        )
        cat.append(
            {
                "id": f"treasury_real_curve_{yr}",
                "category": "macro_curves",
                "rel_file": f"macro/treasury_real_{yr}.csv",
                "pit_rule": "obs_date + 2 bdays 12:00Z (diagnostic concordance only)",
                "url": f"https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{yr}/all?type=daily_treasury_real_yield_curve&field_tdr_date_value={yr}&page&_format=csv",
            }
        )

    for ds in KEN_FRENCH_DATASETS:
        cat.append(
            {
                "id": f"kf_{ds}",
                "category": "academic_factors",
                "rel_file": f"ken_french/{ds}_CSV.zip",
                "pit_rule": (
                    "daily: obs_date + 75 cal days 12:00Z; "
                    "monthly: month_end + 75 cal days 12:00Z (periodic academic batch)"
                ),
                "url": f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{ds}_CSV.zip",
            }
        )

    for sym in BINANCE_CORE_20_SYMBOLS:
        cat.append(
            {
                "id": f"binance_spot_1d_{sym}_p1",
                "category": "crypto_ohlcv_modeB",
                "rel_file": f"crypto/binance_spot_{sym}_p1.json",
                "pit_rule": "bar_end_ts_ns (MODE_B_ONLY)",
                "url": f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=1d&startTime=1704067200000&limit=1000",
            }
        )
        cat.append(
            {
                "id": f"binance_spot_1d_{sym}_p2",
                "category": "crypto_ohlcv_modeB",
                "rel_file": f"crypto/binance_spot_{sym}_p2.json",
                "pit_rule": "bar_end_ts_ns (MODE_B_ONLY)",
                "url": f"https://api.binance.com/api/v3/klines?symbol={sym}&interval=1d&startTime=1790467200000&limit=200",
            }
        )

    bv_months = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 11)]
    for sym in ("BTCUSDT", "ETHUSDT"):
        for ym in bv_months:
            cat.append(
                {
                    "id": f"bvision_um_fr_{sym}_{ym}",
                    "category": "crypto_funding_modeB",
                    "rel_file": f"crypto/bvision/{sym}-fundingRate-{ym}.zip",
                    "pit_rule": "funding_ts_ns + 60s",
                    "url": f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip",
                }
            )

    cat.sort(key=lambda r: r["id"])
    return cat


def _looks_like_html_gate(path: Path) -> bool:
    """Inspect ONLY the first 512 bytes for HTML/anti-bot/CAPTCHA challenge pages."""
    try:
        with path.open("rb") as fh:
            head = fh.read(512).lstrip().lower()
    except OSError:
        return True
    if not head:
        return True
    return head.startswith((b"<!doctype html", b"<html", b"<?xml")) and (
        b"captcha" in head
        or b"cloudflare" in head
        or b"access denied" in head
        or b"<html" in head
        or b"<!doctype html" in head
    )


def _fetch_single_url_polite(
    curl_bin: str,
    url: str,
    dst: Path,
    *,
    allowed_root: Path,
    last_host_ts: dict[str, float],
    min_host_delay_s: float = DEFAULT_MIN_HOST_DELAY_S,
    timeout_s: int = DEFAULT_HTTP_TIMEOUT_S,
    max_filesize_bytes: int = DEFAULT_HTTP_MAX_FILESIZE,
) -> dict[str, Any]:
    """Fetch HTTPS URL via manual hop-by-hop redirect validation (NO ``-L``, zero bypasses)."""
    safe_dst = require_safe_path(dst, allowed_root)
    safe_dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = require_safe_path(
        safe_dst.parent / f".{safe_dst.name}.{os.getpid()}.w2part", allowed_root
    )

    def _sleep_for_host(host: str) -> None:
        prev = last_host_ts.get(host)
        if prev is not None:
            gap = time.monotonic() - prev
            if gap < min_host_delay_s:
                time.sleep(min_host_delay_s - gap)
        last_host_ts[host] = time.monotonic()

    try:
        for attempt in range(2):
            curr_url = url
            is_redirect_hop = False
            transient_retry = False
            for _hop in range(MAX_REDIRECT_HOPS + 1):
                try:
                    host = validate_harvest_url(curr_url, allow_redirect_hosts=is_redirect_hop)
                except ValueError as exc:
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": 0,
                        "reason": f"redirect_host_blocked:{exc}",
                    }
                _sleep_for_host(host)
                argv = build_hardened_curl_argv(
                    curl_bin,
                    curr_url,
                    tmp,
                    timeout_s=timeout_s,
                    max_filesize_bytes=max_filesize_bytes,
                    allow_redirect_hosts=is_redirect_hop,
                )
                try:
                    proc = subprocess.run(
                        argv,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s + 5,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    tmp.unlink(missing_ok=True)
                    if attempt == 0:
                        transient_retry = True
                        break
                    return {"status": "SKIPPED_UPSTREAM", "http_code": 0, "reason": "timeout"}
                except OSError as exc:
                    tmp.unlink(missing_ok=True)
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": 0,
                        "reason": f"os_error:{exc}",
                    }

                parts = proc.stdout.strip().split("\t")
                http_code = int(parts[0]) if parts and parts[0].isdigit() else 0
                redir_raw = parts[2].strip() if len(parts) >= 3 else ""

                if http_code in _NON_RETRYABLE_HTTP_CODES:
                    tmp.unlink(missing_ok=True)
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": http_code,
                        "reason": f"http_{http_code}_non_retryable",
                    }
                if http_code in _REDIRECT_HTTP_CODES and redir_raw:
                    tmp.unlink(missing_ok=True)
                    curr_url = urllib.parse.urljoin(curr_url, redir_raw)
                    is_redirect_hop = True
                    continue
                if proc.returncode != 0:
                    tmp.unlink(missing_ok=True)
                    if attempt == 0 and proc.returncode in (7, 18, 28, 35, 52, 55, 56):
                        transient_retry = True
                        break
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": http_code,
                        "reason": f"curl_rc_{proc.returncode}",
                    }
                if http_code >= 500:
                    tmp.unlink(missing_ok=True)
                    if attempt == 0:
                        transient_retry = True
                        break
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": http_code,
                        "reason": f"http_{http_code}",
                    }
                if http_code != 200 or not tmp.exists() or tmp.stat().st_size == 0:
                    tmp.unlink(missing_ok=True)
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": http_code,
                        "reason": "empty_or_non_200",
                    }
                if _looks_like_html_gate(tmp):
                    tmp.unlink(missing_ok=True)
                    return {
                        "status": "SKIPPED_UPSTREAM",
                        "http_code": http_code,
                        "reason": "html_gate_detected",
                    }
                _fsync_file(tmp)
                os.replace(tmp, safe_dst)
                _fsync_dir(safe_dst.parent)
                return {
                    "status": "HTTP_200",
                    "http_code": 200,
                    "size_bytes": safe_dst.stat().st_size,
                    "sha256": sha256_file(safe_dst),
                }
            if transient_retry:
                time.sleep(min_host_delay_s)
                continue
            return {
                "status": "SKIPPED_UPSTREAM",
                "http_code": 0,
                "reason": "too_many_redirects",
            }
        return {"status": "SKIPPED_UPSTREAM", "http_code": 0, "reason": "exhausted"}
    finally:
        tmp.unlink(missing_ok=True)


def harvest_live_feeds(
    raw_dir: Path,
    *,
    allowed_root: Path,
    existing_raw_dir: Path | None = None,
    skip_network: bool = False,
    min_host_delay_s: float = DEFAULT_MIN_HOST_DELAY_S,
) -> dict[str, Any]:
    """Seed cached verified HTTP-200 files and politely harvest any missing catalog feeds."""
    if not math.isfinite(min_host_delay_s) or min_host_delay_s < 1.0:
        raise ValueError(f"min_host_delay_s must be finite >= 1.0, got {min_host_delay_s!r}")
    curl_bin = shutil.which("curl") or "/usr/bin/curl"
    started = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    catalog = build_harvest_catalog()
    receipts: list[dict[str, Any]] = []
    last_host_ts: dict[str, float] = {}
    n_cached = 0
    n_fresh = 0
    n_skipped = 0
    total_bytes = 0

    for item in catalog:
        url = item["url"]
        host = validate_harvest_url(url, allow_redirect_hosts=False)
        dst = require_safe_path(raw_dir / item["rel_file"], allowed_root)
        now_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

        # 1) Reuse already-populated staging target or verified prior raw_harvest cache
        cached_src: Path | None = None
        if dst.exists() and not dst.is_symlink() and dst.stat().st_size > 0:
            if not _looks_like_html_gate(dst):
                cached_src = dst
        elif existing_raw_dir is not None:
            cand = existing_raw_dir / item["rel_file"]
            if cand.exists() and not cand.is_symlink() and cand.stat().st_size > 0:
                if not _looks_like_html_gate(cand):
                    cached_src = cand

        if cached_src is not None:
            if cached_src != dst:
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = require_safe_path(
                    dst.parent / f".{dst.name}.{os.getpid()}.w2part", allowed_root
                )
                try:
                    shutil.copyfile(cached_src, tmp)
                    _fsync_file(tmp)
                    os.replace(tmp, dst)
                    _fsync_dir(dst.parent)
                finally:
                    tmp.unlink(missing_ok=True)
            sz = int(dst.stat().st_size)
            h = sha256_file(dst)
            n_cached += 1
            total_bytes += sz
            receipts.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "host": host,
                    "url": url,
                    "rel_file": item["rel_file"],
                    "status": "CACHED_HTTP_200",
                    "http_code": 200,
                    "size_bytes": sz,
                    "sha256": h,
                    "pit_rule": item["pit_rule"],
                    "retrieved_utc": now_utc,
                }
            )
            continue

        if skip_network:
            n_skipped += 1
            receipts.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "host": host,
                    "url": url,
                    "rel_file": item["rel_file"],
                    "status": "SKIPPED_UPSTREAM",
                    "http_code": 0,
                    "size_bytes": 0,
                    "sha256": "",
                    "reason": "skip_network_enabled",
                    "pit_rule": item["pit_rule"],
                    "retrieved_utc": now_utc,
                }
            )
            continue

        res = _fetch_single_url_polite(
            curl_bin,
            url,
            dst,
            allowed_root=allowed_root,
            last_host_ts=last_host_ts,
            min_host_delay_s=min_host_delay_s,
        )
        if res["status"] == "HTTP_200":
            n_fresh += 1
            sz = int(res["size_bytes"])
            total_bytes += sz
            receipts.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "host": host,
                    "url": url,
                    "rel_file": item["rel_file"],
                    "status": "HTTP_200",
                    "http_code": 200,
                    "size_bytes": sz,
                    "sha256": str(res["sha256"]),
                    "pit_rule": item["pit_rule"],
                    "retrieved_utc": now_utc,
                }
            )
        else:
            n_skipped += 1
            receipts.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "host": host,
                    "url": url,
                    "rel_file": item["rel_file"],
                    "status": "SKIPPED_UPSTREAM",
                    "http_code": int(res.get("http_code", 0)),
                    "size_bytes": 0,
                    "sha256": "",
                    "reason": str(res.get("reason", "upstream_unavailable")),
                    "pit_rule": item["pit_rule"],
                    "retrieved_utc": now_utc,
                }
            )

    finished = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    audit = {
        "schema_version": WAVE2_SCHEMA_VERSION,
        "started_utc": started,
        "finished_utc": finished,
        "skip_network": bool(skip_network),
        "min_host_delay_s": float(min_host_delay_s),
        "n_catalog": len(catalog),
        "n_http200_total": n_cached + n_fresh,
        "n_cached": n_cached,
        "n_fresh_downloaded": n_fresh,
        "n_skipped_upstream": n_skipped,
        "total_raw_bytes": total_bytes,
        "total_raw_mib": round(total_bytes / (1024.0 * 1024.0), 3),
        "receipts": receipts,
    }
    atomic_write_bytes(
        raw_dir / "wave2_harvest_audit.json",
        dumps_strict_json_bytes(audit, indent=2),
        allowed_root=allowed_root,
    )
    return audit


# ---------------------------------------------------------------------------
# 6. Hardened Parsers (Bounded Dates, Zip-Bomb Caps, Strict JSON, XL Fallback)
# ---------------------------------------------------------------------------


def _clean_json_num(val: Any) -> float:
    """Parse scalar JSON/CSV numeric value, rejecting literal 'null'/'none'/'nan'/'inf'."""
    if val is None or isinstance(val, bool):
        return math.nan
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        return fv if math.isfinite(fv) else math.nan
    s = str(val).strip()
    if not s or len(s) > 64 or s.lower() in {"null", "none", "nan", "nd", "n/a", ".", "..", "-"}:
        return math.nan
    try:
        fv = float(s.replace(",", ""))
    except ValueError:
        return math.nan
    return fv if math.isfinite(fv) else math.nan


def _flex_parse_date(raw: Any) -> dt.date | None:
    """Safely parse common official date encodings with strict length & bounds checks."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, dt.datetime):
        d = raw.date()
        return d if 1800 <= d.year <= 2100 else None
    if isinstance(raw, dt.date):
        return raw if 1800 <= raw.year <= 2100 else None
    if isinstance(raw, pd.Timestamp):
        if pd.isna(raw):
            return None
        d = raw.date()
        return d if 1800 <= d.year <= 2100 else None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        fv = float(raw)
        if not math.isfinite(fv):
            return None
        iv = int(round(fv))
        if abs(fv - iv) < 1e-6 and 18000101 <= iv <= 21001231:
            txt = str(iv)
        elif abs(fv - iv) < 1e-6 and 180001 <= iv <= 210012:
            txt = str(iv)
        else:
            return None
    else:
        txt = str(raw).strip()
    if not txt or len(txt) > MAX_DATE_STR_LEN:
        return None
    if "T" in txt and len(txt) >= 10:
        txt = txt[:10]
    elif " " in txt and len(txt) >= 10 and txt[4:5] == "-":
        txt = txt[:10]
    if _STRICT_ISO_DATE_RE.fullmatch(txt) is not None:
        try:
            return dt.date(int(txt[:4]), int(txt[5:7]), int(txt[8:10]))
        except ValueError:
            return None
    if len(txt) == 8 and txt.isdigit():
        try:
            y, m, day = int(txt[:4]), int(txt[4:6]), int(txt[6:8])
            return dt.date(y, m, day) if 1800 <= y <= 2100 else None
        except ValueError:
            return None
    if len(txt) == 6 and txt.isdigit():
        y, m = int(txt[:4]), int(txt[4:6])
        if 1800 <= y <= 2100 and 1 <= m <= 12:
            return month_end_date(y, m)
        return None
    if len(txt) == 7 and txt[4] in ("-", "M", "/"):
        if txt[:4].isdigit() and txt[5:7].isdigit():
            y, m = int(txt[:4]), int(txt[5:7])
            if 1800 <= y <= 2100 and 1 <= m <= 12:
                return month_end_date(y, m)
        return None
    if "/" in txt:
        parts = txt.split("/")
        if len(parts) == 3 and all(p.isdigit() and len(p) <= 4 for p in parts):
            a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
            if len(parts[0]) == 4 and 1800 <= a <= 2100:
                try:
                    return dt.date(a, b, c)
                except ValueError:
                    return None
            if len(parts[2]) == 4 and 1800 <= c <= 2100:
                try:
                    return dt.date(c, a, b)
                except ValueError:
                    return None
    for fmt in ("%d-%b-%Y", "%d-%b-%y", "%b %d, %Y", "%Y-%b-%d"):
        try:
            d = dt.datetime.strptime(txt, fmt).date()
            return d if 1800 <= d.year <= 2100 else None
        except ValueError:
            continue
    return None


def _read_excel_resilient(path: Path, **kwargs: Any) -> pd.DataFrame | None:
    """Read ``.xlsx``/``.xls`` trying ``openpyxl`` and ``xlrd`` (handles OLE2 named .xlsx)."""
    if not path.exists():
        return None
    engines = ("xlrd", "openpyxl") if path.suffix.lower() == ".xls" else ("openpyxl", "xlrd")
    for eng in engines:
        try:
            return pd.read_excel(path, engine=eng, **kwargs)
        except (ValueError, OSError, zipfile.BadZipFile, KeyError, ImportError):
            continue
    return None


def _read_cboe_csv(path: Path) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse CBOE daily CSV returning native sorted OHLC/close series."""
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, dtype=str)
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    if df.empty:
        return {}
    cols = {c.strip().upper(): c for c in df.columns}
    dcol = cols.get("DATE")
    if dcol is None:
        return {}
    parsed = [_flex_parse_date(x) for x in df[dcol].tolist()]
    keep_idx = [i for i, d in enumerate(parsed) if d is not None]
    if not keep_idx:
        return {}
    dates = [parsed[i] for i in keep_idx]
    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    val_map: dict[str, str] = {}
    if "CLOSE" in cols:
        val_map["close"] = cols["CLOSE"]
        for k in ("OPEN", "HIGH", "LOW"):
            if k in cols:
                val_map[k.lower()] = cols[k]
    else:
        non_date = [c for c in df.columns if c != dcol]
        if non_date:
            val_map["close"] = non_date[-1]
    for key, cname in val_map.items():
        raw_vals = df[cname].iloc[keep_idx].tolist()
        pairs: dict[dt.date, float] = {}
        for d_obj, rv in zip(dates, raw_vals, strict=True):
            if d_obj is None:
                continue
            fv = _clean_json_num(rv)
            if math.isfinite(fv):
                pairs[d_obj] = fv
        if pairs:
            sd = sorted(pairs.keys())
            out[key] = (sd, np.array([pairs[d] for d in sd], dtype=np.float64))
    return out


def _read_fed_nss_csv(
    path: Path, wanted_cols: Sequence[str]
) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse Federal Reserve Board GSW/TIPS NSS CSV skipping dynamic metadata preamble."""
    if not path.exists():
        return {}
    hdr_idx: int | None = None
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.startswith("Date,"):
                hdr_idx = i
                break
            if i > 60:
                break
    if hdr_idx is None:
        return {}
    df = pd.read_csv(path, skiprows=hdr_idx, dtype=str)
    if "Date" not in df.columns:
        return {}
    parsed = [_flex_parse_date(x) for x in df["Date"].tolist()]
    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    for col in wanted_cols:
        if col not in df.columns:
            continue
        pairs: dict[dt.date, float] = {}
        for d_obj, rv in zip(parsed, df[col].tolist(), strict=True):
            if d_obj is None:
                continue
            fv = _clean_json_num(rv)
            if math.isfinite(fv):
                pairs[d_obj] = fv
        if pairs:
            sd = sorted(pairs.keys())
            out[col] = (sd, np.array([pairs[d] for d in sd], dtype=np.float64))
    return out


def _parse_shiller_ie_data(path: Path) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse Shiller ``ie_data.xls`` incl. col 12 CAPE, col 14 TR CAPE & col 16 official ECY."""
    df = _read_excel_resilient(path, sheet_name="Data", header=None, skiprows=8)
    if df is None or df.shape[1] < 17:
        return {}
    buckets: dict[str, dict[dt.date, float]] = {
        "sp_price": {},
        "div": {},
        "earn": {},
        "cpi": {},
        "gs10": {},
        "real_price": {},
        "real_div": {},
        "real_earn": {},
        "cape": {},
        "tr_cape": {},
        "ecy_official_pct": {},
    }
    col_map = {
        "sp_price": 1,
        "div": 2,
        "earn": 3,
        "cpi": 4,
        "gs10": 6,
        "real_price": 7,
        "real_div": 8,
        "real_earn": 10,
        "cape": 12,
        "tr_cape": 14,
        "ecy_official_pct": 16,
    }
    for row in df.itertuples(index=False, name=None):
        raw_d = row[0]
        fv_d = _clean_json_num(raw_d)
        if not math.isfinite(fv_d) or fv_d < 1871.0 or fv_d > 2100.0:
            continue
        yr = int(math.floor(fv_d + 1e-9))
        mo = int(round((fv_d - yr) * 100.0))
        if not (1 <= mo <= 12):
            continue
        d_me = month_end_date(yr, mo)
        for key, idx in col_map.items():
            if idx >= len(row):
                continue
            v = _clean_json_num(row[idx])
            if math.isfinite(v):
                if key == "ecy_official_pct":
                    v = v * 100.0  # Official decimal (0.018338 -> 1.8338%)
                buckets[key][d_me] = v
    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    for key, mp in buckets.items():
        if mp:
            sd = sorted(mp.keys())
            out[key] = (sd, np.array([mp[d] for d in sd], dtype=np.float64))
    return out


def _parse_ken_french_zip(
    path: Path, *, max_rows_block: int = 40000
) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse first CSV value-weighted table inside a Ken French zip (bounded decompression)."""
    if not path.exists():
        return {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return {}
            raw_bytes = safe_zip_read_bytes(zf, csv_names[0])
    except (OSError, zipfile.BadZipFile, ValueError):
        return {}
    lines = raw_bytes.decode("latin-1", errors="replace").splitlines()
    hdr_idx: int | None = None
    for i, line in enumerate(lines):
        if "," not in line:
            continue
        first_tok = line.split(",", 1)[0].strip()
        if first_tok == "" and i + 1 < len(lines):
            nxt_tok = lines[i + 1].split(",", 1)[0].strip()
            if nxt_tok.isdigit() and len(nxt_tok) in (6, 8):
                hdr_idx = i
                break
        if first_tok.isdigit() and len(first_tok) in (6, 8) and i > 0 and "," in lines[i - 1]:
            hdr_idx = i - 1
            break
    if hdr_idx is None:
        return {}
    headers = [h.strip() for h in lines[hdr_idx].split(",")[1:]]
    if not headers:
        return {}
    buckets: dict[str, dict[dt.date, float]] = {h: {} for h in headers if h}
    col_order = [(j, h) for j, h in enumerate(headers) if h]
    n_read = 0
    for line in lines[hdr_idx + 1 :]:
        if n_read >= max_rows_block:
            break
        s = line.strip()
        if not s:
            if n_read > 10:
                break
            continue
        parts = s.split(",")
        tok = parts[0].strip()
        if not (tok.isdigit() and len(tok) in (6, 8)):
            if n_read > 10:
                break
            continue
        d_obj = _flex_parse_date(tok)
        if d_obj is None:
            continue
        n_read += 1
        vals = parts[1:]
        for j, h in col_order:
            if j >= len(vals):
                continue
            fv = _clean_json_num(vals[j])
            if math.isfinite(fv) and abs(fv) < 99.0:  # KF missing sentinel is -99.99 / -999
                buckets[h][d_obj] = fv / 100.0  # decimal return
    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    for h, mp in buckets.items():
        if mp:
            sd = sorted(mp.keys())
            out[h] = (sd, np.array([mp[d] for d in sd], dtype=np.float64))
    return out


def _parse_bis_ws_tc_zip(
    path: Path, countries: Sequence[str] = ("US", "CN", "XM", "JP", "GB")
) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse BIS total credit-to-GDP zip (non-financial private sector, % GDP, bounded read)."""
    if not path.exists():
        return {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return {}
            raw_bytes = safe_zip_read_bytes(zf, csv_names[0])
    except (OSError, zipfile.BadZipFile, ValueError):
        return {}
    df = pd.read_csv(io.BytesIO(raw_bytes), dtype=str, low_memory=False)
    needed = {"BORROWERS_CTY", "TC_BORROWERS", "TC_LENDERS", "UNIT_TYPE", "TC_ADJUST"}
    if not needed.issubset(df.columns):
        return {}
    q_cols = [c for c in df.columns if re.fullmatch(r"\d{4}-Q[1-4]", str(c))]
    if not q_cols:
        return {}
    sub = df[
        df["BORROWERS_CTY"].isin(countries)
        & df["TC_BORROWERS"].isin(["P", "N", "H", "G"])
        & (df["TC_LENDERS"] == "A")
        & (df["UNIT_TYPE"] == "770")  # % of GDP
        & (df["TC_ADJUST"] == "A")
    ]
    out: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    q_end_month = {1: 3, 2: 6, 3: 9, 4: 12}
    for _, row in sub.iterrows():
        cty = str(row["BORROWERS_CTY"]).lower()
        sec = str(row["TC_BORROWERS"]).lower()
        key = f"{cty}_{sec}"
        if key in out:
            continue
        pairs: dict[dt.date, float] = {}
        for qc in q_cols:
            fv = _clean_json_num(row[qc])
            if math.isfinite(fv):
                yr = int(qc[:4])
                qn = int(qc[-1])
                pairs[month_end_date(yr, q_end_month[qn])] = fv
        if pairs:
            sd = sorted(pairs.keys())
            out[key] = (sd, np.array([pairs[d] for d in sd], dtype=np.float64))
    return out


def _parse_cftc_zip_net_pos(
    paths: Sequence[Path],
    *,
    kind: str,
    allowed_codes: frozenset[str],
) -> dict[str, tuple[list[dt.date], np.ndarray]]:
    """Parse CFTC TFF/Disaggregated zips filtered strictly to curated macro contract codes."""
    rows_acc: list[tuple[dt.date, float, float, float]] = []
    for p in paths:
        if not p.exists():
            continue
        try:
            with zipfile.ZipFile(p, "r") as zf:
                members = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))]
                if not members:
                    continue
                raw = safe_zip_read_bytes(zf, members[0])
        except (OSError, zipfile.BadZipFile, ValueError):
            continue
        df = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
        d_col = "Report_Date_as_YYYY-MM-DD"
        c_col = "CFTC_Contract_Market_Code"
        oi_col = "Open_Interest_All"
        if not {d_col, c_col, oi_col}.issubset(df.columns):
            continue
        if kind == "tff":
            l1, s1 = "Lev_Money_Positions_Long_All", "Lev_Money_Positions_Short_All"
            l2, s2 = "Asset_Mgr_Positions_Long_All", "Asset_Mgr_Positions_Short_All"
        else:
            l1, s1 = "M_Money_Positions_Long_All", "M_Money_Positions_Short_All"
            l2, s2 = "Prod_Merc_Positions_Long_All", "Prod_Merc_Positions_Short_All"
        if not {l1, s1, l2, s2}.issubset(df.columns):
            continue
        codes = df[c_col].astype(str).str.strip().str.zfill(6)
        slim = pd.DataFrame(
            {
                "d": df[d_col],
                "code": codes,
                "oi": pd.to_numeric(df[oi_col], errors="coerce"),
                "l1": pd.to_numeric(df[l1], errors="coerce"),
                "s1": pd.to_numeric(df[s1], errors="coerce"),
                "l2": pd.to_numeric(df[l2], errors="coerce"),
                "s2": pd.to_numeric(df[s2], errors="coerce"),
            }
        )
        slim = slim[slim["code"].isin(allowed_codes) & (slim["oi"] > 0.0)]
        for r in slim.itertuples(index=False):
            d_obj = _flex_parse_date(r.d)
            if d_obj is None:
                continue
            oi = float(r.oi)
            n1 = (float(r.l1) - float(r.s1)) / oi
            n2 = (float(r.l2) - float(r.s2)) / oi
            if math.isfinite(oi) and math.isfinite(n1) and math.isfinite(n2):
                rows_acc.append((d_obj, n1, n2, oi))
    if not rows_acc:
        return {}
    by_d: dict[dt.date, list[tuple[float, float, float]]] = {}
    for d_obj, n1, n2, oi in rows_acc:
        by_d.setdefault(d_obj, []).append((n1, n2, oi))
    sd = sorted(by_d.keys())
    k1 = "net_lev" if kind == "tff" else "net_mmoney"
    k2 = "net_amgr" if kind == "tff" else "net_prod"
    return {
        f"{k1}_mean": (sd, np.array([float(np.mean([t[0] for t in by_d[d]])) for d in sd])),
        f"{k1}_disp": (
            sd,
            np.array(
                [
                    float(np.std([t[0] for t in by_d[d]], ddof=0))
                    if len(by_d[d]) >= 2
                    else math.nan
                    for d in sd
                ]
            ),
        ),
        f"{k2}_mean": (sd, np.array([float(np.mean([t[1] for t in by_d[d]])) for d in sd])),
        "oi_log_sum": (
            sd,
            np.array([math.log1p(sum(t[2] for t in by_d[d])) for d in sd], dtype=np.float64),
        ),
    }


def _parse_bvision_funding_zips(
    bvision_dir: Path,
) -> dict[tuple[str, str], float]:
    """Read Binance Vision monthly funding-rate zips returning true daily SUM per (sym, date)."""
    sums: dict[tuple[str, str], float] = {}
    if not bvision_dir.exists():
        return sums
    for zp in sorted(bvision_dir.glob("*-fundingRate-*.zip")):
        sym = zp.name.split("-fundingRate-", 1)[0]
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                members = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not members:
                    continue
                raw = safe_zip_read_bytes(zf, members[0])
        except (OSError, zipfile.BadZipFile, ValueError):
            continue
        lines = raw.decode("utf-8", errors="replace").splitlines()
        for line in lines:
            if not line or line.startswith("calc_time"):
                continue
            parts = line.split(",")
            if len(parts) < 3:
                continue
            ts_ms = _clean_json_num(parts[0])
            fr = _clean_json_num(parts[2])
            if not (math.isfinite(ts_ms) and math.isfinite(fr)):
                continue
            d_str = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
            key = (sym, d_str)
            sums[key] = sums.get(key, 0.0) + fr
    return sums


# ---------------------------------------------------------------------------
# 7. Reversible 1-by-1 Repair Layer (Closing ALL P0, P1 & P2 Defects)
# ---------------------------------------------------------------------------


def _pit_align_dated_series(
    grid_ts_ns: np.ndarray,
    dates: Sequence[dt.date | str],
    vals: Sequence[float] | np.ndarray,
    *,
    bday_lag: int = 1,
    cal_lag_days: int = 0,
    hour_utc: int = 12,
    minute_utc: int = 0,
    max_staleness_days: int = 365,
    to_month_end: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert observation dates to strict UTC ``avail_ts_ns`` and run PIT backward as-of join."""
    bday_lag_i = require_strict_int(bday_lag, "bday_lag", min_value=0)
    cal_lag_i = require_strict_int(cal_lag_days, "cal_lag_days", min_value=0)
    g_arr = require_strict_signed_int_1d(grid_ts_ns, "grid_ts_ns")
    v_arr = _clean_f64_1d(vals, "vals")
    if len(dates) != int(v_arr.size):
        raise ValueError(f"dates ({len(dates)}) != vals ({v_arr.size})")
    if len(dates) == 0 or v_arr.size == 0:
        n = g_arr.size
        return (
            np.full(n, np.nan, dtype=np.float64),
            np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8),
            np.full(n, np.nan, dtype=np.float64),
        )
    av_list: list[int] = []
    v_list: list[float] = []
    for d_item, v_item in zip(dates, v_arr.tolist(), strict=True):
        d_raw = parse_strict_iso_date(d_item) if isinstance(d_item, str) else d_item
        vf = float(v_item)
        # CX-04b: Ignore weekend NaN placeholder rows so a Sunday NaN never wipes Friday/Saturday!
        if not to_month_end and d_raw.weekday() >= 5 and not math.isfinite(vf):
            continue
        d_eff = month_end_date(d_raw.year, d_raw.month) if to_month_end else d_raw
        if cal_lag_i > 0:
            d_eff = d_eff + dt.timedelta(days=cal_lag_i)
        if bday_lag_i > 0:
            d_eff = add_business_days(d_eff, bday_lag_i)
        av_list.append(date_to_utc_ns(d_eff, hour=hour_utc, minute=minute_utc))
        v_list.append(vf)
    av_arr = np.array(av_list, dtype=np.int64)
    return pit_asof_align_fp64(
        g_arr,
        av_arr,
        np.array(v_list, dtype=np.float64),
        max_staleness_days=max_staleness_days,
    )


def _compute_crypto_25_ohlcv_mode_a(
    spot_path: Path,
    grid_dates: Sequence[str],
    grid_ts_ns: np.ndarray,
) -> tuple[pa.Table, dict[str, Any]]:
    """Compute all 25 ALL-NaN CRYPTO Mode A OHLCV/taker-flow columns strictly causally."""
    target_cols = [
        "vol_pk_med_ann",
        "vol_gk_med_ann",
        "vol_rs_med_ann",
        "vol_yz_21d_med_ann",
        "vol_gk_term_slope_5_63",
        "cs_spread_hl_median",
        "ar_spread_hl_median",
        "overnight_var_share_21d",
        "clv_mean",
        "wick_upper_mean",
        "wick_lower_mean",
        "wick_asym_mean",
        "bvc_dvol_imb_agg",
        "bvc_imb_median",
        "bvc_imb_dispersion",
        "bvc_dvol_flow_cum_5d",
        "bvc_dvol_flow_cum_21d",
        "bvc_extreme_sell_frac",
        "bvc_extreme_buy_frac",
        "fac_overnight_vs_intraday_ret",
        "fac_overnight_vs_intraday_vol_21d",
        "fac_overnight_vs_intraday_vol_63d",
        "fac_overnight_vs_intraday_sharpe_21d",
        "fac_overnight_vs_intraday_sharpe_63d",
        "fac_overnight_vs_intraday_crowd_spread",
    ]
    n_g = len(grid_dates)
    d_to_i = {d: i for i, d in enumerate(grid_dates)}
    feats: dict[str, np.ndarray] = {c: np.full(n_g, np.nan, dtype=np.float64) for c in target_cols}
    if not spot_path.exists():
        tbl = build_bijective_wave2_table(
            meta_cols={
                "session_date": pa.array(list(grid_dates), type=pa.large_string()),
                "avail_ts_ns": pa.array(grid_ts_ns, type=pa.int64()),
                "market": pa.array(["CRYPTO"] * n_g, type=pa.large_string()),
            },
            features=feats,
            data_mode="MODE_A_PRE2024",
            extra_metadata={"repair_id": "P1-6_CRYPTO_25_OHLCV_ALL_NAN"},
        )
        return tbl, {"n_cols_repaired": 0, "total_cols": 25}

    con = _new_duckdb_conn()
    try:
        df = con.execute(
            """
            SELECT symbol, CAST(session_date AS VARCHAR) AS d,
                   CAST(open AS DOUBLE) AS o,
                   CAST(high AS DOUBLE) AS h,
                   CAST(low AS DOUBLE) AS l,
                   CAST(close AS DOUBLE) AS c,
                   CAST(quote_volume AS DOUBLE) AS qv,
                   CAST(taker_buy_quote_volume AS DOUBLE) AS tbqv
            FROM read_parquet(?)
            WHERE CAST(session_date AS VARCHAR) < '2024-01-01'
              AND isfinite(CAST(open AS DOUBLE))
              AND isfinite(CAST(high AS DOUBLE))
              AND isfinite(CAST(low AS DOUBLE))
              AND isfinite(CAST(close AS DOUBLE))
              AND CAST(low AS DOUBLE) > 0
              AND CAST(open AS DOUBLE) >= CAST(low AS DOUBLE)
              AND CAST(close AS DOUBLE) >= CAST(low AS DOUBLE)
              AND CAST(open AS DOUBLE) <= CAST(high AS DOUBLE)
              AND CAST(close AS DOUBLE) <= CAST(high AS DOUBLE)
            ORDER BY symbol, d
            """,
            [str(spot_path)],
        ).df()
    finally:
        con.close()

    n_src = int(len(df))
    first_d = str(df["d"].min()) if n_src > 0 else ""
    last_d = str(df["d"].max()) if n_src > 0 else ""

    # Strictly causal per-symbol prev close and prev high/low
    df["prev_c"] = df.groupby("symbol", sort=False)["c"].shift(1)
    df["prev_h"] = df.groupby("symbol", sort=False)["h"].shift(1)
    df["prev_l"] = df.groupby("symbol", sort=False)["l"].shift(1)

    o = df["o"].to_numpy(dtype=np.float64)
    h = df["h"].to_numpy(dtype=np.float64)
    lo = df["l"].to_numpy(dtype=np.float64)
    c = df["c"].to_numpy(dtype=np.float64)
    pc = df["prev_c"].to_numpy(dtype=np.float64)
    ph = df["prev_h"].to_numpy(dtype=np.float64)
    pl = df["prev_l"].to_numpy(dtype=np.float64)
    qv = np.where(
        np.isfinite(df["qv"].to_numpy(dtype=np.float64)), df["qv"].to_numpy(dtype=np.float64), 0.0
    )
    tbqv = np.where(
        np.isfinite(df["tbqv"].to_numpy(dtype=np.float64)),
        df["tbqv"].to_numpy(dtype=np.float64),
        np.nan,
    )

    hl = np.log(h / lo)
    co = np.log(c / o)
    ho = np.log(h / o)
    lo_o = np.log(lo / o)
    hc = np.log(h / c)
    lc = np.log(lo / c)

    pk_var = (hl * hl) / (4.0 * math.log(2.0))
    gk_var = np.maximum(0.0, 0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (co * co))
    rs_var = np.maximum(0.0, ho * hc + lo_o * lc)

    # Corwin-Schultz 2-day HL spread estimator
    ok_cs = np.isfinite(ph) & np.isfinite(pl) & (ph > 0.0) & (pl > 0.0) & (ph >= pl)
    cs_sp = np.full(n_src, np.nan, dtype=np.float64)
    if bool(np.any(ok_cs)):
        h2 = np.maximum(h[ok_cs], ph[ok_cs])
        l2 = np.minimum(lo[ok_cs], pl[ok_cs])
        beta = hl[ok_cs] ** 2 + np.log(ph[ok_cs] / pl[ok_cs]) ** 2
        gamma = np.log(h2 / l2) ** 2
        denom = 3.0 - 2.0 * math.sqrt(2.0)
        alpha = np.maximum(
            0.0, (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom - np.sqrt(gamma / denom)
        )
        cs_sp[ok_cs] = 2.0 * (np.exp(alpha) - 1.0) / (1.0 + np.exp(alpha))

    # Abdi-Ranaldo close-to-midrange spread estimator
    ok_ar = np.isfinite(pc) & ok_cs & (pc > 0.0)
    ar_sp = np.full(n_src, np.nan, dtype=np.float64)
    if bool(np.any(ok_ar)):
        eta_t = 0.5 * (np.log(h[ok_ar]) + np.log(lo[ok_ar]))
        eta_p = 0.5 * (np.log(ph[ok_ar]) + np.log(pl[ok_ar]))
        s2 = 4.0 * (np.log(pc[ok_ar]) - eta_p) * (np.log(pc[ok_ar]) - eta_t)
        ar_sp[ok_ar] = np.sqrt(np.maximum(0.0, s2))

    rng_hl = h - lo
    ok_rng = rng_hl > 0.0
    clv = np.where(ok_rng, ((c - lo) - (h - c)) / np.where(ok_rng, rng_hl, 1.0), 0.0)
    body_hi = np.maximum(o, c)
    body_lo = np.minimum(o, c)
    w_up = np.where(ok_rng, (h - body_hi) / np.where(ok_rng, rng_hl, 1.0), 0.0)
    w_lo = np.where(ok_rng, (body_lo - lo) / np.where(ok_rng, rng_hl, 1.0), 0.0)
    w_asym = w_up - w_lo

    # True taker-buy dollar imbalance when available, else CLV proxy
    ok_tb = np.isfinite(tbqv) & (qv > 0.0)
    imb = np.where(ok_tb, np.clip((2.0 * tbqv - qv) / np.where(ok_tb, qv, 1.0), -1.0, 1.0), clv)
    imb_dvol = imb * qv

    ok_oc = np.isfinite(pc) & (pc > 0.0)
    r_on = np.where(ok_oc, np.log(o / np.where(ok_oc, pc, 1.0)), np.nan)
    r_id = co
    on_minus_id = r_on - r_id

    work = pd.DataFrame(
        {
            "d": df["d"].to_numpy(),
            "pk": np.sqrt(pk_var * 365.0),
            "gk": np.sqrt(gk_var * 365.0),
            "rs": np.sqrt(rs_var * 365.0),
            "cs": cs_sp,
            "ar": ar_sp,
            "clv": clv,
            "w_up": w_up,
            "w_lo": w_lo,
            "w_asym": w_asym,
            "imb": imb,
            "imb_dvol": imb_dvol,
            "qv": qv,
            "r_on": r_on,
            "r_id": r_id,
            "on_id": on_minus_id,
            "rs_var": rs_var,
        }
    )

    on_var_daily = np.full(n_g, np.nan, dtype=np.float64)
    id_var_daily = np.full(n_g, np.nan, dtype=np.float64)
    rs_var_daily = np.full(n_g, np.nan, dtype=np.float64)
    for d_str, grp in work.groupby("d", sort=True):
        gi = d_to_i.get(str(d_str))
        if gi is None:
            continue
        feats["vol_pk_med_ann"][gi] = float(np.nanmedian(grp["pk"].to_numpy()))
        feats["vol_gk_med_ann"][gi] = float(np.nanmedian(grp["gk"].to_numpy()))
        feats["vol_rs_med_ann"][gi] = float(np.nanmedian(grp["rs"].to_numpy()))
        cs_v = grp["cs"].to_numpy()
        ar_v = grp["ar"].to_numpy()
        if bool(np.any(np.isfinite(cs_v))):
            feats["cs_spread_hl_median"][gi] = float(np.nanmedian(cs_v))
        if bool(np.any(np.isfinite(ar_v))):
            feats["ar_spread_hl_median"][gi] = float(np.nanmedian(ar_v))
        feats["clv_mean"][gi] = float(np.nanmean(grp["clv"].to_numpy()))
        feats["wick_upper_mean"][gi] = float(np.nanmean(grp["w_up"].to_numpy()))
        feats["wick_lower_mean"][gi] = float(np.nanmean(grp["w_lo"].to_numpy()))
        feats["wick_asym_mean"][gi] = float(np.nanmean(grp["w_asym"].to_numpy()))
        qv_sum = float(np.nansum(grp["qv"].to_numpy()))
        if qv_sum > 0.0:
            feats["bvc_dvol_imb_agg"][gi] = float(np.nansum(grp["imb_dvol"].to_numpy())) / qv_sum
        iv = grp["imb"].to_numpy()
        iv_f = iv[np.isfinite(iv)]
        if iv_f.size > 0:
            feats["bvc_imb_median"][gi] = float(np.median(iv_f))
            feats["bvc_imb_dispersion"][gi] = float(np.std(iv_f, ddof=0))
            feats["bvc_extreme_sell_frac"][gi] = float(np.mean(iv_f < -0.5))
            feats["bvc_extreme_buy_frac"][gi] = float(np.mean(iv_f > 0.5))
        oi_v = grp["on_id"].to_numpy()
        oi_f = oi_v[np.isfinite(oi_v)]
        if oi_f.size > 0:
            feats["fac_overnight_vs_intraday_ret"][gi] = float(np.mean(oi_f))
            feats["fac_overnight_vs_intraday_crowd_spread"][gi] = (
                float(np.percentile(oi_f, 90) - np.percentile(oi_f, 10)) if oi_f.size >= 4 else 0.0
            )
        ron_f = grp["r_on"].to_numpy()
        ron_f = ron_f[np.isfinite(ron_f)]
        rid_f = grp["r_id"].to_numpy()
        rid_f = rid_f[np.isfinite(rid_f)]
        if ron_f.size > 0:
            on_var_daily[gi] = float(np.median(ron_f * ron_f))
        if rid_f.size > 0:
            id_var_daily[gi] = float(np.median(rid_f * rid_f))
        rs_var_daily[gi] = float(np.nanmedian(grp["rs_var"].to_numpy()))

    # Yang-Zhang 21d rolling annualized median approximation (k = 0.34 / (1.34 + 22/20))
    k_yz = 0.34 / (1.34 + 22.0 / 20.0)
    on_m21 = causal_rolling_mean(on_var_daily, 21, min_periods=5)
    id_m21 = causal_rolling_mean(id_var_daily, 21, min_periods=5)
    rs_m21 = causal_rolling_mean(rs_var_daily, 21, min_periods=5)
    yz_var = np.maximum(0.0, on_m21 + k_yz * id_m21 + (1.0 - k_yz) * rs_m21)
    feats["vol_yz_21d_med_ann"] = np.where(np.isfinite(yz_var), np.sqrt(yz_var * 365.0), np.nan)
    tot_v21 = on_m21 + id_m21
    feats["overnight_var_share_21d"] = safe_div_f64(on_m21, tot_v21, eps=1e-18)

    gk5 = causal_rolling_mean(feats["vol_gk_med_ann"], 5, min_periods=2)
    gk63 = causal_rolling_mean(feats["vol_gk_med_ann"], 63, min_periods=10)
    feats["vol_gk_term_slope_5_63"] = safe_div_f64(gk5 - gk63, gk63, eps=1e-12)

    feats["bvc_dvol_flow_cum_5d"] = causal_rolling_sum(feats["bvc_dvol_imb_agg"], 5, min_periods=1)
    feats["bvc_dvol_flow_cum_21d"] = causal_rolling_sum(
        feats["bvc_dvol_imb_agg"], 21, min_periods=3
    )
    f_ret = feats["fac_overnight_vs_intraday_ret"]
    v21 = causal_rolling_std(f_ret, 21, min_periods=5)
    v63 = causal_rolling_std(f_ret, 63, min_periods=10)
    feats["fac_overnight_vs_intraday_vol_21d"] = v21 * math.sqrt(365.0)
    feats["fac_overnight_vs_intraday_vol_63d"] = v63 * math.sqrt(365.0)
    feats["fac_overnight_vs_intraday_sharpe_21d"] = causal_rolling_sharpe(
        f_ret, 21, ann=365.0, min_periods=5
    )
    feats["fac_overnight_vs_intraday_sharpe_63d"] = causal_rolling_sharpe(
        f_ret, 63, ann=365.0, min_periods=10
    )

    tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(list(grid_dates), type=pa.large_string()),
            "avail_ts_ns": pa.array(grid_ts_ns, type=pa.int64()),
            "market": pa.array(["CRYPTO"] * n_g, type=pa.large_string()),
        },
        features=feats,
        data_mode="MODE_A_PRE2024",
        extra_metadata={
            "repair_id": "P1-6_CRYPTO_25_OHLCV_ALL_NAN",
            "source": "external_v13/binance_vision/derived/spot_klines_1d_pre2024.parquet",
        },
    )
    fin_counts = [int(np.sum(np.isfinite(feats[c]))) for c in target_cols]
    summary = {
        "n_cols_repaired": sum(1 for n in fin_counts if n > 0),
        "total_cols": len(target_cols),
        "min_finite_rows": min(fin_counts) if fin_counts else 0,
        "max_finite_rows": max(fin_counts) if fin_counts else 0,
        "binance_source_rows_used": n_src,
        "first_binance_date": first_d,
        "last_binance_date": last_d,
    }
    return tbl, summary


def _build_shiller_gold_live_repair_overlays(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
    repairs_dir: Path,
    allowed_root: Path,
) -> dict[str, Any]:
    """Build dedicated live Shiller & Gold repair overlay unfreezing Mode B 2024-2026 (P1-8)."""
    ma_p = (
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024/macro_curve_credit_cycle_encyclopedia.parquet"
    )
    mb_p = (
        sealed_root
        / "encyclopedia_overlays/modeB_2024plus/macro_curve_credit_cycle_encyclopedia.parquet"
    )
    ta_g = pq.read_table(ma_p, columns=["decision_date", "avail_ts_ns"])
    tb_g = pq.read_table(mb_p, columns=["decision_date", "avail_ts_ns"])
    dates_all = [str(x) for x in ta_g["decision_date"].to_pylist()] + [
        str(x) for x in tb_g["decision_date"].to_pylist()
    ]
    ts_all = np.concatenate(
        [
            ta_g["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
            tb_g["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
        ]
    )
    n = ts_all.size
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}

    sh = _parse_shiller_ie_data(raw_dir / "macro/ie_data.xls")
    if "cape" in sh:
        cd, cv = sh["cape"]
        ey = safe_div_f64(np.ones_like(cv), cv, eps=1e-9) * 100.0
        v_ey, e_ey, _ = _pit_align_dated_series(
            ts_all, cd, ey, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_shiller_earnings_yield_cape_pct"] = v_ey
        hints["rep_shiller_earnings_yield_cape_pct"] = e_ey

        v_c, e_c, _ = _pit_align_dated_series(
            ts_all, cd, cv, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_shiller_cape"] = v_c
        hints["rep_shiller_cape"] = e_c

        c_pct10 = causal_rolling_pct_rank(cv, 120, min_periods=36)
        vp, ep, _ = _pit_align_dated_series(
            ts_all, cd, c_pct10, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_shiller_cape_pct_10y"] = vp
        hints["rep_shiller_cape_pct_10y"] = ep

    if "tr_cape" in sh:
        td, tv = sh["tr_cape"]
        vt, et, _ = _pit_align_dated_series(
            ts_all, td, tv, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_shiller_tr_cape"] = vt
        hints["rep_shiller_tr_cape"] = et

    if "ecy_official_pct" in sh:
        ed, ev = sh["ecy_official_pct"]
        ve, ee, _ = _pit_align_dated_series(
            ts_all, ed, ev, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_excess_cape_yield_official_pct"] = ve
        hints["rep_excess_cape_yield_official_pct"] = ee

    if "div" in sh and "sp_price" in sh:
        p_map = dict(zip(sh["sp_price"][0], sh["sp_price"][1], strict=True))
        dd, dv = [], []
        for d_m, d_val in zip(sh["div"][0], sh["div"][1], strict=True):
            pv = p_map.get(d_m, math.nan)
            if math.isfinite(pv) and pv > 0.0:
                dd.append(d_m)
                dv.append((d_val / pv) * 100.0)
        if dd:
            vd, ed_h, _ = _pit_align_dated_series(
                ts_all, dd, np.array(dv), bday_lag=0, cal_lag_days=120, max_staleness_days=240
            )
            feats["rep_shiller_div_yield_pct"] = vd
            hints["rep_shiller_div_yield_pct"] = ed_h

    if "div" in sh and "earn" in sh:
        e_map = dict(zip(sh["earn"][0], sh["earn"][1], strict=True))
        pd_d, pd_v = [], []
        for d_m, d_val in zip(sh["div"][0], sh["div"][1], strict=True):
            ev_m = e_map.get(d_m, math.nan)
            if math.isfinite(ev_m) and ev_m > 0.0:
                pd_d.append(d_m)
                pd_v.append(d_val / ev_m)
        if pd_d:
            vpr, epr, _ = _pit_align_dated_series(
                ts_all, pd_d, np.array(pd_v), bday_lag=0, cal_lag_days=120, max_staleness_days=240
            )
            feats["rep_shiller_payout_ratio"] = vpr
            hints["rep_shiller_payout_ratio"] = epr

    if "cpi" in sh:
        cpd, cpv = sh["cpi"]
        cpi_yoy = causal_pct_return(cpv, 12) * 100.0
        vcpi, ecpi, _ = _pit_align_dated_series(
            ts_all, cpd, cpi_yoy, bday_lag=0, cal_lag_days=120, max_staleness_days=240
        )
        feats["rep_shiller_cpi_yoy_pct"] = vcpi
        hints["rep_shiller_cpi_yoy_pct"] = ecpi
        if "gs10" in sh:
            g_map = dict(zip(sh["gs10"][0], sh["gs10"][1], strict=True))
            rg_d, rg_v = [], []
            for d_m, cy in zip(cpd, cpi_yoy, strict=True):
                gv = g_map.get(d_m, math.nan)
                if math.isfinite(gv) and math.isfinite(cy):
                    rg_d.append(d_m)
                    rg_v.append(gv - cy)
            if rg_d:
                vrg, erg, _ = _pit_align_dated_series(
                    ts_all,
                    rg_d,
                    np.array(rg_v),
                    bday_lag=0,
                    cal_lag_days=120,
                    max_staleness_days=240,
                )
                feats["rep_shiller_real_gs10_pct"] = vrg
                hints["rep_shiller_real_gs10_pct"] = erg

    # Gold replacement: DataHub monthly (1833..2026-11) + COMEX daily FUT_GC00Y (1990..2023)
    dh_p = raw_dir / "macro/datahub_gold_monthly.csv"
    if dh_p.exists():
        dh_df = pd.read_csv(dh_p, dtype=str)
        gd_map: dict[dt.date, float] = {}
        for r in dh_df.itertuples(index=False, name=None):
            if len(r) < 2:
                continue
            d_o = _flex_parse_date(r[0])
            fv = _clean_json_num(r[1])
            if d_o is not None and math.isfinite(fv) and fv > 0.0:
                gd_map[month_end_date(d_o.year, d_o.month)] = fv
        if gd_map:
            gsd = sorted(gd_map.keys())
            gsv = np.array([gd_map[d] for d in gsd], dtype=np.float64)
            v_gl, e_gl, _ = _pit_align_dated_series(
                ts_all, gsd, gsv, bday_lag=0, cal_lag_days=10, max_staleness_days=75
            )
            v_g3, e_g3, _ = _pit_align_dated_series(
                ts_all,
                gsd,
                causal_log_return(gsv, 3),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )
            v_g12, e_g12, _ = _pit_align_dated_series(
                ts_all,
                gsd,
                causal_log_return(gsv, 12),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )
            feats["rep_gold_usd_oz_monthly_live"] = v_gl
            hints["rep_gold_usd_oz_monthly_live"] = e_gl
            feats["rep_gold_log_ret_3m_live"] = v_g3
            hints["rep_gold_log_ret_3m_live"] = e_g3
            feats["rep_gold_log_ret_12m_live"] = v_g12
            hints["rep_gold_log_ret_12m_live"] = e_g12

    comex_p = v14_dir / "macros_eastmoney/FUT_GC00Y.parquet"
    if comex_p.exists():
        con = _new_duckdb_conn()
        try:
            cdf = con.execute(
                "SELECT CAST(date AS VARCHAR) AS d, CAST(close AS DOUBLE) AS c "
                "FROM read_parquet(?) WHERE close > 0 ORDER BY d",
                [str(comex_p)],
            ).df()
        finally:
            con.close()
        cm_d = [d for d in (_flex_parse_date(x) for x in cdf["d"].tolist()) if d is not None]
        if len(cm_d) == len(cdf):
            cm_v = cdf["c"].to_numpy(dtype=np.float64)
            v_cd, e_cd, _ = _pit_align_dated_series(
                ts_all, cm_d, cm_v, bday_lag=1, hour_utc=12, max_staleness_days=15
            )
            feats["rep_gold_comex_daily_usd_oz"] = v_cd
            hints["rep_gold_comex_daily_usd_oz"] = e_cd

    # Keep placeholder guard if empty
    if not feats:
        feats["rep_shiller_cape"] = np.full(n, np.nan, dtype=np.float64)
        hints["rep_shiller_cape"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)

    full_tbl = build_bijective_wave2_table(
        meta_cols={
            "decision_date": pa.array(dates_all, type=pa.large_string()),
            "avail_ts_ns": pa.array(ts_all, type=pa.int64()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        extra_metadata={
            "repair_id": "P1-8_LIVE_SHILLER_GOLD_UNFREEZE",
            "shiller_ecy_source": "ie_data.xls Data sheet col 16 official Excess CAPE Yield * 100",
            "gold_replacement_source": (
                "DataHub gold-prices monthly.csv (1833..2026-11) + COMEX FUT_GC00Y"
            ),
        },
    )
    ta, tb = split_table_mode_a_b(full_tbl, ts_col="avail_ts_ns")
    atomic_write_parquet(
        repairs_dir / "macro_shiller_gold_live_repaired_modeA.parquet",
        ta,
        allowed_root=allowed_root,
    )
    atomic_write_parquet(
        repairs_dir / "macro_shiller_gold_live_repaired_modeB.parquet",
        tb,
        allowed_root=allowed_root,
    )
    mode_b_active = {
        k: int(np.sum(np.isfinite(tb[k].to_numpy(zero_copy_only=False).astype(np.float64))))
        for k in feats
    }
    return {
        "n_cols": len(feats),
        "modeA_rows": ta.num_rows,
        "modeB_rows": tb.num_rows,
        "modeB_finite_counts": mode_b_active,
        "shiller_max_month": str(sh["cape"][0][-1]) if "cape" in sh else "",
    }


def build_all_reversible_repairs(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
    v13_dir: Path,
    lake_dir: Path,
    repairs_dir: Path,
    *,
    allowed_root: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Materialize ALL reversible Wave-2 repair overlays + IEEE-754 bit-exact repair ledger.

    Returns ``(summary_dict, runtime_overrides)`` where ``runtime_overrides`` provides
    lightweight in-memory patches (FEP, BRK-A/B, CRRS 2000-01-03, SP500/CN splits) so
    downstream Wave-2 overlays consume repaired inputs without mutating Wave-1 files.
    """
    repairs_dir.mkdir(parents=True, exist_ok=True)
    ledger_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    overrides: dict[str, Any] = {
        "us_panel_cell_overrides": {},  # (t, ci) -> (open_adj, close_adj, dvol_raw, adv_usd)
        "us_crrs_2000_01_03_mean_ret": None,
        "cn_modeB_split_factors": {},  # (ticker, date) -> open_t / prev_c
        "sp500_modeB_split_factors": {},  # (ticker, date) -> open_t / prev_c
    }

    us_p = sealed_root / "dataset_v14_complete/panels/US"
    us_tickers: list[str] = loads_strict_json((us_p / "tickers.json").read_text(encoding="utf-8"))
    us_tk_to_ci = {tk: i for i, tk in enumerate(us_tickers)}
    us_epochs = np.load(us_p / "session_epochs.npy").astype(np.int64)
    us_dates = [epoch_day_to_iso(int(e)) for e in us_epochs]
    us_d_to_t = {d: i for i, d in enumerate(us_dates)}
    us_vol_raw = np.load(us_p / "vol_raw.npy", mmap_mode="r")
    us_vol_adj = np.load(us_p / "vol_adj.npy", mmap_mode="r")
    us_px_raw = np.load(us_p / "price_raw.npy", mmap_mode="r")
    us_dvol_raw = np.load(us_p / "dollar_vol_raw.npy", mmap_mode="r")
    us_adv = np.load(us_p / "adv_usd.npy", mmap_mode="r")
    us_open_adj = np.load(us_p / "open_adj.npy", mmap_mode="r")
    us_high_adj = np.load(us_p / "high_adj.npy", mmap_mode="r")
    us_low_adj = np.load(us_p / "low_adj.npy", mmap_mode="r")
    us_close_adj = np.load(us_p / "close_adj.npy", mmap_mode="r")
    us_mm: dict[str, np.ndarray] = {
        "open_adj": us_open_adj,
        "high_adj": us_high_adj,
        "low_adj": us_low_adj,
        "close_adj": us_close_adj,
        "vol_raw": us_vol_raw,
        "vol_adj": us_vol_adj,
        "dollar_vol_raw": us_dvol_raw,
        "adv_usd": us_adv,
    }

    # ------------------------------------------------------------------
    # 1. P0-2: FEP 2011-04-26 ($88.99B isolated volume print, causal!)
    # ------------------------------------------------------------------
    fep_brka_rows: list[dict[str, Any]] = []
    ci_fep = us_tk_to_ci["FEP"]
    fep_vr = np.array(us_vol_raw[:, ci_fep], dtype=np.float64)
    fep_va = np.array(us_vol_adj[:, ci_fep], dtype=np.float64)
    fep_pr = np.array(us_px_raw[:, ci_fep], dtype=np.float64)
    fep_dv = np.array(us_dvol_raw[:, ci_fep], dtype=np.float64)
    fep_av = np.array(us_adv[:, ci_fep], dtype=np.float64)
    fep_vr_fix, fep_av_fix, fep_mask, fep_led = quarantine_isolated_dvol_spikes(
        fep_vr,
        fep_pr,
        fep_av,
        dvol_threshold_usd=5.0e9,
        trailing_mult=50.0,
        trailing_window=20,
        symbol="FEP",
        col_idx=ci_fep,
        dates=us_dates,
        vol_adj=fep_va,
        dollar_vol_raw=fep_dv,
    )
    ledger_rows.extend(fep_led)
    q_idx = np.where(fep_mask)[0].tolist()
    for ti in q_idx:
        ds = us_dates[ti]
        av_ns = date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0)
        fep_brka_rows.append(
            {
                "defect_id": "P0-2",
                "symbol": "FEP",
                "session_date": ds,
                "row_idx": int(ti),
                "col_idx": int(ci_fep),
                "avail_ts_ns": av_ns,
                "vol_raw_before": float(fep_vr[ti]),
                "vol_raw_after": math.nan,
                "vol_adj_before": float(fep_va[ti]),
                "vol_adj_after": math.nan,
                "dollar_vol_raw_before": float(fep_dv[ti]),
                "dollar_vol_raw_after": math.nan,
                "adv_usd_before": float(fep_av[ti]),
                "adv_usd_after": math.nan,
                "flag_code": "FLAG_BAD_VOLUME_QUARANTINED",
            }
        )
        overrides["us_panel_cell_overrides"][(int(ti), int(ci_fep))] = (
            float(us_open_adj[ti, ci_fep]),
            float(us_close_adj[ti, ci_fep]),
            math.nan,
            math.nan,
        )
    # Recompute causal 20-active-bar rolling MEDIAN adv_usd to clear trailing FEP bleed (W2A2-P1-04)
    fep_dv_clean = np.where(
        fep_mask, np.nan, np.where(np.isfinite(fep_dv) & (fep_dv > 0.0), fep_dv, np.nan)
    )
    fep_av_med = _causal_rolling_active_median(fep_dv_clean, 20)
    fep_bleed_rows = 0
    fep_bleed_dates: list[str] = []
    seen_fep_bleed: set[int] = set()
    for q_t in q_idx:
        act_seen = 0
        for ti in range(int(q_t) + 1, us_epochs.size):
            if bool(fep_mask[ti]):
                continue
            if not (math.isfinite(fep_dv[ti]) and fep_dv[ti] > 0.0):
                continue
            act_seen += 1
            if act_seen > 20:
                break
            if ti in seen_fep_bleed:
                continue
            av_old = float(fep_av[ti])
            av_new = float(fep_av_med[ti])
            if math.isfinite(av_old) and math.isfinite(av_new) and abs(av_old - av_new) > 1.0:
                seen_fep_bleed.add(ti)
                fep_bleed_rows += 1
                ds = us_dates[ti]
                fep_bleed_dates.append(ds)
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P0-2-adv-bleed",
                        severity="P1",
                        target="panels/US",
                        market="US",
                        symbol="FEP",
                        session_date=ds,
                        row_idx=ti,
                        col_idx=ci_fep,
                        field="adv_usd",
                        old_f64=av_old,
                        new_f64=av_new,
                        flag_code="FLAG_BAD_VOLUME_ADV20_RECOMPUTED",
                        source_proof="causal_20d_active_median_adv_after_fep_quarantine",
                    )
                )
                fep_brka_rows.append(
                    {
                        "defect_id": "P0-2-adv-bleed",
                        "symbol": "FEP",
                        "session_date": ds,
                        "row_idx": int(ti),
                        "col_idx": int(ci_fep),
                        "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                        "vol_raw_before": float(fep_vr[ti]),
                        "vol_raw_after": float(fep_vr[ti]),
                        "vol_adj_before": float(fep_va[ti]),
                        "vol_adj_after": float(fep_va[ti]),
                        "dollar_vol_raw_before": float(fep_dv[ti]),
                        "dollar_vol_raw_after": float(fep_dv[ti]),
                        "adv_usd_before": av_old,
                        "adv_usd_after": av_new,
                        "flag_code": "FLAG_BAD_VOLUME_ADV20_RECOMPUTED",
                    }
                )
                overrides["us_panel_cell_overrides"][(int(ti), int(ci_fep))] = (
                    float(us_open_adj[ti, ci_fep]),
                    float(us_close_adj[ti, ci_fep]),
                    float(fep_dv[ti]),
                    av_new,
                )
    summary["P0-2_FEP_2011_04_26"] = {
        "n_quarantined_bars": len(q_idx),
        "dates": [us_dates[i] for i in q_idx],
        "before_vol_raw": float(fep_vr[q_idx[0]]) if q_idx else None,
        "before_vol_adj": float(fep_va[q_idx[0]]) if q_idx else None,
        "before_dollar_vol_raw": float(fep_dv[q_idx[0]]) if q_idx else None,
        "before_adv_usd": float(fep_av[q_idx[0]]) if q_idx else None,
        "after_vol_raw": None,
        "after_adv_usd": None,
        "adv_bleed_recomputed_bars": fep_bleed_rows,
        "adv_bleed_dates": fep_bleed_dates,
        "flag": "FLAG_BAD_VOLUME_QUARANTINED",
        "reversible_ledger_entries": len(fep_led) + fep_bleed_rows,
    }

    # ------------------------------------------------------------------
    # 2. P0-3a: BRK-A 100x WIKI round-lot volume (<= 2013-07-26)
    # ------------------------------------------------------------------
    ci_brka = us_tk_to_ci["BRK-A"]
    ci_brkb = us_tk_to_ci["BRK-B"]
    cut_ep = iso_to_epoch_day("2013-07-26")
    ba_vr = np.array(us_vol_raw[:, ci_brka], dtype=np.float64)
    ba_va = np.array(us_vol_adj[:, ci_brka], dtype=np.float64)
    ba_dv = np.array(us_dvol_raw[:, ci_brka], dtype=np.float64)
    ba_av = np.array(us_adv[:, ci_brka], dtype=np.float64)
    ba_vr_fix, ba_led_vr = repair_brk_a_roundlot_volume(
        ba_vr, us_epochs, cutoff_epoch_inclusive=cut_ep, scale_divisor=100.0, col_idx=ci_brka
    )
    ledger_rows.extend(ba_led_vr)
    scaled_mask = (us_epochs <= cut_ep) & np.isfinite(ba_vr) & (ba_vr > 0.0)
    ba_va_fix = np.where(scaled_mask & np.isfinite(ba_va), ba_va / 100.0, ba_va)
    ba_dv_fix = np.where(scaled_mask & np.isfinite(ba_dv), ba_dv / 100.0, ba_dv)
    # Recompute causal 20-active-bar rolling MEDIAN ADV matching panels/US/adv_usd.npy (W2A2-P2-03)
    ba_dv_active = np.where(np.isfinite(ba_dv_fix) & (ba_dv_fix > 0.0), ba_dv_fix, np.nan)
    ba_av_recomp = _causal_rolling_active_median(ba_dv_active, 20)
    cut_t = int(np.where(us_epochs == cut_ep)[0][0])
    # Walk 20 active traded sessions past 2013-07-26 to clear all trailing median bleed
    act_after = 0
    adv_patch_end = cut_t + 1
    for k_t in range(cut_t + 1, us_epochs.size):
        adv_patch_end = k_t + 1
        if math.isfinite(ba_dv_active[k_t]) and ba_dv_active[k_t] > 0.0:
            act_after += 1
            if act_after >= 20:
                break
    for ti in range(adv_patch_end):
        is_sc = bool(scaled_mask[ti])
        ds = us_dates[ti]
        av_new = float(ba_av_recomp[ti]) if math.isfinite(ba_av_recomp[ti]) else float(ba_av[ti])
        av_old = float(ba_av[ti])
        if is_sc:
            for fname, ov, nv in (
                ("vol_adj", float(ba_va[ti]), float(ba_va_fix[ti])),
                ("dollar_vol_raw", float(ba_dv[ti]), float(ba_dv_fix[ti])),
                ("adv_usd", av_old, av_new),
            ):
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P0-3a",
                        severity="P0",
                        target="panels/US",
                        market="US",
                        symbol="BRK-A",
                        session_date=ds,
                        row_idx=ti,
                        col_idx=ci_brka,
                        field=fname,
                        old_f64=ov,
                        new_f64=nv,
                        flag_code="FLAG_WIKI_ROUNDLOT_DIV100",
                        source_proof="verified_100x_vs_stooq_and_dolt_pre_2013_07_29",
                    )
                )
            fep_brka_rows.append(
                {
                    "defect_id": "P0-3a",
                    "symbol": "BRK-A",
                    "session_date": ds,
                    "row_idx": int(ti),
                    "col_idx": int(ci_brka),
                    "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                    "vol_raw_before": float(ba_vr[ti]),
                    "vol_raw_after": float(ba_vr_fix[ti]),
                    "vol_adj_before": float(ba_va[ti]),
                    "vol_adj_after": float(ba_va_fix[ti]),
                    "dollar_vol_raw_before": float(ba_dv[ti]),
                    "dollar_vol_raw_after": float(ba_dv_fix[ti]),
                    "adv_usd_before": av_old,
                    "adv_usd_after": av_new,
                    "flag_code": "FLAG_WIKI_ROUNDLOT_DIV100",
                }
            )
            overrides["us_panel_cell_overrides"][(int(ti), int(ci_brka))] = (
                float(us_open_adj[ti, ci_brka]),
                float(us_close_adj[ti, ci_brka]),
                float(ba_dv_fix[ti]),
                av_new,
            )
        elif (
            math.isfinite(ba_dv_active[ti])
            and ba_dv_active[ti] > 0.0
            and math.isfinite(av_old)
            and math.isfinite(av_new)
            and abs(av_old - av_new) > 1.0
        ):
            ledger_rows.append(
                _ledger_entry(
                    defect_id="P0-3a-adv-bleed",
                    severity="P0",
                    target="panels/US",
                    market="US",
                    symbol="BRK-A",
                    session_date=ds,
                    row_idx=ti,
                    col_idx=ci_brka,
                    field="adv_usd",
                    old_f64=av_old,
                    new_f64=av_new,
                    flag_code="FLAG_WIKI_ROUNDLOT_ADV20_RECOMPUTED",
                    source_proof="causal_20d_active_median_adv_recomputed_after_div100",
                )
            )
            # Materialize ALL 20 P0-3a-adv-bleed rows into repair overlay Parquet (W2A3-P1-01 fix!)
            fep_brka_rows.append(
                {
                    "defect_id": "P0-3a-adv-bleed",
                    "symbol": "BRK-A",
                    "session_date": ds,
                    "row_idx": int(ti),
                    "col_idx": int(ci_brka),
                    "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                    "vol_raw_before": float(ba_vr[ti]),
                    "vol_raw_after": float(ba_vr[ti]),
                    "vol_adj_before": float(ba_va[ti]),
                    "vol_adj_after": float(ba_va[ti]),
                    "dollar_vol_raw_before": float(ba_dv[ti]),
                    "dollar_vol_raw_after": float(ba_dv[ti]),
                    "adv_usd_before": av_old,
                    "adv_usd_after": av_new,
                    "flag_code": "FLAG_WIKI_ROUNDLOT_ADV20_RECOMPUTED",
                }
            )
            overrides["us_panel_cell_overrides"][(int(ti), int(ci_brka))] = (
                float(us_open_adj[ti, ci_brka]),
                float(us_close_adj[ti, ci_brka]),
                float(ba_dv[ti]),
                av_new,
            )

    # ------------------------------------------------------------------
    # 2b. P0-3c: BRK-B 2010-02-01..2010-02-11 post-50:1-split volume quarantine (W2A2-P1-04)
    # Upstream WIKI & Stooq share the same 720M-2,304M sh/day ($53.6B-$176.7B/d) print bug;
    # no independent 3rd tape (CRSP/TAQ) is mounted locally, so quarantine causally (>=$50B & >40x)
    # while keeping genuine 2010-02-12 S&P 500 inclusion ($24.31B) and all prices intact!
    # ------------------------------------------------------------------
    bb_vr = np.array(us_vol_raw[:, ci_brkb], dtype=np.float64)
    bb_va = np.array(us_vol_adj[:, ci_brkb], dtype=np.float64)
    bb_pr = np.array(us_px_raw[:, ci_brkb], dtype=np.float64)
    bb_dv = np.array(us_dvol_raw[:, ci_brkb], dtype=np.float64)
    bb_av = np.array(us_adv[:, ci_brkb], dtype=np.float64)
    _, _, bb_mask, bb_led = quarantine_isolated_dvol_spikes(
        bb_vr,
        bb_pr,
        bb_av,
        dvol_threshold_usd=50.0e9,
        trailing_mult=40.0,
        trailing_window=20,
        symbol="BRK-B",
        col_idx=ci_brkb,
        dates=us_dates,
        vol_adj=bb_va,
        dollar_vol_raw=bb_dv,
        defect_id="P0-3c",
        flag_code="FLAG_BRKB_POSTSPLIT_VOL_QUARANTINED",
    )
    ledger_rows.extend(bb_led)
    bb_q_idx = np.where(bb_mask)[0].tolist()
    for ti in bb_q_idx:
        ds = us_dates[ti]
        fep_brka_rows.append(
            {
                "defect_id": "P0-3c",
                "symbol": "BRK-B",
                "session_date": ds,
                "row_idx": int(ti),
                "col_idx": int(ci_brkb),
                "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                "vol_raw_before": float(bb_vr[ti]),
                "vol_raw_after": math.nan,
                "vol_adj_before": float(bb_va[ti]),
                "vol_adj_after": math.nan,
                "dollar_vol_raw_before": float(bb_dv[ti]),
                "dollar_vol_raw_after": math.nan,
                "adv_usd_before": float(bb_av[ti]),
                "adv_usd_after": math.nan,
                "flag_code": "FLAG_BRKB_POSTSPLIT_VOL_QUARANTINED",
            }
        )
        overrides["us_panel_cell_overrides"][(int(ti), int(ci_brkb))] = (
            float(us_open_adj[ti, ci_brkb]),
            float(us_close_adj[ti, ci_brkb]),
            math.nan,
            math.nan,
        )
    bb_dv_clean = np.where(
        bb_mask, np.nan, np.where(np.isfinite(bb_dv) & (bb_dv > 0.0), bb_dv, np.nan)
    )
    bb_av_med = _causal_rolling_active_median(bb_dv_clean, 20)
    bb_bleed_rows = 0
    seen_bb_bleed: set[int] = set()
    for q_t in bb_q_idx:
        act_seen = 0
        for ti in range(int(q_t) + 1, us_epochs.size):
            if bool(bb_mask[ti]):
                continue
            if not (math.isfinite(bb_dv[ti]) and bb_dv[ti] > 0.0):
                continue
            act_seen += 1
            if act_seen > 20:
                break
            if ti in seen_bb_bleed:
                continue
            av_old = float(bb_av[ti])
            av_new = float(bb_av_med[ti])
            if math.isfinite(av_old) and math.isfinite(av_new) and abs(av_old - av_new) > 1.0:
                seen_bb_bleed.add(ti)
                bb_bleed_rows += 1
                ds = us_dates[ti]
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P0-3c-adv-bleed",
                        severity="P1",
                        target="panels/US",
                        market="US",
                        symbol="BRK-B",
                        session_date=ds,
                        row_idx=ti,
                        col_idx=ci_brkb,
                        field="adv_usd",
                        old_f64=av_old,
                        new_f64=av_new,
                        flag_code="FLAG_BRKB_POSTSPLIT_ADV20_RECOMPUTED",
                        source_proof="causal_20d_active_median_adv_after_brkb_quarantine",
                    )
                )
                fep_brka_rows.append(
                    {
                        "defect_id": "P0-3c-adv-bleed",
                        "symbol": "BRK-B",
                        "session_date": ds,
                        "row_idx": int(ti),
                        "col_idx": int(ci_brkb),
                        "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                        "vol_raw_before": float(bb_vr[ti]),
                        "vol_raw_after": float(bb_vr[ti]),
                        "vol_adj_before": float(bb_va[ti]),
                        "vol_adj_after": float(bb_va[ti]),
                        "dollar_vol_raw_before": float(bb_dv[ti]),
                        "dollar_vol_raw_after": float(bb_dv[ti]),
                        "adv_usd_before": av_old,
                        "adv_usd_after": av_new,
                        "flag_code": "FLAG_BRKB_POSTSPLIT_ADV20_RECOMPUTED",
                    }
                )
                overrides["us_panel_cell_overrides"][(int(ti), int(ci_brkb))] = (
                    float(us_open_adj[ti, ci_brkb]),
                    float(us_close_adj[ti, ci_brkb]),
                    float(bb_dv[ti]),
                    av_new,
                )
    summary["P0-3c_BRK_B_2010_02_postsplit_quarantine"] = {
        "n_quarantined_bars": len(bb_q_idx),
        "dates": [us_dates[i] for i in bb_q_idx],
        "max_before_dollar_vol_raw": (float(max(bb_dv[i] for i in bb_q_idx)) if bb_q_idx else None),
        "preserved_2010_02_12_dvol_usd": (
            float(bb_dv[us_d_to_t["2010-02-12"]]) if "2010-02-12" in us_d_to_t else None
        ),
        "adv_bleed_recomputed_bars": bb_bleed_rows,
        "flag": "FLAG_BRKB_POSTSPLIT_VOL_QUARANTINED",
        "caveat": (
            "Same upstream volume anomaly in wiki_prices and boris_stooq_2017; "
            "no 3rd independent tape (CRSP/TAQ) locally mounted, so quarantined causally "
            "rather than assuming an unverified scale divisor."
        ),
        "reversible_ledger_entries": len(bb_led) + bb_bleed_rows,
    }

    atomic_write_parquet(
        repairs_dir / "us_panel_fep_brka_vol_repairs_modeA.parquet",
        pa.Table.from_pylist(fep_brka_rows),
        allowed_root=allowed_root,
    )

    # Verify median ratio against Stooq 2000..2013
    stooq_ratio = math.nan
    stooq_p = v13_dir / "us_delisted/derived/boris_stooq_2017.parquet"
    if stooq_p.exists():
        con = _new_duckdb_conn()
        try:
            sdf = con.execute(
                "SELECT CAST(date AS VARCHAR) AS d, CAST(volume AS DOUBLE) AS v "
                "FROM read_parquet(?) WHERE symbol IN ('BRK-A','BRK.A') "
                "AND CAST(date AS VARCHAR) <= '2013-07-26' AND volume > 0",
                [str(stooq_p)],
            ).df()
        finally:
            con.close()
        rats = []
        for r in sdf.itertuples(index=False):
            ti = us_d_to_t.get(str(r.d))
            if ti is not None and math.isfinite(ba_vr[ti]) and ba_vr[ti] > 0.0:
                rats.append(float(ba_vr[ti]) / float(r.v))
        if rats:
            stooq_ratio = float(np.median(rats))

    # ------------------------------------------------------------------
    # 3. P0-3b: BRK-A / BRK-B post-2018-03-27 backfill from Dolt (OHLC clamp + 19d ADV seed!)
    # ------------------------------------------------------------------
    dolt_p = v13_dir / "us_delisted/derived/dolt_ohlcv_pre2024.parquet"
    bf_rows: list[dict[str, Any]] = []
    ohlc_clamps = 0
    cnt_ba_bf = 0
    cnt_bb_bf = 0
    if dolt_p.exists():
        con = _new_duckdb_conn()
        try:
            ddf = con.execute(
                """
                SELECT symbol, CAST(date AS VARCHAR) AS d,
                       CAST(open AS DOUBLE) AS o,
                       CAST(high AS DOUBLE) AS h,
                       CAST(low AS DOUBLE) AS l,
                       CAST(close AS DOUBLE) AS c,
                       CAST(volume AS DOUBLE) AS v
                FROM read_parquet(?)
                WHERE symbol IN ('BRK-A','BRK.A','BRK-B','BRK.B')
                  AND CAST(date AS VARCHAR) > '2018-03-27'
                  AND CAST(date AS VARCHAR) < '2024-01-01'
                ORDER BY symbol, d
                """,
                [str(dolt_p)],
            ).df()
        finally:
            con.close()
        ddf["norm_sym"] = ddf["symbol"].map(normalize_us_ticker)
        t_anchor = us_d_to_t.get("2018-03-27", 0)
        for sym, ci in (("BRK-A", ci_brka), ("BRK-B", ci_brkb)):
            sub = ddf[ddf["norm_sym"] == sym].sort_values("d").drop_duplicates("d", keep="last")
            # Seed causal 20-day ADV with the 19 preceding panels/US sessions (P2-1 fix!)
            seed_start = max(0, t_anchor - 18)
            seed_dv = [
                float(us_dvol_raw[k, ci])
                for k in range(seed_start, t_anchor + 1)
                if math.isfinite(float(us_dvol_raw[k, ci])) and float(us_dvol_raw[k, ci]) > 0.0
            ]
            dvol_buf: list[float] = list(seed_dv[-19:])
            for r in sub.itertuples(index=False):
                ds = str(r.d)
                ti = us_d_to_t.get(ds)
                if ti is None:
                    continue
                op, hi, lo, cl, vl = float(r.o), float(r.h), float(r.l), float(r.c), float(r.v)
                if not (
                    math.isfinite(op)
                    and math.isfinite(hi)
                    and math.isfinite(lo)
                    and math.isfinite(cl)
                    and cl > 0.0
                ):
                    continue
                hi_fix = max(hi, op, cl)
                lo_fix = min(lo, op, cl)
                if hi_fix != hi:
                    ohlc_clamps += 1
                    ledger_rows.append(
                        _ledger_entry(
                            defect_id="P0-3b-ohlc",
                            severity="P1",
                            target="dolt_ohlcv_pre2024",
                            market="US",
                            symbol=sym,
                            session_date=ds,
                            row_idx=ti,
                            col_idx=ci,
                            field="high_adj_ohlc_clamp",
                            old_f64=hi,
                            new_f64=hi_fix,
                            flag_code="FLAG_DOLT_OHLC_INVERSION_CLAMPED",
                            source_proof=f"max(h={hi},o={op},c={cl})",
                        )
                    )
                if lo_fix != lo:
                    ohlc_clamps += 1
                    ledger_rows.append(
                        _ledger_entry(
                            defect_id="P0-3b-ohlc",
                            severity="P1",
                            target="dolt_ohlcv_pre2024",
                            market="US",
                            symbol=sym,
                            session_date=ds,
                            row_idx=ti,
                            col_idx=ci,
                            field="low_adj_ohlc_clamp",
                            old_f64=lo,
                            new_f64=lo_fix,
                            flag_code="FLAG_DOLT_OHLC_INVERSION_CLAMPED",
                            source_proof=f"min(l={lo},o={op},c={cl})",
                        )
                    )
                dv_day = cl * vl if (math.isfinite(vl) and vl > 0.0) else math.nan
                if math.isfinite(dv_day):
                    dvol_buf.append(dv_day)
                    if len(dvol_buf) > 20:
                        dvol_buf = dvol_buf[-20:]
                adv_20 = float(np.median(dvol_buf)) if dvol_buf else math.nan
                bf_rows.append(
                    {
                        "symbol": sym,
                        "session_date": ds,
                        "row_idx": int(ti),
                        "col_idx": int(ci),
                        "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                        "open_adj": op,
                        "high_adj": hi_fix,
                        "low_adj": lo_fix,
                        "close_adj": cl,
                        "vol_raw": vl,
                        "vol_adj": vl,
                        "dollar_vol_raw": dv_day,
                        "adv_usd_causal_20d": adv_20,
                        "adv_seed_obs": int(len(dvol_buf)),
                        "source": "dolt_ohlcv_pre2024",
                    }
                )
                # Read EXACT pre-repair IEEE-754 binary64 bits from sealed panels/US/*.npy
                # (W2A2-P0-03 / W2A2-P1-01 fix: vol_raw/vol_adj/dollar_vol_raw/adv_usd are 0.0!)
                for fname, nv in (
                    ("open_adj", op),
                    ("high_adj", hi_fix),
                    ("low_adj", lo_fix),
                    ("close_adj", cl),
                    ("vol_raw", vl),
                    ("vol_adj", vl),
                    ("dollar_vol_raw", dv_day),
                    ("adv_usd", adv_20),
                ):
                    ledger_rows.append(
                        _ledger_entry(
                            defect_id="P0-3b",
                            severity="P0",
                            target="panels/US",
                            market="US",
                            symbol=sym,
                            session_date=ds,
                            row_idx=ti,
                            col_idx=ci,
                            field=fname,
                            old_f64=float(us_mm[fname][ti, ci]),
                            new_f64=nv,
                            flag_code="FLAG_DOLT_BACKFILL_POST_WIKI",
                            source_proof="external_v13/us_delisted/derived/dolt_ohlcv_pre2024.parquet",
                        )
                    )
                overrides["us_panel_cell_overrides"][(int(ti), int(ci))] = (op, cl, dv_day, adv_20)
                if sym == "BRK-A":
                    cnt_ba_bf += 1
                else:
                    cnt_bb_bf += 1

    atomic_write_parquet(
        repairs_dir / "us_panel_brk_post2018_backfill_modeA.parquet",
        pa.Table.from_pylist(bf_rows),
        allowed_root=allowed_root,
    )
    t_0726 = us_d_to_t["2013-07-26"]
    t_0729 = us_d_to_t["2013-07-29"]
    summary["P0-3_BRK_A_B"] = {
        "brka_scaled_bars_div100": int(np.sum(scaled_mask)),
        "before_2013_07_26_vol": float(ba_vr[t_0726]),
        "after_2013_07_26_vol": float(ba_vr_fix[t_0726]),
        "next_session_2013_07_29_vol": float(ba_vr[t_0729]),
        "before_cliff_ratio": float(ba_vr[t_0726] / ba_vr[t_0729]),
        "after_cliff_ratio": float(ba_vr_fix[t_0726] / ba_vr[t_0729]),
        "median_raw_to_stooq_ratio_2000_2013": stooq_ratio,
        "brka_post_2018_03_27_backfilled_rows": cnt_ba_bf,
        "brkb_post_2018_03_27_backfilled_rows": cnt_bb_bf,
        "ohlc_inversions_clamped": ohlc_clamps,
        "adv_warm_start_seed_sessions": 19,
        "backfill_span": "2018-03-28..2023-12-29",
    }

    # ------------------------------------------------------------------
    # 4. P1: panels/US 7 untraded vol_raw==0 & vol_adj>0 cells
    # ------------------------------------------------------------------
    ut_cells: list[dict[str, Any]] = []
    for t0 in range(0, us_epochs.size, 512):
        t1 = min(us_epochs.size, t0 + 512)
        vr_c = np.asarray(us_vol_raw[t0:t1, :], dtype=np.float64)
        va_c = np.asarray(us_vol_adj[t0:t1, :], dtype=np.float64)
        hits = np.argwhere((vr_c == 0.0) & np.isfinite(va_c) & (va_c > 0.0))
        for rt, ci in hits.tolist():
            ti = t0 + int(rt)
            ds = us_dates[ti]
            sym = us_tickers[int(ci)]
            ov = float(va_c[rt, ci])
            ut_cells.append(
                {
                    "session_date": ds,
                    "symbol": sym,
                    "row_idx": int(ti),
                    "col_idx": int(ci),
                    "avail_ts_ns": date_to_utc_ns(parse_strict_iso_date(ds), hour=21, minute=0),
                    "vol_raw": 0.0,
                    "vol_adj_before": ov,
                    "vol_adj_after": 0.0,
                }
            )
            ledger_rows.append(
                _ledger_entry(
                    defect_id="P1-7",
                    severity="P1",
                    target="panels/US",
                    market="US",
                    symbol=sym,
                    session_date=ds,
                    row_idx=ti,
                    col_idx=int(ci),
                    field="vol_adj",
                    old_f64=ov,
                    new_f64=0.0,
                    flag_code="FLAG_UNTRADED_VOL_ADJ_ZEROED",
                    source_proof="vol_raw==0.0_and_vol_adj>0.0",
                )
            )
    atomic_write_parquet(
        repairs_dir / "us_panel_untraded_vol_adj_repairs_modeA.parquet",
        pa.Table.from_pylist(ut_cells),
        allowed_root=allowed_root,
    )
    summary["P1_US_untraded_vol_adj_7cells"] = {
        "n_cells_zeroed": len(ut_cells),
        "cells": [{k: v for k, v in r.items() if k != "avail_ts_ns"} for r in ut_cells],
    }

    # ------------------------------------------------------------------
    # 5. P0-4: CRRS (ci=6337) 49.5336x 1999-12-31 -> 2000-01-03 seam spike
    # ------------------------------------------------------------------
    wiki_p = v13_dir / "us_delisted/derived/wiki_prices.parquet"
    fm8_us_a = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_US.parquet",
        columns=[
            "session_date",
            "avail_ts_ns",
            "cs_ret_std",
            "cs_ret_skew",
            "cs_ret_kurt_excess",
            "n_valid_ret_assets",
        ],
    )
    fm8_d = [str(x) for x in fm8_us_a["session_date"].to_pylist()]
    idx_y2k = fm8_d.index("2000-01-03")
    w1_before = {
        "cs_ret_std": float(fm8_us_a["cs_ret_std"][idx_y2k].as_py()),
        "cs_ret_skew": float(fm8_us_a["cs_ret_skew"][idx_y2k].as_py()),
        "cs_ret_kurt_excess": float(fm8_us_a["cs_ret_kurt_excess"][idx_y2k].as_py()),
        "n_valid_ret_assets": int(fm8_us_a["n_valid_ret_assets"][idx_y2k].as_py()),
    }
    con = _new_duckdb_conn()
    try:
        wdf99 = con.execute(
            """
            SELECT symbol, CAST(adj_close AS DOUBLE) AS ac
            FROM read_parquet(?)
            WHERE CAST(date AS VARCHAR) = '1999-12-31' AND adj_close > 0
            """,
            [str(wiki_p)],
        ).df()
        wdf00 = con.execute(
            """
            SELECT symbol, CAST(adj_open AS DOUBLE) AS ao
            FROM read_parquet(?)
            WHERE CAST(date AS VARCHAR) = '2000-01-03' AND adj_open > 0
            """,
            [str(wiki_p)],
        ).df()
    finally:
        con.close()
    w99 = {normalize_us_ticker(str(r.symbol)): float(r.ac) for r in wdf99.itertuples(index=False)}
    w00_o = {normalize_us_ticker(str(r.symbol)): float(r.ao) for r in wdf00.itertuples(index=False)}
    o2k = np.asarray(us_open_adj[0, :], dtype=np.float64)
    c2k = np.asarray(us_close_adj[0, :], dtype=np.float64)
    c99_vec: list[float] = []
    o2k_vec: list[float] = []
    c2k_vec: list[float] = []
    ci_vec: list[int] = []
    for ci, tk in enumerate(us_tickers):
        p99 = w99.get(tk)
        if (
            p99 is not None
            and math.isfinite(o2k[ci])
            and math.isfinite(c2k[ci])
            and o2k[ci] > 0.0
            and c2k[ci] > 0.0
        ):
            # Rebase post-2018 modern-basis base tickers (ci < 4213) to WIKI 2000-01-03 open basis
            p99_eff = p99
            if ci < 4213:
                wo = w00_o.get(tk)
                if wo is not None and wo > 0.0:
                    p99_eff = p99 * (float(o2k[ci]) / wo)
            c99_vec.append(p99_eff)
            o2k_vec.append(float(o2k[ci]))
            c2k_vec.append(float(c2k[ci]))
            ci_vec.append(ci)
    c99_a = np.array(c99_vec, dtype=np.float64)
    o2k_a = np.array(o2k_vec, dtype=np.float64)
    c2k_a = np.array(c2k_vec, dtype=np.float64)
    raw_rets = (c2k_a / c99_a) - 1.0
    raw_rets_clip = np.clip(raw_rets, RET_CLIP_LO, RET_CLIP_HI)
    c99_fix, adj_pos = reconcile_seam_open_split_ratio(c99_a, o2k_a, ratio_hi=2.0, ratio_lo=0.5)
    fix_rets = (c2k_a / c99_fix) - 1.0
    fix_rets_clip = np.clip(fix_rets, RET_CLIP_LO, RET_CLIP_HI)

    reconciled_tks: list[dict[str, Any]] = []
    for pos in adj_pos:
        ci = ci_vec[pos]
        sym = us_tickers[ci]
        reconciled_tks.append(
            {
                "symbol": sym,
                "col_idx": int(ci),
                "close_1999_12_31": float(c99_a[pos]),
                "open_2000_01_03": float(o2k_a[pos]),
                "close_2000_01_03": float(c2k_a[pos]),
                "open_to_prev_close_ratio": float(o2k_a[pos] / c99_a[pos]),
                "raw_ret": float(raw_rets[pos]),
                "fixed_ret": float(fix_rets[pos]),
            }
        )
        ledger_rows.append(
            _ledger_entry(
                defect_id="P0-4",
                severity="P0",
                target="fm8_US_seam_1999_2000",
                market="US",
                symbol=sym,
                session_date="2000-01-03",
                row_idx=0,
                col_idx=int(ci),
                field="seam_prev_close_adj",
                old_f64=float(c99_a[pos]),
                new_f64=float(c99_fix[pos]),
                flag_code="FLAG_SEAM_SPLIT_RECONCILED_TO_OPEN",
                source_proof=f"open_2000/close_1999={o2k_a[pos] / c99_a[pos]:.6f}",
            )
        )
    st_bu = compute_cs_return_moments_fp64(raw_rets)
    st_bc = compute_cs_return_moments_fp64(raw_rets_clip)
    st_au = compute_cs_return_moments_fp64(fix_rets)
    st_ac = compute_cs_return_moments_fp64(fix_rets_clip)
    overrides["us_crrs_2000_01_03_mean_ret"] = float(st_ac["mean"])
    seam_tbl = pa.Table.from_pylist(
        [
            {
                "session_date": "2000-01-03",
                "avail_ts_ns": int(fm8_us_a["avail_ts_ns"][idx_y2k].as_py()),
                "n_reconciled_tickers": len(reconciled_tks),
                "before_cs_ret_mean": float(st_bc["mean"]),
                "after_cs_ret_mean": float(st_ac["mean"]),
                "before_cs_ret_std": float(w1_before["cs_ret_std"]),
                "after_cs_ret_std": float(st_ac["std"]),
                "before_cs_ret_skew": float(w1_before["cs_ret_skew"]),
                "after_cs_ret_skew": float(st_ac["skew"]),
                "before_cs_ret_kurt_excess": float(w1_before["cs_ret_kurt_excess"]),
                "after_cs_ret_kurt_excess": float(st_ac["kurt_excess"]),
                "wiki_unclipped_before_skew": float(st_bu["skew"]),
                "wiki_unclipped_after_skew": float(st_au["skew"]),
            }
        ]
    )
    atomic_write_parquet(
        repairs_dir / "us_fm8_seam_repaired_2000_modeA.parquet",
        seam_tbl,
        allowed_root=allowed_root,
    )
    summary["P0-4_CRRS_2000_01_03_seam"] = {
        "n_reconciled_tickers": len(reconciled_tks),
        "reconciled_tickers": reconciled_tks,
        "sealed_wave1_before": w1_before,
        "wiki_seam_before_unclipped": st_bu,
        "wiki_seam_before_clipped": st_bc,
        "wiki_seam_after_reconciled_unclipped": st_au,
        "wiki_seam_after_reconciled_clipped": st_ac,
    }

    # ------------------------------------------------------------------
    # 6. P1-5: CN/adv_usd.npy CNY -> true USD FP64 via PIT DEXCHUS (full 5,816 ledger!)
    # ------------------------------------------------------------------
    cn_p = sealed_root / "dataset_v14_complete/panels/CN"
    cn_tickers: list[str] = loads_strict_json((cn_p / "tickers.json").read_text(encoding="utf-8"))
    cn_epochs = np.load(cn_p / "session_epochs.npy").astype(np.int64)
    cn_dates = [epoch_day_to_iso(int(e)) for e in cn_epochs]
    cn_ts = np.array(
        [date_to_utc_ns(parse_strict_iso_date(d), hour=7, minute=0) for d in cn_dates],
        dtype=np.int64,
    )
    fx_tbl = pq.read_table(
        sealed_root / "v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet",
        columns=["avail_ts_ns", "value"],
    )
    fx_av = fx_tbl["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
    fx_val = fx_tbl["value"].to_numpy(zero_copy_only=False).astype(np.float64)
    fx_pit, fx_era, _ = pit_asof_align_fp64(cn_ts, fx_av, fx_val, max_staleness_days=30)

    cn_adv_mm = np.load(cn_p / "adv_usd.npy", mmap_mode="r")
    n_cn_t = cn_epochs.size
    sum_cny = np.full(n_cn_t, np.nan, dtype=np.float64)
    sum_usd = np.full(n_cn_t, np.nan, dtype=np.float64)
    med_cny = np.full(n_cn_t, np.nan, dtype=np.float64)
    med_usd = np.full(n_cn_t, np.nan, dtype=np.float64)
    max_cny = np.full(n_cn_t, np.nan, dtype=np.float64)
    max_usd = np.full(n_cn_t, np.nan, dtype=np.float64)
    for t0 in range(0, n_cn_t, 512):
        t1 = min(n_cn_t, t0 + 512)
        blk_cny = np.asarray(cn_adv_mm[t0:t1, :], dtype=np.float64)
        blk_usd = convert_cn_adv_cny_to_usd_fp64(blk_cny, fx_pit[t0:t1])
        for k in range(t1 - t0):
            rc = blk_cny[k]
            ru = blk_usd[k]
            fc = rc[np.isfinite(rc) & (rc > 0.0)]
            fu = ru[np.isfinite(ru) & (ru > 0.0)]
            if fc.size > 0:
                sum_cny[t0 + k] = float(math.fsum(fc.tolist()))
                med_cny[t0 + k] = float(np.median(fc))
                max_cny[t0 + k] = float(np.max(fc))
            if fu.size > 0:
                sum_usd[t0 + k] = float(math.fsum(fu.tolist()))
                med_usd[t0 + k] = float(np.median(fu))
                max_usd[t0 + k] = float(np.max(fu))

    # Log ALL 5,816 session FX divisor records for complete ledger reversibility (P1-1 fix!)
    for ti in range(n_cn_t):
        if math.isfinite(fx_pit[ti]) and fx_pit[ti] > 0.0:
            ledger_rows.append(
                _ledger_entry(
                    defect_id="P1-5",
                    severity="P1",
                    target="panels/CN/adv_usd.npy",
                    market="CN",
                    symbol="__SESSION_ALL__",
                    session_date=cn_dates[ti],
                    row_idx=ti,
                    col_idx=-1,
                    field="session_adv_cny_to_usd_divisor",
                    old_f64=1.0,
                    new_f64=float(fx_pit[ti]),
                    flag_code="FLAG_CN_ADV_CNY_DIV_PIT_DEXCHUS",
                    source_proof="fred_DEXCHUS_avail_ts_ns<=07:00Z",
                )
            )
    ci_petro = cn_tickers.index("601857.SS")
    t_petro = cn_dates.index("2007-11-05")
    petro_cny = float(cn_adv_mm[t_petro, ci_petro])
    petro_fx = float(fx_pit[t_petro])
    petro_usd = petro_cny / petro_fx
    ledger_rows.append(
        _ledger_entry(
            defect_id="P1-5-exemplar",
            severity="P1",
            target="panels/CN/adv_usd.npy",
            market="CN",
            symbol="601857.SS",
            session_date="2007-11-05",
            row_idx=t_petro,
            col_idx=ci_petro,
            field="adv_usd",
            old_f64=petro_cny,
            new_f64=petro_usd,
            flag_code="FLAG_CN_ADV_CNY_TO_USD_EXEMPLAR",
            source_proof=f"PIT_DEXCHUS={petro_fx:.6f}",
        )
    )
    cn_adv_tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(cn_dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(cn_ts, type=pa.int64()),
            "market": pa.array(["CN"] * n_cn_t, type=pa.large_string()),
        },
        features={
            "dexchus_pit": fx_pit,
            "cn_adv_sum_cny": sum_cny,
            "cn_adv_sum_usd_true": sum_usd,
            "cn_adv_med_cny": med_cny,
            "cn_adv_med_usd_true": med_usd,
            "cn_adv_max_cny": max_cny,
            "cn_adv_max_usd_true": max_usd,
        },
        era_hints={
            "dexchus_pit": fx_era,
            "cn_adv_sum_usd_true": fx_era,
            "cn_adv_med_usd_true": fx_era,
            "cn_adv_max_usd_true": fx_era,
        },
        data_mode="MODE_A_PRE2024",
        strict_hints=False,
        extra_metadata={"repair_id": "P1-5_CN_ADV_CNY_TO_USD_FP64"},
    )
    atomic_write_parquet(
        repairs_dir / "cn_adv_usd_true_fp64_modeA.parquet",
        cn_adv_tbl,
        allowed_root=allowed_root,
    )
    summary["P1-5_CN_adv_usd_cny_unit_fix"] = {
        "n_sessions_converted": int(np.sum(np.isfinite(fx_pit))),
        "total_sessions": n_cn_t,
        "petrochina_2007_11_05_before_cny": petro_cny,
        "petrochina_2007_11_05_dexchus_pit": petro_fx,
        "petrochina_2007_11_05_after_usd": petro_usd,
        "median_dexchus_2000_2023": float(np.nanmedian(fx_pit)),
    }

    # ------------------------------------------------------------------
    # 7. P1-6: CRYPTO Mode A 25/25 ALL-NaN OHLCV cols
    # ------------------------------------------------------------------
    fm8_cr_a = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024"
        / "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
        columns=["session_date", "avail_ts_ns"],
    )
    cr_dates = [str(x) for x in fm8_cr_a["session_date"].to_pylist()]
    cr_ts = fm8_cr_a["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
    cr25_tbl, cr25_sum = _compute_crypto_25_ohlcv_mode_a(
        v13_dir / "binance_vision/derived/spot_klines_1d_pre2024.parquet",
        cr_dates,
        cr_ts,
    )
    atomic_write_parquet(
        repairs_dir / "crypto_modeA_ohlcv_25cols_repaired.parquet",
        cr25_tbl,
        allowed_root=allowed_root,
    )
    summary["P1-6_CRYPTO_modeA_25_all_nan_cols"] = cr25_sum

    # ------------------------------------------------------------------
    # 8. P1-8: Dedicated live Shiller & Gold Mode B unfreeze overlay
    # ------------------------------------------------------------------
    summary["P1-8_live_shiller_gold_unfreeze"] = _build_shiller_gold_live_repair_overlays(
        sealed_root, raw_dir, v14_dir, repairs_dir, allowed_root
    )

    # ------------------------------------------------------------------
    # 9. P1-11: fm8_CN McClellan summation bijection (2 inactive finite rows)
    # ------------------------------------------------------------------
    fm8_cn_a = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_CN.parquet",
        columns=[
            "session_date",
            "avail_ts_ns",
            "mcclellan_summation",
            "mcclellan_summation__era_i8",
        ],
    )
    cn_fd = [str(x) for x in fm8_cn_a["session_date"].to_pylist()]
    cn_ft = fm8_cn_a["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
    mc_v = fm8_cn_a["mcclellan_summation"].to_numpy(zero_copy_only=False).astype(np.float64).copy()
    mc_e = fm8_cn_a["mcclellan_summation__era_i8"].to_numpy(zero_copy_only=False).astype(np.int8)
    bad_mc = np.where((mc_e == -1) & np.isfinite(mc_v))[0].tolist()
    fixed_mc: list[dict[str, Any]] = []
    for ri in bad_mc:
        ov = float(mc_v[ri])
        mc_v[ri] = math.nan
        fixed_mc.append({"row_idx": int(ri), "session_date": cn_fd[ri], "old_val": ov})
        ledger_rows.append(
            _ledger_entry(
                defect_id="P1-11",
                severity="P1",
                target="fm8_CN",
                market="CN",
                symbol="__MARKET__",
                session_date=cn_fd[ri],
                row_idx=int(ri),
                col_idx=-1,
                field="mcclellan_summation",
                old_f64=ov,
                new_f64=math.nan,
                flag_code="FLAG_INACTIVE_FINITE_MASKED_TO_NAN",
                source_proof="mcclellan_summation__era_i8==-1",
            )
        )
    wknd_flag = np.array(
        [1 if parse_strict_iso_date(d).weekday() >= 5 else 0 for d in cn_fd], dtype=np.int8
    )
    mc_tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(cn_fd, type=pa.large_string()),
            "avail_ts_ns": pa.array(cn_ft, type=pa.int64()),
            "is_orphan_weekend_session_i8": pa.array(wknd_flag, type=pa.int8()),
        },
        features={"mcclellan_summation_repaired": mc_v},
        era_hints={"mcclellan_summation_repaired": mc_e},
        data_mode="MODE_A_PRE2024",
        strict_hints=True,
        extra_metadata={"repair_id": "P1-11_CN_MCCLELLAN_BIJECTION"},
    )
    atomic_write_parquet(
        repairs_dir / "cn_fm8_mcclellan_repaired_modeA.parquet",
        mc_tbl,
        allowed_root=allowed_root,
    )
    summary["P1-11_CN_mcclellan_bijection"] = {
        "before_inactive_finite_rows": len(bad_mc),
        "after_inactive_finite_rows": 0,
        "fixed_rows": fixed_mc,
        "orphan_weekend_bars_flagged": int(np.sum(wknd_flag == 1)),
    }

    # ------------------------------------------------------------------
    # 10. P2-17: intraday 1m close_window_avail_ts_ns sentinel guard (uses MISSING_TS_SENTINELS!)
    # ------------------------------------------------------------------
    m_guard_a: list[dict[str, str]] = []
    m_guard_b: list[dict[str, str]] = []
    for sub, out_name, mode_lbl, rec_list in (
        (
            "modeA_pre2024",
            "intraday_1m_close_window_guard_modeA.parquet",
            "MODE_A_PRE2024",
            m_guard_a,
        ),
        (
            "modeB_live_t0",
            "intraday_1m_close_window_guard_modeB.parquet",
            "MODE_B_2024PLUS",
            m_guard_b,
        ),
    ):
        mp = (
            sealed_root
            / "v15_clean_data_layer/intraday_1m_rescued"
            / sub
            / "market_session_1m_rescued_fp64.parquet"
        )
        t1m = pq.read_table(
            mp,
            columns=[
                "market",
                "session_date",
                "avail_ts_ns",
                "close_window_avail_ts_ns",
                "intraday_1m_avail",
            ],
        )
        cw = t1m["close_window_avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        iav = t1m["intraday_1m_avail"].to_numpy(zero_copy_only=False).astype(np.int64)
        # Strict legacy P2-17 close_window sentinel check (NEVER cw < 0!)
        is_bad = _is_close_window_missing_ts_sentinel_arr(cw) & (iav == 1)
        bad_rows = np.where(is_bad)[0].tolist()
        mkts = [str(x) for x in t1m["market"].to_pylist()]
        sds = [str(x) for x in t1m["session_date"].to_pylist()]
        ats = t1m["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        out_recs = []
        for ri in bad_rows:
            rec_list.append({"market": mkts[ri], "session_date": sds[ri]})
            out_recs.append(
                {
                    "market": mkts[ri],
                    "session_date": sds[ri],
                    "avail_ts_ns": int(ats[ri]),
                    "close_window_avail_ts_ns_raw": int(cw[ri]),
                    "close_window_safe_flag": False,
                    "flag_code": "FLAG_CLOSE_WINDOW_SENTINEL_MASKED",
                    "data_mode": mode_lbl,
                }
            )
            ledger_rows.append(
                _ledger_entry(
                    defect_id="P2-17",
                    severity="P2",
                    target=f"market_session_1m_rescued_{sub}",
                    market=mkts[ri],
                    symbol="__MARKET__",
                    session_date=sds[ri],
                    row_idx=int(ri),
                    col_idx=-1,
                    field="close_window_avail_ts_ns",
                    old_f64=float(cw[ri]),
                    new_f64=math.nan,
                    flag_code="FLAG_CLOSE_WINDOW_SENTINEL_MASKED",
                    source_proof="close_window_in_MISSING_TS_SENTINELS_with_intraday_1m_avail==1",
                )
            )
        atomic_write_parquet(
            repairs_dir / out_name,
            pa.Table.from_pylist(out_recs),
            allowed_root=allowed_root,
        )
    summary["P2-17_intraday_1m_close_window_guard"] = {
        "total_guarded_rows": len(m_guard_a) + len(m_guard_b),
        "modeA_rows": m_guard_a,
        "modeB_rows": m_guard_b,
    }

    # ------------------------------------------------------------------
    # 11. P1-10: TEDRATE expiry bridge (sentinel-safe, FRESH vs STALE, full 1,201 ledger!)
    # ------------------------------------------------------------------
    for sub, mode_lbl, out_name in (
        ("modeA_pre2024", "MODE_A_PRE2024", "tedrate_expiry_bridge_modeA.parquet"),
        ("modeB_2024plus", "MODE_B_2024PLUS", "tedrate_expiry_bridge_modeB.parquet"),
    ):
        bp = (
            sealed_root
            / f"v15_high_density_sources/{sub}/pack1_fred/cross_market_fx_stress_bridge.parquet"
        )
        bt = pq.read_table(
            bp,
            columns=["obs_date", "avail_ts_ns", "p1_tedrate_pct", "p1_tedrate_pct__avail_ts_ns"],
        )
        od = [str(x) for x in bt["obs_date"].to_pylist()]
        gts = bt["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        tv = bt["p1_tedrate_pct"].to_numpy(zero_copy_only=False).astype(np.float64)
        tav = bt["p1_tedrate_pct__avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        sent_mask = _is_missing_ts_sentinel_arr(tav)
        n_b = gts.size
        out_v = np.full(n_b, np.nan, dtype=np.float64)
        out_e = np.full(n_b, PRESENCE_ERA_ABSENT, dtype=np.int8)
        tav_clean: list[int | None] = [None] * n_b
        n_exp = 0
        prev_active_av: int | None = None
        for i in range(n_b):
            if bool(sent_mask[i]):
                continue
            av_i = int(tav[i])
            tav_clean[i] = av_i
            if not math.isfinite(tv[i]):
                continue
            # Arbitrary-precision Python int difference — ZERO int64 overflow!
            dt_ns = int(gts[i]) - av_i
            if dt_ns > 30 * NS_PER_DAY:
                n_exp += 1
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P1-10",
                        severity="P1",
                        target=f"cross_market_fx_stress_bridge_{sub}",
                        market="MACRO",
                        symbol="TEDRATE",
                        session_date=od[i],
                        row_idx=i,
                        col_idx=-1,
                        field="p1_tedrate_pct",
                        old_f64=float(tv[i]),
                        new_f64=math.nan,
                        flag_code="FLAG_DISCONTINUED_TEDRATE_EXPIRED_GT30D",
                        source_proof=f"age_days={dt_ns / float(NS_PER_DAY):.2f}",
                    )
                )
            elif dt_ns >= 0:
                out_v[i] = float(tv[i])
                if prev_active_av is None or av_i != prev_active_av:
                    out_e[i] = PRESENCE_FRESH
                    prev_active_av = av_i
                else:
                    out_e[i] = PRESENCE_STALE_PIT

        ted_tbl = build_bijective_wave2_table(
            meta_cols={
                "obs_date": pa.array(od, type=pa.large_string()),
                "avail_ts_ns": pa.array(gts, type=pa.int64()),
                "p1_tedrate_pct__avail_ts_ns_nullable": pa.array(tav_clean, type=pa.int64()),
            },
            features={"p1_tedrate_pct_expired_safe": out_v},
            era_hints={"p1_tedrate_pct_expired_safe": out_e},
            data_mode=mode_lbl,
            strict_hints=True,
            extra_metadata={"repair_id": "P1-10_TEDRATE_DISCONTINUED_EXPIRY_30D"},
        )
        atomic_write_parquet(repairs_dir / out_name, ted_tbl, allowed_root=allowed_root)
        summary[f"P1-10_TEDRATE_{mode_lbl}"] = {
            "total_rows": n_b,
            "before_finite": int(np.sum(np.isfinite(tv))),
            "expired_stale_gt30d": n_exp,
            "after_finite": int(np.sum(np.isfinite(out_v))),
            "fresh_rows": int(np.sum(out_e == PRESENCE_FRESH)),
            "stale_pit_rows": int(np.sum(out_e == PRESENCE_STALE_PIT)),
            "sentinels_converted_to_null": int(np.sum(sent_mask)),
        }

    # ------------------------------------------------------------------
    # 12. P2-16: BLS Oct 2025 non-collection audit (DYNAMIC read, ZERO hardcoding!)
    # ------------------------------------------------------------------
    bls_recs: list[dict[str, Any]] = []
    con = _new_duckdb_conn()
    try:
        for sid in ("CPIAUCSL", "UNRATE", "PAYEMS"):
            fp = (
                sealed_root
                / f"encyclopedia_overlays/modeB_2024plus/fred_harvest/{sid}_modeB.parquet"
            )
            val_read: float | None = None
            present = False
            if fp.exists():
                rows = con.execute(
                    "SELECT CAST(value AS DOUBLE) AS v FROM read_parquet(?) "
                    "WHERE CAST(obs_date AS VARCHAR) LIKE '2025-10%' LIMIT 1",
                    [str(fp)],
                ).fetchall()
                if rows and rows[0][0] is not None and math.isfinite(float(rows[0][0])):
                    val_read = float(rows[0][0])
                    present = True
            bls_recs.append(
                {
                    "series_id": sid,
                    "obs_month": "2025-10",
                    "avail_ts_ns": date_to_utc_ns(dt.date(2025, 11, 20), hour=13, minute=30),
                    "present_in_sealed": present,
                    "value": val_read,
                    "era_i8": 1 if present else -1,
                    "absent_reason": (
                        "COLLECTED" if present else "BLS_NON_COLLECTION_VERIFIED_NOT_INTERPOLATED"
                    ),
                }
            )
    finally:
        con.close()
    atomic_write_parquet(
        repairs_dir / "bls_oct2025_honest_noncollection_audit_modeB.parquet",
        pa.Table.from_pylist(bls_recs),
        allowed_root=allowed_root,
    )
    summary["P2-16_BLS_oct2025_honest_preservation"] = [
        {k: v for k, v in r.items() if k != "avail_ts_ns"} for r in bls_recs
    ]

    # ------------------------------------------------------------------
    # 13. P1-12: CN Mode B 2024-2026-08-07 expansion + causal unadjusted split reconciliation!
    # ------------------------------------------------------------------
    cn_lake_files = [
        str(lake_dir / f"CN/1d/{yr}.parquet")
        for yr in (2024, 2025, 2026)
        if (lake_dir / f"CN/1d/{yr}.parquet").exists()
    ]
    cn_split_count = 0
    cn_split_examples: list[dict[str, Any]] = []
    if cn_lake_files:
        con = _new_duckdb_conn()
        try:
            cdf = con.execute(
                """
                SELECT CAST(session_date AS VARCHAR) AS session_date,
                       CAST(ticker AS VARCHAR) AS ticker,
                       CAST(open AS DOUBLE) AS open,
                       CAST(high AS DOUBLE) AS high,
                       CAST(low AS DOUBLE) AS low,
                       CAST(close AS DOUBLE) AS close,
                       CAST(volume AS DOUBLE) AS volume
                FROM read_parquet(?)
                WHERE CAST(session_date AS VARCHAR) >= '2024-01-01'
                  AND close > 0 AND open > 0
                ORDER BY ticker, session_date
                """,
                [cn_lake_files],
            ).df()
        finally:
            con.close()
        cdf = cdf.drop_duplicates(subset=["ticker", "session_date"], keep="last").reset_index(
            drop=True
        )
        n_cr = len(cdf)
        tks_arr = cdf["ticker"].to_numpy()
        dts_arr = cdf["session_date"].to_numpy()
        op_arr = cdf["open"].to_numpy(dtype=np.float64)
        cl_arr = cdf["close"].to_numpy(dtype=np.float64)
        vol_arr = cdf["volume"].to_numpy(dtype=np.float64)
        sf_arr = np.ones(n_cr, dtype=np.float64)
        ret_rec = np.full(n_cr, np.nan, dtype=np.float64)
        rn_tk = 0
        cn_delist_preserved = 0
        for i in range(1, n_cr):
            if tks_arr[i] != tks_arr[i - 1]:
                rn_tk = 0
                continue
            rn_tk += 1
            pc = cl_arr[i - 1]
            pv = vol_arr[i - 1]
            op = op_arr[i]
            cl = cl_arr[i]
            if not (pc > 0.0 and op > 0.0 and cl > 0.0):
                continue
            ratio = op / pc
            band = cn_board_limit_band(str(tks_arr[i]), str(dts_arr[i]))
            # Exact legal CN opening-auction limit band (+/- 1% rounding margin);
            # exempt IPO days 1-5 (rn_tk < 5) and delisting-consolidation resumptions
            # after suspension (pv == 0 or penny close <= 1.50 CNY) — W2A2-P1-02 & W2A2-P2-01!
            lo_th = max(0.05, 1.0 - band - 0.010)
            hi_th = 1.0 + band + 0.010
            out_band = ratio < lo_th or ratio > hi_th
            is_corp_action = (
                out_band and rn_tk >= 5 and math.isfinite(pv) and pv > 0.0 and pc > 1.50
            )
            if out_band and not is_corp_action:
                cn_delist_preserved += 1
            if is_corp_action:
                # Unadjusted split / corporate action exceeding legal CN board limit
                sf_arr[i] = ratio
                ret_rec[i] = (cl / op) - 1.0
                overrides["cn_modeB_split_factors"][(str(tks_arr[i]), str(dts_arr[i]))] = ratio
                cn_split_count += 1
                if len(cn_split_examples) < 12:
                    cn_split_examples.append(
                        {
                            "ticker": str(tks_arr[i]),
                            "session_date": str(dts_arr[i]),
                            "open_to_prev_close": float(ratio),
                            "raw_ret": float((cl / pc) - 1.0),
                            "reconciled_ret": float(ret_rec[i]),
                        }
                    )
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P1-12-split",
                        severity="P1",
                        target="cn_modeB_daily_2024_2026_clean",
                        market="CN",
                        symbol=str(tks_arr[i]),
                        session_date=str(dts_arr[i]),
                        row_idx=i,
                        col_idx=-1,
                        field="prev_close_for_ret",
                        old_f64=float(pc),
                        new_f64=float(op),
                        flag_code="FLAG_CN_UNADJUSTED_SPLIT_RECONCILED_TO_OPEN",
                        source_proof=f"open/prev_close={ratio:.6f}_outside_[{lo_th:.3f},{hi_th:.3f}]",
                    )
                )
            else:
                ret_rec[i] = (cl / pc) - 1.0

        cn_av_ns = np.array(
            [date_to_utc_ns(parse_strict_iso_date(str(d)), hour=7, minute=0) for d in dts_arr],
            dtype=np.int64,
        )
        cn_mb_tbl = pa.table(
            {
                "session_date": pa.array(dts_arr.tolist(), type=pa.large_string()),
                "avail_ts_ns": pa.array(cn_av_ns, type=pa.int64()),
                "ticker": pa.array(tks_arr.tolist(), type=pa.large_string()),
                "open": pa.array(op_arr, type=pa.float64()),
                "high": pa.array(cdf["high"].to_numpy(dtype=np.float64), type=pa.float64()),
                "low": pa.array(cdf["low"].to_numpy(dtype=np.float64), type=pa.float64()),
                "close": pa.array(cl_arr, type=pa.float64()),
                "volume": pa.array(cdf["volume"].to_numpy(dtype=np.float64), type=pa.float64()),
                "split_factor_causal": pa.array(sf_arr, type=pa.float64()),
                "ret_close_causal_reconciled": pa.array(ret_rec, type=pa.float64()),
            },
            metadata={
                b"v15_data_mode": b"MODE_B_2024PLUS",
                b"repair_id": b"P1-12_CN_MODEB_2024_2026_EXPANSION",
            },
        )
        atomic_write_parquet(
            repairs_dir / "cn_modeB_daily_2024_2026_clean.parquet",
            cn_mb_tbl,
            allowed_root=allowed_root,
        )
        fm8_cn_b = pq.read_table(
            sealed_root
            / "encyclopedia_overlays/modeB_2024plus"
            / "fm8_market_breadth_physics_encyclopedia_CN.parquet",
            columns=["session_date"],
        )
        summary["P1-12_CN_modeB_2024_2026_expansion"] = {
            "before_max_date": str(max(fm8_cn_b["session_date"].to_pylist())),
            "before_sessions": fm8_cn_b.num_rows,
            "after_min_date": str(dts_arr.min()),
            "after_max_date": str(dts_arr.max()),
            "after_sessions": int(cdf["session_date"].nunique()),
            "after_rows": n_cr,
            "distinct_tickers": int(cdf["ticker"].nunique()),
            "unadjusted_splits_reconciled": cn_split_count,
            "delisting_or_ipo_moves_preserved": cn_delist_preserved,
            "split_examples": cn_split_examples,
        }

    # ------------------------------------------------------------------
    # 14. P0-1: US Mode B SP500 2024-2025 expansion (normalize_us_ticker + 2025-01-02 split seam!)
    # ------------------------------------------------------------------
    sp24_p = raw_dir / "us_modeB/sp500-daily-2024.csv"
    sp25_p = raw_dir / "us_modeB/sp500-daily-tickers-2025.csv"
    if sp24_p.exists() and sp25_p.exists():
        d24 = pd.read_csv(sp24_p)
        d25 = pd.read_csv(sp25_p)
        d24["src_year"] = 2024
        d25["src_year"] = 2025
        sp = pd.concat([d24, d25], ignore_index=True)
        sp["ticker"] = sp["ticker"].astype(str).map(normalize_us_ticker)
        sp["date"] = sp["date"].astype(str).str.slice(0, 10)
        sp = sp[sp["date"] >= "2024-01-01"].copy()
        for col in ("open", "high", "low", "close", "volume"):
            sp[col] = pd.to_numeric(sp[col], errors="coerce")
        sp = sp.dropna(subset=["open", "close"]).copy()
        sp = sp[(sp["open"] > 0.0) & (sp["close"] > 0.0)]
        sp = (
            sp.sort_values(["ticker", "date", "src_year"])
            .drop_duplicates(subset=["ticker", "date"], keep="last")
            .reset_index(drop=True)
        )

        n_sp = len(sp)
        stks = sp["ticker"].to_numpy()
        sdts = sp["date"].to_numpy()
        sop = sp["open"].to_numpy(dtype=np.float64)
        scl = sp["close"].to_numpy(dtype=np.float64)
        svl = np.where(
            np.isfinite(sp["volume"].to_numpy(dtype=np.float64)),
            sp["volume"].to_numpy(dtype=np.float64),
            0.0,
        )
        ssf = np.ones(n_sp, dtype=np.float64)
        sret = np.full(n_sp, np.nan, dtype=np.float64)
        sp_seam_reconciled: list[dict[str, Any]] = []
        for i in range(1, n_sp):
            if stks[i] != stks[i - 1]:
                continue
            pc = scl[i - 1]
            op = sop[i]
            cl = scl[i]
            ratio = op / pc
            is_yr_seam = str(sdts[i])[:4] != str(sdts[i - 1])[:4]
            is_reuse = (str(stks[i]), str(sdts[i])) in KNOWN_US_MODEB_TICKER_REUSE_SEAMS
            if (
                (is_yr_seam and (ratio < 0.80 or ratio > 1.25))
                or (ratio <= 0.50 or ratio >= 2.0)
                or is_reuse
            ):
                ssf[i] = ratio
                sret[i] = (cl / op) - 1.0
                overrides["sp500_modeB_split_factors"][(str(stks[i]), str(sdts[i]))] = ratio
                sp_seam_reconciled.append(
                    {
                        "ticker": str(stks[i]),
                        "date": str(sdts[i]),
                        "open_to_prev_close": float(ratio),
                        "raw_ret": float((cl / pc) - 1.0),
                        "reconciled_ret": float(sret[i]),
                    }
                )
                fc = (
                    "FLAG_SP500_MERGER_TICKER_REUSE_RECONCILED"
                    if is_reuse
                    else "FLAG_SP500_SEAM_SPLIT_RECONCILED_TO_OPEN"
                )
                sp_proof = (
                    f"PEAK->DOC_merger_ticker_reuse_open/prev_close={ratio:.6f}"
                    if is_reuse
                    else f"open/prev_close={ratio:.6f}_year_seam={is_yr_seam}"
                )
                ledger_rows.append(
                    _ledger_entry(
                        defect_id="P0-1-split",
                        severity="P1",
                        target="us_modeB_sp500_2024_2025_clean",
                        market="US",
                        symbol=str(stks[i]),
                        session_date=str(sdts[i]),
                        row_idx=i,
                        col_idx=-1,
                        field="prev_close_for_ret",
                        old_f64=float(pc),
                        new_f64=float(op),
                        flag_code=fc,
                        source_proof=sp_proof,
                    )
                )
            else:
                sret[i] = (cl / pc) - 1.0

        sp_av_ns = np.array(
            [date_to_utc_ns(parse_strict_iso_date(str(d)), hour=21, minute=0) for d in sdts],
            dtype=np.int64,
        )
        sp_tbl = pa.table(
            {
                "session_date": pa.array(sdts.tolist(), type=pa.large_string()),
                "avail_ts_ns": pa.array(sp_av_ns, type=pa.int64()),
                "ticker": pa.array(stks.tolist(), type=pa.large_string()),
                "open": pa.array(sop, type=pa.float64()),
                "high": pa.array(sp["high"].to_numpy(dtype=np.float64), type=pa.float64()),
                "low": pa.array(sp["low"].to_numpy(dtype=np.float64), type=pa.float64()),
                "close": pa.array(scl, type=pa.float64()),
                "volume": pa.array(svl, type=pa.float64()),
                "split_seam_factor_causal": pa.array(ssf, type=pa.float64()),
                "ret_close_causal_reconciled": pa.array(sret, type=pa.float64()),
            },
            metadata={
                b"v15_data_mode": b"MODE_B_2024PLUS",
                b"repair_id": b"P0-1_US_MODEB_SP500_EXPANSION",
                b"survivorship_caveat": b"SP500_CONSTITUENTS_MIT_HF",
                b"baseline_tag": b"HOLDOUT_2024_PARTIAL_20TK",
            },
        )
        atomic_write_parquet(
            repairs_dir / "us_modeB_sp500_2024_2025_clean.parquet",
            sp_tbl,
            allowed_root=allowed_root,
        )

        # Compute 2024-01-02 concentration metrics BEFORE vs AFTER
        day0 = sp[sp["date"] == "2024-01-02"]
        dv0 = day0["close"].to_numpy(dtype=np.float64) * day0["volume"].to_numpy(dtype=np.float64)
        dv0 = dv0[np.isfinite(dv0) & (dv0 > 0.0)]
        w0 = np.sort(dv0)[::-1] / float(np.sum(dv0))
        fm8_us_b = pq.read_table(
            sealed_root
            / "encyclopedia_overlays/modeB_2024plus"
            / "fm8_market_breadth_physics_encyclopedia_US.parquet",
            columns=[
                "session_date",
                "n_active_assets",
                "dvol_hhi",
                "dvol_top10_share",
                "dvol_top50_share",
            ],
        )
        b_d0 = [str(x) for x in fm8_us_b["session_date"].to_pylist()].index("2024-01-02")
        summary["P0-1_US_modeB_SP500_expansion"] = {
            "status": "REPAIRED_MODE_B_ONLY",
            "survivorship_caveat": "SP500_CONSTITUENTS_MIT_HF",
            "baseline_tag": "HOLDOUT_2024_PARTIAL_20TK",
            "before_2024_01_02_tickers": int(fm8_us_b["n_active_assets"][b_d0].as_py()),
            "before_2024_01_02_dvol_hhi": float(fm8_us_b["dvol_hhi"][b_d0].as_py()),
            "before_2024_01_02_top10_share": float(fm8_us_b["dvol_top10_share"][b_d0].as_py()),
            "before_2024_01_02_top50_share": float(fm8_us_b["dvol_top50_share"][b_d0].as_py()),
            "after_2024_01_02_tickers": int(len(day0)),
            "after_2024_01_02_dvol_hhi": float(np.sum(w0 * w0)),
            "after_2024_01_02_top10_share": float(np.sum(w0[:10])),
            "after_2024_01_02_top50_share": float(np.sum(w0[:50])),
            "after_total_rows": n_sp,
            "after_distinct_tickers": int(sp["ticker"].nunique()),
            "dot_tickers_normalized": ["BRK-B", "BF-B"],
            "seam_splits_reconciled": sp_seam_reconciled,
            "after_min_date": str(sdts.min()),
            "after_max_date": str(sdts.max()),
            "after_sessions": int(sp["date"].nunique()),
        }

    # Emit master IEEE-754 bit-exact repair ledger
    led_tbl = pa.Table.from_pylist(ledger_rows, schema=REPAIR_LEDGER_SCHEMA)
    atomic_write_parquet(
        repairs_dir / "wave2_repair_ledger.parquet",
        led_tbl,
        allowed_root=allowed_root,
    )
    summary["ledger_total_entries"] = len(ledger_rows)
    atomic_write_bytes(
        repairs_dir / "wave2_repairs_summary.json",
        dumps_strict_json_bytes(summary, indent=2),
        allowed_root=allowed_root,
    )
    return summary, overrides


# ---------------------------------------------------------------------------
# 8. Multi-Modal "Hidden Market Physics" Causal FP64 Overlay Builders (1..6)
# ---------------------------------------------------------------------------

MONTHLY_V14_FRED_IDS: frozenset[str] = frozenset(
    {
        "PALUMUSDM",
        "PBARLUSDM",
        "PCOALAUUSDM",
        "PCOPPUSDM",
        "PIORECRUSDM",
        "PMAIZMTUSDM",
        "PNICKUSDM",
        "PRUBBUSDM",
        "PSOYBUSDM",
        "PSUGAISAUSDM",
        "PWHEAMTUSDM",
        "PZINCUSDM",
        "WPU101707",
        "BSCICP03CNM665S",
        "CSCICP03CNM665S",
        "CCUSMA02CNM618N",
        "CPALTT01CNM657N",
        "INTDSRCNM193N",
        "IRSTCI01CNM156N",
    }
)
# International OECD CLI/MEI & IMF IFS China compendiums (30-90d publication lag — W2A4-P2-01!)
INTERNATIONAL_OECD_IMF_MONTHLY_FRED_IDS: frozenset[str] = frozenset(
    {
        "BSCICP03CNM665S",
        "CSCICP03CNM665S",
        "CCUSMA02CNM618N",
        "CPALTT01CNM657N",
        "INTDSRCNM193N",
        "IRSTCI01CNM156N",
    }
)

WEEKLY_V14_FRED_IDS: frozenset[str] = frozenset({"GASREGW", "ANFCI", "NFCI", "STLFSI4"})


def _load_macro_grid(sealed_root: Path) -> tuple[list[str], np.ndarray]:
    """Load unified Mode A + Mode B macro decision grid (strictly monotonic UTC ns)."""
    ma = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024/macro_curve_credit_cycle_encyclopedia.parquet",
        columns=["decision_date", "avail_ts_ns"],
    )
    mb = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeB_2024plus/macro_curve_credit_cycle_encyclopedia.parquet",
        columns=["decision_date", "avail_ts_ns"],
    )
    dates = [str(x) for x in ma["decision_date"].to_pylist()] + [
        str(x) for x in mb["decision_date"].to_pylist()
    ]
    ts = np.concatenate(
        [
            ma["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
            mb["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
        ]
    )
    return dates, ts


def _put_aligned(
    feats: dict[str, np.ndarray],
    hints: dict[str, np.ndarray],
    name: str,
    grid_ts: np.ndarray,
    dates: Sequence[dt.date],
    native_vals: np.ndarray,
    *,
    bday_lag: int = 1,
    cal_lag_days: int = 0,
    hour_utc: int = 12,
    minute_utc: int = 0,
    max_staleness_days: int = 30,
    to_month_end: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align a native series onto ``grid_ts`` at strict UTC PIT clock & record exact era hints."""
    v, e, _ = _pit_align_dated_series(
        grid_ts,
        dates,
        native_vals,
        bday_lag=bday_lag,
        cal_lag_days=cal_lag_days,
        hour_utc=hour_utc,
        minute_utc=minute_utc,
        max_staleness_days=max_staleness_days,
        to_month_end=to_month_end,
    )
    feats[name] = v
    hints[name] = e
    return v, e


def _align_native_pair(
    d1: Sequence[dt.date],
    v1: np.ndarray,
    d2: Sequence[dt.date],
    v2: np.ndarray,
) -> tuple[list[dt.date], np.ndarray, np.ndarray]:
    """Intersect two sorted native dated series on exact common observation dates."""
    m2 = dict(zip(d2, v2.tolist(), strict=True))
    cd: list[dt.date] = []
    a1: list[float] = []
    a2: list[float] = []
    for d_o, x1 in zip(d1, v1.tolist(), strict=True):
        x2 = m2.get(d_o)
        if x2 is not None and math.isfinite(x1) and math.isfinite(x2):
            cd.append(d_o)
            a1.append(x1)
            a2.append(x2)
    return cd, np.array(a1, dtype=np.float64), np.array(a2, dtype=np.float64)


def _read_v14_fred_series(path: Path) -> tuple[list[dt.date], np.ndarray] | None:
    """Read local ``external_v14/macros_fred/<SID>.parquet`` sorted by date."""
    if not path.exists():
        return None
    tbl = pq.read_table(path, columns=["date", "value"])
    ds_raw = tbl["date"].to_pylist()
    vs_raw = tbl["value"].to_pylist()
    mp: dict[dt.date, float] = {}
    for dr, vr in zip(ds_raw, vs_raw, strict=True):
        d_o = _flex_parse_date(dr)
        fv = _clean_json_num(vr)
        if d_o is not None and math.isfinite(fv):
            mp[d_o] = fv
    if not mp:
        return None
    sd = sorted(mp.keys())
    return sd, np.array([mp[d] for d in sd], dtype=np.float64)


def _build_overlay_1_macro_curves(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 1: Macro yield curves, term premia, Fed/Treasury liquidity, stress, BIS, FRED."""
    dates, g_ts = _load_macro_grid(sealed_root)
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}
    diag: dict[str, Any] = {}

    # 1) Fed Board GSW Nominal NSS (feds200628.csv)
    gsw_cols = [
        "BETA0",
        "BETA1",
        "BETA2",
        "BETA3",
        "SVENY01",
        "SVENY02",
        "SVENY05",
        "SVENY10",
        "SVENY20",
        "SVENY30",
        "SVENF05",
        "SVENF10",
        "SVEN1F01",
        "SVEN1F04",
        "SVEN1F09",
    ]
    gsw = _read_fed_nss_csv(raw_dir / "macro/feds200628.csv", gsw_cols)
    for col, nm in (
        ("BETA0", "w2_gsw_beta0_level"),
        ("BETA1", "w2_gsw_beta1_slope"),
        ("BETA2", "w2_gsw_beta2_curv1"),
        ("BETA3", "w2_gsw_beta3_curv2"),
        ("SVENY01", "w2_gsw_sveny01"),
        ("SVENY02", "w2_gsw_sveny02"),
        ("SVENY05", "w2_gsw_sveny05"),
        ("SVENY10", "w2_gsw_sveny10"),
        ("SVENY20", "w2_gsw_sveny20"),
        ("SVENY30", "w2_gsw_sveny30"),
        ("SVENF05", "w2_gsw_svenf05"),
        ("SVENF10", "w2_gsw_svenf10"),
        ("SVEN1F01", "w2_gsw_fwd1y1y"),
        ("SVEN1F04", "w2_gsw_fwd1y4y"),
        ("SVEN1F09", "w2_gsw_fwd1y9y"),
    ):
        if col not in gsw:
            continue
        sd, sv = gsw[col]
        # Weekly Fed research batch (max_obs lag ~6 bdays): bday_lag=7, max_staleness_days=30
        _put_aligned(feats, hints, nm, g_ts, sd, sv, bday_lag=7, hour_utc=12, max_staleness_days=30)
        if col in ("BETA0", "BETA1", "BETA2", "SVENY02", "SVENY10", "SVENY30"):
            _put_aligned(
                feats,
                hints,
                f"{nm}_chg21d",
                g_ts,
                sd,
                causal_diff(sv, 21),
                bday_lag=7,
                hour_utc=12,
                max_staleness_days=30,
            )
            _put_aligned(
                feats,
                hints,
                f"{nm}_z252",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 252),
                bday_lag=7,
                hour_utc=12,
                max_staleness_days=30,
            )
    if {"SVENY02", "SVENY05", "SVENY10"}.issubset(gsw):
        cd, y10, y2 = _align_native_pair(*gsw["SVENY10"], *gsw["SVENY02"])
        sp10_2 = y10 - y2
        _put_aligned(
            feats,
            hints,
            "w2_gsw_slope_10_2",
            g_ts,
            cd,
            sp10_2,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
        _put_aligned(
            feats,
            hints,
            "w2_gsw_slope_10_2_chg21d",
            g_ts,
            cd,
            causal_diff(sp10_2, 21),
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
        cd_b, y5, sp_sum = _align_native_pair(*gsw["SVENY05"], cd, y10 + y2)
        bfly = 2.0 * y5 - sp_sum
        _put_aligned(
            feats,
            hints,
            "w2_gsw_bfly_2_5_10",
            g_ts,
            cd_b,
            bfly,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
        _put_aligned(
            feats,
            hints,
            "w2_gsw_bfly_2_5_10_z252",
            g_ts,
            cd_b,
            causal_rolling_zscore(bfly, 252),
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
    if {"SVENY30", "SVENY05"}.issubset(gsw):
        cd, y30, y5 = _align_native_pair(*gsw["SVENY30"], *gsw["SVENY05"])
        _put_aligned(
            feats,
            hints,
            "w2_gsw_slope_30_5",
            g_ts,
            cd,
            y30 - y5,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
    if {"SVEN1F09", "SVEN1F01"}.issubset(gsw):
        cd, f9, f1 = _align_native_pair(*gsw["SVEN1F09"], *gsw["SVEN1F01"])
        _put_aligned(
            feats,
            hints,
            "w2_gsw_fwd_slope_9_1",
            g_ts,
            cd,
            f9 - f1,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )

    # 2) Fed Board TIPS Real & Breakeven NSS (feds200805.csv) — exact BKEVEN5F05!
    tips_cols = [
        "TIPSY02",
        "TIPSY05",
        "TIPSY10",
        "TIPSY20",
        "BKEVEN02",
        "BKEVEN05",
        "BKEVEN10",
        "BKEVEN20",
        "BKEVEN5F05",
        "TIPSF05",
        "TIPSF10",
    ]
    tips = _read_fed_nss_csv(raw_dir / "macro/feds200805.csv", tips_cols)
    for col in tips_cols:
        if col not in tips:
            continue
        nm = f"w2_tips_{col.lower()}"
        sd, sv = tips[col]
        _put_aligned(feats, hints, nm, g_ts, sd, sv, bday_lag=7, hour_utc=12, max_staleness_days=30)
        if col in ("TIPSY05", "TIPSY10", "BKEVEN05", "BKEVEN10", "BKEVEN5F05"):
            _put_aligned(
                feats,
                hints,
                f"{nm}_chg21d",
                g_ts,
                sd,
                causal_diff(sv, 21),
                bday_lag=7,
                hour_utc=12,
                max_staleness_days=30,
            )
            _put_aligned(
                feats,
                hints,
                f"{nm}_z252",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 252),
                bday_lag=7,
                hour_utc=12,
                max_staleness_days=30,
            )
    if {"TIPSY10", "TIPSY02"}.issubset(tips):
        cd, r10, r2 = _align_native_pair(*tips["TIPSY10"], *tips["TIPSY02"])
        _put_aligned(
            feats,
            hints,
            "w2_tips_real_slope_10_2",
            g_ts,
            cd,
            r10 - r2,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )
    if {"BKEVEN10", "BKEVEN02"}.issubset(tips):
        cd, b10, b2 = _align_native_pair(*tips["BKEVEN10"], *tips["BKEVEN02"])
        _put_aligned(
            feats,
            hints,
            "w2_tips_bkeven_slope_10_2",
            g_ts,
            cd,
            b10 - b2,
            bday_lag=7,
            hour_utc=12,
            max_staleness_days=30,
        )

    # Concordance diagnostic against Treasury Par/Real CSVs (2024..2026) & Fed H.15
    tr_par_rows = 0
    tr_real_rows = 0
    par_10_map: dict[dt.date, float] = {}
    for yr in (2024, 2025, 2026):
        pp = raw_dir / f"macro/treasury_par_{yr}.csv"
        if pp.exists():
            tdf = pd.read_csv(pp, dtype=str)
            tr_par_rows += len(tdf)
            if "Date" in tdf.columns and "10 Yr" in tdf.columns:
                for dr, vr in zip(tdf["Date"].tolist(), tdf["10 Yr"].tolist(), strict=True):
                    do, fv = _flex_parse_date(dr), _clean_json_num(vr)
                    if do is not None and math.isfinite(fv):
                        par_10_map[do] = fv
        rp = raw_dir / f"macro/treasury_real_{yr}.csv"
        if rp.exists():
            tr_real_rows += len(pd.read_csv(rp, dtype=str))
    gsw_10_map = (
        dict(zip(gsw["SVENY10"][0], gsw["SVENY10"][1], strict=True)) if "SVENY10" in gsw else {}
    )
    common_d = sorted(set(par_10_map).intersection(gsw_10_map))
    h15_p = raw_dir / "macro/fed_h15_recent.csv"
    diag["treasury_par_real_h15_concordance"] = {
        "treasury_par_rows_2024_2026": tr_par_rows,
        "treasury_real_rows_2024_2026": tr_real_rows,
        "fed_h15_exists": h15_p.exists(),
        "par10_vs_gsw_sveny10_overlap_days": len(common_d),
        "par10_vs_gsw_sveny10_median_abs_diff_pct": (
            float(np.median([abs(par_10_map[d] - gsw_10_map[d]) for d in common_d]))
            if common_d
            else None
        ),
    }

    # 3) NY Fed ACM Term Premia (ACMTermPremium.xls)
    acm_df = _read_excel_resilient(raw_dir / "macro/ACMTermPremium.xls", sheet_name="ACM Daily")
    if acm_df is not None and "DATE" in acm_df.columns:
        acm_dates = [_flex_parse_date(x) for x in acm_df["DATE"].tolist()]
        acm_ser: dict[str, tuple[list[dt.date], np.ndarray]] = {}
        for col in ("ACMTP01", "ACMTP02", "ACMTP05", "ACMTP10", "ACMY02", "ACMY10", "ACMRNY10"):
            if col not in acm_df.columns:
                continue
            mp: dict[dt.date, float] = {}
            for do, rv in zip(acm_dates, acm_df[col].tolist(), strict=True):
                fv = _clean_json_num(rv)
                if do is not None and math.isfinite(fv):
                    mp[do] = fv
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                acm_ser[col] = (sd, sv)
                nm = f"w2_acm_{col.lower()}"
                _put_aligned(feats, hints, nm, g_ts, sd, sv, bday_lag=2, max_staleness_days=20)
                if col in ("ACMTP02", "ACMTP10"):
                    _put_aligned(
                        feats,
                        hints,
                        f"{nm}_chg21d",
                        g_ts,
                        sd,
                        causal_diff(sv, 21),
                        bday_lag=2,
                        max_staleness_days=20,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"{nm}_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(sv, 252),
                        bday_lag=2,
                        max_staleness_days=20,
                    )
        if {"ACMTP10", "ACMTP02"}.issubset(acm_ser):
            cd, t10, t2 = _align_native_pair(*acm_ser["ACMTP10"], *acm_ser["ACMTP02"])
            _put_aligned(
                feats,
                hints,
                "w2_acm_tp_slope_10_2",
                g_ts,
                cd,
                t10 - t2,
                bday_lag=2,
                max_staleness_days=20,
            )

    # 4) NY Fed Reference Rates (SOFR/EFFR/OBFR), RRP, and SOMA!
    ny_rates: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    for rk in ("sofr", "effr", "obfr"):
        rp = raw_dir / f"macro/nyfed_{rk}.json"
        if not rp.exists():
            continue
        obj = loads_strict_json(rp.read_text(encoding="utf-8"))
        mp_r: dict[dt.date, float] = {}
        mp_sp: dict[dt.date, float] = {}
        mp_v: dict[dt.date, float] = {}
        for rec in obj.get("refRates", []):
            do = _flex_parse_date(rec.get("effectiveDate"))
            if do is None:
                continue
            rt = _clean_json_num(rec.get("percentRate"))
            p1 = _clean_json_num(rec.get("percentPercentile1"))
            p99 = _clean_json_num(rec.get("percentPercentile99"))
            vl = _clean_json_num(rec.get("volumeInBillions"))
            if math.isfinite(rt):
                mp_r[do] = rt
            if math.isfinite(p1) and math.isfinite(p99):
                mp_sp[do] = (p99 - p1) * 100.0  # bps dispersion
            if math.isfinite(vl) and vl > 0.0:
                mp_v[do] = math.log1p(vl)
        if mp_r:
            sd = sorted(mp_r.keys())
            sv = np.array([mp_r[d] for d in sd], dtype=np.float64)
            ny_rates[rk] = (sd, sv)
            _put_aligned(
                feats,
                hints,
                f"w2_nyfed_{rk}_rate",
                g_ts,
                sd,
                sv,
                bday_lag=1,
                hour_utc=13,
                minute_utc=0,
                max_staleness_days=15,
            )
        if mp_sp:
            sd = sorted(mp_sp.keys())
            _put_aligned(
                feats,
                hints,
                f"w2_nyfed_{rk}_p99_p1_bps",
                g_ts,
                sd,
                np.array([mp_sp[d] for d in sd]),
                bday_lag=1,
                hour_utc=13,
                minute_utc=0,
                max_staleness_days=15,
            )
        if mp_v:
            sd = sorted(mp_v.keys())
            _put_aligned(
                feats,
                hints,
                f"w2_nyfed_{rk}_log_vol_bn",
                g_ts,
                sd,
                np.array([mp_v[d] for d in sd]),
                bday_lag=1,
                hour_utc=13,
                minute_utc=0,
                max_staleness_days=15,
            )
    if {"sofr", "effr"}.issubset(ny_rates):
        cd, sf, ef = _align_native_pair(*ny_rates["sofr"], *ny_rates["effr"])
        _put_aligned(
            feats,
            hints,
            "w2_nyfed_sofr_minus_effr_bps",
            g_ts,
            cd,
            (sf - ef) * 100.0,
            bday_lag=1,
            hour_utc=13,
            minute_utc=0,
            max_staleness_days=15,
        )
    if {"effr", "obfr"}.issubset(ny_rates):
        cd, ef, ob = _align_native_pair(*ny_rates["effr"], *ny_rates["obfr"])
        _put_aligned(
            feats,
            hints,
            "w2_nyfed_effr_minus_obfr_bps",
            g_ts,
            cd,
            (ef - ob) * 100.0,
            bday_lag=1,
            hour_utc=13,
            minute_utc=0,
            max_staleness_days=15,
        )

    rrp_p = raw_dir / "macro/nyfed_rrp.json"
    if rrp_p.exists():
        obj = loads_strict_json(rrp_p.read_text(encoding="utf-8"))
        mp_amt: dict[dt.date, float] = {}
        mp_cp: dict[dt.date, float] = {}
        for rec in obj.get("repo", {}).get("operations", []):
            do = _flex_parse_date(rec.get("operationDate"))
            if do is None:
                continue
            amt = _clean_json_num(rec.get("totalAmtAccepted"))
            cp = _clean_json_num(rec.get("acceptedCpty"))
            if math.isfinite(amt):
                mp_amt[do] = amt / 1e9  # USD billions
            if math.isfinite(cp):
                mp_cp[do] = cp
        if mp_amt:
            sd = sorted(mp_amt.keys())
            sv = np.array([mp_amt[d] for d in sd], dtype=np.float64)
            _put_aligned(feats, hints, "w2_nyfed_rrp_bn", g_ts, sd, sv, max_staleness_days=15)
        if mp_cp:
            sd = sorted(mp_cp.keys())
            _put_aligned(
                feats,
                hints,
                "w2_nyfed_rrp_cpty",
                g_ts,
                sd,
                np.array([mp_cp[d] for d in sd]),
                max_staleness_days=15,
            )

    # NY Fed SOMA weekly holdings (P2 wiring — 1,222 weekly rows through 2026-12!)
    soma_p = raw_dir / "macro/nyfed_soma.json"
    if soma_p.exists():
        obj = loads_strict_json(soma_p.read_text(encoding="utf-8"))
        sm_tot: dict[dt.date, float] = {}
        sm_bill: dict[dt.date, float] = {}
        sm_mbs: dict[dt.date, float] = {}
        sm_tips: dict[dt.date, float] = {}
        for rec in obj.get("soma", {}).get("summary", []):
            do = _flex_parse_date(rec.get("asOfDate"))
            tot = _clean_json_num(rec.get("total"))
            if do is None or not (math.isfinite(tot) and tot > 0.0):
                continue
            sm_tot[do] = tot / 1e12  # USD trillions
            bl = _clean_json_num(rec.get("bills"))
            mb = _clean_json_num(rec.get("mbs"))
            tp = _clean_json_num(rec.get("tips"))
            if math.isfinite(bl):
                sm_bill[do] = bl / tot
            if math.isfinite(mb):
                sm_mbs[do] = mb / tot
            if math.isfinite(tp):
                sm_tips[do] = tp / tot
        if sm_tot:
            sd = sorted(sm_tot.keys())
            sv = np.array([sm_tot[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats, hints, "w2_soma_total_tn", g_ts, sd, sv, bday_lag=2, max_staleness_days=25
            )
            _put_aligned(
                feats,
                hints,
                "w2_soma_total_yoy_pct",
                g_ts,
                sd,
                causal_pct_return(sv, 52) * 100.0,
                bday_lag=2,
                max_staleness_days=25,
            )
        for nm, mp in (
            ("w2_soma_bill_share", sm_bill),
            ("w2_soma_mbs_share", sm_mbs),
            ("w2_soma_tips_share", sm_tips),
        ):
            if mp:
                sd = sorted(mp.keys())
                _put_aligned(
                    feats,
                    hints,
                    nm,
                    g_ts,
                    sd,
                    np.array([mp[d] for d in sd]),
                    bday_lag=2,
                    max_staleness_days=25,
                )

    # 5) US Treasury Debt to the Penny + TGA DTS (BOTH pages p1 & p2, literal "null" rejected!)
    debt_p = raw_dir / "macro/treasury_debt.json"
    if debt_p.exists():
        obj = loads_strict_json(debt_p.read_text(encoding="utf-8"))
        mp_d: dict[dt.date, float] = {}
        for rec in obj.get("data", []):
            do = _flex_parse_date(rec.get("record_date"))
            fv = _clean_json_num(rec.get("tot_pub_debt_out_amt"))
            if do is not None and math.isfinite(fv) and fv > 0.0:
                mp_d[do] = fv / 1e12
        if mp_d:
            sd = sorted(mp_d.keys())
            sv = np.array([mp_d[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats, hints, "w2_ust_debt_tn", g_ts, sd, sv, bday_lag=2, max_staleness_days=15
            )
            _put_aligned(
                feats,
                hints,
                "w2_ust_debt_yoy_pct",
                g_ts,
                sd,
                causal_pct_return(sv, 252) * 100.0,
                bday_lag=2,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_ust_debt_chg21d_pct",
                g_ts,
                sd,
                causal_pct_return(sv, 21) * 100.0,
                bday_lag=2,
                max_staleness_days=15,
            )

    tga_mp: dict[dt.date, float] = {}
    tga_prio: dict[dt.date, int] = {}
    tga_rows_loaded = 0
    for tp in (raw_dir / "macro/treasury_tga.json", raw_dir / "macro/treasury_tga_p2.json"):
        if not tp.exists():
            continue
        obj = loads_strict_json(tp.read_text(encoding="utf-8"))
        for rec in obj.get("data", []):
            tga_rows_loaded += 1
            acct = str(rec.get("account_type", ""))
            is_close = "TGA) Closing Balance" in acct
            # Include 2021-10-01..2022-04-15 DTS label (136 cached rows — W2A2-P1-03 fix!)
            is_mid = acct == "Treasury General Account (TGA)"
            is_legacy = acct == "Federal Reserve Account"
            if not (is_close or is_mid or is_legacy):
                continue
            prio = 2 if is_close else (1 if is_mid else 0)
            do = _flex_parse_date(rec.get("record_date"))
            if do is None:
                continue
            # Reject literal "null" in close_today_bal post-2022-04 -> fallback to open_today_bal!
            val = _clean_json_num(rec.get("close_today_bal"))
            if not math.isfinite(val):
                val = _clean_json_num(rec.get("open_today_bal"))
            if math.isfinite(val) and val >= 0.0:
                if do not in tga_prio or prio >= tga_prio[do]:
                    tga_mp[do] = val / 1000.0  # millions -> USD billions
                    tga_prio[do] = prio
    if tga_mp:
        sd = sorted(tga_mp.keys())
        sv = np.array([tga_mp[d] for d in sd], dtype=np.float64)
        _put_aligned(
            feats, hints, "w2_tga_balance_bn", g_ts, sd, sv, bday_lag=2, max_staleness_days=15
        )
        _put_aligned(
            feats,
            hints,
            "w2_tga_chg21d_bn",
            g_ts,
            sd,
            causal_diff(sv, 21),
            bday_lag=2,
            max_staleness_days=15,
        )
        _put_aligned(
            feats,
            hints,
            "w2_tga_z252",
            g_ts,
            sd,
            causal_rolling_zscore(sv, 252),
            bday_lag=2,
            max_staleness_days=15,
        )
        diag["tga_rows_loaded"] = tga_rows_loaded
        diag["tga_max_date"] = str(sd[-1])

    # 6) OFR Financial Stress Index
    ofr_p = raw_dir / "macro/ofr_fsi.csv"
    if ofr_p.exists():
        odf = pd.read_csv(ofr_p, dtype=str)
        o_dates = [_flex_parse_date(x) for x in odf["Date"].tolist()]
        for col, nm in (
            ("OFR FSI", "w2_ofr_fsi"),
            ("Credit", "w2_ofr_fsi_credit"),
            ("Equity valuation", "w2_ofr_fsi_eqval"),
            ("Safe assets", "w2_ofr_fsi_safe"),
            ("Funding", "w2_ofr_fsi_funding"),
            ("Volatility", "w2_ofr_fsi_vol"),
            ("United States", "w2_ofr_fsi_us"),
            ("Other advanced economies", "w2_ofr_fsi_adv"),
            ("Emerging markets", "w2_ofr_fsi_em"),
        ):
            if col not in odf.columns:
                continue
            mp = {
                do: _clean_json_num(rv)
                for do, rv in zip(o_dates, odf[col].tolist(), strict=True)
                if do is not None and math.isfinite(_clean_json_num(rv))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                _put_aligned(feats, hints, nm, g_ts, sd, sv, bday_lag=3, max_staleness_days=20)
                if col == "OFR FSI":
                    _put_aligned(
                        feats,
                        hints,
                        "w2_ofr_fsi_chg21d",
                        g_ts,
                        sd,
                        causal_diff(sv, 21),
                        bday_lag=3,
                        max_staleness_days=20,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        "w2_ofr_fsi_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(sv, 252),
                        bday_lag=3,
                        max_staleness_days=20,
                    )

    # 7) Policy & Geopolitical Text (Daily EPU, Daily GPR, Historical Monthly GPR)
    epu_p = raw_dir / "macro/All_Daily_Policy_Data.csv"
    if epu_p.exists():
        edf = pd.read_csv(epu_p)
        mp_e: dict[dt.date, float] = {}
        for r in edf.itertuples(index=False):
            try:
                do = dt.date(int(r.year), int(r.month), int(r.day))
            except ValueError:
                continue
            fv = _clean_json_num(r.daily_policy_index)
            if math.isfinite(fv) and fv >= 0.0:
                mp_e[do] = fv
        if mp_e:
            sd = sorted(mp_e.keys())
            sv = np.log1p(np.array([mp_e[d] for d in sd], dtype=np.float64))
            _put_aligned(feats, hints, "w2_epu_us_log1p", g_ts, sd, sv, max_staleness_days=15)
            _put_aligned(
                feats,
                hints,
                "w2_epu_us_ma21_log",
                g_ts,
                sd,
                causal_rolling_mean(sv, 21),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_epu_us_z252",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 252),
                max_staleness_days=15,
            )

    gprd_df = _read_excel_resilient(raw_dir / "macro/data_gpr_daily_recent.xls")
    if gprd_df is not None and "DAY" in gprd_df.columns:
        gd_list = [_flex_parse_date(x) for x in gprd_df["DAY"].tolist()]
        gp_ser: dict[str, tuple[list[dt.date], np.ndarray]] = {}
        for col, nm in (
            ("GPRD", "w2_gprd_log1p"),
            ("GPRD_ACT", "w2_gprd_act_log1p"),
            ("GPRD_THREAT", "w2_gprd_threat_log1p"),
        ):
            if col not in gprd_df.columns:
                continue
            mp = {
                do: math.log1p(max(0.0, _clean_json_num(rv)))
                for do, rv in zip(gd_list, gprd_df[col].tolist(), strict=True)
                if do is not None and math.isfinite(_clean_json_num(rv))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                gp_ser[col] = (sd, sv)
                _put_aligned(feats, hints, nm, g_ts, sd, sv, bday_lag=4, max_staleness_days=25)
                if col == "GPRD":
                    _put_aligned(
                        feats,
                        hints,
                        "w2_gprd_ma21_log",
                        g_ts,
                        sd,
                        causal_rolling_mean(sv, 21),
                        bday_lag=4,
                        max_staleness_days=25,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        "w2_gprd_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(sv, 252),
                        bday_lag=4,
                        max_staleness_days=25,
                    )
        if {"GPRD_THREAT", "GPRD_ACT"}.issubset(gp_ser):
            cd, th, ac = _align_native_pair(*gp_ser["GPRD_THREAT"], *gp_ser["GPRD_ACT"])
            _put_aligned(
                feats,
                hints,
                "w2_gprd_threat_minus_act",
                g_ts,
                cd,
                th - ac,
                bday_lag=4,
                max_staleness_days=25,
            )

    gprm_df = _read_excel_resilient(raw_dir / "macro/data_gpr_export.xls")
    if gprm_df is not None and "month" in gprm_df.columns:
        gm_list = [_flex_parse_date(x) for x in gprm_df["month"].tolist()]
        for col, nm in (
            ("GPRH", "w2_gprh_hist_log1p"),
            ("GPRHT", "w2_gprht_hist_log1p"),
            ("GPRHA", "w2_gprha_hist_log1p"),
        ):
            if col not in gprm_df.columns:
                continue
            mp = {
                month_end_date(do.year, do.month): math.log1p(max(0.0, _clean_json_num(rv)))
                for do, rv in zip(gm_list, gprm_df[col].tolist(), strict=True)
                if do is not None and math.isfinite(_clean_json_num(rv))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    nm,
                    g_ts,
                    sd,
                    sv,
                    bday_lag=0,
                    cal_lag_days=10,
                    max_staleness_days=75,
                )
                if col == "GPRH":
                    _put_aligned(
                        feats,
                        hints,
                        "w2_gprh_hist_z60m",
                        g_ts,
                        sd,
                        causal_rolling_zscore(sv, 60),
                        bday_lag=0,
                        cal_lag_days=10,
                        max_staleness_days=75,
                    )

    # 8) NY Fed GSCPI (OLE2 .xls named .xlsx!)
    gscpi_df = _read_excel_resilient(raw_dir / "macro/gscpi_data.xlsx", header=None)
    if gscpi_df is not None and gscpi_df.shape[1] >= 2:
        mp_g: dict[dt.date, float] = {}
        for r in gscpi_df.itertuples(index=False, name=None):
            do = _flex_parse_date(r[0])
            fv = _clean_json_num(r[1])
            if do is not None and math.isfinite(fv):
                mp_g[month_end_date(do.year, do.month)] = fv
        if mp_g:
            sd = sorted(mp_g.keys())
            sv = np.array([mp_g[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats, hints, "w2_nyfed_gscpi", g_ts, sd, sv, bday_lag=10, max_staleness_days=75
            )
            _put_aligned(
                feats,
                hints,
                "w2_nyfed_gscpi_chg3m",
                g_ts,
                sd,
                causal_diff(sv, 3),
                bday_lag=10,
                max_staleness_days=75,
            )

    # 9) Incremental Shiller features (col 14 TR CAPE, col 16 official ECY * 100!)
    sh = _parse_shiller_ie_data(raw_dir / "macro/ie_data.xls")
    if "tr_cape" in sh:
        sd, sv = sh["tr_cape"]
        _put_aligned(
            feats,
            hints,
            "w2_shiller_tr_cape",
            g_ts,
            sd,
            sv,
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
        _put_aligned(
            feats,
            hints,
            "w2_shiller_tr_cape_chg12m",
            g_ts,
            sd,
            causal_pct_return(sv, 12),
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
        _put_aligned(
            feats,
            hints,
            "w2_shiller_tr_cape_z60m",
            g_ts,
            sd,
            causal_rolling_zscore(sv, 60),
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
    if {"tr_cape", "cape"}.issubset(sh):
        cd, trc, cp = _align_native_pair(*sh["tr_cape"], *sh["cape"])
        _put_aligned(
            feats,
            hints,
            "w2_shiller_tr_minus_cape",
            g_ts,
            cd,
            trc - cp,
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
    if "ecy_official_pct" in sh:
        sd, sv = sh["ecy_official_pct"]
        _put_aligned(
            feats,
            hints,
            "w2_shiller_ecy_official_pct",
            g_ts,
            sd,
            sv,
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
        _put_aligned(
            feats,
            hints,
            "w2_shiller_ecy_chg12m",
            g_ts,
            sd,
            causal_diff(sv, 12),
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
    if "real_earn" in sh:
        sd, sv = sh["real_earn"]
        _put_aligned(
            feats,
            hints,
            "w2_shiller_real_earn_yoy",
            g_ts,
            sd,
            causal_log_return(sv, 12),
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )
    if "real_div" in sh:
        sd, sv = sh["real_div"]
        _put_aligned(
            feats,
            hints,
            "w2_shiller_real_div_yoy",
            g_ts,
            sd,
            causal_log_return(sv, 12),
            bday_lag=0,
            cal_lag_days=120,
            max_staleness_days=240,
        )

    # 10) Gold (DataHub 1833..2026-11) & World Bank CMO Pink Sheet
    dh_p = raw_dir / "macro/datahub_gold_monthly.csv"
    if dh_p.exists():
        ddf = pd.read_csv(dh_p, dtype=str)
        mp_au: dict[dt.date, float] = {}
        for r in ddf.itertuples(index=False, name=None):
            if len(r) < 2:
                continue
            do, fv = _flex_parse_date(r[0]), _clean_json_num(r[1])
            if do is not None and math.isfinite(fv) and fv > 0.0:
                mp_au[month_end_date(do.year, do.month)] = fv
        if mp_au:
            sd = sorted(mp_au.keys())
            sv = np.array([mp_au[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                "w2_gold_dh_log_px",
                g_ts,
                sd,
                np.log(sv),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )
            _put_aligned(
                feats,
                hints,
                "w2_gold_dh_ret1m",
                g_ts,
                sd,
                causal_log_return(sv, 1),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )
            _put_aligned(
                feats,
                hints,
                "w2_gold_dh_ret6m",
                g_ts,
                sd,
                causal_log_return(sv, 6),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )
            _put_aligned(
                feats,
                hints,
                "w2_gold_dh_z60m",
                g_ts,
                sd,
                causal_rolling_zscore(np.log(sv), 60),
                bday_lag=0,
                cal_lag_days=10,
                max_staleness_days=75,
            )

    wb_df = _read_excel_resilient(
        raw_dir / "macro/CMO-Historical-Data-Monthly.xlsx",
        sheet_name="Monthly Prices",
        header=None,
        skiprows=4,
    )
    if wb_df is not None and len(wb_df) > 10:
        hdrs = [str(x).strip() for x in wb_df.iloc[0].tolist()]
        wb_targets = {
            "Crude oil, Brent": "brent",
            "Coal, Australian": "coal_au",
            "Natural gas, US": "ng_us",
            "Natural gas, Europe": "ng_eu",
            "Wheat, US SRW": "wheat",
            "Maize": "maize",
            "Soybeans": "soybeans",
            "Aluminum": "alum",
            "Iron ore, cfr spot": "iron_ore",
            "Copper": "copper",
            "Nickel": "nickel",
            "Zinc": "zinc",
            "Silver": "silver",
            "Platinum": "platinum",
        }
        body = wb_df.iloc[2:]
        wb_dates = [_flex_parse_date(x) for x in body.iloc[:, 0].tolist()]
        for h_match, short in wb_targets.items():
            idx_hits = [i for i, h in enumerate(hdrs) if h == h_match]
            if not idx_hits:
                continue
            ci = idx_hits[0]
            mp = {
                month_end_date(do.year, do.month): _clean_json_num(rv)
                for do, rv in zip(wb_dates, body.iloc[:, ci].tolist(), strict=True)
                if do is not None
                and math.isfinite(_clean_json_num(rv))
                and _clean_json_num(rv) > 0.0
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_wbcmo_{short}_ret12m",
                    g_ts,
                    sd,
                    causal_log_return(sv, 12),
                    bday_lag=0,
                    cal_lag_days=10,
                    max_staleness_days=75,
                )
                _put_aligned(
                    feats,
                    hints,
                    f"w2_wbcmo_{short}_ret3m",
                    g_ts,
                    sd,
                    causal_log_return(sv, 3),
                    bday_lag=0,
                    cal_lag_days=10,
                    max_staleness_days=75,
                )

    # 11) Global ECB €STR & FX + BIS Total Credit-to-GDP
    estr_p = raw_dir / "macro/ecb_estr.csv"
    if estr_p.exists():
        edf = pd.read_csv(estr_p, dtype=str)
        if {"TIME_PERIOD", "OBS_VALUE"}.issubset(edf.columns):
            mp = {
                do: _clean_json_num(rv)
                for do, rv in zip(
                    (_flex_parse_date(x) for x in edf["TIME_PERIOD"].tolist()),
                    edf["OBS_VALUE"].tolist(),
                    strict=True,
                )
                if do is not None and math.isfinite(_clean_json_num(rv))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                _put_aligned(feats, hints, "w2_ecb_estr_rate", g_ts, sd, sv, max_staleness_days=15)
                if "sofr" in ny_rates:
                    cd, sf, es = _align_native_pair(*ny_rates["sofr"], sd, sv)
                    _put_aligned(
                        feats,
                        hints,
                        "w2_sofr_minus_estr_pct",
                        g_ts,
                        cd,
                        sf - es,
                        bday_lag=1,
                        hour_utc=13,
                        minute_utc=0,
                        max_staleness_days=15,
                    )

    fx_p = raw_dir / "macro/ecb_exr_fx.csv"
    if fx_p.exists():
        fdf = pd.read_csv(fx_p, dtype=str)
        if {"CURRENCY", "TIME_PERIOD", "OBS_VALUE"}.issubset(fdf.columns):
            for ccy in ("USD", "CNY", "JPY", "GBP", "CHF"):
                sub = fdf[fdf["CURRENCY"] == ccy]
                mp = {
                    do: _clean_json_num(rv)
                    for do, rv in zip(
                        (_flex_parse_date(x) for x in sub["TIME_PERIOD"].tolist()),
                        sub["OBS_VALUE"].tolist(),
                        strict=True,
                    )
                    if do is not None
                    and math.isfinite(_clean_json_num(rv))
                    and _clean_json_num(rv) > 0.0
                }
                if mp:
                    sd = sorted(mp.keys())
                    sv = np.array([mp[d] for d in sd], dtype=np.float64)
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_ecb_eur{ccy.lower()}_ret21d",
                        g_ts,
                        sd,
                        causal_log_return(sv, 21),
                        max_staleness_days=15,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_ecb_eur{ccy.lower()}_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(np.log(sv), 252),
                        max_staleness_days=15,
                    )

    # BIS Total Credit (WS_TC empirical server lag 163d -> cal_lag_days=180! W2A3-P0-01)
    bis_map = _parse_bis_ws_tc_zip(raw_dir / "macro/WS_TC_csv_col.zip")
    for bkey, (sd, sv) in sorted(bis_map.items()):
        _put_aligned(
            feats,
            hints,
            f"w2_bis_cred_{bkey}_gdp",
            g_ts,
            sd,
            sv,
            bday_lag=0,
            cal_lag_days=180,
            max_staleness_days=300,
        )
        _put_aligned(
            feats,
            hints,
            f"w2_bis_cred_{bkey}_yoy",
            g_ts,
            sd,
            causal_diff(sv, 4),
            bday_lag=0,
            cal_lag_days=180,
            max_staleness_days=300,
        )

    # 12) Local external_v14/macros_fred/ unwired series (STRICT month_end + 35d on ALL monthly!)
    fred_dir = v14_dir / "macros_fred"
    fred_skip_already_w1 = {
        "DAAA",
        "DBAA",
        "DCOILBRENTEU",
        "DCOILWTICO",
        "DEXCHUS",
        "DEXJPUS",
        "DEXUSEU",
        "DFII10",
        "DGS1",
        "DGS20",
        "DGS5",
        "DHHNGSP",
        "DTWEXBGS",
        "NFCI",
        "PCOPPUSDM",
        "SOFR",
        "STLFSI4",
    }
    if fred_dir.exists():
        for fp in sorted(fred_dir.glob("*.parquet")):
            sid = fp.stem
            if sid in fred_skip_already_w1:
                continue
            parsed_s = _read_v14_fred_series(fp)
            if parsed_s is None:
                continue
            sd, sv = parsed_s
            sl = sid.lower()
            if sid in MONTHLY_V14_FRED_IDS:
                # CRITICAL P0-4 / W2A4-P2-01: fast US/commodity = month_end + 35d;
                # international OECD CLI/MEI & IMF IFS China = month_end + 90d!
                is_intl = sid in INTERNATIONAL_OECD_IMF_MONTHLY_FRED_IDS
                m_lag = 90 if is_intl else 35
                m_stale = 140 if is_intl else 110
                is_pos = bool(np.all(sv > 0.0)) and not sid.startswith(
                    ("CPALTT", "INTDSR", "IRSTCI")
                )
                trans = causal_log_return(sv, 12) if is_pos else causal_diff(sv, 12)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_fred_{sl}_lvl",
                    g_ts,
                    sd,
                    sv,
                    bday_lag=0,
                    cal_lag_days=m_lag,
                    max_staleness_days=m_stale,
                    to_month_end=True,
                )
                _put_aligned(
                    feats,
                    hints,
                    f"w2_fred_{sl}_yoy",
                    g_ts,
                    sd,
                    trans,
                    bday_lag=0,
                    cal_lag_days=m_lag,
                    max_staleness_days=m_stale,
                    to_month_end=True,
                )
            elif sid in WEEKLY_V14_FRED_IDS:
                _put_aligned(
                    feats,
                    hints,
                    f"w2_fred_{sl}_lvl",
                    g_ts,
                    sd,
                    sv,
                    bday_lag=0,
                    cal_lag_days=7,
                    max_staleness_days=30,
                )
                _put_aligned(
                    feats,
                    hints,
                    f"w2_fred_{sl}_chg4w",
                    g_ts,
                    sd,
                    causal_diff(sv, 4),
                    bday_lag=0,
                    cal_lag_days=7,
                    max_staleness_days=30,
                )
            else:
                # Daily Fed H.15/H.10 publish T+1 16:15 ET (after US open -> bday_lag=2);
                # NASDAQCOM is exchange close (bday_lag=1) — W2A2-P0-02 fix!
                fd_lag = 1 if sid == "NASDAQCOM" else 2
                if sid.startswith(("DEX", "DTWEX", "NASDAQ")):
                    pos_sv = np.where(sv > 0.0, sv, np.nan)
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_fred_{sl}_ret21d",
                        g_ts,
                        sd,
                        causal_log_return(pos_sv, 21),
                        bday_lag=fd_lag,
                        hour_utc=12,
                        max_staleness_days=15,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_fred_{sl}_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(np.log(pos_sv), 252),
                        bday_lag=fd_lag,
                        hour_utc=12,
                        max_staleness_days=15,
                    )
                else:
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_fred_{sl}_lvl",
                        g_ts,
                        sd,
                        sv,
                        bday_lag=fd_lag,
                        hour_utc=12,
                        max_staleness_days=15,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_fred_{sl}_chg21d",
                        g_ts,
                        sd,
                        causal_diff(sv, 21),
                        bday_lag=fd_lag,
                        hour_utc=12,
                        max_staleness_days=15,
                    )

    # 13) Local PhilFed RTDSM Real-Time Vintages (strictly WITHIN-vintage 1-yr change! W2A2-P1-02)
    rtdsm_dir = v14_dir / "macros_philfed_rtdsm"
    if rtdsm_dir.exists():
        con = _new_duckdb_conn()
        try:
            for rp in sorted(rtdsm_dir.glob("*.parquet")):
                stem = rp.stem.lower()
                if stem == "nyfed_gscpi":
                    continue
                cols_r = set(pq.read_schema(rp).names)
                if not {"obs_date", "vintage_date", "value"}.issubset(cols_r):
                    continue
                rdf = con.execute(
                    """
                    WITH clean AS (
                        SELECT CAST(vintage_date AS VARCHAR) AS vd,
                               TRY_CAST(LEFT(CAST(obs_date AS VARCHAR), 10) AS DATE) AS od_d,
                               CAST(value AS DOUBLE) AS val
                        FROM read_parquet(?)
                        WHERE value IS NOT NULL AND NOT isnan(value)
                          AND CAST(obs_date AS VARCHAR) <= CAST(vintage_date AS VARCHAR)
                    ),
                    latest AS (
                        SELECT vd, od_d AS od1, val AS v1,
                               ROW_NUMBER() OVER (PARTITION BY vd ORDER BY od_d DESC) AS rn
                        FROM clean
                        WHERE od_d IS NOT NULL
                    ),
                    paired AS (
                        SELECT l.vd, l.v1, c.val AS v0,
                               ROW_NUMBER() OVER (
                                   PARTITION BY l.vd
                                   ORDER BY ABS(DATEDIFF('day', c.od_d, l.od1) - 365) ASC
                               ) AS prn
                        FROM latest l
                        JOIN clean c
                          ON c.vd = l.vd
                         AND DATEDIFF('day', c.od_d, l.od1) BETWEEN 355 AND 376
                        WHERE l.rn = 1
                    )
                    SELECT vd, v1, v0 FROM paired WHERE prn = 1 ORDER BY vd
                    """,
                    [str(rp)],
                ).df()
                if len(rdf) < 40:
                    continue
                is_diff = "ruc" in stem
                mp_chg: dict[dt.date, float] = {}
                for vd_raw, v1_raw, v0_raw in zip(
                    rdf["vd"].tolist(), rdf["v1"].tolist(), rdf["v0"].tolist(), strict=True
                ):
                    do = _flex_parse_date(vd_raw)
                    v1_f, v0_f = float(v1_raw), float(v0_raw)
                    if do is None or not (math.isfinite(v1_f) and math.isfinite(v0_f)):
                        continue
                    if is_diff:
                        mp_chg[do] = v1_f - v0_f
                    elif v1_f > 0.0 and v0_f > 0.0:
                        mp_chg[do] = math.log(v1_f / v0_f)
                if len(mp_chg) >= 40:
                    sd = sorted(mp_chg.keys())
                    chg = np.array([mp_chg[d] for d in sd], dtype=np.float64)
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_rtdsm_{stem}_rt_chg",
                        g_ts,
                        sd,
                        chg,
                        bday_lag=1,
                        max_staleness_days=140,
                    )
        finally:
            con.close()

    # 14) Local Eastmoney Global/US Futures & Sector ETFs (excl. CN indices -> Overlay 5)
    em_dir = v14_dir / "macros_eastmoney"
    if em_dir.exists():
        con = _new_duckdb_conn()
        try:
            for ep in sorted(em_dir.glob("*.parquet")):
                stem = ep.stem
                if stem.startswith("CN_") or stem in ("GLOBAL_SPX", "GLOBAL_NDX"):
                    continue
                edf = con.execute(
                    "SELECT CAST(date AS VARCHAR) AS d, CAST(close AS DOUBLE) AS c "
                    "FROM read_parquet(?) WHERE close > 0 ORDER BY d",
                    [str(ep)],
                ).df()
                mp = {
                    do: float(v)
                    for do, v in zip(
                        (_flex_parse_date(x) for x in edf["d"].tolist()),
                        edf["c"].tolist(),
                        strict=True,
                    )
                    if do is not None and math.isfinite(float(v)) and float(v) > 0.0
                }
                if len(mp) < 60:
                    continue
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                r1 = causal_log_return(sv, 1)
                sl = stem.lower()
                _put_aligned(
                    feats,
                    hints,
                    f"w2_em_{sl}_ret21d",
                    g_ts,
                    sd,
                    causal_log_return(sv, 21),
                    max_staleness_days=15,
                )
                if stem in ("FUT_GC00Y", "FUT_CL00Y", "FUT_HG00Y", "GLOBAL_BDI"):
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_em_{sl}_rv21",
                        g_ts,
                        sd,
                        causal_rolling_std(r1, 21) * math.sqrt(252.0),
                        max_staleness_days=15,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_em_{sl}_ret63d",
                        g_ts,
                        sd,
                        causal_log_return(sv, 63),
                        max_staleness_days=15,
                    )
        finally:
            con.close()

    # 15) Local GDELT Daily Macro Event Tone & Conflict Share (1979..2013)
    gd_p = v14_dir / "us_gdelt_1979_2013/gdelt_daily_macro_1979_2013.parquet"
    if gd_p.exists():
        con = _new_duckdb_conn()
        try:
            gdf = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d, region_slice,
                       CAST(goldstein_mean AS DOUBLE) AS gm,
                       CAST(conflict_share AS DOUBLE) AS cs
                FROM read_parquet(?)
                WHERE region_slice IN ('GLOBAL', 'USA', 'CHN', 'USA_CHN', 'BUS_FIN')
                ORDER BY region_slice, d
                """,
                [str(gd_p)],
            ).df()
        finally:
            con.close()
        for reg in ("GLOBAL", "USA", "CHN", "USA_CHN", "BUS_FIN"):
            sub = gdf[gdf["region_slice"] == reg]
            mp_gm, mp_cs = {}, {}
            for r in sub.itertuples(index=False):
                do = _flex_parse_date(r.d)
                if do is None:
                    continue
                if math.isfinite(float(r.gm)):
                    mp_gm[do] = float(r.gm)
                if math.isfinite(float(r.cs)):
                    mp_cs[do] = float(r.cs)
            rl = reg.lower()
            if mp_gm:
                sd = sorted(mp_gm.keys())
                sv = np.array([mp_gm[d] for d in sd], dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_gdelt_{rl}_goldstein_ma21",
                    g_ts,
                    sd,
                    causal_rolling_mean(sv, 21),
                    max_staleness_days=15,
                )
            if mp_cs:
                sd = sorted(mp_cs.keys())
                sv = np.array([mp_cs[d] for d in sd], dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_gdelt_{rl}_conflict_ma21",
                    g_ts,
                    sd,
                    causal_rolling_mean(sv, 21),
                    max_staleness_days=15,
                )

    tbl = build_bijective_wave2_table(
        meta_cols={
            "decision_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={"overlay_pack": "w2_macro_curves_stress_policy"},
    )
    return tbl, diag


def _build_overlay_2_vol_surface(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 2: CBOE vol surface, term structure, skew, correlation, dispersion & MOVE."""
    dates, g_ts = _load_macro_grid(sealed_root)
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}
    native_close: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    aligned_lvl: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    opt_benchmarks = {"BXM", "CLL", "LOVOL", "PUT"}
    for sym in CBOE_VOL_INDICES:
        if sym == "EVZ":
            continue
        parsed = _read_cboe_csv(raw_dir / f"cboe/{sym}_History.csv")
        if "close" not in parsed:
            continue
        sd, sv = parsed["close"]
        native_close[sym] = (sd, sv)
        sl = sym.lower()
        if sym in opt_benchmarks:
            pos_v = np.where(sv > 0.0, sv, np.nan)
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_ret5d",
                g_ts,
                sd,
                causal_log_return(pos_v, 5),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_ret21d",
                g_ts,
                sd,
                causal_log_return(pos_v, 21),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_rv21",
                g_ts,
                sd,
                causal_rolling_std(causal_log_return(pos_v, 1), 21) * math.sqrt(252.0),
                max_staleness_days=15,
            )
            continue

        vl, el = _put_aligned(
            feats,
            hints,
            f"w2_cboe_{sl}_lvl",
            g_ts,
            sd,
            sv,
            bday_lag=1,
            hour_utc=12,
            minute_utc=0,
            max_staleness_days=15,
        )
        aligned_lvl[sym] = (vl, el)
        if sym in (
            "VIX",
            "VIX9D",
            "VIX3M",
            "VIX6M",
            "VVIX",
            "SKEW",
            "OVX",
            "GVZ",
            "COR1M",
            "COR3M",
            "DSPX",
            "VXFXI",
            "VXEEM",
            "VXTLT",
            "RVX",
            "VXN",
        ):
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_z63",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 63),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_z252",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 252),
                max_staleness_days=15,
            )
        if sym in ("VIX", "VIX9D", "VIX3M", "VVIX", "SKEW", "OVX", "GVZ", "COR1M", "DSPX"):
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_chg5d",
                g_ts,
                sd,
                causal_diff(sv, 5),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cboe_{sl}_pct252",
                g_ts,
                sd,
                causal_rolling_pct_rank(sv, 252),
                max_staleness_days=15,
            )

        # Native VIX OHLC intraday structure BEFORE pit_asof_align_fp64 (zero holiday stale gaps!)
        if sym == "VIX" and {"open", "high", "low", "close"}.issubset(parsed):
            om = dict(zip(*parsed["open"], strict=True))
            hm = dict(zip(*parsed["high"], strict=True))
            lm = dict(zip(*parsed["low"], strict=True))
            gap_v = np.full(len(sd), np.nan, dtype=np.float64)
            rng_v = np.full(len(sd), np.nan, dtype=np.float64)
            for i, d_o in enumerate(sd):
                op = om.get(d_o, math.nan)
                hi = hm.get(d_o, math.nan)
                lo = lm.get(d_o, math.nan)
                cl = float(sv[i])
                if i > 0 and sv[i - 1] > 0.0 and math.isfinite(op) and op > 0.0:
                    gap_v[i] = math.log(op / float(sv[i - 1]))
                if math.isfinite(hi) and math.isfinite(lo) and cl > 0.0 and hi >= lo:
                    rng_v[i] = (hi - lo) / cl
            _put_aligned(
                feats, hints, "w2_vix_overnight_gap", g_ts, sd, gap_v, max_staleness_days=15
            )
            _put_aligned(
                feats, hints, "w2_vix_intraday_range_rel", g_ts, sd, rng_v, max_staleness_days=15
            )
            _put_aligned(
                feats,
                hints,
                "w2_vix_rough_hurst_63",
                g_ts,
                sd,
                causal_rough_vol_hurst(sv, 63, q=1.0),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_vix_ar1_63",
                g_ts,
                sd,
                causal_rolling_ar1(causal_log_return(np.where(sv > 0.0, sv, np.nan), 1), 63),
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_vix_dd252",
                g_ts,
                sd,
                causal_rolling_drawdown(sv, 252),
                max_staleness_days=15,
            )

    # Ratios & spreads (computed on native common dates for exact freshness & zero stale bleed!)
    ratio_specs = (
        ("VIX1D", "VIX", "w2_vol_ratio_vix1d_vix"),
        ("VIX9D", "VIX", "w2_vol_ratio_vix9d_vix"),
        ("VIX", "VIX3M", "w2_vol_ratio_vix_vix3m"),
        ("VIX3M", "VIX6M", "w2_vol_ratio_vix3m_vix6m"),
        ("VIX6M", "VIX1Y", "w2_vol_ratio_vix6m_vix1y"),
        ("VVIX", "VIX", "w2_vol_ratio_vvix_vix"),
        ("COR1M", "COR3M", "w2_corr_ratio_1m_3m"),
        ("COR3M", "COR1Y", "w2_corr_ratio_3m_1y"),
        ("DSPX", "VIX", "w2_disp_ratio_dspx_vix"),
        ("OVX", "VIX", "w2_xvol_ratio_ovx_vix"),
        ("GVZ", "VIX", "w2_xvol_ratio_gvz_vix"),
        ("VXTLT", "VIX", "w2_xvol_ratio_vxtlt_vix"),
        ("VXFXI", "VIX", "w2_xvol_ratio_vxfxi_vix"),
        ("VXEEM", "VIX", "w2_xvol_ratio_vxeem_vix"),
        ("VXEFA", "VIX", "w2_xvol_ratio_vxefa_vix"),
        ("RVX", "VIX", "w2_xvol_ratio_rvx_vix"),
        ("VXN", "VIX", "w2_xvol_ratio_vxn_vix"),
        ("VXD", "VIX", "w2_xvol_ratio_vxd_vix"),
        ("VXSLV", "GVZ", "w2_xvol_ratio_vxslv_gvz"),
    )
    for num_k, den_k, nm in ratio_specs:
        if num_k in native_close and den_k in native_close:
            cd, a, b = _align_native_pair(*native_close[num_k], *native_close[den_k])
            rat = safe_div_f64(a, b, eps=1e-9)
            _put_aligned(feats, hints, nm, g_ts, cd, rat, max_staleness_days=15)
            if nm in ("w2_vol_ratio_vix_vix3m", "w2_vol_ratio_vix9d_vix", "w2_vol_ratio_vvix_vix"):
                _put_aligned(
                    feats,
                    hints,
                    f"{nm}_z252",
                    g_ts,
                    cd,
                    causal_rolling_zscore(rat, 252),
                    max_staleness_days=15,
                )

    if {"VIX", "VIX3M"}.issubset(native_close):
        cd, v1, v3 = _align_native_pair(*native_close["VIX"], *native_close["VIX3M"])
        bwd = (v1 > v3).astype(np.float64)
        _put_aligned(feats, hints, "w2_vix_slope_3m_1m", g_ts, cd, v3 - v1, max_staleness_days=15)
        _put_aligned(
            feats, hints, "w2_vix_backwardation_flag", g_ts, cd, bwd, max_staleness_days=15
        )
        _put_aligned(
            feats,
            hints,
            "w2_vix_backwardation_streak",
            g_ts,
            cd,
            causal_consec_true(v1 > v3, np.isfinite(v1) & np.isfinite(v3)),
            max_staleness_days=15,
        )
    if {"DSPX", "VIX"}.issubset(native_close):
        cd, dspx, vx = _align_native_pair(*native_close["DSPX"], *native_close["VIX"])
        _put_aligned(feats, hints, "w2_disp_minus_vix", g_ts, cd, dspx - vx, max_staleness_days=15)
    if {"PUT", "BXM"}.issubset(native_close):
        cd, pt, bx = _align_native_pair(*native_close["PUT"], *native_close["BXM"])
        _put_aligned(
            feats,
            hints,
            "w2_cboe_put_minus_bxm_ret21d",
            g_ts,
            cd,
            causal_log_return(pt, 21) - causal_log_return(bx, 21),
            max_staleness_days=15,
        )

    # Local v14 MOVE bond volatility index
    move_p = v14_dir / "macros_cboe/MOVE_yahoo.parquet"
    if move_p.exists():
        con = _new_duckdb_conn()
        try:
            mcols = set(pq.read_schema(move_p).names)
            vcol = "close" if "close" in mcols else ("value" if "value" in mcols else None)
            if vcol is not None:
                mdf = con.execute(
                    f"SELECT CAST(date AS VARCHAR) AS d, CAST({vcol} AS DOUBLE) AS v "
                    "FROM read_parquet(?) WHERE v > 0 ORDER BY d",
                    [str(move_p)],
                ).df()
                mp = {
                    do: float(v)
                    for do, v in zip(
                        (_flex_parse_date(x) for x in mdf["d"].tolist()),
                        mdf["v"].tolist(),
                        strict=True,
                    )
                    if do is not None and math.isfinite(float(v))
                }
                if mp:
                    sd = sorted(mp.keys())
                    sv = np.array([mp[d] for d in sd], dtype=np.float64)
                    _put_aligned(
                        feats, hints, "w2_move_bond_vol_lvl", g_ts, sd, sv, max_staleness_days=15
                    )
                    _put_aligned(
                        feats,
                        hints,
                        "w2_move_bond_vol_z252",
                        g_ts,
                        sd,
                        causal_rolling_zscore(sv, 252),
                        max_staleness_days=15,
                    )
                    if "VIX" in native_close:
                        cd, mv, vx = _align_native_pair(sd, sv, *native_close["VIX"])
                        _put_aligned(
                            feats,
                            hints,
                            "w2_move_to_vix_ratio",
                            g_ts,
                            cd,
                            safe_div_f64(mv, vx, eps=1e-9),
                            max_staleness_days=15,
                        )
        finally:
            con.close()

    tbl = build_bijective_wave2_table(
        meta_cols={
            "decision_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={"overlay_pack": "w2_vol_surface_corr_dispersion"},
    )
    return tbl, {"n_cboe_indices_loaded": len(native_close)}


def _build_overlay_3_academic_factors(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 3: Century academic factors (Ken French 1926+, AQR, JKP 153, OAP 212)."""
    dates, g_ts = _load_macro_grid(sealed_root)
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}
    kf_dir = raw_dir / "ken_french"

    # Periodic monthly/quarterly academic factor batch lag (live max_obs lag 68d -> 75d!)
    acad_kw: dict[str, Any] = {
        "bday_lag": 0,
        "cal_lag_days": 75,
        "hour_utc": 12,
        "max_staleness_days": 120,
    }

    def _add_daily_factor_bundle(
        prefix: str, sd: list[dt.date], r: np.ndarray, *, rich: bool = False
    ) -> None:
        """Compute ALL rolling factor stats ON NATIVE daily series BEFORE pit_asof_align!"""
        _put_aligned(feats, hints, f"{prefix}_ret1d", g_ts, sd, r, **acad_kw)
        _put_aligned(
            feats,
            hints,
            f"{prefix}_cum21d",
            g_ts,
            sd,
            causal_rolling_sum(r, 21),
            **acad_kw,
        )
        _put_aligned(
            feats,
            hints,
            f"{prefix}_sharpe63",
            g_ts,
            sd,
            causal_rolling_sharpe(r, 63, ann=252.0),
            **acad_kw,
        )
        if rich:
            _put_aligned(
                feats,
                hints,
                f"{prefix}_cum63d",
                g_ts,
                sd,
                causal_rolling_sum(r, 63),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                f"{prefix}_sharpe252",
                g_ts,
                sd,
                causal_rolling_sharpe(r, 252, ann=252.0),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                f"{prefix}_skew63",
                g_ts,
                sd,
                causal_rolling_skew(r, 63),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                f"{prefix}_dvol63",
                g_ts,
                sd,
                causal_rolling_downside_vol(r, 63, ann=252.0),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                f"{prefix}_ar1_63",
                g_ts,
                sd,
                causal_rolling_ar1(r, 63),
                **acad_kw,
            )

    # 1) Ken French US daily factors (1926..2026!)
    ff3 = _parse_ken_french_zip(kf_dir / "F-F_Research_Data_Factors_daily_CSV.zip")
    for k, short in (("Mkt-RF", "mktrf"), ("SMB", "smb"), ("HML", "hml"), ("RF", "rf")):
        if k in ff3:
            sd, sv = ff3[k]
            if short == "rf":
                _put_aligned(feats, hints, "w2_kf_rf_daily", g_ts, sd, sv, **acad_kw)
            else:
                _add_daily_factor_bundle(f"w2_kf_{short}", sd, sv, rich=True)

    ff5 = _parse_ken_french_zip(kf_dir / "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
    for k, short in (("RMW", "rmw"), ("CMA", "cma")):
        if k in ff5:
            _add_daily_factor_bundle(f"w2_kf_{short}", *ff5[k], rich=True)

    for zname, short in (
        ("F-F_Momentum_Factor_daily_CSV.zip", "mom"),
        ("F-F_ST_Reversal_Factor_daily_CSV.zip", "strev"),
        ("F-F_LT_Reversal_Factor_daily_CSV.zip", "ltrev"),
    ):
        mp = _parse_ken_french_zip(kf_dir / zname)
        if mp:
            first_k = next(iter(mp.keys()))
            _add_daily_factor_bundle(f"w2_kf_{short}", *mp[first_k], rich=True)

    # 2) Ken French International Regional daily 5F + Dev MOM
    for zname, reg in (
        ("Developed_5_Factors_daily_CSV.zip", "dev"),
        ("Developed_ex_US_5_Factors_daily_CSV.zip", "devxus"),
        ("Europe_5_Factors_daily_CSV.zip", "eur"),
        ("Japan_5_Factors_daily_CSV.zip", "jpn"),
        ("Asia_Pacific_ex_Japan_5_Factors_daily_CSV.zip", "apxj"),
        ("North_America_5_Factors_daily_CSV.zip", "nam"),
    ):
        mp = _parse_ken_french_zip(kf_dir / zname)
        for fk, fshort in (
            ("Mkt-RF", "mkt"),
            ("SMB", "smb"),
            ("HML", "hml"),
            ("RMW", "rmw"),
            ("CMA", "cma"),
        ):
            if fk in mp:
                sd, sv = mp[fk]
                _put_aligned(
                    feats,
                    hints,
                    f"w2_kf_{reg}_{fshort}_cum21d",
                    g_ts,
                    sd,
                    causal_rolling_sum(sv, 21),
                    **acad_kw,
                )
                if fk == "Mkt-RF":
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_kf_{reg}_mkt_ret1d",
                        g_ts,
                        sd,
                        sv,
                        **acad_kw,
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_kf_{reg}_mkt_sharpe63",
                        g_ts,
                        sd,
                        causal_rolling_sharpe(sv, 63, ann=252.0),
                        **acad_kw,
                    )
    dev_mom = _parse_ken_french_zip(kf_dir / "Developed_MOM_Factor_daily_CSV.zip")
    if dev_mom:
        fk = next(iter(dev_mom.keys()))
        _add_daily_factor_bundle("w2_kf_dev_mom", *dev_mom[fk], rich=False)

    # 3) Ken French 10 & 49 Industries daily physics (dispersion, turbulence, absorption ratio!)
    ind10 = _parse_ken_french_zip(kf_dir / "10_Industry_Portfolios_daily_CSV.zip")
    if len(ind10) >= 8:
        common_d = sorted(set.intersection(*(set(v[0]) for v in ind10.values())))
        if len(common_d) > 260:
            keys10 = sorted(ind10.keys())
            ind10_maps = {k: dict(zip(*ind10[k], strict=True)) for k in keys10}
            mat = np.column_stack(
                [np.array([ind10_maps[k][d] for d in common_d], dtype=np.float64) for k in keys10]
            )
            cs_std = _safe_row_std(mat, min_cnt=5)
            cs_iqr = _safe_row_iqr(mat, min_cnt=5)
            cs_rng = np.nanmax(mat, axis=1) - np.nanmin(mat, axis=1)
            _put_aligned(feats, hints, "w2_kf_ind10_cs_std", g_ts, common_d, cs_std, **acad_kw)
            _put_aligned(
                feats,
                hints,
                "w2_kf_ind10_cs_std_ma21",
                g_ts,
                common_d,
                causal_rolling_mean(cs_std, 21),
                **acad_kw,
            )
            _put_aligned(feats, hints, "w2_kf_ind10_cs_iqr", g_ts, common_d, cs_iqr, **acad_kw)
            _put_aligned(feats, hints, "w2_kf_ind10_cs_rng", g_ts, common_d, cs_rng, **acad_kw)
            _put_aligned(
                feats,
                hints,
                "w2_kf_ind10_turbulence_252",
                g_ts,
                common_d,
                causal_mahalanobis_turbulence(mat, window=252),
                **acad_kw,
            )
            ar_10, eff_10 = causal_absorption_ratio(mat, window=126, k=2)
            _put_aligned(
                feats,
                hints,
                "w2_kf_ind10_absorp_top2_126",
                g_ts,
                common_d,
                ar_10,
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                "w2_kf_ind10_eff_rank_126",
                g_ts,
                common_d,
                eff_10,
                **acad_kw,
            )
            if "HiTec" in ind10 and "Utils" in ind10:
                cd, ht, ut = _align_native_pair(*ind10["HiTec"], *ind10["Utils"])
                _put_aligned(
                    feats,
                    hints,
                    "w2_kf_hitec_minus_utils_cum21d",
                    g_ts,
                    cd,
                    causal_rolling_sum(ht - ut, 21),
                    **acad_kw,
                )
            if "Durbl" in ind10 and "NoDur" in ind10:
                cd, du, nd = _align_native_pair(*ind10["Durbl"], *ind10["NoDur"])
                _put_aligned(
                    feats,
                    hints,
                    "w2_kf_cyc_minus_def_cum21d",
                    g_ts,
                    cd,
                    causal_rolling_sum(du - nd, 21),
                    **acad_kw,
                )
            if "Enrgy" in ind10 and "Hlth" in ind10:
                cd, en, hl = _align_native_pair(*ind10["Enrgy"], *ind10["Hlth"])
                _put_aligned(
                    feats,
                    hints,
                    "w2_kf_enrgy_minus_hlth_cum21d",
                    g_ts,
                    cd,
                    causal_rolling_sum(en - hl, 21),
                    **acad_kw,
                )

    ind49 = _parse_ken_french_zip(kf_dir / "49_Industry_Portfolios_daily_CSV.zip")
    if len(ind49) >= 30:
        all_d = sorted(set().union(*(set(v[0]) for v in ind49.values())))
        d_idx = {d: i for i, d in enumerate(all_d)}
        mat49 = np.full((len(all_d), len(ind49)), np.nan, dtype=np.float64)
        for j, k in enumerate(sorted(ind49.keys())):
            sd_k, sv_k = ind49[k]
            for d_o, val in zip(sd_k, sv_k.tolist(), strict=True):
                mat49[d_idx[d_o], j] = val
        std49 = _safe_row_std(mat49, min_cnt=15)
        pos49 = np.nanmean(
            np.where(np.isfinite(mat49), (mat49 > 0.0).astype(np.float64), np.nan), axis=1
        )
        _put_aligned(feats, hints, "w2_kf_ind49_cs_std", g_ts, all_d, std49, **acad_kw)
        _put_aligned(
            feats,
            hints,
            "w2_kf_ind49_cs_std_z252",
            g_ts,
            all_d,
            causal_rolling_zscore(std49, 252),
            **acad_kw,
        )
        _put_aligned(feats, hints, "w2_kf_ind49_pos_frac", g_ts, all_d, pos49, **acad_kw)

    # 4) Ken French monthly portfolios (max_ym=202609 -> month_end + 75d!)
    for zname, short in (
        ("Portfolios_Formed_on_BETA_CSV.zip", "beta"),
        ("Portfolios_Formed_on_VAR_CSV.zip", "var"),
        ("Portfolios_Formed_on_OP_CSV.zip", "op"),
        ("Portfolios_Formed_on_INV_CSV.zip", "inv"),
    ):
        mp = _parse_ken_french_zip(kf_dir / zname)
        hi_k = "Hi 10" if "Hi 10" in mp else ("Hi 20" if "Hi 20" in mp else None)
        lo_k = "Lo 10" if "Lo 10" in mp else ("Lo 20" if "Lo 20" in mp else None)
        if hi_k and lo_k:
            cd, hv, lv = _align_native_pair(*mp[hi_k], *mp[lo_k])
            sp = hv - lv
            _put_aligned(
                feats,
                hints,
                f"w2_kf_m_{short}_hml_1m",
                g_ts,
                cd,
                sp,
                to_month_end=True,
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_kf_m_{short}_hml_12m",
                g_ts,
                cd,
                causal_rolling_sum(sp, 12),
                to_month_end=True,
                **acad_kw,
            )

    em5 = _parse_ken_french_zip(kf_dir / "Emerging_5_Factors_CSV.zip")
    for fk, fshort in (
        ("Mkt-RF", "mkt"),
        ("SMB", "smb"),
        ("HML", "hml"),
        ("RMW", "rmw"),
        ("CMA", "cma"),
    ):
        if fk in em5:
            sd, sv = em5[fk]
            _put_aligned(
                feats,
                hints,
                f"w2_kf_em_{fshort}_1m",
                g_ts,
                sd,
                sv,
                to_month_end=True,
                **acad_kw,
            )

    # 5) AQR Daily BAB & QMJ (monthly full-month batch ~87-91d lag -> cal_lag_days=95! W2A4-P0-01)
    aqr_kw: dict[str, Any] = {
        "bday_lag": 0,
        "cal_lag_days": 95,
        "hour_utc": 12,
        "max_staleness_days": 140,
    }
    for fname, sheet, prefix in (
        ("Betting-Against-Beta-Equity-Factors-Daily.xlsx", "BAB Factors", "w2_aqr_bab"),
        ("Quality-Minus-Junk-Factors-Daily.xlsx", "QMJ Factors", "w2_aqr_qmj"),
    ):
        adf = _read_excel_resilient(raw_dir / f"aqr/{fname}", sheet_name=sheet, skiprows=18)
        if adf is None or adf.shape[1] < 5:
            continue
        d_list = [_flex_parse_date(x) for x in adf.iloc[:, 0].tolist()]
        for col, short in (
            ("USA", "usa"),
            ("Global", "glb"),
            ("Europe", "eur"),
            ("Pacific", "pac"),
            ("JPN", "jpn"),
        ):
            if col not in adf.columns:
                continue
            mp = {
                do: _clean_json_num(rv)
                for do, rv in zip(d_list, adf[col].tolist(), strict=True)
                if do is not None and math.isfinite(_clean_json_num(rv))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    f"{prefix}_{short}_cum21d",
                    g_ts,
                    sd,
                    causal_rolling_sum(sv, 21),
                    **aqr_kw,
                )
                if short == "usa":
                    _put_aligned(feats, hints, f"{prefix}_usa_ret1d", g_ts, sd, sv, **aqr_kw)
                    _put_aligned(
                        feats,
                        hints,
                        f"{prefix}_usa_sharpe63",
                        g_ts,
                        sd,
                        causal_rolling_sharpe(sv, 63, ann=252.0),
                        **aqr_kw,
                    )

    # 6) Local v14 JKP 13 USA themes + 153 factors cross-sectional physics
    jkp_th = v14_dir / "factors_jkp/usa_all_themes_daily_vw_cap.parquet"
    if jkp_th.exists():
        con = _new_duckdb_conn()
        try:
            jdf = con.execute(
                "SELECT CAST(date AS VARCHAR) AS d, name, CAST(ret AS DOUBLE) AS r "
                "FROM read_parquet(?) WHERE ret IS NOT NULL AND NOT isnan(ret) ORDER BY name, d",
                [str(jkp_th)],
            ).df()
        finally:
            con.close()
        piv = jdf.pivot_table(index="d", columns="name", values="r", aggfunc="last").sort_index()
        jd = [d for d in (_flex_parse_date(x) for x in piv.index.tolist()) if d is not None]
        if len(jd) == len(piv):
            for th in sorted(piv.columns.tolist()):
                sv = piv[th].to_numpy(dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_jkp_us_{th}_cum21d",
                    g_ts,
                    jd,
                    causal_rolling_sum(sv, 21),
                    **acad_kw,
                )
            jm = piv.to_numpy(dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                "w2_jkp_us_theme_disp",
                g_ts,
                jd,
                _safe_row_std(jm, min_cnt=6),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                "w2_jkp_us_theme_turb_252",
                g_ts,
                jd,
                causal_mahalanobis_turbulence(jm, window=252),
                **acad_kw,
            )

    jkp_fa = v14_dir / "factors_jkp/usa_all_factors_daily_vw_cap.parquet"
    if jkp_fa.exists():
        con = _new_duckdb_conn()
        try:
            fsum = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d,
                       AVG(CAST(ret AS DOUBLE)) AS mu,
                       STDDEV_POP(CAST(ret AS DOUBLE)) AS sd,
                       AVG(CASE WHEN ret > 0 THEN 1.0 ELSE 0.0 END) AS pos_frac,
                       (
                           QUANTILE_CONT(CAST(ret AS DOUBLE), 0.9)
                           - QUANTILE_CONT(CAST(ret AS DOUBLE), 0.1)
                       ) AS spr90_10
                FROM read_parquet(?)
                WHERE ret IS NOT NULL AND NOT isnan(ret)
                GROUP BY 1 HAVING COUNT(*) >= 30 ORDER BY 1
                """,
                [str(jkp_fa)],
            ).df()
        finally:
            con.close()
        fd = [_flex_parse_date(x) for x in fsum["d"].tolist()]
        if all(x is not None for x in fd):
            fd_ok = [x for x in fd if x is not None]
            _put_aligned(
                feats,
                hints,
                "w2_jkp153_us_mean",
                g_ts,
                fd_ok,
                fsum["mu"].to_numpy(dtype=np.float64),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                "w2_jkp153_us_disp",
                g_ts,
                fd_ok,
                fsum["sd"].to_numpy(dtype=np.float64),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                "w2_jkp153_us_pos_frac",
                g_ts,
                fd_ok,
                fsum["pos_frac"].to_numpy(dtype=np.float64),
                **acad_kw,
            )
            _put_aligned(
                feats,
                hints,
                "w2_jkp153_us_spr90_10",
                g_ts,
                fd_ok,
                fsum["spr90_10"].to_numpy(dtype=np.float64),
                **acad_kw,
            )

    # 7) Local v14 OAP 212 Predictors (NO bogus /100.0 on w2_oap212_d_ls_pos! — fixes P1-4!)
    oap_d = v14_dir / "factors_oap/DailyPortfolios_PredictorVW.parquet"
    if oap_d.exists():
        con = _new_duckdb_conn()
        try:
            odf = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d,
                       AVG(CAST(ret AS DOUBLE)) / 100.0 AS mu,
                       STDDEV_POP(CAST(ret AS DOUBLE)) / 100.0 AS sd,
                       (
                           QUANTILE_CONT(CAST(ret AS DOUBLE), 0.75)
                           - QUANTILE_CONT(CAST(ret AS DOUBLE), 0.25)
                       ) / 100.0 AS iqr,
                       AVG(CASE WHEN ret > 0 THEN 1.0 ELSE 0.0 END) AS pos_frac
                FROM read_parquet(?)
                WHERE port = 'LS' AND ret IS NOT NULL AND NOT isnan(ret)
                GROUP BY 1 HAVING COUNT(*) >= 10 ORDER BY 1
                """,
                [str(oap_d)],
            ).df()
        finally:
            con.close()
        od_ok = [_flex_parse_date(x) for x in odf["d"].tolist()]
        keep_m = [i for i, x in enumerate(od_ok) if x is not None]
        if keep_m:
            ds_o = [od_ok[i] for i in keep_m if od_ok[i] is not None]
            mu_o = odf["mu"].to_numpy(dtype=np.float64)[keep_m]
            sd_o = odf["sd"].to_numpy(dtype=np.float64)[keep_m]
            iq_o = odf["iqr"].to_numpy(dtype=np.float64)[keep_m]
            pf_o = odf["pos_frac"].to_numpy(dtype=np.float64)[keep_m]
            _put_aligned(feats, hints, "w2_oap212_d_ls_mean", g_ts, ds_o, mu_o, **acad_kw)
            _put_aligned(
                feats,
                hints,
                "w2_oap212_d_ls_cum21d",
                g_ts,
                ds_o,
                causal_rolling_sum(mu_o, 21),
                **acad_kw,
            )
            _put_aligned(feats, hints, "w2_oap212_d_ls_disp", g_ts, ds_o, sd_o, **acad_kw)
            _put_aligned(feats, hints, "w2_oap212_d_ls_iqr", g_ts, ds_o, iq_o, **acad_kw)
            # True dimensionless positive fraction in [0.0, 1.0] (NOT divided by 100!)
            _put_aligned(feats, hints, "w2_oap212_d_ls_pos", g_ts, ds_o, pf_o, **acad_kw)

    tbl = build_bijective_wave2_table(
        meta_cols={
            "decision_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={"overlay_pack": "w2_academic_factors_1926_2026"},
    )
    return tbl, {"n_candidate_features": len(feats)}


def _load_market_grid(sealed_root: Path, market: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load unified Mode A + Mode B ``fm8`` market grid and ``cs_ret_mean``."""
    ma = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeA_pre2024"
        / f"fm8_market_breadth_physics_encyclopedia_{market}.parquet",
        columns=["session_date", "avail_ts_ns", "cs_ret_mean"],
    )
    mb = pq.read_table(
        sealed_root
        / "encyclopedia_overlays/modeB_2024plus"
        / f"fm8_market_breadth_physics_encyclopedia_{market}.parquet",
        columns=["session_date", "avail_ts_ns", "cs_ret_mean"],
    )
    dates = [str(x) for x in ma["session_date"].to_pylist()] + [
        str(x) for x in mb["session_date"].to_pylist()
    ]
    ts = np.concatenate(
        [
            ma["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
            mb["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
        ]
    )
    ret_m = np.concatenate(
        [
            ma["cs_ret_mean"].to_numpy(zero_copy_only=False).astype(np.float64),
            mb["cs_ret_mean"].to_numpy(zero_copy_only=False).astype(np.float64),
        ]
    )
    return dates, ts, ret_m


def _compute_panel_fixed_k_fast(
    panel_dir: Path,
    k: int,
    top_m: int,
    *,
    cell_overrides: Mapping[tuple[int, int], tuple[float, float, float, float]] | None = None,
    fx_divisors: np.ndarray | None = None,
    compute_cn_limits: bool = False,
) -> dict[str, tuple[list[str], np.ndarray]]:
    """Stream 2D panel memmaps computing fixed-K core breadth with optional in-memory cell fixes."""
    epochs = np.load(panel_dir / "session_epochs.npy").astype(np.int64)
    dates = [epoch_day_to_iso(int(e)) for e in epochs]
    tickers: list[str] = loads_strict_json((panel_dir / "tickers.json").read_text(encoding="utf-8"))
    cl_mm = np.load(panel_dir / "close_adj.npy", mmap_mode="r")
    dv_mm = np.load(panel_dir / "dollar_vol_raw.npy", mmap_mode="r")
    n_t, n_a = cl_mm.shape

    ov_by_t: dict[int, list[tuple[int, float, float, float, float]]] = {}
    if cell_overrides:
        for (ti, ci), vals in cell_overrides.items():
            ov_by_t.setdefault(ti, []).append((ci, vals[0], vals[1], vals[2], vals[3]))

    hhi = np.full(n_t, np.nan, dtype=np.float64)
    top_sh = np.full(n_t, np.nan, dtype=np.float64)
    cs_mean = np.full(n_t, np.nan, dtype=np.float64)
    cs_std = np.full(n_t, np.nan, dtype=np.float64)
    pos_frac = np.full(n_t, np.nan, dtype=np.float64)
    med_dvol_usd = np.full(n_t, np.nan, dtype=np.float64)
    lim_up = np.full(n_t, np.nan, dtype=np.float64)
    lim_dn = np.full(n_t, np.nan, dtype=np.float64)

    # Precompute static CN board bands (ChiNext 300/301 switches from 0.098 to 0.198 on 2020-08-24)
    cn_bands_pre: np.ndarray | None = None
    cn_bands_post: np.ndarray | None = None
    if compute_cn_limits:
        cn_bands_pre = np.array(
            [cn_board_limit_band(tk, "2019-01-01") for tk in tickers], dtype=np.float64
        )
        cn_bands_post = np.array(
            [cn_board_limit_band(tk, "2021-01-01") for tk in tickers], dtype=np.float64
        )

    prev_c = np.full(n_a, np.nan, dtype=np.float64)
    prev_dv = np.full(n_a, np.nan, dtype=np.float64)
    for t in range(n_t):
        c_t = np.array(cl_mm[t, :], dtype=np.float64, copy=True)
        dv_t = np.array(dv_mm[t, :], dtype=np.float64, copy=True)
        if t in ov_by_t:
            for ci, _op_v, cl_v, dv_v, _av_v in ov_by_t[t]:
                c_t[ci] = cl_v
                dv_t[ci] = dv_v
        if t > 0:
            # Strictly causal t-1 dollar-volume ranking for fixed-K core!
            dv_lag = np.where(np.isfinite(prev_dv) & (prev_dv > 0.0), prev_dv, -1.0)
            n_pos = int(np.sum(dv_lag > 0.0))
            if n_pos >= min(k, 20):
                kk = min(k, n_pos)
                if kk < n_a:
                    idx = np.sort(np.argpartition(dv_lag, n_a - kk)[n_a - kk :])
                else:
                    idx = np.arange(n_a, dtype=np.int64)
                dv_core = dv_t[idx]
                dv_ok = dv_core[np.isfinite(dv_core) & (dv_core > 0.0)]
                if dv_ok.size >= 5:
                    fx_d = 1.0
                    if (
                        fx_divisors is not None
                        and math.isfinite(fx_divisors[t])
                        and fx_divisors[t] > 0.0
                    ):
                        fx_d = float(fx_divisors[t])
                    s_dv = math.fsum(dv_ok.tolist())
                    if s_dv > 0.0:
                        w = dv_ok / s_dv
                        hhi[t] = float(math.fsum((w * w).tolist()))
                        mm = min(top_m, w.size)
                        top_sh[t] = float(math.fsum(np.sort(w)[-mm:].tolist()))
                        med_dvol_usd[t] = math.log1p(float(np.median(dv_ok)) / fx_d)
                pc_k = prev_c[idx]
                cc_k = c_t[idx]
                rok = np.isfinite(pc_k) & np.isfinite(cc_k) & (pc_k > 0.0) & (cc_k > 0.0)
                if int(np.sum(rok)) >= 5:
                    rv = np.clip((cc_k[rok] / pc_k[rok]) - 1.0, RET_CLIP_LO, RET_CLIP_HI)
                    cs_mean[t] = float(math.fsum(rv.tolist()) / float(rv.size))
                    sd_s, tot_e, _, _, _ = _dyadic_sample_std_fp64(rv)
                    cs_std[t] = 0.0 if sd_s == 0.0 else _safe_ldexp(sd_s, tot_e)
                    pos_frac[t] = float(np.mean(rv > 0.0))
            if compute_cn_limits and cn_bands_pre is not None and cn_bands_post is not None:
                bvec = cn_bands_post if dates[t] >= "2020-08-24" else cn_bands_pre
                aok = np.isfinite(prev_c) & np.isfinite(c_t) & (prev_c > 0.0) & (c_t > 0.0)
                if int(np.sum(aok)) >= 10:
                    ar = (c_t[aok] / prev_c[aok]) - 1.0
                    bv = bvec[aok]
                    lim_up[t] = float(np.mean(ar >= bv))
                    lim_dn[t] = float(np.mean(ar <= -bv))
        prev_c = c_t
        prev_dv = dv_t

    res = {
        "hhi": (dates, hhi),
        "top_share": (dates, top_sh),
        "cs_mean": (dates, cs_mean),
        "cs_std": (dates, cs_std),
        "pos_frac": (dates, pos_frac),
        "med_log_dvol_usd": (dates, med_dvol_usd),
    }
    if compute_cn_limits:
        res["lim_up_frac"] = (dates, lim_up)
        res["lim_dn_frac"] = (dates, lim_dn)
    return res


def _compute_long_df_fixed_k(
    df: pd.DataFrame,
    k: int,
    top_m: int,
    *,
    ret_col: str = "ret_close_causal_reconciled",
    fx_map: Mapping[str, float] | None = None,
    compute_cn_limits: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute causal t-1 fixed-K core breadth on a long Mode B daily OHLCV DataFrame."""
    out: dict[str, dict[str, float]] = {
        "hhi": {},
        "top_share": {},
        "cs_mean": {},
        "cs_std": {},
        "pos_frac": {},
        "med_log_dvol_usd": {},
        "lim_up_frac": {},
        "lim_dn_frac": {},
    }
    if df.empty:
        return out
    prev_dvol_by_tk: dict[str, float] = {}
    for d_str, grp in df.groupby("session_date", sort=True):
        ds = str(d_str)
        tks = grp["ticker"].astype(str).tolist()
        cls = grp["close"].to_numpy(dtype=np.float64)
        vls = grp["volume"].to_numpy(dtype=np.float64)
        rts = grp[ret_col].to_numpy(dtype=np.float64)
        dvs = np.where(
            np.isfinite(cls) & np.isfinite(vls) & (cls > 0.0) & (vls > 0.0), cls * vls, np.nan
        )
        cur_dv_map = {tk: float(dv) for tk, dv in zip(tks, dvs, strict=True) if math.isfinite(dv)}
        cur_rt_map = {tk: float(rt) for tk, rt in zip(tks, rts, strict=True) if math.isfinite(rt)}
        if len(prev_dvol_by_tk) >= 10:
            ranked = sorted(prev_dvol_by_tk.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
            core_tks = [tk for tk, _ in ranked]
            dv_ok = np.array(
                [cur_dv_map[tk] for tk in core_tks if tk in cur_dv_map], dtype=np.float64
            )
            if dv_ok.size >= 5:
                s_dv = math.fsum(dv_ok.tolist())
                if s_dv > 0.0:
                    w = dv_ok / s_dv
                    out["hhi"][ds] = float(math.fsum((w * w).tolist()))
                    mm = min(top_m, w.size)
                    out["top_share"][ds] = float(math.fsum(np.sort(w)[-mm:].tolist()))
                    fx_d = fx_map.get(ds, 1.0) if fx_map else 1.0
                    if not (math.isfinite(fx_d) and fx_d > 0.0):
                        fx_d = 1.0
                    out["med_log_dvol_usd"][ds] = math.log1p(float(np.median(dv_ok)) / fx_d)
            rt_ok = np.array(
                [
                    np.clip(cur_rt_map[tk], RET_CLIP_LO, RET_CLIP_HI)
                    for tk in core_tks
                    if tk in cur_rt_map
                ],
                dtype=np.float64,
            )
            if rt_ok.size >= 5:
                out["cs_mean"][ds] = float(math.fsum(rt_ok.tolist()) / float(rt_ok.size))
                sd_s, tot_e, _, _, _ = _dyadic_sample_std_fp64(rt_ok)
                out["cs_std"][ds] = 0.0 if sd_s == 0.0 else _safe_ldexp(sd_s, tot_e)
                out["pos_frac"][ds] = float(np.mean(rt_ok > 0.0))
        if compute_cn_limits:
            n_lu = 0
            n_ld = 0
            n_v = 0
            for tk, rt in zip(tks, rts, strict=True):
                if not math.isfinite(rt):
                    continue
                b = cn_board_limit_band(tk, ds)
                n_v += 1
                if rt >= b:
                    n_lu += 1
                elif rt <= -b:
                    n_ld += 1
            if n_v >= 10:
                out["lim_up_frac"][ds] = n_lu / float(n_v)
                out["lim_dn_frac"][ds] = n_ld / float(n_v)
        prev_dvol_by_tk = cur_dv_map
    return out


def _build_overlay_4_us_equity_physics(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
    repairs_dir: Path,
    overrides: Mapping[str, Any],
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 4: US core-500 breadth (repaired!), chaos physics, 1m, 8-K, XBRL, FOMC, CFTC."""
    dates_base, ts_base, ret_base = _load_market_grid(sealed_root, "US")
    sp_clean_p = repairs_dir / "us_modeB_sp500_2024_2025_clean.parquet"
    sp_df = (
        pq.read_table(
            sp_clean_p,
            columns=["session_date", "ticker", "close", "volume", "ret_close_causal_reconciled"],
        ).to_pandas()
        if sp_clean_p.exists()
        else pd.DataFrame()
    )
    # Extend US Mode B grid through 2025-12-26 (499 sessions) from split-reconciled SP500 overlay
    base_set = set(dates_base)
    ext_dates = (
        sorted(d for d in sp_df["session_date"].unique().tolist() if d not in base_set)
        if not sp_df.empty
        else []
    )
    dates = list(dates_base) + ext_dates
    ext_ts = np.array(
        [date_to_utc_ns(parse_strict_iso_date(d), hour=21, minute=0) for d in ext_dates],
        dtype=np.int64,
    )
    g_ts = np.concatenate([ts_base, ext_ts]) if ext_dates else ts_base
    order = np.argsort(g_ts, kind="mergesort")
    dates = [dates[i] for i in order.tolist()]
    g_ts = g_ts[order]
    n = len(dates)
    d_to_i = {d: i for i, d in enumerate(dates)}
    g_ep = np.array([iso_to_epoch_day(d) for d in dates], dtype=np.int64)
    us_mkt_r = np.full(n, np.nan, dtype=np.float64)
    for d_s, r_v in zip(dates_base, ret_base.tolist(), strict=True):
        us_mkt_r[d_to_i[d_s]] = r_v
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}

    # Patch us_mkt_r on 2000-01-03 with P0-4 CRRS-free repaired cross-sectional mean!
    crrs_mean = overrides.get("us_crrs_2000_01_03_mean_ret")
    if crrs_mean is not None and "2000-01-03" in d_to_i:
        us_mkt_r[d_to_i["2000-01-03"]] = float(crrs_mean)

    # 1) Fixed-K=500 liquid core breadth (Mode A patched panels/US + Mode B split-reconciled SP500)
    core_a = _compute_panel_fixed_k_fast(
        sealed_root / "dataset_v14_complete/panels/US",
        k=500,
        top_m=10,
        cell_overrides=overrides.get("us_panel_cell_overrides"),
    )
    core_b = _compute_long_df_fixed_k(sp_df, k=500, top_m=10) if not sp_df.empty else {}
    for ds_b, rv_b in core_b.get("cs_mean", {}).items():
        gi_b = d_to_i.get(ds_b)
        if gi_b is not None and not math.isfinite(us_mkt_r[gi_b]) and math.isfinite(rv_b):
            us_mkt_r[gi_b] = rv_b

    for src_k, fn in (
        ("hhi", "w2_us_core500_hhi"),
        ("top_share", "w2_us_core500_top10_share"),
        ("cs_mean", "w2_us_core500_cs_mean"),
        ("cs_std", "w2_us_core500_cs_std"),
        ("pos_frac", "w2_us_core500_pos_frac"),
        ("med_log_dvol_usd", "w2_us_core500_med_log_dvol"),
    ):
        arr = np.full(n, np.nan, dtype=np.float64)
        a_dates, a_vals = core_a[src_k]
        for ds, v in zip(a_dates, a_vals.tolist(), strict=True):
            gi = d_to_i.get(ds)
            if gi is not None and math.isfinite(v):
                arr[gi] = v
        for ds, v in core_b.get(src_k, {}).items():
            gi = d_to_i.get(ds)
            if gi is not None and math.isfinite(v):
                arr[gi] = v
        feats[fn] = arr
        hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)
    for base_fn in ("w2_us_core500_hhi", "w2_us_core500_cs_std"):
        z = _mask_to_active_parent(causal_rolling_zscore(feats[base_fn], 252), feats[base_fn])
        feats[f"{base_fn}_z252"] = z
        hints[f"{base_fn}_z252"] = np.where(
            np.isfinite(z), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
        ).astype(np.int8)

    # 2) US Market-Return Hidden Nonlinear Physics (Entropy, Hurst, Hill, Variance Ratios, LZ)
    eq_lvl = np.ones(n, dtype=np.float64)
    for i in range(n):
        ri = us_mkt_r[i]
        eq_lvl[i] = (eq_lvl[i - 1] if i > 0 else 1.0) * (1.0 + ri if math.isfinite(ri) else 1.0)
    phys_map = {
        "w2_us_mkt_rs_hurst_63": _mask_to_active_parent(causal_rs_hurst(us_mkt_r, 63), us_mkt_r),
        "w2_us_mkt_rs_hurst_126": _mask_to_active_parent(causal_rs_hurst(us_mkt_r, 126), us_mkt_r),
        "w2_us_mkt_spec_ent_64": _mask_to_active_parent(
            causal_spectral_entropy(us_mkt_r, 64), us_mkt_r
        ),
        "w2_us_mkt_perm_ent_63": _mask_to_active_parent(
            causal_permutation_entropy(us_mkt_r, 63, order=3), us_mkt_r
        ),
        "w2_us_mkt_lz_comp_63": _mask_to_active_parent(
            causal_lempel_ziv_complexity(us_mkt_r, 63), us_mkt_r
        ),
        "w2_us_mkt_hill_left_126": _mask_to_active_parent(
            causal_hill_tail_index(us_mkt_r, 126, side="left"), us_mkt_r
        ),
        "w2_us_mkt_hill_right_126": _mask_to_active_parent(
            causal_hill_tail_index(us_mkt_r, 126, side="right"), us_mkt_r
        ),
        "w2_us_mkt_vr5_63": _mask_to_active_parent(
            causal_variance_ratio(us_mkt_r, 5, 63), us_mkt_r
        ),
        "w2_us_mkt_vr10_126": _mask_to_active_parent(
            causal_variance_ratio(us_mkt_r, 10, 126), us_mkt_r
        ),
        "w2_us_mkt_ar1_63": _mask_to_active_parent(causal_rolling_ar1(us_mkt_r, 63), us_mkt_r),
        "w2_us_mkt_skew_63": _mask_to_active_parent(causal_rolling_skew(us_mkt_r, 63), us_mkt_r),
        "w2_us_mkt_dvol_63": _mask_to_active_parent(
            causal_rolling_downside_vol(us_mkt_r, 63, ann=252.0), us_mkt_r
        ),
        "w2_us_mkt_sharpe_63": _mask_to_active_parent(
            causal_rolling_sharpe(us_mkt_r, 63, ann=252.0), us_mkt_r
        ),
        "w2_us_mkt_dd_252": _mask_to_active_parent(causal_rolling_drawdown(eq_lvl, 252), us_mkt_r),
    }
    for k, v in phys_map.items():
        feats[k] = v
        hints[k] = np.where(np.isfinite(v), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # 3) US 1-minute rescued intraday sufficient statistics (STRICT close_window sentinel mask!)
    us_1m_cols = {
        "w2_us_1m_rv_mean": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_bv_ratio": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_jv_share": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_signed_jump": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_rskew": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_rkurt": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_ofi": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_kyle_lambda": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_roll_spread": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_open30_ret": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_close30_ret": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_smart_money": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_vwap_close_sp": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_rough_h": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_rv_5m_to_1m": np.full(n, np.nan, dtype=np.float64),
        "w2_us_1m_gap_fill": np.full(n, np.nan, dtype=np.float64),
    }
    for sub in ("modeA_pre2024", "modeB_live_t0"):
        mp = (
            sealed_root
            / "v15_clean_data_layer/intraday_1m_rescued"
            / sub
            / "market_session_1m_rescued_fp64.parquet"
        )
        if not mp.exists():
            continue
        t1 = pq.read_table(mp).to_pandas()
        t1 = t1[(t1["market"] == "US") & (t1["intraday_1m_avail"] == 1)]
        if t1.empty:
            continue
        cw_bad = _is_close_window_missing_ts_sentinel_arr(
            t1["close_window_avail_ts_ns"].to_numpy(dtype=np.int64)
        )
        for idx_r, r in enumerate(t1.itertuples(index=False)):
            gi = d_to_i.get(str(r.session_date))
            if gi is None:
                continue
            rv1 = _clean_json_num(r.mean_rv_1m)
            bv1 = _clean_json_num(r.mean_bv_1m)
            jv1 = _clean_json_num(r.mean_jv_1m)
            rv5 = _clean_json_num(r.mean_rv_5m)
            o30 = _clean_json_num(r.mean_open_30m_ret)
            us_1m_cols["w2_us_1m_rv_mean"][gi] = rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(bv1):
                us_1m_cols["w2_us_1m_bv_ratio"][gi] = bv1 / rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(jv1):
                us_1m_cols["w2_us_1m_jv_share"][gi] = jv1 / rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(rv5):
                us_1m_cols["w2_us_1m_rv_5m_to_1m"][gi] = rv5 / rv1
            us_1m_cols["w2_us_1m_signed_jump"][gi] = _clean_json_num(r.mean_signed_jump)
            us_1m_cols["w2_us_1m_rskew"][gi] = _clean_json_num(r.mean_rskew_1m)
            us_1m_cols["w2_us_1m_rkurt"][gi] = _clean_json_num(r.mean_rkurt_1m)
            us_1m_cols["w2_us_1m_ofi"][gi] = _clean_json_num(r.mean_ofi_1m)
            us_1m_cols["w2_us_1m_kyle_lambda"][gi] = _clean_json_num(r.mean_kyle_lambda_1m)
            us_1m_cols["w2_us_1m_roll_spread"][gi] = _clean_json_num(r.mean_roll_spread_1m)
            us_1m_cols["w2_us_1m_open30_ret"][gi] = o30
            us_1m_cols["w2_us_1m_rough_h"][gi] = _clean_json_num(r.mean_rough_vol_h_1m)
            us_1m_cols["w2_us_1m_gap_fill"][gi] = _clean_json_num(r.mean_gap_fill_ratio)
            # CRITICAL P1-7 FIX: mask close-window stats when close_window_avail_ts_ns is sentinel!
            if not bool(cw_bad[idx_r]):
                c30 = _clean_json_num(r.mean_close_30m_ret)
                us_1m_cols["w2_us_1m_close30_ret"][gi] = c30
                us_1m_cols["w2_us_1m_vwap_close_sp"][gi] = _clean_json_num(r.mean_vwap_rel_close)
                if math.isfinite(c30) and math.isfinite(o30):
                    us_1m_cols["w2_us_1m_smart_money"][gi] = c30 - o30
    for k, v in us_1m_cols.items():
        feats[k] = v
        hints[k] = np.where(np.isfinite(v), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # US per-asset 1m cross-sectional dispersion (with sentinel mask on close_window!)
    pa_us_p = (
        sealed_root
        / "intraday_1m_extra/modeA_pre2024/per_asset_session_rescued"
        / "us_2000_2023_rescued_fp32.parquet"
    )
    if pa_us_p.exists():
        con = _new_duckdb_conn()
        try:
            padf = con.execute(
                """
                SELECT session_epoch_day AS ep,
                       STDDEV_POP(CAST(rv_1m AS DOUBLE)) AS rv_sd,
                       STDDEV_POP(CAST(ofi_1m AS DOUBLE)) AS ofi_sd,
                       STDDEV_POP(CAST(signed_jump AS DOUBLE)) AS sj_sd,
                       AVG(
                           CASE
                               WHEN close_window_avail_ts_ns NOT IN (
                                   -1, -9223372036854775808, -9223372036854775807
                               )
                                THEN CAST(vwap_zscore_close AS DOUBLE) END) AS vz_mean
                FROM read_parquet(?)
                GROUP BY 1 HAVING COUNT(*) >= 10 ORDER BY 1
                """,
                [str(pa_us_p)],
            ).df()
        finally:
            con.close()
        ep_to_i = {int(e): i for i, e in enumerate(g_ep.tolist())}
        for cname, fn in (
            ("rv_sd", "w2_us_1m_pa_rv_disp"),
            ("ofi_sd", "w2_us_1m_pa_ofi_disp"),
            ("sj_sd", "w2_us_1m_pa_sjump_disp"),
            ("vz_mean", "w2_us_1m_pa_vwapz_mean"),
        ):
            arr = np.full(n, np.nan, dtype=np.float64)
            for ep_v, vv in zip(padf["ep"].tolist(), padf[cname].tolist(), strict=True):
                gi = ep_to_i.get(int(ep_v))
                fv = _clean_json_num(vv)
                if gi is not None and math.isfinite(fv):
                    arr[gi] = fv
            feats[fn] = arr
            hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
                np.int8
            )

    # 4) SEC 8-K Items: aggregate Fri+Sat+Sun UTC filings onto next-weekday avail_date BEFORE
    # log1p / shares / z63 so weekend UTC prints never overwrite Friday (W2A4-P1-01 fix!)
    sec8k_p = v14_dir / "us_sec_8k/items.parquet"
    if sec8k_p.exists():
        con = _new_duckdb_conn()
        try:
            s8 = con.execute(
                """
                WITH base AS (
                    SELECT CAST(knowledge_date AT TIME ZONE 'UTC' AS DATE) AS d_dt,
                           cik, market_session, item_code, is_amendment
                    FROM read_parquet(?)
                    WHERE knowledge_date IS NOT NULL
                ),
                mapped AS (
                    SELECT CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d,
                           cik, market_session, item_code, is_amendment
                    FROM base
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS d,
                       COUNT(*) AS n_tot,
                       COUNT(DISTINCT cik) AS n_cik,
                       SUM(
                           CASE
                               WHEN market_session IN ('after_market', 'pre_market')
                               THEN 1 ELSE 0
                           END
                       ) AS n_ah,
                       SUM(CASE WHEN item_code = '2.02' THEN 1 ELSE 0 END) AS n_earn,
                       SUM(CASE WHEN item_code = '2.01' THEN 1 ELSE 0 END) AS n_ma,
                       SUM(CASE WHEN item_code = '5.02' THEN 1 ELSE 0 END) AS n_exec,
                       SUM(CASE WHEN item_code = '1.01' THEN 1 ELSE 0 END) AS n_mat,
                       SUM(CASE WHEN item_code = '2.06' THEN 1 ELSE 0 END) AS n_imp,
                       SUM(CASE WHEN item_code = '7.01' THEN 1 ELSE 0 END) AS n_regfd,
                       SUM(CASE WHEN item_code IN ('2.03', '2.04') THEN 1 ELSE 0 END) AS n_debt,
                       SUM(CASE WHEN is_amendment THEN 1 ELSE 0 END) AS n_amd
                FROM mapped
                GROUP BY 1 ORDER BY 1
                """,
                [str(sec8k_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in s8["d"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            nt = s8["n_tot"].to_numpy(dtype=np.float64)[km]
            log_nt = np.log1p(nt)
            _put_aligned(
                feats,
                hints,
                "w2_sec8k_total_log",
                g_ts,
                d_ok,
                log_nt,
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_sec8k_total_z63",
                g_ts,
                d_ok,
                causal_rolling_zscore(log_nt, 63),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_sec8k_ciks_log",
                g_ts,
                d_ok,
                np.log1p(s8["n_cik"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            for cname, fn in (
                ("n_ah", "w2_sec8k_afterhours_share"),
                ("n_earn", "w2_sec8k_earn202_share"),
                ("n_ma", "w2_sec8k_ma201_share"),
                ("n_exec", "w2_sec8k_exec502_share"),
                ("n_mat", "w2_sec8k_mat101_share"),
                ("n_imp", "w2_sec8k_imp206_share"),
                ("n_regfd", "w2_sec8k_regfd701_share"),
                ("n_debt", "w2_sec8k_debt_share"),
                ("n_amd", "w2_sec8k_amend_share"),
            ):
                sh_v = safe_div_f64(s8[cname].to_numpy(dtype=np.float64)[km], nt, eps=1.0)
                _put_aligned(
                    feats,
                    hints,
                    fn,
                    g_ts,
                    d_ok,
                    sh_v,
                    bday_lag=0,
                    hour_utc=12,
                    max_staleness_days=10,
                )

    # 5) EDGAR Filings & XBRL Pit Carry Facts (aggregate Fri+Sat+Sun onto next-weekday avail_date!)
    edg_p = v14_dir / "edgar_xbrl_carry/edgar_filings_2000_2023.parquet"
    if edg_p.exists():
        con = _new_duckdb_conn()
        try:
            ef = con.execute(
                """
                WITH base AS (
                    SELECT TRY_CAST(LEFT(CAST(filing_date AS VARCHAR), 10) AS DATE) AS d_dt, form
                    FROM read_parquet(?)
                    WHERE filing_date IS NOT NULL
                ),
                mapped AS (
                    SELECT CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d,
                           form
                    FROM base
                    WHERE d_dt IS NOT NULL
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS d,
                       COUNT(*) AS n_all,
                       SUM(CASE WHEN form IN ('10-K','10-K/A') THEN 1 ELSE 0 END) AS n_10k,
                       SUM(CASE WHEN form IN ('10-Q','10-Q/A') THEN 1 ELSE 0 END) AS n_10q
                FROM mapped
                GROUP BY 1 ORDER BY 1
                """,
                [str(edg_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in ef["d"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            _put_aligned(
                feats,
                hints,
                "w2_edgar_filings_log",
                g_ts,
                d_ok,
                np.log1p(ef["n_all"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_edgar_10k_log",
                g_ts,
                d_ok,
                np.log1p(ef["n_10k"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_edgar_10q_log",
                g_ts,
                d_ok,
                np.log1p(ef["n_10q"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )

    xbrl_p = v14_dir / "edgar_xbrl_carry/us_pit_carry_facts.parquet"
    if xbrl_p.exists():
        con = _new_duckdb_conn()
        try:
            xb = con.execute(
                """
                WITH base AS (
                    SELECT TRY_CAST(LEFT(CAST(filed AS VARCHAR), 10) AS DATE) AS d_dt, cik
                    FROM read_parquet(?)
                    WHERE filed IS NOT NULL
                ),
                mapped AS (
                    SELECT CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d,
                           cik
                    FROM base
                    WHERE d_dt IS NOT NULL
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS d,
                       COUNT(*) AS n_facts,
                       COUNT(DISTINCT cik) AS n_ciks
                FROM mapped
                GROUP BY 1 ORDER BY 1
                """,
                [str(xbrl_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in xb["d"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            _put_aligned(
                feats,
                hints,
                "w2_xbrl_facts_log",
                g_ts,
                d_ok,
                np.log1p(xb["n_facts"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_xbrl_ciks_log",
                g_ts,
                d_ok,
                np.log1p(xb["n_ciks"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=15,
            )

    # 6) Earnings Calls: aggregate Fri+Sat+Sun calls onto next-weekday avail_date BEFORE
    # call-weighted guidance/beat shares & ma21 (W2A4-P1-01 fix!)
    ec_p = v14_dir / "us_earnings_calls/episodes_pre2024.parquet"
    if ec_p.exists():
        con = _new_duckdb_conn()
        try:
            ec = con.execute(
                """
                WITH base AS (
                    SELECT TRY_CAST(LEFT(CAST(date AS VARCHAR), 10) AS DATE) AS d_dt,
                           guidance_mentioned, beat_mentioned
                    FROM read_parquet(?)
                    WHERE date IS NOT NULL
                ),
                mapped AS (
                    SELECT CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d,
                           guidance_mentioned, beat_mentioned
                    FROM base
                    WHERE d_dt IS NOT NULL
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS d,
                       COUNT(*) AS n_calls,
                       AVG(CASE WHEN guidance_mentioned THEN 1.0 ELSE 0.0 END) AS guid_sh,
                       AVG(CASE WHEN beat_mentioned THEN 1.0 ELSE 0.0 END) AS beat_sh
                FROM mapped
                GROUP BY 1 ORDER BY 1
                """,
                [str(ec_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in ec["d"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            nc = np.log1p(ec["n_calls"].to_numpy(dtype=np.float64)[km])
            _put_aligned(
                feats,
                hints,
                "w2_ecall_count_log",
                g_ts,
                d_ok,
                nc,
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_ecall_guidance_ma21",
                g_ts,
                d_ok,
                causal_rolling_mean(ec["guid_sh"].to_numpy(dtype=np.float64)[km], 21),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                "w2_ecall_beat_ma21",
                g_ts,
                d_ok,
                causal_rolling_mean(ec["beat_sh"].to_numpy(dtype=np.float64)[km], 21),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=15,
            )

    # 7) FOMC Calendar (STRICT knowledge_date <= g_ep[i] — ZERO emergency-meeting leak! P0-2!)
    fcal_p = v14_dir / "us_fomc/ziplime_fomc_calendar_pre2024.parquet"
    if fcal_p.exists():
        con = _new_duckdb_conn()
        try:
            fc_df = con.execute(
                """
                SELECT LEFT(CAST(meeting_end_date AS VARCHAR), 10) AS md,
                       strftime(knowledge_date AT TIME ZONE 'UTC', '%Y-%m-%d') AS kd
                FROM read_parquet(?)
                WHERE meeting_end_date IS NOT NULL AND knowledge_date IS NOT NULL
                """,
                [str(fcal_p)],
            ).df()
        finally:
            con.close()
        m_eps_l: list[int] = []
        k_eps_l: list[int] = []
        for r in fc_df.itertuples(index=False):
            dm, dk = _flex_parse_date(r.md), _flex_parse_date(r.kd)
            if dm is not None and dk is not None:
                m_eps_l.append((dm - EPOCH_1970).days)
                k_eps_l.append((dk - EPOCH_1970).days)
        if m_eps_l:
            m_eps = np.array(m_eps_l, dtype=np.int64)
            k_eps = np.array(k_eps_l, dtype=np.int64)
            min_k = int(np.min(k_eps))
            max_m = int(np.max(m_eps))
            d_next = np.full(n, np.nan, dtype=np.float64)
            d_last = np.full(n, np.nan, dtype=np.float64)
            pre_drift = np.full(n, np.nan, dtype=np.float64)
            for i in range(n):
                ge = int(g_ep[i])
                if ge < min_k or ge > max_m + 60:
                    continue
                known = k_eps <= ge
                if not bool(np.any(known)):
                    continue
                mk = m_eps[known]
                fut = mk[mk >= ge]
                pst = mk[mk <= ge]
                if fut.size > 0:
                    dn = float(int(np.min(fut)) - ge)
                    if dn <= 120.0:
                        d_next[i] = dn
                        pre_drift[i] = 1.0 if 0.0 <= dn <= 2.0 else 0.0
                if pst.size > 0:
                    dl = float(ge - int(np.max(pst)))
                    if dl <= 120.0:
                        d_last[i] = dl
            for fn, arr in (
                ("w2_fomc_days_to_next", d_next),
                ("w2_fomc_days_since_last", d_last),
                ("w2_fomc_pre_drift_flag", pre_drift),
            ):
                feats[fn] = arr
                hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
                    np.int8
                )

    # FOMC Votes, Dot Plot, SEP (strict UTC TIMESTAMPTZ!)
    fvot_p = v14_dir / "us_fomc/ziplime_fomc_votes_pre2024.parquet"
    if fvot_p.exists():
        con = _new_duckdb_conn()
        try:
            vdf = con.execute(
                """
                SELECT strftime(knowledge_date AT TIME ZONE 'UTC', '%Y-%m-%d') AS kd,
                       COUNT(*) AS n_v,
                       SUM(CASE WHEN dissent THEN 1 ELSE 0 END) AS n_dis
                FROM read_parquet(?)
                WHERE knowledge_date IS NOT NULL
                GROUP BY 1 ORDER BY 1
                """,
                [str(fvot_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in vdf["kd"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            d_sh = safe_div_f64(
                vdf["n_dis"].to_numpy(dtype=np.float64)[km],
                vdf["n_v"].to_numpy(dtype=np.float64)[km],
                eps=1.0,
            )
            _put_aligned(
                feats,
                hints,
                "w2_fomc_dissent_share",
                g_ts,
                d_ok,
                d_sh,
                bday_lag=0,
                max_staleness_days=90,
            )
            _put_aligned(
                feats,
                hints,
                "w2_fomc_dissent_count",
                g_ts,
                d_ok,
                vdf["n_dis"].to_numpy(dtype=np.float64)[km],
                bday_lag=0,
                max_staleness_days=90,
            )

    fdot_p = v14_dir / "us_fomc/ziplime_fomc_dot_plot_pre2024.parquet"
    if fdot_p.exists():
        con = _new_duckdb_conn()
        try:
            ddf = con.execute(
                """
                SELECT strftime(knowledge_date AT TIME ZONE 'UTC', '%Y-%m-%d') AS kd,
                       SUM(CAST(rate_level AS DOUBLE) * CAST(dot_count AS DOUBLE))
                       / NULLIF(SUM(CAST(dot_count AS DOUBLE)), 0) AS wmean,
                       MAX(CAST(rate_level AS DOUBLE)) - MIN(CAST(rate_level AS DOUBLE)) AS rng
                FROM read_parquet(?)
                WHERE knowledge_date IS NOT NULL AND rate_level IS NOT NULL AND dot_count > 0
                GROUP BY 1 ORDER BY 1
                """,
                [str(fdot_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in ddf["kd"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            _put_aligned(
                feats,
                hints,
                "w2_fomc_dot_wmean",
                g_ts,
                d_ok,
                ddf["wmean"].to_numpy(dtype=np.float64)[km],
                bday_lag=0,
                max_staleness_days=140,
            )
            _put_aligned(
                feats,
                hints,
                "w2_fomc_dot_disp_rng",
                g_ts,
                d_ok,
                ddf["rng"].to_numpy(dtype=np.float64)[km],
                bday_lag=0,
                max_staleness_days=140,
            )

    fsep_p = v14_dir / "us_fomc/ziplime_fomc_sep_pre2024.parquet"
    if fsep_p.exists():
        con = _new_duckdb_conn()
        try:
            spdf = con.execute(
                """
                SELECT strftime(knowledge_date AT TIME ZONE 'UTC', '%Y-%m-%d') AS kd,
                       variable,
                       AVG(CAST(median AS DOUBLE)) AS med,
                       AVG(CAST(range_high AS DOUBLE) - CAST(range_low AS DOUBLE)) AS rng
                FROM read_parquet(?)
                WHERE knowledge_date IS NOT NULL AND median IS NOT NULL
                GROUP BY 1, 2 ORDER BY 2, 1
                """,
                [str(fsep_p)],
            ).df()
        finally:
            con.close()
        for var, short in (
            ("real_gdp_growth", "gdp"),
            ("unemployment_rate", "unemp"),
            ("core_pce_inflation", "cpce"),
            ("federal_funds_rate", "ffr"),
        ):
            sub = spdf[spdf["variable"] == var]
            sd = [_flex_parse_date(x) for x in sub["kd"].tolist()]
            km = [i for i, x in enumerate(sd) if x is not None]
            if km:
                d_ok = [sd[i] for i in km if sd[i] is not None]
                _put_aligned(
                    feats,
                    hints,
                    f"w2_fomc_sep_{short}_med",
                    g_ts,
                    d_ok,
                    sub["med"].to_numpy(dtype=np.float64)[km],
                    bday_lag=0,
                    max_staleness_days=140,
                )

    # 8) Benzinga News intensity (2009..2023): aggregate Fri+Sat+Sun onto next-weekday avail_date
    # BEFORE log1p / z63 / distinct stock count (W2A4-P1-01 fix!)
    bz_p = v14_dir / "us_news_benzinga/us_news_benzinga_partner_dedup_2009_2023.parquet"
    if bz_p.exists():
        con = _new_duckdb_conn()
        try:
            bz = con.execute(
                """
                WITH base AS (
                    SELECT TRY_CAST(LEFT(CAST(date_str AS VARCHAR), 10) AS DATE) AS d_dt, stock
                    FROM read_parquet(?)
                    WHERE date_str IS NOT NULL
                ),
                mapped AS (
                    SELECT CASE
                               WHEN EXTRACT(ISODOW FROM d_dt) = 5 THEN d_dt + INTERVAL 3 DAY
                               WHEN EXTRACT(ISODOW FROM d_dt) = 6 THEN d_dt + INTERVAL 2 DAY
                               ELSE d_dt + INTERVAL 1 DAY
                           END AS av_d,
                           stock
                    FROM base
                    WHERE d_dt IS NOT NULL
                )
                SELECT strftime(av_d, '%Y-%m-%d') AS d,
                       COUNT(*) AS n_news,
                       COUNT(DISTINCT stock) AS n_stk
                FROM mapped
                GROUP BY 1 ORDER BY 1
                """,
                [str(bz_p)],
            ).df()
        finally:
            con.close()
        sd = [_flex_parse_date(x) for x in bz["d"].tolist()]
        km = [i for i, x in enumerate(sd) if x is not None]
        if km:
            d_ok = [sd[i] for i in km if sd[i] is not None]
            ln = np.log1p(bz["n_news"].to_numpy(dtype=np.float64)[km])
            _put_aligned(
                feats,
                hints,
                "w2_benzinga_news_log",
                g_ts,
                d_ok,
                ln,
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_benzinga_news_z63",
                g_ts,
                d_ok,
                causal_rolling_zscore(ln, 63),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_benzinga_stocks_log",
                g_ts,
                d_ok,
                np.log1p(bz["n_stk"].to_numpy(dtype=np.float64)[km]),
                bday_lag=0,
                hour_utc=12,
                max_staleness_days=10,
            )

    # 9) CFTC COT curated macro universe (BOTH Mode A + Mode B sealed + filtered live zips! P1-6!)
    for kind, fname, codes, c1, c2, pfx in (
        (
            "tff",
            "cftc_cot_tff_macro.parquet",
            CFTC_TFF_MACRO_CODES,
            "net_lev_pct_oi",
            "net_asset_mgr_pct_oi",
            "w2_cftc_tff",
        ),
        (
            "disagg",
            "cftc_cot_disagg_macro.parquet",
            CFTC_DISAGG_MACRO_CODES,
            "net_mmoney_pct_oi",
            "net_prod_merc_pct_oi",
            "w2_cftc_disagg",
        ),
    ):
        parts_df = []
        for sub in ("modeA_pre2024", "modeB_2024plus"):
            cp = sealed_root / f"v15_high_density_sources/{sub}/pack2_cftc_cot/{fname}"
            if cp.exists():
                parts_df.append(
                    pq.read_table(
                        cp,
                        columns=["obs_date", "avail_ts_ns", "cftc_code", "open_interest", c1, c2],
                    ).to_pandas()
                )
        by_av: dict[int, list[tuple[float, float, float]]] = {}
        max_obs_d = dt.date(1900, 1, 1)
        if parts_df:
            cdf = pd.concat(parts_df, ignore_index=True)
            cdf["code_z"] = cdf["cftc_code"].astype(str).str.strip().str.zfill(6)
            cdf = cdf[cdf["code_z"].isin(codes)]
            for r in cdf.itertuples(index=False):
                do = _flex_parse_date(r.obs_date)
                if do is not None and do > max_obs_d:
                    max_obs_d = do
                av_i = int(r.avail_ts_ns)
                v1 = _clean_json_num(getattr(r, c1))
                v2 = _clean_json_num(getattr(r, c2))
                oi = _clean_json_num(r.open_interest)
                if math.isfinite(v1) and math.isfinite(v2) and math.isfinite(oi) and oi > 0.0:
                    by_av.setdefault(av_i, []).append((v1, v2, oi))
        # Supplement any weeks strictly newer than sealed max from live CFTC zips (same codes!)
        zip_pfx = "fut_fin_txt" if kind == "tff" else "fut_disagg_txt"
        live_cftc = _parse_cftc_zip_net_pos(
            [raw_dir / f"cftc/{zip_pfx}_{yr}.zip" for yr in (2024, 2025, 2026)],
            kind=kind,
            allowed_codes=codes,
        )
        if by_av:
            sa = sorted(by_av.keys())
            m1_l = [float(np.mean([t[0] for t in by_av[a]])) for a in sa]
            d1_l = [
                float(np.std([t[0] for t in by_av[a]], ddof=0)) if len(by_av[a]) >= 2 else math.nan
                for a in sa
            ]
            m2_l = [float(np.mean([t[1] for t in by_av[a]])) for a in sa]
            oi_l = [math.log1p(sum(t[2] for t in by_av[a])) for a in sa]
            k1_nm = "net_lev" if kind == "tff" else "net_mmoney"
            k2_nm = "net_amgr" if kind == "tff" else "net_prod"
            if f"{k1_nm}_mean" in live_cftc:
                l_dates, l_m1 = live_cftc[f"{k1_nm}_mean"]
                _, l_d1 = live_cftc[f"{k1_nm}_disp"]
                _, l_m2 = live_cftc[f"{k2_nm}_mean"]
                _, l_oi = live_cftc["oi_log_sum"]
                for j, ld in enumerate(l_dates):
                    if ld > max_obs_d:
                        # Tuesday report -> Friday release -> next bday 12:00Z (+4 bdays safe)
                        av_ns = date_to_utc_ns(add_business_days(ld, 4), hour=12, minute=0)
                        sa.append(av_ns)
                        m1_l.append(float(l_m1[j]))
                        d1_l.append(float(l_d1[j]))
                        m2_l.append(float(l_m2[j]))
                        oi_l.append(float(l_oi[j]))
            av_arr = np.array(sa, dtype=np.int64)
            m1_a = np.array(m1_l, dtype=np.float64)
            for sfx, vec in (
                (f"{k1_nm}_mean", m1_a),
                (f"{k1_nm}_z52w", causal_rolling_zscore(m1_a, 52)),
                (f"{k1_nm}_disp", np.array(d1_l, dtype=np.float64)),
                (f"{k2_nm}_mean", np.array(m2_l, dtype=np.float64)),
                ("oi_log_sum", np.array(oi_l, dtype=np.float64)),
            ):
                vv, ee, _ = pit_asof_align_fp64(g_ts, av_arr, vec, max_staleness_days=30)
                feats[f"{pfx}_{sfx}"] = vv
                hints[f"{pfx}_{sfx}"] = ee

    # 10) Cyclical calendar harmonics (dow / 7.0 so pre-1952 NYSE Saturdays != Monday! — P2-7!)
    d_objs = [parse_strict_iso_date(d) for d in dates]
    dow = np.array([d.weekday() for d in d_objs], dtype=np.float64)
    mo = np.array([d.month for d in d_objs], dtype=np.float64)
    doy = np.array([d.timetuple().tm_yday for d in d_objs], dtype=np.float64)
    dom = np.array([d.day for d in d_objs], dtype=np.float64)
    cal_map = {
        "w2_us_cal_dow_sin": np.sin(2.0 * math.pi * dow / 7.0),
        "w2_us_cal_dow_cos": np.cos(2.0 * math.pi * dow / 7.0),
        "w2_us_cal_month_sin": np.sin(2.0 * math.pi * (mo - 1.0) / 12.0),
        "w2_us_cal_month_cos": np.cos(2.0 * math.pi * (mo - 1.0) / 12.0),
        "w2_us_cal_doy_sin": np.sin(2.0 * math.pi * (doy - 1.0) / 365.25),
        "w2_us_cal_doy_cos": np.cos(2.0 * math.pi * (doy - 1.0) / 365.25),
        "w2_us_cal_turn_of_month": ((dom <= 3.0) | (dom >= 28.0)).astype(np.float64),
        "w2_us_cal_qtr_end_month": np.isin(mo, [3.0, 6.0, 9.0, 12.0]).astype(np.float64),
    }
    for k, v in cal_map.items():
        feats[k] = v
        hints[k] = np.full(n, PRESENCE_FRESH, dtype=np.int8)

    tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
            "market": pa.array(["US"] * n, type=pa.large_string()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={
            "overlay_pack": "w2_us_equity_physics_intraday",
            "modeB_sp500_survivorship_caveat": "SP500_CONSTITUENTS_MIT_HF",
        },
    )
    return tbl, {"n_candidate_features": len(feats)}


def _build_overlay_5_cn_ashare_physics(
    sealed_root: Path,
    v14_dir: Path,
    repairs_dir: Path,
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 5: CN A-share core-800 breadth, board limits, 1m, CGB, NBS (month-end!), PIT."""
    dates_base, ts_base, ret_base = _load_market_grid(sealed_root, "CN")
    cn_mb_p = repairs_dir / "cn_modeB_daily_2024_2026_clean.parquet"
    cn_mb_df = (
        pq.read_table(
            cn_mb_p,
            columns=["session_date", "ticker", "close", "volume", "ret_close_causal_reconciled"],
        ).to_pandas()
        if cn_mb_p.exists()
        else pd.DataFrame()
    )

    # Extend CN Mode B grid strictly beyond 2024-12-31 through 2026-08-07!
    base_set = set(dates_base)
    ext_dates: list[str] = []
    if not cn_mb_df.empty:
        ext_dates = sorted(
            d for d in cn_mb_df["session_date"].unique().tolist() if d not in base_set
        )
    dates = list(dates_base) + ext_dates
    ext_ts = np.array(
        [date_to_utc_ns(parse_strict_iso_date(d), hour=7, minute=0) for d in ext_dates],
        dtype=np.int64,
    )
    g_ts = np.concatenate([ts_base, ext_ts]) if ext_dates else ts_base
    order = np.argsort(g_ts, kind="mergesort")
    dates = [dates[i] for i in order.tolist()]
    g_ts = g_ts[order]
    n = len(dates)
    d_to_i = {d: i for i, d in enumerate(dates)}
    cn_mkt_r = np.full(n, np.nan, dtype=np.float64)
    for d, r in zip(dates_base, ret_base.tolist(), strict=True):
        cn_mkt_r[d_to_i[d]] = r

    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}

    # PIT DEXCHUS for true USD dollar-volume scaling
    fx_a = pq.read_table(
        sealed_root / "v15_high_density_sources/modeA_pre2024/pack1_fred/fred_DEXCHUS.parquet",
        columns=["avail_ts_ns", "value"],
    )
    fx_b_p = sealed_root / "v15_high_density_sources/modeB_2024plus/pack1_fred/fred_DEXCHUS.parquet"
    if fx_b_p.exists():
        fx_b = pq.read_table(fx_b_p, columns=["avail_ts_ns", "value"])
        fx_av = np.concatenate(
            [
                fx_a["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
                fx_b["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64),
            ]
        )
        fx_vl = np.concatenate(
            [
                fx_a["value"].to_numpy(zero_copy_only=False).astype(np.float64),
                fx_b["value"].to_numpy(zero_copy_only=False).astype(np.float64),
            ]
        )
    else:
        fx_av = fx_a["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        fx_vl = fx_a["value"].to_numpy(zero_copy_only=False).astype(np.float64)
    fx_grid, _, _ = pit_asof_align_fp64(g_ts, fx_av, fx_vl, max_staleness_days=60)
    fx_map = {d: float(v) for d, v in zip(dates, fx_grid.tolist(), strict=True) if math.isfinite(v)}

    cn_p = sealed_root / "dataset_v14_complete/panels/CN"
    cn_ep = np.load(cn_p / "session_epochs.npy").astype(np.int64)
    cn_p_fx = np.array([fx_map.get(epoch_day_to_iso(int(e)), math.nan) for e in cn_ep])

    # 1) Core-800 fixed-K breadth + board-exact CN daily limit bands (P2-10 & P1-3!)
    core_a = _compute_panel_fixed_k_fast(
        cn_p, k=800, top_m=10, fx_divisors=cn_p_fx, compute_cn_limits=True
    )
    core_b = _compute_long_df_fixed_k(
        cn_mb_df, k=800, top_m=10, fx_map=fx_map, compute_cn_limits=True
    )
    for src_k, fn in (
        ("hhi", "w2_cn_core800_hhi"),
        ("top_share", "w2_cn_core800_top10_share"),
        ("cs_mean", "w2_cn_core800_cs_mean"),
        ("cs_std", "w2_cn_core800_cs_std"),
        ("pos_frac", "w2_cn_core800_pos_frac"),
        ("med_log_dvol_usd", "w2_cn_core800_med_log_dvol_usd"),
        ("lim_up_frac", "w2_cn_board_lim_up_frac"),
        ("lim_dn_frac", "w2_cn_board_lim_dn_frac"),
    ):
        arr = np.full(n, np.nan, dtype=np.float64)
        ad, av = core_a[src_k]
        for ds, v in zip(ad, av.tolist(), strict=True):
            gi = d_to_i.get(ds)
            if gi is not None and math.isfinite(v):
                arr[gi] = v
        for ds, v in core_b.get(src_k, {}).items():
            gi = d_to_i.get(ds)
            if gi is not None and math.isfinite(v):
                arr[gi] = v
        feats[fn] = arr
        hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)
    for ds, v in core_b.get("cs_mean", {}).items():
        gi = d_to_i.get(ds)
        if gi is not None and not math.isfinite(cn_mkt_r[gi]) and math.isfinite(v):
            cn_mkt_r[gi] = v
    lim_imb = feats["w2_cn_board_lim_up_frac"] - feats["w2_cn_board_lim_dn_frac"]
    feats["w2_cn_board_lim_imb"] = lim_imb
    hints["w2_cn_board_lim_imb"] = combine_era_hints(
        hints["w2_cn_board_lim_up_frac"], hints["w2_cn_board_lim_dn_frac"]
    )
    z_hhi = _mask_to_active_parent(
        causal_rolling_zscore(feats["w2_cn_core800_hhi"], 252), feats["w2_cn_core800_hhi"]
    )
    feats["w2_cn_core800_hhi_z252"] = z_hhi
    hints["w2_cn_core800_hhi_z252"] = np.where(
        np.isfinite(z_hhi), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
    ).astype(np.int8)

    # 2) CN Market-Return Hidden Nonlinear Physics
    eq_lvl = np.ones(n, dtype=np.float64)
    for i in range(n):
        ri = cn_mkt_r[i]
        eq_lvl[i] = (eq_lvl[i - 1] if i > 0 else 1.0) * (1.0 + ri if math.isfinite(ri) else 1.0)
    for k, v in (
        ("w2_cn_mkt_rs_hurst_63", _mask_to_active_parent(causal_rs_hurst(cn_mkt_r, 63), cn_mkt_r)),
        (
            "w2_cn_mkt_spec_ent_64",
            _mask_to_active_parent(causal_spectral_entropy(cn_mkt_r, 64), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_perm_ent_63",
            _mask_to_active_parent(causal_permutation_entropy(cn_mkt_r, 63, order=3), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_lz_comp_63",
            _mask_to_active_parent(causal_lempel_ziv_complexity(cn_mkt_r, 63), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_hill_left_126",
            _mask_to_active_parent(causal_hill_tail_index(cn_mkt_r, 126, side="left"), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_hill_right_126",
            _mask_to_active_parent(causal_hill_tail_index(cn_mkt_r, 126, side="right"), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_vr5_63",
            _mask_to_active_parent(causal_variance_ratio(cn_mkt_r, 5, 63), cn_mkt_r),
        ),
        ("w2_cn_mkt_ar1_63", _mask_to_active_parent(causal_rolling_ar1(cn_mkt_r, 63), cn_mkt_r)),
        ("w2_cn_mkt_skew_63", _mask_to_active_parent(causal_rolling_skew(cn_mkt_r, 63), cn_mkt_r)),
        (
            "w2_cn_mkt_dvol_63",
            _mask_to_active_parent(causal_rolling_downside_vol(cn_mkt_r, 63, ann=242.0), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_sharpe_63",
            _mask_to_active_parent(causal_rolling_sharpe(cn_mkt_r, 63, ann=242.0), cn_mkt_r),
        ),
        (
            "w2_cn_mkt_dd_252",
            _mask_to_active_parent(causal_rolling_drawdown(eq_lvl, 252), cn_mkt_r),
        ),
    ):
        feats[k] = v
        hints[k] = np.where(np.isfinite(v), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # 3) CN 1m rescued intraday statistics (STRICT close_window sentinel mask incl. 2026-08-07!)
    cn_1m = {
        "w2_cn_1m_rv_mean": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_bv_ratio": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_jv_share": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_signed_jump": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_rskew": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_ofi": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_kyle_lambda": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_roll_spread": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_open30_ret": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_close30_ret": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_pm_minus_am_ret": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_vwap_close_sp": np.full(n, np.nan, dtype=np.float64),
        "w2_cn_1m_rough_h": np.full(n, np.nan, dtype=np.float64),
    }
    for sub in ("modeA_pre2024", "modeB_live_t0"):
        mp = (
            sealed_root
            / "v15_clean_data_layer/intraday_1m_rescued"
            / sub
            / "market_session_1m_rescued_fp64.parquet"
        )
        if not mp.exists():
            continue
        t1 = pq.read_table(mp).to_pandas()
        t1 = t1[(t1["market"] == "CN") & (t1["intraday_1m_avail"] == 1)]
        if t1.empty:
            continue
        cw_bad = _is_close_window_missing_ts_sentinel_arr(
            t1["close_window_avail_ts_ns"].to_numpy(dtype=np.int64)
        )
        for idx_r, r in enumerate(t1.itertuples(index=False)):
            gi = d_to_i.get(str(r.session_date))
            if gi is None:
                continue
            rv1 = _clean_json_num(r.mean_rv_1m)
            bv1 = _clean_json_num(r.mean_bv_1m)
            jv1 = _clean_json_num(r.mean_jv_1m)
            o30 = _clean_json_num(r.mean_open_30m_ret)
            cn_1m["w2_cn_1m_rv_mean"][gi] = rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(bv1):
                cn_1m["w2_cn_1m_bv_ratio"][gi] = bv1 / rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(jv1):
                cn_1m["w2_cn_1m_jv_share"][gi] = jv1 / rv1
            cn_1m["w2_cn_1m_signed_jump"][gi] = _clean_json_num(r.mean_signed_jump)
            cn_1m["w2_cn_1m_rskew"][gi] = _clean_json_num(r.mean_rskew_1m)
            cn_1m["w2_cn_1m_ofi"][gi] = _clean_json_num(r.mean_ofi_1m)
            cn_1m["w2_cn_1m_kyle_lambda"][gi] = _clean_json_num(r.mean_kyle_lambda_1m)
            cn_1m["w2_cn_1m_roll_spread"][gi] = _clean_json_num(r.mean_roll_spread_1m)
            cn_1m["w2_cn_1m_open30_ret"][gi] = o30
            cn_1m["w2_cn_1m_rough_h"][gi] = _clean_json_num(r.mean_rough_vol_h_1m)
            # CRITICAL P1-7 FIX: mask close-window stats when close_window_avail_ts_ns is sentinel!
            if not bool(cw_bad[idx_r]):
                c30 = _clean_json_num(r.mean_close_30m_ret)
                cn_1m["w2_cn_1m_close30_ret"][gi] = c30
                cn_1m["w2_cn_1m_vwap_close_sp"][gi] = _clean_json_num(r.mean_vwap_rel_close)
                if math.isfinite(c30) and math.isfinite(o30):
                    cn_1m["w2_cn_1m_pm_minus_am_ret"][gi] = c30 - o30
    for k, v in cn_1m.items():
        feats[k] = v
        hints[k] = np.where(np.isfinite(v), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # 4) ChinaBond CGB curve, AAA credit spread, LPR & SHIBOR
    mcn = v14_dir / "macros_cn"
    cgb_p = mcn / "chinabond_cgb_curve.parquet"
    if cgb_p.exists():
        cgb_df = pq.read_table(cgb_p).to_pandas()
        gov = cgb_df[cgb_df["curve_name"] == "中债国债收益率曲线"].sort_values("date")
        mtn = cgb_df[cgb_df["curve_name"] == "中债中短期票据收益率曲线(AAA)"].sort_values("date")
        gov_s: dict[str, tuple[list[dt.date], np.ndarray]] = {}
        for col in ("y_3m", "y_1y", "y_3y", "y_5y", "y_10y", "y_30y"):
            if col not in gov.columns:
                continue
            mp = {
                do: _clean_json_num(v)
                for do, v in zip(
                    (_flex_parse_date(x) for x in gov["date"].tolist()),
                    gov[col].tolist(),
                    strict=True,
                )
                if do is not None and math.isfinite(_clean_json_num(v))
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                gov_s[col] = (sd, sv)
                _put_aligned(
                    feats,
                    hints,
                    f"w2_cn_cgb_{col}",
                    g_ts,
                    sd,
                    sv,
                    bday_lag=1,
                    hour_utc=6,
                    max_staleness_days=20,
                )
                if col in ("y_1y", "y_10y"):
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_cn_cgb_{col}_chg21d",
                        g_ts,
                        sd,
                        causal_diff(sv, 21),
                        bday_lag=1,
                        hour_utc=6,
                        max_staleness_days=20,
                    )
        if {"y_10y", "y_1y"}.issubset(gov_s):
            cd, y10, y1 = _align_native_pair(*gov_s["y_10y"], *gov_s["y_1y"])
            _put_aligned(
                feats,
                hints,
                "w2_cn_cgb_slope_10_1",
                g_ts,
                cd,
                y10 - y1,
                bday_lag=1,
                hour_utc=6,
                max_staleness_days=20,
            )
        if {"y_30y", "y_5y"}.issubset(gov_s):
            cd, y30, y5 = _align_native_pair(*gov_s["y_30y"], *gov_s["y_5y"])
            _put_aligned(
                feats,
                hints,
                "w2_cn_cgb_slope_30_5",
                g_ts,
                cd,
                y30 - y5,
                bday_lag=1,
                hour_utc=6,
                max_staleness_days=20,
            )
        for col in ("y_1y", "y_5y"):
            if col in mtn.columns and col in gov_s:
                mp_m = {
                    do: _clean_json_num(v)
                    for do, v in zip(
                        (_flex_parse_date(x) for x in mtn["date"].tolist()),
                        mtn[col].tolist(),
                        strict=True,
                    )
                    if do is not None and math.isfinite(_clean_json_num(v))
                }
                if mp_m:
                    sdm = sorted(mp_m.keys())
                    cd, am, gv = _align_native_pair(
                        sdm, np.array([mp_m[d] for d in sdm]), *gov_s[col]
                    )
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_cn_aaa_mtn_spread_{col}",
                        g_ts,
                        cd,
                        am - gv,
                        bday_lag=1,
                        hour_utc=6,
                        max_staleness_days=20,
                    )

    lpr_p = mcn / "em_lpr_pboc_rate.parquet"
    if lpr_p.exists():
        ldf = pq.read_table(lpr_p).to_pandas()
        for col, fn in (("LPR1Y", "w2_cn_lpr_1y"), ("LPR5Y", "w2_cn_lpr_5y")):
            if col in ldf.columns:
                mp = {
                    do: _clean_json_num(v)
                    for do, v in zip(
                        (_flex_parse_date(x) for x in ldf["date"].tolist()),
                        ldf[col].tolist(),
                        strict=True,
                    )
                    if do is not None and math.isfinite(_clean_json_num(v))
                }
                if mp:
                    sd = sorted(mp.keys())
                    _put_aligned(
                        feats,
                        hints,
                        fn,
                        g_ts,
                        sd,
                        np.array([mp[d] for d in sd]),
                        bday_lag=1,
                        hour_utc=6,
                        max_staleness_days=60,
                    )

    # 5) ALL 11 CN NBS monthly/quarterly files + MOFCOM TSF (STRICT to_month_end=True! — P0-1 FIX!)
    nbs_specs = (
        ("em_nbs_pmi.parquet", "MAKE_INDEX", "w2_cn_nbs_pmi_mfg", 5, 65),
        ("em_nbs_pmi.parquet", "NMAKE_INDEX", "w2_cn_nbs_pmi_nonmfg", 5, 65),
        ("em_nbs_cpi.parquet", "NATIONAL_SAME", "w2_cn_nbs_cpi_yoy", 20, 75),
        ("em_nbs_cpi.parquet", "NATIONAL_SEQUENTIAL", "w2_cn_nbs_cpi_mom", 20, 75),
        ("em_nbs_ppi.parquet", "BASE_SAME", "w2_cn_nbs_ppi_yoy", 20, 75),
        ("em_nbs_indus_grow.parquet", "BASE_SAME", "w2_cn_nbs_indus_yoy", 25, 85),
        ("em_nbs_total_retail.parquet", "RETAIL_TOTAL_SAME", "w2_cn_nbs_retail_yoy", 25, 85),
        ("em_nbs_asset_invest.parquet", "BASE_SAME", "w2_cn_nbs_fai_yoy", 25, 85),
        ("em_nbs_currency_supply.parquet", "BASIC_CURRENCY_SAME", "w2_cn_nbs_m2_yoy", 20, 75),
        ("em_nbs_currency_supply.parquet", "CURRENCY_SAME", "w2_cn_nbs_m1_yoy", 20, 75),
        ("em_nbs_rmb_loan.parquet", "RMB_LOAN_SAME", "w2_cn_nbs_rmb_loan_yoy", 20, 75),
        ("em_nbs_customs.parquet", "EXIT_BASE_SAME", "w2_cn_nbs_exports_yoy", 20, 75),
        ("em_nbs_customs.parquet", "IMPORT_BASE_SAME", "w2_cn_nbs_imports_yoy", 20, 75),
        ("em_nbs_gold_currency.parquet", "FOREX_SAME", "w2_cn_nbs_fx_res_yoy", 20, 75),
        ("em_nbs_gold_currency.parquet", "GOLD_RESERVES_SAME", "w2_cn_nbs_gold_res_yoy", 20, 75),
        ("em_nbs_gdp.parquet", "SUM_SAME", "w2_cn_nbs_gdp_yoy", 25, 140),
        ("mofcom_cn_tsf.parquet", "tiosfs", "w2_cn_mofcom_tsf_flow", 20, 75),
    )
    nbs_cache: dict[str, pd.DataFrame] = {}
    for fname, col, fn, lag_d, stale_d in nbs_specs:
        fp = mcn / fname
        if not fp.exists():
            continue
        if fname not in nbs_cache:
            nbs_cache[fname] = pq.read_table(fp).to_pandas()
        df_n = nbs_cache[fname]
        if col not in df_n.columns or "date" not in df_n.columns:
            continue
        mp = {}
        for dr, vr in zip(df_n["date"].tolist(), df_n[col].tolist(), strict=True):
            do, fv = _flex_parse_date(dr), _clean_json_num(vr)
            if do is not None and math.isfinite(fv):
                # CRITICAL P0-1 FIX: map YYYY-MM-01 -> month_end_date BEFORE lag!
                mp[month_end_date(do.year, do.month)] = fv
        if mp:
            sd = sorted(mp.keys())
            sv = np.array([mp[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                fn,
                g_ts,
                sd,
                sv,
                bday_lag=0,
                cal_lag_days=lag_d,
                hour_utc=6,
                max_staleness_days=stale_d,
                to_month_end=True,
            )
            if fn in (
                "w2_cn_nbs_pmi_mfg",
                "w2_cn_nbs_cpi_yoy",
                "w2_cn_nbs_ppi_yoy",
                "w2_cn_nbs_m2_yoy",
            ):
                _put_aligned(
                    feats,
                    hints,
                    f"{fn}_chg3m",
                    g_ts,
                    sd,
                    causal_diff(sv, 3),
                    bday_lag=0,
                    cal_lag_days=lag_d,
                    hour_utc=6,
                    max_staleness_days=stale_d,
                    to_month_end=True,
                )

    # CN NBS 70-city house prices (mean YoY/MoM across cities, STRICT to_month_end=True!)
    hp_p = mcn / "em_nbs_house_price.parquet"
    if hp_p.exists():
        con = _new_duckdb_conn()
        try:
            hp = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d,
                       AVG(CAST(FIRST_COMHOUSE_SAME AS DOUBLE)) AS new_yoy,
                       AVG(CAST(SECOND_HOUSE_SAME AS DOUBLE)) AS sec_yoy
                FROM read_parquet(?)
                GROUP BY 1 ORDER BY 1
                """,
                [str(hp_p)],
            ).df()
        finally:
            con.close()
        for col, fn in (
            ("new_yoy", "w2_cn_nbs_house_new_yoy"),
            ("sec_yoy", "w2_cn_nbs_house_sec_yoy"),
        ):
            mp = {
                month_end_date(do.year, do.month): _clean_json_num(v)
                for do, v in zip(
                    (_flex_parse_date(x) for x in hp["d"].tolist()), hp[col].tolist(), strict=True
                )
                if do is not None and math.isfinite(_clean_json_num(v))
            }
            if mp:
                sd = sorted(mp.keys())
                _put_aligned(
                    feats,
                    hints,
                    fn,
                    g_ts,
                    sd,
                    np.array([mp[d] for d in sd]),
                    bday_lag=0,
                    cal_lag_days=25,
                    hour_utc=6,
                    max_staleness_days=85,
                    to_month_end=True,
                )

    # CN PBOC Deposit Reserve Ratio (strictly by PUBLISH_DATE!)
    rrr_p = mcn / "em_nbs_deposit_reserve.parquet"
    if rrr_p.exists():
        rdf = pq.read_table(rrr_p).to_pandas()
        if {"PUBLISH_DATE", "INTEREST_RATE_BA"}.issubset(rdf.columns):
            mp = {
                do: _clean_json_num(v)
                for do, v in zip(
                    (_flex_parse_date(x) for x in rdf["PUBLISH_DATE"].tolist()),
                    rdf["INTEREST_RATE_BA"].tolist(),
                    strict=True,
                )
                if do is not None and math.isfinite(_clean_json_num(v))
            }
            if mp:
                sd = sorted(mp.keys())
                _put_aligned(
                    feats,
                    hints,
                    "w2_cn_pboc_rrr_large",
                    g_ts,
                    sd,
                    np.array([mp[d] for d in sd]),
                    bday_lag=1,
                    hour_utc=6,
                    max_staleness_days=730,
                )

    # 6) Eastmoney CN equity indices & size/style rotations
    em_cn_s: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    con = _new_duckdb_conn()
    try:
        for nm in ("CN_CSI300", "CN_CSI500", "CN_CSI1000", "CN_SSE50", "CN_ChiNext", "CN_STAR50"):
            ep = v14_dir / f"macros_eastmoney/{nm}.parquet"
            if not ep.exists():
                continue
            edf = con.execute(
                "SELECT CAST(date AS VARCHAR) AS d, CAST(close AS DOUBLE) AS c "
                "FROM read_parquet(?) WHERE close > 0 ORDER BY d",
                [str(ep)],
            ).df()
            mp = {
                do: float(v)
                for do, v in zip(
                    (_flex_parse_date(x) for x in edf["d"].tolist()),
                    edf["c"].tolist(),
                    strict=True,
                )
                if do is not None and math.isfinite(float(v)) and float(v) > 0.0
            }
            if mp:
                sd = sorted(mp.keys())
                sv = np.array([mp[d] for d in sd], dtype=np.float64)
                em_cn_s[nm] = (sd, sv)
                sl = nm.lower()
                _put_aligned(
                    feats,
                    hints,
                    f"w2_{sl}_ret21d",
                    g_ts,
                    sd,
                    causal_log_return(sv, 21),
                    bday_lag=1,
                    hour_utc=6,
                    max_staleness_days=20,
                )
                _put_aligned(
                    feats,
                    hints,
                    f"w2_{sl}_rv21",
                    g_ts,
                    sd,
                    causal_rolling_std(causal_log_return(sv, 1), 21) * math.sqrt(242.0),
                    bday_lag=1,
                    hour_utc=6,
                    max_staleness_days=20,
                )
    finally:
        con.close()
    for a_k, b_k, fn in (
        ("CN_CSI1000", "CN_SSE50", "w2_cn_rot_csi1000_minus_sse50_21d"),
        ("CN_ChiNext", "CN_CSI300", "w2_cn_rot_chinext_minus_csi300_21d"),
        ("CN_CSI500", "CN_CSI300", "w2_cn_rot_csi500_minus_csi300_21d"),
    ):
        if a_k in em_cn_s and b_k in em_cn_s:
            cd, va, vb = _align_native_pair(*em_cn_s[a_k], *em_cn_s[b_k])
            _put_aligned(
                feats,
                hints,
                fn,
                g_ts,
                cd,
                causal_log_return(va, 21) - causal_log_return(vb, 21),
                bday_lag=1,
                hour_utc=6,
                max_staleness_days=20,
            )

    # 7) CN Sanitized Corporate Actions — STRICTLY grouped by avail_date! (P0-3 / W2A-P0-02b FIX!)
    ca_dir = sealed_root / "v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized"
    con = _new_duckdb_conn()
    try:
        sc_p = ca_dir / "em_cn_share_capital_clean.parquet"
        if sc_p.exists():
            sc = con.execute(
                """
                SELECT LEFT(CAST(avail_date AS VARCHAR), 10) AS d,
                       COUNT(*) AS n_ev,
                       AVG(CAST(LIMITED_SHARES_RATIO AS DOUBLE)) AS lim_r
                FROM read_parquet(?)
                WHERE avail_date IS NOT NULL
                  AND LEFT(CAST(END_DATE AS VARCHAR), 10) >= '1990-12-19'
                GROUP BY 1 ORDER BY 1
                """,
                [str(sc_p)],
            ).df()
            sd = [_flex_parse_date(x) for x in sc["d"].tolist()]
            km = [i for i, x in enumerate(sd) if x is not None]
            if km:
                d_ok = [sd[i] for i in km if sd[i] is not None]
                _put_aligned(
                    feats,
                    hints,
                    "w2_cn_sharecap_ev_log",
                    g_ts,
                    d_ok,
                    np.log1p(sc["n_ev"].to_numpy(dtype=np.float64)[km]),
                    bday_lag=0,
                    hour_utc=7,
                    max_staleness_days=30,
                )
                _put_aligned(
                    feats,
                    hints,
                    "w2_cn_sharecap_lim_ratio_ma21",
                    g_ts,
                    d_ok,
                    causal_rolling_mean(sc["lim_r"].to_numpy(dtype=np.float64)[km], 21),
                    bday_lag=0,
                    hour_utc=7,
                    max_staleness_days=30,
                )
        for fname, fn in (
            ("em_cn_dividends_clean.parquet", "w2_cn_div_announce_log"),
            ("em_cn_buybacks_clean.parquet", "w2_cn_buyback_announce_log"),
        ):
            fp = ca_dir / fname
            if not fp.exists():
                continue
            df_c = con.execute(
                "SELECT LEFT(CAST(avail_date AS VARCHAR), 10) AS d, COUNT(*) AS n_ev "
                "FROM read_parquet(?) WHERE avail_date IS NOT NULL GROUP BY 1 ORDER BY 1",
                [str(fp)],
            ).df()
            sd = [_flex_parse_date(x) for x in df_c["d"].tolist()]
            km = [i for i, x in enumerate(sd) if x is not None]
            if km:
                d_ok = [sd[i] for i in km if sd[i] is not None]
                _put_aligned(
                    feats,
                    hints,
                    fn,
                    g_ts,
                    d_ok,
                    np.log1p(df_c["n_ev"].to_numpy(dtype=np.float64)[km]),
                    bday_lag=0,
                    hour_utc=7,
                    max_staleness_days=30,
                )
        # CN JKP 13 themes daily
        jkp_cn = v14_dir / "factors_jkp/chn_all_themes_daily_vw_cap.parquet"
        if jkp_cn.exists():
            jc = con.execute(
                "SELECT CAST(date AS VARCHAR) AS d, name, CAST(ret AS DOUBLE) AS r "
                "FROM read_parquet(?) WHERE ret IS NOT NULL AND NOT isnan(ret)",
                [str(jkp_cn)],
            ).df()
            piv = jc.pivot_table(index="d", columns="name", values="r", aggfunc="last").sort_index()
            jd = [_flex_parse_date(x) for x in piv.index.tolist()]
            if all(x is not None for x in jd):
                jd_ok = [x for x in jd if x is not None]
                for th in sorted(piv.columns.tolist()):
                    _put_aligned(
                        feats,
                        hints,
                        f"w2_jkp_cn_{th}_cum21d",
                        g_ts,
                        jd_ok,
                        causal_rolling_sum(piv[th].to_numpy(dtype=np.float64), 21),
                        bday_lag=0,
                        cal_lag_days=75,
                        hour_utc=6,
                        max_staleness_days=120,
                    )
                jm = piv.to_numpy(dtype=np.float64)
                _put_aligned(
                    feats,
                    hints,
                    "w2_jkp_cn_theme_disp",
                    g_ts,
                    jd_ok,
                    _safe_row_std(jm, min_cnt=6),
                    bday_lag=0,
                    cal_lag_days=75,
                    hour_utc=6,
                    max_staleness_days=120,
                )
        # CN Eastmoney analyst reports & ChFinAnn / Dojo news intensity
        # CRITICAL W2A2-P0-01 FIX: chfinann_2008_2018.parquet uses true CNINFO public disclosure
        # date from doc_id (<EXCH><CODE>_<YYYY-MM-DD>_<ID>, 2009-01-05..2018-12-29), NEVER body-text
        # regex doc_date_extracted (which leaked 1,704 rows up to 1,295d early & bogus 2020-2021!).
        for rel_p, d_expr, fn in (
            (
                "cn_eastmoney_reports/eastmoney_macro_reports_2017_2023.parquet",
                "LEFT(CAST(publish_date AS VARCHAR), 10)",
                "w2_cn_em_mac_rpt_log",
            ),
            (
                "cn_eastmoney_reports/eastmoney_industry_reports_2017_2023.parquet",
                "LEFT(CAST(publish_date AS VARCHAR), 10)",
                "w2_cn_em_ind_rpt_log",
            ),
            (
                "cn_news_chfinann_dojo/dojo_stock_news_pre2024.parquet",
                "LEFT(CAST(publish_date_str AS VARCHAR), 10)",
                "w2_cn_dojo_news_log",
            ),
            (
                "cn_news_chfinann_dojo/chfinann_2008_2018.parquet",
                (
                    "NULLIF(regexp_extract(CAST(doc_id AS VARCHAR), "
                    "'_(\\d{4}-\\d{2}-\\d{2})_', 1), '')"
                ),
                "w2_cn_chfinann_ev_log",
            ),
        ):
            fp = v14_dir / rel_p
            if not fp.exists():
                continue
            df_r = con.execute(
                f"SELECT d, COUNT(*) AS n_ev FROM ("
                f"SELECT {d_expr} AS d FROM read_parquet(?)"
                ") t WHERE d IS NOT NULL GROUP BY 1 ORDER BY 1",
                [str(fp)],
            ).df()
            # Aggregate (sum) raw daily counts by effective next-weekday avail_date BEFORE log1p
            # so Fri+Sat+Sun disclosures arriving Mon 06:00Z never overwrite Friday (W2A3-P2-01!)
            by_avail: dict[dt.date, float] = {}
            for d_raw, cnt_raw in zip(df_r["d"].tolist(), df_r["n_ev"].tolist(), strict=True):
                do = _flex_parse_date(d_raw)
                if do is None:
                    continue
                av_d = add_business_days(do, 1)
                by_avail[av_d] = by_avail.get(av_d, 0.0) + float(cnt_raw)
            if by_avail:
                av_dates = sorted(by_avail.keys())
                av_vals = np.log1p(np.array([by_avail[d] for d in av_dates], dtype=np.float64))
                _put_aligned(
                    feats,
                    hints,
                    fn,
                    g_ts,
                    av_dates,
                    av_vals,
                    bday_lag=0,
                    cal_lag_days=0,
                    hour_utc=6,
                    max_staleness_days=20,
                )
    finally:
        con.close()

    # 8) CN panels PIT cross-sectional fundamental valuation/quality medians & IQRs
    cn_p_dates = [epoch_day_to_iso(int(e)) for e in cn_ep]
    for fn_npy, short in (
        ("pit_book_to_market_bp.npy", "bp"),
        ("pit_earnings_yield_ep.npy", "ep"),
        ("pit_roe.npy", "roe"),
        ("pit_cashflow_yield_cfp.npy", "cfp"),
        ("pit_sales_to_price_sp.npy", "sp"),
    ):
        fp = cn_p / fn_npy
        if not fp.exists():
            continue
        mm = np.load(fp, mmap_mode="r")
        med_a = np.full(n, np.nan, dtype=np.float64)
        iqr_a = np.full(n, np.nan, dtype=np.float64)
        for t in range(mm.shape[0]):
            gi = d_to_i.get(cn_p_dates[t])
            if gi is None:
                continue
            rv = np.asarray(mm[t, :], dtype=np.float64)
            rf = rv[np.isfinite(rv)]
            if rf.size >= 20:
                q25, q50, q75 = np.percentile(rf, [25.0, 50.0, 75.0])
                med_a[gi] = float(q50)
                iqr_a[gi] = float(q75 - q25)
        feats[f"w2_cn_pit_{short}_med"] = med_a
        hints[f"w2_cn_pit_{short}_med"] = np.where(
            np.isfinite(med_a), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
        ).astype(np.int8)
        feats[f"w2_cn_pit_{short}_iqr"] = iqr_a
        hints[f"w2_cn_pit_{short}_iqr"] = np.where(
            np.isfinite(iqr_a), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
        ).astype(np.int8)

    tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
            "market": pa.array(["CN"] * n, type=pa.large_string()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={"overlay_pack": "w2_cn_ashare_physics_macro"},
    )
    return tbl, {"n_candidate_features": len(feats), "total_cn_sessions": n}


def _build_overlay_6_crypto_derivs(
    sealed_root: Path,
    raw_dir: Path,
    v14_dir: Path,
    v13_dir: Path,
) -> tuple[pa.Table, dict[str, Any]]:
    """Overlay 6: Crypto Core-20 breadth, true daily funding sums, Deribit DVOL, DeFi & on-chain."""
    dates_base, ts_base, ret_base = _load_market_grid(sealed_root, "CRYPTO")
    # Extend CRYPTO Mode B grid through last closed UTC 1d bar (2024..2026-12-06)
    base_set = set(dates_base)
    ext_cry_set: set[str] = set()
    for pfx in ("p1", "p2"):
        jp_btc = raw_dir / f"crypto/binance_spot_BTCUSDT_{pfx}.json"
        if not jp_btc.exists():
            continue
        arr_btc = loads_strict_json(jp_btc.read_text(encoding="utf-8"))
        if isinstance(arr_btc, list):
            for k in arr_btc:
                if isinstance(k, list) and len(k) >= 7:
                    d_k = dt.datetime.fromtimestamp(int(k[0]) / 1000.0, tz=dt.UTC).strftime(
                        "%Y-%m-%d"
                    )
                    if "2024-01-01" <= d_k <= "2026-12-06" and d_k not in base_set:
                        ext_cry_set.add(d_k)
    ext_cry = sorted(ext_cry_set)
    dates = list(dates_base) + ext_cry
    ext_ts = np.array(
        [date_to_utc_ns(parse_strict_iso_date(d), hour=23, minute=59, second=59) for d in ext_cry],
        dtype=np.int64,
    )
    g_ts = np.concatenate([ts_base, ext_ts]) if ext_cry else ts_base
    order = np.argsort(g_ts, kind="mergesort")
    dates = [dates[i] for i in order.tolist()]
    g_ts = g_ts[order]
    n = len(dates)
    d_to_i = {d: i for i, d in enumerate(dates)}
    cry_mkt_r = np.full(n, np.nan, dtype=np.float64)
    for d_s, r_v in zip(dates_base, ret_base.tolist(), strict=True):
        cry_mkt_r[d_to_i[d_s]] = r_v
    feats: dict[str, np.ndarray] = {}
    hints: dict[str, np.ndarray] = {}

    # 1) Core-20 Binance Spot OHLCV (Mode A v13 + Mode B cached Binance klines JSON)
    rows_c20: list[tuple[str, str, float, float, float, float]] = []
    spot_p = v13_dir / "binance_vision/derived/spot_klines_1d_pre2024.parquet"
    if spot_p.exists():
        con = _new_duckdb_conn()
        try:
            sdf = con.execute(
                """
                SELECT symbol, CAST(session_date AS VARCHAR) AS d,
                       CAST(close AS DOUBLE) AS c,
                       CAST(quote_volume AS DOUBLE) AS qv,
                       CAST(taker_buy_quote_volume AS DOUBLE) AS tbqv,
                       CAST(n_trades AS DOUBLE) AS nt
                FROM read_parquet(?)
                WHERE symbol IN (SELECT UNNEST(?::VARCHAR[]))
                  AND CAST(session_date AS VARCHAR) < '2024-01-01'
                  AND close > 0
                """,
                [str(spot_p), list(BINANCE_CORE_20_SYMBOLS)],
            ).df()
        finally:
            con.close()
        for r in sdf.itertuples(index=False):
            rows_c20.append(
                (
                    str(r.symbol),
                    str(r.d),
                    float(r.c),
                    _clean_json_num(r.qv),
                    _clean_json_num(r.tbqv),
                    _clean_json_num(r.nt),
                )
            )
    for sym in BINANCE_CORE_20_SYMBOLS:
        for pfx in ("p1", "p2"):
            jp = raw_dir / f"crypto/binance_spot_{sym}_{pfx}.json"
            if not jp.exists():
                continue
            arr_j = loads_strict_json(jp.read_text(encoding="utf-8"))
            if not isinstance(arr_j, list):
                continue
            for k in arr_j:
                if not isinstance(k, list) or len(k) < 11:
                    continue
                open_ms = int(k[0])
                ds = dt.datetime.fromtimestamp(open_ms / 1000.0, tz=dt.UTC).strftime("%Y-%m-%d")
                if ds < "2024-01-01":
                    continue
                cl = _clean_json_num(k[4])
                qv = _clean_json_num(k[7])
                nt = _clean_json_num(k[8])
                tbqv = _clean_json_num(k[10])
                if math.isfinite(cl) and cl > 0.0:
                    rows_c20.append((sym, ds, cl, qv, tbqv, nt))

    btc_ret = np.full(n, np.nan, dtype=np.float64)
    eth_ret = np.full(n, np.nan, dtype=np.float64)
    btc_px = np.full(n, np.nan, dtype=np.float64)
    if rows_c20:
        cdf = pd.DataFrame(rows_c20, columns=["sym", "d", "c", "qv", "tbqv", "nt"])
        cdf = cdf.sort_values(["sym", "d"]).drop_duplicates(["sym", "d"], keep="last")
        cdf["ret"] = cdf.groupby("sym", sort=False)["c"].pct_change()
        hhi = np.full(n, np.nan, dtype=np.float64)
        top5 = np.full(n, np.nan, dtype=np.float64)
        cs_std = np.full(n, np.nan, dtype=np.float64)
        pos_f = np.full(n, np.nan, dtype=np.float64)
        btc_dom = np.full(n, np.nan, dtype=np.float64)
        eth_dom = np.full(n, np.nan, dtype=np.float64)
        alt_beat = np.full(n, np.nan, dtype=np.float64)
        tb_imb = np.full(n, np.nan, dtype=np.float64)
        tot_qv_log = np.full(n, np.nan, dtype=np.float64)
        tot_nt_log = np.full(n, np.nan, dtype=np.float64)
        eth_btc_r = np.full(n, np.nan, dtype=np.float64)
        for ds, grp in cdf.groupby("d", sort=True):
            gi = d_to_i.get(str(ds))
            if gi is None:
                continue
            qvs = grp["qv"].to_numpy(dtype=np.float64)
            q_ok = qvs[np.isfinite(qvs) & (qvs > 0.0)]
            sq = math.fsum(q_ok.tolist()) if q_ok.size > 0 else 0.0
            if sq > 0.0:
                w = q_ok / sq
                hhi[gi] = float(math.fsum((w * w).tolist()))
                top5[gi] = float(math.fsum(np.sort(w)[-min(5, w.size) :].tolist()))
                tot_qv_log[gi] = math.log1p(sq)
                tb = grp["tbqv"].to_numpy(dtype=np.float64)
                tb_ok = np.isfinite(tb) & np.isfinite(qvs) & (qvs > 0.0)
                if bool(np.any(tb_ok)):
                    tb_s = math.fsum(tb[tb_ok].tolist())
                    q_s = math.fsum(qvs[tb_ok].tolist())
                    tb_imb[gi] = (2.0 * tb_s - q_s) / q_s
            ntv = grp["nt"].to_numpy(dtype=np.float64)
            nt_ok = ntv[np.isfinite(ntv) & (ntv > 0.0)]
            if nt_ok.size > 0:
                tot_nt_log[gi] = math.log1p(math.fsum(nt_ok.tolist()))
            sym_to_r = dict(zip(grp["sym"].tolist(), grp["ret"].tolist(), strict=True))
            sym_to_q = dict(zip(grp["sym"].tolist(), qvs.tolist(), strict=True))
            sym_to_c = dict(zip(grp["sym"].tolist(), grp["c"].tolist(), strict=True))
            if "BTCUSDT" in sym_to_c:
                btc_px[gi] = float(sym_to_c["BTCUSDT"])
            br = sym_to_r.get("BTCUSDT", math.nan)
            er = sym_to_r.get("ETHUSDT", math.nan)
            if math.isfinite(br):
                btc_ret[gi] = float(br)
            if math.isfinite(er):
                eth_ret[gi] = float(er)
            if math.isfinite(br) and math.isfinite(er):
                eth_btc_r[gi] = float(er - br)
            if sq > 0.0:
                bq = sym_to_q.get("BTCUSDT", math.nan)
                eq = sym_to_q.get("ETHUSDT", math.nan)
                if math.isfinite(bq):
                    btc_dom[gi] = bq / sq
                if math.isfinite(eq):
                    eth_dom[gi] = eq / sq
            rv = grp["ret"].to_numpy(dtype=np.float64)
            rf = rv[np.isfinite(rv)]
            if rf.size >= 3:
                sd_s, te, _, _, _ = _dyadic_sample_std_fp64(rf)
                cs_std[gi] = 0.0 if sd_s == 0.0 else _safe_ldexp(sd_s, te)
                pos_f[gi] = float(np.mean(rf > 0.0))
                if math.isfinite(br):
                    alts = [
                        float(v) for s, v in sym_to_r.items() if s != "BTCUSDT" and math.isfinite(v)
                    ]
                    if alts:
                        alt_beat[gi] = float(np.mean(np.array(alts) > br))
        for fn, arr in (
            ("w2_cry_core20_hhi", hhi),
            ("w2_cry_core20_top5_share", top5),
            ("w2_cry_core20_cs_std", cs_std),
            ("w2_cry_core20_pos_frac", pos_f),
            ("w2_cry_core20_btc_vol_dom", btc_dom),
            ("w2_cry_core20_eth_vol_dom", eth_dom),
            ("w2_cry_core20_alt_beat_btc", alt_beat),
            ("w2_cry_core20_taker_imb", tb_imb),
            (
                "w2_cry_core20_taker_imb_sum7d",
                _mask_to_active_parent(causal_rolling_sum(tb_imb, 7), tb_imb),
            ),
            (
                "w2_cry_core20_taker_imb_sum30d",
                _mask_to_active_parent(causal_rolling_sum(tb_imb, 30), tb_imb),
            ),
            ("w2_cry_core20_log_qvol", tot_qv_log),
            (
                "w2_cry_core20_log_qvol_z90",
                _mask_to_active_parent(causal_rolling_zscore(tot_qv_log, 90), tot_qv_log),
            ),
            ("w2_cry_core20_log_ntrades", tot_nt_log),
            ("w2_cry_eth_minus_btc_ret1d", eth_btc_r),
            (
                "w2_cry_eth_minus_btc_cum21d",
                _mask_to_active_parent(causal_rolling_sum(eth_btc_r, 21), eth_btc_r),
            ),
            (
                "w2_cry_btc_rv30_ann",
                _mask_to_active_parent(causal_rolling_std(btc_ret, 30) * math.sqrt(365.0), btc_ret),
            ),
            (
                "w2_cry_eth_rv30_ann",
                _mask_to_active_parent(causal_rolling_std(eth_ret, 30) * math.sqrt(365.0), eth_ret),
            ),
            (
                "w2_cry_btc_sharpe63",
                _mask_to_active_parent(causal_rolling_sharpe(btc_ret, 63, ann=365.0), btc_ret),
            ),
            (
                "w2_cry_btc_dd180",
                _mask_to_active_parent(causal_rolling_drawdown(btc_px, 180), btc_px),
            ),
        ):
            feats[fn] = arr
            hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
                np.int8
            )

    # 2) Crypto nonlinear physics on BTC / market return
    r_use = np.where(np.isfinite(btc_ret), btc_ret, cry_mkt_r)
    for fn, arr in (
        ("w2_cry_rs_hurst_63", _mask_to_active_parent(causal_rs_hurst(r_use, 63), r_use)),
        ("w2_cry_spec_ent_64", _mask_to_active_parent(causal_spectral_entropy(r_use, 64), r_use)),
        (
            "w2_cry_perm_ent_63",
            _mask_to_active_parent(causal_permutation_entropy(r_use, 63, order=3), r_use),
        ),
        (
            "w2_cry_lz_comp_63",
            _mask_to_active_parent(causal_lempel_ziv_complexity(r_use, 63), r_use),
        ),
        (
            "w2_cry_hill_left_126",
            _mask_to_active_parent(causal_hill_tail_index(r_use, 126, side="left"), r_use),
        ),
        (
            "w2_cry_hill_right_126",
            _mask_to_active_parent(causal_hill_tail_index(r_use, 126, side="right"), r_use),
        ),
        ("w2_cry_vr7_90", _mask_to_active_parent(causal_variance_ratio(r_use, 7, 90), r_use)),
        ("w2_cry_ar1_63", _mask_to_active_parent(causal_rolling_ar1(r_use, 63), r_use)),
        ("w2_cry_skew_63", _mask_to_active_parent(causal_rolling_skew(r_use, 63), r_use)),
        (
            "w2_cry_dvol_63",
            _mask_to_active_parent(causal_rolling_downside_vol(r_use, 63, ann=365.0), r_use),
        ),
    ):
        feats[fn] = arr
        hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # 3) TRUE DAILY FUNDING RATE SUM (SUM(funding_rate) per (sym, date) * 365! — W2A-P2-04 FIX!)
    fr_daily: dict[tuple[str, str], float] = {}
    con = _new_duckdb_conn()
    try:
        um_fr_p = v13_dir / "binance_vision/derived/um_funding_pre2024.parquet"
        if um_fr_p.exists():
            fdf = con.execute(
                """
                SELECT symbol, CAST(session_date AS VARCHAR) AS d,
                       SUM(CAST(funding_rate AS DOUBLE)) AS fr_day_sum
                FROM read_parquet(?)
                WHERE funding_rate IS NOT NULL AND NOT isnan(funding_rate)
                  AND CAST(session_date AS VARCHAR) < '2024-01-01'
                GROUP BY 1, 2
                """,
                [str(um_fr_p)],
            ).df()
            for r in fdf.itertuples(index=False):
                fr_daily[(str(r.symbol), str(r.d))] = float(r.fr_day_sum)
        fr_b_p = (
            sealed_root
            / "v15_high_density_sources/modeB_2024plus/pack4_binance_funding"
            / "binance_um_funding_per_symbol.parquet"
        )
        if fr_b_p.exists():
            fb = con.execute(
                """
                SELECT symbol, CAST(obs_date AS VARCHAR) AS d,
                       SUM(CAST(funding_rate AS DOUBLE)) AS fr_day_sum
                FROM read_parquet(?)
                WHERE funding_rate IS NOT NULL AND NOT isnan(funding_rate)
                  AND CAST(obs_date AS VARCHAR) >= '2024-01-01'
                GROUP BY 1, 2
                """,
                [str(fr_b_p)],
            ).df()
            for r in fb.itertuples(index=False):
                fr_daily[(str(r.symbol), str(r.d))] = float(r.fr_day_sum)
    finally:
        con.close()
    # Add Binance Vision BTCUSDT/ETHUSDT 2025..2026-10 true daily sums where missing
    bv_sums = _parse_bvision_funding_zips(raw_dir / "crypto/bvision")
    for k_pair, v_sum in bv_sums.items():
        if k_pair not in fr_daily:
            fr_daily[k_pair] = v_sum

    by_d_fr: dict[str, dict[str, float]] = {}
    for (sym, ds), val in fr_daily.items():
        if math.isfinite(val):
            by_d_fr.setdefault(ds, {})[sym] = val
    fr_day_mean = np.full(n, np.nan, dtype=np.float64)
    fr_ann_mean = np.full(n, np.nan, dtype=np.float64)
    fr_ann_disp = np.full(n, np.nan, dtype=np.float64)
    fr_pos_sh = np.full(n, np.nan, dtype=np.float64)
    btc_eth_fr_ann = np.full(n, np.nan, dtype=np.float64)
    btc_eth_fr_sp = np.full(n, np.nan, dtype=np.float64)
    for ds, smap in by_d_fr.items():
        gi = d_to_i.get(ds)
        if gi is None:
            continue
        vals = np.array(list(smap.values()), dtype=np.float64)
        mu_d = float(math.fsum(vals.tolist()) / float(vals.size))
        fr_day_mean[gi] = mu_d
        fr_ann_mean[gi] = mu_d * 365.0
        if vals.size >= 2:
            fr_ann_disp[gi] = float(np.std(vals, ddof=0)) * 365.0
        fr_pos_sh[gi] = float(np.mean(vals > 0.0))
        bf = smap.get("BTCUSDT", math.nan)
        ef = smap.get("ETHUSDT", math.nan)
        if math.isfinite(bf) and math.isfinite(ef):
            btc_eth_fr_ann[gi] = 0.5 * (bf + ef) * 365.0
            btc_eth_fr_sp[gi] = (ef - bf) * 365.0
    for fn, arr in (
        ("w2_cry_um_fr_ann_mean", fr_ann_mean),
        ("w2_cry_um_fr_ann_disp", fr_ann_disp),
        ("w2_cry_um_fr_pos_frac", fr_pos_sh),
        # TRUE rolling SUMS masked to active parent (0 ghost FRESH/+1! — W2A2-P1-03 / P2-02!)
        (
            "w2_cry_um_fr_cum7d",
            _mask_to_active_parent(causal_rolling_sum(fr_day_mean, 7, min_periods=3), fr_day_mean),
        ),
        (
            "w2_cry_um_fr_cum30d",
            _mask_to_active_parent(
                causal_rolling_sum(fr_day_mean, 30, min_periods=10), fr_day_mean
            ),
        ),
        (
            "w2_cry_um_fr_z90",
            _mask_to_active_parent(causal_rolling_zscore(fr_ann_mean, 90), fr_ann_mean),
        ),
        ("w2_cry_btc_eth_fr_ann_mean", btc_eth_fr_ann),
        ("w2_cry_btc_eth_fr_spread", btc_eth_fr_sp),
        (
            "w2_cry_btc_eth_fr_cum30d",
            _mask_to_active_parent(
                causal_rolling_sum(btc_eth_fr_ann / 365.0, 30, min_periods=10), btc_eth_fr_ann
            ),
        ),
    ):
        feats[fn] = arr
        hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    # 4) Local v14 Binance Perpetual Metrics (OI, Top-Trader L/S, Global L/S, Taker L/S) & Basis
    met_p = v14_dir / "binance_derivs/um_metrics_1d_pre2024.parquet"
    if met_p.exists():
        con = _new_duckdb_conn()
        try:
            mdf = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d,
                       SUM(CAST(open_interest_value_last AS DOUBLE)) AS oi_usd,
                       AVG(CAST(toptrader_ls_pos_mean AS DOUBLE)) AS top_pos,
                       AVG(CAST(toptrader_ls_count_mean AS DOUBLE)) AS top_cnt,
                       AVG(CAST(global_ls_count_mean AS DOUBLE)) AS glb_cnt,
                       AVG(CAST(taker_ls_vol_ratio_mean AS DOUBLE)) AS tkr_ls
                FROM read_parquet(?)
                WHERE CAST(date AS VARCHAR) < '2024-01-01'
                GROUP BY 1 ORDER BY 1
                """,
                [str(met_p)],
            ).df()
        finally:
            con.close()
        oi_log = np.full(n, np.nan, dtype=np.float64)
        tp_a = np.full(n, np.nan, dtype=np.float64)
        tc_a = np.full(n, np.nan, dtype=np.float64)
        gc_a = np.full(n, np.nan, dtype=np.float64)
        tk_a = np.full(n, np.nan, dtype=np.float64)
        for r in mdf.itertuples(index=False):
            gi = d_to_i.get(str(r.d))
            if gi is None:
                continue
            ov = _clean_json_num(r.oi_usd)
            if math.isfinite(ov) and ov > 0.0:
                oi_log[gi] = math.log1p(ov)
            tp_a[gi] = _clean_json_num(r.top_pos)
            tc_a[gi] = _clean_json_num(r.top_cnt)
            gc_a[gi] = _clean_json_num(r.glb_cnt)
            tk_a[gi] = _clean_json_num(r.tkr_ls)
        for fn, arr in (
            ("w2_cry_um_oi_log_usd", oi_log),
            ("w2_cry_um_oi_chg7d", _mask_to_active_parent(causal_diff(oi_log, 7), oi_log)),
            ("w2_cry_um_oi_chg30d", _mask_to_active_parent(causal_diff(oi_log, 30), oi_log)),
            ("w2_cry_um_top_ls_pos", tp_a),
            ("w2_cry_um_top_ls_cnt", tc_a),
            ("w2_cry_um_glb_ls_cnt", gc_a),
            ("w2_cry_um_smart_minus_retail_ls", tp_a - gc_a),
            ("w2_cry_um_taker_ls_ratio", tk_a),
        ):
            feats[fn] = arr
            hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
                np.int8
            )

    prem_p = v14_dir / "binance_derivs/um_premium_index_1d_pre2024.parquet"
    if prem_p.exists():
        con = _new_duckdb_conn()
        try:
            pdf = con.execute(
                """
                SELECT CAST(date AS VARCHAR) AS d,
                       AVG(CAST(close AS DOUBLE)) AS prem_mu,
                       STDDEV_POP(CAST(close AS DOUBLE)) AS prem_sd
                FROM read_parquet(?)
                WHERE CAST(date AS VARCHAR) < '2024-01-01'
                GROUP BY 1 ORDER BY 1
                """,
                [str(prem_p)],
            ).df()
        finally:
            con.close()
        pm = np.full(n, np.nan, dtype=np.float64)
        ps = np.full(n, np.nan, dtype=np.float64)
        for r in pdf.itertuples(index=False):
            gi = d_to_i.get(str(r.d))
            if gi is not None:
                pm[gi] = _clean_json_num(r.prem_mu)
                ps[gi] = _clean_json_num(r.prem_sd)
        for fn, arr in (
            ("w2_cry_um_prem_idx_mean", pm),
            ("w2_cry_um_prem_idx_ma7", _mask_to_active_parent(causal_rolling_mean(pm, 7), pm)),
            ("w2_cry_um_prem_idx_disp", ps),
        ):
            feats[fn] = arr
            hints[fn] = np.where(np.isfinite(arr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
                np.int8
            )

    # 5) Deribit DVOL BTC & ETH (hist + live merged continuously 2021..2026!)
    dvol_s: dict[str, tuple[list[dt.date], np.ndarray]] = {}
    for ccy in ("btc", "eth"):
        mp_dv: dict[dt.date, float] = {}
        for sfx in ("_hist", ""):
            jp = raw_dir / f"crypto/deribit_dvol_{ccy}{sfx}.json"
            if not jp.exists():
                continue
            obj = loads_strict_json(jp.read_text(encoding="utf-8"))
            for row in obj.get("result", {}).get("data", []):
                if not isinstance(row, list) or len(row) < 5:
                    continue
                ts_ms = int(row[0])
                do = dt.datetime.fromtimestamp(ts_ms / 1000.0, tz=dt.UTC).date()
                cl = _clean_json_num(row[4])
                if math.isfinite(cl) and cl > 0.0:
                    mp_dv[do] = cl
        if mp_dv:
            sd = sorted(mp_dv.keys())
            sv = np.array([mp_dv[d] for d in sd], dtype=np.float64)
            dvol_s[ccy] = (sd, sv)
            _put_aligned(
                feats,
                hints,
                f"w2_cry_dvol_{ccy}",
                g_ts,
                sd,
                sv,
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                minute_utc=1,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cry_dvol_{ccy}_z90",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 90),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                minute_utc=1,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_cry_dvol_{ccy}_chg7d",
                g_ts,
                sd,
                causal_diff(sv, 7),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                minute_utc=1,
                max_staleness_days=10,
            )
    if {"btc", "eth"}.issubset(dvol_s):
        cd, eb, bb = _align_native_pair(*dvol_s["eth"], *dvol_s["btc"])
        _put_aligned(
            feats,
            hints,
            "w2_cry_dvol_eth_btc_ratio",
            g_ts,
            cd,
            safe_div_f64(eb, bb, eps=1e-9),
            bday_lag=0,
            cal_lag_days=1,
            hour_utc=0,
            minute_utc=1,
            max_staleness_days=10,
        )
    if "w2_cry_dvol_btc" in feats and "w2_cry_btc_rv30_ann" in feats:
        vrp = (feats["w2_cry_dvol_btc"] / 100.0) - feats["w2_cry_btc_rv30_ann"]
        feats["w2_cry_btc_vrp_30d"] = vrp
        hints["w2_cry_btc_vrp_30d"] = combine_era_hints(
            hints["w2_cry_dvol_btc"], hints["w2_cry_btc_rv30_ann"]
        )

    # 6) DeFiLlama TVL & Stablecoins + Blockchain.com On-chain + Alt.me Fear & Greed
    tvl_p = raw_dir / "crypto/defillama_tvl.json"
    if tvl_p.exists():
        lst = loads_strict_json(tvl_p.read_text(encoding="utf-8"))
        mp = {}
        for r in lst:
            ts_s = _clean_json_num(r.get("date"))
            tv = _clean_json_num(r.get("tvl"))
            if math.isfinite(ts_s) and math.isfinite(tv) and tv > 0.0:
                do = dt.datetime.fromtimestamp(ts_s, tz=dt.UTC).date()
                mp[do] = tv
        if mp:
            sd = sorted(mp.keys())
            sv = np.array([mp[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                "w2_defi_tvl_log_usd",
                g_ts,
                sd,
                np.log(sv),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_defi_tvl_ret7d",
                g_ts,
                sd,
                causal_log_return(sv, 7),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_defi_tvl_ret30d",
                g_ts,
                sd,
                causal_log_return(sv, 30),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_defi_tvl_ret90d",
                g_ts,
                sd,
                causal_log_return(sv, 90),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )

    stb_p = raw_dir / "crypto/defillama_stablecoins.json"
    if stb_p.exists():
        lst = loads_strict_json(stb_p.read_text(encoding="utf-8"))
        mp = {}
        for r in lst:
            ts_s = _clean_json_num(r.get("date"))
            tc = r.get("totalCirculatingUSD") or r.get("totalCirculating") or {}
            tv = _clean_json_num(tc.get("peggedUSD") if isinstance(tc, dict) else None)
            if math.isfinite(ts_s) and math.isfinite(tv) and tv > 0.0:
                do = dt.datetime.fromtimestamp(ts_s, tz=dt.UTC).date()
                mp[do] = tv
        if mp:
            sd = sorted(mp.keys())
            sv = np.array([mp[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                "w2_defi_stables_log_usd",
                g_ts,
                sd,
                np.log(sv),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_defi_stables_ret30d",
                g_ts,
                sd,
                causal_log_return(sv, 30),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_defi_stables_ret90d",
                g_ts,
                sd,
                causal_log_return(sv, 90),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )

    for fname, short in (
        ("btc_hash_rate.json", "hash"),
        ("btc_miners_revenue.json", "mrev"),
        ("btc_n_transactions.json", "ntx"),
    ):
        jp = raw_dir / f"crypto/{fname}"
        if not jp.exists():
            continue
        obj = loads_strict_json(jp.read_text(encoding="utf-8"))
        mp = {}
        for r in obj.get("values", []):
            ts_s = _clean_json_num(r.get("x"))
            yv = _clean_json_num(r.get("y"))
            if math.isfinite(ts_s) and math.isfinite(yv) and yv > 0.0:
                do = dt.datetime.fromtimestamp(ts_s, tz=dt.UTC).date()
                mp[do] = yv
        if mp:
            sd = sorted(mp.keys())
            sv = np.array([mp[d] for d in sd], dtype=np.float64)
            # Blockchain.com timespan=all uses exact 4d native cadence (W2A3-P1-02 fix!):
            # 8 steps = 32d (~30d), 15 steps = 60d, 63 steps = 252d (fixed causal constants).
            _put_aligned(
                feats,
                hints,
                f"w2_btc_oc_{short}_log",
                g_ts,
                sd,
                np.log(sv),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_btc_oc_{short}_ret30d",
                g_ts,
                sd,
                causal_log_return(sv, 8),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=15,
            )
            _put_aligned(
                feats,
                hints,
                f"w2_btc_oc_{short}_z252",
                g_ts,
                sd,
                causal_rolling_zscore(np.log(sv), 63, min_periods=21),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=15,
            )
            if short == "hash":
                ma30 = causal_rolling_mean(sv, 8, min_periods=4)
                ma60 = causal_rolling_mean(sv, 15, min_periods=6)
                _put_aligned(
                    feats,
                    hints,
                    "w2_btc_hash_ribbon_30_60",
                    g_ts,
                    sd,
                    safe_div_f64(ma30 - ma60, ma60, eps=1e-12),
                    bday_lag=0,
                    cal_lag_days=1,
                    hour_utc=0,
                    max_staleness_days=15,
                )

    fng_p = raw_dir / "crypto/altme_fng.json"
    if fng_p.exists():
        obj = loads_strict_json(fng_p.read_text(encoding="utf-8"))
        mp = {}
        for r in obj.get("data", []):
            ts_s = _clean_json_num(r.get("timestamp"))
            vv = _clean_json_num(r.get("value"))
            if math.isfinite(ts_s) and math.isfinite(vv):
                do = dt.datetime.fromtimestamp(ts_s, tz=dt.UTC).date()
                mp[do] = vv
        if mp:
            sd = sorted(mp.keys())
            sv = np.array([mp[d] for d in sd], dtype=np.float64)
            _put_aligned(
                feats,
                hints,
                "w2_cry_fng_lvl",
                g_ts,
                sd,
                sv,
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_cry_fng_ma7",
                g_ts,
                sd,
                causal_rolling_mean(sv, 7),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_cry_fng_ma30",
                g_ts,
                sd,
                causal_rolling_mean(sv, 30),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )
            _put_aligned(
                feats,
                hints,
                "w2_cry_fng_z252",
                g_ts,
                sd,
                causal_rolling_zscore(sv, 252),
                bday_lag=0,
                cal_lag_days=1,
                hour_utc=0,
                max_staleness_days=10,
            )

    # 7) Crypto 1m rescued intraday statistics (STRICT close_window sentinel mask!)
    cr_1m = {
        "w2_cry_1m_rv_mean": np.full(n, np.nan, dtype=np.float64),
        "w2_cry_1m_bv_ratio": np.full(n, np.nan, dtype=np.float64),
        "w2_cry_1m_signed_jump": np.full(n, np.nan, dtype=np.float64),
        "w2_cry_1m_ofi": np.full(n, np.nan, dtype=np.float64),
        "w2_cry_1m_vwap_close_sp": np.full(n, np.nan, dtype=np.float64),
        "w2_cry_1m_rough_h": np.full(n, np.nan, dtype=np.float64),
    }
    for sub in ("modeA_pre2024", "modeB_live_t0"):
        mp = (
            sealed_root
            / "v15_clean_data_layer/intraday_1m_rescued"
            / sub
            / "market_session_1m_rescued_fp64.parquet"
        )
        if not mp.exists():
            continue
        t1 = pq.read_table(mp).to_pandas()
        t1 = t1[(t1["market"] == "CRYPTO") & (t1["intraday_1m_avail"] == 1)]
        if t1.empty:
            continue
        cw_bad = _is_close_window_missing_ts_sentinel_arr(
            t1["close_window_avail_ts_ns"].to_numpy(dtype=np.int64)
        )
        for idx_r, r in enumerate(t1.itertuples(index=False)):
            gi = d_to_i.get(str(r.session_date))
            if gi is None:
                continue
            rv1 = _clean_json_num(r.mean_rv_1m)
            bv1 = _clean_json_num(r.mean_bv_1m)
            cr_1m["w2_cry_1m_rv_mean"][gi] = rv1
            if math.isfinite(rv1) and rv1 > 1e-18 and math.isfinite(bv1):
                cr_1m["w2_cry_1m_bv_ratio"][gi] = bv1 / rv1
            cr_1m["w2_cry_1m_signed_jump"][gi] = _clean_json_num(r.mean_signed_jump)
            cr_1m["w2_cry_1m_ofi"][gi] = _clean_json_num(r.mean_ofi_1m)
            cr_1m["w2_cry_1m_rough_h"][gi] = _clean_json_num(r.mean_rough_vol_h_1m)
            if not bool(cw_bad[idx_r]):
                cr_1m["w2_cry_1m_vwap_close_sp"][gi] = _clean_json_num(r.mean_vwap_rel_close)
    for k, v in cr_1m.items():
        feats[k] = v
        hints[k] = np.where(np.isfinite(v), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(np.int8)

    tbl = build_bijective_wave2_table(
        meta_cols={
            "session_date": pa.array(dates, type=pa.large_string()),
            "avail_ts_ns": pa.array(g_ts, type=pa.int64()),
            "market": pa.array(["CRYPTO"] * n, type=pa.large_string()),
        },
        features=feats,
        era_hints=hints,
        data_mode="UNIFIED_PRE_SPLIT",
        strict_hints=True,
        extra_metadata={
            "overlay_pack": "w2_crypto_derivs_onchain_physics",
            "crypto_core_universe_caveat": "BINANCE_CORE_20_SYMBOLS_HINDSIGHT_LIQUID_CORE",
        },
    )
    return tbl, {"n_candidate_features": len(feats)}


# ---------------------------------------------------------------------------
# 9. Wave-1 Cross-Collinearity Loader, Unified Manifests, Verifier & CLI
# ---------------------------------------------------------------------------

_W1_OVERLAY_SPECS: tuple[tuple[str, str], ...] = (
    (
        "encyclopedia_overlays/modeA_pre2024/macro_curve_credit_cycle_encyclopedia.parquet",
        "decision_date",
    ),
    (
        "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_US.parquet",
        "session_date",
    ),
    (
        "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_CN.parquet",
        "session_date",
    ),
    (
        "encyclopedia_overlays/modeA_pre2024/fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
        "session_date",
    ),
    ("encyclopedia_overlays/modeA_pre2024/finra_shortflow_market_encyclopedia.parquet", "obs_date"),
)

_W1_META_SKIP: frozenset[str] = frozenset(
    {
        "decision_date",
        "session_date",
        "obs_date",
        "avail_date",
        "decision_ts_ns",
        "obs_ts_ns",
        "avail_ts_ns",
        "oldest_active_avail_ts_ns",
        "era_regime",
        "market",
        "market_id",
        "instrument_type",
        "fm8_partition_id",
        "session_epoch_day",
        "annualization_days",
        "n_active_assets",
        "n_valid_ret_assets",
        "n_tickers",
        "presence_i8",
        "sr_dvw_presence_i8",
        "ret_presence_i8",
        "ohlc_presence_i8",
    }
)


def _extract_w1_feature_names(schema: pa.Schema) -> list[str]:
    """Extract canonical feature names from a sealed Wave-1 encyclopedia Parquet schema."""
    md = schema.metadata or {}
    if b"v15_feature_cols_json" in md:
        raw = loads_strict_json(md[b"v15_feature_cols_json"].decode("utf-8"))
        if isinstance(raw, list):
            return [str(c) for c in raw if str(c) in schema.names]
    out: list[str] = []
    for f in schema:
        nm = f.name
        if nm in _W1_META_SKIP or nm.endswith(ERA_SUFFIX) or nm.startswith("pres_"):
            continue
        if pa.types.is_floating(f.type):
            out.append(nm)
    return out


def load_existing_wave1_feature_names(sealed_root: Path) -> frozenset[str]:
    """Return the exact set of existing distinct Wave-1 encyclopedia feature names (330)."""
    names: set[str] = set()
    for rel_p, _ in _W1_OVERLAY_SPECS:
        fp = sealed_root / rel_p
        if fp.exists():
            names.update(_extract_w1_feature_names(pq.read_schema(fp)))
    return frozenset(names)


def _load_wave1_mode_a_tables(
    sealed_root: Path,
) -> tuple[frozenset[str], list[tuple[str, np.ndarray, dict[str, np.ndarray]]]]:
    """Load all sealed Wave-1 Mode A feature vectors keyed by sorted epoch day."""
    names: set[str] = set()
    tables_out: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    for rel_p, dcol in _W1_OVERLAY_SPECS:
        fp = sealed_root / rel_p
        if not fp.exists():
            continue
        schema = pq.read_schema(fp)
        fcols = _extract_w1_feature_names(schema)
        names.update(fcols)
        if dcol not in schema.names or not fcols:
            continue
        tbl = pq.read_table(fp, columns=[dcol] + fcols)
        eps = np.array(
            [iso_to_epoch_day(str(d)[:10]) for d in tbl[dcol].to_pylist()], dtype=np.int64
        )
        ord_i = np.argsort(eps, kind="mergesort")
        eps_s = eps[ord_i]
        tag = fp.stem.replace("_encyclopedia", "")
        cols_d: dict[str, np.ndarray] = {}
        for fc in fcols:
            arr = tbl[fc].to_numpy(zero_copy_only=False).astype(np.float64)[ord_i]
            if int(np.sum(np.isfinite(arr))) >= COLLINEARITY_MIN_OBS:
                cols_d[f"{tag}::{fc}"] = arr
        tables_out.append((tag, eps_s, cols_d))
    return frozenset(names), tables_out


def _align_ref_tables_to_epochs(
    target_epochs: np.ndarray,
    ref_tables: Sequence[tuple[str, np.ndarray, Mapping[str, np.ndarray]]],
    *,
    min_obs: int = COLLINEARITY_MIN_OBS,
) -> dict[str, np.ndarray]:
    """Vectorized exact-date alignment of Mode A reference series onto ``target_epochs``."""
    out: dict[str, np.ndarray] = {}
    n_t = target_epochs.size
    for _tag, ref_eps, cols_d in ref_tables:
        if ref_eps.size == 0:
            continue
        pos = np.searchsorted(ref_eps, target_epochs)
        in_b = pos < ref_eps.size
        matched = np.zeros(n_t, dtype=np.bool_)
        matched[in_b] = ref_eps[pos[in_b]] == target_epochs[in_b]
        n_m = int(np.sum(matched))
        if n_m < min_obs:
            continue
        tgt_idx = np.where(matched)[0]
        src_idx = pos[tgt_idx]
        for rk, rv in cols_d.items():
            vec = np.full(n_t, np.nan, dtype=np.float64)
            vec[tgt_idx] = rv[src_idx]
            if int(np.sum(np.isfinite(vec))) >= min_obs:
                out[rk] = vec
    return out


def _parquet_uncompressed_bytes(path: Path) -> int:
    """Return total uncompressed byte size across all Parquet row-group columns."""
    meta = pq.read_metadata(path)
    total = 0
    for rg_i in range(meta.num_row_groups):
        rg = meta.row_group(rg_i)
        total += int(rg.total_byte_size)
    return total


def _classify_w2_data_mode(rel_under_w2: str) -> str:
    """Assign deterministic data_mode tag to every Wave-2 artifact relative path."""
    if rel_under_w2.startswith("modeA_pre2024/") or "modeA" in rel_under_w2:
        return "MODE_A_PRE2024"
    if rel_under_w2.startswith("modeB_2024plus/") or "modeB" in rel_under_w2:
        return "MODE_B_2024PLUS"
    if rel_under_w2.startswith("raw_harvest/"):
        return "RAW_HARVEST_PUBLIC"
    return "LEDGER_METADATA"


def emit_unified_wave2_manifests(
    sealed_root: Path,
    staging_w2: Path,
    *,
    allowed_root: Path,
    harvest_audit: Mapping[str, Any],
    repairs_summary: Mapping[str, Any],
    gate_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Emit complete unified DS1/DS2 Wave-2 SHA-256 manifests using REAL ``os.lstat`` on W1."""
    m_dir = staging_w2 / "manifests"
    m_dir.mkdir(parents=True, exist_ok=True)
    orig_ds1_p = sealed_root / "manifests" / ORIGINAL_DS1_MANIFEST_NAME
    orig_ds2_p = sealed_root / "manifests" / ORIGINAL_DS2_MANIFEST_NAME
    sha_ds1 = sha256_file(orig_ds1_p)
    sha_ds2 = sha256_file(orig_ds2_p)
    if sha_ds1 != ORIGINAL_DS1_SHA256:
        raise RuntimeError(f"Original DS1 manifest SHA drifted: {sha_ds1} != {ORIGINAL_DS1_SHA256}")
    if sha_ds2 != ORIGINAL_DS2_SHA256:
        raise RuntimeError(f"Original DS2 manifest SHA drifted: {sha_ds2} != {ORIGINAL_DS2_SHA256}")

    # Collect all staged Wave-2 files (excluding the 2 unified manifest files themselves)
    excluded_rel = {
        f"manifests/{DS1_WAVE2_MANIFEST_NAME}",
        f"manifests/{DS2_WAVE2_MANIFEST_NAME}",
    }
    w2_entries: list[dict[str, Any]] = []
    seen_inodes: dict[int, int] = {}
    w2_symlinks = 0
    for dirpath, dirnames, filenames in os.walk(staging_w2, followlinks=False):
        dirnames.sort()
        filenames.sort()
        dp = Path(dirpath)
        for dname in dirnames:
            st_d = os.lstat(dp / dname)
            if stat.S_ISLNK(st_d.st_mode):
                w2_symlinks += 1
        for fname in filenames:
            if fname.endswith((".tmp", ".w2part")):
                raise RuntimeError(f"Lingering temp file in staging: {dp / fname}")
            fp = dp / fname
            rel_sub = fp.relative_to(staging_w2).as_posix()
            if rel_sub in excluded_rel:
                continue
            st_f = os.lstat(fp)
            is_sym = stat.S_ISLNK(st_f.st_mode)
            if is_sym:
                w2_symlinks += 1
                raise RuntimeError(f"Symlink forbidden inside Wave-2 staging: {fp}")
            sz = int(st_f.st_size)
            seen_inodes.setdefault(int(st_f.st_ino), sz)
            w2_entries.append(
                {
                    "rel_path": f"wave2_overlays/{rel_sub}",
                    "data_mode": _classify_w2_data_mode(rel_sub),
                    "layer": "wave2_overlays",
                    "kind": "regular_file_wave2",
                    "is_symlink": False,
                    "size_bytes": sz,
                    "inode": int(st_f.st_ino),
                    "sha256": sha256_file(fp),
                }
            )
    if w2_symlinks > 0:
        raise RuntimeError(f"Found {w2_symlinks} symlinks in staging_w2")
    net_new_bytes = sum(seen_inodes.values())
    if net_new_bytes > MAX_WAVE2_NET_BYTES:
        raise RuntimeError(
            f"Wave-2 net new bytes {net_new_bytes} exceeds 4.0 GiB cap {MAX_WAVE2_NET_BYTES}"
        )

    now_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_info: dict[str, Any] = {
        "w2_file_count": len(w2_entries),
        "net_new_bytes": net_new_bytes,
        "net_new_mib": round(net_new_bytes / (1024.0 * 1024.0), 3),
    }

    for ds_key, orig_p, orig_sha, out_name in (
        ("ds1", orig_ds1_p, sha_ds1, DS1_WAVE2_MANIFEST_NAME),
        ("ds2", orig_ds2_p, sha_ds2, DS2_WAVE2_MANIFEST_NAME),
    ):
        orig_doc = loads_strict_json(orig_p.read_text(encoding="utf-8"))
        orig_entries: list[dict[str, Any]] = []
        w1_symlinks = 0
        for e in orig_doc["entries"]:
            rp = str(e["rel_path"])
            fp = sealed_root / rp
            # REAL os.lstat check on every Wave-1 entry (fixes P2-11!)
            st_e = os.lstat(fp)
            is_sym = stat.S_ISLNK(st_e.st_mode)
            if is_sym:
                w1_symlinks += 1
            ec = dict(e)
            ec["is_symlink"] = bool(is_sym)
            orig_entries.append(ec)
        combined = orig_entries + w2_entries
        mode_counts: dict[str, int] = {}
        for e in combined:
            dm = str(e.get("data_mode", "UNKNOWN"))
            mode_counts[dm] = mode_counts.get(dm, 0) + 1
        unified = {
            "schema_version": WAVE2_SCHEMA_VERSION,
            "dataset_id": f"{orig_doc.get('dataset_id', ds_key.upper())}_WAVE2",
            "created_utc": now_utc,
            "seal_cutoff_ts_ns": SEAL_CUTOFF_TS_NS,
            "fp_precision_contract": "IEEE_754_FP64_STRICT_DYADIC_SHIFTED_ANCHOR",
            "parent_wave1_manifest": {
                "filename": orig_p.name,
                "sha256": orig_sha,
                "n_entries": len(orig_entries),
            },
            "symlink_count": w1_symlinks + w2_symlinks,
            "wave2_summary": {
                "n_wave2_entries": len(w2_entries),
                "net_new_bytes": net_new_bytes,
                "net_new_mib": round(net_new_bytes / (1024.0 * 1024.0), 3),
                "n_http200_feeds": harvest_audit["n_http200_total"],
                "n_skipped_upstream": harvest_audit["n_skipped_upstream"],
                "ledger_total_entries": repairs_summary["ledger_total_entries"],
                "distinct_new_features": gate_summary["total_distinct_new_features"],
                "overlap_with_existing_330": gate_summary["overlap_with_existing_330"],
                "total_active_nonfinite": gate_summary["total_active_nonfinite"],
                "total_inactive_finite": gate_summary["total_inactive_finite"],
                "compression_audit": gate_summary["compression_audit"],
            },
            "n_entries": len(combined),
            "mode_entry_counts": mode_counts,
            "entries": combined,
        }
        mp = m_dir / out_name
        atomic_write_bytes(
            mp, dumps_strict_json_bytes(unified, indent=2), allowed_root=allowed_root
        )
        out_info[f"{ds_key}_manifest_path"] = str(mp)
        out_info[f"{ds_key}_manifest_sha256"] = sha256_file(mp)
        out_info[f"{ds_key}_total_entries"] = len(combined)
        out_info[f"{ds_key}_w1_symlinks"] = w1_symlinks
    return out_info


def _promote_staging_atomically(staging_w2: Path, final_w2: Path, sealed_root: Path) -> None:
    """Atomically swap ``staging_w2`` into ``final_w2`` with rollback & directory ``os.fsync``."""
    backup = sealed_root / ".wave2_overlays_prev_swap"
    if backup.exists():
        shutil.rmtree(backup)
    staged_in_parent = sealed_root / f".wave2_overlays_next_{os.getpid()}"
    if staged_in_parent.exists():
        shutil.rmtree(staged_in_parent)
    # Move onto same filesystem parent so final rename is atomic
    os.rename(staging_w2, staged_in_parent)
    _fsync_dir(sealed_root)
    moved_prev = False
    try:
        if final_w2.exists():
            os.rename(final_w2, backup)
            moved_prev = True
        os.rename(staged_in_parent, final_w2)
        _fsync_dir(sealed_root)
    except OSError:
        if moved_prev and backup.exists() and not final_w2.exists():
            os.rename(backup, final_w2)
            _fsync_dir(sealed_root)
        raise
    if backup.exists():
        shutil.rmtree(backup)
        _fsync_dir(sealed_root)


def verify_wave2_manifest(
    manifest_path: Path,
    *,
    sealed_root: Path,
    wave2_dir: Path,
    verify_w1_sha: bool = False,
) -> dict[str, Any]:
    """Fail-closed verifier checking safe paths, dup/extra files, SHA-256, NULL ts & bijection."""
    base_err: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "all_ok": False,
        "symlink_count": 0,
        "tmp_count": 0,
        "missing_files": 0,
        "size_mismatches": 0,
        "sha_mismatches": 0,
        "unsafe_paths": 0,
        "duplicate_rel_paths": 0,
        "extra_unmanifested_files": 0,
        "null_or_sentinel_ts": 0,
        "mode_a_leaks": 0,
        "mode_b_leaks": 0,
        "total_active_nonfinite": 0,
        "total_inactive_finite": 0,
        "total_invalid_era_codes": 0,
        "parquet_read_errors": 0,
        "w1_missing_or_symlink": 0,
        "n_wave2_entries_checked": 0,
        "net_new_bytes": 0,
        "errors": [],
    }
    try:
        raw_text = manifest_path.read_text(encoding="utf-8")
        doc = loads_strict_json(raw_text)
        if not isinstance(doc, dict) or not isinstance(doc.get("entries"), list):
            base_err["errors"].append("Manifest root must be JSON object with 'entries' list")
            return base_err
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        base_err["errors"].append(f"Failed to read/parse manifest: {exc}")
        return base_err

    errors: list[str] = []
    symlink_count = 0
    tmp_count = 0
    disk_w2_files: set[str] = set()
    seen_inodes: dict[int, int] = {}
    self_rel_try: str | None = None
    try:
        self_rel_try = manifest_path.resolve().relative_to(sealed_root.resolve()).as_posix()
    except ValueError:
        self_rel_try = None

    manifest_exempt = {
        f"wave2_overlays/manifests/{DS1_WAVE2_MANIFEST_NAME}",
        f"wave2_overlays/manifests/{DS2_WAVE2_MANIFEST_NAME}",
    }
    if self_rel_try is not None:
        manifest_exempt.add(self_rel_try)

    if wave2_dir.exists():
        for dirpath, dirnames, filenames in os.walk(wave2_dir, followlinks=False):
            dp = Path(dirpath)
            for dn in dirnames:
                if stat.S_ISLNK(os.lstat(dp / dn).st_mode):
                    symlink_count += 1
                    errors.append(f"symlink_dir:{dp / dn}")
            for fn in filenames:
                fp = dp / fn
                st_f = os.lstat(fp)
                if stat.S_ISLNK(st_f.st_mode):
                    symlink_count += 1
                    errors.append(f"symlink_file:{fp}")
                    continue
                if fn.endswith((".tmp", ".w2part")):
                    tmp_count += 1
                    errors.append(f"temp_file:{fp}")
                    continue
                rel_p = f"wave2_overlays/{fp.relative_to(wave2_dir).as_posix()}"
                seen_inodes.setdefault(int(st_f.st_ino), int(st_f.st_size))
                if rel_p not in manifest_exempt:
                    disk_w2_files.add(rel_p)
    else:
        errors.append(f"wave2_dir_missing:{wave2_dir}")

    seen_rel: set[str] = set()
    manifest_w2_files: set[str] = set()
    missing = 0
    size_mm = 0
    sha_mm = 0
    unsafe_p = 0
    dups = 0
    null_ts = 0
    leak_a = 0
    leak_b = 0
    act_nf = 0
    inact_f = 0
    inv_era = 0
    pq_errs = 0
    w1_bad = 0
    w2_checked = 0

    for entry in doc["entries"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("rel_path"), str):
            unsafe_p += 1
            errors.append("malformed_entry")
            continue
        rp = entry["rel_path"]
        if rp in seen_rel:
            dups += 1
            errors.append(f"duplicate_rel_path:{rp}")
            continue
        seen_rel.add(rp)
        # Path traversal & symlink check on every rel_path!
        if rp.startswith("/") or "\x00" in rp or ".." in Path(rp).parts:
            unsafe_p += 1
            errors.append(f"unsafe_rel_path:{rp}")
            continue
        try:
            fp = require_safe_path(sealed_root / rp, sealed_root)
        except ValueError as exc:
            unsafe_p += 1
            errors.append(f"unsafe_path:{rp}:{exc}")
            continue

        is_w2 = rp.startswith("wave2_overlays/")
        if not is_w2:
            try:
                st_w1 = os.lstat(fp)
            except OSError:
                w1_bad += 1
                errors.append(f"w1_missing:{rp}")
                continue
            if stat.S_ISLNK(st_w1.st_mode):
                w1_bad += 1
                errors.append(f"w1_symlink:{rp}")
                continue
            if verify_w1_sha and sha256_file(fp) != str(entry.get("sha256", "")):
                sha_mm += 1
                errors.append(f"w1_sha_mismatch:{rp}")
            continue

        manifest_w2_files.add(rp)
        w2_checked += 1
        try:
            st_f = os.lstat(fp)
        except OSError:
            missing += 1
            errors.append(f"missing:{rp}")
            continue
        if stat.S_ISLNK(st_f.st_mode):
            symlink_count += 1
            errors.append(f"symlink:{rp}")
            continue
        exp_sz = entry.get("size_bytes")
        if exp_sz is not None and int(st_f.st_size) != int(exp_sz):
            size_mm += 1
            errors.append(f"size_mismatch:{rp}")
        exp_sha = str(entry.get("sha256", ""))
        got_sha = sha256_file(fp)
        if got_sha != exp_sha:
            sha_mm += 1
            errors.append(f"sha_mismatch:{rp}")
            continue  # Skip parsing tampered file!

        if rp.endswith(".parquet"):
            try:
                tbl = pq.read_table(fp)
            except (pa.ArrowException, OSError, ValueError) as exc:
                pq_errs += 1
                errors.append(f"parquet_read_error:{rp}:{exc}")
                continue
            dm = str(entry.get("data_mode", ""))
            if "avail_ts_ns" in tbl.schema.names and tbl.num_rows > 0:
                if tbl["avail_ts_ns"].null_count > 0:
                    null_ts += int(tbl["avail_ts_ns"].null_count)
                    errors.append(f"null_avail_ts_ns:{rp}")
                else:
                    ts_v = tbl["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
                    n_sent = int(np.sum(_is_missing_ts_sentinel_arr(ts_v)))
                    if n_sent > 0:
                        null_ts += n_sent
                        errors.append(f"sentinel_avail_ts_ns:{rp}:{n_sent}")
                    if dm == "MODE_A_PRE2024":
                        bad_a = int(np.sum(ts_v >= SEAL_CUTOFF_TS_NS))
                        if bad_a > 0:
                            leak_a += bad_a
                            errors.append(f"mode_a_leak:{rp}:{bad_a}")
                    elif dm == "MODE_B_2024PLUS":
                        bad_b = int(np.sum(ts_v < SEAL_CUTOFF_TS_NS))
                        if bad_b > 0:
                            leak_b += bad_b
                            errors.append(f"mode_b_leak:{rp}:{bad_b}")
            md = tbl.schema.metadata or {}
            if b"v15_feature_presence_map_json" in md:
                try:
                    brep = audit_wave2_overlay_bijection(tbl)
                    act_nf += int(brep["total_active_nonfinite"])
                    inact_f += int(brep["total_inactive_finite"])
                    inv_era += int(brep["total_invalid_era_codes"])
                except (ValueError, KeyError, TypeError) as exc:
                    pq_errs += 1
                    errors.append(f"bijection_error:{rp}:{exc}")

    extras = sorted(disk_w2_files - manifest_w2_files)
    for ex in extras[:20]:
        errors.append(f"unmanifested_extra_file:{ex}")

    all_ok = (
        symlink_count == 0
        and tmp_count == 0
        and missing == 0
        and size_mm == 0
        and sha_mm == 0
        and unsafe_p == 0
        and dups == 0
        and len(extras) == 0
        and null_ts == 0
        and leak_a == 0
        and leak_b == 0
        and act_nf == 0
        and inact_f == 0
        and inv_era == 0
        and pq_errs == 0
        and w1_bad == 0
        and not errors
    )
    return {
        "manifest_path": str(manifest_path),
        "all_ok": all_ok,
        "symlink_count": symlink_count,
        "tmp_count": tmp_count,
        "missing_files": missing,
        "size_mismatches": size_mm,
        "sha_mismatches": sha_mm,
        "unsafe_paths": unsafe_p,
        "duplicate_rel_paths": dups,
        "extra_unmanifested_files": len(extras),
        "null_or_sentinel_ts": null_ts,
        "mode_a_leaks": leak_a,
        "mode_b_leaks": leak_b,
        "total_active_nonfinite": act_nf,
        "total_inactive_finite": inact_f,
        "total_invalid_era_codes": inv_era,
        "parquet_read_errors": pq_errs,
        "w1_missing_or_symlink": w1_bad,
        "n_wave2_entries_checked": w2_checked,
        "net_new_bytes": sum(seen_inodes.values()),
        "errors": errors[:50],
    }


def verify_all_wave2(
    *,
    sealed_root: Path = DEFAULT_SEALED_ROOT,
    verify_w1_sha: bool = False,
) -> dict[str, Any]:
    """Verify full materialized Wave-2 extension, both DS1/DS2 manifests & W1 preservation."""
    w2_dir = sealed_root / "wave2_overlays"
    m1 = w2_dir / "manifests" / DS1_WAVE2_MANIFEST_NAME
    m2 = w2_dir / "manifests" / DS2_WAVE2_MANIFEST_NAME
    r1 = verify_wave2_manifest(
        m1, sealed_root=sealed_root, wave2_dir=w2_dir, verify_w1_sha=verify_w1_sha
    )
    r2 = verify_wave2_manifest(
        m2, sealed_root=sealed_root, wave2_dir=w2_dir, verify_w1_sha=verify_w1_sha
    )

    orig_ds1_p = sealed_root / "manifests" / ORIGINAL_DS1_MANIFEST_NAME
    orig_ds2_p = sealed_root / "manifests" / ORIGINAL_DS2_MANIFEST_NAME
    ds1_ok = orig_ds1_p.exists() and sha256_file(orig_ds1_p) == ORIGINAL_DS1_SHA256
    ds2_ok = orig_ds2_p.exists() and sha256_file(orig_ds2_p) == ORIGINAL_DS2_SHA256

    existing_330 = load_existing_wave1_feature_names(sealed_root)
    w2_feat_names: set[str] = set()
    schema_read_ok = True
    ma_dir = w2_dir / "modeA_pre2024"
    if ma_dir.exists():
        for pf in sorted(ma_dir.glob("w2_*.parquet")):
            try:
                md = pq.read_schema(pf).metadata or {}
                if b"v15_feature_cols_json" in md:
                    w2_feat_names.update(
                        loads_strict_json(md[b"v15_feature_cols_json"].decode("utf-8"))
                    )
            except (pa.ArrowException, OSError, ValueError, KeyError, TypeError):
                schema_read_ok = False
    overlap = len(w2_feat_names.intersection(existing_330))
    net_b = max(int(r1["net_new_bytes"]), int(r2["net_new_bytes"]))

    return {
        "all_ok": (
            bool(r1["all_ok"])
            and bool(r2["all_ok"])
            and ds1_ok
            and ds2_ok
            and schema_read_ok
            and overlap == 0
            and net_b <= MAX_WAVE2_NET_BYTES
        ),
        "schema_read_ok": schema_read_ok,
        "original_ds1_sha256_preserved": ds1_ok,
        "original_ds2_sha256_preserved": ds2_ok,
        "existing_330_count": len(existing_330),
        "distinct_new_wave2_features": len(w2_feat_names),
        "overlap_with_existing_330": overlap,
        "net_new_bytes": net_b,
        "net_new_mib": round(net_b / (1024.0 * 1024.0), 3),
        "symlink_count": max(int(r1["symlink_count"]), int(r2["symlink_count"])),
        "tmp_count": max(int(r1["tmp_count"]), int(r2["tmp_count"])),
        "mode_a_leaks": max(int(r1["mode_a_leaks"]), int(r2["mode_a_leaks"])),
        "mode_b_leaks": max(int(r1["mode_b_leaks"]), int(r2["mode_b_leaks"])),
        "total_active_nonfinite": max(
            int(r1["total_active_nonfinite"]), int(r2["total_active_nonfinite"])
        ),
        "total_inactive_finite": max(
            int(r1["total_inactive_finite"]), int(r2["total_inactive_finite"])
        ),
        "ds1_manifest_sha256": sha256_file(m1) if m1.exists() else "",
        "ds2_manifest_sha256": sha256_file(m2) if m2.exists() else "",
        "ds1": r1,
        "ds2": r2,
    }


def seal_wave2_manifests_into_v15(sealed_root: Path = DEFAULT_SEALED_ROOT) -> dict[str, str]:
    """Opt-in copy of ONLY the 2 new Wave-2 manifests into ``sealed_root/manifests/``."""
    w2_m = sealed_root / "wave2_overlays/manifests"
    dst_m = sealed_root / "manifests"
    out: dict[str, str] = {}
    for name in (DS1_WAVE2_MANIFEST_NAME, DS2_WAVE2_MANIFEST_NAME):
        src = w2_m / name
        if not src.exists():
            raise FileNotFoundError(f"Wave-2 manifest missing: {src}")
        dst = require_safe_path(dst_m / name, sealed_root)
        atomic_write_bytes(dst, src.read_bytes(), allowed_root=sealed_root)
        out[name] = sha256_file(dst)
    return out


def build_all_wave2(
    *,
    sealed_root: Path = DEFAULT_SEALED_ROOT,
    staging_root: Path = DEFAULT_STAGING_ROOT,
    v14_dir: Path = DEFAULT_V14_DIR,
    v13_dir: Path = DEFAULT_V13_DIR,
    lake_dir: Path = DEFAULT_LAKE_DIR,
    skip_network: bool = False,
    min_host_delay_s: float = DEFAULT_MIN_HOST_DELAY_S,
) -> dict[str, Any]:
    """Run complete atomic Wave-2 build in ``staging_root`` and promote into ``wave2_overlays/``."""
    if not math.isfinite(min_host_delay_s) or min_host_delay_s < 1.0:
        raise ValueError(f"min_host_delay_s must be finite >= 1.0, got {min_host_delay_s!r}")
    t0 = time.monotonic()
    final_w2 = sealed_root / "wave2_overlays"
    existing_raw = final_w2 / "raw_harvest" if (final_w2 / "raw_harvest").exists() else None

    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging_w2 = staging_root / "wave2_overlays"
    raw_dir = staging_w2 / "raw_harvest"
    repairs_dir = staging_w2 / "repairs"
    ma_dir = staging_w2 / "modeA_pre2024"
    mb_dir = staging_w2 / "modeB_2024plus"
    for d in (raw_dir, repairs_dir, ma_dir, mb_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Phase 1: Polite live public feed harvest (reuses all verified cached HTTP-200 files!)
    harvest_audit = harvest_live_feeds(
        raw_dir,
        allowed_root=staging_root,
        existing_raw_dir=existing_raw,
        skip_network=skip_network,
        min_host_delay_s=min_host_delay_s,
    )

    # Phase 2: Reversible 1-by-1 repair layer + IEEE-754 bit-exact repair ledger
    repairs_summary, overrides = build_all_reversible_repairs(
        sealed_root,
        raw_dir,
        v14_dir,
        v13_dir,
        lake_dir,
        repairs_dir,
        allowed_root=staging_root,
    )

    # Phase 3: Load ALL 330 distinct Wave-1 Mode A features for cross-wave |r|>0.999 gate!
    existing_330, w1_ref_tables = _load_wave1_mode_a_tables(sealed_root)

    # Phase 4: Build 6 multi-modal pure IEEE FP64 causal overlays & run Mode-A-only gate
    overlay_builders = (
        (
            "w2_macro_curves_stress_policy",
            lambda: _build_overlay_1_macro_curves(sealed_root, raw_dir, v14_dir),
        ),
        (
            "w2_vol_surface_corr_dispersion",
            lambda: _build_overlay_2_vol_surface(sealed_root, raw_dir, v14_dir),
        ),
        (
            "w2_academic_factors_1926_2026",
            lambda: _build_overlay_3_academic_factors(sealed_root, raw_dir, v14_dir),
        ),
        (
            "w2_us_equity_physics_intraday",
            lambda: _build_overlay_4_us_equity_physics(
                sealed_root, raw_dir, v14_dir, repairs_dir, overrides
            ),
        ),
        (
            "w2_cn_ashare_physics_macro",
            lambda: _build_overlay_5_cn_ashare_physics(sealed_root, v14_dir, repairs_dir),
        ),
        (
            "w2_crypto_derivs_onchain_physics",
            lambda: _build_overlay_6_crypto_derivs(sealed_root, raw_dir, v14_dir, v13_dir),
        ),
    )

    all_kept_names: set[str] = set()
    kept_w2_ref_tables: list[tuple[str, np.ndarray, dict[str, np.ndarray]]] = []
    total_candidates = 0
    total_act_nf = 0
    total_inact_f = 0
    uncomp_total = 0
    dense_total = 0
    zstd_total = 0
    tables_report: dict[str, Any] = {}
    builder_diags: dict[str, Any] = {}

    for tname, fn_build in overlay_builders:
        full_tbl, bdiag = fn_build()
        builder_diags[tname] = bdiag
        ta_raw, tb_raw = split_table_mode_a_b(full_tbl, ts_col="avail_ts_ns")
        dcol = "decision_date" if "decision_date" in ta_raw.schema.names else "session_date"
        tgt_eps = np.array(
            [iso_to_epoch_day(str(d)[:10]) for d in ta_raw[dcol].to_pylist()], dtype=np.int64
        )
        # Exact-date Mode-A alignment against ALL Wave-1 refs AND ALL prior Wave-2 packs
        # across BOTH decision_date and session_date grids (W2A2-P0-01b fix!)
        ref_aligned = _align_ref_tables_to_epochs(tgt_eps, [*w1_ref_tables, *kept_w2_ref_tables])

        ta_k, tb_k, greport = run_wave2_mode_a_anti_noise_gate(
            ta_raw,
            tb_raw,
            table_name=tname,
            corr_thresh=COLLINEARITY_DROP_THRESH,
            min_obs=COLLINEARITY_MIN_OBS,
            existing_names=existing_330 | all_kept_names,
            ref_mode_a_aligned_vecs=ref_aligned,
        )
        ord_ep = np.argsort(tgt_eps, kind="mergesort")
        ep_sorted = tgt_eps[ord_ep]
        pack_cols = {
            f"w2_prev::{tname}::{kc}": ta_k[kc]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)[ord_ep]
            for kc in greport["kept_features"]
        }
        if pack_cols:
            kept_w2_ref_tables.append((tname, ep_sorted, pack_cols))

        ba = audit_wave2_overlay_bijection(ta_k)
        bb = audit_wave2_overlay_bijection(tb_k)
        total_act_nf += int(ba["total_active_nonfinite"]) + int(bb["total_active_nonfinite"])
        total_inact_f += int(ba["total_inactive_finite"]) + int(bb["total_inactive_finite"])
        if total_act_nf > 0 or total_inact_f > 0:
            raise RuntimeError(f"Bijection violation in {tname}: A={ba}, B={bb}")

        pa_out = ma_dir / f"{tname}.parquet"
        pb_out = mb_dir / f"{tname}.parquet"
        atomic_write_parquet(pa_out, ta_k, allowed_root=staging_root)
        atomic_write_parquet(pb_out, tb_k, allowed_root=staging_root)

        u_a = _parquet_uncompressed_bytes(pa_out)
        u_b = _parquet_uncompressed_bytes(pb_out)
        # Uniform post-write pq.read_table column byte accounting across all 29 Parquets
        d_a = sum(int(col.nbytes) for col in pq.read_table(pa_out).columns)
        d_b = sum(int(col.nbytes) for col in pq.read_table(pb_out).columns)
        z_a = int(pa_out.stat().st_size)
        z_b = int(pb_out.stat().st_size)
        uncomp_total += u_a + u_b
        dense_total += d_a + d_b
        zstd_total += z_a + z_b

        total_candidates += int(greport["n_candidates"])
        all_kept_names.update(greport["kept_features"])
        greport["modeA_rows"] = ta_k.num_rows
        greport["modeB_rows"] = tb_k.num_rows
        greport["modeA_zstd_bytes"] = z_a
        greport["modeB_zstd_bytes"] = z_b
        greport["modeA_uncompressed_bytes"] = u_a
        greport["modeB_uncompressed_bytes"] = u_b
        greport["modeA_dense_arrow_bytes"] = d_a
        greport["modeB_dense_arrow_bytes"] = d_b
        greport["modeA_date_min"] = str(ta_k[dcol][0].as_py()) if ta_k.num_rows > 0 else ""
        greport["modeA_date_max"] = str(ta_k[dcol][-1].as_py()) if ta_k.num_rows > 0 else ""
        greport["modeB_date_min"] = str(tb_k[dcol][0].as_py()) if tb_k.num_rows > 0 else ""
        greport["modeB_date_max"] = str(tb_k[dcol][-1].as_py()) if tb_k.num_rows > 0 else ""
        tables_report[tname] = greport

    # Include repair Parquets in total compression audit as well
    rep_uncomp = 0
    rep_dense = 0
    rep_zstd = 0
    for rpq in sorted(repairs_dir.glob("*.parquet")):
        rep_uncomp += _parquet_uncompressed_bytes(rpq)
        rep_dense += sum(int(col.nbytes) for col in pq.read_table(rpq).columns)
        rep_zstd += int(rpq.stat().st_size)
    all_pq_uncomp = uncomp_total + rep_uncomp
    all_pq_dense = dense_total + rep_dense
    all_pq_zstd = zstd_total + rep_zstd
    ratio_overlays = (uncomp_total / float(zstd_total)) if zstd_total > 0 else 0.0
    ratio_overlays_dense = (dense_total / float(zstd_total)) if zstd_total > 0 else 0.0
    ratio_all_pq = (all_pq_uncomp / float(all_pq_zstd)) if all_pq_zstd > 0 else 0.0
    ratio_all_pq_dense = (all_pq_dense / float(all_pq_zstd)) if all_pq_zstd > 0 else 0.0

    gate_summary = {
        "schema_version": WAVE2_SCHEMA_VERSION,
        "fit_split": "MODE_A_PRE2024_ONLY",
        "corr_thresh": COLLINEARITY_DROP_THRESH,
        "existing_330_count": len(existing_330),
        "total_candidates": total_candidates,
        "total_distinct_new_features": len(all_kept_names),
        "overlap_with_existing_330": len(all_kept_names.intersection(existing_330)),
        "total_active_nonfinite": total_act_nf,
        "total_inactive_finite": total_inact_f,
        "compression_audit": {
            "overlay_dense_arrow_bytes": dense_total,
            "overlay_parquet_encoded_uncomp_bytes": uncomp_total,
            "overlay_zstd_bytes": zstd_total,
            "overlay_dense_vs_zstd_ratio": round(ratio_overlays_dense, 2),
            "overlay_parquet_encoded_vs_zstd_ratio": round(ratio_overlays, 2),
            "repair_dense_arrow_bytes": rep_dense,
            "repair_parquet_encoded_uncomp_bytes": rep_uncomp,
            "repair_zstd_bytes": rep_zstd,
            "all_parquet_dense_arrow_bytes": all_pq_dense,
            "all_parquet_encoded_uncomp_bytes": all_pq_uncomp,
            "all_parquet_zstd_bytes": all_pq_zstd,
            "all_parquet_dense_vs_zstd_ratio": round(ratio_all_pq_dense, 2),
            "all_parquet_encoded_vs_zstd_ratio": round(ratio_all_pq, 2),
        },
        "builder_diagnostics": builder_diags,
        "tables": tables_report,
    }
    atomic_write_bytes(
        ma_dir / "w2_anti_noise_redundancy_gate_modeA.json",
        dumps_strict_json_bytes(gate_summary, indent=2),
        allowed_root=staging_root,
    )

    # Phase 5: Emit unified DS1/DS2 Wave-2 SHA-256 manifests (real os.lstat on W1!)
    manifest_info = emit_unified_wave2_manifests(
        sealed_root,
        staging_w2,
        allowed_root=staging_root,
        harvest_audit=harvest_audit,
        repairs_summary=repairs_summary,
        gate_summary=gate_summary,
    )

    # Phase 6: Atomic promotion into dataset_v15_purified_sealed/wave2_overlays/
    _promote_staging_atomically(staging_w2, final_w2, sealed_root)
    if staging_root.exists():
        shutil.rmtree(staging_root)

    # Phase 7: End-to-end verification of promoted directory
    verify_res = verify_all_wave2(sealed_root=sealed_root)
    elapsed_s = round(time.monotonic() - t0, 2)
    return {
        "schema_version": WAVE2_SCHEMA_VERSION,
        "elapsed_seconds": elapsed_s,
        "harvest": {k: v for k, v in harvest_audit.items() if k != "receipts"},
        "ledger_total_entries": repairs_summary["ledger_total_entries"],
        "gate": {
            k: v for k, v in gate_summary.items() if k not in ("tables", "builder_diagnostics")
        },
        "per_table_counts": {
            tn: {
                "candidates": tr["n_candidates"],
                "kept": tr["n_kept"],
                "dropped": tr["n_dropped"],
                "w1_collinear_drops": sum(
                    1
                    for r in tr["dropped_reasons"].values()
                    if r.startswith("collinear_with_wave1:")
                ),
                "modeA_rows": tr["modeA_rows"],
                "modeB_rows": tr["modeB_rows"],
            }
            for tn, tr in tables_report.items()
        },
        "manifests": manifest_info,
        "verify": {k: v for k, v in verify_res.items() if k not in ("ds1", "ds2")},
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="V15 Wave-2 Data Bible, Reversible 1-by-1 Repairs & Multi-Modal Feature Builder"
    )
    p.add_argument("--build-all", action="store_true", help="Run full staged build & atomic swap")
    p.add_argument("--skip-network", action="store_true", help="Use cached raw harvest files only")
    p.add_argument("--verify-only", action="store_true", help="Verify sealed Wave-2 overlays only")
    p.add_argument("--verify-w1-sha", action="store_true", help="Also re-hash all Wave-1 entries")
    p.add_argument(
        "--seal-into-v15",
        action="store_true",
        help="Copy ONLY the 2 new Wave-2 unified manifests into sealed_root/manifests/",
    )
    p.add_argument(
        "--min-host-delay",
        type=float,
        default=DEFAULT_MIN_HOST_DELAY_S,
        help="Minimum polite delay (seconds, finite >= 1.0) between requests to same host",
    )
    p.add_argument("--sealed-root", type=Path, default=DEFAULT_SEALED_ROOT)
    p.add_argument("--staging-root", type=Path, default=DEFAULT_STAGING_ROOT)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint emitting strict RFC-8259 JSON summary to stdout."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if not math.isfinite(args.min_host_delay) or args.min_host_delay < 1.0:
        parser.error(f"--min-host-delay must be finite >= 1.0, got {args.min_host_delay!r}")
    if args.verify_only:
        res = verify_all_wave2(sealed_root=args.sealed_root, verify_w1_sha=args.verify_w1_sha)
        print(dumps_strict_json_str(res, indent=2))
        return 0 if res["all_ok"] else 1
    if args.build_all:
        res = build_all_wave2(
            sealed_root=args.sealed_root,
            staging_root=args.staging_root,
            skip_network=args.skip_network,
            min_host_delay_s=args.min_host_delay,
        )
        if args.seal_into_v15:
            res["sealed_into_v15"] = seal_wave2_manifests_into_v15(args.sealed_root)
        print(dumps_strict_json_str(res, indent=2))
        return 0 if res["verify"]["all_ok"] else 1
    if args.seal_into_v15:
        out = seal_wave2_manifests_into_v15(args.sealed_root)
        print(dumps_strict_json_str({"sealed_into_v15": out}, indent=2))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
