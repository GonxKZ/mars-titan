"""Clean, resilient, rate-limited public HTTP/HTTPS harvesters for V15 Tier A Clean Data Layer.

Strict operational & epistemic rules enforced:
1. **Zero CAPTCHA / Cloudflare / auth-wall bypass:** Uses ONLY direct free public endpoints
   (CSV, XLSX/XLS, TXT, ZIP+.CHECKSUM). If any endpoint returns a challenge page, 403/404,
   or network error, it is logged transparently in the returned ``HarvestRecord`` without
   ever faking data.
2. **IPv4 + HTTP/2 transport (`curl -4`):** Avoids Python ``urllib`` IPv6/HTTP1.1 hangs on
   FRED/ALFRED while respecting polite per-host rate limits.
3. **Strict Mode A vs Mode B physical & temporal split:**
   - **Mode A (``modeA_pre2024``):** EVERY persisted row strictly satisfies
     ``avail_ts_ns < 1_704_067_200_000_000_000`` AND ``obs_ts_ns < 1_704_067_200_000_000_000``
     (``< 2024-01-01T00:00:00Z``). Raw responses containing post-2023 rows are parsed strictly
     in memory and never written unsealed under ``modeA_pre2024/``.
   - **Mode B (``modeB_live_t0``):** Delta partition holding rows with
     ``avail_ts_ns >= 1_704_067_200_000_000_000`` (``2024-01-01 -> HOY T-0``).
4. **Hard Shiller ``+4M (>= 120d)`` PIT lag:** Enforced unconditionally on ``CAPE``,
   ``D``, and ``E`` columns from Robert Shiller's ``ie_data.xls``.
5. **Cryptographic integrity:** Atomic writes + SHA-256 verification on every output Parquet
   and strict ``.CHECKSUM`` verification on every Binance Vision archive.
"""

from __future__ import annotations

import calendar
import datetime as dt
import hashlib
import io
import ipaddress
import math
import os
import re
import socket
import struct
import subprocess
import threading
import time
import urllib.parse
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import openpyxl
import pandas as pd
import xlrd
from openpyxl.utils.exceptions import InvalidFileException

SEAL_DATE_ISO: str = "2024-01-01"
SEAL_TS_NS: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
SHILLER_MIN_PIT_LAG_DAYS: int = 120
VIX1D_LIVE_INCEPTION_ISO: str = "2023-04-24"
_US_EASTERN_TZ = ZoneInfo("America/New_York")
USER_AGENT: str = "Mozilla/5.0 (compatible; MARS-TITAN-V15-Research/1.0)"

# Required FRED series (resolving all Stage-1 macro skips + core yield/credit/fx/gas)
REQUIRED_FRED_SERIES: tuple[str, ...] = (
    "PCEPILFE",
    "RSXFS",
    "RSAFS",
    "CPIAUCSL",
    "UNRATE",
    "PAYEMS",
    "INDPRO",
    "DGS2",
    "DGS10",
    "BAMLH0A0HYM2",
    "BAMLC0A0CM",
    "DTWEXBGS",
    "DHHNGSP",
)

# Complementary free FRED series for full curve curvature, historical credit & TIPS real rates
COMPLEMENTARY_FRED_SERIES: tuple[str, ...] = (
    "DGS5",
    "DGS3MO",
    "DAAA",
    "DBAA",
    "DFII10",
)

DAILY_MARKET_FRED_SERIES: frozenset[str] = frozenset(
    {
        "DGS2",
        "DGS5",
        "DGS10",
        "DGS3MO",
        "BAMLH0A0HYM2",
        "BAMLC0A0CM",
        "DAAA",
        "DBAA",
        "DFII10",
        "DTWEXBGS",
        "DHHNGSP",
    }
)

# Full §16.4 18-series revisable US macro ledger (documented transparently vs public CSV subset)
ALFRED_SPEC_18_SERIES: tuple[str, ...] = (
    "CPIAUCSL",
    "CPILFESL",
    "PCEPILFE",
    "PCEPI",
    "PCE",
    "PPIACO",
    "RSXFS",
    "GDPC1",
    "GDP",
    "A191RL1Q225SBEA",
    "PAYEMS",
    "UNRATE",
    "INDPRO",
    "ICSA",
    "M2SL",
    "UMCSENT",
    "HOUST",
    "DGORDER",
)

# Documented official agency release clocks (ET); ALFRED date-only CSV vintages are
# STILL conservatively shifted to next US session open (09:30 ET, DATE_ONLY_SHIFTED_T_PLUS_1)!
ALFRED_AGENCY_RELEASE_CLOCKS_ET: dict[str, str] = {
    "CPIAUCSL": "BLS 08:30 ET",
    "CPILFESL": "BLS 08:30 ET",
    "PPIACO": "BLS 08:30 ET",
    "PAYEMS": "BLS 08:30 ET",
    "UNRATE": "BLS 08:30 ET",
    "PCEPILFE": "BEA 08:30 ET",
    "PCEPI": "BEA 08:30 ET",
    "PCE": "BEA 08:30 ET",
    "GDPC1": "BEA 08:30 ET",
    "GDP": "BEA 08:30 ET",
    "A191RL1Q225SBEA": "BEA 08:30 ET",
    "RSXFS": "Census 08:30 ET",
    "HOUST": "Census 08:30 ET",
    "DGORDER": "Census 08:30 ET",
    "ICSA": "DOL 08:30 ET",
    "INDPRO": "Fed_Board 09:15 ET",
    "UMCSENT": "UMich 10:00 ET",
    "M2SL": "Fed_Board 13:00 ET",
}

# Verified earliest ALFRED vintage dates (eliminating V14's blind 404s on PCEPILFE & RSXFS!)
ALFRED_SERIES_INCEPTION: dict[str, str] = {
    "PCEPILFE": "2000-08-31",
    "RSXFS": "2001-06-30",
    "CPIAUCSL": "1999-01-31",
    "UNRATE": "1999-01-31",
    "PAYEMS": "1999-01-31",
    "INDPRO": "1999-01-31",
}

CBOE_VOL_SERIES: tuple[str, ...] = ("VIX", "VIX1D", "VIX9D", "VIX3M", "VVIX", "SKEW")

WB_CMO_PAGE_URL: str = "https://www.worldbank.org/en/research/commodity-markets"
WB_CMO_FALLBACK_XLSX_URL: str = (
    "https://thedocs.worldbank.org/en/doc/"
    "74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Historical-Data-Monthly.xlsx"
)
SHILLER_PRIMARY_URL: str = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls"
)
SHILLER_YALE_FALLBACK_URL: str = "https://www.econ.yale.edu/~shiller/data/ie_data.xls"

_CHALLENGE_MARKERS: tuple[bytes, ...] = (
    b"cf-chl-",
    b"just a moment...",
    b"g-recaptcha",
    b"hcaptcha",
    b"cf-turnstile",
    b"enable javascript and cookies to continue",
)


class SealViolationError(RuntimeError):
    """Raised if any post-2023 observation or availability timestamp reaches Mode A."""


class ChecksumMismatchError(RuntimeError):
    """Raised if a downloaded archive fails SHA-256 verification against its .CHECKSUM."""


@dataclass
class HarvestRecord:
    """Transparent audit receipt for one harvested source/series."""

    group: str
    series_id: str
    status: str  # "ok", "partial", "blocked_by_challenge", "unavailable", "error"
    url: str
    rows_mode_a: int = 0
    rows_mode_b: int = 0
    mode_a_first_date: str | None = None
    mode_a_last_date: str | None = None
    mode_b_first_date: str | None = None
    mode_b_last_date: str | None = None
    mode_a_path: str | None = None
    mode_b_path: str | None = None
    mode_a_sha256: str | None = None
    mode_b_sha256: str | None = None
    mode_a_bytes: int = 0
    mode_b_bytes: int = 0
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_mode_b: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "group": self.group,
            "series_id": self.series_id,
            "status": self.status,
            "url": self.url,
            "rows_mode_a": self.rows_mode_a,
            "mode_a_first_date": self.mode_a_first_date,
            "mode_a_last_date": self.mode_a_last_date,
            "mode_a_path": self.mode_a_path,
            "mode_a_sha256": self.mode_a_sha256,
            "mode_a_bytes": self.mode_a_bytes,
            "notes": self.notes,
            "extra": dict(self.extra),
        }
        if include_mode_b:
            out.update(
                {
                    "rows_mode_b": self.rows_mode_b,
                    "mode_b_first_date": self.mode_b_first_date,
                    "mode_b_last_date": self.mode_b_last_date,
                    "mode_b_path": self.mode_b_path,
                    "mode_b_sha256": self.mode_b_sha256,
                    "mode_b_bytes": self.mode_b_bytes,
                }
            )
        return out


# ---------------------------------------------------------------------------
# Transport, Rate Limiting, Challenge Detection & Atomic I/O
# ---------------------------------------------------------------------------


class HostRateLimiter:
    """Thread-safe per-host polite minimum-interval rate limiter."""

    def __init__(self, min_interval_sec: float = 0.20) -> None:
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._lock = threading.Lock()
        self._last_ts: dict[str, float] = {}

    def wait(self, url: str) -> None:
        if self.min_interval_sec <= 0.0:
            return
        host = urllib.parse.urlparse(url).netloc.lower()
        with self._lock:
            now = time.monotonic()
            prev = self._last_ts.get(host, 0.0)
            wait_s = self.min_interval_sec - (now - prev)
            if wait_s > 0.0:
                time.sleep(wait_s)
            self._last_ts[host] = time.monotonic()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def is_challenge_page(body: bytes) -> bool:
    """Detect Cloudflare / CAPTCHA / anti-bot HTML gates (fail-closed, NEVER bypass!)."""
    sample = body[:4096].lower()
    if b"<html" not in sample and b"<!doctype html" not in sample:
        return False
    return any(marker in sample for marker in _CHALLENGE_MARKERS)


FetchFn = Callable[[str], tuple[int, bytes, str]]


_DEFAULT_MAX_FETCH_BYTES: int = 64 * 1024 * 1024
_DEFAULT_MAX_REDIRECTS: int = 5
_CURL_MAX_FILESIZE_CLI: int = (1 << 63) - 1
_SAFE_URL_TOKEN_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_YM_TOKEN_RE = re.compile(r"^\d{4}-\d{2}$")
_WORLD_BANK_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "www.worldbank.org",
        "thedocs.worldbank.org",
        "pubdocs.worldbank.org",
        "documents.worldbank.org",
        "documents1.worldbank.org",
    }
)


def _fmt_int_safe(val: int) -> str:
    """Format arbitrarily large ints without tripping CPython ``int_max_str_digits``."""
    return f"<int bit_length={val.bit_length()}>" if val.bit_length() > 128 else str(val)


def _validate_safe_token(token: str, label: str) -> str:
    """Reject path traversal / query injection / control chars in series IDs & symbols."""
    if not isinstance(token, str):
        raise ValueError(f"{label} must be str, got {type(token).__name__}")
    tok = token.strip()
    if (
        not _SAFE_URL_TOKEN_RE.fullmatch(tok)
        or ".." in tok
        or tok.startswith((".", "-"))
        or tok.endswith(".")
    ):
        raise ValueError(f"Invalid {label} token rejected: {token!r}")
    return tok


def _validate_public_https_url(url: str, *, allowed_hosts: frozenset[str] | None = None) -> str:
    """Strictly validate a public HTTPS URL before handing it to ``curl`` (S1-P0-01/CN-P1-02)."""
    if not isinstance(url, str):
        raise ValueError(f"URL must be str, got {type(url).__name__}")
    if not url:
        raise ValueError("URL must be non-empty")
    if url.startswith("-"):
        raise ValueError(f"URL must not start with '-' (CLI option injection rejected): {url!r}")
    if any(ord(c) < 0x20 or (0x7F <= ord(c) <= 0x9F) or c.isspace() for c in url):
        raise ValueError("URL must not contain control characters or whitespace")
    if any(c in "{}[]" for c in url):
        raise ValueError("URL must not contain curl glob characters ('{}[]')")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS URLs are permitted, got scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL credentials/userinfo are forbidden")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must include a non-empty hostname")
    # C12-FIN-P1-1: Fail-closed on ANY non-ASCII hostname/netloc BEFORE hostname/IP checks so
    # RFC 3490 label separators (U+3002/U+FF0E/U+FF61) and UTS-46 fullwidth labels cannot bypass
    # SSRF validation when curl/libidn2 normalizes them to ASCII.
    if not host.isascii() or not parsed.netloc.isascii():
        raise ValueError(f"Non-ASCII hostname rejected (RFC 3490/UTS-46 SSRF guard): {host!r}")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid URL port in {url!r}: {exc}") from exc
    if port is not None and port != 443:
        raise ValueError(f"Only default HTTPS port 443 is permitted, got explicit port {port}")
    host_l = host.rstrip(".").lower()
    if not host_l or host.endswith(".."):
        raise ValueError(f"Local/internal hostname rejected: {host!r}")
    if ":" in host_l:
        try:
            ipaddress.IPv6Address(host_l)
        except ValueError as exc:
            raise ValueError(f"Invalid ASCII hostname rejected: {host!r}") from exc
    elif (
        not re.fullmatch(r"[a-z0-9.-]+", host_l)
        or ".." in host_l
        or host_l.startswith((".", "-"))
        or host_l.endswith("-")
    ):
        raise ValueError(f"Invalid ASCII hostname rejected: {host!r}")
    if (
        host_l == "localhost"
        or host_l.endswith(".localhost")
        or host_l.endswith(".local")
        or host_l.endswith(".internal")
    ):
        raise ValueError(f"Local/internal hostname rejected: {host!r}")
    # Reject non-canonical inet_aton IPv4 literals (e.g. 127.1, 127.0.1, 2130706433,
    # 0x7f000001, 0177.0.0.1, 0) resolved natively by glibc/curl.
    try:
        aton_bytes = socket.inet_aton(host_l)
    except OSError:
        aton_bytes = None
    if aton_bytes is not None:
        canonical_v4 = str(ipaddress.IPv4Address(aton_bytes))
        if host_l != canonical_v4:
            raise ValueError(f"Non-canonical IPv4 literal rejected: {host!r}")
    try:
        ip_obj = ipaddress.ip_address(host_l)
    except ValueError:
        ip_obj = None
    if ip_obj is not None and (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_reserved
        or ip_obj.is_multicast
        or ip_obj.is_unspecified
    ):
        raise ValueError(f"Non-public IP literal rejected: {host!r}")
    if allowed_hosts is not None and host_l not in allowed_hosts:
        raise ValueError(f"Hostname {host_l!r} is not in the allowlist")
    return url


def curl_fetch_ipv4(
    url: str,
    *,
    timeout: int = 30,
    retries: int = 3,
    rate_limiter: HostRateLimiter | None = None,
    expect_html: bool = False,
    max_bytes: int = _DEFAULT_MAX_FETCH_BYTES,
    max_redirects: int = _DEFAULT_MAX_REDIRECTS,
    allowed_hosts: frozenset[str] | None = None,
) -> tuple[int, bytes, str]:
    """Fetch public HTTPS URL via ``curl -4`` with hop-by-hop validated redirects (no ``-L``)."""
    _validate_public_https_url(url, allowed_hosts=allowed_hosts)
    if type(expect_html) is not bool:
        raise TypeError(f"expect_html must be strict bool, got {type(expect_html).__name__}")
    if isinstance(max_bytes, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        max_bytes, (int, np.integer)
    ):
        raise ValueError(f"max_bytes must be a positive integer, got {type(max_bytes).__name__}")
    max_bytes_i = int(max_bytes)
    if max_bytes_i <= 0:
        raise ValueError(f"max_bytes must be a positive integer, got {_fmt_int_safe(max_bytes_i)}")
    if (
        isinstance(timeout, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(timeout, (int, float, np.integer, np.floating))
        or (isinstance(timeout, np.floating) and timeout.dtype in (np.float16, np.longdouble))
    ):
        raise ValueError(f"timeout must be positive finite, got {type(timeout).__name__}")
    try:
        timeout_f = float(timeout)
    except OverflowError as exc:
        raise ValueError("timeout overflows finite float64") from exc
    if not math.isfinite(timeout_f) or timeout_f <= 0.0:
        raise ValueError(f"timeout must be positive finite, got {timeout_f!r}")
    if isinstance(retries, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        retries, (int, np.integer)
    ):
        raise ValueError(f"retries must be a non-negative integer, got {type(retries).__name__}")
    retries_i = int(retries)
    if retries_i < 0:
        raise ValueError(f"retries must be a non-negative integer, got {_fmt_int_safe(retries_i)}")
    if isinstance(max_redirects, (bool, np.bool_, np.timedelta64, np.datetime64)) or not isinstance(
        max_redirects, (int, np.integer)
    ):
        raise ValueError(
            f"max_redirects must be a non-negative integer, got {type(max_redirects).__name__}"
        )
    max_redirects_i = int(max_redirects)
    if max_redirects_i < 0 or max_redirects_i > 50:
        raise ValueError(f"max_redirects must be in [0, 50], got {_fmt_int_safe(max_redirects_i)}")

    code_marker = b"\n__V15_HTTP_CODE__:"
    redir_marker = b"\n__V15_REDIR_URL__:"
    eff_marker = b"\n__V15_EFF_URL__:"
    write_out = (
        "\n__V15_HTTP_CODE__:%{http_code}"
        "\n__V15_REDIR_URL__:%{redirect_url}"
        "\n__V15_EFF_URL__:%{url_effective}"
    )
    cli_max_filesize = str(min(max_bytes_i, _CURL_MAX_FILESIZE_CLI))
    cli_timeout = str(timeout_f)
    last_code = 0
    last_err = ""
    for attempt in range(retries_i + 1):
        cur_url = url
        transient_fail = False
        for _hop in range(max_redirects_i + 1):
            _validate_public_https_url(cur_url, allowed_hosts=allowed_hosts)
            if rate_limiter is not None:
                rate_limiter.wait(cur_url)
            # Deliberately NO -L: re-validate every 3xx redirect hop before curl dials it.
            cmd = [
                "curl",
                "-4",
                "-sS",
                "-g",
                "--proto",
                "=https",
                "--tlsv1.2",
                "--max-filesize",
                cli_max_filesize,
                "-m",
                cli_timeout,
                "-w",
                write_out,
                "--",
                cur_url,
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=timeout_f + 10.0)
            except subprocess.TimeoutExpired:
                last_code = 0
                last_err = "timeout"
                transient_fail = True
                break

            raw = proc.stdout
            redir_url = ""
            if code_marker in raw and redir_marker in raw and eff_marker in raw:
                body, tail = raw.rsplit(code_marker, 1)
                code_part, rest = tail.split(redir_marker, 1)
                redir_part, eff_part = rest.split(eff_marker, 1)
                try:
                    code = int(code_part.strip())
                except ValueError:
                    code = 0
                redir_url = redir_part.decode("utf-8", "replace").strip()
                eff_url = eff_part.decode("utf-8", "replace").strip()
                if eff_url:
                    _validate_public_https_url(eff_url, allowed_hosts=allowed_hosts)
            elif code_marker in raw:
                body, code_raw = raw.rsplit(code_marker, 1)
                try:
                    code = int(code_raw.strip())
                except ValueError:
                    code = 0
            else:
                body = raw
                code = 0

            if len(body) > max_bytes_i:
                return 413, b"", f"response_exceeds_max_bytes:{_fmt_int_safe(max_bytes_i)}"

            if code in (301, 302, 303, 307, 308):
                if proc.returncode != 0:
                    last_code = code
                    stderr_txt = proc.stderr.decode("utf-8", "replace").strip()
                    last_err = stderr_txt or f"redirect_rc_{proc.returncode}"
                    transient_fail = True
                    break
                if not redir_url:
                    return code, b"", "redirect_missing_location"
                if _hop >= max_redirects_i:
                    return code, b"", f"too_many_redirects:{max_redirects_i}"
                next_url = urllib.parse.urljoin(cur_url, redir_url)
                _validate_public_https_url(next_url, allowed_hosts=allowed_hosts)
                cur_url = next_url
                continue

            if not expect_html and is_challenge_page(body):
                return 403, b"", "blocked_by_challenge"

            if code == 200 and proc.returncode == 0:
                return 200, body, ""
            if code in (400, 401, 403, 404, 410):
                return code, b"", proc.stderr.decode("utf-8", "replace").strip() or f"http_{code}"

            last_code = code
            stderr_txt = proc.stderr.decode("utf-8", "replace").strip()
            last_err = stderr_txt or f"http_{code}_rc_{proc.returncode}"
            transient_fail = True
            break
        if transient_fail and attempt < retries_i:
            time.sleep(min(1.5 * (2**attempt), 12.0))
    return last_code, b"", last_err


def _fsync_dir_best_effort(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_parquet_atomic(df: pd.DataFrame, path: Path) -> tuple[str, int]:
    """Write zstd-compressed Parquet atomically via ``O_EXCL|O_NOFOLLOW`` + pre-replace hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as fh:
                df.to_parquet(fh, index=False, compression="zstd")
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            raise
        digest = sha256_file(tmp)
        size_b = int(tmp.stat().st_size)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return digest, size_b


# ---------------------------------------------------------------------------
# Timestamp & Strict Mode A / Mode B Split Helpers
# ---------------------------------------------------------------------------


def iso_to_utc_ns(iso_date: str, hour: int = 0, minute: int = 0) -> int:
    d = dt.date.fromisoformat(iso_date[:10])
    t = dt.datetime(d.year, d.month, d.day, hour, minute, tzinfo=dt.UTC)
    return int(t.timestamp() * 1e9)


def us_session_open_utc_ns(d: dt.date | str) -> int:
    """Exact DST-aware US regular session open (09:30 America/New_York) in UTC ns."""
    day = dt.date.fromisoformat(d[:10]) if isinstance(d, str) else d
    local_open = dt.datetime(day.year, day.month, day.day, 9, 30, tzinfo=_US_EASTERN_TZ)
    return int(local_open.astimezone(dt.UTC).timestamp() * 1e9)


def now_utc_ns() -> int:
    """Physical download/retrieval timestamp in UTC nanoseconds (kept separate from PIT clock)."""
    return int(dt.datetime.now(dt.UTC).timestamp() * 1e9)


_NS_PER_DAY: int = 86_400_000_000_000
_EPOCH_DATE = dt.date(1970, 1, 1)
_XNYS_SESSIONS_CACHE: pd.DatetimeIndex | None = None
_XNYS_CACHE_LOCK = threading.Lock()


def _get_xnys_sessions() -> pd.DatetimeIndex | None:
    """Lazily load and cache verified XNYS regular trading sessions via exchange_calendars."""
    global _XNYS_SESSIONS_CACHE
    if _XNYS_SESSIONS_CACHE is not None:
        return _XNYS_SESSIONS_CACHE
    with _XNYS_CACHE_LOCK:
        if _XNYS_SESSIONS_CACHE is not None:
            return _XNYS_SESSIONS_CACHE
        try:
            import exchange_calendars as xcals

            cal = xcals.get_calendar("XNYS", start="1900-01-01")
            _XNYS_SESSIONS_CACHE = cal.sessions
        except Exception:
            _XNYS_SESSIONS_CACHE = None
        return _XNYS_SESSIONS_CACHE


def next_weekday(d: dt.date) -> dt.date:
    nxt = d + dt.timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += dt.timedelta(days=1)
    return nxt


def _is_pre1970_us_fixed_holiday(d: dt.date) -> bool:
    """8A-P2-1: Observed US fixed NYSE holidays (NYD, Jul 4, Xmas) prior to 1970."""
    if d.year >= 1970:
        return False
    # Check exact date and Fri/Mon observed dates for Jan 1, Jul 4, Dec 25
    for yr in (d.year - 1, d.year, d.year + 1):
        for mo, day in ((1, 1), (7, 4), (12, 25)):
            hol = dt.date(yr, mo, day)
            if hol.weekday() == 5:  # Saturday -> observed Friday
                obs = hol - dt.timedelta(days=1)
            elif hol.weekday() == 6:  # Sunday -> observed Monday
                obs = hol + dt.timedelta(days=1)
            else:
                obs = hol
            if d == obs:
                return True
    return False


def next_us_trading_session(d: dt.date) -> dt.date:
    """Return the strictly next XNYS regular trading session after ``d`` (7A-P0-1 / 8A-P2-1).

    Uses ``exchange_calendars`` ``XNYS`` calendar so US exchange holidays (e.g., Presidents' Day
    2022-02-21, Good Friday 2008-03-21, 9/11, Sandy, Juneteenth) and pre-1970 NYD/Jul4/Xmas
    fixed holidays are skipped: ``2022-02-20`` -> ``2022-02-22``!
    Falls back to ``next_weekday`` only outside the calendar's supported range.
    """
    sessions = _get_xnys_sessions()
    cur = d
    while True:
        if sessions is not None and len(sessions) > 0:
            ts = pd.Timestamp(cur.isoformat())
            pos = int(sessions.searchsorted(ts, side="right"))
            if pos < len(sessions) and ts >= sessions[0] - pd.Timedelta(days=10):
                cand = sessions[pos].date()
            else:
                cand = next_weekday(cur)
        else:
            cand = next_weekday(cur)
        if cand.year >= 1970 or not _is_pre1970_us_fixed_holiday(cand):
            return cand
        cur = cand


def _iso_to_epoch_day(iso_date: str) -> int:
    """Exact integer days since 1970-01-01 (overflow-free for any ISO year up to 9999!)."""
    d = dt.date.fromisoformat(iso_date[:10])
    return (d - _EPOCH_DATE).days


def _validate_strict_signed_i64_clock(
    col_s: pd.Series,
    col_name: str,
) -> np.ndarray:
    """Require strict signed integer NumPy dtype on clock Series — even when empty (4A-P0-1)."""
    arr_raw = col_s.to_numpy()
    if arr_raw.dtype.kind != "i":
        if arr_raw.dtype.kind == "u":
            raise SealViolationError(
                f"Mode A seal violated on {col_name}: unsigned integer dtype {arr_raw.dtype} "
                "is forbidden for nanosecond timestamps"
            )
        if arr_raw.dtype.kind == "b" or np.issubdtype(arr_raw.dtype, np.bool_):
            raise SealViolationError(
                f"Mode A seal violated on {col_name}: boolean dtype {arr_raw.dtype} is forbidden "
                "for nanosecond timestamps (4A-P0-1)"
            )
        raise SealViolationError(
            f"Mode A seal violated on {col_name}: non-signed-integer clock dtype {arr_raw.dtype} "
            "(object/float/datetime/boolean forbidden; 4A-P0-1)"
        )
    if bool(col_s.isna().any()):
        raise SealViolationError(
            f"Mode A seal violated on {col_name}: {int(col_s.isna().sum())} null/NaT clock(s)"
        )
    return arr_raw.astype(np.int64, copy=False)


def month_end_date(year: int, month: int) -> dt.date:
    last_day = calendar.monthrange(year, month)[1]
    return dt.date(year, month, last_day)


def add_months_first_day(year: int, month: int, delta_months: int) -> dt.date:
    total = year * 12 + (month - 1) + delta_months
    return dt.date(total // 12, (total % 12) + 1, 1)


def compute_shiller_cape_avail_date(obs_year: int, obs_month: int, lag_months: int = 4) -> dt.date:
    """Enforce HARD ``month_end(M) + 120d`` PIT availability lag on Shiller CAPE (§16.4).

    E.g., August 2023 (``month_end = 2023-08-31``) -> ``2023-12-29`` (exact 120 days after
    period end); September 2023 (``month_end = 2023-09-30``) -> ``2024-01-28`` (excluded
    from sealed Mode A ``< 2024-01-01``!).
    """
    if lag_months < 4:
        raise ValueError(f"Shiller CAPE PIT lag must be >= 4 months, got {lag_months}")
    obs_end = month_end_date(obs_year, obs_month)
    min_days = max(SHILLER_MIN_PIT_LAG_DAYS, 30 * int(lag_months))
    avail = obs_end + dt.timedelta(days=min_days)
    if (avail - obs_end).days < SHILLER_MIN_PIT_LAG_DAYS:
        raise RuntimeError(
            f"Shiller CAPE PIT lag violation: {(avail - obs_end).days} < {SHILLER_MIN_PIT_LAG_DAYS}"
        )
    return avail


def split_mode_a_mode_b(
    df: pd.DataFrame,
    *,
    seal_ts_ns: int = SEAL_TS_NS,
    avail_col: str = "avail_ts_ns",
    obs_col: str = "obs_ts_ns",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition DataFrame strictly into Mode A (``< seal_ts_ns``) and Mode B (``>= seal_ts_ns``).

    Mode A requires BOTH ``avail_ts_ns < seal_ts_ns`` AND ``obs_ts_ns < seal_ts_ns`` (zero
    post-2023 observation or availability leakage!). Validates signed integer clock dtypes
    on the FULL input BEFORE splitting so malformed Mode B clocks can never escape (4A-P0-1!).
    """
    for tcol in (avail_col, obs_col):
        if tcol in df.columns:
            _validate_strict_signed_i64_clock(df[tcol], tcol)
    if len(df) == 0:
        return df.copy(), df.copy()
    av = _validate_strict_signed_i64_clock(df[avail_col], avail_col)
    ob = _validate_strict_signed_i64_clock(df[obs_col], obs_col)
    is_a = (av < seal_ts_ns) & (ob < seal_ts_ns)
    df_a = df.loc[is_a].reset_index(drop=True)
    df_b = df.loc[~is_a].reset_index(drop=True)
    assert_mode_a_sealed(df_a, seal_ts_ns=seal_ts_ns, avail_col=avail_col, obs_col=obs_col)
    return df_a, df_b


def assert_mode_a_sealed(
    df: pd.DataFrame,
    *,
    seal_ts_ns: int = SEAL_TS_NS,
    avail_col: str = "avail_ts_ns",
    obs_col: str = "obs_ts_ns",
    seal_iso: str = SEAL_DATE_ISO,
) -> None:
    """Fail-closed Mode A seal check asserting valid pre-2024 timestamps & dates (4A-P0-1).

    Enforces:
    - Any explicitly supplied clock column MUST have strict signed integer dtype (even when
      ``df`` is empty — 7A-P2-2 & 4A-P0-1: rejects bool/uint/float/object/datetime!).
    - Required availability clock ``avail_col`` MUST be present on non-empty frames and carry
      zero nulls/NaTs and signed int64 values in ``[1850-01-01Z, seal_ts_ns)``.
    - Whenever ``obs_col`` is present (even without ``obs_date``), enforces
      ``avail_ts_ns >= obs_ts_ns`` (6A-P0-1).
    - When ``vintage_date`` is present: valid ISO ``YYYY-MM-DD``, ``obs_date <= vintage_date``
      (if ``obs_date`` present), AND ``avail_ts_ns >= vintage_date 00:00:00Z`` (overflow-free)!
    """
    # 7A-P2-2 & 4A-P0-1: Validate present clock column dtypes BEFORE empty-DataFrame return!
    clock_arrays: dict[str, np.ndarray] = {}
    for tcol in (avail_col, obs_col, "period_end_ts_ns", "decision_ts_ns"):
        if tcol in df.columns:
            clock_arrays[tcol] = _validate_strict_signed_i64_clock(df[tcol], tcol)
    if len(df) == 0:
        return
    min_valid_ns = iso_to_utc_ns("1850-01-01", 0, 0)
    if avail_col not in df.columns:
        raise SealViolationError(
            f"Mode A seal violated: required availability clock column {avail_col!r} is missing"
        )
    for tcol, arr_i64 in clock_arrays.items():
        max_v = int(arr_i64.max())
        min_v = int(arr_i64.min())
        if max_v >= seal_ts_ns:
            raise SealViolationError(f"Mode A seal violated on {tcol}: max={max_v} >= {seal_ts_ns}")
        if min_v < min_valid_ns:
            raise SealViolationError(
                f"Mode A seal violated on {tcol}: invalid sentinel/clock min={min_v} "
                f"< {min_valid_ns}"
            )
    av_arr = clock_arrays[avail_col]
    # 6A-P0-1: Enforce avail_ts_ns >= obs_ts_ns even when obs_date is absent!
    if obs_col in clock_arrays:
        bad_obs_ts = av_arr < clock_arrays[obs_col]
        if bool(bad_obs_ts.any()):
            raise SealViolationError(
                f"Mode A causality violation (6A-P0-1): {int(bad_obs_ts.sum())} rows have "
                f"{avail_col} < {obs_col}"
            )
    av_days = av_arr // _NS_PER_DAY
    if "vintage_date" in df.columns:
        if bool(df["vintage_date"].isna().any()):
            raise SealViolationError(
                "Mode A ALFRED vintage violation: null value(s) in vintage_date"
            )
        vd = df["vintage_date"].astype(str).str.slice(0, 10)
        vd_fmt = vd.str.match(r"^\d{4}-\d{2}-\d{2}$")
        if not bool(vd_fmt.all()):
            raise SealViolationError(
                "Mode A ALFRED vintage violation: invalid ISO date(s) in vintage_date"
            )
        if "obs_date" in df.columns:
            od = df["obs_date"].astype(str).str.slice(0, 10)
            bad_v = od.str.match(r"^\d{4}-\d{2}-\d{2}$") & (od > vd)
            if bool(bad_v.any()):
                raise SealViolationError(
                    f"Mode A ALFRED vintage violation: {int(bad_v.sum())} rows have "
                    "obs_date > vintage_date"
                )
        # P0-8: Overflow-free day floor (works for any ISO date up to year 9999!)
        vd_day_arr = np.array([_iso_to_epoch_day(d) for d in vd.tolist()], dtype=np.int64)
        bad_av = av_days < vd_day_arr
        if bool(bad_av.any()):
            raise SealViolationError(
                f"Mode A ALFRED vintage violation: {int(bad_av.sum())} rows have "
                f"{avail_col} < vintage_date"
            )
    # 6A-P0-1: Non-vintage market/macro observations CANNOT become available before obs_date!
    if "obs_date" in df.columns:
        od_s = df["obs_date"].dropna().astype(str).str.slice(0, 10)
        od_fmt = od_s.str.match(r"^\d{4}-\d{2}-\d{2}$")
        if bool(od_fmt.any()):
            od_valid = od_s[od_fmt]
            od_day_arr = np.array([_iso_to_epoch_day(d) for d in od_valid.tolist()], dtype=np.int64)
            av_day_sub = df.loc[od_valid.index, avail_col].to_numpy(dtype=np.int64) // _NS_PER_DAY
            bad_obs_av = av_day_sub < od_day_arr
            if bool(bad_obs_av.any()):
                raise SealViolationError(
                    f"Mode A causality violation (6A-P0-1): {int(bad_obs_av.sum())} rows have "
                    f"{avail_col} < obs_date 00:00Z"
                )
    date_check_cols = (
        "obs_date",
        "period_end_date",
        "avail_date",
        "vintage_date",
        "announcement_date",
        "date",
    )
    for dcol in date_check_cols:
        if dcol in df.columns:
            vals = df[dcol].dropna().astype(str).str.slice(0, 10)
            vals = vals[vals.str.match(r"^\d{4}-\d{2}-\d{2}$")]
            if len(vals) > 0 and str(vals.max()) >= seal_iso:
                raise SealViolationError(
                    f"Mode A seal violated on string date {dcol!r}: max={vals.max()} >= {seal_iso}"
                )


def _persist_split_parquets(
    df: pd.DataFrame,
    *,
    mode_a_root: Path | None,
    mode_b_root: Path | None,
    rel_path: str,
    group: str,
    series_id: str,
    url: str,
    notes: str = "",
    extra: dict[str, Any] | None = None,
    date_col: str = "obs_date",
) -> HarvestRecord:
    """Split ``df`` into Mode A & Mode B, persisting ONLY the enabled mode root(s)."""
    df_a, df_b = split_mode_a_mode_b(df)
    rec = HarvestRecord(
        group=group,
        series_id=series_id,
        status="ok",
        url=url,
        rows_mode_a=int(len(df_a)) if mode_a_root is not None else 0,
        rows_mode_b=int(len(df_b)) if mode_b_root is not None else 0,
        notes=notes,
        extra=dict(extra or {}),
    )
    if mode_a_root is not None and len(df_a) > 0:
        p_a = mode_a_root / rel_path
        sha_a, sz_a = write_parquet_atomic(df_a, p_a)
        rec.mode_a_path = str(p_a)
        rec.mode_a_sha256 = sha_a
        rec.mode_a_bytes = sz_a
        if date_col in df_a.columns:
            rec.mode_a_first_date = str(df_a[date_col].min())[:10]
            rec.mode_a_last_date = str(df_a[date_col].max())[:10]
    if mode_b_root is not None and len(df_b) > 0:
        p_b = mode_b_root / rel_path
        sha_b, sz_b = write_parquet_atomic(df_b, p_b)
        rec.mode_b_path = str(p_b)
        rec.mode_b_sha256 = sha_b
        rec.mode_b_bytes = sz_b
        if date_col in df_b.columns:
            rec.mode_b_first_date = str(df_b[date_col].min())[:10]
            rec.mode_b_last_date = str(df_b[date_col].max())[:10]
    return rec


# ---------------------------------------------------------------------------
# 1. World Bank Pink Sheet Gold Harvester (resolves skipped PGOLDUSDM!)
# ---------------------------------------------------------------------------


def parse_world_bank_pink_sheet_gold(
    xlsx_bytes: bytes,
    *,
    retrieved_at_ts_ns: int | None = None,
) -> pd.DataFrame:
    """Parse World Bank ``CMO-Historical-Data-Monthly.xlsx`` extracting ``Gold ($/troy oz)``.

    Per §16.4 & Astra Pass 1A P0-8: a single recompiled Pink Sheet workbook does not prove
    which historical edition existed on past dates, so it is explicitly tagged
    ``REVISED_HISTORICAL_PROXY`` with ``is_strict_pit_eligible = False`` (kept OUT of
    strict PIT certification composites!).
    """
    ret_ts = now_utc_ns() if retrieved_at_ts_ns is None else int(retrieved_at_ts_ns)
    ed_sha = sha256_bytes(xlsx_bytes)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), read_only=True, data_only=True)
    if "Monthly Prices" not in wb.sheetnames:
        raise ValueError(f"Missing 'Monthly Prices' sheet in World Bank workbook: {wb.sheetnames}")
    ws = wb["Monthly Prices"]

    gold_col: int | None = None
    unit_str = ""
    rows_parsed: list[dict[str, Any]] = []
    ym_re = re.compile(r"^(\d{4})M(\d{2})$")

    prev_row: tuple[Any, ...] | None = None
    for row in ws.iter_rows(values_only=True):
        if gold_col is None:
            for idx, cell in enumerate(row):
                if cell is not None and str(cell).strip().lower() == "gold":
                    gold_col = idx
                    break
            prev_row = row
            continue
        if prev_row is not None and not unit_str and gold_col < len(row):
            cand = str(row[gold_col] or "").strip()
            if "oz" in cand.lower() or "$" in cand:
                unit_str = cand
                prev_row = None
                continue
            prev_row = None

        if not row or row[0] is None:
            continue
        m = ym_re.match(str(row[0]).strip())
        if not m or gold_col >= len(row):
            continue
        raw_val = row[gold_col]
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(val) or val <= 0.0:
            continue
        yr, mo = int(m.group(1)), int(m.group(2))
        obs_d = dt.date(yr, mo, 1)
        period_end_d = month_end_date(yr, mo)
        # World Bank Pink Sheet publishes ~3rd business day of M+1 -> conservative +7 cal days
        av_d = period_end_d + dt.timedelta(days=7)
        rows_parsed.append(
            {
                "series_id": "WB_GOLD_USD_OZ",
                "replaces_skipped": "PGOLDUSDM",
                "obs_date": obs_d.isoformat(),
                "period_end_date": period_end_d.isoformat(),
                "avail_date": av_d.isoformat(),
                "obs_ts_ns": iso_to_utc_ns(obs_d.isoformat(), 0, 0),
                "period_end_ts_ns": iso_to_utc_ns(period_end_d.isoformat(), 23, 59),
                "avail_ts_ns": iso_to_utc_ns(av_d.isoformat(), 21, 0),
                "retrieved_at_ts_ns": ret_ts,
                "edition_sha256": ed_sha,
                "value": val,
                "unit": unit_str or "($/troy oz)",
                "vintage_provenance": "REVISED_HISTORICAL_PROXY",
                "is_strict_pit_eligible": False,
            }
        )

    wb.close()
    if gold_col is None or not rows_parsed:
        raise ValueError("Failed to locate or parse Gold column from World Bank Pink Sheet")
    return pd.DataFrame(rows_parsed).sort_values("obs_date").reset_index(drop=True)


def harvest_world_bank_gold(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> HarvestRecord:
    """Discover and download live World Bank Pink Sheet gold monthly prices."""
    rl = rate_limiter or HostRateLimiter(0.25)

    def _fetch(u: str, expect_html: bool = False) -> tuple[int, bytes, str]:
        _validate_public_https_url(u, allowed_hosts=_WORLD_BANK_ALLOWED_HOSTS)
        if fetch_fn is not None:
            return fetch_fn(u)
        return curl_fetch_ipv4(
            u,
            rate_limiter=rl,
            expect_html=expect_html,
            allowed_hosts=_WORLD_BANK_ALLOWED_HOSTS,
        )

    xlsx_url = WB_CMO_FALLBACK_XLSX_URL
    code_p, html_bytes, _ = _fetch(WB_CMO_PAGE_URL, expect_html=True)
    if code_p == 200 and html_bytes:
        html_txt = html_bytes.decode("utf-8", "replace")
        found = re.findall(r"https://[^\"'<> ]*CMO-Historical-Data-Monthly\.xlsx", html_txt)
        for cand in found:
            try:
                _validate_public_https_url(cand, allowed_hosts=_WORLD_BANK_ALLOWED_HOSTS)
                xlsx_url = cand
                break
            except ValueError:
                continue

    code, body, err = _fetch(xlsx_url, expect_html=False)
    if code != 200 or not body:
        status = "blocked_by_challenge" if err == "blocked_by_challenge" else "unavailable"
        return HarvestRecord(
            group="world_bank",
            series_id="WB_GOLD_USD_OZ",
            status=status,
            url=xlsx_url,
            notes=f"World Bank Pink Sheet fetch failed (http={code}, err={err})",
        )

    try:
        df = parse_world_bank_pink_sheet_gold(body)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        EOFError,
        zipfile.BadZipFile,
        InvalidFileException,
        ET.ParseError,
        UnicodeDecodeError,
        OverflowError,
        zlib.error,
    ) as exc:
        return HarvestRecord(
            group="world_bank",
            series_id="WB_GOLD_USD_OZ",
            status="error",
            url=xlsx_url,
            notes=f"parse error: {exc}",
        )

    return _persist_split_parquets(
        df,
        mode_a_root=mode_a_root,
        mode_b_root=mode_b_root,
        rel_path="macro_wb/wb_gold_monthly.parquet",
        group="world_bank",
        series_id="WB_GOLD_USD_OZ",
        url=xlsx_url,
        notes="Resolves discontinued FRED PGOLDUSDM via World Bank Pink Sheet Gold ($/troy oz)",
        extra={"raw_xlsx_sha256": sha256_bytes(body), "raw_xlsx_bytes": len(body)},
    )


# ---------------------------------------------------------------------------
# 2. FRED & ALFRED Public CSV Harvesters
# ---------------------------------------------------------------------------


def parse_fred_csv(
    csv_bytes: bytes,
    series_id: str,
    *,
    vintage_date: str | None = None,
    retrieved_at_ts_ns: int | None = None,
) -> pd.DataFrame:
    """Parse FRED/ALFRED public CSV into unified PIT schema with ``obs_ts_ns`` & ``avail_ts_ns``.

    Per §16.4 & Astra Pass 1A P1-9:
    - ALFRED ``vintage_date`` CSVs carry DATE-ONLY vintage metadata (no intraday timestamp!),
      so ``avail_date`` is conservatively shifted to ``next_weekday(vintage_date)`` at
      ``09:30 America/New_York`` (``DATE_ONLY_SHIFTED_T_PLUS_1``) — NEVER hardcoded ``14:00 UTC``!
    - Non-vintage monthly revisable FRED CSVs are tagged ``REVISED_HISTORICAL_PROXY`` with
      ``is_strict_pit_eligible = False`` (strict PIT macro must come from ALFRED vintages!).
    """
    ret_ts = now_utc_ns() if retrieved_at_ts_ns is None else int(retrieved_at_ts_ns)
    text = csv_bytes.decode("utf-8", "replace").strip()
    if not text or "\n" not in text:
        return pd.DataFrame()
    df_raw = pd.read_csv(io.StringIO(text))
    if df_raw.shape[1] < 2:
        return pd.DataFrame()
    d_col = df_raw.columns[0]
    v_col = df_raw.columns[1]
    obs_s = df_raw[d_col].astype(str).str.strip().str.slice(0, 10)
    vals = pd.to_numeric(df_raw[v_col], errors="coerce")
    ok = obs_s.str.match(r"^\d{4}-\d{2}-\d{2}$") & vals.notna() & np.isfinite(vals)
    obs_s = obs_s[ok].to_list()
    vals_arr = vals[ok].to_numpy(dtype=np.float64)
    if not obs_s:
        return pd.DataFrame()

    is_daily = series_id in DAILY_MARKET_FRED_SERIES
    agency_clock = ALFRED_AGENCY_RELEASE_CLOCKS_ET.get(series_id, "UNSPECIFIED_SHIFTED_T_PLUS_1")
    rows: list[dict[str, Any]] = []
    if vintage_date is not None:
        vd_iso = vintage_date[:10]
        vd_obj = dt.date.fromisoformat(vd_iso)
        # 7A-P0-1: Date-only ALFRED vintage_date -> conservative T+1 XNYS trading session open!
        av_d = next_us_trading_session(vd_obj)
        av_ts = us_session_open_utc_ns(av_d)
        for od, v in zip(obs_s, vals_arr, strict=True):
            # 4A-P0-1: Reject impossible future observations (obs_date > vintage_date)!
            if od > vd_iso:
                continue
            rows.append(
                {
                    "series_id": series_id,
                    "vintage_date": vd_iso,
                    "obs_date": od,
                    "avail_date": av_d.isoformat(),
                    "obs_ts_ns": iso_to_utc_ns(od, 0, 0),
                    "avail_ts_ns": av_ts,
                    "retrieved_at_ts_ns": ret_ts,
                    "value": float(v),
                    "timestamp_precision": "DATE_ONLY_SHIFTED_T_PLUS_1",
                    "agency_release_clock_et": agency_clock,
                    "vintage_provenance": "TRUE_PIT_ALFRED_VINTAGE_DATE_ONLY_T_PLUS_1",
                    "is_strict_pit_eligible": True,
                }
            )
    else:
        for od, v in zip(obs_s, vals_arr, strict=True):
            d_obj = dt.date.fromisoformat(od)
            if is_daily:
                av_d = next_us_trading_session(d_obj)
                av_ts = us_session_open_utc_ns(av_d)
                prov = "TRUE_PIT_MARKET_PRICE"
                prec = "DATE_ONLY_SHIFTED_T_PLUS_1"
                strict_ok = True
            else:
                # Non-vintage monthly FRED CSV reflects latest revisions -> revised proxy only!
                av_d = next_us_trading_session(
                    month_end_date(d_obj.year, d_obj.month) + dt.timedelta(days=30)
                )
                av_ts = us_session_open_utc_ns(av_d)
                prov = "REVISED_HISTORICAL_PROXY"
                prec = "DATE_ONLY_SHIFTED_T_PLUS_1"
                strict_ok = False
            rows.append(
                {
                    "series_id": series_id,
                    "obs_date": od,
                    "avail_date": av_d.isoformat(),
                    "obs_ts_ns": iso_to_utc_ns(od, 0, 0),
                    "avail_ts_ns": av_ts,
                    "retrieved_at_ts_ns": ret_ts,
                    "value": float(v),
                    "timestamp_precision": prec,
                    "agency_release_clock_et": (
                        agency_clock if not is_daily else "MARKET_CLOSE_T_PLUS_1"
                    ),
                    "vintage_provenance": prov,
                    "is_strict_pit_eligible": strict_ok,
                }
            )
    return pd.DataFrame(rows)


def harvest_fred_series_suite(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    series_ids: Sequence[str] = (*REQUIRED_FRED_SERIES, *COMPLEMENTARY_FRED_SERIES),
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 4,
) -> list[HarvestRecord]:
    """Harvest FRED public CSV series concurrently with strict Mode A/B separation."""
    rl = rate_limiter or HostRateLimiter(0.15)

    def _one(sid: str) -> HarvestRecord:
        sid_safe = _validate_safe_token(sid, "FRED series_id")
        sid_q = urllib.parse.quote(sid_safe, safe="")
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid_q}"
        code, body, err = (
            fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)
        )
        if code != 200 or not body:
            status = "blocked_by_challenge" if err == "blocked_by_challenge" else "unavailable"
            return HarvestRecord(
                group="fred",
                series_id=sid_safe,
                status=status,
                url=url,
                notes=f"FRED fetch failed (http={code}, err={err})",
            )
        df = parse_fred_csv(body, sid_safe)
        if len(df) == 0:
            return HarvestRecord(
                group="fred",
                series_id=sid_safe,
                status="error",
                url=url,
                notes="parsed 0 valid rows",
            )
        notes = ""
        if sid_safe in ("BAMLH0A0HYM2", "BAMLC0A0CM"):
            notes = (
                "ICE BofA FRED public window exposes rolling ~3-year history "
                "(honestly documented; full 1986+ credit spread covered by DBAA-DAAA)"
            )
        return _persist_split_parquets(
            df,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path=f"macro_fred/{sid_safe}.parquet",
            group="fred",
            series_id=sid_safe,
            url=url,
            notes=notes,
            extra={"raw_csv_sha256": sha256_bytes(body)},
        )

    out: list[HarvestRecord] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
        futs = {ex.submit(_one, sid): sid for sid in series_ids}
        for fut in as_completed(futs):
            out.append(fut.result())
    out.sort(key=lambda r: r.series_id)
    return out


def build_alfred_vintage_schedule(
    series_id: str,
    *,
    today: dt.date | None = None,
) -> list[str]:
    """Build polite, inception-aware ALFRED vintage dates (zero blind pre-inception 404s!).

    Uses quarterly day-20 historical snapshots (Mar/Jun/Sep/Dec 20) from inception through 2019
    plus monthly post-release vintages (day 20, after BLS/BEA/Census 08:30 ET prints!) for
    2020 -> today.
    """
    ref_today = today or dt.date.today()
    inception_iso = ALFRED_SERIES_INCEPTION.get(series_id, "2000-01-31")
    inc_d = dt.date.fromisoformat(inception_iso)

    vdates: list[dt.date] = [inc_d]
    # Quarterly historical snapshots (Mar/Jun/Sep/Dec 20) from inception through 2019
    for yr in range(inc_d.year, 2020):
        for mo in (3, 6, 9, 12):
            cand = dt.date(yr, mo, 20)
            if cand > inc_d and cand <= ref_today:
                vdates.append(cand)
    # Monthly post-release day-20 snapshots from 2020 through ref_today (after 08:30 ET prints)
    for yr in range(2020, ref_today.year + 1):
        for mo in range(1, 13):
            cand = dt.date(yr, mo, 20)
            if cand > inc_d and cand <= ref_today:
                vdates.append(cand)
    return sorted({d.isoformat() for d in vdates})


def harvest_alfred_pit_vintages(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    series_ids: Sequence[str] = ("PCEPILFE", "RSXFS", "CPIAUCSL", "UNRATE", "PAYEMS", "INDPRO"),
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    max_workers: int = 4,
    today: dt.date | None = None,
) -> list[HarvestRecord]:
    """Harvest real ALFRED PIT vintages starting strictly at each series' verified inception.

    Transparently discloses the exact scheduled vintage cadence, missed vintage dates,
    date-only ``T+1`` open shift (``DATE_ONLY_SHIFTED_T_PLUS_1``), and which of the 18
    §16.4 revisable macro series are covered in this keyless public CSV run vs pending API
    release-date ledger expansion.
    """
    rl = rate_limiter or HostRateLimiter(0.12)
    records: list[HarvestRecord] = []
    # When running Mode A certification only, clamp schedule ceiling to 2023-12-29!
    eff_today = today
    if mode_b_root is None and (eff_today is None or eff_today >= dt.date(2024, 1, 1)):
        eff_today = dt.date(2023, 12, 29)
    unharvested_spec18 = [s for s in ALFRED_SPEC_18_SERIES if s not in set(series_ids)]

    for sid in series_ids:
        sid = _validate_safe_token(sid, "ALFRED series_id")
        vdates = build_alfred_vintage_schedule(sid, today=eff_today)
        frames: list[pd.DataFrame] = []
        n_ok = 0
        missed_dates: list[str] = []

        def _fetch_v(vd: str, _sid: str = sid) -> tuple[str, pd.DataFrame | None]:
            sid_q = urllib.parse.quote(_sid, safe="")
            vd_q = urllib.parse.quote(_validate_safe_token(vd, "vintage_date"), safe="")
            url = (
                f"https://alfred.stlouisfed.org/graph/alfredgraph.csv"
                f"?id={sid_q}&vintage_date={vd_q}"
            )
            code, body, _err = (
                fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)
            )
            if code != 200 or not body:
                return vd, None
            df_v = parse_fred_csv(body, _sid, vintage_date=vd)
            if len(df_v) == 0:
                return vd, None
            # Keep last 36 observations per vintage (compact disk while preserving YoY + revisions)
            df_v = df_v.sort_values("obs_date").tail(36).reset_index(drop=True)
            return vd, df_v

        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as ex:
            futs = [ex.submit(_fetch_v, vd) for vd in vdates]
            for fut in as_completed(futs):
                vd_res, df_v = fut.result()
                if df_v is not None and len(df_v) > 0:
                    frames.append(df_v)
                    n_ok += 1
                else:
                    missed_dates.append(vd_res)

        missed_dates.sort()
        n_fail = len(missed_dates)
        base_url = f"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}&vintage_date=..."
        if not frames:
            records.append(
                HarvestRecord(
                    group="alfred_pit",
                    series_id=sid,
                    status="unavailable",
                    url=base_url,
                    notes=f"0/{len(vdates)} vintages fetched",
                    extra={
                        "missed_vintage_dates": missed_dates,
                        "unharvested_spec_18_series": unharvested_spec18,
                    },
                )
            )
            continue

        full_df = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["vintage_date", "obs_date"])
            .reset_index(drop=True)
        )
        cadence_label = "sampled_quarterly_to_2019_monthly_day20_2020_plus"
        full_df["api_release_ledger_used"] = False
        full_df["vintage_cadence"] = cadence_label
        rec = _persist_split_parquets(
            full_df,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path=f"macro_alfred_pit/{sid}_vintages.parquet",
            group="alfred_pit",
            series_id=sid,
            url=base_url,
            notes=(
                f"Inception-aware ALFRED CSV snapshots without API release ledger "
                f"(DATE_ONLY_SHIFTED_T_PLUS_1): {n_ok}/{len(vdates)} succeeded "
                f"({n_fail} missed); cadence={cadence_label}"
            ),
            extra={
                "vintages_requested": len(vdates),
                "vintages_succeeded": n_ok,
                "vintages_failed": n_fail,
                "missed_vintage_dates": missed_dates,
                "inception_date": ALFRED_SERIES_INCEPTION.get(sid),
                "agency_release_clock_et": ALFRED_AGENCY_RELEASE_CLOCKS_ET.get(
                    sid, "UNSPECIFIED_SHIFTED_T_PLUS_1"
                ),
                "timestamp_precision": "DATE_ONLY_SHIFTED_T_PLUS_1",
                "vintage_cadence": cadence_label,
                "api_release_ledger_used": False,
                "spec_18_series_count": len(ALFRED_SPEC_18_SERIES),
                "unharvested_spec_18_series": unharvested_spec18,
            },
            date_col="vintage_date",
        )
        if n_fail > 0:
            rec.status = "partial"
        records.append(rec)
    return records


# ---------------------------------------------------------------------------
# 3. CBOE Vol Surface Public CSVs
# ---------------------------------------------------------------------------


def parse_cboe_csv(csv_bytes: bytes, symbol: str) -> pd.DataFrame:
    """Parse CBOE ``{SYM}_History.csv`` (handles both OHLC and single-value ``VVIX``/``SKEW``)."""
    text = csv_bytes.decode("utf-8", "replace").strip()
    if not text or "\n" not in text:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "DATE" not in df.columns:
        return pd.DataFrame()

    parsed_dates = pd.to_datetime(df["DATE"], errors="coerce")
    valid_d = parsed_dates.notna()
    df = df.loc[valid_d].copy()
    parsed_dates = parsed_dates.loc[valid_d]

    sym_u = symbol.strip().upper()
    if "CLOSE" in df.columns:
        val_s = pd.to_numeric(df["CLOSE"], errors="coerce")
        # 5A-P1-7: Close-only CBOE CSVs (DATE,CLOSE) lack OPEN/HIGH/LOW — fall back cleanly
        # to val_s instead of calling pd.to_numeric(None) -> scalar float -> .loc crash!
        o_s = pd.to_numeric(df["OPEN"], errors="coerce") if "OPEN" in df.columns else val_s
        h_s = pd.to_numeric(df["HIGH"], errors="coerce") if "HIGH" in df.columns else val_s
        l_s = pd.to_numeric(df["LOW"], errors="coerce") if "LOW" in df.columns else val_s
    elif sym_u in df.columns:
        val_s = pd.to_numeric(df[sym_u], errors="coerce")
        o_s = h_s = l_s = val_s
    else:
        other = [c for c in df.columns if c != "DATE"]
        if not other:
            return pd.DataFrame()
        val_s = pd.to_numeric(df[other[-1]], errors="coerce")
        o_s = h_s = l_s = val_s

    ok = val_s.notna() & np.isfinite(val_s) & (val_s > 0.0)
    dates_iso = parsed_dates.loc[ok].dt.strftime("%Y-%m-%d").to_list()
    if not dates_iso:
        return pd.DataFrame()

    # Pass #5 / Pass 1A P0-8: VIX1D live launch was 2023-04-24; prior rows are CBOE back-calculated
    # and MUST carry canonical EraTag.ERA_ABSENT (-1) + LabelAbsentReason.ERA_ABSENT (6)!
    is_backcalc = [bool(sym_u == "VIX1D" and d < VIX1D_LIVE_INCEPTION_ISO) for d in dates_iso]
    ret_ts = now_utc_ns()

    out = pd.DataFrame(
        {
            "series_id": sym_u,
            "obs_date": dates_iso,
            "avail_date": dates_iso,
            "obs_ts_ns": [iso_to_utc_ns(d, 0, 0) for d in dates_iso],
            "avail_ts_ns": [iso_to_utc_ns(d, 21, 0) for d in dates_iso],
            "retrieved_at_ts_ns": ret_ts,
            "open": o_s.loc[ok].to_numpy(dtype=np.float64),
            "high": h_s.loc[ok].to_numpy(dtype=np.float64),
            "low": l_s.loc[ok].to_numpy(dtype=np.float64),
            "close": val_s.loc[ok].to_numpy(dtype=np.float64),
            "value": val_s.loc[ok].to_numpy(dtype=np.float64),
            "is_backcalculated": is_backcalc,
            "is_strict_pit_eligible": [not bc for bc in is_backcalc],
            "presence_i8": np.array([-1 if bc else 1 for bc in is_backcalc], dtype=np.int8),
            "absent_reason_u8": np.array([6 if bc else 0 for bc in is_backcalc], dtype=np.uint8),
            "live_inception_date": VIX1D_LIVE_INCEPTION_ISO if sym_u == "VIX1D" else dates_iso[0],
            "vintage_provenance": [
                "REVISED_OR_BACKCALCULATED_PROXY" if bc else "TRUE_PIT_MARKET_PRICE"
                for bc in is_backcalc
            ],
        }
    )
    return (
        out.drop_duplicates(subset=["obs_date"], keep="last")
        .sort_values("obs_date")
        .reset_index(drop=True)
    )


def harvest_cboe_vol_surface(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    symbols: Sequence[str] = CBOE_VOL_SERIES,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> list[HarvestRecord]:
    """Harvest all 6 CBOE public volatility surface CSVs into Mode A and Mode B."""
    rl = rate_limiter or HostRateLimiter(0.15)
    out: list[HarvestRecord] = []
    for sym in symbols:
        sym_u = _validate_safe_token(sym, "CBOE symbol").upper()
        sym_q = urllib.parse.quote(sym_u, safe="")
        url = f"https://cdn.cboe.com/api/global/us_indices/daily_prices/{sym_q}_History.csv"
        code, body, err = (
            fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)
        )
        if code != 200 or not body:
            status = "blocked_by_challenge" if err == "blocked_by_challenge" else "unavailable"
            out.append(
                HarvestRecord(
                    group="cboe",
                    series_id=sym_u,
                    status=status,
                    url=url,
                    notes=f"CBOE fetch failed (http={code}, err={err})",
                )
            )
            continue
        df = parse_cboe_csv(body, sym_u)
        if len(df) == 0:
            out.append(
                HarvestRecord(
                    group="cboe",
                    series_id=sym_u,
                    status="error",
                    url=url,
                    notes="parsed 0 valid rows",
                )
            )
            continue
        out.append(
            _persist_split_parquets(
                df,
                mode_a_root=mode_a_root,
                mode_b_root=mode_b_root,
                rel_path=f"macro_cboe/{sym_u}.parquet",
                group="cboe",
                series_id=sym_u,
                url=url,
                extra={"raw_csv_sha256": sha256_bytes(body)},
            )
        )
    return out


# ---------------------------------------------------------------------------
# 4. Robert Shiller Yale ie_data.xls Harvester (HARD +4M >= 120d PIT lag!)
# ---------------------------------------------------------------------------


def _parse_shiller_date_float(val: Any) -> tuple[int, int] | None:
    """Parse Shiller float date ``YYYY.MM`` carefully (e.g. ``1871.1`` == October, NOT Jan!)."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 1850.0 or f > 2100.0:
        return None
    yr = int(math.floor(f + 1e-9))
    mo = int(round((f - yr) * 100.0))
    if not (1 <= mo <= 12):
        return None
    return yr, mo


def _to_float_or_nan(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def parse_shiller_ie_xls(xls_bytes: bytes, *, cape_pit_lag_months: int = 4) -> pd.DataFrame:
    """Parse Shiller ``ie_data.xls`` enforcing HARD ``+4M (>= 120d)`` PIT lag on CAPE & earnings."""
    if cape_pit_lag_months < 4:
        raise ValueError(
            f"Mandatory Shiller CAPE PIT lag must be >= 4 months, got {cape_pit_lag_months}"
        )

    book = xlrd.open_workbook(file_contents=xls_bytes)
    if "Data" not in book.sheet_names():
        raise ValueError(f"Missing 'Data' sheet in Shiller workbook: {book.sheet_names()}")
    sh = book.sheet_by_name("Data")

    # Locate header row containing "Date" and "CAPE"
    header_row = None
    cape_col = 12
    for r in range(min(20, sh.nrows)):
        vals = [str(x).strip() for x in sh.row_values(r)]
        if vals and vals[0] == "Date":
            header_row = r
            for c_idx, txt in enumerate(vals):
                if txt.upper() == "CAPE":
                    cape_col = c_idx
                    break
            break
    if header_row is None:
        raise ValueError("Could not locate 'Date' header row in Shiller ie_data.xls")

    rows: list[dict[str, Any]] = []
    for r in range(header_row + 1, sh.nrows):
        rv = sh.row_values(r)
        if not rv:
            continue
        ym = _parse_shiller_date_float(rv[0])
        if ym is None:
            continue
        yr, mo = ym
        obs_d = dt.date(yr, mo, 1)
        period_end_d = month_end_date(yr, mo)
        avail_cape_d = compute_shiller_cape_avail_date(yr, mo, lag_months=cape_pit_lag_months)
        avail_mkt_d = add_months_first_day(yr, mo, 1)
        avail_cpi_d = period_end_d + dt.timedelta(days=21)

        lag_days = (avail_cape_d - period_end_d).days
        if lag_days < SHILLER_MIN_PIT_LAG_DAYS:
            raise RuntimeError(
                f"Shiller PIT lag violation: {lag_days} < {SHILLER_MIN_PIT_LAG_DAYS}"
            )
        # Exact elapsed-nanosecond PIT lag >= 120 * 86400s (P0-7: never 119d 00h 01m!)
        period_end_ts_ns = iso_to_utc_ns(period_end_d.isoformat(), 23, 59)
        avail_ts_ns = period_end_ts_ns + int(lag_days) * 86_400 * 1_000_000_000
        min_lag_ns = SHILLER_MIN_PIT_LAG_DAYS * 86_400 * 1_000_000_000
        if avail_ts_ns - period_end_ts_ns < min_lag_ns:
            raise RuntimeError(
                f"Shiller PIT nanosecond lag violation: "
                f"{avail_ts_ns - period_end_ts_ns} < {min_lag_ns}"
            )

        rows.append(
            {
                "series_id": "SHILLER_IE_DATA",
                "obs_month": f"{yr:04d}-{mo:02d}",
                "obs_date": obs_d.isoformat(),
                "period_end_date": period_end_d.isoformat(),
                "avail_date": avail_cape_d.isoformat(),
                "obs_ts_ns": iso_to_utc_ns(obs_d.isoformat(), 0, 0),
                "period_end_ts_ns": period_end_ts_ns,
                # Table-level avail_ts_ns is the HARD conservative month_end(M)+120d CAPE clock
                "avail_ts_ns": avail_ts_ns,
                "avail_market_ts_ns": iso_to_utc_ns(avail_mkt_d.isoformat(), 0, 0),
                "avail_cpi_ts_ns": iso_to_utc_ns(avail_cpi_d.isoformat(), 0, 0),
                "retrieved_at_ts_ns": now_utc_ns(),
                "edition_sha256": sha256_bytes(xls_bytes),
                "pit_lag_days": int(lag_days),
                "sp_price": _to_float_or_nan(rv[1] if len(rv) > 1 else None),
                "dividend": _to_float_or_nan(rv[2] if len(rv) > 2 else None),
                "earnings": _to_float_or_nan(rv[3] if len(rv) > 3 else None),
                "cpi": _to_float_or_nan(rv[4] if len(rv) > 4 else None),
                "gs10": _to_float_or_nan(rv[6] if len(rv) > 6 else None),
                "cape": _to_float_or_nan(rv[cape_col] if len(rv) > cape_col else None),
                "vintage_provenance": "REVISED_HISTORICAL_PROXY",
                "is_strict_pit_eligible": False,
            }
        )

    if not rows:
        raise ValueError("Parsed 0 rows from Shiller ie_data.xls")
    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["obs_date"], keep="last")
        .sort_values("obs_date")
        .reset_index(drop=True)
    )


def harvest_shiller_ie_data(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> HarvestRecord:
    """Download Shiller ``ie_data.xls`` (primary + Yale fallback) with HARD ``+4M >= 120d`` lag."""
    rl = rate_limiter or HostRateLimiter(0.25)
    used_url = SHILLER_PRIMARY_URL
    body = b""
    last_code = 0
    last_err = ""

    for url in (SHILLER_PRIMARY_URL, SHILLER_YALE_FALLBACK_URL):
        code, raw, err = (
            fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)
        )
        if code == 200 and raw:
            used_url = url
            body = raw
            break
        last_code, last_err = code, err

    if not body:
        status = "blocked_by_challenge" if last_err == "blocked_by_challenge" else "unavailable"
        return HarvestRecord(
            group="shiller",
            series_id="SHILLER_IE_DATA",
            status=status,
            url=used_url,
            notes=f"Shiller ie_data.xls fetch failed (http={last_code}, err={last_err})",
        )

    try:
        df = parse_shiller_ie_xls(body, cape_pit_lag_months=4)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        EOFError,
        xlrd.biffh.XLRDError,
        zipfile.BadZipFile,
        struct.error,
        UnicodeDecodeError,
        OverflowError,
        zlib.error,
    ) as exc:
        return HarvestRecord(
            group="shiller",
            series_id="SHILLER_IE_DATA",
            status="error",
            url=used_url,
            notes=f"parse error: {exc}",
        )

    return _persist_split_parquets(
        df,
        mode_a_root=mode_a_root,
        mode_b_root=mode_b_root,
        rel_path="macro_shiller/shiller_ie_data_pit4m.parquet",
        group="shiller",
        series_id="SHILLER_IE_DATA",
        url=used_url,
        notes="HARD enforced +4M (>= 120d) PIT availability lag on CAPE, D, E",
        extra={
            "min_pit_lag_days": int(df["pit_lag_days"].min()),
            "raw_xls_sha256": sha256_bytes(body),
        },
    )


# ---------------------------------------------------------------------------
# 5. Binance Vision Public Sample (.CHECKSUM Verified!) & FINRA Reg SHO Sample
# ---------------------------------------------------------------------------


def parse_binance_checksum(checksum_bytes: bytes) -> str:
    """Parse 64-hex SHA-256 digest from a Binance Vision ``.zip.CHECKSUM`` file."""
    txt = checksum_bytes.decode("utf-8", "replace").strip()
    parts = txt.split()
    if not parts or not re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
        raise ValueError(f"Malformed Binance .CHECKSUM payload: {txt[:80]!r}")
    return parts[0].lower()


def verify_binance_zip_checksum(zip_bytes: bytes, checksum_bytes: bytes, label: str = "") -> str:
    """Fail-closed SHA-256 verification of Binance Vision ZIP against its ``.CHECKSUM``."""
    expected = parse_binance_checksum(checksum_bytes)
    actual = sha256_bytes(zip_bytes)
    if actual != expected:
        raise ChecksumMismatchError(
            f"Binance Vision checksum mismatch for {label}: expected {expected}, got {actual}"
        )
    return actual


def _parse_binance_spot_1d_zip(zip_bytes: bytes, symbol: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name).decode("utf-8", "replace")
    cols = [
        "open_time_ms",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "close_time_ms",
        "quote_volume",
        "n_trades",
        "taker_buy_base",
        "taker_buy_quote",
        "ignore",
    ]
    df = pd.read_csv(io.StringIO(raw), header=None, names=cols)
    # 5A-P1-4: Filter open_time_ms, close_time_ms, AND OHLCV with ONE joint row validity mask
    # so missing clocks NEVER misalign row identities or raise mismatched-length errors!
    ot_s = pd.to_numeric(df["open_time_ms"], errors="coerce")
    ct_s = pd.to_numeric(df["close_time_ms"], errors="coerce")
    o_s = pd.to_numeric(df["open"], errors="coerce")
    h_s = pd.to_numeric(df["high"], errors="coerce")
    l_s = pd.to_numeric(df["low"], errors="coerce")
    c_s = pd.to_numeric(df["close"], errors="coerce")
    v_s = pd.to_numeric(df["volume"], errors="coerce")
    qv_s = pd.to_numeric(df["quote_volume"], errors="coerce")
    nt_s = pd.to_numeric(df["n_trades"], errors="coerce")

    base_valid = (
        ot_s.notna()
        & ct_s.notna()
        & np.isfinite(ot_s)
        & np.isfinite(ct_s)
        & o_s.notna()
        & h_s.notna()
        & l_s.notna()
        & c_s.notna()
        & v_s.notna()
        & qv_s.notna()
        & nt_s.notna()
        & np.isfinite(o_s)
        & np.isfinite(h_s)
        & np.isfinite(l_s)
        & np.isfinite(c_s)
        & np.isfinite(v_s)
        & np.isfinite(qv_s)
        & np.isfinite(nt_s)
    )
    if not bool(base_valid.any()):
        return pd.DataFrame()
    # 6A-P0-1: Normalize Binance ms vs us units to nanoseconds FIRST and check raw_close >= raw_open
    # BEFORE adding the +1 tick exclusivity offset so reversed endpoints (close == open - 1ms) fail!
    ot_arr_all = ot_s.loc[base_valid].to_numpy(dtype=np.int64)
    ct_arr_all = ct_s.loc[base_valid].to_numpy(dtype=np.int64)
    ot_ns_all = np.where(ot_arr_all > 10**14, ot_arr_all * 1_000, ot_arr_all * 1_000_000)
    raw_ct_ns_all = np.where(ct_arr_all > 10**14, ct_arr_all * 1_000, ct_arr_all * 1_000_000)
    order_ok = raw_ct_ns_all >= ot_ns_all
    if not bool(np.any(order_ok)):
        return pd.DataFrame()
    ct_ns_all = np.where(
        ct_arr_all > 10**14, (ct_arr_all + 1) * 1_000, (ct_arr_all + 1) * 1_000_000
    )
    valid_idx = base_valid[base_valid].index[order_ok]
    ot_ns = ot_ns_all[order_ok]
    ct_ns = ct_ns_all[order_ok]

    obs_dates = [dt.datetime.fromtimestamp(ts / 1e9, tz=dt.UTC).date().isoformat() for ts in ot_ns]
    av_dates = [dt.datetime.fromtimestamp(ts / 1e9, tz=dt.UTC).date().isoformat() for ts in ct_ns]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "obs_date": obs_dates,
            "avail_date": av_dates,
            "obs_ts_ns": ot_ns.astype(np.int64),
            "avail_ts_ns": ct_ns.astype(np.int64),
            "open": o_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "high": h_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "low": l_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "close": c_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "volume": v_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "quote_volume": qv_s.loc[valid_idx].to_numpy(dtype=np.float64),
            "n_trades": nt_s.loc[valid_idx].to_numpy(dtype=np.int64),
            "vintage_provenance": "TRUE_PIT_EXCHANGE_ARCHIVE_CHECKSUM_VERIFIED",
        }
    )


def _parse_binance_funding_zip(zip_bytes: bytes, symbol: str) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        raw = zf.read(csv_name).decode("utf-8", "replace")
    df = pd.read_csv(io.StringIO(raw))
    df.columns = [str(c).strip().lower() for c in df.columns]
    ct_col = "calc_time" if "calc_time" in df.columns else df.columns[0]
    fr_col = "last_funding_rate" if "last_funding_rate" in df.columns else df.columns[-1]
    ct_s = pd.to_numeric(df[ct_col], errors="coerce")
    fr_s = pd.to_numeric(df[fr_col], errors="coerce")
    valid = ct_s.notna() & np.isfinite(ct_s) & fr_s.notna() & np.isfinite(fr_s)
    if not bool(valid.any()):
        return pd.DataFrame()
    ct_ms = ct_s.loc[valid].to_numpy(dtype=np.int64)
    fr = fr_s.loc[valid].to_numpy(dtype=np.float64)
    ts_ns = (ct_ms * 1_000_000).astype(np.int64)
    dates_iso = [dt.datetime.fromtimestamp(ts / 1e9, tz=dt.UTC).date().isoformat() for ts in ts_ns]
    return pd.DataFrame(
        {
            "symbol": symbol,
            "obs_date": dates_iso,
            "avail_date": dates_iso,
            "obs_ts_ns": ts_ns,
            "avail_ts_ns": ts_ns,
            "funding_rate": fr,
            "vintage_provenance": "TRUE_PIT_EXCHANGE_ARCHIVE_CHECKSUM_VERIFIED",
        }
    )


def harvest_binance_vision_sample(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    symbols: Sequence[str] = ("BTCUSDT", "ETHUSDT", "SOLUSDT"),
    months: Sequence[str] | None = None,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> list[HarvestRecord]:
    """Harvest small verified Binance Vision spot 1d + UM funding sample (NOT bulk multi-GB!)."""
    rl = rate_limiter or HostRateLimiter(0.15)
    if months is None:
        months = (
            ("2023-11", "2023-12")
            if mode_b_root is None
            else ("2023-11", "2023-12", "2024-01", "2024-02")
        )

    def _get(url: str) -> tuple[int, bytes, str]:
        return fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)

    spot_frames: list[pd.DataFrame] = []
    spot_verified = 0
    spot_failed = 0
    fund_frames: list[pd.DataFrame] = []
    fund_verified = 0
    fund_failed = 0

    for sym_raw in symbols:
        sym = _validate_safe_token(sym_raw, "Binance symbol").upper()
        sym_q = urllib.parse.quote(sym, safe="")
        for ym_raw in months:
            if not isinstance(ym_raw, str) or not _SAFE_YM_TOKEN_RE.fullmatch(ym_raw.strip()):
                raise ValueError(f"Invalid Binance YYYY-MM token rejected: {ym_raw!r}")
            ym = ym_raw.strip()
            # 1. Spot daily klines + .CHECKSUM
            s_url = (
                f"https://data.binance.vision/data/spot/monthly/klines/"
                f"{sym_q}/1d/{sym_q}-1d-{ym}.zip"
            )
            c_z, b_z, _ = _get(s_url)
            c_c, b_c, _ = _get(s_url + ".CHECKSUM")
            if c_z == 200 and c_c == 200 and b_z and b_c:
                verify_binance_zip_checksum(b_z, b_c, f"{sym}-1d-{ym}")
                spot_frames.append(_parse_binance_spot_1d_zip(b_z, sym))
                spot_verified += 1
            else:
                spot_failed += 1

            # 2. USD-M perpetual funding rate + .CHECKSUM
            f_url = (
                f"https://data.binance.vision/data/futures/um/monthly/fundingRate/"
                f"{sym_q}/{sym_q}-fundingRate-{ym}.zip"
            )
            cf_z, bf_z, _ = _get(f_url)
            cf_c, bf_c, _ = _get(f_url + ".CHECKSUM")
            if cf_z == 200 and cf_c == 200 and bf_z and bf_c:
                verify_binance_zip_checksum(bf_z, bf_c, f"{sym}-fundingRate-{ym}")
                fund_frames.append(_parse_binance_funding_zip(bf_z, sym))
                fund_verified += 1
            else:
                fund_failed += 1

    records: list[HarvestRecord] = []
    if spot_frames:
        df_s = (
            pd.concat(spot_frames, ignore_index=True)
            .sort_values(["symbol", "obs_ts_ns"])
            .reset_index(drop=True)
        )
        n_spot_tot = spot_verified + spot_failed
        rec_s = _persist_split_parquets(
            df_s,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path="crypto_binance_sample/binance_spot_1d_sample.parquet",
            group="binance_vision",
            series_id="BINANCE_SPOT_1D_SAMPLE",
            url="https://data.binance.vision/data/spot/monthly/klines/{SYM}/1d/",
            notes=(
                f"SHA-256 .CHECKSUM verified on {spot_verified}/{n_spot_tot} archives; "
                "2023-12-31 bar closing 2024-01-01T00:00Z routed cleanly to Mode B!"
            ),
            extra={"archives_checksum_verified": spot_verified, "archives_failed": spot_failed},
        )
        records.append(rec_s)
    else:
        records.append(
            HarvestRecord(
                group="binance_vision",
                series_id="BINANCE_SPOT_1D_SAMPLE",
                status="unavailable",
                url="https://data.binance.vision/data/spot/monthly/klines/",
                notes="0 spot kline archives fetched",
            )
        )

    if fund_frames:
        df_f = (
            pd.concat(fund_frames, ignore_index=True)
            .sort_values(["symbol", "obs_ts_ns"])
            .reset_index(drop=True)
        )
        n_fund_tot = fund_verified + fund_failed
        rec_f = _persist_split_parquets(
            df_f,
            mode_a_root=mode_a_root,
            mode_b_root=mode_b_root,
            rel_path="crypto_binance_sample/binance_um_funding_sample.parquet",
            group="binance_vision",
            series_id="BINANCE_UM_FUNDING_SAMPLE",
            url="https://data.binance.vision/data/futures/um/monthly/fundingRate/{SYM}/",
            notes=f"SHA-256 .CHECKSUM verified on {fund_verified}/{n_fund_tot} archives",
            extra={"archives_checksum_verified": fund_verified, "archives_failed": fund_failed},
        )
        records.append(rec_f)
    else:
        records.append(
            HarvestRecord(
                group="binance_vision",
                series_id="BINANCE_UM_FUNDING_SAMPLE",
                status="unavailable",
                url="https://data.binance.vision/data/futures/um/monthly/fundingRate/",
                notes="0 funding archives fetched",
            )
        )
    return records


def parse_finra_regsho_txt(txt_bytes: bytes) -> pd.DataFrame:
    """Parse FINRA Reg SHO consolidated daily pipe-delimited file ``CNMSshvol{YYYYMMDD}.txt``."""
    text = txt_bytes.decode("utf-8", "replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and "|" in ln]
    if len(lines) < 2:
        return pd.DataFrame()
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep="|")
    df.columns = [str(c).strip() for c in df.columns]
    req = {"Date", "Symbol", "ShortVolume", "ShortExemptVolume", "TotalVolume"}
    if not req.issubset(df.columns):
        return pd.DataFrame()

    d_str = df["Date"].astype(str).str.strip()
    ok_d = d_str.str.fullmatch(r"\d{8}")
    df = df.loc[ok_d].copy()
    if len(df) == 0:
        return pd.DataFrame()

    obs_iso = [f"{s[:4]}-{s[4:6]}-{s[6:8]}" for s in df["Date"].astype(str).str.strip()]
    sv = pd.to_numeric(df["ShortVolume"], errors="coerce").to_numpy(dtype=np.float64)
    sev = pd.to_numeric(df["ShortExemptVolume"], errors="coerce").to_numpy(dtype=np.float64)
    tv = pd.to_numeric(df["TotalVolume"], errors="coerce").to_numpy(dtype=np.float64)

    ok_v = np.isfinite(sv) & np.isfinite(sev) & np.isfinite(tv) & (tv > 0.0)
    ok_dates = [obs_iso[i] for i in range(len(obs_iso)) if ok_v[i]]
    out = pd.DataFrame(
        {
            "obs_date": ok_dates,
            "avail_date": ok_dates,
            # FINRA publishes Reg SHO ~18:30 ET -> stamp conservatively at 23:30 UTC (T+1 open!)
            "obs_ts_ns": [iso_to_utc_ns(d, 0, 0) for d in ok_dates],
            "avail_ts_ns": [iso_to_utc_ns(d, 23, 30) for d in ok_dates],
            "symbol": df["Symbol"].astype(str).str.strip().to_numpy()[ok_v],
            "short_volume": sv[ok_v],
            "short_exempt_volume": sev[ok_v],
            "total_volume": tv[ok_v],
            "short_vol_ratio": sv[ok_v] / tv[ok_v],
            "short_exempt_ratio": sev[ok_v] / tv[ok_v],
            "market_code": (
                df["Market"].astype(str).str.strip().to_numpy()[ok_v]
                if "Market" in df.columns
                else "CNMS"
            ),
            "vintage_provenance": "TRUE_PIT_FINRA_REGSHO_POSTCLOSE",
        }
    )
    return out


def harvest_finra_regsho_sample(
    mode_a_root: Path | None,
    mode_b_root: Path | None = None,
    *,
    sample_dates: Sequence[str] | None = None,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
) -> HarvestRecord:
    """Verify & harvest real FINRA Reg SHO consolidated daily short-volume sample."""
    rl = rate_limiter or HostRateLimiter(0.20)
    if sample_dates is None:
        sample_dates = (
            ("20231227", "20231228", "20231229")
            if mode_b_root is None
            else ("20231227", "20231228", "20231229", "20240102", "20240103")
        )
    frames: list[pd.DataFrame] = []
    ok_days: list[str] = []
    failed_days: list[str] = []

    for ymd in sample_dates:
        url = f"https://cdn.finra.org/equity/regsho/daily/CNMSshvol{ymd}.txt"
        code, body, _err = (
            fetch_fn(url) if fetch_fn is not None else curl_fetch_ipv4(url, rate_limiter=rl)
        )
        if code == 200 and body:
            df_d = parse_finra_regsho_txt(body)
            if len(df_d) > 0:
                frames.append(df_d)
                ok_days.append(ymd)
                continue
        failed_days.append(ymd)

    base_url = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{YYYYMMDD}.txt"
    if not frames:
        return HarvestRecord(
            group="finra_regsho",
            series_id="FINRA_CNMS_SHORTVOL_SAMPLE",
            status="unavailable",
            url=base_url,
            notes=f"0/{len(sample_dates)} FINRA Reg SHO files fetched",
        )

    df_all = (
        pd.concat(frames, ignore_index=True)
        .sort_values(["obs_date", "symbol"])
        .reset_index(drop=True)
    )
    rec = _persist_split_parquets(
        df_all,
        mode_a_root=mode_a_root,
        mode_b_root=mode_b_root,
        rel_path="equity_finra_regsho/finra_cnms_shortvol_sample.parquet",
        group="finra_regsho",
        series_id="FINRA_CNMS_SHORTVOL_SAMPLE",
        url=base_url,
        notes=f"Fetched {len(ok_days)}/{len(sample_dates)} FINRA Reg SHO daily consolidated files",
        extra={"days_ok": ok_days, "days_failed": failed_days},
    )
    if failed_days:
        rec.status = "partial"
    return rec


def run_all_public_harvesters(
    out_root: Path | str,
    *,
    rate_limiter: HostRateLimiter | None = None,
    fetch_fn: FetchFn | None = None,
    today: dt.date | None = None,
    write_mode_a: bool = True,
    write_mode_b: bool = False,
    mode_b_root: Path | str | None = None,
) -> list[HarvestRecord]:
    """Execute V15 Tier A public harvesters.

    By default (``write_mode_a=True, write_mode_b=False``), runs strictly in **Mode A historical
    certification isolation**, creating and writing ONLY ``<out_root>/modeA_pre2024/`` (ZERO
    Mode B files, ZERO ``2024+`` samples!). Under gated Mode B live execution (§21.4), pass
    ``write_mode_a=False, write_mode_b=True, mode_b_root=live_root`` so zero bytes in frozen
    Mode A are ever touched.
    """
    root = Path(out_root)
    mode_a: Path | None = None
    if write_mode_a:
        mode_a = root / "modeA_pre2024"
        mode_a.mkdir(parents=True, exist_ok=True)
    mode_b: Path | None = None
    if write_mode_b:
        mode_b = Path(mode_b_root) if mode_b_root is not None else (root / "modeB_live_t0")
        mode_b.mkdir(parents=True, exist_ok=True)

    rl = rate_limiter or HostRateLimiter(0.15)
    records: list[HarvestRecord] = []

    records.append(harvest_world_bank_gold(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn))
    records.extend(harvest_fred_series_suite(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn))
    records.extend(
        harvest_alfred_pit_vintages(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn, today=today)
    )
    records.extend(harvest_cboe_vol_surface(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn))
    records.append(harvest_shiller_ie_data(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn))
    records.extend(
        harvest_binance_vision_sample(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn)
    )
    records.append(harvest_finra_regsho_sample(mode_a, mode_b, rate_limiter=rl, fetch_fn=fetch_fn))
    return records


def load_harvested_mode_frames(
    mode_root: Path,
    *,
    allowed_rel_paths: set[str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Load persisted Mode A or Mode B macro series & ALFRED vintage frames for PIT composites.

    When ``allowed_rel_paths`` is provided (2A-P1-2), ONLY loads parquets whose relative
    path under ``mode_root`` is explicitly present in ``allowed_rel_paths`` (preventing
    stale files from a failed refresh from silently feeding downstream builders!).
    """
    series_frames: dict[str, pd.DataFrame] = {}
    vintage_frames: dict[str, pd.DataFrame] = {}

    def _is_allowed(p: Path) -> bool:
        if allowed_rel_paths is None:
            return True
        try:
            rel = str(p.relative_to(mode_root))
        except ValueError:
            return False
        return rel in allowed_rel_paths

    wb_p = mode_root / "macro_wb" / "wb_gold_monthly.parquet"
    if wb_p.is_file() and _is_allowed(wb_p):
        series_frames["WB_GOLD_USD_OZ"] = pd.read_parquet(wb_p)

    fred_dir = mode_root / "macro_fred"
    if fred_dir.is_dir():
        for fp in sorted(fred_dir.glob("*.parquet")):
            if _is_allowed(fp):
                series_frames[fp.stem] = pd.read_parquet(fp)

    cboe_dir = mode_root / "macro_cboe"
    if cboe_dir.is_dir():
        for fp in sorted(cboe_dir.glob("*.parquet")):
            if _is_allowed(fp):
                series_frames[fp.stem] = pd.read_parquet(fp)

    sh_p = mode_root / "macro_shiller" / "shiller_ie_data_pit4m.parquet"
    if sh_p.is_file() and _is_allowed(sh_p):
        series_frames["SHILLER"] = pd.read_parquet(sh_p)

    alf_dir = mode_root / "macro_alfred_pit"
    if alf_dir.is_dir():
        for fp in sorted(alf_dir.glob("*_vintages.parquet")):
            if _is_allowed(fp):
                sid = fp.stem.removesuffix("_vintages")
                vintage_frames[sid] = pd.read_parquet(fp)

    return series_frames, vintage_frames


__all__ = [
    "ALFRED_AGENCY_RELEASE_CLOCKS_ET",
    "ALFRED_SERIES_INCEPTION",
    "ALFRED_SPEC_18_SERIES",
    "CBOE_VOL_SERIES",
    "COMPLEMENTARY_FRED_SERIES",
    "ChecksumMismatchError",
    "DAILY_MARKET_FRED_SERIES",
    "HarvestRecord",
    "HostRateLimiter",
    "REQUIRED_FRED_SERIES",
    "SEAL_DATE_ISO",
    "SEAL_TS_NS",
    "SHILLER_MIN_PIT_LAG_DAYS",
    "SealViolationError",
    "VIX1D_LIVE_INCEPTION_ISO",
    "assert_mode_a_sealed",
    "build_alfred_vintage_schedule",
    "compute_shiller_cape_avail_date",
    "curl_fetch_ipv4",
    "harvest_alfred_pit_vintages",
    "harvest_binance_vision_sample",
    "harvest_cboe_vol_surface",
    "harvest_finra_regsho_sample",
    "harvest_fred_series_suite",
    "harvest_shiller_ie_data",
    "harvest_world_bank_gold",
    "is_challenge_page",
    "load_harvested_mode_frames",
    "next_us_trading_session",
    "now_utc_ns",
    "parse_binance_checksum",
    "parse_cboe_csv",
    "parse_finra_regsho_txt",
    "parse_fred_csv",
    "parse_shiller_ie_xls",
    "parse_world_bank_pink_sheet_gold",
    "run_all_public_harvesters",
    "sha256_bytes",
    "sha256_file",
    "split_mode_a_mode_b",
    "us_session_open_utc_ns",
    "verify_binance_zip_checksum",
    "write_parquet_atomic",
]
