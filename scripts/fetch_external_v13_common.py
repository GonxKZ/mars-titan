"""Utilidades compartidas por los scripts ``fetch_external_v13_*``.

Solo usa la biblioteca estándar. Reúne tres cosas que comparten todas las fuentes:

* el sello temporal 2024: ningún dato con fecha >= 2024-01-01 entra en ficheros derivados
  (las comprobaciones fallan cerradas: lo que no se puede fechar se trata como prohibido);
* la descarga reanudable con cliente genérico, reintentos y verificación SHA-256;
* la escritura atómica de manifiestos.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

USER_AGENT = "Mozilla/5.0 (compatible; research-fetch/1.0)"
SEAL_DATE = dt.date(2024, 1, 1)
SEAL_ISO = SEAL_DATE.isoformat()
SEAL_DAY_INT = 19723
SEAL_EPOCH_MS = 1_704_067_200_000
LAST_ALLOWED_DATE = dt.date(2023, 12, 31)
LAST_ALLOWED_MONTH = (2023, 12)
DEFAULT_EXTERNAL_ROOT = Path.home() / ".local" / "state" / "mars-titan" / "external_v13"

_EPOCH = dt.date(1970, 1, 1)
_ARCHIVE_MONTH = re.compile(r"-(\d{4})-(\d{2})\.zip(?:\.CHECKSUM)?$")
_ISO_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


class SealViolation(RuntimeError):
    """Se ha intentado usar un dato con fecha igual o posterior al sello 2024."""


def day_int(value: dt.date) -> int:
    """Días transcurridos desde 1970-01-01 (la convención ``day_int`` del proyecto)."""
    return (value - _EPOCH).days


def parse_iso_date(text: str) -> dt.date:
    """Lee la fecha de un texto que empieza por ``AAAA-MM-DD``; falla si no lo hace."""
    match = _ISO_DATE.match(text.strip())
    if match is None:
        raise ValueError(f"fecha sin formato AAAA-MM-DD: {text!r}")
    year, month, day = (int(part) for part in match.groups())
    return dt.date(year, month, day)


def is_pre_seal(value: dt.date | dt.datetime | str | None) -> bool:
    """Indica si una fecha es estrictamente anterior a 2024-01-01.

    Falla cerrado: una fecha ausente o ilegible no es anterior al sello.
    """
    if value is None:
        return False
    if isinstance(value, dt.datetime):
        if value.tzinfo is not None:
            value = value.astimezone(dt.UTC)
        return value.date() < SEAL_DATE
    if isinstance(value, dt.date):
        return value < SEAL_DATE
    try:
        return parse_iso_date(value) < SEAL_DATE
    except ValueError:
        return False


def require_pre_seal(value: dt.date | dt.datetime | str | None, context: str = "") -> None:
    """Lanza ``SealViolation`` si la fecha no es anterior al sello."""
    if not is_pre_seal(value):
        raise SealViolation(f"fecha no permitida por el sello 2024: {value!r} {context}".strip())


def epoch_ms_is_pre_seal(timestamp_ms: int) -> bool:
    """Indica si un instante en milisegundos UTC es anterior a 2024-01-01T00:00:00Z."""
    return 0 <= timestamp_ms < SEAL_EPOCH_MS


def clamp_end_date(requested: dt.date) -> dt.date:
    """Recorta una fecha final pedida para que nunca pase de 2023-12-31."""
    return min(requested, LAST_ALLOWED_DATE)


def months_until_seal(
    first: tuple[int, int], last: tuple[int, int] = LAST_ALLOWED_MONTH
) -> list[tuple[int, int]]:
    """Meses ``(año, mes)`` desde ``first`` hasta ``last``, sin pasar nunca de 2023-12."""
    last = min(last, LAST_ALLOWED_MONTH)
    year, month = first
    if not 1 <= month <= 12:
        raise ValueError(f"mes fuera de rango: {first!r}")
    months: list[tuple[int, int]] = []
    while (year, month) <= last:
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def archive_month(name: str) -> tuple[int, int] | None:
    """Mes de un archivo mensual del tipo ``BTCUSDT-1d-2023-12.zip`` (o su CHECKSUM)."""
    match = _ARCHIVE_MONTH.search(name)
    if match is None:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    return (year, month) if 1 <= month <= 12 else None


def archive_is_pre_seal(name: str) -> bool:
    """Indica si un archivo mensual termina antes del sello; lo que no se fecha, no pasa."""
    month = archive_month(name)
    return month is not None and month <= LAST_ALLOWED_MONTH


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(payload: bytes) -> str:
    """Identificador de objeto de git de un contenido (lo que publica un árbol de git)."""
    return hashlib.sha1(b"blob %d\x00" % len(payload) + payload).hexdigest()  # noqa: S324


def utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json_atomic(path: Path, payload: Any) -> None:
    write_text_atomic(
        path, json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str)
    )


def write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def _retry_delay(attempt: int, backoff_seconds: float, error: Exception) -> float:
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After") if error.headers else None
        if retry_after and retry_after.isdigit():
            return min(float(retry_after), 300.0)
    return min(backoff_seconds * (2**attempt), 120.0)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in _RETRYABLE_STATUS
    return isinstance(
        error,
        (urllib.error.URLError, TimeoutError, ConnectionError, OSError, http.client.HTTPException),
    )


def http_get_bytes(
    url: str,
    *,
    timeout_seconds: float = 60.0,
    retries: int = 6,
    backoff_seconds: float = 2.0,
    headers: dict[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Descarga un recurso pequeño a memoria con reintentos; lo no reintentable se propaga."""
    request_headers = {"User-Agent": USER_AGENT, **(headers or {})}
    for attempt in range(retries + 1):
        request = urllib.request.Request(url, headers=request_headers)  # noqa: S310
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
                return response.read()
        except Exception as error:
            if attempt >= retries or not _is_retryable(error):
                raise
            sleep(_retry_delay(attempt, backoff_seconds, error))
    raise AssertionError("inalcanzable")


def download_resumable(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    timeout_seconds: float = 120.0,
    retries: int = 12,
    backoff_seconds: float = 3.0,
    chunk_bytes: int = 1 << 20,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Descarga a ``destination`` reanudando un ``.part`` previo y verificando tamaño y SHA-256.

    Si el destino ya existe y coincide con lo esperado no se vuelve a pedir nada.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        size = destination.stat().st_size
        if expected_size is None or size == expected_size:
            digest = sha256_file(destination)
            if expected_sha256 is None or digest == expected_sha256:
                return {"bytes": size, "sha256": digest, "status": "already_present"}
        destination.unlink()
    partial = destination.with_name(destination.name + ".part")
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        if expected_size is not None and offset > expected_size:
            partial.unlink()
            offset = 0
        if expected_size is None or offset < expected_size:
            headers = {"User-Agent": USER_AGENT}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(url, headers=headers)  # noqa: S310
            try:
                with urllib.request.urlopen(request, timeout=timeout_seconds) as response:  # noqa: S310
                    resumed = response.status == 206
                    with partial.open("ab" if resumed else "wb") as handle:
                        while block := response.read(chunk_bytes):
                            handle.write(block)
                            if progress is not None:
                                progress(len(block))
            except Exception as error:
                last_error = error
                if attempt >= retries or not _is_retryable(error):
                    raise
                time.sleep(_retry_delay(attempt, backoff_seconds, error))
                continue
        size = partial.stat().st_size
        if expected_size is not None and size < expected_size:
            last_error = OSError(f"descarga incompleta: {size} de {expected_size} bytes")
            time.sleep(_retry_delay(attempt, backoff_seconds, last_error))
            continue
        digest = sha256_file(partial)
        if expected_size is not None and size != expected_size:
            partial.unlink()
            raise OSError(f"tamaño inesperado en {url}: {size} != {expected_size}")
        if expected_sha256 is not None and digest != expected_sha256:
            partial.unlink()
            raise OSError(f"SHA-256 inesperado en {url}: {digest} != {expected_sha256}")
        os.replace(partial, destination)
        return {"bytes": size, "sha256": digest, "status": "downloaded"}
    raise OSError(f"no se pudo completar la descarga de {url}: {last_error}")


def sha256sums_text(entries: Iterable[tuple[str, str]]) -> str:
    """Texto compatible con ``sha256sum -c`` a partir de pares (sha256, ruta relativa)."""
    return "".join(f"{digest}  {relative}\n" for digest, relative in entries)


def free_bytes(path: Path) -> int:
    """Bytes libres en el sistema de ficheros de ``path`` (o de su primer padre que exista)."""
    probe = path
    while not probe.exists():
        probe = probe.parent
    stats = os.statvfs(probe)
    return stats.f_bavail * stats.f_frsize
