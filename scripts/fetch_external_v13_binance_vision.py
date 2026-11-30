"""Descarga de Binance Vision: velas 1d/1h y tasas de financiación de todos los pares USDT.

Fuente primaria: https://data.binance.vision (sin cuenta). Se recorren con el listado público
del almacén todos los símbolos al contado y los perpetuos USDT-M (incluidos los que ya no
cotizan), y solo se piden archivos mensuales hasta 2023-12 (sello 2024: un archivo cuyo mes
no se puede leer del nombre no se descarga). Cada ZIP se verifica contra el fichero
``.CHECKSUM`` (SHA-256) que publica Binance y ambos se guardan tal cual en ``raw/``.

La descarga es reanudable: lo ya verificado queda anotado en ``raw/_state/verified.jsonl``.

Uso:
    python scripts/fetch_external_v13_binance_vision.py [--root DIR] [--datasets ...]
        [--workers 12] [--max-requests-per-second 40] [--symbols BTCUSDT,ETHUSDT] [--dry-run]
"""

from __future__ import annotations

import argparse
import html
import http.client
import json
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    USER_AGENT,
    archive_is_pre_seal,
    free_bytes,
    http_get_bytes,
    sha256_bytes,
    sha256sums_text,
    utc_now_iso,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)

LISTING_ENDPOINT = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DOWNLOAD_HOST = "data.binance.vision"
TERMS = "https://github.com/binance/binance-public-data (datos públicos de mercado de Binance)"
FREE_MARGIN_BYTES = 30 * 1024**3
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_CONTENTS = re.compile(
    r"<Contents><Key>(?P<key>[^<]+)</Key><LastModified>(?P<modified>[^<]+)</LastModified>"
    r"<ETag>(?P<etag>[^<]+)</ETag><Size>(?P<size>\d+)</Size>"
)
_PREFIX = re.compile(r"<CommonPrefixes><Prefix>([^<]+)</Prefix></CommonPrefixes>")
_TRUNCATED = re.compile(r"<IsTruncated>true</IsTruncated>")
_NEXT_MARKER = re.compile(r"<NextMarker>([^<]+)</NextMarker>")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Dataset:
    """Una familia de archivos mensuales: ``prefix/<SÍMBOLO>/leaf``."""

    name: str
    market: str
    prefix: str
    leaf: str


DATASETS: tuple[Dataset, ...] = (
    Dataset("spot_klines_1d", "spot", "data/spot/monthly/klines/", "1d/"),
    Dataset("um_klines_1d", "um", "data/futures/um/monthly/klines/", "1d/"),
    Dataset("um_funding", "um", "data/futures/um/monthly/fundingRate/", ""),
    Dataset("spot_klines_1h", "spot", "data/spot/monthly/klines/", "1h/"),
    Dataset("um_klines_1h", "um", "data/futures/um/monthly/klines/", "1h/"),
)


def is_usdt_symbol(symbol: str, market: str) -> bool:
    """Par cotizado en USDT; en futuros solo perpetuos (los de entrega llevan ``_AAMMDD``)."""
    if market not in {"spot", "um"}:
        raise ValueError(f"mercado desconocido: {market!r}")
    return symbol.endswith("USDT") and len(symbol) > 4 and "_" not in symbol


def parse_checksum(text: str, expected_name: str) -> str:
    """Extrae el SHA-256 de un ``.CHECKSUM`` y exige que nombre el fichero esperado."""
    parts = text.split()
    if len(parts) != 2 or _SHA256.match(parts[0]) is None:
        raise ValueError(f"CHECKSUM ilegible para {expected_name}: {text[:120]!r}")
    if parts[1].lstrip("*") != expected_name:
        raise ValueError(f"el CHECKSUM nombra {parts[1]!r} y se esperaba {expected_name!r}")
    return parts[0]


def parse_listing(xml_text: str) -> tuple[list[dict[str, Any]], list[str], str | None]:
    """Devuelve (objetos, subcarpetas, marcador siguiente) de una página del listado."""
    objects = [
        {
            "key": html.unescape(match["key"]),
            "last_modified": match["modified"],
            "etag": html.unescape(match["etag"]).strip('"'),
            "size": int(match["size"]),
        }
        for match in _CONTENTS.finditer(xml_text)
    ]
    prefixes = [html.unescape(value) for value in _PREFIX.findall(xml_text)]
    marker = None
    if _TRUNCATED.search(xml_text):
        found = _NEXT_MARKER.search(xml_text)
        if found is not None:
            marker = html.unescape(found.group(1))
        elif objects:
            marker = objects[-1]["key"]
        else:
            raise RuntimeError("listado truncado sin marcador de continuación")
    return objects, prefixes, marker


def list_prefix(prefix: str) -> tuple[list[dict[str, Any]], list[str]]:
    """Lista completa (todas las páginas) de un prefijo del almacén público."""
    objects: list[dict[str, Any]] = []
    prefixes: list[str] = []
    marker: str | None = ""
    while marker is not None:
        query = {"delimiter": "/", "prefix": prefix}
        if marker:
            query["marker"] = marker
        page = http_get_bytes(f"{LISTING_ENDPOINT}?{urllib.parse.urlencode(query)}").decode()
        page_objects, page_prefixes, marker = parse_listing(page)
        objects.extend(page_objects)
        prefixes.extend(page_prefixes)
    return objects, prefixes


def select_archives(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Empareja cada ZIP anterior al sello con su CHECKSUM; lo posterior a 2023-12 se descarta."""
    by_key = {entry["key"]: entry for entry in objects}
    selected = []
    for key, entry in sorted(by_key.items()):
        if not key.endswith(".zip") or not archive_is_pre_seal(key):
            continue
        selected.append({**entry, "has_checksum": f"{key}.CHECKSUM" in by_key})
    return selected


class RateLimiter:
    """Reparte las peticiones de todos los hilos para no pasar de un máximo por segundo."""

    def __init__(self, max_per_second: float) -> None:
        self._interval = 1.0 / max_per_second if max_per_second > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def wait(self) -> None:
        if self._interval == 0.0:
            return
        with self._lock:
            now = time.monotonic()
            slot = max(now, self._next_slot)
            self._next_slot = slot + self._interval
        delay = slot - now
        if delay > 0:
            time.sleep(delay)


class Downloader:
    """Peticiones GET con conexión persistente por hilo, límite de ritmo y reintentos."""

    def __init__(self, limiter: RateLimiter, retries: int = 6, timeout_seconds: float = 60.0):
        self._limiter = limiter
        self._retries = retries
        self._timeout = timeout_seconds
        self._local = threading.local()

    def _connection(self) -> http.client.HTTPSConnection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = http.client.HTTPSConnection(DOWNLOAD_HOST, timeout=self._timeout)
            self._local.connection = connection
        return connection

    def _reset(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            connection.close()
        self._local.connection = None

    def get(self, key: str) -> bytes:
        path = "/" + urllib.parse.quote(key, safe="/")
        last_error: Exception | None = None
        for attempt in range(self._retries + 1):
            self._limiter.wait()
            try:
                connection = self._connection()
                connection.request("GET", path, headers={"User-Agent": USER_AGENT})
                response = connection.getresponse()
                body = response.read()
            except (http.client.HTTPException, OSError) as error:
                self._reset()
                last_error = error
            else:
                if response.status == 200:
                    return body
                if response.status == 404:
                    raise FileNotFoundError(key)
                last_error = OSError(f"HTTP {response.status} en {key}")
                if response.status not in _RETRYABLE_STATUS:
                    raise last_error
                self._reset()
            time.sleep(min(2.0 * 2**attempt, 60.0))
        raise OSError(f"sin respuesta válida para {key}: {last_error}")


def fetch_archive(entry: dict[str, Any], raw_root: Path, downloader: Downloader) -> dict[str, Any]:
    """Descarga un ZIP y su CHECKSUM, verifica el SHA-256 y los guarda; no deja nada a medias."""
    key = entry["key"]
    name = key.rsplit("/", 1)[-1]
    record = {"key": key, "etag": entry["etag"], "last_modified": entry["last_modified"]}
    if not entry["has_checksum"]:
        return {**record, "status": "missing_checksum"}
    checksum_text = downloader.get(f"{key}.CHECKSUM").decode("utf-8", errors="replace")
    expected = parse_checksum(checksum_text, name)
    for _attempt in range(2):
        payload = downloader.get(key)
        digest = sha256_bytes(payload)
        if digest == expected and len(payload) == entry["size"]:
            write_bytes_atomic(raw_root / f"{key}.CHECKSUM", checksum_text.encode("utf-8"))
            write_bytes_atomic(raw_root / key, payload)
            return {**record, "status": "verified", "bytes": len(payload), "sha256": digest}
    return {**record, "status": "checksum_mismatch", "sha256": digest, "expected": expected}


def load_verified(state_path: Path, raw_root: Path) -> dict[str, dict[str, Any]]:
    """Lee lo ya verificado y conserva solo lo que sigue en disco con el mismo tamaño."""
    verified: dict[str, dict[str, Any]] = {}
    if not state_path.exists():
        return verified
    with state_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("status") != "verified":
                continue
            target = raw_root / record["key"]
            if target.exists() and target.stat().st_size == record["bytes"]:
                verified[record["key"]] = record
    return verified


def build_listing(
    datasets: list[Dataset], only_symbols: set[str] | None, workers: int
) -> list[dict[str, Any]]:
    """Recorre símbolos y meses de cada familia; devuelve los ZIP anteriores al sello."""
    jobs: list[tuple[Dataset, str]] = []
    for dataset in datasets:
        _, prefixes = list_prefix(dataset.prefix)
        symbols = sorted(prefix[len(dataset.prefix) :].strip("/") for prefix in prefixes)
        chosen = [
            symbol
            for symbol in symbols
            if is_usdt_symbol(symbol, dataset.market)
            and (only_symbols is None or symbol in only_symbols)
        ]
        print(f"{dataset.name}: {len(symbols)} símbolos, {len(chosen)} en USDT", flush=True)
        jobs.extend((dataset, symbol) for symbol in chosen)

    def expand(job: tuple[Dataset, str]) -> list[dict[str, Any]]:
        dataset, symbol = job
        objects, _ = list_prefix(f"{dataset.prefix}{symbol}/{dataset.leaf}")
        return [
            {**entry, "dataset": dataset.name, "market": dataset.market, "symbol": symbol}
            for entry in select_archives(objects)
        ]

    listing: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, entries in enumerate(pool.map(expand, jobs), start=1):
            listing.extend(entries)
            if index % 500 == 0:
                print(f"listado {index}/{len(jobs)} símbolos", flush=True)
    return listing


def write_manifest(
    raw_root: Path,
    listing: list[dict[str, Any]],
    verified: dict[str, dict[str, Any]],
    failures: int,
) -> None:
    by_dataset: dict[str, dict[str, Any]] = {}
    lines = []
    sums = []
    for entry in sorted(listing, key=lambda item: item["key"]):
        record = verified.get(entry["key"])
        summary = by_dataset.setdefault(
            entry["dataset"], {"listed": 0, "verified": 0, "bytes": 0, "symbols": set()}
        )
        summary["listed"] += 1
        if record is None:
            continue
        summary["verified"] += 1
        summary["bytes"] += record["bytes"]
        summary["symbols"].add(entry["symbol"])
        lines.append(
            json.dumps(
                {
                    "key": entry["key"],
                    "dataset": entry["dataset"],
                    "symbol": entry["symbol"],
                    "bytes": record["bytes"],
                    "sha256": record["sha256"],
                    "verified_against": "binance_checksum_sha256",
                    "etag": entry["etag"],
                    "last_modified": entry["last_modified"],
                },
                sort_keys=True,
            )
        )
        sums.append((record["sha256"], entry["key"]))
    write_text_atomic(raw_root / "MANIFEST.jsonl", "\n".join(lines) + ("\n" if lines else ""))
    write_text_atomic(raw_root / "SHA256SUMS", sha256sums_text(sums))
    write_json_atomic(
        raw_root / "MANIFEST_SUMMARY.json",
        {
            "source": "Binance Vision",
            "endpoint": f"https://{DOWNLOAD_HOST}",
            "listing_endpoint": LISTING_ENDPOINT,
            "terms": TERMS,
            "fetched_utc": utc_now_iso(),
            "seal_note": "solo archivos mensuales <= 2023-12; nada de 2024 en adelante",
            "failures_in_last_run": failures,
            "datasets": {
                name: {
                    "listed_archives": summary["listed"],
                    "verified_archives": summary["verified"],
                    "bytes": summary["bytes"],
                    "symbols_with_data": len(summary["symbols"]),
                }
                for name, summary in sorted(by_dataset.items())
            },
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "binance_vision")
    parser.add_argument("--datasets", default=",".join(dataset.name for dataset in DATASETS))
    parser.add_argument("--symbols", default=None, help="lista separada por comas (para pruebas)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-requests-per-second", type=float, default=40.0)
    parser.add_argument("--refresh-listing", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)

    wanted = set(arguments.datasets.split(","))
    datasets = [dataset for dataset in DATASETS if dataset.name in wanted]
    if len(datasets) != len(wanted):
        parser.error(f"familias desconocidas: {sorted(wanted - {d.name for d in DATASETS})}")
    only_symbols = set(arguments.symbols.split(",")) if arguments.symbols else None
    raw_root = arguments.root / "raw"
    state_root = raw_root / "_state"
    state_root.mkdir(parents=True, exist_ok=True)
    listing_path = state_root / "listing.json"
    if listing_path.exists() and not arguments.refresh_listing and only_symbols is None:
        listing = json.loads(listing_path.read_text(encoding="utf-8"))
        listing = [entry for entry in listing if entry["dataset"] in wanted]
    else:
        listing = build_listing(datasets, only_symbols, workers=min(arguments.workers, 8))
        if only_symbols is None and wanted == {dataset.name for dataset in DATASETS}:
            write_json_atomic(listing_path, listing)
    if any(not archive_is_pre_seal(entry["key"]) for entry in listing):
        raise RuntimeError("el listado contiene archivos posteriores al sello 2024")

    state_path = state_root / "verified.jsonl"
    verified = load_verified(state_path, raw_root)
    pending = [entry for entry in listing if entry["key"] not in verified]
    planned = sum(entry["size"] for entry in pending)
    print(
        f"archivos listados: {len(listing)}; ya verificados: {len(listing) - len(pending)}; "
        f"pendientes: {len(pending)} ({planned} bytes)",
        flush=True,
    )
    if arguments.dry_run:
        return 0
    if free_bytes(raw_root) < planned + FREE_MARGIN_BYTES:
        print("espacio insuficiente en disco", file=sys.stderr)
        return 2

    downloader = Downloader(RateLimiter(arguments.max_requests_per_second))
    failures = 0
    state_lock = threading.Lock()
    with (
        state_path.open("a", encoding="utf-8") as state,
        ThreadPoolExecutor(max_workers=arguments.workers) as pool,
    ):
        futures = {
            pool.submit(fetch_archive, entry, raw_root, downloader): entry for entry in pending
        }
        for index, future in enumerate(as_completed(futures), start=1):
            entry = futures[future]
            try:
                record = future.result()
            except Exception as error:
                record = {"key": entry["key"], "status": "error", "error": repr(error)}
            with state_lock:
                state.write(json.dumps(record, sort_keys=True) + "\n")
                state.flush()
            if record["status"] == "verified":
                verified[record["key"]] = record
            else:
                failures += 1
                print(f"FALLO {record}", flush=True)
            if index % 2000 == 0:
                print(f"descargados {index}/{len(pending)}; fallos {failures}", flush=True)
    write_manifest(raw_root, listing, verified, failures)
    print(f"verificados {len(verified)} de {len(listing)}; fallos {failures}", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
