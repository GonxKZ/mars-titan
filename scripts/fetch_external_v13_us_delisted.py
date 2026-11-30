"""Descarga de precios diarios US con valores que dejaron de cotizar (sin cuenta ni clave).

Fuentes, todas con acceso anónimo comprobado y licencia declarada:

* Quandl WIKI Prices (dominio público según la documentación de Quandl; termina en 2018-03-27):
  copia pública en Kaggle, cuyo punto de descarga atiende peticiones anónimas.
* "Huge Stock Market Dataset" de B. Marjanovic (CC0; foto fija de lo que cotizaba el 2017-11-10).
* Base ``post-no-preference/stocks`` de DoltHub (CC BY-SA 4.0; diario sin ajustar desde 2011,
  con tablas de desdoblamientos y dividendos).
* Pertenencia histórica al S&P 500 de ``fja05680/sp500`` (MIT).

Sello 2024: WIKI y Marjanovic terminan antes de 2024 y se guardan tal cual. Lo de DoltHub y la
lista del S&P 500 llegan hasta hoy, así que se filtran en tránsito: nunca se escribe en disco
una fila con fecha >= 2024-01-01, ni atributos actuales de valores que seguían vivos.

Uso:
    python scripts/fetch_external_v13_us_delisted.py [--root DIR] [--only wiki,boris,dolt,sp500]
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    SEAL_ISO,
    USER_AGENT,
    SealViolation,
    download_resumable,
    free_bytes,
    http_get_bytes,
    is_pre_seal,
    sha256_file,
    sha256sums_text,
    utc_now_iso,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)

KAGGLE_DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download"
DOLT_CSV = "https://www.dolthub.com/csv/post-no-preference/stocks/master"
DOLT_SQL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/stocks/master"
SP500_RAW = "https://raw.githubusercontent.com/fja05680/sp500/master"
FREE_MARGIN_BYTES = 30 * 1024**3
KAGGLE_SOURCES = {
    "wiki": {
        "dataset": "marketneutral/quandl-wiki-prices-us-equites",
        "folder": "wiki_prices",
        "license": (
            "dominio público según Quandl: 'This data is in the public domain. You may copy, "
            "distribute, disseminate or include the data in other products for commercial and/or "
            "noncommercial purposes.' (documentación de WIKI archivada en web.archive.org, 2016)"
        ),
        "last_date": "2018-03-27",
    },
    "boris": {
        "dataset": "borismarjanovic/price-volume-data-for-all-us-stocks-etfs",
        "folder": "boris_stooq_2017",
        "license": "CC0: Public Domain (ficha del conjunto en Kaggle)",
        "last_date": "2017-11-10",
    },
}


def probe_object(url: str) -> dict[str, Any]:
    """Pide un byte para leer el tamaño total y el MD5 que publica el almacén."""
    request = urllib.request.Request(  # noqa: S310
        url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310
        total = int(response.headers["Content-Range"].rsplit("/", 1)[-1])
        md5 = None
        for value in response.headers.get_all("x-goog-hash") or []:
            for part in value.split(","):
                name, _, encoded = part.strip().partition("=")
                if name == "md5":
                    md5 = base64.b64decode(encoded).hex()
        return {
            "bytes": total,
            "md5": md5,
            "final_url_host": urllib.parse.urlsplit(response.url).netloc,
        }


def md5_file(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def fetch_kaggle(name: str, raw_root: Path) -> dict[str, Any]:
    source = KAGGLE_SOURCES[name]
    url = f"{KAGGLE_DOWNLOAD}/{source['dataset']}"
    probe = probe_object(url)
    destination = raw_root / source["folder"] / f"{source['dataset'].split('/')[-1]}.zip"
    if free_bytes(raw_root) < probe["bytes"] + FREE_MARGIN_BYTES:
        raise OSError("espacio insuficiente en disco")
    result = download_resumable(url, destination, expected_size=probe["bytes"])
    if probe["md5"] is not None and md5_file(destination) != probe["md5"]:
        destination.unlink()
        raise OSError(f"MD5 inesperado en {destination.name}")
    return {
        "path": destination.relative_to(raw_root).as_posix(),
        "bytes": result["bytes"],
        "sha256": result["sha256"],
        "url": url,
        "access": "anónimo (sin cuenta ni clave)",
        "verified_against": "md5 del almacén" if probe["md5"] else "solo tamaño",
        "upstream_md5": probe["md5"],
        "license": source["license"],
        "data_ends": source["last_date"],
    }


def seal_dated_rows(rows: list[list[str]], date_column: int) -> list[list[str]]:
    """Conserva solo las filas cuya fecha es anterior al sello (lo ilegible se descarta)."""
    return [row for row in rows if len(row) > date_column and is_pre_seal(row[date_column])]


def seal_symbol_rows(header: list[str], rows: list[list[str]]) -> tuple[list[str], list[list[str]]]:
    """Ficha de símbolos de DoltHub sin información posterior al sello.

    De un símbolo visto por última vez antes de 2024 se guarda todo (es su estado al
    desaparecer). De los demás solo el símbolo y si es ETF: el resto describe el presente.
    """
    position = {name: index for index, name in enumerate(header)}
    kept_header = [
        "act_symbol",
        "is_etf",
        "last_seen_before_seal",
        "security_name",
        "listing_exchange",
    ]
    sealed = []
    for row in rows:
        last_seen = row[position["last_seen"]]
        gone = bool(last_seen) and is_pre_seal(last_seen)
        sealed.append(
            [
                row[position["act_symbol"]],
                row[position["is_etf"]],
                last_seen if gone else "",
                row[position["security_name"]] if gone else "",
                row[position["listing_exchange"]] if gone else "",
            ]
        )
    return kept_header, sorted(sealed)


def seal_membership_rows(rows: list[list[str]]) -> list[list[str]]:
    """Altas y bajas del S&P 500 conocidas antes del sello (una baja posterior se deja abierta)."""
    sealed = []
    for ticker, start, end in rows:
        if not is_pre_seal(start):
            continue
        sealed.append([ticker, start, end if end and is_pre_seal(end) else ""])
    return sealed


def _csv_rows(payload: bytes) -> tuple[list[str], list[list[str]]]:
    rows = list(csv.reader(io.StringIO(payload.decode("utf-8"))))
    return rows[0], rows[1:]


def _csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def stream_sealed_ohlcv(url: str, destination: Path, attempts: int = 4) -> dict[str, Any]:
    """Copia la tabla diaria, ordenada por fecha, hasta la última fila anterior al sello.

    La exportación llega ordenada por fecha; se corta la conexión en la primera fila de 2024 y
    se falla si el orden se rompe, porque entonces cortar no garantizaría nada.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    for attempt in range(1, attempts + 1):
        rows = 0
        first = last = ""
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
            with (
                urllib.request.urlopen(request, timeout=180) as response,  # noqa: S310
                temporary.open("wb") as raw_out,
                gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as out,
            ):
                header = response.readline()
                if not header.startswith(b"date,act_symbol,"):
                    raise OSError("cabecera inesperada en la tabla diaria")
                out.write(header)
                for line in response:
                    day = line[:10].decode("ascii", "replace")
                    if not is_pre_seal(day):
                        if len(day) == 10 and day[:4].isdigit() and day >= SEAL_ISO:
                            break
                        raise SealViolation("fila sin fecha legible en la tabla diaria")
                    if day < last:
                        raise SealViolation("la tabla diaria no llega ordenada por fecha")
                    out.write(line)
                    rows += 1
                    first = first or day
                    last = day
                else:
                    raise OSError("la tabla terminó antes de llegar al sello: descarga incompleta")
        except (OSError, ValueError) as error:
            if isinstance(error, SealViolation) or attempt == attempts:
                raise
            print(f"reintento {attempt} de la tabla diaria: {error!r}", flush=True)
            time.sleep(30 * attempt)
            continue
        temporary.replace(destination)
        return {"rows": rows, "first_date": first, "last_date": last}
    raise AssertionError("inalcanzable")


def dolt_query(sql: str) -> list[dict[str, Any]]:
    """Consulta la API SQL pública de DoltHub y devuelve las filas; falla si no hubo éxito."""
    payload = json.loads(http_get_bytes(f"{DOLT_SQL}?{urllib.parse.urlencode({'q': sql})}"))
    if payload.get("query_execution_status") != "Success":
        raise OSError(f"consulta rechazada por DoltHub: {payload.get('query_execution_message')}")
    return payload.get("rows", [])


def fetch_dolt_symbols() -> tuple[list[str], list[list[str]]]:
    """Ficha de símbolos por páginas (la exportación CSV de esta tabla no responde a tiempo)."""
    header = ["act_symbol", "security_name", "listing_exchange", "is_etf", "last_seen"]
    rows: list[list[str]] = []
    last = ""
    while True:
        escaped = last.replace("'", "''")
        page = dolt_query(
            f"SELECT {', '.join(header)} FROM symbol WHERE act_symbol > '{escaped}' "  # noqa: S608
            "ORDER BY act_symbol LIMIT 1000"
        )
        if not page:
            return header, rows
        rows.extend([str(row.get(name) or "") for name in header] for row in page)
        last = page[-1]["act_symbol"]
        time.sleep(0.5)


def fetch_dolt(raw_root: Path) -> list[dict[str, Any]]:
    folder = raw_root / "dolt_stocks"
    license_rows = dolt_query("SELECT doc_text FROM dolt_docs WHERE doc_name = 'LICENSE.md'")
    license_text = license_rows[0]["doc_text"] if license_rows else ""
    if "Attribution-ShareAlike 4.0" not in license_text:
        raise OSError("no se pudo confirmar la licencia CC BY-SA 4.0 de la base de DoltHub")
    write_bytes_atomic(folder / "LICENSE.md", license_text.encode("utf-8"))
    records: list[dict[str, Any]] = []
    target = folder / "ohlcv_pre2024.csv.gz"
    if not target.exists():
        stats = stream_sealed_ohlcv(f"{DOLT_CSV}/ohlcv", target)
        write_json_atomic(folder / "ohlcv_pre2024.stats.json", stats)
    stats = json.loads((folder / "ohlcv_pre2024.stats.json").read_text(encoding="utf-8"))
    records.append({"table": "ohlcv", "file": target.name, **stats})
    for table, date_column in (("split", 1), ("dividend", 1)):
        header, rows = _csv_rows(http_get_bytes(f"{DOLT_CSV}/{table}", timeout_seconds=300))
        if header[date_column] != "ex_date":
            raise OSError(f"cabecera inesperada en {table}: {header}")
        kept = seal_dated_rows(rows, date_column)
        write_bytes_atomic(folder / f"{table}_pre2024.csv", _csv_bytes(header, kept))
        records.append({"table": table, "rows": len(kept), "file": f"{table}_pre2024.csv"})
    header, rows = fetch_dolt_symbols()
    kept_header, kept = seal_symbol_rows(header, rows)
    write_bytes_atomic(folder / "symbol_sealed.csv", _csv_bytes(kept_header, kept))
    records.append({"table": "symbol", "rows": len(kept), "file": "symbol_sealed.csv"})
    return records


def fetch_sp500(raw_root: Path) -> dict[str, Any]:
    folder = raw_root / "sp500_membership"
    header, rows = _csv_rows(http_get_bytes(f"{SP500_RAW}/sp500_ticker_start_end.csv"))
    if header != ["ticker", "start_date", "end_date"]:
        raise OSError(f"cabecera inesperada en la pertenencia al S&P 500: {header}")
    kept = seal_membership_rows(rows)
    write_bytes_atomic(folder / "sp500_ticker_start_end_sealed.csv", _csv_bytes(header, kept))
    write_bytes_atomic(folder / "LICENSE", http_get_bytes(f"{SP500_RAW}/LICENSE"))
    return {"rows": len(kept), "file": "sp500_ticker_start_end_sealed.csv", "license": "MIT"}


def write_manifest(raw_root: Path, details: dict[str, Any]) -> None:
    files = sorted(
        path
        for path in raw_root.rglob("*")
        if path.is_file()
        and path.name not in {"MANIFEST.json", "SHA256SUMS"}
        and not path.name.endswith((".tmp", ".part"))
    )
    entries = [
        {
            "path": path.relative_to(raw_root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
    ]
    previous: dict[str, Any] = {}
    manifest_path = raw_root / "MANIFEST.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8")).get("sources", {})
    write_json_atomic(
        manifest_path,
        {
            "written_utc": utc_now_iso(),
            "seal_note": f"nada con fecha >= {SEAL_ISO}; DoltHub y S&P 500 filtrados en tránsito",
            "sources": {**previous, **details},
            "files": entries,
            "total_bytes": sum(entry["bytes"] for entry in entries),
        },
    )
    write_text_atomic(
        raw_root / "SHA256SUMS",
        sha256sums_text((entry["sha256"], entry["path"]) for entry in entries),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "us_delisted")
    parser.add_argument("--only", default="sp500,wiki,boris,dolt")
    arguments = parser.parse_args(argv)
    raw_root = arguments.root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    wanted = [name.strip() for name in arguments.only.split(",") if name.strip()]
    details: dict[str, Any] = {}
    for name in wanted:
        print(f"== {name}", flush=True)
        if name in KAGGLE_SOURCES:
            details[name] = fetch_kaggle(name, raw_root)
        elif name == "dolt":
            details[name] = {
                "site": "https://www.dolthub.com/repositories/post-no-preference/stocks",
                "license": "CC BY-SA 4.0 (LICENSE.md de la propia base)",
                "tables": fetch_dolt(raw_root),
            }
        elif name == "sp500":
            details[name] = {"site": "https://github.com/fja05680/sp500", **fetch_sp500(raw_root)}
        else:
            parser.error(f"fuente desconocida: {name}")
        print(json.dumps(details[name], ensure_ascii=False, default=str)[:600], flush=True)
        write_manifest(raw_root, details)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
