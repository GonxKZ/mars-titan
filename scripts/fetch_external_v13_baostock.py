"""Descarga de BaoStock: diario de todas las acciones A (incluidas las excluidas), 1990-2023.

Fuente primaria: https://www.baostock.com (gratis y sin registro; el paquete ``baostock`` vive
en un entorno propio, no en el del proyecto). Sigue el método masivo que documenta el proveedor:
una petición por sesión con ``query_daily_history_k_AStock`` (todas las acciones de ese día,
sin ajustar, con estado de negociación, marca ST y ratios de valoración) y otra con
``query_daily_adjust_factor`` (factores de ajuste de ese día).

Reglas del proveedor que se respetan: una sola conexión (nada concurrente) y muy por debajo de
50 000 peticiones diarias. El servidor entrega unos pocos KB/s, así que la descarga dura muchas
horas: se reanuda sola (un fichero por sesión) y avanza de la sesión más reciente a la más antigua
para que cualquier corte deje un tramo final completo y sin sesgo de supervivencia.

Sello 2024: nunca se pide una fecha posterior a 2023-12-31 y cada fila se comprueba al escribir.
Lo que el proveedor calcula con datos de hoy (factor hacia delante, nombre actual de las vivas,
estado actual) no se guarda.

Uso (con el intérprete del entorno propio):
    baostock-venv/bin/python scripts/fetch_external_v13_baostock.py [--root DIR] [--order newest]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import gzip
import io
import json
import re
import signal
import sys
import time
import zlib
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    LAST_ALLOWED_DATE,
    SEAL_ISO,
    SealViolation,
    clamp_end_date,
    is_pre_seal,
    parse_iso_date,
    sha256_file,
    sha256sums_text,
    utc_now_iso,
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)

FIRST_SESSION = dt.date(1990, 12, 19)
RULES_URL = "https://www.baostock.com (Acceso: 50 000 peticiones diarias, sin conexiones a la vez)"
BLACKLIST_CODE = "10001011"
RESPONSE_END = b"<![CDATA[]]>\n"
CODE_PATTERN = re.compile(r"^(sh|sz)\.\d{6}$")
K_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,"
    "pctChg,peTTM,pbMRQ,psTTM,pcfNcfTTM,isST"
).split(",")
FACTOR_FIELDS_UPSTREAM = [
    "code",
    "dividOperateDate",
    "foreAdjustFactor",
    "backAdjustFactor",
    "adjustFactor",
]
FACTOR_FIELDS_KEPT = ["code", "dividOperateDate", "backAdjustFactor"]
BASIC_FIELDS_UPSTREAM = ["code", "code_name", "ipoDate", "outDate", "type", "status"]
BASIC_FIELDS_KEPT = [
    "code",
    "code_name_if_delisted",
    "ipoDate",
    "outDate",
    "type",
    "listed_at_seal",
]
EXIT_INCOMPLETE = 1
EXIT_BLACKLISTED = 3


class Blacklisted(RuntimeError):
    """El proveedor ha puesto la dirección en su lista de bloqueo; no hay que insistir."""


class ProviderError(RuntimeError):
    """Respuesta con código de error del proveedor."""


def trading_days(calendar_rows: list[list[str]], start: dt.date, end: dt.date) -> list[str]:
    """Sesiones del calendario del proveedor entre ``start`` y ``end``, nunca tras el sello."""
    end = clamp_end_date(end)
    days = []
    for calendar_date, is_trading_day in calendar_rows:
        day = parse_iso_date(calendar_date)
        if is_trading_day == "1" and start <= day <= end:
            days.append(day.isoformat())
    return sorted(days)


def seal_stock_basic(rows: list[list[str]]) -> list[list[str]]:
    """Aplica el sello a la ficha de valores que el proveedor entrega con datos de hoy.

    Se descarta lo que empezó a cotizar desde 2024. Una baja fechada desde 2024 se borra (a
    2023-12-31 el valor seguía vivo) y el nombre solo se conserva si la baja es anterior al
    sello, porque el nombre actual de un valor vivo puede delatar lo ocurrido después.
    """
    sealed = []
    for code, name, ipo_date, out_date, kind, _status in rows:
        if not is_pre_seal(ipo_date):
            continue
        delisted_before_seal = bool(out_date) and is_pre_seal(out_date)
        sealed.append(
            [
                code,
                name if delisted_before_seal else "",
                ipo_date,
                out_date if delisted_before_seal else "",
                kind,
                "0" if delisted_before_seal else "1",
            ]
        )
    return sorted(sealed)


def validate_k_rows(rows: list[list[str]], day: str) -> None:
    """Falla cerrado si una fila no es de la sesión pedida o la sesión no es anterior al sello."""
    if not is_pre_seal(day):
        raise SealViolation(f"sesión no permitida: {day}")
    for row in rows:
        if len(row) != len(K_FIELDS):
            raise ProviderError(f"fila con {len(row)} campos en {day}")
        if row[0] != day:
            raise SealViolation(f"fila de {row[0]!r} en la respuesta de {day}")
        if CODE_PATTERN.match(row[1]) is None:
            raise ProviderError(f"código inesperado {row[1]!r} en {day}")


def keep_factor_rows(rows: list[list[str]], day: str) -> list[list[str]]:
    """Conserva solo el factor hacia atrás (causal) y exige que la fecha sea la pedida."""
    if not is_pre_seal(day):
        raise SealViolation(f"sesión no permitida: {day}")
    kept = []
    for row in rows:
        if len(row) != len(FACTOR_FIELDS_UPSTREAM):
            raise ProviderError(f"factor con {len(row)} campos en {day}")
        if row[1] != day:
            raise SealViolation(f"factor de {row[1]!r} en la respuesta de {day}")
        kept.append([row[0], row[1], row[3]])
    return kept


def csv_bytes(header: list[str], rows: list[list[str]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def gzip_bytes(payload: bytes) -> bytes:
    """Comprime con fecha fija para que el mismo contenido dé siempre los mismos bytes."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as handle:
        handle.write(payload)
    return buffer.getvalue()


def k_path(raw_root: Path, day: str) -> Path:
    return raw_root / "daily_k" / day[:4] / f"{day}.csv.gz"


def factor_path(raw_root: Path, day: str) -> Path:
    return raw_root / "adjust_factor" / day[:4] / f"{day}.csv"


def china_date(now: dt.datetime | None = None) -> str:
    """Fecha natural en China, que es la que usa el proveedor para su tope diario."""
    now = now or dt.datetime.now(dt.UTC)
    return (now.astimezone(dt.UTC) + dt.timedelta(hours=8)).date().isoformat()


class Client:
    """Una única conexión con BaoStock con tiempos de espera, recuento y reconexión."""

    def __init__(self, recv_timeout: float, pause: float, daily_cap: int, usage_path: Path):
        import baostock
        import baostock.common.contants as constants
        import baostock.common.context as context
        import baostock.util.socketutil as socketutil

        self._bs = baostock
        self._constants = constants
        self._context = context
        self._recv_timeout = recv_timeout
        self._pause = pause
        self._daily_cap = daily_cap
        self._usage_path = usage_path
        self._usage: dict[str, int] = (
            json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
        )
        self.wire_bytes = 0
        self.wire_seconds = 0.0
        self.logged_in = False
        socketutil.send_msg = self._send

    def _send(self, message: str) -> str:
        """Sustituye al envío del paquete: este no tiene tiempos de espera ni detecta cortes."""
        connection = getattr(self._context, "default_socket", None)
        if connection is None:
            raise ConnectionError("sin conexión con el proveedor")
        connection.settimeout(self._recv_timeout)
        started = time.monotonic()
        connection.sendall((message + "\n").encode("utf-8"))
        received = bytearray()
        while not received.endswith(RESPONSE_END):
            block = connection.recv(65536)
            if not block:
                raise ConnectionError(f"conexión cerrada tras {len(received)} bytes")
            received += block
        self.wire_bytes += len(received)
        self.wire_seconds += time.monotonic() - started
        header_length = self._constants.MESSAGE_HEADER_LENGTH
        header = bytes(received[:header_length]).decode("utf-8")
        parts = header.split(self._constants.MESSAGE_SPLIT)
        if parts[1] in self._constants.COMPRESSED_MESSAGE_TYPE_TUPLE:
            body = bytes(received[header_length : header_length + int(parts[2])])
            return header + zlib.decompress(body).decode("utf-8")
        return bytes(received).decode("utf-8")

    def _count_request(self) -> None:
        today = china_date()
        while self._usage.get(today, 0) >= self._daily_cap:
            print(f"tope diario propio alcanzado ({self._daily_cap}); esperando", flush=True)
            time.sleep(900)
            today = china_date()
        self._usage = {today: self._usage.get(today, 0) + 1}
        if self._usage[today] % 50 == 0:
            write_json_atomic(self._usage_path, self._usage)

    def close(self) -> None:
        """Cierra la sesión avisando al proveedor si la conexión sigue viva."""
        if self.logged_in:
            try:
                self._bs.logout()
            except Exception as error:
                print(f"cierre de sesión sin respuesta: {error!r}", flush=True)
        connection = getattr(self._context, "default_socket", None)
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass
            self._context.default_socket = None
        self.logged_in = False
        write_json_atomic(self._usage_path, self._usage)

    def login(self) -> None:
        self._count_request()
        result = self._bs.login()
        if result.error_code == BLACKLIST_CODE:
            raise Blacklisted(result.error_msg)
        if result.error_code != "0":
            raise ProviderError(f"inicio de sesión: {result.error_code} {result.error_msg}")
        self.logged_in = True

    def query(self, name: str, **parameters: str) -> tuple[list[str], list[list[str]]]:
        """Ejecuta una consulta del paquete y devuelve (campos, filas) completas."""
        self._count_request()
        result = getattr(self._bs, name)(**parameters)
        if result.error_code == BLACKLIST_CODE:
            raise Blacklisted(result.error_msg)
        if result.error_code != "0":
            raise ProviderError(f"{name}{parameters}: {result.error_code} {result.error_msg}")
        rows = []
        while result.error_code == "0" and result.next():
            rows.append(result.get_row_data())
        if result.error_code != "0":
            raise ProviderError(f"{name}{parameters}: {result.error_code} {result.error_msg}")
        time.sleep(self._pause)
        return list(result.fields), rows

    def robust_query(
        self, name: str, attempts: int = 8, **parameters: str
    ) -> tuple[list[str], list[list[str]]]:
        """Consulta con reconexión y espera creciente; la lista de bloqueo corta el intento."""
        delay = 30.0
        for attempt in range(1, attempts + 1):
            try:
                if not self.logged_in:
                    self.login()
                return self.query(name, **parameters)
            except Blacklisted:
                raise
            except (OSError, ProviderError, ValueError, zlib.error) as error:
                print(f"fallo {attempt}/{attempts} en {name}{parameters}: {error!r}", flush=True)
                self.logged_in = False
                self.close()
                if attempt == attempts:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 900.0)
        raise AssertionError("inalcanzable")


def write_manifest(raw_root: Path, days: list[str], note: str) -> dict[str, Any]:
    """Inventario con SHA-256 de todo lo descargado hasta ahora."""
    files = sorted(
        path
        for path in raw_root.rglob("*")
        if path.is_file()
        and path.parent.name != "_state"
        and path.name not in {"MANIFEST.json", "SHA256SUMS"}
        and not path.name.endswith(".tmp")
    )
    entries = [
        {
            "path": path.relative_to(raw_root).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in files
    ]
    done = [day for day in days if k_path(raw_root, day).exists()]
    manifest = {
        "source": "BaoStock",
        "site": "https://www.baostock.com",
        "access_rules": RULES_URL,
        "license_note": "plataforma gratuita y sin registro según su página de presentación",
        "written_utc": utc_now_iso(),
        "seal_note": f"solo sesiones < {SEAL_ISO}; sin factor hacia delante ni nombres actuales",
        "sessions_expected": len(days),
        "sessions_downloaded": len(done),
        "first_session_downloaded": min(done) if done else None,
        "last_session_downloaded": max(done) if done else None,
        "complete": len(done) == len(days),
        "note": note,
        "files": entries,
        "total_bytes": sum(entry["bytes"] for entry in entries),
    }
    write_json_atomic(raw_root / "MANIFEST.json", manifest)
    write_text_atomic(
        raw_root / "SHA256SUMS",
        sha256sums_text((entry["sha256"], entry["path"]) for entry in entries),
    )
    return manifest


def load_calendar(client: Client, raw_root: Path, start: dt.date, end: dt.date) -> list[str]:
    """Calendario oficial de sesiones; se guarda para no volver a pedirlo al reanudar."""
    path = raw_root / "trade_dates.csv"
    if path.exists():
        with path.open(encoding="utf-8", newline="") as handle:
            rows = [row for row in csv.reader(handle)][1:]
    else:
        _, rows = client.robust_query(
            "query_trade_dates",
            start_date=FIRST_SESSION.isoformat(),
            end_date=LAST_ALLOWED_DATE.isoformat(),
        )
        if any(not is_pre_seal(row[0]) for row in rows):
            raise SealViolation("el calendario devuelto pasa del sello")
        write_bytes_atomic(path, csv_bytes(["calendar_date", "is_trading_day"], rows))
    return trading_days(rows, start, end)


def fetch_stock_basic(client: Client, raw_root: Path) -> None:
    path = raw_root / "stock_basic_sealed.csv"
    if path.exists():
        return
    fields, rows = client.robust_query("query_stock_basic")
    if fields != BASIC_FIELDS_UPSTREAM:
        raise ProviderError(f"campos inesperados en la ficha de valores: {fields}")
    write_bytes_atomic(path, csv_bytes(BASIC_FIELDS_KEPT, seal_stock_basic(rows)))


def fetch_day(client: Client, raw_root: Path, day: str) -> int:
    """Descarga una sesión (velas y factores) y devuelve cuántas filas de velas trajo."""
    target = k_path(raw_root, day)
    rows_written = -1
    if not target.exists():
        fields, rows = client.robust_query("query_daily_history_k_AStock", date=day)
        if rows and fields != K_FIELDS:
            raise ProviderError(f"campos inesperados en {day}: {fields}")
        validate_k_rows(rows, day)
        write_bytes_atomic(target, gzip_bytes(csv_bytes(K_FIELDS, sorted(rows))))
        rows_written = len(rows)
    factors = factor_path(raw_root, day)
    if not factors.exists():
        fields, rows = client.robust_query("query_daily_adjust_factor", date=day)
        if rows and fields != FACTOR_FIELDS_UPSTREAM:
            raise ProviderError(f"campos inesperados en factores de {day}: {fields}")
        write_bytes_atomic(
            factors, csv_bytes(FACTOR_FIELDS_KEPT, sorted(keep_factor_rows(rows, day)))
        )
    return rows_written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "baostock")
    parser.add_argument("--start", type=parse_iso_date, default=FIRST_SESSION)
    parser.add_argument("--end", type=parse_iso_date, default=LAST_ALLOWED_DATE)
    parser.add_argument("--order", choices=("newest", "oldest"), default="newest")
    parser.add_argument("--max-days", type=int, default=0, help="0 = todas las pendientes")
    parser.add_argument("--pause", type=float, default=0.3, help="segundos entre peticiones")
    parser.add_argument("--recv-timeout", type=float, default=240.0)
    parser.add_argument("--daily-request-cap", type=int, default=30000)
    parser.add_argument("--manifest-only", action="store_true")
    arguments = parser.parse_args(argv)

    raw_root = arguments.root / "raw"
    state_root = raw_root / "_state"
    state_root.mkdir(parents=True, exist_ok=True)
    stop = {"requested": False}

    def request_stop(_signal_number: int, _frame: object) -> None:
        stop["requested"] = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    client = Client(
        arguments.recv_timeout,
        arguments.pause,
        arguments.daily_request_cap,
        state_root / "requests_by_china_date.json",
    )
    status = "incompleta"
    days: list[str] = []
    try:
        days = load_calendar(client, raw_root, arguments.start, clamp_end_date(arguments.end))
        if arguments.manifest_only:
            manifest = write_manifest(raw_root, days, "inventario sin descarga")
            print(f"sesiones {manifest['sessions_downloaded']}/{len(days)}", flush=True)
            return 0
        fetch_stock_basic(client, raw_root)
        pending = [
            day
            for day in days
            if not (k_path(raw_root, day).exists() and factor_path(raw_root, day).exists())
        ]
        if arguments.order == "newest":
            pending.reverse()
        if arguments.max_days:
            pending = pending[: arguments.max_days]
        print(f"sesiones: {len(days)}; pendientes en esta ejecución: {len(pending)}", flush=True)
        started = time.monotonic()
        rows_total = 0
        for index, day in enumerate(pending, start=1):
            if stop["requested"]:
                print("parada pedida: se guarda lo hecho", flush=True)
                break
            rows_total += max(fetch_day(client, raw_root, day), 0)
            if index % 20 == 0 or index == len(pending):
                elapsed = time.monotonic() - started
                speed = client.wire_bytes / 1024 / max(client.wire_seconds, 1e-9)
                remaining = (len(pending) - index) * elapsed / index / 3600
                print(
                    f"{utc_now_iso()} {index}/{len(pending)} última {day} filas {rows_total} "
                    f"red {client.wire_bytes / 1e6:.1f} MB a {speed:.1f} KB/s "
                    f"resto estimado {remaining:.1f} h",
                    flush=True,
                )
        else:
            status = "tramo pedido completo"
    except Blacklisted as error:
        print(f"el proveedor ha bloqueado la dirección: {error}", file=sys.stderr, flush=True)
        write_json_atomic(
            state_root / "blacklisted.json", {"utc": utc_now_iso(), "msg": str(error)}
        )
        return EXIT_BLACKLISTED
    finally:
        client.close()
        if days and not arguments.manifest_only:
            manifest = write_manifest(raw_root, days, status)
            print(
                f"manifiesto: {manifest['sessions_downloaded']}/{len(days)} sesiones, "
                f"{manifest['total_bytes']} bytes",
                flush=True,
            )
    complete = all(
        k_path(raw_root, day).exists() and factor_path(raw_root, day).exists() for day in days
    )
    return 0 if complete else EXIT_INCOMPLETE


if __name__ == "__main__":
    raise SystemExit(main())
