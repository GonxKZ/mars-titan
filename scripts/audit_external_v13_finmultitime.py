"""Auditoría de FinMultiTime: índices derivados de noticias, tablas y series (solo < 2024).

Lee los ZIP crudos sin extraerlos a disco. El sello se aplica al leer cada registro: lo que no
tiene una fecha legible anterior a 2024-01-01 se descarta sin contarlo ni mostrarlo, y los
mensajes de error nunca incluyen contenido de los registros.

Etapas (cada una escribe en ``<root>/derived`` o ``<root>/audit``):
    scan      índices por noticia (US y CN), por informe financiero y por serie de precios
    identity  SHA-256 de cada fichero interno frente a las fuentes que declara el conjunto preparado
    report    cobertura frente al universo, solape con el lago de noticias y calidad de fechas

Uso:
    python scripts/audit_external_v13_finmultitime.py scan|identity|report [--root DIR]
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    SEAL_DAY_INT,
    SEAL_ISO,
    SealViolation,
    day_int,
    parse_iso_date,
    utc_now_iso,
    write_json_atomic,
)

STATE_ROOT = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_PANELS = STATE_ROOT / "dataset_v13_launch" / "panels"
DEFAULT_LAKE = STATE_ROOT / "multiframe_market_lake_v10" / "financial_news"
DEFAULT_PREPARED = Path(
    "/home/gonzalo/.local/state/mars-titan/history-2000-20261007/materialization/"
    "prepared-v3.1/prepared"
)
ZIP_US_NEWS = "text/sp500_news.zip"
ZIP_CN_NEWS = "text/hs300news_summary.zip"
ZIP_US_TABLES = "table/SP500_tabular.zip"
ZIP_CN_TABLES = "table/hs300_tabular.zip"
ZIP_US_SERIES = "time_series/S&P500_time_series.zip"
ZIP_CN_SERIES = "time_series/HS300_time_series.zip"

_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}")
_ISO_SECOND = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
_COMPACT_DAY = re.compile(r"^\d{8}$")
_TITLE_WORD = re.compile(r"[a-z]{4,}")
_NOT_ALNUM = re.compile(r"[^a-z0-9]+")
_YEAR = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_FILING = re.compile(rb'"filing_date":\s*"(\d{4}-\d{2}-\d{2})",\s*"form":\s*"([^"]{1,12})"')
_BARE_NAN = re.compile(r"\bnan\b")
_STOPWORDS = frozenset(
    "with from that this have will your what when than into more over after here were been "
    "says stock stocks shares share should could would about these those their there which "
    "while still just most best week year today".split()
)


def normalize_title(title: str) -> str:
    """Título en minúsculas y solo con letras y cifras, para comparar entre fuentes."""
    return _NOT_ALNUM.sub(" ", title.lower()).strip()


def title_body_overlap(title: str, body: str) -> tuple[int, float]:
    """Cuenta las palabras significativas del título y qué parte aparece en el cuerpo.

    Un artículo real casi siempre repite palabras de su título; un valor cercano a cero en un
    título con varias palabras indica que el texto no corresponde a ese titular.
    """
    words = {word for word in _TITLE_WORD.findall(title.lower()) if word not in _STOPWORDS}
    if len(words) < 3:
        return len(words), float("nan")
    haystack = body[:8000].lower()
    hits = sum(1 for word in words if word in haystack)
    return len(words), hits / len(words)


def max_year_mentioned(text: str) -> int:
    """Mayor año (1980-2039) citado al principio del texto; 0 si no cita ninguno."""
    years = _YEAR.findall(text[:4000])
    return max((int(year) for year in years), default=0)


def pre_seal_day(text: object) -> str | None:
    """Devuelve ``AAAA-MM-DD`` si el texto empieza por una fecha anterior al sello."""
    if not isinstance(text, str) or _ISO_DAY.match(text) is None:
        return None
    day = text[:10]
    return day if day < SEAL_ISO else None


def cn_ticker(code: str) -> str:
    """Código chino con el sufijo del universo del proyecto (``.SS`` para Shanghái)."""
    number, _, market = code.partition(".")
    return f"{number}.SS" if market in {"SH", "SS"} else f"{number}.{market}"


def member_text_name(raw_name: str) -> str:
    """Nombre legible de un fichero interno cuyo nombre se guardó en GBK sin marcar."""
    try:
        return raw_name.encode("cp437").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return raw_name


def stable_hash(text: str) -> int:
    """Entero de 63 bits estable entre ejecuciones (no usa el hash aleatorio de Python)."""
    digest = hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1


def session_index_after(epochs: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Primera sesión estrictamente posterior a cada día (regla prudente para fechas sin hora)."""
    return np.searchsorted(epochs, days, side="right")


def session_index_on_or_after(epochs: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Primera sesión igual o posterior a cada día."""
    return np.searchsorted(epochs, days, side="left")


def _url_host(url: object) -> str:
    if not isinstance(url, str):
        return ""
    match = re.match(r"^https?://([^/]+)", url)
    return match.group(1).lower() if match else ""


def scan_us_news(task: tuple[str, list[str]]) -> pa.Table:
    """Índice de las noticias US anteriores al sello de un grupo de ficheros internos."""
    zip_path, members = task
    columns: dict[str, list[Any]] = {
        name: []
        for name in (
            "ticker symbol_ok date title url_host url_hash title_len body_len title_words "
            "overlap body_max_year"
        ).split()
    }
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            ticker = member.rsplit("/", 1)[-1].removesuffix(".jsonl")
            with archive.open(member) as handle:
                for line in io.TextIOWrapper(handle, encoding="utf-8", errors="replace"):
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    day = pre_seal_day(record.get("Date"))
                    if day is None:
                        continue
                    title = record.get("Article_title")
                    title = title if isinstance(title, str) else ""
                    body = record.get("Article")
                    body = body if isinstance(body, str) else ""
                    words, overlap = title_body_overlap(title, body)
                    url = record.get("Url")
                    columns["ticker"].append(ticker)
                    columns["symbol_ok"].append(record.get("Stock_symbol") == ticker)
                    columns["date"].append(day)
                    columns["title"].append(title[:200])
                    columns["url_host"].append(_url_host(url))
                    columns["url_hash"].append(stable_hash(url) if isinstance(url, str) else 0)
                    columns["title_len"].append(len(title))
                    columns["body_len"].append(len(body))
                    columns["title_words"].append(words)
                    columns["overlap"].append(overlap)
                    columns["body_max_year"].append(max_year_mentioned(body))
    return pa.table(
        {
            "ticker": pa.array(columns["ticker"], pa.string()),
            "symbol_ok": pa.array(columns["symbol_ok"], pa.bool_()),
            "date": pa.array(columns["date"], pa.string()),
            "title": pa.array(columns["title"], pa.string()),
            "url_host": pa.array(columns["url_host"], pa.string()),
            "url_hash": pa.array(columns["url_hash"], pa.int64()),
            "title_len": pa.array(columns["title_len"], pa.int32()),
            "body_len": pa.array(columns["body_len"], pa.int32()),
            "title_words": pa.array(columns["title_words"], pa.int16()),
            "overlap": pa.array(columns["overlap"], pa.float32()),
            "body_max_year": pa.array(columns["body_max_year"], pa.int16()),
        }
    )


def scan_cn_news(task: tuple[str, list[str]]) -> pa.Table:
    """Índice de las noticias CN anteriores al sello de un grupo de ficheros internos."""
    zip_path, members = task
    columns: dict[str, list[Any]] = {
        name: [] for name in "ticker datetime has_time title summary_len summary_hash".split()
    }
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            stem = member_text_name(member).rsplit("/", 1)[-1].removesuffix(".jsonl")
            ticker = cn_ticker(stem.split("_", 1)[0])
            with archive.open(member) as handle:
                for line in io.TextIOWrapper(handle, encoding="utf-8", errors="replace"):
                    try:
                        record = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(record, dict):
                        continue
                    stamp = record.get("datetime")
                    if pre_seal_day(stamp) is None:
                        continue
                    title = record.get("title")
                    summary = record.get("summary")
                    summary = summary if isinstance(summary, str) else ""
                    columns["ticker"].append(ticker)
                    columns["datetime"].append(stamp[:19])
                    columns["has_time"].append(_ISO_SECOND.match(stamp) is not None)
                    columns["title"].append(title[:200] if isinstance(title, str) else None)
                    columns["summary_len"].append(len(summary))
                    columns["summary_hash"].append(stable_hash(summary))
    return pa.table(
        {
            "ticker": pa.array(columns["ticker"], pa.string()),
            "datetime": pa.array(columns["datetime"], pa.string()),
            "has_time": pa.array(columns["has_time"], pa.bool_()),
            "title": pa.array(columns["title"], pa.string()),
            "summary_len": pa.array(columns["summary_len"], pa.int32()),
            "summary_hash": pa.array(columns["summary_hash"], pa.int64()),
        }
    )


def scan_us_tables(task: tuple[str, list[str]]) -> pa.Table:
    """Informes SEC anteriores al sello por fichero: recuento, fechas extremas y tipos."""
    zip_path, members = task
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            _, ticker, statement = member.split("/")
            filings = []
            with archive.open(member) as handle:
                tail = b""
                while block := handle.read(1 << 22):
                    data = tail + block
                    filings.extend(_FILING.findall(data))
                    tail = data[-200:]
            kept = sorted(
                {(day.decode(), form.decode()) for day, form in filings if day.decode() < SEAL_ISO}
            )
            forms = Counter(form for _, form in kept)
            rows.append(
                {
                    "ticker": ticker.upper(),
                    "statement": statement.removesuffix(".json"),
                    "filings_pre2024": len(kept),
                    "first_filing": kept[0][0] if kept else None,
                    "last_filing": kept[-1][0] if kept else None,
                    "forms": json.dumps(dict(sorted(forms.items()))),
                }
            )
    return pa.Table.from_pylist(rows)


def _parse_cn_rows(payload: bytes) -> list[dict[str, Any]]:
    """Filas de un estado financiero chino guardado como lista de diccionarios en texto."""
    try:
        items = json.loads(payload.decode("utf-8", "replace"))
    except ValueError:
        return []
    rows = []
    for item in items if isinstance(items, list) else []:
        try:
            row = ast.literal_eval(_BARE_NAN.sub("None", item)) if isinstance(item, str) else item
        except (ValueError, SyntaxError):
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _compact_pre_seal(value: object) -> str | None:
    text = str(value) if value is not None else ""
    if _COMPACT_DAY.match(text) is None:
        return None
    iso = f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return iso if iso < SEAL_ISO else None


def statutory_availability(period_end: str) -> str | None:
    """Primer día en que un estado financiero chino es público con seguridad.

    Estas tablas solo traen el cierre del periodo, no la fecha de anuncio. Se usa el plazo
    legal de publicación (30 de abril, 31 de agosto, 31 de octubre y 30 de abril del año
    siguiente) y se devuelve el día siguiente; un cierre que no es fin de trimestre no se fecha.
    """
    if _COMPACT_DAY.match(period_end) is None:
        return None
    year = int(period_end[:4])
    return {
        "0331": f"{year}-05-01",
        "0630": f"{year}-09-01",
        "0930": f"{year}-11-01",
        "1231": f"{year + 1}-05-01",
    }.get(period_end[4:])


def scan_cn_tables(task: tuple[str, list[str]]) -> pa.Table:
    """Estados financieros chinos que eran públicos antes del sello según el plazo legal."""
    zip_path, members = task
    out = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            _, code, statement = member.split("/")
            kept = []
            with_announcement = 0
            for row in _parse_cn_rows(archive.read(member)):
                period = str(row.get("end_date") or "")
                available = statutory_availability(period)
                if available is None or available >= SEAL_ISO:
                    continue
                kept.append((f"{period[:4]}-{period[4:6]}-{period[6:8]}", available))
                with_announcement += _compact_pre_seal(row.get("ann_date")) is not None
            out.append(
                {
                    "ticker": cn_ticker(code),
                    "statement": statement.removesuffix(".jsonl"),
                    "rows_pre2024": len(kept),
                    "first_period": min((row[0] for row in kept), default=None),
                    "last_period": max((row[0] for row in kept), default=None),
                    "first_available": min((row[1] for row in kept), default=None),
                    "last_available": max((row[1] for row in kept), default=None),
                    "rows_with_announcement_date": with_announcement,
                }
            )
    return pa.Table.from_pylist(out)


def scan_series(task: tuple[str, list[str]]) -> pa.Table:
    """Series de precios: filas anteriores al sello, fechas extremas y cabecera."""
    zip_path, members = task
    out = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            stem = member.rsplit("/", 1)[-1].removesuffix(".csv")
            count = 0
            first = last = None
            splits = dividends = 0
            with archive.open(member) as handle:
                reader = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
                header = reader.readline().strip()
                for line in reader:
                    day = pre_seal_day(line)
                    if day is None:
                        continue
                    count += 1
                    first = day if first is None or day < first else first
                    last = day if last is None or day > last else last
                    cells = line.rstrip("\n").split(",")
                    if len(cells) >= 8:
                        dividends += cells[6] not in {"0.0", "0", ""}
                        splits += cells[7] not in {"0.0", "0", ""}
            out.append(
                {
                    "member": stem,
                    "header": header,
                    "rows_pre2024": count,
                    "first_date": first,
                    "last_date": last,
                    "dividend_rows": dividends,
                    "split_rows": splits,
                }
            )
    return pa.Table.from_pylist(out)


def hash_members(task: tuple[str, list[str]]) -> list[tuple[str, str]]:
    """SHA-256 del contenido de cada fichero interno (no se interpreta el contenido)."""
    zip_path, members = task
    out = []
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            digest = hashlib.sha256()
            with archive.open(member) as handle:
                while block := handle.read(1 << 20):
                    digest.update(block)
            out.append((member, digest.hexdigest()))
    return out


def _file_members(zip_path: Path) -> list[zipfile.ZipInfo]:
    with zipfile.ZipFile(zip_path) as archive:
        return [info for info in archive.infolist() if not info.is_dir()]


def _balanced_tasks(zip_path: Path, groups: int) -> list[tuple[str, list[str]]]:
    """Reparte los ficheros internos en grupos de tamaño parecido (los mayores primero)."""
    buckets: list[list[str]] = [[] for _ in range(groups)]
    loads = [0] * groups
    for info in sorted(_file_members(zip_path), key=lambda item: -item.file_size):
        target = loads.index(min(loads))
        buckets[target].append(info.filename)
        loads[target] += info.file_size
    return [(str(zip_path), bucket) for bucket in buckets if bucket]


def _run_scan(function: Any, zip_path: Path, output: Path, workers: int, sort_by: str) -> int:
    tasks = _balanced_tasks(zip_path, workers * 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tables = [table for table in pool.map(function, tasks) if table.num_rows]
    table = pa.concat_tables(tables).sort_by(sort_by)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output, compression="zstd")
    return table.num_rows


def stage_scan(root: Path, workers: int) -> dict[str, int]:
    raw = root / "raw"
    derived = root / "derived"
    counts = {
        "us_news_rows": _run_scan(
            scan_us_news, raw / ZIP_US_NEWS, derived / "us_news_index.parquet", workers, "ticker"
        ),
        "cn_news_rows": _run_scan(
            scan_cn_news, raw / ZIP_CN_NEWS, derived / "cn_news_index.parquet", workers, "ticker"
        ),
        "us_table_files": _run_scan(
            scan_us_tables,
            raw / ZIP_US_TABLES,
            derived / "us_tables_index.parquet",
            workers,
            "ticker",
        ),
        "cn_table_files": _run_scan(
            scan_cn_tables,
            raw / ZIP_CN_TABLES,
            derived / "cn_tables_index.parquet",
            workers,
            "ticker",
        ),
        "us_series_files": _run_scan(
            scan_series, raw / ZIP_US_SERIES, derived / "us_series_index.parquet", workers, "member"
        ),
        "cn_series_files": _run_scan(
            scan_series, raw / ZIP_CN_SERIES, derived / "cn_series_index.parquet", workers, "member"
        ),
    }
    for name, column in (("us_news_index", "date"), ("cn_news_index", "datetime")):
        latest = pq.read_table(derived / f"{name}.parquet", columns=[column]).column(column)
        if latest.num_chunks and str(pa.compute.max(latest).as_py())[:10] >= SEAL_ISO:
            raise SealViolation(f"{name} contiene fechas no permitidas")
    write_json_atomic(derived / "SCAN_SUMMARY.json", {"written_utc": utc_now_iso(), **counts})
    return counts


def _source_key(path: str) -> str | None:
    """Clave común entre una fuente declarada por el conjunto preparado y un fichero interno."""
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] in {"text", "table", "time_series"}:
        parts = parts[1:]
    if not parts:
        return None
    if parts[0] == "hs300news_summary":
        return f"hs300news_summary/{parts[-1].split('_', 1)[0]}"
    return "/".join(parts)


def stage_identity(root: Path, prepared: Path, workers: int) -> dict[str, Any]:
    """Compara byte a byte (por SHA-256) FinMultiTime con las fuentes del conjunto preparado."""
    raw = root / "raw"
    declared: dict[str, str] = {}
    tickers_with_manifest = 0
    for market in ("US", "CN"):
        for folder in sorted((prepared / market).iterdir()):
            if "holdout_2024" in folder.name:
                continue
            manifest_path = folder / "manifest.json"
            if not manifest_path.is_file():
                continue
            tickers_with_manifest += 1
            sources = json.loads(manifest_path.read_text(encoding="utf-8")).get("sources", {})
            for path, digest in sources.items():
                key = _source_key(path)
                if key is not None:
                    declared[key] = digest
    downloaded: dict[str, str] = {}
    for relative in (
        ZIP_US_NEWS,
        ZIP_CN_NEWS,
        ZIP_US_TABLES,
        ZIP_CN_TABLES,
        ZIP_US_SERIES,
        ZIP_CN_SERIES,
    ):
        tasks = _balanced_tasks(raw / relative, workers * 4)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for chunk in pool.map(hash_members, tasks):
                for member, digest in chunk:
                    key = _source_key(member_text_name(member))
                    if key is not None:
                        downloaded[key] = digest
    by_kind: dict[str, Counter[str]] = {}
    different: list[str] = []
    for key, digest in sorted(declared.items()):
        kind = key.split("/", 1)[0]
        counter = by_kind.setdefault(kind, Counter())
        if key not in downloaded:
            counter["declared_but_not_in_download"] += 1
        elif downloaded[key] == digest:
            counter["identical"] += 1
        else:
            counter["different"] += 1
            different.append(key)
    for key in downloaded:
        if key not in declared:
            by_kind.setdefault(key.split("/", 1)[0], Counter())["in_download_only"] += 1
    result = {
        "written_utc": utc_now_iso(),
        "prepared_root": str(prepared),
        "tickers_with_manifest": tickers_with_manifest,
        "declared_sources": len(declared),
        "downloaded_members": len(downloaded),
        "by_kind": {kind: dict(counter) for kind, counter in sorted(by_kind.items())},
        "different_examples": different[:50],
    }
    write_json_atomic(root / "audit" / "identity_vs_prepared.json", result)
    return result


def load_panel(folder: Path) -> dict[str, Any]:
    """Universo, calendario y días-acción activos del panel; falla si pasa del sello."""
    tickers = json.loads((folder / "tickers.json").read_text(encoding="utf-8"))
    epochs = np.load(folder / "session_epochs.npy").astype(np.int64)
    if int(epochs.max()) >= SEAL_DAY_INT:
        raise SealViolation(f"el panel de {folder} contiene sesiones no permitidas")
    active = np.load(folder / "active_mask.npy", mmap_mode="r")
    return {
        "tickers": tickers,
        "index": {ticker: position for position, ticker in enumerate(tickers)},
        "epochs": epochs,
        "active": np.asarray(active).astype(bool),
        "years": np.array([(dt.date(1970, 1, 1) + dt.timedelta(days=int(e))).year for e in epochs]),
    }


def iso_to_day_ints(values: list[str]) -> np.ndarray:
    cache: dict[str, int] = {}
    out = np.empty(len(values), dtype=np.int64)
    for position, value in enumerate(values):
        day = value[:10]
        if day not in cache:
            cache[day] = day_int(parse_iso_date(day))
        out[position] = cache[day]
    if out.size and int(out.max()) >= SEAL_DAY_INT:
        raise SealViolation("fecha no permitida al calcular cobertura")
    return out


def coverage_matrix(
    panel: dict[str, Any], tickers: list[str], days: list[str], *, strictly_after: bool
) -> np.ndarray:
    """Matriz sesión x valor con los días-acción que reciben al menos una noticia."""
    matrix = np.zeros(panel["active"].shape, dtype=bool)
    if not tickers:
        return matrix
    columns = np.array([panel["index"].get(ticker, -1) for ticker in tickers], dtype=np.int64)
    day_ints = iso_to_day_ints(days)
    finder = session_index_after if strictly_after else session_index_on_or_after
    rows = finder(panel["epochs"], day_ints)
    keep = (columns >= 0) & (rows < len(panel["epochs"]))
    matrix[rows[keep], columns[keep]] = True
    return matrix


def coverage_summary(panel: dict[str, Any], named: dict[str, np.ndarray]) -> dict[str, Any]:
    """Porcentaje de días-acción activos cubiertos por cada fuente, total y por año."""
    active = panel["active"]
    total = int(active.sum())
    summary: dict[str, Any] = {"active_stock_days": total, "sources": {}, "by_year": {}}
    for name, matrix in named.items():
        covered = int((matrix & active).sum())
        summary["sources"][name] = {"stock_days": covered, "share": covered / total}
    for year in sorted(set(panel["years"].tolist())):
        rows = panel["years"] == year
        base = int(active[rows].sum())
        if base == 0:
            continue
        summary["by_year"][str(year)] = {
            "active_stock_days": base,
            **{
                name: round(float((matrix[rows] & active[rows]).sum()) / base, 6)
                for name, matrix in named.items()
            },
        }
    return summary


def _query(connection: Any, sql: str) -> list[dict[str, Any]]:
    cursor = connection.execute(sql)
    names = [item[0] for item in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


NORMALIZED = "trim(regexp_replace(lower(left(title, 200)), '[^a-z0-9]+', ' ', 'g'))"


def report_us(connection: Any, root: Path, panel: dict[str, Any], lake: Path) -> dict[str, Any]:
    derived = root / "derived"
    connection.execute(
        "CREATE OR REPLACE TABLE uni AS SELECT unnest(?) AS ticker", [panel["tickers"]]
    )
    connection.execute(
        f"""CREATE OR REPLACE TABLE fmt AS
        SELECT *, {NORMALIZED} AS title_norm, ticker IN (SELECT ticker FROM uni) AS in_universe
        FROM read_parquet('{derived / "us_news_index.parquet"}') WHERE date < '{SEAL_ISO}'"""
    )
    out: dict[str, Any] = {}
    out["totals"] = _query(
        connection,
        """SELECT count(*) AS news_rows, count(DISTINCT ticker) AS tickers,
        sum(in_universe::INT) AS rows_in_universe,
        count(DISTINCT CASE WHEN in_universe THEN ticker END) AS universe_tickers_with_news,
        min(date) AS first_date, max(date) AS last_date,
        avg(symbol_ok::INT) AS share_symbol_field_matches_file,
        avg((body_len = 0)::INT) AS share_empty_body,
        avg((title_len = 0)::INT) AS share_empty_title FROM fmt""",
    )[0]
    out["by_year"] = _query(
        connection,
        """SELECT left(date, 4) AS year, count(*) AS news_rows,
        sum(in_universe::INT) AS rows_in_universe,
        count(DISTINCT CASE WHEN in_universe THEN ticker END) AS universe_tickers,
        count(DISTINCT CASE WHEN in_universe THEN ticker || date END) AS universe_ticker_days
        FROM fmt GROUP BY 1 ORDER BY 1""",
    )
    out["hosts"] = _query(
        connection,
        "SELECT url_host, count(*) AS news_rows FROM fmt GROUP BY 1 ORDER BY 2 DESC LIMIT 8",
    )
    out["duplicates"] = _query(
        connection,
        """WITH keyed AS (SELECT ticker, date, title_norm, count(*) AS copies
                          FROM fmt GROUP BY ALL),
        spread AS (SELECT date, title_norm, count(DISTINCT ticker) AS tickers, sum(copies) AS n
                   FROM keyed GROUP BY ALL)
        SELECT (SELECT sum(copies - 1) FROM keyed) AS exact_repeats_same_ticker_day_title,
        (SELECT count(*) FROM keyed) AS distinct_ticker_day_title,
        (SELECT sum(n) FROM spread WHERE tickers >= 5) AS rows_whose_title_day_spans_5plus_tickers,
        (SELECT sum(n) FROM spread WHERE tickers >= 20)
            AS rows_whose_title_day_spans_20plus_tickers,
        (SELECT max(tickers) FROM spread) AS max_tickers_for_one_title_day""",
    )[0]
    out["text_matches_title"] = _query(
        connection,
        """SELECT left(date, 4) AS year, count(*) AS judged_rows,
        avg((overlap < 0.2)::INT) AS share_overlap_below_20pct,
        avg((overlap >= 0.6)::INT) AS share_overlap_60pct_or_more, avg(overlap) AS mean_overlap
        FROM fmt WHERE title_words >= 3 AND body_len > 0 AND NOT isnan(overlap)
        GROUP BY ROLLUP (1) ORDER BY 1 NULLS FIRST""",
    )
    out["years_cited_in_text"] = _query(
        connection,
        """SELECT left(date, 4) AS year, count(*) AS rows_citing_a_year,
        avg((body_max_year > CAST(left(date, 4) AS INT) + 1)::INT) AS share_citing_later_year,
        avg((body_max_year < CAST(left(date, 4) AS INT) - 1)::INT) AS share_only_older_years
        FROM fmt WHERE body_max_year > 0 GROUP BY ROLLUP (1) ORDER BY 1 NULLS FIRST""",
    )
    out["rows_per_ticker_day"] = _query(
        connection,
        """WITH pairs AS (SELECT ticker, date, count(*) AS n FROM fmt
                         WHERE in_universe GROUP BY ALL)
        SELECT count(*) AS ticker_days, avg(n) AS mean_rows, median(n) AS median_rows,
        quantile_cont(n, 0.9) AS p90_rows, max(n) AS max_rows FROM pairs""",
    )[0]

    audit_dir = root / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    judged = "title_words >= 3 AND body_len > 0 AND NOT isnan(overlap)"
    connection.execute(
        f"""COPY (SELECT ticker, any_value(in_universe) AS in_universe, count(*) AS news_rows,
        count(DISTINCT date) AS days_with_news, min(date) AS first_date, max(date) AS last_date,
        sum(({judged})::INT) AS judged_rows,
        avg(CASE WHEN {judged} THEN (overlap < 0.2)::INT END) AS share_text_not_matching_title,
        avg(CASE WHEN {judged} THEN overlap END) AS mean_overlap
        FROM fmt GROUP BY ticker ORDER BY ticker)
        TO '{audit_dir / "us_ticker_news_quality.csv"}' (HEADER, DELIMITER ',')"""
    )
    out["misaligned_text_block"] = _query(
        connection,
        f"""WITH per AS (SELECT ticker, avg((overlap < 0.2)::INT) AS low FROM fmt
                        WHERE {judged} GROUP BY 1 HAVING count(*) >= 30),
        bad AS (SELECT ticker FROM per WHERE low > 0.3),
        rows_bad AS (SELECT * FROM fmt WHERE ticker IN (SELECT ticker FROM bad)),
        later AS (SELECT body_max_year > CAST(left(date, 4) AS INT) + 1 AS cites_later,
                         ticker IN (SELECT ticker FROM bad) AS in_block, overlap
                  FROM fmt WHERE body_max_year > 0 AND {judged})
        SELECT (SELECT count(*) FROM bad) AS tickers,
        (SELECT min(ticker) FROM bad) AS first_ticker, (SELECT max(ticker) FROM bad) AS last_ticker,
        (SELECT count(*) FROM per WHERE ticker <= (SELECT max(ticker) FROM bad))
            AS judged_tickers_up_to_last_one,
        (SELECT count(*) FROM rows_bad) AS news_rows,
        (SELECT sum(in_universe::INT) FROM rows_bad) AS news_rows_in_universe,
        (SELECT avg((overlap < 0.2)::INT) FROM rows_bad WHERE {judged})
            AS share_text_not_matching_title,
        (SELECT avg(cites_later::INT) FROM later WHERE in_block AND overlap < 0.2)
            AS wrong_text_citing_a_year_2plus_later,
        (SELECT avg(cites_later::INT) FROM later WHERE NOT in_block AND overlap >= 0.6)
            AS well_matched_text_citing_a_year_2plus_later""",
    )[0]

    files = sorted(
        str(path)
        for path in (lake / "US" / "fnspid_news").glob("*.parquet")
        if re.fullmatch(r"(19|20)\d\d", path.stem) and int(path.stem) <= 2023
    )
    connection.execute(
        f"""CREATE OR REPLACE TABLE lake AS
        SELECT ticker, CAST(timestamp_utc AS DATE) AS day_utc, effective_session_date,
        session_bucket, {NORMALIZED} AS title_norm,
        ticker IN (SELECT ticker FROM uni) AS in_universe
        FROM read_parquet({files!r})
        WHERE timestamp_utc < TIMESTAMP '{SEAL_ISO}' AND effective_session_date < '{SEAL_ISO}'"""
    )
    out["lake_fnspid"] = _query(
        connection,
        """SELECT count(*) AS news_rows, count(DISTINCT ticker) AS tickers,
        sum(in_universe::INT) AS rows_in_universe,
        count(DISTINCT CASE WHEN in_universe THEN ticker END) AS universe_tickers_with_news,
        min(day_utc)::VARCHAR AS first_date, max(day_utc)::VARCHAR AS last_date FROM lake""",
    )[0]
    out["lake_fnspid_time_quality"] = _query(
        connection,
        "SELECT session_bucket, count(*) AS news_rows FROM lake GROUP BY 1 ORDER BY 2 DESC",
    )
    out["overlap_with_lake"] = _query(
        connection,
        """WITH f AS (SELECT DISTINCT ticker, CAST(date AS DATE) AS day, title_norm FROM fmt
                     WHERE in_universe AND title_norm <> ''),
        l AS (SELECT DISTINCT ticker, day_utc, title_norm FROM lake
              WHERE in_universe AND title_norm <> ''),
        lt AS (SELECT DISTINCT ticker, title_norm FROM l),
        ft AS (SELECT DISTINCT ticker, title_norm FROM f),
        titles AS (SELECT DISTINCT title_norm FROM lake)
        SELECT (SELECT count(*) FROM f) AS finmultitime_distinct_items,
        (SELECT count(*) FROM l) AS lake_distinct_items,
        (SELECT count(*) FROM f JOIN l ON f.ticker = l.ticker AND f.title_norm = l.title_norm
            AND f.day = l.day_utc) AS same_ticker_title_and_day,
        (SELECT count(*) FROM f SEMI JOIN lt USING (ticker, title_norm))
            AS same_ticker_title_any_day,
        (SELECT count(*) FROM f SEMI JOIN titles USING (title_norm)) AS same_title_any_ticker,
        (SELECT count(*) FROM l SEMI JOIN ft USING (ticker, title_norm))
            AS lake_items_found_in_finmultitime""",
    )[0]
    out["day_gap_when_title_matches"] = _query(
        connection,
        """WITH f AS (SELECT DISTINCT ticker, CAST(date AS DATE) AS day, title_norm FROM fmt
                     WHERE in_universe AND title_norm <> ''),
        l AS (SELECT ticker, title_norm, min(day_utc) AS first_day, max(day_utc) AS last_day
              FROM lake WHERE in_universe AND title_norm <> '' GROUP BY ALL),
        gap AS (SELECT CASE WHEN f.day BETWEEN l.first_day AND l.last_day THEN 0
                            WHEN f.day < l.first_day THEN date_diff('day', l.first_day, f.day)
                            ELSE date_diff('day', l.last_day, f.day) END AS days
                FROM f JOIN l USING (ticker, title_norm))
        SELECT CASE WHEN days = 0 THEN '0' WHEN days BETWEEN -1 AND 1 THEN '+-1'
                    WHEN days < -1 THEN 'finmultitime earlier by 2+'
                    ELSE 'finmultitime later by 2+' END
               AS gap, count(*) AS items FROM gap GROUP BY 1 ORDER BY 2 DESC""",
    )

    fmt_pairs = connection.execute(
        "SELECT DISTINCT ticker, date FROM fmt WHERE in_universe"
    ).fetchall()
    lake_pairs = connection.execute(
        "SELECT DISTINCT ticker, effective_session_date FROM lake WHERE in_universe"
    ).fetchall()
    lake_raw_pairs = connection.execute(
        "SELECT DISTINCT ticker, day_utc::VARCHAR FROM lake WHERE in_universe"
    ).fetchall()
    transcripts_path = lake / "US" / "earnings_transcripts" / "sp500_earnings_transcripts.parquet"
    transcripts = connection.execute(
        f"""SELECT DISTINCT ticker, effective_session_date
        FROM read_parquet('{transcripts_path}')
        WHERE effective_session_date < '{SEAL_ISO}' AND timestamp_utc < TIMESTAMP '{SEAL_ISO}'
        AND ticker IN (SELECT ticker FROM uni)"""
    ).fetchall()

    def matrix(pairs: list[tuple[str, str]], strictly_after: bool) -> np.ndarray:
        return coverage_matrix(
            panel, [p[0] for p in pairs], [p[1] for p in pairs], strictly_after=strictly_after
        )

    lake_matrix = matrix(lake_pairs, False)
    lake_same_rule = matrix(lake_raw_pairs, True)
    fmt_next = matrix(fmt_pairs, True)
    out["coverage"] = coverage_summary(
        panel,
        {
            "lake_fnspid_own_rule": lake_matrix,
            "lake_earnings_transcripts": matrix(transcripts, False),
            "lake_fnspid_next_session_rule": lake_same_rule,
            "finmultitime_next_session_rule": fmt_next,
            "union_lake_and_finmultitime_next_session_rule": lake_same_rule | fmt_next,
            "finmultitime_only_not_in_lake_next_session_rule": fmt_next & ~lake_same_rule,
        },
    )
    out["raw_ticker_day_pairs"] = {
        "finmultitime": len(fmt_pairs),
        "lake_fnspid": len(lake_raw_pairs),
        "both": len(set(fmt_pairs) & set(lake_raw_pairs)),
    }
    return out


def report_cn(connection: Any, root: Path, panel: dict[str, Any], lake: Path) -> dict[str, Any]:
    derived = root / "derived"
    connection.execute(
        "CREATE OR REPLACE TABLE uni AS SELECT unnest(?) AS ticker", [panel["tickers"]]
    )
    connection.execute(
        f"""CREATE OR REPLACE TABLE raw_cn AS
        SELECT *, ticker IN (SELECT ticker FROM uni) AS in_universe
        FROM read_parquet('{derived / "cn_news_index.parquet"}') WHERE datetime < '{SEAL_ISO}'"""
    )
    connection.execute(
        """CREATE OR REPLACE TABLE cn AS
        SELECT ticker, datetime, summary_hash, any_value(title) AS title,
        any_value(has_time) AS has_time,
        any_value(summary_len) AS summary_len, any_value(in_universe) AS in_universe,
        count(*) AS copies
        FROM raw_cn GROUP BY ticker, datetime, summary_hash"""
    )
    out: dict[str, Any] = {}
    out["totals"] = _query(
        connection,
        """SELECT (SELECT count(*) FROM raw_cn) AS news_rows_before_dedup, count(*) AS news_rows,
        count(DISTINCT ticker) AS tickers, sum(in_universe::INT) AS rows_in_universe,
        count(DISTINCT CASE WHEN in_universe THEN ticker END) AS universe_tickers_with_news,
        min(datetime) AS first_stamp, max(datetime) AS last_stamp,
        avg(has_time::INT) AS share_with_time_of_day,
        avg((right(datetime, 8) = '00:00:00')::INT) AS share_stamped_midnight,
        avg((right(datetime, 2) = '00')::INT) AS share_seconds_zero,
        avg((title IS NULL)::INT) AS share_without_title,
        avg((summary_len = 0)::INT) AS share_empty_summary FROM cn""",
    )[0]
    out["by_year"] = _query(
        connection,
        """SELECT left(datetime, 4) AS year, count(*) AS news_rows,
        sum(in_universe::INT) AS rows_in_universe,
        count(DISTINCT CASE WHEN in_universe THEN ticker END) AS universe_tickers,
        count(DISTINCT CASE WHEN in_universe THEN ticker || left(datetime, 10) END)
            AS universe_ticker_days
        FROM cn GROUP BY 1 ORDER BY 1""",
    )
    out["hour_of_day"] = _query(
        connection,
        """SELECT substr(datetime, 12, 2) AS hour, count(*) AS news_rows FROM cn WHERE has_time
        GROUP BY 1 ORDER BY 1""",
    )
    out["session_window_if_shanghai_time"] = _query(
        connection,
        """SELECT CASE WHEN substr(datetime, 12, 5) < '09:30' THEN 'before_open'
                    WHEN substr(datetime, 12, 5) < '15:00' THEN 'during_session_hours'
                    ELSE 'after_close' END AS window, count(*) AS news_rows
        FROM cn WHERE has_time GROUP BY 1 ORDER BY 2 DESC""",
    )
    out["shared_across_tickers"] = _query(
        connection,
        """WITH spread AS (SELECT datetime, summary_hash, count(DISTINCT ticker) AS tickers
                          FROM cn GROUP BY ALL)
        SELECT avg((tickers = 1)::INT) AS share_items_single_ticker,
        avg((tickers >= 5)::INT) AS share_items_5plus_tickers, max(tickers) AS max_tickers
        FROM spread""",
    )[0]
    out["rows_per_ticker_day"] = _query(
        connection,
        """WITH pairs AS (SELECT ticker, left(datetime, 10) AS day, count(*) AS n FROM cn
                         WHERE in_universe GROUP BY ALL)
        SELECT count(*) AS ticker_days, avg(n) AS mean_rows, median(n) AS median_rows,
        quantile_cont(n, 0.9) AS p90_rows, max(n) AS max_rows FROM pairs""",
    )[0]
    audit_dir = root / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    connection.execute(
        f"""COPY (SELECT ticker, any_value(in_universe) AS in_universe, count(*) AS news_rows,
        sum(copies) AS news_rows_before_dedup, count(DISTINCT left(datetime, 10)) AS days_with_news,
        min(datetime) AS first_stamp, max(datetime) AS last_stamp,
        avg((title IS NULL)::INT) AS share_without_title
        FROM cn GROUP BY ticker ORDER BY ticker)
        TO '{audit_dir / "cn_ticker_news_coverage.csv"}' (HEADER, DELIMITER ',')"""
    )
    broker = lake / "CN" / "cn_broker_research" / "eastmoney_broker_reports_810.parquet"
    lake_pairs = connection.execute(
        f"""SELECT DISTINCT ticker, effective_session_date FROM read_parquet('{broker}')
        WHERE effective_session_date < '{SEAL_ISO}' AND timestamp_utc < TIMESTAMP '{SEAL_ISO}'
        AND ticker IN (SELECT ticker FROM uni)"""
    ).fetchall()
    out["lake_broker_reports"] = _query(
        connection,
        f"""SELECT count(*) AS report_rows, count(DISTINCT ticker) AS tickers,
        min(effective_session_date) AS first_date, max(effective_session_date) AS last_date
        FROM read_parquet('{broker}')
        WHERE effective_session_date < '{SEAL_ISO}' AND timestamp_utc < TIMESTAMP '{SEAL_ISO}'""",
    )[0]
    fmt_pairs = connection.execute(
        "SELECT DISTINCT ticker, left(datetime, 10) FROM cn WHERE in_universe"
    ).fetchall()
    intraday_pairs = connection.execute(
        """SELECT DISTINCT ticker, left(datetime, 10) FROM cn
        WHERE in_universe AND has_time AND substr(datetime, 12, 5) < '15:00'"""
    ).fetchall()

    def matrix(pairs: list[tuple[str, str]], strictly_after: bool) -> np.ndarray:
        return coverage_matrix(
            panel, [p[0] for p in pairs], [p[1] for p in pairs], strictly_after=strictly_after
        )

    lake_matrix = matrix(lake_pairs, False)
    fmt_next = matrix(fmt_pairs, True)
    fmt_trusting_clock = matrix(intraday_pairs, False) | fmt_next
    out["coverage"] = coverage_summary(
        panel,
        {
            "lake_broker_reports_own_rule": lake_matrix,
            "finmultitime_next_session_rule": fmt_next,
            "finmultitime_if_clock_is_shanghai": fmt_trusting_clock,
            "union_lake_and_finmultitime_next_session_rule": lake_matrix | fmt_next,
        },
    )
    return out


def report_tables_and_series(connection: Any, root: Path, panels: dict[str, Any]) -> dict[str, Any]:
    derived = root / "derived"
    out: dict[str, Any] = {}
    for market, key in (("US", "ticker"), ("CN", "ticker")):
        connection.execute(
            "CREATE OR REPLACE TABLE uni AS SELECT unnest(?) AS ticker", [panels[market]["tickers"]]
        )
        prefix = market.lower()
        count = "filings_pre2024" if market == "US" else "rows_pre2024"
        first = "first_filing" if market == "US" else "first_available"
        last = "last_filing" if market == "US" else "last_available"
        tables_path = derived / f"{prefix}_tables_index.parquet"
        out[f"{prefix}_tables"] = _query(
            connection,
            f"""WITH per AS (SELECT {key} AS ticker, sum({count}) AS n, min({first}) AS first_day,
                            max({last}) AS last_day
                            FROM read_parquet('{tables_path}') GROUP BY 1)
            SELECT count(*) AS tickers_in_archive,
            sum((n > 0)::INT) AS tickers_with_pre2024_reports,
            sum((n > 0 AND ticker IN (SELECT ticker FROM uni))::INT)
                AS universe_tickers_with_reports,
            min(first_day) AS first_available_date, max(last_day) AS last_available_date,
            median(CASE WHEN n > 0 THEN n END) AS median_report_rows FROM per""",
        )[0]
        series_ticker = "upper(member)" if market == "US" else "member"
        out[f"{prefix}_series"] = _query(
            connection,
            f"""WITH s AS (SELECT {series_ticker} AS ticker, *
                          FROM read_parquet('{derived / f"{prefix}_series_index.parquet"}'))
            SELECT count(*) AS files, sum((rows_pre2024 > 0)::INT) AS files_with_pre2024_rows,
            sum((rows_pre2024 > 0 AND ticker IN (SELECT ticker FROM uni))::INT) AS universe_tickers,
            min(first_date) AS earliest_first_date,
            sum((last_date < '2023-12-01')::INT) AS files_ending_before_2023_12,
            sum(rows_pre2024) AS rows_pre2024, any_value(header) AS header FROM s""",
        )[0]
    return out


def compare_with_prepared_counts(connection: Any, prepared: Path) -> dict[str, Any]:
    """Compara, valor a valor, las noticias aceptadas por el conjunto preparado con las de aquí."""
    out: dict[str, Any] = {}
    for market, table, where in (("US", "fmt", ""), ("CN", "cn", "")):
        mine = dict(
            connection.execute(
                f"SELECT ticker, count(*) FROM {table} {where} GROUP BY 1"
            ).fetchall()
        )
        accepted: dict[str, int] = {}
        for folder in sorted((prepared / market).iterdir()):
            if "holdout_2024" in folder.name:
                continue
            manifest = folder / "news" / "manifest.json"
            if manifest.is_file():
                counts = json.loads(manifest.read_text(encoding="utf-8")).get("counts", {})
                accepted[folder.name] = int(counts.get("accepted", 0))
        common = sorted(set(mine) & set(accepted))
        out[market] = {
            "prepared_tickers_with_news_manifest": len(accepted),
            "prepared_accepted_rows": sum(accepted.values()),
            "finmultitime_rows_same_tickers": sum(mine[ticker] for ticker in common),
            "tickers_with_identical_count": sum(
                mine[ticker] == accepted[ticker] for ticker in common
            ),
            "tickers_compared": len(common),
        }
    return out


def stage_report(root: Path, panels_root: Path, lake: Path, prepared: Path) -> dict[str, Any]:
    import duckdb

    connection = duckdb.connect()
    connection.execute("SET threads = 8")
    connection.execute("SET memory_limit = '10GB'")
    panels = {market: load_panel(panels_root / market) for market in ("US", "CN")}
    report: dict[str, Any] = {
        "written_utc": utc_now_iso(),
        "seal": f"todo filtrado a < {SEAL_ISO} al leer",
        "universe": {market: len(panel["tickers"]) for market, panel in panels.items()},
        "US": report_us(connection, root, panels["US"], lake),
        "CN": report_cn(connection, root, panels["CN"], lake),
    }
    report["tables_and_series"] = report_tables_and_series(connection, root, panels)
    if prepared.is_dir():
        report["prepared_news_counts"] = compare_with_prepared_counts(connection, prepared)
    write_json_atomic(root / "audit" / "report.json", report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("scan", "identity", "report"))
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "finmultitime")
    parser.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    parser.add_argument("--lake", type=Path, default=DEFAULT_LAKE)
    parser.add_argument("--prepared", type=Path, default=DEFAULT_PREPARED)
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args(argv)
    if arguments.stage == "scan":
        result: dict[str, Any] = stage_scan(arguments.root, arguments.workers)
    elif arguments.stage == "identity":
        result = stage_identity(arguments.root, arguments.prepared, arguments.workers)
    else:
        result = stage_report(arguments.root, arguments.panels, arguments.lake, arguments.prepared)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
