"""Inventario de Binance Vision y tablas normalizadas con el formato del conjunto cripto v11.

Lee los ZIP ya verificados de ``<root>/raw`` (solo meses <= 2023-12) y escribe:

* ``derived/<familia>_pre2024.parquet``: velas con las mismas columnas que
  ``dataset_v11_crypto_24x7_pre2024`` (o tasas de financiación con las suyas);
* ``inventory/pairs_by_year.csv`` e ``inventory/pairs.csv``: inventario por par y año;
* ``inventory/summary.json``: totales y contraste con lo que ya tiene el v11.

Falla cerrado si alguna vela termina en 2024 o después.

Uso:
    python scripts/audit_external_v13_binance_vision.py [--root DIR] [--v11 DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import math
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    SEAL_EPOCH_MS,
    SEAL_ISO,
    SealViolation,
    archive_is_pre_seal,
    utc_now_iso,
    write_json_atomic,
)

DEFAULT_V11 = (
    Path.home() / ".local" / "state" / "mars-titan" / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO"
)
KLINE_FAMILIES = {
    "spot_klines_1d": ("data/spot/monthly/klines", "1d", "binance_vision_spot_1d_real"),
    "spot_klines_1h": ("data/spot/monthly/klines", "1h", "binance_vision_spot_1h_real"),
    "um_klines_1d": ("data/futures/um/monthly/klines", "1d", "binance_vision_um_perp_1d_real"),
    "um_klines_1h": ("data/futures/um/monthly/klines", "1h", "binance_vision_um_perp_1h_real"),
}
FUNDING_FAMILY = (
    "um_funding",
    "data/futures/um/monthly/fundingRate",
    "binance_vision_um_funding_real",
)
KLINE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("session_date", pa.string()),
        ("bar_start_ts_ms", pa.int64()),
        ("bar_end_ts_ms", pa.int64()),
        ("bar_end_date", pa.string()),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("volume", pa.float64()),
        ("quote_volume", pa.float64()),
        ("n_trades", pa.int64()),
        ("taker_buy_base_volume", pa.float64()),
        ("taker_buy_quote_volume", pa.float64()),
        ("taker_buy_ratio", pa.float64()),
        ("has_taker_flow", pa.bool_()),
        ("source", pa.string()),
    ]
)
FUNDING_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("funding_ts_ms", pa.int64()),
        ("session_date", pa.string()),
        ("funding_rate", pa.float64()),
        ("mark_price", pa.float64()),
        ("funding_observed", pa.bool_()),
        ("source", pa.string()),
        ("funding_interval_hours", pa.int32()),
    ]
)
_LEVERAGED = re.compile(r"(UP|DOWN|BULL|BEAR)USDT$")
_MICROSECOND_THRESHOLD = 10**14


def to_milliseconds(timestamp: int) -> int:
    """Binance pasó a microsegundos en 2025; aquí no debería aparecer, pero se normaliza."""
    return timestamp // 1000 if timestamp > _MICROSECOND_THRESHOLD else timestamp


def utc_date(timestamp_ms: int) -> str:
    return dt.datetime.fromtimestamp(timestamp_ms / 1000.0, tz=dt.UTC).date().isoformat()


def is_leveraged_token(symbol: str) -> bool:
    """Fichas apalancadas de Binance (BTCUP, BTCDOWN, ...): no son el activo subyacente."""
    return _LEVERAGED.search(symbol) is not None


def parse_kline_rows(symbol: str, text: str, source: str) -> list[tuple[Any, ...]]:
    """Convierte el CSV de un mes en filas con el formato v11; falla si algo toca 2024."""
    rows = []
    for cells in csv.reader(io.StringIO(text)):
        if len(cells) < 11 or not cells[0].isdigit():
            continue
        open_ms = to_milliseconds(int(cells[0]))
        close_ms = to_milliseconds(int(cells[6]))
        if close_ms >= SEAL_EPOCH_MS or open_ms >= SEAL_EPOCH_MS:
            raise SealViolation(f"vela de {symbol} posterior al sello")
        close = float(cells[4])
        if not (math.isfinite(close) and close > 0.0):
            continue
        volume = float(cells[5])
        taker_base = float(cells[9])
        ratio = max(0.0, min(1.0, taker_base / volume)) if volume > 1e-12 else 0.5
        rows.append(
            (
                symbol,
                utc_date(open_ms),
                open_ms,
                close_ms,
                utc_date(close_ms),
                float(cells[1]),
                float(cells[2]),
                float(cells[3]),
                close,
                volume,
                float(cells[7]),
                int(cells[8]),
                taker_base,
                float(cells[10]),
                ratio,
                True,
                source,
            )
        )
    return rows


def parse_funding_rows(symbol: str, text: str, source: str) -> list[tuple[Any, ...]]:
    """Convierte el CSV mensual de financiación; Vision no publica el precio de marca."""
    rows = []
    for cells in csv.reader(io.StringIO(text)):
        if len(cells) < 3 or not cells[0].isdigit():
            continue
        stamp = to_milliseconds(int(cells[0]))
        if stamp >= SEAL_EPOCH_MS:
            raise SealViolation(f"financiación de {symbol} posterior al sello")
        rate = float(cells[2])
        if not math.isfinite(rate):
            continue
        rows.append(
            (symbol, stamp, utc_date(stamp), rate, float("nan"), True, source, int(cells[1]))
        )
    return rows


def _read_archive(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".csv")]
        return archive.read(names[0]).decode("utf-8") if names else ""


def load_symbol(task: tuple[str, str, str, str]) -> tuple[str, str, pa.Table, int]:
    """Lee todos los meses de un par y devuelve su tabla normalizada."""
    family, symbol, folder, source = task
    paths = sorted(Path(folder).glob("*.zip"))
    rows: list[tuple[Any, ...]] = []
    parser = parse_funding_rows if family == FUNDING_FAMILY[0] else parse_kline_rows
    schema = FUNDING_SCHEMA if family == FUNDING_FAMILY[0] else KLINE_SCHEMA
    for path in paths:
        if not archive_is_pre_seal(path.name):
            raise SealViolation(f"archivo no permitido en disco: {path.name}")
        rows.extend(parser(symbol, _read_archive(path), source))
    rows.sort(key=lambda row: row[2] if family != FUNDING_FAMILY[0] else row[1])
    columns = list(zip(*rows, strict=True)) if rows else [[] for _ in schema]
    table = pa.table(
        {
            field.name: pa.array(column, field.type)
            for field, column in zip(schema, columns, strict=True)
        },
        schema=schema,
    )
    return family, symbol, table, len(paths)


def build_family(
    raw_root: Path, derived: Path, family: str, base: str, leaf: str, source: str, workers: int
) -> dict[str, Any]:
    folder = raw_root / base
    symbols = (
        sorted(path.name for path in folder.iterdir() if path.is_dir()) if folder.is_dir() else []
    )
    tasks = [
        (family, symbol, str(folder / symbol / leaf if leaf else folder / symbol), source)
        for symbol in symbols
        if (folder / symbol / leaf if leaf else folder / symbol).is_dir()
    ]
    schema = FUNDING_SCHEMA if family == FUNDING_FAMILY[0] else KLINE_SCHEMA
    output = derived / f"{family}_pre2024.parquet"
    derived.mkdir(parents=True, exist_ok=True)
    rows = archives = with_data = 0
    with (
        pq.ParquetWriter(output, schema, compression="zstd") as writer,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for _, _symbol, table, count in pool.map(load_symbol, tasks, chunksize=8):
            archives += count
            if table.num_rows:
                writer.write_table(table)
                rows += table.num_rows
                with_data += 1
    return {"file": output.name, "rows": rows, "archives": archives, "symbols": with_data}


def inventory(derived: Path, out: Path, v11: Path, families: dict[str, Any]) -> dict[str, Any]:
    import duckdb

    out.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    parts = []
    for family in families:
        stamp = "funding_ts_ms" if family == FUNDING_FAMILY[0] else "bar_start_ts_ms"
        parts.append(
            f"SELECT '{family}' AS family, symbol, session_date, {stamp} AS ts_ms "
            f"FROM read_parquet('{derived / f'{family}_pre2024.parquet'}')"
        )
    connection.execute(f"CREATE TABLE bars AS {' UNION ALL '.join(parts)}")
    latest = connection.execute("SELECT max(session_date), max(ts_ms) FROM bars").fetchone()
    if latest[0] is not None and (latest[0] >= SEAL_ISO or latest[1] >= SEAL_EPOCH_MS):
        raise SealViolation("las tablas derivadas contienen fechas no permitidas")
    v11_daily = v11 / "precios_multiresolucion" / "1d" / "all_days.parquet"
    v11_funding = v11 / "derivados" / "funding_rate_pre2024.parquet"
    connection.execute(
        f"""CREATE TABLE v11_symbols AS
        SELECT DISTINCT symbol, 'daily' AS kind FROM read_parquet('{v11_daily}')
        WHERE session_date < '{SEAL_ISO}'
        UNION ALL SELECT DISTINCT symbol, 'funding' FROM read_parquet('{v11_funding}')
        WHERE session_date < '{SEAL_ISO}'"""
    )
    connection.execute(
        f"""COPY (SELECT family, symbol, left(session_date, 4) AS year, count(*) AS n_rows,
        count(DISTINCT session_date) AS days_with_data, min(session_date) AS first_date,
        max(session_date) AS last_date FROM bars GROUP BY ALL ORDER BY ALL)
        TO '{out / "pairs_by_year.csv"}' (HEADER, DELIMITER ',')"""
    )
    connection.execute(
        f"""COPY (SELECT family, symbol, count(*) AS n_rows,
        count(DISTINCT session_date) AS days_with_data, min(session_date) AS first_date,
        max(session_date) AS last_date,
        date_diff('day', CAST(min(session_date) AS DATE), CAST(max(session_date) AS DATE)) + 1
            - count(DISTINCT session_date) AS calendar_days_without_data,
        max(session_date) < '2023-12-31' AS ended_before_2023_12_31,
        regexp_matches(symbol, '(UP|DOWN|BULL|BEAR)USDT$') AS leveraged_token,
        symbol IN (SELECT symbol FROM v11_symbols WHERE kind = 'daily') AS in_v11_daily,
        symbol IN (SELECT symbol FROM v11_symbols WHERE kind = 'funding') AS in_v11_funding
        FROM bars GROUP BY ALL ORDER BY ALL)
        TO '{out / "pairs.csv"}' (HEADER, DELIMITER ',')"""
    )

    def query(sql: str) -> list[dict[str, Any]]:
        cursor = connection.execute(sql)
        names = [item[0] for item in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    summary: dict[str, Any] = {"written_utc": utc_now_iso(), "families": families}
    summary["per_family"] = query(
        f"""WITH per AS (SELECT * FROM read_csv('{out / "pairs.csv"}', header = true))
        SELECT family, count(*) AS symbols, sum(n_rows) AS n_rows, min(first_date) AS first_date,
        max(last_date) AS last_date,
        sum(ended_before_2023_12_31::INT) AS symbols_ended_before_2023_12_31,
        sum(leveraged_token::INT) AS leveraged_tokens,
        sum((NOT in_v11_daily)::INT) AS symbols_not_in_v11_daily,
        sum((NOT in_v11_funding)::INT) AS symbols_not_in_v11_funding,
        sum(calendar_days_without_data) AS calendar_days_without_data
        FROM per GROUP BY 1 ORDER BY 1"""
    )
    summary["symbols_by_year"] = query(
        f"""SELECT family, year, count(*) AS symbols, sum(n_rows) AS n_rows
        FROM read_csv('{out / "pairs_by_year.csv"}', header = true) GROUP BY ALL ORDER BY ALL"""
    )
    spot = derived / "spot_klines_1d_pre2024.parquet"
    if "spot_klines_1d" in families:
        summary["v11_daily_cross_check"] = query(
            f"""WITH a AS (SELECT symbol, session_date, close, volume FROM read_parquet('{spot}')),
            b AS (SELECT symbol, session_date, close, volume, source
                  FROM read_parquet('{v11_daily}')
                  WHERE session_date < '{SEAL_ISO}')
            SELECT b.source AS v11_source, count(*) AS v11_rows,
            count(a.close) AS rows_also_in_vision,
            sum((abs(a.close - b.close) <= 1e-9 * abs(b.close))::INT) AS same_close,
            sum((abs(a.volume - b.volume) <= 1e-9 * greatest(abs(b.volume), 1))::INT)
                AS same_volume,
            max(abs(a.close - b.close) / b.close) AS max_relative_close_gap
            FROM b LEFT JOIN a USING (symbol, session_date) GROUP BY 1 ORDER BY 2 DESC"""
        )
    funding = derived / "um_funding_pre2024.parquet"
    if FUNDING_FAMILY[0] in families:
        summary["v11_funding_cross_check"] = query(
            f"""WITH a AS (SELECT symbol, funding_ts_ms // 3600000 AS hour, funding_rate
                          FROM read_parquet('{funding}')),
            b AS (SELECT symbol, funding_ts_ms // 3600000 AS hour, funding_rate
                  FROM read_parquet('{v11_funding}') WHERE session_date < '{SEAL_ISO}')
            SELECT count(*) AS v11_rows, count(a.funding_rate) AS rows_also_in_vision,
            sum((abs(a.funding_rate - b.funding_rate) <= 1e-12)::INT) AS same_rate,
            (SELECT count(*) FROM a) AS vision_rows,
            (SELECT min(hour) * 3600000 FROM a) AS vision_first_ts_ms,
            min(b.hour) * 3600000 AS v11_first_ts_ms
            FROM b LEFT JOIN a USING (symbol, hour)"""
        )
    write_json_atomic(out / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "binance_vision")
    parser.add_argument("--v11", type=Path, default=DEFAULT_V11)
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args(argv)
    raw_root = arguments.root / "raw"
    derived = arguments.root / "derived"
    families: dict[str, Any] = {}
    for family, (base, leaf, source) in KLINE_FAMILIES.items():
        families[family] = build_family(
            raw_root, derived, family, base, leaf, source, arguments.workers
        )
        print(family, families[family], flush=True)
    name, base, source = FUNDING_FAMILY
    families[name] = build_family(raw_root, derived, name, base, "", source, arguments.workers)
    print(name, families[name], flush=True)
    summary = inventory(derived, arguments.root / "inventory", arguments.v11, families)
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
