"""Auditoría de las fuentes US con valores desaparecidos: tablas normalizadas e inventario.

Lee ``<root>/raw`` (todo anterior a 2024: WIKI y Marjanovic por origen; DoltHub filtrado en la
descarga) y escribe:

* ``derived/wiki_prices.parquet``, ``derived/boris_stooq_2017.parquet``,
  ``derived/dolt_ohlcv_pre2024.parquet`` (precios diarios con un símbolo normalizado común);
* ``inventory/<fuente>_symbols.csv``: primera y última fecha y filas por símbolo;
* ``inventory/summary.json``: desaparecidos por año, cruce con el universo actual, cobertura de
  antiguos miembros del S&P 500 y contraste de rentabilidades con las series del universo.

Uso:
    python scripts/audit_external_v13_us_delisted.py [--root DIR] [--panels DIR] [--workers N]
"""

from __future__ import annotations

import argparse
import io
import json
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
    SEAL_ISO,
    SealViolation,
    utc_now_iso,
    write_json_atomic,
)

DEFAULT_PANELS = Path.home() / ".local" / "state" / "mars-titan" / "dataset_v13_launch" / "panels"
WIKI_END = "2018-03-27"
BORIS_END = "2017-11-10"
_SEPARATORS = re.compile(r"[._ /]")
_ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BORIS_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("is_etf", pa.bool_()),
        ("date", pa.string()),
        ("adj_open", pa.float64()),
        ("adj_high", pa.float64()),
        ("adj_low", pa.float64()),
        ("adj_close", pa.float64()),
        ("volume", pa.float64()),
    ]
)


def normalize_symbol(symbol: str) -> str:
    """Símbolo en mayúsculas con guion para las clases de acción (BRK_B, brk.b -> BRK-B)."""
    return _SEPARATORS.sub("-", symbol.strip().upper())


def boris_symbol(member: str) -> tuple[str, bool]:
    """Símbolo y tipo de un fichero ``Stocks/aapl.us.txt`` o ``ETFs/spy.us.txt``."""
    folder, _, name = member.rpartition("/")
    return normalize_symbol(name.removesuffix(".us.txt")), folder.endswith("ETFs")


def scan_boris(task: tuple[str, list[str]]) -> pa.Table:
    zip_path, members = task
    columns: list[list[Any]] = [[] for _ in BORIS_SCHEMA]
    with zipfile.ZipFile(zip_path) as archive:
        for member in members:
            symbol, is_etf = boris_symbol(member)
            with archive.open(member) as handle:
                reader = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
                reader.readline()
                for line in reader:
                    cells = line.strip().split(",")
                    if len(cells) < 6 or _ISO_DAY.match(cells[0]) is None:
                        continue
                    if cells[0] >= SEAL_ISO:
                        raise SealViolation("fecha no permitida en la foto de 2017")
                    values = [symbol, is_etf, cells[0], *(float(cell) for cell in cells[1:6])]
                    for column, value in zip(columns, values, strict=True):
                        column.append(value)
    return pa.table(
        {
            field.name: pa.array(col, field.type)
            for field, col in zip(BORIS_SCHEMA, columns, strict=True)
        },
        schema=BORIS_SCHEMA,
    )


def build_boris(raw: Path, derived: Path, workers: int) -> int:
    zip_path = next((raw / "boris_stooq_2017").glob("*.zip"))
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(
            info.filename
            for info in archive.infolist()
            if not info.is_dir()
            and info.filename.endswith(".us.txt")
            and info.filename.split("/")[0] in {"Stocks", "ETFs"}
        )
    chunk = max(1, len(members) // (workers * 8))
    tasks = [
        (str(zip_path), members[start : start + chunk]) for start in range(0, len(members), chunk)
    ]
    rows = 0
    with (
        pq.ParquetWriter(
            derived / "boris_stooq_2017.parquet", BORIS_SCHEMA, compression="zstd"
        ) as out,
        ProcessPoolExecutor(max_workers=workers) as pool,
    ):
        for table in pool.map(scan_boris, tasks):
            if table.num_rows:
                out.write_table(table)
                rows += table.num_rows
    return rows


def build_wiki(connection: Any, raw: Path, derived: Path) -> None:
    """Extrae el CSV único de WIKI a un temporal y lo convierte a Parquet."""
    zip_path = next((raw / "wiki_prices").glob("*.zip"))
    temporary = derived / "_wiki_prices.csv.tmp"
    with zipfile.ZipFile(zip_path) as archive, archive.open("WIKI_PRICES.csv") as source:
        with temporary.open("wb") as target:
            while block := source.read(1 << 22):
                target.write(block)
    try:
        connection.execute(
            f"""COPY (SELECT upper(regexp_replace(ticker, '[._ /]', '-', 'g')) AS symbol,
            strftime(date, '%Y-%m-%d') AS date, open, high, low, close, volume,
            "ex-dividend" AS ex_dividend, split_ratio, adj_open, adj_high, adj_low, adj_close,
            adj_volume FROM read_csv('{temporary}', header = true,
            types = {{'ticker': 'VARCHAR', 'date': 'DATE'}})
            WHERE date < DATE '{SEAL_ISO}' ORDER BY 1, 2)
            TO '{derived / "wiki_prices.parquet"}' (FORMAT parquet, COMPRESSION zstd)"""
        )
    finally:
        temporary.unlink(missing_ok=True)


def build_dolt(connection: Any, raw: Path, derived: Path) -> None:
    source = raw / "dolt_stocks" / "ohlcv_pre2024.csv.gz"
    connection.execute(
        f"""COPY (SELECT upper(regexp_replace(act_symbol, '[._ /]', '-', 'g')) AS symbol,
        strftime(date, '%Y-%m-%d') AS date, open, high, low, close, volume
        FROM read_csv('{source}', header = true, types = {{'act_symbol': 'VARCHAR', 'date': 'DATE',
        'open': 'DOUBLE', 'high': 'DOUBLE', 'low': 'DOUBLE', 'close': 'DOUBLE',
        'volume': 'DOUBLE'}})
        WHERE date < DATE '{SEAL_ISO}' ORDER BY 1, 2)
        TO '{derived / "dolt_ohlcv_pre2024.parquet"}' (FORMAT parquet, COMPRESSION zstd)"""
    )


def read_reference_returns(zip_path: Path, symbols: list[str]) -> list[tuple[str, str, float]]:
    """Cierres ajustados del universo actual (FinMultiTime/Yahoo), solo fechas < 2024."""
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        names = {
            normalize_symbol(name.rsplit("/", 1)[-1].removesuffix(".csv")): name
            for name in archive.namelist()
            if name.endswith(".csv")
        }
        for symbol in symbols:
            member = names.get(symbol)
            if member is None:
                continue
            with archive.open(member) as handle:
                reader = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
                reader.readline()
                for line in reader:
                    day = line[:10]
                    if _ISO_DAY.match(day) is None or day >= SEAL_ISO:
                        continue
                    cells = line.split(",")
                    if len(cells) >= 5:
                        rows.append((symbol, day, float(cells[4])))
    return rows


def main(argv: list[str] | None = None) -> int:
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "us_delisted")
    parser.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    parser.add_argument("--finmultitime", type=Path, default=DEFAULT_EXTERNAL_ROOT / "finmultitime")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-build", action="store_true", help="reutiliza los Parquet ya hechos")
    arguments = parser.parse_args(argv)
    raw = arguments.root / "raw"
    derived = arguments.root / "derived"
    inventory = arguments.root / "inventory"
    derived.mkdir(parents=True, exist_ok=True)
    inventory.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect()
    connection.execute("SET threads = 6")
    connection.execute("SET memory_limit = '10GB'")
    connection.execute(f"SET temp_directory = '{derived / '_duckdb_tmp'}'")
    if not arguments.skip_build:
        build_wiki(connection, raw, derived)
        print("wiki lista", flush=True)
        print("boris filas", build_boris(raw, derived, arguments.workers), flush=True)
        build_dolt(connection, raw, derived)
        print("dolt lista", flush=True)

    def query(sql: str) -> list[dict[str, Any]]:
        cursor = connection.execute(sql)
        names = [item[0] for item in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    universe = [
        normalize_symbol(ticker)
        for ticker in json.loads((arguments.panels / "US" / "tickers.json").read_text("utf-8"))
    ]
    connection.execute("CREATE TABLE uni AS SELECT unnest(?) AS symbol", [universe])
    sources = {
        "wiki": (derived / "wiki_prices.parquet", WIKI_END),
        "boris": (derived / "boris_stooq_2017.parquet", BORIS_END),
        "dolt": (derived / "dolt_ohlcv_pre2024.parquet", "2023-12-29"),
    }
    summary: dict[str, Any] = {"written_utc": utc_now_iso(), "universe_symbols": len(universe)}
    for name, (path, source_end) in sources.items():
        latest = query(f"SELECT max(date) AS last_day FROM read_parquet('{path}')")[0]["last_day"]
        if latest >= SEAL_ISO:
            raise SealViolation(f"{name} contiene fechas no permitidas")
        connection.execute(
            f"""CREATE TABLE {name}_symbols AS SELECT symbol, count(*) AS n_rows,
            min(date) AS first_date, max(date) AS last_date,
            symbol IN (SELECT symbol FROM uni) AS in_universe,
            date_diff('day', CAST(max(date) AS DATE), DATE '{source_end}') > 10
                AS ended_before_source_end
            FROM read_parquet('{path}') GROUP BY symbol"""
        )
        connection.execute(
            f"""COPY (SELECT * FROM {name}_symbols ORDER BY symbol)
            TO '{inventory / f"{name}_symbols.csv"}' (HEADER, DELIMITER ',')"""
        )
        summary[name] = query(
            f"""SELECT count(*) AS symbols, sum(n_rows) AS n_rows, min(first_date) AS first_date,
            max(last_date) AS last_date, sum(in_universe::INT) AS symbols_in_universe,
            sum((NOT in_universe)::INT) AS symbols_not_in_universe,
            sum(ended_before_source_end::INT) AS symbols_ended_before_source_end,
            sum((ended_before_source_end AND NOT in_universe)::INT)
                AS ended_and_not_in_universe FROM {name}_symbols"""
        )[0]
        summary[f"{name}_ended_by_year"] = query(
            f"""SELECT left(last_date, 4) AS year, count(*) AS symbols,
            sum((NOT in_universe)::INT) AS not_in_universe FROM {name}_symbols
            WHERE ended_before_source_end GROUP BY 1 ORDER BY 1"""
        )
    summary["wiki_adjustment"] = query(
        f"""SELECT sum((split_ratio <> 1)::INT) AS split_events, sum((ex_dividend > 0)::INT)
        AS dividend_events, count(DISTINCT CASE WHEN split_ratio <> 1 THEN symbol END)
        AS symbols_with_splits, sum((adj_close IS NULL)::INT) AS rows_without_adjusted_close,
        sum((close IS NULL)::INT) AS rows_without_close
        FROM read_parquet('{sources["wiki"][0]}')"""
    )[0]
    dolt_folder = raw / "dolt_stocks"
    splits_csv = dolt_folder / "split_pre2024.csv"
    dividends_csv = dolt_folder / "dividend_pre2024.csv"
    summary["dolt_corporate_actions"] = query(
        f"""SELECT (SELECT count(*) FROM read_csv('{splits_csv}', header = true)) AS splits,
        (SELECT min(ex_date)::VARCHAR FROM read_csv('{splits_csv}', header = true)) AS first_split,
        (SELECT count(*) FROM read_csv('{dividends_csv}', header = true)) AS dividends,
        (SELECT min(ex_date)::VARCHAR FROM read_csv('{dividends_csv}', header = true))
            AS first_dividend"""
    )[0]
    symbol_sheet = dolt_folder / "symbol_sealed.csv"
    if symbol_sheet.is_file():
        summary["dolt_symbol_sheet"] = query(
            f"""SELECT count(*) AS symbols, sum((last_seen_before_seal IS NOT NULL)::INT)
            AS last_seen_before_seal, sum((last_seen_before_seal IS NOT NULL AND is_etf = 0)::INT)
            AS of_which_not_etf, min(last_seen_before_seal)::VARCHAR AS first_last_seen
            FROM read_csv('{symbol_sheet}', header = true)"""
        )[0]
    connection.execute(
        f"""CREATE TABLE members AS
        SELECT upper(regexp_replace(ticker, '[._ /]', '-', 'g')) AS symbol,
        min(start_date)::VARCHAR AS first_start, max(end_date)::VARCHAR AS last_end,
        bool_or(end_date IS NULL) AS still_member FROM read_csv(
        '{raw / "sp500_membership" / "sp500_ticker_start_end_sealed.csv"}', header = true)
        GROUP BY 1"""
    )
    summary["sp500_former_members"] = query(
        """WITH gone AS (SELECT * FROM members WHERE NOT still_member),
        flagged AS (SELECT g.symbol, g.last_end,
            g.symbol IN (SELECT symbol FROM uni) AS in_universe,
            g.symbol IN (SELECT symbol FROM wiki_symbols) AS in_wiki,
            g.symbol IN (SELECT symbol FROM boris_symbols) AS in_boris,
            g.symbol IN (SELECT symbol FROM dolt_symbols) AS in_dolt FROM gone g)
        SELECT CASE WHEN last_end < '2008' THEN '1996-2007' WHEN last_end < '2014' THEN '2008-2013'
                    WHEN last_end < '2019' THEN '2014-2018' ELSE '2019-2023' END AS left_index_in,
        count(*) AS symbols, sum(in_universe::INT) AS in_universe,
        sum((NOT in_universe AND in_wiki)::INT) AS missing_but_in_wiki,
        sum((NOT in_universe AND in_boris)::INT) AS missing_but_in_boris,
        sum((NOT in_universe AND in_dolt)::INT) AS missing_but_in_dolt,
        sum((NOT in_universe AND NOT in_wiki AND NOT in_boris AND NOT in_dolt)::INT)
            AS missing_everywhere FROM flagged GROUP BY 1 ORDER BY 1"""
    )
    connection.execute(
        f"""COPY (SELECT m.symbol, m.first_start, m.last_end, m.still_member,
        m.symbol IN (SELECT symbol FROM uni) AS in_universe,
        w.first_date AS wiki_first, w.last_date AS wiki_last, b.first_date AS boris_first,
        b.last_date AS boris_last, d.first_date AS dolt_first, d.last_date AS dolt_last
        FROM members m LEFT JOIN wiki_symbols w USING (symbol)
        LEFT JOIN boris_symbols b USING (symbol)
        LEFT JOIN dolt_symbols d USING (symbol) ORDER BY m.symbol)
        TO '{inventory / "sp500_members_coverage.csv"}' (HEADER, DELIMITER ',')"""
    )
    series_zip = arguments.finmultitime / "raw" / "time_series" / "S&P500_time_series.zip"
    if series_zip.is_file():
        sample = [
            row["symbol"]
            for row in query(
                """SELECT symbol FROM wiki_symbols WHERE in_universe AND symbol IN
            (SELECT symbol FROM dolt_symbols) ORDER BY hash(symbol) LIMIT 150"""
            )
        ]
        reference = read_reference_returns(series_zip, sample)
        reference_table = pa.table(
            {
                "symbol": [row[0] for row in reference],
                "date": [row[1] for row in reference],
                "adj_close": [row[2] for row in reference],
            }
        )
        connection.register("reference_table", reference_table)
        connection.execute("CREATE TABLE ref AS SELECT * FROM reference_table")
        connection.execute(
            """CREATE TABLE ref_r AS SELECT symbol, date,
            adj_close / lag(adj_close) OVER (PARTITION BY symbol ORDER BY date) - 1 AS r FROM ref"""
        )
        for name, column in (("wiki", "adj_close"), ("dolt", "close"), ("boris", "adj_close")):
            summary[f"{name}_vs_universe_returns"] = query(
                f"""WITH ours AS (SELECT symbol, date,
                    {column} / lag({column}) OVER (PARTITION BY symbol ORDER BY date) - 1 AS r
                    FROM read_parquet('{sources[name][0]}')
                    WHERE symbol IN (SELECT symbol FROM ref)),
                paired AS (SELECT o.r AS ours, t.r AS theirs FROM ours o JOIN ref_r t
                           USING (symbol, date) WHERE o.r IS NOT NULL AND t.r IS NOT NULL)
                SELECT count(*) AS compared_returns, corr(ours, theirs) AS correlation,
                avg((abs(ours - theirs) <= 0.001)::INT) AS share_within_10bp,
                avg((abs(ours - theirs) > 0.05)::INT) AS share_differing_over_5pct FROM paired"""
            )[0]
        summary["return_check_sample_symbols"] = len(sample)
    write_json_atomic(inventory / "summary.json", summary)
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
