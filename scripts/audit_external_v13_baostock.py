"""Inventario y controles de la descarga de BaoStock (funciona con descargas a medias).

Lee ``<root>/raw`` (un CSV por sesión, solo < 2024) y escribe en ``<root>/inventory``:

* ``by_code_year.csv`` y ``by_code.csv``: filas, días negociados, suspendidos y en ST por valor;
* ``summary.json``: tramo descargado, valores excluidos presentes, controles de coherencia y
  contraste de rentabilidades con las series del universo actual (FinMultiTime/Yahoo).

Uso:
    python scripts/audit_external_v13_baostock.py [--root DIR] [--finmultitime DIR] [--panels DIR]
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    SEAL_ISO,
    SealViolation,
    utc_now_iso,
    write_json_atomic,
)

DEFAULT_PANELS = Path.home() / ".local" / "state" / "mars-titan" / "dataset_v13_launch" / "panels"
SERIES_ZIP = "raw/time_series/HS300_time_series.zip"


def universe_ticker(code: str) -> str:
    """Código de BaoStock (``sh.600519``) con la forma del universo (``600519.SS``)."""
    market, _, number = code.partition(".")
    return f"{number}.{'SS' if market == 'sh' else 'SZ'}"


def read_reference_series(archive_path: Path, tickers: list[str], first_day: str) -> list[tuple]:
    """Cierres ajustados del universo actual: fechas desde ``first_day`` y anteriores al sello."""
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        names = {name.rsplit("/", 1)[-1].removesuffix(".csv"): name for name in archive.namelist()}
        for ticker in tickers:
            member = names.get(ticker)
            if member is None:
                continue
            with archive.open(member) as handle:
                reader = io.TextIOWrapper(handle, encoding="utf-8", errors="replace")
                reader.readline()
                for line in reader:
                    day = line[:10]
                    if not (first_day <= day < SEAL_ISO):
                        continue
                    cells = line.split(",")
                    if len(cells) >= 5:
                        rows.append((ticker, day, float(cells[4])))
    return rows


def main(argv: list[str] | None = None) -> int:
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "baostock")
    parser.add_argument("--finmultitime", type=Path, default=DEFAULT_EXTERNAL_ROOT / "finmultitime")
    parser.add_argument("--panels", type=Path, default=DEFAULT_PANELS)
    arguments = parser.parse_args(argv)
    raw = arguments.root / "raw"
    out = arguments.root / "inventory"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(str(path) for path in (raw / "daily_k").glob("*/*.csv.gz"))
    if not files:
        print("todavía no hay sesiones descargadas", file=sys.stderr)
        return 1
    if any(Path(path).name[:10] >= SEAL_ISO for path in files):
        raise SealViolation("hay ficheros de sesiones no permitidas en disco")
    connection = duckdb.connect()
    connection.execute("SET threads = 6")
    connection.execute(
        f"""CREATE TABLE k AS SELECT * FROM read_csv({files!r}, header = true, all_varchar = true)
        WHERE date < '{SEAL_ISO}'"""
    )
    connection.execute(
        f"""CREATE TABLE basic AS SELECT * FROM read_csv('{raw / "stock_basic_sealed.csv"}',
        header = true, all_varchar = true)"""
    )
    connection.execute(
        f"""CREATE TABLE calendar AS SELECT calendar_date AS day FROM read_csv(
        '{raw / "trade_dates.csv"}', header = true, all_varchar = true)
        WHERE is_trading_day = '1' AND calendar_date < '{SEAL_ISO}'"""
    )

    def query(sql: str) -> list[dict[str, Any]]:
        cursor = connection.execute(sql)
        names = [item[0] for item in cursor.description]
        return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]

    latest = query("SELECT max(date) AS last_day FROM k")[0]["last_day"]
    if latest >= SEAL_ISO:
        raise SealViolation("la tabla de velas contiene fechas no permitidas")
    connection.execute(
        f"""COPY (SELECT code, left(date, 4) AS year, count(*) AS n_rows,
        sum((tradestatus = '1')::INT) AS traded_days,
        sum((tradestatus = '0')::INT) AS suspended_days,
        sum((isST = '1')::INT) AS st_days, min(date) AS first_date, max(date) AS last_date
        FROM k GROUP BY ALL ORDER BY ALL) TO '{out / "by_code_year.csv"}' (HEADER, DELIMITER ',')"""
    )
    connection.execute(
        f"""COPY (SELECT k.code, count(*) AS n_rows, min(k.date) AS first_date_downloaded,
        max(k.date) AS last_date_downloaded, sum((tradestatus = '0')::INT) AS suspended_days,
        sum((isST = '1')::INT) AS st_days, any_value(b.ipoDate) AS ipo_date,
        any_value(b.outDate) AS delisted_date, any_value(b.type) AS security_type,
        any_value(b.code_name_if_delisted) AS name_if_delisted
        FROM k LEFT JOIN basic b USING (code) GROUP BY k.code ORDER BY k.code)
        TO '{out / "by_code.csv"}' (HEADER, DELIMITER ',')"""
    )
    summary: dict[str, Any] = {"written_utc": utc_now_iso(), "seal": f"solo sesiones < {SEAL_ISO}"}
    summary["progress"] = query(
        """WITH got AS (SELECT DISTINCT date AS day FROM k),
        missing AS (SELECT max(day) AS newest_missing FROM calendar
                    WHERE day NOT IN (SELECT day FROM got))
        SELECT (SELECT count(*) FROM calendar) AS sessions_expected,
        (SELECT count(*) FROM got) AS sessions_downloaded,
        (SELECT min(day) FROM got) AS oldest_downloaded,
        (SELECT max(day) FROM got) AS newest_downloaded,
        (SELECT newest_missing FROM missing) AS newest_missing_session,
        (SELECT count(*) FROM k) AS rows, (SELECT count(DISTINCT code) FROM k) AS codes"""
    )[0]
    summary["listing_sheet"] = query(
        """SELECT type AS security_type, count(*) AS securities,
        sum((listed_at_seal = '0')::INT) AS delisted_before_seal, min(ipoDate) AS first_listing,
        max(ipoDate) AS last_listing FROM basic GROUP BY 1 ORDER BY 1"""
    )
    summary["delisted_by_year"] = query(
        """SELECT left(outDate, 4) AS year, count(*) AS stocks FROM basic
        WHERE type = '1' AND listed_at_seal = '0' GROUP BY 1 ORDER BY 1"""
    )
    summary["delisted_inside_downloaded_range"] = query(
        """WITH span AS (SELECT min(date) AS first_day, max(date) AS last_day FROM k),
        gone AS (SELECT code, outDate FROM basic, span
                 WHERE type = '1' AND listed_at_seal = '0' AND outDate > first_day)
        SELECT count(DISTINCT gone.code) AS delisted_after_range_start,
        count(DISTINCT k.code) AS of_which_with_bars_downloaded
        FROM gone LEFT JOIN k USING (code)"""
    )[0]
    summary["consistency"] = query(
        """SELECT count(*) AS rows, count(*) - count(DISTINCT code || date) AS duplicate_keys,
        sum((code NOT IN (SELECT code FROM basic))::INT) AS rows_with_code_missing_in_sheet,
        sum((TRY_CAST(low AS DOUBLE) > TRY_CAST(high AS DOUBLE))::INT) AS low_above_high,
        sum((TRY_CAST(close AS DOUBLE) > TRY_CAST(high AS DOUBLE) + 1e-9
             OR TRY_CAST(close AS DOUBLE) < TRY_CAST(low AS DOUBLE) - 1e-9)::INT)
            AS close_outside_range,
        sum((tradestatus = '0' AND TRY_CAST(volume AS DOUBLE) > 0)::INT) AS suspended_with_volume,
        sum((tradestatus = '0')::INT) AS suspended_rows, sum((isST = '1')::INT) AS st_rows,
        sum((peTTM = '' OR peTTM IS NULL)::INT) AS rows_without_pe,
        sum((turn = '' OR turn IS NULL)::INT) AS rows_without_turnover FROM k"""
    )[0]
    summary["rows_per_session"] = query(
        """WITH per AS (SELECT date, count(*) AS n FROM k GROUP BY 1)
        SELECT left(date, 4) AS year, count(*) AS sessions, min(n) AS min_rows, max(n) AS max_rows
        FROM per GROUP BY 1 ORDER BY 1"""
    )
    factor_files = sorted(str(path) for path in (raw / "adjust_factor").glob("*/*.csv"))
    if factor_files:
        summary["adjust_factors"] = query(
            f"""SELECT count(*) AS events, count(DISTINCT code) AS codes,
            min(dividOperateDate) AS first_event, max(dividOperateDate) AS last_event
            FROM read_csv({factor_files!r}, header = true, all_varchar = true, union_by_name = true)
            WHERE dividOperateDate < '{SEAL_ISO}'"""
        )[0]

    tickers_path = arguments.panels / "CN" / "tickers.json"
    series_zip = arguments.finmultitime / SERIES_ZIP
    if tickers_path.is_file() and series_zip.is_file():
        tickers = json.loads(tickers_path.read_text(encoding="utf-8"))
        first_day = summary["progress"]["oldest_downloaded"]
        reference = read_reference_series(series_zip, tickers, first_day)
        reference_table = pa.table(
            {
                "ticker": [row[0] for row in reference],
                "day": [row[1] for row in reference],
                "adj_close": [row[2] for row in reference],
            }
        )
        connection.register("reference_table", reference_table)
        connection.execute("CREATE TABLE ref AS SELECT * FROM reference_table")
        connection.create_function("universe_ticker", universe_ticker, ["VARCHAR"], "VARCHAR")
        summary["universe_cross_check"] = query(
            """WITH ours AS (SELECT universe_ticker(code) AS ticker, date AS day,
                            TRY_CAST(close AS DOUBLE)
                            / NULLIF(TRY_CAST(preclose AS DOUBLE), 0) - 1 AS r,
                            tradestatus FROM k),
            theirs AS (SELECT ticker, day,
                       adj_close / lag(adj_close) OVER (PARTITION BY ticker ORDER BY day) - 1
                       AS r FROM ref),
            paired AS (SELECT o.r AS ours, t.r AS theirs FROM ours o
                       JOIN theirs t USING (ticker, day)
                     WHERE t.r IS NOT NULL AND o.r IS NOT NULL AND o.tradestatus = '1')
            SELECT (SELECT count(DISTINCT ticker) FROM ref) AS universe_tickers_in_reference,
            (SELECT count(DISTINCT ticker) FROM ours WHERE ticker IN (SELECT ticker FROM ref))
                AS of_which_in_baostock,
            count(*) AS compared_returns, corr(ours, theirs) AS correlation,
            avg((abs(ours - theirs) <= 0.0005)::INT) AS share_within_5bp,
            avg((abs(ours - theirs) > 0.01)::INT) AS share_differing_over_1pct,
            median(abs(ours - theirs)) AS median_abs_gap FROM paired"""
        )[0]
    write_json_atomic(out / "summary.json", summary)
    json.dump(summary, sys.stdout, ensure_ascii=False, indent=2, default=str)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
