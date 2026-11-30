"""Pruebas de la lógica de fechas y del sello 2024 de los scripts external_v13."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import audit_external_v13_finmultitime as audit  # noqa: E402
import fetch_external_v13_baostock as baostock  # noqa: E402
import fetch_external_v13_binance_vision as binance  # noqa: E402
import fetch_external_v13_common as common  # noqa: E402
import fetch_external_v13_us_delisted as us_delisted  # noqa: E402


def test_seal_constants_agree() -> None:
    assert common.day_int(common.SEAL_DATE) == common.SEAL_DAY_INT == 19723
    seal_instant = dt.datetime(2024, 1, 1, tzinfo=dt.UTC)
    assert int(seal_instant.timestamp() * 1000) == common.SEAL_EPOCH_MS
    assert common.day_int(common.LAST_ALLOWED_DATE) == 19722


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (dt.date(2023, 12, 31), True),
        (dt.date(2024, 1, 1), False),
        ("2023-12-31 23:59:59", True),
        ("2024-01-01", False),
        ("2023-12-31T23:00:00-05:00", True),
        (dt.datetime(2023, 12, 31, 23, 0, tzinfo=dt.timezone(dt.timedelta(hours=-5))), False),
        (dt.datetime(2024, 1, 1, 7, 0, tzinfo=dt.timezone(dt.timedelta(hours=8))), True),
        (dt.datetime(2023, 12, 31, 23, 59), True),
        (None, False),
        ("sin fecha", False),
        ("31/12/2023", False),
    ],
)
def test_is_pre_seal_fails_closed(value: object, expected: bool) -> None:
    assert common.is_pre_seal(value) is expected  # type: ignore[arg-type]


def test_require_pre_seal_raises_on_the_first_forbidden_day() -> None:
    common.require_pre_seal("2023-12-29")
    with pytest.raises(common.SealViolation):
        common.require_pre_seal("2024-01-01", "prueba")
    with pytest.raises(common.SealViolation):
        common.require_pre_seal(None)


def test_epoch_ms_boundary() -> None:
    assert common.epoch_ms_is_pre_seal(common.SEAL_EPOCH_MS - 1)
    assert not common.epoch_ms_is_pre_seal(common.SEAL_EPOCH_MS)
    assert not common.epoch_ms_is_pre_seal(-1)


def test_months_never_pass_december_2023() -> None:
    months = common.months_until_seal((2023, 10), (2025, 3))
    assert months == [(2023, 10), (2023, 11), (2023, 12)]
    assert common.months_until_seal((2017, 12), (2018, 2)) == [(2017, 12), (2018, 1), (2018, 2)]
    assert common.months_until_seal((2024, 1)) == []
    with pytest.raises(ValueError, match="mes fuera de rango"):
        common.months_until_seal((2020, 13))


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("data/spot/monthly/klines/BTCUSDT/1d/BTCUSDT-1d-2023-12.zip", True),
        ("BTCUSDT-1d-2023-12.zip.CHECKSUM", True),
        ("BTCUSDT-1d-2024-01.zip", False),
        ("BTCUSDT-fundingRate-2019-09.zip", True),
        ("BTCUSDT-1d-2023-13.zip", False),
        ("BTCUSDT-1d-2023-12-31.zip", False),
        ("BTCUSDT-1d.zip", False),
    ],
)
def test_archive_month_gate(name: str, expected: bool) -> None:
    assert common.archive_is_pre_seal(name) is expected


def test_clamp_end_date() -> None:
    assert common.clamp_end_date(dt.date(2026, 11, 29)) == dt.date(2023, 12, 31)
    assert common.clamp_end_date(dt.date(2020, 5, 1)) == dt.date(2020, 5, 1)


def test_git_blob_and_sha256(tmp_path: Path) -> None:
    payload = b"hello\n"
    assert common.git_blob_sha1(payload) == "ce013625030ba8dba906f756967f9e9ca394464a"
    target = tmp_path / "f.bin"
    target.write_bytes(payload)
    assert common.sha256_file(target) == common.sha256_bytes(payload)


@pytest.mark.parametrize(
    ("symbol", "market", "expected"),
    [
        ("BTCUSDT", "spot", True),
        ("BTCUSDT", "um", True),
        ("1000SHIBUSDT", "um", True),
        ("BTCUSDT_231229", "um", False),
        ("ETHBTC", "spot", False),
        ("USDT", "spot", False),
        ("USDTTRY", "spot", False),
    ],
)
def test_usdt_symbol_filter(symbol: str, market: str, expected: bool) -> None:
    assert binance.is_usdt_symbol(symbol, market) is expected


def test_checksum_must_name_the_expected_file() -> None:
    digest = "a" * 64
    assert binance.parse_checksum(f"{digest}  X-1d-2023-12.zip\n", "X-1d-2023-12.zip") == digest
    with pytest.raises(ValueError, match="se esperaba"):
        binance.parse_checksum(f"{digest}  OTHER.zip\n", "X-1d-2023-12.zip")
    with pytest.raises(ValueError, match="ilegible"):
        binance.parse_checksum("no es un checksum", "X-1d-2023-12.zip")


def test_listing_keeps_only_pre_seal_archives() -> None:
    def entry(key: str) -> str:
        return (
            f"<Contents><Key>{key}</Key><LastModified>2024-02-01T00:00:00.000Z</LastModified>"
            f"<ETag>&quot;abc&quot;</ETag><Size>10</Size></Contents>"
        )

    base = "data/spot/monthly/klines/X/1d/X-1d-"
    page = (
        "<ListBucketResult><IsTruncated>false</IsTruncated>"
        + entry(f"{base}2023-12.zip")
        + entry(f"{base}2023-12.zip.CHECKSUM")
        + entry(f"{base}2024-01.zip")
        + entry(f"{base}2024-01.zip.CHECKSUM")
        + entry(f"{base}2023-11.zip")
        + "</ListBucketResult>"
    )
    objects, prefixes, marker = binance.parse_listing(page)
    assert marker is None and prefixes == [] and len(objects) == 5
    selected = binance.select_archives(objects)
    assert [item["key"] for item in selected] == [f"{base}2023-11.zip", f"{base}2023-12.zip"]
    assert [item["has_checksum"] for item in selected] == [False, True]
    assert selected[1]["etag"] == "abc"


def test_listing_continuation_marker() -> None:
    page = (
        "<ListBucketResult><NextMarker>data/spot/monthly/klines/DFETH/</NextMarker>"
        "<IsTruncated>true</IsTruncated>"
        "<CommonPrefixes><Prefix>data/spot/monthly/klines/BTCUSDT/</Prefix></CommonPrefixes>"
        "</ListBucketResult>"
    )
    _, prefixes, marker = binance.parse_listing(page)
    assert prefixes == ["data/spot/monthly/klines/BTCUSDT/"]
    assert marker == "data/spot/monthly/klines/DFETH/"


def test_trading_days_are_clamped_to_the_seal() -> None:
    calendar = [
        ["2023-12-28", "1"],
        ["2023-12-29", "1"],
        ["2023-12-30", "0"],
        ["2024-01-02", "1"],
    ]
    days = baostock.trading_days(calendar, dt.date(1990, 12, 19), dt.date(2026, 1, 1))
    assert days == ["2023-12-28", "2023-12-29"]


def test_stock_basic_is_sealed() -> None:
    rows = [
        ["sh.600001", "邯郸钢铁", "1998-01-22", "2009-12-29", "1", "0"],
        ["sh.600000", "浦发银行", "1999-11-10", "", "1", "1"],
        ["sz.000999", "退市某某", "2001-05-08", "2025-06-30", "1", "0"],
        ["sh.688999", "新股", "2024-03-01", "", "1", "1"],
        ["sz.300999", "", "", "", "1", "1"],
    ]
    sealed = baostock.seal_stock_basic(rows)
    assert sealed == [
        ["sh.600000", "", "1999-11-10", "", "1", "1"],
        ["sh.600001", "邯郸钢铁", "1998-01-22", "2009-12-29", "1", "0"],
        ["sz.000999", "", "2001-05-08", "", "1", "1"],
    ]


def test_daily_rows_must_belong_to_the_requested_pre_seal_session() -> None:
    row = ["2023-12-29", "sh.600000"] + ["1"] * 16
    baostock.validate_k_rows([row], "2023-12-29")
    with pytest.raises(common.SealViolation):
        baostock.validate_k_rows([["2024-01-02", "sh.600000"] + ["1"] * 16], "2023-12-29")
    with pytest.raises(common.SealViolation):
        baostock.validate_k_rows([], "2024-01-02")
    with pytest.raises(baostock.ProviderError):
        baostock.validate_k_rows([["2023-12-29", "bj.430047"] + ["1"] * 16], "2023-12-29")


def test_only_the_backward_factor_is_kept() -> None:
    rows = [["sh.600000", "2015-06-23", "0.663792", "6.295967", "6.295967"]]
    assert baostock.keep_factor_rows(rows, "2015-06-23") == [
        ["sh.600000", "2015-06-23", "6.295967"]
    ]
    with pytest.raises(common.SealViolation):
        baostock.keep_factor_rows(rows, "2015-06-24")


def test_china_date_uses_utc_plus_eight() -> None:
    assert baostock.china_date(dt.datetime(2026, 11, 29, 16, 0, tzinfo=dt.UTC)) == "2026-11-30"
    assert baostock.china_date(dt.datetime(2026, 11, 29, 15, 59, tzinfo=dt.UTC)) == "2026-11-29"


def test_output_paths_are_grouped_by_year(tmp_path: Path) -> None:
    assert baostock.k_path(tmp_path, "2023-12-29") == tmp_path / "daily_k/2023/2023-12-29.csv.gz"
    assert baostock.factor_path(tmp_path, "1990-12-19") == (
        tmp_path / "adjust_factor/1990/1990-12-19.csv"
    )
    assert baostock.gzip_bytes(b"x") == baostock.gzip_bytes(b"x")


def test_pre_seal_day_reads_only_dated_text() -> None:
    assert audit.pre_seal_day("2023-12-31 23:59:59") == "2023-12-31"
    assert audit.pre_seal_day("2024-01-01 00:00:00") is None
    assert audit.pre_seal_day(float("nan")) is None
    assert audit.pre_seal_day("20231231") is None
    assert audit._compact_pre_seal("20231231") == "2023-12-31"
    assert audit._compact_pre_seal("20240930") is None
    assert audit._compact_pre_seal(None) is None


def test_title_helpers() -> None:
    assert audit.normalize_title("Apple's Q4: Beats & Raises!") == "apple s q4 beats raises"
    words, overlap = audit.title_body_overlap(
        "Apple reports record quarterly revenue", "Apple today reported record revenue."
    )
    assert words == 5 and overlap == pytest.approx(3 / 5)
    words, overlap = audit.title_body_overlap(
        "Apple reports record quarterly revenue", "Cognizant earnings were adjusted for costs."
    )
    assert words == 5 and overlap == 0.0
    assert np.isnan(audit.title_body_overlap("Up 5%", "anything")[1])
    assert audit.max_year_mentioned("guidance for fiscal 2017 and 2015") == 2017
    assert audit.max_year_mentioned("no years here") == 0


def test_cn_ticker_and_source_keys() -> None:
    assert audit.cn_ticker("600519.SH") == "600519.SS"
    assert audit.cn_ticker("000001.SZ") == "000001.SZ"
    assert audit._source_key("text/sp500_news/AAPL.jsonl") == "sp500_news/AAPL.jsonl"
    assert audit._source_key("hs300news_summary/600519.SH_贵州茅台.jsonl") == (
        "hs300news_summary/600519.SH"
    )
    assert audit._source_key("text/hs300news_summary/600519.SH_x.jsonl") == (
        "hs300news_summary/600519.SH"
    )


def test_session_mapping_is_strict_for_date_only_news() -> None:
    epochs = np.array([100, 101, 104], dtype=np.int64)
    days = np.array([99, 100, 101, 102, 104], dtype=np.int64)
    assert audit.session_index_after(epochs, days).tolist() == [0, 1, 2, 2, 3]
    assert audit.session_index_on_or_after(epochs, days).tolist() == [0, 0, 1, 2, 2]


def test_coverage_matrix_ignores_unknown_tickers_and_out_of_range_days() -> None:
    panel = {
        "index": {"A": 0, "B": 1},
        "epochs": np.array([19000, 19001, 19004], dtype=np.int64),
        "active": np.ones((3, 2), dtype=bool),
        "years": np.array([2022, 2022, 2022]),
    }
    day = (dt.date(1970, 1, 1) + dt.timedelta(days=19000)).isoformat()
    last = (dt.date(1970, 1, 1) + dt.timedelta(days=19004)).isoformat()
    matrix = audit.coverage_matrix(panel, ["A", "ZZZ", "B"], [day, day, last], strictly_after=True)
    assert matrix.tolist() == [[False, False], [True, False], [False, False]]
    summary = audit.coverage_summary(panel, {"fuente": matrix})
    assert summary["active_stock_days"] == 6
    assert summary["sources"]["fuente"]["stock_days"] == 1
    with pytest.raises(common.SealViolation):
        audit.coverage_matrix(panel, ["A"], ["2024-01-01"], strictly_after=True)


@pytest.mark.parametrize(
    ("period_end", "expected"),
    [
        ("20230331", "2023-05-01"),
        ("20230630", "2023-09-01"),
        ("20230930", "2023-11-01"),
        ("20231231", "2024-05-01"),
        ("20230815", None),
        ("2023-09-30", None),
    ],
)
def test_chinese_statements_use_the_legal_deadline(period_end: str, expected: str | None) -> None:
    assert audit.statutory_availability(period_end) == expected


def test_dated_rows_after_the_seal_are_dropped_in_transit() -> None:
    rows = [["AAPL", "2020-08-31", "4", "1"], ["X", "2024-06-10", "10", "1"], ["Y", "", "2", "1"]]
    assert us_delisted.seal_dated_rows(rows, 1) == [["AAPL", "2020-08-31", "4", "1"]]


def test_symbol_sheet_keeps_present_day_fields_only_for_symbols_gone_before_the_seal() -> None:
    header = ["act_symbol", "security_name", "listing_exchange", "is_etf", "last_seen"]
    rows = [
        ["TWTR", "Twitter, Inc.", "N", "0", "2022-10-27"],
        ["AAPL", "Apple Inc.", "Q", "0", "2026-11-27"],
        ["LATE", "Gone later", "N", "0", "2025-02-03"],
    ]
    kept_header, kept = us_delisted.seal_symbol_rows(header, rows)
    assert kept_header[:3] == ["act_symbol", "is_etf", "last_seen_before_seal"]
    assert kept == [
        ["AAPL", "0", "", "", ""],
        ["LATE", "0", "", "", ""],
        ["TWTR", "0", "2022-10-27", "Twitter, Inc.", "N"],
    ]


def test_index_membership_is_sealed() -> None:
    rows = [
        ["AABA", "1999-12-08", "2017-06-19"],
        ["AAL", "2015-03-23", "2024-09-23"],
        ["NEW", "2024-03-18", ""],
        ["AAPL", "1996-01-02", ""],
    ]
    assert us_delisted.seal_membership_rows(rows) == [
        ["AABA", "1999-12-08", "2017-06-19"],
        ["AAL", "2015-03-23", ""],
        ["AAPL", "1996-01-02", ""],
    ]
