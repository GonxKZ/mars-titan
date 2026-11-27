"""Offline hermetic tests for Wave-9A US Historical PIT Data Harvester v9.

Zero live network calls. Verifies every strict ML4T Point-in-Time invariant:
  - SEC XBRL `available_epoch = filed_epoch + 1` (NEVER fiscal `end` date)
  - Rejection of `filed >= 2024-01-01`, `end >= 2024-01-01`, and strict `filed < end`
  - Comparative restatement non-retroactivity & late-amendment non-regression
  - Survivorship-free multi-CIK stitching & ETF/operating-stock classification
  - SEC `master.idx` 6-channel parser aligned on `Date_Filed + 1d` & `< 2024` seal
  - FNSPID timezone rules: `America/New_York` `>= 16:00 ET` -> next trading session `t+1`,
    `< 16:00 ET` -> same trading day, and `00:00:00 UTC` / date-only -> ALWAYS `+1` trading day!
  - Deterministic, zero-lookahead Loughran-McDonald academic financial lexicon scoring
  - Reuters strict US exchange RIC extraction `(AAPL.O)` / `<IBM.N>`
  - Robert Shiller `ie_data` (`YYYY.MM` `.1` == Oct, `+35d` PIT lag, `< 2024` seal) & FRED pre-2000
    warmed macro alignment (`~100%` coverage starting on `2000-01-03`, `0` NaN/Inf)
"""

from __future__ import annotations

import datetime
import io
import json
import zipfile
from typing import Any

import numpy as np
import pytest

from mars_titan.data.external_multimodal_harvester_sota import (
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _iso_to_epoch_day,
)
from mars_titan.data.us_historical_pit_harvester_v9 import (
    US_SEC_EVENT_NAMES,
    US_SEC_FUND_CONCEPT_NAMES,
    align_long_macro_pre2000_pit,
    align_sec_v9_to_panel,
    classify_sec_form_channel,
    classify_sec_issuer_entity,
    extract_reuters_ric_tickers,
    harvest_sec_master_idx_96_quarters,
    map_news_timestamp_pit_us,
    parse_company_tickers_exchange_json,
    parse_company_tickers_mf_json,
    parse_fred_csv_pre2024,
    parse_sec_companyfacts_v9,
    parse_sec_master_idx_lines,
    parse_sec_ticker_txt,
    parse_shiller_date_token,
    parse_shiller_ie_data_csv,
    parse_shiller_ie_data_xlsx,
    score_text_loughran_mcdonald,
    stream_parse_companyfacts_zip,
    stream_parse_submissions_zip,
    stream_process_fnspid_csv,
)


def _make_weekdays(start: str, end: str) -> tuple[list[str], np.ndarray]:
    d0 = datetime.date.fromisoformat(start)
    d1 = datetime.date.fromisoformat(end)
    dates: list[str] = []
    cur = d0
    while cur <= d1:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur += datetime.timedelta(days=1)
    epochs = np.asarray([_iso_to_epoch_day(s) for s in dates], dtype=np.int32)
    return dates, epochs


def _make_sec_companyfacts_json(
    facts_by_ns: dict[str, dict[str, Any]],
) -> bytes:
    return json.dumps({"cik": 320193, "entityName": "TEST CORP", "facts": facts_by_ns}).encode(
        "utf-8"
    )


# ---------------------------------------------------------------------------
# 1. SEC EDGAR XBRL PIT Fundamentals Invariants
# ---------------------------------------------------------------------------


def test_sec_companyfacts_strict_pit_filed_plus_1d_and_rejections() -> None:
    raw = _make_sec_companyfacts_json(
        {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            # Valid pre-2024 10-K: end 2019-12-31, filed 2020-02-03 -> avail 02-04
                            {
                                "end": "2019-12-31",
                                "filed": "2020-02-03",
                                "form": "10-K",
                                "accn": "0001-20-0001",
                                "val": 1000.0,
                            },
                            # INVALID: filed < end (MUST be strictly dropped!)
                            {
                                "end": "2020-03-31",
                                "filed": "2020-03-30",
                                "form": "10-Q",
                                "accn": "0001-20-BAD1",
                                "val": 999999.0,
                            },
                            # INVALID: filed >= 2024-01-01 (MUST be dropped!)
                            {
                                "end": "2023-12-31",
                                "filed": "2024-02-01",
                                "form": "10-K",
                                "accn": "0001-24-0001",
                                "val": 888888.0,
                            },
                            # INVALID: filed == 2023-12-31 -> avail == 2024-01-01 (MUST be dropped!)
                            {
                                "end": "2023-09-30",
                                "filed": "2023-12-31",
                                "form": "10-Q",
                                "accn": "0001-23-LAST",
                                "val": 777777.0,
                            },
                            # INVALID: end >= 2024-01-01 (MUST be dropped!)
                            {
                                "end": "2024-01-01",
                                "filed": "2023-12-20",
                                "form": "10-K",
                                "accn": "0001-23-BAD2",
                                "val": 666666.0,
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            # 10-Q with BOTH 3-month (90d) and 9-month YTD (270d): prefer 90d!
                            {
                                "start": "2020-01-01",
                                "end": "2020-09-30",
                                "filed": "2020-11-02",
                                "form": "10-Q",
                                "accn": "0001-20-Q3",
                                "val": 900.0,
                            },
                            {
                                "start": "2020-07-01",
                                "end": "2020-09-30",
                                "filed": "2020-11-02",
                                "form": "10-Q",
                                "accn": "0001-20-Q3",
                                "val": 310.0,
                            },
                        ]
                    }
                },
            },
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {
                                "end": "2019-12-31",
                                "filed": "2020-02-03",
                                "form": "10-K",
                                "accn": "0001-20-0001",
                                "val": 50_000_000.0,
                            }
                        ]
                    }
                }
            },
        }
    )

    recs, counts = parse_sec_companyfacts_v9(raw, cik="0000320193", processing_buffer_days=1)
    assert counts["n_filed_lt_end_dropped"] == 1
    assert counts["n_sealed_2024_dropped"] >= 2
    assert len(recs) == 2

    r0, r1 = recs
    assert r0.filed_epoch == _iso_to_epoch_day("2020-02-03")
    assert r0.available_epoch == _iso_to_epoch_day("2020-02-04")
    assert r0.values[US_SEC_FUND_CONCEPT_NAMES.index("assets")] == pytest.approx(1000.0)
    assert r0.values[
        US_SEC_FUND_CONCEPT_NAMES.index("common_stock_shares_outstanding")
    ] == pytest.approx(50_000_000.0)

    # Confirm 3-month quarterly revenue (310) beat 9-month YTD (900) inside 10-Q!
    assert r1.values[US_SEC_FUND_CONCEPT_NAMES.index("revenues")] == pytest.approx(310.0)

    # Strict fail mode raises SealedHoldoutViolationError on >= 2024 records
    with pytest.raises(SealedHoldoutViolationError):
        parse_sec_companyfacts_v9(raw, cik="0000320193", strict_fail_on_2024=True)

    # Alignment checks: NOT visible on end (2019-12-31) or filed (2020-02-03),
    # FIRST visible on available_epoch = filed + 1d (2020-02-04)!
    dates, epochs = _make_weekdays("2019-12-30", "2020-11-10")
    aligned = align_sec_v9_to_panel({"AAPL": recs}, ["AAPL"], epochs)
    idx_end = dates.index("2019-12-31")
    idx_filed = dates.index("2020-02-03")
    idx_avail = dates.index("2020-02-04")

    assert aligned["observed_mask"][idx_end, 0] == 0
    assert aligned["observed_mask"][idx_filed, 0] == 0
    assert aligned["observed_mask"][idx_avail, 0] == 1
    assert aligned["filing_day_mask"][idx_avail, 0] == 1
    assert aligned["staleness_days"][idx_avail, 0] == pytest.approx(0.0)
    assert aligned["fundamentals"][idx_avail, 0, 0] == pytest.approx(1000.0)
    assert aligned["audit"]["n_lookahead_violations"] == 0
    assert aligned["audit"]["n_nan_or_inf"] == 0


def test_sec_comparative_restatement_non_retroactivity_and_late_amendment_guard() -> None:
    """Comparative prior-year numbers in later filings NEVER overwrite earlier dates, AND a late
    amendment to an already-superseded year does NOT clobber newer fiscal period data!"""
    raw = _make_sec_companyfacts_json(
        {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            # 1) Original 2019 10-K filed 2020-02-03 -> Assets = 100.0
                            {
                                "end": "2019-12-31",
                                "filed": "2020-02-03",
                                "form": "10-K",
                                "accn": "A-2019-ORIG",
                                "val": 100.0,
                            },
                            # 2) Same-period 2019 10-K/A filed 2020-05-04 -> restated Assets = 105.0
                            {
                                "end": "2019-12-31",
                                "filed": "2020-05-04",
                                "form": "10-K/A",
                                "accn": "A-2019-AMEND1",
                                "val": 105.0,
                            },
                            # 3) 2020 10-K filed 2021-02-01 reports BOTH restated comparative 2019
                            #    (108.0) AND current 2020 (150.0)
                            {
                                "end": "2019-12-31",
                                "filed": "2021-02-01",
                                "form": "10-K",
                                "accn": "A-2020-ORIG",
                                "val": 108.0,
                            },
                            {
                                "end": "2020-12-31",
                                "filed": "2021-02-01",
                                "form": "10-K",
                                "accn": "A-2020-ORIG",
                                "val": 150.0,
                            },
                            # 4) Late 2019 10-K/A filed 2021-04-05 (after 2020 10-K) with 109.0
                            {
                                "end": "2019-12-31",
                                "filed": "2021-04-05",
                                "form": "10-K/A",
                                "accn": "A-2019-LATE",
                                "val": 109.0,
                            },
                        ]
                    }
                }
            }
        }
    )

    recs, _ = parse_sec_companyfacts_v9(raw, cik="0000123456")
    dates, epochs = _make_weekdays("2020-02-01", "2021-04-15")
    aligned = align_sec_v9_to_panel({"TEST": recs}, ["TEST"], epochs)
    assets = aligned["fundamentals"][:, 0, 0]

    # Before 2020-05-05 (when 10-K/A becomes available): MUST still see original 100.0!
    assert assets[dates.index("2020-02-04")] == pytest.approx(100.0)
    assert assets[dates.index("2020-05-04")] == pytest.approx(100.0)
    # On/after 2020-05-05: causally sees restated 105.0 (NEVER 108.0 from 2021 filing!)
    assert assets[dates.index("2020-05-05")] == pytest.approx(105.0)
    assert assets[dates.index("2021-02-01")] == pytest.approx(105.0)
    # On/after 2021-02-02: sees 2020 10-K Assets = 150.0
    assert assets[dates.index("2021-02-02")] == pytest.approx(150.0)
    # After late 2019 amendment on 2021-04-06: MUST KEEP 2020's 150.0 (no regression to 109.0!)
    assert assets[dates.index("2021-04-06")] == pytest.approx(150.0)


def test_submissions_and_companyfacts_zip_streaming_and_multi_cik_stitching() -> None:
    """Verify ZipFile streaming (no disk extraction), ETF vs operating classification, and
    non-overlapping predecessor/successor CIK stitching (like Google -> Alphabet)."""
    ex_json = json.dumps(
        {
            "fields": ["cik", "name", "ticker", "exchange"],
            "data": [[1652044, "Alphabet Inc.", "GOOGL", "Nasdaq"]],
        }
    ).encode("utf-8")
    mf_json = json.dumps(
        {
            "fields": ["cik", "seriesId", "classId", "symbol"],
            "data": [[1100663, "S000001", "C000001", "SPY"]],
        }
    ).encode("utf-8")

    ex_map = parse_company_tickers_exchange_json(ex_json)
    txt_map = parse_sec_ticker_txt(b"altr\t1701732\n")
    mf_map = parse_company_tickers_mf_json(mf_json)
    assert ex_map["GOOGL"]["cik"] == "0001652044"
    assert txt_map["ALTR"] == ["0001701732"]
    assert mf_map["SPY"] == "0001100663"

    sub_buf = io.BytesIO()
    with zipfile.ZipFile(sub_buf, "w") as zf:
        # Delisted/acquired issuer with cleared `"tickers":[]` in submissions.zip, recovered via
        # historical SEC include/ticker.txt!
        zf.writestr(
            "CIK0001701732.json",
            json.dumps(
                {
                    "cik": "1701732",
                    "entityType": "operating",
                    "sic": "7372",
                    "name": "Altair Engineering Inc.",
                    "tickers": [],
                    "exchanges": [],
                    "filings": {
                        "recent": {
                            "form": ["10-K", "10-Q"],
                            "filingDate": ["2020-03-02", "2023-11-02"],
                        }
                    },
                }
            ),
        )
        # Predecessor CIK (Google Inc 2004-2015)
        zf.writestr(
            "CIK0001288776.json",
            json.dumps(
                {
                    "cik": "1288776",
                    "entityType": "operating",
                    "sic": "7370",
                    "name": "Google Inc.",
                    "tickers": ["GOOGL"],
                    "exchanges": ["Nasdaq"],
                    "filings": {
                        "recent": {
                            "form": ["10-K", "10-Q"],
                            "filingDate": ["2014-02-12", "2015-07-20"],
                        }
                    },
                }
            ),
        )
        # Successor CIK (Alphabet Inc 2015-2023)
        zf.writestr(
            "CIK0001652044.json",
            json.dumps(
                {
                    "cik": "1652044",
                    "entityType": "operating",
                    "sic": "7370",
                    "name": "Alphabet Inc.",
                    "tickers": ["GOOGL"],
                    "exchanges": ["Nasdaq"],
                    "filings": {
                        "recent": {
                            "form": ["10-K", "10-Q"],
                            "filingDate": ["2016-02-11", "2023-10-25"],
                        }
                    },
                }
            ),
        )
        # Continuation file (MUST be skipped cleanly)
        zf.writestr("CIK0001652044-submissions-001.json", "{}")

    sub_buf.seek(0)
    tk_to_ciks, meta = stream_parse_submissions_zip(
        sub_buf,
        ["GOOGL", "ALTR", "SPY", "UNKNOWN"],
        exchange_map=ex_map,
        ticker_txt_map=txt_map,
        mf_map=mf_map,
    )
    assert tk_to_ciks["GOOGL"] == ["0001652044", "0001288776"]
    assert tk_to_ciks["ALTR"] == ["0001701732"]
    assert meta["GOOGL"]["entity_class"] == "operating_sec_filer"
    assert meta["ALTR"]["entity_class"] == "operating_sec_filer"
    assert meta["ALTR"]["name"] == "Altair Engineering Inc."
    assert meta["SPY"]["entity_class"] == "etf_etn_fund"
    assert meta["UNKNOWN"]["entity_class"] == "unmatched_non_filer_or_delisted"

    # Companyfacts zip with Google 2014 + Alphabet 2016 filings -> stitched cleanly!
    cf_buf = io.BytesIO()
    with zipfile.ZipFile(cf_buf, "w") as zf:
        zf.writestr(
            "CIK0001288776.json",
            _make_sec_companyfacts_json(
                {
                    "us-gaap": {
                        "Assets": {
                            "units": {
                                "USD": [
                                    {
                                        "end": "2013-12-31",
                                        "filed": "2014-02-12",
                                        "form": "10-K",
                                        "accn": "G-2013",
                                        "val": 110_000.0,
                                    }
                                ]
                            }
                        }
                    }
                }
            ),
        )
        zf.writestr(
            "CIK0001652044.json",
            _make_sec_companyfacts_json(
                {
                    "us-gaap": {
                        "Assets": {
                            "units": {
                                "USD": [
                                    {
                                        "end": "2015-12-31",
                                        "filed": "2016-02-11",
                                        "form": "10-K",
                                        "accn": "A-2015",
                                        "val": 147_000.0,
                                    }
                                ]
                            }
                        }
                    }
                }
            ),
        )

    cf_buf.seek(0)
    recs_by_tk, cf_stats = stream_parse_companyfacts_zip(cf_buf, tk_to_ciks)
    assert cf_stats["n_multi_cik_tickers_stitched"] == 1
    assert len(recs_by_tk["GOOGL"]) == 2
    assert recs_by_tk["GOOGL"][0].filed_epoch == _iso_to_epoch_day("2014-02-12")
    assert recs_by_tk["GOOGL"][1].filed_epoch == _iso_to_epoch_day("2016-02-11")


def test_classify_sec_issuer_entity_cases() -> None:
    assert (
        classify_sec_issuer_entity(
            entity_type="operating", sic="3571", name="Apple Inc.", forms_seen=["10-K", "10-Q"]
        )
        == "operating_sec_filer"
    )
    assert (
        classify_sec_issuer_entity(
            entity_type="investment",
            sic="6722",
            name="SPDR S&P 500 ETF Trust",
            forms_seen=["N-CSR"],
        )
        == "etf_etn_fund"
    )
    assert (
        classify_sec_issuer_entity(
            entity_type="", sic="", name="iShares Core ETF", forms_seen=[], in_mf_map=True
        )
        == "etf_etn_fund"
    )


# ---------------------------------------------------------------------------
# 2. SEC EDGAR master.idx 6-Channel Parser & +1d Alignment
# ---------------------------------------------------------------------------


def test_sec_master_idx_parser_channels_and_pit_alignment() -> None:
    assert classify_sec_form_channel("10-K") == 0
    assert classify_sec_form_channel("10-QSB") == 0
    assert classify_sec_form_channel("20-F") == 0
    assert classify_sec_form_channel("8-K") == 1
    assert classify_sec_form_channel("NT 10-K") == 2
    assert classify_sec_form_channel("NT 10-Q") == 2
    assert classify_sec_form_channel("SC 13D/A") == 3
    assert classify_sec_form_channel("SC 13G") == 3
    assert classify_sec_form_channel("4") == 4
    assert classify_sec_form_channel("4/A") == 4
    assert classify_sec_form_channel("S-1") == 5
    assert classify_sec_form_channel("424B5") == 5
    assert classify_sec_form_channel("DEF 14A") is None

    dates, epochs = _make_weekdays("2000-03-29", "2000-04-05")
    events = np.zeros((len(dates), 2, len(US_SEC_EVENT_NAMES)), dtype=np.float32)

    idx_lines = [
        "Description: Master Index",
        "CIK|Company Name|Form Type|Date Filed|Filename",
        "--------------------------------------------------------------------------------",
        # Filed Thursday 2000-03-30 -> available Friday 2000-03-31!
        "320193|APPLE INC|10-K|2000-03-30|edgar/data/320193/a.txt",
        # Filed Friday 2000-03-31 -> available Saturday 2000-04-01 -> mapped to Monday 2000-04-03!
        "320193|APPLE INC|8-K|2000-03-31|edgar/data/320193/b.txt",
        "320193|APPLE INC|NT 10-Q|2000-03-31|edgar/data/320193/c.txt",
        "320193|APPLE INC|SC 13D|2000-03-31|edgar/data/320193/d.txt",
        "320193|APPLE INC|4|2000-03-31|edgar/data/320193/e.txt",
        "320193|APPLE INC|424B2|2000-03-31|edgar/data/320193/f.txt",
        # >= 2024 row -> MUST be dropped!
        "320193|APPLE INC|10-K|2024-01-02|edgar/data/320193/future.txt",
    ]
    st = parse_sec_master_idx_lines(idx_lines, {"0000320193": [0]}, epochs, events)
    assert st["n_sealed_2024_dropped"] == 1
    assert st["n_matched_events"] == 6

    # Nothing leaked onto filing day 2000-03-30!
    assert events[dates.index("2000-03-30"), 0].sum() == 0.0
    # 10-K filed 03-30 lands strictly on 03-31
    assert events[dates.index("2000-03-31"), 0, 0] == 1.0
    assert events[dates.index("2000-03-31"), 0, 1:].sum() == 0.0
    # Friday 03-31 filings land strictly on Monday 2000-04-03
    mon = dates.index("2000-04-03")
    for ch in (1, 2, 3, 4, 5):
        assert events[mon, 0, ch] == 1.0

    # Strict 2024 fail check
    with pytest.raises(SealedHoldoutViolationError):
        parse_sec_master_idx_lines(
            idx_lines, {"0000320193": [0]}, epochs, events, strict_fail_on_2024=True
        )

    # Also test mocked multi-quarter harvest (zero network)
    ev2, mask2, audit2 = harvest_sec_master_idx_96_quarters(
        {"0000320193": [0]},
        epochs,
        2,
        years=(2000,),
        fetcher=lambda _url: "\n".join(idx_lines).encode("utf-8"),
    )
    assert audit2["n_quarters_succeeded"] == 4
    assert mask2[mon, 0] == 1
    assert ev2[mon, 0, 1] == 4.0  # 4 quarters returning the same mock


# ---------------------------------------------------------------------------
# 3. FNSPID Timezone (`16:00 ET` + Midnight `00:00 UTC +1d`) & Loughran-McDonald
# ---------------------------------------------------------------------------


def test_fnspid_timezone_1600_et_and_midnight_plus1d_rules() -> None:
    # Summer EDT (UTC-4): 2020-06-04 (Thu), 2020-06-05 (Fri), 2020-06-08 (Mon)
    # Winter EST (UTC-5): 2020-01-09 (Thu), 2020-01-10 (Fri), 2020-01-13 (Mon)
    dates, epochs = _make_weekdays("2020-01-08", "2020-06-10")

    # 1) Intraday BEFORE 16:00 ET (15:59:59 EDT = 19:59:59 UTC) -> same trading day 2020-06-04
    idx, reason = map_news_timestamp_pit_us("2020-06-04 19:59:59 UTC", epochs)
    assert reason == "intraday_same_day"
    assert dates[idx] == "2020-06-04"

    # 2) Exactly AT 16:00:00 ET (20:00:00 UTC in EDT) -> shifts to NEXT session 2020-06-05!
    idx, reason = map_news_timestamp_pit_us("2020-06-04 20:00:00 UTC", epochs)
    assert reason == "after_close_plus1d"
    assert dates[idx] == "2020-06-05"

    # 3) Friday AFTER close (16:05 EDT = 20:05 UTC) -> Monday 2020-06-08!
    idx, reason = map_news_timestamp_pit_us("2020-06-05 20:05:00 UTC", epochs)
    assert reason == "after_close_plus1d"
    assert dates[idx] == "2020-06-08"

    # 4) Winter EST (UTC-5): 20:59:59 UTC == 15:59:59 EST -> same day 2020-01-09
    idx, reason = map_news_timestamp_pit_us("2020-01-09 20:59:59 UTC", epochs)
    assert reason == "intraday_same_day"
    assert dates[idx] == "2020-01-09"

    # 5) Winter EST: 21:00:00 UTC == 16:00:00 EST -> NEXT trading day 2020-01-10!
    idx, reason = map_news_timestamp_pit_us("2020-01-09 21:00:00 UTC", epochs)
    assert reason == "after_close_plus1d"
    assert dates[idx] == "2020-01-10"

    # 6) Weekend Saturday 14:00 UTC -> Monday 2020-06-08
    idx, reason = map_news_timestamp_pit_us("2020-06-06 14:00:00 UTC", epochs)
    assert reason == "non_trading_next_session"
    assert dates[idx] == "2020-06-08"

    # 7) Midnight 00:00:00 UTC ambiguous stamp -> ALWAYS +1 trading day!
    idx, reason = map_news_timestamp_pit_us("2020-06-04 00:00:00 UTC", epochs)
    assert reason == "midnight_plus1d"
    assert dates[idx] == "2020-06-05"

    # 8) Date-only string -> ALWAYS +1 trading day!
    idx, reason = map_news_timestamp_pit_us("2020-06-05", epochs)
    assert reason == "midnight_plus1d"
    assert dates[idx] == "2020-06-08"

    # 9) >= 2024-01-01T00:00:00Z -> strictly dropped (or raises under strict_fail_on_2024)
    idx, reason = map_news_timestamp_pit_us("2024-01-01 00:00:00 UTC", epochs)
    assert idx is None
    assert reason == "sealed_2024_dropped"
    with pytest.raises(SealedHoldoutViolationError):
        map_news_timestamp_pit_us("2024-01-01 00:00:00 UTC", epochs, strict_fail_on_2024=True)


def test_loughran_mcdonald_determinism_and_fnspid_csv_streaming() -> None:
    pos_text = "Strong profit growth exceeds record revenue surge after upgrade"
    neg_text = "Severe fraud lawsuit bankruptcy warning triggers crash and penalty"
    unc_text = "Uncertain volatile pending rumor may suggest unpredictable risk"

    p1 = score_text_loughran_mcdonald(pos_text)
    p2 = score_text_loughran_mcdonald(pos_text)
    assert p1 == p2  # bit-exact deterministic!
    assert p1[0] > 0.8
    assert p1[2] == 0.0

    n1 = score_text_loughran_mcdonald(neg_text)
    assert n1[0] < -0.8
    assert n1[2] > 0.4

    u1 = score_text_loughran_mcdonald(unc_text)
    assert u1[1] > 0.4

    # End-to-end FNSPID CSV streaming with deduplication and >= 2024 seal
    dates, epochs = _make_weekdays("2020-06-01", "2020-06-08")
    csv_text = "\n".join(
        [
            "Date,Article_title,Stock_symbol,Url",
            f'2020-06-04 14:00:00 UTC,"{pos_text}",AAPL,https://example.com/1',
            # Duplicate same day/ticker/title -> deduplicated!
            f'2020-06-04 15:00:00 UTC,"{pos_text}",AAPL,https://example.com/1b',
            # After 16:00 ET -> shifts to 2020-06-05!
            f'2020-06-04 20:30:00 UTC,"{neg_text}",AAPL,https://example.com/2',
            # Midnight 00:00:00 UTC on 2020-06-04 -> shifts to 2020-06-05!
            f'2020-06-04 00:00:00 UTC,"{unc_text}",MSFT,https://example.com/3',
            # >= 2024 -> dropped!
            f'2024-01-02 14:00:00 UTC,"{pos_text}",AAPL,https://example.com/4',
        ]
    )
    arr, obs, stats = stream_process_fnspid_csv(
        io.StringIO(csv_text),
        {"AAPL": 0, "MSFT": 1},
        epochs,
    )
    assert stats["n_duplicates_skipped"] == 1
    assert stats["n_sealed_2024_dropped"] == 1
    assert stats["n_midnight_plus1d"] == 1
    assert stats["n_after_close_plus1d"] == 1
    assert arr[dates.index("2020-06-04"), 0, 0] == 1.0  # deduped count=1
    assert arr[dates.index("2020-06-04"), 0, 1] > 0.8  # positive tone
    assert arr[dates.index("2020-06-05"), 0, 1] < -0.8  # negative tone shifted +1d
    assert obs[dates.index("2020-06-04"), 1] == 0  # MSFT midnight NOT on 06-04
    assert obs[dates.index("2020-06-05"), 1] == 1  # MSFT midnight shifted to 06-05!
    assert np.isfinite(arr).all()


def test_reuters_ric_extraction_strict() -> None:
    tk_map = {"AAPL": 0, "IBM": 1, "A": 2, "GE": 3}
    # Must match explicit US RIC tags (including spaced Reuters `( GE.N )`) only, never plain "A"!
    txt = (
        "A strong quarter for Apple Inc ( AAPL.O ), GE ( GE.N ), and IBM <IBM.N> "
        "while Europe ( SOGN.PA ) and P.O. boxes lag."
    )
    assert extract_reuters_ric_tickers(txt, tk_map) == [0, 1, 3]

    # Verify Reuters EST/EDT timestamp parsing + 16:00 ET zero-lookahead boundary!
    dates, epochs = _make_weekdays("2006-11-10", "2006-11-16")
    idx_am, r_am = map_news_timestamp_pit_us("Mon Nov 13, 2006 8:45am EST", epochs)
    assert r_am == "intraday_same_day"
    assert dates[idx_am] == "2006-11-13"

    idx_pm, r_pm = map_news_timestamp_pit_us("Mon Nov 13, 2006 4:05pm EST", epochs)
    assert r_pm == "after_close_plus1d"
    assert dates[idx_pm] == "2006-11-14"


# ---------------------------------------------------------------------------
# 4. Yale Shiller (+35d PIT Lag, `.1` == Oct) & FRED Pre-2000 Macro Alignment
# ---------------------------------------------------------------------------


def test_shiller_date_parsing_and_35d_pit_lag_and_pre2000_warmup() -> None:
    # Critical Shiller bug check: Excel float `1999.1` MUST be October (month 10), NOT January!
    assert parse_shiller_date_token("1999.01") == _iso_to_epoch_day("1999-01-01")
    assert parse_shiller_date_token("1999.1") == _iso_to_epoch_day("1999-10-01")
    assert parse_shiller_date_token("1999.10") == _iso_to_epoch_day("1999-10-01")
    assert parse_shiller_date_token("1999.12") == _iso_to_epoch_day("1999-12-01")

    # Build synthetic Shiller CSV spanning 1995-01..2024-02 (testing >= 2024 seal too!)
    rows = ["Date,P,D,E,CPI,Fraction,GS10,RealP,RealD,TR_P,RealE,TR_E,CAPE"]
    for yr in range(1995, 2025):
        for mo in range(1, 13):
            if yr == 2024 and mo > 2:
                break
            dtok = f"{yr}.{mo:02d}"
            cape = 25.0 + 0.1 * (yr - 1995) + 0.05 * mo
            gs10 = 5.0 - 0.02 * (yr - 1995)
            rows.append(
                f"{dtok},1000,20,50,170,{yr + mo / 12:.4f},{gs10:.2f},1500,30,2000,75,80,{cape:.2f}"
            )
    sh_parsed = parse_shiller_ie_data_csv("\n".join(rows).encode("utf-8"))
    cape_ep, cape_vals, n_drop = sh_parsed["shiller_cape"]
    assert n_drop == 2  # 2024.01 and 2024.02 sealed out!
    assert int(cape_ep.max()) < PRE_2024_EPOCH_DAY_LIMIT

    # Verify strict fail mode on >= 2024
    with pytest.raises(SealedHoldoutViolationError):
        parse_shiller_ie_data_csv("\n".join(rows).encode("utf-8"), strict_fail_on_2024=True)

    # Also test native stdlib xlsx parser with minimal synthetic Shiller xlsx
    xlsx_buf = io.BytesIO()
    with zipfile.ZipFile(xlsx_buf, "w") as zf:
        zf.writestr(
            "xl/workbook.xml",
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="9">'
            '<c r="A9"><v>1999.1</v></c>'
            '<c r="G9"><v>6.11</v></c>'
            '<c r="H9"><v>1400.0</v></c>'
            '<c r="I9"><v>18.0</v></c>'
            '<c r="K9"><v>52.0</v></c>'
            '<c r="M9"><v>42.5</v></c>'
            "</row></sheetData></worksheet>",
        )
    sh_xlsx = parse_shiller_ie_data_xlsx(xlsx_buf.getvalue())
    assert sh_xlsx["shiller_cape"][0].tolist() == [_iso_to_epoch_day("1999-10-01")]
    assert sh_xlsx["shiller_cape"][1].tolist() == [pytest.approx(42.5)]

    # Verify exact +35d PIT lag: 1999.12 (month_end 1999-12-31) -> available 2000-02-04!
    # So on 2000-02-03, value MUST still be 1999.11 (month_end 1999-11-30 + 35d = 2000-01-04);
    # on 2000-02-04, value switches to 1999.12!
    # AND on 2000-01-03 (first trading day of 2000!), pre-2000 warmup makes z-score 100% nonzero!
    fred_lines = ["observation_date,VXOCLS"]
    d_cur = datetime.date(1999, 6, 1)
    v_i = 0
    while d_cur <= datetime.date(2000, 3, 15):
        if d_cur.weekday() < 5:
            fred_lines.append(f"{d_cur.isoformat()},{20.0 + (v_i % 7) * 0.5:.2f}")
            v_i += 1
        d_cur += datetime.timedelta(days=1)
    fred_lines.append("2024-01-02,15.00")
    vxo_ep, vxo_vals, vxo_drop = parse_fred_csv_pre2024(
        "\n".join(fred_lines).encode("utf-8"), source_id="fred_vxocls"
    )
    assert vxo_drop == 1

    dates, epochs = _make_weekdays("2000-01-03", "2000-02-15")
    macro_res = align_long_macro_pre2000_pit(
        {
            "shiller_cape": {
                "obs_epochs": cape_ep,
                "values": cape_vals,
                "frequency": "monthly",
                "pit_lag_days": 35,
            },
            "fred_vxocls": {
                "obs_epochs": vxo_ep,
                "values": vxo_vals,
                "frequency": "daily",
                "pit_lag_days": 0,
            },
        },
        epochs,
    )
    s_names = list(macro_res["series_names"])
    i_cape = s_names.index("shiller_cape")
    raw_cape = macro_res["raw_aligned"][:, i_cape]

    val_1999_10 = 25.0 + 0.1 * 4 + 0.05 * 10
    val_1999_11 = 25.0 + 0.1 * 4 + 0.05 * 11
    val_1999_12 = 25.0 + 0.1 * 4 + 0.05 * 12

    # 2000-01-03: 1999.11 avail is 2000-01-04 -> MUST see 1999.10 (NOT 1999.11!)
    assert raw_cape[dates.index("2000-01-03")] == pytest.approx(val_1999_10, abs=1e-4)
    # 2000-01-04: 1999.11 becomes available!
    assert raw_cape[dates.index("2000-01-04")] == pytest.approx(val_1999_11, abs=1e-4)
    # 2000-02-03: 1999.12 avail is 2000-02-04 -> MUST still see 1999.11!
    assert raw_cape[dates.index("2000-02-03")] == pytest.approx(val_1999_11, abs=1e-4)
    # 2000-02-04: 1999.12 becomes available!
    assert raw_cape[dates.index("2000-02-04")] == pytest.approx(val_1999_12, abs=1e-4)

    # Pre-2000 warmup -> 100% observed on Day 1 of 2000, zero NaN/Inf, zero lookahead!
    assert macro_res["observed_mask"][0, :].all()
    assert macro_res["audit"]["n_lookahead_violations"] == 0
    assert macro_res["audit"]["n_nan_or_inf"] == 0
    assert np.all(macro_res["features_stationary"][:, i_cape] != 0.0)
